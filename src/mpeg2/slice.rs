//! Slices and macroblocks (H.262 6.2.4 to 6.2.6, 7.1 to 7.6), and MPEG-1's
//! (ISO/IEC 11172-2), decoded straight into the frame: each slice on its
//! own, so slices of a picture run in parallel.

use super::bits::Bits;
use super::idct;
use super::mc::{predict, Plane};
use super::vlc::{self, tables, Tables};

pub(crate) const I: u8 = 1;
pub(crate) const P: u8 = 2;
pub(crate) const B: u8 = 3;
pub(crate) const D: u8 = 4;

pub(crate) const TOP: u8 = 1;
pub(crate) const FRAME: u8 = 3;

/// What every slice of a picture shares.
pub(super) struct Picture {
    pub mpeg1: bool,
    pub kind: u8,
    pub structure: u8,
    /// 1 for 4:2:0, 2 for 4:2:2.
    pub chroma_format: u8,
    pub mb_width: usize,
    /// Macroblock rows of this picture: of a field in a field picture.
    pub mb_rows: usize,
    /// `f_code[s][t]`; for MPEG-1 the header's code for both components.
    pub f_code: [[u8; 2]; 2],
    /// MPEG-1 full-sample vectors, forward and backward.
    pub full_pel: [bool; 2],
    pub intra_dc_precision: u8,
    pub frame_pred_frame_dct: bool,
    pub concealment: bool,
    pub q_scale_type: bool,
    pub intra_vlc: bool,
    pub top_field_first: bool,
    /// Scan position to place in the block.
    pub scan: [u8; 64],
    /// Intra and non-intra for luma, then for chroma, in natural order.
    pub quant: [[u8; 64]; 4],
    /// Y, Cb and Cr of the frame being decoded.
    pub cur: [Plane; 3],
    /// `refs[direction][parity]`: the frames forward and backward
    /// predictions read, for each field; in frame pictures both the same.
    pub refs: [[[Plane; 3]; 2]; 2],
}

impl Picture {
    fn field(&self) -> Option<usize> {
        (self.structure != FRAME).then(|| (self.structure - 1) as usize)
    }

    /// Chroma block width and height.
    fn chroma_size(&self) -> (usize, usize) {
        if self.chroma_format == 1 { (8, 8) } else { (8, 16) }
    }

    fn blocks(&self) -> usize {
        if self.chroma_format == 1 { 6 } else { 8 }
    }
}

/// `quantiser_scale` for `q_scale_type` 1.
const NON_LINEAR: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 72, 80, 88, 96, 104,
    112,
];

/// How a macroblock is predicted.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Frame,
    Field,
    Dual,
    /// 16x8 in field pictures.
    Halves,
}

#[derive(Clone, Copy)]
struct Motion {
    /// FORWARD and BACKWARD flags.
    dirs: i16,
    kind: Kind,
    /// `vector'[r][s][t]`, in half samples (MPEG-1 full-sample vectors doubled).
    mv: [[[i32; 2]; 2]; 2],
    /// `motion_vertical_field_select[r][s]`.
    select: [[usize; 2]; 2],
    dmv: [i32; 2],
}

/// Where a slice starts: its macroblock row and the bytes after its start code.
pub(super) struct Slice<'a> {
    pub row: usize,
    pub data: &'a [u8],
}

/// The macroblock address a slice starts at, from its header and first
/// increment; `None` when it has no macroblock.
pub(super) fn first_address(pic: &Picture, slice: &Slice) -> Option<usize> {
    let mut b = Bits::new(slice.data);
    let row = slice_header(pic, &mut b, slice.row)?.0;
    let increment = address_increment(tables(), &mut b)?;
    Some(row * pic.mb_width + increment - 1)
}

/// The slice header and first address increment of a slice in row `row`.
pub(super) fn head(mpeg1: bool, tall: bool, row: usize, data: &[u8]) -> Option<super::SliceHead> {
    let mut b = Bits::new(data);
    let mut row = row;
    if tall {
        row += (b.read(3) as usize) << 7;
    }
    let quantiser = b.read(5) as u8;
    let mut intra = false;
    if mpeg1 {
        while b.bit() {
            b.skip(8);
        }
    } else if b.bit() {
        // intra_slice_flag, then intra_slice and the reserved bits.
        intra = b.bit();
        b.skip(7);
        while b.bit() {
            b.skip(8);
        }
    }
    let bits = (data.len() * 8).checked_sub(b.left().max(0) as usize)?;
    let increment = address_increment(tables(), &mut b)?;
    (quantiser > 0 && b.left() >= 0).then_some(super::SliceHead { row, column: increment - 1, quantiser, intra, bits })
}

/// Reads the slice header: the macroblock row and the quantiser scale code.
fn slice_header(pic: &Picture, b: &mut Bits, row: usize) -> Option<(usize, u32)> {
    let mut row = row;
    if pic.mb_rows * (if pic.structure == FRAME { 16 } else { 32 }) > 2800 {
        row += (b.read(3) as usize) << 7;
    }
    let q = b.read(5);
    if pic.mpeg1 {
        while b.bit() {
            b.skip(8);
        }
    } else if b.bit() {
        // intra_slice_flag, intra_slice, slice_picture_id_enable and id.
        b.skip(8);
        while b.bit() {
            b.skip(8);
        }
    }
    (q > 0 && row < pic.mb_rows).then_some((row, q))
}

/// The next `macroblock_address_increment`, escapes and stuffing included.
fn address_increment(t: &Tables, b: &mut Bits) -> Option<usize> {
    let mut increment = 0;
    loop {
        match t.mbai.read(b)? {
            vlc::MB_ESCAPE => increment += 33,
            vlc::MB_STUFFING => {}
            n => return Some(increment + n as usize),
        }
    }
}

/// State carried from macroblock to macroblock within a slice.
struct State<'p> {
    pic: &'p Picture,
    t: &'static Tables,
    qscale: i32,
    dc_pred: [i32; 3],
    pmv: [[[i32; 2]; 2]; 2],
    /// The last macroblock's motion, for skipped ones in B-pictures.
    last: Option<Motion>,
    coefs: [i32; 64],
    luma: [u8; 256],
    chroma: [[u8; 128]; 2],
}

/// Decodes a slice whose macroblocks must lie before `limit`; returns the
/// addresses decoded, from the first to one past the last good one.
pub(super) fn decode(pic: &Picture, slice: &Slice, limit: usize) -> (usize, usize) {
    let t = tables();
    let mut b = Bits::new(slice.data);
    let Some((row, q)) = slice_header(pic, &mut b, slice.row) else { return (0, 0) };
    let mut s = State {
        pic,
        t,
        qscale: 0,
        dc_pred: [0; 3],
        pmv: [[[0; 2]; 2]; 2],
        last: None,
        coefs: [0; 64],
        luma: [0; 256],
        chroma: [[0; 128]; 2],
    };
    s.set_qscale(q);
    s.reset_dc();
    let total = pic.mb_width * pic.mb_rows;
    let limit = limit.min(total);
    let mut address = row * pic.mb_width;
    let (mut first, mut start) = (true, address);
    while let Some(increment) = address_increment(t, &mut b) {
        if first {
            address += increment - 1;
            start = address;
        } else {
            let skipped = increment - 1;
            if address + increment >= limit || skipped > 0 && (pic.kind == I || pic.kind == D) {
                return (start, address + 1);
            }
            for _ in 0..skipped {
                address += 1;
                s.skipped(address);
            }
            address += 1;
        }
        if address >= limit {
            return (start, address.min(limit));
        }
        if s.macroblock(&mut b, address).is_none() {
            return (start, address);
        }
        first = false;
        if b.peek(23) == 0 {
            break;
        }
    }
    if first { (0, 0) } else { (start, address + 1) }
}

impl State<'_> {
    fn set_qscale(&mut self, code: u32) {
        self.qscale = if self.pic.mpeg1 {
            code as i32
        } else if self.pic.q_scale_type {
            NON_LINEAR[code as usize] as i32
        } else {
            2 * code as i32
        };
    }

    fn reset_dc(&mut self) {
        let v = 1 << (self.pic.intra_dc_precision + 7);
        self.dc_pred = [v; 3];
    }

    /// The position of a macroblock in this picture, in macroblocks.
    fn position(&self, address: usize) -> (usize, usize) {
        (address % self.pic.mb_width, address / self.pic.mb_width)
    }

    fn skipped(&mut self, address: usize) {

        self.reset_dc();
        let pic = self.pic;
        let motion = if pic.kind == P {
            self.pmv = [[[0; 2]; 2]; 2];
            let kind = if pic.structure == FRAME { Kind::Frame } else { Kind::Field };
            let parity = pic.field().unwrap_or(0);
            Motion { dirs: vlc::FORWARD, kind, mv: [[[0; 2]; 2]; 2], select: [[parity; 2]; 2], dmv: [0; 2] }
        } else {
            let dirs = self.last.map_or(vlc::FORWARD, |m| m.dirs);
            let kind = if pic.structure == FRAME { Kind::Frame } else { Kind::Field };
            let parity = pic.field().unwrap_or(0);
            // The predictors as they are: MPEG-1 full-sample ones are not doubled
            // again, as the reference decoders do.
            let mv = [self.pmv[0], [[0; 2]; 2]];
            Motion { dirs, kind, mv, select: [[parity; 2]; 2], dmv: [0; 2] }
        };
        let (x, y) = self.position(address);
        self.predict(&motion, x, y);
        self.store(x, y);
    }

    /// A predictor or decoded vector in half samples.
    fn vector(&self, v: [i32; 2], s: usize) -> [i32; 2] {
        if self.pic.mpeg1 && self.pic.full_pel[s] { [v[0] * 2, v[1] * 2] } else { v }
    }

    fn macroblock(&mut self, b: &mut Bits, address: usize) -> Option<()> {
        let pic = self.pic;
        let t = self.t;
        let flags = t.mb_type[pic.kind as usize - 1].read(b)?;
        let intra = flags & vlc::INTRA != 0;
        let (forward, backward) = (flags & vlc::FORWARD != 0, flags & vlc::BACKWARD != 0);
        let frame = pic.structure == FRAME;
        let mut kind = if frame { Kind::Frame } else { Kind::Field };
        if (forward || backward) && !pic.mpeg1 && (!frame || !pic.frame_pred_frame_dct) {
            kind = match (frame, b.read(2)) {
                (_, 0) => return None,
                (_, 1) => Kind::Field,
                (true, 2) => Kind::Frame,
                (false, 2) => Kind::Halves,
                _ => Kind::Dual,
            };
        }
        let field_dct = frame && !pic.mpeg1 && !pic.frame_pred_frame_dct && (intra || flags & vlc::PATTERN != 0) && b.bit();
        if flags & vlc::QUANT != 0 {
            let q = b.read(5);
            if q == 0 {
                return None;
            }
            self.set_qscale(q);
        }
        let mut motion = Motion { dirs: 0, kind, mv: [[[0; 2]; 2]; 2], select: [[0; 2]; 2], dmv: [0; 2] };
        if forward || (intra && pic.concealment) {
            self.motion_vectors(b, &mut motion, 0)?;
        }
        if backward {
            self.motion_vectors(b, &mut motion, 1)?;
        }
        if intra && pic.concealment {
            b.skip(1);
        }
        let blocks = pic.blocks();
        let all = (1u32 << blocks) - 1;
        let pattern = if flags & vlc::PATTERN != 0 {
            let cbp = t.cbp.read(b)? as u32;
            if pic.chroma_format == 2 { cbp << 2 | b.read(2) } else { cbp }
        } else if intra {
            all
        } else {
            0
        };
        let (x, y) = self.position(address);
        if intra {
            if !pic.concealment {
                self.pmv = [[[0; 2]; 2]; 2];
            }
            self.last = None;
            for i in 0..blocks {
                self.block(b, i, true, field_dct)?;
            }
            if pic.kind == D && !b.bit() {
                return None;
            }
        } else {
            self.reset_dc();
            motion.dirs = flags & (vlc::FORWARD | vlc::BACKWARD);
            if pic.kind == P && !forward {
                // No motion compensation: a zero forward vector from the same parity.
                self.pmv = [[[0; 2]; 2]; 2];
                motion.dirs = vlc::FORWARD;
                motion.kind = if frame { Kind::Frame } else { Kind::Field };
                motion.select = [[pic.field().unwrap_or(0); 2]; 2];
            }
            self.last = Some(motion);
            self.predict(&motion, x, y);
            for i in 0..blocks {
                if pattern & (1 << (blocks - 1 - i)) != 0 {
                    self.block(b, i, false, field_dct)?;
                }
            }
        }
        self.store(x, y);
        Some(())
    }

    /// `motion_vectors(s)`: the vectors of direction `s`, predictors updated.
    fn motion_vectors(&mut self, b: &mut Bits, m: &mut Motion, s: usize) -> Option<()> {
        let pic = self.pic;
        let frame = pic.structure == FRAME;
        // motion_vector_count 2: field vectors in frame pictures, 16x8.
        let (count, field_format, dmv) = match m.kind {
            Kind::Frame => (1, false, false),
            Kind::Field => (if frame { 2 } else { 1 }, true, false),
            Kind::Halves => (2, true, false),
            Kind::Dual => (1, true, true),
        };
        for r in 0..count {
            if field_format && !dmv {
                m.select[r][s] = b.read(1) as usize;
            }
            for t in 0..2 {
                let f_code = pic.f_code[s][t];
                if !(1..=9).contains(&f_code) {
                    return None;
                }
                let code = self.t.motion.read(b)? as i32;
                let r_size = f_code as u32 - 1;
                let f = 1 << r_size;
                let delta = if f == 1 || code == 0 {
                    code
                } else {
                    let d = (code.abs() - 1) * f + b.read(r_size) as i32 + 1;
                    if code < 0 { -d } else { d }
                };
                if dmv {
                    m.dmv[t] = self.t.dmv.read(b)? as i32;
                }
                // Field vertical components of frame pictures keep frame units in the predictor.
                let halved = field_format && t == 1 && frame;
                let pmv = &mut self.pmv[r][s][t];
                let prediction = if halved { *pmv >> 1 } else { *pmv };
                let mut v = prediction + delta;
                if v < -16 * f {
                    v += 32 * f;
                }
                if v > 16 * f - 1 {
                    v -= 32 * f;
                }
                *pmv = if halved { v * 2 } else { v };
                m.mv[r][s][t] = v;
            }
            m.mv[r][s] = self.vector(m.mv[r][s], s);
        }
        if count == 1 {
            self.pmv[1][s] = self.pmv[0][s];
        }
        Some(())
    }

    /// Forms the prediction of the macroblock at (`x`, `y`) in the buffers.
    fn predict(&mut self, m: &Motion, x: usize, y: usize) {
        let pic = self.pic;
        let (cw, ch) = pic.chroma_size();
        let (x, y) = (x as i32, y as i32);
        // Chroma vectors: halved across, and down for 4:2:0, toward zero.
        let cv = |v: [i32; 2]| [v[0] / 2, if pic.chroma_format == 1 { v[1] / 2 } else { v[1] }];
        let (cw_, ch_) = (cw as i32, ch as i32);
        let mut first = true;
        for s in 0..2 {
            if m.dirs & if s == 0 { vlc::FORWARD } else { vlc::BACKWARD } == 0 {
                continue;
            }
            let refs = &pic.refs[s];
            let avg = !first;
            first = false;
            match (m.kind, pic.structure == FRAME) {
                (Kind::Frame, _) | (Kind::Field, false) => {
                    // A whole frame, or a whole field of a field picture.
                    let field = pic.field().map(|_| m.select[0][s]);
                    let r = &refs[field.unwrap_or(0)];
                    let v = m.mv[0][s];
                    predict(&r[0].view(field), 32 * x + v[0], 32 * y + v[1], 16, 16, &mut self.luma, 16, avg);
                    let c = cv(v);
                    for (k, out) in self.chroma.iter_mut().enumerate() {
                        let view = r[k + 1].view(field);
                        predict(&view, 2 * cw_ * x + c[0], 2 * ch_ * y + c[1], cw, ch, out, cw, avg);
                    }
                }
                (Kind::Field, true) => {
                    // Each field of the macroblock from a field of the reference.
                    for half in 0..2 {
                        let (sel, v) = (m.select[half][s], m.mv[half][s]);
                        let r = &refs[sel];
                        let luma = &mut self.luma[half * 16..];
                        predict(&r[0].view(Some(sel)), 32 * x + v[0], 16 * y + v[1], 16, 8, luma, 32, avg);
                        let c = cv(v);
                        for (k, out) in self.chroma.iter_mut().enumerate() {
                            let view = r[k + 1].view(Some(sel));
                            let out = &mut out[half * cw..];
                            predict(&view, 2 * cw_ * x + c[0], ch_ * y + c[1], cw, ch / 2, out, 2 * cw, avg);
                        }
                    }
                }
                (Kind::Halves, _) => {
                    for half in 0..2 {
                        let (sel, v) = (m.select[half][s], m.mv[half][s]);
                        let r = &refs[sel];
                        let top = 32 * y + 16 * half as i32;
                        predict(&r[0].view(Some(sel)), 32 * x + v[0], top + v[1], 16, 8, &mut self.luma[half * 128..], 16, avg);
                        let c = cv(v);
                        for (k, out) in self.chroma.iter_mut().enumerate() {
                            let view = r[k + 1].view(Some(sel));
                            let top = 2 * ch_ * y + ch_ * half as i32;
                            let out = &mut out[half * cw * ch / 2..];
                            predict(&view, 2 * cw_ * x + c[0], top + c[1], cw, ch / 2, out, cw, avg);
                        }
                    }
                }
                (Kind::Dual, frame) => {
                    let v = m.mv[0][0];
                    let scale = |n: i32, k: i32| {
                        let p = n * k;
                        if p > 0 { (p + 1) >> 1 } else { -((1 - p) >> 1) }
                    };
                    let derived = |k: i32, e: i32| [scale(v[0], k) + m.dmv[0], scale(v[1], k) + e + m.dmv[1]];
                    if frame {
                        let tff = pic.top_field_first;
                        // vector'[2] predicts the top field from the bottom one, vector'[3] the reverse.
                        let opposite = [derived(if tff { 1 } else { 3 }, -1), derived(if tff { 3 } else { 1 }, 1)];
                        for half in 0..2 {
                            for (parity, v, avg) in [(half, v, false), (1 - half, opposite[half], true)] {
                                let r = &refs[parity];
                                let luma = &mut self.luma[half * 16..];
                                predict(&r[0].view(Some(parity)), 32 * x + v[0], 16 * y + v[1], 16, 8, luma, 32, avg);
                                let c = cv(v);
                                for (k, out) in self.chroma.iter_mut().enumerate() {
                                    let view = r[k + 1].view(Some(parity));
                                    let out = &mut out[half * cw..];
                                    predict(&view, 2 * cw_ * x + c[0], ch_ * y + c[1], cw, ch / 2, out, 2 * cw, avg);
                                }
                            }
                        }
                    } else {
                        let same = pic.field().unwrap_or(0);
                        let opposite = derived(1, if same == 0 { -1 } else { 1 });
                        for (parity, v, avg) in [(same, v, false), (1 - same, opposite, true)] {
                            let r = &refs[parity];
                            predict(&r[0].view(Some(parity)), 32 * x + v[0], 32 * y + v[1], 16, 16, &mut self.luma, 16, avg);
                            let c = cv(v);
                            for (k, out) in self.chroma.iter_mut().enumerate() {
                                let view = r[k + 1].view(Some(parity));
                                predict(&view, 2 * cw_ * x + c[0], 2 * ch_ * y + c[1], cw, ch, out, cw, avg);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Decodes block `i` and adds it to the prediction, or writes it for
    /// intra macroblocks.
    fn block(&mut self, b: &mut Bits, i: usize, intra: bool, field_dct: bool) -> Option<()> {
        let pic = self.pic;
        let t = self.t;
        let cc = if i < 4 { 0 } else { 1 + (i & 1) };
        let quant = &pic.quant[usize::from(!intra) + if cc > 0 && pic.chroma_format > 1 { 2 } else { 0 }];
        let coefs = &mut self.coefs;
        let (mut rows, mut ac, mut parity) = (0u8, false, 0i32);
        let mut n;
        if intra {
            let size = if cc == 0 { t.dc_luma.read(b)? } else { t.dc_chroma.read(b)? } as u32;
            let diff = if size == 0 {
                0
            } else {
                let v = b.read(size) as i32;
                if v >= 1 << (size - 1) { v } else { v + 1 - (1 << size) }
            };
            self.dc_pred[cc] += diff;
            let dc = self.dc_pred[cc];
            let value = if pic.mpeg1 { dc * 8 } else { dc << (3 - pic.intra_dc_precision) };
            coefs[0] = value;
            parity ^= value;
            rows |= (value != 0) as u8;
            n = 1;
            if pic.kind == D {
                return self.finish_block(i, intra, field_dct, rows, ac);
            }
        } else {
            n = 0;
        }
        let table = &t.dct[usize::from(intra && pic.intra_vlc)];
        let qscale = self.qscale;
        loop {
            let (run, level);
            if n == 0 && b.peek(1) == 1 {
                // The first coefficient of a non-intra block: `1s` is run 0, level 1.
                b.skip(1);
                run = 0;
                level = if b.bit() { -1 } else { 1 };
            } else {
                let code = table.read(b)?;
                if code == vlc::EOB {
                    break;
                }
                if code == vlc::ESCAPE {
                    run = b.read(6) as usize;
                    level = if pic.mpeg1 {
                        match b.read(8) as i32 {
                            0 => b.read(8) as i32,
                            128 => b.read(8) as i32 - 256,
                            l => (l << 24) >> 24,
                        }
                    } else {
                        (b.read(12) as i32) << 20 >> 20
                    };
                } else {
                    run = (code >> 8) as usize;
                    let l = (code & 0xff) as i32;
                    level = if b.bit() { -l } else { l };
                }
            }
            n += run;
            if n > 63 {
                return None;
            }
            let pos = pic.scan[n] as usize;
            let w = quant[pos] as i32;
            let magnitude = level.abs();
            let mut value = if pic.mpeg1 {
                let v = if intra { (magnitude * qscale * w) >> 3 } else { ((2 * magnitude + 1) * qscale * w) >> 4 };
                // Oddification.
                if v & 1 == 0 && v != 0 { v - 1 } else { v }
            } else if intra {
                (magnitude * w * qscale) >> 4
            } else {
                ((2 * magnitude + 1) * w * qscale) >> 5
            };
            if level < 0 {
                value = -value;
            }
            let value = value.clamp(-2048, 2047);
            coefs[pos] = value;
            parity ^= value;
            if value != 0 {
                rows |= 1 << (pos >> 3);
                ac |= pos != 0;
            }
            n += 1;
        }
        if !pic.mpeg1 && parity & 1 == 0 {
            coefs[63] ^= 1;
            if coefs[63] != 0 {
                rows |= 0x80;
                ac = true;
            }
        }
        self.finish_block(i, intra, field_dct, rows, ac)
    }

    /// Transforms the block in `coefs` into its place and clears it.
    fn finish_block(&mut self, i: usize, intra: bool, field_dct: bool, rows: u8, ac: bool) -> Option<()> {
        let pic = self.pic;
        let (out, pitch): (&mut [u8], usize) = if i < 4 {
            let (col, row) = (i & 1, i >> 1);
            if field_dct { (&mut self.luma[row * 16 + col * 8..], 32) } else { (&mut self.luma[row * 128 + col * 8..], 16) }
        } else {
            let plane = &mut self.chroma[(i - 4) & 1];
            let half = (i - 4) >> 1;
            if pic.chroma_format == 1 {
                (&mut plane[..], 8)
            } else if field_dct {
                (&mut plane[half * 8..], 16)
            } else {
                (&mut plane[half * 64..], 8)
            }
        };
        let coefs = &mut self.coefs;
        match (intra, ac) {
            (true, false) => idct::put_dc(coefs[0], out, pitch),
            (false, false) => idct::add_dc(coefs[0], out, pitch),
            (true, true) => idct::put(coefs, rows, out, pitch),
            (false, true) => idct::add(coefs, rows, out, pitch),
        }
        for r in 0..8 {
            if rows & (1 << r) != 0 {
                coefs[r * 8..r * 8 + 8].fill(0);
            }
        }
        coefs[0] = 0;
        Some(())
    }

    /// Writes the macroblock's buffers into the picture.
    fn store(&self, x: usize, y: usize) {
        let pic = self.pic;
        let (cw, ch) = pic.chroma_size();
        let field = pic.field();
        let write = |plane: &Plane, data: &[u8], w: usize, h: usize| {
            let view = plane.view(field);
            let (x0, y0) = (x * w, y * h);
            let rows = h.min(view.height.saturating_sub(y0));
            let cols = w.min(view.width.saturating_sub(x0));
            for r in 0..rows {
                // SAFETY: Inside the plane, in a macroblock only this slice writes.
                unsafe {
                    std::ptr::copy_nonoverlapping(data[r * w..].as_ptr(), view.ptr.add((y0 + r) * view.pitch + x0), cols);
                }
            }
        };
        write(&pic.cur[0], &self.luma, 16, 16);
        write(&pic.cur[1], &self.chroma[0], cw, ch);
        write(&pic.cur[2], &self.chroma[1], cw, ch);
    }
}
