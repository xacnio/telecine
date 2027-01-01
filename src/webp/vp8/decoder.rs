//! Frame decoder (RFC 6386): key frames and inter frames, every intra mode,
//! motion vectors and split macroblocks, segmentation, token partitions and
//! both loop filters, and the state a stream carries from frame to frame.

use crate::webp::vp8::bool_coder::BoolDecoder;
use crate::webp::vp8::filter::{self, Edges, Limits};
use crate::webp::vp8::inter::{self, Bounds, MbInfo, Mv, RefPlane};
use crate::webp::vp8::predict::*;
use crate::webp::vp8::tables::{AC_Q, COEFF_UPDATE_PROBS, DC_Q, DEFAULT_COEFF_PROBS, KF_BMODE_PROBS, ZIGZAG};
use crate::webp::vp8::tokens::{CAT_BASE, CAT_PROBS, CoeffProbs};
use crate::webp::vp8::transform::{dc_add_in_place, idct_add_in_place, iwht};
use crate::webp::vp8::trees::*;
use crate::webp::vp8::yuv::Planes;

/// Pixels of border around the luma plane, half as many around chroma.
const BORDER: usize = 32;

/// A decoded picture, whole macroblocks, with a border its edge pixels
/// repeat into once it serves as a reference.
#[derive(Default)]
pub struct Picture {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub stride: usize,
    pub uv_stride: usize,
    /// Index of pixel (0, 0) in `y`, and in `u` and `v`.
    pub y0: usize,
    pub uv0: usize,
    /// Luma size.
    pub w: usize,
    pub h: usize,
}

impl Picture {
    fn new(mbw: usize, mbh: usize) -> Self {
        let (w, h) = (mbw * 16, mbh * 16);
        let (stride, uv_stride) = (w + 2 * BORDER, w / 2 + BORDER);
        Self {
            y: vec![0; stride * (h + 2 * BORDER)],
            u: vec![0; uv_stride * (h / 2 + BORDER)],
            v: vec![0; uv_stride * (h / 2 + BORDER)],
            stride,
            uv_stride,
            y0: BORDER * stride + BORDER,
            uv0: BORDER / 2 * uv_stride + BORDER / 2,
            w,
            h,
        }
    }

    /// Repeats the edge pixels into the border.
    fn extend(&mut self) {
        fn plane(buf: &mut [u8], stride: usize, origin: usize, w: usize, h: usize, b: usize) {
            for r in 0..h {
                let o = origin + r * stride;
                let (first, last) = (buf[o], buf[o + w - 1]);
                buf[o - b..o].fill(first);
                buf[o + w..o + w + b].fill(last);
            }
            let top = origin - b;
            let bottom = top + (h - 1) * stride;
            for r in 1..=b {
                buf.copy_within(top..top + stride, top - r * stride);
                buf.copy_within(bottom..bottom + stride, bottom + r * stride);
            }
        }
        plane(&mut self.y, self.stride, self.y0, self.w, self.h, BORDER);
        plane(&mut self.u, self.uv_stride, self.uv0, self.w / 2, self.h / 2, BORDER / 2);
        plane(&mut self.v, self.uv_stride, self.uv0, self.w / 2, self.h / 2, BORDER / 2);
    }

    fn planes(&self) -> [RefPlane<'_>; 3] {
        let (cw, ch) = (self.w / 2, self.h / 2);
        [
            RefPlane { buf: &self.y, stride: self.stride, origin: self.y0, w: self.w, h: self.h, border: BORDER },
            RefPlane { buf: &self.u, stride: self.uv_stride, origin: self.uv0, w: cw, h: ch, border: BORDER / 2 },
            RefPlane { buf: &self.v, stride: self.uv_stride, origin: self.uv0, w: cw, h: ch, border: BORDER / 2 },
        ]
    }
}

/// A decoded frame: its picture in the decoder, whether it is shown, and
/// its visible size.
pub struct Decoded {
    pub picture: usize,
    pub show: bool,
    pub width: usize,
    pub height: usize,
    pub filter_level: u8,
    pub qi: usize,
}

/// Probabilities that persist from frame to frame.
#[derive(Clone)]
pub(crate) struct Probs {
    pub coeff: CoeffProbs,
    pub ymode: [u8; 4],
    pub uvmode: [u8; 3],
    pub mv: [[u8; 19]; 2],
}

impl Default for Probs {
    fn default() -> Self {
        Self { coeff: DEFAULT_COEFF_PROBS, ymode: YMODE_PROBS, uvmode: UV_MODE_PROBS, mv: MV_PROBS }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    /// The quantizer and filter values below came with this frame.
    pub update_data: bool,
    pub absolute: bool,
    pub quant: [i32; 4],
    pub filter: [i32; 4],
    pub probs: [u8; 3],
}

/// What frame headers carry from frame to frame.
#[derive(Clone, Default)]
pub(crate) struct Carried {
    pub probs: Probs,
    pub segmentation: Segmentation,
    pub ref_delta: [i32; 4],
    pub mode_delta: [i32; 4],
}

/// A frame header as read, with the probabilities the frame decodes with.
#[derive(Clone)]
pub(crate) struct FrameHeader {
    pub key: bool,
    pub version: u8,
    pub show: bool,
    /// Where the first partition starts, after the frame tag and a key
    /// frame's size, and its bytes.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))] // VA-API only
    pub first_at: usize,
    pub first_size: usize,
    /// A key frame's picture size.
    pub width: usize,
    pub height: usize,
    /// Key frames: whether samples need no clamping.
    pub no_clamping: bool,
    pub segmentation: Segmentation,
    pub simple_filter: bool,
    pub level: u8,
    pub sharpness: u8,
    /// Filter level deltas by reference and mode apply, and came with this frame.
    pub deltas: bool,
    pub deltas_update: bool,
    pub ref_delta: [i32; 4],
    pub mode_delta: [i32; 4],
    pub log2_parts: u8,
    /// The base quantizer index and the deltas of luma DC, Y2 DC, Y2 AC,
    /// chroma DC and chroma AC.
    pub qi: i32,
    pub qd: [i32; 5],
    pub refresh_golden: bool,
    pub refresh_alt: bool,
    pub refresh_last: bool,
    /// 1 from the last frame, 2 from the golden or altref one.
    pub copy_golden: u32,
    pub copy_alt: u32,
    /// By reference: intra, last, golden, altref.
    pub sign_bias: [bool; 4],
    pub refresh_entropy: bool,
    pub probs: Probs,
    pub skip_prob: Option<u8>,
    pub prob_intra: u8,
    pub prob_last: u8,
    pub prob_golden: u8,
    /// The token partitions: where each starts in the frame, and its bytes.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))] // VA-API only
    pub partitions: Vec<(usize, usize)>,
}

/// Dequantization factors of one segment, DC and AC: luma, the second order
/// block and chroma.
#[derive(Clone, Copy, Default)]
struct Quant {
    y1: [i32; 2],
    y2: [i32; 2],
    uv: [i32; 2],
}

/// What a frame's header says.
struct Header {
    key: bool,
    /// Bilinear sub-pixel filter, and whole-pixel chroma vectors.
    bilinear: bool,
    full_pixel: bool,
    simple_filter: bool,
    level: u8,
    /// Filter level deltas by reference and mode apply.
    deltas: bool,
    sharpness: u8,
    skip_prob: Option<u8>,
    prob_intra: u8,
    prob_last: u8,
    prob_golden: u8,
    sign_bias: [bool; 4],
}

const LAST: usize = 0;
const GOLDEN: usize = 1;
const ALTREF: usize = 2;
const NONE: usize = usize::MAX;

/// A VP8 decoder: frames in decoding order, each one picture.
pub struct Decoder {
    pictures: Vec<Picture>,
    /// The last, golden and altref pictures, by index.
    refs: [usize; 3],
    width: usize,
    height: usize,
    mbw: usize,
    mbh: usize,
    carried: Carried,
    /// Each macroblock's segment, kept while frames don't update it.
    segments: Vec<u8>,
    above: Vec<MbInfo>,
    row: Vec<MbInfo>,
    top_nz: Vec<[bool; 9]>,
    /// Filter level and inner edges of each macroblock of the last two rows.
    filters: [Vec<(u8, bool)>; 2],
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

/// A flag, then a magnitude of `bits` bits and its sign.
fn optional_signed(d: &mut BoolDecoder, bits: u32) -> i32 {
    if d.literal(1) == 0 {
        return 0;
    }
    let v = d.literal(bits) as i32;
    if d.literal(1) == 1 { -v } else { v }
}

/// Reads a frame's header with what the frames before it carried, which it
/// updates: the header, the first partition's decoder where the
/// macroblocks start, the token partitions' decoders, and the
/// probabilities to go back to after this frame when it keeps its own.
#[allow(clippy::type_complexity)]
pub(crate) fn read_header<'a>(
    c: &mut Carried,
    data: &'a [u8],
) -> Result<(FrameHeader, BoolDecoder<'a>, Vec<BoolDecoder<'a>>, Option<Probs>), String> {
    if data.len() < 3 {
        return Err("frame too short".into());
    }
    let tag = data[0] as u32 | (data[1] as u32) << 8 | (data[2] as u32) << 16;
    let key = tag & 1 == 0;
    let version = (tag >> 1) & 7;
    if version > 3 {
        return Err("unknown VP8 version".into());
    }
    let show = (tag >> 4) & 1 == 1;
    let first_size = (tag >> 5) as usize;
    let mut pos = 3;
    let (mut width, mut height) = (0, 0);
    if key {
        if data.len() < 10 {
            return Err("frame too short".into());
        }
        if data[3..6] != [0x9d, 0x01, 0x2a] {
            return Err("bad start code".into());
        }
        width = (u16::from_le_bytes([data[6], data[7]]) & 0x3fff) as usize;
        height = (u16::from_le_bytes([data[8], data[9]]) & 0x3fff) as usize;
        if width == 0 || height == 0 {
            return Err("empty frame".into());
        }
        pos = 10;
    }
    let p1 = data.get(pos..pos + first_size).ok_or("first partition past end")?;
    let mut d = BoolDecoder::new(p1);
    let mut no_clamping = false;
    if key {
        // Color space, and clamping: the decoder always clamps.
        d.literal(1);
        no_clamping = d.literal(1) == 1;
        c.segmentation = Segmentation::default();
        c.ref_delta = [0; 4];
        c.mode_delta = [0; 4];
    }

    let seg = &mut c.segmentation;
    seg.enabled = d.literal(1) == 1;
    seg.update_map = false;
    seg.update_data = false;
    if seg.enabled {
        seg.update_map = d.literal(1) == 1;
        seg.update_data = d.literal(1) == 1;
        if seg.update_data {
            seg.absolute = d.literal(1) == 1;
            for q in &mut seg.quant {
                *q = optional_signed(&mut d, 7);
            }
            for f in &mut seg.filter {
                *f = optional_signed(&mut d, 6);
            }
        }
        if seg.update_map {
            for p in &mut seg.probs {
                *p = if d.literal(1) == 1 { d.literal(8) as u8 } else { 255 };
            }
        }
    }

    let simple_filter = d.literal(1) == 1;
    let level = d.literal(6) as u8;
    let sharpness = d.literal(3) as u8;
    let deltas = d.literal(1) == 1;
    let deltas_update = deltas && d.literal(1) == 1;
    if deltas_update {
        // Deltas not sent keep their values.
        for delta in c.ref_delta.iter_mut().chain(&mut c.mode_delta) {
            if d.literal(1) == 1 {
                let v = d.literal(6) as i32;
                *delta = if d.literal(1) == 1 { -v } else { v };
            }
        }
    }
    let log2_parts = d.literal(2) as u8;
    let parts = 1usize << log2_parts;

    let qi = d.literal(7) as i32;
    let qd: [i32; 5] = std::array::from_fn(|_| optional_signed(&mut d, 4));

    let (mut refresh_golden, mut refresh_alt, mut refresh_last) = (true, true, true);
    let (mut copy_golden, mut copy_alt) = (0, 0);
    let mut sign_bias = [false; 4];
    let refresh_entropy;
    if key {
        refresh_entropy = d.literal(1) == 1;
    } else {
        refresh_golden = d.literal(1) == 1;
        refresh_alt = d.literal(1) == 1;
        if !refresh_golden {
            copy_golden = d.literal(2);
        }
        if !refresh_alt {
            copy_alt = d.literal(2);
        }
        sign_bias[1 + GOLDEN] = d.literal(1) == 1;
        sign_bias[1 + ALTREF] = d.literal(1) == 1;
        refresh_entropy = d.literal(1) == 1;
        refresh_last = d.literal(1) == 1;
    }
    if key {
        c.probs = Probs::default();
    }
    let saved = (!refresh_entropy).then(|| c.probs.clone());
    for t in 0..4 {
        for b in 0..8 {
            for k in 0..3 {
                for n in 0..11 {
                    if d.read(COEFF_UPDATE_PROBS[t][b][k][n]) {
                        c.probs.coeff[t][b][k][n] = d.literal(8) as u8;
                    }
                }
            }
        }
    }
    let skip_prob = (d.literal(1) == 1).then(|| d.literal(8) as u8);
    let (mut prob_intra, mut prob_last, mut prob_golden) = (0, 0, 0);
    if !key {
        prob_intra = d.literal(8) as u8;
        prob_last = d.literal(8) as u8;
        prob_golden = d.literal(8) as u8;
        if d.literal(1) == 1 {
            for p in &mut c.probs.ymode {
                *p = d.literal(8) as u8;
            }
        }
        if d.literal(1) == 1 {
            for p in &mut c.probs.uvmode {
                *p = d.literal(8) as u8;
            }
        }
        for (probs, updates) in c.probs.mv.iter_mut().zip(&MV_UPDATE_PROBS) {
            for (p, &u) in probs.iter_mut().zip(updates) {
                if d.read(u) {
                    let v = d.literal(7) as u8;
                    *p = if v > 0 { v << 1 } else { 1 };
                }
            }
        }
    }

    // Token partitions.
    let mut at = pos + first_size;
    let table = at;
    at += 3 * (parts - 1);
    let mut tokens = Vec::with_capacity(parts);
    let mut partitions = Vec::with_capacity(parts);
    for k in 0..parts {
        let size = if k + 1 < parts {
            let s = data.get(table + 3 * k..table + 3 * k + 3).ok_or("partition table past end")?;
            s[0] as usize | (s[1] as usize) << 8 | (s[2] as usize) << 16
        } else {
            data.len().checked_sub(at).ok_or("partitions past end")?
        };
        tokens.push(BoolDecoder::new(data.get(at..at + size).ok_or("partition past end")?));
        partitions.push((at, size));
        at += size;
    }

    let header = FrameHeader {
        key,
        version: version as u8,
        show,
        first_at: pos,
        first_size,
        width,
        height,
        no_clamping,
        segmentation: c.segmentation,
        simple_filter,
        level,
        sharpness,
        deltas,
        deltas_update,
        ref_delta: c.ref_delta,
        mode_delta: c.mode_delta,
        log2_parts,
        qi,
        qd,
        refresh_golden,
        refresh_alt,
        refresh_last,
        copy_golden,
        copy_alt,
        sign_bias,
        refresh_entropy,
        probs: c.probs.clone(),
        skip_prob,
        prob_intra,
        prob_last,
        prob_golden,
        partitions,
    };
    Ok((header, d, tokens, saved))
}

/// Band of each scan position, and of the position past the last.
const BANDS: [usize; 17] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0];

/// The size of a token past ONE, its sign not yet read.
#[inline(always)]
fn large_value(d: &mut BoolDecoder, p: &[u8; 11]) -> i32 {
    if !d.read(p[3]) {
        if !d.read(p[4]) { 2 } else { 3 + d.read(p[5]) as i32 }
    } else if !d.read(p[6]) {
        if !d.read(p[7]) { 5 + d.read(159) as i32 } else { 7 + 2 * d.read(165) as i32 + d.read(145) as i32 }
    } else {
        let cat = if !d.read(p[8]) { 2 + d.read(p[9]) as usize } else { 4 + d.read(p[10]) as usize };
        let mut extra = 0;
        for &pr in CAT_PROBS[cat] {
            extra = (extra << 1) | d.read(pr) as u32;
        }
        (CAT_BASE[cat] + extra) as i32
    }
}

/// Reads one block's tokens from scan position `first` into dequantized
/// raster coefficients. Returns the scan position past the last token.
#[inline(always)]
fn read_block(d: &mut BoolDecoder, probs: &[[[u8; 11]; 3]; 8], ctx: usize, first: usize, dq: [i32; 2], out: &mut [i16; 16]) -> usize {
    let mut n = first;
    let mut p = &probs[BANDS[n]][ctx];
    while n < 16 {
        if !d.read(p[0]) {
            return n;
        }
        while !d.read(p[1]) {
            n += 1;
            if n == 16 {
                return 16;
            }
            p = &probs[BANDS[n]][0];
        }
        let (v, next) = if !d.read(p[2]) { (1, 1) } else { (large_value(d, p), 2) };
        let v = if d.read(128) { -v } else { v };
        // Stored in 16 bits, as decoders keep coefficients.
        out[ZIGZAG[n]] = (v * dq[(n > 0) as usize]) as i16;
        n += 1;
        p = &probs[BANDS[n]][next];
    }
    16
}

/// A macroblock's coefficients, block by block (16 luma, 4 U, 4 V, then the
/// second order block), and how far each block's tokens went.
struct Coeffs {
    c: [[i16; 16]; 25],
    eob: [u8; 25],
}

impl Decoder {
    pub fn new() -> Self {
        Self {
            pictures: Vec::new(),
            refs: [NONE; 3],
            width: 0,
            height: 0,
            mbw: 0,
            mbh: 0,
            carried: Carried::default(),
            segments: Vec::new(),
            above: Vec::new(),
            row: Vec::new(),
            top_nz: Vec::new(),
            filters: [Vec::new(), Vec::new()],
        }
    }

    /// Forgets the references: decoding starts again at a key frame.
    pub fn reset(&mut self) {
        self.refs = [NONE; 3];
    }

    pub fn picture(&self, index: usize) -> &Picture {
        &self.pictures[index]
    }

    /// Decodes one frame.
    pub fn decode(&mut self, data: &[u8]) -> Result<Decoded, String> {
        if data.first().is_some_and(|tag| tag & 1 == 1) && self.refs[LAST] == NONE {
            return Err("no key frame yet".into());
        }
        let mut carried = std::mem::take(&mut self.carried);
        let read = read_header(&mut carried, data);
        self.carried = carried;
        let (fh, mut d, mut tokens, saved) = read?;
        if fh.key && (fh.width, fh.height) != (self.width, self.height) {
            self.resize(fh.width, fh.height);
        }
        let seg = fh.segmentation;
        let (qi, qd) = (fh.qi, fh.qd);
        let mut quant = [Quant::default(); 4];
        for (s, q) in quant.iter_mut().enumerate() {
            let base = match (seg.enabled, seg.absolute) {
                (false, _) => qi,
                (true, true) => seg.quant[s],
                (true, false) => qi + seg.quant[s],
            }
            .clamp(0, 127);
            let at = |delta: i32| (base + delta).clamp(0, 127) as usize;
            *q = Quant {
                y1: [DC_Q[at(qd[0])] as i32, AC_Q[at(0)] as i32],
                y2: [DC_Q[at(qd[1])] as i32 * 2, (AC_Q[at(qd[2])] as i32 * 155 / 100).max(8)],
                uv: [(DC_Q[at(qd[3])] as i32).min(132), AC_Q[at(qd[4])] as i32],
            };
        }
        let (key, level) = (fh.key, fh.level);
        let (refresh_golden, refresh_alt, refresh_last) = (fh.refresh_golden, fh.refresh_alt, fh.refresh_last);
        let (copy_golden, copy_alt, show) = (fh.copy_golden, fh.copy_alt, fh.show);

        let h = Header {
            key,
            bilinear: fh.version != 0,
            full_pixel: fh.version == 3,
            simple_filter: fh.simple_filter,
            level,
            deltas: fh.deltas,
            sharpness: fh.sharpness,
            skip_prob: fh.skip_prob,
            prob_intra: fh.prob_intra,
            prob_last: fh.prob_last,
            prob_golden: fh.prob_golden,
            sign_bias: fh.sign_bias,
        };

        // A picture no reference holds.
        let current = (0..4).find(|i| !self.refs.contains(i)).unwrap_or(3);
        let mut pic = std::mem::take(&mut self.pictures[current]);
        let result = self.decode_macroblocks(&h, &mut d, &mut tokens, &quant, &mut pic);
        self.pictures[current] = pic;
        if let Some(saved) = saved {
            self.carried.probs = saved;
        }
        result?;

        if refresh_golden || refresh_alt || refresh_last {
            self.pictures[current].extend();
        }
        if key {
            self.refs = [current; 3];
        } else {
            let old = self.refs;
            match copy_alt {
                1 => self.refs[ALTREF] = old[LAST],
                2 => self.refs[ALTREF] = old[GOLDEN],
                _ => {}
            }
            match copy_golden {
                1 => self.refs[GOLDEN] = old[LAST],
                2 => self.refs[GOLDEN] = self.refs[ALTREF],
                _ => {}
            }
            if refresh_golden {
                self.refs[GOLDEN] = current;
            }
            if refresh_alt {
                self.refs[ALTREF] = current;
            }
            if refresh_last {
                self.refs[LAST] = current;
            }
        }
        Ok(Decoded { picture: current, show, width: self.width, height: self.height, filter_level: level, qi: qi as usize })
    }

    fn resize(&mut self, width: usize, height: usize) {
        (self.width, self.height) = (width, height);
        (self.mbw, self.mbh) = (width.div_ceil(16), height.div_ceil(16));
        self.pictures = (0..4).map(|_| Picture::new(self.mbw, self.mbh)).collect();
        self.refs = [NONE; 3];
        self.segments = vec![0; self.mbw * self.mbh];
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_macroblocks(
        &mut self,
        h: &Header,
        d: &mut BoolDecoder,
        tokens: &mut [BoolDecoder],
        quant: &[Quant; 4],
        pic: &mut Picture,
    ) -> Result<(), String> {
        let (mbw, mbh) = (self.mbw, self.mbh);
        let seg = self.carried.segmentation;
        let refs = self.refs;
        let pictures = &self.pictures;
        // The references' planes; the current picture is none of them.
        let planes: [Option<[RefPlane; 3]>; 3] =
            std::array::from_fn(|r| (refs[r] != NONE && !h.key).then(|| pictures[refs[r]].planes()));

        // Filter levels by segment, reference and mode class, and their thresholds.
        let mut levels = [[[0u8; 4]; 4]; 4];
        for (s, by_ref) in levels.iter_mut().enumerate() {
            let mut base = h.level as i32;
            if seg.enabled {
                base = if seg.absolute { seg.filter[s] } else { base + seg.filter[s] }.clamp(0, 63);
            }
            for (r, by_mode) in by_ref.iter_mut().enumerate() {
                for (m, l) in by_mode.iter_mut().enumerate() {
                    let mut v = base;
                    if h.deltas {
                        v += self.carried.ref_delta[r];
                        // Mode classes: intra 0 subblock prediction, 1 the rest;
                        // inter 1 zero vector, 2 the others, 3 split.
                        if r > 0 || m == 0 {
                            v += self.carried.mode_delta[m];
                        }
                    }
                    *l = v.clamp(0, 63) as u8;
                }
            }
        }
        let limits: [Limits; 64] = std::array::from_fn(|l| filter::limits(l as u8, h.sharpness, h.key));

        self.above.clear();
        self.above.resize(mbw + 1, MbInfo::default());
        self.row.clear();
        self.row.resize(mbw + 1, MbInfo::default());
        self.top_nz.clear();
        self.top_nz.resize(mbw, [false; 9]);
        for f in &mut self.filters {
            f.clear();
            f.resize(mbw, (0, false));
        }
        let mut co = Coeffs { c: [[0; 16]; 25], eob: [0; 25] };

        for my in 0..mbh {
            let mut left_nz = [false; 9];
            let td = &mut tokens[my % tokens.len()];
            self.row[0] = MbInfo::default();
            for mx in 0..mbw {
                let i = my * mbw + mx;
                if seg.update_map {
                    let p = seg.probs;
                    self.segments[i] = if d.read(p[0]) { 2 + d.read(p[2]) as u8 } else { d.read(p[1]) as u8 };
                } else if h.key {
                    self.segments[i] = 0;
                }
                let segment = if seg.enabled { self.segments[i] as usize } else { 0 };
                let skip = h.skip_prob.is_some_and(|p| d.read(p));

                // Modes.
                let (above, left, above_left) = (self.above[mx + 1], self.row[mx], self.above[mx]);
                let mut info = MbInfo::default();
                let mut bmodes = [B_DC_PRED; 16];
                let mut uvmode = DC_PRED;
                let mut mvs = [Mv::ZERO; 16];
                let mut split = 0;
                if h.key {
                    info.ymode = read_tree(d, &KF_YMODE_TREE, &KF_YMODE_PROBS);
                    if info.ymode == B_PRED {
                        for b in 0..16 {
                            let a = if b < 4 { above.bottom_modes[b] } else { bmodes[b - 4] };
                            let l = if b & 3 == 0 { left.right_modes[b >> 2] } else { bmodes[b - 1] };
                            bmodes[b] = read_tree(d, &BMODE_TREE, &KF_BMODE_PROBS[a as usize][l as usize]);
                        }
                    } else {
                        bmodes = [implied_bmode(info.ymode); 16];
                    }
                    uvmode = read_tree(d, &UV_MODE_TREE, &KF_UV_MODE_PROBS);
                } else if !d.read(h.prob_intra) {
                    info.ymode = read_tree(d, &YMODE_TREE, &self.carried.probs.ymode);
                    if info.ymode == B_PRED {
                        for m in &mut bmodes {
                            *m = read_tree(d, &BMODE_TREE, &BMODE_PROBS);
                        }
                    }
                    uvmode = read_tree(d, &UV_MODE_TREE, &self.carried.probs.uvmode);
                } else {
                    info.ref_frame = if d.read(h.prob_last) { 2 + d.read(h.prob_golden) as u8 } else { 1 };
                    let (near, cnt) = inter::near_mvs(&above, &left, &above_left, info.ref_frame, &h.sign_bias);
                    let probs: [u8; 4] = std::array::from_fn(|k| MODE_CONTEXTS[cnt[k]][k]);
                    info.ymode = read_tree(d, &MV_REF_TREE, &probs);
                    let bounds = Bounds::new(mx, my, mbw, mbh);
                    info.mv = match info.ymode {
                        NEARESTMV => bounds.clamp(near[1]),
                        NEARMV => bounds.clamp(near[2]),
                        ZEROMV => Mv::ZERO,
                        NEWMV => inter::read_mv(d, &self.carried.probs.mv) + bounds.clamp(near[0]),
                        _ => {
                            let best = bounds.clamp(near[0]);
                            (split, mvs) = inter::read_split(d, &above, &left, best, &self.carried.probs.mv);
                            mvs[15]
                        }
                    };
                    if info.ymode != SPLITMV {
                        mvs = [info.mv; 16];
                    }
                }
                for k in 0..4 {
                    info.bottom[k] = mvs[12 + k];
                    info.right[k] = mvs[4 * k + 3];
                    info.bottom_modes[k] = bmodes[12 + k];
                    info.right_modes[k] = bmodes[4 * k + 3];
                }
                self.row[mx + 1] = info;

                // Tokens.
                let has_y2 = info.ymode != B_PRED && info.ymode != SPLITMV;
                let t = &mut self.top_nz[mx];
                let mut any = false;
                co.eob = [0; 25];
                if skip {
                    t[..8].fill(false);
                    left_nz[..8].fill(false);
                    if has_y2 {
                        t[8] = false;
                        left_nz[8] = false;
                    }
                } else {
                    let q = &quant[segment];
                    let probs = &self.carried.probs.coeff;
                    let first = if has_y2 {
                        let eob = read_block(td, &probs[1], t[8] as usize + left_nz[8] as usize, 0, q.y2, &mut co.c[24]);
                        let nz = eob > 0;
                        (t[8], left_nz[8]) = (nz, nz);
                        co.eob[24] = eob as u8;
                        any |= nz;
                        1
                    } else {
                        0
                    };
                    let ty = if has_y2 { 0 } else { 3 };
                    for b in 0..16 {
                        let (bx, by) = (b & 3, b >> 2);
                        let ctx = t[bx] as usize + left_nz[by] as usize;
                        let eob = read_block(td, &probs[ty], ctx, first, q.y1, &mut co.c[b]);
                        let nz = eob > first;
                        (t[bx], left_nz[by]) = (nz, nz);
                        co.eob[b] = eob as u8;
                        any |= nz;
                    }
                    for b in 16..24 {
                        let k = (b - 16) >> 2;
                        let (bx, by) = (b & 1, (b >> 1) & 1);
                        let (ti, li) = (4 + 2 * k + bx, 4 + 2 * k + by);
                        let eob = read_block(td, &probs[2], t[ti] as usize + left_nz[li] as usize, 0, q.uv, &mut co.c[b]);
                        let nz = eob > 0;
                        (t[ti], left_nz[li]) = (nz, nz);
                        co.eob[b] = eob as u8;
                        any |= nz;
                    }
                }

                // Prediction and residual.
                if has_y2 && co.eob[24] > 0 {
                    let block: [i32; 16] = std::array::from_fn(|k| co.c[24][k] as i32);
                    let dc = iwht(&block);
                    for b in 0..16 {
                        co.c[b][0] = dc[b] as i16;
                        if dc[b] != 0 && co.eob[b] == 0 {
                            co.eob[b] = 1;
                        }
                    }
                }
                let (x0, y0) = (mx * 16, my * 16);
                let yo = pic.y0 + y0 * pic.stride + x0;
                let co0 = pic.uv0 + my * 8 * pic.uv_stride + mx * 8;
                if info.ref_frame == 0 {
                    intra_luma(pic, mx, my, mbw, info.ymode, &bmodes, &co);
                    intra_chroma(pic, mx, my, uvmode, &co);
                } else {
                    let [ry, ru, rv] = planes[info.ref_frame as usize - 1].as_ref().ok_or("missing reference")?;
                    if info.ymode != SPLITMV {
                        inter::predict::<16, 16>(ry, x0, y0, info.mv, h.bilinear, &mut pic.y, yo, pic.stride);
                    } else if split < 3 {
                        for (q, b) in [0, 2, 8, 10].into_iter().enumerate() {
                            let (x, y) = (8 * (q & 1), 8 * (q >> 1));
                            let o = yo + y * pic.stride + x;
                            inter::predict::<8, 8>(ry, x0 + x, y0 + y, mvs[b], h.bilinear, &mut pic.y, o, pic.stride);
                        }
                    } else {
                        for (b, &mv) in mvs.iter().enumerate() {
                            let (x, y) = (4 * (b & 3), 4 * (b >> 2));
                            let o = yo + y * pic.stride + x;
                            inter::predict::<4, 4>(ry, x0 + x, y0 + y, mv, h.bilinear, &mut pic.y, o, pic.stride);
                        }
                    }
                    let (cx, cy) = (mx * 8, my * 8);
                    let cs = pic.uv_stride;
                    if info.ymode != SPLITMV {
                        let mut c = info.mv;
                        c.x = (c.x + 1 + (c.x >> 31) * 2) / 2;
                        c.y = (c.y + 1 + (c.y >> 31) * 2) / 2;
                        if h.full_pixel {
                            (c.x, c.y) = (c.x & !7, c.y & !7);
                        }
                        inter::predict::<8, 8>(ru, cx, cy, c, h.bilinear, &mut pic.u, co0, cs);
                        inter::predict::<8, 8>(rv, cx, cy, c, h.bilinear, &mut pic.v, co0, cs);
                    } else {
                        for (q, b) in [0, 2, 8, 10].into_iter().enumerate() {
                            let sum = mvs[b] + mvs[b + 1] + mvs[b + 4] + mvs[b + 5];
                            let avg = |v: i32| {
                                let v = (if v < 0 { v - 4 } else { v + 4 }) / 8;
                                if h.full_pixel { v & !7 } else { v }
                            };
                            let c = Mv { x: avg(sum.x), y: avg(sum.y) };
                            let (x, y) = (4 * (q & 1), 4 * (q >> 1));
                            let o = co0 + y * cs + x;
                            inter::predict::<4, 4>(ru, cx + x, cy + y, c, h.bilinear, &mut pic.u, o, cs);
                            inter::predict::<4, 4>(rv, cx + x, cy + y, c, h.bilinear, &mut pic.v, o, cs);
                        }
                    }
                    for b in 0..16 {
                        let o = yo + 4 * (b >> 2) * pic.stride + 4 * (b & 3);
                        residual(&co, b, &mut pic.y, o, pic.stride);
                    }
                    for b in 16..24 {
                        let k = b - 16;
                        let o = co0 + 4 * ((k >> 1) & 1) * pic.uv_stride + 4 * (k & 1);
                        let plane = if k < 4 { &mut pic.u } else { &mut pic.v };
                        residual(&co, b, plane, o, pic.uv_stride);
                    }
                }
                if co.eob.iter().any(|&e| e > 0) {
                    co.c = [[0; 16]; 25];
                }

                // The filter level: by segment, reference and mode.
                let class = match info.ymode {
                    B_PRED => 0,
                    ZEROMV => 1,
                    SPLITMV => 3,
                    m if m >= NEARESTMV => 2,
                    _ => 1,
                };
                let inner = any || info.ymode == B_PRED || info.ymode == SPLITMV;
                self.filters[my & 1][mx] = (levels[segment][info.ref_frame as usize][class], inner);
            }
            std::mem::swap(&mut self.above, &mut self.row);
            if d.overrun() > 2 || td.overrun() > 2 {
                return Err("the VP8 data ends early".into());
            }
            if h.level > 0 && my > 0 {
                self.filter_row(pic, my - 1, h, &limits);
            }
        }
        if h.level > 0 {
            self.filter_row(pic, mbh - 1, h, &limits);
        }
        Ok(())
    }

    fn filter_row(&self, pic: &mut Picture, my: usize, h: &Header, limits: &[Limits; 64]) {
        for (mx, &(level, inner)) in self.filters[my & 1].iter().enumerate() {
            if level == 0 {
                continue;
            }
            let lim = limits[level as usize];
            let e = Edges { left: mx > 0, top: my > 0, inner };
            let yo = pic.y0 + my * 16 * pic.stride + mx * 16;
            if h.simple_filter {
                filter::filter_mb_simple(&mut pic.y, pic.stride, yo, lim, e);
            } else {
                let co = pic.uv0 + my * 8 * pic.uv_stride + mx * 8;
                filter::filter_mb(&mut pic.y, pic.stride, yo, &mut pic.u, &mut pic.v, pic.uv_stride, co, lim, e);
            }
        }
    }
}

/// Adds block `b`'s residual to the 4x4 pixels at `o`.
#[inline(always)]
fn residual(co: &Coeffs, b: usize, plane: &mut [u8], o: usize, stride: usize) {
    match co.eob[b] {
        0 => {}
        1 => dc_add_in_place(co.c[b][0], plane, o, stride),
        _ => idct_add_in_place(&co.c[b], plane, o, stride),
    }
}

/// Predicts and reconstructs an intra macroblock's luma. Edges outside the
/// frame read 127 above and 129 to the left.
fn intra_luma(pic: &mut Picture, mx: usize, my: usize, mbw: usize, ymode: u8, bmodes: &[u8; 16], co: &Coeffs) {
    let s = pic.stride;
    let yo = pic.y0 + my * 16 * s + mx * 16;
    // Row 0: the corner, 16 pixels above and 4 above-right; column 0: the left.
    const W: usize = 21;
    let mut cv = [0u8; 17 * W];
    if my == 0 {
        cv[..W].fill(127);
    } else {
        cv[0] = if mx == 0 { 129 } else { pic.y[yo - s - 1] };
        cv[1..17].copy_from_slice(&pic.y[yo - s..yo - s + 16]);
        if mx + 1 == mbw {
            let v = cv[16];
            cv[17..21].fill(v);
        } else {
            cv[17..21].copy_from_slice(&pic.y[yo - s + 16..yo - s + 20]);
        }
    }
    for r in 0..16 {
        cv[(r + 1) * W] = if mx == 0 { 129 } else { pic.y[yo + r * s - 1] };
    }
    if ymode == B_PRED {
        for (b, &mode) in bmodes.iter().enumerate() {
            let (bx, by) = (b & 3, b >> 2);
            let top = 4 * by * W + 4 * bx;
            let mut a = [0u8; 8];
            a[..4].copy_from_slice(&cv[top + 1..top + 5]);
            // The right column takes its above-right from the macroblock row above.
            let ar = if bx == 3 { 17 } else { top + 5 };
            a[4..].copy_from_slice(&cv[ar..ar + 4]);
            let l: [u8; 4] = std::array::from_fn(|r| cv[top + (r + 1) * W]);
            let mut pred = [0u8; 16];
            predict_sub(mode, &a, &l, cv[top], &mut pred);
            for r in 0..4 {
                cv[top + (r + 1) * W + 1..][..4].copy_from_slice(&pred[4 * r..4 * r + 4]);
            }
            residual(co, b, &mut cv, top + W + 1, W);
        }
        for r in 0..16 {
            pic.y[yo + r * s..][..16].copy_from_slice(&cv[(r + 1) * W + 1..][..16]);
        }
    } else {
        let above: [u8; 16] = std::array::from_fn(|i| cv[1 + i]);
        let left: [u8; 16] = std::array::from_fn(|r| cv[(r + 1) * W]);
        let mut pred = [0u8; 256];
        predict_block(ymode, 16, &above, &left, cv[0], my > 0, mx > 0, &mut pred);
        for r in 0..16 {
            pic.y[yo + r * s..][..16].copy_from_slice(&pred[16 * r..16 * r + 16]);
        }
        for b in 0..16 {
            residual(co, b, &mut pic.y, yo + 4 * (b >> 2) * s + 4 * (b & 3), s);
        }
    }
}

/// Predicts and reconstructs an intra macroblock's chroma.
fn intra_chroma(pic: &mut Picture, mx: usize, my: usize, mode: u8, co: &Coeffs) {
    let s = pic.uv_stride;
    let o = pic.uv0 + my * 8 * s + mx * 8;
    for (k, plane) in [&mut pic.u, &mut pic.v].into_iter().enumerate() {
        let mut above = [127u8; 8];
        let mut left = [129u8; 8];
        let mut corner = 127;
        if my > 0 {
            above.copy_from_slice(&plane[o - s..o - s + 8]);
            corner = if mx == 0 { 129 } else { plane[o - s - 1] };
        }
        if mx > 0 {
            for (r, l) in left.iter_mut().enumerate() {
                *l = plane[o + r * s - 1];
            }
        }
        let mut pred = [0u8; 64];
        predict_block(mode, 8, &above, &left, corner, my > 0, mx > 0, &mut pred);
        for r in 0..8 {
            plane[o + r * s..][..8].copy_from_slice(&pred[8 * r..8 * r + 8]);
        }
        for b in 0..4 {
            residual(co, 16 + 4 * k + b, plane, o + 4 * (b >> 1) * s + 4 * (b & 1), s);
        }
    }
}

/// A decoded key frame.
pub struct Frame {
    pub width: usize,
    pub height: usize,
    /// Filtered planes, padded to whole macroblocks.
    pub planes: Planes,
    /// The frame header's loop filter level and quantizer index.
    #[cfg_attr(not(test), allow(dead_code))]
    pub filter_level: u8,
    #[cfg_attr(not(test), allow(dead_code))]
    pub qi: usize,
}

/// Decodes a lone VP8 key frame, as WebP holds one.
pub fn decode_frame(data: &[u8]) -> Result<Frame, String> {
    if data.first().is_some_and(|b| b & 1 != 0) {
        return Err("not a key frame".into());
    }
    let mut dec = Decoder::new();
    let f = dec.decode(data)?;
    let p = dec.picture(f.picture);
    let (mbw, mbh) = (p.w / 16, p.h / 16);
    let mut planes = Planes::new(mbw, mbh);
    let (ys, cs) = (planes.y_stride(), planes.uv_stride());
    for (y, row) in planes.y.chunks_exact_mut(ys).enumerate() {
        row.copy_from_slice(&p.y[p.y0 + y * p.stride..][..ys]);
    }
    for (y, (u, v)) in planes.u.chunks_exact_mut(cs).zip(planes.v.chunks_exact_mut(cs)).enumerate() {
        u.copy_from_slice(&p.u[p.uv0 + y * p.uv_stride..][..cs]);
        v.copy_from_slice(&p.v[p.uv0 + y * p.uv_stride..][..cs]);
    }
    Ok(Frame { width: f.width, height: f.height, planes, filter_level: f.filter_level, qi: f.qi })
}
/// An ALPH chunk's payload as a `w` x `h` alpha plane.
pub fn decode_alpha(chunk: &[u8], w: usize, h: usize) -> Result<Vec<u8>, String> {
    let header = *chunk.first().ok_or("empty alpha chunk")?;
    let (method, filter) = (header & 3, (header >> 2) & 3);
    let mut a = match method {
        0 => chunk[1..].get(..w * h).ok_or("alpha chunk too short")?.to_vec(),
        1 => crate::webp::vp8l::decode_stream(&chunk[1..], w, h)?.iter().map(|p| (p >> 8) as u8).collect(),
        _ => return Err("unknown alpha compression".into()),
    };
    if filter == 0 {
        return Ok(a);
    }
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let pred = match (filter, x, y) {
                (_, 0, 0) => 0,
                (_, 0, _) => a[i - w],
                (_, _, 0) => a[i - 1],
                (1, _, _) => a[i - 1],
                (2, _, _) => a[i - w],
                _ => (a[i - 1] as i32 + a[i - w] as i32 - a[i - w - 1] as i32).clamp(0, 255) as u8,
            };
            a[i] = a[i].wrapping_add(pred);
        }
    }
    Ok(a)
}

/// What the tests read back from a lossy file the encoder wrote.
#[cfg(test)]
pub struct Lossy {
    pub width: usize,
    pub height: usize,
    pub planes: Planes,
    pub alpha: Option<Vec<u8>>,
    pub filter_level: u8,
    pub qi: usize,
}

/// Reads a lossy file in exactly the layout the encoder writes.
#[cfg(test)]
pub fn decode_webp(data: &[u8]) -> Result<Lossy, String> {
    let u32le = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    if data.len() < 12 || &data[..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        return Err("not a WebP file".into());
    }
    if u32le(&data[4..]) as usize + 8 != data.len() {
        return Err("RIFF size mismatch".into());
    }
    let mut pos = 12;
    let (mut alpha_chunk, mut frame, mut vp8x) = (None, None, None);
    while pos + 8 <= data.len() {
        let tag = &data[pos..pos + 4];
        let size = u32le(&data[pos + 4..]) as usize;
        let body = data.get(pos + 8..pos + 8 + size).ok_or("chunk past end")?;
        match tag {
            b"VP8X" => vp8x = Some(body),
            b"ALPH" => alpha_chunk = Some(body),
            b"VP8 " => frame = Some(body),
            _ => return Err(format!("unexpected chunk {tag:?}")),
        }
        pos += 8 + size + (size & 1);
    }
    if pos != data.len() {
        return Err("trailing bytes".into());
    }
    let f = decode_frame(frame.ok_or("no VP8 chunk")?)?;
    if let Some(x) = vp8x {
        if x.len() != 10 || x[0] != 0x10 {
            return Err("unexpected VP8X".into());
        }
        let w = (x[4] as usize | (x[5] as usize) << 8 | (x[6] as usize) << 16) + 1;
        let h = (x[7] as usize | (x[8] as usize) << 8 | (x[9] as usize) << 16) + 1;
        if (w, h) != (f.width, f.height) {
            return Err("canvas size differs from frame size".into());
        }
    } else if alpha_chunk.is_some() {
        return Err("ALPH without VP8X".into());
    }
    let alpha = match alpha_chunk {
        Some(a) => Some(decode_alpha(a, f.width, f.height)?),
        None => None,
    };
    Ok(Lossy { width: f.width, height: f.height, planes: f.planes, alpha, filter_level: f.filter_level, qi: f.qi })
}
