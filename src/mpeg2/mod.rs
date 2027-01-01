//! MPEG-1 and MPEG-2 video decoding on the CPU, written from ITU-T H.262
//! (Main and 4:2:2 profiles: 4:2:0 and 4:2:2, 8-bit, frame and field
//! pictures) and ISO/IEC 11172-2 (MPEG-1, D-pictures included). Headers and
//! the picture order are kept here; the slices of a picture are decoded in
//! parallel straight into its frame.

mod bits;
mod idct;
mod mc;
mod packetizer;
mod slice;
#[cfg(test)]
mod tests;
mod vlc;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::bitstream::{find_start, Signal};
use bits::Bits;
use mc::Plane;
pub(crate) use slice::{B, D, FRAME, I, P, TOP};

pub(crate) use packetizer::Packetizer;

pub(crate) const SEQUENCE: u8 = 0xb3;
pub(crate) const EXTENSION: u8 = 0xb5;
pub(crate) const SEQUENCE_END: u8 = 0xb7;
pub(crate) const GROUP: u8 = 0xb8;

/// Whether the first picture that starts in `data` is an I-picture.
pub(crate) fn starts_intra(data: &[u8]) -> bool {
    let mut at = 0;
    while let Some((_, body)) = find_start(data, at) {
        if data.get(body) == Some(&0) {
            return data.get(body + 2).is_some_and(|b| (b >> 3) & 7 == I);
        }
        at = body;
    }
    false
}

/// The sequence header `data`'s headers start with and the extensions after
/// it, as containers keep them for the decoder; `None` if a picture comes
/// first.
pub(crate) fn sequence_headers(data: &[u8]) -> Option<Vec<u8>> {
    let mut at = 0;
    let mut from = None;
    while let Some((start, body)) = find_start(data, at) {
        let code = *data.get(body)?;
        match (from, code) {
            (None, SEQUENCE) => from = Some(start),
            (Some(_), EXTENSION) => {}
            (Some(from), _) => return Some(data[from..start].to_vec()),
            // A picture or a slice before any sequence header.
            (None, 0..=0xaf) => return None,
            (None, _) => {}
        }
        at = body;
    }
    from.map(|from| data[from..].to_vec())
}

/// Whether sequence headers from [`sequence_headers`] are MPEG-1's: no
/// sequence extension follows.
pub(crate) fn is_mpeg1(headers: &[u8]) -> bool {
    let mut at = 0;
    while let Some((_, body)) = find_start(headers, at) {
        if headers.get(body) == Some(&EXTENSION) && headers.get(body + 1).is_some_and(|b| b >> 4 == 1) {
            return false;
        }
        at = body;
    }
    true
}

/// Frames per second by `frame_rate_code`, as a fraction.
const FRAME_RATES: [(u32, u32); 9] =
    [(0, 1), (24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1), (50, 1), (60000, 1001), (60, 1)];

/// The default intra matrix of 6.3.11, in natural order.
pub(crate) const DEFAULT_INTRA: [u8; 64] = [
    8, 16, 19, 22, 26, 27, 29, 34, 16, 16, 22, 24, 27, 29, 34, 37, 19, 22, 26, 27, 29, 34, 34, 38, 22, 22, 26, 27, 29, 34,
    37, 40, 22, 26, 27, 29, 32, 35, 40, 48, 26, 27, 29, 32, 35, 40, 48, 58, 26, 27, 29, 34, 38, 46, 56, 69, 27, 29, 35,
    38, 46, 56, 69, 83,
];

/// `scan[alternate_scan][v][u]` of Figures 7-2 and 7-3: the scan index of each place.
const SCANS: [[u8; 64]; 2] = [
    [
        0, 1, 5, 6, 14, 15, 27, 28, 2, 4, 7, 13, 16, 26, 29, 42, 3, 8, 12, 17, 25, 30, 41, 43, 9, 11, 18, 24, 31, 40, 44,
        53, 10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60, 21, 34, 37, 47, 50, 56, 59, 61, 35, 36, 48,
        49, 57, 58, 62, 63,
    ],
    [
        0, 4, 6, 20, 22, 36, 38, 52, 1, 5, 7, 21, 23, 37, 39, 53, 2, 8, 19, 24, 34, 40, 50, 54, 3, 9, 18, 25, 35, 41, 51,
        55, 10, 17, 26, 30, 42, 46, 56, 60, 11, 16, 27, 31, 43, 47, 57, 61, 12, 15, 28, 32, 44, 48, 58, 62, 13, 14, 29,
        33, 45, 49, 59, 63,
    ],
];

/// The place of each scan index.
pub(crate) fn places(alternate: bool) -> [u8; 64] {
    let mut out = [0; 64];
    for (place, &n) in SCANS[alternate as usize].iter().enumerate() {
        out[n as usize] = place as u8;
    }
    out
}

/// A matrix sent in zigzag order, in natural order.
fn matrix(b: &mut Bits) -> [u8; 64] {
    let zigzag = places(false);
    let mut out = [0; 64];
    for &place in &zigzag {
        out[place as usize] = (b.read(8) as u8).max(1);
    }
    out
}

/// The sequence header and its extensions.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Sequence {
    pub width: u32,
    pub height: u32,
    pub aspect: u8,
    pub frame_rate: (u32, u32),
    /// No sequence extension: MPEG-1.
    pub mpeg1: bool,
    pub progressive: bool,
    /// 1 for 4:2:0, 2 for 4:2:2, 3 for 4:4:4.
    pub chroma_format: u8,
    pub display: Option<(u32, u32)>,
    /// Colour primaries, transfer and matrix, numbered as H.273 numbers them.
    pub colour: Option<(u8, u8, u8)>,
}

impl Sequence {
    /// Parses a sequence header's body; the matrices it loads go to `quant`.
    pub(crate) fn parse(body: &[u8], quant: &mut [[u8; 64]; 4]) -> Option<Self> {
        let mut b = Bits::new(body);
        let width = b.read(12);
        let height = b.read(12);
        let aspect = b.read(4) as u8;
        let rate = b.read(4) as usize;
        b.skip(18 + 1 + 10 + 1);
        let intra = if b.bit() { matrix(&mut b) } else { DEFAULT_INTRA };
        let non_intra = if b.bit() { matrix(&mut b) } else { [16; 64] };
        *quant = [intra, non_intra, intra, non_intra];
        if width == 0 || height == 0 || b.left() < 0 {
            return None;
        }
        let frame_rate = FRAME_RATES.get(rate).copied().filter(|r| r.0 > 0).unwrap_or((25, 1));
        Some(Self {
            width,
            height,
            aspect,
            frame_rate,
            mpeg1: true,
            progressive: true,
            chroma_format: 1,
            display: None,
            colour: None,
        })
    }

    /// Takes the sequence extension after its identifier.
    fn extend(&mut self, b: &mut Bits) {
        b.skip(8);
        self.progressive = b.bit();
        self.chroma_format = b.read(2) as u8;
        self.width |= b.read(2) << 12;
        self.height |= b.read(2) << 12;
        b.skip(12 + 1 + 8 + 1);
        let (n, d) = (b.read(2) + 1, b.read(5) + 1);
        self.frame_rate = (self.frame_rate.0 * n, self.frame_rate.1 * d);
        self.mpeg1 = false;
    }

    /// Macroblocks across and down a frame.
    pub(crate) fn mb_size(&self) -> (usize, usize) {
        let across = self.width.div_ceil(16) as usize;
        let down = if self.progressive { self.height.div_ceil(16) } else { 2 * self.height.div_ceil(32) };
        (across, down as usize)
    }

    /// 100 ns units a frame shows for.
    pub(crate) fn frame_period(&self) -> f64 {
        let (n, d) = self.frame_rate;
        1e7 * d as f64 / n.max(1) as f64
    }

    /// The colours and pixel shape pictures are shown with.
    pub(crate) fn signal(&self) -> Signal {
        let mut signal = Signal::default();
        if let Some((primaries, transfer, matrix)) = self.colour {
            (signal.primaries, signal.transfer, signal.matrix) = (primaries, transfer, matrix);
        }
        let (w, h) = self.display.filter(|d| d.0 > 0 && d.1 > 0).unwrap_or((self.width, self.height));
        let (num, den) = if self.mpeg1 {
            // Pixel height to width, times 10000.
            const MPEG1: [u64; 15] =
                [0, 10000, 6735, 7031, 7615, 8055, 8437, 8935, 9157, 9815, 10255, 10695, 10950, 11575, 12015];
            (10000, MPEG1.get(self.aspect as usize).copied().filter(|&v| v > 0).unwrap_or(10000))
        } else {
            match self.aspect {
                2 => (4 * h as u64, 3 * w as u64),
                3 => (16 * h as u64, 9 * w as u64),
                4 => (221 * h as u64, 100 * w as u64),
                _ => (1, 1),
            }
        };
        let g = gcd(num, den).max(1);
        signal.sample_aspect = ((num / g) as u32, (den / g) as u32);
        signal
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// A slice of the data being decoded: its start code and where its body
/// starts and ends.
type Unit = (u8, usize, usize);

/// The picture header and picture coding extension.
#[derive(Clone, Debug)]
pub(crate) struct Header {
    pub kind: u8,
    pub full_pel: [bool; 2],
    pub f_code: [[u8; 2]; 2],
    pub intra_dc_precision: u8,
    pub structure: u8,
    pub top_field_first: bool,
    pub frame_pred_frame_dct: bool,
    pub concealment: bool,
    pub q_scale_type: bool,
    pub intra_vlc: bool,
    pub alternate_scan: bool,
    pub repeat_first_field: bool,
    pub progressive_frame: bool,
    /// The picture coding extension came.
    pub extended: bool,
    pub time: Option<i64>,
}

impl Header {
    pub(crate) fn parse(body: &[u8]) -> Option<Self> {
        let mut b = Bits::new(body);
        b.skip(10);
        let kind = b.read(3) as u8;
        b.skip(16);
        let mut full_pel = [false; 2];
        let mut f_code = [[15; 2]; 2];
        for s in 0..2 {
            if kind == P + s as u8 || kind == B {
                if s == 1 && kind != B {
                    break;
                }
                full_pel[s] = b.bit();
                let code = b.read(3) as u8;
                f_code[s] = [code; 2];
            }
        }
        if !(I..=D).contains(&kind) || b.left() < 0 {
            return None;
        }
        Some(Self {
            kind,
            full_pel,
            f_code,
            intra_dc_precision: 0,
            structure: FRAME,
            top_field_first: true,
            frame_pred_frame_dct: true,
            concealment: false,
            q_scale_type: false,
            intra_vlc: false,
            alternate_scan: false,
            repeat_first_field: false,
            progressive_frame: true,
            extended: false,
            time: None,
        })
    }

    /// Reads the picture coding extension after its identifier.
    fn coding_extension(&mut self, b: &mut Bits) {
        for code in self.f_code.as_flattened_mut() {
            *code = b.read(4) as u8;
        }
        self.intra_dc_precision = b.read(2) as u8;
        self.structure = b.read(2) as u8;
        self.top_field_first = b.bit();
        self.frame_pred_frame_dct = b.bit();
        self.concealment = b.bit();
        self.q_scale_type = b.bit();
        self.intra_vlc = b.bit();
        self.alternate_scan = b.bit();
        self.repeat_first_field = b.bit();
        b.skip(1);
        self.progressive_frame = b.bit();
        self.extended = true;
    }
}

/// Takes an extension: the sequence's to `next`, quantiser matrices to
/// `quant`, the picture coding extension to `picture`.
pub(crate) fn extension(
    unit: &[u8],
    in_picture: bool,
    next: &mut Option<Sequence>,
    current: Option<&Sequence>,
    quant: &mut [[u8; 64]; 4],
    picture: Option<&mut Header>,
) {
    let mut b = Bits::new(unit);
    let id = b.read(4);
    match (id, in_picture) {
        (1, false) => {
            if let Some(s) = next {
                s.extend(&mut b);
            }
        }
        (2, false) => {
            if let Some(s) = next {
                b.skip(3);
                if b.bit() {
                    s.colour = Some((b.read(8) as u8, b.read(8) as u8, b.read(8) as u8));
                }
                let w = b.read(14);
                b.skip(1);
                s.display = Some((w, b.read(14)));
            }
        }
        (3, _) => {
            let chroma = next.as_ref().or(current).map_or(1, |s| s.chroma_format);
            let q = quant;
            if b.bit() {
                q[0] = matrix(&mut b);
                q[2] = q[0];
            }
            if b.bit() {
                q[1] = matrix(&mut b);
                q[3] = q[1];
            }
            if chroma > 1 {
                if b.bit() {
                    q[2] = matrix(&mut b);
                }
                if b.bit() {
                    q[3] = matrix(&mut b);
                }
            }
        }
        (8, true) => {
            if let Some(h) = picture {
                h.coding_extension(&mut b);
            }
        }
        _ => {}
    }
}

/// `closed_gop` and `broken_link` of a group of pictures header.
pub(crate) fn group(unit: &[u8]) -> (bool, bool) {
    let mut b = Bits::new(unit);
    b.skip(25);
    (b.bit(), b.bit())
}

/// A slice header, as GPU decoders take it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SliceHead {
    /// Macroblock row, of the field in a field picture.
    pub row: usize,
    /// The first macroblock's place in the row: one less than its
    /// address increment, past the row's end in some MPEG-1 slices.
    pub column: usize,
    pub quantiser: u8,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))] // VA-API only
    pub intra: bool,
    /// Bits after the start code before the first macroblock.
    pub bits: usize,
}

/// Reads a slice header from the bytes after its start code `code`, and
/// the first macroblock's address increment; `tall` when the sequence is
/// over 2800 lines.
pub(crate) fn slice_head(mpeg1: bool, tall: bool, code: u8, data: &[u8]) -> Option<SliceHead> {
    slice::head(mpeg1, tall, code as usize - 1, data)
}

/// A frame's samples: Y, then Cb and Cr, each plane macroblock aligned.
pub(crate) struct Buf {
    /// Owns the samples, which are only reached through `ptr`.
    _mem: Vec<u8>,
    ptr: *mut u8,
    pub width: usize,
    pub height: usize,
    pub chroma_width: usize,
    pub chroma_height: usize,
}

// SAFETY: The samples are written only while the frame is decoded, by the
// tasks of one picture at a time, and read once it is done.
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    fn new(width: usize, height: usize, chroma_format: u8) -> Self {
        let (chroma_width, chroma_height) = match chroma_format {
            1 => (width / 2, height / 2),
            2 => (width / 2, height),
            _ => (width, height),
        };
        let mut mem = vec![128u8; width * height + 2 * chroma_width * chroma_height];
        let ptr = mem.as_mut_ptr();
        Self { _mem: mem, ptr, width, height, chroma_width, chroma_height }
    }

    fn planes(&self) -> [Plane; 3] {
        let luma = self.width * self.height;
        let chroma = self.chroma_width * self.chroma_height;
        let plane = |at: usize, width, height| Plane {
            // SAFETY: Inside the allocation.
            ptr: unsafe { self.ptr.add(at) },
            stride: width,
            width,
            height,
        };
        [
            plane(0, self.width, self.height),
            plane(luma, self.chroma_width, self.chroma_height),
            plane(luma + chroma, self.chroma_width, self.chroma_height),
        ]
    }

    /// Plane `i`, 0 for Y, 1 for Cb and 2 for Cr, rows `stride(i)` apart.
    pub fn plane(&self, i: usize) -> &[u8] {
        let p = self.planes()[i];
        // SAFETY: Inside the allocation; read only once decoded.
        unsafe { std::slice::from_raw_parts(p.ptr, p.stride * p.height) }
    }
}

/// A decoded frame, in display order.
pub(crate) struct Decoded {
    pub buf: Arc<Buf>,
    /// The visible size.
    pub width: u32,
    pub height: u32,
    pub chroma_format: u8,
    /// Coded as two fields from different times.
    pub interlaced: bool,
    pub top_field_first: bool,
    /// Fields decoded: top and bottom. One is missing when a field picture
    /// came without its pair.
    pub fields: [bool; 2],
    /// `i64::MIN` until it comes out.
    pub time: i64,
    /// How long it shows, in 100 ns units, repeated fields included.
    pub duration: i64,
    pub signal: Signal,
}

/// A frame being decoded, its first field done when it is two field pictures.
struct Current {
    buf: Arc<Buf>,
    kind: u8,
    /// Parity of the first field of a field pair, `None` for frame pictures.
    first_field: Option<usize>,
    fields: [bool; 2],
    header: Header,
    time: Option<i64>,
}

/// An MPEG-1 or MPEG-2 video decoder: pictures in coded order in, frames
/// out in display order.
pub(crate) struct Decoder {
    sequence: Option<Sequence>,
    /// A sequence header and extensions read but not in use yet.
    next_sequence: Option<Sequence>,
    quant: [[u8; 64]; 4],
    /// What the last extension belongs to: the sequence or the picture.
    in_picture: bool,
    closed_gop: bool,
    broken_link: bool,
    /// Reference frames since the last group of pictures header.
    anchors_in_gop: u32,
    /// The older and the newer reference frame.
    prev: Option<Arc<Buf>>,
    last: Option<Arc<Buf>>,
    current: Option<Current>,
    /// The newest reference frame, shown when the next one is decoded.
    held: Option<Decoded>,
    ready: VecDeque<Decoded>,
    spare: Vec<Arc<Buf>>,
    /// When the last frame out showed and for how long.
    last_out: Option<(i64, i64)>,
}

impl Decoder {
    pub fn new() -> Self {
        Self {
            sequence: None,
            next_sequence: None,
            quant: [DEFAULT_INTRA, [16; 64], DEFAULT_INTRA, [16; 64]],
            in_picture: false,
            closed_gop: false,
            broken_link: false,
            anchors_in_gop: 0,
            prev: None,
            last: None,
            current: None,
            held: None,
            ready: VecDeque::new(),
            spare: Vec::new(),
            last_out: None,
        }
    }

    /// Decodes the pictures in `data`: a coded frame, or any run of whole
    /// start code units. The first picture that starts in it takes `time`;
    /// frames without one follow the one before.
    pub fn decode(&mut self, data: &[u8], time: Option<i64>) {
        let mut time = time;
        let mut picture: Option<(Header, Vec<Unit>)> = None;
        let mut at = find_start(data, 0);
        while let Some((_, body)) = at {
            let next = find_start(data, body + 1);
            let end = next.map_or(data.len(), |(n, _)| n);
            let Some(&code) = data.get(body) else { break };
            let unit = &data[body + 1..end.max(body + 1)];
            match code {
                0x01..=0xaf => {
                    if let Some((_, slices)) = &mut picture {
                        slices.push((code, body + 1, end));
                    }
                }
                0x00 => {
                    if let Some((header, slices)) = picture.take() {
                        self.picture(header, &slices, data);
                    }
                    self.commit_sequence();
                    self.in_picture = true;
                    picture = Header::parse(unit).map(|mut h| {
                        h.time = time.take();
                        (h, Vec::new())
                    });
                }
                SEQUENCE => {
                    if let Some((header, slices)) = picture.take() {
                        self.picture(header, &slices, data);
                    }
                    self.in_picture = false;
                    self.next_sequence = Sequence::parse(unit, &mut self.quant);
                }
                EXTENSION => self.extension(unit, picture.as_mut().map(|p| &mut p.0)),
                GROUP => {
                    self.commit_sequence();
                    self.in_picture = false;
                    (self.closed_gop, self.broken_link) = group(unit);
                    self.anchors_in_gop = 0;
                }
                SEQUENCE_END => {
                    if let Some((header, slices)) = picture.take() {
                        self.picture(header, &slices, data);
                    }
                }
                _ => {}
            }
            at = next;
        }
        if let Some((header, slices)) = picture.take() {
            self.picture(header, &slices, data);
        }
    }

    fn extension(&mut self, unit: &[u8], picture: Option<&mut Header>) {
        extension(unit, self.in_picture, &mut self.next_sequence, self.sequence.as_ref(), &mut self.quant, picture);
    }

    /// Puts a newly read sequence header in use; a new size or format ends
    /// the frames of the old one.
    fn commit_sequence(&mut self) {
        let Some(next) = self.next_sequence.take() else { return };
        let old = self.sequence.as_ref();
        let layout = |s: &Sequence| (s.mb_size(), s.chroma_format, s.width, s.height);
        if old.is_some_and(|old| layout(old) != layout(&next)) {
            self.end_frames();
            self.prev = None;
            self.last = None;
            self.spare.clear();
        }
        self.sequence = Some(next);
    }

    /// Finishes a lone first field and shows the reference frame held.
    fn end_frames(&mut self) {
        if let Some(current) = self.current.take() {
            self.finish(current);
        }
        if let Some(held) = self.held.take() {
            self.emit(held);
        }
    }

    /// Ends the stream: every frame still held comes out.
    pub fn flush(&mut self) {
        self.end_frames();
    }

    /// Forgets every picture, to start again at the next I-picture.
    pub fn reset(&mut self) {
        self.current = None;
        self.held = None;
        self.prev = None;
        self.last = None;
        self.ready.clear();
        self.last_out = None;
        self.anchors_in_gop = 0;
    }

    pub fn receive(&mut self) -> Option<Decoded> {
        self.ready.pop_front()
    }

    /// A frame to decode into.
    fn frame(&mut self, seq: &Sequence) -> Arc<Buf> {
        let (w, h) = seq.mb_size();
        let (w, h) = (w * 16, h * 16);
        let size = |b: &Arc<Buf>| b.width == w && b.height == h;
        if let Some(buf) = self.spare.iter().find(|b| size(b) && Arc::strong_count(b) == 1) {
            return buf.clone();
        }
        self.spare.retain(|b| size(b) || Arc::strong_count(b) > 1);
        let buf = Arc::new(Buf::new(w, h, seq.chroma_format));
        self.spare.push(buf.clone());
        buf
    }

    /// Decodes one picture from its slices in `data`.
    fn picture(&mut self, header: Header, slices: &[(u8, usize, usize)], data: &[u8]) {
        let Some(seq) = self.sequence.clone() else { return };
        if !seq.mpeg1 && !header.extended || seq.chroma_format > 2 || header.kind == D && !seq.mpeg1 {
            return;
        }
        if !(TOP..=FRAME).contains(&header.structure) {
            return;
        }
        let parity = (header.structure != FRAME).then(|| (header.structure - 1) as usize);
        // A second field pairs with a first field of the other parity.
        let second = match (&self.current, parity) {
            (Some(c), Some(p)) => c.first_field.is_some_and(|f| f != p) && !c.fields[p],
            _ => false,
        };
        if !second {
            if let Some(current) = self.current.take() {
                self.finish(current);
            }
            let kind = header.kind;
            // B-pictures before the second reference frame of a group may predict from the group before.
            let leading = kind == B && self.anchors_in_gop <= 1;
            let missing = match kind {
                P => self.last.is_none(),
                B => self.last.is_none() || self.prev.is_none() && !(leading && self.closed_gop),
                _ => false,
            };
            if missing || leading && self.broken_link {
                return;
            }
            let buf = self.frame(&seq);
            let time = header.time;
            self.current =
                Some(Current { buf, kind, first_field: parity, fields: [false; 2], header: header.clone(), time });
        }
        let current = self.current.as_mut().unwrap();
        let frame_kind = current.kind;
        let cur = current.buf.planes();
        let last = self.last.as_ref().map(|b| b.planes());
        let prev = self.prev.as_ref().map(|b| b.planes());
        let refs = match (frame_kind, header.kind) {
            // The second field of a reference frame also predicts from the first.
            (_, P) if second => {
                let first = current.first_field.unwrap_or(0);
                let other = last.unwrap_or(cur);
                if first == 0 { [[cur, other], [cur, other]] } else { [[other, cur], [other, cur]] }
            }
            (_, P) => {
                let r = last.unwrap_or(cur);
                [[r, r], [r, r]]
            }
            (_, B) => {
                let back = last.unwrap_or(cur);
                let fwd = prev.unwrap_or(back);
                [[fwd, fwd], [back, back]]
            }
            _ => {
                let r = last.unwrap_or(cur);
                [[r, r], [r, r]]
            }
        };
        let (mb_width, mb_height) = seq.mb_size();
        let mb_rows = if parity.is_some() { mb_height / 2 } else { mb_height };
        let mpeg1 = seq.mpeg1;
        let pic = slice::Picture {
            mpeg1,
            kind: header.kind,
            structure: header.structure,
            chroma_format: seq.chroma_format,
            mb_width,
            mb_rows,
            f_code: header.f_code,
            full_pel: header.full_pel,
            intra_dc_precision: if mpeg1 { 0 } else { header.intra_dc_precision },
            frame_pred_frame_dct: mpeg1 || header.frame_pred_frame_dct,
            concealment: !mpeg1 && header.concealment,
            q_scale_type: !mpeg1 && header.q_scale_type,
            intra_vlc: !mpeg1 && header.intra_vlc,
            top_field_first: header.top_field_first,
            scan: places(!mpeg1 && header.alternate_scan),
            quant: self.quant,
            cur,
            refs,
        };
        let slices: Vec<slice::Slice> =
            slices.iter().map(|&(code, from, to)| slice::Slice { row: code as usize - 1, data: &data[from..to] }).collect();
        let done = decode_slices(&pic, &slices);
        conceal(&pic, &done);
        if let Some(p) = parity {
            current.fields[p] = true;
        } else {
            current.fields = [true; 2];
        }
        current.header.repeat_first_field |= header.repeat_first_field && parity.is_none();
        if current.fields == [true; 2] {
            let current = self.current.take().unwrap();
            self.finish(current);
        }
    }

    /// Files a decoded frame: a reference frame waits for the next one, the
    /// rest come out now.
    fn finish(&mut self, current: Current) {
        let Some(seq) = &self.sequence else { return };
        let h = &current.header;
        let interlaced = !seq.mpeg1 && !seq.progressive && !h.progressive_frame;
        let top_field_first = match current.first_field {
            Some(p) => p == 0,
            None => h.top_field_first || seq.progressive,
        };
        // How long it shows, in frames.
        let rff = h.repeat_first_field && current.first_field.is_none();
        let frames = match (seq.progressive, rff, h.top_field_first) {
            (_, false, _) => 1.,
            (true, true, false) => 2.,
            (true, true, true) => 3.,
            (false, true, _) => 1.5,
        };
        let decoded = Decoded {
            buf: current.buf.clone(),
            width: seq.width,
            height: seq.height,
            chroma_format: seq.chroma_format,
            interlaced: interlaced || current.fields != [true; 2],
            top_field_first,
            fields: current.fields,
            time: current.time.unwrap_or(i64::MIN),
            duration: (seq.frame_period() * frames).round() as i64,
            signal: seq.signal(),
        };
        if current.kind == I || current.kind == P {
            self.anchors_in_gop += 1;
            self.prev = self.last.replace(current.buf);
            if let Some(held) = self.held.take() {
                self.emit(held);
            }
            self.held = Some(decoded);
        } else {
            self.emit(decoded);
        }
    }

    /// Puts a frame out, timed after the one before when it came without a time.
    fn emit(&mut self, mut frame: Decoded) {
        if frame.time == i64::MIN {
            frame.time = self.last_out.map_or(0, |(time, duration)| time + duration);
        }
        self.last_out = Some((frame.time, frame.duration));
        self.ready.push_back(frame);
    }
}

/// Decodes the slices of a picture, in parallel when there are several;
/// returns which macroblocks were decoded.
fn decode_slices(pic: &slice::Picture, slices: &[slice::Slice]) -> Vec<bool> {
    let total = pic.mb_width * pic.mb_rows;
    // Each slice may write only up to where the next one starts.
    let starts: Vec<Option<usize>> = slices.iter().map(|s| slice::first_address(pic, s)).collect();
    let mut order: Vec<usize> = (0..slices.len()).filter(|&i| starts[i].is_some()).collect();
    order.sort_by_key(|&i| starts[i]);
    let mut limits = vec![0; slices.len()];
    for (k, &i) in order.iter().enumerate() {
        let start = starts[i].unwrap();
        let next = order[k + 1..].iter().map(|&j| starts[j].unwrap()).find(|&s| s > start);
        // A second slice at the same place decodes nothing.
        let duplicate = k > 0 && starts[order[k - 1]] == Some(start);
        limits[i] = if duplicate { 0 } else { next.unwrap_or(total) };
    }
    let ranges = Mutex::new(Vec::with_capacity(order.len()));
    let next = AtomicUsize::new(0);
    let work = || {
        let mut mine = Vec::new();
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            let Some(&i) = order.get(k) else { break };
            mine.push(slice::decode(pic, &slices[i], limits[i]));
        }
        ranges.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
    };
    let tasks = crate::pool::width().min(order.len() / 2).max(1);
    if tasks == 1 {
        work();
    } else {
        crate::pool::run_all((0..tasks).map(|_| Box::new(&work) as Box<dyn FnOnce() + Send + '_>).collect());
    }
    let mut done = vec![false; total];
    for (from, to) in ranges.into_inner().unwrap_or_else(|e| e.into_inner()) {
        if from < to {
            done[from..to.min(total)].fill(true);
        }
    }
    done
}

/// Fills the macroblocks no slice decoded from the forward reference at
/// the same place, or leaves them as they were.
fn conceal(pic: &slice::Picture, done: &[bool]) {
    if done.iter().all(|&d| d) {
        return;
    }
    let field = (pic.structure != FRAME).then(|| (pic.structure - 1) as usize);
    let source = pic.refs[0][field.unwrap_or(0)];
    let (cw, ch) = if pic.chroma_format == 1 { (8, 8) } else { (8, 16) };
    for address in (0..done.len()).filter(|&a| !done[a]) {
        let (x, y) = (address % pic.mb_width, address / pic.mb_width);
        for (k, (w, h)) in [(16, 16), (cw, ch), (cw, ch)].into_iter().enumerate() {
            let (from, to) = (source[k].view(field), pic.cur[k].view(field));
            if from.ptr == to.ptr {
                continue;
            }
            for r in 0..h {
                let row = y * h + r;
                if row >= to.height {
                    break;
                }
                // SAFETY: Inside both planes, which have the same layout; the
                // slice tasks are done.
                unsafe {
                    let (src, dst) = (from.ptr.add(row * from.pitch + x * w), to.ptr.add(row * to.pitch + x * w));
                    std::ptr::copy_nonoverlapping(src, dst, w);
                }
            }
        }
    }
}
