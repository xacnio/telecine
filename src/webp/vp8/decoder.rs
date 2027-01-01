//! Frame decoder (RFC 6386): key frames and inter frames, every intra mode,
//! motion vectors and split macroblocks, segmentation, token partitions and
//! both loop filters, and the state a stream carries from frame to frame.

use crate::webp::vp8::bool_coder::BoolDecoder;
use crate::webp::vp8::filter::{self, Limits};
use crate::webp::vp8::inter::RefPlane;
use crate::webp::vp8::rows::{self, Rows};
use crate::webp::vp8::tables::{AC_Q, COEFF_UPDATE_PROBS, DC_Q, DEFAULT_COEFF_PROBS};
use crate::webp::vp8::tokens::CoeffProbs;
use crate::webp::vp8::trees::*;
use crate::webp::vp8::yuv::Planes;

/// Pixels of border around the luma plane, half as many around chroma.
pub(super) const BORDER: usize = 32;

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
pub(super) struct Quant {
    pub y1: [i32; 2],
    pub y2: [i32; 2],
    pub uv: [i32; 2],
}

/// What a frame's header says.
pub(super) struct Header {
    pub key: bool,
    /// Bilinear sub-pixel filter, and whole-pixel chroma vectors.
    pub bilinear: bool,
    pub full_pixel: bool,
    pub simple_filter: bool,
    pub level: u8,
    /// Filter level deltas by reference and mode apply.
    pub deltas: bool,
    pub sharpness: u8,
    pub skip_prob: Option<u8>,
    pub prob_intra: u8,
    pub prob_last: u8,
    pub prob_golden: u8,
    pub sign_bias: [bool; 4],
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
    rows: Rows,
    /// Threads to decode with; by default as many as the pool has for
    /// pictures large enough.
    threads: Option<usize>,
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
            rows: Rows::default(),
            threads: None,
        }
    }

    /// Decodes with `threads` threads, whatever the picture size.
    #[cfg(test)]
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = Some(threads);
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
        let (fh, d, tokens, saved) = read?;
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
        let result = self.decode_macroblocks(&h, d, tokens, &quant, &mut pic);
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

    fn decode_macroblocks(
        &mut self,
        h: &Header,
        d: BoolDecoder,
        tokens: Vec<BoolDecoder>,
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
        let f = rows::Frame { h, quant, probs: &self.carried.probs, seg, mbw, mbh, planes, levels, limits };
        // Small pictures take longer to share out than to decode.
        let threads = match self.threads {
            Some(n) => n,
            None if mbw * mbh >= 256 && mbh >= 4 => crate::pool::width(),
            None => 1,
        };
        rows::decode(&f, &mut self.rows, d, tokens, &mut self.segments, pic, threads)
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
