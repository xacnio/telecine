//! Key frame decoder (RFC 6386): every intra mode, segmentation, token
//! partitions and both loop filters.

use crate::webp::vp8::bool_coder::BoolDecoder;
use crate::webp::vp8::filter::filter_frame;
use crate::webp::vp8::predict::*;
use crate::webp::vp8::tables::{AC_Q, COEFF_UPDATE_PROBS, DC_Q, DEFAULT_COEFF_PROBS, KF_BMODE_PROBS, ZIGZAG};
use crate::webp::vp8::tokens::{BANDS, CAT_BASE, CAT_PROBS, CoeffProbs};
use crate::webp::vp8::transform::{idct_add, iwht};
use crate::webp::vp8::trees::*;
use crate::webp::vp8::yuv::Planes;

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

/// Reads one block's tokens into dequantized raster coefficients.
/// Returns whether any token other than an immediate end of block was read.
fn read_block(
    d: &mut BoolDecoder,
    probs: &CoeffProbs,
    t: usize,
    ctx: usize,
    first: usize,
    dq: [i32; 2],
    out: &mut [i32; 16],
) -> bool {
    let mut c = ctx;
    let mut i = first;
    let mut after_zero = false;
    while i < 16 {
        let p = &probs[t][BANDS[i]][c];
        if !after_zero && !d.read(p[0]) {
            break;
        }
        if !d.read(p[1]) {
            after_zero = true;
            c = 0;
            i += 1;
            continue;
        }
        let v = if !d.read(p[2]) {
            1
        } else if !d.read(p[3]) {
            if !d.read(p[4]) { 2 } else { 3 + d.read(p[5]) as u32 }
        } else {
            let cat = if !d.read(p[6]) {
                d.read(p[7]) as usize
            } else if !d.read(p[8]) {
                2 + d.read(p[9]) as usize
            } else {
                4 + d.read(p[10]) as usize
            };
            let mut extra = 0;
            for &pr in CAT_PROBS[cat] {
                extra = (extra << 1) | d.read(pr) as u32;
            }
            CAT_BASE[cat] + extra
        };
        let v = if d.read(128) { -(v as i32) } else { v as i32 };
        out[ZIGZAG[i]] = v * dq[(i > 0) as usize];
        c = if v.abs() == 1 { 1 } else { 2 };
        after_zero = false;
        i += 1;
    }
    i > first
}

/// Frame buffer with a one-pixel border above and to the left, and spare columns on the right.
struct Plane {
    buf: Vec<u8>,
    stride: usize,
}

impl Plane {
    fn new(w: usize, h: usize, right: usize) -> Self {
        let stride = w + 1 + right;
        let mut buf = vec![0u8; stride * (h + 1)];
        buf[..stride].fill(127);
        for y in 1..=h {
            buf[y * stride] = 129;
        }
        Self { buf, stride }
    }

    /// Index of pixel (x, y); -1 reaches the border.
    fn at(&self, x: isize, y: isize) -> usize {
        ((y + 1) * self.stride as isize + x + 1) as usize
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

/// Dequantization factors of one segment: DC and AC of luma, the second
/// order block and chroma.
#[derive(Clone, Copy, Default)]
struct Quant {
    y1: [i32; 2],
    y2: [i32; 2],
    uv: [i32; 2],
}

/// Decodes a VP8 key frame.
pub fn decode_frame(data: &[u8]) -> Result<Frame, String> {
    if data.len() < 10 {
        return Err("frame too short".into());
    }
    let tag = data[0] as u32 | (data[1] as u32) << 8 | (data[2] as u32) << 16;
    if tag & 1 != 0 {
        return Err("not a key frame".into());
    }
    if (tag >> 1) & 7 > 3 {
        return Err("unknown VP8 version".into());
    }
    let first_size = (tag >> 5) as usize;
    if data[3..6] != [0x9d, 0x01, 0x2a] {
        return Err("bad start code".into());
    }
    let width = (u16::from_le_bytes([data[6], data[7]]) & 0x3fff) as usize;
    let height = (u16::from_le_bytes([data[8], data[9]]) & 0x3fff) as usize;
    if width == 0 || height == 0 {
        return Err("empty frame".into());
    }
    let p1 = data.get(10..10 + first_size).ok_or("first partition past end")?;
    let mut d = BoolDecoder::new(p1);
    let _color_space = d.literal(1);
    let _clamping = d.literal(1);

    // Segmentation.
    let segmented = d.literal(1) == 1;
    let (mut update_map, mut absolute) = (false, false);
    let mut seg_quant = [0i32; 4];
    let mut seg_filter = [0i32; 4];
    let mut seg_probs = [255u8; 3];
    if segmented {
        update_map = d.literal(1) == 1;
        if d.literal(1) == 1 {
            absolute = d.literal(1) == 1;
            for q in &mut seg_quant {
                *q = optional_signed(&mut d, 7);
            }
            for f in &mut seg_filter {
                *f = optional_signed(&mut d, 6);
            }
        }
        if update_map {
            for p in &mut seg_probs {
                *p = if d.literal(1) == 1 { d.literal(8) as u8 } else { 255 };
            }
        }
    }

    // Loop filter.
    let simple = d.literal(1) == 1;
    let level = d.literal(6) as i32;
    let sharpness = d.literal(3) as u8;
    let (mut ref_delta, mut mode_delta) = (0, 0);
    if d.literal(1) == 1 && d.literal(1) == 1 {
        // Only the intra frame's reference delta and the subblock mode's delta matter here.
        let refs: [i32; 4] = std::array::from_fn(|_| optional_signed(&mut d, 6));
        let modes: [i32; 4] = std::array::from_fn(|_| optional_signed(&mut d, 6));
        (ref_delta, mode_delta) = (refs[0], modes[0]);
    }
    let parts = 1usize << d.literal(2);

    // Quantizers.
    let qi = d.literal(7) as i32;
    let deltas: [i32; 5] = std::array::from_fn(|_| optional_signed(&mut d, 4));
    let mut quant = [Quant::default(); 4];
    let mut levels = [[0u8; 2]; 4];
    for s in 0..4 {
        let base = match (segmented, absolute) {
            (false, _) => qi,
            (true, true) => seg_quant[s],
            (true, false) => qi + seg_quant[s],
        };
        let q = |delta: i32| (base + delta).clamp(0, 127) as usize;
        quant[s] = Quant {
            y1: [DC_Q[q(deltas[0])] as i32, AC_Q[q(0)] as i32],
            y2: [DC_Q[q(deltas[1])] as i32 * 2, (AC_Q[q(deltas[2])] as i32 * 155 / 100).max(8)],
            uv: [(DC_Q[q(deltas[3])] as i32).min(132), AC_Q[q(deltas[4])] as i32],
        };
        let base = match (segmented, absolute) {
            (false, _) => level,
            (true, true) => seg_filter[s],
            (true, false) => level + seg_filter[s],
        }
        .clamp(0, 63);
        // Whole-block modes, then subblock prediction.
        levels[s] = [(base + ref_delta).clamp(0, 63) as u8, (base + ref_delta + mode_delta).clamp(0, 63) as u8];
    }
    let _refresh = d.literal(1);
    let mut probs = DEFAULT_COEFF_PROBS;
    for t in 0..4 {
        for b in 0..8 {
            for c in 0..3 {
                for n in 0..11 {
                    if d.read(COEFF_UPDATE_PROBS[t][b][c][n]) {
                        probs[t][b][c][n] = d.literal(8) as u8;
                    }
                }
            }
        }
    }
    let skip_enabled = d.literal(1) == 1;
    let skip_prob = if skip_enabled { d.literal(8) as u8 } else { 0 };

    let mut pos = 10 + first_size;
    let table = pos;
    pos += 3 * (parts - 1);
    let mut token_dec = Vec::new();
    for k in 0..parts {
        let size = if k + 1 < parts {
            let s = data.get(table + 3 * k..table + 3 * k + 3).ok_or("partition table past end")?;
            s[0] as usize | (s[1] as usize) << 8 | (s[2] as usize) << 16
        } else {
            data.len().checked_sub(pos).ok_or("partitions past end")?
        };
        token_dec.push(BoolDecoder::new(data.get(pos..pos + size).ok_or("partition past end")?));
        pos += size;
    }

    let mbw = width.div_ceil(16);
    let mbh = height.div_ceil(16);
    let mut py = Plane::new(mbw * 16, mbh * 16, 4);
    let mut pu = Plane::new(mbw * 8, mbh * 8, 0);
    let mut pv = Plane::new(mbw * 8, mbh * 8, 0);
    let mut top_nz = vec![[false; 9]; mbw];
    let mut top_b = vec![[B_DC_PRED; 4]; mbw];
    let mut inner = Vec::with_capacity(mbw * mbh);
    let mut mb_levels = Vec::with_capacity(mbw * mbh);
    for my in 0..mbh {
        let mut left_nz = [false; 9];
        let mut left_b = [B_DC_PRED; 4];
        let td = &mut token_dec[my % parts];
        for mx in 0..mbw {
            let segment = if update_map {
                if d.read(seg_probs[0]) { 2 + d.read(seg_probs[2]) as usize } else { d.read(seg_probs[1]) as usize }
            } else {
                0
            };
            let dq = quant[segment];
            let skip = skip_enabled && d.read(skip_prob);
            let ymode = read_tree(&mut d, &KF_YMODE_TREE, &KF_YMODE_PROBS);
            let mut bmodes = [implied_bmode(ymode); 16];
            if ymode == B_PRED {
                for b in 0..16 {
                    let (bx, by) = (b & 3, b >> 2);
                    let a = if by == 0 { top_b[mx][bx] } else { bmodes[b - 4] };
                    let l = if bx == 0 { left_b[by] } else { bmodes[b - 1] };
                    bmodes[b] = read_tree(&mut d, &BMODE_TREE, &KF_BMODE_PROBS[a as usize][l as usize]);
                }
            }
            for i in 0..4 {
                top_b[mx][i] = bmodes[12 + i];
                left_b[i] = bmodes[4 * i + 3];
            }
            let uvmode = read_tree(&mut d, &UV_MODE_TREE, &KF_UV_MODE_PROBS);

            let mut coefs = [[0i32; 16]; 25];
            let mut any = false;
            let has_y2 = ymode != B_PRED;
            let t = &mut top_nz[mx];
            if skip {
                t[..8].fill(false);
                left_nz[..8].fill(false);
                if has_y2 {
                    t[8] = false;
                    left_nz[8] = false;
                }
            } else {
                if has_y2 {
                    let nz = read_block(td, &probs, 1, (t[8] as usize) + (left_nz[8] as usize), 0, dq.y2, &mut coefs[24]);
                    t[8] = nz;
                    left_nz[8] = nz;
                    any |= nz;
                }
                let (ty, first) = if has_y2 { (0, 1) } else { (3, 0) };
                for (b, block) in coefs[..16].iter_mut().enumerate() {
                    let (bx, by) = (b & 3, b >> 2);
                    let ctx = t[bx] as usize + left_nz[by] as usize;
                    let nz = read_block(td, &probs, ty, ctx, first, dq.y1, block);
                    t[bx] = nz;
                    left_nz[by] = nz;
                    any |= nz;
                }
                for k in 0..2 {
                    for b in 0..4 {
                        let (bx, by) = (b & 1, b >> 1);
                        let (ti, li) = (4 + 2 * k + bx, 4 + 2 * k + by);
                        let ctx = t[ti] as usize + left_nz[li] as usize;
                        let nz = read_block(td, &probs, 2, ctx, 0, dq.uv, &mut coefs[16 + 4 * k + b]);
                        t[ti] = nz;
                        left_nz[li] = nz;
                        any |= nz;
                    }
                }
            }
            inner.push(ymode == B_PRED || any);
            mb_levels.push(levels[segment][(ymode == B_PRED) as usize]);

            // Luma.
            let (x0, y0) = ((mx * 16) as isize, (my * 16) as isize);
            if has_y2 {
                let mut above = [0u8; 16];
                let mut left = [0u8; 16];
                for i in 0..16 {
                    above[i] = py.buf[py.at(x0 + i as isize, y0 - 1)];
                    left[i] = py.buf[py.at(x0 - 1, y0 + i as isize)];
                }
                let tl = py.buf[py.at(x0 - 1, y0 - 1)];
                let mut pred = [0u8; 256];
                predict_block(ymode, 16, &above, &left, tl, my > 0, mx > 0, &mut pred);
                let dc = iwht(&coefs[24]);
                for b in 0..16 {
                    coefs[b][0] = dc[b];
                    let (bx, by) = (b & 3, b >> 2);
                    let o = py.at(x0 + 4 * bx as isize, y0 + 4 * by as isize);
                    let stride = py.stride;
                    idct_add(&coefs[b], &pred[by * 64 + bx * 4..], 16, &mut py.buf[o..], stride);
                }
            } else {
                for b in 0..16 {
                    let (bx, by) = (b & 3, b >> 2);
                    let (x, y) = (x0 + 4 * bx as isize, y0 + 4 * by as isize);
                    let mut a = [0u8; 8];
                    let mut l = [0u8; 4];
                    for i in 0..4 {
                        a[i] = py.buf[py.at(x + i as isize, y - 1)];
                        l[i] = py.buf[py.at(x - 1, y + i as isize)];
                    }
                    for i in 4..8 {
                        // The right column takes its above-right from the macroblock row above.
                        let yy = if bx == 3 { y0 - 1 } else { y - 1 };
                        a[i] = py.buf[py.at(x + i as isize, yy)];
                    }
                    let p = py.buf[py.at(x - 1, y - 1)];
                    let mut pred = [0u8; 16];
                    predict_sub(bmodes[b], &a, &l, p, &mut pred);
                    let o = py.at(x, y);
                    let stride = py.stride;
                    idct_add(&coefs[b], &pred, 4, &mut py.buf[o..], stride);
                }
            }
            // Chroma.
            let (cx, cy) = ((mx * 8) as isize, (my * 8) as isize);
            for (k, pl) in [&mut pu, &mut pv].into_iter().enumerate() {
                let mut above = [0u8; 8];
                let mut left = [0u8; 8];
                for i in 0..8 {
                    above[i] = pl.buf[pl.at(cx + i as isize, cy - 1)];
                    left[i] = pl.buf[pl.at(cx - 1, cy + i as isize)];
                }
                let tl = pl.buf[pl.at(cx - 1, cy - 1)];
                let mut pred = [0u8; 64];
                predict_block(uvmode, 8, &above, &left, tl, my > 0, mx > 0, &mut pred);
                for b in 0..4 {
                    let (bx, by) = (b & 1, b >> 1);
                    let o = pl.at(cx + 4 * bx as isize, cy + 4 * by as isize);
                    let stride = pl.stride;
                    idct_add(&coefs[16 + 4 * k + b], &pred[by * 32 + bx * 4..], 8, &mut pl.buf[o..], stride);
                }
            }
        }
        // The last macroblock of the next row sees the last pixel of this row repeated to its above-right.
        let last = py.at(mbw as isize * 16 - 1, my as isize * 16 + 15);
        let v = py.buf[last];
        py.buf[last + 1..last + 5].fill(v);
        // A partition read far past its end is cut short.
        if d.overrun() > 2 || token_dec.iter().any(|t| t.overrun() > 2) {
            return Err("the VP8 data ends early".into());
        }
    }

    let mut planes = Planes::new(mbw, mbh);
    let ys = planes.y_stride();
    let cs = planes.uv_stride();
    for y in 0..mbh * 16 {
        let o = py.at(0, y as isize);
        planes.y[y * ys..(y + 1) * ys].copy_from_slice(&py.buf[o..o + ys]);
    }
    for y in 0..mbh * 8 {
        let o = pu.at(0, y as isize);
        planes.u[y * cs..(y + 1) * cs].copy_from_slice(&pu.buf[o..o + cs]);
        planes.v[y * cs..(y + 1) * cs].copy_from_slice(&pv.buf[o..o + cs]);
    }
    // A frame level of zero turns the filter off, whatever segments and deltas say.
    if level > 0 {
        filter_frame(&mut planes, &mb_levels, sharpness, &inner, simple);
    }
    Ok(Frame { width, height, planes, filter_level: level as u8, qi: qi as usize })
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
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub planes: Planes,
    pub alpha: Option<Vec<u8>>,
    pub filter_level: u8,
    pub qi: usize,
}

/// Reads a lossy file in exactly the layout the encoder writes.
#[cfg(test)]
pub fn decode_webp(data: &[u8]) -> Result<Picture, String> {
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
    Ok(Picture { width: f.width, height: f.height, planes: f.planes, alpha, filter_level: f.filter_level, qi: f.qi })
}
