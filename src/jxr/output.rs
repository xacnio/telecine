//! From the decoded macroblock rows to samples in the codestream's output
//! form: colour transform, bias, rounding and clipping per bit depth.

use super::decode::{
    Header, Plane, PlaneHeader, BD_1, BD_10, BD_16, BD_16F, BD_16S, BD_32, BD_32F, BD_32S, BD_5, BD_565, BD_8, CF_RGB,
    CF_RGBE, YUV_420, YUV_422, Y_ONLY,
};
use super::{bad, Res};

/// Where pixel (`x`, `y`) of a macroblock sits in its 256 coefficients.
const fn idx_cc(y: usize, x: usize) -> usize {
    const INNER: [[usize; 4]; 4] = [[0, 1, 5, 4], [2, 3, 7, 6], [10, 11, 15, 14], [8, 9, 13, 12]];
    ((x >> 2) << 6) + ((y >> 2) << 4) + INNER[y & 3][x & 3]
}

/// The same for the 64 chroma coefficients of a 4:2:0 macroblock.
const fn idx_cc_420(y: usize, x: usize) -> usize {
    const INNER: [[usize; 4]; 4] = [[0, 1, 5, 4], [2, 3, 7, 6], [10, 11, 15, 14], [8, 9, 13, 12]];
    ((x >> 2) << 5) + ((y >> 2) << 4) + INNER[y & 3][x & 3]
}

const IDX_CC: [[u8; 16]; 16] = {
    let mut t = [[0u8; 16]; 16];
    let mut y = 0;
    while y < 16 {
        let mut x = 0;
        while x < 16 {
            t[y][x] = idx_cc(y, x) as u8;
            x += 1;
        }
        y += 1;
    }
    t
};

pub(super) const IDX_CC_420: [[u8; 8]; 8] = {
    let mut t = [[0u8; 8]; 8];
    let mut y = 0;
    while y < 8 {
        let mut x = 0;
        while x < 8 {
            t[y][x] = idx_cc_420(y, x) as u8;
            x += 1;
        }
        y += 1;
    }
    t
};

/// Index of pixel (`x`, `y`) of a row of 4:4:4 macroblocks.
pub(super) fn at(x: usize, y: usize) -> usize {
    ((x >> 4) << 8) + IDX_CC[y][x & 15] as usize
}

/// Decoded samples: colour channels (grey, RGB, or RGBE's four bytes), then
/// alpha, little-endian, in the bytes of the bit depth.
pub(crate) struct Raw {
    pub width: usize,
    pub height: usize,
    pub depth: u8,
    /// Colour samples per pixel: 1, 3, or 4 for RGBE.
    pub colors: usize,
    pub alpha: bool,
    pub data: Vec<u8>,
}

impl Raw {
    pub fn channels(&self) -> usize {
        self.colors + self.alpha as usize
    }

    /// Bytes per sample.
    pub fn bytes(depth: u8) -> usize {
        match depth {
            BD_8 | BD_1 => 1,
            BD_16 | BD_16S | BD_16F | BD_5 | BD_565 | BD_10 => 2,
            _ => 4,
        }
    }

    fn put(&mut self, x: usize, y: usize, c: usize, v: u32) {
        let n = Self::bytes(self.depth);
        let i = ((y * self.width + x) * self.channels() + c) * n;
        self.data[i..i + n].copy_from_slice(&v.to_le_bytes()[..n]);
    }
}

fn clip(v: i32, lo: i32, hi: i32) -> u32 {
    v.clamp(lo, hi) as u32
}

fn backward_half(h: i32) -> u32 {
    let s = h >> 31;
    (((h & 0x7fff) ^ s).wrapping_sub(s) as u16) as u32
}

fn pixel_to_float(h: i32, exp_bias: i8, len: u8) -> u32 {
    let lm = len as u32;
    let shift = 1i32 << lm;
    let s = h >> 31;
    let h = (h ^ s).wrapping_sub(s);
    let mut e = ((h as u32) >> lm) as i32;
    let mut m = (h & (shift - 1)) | shift;
    if e == 0 {
        m ^= shift;
        e = 1;
    }
    e += 127 - exp_bias as i32;
    while m < shift && e > 1 && m > 0 {
        e -= 1;
        m <<= 1;
    }
    if m < shift {
        e = 0;
    } else {
        m ^= shift;
    }
    let m = (m as u32) << (23 - lm);
    (s as u32 & 0x8000_0000) | ((e as u32) << 23) | m
}

/// One channel of RGBE: mantissa and exponent.
fn rgbe_part(f: i32) -> (u32, u32) {
    if f <= 0 {
        (0, 0)
    } else if (f >> 7) > 1 {
        (((f & 0x7f) | 0x80) as u32, (f >> 7) as u32 & 0xff)
    } else {
        (f as u32 & 0xff, 1)
    }
}

fn rgbe(r: i32, g: i32, b: i32) -> [u32; 4] {
    let parts = [rgbe_part(r), rgbe_part(g), rgbe_part(b)];
    let e = parts.iter().map(|p| p.1).max().unwrap_or(0);
    let m = parts.map(|(m, pe)| if e > pe { (m * 2 + 1).checked_shr(e - pe + 1).unwrap_or(0) } else { m });
    [m[0] & 0xff, m[1] & 0xff, m[2] & 0xff, e]
}

/// Inverse colour transform, in place: `r` holds -U, `g` Y plus bias, `b` V.
fn icc(r: &mut i32, g: &mut i32, b: &mut i32) {
    *g = g.wrapping_sub(*r >> 1);
    *r = r.wrapping_sub((b.wrapping_add(1) >> 1).wrapping_sub(*g));
    *b = b.wrapping_add(*r);
}

/// Writes finished macroblock rows into a [`Raw`].
pub(super) struct Output {
    pub raw: Raw,
    ext_cf: u8,
    shift: i32,
    scaled: bool,
    len: u8,
    exp_bias: i8,
    black_white: bool,
    left: usize,
    top: usize,
    /// Chroma brought to 4:4:4 for a row.
    res: [Vec<i32>; 2],
    /// Where chroma samples sit, across and down: on even luma samples
    /// below 2, between two from 2 up.
    centering: (u8, u8),
    /// The last two chroma rows of the row before, for 4:2:0.
    prev: [Vec<i32>; 2],
}

impl Output {
    /// For a codestream: `ext_cf` and `depth` are what to write, `alpha`
    /// whether a channel is kept for alpha.
    pub fn new(h: &Header, main: &Plane, ph: &PlaneHeader, ext_cf: u8, depth: u8, alpha: bool) -> Res<Output> {
        let (len, exp_bias) = (ph.shift, ph.exp_bias);
        let colors = match ext_cf {
            Y_ONLY => 1,
            CF_RGB => 3,
            CF_RGBE if depth == BD_8 && main.cf != Y_ONLY => 4,
            _ => return Err(bad("a colour format other than grey or RGB")),
        };
        if depth == BD_1 && colors != 1 {
            return Err(bad("a bilevel colour picture"));
        }
        if matches!(depth, BD_5 | BD_565 | BD_10) && colors != 3 {
            return Err(bad("packed RGB samples in another colour format"));
        }
        let (width, height) = (h.width as usize, h.height as usize);
        let mut raw = Raw { width, height, depth, colors, alpha, data: Vec::new() };
        raw.data = vec![0; width * height * raw.channels() * Raw::bytes(depth)];
        let res_len = if main.cf == YUV_420 || main.cf == YUV_422 { 256 * main.mb_w } else { 0 };
        Ok(Output {
            raw,
            ext_cf,
            shift: if main.scaled { 3 } else { 0 },
            scaled: main.scaled,
            len,
            exp_bias,
            black_white: h.black_white,
            left: h.extra[1] as usize,
            top: h.extra[0] as usize,
            res: [vec![0; res_len], vec![0; res_len]],
            centering: ph.centering,
            prev: [vec![0; main.mb_w * 16], vec![0; main.mb_w * 16]],
        })
    }

    /// The visible pixels of macroblock row `row`: (first line, lines,
    /// first column) in coded coordinates.
    fn window(&self, row: usize) -> (usize, usize, usize) {
        let y0 = (row * 16).max(self.top);
        let y1 = (row * 16 + 16).min(self.top + self.raw.height);
        (y0, y1.saturating_sub(y0), self.left)
    }

    /// 4:2:0 and 4:2:2 chroma to 4:4:4 the way Windows' codec does it:
    /// each output sample from four chroma samples down, then across, with
    /// filters for chroma sited on even luma samples or between two.
    fn interpolate(&mut self, p: &Plane) {
        // Taps for even and odd luma samples, from chroma sample i-2 on, in
        // 16ths and 32ths.
        const COSITED: [[i64; 5]; 2] = [[0, 0, 16, 0, 0], [0, -1, 9, 9, -1]];
        const CENTERED: [[i64; 5]; 2] = [[-2, 9, 28, -3, 0], [0, -3, 28, 9, -2]];
        let taps = |c: u8| if c < 2 { &COSITED } else { &CENTERED };
        let (across, down) = (taps(self.centering.0), taps(self.centering.1));
        let cosited = self.centering.0 < 2;
        let bits = if cosited { 4 } else { 5 };
        let cw = p.mb_w * 8;
        let width = p.mb_w * 16;
        let tall_420 = p.cf == YUV_420;
        for c in 0..2 {
            let (a0, a1) = p.halves(1 + c);
            let src = &p.buf[1 + c];
            let mut tall = vec![vec![0i32; cw]; 16];
            if tall_420 {
                let get = |half: usize, x: usize, y: usize| src[half + ((x >> 3) << 6) + IDX_CC_420[y][x & 7] as usize];
                // Chroma rows -2 to 9 of this macroblock row.
                let mut rows = vec![vec![0i32; cw]; 12];
                for x in 0..cw {
                    for y in 0..8 {
                        rows[y + 2][x] = get(a0, x, y);
                    }
                    for y in 0..2 {
                        rows[y][x] = if p.row == 1 { rows[2][x] } else { self.prev[c][y * cw + x] };
                        rows[10 + y][x] = if p.row == p.mb_h { rows[9][x] } else { get(a1, x, y) };
                        self.prev[c][y * cw + x] = rows[8 + y][x];
                    }
                }
                for (y, t) in tall.iter_mut().enumerate() {
                    let first = y / 2;
                    for (x, t) in t.iter_mut().enumerate() {
                        *t = (0..5).map(|k| down[y & 1][k] * rows[first + k][x] as i64).sum::<i64>() as i32;
                    }
                }
            } else {
                for (y, t) in tall.iter_mut().enumerate() {
                    for (x, t) in t.iter_mut().enumerate() {
                        *t = src[a0 + ((x >> 3) << 7) + IDX_CC[y][x & 7] as usize];
                    }
                }
            }
            // Both passes are scaled back by the one across, twice over, and
            // samples copied across are not rounded: so Windows does it.
            let shift = if tall_420 { 2 * bits } else { bits };
            let dst = &mut self.res[c];
            for (y, t) in tall.iter().enumerate() {
                for x in 0..width {
                    let first = (x / 2) as isize - 2;
                    let tap = |k: usize| t[(first + k as isize).clamp(0, cw as isize - 1) as usize];
                    let sum: i64 = (0..5).map(|k| across[x & 1][k] * tap(k) as i64).sum();
                    let round = if cosited && x & 1 == 0 { 0 } else { 1 << (shift - 1) };
                    dst[at(x, y)] = ((sum + round) >> shift) as i32;
                }
            }
        }
    }

    /// Writes macroblock row `row` (`p.row` is the one after it).
    pub fn row(&mut self, row: usize, p: &Plane, alpha: Option<&Plane>) -> Res<()> {
        let (y0, lines, x0) = self.window(row);
        if lines == 0 {
            return Ok(());
        }
        let subsampled = p.cf == YUV_420 || p.cf == YUV_422;
        if subsampled && self.ext_cf != Y_ONLY {
            self.interpolate(p);
        }
        let shift = self.shift;
        let scaled_bias = if self.scaled { 3 } else { 0 };
        let round = if shift == 0 { 0 } else { 1 << (shift - 1) };
        let len = self.len as u32;
        let depth = self.raw.depth;
        let (y_base, _) = p.halves(0);
        let luma = &p.buf[0][y_base..];
        let gray = self.ext_cf == Y_ONLY || p.cf == Y_ONLY;
        // Packed RGB from a grey plane goes through the colour path with zero chroma.
        let packed = matches!(depth, BD_5 | BD_565 | BD_10);
        let (u, v): (&[i32], &[i32]) = if gray {
            (&[], &[])
        } else if subsampled {
            (&self.res[0], &self.res[1])
        } else {
            (&p.buf[1][p.halves(1).0..], &p.buf[2][p.halves(2).0..])
        };
        let a = alpha.map(|a| &a.buf[0][a.halves(0).0..]);
        let w = self.raw.width;
        let empty = Raw { width: 0, height: 0, depth, colors: 0, alpha: false, data: Vec::new() };
        let mut out = std::mem::replace(&mut self.raw, empty);
        let ch_a = out.colors;
        for yc in y0..y0 + lines {
            let (y, oy) = (yc & 15, yc - self.top);
            for ox in 0..w {
                let i = at(ox + x0, y);
                if gray && !packed {
                    let s = luma[i];
                    let val = match depth {
                        BD_8 => clip(s.wrapping_add((128 << shift) + scaled_bias) >> shift, 0, 255),
                        BD_16 => {
                            let bias = (((1 << 15) >> len) << shift) + round;
                            clip((s.wrapping_add(bias) >> shift) << len, 0, 65535)
                        }
                        BD_16S => clip((s.wrapping_add(scaled_bias) >> shift) << len, -32768, 32767) & 0xffff,
                        BD_16F => backward_half(s.wrapping_add(scaled_bias) >> shift),
                        BD_32 => {
                            let bias = ((i32::MIN >> len).wrapping_shl(shift as u32)).wrapping_add(round);
                            ((s.wrapping_add(bias) >> shift) as u32).wrapping_shl(len)
                        }
                        BD_32S => ((s.wrapping_add(scaled_bias) >> shift) as u32).wrapping_shl(len),
                        BD_32F => pixel_to_float(s.wrapping_add(scaled_bias) >> shift, self.exp_bias, self.len),
                        BD_1 => {
                            let th = if shift > 0 { 1 << (shift - 1) } else { 1 };
                            (self.black_white as u32 + (s >= th) as u32) & 1
                        }
                        _ => return Err(bad("an unknown bit depth")),
                    };
                    for c in 0..out.colors {
                        out.put(ox, oy, c, val);
                    }
                } else {
                    let (mut r, mut g, mut b) = if gray { (0, luma[i], 0) } else { (u[i].wrapping_neg(), luma[i], v[i]) };
                    match depth {
                        BD_8 if self.ext_cf == CF_RGBE => {
                            g = g.wrapping_add(scaled_bias);
                            icc(&mut r, &mut g, &mut b);
                            let e = rgbe(r >> shift, g >> shift, b >> shift);
                            for (c, e) in e.into_iter().enumerate() {
                                out.put(ox, oy, c, e);
                            }
                        }
                        BD_8 => {
                            let bias = (128 << shift) + scaled_bias;
                            g = g.wrapping_add(bias);
                            icc(&mut r, &mut g, &mut b);
                            for (c, s) in [r, g, b].into_iter().enumerate() {
                                out.put(ox, oy, c, clip(s >> shift, 0, 255));
                            }
                            if let Some(a) = a {
                                out.put(ox, oy, ch_a, clip(a[i].wrapping_add(bias) >> shift, 0, 255));
                            }
                        }
                        BD_16 => {
                            g = g.wrapping_add((((1 << 15) >> len) << shift) + round);
                            icc(&mut r, &mut g, &mut b);
                            for (c, s) in [r, g, b].into_iter().enumerate() {
                                out.put(ox, oy, c, clip((s >> shift) << len, 0, 65535));
                            }
                        }
                        BD_16S => {
                            g = g.wrapping_add(scaled_bias);
                            icc(&mut r, &mut g, &mut b);
                            for (c, s) in [r, g, b].into_iter().enumerate() {
                                out.put(ox, oy, c, clip((s >> shift) << len, -32768, 32767) & 0xffff);
                            }
                        }
                        BD_16F => {
                            g = g.wrapping_add(scaled_bias);
                            icc(&mut r, &mut g, &mut b);
                            for (c, s) in [r, g, b].into_iter().enumerate() {
                                out.put(ox, oy, c, backward_half(s >> shift));
                            }
                        }
                        BD_32 => {
                            g = g.wrapping_add(((i32::MIN >> len).wrapping_shl(shift as u32)).wrapping_add(round));
                            icc(&mut r, &mut g, &mut b);
                            for (c, s) in [r, g, b].into_iter().enumerate() {
                                out.put(ox, oy, c, ((s >> shift) as u32).wrapping_shl(len));
                            }
                        }
                        BD_32S => {
                            g = g.wrapping_add(scaled_bias);
                            icc(&mut r, &mut g, &mut b);
                            for (c, s) in [r, g, b].into_iter().enumerate() {
                                out.put(ox, oy, c, ((s >> shift) as u32).wrapping_shl(len));
                            }
                        }
                        BD_32F => {
                            g = g.wrapping_add(scaled_bias);
                            icc(&mut r, &mut g, &mut b);
                            for (c, s) in [r, g, b].into_iter().enumerate() {
                                out.put(ox, oy, c, pixel_to_float(s >> shift, self.exp_bias, self.len));
                            }
                        }
                        BD_5 | BD_565 | BD_10 => {
                            let (base, top) = match depth {
                                BD_5 => (16, [31, 31, 31]),
                                BD_565 => (32, [31, 63, 31]),
                                _ => (512, [1023, 1023, 1023]),
                            };
                            g = g.wrapping_add((base << shift) + scaled_bias);
                            icc(&mut r, &mut g, &mut b);
                            let wide = depth == BD_565;
                            let v = [r >> (shift + wide as i32), g >> shift, b >> (shift + wide as i32)];
                            for c in 0..3 {
                                out.put(ox, oy, c, clip(v[c], 0, top[c]));
                            }
                        }
                        _ => return Err(bad("an unknown bit depth")),
                    }
                }
                if let Some(a) = a.filter(|_| depth != BD_8 || gray) {
                    let s = a[i];
                    let val = match depth {
                        BD_8 => clip(s.wrapping_add((1 << (shift + 7)) + round) >> shift, 0, 255),
                        BD_16 => clip((s.wrapping_add((1 << (shift + 15)) + round) >> shift) << len, 0, 65535),
                        BD_16S => clip((s.wrapping_add(scaled_bias) >> shift) << len, -32768, 32767) & 0xffff,
                        BD_16F => backward_half(s.wrapping_add(scaled_bias) >> shift),
                        BD_32S => ((s.wrapping_add(scaled_bias) >> shift) as u32).wrapping_shl(len),
                        BD_32F => pixel_to_float(s.wrapping_add(scaled_bias) >> shift, self.exp_bias, self.len),
                        _ => return Err(bad("alpha at this bit depth")),
                    };
                    out.put(ox, oy, ch_a, val);
                }
            }
        }
        self.raw = out;
        Ok(())
    }
}
