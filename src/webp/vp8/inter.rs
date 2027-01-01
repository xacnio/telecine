//! Inter prediction (RFC 6386 sections 16 to 18): motion vector modes from
//! the neighbours' vectors, split vectors, and the sub-pixel filters.
//!
//! Vectors are kept in eighths of a luma pixel: twice what the stream codes.

use std::ops::{Add, Neg};

use crate::webp::vp8::bool_coder::BoolDecoder;
use crate::webp::vp8::trees::*;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Mv {
    pub x: i32,
    pub y: i32,
}

impl Mv {
    pub const ZERO: Self = Self { x: 0, y: 0 };

    pub fn is_zero(self) -> bool {
        self == Self::ZERO
    }
}

impl Add for Mv {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self { x: self.x + o.x, y: self.y + o.y }
    }
}

impl Neg for Mv {
    type Output = Self;
    fn neg(self) -> Self {
        Self { x: -self.x, y: -self.y }
    }
}

/// What later macroblocks take from one: its mode, reference and vectors.
#[derive(Clone, Copy, Default)]
pub struct MbInfo {
    pub ymode: u8,
    /// 0 for intra, then last, golden and altref.
    pub ref_frame: u8,
    pub mv: Mv,
    /// Subblock vectors of the bottom row and of the right column.
    pub bottom: [Mv; 4],
    pub right: [Mv; 4],
    /// Subblock modes of the bottom row and of the right column, on key frames.
    pub bottom_modes: [u8; 4],
    pub right_modes: [u8; 4],
}

/// How far a vector may point past the frame: one macroblock, in eighths.
#[derive(Clone, Copy)]
pub struct Bounds {
    pub left: i32,
    pub right: i32,
    pub top: i32,
    pub bottom: i32,
}

impl Bounds {
    pub fn new(mx: usize, my: usize, mbw: usize, mbh: usize) -> Self {
        Self {
            left: -(((mx + 1) << 7) as i32),
            right: ((mbw - mx) << 7) as i32,
            top: -(((my + 1) << 7) as i32),
            bottom: ((mbh - my) << 7) as i32,
        }
    }

    pub fn clamp(&self, mv: Mv) -> Mv {
        Mv { x: mv.x.clamp(self.left, self.right), y: mv.y.clamp(self.top, self.bottom) }
    }
}

fn read_component(d: &mut BoolDecoder, p: &[u8; 19]) -> i32 {
    const LONG: usize = 9;
    let x = if d.read(p[0]) {
        let mut x = 0;
        for i in 0..3 {
            x += (d.read(p[LONG + i]) as i32) << i;
        }
        for i in (4..10).rev() {
            x += (d.read(p[LONG + i]) as i32) << i;
        }
        // Bit 3 is implied when no higher bit is set: smaller values are short.
        if (x & 0xfff0) == 0 || d.read(p[LONG + 3]) {
            x += 8;
        }
        x
    } else {
        read_tree(d, &SMALL_MV_TREE, &p[2..9]) as i32
    };
    if x != 0 && d.read(p[1]) { -x } else { x }
}

/// Reads a vector difference: the row, then the column.
pub fn read_mv(d: &mut BoolDecoder, probs: &[[u8; 19]; 2]) -> Mv {
    let y = read_component(d, &probs[0]) * 2;
    let x = read_component(d, &probs[1]) * 2;
    Mv { x, y }
}

/// The best, nearest and near vectors of the neighbours, and how often each
/// comes up, the last count being of split neighbours.
pub fn near_mvs(above: &MbInfo, left: &MbInfo, above_left: &MbInfo, ref_frame: u8, bias: &[bool; 4]) -> ([Mv; 3], [usize; 4]) {
    let mut mvs = [Mv::ZERO; 4];
    let mut cnt = [0usize; 4];
    let mut n = 0;
    let biased = |m: &MbInfo| if bias[m.ref_frame as usize] != bias[ref_frame as usize] { -m.mv } else { m.mv };
    if above.ref_frame != 0 {
        if !above.mv.is_zero() {
            n += 1;
            mvs[n] = biased(above);
        }
        cnt[n] += 2;
    }
    for (m, weight) in [(left, 2), (above_left, 1)] {
        if m.ref_frame != 0 {
            if !m.mv.is_zero() {
                let mv = biased(m);
                if mv != mvs[n] {
                    n += 1;
                    mvs[n] = mv;
                }
                cnt[n] += weight;
            } else {
                cnt[0] += weight;
            }
        }
    }
    // With three different vectors, the last may still match the nearest.
    if cnt[3] > 0 && mvs[3] == mvs[1] {
        cnt[1] += 1;
    }
    cnt[3] = (above.ymode == SPLITMV) as usize * 2 + (left.ymode == SPLITMV) as usize * 2 + (above_left.ymode == SPLITMV) as usize;
    if cnt[2] > cnt[1] {
        cnt.swap(1, 2);
        mvs.swap(1, 2);
    }
    if cnt[1] >= cnt[0] {
        mvs[0] = mvs[1];
    }
    ([mvs[0], mvs[1], mvs[2]], cnt)
}

/// Reads the split of a macroblock and its subblock vectors.
pub fn read_split(d: &mut BoolDecoder, above: &MbInfo, left: &MbInfo, best: Mv, probs: &[[u8; 19]; 2]) -> (usize, [Mv; 16]) {
    let split = read_tree(d, &SPLIT_TREE, &SPLIT_PROBS) as usize;
    let part = &SPLITS[split];
    let mut mvs = [Mv::ZERO; 16];
    for j in 0..SPLIT_COUNTS[split] {
        let k = part.iter().position(|&p| p as usize == j).unwrap_or(0);
        let l = if k & 3 == 0 { left.right[k >> 2] } else { mvs[k - 1] };
        let a = if k < 4 { above.bottom[k] } else { mvs[k - 4] };
        let ctx = match (l == a, l.is_zero(), a.is_zero()) {
            (true, true, _) => 4,
            (true, false, _) => 3,
            (false, _, true) => 2,
            (false, true, false) => 1,
            _ => 0,
        };
        let mv = match read_tree(d, &SUB_MV_TREE, &SUB_MV_PROBS[ctx]) {
            SUB_LEFT => l,
            SUB_ABOVE => a,
            SUB_ZERO => Mv::ZERO,
            _ => read_mv(d, probs) + best,
        };
        for (m, &p) in mvs.iter_mut().zip(part) {
            if p as usize == j {
                *m = mv;
            }
        }
    }
    (split, mvs)
}

/// The six-tap filters, by eighth of a pixel.
const SIXTAP: [[i32; 6]; 8] = [
    [0, 0, 128, 0, 0, 0],
    [0, -6, 123, 12, -1, 0],
    [2, -11, 108, 36, -8, 1],
    [0, -9, 93, 50, -6, 0],
    [3, -16, 77, 77, -16, 3],
    [0, -6, 50, 93, -9, 0],
    [1, -8, 36, 108, -11, 2],
    [0, -1, 12, 123, -6, 0],
];

/// One plane of a reference picture.
pub struct RefPlane<'a> {
    pub buf: &'a [u8],
    pub stride: usize,
    /// Index of pixel (0, 0).
    pub origin: usize,
    /// Size in whole macroblocks, and the border around it.
    pub w: usize,
    pub h: usize,
    pub border: usize,
}

/// Room for a 16x16 block and the filter taps around it.
const SPAN: usize = 16 + 5;

/// Predicts the `W` x `H` block at `x`, `y` of a plane, moved by `mv` in
/// eighths of this plane's pixels, into `dst` at `d`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn predict<const W: usize, const H: usize>(
    r: &RefPlane,
    x: usize,
    y: usize,
    mv: Mv,
    bilinear: bool,
    dst: &mut [u8],
    d: usize,
    ds: usize,
) {
    let ix = x as isize + (mv.x >> 3) as isize;
    let iy = y as isize + (mv.y >> 3) as isize;
    let (fx, fy) = ((mv.x & 7) as usize, (mv.y & 7) as usize);
    let b = r.border as isize;
    let inside = ix - 2 >= -b && iy - 2 >= -b && ix + W as isize + 3 <= r.w as isize + b && iy + H as isize + 3 <= r.h as isize + b;
    let mut edge;
    let (src, so, ss) = if inside {
        (r.buf, (r.origin as isize + iy * r.stride as isize + ix) as usize, r.stride)
    } else {
        // Past the border: the edge pixels repeat for ever.
        edge = [0u8; SPAN * SPAN];
        for row in 0..H + 5 {
            let sy = (iy - 2 + row as isize).clamp(0, r.h as isize - 1) as usize;
            let line = &r.buf[r.origin + sy * r.stride..][..r.w];
            for (col, e) in edge[row * SPAN..][..W + 5].iter_mut().enumerate() {
                *e = line[(ix - 2 + col as isize).clamp(0, r.w as isize - 1) as usize];
            }
        }
        (&edge[..], 2 * SPAN + 2, SPAN)
    };
    if fx == 0 && fy == 0 {
        for row in 0..H {
            dst[d + row * ds..][..W].copy_from_slice(&src[so + row * ss..][..W]);
        }
    } else if bilinear {
        bilinear_2d::<W, H>(src, so, ss, fx, fy, dst, d, ds);
    } else if fy == 0 {
        sixtap_h::<W>(src, so, ss, H, &SIXTAP[fx], dst, d, ds);
    } else if fx == 0 {
        sixtap_v::<W>(src, so, ss, H, &SIXTAP[fy], dst, d, ds);
    } else {
        let mut tmp = [0u8; 16 * SPAN];
        sixtap_h::<W>(src, so - 2 * ss, ss, H + 5, &SIXTAP[fx], &mut tmp, 0, 16);
        sixtap_v::<W>(&tmp, 2 * 16, 16, H, &SIXTAP[fy], dst, d, ds);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn sixtap_h<const W: usize>(src: &[u8], so: usize, ss: usize, rows: usize, f: &[i32; 6], dst: &mut [u8], d: usize, ds: usize) {
    for row in 0..rows {
        let s = &src[so + row * ss - 2..][..W + 5];
        let out = &mut dst[d + row * ds..][..W];
        for (c, o) in out.iter_mut().enumerate() {
            let v = s[c] as i32 * f[0]
                + s[c + 1] as i32 * f[1]
                + s[c + 2] as i32 * f[2]
                + s[c + 3] as i32 * f[3]
                + s[c + 4] as i32 * f[4]
                + s[c + 5] as i32 * f[5];
            *o = ((v + 64) >> 7).clamp(0, 255) as u8;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn sixtap_v<const W: usize>(src: &[u8], so: usize, ss: usize, rows: usize, f: &[i32; 6], dst: &mut [u8], d: usize, ds: usize) {
    for row in 0..rows {
        let at = |k: usize| -> &[u8; W] { src[so + (row + k) * ss - 2 * ss..][..W].try_into().unwrap_or(&[0; W]) };
        let (s0, s1, s2, s3, s4, s5) = (at(0), at(1), at(2), at(3), at(4), at(5));
        let out = &mut dst[d + row * ds..][..W];
        for (c, o) in out.iter_mut().enumerate() {
            let v = s0[c] as i32 * f[0]
                + s1[c] as i32 * f[1]
                + s2[c] as i32 * f[2]
                + s3[c] as i32 * f[3]
                + s4[c] as i32 * f[4]
                + s5[c] as i32 * f[5];
            *o = ((v + 64) >> 7).clamp(0, 255) as u8;
        }
    }
}

/// The bilinear filter: across, then down, each rounded.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn bilinear_2d<const W: usize, const H: usize>(
    src: &[u8],
    so: usize,
    ss: usize,
    fx: usize,
    fy: usize,
    dst: &mut [u8],
    d: usize,
    ds: usize,
) {
    let (h0, h1) = (128 - 16 * fx as u32, 16 * fx as u32);
    let (v0, v1) = (128 - 16 * fy as u32, 16 * fy as u32);
    let mut tmp = [[0u32; 16]; 17];
    for (row, t) in tmp.iter_mut().enumerate().take(H + 1) {
        let s = &src[so + row * ss..][..W + 1];
        for c in 0..W {
            t[c] = (s[c] as u32 * h0 + s[c + 1] as u32 * h1 + 64) >> 7;
        }
    }
    for row in 0..H {
        let out = &mut dst[d + row * ds..][..W];
        for (c, o) in out.iter_mut().enumerate() {
            *o = ((tmp[row][c] * v0 + tmp[row + 1][c] * v1 + 64) >> 7) as u8;
        }
    }
}
