//! Inter prediction samples (8.5.3.3): fractional sample interpolation
//! of luma and chroma at 14-bit precision, and weighted sample prediction.

use super::tables::{CHROMA_FILTER, LUMA_FILTER};

/// A reference picture's plane.
#[derive(Clone, Copy)]
pub(super) struct Plane<'a> {
    pub data: &'a [u16],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

/// Buffers of the interpolation, kept between blocks.
pub(super) struct Buffers {
    window: Vec<u16>,
    tmp: Vec<i16>,
}

impl Default for Buffers {
    fn default() -> Self {
        Self { window: vec![0; (64 + 7) * (64 + 7)], tmp: vec![0; (64 + 7) * 64] }
    }
}

/// Interpolates a `w` x `h` block whose integer position is `x`, `y` and
/// fraction `fx`, `fy` with `taps`-tap `filters`, into `out` rows of `w`.
#[allow(clippy::too_many_arguments)]
fn interpolate<const TAPS: usize>(
    r: &Plane,
    x: isize,
    y: isize,
    fx: usize,
    fy: usize,
    w: usize,
    h: usize,
    bit_depth: u32,
    filters: &[[i32; TAPS]],
    out: &mut [i16],
    buffers: &mut Buffers,
) {
    #[cfg(target_arch = "x86_64")]
    if wide() {
        // SAFETY: The CPU has AVX2.
        return unsafe { interpolate_avx2(r, x, y, fx, fy, w, h, bit_depth, filters, out, buffers) };
    }
    interpolate_any(r, x, y, fx, fy, w, h, bit_depth, filters, out, buffers)
}

/// `interpolate` built for AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn interpolate_avx2<const TAPS: usize>(
    r: &Plane,
    x: isize,
    y: isize,
    fx: usize,
    fy: usize,
    w: usize,
    h: usize,
    bit_depth: u32,
    filters: &[[i32; TAPS]],
    out: &mut [i16],
    buffers: &mut Buffers,
) {
    interpolate_any(r, x, y, fx, fy, w, h, bit_depth, filters, out, buffers)
}

/// Whether the CPU runs AVX2, for loops built for it.
#[cfg(target_arch = "x86_64")]
pub(super) fn wide() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn interpolate_any<const TAPS: usize>(
    r: &Plane,
    x: isize,
    y: isize,
    fx: usize,
    fy: usize,
    w: usize,
    h: usize,
    bit_depth: u32,
    filters: &[[i32; TAPS]],
    out: &mut [i16],
    buffers: &mut Buffers,
) {
    let before = TAPS / 2 - 1;
    let (sw, sh) = (w + TAPS - 1, h + TAPS - 1);
    let (x0, y0) = (x - before as isize, y - before as isize);
    // Samples outside the picture repeat its edge.
    let Buffers { window, tmp } = buffers;
    let inside = x0 >= 0 && y0 >= 0 && x0 as usize + sw <= r.width && y0 as usize + sh <= r.height;
    let (src, stride, origin) = if inside {
        (r.data, r.stride, y0 as usize * r.stride + x0 as usize)
    } else {
        for j in 0..sh {
            let sy = (y0 + j as isize).clamp(0, r.height as isize - 1) as usize;
            let row = &r.data[sy * r.stride..sy * r.stride + r.width];
            for i in 0..sw {
                window[j * sw + i] = row[(x0 + i as isize).clamp(0, r.width as isize - 1) as usize];
            }
        }
        (&window[..sw * sh], sw, 0)
    };
    let shift1 = bit_depth - 8;
    let shift3 = 14 - bit_depth;
    // Rows run as whole slices, taps outside, so that they run in vectors.
    let horizontal = |f: &[i32; TAPS], row: &[u16], out: &mut [i16]| {
        let mut acc = [0i32; 64];
        let acc = &mut acc[..w];
        for (t, &k) in f.iter().enumerate() {
            for (a, &v) in acc.iter_mut().zip(&row[t..t + w]) {
                *a += k * v as i32;
            }
        }
        for (o, &a) in out.iter_mut().zip(acc.iter()) {
            *o = (a >> shift1) as i16;
        }
    };
    match (fx, fy) {
        (0, 0) => {
            for j in 0..h {
                let row = origin + (j + before) * stride + before;
                for (o, &v) in out[j * w..j * w + w].iter_mut().zip(&src[row..row + w]) {
                    *o = (v << shift3) as i16;
                }
            }
        }
        (_, 0) => {
            for j in 0..h {
                let row = origin + (j + before) * stride;
                horizontal(&filters[fx], &src[row..row + w + TAPS - 1], &mut out[j * w..j * w + w]);
            }
        }
        (0, _) => {
            let f = &filters[fy];
            for j in 0..h {
                let mut acc = [0i32; 64];
                let acc = &mut acc[..w];
                for (t, &k) in f.iter().enumerate() {
                    let row = origin + (j + t) * stride + before;
                    for (a, &v) in acc.iter_mut().zip(&src[row..row + w]) {
                        *a += k * v as i32;
                    }
                }
                for (o, &a) in out[j * w..j * w + w].iter_mut().zip(acc.iter()) {
                    *o = (a >> shift1) as i16;
                }
            }
        }
        _ => {
            for j in 0..sh {
                let row = origin + j * stride;
                horizontal(&filters[fx], &src[row..row + w + TAPS - 1], &mut tmp[j * w..j * w + w]);
            }
            let f = &filters[fy];
            for j in 0..h {
                let mut acc = [0i32; 64];
                let acc = &mut acc[..w];
                for (t, &k) in f.iter().enumerate() {
                    for (a, &v) in acc.iter_mut().zip(&tmp[(j + t) * w..(j + t) * w + w]) {
                        *a += k * v as i32;
                    }
                }
                for (o, &a) in out[j * w..j * w + w].iter_mut().zip(acc.iter()) {
                    *o = (a >> 6) as i16;
                }
            }
        }
    }
}

/// Luma prediction samples of a block at `x`, `y` moved by `mv` in
/// quarter samples.
#[allow(clippy::too_many_arguments)]
pub(super) fn luma(r: &Plane, x: usize, y: usize, mv: [i16; 2], w: usize, h: usize, bit_depth: u32, out: &mut [i16], b: &mut Buffers) {
    let (mx, my) = (mv[0] as isize, mv[1] as isize);
    let (ix, iy) = (x as isize + (mx >> 2), y as isize + (my >> 2));
    interpolate::<8>(r, ix, iy, (mx & 3) as usize, (my & 3) as usize, w, h, bit_depth, &LUMA_FILTER, out, b);
}

/// Chroma prediction samples of a block at chroma `x`, `y` moved by `mv`
/// in eighths of a chroma sample.
#[allow(clippy::too_many_arguments)]
pub(super) fn chroma(
    r: &Plane,
    x: usize,
    y: usize,
    mv: [i32; 2],
    w: usize,
    h: usize,
    bit_depth: u32,
    out: &mut [i16],
    b: &mut Buffers,
) {
    let (mx, my) = (mv[0] as isize, mv[1] as isize);
    let (ix, iy) = (x as isize + (mx >> 3), y as isize + (my >> 3));
    interpolate::<4>(r, ix, iy, (mx & 7) as usize, (my & 7) as usize, w, h, bit_depth, &CHROMA_FILTER, out, b);
}

/// Explicit weights of one reference for one component: weight, offset
/// (already scaled to the bit depth) and log2 of the denominator.
#[derive(Clone, Copy, Debug)]
pub(super) struct Weight {
    pub w: i32,
    pub o: i32,
    pub log2: u32,
}

/// Writes the final samples of a block predicted from one or two lists.
#[allow(clippy::too_many_arguments)]
pub(super) fn store(
    out: &mut [u16],
    stride: usize,
    w: usize,
    h: usize,
    p0: Option<&[i16]>,
    p1: Option<&[i16]>,
    weights: Option<[Weight; 2]>,
    bit_depth: u32,
) {
    #[cfg(target_arch = "x86_64")]
    if wide() {
        // SAFETY: The CPU has AVX2.
        return unsafe { store_avx2(out, stride, w, h, p0, p1, weights, bit_depth) };
    }
    store_any(out, stride, w, h, p0, p1, weights, bit_depth)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn store_avx2(
    out: &mut [u16],
    stride: usize,
    w: usize,
    h: usize,
    p0: Option<&[i16]>,
    p1: Option<&[i16]>,
    weights: Option<[Weight; 2]>,
    bit_depth: u32,
) {
    store_any(out, stride, w, h, p0, p1, weights, bit_depth)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn store_any(
    out: &mut [u16],
    stride: usize,
    w: usize,
    h: usize,
    p0: Option<&[i16]>,
    p1: Option<&[i16]>,
    weights: Option<[Weight; 2]>,
    bit_depth: u32,
) {
    let max = (1i32 << bit_depth) - 1;
    let shift1 = 14 - bit_depth as i32;
    match (p0, p1, weights) {
        (Some(a), Some(b), None) => {
            let shift = shift1 + 1;
            let offset = 1 << (shift - 1);
            for j in 0..h {
                let row = &mut out[j * stride..j * stride + w];
                let (ra, rb) = (&a[j * w..j * w + w], &b[j * w..j * w + w]);
                for i in 0..w {
                    row[i] = ((ra[i] as i32 + rb[i] as i32 + offset) >> shift).clamp(0, max) as u16;
                }
            }
        }
        (Some(a), Some(b), Some([w0, w1])) => {
            let log2 = w0.log2 as i32 + shift1;
            let add = (w0.o + w1.o + 1) << log2;
            for j in 0..h {
                let row = &mut out[j * stride..j * stride + w];
                let (ra, rb) = (&a[j * w..j * w + w], &b[j * w..j * w + w]);
                for i in 0..w {
                    let v = (ra[i] as i32 * w0.w + rb[i] as i32 * w1.w + add) >> (log2 + 1);
                    row[i] = v.clamp(0, max) as u16;
                }
            }
        }
        (Some(a), None, weights) | (None, Some(a), weights) => {
            let weight = weights.map(|ws| if p0.is_some() { ws[0] } else { ws[1] });
            for j in 0..h {
                let row = &mut out[j * stride..j * stride + w];
                let ra = &a[j * w..j * w + w];
                match weight {
                    None => {
                        let offset = if shift1 > 0 { 1 << (shift1 - 1) } else { 0 };
                        for i in 0..w {
                            row[i] = ((ra[i] as i32 + offset) >> shift1).clamp(0, max) as u16;
                        }
                    }
                    Some(wt) => {
                        let log2 = wt.log2 as i32 + shift1;
                        for i in 0..w {
                            let v = if log2 >= 1 {
                                ((ra[i] as i32 * wt.w + (1 << (log2 - 1))) >> log2) + wt.o
                            } else {
                                ra[i] as i32 * wt.w + wt.o
                            };
                            row[i] = v.clamp(0, max) as u16;
                        }
                    }
                }
            }
        }
        (None, None, _) => {}
    }
}
