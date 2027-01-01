//! Intra and inter prediction as the decoder does it, and the block
//! metrics the search uses.

use super::frame::*;
use super::tables::SUBPEL_FILTERS;

/// The regular eight-tap filter, the only one this encoder uses.
pub(super) const FILTER: usize = 0;

/// Edge samples of a transform block: `above[0]` is the corner, `above[1..]`
/// the row above (twice the block's width), `left` the column to the left.
pub(super) struct Edges {
    pub above: [u8; 65],
    pub left: [u8; 32],
    pub have_left: bool,
    pub have_above: bool,
}

/// Gathers the edges of the `n`x`n` block at (x, y) of `plane`. `max_x` and
/// `max_y` are the last decoded column and row; `right` allows the samples
/// above and to the right (4x4 transforms inside their block only).
#[allow(clippy::too_many_arguments)]
pub(super) fn edges(
    plane: &Plane,
    x: usize,
    y: usize,
    n: usize,
    max_x: usize,
    max_y: usize,
    have_left: bool,
    have_above: bool,
    right: bool,
) -> Edges {
    let mut e = Edges { above: [0; 65], left: [0; 32], have_left, have_above };
    if have_above {
        // `line[k]` is the sample at column k - 1 of the row above.
        let line = &plane.data[plane.at(-1, y as isize - 1)..];
        let last = if right && n == 4 { 2 * n } else { n };
        for i in 0..last {
            e.above[1 + i] = line[1 + (x + i).min(max_x)];
        }
        for i in last..2 * n {
            e.above[1 + i] = e.above[last];
        }
        e.above[0] = if have_left { line[x] } else { 129 };
    } else {
        e.above[1..1 + 2 * n].fill(127);
        e.above[0] = 127;
    }
    if have_left {
        for i in 0..n {
            e.left[i] = plane.data[plane.at(x as isize - 1, (y + i).min(max_y) as isize)];
        }
    } else {
        e.left[..n].fill(129);
    }
    e
}

/// Intra prediction of an `n`x`n` block into `dst`.
pub(super) fn intra(mode: u8, n: usize, e: &Edges, dst: &mut [u8], stride: usize) {
    crate::vp9::intra::predict(mode, n, &e.above, &e.left, e.have_left, e.have_above, 8, dst, stride);
}

/// Inter prediction of a `w`x`h` block of `plane` at (x, y) displaced by
/// `mv` (row, column) in 1/16 samples, already clamped, into `dst`.
#[allow(clippy::too_many_arguments)]
pub(super) fn inter(plane: &Plane, x: usize, y: usize, w: usize, h: usize, mv: (i32, i32), dst: &mut [u8], stride: usize) {
    let sx = (x as i32 * 16 + mv.1) as isize;
    let sy = (y as i32 * 16 + mv.0) as isize;
    let (fx, fy) = ((sx & 15) as usize, (sy & 15) as usize);
    let (ix, iy) = (sx >> 4, sy >> 4);
    let filters = &SUBPEL_FILTERS[FILTER];
    if fx == 0 && fy == 0 {
        for r in 0..h {
            let at = plane.at(ix, iy + r as isize);
            dst[r * stride..r * stride + w].copy_from_slice(&plane.data[at..at + w]);
        }
        return;
    }
    let mut mid = [0u8; 64 * 71];
    let rows = h + 7;
    let fh = &filters[fx];
    for r in 0..rows {
        let at = plane.at(ix - 3, iy + r as isize - 3);
        let src = &plane.data[at..at + w + 7];
        let out = &mut mid[r * 64..r * 64 + w];
        if fx == 0 {
            out.copy_from_slice(&src[3..3 + w]);
        } else {
            for c in 0..w {
                let s = &src[c..c + 8];
                let mut sum = 0i32;
                for t in 0..8 {
                    sum += fh[t] * s[t] as i32;
                }
                out[c] = ((sum + 64) >> 7).clamp(0, 255) as u8;
            }
        }
    }
    let fv = &filters[fy];
    for r in 0..h {
        let out = &mut dst[r * stride..r * stride + w];
        if fy == 0 {
            out.copy_from_slice(&mid[(r + 3) * 64..(r + 3) * 64 + w]);
        } else {
            for c in 0..w {
                let mut sum = 0i32;
                for t in 0..8 {
                    sum += fv[t] * mid[(r + t) * 64 + c] as i32;
                }
                out[c] = ((sum + 64) >> 7).clamp(0, 255) as u8;
            }
        }
    }
}

/// Sum of absolute differences of two `w`x`h` blocks.
#[inline]
pub(super) fn sad(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0u32;
    for r in 0..h {
        let (x, y) = (&a[r * a_stride..r * a_stride + w], &b[r * b_stride..r * b_stride + w]);
        sum += x.iter().zip(y).map(|(&p, &q)| (p as i32 - q as i32).unsigned_abs()).sum::<u32>();
    }
    sum
}

/// Sum of squared differences of two `w`x`h` blocks.
#[inline]
pub(super) fn sse(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize, w: usize, h: usize) -> u64 {
    let mut sum = 0u64;
    for r in 0..h {
        let (x, y) = (&a[r * a_stride..r * a_stride + w], &b[r * b_stride..r * b_stride + w]);
        sum += x.iter().zip(y).map(|(&p, &q)| ((p as i32 - q as i32) * (p as i32 - q as i32)) as u32).sum::<u32>() as u64;
    }
    sum
}

/// Sum of the 4x4 Hadamard transforms' absolute values of `a - b`, halved.
pub(super) fn satd(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize, w: usize, h: usize) -> u32 {
    let mut total = 0u32;
    for by in (0..h).step_by(4) {
        for bx in (0..w).step_by(4) {
            let mut d = [[0i32; 4]; 4];
            for (i, row) in d.iter_mut().enumerate() {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = a[(by + i) * a_stride + bx + j] as i32 - b[(by + i) * b_stride + bx + j] as i32;
                }
            }
            for row in d.iter_mut() {
                let (s0, s1, d0, d1) = (row[0] + row[1], row[2] + row[3], row[0] - row[1], row[2] - row[3]);
                *row = [s0 + s1, s0 - s1, d0 + d1, d0 - d1];
            }
            for j in 0..4 {
                let (s0, s1) = (d[0][j] + d[1][j], d[2][j] + d[3][j]);
                let (d0, d1) = (d[0][j] - d[1][j], d[2][j] - d[3][j]);
                total += ((s0 + s1).abs() + (s0 - s1).abs() + (d0 + d1).abs() + (d0 - d1).abs()) as u32;
            }
        }
    }
    total >> 1
}

/// Fills `out` with the half-sample positions of a reference luma plane
/// (horizontal, vertical, both) as the eight-tap filter makes them, on
/// `threads` threads. `out` has the geometry of `src`.
pub(super) fn half_planes(src: &Plane, out: &mut [Plane; 3], threads: usize) {
    let filter = &SUBPEL_FILTERS[FILTER][8];
    let stride = src.stride;
    let rows = src.height + 2 * src.border;
    let chunk = rows.div_ceil(threads.max(1)) * stride;
    let [h, v, hv] = out;
    std::thread::scope(|s| {
        for (i, part) in h.data.chunks_mut(chunk).enumerate() {
            s.spawn(move || {
                for (k, row) in part.chunks_mut(stride).enumerate() {
                    let at = i * chunk + k * stride;
                    let line = &src.data[at..at + stride];
                    for x in 3..stride - 4 {
                        let t = &line[x - 3..x + 5];
                        let sum: i32 = (0..8).map(|j| filter[j] * t[j] as i32).sum();
                        row[x] = ((sum + 64) >> 7).clamp(0, 255) as u8;
                    }
                }
            });
        }
    });
    let h = &*h;
    std::thread::scope(|s| {
        for (i, (pv, phv)) in v.data.chunks_mut(chunk).zip(hv.data.chunks_mut(chunk)).enumerate() {
            s.spawn(move || {
                let mut acc = vec![0i32; stride];
                for (k, (rv, rhv)) in pv.chunks_mut(stride).zip(phv.chunks_mut(stride)).enumerate() {
                    let y = i * chunk / stride + k;
                    if y < 3 || y + 4 >= rows {
                        continue;
                    }
                    for (from, to) in [(&src.data, &mut *rv), (&h.data, &mut *rhv)] {
                        acc.fill(64);
                        for (j, &f) in filter.iter().enumerate() {
                            let line = &from[(y + j - 3) * stride..(y + j - 2) * stride];
                            for (a, &p) in acc.iter_mut().zip(line) {
                                *a += f * p as i32;
                            }
                        }
                        for (t, &a) in to.iter_mut().zip(&acc) {
                            *t = (a >> 7).clamp(0, 255) as u8;
                        }
                    }
                }
            });
        }
    });
}
