//! Inverse transforms (8.5.10 to 8.5.13) added onto the prediction, and
//! the transform bypass of lossless macroblocks (8.5.15).

use super::picture::{Coef, Sample};

/// The 4x4 inverse transform of `c` (raster order) added to the 4x4
/// block at `dst` with rows `stride` apart. `c` is left zeroed.
#[inline(always)]
pub(super) fn add4x4<T: Sample>(dst: &mut [T], stride: usize, c: &mut [T::Coef; 16], max: i32) {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let d = &c[i * 4..i * 4 + 4];
        let (d0, d1, d2, d3) = (d[0].get(), d[1].get(), d[2].get(), d[3].get());
        let e0 = d0 + d2;
        let e1 = d0 - d2;
        let e2 = (d1 >> 1) - d3;
        let e3 = d1 + (d3 >> 1);
        t[i * 4] = e0 + e3;
        t[i * 4 + 1] = e1 + e2;
        t[i * 4 + 2] = e1 - e2;
        t[i * 4 + 3] = e0 - e3;
    }
    for j in 0..4 {
        let (f0, f1, f2, f3) = (t[j], t[4 + j], t[8 + j], t[12 + j]);
        let g0 = f0 + f2;
        let g1 = f0 - f2;
        let g2 = (f1 >> 1) - f3;
        let g3 = f1 + (f3 >> 1);
        let r = [g0 + g3, g1 + g2, g1 - g2, g0 - g3];
        for (i, r) in r.into_iter().enumerate() {
            let p = &mut dst[i * stride + j];
            *p = T::clip(p.int() + ((r + 32) >> 6), max);
        }
    }
    *c = [T::Coef::default(); 16];
}

/// The 8x8 inverse transform of `c` (raster order) added to `dst`. `c`
/// is left zeroed.
pub(super) fn add8x8<T: Sample>(dst: &mut [T], stride: usize, c: &mut [T::Coef; 64], max: i32) {
    let mut t = [0i32; 64];
    let one = |d: [i32; 8]| -> [i32; 8] {
        let a0 = d[0] + d[4];
        let a4 = d[0] - d[4];
        let a2 = (d[2] >> 1) - d[6];
        let a6 = d[2] + (d[6] >> 1);
        let b0 = a0 + a6;
        let b2 = a4 + a2;
        let b4 = a4 - a2;
        let b6 = a0 - a6;
        let a1 = -d[3] + d[5] - d[7] - (d[7] >> 1);
        let a3 = d[1] + d[7] - d[3] - (d[3] >> 1);
        let a5 = -d[1] + d[7] + d[5] + (d[5] >> 1);
        let a7 = d[3] + d[5] + d[1] + (d[1] >> 1);
        let b1 = a1 + (a7 >> 2);
        let b7 = a7 - (a1 >> 2);
        let b3 = a3 + (a5 >> 2);
        let b5 = (a3 >> 2) - a5;
        [b0 + b7, b2 + b5, b4 + b3, b6 + b1, b6 - b1, b4 - b3, b2 - b5, b0 - b7]
    };
    for i in 0..8 {
        let mut d = [0i32; 8];
        for (k, d) in d.iter_mut().enumerate() {
            *d = c[i * 8 + k].get();
        }
        t[i * 8..i * 8 + 8].copy_from_slice(&one(d));
    }
    for j in 0..8 {
        let mut d = [0i32; 8];
        for (k, d) in d.iter_mut().enumerate() {
            *d = t[k * 8 + j];
        }
        for (i, r) in one(d).into_iter().enumerate() {
            let p = &mut dst[i * stride + j];
            *p = T::clip(p.int() + ((r + 32) >> 6), max);
        }
    }
    *c = [T::Coef::default(); 64];
}

/// A lossless block: the `w` x `h` residual `r` (rows `w` apart) added as
/// it is, or first summed along the prediction for the vertical (`dpcm`
/// 0) and horizontal (1) intra modes (8.5.15).
pub(super) fn bypass<T: Sample>(dst: &mut [T], stride: usize, r: &mut [i32], w: usize, h: usize, dpcm: Option<u8>, max: i32) {
    match dpcm {
        Some(0) => {
            for i in 1..h {
                for j in 0..w {
                    r[i * w + j] += r[(i - 1) * w + j];
                }
            }
        }
        Some(1) => {
            for i in 0..h {
                for j in 1..w {
                    r[i * w + j] += r[i * w + j - 1];
                }
            }
        }
        _ => {}
    }
    for i in 0..h {
        for j in 0..w {
            let p = &mut dst[i * stride + j];
            *p = T::clip(p.int() + r[i * w + j], max);
        }
    }
}

/// The Intra_16x16 DC transform (8-320) of `c`, raster order, scaled by
/// `scale` (LevelScale4x4 at 0,0 shifted by qP / 6, 8-321 and 8-322) into
/// the DC of each block's coefficients, `blocks` in raster order.
pub(super) fn luma_dc<C: Coef>(c: &[i32; 16], scale: i32, blocks: &mut [[C; 16]; 16]) {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let (c0, c1, c2, c3) = (c[i * 4], c[i * 4 + 1], c[i * 4 + 2], c[i * 4 + 3]);
        t[i * 4] = c0 + c1 + c2 + c3;
        t[i * 4 + 1] = c0 + c1 - c2 - c3;
        t[i * 4 + 2] = c0 - c1 - c2 + c3;
        t[i * 4 + 3] = c0 - c1 + c2 - c3;
    }
    for j in 0..4 {
        let (t0, t1, t2, t3) = (t[j], t[4 + j], t[8 + j], t[12 + j]);
        let f = [t0 + t1 + t2 + t3, t0 + t1 - t2 - t3, t0 - t1 - t2 + t3, t0 - t1 + t2 - t3];
        for (i, f) in f.into_iter().enumerate() {
            blocks[i * 4 + j][0] = C::set(f.wrapping_mul(scale).wrapping_add(32) >> 6);
        }
    }
}

/// The 4:2:0 chroma DC transform (8-324) and scaling (8-326) of `c` into
/// the DC of the four blocks.
pub(super) fn chroma_dc<C: Coef>(c: &[i32; 8], scale: i32, blocks: &mut [[C; 16]]) {
    let f = [c[0] + c[1] + c[2] + c[3], c[0] - c[1] + c[2] - c[3], c[0] + c[1] - c[2] - c[3], c[0] - c[1] - c[2] + c[3]];
    for (b, f) in blocks.iter_mut().zip(f) {
        b[0] = C::set(f.wrapping_mul(scale) >> 5);
    }
}

/// The 4:2:2 chroma DC transform (8-325) of the levels in coded order,
/// scaled by `scale` for qP + 3 (8-328, 8-329), into the DC of the eight
/// blocks in raster order.
pub(super) fn chroma_dc422<C: Coef>(levels: &[i32; 8], scale: i32, blocks: &mut [[C; 16]]) {
    // c is 4 rows by 2 columns, from the levels by 8-305.
    let c = [[levels[0], levels[2]], [levels[1], levels[5]], [levels[3], levels[6]], [levels[4], levels[7]]];
    // The 4-point transform down the columns, then the 2-point across.
    let mut f = [[0i32; 2]; 4];
    for j in 0..2 {
        let (c0, c1, c2, c3) = (c[0][j], c[1][j], c[2][j], c[3][j]);
        f[0][j] = c0 + c1 + c2 + c3;
        f[1][j] = c0 + c1 - c2 - c3;
        f[2][j] = c0 - c1 - c2 + c3;
        f[3][j] = c0 - c1 + c2 - c3;
    }
    for (i, row) in f.iter().enumerate() {
        let (a, b) = (row[0] + row[1], row[0] - row[1]);
        blocks[i * 2][0] = C::set(a.wrapping_mul(scale).wrapping_add(32) >> 6);
        blocks[i * 2 + 1][0] = C::set(b.wrapping_mul(scale).wrapping_add(32) >> 6);
    }
}
