//! Inverse transforms (8.5.10 to 8.5.13) added onto the prediction.

#[inline(always)]
fn clip(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// The 4x4 inverse transform of `c` (raster order) added to the 4x4
/// block at `dst` with rows `stride` apart. `c` is left zeroed.
pub(super) fn add4x4(dst: &mut [u8], stride: usize, c: &mut [i16; 16]) {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let d = &c[i * 4..i * 4 + 4];
        let (d0, d1, d2, d3) = (d[0] as i32, d[1] as i32, d[2] as i32, d[3] as i32);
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
            *p = clip(*p as i32 + ((r + 32) >> 6));
        }
    }
    *c = [0; 16];
}

/// Only the DC coefficient: every sample moves by the same amount.
pub(super) fn add4x4_dc(dst: &mut [u8], stride: usize, c: &mut [i16; 16]) {
    let dc = (c[0] as i32 + 32) >> 6;
    c[0] = 0;
    for row in dst.chunks_mut(stride).take(4) {
        for p in &mut row[..4] {
            *p = clip(*p as i32 + dc);
        }
    }
}

/// The 8x8 inverse transform of `c` (raster order) added to `dst`. `c`
/// is left zeroed.
pub(super) fn add8x8(dst: &mut [u8], stride: usize, c: &mut [i16; 64]) {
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
            *d = c[i * 8 + k] as i32;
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
            *p = clip(*p as i32 + ((r + 32) >> 6));
        }
    }
    *c = [0; 64];
}

pub(super) fn add8x8_dc(dst: &mut [u8], stride: usize, c: &mut [i16; 64]) {
    let dc = (c[0] as i32 + 32) >> 6;
    c[0] = 0;
    for row in dst.chunks_mut(stride).take(8) {
        for p in &mut row[..8] {
            *p = clip(*p as i32 + dc);
        }
    }
}

/// The Intra_16x16 luma DC transform (8-320) of `c`, raster order,
/// scaled by `scale` (LevelScale4x4 at 0,0 shifted by qP / 6, 8-321 and
/// 8-322) into the DC of each block's coefficients, `blocks` in raster
/// order.
pub(super) fn luma_dc(c: &[i32; 16], scale: i32, blocks: &mut [[i16; 16]; 16]) {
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
            blocks[i * 4 + j][0] = (f.wrapping_mul(scale).wrapping_add(32) >> 6) as i16;
        }
    }
}

/// The 4:2:0 chroma DC transform (8-325) and scaling (8-326) of `c` into
/// the DC of the four blocks.
pub(super) fn chroma_dc(c: &[i32; 4], scale: i32, blocks: &mut [[i16; 16]]) {
    let f = [c[0] + c[1] + c[2] + c[3], c[0] - c[1] + c[2] - c[3], c[0] + c[1] - c[2] - c[3], c[0] - c[1] - c[2] + c[3]];
    for (b, f) in blocks.iter_mut().zip(f) {
        b[0] = (f.wrapping_mul(scale) >> 5) as i16;
    }
}
