//! Forward transforms, built from the decoder's inverse ones: each 1D
//! transform of the specification is a scaled orthogonal matrix, so its
//! transpose over the squared scale undoes it. The 2D scaling follows the
//! inverse's row shift, column shift and 2:1 rectangle factor, so that the
//! output compares with dequantized coefficients.

use std::sync::LazyLock;

use crate::av1dec::common::*;
use crate::av1dec::itx::{inverse_1d, kinds, K_ADST, K_IDTX, TRANSFORM_ROW_SHIFT};

/// One forward 1D transform: `t[x * n + j]` is the weight of input `x` in
/// output `j`.
struct Matrix {
    n: usize,
    t: Vec<f32>,
}

/// By kind (DCT, ADST, identity), then log2 of the size less 2.
static MATRICES: LazyLock<[[Option<Matrix>; 5]; 3]> = LazyLock::new(|| {
    std::array::from_fn(|kind| {
        std::array::from_fn(|i| {
            let log2 = i as u32 + 2;
            let kind = kind as u8;
            if (kind == K_ADST && log2 > 4) || (kind == K_IDTX && log2 > 5) {
                return None;
            }
            let n = 1usize << log2;
            const AMP: f64 = 16384.0;
            // a[y][k]: output y of the inverse for input k.
            let mut a = vec![0f64; n * n];
            for k in 0..n {
                let mut t = [0i32; 64];
                t[k] = AMP as i32;
                inverse_1d(kind, log2, &mut t);
                for y in 0..n {
                    a[y * n + k] = t[y] as f64 / AMP;
                }
            }
            let gain2 = a.iter().map(|v| v * v).sum::<f64>() / n as f64;
            let t = (0..n * n).map(|i| (a[i] / gain2) as f32).collect();
            Some(Matrix { n, t })
        })
    })
});

fn matrix(kind: u8, log2: u32) -> &'static Matrix {
    MATRICES[kind as usize][log2 as usize - 2].as_ref().unwrap_or_else(|| MATRICES[0][log2 as usize - 2].as_ref().unwrap())
}

/// How much larger coefficients are than an orthonormal transform's, squared.
pub(super) fn scale2(tx_size: u8) -> f32 {
    let (w, h) = (tx_w(tx_size) as f32, tx_h(tx_size) as f32);
    let rect = if TX_W_LOG2[tx_size as usize].abs_diff(TX_H_LOG2[tx_size as usize]) == 1 { 0.5 } else { 1.0 };
    let shift = (1u32 << (2 * (TRANSFORM_ROW_SHIFT[tx_size as usize] + 4))) as f32;
    shift / (w * h / 4.0 * rect)
}

/// The forward transform of the `w` x `h` residual `res` (rows `w` apart)
/// into `out[i * tw + j]`, row i and column j of the coefficients the
/// decoder reads, tw and th capped at 32. `tmp` holds 2048 values between
/// the passes.
pub(super) fn forward(res: &[i32], tx_size: u8, tx_type: u8, out: &mut [f32], tmp: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        return unsafe { forward_avx2(res, tx_size, tx_type, out, tmp) };
    }
    forward_any(res, tx_size, tx_type, out, tmp)
}

/// [`forward`] built for AVX2: the same sums in the same order, wider.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn forward_avx2(res: &[i32], tx_size: u8, tx_type: u8, out: &mut [f32], tmp: &mut [f32]) {
    forward_any(res, tx_size, tx_type, out, tmp)
}

#[inline(always)]
fn forward_any(res: &[i32], tx_size: u8, tx_type: u8, out: &mut [f32], tmp: &mut [f32]) {
    let (log2w, log2h) = (TX_W_LOG2[tx_size as usize] as u32, TX_H_LOG2[tx_size as usize] as u32);
    let (w, h) = (1usize << log2w, 1usize << log2h);
    let (tw, th) = (w.min(32), h.min(32));
    let (row_kind, col_kind) = kinds(tx_type);
    let (fr, fc) = (matrix(row_kind, log2w), matrix(col_kind, log2h));
    debug_assert!(fr.n == w && fc.n == h);
    let rect = if log2w.abs_diff(log2h) == 1 { std::f32::consts::SQRT_2 } else { 1.0 };
    let scale = (1u32 << (TRANSFORM_ROW_SHIFT[tx_size as usize] + 4)) as f32 * rect;
    // Rows: tmp[y][j] = sum over x of res[y][x] * fr[x][j].
    let tmp = &mut tmp[..h * tw];
    tmp.fill(0.0);
    for y in 0..h {
        let row = &mut tmp[y * tw..(y + 1) * tw];
        for (x, &r) in res[y * w..(y + 1) * w].iter().enumerate() {
            if r == 0 {
                continue;
            }
            let r = r as f32;
            for (o, &m) in row.iter_mut().zip(&fr.t[x * w..x * w + tw]) {
                *o += r * m;
            }
        }
    }
    // Columns: out[i][j] = sum over y of fc[y][i] * tmp[y][j].
    let out = &mut out[..tw * th];
    out.fill(0.0);
    for y in 0..h {
        let src = &tmp[y * tw..(y + 1) * tw];
        for i in 0..th {
            let m = fc.t[y * h + i] * scale;
            for (o, &s) in out[i * tw..(i + 1) * tw].iter_mut().zip(src) {
                *o += m * s;
            }
        }
    }
}

/// Sum of absolute Hadamard coefficients of the `w` x `h` difference
/// between the rows of `src` and `pred` (each row `w` long), in 8x8 parts
/// (4x4 when a side is 4), scaled to an orthonormal transform's.
pub(super) fn satd<'a>(src: impl Fn(usize) -> &'a [u8], pred: impl Fn(usize) -> &'a [u8], w: usize, h: usize) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present.
        return unsafe { satd_avx2(src, pred, w, h) };
    }
    satd_any(src, pred, w, h)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn satd_avx2<'a>(src: impl Fn(usize) -> &'a [u8], pred: impl Fn(usize) -> &'a [u8], w: usize, h: usize) -> u32 {
    satd_any(src, pred, w, h)
}

#[inline(always)]
fn satd_any<'a>(src: impl Fn(usize) -> &'a [u8], pred: impl Fn(usize) -> &'a [u8], w: usize, h: usize) -> u32 {
    let mut total = 0;
    if w >= 8 && h >= 8 {
        for by in (0..h).step_by(8) {
            for bx in (0..w).step_by(8) {
                let d = std::array::from_fn(|i| {
                    let (s, p) = (&src(by + i)[bx..bx + 8], &pred(by + i)[bx..bx + 8]);
                    std::array::from_fn(|k| s[k] as i32 - p[k] as i32)
                });
                total += hadamard::<8>(d) / 8;
            }
        }
    } else {
        for by in (0..h).step_by(4) {
            for bx in (0..w).step_by(4) {
                let d = std::array::from_fn(|i| {
                    let (s, p) = (&src(by + i)[bx..bx + 4], &pred(by + i)[bx..bx + 4]);
                    std::array::from_fn(|k| s[k] as i32 - p[k] as i32)
                });
                total += hadamard::<4>(d) / 4;
            }
        }
    }
    total
}

/// Sum of the absolute 2D Hadamard transform of `d`.
#[inline(always)]
fn hadamard<const N: usize>(mut d: [[i32; N]; N]) -> u32 {
    for pass in 0..2 {
        let mut h = N / 2;
        while h >= 1 {
            for i in 0..N {
                if i & h == 0 {
                    let (a, b) = (d[i], d[i + h]);
                    d[i] = std::array::from_fn(|k| a[k] + b[k]);
                    d[i + h] = std::array::from_fn(|k| a[k] - b[k]);
                }
            }
            h /= 2;
        }
        if pass == 0 {
            d = std::array::from_fn(|i| std::array::from_fn(|k| d[k][i]));
        }
    }
    d.iter().flatten().map(|v| v.unsigned_abs()).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::av1dec::common::Plane;
    use crate::av1dec::tables::TX_SIZE_SQR_UP;

    /// Forward then the decoder's inverse gives the residual back, for
    /// every intra transform type and size.
    #[test]
    fn inverse_undoes_it() {
        let mut seed = 99u64;
        for tx in 0..TX_SIZES_ALL as u8 {
            let (w, h) = (tx_w(tx), tx_h(tx));
            let types: &[u8] = if TX_SIZE_SQR_UP[tx as usize] >= TX_32X32 {
                &[DCT_DCT]
            } else {
                &[DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST, IDTX, V_DCT, H_DCT]
            };
            for &tx_type in types {
                let mut res = vec![0i32; w * h];
                for (i, r) in res.iter_mut().enumerate() {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    // Smooth enough that a 64-wide transform keeps it.
                    let (x, y) = ((i % w) as f32, (i / w) as f32);
                    let noise = ((seed >> 60) as i32 - 8) * (w < 64 && h < 64) as i32;
                    *r = (40.0 * ((x * 0.07).sin() + (y * 0.05).cos())) as i32 + noise;
                }
                let mut c = vec![0f32; 1024];
                forward(&res, tx, tx_type, &mut c, &mut [0.0; 2048]);
                let mut coefs: Vec<i32> = c.iter().map(|v| v.round() as i32).collect();
                let mut plane = Plane::<u16>::new(64, 64);
                plane.data.fill(512);
                let view = plane.view();
                crate::av1dec::itx::reconstruct(&view, 0, 0, &mut coefs, tx, tx_type, false, 10, 1024);
                let mut worst = 0;
                for y in 0..h {
                    for x in 0..w {
                        worst = worst.max((plane.at(x, y) as i32 - 512 - res[y * w + x]).abs());
                    }
                }
                assert!(worst <= 2, "tx {tx} type {tx_type}: off by {worst}");
            }
        }
    }
}
