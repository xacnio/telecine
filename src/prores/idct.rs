//! The 8x8 inverse DCT of RDD 36 in single precision, straight to samples.

/// cos(k pi / 16).
const C1: f32 = 0.980_785_3;
const C2: f32 = 0.923_879_5;
const C3: f32 = 0.831_469_6;
const C4: f32 = std::f32::consts::FRAC_1_SQRT_2;
const C5: f32 = 0.555_570_24;
const C6: f32 = 0.382_683_43;
const C7: f32 = 0.195_090_32;

/// Eight lanes.
type V = [f32; 8];

#[inline(always)]
fn add(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] + b[i])
}

#[inline(always)]
fn sub(a: V, b: V) -> V {
    std::array::from_fn(|i| a[i] - b[i])
}

#[inline(always)]
fn mul(a: V, c: f32) -> V {
    a.map(|v| v * c)
}

/// The 1-D transform, C(0) = 1 / sqrt(2), of eight columns at once:
/// `x[k]` holds coefficient k of each.
#[inline(always)]
fn idct8(x: &[V; 8]) -> [V; 8] {
    let [x0, x1, x2, x3, x4, x5, x6, x7] = *x;
    let (ee0, ee1) = (mul(add(x0, x4), C4), mul(sub(x0, x4), C4));
    let (eo0, eo1) = (add(mul(x2, C2), mul(x6, C6)), sub(mul(x2, C6), mul(x6, C2)));
    let e = [add(ee0, eo0), add(ee1, eo1), sub(ee1, eo1), sub(ee0, eo0)];
    let o = [
        add(add(mul(x1, C1), mul(x3, C3)), add(mul(x5, C5), mul(x7, C7))),
        sub(sub(mul(x1, C3), mul(x3, C7)), add(mul(x5, C1), mul(x7, C5))),
        add(sub(mul(x1, C5), mul(x3, C1)), add(mul(x5, C7), mul(x7, C3))),
        add(sub(mul(x1, C7), mul(x3, C5)), sub(mul(x5, C3), mul(x7, C1))),
    ];
    [
        add(e[0], o[0]),
        add(e[1], o[1]),
        add(e[2], o[2]),
        add(e[3], o[3]),
        sub(e[3], o[3]),
        sub(e[2], o[2]),
        sub(e[1], o[1]),
        sub(e[0], o[0]),
    ]
}

fn transpose<T: Copy>(m: &[[T; 8]; 8]) -> [[T; 8]; 8] {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}

/// [`transpose`] of floats, four by four in SSE registers.
#[cfg(target_arch = "x86_64")]
fn transpose_f32(m: &[V; 8]) -> [V; 8] {
    use std::arch::x86_64::*;
    let mut out = [[0f32; 8]; 8];
    for (bi, bj) in [(0, 0), (0, 4), (4, 0), (4, 4)] {
        // SAFETY: SSE is part of x86-64; every load and store is of four
        // floats inside the arrays.
        unsafe {
            let r: [__m128; 4] = std::array::from_fn(|k| _mm_loadu_ps(m[bi + k][bj..].as_ptr()));
            let (t0, t1) = (_mm_unpacklo_ps(r[0], r[1]), _mm_unpacklo_ps(r[2], r[3]));
            let (t2, t3) = (_mm_unpackhi_ps(r[0], r[1]), _mm_unpackhi_ps(r[2], r[3]));
            let c = [_mm_movelh_ps(t0, t1), _mm_movehl_ps(t1, t0), _mm_movelh_ps(t2, t3), _mm_movehl_ps(t3, t2)];
            for (k, c) in c.into_iter().enumerate() {
                _mm_storeu_ps(out[bj + k][bi..].as_mut_ptr(), c);
            }
        }
    }
    out
}

#[cfg(not(target_arch = "x86_64"))]
fn transpose_f32(m: &[V; 8]) -> [V; 8] {
    transpose(m)
}

/// Samples of `depth` bits from a block of coefficients that are 8 times
/// the dequantized ones, in raster order. The transform's 1/4, the 1/8 and
/// the step to `depth` bits, 2^depth / 512, come together as one scale.
/// Samples keep to the video levels, clear of the 10-bit timing codes:
/// 4 to 1019 at 10 bits, 16 to 4079 at 12.
pub(super) fn idct(block: &[i32; 64], depth: u8, out: &mut [[u16; 8]; 8]) {
    let scale = 1. / (1u32 << (14 - depth)) as f32;
    let mid = (1u32 << (depth - 1)) as f32 + 0.5;
    let (min, max) = (1i32 << (depth - 8), (1i32 << depth) - (1 << (depth - 8)) - 1);
    let rows: [[f32; 8]; 8] = std::array::from_fn(|v| std::array::from_fn(|u| block[v * 8 + u] as f32 * scale));
    // Down each column, then across each row: the second pass's columns are the rows.
    let across = idct8(&transpose_f32(&idct8(&rows)));
    // Clamped first, so the plain truncating conversion is safe and vectorizes.
    let (low, high) = (min as f32, max as f32 + 0.5);
    // SAFETY: The value is clamped into the range of the integer.
    let sample = |a: f32| unsafe { (a + mid).clamp(low, high).to_int_unchecked::<i32>() } as u16;
    *out = transpose(&across.map(|column| column.map(sample)));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference of RDD 36 Annex A: the transform in double precision.
    fn reference(f: &[f64; 64]) -> [f64; 64] {
        let c = |k: usize| if k == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1. };
        let cos = |x: usize, k: usize| ((2 * x + 1) as f64 * k as f64 * std::f64::consts::PI / 16.).cos();
        std::array::from_fn(|i| {
            let (y, x) = (i / 8, i % 8);
            let mut sum = 0.;
            for v in 0..8 {
                for u in 0..8 {
                    sum += c(u) * c(v) * f[v * 8 + u] * cos(x, u) * cos(y, v);
                }
            }
            sum / 4.
        })
    }

    fn forward(p: &[f64; 64]) -> [f64; 64] {
        let c = |k: usize| if k == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1. };
        let cos = |x: usize, k: usize| ((2 * x + 1) as f64 * k as f64 * std::f64::consts::PI / 16.).cos();
        std::array::from_fn(|i| {
            let (v, u) = (i / 8, i % 8);
            let mut sum = 0.;
            for y in 0..8 {
                for x in 0..8 {
                    sum += p[y * 8 + x] * cos(x, u) * cos(y, v);
                }
            }
            c(u) * c(v) * sum / 4.
        })
    }

    /// Annex A's accuracy test, its errors measured on the samples of
    /// 12 bits, a step of 1/8 of the reference's unit: the transform's own
    /// error over that step keeps far inside the limits, and no sample is
    /// off by more than rounding.
    #[test]
    fn meets_annex_a() {
        // The generator of IEEE 1180's appendix.
        let mut seed: i64 = 1;
        let mut random = |low: i64, high: i64| {
            seed = (seed * 1103515245 + 12345) % (1 << 31);
            let x = seed as f64 / (i32::MAX as f64 + 1.);
            (x * (low + high + 1) as f64) as i64 - low
        };
        for (low, high) in [(2048, 2047), (40, 40), (2400, 2400)] {
            let (mut worst, mut total, mut squares, mut n) = (0f64, 0f64, 0f64, 0f64);
            for _ in 0..2000 {
                let pixels: [f64; 64] = std::array::from_fn(|_| random(low, high) as f64 / 8.);
                let coeffs = forward(&pixels).map(|c| ((c * 4.).round() / 4.).clamp(-2048., 2047.75));
                let want = reference(&coeffs).map(|v| v.clamp(-256., 256.));
                let block: [i32; 64] = coeffs.map(|c| (c * 8.) as i32);
                let mut got = [[0u16; 8]; 8];
                idct(&block, 12, &mut got);
                for (i, &w) in want.iter().enumerate() {
                    // The sample the exact value rounds to, at 12 bits: 8 (v + 256).
                    let exact = (8. * (w + 256.)).clamp(16., 4079.);
                    let err = got[i / 8][i % 8] as f64 - exact;
                    worst = worst.max(err.abs());
                    total += err;
                    squares += err * err;
                    n += 1.;
                }
            }
            assert!(worst <= 0.5 + 1e-3, "{low} {high}: worst {worst}");
            assert!((total / n).abs() < 0.01, "{low} {high}: mean {}", total / n);
            assert!(squares / n < 0.1, "{low} {high}: mean square {}", squares / n);
        }
    }
}
