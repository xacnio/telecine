//! The 8x8 inverse DCT of H.262 7.5, to the accuracy IEEE 1180 asks:
//! separable, in single precision, rows of zeros skipped, then rounded to
//! the nearest integer.

type Row = [f32; 8];

#[inline(always)]
fn plus(a: Row, b: Row) -> Row {
    std::array::from_fn(|i| a[i] + b[i])
}

#[inline(always)]
fn minus(a: Row, b: Row) -> Row {
    std::array::from_fn(|i| a[i] - b[i])
}

/// `k * a + l * b`.
#[inline(always)]
fn mix(k: f32, a: Row, l: f32, b: Row) -> Row {
    std::array::from_fn(|i| k * a[i] + l * b[i])
}

/// `cos(k pi / 16) / 2` for k from 0 to 7.
const C: [f32; 8] = [0.5, 0.490_392_64, 0.461_939_77, 0.415_734_8, 0.353_553_38, 0.277_785_12, 0.191_341_72, 0.097_545_16];

/// The one-dimensional inverse transform of the rows of `x`, eight
/// columns at a time: `out[n]` is the sum over k of
/// `c(k) / 2 * cos((2n + 1) k pi / 16) * x[k]`, c(0) = 1 / sqrt(2), split
/// into the even and the odd k as `cos((2(7 - n) + 1) k pi / 16)` is
/// `(-1)^k cos((2n + 1) k pi / 16)`. With `low`, rows 4 to 7 are zero.
#[inline(always)]
fn pass(x: &[Row; 8], low: bool) -> [Row; 8] {
    let (a0, a1, b0, b1, o);
    if low {
        a0 = x[0].map(|v| C[4] * v);
        a1 = a0;
        b0 = x[2].map(|v| C[2] * v);
        b1 = x[2].map(|v| C[6] * v);
        o = [
            mix(C[1], x[1], C[3], x[3]),
            mix(C[3], x[1], -C[7], x[3]),
            mix(C[5], x[1], -C[1], x[3]),
            mix(C[7], x[1], -C[5], x[3]),
        ];
    } else {
        a0 = plus(x[0], x[4]).map(|v| C[4] * v);
        a1 = minus(x[0], x[4]).map(|v| C[4] * v);
        b0 = mix(C[2], x[2], C[6], x[6]);
        b1 = mix(C[6], x[2], -C[2], x[6]);
        o = [
            plus(mix(C[1], x[1], C[3], x[3]), mix(C[5], x[5], C[7], x[7])),
            minus(mix(C[3], x[1], -C[7], x[3]), mix(C[1], x[5], C[5], x[7])),
            plus(mix(C[5], x[1], -C[1], x[3]), mix(C[7], x[5], C[3], x[7])),
            plus(mix(C[7], x[1], -C[5], x[3]), mix(C[3], x[5], -C[1], x[7])),
        ];
    }
    let e = [plus(a0, b0), plus(a1, b1), minus(a1, b1), minus(a0, b0)];
    [
        plus(e[0], o[0]),
        plus(e[1], o[1]),
        plus(e[2], o[2]),
        plus(e[3], o[3]),
        minus(e[3], o[3]),
        minus(e[2], o[2]),
        minus(e[1], o[1]),
        minus(e[0], o[0]),
    ]
}

#[inline(always)]
fn transpose(m: &[Row; 8]) -> [Row; 8] {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}

/// The samples of `coefs` (natural order), whose nonzero values lie in the
/// rows set in `rows`, transposed: `[x][y]`.
#[inline(always)]
fn transform(coefs: &[i32; 64], rows: u8) -> [[f32; 8]; 8] {
    let input: [Row; 8] = std::array::from_fn(|v| std::array::from_fn(|u| coefs[v * 8 + u] as f32));
    let columns = pass(&input, rows & 0xf0 == 0);
    pass(&transpose(&columns), false)
}

/// Rounds to the nearest integer, halves up, within -256 to 255.
#[inline(always)]
fn round(x: f32) -> i32 {
    // SAFETY: Clamped, the value is finite and far inside the range of i32.
    unsafe { (x.clamp(-256., 255.) + 256.5).to_int_unchecked::<i32>() - 256 }
}

/// Writes the block of an intra macroblock, `pitch` bytes a row.
pub(super) fn put(coefs: &[i32; 64], rows: u8, out: &mut [u8], pitch: usize) {
    let samples = transform(coefs, rows);
    for (y, row) in out.chunks_mut(pitch).take(8).enumerate() {
        for (o, s) in row[..8].iter_mut().zip(&samples) {
            *o = round(s[y]).clamp(0, 255) as u8;
        }
    }
}

/// Adds the block to the prediction in `out`.
pub(super) fn add(coefs: &[i32; 64], rows: u8, out: &mut [u8], pitch: usize) {
    let samples = transform(coefs, rows);
    for (y, row) in out.chunks_mut(pitch).take(8).enumerate() {
        for (o, s) in row[..8].iter_mut().zip(&samples) {
            *o = (*o as i32 + round(s[y])).clamp(0, 255) as u8;
        }
    }
}

/// `put` for a block of the DC coefficient `dc` alone, whose samples are all dc / 8.
pub(super) fn put_dc(dc: i32, out: &mut [u8], pitch: usize) {
    let v = ((dc + 4) >> 3).clamp(0, 255) as u8;
    for row in out.chunks_mut(pitch).take(8) {
        row[..8].fill(v);
    }
}

/// `add` for a block of the DC coefficient alone.
pub(super) fn add_dc(dc: i32, out: &mut [u8], pitch: usize) {
    let v = ((dc + 4) >> 3).clamp(-256, 255);
    for row in out.chunks_mut(pitch).take(8) {
        for o in &mut row[..8] {
            *o = (*o as i32 + v).clamp(0, 255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The direct double-precision definition, rounded.
    fn reference(coefs: &[i32; 64]) -> [i32; 64] {
        let c = |u: usize| if u == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1. };
        let cos = |a: usize, b: usize| ((2 * a + 1) as f64 * b as f64 * std::f64::consts::PI / 16.).cos();
        std::array::from_fn(|i| {
            let (y, x) = (i / 8, i % 8);
            let mut sum = 0.;
            for v in 0..8 {
                for u in 0..8 {
                    sum += c(u) * c(v) / 4. * coefs[v * 8 + u] as f64 * cos(x, u) * cos(y, v);
                }
            }
            (sum.round() as i32).clamp(-256, 255)
        })
    }

    /// The IEEE 1180 test: random blocks of the DCT of random samples in
    /// -L..=H, peak error at most 1, the stated mean square and mean errors.
    #[test]
    fn meets_ieee_1180() {
        let mut seed = 1u64;
        let mut random = |low: i64, high: i64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            low + ((seed >> 33) as i64 % (high - low + 1))
        };
        for (low, high, sign) in [(-256, 255, 1), (-5, 5, 1), (-300, 300, 1), (-256, 255, -1), (-5, 5, -1)] {
            let (mut square, mut mean) = ([0f64; 64], [0f64; 64]);
            let blocks = 10_000;
            for _ in 0..blocks {
                // The forward DCT of random samples, rounded and saturated, as the test does.
                let samples: [f64; 64] = std::array::from_fn(|_| (sign * random(low, high)) as f64);
                let c = |u: usize| if u == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1. };
                let cos = |a: usize, b: usize| ((2 * a + 1) as f64 * b as f64 * std::f64::consts::PI / 16.).cos();
                let coefs: [i32; 64] = std::array::from_fn(|i| {
                    let (v, u) = (i / 8, i % 8);
                    let mut sum = 0.;
                    for y in 0..8 {
                        for x in 0..8 {
                            sum += c(u) * c(v) / 4. * samples[y * 8 + x] * cos(x, u) * cos(y, v);
                        }
                    }
                    (sum.round() as i32).clamp(-2048, 2047)
                });
                let want = reference(&coefs);
                let got = transform(&coefs, 0xff);
                for i in 0..64 {
                    let e = (round(got[i % 8][i / 8]) - want[i]) as f64;
                    assert!(e.abs() <= 1., "peak error");
                    square[i] += e * e;
                    mean[i] += e;
                }
            }
            let n = blocks as f64;
            assert!(square.iter().all(|s| s / n <= 0.06));
            assert!(square.iter().sum::<f64>() / n / 64. <= 0.02);
            assert!(mean.iter().all(|m| (m / n).abs() <= 0.015));
            assert!((mean.iter().sum::<f64>() / n / 64.).abs() <= 0.0015);
        }
    }

    #[test]
    fn dc_alone_matches_the_transform() {
        for dc in [-2048, -1000, -5, -4, -3, 0, 3, 4, 5, 12, 1000, 2047] {
            let mut coefs = [0; 64];
            coefs[0] = dc;
            let (mut a, mut b) = ([128u8; 64], [128u8; 64]);
            add(&coefs, 1, &mut a, 8);
            add_dc(dc, &mut b, 8);
            assert_eq!(a, b, "{dc}");
        }
    }
}

