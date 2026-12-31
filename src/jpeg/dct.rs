//! The integer 8x8 DCTs of Loeffler, Ligtenberg and Moschytz, with 13-bit
//! constants, so that pictures decode the same as with libjpeg.
// The IDCT and FDCT follow jidctint.c and jfdctint.c of the Independent JPEG
// Group's software, Copyright (C) 1991-1998 Thomas G. Lane, IJG license.

const CONST_BITS: u32 = 13;
const PASS1_BITS: u32 = 2;

const F0_298631336: i32 = 2446;
const F0_390180644: i32 = 3196;
const F0_541196100: i32 = 4433;
const F0_765366865: i32 = 6270;
const F0_899976223: i32 = 7373;
const F1_175875602: i32 = 9633;
const F1_501321110: i32 = 12299;
const F1_847759065: i32 = 15137;
const F1_961570560: i32 = 16069;
const F2_053119869: i32 = 16819;
const F2_562915447: i32 = 20995;
const F3_072711026: i32 = 25172;

/// Largest dequantized coefficient taken; real ones stay far below it, and
/// it keeps the first pass within 32 bits.
const LIMIT: i32 = 1 << 14;

#[inline(always)]
fn descale(x: i32, n: u32) -> i32 {
    (x + (1 << (n - 1))) >> n
}

#[inline(always)]
fn descale64(x: i64, n: u32) -> i64 {
    (x + (1 << (n - 1))) >> n
}

#[inline(always)]
fn sample(v: i64) -> u8 {
    (v + 128).clamp(0, 255) as u8
}

/// One 1-D pass of the inverse transform over `s0..s7`, before descaling:
/// the even part's sums and the odd part's.
macro_rules! inverse {
    ($t:ty, $s:expr, $even_shift:expr) => {{
        let s = $s;
        let z2 = s[2];
        let z3 = s[6];
        let z1 = (z2 + z3) * F0_541196100 as $t;
        let tmp2 = z1 + z3 * -(F1_847759065 as $t);
        let tmp3 = z1 + z2 * F0_765366865 as $t;
        let tmp0 = (s[0] + s[4]) << $even_shift;
        let tmp1 = (s[0] - s[4]) << $even_shift;
        let (tmp10, tmp13, tmp11, tmp12) = (tmp0 + tmp3, tmp0 - tmp3, tmp1 + tmp2, tmp1 - tmp2);

        let (mut t0, mut t1, mut t2, mut t3) = (s[7], s[5], s[3], s[1]);
        let z1 = t0 + t3;
        let z2 = t1 + t2;
        let z3 = t0 + t2;
        let z4 = t1 + t3;
        let z5 = (z3 + z4) * F1_175875602 as $t;
        t0 *= F0_298631336 as $t;
        t1 *= F2_053119869 as $t;
        t2 *= F3_072711026 as $t;
        t3 *= F1_501321110 as $t;
        let z1 = z1 * -(F0_899976223 as $t);
        let z2 = z2 * -(F2_562915447 as $t);
        let z3 = z3 * -(F1_961570560 as $t) + z5;
        let z4 = z4 * -(F0_390180644 as $t) + z5;
        t0 += z1 + z3;
        t1 += z2 + z4;
        t2 += z2 + z3;
        t3 += z1 + z4;
        [tmp10 + t3, tmp11 + t2, tmp12 + t1, tmp13 + t0, tmp13 - t0, tmp12 - t1, tmp11 - t2, tmp10 - t3]
    }};
}

/// The samples of a block of `coefs`, in natural order, dequantized by `q`,
/// written as 8 rows of 8 from the start of `out`, `stride` apart.
pub(super) fn idct(coefs: &[i16; 64], q: &[u16; 64], out: &mut [u8], stride: usize) {
    let out = &mut out[..7 * stride + 8];
    if coefs[1..].iter().all(|&c| c == 0) {
        let dc = (coefs[0] as i32 * q[0] as i32).clamp(-LIMIT, LIMIT);
        let v = sample(descale(dc << PASS1_BITS, PASS1_BITS + 3) as i64);
        for row in 0..8 {
            out[row * stride..row * stride + 8].fill(v);
        }
        return;
    }
    let mut d = [0i32; 64];
    for (d, (&c, &q)) in d.iter_mut().zip(coefs.iter().zip(q)) {
        *d = (c as i32 * q as i32).clamp(-LIMIT, LIMIT);
    }
    // Columns, kept scaled up by PASS1_BITS.
    let mut ws = [0i32; 64];
    for col in 0..8 {
        let s: [i32; 8] = std::array::from_fn(|k| d[col + 8 * k]);
        if s[1..].iter().all(|&v| v == 0) {
            for k in 0..8 {
                ws[col + 8 * k] = s[0] << PASS1_BITS;
            }
            continue;
        }
        let r = inverse!(i32, s, CONST_BITS);
        for k in 0..8 {
            ws[col + 8 * k] = descale(r[k], CONST_BITS - PASS1_BITS);
        }
    }
    // Rows, in 64 bits: corrupt data can make the columns large.
    for row in 0..8 {
        let line = &mut out[row * stride..row * stride + 8];
        let w = &ws[row * 8..row * 8 + 8];
        if w[1..].iter().all(|&v| v == 0) {
            line.fill(sample(descale(w[0], PASS1_BITS + 3) as i64));
            continue;
        }
        let s: [i64; 8] = std::array::from_fn(|k| w[k] as i64);
        let r = inverse!(i64, s, CONST_BITS);
        for (o, v) in line.iter_mut().zip(r) {
            *o = sample(descale64(v, CONST_BITS + PASS1_BITS + 3));
        }
    }
}

/// The forward transform of 64 samples less 128, in natural order, in place;
/// the results come out eight times the size T.81 gives.
pub(super) fn fdct(data: &mut [i32; 64]) {
    // Rows, scaled up by PASS1_BITS.
    for row in data.as_chunks_mut::<8>().0 {
        let tmp0 = row[0] + row[7];
        let tmp7 = row[0] - row[7];
        let tmp1 = row[1] + row[6];
        let tmp6 = row[1] - row[6];
        let tmp2 = row[2] + row[5];
        let tmp5 = row[2] - row[5];
        let tmp3 = row[3] + row[4];
        let tmp4 = row[3] - row[4];
        let r = forward(
            [tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7],
            |v| v << PASS1_BITS,
            |v| descale(v, CONST_BITS - PASS1_BITS),
        );
        row.copy_from_slice(&r);
    }
    // Columns, the scaling taken out again.
    for col in 0..8 {
        let s: [i32; 8] = std::array::from_fn(|k| data[col + 8 * k]);
        let t = [s[0] + s[7], s[1] + s[6], s[2] + s[5], s[3] + s[4], s[3] - s[4], s[2] - s[5], s[1] - s[6], s[0] - s[7]];
        let r = forward(t, |v| descale(v, PASS1_BITS), |v| descale(v, CONST_BITS + PASS1_BITS));
        for k in 0..8 {
            data[col + 8 * k] = r[k];
        }
    }
}

/// One 1-D forward pass over the sums `tmp0..tmp3` and differences
/// `tmp4..tmp7` of mirrored samples.
#[inline(always)]
fn forward(t: [i32; 8], even: impl Fn(i32) -> i32, odd: impl Fn(i32) -> i32) -> [i32; 8] {
    let [tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7] = t;
    let tmp10 = tmp0 + tmp3;
    let tmp13 = tmp0 - tmp3;
    let tmp11 = tmp1 + tmp2;
    let tmp12 = tmp1 - tmp2;
    let mut out = [0i32; 8];
    out[0] = even(tmp10 + tmp11);
    out[4] = even(tmp10 - tmp11);
    let z1 = (tmp12 + tmp13) * F0_541196100;
    out[2] = odd(z1 + tmp13 * F0_765366865);
    out[6] = odd(z1 - tmp12 * F1_847759065);

    let z1 = tmp4 + tmp7;
    let z2 = tmp5 + tmp6;
    let z3 = tmp4 + tmp6;
    let z4 = tmp5 + tmp7;
    let z5 = (z3 + z4) * F1_175875602;
    let tmp4 = tmp4 * F0_298631336;
    let tmp5 = tmp5 * F2_053119869;
    let tmp6 = tmp6 * F3_072711026;
    let tmp7 = tmp7 * F1_501321110;
    let z1 = -z1 * F0_899976223;
    let z2 = -z2 * F2_562915447;
    let z3 = -z3 * F1_961570560 + z5;
    let z4 = -z4 * F0_390180644 + z5;
    out[7] = odd(tmp4 + z1 + z3);
    out[5] = odd(tmp5 + z2 + z4);
    out[3] = odd(tmp6 + z2 + z3);
    out[1] = odd(tmp7 + z1 + z4);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The transforms by their definition (T.81 A.3.3), in floating point.
    fn reference_fdct(s: &[i32; 64]) -> [f64; 64] {
        let c = |u: usize| if u == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        std::array::from_fn(|i| {
            let (v, u) = (i / 8, i % 8);
            let mut sum = 0.0;
            for y in 0..8 {
                for x in 0..8 {
                    sum += s[y * 8 + x] as f64
                        * (((2 * x + 1) * u) as f64 * std::f64::consts::PI / 16.0).cos()
                        * (((2 * y + 1) * v) as f64 * std::f64::consts::PI / 16.0).cos();
                }
            }
            sum * c(u) * c(v) / 4.0
        })
    }

    fn block(seed: u32) -> [i32; 64] {
        let mut x = seed;
        std::array::from_fn(|i| {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            ((x >> 16) % 256) as i32 / 2 + (i as i32 % 8) * 9 - 128 + 30
        })
    }

    #[test]
    fn forward_matches_the_definition() {
        for seed in 0..20 {
            let s = block(seed).map(|v| v.clamp(-128, 127));
            let mut d = s;
            fdct(&mut d);
            let r = reference_fdct(&s);
            for i in 0..64 {
                assert!((d[i] as f64 / 8.0 - r[i]).abs() < 0.6, "seed {seed} at {i}: {} vs {}", d[i] as f64 / 8.0, r[i]);
            }
        }
    }

    #[test]
    fn inverse_undoes_forward() {
        for seed in 0..20 {
            let s = block(seed).map(|v| v.clamp(-128, 127));
            let mut d = s;
            fdct(&mut d);
            // Quantized by 1: coefficients are the transform over 8.
            let coefs: [i16; 64] = d.map(|v| ((v as f64) / 8.0).round() as i16);
            let mut out = [0u8; 64];
            idct(&coefs, &[1; 64], &mut out, 8);
            for i in 0..64 {
                assert!((out[i] as i32 - 128 - s[i]).abs() <= 1, "seed {seed} at {i}");
            }
        }
    }

    #[test]
    fn huge_coefficients_do_not_overflow() {
        let coefs = [i16::MIN; 64];
        let mut out = [0u8; 64];
        idct(&coefs, &[u16::MAX; 64], &mut out, 8);
        let coefs: [i16; 64] = std::array::from_fn(|i| if i % 3 == 0 { i16::MAX } else { i16::MIN });
        idct(&coefs, &[u16::MAX; 64], &mut out, 8);
    }
}
