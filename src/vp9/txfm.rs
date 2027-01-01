//! Forward and inverse DCT and ADST, 4x4 to 32x32, and the Walsh-Hadamard
//! transform of lossless blocks. The one-dimensional
//! transforms are libvpx's, Copyright (c) the WebM Project authors,
//! BSD-3-Clause (see NOTICE); the inverse ones give the
//! bitstream specification's results for coefficients in its range.

// Written as libvpx writes them, step by step.
#![allow(clippy::identity_op, clippy::neg_multiply, clippy::erasing_op, clippy::precedence)]

const COSPI_1_64: i64 = 16364;
const COSPI_2_64: i64 = 16305;
const COSPI_3_64: i64 = 16207;
const COSPI_4_64: i64 = 16069;
const COSPI_5_64: i64 = 15893;
const COSPI_6_64: i64 = 15679;
const COSPI_7_64: i64 = 15426;
const COSPI_8_64: i64 = 15137;
const COSPI_9_64: i64 = 14811;
const COSPI_10_64: i64 = 14449;
const COSPI_11_64: i64 = 14053;
const COSPI_12_64: i64 = 13623;
const COSPI_13_64: i64 = 13160;
const COSPI_14_64: i64 = 12665;
const COSPI_15_64: i64 = 12140;
const COSPI_16_64: i64 = 11585;
const COSPI_17_64: i64 = 11003;
const COSPI_18_64: i64 = 10394;
const COSPI_19_64: i64 = 9760;
const COSPI_20_64: i64 = 9102;
const COSPI_21_64: i64 = 8423;
const COSPI_22_64: i64 = 7723;
const COSPI_23_64: i64 = 7005;
const COSPI_24_64: i64 = 6270;
const COSPI_25_64: i64 = 5520;
const COSPI_26_64: i64 = 4756;
const COSPI_27_64: i64 = 3981;
const COSPI_28_64: i64 = 3196;
const COSPI_29_64: i64 = 2404;
const COSPI_30_64: i64 = 1606;
const COSPI_31_64: i64 = 804;
const SINPI_1_9: i64 = 5283;
const SINPI_2_9: i64 = 9929;
const SINPI_3_9: i64 = 13377;
const SINPI_4_9: i64 = 15212;

/// Transform types: DCT or ADST on the columns (bit 0) and rows (bit 1).
pub(crate) const DCT_DCT: u8 = 0;

type Tx1d = fn(&[i64], &mut [i64]);

#[inline(always)]
fn rs14(x: i64) -> i64 {
    (x + (1 << 13)) >> 14
}

/// Forward transform of an `n`x`n` residual, `n` = 4 << `tx`, rows first in
/// both. Coefficients come out eight times the orthonormal transform's
/// (four times for 32x32), as the quantizer expects.
pub(crate) fn forward(tx: usize, ty: u8, residual: &[i32], out: &mut [i32]) {
    let n = 4 << tx;
    let (col, row): (Tx1d, Tx1d) = match tx {
        0 => (if ty & 1 != 0 { fadst4 } else { fdct4 }, if ty & 2 != 0 { fadst4 } else { fdct4 }),
        1 => (if ty & 1 != 0 { fadst8 } else { fdct8 }, if ty & 2 != 0 { fadst8 } else { fdct8 }),
        2 => (if ty & 1 != 0 { fadst16 } else { fdct16 }, if ty & 2 != 0 { fadst16 } else { fdct16 }),
        _ => (fdct32, fdct32),
    };
    let mut mid = [0i64; 1024];
    let (mut a, mut b) = ([0i64; 32], [0i64; 32]);
    for i in 0..n {
        for j in 0..n {
            a[j] = residual[j * n + i] as i64 * if tx == 0 { 16 } else { 4 };
        }
        if tx == 0 && i == 0 && a[0] != 0 {
            a[0] += 1;
        }
        col(&a[..n], &mut b[..n]);
        for j in 0..n {
            mid[j * n + i] = match tx {
                2 => (b[j] + 1 + (b[j] < 0) as i64) >> 2,
                3 => (b[j] + 1 + (b[j] > 0) as i64) >> 2,
                _ => b[j],
            };
        }
    }
    for i in 0..n {
        row(&mid[i * n..i * n + n], &mut b[..n]);
        for j in 0..n {
            out[i * n + j] = match tx {
                0 => (b[j] + 1) >> 2,
                1 => (b[j] + (b[j] < 0) as i64) >> 1,
                2 => b[j],
                _ => (b[j] + 1 + (b[j] < 0) as i64) >> 2,
            } as i32;
        }
    }
}

/// One step of the Walsh-Hadamard transform; its own inverse up to the
/// order of the outputs.
fn wht4(a: i32, b: i32, c: i32, d: i32) -> [i32; 4] {
    let (a, d) = (a + b, d - c);
    let e = (a - d) >> 1;
    let (b, c) = (e - b, e - c);
    [a - c, c, d + b, b]
}

/// Forward Walsh-Hadamard transform of a 4x4 residual, as lossless blocks
/// code it: four times the transform, which the quantizer of 4 divides out.
pub(crate) fn forward_wht(residual: &[i32], out: &mut [i32]) {
    let mut mid = [0i32; 16];
    for i in 0..4 {
        let t = wht4(residual[i], residual[4 + i], residual[8 + i], residual[12 + i]);
        for (k, v) in t.into_iter().enumerate() {
            mid[k * 4 + i] = v;
        }
    }
    for i in 0..4 {
        let t = wht4(mid[i * 4], mid[i * 4 + 1], mid[i * 4 + 2], mid[i * 4 + 3]);
        for (k, v) in t.into_iter().enumerate() {
            out[i * 4 + k] = v * 4;
        }
    }
}

/// Adds the inverse Walsh-Hadamard transform of dequantized coefficients
/// (rows first) to the 4x4 block at `dst`.
pub(crate) fn inverse_wht_add(coef: &[i32], dst: &mut [u8], stride: usize) {
    let inv = |t: [i32; 4], shift: u32| {
        let (mut a, mut c, mut d, mut b) = (t[0] >> shift, t[1] >> shift, t[2] >> shift, t[3] >> shift);
        a += c;
        d -= b;
        let e = (a - d) >> 1;
        b = e - b;
        c = e - c;
        a -= b;
        d += c;
        [a, b, c, d]
    };
    let mut mid = [[0i32; 4]; 4];
    for (i, row) in mid.iter_mut().enumerate() {
        *row = inv([coef[i * 4], coef[i * 4 + 1], coef[i * 4 + 2], coef[i * 4 + 3]], 2);
    }
    for j in 0..4 {
        let col = inv([mid[0][j], mid[1][j], mid[2][j], mid[3][j]], 0);
        for (i, v) in col.into_iter().enumerate() {
            let p = &mut dst[i * stride + j];
            *p = (*p as i32 + v).clamp(0, 255) as u8;
        }
    }
}

/// Adds the inverse transform of dequantized coefficients (rows first) to
/// the `n`x`n` block at `dst`. `eob` is how far in scan order they reach.
pub(crate) fn inverse_add(tx: usize, ty: u8, coef: &[i32], eob: usize, dst: &mut [u8], stride: usize) {
    let n = 4 << tx;
    let shift = [4, 5, 6, 6][tx];
    if eob == 1 && ty == DCT_DCT {
        // Only the DC term: the same value everywhere.
        let v = rs14(rs14(coef[0] as i64 * COSPI_16_64) * COSPI_16_64);
        let v = ((v + (1 << (shift - 1))) >> shift) as i32;
        for row in dst.chunks_mut(stride).take(n) {
            for p in &mut row[..n] {
                *p = (*p as i32 + v).clamp(0, 255) as u8;
            }
        }
        return;
    }
    let (col, row): (Tx1d, Tx1d) = match tx {
        0 => (if ty & 1 != 0 { iadst4 } else { idct4 }, if ty & 2 != 0 { iadst4 } else { idct4 }),
        1 => (if ty & 1 != 0 { iadst8 } else { idct8 }, if ty & 2 != 0 { iadst8 } else { idct8 }),
        2 => (if ty & 1 != 0 { iadst16 } else { idct16 }, if ty & 2 != 0 { iadst16 } else { idct16 }),
        _ => (idct32, idct32),
    };
    let mut mid = [0i64; 1024];
    let (mut a, mut b) = ([0i64; 32], [0i64; 32]);
    for i in 0..n {
        let src = &coef[i * n..i * n + n];
        if src.iter().all(|&c| c == 0) {
            continue;
        }
        for j in 0..n {
            a[j] = src[j] as i64;
        }
        row(&a[..n], &mut mid[i * n..i * n + n]);
    }
    for i in 0..n {
        for j in 0..n {
            a[j] = mid[j * n + i];
        }
        col(&a[..n], &mut b[..n]);
        for j in 0..n {
            let p = &mut dst[j * stride + i];
            *p = (*p as i64 + ((b[j] + (1 << (shift - 1))) >> shift)).clamp(0, 255) as u8;
        }
    }
}

/// The residual of dequantized coefficients (rows first) into `out`, `n`
/// by `n`. `dc_only` when no other coefficient is set.
pub(crate) fn inverse<const N: usize>(ty: u8, coef: &[i32], dc_only: bool, out: &mut [[i32; N]; N]) {
    let tx = N.trailing_zeros() as usize - 2;
    let shift = [4, 5, 6, 6][tx];
    let round = |v: i64| ((v + (1 << (shift - 1))) >> shift) as i32;
    if dc_only && ty == DCT_DCT {
        *out = [[round(rs14(rs14(coef[0] as i64 * COSPI_16_64) * COSPI_16_64)); N]; N];
        return;
    }
    let (col, row): (Tx1d, Tx1d) = match tx {
        0 => (if ty & 1 != 0 { iadst4 } else { idct4 }, if ty & 2 != 0 { iadst4 } else { idct4 }),
        1 => (if ty & 1 != 0 { iadst8 } else { idct8 }, if ty & 2 != 0 { iadst8 } else { idct8 }),
        2 => (if ty & 1 != 0 { iadst16 } else { idct16 }, if ty & 2 != 0 { iadst16 } else { idct16 }),
        _ => (idct32, idct32),
    };
    let mut mid = [[0i64; N]; N];
    for (src, mid) in coef.as_chunks::<N>().0.iter().zip(&mut mid) {
        if src.iter().all(|&c| c == 0) {
            continue;
        }
        let a: [i64; N] = std::array::from_fn(|j| src[j] as i64);
        row(&a, mid);
    }
    let mut b = [0i64; N];
    for i in 0..N {
        let a: [i64; N] = std::array::from_fn(|j| mid[j][i]);
        col(&a, &mut b);
        for j in 0..N {
            out[j][i] = round(b[j]);
        }
    }
}

fn fdct4(input: &[i64], output: &mut [i64]) {
    let mut step = [0i64; 4];
    step[0] = input[0] + input[3];
    step[1] = input[1] + input[2];
    step[2] = input[1] - input[2];
    step[3] = input[0] - input[3];
    let mut temp1 = (step[0] + step[1]) * COSPI_16_64;
    let mut temp2 = (step[0] - step[1]) * COSPI_16_64;
    output[0] = rs14(temp1);
    output[2] = rs14(temp2);
    temp1 = step[2] * COSPI_24_64 + step[3] * COSPI_8_64;
    temp2 = -step[2] * COSPI_8_64 + step[3] * COSPI_24_64;
    output[1] = rs14(temp1);
    output[3] = rs14(temp2);
}

fn fdct8(input: &[i64], output: &mut [i64]) {
    let s0 = input[0] + input[7];
    let s1 = input[1] + input[6];
    let s2 = input[2] + input[5];
    let s3 = input[3] + input[4];
    let s4 = input[3] - input[4];
    let s5 = input[2] - input[5];
    let s6 = input[1] - input[6];
    let s7 = input[0] - input[7];
    let mut x0 = s0 + s3;
    let mut x1 = s1 + s2;
    let mut x2 = s1 - s2;
    let mut x3 = s0 - s3;
    let mut t0 = (x0 + x1) * COSPI_16_64;
    let mut t1 = (x0 - x1) * COSPI_16_64;
    let mut t2 = x2 * COSPI_24_64 + x3 * COSPI_8_64;
    let mut t3 = -x2 * COSPI_8_64 + x3 * COSPI_24_64;
    output[0] = rs14(t0);
    output[2] = rs14(t2);
    output[4] = rs14(t1);
    output[6] = rs14(t3);
    t0 = (s6 - s5) * COSPI_16_64;
    t1 = (s6 + s5) * COSPI_16_64;
    t2 = rs14(t0);
    t3 = rs14(t1);
    x0 = s4 + t2;
    x1 = s4 - t2;
    x2 = s7 - t3;
    x3 = s7 + t3;
    t0 = x0 * COSPI_28_64 + x3 * COSPI_4_64;
    t1 = x1 * COSPI_12_64 + x2 * COSPI_20_64;
    t2 = x2 * COSPI_12_64 + x1 * -COSPI_20_64;
    t3 = x3 * COSPI_28_64 + x0 * -COSPI_4_64;
    output[1] = rs14(t0);
    output[3] = rs14(t2);
    output[5] = rs14(t1);
    output[7] = rs14(t3);
}

fn fdct16(inp: &[i64], out: &mut [i64]) {
    let mut step1 = [0i64; 8];
    let mut step2 = [0i64; 8];
    let mut step3 = [0i64; 8];
    let mut input = [0i64; 8];
    input[0] = inp[0] + inp[15];
    input[1] = inp[1] + inp[14];
    input[2] = inp[2] + inp[13];
    input[3] = inp[3] + inp[12];
    input[4] = inp[4] + inp[11];
    input[5] = inp[5] + inp[10];
    input[6] = inp[6] + inp[9];
    input[7] = inp[7] + inp[8];
    step1[0] = inp[7] - inp[8];
    step1[1] = inp[6] - inp[9];
    step1[2] = inp[5] - inp[10];
    step1[3] = inp[4] - inp[11];
    step1[4] = inp[3] - inp[12];
    step1[5] = inp[2] - inp[13];
    step1[6] = inp[1] - inp[14];
    step1[7] = inp[0] - inp[15];
    {
        let s0 = input[0] + input[7];
        let s1 = input[1] + input[6];
        let s2 = input[2] + input[5];
        let s3 = input[3] + input[4];
        let s4 = input[3] - input[4];
        let s5 = input[2] - input[5];
        let s6 = input[1] - input[6];
        let s7 = input[0] - input[7];
        let mut x0 = s0 + s3;
        let mut x1 = s1 + s2;
        let mut x2 = s1 - s2;
        let mut x3 = s0 - s3;
        let mut t0 = (x0 + x1) * COSPI_16_64;
        let mut t1 = (x0 - x1) * COSPI_16_64;
        let mut t2 = x3 * COSPI_8_64 + x2 * COSPI_24_64;
        let mut t3 = x3 * COSPI_24_64 - x2 * COSPI_8_64;
        out[0] = rs14(t0);
        out[4] = rs14(t2);
        out[8] = rs14(t1);
        out[12] = rs14(t3);
        t0 = (s6 - s5) * COSPI_16_64;
        t1 = (s6 + s5) * COSPI_16_64;
        t2 = rs14(t0);
        t3 = rs14(t1);
        x0 = s4 + t2;
        x1 = s4 - t2;
        x2 = s7 - t3;
        x3 = s7 + t3;
        t0 = x0 * COSPI_28_64 + x3 * COSPI_4_64;
        t1 = x1 * COSPI_12_64 + x2 * COSPI_20_64;
        t2 = x2 * COSPI_12_64 + x1 * -COSPI_20_64;
        t3 = x3 * COSPI_28_64 + x0 * -COSPI_4_64;
        out[2] = rs14(t0);
        out[6] = rs14(t2);
        out[10] = rs14(t1);
        out[14] = rs14(t3);
    }
    let mut temp1 = (step1[5] - step1[2]) * COSPI_16_64;
    let mut temp2 = (step1[4] - step1[3]) * COSPI_16_64;
    step2[2] = rs14(temp1);
    step2[3] = rs14(temp2);
    temp1 = (step1[4] + step1[3]) * COSPI_16_64;
    temp2 = (step1[5] + step1[2]) * COSPI_16_64;
    step2[4] = rs14(temp1);
    step2[5] = rs14(temp2);
    step3[0] = step1[0] + step2[3];
    step3[1] = step1[1] + step2[2];
    step3[2] = step1[1] - step2[2];
    step3[3] = step1[0] - step2[3];
    step3[4] = step1[7] - step2[4];
    step3[5] = step1[6] - step2[5];
    step3[6] = step1[6] + step2[5];
    step3[7] = step1[7] + step2[4];
    temp1 = step3[1] * -COSPI_8_64 + step3[6] * COSPI_24_64;
    temp2 = step3[2] * COSPI_24_64 + step3[5] * COSPI_8_64;
    step2[1] = rs14(temp1);
    step2[2] = rs14(temp2);
    temp1 = step3[2] * COSPI_8_64 - step3[5] * COSPI_24_64;
    temp2 = step3[1] * COSPI_24_64 + step3[6] * COSPI_8_64;
    step2[5] = rs14(temp1);
    step2[6] = rs14(temp2);
    step1[0] = step3[0] + step2[1];
    step1[1] = step3[0] - step2[1];
    step1[2] = step3[3] + step2[2];
    step1[3] = step3[3] - step2[2];
    step1[4] = step3[4] - step2[5];
    step1[5] = step3[4] + step2[5];
    step1[6] = step3[7] - step2[6];
    step1[7] = step3[7] + step2[6];
    temp1 = step1[0] * COSPI_30_64 + step1[7] * COSPI_2_64;
    temp2 = step1[1] * COSPI_14_64 + step1[6] * COSPI_18_64;
    out[1] = rs14(temp1);
    out[9] = rs14(temp2);
    temp1 = step1[2] * COSPI_22_64 + step1[5] * COSPI_10_64;
    temp2 = step1[3] * COSPI_6_64 + step1[4] * COSPI_26_64;
    out[5] = rs14(temp1);
    out[13] = rs14(temp2);
    temp1 = step1[3] * -COSPI_26_64 + step1[4] * COSPI_6_64;
    temp2 = step1[2] * -COSPI_10_64 + step1[5] * COSPI_22_64;
    out[3] = rs14(temp1);
    out[11] = rs14(temp2);
    temp1 = step1[1] * -COSPI_18_64 + step1[6] * COSPI_14_64;
    temp2 = step1[0] * -COSPI_2_64 + step1[7] * COSPI_30_64;
    out[7] = rs14(temp1);
    out[15] = rs14(temp2);
}

fn fadst4(input: &[i64], output: &mut [i64]) {
    let mut x0 = input[0];
    let mut x1 = input[1];
    let mut x2 = input[2];
    let mut x3 = input[3];
    if (x0 | x1 | x2 | x3) == 0 {
        output[..4].fill(0);
        return;
    }
    let mut s0 = SINPI_1_9 * x0;
    let mut s1 = SINPI_4_9 * x0;
    let mut s2 = SINPI_2_9 * x1;
    let mut s3 = SINPI_1_9 * x1;
    let s4 = SINPI_3_9 * x2;
    let s5 = SINPI_4_9 * x3;
    let s6 = SINPI_2_9 * x3;
    let s7 = x0 + x1 - x3;
    x0 = s0 + s2 + s5;
    x1 = SINPI_3_9 * s7;
    x2 = s1 - s3 + s6;
    x3 = s4;
    s0 = x0 + x3;
    s1 = x1;
    s2 = x2 - x3;
    s3 = x2 - x0 + x3;
    output[0] = rs14(s0);
    output[1] = rs14(s1);
    output[2] = rs14(s2);
    output[3] = rs14(s3);
}

fn fadst8(input: &[i64], output: &mut [i64]) {
    let mut x0: i64 = input[7];
    let mut x1: i64 = input[0];
    let mut x2: i64 = input[5];
    let mut x3: i64 = input[2];
    let mut x4: i64 = input[3];
    let mut x5: i64 = input[4];
    let mut x6: i64 = input[1];
    let mut x7: i64 = input[6];
    let mut s0 = COSPI_2_64 * x0 + COSPI_30_64 * x1;
    let mut s1 = COSPI_30_64 * x0 - COSPI_2_64 * x1;
    let mut s2 = COSPI_10_64 * x2 + COSPI_22_64 * x3;
    let mut s3 = COSPI_22_64 * x2 - COSPI_10_64 * x3;
    let mut s4 = COSPI_18_64 * x4 + COSPI_14_64 * x5;
    let mut s5 = COSPI_14_64 * x4 - COSPI_18_64 * x5;
    let mut s6 = COSPI_26_64 * x6 + COSPI_6_64 * x7;
    let mut s7 = COSPI_6_64 * x6 - COSPI_26_64 * x7;
    x0 = rs14(s0 + s4);
    x1 = rs14(s1 + s5);
    x2 = rs14(s2 + s6);
    x3 = rs14(s3 + s7);
    x4 = rs14(s0 - s4);
    x5 = rs14(s1 - s5);
    x6 = rs14(s2 - s6);
    x7 = rs14(s3 - s7);
    s0 = x0;
    s1 = x1;
    s2 = x2;
    s3 = x3;
    s4 = COSPI_8_64 * x4 + COSPI_24_64 * x5;
    s5 = COSPI_24_64 * x4 - COSPI_8_64 * x5;
    s6 = -COSPI_24_64 * x6 + COSPI_8_64 * x7;
    s7 = COSPI_8_64 * x6 + COSPI_24_64 * x7;
    x0 = s0 + s2;
    x1 = s1 + s3;
    x2 = s0 - s2;
    x3 = s1 - s3;
    x4 = rs14(s4 + s6);
    x5 = rs14(s5 + s7);
    x6 = rs14(s4 - s6);
    x7 = rs14(s5 - s7);
    s2 = COSPI_16_64 * (x2 + x3);
    s3 = COSPI_16_64 * (x2 - x3);
    s6 = COSPI_16_64 * (x6 + x7);
    s7 = COSPI_16_64 * (x6 - x7);
    x2 = rs14(s2);
    x3 = rs14(s3);
    x6 = rs14(s6);
    x7 = rs14(s7);
    output[0] = x0;
    output[1] = -x4;
    output[2] = x6;
    output[3] = -x2;
    output[4] = x3;
    output[5] = -x7;
    output[6] = x5;
    output[7] = -x1;
}

fn fadst16(input: &[i64], output: &mut [i64]) {
    let mut x0: i64 = input[15];
    let mut x1: i64 = input[0];
    let mut x2: i64 = input[13];
    let mut x3: i64 = input[2];
    let mut x4: i64 = input[11];
    let mut x5: i64 = input[4];
    let mut x6: i64 = input[9];
    let mut x7: i64 = input[6];
    let mut x8: i64 = input[7];
    let mut x9: i64 = input[8];
    let mut x10: i64 = input[5];
    let mut x11: i64 = input[10];
    let mut x12: i64 = input[3];
    let mut x13: i64 = input[12];
    let mut x14: i64 = input[1];
    let mut x15: i64 = input[14];
    let mut s0 = x0 * COSPI_1_64 + x1 * COSPI_31_64;
    let mut s1 = x0 * COSPI_31_64 - x1 * COSPI_1_64;
    let mut s2 = x2 * COSPI_5_64 + x3 * COSPI_27_64;
    let mut s3 = x2 * COSPI_27_64 - x3 * COSPI_5_64;
    let mut s4 = x4 * COSPI_9_64 + x5 * COSPI_23_64;
    let mut s5 = x4 * COSPI_23_64 - x5 * COSPI_9_64;
    let mut s6 = x6 * COSPI_13_64 + x7 * COSPI_19_64;
    let mut s7 = x6 * COSPI_19_64 - x7 * COSPI_13_64;
    let mut s8 = x8 * COSPI_17_64 + x9 * COSPI_15_64;
    let mut s9 = x8 * COSPI_15_64 - x9 * COSPI_17_64;
    let mut s10 = x10 * COSPI_21_64 + x11 * COSPI_11_64;
    let mut s11 = x10 * COSPI_11_64 - x11 * COSPI_21_64;
    let mut s12 = x12 * COSPI_25_64 + x13 * COSPI_7_64;
    let mut s13 = x12 * COSPI_7_64 - x13 * COSPI_25_64;
    let mut s14 = x14 * COSPI_29_64 + x15 * COSPI_3_64;
    let mut s15 = x14 * COSPI_3_64 - x15 * COSPI_29_64;
    x0 = rs14(s0 + s8);
    x1 = rs14(s1 + s9);
    x2 = rs14(s2 + s10);
    x3 = rs14(s3 + s11);
    x4 = rs14(s4 + s12);
    x5 = rs14(s5 + s13);
    x6 = rs14(s6 + s14);
    x7 = rs14(s7 + s15);
    x8 = rs14(s0 - s8);
    x9 = rs14(s1 - s9);
    x10 = rs14(s2 - s10);
    x11 = rs14(s3 - s11);
    x12 = rs14(s4 - s12);
    x13 = rs14(s5 - s13);
    x14 = rs14(s6 - s14);
    x15 = rs14(s7 - s15);
    s0 = x0;
    s1 = x1;
    s2 = x2;
    s3 = x3;
    s4 = x4;
    s5 = x5;
    s6 = x6;
    s7 = x7;
    s8 = x8 * COSPI_4_64 + x9 * COSPI_28_64;
    s9 = x8 * COSPI_28_64 - x9 * COSPI_4_64;
    s10 = x10 * COSPI_20_64 + x11 * COSPI_12_64;
    s11 = x10 * COSPI_12_64 - x11 * COSPI_20_64;
    s12 = -x12 * COSPI_28_64 + x13 * COSPI_4_64;
    s13 = x12 * COSPI_4_64 + x13 * COSPI_28_64;
    s14 = -x14 * COSPI_12_64 + x15 * COSPI_20_64;
    s15 = x14 * COSPI_20_64 + x15 * COSPI_12_64;
    x0 = s0 + s4;
    x1 = s1 + s5;
    x2 = s2 + s6;
    x3 = s3 + s7;
    x4 = s0 - s4;
    x5 = s1 - s5;
    x6 = s2 - s6;
    x7 = s3 - s7;
    x8 = rs14(s8 + s12);
    x9 = rs14(s9 + s13);
    x10 = rs14(s10 + s14);
    x11 = rs14(s11 + s15);
    x12 = rs14(s8 - s12);
    x13 = rs14(s9 - s13);
    x14 = rs14(s10 - s14);
    x15 = rs14(s11 - s15);
    s0 = x0;
    s1 = x1;
    s2 = x2;
    s3 = x3;
    s4 = x4 * COSPI_8_64 + x5 * COSPI_24_64;
    s5 = x4 * COSPI_24_64 - x5 * COSPI_8_64;
    s6 = -x6 * COSPI_24_64 + x7 * COSPI_8_64;
    s7 = x6 * COSPI_8_64 + x7 * COSPI_24_64;
    s8 = x8;
    s9 = x9;
    s10 = x10;
    s11 = x11;
    s12 = x12 * COSPI_8_64 + x13 * COSPI_24_64;
    s13 = x12 * COSPI_24_64 - x13 * COSPI_8_64;
    s14 = -x14 * COSPI_24_64 + x15 * COSPI_8_64;
    s15 = x14 * COSPI_8_64 + x15 * COSPI_24_64;
    x0 = s0 + s2;
    x1 = s1 + s3;
    x2 = s0 - s2;
    x3 = s1 - s3;
    x4 = rs14(s4 + s6);
    x5 = rs14(s5 + s7);
    x6 = rs14(s4 - s6);
    x7 = rs14(s5 - s7);
    x8 = s8 + s10;
    x9 = s9 + s11;
    x10 = s8 - s10;
    x11 = s9 - s11;
    x12 = rs14(s12 + s14);
    x13 = rs14(s13 + s15);
    x14 = rs14(s12 - s14);
    x15 = rs14(s13 - s15);
    s2 = (-COSPI_16_64) * (x2 + x3);
    s3 = COSPI_16_64 * (x2 - x3);
    s6 = COSPI_16_64 * (x6 + x7);
    s7 = COSPI_16_64 * (-x6 + x7);
    s10 = COSPI_16_64 * (x10 + x11);
    s11 = COSPI_16_64 * (-x10 + x11);
    s14 = (-COSPI_16_64) * (x14 + x15);
    s15 = COSPI_16_64 * (x14 - x15);
    x2 = rs14(s2);
    x3 = rs14(s3);
    x6 = rs14(s6);
    x7 = rs14(s7);
    x10 = rs14(s10);
    x11 = rs14(s11);
    x14 = rs14(s14);
    x15 = rs14(s15);
    output[0] = x0;
    output[1] = -x8;
    output[2] = x12;
    output[3] = -x4;
    output[4] = x6;
    output[5] = x14;
    output[6] = x10;
    output[7] = x2;
    output[8] = x3;
    output[9] = x11;
    output[10] = x15;
    output[11] = x7;
    output[12] = x5;
    output[13] = -x13;
    output[14] = x9;
    output[15] = -x1;
}

fn fdct32(input: &[i64], output: &mut [i64]) {
    let mut step = [0i64; 32];
    step[0] = input[0] + input[31];
    step[1] = input[1] + input[30];
    step[2] = input[2] + input[29];
    step[3] = input[3] + input[28];
    step[4] = input[4] + input[27];
    step[5] = input[5] + input[26];
    step[6] = input[6] + input[25];
    step[7] = input[7] + input[24];
    step[8] = input[8] + input[23];
    step[9] = input[9] + input[22];
    step[10] = input[10] + input[21];
    step[11] = input[11] + input[20];
    step[12] = input[12] + input[19];
    step[13] = input[13] + input[18];
    step[14] = input[14] + input[17];
    step[15] = input[15] + input[16];
    step[16] = -input[16] + input[15];
    step[17] = -input[17] + input[14];
    step[18] = -input[18] + input[13];
    step[19] = -input[19] + input[12];
    step[20] = -input[20] + input[11];
    step[21] = -input[21] + input[10];
    step[22] = -input[22] + input[9];
    step[23] = -input[23] + input[8];
    step[24] = -input[24] + input[7];
    step[25] = -input[25] + input[6];
    step[26] = -input[26] + input[5];
    step[27] = -input[27] + input[4];
    step[28] = -input[28] + input[3];
    step[29] = -input[29] + input[2];
    step[30] = -input[30] + input[1];
    step[31] = -input[31] + input[0];
    output[0] = step[0] + step[15];
    output[1] = step[1] + step[14];
    output[2] = step[2] + step[13];
    output[3] = step[3] + step[12];
    output[4] = step[4] + step[11];
    output[5] = step[5] + step[10];
    output[6] = step[6] + step[9];
    output[7] = step[7] + step[8];
    output[8] = -step[8] + step[7];
    output[9] = -step[9] + step[6];
    output[10] = -step[10] + step[5];
    output[11] = -step[11] + step[4];
    output[12] = -step[12] + step[3];
    output[13] = -step[13] + step[2];
    output[14] = -step[14] + step[1];
    output[15] = -step[15] + step[0];
    output[16] = step[16];
    output[17] = step[17];
    output[18] = step[18];
    output[19] = step[19];
    output[20] = rs14((-step[20] + step[27]) * COSPI_16_64);
    output[21] = rs14((-step[21] + step[26]) * COSPI_16_64);
    output[22] = rs14((-step[22] + step[25]) * COSPI_16_64);
    output[23] = rs14((-step[23] + step[24]) * COSPI_16_64);
    output[24] = rs14((step[24] + step[23]) * COSPI_16_64);
    output[25] = rs14((step[25] + step[22]) * COSPI_16_64);
    output[26] = rs14((step[26] + step[21]) * COSPI_16_64);
    output[27] = rs14((step[27] + step[20]) * COSPI_16_64);
    output[28] = step[28];
    output[29] = step[29];
    output[30] = step[30];
    output[31] = step[31];
    step[0] = output[0] + output[7];
    step[1] = output[1] + output[6];
    step[2] = output[2] + output[5];
    step[3] = output[3] + output[4];
    step[4] = -output[4] + output[3];
    step[5] = -output[5] + output[2];
    step[6] = -output[6] + output[1];
    step[7] = -output[7] + output[0];
    step[8] = output[8];
    step[9] = output[9];
    step[10] = rs14((-output[10] + output[13]) * COSPI_16_64);
    step[11] = rs14((-output[11] + output[12]) * COSPI_16_64);
    step[12] = rs14((output[12] + output[11]) * COSPI_16_64);
    step[13] = rs14((output[13] + output[10]) * COSPI_16_64);
    step[14] = output[14];
    step[15] = output[15];
    step[16] = output[16] + output[23];
    step[17] = output[17] + output[22];
    step[18] = output[18] + output[21];
    step[19] = output[19] + output[20];
    step[20] = -output[20] + output[19];
    step[21] = -output[21] + output[18];
    step[22] = -output[22] + output[17];
    step[23] = -output[23] + output[16];
    step[24] = -output[24] + output[31];
    step[25] = -output[25] + output[30];
    step[26] = -output[26] + output[29];
    step[27] = -output[27] + output[28];
    step[28] = output[28] + output[27];
    step[29] = output[29] + output[26];
    step[30] = output[30] + output[25];
    step[31] = output[31] + output[24];
    output[0] = step[0] + step[3];
    output[1] = step[1] + step[2];
    output[2] = -step[2] + step[1];
    output[3] = -step[3] + step[0];
    output[4] = step[4];
    output[5] = rs14((-step[5] + step[6]) * COSPI_16_64);
    output[6] = rs14((step[6] + step[5]) * COSPI_16_64);
    output[7] = step[7];
    output[8] = step[8] + step[11];
    output[9] = step[9] + step[10];
    output[10] = -step[10] + step[9];
    output[11] = -step[11] + step[8];
    output[12] = -step[12] + step[15];
    output[13] = -step[13] + step[14];
    output[14] = step[14] + step[13];
    output[15] = step[15] + step[12];
    output[16] = step[16];
    output[17] = step[17];
    output[18] = rs14(step[18] * -COSPI_8_64 + step[29] * COSPI_24_64);
    output[19] = rs14(step[19] * -COSPI_8_64 + step[28] * COSPI_24_64);
    output[20] = rs14(step[20] * -COSPI_24_64 + step[27] * -COSPI_8_64);
    output[21] = rs14(step[21] * -COSPI_24_64 + step[26] * -COSPI_8_64);
    output[22] = step[22];
    output[23] = step[23];
    output[24] = step[24];
    output[25] = step[25];
    output[26] = rs14(step[26] * COSPI_24_64 + step[21] * -COSPI_8_64);
    output[27] = rs14(step[27] * COSPI_24_64 + step[20] * -COSPI_8_64);
    output[28] = rs14(step[28] * COSPI_8_64 + step[19] * COSPI_24_64);
    output[29] = rs14(step[29] * COSPI_8_64 + step[18] * COSPI_24_64);
    output[30] = step[30];
    output[31] = step[31];
    step[0] = rs14((output[0] + output[1]) * COSPI_16_64);
    step[1] = rs14((-output[1] + output[0]) * COSPI_16_64);
    step[2] = rs14(output[2] * COSPI_24_64 + output[3] * COSPI_8_64);
    step[3] = rs14(output[3] * COSPI_24_64 - output[2] * COSPI_8_64);
    step[4] = output[4] + output[5];
    step[5] = -output[5] + output[4];
    step[6] = -output[6] + output[7];
    step[7] = output[7] + output[6];
    step[8] = output[8];
    step[9] = rs14(output[9] * -COSPI_8_64 + output[14] * COSPI_24_64);
    step[10] = rs14(output[10] * -COSPI_24_64 + output[13] * -COSPI_8_64);
    step[11] = output[11];
    step[12] = output[12];
    step[13] = rs14(output[13] * COSPI_24_64 + output[10] * -COSPI_8_64);
    step[14] = rs14(output[14] * COSPI_8_64 + output[9] * COSPI_24_64);
    step[15] = output[15];
    step[16] = output[16] + output[19];
    step[17] = output[17] + output[18];
    step[18] = -output[18] + output[17];
    step[19] = -output[19] + output[16];
    step[20] = -output[20] + output[23];
    step[21] = -output[21] + output[22];
    step[22] = output[22] + output[21];
    step[23] = output[23] + output[20];
    step[24] = output[24] + output[27];
    step[25] = output[25] + output[26];
    step[26] = -output[26] + output[25];
    step[27] = -output[27] + output[24];
    step[28] = -output[28] + output[31];
    step[29] = -output[29] + output[30];
    step[30] = output[30] + output[29];
    step[31] = output[31] + output[28];
    output[0] = step[0];
    output[1] = step[1];
    output[2] = step[2];
    output[3] = step[3];
    output[4] = rs14(step[4] * COSPI_28_64 + step[7] * COSPI_4_64);
    output[5] = rs14(step[5] * COSPI_12_64 + step[6] * COSPI_20_64);
    output[6] = rs14(step[6] * COSPI_12_64 + step[5] * -COSPI_20_64);
    output[7] = rs14(step[7] * COSPI_28_64 + step[4] * -COSPI_4_64);
    output[8] = step[8] + step[9];
    output[9] = -step[9] + step[8];
    output[10] = -step[10] + step[11];
    output[11] = step[11] + step[10];
    output[12] = step[12] + step[13];
    output[13] = -step[13] + step[12];
    output[14] = -step[14] + step[15];
    output[15] = step[15] + step[14];
    output[16] = step[16];
    output[17] = rs14(step[17] * -COSPI_4_64 + step[30] * COSPI_28_64);
    output[18] = rs14(step[18] * -COSPI_28_64 + step[29] * -COSPI_4_64);
    output[19] = step[19];
    output[20] = step[20];
    output[21] = rs14(step[21] * -COSPI_20_64 + step[26] * COSPI_12_64);
    output[22] = rs14(step[22] * -COSPI_12_64 + step[25] * -COSPI_20_64);
    output[23] = step[23];
    output[24] = step[24];
    output[25] = rs14(step[25] * COSPI_12_64 + step[22] * -COSPI_20_64);
    output[26] = rs14(step[26] * COSPI_20_64 + step[21] * COSPI_12_64);
    output[27] = step[27];
    output[28] = step[28];
    output[29] = rs14(step[29] * COSPI_28_64 + step[18] * -COSPI_4_64);
    output[30] = rs14(step[30] * COSPI_4_64 + step[17] * COSPI_28_64);
    output[31] = step[31];
    step[0] = output[0];
    step[1] = output[1];
    step[2] = output[2];
    step[3] = output[3];
    step[4] = output[4];
    step[5] = output[5];
    step[6] = output[6];
    step[7] = output[7];
    step[8] = rs14(output[8] * COSPI_30_64 + output[15] * COSPI_2_64);
    step[9] = rs14(output[9] * COSPI_14_64 + output[14] * COSPI_18_64);
    step[10] = rs14(output[10] * COSPI_22_64 + output[13] * COSPI_10_64);
    step[11] = rs14(output[11] * COSPI_6_64 + output[12] * COSPI_26_64);
    step[12] = rs14(output[12] * COSPI_6_64 + output[11] * -COSPI_26_64);
    step[13] = rs14(output[13] * COSPI_22_64 + output[10] * -COSPI_10_64);
    step[14] = rs14(output[14] * COSPI_14_64 + output[9] * -COSPI_18_64);
    step[15] = rs14(output[15] * COSPI_30_64 + output[8] * -COSPI_2_64);
    step[16] = output[16] + output[17];
    step[17] = -output[17] + output[16];
    step[18] = -output[18] + output[19];
    step[19] = output[19] + output[18];
    step[20] = output[20] + output[21];
    step[21] = -output[21] + output[20];
    step[22] = -output[22] + output[23];
    step[23] = output[23] + output[22];
    step[24] = output[24] + output[25];
    step[25] = -output[25] + output[24];
    step[26] = -output[26] + output[27];
    step[27] = output[27] + output[26];
    step[28] = output[28] + output[29];
    step[29] = -output[29] + output[28];
    step[30] = -output[30] + output[31];
    step[31] = output[31] + output[30];
    output[0] = step[0];
    output[16] = step[1];
    output[8] = step[2];
    output[24] = step[3];
    output[4] = step[4];
    output[20] = step[5];
    output[12] = step[6];
    output[28] = step[7];
    output[2] = step[8];
    output[18] = step[9];
    output[10] = step[10];
    output[26] = step[11];
    output[6] = step[12];
    output[22] = step[13];
    output[14] = step[14];
    output[30] = step[15];
    output[1] = rs14(step[16] * COSPI_31_64 + step[31] * COSPI_1_64);
    output[17] = rs14(step[17] * COSPI_15_64 + step[30] * COSPI_17_64);
    output[9] = rs14(step[18] * COSPI_23_64 + step[29] * COSPI_9_64);
    output[25] = rs14(step[19] * COSPI_7_64 + step[28] * COSPI_25_64);
    output[5] = rs14(step[20] * COSPI_27_64 + step[27] * COSPI_5_64);
    output[21] = rs14(step[21] * COSPI_11_64 + step[26] * COSPI_21_64);
    output[13] = rs14(step[22] * COSPI_19_64 + step[25] * COSPI_13_64);
    output[29] = rs14(step[23] * COSPI_3_64 + step[24] * COSPI_29_64);
    output[3] = rs14(step[24] * COSPI_3_64 + step[23] * -COSPI_29_64);
    output[19] = rs14(step[25] * COSPI_19_64 + step[22] * -COSPI_13_64);
    output[11] = rs14(step[26] * COSPI_11_64 + step[21] * -COSPI_21_64);
    output[27] = rs14(step[27] * COSPI_27_64 + step[20] * -COSPI_5_64);
    output[7] = rs14(step[28] * COSPI_7_64 + step[19] * -COSPI_25_64);
    output[23] = rs14(step[29] * COSPI_23_64 + step[18] * -COSPI_9_64);
    output[15] = rs14(step[30] * COSPI_15_64 + step[17] * -COSPI_17_64);
    output[31] = rs14(step[31] * COSPI_31_64 + step[16] * -COSPI_1_64);
}

fn idct4(input: &[i64], output: &mut [i64]) {
    let mut step = [0i64; 4];
    let mut temp1 = (input[0] + input[2]) * COSPI_16_64;
    let mut temp2 = (input[0] - input[2]) * COSPI_16_64;
    step[0] = rs14(temp1);
    step[1] = rs14(temp2);
    temp1 = input[1] * COSPI_24_64 - input[3] * COSPI_8_64;
    temp2 = input[1] * COSPI_8_64 + input[3] * COSPI_24_64;
    step[2] = rs14(temp1);
    step[3] = rs14(temp2);
    output[0] = step[0] + step[3];
    output[1] = step[1] + step[2];
    output[2] = step[1] - step[2];
    output[3] = step[0] - step[3];
}

fn idct8(input: &[i64], output: &mut [i64]) {
    let mut step1 = [0i64; 8];
    let mut step2 = [0i64; 8];
    step1[0] = input[0];
    step1[2] = input[4];
    step1[1] = input[2];
    step1[3] = input[6];
    let mut temp1 = input[1] * COSPI_28_64 - input[7] * COSPI_4_64;
    let mut temp2 = input[1] * COSPI_4_64 + input[7] * COSPI_28_64;
    step1[4] = rs14(temp1);
    step1[7] = rs14(temp2);
    temp1 = input[5] * COSPI_12_64 - input[3] * COSPI_20_64;
    temp2 = input[5] * COSPI_20_64 + input[3] * COSPI_12_64;
    step1[5] = rs14(temp1);
    step1[6] = rs14(temp2);
    temp1 = (step1[0] + step1[2]) * COSPI_16_64;
    temp2 = (step1[0] - step1[2]) * COSPI_16_64;
    step2[0] = rs14(temp1);
    step2[1] = rs14(temp2);
    temp1 = step1[1] * COSPI_24_64 - step1[3] * COSPI_8_64;
    temp2 = step1[1] * COSPI_8_64 + step1[3] * COSPI_24_64;
    step2[2] = rs14(temp1);
    step2[3] = rs14(temp2);
    step2[4] = step1[4] + step1[5];
    step2[5] = step1[4] - step1[5];
    step2[6] = -step1[6] + step1[7];
    step2[7] = step1[6] + step1[7];
    step1[0] = step2[0] + step2[3];
    step1[1] = step2[1] + step2[2];
    step1[2] = step2[1] - step2[2];
    step1[3] = step2[0] - step2[3];
    step1[4] = step2[4];
    temp1 = (step2[6] - step2[5]) * COSPI_16_64;
    temp2 = (step2[5] + step2[6]) * COSPI_16_64;
    step1[5] = rs14(temp1);
    step1[6] = rs14(temp2);
    step1[7] = step2[7];
    output[0] = step1[0] + step1[7];
    output[1] = step1[1] + step1[6];
    output[2] = step1[2] + step1[5];
    output[3] = step1[3] + step1[4];
    output[4] = step1[3] - step1[4];
    output[5] = step1[2] - step1[5];
    output[6] = step1[1] - step1[6];
    output[7] = step1[0] - step1[7];
}

fn idct16(input: &[i64], output: &mut [i64]) {
    let mut step1 = [0i64; 16];
    let mut step2 = [0i64; 16];
    step1[0] = input[0];
    step1[1] = input[8];
    step1[2] = input[4];
    step1[3] = input[12];
    step1[4] = input[2];
    step1[5] = input[10];
    step1[6] = input[6];
    step1[7] = input[14];
    step1[8] = input[1];
    step1[9] = input[9];
    step1[10] = input[5];
    step1[11] = input[13];
    step1[12] = input[3];
    step1[13] = input[11];
    step1[14] = input[7];
    step1[15] = input[15];
    step2[0] = step1[0];
    step2[1] = step1[1];
    step2[2] = step1[2];
    step2[3] = step1[3];
    step2[4] = step1[4];
    step2[5] = step1[5];
    step2[6] = step1[6];
    step2[7] = step1[7];
    let mut temp1 = step1[8] * COSPI_30_64 - step1[15] * COSPI_2_64;
    let mut temp2 = step1[8] * COSPI_2_64 + step1[15] * COSPI_30_64;
    step2[8] = rs14(temp1);
    step2[15] = rs14(temp2);
    temp1 = step1[9] * COSPI_14_64 - step1[14] * COSPI_18_64;
    temp2 = step1[9] * COSPI_18_64 + step1[14] * COSPI_14_64;
    step2[9] = rs14(temp1);
    step2[14] = rs14(temp2);
    temp1 = step1[10] * COSPI_22_64 - step1[13] * COSPI_10_64;
    temp2 = step1[10] * COSPI_10_64 + step1[13] * COSPI_22_64;
    step2[10] = rs14(temp1);
    step2[13] = rs14(temp2);
    temp1 = step1[11] * COSPI_6_64 - step1[12] * COSPI_26_64;
    temp2 = step1[11] * COSPI_26_64 + step1[12] * COSPI_6_64;
    step2[11] = rs14(temp1);
    step2[12] = rs14(temp2);
    step1[0] = step2[0];
    step1[1] = step2[1];
    step1[2] = step2[2];
    step1[3] = step2[3];
    temp1 = step2[4] * COSPI_28_64 - step2[7] * COSPI_4_64;
    temp2 = step2[4] * COSPI_4_64 + step2[7] * COSPI_28_64;
    step1[4] = rs14(temp1);
    step1[7] = rs14(temp2);
    temp1 = step2[5] * COSPI_12_64 - step2[6] * COSPI_20_64;
    temp2 = step2[5] * COSPI_20_64 + step2[6] * COSPI_12_64;
    step1[5] = rs14(temp1);
    step1[6] = rs14(temp2);
    step1[8] = step2[8] + step2[9];
    step1[9] = step2[8] - step2[9];
    step1[10] = -step2[10] + step2[11];
    step1[11] = step2[10] + step2[11];
    step1[12] = step2[12] + step2[13];
    step1[13] = step2[12] - step2[13];
    step1[14] = -step2[14] + step2[15];
    step1[15] = step2[14] + step2[15];
    temp1 = (step1[0] + step1[1]) * COSPI_16_64;
    temp2 = (step1[0] - step1[1]) * COSPI_16_64;
    step2[0] = rs14(temp1);
    step2[1] = rs14(temp2);
    temp1 = step1[2] * COSPI_24_64 - step1[3] * COSPI_8_64;
    temp2 = step1[2] * COSPI_8_64 + step1[3] * COSPI_24_64;
    step2[2] = rs14(temp1);
    step2[3] = rs14(temp2);
    step2[4] = step1[4] + step1[5];
    step2[5] = step1[4] - step1[5];
    step2[6] = -step1[6] + step1[7];
    step2[7] = step1[6] + step1[7];
    step2[8] = step1[8];
    step2[15] = step1[15];
    temp1 = -step1[9] * COSPI_8_64 + step1[14] * COSPI_24_64;
    temp2 = step1[9] * COSPI_24_64 + step1[14] * COSPI_8_64;
    step2[9] = rs14(temp1);
    step2[14] = rs14(temp2);
    temp1 = -step1[10] * COSPI_24_64 - step1[13] * COSPI_8_64;
    temp2 = -step1[10] * COSPI_8_64 + step1[13] * COSPI_24_64;
    step2[10] = rs14(temp1);
    step2[13] = rs14(temp2);
    step2[11] = step1[11];
    step2[12] = step1[12];
    step1[0] = step2[0] + step2[3];
    step1[1] = step2[1] + step2[2];
    step1[2] = step2[1] - step2[2];
    step1[3] = step2[0] - step2[3];
    step1[4] = step2[4];
    temp1 = (step2[6] - step2[5]) * COSPI_16_64;
    temp2 = (step2[5] + step2[6]) * COSPI_16_64;
    step1[5] = rs14(temp1);
    step1[6] = rs14(temp2);
    step1[7] = step2[7];
    step1[8] = step2[8] + step2[11];
    step1[9] = step2[9] + step2[10];
    step1[10] = step2[9] - step2[10];
    step1[11] = step2[8] - step2[11];
    step1[12] = -step2[12] + step2[15];
    step1[13] = -step2[13] + step2[14];
    step1[14] = step2[13] + step2[14];
    step1[15] = step2[12] + step2[15];
    step2[0] = step1[0] + step1[7];
    step2[1] = step1[1] + step1[6];
    step2[2] = step1[2] + step1[5];
    step2[3] = step1[3] + step1[4];
    step2[4] = step1[3] - step1[4];
    step2[5] = step1[2] - step1[5];
    step2[6] = step1[1] - step1[6];
    step2[7] = step1[0] - step1[7];
    step2[8] = step1[8];
    step2[9] = step1[9];
    temp1 = (-step1[10] + step1[13]) * COSPI_16_64;
    temp2 = (step1[10] + step1[13]) * COSPI_16_64;
    step2[10] = rs14(temp1);
    step2[13] = rs14(temp2);
    temp1 = (-step1[11] + step1[12]) * COSPI_16_64;
    temp2 = (step1[11] + step1[12]) * COSPI_16_64;
    step2[11] = rs14(temp1);
    step2[12] = rs14(temp2);
    step2[14] = step1[14];
    step2[15] = step1[15];
    output[0] = step2[0] + step2[15];
    output[1] = step2[1] + step2[14];
    output[2] = step2[2] + step2[13];
    output[3] = step2[3] + step2[12];
    output[4] = step2[4] + step2[11];
    output[5] = step2[5] + step2[10];
    output[6] = step2[6] + step2[9];
    output[7] = step2[7] + step2[8];
    output[8] = step2[7] - step2[8];
    output[9] = step2[6] - step2[9];
    output[10] = step2[5] - step2[10];
    output[11] = step2[4] - step2[11];
    output[12] = step2[3] - step2[12];
    output[13] = step2[2] - step2[13];
    output[14] = step2[1] - step2[14];
    output[15] = step2[0] - step2[15];
}

fn idct32(input: &[i64], output: &mut [i64]) {
    let mut step1 = [0i64; 32];
    let mut step2 = [0i64; 32];
    step1[0] = input[0];
    step1[1] = input[16];
    step1[2] = input[8];
    step1[3] = input[24];
    step1[4] = input[4];
    step1[5] = input[20];
    step1[6] = input[12];
    step1[7] = input[28];
    step1[8] = input[2];
    step1[9] = input[18];
    step1[10] = input[10];
    step1[11] = input[26];
    step1[12] = input[6];
    step1[13] = input[22];
    step1[14] = input[14];
    step1[15] = input[30];
    let mut temp1 = input[1] * COSPI_31_64 - input[31] * COSPI_1_64;
    let mut temp2 = input[1] * COSPI_1_64 + input[31] * COSPI_31_64;
    step1[16] = rs14(temp1);
    step1[31] = rs14(temp2);
    temp1 = input[17] * COSPI_15_64 - input[15] * COSPI_17_64;
    temp2 = input[17] * COSPI_17_64 + input[15] * COSPI_15_64;
    step1[17] = rs14(temp1);
    step1[30] = rs14(temp2);
    temp1 = input[9] * COSPI_23_64 - input[23] * COSPI_9_64;
    temp2 = input[9] * COSPI_9_64 + input[23] * COSPI_23_64;
    step1[18] = rs14(temp1);
    step1[29] = rs14(temp2);
    temp1 = input[25] * COSPI_7_64 - input[7] * COSPI_25_64;
    temp2 = input[25] * COSPI_25_64 + input[7] * COSPI_7_64;
    step1[19] = rs14(temp1);
    step1[28] = rs14(temp2);
    temp1 = input[5] * COSPI_27_64 - input[27] * COSPI_5_64;
    temp2 = input[5] * COSPI_5_64 + input[27] * COSPI_27_64;
    step1[20] = rs14(temp1);
    step1[27] = rs14(temp2);
    temp1 = input[21] * COSPI_11_64 - input[11] * COSPI_21_64;
    temp2 = input[21] * COSPI_21_64 + input[11] * COSPI_11_64;
    step1[21] = rs14(temp1);
    step1[26] = rs14(temp2);
    temp1 = input[13] * COSPI_19_64 - input[19] * COSPI_13_64;
    temp2 = input[13] * COSPI_13_64 + input[19] * COSPI_19_64;
    step1[22] = rs14(temp1);
    step1[25] = rs14(temp2);
    temp1 = input[29] * COSPI_3_64 - input[3] * COSPI_29_64;
    temp2 = input[29] * COSPI_29_64 + input[3] * COSPI_3_64;
    step1[23] = rs14(temp1);
    step1[24] = rs14(temp2);
    step2[0] = step1[0];
    step2[1] = step1[1];
    step2[2] = step1[2];
    step2[3] = step1[3];
    step2[4] = step1[4];
    step2[5] = step1[5];
    step2[6] = step1[6];
    step2[7] = step1[7];
    temp1 = step1[8] * COSPI_30_64 - step1[15] * COSPI_2_64;
    temp2 = step1[8] * COSPI_2_64 + step1[15] * COSPI_30_64;
    step2[8] = rs14(temp1);
    step2[15] = rs14(temp2);
    temp1 = step1[9] * COSPI_14_64 - step1[14] * COSPI_18_64;
    temp2 = step1[9] * COSPI_18_64 + step1[14] * COSPI_14_64;
    step2[9] = rs14(temp1);
    step2[14] = rs14(temp2);
    temp1 = step1[10] * COSPI_22_64 - step1[13] * COSPI_10_64;
    temp2 = step1[10] * COSPI_10_64 + step1[13] * COSPI_22_64;
    step2[10] = rs14(temp1);
    step2[13] = rs14(temp2);
    temp1 = step1[11] * COSPI_6_64 - step1[12] * COSPI_26_64;
    temp2 = step1[11] * COSPI_26_64 + step1[12] * COSPI_6_64;
    step2[11] = rs14(temp1);
    step2[12] = rs14(temp2);
    step2[16] = step1[16] + step1[17];
    step2[17] = step1[16] - step1[17];
    step2[18] = -step1[18] + step1[19];
    step2[19] = step1[18] + step1[19];
    step2[20] = step1[20] + step1[21];
    step2[21] = step1[20] - step1[21];
    step2[22] = -step1[22] + step1[23];
    step2[23] = step1[22] + step1[23];
    step2[24] = step1[24] + step1[25];
    step2[25] = step1[24] - step1[25];
    step2[26] = -step1[26] + step1[27];
    step2[27] = step1[26] + step1[27];
    step2[28] = step1[28] + step1[29];
    step2[29] = step1[28] - step1[29];
    step2[30] = -step1[30] + step1[31];
    step2[31] = step1[30] + step1[31];
    step1[0] = step2[0];
    step1[1] = step2[1];
    step1[2] = step2[2];
    step1[3] = step2[3];
    temp1 = step2[4] * COSPI_28_64 - step2[7] * COSPI_4_64;
    temp2 = step2[4] * COSPI_4_64 + step2[7] * COSPI_28_64;
    step1[4] = rs14(temp1);
    step1[7] = rs14(temp2);
    temp1 = step2[5] * COSPI_12_64 - step2[6] * COSPI_20_64;
    temp2 = step2[5] * COSPI_20_64 + step2[6] * COSPI_12_64;
    step1[5] = rs14(temp1);
    step1[6] = rs14(temp2);
    step1[8] = step2[8] + step2[9];
    step1[9] = step2[8] - step2[9];
    step1[10] = -step2[10] + step2[11];
    step1[11] = step2[10] + step2[11];
    step1[12] = step2[12] + step2[13];
    step1[13] = step2[12] - step2[13];
    step1[14] = -step2[14] + step2[15];
    step1[15] = step2[14] + step2[15];
    step1[16] = step2[16];
    step1[31] = step2[31];
    temp1 = -step2[17] * COSPI_4_64 + step2[30] * COSPI_28_64;
    temp2 = step2[17] * COSPI_28_64 + step2[30] * COSPI_4_64;
    step1[17] = rs14(temp1);
    step1[30] = rs14(temp2);
    temp1 = -step2[18] * COSPI_28_64 - step2[29] * COSPI_4_64;
    temp2 = -step2[18] * COSPI_4_64 + step2[29] * COSPI_28_64;
    step1[18] = rs14(temp1);
    step1[29] = rs14(temp2);
    step1[19] = step2[19];
    step1[20] = step2[20];
    temp1 = -step2[21] * COSPI_20_64 + step2[26] * COSPI_12_64;
    temp2 = step2[21] * COSPI_12_64 + step2[26] * COSPI_20_64;
    step1[21] = rs14(temp1);
    step1[26] = rs14(temp2);
    temp1 = -step2[22] * COSPI_12_64 - step2[25] * COSPI_20_64;
    temp2 = -step2[22] * COSPI_20_64 + step2[25] * COSPI_12_64;
    step1[22] = rs14(temp1);
    step1[25] = rs14(temp2);
    step1[23] = step2[23];
    step1[24] = step2[24];
    step1[27] = step2[27];
    step1[28] = step2[28];
    temp1 = (step1[0] + step1[1]) * COSPI_16_64;
    temp2 = (step1[0] - step1[1]) * COSPI_16_64;
    step2[0] = rs14(temp1);
    step2[1] = rs14(temp2);
    temp1 = step1[2] * COSPI_24_64 - step1[3] * COSPI_8_64;
    temp2 = step1[2] * COSPI_8_64 + step1[3] * COSPI_24_64;
    step2[2] = rs14(temp1);
    step2[3] = rs14(temp2);
    step2[4] = step1[4] + step1[5];
    step2[5] = step1[4] - step1[5];
    step2[6] = -step1[6] + step1[7];
    step2[7] = step1[6] + step1[7];
    step2[8] = step1[8];
    step2[15] = step1[15];
    temp1 = -step1[9] * COSPI_8_64 + step1[14] * COSPI_24_64;
    temp2 = step1[9] * COSPI_24_64 + step1[14] * COSPI_8_64;
    step2[9] = rs14(temp1);
    step2[14] = rs14(temp2);
    temp1 = -step1[10] * COSPI_24_64 - step1[13] * COSPI_8_64;
    temp2 = -step1[10] * COSPI_8_64 + step1[13] * COSPI_24_64;
    step2[10] = rs14(temp1);
    step2[13] = rs14(temp2);
    step2[11] = step1[11];
    step2[12] = step1[12];
    step2[16] = step1[16] + step1[19];
    step2[17] = step1[17] + step1[18];
    step2[18] = step1[17] - step1[18];
    step2[19] = step1[16] - step1[19];
    step2[20] = -step1[20] + step1[23];
    step2[21] = -step1[21] + step1[22];
    step2[22] = step1[21] + step1[22];
    step2[23] = step1[20] + step1[23];
    step2[24] = step1[24] + step1[27];
    step2[25] = step1[25] + step1[26];
    step2[26] = step1[25] - step1[26];
    step2[27] = step1[24] - step1[27];
    step2[28] = -step1[28] + step1[31];
    step2[29] = -step1[29] + step1[30];
    step2[30] = step1[29] + step1[30];
    step2[31] = step1[28] + step1[31];
    step1[0] = step2[0] + step2[3];
    step1[1] = step2[1] + step2[2];
    step1[2] = step2[1] - step2[2];
    step1[3] = step2[0] - step2[3];
    step1[4] = step2[4];
    temp1 = (step2[6] - step2[5]) * COSPI_16_64;
    temp2 = (step2[5] + step2[6]) * COSPI_16_64;
    step1[5] = rs14(temp1);
    step1[6] = rs14(temp2);
    step1[7] = step2[7];
    step1[8] = step2[8] + step2[11];
    step1[9] = step2[9] + step2[10];
    step1[10] = step2[9] - step2[10];
    step1[11] = step2[8] - step2[11];
    step1[12] = -step2[12] + step2[15];
    step1[13] = -step2[13] + step2[14];
    step1[14] = step2[13] + step2[14];
    step1[15] = step2[12] + step2[15];
    step1[16] = step2[16];
    step1[17] = step2[17];
    temp1 = -step2[18] * COSPI_8_64 + step2[29] * COSPI_24_64;
    temp2 = step2[18] * COSPI_24_64 + step2[29] * COSPI_8_64;
    step1[18] = rs14(temp1);
    step1[29] = rs14(temp2);
    temp1 = -step2[19] * COSPI_8_64 + step2[28] * COSPI_24_64;
    temp2 = step2[19] * COSPI_24_64 + step2[28] * COSPI_8_64;
    step1[19] = rs14(temp1);
    step1[28] = rs14(temp2);
    temp1 = -step2[20] * COSPI_24_64 - step2[27] * COSPI_8_64;
    temp2 = -step2[20] * COSPI_8_64 + step2[27] * COSPI_24_64;
    step1[20] = rs14(temp1);
    step1[27] = rs14(temp2);
    temp1 = -step2[21] * COSPI_24_64 - step2[26] * COSPI_8_64;
    temp2 = -step2[21] * COSPI_8_64 + step2[26] * COSPI_24_64;
    step1[21] = rs14(temp1);
    step1[26] = rs14(temp2);
    step1[22] = step2[22];
    step1[23] = step2[23];
    step1[24] = step2[24];
    step1[25] = step2[25];
    step1[30] = step2[30];
    step1[31] = step2[31];
    step2[0] = step1[0] + step1[7];
    step2[1] = step1[1] + step1[6];
    step2[2] = step1[2] + step1[5];
    step2[3] = step1[3] + step1[4];
    step2[4] = step1[3] - step1[4];
    step2[5] = step1[2] - step1[5];
    step2[6] = step1[1] - step1[6];
    step2[7] = step1[0] - step1[7];
    step2[8] = step1[8];
    step2[9] = step1[9];
    temp1 = (-step1[10] + step1[13]) * COSPI_16_64;
    temp2 = (step1[10] + step1[13]) * COSPI_16_64;
    step2[10] = rs14(temp1);
    step2[13] = rs14(temp2);
    temp1 = (-step1[11] + step1[12]) * COSPI_16_64;
    temp2 = (step1[11] + step1[12]) * COSPI_16_64;
    step2[11] = rs14(temp1);
    step2[12] = rs14(temp2);
    step2[14] = step1[14];
    step2[15] = step1[15];
    step2[16] = step1[16] + step1[23];
    step2[17] = step1[17] + step1[22];
    step2[18] = step1[18] + step1[21];
    step2[19] = step1[19] + step1[20];
    step2[20] = step1[19] - step1[20];
    step2[21] = step1[18] - step1[21];
    step2[22] = step1[17] - step1[22];
    step2[23] = step1[16] - step1[23];
    step2[24] = -step1[24] + step1[31];
    step2[25] = -step1[25] + step1[30];
    step2[26] = -step1[26] + step1[29];
    step2[27] = -step1[27] + step1[28];
    step2[28] = step1[27] + step1[28];
    step2[29] = step1[26] + step1[29];
    step2[30] = step1[25] + step1[30];
    step2[31] = step1[24] + step1[31];
    step1[0] = step2[0] + step2[15];
    step1[1] = step2[1] + step2[14];
    step1[2] = step2[2] + step2[13];
    step1[3] = step2[3] + step2[12];
    step1[4] = step2[4] + step2[11];
    step1[5] = step2[5] + step2[10];
    step1[6] = step2[6] + step2[9];
    step1[7] = step2[7] + step2[8];
    step1[8] = step2[7] - step2[8];
    step1[9] = step2[6] - step2[9];
    step1[10] = step2[5] - step2[10];
    step1[11] = step2[4] - step2[11];
    step1[12] = step2[3] - step2[12];
    step1[13] = step2[2] - step2[13];
    step1[14] = step2[1] - step2[14];
    step1[15] = step2[0] - step2[15];
    step1[16] = step2[16];
    step1[17] = step2[17];
    step1[18] = step2[18];
    step1[19] = step2[19];
    temp1 = (-step2[20] + step2[27]) * COSPI_16_64;
    temp2 = (step2[20] + step2[27]) * COSPI_16_64;
    step1[20] = rs14(temp1);
    step1[27] = rs14(temp2);
    temp1 = (-step2[21] + step2[26]) * COSPI_16_64;
    temp2 = (step2[21] + step2[26]) * COSPI_16_64;
    step1[21] = rs14(temp1);
    step1[26] = rs14(temp2);
    temp1 = (-step2[22] + step2[25]) * COSPI_16_64;
    temp2 = (step2[22] + step2[25]) * COSPI_16_64;
    step1[22] = rs14(temp1);
    step1[25] = rs14(temp2);
    temp1 = (-step2[23] + step2[24]) * COSPI_16_64;
    temp2 = (step2[23] + step2[24]) * COSPI_16_64;
    step1[23] = rs14(temp1);
    step1[24] = rs14(temp2);
    step1[28] = step2[28];
    step1[29] = step2[29];
    step1[30] = step2[30];
    step1[31] = step2[31];
    output[0] = step1[0] + step1[31];
    output[1] = step1[1] + step1[30];
    output[2] = step1[2] + step1[29];
    output[3] = step1[3] + step1[28];
    output[4] = step1[4] + step1[27];
    output[5] = step1[5] + step1[26];
    output[6] = step1[6] + step1[25];
    output[7] = step1[7] + step1[24];
    output[8] = step1[8] + step1[23];
    output[9] = step1[9] + step1[22];
    output[10] = step1[10] + step1[21];
    output[11] = step1[11] + step1[20];
    output[12] = step1[12] + step1[19];
    output[13] = step1[13] + step1[18];
    output[14] = step1[14] + step1[17];
    output[15] = step1[15] + step1[16];
    output[16] = step1[15] - step1[16];
    output[17] = step1[14] - step1[17];
    output[18] = step1[13] - step1[18];
    output[19] = step1[12] - step1[19];
    output[20] = step1[11] - step1[20];
    output[21] = step1[10] - step1[21];
    output[22] = step1[9] - step1[22];
    output[23] = step1[8] - step1[23];
    output[24] = step1[7] - step1[24];
    output[25] = step1[6] - step1[25];
    output[26] = step1[5] - step1[26];
    output[27] = step1[4] - step1[27];
    output[28] = step1[3] - step1[28];
    output[29] = step1[2] - step1[29];
    output[30] = step1[1] - step1[30];
    output[31] = step1[0] - step1[31];
}

fn iadst4(input: &[i64], output: &mut [i64]) {
    let x0: i64 = input[0];
    let x1: i64 = input[1];
    let x2: i64 = input[2];
    let x3: i64 = input[3];
    if (x0 | x1 | x2 | x3) == 0 {
        output.fill(0);
        return;
    }
    let mut s0 = SINPI_1_9 * x0;
    let mut s1 = SINPI_2_9 * x0;
    let mut s2 = SINPI_3_9 * x1;
    let mut s3 = SINPI_4_9 * x2;
    let s4 = SINPI_1_9 * x2;
    let s5 = SINPI_2_9 * x3;
    let s6 = SINPI_4_9 * x3;
    let s7 = x0 - x2 + x3;
    s0 = s0 + s3 + s5;
    s1 = s1 - s4 - s6;
    s3 = s2;
    s2 = SINPI_3_9 * s7;
    output[0] = rs14(s0 + s3);
    output[1] = rs14(s1 + s3);
    output[2] = rs14(s2);
    output[3] = rs14(s0 + s1 - s3);
}

fn iadst8(input: &[i64], output: &mut [i64]) {
    let mut x0: i64 = input[7];
    let mut x1: i64 = input[0];
    let mut x2: i64 = input[5];
    let mut x3: i64 = input[2];
    let mut x4: i64 = input[3];
    let mut x5: i64 = input[4];
    let mut x6: i64 = input[1];
    let mut x7: i64 = input[6];
    if (x0 | x1 | x2 | x3 | x4 | x5 | x6 | x7) == 0 {
        output.fill(0);
        return;
    }
    let mut s0 = COSPI_2_64 * x0 + COSPI_30_64 * x1;
    let mut s1 = COSPI_30_64 * x0 - COSPI_2_64 * x1;
    let mut s2 = COSPI_10_64 * x2 + COSPI_22_64 * x3;
    let mut s3 = COSPI_22_64 * x2 - COSPI_10_64 * x3;
    let mut s4 = COSPI_18_64 * x4 + COSPI_14_64 * x5;
    let mut s5 = COSPI_14_64 * x4 - COSPI_18_64 * x5;
    let mut s6 = COSPI_26_64 * x6 + COSPI_6_64 * x7;
    let mut s7 = COSPI_6_64 * x6 - COSPI_26_64 * x7;
    x0 = rs14(s0 + s4);
    x1 = rs14(s1 + s5);
    x2 = rs14(s2 + s6);
    x3 = rs14(s3 + s7);
    x4 = rs14(s0 - s4);
    x5 = rs14(s1 - s5);
    x6 = rs14(s2 - s6);
    x7 = rs14(s3 - s7);
    s0 = x0;
    s1 = x1;
    s2 = x2;
    s3 = x3;
    s4 = COSPI_8_64 * x4 + COSPI_24_64 * x5;
    s5 = COSPI_24_64 * x4 - COSPI_8_64 * x5;
    s6 = -COSPI_24_64 * x6 + COSPI_8_64 * x7;
    s7 = COSPI_8_64 * x6 + COSPI_24_64 * x7;
    x0 = s0 + s2;
    x1 = s1 + s3;
    x2 = s0 - s2;
    x3 = s1 - s3;
    x4 = rs14(s4 + s6);
    x5 = rs14(s5 + s7);
    x6 = rs14(s4 - s6);
    x7 = rs14(s5 - s7);
    s2 = COSPI_16_64 * (x2 + x3);
    s3 = COSPI_16_64 * (x2 - x3);
    s6 = COSPI_16_64 * (x6 + x7);
    s7 = COSPI_16_64 * (x6 - x7);
    x2 = rs14(s2);
    x3 = rs14(s3);
    x6 = rs14(s6);
    x7 = rs14(s7);
    output[0] = x0;
    output[1] = -x4;
    output[2] = x6;
    output[3] = -x2;
    output[4] = x3;
    output[5] = -x7;
    output[6] = x5;
    output[7] = -x1;
}

fn iadst16(input: &[i64], output: &mut [i64]) {
    let mut x0: i64 = input[15];
    let mut x1: i64 = input[0];
    let mut x2: i64 = input[13];
    let mut x3: i64 = input[2];
    let mut x4: i64 = input[11];
    let mut x5: i64 = input[4];
    let mut x6: i64 = input[9];
    let mut x7: i64 = input[6];
    let mut x8: i64 = input[7];
    let mut x9: i64 = input[8];
    let mut x10: i64 = input[5];
    let mut x11: i64 = input[10];
    let mut x12: i64 = input[3];
    let mut x13: i64 = input[12];
    let mut x14: i64 = input[1];
    let mut x15: i64 = input[14];
    if (x0 | x1 | x2 | x3 | x4 | x5 | x6 | x7 | x8 | x9 | x10 | x11 | x12 | x13 | x14 | x15) == 0 {
        output.fill(0);
        return;
    }
    let mut s0 = x0 * COSPI_1_64 + x1 * COSPI_31_64;
    let mut s1 = x0 * COSPI_31_64 - x1 * COSPI_1_64;
    let mut s2 = x2 * COSPI_5_64 + x3 * COSPI_27_64;
    let mut s3 = x2 * COSPI_27_64 - x3 * COSPI_5_64;
    let mut s4 = x4 * COSPI_9_64 + x5 * COSPI_23_64;
    let mut s5 = x4 * COSPI_23_64 - x5 * COSPI_9_64;
    let mut s6 = x6 * COSPI_13_64 + x7 * COSPI_19_64;
    let mut s7 = x6 * COSPI_19_64 - x7 * COSPI_13_64;
    let mut s8 = x8 * COSPI_17_64 + x9 * COSPI_15_64;
    let mut s9 = x8 * COSPI_15_64 - x9 * COSPI_17_64;
    let mut s10 = x10 * COSPI_21_64 + x11 * COSPI_11_64;
    let mut s11 = x10 * COSPI_11_64 - x11 * COSPI_21_64;
    let mut s12 = x12 * COSPI_25_64 + x13 * COSPI_7_64;
    let mut s13 = x12 * COSPI_7_64 - x13 * COSPI_25_64;
    let mut s14 = x14 * COSPI_29_64 + x15 * COSPI_3_64;
    let mut s15 = x14 * COSPI_3_64 - x15 * COSPI_29_64;
    x0 = rs14(s0 + s8);
    x1 = rs14(s1 + s9);
    x2 = rs14(s2 + s10);
    x3 = rs14(s3 + s11);
    x4 = rs14(s4 + s12);
    x5 = rs14(s5 + s13);
    x6 = rs14(s6 + s14);
    x7 = rs14(s7 + s15);
    x8 = rs14(s0 - s8);
    x9 = rs14(s1 - s9);
    x10 = rs14(s2 - s10);
    x11 = rs14(s3 - s11);
    x12 = rs14(s4 - s12);
    x13 = rs14(s5 - s13);
    x14 = rs14(s6 - s14);
    x15 = rs14(s7 - s15);
    s0 = x0;
    s1 = x1;
    s2 = x2;
    s3 = x3;
    s4 = x4;
    s5 = x5;
    s6 = x6;
    s7 = x7;
    s8 = x8 * COSPI_4_64 + x9 * COSPI_28_64;
    s9 = x8 * COSPI_28_64 - x9 * COSPI_4_64;
    s10 = x10 * COSPI_20_64 + x11 * COSPI_12_64;
    s11 = x10 * COSPI_12_64 - x11 * COSPI_20_64;
    s12 = -x12 * COSPI_28_64 + x13 * COSPI_4_64;
    s13 = x12 * COSPI_4_64 + x13 * COSPI_28_64;
    s14 = -x14 * COSPI_12_64 + x15 * COSPI_20_64;
    s15 = x14 * COSPI_20_64 + x15 * COSPI_12_64;
    x0 = s0 + s4;
    x1 = s1 + s5;
    x2 = s2 + s6;
    x3 = s3 + s7;
    x4 = s0 - s4;
    x5 = s1 - s5;
    x6 = s2 - s6;
    x7 = s3 - s7;
    x8 = rs14(s8 + s12);
    x9 = rs14(s9 + s13);
    x10 = rs14(s10 + s14);
    x11 = rs14(s11 + s15);
    x12 = rs14(s8 - s12);
    x13 = rs14(s9 - s13);
    x14 = rs14(s10 - s14);
    x15 = rs14(s11 - s15);
    s0 = x0;
    s1 = x1;
    s2 = x2;
    s3 = x3;
    s4 = x4 * COSPI_8_64 + x5 * COSPI_24_64;
    s5 = x4 * COSPI_24_64 - x5 * COSPI_8_64;
    s6 = -x6 * COSPI_24_64 + x7 * COSPI_8_64;
    s7 = x6 * COSPI_8_64 + x7 * COSPI_24_64;
    s8 = x8;
    s9 = x9;
    s10 = x10;
    s11 = x11;
    s12 = x12 * COSPI_8_64 + x13 * COSPI_24_64;
    s13 = x12 * COSPI_24_64 - x13 * COSPI_8_64;
    s14 = -x14 * COSPI_24_64 + x15 * COSPI_8_64;
    s15 = x14 * COSPI_8_64 + x15 * COSPI_24_64;
    x0 = s0 + s2;
    x1 = s1 + s3;
    x2 = s0 - s2;
    x3 = s1 - s3;
    x4 = rs14(s4 + s6);
    x5 = rs14(s5 + s7);
    x6 = rs14(s4 - s6);
    x7 = rs14(s5 - s7);
    x8 = s8 + s10;
    x9 = s9 + s11;
    x10 = s8 - s10;
    x11 = s9 - s11;
    x12 = rs14(s12 + s14);
    x13 = rs14(s13 + s15);
    x14 = rs14(s12 - s14);
    x15 = rs14(s13 - s15);
    s2 = (-COSPI_16_64) * (x2 + x3);
    s3 = COSPI_16_64 * (x2 - x3);
    s6 = COSPI_16_64 * (x6 + x7);
    s7 = COSPI_16_64 * (-x6 + x7);
    s10 = COSPI_16_64 * (x10 + x11);
    s11 = COSPI_16_64 * (-x10 + x11);
    s14 = (-COSPI_16_64) * (x14 + x15);
    s15 = COSPI_16_64 * (x14 - x15);
    x2 = rs14(s2);
    x3 = rs14(s3);
    x6 = rs14(s6);
    x7 = rs14(s7);
    x10 = rs14(s10);
    x11 = rs14(s11);
    x14 = rs14(s14);
    x15 = rs14(s15);
    output[0] = x0;
    output[1] = -x8;
    output[2] = x12;
    output[3] = -x4;
    output[4] = x6;
    output[5] = x14;
    output[6] = x10;
    output[7] = x2;
    output[8] = x3;
    output[9] = x11;
    output[10] = x15;
    output[11] = x7;
    output[12] = x5;
    output[13] = -x13;
    output[14] = x9;
    output[15] = -x1;
}

#[cfg(test)]
mod tests {
    /// The Walsh-Hadamard pair gives every residual back exactly.
    #[test]
    fn wht_is_lossless() {
        let mut seed = 0x2545_f491u32;
        for _ in 0..20_000 {
            let mut res = [0i32; 16];
            let mut pred = [0u8; 16];
            for (r, p) in res.iter_mut().zip(&mut pred) {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                *p = seed as u8;
                let src = (seed >> 8) as u8;
                *r = src as i32 - *p as i32;
            }
            let mut coef = [0i32; 16];
            super::forward_wht(&res, &mut coef);
            assert!(coef.iter().all(|&c| c % 4 == 0));
            let mut out = pred;
            super::inverse_wht_add(&coef, &mut out, 4);
            for i in 0..16 {
                assert_eq!(out[i] as i32, pred[i] as i32 + res[i]);
            }
        }
    }
}
