//! The DCTs of the varblocks and the small special transforms.
//!
//! The special transforms, the AFV basis and the low-frequency scale table
//! follow jxl-oxide, Copyright (c) Wonwoo Choi, MIT/Apache-2.0.

use std::sync::OnceLock;

pub(crate) const DCT8: u8 = 0;
pub(crate) const HORNUSS: u8 = 1;
pub(crate) const DCT2: u8 = 2;
pub(crate) const DCT4: u8 = 3;
pub(crate) const DCT16: u8 = 4;
pub(crate) const DCT32: u8 = 5;
pub(crate) const DCT16X8: u8 = 6;
pub(crate) const DCT8X16: u8 = 7;
pub(crate) const DCT32X16: u8 = 10;
pub(crate) const DCT16X32: u8 = 11;
pub(crate) const DCT4X8: u8 = 12;
pub(crate) const DCT8X4: u8 = 13;
pub(crate) const AFV0: u8 = 14;
pub(crate) const DCT64: u8 = 18;
pub(crate) const DCT64X32: u8 = 19;
pub(crate) const DCT32X64: u8 = 20;
pub(crate) const NUM_KINDS: u8 = 27;

/// Width and height in 8x8 blocks of each transform.
const SIZE: [(u8, u8); 27] = [
    (1, 1), (1, 1), (1, 1), (1, 1), (2, 2), (4, 4), (1, 2), (2, 1), (1, 4), (4, 1), (2, 4), (4, 2),
    (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (8, 8), (4, 8), (8, 4), (16, 16), (8, 16),
    (16, 8), (32, 32), (16, 32), (32, 16),
];
/// Which of the 17 dequantization matrices each transform uses.
const PARAM: [u8; 27] = [0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 10, 10, 11, 12, 12, 13, 14, 14, 15, 16, 16];
/// Which of the 13 coefficient orders each transform uses.
const ORDER: [u8; 27] = [0, 1, 1, 1, 2, 3, 4, 4, 5, 5, 6, 6, 1, 1, 1, 1, 1, 1, 7, 8, 8, 9, 10, 10, 11, 12, 12];

/// Width and height in blocks.
#[inline]
pub(crate) fn size(kind: u8) -> (usize, usize) {
    let (w, h) = SIZE[kind as usize];
    (w as usize, h as usize)
}

#[inline]
pub(crate) fn param(kind: u8) -> usize {
    PARAM[kind as usize] as usize
}

#[inline]
pub(crate) fn order(kind: u8) -> usize {
    ORDER[kind as usize] as usize
}

/// The 8x8 transforms other than the plain DCT.
#[inline]
pub(crate) fn is_small(kind: u8) -> bool {
    matches!(kind, HORNUSS | DCT2 | DCT4 | DCT4X8 | DCT8X4) || (AFV0..AFV0 + 4).contains(&kind)
}

/// Whether coefficients are coded for the transposed block, which is the
/// case for all DCTs at least as tall as wide.
#[inline]
pub(crate) fn transposed(kind: u8) -> bool {
    let (w, h) = SIZE[kind as usize];
    !is_small(kind) && h >= w
}

/// Size in coefficients of the coded (wide) layout of an order.
pub(crate) const ORDER_SIZE: [(usize, usize); 13] = [
    (8, 8), (8, 8), (16, 16), (32, 32), (16, 8), (32, 8), (32, 16), (64, 64), (64, 32), (128, 128),
    (128, 64), (256, 256), (256, 128),
];

/// Size in coefficients of each dequantization matrix, wide layout.
pub(crate) const MATRIX_SIZE: [(usize, usize); 17] = [
    (8, 8), (8, 8), (8, 8), (8, 8), (16, 16), (32, 32), (16, 8), (32, 8), (32, 16), (8, 8), (8, 8),
    (64, 64), (64, 32), (128, 128), (128, 64), (256, 256), (256, 128),
];

/// Halves of the secants used by the recursive DCT, for sizes 4 to 256.
fn sec_half(n: usize) -> &'static [f32] {
    static TABLES: OnceLock<Vec<Vec<f32>>> = OnceLock::new();
    let t = TABLES.get_or_init(|| {
        (2..=8)
            .map(|log| {
                let n = 1usize << log;
                (0..n / 2)
                    .map(|k| {
                        let a = (2 * k + 1) as f64 * std::f64::consts::PI / (2 * n) as f64;
                        (0.5 / a.cos()) as f32
                    })
                    .collect()
            })
            .collect()
    });
    &t[n.trailing_zeros() as usize - 2]
}

const SQRT2: f32 = std::f32::consts::SQRT_2;

/// Inverse DCT of `v` in place: x[n] = X[0] + sqrt(2) * sum X[k] cos(..).
/// `tmp` is as long as `v`; the length is a power of two up to 256.
pub(crate) fn idct(v: &mut [f32], tmp: &mut [f32]) {
    let n = v.len();
    match n {
        0 | 1 => {}
        2 => {
            let (a, b) = (v[0], v[1]);
            v[0] = a + b;
            v[1] = a - b;
        }
        8 => {
            let mut a: [f32; 8] = v[..8].try_into().unwrap();
            idct8(&mut a);
            v.copy_from_slice(&a);
        }
        _ => {
            let h = n / 2;
            let (even, odd) = tmp[..n].split_at_mut(h);
            for i in 0..h {
                even[i] = v[2 * i];
                odd[i] = v[2 * i + 1];
            }
            for i in (1..h).rev() {
                odd[i] += odd[i - 1];
            }
            odd[0] *= SQRT2;
            let (t0, t1) = v.split_at_mut(h);
            idct(even, t0);
            idct(odd, t1);
            let sec = sec_half(n);
            for i in 0..h {
                let o = odd[i] * sec[i];
                v[i] = even[i] + o;
                v[n - 1 - i] = even[i] - o;
            }
        }
    }
}

/// Forward DCT, the inverse of [`idct`]: X[k] = mean of x times cos, with
/// sqrt(2) for k > 0.
pub(crate) fn fdct(v: &mut [f32], tmp: &mut [f32]) {
    let n = v.len();
    match n {
        0 | 1 => {}
        2 => {
            let (a, b) = (v[0], v[1]);
            v[0] = (a + b) * 0.5;
            v[1] = (a - b) * 0.5;
        }
        _ => {
            let h = n / 2;
            let (even, odd) = tmp[..n].split_at_mut(h);
            let sec = sec_half(n);
            for i in 0..h {
                let (a, b) = (v[i], v[n - 1 - i]);
                even[i] = (a + b) * 0.5;
                odd[i] = (a - b) * 0.5 * sec[i];
            }
            let (t0, t1) = v.split_at_mut(h);
            fdct(even, t0);
            fdct(odd, t1);
            odd[0] *= SQRT2;
            for i in 0..h - 1 {
                odd[i] += odd[i + 1];
            }
            for i in 0..h {
                v[2 * i] = even[i];
                v[2 * i + 1] = odd[i];
            }
        }
    }
}

#[inline(always)]
fn idct4(v: [f32; 4]) -> [f32; 4] {
    const S0: f32 = 0.541_196_1;
    const S1: f32 = 1.306_563;
    let t0 = v[1] * SQRT2;
    let t1 = v[1] + v[3];
    let o0 = (t0 + t1) * S0;
    let o1 = (t0 - t1) * S1;
    let s02 = v[0] + v[2];
    let d02 = v[0] - v[2];
    [s02 + o0, d02 + o1, d02 - o1, s02 - o0]
}

#[inline(always)]
fn idct8(v: &mut [f32; 8]) {
    const SEC: [f32; 4] = [0.509_795_6, 0.601_344_9, 0.899_976_2, 2.562_915_4];
    let e = idct4([v[0], v[2], v[4], v[6]]);
    let o = idct4([v[1] * SQRT2, v[3] + v[1], v[5] + v[3], v[7] + v[5]]);
    for i in 0..4 {
        let r = o[i] * SEC[i];
        v[i] = e[i] + r;
        v[7 - i] = e[i] - r;
    }
}

/// Inverse 2D DCT of a `w` x `h` block stored by rows; coefficient (x, y)
/// is horizontal frequency x and vertical frequency y.
pub(crate) fn idct2d(b: &mut [f32], w: usize, h: usize) {
    if w == 8 && h == 8 {
        idct8x8(b);
        return;
    }
    two_d(b, w, h, idct);
}

pub(crate) fn fdct2d(b: &mut [f32], w: usize, h: usize) {
    two_d(b, w, h, fdct);
}

fn two_d(b: &mut [f32], w: usize, h: usize, f: fn(&mut [f32], &mut [f32])) {
    let mut tmp = [0f32; 256];
    let mut col = [0f32; 256];
    if w > 1 {
        for row in b[..w * h].chunks_exact_mut(w) {
            f(row, &mut tmp[..w]);
        }
    }
    if h > 1 {
        for x in 0..w {
            for y in 0..h {
                col[y] = b[y * w + x];
            }
            f(&mut col[..h], &mut tmp[..h]);
            for y in 0..h {
                b[y * w + x] = col[y];
            }
        }
    }
}

fn idct8x8(b: &mut [f32]) {
    let mut t = [0f32; 64];
    for y in 0..8 {
        let mut r: [f32; 8] = b[y * 8..y * 8 + 8].try_into().unwrap();
        idct8(&mut r);
        // Store transposed so the second pass reads rows.
        for x in 0..8 {
            t[x * 8 + y] = r[x];
        }
    }
    for x in 0..8 {
        let mut c: [f32; 8] = t[x * 8..x * 8 + 8].try_into().unwrap();
        idct8(&mut c);
        for y in 0..8 {
            b[y * 8 + x] = c[y];
        }
    }
}

#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
const SCALE_F: [f32; 32] = [
    1.0, 0.9996047255830407, 0.9984194528776054, 0.9964458326264695, 0.9936866130906366,
    0.9901456355893141, 0.9858278282666936, 0.9807391980963174, 0.9748868211368796,
    0.9682788310563117, 0.9609244059440204, 0.9528337534340876, 0.9440180941651672,
    0.9344896436056892, 0.9242615922757944, 0.9133480844001980, 0.9017641950288744,
    0.8895259056651056, 0.8766500784429904, 0.8631544288990163, 0.8490574973847023,
    0.8343786191696513, 0.8191378932865928, 0.8033561501721485, 0.7870549181591013,
    0.7702563888779096, 0.7529833816270532, 0.7352593067735488, 0.7171081282466044,
    0.6985543251889097, 0.6796228528314652, 0.6603391026591464,
];

/// How the lowest coefficients of a large DCT relate to the DCT of its 8x8
/// block means.
#[inline]
pub(crate) fn llf_scale(x: usize, y: usize, bw: usize, bh: usize) -> f32 {
    let lw = 5 - bw.trailing_zeros();
    let lh = 5 - bh.trailing_zeros();
    SCALE_F[y << lh] * SCALE_F[x << lw]
}

/// Puts the low frequencies of a transform made from the `bw` x `bh` LF
/// values `lf` (by rows) into `coef`, a `bw * 8` wide block.
pub(crate) fn llf_from_lf(kind: u8, lf: &mut [f32], coef: &mut [f32]) {
    let (bw, bh) = size(kind);
    if bw * bh == 1 {
        coef[0] = lf[0];
        return;
    }
    fdct2d(lf, bw, bh);
    let stride = bw * 8;
    for y in 0..bh {
        for x in 0..bw {
            coef[y * stride + x] = lf[y * bw + x] / llf_scale(x, y, bw, bh);
        }
    }
}

/// The low frequencies of a transform as 8x8 block means, the inverse of
/// [`llf_from_lf`].
pub(crate) fn lf_from_llf(kind: u8, coef: &[f32], lf: &mut [f32]) {
    let (bw, bh) = size(kind);
    let stride = bw * 8;
    for y in 0..bh {
        for x in 0..bw {
            lf[y * bw + x] = coef[y * stride + x] * llf_scale(x, y, bw, bh);
        }
    }
    idct2d(lf, bw, bh);
}

/// Inverse transform of one varblock: `b` holds `bw * 8` x `bh * 8`
/// coefficients by rows and gets the samples.
pub(crate) fn inverse(kind: u8, b: &mut [f32]) {
    match kind {
        DCT2 => {
            aux_idct2(b, 2);
            aux_idct2(b, 4);
            aux_idct2(b, 8);
        }
        DCT4 => inv_dct4(b),
        HORNUSS => inv_hornuss(b),
        DCT4X8 => inv_dct4x8(b, false),
        DCT8X4 => inv_dct4x8(b, true),
        k if (AFV0..AFV0 + 4).contains(&k) => inv_afv(b, (k - AFV0) as usize),
        _ => {
            let (bw, bh) = size(kind);
            idct2d(b, bw * 8, bh * 8);
        }
    }
}

/// Forward transform of one varblock, the inverse of [`inverse`]: `b`
/// holds the samples by rows and gets the coefficients.
pub(crate) fn forward(kind: u8, b: &mut [f32]) {
    match kind {
        DCT2 => {
            aux_fdct2(b, 8);
            aux_fdct2(b, 4);
            aux_fdct2(b, 2);
        }
        DCT4 => fwd_dct4(b),
        HORNUSS => fwd_hornuss(b),
        DCT4X8 => fwd_dct4x8(b, false),
        DCT8X4 => fwd_dct4x8(b, true),
        k if (AFV0..AFV0 + 4).contains(&k) => fwd_afv(b, (k - AFV0) as usize),
        _ => {
            let (bw, bh) = size(kind);
            fdct2d(b, bw * 8, bh * 8);
        }
    }
}

fn aux_fdct2(b: &mut [f32], size: usize) {
    let n = size / 2;
    let mut c = [0f32; 64];
    for y in 0..n {
        for x in 0..n {
            let s00 = b[2 * y * 8 + 2 * x];
            let s01 = b[2 * y * 8 + 2 * x + 1];
            let s10 = b[(2 * y + 1) * 8 + 2 * x];
            let s11 = b[(2 * y + 1) * 8 + 2 * x + 1];
            c[y * 8 + x] = (s00 + s01 + s10 + s11) * 0.25;
            c[y * 8 + x + n] = (s00 + s01 - s10 - s11) * 0.25;
            c[(y + n) * 8 + x] = (s00 - s01 + s10 - s11) * 0.25;
            c[(y + n) * 8 + x + n] = (s00 - s01 - s10 + s11) * 0.25;
        }
    }
    for y in 0..size {
        b[y * 8..y * 8 + size].copy_from_slice(&c[y * 8..y * 8 + size]);
    }
}

/// The four 4x4 sample blocks of an 8x8 block, by rows.
fn quarters(b: &[f32]) -> [[f32; 16]; 4] {
    std::array::from_fn(|q| {
        let (y, x) = (q / 2, q % 2);
        std::array::from_fn(|i| b[(y * 4 + i / 4) * 8 + x * 4 + i % 4])
    })
}

fn fwd_dct4(b: &mut [f32]) {
    let mut q = quarters(b);
    for (k, s) in q.iter_mut().enumerate() {
        fdct2d(s, 4, 4);
        let (y, x) = (k / 2, k % 2);
        for iy in 0..4 {
            for ix in 0..4 {
                b[(y + iy * 2) * 8 + x + ix * 2] = s[ix * 4 + iy];
            }
        }
    }
    aux_fdct2(b, 2);
}

fn fwd_hornuss(b: &mut [f32]) {
    let q = quarters(b);
    for (k, p) in q.iter().enumerate() {
        let avg = p[5];
        let mut s = [0f32; 16];
        for i in 1..16 {
            s[i] = p[i] - avg;
        }
        s[5] = p[0] - avg;
        s[0] = avg + s[1..].iter().sum::<f32>() / 16.0;
        let (y, x) = (k / 2, k % 2);
        for iy in 0..4 {
            for ix in 0..4 {
                b[(y + iy * 2) * 8 + x + ix * 2] = s[iy * 4 + ix];
            }
        }
    }
    aux_fdct2(b, 2);
}

fn fwd_dct4x8(b: &mut [f32], transpose: bool) {
    let mut s = [0f32; 64];
    if transpose {
        for y in 0..8 {
            for x in 0..8 {
                s[y * 8 + x] = b[x * 8 + y];
            }
        }
    } else {
        s.copy_from_slice(&b[..64]);
    }
    for idx in 0..2 {
        let half = &mut s[idx * 32..idx * 32 + 32];
        fdct2d(half, 8, 4);
        for iy in 0..4 {
            b[(iy * 2 + idx) * 8..][..8].copy_from_slice(&half[iy * 8..iy * 8 + 8]);
        }
    }
    let (d0, d1) = (b[0], b[8]);
    b[0] = (d0 + d1) * 0.5;
    b[8] = (d0 - d1) * 0.5;
}

fn fwd_afv(b: &mut [f32], n: usize) {
    let flip_x = n % 2;
    let flip_y = n / 2;
    let mut sa = [0f32; 16];
    for iy in 0..4 {
        let ay = if flip_y == 0 { iy } else { 3 - iy };
        for ix in 0..4 {
            let ax = if flip_x == 0 { ix } else { 3 - ix };
            sa[ay * 4 + ax] = b[(flip_y * 4 + iy) * 8 + flip_x * 4 + ix];
        }
    }
    let mut s44 = [0f32; 16];
    for iy in 0..4 {
        s44[iy * 4..iy * 4 + 4].copy_from_slice(&b[(flip_y * 4 + iy) * 8 + (1 - flip_x) * 4..][..4]);
    }
    let mut s48 = [0f32; 32];
    for iy in 0..4 {
        s48[iy * 8..iy * 8 + 8].copy_from_slice(&b[((1 - flip_y) * 4 + iy) * 8..][..8]);
    }
    let ca: [f32; 16] = std::array::from_fn(|k| AFV_BASIS[k].iter().zip(&sa).map(|(u, v)| u * v).sum());
    fdct2d(&mut s44, 4, 4);
    fdct2d(&mut s48, 8, 4);
    for i in 1..16 {
        b[(2 * (i / 4)) * 8 + 2 * (i % 4)] = ca[i];
    }
    for iy in 0..4 {
        for ix in 0..4 {
            if ix | iy != 0 {
                b[2 * iy * 8 + 2 * ix + 1] = s44[ix * 4 + iy];
            }
        }
    }
    for iy in 0..4 {
        for ix in 0..8 {
            if ix | iy != 0 {
                b[(2 * iy + 1) * 8 + ix] = s48[iy * 8 + ix];
            }
        }
    }
    // The three lowest coefficients mix the means of the three parts.
    let even = (ca[0] * 0.25 + s44[0]) * 0.5;
    b[1] = (ca[0] * 0.25 - s44[0]) * 0.5;
    b[0] = (even + s48[0]) * 0.5;
    b[8] = (even - s48[0]) * 0.5;
}

fn aux_idct2(b: &mut [f32], size: usize) {
    let n = size / 2;
    let mut s = [0f32; 64];
    for y in 0..n {
        for x in 0..n {
            let c00 = b[y * 8 + x];
            let c01 = b[y * 8 + x + n];
            let c10 = b[(y + n) * 8 + x];
            let c11 = b[(y + n) * 8 + x + n];
            s[2 * y * 8 + 2 * x] = c00 + c01 + c10 + c11;
            s[2 * y * 8 + 2 * x + 1] = c00 + c01 - c10 - c11;
            s[(2 * y + 1) * 8 + 2 * x] = c00 - c01 + c10 - c11;
            s[(2 * y + 1) * 8 + 2 * x + 1] = c00 - c01 - c10 + c11;
        }
    }
    for y in 0..size {
        b[y * 8..y * 8 + size].copy_from_slice(&s[y * 8..y * 8 + size]);
    }
}

fn inv_dct4(b: &mut [f32]) {
    aux_idct2(b, 2);
    let mut s = [[0f32; 16]; 4];
    for y in 0..2 {
        for x in 0..2 {
            let s = &mut s[y * 2 + x];
            for iy in 0..4 {
                for ix in 0..4 {
                    s[ix * 4 + iy] = b[(y + iy * 2) * 8 + x + ix * 2];
                }
            }
            idct2d(s, 4, 4);
        }
    }
    for y in 0..2 {
        for x in 0..2 {
            let s = &s[y * 2 + x];
            for iy in 0..4 {
                b[(y * 4 + iy) * 8 + x * 4..][..4].copy_from_slice(&s[iy * 4..iy * 4 + 4]);
            }
        }
    }
}

fn inv_hornuss(b: &mut [f32]) {
    aux_idct2(b, 2);
    let mut s = [[0f32; 16]; 4];
    for y in 0..2 {
        for x in 0..2 {
            let s = &mut s[y * 2 + x];
            for iy in 0..4 {
                for ix in 0..4 {
                    s[iy * 4 + ix] = b[(y + iy * 2) * 8 + x + ix * 2];
                }
            }
            let rest: f32 = s[1..].iter().sum();
            let avg = s[0] - rest / 16.0;
            s[0] = s[5];
            s[5] = 0.0;
            for v in s.iter_mut() {
                *v += avg;
            }
        }
    }
    for y in 0..2 {
        for x in 0..2 {
            let s = &s[y * 2 + x];
            for iy in 0..4 {
                b[(y * 4 + iy) * 8 + x * 4..][..4].copy_from_slice(&s[iy * 4..iy * 4 + 4]);
            }
        }
    }
}

fn inv_dct4x8(b: &mut [f32], transpose: bool) {
    let (c0, c1) = (b[0], b[8]);
    b[0] = c0 + c1;
    b[8] = c0 - c1;
    let mut s = [0f32; 64];
    for idx in 0..2 {
        let s = &mut s[idx * 32..idx * 32 + 32];
        for iy in 0..4 {
            s[iy * 8..iy * 8 + 8].copy_from_slice(&b[(iy * 2 + idx) * 8..][..8]);
        }
        idct2d(s, 8, 4);
    }
    if transpose {
        for y in 0..8 {
            for x in 0..8 {
                b[x * 8 + y] = s[y * 8 + x];
            }
        }
    } else {
        b[..64].copy_from_slice(&s);
    }
}

fn inv_afv(b: &mut [f32], n: usize) {
    let flip_x = n % 2;
    let flip_y = n / 2;
    let mut ca = [0f32; 16];
    ca[0] = (b[0] + b[1] + b[8]) * 4.0;
    for (i, v) in ca.iter_mut().enumerate().skip(1) {
        *v = b[(2 * (i / 4)) * 8 + 2 * (i % 4)];
    }
    let mut sa = [0f32; 16];
    for (c, basis) in ca.iter().zip(&AFV_BASIS) {
        for (s, &bv) in sa.iter_mut().zip(basis) {
            *s = c.mul_add(bv, *s);
        }
    }
    let mut s44 = [0f32; 16];
    s44[0] = b[0] - b[1] + b[8];
    for iy in 0..4 {
        for ix in 0..4 {
            if ix | iy != 0 {
                s44[ix * 4 + iy] = b[2 * iy * 8 + 2 * ix + 1];
            }
        }
    }
    idct2d(&mut s44, 4, 4);
    let mut s48 = [0f32; 32];
    s48[0] = b[0] - b[8];
    for iy in 0..4 {
        for ix in 0..8 {
            if ix | iy != 0 {
                s48[iy * 8 + ix] = b[(2 * iy + 1) * 8 + ix];
            }
        }
    }
    idct2d(&mut s48, 8, 4);
    for iy in 0..4 {
        let ay = if flip_y == 0 { iy } else { 3 - iy };
        for ix in 0..4 {
            let ax = if flip_x == 0 { ix } else { 3 - ix };
            b[(flip_y * 4 + iy) * 8 + flip_x * 4 + ix] = sa[ay * 4 + ax];
        }
    }
    for iy in 0..4 {
        let y = flip_y * 4 + iy;
        b[y * 8 + (1 - flip_x) * 4..][..4].copy_from_slice(&s44[iy * 4..iy * 4 + 4]);
    }
    for iy in 0..4 {
        let y = (1 - flip_y) * 4 + iy;
        b[y * 8..y * 8 + 8].copy_from_slice(&s48[iy * 8..iy * 8 + 8]);
    }
}

#[rustfmt::skip]
#[allow(clippy::excessive_precision, clippy::approx_constant)]
const AFV_BASIS: [[f32; 16]; 16] = [
    [
        0.25, 0.25, 0.25, 0.25,
        0.25, 0.25, 0.25, 0.25,
        0.25, 0.25, 0.25, 0.25,
        0.25, 0.25, 0.25, 0.25,
    ],
    [
        0.876902929799142, 0.2206518106944235, -0.10140050393753763, -0.1014005039375375,
        0.2206518106944236, -0.10140050393753777, -0.10140050393753772, -0.10140050393753763,
        -0.10140050393753758, -0.10140050393753769, -0.1014005039375375, -0.10140050393753768,
        -0.10140050393753768, -0.10140050393753759, -0.10140050393753763, -0.10140050393753741,
    ],
    [
        0.0, 0.0, 0.40670075830260755, 0.44444816619734445,
        0.0, 0.0, 0.19574399372042936, 0.2929100136981264,
        -0.40670075830260716, -0.19574399372042872, 0.0, 0.11379074460448091,
        -0.44444816619734384, -0.29291001369812636, -0.1137907446044814, 0.0,
    ],
    [
        0.0, 0.0, -0.21255748058288748, 0.3085497062849767,
        0.0, 0.4706702258572536, -0.1621205195722993, 0.0,
        -0.21255748058287047, -0.16212051957228327, -0.47067022585725277, -0.1464291867126764,
        0.3085497062849487, 0.0, -0.14642918671266536, 0.4251149611657548,
    ],
    [
        0.0, -0.7071067811865474, 0.0, 0.0,
        0.7071067811865476, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
    ],
    [
        -0.4105377591765233, 0.6235485373547691, -0.06435071657946274, -0.06435071657946266,
        0.6235485373547694, -0.06435071657946284, -0.0643507165794628, -0.06435071657946274,
        -0.06435071657946272, -0.06435071657946279, -0.06435071657946266, -0.06435071657946277,
        -0.06435071657946277, -0.06435071657946273, -0.06435071657946274, -0.0643507165794626,
    ],
    [
        0.0, 0.0, -0.4517556589999482, 0.15854503551840063,
        0.0, -0.04038515160822202, 0.0074182263792423875, 0.39351034269210167,
        -0.45175565899994635, 0.007418226379244351, 0.1107416575309343, 0.08298163094882051,
        0.15854503551839705, 0.3935103426921022, 0.0829816309488214, -0.45175565899994796,
    ],
    [
        0.0, 0.0, -0.304684750724869, 0.5112616136591823,
        0.0, 0.0, -0.290480129728998, -0.06578701549142804,
        0.304684750724884, 0.2904801297290076, 0.0, -0.23889773523344604,
        -0.5112616136592012, 0.06578701549142545, 0.23889773523345467, 0.0,
    ],
    [
        0.0, 0.0, 0.3017929516615495, 0.25792362796341184,
        0.0, 0.16272340142866204, 0.09520022653475037, 0.0,
        0.3017929516615503, 0.09520022653475055, -0.16272340142866173, -0.35312385449816297,
        0.25792362796341295, 0.0, -0.3531238544981624, -0.6035859033230976,
    ],
    [
        0.0, 0.0, 0.40824829046386274, 0.0,
        0.0, 0.0, 0.0, -0.4082482904638628,
        -0.4082482904638635, 0.0, 0.0, -0.40824829046386296,
        0.0, 0.4082482904638634, 0.408248290463863, 0.0,
    ],
    [
        0.0, 0.0, 0.1747866975480809, 0.0812611176717539,
        0.0, 0.0, -0.3675398009862027, -0.307882213957909,
        -0.17478669754808135, 0.3675398009862011, 0.0, 0.4826689115059883,
        -0.08126111767175039, 0.30788221395790305, -0.48266891150598584, 0.0,
    ],
    [
        0.0, 0.0, -0.21105601049335784, 0.18567180916109802,
        0.0, 0.0, 0.49215859013738733, -0.38525013709251915,
        0.21105601049335806, -0.49215859013738905, 0.0, 0.17419412659916217,
        -0.18567180916109904, 0.3852501370925211, -0.1741941265991621, 0.0,
    ],
    [
        0.0, 0.0, -0.14266084808807264, -0.3416446842253372,
        0.0, 0.7367497537172237, 0.24627107722075148, -0.08574019035519306,
        -0.14266084808807344, 0.24627107722075137, 0.14883399227113567, -0.04768680350229251,
        -0.3416446842253373, -0.08574019035519267, -0.047686803502292804, -0.14266084808807242,
    ],
    [
        0.0, 0.0, -0.13813540350758585, 0.3302282550303788,
        0.0, 0.08755115000587084, -0.07946706605909573, -0.4613374887461511,
        -0.13813540350758294, -0.07946706605910261, 0.49724647109535086, 0.12538059448563663,
        0.3302282550303805, -0.4613374887461554, 0.12538059448564315, -0.13813540350758452,
    ],
    [
        0.0, 0.0, -0.17437602599651067, 0.0702790691196284,
        0.0, -0.2921026642334881, 0.3623817333531167, 0.0,
        -0.1743760259965108, 0.36238173335311646, 0.29210266423348785, -0.4326608024727445,
        0.07027906911962818, 0.0, -0.4326608024727457, 0.34875205199302267,
    ],
    [
        0.0, 0.0, 0.11354987314994337, -0.07417504595810355,
        0.0, 0.19402893032594343, -0.435190496523228, 0.21918684838857466,
        0.11354987314994257, -0.4351904965232251, 0.5550443808910661, -0.25468277124066463,
        -0.07417504595810233, 0.2191868483885728, -0.25468277124066413, 0.1135498731499429,
    ],
];

#[cfg(test)]
mod tests {
    use super::*;

    fn slow_idct(c: &[f32]) -> Vec<f32> {
        let n = c.len();
        (0..n)
            .map(|i| {
                let mut s = c[0] as f64;
                for (k, &v) in c.iter().enumerate().skip(1) {
                    let a = std::f64::consts::PI * (2 * i + 1) as f64 * k as f64 / (2 * n) as f64;
                    s += 2f64.sqrt() * v as f64 * a.cos();
                }
                s as f32
            })
            .collect()
    }

    #[test]
    fn dct_matches_formula_and_inverts() {
        for log in 0..=8 {
            let n = 1usize << log;
            let c: Vec<f32> = (0..n).map(|i| ((i * 37 % 11) as f32 - 5.0) / (1 + i) as f32).collect();
            let mut v = c.clone();
            let mut tmp = vec![0f32; n];
            idct(&mut v, &mut tmp);
            let want = slow_idct(&c);
            for (a, b) in v.iter().zip(&want) {
                assert!((a - b).abs() < 1e-3, "n {n}: {a} vs {b}");
            }
            fdct(&mut v, &mut tmp);
            for (a, b) in v.iter().zip(&c) {
                assert!((a - b).abs() < 1e-4, "n {n}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn idct8x8_matches_generic() {
        let mut a: Vec<f32> = (0..64).map(|i| ((i * 13 % 7) as f32 - 3.0) * 0.5).collect();
        let mut b = a.clone();
        idct8x8(&mut a);
        let mut tmp = [0f32; 8];
        for row in b.as_chunks_mut::<8>().0 {
            idct(row, &mut tmp);
        }
        for x in 0..8 {
            let mut col: Vec<f32> = (0..8).map(|y| b[y * 8 + x]).collect();
            idct(&mut col, &mut tmp);
            for y in 0..8 {
                b[y * 8 + x] = col[y];
            }
        }
        for (p, q) in a.iter().zip(&b) {
            assert!((p - q).abs() < 1e-4);
        }
    }

    #[test]
    fn forward_inverts() {
        for kind in 0..NUM_KINDS {
            let (bw, bh) = size(kind);
            if bw * bh > 64 {
                continue;
            }
            let n = bw * bh * 64;
            let px: Vec<f32> = (0..n).map(|i| ((i * 29 % 17) as f32 - 8.0) * 0.1 + (i / 8) as f32 * 0.01).collect();
            let mut b = px.clone();
            forward(kind, &mut b);
            let mean = px.iter().sum::<f32>() / n as f32;
            if bw * bh == 1 {
                assert!((b[0] - mean).abs() < 1e-4, "kind {kind}: DC {} vs mean {mean}", b[0]);
            }
            inverse(kind, &mut b);
            for (a, c) in b.iter().zip(&px) {
                assert!((a - c).abs() < 1e-4, "kind {kind}: {a} vs {c}");
            }
        }
    }

    #[test]
    fn llf_round_trip() {
        const DCT32X8: u8 = 8;
        const DCT256: u8 = 24;
        for kind in [DCT16, DCT32X8, DCT64X32, DCT256] {
            let (bw, bh) = size(kind);
            let lf: Vec<f32> = (0..bw * bh).map(|i| (i % 5) as f32).collect();
            let mut work = lf.clone();
            let mut coef = vec![0f32; bw * bh * 64];
            llf_from_lf(kind, &mut work, &mut coef);
            let mut back = vec![0f32; bw * bh];
            lf_from_llf(kind, &coef, &mut back);
            for (a, b) in back.iter().zip(&lf) {
                assert!((a - b).abs() < 1e-3);
            }
        }
    }
}
