//! 4x4 transforms. The inverse ones follow RFC 6386 section 14 to the bit;
//! the forward ones are their mathematical inverses, rounded.
//!
//! Blocks are raster order: index `4 * row + column`, row being the vertical frequency.

/// sqrt(2) * cos(pi / 8) - 1, in 1/65536.
const C1: i32 = 20091;
/// sqrt(2) * sin(pi / 8), in 1/65536.
const S1: i32 = 35468;
/// sqrt(2) * cos(pi / 8) and sqrt(2) * sin(pi / 8), in 1/4096.
const FK: i32 = 5352;
const FS: i32 = 2217;

#[inline]
fn idct_1d(x0: i32, x1: i32, x2: i32, x3: i32) -> [i32; 4] {
    let a = x0 + x2;
    let b = x0 - x2;
    let c = ((x1 * S1) >> 16) - (x3 + ((x3 * C1) >> 16));
    let d = (x1 + ((x1 * C1) >> 16)) + ((x3 * S1) >> 16);
    [a + d, b + c, b - c, a - d]
}

/// Inverse DCT: dequantized coefficients to residual.
pub fn idct(c: &[i32; 16]) -> [i32; 16] {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let o = idct_1d(c[i], c[4 + i], c[8 + i], c[12 + i]);
        for k in 0..4 {
            t[4 * k + i] = o[k];
        }
    }
    let mut out = [0i32; 16];
    for r in 0..4 {
        let o = idct_1d(t[4 * r], t[4 * r + 1], t[4 * r + 2], t[4 * r + 3]);
        for k in 0..4 {
            out[4 * r + k] = (o[k] + 4) >> 3;
        }
    }
    out
}

/// Adds the inverse DCT of `c` to the 4x4 block `pred` and stores the clamped result in `out`.
#[inline]
pub fn idct_add(c: &[i32; 16], pred: &[u8], pred_stride: usize, out: &mut [u8], out_stride: usize) {
    if c.iter().all(|&v| v == 0) {
        for r in 0..4 {
            out[r * out_stride..r * out_stride + 4].copy_from_slice(&pred[r * pred_stride..r * pred_stride + 4]);
        }
        return;
    }
    let res = idct(c);
    for r in 0..4 {
        for k in 0..4 {
            let v = pred[r * pred_stride + k] as i32 + res[4 * r + k];
            out[r * out_stride + k] = v.clamp(0, 255) as u8;
        }
    }
}

/// Pixel offsets, in 1/8, that cancel the average rounding loss of `idct`.
const FDCT_BIAS: [i32; 16] = [3, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, -5, 0, 0, -2];

/// Forward DCT: residual to coefficients, so that `idct` gives the residual back.
pub fn fdct(x: &[i32; 16]) -> [i32; 16] {
    // Rows first, on pixels scaled by 8.
    let mut t = [0i32; 16];
    for r in 0..4 {
        let px = |c: usize| x[4 * r + c] * 8 + FDCT_BIAS[4 * r + c];
        let (a, b, c, d) = (px(0), px(1), px(2), px(3));
        let (e0, e1, o0, o1) = (a + d, b + c, a - d, b - c);
        t[4 * r] = e0 + e1;
        t[4 * r + 2] = e0 - e1;
        t[4 * r + 1] = (o0 * FK + o1 * FS + 2048) >> 12;
        t[4 * r + 3] = (o0 * FS - o1 * FK + 2048) >> 12;
    }
    let mut out = [0i32; 16];
    for i in 0..4 {
        let (a, b, c, d) = (t[i], t[4 + i], t[8 + i], t[12 + i]);
        let (e0, e1, o0, o1) = (a + d, b + c, a - d, b - c);
        out[i] = (e0 + e1 + 8) >> 4;
        out[8 + i] = (e0 - e1 + 8) >> 4;
        out[4 + i] = (o0 * FK + o1 * FS + (1 << 15)) >> 16;
        out[12 + i] = (o0 * FS - o1 * FK + (1 << 15)) >> 16;
    }
    out
}

/// Inverse Walsh-Hadamard transform of the second-order luma block.
/// Output `i` is the DC coefficient of luma block `i`.
pub fn iwht(c: &[i32; 16]) -> [i32; 16] {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let a = c[i] + c[12 + i];
        let b = c[4 + i] + c[8 + i];
        let cc = c[4 + i] - c[8 + i];
        let d = c[i] - c[12 + i];
        t[i] = a + b;
        t[4 + i] = cc + d;
        t[8 + i] = a - b;
        t[12 + i] = d - cc;
    }
    let mut out = [0i32; 16];
    for r in 0..4 {
        let a = t[4 * r] + t[4 * r + 3];
        let b = t[4 * r + 1] + t[4 * r + 2];
        let cc = t[4 * r + 1] - t[4 * r + 2];
        let d = t[4 * r] - t[4 * r + 3];
        out[4 * r] = (a + b + 3) >> 3;
        out[4 * r + 1] = (cc + d + 3) >> 3;
        out[4 * r + 2] = (a - b + 3) >> 3;
        out[4 * r + 3] = (d - cc + 3) >> 3;
    }
    out
}

#[inline]
fn wht_1d(a: i32, b: i32, c: i32, d: i32) -> [i32; 4] {
    [a + b + c + d, a + b - c - d, a - b - c + d, a - b + c - d]
}

/// Forward Walsh-Hadamard transform of the 16 luma DC coefficients.
pub fn fwht(dc: &[i32; 16]) -> [i32; 16] {
    let mut t = [0i32; 16];
    for r in 0..4 {
        let o = wht_1d(dc[4 * r], dc[4 * r + 1], dc[4 * r + 2], dc[4 * r + 3]);
        t[4 * r..4 * r + 4].copy_from_slice(&o);
    }
    let mut out = [0i32; 16];
    for i in 0..4 {
        let o = wht_1d(t[i], t[4 + i], t[8 + i], t[12 + i]);
        for k in 0..4 {
            let v = o[k];
            out[4 * k + i] = (v + (v > 0) as i32) >> 1;
        }
    }
    out
}

/// Adds the inverse DCT of the dequantized block `c` to the 4x4 pixels at `o`.
/// The first pass keeps 16 bits, as decoders store it.
#[inline]
pub fn idct_add_in_place(c: &[i16; 16], dst: &mut [u8], o: usize, stride: usize) {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let col = idct_1d(c[i] as i32, c[4 + i] as i32, c[8 + i] as i32, c[12 + i] as i32);
        for k in 0..4 {
            t[4 * k + i] = col[k] as i16 as i32;
        }
    }
    for r in 0..4 {
        let res = idct_1d(t[4 * r], t[4 * r + 1], t[4 * r + 2], t[4 * r + 3]);
        let row = &mut dst[o + r * stride..][..4];
        for (p, v) in row.iter_mut().zip(res) {
            *p = (*p as i32 + ((v + 4) >> 3)).clamp(0, 255) as u8;
        }
    }
}

/// Adds a block that has only its DC coefficient to the 4x4 pixels at `o`.
#[inline]
pub fn dc_add_in_place(dc: i16, dst: &mut [u8], o: usize, stride: usize) {
    let v = (dc as i32 + 4) >> 3;
    for r in 0..4 {
        for p in &mut dst[o + r * stride..][..4] {
            *p = (*p as i32 + v).clamp(0, 255) as u8;
        }
    }
}
