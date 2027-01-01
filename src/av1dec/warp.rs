//! Warped motion (spec 7.11.3.5 to 7.11.3.8): the affine model of a block
//! fitted to its neighbours' motion, its split into two shears, and the
//! prediction of 8x8 parts through it.

#![allow(dead_code)]
#![allow(clippy::needless_range_loop)]

use super::common::*;
use super::inter::{RefSrc, Rounding};

const WARP_PARAM_REDUCE_BITS: u32 = 6;
const DIV_LUT_BITS: u32 = 8;
const DIV_LUT_PREC_BITS: u32 = 14;
const LS_MV_MAX: i128 = 256;
const WARPEDMODEL_TRANS_CLAMP: i128 = 1 << 23;
const WARPEDMODEL_NONDIAGAFFINE_CLAMP: i128 = 1 << 13;
const WARPEDPIXEL_PREC_SHIFTS: i32 = 1 << 6;
const WARPEDDIFF_PREC_BITS: u32 = 10;
const ONE: i32 = 1 << WARPEDMODEL_PREC_BITS;

#[inline]
fn round2_signed_128(x: i128, n: u32) -> i128 {
    if n == 0 {
        x
    } else if x >= 0 {
        (x + (1 << (n - 1))) >> n
    } else {
        -((-x + (1 << (n - 1))) >> n)
    }
}

/// The resolve divisor process (7.11.3.7): `(divShift, divFactor)` such
/// that a division by `d` is close to a multiplication by `divFactor` and a
/// shift right by `divShift`. `d` is not 0 for valid inputs; for 0 the
/// factor is 0.
pub(crate) fn resolve_divisor(d: i128) -> (u32, i128) {
    let a = d.unsigned_abs();
    if a == 0 {
        return (DIV_LUT_PREC_BITS, 0);
    }
    let n = 127 - a.leading_zeros();
    let e = a - (1u128 << n);
    let f = if n > DIV_LUT_BITS {
        let s = n - DIV_LUT_BITS;
        (e + (1 << (s - 1))) >> s
    } else {
        e << (DIV_LUT_BITS - n)
    };
    let factor = DIV_LUT[f as usize] as i128;
    (n + DIV_LUT_PREC_BITS, if d < 0 { -factor } else { factor })
}

/// The two shears of an affine model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Shear {
    pub alpha: i32,
    pub beta: i32,
    pub gamma: i32,
    pub delta: i32,
}

/// The setup shear process (7.11.3.6): `warpValid` and the shears.
pub(crate) fn setup_shear(p: &[i32; 6]) -> (bool, Shear) {
    let clip = |v: i128| v.clamp(-32768, 32767) as i32;
    let alpha0 = clip(p[2] as i128 - ONE as i128);
    let beta0 = clip(p[3] as i128);
    let (div_shift, div_factor) = resolve_divisor(p[2] as i128);
    let v = (p[4] as i128) << WARPEDMODEL_PREC_BITS;
    let gamma0 = clip(round2_signed_128(v * div_factor, div_shift));
    let w = p[3] as i128 * p[4] as i128;
    let delta0 = clip(p[5] as i128 - round2_signed_128(w * div_factor, div_shift) - ONE as i128);
    let reduce = |v: i32| round2_signed(v, WARP_PARAM_REDUCE_BITS) << WARP_PARAM_REDUCE_BITS;
    let s = Shear { alpha: reduce(alpha0), beta: reduce(beta0), gamma: reduce(gamma0), delta: reduce(delta0) };
    let valid = 4 * s.alpha.abs() + 7 * s.beta.abs() < ONE && 4 * s.gamma.abs() + 4 * s.delta.abs() < ONE;
    (valid, s)
}

/// The warp estimation process (7.11.3.8): `LocalWarpParams` fitted by
/// least squares to the candidates of the find warp samples process
/// (`CandList`, at most 8 used), or `None` where the spec sets `LocalValid`
/// to 0. `mv` is the block's `Mv[0]`.
pub(crate) fn warp_estimation(cands: &[[i32; 4]], mi_row: u32, mi_col: u32, mi_size: u8, mv: Mv) -> Option<[i32; 6]> {
    let ls_product = |a: i128, b: i128| ((a * b) >> 2) + (a + b);
    let mut a = [[0i128; 2]; 2];
    let mut bx = [0i128; 2];
    let mut by = [0i128; 2];
    let w4 = NUM_4X4_W[mi_size as usize] as i128;
    let h4 = NUM_4X4_H[mi_size as usize] as i128;
    let mid_y = mi_row as i128 * 4 + h4 * 2 - 1;
    let mid_x = mi_col as i128 * 4 + w4 * 2 - 1;
    let suy = mid_y * 8;
    let sux = mid_x * 8;
    let duy = suy + mv.row as i128;
    let dux = sux + mv.col as i128;
    for c in cands.iter().take(8) {
        let sy = c[0] as i128 - suy;
        let sx = c[1] as i128 - sux;
        let dy = c[2] as i128 - duy;
        let dx = c[3] as i128 - dux;
        if (sx - dx).abs() < LS_MV_MAX && (sy - dy).abs() < LS_MV_MAX {
            a[0][0] += ls_product(sx, sx) + 8;
            a[0][1] += ls_product(sx, sy) + 4;
            a[1][1] += ls_product(sy, sy) + 8;
            bx[0] += ls_product(sx, dx) + 8;
            bx[1] += ls_product(sy, dx) + 4;
            by[0] += ls_product(sx, dy) + 4;
            by[1] += ls_product(sy, dy) + 8;
        }
    }
    let det = a[0][0] * a[1][1] - a[0][1] * a[0][1];
    if det == 0 {
        return None;
    }
    let (shift, mut factor) = resolve_divisor(det);
    let mut shift = shift as i32 - WARPEDMODEL_PREC_BITS as i32;
    if shift < 0 {
        factor <<= -shift;
        shift = 0;
    }
    let shift = shift as u32;
    let one = ONE as i128;
    let nondiag = |v: i128| {
        let c = WARPEDMODEL_NONDIAGAFFINE_CLAMP;
        round2_signed_128(v * factor, shift).clamp(-c + 1, c - 1)
    };
    let diag = |v: i128| {
        let c = WARPEDMODEL_NONDIAGAFFINE_CLAMP;
        round2_signed_128(v * factor, shift).clamp(one - c + 1, one + c - 1)
    };
    let p2 = diag(a[1][1] * bx[0] - a[0][1] * bx[1]);
    let p3 = nondiag(-a[0][1] * bx[0] + a[0][0] * bx[1]);
    let p4 = nondiag(a[1][1] * by[0] - a[0][1] * by[1]);
    let p5 = diag(-a[0][1] * by[0] + a[0][0] * by[1]);
    let vx = mv.col as i128 * (1 << (WARPEDMODEL_PREC_BITS - 3)) - (mid_x * (p2 - one) + mid_y * p3);
    let vy = mv.row as i128 * (1 << (WARPEDMODEL_PREC_BITS - 3)) - (mid_x * p4 + mid_y * (p5 - one));
    let t = WARPEDMODEL_TRANS_CLAMP;
    let p0 = vx.clamp(-t, t - 1);
    let p1 = vy.clamp(-t, t - 1);
    Some([p0 as i32, p1 as i32, p2 as i32, p3 as i32, p4 as i32, p5 as i32])
}

/// Where a warp reads and how it rounds, for one plane.
pub(crate) struct WarpSetup<'p> {
    /// `warpParams`, with `warpValid` true for `shear`.
    pub params: &'p [i32; 6],
    pub shear: Shear,
    pub sub_x: u32,
    pub sub_y: u32,
    pub rnd: Rounding,
}

/// The block warp process (7.11.3.5) for the 8x8 part (`i8`, `j8`) of the
/// `w` x `h` block at (`x`, `y`) of the plane: writes that part of `pred`
/// (rows `w` apart).
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_warp<P: Pixel>(
    ws: &WarpSetup<'_>,
    src: &RefSrc<'_, P>,
    x: usize,
    y: usize,
    i8: usize,
    j8: usize,
    w: usize,
    h: usize,
    pred: &mut [i32],
) {
    let p = ws.params;
    let src_x = ((x + j8 * 8 + 4) as i64) << ws.sub_x;
    let src_y = ((y + i8 * 8 + 4) as i64) << ws.sub_y;
    let dst_x = p[2] as i64 * src_x + p[3] as i64 * src_y + p[0] as i64;
    let dst_y = p[4] as i64 * src_x + p[5] as i64 * src_y + p[1] as i64;
    let x4 = dst_x >> ws.sub_x;
    let y4 = dst_y >> ws.sub_y;
    let ix4 = x4 >> WARPEDMODEL_PREC_BITS;
    let sx4 = (x4 & ((1 << WARPEDMODEL_PREC_BITS) - 1)) as i32;
    let iy4 = y4 >> WARPEDMODEL_PREC_BITS;
    let sy4 = (y4 & ((1 << WARPEDMODEL_PREC_BITS) - 1)) as i32;

    // The 15x15 samples read, each coordinate clamped to the plane.
    let mut cols = [0usize; 15];
    for (k, c) in cols.iter_mut().enumerate() {
        *c = (ix4 + k as i64 - 7).clamp(0, src.last_x as i64) as usize;
    }
    let mut win = [[0i32; 15]; 15];
    for (k, wrow) in win.iter_mut().enumerate() {
        let ry = (iy4 + k as i64 - 7).clamp(0, src.last_y as i64) as usize;
        let row = src.plane.row(0, ry);
        if cols[14] - cols[0] == 14 {
            for (d, s) in wrow.iter_mut().zip(&row[cols[0]..cols[0] + 15]) {
                *d = s.get();
            }
        } else {
            for (d, &c) in wrow.iter_mut().zip(&cols) {
                *d = row[c].get();
            }
        }
    }

    let Shear { alpha, beta, gamma, delta } = ws.shear;
    let offs = |s: i32| (round2(s, WARPEDDIFF_PREC_BITS) + WARPEDPIXEL_PREC_SHIFTS).clamp(0, 192) as usize;
    let mut inter = [[0i32; 8]; 15];
    for i1 in -7i32..8 {
        let wrow = &win[(i1 + 7) as usize];
        for i2 in -4i32..4 {
            let f = &WARPED_FILTERS[offs(sx4 + alpha * i2 + beta * i1)];
            let base = (i2 + 4) as usize;
            let mut s = 0;
            for i3 in 0..8 {
                s += f[i3] as i32 * wrow[base + i3];
            }
            inter[(i1 + 7) as usize][(i2 + 4) as usize] = round2(s, ws.rnd.inter_round0);
        }
    }
    let rows_end = 4.min(h as i32 - i8 as i32 * 8 - 4);
    let cols_end = 4.min(w as i32 - j8 as i32 * 8 - 4);
    for i1 in -4..rows_end {
        let out = &mut pred[(i8 * 8 + (i1 + 4) as usize) * w..];
        for i2 in -4..cols_end {
            let f = &WARPED_FILTERS[offs(sy4 + gamma * i2 + delta * i1)];
            let mut s = 0;
            for i3 in 0..8 {
                s += f[i3] as i32 * inter[(i1 + i3 as i32 + 4) as usize][(i2 + 4) as usize];
            }
            out[j8 * 8 + (i2 + 4) as usize] = round2(s, ws.rnd.inter_round1);
        }
    }
}

/// `Div_Lut`.
pub(crate) const DIV_LUT: [i32; 257] = [
    16384, 16320, 16257, 16194, 16132, 16070, 16009, 15948, 15888, 15828, 15768, 15709,
    15650, 15592, 15534, 15477, 15420, 15364, 15308, 15252, 15197, 15142, 15087, 15033,
    14980, 14926, 14873, 14821, 14769, 14717, 14665, 14614, 14564, 14513, 14463, 14413,
    14364, 14315, 14266, 14218, 14170, 14122, 14075, 14028, 13981, 13935, 13888, 13843,
    13797, 13752, 13707, 13662, 13618, 13574, 13530, 13487, 13443, 13400, 13358, 13315,
    13273, 13231, 13190, 13148, 13107, 13066, 13026, 12985, 12945, 12906, 12866, 12827,
    12788, 12749, 12710, 12672, 12633, 12596, 12558, 12520, 12483, 12446, 12409, 12373,
    12336, 12300, 12264, 12228, 12193, 12157, 12122, 12087, 12053, 12018, 11984, 11950,
    11916, 11882, 11848, 11815, 11782, 11749, 11716, 11683, 11651, 11619, 11586, 11555,
    11523, 11491, 11460, 11429, 11398, 11367, 11336, 11305, 11275, 11245, 11215, 11185,
    11155, 11125, 11096, 11067, 11038, 11009, 10980, 10951, 10923, 10894, 10866, 10838,
    10810, 10782, 10755, 10727, 10700, 10673, 10645, 10618, 10592, 10565, 10538, 10512,
    10486, 10460, 10434, 10408, 10382, 10356, 10331, 10305, 10280, 10255, 10230, 10205,
    10180, 10156, 10131, 10107, 10082, 10058, 10034, 10010, 9986, 9963, 9939, 9916,
    9892, 9869, 9846, 9823, 9800, 9777, 9754, 9732, 9709, 9687, 9664, 9642,
    9620, 9598, 9576, 9554, 9533, 9511, 9489, 9468, 9447, 9425, 9404, 9383,
    9362, 9341, 9321, 9300, 9279, 9259, 9239, 9218, 9198, 9178, 9158, 9138,
    9118, 9098, 9079, 9059, 9039, 9020, 9001, 8981, 8962, 8943, 8924, 8905,
    8886, 8867, 8849, 8830, 8812, 8793, 8775, 8756, 8738, 8720, 8702, 8684,
    8666, 8648, 8630, 8613, 8595, 8577, 8560, 8542, 8525, 8508, 8490, 8473,
    8456, 8439, 8422, 8405, 8389, 8372, 8355, 8339, 8322, 8306, 8289, 8273,
    8257, 8240, 8224, 8208, 8192,
];

/// `Warped_Filters`: 8-tap kernels by 1/64 sample position, over three samples.
pub(crate) const WARPED_FILTERS: [[i16; 8]; 193] = [
    [0, 0, 127, 1, 0, 0, 0, 0],
    [0, -1, 127, 2, 0, 0, 0, 0],
    [1, -3, 127, 4, -1, 0, 0, 0],
    [1, -4, 126, 6, -2, 1, 0, 0],
    [1, -5, 126, 8, -3, 1, 0, 0],
    [1, -6, 125, 11, -4, 1, 0, 0],
    [1, -7, 124, 13, -4, 1, 0, 0],
    [2, -8, 123, 15, -5, 1, 0, 0],
    [2, -9, 122, 18, -6, 1, 0, 0],
    [2, -10, 121, 20, -6, 1, 0, 0],
    [2, -11, 120, 22, -7, 2, 0, 0],
    [2, -12, 119, 25, -8, 2, 0, 0],
    [3, -13, 117, 27, -8, 2, 0, 0],
    [3, -13, 116, 29, -9, 2, 0, 0],
    [3, -14, 114, 32, -10, 3, 0, 0],
    [3, -15, 113, 35, -10, 2, 0, 0],
    [3, -15, 111, 37, -11, 3, 0, 0],
    [3, -16, 109, 40, -11, 3, 0, 0],
    [3, -16, 108, 42, -12, 3, 0, 0],
    [4, -17, 106, 45, -13, 3, 0, 0],
    [4, -17, 104, 47, -13, 3, 0, 0],
    [4, -17, 102, 50, -14, 3, 0, 0],
    [4, -17, 100, 52, -14, 3, 0, 0],
    [4, -18, 98, 55, -15, 4, 0, 0],
    [4, -18, 96, 58, -15, 3, 0, 0],
    [4, -18, 94, 60, -16, 4, 0, 0],
    [4, -18, 91, 63, -16, 4, 0, 0],
    [4, -18, 89, 65, -16, 4, 0, 0],
    [4, -18, 87, 68, -17, 4, 0, 0],
    [4, -18, 85, 70, -17, 4, 0, 0],
    [4, -18, 82, 73, -17, 4, 0, 0],
    [4, -18, 80, 75, -17, 4, 0, 0],
    [4, -18, 78, 78, -18, 4, 0, 0],
    [4, -17, 75, 80, -18, 4, 0, 0],
    [4, -17, 73, 82, -18, 4, 0, 0],
    [4, -17, 70, 85, -18, 4, 0, 0],
    [4, -17, 68, 87, -18, 4, 0, 0],
    [4, -16, 65, 89, -18, 4, 0, 0],
    [4, -16, 63, 91, -18, 4, 0, 0],
    [4, -16, 60, 94, -18, 4, 0, 0],
    [3, -15, 58, 96, -18, 4, 0, 0],
    [4, -15, 55, 98, -18, 4, 0, 0],
    [3, -14, 52, 100, -17, 4, 0, 0],
    [3, -14, 50, 102, -17, 4, 0, 0],
    [3, -13, 47, 104, -17, 4, 0, 0],
    [3, -13, 45, 106, -17, 4, 0, 0],
    [3, -12, 42, 108, -16, 3, 0, 0],
    [3, -11, 40, 109, -16, 3, 0, 0],
    [3, -11, 37, 111, -15, 3, 0, 0],
    [2, -10, 35, 113, -15, 3, 0, 0],
    [3, -10, 32, 114, -14, 3, 0, 0],
    [2, -9, 29, 116, -13, 3, 0, 0],
    [2, -8, 27, 117, -13, 3, 0, 0],
    [2, -8, 25, 119, -12, 2, 0, 0],
    [2, -7, 22, 120, -11, 2, 0, 0],
    [1, -6, 20, 121, -10, 2, 0, 0],
    [1, -6, 18, 122, -9, 2, 0, 0],
    [1, -5, 15, 123, -8, 2, 0, 0],
    [1, -4, 13, 124, -7, 1, 0, 0],
    [1, -4, 11, 125, -6, 1, 0, 0],
    [1, -3, 8, 126, -5, 1, 0, 0],
    [1, -2, 6, 126, -4, 1, 0, 0],
    [0, -1, 4, 127, -3, 1, 0, 0],
    [0, 0, 2, 127, -1, 0, 0, 0],
    [0, 0, 0, 127, 1, 0, 0, 0],
    [0, 0, -1, 127, 2, 0, 0, 0],
    [0, 1, -3, 127, 4, -2, 1, 0],
    [0, 1, -5, 127, 6, -2, 1, 0],
    [0, 2, -6, 126, 8, -3, 1, 0],
    [-1, 2, -7, 126, 11, -4, 2, -1],
    [-1, 3, -8, 125, 13, -5, 2, -1],
    [-1, 3, -10, 124, 16, -6, 3, -1],
    [-1, 4, -11, 123, 18, -7, 3, -1],
    [-1, 4, -12, 122, 20, -7, 3, -1],
    [-1, 4, -13, 121, 23, -8, 3, -1],
    [-2, 5, -14, 120, 25, -9, 4, -1],
    [-1, 5, -15, 119, 27, -10, 4, -1],
    [-1, 5, -16, 118, 30, -11, 4, -1],
    [-2, 6, -17, 116, 33, -12, 5, -1],
    [-2, 6, -17, 114, 35, -12, 5, -1],
    [-2, 6, -18, 113, 38, -13, 5, -1],
    [-2, 7, -19, 111, 41, -14, 6, -2],
    [-2, 7, -19, 110, 43, -15, 6, -2],
    [-2, 7, -20, 108, 46, -15, 6, -2],
    [-2, 7, -20, 106, 49, -16, 6, -2],
    [-2, 7, -21, 104, 51, -16, 7, -2],
    [-2, 7, -21, 102, 54, -17, 7, -2],
    [-2, 8, -21, 100, 56, -18, 7, -2],
    [-2, 8, -22, 98, 59, -18, 7, -2],
    [-2, 8, -22, 96, 62, -19, 7, -2],
    [-2, 8, -22, 94, 64, -19, 7, -2],
    [-2, 8, -22, 91, 67, -20, 8, -2],
    [-2, 8, -22, 89, 69, -20, 8, -2],
    [-2, 8, -22, 87, 72, -21, 8, -2],
    [-2, 8, -21, 84, 74, -21, 8, -2],
    [-2, 8, -22, 82, 77, -21, 8, -2],
    [-2, 8, -21, 79, 79, -21, 8, -2],
    [-2, 8, -21, 77, 82, -22, 8, -2],
    [-2, 8, -21, 74, 84, -21, 8, -2],
    [-2, 8, -21, 72, 87, -22, 8, -2],
    [-2, 8, -20, 69, 89, -22, 8, -2],
    [-2, 8, -20, 67, 91, -22, 8, -2],
    [-2, 7, -19, 64, 94, -22, 8, -2],
    [-2, 7, -19, 62, 96, -22, 8, -2],
    [-2, 7, -18, 59, 98, -22, 8, -2],
    [-2, 7, -18, 56, 100, -21, 8, -2],
    [-2, 7, -17, 54, 102, -21, 7, -2],
    [-2, 7, -16, 51, 104, -21, 7, -2],
    [-2, 6, -16, 49, 106, -20, 7, -2],
    [-2, 6, -15, 46, 108, -20, 7, -2],
    [-2, 6, -15, 43, 110, -19, 7, -2],
    [-2, 6, -14, 41, 111, -19, 7, -2],
    [-1, 5, -13, 38, 113, -18, 6, -2],
    [-1, 5, -12, 35, 114, -17, 6, -2],
    [-1, 5, -12, 33, 116, -17, 6, -2],
    [-1, 4, -11, 30, 118, -16, 5, -1],
    [-1, 4, -10, 27, 119, -15, 5, -1],
    [-1, 4, -9, 25, 120, -14, 5, -2],
    [-1, 3, -8, 23, 121, -13, 4, -1],
    [-1, 3, -7, 20, 122, -12, 4, -1],
    [-1, 3, -7, 18, 123, -11, 4, -1],
    [-1, 3, -6, 16, 124, -10, 3, -1],
    [-1, 2, -5, 13, 125, -8, 3, -1],
    [-1, 2, -4, 11, 126, -7, 2, -1],
    [0, 1, -3, 8, 126, -6, 2, 0],
    [0, 1, -2, 6, 127, -5, 1, 0],
    [0, 1, -2, 4, 127, -3, 1, 0],
    [0, 0, 0, 2, 127, -1, 0, 0],
    [0, 0, 0, 1, 127, 0, 0, 0],
    [0, 0, 0, -1, 127, 2, 0, 0],
    [0, 0, 1, -3, 127, 4, -1, 0],
    [0, 0, 1, -4, 126, 6, -2, 1],
    [0, 0, 1, -5, 126, 8, -3, 1],
    [0, 0, 1, -6, 125, 11, -4, 1],
    [0, 0, 1, -7, 124, 13, -4, 1],
    [0, 0, 2, -8, 123, 15, -5, 1],
    [0, 0, 2, -9, 122, 18, -6, 1],
    [0, 0, 2, -10, 121, 20, -6, 1],
    [0, 0, 2, -11, 120, 22, -7, 2],
    [0, 0, 2, -12, 119, 25, -8, 2],
    [0, 0, 3, -13, 117, 27, -8, 2],
    [0, 0, 3, -13, 116, 29, -9, 2],
    [0, 0, 3, -14, 114, 32, -10, 3],
    [0, 0, 3, -15, 113, 35, -10, 2],
    [0, 0, 3, -15, 111, 37, -11, 3],
    [0, 0, 3, -16, 109, 40, -11, 3],
    [0, 0, 3, -16, 108, 42, -12, 3],
    [0, 0, 4, -17, 106, 45, -13, 3],
    [0, 0, 4, -17, 104, 47, -13, 3],
    [0, 0, 4, -17, 102, 50, -14, 3],
    [0, 0, 4, -17, 100, 52, -14, 3],
    [0, 0, 4, -18, 98, 55, -15, 4],
    [0, 0, 4, -18, 96, 58, -15, 3],
    [0, 0, 4, -18, 94, 60, -16, 4],
    [0, 0, 4, -18, 91, 63, -16, 4],
    [0, 0, 4, -18, 89, 65, -16, 4],
    [0, 0, 4, -18, 87, 68, -17, 4],
    [0, 0, 4, -18, 85, 70, -17, 4],
    [0, 0, 4, -18, 82, 73, -17, 4],
    [0, 0, 4, -18, 80, 75, -17, 4],
    [0, 0, 4, -18, 78, 78, -18, 4],
    [0, 0, 4, -17, 75, 80, -18, 4],
    [0, 0, 4, -17, 73, 82, -18, 4],
    [0, 0, 4, -17, 70, 85, -18, 4],
    [0, 0, 4, -17, 68, 87, -18, 4],
    [0, 0, 4, -16, 65, 89, -18, 4],
    [0, 0, 4, -16, 63, 91, -18, 4],
    [0, 0, 4, -16, 60, 94, -18, 4],
    [0, 0, 3, -15, 58, 96, -18, 4],
    [0, 0, 4, -15, 55, 98, -18, 4],
    [0, 0, 3, -14, 52, 100, -17, 4],
    [0, 0, 3, -14, 50, 102, -17, 4],
    [0, 0, 3, -13, 47, 104, -17, 4],
    [0, 0, 3, -13, 45, 106, -17, 4],
    [0, 0, 3, -12, 42, 108, -16, 3],
    [0, 0, 3, -11, 40, 109, -16, 3],
    [0, 0, 3, -11, 37, 111, -15, 3],
    [0, 0, 2, -10, 35, 113, -15, 3],
    [0, 0, 3, -10, 32, 114, -14, 3],
    [0, 0, 2, -9, 29, 116, -13, 3],
    [0, 0, 2, -8, 27, 117, -13, 3],
    [0, 0, 2, -8, 25, 119, -12, 2],
    [0, 0, 2, -7, 22, 120, -11, 2],
    [0, 0, 1, -6, 20, 121, -10, 2],
    [0, 0, 1, -6, 18, 122, -9, 2],
    [0, 0, 1, -5, 15, 123, -8, 2],
    [0, 0, 1, -4, 13, 124, -7, 1],
    [0, 0, 1, -4, 11, 125, -6, 1],
    [0, 0, 1, -3, 8, 126, -5, 1],
    [0, 0, 1, -2, 6, 126, -4, 1],
    [0, 0, 0, -1, 4, 127, -3, 1],
    [0, 0, 0, 0, 2, 127, -1, 0],
    [0, 0, 0, 0, 2, 127, -1, 0],
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::av1dec::inter::rounding_variables;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn range(&mut self, lo: i32, hi: i32) -> i32 {
            lo + (self.next() % (hi - lo + 1) as u32) as i32
        }
    }

    #[test]
    fn resolve_divisor_values() {
        assert_eq!(resolve_divisor(1 << 16), (30, 16384));
        // 3 = 2 * (1 + 128 / 256): Div_Lut[128] = 2^14 * 2 / 3.
        assert_eq!(resolve_divisor(3), (15, 10923));
        assert_eq!(resolve_divisor(-3), (15, -10923));
        // 66536 = 2^16 + 1000: f = Round2(1000, 8) = 4.
        assert_eq!(resolve_divisor(66536), (30, 16132));
        // Close to a division for a spread of values.
        for d in [5i128, 77, 1000, 65535, 123_456_789, -98_765] {
            let (sh, f) = resolve_divisor(d);
            let q = ((1i128 << 40) * f) >> sh;
            let exact = (1i128 << 40) / d;
            assert!((q - exact).abs() <= exact.abs() / 200, "{d}");
        }
    }

    #[test]
    fn setup_shear_values() {
        let (valid, s) = setup_shear(&[0, 0, 1 << 16, 0, 0, 1 << 16]);
        assert!(valid);
        assert_eq!(s, Shear::default());
        // Worked out from 7.11.3.6.
        let (valid, s) = setup_shear(&[0, 0, 66536, 500, -300, 65336]);
        assert!(valid);
        assert_eq!(s, Shear { alpha: 1024, beta: 512, gamma: -320, delta: -192 });
        // Too much shear.
        let (valid, _) = setup_shear(&[0, 0, 65536 + 8000, 8000, 0, 65536]);
        assert!(!valid);
    }

    #[test]
    fn estimation_finds_an_affine_motion() {
        // dst = A * src + t, in luma samples.
        let a = [[1.02f64, 0.01], [-0.015, 0.99]];
        let t = [3.25f64, -1.5];
        let motion = |x: f64, y: f64| {
            let dx = a[0][0] * x + a[0][1] * y + t[0] - x;
            let dy = a[1][0] * x + a[1][1] * y + t[1] - y;
            ((dy * 8.0).round() as i32, (dx * 8.0).round() as i32)
        };
        // A 16x16 block at (32, 32) and neighbours' centres around it.
        let (mi_row, mi_col) = (8, 8);
        let mid = 32.0 + 8.0 - 1.0;
        let (mvr, mvc) = motion(mid, mid);
        let mut cands = vec![];
        for (cy, cx) in [(27, 39), (39, 27), (27, 27), (27, 55), (35, 27), (43, 27), (27, 47), (27, 31)] {
            let (r, c) = motion(cx as f64, cy as f64);
            cands.push([cy * 8, cx * 8, cy * 8 + r, cx * 8 + c]);
        }
        let p = warp_estimation(&cands, mi_row, mi_col, BLOCK_16X16, Mv::new(mvr, mvc)).unwrap();
        let one = 65536.0;
        let close = |v: i32, want: f64, tol: f64| (v as f64 - want).abs() <= tol;
        assert!(close(p[2], a[0][0] * one, 400.0), "{p:?}");
        assert!(close(p[3], a[0][1] * one, 400.0), "{p:?}");
        assert!(close(p[4], a[1][0] * one, 400.0), "{p:?}");
        assert!(close(p[5], a[1][1] * one, 400.0), "{p:?}");
        // The block centre moves by its motion vector.
        let dx = (p[2] as f64 * mid + p[3] as f64 * mid + p[0] as f64) / one;
        let dy = (p[4] as f64 * mid + p[5] as f64 * mid + p[1] as f64) / one;
        assert!((dx - (mid + mvc as f64 / 8.0)).abs() < 0.01 && (dy - (mid + mvr as f64 / 8.0)).abs() < 0.01);
        // No spread: no model.
        assert!(warp_estimation(&[], mi_row, mi_col, BLOCK_16X16, Mv::ZERO).is_none());
    }

    /// 7.11.3.5 as written, each sample read clamped.
    #[allow(clippy::too_many_arguments)]
    fn spec_warp(
        r: &Plane<u16>,
        lx: i64,
        ly: i64,
        ws: &WarpSetup<'_>,
        x: usize,
        y: usize,
        i8: usize,
        j8: usize,
        w: usize,
        h: usize,
        pred: &mut [i32],
    ) {
        let p = ws.params;
        let src_x = ((x + j8 * 8 + 4) << ws.sub_x) as i64;
        let src_y = ((y + i8 * 8 + 4) << ws.sub_y) as i64;
        let dst_x = p[2] as i64 * src_x + p[3] as i64 * src_y + p[0] as i64;
        let dst_y = p[4] as i64 * src_x + p[5] as i64 * src_y + p[1] as i64;
        let (valid, sh) = setup_shear(p);
        assert!(valid);
        let x4 = dst_x >> ws.sub_x;
        let y4 = dst_y >> ws.sub_y;
        let ix4 = x4 >> 16;
        let sx4 = (x4 & 0xffff) as i32;
        let iy4 = y4 >> 16;
        let sy4 = (y4 & 0xffff) as i32;
        let mut inter = [[0i32; 8]; 15];
        for i1 in -7i32..8 {
            for i2 in -4i32..4 {
                let sx = sx4 + sh.alpha * i2 + sh.beta * i1;
                let offs = (round2(sx, 10) + 64) as usize;
                let mut s = 0;
                for i3 in 0..8 {
                    let ry = (iy4 + i1 as i64).clamp(0, ly) as usize;
                    let rx = (ix4 + i2 as i64 - 3 + i3 as i64).clamp(0, lx) as usize;
                    s += WARPED_FILTERS[offs][i3] as i32 * r.at(rx, ry) as i32;
                }
                inter[(i1 + 7) as usize][(i2 + 4) as usize] = round2(s, ws.rnd.inter_round0);
            }
        }
        for i1 in -4i32..4.min(h as i32 - i8 as i32 * 8 - 4) {
            for i2 in -4i32..4.min(w as i32 - j8 as i32 * 8 - 4) {
                let sy = sy4 + sh.gamma * i2 + sh.delta * i1;
                let offs = (round2(sy, 10) + 64) as usize;
                let mut s = 0;
                for i3 in 0..8 {
                    s += WARPED_FILTERS[offs][i3] as i32 * inter[(i1 + i3 as i32 + 4) as usize][(i2 + 4) as usize];
                }
                pred[(i8 * 8 + (i1 + 4) as usize) * w + j8 * 8 + (i2 + 4) as usize] = round2(s, ws.rnd.inter_round1);
            }
        }
    }

    #[test]
    fn block_warp_matches_spec() {
        let mut rng = Rng(3);
        let mut plane = Plane::<u16>::new(48, 40);
        for v in plane.data.iter_mut() {
            *v = (rng.next() % 1024) as u16;
        }
        let (lx, ly) = (45, 37);
        let src = RefSrc { plane: RefPlane::new(&plane), last_x: lx, last_y: ly };
        let mut n = 0;
        while n < 300 {
            let params = [
                rng.range(-60 << 16, 60 << 16),
                rng.range(-50 << 16, 50 << 16),
                65536 + rng.range(-4000, 4000),
                rng.range(-4000, 4000),
                rng.range(-4000, 4000),
                65536 + rng.range(-4000, 4000),
            ];
            let (valid, shear) = setup_shear(&params);
            if !valid {
                continue;
            }
            n += 1;
            let (sub_x, sub_y) = if rng.next().is_multiple_of(2) { (0, 0) } else { (1, 1) };
            let rnd = rounding_variables(rng.next().is_multiple_of(2), 10);
            let ws = WarpSetup { params: &params, shear, sub_x, sub_y, rnd };
            let w = 8 << rng.range(0, 2);
            let h = 8 << rng.range(0, 2);
            let (x, y) = (rng.range(0, 40) as usize, rng.range(0, 30) as usize);
            let mut got = vec![0; w * h];
            let mut want = vec![0; w * h];
            for i8 in 0..h / 8 {
                for j8 in 0..w / 8 {
                    block_warp(&ws, &src, x, y, i8, j8, w, h, &mut got);
                    spec_warp(&plane, lx as i64, ly as i64, &ws, x, y, i8, j8, w, h, &mut want);
                }
            }
            assert_eq!(got, want);
        }
    }
}
