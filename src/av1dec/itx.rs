//! Inverse transforms (spec 7.13) and the adding of their output to the
//! prediction: steps 2 and 3 of the reconstruct process (7.12.3).
//!
//! The 1D transforms are written once over [`Lane`]: a plain `i32` (with
//! 64-bit products, exact at every bit depth) and, on x86_64, eight `i32`
//! lanes of an AVX2 register, used up to 10 bits where no product or sum
//! leaves 32 bits.

#![allow(dead_code)]
#![allow(clippy::needless_range_loop)]

use super::common::*;

/// `Cos128_Lookup`.
const COS128_LOOKUP: [i32; 65] = [
    4096, 4095, 4091, 4085, 4076, 4065, 4052, 4036, 4017, 3996, 3973, 3948, 3920, 3889, 3857, 3822, 3784, 3745, 3703,
    3659, 3612, 3564, 3513, 3461, 3406, 3349, 3290, 3229, 3166, 3102, 3035, 2967, 2896, 2824, 2751, 2675, 2598, 2520,
    2440, 2359, 2276, 2191, 2106, 2019, 1931, 1842, 1751, 1660, 1567, 1474, 1380, 1285, 1189, 1092, 995, 897, 799, 700,
    601, 501, 401, 301, 201, 101, 0,
];

const fn cos128(angle: usize) -> i32 {
    let a = angle & 255;
    if a <= 64 {
        COS128_LOOKUP[a]
    } else if a <= 128 {
        -COS128_LOOKUP[128 - a]
    } else if a <= 192 {
        -COS128_LOOKUP[a - 128]
    } else {
        COS128_LOOKUP[256 - a]
    }
}

const fn sin128(angle: usize) -> i32 {
    cos128(angle.wrapping_sub(64))
}

const fn brev(num_bits: u32, x: usize) -> usize {
    let mut t = 0;
    let mut i = 0;
    while i < num_bits {
        t |= ((x >> i) & 1) << (num_bits - 1 - i);
        i += 1;
    }
    t
}

const SINPI_1_9: i32 = 1321;
const SINPI_2_9: i32 = 2482;
const SINPI_3_9: i32 = 3344;
const SINPI_4_9: i32 = 3803;

/// `Transform_Row_Shift`.
pub(crate) const TRANSFORM_ROW_SHIFT: [u32; TX_SIZES_ALL] = [0, 1, 2, 2, 2, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2];

// Kinds of 1D transform.
const K_DCT: u8 = 0;
pub(crate) const K_ADST: u8 = 1;
pub(crate) const K_IDTX: u8 = 2;

/// The row (horizontal) and column (vertical) 1D transforms of a tx type.
pub(crate) fn kinds(tx_type: u8) -> (u8, u8) {
    let row = match tx_type {
        DCT_DCT | ADST_DCT | FLIPADST_DCT | H_DCT => K_DCT,
        DCT_ADST | ADST_ADST | DCT_FLIPADST | FLIPADST_FLIPADST | ADST_FLIPADST | FLIPADST_ADST | H_ADST
        | H_FLIPADST => K_ADST,
        _ => K_IDTX,
    };
    let col = match tx_type {
        DCT_DCT | DCT_ADST | DCT_FLIPADST | V_DCT => K_DCT,
        ADST_DCT | ADST_ADST | FLIPADST_DCT | FLIPADST_FLIPADST | ADST_FLIPADST | FLIPADST_ADST | V_ADST
        | V_FLIPADST => K_ADST,
        _ => K_IDTX,
    };
    (row, col)
}

/// `flipUD` and `flipLR` of a tx type.
fn flips(tx_type: u8) -> (bool, bool) {
    let ud = matches!(tx_type, FLIPADST_DCT | FLIPADST_ADST | V_FLIPADST | FLIPADST_FLIPADST);
    let lr = matches!(tx_type, DCT_FLIPADST | ADST_FLIPADST | H_FLIPADST | FLIPADST_FLIPADST);
    (ud, lr)
}

/// Bounds of a signed integer of `r` bits, as lanes.
#[derive(Clone, Copy)]
struct Clamp<L> {
    lo: L,
    hi: L,
}

impl<L: Lane> Clamp<L> {
    #[inline(always)]
    fn bits(r: u32) -> Self {
        Self { lo: L::splat(-(1 << (r - 1))), hi: L::splat((1 << (r - 1)) - 1) }
    }
}

/// What the 1D transforms compute on: one value or several side by side.
trait Lane: Copy {
    /// Products of a lane by a constant, before `Round2( x, 12 )`.
    type W: Copy;
    fn splat(v: i32) -> Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn neg(self) -> Self;
    fn clip(self, c: Clamp<Self>) -> Self;
    fn mul(self, c: i32) -> Self::W;
    fn wadd(a: Self::W, b: Self::W) -> Self::W;
    fn wsub(a: Self::W, b: Self::W) -> Self::W;
    /// `Round2( x, 12 )`.
    fn round12(a: Self::W) -> Self;
    /// `Round2( x, n )`, `n` < 31.
    fn round2(self, n: u32) -> Self;
}

impl Lane for i32 {
    type W = i64;
    #[inline(always)]
    fn splat(v: i32) -> Self {
        v
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        self.wrapping_add(o)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        self.wrapping_sub(o)
    }
    #[inline(always)]
    fn neg(self) -> Self {
        self.wrapping_neg()
    }
    #[inline(always)]
    fn clip(self, c: Clamp<Self>) -> Self {
        self.max(c.lo).min(c.hi)
    }
    #[inline(always)]
    fn mul(self, c: i32) -> i64 {
        self as i64 * c as i64
    }
    #[inline(always)]
    fn wadd(a: i64, b: i64) -> i64 {
        a + b
    }
    #[inline(always)]
    fn wsub(a: i64, b: i64) -> i64 {
        a - b
    }
    #[inline(always)]
    fn round12(a: i64) -> Self {
        ((a + 2048) >> 12) as i32
    }
    #[inline(always)]
    fn round2(self, n: u32) -> Self {
        if n == 0 { self } else { self.wrapping_add(1 << (n - 1)) >> n }
    }
}

/// `B( a, b, angle, flip, r )`.
#[inline(always)]
fn bf<L: Lane, const N: usize>(t: &mut [L; N], a: usize, b: usize, angle: usize, flip: bool) {
    let c = cos128(angle);
    let s = sin128(angle);
    let (ta, tb) = (t[a], t[b]);
    // When |cos| equals |sin| one product per output is enough: same result.
    let (x, y) = if c == s {
        (ta.sub(tb).mul(c), ta.add(tb).mul(c))
    } else if c == -s {
        (ta.add(tb).mul(c), tb.sub(ta).mul(c))
    } else {
        (L::wsub(ta.mul(c), tb.mul(s)), L::wadd(ta.mul(s), tb.mul(c)))
    };
    let (x, y) = (L::round12(x), L::round12(y));
    if flip {
        t[a] = y;
        t[b] = x;
    } else {
        t[a] = x;
        t[b] = y;
    }
}

/// `H( a, b, flip, r )`.
#[inline(always)]
fn hd<L: Lane, const N: usize>(t: &mut [L; N], a: usize, b: usize, flip: bool, cl: Clamp<L>) {
    let (a, b) = if flip { (b, a) } else { (a, b) };
    let (x, y) = (t[a], t[b]);
    t[a] = x.add(y).clip(cl);
    t[b] = x.sub(y).clip(cl);
}

/// Inverse DCT process of `N` = 4..64 values, the permutation included.
#[inline(always)]
fn idct<L: Lane, const N: usize>(t: &mut [L; N], cl: Clamp<L>) {
    let n = N.trailing_zeros();
    let c = *t;
    for i in 0..N {
        t[i] = c[brev(n, i)];
    }
    if N == 64 {
        for i in 0..16 {
            bf(t, 32 + i, 63 - i, 63 - 4 * brev(4, i), false);
        }
    }
    if N >= 32 {
        for i in 0..8 {
            bf(t, 16 + i, 31 - i, 6 + (brev(3, 7 - i) << 3), false);
        }
    }
    if N == 64 {
        for i in 0..16 {
            hd(t, 32 + i * 2, 33 + i * 2, i & 1 != 0, cl);
        }
    }
    if N >= 16 {
        for i in 0..4 {
            bf(t, 8 + i, 15 - i, 12 + (brev(2, 3 - i) << 4), false);
        }
    }
    if N >= 32 {
        for i in 0..8 {
            hd(t, 16 + 2 * i, 17 + 2 * i, i & 1 != 0, cl);
        }
    }
    if N == 64 {
        for i in 0..4 {
            for j in 0..2 {
                bf(t, 62 - i * 4 - j, 33 + i * 4 + j, 60 - 16 * brev(2, i) + 64 * j, true);
            }
        }
    }
    if N >= 8 {
        for i in 0..2 {
            bf(t, 4 + i, 7 - i, 56 - 32 * i, false);
        }
    }
    if N >= 16 {
        for i in 0..4 {
            hd(t, 8 + 2 * i, 9 + 2 * i, i & 1 != 0, cl);
        }
    }
    if N >= 32 {
        for i in 0..2 {
            for j in 0..2 {
                bf(t, 30 - 4 * i - j, 17 + 4 * i + j, 24 + (j << 6) + ((1 - i) << 5), true);
            }
        }
    }
    if N == 64 {
        for i in 0..8 {
            for j in 0..2 {
                hd(t, 32 + i * 4 + j, 35 + i * 4 - j, i & 1 != 0, cl);
            }
        }
    }
    for i in 0..2 {
        bf(t, 2 * i, 2 * i + 1, 32 + 16 * i, i == 0);
    }
    if N >= 8 {
        for i in 0..2 {
            hd(t, 4 + 2 * i, 5 + 2 * i, i != 0, cl);
        }
    }
    if N >= 16 {
        for i in 0..2 {
            bf(t, 14 - i, 9 + i, 48 + 64 * i, true);
        }
    }
    if N >= 32 {
        for i in 0..4 {
            for j in 0..2 {
                hd(t, 16 + 4 * i + j, 19 + 4 * i - j, i & 1 != 0, cl);
            }
        }
    }
    if N == 64 {
        for i in 0..2 {
            for j in 0..4 {
                bf(t, 61 - i * 8 - j, 34 + i * 8 + j, 56 - i * 32 + (j >> 1) * 64, true);
            }
        }
    }
    for i in 0..2 {
        hd(t, i, 3 - i, false, cl);
    }
    if N >= 8 {
        bf(t, 6, 5, 32, true);
    }
    if N >= 16 {
        for i in 0..2 {
            for j in 0..2 {
                hd(t, 8 + 4 * i + j, 11 + 4 * i - j, i != 0, cl);
            }
        }
    }
    if N >= 32 {
        for i in 0..4 {
            bf(t, 29 - i, 18 + i, 48 + (i >> 1) * 64, true);
        }
    }
    if N == 64 {
        for i in 0..4 {
            for j in 0..4 {
                hd(t, 32 + 8 * i + j, 39 + 8 * i - j, i & 1 != 0, cl);
            }
        }
    }
    if N >= 8 {
        for i in 0..4 {
            hd(t, i, 7 - i, false, cl);
        }
    }
    if N >= 16 {
        for i in 0..2 {
            bf(t, 13 - i, 10 + i, 32, true);
        }
    }
    if N >= 32 {
        for i in 0..2 {
            for j in 0..4 {
                hd(t, 16 + i * 8 + j, 23 + i * 8 - j, i != 0, cl);
            }
        }
    }
    if N == 64 {
        for i in 0..8 {
            bf(t, 59 - i, 36 + i, if i < 4 { 48 } else { 112 }, true);
        }
    }
    if N >= 16 {
        for i in 0..8 {
            hd(t, i, 15 - i, false, cl);
        }
    }
    if N >= 32 {
        for i in 0..4 {
            bf(t, 27 - i, 20 + i, 32, true);
        }
    }
    if N == 64 {
        for i in 0..8 {
            hd(t, 32 + i, 47 - i, false, cl);
            hd(t, 48 + i, 63 - i, true, cl);
        }
    }
    if N >= 32 {
        for i in 0..16 {
            hd(t, i, 31 - i, false, cl);
        }
    }
    if N == 64 {
        for i in 0..8 {
            bf(t, 55 - i, 40 + i, 32, true);
        }
        for i in 0..32 {
            hd(t, i, 63 - i, false, cl);
        }
    }
}

/// Inverse ADST4 process.
#[inline(always)]
fn iadst4<L: Lane, const N: usize>(t: &mut [L; N]) {
    let s0 = t[0].mul(SINPI_1_9);
    let s1 = t[0].mul(SINPI_2_9);
    let s2 = t[1].mul(SINPI_3_9);
    let s3 = t[2].mul(SINPI_4_9);
    let s4 = t[2].mul(SINPI_1_9);
    let s5 = t[3].mul(SINPI_2_9);
    let s6 = t[3].mul(SINPI_4_9);
    let a7 = t[0].sub(t[2]);
    let b7 = a7.add(t[3]);
    let s0 = L::wadd(s0, s3);
    let s1 = L::wsub(s1, s4);
    let s3 = s2;
    let s2 = b7.mul(SINPI_3_9);
    let s0 = L::wadd(s0, s5);
    let s1 = L::wsub(s1, s6);
    let x0 = L::wadd(s0, s3);
    let x1 = L::wadd(s1, s3);
    let x2 = s2;
    let x3 = L::wsub(L::wadd(s0, s1), s3);
    t[0] = L::round12(x0);
    t[1] = L::round12(x1);
    t[2] = L::round12(x2);
    t[3] = L::round12(x3);
}

/// Inverse ADST input array permutation process.
#[inline(always)]
fn iadst_in<L: Lane, const N: usize>(t: &mut [L; N]) {
    let c = *t;
    for i in 0..N {
        t[i] = c[if i & 1 != 0 { i - 1 } else { N - i - 1 }];
    }
}

/// Inverse ADST output array permutation process.
#[inline(always)]
fn iadst_out<L: Lane, const N: usize>(t: &mut [L; N]) {
    let n = N.trailing_zeros();
    let c = *t;
    for i in 0..N {
        let a = (i >> 3) & 1;
        let b = ((i >> 2) & 1) ^ ((i >> 3) & 1);
        let cc = ((i >> 1) & 1) ^ ((i >> 2) & 1);
        let d = (i & 1) ^ ((i >> 1) & 1);
        let idx = ((d << 3) | (cc << 2) | (b << 1) | a) >> (4 - n);
        t[i] = if i & 1 != 0 { c[idx].neg() } else { c[idx] };
    }
}

/// Inverse ADST8 process.
#[inline(always)]
fn iadst8<L: Lane, const N: usize>(t: &mut [L; N], cl: Clamp<L>) {
    iadst_in(t);
    for i in 0..4 {
        bf(t, 2 * i, 2 * i + 1, 60 - 16 * i, true);
    }
    for i in 0..4 {
        hd(t, i, 4 + i, false, cl);
    }
    for i in 0..2 {
        bf(t, 4 + 3 * i, 5 + i, 48 - 32 * i, true);
    }
    for i in 0..2 {
        for j in 0..2 {
            hd(t, 4 * j + i, 2 + 4 * j + i, false, cl);
        }
    }
    for i in 0..2 {
        bf(t, 2 + 4 * i, 3 + 4 * i, 32, true);
    }
    iadst_out(t);
}

/// Inverse ADST16 process.
#[inline(always)]
fn iadst16<L: Lane, const N: usize>(t: &mut [L; N], cl: Clamp<L>) {
    iadst_in(t);
    for i in 0..8 {
        bf(t, 2 * i, 2 * i + 1, 62 - 8 * i, true);
    }
    for i in 0..8 {
        hd(t, i, 8 + i, false, cl);
    }
    for i in 0..2 {
        bf(t, 8 + 2 * i, 9 + 2 * i, 56 - 32 * i, true);
        bf(t, 13 + 2 * i, 12 + 2 * i, 8 + 32 * i, true);
    }
    for i in 0..4 {
        for j in 0..2 {
            hd(t, 8 * j + i, 4 + 8 * j + i, false, cl);
        }
    }
    for i in 0..2 {
        for j in 0..2 {
            bf(t, 4 + 8 * j + 3 * i, 5 + 8 * j + i, 48 - 32 * i, true);
        }
    }
    for i in 0..2 {
        for j in 0..4 {
            hd(t, 4 * j + i, 2 + 4 * j + i, false, cl);
        }
    }
    for i in 0..4 {
        bf(t, 2 + 4 * i, 3 + 4 * i, 32, true);
    }
    iadst_out(t);
}

/// Inverse identity transform process.
#[inline(always)]
fn iidentity<L: Lane, const N: usize>(t: &mut [L; N]) {
    for v in t.iter_mut() {
        *v = match N {
            4 => L::round12(v.mul(5793)),
            8 => v.add(*v),
            16 => L::round12(v.mul(11586)),
            _ => {
                let d = v.add(*v);
                d.add(d)
            }
        };
    }
}

/// The 1D transform of kind `kind` on `N` values. Kinds a size does not
/// have (which the syntax never gives) fall back to the DCT.
#[inline(always)]
fn tx1d<L: Lane, const N: usize>(kind: u8, t: &mut [L; N], cl: Clamp<L>) {
    match kind {
        K_ADST if N == 4 => iadst4(t),
        K_ADST if N == 8 => iadst8(t, cl),
        K_ADST if N == 16 => iadst16(t, cl),
        K_IDTX if N <= 32 => iidentity(t),
        _ => idct(t, cl),
    }
}

/// Inverse Walsh-Hadamard transform process.
#[inline(always)]
fn iwht(t: &mut [i32; 4], shift: u32) {
    let mut a = t[0] >> shift;
    let mut c = t[1] >> shift;
    let mut d = t[2] >> shift;
    let mut b = t[3] >> shift;
    a = a.wrapping_add(c);
    d = d.wrapping_sub(b);
    let e = a.wrapping_sub(d) >> 1;
    b = e.wrapping_sub(b);
    c = e.wrapping_sub(c);
    a = a.wrapping_sub(b);
    d = d.wrapping_add(c);
    *t = [a, b, c, d];
}


/// The 1D transform of `1 << n` values at the start of `t`.
#[inline]
fn tx1d_n<L: Lane>(kind: u8, n: u32, t: &mut [L; 64], cl: Clamp<L>) {
    fn part<L, const N: usize>(t: &mut [L; 64]) -> &mut [L; N] {
        t.first_chunk_mut::<N>().unwrap()
    }
    match n {
        2 => tx1d(kind, part::<L, 4>(t), cl),
        3 => tx1d(kind, part::<L, 8>(t), cl),
        4 => tx1d(kind, part::<L, 16>(t), cl),
        5 => tx1d(kind, part::<L, 32>(t), cl),
        _ => tx1d(kind, part::<L, 64>(t), cl),
    }
}

/// The 1D inverse transform of kind `kind` (`K_DCT`, `K_ADST`, `K_IDTX`) on
/// the first `1 << log2n` values of `t`, without clamping, for encoders
/// that build their forward transforms from it.
pub(crate) fn inverse_1d(kind: u8, log2n: u32, t: &mut [i32; 64]) {
    tx1d_n(kind, log2n, t, Clamp::bits(31));
}

/// Everything about a transform block the 2D process needs.
#[derive(Clone, Copy)]
struct Block {
    log2w: u32,
    log2h: u32,
    row_kind: u8,
    col_kind: u8,
    flip_ud: bool,
    flip_lr: bool,
    lossless: bool,
    /// Transform_Row_Shift, 0 when lossless.
    row_shift: u32,
    /// The 2896 scaling of 2:1 rectangles.
    rect: bool,
    bit_depth: u32,
    /// Rows of the input, from the top, that may hold nonzero values.
    rows: usize,
}

impl Block {
    fn new(tx_size: u8, tx_type: u8, lossless: bool, bit_depth: u32, rows: usize) -> Self {
        let tx = tx_size as usize;
        let log2w = TX_W_LOG2[tx] as u32;
        let log2h = TX_H_LOG2[tx] as u32;
        let (row_kind, col_kind) = kinds(tx_type);
        let (flip_ud, flip_lr) = flips(tx_type);
        Self {
            log2w,
            log2h,
            row_kind,
            col_kind,
            flip_ud,
            flip_lr,
            lossless,
            row_shift: if lossless { 0 } else { TRANSFORM_ROW_SHIFT[tx] },
            rect: log2w.abs_diff(log2h) == 1,
            bit_depth,
            rows,
        }
    }
}

/// Steps 2 and 3 of the reconstruct process: the 2D inverse transform of the
/// dequantized coefficients, then the residual added to the prediction in
/// `dst` at (`x`, `y`).
///
/// `coefs[i * tw + j]` holds `Dequant[ i ][ j ]` (tw, th = the transform's
/// width and height, at most 32), each within the range step 1 clips to,
/// +/- 2^(7 + bit_depth); the rest of `coefs[..tw * th]` is 0, and all of it
/// is 0 again on return. `eob` (>= 1) is the number of coefficients read in
/// scan order: no nonzero value lies in a row or column at or past it, which
/// holds for every scan of the specification. `tx_type` is `PlaneTxType`;
/// `lossless` means the 4x4 Walsh-Hadamard transform (`tx_size` is then
/// `TX_4X4`; with another size it is ignored). The block lies inside the
/// allocated plane and no other thread touches it meanwhile.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reconstruct<P: Pixel>(
    dst: &PlaneMut<P>,
    x: usize,
    y: usize,
    coefs: &mut [i32],
    tx_size: u8,
    tx_type: u8,
    lossless: bool,
    bit_depth: u32,
    eob: usize,
) {
    let lossless = lossless && tx_size == TX_4X4;
    let tx_type = if lossless { DCT_DCT } else { tx_type };
    let mut b = Block::new(tx_size, tx_type, lossless, bit_depth, 0);
    let tw = 1usize << b.log2w.min(5);
    let th = 1usize << b.log2h.min(5);
    let coefs = &mut coefs[..tw * th];
    if !lossless && tx_type == DCT_DCT && eob <= 1 {
        let dc = coefs[0];
        coefs[0] = 0;
        dc_only(dst, x, y, &b, dc);
        return;
    }
    // Up to the last row holding a nonzero value.
    let mut rows = eob.clamp(1, th);
    while rows > 0 && coefs[(rows - 1) * tw..rows * tw].iter().all(|&c| c == 0) {
        rows -= 1;
    }
    if rows == 0 {
        return;
    }
    b.rows = rows;
    #[cfg(target_arch = "x86_64")]
    if bit_depth <= 10 && !lossless && std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is present; the caller owns the block.
        unsafe { avx2::recon(dst, x, y, coefs, &b) };
        return;
    }
    recon_scalar(dst, x, y, coefs, &b);
}

/// The residual of a DCT_DCT block whose only nonzero coefficient is the DC,
/// the same value everywhere, added to the prediction.
fn dc_only<P: Pixel>(dst: &PlaneMut<P>, x: usize, y: usize, b: &Block, dc: i32) {
    let rcl = Clamp::bits(b.bit_depth + 8);
    let ccl = Clamp::bits((b.bit_depth + 6).max(16));
    let mut v = dc;
    if b.rect {
        v = i32::round12(v.mul(2896));
    }
    // A DCT of a lone T[ 0 ]: B( 0, 1, 32, 1 ), then Hadamards with zeros.
    v = i32::round12(v.mul(2896)).clip(rcl);
    v = v.round2(b.row_shift).clip(ccl);
    v = i32::round12(v.mul(2896)).clip(ccl);
    let d = v.round2(4);
    let max = (1 << b.bit_depth) - 1;
    let w = 1 << b.log2w;
    for i in 0..1 << b.log2h {
        // SAFETY: The block is inside the plane and only this thread uses it.
        let row = unsafe { dst.row_mut(x, y + i, w) };
        for p in row.iter_mut() {
            *p = P::new((p.get() + d).clamp(0, max));
        }
    }
}

/// The 2D inverse transform, one row or column at a time, in place: `res`
/// holds the input rows `w` apart (`b.rows` rows of Min( 32, w )), zeros
/// elsewhere, and gets the residual, `w` x `h`.
fn inverse_scalar(res: &mut [i32], b: &Block) {
    let w = 1usize << b.log2w;
    let h = 1usize << b.log2h;
    let tw = w.min(32);
    let rows = b.rows;
    let rcl = Clamp::bits(b.bit_depth + 8);
    let ccl = Clamp::bits((b.bit_depth + 6).max(16));
    let col_shift = if b.lossless { 0 } else { 4 };
    let res = &mut res[..w * h];
    let mut t = [0i32; 64];
    for i in 0..rows {
        let row = &mut res[i * w..(i + 1) * w];
        if row[..tw].iter().all(|&c| c == 0) {
            continue;
        }
        t[..tw].copy_from_slice(&row[..tw]);
        t[tw..w].fill(0);
        if b.rect {
            for v in &mut t[..tw] {
                *v = i32::round12(v.mul(2896));
            }
        }
        if b.lossless {
            iwht(t.first_chunk_mut::<4>().unwrap(), 2);
        } else {
            tx1d_n(b.row_kind, b.log2w, &mut t, rcl);
        }
        for (r, &v) in row.iter_mut().zip(&t[..w]) {
            *r = v.round2(b.row_shift).clip(ccl);
        }
    }
    for j in 0..w {
        for i in 0..rows {
            t[i] = res[i * w + j];
        }
        t[rows..h].fill(0);
        if b.lossless {
            iwht(t.first_chunk_mut::<4>().unwrap(), 0);
        } else {
            tx1d_n(b.col_kind, b.log2h, &mut t, ccl);
        }
        for i in 0..h {
            res[i * w + j] = t[i].round2(col_shift);
        }
    }
}

/// The transform and the adding without SIMD.
fn recon_scalar<P: Pixel>(dst: &PlaneMut<P>, x: usize, y: usize, coefs: &mut [i32], b: &Block) {
    let w = 1usize << b.log2w;
    let h = 1usize << b.log2h;
    let tw = w.min(32);
    let mut big;
    let res: &mut [i32] = if w <= 32 && h <= 32 {
        coefs
    } else {
        big = [0i32; 64 * 64];
        for i in 0..b.rows {
            big[i * w..i * w + tw].copy_from_slice(&coefs[i * tw..(i + 1) * tw]);
        }
        coefs[..b.rows * tw].fill(0);
        &mut big
    };
    inverse_scalar(res, b);
    let max = (1 << b.bit_depth) - 1;
    for i in 0..h {
        let yy = if b.flip_ud { h - 1 - i } else { i };
        // SAFETY: The block is inside the plane and only this thread uses it.
        let out = unsafe { dst.row_mut(x, y + yy, w) };
        let r = &mut res[i * w..(i + 1) * w];
        if b.flip_lr {
            for (p, v) in out.iter_mut().rev().zip(r.iter()) {
                *p = P::new((p.get() + v).clamp(0, max));
            }
        } else {
            for (p, v) in out.iter_mut().zip(r.iter()) {
                *p = P::new((p.get() + v).clamp(0, max));
            }
        }
        r.fill(0);
    }
}

/// The transforms on eight rows or columns at once, for bit depths up to 10:
/// there every input of a rotation is within 2^17 and no product or sum of
/// the 1D transforms leaves 32 bits (the largest, of the 4-point ADST, stays
/// below 2^17 * 10950 < 2^31).
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::any::TypeId;
    use std::arch::x86_64::*;

    /// Eight lanes. Made only in functions entered after AVX2 was found,
    /// which is what makes the intrinsics below sound.
    #[derive(Clone, Copy)]
    pub(super) struct V(__m256i);

    impl Lane for V {
        type W = __m256i;
        #[inline(always)]
        fn splat(v: i32) -> Self {
            // SAFETY: See `V`.
            unsafe { V(_mm256_set1_epi32(v)) }
        }
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            // SAFETY: See `V`.
            unsafe { V(_mm256_add_epi32(self.0, o.0)) }
        }
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            // SAFETY: See `V`.
            unsafe { V(_mm256_sub_epi32(self.0, o.0)) }
        }
        #[inline(always)]
        fn neg(self) -> Self {
            // SAFETY: See `V`.
            unsafe { V(_mm256_sub_epi32(_mm256_setzero_si256(), self.0)) }
        }
        #[inline(always)]
        fn clip(self, c: Clamp<Self>) -> Self {
            // SAFETY: See `V`.
            unsafe { V(_mm256_min_epi32(_mm256_max_epi32(self.0, c.lo.0), c.hi.0)) }
        }
        #[inline(always)]
        fn mul(self, c: i32) -> __m256i {
            // SAFETY: See `V`.
            unsafe { _mm256_mullo_epi32(self.0, _mm256_set1_epi32(c)) }
        }
        #[inline(always)]
        fn wadd(a: __m256i, b: __m256i) -> __m256i {
            // SAFETY: See `V`.
            unsafe { _mm256_add_epi32(a, b) }
        }
        #[inline(always)]
        fn wsub(a: __m256i, b: __m256i) -> __m256i {
            // SAFETY: See `V`.
            unsafe { _mm256_sub_epi32(a, b) }
        }
        #[inline(always)]
        fn round12(a: __m256i) -> Self {
            // SAFETY: See `V`.
            unsafe { V(_mm256_srai_epi32::<12>(_mm256_add_epi32(a, _mm256_set1_epi32(2048)))) }
        }
        #[inline(always)]
        fn round2(self, n: u32) -> Self {
            if n == 0 {
                return self;
            }
            // SAFETY: See `V`.
            unsafe {
                let v = _mm256_add_epi32(self.0, _mm256_set1_epi32(1 << (n - 1)));
                V(_mm256_sra_epi32(v, _mm_cvtsi32_si128(n as i32)))
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn load8(s: &[i32]) -> __m256i {
        let s = s.first_chunk::<8>().unwrap();
        // SAFETY: Eight values.
        unsafe { _mm256_loadu_si256(s.as_ptr().cast()) }
    }

    /// Four values in the low lanes, zeros above.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn load4(s: &[i32]) -> __m256i {
        let s = s.first_chunk::<4>().unwrap();
        // SAFETY: Four values.
        _mm256_zextsi128_si256(unsafe { _mm_loadu_si128(s.as_ptr().cast()) })
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn store8(d: &mut [i32], v: __m256i) {
        let d = d.first_chunk_mut::<8>().unwrap();
        // SAFETY: Eight values.
        unsafe { _mm256_storeu_si256(d.as_mut_ptr().cast(), v) }
    }

    /// The low four lanes.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn store4(d: &mut [i32], v: __m256i) {
        let d = d.first_chunk_mut::<4>().unwrap();
        // SAFETY: Four values.
        unsafe { _mm_storeu_si128(d.as_mut_ptr().cast(), _mm256_castsi256_si128(v)) }
    }

    /// An 8x8 transpose: lane `k` of output `c` is lane `c` of input `k`.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn transpose(r: [__m256i; 8]) -> [__m256i; 8] {
        let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
        let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
        let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
        let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
        let t7 = _mm256_unpackhi_epi32(r[6], r[7]);
        let u0 = _mm256_unpacklo_epi64(t0, t2);
        let u1 = _mm256_unpackhi_epi64(t0, t2);
        let u2 = _mm256_unpacklo_epi64(t1, t3);
        let u3 = _mm256_unpackhi_epi64(t1, t3);
        let u4 = _mm256_unpacklo_epi64(t4, t6);
        let u5 = _mm256_unpackhi_epi64(t4, t6);
        let u6 = _mm256_unpacklo_epi64(t5, t7);
        let u7 = _mm256_unpackhi_epi64(t5, t7);
        [
            _mm256_permute2x128_si256::<0x20>(u0, u4),
            _mm256_permute2x128_si256::<0x20>(u1, u5),
            _mm256_permute2x128_si256::<0x20>(u2, u6),
            _mm256_permute2x128_si256::<0x20>(u3, u7),
            _mm256_permute2x128_si256::<0x31>(u0, u4),
            _mm256_permute2x128_si256::<0x31>(u1, u5),
            _mm256_permute2x128_si256::<0x31>(u2, u6),
            _mm256_permute2x128_si256::<0x31>(u3, u7),
        ]
    }

    /// The row transforms, eight rows at a time, in place in `res` (rows
    /// `W` apart, Min( 32, h ) of them).
    #[target_feature(enable = "avx2")]
    fn rows<const W: usize>(res: &mut [i32], b: &Block) {
        let tw = W.min(32);
        let th = (1usize << b.log2h).min(32);
        let rcl = Clamp::<V>::bits(b.bit_depth + 8);
        let ccl = Clamp::<V>::bits((b.bit_depth + 6).max(16));
        let zero = _mm256_setzero_si256();
        let mut i0 = 0;
        while i0 < b.rows {
            let nr = (th - i0).min(8);
            let mut v = [V(zero); W];
            let mut any = zero;
            for jb in 0..tw.div_ceil(8) {
                let mut r = [zero; 8];
                for k in 0..nr {
                    let s = &res[(i0 + k) * W + jb * 8..];
                    r[k] = if tw >= 8 { load8(s) } else { load4(s) };
                    any = _mm256_or_si256(any, r[k]);
                }
                let c = transpose(r);
                for cc in 0..tw.min(8) {
                    v[jb * 8 + cc] = V(c[cc]);
                }
            }
            if _mm256_testz_si256(any, any) == 0 {
                if b.rect {
                    for j in 0..tw {
                        v[j] = V::round12(v[j].mul(2896));
                    }
                }
                tx1d::<V, W>(b.row_kind, &mut v, rcl);
                for jb in 0..W.div_ceil(8) {
                    let mut r = [zero; 8];
                    for cc in 0..W.min(8) {
                        r[cc] = v[jb * 8 + cc].round2(b.row_shift).clip(ccl).0;
                    }
                    let o = transpose(r);
                    for k in 0..nr {
                        let d = &mut res[(i0 + k) * W + jb * 8..];
                        if W >= 8 {
                            store8(d, o[k]);
                        } else {
                            store4(d, o[k]);
                        }
                    }
                }
            }
            i0 += 8;
        }
    }

    /// Where the column transforms put their output: eight (or four)
    /// residuals of row `i`, columns from `jg * 8`.
    pub(super) trait Sink {
        fn put(&mut self, i: usize, jg: usize, r: __m256i);
    }

    /// The column transforms, eight columns at a time, of `res` (rows `w`
    /// apart, `b.rows` of them nonzero).
    #[target_feature(enable = "avx2")]
    fn cols<const H: usize, S: Sink>(res: &[i32], w: usize, b: &Block, sink: &mut S) {
        let ccl = Clamp::<V>::bits((b.bit_depth + 6).max(16));
        let zero = _mm256_setzero_si256();
        for jg in 0..w.div_ceil(8) {
            let mut v = [V(zero); H];
            for i in 0..b.rows {
                let s = &res[i * w + jg * 8..];
                v[i] = V(if w >= 8 { load8(s) } else { load4(s) });
            }
            tx1d::<V, H>(b.col_kind, &mut v, ccl);
            for i in 0..H {
                sink.put(i, jg, v[i].round2(4).0);
            }
        }
    }

    /// The 2D transform of `coefs` (laid out as `reconstruct` takes them),
    /// its output handed to `sink`; `coefs` is zeroed.
    #[target_feature(enable = "avx2")]
    pub(super) fn inverse<S: Sink>(coefs: &mut [i32], b: &Block, sink: &mut S) {
        let w = 1usize << b.log2w;
        let tw = w.min(32);
        let th = (1usize << b.log2h).min(32);
        let mut big;
        let res: &mut [i32] = if w <= 32 {
            &mut coefs[..tw * th]
        } else {
            big = [0i32; 64 * 32];
            for i in 0..b.rows {
                big[i * w..i * w + tw].copy_from_slice(&coefs[i * tw..(i + 1) * tw]);
            }
            coefs[..b.rows * tw].fill(0);
            &mut big
        };
        match b.log2w {
            2 => rows::<4>(res, b),
            3 => rows::<8>(res, b),
            4 => rows::<16>(res, b),
            5 => rows::<32>(res, b),
            _ => rows::<64>(res, b),
        }
        match b.log2h {
            2 => cols::<4, S>(res, w, b, sink),
            3 => cols::<8, S>(res, w, b, sink),
            4 => cols::<16, S>(res, w, b, sink),
            5 => cols::<32, S>(res, w, b, sink),
            _ => cols::<64, S>(res, w, b, sink),
        }
        if w <= 32 {
            res[..b.rows * w].fill(0);
        }
    }

    /// Adds residuals to the rows of a block, flipped as the tx type says.
    struct PixSink {
        rows: [*mut u8; 64],
        w: usize,
        h: usize,
        flip_ud: bool,
        flip_lr: bool,
        is8: bool,
        max: __m256i,
    }

    impl Sink for PixSink {
        #[inline(always)]
        fn put(&mut self, i: usize, jg: usize, r: __m256i) {
            let yy = if self.flip_ud { self.h - 1 - i } else { i };
            let row = self.rows[yy];
            // SAFETY: Runs after the AVX2 check. `row` points at `w` samples
            // of the block; the columns written are within them.
            unsafe {
                let zero = _mm256_setzero_si256();
                if self.w >= 8 {
                    let (col, r) = if self.flip_lr {
                        let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
                        (self.w - 8 - jg * 8, _mm256_permutevar8x32_epi32(r, rev))
                    } else {
                        (jg * 8, r)
                    };
                    if self.is8 {
                        let p = row.add(col);
                        let px = _mm256_cvtepu8_epi32(_mm_loadl_epi64(p.cast()));
                        let s = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(px, r), zero), self.max);
                        let s = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b1000>(_mm256_packus_epi32(s, s)));
                        _mm_storel_epi64(p.cast(), _mm_packus_epi16(s, s));
                    } else {
                        let p = row.cast::<u16>().add(col);
                        let px = _mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast()));
                        let s = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(px, r), zero), self.max);
                        let s = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b1000>(_mm256_packus_epi32(s, s)));
                        _mm_storeu_si128(p.cast(), s);
                    }
                } else {
                    let r = if self.flip_lr { _mm256_shuffle_epi32::<0x1b>(r) } else { r };
                    if self.is8 {
                        let p = row.cast::<i32>();
                        let px = _mm256_cvtepu8_epi32(_mm_cvtsi32_si128(p.read_unaligned()));
                        let s = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(px, r), zero), self.max);
                        let s = _mm256_castsi256_si128(_mm256_packus_epi32(s, s));
                        p.write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(s, s)));
                    } else {
                        let p = row.cast::<u16>();
                        let px = _mm256_cvtepu16_epi32(_mm_loadl_epi64(p.cast()));
                        let s = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(px, r), zero), self.max);
                        _mm_storel_epi64(p.cast(), _mm256_castsi256_si128(_mm256_packus_epi32(s, s)));
                    }
                }
            }
        }
    }

    /// The transform and the adding.
    ///
    /// # Safety
    ///
    /// AVX2 is present; the block is inside the plane and only this thread
    /// uses it.
    pub(super) unsafe fn recon<P: Pixel>(dst: &PlaneMut<P>, x: usize, y: usize, coefs: &mut [i32], b: &Block) {
        let is8 = TypeId::of::<P>() == TypeId::of::<u8>();
        if !is8 && TypeId::of::<P>() != TypeId::of::<u16>() {
            recon_scalar(dst, x, y, coefs, b);
            return;
        }
        let w = 1usize << b.log2w;
        let h = 1usize << b.log2h;
        let mut sink = PixSink {
            rows: [std::ptr::null_mut(); 64],
            w,
            h,
            flip_ud: b.flip_ud,
            flip_lr: b.flip_lr,
            is8,
            // SAFETY: AVX2 is present.
            max: unsafe { _mm256_set1_epi32((1 << b.bit_depth) - 1) },
        };
        for i in 0..h {
            // SAFETY: Rows of the caller's block; P is u8 or u16.
            sink.rows[i] = unsafe { dst.row_mut(x, y + i, w) }.as_mut_ptr().cast();
        }
        // SAFETY: AVX2 is present.
        unsafe { inverse(coefs, b, &mut sink) };
    }

    /// Stores the residual, `w` apart, unflipped.
    #[cfg(test)]
    pub(super) struct BufSink<'a> {
        pub out: &'a mut [i32],
        pub w: usize,
    }

    #[cfg(test)]
    impl Sink for BufSink<'_> {
        fn put(&mut self, i: usize, jg: usize, r: __m256i) {
            let mut a = [0i32; 8];
            // SAFETY: Eight values.
            unsafe { _mm256_storeu_si256(a.as_mut_ptr().cast(), r) };
            let n = self.w.min(8);
            self.out[i * self.w + jg * 8..][..n].copy_from_slice(&a[..n]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// In lo..=hi.
        fn range(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % (hi - lo + 1) as u64) as i64
        }
        /// A value of random magnitude up to 2^bits.
        fn coef(&mut self, bits: u32) -> i32 {
            let b = self.range(0, bits as i64) as u32;
            self.range(-(1 << b), (1 << b) - 1) as i32
        }
    }

    /// Exact arithmetic for the reference.
    impl Lane for i64 {
        type W = i128;
        fn splat(v: i32) -> Self {
            v as i64
        }
        fn add(self, o: Self) -> Self {
            self + o
        }
        fn sub(self, o: Self) -> Self {
            self - o
        }
        fn neg(self) -> Self {
            -self
        }
        fn clip(self, c: Clamp<Self>) -> Self {
            self.max(c.lo).min(c.hi)
        }
        fn mul(self, c: i32) -> i128 {
            self as i128 * c as i128
        }
        fn wadd(a: i128, b: i128) -> i128 {
            a + b
        }
        fn wsub(a: i128, b: i128) -> i128 {
            a - b
        }
        fn round12(a: i128) -> Self {
            ((a + 2048) >> 12) as i64
        }
        fn round2(self, n: u32) -> Self {
            if n == 0 { self } else { (self + (1 << (n - 1))) >> n }
        }
    }

    fn wht_ref(t: &mut [i64; 64], shift: u32) {
        let mut a = t[0] >> shift;
        let mut c = t[1] >> shift;
        let mut d = t[2] >> shift;
        let mut b = t[3] >> shift;
        a += c;
        d -= b;
        let e = (a - d) >> 1;
        b = e - b;
        c = e - c;
        a -= b;
        d += c;
        t[..4].copy_from_slice(&[a, b, c, d]);
    }

    /// The 2D inverse transform process as the specification writes it, in
    /// exact arithmetic: `Residual`, `w` x `h`.
    fn reference(deq: &[i32], tx: u8, tx_type: u8, lossless: bool, bd: u32) -> Vec<i64> {
        let log2w = TX_W_LOG2[tx as usize] as u32;
        let log2h = TX_H_LOG2[tx as usize] as u32;
        let (w, h) = (1usize << log2w, 1usize << log2h);
        let tw = w.min(32);
        let row_shift = if lossless { 0 } else { TRANSFORM_ROW_SHIFT[tx as usize] };
        let col_shift = if lossless { 0 } else { 4 };
        let rcl = Clamp::<i64>::bits(bd + 8);
        let ccl = Clamp::<i64>::bits((bd + 6).max(16));
        let (rk, ck) = kinds(tx_type);
        let mut res = vec![0i64; w * h];
        for i in 0..h {
            let mut t = [0i64; 64];
            for j in 0..w {
                t[j] = if i < 32 && j < 32 { deq[i * tw + j] as i64 } else { 0 };
            }
            if log2w.abs_diff(log2h) == 1 {
                for j in 0..w {
                    t[j] = i64::round12(t[j].mul(2896));
                }
            }
            if lossless {
                wht_ref(&mut t, 2);
            } else {
                tx1d_n(rk, log2w, &mut t, rcl);
            }
            for j in 0..w {
                res[i * w + j] = t[j].round2(row_shift);
            }
        }
        for v in res.iter_mut() {
            *v = v.clip(ccl);
        }
        for j in 0..w {
            let mut t = [0i64; 64];
            for i in 0..h {
                t[i] = res[i * w + j];
            }
            if lossless {
                wht_ref(&mut t, 0);
            } else {
                tx1d_n(ck, log2h, &mut t, ccl);
            }
            for i in 0..h {
                res[i * w + j] = t[i].round2(col_shift);
            }
        }
        res
    }

    /// Random coefficients of a block, as the coefficient reader leaves them:
    /// none at or past `eob` in either direction. Returns them and `eob`.
    fn random_coefs(rng: &mut Rng, tx: u8, bd: u32, extreme: bool) -> (Vec<i32>, usize) {
        let tw = tx_w(tx).min(32);
        let th = tx_h(tx).min(32);
        let lim = 1i64 << (7 + bd);
        let mut c = vec![0i32; tw * th];
        if extreme {
            for v in c.iter_mut() {
                *v = if rng.next() & 1 != 0 { (lim - 1) as i32 } else { -lim as i32 };
            }
            return (c, tw * th);
        }
        let eob = match rng.next() % 4 {
            0 => 1,
            1 => rng.range(1, 8) as usize,
            _ => rng.range(1, (tw * th) as i64) as usize,
        };
        let density = rng.range(1, 4);
        for i in 0..th.min(eob) {
            for j in 0..tw.min(eob) {
                if rng.range(0, 3) < density {
                    c[i * tw + j] = rng.coef(7 + bd).clamp(-lim as i32, (lim - 1) as i32);
                }
            }
        }
        if eob == 1 && c[0] == 0 {
            c[0] = 1;
        }
        (c, eob)
    }

    /// The residual `inverse_scalar` gives.
    fn scalar_residual(coefs: &[i32], tx: u8, tx_type: u8, lossless: bool, bd: u32) -> Vec<i32> {
        let (w, h) = (tx_w(tx), tx_h(tx));
        let tw = w.min(32);
        let th = h.min(32);
        let mut res = vec![0i32; w * h];
        for i in 0..th {
            res[i * w..i * w + tw].copy_from_slice(&coefs[i * tw..(i + 1) * tw]);
        }
        inverse_scalar(&mut res, &Block::new(tx, tx_type, lossless, bd, th));
        res
    }

    fn valid_types(tx: u8) -> Vec<u8> {
        let sqr_up = TX_W_LOG2[tx as usize].max(TX_H_LOG2[tx as usize]);
        match sqr_up {
            6 => vec![DCT_DCT],
            5 => vec![DCT_DCT, IDTX],
            _ => (0..16).collect(),
        }
    }

    /// `out[ n ] = sum of in[ k ] * basis( n, k )` in floating point.
    fn float_1d(inp: &[i32], basis: impl Fn(usize, usize) -> f64) -> Vec<f64> {
        (0..inp.len()).map(|n| inp.iter().enumerate().map(|(k, &v)| v as f64 * basis(n, k)).sum()).collect()
    }

    /// The 1D transform against `basis` within `tol`: the constants are
    /// rounded to 12 bits, so the error grows with the inputs' sum.
    fn check_1d(kind: u8, n: u32, inputs: usize, basis: impl Fn(usize, usize) -> f64, tol: f64) {
        let mut rng = Rng(0x1234_5678 + n as u64);
        let len = 1 << n;
        let mut max_err = 0f64;
        for _ in 0..300 {
            let mut t = [0i32; 64];
            for v in &mut t[..inputs] {
                *v = rng.range(-3000, 3000) as i32;
            }
            let want = float_1d(&t[..len], &basis);
            tx1d_n(kind, n, &mut t, Clamp::bits(30));
            for (i, w) in want.iter().enumerate() {
                max_err = max_err.max((t[i] as f64 - w).abs());
            }
        }
        assert!(max_err <= tol, "kind {kind} n {n}: max error {max_err}");
    }

    fn dct_basis(len: usize) -> impl Fn(usize, usize) -> f64 {
        move |n, k| {
            let c = (std::f64::consts::PI * ((2 * n + 1) * k) as f64 / (2 * len) as f64).cos();
            if k == 0 { c * std::f64::consts::FRAC_1_SQRT_2 } else { c }
        }
    }

    #[test]
    fn dct_matches_float() {
        for n in 2..=6 {
            check_1d(K_DCT, n, 1 << n, dct_basis(1 << n), 2.0 + (1 << n) as f64 / 4.0);
        }
        // The 64-point DCT of the first 32 inputs, the rest 0: how it is used.
        check_1d(K_DCT, 6, 32, dct_basis(64), 18.0);
    }

    #[test]
    fn adst_matches_float() {
        let s = 2.0 * std::f64::consts::SQRT_2 / 3.0;
        let pi = std::f64::consts::PI;
        check_1d(K_ADST, 2, 4, |n, k| s * (pi * ((n + 1) * (2 * k + 1)) as f64 / 9.0).sin(), 2.0);
        for n in 3..=4 {
            let len = 1usize << n;
            let basis = move |i: usize, k: usize| (pi * ((2 * i + 1) * (2 * k + 1)) as f64 / (4 * len) as f64).sin();
            check_1d(K_ADST, n, len, basis, 2.0 + len as f64 / 3.0);
        }
    }

    #[test]
    fn identity_scales() {
        let mut rng = Rng(99);
        for n in 2..=5 {
            for _ in 0..200 {
                let mut t = [0i32; 64];
                for v in t.iter_mut() {
                    *v = rng.range(-(1 << 19), (1 << 19) - 1) as i32;
                }
                let inp = t;
                tx1d_n(K_IDTX, n, &mut t, Clamp::bits(20));
                for i in 0..1 << n {
                    let x = inp[i] as i64;
                    let want = match n {
                        2 => round2_64(x * 5793, 12),
                        3 => x * 2,
                        4 => round2_64(x * 11586, 12),
                        _ => x * 4,
                    };
                    assert_eq!(t[i] as i64, want);
                }
                assert_eq!(t[1 << n..], inp[1 << n..]);
            }
        }
    }

    #[test]
    fn tables() {
        for a in 0..256usize {
            let want = (4096.0 * (a as f64 * std::f64::consts::PI / 128.0).cos()).round() as i32;
            assert_eq!(cos128(a), want, "cos128({a})");
            let want = (4096.0 * (a as f64 * std::f64::consts::PI / 128.0).sin()).round() as i32;
            assert_eq!(sin128(a), want, "sin128({a})");
        }
        assert_eq!(brev(4, 1), 8);
        assert_eq!(brev(6, 0b000111), 0b111000);
    }

    #[test]
    fn scalar_matches_reference() {
        let mut rng = Rng(7);
        for tx in 0..TX_SIZES_ALL as u8 {
            for tx_type in 0..16 {
                for bd in [8, 10, 12] {
                    for round in 0..6 {
                        let (c, _) = random_coefs(&mut rng, tx, bd, round == 0);
                        let got = scalar_residual(&c, tx, tx_type, false, bd);
                        let want = reference(&c, tx, tx_type, false, bd);
                        let got: Vec<i64> = got.iter().map(|&v| v as i64).collect();
                        assert_eq!(got, want, "tx {tx} type {tx_type} bd {bd} round {round}");
                    }
                }
            }
        }
    }

    /// A plane of random samples around a block at (4, 2).
    fn plane<P: Pixel>(rng: &mut Rng, w: usize, h: usize, bd: u32) -> Plane<P> {
        let mut p = Plane::new(w + 12, h + 6);
        for v in p.data.iter_mut() {
            *v = P::new(rng.range(0, (1 << bd) - 1) as i32);
        }
        p
    }

    /// The pixels step 3 makes from a residual.
    fn add_ref<P: Pixel>(p: &mut Plane<P>, res: &[i64], w: usize, h: usize, tx_type: u8, bd: u32) {
        let (ud, lr) = flips(tx_type);
        for i in 0..h {
            for j in 0..w {
                let xx = if lr { w - j - 1 } else { j };
                let yy = if ud { h - i - 1 } else { i };
                let s = p.row_mut(2 + yy)[4 + xx].get() as i64 + res[i * w + j];
                p.row_mut(2 + yy)[4 + xx] = P::new(s.clamp(0, (1 << bd) - 1) as i32);
            }
        }
    }

    fn check_reconstruct<P: Pixel>(rng: &mut Rng, tx: u8, tx_type: u8, lossless: bool, bd: u32, extreme: bool) {
        let (w, h) = (tx_w(tx), tx_h(tx));
        let (c, eob) = random_coefs(rng, tx, bd, extreme);
        let mut want = plane::<P>(rng, w, h, bd);
        let mut got = Plane::new(want.width, want.height);
        got.data.copy_from_slice(&want.data);
        add_ref(&mut want, &reference(&c, tx, tx_type, lossless, bd), w, h, tx_type, bd);
        let mut scalar = Plane::new(want.width, want.height);
        scalar.data.copy_from_slice(&got.data);
        let mut buf = c.clone();
        buf.resize(32 * 32 + 5, 0);
        reconstruct(&got.view(), 4, 2, &mut buf, tx, tx_type, lossless, bd, eob);
        assert!(buf.iter().all(|&v| v == 0), "coefs not cleared: tx {tx} type {tx_type}");
        assert!(got.data == want.data, "tx {tx} type {tx_type} bd {bd} eob {eob}");
        // The path without SIMD, whatever the machine has.
        let mut buf = c.clone();
        let b = Block::new(tx, tx_type, lossless, bd, tx_h(tx).min(32));
        recon_scalar(&scalar.view(), 4, 2, &mut buf, &b);
        assert!(buf.iter().all(|&v| v == 0));
        assert!(scalar.data == want.data, "scalar: tx {tx} type {tx_type} bd {bd}");
    }

    #[test]
    fn reconstruct_matches_reference() {
        let mut rng = Rng(11);
        for tx in 0..TX_SIZES_ALL as u8 {
            for tx_type in valid_types(tx) {
                for round in 0..8 {
                    check_reconstruct::<u8>(&mut rng, tx, tx_type, false, 8, round == 0);
                    check_reconstruct::<u16>(&mut rng, tx, tx_type, false, 10, round == 0);
                    check_reconstruct::<u16>(&mut rng, tx, tx_type, false, 12, round == 0);
                }
            }
        }
    }

    #[test]
    fn dc_only_matches_full() {
        let mut rng = Rng(5);
        for tx in 0..TX_SIZES_ALL as u8 {
            for bd in [8, 10, 12] {
                let lim = 1i32 << (7 + bd);
                for dc in [-lim, lim - 1, 0, 1, -1, 7, -1000, rng.coef(7 + bd), rng.coef(7 + bd)] {
                    let (w, h) = (tx_w(tx), tx_h(tx));
                    let mut c = vec![0i32; w.min(32) * h.min(32)];
                    c[0] = dc;
                    let mut want = plane::<u16>(&mut rng, w, h, bd);
                    let mut got = Plane::new(want.width, want.height);
                    got.data.copy_from_slice(&want.data);
                    add_ref(&mut want, &reference(&c, tx, DCT_DCT, false, bd), w, h, DCT_DCT, bd);
                    reconstruct(&got.view(), 4, 2, &mut c, tx, DCT_DCT, false, bd, 1);
                    assert!(c.iter().all(|&v| v == 0));
                    assert!(got.data == want.data, "tx {tx} bd {bd} dc {dc}");
                }
            }
        }
    }

    #[test]
    fn all_sizes_and_types_in_range() {
        // Also types a size never has: no panic, and exact where defined.
        let mut rng = Rng(3);
        for tx in 0..TX_SIZES_ALL as u8 {
            for tx_type in 0..16 {
                for bd in [8, 10, 12] {
                    check_reconstruct::<u16>(&mut rng, tx, tx_type, false, bd, true);
                    check_reconstruct::<u8>(&mut rng, tx, tx_type, false, 8, true);
                }
            }
        }
    }

    /// The forward transform the inverse WHT undoes: its lifting steps run
    /// backwards.
    fn fwht(o: [i32; 4]) -> [i32; 4] {
        let [a2, b1, c1, d2] = o;
        let a1 = a2 + b1;
        let d1 = d2 - c1;
        let e = (a1 - d1) >> 1;
        let b = e - b1;
        let c = e - c1;
        let a = a1 - c;
        let d = d1 + b;
        [a, c, d, b]
    }

    #[test]
    fn wht_round_trip() {
        let mut rng = Rng(17);
        for bd in [8, 10, 12] {
            for _ in 0..500 {
                let lim = 1i64 << bd;
                let mut want = plane::<u16>(&mut rng, 4, 4, bd);
                let mut r = [[0i32; 4]; 4];
                for i in 0..4 {
                    for j in 0..4 {
                        let p = want.row(2 + i)[4 + j].get() as i64;
                        // A residual that keeps the sample in range.
                        r[i][j] = (rng.range(0, lim - 1) - p) as i32;
                    }
                }
                // Columns first, then rows, then the scaling the rows' shift of 2 undoes.
                let mut m = r;
                for j in 0..4 {
                    let c = fwht([m[0][j], m[1][j], m[2][j], m[3][j]]);
                    for i in 0..4 {
                        m[i][j] = c[i];
                    }
                }
                let mut coefs = vec![0i32; 16];
                for i in 0..4 {
                    let t = fwht(m[i]);
                    for j in 0..4 {
                        coefs[i * 4 + j] = t[j] * 4;
                    }
                }
                let mut got = Plane::new(want.width, want.height);
                got.data.copy_from_slice(&want.data);
                reconstruct(&got.view(), 4, 2, &mut coefs, TX_4X4, DCT_DCT, true, bd, 16);
                for i in 0..4 {
                    for j in 0..4 {
                        let s = want.row(2 + i)[4 + j].get() + r[i][j];
                        want.row_mut(2 + i)[4 + j] = u16::new(s);
                    }
                }
                assert!(got.data == want.data);
                assert!(coefs.iter().all(|&v| v == 0));
            }
        }
    }

    #[test]
    fn flips_mirror() {
        let mut rng = Rng(23);
        let pairs = [
            (FLIPADST_DCT, ADST_DCT, true, false),
            (DCT_FLIPADST, DCT_ADST, false, true),
            (FLIPADST_FLIPADST, ADST_ADST, true, true),
            (ADST_FLIPADST, ADST_ADST, false, true),
            (FLIPADST_ADST, ADST_ADST, true, false),
            (V_FLIPADST, V_ADST, true, false),
            (H_FLIPADST, H_ADST, false, true),
        ];
        for tx in [TX_4X4, TX_8X8, TX_16X16, TX_4X8, TX_16X8, TX_4X16, TX_16X4] {
            let (w, h) = (tx_w(tx), tx_h(tx));
            for &(flipped, plain, ud, lr) in &pairs {
                let mut c = vec![0i32; w * h];
                for v in c.iter_mut() {
                    *v = rng.range(-40, 40) as i32;
                }
                let run = |tt: u8| {
                    let mut p = Plane::<u8>::new(w, h);
                    p.data.fill(128);
                    let mut c = c.clone();
                    reconstruct(&p.view(), 0, 0, &mut c, tx, tt, false, 8, w * h);
                    p
                };
                let a = run(flipped);
                let b = run(plain);
                for i in 0..h {
                    for j in 0..w {
                        let (ii, jj) = (if ud { h - 1 - i } else { i }, if lr { w - 1 - j } else { j });
                        assert_eq!(a.at(j, i), b.at(jj, ii), "tx {tx} type {flipped}");
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rng = Rng(29);
        for tx in 0..TX_SIZES_ALL as u8 {
            for tx_type in 0..16 {
                for bd in [8, 10] {
                    for round in 0..8 {
                        let (c, _) = random_coefs(&mut rng, tx, bd, round < 2);
                        let want = scalar_residual(&c, tx, tx_type, false, bd);
                        let (w, h) = (tx_w(tx), tx_h(tx));
                        let mut got = vec![0i32; w * h];
                        let mut sink = avx2::BufSink { out: &mut got, w };
                        let mut cc = c.clone();
                        let rows = h.min(32);
                        // SAFETY: AVX2 is present.
                        unsafe { avx2::inverse(&mut cc, &Block::new(tx, tx_type, false, bd, rows), &mut sink) };
                        assert!(cc.iter().all(|&v| v == 0));
                        assert!(got == want, "tx {tx} type {tx_type} bd {bd} round {round}");
                    }
                }
            }
        }
    }
}
