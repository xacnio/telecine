//! Inter prediction (spec 7.11.3): motion vector scaling, the sub-sample
//! filters, warped and overlapped prediction, compound predictions and
//! their blend into the frame.
//!
//! Per block, [`predict_inter`] is called as the compute prediction syntax
//! (5.11.33) calls `predict_inter`: plane 0 first, then planes 1 and 2,
//! each with the regions and candidate positions of that syntax. Plane 0
//! leaves in the [`InterScratch`] what the chroma planes of the same block
//! reuse: the local warp model and the wedge or difference weight mask.
//! For an inter-intra block, the plane's intra prediction is written into
//! the destination before the call (as compute_prediction orders it); the
//! blend reads it from there.

#![allow(dead_code)]
#![allow(clippy::needless_range_loop)]

use super::common::*;
use super::mask::{self, BlendSetup};
use super::warp::{self, WarpSetup};

pub(crate) const FILTER_BITS: u32 = 7;
const REF_SCALE_SHIFT: u32 = 14;
const SUBPEL_BITS: u32 = 4;
const SUBPEL_MASK: i32 = 15;
const SCALE_SUBPEL_BITS: u32 = 10;
const MAX_FRAME_DISTANCE: i32 = 31;
/// Largest side of a predicted block.
pub(crate) const MAX_BLOCK: usize = 128;
/// Most rows or columns of reference a block reads: half resolution (the
/// largest step allowed) and the filter taps.
const MAX_WIN: usize = 2 * MAX_BLOCK + 8;

/// A reference frame as inter prediction reads it.
#[derive(Clone, Copy)]
pub(crate) struct RefFrame<'a, P> {
    /// Its planes, at least as large as the sizes below (subsampled).
    pub planes: [RefPlane<'a, P>; 3],
    /// `RefUpscaledWidth`.
    pub upscaled_width: u32,
    /// `RefFrameHeight`.
    pub frame_height: u32,
}

/// The order hints the distance weights use.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OrderHints {
    /// `OrderHints[ refFrame ]`, by reference frame type.
    pub hints: [u32; 8],
    /// `OrderHint` of the frame.
    pub order_hint: u32,
    /// `OrderHintBits`.
    pub bits: u32,
    /// `enable_order_hint`.
    pub enable: bool,
}

/// What inter prediction reads of the frame being decoded.
pub(crate) struct InterFrame<'a, P> {
    /// References by reference frame type, `LAST_FRAME` to `ALTREF_FRAME`
    /// (index 0 is not used): the frame store entry `ref_frame_idx` picks.
    pub refs: [Option<RefFrame<'a, P>>; 8],
    /// The planes being decoded, read by intra block copy (only what is
    /// decoded already is read).
    pub cur: Option<[RefPlane<'a, P>; 3]>,
    /// The frame's blocks, for the neighbours of overlapped prediction.
    pub grid: Grid,
    /// `FrameWidth`, `FrameHeight`, `UpscaledWidth`.
    pub frame_width: u32,
    pub frame_height: u32,
    pub upscaled_width: u32,
    /// `MiRows`, `MiCols`.
    pub mi_rows: u32,
    pub mi_cols: u32,
    pub subsampling_x: u32,
    pub subsampling_y: u32,
    pub bit_depth: u32,
    pub force_integer_mv: bool,
    /// `GmType` and `gm_params`, by reference frame type.
    pub gm_type: [u8; 8],
    pub gm_params: [[i32; 6]; 8],
    pub order_hints: OrderHints,
}

/// The values of the block being predicted that inter prediction reads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct InterBlock<'c> {
    pub mi_row: u32,
    pub mi_col: u32,
    pub mi_size: u8,
    /// `AvailU` and `AvailL`, for overlapped prediction.
    pub avail_u: bool,
    pub avail_l: bool,
    /// `YMode`.
    pub y_mode: u8,
    pub motion_mode: u8,
    pub use_intrabc: bool,
    pub compound_type: u8,
    pub wedge_index: u8,
    pub wedge_sign: u8,
    pub mask_type: u8,
    /// `interintra` (the same as `IsInterIntra` for inter blocks).
    pub interintra: bool,
    pub interintra_mode: u8,
    pub wedge_interintra: bool,
    /// The block's `Mv[ 0 ]`, for the local warp.
    pub mv: Mv,
    /// `CandList[ 0..NumSamples ]` of the find warp samples process, for a
    /// block with `motion_mode` LOCALWARP.
    pub cand_list: &'c [[i32; 4]],
}

/// One call of `predict_inter`: the region of the plane and what is read at
/// (`candRow`, `candCol`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct InterCall {
    pub plane: usize,
    /// Top left sample in the plane, and the size (at most 128 each way).
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    /// `RefFrames`, `Mvs` and `InterpFilters` at (`candRow`, `candCol`).
    pub ref_frame: [i8; 2],
    pub mv: [Mv; 2],
    pub interp_filter: [u8; 2],
}

/// Buffers of the sub-sample filters.
pub(crate) struct FilterBufs<P> {
    /// The horizontally filtered rows.
    inter: Vec<i16>,
    /// Reference rows copied with their left and right edges repeated.
    win: Vec<P>,
}

impl<P: Pixel> FilterBufs<P> {
    pub fn new() -> Self {
        Self { inter: vec![0; MAX_WIN * MAX_BLOCK], win: vec![P::default(); MAX_WIN * MAX_WIN] }
    }
}

/// Buffers of inter prediction, one per thread, and what plane 0 of a block
/// leaves for its other planes.
pub(crate) struct InterScratch<P> {
    preds: [Vec<i32>; 2],
    bufs: FilterBufs<P>,
    mask: Vec<u8>,
    mask_stride: usize,
    /// `LocalWarpParams` and `LocalValid`.
    local_warp: [i32; 6],
    local_valid: bool,
}

impl<P: Pixel> InterScratch<P> {
    pub fn new() -> Self {
        let n = MAX_BLOCK * MAX_BLOCK;
        Self {
            preds: [vec![0; n], vec![0; n]],
            bufs: FilterBufs::new(),
            mask: vec![0; n],
            mask_stride: MAX_BLOCK,
            local_warp: [0; 6],
            local_valid: false,
        }
    }
}

/// `InterRound0`, `InterRound1` and `InterPostRound`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rounding {
    pub inter_round0: u32,
    pub inter_round1: u32,
    pub inter_post_round: u32,
}

/// The rounding variables derivation process (7.11.3.2).
pub(crate) fn rounding_variables(is_compound: bool, bit_depth: u32) -> Rounding {
    let mut r0 = 3;
    let mut r1 = if is_compound { 7 } else { 11 };
    if bit_depth == 12 {
        r0 += 2;
        if !is_compound {
            r1 -= 2;
        }
    }
    Rounding { inter_round0: r0, inter_round1: r1, inter_post_round: 2 * FILTER_BITS - (r0 + r1) }
}

/// `xScale` and `yScale` of a reference of `ref_w` x `ref_h`
/// (`RefUpscaledWidth`, `RefFrameHeight`) for a frame of `frame_w` x
/// `frame_h`.
pub(crate) fn ref_scale(frame_w: u32, frame_h: u32, ref_w: u32, ref_h: u32) -> (i64, i64) {
    let fw = frame_w.max(1) as i64;
    let fh = frame_h.max(1) as i64;
    let xs = (((ref_w as i64) << REF_SCALE_SHIFT) + fw / 2) / fw;
    let ys = (((ref_h as i64) << REF_SCALE_SHIFT) + fh / 2) / fh;
    (xs, ys)
}

/// Whether a reference of `ref_w` x `ref_h` meets the size limits 7.11.3.3
/// puts on references of a `frame_w` x `frame_h` frame.
pub(crate) fn ref_size_ok(frame_w: u32, frame_h: u32, ref_w: u32, ref_h: u32) -> bool {
    let (fw, fh, rw, rh) = (frame_w as u64, frame_h as u64, ref_w as u64, ref_h as u64);
    fw > 0 && fh > 0 && 2 * fw >= rw && 2 * fh >= rh && fw <= 16 * rw && fh <= 16 * rh
}

/// `is_scaled`.
pub(crate) fn is_scaled(frame_w: u32, frame_h: u32, ref_w: u32, ref_h: u32) -> bool {
    let (xs, ys) = ref_scale(frame_w, frame_h, ref_w, ref_h);
    xs != 1 << REF_SCALE_SHIFT || ys != 1 << REF_SCALE_SHIFT
}

/// Where a block starts in the reference and how far one sample steps, in
/// 1/1024 samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ScaledPos {
    pub start_x: i32,
    pub start_y: i32,
    pub step_x: i32,
    pub step_y: i32,
}

/// The motion vector scaling process (7.11.3.3) for the sample (`x`, `y`)
/// of a plane subsampled by `sub_x`, `sub_y`, against a reference of
/// `ref_w` x `ref_h` (see [`ref_scale`]). The reference must pass
/// [`ref_size_ok`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn motion_vector_scaling(
    sub_x: u32,
    sub_y: u32,
    x: usize,
    y: usize,
    mv: Mv,
    frame_w: u32,
    frame_h: u32,
    ref_w: u32,
    ref_h: u32,
) -> ScaledPos {
    let (xs, ys) = ref_scale(frame_w, frame_h, ref_w, ref_h);
    let half = 1i64 << (SUBPEL_BITS - 1);
    let orig_x = ((x as i64) << SUBPEL_BITS) + ((2 * mv.col as i64) >> sub_x) + half;
    let orig_y = ((y as i64) << SUBPEL_BITS) + ((2 * mv.row as i64) >> sub_y) + half;
    let base_x = orig_x * xs - (half << REF_SCALE_SHIFT);
    let base_y = orig_y * ys - (half << REF_SCALE_SHIFT);
    let off = (1i64 << (SCALE_SUBPEL_BITS - SUBPEL_BITS)) / 2;
    let sh = REF_SCALE_SHIFT + SUBPEL_BITS - SCALE_SUBPEL_BITS;
    ScaledPos {
        start_x: (round2_signed_64(base_x, sh) + off) as i32,
        start_y: (round2_signed_64(base_y, sh) + off) as i32,
        step_x: round2_signed_64(xs, REF_SCALE_SHIFT - SCALE_SUBPEL_BITS) as i32,
        step_y: round2_signed_64(ys, REF_SCALE_SHIFT - SCALE_SUBPEL_BITS) as i32,
    }
}

/// A plane of a reference and its last column and row (`lastX`, `lastY`),
/// which are inside the plane.
#[derive(Clone, Copy)]
pub(crate) struct RefSrc<'a, P> {
    pub plane: RefPlane<'a, P>,
    pub last_x: i32,
    pub last_y: i32,
}

impl<'a, P: Pixel> RefSrc<'a, P> {
    /// For a reference of `ref_w` x `ref_h` luma samples (`RefUpscaledWidth`,
    /// `RefFrameHeight`); `None` if the plane is empty.
    pub fn new(plane: RefPlane<'a, P>, ref_w: u32, ref_h: u32, sub_x: u32, sub_y: u32) -> Option<Self> {
        if plane.width == 0 || plane.height == 0 || ref_w == 0 || ref_h == 0 {
            return None;
        }
        let last_x = (((ref_w + sub_x) >> sub_x) as usize - 1).min(plane.width - 1) as i32;
        let last_y = (((ref_h + sub_y) >> sub_y) as usize - 1).min(plane.height - 1) as i32;
        Some(Self { plane, last_x, last_y })
    }
}

/// Row slices of a window of the reference, `nrows` rows from row `y0` and
/// `ncols` columns from column `x0`, with each coordinate clamped to the
/// plane as the spec clamps each sample read. Rows are read in place when
/// the columns are inside the plane, else copied into `win` with their
/// edges repeated.
#[allow(clippy::too_many_arguments)]
fn gather<'s, P: Pixel>(
    win: &'s mut Vec<P>,
    src: &RefSrc<'s, P>,
    x0: i32,
    ncols: usize,
    y0: i32,
    nrows: usize,
    rows: &mut [&'s [P]],
) {
    let lx = src.last_x;
    let ly = src.last_y;
    let x1 = x0 + ncols as i32 - 1;
    if x0 >= 0 && x1 <= lx {
        for (r, row) in rows[..nrows].iter_mut().enumerate() {
            let ry = (y0 + r as i32).clamp(0, ly) as usize;
            *row = &src.plane.row(x0 as usize, ry)[..ncols];
        }
        return;
    }
    if win.len() < nrows * ncols {
        win.resize(nrows * ncols, P::default());
    }
    // Columns [0, a) are left of the plane, [b, ncols) right of it.
    let a = (-x0).clamp(0, ncols as i32) as usize;
    let b = (lx - x0 + 1).clamp(0, ncols as i32) as usize;
    for r in 0..nrows {
        let ry = (y0 + r as i32).clamp(0, ly) as usize;
        let s = src.plane.row(0, ry);
        let d = &mut win[r * ncols..(r + 1) * ncols];
        d[..a].fill(s[0]);
        if b > a {
            let sx = (x0 + a as i32) as usize;
            d[a..b].copy_from_slice(&s[sx..sx + (b - a)]);
        }
        d[b..].fill(s[lx as usize]);
    }
    let win: &'s Vec<P> = win;
    for (r, row) in rows[..nrows].iter_mut().enumerate() {
        *row = &win[r * ncols..(r + 1) * ncols];
    }
}

/// The filter index for a size: 4-tap kernels for blocks of 4 or less.
#[inline]
fn filter_index(interp_filter: u8, size: usize) -> usize {
    let f = interp_filter.min(BILINEAR);
    if size <= 4 {
        match f {
            EIGHTTAP | EIGHTTAP_SHARP => 4,
            EIGHTTAP_SMOOTH => 5,
            _ => f as usize,
        }
    } else {
        f as usize
    }
}

/// Whether the AVX2 kernels can run.
#[inline]
fn simd_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `out[c] = Round2(sum of f[t] * src[c + t], r0)`, the horizontal pass of
/// one row; `src` has at least `out.len() + 7` samples.
fn h_row_scalar<P: Pixel>(src: &[P], f: &[i16; 8], r0: u32, out: &mut [i16]) {
    let w = out.len();
    let mut acc = [0i32; MAX_BLOCK];
    let acc = &mut acc[..w];
    for (t, &ft) in f.iter().enumerate() {
        if ft == 0 {
            continue;
        }
        let ft = ft as i32;
        for (a, s) in acc.iter_mut().zip(&src[t..t + w]) {
            *a += ft * s.get();
        }
    }
    for (d, &s) in out.iter_mut().zip(acc.iter()) {
        *d = round2(s, r0) as i16;
    }
}

/// `out[c] = Round2(sum of f[t] * inter[(base + t) * stride + c], r1)`,
/// the vertical pass of one row.
fn v_row_scalar(inter: &[i16], stride: usize, base: usize, f: &[i16; 8], r1: u32, out: &mut [i32]) {
    let w = out.len();
    out.fill(0);
    for (t, &ft) in f.iter().enumerate() {
        if ft == 0 {
            continue;
        }
        let ft = ft as i32;
        let row = &inter[(base + t) * stride..(base + t) * stride + w];
        for (a, &s) in out.iter_mut().zip(row) {
            *a += ft * s as i32;
        }
    }
    for d in out.iter_mut() {
        *d = round2(*d, r1);
    }
}

/// [`h_row_scalar`], with AVX2 when `simd`.
#[inline]
fn h_row<P: Pixel>(simd: bool, src: &[P], f: &[i16; 8], r0: u32, out: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    if simd && out.len() >= 8 {
        // SAFETY: The caller saw AVX2 present.
        unsafe { avx2::h_row(src, f, r0, out) };
        return;
    }
    let _ = simd;
    h_row_scalar(src, f, r0, out)
}

/// [`v_row_scalar`], with AVX2 when `simd`.
#[inline]
fn v_row(simd: bool, inter: &[i16], stride: usize, base: usize, f: &[i16; 8], r1: u32, out: &mut [i32]) {
    #[cfg(target_arch = "x86_64")]
    if simd && out.len() >= 8 {
        // SAFETY: The caller saw AVX2 present.
        unsafe { avx2::v_row(inter, stride, base, f, r1, out) };
        return;
    }
    let _ = simd;
    v_row_scalar(inter, stride, base, f, r1, out)
}

/// The horizontal pass of `rows` into `inter` (rows `w` apart).
fn h_rows<P: Pixel>(simd: bool, rows: &[&[P]], f: &[i16; 8], r0: u32, inter: &mut [i16], w: usize) {
    #[cfg(target_arch = "x86_64")]
    if simd && w >= 8 {
        // SAFETY: The caller saw AVX2 present.
        unsafe { avx2::h_rows(rows, f, r0, inter, w) };
        return;
    }
    for (ir, row) in inter.chunks_exact_mut(w).zip(rows) {
        h_row(simd, row, f, r0, ir);
    }
}

/// The vertical pass of `inter` (rows `w` apart) into `out`, output row `r`
/// from rows `r` to `r + 7`.
fn v_rows(simd: bool, inter: &[i16], f: &[i16; 8], r1: u32, out: &mut [i32], w: usize) {
    #[cfg(target_arch = "x86_64")]
    if simd && w >= 8 {
        // SAFETY: The caller saw AVX2 present.
        unsafe { avx2::v_rows(inter, f, r1, out, w) };
        return;
    }
    for (r, o) in out.chunks_exact_mut(w).enumerate() {
        v_row(simd, inter, w, r, f, r1, o);
    }
}

/// AVX2 versions of the 8-tap passes. Pairs of taps are applied with
/// `madd` on interleaved pairs of samples; all sums fit 32 bits and the
/// horizontal results 16 bits, as in the scalar code.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    /// `(f[2k], f[2k + 1])` in each 32-bit lane.
    #[inline(always)]
    fn tap_pairs(f: &[i16; 8]) -> [i32; 4] {
        std::array::from_fn(|k| ((f[2 * k + 1] as i32) << 16) | (f[2 * k] as u16 as i32))
    }

    /// 16 samples as 16-bit lanes. Samples are bytes or 16-bit words.
    #[inline(always)]
    unsafe fn load16<P: Pixel>(p: *const P) -> __m256i {
        unsafe {
            if size_of::<P>() == 1 {
                _mm256_cvtepu8_epi16(_mm_loadu_si128(p as *const __m128i))
            } else {
                _mm256_loadu_si256(p as *const __m256i)
            }
        }
    }

    /// 8 samples as 16-bit lanes.
    #[inline(always)]
    unsafe fn load8<P: Pixel>(p: *const P) -> __m128i {
        unsafe {
            if size_of::<P>() == 1 {
                _mm_cvtepu8_epi16(_mm_loadl_epi64(p as *const __m128i))
            } else {
                _mm_loadu_si128(p as *const __m128i)
            }
        }
    }

    /// [`h_rows`](super::h_rows).
    ///
    /// # Safety
    ///
    /// AVX2 is present.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn h_rows<P: Pixel>(rows: &[&[P]], f: &[i16; 8], r0: u32, inter: &mut [i16], w: usize) {
        for (ir, row) in inter.chunks_exact_mut(w).zip(rows) {
            // SAFETY: AVX2 is present.
            unsafe { h_row(row, f, r0, ir) };
        }
    }

    /// [`v_rows`](super::v_rows).
    ///
    /// # Safety
    ///
    /// AVX2 is present.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn v_rows(inter: &[i16], f: &[i16; 8], r1: u32, out: &mut [i32], w: usize) {
        for (r, o) in out.chunks_exact_mut(w).enumerate() {
            // SAFETY: AVX2 is present.
            unsafe { v_row(inter, w, r, f, r1, o) };
        }
    }

    /// [`h_row_scalar`](super::h_row_scalar).
    ///
    /// # Safety
    ///
    /// AVX2 is present.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn h_row<P: Pixel>(src: &[P], f: &[i16; 8], r0: u32, out: &mut [i16]) {
        let w = out.len();
        assert!(src.len() >= w + 7 && (size_of::<P>() == 1 || size_of::<P>() == 2));
        let tp = tap_pairs(f);
        let s = src.as_ptr();
        let o = out.as_mut_ptr();
        let sh = _mm_cvtsi32_si128(r0 as i32);
        let mut c = 0;
        // SAFETY: Reads end at c + 23 <= w + 7 (16 wide) or c + 15 (8 wide);
        // writes end at c + 16 or c + 8 <= w.
        unsafe {
            let rnd = _mm256_set1_epi32((1 << r0) >> 1);
            while c + 16 <= w {
                let mut lo = rnd;
                let mut hi = rnd;
                for (k, &t) in tp.iter().enumerate() {
                    let fk = _mm256_set1_epi32(t);
                    let a = load16(s.add(c + 2 * k));
                    let b = load16(s.add(c + 2 * k + 1));
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), fk));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), fk));
                }
                let v = _mm256_packs_epi32(_mm256_sra_epi32(lo, sh), _mm256_sra_epi32(hi, sh));
                _mm256_storeu_si256(o.add(c) as *mut __m256i, v);
                c += 16;
            }
            let rnd = _mm_set1_epi32((1 << r0) >> 1);
            while c + 8 <= w {
                let mut lo = rnd;
                let mut hi = rnd;
                for (k, &t) in tp.iter().enumerate() {
                    let fk = _mm_set1_epi32(t);
                    let a = load8(s.add(c + 2 * k));
                    let b = load8(s.add(c + 2 * k + 1));
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(a, b), fk));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(a, b), fk));
                }
                let v = _mm_packs_epi32(_mm_sra_epi32(lo, sh), _mm_sra_epi32(hi, sh));
                _mm_storeu_si128(o.add(c) as *mut __m128i, v);
                c += 8;
            }
        }
        if c < w {
            h_row_scalar(&src[c..], f, r0, &mut out[c..]);
        }
    }

    /// [`v_row_scalar`](super::v_row_scalar).
    ///
    /// # Safety
    ///
    /// AVX2 is present.
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn v_row(inter: &[i16], stride: usize, base: usize, f: &[i16; 8], r1: u32, out: &mut [i32]) {
        let w = out.len();
        assert!(w <= stride && (base + 7) * stride + w <= inter.len());
        let tp = tap_pairs(f);
        let p = inter.as_ptr();
        let o = out.as_mut_ptr();
        let sh = _mm_cvtsi32_si128(r1 as i32);
        let mut c = 0;
        // SAFETY: Reads stay in rows base to base + 7, columns below w; writes
        // below w.
        unsafe {
            let rnd = _mm256_set1_epi32((1 << r1) >> 1);
            while c + 16 <= w {
                let mut lo = rnd;
                let mut hi = rnd;
                for (k, &t) in tp.iter().enumerate() {
                    let fk = _mm256_set1_epi32(t);
                    let a = _mm256_loadu_si256(p.add((base + 2 * k) * stride + c) as *const __m256i);
                    let b = _mm256_loadu_si256(p.add((base + 2 * k + 1) * stride + c) as *const __m256i);
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), fk));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), fk));
                }
                let lo = _mm256_sra_epi32(lo, sh);
                let hi = _mm256_sra_epi32(hi, sh);
                _mm256_storeu_si256(o.add(c) as *mut __m256i, _mm256_permute2x128_si256(lo, hi, 0x20));
                _mm256_storeu_si256(o.add(c + 8) as *mut __m256i, _mm256_permute2x128_si256(lo, hi, 0x31));
                c += 16;
            }
            let rnd = _mm_set1_epi32((1 << r1) >> 1);
            while c + 8 <= w {
                let mut lo = rnd;
                let mut hi = rnd;
                for (k, &t) in tp.iter().enumerate() {
                    let fk = _mm_set1_epi32(t);
                    let a = _mm_loadu_si128(p.add((base + 2 * k) * stride + c) as *const __m128i);
                    let b = _mm_loadu_si128(p.add((base + 2 * k + 1) * stride + c) as *const __m128i);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(a, b), fk));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(a, b), fk));
                }
                _mm_storeu_si128(o.add(c) as *mut __m128i, _mm_sra_epi32(lo, sh));
                _mm_storeu_si128(o.add(c + 4) as *mut __m128i, _mm_sra_epi32(hi, sh));
                c += 8;
            }
        }
        if c < w {
            let mut tmp = [0i32; 8];
            let n = w - c;
            // The scalar pass over the last columns, through a short row.
            for (t, &ft) in f.iter().enumerate() {
                let row = &inter[(base + t) * stride + c..(base + t) * stride + w];
                for (a, &s) in tmp[..n].iter_mut().zip(row) {
                    *a += ft as i32 * s as i32;
                }
            }
            for (d, &s) in out[c..].iter_mut().zip(&tmp[..n]) {
                *d = round2(s, r1);
            }
        }
    }
}

/// The block inter prediction process (7.11.3.4): the `w` x `h` prediction
/// from `pos` into `out` (rows `w` apart). `interp_filter` is
/// `InterpFilters[ candRow ][ candCol ]`. Steps are those of a reference
/// passing [`ref_size_ok`]; `w`, `h` are 1 to 128.
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_inter_prediction<P: Pixel>(
    bufs: &mut FilterBufs<P>,
    src: &RefSrc<'_, P>,
    pos: &ScaledPos,
    w: usize,
    h: usize,
    interp_filter: [u8; 2],
    rnd: Rounding,
    out: &mut [i32],
) {
    let FilterBufs { inter, win } = bufs;
    let fxi = filter_index(interp_filter[1], w);
    let fyi = filter_index(interp_filter[0], h);
    let (r0, r1) = (rnd.inter_round0, rnd.inter_round1);
    let out = &mut out[..w * h];
    let xi = pos.start_x >> SCALE_SUBPEL_BITS;
    let yi = pos.start_y >> SCALE_SUBPEL_BITS;

    if pos.step_x == 1 << SCALE_SUBPEL_BITS && pos.step_y == 1 << SCALE_SUBPEL_BITS {
        let mut rows: [&[P]; MAX_BLOCK + 7] = [&[]; MAX_BLOCK + 7];
        let fx = ((pos.start_x >> 6) & SUBPEL_MASK) as usize;
        let fy = ((pos.start_y >> 6) & SUBPEL_MASK) as usize;
        let kx = &SUBPEL_FILTERS[fxi][fx];
        let ky = &SUBPEL_FILTERS[fyi][fy];
        // A zero fraction is the kernel { 0, 0, 0, 128, 0, 0, 0, 0 }: its
        // pass is a shift, exact with the rounding folded into the other.
        let simd = simd_available();
        match (fx == 0, fy == 0) {
            (true, true) => {
                gather(win, src, xi, w, yi, h, &mut rows);
                let sh = rnd.inter_post_round;
                for (o, row) in out.chunks_exact_mut(w).zip(&rows[..h]) {
                    for (d, s) in o.iter_mut().zip(row.iter()) {
                        *d = s.get() << sh;
                    }
                }
            }
            (false, true) => {
                gather(win, src, xi - 3, w + 7, yi, h, &mut rows);
                let inter = &mut inter[..h * w];
                h_rows(simd, &rows[..h], kx, r0, inter, w);
                let sh = r1 - FILTER_BITS;
                for (d, &s) in out.iter_mut().zip(inter.iter()) {
                    *d = round2(s as i32, sh);
                }
            }
            (true, false) => {
                gather(win, src, xi, w, yi - 3, h + 7, &mut rows);
                let inter = &mut inter[..(h + 7) * w];
                let sh = FILTER_BITS - r0;
                for (ir, row) in inter.chunks_exact_mut(w).zip(&rows[..h + 7]) {
                    for (d, s) in ir.iter_mut().zip(row.iter()) {
                        *d = (s.get() << sh) as i16;
                    }
                }
                v_rows(simd, inter, ky, r1, out, w);
            }
            (false, false) => {
                gather(win, src, xi - 3, w + 7, yi - 3, h + 7, &mut rows);
                let inter = &mut inter[..(h + 7) * w];
                h_rows(simd, &rows[..h + 7], kx, r0, inter, w);
                v_rows(simd, inter, ky, r1, out, w);
            }
        }
        return;
    }

    // Scaled: each column and row has its own position and kernel.
    let last = pos.start_x + pos.step_x * (w as i32 - 1);
    let ncols = ((last >> SCALE_SUBPEL_BITS) - xi + 8) as usize;
    let ih = ((((h as i32 - 1) * pos.step_y + (1 << SCALE_SUBPEL_BITS) - 1) >> SCALE_SUBPEL_BITS) + 8) as usize;
    let simd = simd_available();
    if ncols > MAX_WIN || ih > MAX_WIN {
        out.fill(0);
        return;
    }
    let mut rows: [&[P]; MAX_WIN] = [&[]; MAX_WIN];
    gather(win, src, xi - 3, ncols, yi - 3, ih, &mut rows);
    let mut coff = [0usize; MAX_BLOCK];
    let mut ckern = [0usize; MAX_BLOCK];
    for c in 0..w {
        let p = pos.start_x + pos.step_x * c as i32;
        coff[c] = ((p >> SCALE_SUBPEL_BITS) - xi) as usize;
        ckern[c] = ((p >> 6) & SUBPEL_MASK) as usize;
    }
    if inter.len() < ih * w {
        inter.resize(ih * w, 0);
    }
    let inter = &mut inter[..ih * w];
    for (ir, row) in inter.chunks_exact_mut(w).zip(&rows[..ih]) {
        for (c, d) in ir.iter_mut().enumerate() {
            let f = &SUBPEL_FILTERS[fxi][ckern[c]];
            let s = &row[coff[c]..coff[c] + 8];
            let mut sum = 0;
            for t in 0..8 {
                sum += f[t] as i32 * s[t].get();
            }
            *d = round2(sum, r0) as i16;
        }
    }
    for (r, o) in out.chunks_exact_mut(w).enumerate() {
        let p = (pos.start_y & ((1 << SCALE_SUBPEL_BITS) - 1)) + pos.step_y * r as i32;
        let base = (p >> SCALE_SUBPEL_BITS) as usize;
        let f = &SUBPEL_FILTERS[fyi][((p >> 6) & SUBPEL_MASK) as usize];
        v_row(simd, inter, w, base, f, r1, o);
    }
}

/// `get_relative_dist`.
pub(crate) fn get_relative_dist(oh: &OrderHints, a: u32, b: u32) -> i32 {
    if !oh.enable || oh.bits == 0 {
        return 0;
    }
    let diff = a as i32 - b as i32;
    let m = 1i32 << (oh.bits - 1);
    (diff & (m - 1)) - (diff & m)
}

/// The distance weights process (7.11.3.15): (`FwdWeight`, `BckWeight`)
/// for the references `ref_frame` (`RefFrames[ candRow ][ candCol ]`).
pub(crate) fn distance_weights(oh: &OrderHints, ref_frame: [i8; 2]) -> (i32, i32) {
    const QUANT_DIST_WEIGHT: [[i32; 2]; 4] = [[2, 3], [2, 5], [2, 7], [1, MAX_FRAME_DISTANCE]];
    const QUANT_DIST_LOOKUP: [[i32; 2]; 4] = [[9, 7], [11, 5], [12, 4], [13, 3]];
    let mut dist = [0i32; 2];
    for (d, &rf) in dist.iter_mut().zip(&ref_frame) {
        let h = oh.hints[(rf.max(0) as usize).min(7)];
        *d = get_relative_dist(oh, h, oh.order_hint).abs().clamp(0, MAX_FRAME_DISTANCE);
    }
    let d0 = dist[1];
    let d1 = dist[0];
    let order = (d0 <= d1) as usize;
    if d0 == 0 || d1 == 0 {
        return (QUANT_DIST_LOOKUP[3][order], QUANT_DIST_LOOKUP[3][1 - order]);
    }
    let mut i = 0;
    while i < 3 {
        let c0 = QUANT_DIST_WEIGHT[i][order];
        let c1 = QUANT_DIST_WEIGHT[i][1 - order];
        if order == 1 {
            if d0 * c0 > d1 * c1 {
                break;
            }
        } else if d0 * c0 < d1 * c1 {
            break;
        }
        i += 1;
    }
    (QUANT_DIST_LOOKUP[i][order], QUANT_DIST_LOOKUP[i][1 - order])
}

/// `Subsampled_Size[ MiSize ][ subX ][ subY ]`, for `get_plane_residual_size`.
const SUBSAMPLED_SIZE: [[[u8; 2]; 2]; BLOCK_SIZES] = [
    [[BLOCK_4X4, BLOCK_4X4], [BLOCK_4X4, BLOCK_4X4]],
    [[BLOCK_4X8, BLOCK_4X4], [BLOCK_INVALID, BLOCK_4X4]],
    [[BLOCK_8X4, BLOCK_INVALID], [BLOCK_4X4, BLOCK_4X4]],
    [[BLOCK_8X8, BLOCK_8X4], [BLOCK_4X8, BLOCK_4X4]],
    [[BLOCK_8X16, BLOCK_8X8], [BLOCK_INVALID, BLOCK_4X8]],
    [[BLOCK_16X8, BLOCK_INVALID], [BLOCK_8X8, BLOCK_8X4]],
    [[BLOCK_16X16, BLOCK_16X8], [BLOCK_8X16, BLOCK_8X8]],
    [[BLOCK_16X32, BLOCK_16X16], [BLOCK_INVALID, BLOCK_8X16]],
    [[BLOCK_32X16, BLOCK_INVALID], [BLOCK_16X16, BLOCK_16X8]],
    [[BLOCK_32X32, BLOCK_32X16], [BLOCK_16X32, BLOCK_16X16]],
    [[BLOCK_32X64, BLOCK_32X32], [BLOCK_INVALID, BLOCK_16X32]],
    [[BLOCK_64X32, BLOCK_INVALID], [BLOCK_32X32, BLOCK_32X16]],
    [[BLOCK_64X64, BLOCK_64X32], [BLOCK_32X64, BLOCK_32X32]],
    [[BLOCK_64X128, BLOCK_64X64], [BLOCK_INVALID, BLOCK_32X64]],
    [[BLOCK_128X64, BLOCK_INVALID], [BLOCK_64X64, BLOCK_64X32]],
    [[BLOCK_128X128, BLOCK_128X64], [BLOCK_64X128, BLOCK_64X64]],
    [[BLOCK_4X16, BLOCK_4X8], [BLOCK_INVALID, BLOCK_4X8]],
    [[BLOCK_16X4, BLOCK_INVALID], [BLOCK_8X4, BLOCK_8X4]],
    [[BLOCK_8X32, BLOCK_8X16], [BLOCK_INVALID, BLOCK_4X16]],
    [[BLOCK_32X8, BLOCK_INVALID], [BLOCK_16X8, BLOCK_16X4]],
    [[BLOCK_16X64, BLOCK_16X32], [BLOCK_INVALID, BLOCK_8X32]],
    [[BLOCK_64X16, BLOCK_INVALID], [BLOCK_32X16, BLOCK_32X8]],
];

/// The inter prediction process (7.11.3.1): predicts the region of `c`
/// into `dst` (the plane `c.plane` of the frame), then blends overlapped
/// predictions for an OBMC block.
///
/// The caller guarantees the syntax element ranges, the region inside
/// `dst`'s allocation and owned by this thread, the references of
/// `c.ref_frame` present (or `f.cur` for intra block copy) and
/// `f.grid` holding the above and left neighbours. Returns false, writing
/// nothing, when a reference it needs is missing or breaks the size limits
/// of 7.11.3.3 (a corrupt stream).
pub(crate) fn predict_inter<P: Pixel>(
    s: &mut InterScratch<P>,
    f: &InterFrame<'_, P>,
    b: &InterBlock<'_>,
    dst: PlaneMut<P>,
    c: &InterCall,
) -> bool {
    let (w, h) = (c.w, c.h);
    if w == 0 || h == 0 || w > MAX_BLOCK || h > MAX_BLOCK || c.plane > 2 {
        return false;
    }
    let plane = c.plane;
    let (sub_x, sub_y) = if plane == 0 { (0, 0) } else { (f.subsampling_x, f.subsampling_y) };
    let is_compound = c.ref_frame[1] > INTRA_FRAME;
    let rnd = rounding_variables(is_compound, f.bit_depth);

    if plane == 0 && b.motion_mode == LOCALWARP {
        s.local_valid = false;
        if let Some(p) = warp::warp_estimation(b.cand_list, b.mi_row, b.mi_col, b.mi_size, b.mv) {
            s.local_warp = p;
            s.local_valid = warp::setup_shear(&p).0;
        }
    }

    let InterScratch { preds, bufs, mask, mask_stride, local_warp, local_valid } = s;
    let refs = 1 + is_compound as usize;
    for ref_list in 0..refs {
        let rf = c.ref_frame[ref_list];
        let pred = &mut preds[ref_list][..w * h];
        let mv = c.mv[ref_list];
        if b.use_intrabc {
            let Some(cur) = &f.cur else { return false };
            if !ref_size_ok(f.frame_width, f.frame_height, f.upscaled_width, f.frame_height) {
                return false;
            }
            // Scaling as for a reference of the frame's own size, then the
            // clamp to the whole 4x4 units rather than the frame.
            let pos = motion_vector_scaling(
                sub_x,
                sub_y,
                c.x,
                c.y,
                mv,
                f.frame_width,
                f.frame_height,
                f.upscaled_width,
                f.frame_height,
            );
            let Some(src) = RefSrc::new(cur[plane], f.mi_cols * 4, f.mi_rows * 4, sub_x, sub_y) else {
                return false;
            };
            block_inter_prediction(bufs, &src, &pos, w, h, c.interp_filter, rnd, pred);
            continue;
        }
        if !(LAST_FRAME..=ALTREF_FRAME).contains(&rf) {
            return false;
        }
        let rfi = rf as usize;
        let Some(r) = &f.refs[rfi] else { return false };
        if !ref_size_ok(f.frame_width, f.frame_height, r.upscaled_width, r.frame_height) {
            return false;
        }
        let Some(src) = RefSrc::new(r.planes[plane], r.upscaled_width, r.frame_height, sub_x, sub_y) else {
            return false;
        };
        let global = (b.y_mode == GLOBALMV || b.y_mode == GLOBAL_GLOBALMV) && f.gm_type[rfi] > TRANSLATION;
        let global_valid = global && warp::setup_shear(&f.gm_params[rfi]).0;
        let use_warp = if w < 8 || h < 8 || f.force_integer_mv {
            0
        } else if b.motion_mode == LOCALWARP && *local_valid {
            1
        } else if global
            && !is_scaled(f.frame_width, f.frame_height, r.upscaled_width, r.frame_height)
            && global_valid
        {
            2
        } else {
            0
        };
        if use_warp != 0 {
            let params = if use_warp == 1 { &*local_warp } else { &f.gm_params[rfi] };
            let ws = WarpSetup { params, shear: warp::setup_shear(params).1, sub_x, sub_y, rnd };
            for i8 in 0..=(h - 1) >> 3 {
                for j8 in 0..=(w - 1) >> 3 {
                    warp::block_warp(&ws, &src, c.x, c.y, i8, j8, w, h, pred);
                }
            }
        } else {
            let pos = motion_vector_scaling(
                sub_x,
                sub_y,
                c.x,
                c.y,
                mv,
                f.frame_width,
                f.frame_height,
                r.upscaled_width,
                r.frame_height,
            );
            block_inter_prediction(bufs, &src, &pos, w, h, c.interp_filter, rnd, pred);
        }
    }

    let [p0, p1] = preds;
    let (p0, p1) = (&p0[..w * h], &p1[..w * h]);
    let ct = b.compound_type;
    let masked = is_compound || b.interintra;
    if masked {
        if ct == COMPOUND_WEDGE && plane == 0 {
            if let Some(m) = mask::wedge_mask(b.mi_size, b.wedge_sign, b.wedge_index) {
                let bw = block_w(b.mi_size);
                mask[..m.len()].copy_from_slice(m);
                *mask_stride = bw;
            }
        } else if ct == COMPOUND_INTRA {
            mask::intra_variant_mask(b.interintra_mode, w, h, mask);
            *mask_stride = w;
        } else if ct == COMPOUND_DIFFWTD && plane == 0 {
            mask::difference_weight_mask(p0, p1, w, h, b.mask_type, f.bit_depth, rnd.inter_post_round, mask);
            *mask_stride = w;
        }
    }

    let max = (1i32 << f.bit_depth) - 1;
    let post = rnd.inter_post_round;
    if !is_compound && !b.interintra {
        for (r, p) in p0.chunks_exact(w).enumerate() {
            // SAFETY: The caller's thread owns the block.
            let out = unsafe { dst.row_mut(c.x, c.y + r, w) };
            for (o, &v) in out.iter_mut().zip(p) {
                *o = P::new(v.clamp(0, max));
            }
        }
    } else if ct == COMPOUND_AVERAGE {
        for (r, (a, bb)) in p0.chunks_exact(w).zip(p1.chunks_exact(w)).enumerate() {
            // SAFETY: As above.
            let out = unsafe { dst.row_mut(c.x, c.y + r, w) };
            for ((o, &u), &v) in out.iter_mut().zip(a).zip(bb) {
                *o = P::new(round2(u + v, 1 + post).clamp(0, max));
            }
        }
    } else if ct == COMPOUND_DISTANCE {
        let (fwd, bck) = distance_weights(&f.order_hints, c.ref_frame);
        for (r, (a, bb)) in p0.chunks_exact(w).zip(p1.chunks_exact(w)).enumerate() {
            // SAFETY: As above.
            let out = unsafe { dst.row_mut(c.x, c.y + r, w) };
            for ((o, &u), &v) in out.iter_mut().zip(a).zip(bb) {
                *o = P::new(round2(fwd * u + bck * v, 4 + post).clamp(0, max));
            }
        }
    } else {
        let bs = BlendSetup {
            sub_x,
            sub_y,
            interintra: b.interintra,
            wedge_interintra: b.wedge_interintra,
            post_round: post,
            bit_depth: f.bit_depth,
        };
        let ms = *mask_stride;
        // The chroma blend reads the luma mask at twice its position.
        let (mw, mh) = if bs.interintra && !bs.wedge_interintra {
            (w, h)
        } else {
            (w << sub_x, h << sub_y)
        };
        if mw > ms || (mh - 1) * ms + mw > mask.len() {
            return false;
        }
        mask::mask_blend(&bs, p0, p1, mask, ms, dst, c.x, c.y, w, h);
    }

    if b.motion_mode == OBMC {
        overlapped_motion_compensation(s, f, b, dst, plane, w, h, rnd);
    }
    true
}

/// The overlapped motion compensation process (7.11.3.9) and the overlap
/// blending process (7.11.3.10), for the `w` x `h` block of the plane.
#[allow(clippy::too_many_arguments)]
fn overlapped_motion_compensation<P: Pixel>(
    s: &mut InterScratch<P>,
    f: &InterFrame<'_, P>,
    b: &InterBlock<'_>,
    dst: PlaneMut<P>,
    plane: usize,
    w: usize,
    h: usize,
    rnd: Rounding,
) {
    let (sub_x, sub_y) = if plane == 0 { (0, 0) } else { (f.subsampling_x, f.subsampling_y) };
    let size = b.mi_size as usize;
    let (mi_row, mi_col) = (b.mi_row as usize, b.mi_col as usize);
    let (mi_rows, mi_cols) = (
        (f.mi_rows as usize).min(f.grid.rows),
        (f.mi_cols as usize).min(f.grid.cols),
    );
    let mut overlap = |cand_row: usize, cand_col: usize, x4: usize, y4: usize, pw: usize, ph: usize, pass: usize| {
        let cand = f.grid.get(cand_row, cand_col);
        let rf = cand.ref_frame[0];
        if !(LAST_FRAME..=ALTREF_FRAME).contains(&rf) {
            return;
        }
        let Some(r) = &f.refs[rf as usize] else { return };
        if !ref_size_ok(f.frame_width, f.frame_height, r.upscaled_width, r.frame_height) {
            return;
        }
        let Some(src) = RefSrc::new(r.planes[plane], r.upscaled_width, r.frame_height, sub_x, sub_y) else {
            return;
        };
        let pred_x = (x4 * 4) >> sub_x;
        let pred_y = (y4 * 4) >> sub_y;
        // Neighbours of a valid partition never reach past the block: keep
        // a corrupt one inside it.
        let pw = pw.min(w - (pred_x - ((mi_col * 4) >> sub_x)).min(w));
        let ph = ph.min(h - (pred_y - ((mi_row * 4) >> sub_y)).min(h));
        if pw == 0 || ph == 0 {
            return;
        }
        let pos = motion_vector_scaling(
            sub_x,
            sub_y,
            pred_x,
            pred_y,
            cand.mv[0],
            f.frame_width,
            f.frame_height,
            r.upscaled_width,
            r.frame_height,
        );
        let obmc = &mut s.preds[0][..pw * ph];
        block_inter_prediction(&mut s.bufs, &src, &pos, pw, ph, cand.interp_filter, rnd, obmc);
        let max = (1i32 << f.bit_depth) - 1;
        let m = mask::obmc_mask(if pass == 0 { ph } else { pw });
        for (i, p) in obmc.chunks_exact(pw).enumerate() {
            // SAFETY: The caller's thread owns the block.
            let out = unsafe { dst.row_mut(pred_x, pred_y + i, pw) };
            for (j, (o, &v)) in out.iter_mut().zip(p).enumerate() {
                let m = if pass == 0 { m[i] } else { m[j] } as i32;
                *o = P::new(round2(m * o.get() + (64 - m) * v.clamp(0, max), 6));
            }
        }
    };
    if b.avail_u && mi_row > 0 && mi_row <= mi_rows && SUBSAMPLED_SIZE[size][sub_x as usize][sub_y as usize] >= BLOCK_8X8 {
        let w4 = NUM_4X4_W[size] as usize;
        let mut x4 = mi_col;
        let mut n = 0;
        let limit = 4.min(MI_W_LOG2[size]);
        while n < limit && x4 < mi_cols.min(mi_col + w4) {
            let cand_row = mi_row - 1;
            let cand_col = (x4 | 1).min(mi_cols - 1);
            let step4 = (NUM_4X4_W[f.grid.get(cand_row, cand_col).size as usize] as usize).clamp(2, 16);
            if f.grid.get(cand_row, cand_col).ref_frame[0] > INTRA_FRAME {
                n += 1;
                let pw = w.min((step4 * 4) >> sub_x);
                let ph = (h >> 1).min(32 >> sub_y);
                overlap(cand_row, cand_col, x4, mi_row, pw, ph, 0);
            }
            x4 += step4;
        }
    }
    if b.avail_l && mi_col > 0 && mi_col <= mi_cols {
        let h4 = NUM_4X4_H[size] as usize;
        let mut y4 = mi_row;
        let mut n = 0;
        let limit = 4.min(MI_H_LOG2[size]);
        while n < limit && y4 < mi_rows.min(mi_row + h4) {
            let cand_col = mi_col - 1;
            let cand_row = (y4 | 1).min(mi_rows - 1);
            let step4 = (NUM_4X4_H[f.grid.get(cand_row, cand_col).size as usize] as usize).clamp(2, 16);
            if f.grid.get(cand_row, cand_col).ref_frame[0] > INTRA_FRAME {
                n += 1;
                let pw = (w >> 1).min(32 >> sub_x);
                let ph = h.min((step4 * 4) >> sub_y);
                overlap(cand_row, cand_col, mi_col, y4, pw, ph, 1);
            }
            y4 += step4;
        }
    }
}

/// `Subpel_Filters`: 8-tap kernels by filter index and 1/16 position.
pub(crate) const SUBPEL_FILTERS: [[[i16; 8]; 16]; 6] = [
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [0, 2, -6, 126, 8, -2, 0, 0],
        [0, 2, -10, 122, 18, -4, 0, 0],
        [0, 2, -12, 116, 28, -8, 2, 0],
        [0, 2, -14, 110, 38, -10, 2, 0],
        [0, 2, -14, 102, 48, -12, 2, 0],
        [0, 2, -16, 94, 58, -12, 2, 0],
        [0, 2, -14, 84, 66, -12, 2, 0],
        [0, 2, -14, 76, 76, -14, 2, 0],
        [0, 2, -12, 66, 84, -14, 2, 0],
        [0, 2, -12, 58, 94, -16, 2, 0],
        [0, 2, -12, 48, 102, -14, 2, 0],
        [0, 2, -10, 38, 110, -14, 2, 0],
        [0, 2, -8, 28, 116, -12, 2, 0],
        [0, 0, -4, 18, 122, -10, 2, 0],
        [0, 0, -2, 8, 126, -6, 2, 0],
    ],
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [0, 2, 28, 62, 34, 2, 0, 0],
        [0, 0, 26, 62, 36, 4, 0, 0],
        [0, 0, 22, 62, 40, 4, 0, 0],
        [0, 0, 20, 60, 42, 6, 0, 0],
        [0, 0, 18, 58, 44, 8, 0, 0],
        [0, 0, 16, 56, 46, 10, 0, 0],
        [0, -2, 16, 54, 48, 12, 0, 0],
        [0, -2, 14, 52, 52, 14, -2, 0],
        [0, 0, 12, 48, 54, 16, -2, 0],
        [0, 0, 10, 46, 56, 16, 0, 0],
        [0, 0, 8, 44, 58, 18, 0, 0],
        [0, 0, 6, 42, 60, 20, 0, 0],
        [0, 0, 4, 40, 62, 22, 0, 0],
        [0, 0, 4, 36, 62, 26, 0, 0],
        [0, 0, 2, 34, 62, 28, 2, 0],
    ],
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [-2, 2, -6, 126, 8, -2, 2, 0],
        [-2, 6, -12, 124, 16, -6, 4, -2],
        [-2, 8, -18, 120, 26, -10, 6, -2],
        [-4, 10, -22, 116, 38, -14, 6, -2],
        [-4, 10, -22, 108, 48, -18, 8, -2],
        [-4, 10, -24, 100, 60, -20, 8, -2],
        [-4, 10, -24, 90, 70, -22, 10, -2],
        [-4, 12, -24, 80, 80, -24, 12, -4],
        [-2, 10, -22, 70, 90, -24, 10, -4],
        [-2, 8, -20, 60, 100, -24, 10, -4],
        [-2, 8, -18, 48, 108, -22, 10, -4],
        [-2, 6, -14, 38, 116, -22, 10, -4],
        [-2, 6, -10, 26, 120, -18, 8, -2],
        [-2, 4, -6, 16, 124, -12, 6, -2],
        [0, 2, -2, 8, 126, -6, 2, -2],
    ],
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [0, 0, 0, 120, 8, 0, 0, 0],
        [0, 0, 0, 112, 16, 0, 0, 0],
        [0, 0, 0, 104, 24, 0, 0, 0],
        [0, 0, 0, 96, 32, 0, 0, 0],
        [0, 0, 0, 88, 40, 0, 0, 0],
        [0, 0, 0, 80, 48, 0, 0, 0],
        [0, 0, 0, 72, 56, 0, 0, 0],
        [0, 0, 0, 64, 64, 0, 0, 0],
        [0, 0, 0, 56, 72, 0, 0, 0],
        [0, 0, 0, 48, 80, 0, 0, 0],
        [0, 0, 0, 40, 88, 0, 0, 0],
        [0, 0, 0, 32, 96, 0, 0, 0],
        [0, 0, 0, 24, 104, 0, 0, 0],
        [0, 0, 0, 16, 112, 0, 0, 0],
        [0, 0, 0, 8, 120, 0, 0, 0],
    ],
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [0, 0, -4, 126, 8, -2, 0, 0],
        [0, 0, -8, 122, 18, -4, 0, 0],
        [0, 0, -10, 116, 28, -6, 0, 0],
        [0, 0, -12, 110, 38, -8, 0, 0],
        [0, 0, -12, 102, 48, -10, 0, 0],
        [0, 0, -14, 94, 58, -10, 0, 0],
        [0, 0, -12, 84, 66, -10, 0, 0],
        [0, 0, -12, 76, 76, -12, 0, 0],
        [0, 0, -10, 66, 84, -12, 0, 0],
        [0, 0, -10, 58, 94, -14, 0, 0],
        [0, 0, -10, 48, 102, -12, 0, 0],
        [0, 0, -8, 38, 110, -12, 0, 0],
        [0, 0, -6, 28, 116, -10, 0, 0],
        [0, 0, -4, 18, 122, -8, 0, 0],
        [0, 0, -2, 8, 126, -4, 0, 0],
    ],
    [
        [0, 0, 0, 128, 0, 0, 0, 0],
        [0, 0, 30, 62, 34, 2, 0, 0],
        [0, 0, 26, 62, 36, 4, 0, 0],
        [0, 0, 22, 62, 40, 4, 0, 0],
        [0, 0, 20, 60, 42, 6, 0, 0],
        [0, 0, 18, 58, 44, 8, 0, 0],
        [0, 0, 16, 56, 46, 10, 0, 0],
        [0, 0, 14, 54, 48, 12, 0, 0],
        [0, 0, 12, 52, 52, 12, 0, 0],
        [0, 0, 12, 48, 54, 14, 0, 0],
        [0, 0, 10, 46, 56, 16, 0, 0],
        [0, 0, 8, 44, 58, 18, 0, 0],
        [0, 0, 6, 42, 60, 20, 0, 0],
        [0, 0, 4, 40, 62, 22, 0, 0],
        [0, 0, 4, 36, 62, 26, 0, 0],
        [0, 0, 2, 34, 62, 30, 0, 0],
    ],
];

#[cfg(test)]
mod tests {
    use super::*;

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

    fn random_plane<P: Pixel>(rng: &mut Rng, w: usize, h: usize, bd: u32) -> Plane<P> {
        let mut p = Plane::new(w, h);
        for v in p.data.iter_mut() {
            *v = P::new((rng.next() % (1 << bd)) as i32);
        }
        p
    }

    /// 7.11.3.4 as written, each sample read clamped.
    #[allow(clippy::too_many_arguments)]
    fn spec_block<P: Pixel>(
        r: &Plane<P>,
        last_x: i32,
        last_y: i32,
        pos: &ScaledPos,
        w: usize,
        h: usize,
        filt: [u8; 2],
        rnd: Rounding,
    ) -> Vec<i32> {
        let (x, y, xs, ys) = (pos.start_x, pos.start_y, pos.step_x, pos.step_y);
        let ih = ((((h as i32 - 1) * ys + (1 << 10) - 1) >> 10) + 8) as usize;
        let small = |f: u8, n: usize| -> usize {
            if n <= 4 {
                match f {
                    EIGHTTAP | EIGHTTAP_SHARP => 4,
                    EIGHTTAP_SMOOTH => 5,
                    _ => f as usize,
                }
            } else {
                f as usize
            }
        };
        let fi = small(filt[1], w);
        let mut inter = vec![0i32; ih * w];
        for rr in 0..ih {
            for c in 0..w {
                let p = x + xs * c as i32;
                let mut s = 0;
                for t in 0..8 {
                    let ry = ((y >> 10) + rr as i32 - 3).clamp(0, last_y) as usize;
                    let rx = ((p >> 10) + t as i32 - 3).clamp(0, last_x) as usize;
                    s += SUBPEL_FILTERS[fi][((p >> 6) & 15) as usize][t] as i32 * r.at(rx, ry).get();
                }
                inter[rr * w + c] = round2(s, rnd.inter_round0);
            }
        }
        let fi = small(filt[0], h);
        let mut pred = vec![0i32; w * h];
        for rr in 0..h {
            for c in 0..w {
                let p = (y & 1023) + ys * rr as i32;
                let mut s = 0;
                for t in 0..8 {
                    s += SUBPEL_FILTERS[fi][((p >> 6) & 15) as usize][t] as i32
                        * inter[((p >> 10) as usize + t) * w + c];
                }
                pred[rr * w + c] = round2(s, rnd.inter_round1);
            }
        }
        pred
    }

    const SIZES: [usize; 7] = [2, 4, 8, 16, 32, 64, 128];

    fn check_against_spec<P: Pixel>(bd: u32, seed: u64, scaled: bool) {
        let mut rng = Rng(seed);
        let mut bufs = FilterBufs::<P>::new();
        let mut out = vec![0i32; 128 * 128];
        for _ in 0..300 {
            let pw = rng.range(8, 90) as usize;
            let ph = rng.range(8, 90) as usize;
            let plane = random_plane::<P>(&mut rng, pw, ph, bd);
            let lx = rng.range(0, pw as i32 - 1);
            let ly = rng.range(0, ph as i32 - 1);
            let src = RefSrc { plane: RefPlane::new(&plane), last_x: lx, last_y: ly };
            let w = SIZES[rng.range(0, 6) as usize];
            let h = SIZES[rng.range(0, 6) as usize];
            let mut pos = ScaledPos {
                start_x: rng.range(-200 * 1024, (pw as i32 + 200) * 1024),
                start_y: rng.range(-200 * 1024, (ph as i32 + 200) * 1024),
                step_x: 1024,
                step_y: 1024,
            };
            if rng.next().is_multiple_of(4) {
                // Near the edges.
                pos.start_x = rng.range(-(w as i32 + 8) * 1024, 8 * 1024);
                pos.start_y = rng.range((ly - 8) * 1024, (ly + 8) * 1024);
            }
            if rng.next().is_multiple_of(3) {
                // Whole or zero fractions.
                pos.start_x &= !(rng.range(0, 1) * 1023);
                pos.start_y &= !(rng.range(0, 1) * 1023);
            }
            if scaled {
                pos.step_x = rng.range(512, 2048);
                pos.step_y = rng.range(512, 2048);
            }
            let filt = [rng.range(0, 3) as u8, rng.range(0, 3) as u8];
            let rnd = rounding_variables(rng.next().is_multiple_of(2), bd);
            block_inter_prediction(&mut bufs, &src, &pos, w, h, filt, rnd, &mut out);
            let want = spec_block(&plane, lx, ly, &pos, w, h, filt, rnd);
            assert_eq!(&out[..w * h], &want[..], "{pos:?} {w}x{h} {filt:?} {rnd:?}");
        }
    }

    #[test]
    fn rounding_table() {
        let r = |a, b, c| Rounding { inter_round0: a, inter_round1: b, inter_post_round: c };
        assert_eq!(rounding_variables(false, 8), r(3, 11, 0));
        assert_eq!(rounding_variables(true, 8), r(3, 7, 4));
        assert_eq!(rounding_variables(false, 10), r(3, 11, 0));
        assert_eq!(rounding_variables(true, 10), r(3, 7, 4));
        assert_eq!(rounding_variables(false, 12), r(5, 9, 0));
        assert_eq!(rounding_variables(true, 12), r(5, 7, 2));
    }

    #[test]
    fn kernels_sum_to_128_and_fit_16_bits() {
        for f in SUBPEL_FILTERS.iter().flatten() {
            assert_eq!(f.iter().map(|&v| v as i32).sum::<i32>(), 128);
            let pos: i32 = f.iter().filter(|&&v| v > 0).map(|&v| v as i32).sum();
            let neg: i32 = f.iter().filter(|&&v| v < 0).map(|&v| v as i32).sum();
            for (bd, r0) in [(8, 3), (10, 3), (12, 5)] {
                let max = (1 << bd) - 1;
                assert!(round2(pos * max, r0) <= i16::MAX as i32 && round2(neg * max, r0) >= i16::MIN as i32);
            }
        }
        for f in warp::WARPED_FILTERS.iter() {
            assert_eq!(f.iter().map(|&v| v as i32).sum::<i32>(), 128);
        }
    }

    #[test]
    fn constant_plane_gives_the_constant() {
        let mut rng = Rng(7);
        let mut bufs = FilterBufs::<u16>::new();
        let mut out = vec![0i32; 128 * 128];
        for bd in [8, 10, 12] {
            let v = (1 << bd) - 5;
            let mut plane = Plane::<u16>::new(64, 64);
            plane.data.fill(v as u16);
            let src = RefSrc { plane: RefPlane::new(&plane), last_x: 63, last_y: 63 };
            for _ in 0..100 {
                let pos = ScaledPos {
                    start_x: rng.range(-100_000, 100_000),
                    start_y: rng.range(-100_000, 100_000),
                    step_x: if rng.next().is_multiple_of(2) { 1024 } else { rng.range(600, 2048) },
                    step_y: 1024,
                };
                let (w, h) = (SIZES[rng.range(0, 6) as usize], SIZES[rng.range(0, 6) as usize]);
                let comp = rng.next().is_multiple_of(2);
                let rnd = rounding_variables(comp, bd);
                block_inter_prediction(&mut bufs, &src, &pos, w, h, [rng.range(0, 3) as u8; 2], rnd, &mut out);
                assert!(out[..w * h].iter().all(|&p| p == v << rnd.inter_post_round));
            }
        }
    }

    #[test]
    fn matches_spec_unscaled() {
        check_against_spec::<u8>(8, 1, false);
        check_against_spec::<u16>(10, 2, false);
        check_against_spec::<u16>(12, 3, false);
    }

    #[test]
    fn matches_spec_scaled() {
        check_against_spec::<u8>(8, 4, true);
        check_against_spec::<u16>(10, 5, true);
    }

    #[test]
    fn scaling_of_the_same_size_is_the_motion_vector() {
        let p = motion_vector_scaling(0, 0, 16, 8, Mv::new(-13, 21), 100, 80, 100, 80);
        assert_eq!((p.step_x, p.step_y), (1024, 1024));
        // Plus the rounding offset of half a 1/16 step.
        assert_eq!(p.start_x, (16 << 10) + 21 * 128 + 32);
        assert_eq!(p.start_y, (8 << 10) - 13 * 128 + 32);
        // Chroma of 4:2:0: a luma eighth is a chroma sixteenth.
        let p = motion_vector_scaling(1, 1, 8, 4, Mv::new(3, -5), 100, 80, 100, 80);
        assert_eq!(p.start_x, (8 << 10) + ((-10 >> 1) << 6) + 32);
        assert_eq!(p.start_y, (4 << 10) + ((6 >> 1) << 6) + 32);
        // A reference twice the size steps by 2.
        let p = motion_vector_scaling(0, 0, 0, 0, Mv::ZERO, 100, 80, 200, 160);
        assert_eq!((p.step_x, p.step_y), (2048, 2048));
        assert!(!ref_size_ok(100, 80, 201, 160));
        assert!(is_scaled(100, 80, 200, 160) && !is_scaled(100, 80, 100, 80));
    }

    #[test]
    fn distance_weights_by_hand() {
        let mut oh = OrderHints { hints: [0; 8], order_hint: 7, bits: 7, enable: true };
        oh.hints[LAST_FRAME as usize] = 5;
        oh.hints[BWDREF_FRAME as usize] = 9;
        assert_eq!(distance_weights(&oh, [LAST_FRAME, BWDREF_FRAME]), (7, 9));
        // d0 = 0: the last weights, in the order of the distances.
        oh.hints[BWDREF_FRAME as usize] = 7;
        assert_eq!(distance_weights(&oh, [LAST_FRAME, BWDREF_FRAME]), (3, 13));
        // d0 = 13, d1 = 2: no break, i ends at 3.
        oh.hints[BWDREF_FRAME as usize] = 20;
        assert_eq!(distance_weights(&oh, [LAST_FRAME, BWDREF_FRAME]), (13, 3));
        // d0 = 4, d1 = 2, order 0: 8 < 2 * 5 breaks at i = 1.
        oh.hints[BWDREF_FRAME as usize] = 11;
        assert_eq!(distance_weights(&oh, [LAST_FRAME, BWDREF_FRAME]), (11, 5));
        // Wrapping order hints.
        oh.order_hint = 1;
        oh.hints[LAST_FRAME as usize] = 127;
        assert_eq!(get_relative_dist(&oh, 127, 1), -2);
    }

    struct Setup {
        refs: Vec<Plane<u16>>,
        grid: Vec<BlockInfo>,
        cur: Plane<u16>,
    }

    fn frame<'a>(s: &'a mut Setup, bd: u32, rw: u32, rh: u32) -> (InterFrame<'a, u16>, PlaneMut<u16>) {
        let mut refs: [Option<RefFrame<'a, u16>>; 8] = [None; 8];
        for (i, r) in refs.iter_mut().enumerate().skip(1) {
            let p = RefPlane::new(&s.refs[i % s.refs.len()]);
            *r = Some(RefFrame { planes: [p; 3], upscaled_width: rw, frame_height: rh });
        }
        let grid = Grid::new(&mut s.grid, 32, 32);
        let f = InterFrame {
            refs,
            cur: None,
            grid,
            frame_width: 128,
            frame_height: 128,
            upscaled_width: 128,
            mi_rows: 32,
            mi_cols: 32,
            subsampling_x: 1,
            subsampling_y: 1,
            bit_depth: bd,
            force_integer_mv: false,
            gm_type: [IDENTITY; 8],
            gm_params: [[0, 0, 1 << 16, 0, 0, 1 << 16]; 8],
            order_hints: OrderHints { hints: [0, 1, 2, 3, 4, 9, 10, 11], order_hint: 5, bits: 7, enable: true },
        };
        (f, s.cur.view())
    }

    fn block(mi_size: u8) -> InterBlock<'static> {
        InterBlock {
            mi_row: 8,
            mi_col: 8,
            mi_size,
            avail_u: true,
            avail_l: true,
            y_mode: NEWMV,
            motion_mode: SIMPLE,
            use_intrabc: false,
            compound_type: COMPOUND_AVERAGE,
            wedge_index: 0,
            wedge_sign: 0,
            mask_type: 0,
            interintra: false,
            interintra_mode: 0,
            wedge_interintra: false,
            mv: Mv::ZERO,
            cand_list: &[],
        }
    }

    fn setup(rng: &mut Rng, bd: u32) -> Setup {
        Setup {
            refs: (0..3).map(|_| random_plane::<u16>(rng, 128, 128, bd)).collect(),
            grid: vec![BlockInfo::default(); 32 * 32],
            cur: random_plane::<u16>(rng, 128, 128, bd),
        }
    }

    #[test]
    fn integer_motion_vector_copies() {
        let mut rng = Rng(11);
        let mut st = setup(&mut rng, 10);
        let want: Vec<u16> = st.refs[1].data.clone();
        let (f, dst) = frame(&mut st, 10, 128, 128);
        let mut s = InterScratch::new();
        let b = block(BLOCK_16X16);
        let c = InterCall {
            plane: 0,
            x: 32,
            y: 32,
            w: 16,
            h: 16,
            ref_frame: [LAST_FRAME, NONE],
            mv: [Mv::new(-5 * 8, 7 * 8), Mv::ZERO],
            interp_filter: [EIGHTTAP_SHARP, EIGHTTAP],
        };
        assert!(predict_inter(&mut s, &f, &b, dst, &c));
        for r in 0..16 {
            for col in 0..16 {
                assert_eq!(dst.get(32 + col, 32 + r), want[(27 + r) * 128 + 39 + col]);
            }
        }
    }

    /// The output of 7.11.3.1 for non-warped blocks, as written.
    #[allow(clippy::too_many_arguments)]
    fn spec_output(
        f: &InterFrame<'_, u16>,
        b: &InterBlock<'_>,
        refs: &[Plane<u16>],
        before: &Plane<u16>,
        c: &InterCall,
        luma_mask: &mut Vec<u8>,
    ) -> Vec<i32> {
        let (sx, sy) = if c.plane == 0 { (0, 0) } else { (1, 1) };
        let comp = c.ref_frame[1] > INTRA_FRAME;
        let rnd = rounding_variables(comp, f.bit_depth);
        let mut preds = vec![];
        for l in 0..1 + comp as usize {
            let rf = c.ref_frame[l] as usize;
            let pos = motion_vector_scaling(sx, sy, c.x, c.y, c.mv[l], 128, 128, 128, 128);
            let lx = ((128 + sx) >> sx) as i32 - 1;
            preds.push(spec_block(&refs[rf % refs.len()], lx, lx, &pos, c.w, c.h, c.interp_filter, rnd));
        }
        let (w, h) = (c.w, c.h);
        let max = (1 << f.bit_depth) - 1;
        let clip = |v: i32| v.clamp(0, max);
        let post = rnd.inter_post_round;
        let mut out = vec![0; w * h];
        if !comp && !b.interintra {
            for i in 0..w * h {
                out[i] = clip(preds[0][i]);
            }
            return out;
        }
        if b.compound_type == COMPOUND_AVERAGE {
            for i in 0..w * h {
                out[i] = clip(round2(preds[0][i] + preds[1][i], 1 + post));
            }
            return out;
        }
        if b.compound_type == COMPOUND_DISTANCE {
            let (fw, bw) = distance_weights(&f.order_hints, c.ref_frame);
            for i in 0..w * h {
                out[i] = clip(round2(fw * preds[0][i] + bw * preds[1][i], 4 + post));
            }
            return out;
        }
        let mut mask = vec![0u8; w * h];
        let mut own = false;
        if b.compound_type == COMPOUND_WEDGE && c.plane == 0 {
            mask.copy_from_slice(mask::wedge_mask(b.mi_size, b.wedge_sign, b.wedge_index).unwrap());
            *luma_mask = mask.clone();
        } else if b.compound_type == COMPOUND_INTRA {
            own = true;
            let scale = 128 / w.max(h);
            for i in 0..h {
                for j in 0..w {
                    mask[i * w + j] = match b.interintra_mode {
                        II_V_PRED => mask::II_WEIGHTS_1D[i * scale],
                        II_H_PRED => mask::II_WEIGHTS_1D[j * scale],
                        II_SMOOTH_PRED => mask::II_WEIGHTS_1D[i.min(j) * scale],
                        _ => 32,
                    };
                }
            }
        } else if b.compound_type == COMPOUND_DIFFWTD && c.plane == 0 {
            for i in 0..w * h {
                let d = round2((preds[0][i] - preds[1][i]).abs(), f.bit_depth - 8 + post);
                let m = (38 + d / 16).clamp(0, 64) as u8;
                mask[i] = if b.mask_type != 0 { 64 - m } else { m };
            }
            *luma_mask = mask.clone();
        }
        let lw = w << sx;
        for y in 0..h {
            for x in 0..w {
                let m = if (sx == 0 && sy == 0) || own {
                    if own { mask[y * w + x] } else { luma_mask[y * w + x] }
                } else {
                    let lm = &luma_mask;
                    round2(
                        lm[2 * y * lw + 2 * x] as i32
                            + lm[2 * y * lw + 2 * x + 1] as i32
                            + lm[(2 * y + 1) * lw + 2 * x] as i32
                            + lm[(2 * y + 1) * lw + 2 * x + 1] as i32,
                        2,
                    ) as u8
                } as i32;
                let i = y * w + x;
                out[i] = if b.interintra {
                    let p0 = clip(round2(preds[0][i], post));
                    let p1 = before.at(c.x + x, c.y + y) as i32;
                    round2(m * p1 + (64 - m) * p0, 6)
                } else {
                    clip(round2(m * preds[0][i] + (64 - m) * preds[1][i], 6 + post))
                };
            }
        }
        out
    }

    #[test]
    fn compound_outputs_match_spec() {
        let mut rng = Rng(21);
        for bd in [8, 10, 12] {
            for case in 0..6 {
                for _ in 0..6 {
                    let mut st = setup(&mut rng, bd);
                    let refs: Vec<Plane<u16>> =
                        st.refs.iter().map(|p| Plane { data: p.data.clone(), ..*p }).collect();
                    let before = Plane { data: st.cur.data.clone(), ..st.cur };
                    let (f, dst) = frame(&mut st, bd, 128, 128);
                    let mut s = InterScratch::new();
                    let mut b = block(BLOCK_16X32);
                    let mut c = InterCall {
                        plane: 0,
                        x: 32,
                        y: 32,
                        w: 16,
                        h: 32,
                        ref_frame: [LAST_FRAME, BWDREF_FRAME],
                        mv: [
                            Mv::new(rng.range(-400, 400), rng.range(-400, 400)),
                            Mv::new(rng.range(-400, 400), rng.range(-400, 400)),
                        ],
                        interp_filter: [rng.range(0, 3) as u8, rng.range(0, 3) as u8],
                    };
                    b.wedge_index = rng.range(0, 15) as u8;
                    b.wedge_sign = rng.range(0, 1) as u8;
                    b.mask_type = rng.range(0, 1) as u8;
                    b.interintra_mode = rng.range(0, 3) as u8;
                    match case {
                        0 => c.ref_frame[1] = NONE,
                        1 => b.compound_type = COMPOUND_AVERAGE,
                        2 => b.compound_type = COMPOUND_DISTANCE,
                        3 => b.compound_type = COMPOUND_WEDGE,
                        4 => b.compound_type = COMPOUND_DIFFWTD,
                        _ => {
                            c.ref_frame[1] = INTRA_FRAME;
                            b.interintra = true;
                            b.wedge_interintra = rng.next().is_multiple_of(2);
                            b.compound_type = if b.wedge_interintra { COMPOUND_WEDGE } else { COMPOUND_INTRA };
                        }
                    }
                    let mut lm = vec![];
                    for plane in 0..3 {
                        let (sx, sy) = if plane == 0 { (0, 0) } else { (1, 1) };
                        let cc = InterCall { plane, x: 32 >> sx, y: 32 >> sy, w: 16 >> sx, h: 32 >> sy, ..c };
                        let want = spec_output(&f, &b, &refs, &before, &cc, &mut lm);
                        assert!(predict_inter(&mut s, &f, &b, dst, &cc));
                        for r in 0..cc.h {
                            for col in 0..cc.w {
                                assert_eq!(
                                    dst.get(cc.x + col, cc.y + r) as i32,
                                    want[r * cc.w + col],
                                    "case {case} plane {plane} bd {bd}"
                                );
                            }
                        }
                        // The planes share one test plane: restore it.
                        for r in 0..cc.h {
                            for col in 0..cc.w {
                                dst.set(cc.x + col, cc.y + r, before.at(cc.x + col, cc.y + r));
                            }
                        }
                    }
                }
            }
        }
    }

    fn randomize_grid(rng: &mut Rng, grid: &mut [BlockInfo]) {
        for g in grid.iter_mut() {
            g.size = rng.range(0, BLOCK_SIZES as i32 - 1) as u8;
            g.ref_frame = [rng.range(0, 7) as i8, NONE];
            g.is_inter = g.ref_frame[0] > 0;
            g.mv = [Mv::new(rng.range(-300, 300), rng.range(-300, 300)), Mv::ZERO];
            g.interp_filter = [rng.range(0, 3) as u8, rng.range(0, 3) as u8];
        }
    }

    /// 7.11.3.9 and 7.11.3.10 as written, over `cur`.
    #[allow(clippy::too_many_arguments)]
    fn spec_obmc(
        f: &InterFrame<'_, u16>,
        b: &InterBlock<'_>,
        grid: &[BlockInfo],
        refs: &[Plane<u16>],
        cur: &mut Plane<u16>,
        plane: usize,
        w: usize,
        h: usize,
    ) {
        let (sx, sy) = if plane == 0 { (0, 0) } else { (1usize, 1usize) };
        let rnd = rounding_variables(false, f.bit_depth);
        let max = (1 << f.bit_depth) - 1;
        let size = b.mi_size as usize;
        let (mi_row, mi_col) = (b.mi_row as usize, b.mi_col as usize);
        let mut predict = |cand: &BlockInfo, x4: usize, y4: usize, pw: usize, ph: usize, m: &[u8], pass: usize| {
            let pred_x = (x4 * 4) >> sx;
            let pred_y = (y4 * 4) >> sy;
            let pos = motion_vector_scaling(sx as u32, sy as u32, pred_x, pred_y, cand.mv[0], 128, 128, 128, 128);
            let lx = ((128 + sx) >> sx) as i32 - 1;
            let r = &refs[cand.ref_frame[0] as usize % refs.len()];
            let p = spec_block(r, lx, lx, &pos, pw, ph, cand.interp_filter, rnd);
            for i in 0..ph {
                for j in 0..pw {
                    let mm = if pass == 0 { m[i] } else { m[j] } as i32;
                    let o = cur.at(pred_x + j, pred_y + i) as i32;
                    let v = round2(mm * o + (64 - mm) * p[i * pw + j].clamp(0, max), 6);
                    cur.data[(pred_y + i) * 128 + pred_x + j] = v as u16;
                }
            }
        };
        if b.avail_u && SUBSAMPLED_SIZE[size][sx][sy] >= BLOCK_8X8 {
            let w4 = NUM_4X4_W[size] as usize;
            let mut x4 = mi_col;
            let mut n = 0;
            while n < 4.min(MI_W_LOG2[size]) && x4 < 32.min(mi_col + w4) {
                let cand = grid[(mi_row - 1) * 32 + (x4 | 1)];
                let step4 = (NUM_4X4_W[cand.size as usize] as usize).clamp(2, 16);
                if cand.ref_frame[0] > INTRA_FRAME {
                    n += 1;
                    let pw = w.min((step4 * 4) >> sx);
                    let ph = (h >> 1).min(32 >> sy);
                    predict(&cand, x4, mi_row, pw, ph, mask::obmc_mask(ph), 0);
                }
                x4 += step4;
            }
        }
        if b.avail_l {
            let h4 = NUM_4X4_H[size] as usize;
            let mut y4 = mi_row;
            let mut n = 0;
            while n < 4.min(MI_H_LOG2[size]) && y4 < 32.min(mi_row + h4) {
                let cand = grid[(y4 | 1) * 32 + mi_col - 1];
                let step4 = (NUM_4X4_H[cand.size as usize] as usize).clamp(2, 16);
                if cand.ref_frame[0] > INTRA_FRAME {
                    n += 1;
                    let pw = (w >> 1).min(32 >> sx);
                    let ph = h.min((step4 * 4) >> sy);
                    predict(&cand, mi_col, y4, pw, ph, mask::obmc_mask(pw), 1);
                }
                y4 += step4;
            }
        }
    }

    #[test]
    fn overlapped_prediction_matches_spec() {
        let mut rng = Rng(31);
        for bd in [8, 10] {
            for size in [BLOCK_8X8, BLOCK_16X16, BLOCK_32X16, BLOCK_8X32, BLOCK_64X64, BLOCK_16X64] {
                for _ in 0..8 {
                    let mut st = setup(&mut rng, bd);
                    randomize_grid(&mut rng, &mut st.grid);
                    // Neighbours of one size tile like a valid partition.
                    let nsize = rng.range(0, BLOCK_SIZES as i32 - 1) as u8;
                    st.grid.iter_mut().for_each(|g| g.size = nsize);
                    let grid = st.grid.clone();
                    let refs: Vec<Plane<u16>> =
                        st.refs.iter().map(|p| Plane { data: p.data.clone(), ..*p }).collect();
                    let mut b = block(size);
                    b.mi_row = 4 * rng.range(1, 4) as u32;
                    b.mi_col = 4 * rng.range(1, 4) as u32;
                    let (f, dst) = frame(&mut st, bd, 128, 128);
                    let mut s = InterScratch::new();
                    for plane in 0..3 {
                        let (sx, sy) = if plane == 0 { (0, 0) } else { (1, 1) };
                        let c = InterCall {
                            plane,
                            x: (b.mi_col as usize * 4) >> sx,
                            y: (b.mi_row as usize * 4) >> sy,
                            w: block_w(size) >> sx,
                            h: block_h(size) >> sy,
                            ref_frame: [LAST_FRAME, NONE],
                            mv: [Mv::new(rng.range(-99, 99), rng.range(-99, 99)), Mv::ZERO],
                            interp_filter: [rng.range(0, 3) as u8, rng.range(0, 3) as u8],
                        };
                        b.motion_mode = SIMPLE;
                        assert!(predict_inter(&mut s, &f, &b, dst, &c));
                        let mut want = Plane::<u16>::new(128, 128);
                        for y in 0..128 {
                            for x in 0..128 {
                                want.data[y * 128 + x] = dst.get(x, y);
                            }
                        }
                        spec_obmc(&f, &b, &grid, &refs, &mut want, plane, c.w, c.h);
                        b.motion_mode = OBMC;
                        assert!(predict_inter(&mut s, &f, &b, dst, &c));
                        for y in 0..128 {
                            for x in 0..128 {
                                assert_eq!(dst.get(x, y), want.at(x, y), "{size} plane {plane} at {x},{y}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn global_and_local_warp_are_used() {
        let mut rng = Rng(41);
        let mut st = setup(&mut rng, 8);
        let refs: Vec<Plane<u16>> = st.refs.iter().map(|p| Plane { data: p.data.clone(), ..*p }).collect();
        let (mut f, dst) = frame(&mut st, 8, 128, 128);
        let params = [3 << 16, -(2 << 16), 65536 + 900, -400, 300, 65536 - 700];
        f.gm_type[GOLDEN_FRAME as usize] = AFFINE;
        f.gm_params[GOLDEN_FRAME as usize] = params;
        let mut s = InterScratch::new();
        let mut b = block(BLOCK_32X32);
        b.y_mode = GLOBALMV;
        let rnd = rounding_variables(false, 8);
        for plane in 0..3 {
            let (sx, sy) = if plane == 0 { (0u32, 0u32) } else { (1, 1) };
            let c = InterCall {
                plane,
                x: 32 >> sx,
                y: 32 >> sy,
                w: 32 >> sx,
                h: 32 >> sy,
                ref_frame: [GOLDEN_FRAME, NONE],
                mv: [Mv::ZERO; 2],
                interp_filter: [0; 2],
            };
            assert!(predict_inter(&mut s, &f, &b, dst, &c));
            let ws = WarpSetup { params: &params, shear: warp::setup_shear(&params).1, sub_x: sx, sub_y: sy, rnd };
            let r = &refs[GOLDEN_FRAME as usize % refs.len()];
            let src = RefSrc::new(RefPlane::new(r), 128, 128, sx, sy).unwrap();
            let mut want = vec![0; c.w * c.h];
            for i8 in 0..c.h / 8 {
                for j8 in 0..c.w / 8 {
                    warp::block_warp(&ws, &src, c.x, c.y, i8, j8, c.w, c.h, &mut want);
                }
            }
            for y in 0..c.h {
                for x in 0..c.w {
                    assert_eq!(dst.get(c.x + x, c.y + y) as i32, want[y * c.w + x].clamp(0, 255));
                }
            }
        }
        // A local warp from candidates of a pure translation is that
        // translation; with force_integer_mv the block is not warped.
        b.y_mode = NEWMV;
        b.motion_mode = LOCALWARP;
        b.mv = Mv::new(16, -24);
        let cands = [[27 * 8, 39 * 8, 27 * 8 + 16, 39 * 8 - 24], [39 * 8, 27 * 8, 39 * 8 + 16, 27 * 8 - 24]];
        b.cand_list = &cands;
        let c = InterCall {
            plane: 0,
            x: 32,
            y: 32,
            w: 32,
            h: 32,
            ref_frame: [LAST_FRAME, NONE],
            mv: [b.mv, Mv::ZERO],
            interp_filter: [0; 2],
        };
        assert!(predict_inter(&mut s, &f, &b, dst, &c));
        // The fit's bias terms pull the scale a little below 1.
        assert!(s.local_valid);
        let p = s.local_warp;
        assert!((p[2] - 65536).abs() < 100 && p[3] == 0 && p[4] == 0 && (p[5] - 65536).abs() < 100, "{p:?}");
        // The block centre (47, 47) moves by the motion vector (2, -3).
        assert_eq!(p[2] * 47 + p[0], (47 - 3) << 16);
        assert_eq!(p[5] * 47 + p[1], (47 + 2) << 16);
    }

    #[test]
    #[ignore]
    fn bench_block_inter_prediction() {
        fn run<P: Pixel>(bd: u32) {
            let mut rng = Rng(9);
            let plane = random_plane::<P>(&mut rng, 1920, 1088, bd);
            let src = RefSrc { plane: RefPlane::new(&plane), last_x: 1919, last_y: 1087 };
            let mut bufs = FilterBufs::<P>::new();
            let mut out = vec![0i32; 128 * 128];
            for (w, h) in [(8, 8), (16, 16), (64, 64)] {
                for comp in [false, true] {
                    let rnd = rounding_variables(comp, bd);
                    let n = 2_000_000 / (w * h);
                    let poss: Vec<ScaledPos> = (0..n)
                        .map(|_| ScaledPos {
                            start_x: rng.range(0, (200 - w as i32) << 10),
                            start_y: rng.range(0, (200 - h as i32) << 10),
                            step_x: 1024,
                            step_y: 1024,
                        })
                        .collect();
                    let t = std::time::Instant::now();
                    for pos in &poss {
                        block_inter_prediction(&mut bufs, &src, pos, w, h, [0, 0], rnd, &mut out);
                    }
                    let ns = t.elapsed().as_nanos() as f64 / (n * w * h) as f64;
                    eprintln!("bd {bd} {w}x{h} compound {comp}: {ns:.3} ns/sample");
                }
            }
        }
        run::<u8>(8);
        run::<u16>(10);
    }

    #[test]
    fn simd_kernels_match_scalar() {
        if !simd_available() {
            return;
        }
        fn run<P: Pixel>(bd: u32) {
            let mut rng = Rng(77);
            for w in 1..=128usize {
                for _ in 0..8 {
                    let f = &SUBPEL_FILTERS[rng.range(0, 5) as usize][rng.range(0, 15) as usize];
                    let r0 = if bd == 12 { 5 } else { 3 };
                    let src: Vec<P> = (0..w + 7).map(|_| P::new((rng.next() % (1 << bd)) as i32)).collect();
                    let mut a = vec![0i16; w];
                    let mut b = vec![0i16; w];
                    h_row_scalar(&src, f, r0, &mut a);
                    h_row(true, &src, f, r0, &mut b);
                    assert_eq!(a, b, "h {w}");
                    let stride = w + rng.range(0, 3) as usize;
                    let inter: Vec<i16> = (0..stride * 9).map(|_| rng.range(-6000, 24000) as i16).collect();
                    let base = rng.range(0, 1) as usize;
                    let r1 = [7, 9, 11][rng.range(0, 2) as usize];
                    let mut a = vec![0i32; w];
                    let mut b = vec![0i32; w];
                    v_row_scalar(&inter, stride, base, f, r1, &mut a);
                    v_row(true, &inter, stride, base, f, r1, &mut b);
                    assert_eq!(a, b, "v {w}");
                }
            }
        }
        run::<u8>(8);
        run::<u16>(10);
        run::<u16>(12);
    }

    #[test]
    fn intra_block_copy_reads_the_current_frame() {
        let mut rng = Rng(51);
        let mut st = setup(&mut rng, 8);
        let decoded = random_plane::<u16>(&mut rng, 128, 128, 8);
        let (mut f, dst) = frame(&mut st, 8, 128, 128);
        f.cur = Some([RefPlane::new(&decoded); 3]);
        f.frame_width = 120;
        f.upscaled_width = 120;
        f.frame_height = 100;
        let mut s = InterScratch::new();
        let mut b = block(BLOCK_16X16);
        b.use_intrabc = true;
        b.y_mode = DC_PRED;
        for plane in 0..2 {
            let (sx, sy) = if plane == 0 { (0, 0) } else { (1, 1) };
            let c = InterCall {
                plane,
                x: 64 >> sx,
                y: 64 >> sy,
                w: 16 >> sx,
                h: 16 >> sy,
                ref_frame: [INTRA_FRAME, NONE],
                // Up and left, and past the right edge of the frame (not of
                // its 4x4 units) for chroma.
                mv: [Mv::new(-8 * 40, if plane == 0 { -8 * 30 } else { 8 * 60 + 8 }), Mv::ZERO],
                interp_filter: [BILINEAR; 2],
            };
            assert!(predict_inter(&mut s, &f, &b, dst, &c));
            let pos = motion_vector_scaling(sx, sy, c.x, c.y, c.mv[0], 120, 100, 120, 100);
            let last = ((128 + sx) >> sx) as i32 - 1;
            let want = spec_block(&decoded, last, last, &pos, c.w, c.h, c.interp_filter, rounding_variables(false, 8));
            for y in 0..c.h {
                for x in 0..c.w {
                    assert_eq!(dst.get(c.x + x, c.y + y) as i32, want[y * c.w + x].clamp(0, 255));
                }
            }
        }
    }

    #[test]
    fn extreme_motion_vectors_do_not_panic() {
        let mut rng = Rng(5);
        let mut st = setup(&mut rng, 8);
        randomize_grid(&mut rng, &mut st.grid);
        for (rw, rh) in [(128, 128), (250, 100), (64, 64), (70, 255)] {
            let (f, dst) = frame(&mut st, 8, rw, rh);
            let mut s = InterScratch::new();
            for mode in [SIMPLE, OBMC] {
                let mut b = block(BLOCK_64X64);
                b.mi_row = 0;
                b.mi_col = 16;
                b.motion_mode = mode;
                for mv in [(-32768, -32768), (32767, 32767), (-32768, 32767), (0, 0)] {
                    for plane in 0..3 {
                        let (sx, sy) = if plane == 0 { (0, 0) } else { (1, 1) };
                        let c = InterCall {
                            plane,
                            x: 64 >> sx,
                            y: 0,
                            w: 64 >> sx,
                            h: 64 >> sy,
                            ref_frame: [GOLDEN_FRAME, ALTREF_FRAME],
                            mv: [Mv::new(mv.0, mv.1), Mv::new(mv.1, mv.0)],
                            interp_filter: [EIGHTTAP_SMOOTH, BILINEAR],
                        };
                        predict_inter(&mut s, &f, &b, dst, &c);
                        let c = InterCall { ref_frame: [LAST_FRAME, NONE], ..c };
                        predict_inter(&mut s, &f, &b, dst, &c);
                    }
                }
            }
        }
    }
}
