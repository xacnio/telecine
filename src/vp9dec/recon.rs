//! Prediction and reconstruction: intra edges, motion compensation from
//! the references, scaled or not, and the inverse transforms.

use super::block::uv_tx_size;
use super::tables::*;
use super::{Fail, FrameShared, Mi, PlanePtr};
use crate::vp9::tables::SUBPEL_FILTERS;
use crate::vp9::{intra, txfm, Pixel};

/// What an intra block may use around a transform block.
pub(super) struct Edges {
    pub have_left: bool,
    pub have_above: bool,
    pub not_on_right: bool,
    /// The last column and row of the decoded area.
    pub max_x: usize,
    pub max_y: usize,
}

pub(super) fn predict_intra<P: Pixel>(plane: &PlanePtr<P>, x: usize, y: usize, tx: usize, mode: u8, e: &Edges, bits: u32) {
    let n = 4 << tx;
    let base = 1i32 << (bits - 1);
    let mut above = [P::default(); 65];
    let mut left = [P::default(); 32];
    let (xi, yi) = (x as isize, y as isize);
    if e.have_above {
        let last = if e.not_on_right && tx == 0 { 2 * n } else { n };
        if x + last - 1 <= e.max_x {
            // SAFETY: The row above is decoded and no other thread writes it.
            let row = unsafe { plane.row(xi, yi - 1, last) };
            above[1..=last].copy_from_slice(row);
        } else {
            for i in 0..last {
                above[1 + i] = plane.get((x + i).min(e.max_x) as isize, yi - 1);
            }
        }
        for i in last..2 * n {
            above[1 + i] = above[last];
        }
    } else {
        above[1..=2 * n].fill(P::new(base - 1));
    }
    above[0] = if e.have_above && e.have_left {
        plane.get(xi - 1, yi - 1)
    } else if e.have_above {
        P::new(base + 1)
    } else {
        P::new(base - 1)
    };
    if e.have_left {
        for (i, l) in left[..n].iter_mut().enumerate() {
            *l = plane.get(xi - 1, (y + i).min(e.max_y) as isize);
        }
    } else {
        left[..n].fill(P::new(base + 1));
    }
    let mut pred = [P::default(); 1024];
    intra::predict(mode, n, &above, &left, e.have_left, e.have_above, bits, &mut pred, n);
    for i in 0..n {
        // SAFETY: The block is this thread's to write.
        unsafe { plane.row(xi, yi + i as isize, n) }.copy_from_slice(&pred[i * n..i * n + n]);
    }
}

fn wht(t: &mut [i32], shift: u32) {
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
    t.copy_from_slice(&[a, b, c, d]);
}

/// Adds the residual of the dequantized coefficients to the block.
#[allow(clippy::too_many_arguments)]
pub(super) fn reconstruct<P: Pixel>(
    plane: &PlanePtr<P>,
    x: usize,
    y: usize,
    tx: usize,
    tx_type: u8,
    lossless: bool,
    coef: &mut [i32],
    eob: usize,
    bits: u32,
) {
    let max = (1i32 << bits) - 1;
    if lossless {
        let mut t = [0i32; 16];
        t.copy_from_slice(&coef[..16]);
        for i in 0..4 {
            wht(&mut t[i * 4..i * 4 + 4], 2);
        }
        let mut res = [[0i32; 4]; 4];
        for j in 0..4 {
            let mut col = [t[j], t[4 + j], t[8 + j], t[12 + j]];
            wht(&mut col, 0);
            for i in 0..4 {
                res[i][j] = col[i];
            }
        }
        add(plane, x, y, &res, max);
        return;
    }
    match tx {
        0 => inverse::<P, 4>(plane, x, y, tx_type, coef, eob, max),
        1 => inverse::<P, 8>(plane, x, y, tx_type, coef, eob, max),
        2 => inverse::<P, 16>(plane, x, y, tx_type, coef, eob, max),
        _ => inverse::<P, 32>(plane, x, y, tx_type, coef, eob, max),
    }
}

fn inverse<P: Pixel, const N: usize>(
    plane: &PlanePtr<P>,
    x: usize,
    y: usize,
    tx_type: u8,
    coef: &[i32],
    eob: usize,
    max: i32,
) {
    let mut res = [[0i32; N]; N];
    txfm::inverse(tx_type, coef, eob == 1, &mut res);
    add(plane, x, y, &res, max);
}

/// Adds the residual to the prediction in the frame.
#[inline(always)]
fn add<P: Pixel, const N: usize>(plane: &PlanePtr<P>, x: usize, y: usize, res: &[[i32; N]; N], max: i32) {
    for (i, res) in res.iter().enumerate() {
        // SAFETY: The block is this thread's to write.
        let row: &mut [P; N] = unsafe { plane.row(x as isize, (y + i) as isize, N) }.try_into().unwrap();
        for (p, r) in row.iter_mut().zip(res) {
            *p = P::new((p.get() + r).max(0).min(max));
        }
    }
}

fn q2(v: i32) -> i32 {
    (if v < 0 { v - 1 } else { v + 1 }) / 2
}

fn q4(v: i32) -> i32 {
    (if v < 0 { v - 2 } else { v + 2 }) / 4
}

/// Spec Clip3, which keeps the lower bound when the bounds cross.
pub(super) fn clip3(lo: i32, hi: i32, v: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// Predicts every plane of an inter block from its references.
/// Room for the predictions of one block and the rows filtered between
/// the passes.
pub(super) struct McScratch {
    preds: [[u16; 64 * 64]; 2],
    tmp: [u16; 64 * 135],
}

impl McScratch {
    pub fn new() -> Box<Self> {
        Box::new(Self { preds: [[0; 64 * 64]; 2], tmp: [0; 64 * 135] })
    }
}

pub(super) fn predict_inter<P: Pixel>(
    f: &FrameShared<P>,
    b: &Mi,
    r: usize,
    c: usize,
    scratch: &mut McScratch,
) -> Result<(), Fail> {
    let bsize8 = b.bsize.max(BLOCK_8X8);
    for plane in 0..3 {
        let (ssx, ssy) = if plane > 0 { (f.ss_x, f.ss_y) } else { (0, 0) };
        let psz = SS_SIZE[bsize8 as usize][ssx][ssy];
        if psz == BLOCK_INVALID {
            return Err(Fail);
        }
        let (w4, h4) = (NUM_4X4_WIDE[psz as usize] as usize, NUM_4X4_HIGH[psz as usize] as usize);
        let (bx, by) = ((c * 8) >> ssx, (r * 8) >> ssy);
        if b.bsize < BLOCK_8X8 {
            for y in 0..h4 {
                for x in 0..w4 {
                    let at = Target { plane, x: bx + 4 * x, y: by + 4 * y, w: 4, h: 4, blk: y * w4 + x };
                    predict(f, b, r, c, &at, scratch)?;
                }
            }
        } else {
            predict(f, b, r, c, &Target { plane, x: bx, y: by, w: w4 * 4, h: h4 * 4, blk: 0 }, scratch)?;
        }
    }
    Ok(())
}

/// The part of a plane one prediction covers, and the sub-block whose
/// vectors it takes.
struct Target {
    plane: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    blk: usize,
}

fn predict<P: Pixel>(
    f: &FrameShared<P>,
    b: &Mi,
    r: usize,
    c: usize,
    t: &Target,
    scratch: &mut McScratch,
) -> Result<(), Fail> {
    let Target { plane, x, y, w, h, blk } = *t;
    let (ssx, ssy) = if plane > 0 { (f.ss_x, f.ss_y) } else { (0, 0) };
    let compound = b.ref_frame[1] > 0;
    let max = (1i32 << f.bit_depth) - 1;
    let mut direct = false;
    for list in 0..1 + compound as usize {
        let mvs = &b.mv[list];
        let (mv_row, mv_col) = if plane == 0 || b.bsize >= BLOCK_8X8 || (ssx == 0 && ssy == 0) {
            (mvs[blk].row as i32, mvs[blk].col as i32)
        } else if ssx == 0 {
            (q2(mvs[blk].row as i32 + mvs[blk + 2].row as i32), q2(mvs[blk].col as i32 + mvs[blk + 2].col as i32))
        } else if ssy == 0 {
            (q2(mvs[blk].row as i32 + mvs[blk + 1].row as i32), q2(mvs[blk].col as i32 + mvs[blk + 1].col as i32))
        } else {
            let sum = |g: fn(&super::Mv) -> i16| mvs.iter().map(|m| g(m) as i32).sum::<i32>();
            (q4(sum(|m| m.row)), q4(sum(|m| m.col)))
        };
        let bh = NUM_8X8_HIGH[b.bsize as usize] as i32;
        let bw = NUM_8X8_WIDE[b.bsize as usize] as i32;
        let (ri, ci) = (r as i32, c as i32);
        let to_top = -(ri * 8 * 16) >> ssy;
        let to_bottom = ((f.mi_rows as i32 - bh - ri) * 8 * 16) >> ssy;
        let to_left = -(ci * 8 * 16) >> ssx;
        let to_right = ((f.mi_cols as i32 - bw - ci) * 8 * 16) >> ssx;
        let spel_left = (4 + ((bw * 8) >> ssx)) << 4;
        let spel_top = (4 + ((bh * 8) >> ssy)) << 4;
        let cmv_row = clip3(to_top - spel_top, to_bottom + spel_top - 16, (2 * mv_row) >> ssy);
        let cmv_col = clip3(to_left - spel_left, to_right + spel_left - 16, (2 * mv_col) >> ssx);
        let rf = f.refs[b.ref_frame[list] as usize - 1].as_ref().ok_or(Fail)?;
        if !rf.valid {
            return Err(Fail);
        }
        let pic = rf.pic;
        let filter = &SUBPEL_FILTERS[b.filter.min(3) as usize];
        let data = &pic.planes[plane].data;
        let stride = pic.planes[plane].stride;
        let origin = pic.planes[plane].origin as isize;
        let preds = Rows { ptr: scratch.preds[list].as_mut_ptr(), stride: 64 };
        if !rf.scaled {
            let sx = x as i32 * 16 + cmv_col;
            let sy = y as i32 * 16 + cmv_row;
            let at = origin + (sy >> 4) as isize * stride as isize + (sx >> 4) as isize;
            let fx = &filter[(sx & 15) as usize];
            let fy = &filter[(sy & 15) as usize];
            let (fx, fy) = ((sx & 15 != 0).then_some(fx), (sy & 15 != 0).then_some(fy));
            let src = Source { data, stride, at: at as usize };
            if compound {
                mc(&src, fx, fy, w, h, max, preds, &mut scratch.tmp);
            } else {
                // One prediction goes straight into the frame.
                let dst = &f.cur[plane];
                // SAFETY: The block is this thread's to write; `row` checks
                // its first and last rows.
                let rows = unsafe {
                    dst.row(x as isize, (y + h - 1) as isize, w);
                    Rows { ptr: dst.row(x as isize, y as isize, w).as_mut_ptr(), stride: dst.stride() as usize }
                };
                mc(&src, fx, fy, w, h, max, rows, &mut scratch.tmp);
                direct = true;
            }
        } else {
            let (xs, ys) = (rf.x_scale as i64, rf.y_scale as i64);
            let base_x = (x as i64 * xs) >> 14;
            let base_y = (y as i64 * ys) >> 14;
            let luma_x = (x << ssx) as i64;
            let luma_y = (y << ssy) as i64;
            let frac_x = ((16 * luma_x * xs) >> 14) & 15;
            let frac_y = ((16 * luma_y * ys) >> 14) & 15;
            let dx = ((cmv_col as i64 * xs) >> 14) + frac_x;
            let dy = ((cmv_row as i64 * ys) >> 14) + frac_y;
            let step_x = (16 * xs) >> 14;
            let step_y = (16 * ys) >> 14;
            let last_x = ((pic.width as usize + ssx) >> ssx) as i64 - 1;
            let last_y = ((pic.height as usize + ssy) >> ssy) as i64 - 1;
            let start = ((base_x << 4) + dx, (base_y << 4) + dy);
            let plane_ref = ScaledRef { data, stride, origin, last_x, last_y };
            mc_scaled(&plane_ref, start, (step_x, step_y), w, h, filter, max, &mut scratch.preds[list], &mut scratch.tmp);
        }
    }
    if direct {
        return Ok(());
    }
    let dst = &f.cur[plane];
    match w {
        4 => store::<P, 4>(dst, x, y, h, compound, scratch),
        8 => store::<P, 8>(dst, x, y, h, compound, scratch),
        16 => store::<P, 16>(dst, x, y, h, compound, scratch),
        32 => store::<P, 32>(dst, x, y, h, compound, scratch),
        _ => store::<P, 64>(dst, x, y, h, compound, scratch),
    }
    Ok(())
}

/// Writes the prediction, or the average of two, into the frame.
#[inline(always)]
fn store<P: Pixel, const N: usize>(dst: &PlanePtr<P>, x: usize, y: usize, h: usize, compound: bool, s: &McScratch) {
    for i in 0..h {
        // SAFETY: The block is this thread's to write.
        let row: &mut [P; N] = unsafe { dst.row(x as isize, (y + i) as isize, N) }.try_into().unwrap();
        let p0: &[u16; N] = s.preds[0][i * 64..i * 64 + N].try_into().unwrap();
        if compound {
            let p1: &[u16; N] = s.preds[1][i * 64..i * 64 + N].try_into().unwrap();
            for ((d, &a), &b) in row.iter_mut().zip(p0).zip(p1) {
                *d = P::new((a as i32 + b as i32 + 1) >> 1);
            }
        } else {
            for (d, &a) in row.iter_mut().zip(p0) {
                *d = P::new(a as i32);
            }
        }
    }
}

/// Sums the 8 taps of `k` over `src`, the taps `step` apart, for each of
/// `N` samples in a row.
#[inline(always)]
fn taps<P: Pixel, const N: usize>(k: &[i32; 8], src: &[P], step: usize) -> [i32; N] {
    let mut acc = [0i32; N];
    for (t, &kt) in k.iter().enumerate() {
        let kt = kt as i16 as i32;
        let s: &[P; N] = src[t * step..t * step + N].try_into().unwrap();
        for (a, p) in acc.iter_mut().zip(s) {
            *a += kt * (p.get() as i16 as i32);
        }
    }
    acc
}

#[inline(always)]
fn round_row<O: Pixel, const N: usize>(acc: &[i32; N], max: i32, out: &mut [O; N]) {
    for (o, &a) in out.iter_mut().zip(acc) {
        *o = O::new(((a + 64) >> 7).max(0).min(max));
    }
}

/// Where a block's samples come from: `at` is the one the integer part
/// of its vector points at.
struct Source<'a, P> {
    data: &'a [P],
    stride: usize,
    at: usize,
}

/// Rows a prediction goes to.
struct Rows<O> {
    ptr: *mut O,
    stride: usize,
}

impl<O> Rows<O> {
    /// Row `i`, of `N` samples.
    ///
    /// # Safety
    ///
    /// The row must be in the block the caller may write.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    unsafe fn row<const N: usize>(&self, i: usize) -> &mut [O; N] {
        unsafe { &mut *(self.ptr.add(i * self.stride) as *mut [O; N]) }
    }
}

/// Motion compensation from a reference of the same size, `fx` and `fy`
/// the filters for the fractions that aren't zero.
#[allow(clippy::too_many_arguments)]
fn mc<P: Pixel, O: Pixel>(
    src: &Source<P>,
    fx: Option<&[i32; 8]>,
    fy: Option<&[i32; 8]>,
    w: usize,
    h: usize,
    max: i32,
    out: Rows<O>,
    tmp: &mut [u16; 64 * 135],
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: The CPU has AVX2.
        return unsafe { mc_avx2(src, fx, fy, w, h, max, out, tmp) };
    }
    mc_any(src, fx, fy, w, h, max, out, tmp)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn mc_avx2<P: Pixel, O: Pixel>(
    src: &Source<P>,
    fx: Option<&[i32; 8]>,
    fy: Option<&[i32; 8]>,
    w: usize,
    h: usize,
    max: i32,
    out: Rows<O>,
    tmp: &mut [u16; 64 * 135],
) {
    mc_any(src, fx, fy, w, h, max, out, tmp)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mc_any<P: Pixel, O: Pixel>(
    src: &Source<P>,
    fx: Option<&[i32; 8]>,
    fy: Option<&[i32; 8]>,
    w: usize,
    h: usize,
    max: i32,
    out: Rows<O>,
    tmp: &mut [u16; 64 * 135],
) {
    match w {
        4 => mc_n::<P, O, 4>(src, fx, fy, h, max, out, tmp),
        8 => mc_n::<P, O, 8>(src, fx, fy, h, max, out, tmp),
        16 => mc_n::<P, O, 16>(src, fx, fy, h, max, out, tmp),
        32 => mc_n::<P, O, 32>(src, fx, fy, h, max, out, tmp),
        _ => mc_n::<P, O, 64>(src, fx, fy, h, max, out, tmp),
    }
}

#[inline(always)]
fn mc_n<P: Pixel, O: Pixel, const N: usize>(
    src: &Source<P>,
    fx: Option<&[i32; 8]>,
    fy: Option<&[i32; 8]>,
    h: usize,
    max: i32,
    out: Rows<O>,
    tmp: &mut [u16; 64 * 135],
) {
    let Source { data, stride, at } = *src;
    // SAFETY (each `out.row`): the `h` rows of `N` are the caller's block.
    match (fx, fy) {
        (None, None) => {
            for i in 0..h {
                let s: &[P; N] = data[at + i * stride..at + i * stride + N].try_into().unwrap();
                for (o, p) in unsafe { out.row::<N>(i) }.iter_mut().zip(s) {
                    *o = O::new(p.get());
                }
            }
        }
        (Some(k), None) => {
            for i in 0..h {
                let start = at + i * stride - 3;
                round_row(&taps::<P, N>(k, &data[start..start + N + 7], 1), max, unsafe { out.row::<N>(i) });
            }
        }
        (None, Some(k)) => {
            for i in 0..h {
                let start = at + i * stride - 3 * stride;
                let rows = &data[start..start + 7 * stride + N];
                round_row(&taps::<P, N>(k, rows, stride), max, unsafe { out.row::<N>(i) });
            }
        }
        (Some(kx), Some(ky)) => {
            for (i, t) in tmp.as_chunks_mut::<64>().0.iter_mut().take(h + 7).enumerate() {
                let start = at + i * stride - 3 * stride - 3;
                let t: &mut [u16; N] = (&mut t[..N]).try_into().unwrap();
                round_row(&taps::<P, N>(kx, &data[start..start + N + 7], 1), max, t);
            }
            for i in 0..h {
                let rows = &tmp[i * 64..i * 64 + 7 * 64 + N];
                round_row(&taps::<u16, N>(ky, rows, 64), max, unsafe { out.row::<N>(i) });
            }
        }
    }
}

struct ScaledRef<'a, P> {
    data: &'a [P],
    stride: usize,
    origin: isize,
    last_x: i64,
    last_y: i64,
}

/// Motion compensation from a reference of another size, in sixteenths
/// of a sample, every read kept inside the reference.
#[allow(clippy::too_many_arguments)]
fn mc_scaled<P: Pixel>(
    src: &ScaledRef<P>,
    (sx, sy): (i64, i64),
    (step_x, step_y): (i64, i64),
    w: usize,
    h: usize,
    filter: &[[i32; 8]; 16],
    max: i32,
    out: &mut [u16; 64 * 64],
    tmp: &mut [u16; 64 * 135],
) {
    let round = |s: i32| ((s + 64) >> 7).max(0).min(max) as u16;
    let rows = ((((h as i64 - 1) * step_y + 15) >> 4) + 8) as usize;
    for r in 0..rows {
        let yy = ((sy >> 4) + r as i64 - 3).clamp(0, src.last_y);
        let line = src.origin + yy as isize * src.stride as isize;
        for c in 0..w {
            let p = sx + step_x * c as i64;
            let k = &filter[(p & 15) as usize];
            let mut sum = 0;
            for t in 0..8 {
                let xx = ((p >> 4) + t as i64 - 3).clamp(0, src.last_x);
                sum += k[t] * src.data[(line + xx as isize) as usize].get();
            }
            tmp[r * 64 + c] = round(sum);
        }
    }
    for r in 0..h {
        let p = (sy & 15) + step_y * r as i64;
        let k = &filter[(p & 15) as usize];
        let base = (p >> 4) as usize;
        for c in 0..w {
            let mut sum = 0;
            for t in 0..8 {
                sum += k[t] * tmp[(base + t) * 64 + c] as i32;
            }
            out[r * 64 + c] = round(sum);
        }
    }
}

/// The chroma transform size, for the loop filter.
pub(super) fn plane_tx(mi: &Mi, plane: usize, ssx: usize, ssy: usize) -> usize {
    if plane > 0 { uv_tx_size(mi, ssx, ssy) } else { mi.tx as usize }
}
