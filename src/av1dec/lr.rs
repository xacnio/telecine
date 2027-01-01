//! The loop restoration process: the Wiener and the self-guided filters, per
//! restoration unit, in stripes of 64 luma rows offset 8 rows up.
//!
//! Within its stripe a filter reads the upscaled CDEF output; above and below
//! the stripe it reads at most 2 rows of the upscaled deblocked frame (before
//! CDEF). So each stripe of each plane ([`lr_stripe`]) can run on its own:
//! it writes only its rows of the output.

#![allow(dead_code)]
#![allow(clippy::needless_range_loop)]

use super::common::*;

const FILTER_BITS: u32 = 7;
const SGRPROJ_RST_BITS: u32 = 4;
const SGRPROJ_PRJ_BITS: u32 = 7;
const SGRPROJ_MTABLE_BITS: u32 = 20;
const SGRPROJ_RECIP_BITS: u32 = 12;
const SGRPROJ_SGR_BITS: u32 = 8;

/// `Sgr_Params`: per set, radius and eps of the first pass, then of the
/// second.
const SGR_PARAMS: [[i32; 4]; 16] = [
    [2, 12, 1, 4],
    [2, 15, 1, 6],
    [2, 18, 1, 8],
    [2, 21, 1, 9],
    [2, 24, 1, 10],
    [2, 29, 1, 11],
    [2, 36, 1, 12],
    [2, 45, 1, 13],
    [2, 56, 1, 14],
    [2, 68, 1, 15],
    [0, 0, 1, 5],
    [0, 0, 1, 8],
    [0, 0, 1, 11],
    [0, 0, 1, 14],
    [2, 30, 0, 0],
    [2, 75, 0, 0],
];

/// The parameters of one restoration unit of a plane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LrUnit {
    /// `LrType`: [`RESTORE_NONE`], [`RESTORE_WIENER`] or [`RESTORE_SGRPROJ`].
    pub kind: u8,
    /// `LrWiener[pass][i]`: the 3 coded taps of the vertical (pass 0) and the
    /// horizontal (pass 1) filter; tap 0 is 0 for chroma.
    pub wiener: [[i8; 3]; 2],
    /// `LrSgrSet`: 0 to 15.
    pub sgr_set: u8,
    /// `LrSgrXqd`.
    pub sgr_xqd: [i8; 2],
}

/// Loop restoration of one plane.
#[derive(Clone, Copy)]
pub(crate) struct LrPlane<'a> {
    /// `FrameRestorationType`: [`RESTORE_NONE`] leaves the plane as it is.
    pub frame_type: u8,
    /// `LoopRestorationSize`: 64, 128 or 256, or 32 for 4:2:0 chroma.
    pub unit_size: usize,
    /// The units, `unit_rows()` rows of `unit_cols()`: unit (row, col) at
    /// `row * unit_cols() + col`. Missing units count as [`RESTORE_NONE`].
    pub units: &'a [LrUnit],
}

/// What the loop restoration process takes from the frame header.
pub(crate) struct LrParams<'a> {
    /// `FrameHeight`.
    pub frame_height: usize,
    /// `UpscaledWidth`.
    pub upscaled_width: usize,
    pub sub_x: u32,
    pub sub_y: u32,
    /// `NumPlanes`: 1 or 3.
    pub num_planes: usize,
    /// 8, 10 or 12.
    pub bit_depth: u32,
    pub planes: [LrPlane<'a>; 3],
}

/// `count_units_in_frame`.
pub(crate) fn count_units_in_frame(unit_size: usize, frame_size: usize) -> usize {
    let unit_size = unit_size.max(1);
    ((frame_size + (unit_size >> 1)) / unit_size).max(1)
}

impl LrParams<'_> {
    fn sub(&self, plane: usize) -> (u32, u32) {
        if plane == 0 { (0, 0) } else { (self.sub_x, self.sub_y) }
    }

    /// Width and height of a plane: `Round2(UpscaledWidth, subX)` and
    /// `Round2(FrameHeight, subY)`.
    pub fn plane_size(&self, plane: usize) -> (usize, usize) {
        let (sx, sy) = self.sub(plane);
        ((self.upscaled_width + ((1 << sx) >> 1)) >> sx, (self.frame_height + ((1 << sy) >> 1)) >> sy)
    }

    /// `unitRows` of a plane: `count_units_in_frame(LoopRestorationSize,
    /// Round2(FrameHeight, subY))`.
    pub fn unit_rows(&self, plane: usize) -> usize {
        count_units_in_frame(self.planes[plane].unit_size, self.plane_size(plane).1)
    }

    /// `unitCols` of a plane: `count_units_in_frame(LoopRestorationSize,
    /// Round2(UpscaledWidth, subX))`.
    pub fn unit_cols(&self, plane: usize) -> usize {
        count_units_in_frame(self.planes[plane].unit_size, self.plane_size(plane).0)
    }

    /// Number of stripes, the range of [`lr_stripe`]'s `stripe`: stripe `s`
    /// covers the luma rows `64 * s - 8 .. 64 * s + 56`.
    pub fn stripes(&self) -> usize {
        if self.frame_height == 0 { 0 } else { (self.frame_height + 7) / 64 + 1 }
    }

    /// The rows of a plane a stripe writes, first and last; none when the
    /// first is past the last.
    pub fn stripe_rows(&self, plane: usize, stripe: usize) -> (isize, isize) {
        let (_, sy) = self.sub(plane);
        let (_, ph) = self.plane_size(plane);
        let (start, end) = stripe_bounds(stripe, sy);
        (start.max(0), end.min(ph as isize - 1))
    }
}

/// `StripeStartY` and `StripeEndY`.
fn stripe_bounds(stripe: usize, sub_y: u32) -> (isize, isize) {
    let start = (stripe as isize * 64 - 8) >> sub_y;
    (start, start + (64 >> sub_y) - 1)
}

/// Buffers [`lr_stripe`] works in, kept between calls of a thread.
#[derive(Default)]
pub(crate) struct LrScratch {
    src: Vec<u16>,
    tmp: Vec<i32>,
    a0: Vec<u32>,
    b0: Vec<u32>,
    a1: Vec<u32>,
    b1: Vec<u32>,
    vs_a: Vec<u32>,
    vs_b: Vec<u32>,
    flt0: Vec<i32>,
    flt1: Vec<i32>,
}

impl LrScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Loop restoration of one stripe of one plane: writes the rows
/// [`LrParams::stripe_rows`] of `out` (columns up to the plane width). Reads
/// the same rows of `cdef` (`UpscaledCdefFrame`), and of `curr`
/// (`UpscaledCurrFrame`) the 2 rows above and the 2 below them that lie in
/// the plane. Units of type [`RESTORE_NONE`], and the whole stripe when the
/// plane's `frame_type` is [`RESTORE_NONE`], are copied from `cdef`. `out`
/// is a separate buffer from both inputs; all are at least the plane size.
pub(crate) fn lr_stripe<P: Pixel>(
    cdef: RefPlane<P>,
    curr: RefPlane<P>,
    out: PlaneMut<P>,
    prm: &LrParams,
    plane: usize,
    stripe: usize,
    scratch: &mut LrScratch,
) {
    let (pw, ph) = prm.plane_size(plane);
    let (_, sy) = prm.sub(plane);
    let (start, end) = stripe_bounds(stripe, sy);
    let (ys, ye) = prm.stripe_rows(plane, stripe);
    if pw == 0 || ys > ye {
        return;
    }
    let (ys, n) = (ys as usize, (ye - ys + 1) as usize);
    let lp = &prm.planes[plane];
    if lp.frame_type == RESTORE_NONE {
        copy_rect(cdef, out, 0, pw, ys, n);
        return;
    }
    let unit_size = lp.unit_size.max(1);
    let unit_rows = count_units_in_frame(unit_size, ph);
    let unit_cols = count_units_in_frame(unit_size, pw);
    let luma_y = (stripe * 64).saturating_sub(8);
    let unit_row = (unit_rows - 1).min(((luma_y + 8) >> sy) / unit_size);
    let rows = SrcRows { cdef, curr, start, end, ph };
    for uc in 0..unit_cols {
        let x0 = uc * unit_size;
        if x0 >= pw {
            break;
        }
        let x1 = if uc == unit_cols - 1 { pw } else { ((uc + 1) * unit_size).min(pw) };
        let unit = lp.units.get(unit_row * unit_cols + uc).copied().unwrap_or_default();
        match unit.kind {
            RESTORE_WIENER => {
                rows.fetch(&mut scratch.src, x0, x1, pw, ys, n);
                wiener(&unit, prm.bit_depth, out, x0, x1 - x0, ys, n, scratch);
            }
            RESTORE_SGRPROJ => {
                rows.fetch(&mut scratch.src, x0, x1, pw, ys, n);
                sgr(&unit, prm.bit_depth, out, x0, x1 - x0, ys, n, scratch);
            }
            _ => copy_rect(cdef, out, x0, x1 - x0, ys, n),
        }
    }
}

/// Loop restoration of the whole frame, stripe after stripe of each plane.
pub(crate) fn lr_frame<P: Pixel>(cdef: &[RefPlane<P>], curr: &[RefPlane<P>], out: &[PlaneMut<P>], prm: &LrParams) {
    let mut scratch = LrScratch::new();
    for plane in 0..prm.num_planes.min(3) {
        for stripe in 0..prm.stripes() {
            lr_stripe(cdef[plane], curr[plane], out[plane], prm, plane, stripe, &mut scratch);
        }
    }
}

/// Copies `w` by `n` samples at (x0, y0) from `src` to `out`.
fn copy_rect<P: Pixel>(src: RefPlane<P>, out: PlaneMut<P>, x0: usize, w: usize, y0: usize, n: usize) {
    for y in y0..y0 + n {
        // SAFETY: Only this stripe writes these samples of `out`.
        let dst = unsafe { out.row_mut(x0, y, w) };
        dst.copy_from_slice(&src.row(x0, y)[..w]);
    }
}

/// Where the get source sample process takes rows from, for one stripe.
struct SrcRows<'a, P> {
    cdef: RefPlane<'a, P>,
    curr: RefPlane<'a, P>,
    /// `StripeStartY` and `StripeEndY`.
    start: isize,
    end: isize,
    /// Plane height.
    ph: usize,
}

impl<P: Pixel> SrcRows<'_, P> {
    /// The samples of rows `ys - 3 ..= ys + n + 2` and columns `x0 - 3 ..
    /// x1 + 3`, as the get source sample process returns them, into `src`
    /// (rows of `x1 - x0 + 6`).
    fn fetch(&self, src: &mut Vec<u16>, x0: usize, x1: usize, pw: usize, ys: usize, n: usize) {
        let sw = x1 - x0 + 6;
        src.resize(sw * (n + 6), 0);
        for r in 0..n + 6 {
            let y = (ys as isize + r as isize - 3).clamp(0, self.ph as isize - 1);
            let (plane, y) = if y < self.start {
                (self.curr, y.max(self.start - 2))
            } else if y > self.end {
                (self.curr, y.min(self.end + 2))
            } else {
                (self.cdef, y)
            };
            let row = &plane.row(0, y as usize)[..pw];
            let line = &mut src[r * sw..(r + 1) * sw];
            for k in 0..3 {
                line[k] = row[(x0 + k).saturating_sub(3)].get() as u16;
                line[sw - 3 + k] = row[(x1 + k).min(pw - 1)].get() as u16;
            }
            for (d, s) in line[3..sw - 3].iter_mut().zip(&row[x0..x1]) {
                *d = s.get() as u16;
            }
        }
    }
}

/// The Wiener coefficient process.
fn wiener_coeffs(coeff: [i8; 3]) -> [i32; 7] {
    let mut f = [0; 7];
    f[3] = 128;
    for i in 0..3 {
        let c = coeff[i] as i32;
        f[i] = c;
        f[6 - i] = c;
        f[3] -= 2 * c;
    }
    f
}

/// The Wiener filter process on the `w` by `n` block at (x0, y0), its source
/// samples fetched into `scratch.src`.
#[allow(clippy::too_many_arguments)]
fn wiener<P: Pixel>(
    unit: &LrUnit,
    bit_depth: u32,
    out: PlaneMut<P>,
    x0: usize,
    w: usize,
    y0: usize,
    n: usize,
    scratch: &mut LrScratch,
) {
    let vf = wiener_coeffs(unit.wiener[0]);
    let hf = wiener_coeffs(unit.wiener[1]);
    // The rounding variables for isCompound = 0.
    let (round0, round1) = if bit_depth == 12 { (5, 9) } else { (3, 11) };
    let offset = 1i32 << (bit_depth + FILTER_BITS - round0 - 1);
    let limit = (1i32 << (bit_depth + 1 + FILTER_BITS - round0)) - 1;
    let max_v = (1i32 << bit_depth) - 1;
    let sw = w + 6;
    let src = &scratch.src;
    let tmp = &mut scratch.tmp;
    tmp.resize(w * (n + 6), 0);
    for r in 0..n + 6 {
        let line = &src[r * sw..(r + 1) * sw];
        let dst = &mut tmp[r * w..(r + 1) * w];
        for c in 0..w {
            let t = &line[c..c + 7];
            let s = hf[3] * t[3] as i32
                + hf[0] * (t[0] as i32 + t[6] as i32)
                + hf[1] * (t[1] as i32 + t[5] as i32)
                + hf[2] * (t[2] as i32 + t[4] as i32);
            dst[c] = round2(s, round0).clamp(-offset, limit - offset);
        }
    }
    for r in 0..n {
        // SAFETY: Only this stripe writes these samples of `out`.
        let dst = unsafe { out.row_mut(x0, y0 + r, w) };
        let rows: [&[i32]; 7] = std::array::from_fn(|t| &tmp[(r + t) * w..(r + t + 1) * w]);
        for c in 0..w {
            let s = vf[3] * rows[3][c]
                + vf[0] * (rows[0][c] + rows[6][c])
                + vf[1] * (rows[1][c] + rows[5][c])
                + vf[2] * (rows[2][c] + rows[4][c]);
            dst[c] = P::new(round2(s, round1).clamp(0, max_v));
        }
    }
}

/// `((z << SGRPROJ_SGR_BITS) + z / 2) / (z + 1)` for z below 255, and the
/// values for 0 and 255 up, as the box filter process takes them.
const A2_OF_Z: [i32; 256] = {
    let mut t = [0i32; 256];
    let mut z = 0;
    while z < 256 {
        t[z] = if z >= 255 {
            256
        } else if z == 0 {
            1
        } else {
            (((z << SGRPROJ_SGR_BITS) + z / 2) / (z + 1)) as i32
        };
        z += 1;
    }
    t
};

/// The box filter process, the part that makes A and B, for a radius `R`:
/// for the rows `y0 - 1 ..= y0 + n` and the columns `x0 - 1 ..= x0 + w`
/// (rows of `w + 2` in `a_out` and `b_out`), or only the odd rows when
/// `odd_only`.
///
/// Works on 32 bits, unsigned. With samples of at most 12 bits: the sums of
/// squares are below 25 * 4095^2; `p` is clamped to where `z` reaches 255
/// (from there `A` is 256 anyway), so `p * s` stays below 2^29; and
/// `(256 - a2) * b * oneOverN` is at most 255 * 25 * 4095 * 164 (or
/// 255 * 9 * 4095 * 455), below 2^32 - 2^11.
#[allow(clippy::too_many_arguments)]
fn box_ab<const R: usize>(
    src: &[u16],
    w: usize,
    n: usize,
    y0: usize,
    eps: u32,
    bit_depth: u32,
    odd_only: bool,
    a_out: &mut Vec<u32>,
    b_out: &mut Vec<u32>,
    vs_a: &mut Vec<u32>,
    vs_b: &mut Vec<u32>,
) {
    let sw = w + 6;
    let aw = w + 2;
    a_out.resize(aw * (n + 2), 0);
    b_out.resize(aw * (n + 2), 0);
    vs_a.resize(sw, 0);
    vs_b.resize(sw, 0);
    let nn = ((2 * R + 1) * (2 * R + 1)) as u32;
    let n2e = nn * nn * eps.max(1);
    let s = ((1 << SGRPROJ_MTABLE_BITS) + n2e / 2) / n2e;
    let p_max = ((255u32 << SGRPROJ_MTABLE_BITS) + (1 << (SGRPROJ_MTABLE_BITS - 1))).div_ceil(s);
    let one_over_n = ((1 << SGRPROJ_RECIP_BITS) + nn / 2) / nn;
    let shift = bit_depth - 8;
    let (rnd_a, rnd_b) = ((1u32 << (2 * shift)) >> 1, (1u32 << shift) >> 1);
    for ia in 0..n + 2 {
        // Row y0 - 1 + ia, centred on row ia + 2 of `src`.
        if odd_only && (y0 + ia) & 1 == 1 {
            continue;
        }
        let rows: [&[u16]; 5] = std::array::from_fn(|d| {
            let r = (ia + 2 + d).saturating_sub(R).min(ia + 2 + R);
            &src[r * sw..(r + 1) * sw]
        });
        for k in 0..sw {
            let mut sa = 0;
            let mut sb = 0;
            for d in 0..2 * R + 1 {
                let c = rows[d][k] as u32;
                sa += c * c;
                sb += c;
            }
            vs_a[k] = sa;
            vs_b[k] = sb;
        }
        let arow = &mut a_out[ia * aw..(ia + 1) * aw];
        let brow = &mut b_out[ia * aw..(ia + 1) * aw];
        for ja in 0..aw {
            // Column x0 - 1 + ja, centred on column ja + 2 of `src`.
            let va = &vs_a[ja + 2 - R..ja + 3 + R];
            let vb = &vs_b[ja + 2 - R..ja + 3 + R];
            let mut a = 0;
            let mut b = 0;
            for d in 0..2 * R + 1 {
                a += va[d];
                b += vb[d];
            }
            let a = (a + rnd_a) >> (2 * shift);
            let d = (b + rnd_b) >> shift;
            let p = (a * nn).saturating_sub(d * d).min(p_max);
            let z = (p * s + (1 << (SGRPROJ_MTABLE_BITS - 1))) >> SGRPROJ_MTABLE_BITS;
            let a2 = A2_OF_Z[z.min(255) as usize] as u32;
            let b2 = ((1 << SGRPROJ_SGR_BITS) - a2) * b * one_over_n;
            arow[ja] = a2;
            brow[ja] = (b2 + (1 << (SGRPROJ_RECIP_BITS - 1))) >> SGRPROJ_RECIP_BITS;
        }
    }
}

/// Row `r` of rows of `aw`.
#[inline(always)]
fn row_of(t: &[u32], r: usize, aw: usize) -> &[u32] {
    &t[r * aw..(r + 1) * aw]
}

/// The self guided filter process on the `w` by `n` block at (x0, y0), its
/// source samples fetched into `scratch.src`.
#[allow(clippy::too_many_arguments)]
fn sgr<P: Pixel>(
    unit: &LrUnit,
    bit_depth: u32,
    out: PlaneMut<P>,
    x0: usize,
    w: usize,
    y0: usize,
    n: usize,
    scratch: &mut LrScratch,
) {
    let [r0, e0, r1, e1] = SGR_PARAMS[(unit.sgr_set & 15) as usize];
    let w0 = unit.sgr_xqd[0] as i32;
    let w1 = unit.sgr_xqd[1] as i32;
    let w2 = (1 << SGRPROJ_PRJ_BITS) - w0 - w1;
    let sc = scratch;
    if r0 != 0 {
        box_ab::<2>(&sc.src, w, n, y0, e0 as u32, bit_depth, true, &mut sc.a0, &mut sc.b0, &mut sc.vs_a, &mut sc.vs_b);
    }
    if r1 != 0 {
        box_ab::<1>(&sc.src, w, n, y0, e1 as u32, bit_depth, false, &mut sc.a1, &mut sc.b1, &mut sc.vs_a, &mut sc.vs_b);
    }
    let sw = w + 6;
    let aw = w + 2;
    let max_v = (1i32 << bit_depth) - 1;
    sc.flt0.resize(w, 0);
    sc.flt1.resize(w, 0);
    for i in 0..n {
        let line = &sc.src[(i + 3) * sw + 3..(i + 3) * sw + 3 + w];
        // Rows of A and B above, at and below this one.
        let ia = i + 1;
        if r0 != 0 {
            let row = |t, r| row_of(t, r, aw);
            let flt = &mut sc.flt0[..w];
            if (y0 + i) & 1 == 1 {
                // Only this row has weights: 6 in the middle, 5 beside.
                let (a, b) = (row(&sc.a0, ia), row(&sc.b0, ia));
                for j in 0..w {
                    let aa = 6 * a[j + 1] + 5 * (a[j] + a[j + 2]);
                    let bb = 6 * b[j + 1] + 5 * (b[j] + b[j + 2]);
                    let v = (aa * line[j] as u32 + bb) as i32;
                    flt[j] = round2(v, SGRPROJ_SGR_BITS + 4 - SGRPROJ_RST_BITS);
                }
            } else {
                // The rows above and below, with the same weights.
                let (au, bu) = (row(&sc.a0, ia - 1), row(&sc.b0, ia - 1));
                let (ad, bd) = (row(&sc.a0, ia + 1), row(&sc.b0, ia + 1));
                for j in 0..w {
                    let aa = 6 * (au[j + 1] + ad[j + 1]) + 5 * (au[j] + au[j + 2] + ad[j] + ad[j + 2]);
                    let bb = 6 * (bu[j + 1] + bd[j + 1]) + 5 * (bu[j] + bu[j + 2] + bd[j] + bd[j + 2]);
                    let v = (aa * line[j] as u32 + bb) as i32;
                    flt[j] = round2(v, SGRPROJ_SGR_BITS + 5 - SGRPROJ_RST_BITS);
                }
            }
        }
        if r1 != 0 {
            let row = |t, r| row_of(t, r, aw);
            let (au, am, ad) = (row(&sc.a1, ia - 1), row(&sc.a1, ia), row(&sc.a1, ia + 1));
            let (bu, bm, bd) = (row(&sc.b1, ia - 1), row(&sc.b1, ia), row(&sc.b1, ia + 1));
            let flt = &mut sc.flt1[..w];
            for j in 0..w {
                // Weights 4 on the cross, 3 on the corners.
                let aa = 4 * (am[j + 1] + au[j + 1] + ad[j + 1] + am[j] + am[j + 2])
                    + 3 * (au[j] + au[j + 2] + ad[j] + ad[j + 2]);
                let bb = 4 * (bm[j + 1] + bu[j + 1] + bd[j + 1] + bm[j] + bm[j + 2])
                    + 3 * (bu[j] + bu[j + 2] + bd[j] + bd[j + 2]);
                let v = (aa * line[j] as u32 + bb) as i32;
                flt[j] = round2(v, SGRPROJ_SGR_BITS + 5 - SGRPROJ_RST_BITS);
            }
        }
        // SAFETY: Only this stripe writes these samples of `out`.
        let dst = unsafe { out.row_mut(x0, y0 + i, w) };
        let (f0, f1) = (&sc.flt0[..w], &sc.flt1[..w]);
        for j in 0..w {
            let u = (line[j] as i32) << SGRPROJ_RST_BITS;
            let mut v = w1 * u;
            v += w0 * if r0 != 0 { f0[j] } else { u };
            v += w2 * if r1 != 0 { f1[j] } else { u };
            dst[j] = P::new(round2(v, SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS).clamp(0, max_v));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as u32
        }
        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
        fn range(&mut self, lo: i32, hi: i32) -> i32 {
            lo + self.below((hi - lo + 1) as u32) as i32
        }
    }

    type Frame = Vec<Vec<Vec<i64>>>;

    /// The spec's loop restoration process, over whole planes.
    struct Spec<'a> {
        prm: &'a LrParams<'a>,
        cdef: Frame,
        curr: Frame,
    }

    struct BlockCtx {
        plane: usize,
        stripe_start: i64,
        stripe_end: i64,
        plane_end_x: i64,
        plane_end_y: i64,
    }

    impl Spec<'_> {
        fn run(&self) -> Frame {
            let mut lr = self.cdef.clone();
            let p = self.prm;
            for y in (0..p.frame_height).step_by(4) {
                for x in (0..p.upscaled_width).step_by(4) {
                    for plane in 0..p.num_planes {
                        if p.planes[plane].frame_type != RESTORE_NONE {
                            self.block(&mut lr, plane, y >> 2, x >> 2);
                        }
                    }
                }
            }
            lr
        }

        fn get(&self, b: &BlockCtx, x: i64, y: i64) -> i64 {
            let x = x.min(b.plane_end_x).max(0) as usize;
            let y = y.min(b.plane_end_y).max(0);
            if y < b.stripe_start {
                self.curr[b.plane][y.max(b.stripe_start - 2) as usize][x]
            } else if y > b.stripe_end {
                self.curr[b.plane][y.min(b.stripe_end + 2) as usize][x]
            } else {
                self.cdef[b.plane][y as usize][x]
            }
        }

        fn block(&self, lr: &mut Frame, plane: usize, row: usize, col: usize) {
            let p = self.prm;
            let luma_y = (row * 4) as i64;
            let stripe_num = (luma_y + 8) / 64;
            let (sx, sy) = if plane == 0 { (0, 0) } else { (p.sub_x, p.sub_y) };
            let stripe_start = (-8 + stripe_num * 64) >> sy;
            let stripe_end = stripe_start + (64 >> sy) - 1;
            let unit_size = p.planes[plane].unit_size;
            let r2 = |x: usize, n: u32| if n == 0 { x } else { (x + (1 << (n - 1))) >> n };
            let unit_rows = count_units_in_frame(unit_size, r2(p.frame_height, sy));
            let unit_cols = count_units_in_frame(unit_size, r2(p.upscaled_width, sx));
            let unit_row = (unit_rows - 1).min(((row * 4 + 8) >> sy) / unit_size);
            let unit_col = (unit_cols - 1).min(((col * 4) >> sx) / unit_size);
            let plane_end_x = r2(p.upscaled_width, sx) as i64 - 1;
            let plane_end_y = r2(p.frame_height, sy) as i64 - 1;
            let x = ((col * 4) >> sx) as i64;
            let y = ((row * 4) >> sy) as i64;
            let w = (4i64 >> sx).min(plane_end_x - x + 1);
            let h = (4i64 >> sy).min(plane_end_y - y + 1);
            let b = BlockCtx { plane, stripe_start, stripe_end, plane_end_x, plane_end_y };
            let unit = p.planes[plane].units[unit_row * unit_cols + unit_col];
            match unit.kind {
                RESTORE_WIENER => self.wiener(lr, &b, &unit, x, y, w, h),
                RESTORE_SGRPROJ => self.sgr(lr, &b, &unit, x, y, w, h),
                _ => {}
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn wiener(&self, lr: &mut Frame, b: &BlockCtx, unit: &LrUnit, x: i64, y: i64, w: i64, h: i64) {
            let bd = self.prm.bit_depth as i64;
            let round0 = if bd == 12 { 5 } else { 3 };
            let round1 = if bd == 12 { 9 } else { 11 };
            let coef = |c: [i8; 3]| {
                let mut f = [0i64; 7];
                f[3] = 128;
                for i in 0..3 {
                    f[i] = c[i] as i64;
                    f[6 - i] = c[i] as i64;
                    f[3] -= 2 * c[i] as i64;
                }
                f
            };
            let vf = coef(unit.wiener[0]);
            let hf = coef(unit.wiener[1]);
            let r2 = |x: i64, n: i64| (x + (1 << (n - 1))) >> n;
            let offset = 1i64 << (bd + 7 - round0 - 1);
            let limit = (1i64 << (bd + 1 + 7 - round0)) - 1;
            let mut inter = vec![vec![0i64; w as usize]; (h + 6) as usize];
            for r in 0..h + 6 {
                for c in 0..w {
                    let mut s = 0;
                    for t in 0..7 {
                        s += hf[t as usize] * self.get(b, x + c + t - 3, y + r - 3);
                    }
                    inter[r as usize][c as usize] = r2(s, round0).clamp(-offset, limit - offset);
                }
            }
            for r in 0..h {
                for c in 0..w {
                    let mut s = 0;
                    for t in 0..7 {
                        s += vf[t] * inter[r as usize + t][c as usize];
                    }
                    lr[b.plane][(y + r) as usize][(x + c) as usize] = r2(s, round1).clamp(0, (1 << bd) - 1);
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn box_filter(&self, b: &BlockCtx, x: i64, y: i64, w: i64, h: i64, set: usize, pass: usize) -> Vec<Vec<i64>> {
            let r = SGR_PARAMS[set][pass * 2] as i64;
            let eps = SGR_PARAMS[set][pass * 2 + 1] as i64;
            let bd = self.prm.bit_depth as i64;
            let r2 = |x: i64, n: i64| if n == 0 { x } else { (x + (1 << (n - 1))) >> n };
            let n = (2 * r + 1) * (2 * r + 1);
            let n2e = n * n * eps;
            let s = ((1 << 20) + n2e / 2) / n2e;
            let mut aa = vec![vec![0i64; (w + 2) as usize]; (h + 2) as usize];
            let mut bb = aa.clone();
            for i in -1..h + 1 {
                for j in -1..w + 1 {
                    let mut a = 0;
                    let mut bs = 0;
                    for dy in -r..=r {
                        for dx in -r..=r {
                            let c = self.get(b, x + j + dx, y + i + dy);
                            a += c * c;
                            bs += c;
                        }
                    }
                    let a = r2(a, 2 * (bd - 8));
                    let d = r2(bs, bd - 8);
                    let p = (a * n - d * d).max(0);
                    let z = r2(p * s, 20);
                    let a2 = if z >= 255 {
                        256
                    } else if z == 0 {
                        1
                    } else {
                        ((z << 8) + (z / 2)) / (z + 1)
                    };
                    let one_over_n = ((1 << 12) + (n / 2)) / n;
                    let b2 = ((1 << 8) - a2) * bs * one_over_n;
                    aa[(i + 1) as usize][(j + 1) as usize] = a2;
                    bb[(i + 1) as usize][(j + 1) as usize] = r2(b2, 12);
                }
            }
            let mut f = vec![vec![0i64; w as usize]; h as usize];
            for i in 0..h {
                let shift = if pass == 0 && (i & 1) == 1 { 4 } else { 5 };
                for j in 0..w {
                    let mut a = 0;
                    let mut bs = 0;
                    for dy in -1..=1i64 {
                        for dx in -1..=1i64 {
                            let weight = if pass == 0 {
                                if ((i + dy) & 1) != 0 {
                                    if dx == 0 { 6 } else { 5 }
                                } else {
                                    0
                                }
                            } else if dx == 0 || dy == 0 {
                                4
                            } else {
                                3
                            };
                            a += weight * aa[(i + dy + 1) as usize][(j + dx + 1) as usize];
                            bs += weight * bb[(i + dy + 1) as usize][(j + dx + 1) as usize];
                        }
                    }
                    let v = a * self.cdef[b.plane][(y + i) as usize][(x + j) as usize] + bs;
                    f[i as usize][j as usize] = r2(v, 8 + shift - 4);
                }
            }
            f
        }

        #[allow(clippy::too_many_arguments)]
        fn sgr(&self, lr: &mut Frame, b: &BlockCtx, unit: &LrUnit, x: i64, y: i64, w: i64, h: i64) {
            let set = unit.sgr_set as usize;
            let r0 = SGR_PARAMS[set][0];
            let r1 = SGR_PARAMS[set][2];
            let flt0 = if r0 != 0 { self.box_filter(b, x, y, w, h, set, 0) } else { vec![] };
            let flt1 = if r1 != 0 { self.box_filter(b, x, y, w, h, set, 1) } else { vec![] };
            let w0 = unit.sgr_xqd[0] as i64;
            let w1 = unit.sgr_xqd[1] as i64;
            let w2 = 128 - w0 - w1;
            let bd = self.prm.bit_depth;
            for i in 0..h as usize {
                for j in 0..w as usize {
                    let u = self.cdef[b.plane][y as usize + i][x as usize + j] << 4;
                    let mut v = w1 * u;
                    v += if r0 != 0 { w0 * flt0[i][j] } else { w0 * u };
                    v += if r1 != 0 { w2 * flt1[i][j] } else { w2 * u };
                    let s = (v + (1 << 10)) >> 11;
                    lr[b.plane][y as usize + i][x as usize + j] = s.clamp(0, (1 << bd) - 1);
                }
            }
        }
    }

    fn random_plane(rng: &mut Rng, w: usize, h: usize, bd: u32) -> Vec<Vec<i64>> {
        let max = (1i64 << bd) - 1;
        let kind = rng.below(5);
        let base = rng.below(max as u32 + 1) as i64;
        (0..h)
            .map(|y| {
                (0..w)
                    .map(|x| match kind {
                        0 => rng.below(max as u32 + 1) as i64,
                        1 => (base + ((x + 2 * y) as i64 % 17 - 8) * (max >> 5) + rng.below(16) as i64).clamp(0, max),
                        // The extremes: flat at the top, or a checkerboard.
                        2 => max,
                        3 => {
                            if (x + y) & 1 == 0 { 0 } else { max }
                        }
                        _ => {
                            if rng.below(8) == 0 {
                                if rng.below(2) == 0 { 0 } else { max }
                            } else {
                                base
                            }
                        }
                    })
                    .collect()
            })
            .collect()
    }

    fn random_unit(rng: &mut Rng, plane: usize, frame_type: u8) -> LrUnit {
        let kind = match frame_type {
            RESTORE_SWITCHABLE => rng.below(3) as u8,
            t => {
                if rng.below(5) == 0 {
                    RESTORE_NONE
                } else {
                    t
                }
            }
        };
        let mut u = LrUnit { kind, ..Default::default() };
        // Wiener_Taps_Min/Max and Sgrproj_Xqd_Min/Max.
        for pass in 0..2 {
            let t0 = if plane > 0 { 0 } else { rng.range(-5, 10) as i8 };
            u.wiener[pass] = [t0, rng.range(-23, 8) as i8, rng.range(-17, 46) as i8];
        }
        u.sgr_set = rng.below(16) as u8;
        u.sgr_xqd = [rng.range(-96, 31) as i8, rng.range(-32, 95) as i8];
        if SGR_PARAMS[u.sgr_set as usize][0] == 0 {
            u.sgr_xqd[0] = 0;
        }
        if SGR_PARAMS[u.sgr_set as usize][2] == 0 {
            u.sgr_xqd[1] = (128 - u.sgr_xqd[0] as i32).clamp(-32, 95) as i8;
        }
        u
    }

    fn to_plane<P: Pixel>(v: &[Vec<i64>], w: usize, h: usize) -> Plane<P> {
        let mut p = Plane::new(w, h);
        for y in 0..v.len() {
            for x in 0..v[y].len() {
                p.data[y * p.stride + x] = P::new(v[y][x] as i32);
            }
        }
        p
    }

    #[allow(clippy::too_many_arguments)]
    fn run_case<P: Pixel>(
        rng: &mut Rng,
        width: usize,
        height: usize,
        sub: (u32, u32),
        num_planes: usize,
        bd: u32,
        types: [u8; 3],
        sizes: [usize; 3],
    ) {
        let mut units: Vec<Vec<LrUnit>> = vec![Vec::new(); 3];
        let mut prm = LrParams {
            frame_height: height,
            upscaled_width: width,
            sub_x: sub.0,
            sub_y: sub.1,
            num_planes,
            bit_depth: bd,
            planes: [LrPlane { frame_type: 0, unit_size: 64, units: &[] }; 3],
        };
        for p in 0..num_planes {
            prm.planes[p].frame_type = types[p];
            prm.planes[p].unit_size = sizes[p];
            let n = prm.unit_rows(p) * prm.unit_cols(p);
            units[p] = (0..n).map(|_| random_unit(rng, p, types[p])).collect();
        }
        let prm = LrParams {
            planes: std::array::from_fn(|p| LrPlane { units: &units[p], ..prm.planes[p] }),
            ..prm
        };
        let mut cdef = Vec::new();
        let mut curr = Vec::new();
        let (mut pc, mut pu, mut po) = (Vec::new(), Vec::new(), Vec::new());
        for p in 0..num_planes {
            let (w, h) = prm.plane_size(p);
            let c = random_plane(rng, w, h, bd);
            // The deblocked frame differs from the CDEF output in places.
            let mut d = c.clone();
            for row in d.iter_mut() {
                for v in row.iter_mut() {
                    if rng.below(3) == 0 {
                        *v = rng.below(1 << bd) as i64;
                    }
                }
            }
            pc.push(to_plane::<P>(&c, w + 7, h + 2));
            pu.push(to_plane::<P>(&d, w + 1, h));
            po.push(Plane::<P>::new(w + 3, h + 1));
            cdef.push(c);
            curr.push(d);
        }
        let want = Spec { prm: &prm, cdef, curr }.run();
        let rc: Vec<RefPlane<P>> = pc.iter().map(RefPlane::new).collect();
        let ru: Vec<RefPlane<P>> = pu.iter().map(RefPlane::new).collect();
        let vo: Vec<PlaneMut<P>> = po.iter_mut().map(|p| p.view()).collect();
        lr_frame(&rc, &ru, &vo, &prm);
        for p in 0..num_planes {
            for (y, row) in want[p].iter().enumerate() {
                for (x, &v) in row.iter().enumerate() {
                    assert_eq!(
                        po[p].at(x, y).get() as i64,
                        v,
                        "plane {p} ({x}, {y}) of {width}x{height} sub {sub:?} bd {bd} types {types:?} sizes {sizes:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn unit_counts() {
        assert_eq!(count_units_in_frame(64, 1), 1);
        assert_eq!(count_units_in_frame(64, 31), 1);
        assert_eq!(count_units_in_frame(64, 95), 1);
        assert_eq!(count_units_in_frame(64, 96), 2);
        assert_eq!(count_units_in_frame(256, 1920), 8);
        assert_eq!(count_units_in_frame(256, 1080), 4);
        assert_eq!(count_units_in_frame(32, 540), 17);
        assert_eq!(count_units_in_frame(128, 0), 1);
    }

    #[test]
    fn matches_spec() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let dims = [(16, 16), (70, 57), (131, 121), (97, 200), (260, 136), (33, 9)];
        for (k, &(w, h)) in dims.iter().enumerate() {
            for (sub, uv_shift) in [((1, 1), 0), ((1, 1), 1), ((1, 0), 0), ((0, 0), 0)] {
                let luma = 64usize << (k % 3);
                let sizes = [luma, luma >> uv_shift, luma >> uv_shift];
                let t = [RESTORE_WIENER, RESTORE_SGRPROJ, RESTORE_SWITCHABLE];
                let types = [t[k % 3], t[(k + 1) % 3], t[(k + 2) % 3]];
                run_case::<u8>(&mut rng, w, h, sub, 3, 8, types, sizes);
                run_case::<u16>(&mut rng, w, h, sub, 3, 10, types, sizes);
                run_case::<u16>(&mut rng, w, h, sub, 3, 12, types, sizes);
            }
        }
    }

    #[test]
    fn none_and_monochrome() {
        let mut rng = Rng(99);
        for &(w, h) in &[(1, 1), (2, 3), (16, 16), (65, 130)] {
            let t = [RESTORE_NONE, RESTORE_SWITCHABLE, RESTORE_NONE];
            run_case::<u8>(&mut rng, w, h, (1, 1), 3, 8, t, [64, 32, 32]);
            run_case::<u8>(&mut rng, w, h, (1, 1), 1, 8, [RESTORE_SWITCHABLE; 3], [64; 3]);
            run_case::<u16>(&mut rng, w, h, (1, 1), 1, 12, [RESTORE_SGRPROJ; 3], [128; 3]);
            run_case::<u16>(&mut rng, w, h, (0, 0), 3, 10, [RESTORE_WIENER; 3], [256; 3]);
        }
    }
}
