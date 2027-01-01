//! The deblocking loop filter: which edges of the transform and prediction
//! blocks are filtered and how strongly, and the narrow and wide sample
//! filters.
//!
//! # Filtering by bands of 64 luma rows
//!
//! The specification filters, plane by plane, all vertical edges of the
//! frame and then all horizontal edges. Here band k (luma rows 64k to
//! 64k + 63; in a plane `(64k) >> sub_y` up to `(64k + 64) >> sub_y`) is
//! filtered with its vertical edges (pass 0), then its horizontal edges
//! (pass 1), for band 0, 1, 2, ... That gives the same samples, for inputs
//! as the specification makes them:
//!
//! 1. A transform block of height (width) H starts at a multiple of H in
//!    its plane: blocks start at a multiple of their size and transform
//!    blocks at a multiple of theirs within the block. H is at most 64 in
//!    luma and 32 in chroma, so a transform block never crosses a band.
//! 2. An edge is filtered only where the q side starts a transform block
//!    (`isTxEdge`), and `filterSize` is at most the size of the transform
//!    blocks on both sides. The filters of size 4, 6 (chroma 8), 8 and 16
//!    read R = 2, 3, 4, 7 samples on each side and write fewer, so R is at
//!    most half of either transform block: the samples one edge reads or
//!    writes (its footprint) lie in the two halves of the transform blocks
//!    next to it, and the footprints of two edges of one pass never meet.
//!    Filterings with disjoint footprints commute, so within a pass the
//!    order of edges does not matter.
//! 3. A vertical edge filters along a row: pass 0 of band k reads and writes
//!    only rows of band k. A horizontal edge of band k has its q side inside
//!    one transform block, inside band k (1), and its p side at most 7 rows
//!    above it: pass 1 of band k reads and writes only rows from
//!    `start_k - 7` to `end_k - 1` (plane rows).
//!
//! Band order runs P0(0) P1(0) P0(1) P1(1) ... where P0(j) is pass 0 of band
//! j. P1(k) and P0(j) for j > k have disjoint footprints (3: P1(k) stays
//! above `end_k`, P0(j) below `start_j >= end_k`), so each P0 can be moved
//! in front of every earlier P1 without changing the result, which gives
//! P0(0) P0(1) ... P1(0) P1(1) ...: all vertical edges, then all horizontal
//! ones, the order of the specification (2 makes the order inside each pass
//! irrelevant). Planes do not share samples, so their order does not matter.
//!
//! The code also skips any edge whose footprint would leave those rows or
//! the plane; with inputs as the specification makes them that never
//! happens, with others it keeps every access inside the rows named above.
//!
//! # Scheduling
//!
//! - [`filter_row`] of band k reads and writes plane rows `start_k - 7` to
//!   `end_k - 1`. Call it after `filter_row` of band k - 1 has returned,
//!   with no other thread touching those rows (so band k + 1 waits for k).
//! - [`filter_row_pass`] of band k, pass 0, touches rows `start_k` to
//!   `end_k - 1` only: the bands' pass 0 may all run at once.
//! - [`filter_row_pass`] of band k, pass 1, touches rows `start_k - 7` to
//!   `end_k - 1`. It needs pass 0 of bands k - 1 and k done and must not
//!   run at the same time as pass 0 of k - 1 or k or pass 1 of k - 1 or
//!   k + 1. The pass-1 bands may run in any order (e.g. the even bands at
//!   once, then the odd ones), by 2 above.
//!
//! The filtered rows must no longer be needed unfiltered by the decoding
//! (intra prediction of the rows below reads the last row of a band).
//!
//! # Inputs
//!
//! - `blocks`: the [`BlockInfo`] of each 4x4 luma unit, `MiRows` rows of
//!   `MiCols`, row-major (`blocks[row * mi_cols + col]`). Used: `size`,
//!   `skip`, `ref_frame[0]`, `y_mode`, `segment_id`, `delta_lf`.
//! - `tx_sizes[plane]`: `LoopfilterTxSizes[plane]`, row-major with
//!   `(mi_rows + sub_y) >> sub_y` rows of `(mi_cols + sub_x) >> sub_x`
//!   entries (luma: `mi_rows` rows of `mi_cols`), indexed
//!   `[(row >> sub_y) * ((mi_cols + sub_x) >> sub_x) + (col >> sub_x)]` with
//!   row and col in luma 4x4 units. Planes 1 and 2 may share one slice.
//! - `planes`: `num_planes` planes, at least `mi_cols * 4 >> sub_x` by
//!   `mi_rows * 4 >> sub_y` samples (whole superblocks as allocated).
//!
//! Values out of the specification's ranges do not panic (sizes and modes
//! are clamped, edges that do not fit are skipped) but filter differently.

#![allow(dead_code)]
#![allow(clippy::needless_range_loop)]

use super::common::*;

const MAX_LOOP_FILTER: i32 = 63;

/// The frame header values the loop filter uses.
#[derive(Clone, Debug, Default)]
pub(crate) struct LfParams {
    /// `loop_filter_level[0..4]`: luma vertical, luma horizontal, U, V.
    pub loop_filter_level: [u8; 4],
    pub loop_filter_sharpness: u8,
    pub loop_filter_delta_enabled: bool,
    pub loop_filter_ref_deltas: [i8; 8],
    pub loop_filter_mode_deltas: [i8; 2],
    pub delta_lf_multi: bool,
    pub segmentation_enabled: bool,
    /// `FeatureEnabled[segment][SEG_LVL_ALT_LF_Y_V + i]`, i in 0..4.
    pub alt_lf_enabled: [[bool; 4]; 8],
    /// `FeatureData[segment][SEG_LVL_ALT_LF_Y_V + i]`, i in 0..4.
    pub alt_lf_data: [[i16; 4]; 8],
    /// `MiRows` and `MiCols`.
    pub mi_rows: usize,
    pub mi_cols: usize,
    /// `FrameWidth` and `FrameHeight`: before superres upscaling.
    pub frame_width: usize,
    pub frame_height: usize,
    /// `subsampling_x` and `subsampling_y`, 0 or 1.
    pub subsampling_x: usize,
    pub subsampling_y: usize,
    /// `NumPlanes`, 1 or 3.
    pub num_planes: usize,
    /// 8, 10 or 12.
    pub bit_depth: u32,
}

impl LfParams {
    /// Whether the frame is filtered at all (the specification skips the
    /// process when both luma levels are 0).
    pub fn active(&self) -> bool {
        (self.loop_filter_level[0] != 0 || self.loop_filter_level[1] != 0) && self.mi_rows > 0 && self.mi_cols > 0
    }

    /// The number of 64-row bands: the `row64` values are below it.
    pub fn bands(&self) -> usize {
        self.mi_rows.div_ceil(16)
    }
}

/// `limit`, `blimit` and `thresh` of a level, shifted for the bit depth.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Lim {
    limit: i32,
    blimit: i32,
    thresh: i32,
}

/// The adaptive filter strength selection process: the level of a block.
/// `i` is 0, 1 for luma vertical and horizontal edges, 2, 3 for U and V.
fn strength_level(p: &LfParams, i: usize, delta_lf: i32, segment: usize, rf: usize, mode_type: usize) -> u8 {
    let mut lvl = (delta_lf + p.loop_filter_level[i] as i32).clamp(0, MAX_LOOP_FILTER);
    if p.segmentation_enabled && p.alt_lf_enabled[segment][i] {
        lvl = (lvl + p.alt_lf_data[segment][i] as i32).clamp(0, MAX_LOOP_FILTER);
    }
    if p.loop_filter_delta_enabled {
        let n_shift = lvl >> 5;
        if rf == INTRA_FRAME as usize {
            lvl += (p.loop_filter_ref_deltas[0] as i32) << n_shift;
        } else {
            lvl += ((p.loop_filter_ref_deltas[rf] as i32) << n_shift)
                + ((p.loop_filter_mode_deltas[mode_type] as i32) << n_shift);
        }
        lvl = lvl.clamp(0, MAX_LOOP_FILTER);
    }
    lvl as u8
}

/// `limit`, `blimit` and `thresh` of the adaptive filter strength process.
fn limits(sharpness: u8, lvl: i32, bit_depth: u32) -> Lim {
    let sharp = (sharpness & 7) as i32;
    let shift = if sharp > 4 {
        2
    } else if sharp > 0 {
        1
    } else {
        0
    };
    let limit = if sharp > 0 { (lvl >> shift).min(9 - sharp).max(1) } else { (lvl >> shift).max(1) };
    let blimit = 2 * (lvl + 2) + limit;
    let thresh = lvl >> 4;
    let s = bit_depth - 8;
    Lim { limit: limit << s, blimit: blimit << s, thresh: thresh << s }
}

/// `modeType`: 1 for inter modes other than the global ones.
#[inline]
fn mode_type(y_mode: u8) -> usize {
    (y_mode >= NEARESTMV && y_mode != GLOBALMV && y_mode != GLOBAL_GLOBALMV) as usize
}

/// Per frame tables: levels of blocks without a delta, and the limits of
/// each level.
struct Prep {
    /// `[i][segment][ref][modeType]`.
    lvl0: [[[[u8; 2]; 8]; 8]; 4],
    lim: [Lim; 64],
}

impl Prep {
    fn new(p: &LfParams, bd: u32) -> Self {
        let mut lvl0 = [[[[0u8; 2]; 8]; 8]; 4];
        for (i, a) in lvl0.iter_mut().enumerate() {
            for (seg, b) in a.iter_mut().enumerate() {
                for (rf, c) in b.iter_mut().enumerate() {
                    for (mt, l) in c.iter_mut().enumerate() {
                        *l = strength_level(p, i, 0, seg, rf, mt);
                    }
                }
            }
        }
        let lim = std::array::from_fn(|lvl| limits(p.loop_filter_sharpness, lvl as i32, bd));
        Self { lvl0, lim }
    }
}

/// What one plane is filtered with.
struct Ctx<'a, P> {
    p: &'a LfParams,
    prep: &'a Prep,
    blocks: &'a [BlockInfo],
    tx: &'a [u8],
    tx_stride: usize,
    plane: usize,
    sx: usize,
    sy: usize,
    pl: PlaneMut<P>,
    bd: u32,
}

impl<P: Pixel> Ctx<'_, P> {
    #[inline]
    fn tx_at(&self, row: usize, col: usize) -> usize {
        (self.tx[(row >> self.sy) * self.tx_stride + (col >> self.sx)] as usize).min(TX_SIZES_ALL - 1)
    }

    /// The level of a block for the edges `i` stands for.
    #[inline]
    fn level(&self, b: &BlockInfo, i: usize) -> usize {
        let d = b.delta_lf[if self.p.delta_lf_multi { i } else { 0 }];
        let seg = (b.segment_id & 7) as usize;
        let rf = b.ref_frame[0].clamp(0, 7) as usize;
        let mt = mode_type(b.y_mode);
        if d == 0 {
            self.prep.lvl0[i][seg][rf][mt] as usize
        } else {
            strength_level(self.p, i, d as i32, seg, rf, mt) as usize
        }
    }

    /// The edge loop filter process up to the sample filters, for the edge
    /// at luma 4x4 unit (row, col): the reach of the filter on each side
    /// (2, 3, 4 or 7) and the level, or if the edge is not filtered, the
    /// number of 4x4 columns of the plane from this one to the next that
    /// may be.
    ///
    /// The columns skipped lie in the same transform block (for transform
    /// sizes as the specification makes them), so they are no transform
    /// edge (pass 0) or have the same transform block and block on the
    /// current side, and so the same `applyFilter`, as this one (pass 1).
    #[inline]
    fn edge(&self, pass: usize, row: usize, col: usize) -> Result<(usize, usize), usize> {
        let p = self.p;
        let (x, y) = (col * 4, row * 4);
        if x >= p.frame_width || y >= p.frame_height || (pass == 0 && x == 0) || (pass == 1 && y == 0) {
            return Err(1);
        }
        // The clamps only act on odd MiRows or MiCols, which the
        // specification does not make.
        let row = (row | self.sy).min(p.mi_rows - 1);
        let col = (col | self.sx).min(p.mi_cols - 1);
        let tx = self.tx_at(row, col);
        let xp = x >> self.sx;
        // Columns to the next multiple of the transform width.
        let tw = (1 << (TX_W_LOG2[tx] - 2)) as usize;
        let next = tw - ((xp >> 2) & (tw - 1));
        let (pos, tlog) = if pass == 0 { (xp, TX_W_LOG2[tx]) } else { (y >> self.sy, TX_H_LOG2[tx]) };
        if pos & ((1 << tlog) - 1) != 0 {
            return Err(next);
        }
        let b = &self.blocks[row * p.mi_cols + col];
        if b.skip && b.ref_frame[0] > INTRA_FRAME {
            // `get_plane_residual_size`: the block in this plane, at least
            // 4 samples (what `Subsampled_Size` gives for every valid entry).
            let size = (b.size as usize).min(BLOCK_SIZES - 1);
            let blog = if pass == 0 {
                (MI_W_LOG2[size] as usize + 2 - self.sx).max(2)
            } else {
                (MI_H_LOG2[size] as usize + 2 - self.sy).max(2)
            };
            if pos & ((1 << blog) - 1) != 0 {
                return Err(next);
            }
        }
        let (prow, pcol) = if pass == 0 {
            (row, col.checked_sub(1 << self.sx).ok_or(1usize)?)
        } else {
            (row.checked_sub(1 << self.sy).ok_or(1usize)?, col)
        };
        let ptx = self.tx_at(prow, pcol);
        let ptlog = if pass == 0 { TX_W_LOG2[ptx] } else { TX_H_LOG2[ptx] };
        let fs_log = tlog.min(ptlog).min(if self.plane == 0 { 4 } else { 3 });
        let i = if self.plane == 0 { pass } else { self.plane + 1 };
        let mut lvl = self.level(b, i);
        if lvl == 0 {
            lvl = self.level(&self.blocks[prow * p.mi_cols + pcol], i);
        }
        if lvl == 0 {
            return Err(1);
        }
        let reach = match fs_log {
            2 => 2,
            3 if self.plane == 0 => 4,
            3 => 3,
            _ => 7,
        };
        Ok((reach, lvl))
    }

    /// The vertical edges of a band.
    fn pass0(&self, row64: usize) {
        let p = self.p;
        let (r0, r1) = (row64 * 16, (row64 * 16 + 16).min(p.mi_rows));
        let band_end = ((row64 * 64 + 64) >> self.sy).min(self.pl.height);
        let w = self.pl.width;
        let (bd, reach_ok) = (self.bd, |xp: usize, r: usize| xp >= r && xp + r <= w);
        let col_end = p.mi_cols.min(p.frame_width.div_ceil(4));
        for row in (r0..r1).step_by(1 << self.sy) {
            let yp = (row * 4) >> self.sy;
            if row * 4 >= p.frame_height || yp + 4 > band_end {
                break;
            }
            // SAFETY: Four distinct rows of this band, which no other thread
            // touches during this pass (see the module documentation).
            let mut rows: [&mut [P]; 4] = std::array::from_fn(|i| unsafe { self.pl.row_mut(0, yp + i, w) });
            let mut col = 1 << self.sx;
            while col < col_end {
                let (reach, lvl) = match self.edge(0, row, col) {
                    Ok(e) => e,
                    Err(n) => {
                        col += n << self.sx;
                        continue;
                    }
                };
                let xp = (col * 4) >> self.sx;
                col += 1 << self.sx;
                if !reach_ok(xp, reach) {
                    continue;
                }
                let l = self.prep.lim[lvl];
                let x0 = xp - reach;
                match reach {
                    2 => run_h::<P, 4>(&mut rows, x0, |s| line4(s, l, bd)),
                    3 => run_h::<P, 6>(&mut rows, x0, |s| line6(s, l, bd)),
                    4 => run_h::<P, 8>(&mut rows, x0, |s| line8(s, l, bd)),
                    _ => run_h::<P, 14>(&mut rows, x0, |s| line16(s, l, bd)),
                }
            }
        }
    }

    /// The horizontal edges of a band.
    fn pass1(&self, row64: usize) {
        let p = self.p;
        let (r0, r1) = (row64 * 16, (row64 * 16 + 16).min(p.mi_rows));
        let band_start = (row64 * 64) >> self.sy;
        let band_end = ((row64 * 64 + 64) >> self.sy).min(self.pl.height);
        let lo = band_start.saturating_sub(7);
        let w = self.pl.width;
        let bd = self.bd;
        let col_end = p.mi_cols.min(p.frame_width.div_ceil(4));
        for row in (r0..r1).step_by(1 << self.sy) {
            if row == 0 {
                continue;
            }
            let yp = (row * 4) >> self.sy;
            if row * 4 >= p.frame_height || yp >= band_end {
                break;
            }
            // rows[k] is plane row yp - 7 + k, empty outside lo..band_end.
            let mut rows: [&mut [P]; 14] = std::array::from_fn(|k| {
                let r = yp + k;
                if r >= lo + 7 && r - 7 < band_end {
                    // SAFETY: Distinct rows from lo to band_end, which no
                    // other thread touches during this pass (see the module
                    // documentation).
                    unsafe { self.pl.row_mut(0, r - 7, w) }
                } else {
                    Default::default()
                }
            });
            let mut col = 0;
            while col < col_end {
                let (reach, lvl) = match self.edge(1, row, col) {
                    Ok(e) => e,
                    Err(n) => {
                        col += n << self.sx;
                        continue;
                    }
                };
                let xp = (col * 4) >> self.sx;
                col += 1 << self.sx;
                if xp + 4 > w || yp < lo + reach || yp + reach > band_end {
                    continue;
                }
                let l = self.prep.lim[lvl];
                match reach {
                    2 => run_v::<P, 4>(&mut rows[5..9], xp, |s| line4(s, l, bd)),
                    3 => run_v::<P, 6>(&mut rows[4..10], xp, |s| line6(s, l, bd)),
                    4 => run_v::<P, 8>(&mut rows[3..11], xp, |s| line8(s, l, bd)),
                    _ => run_v::<P, 14>(&mut rows[0..14], xp, |s| line16(s, l, bd)),
                }
            }
        }
    }
}

/// Filters the N samples from `x0` of each row (a vertical edge).
#[inline(always)]
fn run_h<P: Pixel, const N: usize>(rows: &mut [&mut [P]], x0: usize, f: impl Fn(&mut [P; N]) -> bool) {
    for r in rows.iter_mut() {
        if let Some(s) = r[x0..].first_chunk_mut::<N>() {
            f(s);
        }
    }
}

/// Filters columns `x0..x0 + 4` across the N rows (a horizontal edge).
#[inline(always)]
fn run_v<P: Pixel, const N: usize>(rows: &mut [&mut [P]], x0: usize, f: impl Fn(&mut [P; N]) -> bool) {
    let Ok(rows) = <&mut [&mut [P]; N]>::try_from(rows) else { return };
    let cols: [&mut [P]; N] = rows.each_mut().map(|r| &mut r[x0..x0 + 4]);
    let (a, b) = if N == 4 { (0, 4) } else { (1, N - 1) };
    for x in 0..4 {
        let mut s = [P::default(); N];
        for k in 0..N {
            s[k] = cols[k][x];
        }
        if f(&mut s) {
            for k in a..b {
                cols[k][x] = s[k];
            }
        }
    }
}

#[inline(always)]
fn vals<P: Pixel, const N: usize>(s: &[P; N]) -> [i32; N] {
    s.map(|v| v.get())
}

/// `hevMask`.
#[inline(always)]
fn hev(p1: i32, p0: i32, q0: i32, q1: i32, l: Lim) -> bool {
    (p1 - p0).abs() > l.thresh || (q1 - q0).abs() > l.thresh
}

/// The part of `filterMask` every filter length has: true if it passes.
#[inline(always)]
fn mask4(p1: i32, p0: i32, q0: i32, q1: i32, l: Lim) -> bool {
    (p1 - p0).abs() <= l.limit && (q1 - q0).abs() <= l.limit && (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 <= l.blimit
}

/// The narrow filter process: new p1, p0, q0, q1.
#[inline(always)]
fn narrow(p1: i32, p0: i32, q0: i32, q1: i32, hev: bool, bd: u32) -> [i32; 4] {
    let off = 0x80 << (bd - 8);
    let (lo, hi) = (-(1 << (bd - 1)), (1 << (bd - 1)) - 1);
    let c = |v: i32| v.clamp(lo, hi);
    let (ps1, ps0, qs0, qs1) = (p1 - off, p0 - off, q0 - off, q1 - off);
    let f = if hev { c(ps1 - qs1) } else { 0 };
    let f = c(f + 3 * (qs0 - ps0));
    let f1 = c(f + 4) >> 3;
    let f2 = c(f + 3) >> 3;
    let oq0 = c(qs0 - f1) + off;
    let op0 = c(ps0 + f2) + off;
    if hev {
        [p1, op0, oq0, q1]
    } else {
        let f = (f1 + 1) >> 1;
        [c(ps1 + f) + off, op0, oq0, c(qs1 - f) + off]
    }
}

/// The wide filter process with n = `N`, n2 = `N2`, log2Size = `LOG2`.
/// `s` holds the 2n + 2 samples p(n) .. q(n) (`s[k]` at offset k - n - 1
/// from q0); `out[i + n]` gets `F[i]` for i in -n..n.
#[inline(always)]
fn wide<const N: usize, const N2: usize, const LOG2: u32>(s: &[i32], out: &mut [i32]) {
    let (n, n2) = (N as isize, N2 as isize);
    let at = |q: isize| s[(q.clamp(-(n + 1), n) + n + 1) as usize];
    // t = sum over j of the taps times the samples, for F[i]; stepping i
    // drops the samples at i - n and i - n2 and adds those at i + n + 1 and
    // i + n2 + 1 (the taps of 2 count once more).
    let mut t = 0;
    for j in -n..=n {
        t += at(-n + j) * if j.abs() <= n2 { 2 } else { 1 };
    }
    for i in -n..n {
        out[(i + n) as usize] = (t + (1 << (LOG2 - 1))) >> LOG2;
        t += at(i + n + 1) - at(i - n) + at(i + n2 + 1) - at(i - n2);
    }
}

#[inline(always)]
fn put<P: Pixel>(s: &mut [P], v: &[i32]) {
    for (d, &v) in s.iter_mut().zip(v) {
        *d = P::new(v);
    }
}

/// filterSize 4: p1 p0 q0 q1. True if samples changed.
#[inline(always)]
fn line4<P: Pixel>(s: &mut [P; 4], l: Lim, bd: u32) -> bool {
    let [p1, p0, q0, q1] = vals(s);
    if !mask4(p1, p0, q0, q1, l) {
        return false;
    }
    put(s, &narrow(p1, p0, q0, q1, hev(p1, p0, q0, q1, l), bd));
    true
}

/// Chroma filterSize 8 (filterLen 6): p2 .. q2.
#[inline(always)]
fn line6<P: Pixel>(s: &mut [P; 6], l: Lim, bd: u32) -> bool {
    let v = vals(s);
    let [p2, p1, p0, q0, q1, q2] = v;
    if !mask4(p1, p0, q0, q1, l) || (p2 - p1).abs() > l.limit || (q2 - q1).abs() > l.limit {
        return false;
    }
    let t = 1 << (bd - 8);
    let flat = (p1 - p0).abs() <= t && (q1 - q0).abs() <= t && (p2 - p0).abs() <= t && (q2 - q0).abs() <= t;
    if flat {
        let mut o = [0; 4];
        wide::<2, 1, 3>(&v, &mut o);
        put(&mut s[1..5], &o);
    } else {
        put(&mut s[1..5], &narrow(p1, p0, q0, q1, hev(p1, p0, q0, q1, l), bd));
    }
    true
}

/// `filterMask` and `flatMask` of filterLen 8 and 16 on p3 .. q3.
#[inline(always)]
fn mask8(v: &[i32], l: Lim, bd: u32) -> (bool, bool) {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = [v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]];
    let m = mask4(p1, p0, q0, q1, l)
        && (p2 - p1).abs() <= l.limit
        && (q2 - q1).abs() <= l.limit
        && (p3 - p2).abs() <= l.limit
        && (q3 - q2).abs() <= l.limit;
    let t = 1 << (bd - 8);
    let flat = (p1 - p0).abs() <= t
        && (q1 - q0).abs() <= t
        && (p2 - p0).abs() <= t
        && (q2 - q0).abs() <= t
        && (p3 - p0).abs() <= t
        && (q3 - q0).abs() <= t;
    (m, flat)
}

/// Luma filterSize 8: p3 .. q3.
#[inline(always)]
fn line8<P: Pixel>(s: &mut [P; 8], l: Lim, bd: u32) -> bool {
    let v = vals(s);
    let (m, flat) = mask8(&v, l, bd);
    if !m {
        return false;
    }
    if flat {
        let mut o = [0; 6];
        wide::<3, 0, 3>(&v, &mut o);
        put(&mut s[1..7], &o);
    } else {
        let [p1, p0, q0, q1] = [v[2], v[3], v[4], v[5]];
        put(&mut s[2..6], &narrow(p1, p0, q0, q1, hev(p1, p0, q0, q1, l), bd));
    }
    true
}

/// Luma filterSize 16: p6 .. q6.
#[inline(always)]
fn line16<P: Pixel>(s: &mut [P; 14], l: Lim, bd: u32) -> bool {
    let v = vals(s);
    let (m, flat) = mask8(&v[3..11], l, bd);
    if !m {
        return false;
    }
    if !flat {
        let [p1, p0, q0, q1] = [v[5], v[6], v[7], v[8]];
        put(&mut s[5..9], &narrow(p1, p0, q0, q1, hev(p1, p0, q0, q1, l), bd));
        return true;
    }
    let t = 1 << (bd - 8);
    let (p0, q0) = (v[6], v[7]);
    let flat2 = (v[0] - p0).abs() <= t
        && (v[13] - q0).abs() <= t
        && (v[1] - p0).abs() <= t
        && (v[12] - q0).abs() <= t
        && (v[2] - p0).abs() <= t
        && (v[11] - q0).abs() <= t;
    if flat2 {
        let mut o = [0; 12];
        wide::<6, 1, 4>(&v, &mut o);
        put(&mut s[1..13], &o);
    } else {
        let mut o = [0; 6];
        wide::<3, 0, 3>(&v[3..11], &mut o);
        put(&mut s[4..10], &o);
    }
    true
}

fn check_inputs<P>(p: &LfParams, blocks: &[BlockInfo], tx_sizes: &[&[u8]], planes: &[PlaneMut<P>]) -> usize {
    let np = p.num_planes.min(3);
    assert!(blocks.len() >= p.mi_rows * p.mi_cols && planes.len() >= np && tx_sizes.len() >= np);
    for plane in 0..np {
        let (sx, sy) = if plane == 0 { (0, 0) } else { (p.subsampling_x & 1, p.subsampling_y & 1) };
        assert!(tx_sizes[plane].len() >= ((p.mi_rows + sy) >> sy) * ((p.mi_cols + sx) >> sx));
    }
    np
}

fn run<P: Pixel>(
    p: &LfParams,
    prep: &Prep,
    blocks: &[BlockInfo],
    tx_sizes: &[&[u8]],
    planes: &[PlaneMut<P>],
    row64: usize,
    passes: &[usize],
) {
    let np = check_inputs(p, blocks, tx_sizes, planes);
    for plane in 0..np {
        if plane > 0 && p.loop_filter_level[plane + 1] == 0 {
            continue;
        }
        let (sx, sy) = if plane == 0 { (0, 0) } else { (p.subsampling_x & 1, p.subsampling_y & 1) };
        let ctx = Ctx {
            p,
            prep,
            blocks,
            tx: tx_sizes[plane],
            tx_stride: (p.mi_cols + sx) >> sx,
            plane,
            sx,
            sy,
            pl: planes[plane],
            bd: p.bit_depth.clamp(8, 12),
        };
        for &pass in passes {
            if pass == 0 {
                ctx.pass0(row64);
            } else {
                ctx.pass1(row64);
            }
        }
    }
}

/// Filters band `row64` (luma rows `64 * row64 .. 64 * row64 + 63` and the
/// chroma rows under them) of all planes: vertical edges, then horizontal
/// ones. Band `row64 - 1` must be finished (see the module documentation).
/// Does nothing if the frame is not filtered.
pub(crate) fn filter_row<P: Pixel>(
    p: &LfParams,
    blocks: &[BlockInfo],
    tx_sizes: &[&[u8]],
    planes: &[PlaneMut<P>],
    row64: usize,
) {
    if !p.active() {
        return;
    }
    let prep = Prep::new(p, p.bit_depth.clamp(8, 12));
    run(p, &prep, blocks, tx_sizes, planes, row64, &[0, 1]);
}

/// Filters the vertical (`pass` 0) or horizontal (`pass` 1) edges of band
/// `row64`, for schedules that run the passes apart (see the module
/// documentation).
pub(crate) fn filter_row_pass<P: Pixel>(
    p: &LfParams,
    blocks: &[BlockInfo],
    tx_sizes: &[&[u8]],
    planes: &[PlaneMut<P>],
    row64: usize,
    pass: usize,
) {
    if !p.active() {
        return;
    }
    let prep = Prep::new(p, p.bit_depth.clamp(8, 12));
    run(p, &prep, blocks, tx_sizes, planes, row64, &[pass.min(1)]);
}

/// Filters the whole frame, band by band.
pub(crate) fn filter_frame<P: Pixel>(p: &LfParams, blocks: &[BlockInfo], tx_sizes: &[&[u8]], planes: &[PlaneMut<P>]) {
    if !p.active() {
        return;
    }
    let prep = Prep::new(p, p.bit_depth.clamp(8, 12));
    for row64 in 0..p.bands() {
        run(p, &prep, blocks, tx_sizes, planes, row64, &[0, 1]);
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

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        fn range(&mut self, lo: i32, hi: i32) -> i32 {
            lo + self.below((hi - lo + 1) as u64) as i32
        }
    }

    // ---- The specification, transcribed ----

    const SUBSAMPLED_SIZE: [[[u8; 2]; 2]; BLOCK_SIZES] = {
        const I: u8 = BLOCK_INVALID;
        [
            [[BLOCK_4X4, BLOCK_4X4], [BLOCK_4X4, BLOCK_4X4]],
            [[BLOCK_4X8, BLOCK_4X4], [I, BLOCK_4X4]],
            [[BLOCK_8X4, I], [BLOCK_4X4, BLOCK_4X4]],
            [[BLOCK_8X8, BLOCK_8X4], [BLOCK_4X8, BLOCK_4X4]],
            [[BLOCK_8X16, BLOCK_8X8], [I, BLOCK_4X8]],
            [[BLOCK_16X8, I], [BLOCK_8X8, BLOCK_8X4]],
            [[BLOCK_16X16, BLOCK_16X8], [BLOCK_8X16, BLOCK_8X8]],
            [[BLOCK_16X32, BLOCK_16X16], [I, BLOCK_8X16]],
            [[BLOCK_32X16, I], [BLOCK_16X16, BLOCK_16X8]],
            [[BLOCK_32X32, BLOCK_32X16], [BLOCK_16X32, BLOCK_16X16]],
            [[BLOCK_32X64, BLOCK_32X32], [I, BLOCK_16X32]],
            [[BLOCK_64X32, I], [BLOCK_32X32, BLOCK_32X16]],
            [[BLOCK_64X64, BLOCK_64X32], [BLOCK_32X64, BLOCK_32X32]],
            [[BLOCK_64X128, BLOCK_64X64], [I, BLOCK_32X64]],
            [[BLOCK_128X64, I], [BLOCK_64X64, BLOCK_64X32]],
            [[BLOCK_128X128, BLOCK_128X64], [BLOCK_64X128, BLOCK_64X64]],
            [[BLOCK_4X16, BLOCK_4X8], [I, BLOCK_4X8]],
            [[BLOCK_16X4, I], [BLOCK_8X4, BLOCK_8X4]],
            [[BLOCK_8X32, BLOCK_8X16], [I, BLOCK_4X16]],
            [[BLOCK_32X8, I], [BLOCK_16X8, BLOCK_16X4]],
            [[BLOCK_16X64, BLOCK_16X32], [I, BLOCK_8X32]],
            [[BLOCK_64X16, I], [BLOCK_32X16, BLOCK_32X8]],
        ]
    };

    type Frame = Vec<Vec<Vec<i32>>>;

    fn clip3(lo: i32, hi: i32, v: i32) -> i32 {
        if v < lo {
            lo
        } else if v > hi {
            hi
        } else {
            v
        }
    }

    /// 7.14.5.
    fn ref_select(
        p: &LfParams,
        segment: usize,
        rf: i32,
        mode_type: i32,
        delta_lf: i32,
        plane: usize,
        pass: usize,
    ) -> i32 {
        let i = if plane == 0 { pass } else { plane + 1 };
        let base = clip3(0, 63, delta_lf + p.loop_filter_level[i] as i32);
        let mut lvl_seg = base;
        if p.segmentation_enabled && p.alt_lf_enabled[segment][i] {
            lvl_seg += p.alt_lf_data[segment][i] as i32;
            lvl_seg = clip3(0, 63, lvl_seg);
        }
        if p.loop_filter_delta_enabled {
            let n_shift = lvl_seg >> 5;
            if rf == 0 {
                lvl_seg += (p.loop_filter_ref_deltas[0] as i32) << n_shift;
            } else {
                lvl_seg += ((p.loop_filter_ref_deltas[rf as usize] as i32) << n_shift)
                    + ((p.loop_filter_mode_deltas[mode_type as usize] as i32) << n_shift);
            }
            lvl_seg = clip3(0, 63, lvl_seg);
        }
        lvl_seg
    }

    /// 7.14.4: lvl, limit, blimit, thresh.
    fn ref_strength(p: &LfParams, blocks: &[BlockInfo], row: usize, col: usize, plane: usize, pass: usize) -> [i32; 4] {
        let b = &blocks[row * p.mi_cols + col];
        let mode = b.y_mode;
        let mode_type = (mode >= NEARESTMV && mode != GLOBALMV && mode != GLOBAL_GLOBALMV) as i32;
        let delta_lf = if !p.delta_lf_multi {
            b.delta_lf[0]
        } else {
            b.delta_lf[if plane == 0 { pass } else { plane + 1 }]
        } as i32;
        let lvl = ref_select(p, b.segment_id as usize, b.ref_frame[0] as i32, mode_type, delta_lf, plane, pass);
        let sharp = p.loop_filter_sharpness as i32;
        let shift = if sharp > 4 {
            2
        } else if sharp > 0 {
            1
        } else {
            0
        };
        let limit = if sharp > 0 { clip3(1, 9 - sharp, lvl >> shift) } else { 1.max(lvl >> shift) };
        [lvl, limit, 2 * (lvl + 2) + limit, lvl >> 4]
    }

    /// 7.14.6 on plane `f`, reading samples only where the spec uses them.
    #[allow(clippy::too_many_arguments)]
    fn ref_sample_filter(
        f: &mut [Vec<i32>],
        x: i32,
        y: i32,
        plane: usize,
        limit: i32,
        blimit: i32,
        thresh: i32,
        dx: i32,
        dy: i32,
        filter_size: i32,
        bd: u32,
    ) {
        let s = |f: &[Vec<i32>], k: i32| f[(y + dy * k) as usize][(x + dx * k) as usize];
        let (q0, q1, p0, p1) = (s(f, 0), s(f, 1), s(f, -1), s(f, -2));
        let thresh_bd = thresh << (bd - 8);
        let hev_mask = (p1 - p0).abs() > thresh_bd || (q1 - q0).abs() > thresh_bd;
        let filter_len = if filter_size == 4 {
            4
        } else if plane != 0 {
            6
        } else if filter_size == 8 {
            8
        } else {
            16
        };
        let limit_bd = limit << (bd - 8);
        let blimit_bd = blimit << (bd - 8);
        let mut mask = false;
        mask |= (p1 - p0).abs() > limit_bd;
        mask |= (q1 - q0).abs() > limit_bd;
        mask |= (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 > blimit_bd;
        if filter_len >= 6 {
            let (q2, p2) = (s(f, 2), s(f, -3));
            mask |= (p2 - p1).abs() > limit_bd;
            mask |= (q2 - q1).abs() > limit_bd;
        }
        if filter_len >= 8 {
            let (q2, p2, q3, p3) = (s(f, 2), s(f, -3), s(f, 3), s(f, -4));
            mask |= (p3 - p2).abs() > limit_bd;
            mask |= (q3 - q2).abs() > limit_bd;
        }
        let filter_mask = !mask;
        let threshold_bd = 1 << (bd - 8);
        let mut flat_mask = false;
        if filter_size >= 8 {
            let (q2, p2) = (s(f, 2), s(f, -3));
            let mut m = false;
            m |= (p1 - p0).abs() > threshold_bd;
            m |= (q1 - q0).abs() > threshold_bd;
            m |= (p2 - p0).abs() > threshold_bd;
            m |= (q2 - q0).abs() > threshold_bd;
            if filter_len >= 8 {
                m |= (s(f, -4) - p0).abs() > threshold_bd;
                m |= (s(f, 3) - q0).abs() > threshold_bd;
            }
            flat_mask = !m;
        }
        let mut flat_mask2 = false;
        if filter_size >= 16 {
            let mut m = false;
            for k in 4..7 {
                m |= (s(f, -k - 1) - p0).abs() > threshold_bd;
                m |= (s(f, k) - q0).abs() > threshold_bd;
            }
            flat_mask2 = !m;
        }
        if !filter_mask {
            return;
        }
        if filter_size == 4 || !flat_mask {
            // 7.14.6.3
            let c = |v: i32| clip3(-(1 << (bd - 1)), (1 << (bd - 1)) - 1, v);
            let off = 0x80 << (bd - 8);
            let (ps1, ps0, qs0, qs1) = (p1 - off, p0 - off, q0 - off, q1 - off);
            let filter = if hev_mask { c(ps1 - qs1) } else { 0 };
            let filter = c(filter + 3 * (qs0 - ps0));
            let filter1 = c(filter + 4) >> 3;
            let filter2 = c(filter + 3) >> 3;
            let oq0 = c(qs0 - filter1) + off;
            let op0 = c(ps0 + filter2) + off;
            f[y as usize][x as usize] = oq0;
            f[(y - dy) as usize][(x - dx) as usize] = op0;
            if !hev_mask {
                let filter = round2(filter1, 1);
                let oq1 = c(qs1 - filter) + off;
                let op1 = c(ps1 + filter) + off;
                f[(y + dy) as usize][(x + dx) as usize] = oq1;
                f[(y - dy * 2) as usize][(x - dx * 2) as usize] = op1;
            }
        } else {
            // 7.14.6.4
            let log2_size = if filter_size == 8 || !flat_mask2 { 3 } else { 4 };
            let n = if log2_size == 4 {
                6
            } else if plane == 0 {
                3
            } else {
                2
            };
            let n2 = if log2_size == 3 && plane == 0 { 0 } else { 1 };
            let mut out = vec![0; 2 * n as usize];
            for i in -n..n {
                let mut t = 0;
                for j in -n..=n {
                    let p = clip3(-(n + 1), n, i + j);
                    let tap = if j.abs() <= n2 { 2 } else { 1 };
                    t += s(f, p) * tap;
                }
                out[(i + n) as usize] = round2(t, log2_size);
            }
            for i in -n..n {
                f[(y + i * dy) as usize][(x + i * dx) as usize] = out[(i + n) as usize];
            }
        }
    }

    /// 7.14.2.
    #[allow(clippy::too_many_arguments)]
    fn ref_edge(
        p: &LfParams,
        blocks: &[BlockInfo],
        tx: &[&[u8]],
        f: &mut [Vec<i32>],
        plane: usize,
        pass: usize,
        row: usize,
        col: usize,
    ) {
        let (sub_x, sub_y) = if plane == 0 { (0, 0) } else { (p.subsampling_x, p.subsampling_y) };
        let (dx, dy) = if pass == 0 { (1, 0) } else { (0, 1) };
        let x = col * 4;
        let y = row * 4;
        let row = row | sub_y;
        let col = col | sub_x;
        let on_screen = !(x >= p.frame_width || y >= p.frame_height || (pass == 0 && x == 0) || (pass == 1 && y == 0));
        if !on_screen {
            return;
        }
        let xp = x >> sub_x;
        let yp = y >> sub_y;
        let prev_row = row - (dy << sub_y);
        let prev_col = col - (dx << sub_x);
        let b = &blocks[row * p.mi_cols + col];
        let stride = (p.mi_cols + sub_x) >> sub_x;
        let tx_sz = tx[plane][(row >> sub_y) * stride + (col >> sub_x)] as usize;
        let plane_size = SUBSAMPLED_SIZE[b.size as usize][sub_x][sub_y];
        assert_ne!(plane_size, BLOCK_INVALID);
        let skip = b.skip;
        let is_intra = b.ref_frame[0] <= INTRA_FRAME;
        let prev_tx_sz = tx[plane][(prev_row >> sub_y) * stride + (prev_col >> sub_x)] as usize;
        let is_block_edge = if pass == 0 {
            xp.is_multiple_of(block_w(plane_size))
        } else {
            yp.is_multiple_of(block_h(plane_size))
        };
        let is_tx_edge =
            if pass == 0 { xp.is_multiple_of(tx_w(tx_sz as u8)) } else { yp.is_multiple_of(tx_h(tx_sz as u8)) };
        let apply_filter = is_tx_edge && (is_block_edge || !skip || is_intra);
        let base_size = if pass == 0 {
            tx_w(prev_tx_sz as u8).min(tx_w(tx_sz as u8))
        } else {
            tx_h(prev_tx_sz as u8).min(tx_h(tx_sz as u8))
        } as i32;
        let filter_size = if plane == 0 { base_size.min(16) } else { base_size.min(8) };
        let mut st = ref_strength(p, blocks, row, col, plane, pass);
        if st[0] == 0 {
            st = ref_strength(p, blocks, prev_row, prev_col, plane, pass);
        }
        for i in 0..4 {
            if apply_filter && st[0] > 0 {
                ref_sample_filter(
                    f,
                    (xp + dy * i) as i32,
                    (yp + dx * i) as i32,
                    plane,
                    st[1],
                    st[2],
                    st[3],
                    dx as i32,
                    dy as i32,
                    filter_size,
                    p.bit_depth,
                );
            }
        }
    }

    /// 7.14.1, with the check of decode_frame_wrapup.
    fn ref_loop_filter(p: &LfParams, blocks: &[BlockInfo], tx: &[&[u8]], f: &mut Frame) {
        if p.loop_filter_level[0] == 0 && p.loop_filter_level[1] == 0 {
            return;
        }
        for plane in 0..p.num_planes {
            if plane == 0 || p.loop_filter_level[1 + plane] != 0 {
                for pass in 0..2 {
                    let row_step = if plane == 0 { 1 } else { 1 << p.subsampling_y };
                    let col_step = if plane == 0 { 1 } else { 1 << p.subsampling_x };
                    for row in (0..p.mi_rows).step_by(row_step) {
                        for col in (0..p.mi_cols).step_by(col_step) {
                            ref_edge(p, blocks, tx, &mut f[plane], plane, pass, row, col);
                        }
                    }
                }
            }
        }
    }

    // ---- Sample filters ----

    /// A line of 16 samples around an edge at 8: flat, ramps or noise.
    fn rand_line(rng: &mut Rng, bd: u32) -> [i32; 16] {
        let max = (1 << bd) - 1;
        let amp = [0, 1, 1 << (bd - 8), 2 << (bd - 8), 8 << (bd - 8), max][rng.below(6) as usize];
        let base = rng.range(0, max);
        let step = rng.range(-((amp / 2).max(0)), amp / 2);
        let jump = if rng.below(2) == 0 { 0 } else { rng.range(-(8 << (bd - 8)), 8 << (bd - 8)) };
        std::array::from_fn(|k| {
            let v = base + step * (k as i32 - 8) / 4 + if k >= 8 { jump } else { 0 } + rng.range(-amp, amp) / 4;
            v.clamp(0, max)
        })
    }

    fn rand_lim(rng: &mut Rng) -> (i32, i32, i32, i32, u8) {
        let lvl = rng.range(1, 63);
        let sharp = rng.below(8) as u8;
        let l = limits(sharp, lvl, 8);
        (lvl, l.limit, l.blimit, l.thresh, sharp)
    }

    fn check_lines<P: Pixel>(bd: u32) {
        let mut rng = Rng(0x1234_5678 + bd as u64);
        let mut changed = [0usize; 5];
        for iter in 0..40000 {
            let kind = iter % 5; // luma 4, 8, 16, chroma 4, 8
            let (plane, fs) = [(0, 4), (0, 8), (0, 16), (1, 4), (1, 8)][kind];
            let line = rand_line(&mut rng, bd);
            let (lvl, limit, blimit, thresh, sharp) = rand_lim(&mut rng);
            let mut want = vec![line.to_vec()];
            ref_sample_filter(&mut want, 8, 0, plane, limit, blimit, thresh, 1, 0, fs, bd);
            let mut got: [P; 16] = line.map(P::new);
            let l = limits(sharp, lvl, bd);
            match (plane, fs) {
                (_, 4) => {
                    line4(got[6..].first_chunk_mut::<4>().unwrap(), l, bd);
                }
                (1, _) => {
                    line6(got[5..].first_chunk_mut::<6>().unwrap(), l, bd);
                }
                (_, 8) => {
                    line8(got[4..].first_chunk_mut::<8>().unwrap(), l, bd);
                }
                _ => {
                    line16(got[1..].first_chunk_mut::<14>().unwrap(), l, bd);
                }
            }
            let got: Vec<i32> = got.iter().map(|v| v.get()).collect();
            assert_eq!(got, want[0], "bd {bd} plane {plane} fs {fs} line {line:?} lvl {lvl} sharp {sharp}");
            if got != line.to_vec() {
                changed[kind] += 1;
            }
        }
        // Each filter did something often enough to be tested.
        assert!(changed.iter().all(|&c| c > 1000), "{changed:?}");
    }

    #[test]
    fn sample_filters_match_spec() {
        check_lines::<u8>(8);
        check_lines::<u16>(10);
        check_lines::<u16>(12);
    }

    #[test]
    fn wide_14_tap() {
        // Flat within 1 on both sides: the 14-tap filter; p0 becomes 100.
        let l = limits(0, 40, 8);
        let line: Vec<i32> = (0..16).map(|k| if k == 7 || k >= 9 { 101 } else { 100 }).collect();
        let mut s: [u8; 14] = std::array::from_fn(|k| line[k + 1] as u8);
        assert!(line16(&mut s, l, 8));
        let mut want = vec![line.clone()];
        ref_sample_filter(&mut want, 8, 0, 0, l.limit, l.blimit, l.thresh, 1, 0, 16, 8);
        assert_eq!(s.iter().map(|&v| v as i32).collect::<Vec<_>>(), want[0][1..15].to_vec());
        assert_eq!(s[6], 100);
    }

    #[test]
    fn levels_and_limits() {
        let mut p = LfParams { loop_filter_level: [40, 10, 0, 63], ..Default::default() };
        assert_eq!(strength_level(&p, 0, 0, 0, 0, 0), 40);
        assert_eq!(strength_level(&p, 0, 30, 0, 0, 0), 63);
        assert_eq!(strength_level(&p, 1, -20, 0, 0, 0), 0);
        p.loop_filter_delta_enabled = true;
        p.loop_filter_ref_deltas = [1, 0, 0, 0, -1, 0, -1, -1];
        p.loop_filter_mode_deltas = [0, 3];
        // nShift = 40 >> 5 = 1.
        assert_eq!(strength_level(&p, 0, 0, 0, 0, 0), 42);
        assert_eq!(strength_level(&p, 0, 0, 0, 4, 1), 40 - 2 + 6);
        // nShift = 10 >> 5 = 0.
        assert_eq!(strength_level(&p, 1, 0, 0, 4, 1), 10 - 1 + 3);
        p.segmentation_enabled = true;
        p.alt_lf_enabled[3][0] = true;
        p.alt_lf_data[3][0] = -30;
        assert_eq!(strength_level(&p, 0, 0, 3, 1, 0), 10);
        assert_eq!(limits(0, 40, 8), Lim { limit: 40, blimit: 124, thresh: 2 });
        assert_eq!(limits(3, 40, 10), Lim { limit: 6 << 2, blimit: (84 + 6) << 2, thresh: 2 << 2 });
        assert_eq!(limits(7, 40, 8), Lim { limit: 2, blimit: 86, thresh: 2 });
        assert_eq!(limits(0, 0, 8), Lim { limit: 1, blimit: 5, thresh: 0 });
        for sharp in 0..8u8 {
            for lvl in 0..64 {
                let q = LfParams {
                    loop_filter_sharpness: sharp,
                    loop_filter_level: [lvl as u8, 0, 0, 0],
                    ..Default::default()
                };
                let r = ref_strength(&q, &[BlockInfo::default()], 0, 0, 0, 0);
                assert_eq!(limits(sharp, lvl, 8), Lim { limit: r[1], blimit: r[2], thresh: r[3] });
            }
        }
    }

    #[test]
    fn residual_size_formula() {
        // The edge decision uses max(4, size >> sub) for Subsampled_Size.
        for size in 0..BLOCK_SIZES {
            for sx in 0..2 {
                for sy in 0..2 {
                    let s = SUBSAMPLED_SIZE[size][sx][sy];
                    if s != BLOCK_INVALID {
                        assert_eq!(block_w(s), (block_w(size as u8) >> sx).max(4));
                        assert_eq!(block_h(s), (block_h(size as u8) >> sy).max(4));
                    }
                }
            }
        }
    }

    // ---- Edge decisions ----

    fn params(mi_cols: usize, mi_rows: usize, sx: usize, sy: usize, np: usize, bd: u32) -> LfParams {
        LfParams {
            loop_filter_level: [32, 32, 32, 32],
            mi_rows,
            mi_cols,
            frame_width: mi_cols * 4,
            frame_height: mi_rows * 4,
            subsampling_x: sx,
            subsampling_y: sy,
            num_planes: np,
            bit_depth: bd,
            ..Default::default()
        }
    }

    fn decisions(p: &LfParams, blocks: &[BlockInfo], tx: &[u8], pass: usize) -> Vec<Vec<bool>> {
        let prep = Prep::new(p, 8);
        let mut plane = Plane::<u8>::new(p.mi_cols * 4, p.mi_rows * 4);
        let ctx = Ctx {
            p,
            prep: &prep,
            blocks,
            tx,
            tx_stride: p.mi_cols,
            plane: 0,
            sx: 0,
            sy: 0,
            pl: plane.view(),
            bd: 8,
        };
        (0..p.mi_rows).map(|r| (0..p.mi_cols).map(|c| ctx.edge(pass, r, c).is_ok()).collect()).collect()
    }

    #[test]
    fn edge_decisions() {
        // 8x8 units: 32x32 luma, one 16x16 block per quadrant, 8x8
        // transforms; the left blocks intra, the right ones inter with skip.
        let mut p = params(8, 8, 0, 0, 1, 8);
        let mut blocks = vec![BlockInfo { size: BLOCK_16X16, ..Default::default() }; 64];
        for r in 0..8 {
            for c in 4..8 {
                blocks[r * 8 + c].is_inter = true;
                blocks[r * 8 + c].skip = true;
                blocks[r * 8 + c].ref_frame = [LAST_FRAME, NONE];
                blocks[r * 8 + c].y_mode = NEWMV;
            }
        }
        let tx = vec![TX_8X8; 64];
        let v = decisions(&p, &blocks, &tx, 0);
        for r in 0..8 {
            // Frame edge, inner transform edges of intra blocks, block edge,
            // no inner transform edge of skipped inter blocks.
            assert_eq!(v[r], [false, false, true, false, true, false, false, false], "row {r}");
        }
        let h = decisions(&p, &blocks, &tx, 1);
        assert_eq!(h[0], [false; 8]);
        assert_eq!(h[2], [true, true, true, true, false, false, false, false]);
        assert_eq!(h[4], [true; 8]);
        assert_eq!(h[1], [false; 8]);

        // Edges at or past FrameWidth are not filtered.
        p.frame_width = 15;
        let v = decisions(&p, &blocks, &tx, 0);
        assert_eq!(v[0], [false, false, true, false, false, false, false, false]);
        p.frame_width = 32;

        // Level 0 on a side falls back to the block on the other side.
        p.segmentation_enabled = true;
        p.alt_lf_enabled[1] = [true; 4];
        p.alt_lf_data[1] = [-63; 4];
        for r in 0..8 {
            for c in 0..4 {
                blocks[r * 8 + c].segment_id = 1;
            }
        }
        let v = decisions(&p, &blocks, &tx, 0);
        assert!(!v[0][2] && v[0][4]);
        // Both sides 0: nothing.
        for b in blocks.iter_mut() {
            b.segment_id = 1;
        }
        assert!(decisions(&p, &blocks, &tx, 0).iter().flatten().all(|&d| !d));

        // Vertical level 0 only skips the vertical edges.
        let p = LfParams { loop_filter_level: [0, 20, 0, 0], ..params(8, 8, 0, 0, 1, 8) };
        let blocks = vec![BlockInfo { size: BLOCK_16X16, ..Default::default() }; 64];
        assert!(decisions(&p, &blocks, &tx, 0).iter().flatten().all(|&d| !d));
        assert!(decisions(&p, &blocks, &tx, 1)[2].iter().all(|&d| d));
    }

    #[test]
    fn filter_size_by_transforms() {
        let p = params(16, 4, 0, 0, 1, 8);
        let blocks = vec![BlockInfo { size: BLOCK_64X64, ..Default::default() }; 64];
        // Columns 0..4 TX_16X16, 4..8 TX_64X64 (as if), 8..12 TX_8X8, 12.. TX_4X4.
        // Columns 0..8 TX_16X16, 8..10 TX_8X8, then TX_4X4.
        let row = [TX_16X16, TX_16X16, TX_16X16, TX_16X16, TX_16X16, TX_16X16, TX_16X16, TX_16X16,
            TX_8X8, TX_8X8, TX_4X4, TX_4X4, TX_4X4, TX_4X4, TX_4X4, TX_4X4];
        let tx: Vec<u8> = (0..64).map(|i| row[i % 16]).collect();
        let prep = Prep::new(&p, 8);
        let mut plane = Plane::<u8>::new(64, 16);
        let view = plane.view();
        let mk = |pl: usize| Ctx {
            p: &p,
            prep: &prep,
            blocks: &blocks,
            tx: &tx,
            tx_stride: 16,
            plane: pl,
            sx: 0,
            sy: 0,
            pl: view,
            bd: 8,
        };
        let ctx = mk(0);
        assert_eq!(ctx.edge(0, 0, 4).map(|e| e.0), Ok(7));
        assert_eq!(ctx.edge(0, 0, 8).map(|e| e.0), Ok(4));
        assert_eq!(ctx.edge(0, 0, 10).map(|e| e.0), Ok(2));
        let ctx = mk(1);
        assert_eq!(ctx.edge(0, 0, 4).map(|e| e.0), Ok(3));
    }

    // ---- Whole frames against the specification's order ----

    struct Synth {
        p: LfParams,
        blocks: Vec<BlockInfo>,
        tx: Vec<Vec<u8>>,
        /// Plane sizes.
        dims: Vec<(usize, usize)>,
        samples: Frame,
    }

    fn size_of(wl: u8, hl: u8) -> Option<u8> {
        (0..BLOCK_SIZES as u8).find(|&s| MI_W_LOG2[s as usize] == wl && MI_H_LOG2[s as usize] == hl)
    }

    fn tx_of(wl: u8, hl: u8) -> u8 {
        (0..TX_SIZES_ALL as u8).find(|&t| TX_W_LOG2[t as usize] == wl && TX_H_LOG2[t as usize] == hl).unwrap()
    }

    /// Blocks of a random partition of the square at (r, c), 1 << n units.
    fn partition(rng: &mut Rng, r: usize, c: usize, n: u8, sx: usize, sy: usize, out: &mut Vec<(usize, usize, u8)>) {
        let ok = |s: u8| SUBSAMPLED_SIZE[s as usize][sx][sy] != BLOCK_INVALID;
        let h = 1usize << n >> 1;
        loop {
            match rng.below(if n == 0 { 1 } else { 6 }) {
                0 => {
                    out.push((r, c, size_of(n, n).unwrap()));
                    return;
                }
                1 => {
                    let s = size_of(n, n - 1).unwrap();
                    if ok(s) {
                        out.push((r, c, s));
                        out.push((r + h, c, s));
                        return;
                    }
                }
                2 => {
                    let s = size_of(n - 1, n).unwrap();
                    if ok(s) {
                        out.push((r, c, s));
                        out.push((r, c + h, s));
                        return;
                    }
                }
                3 if (2..=4).contains(&n) => {
                    let s = size_of(n, n - 2).unwrap();
                    if ok(s) {
                        for k in 0..4 {
                            out.push((r + k * (h >> 1), c, s));
                        }
                        return;
                    }
                }
                4 if (2..=4).contains(&n) => {
                    let s = size_of(n - 2, n).unwrap();
                    if ok(s) {
                        for k in 0..4 {
                            out.push((r, c + k * (h >> 1), s));
                        }
                        return;
                    }
                }
                5 => {
                    for (dr, dc) in [(0, 0), (0, h), (h, 0), (h, h)] {
                        partition(rng, r + dr, c + dc, n - 1, sx, sy, out);
                    }
                    return;
                }
                _ => {}
            }
        }
    }

    fn synth(rng: &mut Rng, sx: usize, sy: usize, np: usize, bd: u32) -> Synth {
        let fw = rng.range(1, 300) as usize;
        let fh = rng.range(1, 300) as usize;
        synth_gen(rng, sx, sy, np, bd, fw, fh)
    }

    fn synth_gen(rng: &mut Rng, sx: usize, sy: usize, np: usize, bd: u32, fw: usize, fh: usize) -> Synth {
        let mi_cols = 2 * fw.div_ceil(8);
        let mi_rows = 2 * fh.div_ceil(8);
        let sb_log = if rng.below(2) == 0 { 4 } else { 5 };
        let sb = 1usize << sb_log;
        let mut p = params(mi_cols, mi_rows, sx, sy, np, bd);
        p.frame_width = fw;
        p.frame_height = fh;
        let hi = |rng: &mut Rng| if rng.below(4) == 0 { rng.range(0, 63) as u8 } else { rng.range(30, 63) as u8 };
        p.loop_filter_level = [hi(rng), hi(rng), hi(rng), hi(rng)];
        if rng.below(8) == 0 {
            p.loop_filter_level[rng.below(4) as usize] = 0;
        }
        p.loop_filter_sharpness = rng.below(8) as u8;
        p.loop_filter_delta_enabled = rng.below(2) == 0;
        for d in p.loop_filter_ref_deltas.iter_mut() {
            *d = rng.range(-10, 10) as i8;
        }
        p.loop_filter_mode_deltas = [rng.range(-10, 10) as i8, rng.range(-10, 10) as i8];
        p.delta_lf_multi = rng.below(2) == 0;
        p.segmentation_enabled = rng.below(2) == 0;
        for s in 0..8 {
            for i in 0..4 {
                p.alt_lf_enabled[s][i] = rng.below(3) == 0;
                p.alt_lf_data[s][i] = rng.range(-63, 63) as i16;
            }
        }
        let delta_frame = rng.below(2) == 0;

        let mut parts = Vec::new();
        for r in (0..mi_rows).step_by(sb) {
            for c in (0..mi_cols).step_by(sb) {
                partition(rng, r, c, sb_log, sx, sy, &mut parts);
            }
        }
        let mut blocks = vec![BlockInfo::default(); mi_rows * mi_cols];
        let planes_tx = |pl: usize| if pl == 0 { (0, 0) } else { (sx, sy) };
        let mut tx: Vec<Vec<u8>> = (0..np)
            .map(|pl| {
                let (ax, ay) = planes_tx(pl);
                vec![255u8; ((mi_rows + ay) >> ay) * ((mi_cols + ax) >> ax)]
            })
            .collect();
        for &(r, c, size) in &parts {
            if r >= mi_rows || c >= mi_cols {
                continue;
            }
            let is_inter = rng.below(2) == 0;
            let mut b = BlockInfo {
                size,
                skip: rng.below(3) == 0,
                is_inter,
                y_mode: if is_inter { NEARESTMV + rng.below(12) as u8 } else { rng.below(13) as u8 },
                ref_frame: if is_inter { [1 + rng.below(7) as i8, NONE] } else { [INTRA_FRAME, NONE] },
                segment_id: rng.below(8) as u8,
                ..Default::default()
            };
            if delta_frame && rng.below(2) == 0 {
                b.delta_lf = std::array::from_fn(|_| rng.range(-20, 20) as i8);
            }
            let (bwl, bhl) = (MI_W_LOG2[size as usize] + 2, MI_H_LOG2[size as usize] + 2);
            let (bw4, bh4) = (1usize << (bwl - 2), 1usize << (bhl - 2));
            for rr in r..(r + bh4).min(mi_rows) {
                for cc in c..(c + bw4).min(mi_cols) {
                    blocks[rr * mi_cols + cc] = b;
                }
            }
            // Luma transforms: one random size tiling the block.
            let (twl, thl) = if b.skip && is_inter {
                (bwl.min(6), bhl.min(6))
            } else {
                loop {
                    let tw = rng.range(2, bwl.min(6) as i32) as u8;
                    let th = rng.range(2, bhl.min(6) as i32) as u8;
                    if tw.abs_diff(th) <= 2 {
                        break (tw, th);
                    }
                }
            };
            let t = tx_of(twl, thl);
            for rr in r..(r + bh4).min(mi_rows) {
                for cc in c..(c + bw4).min(mi_cols) {
                    tx[0][rr * mi_cols + cc] = t;
                }
            }
            // Chroma: the largest transform of the block in that plane.
            if np > 1 {
                if (sx == 1 && bw4 == 1 && c & 1 == 0) || (sy == 1 && bh4 == 1 && r & 1 == 0) {
                    continue;
                }
                let (cwl, chl) = ((bwl - sx as u8).max(2), (bhl - sy as u8).max(2));
                let t = tx_of(cwl.min(5), chl.min(5));
                let stride = (mi_cols + sx) >> sx;
                let rows = (mi_rows + sy) >> sy;
                let (r0, c0) = (r >> sy, c >> sx);
                for rr in r0..(r0 + (1 << (chl - 2))).min(rows) {
                    for cc in c0..(c0 + (1 << (cwl - 2))).min(stride) {
                        tx[1][rr * stride + cc] = t;
                        tx[2][rr * stride + cc] = t;
                    }
                }
            }
        }
        for t in &tx {
            assert!(t.iter().all(|&v| v != 255));
        }
        let align = sb * 4;
        let (w, h) = ((mi_cols * 4).div_ceil(align) * align, (mi_rows * 4).div_ceil(align) * align);
        let dims: Vec<(usize, usize)> = (0..np).map(|pl| {
            let (ax, ay) = planes_tx(pl);
            (w >> ax, h >> ay)
        }).collect();
        let max = (1 << bd) - 1;
        let samples = dims
            .iter()
            .map(|&(w, h)| {
                // 8x8 patches: a base value plus a ramp and noise.
                let pw = w.div_ceil(8);
                let patch: Vec<(i32, i32, i32)> = (0..pw * h.div_ceil(8))
                    .map(|_| {
                        let amp = [0, 1, 1 << (bd - 8), 3 << (bd - 8), 12 << (bd - 8)][rng.below(5) as usize];
                        (rng.range(0, max), rng.range(-2, 2) << (bd - 8), amp)
                    })
                    .collect();
                (0..h)
                    .map(|y| {
                        (0..w)
                            .map(|x| {
                                let (base, ramp, amp) = patch[(y / 8) * pw + x / 8];
                                (base + ramp * (x % 8) as i32 + rng.range(-amp, amp) / 2).clamp(0, max)
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        Synth { p, blocks, tx, dims, samples }
    }

    fn to_planes<P: Pixel>(s: &Synth) -> Vec<Plane<P>> {
        s.dims
            .iter()
            .zip(&s.samples)
            .map(|(&(w, h), f)| {
                let mut pl = Plane::<P>::new(w, h);
                for y in 0..h {
                    for x in 0..w {
                        pl.data[y * w + x] = P::new(f[y][x]);
                    }
                }
                pl
            })
            .collect()
    }

    fn from_planes<P: Pixel>(planes: &[Plane<P>]) -> Frame {
        planes.iter().map(|pl| (0..pl.height).map(|y| pl.row(y).iter().map(|v| v.get()).collect()).collect()).collect()
    }

    /// Runs `order` on the planes of `s` and compares with the spec order.
    fn check_frame<P: Pixel>(s: &Synth, order: usize) -> bool {
        let tx: Vec<&[u8]> = s.tx.iter().map(|t| t.as_slice()).collect();
        let mut want = s.samples.clone();
        ref_loop_filter(&s.p, &s.blocks, &tx, &mut want);
        let mut planes = to_planes::<P>(s);
        let views: Vec<PlaneMut<P>> = planes.iter_mut().map(|p| p.view()).collect();
        let n = s.p.bands();
        match order {
            0 => filter_frame(&s.p, &s.blocks, &tx, &views),
            1 => {
                for k in 0..n {
                    filter_row(&s.p, &s.blocks, &tx, &views, k);
                }
            }
            _ => {
                // All pass 0, then pass 1 of the odd bands from the bottom,
                // then the even ones.
                for k in (0..n).rev() {
                    filter_row_pass(&s.p, &s.blocks, &tx, &views, k, 0);
                }
                for k in (0..n).rev().filter(|k| k % 2 == 1) {
                    filter_row_pass(&s.p, &s.blocks, &tx, &views, k, 1);
                }
                for k in (0..n).filter(|k| k % 2 == 0) {
                    filter_row_pass(&s.p, &s.blocks, &tx, &views, k, 1);
                }
            }
        }
        let got = from_planes(&planes);
        for pl in 0..got.len() {
            for y in 0..got[pl].len() {
                assert_eq!(got[pl][y], want[pl][y], "order {order} plane {pl} row {y} {:?}", s.p);
            }
        }
        got != s.samples
    }

    #[test]
    fn frame_matches_spec_order() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let mut changed = 0;
        for iter in 0..60 {
            let (sx, sy, np) = [(1, 1, 3), (0, 0, 3), (1, 0, 3), (1, 1, 1)][iter % 4];
            let bd = [8, 10, 12][iter % 3];
            let s = synth(&mut rng, sx, sy, np, bd);
            for order in 0..3 {
                changed += if bd == 8 { check_frame::<u8>(&s, order) } else { check_frame::<u16>(&s, order) } as usize;
            }
        }
        assert!(changed > 100);
    }

    #[test]
    fn no_panic_on_odd_sizes_and_garbage() {
        let mut rng = Rng(77);
        for iter in 0..300 {
            let (sx, sy, np) = [(1, 1, 3), (0, 0, 3), (1, 0, 3), (0, 0, 1), (1, 1, 1)][iter % 5];
            let mi_cols = rng.range(1, 40) as usize;
            let mi_rows = rng.range(1, 40) as usize;
            let mut p = params(mi_cols, mi_rows, sx, sy, np, [8, 10, 12][iter % 3]);
            p.frame_width = rng.range(1, mi_cols as i32 * 4 + 8) as usize;
            p.frame_height = rng.range(1, mi_rows as i32 * 4 + 8) as usize;
            p.delta_lf_multi = rng.below(2) == 0;
            p.loop_filter_delta_enabled = true;
            let blocks: Vec<BlockInfo> = (0..mi_rows * mi_cols)
                .map(|_| BlockInfo {
                    size: rng.below(BLOCK_SIZES as u64) as u8,
                    skip: rng.below(2) == 0,
                    ref_frame: [rng.range(-1, 7) as i8, NONE],
                    y_mode: rng.below(25) as u8,
                    segment_id: rng.below(8) as u8,
                    delta_lf: std::array::from_fn(|_| rng.range(-63, 63) as i8),
                    ..Default::default()
                })
                .collect();
            let tx: Vec<Vec<u8>> = (0..np)
                .map(|pl| {
                    let (ax, ay) = if pl == 0 { (0, 0) } else { (sx, sy) };
                    (0..((mi_rows + ay) >> ay) * ((mi_cols + ax) >> ax)).map(|_| rng.below(19) as u8).collect()
                })
                .collect();
            let txr: Vec<&[u8]> = tx.iter().map(|t| t.as_slice()).collect();
            // Tight planes: just the 4x4 units (chroma rounded up).
            let mut planes: Vec<Plane<u16>> = (0..np)
                .map(|pl| {
                    let (ax, ay) = if pl == 0 { (0, 0) } else { (sx, sy) };
                    let mut pl = Plane::<u16>::new((mi_cols * 4).div_ceil(1 << ax), (mi_rows * 4).div_ceil(1 << ay));
                    let max = (1 << p.bit_depth) - 1;
                    for v in pl.data.iter_mut() {
                        *v = (rng.below(4) as u16 * 3 + 500).min(max);
                    }
                    pl
                })
                .collect();
            let views: Vec<PlaneMut<u16>> = planes.iter_mut().map(|p| p.view()).collect();
            filter_frame(&p, &blocks, &txr, &views);
            for k in 0..p.bands() {
                filter_row_pass(&p, &blocks, &txr, &views, k, 1);
            }
        }
    }

    #[test]
    fn levels_zero_leave_frame() {
        let mut rng = Rng(5);
        let mut s = synth(&mut rng, 1, 1, 3, 8);
        s.p.loop_filter_level[0] = 0;
        s.p.loop_filter_level[1] = 0;
        let tx: Vec<&[u8]> = s.tx.iter().map(|t| t.as_slice()).collect();
        let mut planes = to_planes::<u8>(&s);
        let views: Vec<PlaneMut<u8>> = planes.iter_mut().map(|p| p.view()).collect();
        filter_frame(&s.p, &s.blocks, &tx, &views);
        assert_eq!(from_planes(&planes), s.samples);
    }
}
