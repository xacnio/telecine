//! Motion vector prediction: the find MV stack process with the contexts of
//! the inter mode syntax, the has overlappable candidates process and the
//! find warp samples process.
//!
//! A tile owns one [`MvPred`]. Per tile call [`MvPred::start_tile`], and after
//! each block of the tile (intra or inter) has been stored in the grid call
//! [`MvPred::mark_decoded`]: that is how the spec's "RefFrames[][] has been
//! written for this frame" is known.
//!
//! What the syntax reads after [`MvPred::find_mv_stack`]:
//! - `num_mv_found` (`NumMvFound`): drl_mode presence, assign_mv's NEWMV case.
//! - `ref_stack_mv[idx][list]` (`RefStackMv`, as `[row, col]`): assign_mv's PredMv.
//!   Entries below `Max(num_mv_found, 2)` are written for list 0, and for list 1
//!   when compound.
//! - `global_mvs[list]` (`GlobalMvs`): PredMv of GLOBALMV / GLOBAL_GLOBALMV.
//! - `new_mv_context`, `ref_mv_context`, `zero_mv_context`: the cdfs of new_mv,
//!   ref_mv, zero_mv and (with `ref_mv_context >> 1` and `new_mv_context`) of compound_mode.
//! - `drl_ctx_stack[idx]` (`DrlCtxStack`): the cdf of drl_mode.
//!
//! `new_mv_count` and `weight_stack` are left as the process leaves them; the
//! syntax does not read them.
//!
//! Intra block copy: set `ref_frame` to `[INTRA_FRAME, NONE]` and call
//! `find_mv_stack` like for a single reference block (the spec's
//! `find_mv_stack(0)`); `global_mvs[0]` is then zero and `ref_stack_mv[0][0]`
//! and `ref_stack_mv[1][0]` are always written. assign_mv then takes
//! `ref_stack_mv[0][0]`, else `ref_stack_mv[1][0]` if the first is zero, else its
//! fixed superblock offset. Intra block copy blocks must be stored with
//! `is_inter` true, `ref_frame` `[INTRA_FRAME, NONE]` and `y_mode` `DC_PRED`, as the
//! spec stores them.

#![allow(dead_code)]

use super::common::*;
use super::mfmv::MotionField;

pub(crate) const MAX_REF_MV_STACK_SIZE: usize = 8;
pub(crate) const REF_CAT_LEVEL: u32 = 640;
pub(crate) const MV_BORDER: i32 = 128;
pub(crate) const LEAST_SQUARES_SAMPLES_MAX: usize = 8;

/// What the motion vector prediction reads of the frame header.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MvFrame {
    pub use_ref_frame_mvs: bool,
    pub allow_high_precision_mv: bool,
    /// `force_integer_mv` of the frame (1 in intra frames).
    pub force_integer_mv: bool,
    /// `GmType[ref]`, index 0 unused.
    pub gm_type: [u8; 8],
    /// `gm_params[ref]`, index 0 unused.
    pub gm_params: [[i32; 6]; 8],
    /// `RefFrameSignBias[ref]`, index 0 unused.
    pub ref_frame_sign_bias: [bool; 8],
}

/// The block being predicted.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MvBlock {
    /// `MiRow`, `MiCol`: inside the tile.
    pub mi_row: usize,
    pub mi_col: usize,
    /// `MiSize`.
    pub mi_size: u8,
    /// `RefFrame[0]` and `[1]`: compound if `ref_frame[1] > INTRA_FRAME`.
    pub ref_frame: [i8; 2],
}

/// `has_newmv(mode)`.
#[inline]
pub(crate) fn has_newmv(mode: u8) -> bool {
    matches!(mode, NEWMV | NEW_NEWMV | NEAR_NEWMV | NEW_NEARMV | NEAREST_NEWMV | NEW_NEARESTMV)
}

/// The lower precision process.
#[inline]
pub(crate) fn lower_mv_precision(mv: &mut [i32; 2], allow_high_precision_mv: bool, force_integer_mv: bool) {
    if allow_high_precision_mv {
        return;
    }
    for v in mv.iter_mut() {
        if force_integer_mv {
            let a_int = (v.abs() + 3) >> 3;
            *v = if *v > 0 { a_int << 3 } else { -(a_int << 3) };
        } else if *v & 1 != 0 {
            *v += if *v > 0 { -1 } else { 1 };
        }
    }
}

/// `Clip3(lo, hi, v)`.
#[inline]
fn clip3(lo: i32, hi: i32, v: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline]
fn n4w(size: u8) -> i32 {
    NUM_4X4_W[(size as usize).min(BLOCK_SIZES - 1)] as i32
}

#[inline]
fn n4h(size: u8) -> i32 {
    NUM_4X4_H[(size as usize).min(BLOCK_SIZES - 1)] as i32
}

#[inline]
fn mv_of(m: Mv) -> [i32; 2] {
    [m.row as i32, m.col as i32]
}

/// A unit of the current tile that has been decoded.
#[inline]
fn unit(grid: &Grid, r: i32, c: i32) -> &BlockInfo {
    // SAFETY: Callers pass decoded units inside the current tile: only this
    // tile's thread writes them, and not while it predicts. `at` checks bounds.
    unsafe { grid.at(r as usize, c as usize) }
}

/// The motion vector prediction state of a tile, and its outputs.
#[derive(Clone, Debug)]
pub(crate) struct MvPred {
    /// `NumMvFound`.
    pub num_mv_found: usize,
    /// `NewMvCount`.
    pub new_mv_count: u32,
    /// `RefStackMv[idx][list]` as `[row, col]`.
    pub ref_stack_mv: [[[i32; 2]; 2]; MAX_REF_MV_STACK_SIZE],
    /// `WeightStack`.
    pub weight_stack: [u32; MAX_REF_MV_STACK_SIZE],
    /// `GlobalMvs[list]` (list 1 only when compound).
    pub global_mvs: [[i32; 2]; 2],
    /// `NewMvContext`, 0..=5.
    pub new_mv_context: u8,
    /// `RefMvContext`, 0..=5.
    pub ref_mv_context: u8,
    /// `ZeroMvContext`, 0..=1.
    pub zero_mv_context: u8,
    /// `DrlCtxStack`, 0..=2.
    pub drl_ctx_stack: [u8; MAX_REF_MV_STACK_SIZE],

    /// `NumSamples` of the find warp samples process.
    pub num_samples: usize,
    /// `NumSamplesScanned`.
    pub num_samples_scanned: usize,
    /// `CandList[i]`, i < `num_samples`.
    pub cand_list: [[i32; 4]; LEAST_SQUARES_SAMPLES_MAX],

    // The tile: MiRowStart, MiRowEnd, MiColStart, MiColEnd, and the frame size.
    row_start: i32,
    row_end: i32,
    col_start: i32,
    col_end: i32,
    mi_rows: i32,
    mi_cols: i32,
    /// Per column of the tile, the row below the last decoded unit.
    col_height: Vec<i32>,

    // The block.
    mi_row: i32,
    mi_col: i32,
    mi_size: u8,
    bw4: i32,
    bh4: i32,
    ref_frame: [i8; 2],
    compound: bool,
    high_precision: bool,
    integer: bool,
    /// `GmType[RefFrame[list]] > TRANSLATION`.
    gm_warped: [bool; 2],
    sign_bias: [bool; 8],
    found_match: bool,
}

impl Default for MvPred {
    fn default() -> Self {
        Self::new()
    }
}

impl MvPred {
    pub fn new() -> Self {
        Self {
            num_mv_found: 0,
            new_mv_count: 0,
            ref_stack_mv: [[[0; 2]; 2]; MAX_REF_MV_STACK_SIZE],
            weight_stack: [0; MAX_REF_MV_STACK_SIZE],
            global_mvs: [[0; 2]; 2],
            new_mv_context: 0,
            ref_mv_context: 0,
            zero_mv_context: 0,
            drl_ctx_stack: [0; MAX_REF_MV_STACK_SIZE],
            num_samples: 0,
            num_samples_scanned: 0,
            cand_list: [[0; 4]; LEAST_SQUARES_SAMPLES_MAX],
            row_start: 0,
            row_end: 0,
            col_start: 0,
            col_end: 0,
            mi_rows: 0,
            mi_cols: 0,
            col_height: Vec::new(),
            mi_row: 0,
            mi_col: 0,
            mi_size: BLOCK_4X4,
            bw4: 1,
            bh4: 1,
            ref_frame: [INTRA_FRAME, NONE],
            compound: false,
            high_precision: false,
            integer: false,
            gm_warped: [false; 2],
            sign_bias: [false; 8],
            found_match: false,
        }
    }

    /// Starts a tile of the frame `grid` holds (`MiRows` by `MiCols`): rows
    /// `MiRowStart..MiRowEnd`, columns `MiColStart..MiColEnd`. Nothing of it is
    /// decoded yet.
    pub fn start_tile(&mut self, grid: &Grid, row_start: usize, row_end: usize, col_start: usize, col_end: usize) {
        self.mi_rows = grid.rows as i32;
        self.mi_cols = grid.cols as i32;
        self.row_end = row_end.min(grid.rows) as i32;
        self.col_end = col_end.min(grid.cols) as i32;
        self.row_start = (row_start as i32).min(self.row_end);
        self.col_start = (col_start as i32).min(self.col_end);
        self.col_height.clear();
        self.col_height.resize((self.col_end - self.col_start) as usize, self.row_start);
    }

    /// Notes that the block at (`mi_row`, `mi_col`) of size `mi_size` has been
    /// decoded and stored in the grid.
    pub fn mark_decoded(&mut self, mi_row: usize, mi_col: usize, mi_size: u8) {
        let bottom = mi_row as i32 + n4h(mi_size);
        let c0 = (mi_col as i32).max(self.col_start);
        let c1 = (mi_col as i32 + n4w(mi_size)).min(self.col_end);
        for c in c0..c1 {
            let h = &mut self.col_height[(c - self.col_start) as usize];
            *h = (*h).max(bottom);
        }
    }

    /// `is_inside(r, c)`: within the tile.
    #[inline]
    fn is_inside(&self, r: i32, c: i32) -> bool {
        c >= self.col_start && c < self.col_end && r >= self.row_start && r < self.row_end
    }

    /// Whether the unit (inside the tile) has been written for this frame.
    #[inline]
    fn written(&self, r: i32, c: i32) -> bool {
        self.col_height.get((c - self.col_start) as usize).is_some_and(|&h| r < h)
    }

    fn set_block(&mut self, blk: &MvBlock) {
        self.mi_row = blk.mi_row as i32;
        self.mi_col = blk.mi_col as i32;
        self.mi_size = blk.mi_size.min(BLOCK_SIZES as u8 - 1);
        self.bw4 = n4w(self.mi_size);
        self.bh4 = n4h(self.mi_size);
        self.ref_frame = blk.ref_frame;
        self.compound = blk.ref_frame[1] > INTRA_FRAME;
    }

    /// The find MV stack process for `blk`, with `isCompound` equal to
    /// `blk.ref_frame[1] > INTRA_FRAME`. `mf` is the frame's motion field, read when
    /// `frame.use_ref_frame_mvs` is set (`None` then reads as no motion).
    pub fn find_mv_stack(&mut self, grid: &Grid, frame: &MvFrame, mf: Option<&MotionField>, blk: &MvBlock) {
        self.set_block(blk);
        self.high_precision = frame.allow_high_precision_mv;
        self.integer = frame.force_integer_mv;
        self.sign_bias = frame.ref_frame_sign_bias;
        for list in 0..2 {
            let rf = self.ref_frame[list];
            self.gm_warped[list] =
                rf > INTRA_FRAME && frame.gm_type.get(rf as usize).is_some_and(|&t| t > TRANSLATION);
        }
        let (bw4, bh4) = (self.bw4, self.bh4);

        self.num_mv_found = 0;
        self.new_mv_count = 0;
        self.global_mvs[0] = self.setup_global_mv(0, frame);
        if self.compound {
            self.global_mvs[1] = self.setup_global_mv(1, frame);
        }
        self.found_match = false;
        self.scan_row(grid, -1);
        let mut found_above = self.found_match;
        self.found_match = false;
        self.scan_col(grid, -1);
        let mut found_left = self.found_match;
        self.found_match = false;
        if bw4.max(bh4) <= 16 {
            self.scan_point(grid, -1, bw4);
        }
        if self.found_match {
            found_above = true;
        }
        let close_matches = found_above as u32 + found_left as u32;
        let num_nearest = self.num_mv_found;
        let num_new = self.new_mv_count;
        for w in &mut self.weight_stack[..num_nearest] {
            *w += REF_CAT_LEVEL;
        }
        self.zero_mv_context = 0;
        if frame.use_ref_frame_mvs {
            self.temporal_scan(mf);
        }
        self.scan_point(grid, -1, -1);
        if self.found_match {
            found_above = true;
        }
        self.found_match = false;
        self.scan_row(grid, -3);
        if self.found_match {
            found_above = true;
        }
        self.found_match = false;
        self.scan_col(grid, -3);
        if self.found_match {
            found_left = true;
        }
        self.found_match = false;
        if bh4 > 1 {
            self.scan_row(grid, -5);
        }
        if self.found_match {
            found_above = true;
        }
        self.found_match = false;
        if bw4 > 1 {
            self.scan_col(grid, -5);
        }
        if self.found_match {
            found_left = true;
        }
        let total_matches = found_above as u32 + found_left as u32;
        self.sort(0, num_nearest);
        self.sort(num_nearest, self.num_mv_found);
        if self.num_mv_found < 2 {
            self.extra_search(grid);
        }
        self.context_and_clamping(close_matches, total_matches, num_new);
    }

    /// The setup global MV process.
    fn setup_global_mv(&self, list: usize, frame: &MvFrame) -> [i32; 2] {
        let rf = self.ref_frame[list];
        let typ = if rf > INTRA_FRAME && (rf as usize) < 8 { frame.gm_type[rf as usize] } else { IDENTITY };
        let mut mv = [0i32; 2];
        if typ == TRANSLATION {
            let gm = &frame.gm_params[rf as usize];
            mv = [gm[0] >> (WARPEDMODEL_PREC_BITS - 3), gm[1] >> (WARPEDMODEL_PREC_BITS - 3)];
        } else if typ != IDENTITY {
            let gm = frame.gm_params[rf as usize].map(|v| v as i64);
            let x = (self.mi_col * 4 + (self.bw4 * 4) / 2 - 1) as i64;
            let y = (self.mi_row * 4 + (self.bh4 * 4) / 2 - 1) as i64;
            let one = 1i64 << WARPEDMODEL_PREC_BITS;
            let xc = (gm[2] - one) * x + gm[3] * y + gm[0];
            let yc = gm[4] * x + (gm[5] - one) * y + gm[1];
            let lim = 1i64 << 30;
            let (r, c) = if self.high_precision {
                (round2_signed_64(yc, WARPEDMODEL_PREC_BITS - 3), round2_signed_64(xc, WARPEDMODEL_PREC_BITS - 3))
            } else {
                (
                    round2_signed_64(yc, WARPEDMODEL_PREC_BITS - 2) * 2,
                    round2_signed_64(xc, WARPEDMODEL_PREC_BITS - 2) * 2,
                )
            };
            mv = [r.clamp(-lim, lim) as i32, c.clamp(-lim, lim) as i32];
        }
        lower_mv_precision(&mut mv, self.high_precision, self.integer);
        mv
    }

    #[inline]
    fn lower(&self, mv: &mut [i32; 2]) {
        lower_mv_precision(mv, self.high_precision, self.integer);
    }

    /// The scan row process.
    fn scan_row(&mut self, grid: &Grid, delta_row: i32) {
        let bw4 = self.bw4;
        let end4 = bw4.min(self.mi_cols - self.mi_col).min(16);
        let mut delta_row = delta_row;
        let mut delta_col = 0;
        let use_step16 = bw4 >= 16;
        let far = delta_row.abs() > 1;
        if far {
            delta_row += self.mi_row & 1;
            delta_col = 1 - (self.mi_col & 1);
        }
        let mut i = 0;
        while i < end4 {
            let mv_row = self.mi_row + delta_row;
            let mv_col = self.mi_col + delta_col + i;
            if !self.is_inside(mv_row, mv_col) {
                break;
            }
            let b = unit(grid, mv_row, mv_col);
            let mut len = bw4.min(n4w(b.size));
            if far {
                len = len.max(2);
            }
            if use_step16 {
                len = len.max(4);
            }
            self.add_ref_mv_candidate(b, (len * 2) as u32);
            i += len;
        }
    }

    /// The scan col process.
    fn scan_col(&mut self, grid: &Grid, delta_col: i32) {
        let bh4 = self.bh4;
        let end4 = bh4.min(self.mi_rows - self.mi_row).min(16);
        let mut delta_row = 0;
        let mut delta_col = delta_col;
        let use_step16 = bh4 >= 16;
        let far = delta_col.abs() > 1;
        if far {
            delta_row = 1 - (self.mi_row & 1);
            delta_col += self.mi_col & 1;
        }
        let mut i = 0;
        while i < end4 {
            let mv_row = self.mi_row + delta_row + i;
            let mv_col = self.mi_col + delta_col;
            if !self.is_inside(mv_row, mv_col) {
                break;
            }
            let b = unit(grid, mv_row, mv_col);
            let mut len = bh4.min(n4h(b.size));
            if far {
                len = len.max(2);
            }
            if use_step16 {
                len = len.max(4);
            }
            self.add_ref_mv_candidate(b, (len * 2) as u32);
            i += len;
        }
    }

    /// The scan point process.
    fn scan_point(&mut self, grid: &Grid, delta_row: i32, delta_col: i32) {
        let mv_row = self.mi_row + delta_row;
        let mv_col = self.mi_col + delta_col;
        if self.is_inside(mv_row, mv_col) && self.written(mv_row, mv_col) {
            self.add_ref_mv_candidate(unit(grid, mv_row, mv_col), 4);
        }
    }

    /// The add reference motion vector process.
    #[inline]
    fn add_ref_mv_candidate(&mut self, b: &BlockInfo, weight: u32) {
        if !b.is_inter {
            return;
        }
        if !self.compound {
            for cand_list in 0..2 {
                if b.ref_frame[cand_list] == self.ref_frame[0] {
                    self.search_stack(b, cand_list, weight);
                }
            }
        } else if b.ref_frame == self.ref_frame {
            self.compound_search_stack(b, weight);
        }
    }

    /// The search stack process.
    fn search_stack(&mut self, b: &BlockInfo, cand_list: usize, weight: u32) {
        let cand_mode = b.y_mode;
        let large = block_w(b.size.min(BLOCK_SIZES as u8 - 1)).min(block_h(b.size.min(BLOCK_SIZES as u8 - 1))) >= 8;
        let mut cand = if (cand_mode == GLOBALMV || cand_mode == GLOBAL_GLOBALMV) && self.gm_warped[0] && large {
            self.global_mvs[0]
        } else {
            mv_of(b.mv[cand_list])
        };
        self.lower(&mut cand);
        if has_newmv(cand_mode) {
            self.new_mv_count += 1;
        }
        self.found_match = true;
        let n = self.num_mv_found;
        if let Some(idx) = (0..n).find(|&i| self.ref_stack_mv[i][0] == cand) {
            self.weight_stack[idx] += weight;
        } else if n < MAX_REF_MV_STACK_SIZE {
            self.ref_stack_mv[n][0] = cand;
            self.weight_stack[n] = weight;
            self.num_mv_found += 1;
        }
    }

    /// The compound search stack process.
    fn compound_search_stack(&mut self, b: &BlockInfo, weight: u32) {
        let mut cand = [mv_of(b.mv[0]), mv_of(b.mv[1])];
        let cand_mode = b.y_mode;
        if cand_mode == GLOBAL_GLOBALMV {
            for list in 0..2 {
                if self.gm_warped[list] {
                    cand[list] = self.global_mvs[list];
                }
            }
        }
        for c in cand.iter_mut() {
            self.lower(c);
        }
        self.found_match = true;
        let n = self.num_mv_found;
        if let Some(idx) = (0..n).find(|&i| self.ref_stack_mv[i] == cand) {
            self.weight_stack[idx] += weight;
        } else if n < MAX_REF_MV_STACK_SIZE {
            self.ref_stack_mv[n] = cand;
            self.weight_stack[n] = weight;
            self.num_mv_found += 1;
        }
        if has_newmv(cand_mode) {
            self.new_mv_count += 1;
        }
    }

    /// The temporal scan process.
    fn temporal_scan(&mut self, mf: Option<&MotionField>) {
        let (bw4, bh4) = (self.bw4, self.bh4);
        let step_w4 = if bw4 >= 16 { 4 } else { 2 };
        let step_h4 = if bh4 >= 16 { 4 } else { 2 };
        let mut delta_row = 0;
        while delta_row < bh4.min(16) {
            let mut delta_col = 0;
            while delta_col < bw4.min(16) {
                self.add_tpl_ref_mv(mf, delta_row, delta_col);
                delta_col += step_w4;
            }
            delta_row += step_h4;
        }
        let allow_extension =
            bh4 >= n4h(BLOCK_8X8) && bh4 < n4h(BLOCK_64X64) && bw4 >= n4w(BLOCK_8X8) && bw4 < n4w(BLOCK_64X64);
        if allow_extension {
            for (delta_row, delta_col) in [(bh4, -2), (bh4, bw4), (bh4 - 2, bw4)] {
                let row = (self.mi_row & 15) + delta_row;
                let col = (self.mi_col & 15) + delta_col;
                if (0..16).contains(&row) && (0..16).contains(&col) {
                    self.add_tpl_ref_mv(mf, delta_row, delta_col);
                }
            }
        }
    }

    /// The temporal sample process.
    fn add_tpl_ref_mv(&mut self, mf: Option<&MotionField>, delta_row: i32, delta_col: i32) {
        let mv_row = (self.mi_row + delta_row) | 1;
        let mv_col = (self.mi_col + delta_col) | 1;
        if !self.is_inside(mv_row, mv_col) {
            return;
        }
        let (x8, y8) = ((mv_col >> 1) as usize, (mv_row >> 1) as usize);
        let at_origin = delta_row == 0 && delta_col == 0;
        if at_origin {
            self.zero_mv_context = 1;
        }
        let get = |rf: i8| mf.and_then(|m| m.get(rf, y8, x8));
        let far = |a: [i32; 2], g: [i32; 2]| (a[0] - g[0]).abs() >= 16 || (a[1] - g[1]).abs() >= 16;
        let n = self.num_mv_found;
        if !self.compound {
            let Some(mut cand) = get(self.ref_frame[0]) else { return };
            self.lower(&mut cand);
            if at_origin {
                self.zero_mv_context = far(cand, self.global_mvs[0]) as u8;
            }
            if let Some(idx) = (0..n).find(|&i| self.ref_stack_mv[i][0] == cand) {
                self.weight_stack[idx] += 2;
            } else if n < MAX_REF_MV_STACK_SIZE {
                self.ref_stack_mv[n][0] = cand;
                self.weight_stack[n] = 2;
                self.num_mv_found += 1;
            }
        } else {
            let Some(mut cand0) = get(self.ref_frame[0]) else { return };
            let Some(mut cand1) = get(self.ref_frame[1]) else { return };
            self.lower(&mut cand0);
            self.lower(&mut cand1);
            if at_origin {
                self.zero_mv_context =
                    (far(cand0, self.global_mvs[0]) || far(cand1, self.global_mvs[1])) as u8;
            }
            let cand = [cand0, cand1];
            if let Some(idx) = (0..n).find(|&i| self.ref_stack_mv[i] == cand) {
                self.weight_stack[idx] += 2;
            } else if n < MAX_REF_MV_STACK_SIZE {
                self.ref_stack_mv[n] = cand;
                self.weight_stack[n] = 2;
                self.num_mv_found += 1;
            }
        }
    }

    /// The sorting process: a stable sort by weight, largest first.
    fn sort(&mut self, start: usize, end: usize) {
        let mut end = end;
        while end > start {
            let mut new_end = start;
            for idx in start + 1..end {
                if self.weight_stack[idx - 1] < self.weight_stack[idx] {
                    self.weight_stack.swap(idx - 1, idx);
                    self.ref_stack_mv.swap(idx - 1, idx);
                    new_end = idx;
                }
            }
            end = new_end;
        }
    }

    /// The extra search process.
    fn extra_search(&mut self, grid: &Grid) {
        let mut ref_id_count = [0usize; 2];
        let mut ref_diff_count = [0usize; 2];
        let mut ref_id_mvs = [[[0i32; 2]; 2]; 2];
        let mut ref_diff_mvs = [[[0i32; 2]; 2]; 2];
        let w4 = self.bw4.min(16).min(self.mi_cols - self.mi_col);
        let h4 = self.bh4.min(16).min(self.mi_rows - self.mi_row);
        let num4x4 = w4.min(h4);
        for pass in 0..2 {
            let mut idx = 0;
            while idx < num4x4 && self.num_mv_found < 2 {
                let (mv_row, mv_col) =
                    if pass == 0 { (self.mi_row - 1, self.mi_col + idx) } else { (self.mi_row + idx, self.mi_col - 1) };
                if !self.is_inside(mv_row, mv_col) {
                    break;
                }
                let b = unit(grid, mv_row, mv_col);
                if self.compound {
                    let (ic, dc) = (&mut ref_id_count, &mut ref_diff_count);
                    self.add_extra_compound(b, ic, dc, &mut ref_id_mvs, &mut ref_diff_mvs);
                } else {
                    self.add_extra_single(b);
                }
                idx += if pass == 0 { n4w(b.size) } else { n4h(b.size) };
            }
        }
        if self.compound {
            let mut combined = [[[0i32; 2]; 2]; 2];
            for list in 0..2 {
                let mut comp_count = 0;
                for &mv in &ref_id_mvs[list][..ref_id_count[list]] {
                    combined[comp_count][list] = mv;
                    comp_count += 1;
                }
                let mut idx = 0;
                while idx < ref_diff_count[list] && comp_count < 2 {
                    combined[comp_count][list] = ref_diff_mvs[list][idx];
                    comp_count += 1;
                    idx += 1;
                }
                while comp_count < 2 {
                    combined[comp_count][list] = self.global_mvs[list];
                    comp_count += 1;
                }
            }
            let n = self.num_mv_found;
            if n == 1 {
                self.ref_stack_mv[n] = if combined[0] == self.ref_stack_mv[0] { combined[1] } else { combined[0] };
                self.weight_stack[n] = 2;
                self.num_mv_found += 1;
            } else {
                for c in combined {
                    let n = self.num_mv_found;
                    self.ref_stack_mv[n] = c;
                    self.weight_stack[n] = 2;
                    self.num_mv_found += 1;
                }
            }
        } else {
            for idx in self.num_mv_found..2 {
                self.ref_stack_mv[idx][0] = self.global_mvs[0];
            }
        }
    }

    /// The add extra MV candidate process, compound case.
    fn add_extra_compound(
        &self,
        b: &BlockInfo,
        id_count: &mut [usize; 2],
        diff_count: &mut [usize; 2],
        id_mvs: &mut [[[i32; 2]; 2]; 2],
        diff_mvs: &mut [[[i32; 2]; 2]; 2],
    ) {
        for cand_list in 0..2 {
            let cand_ref = b.ref_frame[cand_list];
            if cand_ref <= INTRA_FRAME || cand_ref > ALTREF_FRAME {
                continue;
            }
            for list in 0..2 {
                let mut cand = mv_of(b.mv[cand_list]);
                if cand_ref == self.ref_frame[list] && id_count[list] < 2 {
                    id_mvs[list][id_count[list]] = cand;
                    id_count[list] += 1;
                } else if diff_count[list] < 2 {
                    if self.sign_bias[cand_ref as usize] != self.bias_of(self.ref_frame[list]) {
                        cand = [-cand[0], -cand[1]];
                    }
                    diff_mvs[list][diff_count[list]] = cand;
                    diff_count[list] += 1;
                }
            }
        }
    }

    /// The add extra MV candidate process, single case.
    fn add_extra_single(&mut self, b: &BlockInfo) {
        for cand_list in 0..2 {
            let cand_ref = b.ref_frame[cand_list];
            if cand_ref <= INTRA_FRAME || cand_ref > ALTREF_FRAME {
                continue;
            }
            let mut cand = mv_of(b.mv[cand_list]);
            if self.sign_bias[cand_ref as usize] != self.bias_of(self.ref_frame[0]) {
                cand = [-cand[0], -cand[1]];
            }
            let n = self.num_mv_found;
            if !(0..n).any(|i| self.ref_stack_mv[i][0] == cand) && n < MAX_REF_MV_STACK_SIZE {
                self.ref_stack_mv[n][0] = cand;
                self.weight_stack[n] = 2;
                self.num_mv_found += 1;
            }
        }
    }

    #[inline]
    fn bias_of(&self, rf: i8) -> bool {
        rf >= 0 && self.sign_bias.get(rf as usize).copied().unwrap_or(false)
    }

    /// The context and clamping process.
    fn context_and_clamping(&mut self, close_matches: u32, total_matches: u32, num_new: u32) {
        let n = self.num_mv_found;
        for idx in 0..n {
            let mut z = 0;
            if idx + 1 < n {
                let (w0, w1) = (self.weight_stack[idx], self.weight_stack[idx + 1]);
                if w0 >= REF_CAT_LEVEL {
                    if w1 < REF_CAT_LEVEL {
                        z = 1;
                    }
                } else {
                    z = 2;
                }
            }
            self.drl_ctx_stack[idx] = z;
        }
        let num_lists = if self.compound { 2 } else { 1 };
        let (bw, bh) = (self.bw4 * 4, self.bh4 * 4);
        for list in 0..num_lists {
            for idx in 0..n {
                let mv = &mut self.ref_stack_mv[idx][list];
                mv[0] = clamp_mv_row(mv[0], MV_BORDER + bh * 8, self.mi_row, self.bh4, self.mi_rows);
                mv[1] = clamp_mv_col(mv[1], MV_BORDER + bw * 8, self.mi_col, self.bw4, self.mi_cols);
            }
        }
        let num_new = num_new.min(1) as u8;
        match close_matches {
            0 => {
                self.new_mv_context = total_matches.min(1) as u8;
                self.ref_mv_context = total_matches as u8;
            }
            1 => {
                self.new_mv_context = 3 - num_new;
                self.ref_mv_context = 2 + total_matches as u8;
            }
            _ => {
                self.new_mv_context = 5 - num_new;
                self.ref_mv_context = 5;
            }
        }
    }

    /// The has overlappable candidates process for `blk`.
    pub fn has_overlappable_candidates(&self, grid: &Grid, blk: &MvBlock) -> bool {
        let (mi_row, mi_col) = (blk.mi_row as i32, blk.mi_col as i32);
        let size = blk.mi_size.min(BLOCK_SIZES as u8 - 1);
        if self.is_inside(mi_row - 1, mi_col) {
            let end = self.mi_cols.min(mi_col + n4w(size));
            let mut x4 = mi_col;
            while x4 < end {
                let c = x4 | 1;
                if self.is_inside(mi_row - 1, c) && unit(grid, mi_row - 1, c).ref_frame[0] > INTRA_FRAME {
                    return true;
                }
                x4 += 2;
            }
        }
        if self.is_inside(mi_row, mi_col - 1) {
            let end = self.mi_rows.min(mi_row + n4h(size));
            let mut y4 = mi_row;
            while y4 < end {
                let r = y4 | 1;
                if self.is_inside(r, mi_col - 1) && unit(grid, r, mi_col - 1).ref_frame[0] > INTRA_FRAME {
                    return true;
                }
                y4 += 2;
            }
        }
        false
    }

    /// The find warp samples process for `blk` with its motion vector `mv`
    /// (`Mv[0]`, as `[row, col]`): sets `num_samples`, `num_samples_scanned` and
    /// `cand_list`.
    pub fn find_warp_samples(&mut self, grid: &Grid, blk: &MvBlock, mv: [i32; 2]) {
        self.set_block(blk);
        self.num_samples = 0;
        self.num_samples_scanned = 0;
        let (mi_row, mi_col) = (self.mi_row, self.mi_col);
        let (w4, h4) = (self.bw4, self.bh4);
        let mut do_top_left = true;
        let mut do_top_right = true;
        if self.is_inside(mi_row - 1, mi_col) {
            let src_w = n4w(unit(grid, mi_row - 1, mi_col).size);
            if w4 <= src_w {
                let col_offset = -(mi_col & (src_w - 1));
                if col_offset < 0 {
                    do_top_left = false;
                }
                if col_offset + src_w > w4 {
                    do_top_right = false;
                }
                self.add_sample(grid, mv, -1, 0);
            } else {
                let end = w4.min(self.mi_cols - mi_col);
                let mut i = 0;
                while i < end {
                    if !self.is_inside(mi_row - 1, mi_col + i) {
                        break;
                    }
                    let src_w = n4w(unit(grid, mi_row - 1, mi_col + i).size);
                    let step = w4.min(src_w);
                    self.add_sample(grid, mv, -1, i);
                    i += step;
                }
            }
        }
        if self.is_inside(mi_row, mi_col - 1) {
            let src_h = n4h(unit(grid, mi_row, mi_col - 1).size);
            if h4 <= src_h {
                let row_offset = -(mi_row & (src_h - 1));
                if row_offset < 0 {
                    do_top_left = false;
                }
                self.add_sample(grid, mv, 0, -1);
            } else {
                let end = h4.min(self.mi_rows - mi_row);
                let mut i = 0;
                while i < end {
                    if !self.is_inside(mi_row + i, mi_col - 1) {
                        break;
                    }
                    let src_h = n4h(unit(grid, mi_row + i, mi_col - 1).size);
                    let step = h4.min(src_h);
                    self.add_sample(grid, mv, i, -1);
                    i += step;
                }
            }
        }
        if do_top_left {
            self.add_sample(grid, mv, -1, -1);
        }
        if do_top_right && w4.max(h4) <= 16 {
            self.add_sample(grid, mv, -1, w4);
        }
        if self.num_samples == 0 && self.num_samples_scanned > 0 {
            self.num_samples = 1;
        }
    }

    /// The add sample process.
    fn add_sample(&mut self, grid: &Grid, mv: [i32; 2], delta_row: i32, delta_col: i32) {
        if self.num_samples_scanned >= LEAST_SQUARES_SAMPLES_MAX {
            return;
        }
        let mv_row = self.mi_row + delta_row;
        let mv_col = self.mi_col + delta_col;
        if !self.is_inside(mv_row, mv_col) || !self.written(mv_row, mv_col) {
            return;
        }
        let b = unit(grid, mv_row, mv_col);
        if b.ref_frame[0] != self.ref_frame[0] || b.ref_frame[1] != NONE {
            return;
        }
        let cand_w4 = n4w(b.size);
        let cand_h4 = n4h(b.size);
        let cand_row = mv_row & !(cand_h4 - 1);
        let cand_col = mv_col & !(cand_w4 - 1);
        let mid_y = cand_row * 4 + cand_h4 * 2 - 1;
        let mid_x = cand_col * 4 + cand_w4 * 2 - 1;
        let threshold = clip3(16, 112, (self.bw4 * 4).max(self.bh4 * 4));
        // Mvs[candRow][candCol]: the unit read belongs to the same block.
        let cmv = mv_of(b.mv[0]);
        let valid = (cmv[0] - mv[0]).abs() + (cmv[1] - mv[1]).abs() <= threshold;
        let cand = [mid_y * 8, mid_x * 8, mid_y * 8 + cmv[0], mid_x * 8 + cmv[1]];
        self.num_samples_scanned += 1;
        if !valid && self.num_samples_scanned > 1 {
            return;
        }
        self.cand_list[self.num_samples] = cand;
        if valid {
            self.num_samples += 1;
        }
    }
}

/// `clamp_mv_row(mvec, border)` for a block at `mi_row` of `bh4` rows of 4.
#[inline]
pub(crate) fn clamp_mv_row(mvec: i32, border: i32, mi_row: i32, bh4: i32, mi_rows: i32) -> i32 {
    let to_top = -((mi_row * 4) * 8);
    let to_bottom = ((mi_rows - bh4 - mi_row) * 4) * 8;
    clip3(to_top - border, to_bottom + border, mvec)
}

/// `clamp_mv_col(mvec, border)` for a block at `mi_col` of `bw4` columns of 4.
#[inline]
pub(crate) fn clamp_mv_col(mvec: i32, border: i32, mi_col: i32, bw4: i32, mi_cols: i32) -> i32 {
    let to_left = -((mi_col * 4) * 8);
    let to_right = ((mi_cols - bw4 - mi_col) * 4) * 8;
    clip3(to_left - border, to_right + border, mvec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::av1dec::mfmv::{OrderInfo, SavedMotion, motion_field, save_motion};

    /// A frame being built: blocks are stored in decode order, then the tile
    /// state learns which ones are decoded.
    struct Frame {
        data: Vec<BlockInfo>,
        cols: usize,
        rows: usize,
        placed: Vec<(usize, usize, u8)>,
    }

    impl Frame {
        fn new(cols: usize, rows: usize) -> Self {
            Self { data: vec![BlockInfo::default(); cols * rows], cols, rows, placed: Vec::new() }
        }

        /// Stores a block; `decoded` false leaves it in the grid unmarked.
        fn put(&mut self, r: usize, c: usize, size: u8, mut b: BlockInfo, decoded: bool) {
            b.size = size;
            for y in r..(r + NUM_4X4_H[size as usize] as usize).min(self.rows) {
                for x in c..(c + NUM_4X4_W[size as usize] as usize).min(self.cols) {
                    self.data[y * self.cols + x] = b;
                }
            }
            if decoded {
                self.placed.push((r, c, size));
            }
        }

        /// The grid, and `p` started on the tile with the placed blocks marked.
        fn finish(&mut self, p: &mut MvPred, tile: (usize, usize, usize, usize)) -> Grid {
            let g = Grid::new(&mut self.data, self.cols, self.rows);
            p.start_tile(&g, tile.0, tile.1, tile.2, tile.3);
            for &(r, c, s) in &self.placed {
                p.mark_decoded(r, c, s);
            }
            g
        }
    }

    fn inter(rf: [i8; 2], mv0: (i32, i32), mv1: (i32, i32), mode: u8) -> BlockInfo {
        BlockInfo {
            is_inter: true,
            ref_frame: rf,
            mv: [Mv::new(mv0.0, mv0.1), Mv::new(mv1.0, mv1.1)],
            y_mode: mode,
            ..Default::default()
        }
    }

    fn single(rf: i8, mv: (i32, i32), mode: u8) -> BlockInfo {
        inter([rf, NONE], mv, (0, 0), mode)
    }

    fn frame_params(hp: bool, integer: bool) -> MvFrame {
        MvFrame { allow_high_precision_mv: hp, force_integer_mv: integer, ..Default::default() }
    }

    fn blk(r: usize, c: usize, size: u8, rf: [i8; 2]) -> MvBlock {
        MvBlock { mi_row: r, mi_col: c, mi_size: size, ref_frame: rf }
    }

    const WHOLE: (usize, usize, usize, usize) = (0, 16, 0, 16);

    /// 8x8 blocks with the same motion above (all columns) and to the left of a
    /// 16x16 block at (4, 4).
    fn same_neighbours(top_right_decoded: bool) -> Frame {
        let mut f = Frame::new(16, 16);
        let n = single(LAST_FRAME, (8, -16), NEWMV);
        for r in [0, 2] {
            for c in (0..16).step_by(2) {
                f.put(r, c, BLOCK_8X8, n, c < 8 || top_right_decoded);
            }
        }
        for r in [4, 6] {
            for c in [0, 2] {
                f.put(r, c, BLOCK_8X8, n, true);
            }
        }
        f
    }

    #[test]
    fn same_neighbours_give_one_weighted_candidate() {
        let mut f = same_neighbours(true);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        p.find_mv_stack(&g, &frame_params(true, false), None, &blk(4, 4, BLOCK_16X16, [LAST_FRAME, NONE]));
        assert_eq!(p.num_mv_found, 1);
        assert_eq!(p.ref_stack_mv[0][0], [8, -16]);
        // Row -1: 2 x 4, col -1: 2 x 4, top right 4, all nearest (+640); then
        // top left 4, row -3: 2 x 4, col -3: 2 x 4; rows/cols -5 are outside.
        assert_eq!(p.weight_stack[0], 640 + 20 + 4 + 8 + 8);
        // The second entry is the global motion (zero).
        assert_eq!(p.ref_stack_mv[1][0], [0, 0]);
        assert_eq!((p.new_mv_context, p.ref_mv_context, p.zero_mv_context), (4, 5, 0));
        assert_eq!(p.drl_ctx_stack[0], 0);
    }

    #[test]
    fn undecoded_top_right_is_not_read() {
        let mut f = same_neighbours(false);
        // A different block at the top right, in the grid but not decoded yet.
        f.put(2, 8, BLOCK_8X8, single(LAST_FRAME, (10, 10), NEARMV), false);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        let b = blk(4, 4, BLOCK_16X16, [LAST_FRAME, NONE]);
        p.find_mv_stack(&g, &frame_params(true, false), None, &b);
        assert_eq!(p.num_mv_found, 1);
        assert_eq!(p.weight_stack[0], 640 + 16 + 4 + 8 + 8);
        p.mark_decoded(2, 8, BLOCK_8X8);
        p.find_mv_stack(&g, &frame_params(true, false), None, &b);
        assert_eq!(p.num_mv_found, 2);
        assert_eq!(p.ref_stack_mv[1][0], [10, 10]);
        assert_eq!(p.weight_stack[1], 640 + 4);
        assert_eq!(p.drl_ctx_stack[..2], [0, 0]);
    }

    #[test]
    fn stable_sort_by_weight() {
        let mut f = Frame::new(16, 16);
        f.put(3, 0, BLOCK_4X4, single(LAST_FRAME, (2, 2), NEARESTMV), true);
        f.put(3, 1, BLOCK_4X4, single(LAST_FRAME, (4, 4), NEARESTMV), true);
        f.put(2, 2, BLOCK_8X8, single(LAST_FRAME, (4, 4), NEARESTMV), true);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        p.find_mv_stack(&g, &frame_params(true, false), None, &blk(4, 0, BLOCK_16X16, [LAST_FRAME, NONE]));
        assert_eq!(p.num_mv_found, 2);
        assert_eq!(p.ref_stack_mv[0][0], [4, 4]);
        assert_eq!(p.ref_stack_mv[1][0], [2, 2]);
        assert_eq!(p.weight_stack[..2], [646, 642]);
        assert_eq!((p.new_mv_context, p.ref_mv_context), (3, 3));
    }

    #[test]
    fn other_reference_and_intra_are_not_candidates() {
        let mut f = Frame::new(16, 16);
        f.put(0, 0, BLOCK_8X8, single(GOLDEN_FRAME, (2, 2), NEARESTMV), true);
        f.put(0, 2, BLOCK_8X8, BlockInfo::default(), true);
        f.put(2, 0, BLOCK_8X8, single(GOLDEN_FRAME, (-6, 4), NEWMV), true);
        let mut fr = frame_params(true, false);
        fr.ref_frame_sign_bias[ALTREF_FRAME as usize] = true;
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        p.find_mv_stack(&g, &fr, None, &blk(2, 2, BLOCK_8X8, [ALTREF_FRAME, NONE]));
        // Found only by the extra search (above: intra; left: GOLDEN), with the
        // sign flipped.
        assert_eq!(p.num_mv_found, 1);
        assert_eq!(p.ref_stack_mv[0][0], [6, -4]);
        assert_eq!(p.weight_stack[0], 2);
        assert_eq!(p.ref_stack_mv[1][0], [0, 0]);
        assert_eq!((p.new_mv_context, p.ref_mv_context), (0, 0));
    }

    #[test]
    fn global_translation_without_neighbours() {
        let mut f = Frame::new(16, 16);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        let mut expect = [([true, false], [5, -3]), ([false, false], [4, -2]), ([false, true], [8, 0])];
        expect.sort_by_key(|e| e.0);
        for ([hp, int], mv) in expect {
            let mut fr = frame_params(hp, int);
            fr.gm_type[LAST_FRAME as usize] = TRANSLATION;
            fr.gm_params[LAST_FRAME as usize] = [5 << 13, -3 << 13, 1 << 16, 0, 0, 1 << 16];
            p.find_mv_stack(&g, &fr, None, &blk(0, 0, BLOCK_8X8, [LAST_FRAME, NONE]));
            assert_eq!(p.num_mv_found, 0);
            assert_eq!(p.global_mvs[0], mv);
            assert_eq!(p.ref_stack_mv[0][0], mv);
            assert_eq!(p.ref_stack_mv[1][0], mv);
            assert_eq!((p.new_mv_context, p.ref_mv_context, p.zero_mv_context), (0, 0, 0));
        }
    }

    fn rotzoom() -> MvFrame {
        let mut fr = frame_params(true, false);
        fr.gm_type[LAST_FRAME as usize] = ROTZOOM;
        fr.gm_params[LAST_FRAME as usize] = [0, 0, (1 << 16) + 4096, 0, 0, (1 << 16) + 4096];
        fr
    }

    #[test]
    fn global_rotzoom_and_global_candidates() {
        let mut f = Frame::new(16, 16);
        // Its stored mv is not used: a GLOBALMV neighbour of at least 8x8 gives
        // the current block's global motion.
        f.put(0, 8, BLOCK_8X8, single(LAST_FRAME, (100, 100), GLOBALMV), true);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        let mut fr = rotzoom();
        // Centre (35, 3): xc = 4096 * 35, yc = 4096 * 3, in 1/65536.
        p.find_mv_stack(&g, &fr, None, &blk(0, 8, BLOCK_8X8, [LAST_FRAME, NONE]));
        assert_eq!(p.global_mvs[0], [2, 18]);
        fr.allow_high_precision_mv = false;
        p.find_mv_stack(&g, &fr, None, &blk(0, 8, BLOCK_8X8, [LAST_FRAME, NONE]));
        assert_eq!(p.global_mvs[0], [2, 18]);
        // Centre (35, 11).
        p.find_mv_stack(&g, &rotzoom(), None, &blk(2, 8, BLOCK_8X8, [LAST_FRAME, NONE]));
        assert_eq!(p.global_mvs[0], [6, 18]);
        assert_eq!(p.ref_stack_mv[0][0], [6, 18]);
        // The extra search takes the stored mv as it is.
        assert_eq!(p.num_mv_found, 2);
        assert_eq!(p.ref_stack_mv[1][0], [100, 100]);
        assert_eq!(p.weight_stack[..2], [644, 2]);
        // A translation-only global motion keeps the stored mv.
        let mut fr = rotzoom();
        fr.gm_type[LAST_FRAME as usize] = TRANSLATION;
        p.find_mv_stack(&g, &fr, None, &blk(2, 8, BLOCK_8X8, [LAST_FRAME, NONE]));
        assert_eq!(p.ref_stack_mv[0][0], [100, 100]);
    }

    #[test]
    fn lower_precision_of_candidates() {
        let mut f = Frame::new(16, 16);
        f.put(0, 0, BLOCK_8X8, single(LAST_FRAME, (3, -5), NEARESTMV), true);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        let b = blk(2, 0, BLOCK_8X8, [LAST_FRAME, NONE]);
        for (hp, int, mv) in [(true, false, [3, -5]), (false, false, [2, -4]), (false, true, [0, -8])] {
            p.find_mv_stack(&g, &frame_params(hp, int), None, &b);
            assert_eq!(p.ref_stack_mv[0][0], mv);
        }
        let mut v = [-9, 13];
        lower_mv_precision(&mut v, false, true);
        assert_eq!(v, [-8, 16]);
        let mut v = [-1, 1];
        lower_mv_precision(&mut v, false, false);
        assert_eq!(v, [0, 0]);
    }

    #[test]
    fn clamping_at_frame_edges() {
        let mut f = Frame::new(16, 16);
        f.put(0, 0, BLOCK_8X8, single(LAST_FRAME, (-2000, 3000), NEARESTMV), true);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        p.find_mv_stack(&g, &frame_params(true, false), None, &blk(2, 0, BLOCK_8X8, [LAST_FRAME, NONE]));
        // Top: -(2 * 32) - (128 + 64); right: (16 - 2) * 32 + 128 + 64.
        assert_eq!(p.ref_stack_mv[0][0], [-256, 640]);
        assert_eq!(clamp_mv_row(-5000, 128 + 32, 15, 1, 16), -15 * 32 - 160);
        assert_eq!(clamp_mv_row(5000, 128 + 32, 15, 1, 16), 160);
        assert_eq!(clamp_mv_col(5000, 128 + 256, 12, 8, 16), -4 * 32 + 384);
    }

    #[test]
    fn compound_same_pair() {
        let mut f = Frame::new(16, 16);
        let rf = [LAST_FRAME, ALTREF_FRAME];
        f.put(0, 0, BLOCK_8X8, inter(rf, (4, 4), (-4, -4), NEW_NEWMV), true);
        f.put(0, 2, BLOCK_8X8, inter(rf, (4, 4), (-4, -4), NEAREST_NEARESTMV), true);
        f.put(2, 0, BLOCK_8X8, inter(rf, (6, 6), (-6, -6), NEAR_NEARMV), true);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        p.find_mv_stack(&g, &frame_params(true, false), None, &blk(2, 2, BLOCK_8X8, rf));
        assert_eq!(p.num_mv_found, 2);
        assert_eq!(p.ref_stack_mv[0], [[4, 4], [-4, -4]]);
        assert_eq!(p.ref_stack_mv[1], [[6, 6], [-6, -6]]);
        // Above: 4 (row -1) + 4 (top right); left: 4; top left 4 is in the far group.
        assert_eq!(p.weight_stack[..2], [648, 644]);
        // The NEW_NEWMV block is only the top left: not counted as near.
        assert_eq!((p.new_mv_context, p.ref_mv_context), (5, 5));
        // A single reference block with one of the two is not a compound candidate.
        p.find_mv_stack(&g, &frame_params(true, false), None, &blk(2, 2, BLOCK_8X8, [LAST_FRAME, BWDREF_FRAME]));
        assert_eq!(p.num_mv_found, 2);
        assert_eq!(p.weight_stack[..2], [2, 2]);
    }

    #[test]
    fn compound_without_neighbours_uses_global() {
        let mut f = Frame::new(16, 16);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        let mut fr = frame_params(true, false);
        fr.gm_type[ALTREF_FRAME as usize] = TRANSLATION;
        fr.gm_params[ALTREF_FRAME as usize] = [2 << 13, 7 << 13, 1 << 16, 0, 0, 1 << 16];
        p.find_mv_stack(&g, &fr, None, &blk(0, 0, BLOCK_16X16, [LAST_FRAME, ALTREF_FRAME]));
        assert_eq!(p.num_mv_found, 2);
        assert_eq!(p.global_mvs, [[0, 0], [2, 7]]);
        assert_eq!(p.ref_stack_mv[0], [[0, 0], [2, 7]]);
        assert_eq!(p.ref_stack_mv[1], [[0, 0], [2, 7]]);
        assert_eq!(p.drl_ctx_stack[..2], [2, 0]);
    }

    #[test]
    fn compound_extra_search_mixes_references() {
        let mut f = Frame::new(16, 16);
        f.put(0, 0, BLOCK_8X8, single(LAST_FRAME, (6, 2), NEARESTMV), true);
        let mut fr = frame_params(true, false);
        fr.ref_frame_sign_bias[BWDREF_FRAME as usize] = true;
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        p.find_mv_stack(&g, &fr, None, &blk(2, 0, BLOCK_8X8, [LAST_FRAME, BWDREF_FRAME]));
        assert_eq!(p.num_mv_found, 2);
        assert_eq!(p.ref_stack_mv[0], [[6, 2], [-6, -2]]);
        assert_eq!(p.ref_stack_mv[1], [[0, 0], [0, 0]]);
        assert_eq!(p.weight_stack[..2], [2, 2]);
        assert_eq!((p.new_mv_context, p.ref_mv_context, p.zero_mv_context), (0, 0, 0));
    }

    #[test]
    fn tile_bounds_hide_neighbours() {
        let mut f = same_neighbours(true);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, (4, 16, 4, 16));
        p.find_mv_stack(&g, &frame_params(true, false), None, &blk(4, 4, BLOCK_16X16, [LAST_FRAME, NONE]));
        assert_eq!(p.num_mv_found, 0);
        assert_eq!((p.new_mv_context, p.ref_mv_context), (0, 0));
        assert!(!p.has_overlappable_candidates(&g, &blk(4, 4, BLOCK_16X16, [LAST_FRAME, NONE])));
    }

    #[test]
    fn intrabc() {
        let mut f = Frame::new(16, 16);
        let bc = BlockInfo { is_inter: true, mv: [Mv::new(-512, 0), Mv::ZERO], ..Default::default() };
        f.put(10, 2, BLOCK_8X8, bc, true);
        f.put(12, 0, BLOCK_8X8, BlockInfo::default(), true);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        let fr = frame_params(false, true);
        p.find_mv_stack(&g, &fr, None, &blk(12, 2, BLOCK_8X8, [INTRA_FRAME, NONE]));
        assert_eq!(p.num_mv_found, 1);
        assert_eq!(p.ref_stack_mv[0][0], [-512, 0]);
        // The same block as the left neighbour; -(10 * 32) - (128 + 64) is the clamp.
        p.find_mv_stack(&g, &fr, None, &blk(10, 4, BLOCK_8X8, [INTRA_FRAME, NONE]));
        assert_eq!(p.ref_stack_mv[0][0], [-512, 0]);
        assert_eq!(p.ref_stack_mv[1][0], [0, 0]);
        assert_eq!(p.global_mvs[0], [0, 0]);
    }

    #[test]
    fn temporal_candidates() {
        let (rows, cols) = (16, 32);
        let mut data = vec![single(LAST_FRAME, (0, -128), NEWMV); rows * cols];
        let prev = Grid::new(&mut data, cols, rows);
        let hints = [0, 8, 7, 6, 5, 4, 3, 2];
        let o9 = OrderInfo { enable_order_hint: true, order_hint_bits: 7, order_hint: 9, order_hints: hints };
        let saved: SavedMotion = save_motion(&prev, &o9, false);
        let o10 = OrderInfo { order_hint: 10, order_hints: [0, 9, 8, 9, 9, 9, 9, 9], ..o9 };
        let mut refs = [None; 7];
        refs[0] = Some(&saved);
        let mf = motion_field(rows, cols, &o10, &refs);

        let mut f = Frame::new(cols, rows);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, (0, 16, 8, 32));
        let mut fr = frame_params(true, false);
        fr.use_ref_frame_mvs = true;
        let b = blk(0, 8, BLOCK_8X8, [LAST_FRAME, NONE]);
        p.find_mv_stack(&g, &fr, Some(&mf), &b);
        // Samples at (1, 9), (3, 11) and (1, 11); (3, 7) is outside the tile.
        assert_eq!(p.num_mv_found, 1);
        assert_eq!(p.ref_stack_mv[0][0], [0, -128]);
        assert_eq!(p.weight_stack[0], 6);
        assert_eq!(p.zero_mv_context, 1);
        // LAST2 is two frames back: twice the motion.
        p.find_mv_stack(&g, &fr, Some(&mf), &blk(0, 8, BLOCK_8X8, [LAST2_FRAME, NONE]));
        assert_eq!(p.ref_stack_mv[0][0], [0, -256]);
        // Compound.
        p.find_mv_stack(&g, &fr, Some(&mf), &blk(0, 8, BLOCK_8X8, [LAST_FRAME, LAST2_FRAME]));
        assert_eq!(p.ref_stack_mv[0], [[0, -128], [0, -256]]);
        assert_eq!(p.weight_stack[0], 6);
        // Close to the global motion: zero context 0.
        fr.gm_type[LAST_FRAME as usize] = TRANSLATION;
        fr.gm_params[LAST_FRAME as usize][1] = -120 << 13;
        p.find_mv_stack(&g, &fr, Some(&mf), &b);
        assert_eq!(p.zero_mv_context, 0);
        // No motion where nothing was projected (columns 0..3 of the field).
        let g = f.finish(&mut p, (0, 16, 0, 32));
        p.find_mv_stack(&g, &fr, Some(&mf), &blk(0, 0, BLOCK_4X4, [LAST_FRAME, NONE]));
        assert_eq!((p.num_mv_found, p.zero_mv_context), (0, 1));
        p.find_mv_stack(&g, &fr, None, &b);
        assert_eq!((p.num_mv_found, p.zero_mv_context), (0, 1));
    }

    #[test]
    fn warp_samples() {
        let mut f = Frame::new(16, 16);
        f.put(0, 0, BLOCK_16X16, single(LAST_FRAME, (8, 8), NEARESTMV), true);
        f.put(0, 4, BLOCK_16X16, single(LAST_FRAME, (10, 6), NEARESTMV), true);
        f.put(0, 8, BLOCK_16X16, single(LAST_FRAME, (9, 9), NEARESTMV), true);
        f.put(4, 0, BLOCK_16X16, single(LAST_FRAME, (100, 100), NEARESTMV), true);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        let b = blk(4, 4, BLOCK_16X16, [LAST_FRAME, NONE]);
        p.find_warp_samples(&g, &b, [8, 8]);
        assert_eq!((p.num_samples, p.num_samples_scanned), (3, 4));
        assert_eq!(p.cand_list[0], [56, 184, 66, 190]);
        assert_eq!(p.cand_list[1], [56, 56, 64, 64]);
        assert_eq!(p.cand_list[2], [56, 312, 65, 321]);
        assert!(p.has_overlappable_candidates(&g, &b));

        // Only a far motion: it is kept as the one sample.
        let mut f = Frame::new(16, 16);
        f.put(0, 0, BLOCK_16X16, single(LAST_FRAME, (100, 100), NEARESTMV), true);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        p.find_warp_samples(&g, &blk(0, 4, BLOCK_16X16, [LAST_FRAME, NONE]), [0, 0]);
        assert_eq!((p.num_samples, p.num_samples_scanned), (1, 1));
        assert_eq!(p.cand_list[0], [56, 56, 156, 156]);
        // Another reference: nothing.
        p.find_warp_samples(&g, &blk(0, 4, BLOCK_16X16, [GOLDEN_FRAME, NONE]), [0, 0]);
        assert_eq!((p.num_samples, p.num_samples_scanned), (0, 0));
    }

    #[test]
    fn overlappable() {
        let mut f = Frame::new(16, 16);
        f.put(0, 0, BLOCK_16X16, BlockInfo::default(), true);
        f.put(0, 4, BLOCK_16X16, BlockInfo::default(), true);
        f.put(4, 0, BLOCK_8X8, BlockInfo::default(), true);
        f.put(6, 0, BLOCK_8X8, BlockInfo::default(), true);
        let mut p = MvPred::new();
        let g = f.finish(&mut p, WHOLE);
        let b = blk(4, 4, BLOCK_16X16, [LAST_FRAME, NONE]);
        assert!(!p.has_overlappable_candidates(&g, &b));
        f.put(6, 2, BLOCK_8X8, single(GOLDEN_FRAME, (0, 0), NEWMV), true);
        let g = f.finish(&mut p, WHOLE);
        assert!(p.has_overlappable_candidates(&g, &b));
    }

    /// A small deterministic generator.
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
    fn random_grids_do_not_panic() {
        let mut rng = Rng(7);
        for _ in 0..300 {
            let cols = rng.range(1, 40) as usize;
            let rows = rng.range(1, 40) as usize;
            let mut data: Vec<BlockInfo> = (0..rows * cols)
                .map(|_| {
                    let r0 = rng.range(-1, 7) as i8;
                    let r1 = rng.range(-1, 7) as i8;
                    BlockInfo {
                        size: rng.range(0, 21) as u8,
                        is_inter: rng.next() & 1 != 0,
                        y_mode: rng.range(0, 24) as u8,
                        ref_frame: [r0, r1],
                        mv: std::array::from_fn(|_| Mv::new(rng.range(-16383, 16383), rng.range(-16383, 16383))),
                        ..Default::default()
                    }
                })
                .collect();
            let prev_o = OrderInfo {
                enable_order_hint: rng.next() & 1 != 0,
                order_hint_bits: rng.range(1, 8) as u32,
                order_hint: rng.next() & 255,
                order_hints: std::array::from_fn(|_| rng.next() & 255),
            };
            let g = Grid::new(&mut data, cols, rows);
            let saved = save_motion(&g, &prev_o, false);
            let cur_o = OrderInfo {
                order_hint: rng.next() & 255,
                order_hints: std::array::from_fn(|_| rng.next() & 255),
                ..prev_o
            };
            let mf = motion_field(rows, cols, &cur_o, &[Some(&saved); 7]);
            let mut fr = MvFrame {
                use_ref_frame_mvs: rng.next() & 1 != 0,
                allow_high_precision_mv: rng.next() & 1 != 0,
                force_integer_mv: rng.next() & 1 != 0,
                ..Default::default()
            };
            for r in 1..8 {
                fr.gm_type[r] = rng.range(0, 3) as u8;
                fr.gm_params[r] = std::array::from_fn(|j| {
                    if j == 2 || j == 5 { (1 << 16) + rng.range(-8192, 8192) } else { rng.range(-(1 << 22), 1 << 22) }
                });
                fr.ref_frame_sign_bias[r] = rng.next() & 1 != 0;
            }
            let mut p = MvPred::new();
            let rs = rng.range(0, rows as i32 - 1) as usize;
            let re = rng.range(rs as i32 + 1, rows as i32) as usize;
            let cs = rng.range(0, cols as i32 - 1) as usize;
            let ce = rng.range(cs as i32 + 1, cols as i32) as usize;
            p.start_tile(&g, rs, re, cs, ce);
            for _ in 0..40 {
                let r = rng.range(rs as i32, re as i32 - 1) as usize;
                let c = rng.range(cs as i32, ce as i32 - 1) as usize;
                let size = rng.range(0, 21) as u8;
                if rng.next() & 3 == 0 {
                    p.mark_decoded(r, c, size);
                }
                let rf = [rng.range(0, 7) as i8, rng.range(-1, 7) as i8];
                let b = blk(r, c, size, rf);
                p.find_mv_stack(&g, &fr, if rng.next() & 1 != 0 { Some(&mf) } else { None }, &b);
                assert!(p.num_mv_found <= MAX_REF_MV_STACK_SIZE);
                assert!(p.new_mv_context <= 5 && p.ref_mv_context <= 5 && p.zero_mv_context <= 1);
                assert!(p.drl_ctx_stack[..p.num_mv_found].iter().all(|&z| z <= 2));
                let _ = p.has_overlappable_candidates(&g, &b);
                p.find_warp_samples(&g, &b, [rng.range(-16383, 16383), rng.range(-16383, 16383)]);
                assert!(p.num_samples <= p.num_samples_scanned.max(1) && p.num_samples_scanned <= 8);
            }
        }
    }
}
