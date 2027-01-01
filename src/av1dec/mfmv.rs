//! The motion field: what a decoded frame keeps of its motion vectors for
//! the frames after it (the motion field motion vector storage process),
//! and their projection onto the frame being decoded (the motion field
//! estimation process).

#![allow(dead_code)]

use super::common::*;

pub(crate) const MFMV_STACK_SIZE: i32 = 3;
pub(crate) const MAX_FRAME_DISTANCE: i32 = 31;
pub(crate) const MAX_OFFSET_WIDTH: i32 = 8;
pub(crate) const MAX_OFFSET_HEIGHT: i32 = 0;
/// Largest motion vector component that is saved.
pub(crate) const REFMVS_LIMIT: i32 = (1 << 12) - 1;

/// `Div_Mult`.
const DIV_MULT: [i32; 32] = [
    0, 16384, 8192, 5461, 4096, 3276, 2730, 2340, 2048, 1820, 1638, 1489, 1365, 1260, 1170, 1092, 1024, 963, 910, 862,
    819, 780, 744, 712, 682, 655, 630, 606, 585, 564, 546, 528,
];

/// The order hints of the frame being decoded and of its references.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OrderInfo {
    pub enable_order_hint: bool,
    /// `OrderHintBits`: 1 to 8 when order hints are enabled.
    pub order_hint_bits: u32,
    /// `OrderHint`.
    pub order_hint: u32,
    /// `OrderHints[ref]` for `ref` = [`LAST_FRAME`]..=[`ALTREF_FRAME`]; entry 0 is unused.
    pub order_hints: [u32; 8],
}

impl OrderInfo {
    /// `get_relative_dist(a, b)`.
    #[inline]
    pub fn relative_dist(&self, a: u32, b: u32) -> i32 {
        get_relative_dist(self.enable_order_hint, self.order_hint_bits, a, b)
    }
}

/// `get_relative_dist(a, b)`: the signed distance from b to a, modulo the order hint range.
#[inline]
pub(crate) fn get_relative_dist(enable_order_hint: bool, order_hint_bits: u32, a: u32, b: u32) -> i32 {
    if !enable_order_hint {
        return 0;
    }
    let bits = order_hint_bits.clamp(1, 31);
    let diff = a.wrapping_sub(b) as i32;
    let m = 1i32 << (bits - 1);
    (diff & (m - 1)) - (diff & m)
}

/// The get MV projection process: `mv` scaled by `numerator / denominator`.
/// The spec only passes a positive `denominator`; one below 1 gives zero.
#[inline]
pub(crate) fn get_mv_projection(mv: [i32; 2], numerator: i32, denominator: i32) -> [i32; 2] {
    let den = denominator.clamp(0, MAX_FRAME_DISTANCE) as usize;
    let num = numerator.clamp(-MAX_FRAME_DISTANCE, MAX_FRAME_DISTANCE) as i64;
    let mul = DIV_MULT[den] as i64;
    let lim = (1 << 14) - 1;
    let p = |v: i32| round2_signed_64(v as i64 * num * mul, 14).clamp(-lim, lim) as i32;
    [p(mv[0]), p(mv[1])]
}

/// What a decoded frame keeps of its motion for later frames: `SavedRefFrames`,
/// `SavedMvs` (only at odd rows and columns, the ones that are read, so one per
/// 8x8), `SavedOrderHints`, `RefMiRows`, `RefMiCols` and whether `RefFrameType`
/// is an intra frame. A reference slot keeps one (share it when several slots
/// are refreshed with the same frame, or a shown existing key frame is saved
/// again: it does not change).
#[derive(Clone, Debug, Default)]
pub(crate) struct SavedMotion {
    pub mi_rows: usize,
    pub mi_cols: usize,
    /// The frame is a key frame or an intra-only frame.
    pub frame_is_intra: bool,
    /// `SavedOrderHints[i][ref]`: the frame's `OrderHints[ref]`.
    pub saved_order_hints: [u32; 8],
    /// `MfRefFrames[2 * y8 + 1][2 * x8 + 1]`, (mi_rows / 2) rows of (mi_cols / 2).
    /// Empty for intra frames.
    ref_frames: Vec<i8>,
    /// `MfMvs` at the same units.
    mvs: Vec<Mv>,
}

impl SavedMotion {
    /// `MfRefFrames` and `MfMvs` of the 8x8 unit (x8, y8): [`NONE`] if none was kept.
    #[inline]
    pub fn at(&self, y8: usize, x8: usize) -> (i8, Mv) {
        let w8 = self.mi_cols >> 1;
        if x8 >= w8 || y8 >= self.mi_rows >> 1 {
            return (NONE, Mv::ZERO);
        }
        let i = y8 * w8 + x8;
        match (self.ref_frames.get(i), self.mvs.get(i)) {
            (Some(&r), Some(&mv)) => (r, mv),
            _ => (NONE, Mv::ZERO),
        }
    }
}

/// The motion field motion vector storage process: what the frame just decoded
/// (all of `grid`, `MiRows` by `MiCols`) keeps for later frames. `order` is the
/// frame's order info (`OrderHints[r]` equals `RefOrderHint[ref_frame_idx[r - 1]]`).
/// `frame_is_intra` is `FrameIsIntra` (key or intra-only frame).
pub(crate) fn save_motion(grid: &Grid, order: &OrderInfo, frame_is_intra: bool) -> SavedMotion {
    let (mi_rows, mi_cols) = (grid.rows, grid.cols);
    let mut s = SavedMotion {
        mi_rows,
        mi_cols,
        frame_is_intra,
        saved_order_hints: order.order_hints,
        ref_frames: Vec::new(),
        mvs: Vec::new(),
    };
    if frame_is_intra {
        // No unit refers to another frame: MfRefFrames is NONE everywhere.
        return s;
    }
    let (w8, h8) = (mi_cols >> 1, mi_rows >> 1);
    // Whether a reference frame lies before the current one.
    let mut backward = [false; 8];
    for r in LAST_FRAME..=ALTREF_FRAME {
        backward[r as usize] = order.relative_dist(order.order_hints[r as usize], order.order_hint) < 0;
    }
    s.ref_frames.reserve_exact(w8 * h8);
    s.mvs.reserve_exact(w8 * h8);
    for y8 in 0..h8 {
        for x8 in 0..w8 {
            // SAFETY: In bounds (checked by `at`); the frame is decoded and
            // nothing writes the grid meanwhile.
            let b = unsafe { grid.at(2 * y8 + 1, 2 * x8 + 1) };
            let mut mf_ref = NONE;
            let mut mf_mv = Mv::ZERO;
            for list in 0..2 {
                let r = b.ref_frame[list];
                if r > INTRA_FRAME && r <= ALTREF_FRAME && backward[r as usize] {
                    let mv = b.mv[list];
                    if (mv.row as i32).abs() <= REFMVS_LIMIT && (mv.col as i32).abs() <= REFMVS_LIMIT {
                        mf_ref = r;
                        mf_mv = mv;
                    }
                }
            }
            s.ref_frames.push(mf_ref);
            s.mvs.push(mf_mv);
        }
    }
    s
}

/// A projected motion vector kept for an 8x8 unit: `MotionFieldMvs[dst]` of the
/// unit is `get_mv_projection(mv, refToDst[dst], offset)` for every `dst`, as the
/// projection writes all of them at once. `offset` 0: none (-1 << 15).
#[derive(Clone, Copy, Debug, Default)]
struct MfCell {
    mv: Mv,
    offset: u8,
}

/// `MotionFieldMvs` of the frame being decoded, for the temporal candidates
/// of the motion vector prediction.
#[derive(Clone, Debug, Default)]
pub(crate) struct MotionField {
    w8: usize,
    h8: usize,
    cells: Vec<MfCell>,
    /// `get_relative_dist(OrderHint, OrderHints[dst])`.
    ref_to_dst: [i32; 8],
}

impl MotionField {
    /// `MotionFieldMvs[rf][y8][x8]`: `None` where the spec has -1 << 15 (or out of range).
    #[inline]
    pub fn get(&self, rf: i8, y8: usize, x8: usize) -> Option<[i32; 2]> {
        if !(LAST_FRAME..=ALTREF_FRAME).contains(&rf) || x8 >= self.w8 || y8 >= self.h8 {
            return None;
        }
        let c = self.cells[y8 * self.w8 + x8];
        if c.offset == 0 {
            return None;
        }
        Some(get_mv_projection([c.mv.row as i32, c.mv.col as i32], self.ref_to_dst[rf as usize], c.offset as i32))
    }

    /// The motion field estimation process, reusing this field's memory.
    /// `refs[i]` is what was saved for the frame in slot `ref_frame_idx[i]` (the
    /// reference `LAST_FRAME + i`); `None` for an empty slot.
    pub fn estimate(&mut self, mi_rows: usize, mi_cols: usize, order: &OrderInfo, refs: &[Option<&SavedMotion>; 7]) {
        let (w8, h8) = (mi_cols >> 1, mi_rows >> 1);
        self.w8 = w8;
        self.h8 = h8;
        self.cells.clear();
        self.cells.resize(w8 * h8, MfCell::default());
        for dst in LAST_FRAME..=ALTREF_FRAME {
            self.ref_to_dst[dst as usize] = order.relative_dist(order.order_hint, order.order_hints[dst as usize]);
        }
        let hints = &order.order_hints;
        let cur_gold = hints[GOLDEN_FRAME as usize];
        if let Some(last) = refs[0]
            && last.saved_order_hints[ALTREF_FRAME as usize] != cur_gold
        {
            self.project(mi_rows, mi_cols, order, refs, LAST_FRAME, -1);
        }
        let mut ref_stamp = MFMV_STACK_SIZE - 2;
        if order.relative_dist(hints[BWDREF_FRAME as usize], order.order_hint) > 0
            && self.project(mi_rows, mi_cols, order, refs, BWDREF_FRAME, 1)
        {
            ref_stamp -= 1;
        }
        if order.relative_dist(hints[ALTREF2_FRAME as usize], order.order_hint) > 0
            && self.project(mi_rows, mi_cols, order, refs, ALTREF2_FRAME, 1)
        {
            ref_stamp -= 1;
        }
        if order.relative_dist(hints[ALTREF_FRAME as usize], order.order_hint) > 0
            && ref_stamp >= 0
            && self.project(mi_rows, mi_cols, order, refs, ALTREF_FRAME, 1)
        {
            ref_stamp -= 1;
        }
        if ref_stamp >= 0 {
            self.project(mi_rows, mi_cols, order, refs, LAST2_FRAME, -1);
        }
    }

    /// The projection process; false if `src` cannot be used.
    fn project(
        &mut self,
        mi_rows: usize,
        mi_cols: usize,
        order: &OrderInfo,
        refs: &[Option<&SavedMotion>; 7],
        src: i8,
        dst_sign: i32,
    ) -> bool {
        let Some(s) = refs[(src - LAST_FRAME) as usize] else { return false };
        if s.mi_rows != mi_rows || s.mi_cols != mi_cols || s.frame_is_intra {
            return false;
        }
        let (w8, h8) = (self.w8, self.h8);
        let src_hint = order.order_hints[src as usize];
        let ref_to_cur = order.relative_dist(src_hint, order.order_hint);
        if ref_to_cur.abs() > MAX_FRAME_DISTANCE {
            return true;
        }
        // refOffset per srcRef, 0 where the position is not valid.
        let mut ref_offset = [0i32; 8];
        for r in LAST_FRAME..=ALTREF_FRAME {
            let o = order.relative_dist(src_hint, s.saved_order_hints[r as usize]);
            if o > 0 && o <= MAX_FRAME_DISTANCE {
                ref_offset[r as usize] = o;
            }
        }
        let n = w8 * h8;
        if s.ref_frames.len() < n || s.mvs.len() < n {
            return true;
        }
        for y8 in 0..h8 {
            let refs_row = &s.ref_frames[y8 * w8..(y8 + 1) * w8];
            let mvs_row = &s.mvs[y8 * w8..(y8 + 1) * w8];
            for x8 in 0..w8 {
                let src_ref = refs_row[x8];
                if src_ref <= INTRA_FRAME || src_ref > ALTREF_FRAME {
                    continue;
                }
                let off = ref_offset[src_ref as usize];
                if off == 0 {
                    continue;
                }
                let mv = mvs_row[x8];
                let proj = get_mv_projection([mv.row as i32, mv.col as i32], ref_to_cur * dst_sign, off);
                if let Some((py, px)) = get_block_position(x8 as i32, y8 as i32, dst_sign, proj, w8 as i32, h8 as i32) {
                    self.cells[py * w8 + px] = MfCell { mv, offset: off as u8 };
                }
            }
        }
        true
    }
}

/// The motion field estimation process for a frame of `mi_rows` by `mi_cols`
/// (see [`MotionField::estimate`]).
pub(crate) fn motion_field(
    mi_rows: usize,
    mi_cols: usize,
    order: &OrderInfo,
    refs: &[Option<&SavedMotion>; 7],
) -> MotionField {
    let mut mf = MotionField::default();
    mf.estimate(mi_rows, mi_cols, order, refs);
    mf
}

/// The get block position process: (`PosY8`, `PosX8`) if `posValid`.
#[inline]
fn get_block_position(x8: i32, y8: i32, dst_sign: i32, proj: [i32; 2], w8: i32, h8: i32) -> Option<(usize, usize)> {
    let py = project(y8, proj[0], dst_sign, h8, MAX_OFFSET_HEIGHT)?;
    let px = project(x8, proj[1], dst_sign, w8, MAX_OFFSET_WIDTH)?;
    Some((py as usize, px as usize))
}

/// `project()` of the get block position process; `None` clears posValid.
#[inline]
fn project(v8: i32, delta: i32, dst_sign: i32, max8: i32, max_off8: i32) -> Option<i32> {
    let base8 = (v8 >> 3) << 3;
    let offset8 = if delta >= 0 { delta >> (3 + 1 + 2) } else { -((-delta) >> (3 + 1 + 2)) };
    let v8 = v8 + dst_sign * offset8;
    if v8 < 0 || v8 >= max8 || v8 < base8 - max_off8 || v8 >= base8 + 8 + max_off8 { None } else { Some(v8) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order(cur: u32, hints: [u32; 8]) -> OrderInfo {
        OrderInfo { enable_order_hint: true, order_hint_bits: 7, order_hint: cur, order_hints: hints }
    }

    #[test]
    fn relative_dist() {
        assert_eq!(get_relative_dist(true, 7, 1, 127), 2);
        assert_eq!(get_relative_dist(true, 7, 127, 1), -2);
        assert_eq!(get_relative_dist(true, 7, 10, 3), 7);
        assert_eq!(get_relative_dist(true, 7, 0, 64), -64);
        assert_eq!(get_relative_dist(true, 3, 0, 4), -4);
        assert_eq!(get_relative_dist(false, 7, 10, 3), 0);
    }

    #[test]
    fn mv_projection_spot_values() {
        // Round2Signed(mv * num * Div_Mult[den], 14), worked out by hand.
        assert_eq!(get_mv_projection([100, -100], 1, 3), [33, -33]);
        assert_eq!(get_mv_projection([3, 0], 2, 7), [1, 0]);
        assert_eq!(get_mv_projection([64, -64], 1, 1), [64, -64]);
        assert_eq!(get_mv_projection([64, -64], -2, 1), [-128, 128]);
        assert_eq!(get_mv_projection([40, 7], 3, 2), [60, 11]);
        // Numerator and denominator are clipped to 31.
        assert_eq!(get_mv_projection([10, 0], 100, 1), get_mv_projection([10, 0], 31, 1));
        assert_eq!(get_mv_projection([1000, 0], 1, 40), get_mv_projection([1000, 0], 1, 31));
        // The result is clipped to 14 bits.
        assert_eq!(get_mv_projection([4095, -4095], 31, 1), [16383, -16383]);
        assert_eq!(get_mv_projection([5, 5], 1, 0), [0, 0]);
        // Against the formula for a range of values.
        for mv in [-4095, -1000, -17, -1, 0, 1, 9, 333, 4095] {
            for num in -31..=31 {
                for den in 1..=31 {
                    let s = mv as i64 * num as i64 * DIV_MULT[den as usize] as i64;
                    let r = if s >= 0 { (s + 8192) >> 14 } else { -((-s + 8192) >> 14) };
                    let r = r.clamp(-16383, 16383) as i32;
                    assert_eq!(get_mv_projection([mv, -mv], num, den), [r, -r]);
                }
            }
        }
    }

    fn grid_of(data: &mut [BlockInfo], cols: usize, rows: usize) -> Grid {
        Grid::new(data, cols, rows)
    }

    #[test]
    fn save_keeps_backward_small_mvs() {
        let (cols, rows) = (8, 6);
        let mut data = vec![BlockInfo::default(); cols * rows];
        // LAST is before (hint 9 < 10), BWDREF after (12).
        let o = order(10, [0, 9, 8, 7, 6, 12, 13, 14]);
        for (i, b) in data.iter_mut().enumerate() {
            b.is_inter = true;
            b.ref_frame = [LAST_FRAME, NONE];
            b.mv = [Mv::new(i as i32, -(i as i32)), Mv::ZERO];
        }
        // A compound unit where both refs are backward: list 1 wins.
        data[cols + 3].ref_frame = [LAST_FRAME, LAST2_FRAME];
        data[cols + 3].mv = [Mv::new(1, 1), Mv::new(2, 2)];
        // Forward only: nothing kept.
        data[3 * cols + 1].ref_frame = [BWDREF_FRAME, NONE];
        // Too large.
        data[3 * cols + 3].mv = [Mv::new(4096, 0), Mv::ZERO];
        // Intra.
        data[5 * cols + 5] = BlockInfo::default();
        let g = grid_of(&mut data, cols, rows);
        let s = save_motion(&g, &o, false);
        assert_eq!(s.saved_order_hints, o.order_hints);
        assert_eq!(s.at(0, 0), (LAST_FRAME, Mv::new(9, -9)));
        assert_eq!(s.at(0, 1), (LAST2_FRAME, Mv::new(2, 2)));
        assert_eq!(s.at(1, 0).0, NONE);
        assert_eq!(s.at(1, 1).0, NONE);
        assert_eq!(s.at(2, 2).0, NONE);
        assert_eq!(s.at(2, 3), (LAST_FRAME, Mv::new(47, -47)));
        assert_eq!(s.at(3, 0).0, NONE);
        let si = save_motion(&g, &o, true);
        assert_eq!(si.at(0, 0).0, NONE);
    }

    /// A saved frame (LAST, hint 9, which referred to hint 8) where everything
    /// moves by `mv`.
    fn constant_saved(mi_rows: usize, mi_cols: usize, mv: Mv) -> SavedMotion {
        let mut data = vec![BlockInfo::default(); mi_rows * mi_cols];
        for b in data.iter_mut() {
            b.is_inter = true;
            b.ref_frame = [LAST_FRAME, NONE];
            b.mv = [mv, Mv::ZERO];
        }
        let g = grid_of(&mut data, mi_cols, mi_rows);
        save_motion(&g, &order(9, [0, 8, 7, 6, 5, 4, 3, 2]), false)
    }

    #[test]
    fn constant_motion_projects_consistently() {
        let (rows, cols) = (16, 32);
        let mv = Mv::new(0, -128);
        let saved = constant_saved(rows, cols, mv);
        // Current frame 10: LAST = 9, LAST2 = 8, the rest too far back to use
        // as backward references (hint 9 for all of them keeps the sketch simple).
        let o = order(10, [0, 9, 8, 9, 9, 9, 9, 9]);
        let mut refs: [Option<&SavedMotion>; 7] = [None; 7];
        refs[0] = Some(&saved);
        let mf = motion_field(rows, cols, &o, &refs);
        let (w8, h8) = (cols / 2, rows / 2);
        // refOffset 1, refToCur -1, dstSign -1: projMv = mv; offset8 = -2 so
        // each unit lands 2 to the right: (x8 + 2) within the 8-column window
        // plus MAX_OFFSET_WIDTH and the frame.
        for y8 in 0..h8 {
            for x8 in 0..w8 {
                let got = mf.get(LAST_FRAME, y8, x8);
                let src = x8 as i32 - 2;
                let expect = src >= 0;
                assert_eq!(got.is_some(), expect, "({y8}, {x8})");
                if expect {
                    // One frame to LAST: the motion itself; two frames to LAST2: twice it.
                    assert_eq!(got, Some([0, -128]));
                    assert_eq!(mf.get(LAST2_FRAME, y8, x8), Some([0, -256]));
                }
            }
        }
        assert_eq!(mf.get(INTRA_FRAME, 0, 4), None);
        assert_eq!(mf.get(LAST_FRAME, h8, 0), None);
        // A size mismatch or an intra source projects nothing.
        let small = constant_saved(rows - 2, cols, mv);
        refs[0] = Some(&small);
        let mf = motion_field(rows, cols, &o, &refs);
        assert!((0..w8).all(|x| mf.get(LAST_FRAME, 0, x).is_none()));
    }

    #[test]
    fn projection_window_limits() {
        // Vertical offsets never leave the 8-row band (MAX_OFFSET_HEIGHT 0).
        assert_eq!(project(3, 64 * 4, 1, 100, MAX_OFFSET_HEIGHT), Some(7));
        assert_eq!(project(3, 64 * 5, 1, 100, MAX_OFFSET_HEIGHT), None);
        assert_eq!(project(3, 64 * 5, 1, 100, MAX_OFFSET_WIDTH), Some(8));
        assert_eq!(project(3, 64 * 4, 1, 100, MAX_OFFSET_WIDTH), Some(7));
        assert_eq!(project(3, 64 * 13, 1, 100, MAX_OFFSET_WIDTH), None);
        assert_eq!(project(3, 64 * 12, 1, 100, MAX_OFFSET_WIDTH), Some(15));
        assert_eq!(project(3, -64 * 4, 1, 100, MAX_OFFSET_WIDTH), None);
        assert_eq!(project(9, -64 * 9, 1, 100, MAX_OFFSET_WIDTH), Some(0));
        assert_eq!(project(9, -63, 1, 100, MAX_OFFSET_WIDTH), Some(9));
        assert_eq!(project(9, -64, -1, 10, MAX_OFFSET_WIDTH), None);
    }

    #[test]
    fn odd_and_empty_sizes_do_not_panic() {
        for (rows, cols) in [(0, 0), (1, 1), (2, 2), (3, 5), (7, 9)] {
            let saved = constant_saved(rows, cols, Mv::new(300, -300));
            let refs = [Some(&saved); 7];
            for cur in [0, 5, 10, 127] {
                let o = order(cur, [0, 9, 8, 7, 11, 12, 20, 60]);
                let mf = motion_field(rows, cols, &o, &refs);
                for y in 0..rows / 2 + 1 {
                    for x in 0..cols / 2 + 1 {
                        for r in -1..9 {
                            let _ = mf.get(r, y, x);
                        }
                    }
                }
            }
        }
    }
}
