//! Motion vector prediction: the candidate list both sides build from the
//! neighbours, and the mode context it yields.

use super::frame::{Grid, Mi, Mv, INTRA_FRAME};
use super::tables::MV_REF_BLOCKS;

const MV_BORDER: i32 = 128;
const REF_BORDER: i32 = (160 - 4) << 3;
const MODE_2_COUNTER: [u8; 14] = [9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 3, 1];
const COUNTER_TO_CONTEXT: [u8; 19] = [2, 3, 4, 1, 3, 9, 0, 9, 9, 5, 5, 9, 5, 9, 9, 9, 9, 9, 6];

/// What the search can see: this frame's mode info so far, the previous
/// frame's when its vectors may be used, and the tile's columns.
pub(super) struct Neighbours<'a, G: Grid + ?Sized> {
    pub grid: &'a G,
    pub prev: Option<&'a [Mi]>,
    pub mi_cols: usize,
    pub mi_rows: usize,
    pub col_start: usize,
    pub col_end: usize,
}

/// The candidates for a block: NEARESTMV, NEARMV (also the base of NEWMV)
/// and the inter mode context.
#[derive(Clone, Copy, Debug)]
pub(super) struct Candidates {
    pub nearest: Mv,
    pub near: Mv,
    pub mode_ctx: u8,
}

struct List {
    mvs: [Mv; 2],
    count: usize,
}

impl List {
    fn add(&mut self, mv: Mv) {
        if self.count >= 2 || (self.count > 0 && mv == self.mvs[0]) {
            return;
        }
        self.mvs[self.count] = mv;
        self.count += 1;
    }
}

fn clamp(v: i32, lo: i32, hi: i32) -> i32 {
    v.max(lo).min(hi)
}

impl<G: Grid + ?Sized> Neighbours<'_, G> {
    /// `find_mv_refs` then `find_best_ref_mvs` for a block of `bw8` x `bh8`
    /// 8x8 units without high precision vectors.
    pub fn candidates(&self, mi_row: usize, mi_col: usize, bsize: u8, bw8: usize, ref_frame: i8) -> Candidates {
        let mut list = List { mvs: [Mv::ZERO; 2], count: 0 };
        let mut different_ref_found = false;
        let mut counter = 0usize;
        let search = &MV_REF_BLOCKS[bsize as usize];
        let at = |i: usize| -> Option<Mi> {
            let r = mi_row as isize + search[i][0] as isize;
            let c = mi_col as isize + search[i][1] as isize;
            let inside = r >= 0
                && (r as usize) < self.mi_rows
                && c >= self.col_start as isize
                && (c as usize) < self.col_end;
            inside.then(|| self.grid.mi(r as usize * self.mi_cols + c as usize))
        };
        for i in 0..2 {
            if let Some(mi) = at(i) {
                different_ref_found = true;
                counter += MODE_2_COUNTER[mi.y_mode as usize] as usize;
                if mi.ref_frame == ref_frame {
                    list.add(mi.mv);
                }
            }
        }
        for i in 2..8 {
            if let Some(mi) = at(i) {
                different_ref_found = true;
                if mi.ref_frame == ref_frame {
                    list.add(mi.mv);
                }
            }
        }
        let prev = self.prev.map(|p| p[mi_row * self.mi_cols + mi_col]);
        if let Some(mi) = prev.filter(|mi| mi.ref_frame == ref_frame) {
            list.add(mi.mv);
        }
        if different_ref_found {
            for i in 0..8 {
                if let Some(mi) = at(i).filter(|mi| mi.ref_frame > INTRA_FRAME && mi.ref_frame != ref_frame) {
                    list.add(mi.mv);
                }
            }
        }
        if let Some(mi) = prev.filter(|mi| mi.ref_frame > INTRA_FRAME && mi.ref_frame != ref_frame) {
            list.add(mi.mv);
        }
        let bh8 = bw8;
        let top = -((mi_row as i32 * 8) * 8);
        let bottom = ((self.mi_rows as i32 - bh8 as i32 - mi_row as i32) * 8) * 8;
        let left = -((mi_col as i32 * 8) * 8);
        let right = ((self.mi_cols as i32 - bw8 as i32 - mi_col as i32) * 8) * 8;
        let best = |mv: Mv| {
            // clamp_mv_ref, then find_best_ref_mvs at quarter precision.
            let mut row = clamp(mv.row as i32, top - MV_BORDER, bottom + MV_BORDER);
            let mut col = clamp(mv.col as i32, left - MV_BORDER, right + MV_BORDER);
            if row & 1 != 0 {
                row += if row > 0 { -1 } else { 1 };
            }
            if col & 1 != 0 {
                col += if col > 0 { -1 } else { 1 };
            }
            Mv::new(clamp(row, top - REF_BORDER, bottom + REF_BORDER), clamp(col, left - REF_BORDER, right + REF_BORDER))
        };
        Candidates { nearest: best(list.mvs[0]), near: best(list.mvs[1]), mode_ctx: COUNTER_TO_CONTEXT[counter] }
    }
}
