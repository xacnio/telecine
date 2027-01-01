//! What a block's decoding asks of motion vector prediction, inter
//! prediction and the coefficient reader.

use super::coef::{CoefBlock, CoefCtx, coeffs};
use super::common::*;
use super::inter::{InterBlock, InterCall, InterScratch, predict_inter};
use super::mvpred::{MvBlock, MvPred};
use super::tables::{ac_q, dc_q};
use super::tile::{Res, Tile};
use super::Fail;

/// The working state of a tile's thread.
pub(super) struct Scratch<P> {
    pub stack: MvPred,
    pub inter: InterScratch<P>,
}

impl<P: Pixel> Scratch<P> {
    pub fn new() -> Self {
        Self { stack: MvPred::new(), inter: InterScratch::new() }
    }
}

impl<P: Pixel> Tile<'_, '_, P> {
    fn mv_block(&self) -> MvBlock {
        MvBlock { mi_row: self.b.mi_row, mi_col: self.b.mi_col, mi_size: self.b.size, ref_frame: self.b.ref_frame }
    }

    /// The find MV stack process for the block's references.
    pub(super) fn find_mv_stack(&mut self) {
        let blk = self.mv_block();
        let f = self.f;
        self.rec.stack.find_mv_stack(&f.grid, &f.mv, f.motion_field, &blk);
    }

    pub(super) fn has_overlappable_candidates(&self) -> bool {
        self.rec.stack.has_overlappable_candidates(&self.f.grid, &self.mv_block())
    }

    pub(super) fn find_warp_samples(&mut self) {
        let blk = self.mv_block();
        let mv = self.b.mv[0];
        self.rec.stack.find_warp_samples(&self.f.grid, &blk, [mv.row as i32, mv.col as i32]);
    }

    /// `predict_inter` of one region, with the motion of the unit at
    /// (`cand_row`, `cand_col`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn predict_inter(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        cand_row: usize,
        cand_col: usize,
    ) -> Res {
        let f = self.f;
        let cand = f.grid.get(cand_row.min(f.mi_rows - 1), cand_col.min(f.mi_cols - 1));
        let b = &self.b;
        let Scratch { stack, inter } = &mut self.rec;
        let blk = InterBlock {
            mi_row: b.mi_row as u32,
            mi_col: b.mi_col as u32,
            mi_size: b.size,
            avail_u: b.avail_u,
            avail_l: b.avail_l,
            y_mode: b.y_mode,
            motion_mode: b.motion_mode,
            use_intrabc: b.use_intrabc,
            compound_type: b.compound_type,
            wedge_index: b.wedge_index,
            wedge_sign: b.wedge_sign,
            mask_type: b.mask_type,
            interintra: b.interintra,
            interintra_mode: b.interintra_mode,
            wedge_interintra: b.wedge_interintra,
            mv: b.mv[0],
            cand_list: &stack.cand_list[..stack.num_samples.min(stack.cand_list.len())],
        };
        let call = InterCall {
            plane,
            x,
            y,
            w,
            h,
            ref_frame: cand.ref_frame,
            mv: cand.mv,
            interp_filter: cand.interp_filter,
        };
        if predict_inter(inter, &f.inter, &blk, f.cur[plane], &call) { Ok(()) } else { Err(Fail) }
    }

    /// `coeffs( )` of a transform block: its end of block and transform type.
    pub(super) fn read_coeffs(&mut self, plane: usize, x: usize, y: usize, tx: u8) -> Res<(usize, u8)> {
        let f = self.f;
        let b = &self.b;
        let seg = b.segment_id as usize;
        let q = self.qindex();
        let d = &f.h.delta_q;
        let (dc, ac) = match plane {
            0 => (d[0], 0),
            1 => (d[1], d[2]),
            _ => (d[3], d[4]),
        };
        let bd = f.bit_depth;
        let tx_type_qindex = if f.seg_enabled && f.seg_features[seg] & 1 == 1 {
            (f.h.base_q as i32 + f.seg_data[seg][0] as i32).clamp(0, 255)
        } else {
            f.h.base_q as i32
        };
        let block = CoefBlock {
            plane,
            x4: (x >> 2) as u32,
            y4: (y >> 2) as u32,
            tx_size: tx,
            mi_size: b.size,
            mi_row: b.mi_row as u32,
            mi_col: b.mi_col as u32,
            mi_rows: f.mi_rows as u32,
            mi_cols: f.mi_cols as u32,
            subsampling_x: f.ss_x as u32,
            subsampling_y: f.ss_y as u32,
            is_inter: b.is_inter,
            y_mode: b.y_mode,
            uv_mode: b.uv_mode,
            use_filter_intra: b.use_filter_intra,
            filter_intra_mode: b.filter_intra_mode,
            reduced_tx_set: f.h.reduced_tx_set,
            tx_type_qindex,
            lossless: b.lossless,
            dc_quant: dc_q(q, dc as i32, bd),
            ac_quant: ac_q(q, ac as i32, bd),
            qm_level: f.qm_level[plane][seg],
            bit_depth: bd,
        };
        let mut ctx = CoefCtx {
            above_level: &mut self.above_level[plane],
            above_dc: &mut self.above_dc[plane],
            left_level: &mut self.left_level[plane],
            left_dc: &mut self.left_dc[plane],
            above_x0: 0,
            left_y0: 0,
            tx_types: &mut self.tx_types,
            levels: &mut self.levels[..],
        };
        let r = coeffs(&mut self.ms, &mut self.cdf, &block, &mut ctx, &mut self.coefs[..]);
        Ok((r.eob, r.tx_type))
    }
}
