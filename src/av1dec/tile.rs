//! Decoding a tile: superblocks, partitions and the blocks in them, as the
//! tile group syntax reads them, with the prediction and reconstruction
//! of each block.

use super::cdf::Cdfs;
use super::common::*;
use super::msac::Msac;
use super::tables::*;
use super::{Fail, FrameCtx, LrUnit};

pub(super) type Res<T = ()> = Result<T, Fail>;

const PARTITION_NONE: u8 = 0;
const PARTITION_HORZ: u8 = 1;
const PARTITION_VERT: u8 = 2;
const PARTITION_SPLIT: u8 = 3;
const PARTITION_HORZ_A: u8 = 4;
const PARTITION_HORZ_B: u8 = 5;
const PARTITION_VERT_A: u8 = 6;
const PARTITION_VERT_B: u8 = 7;
const PARTITION_HORZ_4: u8 = 8;

pub(super) const SEG_LVL_ALT_Q: usize = 0;
pub(super) const SEG_LVL_REF_FRAME: usize = 5;
pub(super) const SEG_LVL_SKIP: usize = 6;
pub(super) const SEG_LVL_GLOBALMV: usize = 7;

/// `Subsampled_Size[size][subX][subY]`.
pub(super) const SUBSAMPLED_SIZE: [[[u8; 2]; 2]; BLOCK_SIZES] = {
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

pub(crate) const MAX_TX_DEPTH: [u8; BLOCK_SIZES] = [0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4, 4, 4, 2, 2, 3, 3, 4, 4];
const INTRA_MODE_CONTEXT: [u8; 13] = [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];
const COMPOUND_MODE_CTX_MAP: [[u8; 5]; 3] = [[0, 1, 1, 1, 1], [1, 2, 3, 4, 4], [4, 4, 5, 6, 7]];
const WIENER_TAPS_MIN: [i32; 3] = [-5, -23, -17];
const WIENER_TAPS_MAX: [i32; 3] = [10, 8, 46];
const WIENER_TAPS_K: [u32; 3] = [1, 2, 3];
const WIENER_TAPS_MID: [i8; 3] = [3, -7, 15];
const SGRPROJ_XQD_MIN: [i32; 2] = [-96, -32];
const SGRPROJ_XQD_MAX: [i32; 2] = [31, 95];
const SGRPROJ_XQD_MID: [i8; 2] = [-32, 31];
/// The two radii of each self-guided parameter set (`Sgr_Params[set][0]` and `[2]`).
const SGR_RADII: [[u8; 2]; 16] = [
    [2, 1], [2, 1], [2, 1], [2, 1], [2, 1], [2, 1], [2, 1], [2, 1],
    [2, 1], [2, 1], [0, 1], [0, 1], [0, 1], [0, 1], [2, 0], [2, 0],
];

/// `get_plane_residual_size`.
#[inline]
pub(super) fn plane_size(size: u8, ss_x: usize, ss_y: usize) -> u8 {
    SUBSAMPLED_SIZE[size as usize][ss_x][ss_y]
}

fn is_directional(mode: u8) -> bool {
    (V_PRED..=D67_PRED).contains(&mode)
}

fn neg_deinterleave(diff: i32, r: i32, max: i32) -> i32 {
    if r == 0 {
        return diff;
    }
    if r >= max - 1 {
        return max - diff - 1;
    }
    if 2 * r < max {
        if diff <= 2 * r {
            return if diff & 1 == 1 { r + ((diff + 1) >> 1) } else { r - (diff >> 1) };
        }
        return diff;
    }
    if diff <= 2 * (max - r - 1) {
        return if diff & 1 == 1 { r + ((diff + 1) >> 1) } else { r - (diff >> 1) };
    }
    max - (diff + 1)
}

fn inverse_recenter(r: i32, v: i32) -> i32 {
    if v > 2 * r {
        v
    } else if v & 1 == 1 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

/// The mode info of the block being decoded.
#[derive(Clone, Default)]
pub(super) struct Block {
    pub mi_row: usize,
    pub mi_col: usize,
    pub size: u8,
    pub bw4: usize,
    pub bh4: usize,
    pub has_chroma: bool,
    pub avail_u: bool,
    pub avail_l: bool,
    pub avail_u_chroma: bool,
    pub avail_l_chroma: bool,
    pub skip: bool,
    pub skip_mode: bool,
    pub is_inter: bool,
    pub use_intrabc: bool,
    pub segment_id: u8,
    pub lossless: bool,
    pub y_mode: u8,
    pub uv_mode: u8,
    pub angle_delta_y: i8,
    pub angle_delta_uv: i8,
    pub cfl_alpha_u: i8,
    pub cfl_alpha_v: i8,
    pub use_filter_intra: bool,
    pub filter_intra_mode: u8,
    pub palette_size_y: u8,
    pub palette_size_uv: u8,
    pub palette_y: [u16; 8],
    pub palette_u: [u16; 8],
    pub palette_v: [u16; 8],
    pub tx_size: u8,
    pub ref_frame: [i8; 2],
    pub mv: [Mv; 2],
    pub interp_filter: [u8; 2],
    pub motion_mode: u8,
    pub interintra: bool,
    pub interintra_mode: u8,
    pub wedge_interintra: bool,
    pub wedge_index: u8,
    pub wedge_sign: u8,
    pub mask_type: u8,
    pub compound_type: u8,
    pub comp_group_idx: u8,
    pub compound_idx: u8,
    pub ref_mv_idx: usize,
    pub max_luma_w: usize,
    pub max_luma_h: usize,
    // Neighbours' references, for the reference syntax contexts.
    pub left_ref: [i8; 2],
    pub above_ref: [i8; 2],
    pub left_intra: bool,
    pub above_intra: bool,
    pub left_single: bool,
    pub above_single: bool,
}

/// Samples of the `BlockDecoded` flags of a superblock, -1 to 32 on each side.
const BD: usize = 34;

/// A tile as it decodes.
pub(super) struct Tile<'f, 'a, P: Pixel> {
    pub f: &'f FrameCtx<'a, P>,
    pub ms: Msac<'a>,
    pub cdf: Box<Cdfs>,
    pub row_start: usize,
    pub row_end: usize,
    pub col_start: usize,
    pub col_end: usize,
    /// Coefficient contexts in 4x4 units of each plane, frame-wide.
    pub above_level: [Vec<u8>; 3],
    pub above_dc: [Vec<u8>; 3],
    pub left_level: [Vec<u8>; 3],
    pub left_dc: [Vec<u8>; 3],
    above_seg_pred: Vec<u8>,
    left_seg_pred: Vec<u8>,
    /// Palette colours of the blocks above (by column) and to the left (by row).
    above_palette: [Vec<[u16; 8]>; 2],
    left_palette: [Vec<[u16; 8]>; 2],
    delta_lf: [i8; 4],
    current_q: i32,
    read_deltas: bool,
    ref_sgr_xqd: [[i8; 2]; 3],
    ref_lr_wiener: [[[i8; 3]; 2]; 3],
    block_decoded: [[bool; BD * BD]; 3],
    pub b: Block,
    pub color_map_y: Box<[u8; 64 * 64]>,
    pub color_map_uv: Box<[u8; 64 * 64]>,
    pub coefs: Box<[i32; 1024]>,
    /// The transform types of the block's luma transform blocks.
    pub tx_types: Box<[u8; 256]>,
    pub levels: Box<[u8; super::coef::LEVELS]>,
    pub rec: super::recon::Scratch<P>,
}

impl<'f, 'a, P: Pixel> Tile<'f, 'a, P> {
    pub fn new(f: &'f FrameCtx<'a, P>, data: &'a [u8], cdf: Box<Cdfs>, rows: (usize, usize), cols: (usize, usize)) -> Self {
        let planes = f.planes;
        let cols4 = f.mi_cols + 32;
        let rows4 = f.mi_rows + 32;
        let ctx = |n: usize| std::array::from_fn(|p| if p < planes { vec![0u8; n] } else { Vec::new() });
        let mut t = Self {
            f,
            ms: Msac::new(data, f.h.disable_cdf_update),
            cdf,
            row_start: rows.0,
            row_end: rows.1,
            col_start: cols.0,
            col_end: cols.1,
            above_level: ctx(cols4),
            above_dc: ctx(cols4),
            left_level: ctx(rows4),
            left_dc: ctx(rows4),
            above_seg_pred: vec![0; cols4],
            left_seg_pred: vec![0; rows4],
            above_palette: [vec![[0; 8]; cols4], vec![[0; 8]; cols4]],
            left_palette: [vec![[0; 8]; rows4], vec![[0; 8]; rows4]],
            delta_lf: [0; 4],
            current_q: f.h.base_q as i32,
            read_deltas: false,
            ref_sgr_xqd: [SGRPROJ_XQD_MID; 3],
            ref_lr_wiener: [[WIENER_TAPS_MID; 2]; 3],
            block_decoded: [[false; BD * BD]; 3],
            b: Block::default(),
            color_map_y: Box::new([0; 64 * 64]),
            color_map_uv: Box::new([0; 64 * 64]),
            coefs: Box::new([0; 1024]),
            tx_types: Box::new([0; 256]),
            levels: Box::new([0; super::coef::LEVELS]),
            rec: super::recon::Scratch::new(),
        };
        t.rec.stack.start_tile(&f.grid, rows.0, rows.1, cols.0, cols.1);
        t
    }

    #[inline]
    pub fn is_inside(&self, r: isize, c: isize) -> bool {
        (self.col_start as isize..self.col_end as isize).contains(&c)
            && (self.row_start as isize..self.row_end as isize).contains(&r)
    }

    #[inline]
    pub fn info(&self, r: usize, c: usize) -> BlockInfo {
        self.f.grid.get(r, c)
    }

    #[inline]
    fn seg_active(&self, feature: usize) -> bool {
        self.f.seg_enabled && self.f.seg_features[self.b.segment_id as usize] >> feature & 1 == 1
    }

    /// `decode_tile`: superblock rows, calling `row_done` after each.
    pub fn decode(&mut self, mut row_done: impl FnMut(usize)) -> Res {
        let sb_size = if self.f.sb128 { BLOCK_128X128 } else { BLOCK_64X64 };
        let sb4 = NUM_4X4_W[sb_size as usize] as usize;
        let mut r = self.row_start;
        while r < self.row_end {
            // clear_left_context
            for p in 0..self.f.planes {
                self.left_level[p].fill(0);
                self.left_dc[p].fill(0);
            }
            self.left_seg_pred.fill(0);
            let mut c = self.col_start;
            while c < self.col_end {
                self.read_deltas = self.f.h.delta_q_present;
                self.clear_cdef(r, c);
                self.clear_block_decoded(r, c, sb4);
                self.read_lr(r, c, sb_size)?;
                self.partition(r, c, sb_size)?;
                c += sb4;
            }
            row_done(r);
            r += sb4;
        }
        Ok(())
    }

    fn clear_block_decoded(&mut self, r: usize, c: usize, sb4: usize) {
        for plane in 0..self.f.planes {
            let (sx, sy) = if plane > 0 { (self.f.ss_x, self.f.ss_y) } else { (0, 0) };
            let sb_w4 = ((self.col_end - c) >> sx) as isize;
            let sb_h4 = ((self.row_end - r) >> sy) as isize;
            let bd = &mut self.block_decoded[plane];
            for y in -1..=(sb4 >> sy) as isize {
                for x in -1..=(sb4 >> sx) as isize {
                    let v = if y < 0 && x < sb_w4 {
                        true
                    } else {
                        x < 0 && y < sb_h4
                    };
                    bd[((y + 1) as usize) * BD + (x + 1) as usize] = v;
                }
            }
            bd[((sb4 >> sy) + 1) * BD] = false;
        }
    }

    #[inline]
    fn decoded(&self, plane: usize, y: isize, x: isize) -> bool {
        let (y, x) = ((y + 1) as usize, (x + 1) as usize);
        y < BD && x < BD && self.block_decoded[plane][y * BD + x]
    }

    fn clear_cdef(&mut self, r: usize, c: usize) {
        let f = self.f;
        f.cdef_idx.set((r >> 4) * f.cdef_cols + (c >> 4), -1);
        if f.sb128 {
            for (dr, dc) in [(0, 16), (16, 0), (16, 16)] {
                let (rr, cc) = (r + dr, c + dc);
                if rr < f.mi_rows && cc < f.mi_cols {
                    f.cdef_idx.set((rr >> 4) * f.cdef_cols + (cc >> 4), -1);
                }
            }
        }
    }

    fn read_cdef(&mut self) {
        let f = self.f;
        if self.b.skip || f.h.coded_lossless || !f.seq.cdef || f.h.intrabc {
            return;
        }
        let (r, c) = (self.b.mi_row & !15, self.b.mi_col & !15);
        let at = (r >> 4) * f.cdef_cols + (c >> 4);
        if f.cdef_idx.get(at) == -1 {
            let v = self.ms.literal(f.h.cdef_bits as u32) as i8;
            f.cdef_idx.set(at, v);
            let (w4, h4) = (self.b.bw4, self.b.bh4);
            let mut i = r;
            while i < r + h4 {
                let mut j = c;
                while j < c + w4 {
                    if i < f.mi_rows && j < f.mi_cols {
                        f.cdef_idx.set((i >> 4) * f.cdef_cols + (j >> 4), v);
                    }
                    j += 16;
                }
                i += 16;
            }
        }
    }

    fn read_lr(&mut self, r: usize, c: usize, size: u8) -> Res {
        let f = self.f;
        if f.h.intrabc {
            return Ok(());
        }
        let (w, h) = (NUM_4X4_W[size as usize] as usize, NUM_4X4_H[size as usize] as usize);
        for plane in 0..f.planes {
            if f.h.lr_type[plane] == RESTORE_NONE {
                continue;
            }
            let (sx, sy) = if plane > 0 { (f.ss_x, f.ss_y) } else { (0, 0) };
            let unit = 1usize << f.h.lr_log2_size[plane];
            let (unit_rows, unit_cols) = (f.lr_rows[plane], f.lr_cols[plane]);
            let row_start = (r * (4 >> sy)).div_ceil(unit);
            let row_end = unit_rows.min(((r + h) * (4 >> sy)).div_ceil(unit));
            let (num, den) = if f.h.superres_denom != 8 {
                ((4 >> sx) * f.h.superres_denom as usize, unit * 8)
            } else {
                (4 >> sx, unit)
            };
            let col_start = (c * num).div_ceil(den);
            let col_end = unit_cols.min(((c + w) * num).div_ceil(den));
            for unit_row in row_start..row_end {
                for unit_col in col_start..col_end {
                    self.read_lr_unit(plane, unit_row, unit_col);
                }
            }
        }
        Ok(())
    }

    fn read_lr_unit(&mut self, plane: usize, row: usize, col: usize) {
        let kind = match self.f.h.lr_type[plane] {
            RESTORE_WIENER => {
                if self.ms.symbol(&mut self.cdf.use_wiener) == 1 { RESTORE_WIENER } else { RESTORE_NONE }
            }
            RESTORE_SGRPROJ => {
                if self.ms.symbol(&mut self.cdf.use_sgrproj) == 1 { RESTORE_SGRPROJ } else { RESTORE_NONE }
            }
            _ => match self.ms.symbol(&mut self.cdf.restoration_type) {
                0 => RESTORE_NONE,
                1 => RESTORE_WIENER,
                _ => RESTORE_SGRPROJ,
            },
        };
        let mut u = LrUnit { kind, ..Default::default() };
        if kind == RESTORE_WIENER {
            for pass in 0..2 {
                let first = if plane > 0 { 1 } else { 0 };
                for j in first..3 {
                    let v = self.subexp_with_ref(
                        WIENER_TAPS_MIN[j],
                        WIENER_TAPS_MAX[j] + 1,
                        WIENER_TAPS_K[j],
                        self.ref_lr_wiener[plane][pass][j] as i32,
                    );
                    u.wiener[pass][j] = v as i8;
                    self.ref_lr_wiener[plane][pass][j] = v as i8;
                }
            }
        } else if kind == RESTORE_SGRPROJ {
            let set = self.ms.literal(4) as usize;
            u.sgr_set = set as u8;
            for i in 0..2 {
                let (min, max) = (SGRPROJ_XQD_MIN[i], SGRPROJ_XQD_MAX[i]);
                let v = if SGR_RADII[set][i] != 0 {
                    self.subexp_with_ref(min, max + 1, 4, self.ref_sgr_xqd[plane][i] as i32)
                } else if i == 1 {
                    ((1 << 7) - self.ref_sgr_xqd[plane][0] as i32).clamp(min, max)
                } else {
                    0
                };
                u.sgr_xqd[i] = v as i8;
                self.ref_sgr_xqd[plane][i] = v as i8;
            }
        }
        let f = self.f;
        let at = row * f.lr_cols[plane] + col;
        f.lr[plane].set(at, u);
    }

    /// `decode_signed_subexp_with_ref_bool`.
    fn subexp_with_ref(&mut self, low: i32, high: i32, k: u32, r: i32) -> i32 {
        let mx = high - low;
        let r = r - low;
        // decode_subexp_bool
        let (mut i, mut mk) = (0u32, 0i32);
        let v = loop {
            let b2 = if i > 0 { k + i - 1 } else { k };
            let a = 1i32 << b2;
            if mx <= mk + 3 * a {
                break self.ms.ns((mx - mk) as u32) as i32 + mk;
            }
            if self.ms.literal(1) == 1 {
                i += 1;
                mk += a;
            } else {
                break self.ms.literal(b2) as i32 + mk;
            }
        };
        let x = if (r << 1) <= mx { inverse_recenter(r, v) } else { mx - 1 - inverse_recenter(mx - 1 - r, v) };
        x + low
    }

    fn partition(&mut self, r: usize, c: usize, size: u8) -> Res {
        let f = self.f;
        if r >= f.mi_rows || c >= f.mi_cols {
            return Ok(());
        }
        let avail_u = self.is_inside(r as isize - 1, c as isize);
        let avail_l = self.is_inside(r as isize, c as isize - 1);
        let num4 = NUM_4X4_W[size as usize] as usize;
        let half = num4 >> 1;
        let quarter = half >> 1;
        let has_rows = r + half < f.mi_rows;
        let has_cols = c + half < f.mi_cols;
        let partition = if size < BLOCK_8X8 {
            PARTITION_NONE
        } else {
            let bsl = MI_W_LOG2[size as usize];
            let above = avail_u && MI_W_LOG2[self.info(r - 1, c).size as usize] < bsl;
            let left = avail_l && MI_H_LOG2[self.info(r, c - 1).size as usize] < bsl;
            let ctx = left as usize * 2 + above as usize;
            let cdf: &mut [u16] = match bsl {
                1 => &mut self.cdf.partition_w8[ctx],
                2 => &mut self.cdf.partition_w16[ctx],
                3 => &mut self.cdf.partition_w32[ctx],
                4 => &mut self.cdf.partition_w64[ctx],
                _ => &mut self.cdf.partition_w128[ctx],
            };
            if has_rows && has_cols {
                self.ms.symbol(cdf) as u8
            } else if has_cols || has_rows {
                let p = |i: usize| cdf[i] as i32 - if i > 0 { cdf[i - 1] as i32 } else { 0 };
                let mut psum = if has_cols {
                    // split_or_horz
                    p(2) + p(3) + p(4) + p(6) + p(7) + if size != BLOCK_128X128 { p(9) } else { 0 }
                } else {
                    // split_or_vert
                    p(1) + p(3) + p(4) + p(5) + p(6) + if size != BLOCK_128X128 { p(8) } else { 0 }
                };
                psum = psum.clamp(0, 1 << 15);
                let mut tmp = [((1 << 15) - psum) as u16, 1 << 15, 0];
                let split = self.ms.symbol(&mut tmp) == 1;
                if split {
                    PARTITION_SPLIT
                } else if has_cols {
                    PARTITION_HORZ
                } else {
                    PARTITION_VERT
                }
            } else {
                PARTITION_SPLIT
            }
        };
        let sub = PARTITION_SUBSIZE[partition as usize][size as usize];
        let split = PARTITION_SUBSIZE[PARTITION_SPLIT as usize][size as usize];
        if sub == BLOCK_INVALID || plane_size(sub, f.ss_x, f.ss_y) == BLOCK_INVALID {
            return Err(Fail);
        }
        match partition {
            PARTITION_NONE => self.block(r, c, sub)?,
            PARTITION_HORZ => {
                self.block(r, c, sub)?;
                if has_rows {
                    self.block(r + half, c, sub)?;
                }
            }
            PARTITION_VERT => {
                self.block(r, c, sub)?;
                if has_cols {
                    self.block(r, c + half, sub)?;
                }
            }
            PARTITION_SPLIT => {
                self.partition(r, c, sub)?;
                self.partition(r, c + half, sub)?;
                self.partition(r + half, c, sub)?;
                self.partition(r + half, c + half, sub)?;
            }
            PARTITION_HORZ_A => {
                self.block(r, c, split)?;
                self.block(r, c + half, split)?;
                self.block(r + half, c, sub)?;
            }
            PARTITION_HORZ_B => {
                self.block(r, c, sub)?;
                self.block(r + half, c, split)?;
                self.block(r + half, c + half, split)?;
            }
            PARTITION_VERT_A => {
                self.block(r, c, split)?;
                self.block(r + half, c, split)?;
                self.block(r, c + half, sub)?;
            }
            PARTITION_VERT_B => {
                self.block(r, c, sub)?;
                self.block(r, c + half, split)?;
                self.block(r + half, c + half, split)?;
            }
            PARTITION_HORZ_4 => {
                for i in 0..4 {
                    let rr = r + quarter * i;
                    if i < 3 || rr < f.mi_rows {
                        self.block(rr, c, sub)?;
                    }
                }
            }
            _ => {
                for i in 0..4 {
                    let cc = c + quarter * i;
                    if i < 3 || cc < f.mi_cols {
                        self.block(r, cc, sub)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn block(&mut self, r: usize, c: usize, size: u8) -> Res {
        let f = self.f;
        if r >= f.mi_rows || c >= f.mi_cols {
            // Only the quarters of 4-way partitions can start outside.
            return Ok(());
        }
        let bw4 = NUM_4X4_W[size as usize] as usize;
        let bh4 = NUM_4X4_H[size as usize] as usize;
        let (ss_x, ss_y) = (f.ss_x == 1, f.ss_y == 1);
        let has_chroma = if (bh4 == 1 && ss_y && r & 1 == 0) || (bw4 == 1 && ss_x && c & 1 == 0) {
            false
        } else {
            f.planes > 1
        };
        let avail_u = self.is_inside(r as isize - 1, c as isize);
        let avail_l = self.is_inside(r as isize, c as isize - 1);
        let (mut avail_u_chroma, mut avail_l_chroma) = (avail_u, avail_l);
        if has_chroma {
            if ss_y && bh4 == 1 {
                avail_u_chroma = self.is_inside(r as isize - 2, c as isize);
            }
            if ss_x && bw4 == 1 {
                avail_l_chroma = self.is_inside(r as isize, c as isize - 2);
            }
        } else {
            avail_u_chroma = false;
            avail_l_chroma = false;
        }
        self.b = Block {
            mi_row: r,
            mi_col: c,
            size,
            bw4,
            bh4,
            has_chroma,
            avail_u,
            avail_l,
            avail_u_chroma,
            avail_l_chroma,
            ref_frame: [INTRA_FRAME, NONE],
            compound_type: COMPOUND_AVERAGE,
            compound_idx: 1,
            ..Block::default()
        };
        if f.intra {
            self.intra_frame_mode_info()?;
        } else {
            self.inter_frame_mode_info()?;
        }
        self.palette_tokens();
        self.read_block_tx_size();
        if self.b.skip {
            self.reset_block_context();
        }
        // What later blocks and the prediction of this one read.
        let b = &self.b;
        let info = BlockInfo {
            size,
            skip: b.skip,
            skip_mode: b.skip_mode,
            is_inter: b.is_inter,
            y_mode: b.y_mode,
            uv_mode: b.uv_mode,
            ref_frame: b.ref_frame,
            mv: if b.is_inter { b.mv } else { [Mv::ZERO; 2] },
            segment_id: b.segment_id,
            tx_size: b.tx_size,
            interp_filter: b.interp_filter,
            comp_group_idx: b.comp_group_idx,
            compound_idx: b.compound_idx,
            palette_size: [b.palette_size_y, b.palette_size_uv],
            delta_lf: self.delta_lf,
        };
        let rows = bh4.min(f.mi_rows - r);
        let cols = bw4.min(f.mi_cols - c);
        for y in 0..rows {
            for x in 0..cols {
                f.grid.set(r + y, c + x, info);
            }
        }
        self.rec.stack.mark_decoded(r, c, size);
        for plane in 0..2 {
            let colors = if plane == 0 { b.palette_y } else { b.palette_u };
            if plane == 1 && !b.has_chroma {
                continue;
            }
            for x in 0..cols {
                self.above_palette[plane][c + x] = colors;
            }
            for y in 0..rows {
                self.left_palette[plane][r + y] = colors;
            }
        }
        self.compute_prediction()?;
        self.residual()?;
        Ok(())
    }

    fn reset_block_context(&mut self) {
        let b = &self.b;
        for plane in 0..1 + 2 * b.has_chroma as usize {
            let (sx, sy) = if plane > 0 { (self.f.ss_x, self.f.ss_y) } else { (0, 0) };
            for i in b.mi_col >> sx..(b.mi_col + b.bw4) >> sx {
                self.above_level[plane][i] = 0;
                self.above_dc[plane][i] = 0;
            }
            for i in b.mi_row >> sy..(b.mi_row + b.bh4) >> sy {
                self.left_level[plane][i] = 0;
                self.left_dc[plane][i] = 0;
            }
        }
    }
}

// Mode info.
impl<P: Pixel> Tile<'_, '_, P> {
    fn intra_frame_mode_info(&mut self) -> Res {
        let f = self.f;
        self.b.skip = false;
        if f.seg_pre_skip {
            self.intra_segment_id();
        }
        self.b.skip_mode = false;
        self.read_skip();
        if !f.seg_pre_skip {
            self.intra_segment_id();
        }
        self.read_cdef();
        self.read_delta_qindex();
        self.read_delta_lf();
        self.read_deltas = false;
        self.b.ref_frame = [INTRA_FRAME, NONE];
        self.b.use_intrabc = f.h.intrabc && self.ms.symbol(&mut self.cdf.intrabc) == 1;
        if self.b.use_intrabc {
            let b = &mut self.b;
            b.is_inter = true;
            b.y_mode = DC_PRED;
            b.uv_mode = DC_PRED;
            b.motion_mode = SIMPLE;
            b.compound_type = COMPOUND_AVERAGE;
            b.interp_filter = [BILINEAR; 2];
            self.find_mv_stack();
            self.assign_mv(false)?;
        } else {
            self.b.is_inter = false;
            let above = if self.b.avail_u { self.info(self.b.mi_row - 1, self.b.mi_col).y_mode } else { DC_PRED };
            let left = if self.b.avail_l { self.info(self.b.mi_row, self.b.mi_col - 1).y_mode } else { DC_PRED };
            let (a, l) = (INTRA_MODE_CONTEXT[above.min(12) as usize], INTRA_MODE_CONTEXT[left.min(12) as usize]);
            self.b.y_mode = self.ms.symbol(&mut self.cdf.intra_frame_y_mode[a as usize][l as usize]) as u8;
            self.intra_modes_rest();
        }
        Ok(())
    }

    /// What intra blocks read after the luma mode, in intra and inter frames.
    fn intra_modes_rest(&mut self) {
        self.intra_angle_info_y();
        if self.b.has_chroma {
            self.read_uv_mode();
            if self.b.uv_mode == UV_CFL_PRED {
                self.read_cfl_alphas();
            }
            self.intra_angle_info_uv();
        }
        self.b.palette_size_y = 0;
        self.b.palette_size_uv = 0;
        let size = self.b.size;
        if size >= BLOCK_8X8 && block_w(size) <= 64 && block_h(size) <= 64 && self.f.h.screen_content {
            self.palette_mode_info();
        }
        self.filter_intra_mode_info();
    }

    fn read_uv_mode(&mut self) {
        let size = self.b.size;
        let cfl_allowed = if self.b.lossless && plane_size(size, self.f.ss_x, self.f.ss_y) == BLOCK_4X4 {
            true
        } else {
            !self.b.lossless && block_w(size).max(block_h(size)) <= 32
        };
        let y = self.b.y_mode as usize;
        self.b.uv_mode = if cfl_allowed {
            self.ms.symbol(&mut self.cdf.uv_mode_cfl_allowed[y]) as u8
        } else {
            self.ms.symbol(&mut self.cdf.uv_mode_cfl_not_allowed[y]) as u8
        };
    }

    fn intra_angle_info_y(&mut self) {
        self.b.angle_delta_y = 0;
        if self.b.size >= BLOCK_8X8 && is_directional(self.b.y_mode) {
            let v = self.ms.symbol(&mut self.cdf.angle_delta[(self.b.y_mode - V_PRED) as usize]);
            self.b.angle_delta_y = v as i8 - 3;
        }
    }

    fn intra_angle_info_uv(&mut self) {
        self.b.angle_delta_uv = 0;
        if self.b.size >= BLOCK_8X8 && is_directional(self.b.uv_mode) {
            let v = self.ms.symbol(&mut self.cdf.angle_delta[(self.b.uv_mode - V_PRED) as usize]);
            self.b.angle_delta_uv = v as i8 - 3;
        }
    }

    fn read_cfl_alphas(&mut self) {
        let signs = self.ms.symbol(&mut self.cdf.cfl_sign) as i32;
        let sign_u = (signs + 1) / 3;
        let sign_v = (signs + 1) % 3;
        // CFL_SIGN_ZERO 0, NEG 1, POS 2.
        self.b.cfl_alpha_u = 0;
        self.b.cfl_alpha_v = 0;
        if sign_u != 0 {
            let ctx = ((sign_u - 1) * 3 + sign_v) as usize;
            let a = 1 + self.ms.symbol(&mut self.cdf.cfl_alpha[ctx]) as i8;
            self.b.cfl_alpha_u = if sign_u == 1 { -a } else { a };
        }
        if sign_v != 0 {
            let ctx = ((sign_v - 1) * 3 + sign_u) as usize;
            let a = 1 + self.ms.symbol(&mut self.cdf.cfl_alpha[ctx]) as i8;
            self.b.cfl_alpha_v = if sign_v == 1 { -a } else { a };
        }
    }

    fn filter_intra_mode_info(&mut self) {
        self.b.use_filter_intra = false;
        let size = self.b.size;
        if self.f.seq.filter_intra
            && self.b.y_mode == DC_PRED
            && self.b.palette_size_y == 0
            && block_w(size).max(block_h(size)) <= 32
        {
            self.b.use_filter_intra = self.ms.symbol(&mut self.cdf.filter_intra[size as usize]) == 1;
            if self.b.use_filter_intra {
                self.b.filter_intra_mode = self.ms.symbol(&mut self.cdf.filter_intra_mode) as u8;
            }
        }
    }

    fn intra_segment_id(&mut self) {
        if self.f.seg_enabled {
            self.read_segment_id();
        } else {
            self.b.segment_id = 0;
        }
        self.b.lossless = self.f.lossless[self.b.segment_id as usize];
    }

    fn read_segment_id(&mut self) {
        let (r, c) = (self.b.mi_row, self.b.mi_col);
        let seg = |t: &Self, r: usize, c: usize| t.info(r, c).segment_id as i32;
        let prev_ul = if self.b.avail_u && self.b.avail_l { seg(self, r - 1, c - 1) } else { -1 };
        let prev_u = if self.b.avail_u { seg(self, r - 1, c) } else { -1 };
        let prev_l = if self.b.avail_l { seg(self, r, c - 1) } else { -1 };
        let pred = if prev_u == -1 {
            if prev_l == -1 { 0 } else { prev_l }
        } else if prev_l == -1 || prev_ul == prev_u {
            prev_u
        } else {
            prev_l
        };
        if self.b.skip {
            self.b.segment_id = pred as u8;
        } else {
            let ctx = if prev_ul < 0 {
                0
            } else if prev_ul == prev_u && prev_ul == prev_l {
                2
            } else if prev_ul == prev_u || prev_ul == prev_l || prev_u == prev_l {
                1
            } else {
                0
            };
            let v = self.ms.symbol(&mut self.cdf.segment_id[ctx]) as i32;
            let id = neg_deinterleave(v, pred, self.f.last_active_seg as i32 + 1);
            // Out of range only in a damaged stream.
            self.b.segment_id = id.clamp(0, 7) as u8;
        }
    }

    fn read_skip_mode(&mut self) {
        let size = self.b.size;
        if self.seg_active(SEG_LVL_SKIP)
            || self.seg_active(SEG_LVL_REF_FRAME)
            || self.seg_active(SEG_LVL_GLOBALMV)
            || !self.f.h.skip_mode
            || block_w(size) < 8
            || block_h(size) < 8
        {
            self.b.skip_mode = false;
        } else {
            let mut ctx = 0;
            if self.b.avail_u {
                ctx += self.info(self.b.mi_row - 1, self.b.mi_col).skip_mode as usize;
            }
            if self.b.avail_l {
                ctx += self.info(self.b.mi_row, self.b.mi_col - 1).skip_mode as usize;
            }
            self.b.skip_mode = self.ms.symbol(&mut self.cdf.skip_mode[ctx]) == 1;
        }
    }

    fn read_skip(&mut self) {
        if self.f.seg_pre_skip && self.seg_active(SEG_LVL_SKIP) {
            self.b.skip = true;
        } else {
            let mut ctx = 0;
            if self.b.avail_u {
                ctx += self.info(self.b.mi_row - 1, self.b.mi_col).skip as usize;
            }
            if self.b.avail_l {
                ctx += self.info(self.b.mi_row, self.b.mi_col - 1).skip as usize;
            }
            self.b.skip = self.ms.symbol(&mut self.cdf.skip[ctx]) == 1;
        }
    }

    fn read_delta_qindex(&mut self) {
        let sb = if self.f.sb128 { BLOCK_128X128 } else { BLOCK_64X64 };
        if self.b.size == sb && self.b.skip {
            return;
        }
        if self.read_deltas {
            let mut abs = self.ms.symbol(&mut self.cdf.delta_q) as i32;
            if abs == 3 {
                let rem = self.ms.literal(3) + 1;
                abs = self.ms.literal(rem) as i32 + (1 << rem) + 1;
            }
            if abs != 0 {
                let sign = self.ms.literal(1) == 1;
                let reduced = if sign { -abs } else { abs };
                self.current_q = (self.current_q + (reduced << self.f.h.delta_q_res)).clamp(1, 255);
            }
        }
    }

    fn read_delta_lf(&mut self) {
        let f = self.f;
        let sb = if f.sb128 { BLOCK_128X128 } else { BLOCK_64X64 };
        if self.b.size == sb && self.b.skip {
            return;
        }
        if self.read_deltas && f.h.delta_lf_present {
            let count = if f.h.delta_lf_multi { if f.planes > 1 { 4 } else { 2 } } else { 1 };
            for i in 0..count {
                let cdf: &mut [u16] =
                    if f.h.delta_lf_multi { &mut self.cdf.delta_lf_multi[i] } else { &mut self.cdf.delta_lf };
                let mut abs = self.ms.symbol(cdf) as i32;
                if abs == 3 {
                    let n = self.ms.literal(3) + 1;
                    abs = self.ms.literal(n) as i32 + (1 << n) + 1;
                }
                if abs != 0 {
                    let sign = self.ms.literal(1) == 1;
                    let reduced = if sign { -abs } else { abs };
                    self.delta_lf[i] = (self.delta_lf[i] as i32 + (reduced << f.h.delta_lf_res)).clamp(-63, 63) as i8;
                }
            }
        }
    }

    /// `read_tx_size`.
    fn read_tx_size(&mut self, allow_select: bool) {
        if self.b.lossless {
            self.b.tx_size = TX_4X4;
            return;
        }
        let size = self.b.size;
        let max_rect = MAX_TX_SIZE_RECT[size as usize];
        let max_depth = MAX_TX_DEPTH[size as usize];
        self.b.tx_size = max_rect;
        if size > BLOCK_4X4 && allow_select && self.f.h.tx_mode == 2 {
            let (r, c) = (self.b.mi_row, self.b.mi_col);
            let above_w = if self.b.avail_u {
                let a = self.info(r - 1, c);
                if a.is_inter { block_w(a.size) } else { self.above_tx_width(r, c) }
            } else {
                0
            };
            let left_h = if self.b.avail_l {
                let l = self.info(r, c - 1);
                if l.is_inter { block_h(l.size) } else { self.left_tx_height(r, c) }
            } else {
                0
            };
            let ctx = (above_w >= tx_w(max_rect)) as usize + (left_h >= tx_h(max_rect)) as usize;
            let depth = match max_depth {
                4 => self.ms.symbol(&mut self.cdf.tx_64x64[ctx]),
                3 => self.ms.symbol(&mut self.cdf.tx_32x32[ctx]),
                2 => self.ms.symbol(&mut self.cdf.tx_16x16[ctx]),
                _ => self.ms.symbol(&mut self.cdf.tx_8x8[ctx]),
            };
            for _ in 0..depth {
                self.b.tx_size = SPLIT_TX_SIZE[self.b.tx_size as usize];
            }
        }
    }

    fn above_tx_width(&self, row: usize, col: usize) -> usize {
        if row == self.b.mi_row {
            if !self.b.avail_u {
                return 64;
            }
            let a = self.info(row - 1, col);
            if a.skip && a.is_inter {
                return block_w(a.size);
            }
        }
        tx_w(self.f.inter_tx.get((row - 1) * self.f.mi_cols + col))
    }

    fn left_tx_height(&self, row: usize, col: usize) -> usize {
        if col == self.b.mi_col {
            if !self.b.avail_l {
                return 64;
            }
            let l = self.info(row, col - 1);
            if l.skip && l.is_inter {
                return block_h(l.size);
            }
        }
        tx_h(self.f.inter_tx.get(row * self.f.mi_cols + col - 1))
    }

    fn read_block_tx_size(&mut self) {
        let f = self.f;
        let b = &self.b;
        let (bw4, bh4, r0, c0) = (b.bw4, b.bh4, b.mi_row, b.mi_col);
        if f.h.tx_mode == 2 && b.size > BLOCK_4X4 && b.is_inter && !b.skip && !b.lossless {
            let max = MAX_TX_SIZE_RECT[b.size as usize];
            let (w4, h4) = (tx_w(max) / 4, tx_h(max) / 4);
            let mut row = r0;
            while row < r0 + bh4 {
                let mut col = c0;
                while col < c0 + bw4 {
                    self.read_var_tx_size(row, col, max, 0);
                    col += w4;
                }
                row += h4;
            }
        } else {
            self.read_tx_size(!b.skip || !b.is_inter);
            let tx = self.b.tx_size;
            for row in r0..(r0 + bh4).min(f.mi_rows) {
                for col in c0..(c0 + bw4).min(f.mi_cols) {
                    f.inter_tx.set(row * f.mi_cols + col, tx);
                }
            }
        }
    }

    fn read_var_tx_size(&mut self, row: usize, col: usize, tx: u8, depth: u32) {
        let f = self.f;
        if row >= f.mi_rows || col >= f.mi_cols {
            return;
        }
        let split = if tx == TX_4X4 || depth == 2 {
            false
        } else {
            let above = self.above_tx_width(row, col) < tx_w(tx);
            let left = self.left_tx_height(row, col) < tx_h(tx);
            let size = 64.min(block_w(self.b.size).max(block_h(self.b.size)));
            let max_tx = match size {
                4 => TX_4X4,
                8 => TX_8X8,
                16 => TX_16X16,
                32 => TX_32X32,
                _ => TX_64X64,
            };
            let sqr_up = TX_SIZE_SQR_UP[tx as usize];
            let ctx = (sqr_up != max_tx) as usize * 3 + (TX_64X64 - max_tx) as usize * 6 + above as usize + left as usize;
            self.ms.symbol(&mut self.cdf.txfm_split[ctx]) == 1
        };
        let (w4, h4) = (tx_w(tx) / 4, tx_h(tx) / 4);
        if split {
            let sub = SPLIT_TX_SIZE[tx as usize];
            let (sw, sh) = (tx_w(sub) / 4, tx_h(sub) / 4);
            let mut i = 0;
            while i < h4 {
                let mut j = 0;
                while j < w4 {
                    self.read_var_tx_size(row + i, col + j, sub, depth + 1);
                    j += sw;
                }
                i += sh;
            }
        } else {
            for i in 0..h4 {
                for j in 0..w4 {
                    if row + i < f.mi_rows && col + j < f.mi_cols {
                        f.inter_tx.set((row + i) * f.mi_cols + col + j, tx);
                    }
                }
            }
            self.b.tx_size = tx;
        }
    }

    fn inter_frame_mode_info(&mut self) -> Res {
        let f = self.f;
        self.b.use_intrabc = false;
        let (r, c) = (self.b.mi_row, self.b.mi_col);
        let left = if self.b.avail_l { self.info(r, c - 1).ref_frame } else { [INTRA_FRAME, NONE] };
        let above = if self.b.avail_u { self.info(r - 1, c).ref_frame } else { [INTRA_FRAME, NONE] };
        self.b.left_ref = left;
        self.b.above_ref = above;
        self.b.left_intra = left[0] <= INTRA_FRAME;
        self.b.above_intra = above[0] <= INTRA_FRAME;
        self.b.left_single = left[1] <= INTRA_FRAME;
        self.b.above_single = above[1] <= INTRA_FRAME;
        self.b.skip = false;
        self.inter_segment_id(true);
        self.read_skip_mode();
        if self.b.skip_mode {
            self.b.skip = true;
        } else {
            self.read_skip();
        }
        if !f.seg_pre_skip {
            self.inter_segment_id(false);
        }
        self.b.lossless = f.lossless[self.b.segment_id as usize];
        self.read_cdef();
        self.read_delta_qindex();
        self.read_delta_lf();
        self.read_deltas = false;
        self.read_is_inter();
        if self.b.is_inter {
            self.inter_block_mode_info()?;
        } else {
            self.b.ref_frame = [INTRA_FRAME, NONE];
            self.b.y_mode = self.ms.symbol(&mut self.cdf.y_mode[SIZE_GROUP[self.b.size as usize] as usize]) as u8;
            self.intra_modes_rest();
        }
        Ok(())
    }

    fn inter_segment_id(&mut self, pre_skip: bool) {
        let f = self.f;
        if !f.seg_enabled {
            self.b.segment_id = 0;
            return;
        }
        let predicted = self.predicted_segment_id();
        let seg = &f.h.segmentation;
        if seg.update_map {
            if pre_skip && !f.seg_pre_skip {
                self.b.segment_id = 0;
                return;
            }
            if !pre_skip && self.b.skip {
                self.set_seg_pred_context(0);
                self.read_segment_id();
                return;
            }
            if seg.temporal_update {
                let ctx = self.left_seg_pred[self.b.mi_row] as usize + self.above_seg_pred[self.b.mi_col] as usize;
                let predicted_flag = self.ms.symbol(&mut self.cdf.segment_id_predicted[ctx]) as u8;
                if predicted_flag == 1 {
                    self.b.segment_id = predicted;
                } else {
                    self.read_segment_id();
                }
                self.set_seg_pred_context(predicted_flag);
            } else {
                self.read_segment_id();
            }
        } else {
            self.b.segment_id = predicted;
        }
    }

    fn set_seg_pred_context(&mut self, v: u8) {
        let b = &self.b;
        for i in 0..b.bw4 {
            if let Some(x) = self.above_seg_pred.get_mut(b.mi_col + i) {
                *x = v;
            }
        }
        for i in 0..b.bh4 {
            if let Some(x) = self.left_seg_pred.get_mut(b.mi_row + i) {
                *x = v;
            }
        }
    }

    /// `get_segment_id`.
    fn predicted_segment_id(&self) -> u8 {
        let f = self.f;
        let b = &self.b;
        let x_mis = (f.mi_cols - b.mi_col).min(b.bw4);
        let y_mis = (f.mi_rows - b.mi_row).min(b.bh4);
        let mut seg = 7;
        for y in 0..y_mis {
            for x in 0..x_mis {
                seg = seg.min(f.prev_seg.get((b.mi_row + y) * f.mi_cols + b.mi_col + x).copied().unwrap_or(0));
            }
        }
        seg
    }

    fn read_is_inter(&mut self) {
        let f = self.f;
        let b = &self.b;
        self.b.is_inter = if b.skip_mode {
            true
        } else if self.seg_active(SEG_LVL_REF_FRAME) {
            f.seg_data[b.segment_id as usize][SEG_LVL_REF_FRAME] != INTRA_FRAME as i16
        } else if self.seg_active(SEG_LVL_GLOBALMV) {
            true
        } else {
            let ctx = if b.avail_u && b.avail_l {
                if b.left_intra && b.above_intra { 3 } else { (b.left_intra || b.above_intra) as usize }
            } else if b.avail_u || b.avail_l {
                2 * (if b.avail_u { b.above_intra } else { b.left_intra }) as usize
            } else {
                0
            };
            self.ms.symbol(&mut self.cdf.is_inter[ctx]) == 1
        };
    }
}

// Inter mode info.
impl<P: Pixel> Tile<'_, '_, P> {
    fn inter_block_mode_info(&mut self) -> Res {
        let f = self.f;
        self.b.palette_size_y = 0;
        self.b.palette_size_uv = 0;
        self.read_ref_frames();
        let compound = self.b.ref_frame[1] > INTRA_FRAME;
        self.find_mv_stack();
        self.b.y_mode = if self.b.skip_mode {
            NEAREST_NEARESTMV
        } else if self.seg_active(SEG_LVL_SKIP) || self.seg_active(SEG_LVL_GLOBALMV) {
            GLOBALMV
        } else if compound {
            let s = &self.rec.stack;
            let ctx = COMPOUND_MODE_CTX_MAP[(s.ref_mv_context >> 1) as usize][(s.new_mv_context as usize).min(4)];
            NEAREST_NEARESTMV + self.ms.symbol(&mut self.cdf.compound_mode[ctx as usize]) as u8
        } else {
            let s = &self.rec.stack;
            let (new_ctx, zero_ctx, ref_ctx) =
                (s.new_mv_context as usize, s.zero_mv_context as usize, s.ref_mv_context as usize);
            if self.ms.symbol(&mut self.cdf.new_mv[new_ctx]) == 0 {
                NEWMV
            } else if self.ms.symbol(&mut self.cdf.zero_mv[zero_ctx]) == 0 {
                GLOBALMV
            } else if self.ms.symbol(&mut self.cdf.ref_mv[ref_ctx]) == 0 {
                NEARESTMV
            } else {
                NEARMV
            }
        };
        self.b.ref_mv_idx = 0;
        let found = self.rec.stack.num_mv_found;
        let y_mode = self.b.y_mode;
        if y_mode == NEWMV || y_mode == NEW_NEWMV {
            for idx in 0..2 {
                if found > idx + 1 {
                    let ctx = self.rec.stack.drl_ctx_stack[idx] as usize;
                    if self.ms.symbol(&mut self.cdf.drl_mode[ctx]) == 0 {
                        self.b.ref_mv_idx = idx;
                        break;
                    }
                    self.b.ref_mv_idx = idx + 1;
                }
            }
        } else if matches!(y_mode, NEARMV | NEAR_NEARMV | NEAR_NEWMV | NEW_NEARMV) {
            self.b.ref_mv_idx = 1;
            for idx in 1..3 {
                if found > idx + 1 {
                    let ctx = self.rec.stack.drl_ctx_stack[idx] as usize;
                    if self.ms.symbol(&mut self.cdf.drl_mode[ctx]) == 0 {
                        self.b.ref_mv_idx = idx;
                        break;
                    }
                    self.b.ref_mv_idx = idx + 1;
                }
            }
        }
        self.assign_mv(compound)?;
        self.read_interintra_mode(compound);
        self.read_motion_mode(compound);
        self.read_compound_type(compound);
        if f.h.interp_filter == SWITCHABLE {
            let dual = f.seq.dual_filter;
            for dir in 0..if dual { 2 } else { 1 } {
                self.b.interp_filter[dir] = if self.needs_interp_filter() {
                    let ctx = self.interp_filter_ctx(dir);
                    self.ms.symbol(&mut self.cdf.interp_filter[ctx]) as u8
                } else {
                    EIGHTTAP
                };
            }
            if !dual {
                self.b.interp_filter[1] = self.b.interp_filter[0];
            }
        } else {
            self.b.interp_filter = [f.h.interp_filter; 2];
        }
        Ok(())
    }

    fn needs_interp_filter(&self) -> bool {
        let b = &self.b;
        let large = block_w(b.size).min(block_h(b.size)) >= 8;
        let gm = |r: i8| self.f.h.gm_type[r.max(0) as usize];
        if b.skip_mode || b.motion_mode == LOCALWARP {
            false
        } else if large && b.y_mode == GLOBALMV {
            gm(b.ref_frame[0]) == TRANSLATION
        } else if large && b.y_mode == GLOBAL_GLOBALMV {
            gm(b.ref_frame[0]) == TRANSLATION || gm(b.ref_frame[1]) == TRANSLATION
        } else {
            true
        }
    }

    fn interp_filter_ctx(&self, dir: usize) -> usize {
        let b = &self.b;
        let mut ctx = ((dir & 1) * 2 + (b.ref_frame[1] > INTRA_FRAME) as usize) * 4;
        let (mut left, mut above) = (3u8, 3u8);
        if b.avail_l {
            let l = self.info(b.mi_row, b.mi_col - 1);
            if l.ref_frame[0] == b.ref_frame[0] || l.ref_frame[1] == b.ref_frame[0] {
                left = l.interp_filter[dir];
            }
        }
        if b.avail_u {
            let a = self.info(b.mi_row - 1, b.mi_col);
            if a.ref_frame[0] == b.ref_frame[0] || a.ref_frame[1] == b.ref_frame[0] {
                above = a.interp_filter[dir];
            }
        }
        ctx += if left == above {
            left as usize
        } else if left == 3 {
            above as usize
        } else if above == 3 {
            left as usize
        } else {
            3
        };
        ctx
    }

    fn count_refs(&self, frame: i8) -> u32 {
        let b = &self.b;
        let mut c = 0;
        if b.avail_u {
            c += (b.above_ref[0] == frame) as u32 + (b.above_ref[1] == frame) as u32;
        }
        if b.avail_l {
            c += (b.left_ref[0] == frame) as u32 + (b.left_ref[1] == frame) as u32;
        }
        c
    }

    fn ref_count_ctx(a: u32, b: u32) -> usize {
        match a.cmp(&b) {
            std::cmp::Ordering::Less => 0,
            std::cmp::Ordering::Equal => 1,
            std::cmp::Ordering::Greater => 2,
        }
    }

    /// Contexts of the reference syntax elements, by what they compare.
    fn ctx_last12_last3gold(&self) -> usize {
        Self::ref_count_ctx(
            self.count_refs(LAST_FRAME) + self.count_refs(LAST2_FRAME),
            self.count_refs(LAST3_FRAME) + self.count_refs(GOLDEN_FRAME),
        )
    }
    fn ctx_last_last2(&self) -> usize {
        Self::ref_count_ctx(self.count_refs(LAST_FRAME), self.count_refs(LAST2_FRAME))
    }
    fn ctx_last3_gold(&self) -> usize {
        Self::ref_count_ctx(self.count_refs(LAST3_FRAME), self.count_refs(GOLDEN_FRAME))
    }
    fn ctx_brfarf2_arf(&self) -> usize {
        Self::ref_count_ctx(
            self.count_refs(BWDREF_FRAME) + self.count_refs(ALTREF2_FRAME),
            self.count_refs(ALTREF_FRAME),
        )
    }
    fn ctx_brf_arf2(&self) -> usize {
        Self::ref_count_ctx(self.count_refs(BWDREF_FRAME), self.count_refs(ALTREF2_FRAME))
    }
    fn ctx_fwd_bwd(&self) -> usize {
        let fwd = (LAST_FRAME..=GOLDEN_FRAME).map(|r| self.count_refs(r)).sum();
        let bwd = (BWDREF_FRAME..=ALTREF_FRAME).map(|r| self.count_refs(r)).sum();
        Self::ref_count_ctx(fwd, bwd)
    }

    fn comp_mode_ctx(&self) -> usize {
        let b = &self.b;
        let back = |r: i8| (BWDREF_FRAME..=ALTREF_FRAME).contains(&r);
        if b.avail_u && b.avail_l {
            if b.above_single && b.left_single {
                (back(b.above_ref[0]) ^ back(b.left_ref[0])) as usize
            } else if b.above_single {
                2 + (back(b.above_ref[0]) || b.above_intra) as usize
            } else if b.left_single {
                2 + (back(b.left_ref[0]) || b.left_intra) as usize
            } else {
                4
            }
        } else if b.avail_u {
            if b.above_single { back(b.above_ref[0]) as usize } else { 3 }
        } else if b.avail_l {
            if b.left_single { back(b.left_ref[0]) as usize } else { 3 }
        } else {
            1
        }
    }

    fn comp_ref_type_ctx(&self) -> usize {
        let b = &self.b;
        let (above0, above1, left0, left1) = (b.above_ref[0], b.above_ref[1], b.left_ref[0], b.left_ref[1]);
        let samedir = |a: i8, b: i8| (a >= BWDREF_FRAME) == (b >= BWDREF_FRAME);
        let above_comp = b.avail_u && !b.above_intra && !b.above_single;
        let left_comp = b.avail_l && !b.left_intra && !b.left_single;
        let above_uni = above_comp && samedir(above0, above1);
        let left_uni = left_comp && samedir(left0, left1);
        if b.avail_u && !b.above_intra && b.avail_l && !b.left_intra {
            let same = samedir(above0, left0) as usize;
            if !above_comp && !left_comp {
                1 + 2 * same
            } else if !above_comp {
                if !left_uni { 1 } else { 3 + same }
            } else if !left_comp {
                if !above_uni { 1 } else { 3 + same }
            } else if !above_uni && !left_uni {
                0
            } else if !above_uni || !left_uni {
                2
            } else {
                3 + ((above0 == BWDREF_FRAME) == (left0 == BWDREF_FRAME)) as usize
            }
        } else if b.avail_u && b.avail_l {
            if above_comp {
                1 + 2 * above_uni as usize
            } else if left_comp {
                1 + 2 * left_uni as usize
            } else {
                2
            }
        } else if above_comp {
            4 * above_uni as usize
        } else if left_comp {
            4 * left_uni as usize
        } else {
            2
        }
    }

    fn read_ref_frames(&mut self) {
        let f = self.f;
        if self.b.skip_mode {
            self.b.ref_frame = f.h.skip_mode_frames;
            return;
        }
        if self.seg_active(SEG_LVL_REF_FRAME) {
            self.b.ref_frame = [f.seg_data[self.b.segment_id as usize][SEG_LVL_REF_FRAME].clamp(0, 7) as i8, NONE];
            return;
        }
        if self.seg_active(SEG_LVL_SKIP) || self.seg_active(SEG_LVL_GLOBALMV) {
            self.b.ref_frame = [LAST_FRAME, NONE];
            return;
        }
        let compound = f.h.reference_select
            && self.b.bw4.min(self.b.bh4) >= 2
            && self.ms.symbol(&mut self.cdf.comp_mode[self.comp_mode_ctx()]) == 1;
        if compound {
            let uni = self.ms.symbol(&mut self.cdf.comp_ref_type[self.comp_ref_type_ctx()]) == 0;
            if uni {
                let ctx = self.ctx_fwd_bwd();
                self.b.ref_frame = if self.ms.symbol(&mut self.cdf.uni_comp_ref[ctx][0]) == 1 {
                    [BWDREF_FRAME, ALTREF_FRAME]
                } else {
                    let ctx1 = Self::ref_count_ctx(
                        self.count_refs(LAST2_FRAME),
                        self.count_refs(LAST3_FRAME) + self.count_refs(GOLDEN_FRAME),
                    );
                    if self.ms.symbol(&mut self.cdf.uni_comp_ref[ctx1][1]) == 1 {
                        let ctx2 = self.ctx_last3_gold();
                        if self.ms.symbol(&mut self.cdf.uni_comp_ref[ctx2][2]) == 1 {
                            [LAST_FRAME, GOLDEN_FRAME]
                        } else {
                            [LAST_FRAME, LAST3_FRAME]
                        }
                    } else {
                        [LAST_FRAME, LAST2_FRAME]
                    }
                };
            } else {
                let ctx = self.ctx_last12_last3gold();
                let first = if self.ms.symbol(&mut self.cdf.comp_ref[ctx][0]) == 0 {
                    let ctx = self.ctx_last_last2();
                    if self.ms.symbol(&mut self.cdf.comp_ref[ctx][1]) == 1 { LAST2_FRAME } else { LAST_FRAME }
                } else {
                    let ctx = self.ctx_last3_gold();
                    if self.ms.symbol(&mut self.cdf.comp_ref[ctx][2]) == 1 { GOLDEN_FRAME } else { LAST3_FRAME }
                };
                let ctx = self.ctx_brfarf2_arf();
                let second = if self.ms.symbol(&mut self.cdf.comp_bwd_ref[ctx][0]) == 0 {
                    let ctx = self.ctx_brf_arf2();
                    if self.ms.symbol(&mut self.cdf.comp_bwd_ref[ctx][1]) == 1 { ALTREF2_FRAME } else { BWDREF_FRAME }
                } else {
                    ALTREF_FRAME
                };
                self.b.ref_frame = [first, second];
            }
        } else {
            let ctx = self.ctx_fwd_bwd();
            let r = if self.ms.symbol(&mut self.cdf.single_ref[ctx][0]) == 1 {
                let ctx = self.ctx_brfarf2_arf();
                if self.ms.symbol(&mut self.cdf.single_ref[ctx][1]) == 0 {
                    let ctx = self.ctx_brf_arf2();
                    if self.ms.symbol(&mut self.cdf.single_ref[ctx][5]) == 1 { ALTREF2_FRAME } else { BWDREF_FRAME }
                } else {
                    ALTREF_FRAME
                }
            } else {
                let ctx = self.ctx_last12_last3gold();
                if self.ms.symbol(&mut self.cdf.single_ref[ctx][2]) == 1 {
                    let ctx = self.ctx_last3_gold();
                    if self.ms.symbol(&mut self.cdf.single_ref[ctx][4]) == 1 { GOLDEN_FRAME } else { LAST3_FRAME }
                } else {
                    let ctx = self.ctx_last_last2();
                    if self.ms.symbol(&mut self.cdf.single_ref[ctx][3]) == 1 { LAST2_FRAME } else { LAST_FRAME }
                }
            };
            self.b.ref_frame = [r, NONE];
        }
    }

    /// `get_mode`.
    fn comp_mode(&self, list: usize) -> u8 {
        let y = self.b.y_mode;
        if list == 0 {
            match y {
                _ if y < NEAREST_NEARESTMV => y,
                NEW_NEWMV | NEW_NEARESTMV | NEW_NEARMV => NEWMV,
                NEAREST_NEARESTMV | NEAREST_NEWMV => NEARESTMV,
                NEAR_NEARMV | NEAR_NEWMV => NEARMV,
                _ => GLOBALMV,
            }
        } else {
            match y {
                NEW_NEWMV | NEAREST_NEWMV | NEAR_NEWMV => NEWMV,
                NEAREST_NEARESTMV | NEW_NEARESTMV => NEARESTMV,
                NEAR_NEARMV | NEW_NEARMV => NEARMV,
                _ => GLOBALMV,
            }
        }
    }

    fn assign_mv(&mut self, compound: bool) -> Res {
        for i in 0..1 + compound as usize {
            let mode = if self.b.use_intrabc { NEWMV } else { self.comp_mode(i) };
            let s = &self.rec.stack;
            let pred = if self.b.use_intrabc {
                let mut p = s.ref_stack_mv[0][0];
                if p == [0, 0] {
                    p = s.ref_stack_mv[1][0];
                }
                if p == [0, 0] {
                    let sb4 = if self.f.sb128 { 32 } else { 16 };
                    if (self.b.mi_row as isize) - (sb4 as isize) < self.row_start as isize {
                        p = [0, -((sb4 * 4 + 256) * 8)];
                    } else {
                        p = [-(sb4 * 4 * 8), 0];
                    }
                }
                p
            } else if mode == GLOBALMV {
                s.global_mvs[i]
            } else {
                let mut pos = if mode == NEARESTMV { 0 } else { self.b.ref_mv_idx };
                if mode == NEWMV && s.num_mv_found <= 1 {
                    pos = 0;
                }
                s.ref_stack_mv[pos][i]
            };
            self.b.mv[i] = if mode == NEWMV { self.read_mv(pred) } else { Mv::new(pred[0], pred[1]) };
        }
        if self.b.use_intrabc && !self.valid_dv() {
            return Err(Fail);
        }
        Ok(())
    }

    fn read_mv(&mut self, pred: [i32; 2]) -> Mv {
        let ctx = self.b.use_intrabc as usize;
        let joint = self.ms.symbol(&mut self.cdf.mv_joint[ctx]);
        let mut diff = [0i32; 2];
        // MV_JOINT_ZERO 0, HNZVZ 1, HZVNZ 2, HNZVNZ 3.
        if joint == 2 || joint == 3 {
            diff[0] = self.read_mv_component(ctx, 0);
        }
        if joint == 1 || joint == 3 {
            diff[1] = self.read_mv_component(ctx, 1);
        }
        Mv::new(pred[0] + diff[0], pred[1] + diff[1])
    }

    fn read_mv_component(&mut self, ctx: usize, comp: usize) -> i32 {
        let h = self.f.h;
        let sign = self.ms.symbol(&mut self.cdf.mv_sign[ctx][comp]) == 1;
        let class = self.ms.symbol(&mut self.cdf.mv_class[ctx][comp]);
        let mag = if class == 0 {
            let bit = self.ms.symbol(&mut self.cdf.mv_class0_bit[ctx][comp]) as i32;
            let fr =
                if h.integer_mv { 3 } else { self.ms.symbol(&mut self.cdf.mv_class0_fr[ctx][comp][bit as usize]) as i32 };
            let hp = if h.high_precision_mv { self.ms.symbol(&mut self.cdf.mv_class0_hp[ctx][comp]) as i32 } else { 1 };
            ((bit << 3) | (fr << 1) | hp) + 1
        } else {
            let mut d = 0;
            for i in 0..class {
                d |= (self.ms.symbol(&mut self.cdf.mv_bit[ctx][comp][i]) as i32) << i;
            }
            let mut mag = 2 << (class + 2);
            let fr = if h.integer_mv { 3 } else { self.ms.symbol(&mut self.cdf.mv_fr[ctx][comp]) as i32 };
            let hp = if h.high_precision_mv { self.ms.symbol(&mut self.cdf.mv_hp[ctx][comp]) as i32 } else { 1 };
            mag += ((d << 3) | (fr << 1) | hp) + 1;
            mag
        };
        if sign { -mag } else { mag }
    }

    /// Whether an intra block copy vector points at samples it may use
    /// (the conformance rules of the `Mv` semantics for intrabc).
    fn valid_dv(&self) -> bool {
        let b = &self.b;
        let mv = b.mv[0];
        if mv.row & 7 != 0 || mv.col & 7 != 0 {
            return false;
        }
        let (bw, bh) = (block_w(b.size) as isize, block_h(b.size) as isize);
        let src_top = (b.mi_row as isize * 4) + (mv.row as isize >> 3);
        let src_left = (b.mi_col as isize * 4) + (mv.col as isize >> 3);
        let src_bottom = src_top + bh;
        let src_right = src_left + bw;
        let f = self.f;
        if b.has_chroma && f.planes > 1 {
            // Chroma of 4xN blocks reaches one luma block further.
            let sx = if bw < 8 && f.ss_x == 1 { 2 } else { 0 };
            let sy = if bh < 8 && f.ss_y == 1 { 2 } else { 0 };
            if src_left - sx < self.col_start as isize * 4 || src_top - sy < self.row_start as isize * 4 {
                return false;
            }
        }
        if src_top < self.row_start as isize * 4
            || src_left < self.col_start as isize * 4
            || src_bottom > self.row_end as isize * 4
            || src_right > self.col_end as isize * 4
        {
            return false;
        }
        let sb_size = if f.sb128 { 128isize } else { 64 };
        let sb_shift = if f.sb128 { 7 } else { 6 };
        let active_sb_row = (b.mi_row as isize * 4) >> sb_shift;
        let active_sb64_col = (b.mi_col as isize * 4) >> 6;
        let src_sb_row = (src_bottom - 1) >> sb_shift;
        let src_sb64_col = (src_right - 1) >> 6;
        let total_sb64_per_row = ((self.col_end as isize - self.col_start as isize - 1) >> 4) + 1;
        let active_sb64 = active_sb_row * total_sb64_per_row + active_sb64_col;
        let src_sb64 = src_sb_row * total_sb64_per_row + src_sb64_col;
        if src_sb64 >= active_sb64 - 4 {
            return false;
        }
        let gradient = 1 + 4 + (sb_size > 64) as isize;
        let wf_offset = gradient * (active_sb_row - src_sb_row);
        src_sb_row <= active_sb_row && src_sb64_col < active_sb64_col - 4 + wf_offset
    }

    fn read_interintra_mode(&mut self, compound: bool) {
        let b = &self.b;
        if !b.skip_mode && self.f.seq.interintra && !compound && b.size >= BLOCK_8X8 && b.size <= BLOCK_32X32 {
            let ctx = SIZE_GROUP[b.size as usize] as usize - 1;
            self.b.interintra = self.ms.symbol(&mut self.cdf.inter_intra[ctx]) == 1;
            if self.b.interintra {
                self.b.interintra_mode = self.ms.symbol(&mut self.cdf.inter_intra_mode[ctx]) as u8;
                self.b.ref_frame[1] = INTRA_FRAME;
                self.b.angle_delta_y = 0;
                self.b.angle_delta_uv = 0;
                self.b.use_filter_intra = false;
                let size = self.b.size as usize;
                self.b.wedge_interintra = self.ms.symbol(&mut self.cdf.wedge_inter_intra[size]) == 1;
                if self.b.wedge_interintra {
                    self.b.wedge_index = self.ms.symbol(&mut self.cdf.wedge_index[size]) as u8;
                    self.b.wedge_sign = 0;
                }
            }
        } else {
            self.b.interintra = false;
        }
    }

    fn read_motion_mode(&mut self, compound: bool) {
        let f = self.f;
        self.b.motion_mode = SIMPLE;
        let b = &self.b;
        if b.skip_mode || !f.h.motion_switchable || block_w(b.size).min(block_h(b.size)) < 8 {
            return;
        }
        if !f.h.integer_mv
            && (b.y_mode == GLOBALMV || b.y_mode == GLOBAL_GLOBALMV)
            && f.h.gm_type[b.ref_frame[0] as usize] > TRANSLATION
        {
            return;
        }
        if compound || b.ref_frame[1] == INTRA_FRAME || !self.has_overlappable_candidates() {
            return;
        }
        self.find_warp_samples();
        let size = self.b.size as usize;
        let scaled = f.scaled[self.b.ref_frame[0] as usize];
        if f.h.integer_mv || self.rec.stack.num_samples == 0 || !f.h.warped_motion || scaled {
            self.b.motion_mode = if self.ms.symbol(&mut self.cdf.use_obmc[size]) == 1 { OBMC } else { SIMPLE };
        } else {
            self.b.motion_mode = self.ms.symbol(&mut self.cdf.motion_mode[size]) as u8;
        }
    }

    fn read_compound_type(&mut self, compound: bool) {
        let f = self.f;
        self.b.comp_group_idx = 0;
        self.b.compound_idx = 1;
        if self.b.skip_mode {
            self.b.compound_type = COMPOUND_AVERAGE;
            return;
        }
        if compound {
            let size = self.b.size as usize;
            let n = WEDGE_BITS[size];
            if f.seq.masked_compound {
                let ctx = self.comp_group_idx_ctx();
                self.b.comp_group_idx = self.ms.symbol(&mut self.cdf.comp_group_idx[ctx]) as u8;
            }
            if self.b.comp_group_idx == 0 {
                if f.seq.jnt_comp {
                    let ctx = self.compound_idx_ctx();
                    self.b.compound_idx = self.ms.symbol(&mut self.cdf.compound_idx[ctx]) as u8;
                    self.b.compound_type = if self.b.compound_idx == 1 { COMPOUND_AVERAGE } else { COMPOUND_DISTANCE };
                } else {
                    self.b.compound_type = COMPOUND_AVERAGE;
                }
            } else if n == 0 {
                self.b.compound_type = COMPOUND_DIFFWTD;
            } else {
                self.b.compound_type = self.ms.symbol(&mut self.cdf.compound_type[size]) as u8;
            }
            if self.b.compound_type == COMPOUND_WEDGE {
                self.b.wedge_index = self.ms.symbol(&mut self.cdf.wedge_index[size]) as u8;
                self.b.wedge_sign = self.ms.literal(1) as u8;
            } else if self.b.compound_type == COMPOUND_DIFFWTD {
                self.b.mask_type = self.ms.literal(1) as u8;
            }
        } else if self.b.interintra {
            self.b.compound_type = if self.b.wedge_interintra { COMPOUND_WEDGE } else { COMPOUND_INTRA };
        } else {
            self.b.compound_type = COMPOUND_AVERAGE;
        }
    }

    fn comp_group_idx_ctx(&self) -> usize {
        let b = &self.b;
        let mut ctx = 0;
        if b.avail_u {
            if !b.above_single {
                ctx += self.info(b.mi_row - 1, b.mi_col).comp_group_idx as usize;
            } else if b.above_ref[0] == ALTREF_FRAME {
                ctx += 3;
            }
        }
        if b.avail_l {
            if !b.left_single {
                ctx += self.info(b.mi_row, b.mi_col - 1).comp_group_idx as usize;
            } else if b.left_ref[0] == ALTREF_FRAME {
                ctx += 3;
            }
        }
        ctx.min(5)
    }

    fn compound_idx_ctx(&self) -> usize {
        let f = self.f;
        let b = &self.b;
        let fwd = f.relative(f.order_hints[b.ref_frame[0] as usize], f.h.order_hint).abs();
        let bck = f.relative(f.order_hints[b.ref_frame[1] as usize], f.h.order_hint).abs();
        let mut ctx = if fwd == bck { 3 } else { 0 };
        if b.avail_u {
            if !b.above_single {
                ctx += self.info(b.mi_row - 1, b.mi_col).compound_idx as usize;
            } else if b.above_ref[0] == ALTREF_FRAME {
                ctx += 1;
            }
        }
        if b.avail_l {
            if !b.left_single {
                ctx += self.info(b.mi_row, b.mi_col - 1).compound_idx as usize;
            } else if b.left_ref[0] == ALTREF_FRAME {
                ctx += 1;
            }
        }
        ctx
    }
}

// Palettes.
impl<P: Pixel> Tile<'_, '_, P> {
    fn palette_cache(&self, plane: usize, cache: &mut [u16; 16]) -> usize {
        let b = &self.b;
        let above_n = if !(b.mi_row * 4).is_multiple_of(64) && b.avail_u {
            self.info(b.mi_row - 1, b.mi_col).palette_size[plane] as usize
        } else {
            0
        };
        let left_n = if b.avail_l { self.info(b.mi_row, b.mi_col - 1).palette_size[plane] as usize } else { 0 };
        let above = &self.above_palette[plane][b.mi_col][..above_n.min(8)];
        let left = &self.left_palette[plane][b.mi_row][..left_n.min(8)];
        let (mut ai, mut li, mut n) = (0, 0, 0);
        let mut push = |v: u16, n: &mut usize| {
            if *n == 0 || v != cache[*n - 1] {
                cache[*n] = v;
                *n += 1;
            }
        };
        while ai < above.len() && li < left.len() {
            let (a, l) = (above[ai], left[li]);
            if l < a {
                push(l, &mut n);
                li += 1;
            } else {
                push(a, &mut n);
                ai += 1;
                if l == a {
                    li += 1;
                }
            }
        }
        for &v in &above[ai..] {
            push(v, &mut n);
        }
        for &v in &left[li..] {
            push(v, &mut n);
        }
        n
    }

    /// Reads a palette's colours after the cache bits: `delta_plus` is 1 for
    /// luma, whose deltas are coded minus one, and 0 for U.
    fn palette_colors(&mut self, plane: usize, size: usize, delta_plus: u32) -> [u16; 8] {
        let bd = self.f.bit_depth;
        let mut cache = [0u16; 16];
        let cache_n = self.palette_cache(plane, &mut cache);
        let mut colors = [0u16; 8];
        let mut idx = 0;
        let mut i = 0;
        while i < cache_n && idx < size {
            if self.ms.literal(1) == 1 {
                colors[idx] = cache[i];
                idx += 1;
            }
            i += 1;
        }
        if idx < size {
            colors[idx] = self.ms.literal(bd) as u16;
            idx += 1;
        }
        let mut bits = 0;
        if idx < size {
            bits = bd - 3 + self.ms.literal(2);
        }
        let max = (1i32 << bd) - 1;
        while idx < size {
            let delta = self.ms.literal(bits) as i32 + delta_plus as i32;
            let v = (colors[idx - 1] as i32 + delta).min(max);
            colors[idx] = v as u16;
            let range = (1i32 << bd) - v - delta_plus as i32;
            bits = bits.min(ceil_log2(range.max(0) as u32));
            idx += 1;
        }
        // The cached colours and the coded ones are each ascending.
        colors[..size].sort_unstable();
        colors
    }

    fn palette_mode_info(&mut self) {
        let size = self.b.size as usize;
        let bsize_ctx = (MI_W_LOG2[size] + MI_H_LOG2[size]) as usize - 2;
        if self.b.y_mode == DC_PRED {
            let b = &self.b;
            let mut ctx = 0;
            if b.avail_u && self.info(b.mi_row - 1, b.mi_col).palette_size[0] > 0 {
                ctx += 1;
            }
            if b.avail_l && self.info(b.mi_row, b.mi_col - 1).palette_size[0] > 0 {
                ctx += 1;
            }
            if self.ms.symbol(&mut self.cdf.palette_y_mode[bsize_ctx][ctx]) == 1 {
                let n = self.ms.symbol(&mut self.cdf.palette_y_size[bsize_ctx]) + 2;
                self.b.palette_size_y = n as u8;
                self.b.palette_y = self.palette_colors(0, n, 1);
            }
        }
        if self.b.has_chroma && self.b.uv_mode == DC_PRED {
            let ctx = (self.b.palette_size_y > 0) as usize;
            if self.ms.symbol(&mut self.cdf.palette_uv_mode[ctx]) == 1 {
                let n = self.ms.symbol(&mut self.cdf.palette_uv_size[bsize_ctx]) + 2;
                self.b.palette_size_uv = n as u8;
                self.b.palette_u = self.palette_colors(1, n, 0);
                let bd = self.f.bit_depth;
                let mut v = [0u16; 8];
                if self.ms.literal(1) == 1 {
                    let max = 1i32 << bd;
                    let bits = bd - 4 + self.ms.literal(2);
                    v[0] = self.ms.literal(bd) as u16;
                    for idx in 1..n {
                        let mut delta = self.ms.literal(bits) as i32;
                        if delta != 0 && self.ms.literal(1) == 1 {
                            delta = -delta;
                        }
                        let mut val = v[idx - 1] as i32 + delta;
                        if val < 0 {
                            val += max;
                        }
                        if val >= max {
                            val -= max;
                        }
                        v[idx] = val.clamp(0, max - 1) as u16;
                    }
                } else {
                    for c in &mut v[..n] {
                        *c = self.ms.literal(bd) as u16;
                    }
                }
                self.b.palette_v = v;
            }
        }
    }

    fn palette_tokens(&mut self) {
        let f = self.f;
        let b = &self.b;
        let bh = block_h(b.size);
        let bw = block_w(b.size);
        let on_h = bh.min((f.mi_rows - b.mi_row) * 4);
        let on_w = bw.min((f.mi_cols - b.mi_col) * 4);
        let (ny, nuv) = (b.palette_size_y as usize, b.palette_size_uv as usize);
        if ny > 0 {
            let mut map = std::mem::replace(&mut self.color_map_y, Box::new([0; 64 * 64]));
            self.color_map(&mut map, ny, bw, bh, on_w, on_h, false);
            self.color_map_y = map;
        }
        if nuv > 0 {
            let (mut bw, mut bh) = (bw >> f.ss_x, bh >> f.ss_y);
            let (mut on_w, mut on_h) = (on_w >> f.ss_x, on_h >> f.ss_y);
            if bw < 4 {
                bw += 2;
                on_w += 2;
            }
            if bh < 4 {
                bh += 2;
                on_h += 2;
            }
            let mut map = std::mem::replace(&mut self.color_map_uv, Box::new([0; 64 * 64]));
            self.color_map(&mut map, nuv, bw, bh, on_w, on_h, true);
            self.color_map_uv = map;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn color_map(&mut self, map: &mut [u8; 64 * 64], n: usize, bw: usize, bh: usize, on_w: usize, on_h: usize, uv: bool) {
        const S: usize = 64;
        map[0] = self.ms.ns(n as u32) as u8;
        for i in 1..on_h + on_w - 1 {
            let hi = i.min(on_w - 1);
            let lo = (i + 1).saturating_sub(on_h);
            for j in (lo..=hi).rev() {
                let (r, c) = (i - j, j);
                // get_palette_color_context
                let mut scores = [0u32; 8];
                let mut order = [0u8, 1, 2, 3, 4, 5, 6, 7];
                if c > 0 {
                    scores[map[r * S + c - 1] as usize] += 2;
                }
                if r > 0 && c > 0 {
                    scores[map[(r - 1) * S + c - 1] as usize] += 1;
                }
                if r > 0 {
                    scores[map[(r - 1) * S + c] as usize] += 2;
                }
                for i in 0..3 {
                    let mut max_score = scores[i];
                    let mut max_idx = i;
                    for j in i + 1..n {
                        if scores[j] > max_score {
                            max_score = scores[j];
                            max_idx = j;
                        }
                    }
                    if max_idx != i {
                        let max_score = scores[max_idx];
                        let max_order = order[max_idx];
                        for k in (i + 1..=max_idx).rev() {
                            scores[k] = scores[k - 1];
                            order[k] = order[k - 1];
                        }
                        scores[i] = max_score;
                        order[i] = max_order;
                    }
                }
                let hash = scores[0] + scores[1] * 2 + scores[2] * 2;
                let ctx = PALETTE_COLOR_CONTEXT[hash as usize] as usize;
                let cdf: &mut [u16] = match (uv, n) {
                    (false, 2) => &mut self.cdf.palette_size_2_y_color[ctx],
                    (false, 3) => &mut self.cdf.palette_size_3_y_color[ctx],
                    (false, 4) => &mut self.cdf.palette_size_4_y_color[ctx],
                    (false, 5) => &mut self.cdf.palette_size_5_y_color[ctx],
                    (false, 6) => &mut self.cdf.palette_size_6_y_color[ctx],
                    (false, 7) => &mut self.cdf.palette_size_7_y_color[ctx],
                    (false, _) => &mut self.cdf.palette_size_8_y_color[ctx],
                    (true, 2) => &mut self.cdf.palette_size_2_uv_color[ctx],
                    (true, 3) => &mut self.cdf.palette_size_3_uv_color[ctx],
                    (true, 4) => &mut self.cdf.palette_size_4_uv_color[ctx],
                    (true, 5) => &mut self.cdf.palette_size_5_uv_color[ctx],
                    (true, 6) => &mut self.cdf.palette_size_6_uv_color[ctx],
                    (true, 7) => &mut self.cdf.palette_size_7_uv_color[ctx],
                    (true, _) => &mut self.cdf.palette_size_8_uv_color[ctx],
                };
                let idx = self.ms.symbol(cdf);
                map[r * S + c] = order[idx.min(7)];
            }
        }
        for i in 0..on_h {
            for j in on_w..bw {
                map[i * S + j] = map[i * S + on_w - 1];
            }
        }
        for i in on_h..bh {
            for j in 0..bw {
                map[i * S + j] = map[(on_h - 1) * S + j];
            }
        }
    }
}

// Prediction and reconstruction.
impl<P: Pixel> Tile<'_, '_, P> {
    fn compute_prediction(&mut self) -> Res {
        let f = self.f;
        let sb_mask = if f.sb128 { 31 } else { 15 };
        let sub_row = (self.b.mi_row & sb_mask) as isize;
        let sub_col = (self.b.mi_col & sb_mask) as isize;
        let planes = 1 + 2 * self.b.has_chroma as usize;
        if !self.b.is_inter {
            return Ok(());
        }
        for plane in 0..planes {
            let (sx, sy) = if plane > 0 { (f.ss_x, f.ss_y) } else { (0, 0) };
            let psize = plane_size(self.b.size, sx, sy);
            let num4w = NUM_4X4_W[psize as usize] as usize;
            let num4h = NUM_4X4_H[psize as usize] as usize;
            let log2w = 2 + MI_W_LOG2[psize as usize] as u32;
            let log2h = 2 + MI_H_LOG2[psize as usize] as u32;
            let base_x = (self.b.mi_col >> sx) * 4;
            let base_y = (self.b.mi_row >> sy) * 4;
            let mut cand_row = (self.b.mi_row >> sy) << sy;
            let mut cand_col = (self.b.mi_col >> sx) << sx;
            if self.b.ref_frame[1] == INTRA_FRAME {
                let mode = match self.b.interintra_mode {
                    II_DC_PRED => DC_PRED,
                    II_V_PRED => V_PRED,
                    II_H_PRED => H_PRED,
                    _ => SMOOTH_PRED,
                };
                let have_above_right = self.decoded(plane, (sub_row >> sy) - 1, (sub_col >> sx) + num4w as isize);
                let have_below_left = self.decoded(plane, (sub_row >> sy) + num4h as isize, (sub_col >> sx) - 1);
                let p = self.intra_params(
                    plane,
                    mode,
                    log2w,
                    log2h,
                    if plane == 0 { self.b.avail_l } else { self.b.avail_l_chroma },
                    if plane == 0 { self.b.avail_u } else { self.b.avail_u_chroma },
                    have_above_right,
                    have_below_left,
                );
                super::intra::predict(&f.cur[plane], base_x, base_y, &p);
            }
            let mut pred_w = block_w(self.b.size) >> sx;
            let mut pred_h = block_h(self.b.size) >> sy;
            let mut some_use_intra = false;
            for r in 0..num4h << sy {
                for c in 0..num4w << sx {
                    let (rr, cc) = (cand_row + r, cand_col + c);
                    if rr < f.mi_rows && cc < f.mi_cols && self.info(rr, cc).ref_frame[0] == INTRA_FRAME {
                        some_use_intra = true;
                    }
                }
            }
            if some_use_intra {
                pred_w = num4w * 4;
                pred_h = num4h * 4;
                cand_row = self.b.mi_row;
                cand_col = self.b.mi_col;
            }
            let mut r = 0;
            let mut y = 0;
            while y < num4h * 4 {
                let mut c = 0;
                let mut x = 0;
                while x < num4w * 4 {
                    self.predict_inter(plane, base_x + x, base_y + y, pred_w, pred_h, cand_row + r, cand_col + c)?;
                    x += pred_w;
                    c += 1;
                }
                y += pred_h;
                r += 1;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn intra_params(
        &self,
        plane: usize,
        mode: u8,
        log2w: u32,
        log2h: u32,
        have_left: bool,
        have_above: bool,
        have_above_right: bool,
        have_below_left: bool,
    ) -> super::intra::IntraParams {
        let f = self.f;
        let (sx, sy) = if plane > 0 { (f.ss_x, f.ss_y) } else { (0, 0) };
        super::intra::IntraParams {
            mode,
            log2w,
            log2h,
            have_left,
            have_above,
            have_above_right,
            have_below_left,
            max_x: ((f.mi_cols * 4) >> sx) - 1,
            max_y: ((f.mi_rows * 4) >> sy) - 1,
            angle_delta: if plane == 0 { self.b.angle_delta_y } else { self.b.angle_delta_uv } as i32,
            filter_intra: (plane == 0 && self.b.use_filter_intra).then_some(self.b.filter_intra_mode),
            enable_intra_edge_filter: f.seq.intra_edge_filter,
            filter_type: self.filter_type(plane),
            bit_depth: f.bit_depth,
        }
    }

    /// `get_filter_type`.
    fn filter_type(&self, plane: usize) -> bool {
        let f = self.f;
        let b = &self.b;
        let smooth = |r: usize, c: usize| {
            if r >= f.mi_rows || c >= f.mi_cols {
                return false;
            }
            let i = self.info(r, c);
            let mode = if plane == 0 {
                i.y_mode
            } else {
                if i.ref_frame[0] > INTRA_FRAME {
                    return false;
                }
                i.uv_mode
            };
            matches!(mode, SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED)
        };
        let mut above = false;
        let mut left = false;
        if if plane == 0 { b.avail_u } else { b.avail_u_chroma } {
            let mut r = b.mi_row as isize - 1;
            let mut c = b.mi_col;
            if plane > 0 {
                if f.ss_x == 1 && b.mi_col & 1 == 0 {
                    c += 1;
                }
                if f.ss_y == 1 && b.mi_row & 1 == 1 {
                    r -= 1;
                }
            }
            above = r >= 0 && smooth(r as usize, c);
        }
        if if plane == 0 { b.avail_l } else { b.avail_l_chroma } {
            let r = b.mi_row;
            let mut c = b.mi_col as isize - 1;
            let mut r2 = r;
            if plane > 0 {
                if f.ss_x == 1 && b.mi_col & 1 == 1 {
                    c -= 1;
                }
                if f.ss_y == 1 && b.mi_row & 1 == 0 {
                    r2 += 1;
                }
            }
            left = c >= 0 && smooth(r2, c as usize);
        }
        above || left
    }

    /// `get_tx_size`.
    fn plane_tx_size(&self, plane: usize, tx: u8) -> u8 {
        if plane == 0 {
            return tx;
        }
        let uv = MAX_TX_SIZE_RECT[plane_size(self.b.size, self.f.ss_x, self.f.ss_y) as usize];
        if tx_w(uv) == 64 || tx_h(uv) == 64 {
            if tx_w(uv) == 16 {
                return TX_16X32;
            }
            if tx_h(uv) == 16 {
                return TX_32X16;
            }
            return TX_32X32;
        }
        uv
    }

    fn residual(&mut self) -> Res {
        let f = self.f;
        let bw = block_w(self.b.size);
        let bh = block_h(self.b.size);
        let width_chunks = (bw >> 6).max(1);
        let height_chunks = (bh >> 6).max(1);
        let size_chunk = if width_chunks > 1 || height_chunks > 1 { BLOCK_64X64 } else { self.b.size };
        for chunk_y in 0..height_chunks {
            for chunk_x in 0..width_chunks {
                let row_chunk = self.b.mi_row + (chunk_y << 4);
                let col_chunk = self.b.mi_col + (chunk_x << 4);
                for plane in 0..1 + 2 * self.b.has_chroma as usize {
                    let tx = if self.b.lossless { TX_4X4 } else { self.plane_tx_size(plane, self.b.tx_size) };
                    let step_x = tx_w(tx) >> 2;
                    let step_y = tx_h(tx) >> 2;
                    let (sx, sy) = if plane > 0 { (f.ss_x, f.ss_y) } else { (0, 0) };
                    let psize = plane_size(size_chunk, sx, sy);
                    let num4w = NUM_4X4_W[psize as usize] as usize;
                    let num4h = NUM_4X4_H[psize as usize] as usize;
                    let base_x = (col_chunk >> sx) * 4;
                    let base_y = (row_chunk >> sy) * 4;
                    if self.b.is_inter && !self.b.lossless && plane == 0 {
                        self.transform_tree(base_x, base_y, num4w * 4, num4h * 4)?;
                    } else {
                        let base_x_block = (self.b.mi_col >> sx) * 4;
                        let base_y_block = (self.b.mi_row >> sy) * 4;
                        let mut y = 0;
                        while y < num4h {
                            let mut x = 0;
                            while x < num4w {
                                self.transform_block(
                                    plane,
                                    base_x_block,
                                    base_y_block,
                                    tx,
                                    x + ((chunk_x << 4) >> sx),
                                    y + ((chunk_y << 4) >> sy),
                                )?;
                                x += step_x;
                            }
                            y += step_y;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn transform_tree(&mut self, start_x: usize, start_y: usize, w: usize, h: usize) -> Res {
        let f = self.f;
        if start_x >= f.mi_cols * 4 || start_y >= f.mi_rows * 4 {
            return Ok(());
        }
        let (row, col) = (start_y >> 2, start_x >> 2);
        let luma_tx = f.inter_tx.get(row * f.mi_cols + col);
        if w <= tx_w(luma_tx) && h <= tx_h(luma_tx) {
            let tx = (0..TX_SIZES_ALL as u8).find(|&t| tx_w(t) == w && tx_h(t) == h).ok_or(Fail)?;
            self.transform_block(0, start_x, start_y, tx, 0, 0)
        } else if w > h {
            self.transform_tree(start_x, start_y, w / 2, h)?;
            self.transform_tree(start_x + w / 2, start_y, w / 2, h)
        } else if w < h {
            self.transform_tree(start_x, start_y, w, h / 2)?;
            self.transform_tree(start_x, start_y + h / 2, w, h / 2)
        } else {
            self.transform_tree(start_x, start_y, w / 2, h / 2)?;
            self.transform_tree(start_x + w / 2, start_y, w / 2, h / 2)?;
            self.transform_tree(start_x, start_y + h / 2, w / 2, h / 2)?;
            self.transform_tree(start_x + w / 2, start_y + h / 2, w / 2, h / 2)
        }
    }

    fn transform_block(&mut self, plane: usize, base_x: usize, base_y: usize, tx: u8, x: usize, y: usize) -> Res {
        let f = self.f;
        let start_x = base_x + 4 * x;
        let start_y = base_y + 4 * y;
        let (sx, sy) = if plane > 0 { (f.ss_x, f.ss_y) } else { (0, 0) };
        let row = (start_y << sy) >> 2;
        let col = (start_x << sx) >> 2;
        let sb_mask = if f.sb128 { 31 } else { 15 };
        let sub_row = (row & sb_mask) as isize;
        let sub_col = (col & sb_mask) as isize;
        let step_x = tx_w(tx) >> 2;
        let step_y = tx_h(tx) >> 2;
        let max_x = (f.mi_cols * 4) >> sx;
        let max_y = (f.mi_rows * 4) >> sy;
        if start_x >= max_x || start_y >= max_y {
            return Ok(());
        }
        if !self.b.is_inter {
            let palette = if plane == 0 { self.b.palette_size_y } else { self.b.palette_size_uv };
            if palette > 0 {
                self.predict_palette(plane, start_x, start_y, x, y, tx);
            } else {
                let cfl = plane > 0 && self.b.uv_mode == UV_CFL_PRED;
                let mode = if plane == 0 {
                    self.b.y_mode
                } else if cfl {
                    DC_PRED
                } else {
                    self.b.uv_mode
                };
                let have_left = (if plane == 0 { self.b.avail_l } else { self.b.avail_l_chroma }) || x > 0;
                let have_above = (if plane == 0 { self.b.avail_u } else { self.b.avail_u_chroma }) || y > 0;
                let have_above_right = self.decoded(plane, (sub_row >> sy) - 1, (sub_col >> sx) + step_x as isize);
                let have_below_left = self.decoded(plane, (sub_row >> sy) + step_y as isize, (sub_col >> sx) - 1);
                let p = self.intra_params(
                    plane,
                    mode,
                    TX_W_LOG2[tx as usize] as u32,
                    TX_H_LOG2[tx as usize] as u32,
                    have_left,
                    have_above,
                    have_above_right,
                    have_below_left,
                );
                super::intra::predict(&f.cur[plane], start_x, start_y, &p);
                if cfl {
                    let c = super::intra::CflParams {
                        start_x,
                        start_y,
                        log2w: TX_W_LOG2[tx as usize] as u32,
                        log2h: TX_H_LOG2[tx as usize] as u32,
                        sub_x: f.ss_x as u32,
                        sub_y: f.ss_y as u32,
                        max_luma_w: self.b.max_luma_w,
                        max_luma_h: self.b.max_luma_h,
                        alpha: if plane == 1 { self.b.cfl_alpha_u } else { self.b.cfl_alpha_v } as i32,
                        bit_depth: f.bit_depth,
                    };
                    if c.max_luma_w < 1 << f.ss_x || c.max_luma_h < 1 << f.ss_y {
                        return Err(Fail);
                    }
                    super::intra::cfl(&f.cur[plane], &f.cur[0], &c);
                }
            }
            if plane == 0 {
                self.b.max_luma_w = start_x + step_x * 4;
                self.b.max_luma_h = start_y + step_y * 4;
            }
        }
        if !self.b.skip {
            let (eob, tx_type) = self.read_coeffs(plane, start_x, start_y, tx)?;
            if eob > 0 {
                super::itx::reconstruct(
                    &f.cur[plane],
                    start_x,
                    start_y,
                    &mut self.coefs[..],
                    tx,
                    tx_type,
                    self.b.lossless,
                    f.bit_depth,
                    eob,
                );
            }
        }
        let lf_cols = f.lf_cols[plane];
        for i in 0..step_y {
            for j in 0..step_x {
                let (rr, cc) = ((row >> sy) + i, (col >> sx) + j);
                if rr < f.lf_rows[plane] && cc < lf_cols {
                    f.lf_tx[plane].set(rr * lf_cols + cc, tx);
                }
                let (by, bx) = (((sub_row >> sy) + i as isize + 1) as usize, ((sub_col >> sx) + j as isize + 1) as usize);
                if by < BD && bx < BD {
                    self.block_decoded[plane][by * BD + bx] = true;
                }
            }
        }
        Ok(())
    }

    fn predict_palette(&mut self, plane: usize, start_x: usize, start_y: usize, x: usize, y: usize, tx: u8) {
        let (w, h) = (tx_w(tx), tx_h(tx));
        let palette = match plane {
            0 => self.b.palette_y,
            1 => self.b.palette_u,
            _ => self.b.palette_v,
        };
        let map: &[u8; 64 * 64] = if plane == 0 { &self.color_map_y } else { &self.color_map_uv };
        let dst = &self.f.cur[plane];
        for i in 0..h {
            // SAFETY: The block is this thread's.
            let row = unsafe { dst.row_mut(start_x, start_y + i, w) };
            let m = &map[(y * 4 + i) * 64 + x * 4..][..w];
            for (o, &c) in row.iter_mut().zip(m) {
                *o = P::new(palette[c as usize & 7] as i32);
            }
        }
    }

    /// `get_qindex( 0, segment_id )`.
    pub fn qindex(&self) -> i32 {
        let f = self.f;
        let seg = self.b.segment_id as usize;
        if f.seg_enabled && f.seg_features[seg] & 1 == 1 {
            let data = f.seg_data[seg][SEG_LVL_ALT_Q] as i32;
            let q = if f.h.delta_q_present { self.current_q + data } else { f.h.base_q as i32 + data };
            return q.clamp(0, 255);
        }
        if f.h.delta_q_present { self.current_q } else { f.h.base_q as i32 }
    }
}
