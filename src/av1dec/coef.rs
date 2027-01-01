//! The coefficients of a transform block: the `coeffs( )` syntax
//! (specification section 5.11.39) with the transform type it reads, the
//! CDF contexts of its symbols (section 8.3.2), and the dequantization that
//! starts the reconstruct process (section 7.12.3, step 1).

#![allow(dead_code)]

use super::cdf::Cdfs;
use super::common::*;
use super::msac::Msac;
use super::tables::*;

/// `TX_CLASS_2D`, `TX_CLASS_HORIZ`, `TX_CLASS_VERT`.
pub(crate) const TX_CLASS_2D: u8 = 0;
pub(crate) const TX_CLASS_HORIZ: u8 = 1;
pub(crate) const TX_CLASS_VERT: u8 = 2;

/// Transform sets, as `get_tx_set` numbers them.
pub(crate) const TX_SET_DCTONLY: u8 = 0;
pub(crate) const TX_SET_INTRA_1: u8 = 1;
pub(crate) const TX_SET_INTRA_2: u8 = 2;
pub(crate) const TX_SET_INTER_1: u8 = 1;
pub(crate) const TX_SET_INTER_2: u8 = 2;
pub(crate) const TX_SET_INTER_3: u8 = 3;

/// What `coeffs( )` reads of the block and the frame. Values are in the
/// ranges the specification gives them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CoefBlock {
    /// `plane`: 0 for Y, 1 for U, 2 for V.
    pub plane: usize,
    /// `x4`, `y4`: `startX >> 2`, `startY >> 2`, the transform block's
    /// position in 4x4 units of the plane, from the top left of the frame.
    pub x4: u32,
    pub y4: u32,
    /// `txSz`.
    pub tx_size: u8,
    /// `MiSize`.
    pub mi_size: u8,
    /// `MiRow`, `MiCol`: the block's position in 4x4 luma units.
    pub mi_row: u32,
    pub mi_col: u32,
    /// `MiRows`, `MiCols`.
    pub mi_rows: u32,
    pub mi_cols: u32,
    /// `subsampling_x`, `subsampling_y`.
    pub subsampling_x: u32,
    pub subsampling_y: u32,
    /// `is_inter`.
    pub is_inter: bool,
    /// `YMode` (an intra mode when `is_inter` is 0).
    pub y_mode: u8,
    /// `UVMode`, used for chroma of intra blocks (0..=`UV_CFL_PRED`).
    pub uv_mode: u8,
    /// `use_filter_intra` and `filter_intra_mode`.
    pub use_filter_intra: bool,
    pub filter_intra_mode: u8,
    /// `reduced_tx_set`.
    pub reduced_tx_set: bool,
    /// The quantizer index `transform_type` tests: `get_qindex( 1,
    /// segment_id )` when `segmentation_enabled`, else `base_q_idx`.
    pub tx_type_qindex: i32,
    /// `Lossless`: `LosslessArray[ segment_id ]`.
    pub lossless: bool,
    /// `get_dc_quant( plane )` and `get_ac_quant( plane )`.
    pub dc_quant: i32,
    pub ac_quant: i32,
    /// `SegQMLevel[ plane ][ segment_id ]` when `using_qmatrix` is 1, else
    /// 15 (no quantizer matrix).
    pub qm_level: u8,
    /// `BitDepth`.
    pub bit_depth: u32,
}

/// The context arrays `coeffs( )` reads and updates, for the plane of the
/// block, in 4x4 units of that plane. Element `i` of the above arrays is
/// column `above_x0 + i` of the frame, element `i` of the left arrays is
/// row `left_y0 + i`, so the arrays can cover a tile (above) and a
/// superblock (left) only. They must reach the right and bottom edges of
/// every transform block they are used with: `x4 - above_x0 + w4 <=
/// above_level.len()` and `y4 - left_y0 + h4 <= left_level.len()`, the same
/// for the Dc arrays.
pub(crate) struct CoefCtx<'a> {
    /// `AboveLevelContext[ plane ]` and `AboveDcContext[ plane ]`.
    pub above_level: &'a mut [u8],
    pub above_dc: &'a mut [u8],
    /// `LeftLevelContext[ plane ]` and `LeftDcContext[ plane ]`.
    pub left_level: &'a mut [u8],
    pub left_dc: &'a mut [u8],
    pub above_x0: u32,
    pub left_y0: u32,
    /// `TxTypes` of the 64x64 luma area holding the block:
    /// `TxTypes[ row ][ col ]` (4x4 luma units) is
    /// `tx_types[ (row & 15) * 16 + (col & 15) ]`.
    /// Luma transform blocks write it, chroma transform blocks of inter
    /// blocks read what the luma of the same block wrote (the specification
    /// reads no other entries), so one map per thread is enough.
    pub tx_types: &'a mut [u8; 256],
    /// Scratch for the levels of a block, at least `LEVELS` long.
    pub levels: &'a mut [u8],
}

/// What `coeffs( )` found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CoefResult {
    /// `eob`: 0 when every coefficient is zero (no reconstruction).
    pub eob: usize,
    /// `PlaneTxType` (`DCT_DCT` when `eob` is 0).
    pub tx_type: u8,
    /// `culLevel` and `dcCategory`, as stored in the context arrays.
    pub cul_level: u8,
    pub dc_category: u8,
}

/// `get_tx_class( txType )`.
#[inline]
pub(crate) fn get_tx_class(tx_type: u8) -> u8 {
    match tx_type {
        V_DCT | V_ADST | V_FLIPADST => TX_CLASS_VERT,
        H_DCT | H_ADST | H_FLIPADST => TX_CLASS_HORIZ,
        _ => TX_CLASS_2D,
    }
}

/// `get_tx_set( txSz )`.
#[inline]
pub(crate) fn get_tx_set(tx_size: u8, is_inter: bool, reduced_tx_set: bool) -> u8 {
    let sqr = TX_SIZE_SQR[tx_size as usize];
    let sqr_up = TX_SIZE_SQR_UP[tx_size as usize];
    if sqr_up > TX_32X32 {
        return TX_SET_DCTONLY;
    }
    if is_inter {
        if reduced_tx_set || sqr_up == TX_32X32 {
            TX_SET_INTER_3
        } else if sqr == TX_16X16 {
            TX_SET_INTER_2
        } else {
            TX_SET_INTER_1
        }
    } else if sqr_up == TX_32X32 {
        TX_SET_DCTONLY
    } else if reduced_tx_set || sqr == TX_16X16 {
        TX_SET_INTRA_2
    } else {
        TX_SET_INTRA_1
    }
}

/// `is_tx_type_in_set( txSet, txType )`.
#[inline]
fn is_tx_type_in_set(tx_set: u8, tx_type: u8, is_inter: bool) -> bool {
    let row = if is_inter { &TX_TYPE_IN_SET_INTER[tx_set as usize] } else { &TX_TYPE_IN_SET_INTRA[tx_set as usize] };
    row[tx_type as usize & 15] != 0
}

/// `compute_tx_type( plane, txSz, x4, y4 )` of the block, with `TxTypes`
/// as [`CoefCtx::tx_types`] keeps it.
pub(crate) fn compute_tx_type(b: &CoefBlock, tx_types: &[u8; 256]) -> u8 {
    let sqr_up = TX_SIZE_SQR_UP[b.tx_size as usize];
    if b.lossless || sqr_up > TX_32X32 {
        return DCT_DCT;
    }
    let tx_set = get_tx_set(b.tx_size, b.is_inter, b.reduced_tx_set);
    if b.plane == 0 {
        return tx_types[((b.y4 & 15) * 16 + (b.x4 & 15)) as usize];
    }
    let tx_type = if b.is_inter {
        let x4 = b.mi_col.max(b.x4 << b.subsampling_x);
        let y4 = b.mi_row.max(b.y4 << b.subsampling_y);
        tx_types[((y4 & 15) * 16 + (x4 & 15)) as usize]
    } else {
        MODE_TO_TXFM[b.uv_mode as usize]
    };
    if is_tx_type_in_set(tx_set, tx_type, b.is_inter) { tx_type } else { DCT_DCT }
}

/// `get_scan( txSz )` for `PlaneTxType` `tx_type`. Row and column scans
/// exist for the sizes up to 16x16 only, the sizes whose transform sets
/// have one-dimensional types; other sizes get their default scan.
pub(crate) fn get_scan(tx_size: u8, tx_type: u8) -> &'static [u16] {
    if tx_size == TX_16X64 {
        return &DEFAULT_SCAN_16X32;
    }
    if tx_size == TX_64X16 {
        return &DEFAULT_SCAN_32X16;
    }
    if TX_SIZE_SQR_UP[tx_size as usize] == TX_64X64 {
        return &DEFAULT_SCAN_32X32;
    }
    let mrow: Option<&'static [u16]> = match tx_size {
        TX_4X4 => Some(&MROW_SCAN_4X4),
        TX_4X8 => Some(&MROW_SCAN_4X8),
        TX_8X4 => Some(&MROW_SCAN_8X4),
        TX_8X8 => Some(&MROW_SCAN_8X8),
        TX_8X16 => Some(&MROW_SCAN_8X16),
        TX_16X8 => Some(&MROW_SCAN_16X8),
        TX_16X16 => Some(&MROW_SCAN_16X16),
        TX_4X16 => Some(&MROW_SCAN_4X16),
        TX_16X4 => Some(&MROW_SCAN_16X4),
        _ => None,
    };
    let mcol: Option<&'static [u16]> = match tx_size {
        TX_4X4 => Some(&MCOL_SCAN_4X4),
        TX_4X8 => Some(&MCOL_SCAN_4X8),
        TX_8X4 => Some(&MCOL_SCAN_8X4),
        TX_8X8 => Some(&MCOL_SCAN_8X8),
        TX_8X16 => Some(&MCOL_SCAN_8X16),
        TX_16X8 => Some(&MCOL_SCAN_16X8),
        TX_16X16 => Some(&MCOL_SCAN_16X16),
        TX_4X16 => Some(&MCOL_SCAN_4X16),
        TX_16X4 => Some(&MCOL_SCAN_16X4),
        _ => None,
    };
    let default: &'static [u16] = match tx_size {
        TX_4X4 => &DEFAULT_SCAN_4X4,
        TX_4X8 => &DEFAULT_SCAN_4X8,
        TX_8X4 => &DEFAULT_SCAN_8X4,
        TX_8X8 => &DEFAULT_SCAN_8X8,
        TX_8X16 => &DEFAULT_SCAN_8X16,
        TX_16X8 => &DEFAULT_SCAN_16X8,
        TX_16X16 => &DEFAULT_SCAN_16X16,
        TX_16X32 => &DEFAULT_SCAN_16X32,
        TX_32X16 => &DEFAULT_SCAN_32X16,
        TX_4X16 => &DEFAULT_SCAN_4X16,
        TX_16X4 => &DEFAULT_SCAN_16X4,
        TX_8X32 => &DEFAULT_SCAN_8X32,
        TX_32X8 => &DEFAULT_SCAN_32X8,
        _ => &DEFAULT_SCAN_32X32,
    };
    match tx_type {
        V_DCT | V_ADST | V_FLIPADST => mrow.unwrap_or(default),
        H_DCT | H_ADST | H_FLIPADST => mcol.unwrap_or(default),
        _ => default,
    }
}

/// `transform_type( x4, y4, txSz )` of a luma transform block: reads the
/// type (or takes `DCT_DCT`) and stores it in `TxTypes`.
fn transform_type(ms: &mut Msac, cdfs: &mut Cdfs, b: &CoefBlock, tx_types: &mut [u8; 256]) -> u8 {
    let set = get_tx_set(b.tx_size, b.is_inter, b.reduced_tx_set);
    let sqr = TX_SIZE_SQR[b.tx_size as usize] as usize;
    let tx_type = if set > 0 && b.tx_type_qindex > 0 {
        if b.is_inter {
            match set {
                TX_SET_INTER_1 => TX_TYPE_INTER_INV_SET1[ms.symbol(&mut cdfs.inter_tx_type_set1[sqr])],
                TX_SET_INTER_2 => TX_TYPE_INTER_INV_SET2[ms.symbol(&mut cdfs.inter_tx_type_set2)],
                _ => TX_TYPE_INTER_INV_SET3[ms.symbol(&mut cdfs.inter_tx_type_set3[sqr])],
            }
        } else {
            let intra_dir = if b.use_filter_intra {
                FILTER_INTRA_MODE_TO_INTRA_DIR[b.filter_intra_mode as usize]
            } else {
                b.y_mode
            } as usize;
            if set == TX_SET_INTRA_1 {
                TX_TYPE_INTRA_INV_SET1[ms.symbol(&mut cdfs.intra_tx_type_set1[sqr][intra_dir])]
            } else {
                TX_TYPE_INTRA_INV_SET2[ms.symbol(&mut cdfs.intra_tx_type_set2[sqr][intra_dir])]
            }
        }
    } else {
        DCT_DCT
    };
    fill_tx_types(tx_types, b, tx_type);
    tx_type
}

/// Sets `TxTypes` over a luma transform block.
#[inline]
pub(crate) fn fill_tx_types(tx_types: &mut [u8; 256], b: &CoefBlock, tx_type: u8) {
    let w4 = (tx_w(b.tx_size) >> 2).min(16);
    let h4 = (tx_h(b.tx_size) >> 2).min(16);
    let x = (b.x4 & 15) as usize;
    let y = (b.y4 & 15) as usize;
    for j in 0..h4 {
        let row = ((y + j) & 15) * 16;
        for i in 0..w4 {
            tx_types[row + ((x + i) & 15)] = tx_type;
        }
    }
}

/// Context of `all_zero`.
pub(crate) fn all_zero_ctx(b: &CoefBlock, ctx: &CoefCtx, w4: u32, h4: u32) -> usize {
    let (ssx, ssy) = if b.plane > 0 { (b.subsampling_x, b.subsampling_y) } else { (0, 0) };
    let max_x4 = b.mi_cols >> ssx;
    let max_y4 = b.mi_rows >> ssy;
    let w = tx_w(b.tx_size);
    let h = tx_h(b.tx_size);
    let bsize = SUBSAMPLED_SIZE[b.mi_size as usize][ssx as usize][ssy as usize];
    // A conforming stream never gives an invalid size here.
    let (bw, bh) = if bsize == BLOCK_INVALID { (w, h) } else { (block_w(bsize), block_h(bsize)) };
    let xs = (b.x4 - ctx.above_x0) as usize;
    let ys = (b.y4 - ctx.left_y0) as usize;
    let nx = max_x4.saturating_sub(b.x4).min(w4) as usize;
    let ny = max_y4.saturating_sub(b.y4).min(h4) as usize;
    if b.plane == 0 {
        let top = ctx.above_level[xs..xs + nx].iter().copied().max().unwrap_or(0);
        let left = ctx.left_level[ys..ys + ny].iter().copied().max().unwrap_or(0);
        if bw == w && bh == h {
            0
        } else if top == 0 && left == 0 {
            1
        } else if top == 0 || left == 0 {
            2 + usize::from(top.max(left) > 3)
        } else if top.max(left) <= 3 {
            4
        } else if top.min(left) <= 3 {
            5
        } else {
            6
        }
    } else {
        let above = ctx.above_level[xs..xs + nx].iter().zip(&ctx.above_dc[xs..xs + nx]).any(|(&l, &d)| l | d != 0);
        let left = ctx.left_level[ys..ys + ny].iter().zip(&ctx.left_dc[ys..ys + ny]).any(|(&l, &d)| l | d != 0);
        7 + usize::from(above) + usize::from(left) + if bw * bh > w * h { 3 } else { 0 }
    }
}

/// Context of `dc_sign`.
pub(crate) fn dc_sign_ctx(b: &CoefBlock, ctx: &CoefCtx, w4: u32, h4: u32) -> usize {
    let (ssx, ssy) = if b.plane > 0 { (b.subsampling_x, b.subsampling_y) } else { (0, 0) };
    let max_x4 = b.mi_cols >> ssx;
    let max_y4 = b.mi_rows >> ssy;
    let xs = (b.x4 - ctx.above_x0) as usize;
    let ys = (b.y4 - ctx.left_y0) as usize;
    let nx = max_x4.saturating_sub(b.x4).min(w4) as usize;
    let ny = max_y4.saturating_sub(b.y4).min(h4) as usize;
    let mut dc_sign = 0i32;
    for &s in ctx.above_dc[xs..xs + nx].iter().chain(&ctx.left_dc[ys..ys + ny]) {
        dc_sign += i32::from(s == 2) - i32::from(s == 1);
    }
    match dc_sign.signum() {
        -1 => 1,
        1 => 2,
        _ => 0,
    }
}

/// Stride of the level map: 4 columns of zeros right of the block.
const PAD: usize = 4;
/// Length of `CoefCtx::levels`.
pub(crate) const LEVELS: usize = (32 + PAD) * (32 + PAD);

/// `coeffs( plane, startX, startY, txSz )`: reads the coefficients of a
/// transform block, updates the context arrays, and writes the dequantized
/// coefficients `Dequant[ i ][ j ]` (row i, column j) to
/// `coefs[ i * tw + j ]`, `tw` and `th` the width and height capped at 32.
/// `coefs` holds at least 1024 values and is all zero on entry; only
/// nonzero values are written. An `eob` of 0 leaves it zero.
pub(crate) fn coeffs(
    ms: &mut Msac,
    cdfs: &mut Cdfs,
    b: &CoefBlock,
    ctx: &mut CoefCtx,
    coefs: &mut [i32],
) -> CoefResult {
    let tx_size = b.tx_size;
    let txs = tx_size as usize;
    let w4 = (tx_w(tx_size) >> 2) as u32;
    let h4 = (tx_h(tx_size) >> 2) as u32;
    let tx_sz_ctx = (TX_SIZE_SQR[txs] as usize + TX_SIZE_SQR_UP[txs] as usize).div_ceil(2);
    let ptype = usize::from(b.plane > 0);

    let mut res = CoefResult { eob: 0, tx_type: DCT_DCT, cul_level: 0, dc_category: 0 };
    let zctx = all_zero_ctx(b, ctx, w4, h4);
    let all_zero = ms.symbol(&mut cdfs.txb_skip[tx_sz_ctx][zctx]) != 0;
    if all_zero {
        if b.plane == 0 {
            fill_tx_types(ctx.tx_types, b, DCT_DCT);
        }
    } else {
        if b.plane == 0 {
            transform_type(ms, cdfs, b, ctx.tx_types);
        }
        let tx_type = compute_tx_type(b, ctx.tx_types);
        res.tx_type = tx_type;
        let levels = std::mem::take(&mut ctx.levels);
        read_levels(ms, cdfs, b, ctx, levels, coefs, tx_type, tx_sz_ctx, ptype, w4, h4, &mut res);
        ctx.levels = levels;
    }

    let xs = (b.x4 - ctx.above_x0) as usize;
    let ys = (b.y4 - ctx.left_y0) as usize;
    ctx.above_level[xs..xs + w4 as usize].fill(res.cul_level);
    ctx.above_dc[xs..xs + w4 as usize].fill(res.dc_category);
    ctx.left_level[ys..ys + h4 as usize].fill(res.cul_level);
    ctx.left_dc[ys..ys + h4 as usize].fill(res.dc_category);
    res
}

/// The part of `coeffs( )` after `all_zero` is 0: eob, levels, signs,
/// Golomb codes, then dequantization.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn read_levels(
    ms: &mut Msac,
    cdfs: &mut Cdfs,
    b: &CoefBlock,
    ctx: &CoefCtx,
    levels: &mut [u8],
    coefs: &mut [i32],
    tx_type: u8,
    tx_sz_ctx: usize,
    ptype: usize,
    w4: u32,
    h4: u32,
    res: &mut CoefResult,
) {
    let tx_size = b.tx_size;
    let txs = tx_size as usize;
    let scan = get_scan(tx_size, tx_type);
    let tx_class = get_tx_class(tx_type);

    // Adjusted_Tx_Size: the size the levels are kept at.
    let bwl = TX_W_LOG2[txs].min(5) as usize;
    let bhl = TX_H_LOG2[txs].min(5) as usize;
    let tw = 1usize << bwl;
    let th = 1usize << bhl;
    let area = tw * th;
    let stride = tw + PAD;

    // eob.
    let eob_multisize = bwl + bhl - 4;
    let c1d = usize::from(tx_class != TX_CLASS_2D);
    let eob_pt = 1 + match eob_multisize {
        0 => ms.symbol(&mut cdfs.eob_pt_16[ptype][c1d]),
        1 => ms.symbol(&mut cdfs.eob_pt_32[ptype][c1d]),
        2 => ms.symbol(&mut cdfs.eob_pt_64[ptype][c1d]),
        3 => ms.symbol(&mut cdfs.eob_pt_128[ptype][c1d]),
        4 => ms.symbol(&mut cdfs.eob_pt_256[ptype][c1d]),
        5 => ms.symbol(&mut cdfs.eob_pt_512[ptype]),
        _ => ms.symbol(&mut cdfs.eob_pt_1024[ptype]),
    };
    let mut eob = if eob_pt < 2 { eob_pt } else { (1 << (eob_pt - 2)) + 1 };
    if eob_pt >= 3 {
        let eob_shift = eob_pt - 3;
        if ms.symbol(&mut cdfs.eob_extra[tx_sz_ctx][ptype][eob_pt - 3]) != 0 {
            eob += 1 << eob_shift;
        }
        for i in 1..eob_pt - 2 {
            let eob_shift = eob_pt - 2 - 1 - i;
            if ms.literal(1) != 0 {
                eob += 1 << eob_shift;
            }
        }
    }
    // The CDF sizes keep eob within the block; this only guards the scan.
    let eob = eob.min(area);

    // Levels, last to first in scan order, with zeros right of and below
    // the block for the contexts.
    let levels = &mut levels[..stride * (th + PAD)];
    levels.fill(0);
    let (base_off, br_off): ([usize; 5], [usize; 3]) = match tx_class {
        TX_CLASS_2D => ([1, stride, stride + 1, 2, 2 * stride], [1, stride, stride + 1]),
        TX_CLASS_HORIZ => ([1, stride, 2, 3, 4], [1, stride, 2]),
        _ => ([1, stride, 2 * stride, 3 * stride, 4 * stride], [1, stride, 2 * stride]),
    };
    let base_ctx_offset = &COEFF_BASE_CTX_OFFSET[txs];
    let coeff_br_cdfs = &mut cdfs.coeff_br[tx_sz_ctx.min(TX_32X32 as usize)][ptype];
    for c in (0..eob).rev() {
        let pos = scan[c] as usize;
        let row = pos >> bwl;
        let col = pos & (tw - 1);
        let li = pos + row * PAD;
        let mut level = if c == eob - 1 {
            let ectx = if c == 0 {
                0
            } else if c <= area / 8 {
                1
            } else if c <= area / 4 {
                2
            } else {
                3
            };
            ms.symbol(&mut cdfs.coeff_base_eob[tx_sz_ctx][ptype][ectx]) + 1
        } else {
            let mut mag = 0;
            for o in base_off {
                mag += levels[li + o].min(3) as usize;
            }
            let m = ((mag + 1) >> 1).min(4);
            let bctx = if tx_class == TX_CLASS_2D {
                if pos == 0 { 0 } else { m + base_ctx_offset[row.min(4)][col.min(4)] as usize }
            } else {
                let idx = if tx_class == TX_CLASS_VERT { row } else { col };
                m + COEFF_BASE_POS_CTX_OFFSET[idx.min(2)] as usize
            };
            ms.symbol(&mut cdfs.coeff_base[tx_sz_ctx][ptype][bctx])
        };
        if level > 2 {
            let mut mag = 0;
            for o in br_off {
                mag += levels[li + o] as usize;
            }
            let mag = ((mag + 1) >> 1).min(6);
            let brctx = if pos == 0 {
                mag
            } else {
                let near = match tx_class {
                    TX_CLASS_2D => row < 2 && col < 2,
                    TX_CLASS_HORIZ => col == 0,
                    _ => row == 0,
                };
                mag + if near { 7 } else { 14 }
            };
            let cdf = &mut coeff_br_cdfs[brctx];
            for _ in 0..4 {
                let br = ms.symbol(cdf);
                level += br;
                if br < 3 {
                    break;
                }
            }
        }
        levels[li] = level as u8;
    }

    // Signs, Golomb codes and dequantization, first to last.
    let dq_shift = match tx_size {
        TX_32X32 | TX_16X32 | TX_32X16 | TX_16X64 | TX_64X16 => 1,
        TX_64X64 | TX_32X64 | TX_64X32 => 2,
        _ => 0,
    };
    let use_qm = b.qm_level < 15 && tx_type < IDTX;
    let qm_w = if use_qm { qm(b.qm_level as usize, b.plane > 0, tx_size) } else { &[][..] };
    let max = 1u32 << (7 + b.bit_depth.min(12));
    let coefs = &mut coefs[..area];
    let mut cul_level = 0u32;
    for (c, &p) in scan[..eob].iter().enumerate() {
        let pos = p as usize;
        let row = pos >> bwl;
        let level = levels[pos + row * PAD];
        if level == 0 {
            continue;
        }
        let sign = if c == 0 {
            let sctx = dc_sign_ctx(b, ctx, w4, h4);
            ms.symbol(&mut cdfs.dc_sign[ptype][sctx]) != 0
        } else {
            ms.bool()
        };
        let mut q = u32::from(level);
        if q > 14 {
            let mut length = 0;
            loop {
                length += 1;
                // A conforming stream has at most 20 length bits.
                if ms.bool() || length == 20 {
                    break;
                }
            }
            let mut x = 1u32;
            for _ in 1..length {
                x = (x << 1) | u32::from(ms.bool());
            }
            q = x + 14;
        }
        if pos == 0 {
            res.dc_category = if sign { 1 } else { 2 };
        }
        q &= 0xFFFFF;
        cul_level += q;

        let step = if pos == 0 { b.dc_quant } else { b.ac_quant } as u32;
        let step = if use_qm { (step * u32::from(qm_w[pos]) + 16) >> 5 } else { step };
        let mag = (q.wrapping_mul(step) & 0xFFFFFF) >> dq_shift;
        coefs[pos] = if sign { -(mag.min(max) as i32) } else { mag.min(max - 1) as i32 };
    }
    res.cul_level = cul_level.min(63) as u8;
    res.eob = eob;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tx_sets() {
        assert_eq!(get_tx_set(TX_64X16, true, false), TX_SET_DCTONLY);
        assert_eq!(get_tx_set(TX_16X32, true, false), TX_SET_INTER_3);
        assert_eq!(get_tx_set(TX_16X16, true, false), TX_SET_INTER_2);
        assert_eq!(get_tx_set(TX_8X16, true, false), TX_SET_INTER_1);
        assert_eq!(get_tx_set(TX_8X16, true, true), TX_SET_INTER_3);
        assert_eq!(get_tx_set(TX_32X8, false, false), TX_SET_DCTONLY);
        assert_eq!(get_tx_set(TX_16X16, false, false), TX_SET_INTRA_2);
        assert_eq!(get_tx_set(TX_4X16, false, false), TX_SET_INTRA_1);
        assert_eq!(get_tx_set(TX_4X16, false, true), TX_SET_INTRA_2);
    }

    #[test]
    fn scans_cover_blocks() {
        for t in 0..TX_SIZES_ALL as u8 {
            let area = tx_w(t).min(32) * tx_h(t).min(32);
            for ty in 0..16 {
                assert_eq!(get_scan(t, ty).len(), area);
            }
        }
        assert_eq!(get_scan(TX_8X8, V_ADST), &MROW_SCAN_8X8[..]);
        assert_eq!(get_scan(TX_8X8, H_FLIPADST), &MCOL_SCAN_8X8[..]);
        assert_eq!(get_scan(TX_8X8, IDTX), &DEFAULT_SCAN_8X8[..]);
    }

    fn block(plane: usize, tx_size: u8, is_inter: bool, rng: &mut u64) -> CoefBlock {
        let mut r = || {
            *rng ^= *rng << 13;
            *rng ^= *rng >> 7;
            *rng ^= *rng << 17;
            *rng
        };
        CoefBlock {
            plane,
            x4: 16 + (r() % 4) as u32,
            y4: 16 + (r() % 4) as u32,
            tx_size,
            mi_size: BLOCK_64X64,
            mi_row: 32,
            mi_col: 32,
            mi_rows: 40 + (r() % 40) as u32,
            mi_cols: 40 + (r() % 40) as u32,
            subsampling_x: 1,
            subsampling_y: 1,
            is_inter,
            y_mode: (r() % 13) as u8,
            uv_mode: (r() % 14) as u8,
            use_filter_intra: r() % 3 == 0,
            filter_intra_mode: (r() % 5) as u8,
            reduced_tx_set: r() % 4 == 0,
            tx_type_qindex: (r() % 3) as i32,
            lossless: r() % 8 == 0,
            dc_quant: 4 + (r() % 30000) as i32,
            ac_quant: 4 + (r() % 30000) as i32,
            qm_level: (r() % 16) as u8,
            bit_depth: [8, 10, 12][(r() % 3) as usize],
        }
    }

    #[test]
    fn random_data_never_panics() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut data = vec![0u8; 4096];
        for (i, d) in data.iter_mut().enumerate() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            *d = if i % 512 < 480 { rng as u8 } else { 0xFF };
        }
        let mut coefs = vec![0i32; 1024];
        let mut above_level = vec![0u8; 64];
        let mut above_dc = vec![0u8; 64];
        let mut left_level = vec![0u8; 64];
        let mut left_dc = vec![0u8; 64];
        let mut tx_types = [0u8; 256];
        let mut nonzero = 0;
        for round in 0..8 {
            let mut cdfs = Cdfs::new([0, 40, 100, 200][round % 4]);
            let mut ms = Msac::new(&data[round * 300..], round % 3 == 2);
            for t in 0..TX_SIZES_ALL as u8 {
                for plane in 0..3 {
                    for is_inter in [false, true] {
                        for _ in 0..6 {
                            let b = block(plane, t, is_inter, &mut rng);
                            let mut ctx = CoefCtx {
                                above_level: &mut above_level,
                                above_dc: &mut above_dc,
                                left_level: &mut left_level,
                                left_dc: &mut left_dc,
                                above_x0: 8,
                                left_y0: 8,
                                tx_types: &mut tx_types,
                                levels: &mut [0; LEVELS],
                            };
                            let r = coeffs(&mut ms, &mut cdfs, &b, &mut ctx, &mut coefs);
                            let tw = tx_w(t).min(32);
                            let th = tx_h(t).min(32);
                            assert!(r.eob <= tw * th);
                            assert!(r.cul_level <= 63 && r.dc_category <= 2);
                            assert!(r.tx_type < 16);
                            if r.eob == 0 {
                                assert!(coefs.iter().all(|&c| c == 0));
                            } else {
                                nonzero += 1;
                                let max = 1i32 << (7 + b.bit_depth);
                                assert!(coefs[tw * th..].iter().all(|&c| c == 0));
                                assert!(coefs.iter().all(|&c| c >= -max && c < max));
                            }
                            for v in above_level.iter().chain(&left_level) {
                                assert!(*v <= 63);
                            }
                            for v in above_dc.iter().chain(&left_dc) {
                                assert!(*v <= 2);
                            }
                            assert!(tx_types.iter().all(|&t| t < 16));
                            coefs.fill(0);
                        }
                    }
                }
            }
        }
        assert!(nonzero > 100);
    }

    /// The specification's `coeffs( )`, written out as it reads, over
    /// frame-sized arrays.
    struct Ref {
        above_level: [Vec<u8>; 3],
        above_dc: [Vec<u8>; 3],
        left_level: [Vec<u8>; 3],
        left_dc: [Vec<u8>; 3],
        tx_types: Vec<Vec<u8>>,
        dequant: Vec<Vec<i32>>,
    }

    fn ref_get_tx_set(b: &CoefBlock) -> u8 {
        let tx_sz_sqr = TX_SIZE_SQR[b.tx_size as usize];
        let tx_sz_sqr_up = TX_SIZE_SQR_UP[b.tx_size as usize];
        if tx_sz_sqr_up > TX_32X32 {
            return 0;
        }
        if b.is_inter {
            if b.reduced_tx_set || tx_sz_sqr_up == TX_32X32 {
                3
            } else if tx_sz_sqr == TX_16X16 {
                2
            } else {
                1
            }
        } else if tx_sz_sqr_up == TX_32X32 {
            0
        } else if b.reduced_tx_set || tx_sz_sqr == TX_16X16 {
            2
        } else {
            1
        }
    }

    fn ref_compute_tx_type(r: &Ref, b: &CoefBlock, block_x: u32, block_y: u32) -> u8 {
        if b.lossless || TX_SIZE_SQR_UP[b.tx_size as usize] > TX_32X32 {
            return DCT_DCT;
        }
        let tx_set = ref_get_tx_set(b) as usize;
        let in_set = |t: u8| {
            if b.is_inter { TX_TYPE_IN_SET_INTER[tx_set][t as usize] } else { TX_TYPE_IN_SET_INTRA[tx_set][t as usize] }
        };
        if b.plane == 0 {
            return r.tx_types[block_y as usize][block_x as usize];
        }
        if b.is_inter {
            let x4 = b.mi_col.max(block_x << b.subsampling_x);
            let y4 = b.mi_row.max(block_y << b.subsampling_y);
            let t = r.tx_types[y4 as usize][x4 as usize];
            return if in_set(t) == 0 { DCT_DCT } else { t };
        }
        let t = MODE_TO_TXFM[b.uv_mode as usize];
        if in_set(t) == 0 { DCT_DCT } else { t }
    }

    fn ref_get_scan(tx_sz: u8, plane_tx_type: u8) -> &'static [u16] {
        if tx_sz == TX_16X64 {
            return &DEFAULT_SCAN_16X32;
        }
        if tx_sz == TX_64X16 {
            return &DEFAULT_SCAN_32X16;
        }
        if TX_SIZE_SQR_UP[tx_sz as usize] == TX_64X64 {
            return &DEFAULT_SCAN_32X32;
        }
        let default: &'static [u16] = match tx_sz {
            TX_4X4 => &DEFAULT_SCAN_4X4,
            TX_4X8 => &DEFAULT_SCAN_4X8,
            TX_8X4 => &DEFAULT_SCAN_8X4,
            TX_8X8 => &DEFAULT_SCAN_8X8,
            TX_8X16 => &DEFAULT_SCAN_8X16,
            TX_16X8 => &DEFAULT_SCAN_16X8,
            TX_16X16 => &DEFAULT_SCAN_16X16,
            TX_16X32 => &DEFAULT_SCAN_16X32,
            TX_32X16 => &DEFAULT_SCAN_32X16,
            TX_4X16 => &DEFAULT_SCAN_4X16,
            TX_16X4 => &DEFAULT_SCAN_16X4,
            TX_8X32 => &DEFAULT_SCAN_8X32,
            TX_32X8 => &DEFAULT_SCAN_32X8,
            _ => &DEFAULT_SCAN_32X32,
        };
        if plane_tx_type == IDTX {
            return default;
        }
        let prefer_row = matches!(plane_tx_type, V_DCT | V_ADST | V_FLIPADST);
        let prefer_col = matches!(plane_tx_type, H_DCT | H_ADST | H_FLIPADST);
        if prefer_row {
            match tx_sz {
                TX_4X4 => &MROW_SCAN_4X4,
                TX_4X8 => &MROW_SCAN_4X8,
                TX_8X4 => &MROW_SCAN_8X4,
                TX_8X8 => &MROW_SCAN_8X8,
                TX_8X16 => &MROW_SCAN_8X16,
                TX_16X8 => &MROW_SCAN_16X8,
                TX_16X16 => &MROW_SCAN_16X16,
                TX_4X16 => &MROW_SCAN_4X16,
                _ => &MROW_SCAN_16X4,
            }
        } else if prefer_col {
            match tx_sz {
                TX_4X4 => &MCOL_SCAN_4X4,
                TX_4X8 => &MCOL_SCAN_4X8,
                TX_8X4 => &MCOL_SCAN_8X4,
                TX_8X8 => &MCOL_SCAN_8X8,
                TX_8X16 => &MCOL_SCAN_8X16,
                TX_16X8 => &MCOL_SCAN_16X8,
                TX_16X16 => &MCOL_SCAN_16X16,
                TX_4X16 => &MCOL_SCAN_4X16,
                _ => &MCOL_SCAN_16X4,
            }
        } else {
            default
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn ref_coeffs(ms: &mut Msac, cdfs: &mut Cdfs, b: &CoefBlock, r: &mut Ref) -> CoefResult {
        let plane = b.plane;
        let tx_sz = b.tx_size;
        let x4 = b.x4 as usize;
        let y4 = b.y4 as usize;
        let w4 = tx_w(tx_sz) >> 2;
        let h4 = tx_h(tx_sz) >> 2;
        let tx_sz_ctx = (TX_SIZE_SQR[tx_sz as usize] as usize + TX_SIZE_SQR_UP[tx_sz as usize] as usize + 1) >> 1;
        let ptype = usize::from(plane > 0);
        let seg_eob = if tx_sz == TX_16X64 || tx_sz == TX_64X16 { 512 } else { (tx_w(tx_sz) * tx_h(tx_sz)).min(1024) };
        let mut quant = vec![0i64; seg_eob];
        for row in r.dequant.iter_mut() {
            row.fill(0);
        }
        let mut eob = 0usize;
        let mut cul_level = 0i64;
        let mut dc_category = 0u8;
        let mut plane_tx_type = DCT_DCT;

        // all_zero.
        let mut max_x4 = b.mi_cols as usize;
        let mut max_y4 = b.mi_rows as usize;
        if plane > 0 {
            max_x4 >>= b.subsampling_x;
            max_y4 >>= b.subsampling_y;
        }
        let w = tx_w(tx_sz);
        let h = tx_h(tx_sz);
        let (sx, sy) = if plane > 0 { (b.subsampling_x as usize, b.subsampling_y as usize) } else { (0, 0) };
        let bsize = SUBSAMPLED_SIZE[b.mi_size as usize][sx][sy];
        let bw = block_w(bsize);
        let bh = block_h(bsize);
        let ctx = if plane == 0 {
            let mut top = 0;
            let mut left = 0;
            for k in 0..w4 {
                if x4 + k < max_x4 {
                    top = top.max(r.above_level[plane][x4 + k]);
                }
            }
            for k in 0..h4 {
                if y4 + k < max_y4 {
                    left = left.max(r.left_level[plane][y4 + k]);
                }
            }
            if bw == w && bh == h {
                0
            } else if top == 0 && left == 0 {
                1
            } else if top == 0 || left == 0 {
                2 + usize::from(top.max(left) > 3)
            } else if top.max(left) <= 3 {
                4
            } else if top.min(left) <= 3 {
                5
            } else {
                6
            }
        } else {
            let mut above = 0;
            let mut left = 0;
            for i in 0..w4 {
                if x4 + i < max_x4 {
                    above |= r.above_level[plane][x4 + i];
                    above |= r.above_dc[plane][x4 + i];
                }
            }
            for i in 0..h4 {
                if y4 + i < max_y4 {
                    left |= r.left_level[plane][y4 + i];
                    left |= r.left_dc[plane][y4 + i];
                }
            }
            let mut ctx = usize::from(above != 0) + usize::from(left != 0);
            ctx += 7;
            if bw * bh > w * h {
                ctx += 3;
            }
            ctx
        };
        let all_zero = ms.symbol(&mut cdfs.txb_skip[tx_sz_ctx][ctx]);
        if all_zero != 0 {
            if plane == 0 {
                for i in 0..w4 {
                    for j in 0..h4 {
                        r.tx_types[y4 + j][x4 + i] = DCT_DCT;
                    }
                }
            }
        } else {
            if plane == 0 {
                // transform_type( x4, y4, txSz )
                let set = ref_get_tx_set(b);
                let sqr = TX_SIZE_SQR[tx_sz as usize] as usize;
                let tx_type = if set > 0 && b.tx_type_qindex > 0 {
                    if b.is_inter {
                        if set == 1 {
                            TX_TYPE_INTER_INV_SET1[ms.symbol(&mut cdfs.inter_tx_type_set1[sqr])]
                        } else if set == 2 {
                            TX_TYPE_INTER_INV_SET2[ms.symbol(&mut cdfs.inter_tx_type_set2)]
                        } else {
                            TX_TYPE_INTER_INV_SET3[ms.symbol(&mut cdfs.inter_tx_type_set3[sqr])]
                        }
                    } else {
                        let intra_dir = if b.use_filter_intra {
                            FILTER_INTRA_MODE_TO_INTRA_DIR[b.filter_intra_mode as usize]
                        } else {
                            b.y_mode
                        } as usize;
                        if set == 1 {
                            TX_TYPE_INTRA_INV_SET1[ms.symbol(&mut cdfs.intra_tx_type_set1[sqr][intra_dir])]
                        } else {
                            TX_TYPE_INTRA_INV_SET2[ms.symbol(&mut cdfs.intra_tx_type_set2[sqr][intra_dir])]
                        }
                    }
                } else {
                    DCT_DCT
                };
                for i in 0..w4 {
                    for j in 0..h4 {
                        r.tx_types[y4 + j][x4 + i] = tx_type;
                    }
                }
            }
            plane_tx_type = ref_compute_tx_type(r, b, b.x4, b.y4);
            let scan = ref_get_scan(tx_sz, plane_tx_type);
            let tx_class = get_tx_class(plane_tx_type);
            let eob_multisize =
                (TX_WIDTH_LOG2[tx_sz as usize] as usize).min(5) + (TX_HEIGHT_LOG2[tx_sz as usize] as usize).min(5) - 4;
            let c = usize::from(tx_class != TX_CLASS_2D);
            let eob_pt = 1 + match eob_multisize {
                0 => ms.symbol(&mut cdfs.eob_pt_16[ptype][c]),
                1 => ms.symbol(&mut cdfs.eob_pt_32[ptype][c]),
                2 => ms.symbol(&mut cdfs.eob_pt_64[ptype][c]),
                3 => ms.symbol(&mut cdfs.eob_pt_128[ptype][c]),
                4 => ms.symbol(&mut cdfs.eob_pt_256[ptype][c]),
                5 => ms.symbol(&mut cdfs.eob_pt_512[ptype]),
                _ => ms.symbol(&mut cdfs.eob_pt_1024[ptype]),
            } as i64;
            let mut e: i64 = if eob_pt < 2 { eob_pt } else { (1 << (eob_pt - 2)) + 1 };
            let eob_shift = (-1i64).max(eob_pt - 3);
            if eob_shift >= 0 {
                let eob_extra = ms.symbol(&mut cdfs.eob_extra[tx_sz_ctx][ptype][(eob_pt - 3) as usize]);
                if eob_extra != 0 {
                    e += 1 << eob_shift;
                }
                for i in 1..0i64.max(eob_pt - 2) {
                    let eob_shift = 0i64.max(eob_pt - 2) - 1 - i;
                    if ms.literal(1) != 0 {
                        e += 1 << eob_shift;
                    }
                }
            }
            eob = e as usize;
            let adj = ADJUSTED_TX_SIZE[tx_sz as usize] as usize;
            let bwl = TX_WIDTH_LOG2[adj] as i64;
            let width = 1i64 << bwl;
            let height = TX_HEIGHT[adj] as i64;
            for c in (0..eob).rev() {
                let pos = scan[c] as i64;
                let mut level;
                if c == eob - 1 {
                    // get_coeff_base_ctx( ..., 1 ) - SIG_COEF_CONTEXTS + SIG_COEF_CONTEXTS_EOB
                    let base_ctx = if c == 0 {
                        42 - 4
                    } else if c as i64 <= (height << bwl) / 8 {
                        42 - 3
                    } else if c as i64 <= (height << bwl) / 4 {
                        42 - 2
                    } else {
                        42 - 1
                    };
                    let ctx = base_ctx + 4 - 42;
                    level = ms.symbol(&mut cdfs.coeff_base_eob[tx_sz_ctx][ptype][ctx]) as i64 + 1;
                } else {
                    let row = pos >> bwl;
                    let col = pos - (row << bwl);
                    let mut mag = 0;
                    for idx in 0..5 {
                        let ref_row = row + SIG_REF_DIFF_OFFSET[tx_class as usize][idx][0] as i64;
                        let ref_col = col + SIG_REF_DIFF_OFFSET[tx_class as usize][idx][1] as i64;
                        if ref_row >= 0 && ref_col >= 0 && ref_row < height && ref_col < width {
                            mag += quant[((ref_row << bwl) + ref_col) as usize].abs().min(3);
                        }
                    }
                    let mut ctx = ((mag + 1) >> 1).min(4);
                    if tx_class == TX_CLASS_2D {
                        if row == 0 && col == 0 {
                            ctx = 0;
                        } else {
                            let offsets = &COEFF_BASE_CTX_OFFSET[tx_sz as usize];
                            ctx += offsets[row.min(4) as usize][col.min(4) as usize] as i64;
                        }
                    } else {
                        let idx = if tx_class == TX_CLASS_VERT { row } else { col };
                        ctx += COEFF_BASE_POS_CTX_OFFSET[idx.min(2) as usize] as i64;
                    }
                    level = ms.symbol(&mut cdfs.coeff_base[tx_sz_ctx][ptype][ctx as usize]) as i64;
                }
                if level > 2 {
                    for _ in 0..12 / 3 {
                        let row = pos >> bwl;
                        let col = pos - (row << bwl);
                        let mut mag = 0;
                        for idx in 0..3 {
                            let ref_row = row + MAG_REF_OFFSET_WITH_TX_CLASS[tx_class as usize][idx][0] as i64;
                            let ref_col = col + MAG_REF_OFFSET_WITH_TX_CLASS[tx_class as usize][idx][1] as i64;
                            if ref_row >= 0 && ref_col >= 0 && ref_row < height && ref_col < (1 << bwl) {
                                mag += quant[(ref_row * width + ref_col) as usize].min(15);
                            }
                        }
                        let mag = ((mag + 1) >> 1).min(6);
                        let ctx = if pos == 0 {
                            mag
                        } else if tx_class == 0 {
                            if row < 2 && col < 2 { mag + 7 } else { mag + 14 }
                        } else if tx_class == 1 {
                            if col == 0 { mag + 7 } else { mag + 14 }
                        } else if row == 0 {
                            mag + 7
                        } else {
                            mag + 14
                        };
                        let coeff_br =
                            ms.symbol(&mut cdfs.coeff_br[tx_sz_ctx.min(TX_32X32 as usize)][ptype][ctx as usize]) as i64;
                        level += coeff_br;
                        if coeff_br < 3 {
                            break;
                        }
                    }
                }
                quant[pos as usize] = level;
            }
            for c in 0..eob {
                let pos = scan[c] as usize;
                let sign;
                if quant[pos] != 0 {
                    if c == 0 {
                        let mut dc_sign = 0;
                        for k in 0..w4 {
                            if x4 + k < max_x4 {
                                let s = r.above_dc[plane][x4 + k];
                                if s == 1 {
                                    dc_sign -= 1;
                                } else if s == 2 {
                                    dc_sign += 1;
                                }
                            }
                        }
                        for k in 0..h4 {
                            if y4 + k < max_y4 {
                                let s = r.left_dc[plane][y4 + k];
                                if s == 1 {
                                    dc_sign -= 1;
                                } else if s == 2 {
                                    dc_sign += 1;
                                }
                            }
                        }
                        let ctx = if dc_sign < 0 {
                            1
                        } else if dc_sign > 0 {
                            2
                        } else {
                            0
                        };
                        sign = ms.symbol(&mut cdfs.dc_sign[ptype][ctx]) as i64;
                    } else {
                        sign = ms.literal(1) as i64;
                    }
                } else {
                    sign = 0;
                }
                if quant[pos] > 14 {
                    let mut length = 0;
                    loop {
                        length += 1;
                        let golomb_length_bit = ms.literal(1);
                        // The same cap as the decoder: conforming streams stop by 20.
                        if golomb_length_bit != 0 || length == 20 {
                            break;
                        }
                    }
                    let mut x = 1i64;
                    let mut i = length - 2;
                    while i >= 0 {
                        x = (x << 1) | ms.literal(1) as i64;
                        i -= 1;
                    }
                    quant[pos] = x + 14;
                }
                if pos == 0 && quant[pos] > 0 {
                    dc_category = if sign != 0 { 1 } else { 2 };
                }
                quant[pos] &= 0xFFFFF;
                cul_level += quant[pos];
                if sign != 0 {
                    quant[pos] = -quant[pos];
                }
            }
            cul_level = cul_level.min(63);

            // Reconstruct, step 1.
            let dq_denom = match tx_sz {
                TX_32X32 | TX_16X32 | TX_32X16 | TX_16X64 | TX_64X16 => 2,
                TX_64X64 | TX_32X64 | TX_64X32 => 4,
                _ => 1,
            };
            let tw = w.min(32);
            let th = h.min(32);
            for i in 0..th {
                for j in 0..tw {
                    let q = if i == 0 && j == 0 { b.dc_quant } else { b.ac_quant } as i64;
                    let q2 = if b.qm_level < 15 && plane_tx_type < IDTX {
                        let m = QUANTIZER_MATRIX[(b.qm_level as usize * 2 + usize::from(plane > 0)) * QM_TOTAL_SIZE
                            + QM_OFFSET[tx_sz as usize] as usize
                            + i * tw
                            + j] as i64;
                        (q * m + 16) >> 5
                    } else {
                        q
                    };
                    let dq = quant[i * tw + j] * q2;
                    let sign = if dq < 0 { -1 } else { 1 };
                    let dq2 = sign * (dq.abs() & 0xFFFFFF) / dq_denom;
                    let lim = 1i64 << (7 + b.bit_depth);
                    r.dequant[i][j] = dq2.clamp(-lim, lim - 1) as i32;
                }
            }
        }
        for i in 0..w4 {
            r.above_level[plane][x4 + i] = cul_level as u8;
            r.above_dc[plane][x4 + i] = dc_category;
        }
        for i in 0..h4 {
            r.left_level[plane][y4 + i] = cul_level as u8;
            r.left_dc[plane][y4 + i] = dc_category;
        }
        CoefResult {
            eob,
            tx_type: if eob == 0 { DCT_DCT } else { plane_tx_type },
            cul_level: cul_level as u8,
            dc_category,
        }
    }

    fn cdf_values(c: &mut Cdfs) -> Vec<u16> {
        let mut v = Vec::new();
        c.for_each_cdf(&mut |x| v.extend_from_slice(x));
        v
    }

    #[test]
    fn matches_spec_pseudocode() {
        let mut rng = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        // A 64x64 block at MiRow = MiCol = 16, 4:2:0; the frame ends inside it
        // sometimes. Luma transform blocks first, then chroma, as residual( )
        // orders them.
        let sizes = [BLOCK_64X64, BLOCK_32X32, BLOCK_16X16, BLOCK_8X8, BLOCK_16X32, BLOCK_32X16, BLOCK_8X32,
            BLOCK_64X16, BLOCK_16X64, BLOCK_4X16, BLOCK_16X4, BLOCK_32X64];
        let mut checked = 0;
        for round in 0..400 {
            let data: Vec<u8> = (0..2000).map(|_| next() as u8).collect();
            let mut cdfs_a = Cdfs::new((next() % 256) as u8);
            let mut cdfs_b = cdfs_a.clone();
            let disable = round % 5 == 4;
            let mut ms_a = Msac::new(&data, disable);
            let mut ms_b = Msac::new(&data, disable);
            let frame4 = 64usize;
            let mut r = Ref {
                above_level: std::array::from_fn(|_| (0..frame4).map(|_| (next() % 64) as u8).collect()),
                above_dc: std::array::from_fn(|_| (0..frame4).map(|_| (next() % 3) as u8).collect()),
                left_level: std::array::from_fn(|_| (0..frame4).map(|_| (next() % 64) as u8).collect()),
                left_dc: std::array::from_fn(|_| (0..frame4).map(|_| (next() % 3) as u8).collect()),
                tx_types: vec![vec![0; frame4]; frame4],
                dequant: vec![vec![0; 64]; 64],
            };
            // The decoder's arrays start at column 12 / row 12 of the frame
            // (6 in chroma).
            let x0 = |plane: usize| if plane == 0 { 12usize } else { 6 };
            let y0 = x0;
            let mut al: [Vec<u8>; 3] = std::array::from_fn(|p| r.above_level[p][x0(p)..].to_vec());
            let mut ad: [Vec<u8>; 3] = std::array::from_fn(|p| r.above_dc[p][x0(p)..].to_vec());
            let mut ll: [Vec<u8>; 3] = std::array::from_fn(|p| r.left_level[p][y0(p)..].to_vec());
            let mut ld: [Vec<u8>; 3] = std::array::from_fn(|p| r.left_dc[p][y0(p)..].to_vec());
            let mut map = [0u8; 256];
            let mi_size = sizes[round % sizes.len()];
            let is_inter = round % 2 == 1;
            let mut base = block(0, TX_4X4, is_inter, &mut next());
            base.mi_size = mi_size;
            base.mi_row = 16;
            base.mi_col = 16;
            base.mi_rows = if round % 3 == 0 { 16 + 1 + (next() % 16) as u32 } else { 64 };
            base.mi_cols = if round % 3 == 0 { 16 + 1 + (next() % 16) as u32 } else { 64 };
            for plane in 0..3 {
                let (sx, sy) = if plane > 0 { (1, 1) } else { (0, 0) };
                let bsize = SUBSAMPLED_SIZE[mi_size as usize][sx][sy];
                let max_tx = MAX_TX_SIZE_RECT[bsize as usize];
                // Luma: the largest size or a random smaller one of the same shape.
                let split = plane == 0 && next() % 2 == 0 && max_tx != TX_4X4;
                let tx_size = if split { SPLIT_TX_SIZE[max_tx as usize] } else { max_tx };
                let tx_size = if plane > 0 && (tx_w(tx_size) == 64 || tx_h(tx_size) == 64) {
                    if tx_w(tx_size) == 16 { TX_16X32 } else if tx_h(tx_size) == 16 { TX_32X16 } else { TX_32X32 }
                } else {
                    tx_size
                };
                let (bw4, bh4) = (block_w(bsize) / 4, block_h(bsize) / 4);
                let (step_x, step_y) = (tx_w(tx_size) / 4, tx_h(tx_size) / 4);
                let mut y = 0;
                while y < bh4 {
                    let mut x = 0;
                    while x < bw4 {
                        let mut b = base;
                        b.plane = plane;
                        b.tx_size = tx_size;
                        b.x4 = (16 >> sx) + x as u32;
                        b.y4 = (16 >> sy) + y as u32;
                        let max_x = (b.mi_cols as usize * 4) >> sx;
                        let max_y = (b.mi_rows as usize * 4) >> sy;
                        if (b.x4 as usize) * 4 < max_x && (b.y4 as usize) * 4 < max_y {
                            let want = ref_coeffs(&mut ms_b, &mut cdfs_b, &b, &mut r);
                            let mut coefs = vec![0i32; 1024];
                            let mut ctx = CoefCtx {
                                above_level: &mut al[plane],
                                above_dc: &mut ad[plane],
                                left_level: &mut ll[plane],
                                left_dc: &mut ld[plane],
                                above_x0: x0(plane) as u32,
                                left_y0: y0(plane) as u32,
                                tx_types: &mut map,
                                levels: &mut [0; LEVELS],
                            };
                            let got = coeffs(&mut ms_a, &mut cdfs_a, &b, &mut ctx, &mut coefs);
                            assert_eq!(got, want, "round {round} plane {plane} tx {tx_size}");
                            let tw = tx_w(tx_size).min(32);
                            let th = tx_h(tx_size).min(32);
                            for i in 0..th {
                                for j in 0..tw {
                                    assert_eq!(coefs[i * tw + j], r.dequant[i][j]);
                                }
                            }
                            assert_eq!(&al[plane][..], &r.above_level[plane][x0(plane)..]);
                            assert_eq!(&ad[plane][..], &r.above_dc[plane][x0(plane)..]);
                            assert_eq!(&ll[plane][..], &r.left_level[plane][y0(plane)..]);
                            assert_eq!(&ld[plane][..], &r.left_dc[plane][y0(plane)..]);
                            assert_eq!(ms_a.symbol_max_bits(), ms_b.symbol_max_bits());
                            if want.eob > 0 {
                                checked += 1;
                            }
                        }
                        x += step_x;
                    }
                    y += step_y;
                }
            }
            assert_eq!(cdf_values(&mut cdfs_a), cdf_values(&mut cdfs_b));
        }
        assert!(checked > 500, "{checked}");
    }
}
