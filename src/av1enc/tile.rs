//! One tile of the key frame: the search for partitions, modes, transform
//! sizes and types by rate and distortion, with the reconstruction the
//! decoder will make, then the tile's symbols from what was chosen.
//!
//! The syntax is written by the same functions whether it is counted for
//! the search, only adapts the CDFs, or is coded; their contexts mirror the
//! decoder's.

use super::ec::{Adapter, Counter, Writer};
use super::fwd;
use crate::av1dec::cdf::Cdfs;
use crate::av1dec::coef::{self, CoefBlock, CoefCtx, LEVELS, TX_CLASS_2D, TX_CLASS_HORIZ, TX_CLASS_VERT};
use crate::av1dec::common::*;
use crate::av1dec::intra::{self, IntraParams};
use crate::av1dec::itx;
use crate::av1dec::tables::*;
use crate::av1dec::tile::MAX_TX_DEPTH;
use crate::av1dec::Shared;

pub(super) const PARTITION_NONE: u8 = 0;
pub(super) const PARTITION_HORZ: u8 = 1;
pub(super) const PARTITION_VERT: u8 = 2;
pub(super) const PARTITION_SPLIT: u8 = 3;

/// The transform sets of intra blocks take every type they have.
pub(super) const REDUCED_TX_SET: bool = false;

/// Samples of the `BlockDecoded` flags of a superblock, -1 to 32 on each side.
const BD: usize = 34;

/// What the tiles share.
pub(super) struct Frame<'a> {
    /// The picture, each plane padded to the reconstruction's size.
    pub src: [&'a Plane<u8>; 3],
    pub rec: [PlaneMut<u8>; 3],
    /// Visible luma size.
    pub width: usize,
    pub height: usize,
    pub mi_rows: usize,
    pub mi_cols: usize,
    /// 1 for a monochrome picture, else 3.
    pub planes: usize,
    pub qindex: u8,
    pub dc_q: i32,
    pub ac_q: i32,
    /// Distortion (squared error) worth one 1/256 bit.
    pub lambda: f32,
    pub grid: Grid,
    /// `InterTxSizes`, which intra blocks fill with their transform size.
    pub inter_tx: Shared<u8>,
    /// Transform sizes for the loop filter, each plane in its 4x4 units.
    pub lf_tx: [Shared<u8>; 3],
    pub lf_rows: [usize; 3],
    pub lf_cols: [usize; 3],
}

impl Frame<'_> {
    /// Visible size of a plane.
    fn visible(&self, plane: usize) -> (usize, usize) {
        if plane == 0 { (self.width, self.height) } else { (self.width.div_ceil(2), self.height.div_ceil(2)) }
    }

    fn ss(&self, plane: usize) -> (usize, usize) {
        if plane == 0 { (0, 0) } else { (1, 1) }
    }
}

/// A transform block as chosen: its type and levels in scan order, as many
/// as its end of block.
#[derive(Clone, Default)]
pub(super) struct TxDec {
    pub tx_type: u8,
    pub levels: Vec<i32>,
}

/// A block as chosen.
#[derive(Clone, Default)]
pub(super) struct BlockDec {
    pub skip: bool,
    pub y_mode: u8,
    pub uv_mode: u8,
    pub angle_y: i8,
    pub angle_uv: i8,
    /// Times the largest transform is split.
    pub depth: u8,
    pub tx_size: u8,
    /// Luma transform blocks, then U, then V, as the syntax orders them.
    pub txs: Vec<TxDec>,
}

/// A superblock's choices in the order of the syntax: the partition of
/// each square from 8x8 up, and the blocks.
pub(super) enum Node {
    Part(u8),
    Block(Box<BlockDec>),
}

/// Where a block is and what is around it.
#[derive(Clone, Copy)]
struct Geom {
    r: usize,
    c: usize,
    size: u8,
    bw4: usize,
    bh4: usize,
    has_chroma: bool,
    avail_u: bool,
    avail_l: bool,
    avail_u_chroma: bool,
    avail_l_chroma: bool,
}

/// Rows and columns of 4x4 luma units a tile covers.
#[derive(Clone, Copy)]
pub(super) struct Bounds {
    pub rows: (usize, usize),
    pub cols: (usize, usize),
}

impl Bounds {
    fn inside(&self, r: isize, c: isize) -> bool {
        (self.cols.0 as isize..self.cols.1 as isize).contains(&c)
            && (self.rows.0 as isize..self.rows.1 as isize).contains(&r)
    }

    fn geom(&self, f: &Frame, r: usize, c: usize, size: u8) -> Geom {
        let bw4 = NUM_4X4_W[size as usize] as usize;
        let bh4 = NUM_4X4_H[size as usize] as usize;
        let has_chroma = !((bh4 == 1 && r & 1 == 0) || (bw4 == 1 && c & 1 == 0)) && f.planes > 1;
        let avail_u = self.inside(r as isize - 1, c as isize);
        let avail_l = self.inside(r as isize, c as isize - 1);
        let (mut avail_u_chroma, mut avail_l_chroma) = (avail_u, avail_l);
        if has_chroma {
            if bh4 == 1 {
                avail_u_chroma = self.inside(r as isize - 2, c as isize);
            }
            if bw4 == 1 {
                avail_l_chroma = self.inside(r as isize, c as isize - 2);
            }
        } else {
            avail_u_chroma = false;
            avail_l_chroma = false;
        }
        Geom { r, c, size, bw4, bh4, has_chroma, avail_u, avail_l, avail_u_chroma, avail_l_chroma }
    }
}

/// The coefficient contexts of each plane in its 4x4 units, frame-wide.
#[derive(Clone)]
pub(super) struct Ctx {
    above_level: [Vec<u8>; 3],
    above_dc: [Vec<u8>; 3],
    left_level: [Vec<u8>; 3],
    left_dc: [Vec<u8>; 3],
}

impl Ctx {
    pub fn new(f: &Frame) -> Self {
        let cols = f.mi_cols + 32;
        let rows = f.mi_rows + 32;
        Self {
            above_level: std::array::from_fn(|_| vec![0; cols]),
            above_dc: std::array::from_fn(|_| vec![0; cols]),
            left_level: std::array::from_fn(|_| vec![0; rows]),
            left_dc: std::array::from_fn(|_| vec![0; rows]),
        }
    }

    fn clear_left(&mut self) {
        for p in 0..3 {
            self.left_level[p].fill(0);
            self.left_dc[p].fill(0);
        }
    }

    fn coef<'a>(&'a mut self, plane: usize, tx_types: &'a mut [u8; 256], levels: &'a mut [u8]) -> CoefCtx<'a> {
        CoefCtx {
            above_level: &mut self.above_level[plane],
            above_dc: &mut self.above_dc[plane],
            left_level: &mut self.left_level[plane],
            left_dc: &mut self.left_dc[plane],
            above_x0: 0,
            left_y0: 0,
            tx_types,
            levels,
        }
    }

    /// `reset_block_context` of a skipped block.
    fn reset_block(&mut self, g: &Geom) {
        for plane in 0..1 + 2 * g.has_chroma as usize {
            let s = (plane > 0) as usize;
            for i in g.c >> s..(g.c + g.bw4) >> s {
                self.above_level[plane][i] = 0;
                self.above_dc[plane][i] = 0;
            }
            for i in g.r >> s..(g.r + g.bh4) >> s {
                self.left_level[plane][i] = 0;
                self.left_dc[plane][i] = 0;
            }
        }
    }

    /// Stores what a transform block leaves for its neighbours.
    fn update(&mut self, plane: usize, x4: usize, y4: usize, tx: u8, levels: &[i32]) {
        let cul = levels.iter().map(|l| l.unsigned_abs() & 0xFFFFF).sum::<u32>().min(63) as u8;
        let dc = match levels.first() {
            Some(&l) if l < 0 => 1,
            Some(&l) if l > 0 => 2,
            _ => 0,
        };
        let (w4, h4) = (tx_w(tx) >> 2, tx_h(tx) >> 2);
        self.above_level[plane][x4..x4 + w4].fill(cul);
        self.above_dc[plane][x4..x4 + w4].fill(dc);
        self.left_level[plane][y4..y4 + h4].fill(cul);
        self.left_dc[plane][y4..y4 + h4].fill(dc);
    }
}

// Contexts of the mode syntax, from the blocks above and to the left.

fn partition_ctx(f: &Frame, g: &Geom, bsl: u8) -> usize {
    let above = g.avail_u && MI_W_LOG2[f.grid.get(g.r - 1, g.c).size as usize] < bsl;
    let left = g.avail_l && MI_H_LOG2[f.grid.get(g.r, g.c - 1).size as usize] < bsl;
    left as usize * 2 + above as usize
}

fn skip_ctx(f: &Frame, g: &Geom) -> usize {
    let mut ctx = 0;
    if g.avail_u {
        ctx += f.grid.get(g.r - 1, g.c).skip as usize;
    }
    if g.avail_l {
        ctx += f.grid.get(g.r, g.c - 1).skip as usize;
    }
    ctx
}

fn y_mode_ctx(f: &Frame, g: &Geom) -> (usize, usize) {
    let above = if g.avail_u { f.grid.get(g.r - 1, g.c).y_mode } else { DC_PRED };
    let left = if g.avail_l { f.grid.get(g.r, g.c - 1).y_mode } else { DC_PRED };
    (INTRA_MODE_CONTEXT[above.min(12) as usize] as usize, INTRA_MODE_CONTEXT[left.min(12) as usize] as usize)
}

fn tx_depth_ctx(f: &Frame, g: &Geom) -> usize {
    let max_rect = MAX_TX_SIZE_RECT[g.size as usize];
    let above_w = if g.avail_u { tx_w(f.inter_tx.get((g.r - 1) * f.mi_cols + g.c)) } else { 0 };
    let left_h = if g.avail_l { tx_h(f.inter_tx.get(g.r * f.mi_cols + g.c - 1)) } else { 0 };
    (above_w >= tx_w(max_rect)) as usize + (left_h >= tx_h(max_rect)) as usize
}

/// Deepest transform split of an intra block.
fn max_depth(size: u8) -> u8 {
    if size == BLOCK_4X4 { 0 } else { MAX_TX_DEPTH[size as usize].min(2) }
}

fn tx_of_depth(size: u8, depth: u8) -> u8 {
    let mut tx = MAX_TX_SIZE_RECT[size as usize];
    for _ in 0..depth {
        tx = SPLIT_TX_SIZE[tx as usize];
    }
    tx
}

/// `get_tx_size` of chroma.
fn uv_tx(size: u8) -> u8 {
    let uv = MAX_TX_SIZE_RECT[SUBSAMPLED_SIZE[size as usize][1][1] as usize];
    if tx_w(uv) == 64 || tx_h(uv) == 64 {
        return match (tx_w(uv), tx_h(uv)) {
            (16, _) => TX_16X32,
            (_, 16) => TX_32X16,
            _ => TX_32X32,
        };
    }
    uv
}

fn is_directional(mode: u8) -> bool {
    (V_PRED..=D67_PRED).contains(&mode)
}

fn cfl_allowed(size: u8) -> bool {
    block_w(size).max(block_h(size)) <= 32
}

// The mode syntax.

fn write_partition<W: Writer>(w: &mut W, cdf: &mut Cdfs, ctx: usize, size: u8, has_rows: bool, has_cols: bool, p: u8) {
    let bsl = MI_W_LOG2[size as usize];
    let c: &mut [u16] = match bsl {
        1 => &mut cdf.partition_w8[ctx],
        2 => &mut cdf.partition_w16[ctx],
        3 => &mut cdf.partition_w32[ctx],
        _ => &mut cdf.partition_w64[ctx],
    };
    if has_rows && has_cols {
        w.symbol(p as usize, c);
    } else if has_cols || has_rows {
        let pr = |i: usize| c[i] as i32 - if i > 0 { c[i - 1] as i32 } else { 0 };
        let psum = if has_cols {
            pr(2) + pr(3) + pr(4) + pr(6) + pr(7) + pr(9)
        } else {
            pr(1) + pr(3) + pr(4) + pr(5) + pr(6) + pr(8)
        };
        let psum = psum.clamp(0, 1 << 15);
        let mut tmp = [((1 << 15) - psum) as u16, 1 << 15, 0];
        w.symbol((p == PARTITION_SPLIT) as usize, &mut tmp);
    }
}

fn write_y_mode<W: Writer>(w: &mut W, cdf: &mut Cdfs, ctx: (usize, usize), size: u8, mode: u8, angle: i8) {
    w.symbol(mode as usize, &mut cdf.intra_frame_y_mode[ctx.0][ctx.1]);
    if size >= BLOCK_8X8 && is_directional(mode) {
        w.symbol((angle + 3) as usize, &mut cdf.angle_delta[(mode - V_PRED) as usize]);
    }
}

fn write_uv_mode<W: Writer>(w: &mut W, cdf: &mut Cdfs, size: u8, y_mode: u8, mode: u8, angle: i8) {
    if cfl_allowed(size) {
        w.symbol(mode as usize, &mut cdf.uv_mode_cfl_allowed[y_mode as usize]);
    } else {
        w.symbol(mode as usize, &mut cdf.uv_mode_cfl_not_allowed[y_mode as usize]);
    }
    if size >= BLOCK_8X8 && is_directional(mode) {
        w.symbol((angle + 3) as usize, &mut cdf.angle_delta[(mode - V_PRED) as usize]);
    }
}

fn write_tx_depth<W: Writer>(w: &mut W, cdf: &mut Cdfs, size: u8, ctx: usize, depth: u8) {
    if size == BLOCK_4X4 {
        return;
    }
    let s = depth as usize;
    match MAX_TX_DEPTH[size as usize] {
        4 => w.symbol(s, &mut cdf.tx_64x64[ctx]),
        3 => w.symbol(s, &mut cdf.tx_32x32[ctx]),
        2 => w.symbol(s, &mut cdf.tx_16x16[ctx]),
        _ => w.symbol(s, &mut cdf.tx_8x8[ctx]),
    }
}

/// `coeffs( )` of a transform block, `levels` in scan order up to the end
/// of block. The contexts are read, not updated.
fn write_coeffs<W: Writer>(
    w: &mut W,
    cdfs: &mut Cdfs,
    b: &CoefBlock,
    ctx: &CoefCtx,
    tx_type: u8,
    levels: &[i32],
    lv: &mut [u8],
) {
    let tx_size = b.tx_size;
    let txs = tx_size as usize;
    let w4 = (tx_w(tx_size) >> 2) as u32;
    let h4 = (tx_h(tx_size) >> 2) as u32;
    let tx_sz_ctx = (TX_SIZE_SQR[txs] as usize + TX_SIZE_SQR_UP[txs] as usize).div_ceil(2);
    let ptype = usize::from(b.plane > 0);
    let zctx = coef::all_zero_ctx(b, ctx, w4, h4);
    let eob = levels.len();
    w.symbol((eob == 0) as usize, &mut cdfs.txb_skip[tx_sz_ctx][zctx]);
    if eob == 0 {
        return;
    }
    if b.plane == 0 {
        let set = coef::get_tx_set(tx_size, false, b.reduced_tx_set);
        if set > 0 && b.tx_type_qindex > 0 {
            let sqr = TX_SIZE_SQR[txs] as usize;
            let dir = b.y_mode as usize;
            if set == coef::TX_SET_INTRA_1 {
                let i = TX_TYPE_INTRA_INV_SET1.iter().position(|&t| t == tx_type).unwrap_or(1);
                w.symbol(i, &mut cdfs.intra_tx_type_set1[sqr][dir]);
            } else {
                let i = TX_TYPE_INTRA_INV_SET2.iter().position(|&t| t == tx_type).unwrap_or(1);
                w.symbol(i, &mut cdfs.intra_tx_type_set2[sqr][dir]);
            }
        }
    }
    let scan = coef::get_scan(tx_size, tx_type);
    let tx_class = coef::get_tx_class(tx_type);
    let bwl = TX_W_LOG2[txs].min(5) as usize;
    let bhl = TX_H_LOG2[txs].min(5) as usize;
    let tw = 1usize << bwl;
    let th = 1usize << bhl;
    let area = tw * th;
    let stride = tw + 4;

    // eob.
    let eob_pt = if eob < 3 { eob } else { floor_log2(eob as u32 - 1) as usize + 2 };
    let c1d = usize::from(tx_class != TX_CLASS_2D);
    let s = eob_pt - 1;
    match bwl + bhl - 4 {
        0 => w.symbol(s, &mut cdfs.eob_pt_16[ptype][c1d]),
        1 => w.symbol(s, &mut cdfs.eob_pt_32[ptype][c1d]),
        2 => w.symbol(s, &mut cdfs.eob_pt_64[ptype][c1d]),
        3 => w.symbol(s, &mut cdfs.eob_pt_128[ptype][c1d]),
        4 => w.symbol(s, &mut cdfs.eob_pt_256[ptype][c1d]),
        5 => w.symbol(s, &mut cdfs.eob_pt_512[ptype]),
        _ => w.symbol(s, &mut cdfs.eob_pt_1024[ptype]),
    }
    if eob_pt >= 3 {
        let extra = eob - ((1 << (eob_pt - 2)) + 1);
        let top = eob_pt - 3;
        w.symbol(extra >> top & 1, &mut cdfs.eob_extra[tx_sz_ctx][ptype][eob_pt - 3]);
        for i in 1..eob_pt - 2 {
            w.bool(extra >> (top - i) & 1 == 1);
        }
    }

    // Levels, last to first.
    let lv = &mut lv[..stride * (th + 4)];
    lv.fill(0);
    let (base_off, br_off): ([usize; 5], [usize; 3]) = match tx_class {
        TX_CLASS_2D => ([1, stride, stride + 1, 2, 2 * stride], [1, stride, stride + 1]),
        TX_CLASS_HORIZ => ([1, stride, 2, 3, 4], [1, stride, 2]),
        _ => ([1, stride, 2 * stride, 3 * stride, 4 * stride], [1, stride, 2 * stride]),
    };
    let base_ctx_offset = &COEFF_BASE_CTX_OFFSET[txs];
    let br_set = tx_sz_ctx.min(TX_32X32 as usize);
    for c in (0..eob).rev() {
        let pos = scan[c] as usize;
        let row = pos >> bwl;
        let col = pos & (tw - 1);
        let li = pos + row * 4;
        let level = levels[c].unsigned_abs() as usize;
        if c == eob - 1 {
            let ectx = if c == 0 {
                0
            } else if c <= area / 8 {
                1
            } else if c <= area / 4 {
                2
            } else {
                3
            };
            w.symbol(level.min(3) - 1, &mut cdfs.coeff_base_eob[tx_sz_ctx][ptype][ectx]);
        } else {
            let mut mag = 0;
            for o in base_off {
                mag += lv[li + o].min(3) as usize;
            }
            let m = ((mag + 1) >> 1).min(4);
            let bctx = if tx_class == TX_CLASS_2D {
                if pos == 0 { 0 } else { m + base_ctx_offset[row.min(4)][col.min(4)] as usize }
            } else {
                let idx = if tx_class == TX_CLASS_VERT { row } else { col };
                m + COEFF_BASE_POS_CTX_OFFSET[idx.min(2)] as usize
            };
            w.symbol(level.min(3), &mut cdfs.coeff_base[tx_sz_ctx][ptype][bctx]);
        }
        if level > 2 {
            let mut mag = 0;
            for o in br_off {
                mag += lv[li + o] as usize;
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
            let cdf = &mut cdfs.coeff_br[br_set][ptype][brctx];
            let mut rem = level - 3;
            for _ in 0..4 {
                let br = rem.min(3);
                w.symbol(br, cdf);
                rem -= br;
                if br < 3 {
                    break;
                }
            }
        }
        lv[li] = level.min(15) as u8;
    }

    // Signs and Golomb codes, first to last.
    for (c, &l) in levels.iter().enumerate() {
        if l == 0 {
            continue;
        }
        if c == 0 {
            let sctx = coef::dc_sign_ctx(b, ctx, w4, h4);
            w.symbol((l < 0) as usize, &mut cdfs.dc_sign[ptype][sctx]);
        } else {
            w.bool(l < 0);
        }
        let level = l.unsigned_abs();
        if level > 14 {
            let x = level - 14;
            let n = 32 - x.leading_zeros();
            for _ in 1..n {
                w.bool(false);
            }
            w.bool(true);
            for i in (0..n - 1).rev() {
                w.bool(x >> i & 1 == 1);
            }
        }
    }
}

/// What `coeffs( )` reads of a transform block of an intra block.
fn coef_block(f: &Frame, g: &Geom, d: &BlockDec, plane: usize, x: usize, y: usize, tx: u8) -> CoefBlock {
    CoefBlock {
        plane,
        x4: (x >> 2) as u32,
        y4: (y >> 2) as u32,
        tx_size: tx,
        mi_size: g.size,
        mi_row: g.r as u32,
        mi_col: g.c as u32,
        mi_rows: f.mi_rows as u32,
        mi_cols: f.mi_cols as u32,
        subsampling_x: 1,
        subsampling_y: 1,
        is_inter: false,
        y_mode: d.y_mode,
        uv_mode: d.uv_mode,
        use_filter_intra: false,
        filter_intra_mode: 0,
        reduced_tx_set: REDUCED_TX_SET,
        tx_type_qindex: f.qindex as i32,
        lossless: false,
        dc_quant: f.dc_q,
        ac_quant: f.ac_q,
        qm_level: 15,
        bit_depth: 8,
    }
}

/// The transform blocks of a plane of a block, in the order of the syntax:
/// the top left of each in the plane's samples, inside the frame.
fn tx_blocks(f: &Frame, g: &Geom, plane: usize, tx: u8) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    let (sx, sy) = f.ss(plane);
    let psize = SUBSAMPLED_SIZE[g.size as usize][sx][sy];
    let num4w = NUM_4X4_W[psize as usize] as usize;
    let num4h = NUM_4X4_H[psize as usize] as usize;
    let (step_x, step_y) = (tx_w(tx) >> 2, tx_h(tx) >> 2);
    let base_x = (g.c >> sx) * 4;
    let base_y = (g.r >> sy) * 4;
    let max_x = (f.mi_cols * 4) >> sx;
    let max_y = (f.mi_rows * 4) >> sy;
    (0..num4h).step_by(step_y).flat_map(move |y| {
        (0..num4w).step_by(step_x).filter_map(move |x| {
            let (sx, sy) = (base_x + 4 * x, base_y + 4 * y);
            (sx < max_x && sy < max_y).then_some((sx, sy, x, y))
        })
    })
}

/// Writes a superblock's choices, the contexts following along.
pub(super) struct Replay<'f, 'a> {
    f: &'f Frame<'a>,
    bounds: Bounds,
    ctx: Ctx,
    tx_types: Box<[u8; 256]>,
    lv: Box<[u8; LEVELS]>,
    /// `cdef_bits`, and the strength index of the superblock being written.
    pub cdef: Option<(u32, u8)>,
    cdef_done: bool,
}

impl<'f, 'a> Replay<'f, 'a> {
    pub fn new(f: &'f Frame<'a>, bounds: Bounds) -> Self {
        Self {
            f,
            bounds,
            ctx: Ctx::new(f),
            tx_types: Box::new([0; 256]),
            lv: Box::new([0; LEVELS]),
            cdef: None,
            cdef_done: false,
        }
    }

    /// Starts a row of superblocks.
    pub fn row(&mut self) {
        self.ctx.clear_left();
    }

    pub fn sb<W: Writer>(&mut self, w: &mut W, cdf: &mut Cdfs, nodes: &[Node], r: usize, c: usize) {
        self.cdef_done = false;
        let mut it = nodes.iter();
        self.partition(w, cdf, &mut it, r, c, BLOCK_64X64);
    }

    fn partition<W: Writer>(
        &mut self,
        w: &mut W,
        cdf: &mut Cdfs,
        it: &mut std::slice::Iter<Node>,
        r: usize,
        c: usize,
        size: u8,
    ) {
        let f = self.f;
        if r >= f.mi_rows || c >= f.mi_cols {
            return;
        }
        if size < BLOCK_8X8 {
            self.block(w, cdf, it, r, c, size);
            return;
        }
        let half = NUM_4X4_W[size as usize] as usize >> 1;
        let has_rows = r + half < f.mi_rows;
        let has_cols = c + half < f.mi_cols;
        let g = self.bounds.geom(f, r, c, size);
        let Some(Node::Part(p)) = it.next() else { unreachable!("a partition") };
        let p = *p;
        write_partition(w, cdf, partition_ctx(f, &g, MI_W_LOG2[size as usize]), size, has_rows, has_cols, p);
        let sub = PARTITION_SUBSIZE[p as usize][size as usize];
        match p {
            PARTITION_NONE => self.block(w, cdf, it, r, c, sub),
            PARTITION_HORZ => {
                self.block(w, cdf, it, r, c, sub);
                if has_rows {
                    self.block(w, cdf, it, r + half, c, sub);
                }
            }
            PARTITION_VERT => {
                self.block(w, cdf, it, r, c, sub);
                if has_cols {
                    self.block(w, cdf, it, r, c + half, sub);
                }
            }
            _ => {
                self.partition(w, cdf, it, r, c, sub);
                self.partition(w, cdf, it, r, c + half, sub);
                self.partition(w, cdf, it, r + half, c, sub);
                self.partition(w, cdf, it, r + half, c + half, sub);
            }
        }
    }

    fn block<W: Writer>(
        &mut self,
        w: &mut W,
        cdf: &mut Cdfs,
        it: &mut std::slice::Iter<Node>,
        r: usize,
        c: usize,
        size: u8,
    ) {
        let f = self.f;
        if r >= f.mi_rows || c >= f.mi_cols {
            return;
        }
        let Some(Node::Block(d)) = it.next() else { unreachable!("a block") };
        let g = self.bounds.geom(f, r, c, size);
        w.symbol(d.skip as usize, &mut cdf.skip[skip_ctx(f, &g)]);
        if let Some((bits, index)) = self.cdef
            && !d.skip
            && !self.cdef_done
        {
            w.literal(bits, index as u32);
            self.cdef_done = true;
        }
        write_y_mode(w, cdf, y_mode_ctx(f, &g), size, d.y_mode, d.angle_y);
        if g.has_chroma {
            write_uv_mode(w, cdf, size, d.y_mode, d.uv_mode, d.angle_uv);
        }
        write_tx_depth(w, cdf, size, tx_depth_ctx(f, &g), d.depth);
        if d.skip {
            self.ctx.reset_block(&g);
            return;
        }
        let mut txs = d.txs.iter();
        for plane in 0..1 + 2 * g.has_chroma as usize {
            let tx = if plane == 0 { d.tx_size } else { uv_tx(size) };
            for (x, y, _, _) in tx_blocks(f, &g, plane, tx) {
                let t = txs.next().expect("a transform block");
                let b = coef_block(f, &g, d, plane, x, y, tx);
                {
                    let cc = self.ctx.coef(plane, &mut self.tx_types, &mut self.lv[..]);
                    let mut lv = [0u8; LEVELS];
                    write_coeffs(w, cdf, &b, &cc, t.tx_type, &t.levels, &mut lv);
                }
                self.ctx.update(plane, x >> 2, y >> 2, tx, &t.levels);
            }
        }
    }
}

/// What a search step changes, to go back to it: the samples, contexts
/// and block records of a region.
struct Snapshot {
    /// Per plane: x, y, w, h in 4x4 units of the plane, inside the frame.
    rects: [(usize, usize, usize, usize); 3],
    rec: [Vec<u8>; 3],
    ctx: [[Vec<u8>; 4]; 3],
    grid: Vec<BlockInfo>,
    inter_tx: Vec<u8>,
    lf_tx: [Vec<u8>; 3],
    decoded: [[u64; BD]; 3],
}

/// A luma candidate after its transform blocks are coded.
struct Coded {
    dist: f32,
    /// Coefficient bits, 1/256 each.
    bits: u32,
    txs: Vec<TxDec>,
}

/// Searches a tile's superblocks and reconstructs them.
pub(super) struct Tile<'f, 'a> {
    f: &'f Frame<'a>,
    bounds: Bounds,
    ctx: Ctx,
    /// `BlockDecoded` of each plane: bit x + 1 of row y + 1.
    decoded: [[u64; BD]; 3],
    /// The CDFs the costs come from, as they are when the superblock starts.
    cost_cdf: Box<Cdfs>,
    /// What writes the chosen symbols to keep the CDFs as coding them will.
    replay: Replay<'f, 'a>,
    adapt_cdf: Box<Cdfs>,
    tx_types: Box<[u8; 256]>,
    lv: Box<[u8; LEVELS]>,
    res: Box<[i32; 64 * 64]>,
    coefs: Box<[f32; 1024]>,
    dq: Box<[i32; 1024]>,
    /// Whether luma tries every transform type, or only the likeliest.
    all_types: bool,
}

impl<'f, 'a> Tile<'f, 'a> {
    pub fn new(f: &'f Frame<'a>, bounds: Bounds, cdf: &Cdfs) -> Self {
        Self {
            f,
            bounds,
            ctx: Ctx::new(f),
            decoded: [[0; BD]; 3],
            cost_cdf: Box::new(cdf.clone()),
            replay: Replay::new(f, bounds),
            adapt_cdf: Box::new(cdf.clone()),
            tx_types: Box::new([0; 256]),
            lv: Box::new([0; LEVELS]),
            res: Box::new([0; 64 * 64]),
            all_types: false,
            coefs: Box::new([0.0; 1024]),
            dq: Box::new([0; 1024]),
        }
    }

    /// Starts a row of superblocks.
    pub fn row(&mut self) {
        self.ctx.clear_left();
        self.replay.row();
    }

    /// Searches the superblock at (r, c), leaves its reconstruction, and
    /// gives its choices.
    pub fn sb(&mut self, r: usize, c: usize) -> Vec<Node> {
        self.clear_decoded(r, c);
        self.cost_cdf.clone_from(&self.adapt_cdf);
        let (_, nodes) = self.partition(r, c, BLOCK_64X64);
        self.replay.sb(&mut Adapter, &mut self.adapt_cdf, &nodes, r, c);
        nodes
    }

    fn clear_decoded(&mut self, r: usize, c: usize) {
        let b = self.bounds;
        for plane in 0..self.f.planes {
            let s = (plane > 0) as usize;
            let sb_w4 = ((b.cols.1 - c) >> s) as isize;
            let sb_h4 = ((b.rows.1 - r) >> s) as isize;
            let flags = &mut self.decoded[plane];
            *flags = [0; BD];
            for y in -1..=(16 >> s) as isize {
                for x in -1..=(16 >> s) as isize {
                    let v = if y < 0 && x < sb_w4 { true } else { x < 0 && y < sb_h4 };
                    if v {
                        flags[(y + 1) as usize] |= 1 << (x + 1);
                    }
                }
            }
            flags[(16 >> s) + 1] &= !1;
        }
    }

    #[inline]
    fn is_decoded(&self, plane: usize, y: isize, x: isize) -> bool {
        let (y, x) = ((y + 1) as usize, (x + 1) as usize);
        y < BD && x < BD && self.decoded[plane][y] >> x & 1 == 1
    }

    fn bits<F: FnOnce(&mut Counter, &mut Cdfs)>(&mut self, write: F) -> u32 {
        let mut counter = Counter::default();
        write(&mut counter, &mut self.cost_cdf);
        counter.bits
    }

    // Snapshots.

    fn rects(&self, g: &Geom) -> [(usize, usize, usize, usize); 3] {
        let f = self.f;
        std::array::from_fn(|plane| {
            if plane >= f.planes || (plane > 0 && !g.has_chroma) {
                return (0, 0, 0, 0);
            }
            let s = (plane > 0) as usize;
            let psize = SUBSAMPLED_SIZE[g.size as usize][s][s];
            let (x, y) = (g.c >> s, g.r >> s);
            let (w, h) = (NUM_4X4_W[psize as usize] as usize, NUM_4X4_H[psize as usize] as usize);
            let (w, h) = (w.min(f.lf_cols[plane] - x), h.min(f.lf_rows[plane] - y));
            (x, y, w, h)
        })
    }

    fn save(&self, g: &Geom) -> Snapshot {
        let f = self.f;
        let rects = self.rects(g);
        let rec = std::array::from_fn(|p| {
            let (x, y, w, h) = rects[p];
            let mut v = Vec::with_capacity(16 * w * h);
            for row in 4 * y..4 * (y + h) {
                // SAFETY: This tile's own samples, read by this thread only.
                v.extend_from_slice(unsafe { f.rec[p].row(4 * x, row, 4 * w) });
            }
            v
        });
        let ctx = std::array::from_fn(|p| {
            let (x, y, w, h) = rects[p];
            [
                self.ctx.above_level[p][x..x + w].to_vec(),
                self.ctx.above_dc[p][x..x + w].to_vec(),
                self.ctx.left_level[p][y..y + h].to_vec(),
                self.ctx.left_dc[p][y..y + h].to_vec(),
            ]
        });
        let (x, y, w, h) = rects[0];
        let mut grid = Vec::with_capacity(w * h);
        let mut inter_tx = Vec::with_capacity(w * h);
        for r in y..y + h {
            for c in x..x + w {
                grid.push(f.grid.get(r, c));
                inter_tx.push(f.inter_tx.get(r * f.mi_cols + c));
            }
        }
        let lf_tx = std::array::from_fn(|p| {
            let (x, y, w, h) = rects[p];
            let mut v = Vec::with_capacity(w * h);
            for r in y..y + h {
                for c in x..x + w {
                    v.push(f.lf_tx[p].get(r * f.lf_cols[p] + c));
                }
            }
            v
        });
        Snapshot { rects, rec, ctx, grid, inter_tx, lf_tx, decoded: self.decoded }
    }

    fn restore(&mut self, s: &Snapshot) {
        let f = self.f;
        for p in 0..3 {
            let (x, y, w, h) = s.rects[p];
            if w == 0 {
                continue;
            }
            for (i, row) in (4 * y..4 * (y + h)).enumerate() {
                // SAFETY: This tile's own samples, touched by this thread only.
                unsafe { f.rec[p].row_mut(4 * x, row, 4 * w) }.copy_from_slice(&s.rec[p][i * 4 * w..(i + 1) * 4 * w]);
            }
            self.ctx.above_level[p][x..x + w].copy_from_slice(&s.ctx[p][0]);
            self.ctx.above_dc[p][x..x + w].copy_from_slice(&s.ctx[p][1]);
            self.ctx.left_level[p][y..y + h].copy_from_slice(&s.ctx[p][2]);
            self.ctx.left_dc[p][y..y + h].copy_from_slice(&s.ctx[p][3]);
            let mut i = 0;
            for r in y..y + h {
                for c in x..x + w {
                    f.lf_tx[p].set(r * f.lf_cols[p] + c, s.lf_tx[p][i]);
                    i += 1;
                }
            }
        }
        let (x, y, w, h) = s.rects[0];
        let mut i = 0;
        for r in y..y + h {
            for c in x..x + w {
                f.grid.set(r, c, s.grid[i]);
                f.inter_tx.set(r * f.mi_cols + c, s.inter_tx[i]);
                i += 1;
            }
        }
        self.decoded = s.decoded;
    }

    // The search.

    fn partition(&mut self, r: usize, c: usize, size: u8) -> (f32, Vec<Node>) {
        let f = self.f;
        if r >= f.mi_rows || c >= f.mi_cols {
            return (0.0, Vec::new());
        }
        if size < BLOCK_8X8 {
            let (j, d) = self.block(r, c, size);
            return (j, vec![Node::Block(d)]);
        }
        let half = NUM_4X4_W[size as usize] as usize >> 1;
        let has_rows = r + half < f.mi_rows;
        let has_cols = c + half < f.mi_cols;
        let g = self.bounds.geom(f, r, c, size);
        let pctx = partition_ctx(f, &g, MI_W_LOG2[size as usize]);
        let options: &[u8] = match (has_rows, has_cols) {
            (true, true) => &[PARTITION_NONE, PARTITION_SPLIT, PARTITION_HORZ, PARTITION_VERT],
            (false, true) => &[PARTITION_HORZ, PARTITION_SPLIT],
            (true, false) => &[PARTITION_VERT, PARTITION_SPLIT],
            (false, false) => &[PARTITION_SPLIT],
        };
        let start = (options.len() > 1).then(|| self.save(&g));
        let mut best: Option<(f32, Vec<Node>, Option<Snapshot>)> = None;
        // The cost of the whole block, and whether it has no residual.
        let mut whole: Option<(f32, bool)> = None;
        for (i, &p) in options.iter().enumerate() {
            // A block that costs little whole is not split; nor one with
            // nothing to code into four.
            if whole.is_some_and(|(j, skip)| j < CHEAP_BITS * f.lambda || (skip && p == PARTITION_SPLIT)) {
                continue;
            }
            if i > 0
                && let Some(s) = &start
            {
                self.restore(s);
            }
            let bits = self.bits(|w, cdf| write_partition(w, cdf, pctx, size, has_rows, has_cols, p));
            let mut j = f.lambda * bits as f32;
            let mut nodes = vec![Node::Part(p)];
            let sub = PARTITION_SUBSIZE[p as usize][size as usize];
            let block = |t: &mut Self, r: usize, c: usize, j: &mut f32, nodes: &mut Vec<Node>| {
                let (bj, d) = t.block(r, c, sub);
                *j += bj;
                nodes.push(Node::Block(d));
            };
            match p {
                PARTITION_NONE => block(self, r, c, &mut j, &mut nodes),
                PARTITION_HORZ => {
                    block(self, r, c, &mut j, &mut nodes);
                    if has_rows {
                        block(self, r + half, c, &mut j, &mut nodes);
                    }
                }
                PARTITION_VERT => {
                    block(self, r, c, &mut j, &mut nodes);
                    if has_cols {
                        block(self, r, c + half, &mut j, &mut nodes);
                    }
                }
                _ => {
                    for (dr, dc) in [(0, 0), (0, half), (half, 0), (half, half)] {
                        let (sj, sn) = self.partition(r + dr, c + dc, sub);
                        j += sj;
                        nodes.extend(sn);
                    }
                }
            }
            if p == PARTITION_NONE {
                whole = Some((j, matches!(&nodes[1], Node::Block(d) if d.skip)));
            }
            if best.as_ref().is_none_or(|b| j < b.0) {
                let snapshot = (i + 1 < options.len()).then(|| self.save(&g));
                best = Some((j, nodes, snapshot));
            }
        }
        let (j, nodes, snapshot) = best.expect("an option");
        if let Some(s) = snapshot {
            self.restore(&s);
        }
        (j, nodes)
    }

    /// Chooses the modes and transforms of a block, codes it, and gives its
    /// cost.
    fn block(&mut self, r: usize, c: usize, size: u8) -> (f32, Box<BlockDec>) {
        let f = self.f;
        let g = self.bounds.geom(f, r, c, size);
        let lambda = f.lambda;
        let ymctx = y_mode_ctx(f, &g);
        let tdctx = tx_depth_ctx(f, &g);
        let sctx = skip_ctx(f, &g);

        // Luma: the likeliest modes by prediction error, then coded.
        let mut d = BlockDec::default();
        let candidates = self.luma_candidates(&g, ymctx);
        let start = self.save(&g);
        let mut best: Option<(f32, u8, i8, u8, Coded, Option<Snapshot>)> = None;
        let deepest = max_depth(size);
        let mut tries: Vec<(u8, i8, u8)> = candidates.iter().map(|&(m, a)| (m, a, deepest.min(1))).collect();
        let mut n = 0;
        while n < tries.len() {
            let (mode, angle, depth) = tries[n];
            if n > 0 {
                self.restore(&start);
            }
            d.y_mode = mode;
            d.angle_y = angle;
            d.depth = depth;
            d.tx_size = tx_of_depth(size, depth);
            let mode_bits = self.bits(|w, cdf| {
                write_y_mode(w, cdf, ymctx, size, mode, angle);
                write_tx_depth(w, cdf, size, tdctx, depth);
            });
            let coded = self.code_plane(&g, &d, 0);
            let j = coded.dist + lambda * (coded.bits + mode_bits) as f32;
            if best.as_ref().is_none_or(|b| j < b.0) {
                best = Some((j, mode, angle, depth, coded, None));
                if let Some(b) = &mut best {
                    b.5 = Some(self.save(&g));
                }
            }
            n += 1;
            // Other transform depths for the best mode.
            if n == candidates.len() {
                let (_, m, a, dd, ..) = best.as_ref().expect("a candidate");
                for depth in 0..=deepest {
                    if depth != *dd {
                        tries.push((*m, *a, depth));
                    }
                }
            }
        }
        let (_, mode, angle, depth, mut luma, snapshot) = best.expect("a candidate");
        d.y_mode = mode;
        d.angle_y = angle;
        d.depth = depth;
        d.tx_size = tx_of_depth(size, depth);
        // The chosen mode and depth again, with every transform type.
        if coef::get_tx_set(d.tx_size, false, REDUCED_TX_SET) != coef::TX_SET_DCTONLY {
            self.restore(&start);
            self.all_types = true;
            luma = self.code_plane(&g, &d, 0);
            self.all_types = false;
        } else if let Some(s) = snapshot {
            self.restore(&s);
        }
        let mut dist = luma.dist;
        let mut coef_bits = luma.bits;
        d.txs = luma.txs;

        // Chroma.
        if g.has_chroma {
            let candidates = self.chroma_candidates(&g, &d);
            let start = self.save(&g);
            let mut best: Option<(f32, u8, i8, Coded, Coded, Option<Snapshot>)> = None;
            for (i, &(mode, angle)) in candidates.iter().enumerate() {
                if i > 0 {
                    self.restore(&start);
                }
                d.uv_mode = mode;
                d.angle_uv = angle;
                let mode_bits = self.bits(|w, cdf| write_uv_mode(w, cdf, size, d.y_mode, mode, angle));
                let u = self.code_plane(&g, &d, 1);
                let v = self.code_plane(&g, &d, 2);
                let j = u.dist + v.dist + lambda * (u.bits + v.bits + mode_bits) as f32;
                if best.as_ref().is_none_or(|b| j < b.0) {
                    let snapshot = (i + 1 < candidates.len()).then(|| self.save(&g));
                    best = Some((j, mode, angle, u, v, snapshot));
                }
            }
            let (_, mode, angle, u, v, snapshot) = best.expect("a candidate");
            if let Some(s) = snapshot {
                self.restore(&s);
            }
            d.uv_mode = mode;
            d.angle_uv = angle;
            dist += u.dist + v.dist;
            coef_bits += u.bits + v.bits;
            d.txs.extend(u.txs);
            d.txs.extend(v.txs);
        }

        d.skip = d.txs.iter().all(|t| t.levels.is_empty());
        if d.skip {
            coef_bits = 0;
            d.txs.clear();
        }
        let dd = &d;
        let mode_bits = self.bits(|w, cdf| {
            w.symbol(dd.skip as usize, &mut cdf.skip[sctx]);
            write_y_mode(w, cdf, ymctx, size, dd.y_mode, dd.angle_y);
            if g.has_chroma {
                write_uv_mode(w, cdf, size, dd.y_mode, dd.uv_mode, dd.angle_uv);
            }
            write_tx_depth(w, cdf, size, tdctx, dd.depth);
        });

        // What the blocks after this one read.
        let info = BlockInfo {
            size,
            skip: d.skip,
            y_mode: d.y_mode,
            uv_mode: d.uv_mode,
            tx_size: d.tx_size,
            ..BlockInfo::default()
        };
        let rows = g.bh4.min(f.mi_rows - r);
        let cols = g.bw4.min(f.mi_cols - c);
        for y in 0..rows {
            for x in 0..cols {
                f.grid.set(r + y, c + x, info);
                f.inter_tx.set((r + y) * f.mi_cols + c + x, d.tx_size);
            }
        }
        (dist + lambda * (mode_bits + coef_bits) as f32, Box::new(d))
    }

    /// Intra prediction parameters of a transform block (or of a whole
    /// block, to rank modes), as the decoder sets them.
    #[allow(clippy::too_many_arguments)]
    fn intra_params(
        &self,
        g: &Geom,
        plane: usize,
        mode: u8,
        angle: i8,
        log2w: u32,
        log2h: u32,
        x: usize,
        y: usize,
    ) -> IntraParams {
        let f = self.f;
        let (sx, sy) = f.ss(plane);
        let (w4, h4) = (1isize << (log2w - 2), 1isize << (log2h - 2));
        // The transform block's place in the superblock, in 4x4 units of the plane.
        let row = ((y << sy) >> 2) & 15;
        let col = ((x << sx) >> 2) & 15;
        let (sub_row, sub_col) = ((row >> sy) as isize, (col >> sx) as isize);
        let base_x = (g.c >> sx) * 4;
        let base_y = (g.r >> sy) * 4;
        let (avail_l, avail_u) = if plane == 0 { (g.avail_l, g.avail_u) } else { (g.avail_l_chroma, g.avail_u_chroma) };
        IntraParams {
            mode,
            log2w,
            log2h,
            have_left: avail_l || x > base_x,
            have_above: avail_u || y > base_y,
            have_above_right: self.is_decoded(plane, sub_row - 1, sub_col + w4),
            have_below_left: self.is_decoded(plane, sub_row + h4, sub_col - 1),
            max_x: ((f.mi_cols * 4) >> sx) - 1,
            max_y: ((f.mi_rows * 4) >> sy) - 1,
            angle_delta: angle as i32,
            filter_intra: None,
            enable_intra_edge_filter: true,
            filter_type: self.filter_type(g, plane),
            bit_depth: 8,
        }
    }

    /// `get_filter_type`.
    fn filter_type(&self, g: &Geom, plane: usize) -> bool {
        let f = self.f;
        let smooth = |r: usize, c: usize| {
            if r >= f.mi_rows || c >= f.mi_cols {
                return false;
            }
            let i = f.grid.get(r, c);
            let mode = if plane == 0 { i.y_mode } else { i.uv_mode };
            matches!(mode, SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED)
        };
        let mut above = false;
        let mut left = false;
        if if plane == 0 { g.avail_u } else { g.avail_u_chroma } {
            let mut r = g.r as isize - 1;
            let mut c = g.c;
            if plane > 0 {
                if g.c & 1 == 0 {
                    c += 1;
                }
                if g.r & 1 == 1 {
                    r -= 1;
                }
            }
            above = r >= 0 && smooth(r as usize, c);
        }
        if if plane == 0 { g.avail_l } else { g.avail_l_chroma } {
            let mut c = g.c as isize - 1;
            let mut r = g.r;
            if plane > 0 {
                if g.c & 1 == 1 {
                    c -= 1;
                }
                if g.r & 1 == 0 {
                    r += 1;
                }
            }
            left = c >= 0 && smooth(r, c as usize);
        }
        above || left
    }

    /// Sum of absolute transformed differences between the source and the
    /// prediction in `rec` over a `w` x `h` area of a plane.
    fn satd(&mut self, plane: usize, x: usize, y: usize, w: usize, h: usize) -> u32 {
        let f = self.f;
        let src = f.src[plane];
        for i in 0..h {
            // SAFETY: This tile's own samples.
            let p = unsafe { f.rec[plane].row(x, y + i, w) };
            let s = &src.row(y + i)[x..x + w];
            for j in 0..w {
                self.res[i * w + j] = s[j] as i32 - p[j] as i32;
            }
        }
        fwd::satd(&self.res[..w * h], w, w, h)
    }

    /// The luma modes worth coding: each mode predicted over the whole
    /// block and ranked by its error and bits.
    fn luma_candidates(&mut self, g: &Geom, ymctx: (usize, usize)) -> Vec<(u8, i8)> {
        let f = self.f;
        let size = g.size;
        let (log2w, log2h) = (MI_W_LOG2[size as usize] as u32 + 2, MI_H_LOG2[size as usize] as u32 + 2);
        let (x, y) = (g.c * 4, g.r * 4);
        let (w, h) = (1 << log2w, 1 << log2h);
        let lambda = f.lambda.sqrt() * 16.0 / 256.0;
        let score = |t: &mut Self, mode: u8, angle: i8| {
            let p = t.intra_params(g, 0, mode, angle, log2w, log2h, x, y);
            intra::predict(&f.rec[0], x, y, &p);
            let bits = t.bits(|w, cdf| write_y_mode(w, cdf, ymctx, size, mode, angle));
            t.satd(0, x, y, w, h) as f32 + lambda * bits as f32
        };
        let mut ranked: Vec<(f32, u8, i8)> = (0..=PAETH_PRED).map(|m| (score(self, m, 0), m, 0)).collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        if size >= BLOCK_8X8 {
            let directional: Vec<u8> = ranked.iter().filter(|c| is_directional(c.1)).take(2).map(|c| c.1).collect();
            for m in directional {
                for a in [-3i8, -2, -1, 1, 2, 3] {
                    ranked.push((score(self, m, a), m, a));
                }
            }
            ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        ranked.iter().take(3).map(|c| (c.1, c.2)).collect()
    }

    /// The chroma modes worth coding, ranked as luma's are.
    fn chroma_candidates(&mut self, g: &Geom, d: &BlockDec) -> Vec<(u8, i8)> {
        let f = self.f;
        let size = g.size;
        let psize = SUBSAMPLED_SIZE[size as usize][1][1];
        let (log2w, log2h) = (MI_W_LOG2[psize as usize] as u32 + 2, MI_H_LOG2[psize as usize] as u32 + 2);
        let (x, y) = ((g.c >> 1) * 4, (g.r >> 1) * 4);
        let (w, h) = (1 << log2w, 1 << log2h);
        let lambda = f.lambda.sqrt() * 16.0 / 256.0;
        let y_mode = d.y_mode;
        let score = |t: &mut Self, mode: u8, angle: i8| {
            let mut s = 0;
            for plane in 1..3 {
                let p = t.intra_params(g, plane, mode, angle, log2w, log2h, x, y);
                intra::predict(&f.rec[plane], x, y, &p);
                s += t.satd(plane, x, y, w, h);
            }
            let bits = t.bits(|w, cdf| write_uv_mode(w, cdf, size, y_mode, mode, angle));
            s as f32 + lambda * bits as f32
        };
        let mut ranked: Vec<(f32, u8, i8)> = (0..=PAETH_PRED).map(|m| (score(self, m, 0), m, 0)).collect();
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        if size >= BLOCK_8X8 && is_directional(ranked[0].1) {
            let m = ranked[0].1;
            for a in [-3i8, -2, -1, 1, 2, 3] {
                ranked.push((score(self, m, a), m, a));
            }
            ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        ranked.iter().take(2).map(|c| (c.1, c.2)).collect()
    }

    /// Predicts, transforms, quantizes and reconstructs the transform
    /// blocks of a plane of a block, choosing each luma transform type.
    fn code_plane(&mut self, g: &Geom, d: &BlockDec, plane: usize) -> Coded {
        let f = self.f;
        let (sx, sy) = f.ss(plane);
        let tx = if plane == 0 { d.tx_size } else { uv_tx(g.size) };
        let (tw, th) = (tx_w(tx), tx_h(tx));
        let (mode, angle) = if plane == 0 { (d.y_mode, d.angle_y) } else { (d.uv_mode, d.angle_uv) };
        let (vw, vh) = f.visible(plane);
        let mut out = Coded { dist: 0.0, bits: 0, txs: Vec::new() };
        let blocks: Vec<_> = tx_blocks(f, g, plane, tx).collect();
        for (x, y, _, _) in blocks {
            let (log2w, log2h) = (TX_W_LOG2[tx as usize] as u32, TX_H_LOG2[tx as usize] as u32);
            let p = self.intra_params(g, plane, mode, angle, log2w, log2h, x, y);
            intra::predict(&f.rec[plane], x, y, &p);
            let src = f.src[plane];
            for i in 0..th {
                // SAFETY: This tile's own samples.
                let pr = unsafe { f.rec[plane].row(x, y + i, tw) };
                let s = &src.row(y + i)[x..x + tw];
                for j in 0..tw {
                    self.res[i * tw + j] = s[j] as i32 - pr[j] as i32;
                }
            }
            let b = coef_block(f, g, d, plane, x, y, tx);
            let (t, bits) = self.quantize(&b);
            out.bits += bits;
            if !t.levels.is_empty() {
                self.dequantize(&b, &t);
                itx::reconstruct(&f.rec[plane], x, y, &mut self.dq[..], tx, t.tx_type, false, 8, t.levels.len());
            }
            // Squared error over what is shown.
            let (w, h) = (tw.min(vw.saturating_sub(x)), th.min(vh.saturating_sub(y)));
            let mut sse = 0u64;
            for i in 0..h {
                // SAFETY: This tile's own samples.
                let pr = unsafe { f.rec[plane].row(x, y + i, w) };
                let s = &src.row(y + i)[x..x + w];
                for j in 0..w {
                    let e = s[j] as i32 - pr[j] as i32;
                    sse += (e * e) as u64;
                }
            }
            out.dist += sse as f32;
            self.ctx.update(plane, x >> 2, y >> 2, tx, &t.levels);
            // What the loop filter and the blocks after it read.
            let (step_x, step_y) = (tw >> 2, th >> 2);
            let (row, col) = ((y << sy) >> 2, (x << sx) >> 2);
            let (sub_row, sub_col) = ((row & 15) >> sy, (col & 15) >> sx);
            for i in 0..step_y {
                let rr = (row >> sy) + i;
                for j in 0..step_x {
                    let cc = (col >> sx) + j;
                    if rr < f.lf_rows[plane] && cc < f.lf_cols[plane] {
                        f.lf_tx[plane].set(rr * f.lf_cols[plane] + cc, tx);
                    }
                }
                let by = sub_row + i + 1;
                if by < BD {
                    for j in 0..step_x {
                        let bx = sub_col + j + 1;
                        if bx < BD {
                            self.decoded[plane][by] |= 1 << bx;
                        }
                    }
                }
            }
            out.txs.push(t);
        }
        out
    }

    /// Chooses the transform type and levels of the residual in `res`
    /// with the least cost, and gives its bits.
    fn quantize(&mut self, b: &CoefBlock) -> (TxDec, u32) {
        let f = self.f;
        let tx = b.tx_size;
        let (tw, th) = (tx_w(tx), tx_h(tx));
        let (cw, ch) = (tw.min(32), th.min(32));
        let energy: f32 = self.res[..tw * th].iter().map(|&v| (v * v) as f32).sum();
        let scale = fwd::scale2(tx);
        let inv_scale = 1.0 / scale;
        let dq_shift = match tx {
            TX_32X32 | TX_16X32 | TX_32X16 | TX_16X64 | TX_64X16 => 1,
            TX_64X64 | TX_32X64 | TX_64X32 => 2,
            _ => 0,
        };
        let staged;
        let types: &[u8] = if b.plane > 0 {
            &[0xff]
        } else {
            let set = coef::get_tx_set(tx, false, REDUCED_TX_SET);
            if set == coef::TX_SET_DCTONLY {
                &[DCT_DCT]
            } else if !self.all_types {
                // While modes are searched: DCT, identity and the one the mode suggests.
                let t = MODE_TO_TXFM[b.y_mode as usize];
                staged = [DCT_DCT, IDTX, t];
                &staged[..if t == DCT_DCT { 2 } else { 3 }]
            } else if set == coef::TX_SET_INTRA_1 {
                &[DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST, IDTX, V_DCT, H_DCT]
            } else {
                &[DCT_DCT, ADST_DCT, DCT_ADST, ADST_ADST, IDTX]
            }
        };
        let lambda = if b.plane > 0 { f.lambda * CHROMA_LAMBDA } else { f.lambda };
        // All zero.
        let zero_bits = {
            let cc = self.ctx.coef(b.plane, &mut self.tx_types, &mut self.lv[..]);
            let mut counter = Counter::default();
            let mut lv = [0u8; LEVELS];
            write_coeffs(&mut counter, &mut self.cost_cdf, b, &cc, DCT_DCT, &[], &mut lv);
            counter.bits
        };
        let mut best = (energy + lambda * zero_bits as f32, TxDec::default(), zero_bits);
        for &t in types {
            let tx_type = if t == 0xff { coef::compute_tx_type(b, &self.tx_types) } else { t };
            fwd::forward(&self.res[..tw * th], tx, tx_type, &mut self.coefs[..]);
            let scan = coef::get_scan(tx, tx_type);
            let mut levels = vec![0i32; cw * ch];
            let mut dist = energy;
            let mut eob = 0;
            for (c, &pos) in scan.iter().enumerate() {
                let pos = pos as usize;
                let v = self.coefs[pos];
                let step = if pos == 0 { f.dc_q } else { f.ac_q };
                let a = v.abs() * (1 << dq_shift) as f32 / step as f32;
                let level = (a + 0.5 - DEADZONE).max(0.0) as u32;
                if level > 0 {
                    // The dequantized value the decoder will use.
                    let deq = ((level.wrapping_mul(step as u32) & 0xFFFFFF) >> dq_shift) as f32;
                    let e = v.abs() - deq;
                    dist += (e * e - v * v) * inv_scale;
                    levels[c] = if v < 0.0 { -(level as i32) } else { level as i32 };
                    eob = c + 1;
                }
            }
            if eob == 0 {
                continue;
            }
            levels.truncate(eob);
            let bits = {
                let cc = self.ctx.coef(b.plane, &mut self.tx_types, &mut self.lv[..]);
                let mut counter = Counter::default();
                let mut lv = [0u8; LEVELS];
                write_coeffs(&mut counter, &mut self.cost_cdf, b, &cc, tx_type, &levels, &mut lv);
                counter.bits
            };
            let j = dist.max(0.0) + lambda * bits as f32;
            if j < best.0 {
                best = (j, TxDec { tx_type, levels }, bits);
            }
        }
        if b.plane == 0 {
            let t = if best.1.levels.is_empty() { DCT_DCT } else { best.1.tx_type };
            coef::fill_tx_types(&mut self.tx_types, b, t);
        }
        (best.1, best.2)
    }

    /// The decoder's dequantized coefficients of a transform block, in `dq`.
    fn dequantize(&mut self, b: &CoefBlock, t: &TxDec) {
        let tx = b.tx_size;
        let bwl = TX_W_LOG2[tx as usize].min(5) as usize;
        let (cw, ch) = (1usize << bwl, tx_h(tx).min(32));
        self.dq[..cw * ch].fill(0);
        let dq_shift = match tx {
            TX_32X32 | TX_16X32 | TX_32X16 | TX_16X64 | TX_64X16 => 1,
            TX_64X64 | TX_32X64 | TX_64X32 => 2,
            _ => 0,
        };
        let scan = coef::get_scan(tx, t.tx_type);
        let max = 1u32 << 15;
        for (c, &l) in t.levels.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let pos = scan[c] as usize;
            let step = if pos == 0 { b.dc_quant } else { b.ac_quant } as u32;
            let q = l.unsigned_abs() & 0xFFFFF;
            let mag = (q.wrapping_mul(step) & 0xFFFFFF) >> dq_shift;
            self.dq[pos] = if l < 0 { -(mag.min(max) as i32) } else { mag.min(max - 1) as i32 };
        }
    }
}

/// How far below one half a value's fraction must reach to round up.
const DEADZONE: f32 = 0.1;

/// Chroma's rate weight against luma's: its errors count for more.
const CHROMA_LAMBDA: f32 = 0.6;

/// Blocks cheaper whole than this many bits (in 1/256) are not split.
const CHEAP_BITS: f32 = 128.0 * 256.0;
