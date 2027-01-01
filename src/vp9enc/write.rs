//! Codes a tile: partitions, mode info and tokens, from the mode info grid
//! and the levels the search left.

use super::bool::Sink;
use super::frame::*;
use super::mvref::Neighbours;
use super::probs::{self, Probs};
use super::tables::*;
use super::tokens;

/// Calls `f(node, bit)` along the path of `value` in `tree`.
pub(super) fn tree_path(tree: &[i8], value: u8, mut f: impl FnMut(usize, bool)) {
    fn find(tree: &[i8], n: usize, value: u8, path: &mut [(u8, bool); 16], depth: usize) -> Option<usize> {
        for bit in 0..2 {
            let t = tree[n + bit];
            path[depth] = ((n >> 1) as u8, bit == 1);
            if t <= 0 {
                if (-t) as u8 == value {
                    return Some(depth + 1);
                }
            } else if let Some(d) = find(tree, t as usize, value, path, depth + 1) {
                return Some(d);
            }
        }
        None
    }
    let mut path = [(0u8, false); 16];
    let len = find(tree, 0, value, &mut path, 0).expect("value in tree");
    for &(node, bit) in &path[..len] {
        f(node as usize, bit);
    }
}

/// Cost in 1/512 bit of `value` in `tree` with the probabilities at `probs`.
pub(super) fn tree_cost(tree: &[i8], value: u8, probs: &[u8]) -> u32 {
    let mut c = 0;
    tree_path(tree, value, |node, bit| c += super::bool::cost(bit, probs[node]));
    c
}

fn write_tree(s: &mut impl Sink, tree: &[i8], value: u8, p: &Probs, at: usize) {
    tree_path(tree, value, |node, bit| s.put_ctx(bit, &p.0, at + node));
}

fn write_tree_fixed(s: &mut impl Sink, tree: &[i8], value: u8, probs: &[u8]) {
    tree_path(tree, value, |node, bit| s.put(bit, probs[node]));
}

/// Frame-wide facts the tile writer needs.
pub(super) struct FrameView<'a> {
    pub key: bool,
    pub probs: &'a Probs,
    pub grid: &'a [Mi],
    pub prev: Option<&'a [Mi]>,
    pub mi_rows: usize,
    pub mi_cols: usize,
    pub lossless: bool,
}

/// Columns of tile `tile` in 8x8 units.
pub(super) fn tile_bounds(tile: usize, log2: usize, mi_cols: usize) -> (usize, usize) {
    let sbs = mi_cols.div_ceil(8);
    let off = |t: usize| (((t * sbs) >> log2) << 3).min(mi_cols);
    (off(tile), off(tile + 1))
}

/// Skip context, transform size context and the rest from the neighbours.
pub(super) struct Around {
    pub above: Option<Mi>,
    pub left: Option<Mi>,
}

impl Around {
    pub fn new(grid: &(impl Grid + ?Sized), mi_cols: usize, r: usize, c: usize, col_start: usize) -> Self {
        Self {
            above: (r > 0).then(|| grid.mi((r - 1) * mi_cols + c)),
            left: (c > col_start).then(|| grid.mi(r * mi_cols + c - 1)),
        }
    }

    pub fn skip_ctx(&self) -> usize {
        self.above.is_some_and(|m| m.skip) as usize + self.left.is_some_and(|m| m.skip) as usize
    }

    pub fn tx_ctx(&self, max_tx: u8) -> usize {
        let mut above = self.above.map_or(max_tx, |m| if m.skip { max_tx } else { m.tx });
        let mut left = self.left.map_or(max_tx, |m| if m.skip { max_tx } else { m.tx });
        if self.left.is_none() {
            left = above;
        }
        if self.above.is_none() {
            above = left;
        }
        (above + left > max_tx) as usize
    }

    pub fn is_inter_ctx(&self) -> usize {
        match (self.above, self.left) {
            (Some(a), Some(l)) => {
                let (ai, li) = (!a.is_inter(), !l.is_inter());
                if ai && li { 3 } else { (ai || li) as usize }
            }
            (Some(m), None) | (None, Some(m)) => 2 * !m.is_inter() as usize,
            (None, None) => 0,
        }
    }

    /// Context of `single_ref_p1` when no block uses compound prediction.
    pub fn ref_ctx(&self) -> usize {
        let last = |m: &Mi| (m.ref_frame == LAST_FRAME) as usize;
        match (self.above, self.left) {
            (Some(a), Some(l)) => match (a.is_inter(), l.is_inter()) {
                (false, false) => 2,
                (true, false) => 4 * last(&a),
                (false, true) => 4 * last(&l),
                (true, true) => 2 * last(&a) + 2 * last(&l),
            },
            (Some(m), None) | (None, Some(m)) => {
                if m.is_inter() {
                    4 * last(&m)
                } else {
                    2
                }
            }
            (None, None) => 2,
        }
    }

    /// Context of `single_ref_p2`, GOLDEN or ALTREF, when no block uses
    /// compound prediction.
    pub fn ref_ctx2(&self) -> usize {
        let golden = |m: &Mi| (m.ref_frame == GOLDEN_FRAME) as usize;
        match (self.above, self.left) {
            (Some(a), Some(l)) => match (a.is_inter(), l.is_inter()) {
                (false, false) => 2,
                (true, false) | (false, true) => {
                    let m = if a.is_inter() { a } else { l };
                    if m.ref_frame == LAST_FRAME { 3 } else { 4 * golden(&m) }
                }
                (true, true) => match (a.ref_frame == LAST_FRAME, l.ref_frame == LAST_FRAME) {
                    (true, true) => 3,
                    (true, false) => 4 * golden(&l),
                    (false, true) => 4 * golden(&a),
                    (false, false) => 2 * golden(&a) + 2 * golden(&l),
                },
            },
            (Some(m), None) | (None, Some(m)) => {
                if !m.is_inter() || m.ref_frame == LAST_FRAME {
                    2
                } else {
                    4 * golden(&m)
                }
            }
            (None, None) => 2,
        }
    }

    /// Above and left modes of intra frames.
    pub fn kf_modes(&self) -> (usize, usize) {
        (self.above.map_or(0, |m| m.y_mode as usize), self.left.map_or(0, |m| m.y_mode as usize))
    }
}

/// The transform size of chroma for a block of `bsize` with luma `tx`.
pub(super) fn uv_tx(bsize: u8, tx: u8) -> u8 {
    tx.min(bsl(bsize) as u8)
}

/// The largest transform size of a block.
pub(super) fn max_tx(bsize: u8) -> u8 {
    (bsl(bsize) as u8 + 1).min(3)
}

/// Writes one tile. `levels` holds, per coded block in order, each visible
/// transform block's end of block and levels.
pub(super) struct TileWriter<'a, S: Sink> {
    pub s: &'a mut S,
    pub f: &'a FrameView<'a>,
    pub col_start: usize,
    pub col_end: usize,
    above_part: Vec<u8>,
    left_part: [u8; 8],
    above_nz: [Vec<u8>; 3],
    left_nz: [[u8; 16]; 3],
}

impl<'a, S: Sink> TileWriter<'a, S> {
    pub fn new(s: &'a mut S, f: &'a FrameView<'a>, col_start: usize, col_end: usize) -> Self {
        let cols = f.mi_cols.div_ceil(8) * 8 + 8;
        Self {
            s,
            f,
            col_start,
            col_end,
            above_part: vec![0; cols],
            left_part: [0; 8],
            above_nz: [vec![0; cols * 2], vec![0; cols], vec![0; cols]],
            left_nz: [[0; 16]; 3],
        }
    }

    /// Writes one row of superblocks, reading levels from `levels`.
    pub fn sb_row(&mut self, sb_row: usize, levels: &[i16]) {
        self.left_part = [0; 8];
        self.left_nz = [[0; 16]; 3];
        let mut pos = 0;
        for c in (self.col_start..self.col_end).step_by(8) {
            self.partition(sb_row * 8, c, 3, levels, &mut pos);
        }
        debug_assert_eq!(pos, levels.len());
    }

    fn partition(&mut self, r: usize, c: usize, bsl: usize, levels: &[i16], pos: &mut usize) {
        let f = self.f;
        if r >= f.mi_rows || c >= f.mi_cols {
            return;
        }
        let n8 = 1usize << bsl;
        let half = n8 >> 1;
        let bsize = square(bsl);
        let coded = f.grid[r * f.mi_cols + c].bsize;
        // NONE, HORZ (two wide halves), VERT (two tall halves) or SPLIT.
        let value = match bsize - coded.min(bsize) {
            0 => 0,
            1 if bsl > 0 => 1,
            2 if bsl > 0 => 2,
            _ => 3,
        };
        let split = value == 3;
        // 8x8 blocks code theirs too (always PARTITION_NONE here).
        {
            let has_rows = r + half < f.mi_rows;
            let has_cols = c + half < f.mi_cols;
            let mut above = 0;
            let mut left = 0;
            for i in 0..n8 {
                above |= self.above_part[c + i];
                left |= self.left_part[(r + i) & 7];
            }
            let boffset = 3 - bsl;
            let ctx = bsl * 4 + (((left >> boffset) & 1) as usize) * 2 + ((above >> boffset) & 1) as usize;
            let probs: &[u8] = if f.key { &KF_PARTITION_PROBS[ctx] } else { &f.probs.0[probs::PARTITION + ctx * 3..] };
            let put = |s: &mut S, bit: bool, node: usize| {
                if f.key {
                    s.put(bit, probs[node]);
                } else {
                    s.put_ctx(bit, &f.probs.0, probs::PARTITION + ctx * 3 + node);
                }
            };
            if has_rows && has_cols {
                tree_path(&PARTITION_TREE, value, |node, bit| put(self.s, bit, node));
            } else if has_cols {
                debug_assert!(split);
                put(self.s, true, 1);
            } else if has_rows {
                debug_assert!(split);
                put(self.s, true, 2);
            } else {
                debug_assert!(split);
            }
        }
        if split {
            for (dr, dc) in [(0, 0), (0, half), (half, 0), (half, half)] {
                self.partition(r + dr, c + dc, bsl - 1, levels, pos);
            }
        } else {
            self.block(r, c, coded, levels, pos);
            if value == 1 && r + half < f.mi_rows {
                self.block(r + half, c, coded, levels, pos);
            } else if value == 2 && c + half < f.mi_cols {
                self.block(r, c + half, coded, levels, pos);
            }
            let (w8, h8) = dims8(coded);
            for i in 0..n8 {
                self.above_part[c + i] = 15u8 >> (w8.trailing_zeros() + 1);
                self.left_part[(r + i) & 7] = 15u8 >> (h8.trailing_zeros() + 1);
            }
        }
    }

    fn block(&mut self, r: usize, c: usize, bsize: u8, levels: &[i16], pos: &mut usize) {
        let f = self.f;
        let mi = f.grid[r * f.mi_cols + c];
        let around = Around::new(f.grid, f.mi_cols, r, c, self.col_start);
        let p = f.probs;
        let max = max_tx(bsize);
        self.s.put_ctx(mi.skip, &p.0, probs::SKIP + around.skip_ctx());
        if !f.key {
            self.s.put_ctx(mi.is_inter(), &p.0, probs::IS_INTER + around.is_inter_ctx());
        }
        // Lossless frames use 4x4 transforms only, and say nothing of them.
        if !f.lossless && (!mi.skip || !mi.is_inter()) {
            write_tree(self.s, TX_TREES[max as usize - 1], mi.tx, p, probs::tx(max as usize, around.tx_ctx(max)));
        }
        if f.key {
            let (a, l) = around.kf_modes();
            write_tree_fixed(self.s, &INTRA_MODE_TREE, mi.y_mode, &KF_Y_MODE_PROBS[a][l]);
            write_tree_fixed(self.s, &INTRA_MODE_TREE, mi.uv_mode, &KF_UV_MODE_PROBS[mi.y_mode as usize]);
        } else if !mi.is_inter() {
            const SIZE_GROUP: [usize; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3];
            write_tree(self.s, &INTRA_MODE_TREE, mi.y_mode, p, probs::Y_MODE + SIZE_GROUP[bsize as usize] * 9);
            write_tree(self.s, &INTRA_MODE_TREE, mi.uv_mode, p, probs::UV_MODE + mi.y_mode as usize * 9);
        } else {
            self.s.put_ctx(mi.ref_frame != LAST_FRAME, &p.0, probs::SINGLE_REF + around.ref_ctx() * 2);
            if mi.ref_frame != LAST_FRAME {
                self.s.put_ctx(mi.ref_frame == ALTREF_FRAME, &p.0, probs::SINGLE_REF + around.ref_ctx2() * 2 + 1);
            }
            let n = Neighbours {
                grid: f.grid,
                prev: f.prev,
                mi_cols: f.mi_cols,
                mi_rows: f.mi_rows,
                col_start: self.col_start,
                col_end: self.col_end,
            };
            let cand = n.candidates(r, c, bsize, mi.ref_frame);
            write_tree(self.s, &INTER_MODE_TREE, mi.y_mode - NEARESTMV, p, probs::INTER_MODE + cand.mode_ctx as usize * 3);
            debug_assert!(mi.y_mode != NEARESTMV || mi.mv == cand.nearest);
            debug_assert!(mi.y_mode != NEARMV || mi.mv == cand.near);
            if mi.y_mode == NEWMV {
                write_mv(self.s, p, mi.mv, cand.nearest);
            }
        }
        self.residual(r, c, bsize, &mi, levels, pos);
    }

    fn residual(&mut self, r: usize, c: usize, bsize: u8, mi: &Mi, levels: &[i16], pos: &mut usize) {
        let f = self.f;
        let (w8, h8) = dims8(bsize);
        for plane in 0..3 {
            let ss = (plane > 0) as usize;
            let tx = if plane > 0 { uv_tx(bsize, mi.tx) } else { mi.tx } as usize;
            let step = 1usize << tx;
            let (pw, ph) = ((w8 * 2) >> ss, (h8 * 2) >> ss);
            let (bx, by) = ((c * 2) >> ss, (r * 2) >> ss);
            let (max_x, max_y) = ((f.mi_cols * 2) >> ss, (f.mi_rows * 2) >> ss);
            let intra = !mi.is_inter() && !f.lossless;
            let tx_type = if plane == 0 && intra && tx < 3 { MODE_TX_TYPE[mi.y_mode as usize] } else { 0 };
            let scan = tokens::scan(tx, tx_type);
            let at = probs::coef(tx, ss, mi.is_inter() as usize, 0, 0);
            for y in (0..ph).step_by(step) {
                for x in (0..pw).step_by(step) {
                    let (x4, y4) = (bx + x, by + y);
                    let mut nonzero = 0;
                    if x4 < max_x && y4 < max_y && !mi.skip {
                        let above = &self.above_nz[plane][x4..(x4 + step).min(max_x)];
                        let ly = y4 & (15 >> ss);
                        let left = &self.left_nz[plane][ly..ly + step.min(max_y - y4)];
                        let ctx0 = tokens::first_ctx(above, left);
                        let eob = levels[*pos] as usize;
                        let coded = &levels[*pos + 1..*pos + 1 + eob];
                        *pos += 1 + eob;
                        nonzero = tokens::write(self.s, f.probs, at, scan, coded, ctx0) as u8;
                    }
                    self.above_nz[plane][x4..x4 + step].fill(nonzero);
                    let ly = y4 & (15 >> ss);
                    self.left_nz[plane][ly..ly + step].fill(nonzero);
                }
            }
        }
    }
}

/// Codes `mv - best` (both at quarter precision).
pub(super) fn write_mv(s: &mut impl Sink, p: &Probs, mv: Mv, best: Mv) {
    let (dr, dc) = (mv.row as i32 - best.row as i32, mv.col as i32 - best.col as i32);
    let joint = (dc != 0) as u8 | (((dr != 0) as u8) << 1);
    write_tree(s, &MV_JOINT_TREE, joint, p, probs::MV_JOINT);
    if dr != 0 {
        write_mv_component(s, p, dr, 0);
    }
    if dc != 0 {
        write_mv_component(s, p, dc, 1);
    }
}

/// Class and offset of a vector component's magnitude minus one.
pub(super) fn mv_class(offset: u32) -> (u8, u32) {
    let class = if offset >= 2 * 4096 { 10 } else if offset < 16 { 0 } else { (31 - (offset >> 3).leading_zeros()) as u8 };
    let base = if class == 0 { 0 } else { 2u32 << (class + 2) };
    (class, offset - base)
}

pub(super) fn write_mv_component(s: &mut impl Sink, p: &Probs, v: i32, comp: usize) {
    s.put_ctx(v < 0, &p.0, probs::MV_SIGN + comp);
    let offset = v.unsigned_abs() - 1;
    let (class, rest) = mv_class(offset);
    write_tree(s, &MV_CLASS_TREE, class, p, probs::MV_CLASS + comp * 10);
    let (d, fr) = (rest >> 3, ((rest >> 1) & 3) as u8);
    debug_assert!(rest & 1 == 1, "quarter precision vectors only");
    if class == 0 {
        s.put_ctx(d != 0, &p.0, probs::MV_CLASS0_BIT + comp);
        write_tree(s, &MV_FR_TREE, fr, p, probs::MV_CLASS0_FR + (comp * 2 + d as usize) * 3);
    } else {
        for i in 0..class as usize {
            s.put_ctx((d >> i) & 1 != 0, &p.0, probs::MV_BITS + comp * 10 + i);
        }
        write_tree(s, &MV_FR_TREE, fr, p, probs::MV_FR + comp * 3);
    }
}
