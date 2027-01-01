//! A tile column: partitions, mode info, motion vector prediction and
//! tokens, each block reconstructed as it is read.

use super::adapt::{self, Counts};
use super::bool::BoolReader;
use super::header::{COMPOUND_REFERENCE, REFERENCE_MODE_SELECT, TX_MODE_SELECT};
use super::recon;
use super::tables::*;
use super::{Fail, FrameShared, Mi, Mv};
use crate::vp9::intra::DC_PRED;
use crate::vp9::probs;
use crate::vp9::tables::*;
use crate::vp9::Pixel;

pub(super) const NEARESTMV: u8 = 10;
pub(super) const NEARMV: u8 = 11;
pub(super) const ZEROMV: u8 = 12;
pub(super) const NEWMV: u8 = 13;

const PARTITION_NONE: u8 = 0;
const PARTITION_HORZ: u8 = 1;
const PARTITION_VERT: u8 = 2;
const PARTITION_SPLIT: u8 = 3;

const SEG_LVL_REF_FRAME: usize = 2;
const SEG_LVL_SKIP: usize = 3;

const MV_BORDER: i32 = 128;
const REF_BORDER: i32 = (160 - 4) << 3;

/// What a block sees around it.
struct Around {
    avail_u: bool,
    avail_l: bool,
    above: Mi,
    left: Mi,
}

impl Around {
    fn above_ref(&self) -> [i8; 2] {
        if self.avail_u { self.above.ref_frame } else { [0, -1] }
    }

    fn left_ref(&self) -> [i8; 2] {
        if self.avail_l { self.left.ref_frame } else { [0, -1] }
    }
}

/// The motion vector candidates of one reference.
#[derive(Clone, Copy, Default)]
struct Refs {
    list: [Mv; 2],
    count: usize,
}

impl Refs {
    fn add(&mut self, mv: Mv) {
        if self.count < 2 && (self.count == 0 || mv != self.list[0]) {
            self.list[self.count] = mv;
            self.count += 1;
        }
    }
}

pub(super) struct Tile<'a, 'b, P: Pixel> {
    f: &'b FrameShared<'a, P>,
    r: BoolReader<'a>,
    pub counts: Counts,
    col_start: usize,
    col_end: usize,
    above_partition: Vec<u8>,
    above_seg_pred: Vec<u8>,
    above_nonzero: [Vec<u8>; 3],
    left_partition: [u8; 8],
    left_seg_pred: [u8; 8],
    left_nonzero: [[u8; 16]; 3],
    coef: Box<[i32; 1024]>,
    token_cache: Box<[u8; 1024]>,
    mc: Box<recon::McScratch>,
    mode_ctx: usize,
}

impl<'a, 'b, P: Pixel> Tile<'a, 'b, P> {
    pub fn new(f: &'b FrameShared<'a, P>, col_start: usize, col_end: usize) -> Self {
        let cols = (col_end - col_start).next_multiple_of(8) + 8;
        Self {
            f,
            r: BoolReader::empty(),
            counts: adapt::counts(),
            col_start,
            col_end,
            above_partition: vec![0; cols],
            above_seg_pred: vec![0; cols],
            above_nonzero: std::array::from_fn(|_| vec![0; cols * 2 + 16]),
            left_partition: [0; 8],
            left_seg_pred: [0; 8],
            left_nonzero: [[0; 16]; 3],
            coef: Box::new([0; 1024]),
            token_cache: Box::new([0; 1024]),
            mc: recon::McScratch::new(),
            mode_ctx: 0,
        }
    }

    /// Decodes the superblock rows `rows` (in 8x8 units) of this tile
    /// column from `data`, calling `done` after each.
    pub fn rows(&mut self, data: &'a [u8], rows: std::ops::Range<usize>, mut done: impl FnMut(usize)) -> Result<(), Fail> {
        if rows.is_empty() || self.col_start == self.col_end {
            return Ok(());
        }
        self.r = BoolReader::new(data).ok_or(Fail)?;
        for r in rows.step_by(8) {
            self.left_partition = [0; 8];
            self.left_seg_pred = [0; 8];
            self.left_nonzero = [[0; 16]; 3];
            for c in (self.col_start..self.col_end).step_by(8) {
                self.partition(r, c, BLOCK_64X64)?;
            }
            if self.r.overrun() {
                return Err(Fail);
            }
            done(r / 8);
        }
        Ok(())
    }

    #[inline(always)]
    fn read(&mut self, at: usize) -> bool {
        let bit = self.r.read(self.f.fc.0[at]);
        self.counts[at][bit as usize] += 1;
        bit
    }

    /// A tree-coded value whose node probabilities start at `at`, counted.
    fn tree(&mut self, tree: &[i8], at: usize) -> u8 {
        let mut n = 0i8;
        loop {
            let bit = self.read(at + (n as usize >> 1));
            n = tree[n as usize + bit as usize];
            if n <= 0 {
                return (-n) as u8;
            }
        }
    }

    fn partition(&mut self, r: usize, c: usize, bsize: u8) -> Result<(), Fail> {
        let f = self.f;
        if r >= f.mi_rows || c >= f.mi_cols {
            return Ok(());
        }
        let n8 = NUM_8X8_WIDE[bsize as usize] as usize;
        let half = n8 >> 1;
        let has_rows = r + half < f.mi_rows;
        let has_cols = c + half < f.mi_cols;
        let bsl = MI_WIDTH_LOG2[bsize as usize] as usize;
        let boffset = 3 - bsl;
        let above = (self.above_partition[c - self.col_start] >> boffset) & 1;
        let left = (self.left_partition[r & 7] >> boffset) & 1;
        let ctx = bsl * 4 + left as usize * 2 + above as usize;
        let at = probs::PARTITION + ctx * 3;
        let probs = if f.intra { KF_PARTITION_PROBS[ctx] } else { [f.fc.0[at], f.fc.0[at + 1], f.fc.0[at + 2]] };
        let p = if has_rows && has_cols {
            self.r.tree(&PARTITION_TREE, &probs)
        } else if has_cols {
            if self.r.read(probs[1]) { PARTITION_SPLIT } else { PARTITION_HORZ }
        } else if has_rows {
            if self.r.read(probs[2]) { PARTITION_SPLIT } else { PARTITION_VERT }
        } else {
            PARTITION_SPLIT
        };
        let path: &[(usize, usize)] = match p {
            PARTITION_NONE => &[(0, 0)],
            PARTITION_HORZ => &[(0, 1), (1, 0)],
            PARTITION_VERT => &[(0, 1), (1, 1), (2, 0)],
            _ => &[(0, 1), (1, 1), (2, 1)],
        };
        for &(node, bit) in path {
            self.counts[at + node][bit] += 1;
        }
        let subsize = SUBSIZE[p as usize][bsize as usize];
        if subsize < BLOCK_8X8 || p == PARTITION_NONE {
            self.block(r, c, subsize)?;
        } else if p == PARTITION_HORZ {
            self.block(r, c, subsize)?;
            if has_rows {
                self.block(r + half, c, subsize)?;
            }
        } else if p == PARTITION_VERT {
            self.block(r, c, subsize)?;
            if has_cols {
                self.block(r, c + half, subsize)?;
            }
        } else {
            self.partition(r, c, subsize)?;
            self.partition(r, c + half, subsize)?;
            self.partition(r + half, c, subsize)?;
            self.partition(r + half, c + half, subsize)?;
        }
        if bsize == BLOCK_8X8 || p != PARTITION_SPLIT {
            let (a, l) = (15 >> B_WIDTH_LOG2[subsize as usize], 15 >> B_HEIGHT_LOG2[subsize as usize]);
            for i in 0..n8 {
                self.above_partition[c - self.col_start + i] = a;
                self.left_partition[(r + i) & 7] = l;
            }
        }
        Ok(())
    }

    fn block(&mut self, r: usize, c: usize, bsize: u8) -> Result<(), Fail> {
        let f = self.f;
        let avail_u = r > 0;
        let avail_l = c > self.col_start;
        let around = Around {
            avail_u,
            avail_l,
            above: if avail_u { f.grid.get((r - 1) * f.mi_cols + c) } else { Mi::default() },
            left: if avail_l { f.grid.get(r * f.mi_cols + c - 1) } else { Mi::default() },
        };
        let mut b = Mi { bsize, ref_frame: [0, -1], ..Default::default() };
        if f.intra {
            self.intra_frame_mode_info(&mut b, &around);
        } else {
            self.inter_frame_mode_info(&mut b, &around, r, c)?;
        }
        let eobs = self.residual(&b, &around, r, c)?;
        if b.ref_frame[0] > 0 && bsize >= BLOCK_8X8 && eobs == 0 {
            b.skip = true;
        }
        let bh = (NUM_8X8_HIGH[bsize as usize] as usize).min(f.mi_rows - r);
        let bw = (NUM_8X8_WIDE[bsize as usize] as usize).min(f.mi_cols - c);
        for y in 0..bh {
            let at = (r + y) * f.mi_cols + c;
            for x in 0..bw {
                f.grid.set(at + x, b);
                f.seg_map.set(at + x, b.seg);
            }
        }
        Ok(())
    }

    fn seg_active(&self, seg: u8, feature: usize) -> bool {
        self.f.seg.enabled && self.f.seg.features[seg as usize][feature]
    }

    fn read_skip(&mut self, b: &Mi, a: &Around) -> bool {
        if self.seg_active(b.seg, SEG_LVL_SKIP) {
            return true;
        }
        let ctx = (a.avail_u && a.above.skip) as usize + (a.avail_l && a.left.skip) as usize;
        self.read(probs::SKIP + ctx)
    }

    fn read_tx_size(&mut self, b: &Mi, a: &Around, allow_select: bool) -> u8 {
        let max = MAX_TX_SIZE[b.bsize as usize];
        if allow_select && self.f.modes.tx_mode == TX_MODE_SELECT && b.bsize >= BLOCK_8X8 {
            let mut above = if a.avail_u && !a.above.skip { a.above.tx } else { max };
            let mut left = if a.avail_l && !a.left.skip { a.left.tx } else { max };
            if !a.avail_l {
                left = above;
            }
            if !a.avail_u {
                above = left;
            }
            let ctx = (above + left > max) as usize;
            self.tree(TX_TREES[max as usize - 1], probs::tx(max as usize, ctx))
        } else {
            max.min(TX_MODE_TO_BIGGEST[self.f.modes.tx_mode as usize])
        }
    }

    fn intra_frame_mode_info(&mut self, b: &mut Mi, a: &Around) {
        let seg = self.f.seg;
        b.seg = if seg.enabled && seg.update_map { self.r.tree(&SEGMENT_TREE, &seg.tree_probs) } else { 0 };
        b.skip = self.read_skip(b, a);
        b.tx = self.read_tx_size(b, a, true);
        if b.bsize >= BLOCK_8X8 {
            let above = if a.avail_u { a.above.sub_modes[2] } else { DC_PRED };
            let left = if a.avail_l { a.left.sub_modes[1] } else { DC_PRED };
            b.y_mode = self.r.tree(&INTRA_MODE_TREE, &KF_Y_MODE_PROBS[above as usize][left as usize]);
            b.sub_modes = [b.y_mode; 4];
        } else {
            let (w4, h4) = (NUM_4X4_WIDE[b.bsize as usize] as usize, NUM_4X4_HIGH[b.bsize as usize] as usize);
            for idy in (0..2).step_by(h4) {
                for idx in (0..2).step_by(w4) {
                    let above = if idy > 0 {
                        b.sub_modes[idx]
                    } else if a.avail_u {
                        a.above.sub_modes[2 + idx]
                    } else {
                        DC_PRED
                    };
                    let left = if idx > 0 {
                        b.sub_modes[idy * 2]
                    } else if a.avail_l {
                        a.left.sub_modes[1 + idy * 2]
                    } else {
                        DC_PRED
                    };
                    let m = self.r.tree(&INTRA_MODE_TREE, &KF_Y_MODE_PROBS[above as usize][left as usize]);
                    for y2 in 0..h4 {
                        for x2 in 0..w4 {
                            b.sub_modes[(idy + y2) * 2 + idx + x2] = m;
                        }
                    }
                    b.y_mode = m;
                }
            }
        }
        b.uv_mode = self.r.tree(&INTRA_MODE_TREE, &KF_UV_MODE_PROBS[b.y_mode as usize]);
    }

    fn inter_frame_mode_info(&mut self, b: &mut Mi, a: &Around, r: usize, c: usize) -> Result<(), Fail> {
        self.inter_segment_id(b, r, c);
        b.skip = self.read_skip(b, a);
        let is_inter = if self.seg_active(b.seg, SEG_LVL_REF_FRAME) {
            self.f.seg.data[b.seg as usize][SEG_LVL_REF_FRAME] != 0
        } else {
            let (li, ai) = (a.left_ref()[0] <= 0, a.above_ref()[0] <= 0);
            let ctx = if a.avail_u && a.avail_l {
                if li && ai { 3 } else { (li || ai) as usize }
            } else if a.avail_u || a.avail_l {
                2 * (if a.avail_u { ai } else { li }) as usize
            } else {
                0
            };
            self.read(probs::IS_INTER + ctx)
        };
        b.tx = self.read_tx_size(b, a, !b.skip || !is_inter);
        if is_inter {
            self.inter_block_mode_info(b, a, r, c)
        } else {
            self.intra_block_mode_info(b);
            Ok(())
        }
    }

    fn inter_segment_id(&mut self, b: &mut Mi, r: usize, c: usize) {
        let f = self.f;
        let seg = f.seg;
        if !seg.enabled {
            return;
        }
        let bw = NUM_8X8_WIDE[b.bsize as usize] as usize;
        let bh = NUM_8X8_HIGH[b.bsize as usize] as usize;
        let predicted = match f.prev_seg {
            Some(prev) => {
                let (xmis, ymis) = (bw.min(f.mi_cols - c), bh.min(f.mi_rows - r));
                let mut s = 7;
                for y in 0..ymis {
                    for &v in &prev[(r + y) * f.mi_cols + c..][..xmis] {
                        s = s.min(v);
                    }
                }
                s
            }
            None => 0,
        };
        if !seg.update_map {
            b.seg = predicted;
            return;
        }
        if seg.temporal_update {
            let ctx = (self.left_seg_pred[r & 7] + self.above_seg_pred[c - self.col_start]) as usize;
            let pred = self.r.read(seg.pred_probs[ctx]);
            b.seg = if pred { predicted } else { self.r.tree(&SEGMENT_TREE, &seg.tree_probs) };
            for i in 0..bw {
                self.above_seg_pred[c - self.col_start + i] = pred as u8;
            }
            for i in 0..bh {
                self.left_seg_pred[(r + i) & 7] = pred as u8;
            }
        } else {
            b.seg = self.r.tree(&SEGMENT_TREE, &seg.tree_probs);
        }
    }

    fn intra_block_mode_info(&mut self, b: &mut Mi) {
        if b.bsize >= BLOCK_8X8 {
            b.y_mode = self.tree(&INTRA_MODE_TREE, probs::Y_MODE + SIZE_GROUP[b.bsize as usize] as usize * 9);
            b.sub_modes = [b.y_mode; 4];
        } else {
            let (w4, h4) = (NUM_4X4_WIDE[b.bsize as usize] as usize, NUM_4X4_HIGH[b.bsize as usize] as usize);
            for idy in (0..2).step_by(h4) {
                for idx in (0..2).step_by(w4) {
                    let m = self.tree(&INTRA_MODE_TREE, probs::Y_MODE);
                    for y2 in 0..h4 {
                        for x2 in 0..w4 {
                            b.sub_modes[(idy + y2) * 2 + idx + x2] = m;
                        }
                    }
                    b.y_mode = m;
                }
            }
        }
        b.uv_mode = self.tree(&INTRA_MODE_TREE, probs::UV_MODE + b.y_mode as usize * 9);
    }

    fn read_ref_frames(&mut self, b: &mut Mi, a: &Around) {
        let f = self.f;
        if self.seg_active(b.seg, SEG_LVL_REF_FRAME) {
            b.ref_frame = [f.seg.data[b.seg as usize][SEG_LVL_REF_FRAME].clamp(0, 3) as i8, -1];
            return;
        }
        let m = &f.modes;
        let (ar, lr) = (a.above_ref(), a.left_ref());
        let (au, al) = (a.avail_u, a.avail_l);
        let (ai, li) = (ar[0] <= 0, lr[0] <= 0);
        let (asg, lsg) = (ar[1] <= 0, lr[1] <= 0);
        let compound = if m.reference_mode == REFERENCE_MODE_SELECT {
            let fixed = m.comp_fixed_ref;
            let ctx = if au && al {
                if asg && lsg {
                    ((ar[0] == fixed) ^ (lr[0] == fixed)) as usize
                } else if asg {
                    2 + (ar[0] == fixed || ai) as usize
                } else if lsg {
                    2 + (lr[0] == fixed || li) as usize
                } else {
                    4
                }
            } else if au {
                if asg { (ar[0] == fixed) as usize } else { 3 }
            } else if al {
                if lsg { (lr[0] == fixed) as usize } else { 3 }
            } else {
                1
            };
            self.read(probs::COMP_MODE + ctx)
        } else {
            m.reference_mode == COMPOUND_REFERENCE
        };
        if compound {
            let fixed = m.comp_fixed_ref;
            let var = m.comp_var_ref;
            let fix_idx = f.h.sign_bias[(fixed - 1) as usize] as usize;
            let var_idx = 1 - fix_idx;
            let ctx = if au && al {
                if ai && li {
                    2
                } else if li {
                    if asg { 1 + 2 * (ar[0] != var[1]) as usize } else { 1 + 2 * (ar[var_idx] != var[1]) as usize }
                } else if ai {
                    if lsg { 1 + 2 * (lr[0] != var[1]) as usize } else { 1 + 2 * (lr[var_idx] != var[1]) as usize }
                } else {
                    let vrfa = if asg { ar[0] } else { ar[var_idx] };
                    let vrfl = if lsg { lr[0] } else { lr[var_idx] };
                    if vrfa == vrfl && var[1] == vrfa {
                        0
                    } else if lsg && asg {
                        if (vrfa == fixed && vrfl == var[0]) || (vrfl == fixed && vrfa == var[0]) {
                            4
                        } else if vrfa == vrfl {
                            3
                        } else {
                            1
                        }
                    } else if lsg || asg {
                        let vrfc = if lsg { vrfa } else { vrfl };
                        let rfs = if asg { vrfa } else { vrfl };
                        if vrfc == var[1] && rfs != var[1] {
                            1
                        } else if rfs == var[1] && vrfc != var[1] {
                            2
                        } else {
                            4
                        }
                    } else if vrfa == vrfl {
                        4
                    } else {
                        2
                    }
                }
            } else if au {
                if ai {
                    2
                } else if asg {
                    3 * (ar[0] != var[1]) as usize
                } else {
                    4 * (ar[var_idx] != var[1]) as usize
                }
            } else if al {
                if li {
                    2
                } else if lsg {
                    3 * (lr[0] != var[1]) as usize
                } else {
                    4 * (lr[var_idx] != var[1]) as usize
                }
            } else {
                2
            };
            let bit = self.read(probs::COMP_REF + ctx);
            b.ref_frame[fix_idx] = fixed;
            b.ref_frame[var_idx] = var[bit as usize];
        } else {
            const LAST: i8 = 1;
            const GOLDEN: i8 = 2;
            const ALTREF: i8 = 3;
            let ctx = if au && al {
                if ai && li {
                    2
                } else if li {
                    if asg { 4 * (ar[0] == LAST) as usize } else { 1 + (ar[0] == LAST || ar[1] == LAST) as usize }
                } else if ai {
                    if lsg { 4 * (lr[0] == LAST) as usize } else { 1 + (lr[0] == LAST || lr[1] == LAST) as usize }
                } else if asg && lsg {
                    2 * (ar[0] == LAST) as usize + 2 * (lr[0] == LAST) as usize
                } else if !asg && !lsg {
                    1 + (ar[0] == LAST || ar[1] == LAST || lr[0] == LAST || lr[1] == LAST) as usize
                } else {
                    let rfs = if asg { ar[0] } else { lr[0] };
                    let crf1 = if asg { lr[0] } else { ar[0] };
                    let crf2 = if asg { lr[1] } else { ar[1] };
                    if rfs == LAST {
                        3 + (crf1 == LAST || crf2 == LAST) as usize
                    } else {
                        (crf1 == LAST || crf2 == LAST) as usize
                    }
                }
            } else if au {
                if ai {
                    2
                } else if asg {
                    4 * (ar[0] == LAST) as usize
                } else {
                    1 + (ar[0] == LAST || ar[1] == LAST) as usize
                }
            } else if al {
                if li {
                    2
                } else if lsg {
                    4 * (lr[0] == LAST) as usize
                } else {
                    1 + (lr[0] == LAST || lr[1] == LAST) as usize
                }
            } else {
                2
            };
            if !self.read(probs::SINGLE_REF + ctx * 2) {
                b.ref_frame = [LAST, -1];
                return;
            }
            let ctx = if au && al {
                if ai && li {
                    2
                } else if li {
                    if asg {
                        if ar[0] == LAST { 3 } else { 4 * (ar[0] == GOLDEN) as usize }
                    } else {
                        1 + 2 * (ar[0] == GOLDEN || ar[1] == GOLDEN) as usize
                    }
                } else if ai {
                    if lsg {
                        if lr[0] == LAST { 3 } else { 4 * (lr[0] == GOLDEN) as usize }
                    } else {
                        1 + 2 * (lr[0] == GOLDEN || lr[1] == GOLDEN) as usize
                    }
                } else if asg && lsg {
                    if ar[0] == LAST && lr[0] == LAST {
                        3
                    } else if ar[0] == LAST {
                        4 * (lr[0] == GOLDEN) as usize
                    } else if lr[0] == LAST {
                        4 * (ar[0] == GOLDEN) as usize
                    } else {
                        2 * (ar[0] == GOLDEN) as usize + 2 * (lr[0] == GOLDEN) as usize
                    }
                } else if !asg && !lsg {
                    if ar[0] == lr[0] && ar[1] == lr[1] {
                        3 * (ar[0] == GOLDEN || ar[1] == GOLDEN) as usize
                    } else {
                        2
                    }
                } else {
                    let rfs = if asg { ar[0] } else { lr[0] };
                    let crf1 = if asg { lr[0] } else { ar[0] };
                    let crf2 = if asg { lr[1] } else { ar[1] };
                    if rfs == GOLDEN {
                        3 + (crf1 == GOLDEN || crf2 == GOLDEN) as usize
                    } else if rfs == ALTREF {
                        (crf1 == GOLDEN || crf2 == GOLDEN) as usize
                    } else {
                        1 + 2 * (crf1 == GOLDEN || crf2 == GOLDEN) as usize
                    }
                }
            } else if au {
                if ai || (ar[0] == LAST && asg) {
                    2
                } else if asg {
                    4 * (ar[0] == GOLDEN) as usize
                } else {
                    3 * (ar[0] == GOLDEN || ar[1] == GOLDEN) as usize
                }
            } else if al {
                if li || (lr[0] == LAST && lsg) {
                    2
                } else if lsg {
                    4 * (lr[0] == GOLDEN) as usize
                } else {
                    3 * (lr[0] == GOLDEN || lr[1] == GOLDEN) as usize
                }
            } else {
                2
            };
            let golden_or_alt = self.read(probs::SINGLE_REF + ctx * 2 + 1);
            b.ref_frame = [if golden_or_alt { ALTREF } else { GOLDEN }, -1];
        }
    }

    fn inter_block_mode_info(&mut self, b: &mut Mi, a: &Around, r: usize, c: usize) -> Result<(), Fail> {
        let f = self.f;
        self.read_ref_frames(b, a);
        let mut nearest = [Mv::default(); 2];
        let mut near = [Mv::default(); 2];
        let mut best = [Mv::default(); 2];
        for j in 0..2 {
            let rf = b.ref_frame[j];
            if rf > 0 {
                if f.refs[rf as usize - 1].is_none() {
                    return Err(Fail);
                }
                let mut refs = self.find_mv_refs(b, rf, -1, r, c);
                for mv in &mut refs.list {
                    let (mut row, mut col) = (mv.row as i32, mv.col as i32);
                    if !f.allow_hp || !use_hp(*mv) {
                        row -= row.signum() * (row & 1);
                        col -= col.signum() * (col & 1);
                    }
                    *mv = self.clamp(Mv::new(row, col), b.bsize, r, c, REF_BORDER);
                }
                (nearest[j], near[j], best[j]) = (refs.list[0], refs.list[1], refs.list[0]);
            }
        }
        let compound = b.ref_frame[1] > 0;
        if self.seg_active(b.seg, SEG_LVL_SKIP) {
            b.y_mode = ZEROMV;
        } else if b.bsize >= BLOCK_8X8 {
            b.y_mode = NEARESTMV + self.tree(&INTER_MODE_TREE, probs::INTER_MODE + self.mode_ctx * 3);
        }
        b.filter = if f.h.interp_filter == 4 {
            let left = if a.avail_l && a.left.ref_frame[0] > 0 { a.left.filter } else { 3 };
            let above = if a.avail_u && a.above.ref_frame[0] > 0 { a.above.filter } else { 3 };
            let ctx = if left == above {
                left
            } else if left == 3 {
                above
            } else if above == 3 {
                left
            } else {
                3
            };
            self.tree(&INTERP_FILTER_TREE, probs::INTERP + ctx as usize * 2)
        } else {
            f.h.interp_filter
        };
        if b.bsize < BLOCK_8X8 {
            let (w4, h4) = (NUM_4X4_WIDE[b.bsize as usize] as usize, NUM_4X4_HIGH[b.bsize as usize] as usize);
            for idy in (0..2).step_by(h4) {
                for idx in (0..2).step_by(w4) {
                    b.y_mode = NEARESTMV + self.tree(&INTER_MODE_TREE, probs::INTER_MODE + self.mode_ctx * 3);
                    let block = idy * 2 + idx;
                    if b.y_mode == NEARESTMV || b.y_mode == NEARMV {
                        for j in 0..1 + compound as usize {
                            (nearest[j], near[j]) = self.append_sub8x8_mvs(b, block, j, r, c);
                        }
                    }
                    let mv = self.assign_mv(b.y_mode, compound, &nearest, &near, &best)?;
                    for y2 in 0..h4 {
                        for x2 in 0..w4 {
                            let k = (idy + y2) * 2 + idx + x2;
                            b.mv[0][k] = mv[0];
                            b.mv[1][k] = mv[1];
                        }
                    }
                }
            }
        } else {
            let mv = self.assign_mv(b.y_mode, compound, &nearest, &near, &best)?;
            b.mv = [[mv[0]; 4], [mv[1]; 4]];
        }
        Ok(())
    }

    fn assign_mv(&mut self, mode: u8, compound: bool, nearest: &[Mv; 2], near: &[Mv; 2], best: &[Mv; 2]) -> Result<[Mv; 2], Fail> {
        let mut mv = [Mv::default(); 2];
        for i in 0..1 + compound as usize {
            mv[i] = match mode {
                NEWMV => self.read_mv(best[i])?,
                NEARESTMV => nearest[i],
                NEARMV => near[i],
                _ => Mv::default(),
            };
        }
        Ok(mv)
    }

    fn read_mv(&mut self, best: Mv) -> Result<Mv, Fail> {
        let hp = self.f.allow_hp && use_hp(best);
        let joint = self.tree(&MV_JOINT_TREE, probs::MV_JOINT);
        let row = if joint == 2 || joint == 3 { self.read_mv_component(0, hp) } else { 0 };
        let col = if joint == 1 || joint == 3 { self.read_mv_component(1, hp) } else { 0 };
        let (row, col) = (best.row as i32 + row, best.col as i32 + col);
        const LIMIT: i32 = 1 << 14;
        if row <= -LIMIT || row >= LIMIT || col <= -LIMIT || col >= LIMIT {
            return Err(Fail);
        }
        Ok(Mv::new(row, col))
    }

    fn read_mv_component(&mut self, comp: usize, hp: bool) -> i32 {
        let sign = self.read(probs::MV_SIGN + comp);
        let class = self.tree(&MV_CLASS_TREE, probs::MV_CLASS + comp * 10) as i32;
        let mag = if class == 0 {
            let bit = self.read(probs::MV_CLASS0_BIT + comp) as i32;
            let fr = self.tree(&MV_FR_TREE, probs::MV_CLASS0_FR + comp * 6 + bit as usize * 3) as i32;
            let at = probs::MV_CLASS0_HP + comp;
            let hp = if hp {
                self.read(at) as i32
            } else {
                self.counts[at][1] += 1;
                1
            };
            ((bit << 3) | (fr << 1) | hp) + 1
        } else {
            let mut d = 0;
            for i in 0..class {
                d |= (self.read(probs::MV_BITS + comp * 10 + i as usize) as i32) << i;
            }
            let fr = self.tree(&MV_FR_TREE, probs::MV_FR + comp * 3) as i32;
            let at = probs::MV_HP + comp;
            let hp = if hp {
                self.read(at) as i32
            } else {
                self.counts[at][1] += 1;
                1
            };
            (2 << (class + 2)) + ((d << 3) | (fr << 1) | hp) + 1
        };
        if sign { -mag } else { mag }
    }

    fn clamp(&self, mv: Mv, bsize: u8, r: usize, c: usize, border: i32) -> Mv {
        let f = self.f;
        let bh = NUM_8X8_HIGH[bsize as usize] as i32;
        let bw = NUM_8X8_WIDE[bsize as usize] as i32;
        let (r, c) = (r as i32, c as i32);
        let top = -(r * 8 * 8);
        let bottom = (f.mi_rows as i32 - bh - r) * 8 * 8;
        let left = -(c * 8 * 8);
        let right = (f.mi_cols as i32 - bw - c) * 8 * 8;
        Mv::new(
            recon::clip3(top - border, bottom + border, mv.row as i32),
            recon::clip3(left - border, right + border, mv.col as i32),
        )
    }

    fn find_mv_refs(&mut self, b: &Mi, ref_frame: i8, block: isize, r: usize, c: usize) -> Refs {
        let f = self.f;
        let mut refs = Refs::default();
        let mut different_ref_found = false;
        let mut counter = 0usize;
        let search = &MV_REF_BLOCKS[b.bsize as usize];
        let at = |i: usize| -> Option<Mi> {
            let cr = r as isize + search[i][0] as isize;
            let cc = c as isize + search[i][1] as isize;
            let inside =
                cr >= 0 && (cr as usize) < f.mi_rows && cc >= self.col_start as isize && (cc as usize) < self.col_end;
            inside.then(|| f.grid.get(cr as usize * f.mi_cols + cc as usize))
        };
        for i in 0..2 {
            if let Some(cand) = at(i) {
                different_ref_found = true;
                counter += MODE_2_COUNTER[cand.y_mode as usize] as usize;
                for j in 0..2 {
                    if cand.ref_frame[j] == ref_frame {
                        let idx = if block >= 0 {
                            IDX_N_COLUMN_TO_SUBBLOCK[block as usize][(search[i][1] == 0) as usize]
                        } else {
                            3
                        };
                        refs.add(cand.mv[j][idx]);
                        break;
                    }
                }
            }
        }
        for i in 2..8 {
            if let Some(cand) = at(i) {
                different_ref_found = true;
                for j in 0..2 {
                    if cand.ref_frame[j] == ref_frame {
                        refs.add(cand.mv[j][3]);
                        break;
                    }
                }
            }
        }
        let prev = f.prev_grid.map(|p| p[r * f.mi_cols + c]);
        if let Some(cand) = prev {
            for j in 0..2 {
                if cand.ref_frame[j] == ref_frame {
                    refs.add(cand.mv[j][3]);
                    break;
                }
            }
        }
        let sign_bias = |rf: i8| f.h.sign_bias[(rf - 1) as usize];
        let diff = |refs: &mut Refs, cand: Mi| {
            let same = cand.mv[0][3] == cand.mv[1][3];
            for j in 0..2 {
                let rf = cand.ref_frame[j];
                if rf > 0 && rf != ref_frame && (j == 0 || !same) {
                    let mut mv = cand.mv[j][3];
                    if sign_bias(rf) != sign_bias(ref_frame) {
                        mv = Mv::new(-(mv.row as i32), -(mv.col as i32));
                    }
                    refs.add(mv);
                }
            }
        };
        if different_ref_found {
            for i in 0..8 {
                if let Some(cand) = at(i) {
                    diff(&mut refs, cand);
                }
            }
        }
        if let Some(cand) = prev {
            diff(&mut refs, cand);
        }
        self.mode_ctx = COUNTER_TO_CONTEXT[counter] as usize;
        for mv in &mut refs.list {
            *mv = self.clamp(*mv, b.bsize, r, c, MV_BORDER);
        }
        refs
    }

    fn append_sub8x8_mvs(&mut self, b: &Mi, block: usize, list: usize, r: usize, c: usize) -> (Mv, Mv) {
        let refs = self.find_mv_refs(b, b.ref_frame[list], block as isize, r, c);
        let mut out = [Mv::default(); 2];
        let mut dst;
        let mvs = &b.mv[list];
        if block == 0 {
            out = refs.list;
            dst = 2;
        } else if block <= 2 {
            out[0] = mvs[0];
            dst = 1;
        } else {
            out[0] = mvs[2];
            dst = 1;
            for idx in [1, 0] {
                if dst < 2 && mvs[idx] != out[0] {
                    out[dst] = mvs[idx];
                    dst += 1;
                }
            }
        }
        for n in 0..2 {
            if dst < 2 && refs.list[n] != out[0] {
                out[dst] = refs.list[n];
                dst += 1;
            }
        }
        if dst < 2 {
            out[dst] = Mv::default();
        }
        (out[0], out[1])
    }

    fn residual(&mut self, b: &Mi, a: &Around, r: usize, c: usize) -> Result<u32, Fail> {
        let f = self.f;
        let bsize8 = b.bsize.max(BLOCK_8X8);
        let is_inter = b.ref_frame[0] > 0;
        if is_inter {
            recon::predict_inter(f, b, r, c, &mut self.mc)?;
        }
        let mut eobs = 0;
        for plane in 0..3 {
            let (ssx, ssy) = if plane > 0 { (f.ss_x, f.ss_y) } else { (0, 0) };
            let tx = if plane > 0 { uv_tx_size(b, ssx, ssy) } else { b.tx as usize };
            let step = 1 << tx;
            let psz = SS_SIZE[bsize8 as usize][ssx][ssy];
            if psz == BLOCK_INVALID {
                return Err(Fail);
            }
            let (w4, h4) = (NUM_4X4_WIDE[psz as usize] as usize, NUM_4X4_HIGH[psz as usize] as usize);
            let base_x = (c * 8) >> ssx;
            let base_y = (r * 8) >> ssy;
            let max_x = (f.mi_cols * 8) >> ssx;
            let max_y = (f.mi_rows * 8) >> ssy;
            let base4 = (self.col_start * 2) >> ssx;
            let dq = f.dequant[b.seg as usize][(plane > 0) as usize];
            let mut block_idx = 0;
            for y in (0..h4).step_by(step) {
                for x in (0..w4).step_by(step) {
                    let sx = base_x + 4 * x;
                    let sy = base_y + 4 * y;
                    let mut nonzero = false;
                    if sx < max_x && sy < max_y {
                        let mode = if plane > 0 {
                            b.uv_mode
                        } else if b.bsize < BLOCK_8X8 {
                            b.sub_modes[block_idx]
                        } else {
                            b.y_mode
                        };
                        if !is_inter {
                            let edges = recon::Edges {
                                have_left: a.avail_l || x > 0,
                                have_above: a.avail_u || y > 0,
                                not_on_right: x + step < w4,
                                max_x: max_x - 1,
                                max_y: max_y - 1,
                            };
                            recon::predict_intra(&f.cur[plane], sx, sy, tx, mode, &edges, f.bit_depth);
                        }
                        if !b.skip {
                            let tx_type = if plane > 0 || tx == 3 || is_inter || f.lossless {
                                0
                            } else {
                                MODE_2_TXFM[mode as usize]
                            };
                            let eob = self.tokens(plane, sx, sy, tx, tx_type, is_inter, dq, base4, ssx, ssy);
                            if eob > 0 {
                                nonzero = true;
                                eobs += 1;
                                let scan = scans(tx, tx_type);
                                recon::reconstruct(&f.cur[plane], sx, sy, tx, tx_type, f.lossless, &mut self.coef[..], eob, f.bit_depth);
                                for &pos in &scan.order[..eob] {
                                    self.coef[pos as usize] = 0;
                                }
                            }
                        }
                    }
                    let a4 = (sx >> 2) - base4;
                    self.above_nonzero[plane][a4..a4 + step].fill(nonzero as u8);
                    for i in 0..step {
                        self.left_nonzero[plane][((sy >> 2) + i) & 15] = nonzero as u8;
                    }
                    block_idx += 1;
                }
            }
        }
        Ok(eobs)
    }

    #[allow(clippy::too_many_arguments)]
    fn tokens(
        &mut self,
        plane: usize,
        sx: usize,
        sy: usize,
        tx: usize,
        tx_type: u8,
        is_inter: bool,
        dq: [i32; 2],
        base4: usize,
        ssx: usize,
        ssy: usize,
    ) -> usize {
        let f = self.f;
        let seg_eob = 16 << (tx << 1);
        let scan = scans(tx, tx_type);
        let max_x4 = (2 * f.mi_cols) >> ssx;
        let max_y4 = (2 * f.mi_rows) >> ssy;
        let (x4, y4) = (sx >> 2, sy >> 2);
        let n = 1 << tx;
        let mut above = 0u8;
        let mut left = 0u8;
        for i in 0..n {
            if x4 + i < max_x4 {
                above |= self.above_nonzero[plane][x4 - base4 + i];
            }
            if y4 + i < max_y4 {
                left |= self.left_nonzero[plane][(y4 + i) & 15];
            }
        }
        let mut ctx = (above + left) as usize;
        let bands: &[u8] = if tx == 0 { &COEFBAND_4X4 } else { &COEFBAND_8X8PLUS };
        let base = probs::coef(tx, (plane > 0) as usize, is_inter as usize, 0, 0);
        let shift = (tx == 3) as u32;
        let bits = f.bit_depth;
        let mut check_eob = true;
        let mut c = 0;
        while c < seg_eob {
            let pos = scan.order[c] as usize;
            let at = base + (bands[c] as usize * 6 + ctx) * 3;
            if check_eob && !self.read(at) {
                break;
            }
            if !self.read(at + 1) {
                self.token_cache[pos] = 0;
                check_eob = false;
            } else {
                check_eob = true;
                let (token, value) = if !self.read(at + 2) {
                    (1, 1)
                } else {
                    let p = &PARETO[self.f.fc.0[at + 2].max(1) as usize - 1];
                    let r = &mut self.r;
                    if !r.read(p[0]) {
                        if !r.read(p[1]) {
                            (2, 2)
                        } else if !r.read(p[2]) {
                            (3, 3)
                        } else {
                            (4, 4)
                        }
                    } else {
                        let cat = if !r.read(p[3]) {
                            r.read(p[4]) as usize
                        } else if !r.read(p[5]) {
                            2 + r.read(p[6]) as usize
                        } else {
                            4 + r.read(p[7]) as usize
                        };
                        let mut extra = 0i32;
                        if cat == 5 {
                            for _ in 8..bits {
                                extra = extra << 1 | r.read(255) as i32;
                            }
                        }
                        for &prob in CAT_PROBS[cat] {
                            extra = extra << 1 | r.read(prob) as i32;
                        }
                        (5 + cat, CAT_BASE[cat] + extra)
                    }
                };
                self.token_cache[pos] = ENERGY_CLASS[token];
                let v = ((value as i64 * dq[(c > 0) as usize] as i64) >> shift) as i32;
                self.coef[pos] = if self.r.bit() { -v } else { v };
            }
            c += 1;
            if c < seg_eob {
                let nb = scan.neighbours[c];
                ctx = (1 + self.token_cache[nb[0] as usize] as usize + self.token_cache[nb[1] as usize] as usize) >> 1;
            }
        }
        c
    }
}

/// Whether a vector is short enough for eighth sample precision.
fn use_hp(mv: Mv) -> bool {
    (mv.row as i32).abs() >> 3 < 8 && (mv.col as i32).abs() >> 3 < 8
}

/// The chroma transform size of a block.
pub(super) fn uv_tx_size(b: &Mi, ssx: usize, ssy: usize) -> usize {
    if b.bsize < BLOCK_8X8 {
        return 0;
    }
    let uv = SS_SIZE[b.bsize as usize][ssx][ssy];
    if uv == BLOCK_INVALID {
        return 0;
    }
    (b.tx as usize).min(MAX_TX_SIZE[uv as usize] as usize)
}
