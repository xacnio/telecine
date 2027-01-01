//! Mode decision for one superblock: partitions, prediction modes, motion
//! vectors and coefficient levels, reconstructing each block as the decoder
//! will.

use super::bool::{cost, CostSink};
use super::frame::*;
use super::mvref::{Candidates, Neighbours};
use super::predict;
use super::probs::{self, Probs};
use super::tables::*;
use super::tokens::{self, Costs};
use super::txfm;
use super::write::{self, max_tx, uv_tx, Around};

/// Search effort.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Speed {
    /// Realtime: few candidates, early exits.
    Fast,
    /// More candidates and full partition search.
    Good,
}

/// A reconstructed frame kept for prediction, with its luma at half-sample
/// positions for the motion search.
pub(super) struct Reference {
    pub pic: Picture,
    pub half: [Plane; 3],
    /// Whether `half` is made from `pic` yet.
    pub half_ready: bool,
}

impl Reference {
    pub fn new(pic: Picture) -> Self {
        let half = [pic.planes[0].clone(), pic.planes[0].clone(), pic.planes[0].clone()];
        Self { pic, half, half_ready: false }
    }
}

/// Largest vector difference the cost tables cover, in 1/8 samples.
const MV_MAX: i32 = 2047;

/// Bit costs of the mode info of one frame, in 1/512 bit.
pub(super) struct ModeCosts {
    skip: [[u32; 2]; 3],
    is_inter: [[u32; 2]; 4],
    /// By largest size, context and size.
    tx: [[[u32; 4]; 2]; 4],
    /// By context, LAST or not then GOLDEN or ALTREF, and the bit.
    single_ref: [[[u32; 2]; 2]; 5],
    inter_mode: [[u32; 4]; 7],
    y_mode: [[u32; 10]; 4],
    uv_mode: [[u32; 10]; 10],
    kf_y: Box<[[[u32; 10]; 10]; 10]>,
    kf_uv: [[u32; 10]; 10],
    partition: [[u32; 4]; 16],
    mv_joint: [u32; 4],
    mv_comp: [Vec<u32>; 2],
}

impl ModeCosts {
    pub fn new(p: &Probs, key: bool) -> Self {
        let tree = |tree: &[i8], v: u8, at: usize| write::tree_cost(tree, v, &p.0[at..]);
        let mut c = Self {
            skip: [[0; 2]; 3],
            is_inter: [[0; 2]; 4],
            tx: [[[0; 4]; 2]; 4],
            single_ref: [[[0; 2]; 2]; 5],
            inter_mode: [[0; 4]; 7],
            y_mode: [[0; 10]; 4],
            uv_mode: [[0; 10]; 10],
            kf_y: Box::new([[[0; 10]; 10]; 10]),
            kf_uv: [[0; 10]; 10],
            partition: [[0; 4]; 16],
            mv_joint: [0; 4],
            mv_comp: [vec![0; 2 * MV_MAX as usize + 1], vec![0; 2 * MV_MAX as usize + 1]],
        };
        for ctx in 0..3 {
            c.skip[ctx] = [cost(false, p.0[probs::SKIP + ctx]), cost(true, p.0[probs::SKIP + ctx])];
        }
        for ctx in 0..4 {
            c.is_inter[ctx] = [cost(false, p.0[probs::IS_INTER + ctx]), cost(true, p.0[probs::IS_INTER + ctx])];
        }
        for max in 1..4 {
            for ctx in 0..2 {
                for t in 0..=max {
                    c.tx[max][ctx][t] = tree(TX_TREES[max - 1], t as u8, probs::tx(max, ctx));
                }
            }
        }
        for ctx in 0..5 {
            for k in 0..2 {
                let prob = p.0[probs::SINGLE_REF + ctx * 2 + k];
                c.single_ref[ctx][k] = [cost(false, prob), cost(true, prob)];
            }
        }
        for ctx in 0..7 {
            for m in 0..4 {
                c.inter_mode[ctx][m] = tree(&INTER_MODE_TREE, m as u8, probs::INTER_MODE + ctx * 3);
            }
        }
        for m in 0..10u8 {
            for g in 0..4 {
                c.y_mode[g][m as usize] = tree(&INTRA_MODE_TREE, m, probs::Y_MODE + g * 9);
            }
            for y in 0..10 {
                c.uv_mode[y][m as usize] = tree(&INTRA_MODE_TREE, m, probs::UV_MODE + y * 9);
                c.kf_uv[y][m as usize] = write::tree_cost(&INTRA_MODE_TREE, m, &KF_UV_MODE_PROBS[y]);
                for l in 0..10 {
                    c.kf_y[y][l][m as usize] = write::tree_cost(&INTRA_MODE_TREE, m, &KF_Y_MODE_PROBS[y][l]);
                }
            }
        }
        for ctx in 0..16 {
            for v in 0..4u8 {
                c.partition[ctx][v as usize] = if key {
                    write::tree_cost(&PARTITION_TREE, v, &KF_PARTITION_PROBS[ctx])
                } else {
                    tree(&PARTITION_TREE, v, probs::PARTITION + ctx * 3)
                };
            }
        }
        for j in 0..4u8 {
            c.mv_joint[j as usize] = tree(&MV_JOINT_TREE, j, probs::MV_JOINT);
        }
        for comp in 0..2 {
            for v in (-MV_MAX..=MV_MAX).filter(|v| v & 1 == 0 && *v != 0) {
                let mut s = CostSink::default();
                write::write_mv_component(&mut s, p, v, comp);
                c.mv_comp[comp][(v + MV_MAX) as usize] = s.0;
            }
        }
        c
    }

    /// Cost of saying a block predicts from `ref_frame`.
    fn reference(&self, around: &Around, ref_frame: i8) -> u32 {
        let first = self.single_ref[around.ref_ctx()][0][(ref_frame != LAST_FRAME) as usize];
        if ref_frame == LAST_FRAME {
            first
        } else {
            first + self.single_ref[around.ref_ctx2()][1][(ref_frame == ALTREF_FRAME) as usize]
        }
    }

    /// Cost of coding `mv` as NEWMV against `best`.
    fn mv(&self, mv: Mv, best: Mv) -> u32 {
        let (dr, dc) = (mv.row as i32 - best.row as i32, mv.col as i32 - best.col as i32);
        if dr.abs() > MV_MAX || dc.abs() > MV_MAX {
            return u32::MAX / 4;
        }
        let j = (dc != 0) as usize | (((dr != 0) as usize) << 1);
        let mut c = self.mv_joint[j];
        if dr != 0 {
            c += self.mv_comp[0][(dr + MV_MAX) as usize];
        }
        if dc != 0 {
            c += self.mv_comp[1][(dc + MV_MAX) as usize];
        }
        c
    }
}

/// Quantizers, dc then ac, of luma and chroma.
#[derive(Clone, Copy)]
pub(super) struct Quant {
    pub y: [i32; 2],
    pub uv: [i32; 2],
}

/// What every thread of a frame shares.
pub(super) struct FrameState<'a> {
    pub key: bool,
    pub src: &'a Picture,
    /// LAST, GOLDEN and ALTREF, where the frame predicts from them.
    pub refs: [Option<&'a Reference>; 3],
    pub recon: [SharedPlane; 3],
    pub grid: Cells<Mi>,
    /// Whether each 4x4 unit of each plane ended up with coefficients.
    pub nz: [Cells<u8>; 3],
    pub nz_stride: [usize; 3],
    pub prev: Option<&'a [Mi]>,
    pub mi_rows: usize,
    pub mi_cols: usize,
    pub modes: &'a ModeCosts,
    pub tokens: &'a Costs,
    pub q: Quant,
    pub rdmult: i64,
    pub sad_per_bit: u32,
    pub speed: Speed,
    /// Quantizer index 0: 4x4 Walsh-Hadamard transforms and nothing lost.
    pub lossless: bool,
}

impl FrameState<'_> {
    /// The transform size blocks of `bsize` use, or may use at most.
    fn max_tx(&self, bsize: u8) -> u8 {
        if self.lossless { 0 } else { max_tx(bsize) }
    }

    #[inline]
    fn rd(&self, rate: u32, dist: u64) -> i64 {
        ((rate as i64 * self.rdmult + 256) >> 9) + ((dist as i64) << 11)
    }

    #[inline]
    fn sad_cost(&self, rate: u32) -> u32 {
        ((rate as u64 * self.sad_per_bit as u64 + 256) >> 9) as u32
    }
}

/// The result of coding one block one way.
struct Outcome {
    /// The reconstruction, with the samples above and to the left at -1.
    planes: [Plane; 3],
    levels: Vec<i16>,
    /// Coefficient flags of each 4x4 unit, 16 per row.
    nz: [[u8; 256]; 3],
    mi: Mi,
    cost: i64,
    /// Where the block is, in 8x8 units (row, column).
    at: (usize, usize),
}

impl Outcome {
    fn new(n: usize) -> Self {
        Self {
            planes: [Plane::new(n, n, 1), Plane::new(n / 2, n / 2, 1), Plane::new(n / 2, n / 2, 1)],
            levels: Vec::new(),
            nz: [[0; 256]; 3],
            mi: Mi::default(),
            cost: i64::MAX,
            at: (0, 0),
        }
    }
}

/// The samples, flags, mode info and levels of a square, kept aside.
#[derive(Default)]
struct Snapshot {
    levels: Vec<i16>,
    planes: [Vec<u8>; 3],
    nz: [Vec<u8>; 3],
    grid: Vec<Mi>,
}

/// A square coded whole or as two halves, across or down.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    None = 0,
    Horz = 1,
    Vert = 2,
}

/// Where the outcomes of a block go: those of a square coded whole, or
/// those of one of the halves.
#[derive(Clone, Copy)]
enum Slot {
    Whole,
    Half(usize),
}

/// Where a block is and what it sees.
struct Block {
    r: usize,
    c: usize,
    /// The square it is or is half of, and its own size.
    bsl: usize,
    bsize: u8,
    /// Width and height in samples.
    w: usize,
    h: usize,
    around: Around,
    have_above: bool,
    have_left: bool,
    /// Above and left coefficient flags per plane, as the tile writer keeps them.
    above: [[u8; 16]; 3],
    left: [[u8; 16]; 3],
}

/// Per-thread buffers.
struct Scratch {
    res: [i32; 1024],
    coef: [i32; 1024],
    dq: [i32; 1024],
    lv: [i16; 1024],
    pred: [Plane; 3],
    tmp: [u8; 64 * 64],
}

/// Searches the superblocks of one tile.
pub(super) struct Worker<'a> {
    f: &'a FrameState<'a>,
    col_start: usize,
    col_end: usize,
    /// Levels of the superblock row so far, as the tile writer reads them.
    pub levels: Vec<i16>,
    /// Per square size: the best outcome and a trial.
    outs: Vec<[Outcome; 2]>,
    /// Per square size: the best halves across, the best halves down, and a trial.
    halves: Vec<[Outcome; 5]>,
    s: Box<Scratch>,
}

impl<'a> Worker<'a> {
    pub fn new(f: &'a FrameState<'a>, col_start: usize, col_end: usize) -> Self {
        Self {
            f,
            col_start,
            col_end,
            levels: Vec::new(),
            outs: (0..4).map(|b| [Outcome::new(8 << b), Outcome::new(8 << b)]).collect(),
            halves: (0..4).map(|b| std::array::from_fn(|_| Outcome::new(8 << b))).collect(),
            s: Box::new(Scratch {
                res: [0; 1024],
                coef: [0; 1024],
                dq: [0; 1024],
                lv: [0; 1024],
                pred: [Plane::new(64, 64, 0), Plane::new(32, 32, 0), Plane::new(32, 32, 0)],
                tmp: [0; 64 * 64],
            }),
        }
    }

    pub fn col_start(&self) -> usize {
        self.col_start
    }

    /// Searches, codes and reconstructs the superblock at (`r`, `c`).
    pub fn superblock(&mut self, r: usize, c: usize) {
        self.search(r, c, 3, None);
    }

    fn search(&mut self, r: usize, c: usize, bsl: usize, hint: Option<(i8, Mv)>) -> i64 {
        let f = self.f;
        if r >= f.mi_rows || c >= f.mi_cols {
            return 0;
        }
        let half = (1usize << bsl) >> 1;
        let forced = bsl > 0 && !(r + half < f.mi_rows && c + half < f.mi_cols);
        let rates = if !forced {
            let n8 = 1usize << bsl;
            let above = r > 0 && dims8(f.grid.get((r - 1) * f.mi_cols + c).bsize).0 < n8;
            let left = c > self.col_start && dims8(f.grid.get(r * f.mi_cols + c - 1).bsize).1 < n8;
            let ctx = bsl * 4 + (left as usize) * 2 + above as usize;
            f.modes.partition[ctx]
        } else {
            [0; 4]
        };
        let start = self.levels.len();
        let mut best = i64::MAX;
        let mut next_hint = hint;
        if !forced && !(f.key && bsl == 3) {
            self.none(r, c, bsl, hint);
            let o = &self.outs[bsl][0];
            best = o.cost.saturating_add(f.rd(rates[0], 0));
            if o.mi.is_inter() {
                next_hint = Some((o.mi.ref_frame, o.mi.mv));
            }
            if bsl == 0 || self.good_enough(bsl) {
                return best;
            }
        }
        // The children's levels replace the whole block's.
        self.levels.truncate(start);
        let mut total = f.rd(rates[3], 0);
        for (dr, dc) in [(0, 0), (0, half), (half, 0), (half, half)] {
            total = total.saturating_add(self.search(r + dr, c + dc, bsl - 1, next_hint));
            if total >= best {
                break;
            }
        }
        if total >= best {
            self.recommit(start, bsl, Part::None);
            return best;
        }
        // Where splitting beats the whole, the halves across and down may
        // beat both, inter coded, at the slower speed.
        if f.speed == Speed::Fast || f.key || best == i64::MAX {
            return total;
        }
        let split = self.save(r, c, bsl, start);
        let (mut best, mut winner) = (total, None);
        for part in [Part::Horz, Part::Vert] {
            let rate = f.rd(rates[part as usize], 0);
            self.levels.truncate(start);
            let cost = self.halves(r, c, bsl, part, next_hint, best.saturating_sub(rate));
            if cost.saturating_add(rate) < best {
                (best, winner) = (cost + rate, Some(part));
            } else if let Some(part) = winner {
                self.recommit(start, bsl, part);
            } else {
                self.restore(r, c, bsl, start, &split);
            }
        }
        best
    }

    /// What the frame holds of the square: to put back after trials.
    fn save(&self, r: usize, c: usize, bsl: usize, start: usize) -> Snapshot {
        let f = self.f;
        let n8 = 1usize << bsl;
        let mut snap = Snapshot { levels: self.levels[start..].to_vec(), ..Snapshot::default() };
        for p in 0..3 {
            let ss = (p > 0) as usize;
            let (x, y, n) = ((c * 8) >> ss, (r * 8) >> ss, (n8 * 8) >> ss);
            for row in 0..n {
                snap.planes[p].extend_from_slice(f.recon[p].row(x as isize, (y + row) as isize, n));
            }
            let (x4, y4, n4, stride) = (x / 4, y / 4, n / 4, f.nz_stride[p]);
            for row in 0..n4 {
                snap.nz[p].extend_from_slice(f.nz[p].slice((y4 + row) * stride + x4, n4));
            }
        }
        for rr in r..(r + n8).min(f.mi_rows) {
            for cc in c..(c + n8).min(f.mi_cols) {
                snap.grid.push(f.grid.get(rr * f.mi_cols + cc));
            }
        }
        snap
    }

    fn restore(&mut self, r: usize, c: usize, bsl: usize, start: usize, snap: &Snapshot) {
        let f = self.f;
        let n8 = 1usize << bsl;
        self.levels.truncate(start);
        self.levels.extend_from_slice(&snap.levels);
        for p in 0..3 {
            let ss = (p > 0) as usize;
            let (x, y, n) = ((c * 8) >> ss, (r * 8) >> ss, (n8 * 8) >> ss);
            for row in 0..n {
                f.recon[p].row_mut(x as isize, (y + row) as isize, n).copy_from_slice(&snap.planes[p][row * n..row * n + n]);
            }
            let (x4, y4, n4, stride) = (x / 4, y / 4, n / 4, f.nz_stride[p]);
            for row in 0..n4 {
                f.nz[p].slice_mut((y4 + row) * stride + x4, n4).copy_from_slice(&snap.nz[p][row * n4..row * n4 + n4]);
            }
        }
        let mut k = 0;
        for rr in r..(r + n8).min(f.mi_rows) {
            for cc in c..(c + n8).min(f.mi_cols) {
                f.grid.set(rr * f.mi_cols + cc, snap.grid[k]);
                k += 1;
            }
        }
    }

    /// Puts the best way found for the square back into the frame, after a
    /// trial that lost.
    fn recommit(&mut self, start: usize, bsl: usize, winner: Part) {
        self.levels.truncate(start);
        let f = self.f;
        match winner {
            Part::None => commit(f, &mut self.levels, &self.outs[bsl][0]),
            Part::Horz | Part::Vert => {
                let k = if winner == Part::Horz { 0 } else { 2 };
                commit(f, &mut self.levels, &self.halves[bsl][k]);
                commit(f, &mut self.levels, &self.halves[bsl][k + 1]);
            }
        }
    }

    /// Codes the square at (`r`, `c`) as two halves and commits them;
    /// gives their cost, or `i64::MAX` once it reaches `limit`.
    fn halves(&mut self, r: usize, c: usize, bsl: usize, part: Part, hint: Option<(i8, Mv)>, limit: i64) -> i64 {
        let f = self.f;
        let half = 1usize << (bsl - 1);
        let (bsize, second, k) = match part {
            Part::Horz => (square(bsl) - 1, (r + half, c), 0),
            _ => (square(bsl) - 2, (r, c + half), 2),
        };
        let mut total = 0i64;
        for (i, (rr, cc)) in [(r, c), second].into_iter().enumerate() {
            let b = self.block(rr, cc, bsl, bsize);
            self.halves[bsl][k + i].cost = i64::MAX;
            self.inter(&b, hint, Slot::Half(k + i));
            total = total.saturating_add(self.halves[bsl][k + i].cost);
            if total >= limit {
                return i64::MAX;
            }
            commit(f, &mut self.levels, &self.halves[bsl][k + i]);
        }
        total
    }

    /// Whether the block coded whole is good enough to skip splitting it.
    fn good_enough(&self, bsl: usize) -> bool {
        let o = &self.outs[bsl][0];
        if self.f.speed == Speed::Fast {
            o.mi.is_inter() && o.mi.skip
        } else {
            o.mi.is_inter() && o.mi.skip && bsl <= 1
        }
    }

    fn block(&self, r: usize, c: usize, bsl: usize, bsize: u8) -> Block {
        let f = self.f;
        let (w8, h8) = dims8(bsize);
        let mut b = Block {
            r,
            c,
            bsl,
            bsize,
            w: w8 * 8,
            h: h8 * 8,
            around: Around::new(&f.grid, f.mi_cols, r, c, self.col_start),
            have_above: r > 0,
            have_left: c > self.col_start,
            above: [[0; 16]; 3],
            left: [[0; 16]; 3],
        };
        for p in 0..3 {
            let ss = (p > 0) as usize;
            let (w4, h4) = ((w8 * 2) >> ss, (h8 * 2) >> ss);
            let (x4, y4) = ((c * 2) >> ss, (r * 2) >> ss);
            let stride = f.nz_stride[p];
            if b.have_above {
                b.above[p][..w4].copy_from_slice(f.nz[p].slice((y4 - 1) * stride + x4, w4));
            }
            if b.have_left {
                for i in 0..h4 {
                    b.left[p][i] = f.nz[p].get((y4 + i) * stride + x4 - 1);
                }
            }
        }
        b
    }

    /// Codes the square at (`r`, `c`) whole, the best way found, and commits it.
    fn none(&mut self, r: usize, c: usize, bsl: usize, hint: Option<(i8, Mv)>) {
        let f = self.f;
        let b = self.block(r, c, bsl, square(bsl));
        self.outs[bsl][0].cost = i64::MAX;
        let inter_sad = if f.key { u32::MAX } else { self.inter(&b, hint, Slot::Whole) };
        if bsl < 3 {
            self.intra(&b, inter_sad);
        }
        commit(f, &mut self.levels, &self.outs[bsl][0]);
    }

    /// Tries the best inter modes by SAD on the block, keeping the best in
    /// `slot`; gives the lowest SAD seen. `hint`: the reference and vector
    /// the square around it took.
    fn inter(&mut self, b: &Block, hint: Option<(i8, Mv)>, slot: Slot) -> u32 {
        let f = self.f;
        let n = Neighbours {
            grid: &f.grid,
            prev: f.prev,
            mi_cols: f.mi_cols,
            mi_rows: f.mi_rows,
            col_start: self.col_start,
            col_end: self.col_end,
        };
        let several = f.refs.iter().flatten().count() > 1;
        let mut list: Vec<(u32, u8, Mv, i8, Candidates)> = Vec::with_capacity(12);
        for (i, reference) in f.refs.iter().enumerate() {
            let Some(reference) = reference else { continue };
            let ref_frame = i as i8 + 1;
            let cand = n.candidates(b.r, b.c, b.bsize, ref_frame);
            // With one reference its cost is the same for every mode.
            let ref_cost = if several { f.sad_cost(f.modes.reference(&b.around, ref_frame)) } else { 0 };
            // Vectors are searched for in LAST, in the others from 16x16 up,
            // and for halves near the square's own only.
            let own = hint.filter(|h| h.0 == ref_frame).map(|h| h.1);
            let steps: Option<&[i32]> = match slot {
                Slot::Whole if ref_frame == LAST_FRAME || b.bsl > 0 => {
                    Some(if f.speed == Speed::Fast { &[4, 2, 1] } else { &[16, 8, 4, 2, 1] })
                }
                Slot::Half(_) if own.is_some() || (hint.is_none() && ref_frame == LAST_FRAME) => Some(&[2, 1]),
                _ => None,
            };
            for (sad, mode, mv) in self.inter_candidates(b, reference, &cand, own, steps) {
                list.push((sad.saturating_add(ref_cost), mode, mv, ref_frame, cand));
            }
        }
        list.sort_by_key(|m| m.0);
        let tries = if f.speed == Speed::Fast { 1 } else { 2 };
        let mut inter_sad = u32::MAX;
        for &(sad, mode, mv, ref_frame, cand) in list.iter().take(tries) {
            inter_sad = inter_sad.min(sad);
            let reference = f.refs[ref_frame as usize - 1].expect("a reference");
            let (best, trial) = match slot {
                Slot::Whole => {
                    let [best, trial] = &mut self.outs[b.bsl];
                    (best, trial)
                }
                Slot::Half(k) => {
                    let (kept, rest) = self.halves[b.bsl].split_at_mut(4);
                    (&mut kept[k], &mut rest[0])
                }
            };
            encode_inter(f, &mut self.s, trial, b, (reference, ref_frame), &cand, mode, mv);
            if trial.cost < best.cost {
                std::mem::swap(best, trial);
            }
        }
        inter_sad
    }

    /// Candidate inter modes with their approximate costs, by luma SAD.
    /// `steps`: of the motion search for NEWMV, none to leave it out.
    fn inter_candidates(
        &mut self,
        b: &Block,
        last: &Reference,
        cand: &Candidates,
        hint: Option<Mv>,
        steps: Option<&[i32]>,
    ) -> Vec<(u32, u8, Mv)> {
        let f = self.f;
        let ctx = cand.mode_ctx as usize;
        let mut out: Vec<(u32, u8, Mv)> = Vec::with_capacity(4);
        let mut modes = vec![(NEARESTMV, cand.nearest), (NEARMV, cand.near), (ZEROMV, Mv::ZERO)];
        if let Some(steps) = steps {
            modes.push((NEWMV, self.motion_search(b, last, cand, hint, steps).0));
        }
        for (mode, mv) in modes {
            let mut rate = f.modes.inter_mode[ctx][(mode - NEARESTMV) as usize];
            if mode == NEWMV {
                rate += f.modes.mv(mv, cand.nearest);
            }
            if let Some(e) = out.iter_mut().find(|e| e.2 == mv) {
                // The same vector: keep the cheaper mode.
                let old_rate = f.modes.inter_mode[ctx][(e.1 - NEARESTMV) as usize]
                    + if e.1 == NEWMV { f.modes.mv(e.2, cand.nearest) } else { 0 };
                if rate < old_rate {
                    e.0 = e.0 - f.sad_cost(old_rate) + f.sad_cost(rate);
                    e.1 = mode;
                }
                continue;
            }
            let clamped = clamp_mv(f, b, mv, 0);
            let (qx, qy) = (clamped.1 >> 2, clamped.0 >> 2);
            let sad = self.sub_sad(b, last, (qx, qy), u32::MAX);
            out.push((sad.saturating_add(f.sad_cost(rate)), mode, mv));
        }
        out
    }

    /// SAD of the luma block against the reference displaced by `q` quarter
    /// samples (column, row), the quarter positions approximated by
    /// averaging the half-sample planes.
    fn sub_sad(&mut self, b: &Block, last: &Reference, q: (i32, i32), _limit: u32) -> u32 {
        let f = self.f;
        let (w, h) = (b.w, b.h);
        let (x0, y0) = (b.c as i32 * 8, b.r as i32 * 8);
        let src = &f.src.planes[0];
        let s_at = src.at(x0 as isize, y0 as isize);
        let (qx, qy) = (x0 * 4 + q.0, y0 * 4 + q.1);
        let half = |hx: i32, hy: i32| -> (&Plane, usize) {
            let plane = match (hx & 1, hy & 1) {
                (0, 0) => &last.pic.planes[0],
                (1, 0) => &last.half[0],
                (0, _) => &last.half[1],
                _ => &last.half[2],
            };
            (plane, plane.at((hx >> 1) as isize, (hy >> 1) as isize))
        };
        if qx & 1 == 0 && qy & 1 == 0 {
            let (p, at) = half(qx >> 1, qy >> 1);
            return predict::sad(&src.data[s_at..], src.stride, &p.data[at..], p.stride, w, h);
        }
        let (hx0, hx1) = (qx >> 1, (qx + 1) >> 1);
        let (hy0, hy1) = (qy >> 1, (qy + 1) >> 1);
        let (a, a_at) = half(hx0, hy0);
        let (d, d_at) = half(hx1, hy1);
        let tmp = &mut self.s.tmp;
        if hx0 != hx1 && hy0 != hy1 {
            let (bp, b_at) = half(hx1, hy0);
            let (cp, c_at) = half(hx0, hy1);
            for y in 0..h {
                let (ra, rb) = (&a.data[a_at + y * a.stride..], &bp.data[b_at + y * bp.stride..]);
                let (rc, rd) = (&cp.data[c_at + y * cp.stride..], &d.data[d_at + y * d.stride..]);
                for x in 0..w {
                    tmp[y * w + x] = ((ra[x] as u16 + rb[x] as u16 + rc[x] as u16 + rd[x] as u16 + 2) >> 2) as u8;
                }
            }
        } else {
            for y in 0..h {
                let (ra, rd) = (&a.data[a_at + y * a.stride..], &d.data[d_at + y * d.stride..]);
                for x in 0..w {
                    tmp[y * w + x] = ((ra[x] as u16 + rd[x] as u16 + 1) >> 1) as u8;
                }
            }
        }
        predict::sad(&src.data[s_at..], src.stride, &tmp[..], w, w, h)
    }

    /// Integer diamond search, then half and quarter sample refinement.
    /// Returns the vector (1/8 units, quarter precision) and its cost.
    fn motion_search(
        &mut self,
        b: &Block,
        last: &Reference,
        cand: &Candidates,
        hint: Option<Mv>,
        steps: &[i32],
    ) -> (Mv, u32) {
        let f = self.f;
        let (w, h) = (b.w as i32, b.h as i32);
        let (x0, y0) = (b.c as i32 * 8, b.r as i32 * 8);
        // Keep the block where the decoder would not clamp its vector,
        // within reach of the cost tables.
        let near = |v: i16| v as i32 / 8;
        let reach = MV_MAX / 8 - 2;
        let lo_c = (-(x0 + w + 2)).max(near(cand.nearest.col) - reach);
        let hi_c = (f.mi_cols as i32 * 8 - x0 + 1).min(near(cand.nearest.col) + reach);
        let lo_r = (-(y0 + h + 2)).max(near(cand.nearest.row) - reach);
        let hi_r = (f.mi_rows as i32 * 8 - y0 + 1).min(near(cand.nearest.row) + reach);
        let src = &f.src.planes[0];
        let refp = &last.pic.planes[0];
        let s_at = src.at(x0 as isize, y0 as isize);
        let cost_of = |mv: Mv| f.sad_cost(f.modes.mv(mv, cand.nearest));
        let int_cost = |mx: i32, my: i32| -> u32 {
            let at = refp.at((x0 + mx) as isize, (y0 + my) as isize);
            predict::sad(&src.data[s_at..], src.stride, &refp.data[at..], refp.stride, w as usize, h as usize)
                + cost_of(Mv::new(my * 8, mx * 8))
        };
        let mut starts = vec![Mv::ZERO, cand.nearest, cand.near];
        starts.extend(hint);
        let (mut bx, mut by, mut best) = (0, 0, u32::MAX);
        for mv in starts {
            let mx = ((mv.col as i32 + 4) >> 3).clamp(lo_c, hi_c);
            let my = ((mv.row as i32 + 4) >> 3).clamp(lo_r, hi_r);
            let c = int_cost(mx, my);
            if c < best {
                (bx, by, best) = (mx, my, c);
            }
        }
        for &step in steps {
            for _ in 0..16 {
                let (cx, cy) = (bx, by);
                for (dx, dy) in [(0, -1), (-1, 0), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    let (mx, my) = (cx + dx * step, cy + dy * step);
                    if mx < lo_c || mx > hi_c || my < lo_r || my > hi_r {
                        continue;
                    }
                    let c = int_cost(mx, my);
                    if c < best {
                        (bx, by, best) = (mx, my, c);
                    }
                }
                if (bx, by) == (cx, cy) {
                    break;
                }
            }
        }
        // Half, then quarter samples, in quarter units.
        let (mut qx, mut qy) = (bx * 4, by * 4);
        for step in [2, 1] {
            let (cx, cy) = (qx, qy);
            for (dx, dy) in [(0, -1), (-1, 0), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                let (mx, my) = (cx + dx * step, cy + dy * step);
                if mx < lo_c * 4 || mx > hi_c * 4 || my < lo_r * 4 || my > hi_r * 4 {
                    continue;
                }
                let c = self.sub_sad(b, last, (mx, my), best).saturating_add(cost_of(Mv::new(my * 2, mx * 2)));
                if c < best {
                    (qx, qy, best) = (mx, my, c);
                }
            }
        }
        (Mv::new(qy * 2, qx * 2), best)
    }

    /// Tries intra coding, if it may beat what inter coding found.
    fn intra(&mut self, b: &Block, inter_sad: u32) {
        let f = self.f;
        let bsl = b.bsl;
        let n = b.w;
        let trial = &mut self.outs[bsl][1];
        fill_apron(f, b, trial);
        let max_x = f.mi_cols * 8 - 1 - b.c * 8;
        let max_y = f.mi_rows * 8 - 1 - b.r * 8;
        let src = &f.src.planes[0];
        let s_at = src.at(b.c as isize * 8, b.r as isize * 8);
        let modes: &[u8] = if f.speed == Speed::Fast {
            &[DC_PRED, V_PRED, H_PRED, TM_PRED]
        } else {
            &[DC_PRED, V_PRED, H_PRED, TM_PRED, D45_PRED, D135_PRED, D117_PRED, D153_PRED, D207_PRED, D63_PRED]
        };
        let e = predict::edges(&trial.planes[0], 0, 0, n, max_x, max_y, b.have_left, b.have_above, false);
        let mut ranked: Vec<(u32, u8)> = Vec::with_capacity(modes.len());
        for &mode in modes {
            predict::intra(mode, n, &e, &mut self.s.tmp, n);
            let satd = predict::satd(&src.data[s_at..], src.stride, &self.s.tmp, n, n, n);
            ranked.push((satd.saturating_add(f.sad_cost(y_mode_rate(f, b, mode))), mode));
        }
        ranked.sort_by_key(|m| m.0);
        if !f.key && ranked[0].0 > inter_sad.saturating_add(inter_sad / 4) {
            return;
        }
        // Chroma mode by SATD over both planes.
        let y_mode = ranked[0].1;
        let cn = n / 2;
        let (cmax_x, cmax_y) = (f.mi_cols * 4 - 1 - b.c * 4, f.mi_rows * 4 - 1 - b.r * 4);
        let mut uv_best = (u32::MAX, DC_PRED);
        let uv_modes = [DC_PRED, V_PRED, H_PRED, TM_PRED, y_mode];
        for (i, &mode) in uv_modes.iter().enumerate() {
            if i == 4 && uv_modes[..4].contains(&mode) {
                continue;
            }
            let mut total = f.sad_cost(uv_mode_rate(f, y_mode, mode));
            for p in 1..3 {
                let e = predict::edges(&trial.planes[p], 0, 0, cn, cmax_x, cmax_y, b.have_left, b.have_above, false);
                predict::intra(mode, cn, &e, &mut self.s.tmp, cn);
                let sp = &f.src.planes[p];
                let at = sp.at(b.c as isize * 4, b.r as isize * 4);
                total = total.saturating_add(predict::satd(&sp.data[at..], sp.stride, &self.s.tmp, cn, cn, cn));
            }
            if total < uv_best.0 {
                uv_best = (total, mode);
            }
        }
        let tries = if f.speed == Speed::Fast { 1 } else { 2 };
        let max = f.max_tx(b.bsize);
        for &(_, mode) in ranked.iter().take(tries) {
            let mut sizes = vec![max];
            if f.speed == Speed::Good && b.bsl == 0 && max > 0 {
                sizes.push(0);
            }
            for tx in sizes {
                let [best, trial] = &mut self.outs[bsl];
                encode_intra(f, &mut self.s, trial, b, mode, uv_best.1, tx);
                if trial.cost < best.cost {
                    std::mem::swap(best, trial);
                }
            }
        }
    }
}

/// Writes an outcome into the frame: samples, coefficient flags, mode info
/// and levels.
fn commit(f: &FrameState, levels: &mut Vec<i16>, o: &Outcome) {
    let (r, c) = o.at;
    let (w8, h8) = dims8(o.mi.bsize);
    for (p, plane) in o.planes.iter().enumerate() {
        let ss = (p > 0) as usize;
        let (pw, ph) = ((w8 * 8) >> ss, (h8 * 8) >> ss);
        let (x, y) = ((c * 8) >> ss, (r * 8) >> ss);
        for row in 0..ph {
            let at = plane.at(0, row as isize);
            f.recon[p].row_mut(x as isize, (y + row) as isize, pw).copy_from_slice(&plane.data[at..at + pw]);
        }
        let (w4, h4) = (pw / 4, ph / 4);
        let (x4, y4) = (x / 4, y / 4);
        let stride = f.nz_stride[p];
        for row in 0..h4 {
            f.nz[p].slice_mut((y4 + row) * stride + x4, w4).copy_from_slice(&o.nz[p][row * 16..row * 16 + w4]);
        }
    }
    for rr in r..(r + h8).min(f.mi_rows) {
        for cc in c..(c + w8).min(f.mi_cols) {
            f.grid.set(rr * f.mi_cols + cc, o.mi);
        }
    }
    levels.extend_from_slice(&o.levels);
}

/// Copies the reconstructed samples above and to the left of the block into
/// the outcome's border, for intra prediction.
fn fill_apron(f: &FrameState, b: &Block, o: &mut Outcome) {
    for (p, plane) in o.planes.iter_mut().enumerate() {
        let ss = (p > 0) as usize;
        let (pw, ph) = (b.w >> ss, b.h >> ss);
        let (x, y) = (((b.c * 8) >> ss) as isize, ((b.r * 8) >> ss) as isize);
        if b.have_above {
            let at = plane.at(-1, -1);
            plane.data[at..at + pw + 1].copy_from_slice(f.recon[p].row(x - 1, y - 1, pw + 1));
        }
        if b.have_left {
            for i in 0..ph {
                let at = plane.at(-1, i as isize);
                plane.data[at] = f.recon[p].cells.get(f.recon[p].at(x - 1, y + i as isize));
            }
        }
    }
}

fn y_mode_rate(f: &FrameState, b: &Block, mode: u8) -> u32 {
    if f.key {
        let (a, l) = b.around.kf_modes();
        f.modes.kf_y[a][l][mode as usize]
    } else {
        const SIZE_GROUP: [usize; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3];
        f.modes.y_mode[SIZE_GROUP[b.bsize as usize]][mode as usize]
    }
}

fn uv_mode_rate(f: &FrameState, y_mode: u8, mode: u8) -> u32 {
    if f.key {
        f.modes.kf_uv[y_mode as usize][mode as usize]
    } else {
        f.modes.uv_mode[y_mode as usize][mode as usize]
    }
}

/// The vector the decoder predicts plane `p` with, in 1/16 samples of the
/// plane (row, column).
fn clamp_mv(f: &FrameState, b: &Block, mv: Mv, p: usize) -> (i32, i32) {
    let ss = (p > 0) as i32;
    let (w8, h8) = (b.w as i32 / 8, b.h as i32 / 8);
    let (r, c) = (b.r as i32, b.c as i32);
    let to_top = -((r * 8) * 16) >> ss;
    let to_bottom = (((f.mi_rows as i32 - h8 - r) * 8) * 16) >> ss;
    let to_left = -((c * 8) * 16) >> ss;
    let to_right = (((f.mi_cols as i32 - w8 - c) * 8) * 16) >> ss;
    let spel_left = (4 + ((w8 * 8) >> ss)) << 4;
    let spel_right = spel_left - 16;
    let spel_top = (4 + ((h8 * 8) >> ss)) << 4;
    let spel_bottom = spel_top - 16;
    let row = ((2 * mv.row as i32) >> ss).clamp(to_top - spel_top, to_bottom + spel_bottom);
    let col = ((2 * mv.col as i32) >> ss).clamp(to_left - spel_left, to_right + spel_right);
    (row, col)
}

/// Number of visible 4x4 columns and rows of plane `p` of the block.
fn visible(f: &FrameState, b: &Block, p: usize) -> (usize, usize) {
    let ss = (p > 0) as usize;
    let (w4, h4) = ((b.w / 4) >> ss, (b.h / 4) >> ss);
    let (x4, y4) = ((b.c * 2) >> ss, (b.r * 2) >> ss);
    (w4.min(((f.mi_cols * 2) >> ss) - x4), h4.min(((f.mi_rows * 2) >> ss) - y4))
}

/// Sum of squared errors of the visible part of the outcome.
fn distortion(f: &FrameState, b: &Block, o: &Outcome) -> u64 {
    let mut total = 0;
    for p in 0..3 {
        let ss = (p > 0) as usize;
        let (w4, h4) = visible(f, b, p);
        let src = &f.src.planes[p];
        let s_at = src.at(((b.c * 8) >> ss) as isize, ((b.r * 8) >> ss) as isize);
        let pl = &o.planes[p];
        let at = pl.at(0, 0);
        total += predict::sse(&src.data[s_at..], src.stride, &pl.data[at..], pl.stride, w4 * 4, h4 * 4);
    }
    total
}

/// Codes one transform block whose prediction is in `o` at (`x`, `y`) of
/// plane `p`: quantizes the residual, reconstructs, and appends the levels.
/// Returns whether any level is nonzero, and the token cost.
#[allow(clippy::too_many_arguments)]
fn code_tx(
    f: &FrameState,
    s: &mut Scratch,
    o: &mut Outcome,
    b: &Block,
    p: usize,
    (x, y): (usize, usize),
    tx: usize,
    ty: u8,
    ctx0: usize,
) -> (bool, u32) {
    let size = 4 << tx;
    let ss = (p > 0) as usize;
    let src = &f.src.planes[p];
    let s_at = src.at((((b.c * 8) >> ss) + x) as isize, (((b.r * 8) >> ss) + y) as isize);
    let plane = &mut o.planes[p];
    let d_at = plane.at(x as isize, y as isize);
    for i in 0..size {
        let sr = &src.data[s_at + i * src.stride..s_at + i * src.stride + size];
        let pr = &plane.data[d_at + i * plane.stride..d_at + i * plane.stride + size];
        for j in 0..size {
            s.res[i * size + j] = sr[j] as i32 - pr[j] as i32;
        }
    }
    if f.lossless {
        txfm::forward_wht(&s.res[..16], &mut s.coef[..16]);
    } else {
        txfm::forward(tx, ty, &s.res[..size * size], &mut s.coef[..size * size]);
    }
    let scan = tokens::scan(tx, ty);
    let [dcq, acq] = if p == 0 { f.q.y } else { f.q.uv };
    let inter = o.mi.is_inter();
    // Rounding toward zero a little more for inter blocks.
    let round = if inter { 40 } else { 48 };
    let shift = (tx == 3) as i32;
    let mut eob = 0;
    for k in 0..size * size {
        let idx = scan.order[k] as usize;
        let q = if k == 0 { dcq } else { acq };
        let c = s.coef[idx];
        let a = c.unsigned_abs() as i64;
        let mut level = (((a << shift) + ((q as i64 * round) >> 7)) / q as i64) as i32;
        // Dequantized values must fit 16 bits.
        level = level.min((32767 << shift) / q).min(tokens::MAX_LEVEL as i32);
        s.lv[k] = if c < 0 { -level } else { level } as i16;
        if level != 0 {
            eob = k + 1;
        }
    }
    let levels = &s.lv[..eob];
    o.levels.push(eob as i16);
    o.levels.extend_from_slice(levels);
    if eob > 0 {
        s.dq[..size * size].fill(0);
        for (k, &l) in levels.iter().enumerate() {
            let idx = scan.order[k] as usize;
            let q = if k == 0 { dcq } else { acq };
            let v = (l.unsigned_abs() as i32 * q) >> shift;
            s.dq[idx] = if l < 0 { -v } else { v };
        }
        if f.lossless {
            txfm::inverse_wht_add(&s.dq[..16], &mut plane.data[d_at..], plane.stride);
        } else {
            txfm::inverse_add(tx, ty, &s.dq[..size * size], eob, &mut plane.data[d_at..], plane.stride);
        }
    }
    let rate = f.tokens.block(tx, ss, inter as usize, scan, levels, ctx0);
    (eob > 0, rate)
}

/// Codes the residual of every plane of a block whose prediction is in `o`
/// (inter) or predicts it transform block by transform block (intra).
/// Returns the token cost and whether any level is nonzero.
fn code_residual(f: &FrameState, s: &mut Scratch, o: &mut Outcome, b: &Block) -> (u32, bool) {
    let mut rate = 0;
    let mut any = false;
    let mi = o.mi;
    let (mut above, mut left) = (b.above, b.left);
    o.levels.clear();
    for p in 0..3 {
        let ss = (p > 0) as usize;
        let tx = if p > 0 { uv_tx(b.bsize, mi.tx) } else { mi.tx } as usize;
        let step = 1usize << tx;
        let (n4w, n4h) = ((b.w / 4) >> ss, (b.h / 4) >> ss);
        let (w4, h4) = visible(f, b, p);
        let intra = !mi.is_inter();
        let mode = if p == 0 { mi.y_mode } else { mi.uv_mode };
        let ty = if p == 0 && intra && tx < 3 && !f.lossless { MODE_TX_TYPE[mode as usize] } else { 0 };
        let (max_x, max_y) = (
            ((f.mi_cols * 8) >> ss) - 1 - ((b.c * 8) >> ss),
            ((f.mi_rows * 8) >> ss) - 1 - ((b.r * 8) >> ss),
        );
        for y4 in (0..n4h).step_by(step) {
            for x4 in (0..n4w).step_by(step) {
                let mut nonzero = 0u8;
                if x4 < w4 && y4 < h4 {
                    if intra {
                        let plane = &mut o.planes[p];
                        let have_left = x4 > 0 || b.have_left;
                        let have_above = y4 > 0 || b.have_above;
                        let right = x4 + step < n4w;
                        let e = predict::edges(plane, x4 * 4, y4 * 4, 4 << tx, max_x, max_y, have_left, have_above, right);
                        let at = plane.at(x4 as isize * 4, y4 as isize * 4);
                        let stride = plane.stride;
                        predict::intra(mode, 4 << tx, &e, &mut plane.data[at..], stride);
                    }
                    let a = &above[p][x4..x4 + step.min(w4 - x4)];
                    let l = &left[p][y4..y4 + step.min(h4 - y4)];
                    let ctx0 = tokens::first_ctx(a, l);
                    let (nz, r) = code_tx(f, s, o, b, p, (x4 * 4, y4 * 4), tx, ty, ctx0);
                    rate += r;
                    any |= nz;
                    nonzero = nz as u8;
                }
                above[p][x4..x4 + step].fill(nonzero);
                left[p][y4..y4 + step].fill(nonzero);
                for row in y4..y4 + step {
                    o.nz[p][row * 16 + x4..row * 16 + x4 + step].fill(nonzero);
                }
            }
        }
    }
    (rate, any)
}

#[allow(clippy::too_many_arguments)]
fn encode_intra(f: &FrameState, s: &mut Scratch, o: &mut Outcome, b: &Block, y_mode: u8, uv_mode: u8, tx: u8) {
    o.mi = Mi { bsize: b.bsize, skip: false, tx, y_mode, uv_mode, ref_frame: INTRA_FRAME, mv: Mv::ZERO };
    o.at = (b.r, b.c);
    fill_apron(f, b, o);
    let (tokens, any) = code_residual(f, s, o, b);
    let max = f.max_tx(b.bsize);
    let skip_ctx = b.around.skip_ctx();
    let mut rate = y_mode_rate(f, b, y_mode)
        + uv_mode_rate(f, y_mode, uv_mode)
        + f.modes.tx[max as usize][b.around.tx_ctx(max)][tx as usize];
    if !f.key {
        rate += f.modes.is_inter[b.around.is_inter_ctx()][0];
    }
    if any {
        rate += f.modes.skip[skip_ctx][0] + tokens;
    } else {
        rate += f.modes.skip[skip_ctx][1];
        o.mi.skip = true;
        o.levels.clear();
    }
    o.cost = f.rd(rate, distortion(f, b, o));
}

#[allow(clippy::too_many_arguments)]
fn encode_inter(
    f: &FrameState,
    s: &mut Scratch,
    o: &mut Outcome,
    b: &Block,
    (reference, ref_frame): (&Reference, i8),
    cand: &Candidates,
    mode: u8,
    mv: Mv,
) {
    let max = f.max_tx(b.bsize);
    o.mi = Mi { bsize: b.bsize, skip: false, tx: max, y_mode: mode, uv_mode: DC_PRED, ref_frame, mv };
    o.at = (b.r, b.c);
    for p in 0..3 {
        let ss = (p > 0) as usize;
        let (pw, ph) = (b.w >> ss, b.h >> ss);
        let (x, y) = ((b.c * 8) >> ss, (b.r * 8) >> ss);
        let m = clamp_mv(f, b, mv, p);
        let plane = &mut o.planes[p];
        let at = plane.at(0, 0);
        let stride = plane.stride;
        predict::inter(&reference.pic.planes[p], x, y, pw, ph, m, &mut plane.data[at..], stride);
        let pred = &mut s.pred[p];
        for row in 0..ph {
            let from = &plane.data[at + row * stride..at + row * stride + pw];
            pred.data[row * pred.stride..row * pred.stride + pw].copy_from_slice(from);
        }
    }
    let skip_dist = distortion(f, b, o);
    let mut rate = f.modes.is_inter[b.around.is_inter_ctx()][1]
        + f.modes.reference(&b.around, ref_frame)
        + f.modes.inter_mode[cand.mode_ctx as usize][(mode - NEARESTMV) as usize];
    if mode == NEWMV {
        rate += f.modes.mv(mv, cand.nearest);
    }
    let skip_ctx = b.around.skip_ctx();
    // Lossless frames skip the residual only where there is none.
    let skip_cost = if f.lossless && skip_dist > 0 { i64::MAX } else { f.rd(rate + f.modes.skip[skip_ctx][1], skip_dist) };
    let (tokens, any) = code_residual(f, s, o, b);
    let coded_cost = if any {
        let tx_rate = f.modes.tx[max as usize][b.around.tx_ctx(max)][max as usize];
        f.rd(rate + f.modes.skip[skip_ctx][0] + tx_rate + tokens, distortion(f, b, o))
    } else {
        i64::MAX
    };
    if coded_cost < skip_cost {
        o.cost = coded_cost;
        return;
    }
    // No residual: the prediction is the reconstruction.
    o.mi.skip = true;
    o.levels.clear();
    for nz in &mut o.nz {
        nz.fill(0);
    }
    for p in 0..3 {
        let ss = (p > 0) as usize;
        let (pw, ph) = (b.w >> ss, b.h >> ss);
        let plane = &mut o.planes[p];
        let at = plane.at(0, 0);
        let pred = &s.pred[p];
        for row in 0..ph {
            let to = at + row * plane.stride;
            plane.data[to..to + pw].copy_from_slice(&pred.data[row * pred.stride..row * pred.stride + pw]);
        }
    }
    o.cost = skip_cost;
}
