//! Mode decision for one macroblock: intra modes, references, motion
//! vectors and coefficient levels, reconstructing it as the decoder will.

use crate::vp9enc::frame::{Cells, Picture, Plane, SharedPlane};
use crate::vp9enc::Speed;
use crate::webp::vp8::encoder::{satd4, trellis, Quant, D_SCALE};
use crate::webp::vp8::inter::{self, Bounds, MbInfo, Mv, RefPlane};
use crate::webp::vp8::predict::*;
use crate::webp::vp8::tables::KF_BMODE_PROBS;
use crate::webp::vp8::tokens::*;
use crate::webp::vp8::transform::{fdct, fwht, idct_add, iwht};
use crate::webp::vp8::trees::*;

/// References: last, golden, altref (the bitstream numbers them from 1).
pub(super) const LAST: usize = 0;
pub(super) const GOLDEN: usize = 1;
pub(super) const ALTREF: usize = 2;

/// Largest vector component the bitstream codes, in quarter samples.
const MV_MAX: i32 = 1023;

/// A reconstructed frame kept for prediction, with its luma at half-sample
/// positions (across, down, both) for the motion search.
pub(super) struct Reference {
    pub pic: Picture,
    pub half: [Plane; 3],
}

impl Reference {
    pub fn planes(&self) -> [RefPlane<'_>; 3] {
        self.pic.planes.each_ref().map(|p| RefPlane {
            buf: &p.data,
            stride: p.stride,
            origin: p.at(0, 0),
            w: p.width,
            h: p.height,
            border: p.border,
        })
    }
}

/// Bit costs of the modes of one frame, in 1/256 bit.
pub(super) struct ModeCosts {
    pub bits: [u16; 257],
    kf_y: [u32; 5],
    kf_uv: [u32; 4],
    kf_b: Box<[[[u32; 10]; 10]; 10]>,
    y: [u32; 5],
    uv: [u32; 4],
    b: [u32; 10],
    /// Intra or inter, last or not, golden or altref: the false then the true branch.
    intra: [u32; 2],
    last: [u32; 2],
    golden: [u32; 2],
    skip: [u32; 2],
    /// By component (rows, columns) and value from -`MV_MAX`.
    mv: [Vec<u32>; 2],
    split: [u32; 4],
    sub_mv: [[u32; 4]; 5],
}

/// What the search takes a frame's probabilities to be.
pub(super) struct Estimates<'a> {
    pub ymode: &'a [u8; 4],
    pub uvmode: &'a [u8; 3],
    pub mv: &'a [[u8; 19]; 2],
    pub intra: u8,
    pub last: u8,
    pub golden: u8,
    pub skip: u8,
}

fn tree_cost(bits: &[u16; 257], tree: &[i8], probs: &[u8], leaf: u8) -> u32 {
    let (path, n) = tree_path(tree, leaf);
    path[..n].iter().map(|&(i, bit)| cost(bits, probs[i], bit)).sum()
}

/// Cost of one vector component in quarter samples.
pub(super) fn mv_component_cost(bits: &[u16; 257], p: &[u8; 19], v: i32) -> u32 {
    let x = v.unsigned_abs();
    let mut c;
    if x < 8 {
        c = cost(bits, p[0], false) + tree_cost(bits, &SMALL_MV_TREE, &p[2..9], x as u8);
    } else {
        c = cost(bits, p[0], true);
        for i in (0..3).chain((4..10).rev()) {
            c += cost(bits, p[9 + i], (x >> i) & 1 == 1);
        }
        if x & 0xfff0 != 0 {
            c += cost(bits, p[9 + 3], (x >> 3) & 1 == 1);
        }
    }
    if x != 0 {
        c += cost(bits, p[1], v < 0);
    }
    c
}

impl ModeCosts {
    pub fn new(e: &Estimates) -> Self {
        let bits = bit_costs();
        let tc = |tree: &[i8], probs: &[u8], leaf: u8| tree_cost(&bits, tree, probs, leaf);
        let mut kf_b = Box::new([[[0; 10]; 10]; 10]);
        for (a, row) in kf_b.iter_mut().enumerate() {
            for (l, cell) in row.iter_mut().enumerate() {
                for (m, c) in cell.iter_mut().enumerate() {
                    *c = tc(&BMODE_TREE, &KF_BMODE_PROBS[a][l], m as u8);
                }
            }
        }
        let pair = |p: u8| [cost(&bits, p, false), cost(&bits, p, true)];
        let mut sub_mv = [[0; 4]; 5];
        for (ctx, row) in sub_mv.iter_mut().enumerate() {
            for (m, c) in row.iter_mut().enumerate() {
                *c = tc(&SUB_MV_TREE, &SUB_MV_PROBS[ctx], m as u8);
            }
        }
        let mv = std::array::from_fn(|comp| {
            (-MV_MAX..=MV_MAX).map(|v| mv_component_cost(&bits, &e.mv[comp], v)).collect()
        });
        Self {
            kf_y: std::array::from_fn(|m| tc(&KF_YMODE_TREE, &KF_YMODE_PROBS, m as u8)),
            kf_uv: std::array::from_fn(|m| tc(&UV_MODE_TREE, &KF_UV_MODE_PROBS, m as u8)),
            kf_b,
            y: std::array::from_fn(|m| tc(&YMODE_TREE, e.ymode, m as u8)),
            uv: std::array::from_fn(|m| tc(&UV_MODE_TREE, e.uvmode, m as u8)),
            b: std::array::from_fn(|m| tc(&BMODE_TREE, &BMODE_PROBS, m as u8)),
            intra: pair(e.intra),
            last: pair(e.last),
            golden: pair(e.golden),
            skip: pair(e.skip),
            mv,
            split: std::array::from_fn(|s| tc(&SPLIT_TREE, &SPLIT_PROBS, s as u8)),
            sub_mv,
            bits,
        }
    }

    /// Cost of coding `mv` against `best`, both in eighth samples.
    #[inline]
    fn mv(&self, mv: Mv, best: Mv) -> u32 {
        let (dy, dx) = ((mv.y - best.y) / 2, (mv.x - best.x) / 2);
        if dy.abs() > MV_MAX || dx.abs() > MV_MAX {
            return u32::MAX / 4;
        }
        self.mv[0][(dy + MV_MAX) as usize] + self.mv[1][(dx + MV_MAX) as usize]
    }

    /// Cost of choosing reference `r` (or intra) for an inter frame's macroblock.
    fn reference(&self, r: Option<usize>) -> u32 {
        match r {
            None => self.intra[0],
            Some(LAST) => self.intra[1] + self.last[0],
            Some(GOLDEN) => self.intra[1] + self.last[1] + self.golden[0],
            Some(_) => self.intra[1] + self.last[1] + self.golden[1],
        }
    }
}

/// What a macroblock leaves for its neighbours and for the writer.
#[derive(Clone, Copy)]
pub(super) struct Mb {
    pub info: MbInfo,
    pub uv_mode: u8,
    pub bmodes: [u8; 16],
    /// Split partitioning (index into `SPLITS`) and the vector of each subblock.
    pub split: u8,
    pub mvs: [Mv; 16],
    /// Levels of each block: 16 luma, 4 U, 4 V, the second order one.
    pub counts: [u8; 25],
    /// Where its levels start in its row's levels.
    pub start: u32,
    /// Token contexts it leaves below and to the right: luma 0..4, U 4..6,
    /// V 6..8 and the second order block, whose flag passes through
    /// macroblocks without one.
    pub nz_bottom: [u8; 9],
    pub nz_right: [u8; 9],
}

impl Default for Mb {
    fn default() -> Self {
        Self {
            info: MbInfo::default(),
            uv_mode: DC_PRED,
            bmodes: [B_DC_PRED; 16],
            split: 0,
            mvs: [Mv::ZERO; 16],
            counts: [0; 25],
            start: 0,
            nz_bottom: [0; 9],
            nz_right: [0; 9],
        }
    }
}

impl Mb {
    pub fn skip(&self) -> bool {
        self.counts.iter().all(|&c| c == 0)
    }

    pub fn has_y2(&self) -> bool {
        self.info.ymode != B_PRED && self.info.ymode != SPLITMV
    }

    /// Whether its inner edges are filtered.
    pub fn inner(&self) -> bool {
        !self.skip() || !self.has_y2()
    }
}

/// Quantizers of one frame.
pub(super) struct Quants {
    pub y: Quant,
    pub y2: Quant,
    pub uv: Quant,
}

/// What every thread of a frame shares.
pub(super) struct FrameState<'a> {
    pub key: bool,
    pub src: &'a Picture,
    /// The references to search; `None` for one that is another's copy.
    pub refs: [Option<&'a Reference>; 3],
    pub recon: [SharedPlane; 3],
    pub mbs: Cells<Mb>,
    pub mbw: usize,
    pub mbh: usize,
    pub modes: &'a ModeCosts,
    pub tokens: &'a TokenCosts,
    pub q: Quants,
    /// Lagrange multipliers of luma and chroma, in `D_SCALE / 256` per 1/256 bit.
    pub lam_y: u64,
    pub lam_uv: u64,
    /// SAD per 1/256 bit, times 256.
    pub sad_per_bit: u32,
    pub speed: Speed,
}

impl FrameState<'_> {
    #[inline]
    fn sad_cost(&self, rate: u32) -> u32 {
        ((rate as u64 * self.sad_per_bit as u64) >> 16) as u32
    }

    fn mb(&self, r: isize, c: isize) -> Mb {
        if r < 0 || c < 0 || c as usize >= self.mbw {
            Mb::default()
        } else {
            self.mbs.get(r as usize * self.mbw + c as usize)
        }
    }

    fn trellis(&self) -> bool {
        self.speed == Speed::Good
    }
}

/// Coded luma: reconstruction, levels (16 blocks, then the second order
/// one) and their counts, token bits and error.
#[derive(Clone)]
struct Luma {
    rec: [u8; 256],
    levels: [[i16; 16]; 17],
    counts: [u8; 17],
    rate: u32,
    dist: u64,
}

impl Luma {
    fn new() -> Self {
        Self { rec: [0; 256], levels: [[0; 16]; 17], counts: [0; 17], rate: 0, dist: 0 }
    }
}

#[derive(Clone)]
struct Chroma {
    rec: [[u8; 64]; 2],
    levels: [[i16; 16]; 8],
    counts: [u8; 8],
    rate: u32,
    dist: u64,
}

/// An inter mode to try: its SAD plus rate, reference, mode, vector, the
/// neighbours' vectors and the mode rates.
type Candidate = (u32, usize, u8, Mv, [Mv; 3], [u32; 5]);

/// A way to code the whole macroblock.
#[derive(Clone)]
struct Choice {
    score: u64,
    mb: Mb,
    luma: Luma,
    chroma: Chroma,
}

/// Where a macroblock is and what it sees.
struct Ctx {
    mx: usize,
    my: usize,
    src: [u8; 256],
    src_uv: [[u8; 64]; 2],
    /// Reconstructed edges: 16 above and 4 above-right, the left column, the corner.
    above: [u8; 20],
    left: [u8; 16],
    corner: u8,
    above_uv: [[u8; 8]; 2],
    left_uv: [[u8; 8]; 2],
    corner_uv: [u8; 2],
    /// Token contexts from the macroblocks above and to the left.
    top_nz: [u8; 9],
    left_nz: [u8; 9],
    above_mb: Mb,
    left_mb: Mb,
    above_left: MbInfo,
}

fn sse(a: &[u8], b: &[u8]) -> u64 {
    a.iter().zip(b).map(|(&x, &y)| (x as i32 - y as i32).pow(2) as u64).sum()
}

fn sad16(a: &[u8], a_stride: usize, b: &[u8], b_stride: usize, w: usize, h: usize) -> u32 {
    let mut sum = 0u32;
    for r in 0..h {
        let (x, y) = (&a[r * a_stride..r * a_stride + w], &b[r * b_stride..r * b_stride + w]);
        sum += x.iter().zip(y).map(|(&p, &q)| (p as i32 - q as i32).unsigned_abs()).sum::<u32>();
    }
    sum
}

/// SATD of a 16x16 block, in 4x4 Hadamard transforms.
fn satd16(a: &[u8; 256], b: &[u8]) -> u32 {
    let mut total = 0;
    for k in 0..16 {
        let o = (k >> 2) * 64 + (k & 3) * 4;
        let (mut x, mut y) = ([0u8; 16], [0u8; 16]);
        for r in 0..4 {
            x[r * 4..r * 4 + 4].copy_from_slice(&a[o + r * 16..o + r * 16 + 4]);
            y[r * 4..r * 4 + 4].copy_from_slice(&b[o + r * 16..o + r * 16 + 4]);
        }
        total += satd4(&x, &y);
    }
    total
}

/// Searches the macroblocks of one row.
pub(super) struct Worker<'a> {
    f: &'a FrameState<'a>,
    row: usize,
    /// Levels of the row so far, block by block.
    pub levels: Vec<i16>,
    /// Luma of the best 16x16 vector of the macroblock to the left, a start for the next.
    hint: Option<Mv>,
}

impl<'a> Worker<'a> {
    pub fn new(f: &'a FrameState<'a>, row: usize) -> Self {
        Self { f, row, levels: Vec::with_capacity(f.mbw * 64), hint: None }
    }

    fn ctx(&self, mx: usize) -> Ctx {
        let f = self.f;
        let my = self.row;
        let (r, c) = (my as isize, mx as isize);
        let [py, pu, pv] = &f.recon;
        let (x0, y0) = (mx as isize * 16, my as isize * 16);
        let mut above = [127u8; 20];
        let mut left = [129u8; 16];
        let mut corner = 127;
        if my > 0 {
            above[..16].copy_from_slice(py.row(x0, y0 - 1, 16));
            if mx + 1 < f.mbw {
                above[16..].copy_from_slice(py.row(x0 + 16, y0 - 1, 4));
            } else {
                let last = above[15];
                above[16..].fill(last);
            }
            corner = if mx == 0 { 129 } else { py.row(x0 - 1, y0 - 1, 1)[0] };
        }
        if mx > 0 {
            for (i, l) in left.iter_mut().enumerate() {
                *l = py.row(x0 - 1, y0 + i as isize, 1)[0];
            }
        }
        let mut above_uv = [[127u8; 8]; 2];
        let mut left_uv = [[129u8; 8]; 2];
        let mut corner_uv = [127u8; 2];
        for (k, p) in [pu, pv].into_iter().enumerate() {
            let (cx, cy) = (x0 / 2, y0 / 2);
            if my > 0 {
                above_uv[k].copy_from_slice(p.row(cx, cy - 1, 8));
                corner_uv[k] = if mx == 0 { 129 } else { p.row(cx - 1, cy - 1, 1)[0] };
            }
            if mx > 0 {
                for (i, l) in left_uv[k].iter_mut().enumerate() {
                    *l = p.row(cx - 1, cy + i as isize, 1)[0];
                }
            }
        }
        let mut src = [0u8; 256];
        let sp = &f.src.planes[0];
        for row in 0..16 {
            let at = sp.at(x0, y0 + row as isize);
            src[row * 16..row * 16 + 16].copy_from_slice(&sp.data[at..at + 16]);
        }
        let mut src_uv = [[0u8; 64]; 2];
        for (k, s) in src_uv.iter_mut().enumerate() {
            let sp = &f.src.planes[1 + k];
            for row in 0..8 {
                let at = sp.at(x0 / 2, y0 / 2 + row as isize);
                s[row * 8..row * 8 + 8].copy_from_slice(&sp.data[at..at + 8]);
            }
        }
        let above_mb = if my > 0 { f.mb(r - 1, c) } else { Mb::default() };
        let left_mb = if mx > 0 { f.mb(r, c - 1) } else { Mb::default() };
        let above_left = if my > 0 && mx > 0 { f.mb(r - 1, c - 1).info } else { MbInfo::default() };
        Ctx {
            mx,
            my,
            src,
            src_uv,
            above,
            left,
            corner,
            above_uv,
            left_uv,
            corner_uv,
            top_nz: above_mb.nz_bottom,
            left_nz: left_mb.nz_right,
            above_mb,
            left_mb,
            above_left,
        }
    }

    /// Searches, codes and reconstructs macroblock `mx` of the row.
    pub fn mb(&mut self, mx: usize) {
        let f = self.f;
        let x = self.ctx(mx);
        let (mut best, inter_sad) = if f.key { (None, u32::MAX) } else { self.inter(&x) };
        let inter_score = best.as_ref().map_or(u64::MAX, |b| b.score);
        if let Some(intra) = self.intra(&x, inter_score, inter_sad)
            && intra.score < inter_score
        {
            best = Some(intra);
        }
        let best = best.expect("some mode");
        if best.mb.info.ref_frame > 0 && best.mb.info.ymode != SPLITMV {
            self.hint = Some(best.mb.info.mv);
        }
        self.commit(&x, best);
    }

    // ---- Intra ----

    /// The best intra coding, unless it can't beat `limit`, the best inter
    /// coding's score, whose luma SAD was `inter_sad`.
    fn intra(&self, x: &Ctx, limit: u64, inter_sad: u32) -> Option<Choice> {
        let f = self.f;
        let fast = f.speed == Speed::Fast;
        let mode_cost = |m: u8| {
            if f.key { f.modes.kf_y[m as usize] } else { f.modes.y[m as usize] + f.modes.reference(None) }
        };
        let mut ranked = [(0u32, 0u8); 4];
        let mut pred = [0u8; 256];
        for (i, m) in [DC_PRED, V_PRED, H_PRED, TM_PRED].into_iter().enumerate() {
            predict_block(m, 16, &x.above, &x.left, x.corner, x.my > 0, x.mx > 0, &mut pred);
            ranked[i] = (satd16(&x.src, &pred).saturating_add(f.sad_cost(mode_cost(m)) * 2), m);
        }
        ranked.sort_unstable();
        // Far from the inter prediction: intra rarely wins then.
        if fast && ranked[0].0 / 2 > inter_sad.saturating_add(inter_sad / 4) {
            return None;
        }
        let tries = if fast { 1 } else { 2 };
        let mut best: Option<Luma> = None;
        let mut best_mode = DC_PRED;
        let mut best_score = u64::MAX;
        for &(_, m) in &ranked[..tries] {
            predict_block(m, 16, &x.above, &x.left, x.corner, x.my > 0, x.mx > 0, &mut pred);
            let l = self.luma16(x, &pred, f.trellis());
            let score = l.dist * D_SCALE + f.lam_y * (l.rate + mode_cost(m)) as u64;
            if score < best_score {
                (best, best_mode, best_score) = (Some(l), m, score);
            }
        }
        let mut luma = best.expect("a mode");
        let mut ymode = best_mode;
        let mut bmodes = [implied_bmode(ymode); 16];
        let try_b = !fast || f.key || best_score < limit;
        if try_b
            && let Some((l, b, score)) = self.bpred(x, best_score)
            && score < best_score
        {
            (luma, ymode, bmodes, best_score) = (l, B_PRED, b, score);
        }
        let chroma = self.intra_chroma(x);
        let uv_rate = if f.key { f.modes.kf_uv[chroma.1 as usize] } else { f.modes.uv[chroma.1 as usize] };
        let score = best_score + chroma.0.dist * D_SCALE + f.lam_uv * (chroma.0.rate + uv_rate) as u64;
        let mut mb = Mb { uv_mode: chroma.1, bmodes, ..Mb::default() };
        mb.info.ymode = ymode;
        let mut choice = Choice { score, mb, luma, chroma: chroma.0 };
        self.add_skip_cost(&mut choice);
        Some(choice)
    }

    /// Codes the luma with 4x4 subblock prediction; gives up at `limit`.
    fn bpred(&self, x: &Ctx, limit: u64) -> Option<(Luma, [u8; 16], u64)> {
        let f = self.f;
        let b = B_PRED as usize;
        let mode_cost = if f.key { f.modes.kf_y[b] } else { f.modes.y[b] + f.modes.reference(None) };
        let mut score = f.lam_y * mode_cost as u64;
        let mut out = Luma::new();
        let mut bmodes = [B_DC_PRED; 16];
        let mut tnz = [x.top_nz[0], x.top_nz[1], x.top_nz[2], x.top_nz[3]];
        let mut lnz = [x.left_nz[0], x.left_nz[1], x.left_nz[2], x.left_nz[3]];
        let mut tmode = x.above_mb.info.bottom_modes;
        let mut lmode = x.left_mb.info.right_modes;
        let rank_lambda = ((f.lam_y as f64 / D_SCALE as f64 * 256.0).sqrt() * 16.0) as u32;
        let tries = match (f.speed, f.key) {
            (Speed::Fast, _) => 3,
            (Speed::Good, _) => 5,
        };
        for b in 0..16 {
            let (bx, by) = (b & 3, b >> 2);
            let o = by * 64 + bx * 4;
            let mut a = [0u8; 8];
            let mut l = [0u8; 4];
            if by == 0 {
                a.copy_from_slice(&x.above[bx * 4..bx * 4 + 8]);
            } else {
                let r = o - 16;
                a[..4].copy_from_slice(&out.rec[r..r + 4]);
                if bx < 3 {
                    a[4..].copy_from_slice(&out.rec[r + 4..r + 8]);
                } else {
                    a[4..].copy_from_slice(&x.above[16..20]);
                }
            }
            if bx == 0 {
                l.copy_from_slice(&x.left[by * 4..by * 4 + 4]);
            } else {
                for (i, v) in l.iter_mut().enumerate() {
                    *v = out.rec[o + i * 16 - 1];
                }
            }
            let p = match (bx, by) {
                (0, 0) => x.corner,
                (_, 0) => x.above[bx * 4 - 1],
                (0, _) => x.left[by * 4 - 1],
                _ => out.rec[o - 17],
            };
            let mut s4 = [0u8; 16];
            for r in 0..4 {
                s4[r * 4..r * 4 + 4].copy_from_slice(&x.src[o + r * 16..o + r * 16 + 4]);
            }
            let ctx = (tnz[bx] + lnz[by]) as usize;
            let costs: &[u32; 10] = if f.key { &f.modes.kf_b[tmode[bx] as usize][lmode[by] as usize] } else { &f.modes.b };
            let mut pred = [0u8; 16];
            let mut order = [(0u32, 0u8); 10];
            for m in 0..10u8 {
                predict_sub(m, &a, &l, p, &mut pred);
                order[m as usize] = (satd4(&s4, &pred) * 16 + ((rank_lambda * costs[m as usize]) >> 8), m);
            }
            order.sort_unstable();
            let mut best = (u64::MAX, 0u8, [0i16; 16], 0usize, [0u8; 16]);
            for &(_, m) in &order[..tries] {
                predict_sub(m, &a, &l, p, &mut pred);
                let (s, lv, n, rec) = self.code_sub(&s4, &pred, ctx, costs[m as usize], f.trellis());
                if s < best.0 {
                    best = (s, m, lv, n, rec);
                }
            }
            let (s, m, lv, n, rec) = best;
            for r in 0..4 {
                out.rec[o + r * 16..o + r * 16 + 4].copy_from_slice(&rec[r * 4..r * 4 + 4]);
            }
            out.levels[b] = lv;
            out.counts[b] = n as u8;
            bmodes[b] = m;
            let nz = (n > 0) as u8;
            (tnz[bx], lnz[by]) = (nz, nz);
            (tmode[bx], lmode[by]) = (m, m);
            score += s;
            if score >= limit {
                return None;
            }
        }
        out.dist = sse(&x.src, &out.rec);
        Some((out, bmodes, score))
    }

    /// Codes one 4x4 luma subblock: score, levels, count and reconstruction.
    fn code_sub(
        &self,
        s4: &[u8; 16],
        pred: &[u8; 16],
        ctx: usize,
        mode_cost: u32,
        rdoq: bool,
    ) -> (u64, [i16; 16], usize, [u8; 16]) {
        let f = self.f;
        let mut res = [0i32; 16];
        for i in 0..16 {
            res[i] = s4[i] as i32 - pred[i] as i32;
        }
        let coef = fdct(&res);
        let mut levels = [0i16; 16];
        let mut deq = [0i32; 16];
        let n = if rdoq {
            trellis(f.tokens, true, &coef, &f.q.y, TYPE_Y_WITH_DC, ctx, 0, f.lam_y, &mut levels, &mut deq)
        } else {
            f.q.y.quantize(&coef, 0, &mut levels, &mut deq)
        };
        let mut rec = [0u8; 16];
        idct_add(&deq, pred, 4, &mut rec, 4);
        let rate = mode_cost + f.tokens.block(TYPE_Y_WITH_DC, ctx, &levels[..n], 0);
        (sse(s4, &rec) * D_SCALE + f.lam_y * rate as u64, levels, n, rec)
    }

    /// The chroma mode of an intra macroblock, by SATD, coded.
    fn intra_chroma(&self, x: &Ctx) -> (Chroma, u8) {
        let f = self.f;
        let modes = [DC_PRED, V_PRED, H_PRED, TM_PRED];
        let mut best = (u32::MAX, DC_PRED);
        let mut pred = [[0u8; 64]; 2];
        for m in modes {
            let mut total = f.sad_cost(if f.key { f.modes.kf_uv[m as usize] } else { f.modes.uv[m as usize] });
            for k in 0..2 {
                predict_block(m, 8, &x.above_uv[k], &x.left_uv[k], x.corner_uv[k], x.my > 0, x.mx > 0, &mut pred[k]);
                for q in 0..4 {
                    let o = (q >> 1) * 32 + (q & 1) * 4;
                    let (mut a, mut b) = ([0u8; 16], [0u8; 16]);
                    for r in 0..4 {
                        a[r * 4..r * 4 + 4].copy_from_slice(&x.src_uv[k][o + r * 8..o + r * 8 + 4]);
                        b[r * 4..r * 4 + 4].copy_from_slice(&pred[k][o + r * 8..o + r * 8 + 4]);
                    }
                    total = total.saturating_add(satd4(&a, &b));
                }
            }
            if total < best.0 {
                best = (total, m);
            }
        }
        for k in 0..2 {
            predict_block(best.1, 8, &x.above_uv[k], &x.left_uv[k], x.corner_uv[k], x.my > 0, x.mx > 0, &mut pred[k]);
        }
        (self.chroma(x, &pred), best.1)
    }

    // ---- Residual coding ----

    /// Codes 16x16 luma with the second order block, predicted by `pred`.
    fn luma16(&self, x: &Ctx, pred: &[u8; 256], rdoq: bool) -> Luma {
        let f = self.f;
        let mut out = Luma::new();
        let mut coefs = [[0i32; 16]; 16];
        let mut dcs = [0i32; 16];
        for b in 0..16 {
            let o = (b >> 2) * 64 + (b & 3) * 4;
            let mut res = [0i32; 16];
            for r in 0..4 {
                for c in 0..4 {
                    res[r * 4 + c] = x.src[o + r * 16 + c] as i32 - pred[o + r * 16 + c] as i32;
                }
            }
            coefs[b] = fdct(&res);
            dcs[b] = coefs[b][0];
        }
        let y2 = fwht(&dcs);
        let mut y2deq = [0i32; 16];
        let y2ctx = (x.top_nz[8] + x.left_nz[8]) as usize;
        let n2 = if rdoq {
            trellis(f.tokens, true, &y2, &f.q.y2, TYPE_Y2, y2ctx, 0, f.lam_y, &mut out.levels[16], &mut y2deq)
        } else {
            f.q.y2.quantize(&y2, 0, &mut out.levels[16], &mut y2deq)
        };
        out.counts[16] = n2 as u8;
        let dc = iwht(&y2deq);
        let mut rate = f.tokens.block(TYPE_Y2, y2ctx, &out.levels[16][..n2], 0);
        let mut tnz = [x.top_nz[0], x.top_nz[1], x.top_nz[2], x.top_nz[3]];
        let mut lnz = [x.left_nz[0], x.left_nz[1], x.left_nz[2], x.left_nz[3]];
        for b in 0..16 {
            let (bx, by) = (b & 3, b >> 2);
            let ctx = (tnz[bx] + lnz[by]) as usize;
            let mut deq = [0i32; 16];
            let n = if rdoq {
                trellis(f.tokens, true, &coefs[b], &f.q.y, TYPE_Y_AFTER_Y2, ctx, 1, f.lam_y, &mut out.levels[b], &mut deq)
            } else {
                f.q.y.quantize(&coefs[b], 1, &mut out.levels[b], &mut deq)
            };
            out.counts[b] = n as u8;
            deq[0] = dc[b];
            let o = by * 64 + bx * 4;
            idct_add(&deq, &pred[o..], 16, &mut out.rec[o..], 16);
            rate += f.tokens.block(TYPE_Y_AFTER_Y2, ctx, &out.levels[b][..n], 1);
            let nz = (n > 0) as u8;
            (tnz[bx], lnz[by]) = (nz, nz);
        }
        out.rate = rate;
        out.dist = sse(&x.src, &out.rec);
        out
    }

    /// Codes 16 luma blocks with their DC, predicted by `pred` (split vectors).
    fn luma4(&self, x: &Ctx, pred: &[u8; 256], rdoq: bool) -> Luma {
        let f = self.f;
        let mut out = Luma::new();
        let mut tnz = [x.top_nz[0], x.top_nz[1], x.top_nz[2], x.top_nz[3]];
        let mut lnz = [x.left_nz[0], x.left_nz[1], x.left_nz[2], x.left_nz[3]];
        for b in 0..16 {
            let (bx, by) = (b & 3, b >> 2);
            let o = by * 64 + bx * 4;
            let mut res = [0i32; 16];
            for r in 0..4 {
                for c in 0..4 {
                    res[r * 4 + c] = x.src[o + r * 16 + c] as i32 - pred[o + r * 16 + c] as i32;
                }
            }
            let coef = fdct(&res);
            let ctx = (tnz[bx] + lnz[by]) as usize;
            let mut deq = [0i32; 16];
            let n = if rdoq {
                trellis(f.tokens, true, &coef, &f.q.y, TYPE_Y_WITH_DC, ctx, 0, f.lam_y, &mut out.levels[b], &mut deq)
            } else {
                f.q.y.quantize(&coef, 0, &mut out.levels[b], &mut deq)
            };
            out.counts[b] = n as u8;
            idct_add(&deq, &pred[o..], 16, &mut out.rec[o..], 16);
            out.rate += f.tokens.block(TYPE_Y_WITH_DC, ctx, &out.levels[b][..n], 0);
            let nz = (n > 0) as u8;
            (tnz[bx], lnz[by]) = (nz, nz);
        }
        out.dist = sse(&x.src, &out.rec);
        out
    }

    /// Codes both chroma planes predicted by `pred`.
    fn chroma(&self, x: &Ctx, pred: &[[u8; 64]; 2]) -> Chroma {
        let f = self.f;
        let rdoq = f.trellis();
        let mut out = Chroma { rec: [[0; 64]; 2], levels: [[0; 16]; 8], counts: [0; 8], rate: 0, dist: 0 };
        for k in 0..2 {
            let mut tnz = [x.top_nz[4 + 2 * k], x.top_nz[5 + 2 * k]];
            let mut lnz = [x.left_nz[4 + 2 * k], x.left_nz[5 + 2 * k]];
            for b in 0..4 {
                let (bx, by) = (b & 1, b >> 1);
                let o = by * 32 + bx * 4;
                let mut res = [0i32; 16];
                for r in 0..4 {
                    for c in 0..4 {
                        res[r * 4 + c] = x.src_uv[k][o + r * 8 + c] as i32 - pred[k][o + r * 8 + c] as i32;
                    }
                }
                let coef = fdct(&res);
                let slot = 4 * k + b;
                let ctx = (tnz[bx] + lnz[by]) as usize;
                let mut deq = [0i32; 16];
                let n = if rdoq {
                    trellis(f.tokens, true, &coef, &f.q.uv, TYPE_UV, ctx, 0, f.lam_uv, &mut out.levels[slot], &mut deq)
                } else {
                    f.q.uv.quantize(&coef, 0, &mut out.levels[slot], &mut deq)
                };
                out.counts[slot] = n as u8;
                idct_add(&deq, &pred[k][o..], 8, &mut out.rec[k][o..], 8);
                out.rate += f.tokens.block(TYPE_UV, ctx, &out.levels[slot][..n], 0);
                let nz = (n > 0) as u8;
                (tnz[bx], lnz[by]) = (nz, nz);
            }
            out.dist += sse(&x.src_uv[k], &out.rec[k]);
        }
        out
    }

    /// Adds the skip flag's cost, and drops the residual when not coding it is cheaper.
    fn add_skip_cost(&self, ch: &mut Choice) {
        let f = self.f;
        let skip = ch.luma.counts.iter().all(|&c| c == 0) && ch.chroma.counts.iter().all(|&c| c == 0);
        ch.score += f.lam_y * f.modes.skip[skip as usize] as u64;
    }

    // ---- Inter ----

    /// The best inter coding, and the luma SAD of the best candidate.
    fn inter(&mut self, x: &Ctx) -> (Option<Choice>, u32) {
        let f = self.f;
        let bounds = Bounds::new(x.mx, x.my, f.mbw, f.mbh);
        let mut cands: Vec<Candidate> = Vec::with_capacity(12);
        let bias = [false; 4];
        for (r, reference) in f.refs.iter().enumerate() {
            let Some(reference) = reference else { continue };
            let (near, cnt) = inter::near_mvs(&x.above_mb.info, &x.left_mb.info, &x.above_left, r as u8 + 1, &bias);
            let probs: [u8; 4] = std::array::from_fn(|k| MODE_CONTEXTS[cnt[k]][k]);
            let mode_rates: [u32; 5] = std::array::from_fn(|i| {
                tree_cost(&f.modes.bits, &MV_REF_TREE, &probs, NEARESTMV + i as u8)
            });
            let near = [bounds.clamp(near[0]), bounds.clamp(near[1]), bounds.clamp(near[2])];
            let ref_rate = f.modes.reference(Some(r));
            let full = r == LAST || f.speed == Speed::Good;
            let new_mv = if full { Some(self.motion_search(x, reference, &bounds, near[0], near)) } else { None };
            let mut list: Vec<(u8, Mv)> = vec![(ZEROMV, Mv::ZERO), (NEARESTMV, near[1]), (NEARMV, near[2])];
            if let Some(mv) = new_mv {
                list.push((NEWMV, mv));
            }
            let mut seen: Vec<Mv> = Vec::with_capacity(4);
            for (mode, mv) in list {
                let mut rate = ref_rate + mode_rates[(mode - NEARESTMV) as usize];
                if mode == NEWMV {
                    rate += f.modes.mv(mv, near[0]);
                }
                if seen.contains(&mv) {
                    // The same vector a cheaper mode already gives.
                    continue;
                }
                seen.push(mv);
                let sad = self.sad_at(x, reference, mv);
                cands.push((sad.saturating_add(f.sad_cost(rate)), r, mode, mv, near, mode_rates));
            }
        }
        if cands.is_empty() {
            return (None, u32::MAX);
        }
        cands.sort_by_key(|c| c.0);
        let best_sad = cands[0].0;
        let tries = if f.speed == Speed::Fast { 2 } else { 3 };
        let mut best: Option<Choice> = None;
        for &(_, r, mode, mv, near, mode_rates) in cands.iter().take(tries) {
            let reference = f.refs[r].expect("searched");
            let rate = f.modes.reference(Some(r))
                + mode_rates[(mode - NEARESTMV) as usize]
                + if mode == NEWMV { f.modes.mv(mv, near[0]) } else { 0 };
            let ch = self.code_inter(x, reference, r, mode, mv, rate);
            if best.as_ref().is_none_or(|b| ch.score < b.score) {
                best = Some(ch);
            }
        }
        if f.speed == Speed::Good {
            let (_, r, _, mv, near, mode_rates) = cands[0];
            if let Some(split) = self.split(x, r, mv, near[0], &bounds, mode_rates[(SPLITMV - NEARESTMV) as usize])
                && best.as_ref().is_none_or(|b| split.score < b.score)
            {
                best = Some(split);
            }
        }
        (best, best_sad)
    }

    /// SAD of the luma predicted with `mv`, the quarter positions
    /// approximated from the half-sample planes.
    fn sad_at(&self, x: &Ctx, reference: &Reference, mv: Mv) -> u32 {
        self.sub_sad(x, reference, (mv.x / 2, mv.y / 2), 16, (0, 0))
    }

    /// SAD of the `n`x`n` luma block at `off` in the macroblock, displaced
    /// by `q` quarter samples (column, row).
    fn sub_sad(&self, x: &Ctx, reference: &Reference, q: (i32, i32), n: usize, off: (usize, usize)) -> u32 {
        let (x0, y0) = ((x.mx * 16 + off.0) as i32, (x.my * 16 + off.1) as i32);
        let (qx, qy) = (x0 * 4 + q.0, y0 * 4 + q.1);
        let half = |hx: i32, hy: i32| -> (&Plane, usize) {
            let plane = match (hx & 1, hy & 1) {
                (0, 0) => &reference.pic.planes[0],
                (1, 0) => &reference.half[0],
                (0, _) => &reference.half[1],
                _ => &reference.half[2],
            };
            (plane, plane.at((hx >> 1) as isize, (hy >> 1) as isize))
        };
        let src = &x.src[off.1 * 16 + off.0..];
        if qx & 1 == 0 && qy & 1 == 0 {
            let (p, at) = half(qx >> 1, qy >> 1);
            return sad16(src, 16, &p.data[at..], p.stride, n, n);
        }
        let (hx0, hx1) = (qx >> 1, (qx + 1) >> 1);
        let (hy0, hy1) = (qy >> 1, (qy + 1) >> 1);
        let (a, a_at) = half(hx0, hy0);
        let (d, d_at) = half(hx1, hy1);
        let mut tmp = [0u8; 256];
        if hx0 != hx1 && hy0 != hy1 {
            let (bp, b_at) = half(hx1, hy0);
            let (cp, c_at) = half(hx0, hy1);
            for y in 0..n {
                let (ra, rb) = (&a.data[a_at + y * a.stride..], &bp.data[b_at + y * bp.stride..]);
                let (rc, rd) = (&cp.data[c_at + y * cp.stride..], &d.data[d_at + y * d.stride..]);
                for c in 0..n {
                    tmp[y * 16 + c] = ((ra[c] as u16 + rb[c] as u16 + rc[c] as u16 + rd[c] as u16 + 2) >> 2) as u8;
                }
            }
        } else {
            for y in 0..n {
                let (ra, rd) = (&a.data[a_at + y * a.stride..], &d.data[d_at + y * d.stride..]);
                for c in 0..n {
                    tmp[y * 16 + c] = ((ra[c] as u16 + rd[c] as u16 + 1) >> 1) as u8;
                }
            }
        }
        sad16(src, 16, &tmp, 16, n, n)
    }

    /// Diamond search in whole samples, then half and quarter refinement,
    /// of the `n`x`n` block at `off`. Returns the vector in eighths.
    #[allow(clippy::too_many_arguments)]
    fn search_block(
        &self,
        x: &Ctx,
        reference: &Reference,
        bounds: &Bounds,
        best_mv: Mv,
        starts: &[Mv],
        n: usize,
        off: (usize, usize),
        mode_rate: u32,
    ) -> (Mv, u32) {
        let f = self.f;
        // Whole-sample limits where the decoder never clamps, within reach of the coded range.
        let reach = MV_MAX / 4 - 1;
        let lo_c = (bounds.left / 8).max(best_mv.x / 8 - reach);
        let hi_c = (bounds.right / 8).min(best_mv.x / 8 + reach);
        let lo_r = (bounds.top / 8).max(best_mv.y / 8 - reach);
        let hi_r = (bounds.bottom / 8).min(best_mv.y / 8 + reach);
        let refp = &reference.pic.planes[0];
        let (x0, y0) = ((x.mx * 16 + off.0) as isize, (x.my * 16 + off.1) as isize);
        let src = &x.src[off.1 * 16 + off.0..];
        let cost_of = |mv: Mv| f.sad_cost(f.modes.mv(mv, best_mv) + mode_rate);
        let int_cost = |mx: i32, my: i32| -> u32 {
            let at = refp.at(x0 + mx as isize, y0 + my as isize);
            sad16(src, 16, &refp.data[at..], refp.stride, n, n) + cost_of(Mv { x: mx * 8, y: my * 8 })
        };
        let (mut bx, mut by, mut best) = (0, 0, u32::MAX);
        for mv in starts {
            let mx = ((mv.x + 4) >> 3).clamp(lo_c, hi_c);
            let my = ((mv.y + 4) >> 3).clamp(lo_r, hi_r);
            let c = int_cost(mx, my);
            if c < best {
                (bx, by, best) = (mx, my, c);
            }
        }
        let steps: &[i32] = if f.speed == Speed::Fast { &[4, 2, 1] } else { &[16, 8, 4, 2, 1] };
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
        let (mut qx, mut qy) = (bx * 4, by * 4);
        for step in [2, 1] {
            let (cx, cy) = (qx, qy);
            for (dx, dy) in [(0, -1), (-1, 0), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                let (mx, my) = (cx + dx * step, cy + dy * step);
                if mx < lo_c * 4 || mx > hi_c * 4 || my < lo_r * 4 || my > hi_r * 4 {
                    continue;
                }
                let mv = Mv { x: mx * 2, y: my * 2 };
                let c = self.sub_sad(x, reference, (mx, my), n, off).saturating_add(cost_of(mv));
                if c < best {
                    (qx, qy, best) = (mx, my, c);
                }
            }
        }
        (Mv { x: qx * 2, y: qy * 2 }, best)
    }

    fn motion_search(&self, x: &Ctx, reference: &Reference, bounds: &Bounds, best: Mv, near: [Mv; 3]) -> Mv {
        let mut starts = vec![Mv::ZERO, near[1], near[2]];
        starts.extend(self.hint);
        self.search_block(x, reference, bounds, best, &starts, 16, (0, 0), 0).0
    }

    /// The chroma vector of a whole macroblock's vector, as the decoder derives it.
    fn chroma_mv(mv: Mv) -> Mv {
        let half = |v: i32| (v + 1 + (v >> 31) * 2) / 2;
        Mv { x: half(mv.x), y: half(mv.y) }
    }

    /// Codes the macroblock predicted from `r` with one vector.
    fn code_inter(&self, x: &Ctx, reference: &Reference, r: usize, mode: u8, mv: Mv, mode_rate: u32) -> Choice {
        let f = self.f;
        let [ry, ru, rv] = reference.planes();
        let mut pred = [0u8; 256];
        inter::predict::<16, 16>(&ry, x.mx * 16, x.my * 16, mv, false, &mut pred, 0, 16);
        let mut pred_uv = [[0u8; 64]; 2];
        let cmv = Self::chroma_mv(mv);
        inter::predict::<8, 8>(&ru, x.mx * 8, x.my * 8, cmv, false, &mut pred_uv[0], 0, 8);
        inter::predict::<8, 8>(&rv, x.mx * 8, x.my * 8, cmv, false, &mut pred_uv[1], 0, 8);
        let luma = self.luma16(x, &pred, f.trellis());
        let chroma = self.chroma(x, &pred_uv);
        let mut mb = Mb { mvs: [mv; 16], ..Mb::default() };
        mb.info.ymode = mode;
        mb.info.ref_frame = r as u8 + 1;
        mb.info.mv = mv;
        self.finish_inter(x, mb, luma, chroma, &pred, &pred_uv, mode_rate)
    }

    /// Scores an inter coding, and the same prediction with no residual.
    #[allow(clippy::too_many_arguments)]
    fn finish_inter(
        &self,
        x: &Ctx,
        mb: Mb,
        luma: Luma,
        chroma: Chroma,
        pred: &[u8; 256],
        pred_uv: &[[u8; 64]; 2],
        mode_rate: u32,
    ) -> Choice {
        let f = self.f;
        let coded = luma.dist * D_SCALE
            + f.lam_y * (luma.rate + mode_rate) as u64
            + chroma.dist * D_SCALE
            + f.lam_uv * chroma.rate as u64;
        let mut ch = Choice { score: coded, mb, luma, chroma };
        self.add_skip_cost(&mut ch);
        let dist = sse(&x.src, pred) + sse(&x.src_uv[0], &pred_uv[0]) + sse(&x.src_uv[1], &pred_uv[1]);
        let skipped = dist * D_SCALE + f.lam_y * (mode_rate + f.modes.skip[1]) as u64;
        if skipped < ch.score {
            ch.score = skipped;
            ch.luma.rec = *pred;
            ch.luma.counts = [0; 17];
            ch.luma.dist = sse(&x.src, pred);
            ch.chroma.rec = *pred_uv;
            ch.chroma.counts = [0; 8];
        }
        ch
    }

    /// Four 8x8 vectors, each searched on its own.
    fn split(&self, x: &Ctx, r: usize, start: Mv, best_mv: Mv, bounds: &Bounds, split_mode_rate: u32) -> Option<Choice> {
        let f = self.f;
        let reference = f.refs[r]?;
        let mut mvs = [Mv::ZERO; 16];
        let mut rate = f.modes.reference(Some(r)) + split_mode_rate + f.modes.split[2];
        for q in 0..4 {
            let off = ((q & 1) * 8, (q >> 1) * 8);
            let (mv, _) = self.search_block(x, reference, bounds, best_mv, &[start, best_mv, Mv::ZERO], 8, off, 0);
            let k = (q >> 1) * 8 + (q & 1) * 2;
            for b in [k, k + 1, k + 4, k + 5] {
                mvs[b] = mv;
            }
        }
        // All four the same: the whole macroblock does it cheaper.
        if mvs.iter().all(|&m| m == mvs[0]) {
            return None;
        }
        for k in [0usize, 2, 8, 10] {
            let l = if k & 3 == 0 { x.left_mb.info.right[k >> 2] } else { mvs[k - 1] };
            let a = if k < 4 { x.above_mb.info.bottom[k] } else { mvs[k - 4] };
            let ctx = sub_mv_ctx(l, a);
            let mv = mvs[k];
            let sub = if mv == l {
                SUB_LEFT
            } else if mv == a {
                SUB_ABOVE
            } else if mv == Mv::ZERO {
                SUB_ZERO
            } else {
                SUB_NEW
            };
            rate += f.modes.sub_mv[ctx][sub as usize];
            if sub == SUB_NEW {
                rate += f.modes.mv(mv, best_mv);
            }
        }
        let [ry, ru, rv] = reference.planes();
        let mut pred = [0u8; 256];
        for (q, b) in [0, 2, 8, 10].into_iter().enumerate() {
            let (px, py) = (8 * (q & 1), 8 * (q >> 1));
            inter::predict::<8, 8>(&ry, x.mx * 16 + px, x.my * 16 + py, mvs[b], false, &mut pred, py * 16 + px, 16);
        }
        let mut pred_uv = [[0u8; 64]; 2];
        for (q, b) in [0, 2, 8, 10].into_iter().enumerate() {
            let sum = mvs[b] + mvs[b + 1] + mvs[b + 4] + mvs[b + 5];
            let avg = |v: i32| (if v < 0 { v - 4 } else { v + 4 }) / 8;
            let c = Mv { x: avg(sum.x), y: avg(sum.y) };
            let (px, py) = (4 * (q & 1), 4 * (q >> 1));
            inter::predict::<4, 4>(&ru, x.mx * 8 + px, x.my * 8 + py, c, false, &mut pred_uv[0], py * 8 + px, 8);
            inter::predict::<4, 4>(&rv, x.mx * 8 + px, x.my * 8 + py, c, false, &mut pred_uv[1], py * 8 + px, 8);
        }
        let luma = self.luma4(x, &pred, f.trellis());
        let chroma = self.chroma(x, &pred_uv);
        let mut mb = Mb { mvs, split: 2, ..Mb::default() };
        mb.info.ymode = SPLITMV;
        mb.info.ref_frame = r as u8 + 1;
        mb.info.mv = mvs[15];
        Some(self.finish_inter(x, mb, luma, chroma, &pred, &pred_uv, rate))
    }

    /// Writes the chosen coding into the frame.
    fn commit(&mut self, x: &Ctx, ch: Choice) {
        let f = self.f;
        let (mx, my) = (x.mx, x.my);
        let [py, pu, pv] = &f.recon;
        for r in 0..16 {
            py.row_mut(mx as isize * 16, (my * 16 + r) as isize, 16).copy_from_slice(&ch.luma.rec[r * 16..r * 16 + 16]);
        }
        for (k, p) in [pu, pv].into_iter().enumerate() {
            for r in 0..8 {
                p.row_mut(mx as isize * 8, (my * 8 + r) as isize, 8).copy_from_slice(&ch.chroma.rec[k][r * 8..r * 8 + 8]);
            }
        }
        let mut mb = ch.mb;
        let has_y2 = mb.has_y2();
        mb.counts[..16].copy_from_slice(&ch.luma.counts[..16]);
        mb.counts[16..24].copy_from_slice(&ch.chroma.counts);
        mb.counts[24] = if has_y2 { ch.luma.counts[16] } else { 0 };
        mb.start = self.levels.len() as u32;
        if !mb.skip() {
            for b in 0..16 {
                self.levels.extend_from_slice(&ch.luma.levels[b][..mb.counts[b] as usize]);
            }
            for b in 0..8 {
                self.levels.extend_from_slice(&ch.chroma.levels[b][..mb.counts[16 + b] as usize]);
            }
            if has_y2 {
                self.levels.extend_from_slice(&ch.luma.levels[16][..mb.counts[24] as usize]);
            }
        }
        let nz = |n: u8| (n > 0) as u8;
        for i in 0..4 {
            mb.nz_bottom[i] = nz(mb.counts[12 + i]);
            mb.nz_right[i] = nz(mb.counts[4 * i + 3]);
        }
        for k in 0..2 {
            for i in 0..2 {
                mb.nz_bottom[4 + 2 * k + i] = nz(mb.counts[16 + 4 * k + 2 + i]);
                mb.nz_right[4 + 2 * k + i] = nz(mb.counts[16 + 4 * k + 2 * i + 1]);
            }
        }
        if has_y2 {
            mb.nz_bottom[8] = nz(mb.counts[24]);
            mb.nz_right[8] = mb.nz_bottom[8];
        } else {
            mb.nz_bottom[8] = x.top_nz[8];
            mb.nz_right[8] = x.left_nz[8];
        }
        if mb.info.ref_frame == 0 {
            if mb.info.ymode != B_PRED {
                mb.bmodes = [implied_bmode(mb.info.ymode); 16];
            }
            mb.mvs = [Mv::ZERO; 16];
            mb.info.mv = Mv::ZERO;
        }
        for k in 0..4 {
            mb.info.bottom[k] = mb.mvs[12 + k];
            mb.info.right[k] = mb.mvs[4 * k + 3];
            mb.info.bottom_modes[k] = mb.bmodes[12 + k];
            mb.info.right_modes[k] = mb.bmodes[4 * k + 3];
        }
        f.mbs.set(my * f.mbw + mx, mb);
    }
}

/// Context of a subblock vector from the left and above ones.
pub(super) fn sub_mv_ctx(l: Mv, a: Mv) -> usize {
    match (l == a, l.is_zero(), a.is_zero()) {
        (true, true, _) => 4,
        (true, false, _) => 3,
        (false, _, true) => 2,
        (false, true, false) => 1,
        _ => 0,
    }
}
