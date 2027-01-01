//! Key frame encoder: mode decision, quantization, reconstruction and bitstream writing.

use crate::webp::vp8::EncodeError;
use crate::webp::vp8::bool_coder::BoolEncoder;
use crate::webp::vp8::filter::loop_filter;
use crate::webp::vp8::predict::*;
use crate::webp::vp8::tables::{AC_Q, DC_Q, DEFAULT_COEFF_PROBS, KF_BMODE_PROBS, ZIGZAG};
use crate::webp::vp8::tokens::*;
use crate::webp::vp8::transform::*;
use crate::webp::vp8::trees::*;
use crate::webp::vp8::yuv::Planes;

/// Encoder knobs that are not part of the bitstream.
#[derive(Clone, Copy, Debug)]
pub struct Tuning {
    /// Lagrange multipliers per squared AC step, for luma and chroma decisions.
    pub lambda_y: f64,
    pub lambda_uv: f64,
    /// Rounding offsets, in 1/256 of the step, for DC and AC levels.
    pub round_dc: u32,
    pub round_ac: u32,
    /// Whether 4x4 subblock prediction is tried.
    pub bpred: bool,
    /// Rate estimates come from the token statistics of a first pass.
    pub two_pass: bool,
    /// Levels of the chosen modes are picked by rate and distortion, not by rounding alone.
    pub rdoq: bool,
    pub rdoq_uv: bool,
    /// DC levels keep plain rounding under `rdoq`.
    pub rdoq_keep_dc: bool,
    /// Subblock modes fully tried, after ranking all ten by a cheap estimate (10 tries all).
    pub sub_modes: usize,
    /// Only DC prediction and no skip flags: the smallest mode partition there is.
    pub dc_only: bool,
    /// Largest first partition, in bytes; the frame header has 19 bits for it.
    pub first_partition_limit: usize,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            lambda_y: 0.025,
            lambda_uv: 0.015,
            round_dc: 128,
            round_ac: 96,
            bpred: true,
            two_pass: true,
            rdoq: true,
            rdoq_uv: true,
            rdoq_keep_dc: true,
            sub_modes: 5,
            dc_only: false,
            first_partition_limit: (1 << 19) - 1,
        }
    }
}

/// Quality and quantizer index pairs, measured so that a quality gives about the PSNR other
/// common encoders give at the same setting. Quality 1 takes the coarsest quantizer.
const QUALITY_POINTS: [(u8, u8); 16] = [
    (1, 127),
    (5, 88),
    (10, 81),
    (15, 75),
    (20, 66),
    (30, 59),
    (40, 51),
    (50, 44),
    (60, 39),
    (70, 33),
    (75, 30),
    (80, 23),
    (85, 16),
    (90, 11),
    (95, 6),
    (100, 0),
];

/// Quantizer index for a quality from 1 to 100.
pub fn quality_to_qi(quality: u8) -> usize {
    let q = quality.clamp(1, 100) as i32;
    for pair in QUALITY_POINTS.windows(2) {
        let (q0, i0) = (pair[0].0 as i32, pair[0].1 as i32);
        let (q1, i1) = (pair[1].0 as i32, pair[1].1 as i32);
        if q <= q1 {
            return (i0 + ((i1 - i0) * (q - q0) * 2 - (q1 - q0)) / ((q1 - q0) * 2)).clamp(0, 127) as usize;
        }
    }
    0
}

/// The result of encoding: the VP8 frame and the picture a decoder will show.
pub struct Encoded {
    pub frame: Vec<u8>,
    #[allow(dead_code)]
    pub recon: Planes,
    #[allow(dead_code)]
    pub filter_level: u8,
}

/// Encodes padded planes as one key frame of `width` x `height`.
pub fn encode(src: &Planes, width: usize, height: usize, qi: usize, tuning: Tuning) -> Result<Encoded, EncodeError> {
    let mut t = tuning;
    loop {
        // The modes of every macroblock share the first partition, whose size is capped.
        // Huge pictures fall back to cheaper mode choices until they fit.
        match encode_once(src, width, height, qi, t) {
            Err(EncodeError::TooLarge) if t.bpred => t.bpred = false,
            Err(EncodeError::TooLarge) if !t.dc_only => t.dc_only = true,
            r => return r,
        }
    }
}

fn encode_once(src: &Planes, width: usize, height: usize, qi: usize, tuning: Tuning) -> Result<Encoded, EncodeError> {
    // A first pass only gathers token statistics, so it skips the costlier refinements.
    let first = if tuning.two_pass { Tuning { rdoq: false, ..tuning } } else { tuning };
    let mut enc = Encoder::new(src, qi, first, &DEFAULT_COEFF_PROBS);
    enc.run();
    if tuning.two_pass {
        let mut counter = TokenCounter::new();
        enc.emit_tokens(&mut counter, !tuning.dc_only);
        let (probs, _) = choose_probs(&counter, &enc.bit_costs);
        enc = Encoder::new(src, qi, tuning, &probs);
        enc.run();
    }
    let inner: Vec<bool> = enc.mbs.iter().map(|m| m.ymode == B_PRED || m.counts.iter().any(|&c| c > 0)).collect();
    let level = choose_filter_level(src, &enc.rec, &inner, width, height);
    let frame = enc.write_frame(width, height, qi, level, &tuning)?;
    let mut recon = enc.rec;
    loop_filter(&mut recon, level, 0, &inner);
    Ok(Encoded { frame, recon, filter_level: level })
}

/// Quantizer for one kind of block; index 0 is DC, 1 is AC.
#[derive(Clone, Copy)]
pub(crate) struct Quant {
    pub q: [u32; 2],
    recip: [u64; 2],
    bias: [u32; 2],
}

impl Quant {
    fn new(dc: u32, ac: u32, t: &Tuning) -> Self {
        Self::with_rounding(dc, ac, t.round_dc, t.round_ac)
    }

    /// Rounding offsets in 1/256 of the step.
    pub(crate) fn with_rounding(dc: u32, ac: u32, round_dc: u32, round_ac: u32) -> Self {
        let recip = |q: u32| (1u64 << 24).div_ceil(q as u64);
        Self { q: [dc, ac], recip: [recip(dc), recip(ac)], bias: [(dc * round_dc) >> 8, (ac * round_ac) >> 8] }
    }

    /// Quantizes raster coefficients from scan position `first`. Writes levels in scan order
    /// and the dequantized raster block, and returns one past the last nonzero position.
    #[inline]
    pub(crate) fn quantize(&self, coef: &[i32; 16], first: usize, levels: &mut [i16; 16], deq: &mut [i32; 16]) -> usize {
        let mut count = 0;
        for i in first..16 {
            let pos = ZIGZAG[i];
            let k = (i > 0) as usize;
            let c = coef[pos];
            let mag = (((c.unsigned_abs() + self.bias[k]) as u64 * self.recip[k]) >> 24) as u32;
            if mag == 0 {
                levels[i] = 0;
                deq[pos] = 0;
                continue;
            }
            let mag = mag.min(MAX_LEVEL) as i32;
            let l = if c < 0 { -mag } else { mag };
            levels[i] = l as i16;
            deq[pos] = l * self.q[k] as i32;
            count = i + 1;
        }
        count
    }
}

fn tree_cost(costs: &[u16; 257], tree: &[i8], probs: &[u8], leaf: u8) -> u32 {
    let (path, n) = tree_path(tree, leaf);
    path[..n].iter().map(|&(i, bit)| cost(costs, probs[i], bit)).sum()
}

fn put_tree(enc: &mut BoolEncoder, tree: &[i8], probs: &[u8], leaf: u8) {
    let (path, n) = tree_path(tree, leaf);
    for &(i, bit) in &path[..n] {
        enc.put(bit, probs[i]);
    }
}

struct ModeCosts {
    y: [u32; 5],
    uv: [u32; 4],
    /// By above mode, left mode, mode.
    b: Box<[[[u32; 10]; 10]; 10]>,
}

impl ModeCosts {
    fn new(costs: &[u16; 257]) -> Self {
        let mut y = [0; 5];
        for (m, c) in y.iter_mut().enumerate() {
            *c = tree_cost(costs, &KF_YMODE_TREE, &KF_YMODE_PROBS, m as u8);
        }
        let mut uv = [0; 4];
        for (m, c) in uv.iter_mut().enumerate() {
            *c = tree_cost(costs, &UV_MODE_TREE, &KF_UV_MODE_PROBS, m as u8);
        }
        let mut b = Box::new([[[0; 10]; 10]; 10]);
        for (row, probs) in b.iter_mut().zip(&KF_BMODE_PROBS) {
            for (cell, probs) in row.iter_mut().zip(probs) {
                for (m, c) in cell.iter_mut().enumerate() {
                    *c = tree_cost(costs, &BMODE_TREE, probs, m as u8);
                }
            }
        }
        Self { y, uv, b }
    }
}

/// Block slots within a macroblock: 0..16 luma, 16..20 U, 20..24 V, 24 the second-order block.
const Y2_SLOT: usize = 24;

struct MbInfo {
    ymode: u8,
    uvmode: u8,
    bmodes: [u8; 16],
    /// One past the last nonzero scan position of each block.
    counts: [u8; 25],
    /// Where this macroblock's levels start in `Encoder::levels`, stored block by block.
    start: usize,
}

impl MbInfo {
    fn is_empty(&self) -> bool {
        self.counts.iter().all(|&c| c == 0)
    }

    /// Start of each block's levels.
    fn offsets(&self) -> [usize; 25] {
        let mut o = [0; 25];
        let mut at = self.start;
        for (slot, off) in o.iter_mut().enumerate() {
            *off = at;
            at += self.counts[slot] as usize;
        }
        o
    }
}

#[derive(Clone)]
struct LumaChoice {
    score: u64,
    mode: u8,
    bmodes: [u8; 16],
    rec: [u8; 256],
    /// 16 luma blocks, then the second-order block.
    levels: [[i16; 16]; 17],
    counts: [u8; 17],
}

#[derive(Clone)]
struct ChromaChoice {
    score: u64,
    mode: u8,
    rec: [[u8; 64]; 2],
    levels: [[i16; 16]; 8],
    counts: [u8; 8],
}

/// Source luma of one macroblock and the reconstructed pixels around it.
struct LumaCtx {
    mx: usize,
    my: usize,
    src: [u8; 256],
    /// 16 above and 4 above-right.
    above: [u8; 20],
    left: [u8; 16],
    tl: u8,
}

/// The same for both chroma planes.
struct ChromaCtx {
    mx: usize,
    my: usize,
    src: [[u8; 64]; 2],
    above: [[u8; 8]; 2],
    left: [[u8; 8]; 2],
    tl: [u8; 2],
}

/// Score, levels, scan count and reconstruction of a coded subblock.
type SubResult = (u64, [i16; 16], usize, [u8; 16]);

/// Score scale: distortion is multiplied by this so that lambda can be fractional.
pub(crate) const D_SCALE: u64 = 4096;

struct Encoder<'a> {
    src: &'a Planes,
    rec: Planes,
    yq: Quant,
    y2q: Quant,
    uvq: Quant,
    bit_costs: [u16; 257],
    tc: TokenCosts,
    mc: ModeCosts,
    /// Lambda in units of `D_SCALE / 256` per 1/256 bit.
    lam_y: u64,
    lam_uv: u64,
    bpred: bool,
    rdoq: bool,
    rdoq_uv: bool,
    keep_dc: bool,
    sub_modes: usize,
    dc_only: bool,
    /// Weight of mode bits against the transformed residual when ranking subblock modes.
    rank_lambda: u32,
    top_nz: Vec<[u8; 9]>,
    left_nz: [u8; 9],
    top_b: Vec<[u8; 4]>,
    left_b: [u8; 4],
    mbs: Vec<MbInfo>,
    levels: Vec<i16>,
}

/// Sum of absolute Hadamard-transformed differences of two 4x4 blocks.
pub(crate) fn satd4(a: &[u8; 16], b: &[u8; 16]) -> u32 {
    let mut d = [0i32; 16];
    for i in 0..16 {
        d[i] = a[i] as i32 - b[i] as i32;
    }
    for r in 0..4 {
        let (x0, x1, x2, x3) = (d[4 * r], d[4 * r + 1], d[4 * r + 2], d[4 * r + 3]);
        let (s0, s1, d0, d1) = (x0 + x1, x2 + x3, x0 - x1, x2 - x3);
        d[4 * r] = s0 + s1;
        d[4 * r + 1] = s0 - s1;
        d[4 * r + 2] = d0 + d1;
        d[4 * r + 3] = d0 - d1;
    }
    let mut sum = 0;
    for c in 0..4 {
        let (x0, x1, x2, x3) = (d[c], d[4 + c], d[8 + c], d[12 + c]);
        let (s0, s1, d0, d1) = (x0 + x1, x2 + x3, x0 - x1, x2 - x3);
        sum += (s0 + s1).abs() + (s0 - s1).abs() + (d0 + d1).abs() + (d0 - d1).abs();
    }
    sum as u32
}

fn sse(a: &[u8], b: &[u8]) -> u64 {
    a.iter().zip(b).map(|(&x, &y)| (x as i32 - y as i32).pow(2) as u64).sum()
}

impl<'a> Encoder<'a> {
    fn new(src: &'a Planes, qi: usize, t: Tuning, probs: &CoeffProbs) -> Self {
        let qi = qi.min(127);
        let dc = DC_Q[qi] as u32;
        let ac = AC_Q[qi] as u32;
        let yq = Quant::new(dc, ac, &t);
        let y2q = Quant::new(dc * 2, (ac * 155 / 100).max(8), &t);
        let uvq = Quant::new(dc.min(132), ac, &t);
        let bit_costs = bit_costs();
        let tc = TokenCosts::new(probs, &bit_costs);
        let mc = ModeCosts::new(&bit_costs);
        let lam = |k: f64| ((k * (ac * ac) as f64 * D_SCALE as f64 / 256.0).round() as u64).max(1);
        let n = src.mbw * src.mbh;
        Self {
            src,
            rec: Planes::new(src.mbw, src.mbh),
            yq,
            y2q,
            uvq,
            bit_costs,
            tc,
            mc,
            lam_y: lam(t.lambda_y),
            lam_uv: lam(t.lambda_uv),
            bpred: t.bpred && !t.dc_only,
            rdoq: t.rdoq,
            rdoq_uv: t.rdoq_uv,
            keep_dc: t.rdoq_keep_dc,
            sub_modes: t.sub_modes.clamp(1, 10),
            dc_only: t.dc_only,
            rank_lambda: ((t.lambda_y.sqrt() * ac as f64 * 16.0).round() as u32).max(1),
            top_nz: vec![[0; 9]; src.mbw],
            left_nz: [0; 9],
            top_b: vec![[B_DC_PRED; 4]; src.mbw],
            left_b: [B_DC_PRED; 4],
            mbs: Vec::with_capacity(n),
            levels: Vec::with_capacity(n * 64),
        }
    }

    /// Whole-block modes to try.
    fn modes(&self) -> &'static [u8] {
        if self.dc_only { &[DC_PRED] } else { &[DC_PRED, V_PRED, H_PRED, TM_PRED] }
    }

    fn run(&mut self) {
        for my in 0..self.src.mbh {
            self.left_nz = [0; 9];
            self.left_b = [B_DC_PRED; 4];
            for mx in 0..self.src.mbw {
                self.encode_mb(mx, my);
            }
        }
    }

    /// Source luma of a macroblock and the reconstruction around it.
    fn luma_ctx(&self, mx: usize, my: usize) -> LumaCtx {
        let s = self.rec.y_stride();
        let (x0, y0) = (mx * 16, my * 16);
        let mut above = [127u8; 20];
        let mut left = [129u8; 16];
        if my > 0 {
            let row = &self.rec.y[(y0 - 1) * s..y0 * s];
            above[..16].copy_from_slice(&row[x0..x0 + 16]);
            if mx + 1 < self.rec.mbw {
                above[16..].copy_from_slice(&row[x0 + 16..x0 + 20]);
            } else {
                above[16..].fill(row[x0 + 15]);
            }
        }
        if mx > 0 {
            for (i, l) in left.iter_mut().enumerate() {
                *l = self.rec.y[(y0 + i) * s + x0 - 1];
            }
        }
        let tl = if my == 0 {
            127
        } else if mx == 0 {
            129
        } else {
            self.rec.y[(y0 - 1) * s + x0 - 1]
        };
        let mut src = [0u8; 256];
        for r in 0..16 {
            let o = (y0 + r) * s + x0;
            src[r * 16..r * 16 + 16].copy_from_slice(&self.src.y[o..o + 16]);
        }
        LumaCtx { mx, my, src, above, left, tl }
    }

    fn encode_mb(&mut self, mx: usize, my: usize) {
        let ctx = self.luma_ctx(mx, my);
        let mut luma = self.eval_i16(&ctx);
        if self.bpred
            && let Some(b) = self.eval_bpred(&ctx, luma.score)
        {
            luma = b;
        }
        let chroma = self.eval_uv(mx, my);
        self.commit(mx, my, &luma, &chroma);
    }

    /// Codes the luma with one whole-block mode.
    fn try_i16(&self, x: &LumaCtx, mode: u8, rdoq: bool) -> LumaChoice {
        let (mx, src) = (x.mx, &x.src);
        let mut out = LumaChoice {
            score: 0,
            mode,
            bmodes: [B_DC_PRED; 16],
            rec: [0; 256],
            levels: [[0; 16]; 17],
            counts: [0; 17],
        };
        let mut pred = [0u8; 256];
        predict_block(mode, 16, &x.above, &x.left, x.tl, x.my > 0, mx > 0, &mut pred);
        let mut coefs = [[0i32; 16]; 16];
        let mut dcs = [0i32; 16];
        for b in 0..16 {
            let o = (b >> 2) * 64 + (b & 3) * 4;
            let mut res = [0i32; 16];
            for r in 0..4 {
                for c in 0..4 {
                    res[r * 4 + c] = src[o + r * 16 + c] as i32 - pred[o + r * 16 + c] as i32;
                }
            }
            coefs[b] = fdct(&res);
            dcs[b] = coefs[b][0];
        }
        let y2 = fwht(&dcs);
        let mut y2deq = [0i32; 16];
        out.counts[16] = self.y2q.quantize(&y2, 0, &mut out.levels[16], &mut y2deq) as u8;
        let dc = iwht(&y2deq);
        let mut rate = self.mc.y[mode as usize];
        let y2ctx = (self.top_nz[mx][8] + self.left_nz[8]) as usize;
        rate += self.tc.block(TYPE_Y2, y2ctx, &out.levels[16][..out.counts[16] as usize], 0);
        let mut tnz = [self.top_nz[mx][0], self.top_nz[mx][1], self.top_nz[mx][2], self.top_nz[mx][3]];
        let mut lnz = [self.left_nz[0], self.left_nz[1], self.left_nz[2], self.left_nz[3]];
        for b in 0..16 {
            let (bx, by) = (b & 3, b >> 2);
            let ctx = (tnz[bx] + lnz[by]) as usize;
            let mut deq = [0i32; 16];
            let n = if rdoq {
                self.trellis(&coefs[b], &self.yq, TYPE_Y_AFTER_Y2, ctx, 1, self.lam_y, &mut out.levels[b], &mut deq)
            } else {
                self.yq.quantize(&coefs[b], 1, &mut out.levels[b], &mut deq)
            };
            out.counts[b] = n as u8;
            deq[0] = dc[b];
            let o = by * 64 + bx * 4;
            idct_add(&deq, &pred[o..], 16, &mut out.rec[o..], 16);
            rate += self.tc.block(TYPE_Y_AFTER_Y2, ctx, &out.levels[b][..n], 1);
            let nz = (n > 0) as u8;
            tnz[bx] = nz;
            lnz[by] = nz;
        }
        out.score = sse(src, &out.rec) * D_SCALE + self.lam_y * rate as u64;
        out
    }

    fn eval_i16(&self, x: &LumaCtx) -> LumaChoice {
        let mut best: Option<LumaChoice> = None;
        for &mode in self.modes() {
            let cand = self.try_i16(x, mode, false);
            if best.as_ref().is_none_or(|b| cand.score < b.score) {
                best = Some(cand);
            }
        }
        let best = best.expect("four modes tried");
        if self.rdoq { self.try_i16(x, best.mode, true) } else { best }
    }

    /// Codes one 4x4 luma subblock with prediction `pred`.
    /// Returns score, levels, count and reconstruction.
    fn code_sub(&self, s4: &[u8; 16], pred: &[u8; 16], ctx: usize, mode_cost: u32, rdoq: bool) -> SubResult {
        let mut res = [0i32; 16];
        for i in 0..16 {
            res[i] = s4[i] as i32 - pred[i] as i32;
        }
        let coef = fdct(&res);
        let mut levels = [0i16; 16];
        let mut deq = [0i32; 16];
        let n = if rdoq {
            self.trellis(&coef, &self.yq, TYPE_Y_WITH_DC, ctx, 0, self.lam_y, &mut levels, &mut deq)
        } else {
            self.yq.quantize(&coef, 0, &mut levels, &mut deq)
        };
        let mut rec = [0u8; 16];
        idct_add(&deq, pred, 4, &mut rec, 4);
        let rate = mode_cost + self.tc.block(TYPE_Y_WITH_DC, ctx, &levels[..n], 0);
        (sse(s4, &rec) * D_SCALE + self.lam_y * rate as u64, levels, n, rec)
    }

    /// Tries 4x4 subblock prediction; gives up once the score reaches `limit`.
    fn eval_bpred(&self, x: &LumaCtx, limit: u64) -> Option<LumaChoice> {
        let (mx, src, above, left, tl) = (x.mx, &x.src, &x.above, &x.left, x.tl);
        let mut out = LumaChoice {
            score: self.lam_y * self.mc.y[B_PRED as usize] as u64,
            mode: B_PRED,
            bmodes: [B_DC_PRED; 16],
            rec: [0; 256],
            levels: [[0; 16]; 17],
            counts: [0; 17],
        };
        let mut tnz = [self.top_nz[mx][0], self.top_nz[mx][1], self.top_nz[mx][2], self.top_nz[mx][3]];
        let mut lnz = [self.left_nz[0], self.left_nz[1], self.left_nz[2], self.left_nz[3]];
        let mut tmode = self.top_b[mx];
        let mut lmode = self.left_b;
        for b in 0..16 {
            let (bx, by) = (b & 3, b >> 2);
            let o = by * 64 + bx * 4;
            let mut a = [0u8; 8];
            let mut l = [0u8; 4];
            if by == 0 {
                a.copy_from_slice(&above[bx * 4..bx * 4 + 8]);
            } else {
                let r = o - 16;
                a[..4].copy_from_slice(&out.rec[r..r + 4]);
                if bx < 3 {
                    a[4..].copy_from_slice(&out.rec[r + 4..r + 8]);
                } else {
                    a[4..].copy_from_slice(&above[16..20]);
                }
            }
            if bx == 0 {
                l.copy_from_slice(&left[by * 4..by * 4 + 4]);
            } else {
                for (i, v) in l.iter_mut().enumerate() {
                    *v = out.rec[o + i * 16 - 1];
                }
            }
            let p = match (bx, by) {
                (0, 0) => tl,
                (_, 0) => above[bx * 4 - 1],
                (0, _) => left[by * 4 - 1],
                _ => out.rec[o - 17],
            };
            let mut s4 = [0u8; 16];
            for r in 0..4 {
                s4[r * 4..r * 4 + 4].copy_from_slice(&src[o + r * 16..o + r * 16 + 4]);
            }
            let ctx = (tnz[bx] + lnz[by]) as usize;
            let mode_costs = &self.mc.b[tmode[bx] as usize][lmode[by] as usize];
            let mut best = (u64::MAX, 0u8);
            let mut pred = [0u8; 16];
            let mut order = [(0u32, 0u8); 10];
            if self.sub_modes < 10 {
                for m in 0..10u8 {
                    predict_sub(m, &a, &l, p, &mut pred);
                    order[m as usize] = (satd4(&s4, &pred) * 4096 + self.rank_lambda * mode_costs[m as usize], m);
                }
                order.sort_unstable();
            } else {
                for m in 0..10u8 {
                    order[m as usize] = (0, m);
                }
            }
            for &(_, m) in &order[..self.sub_modes] {
                predict_sub(m, &a, &l, p, &mut pred);
                let (score, ..) = self.code_sub(&s4, &pred, ctx, mode_costs[m as usize], false);
                if score < best.0 {
                    best = (score, m);
                }
            }
            let m = best.1;
            predict_sub(m, &a, &l, p, &mut pred);
            let (score, levels, n, rec) = self.code_sub(&s4, &pred, ctx, mode_costs[m as usize], self.rdoq);
            for r in 0..4 {
                out.rec[o + r * 16..o + r * 16 + 4].copy_from_slice(&rec[r * 4..r * 4 + 4]);
            }
            out.levels[b] = levels;
            out.counts[b] = n as u8;
            out.bmodes[b] = m;
            let nz = (n > 0) as u8;
            tnz[bx] = nz;
            lnz[by] = nz;
            tmode[bx] = m;
            lmode[by] = m;
            out.score += score;
            if out.score >= limit {
                return None;
            }
        }
        Some(out)
    }

    /// Codes both chroma planes with one mode.
    fn try_uv(&self, x: &ChromaCtx, mode: u8, rdoq: bool) -> ChromaChoice {
        let (mx, my, src) = (x.mx, x.my, &x.src);
        let mut out = ChromaChoice { score: 0, mode, rec: [[0; 64]; 2], levels: [[0; 16]; 8], counts: [0; 8] };
        let mut pred = [0u8; 64];
        let mut rate = self.mc.uv[mode as usize];
        let mut dist = 0;
        for k in 0..2 {
            predict_block(mode, 8, &x.above[k], &x.left[k], x.tl[k], my > 0, mx > 0, &mut pred);
            let mut tnz = [self.top_nz[mx][4 + 2 * k], self.top_nz[mx][5 + 2 * k]];
            let mut lnz = [self.left_nz[4 + 2 * k], self.left_nz[5 + 2 * k]];
            for b in 0..4 {
                let (bx, by) = (b & 1, b >> 1);
                let o = by * 32 + bx * 4;
                let mut res = [0i32; 16];
                for r in 0..4 {
                    for c in 0..4 {
                        res[r * 4 + c] = src[k][o + r * 8 + c] as i32 - pred[o + r * 8 + c] as i32;
                    }
                }
                let coef = fdct(&res);
                let slot = 4 * k + b;
                let ctx = (tnz[bx] + lnz[by]) as usize;
                let mut deq = [0i32; 16];
                let n = if rdoq {
                    self.trellis(&coef, &self.uvq, TYPE_UV, ctx, 0, self.lam_uv, &mut out.levels[slot], &mut deq)
                } else {
                    self.uvq.quantize(&coef, 0, &mut out.levels[slot], &mut deq)
                };
                out.counts[slot] = n as u8;
                idct_add(&deq, &pred[o..], 8, &mut out.rec[k][o..], 8);
                rate += self.tc.block(TYPE_UV, ctx, &out.levels[slot][..n], 0);
                let nz = (n > 0) as u8;
                tnz[bx] = nz;
                lnz[by] = nz;
            }
            dist += sse(&src[k], &out.rec[k]);
        }
        out.score = dist * D_SCALE + self.lam_uv * rate as u64;
        out
    }

    fn eval_uv(&self, mx: usize, my: usize) -> ChromaChoice {
        let cs = self.rec.uv_stride();
        let (x0, y0) = (mx * 8, my * 8);
        let mut above = [[127u8; 8]; 2];
        let mut left = [[129u8; 8]; 2];
        let mut tl = [0u8; 2];
        let mut src = [[0u8; 64]; 2];
        for k in 0..2 {
            let (rp, sp) = if k == 0 { (&self.rec.u, &self.src.u) } else { (&self.rec.v, &self.src.v) };
            if my > 0 {
                above[k].copy_from_slice(&rp[(y0 - 1) * cs + x0..(y0 - 1) * cs + x0 + 8]);
            }
            if mx > 0 {
                for i in 0..8 {
                    left[k][i] = rp[(y0 + i) * cs + x0 - 1];
                }
            }
            tl[k] = if my == 0 {
                127
            } else if mx == 0 {
                129
            } else {
                rp[(y0 - 1) * cs + x0 - 1]
            };
            for r in 0..8 {
                src[k][r * 8..r * 8 + 8].copy_from_slice(&sp[(y0 + r) * cs + x0..(y0 + r) * cs + x0 + 8]);
            }
        }
        let x = ChromaCtx { mx, my, src, above, left, tl };
        let mut best: Option<ChromaChoice> = None;
        for &mode in self.modes() {
            let cand = self.try_uv(&x, mode, false);
            if best.as_ref().is_none_or(|b| cand.score < b.score) {
                best = Some(cand);
            }
        }
        let best = best.expect("four modes tried");
        if self.rdoq && self.rdoq_uv { self.try_uv(&x, best.mode, true) } else { best }
    }

    #[allow(clippy::too_many_arguments)]
    fn trellis(
        &self,
        coef: &[i32; 16],
        q: &Quant,
        t: usize,
        ctx: usize,
        first: usize,
        lam: u64,
        levels: &mut [i16; 16],
        deq: &mut [i32; 16],
    ) -> usize {
        trellis(&self.tc, self.keep_dc, coef, q, t, ctx, first, lam, levels, deq)
    }

    fn commit(&mut self, mx: usize, my: usize, l: &LumaChoice, c: &ChromaChoice) {
        let ys = self.rec.y_stride();
        let cs = self.rec.uv_stride();
        for r in 0..16 {
            let o = (my * 16 + r) * ys + mx * 16;
            self.rec.y[o..o + 16].copy_from_slice(&l.rec[r * 16..r * 16 + 16]);
        }
        for r in 0..8 {
            let o = (my * 8 + r) * cs + mx * 8;
            self.rec.u[o..o + 8].copy_from_slice(&c.rec[0][r * 8..r * 8 + 8]);
            self.rec.v[o..o + 8].copy_from_slice(&c.rec[1][r * 8..r * 8 + 8]);
        }
        let start = self.levels.len();
        let mut counts = [0u8; 25];
        for b in 0..16 {
            counts[b] = l.counts[b];
            self.levels.extend_from_slice(&l.levels[b][..l.counts[b] as usize]);
        }
        for b in 0..8 {
            counts[16 + b] = c.counts[b];
            self.levels.extend_from_slice(&c.levels[b][..c.counts[b] as usize]);
        }
        if l.mode != B_PRED {
            counts[Y2_SLOT] = l.counts[16];
            self.levels.extend_from_slice(&l.levels[16][..l.counts[16] as usize]);
        }
        let nz = |n: u8| (n > 0) as u8;
        let top = &mut self.top_nz[mx];
        for i in 0..4 {
            top[i] = nz(counts[12 + i]);
            self.left_nz[i] = nz(counts[4 * i + 3]);
        }
        for k in 0..2 {
            for i in 0..2 {
                top[4 + 2 * k + i] = nz(counts[16 + 4 * k + 2 + i]);
                self.left_nz[4 + 2 * k + i] = nz(counts[16 + 4 * k + 2 * i + 1]);
            }
        }
        if l.mode != B_PRED {
            top[8] = nz(counts[Y2_SLOT]);
            self.left_nz[8] = top[8];
            self.top_b[mx] = [implied_bmode(l.mode); 4];
            self.left_b = [implied_bmode(l.mode); 4];
        } else {
            for i in 0..4 {
                self.top_b[mx][i] = l.bmodes[12 + i];
                self.left_b[i] = l.bmodes[4 * i + 3];
            }
        }
        self.mbs.push(MbInfo { ymode: l.mode, uvmode: c.mode, bmodes: l.bmodes, counts, start });
    }

    /// Feeds every coded token to `sink`, in bitstream order.
    fn emit_tokens<S: TokenSink>(&self, sink: &mut S, skip_enabled: bool) {
        let mbw = self.rec.mbw;
        let mut top = vec![[0u8; 9]; mbw];
        for my in 0..self.rec.mbh {
            let mut left = [0u8; 9];
            for (mx, t) in top.iter_mut().enumerate() {
                let m = &self.mbs[my * mbw + mx];
                let has_y2 = m.ymode != B_PRED;
                if skip_enabled && m.is_empty() {
                    t[..8].fill(0);
                    left[..8].fill(0);
                    if has_y2 {
                        t[8] = 0;
                        left[8] = 0;
                    }
                    continue;
                }
                let off = m.offsets();
                let lv = |slot: usize| &self.levels[off[slot]..off[slot] + m.counts[slot] as usize];
                let first = if has_y2 {
                    put_block(sink, TYPE_Y2, (t[8] + left[8]) as usize, lv(Y2_SLOT), 0);
                    let nz = (m.counts[Y2_SLOT] > 0) as u8;
                    t[8] = nz;
                    left[8] = nz;
                    1
                } else {
                    0
                };
                let ty = if has_y2 { TYPE_Y_AFTER_Y2 } else { TYPE_Y_WITH_DC };
                for (b, &n) in m.counts[..16].iter().enumerate() {
                    let (bx, by) = (b & 3, b >> 2);
                    put_block(sink, ty, (t[bx] + left[by]) as usize, lv(b), first);
                    let nz = (n > 0) as u8;
                    t[bx] = nz;
                    left[by] = nz;
                }
                for k in 0..2 {
                    for b in 0..4 {
                        let (bx, by) = (b & 1, b >> 1);
                        let (ti, li) = (4 + 2 * k + bx, 4 + 2 * k + by);
                        let slot = 16 + 4 * k + b;
                        put_block(sink, TYPE_UV, (t[ti] + left[li]) as usize, lv(slot), 0);
                        let nz = (m.counts[slot] > 0) as u8;
                        t[ti] = nz;
                        left[li] = nz;
                    }
                }
            }
        }
    }

    fn write_frame(&self, width: usize, height: usize, qi: usize, level: u8, t: &Tuning) -> Result<Vec<u8>, EncodeError> {
        let skipped = self.mbs.iter().filter(|m| m.is_empty()).count();
        let skip_enabled = skipped > 0 && !t.dc_only;
        let mut counter = TokenCounter::new();
        self.emit_tokens(&mut counter, skip_enabled);
        let (probs, sent) = choose_probs(&counter, &self.bit_costs);

        let n = self.mbs.len();
        let mut p1 = BoolEncoder::with_capacity(n * 4 + 1024);
        p1.put_literal(0, 1); // color space
        p1.put_literal(0, 1); // clamping required
        p1.put_literal(0, 1); // no segmentation
        p1.put_literal(0, 1); // normal loop filter
        p1.put_literal(level as u32, 6);
        p1.put_literal(0, 3); // sharpness
        p1.put_literal(0, 1); // no loop filter adjustments
        p1.put_literal(0, 2); // one token partition
        p1.put_literal(qi as u32, 7);
        p1.put_literal(0, 5); // no quantizer deltas
        p1.put_literal(0, 1); // probabilities last for this frame only
        put_prob_updates(&mut p1, &probs, &sent);
        p1.put_literal(skip_enabled as u32, 1);
        let skip_prob = if skip_enabled { (((n - skipped) * 256 + n / 2) / n).clamp(1, 255) as u8 } else { 0 };
        if skip_enabled {
            p1.put_literal(skip_prob as u32, 8);
        }

        let mbw = self.rec.mbw;
        let mut top_b = vec![[B_DC_PRED; 4]; mbw];
        for my in 0..self.rec.mbh {
            let mut left_b = [B_DC_PRED; 4];
            for (mx, tb) in top_b.iter_mut().enumerate() {
                let m = &self.mbs[my * mbw + mx];
                if skip_enabled {
                    p1.put(m.is_empty(), skip_prob);
                }
                put_tree(&mut p1, &KF_YMODE_TREE, &KF_YMODE_PROBS, m.ymode);
                if m.ymode == B_PRED {
                    for b in 0..16 {
                        let (bx, by) = (b & 3, b >> 2);
                        let a = if by == 0 { tb[bx] } else { m.bmodes[b - 4] };
                        let l = if bx == 0 { left_b[by] } else { m.bmodes[b - 1] };
                        put_tree(&mut p1, &BMODE_TREE, &KF_BMODE_PROBS[a as usize][l as usize], m.bmodes[b]);
                    }
                    for i in 0..4 {
                        tb[i] = m.bmodes[12 + i];
                        left_b[i] = m.bmodes[4 * i + 3];
                    }
                } else {
                    *tb = [implied_bmode(m.ymode); 4];
                    left_b = [implied_bmode(m.ymode); 4];
                }
                put_tree(&mut p1, &UV_MODE_TREE, &KF_UV_MODE_PROBS, m.uvmode);
            }
        }
        let p1 = p1.finish();
        if p1.len() > t.first_partition_limit.min((1 << 19) - 1) {
            return Err(EncodeError::TooLarge);
        }

        let mut p2 = BoolEncoder::with_capacity(self.levels.len() + 1024);
        self.emit_tokens(&mut TokenWriter { enc: &mut p2, probs: &probs }, skip_enabled);
        let p2 = p2.finish();

        let mut out = Vec::with_capacity(10 + p1.len() + p2.len());
        let tag = (1u32 << 4) | ((p1.len() as u32) << 5); // key frame, version 0, shown
        out.extend_from_slice(&tag.to_le_bytes()[..3]);
        out.extend_from_slice(&[0x9d, 0x01, 0x2a]);
        out.extend_from_slice(&(width as u16).to_le_bytes());
        out.extend_from_slice(&(height as u16).to_le_bytes());
        out.extend_from_slice(&p1);
        out.extend_from_slice(&p2);
        Ok(out)
    }
}

/// Picks the loop filter level that brings the filtered picture closest to the source.
fn choose_filter_level(src: &Planes, rec: &Planes, inner: &[bool], width: usize, height: usize) -> u8 {
    let (mbw, mbh) = (src.mbw, src.mbh);
    // Large pictures are judged on evenly spread bands of macroblock rows.
    const BUDGET: usize = 2400;
    let band = 4.min(mbh);
    let bands = if mbw * mbh <= BUDGET { 1 } else { (BUDGET / (mbw * band)).clamp(1, mbh / band) };
    let rows: Vec<usize> = if bands == 1 && mbw * mbh <= BUDGET {
        (0..mbh).collect()
    } else {
        (0..bands).flat_map(|i| {
            let start = (i * (mbh - band)) / (bands - 1).max(1);
            start..start + band
        }).collect()
    };
    let mut rows = rows;
    rows.dedup();
    let sample = |p: &Planes| -> Planes {
        let mut out = Planes::new(mbw, rows.len());
        let (ys, cs) = (p.y_stride(), p.uv_stride());
        for (i, &r) in rows.iter().enumerate() {
            out.y[i * 16 * ys..(i + 1) * 16 * ys].copy_from_slice(&p.y[r * 16 * ys..(r + 1) * 16 * ys]);
            out.u[i * 8 * cs..(i + 1) * 8 * cs].copy_from_slice(&p.u[r * 8 * cs..(r + 1) * 8 * cs]);
            out.v[i * 8 * cs..(i + 1) * 8 * cs].copy_from_slice(&p.v[r * 8 * cs..(r + 1) * 8 * cs]);
        }
        out
    };
    let (s_src, s_rec) = if rows.len() == mbh { (src.clone(), rec.clone()) } else { (sample(src), sample(rec)) };
    let s_inner: Vec<bool> = rows.iter().flat_map(|&r| inner[r * mbw..(r + 1) * mbw].iter().copied()).collect();
    // Only the visible part counts.
    let vis_rows: Vec<usize> = rows.iter().map(|&r| (height.saturating_sub(r * 16)).min(16)).collect();
    let err = |level: u8| -> u64 {
        let mut p = s_rec.clone();
        loop_filter(&mut p, level, 0, &s_inner);
        let (ys, cs) = (p.y_stride(), p.uv_stride());
        let cw = width.div_ceil(2);
        let mut total = 0u64;
        for (i, &vr) in vis_rows.iter().enumerate() {
            for r in 0..vr {
                let o = (i * 16 + r) * ys;
                total += sse(&p.y[o..o + width], &s_src.y[o..o + width]);
            }
            for r in 0..vr.div_ceil(2) {
                let o = (i * 8 + r) * cs;
                total += sse(&p.u[o..o + cw], &s_src.u[o..o + cw]);
                total += sse(&p.v[o..o + cw], &s_src.v[o..o + cw]);
            }
        }
        total
    };
    // Coarse scan upwards from zero while it keeps helping, then refine.
    let mut best = (0u8, err(0));
    let mut worse = 0;
    let mut level = 8u8;
    while level <= 63 {
        let e = err(level);
        if e < best.1 {
            best = (level, e);
            worse = 0;
        } else {
            worse += 1;
            if worse >= 2 {
                break;
            }
        }
        level += 8;
    }
    for step in [4u8, 2, 1] {
        for cand in [best.0.saturating_sub(step), (best.0 + step).min(63)] {
            if cand != best.0 {
                let e = err(cand);
                if e < best.1 {
                    best = (cand, e);
                }
            }
        }
    }
    best.0
}

/// Rate-distortion optimized quantization of one block: picks each level among zero and the
/// two nearest multiples of the step, and where the block ends, by dynamic programming over
/// the token context. Same outputs as `Quant::quantize`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn trellis(
    tc: &TokenCosts,
    keep_dc: bool,
    coef: &[i32; 16],
    q: &Quant,
    t: usize,
    ctx: usize,
    first: usize,
    lam: u64,
    levels: &mut [i16; 16],
    deq: &mut [i32; 16],
) -> usize {
    // Pixel error is a quarter of the coefficient error.
    const W: u64 = D_SCALE / 4;
    let mut c = [0i32; 16];
    for i in 0..16 {
        c[i] = coef[ZIGZAG[i]];
    }
    let mut tail = [0u64; 17];
    for i in (first..16).rev() {
        tail[i] = tail[i + 1] + (c[i] as i64 * c[i] as i64) as u64 * W;
    }
    let inf = u64::MAX;
    let mut cost = [[inf; 3]; 17];
    let mut from = [[(0u8, 0u32); 3]; 17];
    cost[first][ctx] = 0;
    // (score, end position, state there)
    let mut best = (tail[first] + lam * tc.eob(t, BANDS[first], ctx) as u64, first, ctx);
    if first == 0 && keep_dc && ((c[0].unsigned_abs() + q.bias[0]) as u64 * q.recip[0]) >> 24 != 0 {
        best.0 = inf;
    }
    for i in first..16 {
        let b = BANDS[i];
        let qk = q.q[(i > 0) as usize];
        let a = c[i].unsigned_abs();
        let base = (a / qk).min(MAX_LEVEL);
        let cands = if i == 0 && keep_dc {
            let l = (((a + q.bias[0]) as u64 * q.recip[0]) >> 24).min(MAX_LEVEL as u64) as u32;
            [l, l, l]
        } else {
            [0, base, (base + 1).min(MAX_LEVEL)]
        };
        for s in 0..3 {
            let cur = cost[i][s];
            if cur == inf {
                continue;
            }
            let after_zero = i > first && s == 0;
            if i > first && !after_zero {
                let total = cur + lam * tc.eob(t, b, s) as u64 + tail[i];
                if total < best.0 {
                    best = (total, i, s);
                }
            }
            let more = if after_zero { 0 } else { tc.more(t, b, s) };
            for (k, &l) in cands.iter().enumerate() {
                if k > 0 && ((l == 0 && cands[0] == 0) || l == cands[k - 1]) {
                    continue;
                }
                let err = a as i64 - (l * qk) as i64;
                let r = more + tc.magnitude(t, b, s, l);
                let total = cur + (err * err) as u64 * W + lam * r as u64;
                let ns = l.min(2) as usize;
                if total < cost[i + 1][ns] {
                    cost[i + 1][ns] = total;
                    from[i + 1][ns] = (s as u8, l);
                }
            }
        }
    }
    for (s, &total) in cost[16].iter().enumerate() {
        if total < best.0 {
            best = (total, 16, s);
        }
    }
    for i in first..16 {
        levels[i] = 0;
        deq[ZIGZAG[i]] = 0;
    }
    let (mut i, mut s) = (best.1, best.2);
    let mut count = 0;
    while i > first {
        let (ps, l) = from[i][s];
        if l != 0 {
            let pos = ZIGZAG[i - 1];
            let v = if c[i - 1] < 0 { -(l as i32) } else { l as i32 };
            levels[i - 1] = v as i16;
            deq[pos] = v * q.q[(i - 1 > 0) as usize] as i32;
            if count == 0 {
                count = i;
            }
        }
        i -= 1;
        s = ps as usize;
    }
    count
}
