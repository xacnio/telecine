//! Coding decisions of a CTB by rate and distortion: CU sizes, luma and
//! chroma intra modes and transform trees, leaving in the picture the
//! reconstruction the decoder will make before its in-loop filters.

use std::sync::atomic::{AtomicU16, Ordering::Relaxed};

use super::cabac::{Counter, Sink, ONE};
use super::quant::{forward, quantise, reconstruct, satd, skip_forward, Quant};
use super::syntax::*;
use crate::hevcdec::intra::{self, Tools, DC, PLANAR};
use crate::hevcdec::tables::*;

/// The picture being coded, shared by the threads coding its CTB rows.
pub(super) struct Frame {
    /// Luma size, a multiple of 8.
    pub width: usize,
    pub height: usize,
    /// CTB columns.
    pub wc: usize,
    pub src: [Vec<u16>; 3],
    pub rec: [Vec<AtomicU16>; 3],
    pub map: InfoMap,
    pub qp: i32,
    pub qpc: i32,
    pub lambda: f64,
    /// Weight of chroma distortion against luma's.
    pub weight: f64,
}

impl Frame {
    #[inline]
    pub fn stride(&self, ci: usize) -> usize {
        if ci == 0 { self.width } else { self.width / 2 }
    }

    #[inline]
    fn rec(&self, ci: usize, x: usize, y: usize) -> u16 {
        self.rec[ci][y * self.stride(ci) + x].load(Relaxed)
    }

    /// Whether the sample of luma position `n` is coded before the block at
    /// `cur` (6.4.1): in an earlier CTB, or earlier in z-order in this one.
    fn available(&self, cur: (usize, usize), n: (isize, isize)) -> bool {
        if n.0 < 0 || n.1 < 0 || n.0 as usize >= self.width || n.1 as usize >= self.height {
            return false;
        }
        let (xn, yn) = (n.0 as usize, n.1 as usize);
        let rc = (cur.1 >> CTB_LOG2) * self.wc + (cur.0 >> CTB_LOG2);
        let rn = (yn >> CTB_LOG2) * self.wc + (xn >> CTB_LOG2);
        if rn != rc {
            return rn < rc;
        }
        zorder(xn, yn) < zorder(cur.0, cur.1)
    }

    fn picture(&self) -> Picture<'_> {
        Picture { width: self.width, height: self.height, map: &self.map, hiding: true }
    }
}

/// z-order of the 4x4 blocks of a CTB, by row and column.
const ZORDER: [[u8; 16]; 16] = {
    let mut t = [[0u8; 16]; 16];
    let mut y = 0;
    while y < 16 {
        let mut x = 0;
        while x < 16 {
            let mut z = 0;
            let mut b = 0;
            while b < 4 {
                z |= ((x >> b) & 1) << (2 * b) | ((y >> b) & 1) << (2 * b + 1);
                b += 1;
            }
            t[y][x] = z as u8;
            x += 1;
        }
        y += 1;
    }
    t
};

/// z-order of the 4x4 block at `x`, `y` in its CTB.
#[inline]
fn zorder(x: usize, y: usize) -> u8 {
    ZORDER[(y & 63) >> 2][(x & 63) >> 2]
}

const QUADS: [(usize, usize); 4] = [(0, 0), (1, 0), (0, 1), (1, 1)];

/// How many modes of each block size get a full trial, by log2.
const TRIALS: [usize; 7] = [0, 0, 3, 3, 2, 2, 2];

/// A luma coding of a CU: its modes, transform blocks and cost.
#[derive(Clone, Default)]
struct Luma {
    cost: f64,
    dist: u64,
    modes: [u8; 4],
    nxn: bool,
    /// Four transform blocks rather than one.
    split: bool,
    /// Each transform block, in z-order.
    blocks: Vec<Block>,
}

/// A coded transform block: cbf, transform_skip_flag and levels.
#[derive(Clone, Default)]
struct Block {
    cbf: bool,
    skip: bool,
    levels: Vec<i16>,
}

impl Block {
    /// Adds the block's residual_coding() to `e`, when it has levels.
    fn write(&self, e: &mut Counter, log2: u32, chroma: bool, mode: u32) {
        if self.cbf {
            residual(e, &self.levels, log2, chroma, scan_idx(log2, chroma, mode), true, self.skip);
        }
    }
}

/// A chroma coding: intra_chroma_pred_mode and, for each block, Cb and Cr.
struct Chroma {
    idx: u8,
    dist: u64,
    blocks: Vec<[Block; 2]>,
}

/// Buffers of [`Worker::code_block`].
struct Scratch {
    pred: [u16; 32 * 32],
    diff: [i32; 32 * 32],
    res: [i32; 32 * 32],
    coef: [i32; 32 * 32],
    levels: [i16; 32 * 32],
}

/// One thread's coder of CTBs.
pub(super) struct Worker<'a> {
    f: &'a Frame,
    /// The contexts as coding so far left them, and its bits.
    pub est: Counter,
    sqrt_lambda: f64,
    scratch: std::cell::RefCell<Box<Scratch>>,
}

impl<'a> Worker<'a> {
    pub fn new(f: &'a Frame, est: Counter) -> Self {
        let scratch =
            Box::new(Scratch { pred: [0; 1024], diff: [0; 1024], res: [0; 1024], coef: [0; 1024], levels: [0; 1024] });
        Self { f, est, sqrt_lambda: f.lambda.sqrt(), scratch: std::cell::RefCell::new(scratch) }
    }

    /// Codes the CTB at column `cx`, row `cy`.
    pub fn ctb(&mut self, cx: usize, cy: usize) -> Vec<Cu> {
        self.quadtree(cx << CTB_LOG2, cy << CTB_LOG2, CTB_LOG2).1
    }

    fn rate(&self, from: &Counter) -> f64 {
        self.f.lambda * (self.est.bits - from.bits) as f64 / ONE as f64
    }

    /// coding_quadtree() by cost: distortion and CUs.
    fn quadtree(&mut self, x: usize, y: usize, log2: u32) -> (f64, Vec<Cu>) {
        let f = self.f;
        let size = 1usize << log2;
        if x + size > f.width || y + size > f.height {
            let mut dist = 0.0;
            let mut cus = Vec::new();
            for (dx, dy) in QUADS {
                let (x1, y1) = (x + dx * size / 2, y + dy * size / 2);
                if x1 < f.width && y1 < f.height {
                    let (d, c) = self.quadtree(x1, y1, log2 - 1);
                    dist += d;
                    cus.extend(c);
                }
            }
            return (dist, cus);
        }
        if log2 == 3 {
            let (d, cu) = self.cu(x, y, 3, None);
            return (d, vec![cu]);
        }
        let start = self.est.clone();
        let depth = (CTB_LOG2 - log2) as u8;
        let mut inc = 0;
        if x > 0 && f.map.get(x - 1, y) >> 6 > depth {
            inc += 1;
        }
        if y > 0 && f.map.get(x, y - 1) >> 6 > depth {
            inc += 1;
        }
        let ctx = SPLIT_CU + inc;
        if log2 == CTB_LOG2 {
            // Quarters first: the whole CTB is tried only when none splits.
            self.est.bin(ctx, 1);
            let (d_split, split) = self.split4(x, y, log2, None).expect("no bound");
            let c_split = d_split + self.rate(&start);
            if split.len() == 4 && split.iter().all(|c| c.log2 as u32 == log2 - 1) {
                let hint: Vec<u32> = split.iter().map(|c| c.luma[0] as u32).collect();
                let est_split = std::mem::replace(&mut self.est, start.clone());
                let saved = self.save(x, y, size);
                self.est.bin(ctx, 0);
                let (d, cu) = self.cu(x, y, log2, Some(&hint));
                if d + self.rate(&start) < c_split {
                    return (d, vec![cu]);
                }
                self.est = est_split;
                self.restore(x, y, size, &saved);
                for c in &split {
                    f.map.set_cu(c);
                }
            }
            return (d_split, split);
        }
        self.est.bin(ctx, 0);
        let (d_whole, whole) = self.cu(x, y, log2, None);
        let c_whole = d_whole + self.rate(&start);
        let est_whole = std::mem::replace(&mut self.est, start.clone());
        let saved = self.save(x, y, size);
        self.est.bin(ctx, 1);
        if let Some((d_split, split)) = self.split4(x, y, log2, Some((c_whole, &start))) {
            return (d_split, split);
        }
        self.est = est_whole;
        self.restore(x, y, size, &saved);
        f.map.set_cu(&whole);
        (d_whole, vec![whole])
    }

    /// The four quarters, given up once they cost more than `bound`
    /// counted from the contexts given with it.
    fn split4(&mut self, x: usize, y: usize, log2: u32, bound: Option<(f64, &Counter)>) -> Option<(f64, Vec<Cu>)> {
        let half = 1usize << (log2 - 1);
        let mut dist = 0.0;
        let mut cus = Vec::new();
        for (dx, dy) in QUADS {
            let (d, c) = self.quadtree(x + dx * half, y + dy * half, log2 - 1);
            dist += d;
            cus.extend(c);
            if let Some((limit, start)) = bound
                && dist + self.rate(start) >= limit
            {
                return None;
            }
        }
        Some((dist, cus))
    }

    /// Samples of the three planes of a luma area.
    fn save(&self, x: usize, y: usize, size: usize) -> [Vec<u16>; 3] {
        [self.save_plane(0, x, y, size), self.save_plane(1, x / 2, y / 2, size / 2), self.save_plane(2, x / 2, y / 2, size / 2)]
    }

    fn restore(&self, x: usize, y: usize, size: usize, saved: &[Vec<u16>; 3]) {
        self.restore_plane(0, x, y, size, &saved[0]);
        self.restore_plane(1, x / 2, y / 2, size / 2, &saved[1]);
        self.restore_plane(2, x / 2, y / 2, size / 2, &saved[2]);
    }

    fn save_plane(&self, ci: usize, x: usize, y: usize, n: usize) -> Vec<u16> {
        let stride = self.f.stride(ci);
        let mut out = Vec::with_capacity(n * n);
        for row in y..y + n {
            out.extend(self.f.rec[ci][row * stride + x..row * stride + x + n].iter().map(|v| v.load(Relaxed)));
        }
        out
    }

    fn restore_plane(&self, ci: usize, x: usize, y: usize, n: usize, saved: &[u16]) {
        let stride = self.f.stride(ci);
        for (row, line) in (y..y + n).zip(saved.chunks_exact(n)) {
            for (cell, &v) in self.f.rec[ci][row * stride + x..row * stride + x + n].iter().zip(line) {
                cell.store(v, Relaxed);
            }
        }
    }

    /// The neighbours of a block of component `ci` at `xc`, `yc`, size `n`,
    /// as intra prediction takes them (8.4.4.2.2).
    fn neighbours(&self, ci: usize, xc: usize, yc: usize, n: usize, p: &mut [u16]) {
        let f = self.f;
        let s = (ci > 0) as usize;
        let cur = (xc << s, yc << s);
        let unit = 4 >> s;
        let mut avail = [false; 4 * 32 + 1];
        let avail = &mut avail[..4 * n + 1];
        let ok = |x: isize, y: isize| f.available(cur, (x << s, y << s));
        for k in 0..2 * n / unit {
            let y_top = yc + 2 * n - (k + 1) * unit;
            if ok(xc as isize - 1, y_top as isize) {
                for j in 0..unit {
                    avail[k * unit + j] = true;
                    p[k * unit + j] = f.rec(ci, xc - 1, y_top + unit - 1 - j);
                }
            }
        }
        if ok(xc as isize - 1, yc as isize - 1) {
            avail[2 * n] = true;
            p[2 * n] = f.rec(ci, xc - 1, yc - 1);
        }
        for k in 0..2 * n / unit {
            let x0 = xc + k * unit;
            if ok(x0 as isize, yc as isize - 1) {
                for j in 0..unit {
                    avail[2 * n + 1 + k * unit + j] = true;
                    p[2 * n + 1 + k * unit + j] = f.rec(ci, x0 + j, yc - 1);
                }
            }
        }
        intra::substitute(&mut p[..4 * n + 1], avail, 8);
    }

    fn tools(ci: usize) -> Tools {
        Tools { filter: ci == 0, strong: ci == 0, edges: ci == 0, angular_edges: ci == 0 }
    }

    /// Predicts, transforms, quantises and reconstructs one block, leaving
    /// the reconstruction in the picture: squared error and the block. A 4x4
    /// block is also tried without the transform.
    fn code_block(&self, ci: usize, xc: usize, yc: usize, log2: u32, mode: u32, est: &Counter) -> (u64, Block) {
        let f = self.f;
        let n = 1usize << log2;
        let mut p = [0u16; 4 * 32 + 1];
        self.neighbours(ci, xc, yc, n, &mut p);
        let mut scratch = self.scratch.borrow_mut();
        let s = &mut **scratch;
        intra::predict(&mut p[..4 * n + 1], n, mode, Self::tools(ci), 8, &mut s.pred, n);
        let stride = f.stride(ci);
        let src = &f.src[ci];
        for y in 0..n {
            for x in 0..n {
                s.diff[y * n + x] = src[(yc + y) * stride + xc + x] as i32 - s.pred[y * n + x] as i32;
            }
        }
        let chroma = ci > 0;
        let q = Quant {
            qp: if chroma { f.qpc } else { f.qp },
            log2,
            chroma,
            scan: scan_idx(log2, chroma, mode),
            lambda: if chroma { f.lambda / f.weight } else { f.lambda },
            hiding: true,
        };
        let src = |y: usize| &src[(yc + y) * stride + xc..][..n];
        let (mut dist, mut block) = Self::trial(s, &q, ci == 0 && log2 == 2, false, est, &src);
        // Only when the transform left levels: smooth residuals stay with it.
        if log2 == 2 && block.cbf {
            let rec: [i32; 16] = s.res[..16].try_into().unwrap();
            let (d, b) = Self::trial(s, &q, false, true, est, &src);
            if !b.cbf || Self::cost(d, &b, &q, est) >= Self::cost(dist, &block, &q, est) {
                s.res[..16].copy_from_slice(&rec);
            } else {
                (dist, block) = (d, b);
            }
        }
        for y in 0..n {
            let row = (yc + y) * stride + xc;
            for x in 0..n {
                f.rec[ci][row + x].store(s.res[y * n + x] as u16, Relaxed);
            }
        }
        (dist, block)
    }

    /// Codes the residual in `s.diff` with the DCT, the DST or transform
    /// skip, leaving the reconstruction in `s.res`.
    fn trial<'s>(
        s: &mut Scratch,
        q: &Quant,
        dst: bool,
        skip: bool,
        est: &Counter,
        src: &impl Fn(usize) -> &'s [u16],
    ) -> (u64, Block) {
        let (log2, n) = (q.log2, 1usize << q.log2);
        if skip {
            skip_forward(&s.diff, &mut s.coef);
        } else {
            forward(&s.diff[..n * n], &mut s.coef, log2, dst);
        }
        let cbf = quantise(&s.coef[..n * n], &mut s.levels, q, est);
        if cbf {
            reconstruct(&s.levels[..n * n], &mut s.res, log2, q.qp, dst, skip);
        } else {
            s.res[..n * n].fill(0);
        }
        let mut dist = 0u64;
        for y in 0..n {
            for (x, &o) in src(y).iter().enumerate() {
                let v = (s.pred[y * n + x] as i32 + s.res[y * n + x]).clamp(0, 255);
                dist += ((o as i32 - v) * (o as i32 - v)) as u64;
                s.res[y * n + x] = v;
            }
        }
        let levels = if cbf { s.levels[..n * n].to_vec() } else { Vec::new() };
        (dist, Block { cbf, skip, levels })
    }

    /// Rate-distortion cost of a 4x4 block's residual, in squared error.
    fn cost(dist: u64, b: &Block, q: &Quant, est: &Counter) -> f64 {
        let mut e = est.clone();
        e.bits = 0;
        if b.cbf {
            residual(&mut e, &b.levels, 2, q.chroma, q.scan, q.hiding, b.skip);
        }
        dist as f64 + q.lambda / ONE as f64 * e.bits as f64
    }

    /// Bits of coding luma mode `mode` with most probable modes `list`.
    fn mode_bits(est: &Counter, list: [u32; 3], mode: u32) -> u32 {
        let (flag, _, n) = luma_mode_bins(list, mode);
        est.cost(PREV_INTRA, flag as u32) + n * ONE
    }

    /// The modes worth a full trial for the luma block at `x`, `y`: the
    /// best by SATD and bits, and the most probable ones.
    fn rough_modes(&self, x: usize, y: usize, log2: u32, list: [u32; 3], est: &Counter) -> Vec<u32> {
        let f = self.f;
        let n = 1usize << log2;
        let mut p = [0u16; 4 * 32 + 1];
        self.neighbours(0, x, y, n, &mut p);
        let mut pred = [0u16; 32 * 32];
        let mut diff = [0i32; 32 * 32];
        let mut costs = [f64::MAX; 35];
        let mut cost_of = |costs: &mut [f64; 35], mode: u32| {
            if costs[mode as usize] != f64::MAX {
                return;
            }
            let mut q = p;
            intra::predict(&mut q[..4 * n + 1], n, mode, Self::tools(0), 8, &mut pred, n);
            for yy in 0..n {
                let row = (y + yy) * f.width + x;
                for xx in 0..n {
                    diff[yy * n + xx] = f.src[0][row + xx] as i32 - pred[yy * n + xx] as i32;
                }
            }
            costs[mode as usize] =
                satd(&diff[..n * n], n) as f64 + self.sqrt_lambda * Self::mode_bits(est, list, mode) as f64 / ONE as f64;
        };
        // Every fourth angle, then closer around the best two.
        for mode in [PLANAR, DC].into_iter().chain((2..35).step_by(4)).chain(list) {
            cost_of(&mut costs, mode);
        }
        for step in [2, 1] {
            let mut angles: Vec<u32> = (2..35).filter(|&m| costs[m as usize] != f64::MAX).collect();
            angles.sort_by(|a, b| costs[*a as usize].total_cmp(&costs[*b as usize]));
            for &m in angles.iter().take(2) {
                for next in [m - step, m + step] {
                    if (2..35).contains(&next) {
                        cost_of(&mut costs, next);
                    }
                }
            }
        }
        let mut modes: Vec<u32> = (0..35).filter(|&m| costs[m as usize] != f64::MAX).collect();
        modes.sort_by(|a, b| costs[*a as usize].total_cmp(&costs[*b as usize]));
        modes.truncate(TRIALS[log2 as usize]);
        modes
    }

    /// SATD of predicting the block of component `ci` at `xc`, `yc` with `mode`.
    fn satd_of(&self, ci: usize, xc: usize, yc: usize, n: usize, mode: u32) -> u64 {
        let f = self.f;
        let mut p = [0u16; 4 * 32 + 1];
        self.neighbours(ci, xc, yc, n, &mut p);
        let mut pred = [0u16; 32 * 32];
        intra::predict(&mut p[..4 * n + 1], n, mode, Self::tools(ci), 8, &mut pred, n);
        let stride = f.stride(ci);
        let mut diff = [0i32; 32 * 32];
        for y in 0..n {
            for x in 0..n {
                diff[y * n + x] = f.src[ci][(yc + y) * stride + xc + x] as i32 - pred[y * n + x] as i32;
            }
        }
        satd(&diff[..n * n], n)
    }

    /// Luma of one prediction block with `mode`, in one transform block or
    /// four; the reconstruction is left in the picture.
    fn luma_blocks(&self, x: usize, y: usize, log2: u32, mode: u32, split: bool, est: &Counter) -> (u64, u64, Vec<Block>) {
        let mut e = est.clone();
        let bits0 = e.bits;
        let forced = log2 > 5;
        if !forced && log2 > 2 {
            e.bin(SPLIT_TRANSFORM + 5 - log2 as usize, split as u32);
        }
        let mut dist = 0;
        let mut blocks = Vec::new();
        let (l2, count) = if split { (log2 - 1, 4) } else { (log2, 1) };
        let depth = split as usize;
        for &(dx, dy) in &QUADS[..count] {
            let (bx, by) = (x + (dx << l2), y + (dy << l2));
            let (d, block) = self.code_block(0, bx, by, l2, mode, &e);
            dist += d;
            e.bin(CBF_LUMA + (depth == 0) as usize, block.cbf as u32);
            block.write(&mut e, l2, false, mode);
            blocks.push(block);
        }
        (dist, e.bits - bits0, blocks)
    }

    /// The best single prediction block for a CU.
    fn luma_whole(&self, x: usize, y: usize, log2: u32, est: &Counter, hint: Option<&[u32]>) -> Luma {
        let f = self.f;
        let n = 1usize << log2;
        let list = mpm(&f.map, x, y);
        let modes = match hint {
            Some(hint) => {
                let mut modes: Vec<u32> = hint.to_vec();
                for m in list.into_iter().chain([PLANAR, DC]) {
                    if !modes.contains(&m) {
                        modes.push(m);
                    }
                }
                modes.dedup();
                modes
            }
            None => self.rough_modes(x, y, log2, list, est),
        };
        let lambda = f.lambda / ONE as f64;
        let mut best = Luma { cost: f64::MAX, ..Default::default() };
        let mut best_rec = Vec::new();
        let try_one = |this: &Self, mode: u32, split: bool, best: &mut Luma, best_rec: &mut Vec<u16>| {
            let (dist, bits, blocks) = this.luma_blocks(x, y, log2, mode, split, est);
            let cost = dist as f64 + lambda * (bits + Self::mode_bits(est, list, mode) as u64) as f64;
            if cost < best.cost {
                *best = Luma { cost, dist, modes: [mode as u8; 4], nxn: false, split: split || log2 > 5, blocks };
                *best_rec = this.save_plane(0, x, y, n);
            }
        };
        for &mode in &modes {
            try_one(self, mode, log2 > 5, &mut best, &mut best_rec);
        }
        if (3..=5).contains(&log2) {
            let mode = best.modes[0] as u32;
            try_one(self, mode, true, &mut best, &mut best_rec);
        }
        self.restore_plane(0, x, y, n, &best_rec);
        best
    }

    /// Four 4x4 prediction blocks for an 8x8 CU.
    fn luma_nxn(&self, x: usize, y: usize, est: &Counter, bound: f64) -> Option<Luma> {
        let f = self.f;
        let lambda = f.lambda / ONE as f64;
        let mut e = est.clone();
        let mut luma = Luma { nxn: true, split: true, ..Default::default() };
        let depth = (CTB_LOG2 - 3) as u8;
        for (i, (dx, dy)) in QUADS.into_iter().enumerate() {
            let (px, py) = (x + 4 * dx, y + 4 * dy);
            let list = mpm(&f.map, px, py);
            let mut best = (f64::MAX, 0u32, 0u64, Block::default(), Vec::new());
            for mode in self.rough_modes(px, py, 2, list, &e) {
                let (dist, block) = self.code_block(0, px, py, 2, mode, &e);
                let mut c = e.clone();
                c.bits = 0;
                c.bin(CBF_LUMA, block.cbf as u32);
                block.write(&mut c, 2, false, mode);
                let cost = dist as f64 + lambda * (c.bits + Self::mode_bits(&e, list, mode) as u64) as f64;
                if cost < best.0 {
                    best = (cost, mode, dist, block, self.save_plane(0, px, py, 4));
                }
            }
            let (cost, mode, dist, block, rec) = best;
            self.restore_plane(0, px, py, 4, &rec);
            let (flag, v, nb) = luma_mode_bins(list, mode);
            e.bin(PREV_INTRA, flag as u32);
            e.bypass(v, nb);
            e.bin(CBF_LUMA, block.cbf as u32);
            block.write(&mut e, 2, false, mode);
            luma.cost += cost;
            luma.dist += dist;
            luma.modes[i] = mode as u8;
            luma.blocks.push(block);
            f.map.fill(px, py, 4, mode as u8 | depth << 6);
            if luma.cost >= bound {
                return None;
            }
        }
        Some(luma)
    }

    /// The chroma blocks of a CU, as (x, y, log2) in the chroma planes.
    fn chroma_blocks(x: usize, y: usize, log2: u32, split: bool) -> Vec<(usize, usize, u32)> {
        if split && log2 >= 4 {
            let half = 1usize << (log2 - 2);
            QUADS.iter().map(|&(dx, dy)| (x / 2 + dx * half, y / 2 + dy * half, log2 - 2)).collect()
        } else {
            vec![(x / 2, y / 2, log2 - 1)]
        }
    }

    /// The best chroma mode for a CU with luma `luma`.
    fn chroma(&self, x: usize, y: usize, log2: u32, luma: &Luma, est: &Counter) -> Chroma {
        let f = self.f;
        let blocks = Self::chroma_blocks(x, y, log2, luma.split);
        let depth = (luma.split && log2 >= 4) as usize;
        let lambda = f.lambda / ONE as f64;
        let n = 1usize << (log2 - 1);
        let mut best: Option<(f64, Chroma)> = None;
        let mut best_rec = [Vec::new(), Vec::new()];
        // Following luma, and the best of the others by SATD over the CU.
        let other = (0..4u8)
            .min_by_key(|&idx| {
                let mode = chroma_mode(idx, luma.modes[0]);
                let n = n.min(32);
                (1..3).map(|ci| self.satd_of(ci, x / 2, y / 2, n, mode)).sum::<u64>() + idx as u64
            })
            .unwrap_or(0);
        for idx in [4u8, other] {
            let mode = chroma_mode(idx, luma.modes[0]);
            let mut e = est.clone();
            let bits0 = e.bits;
            e.bin(INTRA_CHROMA, (idx != 4) as u32);
            if idx != 4 {
                e.bypass(idx as u32, 2);
            }
            let mut dist = 0;
            let mut coded = Vec::new();
            for &(xc, yc, l2) in &blocks {
                let mut pair: [Block; 2] = Default::default();
                for (k, slot) in pair.iter_mut().enumerate() {
                    let (d, block) = self.code_block(1 + k, xc, yc, l2, mode, &e);
                    dist += d;
                    e.bin(CBF_CHROMA + depth, block.cbf as u32);
                    block.write(&mut e, l2, true, mode);
                    *slot = block;
                }
                coded.push(pair);
            }
            let cost = f.weight * dist as f64 + lambda * (e.bits - bits0) as f64;
            if best.as_ref().is_none_or(|b| cost < b.0) {
                best = Some((cost, Chroma { idx, dist, blocks: coded }));
                best_rec = [self.save_plane(1, x / 2, y / 2, n), self.save_plane(2, x / 2, y / 2, n)];
            }
        }
        self.restore_plane(1, x / 2, y / 2, n, &best_rec[0]);
        self.restore_plane(2, x / 2, y / 2, n, &best_rec[1]);
        best.expect("five chroma modes tried").1
    }

    /// The best coding of the CU at `x`, `y`; the split flag above it is
    /// in `est` already, and its syntax is added.
    fn cu(&mut self, x: usize, y: usize, log2: u32, hint: Option<&[u32]>) -> (f64, Cu) {
        let f = self.f;
        let start = self.est.clone();
        let mut e = start.clone();
        if log2 == 3 {
            e.bin(PART_MODE, 1);
        }
        let mut luma = self.luma_whole(x, y, log2, &e, hint);
        if log2 == 3 {
            let saved = self.save_plane(0, x, y, 8);
            let mut e = start.clone();
            e.bin(PART_MODE, 0);
            let lambda = f.lambda / ONE as f64;
            let whole = luma.cost + lambda * start.cost(PART_MODE, 1) as f64;
            match self.luma_nxn(x, y, &e, whole - lambda * start.cost(PART_MODE, 0) as f64) {
                Some(nxn) => luma = nxn,
                None => self.restore_plane(0, x, y, 8, &saved),
            }
        }
        let mut cu = Cu {
            x: x as u32,
            y: y as u32,
            log2: log2 as u8,
            nxn: luma.nxn,
            luma: luma.modes,
            chroma_idx: 4,
            ..Default::default()
        };
        f.map.set_cu(&cu);
        let chroma = self.chroma(x, y, log2, &luma, &start);
        cu.chroma_idx = chroma.idx;
        assemble(&mut cu, luma.split, luma.blocks, chroma.blocks);
        write_cu(&mut self.est, &f.picture(), &cu);
        (luma.dist as f64 + f.weight * chroma.dist as f64, cu)
    }
}

/// Builds the transform tree nodes and levels of a CU.
fn assemble(cu: &mut Cu, split: bool, luma: Vec<Block>, chroma: Vec<[Block; 2]>) {
    let log2 = cu.log2;
    let mut coeffs = Vec::new();
    // Fills the node's cbf, skip and at of component `k` from `b`.
    let mut put = |node: &mut Node, k: usize, b: Block| {
        node.at[k] = coeffs.len() as u32;
        node.cbf[k] = b.cbf;
        node.skip[k] = b.skip;
        coeffs.extend_from_slice(&b.levels);
    };
    let mut nodes = Vec::new();
    if !split {
        let mut node = Node { log2, ..Default::default() };
        let [c0, c1] = chroma.into_iter().next().expect("one chroma block");
        put(&mut node, 0, luma.into_iter().next().expect("one luma block"));
        put(&mut node, 1, c0);
        put(&mut node, 2, c1);
        nodes.push(node);
    } else if log2 == 3 {
        let mut root = Node { log2, split: true, ..Default::default() };
        let [c0, c1] = chroma.into_iter().next().expect("one chroma block");
        put(&mut root, 1, c0);
        put(&mut root, 2, c1);
        nodes.push(root);
        for b in luma {
            let mut node = Node { log2: 2, ..Default::default() };
            put(&mut node, 0, b);
            nodes.push(node);
        }
    } else {
        let cb = chroma.iter().any(|c| c[0].cbf);
        let cr = chroma.iter().any(|c| c[1].cbf);
        nodes.push(Node { log2, split: true, cbf: [false, cb, cr], ..Default::default() });
        for (b, [c0, c1]) in luma.into_iter().zip(chroma) {
            let mut node = Node { log2: log2 - 1, ..Default::default() };
            put(&mut node, 0, b);
            put(&mut node, 1, c0);
            put(&mut node, 2, c1);
            nodes.push(node);
        }
    }
    cu.nodes = nodes;
    cu.coeffs = coeffs;
}
