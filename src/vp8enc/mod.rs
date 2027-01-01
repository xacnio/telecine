//! A VP8 encoder after RFC 6386. Key frames and inter frames predicted from
//! the last frame, a golden frame refreshed every so often and the golden
//! frame before it (as the alternate reference); every intra mode, 4x4
//! subblock prediction included; quarter-sample motion vectors with the
//! six-tap filter, and at the slower speed split vectors; trellis
//! quantization; coefficient, mode and vector probability updates; a loop
//! filter level picked per frame, with the usual per-reference and per-mode
//! deltas; several token partitions so decoders can use threads.
//!
//! Macroblock rows are searched on many threads in a wavefront; the token
//! partitions are written on a thread each.

#![allow(clippy::needless_range_loop)] // index loops mirror the spec
mod lf;
mod search;
mod write;

use crate::vp9enc::frame::{Cells, Picture, SharedPlane};
use crate::vp9enc::rc::Rc;
use crate::vp9enc::wavefront;
pub(crate) use crate::vp9enc::{Frame, Settings, Speed};
use crate::webp::vp8::encoder::{Quant, D_SCALE};
use crate::webp::vp8::tables::{AC_Q, DC_Q, DEFAULT_COEFF_PROBS};
use crate::webp::vp8::tokens::{bit_costs, CoeffProbs, TokenCosts};
use crate::webp::vp8::trees::{MV_PROBS, UV_MODE_PROBS, YMODE_PROBS};
use crate::error::{Error, Result};
use search::{Estimates, FrameState, Mb, ModeCosts, Quants, Reference, Worker, ALTREF, GOLDEN, LAST};

/// Border around reference pictures, as decoders keep it.
const BORDER: usize = 32;
/// Frames from one golden frame to the next.
const GOLDEN_INTERVAL: u32 = 16;
/// Filter level deltas: intra, last, golden, altref; then subblock
/// prediction, zero vector, other vectors, split vectors.
const REF_DELTAS: [i8; 4] = [2, 0, -2, -2];
const MODE_DELTAS: [i8; 4] = [4, -2, 2, 4];
const NONE: usize = usize::MAX;

/// Probabilities a stream carries from frame to frame.
#[derive(Clone)]
struct Probs {
    coeff: CoeffProbs,
    ymode: [u8; 4],
    uvmode: [u8; 3],
    mv: [[u8; 19]; 2],
}

impl Default for Probs {
    fn default() -> Self {
        Self { coeff: DEFAULT_COEFF_PROBS, ymode: YMODE_PROBS, uvmode: UV_MODE_PROBS, mv: MV_PROBS }
    }
}

/// How the frame being coded updates the references.
#[derive(Clone, Copy)]
struct Refresh {
    golden: bool,
    /// The golden frame moves to the alternate reference before it's replaced.
    golden_to_alt: bool,
}

/// What a coded frame leaves behind, taken once the frame is final.
struct Coded {
    data: Vec<u8>,
    probs: Probs,
    /// The probabilities the header sent: intra, last, golden, skip.
    sent: [u8; 4],
    level: u8,
}

pub(crate) struct Vp8Encoder {
    width: usize,
    height: usize,
    mbw: usize,
    mbh: usize,
    threads: usize,
    speed: Speed,
    keyint: u32,
    since_key: u32,
    since_golden: u32,
    src: Picture,
    /// Pictures; the references point into them.
    pool: Vec<Reference>,
    slots: [usize; 3],
    probs: Probs,
    /// The previous frame's intra, last, golden and skip probabilities.
    est: [u8; 4],
    mbs: Vec<Mb>,
    rc: Rc,
    level: u8,
    parts_log2: u32,
}

impl Vp8Encoder {
    pub fn new(s: Settings) -> Result<Self> {
        if s.width == 0 || s.height == 0 || s.width > 16383 || s.height > 16383 {
            return Err(Error::Unsupported(format!("VP8 can't encode {}x{}", s.width, s.height)));
        }
        let (width, height) = (s.width as usize, s.height as usize);
        let (mbw, mbh) = (width.div_ceil(16), height.div_ceil(16));
        let threads = if s.threads == 0 { std::thread::available_parallelism().map_or(4, |n| n.get()) } else { s.threads };
        let fps = if s.fps > 0.0 { s.fps } else { 30.0 };
        let parts_log2 = match mbh {
            32.. => 3,
            16.. => 2,
            8.. => 1,
            _ => 0,
        };
        Ok(Self {
            width,
            height,
            mbw,
            mbh,
            threads,
            speed: s.speed,
            keyint: s.keyint.max(1),
            since_key: 0,
            since_golden: 0,
            src: Picture::new(mbw * 16, mbh * 16, 0),
            pool: Vec::new(),
            slots: [NONE; 3],
            probs: Probs::default(),
            est: [63, 128, 128, 128],
            mbs: vec![Mb::default(); mbw * mbh],
            rc: Rc::new(s.rate, fps, s.keyint, (width * height) as f64, AC_Q.iter().map(|&q| q as f64).collect()),
            level: 0,
            parts_log2,
        })
    }

    /// Encodes one NV12 frame; `key` forces a key frame.
    pub fn encode(&mut self, y: &[u8], y_stride: usize, uv: &[u8], uv_stride: usize, key: bool) -> Frame {
        self.load(y, y_stride, uv, uv_stride);
        let key = key || self.slots[LAST] == NONE || self.since_key >= self.keyint;
        let refresh = Refresh { golden: !key && self.since_golden >= GOLDEN_INTERVAL, golden_to_alt: true };
        let boost = |q: u8| if refresh.golden { q - q / 5 } else { q };
        let mut q = boost(self.rc.pick(key));
        let mut coded = self.encode_frame(key, q, refresh);
        if key && self.rc.retry(q, coded.data.len() as f64 * 8.0) {
            let again = self.rc.pick(key);
            if again != q {
                q = again;
                coded = self.encode_frame(key, q, refresh);
            }
        }
        self.rc.update(key, q, coded.data.len() as f64 * 8.0);
        self.finish(key, refresh, &coded);
        self.since_key = if key { 1 } else { self.since_key + 1 };
        self.since_golden = if key || refresh.golden { 1 } else { self.since_golden + 1 };
        Frame { data: coded.data, key }
    }

    /// Copies the frame in and repeats its edges to whole macroblocks.
    fn load(&mut self, y: &[u8], y_stride: usize, uv: &[u8], uv_stride: usize) {
        let (w, h) = (self.width, self.height);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let [py, pu, pv] = &mut self.src.planes;
        for r in 0..h {
            let at = py.at(0, r as isize);
            py.data[at..at + w].copy_from_slice(&y[r * y_stride..r * y_stride + w]);
        }
        for r in 0..ch {
            let line = &uv[r * uv_stride..r * uv_stride + cw * 2];
            let (au, av) = (pu.at(0, r as isize), pv.at(0, r as isize));
            for x in 0..cw {
                pu.data[au + x] = line[2 * x];
                pv.data[av + x] = line[2 * x + 1];
            }
        }
        py.extend(w, h);
        pu.extend(cw, ch);
        pv.extend(cw, ch);
    }

    /// A picture no reference holds.
    fn spare(&mut self) -> usize {
        if let Some(i) = (0..self.pool.len()).find(|i| !self.slots.contains(i)) {
            return i;
        }
        let (w, h) = (self.mbw * 16, self.mbh * 16);
        let pic = Picture::new(w, h, BORDER);
        let half = [pic.planes[0].clone(), pic.planes[0].clone(), pic.planes[0].clone()];
        self.pool.push(Reference { pic, half });
        self.pool.len() - 1
    }

    fn encode_frame(&mut self, key: bool, q: u8, refresh: Refresh) -> Coded {
        let cur = self.spare();
        let base = if key { Probs::default() } else { self.probs.clone() };
        let est = if key { [63, 128, 128, 128] } else { self.est };
        let estimates = Estimates {
            ymode: &base.ymode,
            uvmode: &base.uvmode,
            mv: &base.mv,
            intra: est[0],
            last: est[1],
            golden: est[2],
            skip: est[3],
        };
        let modes = ModeCosts::new(&estimates);
        let token_costs = TokenCosts::new(&base.coeff, &bit_costs());
        let qi = q.min(127) as usize;
        let (dc, ac) = (DC_Q[qi] as u32, AC_Q[qi] as u32);
        let round = if key { (112, 88) } else { (96, 80) };
        let quants = Quants {
            y: Quant::with_rounding(dc, ac, round.0, round.1),
            y2: Quant::with_rounding(dc * 2, (ac * 155 / 100).max(8), round.0, round.1),
            uv: Quant::with_rounding(dc.min(132), ac, round.0, round.1),
        };
        let lam = |k: f64| ((k * (ac * ac) as f64 * D_SCALE as f64 / 256.0).round() as u64).max(1);
        let (lam_y, lam_uv) = if key { (lam(0.025), lam(0.015)) } else { (lam(0.032), lam(0.02)) };
        let sad_per_bit = ((lam_y as f64 / D_SCALE as f64 * 256.0).sqrt() * 256.0) as u32;
        let (mbw, mbh) = (self.mbw, self.mbh);
        let mut idx: [Option<usize>; 3] = [None; 3];
        if !key {
            let s = self.slots;
            idx[LAST] = Some(s[LAST]);
            if s[GOLDEN] != s[LAST] {
                idx[GOLDEN] = Some(s[GOLDEN]);
            }
            if self.speed == Speed::Good && s[ALTREF] != s[LAST] && s[ALTREF] != s[GOLDEN] {
                idx[ALTREF] = Some(s[ALTREF]);
            }
        }
        let (before, rest) = self.pool.split_at_mut(cur);
        let (recon, after) = rest.split_first_mut().expect("spare picture");
        let (before, after) = (&*before, &*after);
        let refs = idx.map(|i| i.map(|i| if i < cur { &before[i] } else { &after[i - cur - 1] }));
        let rows = {
            let [r0, r1, r2] = &mut recon.pic.planes;
            // SAFETY: The wavefront gives each macroblock to one thread, which
            // writes only that macroblock's samples and record, and reads
            // those of macroblocks already finished.
            let state = unsafe {
                FrameState {
                    key,
                    src: &self.src,
                    refs,
                    recon: [SharedPlane::new(r0), SharedPlane::new(r1), SharedPlane::new(r2)],
                    mbs: Cells::new(&mut self.mbs),
                    mbw,
                    mbh,
                    modes: &modes,
                    tokens: &token_costs,
                    q: quants,
                    lam_y,
                    lam_uv,
                    sad_per_bit,
                    speed: self.speed,
                }
            };
            let state = &state;
            wavefront(self.threads, mbh, 1, |_| mbw, |j| Worker::new(state, j), |w, _, k| w.mb(k))
                .into_iter()
                .map(|w| w.levels)
                .collect::<Vec<_>>()
        };
        let mut guess = lf::guess(ac);
        if !key && self.level > 0 {
            guess = (guess + self.level) / 2;
        }
        let level = lf::pick(&self.src, &recon.pic, &self.mbs, (mbw, mbh), guess, key, self.speed, self.threads);
        lf::filter(&mut recon.pic, &self.mbs, (mbw, mbh), level, key, self.threads);
        let (w, h) = (mbw * 16, mbh * 16);
        let [py, pu, pv] = &mut recon.pic.planes;
        py.extend(w, h);
        pu.extend(w / 2, h / 2);
        pv.extend(w / 2, h / 2);
        lf::half_planes(&recon.pic.planes[0], &mut recon.half, self.threads);
        let frame = write::FrameInfo {
            key,
            width: self.width,
            height: self.height,
            mbw,
            mbh,
            qi,
            level,
            parts_log2: self.parts_log2,
            refresh,
        };
        write::frame(&frame, &self.mbs, &rows, base)
    }

    /// Keeps the probabilities and references the frame leaves.
    fn finish(&mut self, key: bool, refresh: Refresh, coded: &Coded) {
        let cur = self.spare();
        self.probs = coded.probs.clone();
        self.est = coded.sent;
        self.level = coded.level;
        if key {
            self.slots = [cur; 3];
            return;
        }
        if refresh.golden {
            if refresh.golden_to_alt {
                self.slots[ALTREF] = self.slots[GOLDEN];
            }
            self.slots[GOLDEN] = cur;
        }
        self.slots[LAST] = cur;
    }
}

#[cfg(test)]
mod tests;
