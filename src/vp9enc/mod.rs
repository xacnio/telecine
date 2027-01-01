//! A VP9 encoder after the VP9 bitstream specification: profile 0, 8-bit
//! 4:2:0. Key frames, and inter frames predicted from the previous frame with
//! quarter-sample motion vectors; square partitions from 64x64 down to 8x8;
//! transforms from 4x4 to 32x32; forward probability updates; tile columns
//! and superblock rows coded on many threads.
//!
//! The decoder's probability adaptation is turned off (parallel decoding
//! mode), so each frame's probabilities are the saved ones plus the updates
//! it carries.
//!
//! The transforms, the probability update search, the rate-distortion
//! constants and the loop filter level follow libvpx, Copyright (c) the WebM
//! Project authors, BSD-3-Clause (see NOTICE).

#![allow(clippy::needless_range_loop)] // index loops mirror the spec
mod bool;
pub(crate) mod frame;
mod header;
mod lf;
mod mvref;
mod predict;
pub(crate) mod rc;
mod search;
mod tokens;
mod write;

use crate::vp9::{probs, tables, txfm};

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::error::{Error, Result};
use crate::RateControl;
use bool::{BoolWriter, Counter};
use frame::*;
use probs::Probs;
pub(crate) use search::Speed;
use search::{FrameState, ModeCosts, Quant, Reference, Worker};
use tables::{AC_QLOOKUP, DC_QLOOKUP};
use write::{tile_bounds, FrameView, TileWriter};

/// Border around reference pictures: motion vectors reach this far out.
const BORDER: usize = 96;

/// How to encode.
pub(crate) struct Settings {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    /// Frames from one key frame to the next.
    pub keyint: u32,
    /// Rate control and the buffer it may use, in milliseconds.
    pub rate: (RateControl, u32),
    pub speed: Speed,
    /// Threads to use; 0 picks one per core.
    pub threads: usize,
}

/// One coded frame.
pub(crate) struct Frame {
    pub data: Vec<u8>,
    pub key: bool,
}

pub(crate) struct Vp9Encoder {
    width: usize,
    height: usize,
    mi_cols: usize,
    mi_rows: usize,
    sb_cols: usize,
    sb_rows: usize,
    tile_log2: usize,
    threads: usize,
    speed: Speed,
    keyint: u32,
    since_key: u32,
    src: Picture,
    recon: Picture,
    last: Option<Reference>,
    half_ready: bool,
    /// The saved frame context, and the one the frame being coded leaves.
    saved: Probs,
    next_probs: Option<Probs>,
    grid: Vec<Mi>,
    prev_grid: Option<Vec<Mi>>,
    nz: [Vec<u8>; 3],
    nz_stride: [usize; 3],
    rc: rc::Rc,
}

/// Runs `jobs` rows of work on `threads` threads in a wavefront: item `k`
/// of job `j` waits until job `j - lag_jobs` has finished `k + 2` items.
/// `run(job, item)` does one item; `items(job)` is the job's length.
pub(crate) fn wavefront<T: Send>(
    threads: usize,
    jobs: usize,
    lag_jobs: usize,
    items: impl Fn(usize) -> usize + Sync,
    start: impl Fn(usize) -> T + Sync,
    run: impl Fn(&mut T, usize, usize) + Sync,
) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let progress: Vec<AtomicUsize> = (0..jobs).map(|_| AtomicUsize::new(0)).collect();
    let mut out: Vec<Option<T>> = (0..jobs).map(|_| None).collect();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads.clamp(1, jobs.max(1)))
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let j = next.fetch_add(1, Ordering::Relaxed);
                        if j >= jobs {
                            break;
                        }
                        let mut state = start(j);
                        let n = items(j);
                        for k in 0..n {
                            if j >= lag_jobs {
                                let before = j - lag_jobs;
                                let need = (k + 2).min(items(before));
                                let mut spins = 0u32;
                                while progress[before].load(Ordering::Acquire) < need {
                                    spins += 1;
                                    if spins < 64 {
                                        std::hint::spin_loop();
                                    } else {
                                        std::thread::yield_now();
                                    }
                                }
                            }
                            run(&mut state, j, k);
                            progress[j].store(k + 1, Ordering::Release);
                        }
                        done.push((j, state));
                    }
                    done
                })
            })
            .collect();
        for h in handles {
            for (j, state) in h.join().expect("encoder thread") {
                out[j] = Some(state);
            }
        }
    });
    out.into_iter().map(|s| s.expect("every job ran")).collect()
}

/// The loop filter level for a quantizer.
fn filter_level(q: u8, key: bool) -> u8 {
    let ac = AC_QLOOKUP[q as usize];
    let guess = (ac * 20723 + 1015158 + (1 << 17)) >> 18;
    (guess - if key { 4 } else { 0 }).clamp(0, 63) as u8
}

impl Vp9Encoder {
    pub fn new(s: Settings) -> Result<Self> {
        if s.width == 0 || s.height == 0 || s.width > 16384 || s.height > 16384 {
            return Err(Error::Unsupported(format!("VP9 can't encode {}x{} here", s.width, s.height)));
        }
        let (width, height) = (s.width as usize, s.height as usize);
        let (mi_cols, mi_rows) = (width.div_ceil(8), height.div_ceil(8));
        let (sb_cols, sb_rows) = (mi_cols.div_ceil(8), mi_rows.div_ceil(8));
        let (aw, ah) = (sb_cols * 64, sb_rows * 64);
        let threads = if s.threads == 0 {
            std::thread::available_parallelism().map_or(4, |n| n.get())
        } else {
            s.threads
        };
        let (min_log2, max_log2) = header::tile_log2_bounds(sb_cols);
        let want = threads.next_power_of_two().trailing_zeros() as usize;
        let tile_log2 = want.min(max_log2).max(min_log2);
        let nz_stride = [aw / 4, aw / 8, aw / 8];
        let fps = if s.fps > 0.0 { s.fps } else { 30.0 };
        Ok(Self {
            width,
            height,
            mi_cols,
            mi_rows,
            sb_cols,
            sb_rows,
            tile_log2,
            threads,
            speed: s.speed,
            keyint: s.keyint.max(1),
            since_key: 0,
            src: Picture::new(aw, ah, 0),
            recon: Picture::new(aw, ah, BORDER),
            last: None,
            half_ready: false,
            saved: Probs::default(),
            next_probs: None,
            grid: vec![Mi::default(); mi_cols * mi_rows],
            prev_grid: None,
            nz: [vec![0; nz_stride[0] * ah / 4], vec![0; nz_stride[1] * ah / 8], vec![0; nz_stride[2] * ah / 8]],
            nz_stride,
            rc: {
                let steps = AC_QLOOKUP.iter().map(|&q| q as f64).collect();
                rc::Rc::new(s.rate, fps, s.keyint, (width * height) as f64, steps)
            },
        })
    }

    /// Encodes one NV12 frame; `key` forces a key frame.
    pub fn encode(&mut self, y: &[u8], y_stride: usize, uv: &[u8], uv_stride: usize, key: bool) -> Frame {
        self.load(y, y_stride, uv, uv_stride);
        let key = key || self.last.is_none() || self.since_key >= self.keyint;
        let mut q = self.rc.pick(key);
        let mut data = self.encode_frame(key, q);
        if key && self.rc.retry(q, data.len() as f64 * 8.0) {
            let again = self.rc.pick(key);
            if again != q {
                q = again;
                data = self.encode_frame(key, q);
            }
        }
        self.rc.update(key, q, data.len() as f64 * 8.0);
        self.finish_frame(key, q);
        self.since_key = if key { 1 } else { self.since_key + 1 };
        Frame { data, key }
    }

    /// Copies the frame in and repeats its edges over the padding.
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

    fn encode_frame(&mut self, key: bool, q: u8) -> Vec<u8> {
        let probs = if key { Probs::default() } else { self.saved.clone() };
        let modes = ModeCosts::new(&probs, key);
        let token_costs = tokens::Costs::new(&probs);
        let (dc, ac) = (DC_QLOOKUP[q as usize] as i64, AC_QLOOKUP[q as usize] as i64);
        let mult = if key { 4.35 } else { 4.15 } + 0.001 * q as f64;
        let rdmult = ((dc * dc) as f64 * mult) as i64;
        let sad_per_bit = (0.0418 * ac as f64 / 4.0 + 2.4107) as u32;
        let tiles = 1usize << self.tile_log2;
        let (mi_rows, mi_cols, log2) = (self.mi_rows, self.mi_cols, self.tile_log2);
        if !key && !self.half_ready {
            if let Some(last) = &mut self.last {
                predict::half_planes(&last.pic.planes[0], &mut last.half, self.threads);
            }
            self.half_ready = true;
        }
        let prev = if key { None } else { self.prev_grid.as_deref() };
        let levels = {
            let [r0, r1, r2] = &mut self.recon.planes;
            let [n0, n1, n2] = &mut self.nz;
            // SAFETY: The wavefront below gives each superblock to one thread,
            // which writes only that superblock's samples, mode info and
            // flags, and reads those of superblocks already finished.
            let state = unsafe {
                FrameState {
                    key,
                    src: &self.src,
                    last: if key { None } else { self.last.as_ref() },
                    recon: [SharedPlane::new(r0), SharedPlane::new(r1), SharedPlane::new(r2)],
                    grid: Cells::new(&mut self.grid),
                    nz: [Cells::new(n0), Cells::new(n1), Cells::new(n2)],
                    nz_stride: self.nz_stride,
                    prev,
                    mi_rows,
                    mi_cols,
                    modes: &modes,
                    tokens: &token_costs,
                    q: Quant { y: [dc as i32, ac as i32], uv: [dc as i32, ac as i32] },
                    rdmult,
                    sad_per_bit,
                    speed: self.speed,
                }
            };
            let state = &state;
            let sbs = |j: usize| {
                let (cs, ce) = tile_bounds(j % tiles, log2, mi_cols);
                (ce - cs).div_ceil(8)
            };
            wavefront(
                self.threads,
                tiles * self.sb_rows,
                tiles,
                sbs,
                |j| {
                    let (cs, ce) = tile_bounds(j % tiles, log2, mi_cols);
                    Worker::new(state, cs, ce)
                },
                |w, j, k| w.superblock((j / tiles) * 8, w.col_start() + k * 8),
            )
            .into_iter()
            .map(|w| w.levels)
            .collect::<Vec<_>>()
        };
        let sb_rows = self.sb_rows;
        let view = FrameView { key, probs: &probs, grid: &self.grid, prev, mi_rows, mi_cols };
        // Count what each tile codes, to pick the probability updates.
        let counts = std::thread::scope(|s| {
            let handles: Vec<_> = (0..tiles)
                .map(|t| {
                    let (view, levels) = (&view, &levels);
                    s.spawn(move || {
                        let mut counter = Counter::new(probs::LEN);
                        let (cs, ce) = tile_bounds(t, log2, mi_cols);
                        let mut tw = TileWriter::new(&mut counter, view, cs, ce);
                        for row in 0..sb_rows {
                            tw.sb_row(row, &levels[row * tiles + t]);
                        }
                        counter.counts
                    })
                })
                .collect();
            let mut total = vec![[0u32; 2]; probs::LEN];
            for h in handles {
                for (t, c) in total.iter_mut().zip(h.join().expect("counting thread")) {
                    t[0] += c[0];
                    t[1] += c[1];
                }
            }
            total
        });
        let (compressed, new_probs) = header::compressed(key, &counts, &probs);
        let view = FrameView { key, probs: &new_probs, grid: &self.grid, prev, mi_rows, mi_cols };
        let tile_data: Vec<Vec<u8>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..tiles)
                .map(|t| {
                    let (view, levels) = (&view, &levels);
                    s.spawn(move || {
                        let mut w = BoolWriter::new();
                        let (cs, ce) = tile_bounds(t, log2, mi_cols);
                        let mut tw = TileWriter::new(&mut w, view, cs, ce);
                        for row in 0..sb_rows {
                            tw.sb_row(row, &levels[row * tiles + t]);
                        }
                        w.finish()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("tile thread")).collect()
        });
        self.next_probs = Some(new_probs);
        let h = header::Header {
            key,
            width: self.width as u32,
            height: self.height as u32,
            refresh: if key { 0xff } else { 1 },
            refs: [0, 1, 2],
            qindex: q,
            filter_level: filter_level(q, key),
            tile_cols_log2: self.tile_log2,
            sb_cols: self.sb_cols,
        };
        let mut out = header::uncompressed(&h, compressed.len());
        out.extend_from_slice(&compressed);
        for (i, t) in tile_data.iter().enumerate() {
            if i + 1 < tile_data.len() {
                out.extend_from_slice(&(t.len() as u32).to_be_bytes());
            }
            out.extend_from_slice(t);
        }
        out
    }

    /// Filters the reconstruction and keeps it as the next reference.
    fn finish_frame(&mut self, key: bool, q: u8) {
        let level = filter_level(q, key);
        if level > 0 {
            let [r0, r1, r2] = &mut self.recon.planes;
            // SAFETY: The wavefront keeps two superblocks between the rows,
            // so no two threads touch the same samples at once.
            let planes = unsafe { [SharedPlane::new(r0), SharedPlane::new(r1), SharedPlane::new(r2)] };
            let (grid, dims, sb_cols) = (&self.grid, (self.mi_rows, self.mi_cols), self.sb_cols);
            wavefront(
                self.threads,
                self.sb_rows,
                1,
                |_| sb_cols,
                |_| (),
                |_, row, k| lf::filter_sb(&planes, grid, dims, level, row * 8, k * 8),
            );
        }
        let (w, h) = (self.width, self.height);
        let [py, pu, pv] = &mut self.recon.planes;
        py.extend(w, h);
        pu.extend(w.div_ceil(2), h.div_ceil(2));
        pv.extend(w.div_ceil(2), h.div_ceil(2));
        let spare = match self.last.take() {
            Some(old) => {
                let pic = std::mem::replace(&mut self.recon, old.pic);
                Reference { pic, half: old.half }
            }
            None => {
                let pic = self.recon.clone();
                let half = [pic.planes[0].clone(), pic.planes[0].clone(), pic.planes[0].clone()];
                Reference { pic, half }
            }
        };
        self.last = Some(spare);
        self.half_ready = false;
        if let Some(p) = self.next_probs.take() {
            self.saved = p;
        }
        match &mut self.prev_grid {
            Some(prev) => prev.copy_from_slice(&self.grid),
            None => self.prev_grid = Some(self.grid.clone()),
        }
    }
}

#[cfg(test)]
mod tests;
