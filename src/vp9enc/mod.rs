//! A VP9 encoder after the VP9 bitstream specification: profile 0, 8-bit
//! 4:2:0. Key frames, and inter frames predicted from the previous frame with
//! quarter-sample motion vectors; at the slower speed also from golden
//! frames and from hidden alternate reference frames coded ahead out of a
//! lookahead, in superframes. Partitions from 64x64 down to 8x8, square
//! only at realtime speed; transforms from 4x4 to 32x32, lossless 4x4 Walsh-Hadamard at quantizer
//! index 0; forward probability updates; tile columns and superblock rows
//! coded on many threads.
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

use std::collections::VecDeque;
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
    /// Frames waiting to be coded, and pictures to load the next ones into.
    queue: VecDeque<Source>,
    free: Vec<Picture>,
    /// Frames the lookahead holds back.
    depth: usize,
    /// Shown frames left in the current group, and whether an alternate
    /// reference frame was coded for it.
    group_left: usize,
    group_arf: bool,
    /// The frame being coded.
    recon: Reference,
    /// Reference pictures, and which of them LAST, GOLDEN and ALTREF are;
    /// none before the first key frame.
    pool: Vec<Reference>,
    slots: Option<[usize; 3]>,
    /// The saved frame context, and the one the frame being coded leaves.
    saved: Probs,
    next_probs: Option<Probs>,
    grid: Vec<Mi>,
    prev_grid: Option<Vec<Mi>>,
    /// Whether the frame before was shown: its vectors predict only then.
    last_shown: bool,
    /// Bits of the last inter frame shown.
    last_bits: f64,
    nz: [Vec<u8>; 3],
    nz_stride: [usize; 3],
    rc: rc::Rc,
}

/// A frame waiting in the lookahead, and whether it was asked to be a key frame.
struct Source {
    pic: Picture,
    key: bool,
}

/// How one frame is coded.
#[derive(Clone, Copy)]
struct Plan {
    key: bool,
    show: bool,
    /// Slots it is stored in: bit 0 LAST, 1 GOLDEN, 2 ALTREF.
    refresh: u8,
}

/// Frames from one golden frame to the next at the slower speed, the last
/// of them predicted from an alternate reference frame coded ahead.
const GROUP: usize = 16;

/// Frames a group needs before an alternate reference pays for itself.
const MIN_ARF_GROUP: usize = 4;

/// Whether `b` is close enough to `a` for one to predict the other well:
/// the motion search error of a sample of luma blocks against their texture.
fn similar(a: &Picture, b: &Picture, width: usize, height: usize) -> bool {
    let (ya, yb) = (&a.planes[0], &b.planes[0]);
    let sad = |x: usize, y: usize, dx: isize, dy: isize| -> u32 {
        let pa = ya.at(x as isize, y as isize);
        let xb = (x as isize + dx).clamp(0, (width - 16) as isize);
        let pb = yb.at(xb, (y as isize + dy).clamp(0, (height - 16) as isize));
        predict::sad(&ya.data[pa..], ya.stride, &yb.data[pb..], yb.stride, 16, 16)
    };
    if width < 64 || height < 64 {
        return true;
    }
    let (mut inter, mut texture) = (0u64, 0u64);
    for y in (16..height - 32).step_by(64) {
        for x in (16..width - 32).step_by(64) {
            let at = ya.at(x as isize, y as isize);
            let rows = (0..16).map(|r| &ya.data[at + r * ya.stride..at + r * ya.stride + 16]);
            let mean = (rows.clone().flatten().map(|&v| v as u32).sum::<u32>() / 256) as u8;
            texture += rows.flatten().map(|v| v.abs_diff(mean) as u64).sum::<u64>();
            let (mut best, mut at) = (sad(x, y, 0, 0), (0isize, 0isize));
            for step in [16isize, 8, 4, 2, 1] {
                let centre = at;
                for (dx, dy) in [(0, -1), (-1, 0), (1, 0), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)] {
                    let s = sad(x, y, centre.0 + dx * step, centre.1 + dy * step);
                    if s < best {
                        (best, at) = (s, (centre.0 + dx * step, centre.1 + dy * step));
                    }
                }
            }
            inter += best as u64;
        }
    }
    inter * 2 < texture
}

/// Packs frames into a superframe; a lone frame whose last byte looks like
/// an index gets one too.
fn superframe(frames: &[Vec<u8>]) -> Vec<u8> {
    let mut out: Vec<u8> = frames.concat();
    if frames.len() == 1 && out.last().is_none_or(|&b| b & 0xe0 != 0xc0) {
        return out;
    }
    let bytes = 4;
    let marker = 0xc0 | ((bytes - 1) << 3) as u8 | (frames.len() - 1) as u8;
    out.push(marker);
    for f in frames {
        out.extend_from_slice(&(f.len() as u32).to_le_bytes()[..bytes]);
    }
    out.push(marker);
    out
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

/// The loop filter level for a quantizer; none for lossless frames.
fn filter_level(q: u8, key: bool) -> u8 {
    if q == 0 {
        return 0;
    }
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
            queue: VecDeque::new(),
            free: Vec::new(),
            depth: if s.speed == Speed::Good { GROUP - 1 } else { 0 },
            group_left: 0,
            group_arf: false,
            recon: Reference::new(Picture::new(aw, ah, BORDER)),
            pool: Vec::new(),
            slots: None,
            saved: Probs::default(),
            next_probs: None,
            grid: vec![Mi::default(); mi_cols * mi_rows],
            prev_grid: None,
            last_shown: false,
            last_bits: 0.0,
            nz: [vec![0; nz_stride[0] * ah / 4], vec![0; nz_stride[1] * ah / 8], vec![0; nz_stride[2] * ah / 8]],
            nz_stride,
            rc: {
                let steps = AC_QLOOKUP.iter().map(|&q| q as f64).collect();
                rc::Rc::new(s.rate, fps, s.keyint, (width * height) as f64, steps)
            },
        })
    }

    /// Takes one NV12 frame; `key` forces a key frame. Gives back the next
    /// coded frame once the lookahead is full, in the order they came.
    pub fn encode(&mut self, y: &[u8], y_stride: usize, uv: &[u8], uv_stride: usize, key: bool) -> Option<Frame> {
        let mut pic = self.free.pop().unwrap_or_else(|| Picture::new(self.sb_cols * 64, self.sb_rows * 64, 0));
        self.load(&mut pic, y, y_stride, uv, uv_stride);
        self.queue.push_back(Source { pic, key });
        (self.queue.len() > self.depth).then(|| self.next())
    }

    /// The next frame the lookahead still holds, after the input ended.
    pub fn flush(&mut self) -> Option<Frame> {
        (!self.queue.is_empty()).then(|| self.next())
    }

    /// Codes the oldest frame of the lookahead, with the alternate reference
    /// frame of its group ahead of it when it starts one.
    fn next(&mut self) -> Frame {
        let Source { pic, key } = self.queue.pop_front().expect("a frame waiting");
        let key = key || self.slots.is_none() || self.since_key >= self.keyint;
        let mut frames = Vec::with_capacity(2);
        if key {
            (self.group_left, self.group_arf) = (0, false);
        } else if self.group_left == 0 {
            let mut len = self.group_len();
            self.group_arf = false;
            // The alternate reference stands for the group's last frame: worth
            // it only while that is still much like the frame now.
            let full = len;
            while self.depth > 0 && len >= MIN_ARF_GROUP {
                if similar(&pic, &self.queue[len - 2].pic, self.width, self.height) {
                    self.group_arf = true;
                    break;
                }
                len /= 2;
            }
            if self.group_arf {
                let src = self.queue[len - 2].pic.clone();
                let q = self.rc.pick(false);
                let q = q - q / 4;
                let undo = (self.slots, self.saved.clone(), self.prev_grid.clone(), self.last_shown);
                let (data, at) = self.code_at(&src, Plan { key: false, show: false, refresh: 4 }, q);
                // One that costs more than half the group's frames would is dropped.
                let bits = data.len() as f64 * 8.0;
                if bits > self.rc.frame_bits().max(self.last_bits) * len as f64 / 2.0 {
                    std::mem::swap(&mut self.recon, &mut self.pool[at]);
                    (self.slots, self.saved, self.prev_grid, self.last_shown) = undo;
                    self.group_arf = false;
                } else {
                    self.rc.spend(bits, len);
                    frames.push(data);
                }
            }
            self.group_left = if self.group_arf { len } else { full.min(GROUP / 2) };
        }
        // The last frame of a group is the golden frame of the next.
        let golden = !key && self.group_arf && self.group_left == 1;
        let plan = Plan { key, show: true, refresh: if key { 0xff } else if golden { 3 } else { 1 } };
        let mut q = self.rc.pick(key);
        let mut data = self.code_checked(&pic, plan, &mut q);
        self.rc.update(key, q, data.len() as f64 * 8.0);
        if !key {
            self.last_bits = data.len() as f64 * 8.0;
        }
        self.group_left = self.group_left.saturating_sub(1);
        self.since_key = if key { 1 } else { self.since_key + 1 };
        self.free.push(pic);
        if frames.is_empty() && data.last().is_none_or(|&b| b & 0xe0 != 0xc0) {
            return Frame { data, key };
        }
        frames.push(std::mem::take(&mut data));
        Frame { data: superframe(&frames), key }
    }

    /// Shown frames in the group starting now: up to the next key frame.
    fn group_len(&self) -> usize {
        let to_key = (self.keyint - self.since_key.min(self.keyint)) as usize;
        let forced = self.queue.iter().position(|s| s.key).map_or(usize::MAX, |i| i + 1);
        GROUP.min(1 + self.queue.len()).min(to_key).min(forced).max(1)
    }

    /// Codes a frame, a key frame again at a better quantizer when it missed
    /// its size by far.
    fn code_checked(&mut self, src: &Picture, plan: Plan, q: &mut u8) -> Vec<u8> {
        if !plan.key {
            return self.code(src, plan, *q);
        }
        let data = self.encode_frame(src, plan, *q);
        if self.rc.retry(*q, data.len() as f64 * 8.0) {
            let again = self.rc.pick(true);
            if again != *q {
                *q = again;
                let data = self.encode_frame(src, plan, *q);
                self.finish_frame(plan, *q);
                return data;
            }
        }
        self.finish_frame(plan, *q);
        data
    }

    fn code(&mut self, src: &Picture, plan: Plan, q: u8) -> Vec<u8> {
        self.code_at(src, plan, q).0
    }

    /// Codes a frame; also gives where in the pool it went.
    fn code_at(&mut self, src: &Picture, plan: Plan, q: u8) -> (Vec<u8>, usize) {
        let data = self.encode_frame(src, plan, q);
        (data, self.finish_frame(plan, q))
    }

    /// Copies the frame in and repeats its edges over the padding.
    fn load(&self, pic: &mut Picture, y: &[u8], y_stride: usize, uv: &[u8], uv_stride: usize) {
        let (w, h) = (self.width, self.height);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let [py, pu, pv] = &mut pic.planes;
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

    /// The references a frame predicts from: LAST, and at the slower speed
    /// GOLDEN and ALTREF where they hold other pictures.
    fn references(&self, key: bool) -> [Option<usize>; 3] {
        let Some(slots) = self.slots.filter(|_| !key) else { return [None; 3] };
        let mut out = [Some(slots[0]), None, None];
        if self.speed == Speed::Good {
            for i in 1..3 {
                if !slots[..i].contains(&slots[i]) {
                    out[i] = Some(slots[i]);
                }
            }
        }
        out
    }

    fn encode_frame(&mut self, src: &Picture, plan: Plan, q: u8) -> Vec<u8> {
        let key = plan.key;
        let probs = if key { Probs::default() } else { self.saved.clone() };
        let modes = ModeCosts::new(&probs, key);
        let token_costs = tokens::Costs::new(&probs);
        let (dc, ac) = (DC_QLOOKUP[q as usize] as i64, AC_QLOOKUP[q as usize] as i64);
        let mult = if key { 4.35 } else { 4.15 } + 0.001 * q as f64;
        let rdmult = ((dc * dc) as f64 * mult) as i64;
        let sad_per_bit = (0.0418 * ac as f64 / 4.0 + 2.4107) as u32;
        let tiles = 1usize << self.tile_log2;
        let (mi_rows, mi_cols, log2) = (self.mi_rows, self.mi_cols, self.tile_log2);
        let refs = self.references(key);
        for &i in refs.iter().flatten() {
            let r = &mut self.pool[i];
            if !r.half_ready {
                predict::half_planes(&r.pic.planes[0], &mut r.half, self.threads);
                r.half_ready = true;
            }
        }
        let prev = if key || !self.last_shown { None } else { self.prev_grid.as_deref() };
        let lossless = q == 0;
        let levels = {
            let [r0, r1, r2] = &mut self.recon.pic.planes;
            let [n0, n1, n2] = &mut self.nz;
            // SAFETY: The wavefront below gives each superblock to one thread,
            // which writes only that superblock's samples, mode info and
            // flags, and reads those of superblocks already finished.
            let state = unsafe {
                FrameState {
                    key,
                    src,
                    refs: refs.map(|i| i.map(|i| &self.pool[i])),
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
                    lossless,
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
        let view = FrameView { key, probs: &probs, grid: &self.grid, prev, mi_rows, mi_cols, lossless };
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
        let (compressed, new_probs) = header::compressed(key, lossless, &counts, &probs);
        let view = FrameView { key, probs: &new_probs, grid: &self.grid, prev, mi_rows, mi_cols, lossless };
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
            show: plan.show,
            width: self.width as u32,
            height: self.height as u32,
            refresh: plan.refresh,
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

    /// Filters the reconstruction and keeps it in the slots it refreshes;
    /// gives its place in the pool.
    fn finish_frame(&mut self, plan: Plan, q: u8) -> usize {
        let level = filter_level(q, plan.key);
        if level > 0 {
            let [r0, r1, r2] = &mut self.recon.pic.planes;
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
        let [py, pu, pv] = &mut self.recon.pic.planes;
        py.extend(w, h);
        pu.extend(w.div_ceil(2), h.div_ceil(2));
        pv.extend(w.div_ceil(2), h.div_ceil(2));
        // Store it where no slot left holds a picture, and code the next
        // frame into what was there.
        let mut slots = self.slots.unwrap_or_default();
        let kept: Vec<usize> = (0..3).filter(|&i| self.slots.is_some() && plan.refresh & (1 << i) == 0).collect();
        let free = (0..self.pool.len()).find(|i| !kept.iter().any(|&k| slots[k] == *i));
        let at = free.unwrap_or_else(|| {
            self.pool.push(Reference::new(self.recon.pic.clone()));
            self.pool.len() - 1
        });
        std::mem::swap(&mut self.recon, &mut self.pool[at]);
        self.pool[at].half_ready = false;
        for (i, slot) in slots.iter_mut().enumerate() {
            if plan.refresh & (1 << i) != 0 {
                *slot = at;
            }
        }
        self.slots = Some(slots);
        if let Some(p) = self.next_probs.take() {
            self.saved = p;
        }
        match &mut self.prev_grid {
            Some(prev) => prev.copy_from_slice(&self.grid),
            None => self.prev_grid = Some(self.grid.clone()),
        }
        self.last_shown = plan.show;
        at
    }
}

#[cfg(test)]
mod tests;
