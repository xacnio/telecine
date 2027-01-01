//! A frame's macroblocks, row by row, on several threads when there are
//! some to spare.
//!
//! Rows are parsed in order: modes from the first partition, then tokens.
//! Rows of different token partitions parse side by side, each a
//! macroblock behind the row above for the token contexts; with one
//! partition a single thread parses while others build the rows it parsed.
//! A parsed row is predicted and reconstructed two macroblocks behind the
//! row above, and loop filtered a few macroblocks behind that.
//!
//! Intra prediction reads the row above as it was before the loop filter
//! (RFC 6386 section 15), so each row keeps its unfiltered bottom pixels
//! apart for the row below. The filter of a row changes the bottom pixel
//! rows of the row above: a row hands those over piece by piece once its
//! own filter is past them, and they go back into the picture when the row
//! below is done.

use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

use crate::webp::vp8::bool_coder::BoolDecoder;
use crate::webp::vp8::decoder::{BORDER, Header, Picture, Probs, Quant, Segmentation};
use crate::webp::vp8::filter::{self, Above, Edges, Limits};
use crate::webp::vp8::inter::{self, Bounds, MbInfo, Mv, RefPlane};
use crate::webp::vp8::predict::*;
use crate::webp::vp8::tables::{KF_BMODE_PROBS, ZIGZAG};
use crate::webp::vp8::tokens::{CAT_BASE, CAT_PROBS};
use crate::webp::vp8::transform::{dc_add_in_place, idct_add_in_place, iwht};
use crate::webp::vp8::trees::*;

/// What every row of a frame reads.
pub(super) struct Frame<'a> {
    pub h: &'a Header,
    pub quant: &'a [Quant; 4],
    pub probs: &'a Probs,
    pub seg: Segmentation,
    pub mbw: usize,
    pub mbh: usize,
    /// The references' planes, by reference.
    pub planes: [Option<[RefPlane<'a>; 3]>; 3],
    /// Filter levels by segment, reference and mode class, and their thresholds.
    pub levels: [[[u8; 4]; 4]; 4],
    pub limits: [Limits; 64],
}

/// A macroblock's coefficients, block by block (16 luma, 4 U, 4 V, then the
/// second order block), and how far each block's tokens went.
#[derive(Clone, Copy)]
struct Coeffs {
    c: [[i16; 16]; 25],
    eob: [u8; 25],
}

/// What parsing leaves of a macroblock for reconstruction.
#[derive(Clone, Copy)]
pub(super) struct Mb {
    co: Coeffs,
    mvs: [Mv; 16],
    bmodes: [u8; 16],
    ymode: u8,
    uvmode: u8,
    ref_frame: u8,
    split: u8,
    segment: u8,
    skip: bool,
    /// Some block has coefficients.
    any: bool,
}

impl Default for Mb {
    fn default() -> Self {
        Self {
            co: Coeffs { c: [[0; 16]; 25], eob: [0; 25] },
            mvs: [Mv::ZERO; 16],
            bmodes: [B_DC_PRED; 16],
            ymode: DC_PRED,
            uvmode: DC_PRED,
            ref_frame: 0,
            split: 0,
            segment: 0,
            skip: false,
            any: false,
        }
    }
}

/// What the rows of a frame share, kept from frame to frame. Rows in
/// flight take turns in `slots` of them, row `my` in slot `my % slots`.
#[derive(Default)]
pub(super) struct Rows {
    mbw: usize,
    mbh: usize,
    /// Parsed rows waiting for reconstruction; their coefficients are zero
    /// between frames.
    slots: Vec<Box<[Mb]>>,
    /// By slot: the bottom pixel row of a row before the loop filter, for
    /// the one below: luma, U, V.
    edge: [Vec<AtomicU64>; 3],
    /// By slot: the bottom four pixel rows of a row, by macroblock, while
    /// the filter of the row below works on them.
    seam: Vec<AtomicU64>,
    /// The non-zero flags of the last parsed row, by macroblock column.
    nz: Vec<AtomicU16>,
    /// By row: macroblocks parsed, reconstructed, and whose bottom rows
    /// went to `seam`.
    parsed: Vec<AtomicUsize>,
    built: Vec<AtomicUsize>,
    filtered: Vec<AtomicUsize>,
}

fn atomics<T: Default>(n: usize) -> Vec<T> {
    (0..n).map(|_| T::default()).collect()
}

impl Rows {
    fn prepare(&mut self, mbw: usize, mbh: usize, slots: usize) {
        if (self.mbw, self.mbh, self.slots.len()) != (mbw, mbh, slots) {
            if self.mbw != mbw {
                self.slots.clear();
            }
            self.slots.resize_with(slots, || vec![Mb::default(); mbw].into_boxed_slice());
            *self = Self {
                mbw,
                mbh,
                slots: std::mem::take(&mut self.slots),
                edge: [atomics(slots * 2 * mbw), atomics(slots * mbw), atomics(slots * mbw)],
                seam: atomics(slots * mbw * SEAM),
                nz: atomics(mbw),
                parsed: atomics(mbh),
                built: atomics(mbh),
                filtered: atomics(mbh),
            };
        }
        for n in &self.nz {
            n.store(0, Ordering::Relaxed);
        }
        for p in self.parsed.iter().chain(&self.built).chain(&self.filtered) {
            p.store(0, Ordering::Relaxed);
        }
    }
}

/// Rows of the picture over the whole stride: one row of macroblocks, or
/// all of them for a single thread, with where the row at work starts.
struct Strip<'p> {
    y: &'p mut [u8],
    u: &'p mut [u8],
    v: &'p mut [u8],
    y0: usize,
    c0: usize,
}

/// The first partition's decoder where the next row's modes start, and the
/// mode contexts.
struct Modes<'a, 's> {
    d: BoolDecoder<'a>,
    above: Vec<MbInfo>,
    row: Vec<MbInfo>,
    segments: &'s mut [u8],
}

#[derive(Clone, Copy)]
enum Job {
    Parse(usize),
    Build(usize),
}

/// Which rows are parsed and built. A row parses once its slot is free, the
/// row that had it built and the row below that done with its seam, and
/// builds once parsed; so a job only ever waits on jobs that started before
/// it, and any one thread can finish the frame.
struct Sched {
    next_parse: usize,
    next_build: usize,
    /// Rows parsing now, and how many may at once.
    parsing: usize,
    lanes: usize,
    parsed: Vec<bool>,
    built: Vec<bool>,
}

impl Sched {
    fn claim(&mut self, slots: usize) -> Option<Job> {
        let (p, b, mbh) = (self.next_parse, self.next_build, self.parsed.len());
        // Row `p - k` built, or there is none.
        let built = |k: usize| p < k || self.built[p - k];
        if p < mbh && self.parsing < self.lanes && built(slots) && built(slots - 1) {
            self.next_parse += 1;
            self.parsing += 1;
            return Some(Job::Parse(p));
        }
        if b < mbh && self.parsed[b] {
            self.next_build += 1;
            return Some(Job::Build(b));
        }
        None
    }
}

/// Lets threads wait for each other's progress: a short spin, then sleep.
#[derive(Default)]
struct Waker {
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Waker {
    /// Waits until `ready`, or until decoding stops; returns whether ready.
    fn wait(&self, stop: &AtomicBool, ready: impl Fn() -> bool) -> bool {
        for i in 0..300 {
            if ready() {
                return true;
            }
            if stop.load(Ordering::Relaxed) {
                return false;
            }
            if i < 100 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        let mut guard = lock(&self.lock);
        self.sleepers.fetch_add(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        let ready = loop {
            if ready() {
                break true;
            }
            if stop.load(Ordering::SeqCst) {
                break false;
            }
            guard = self.cv.wait_timeout(guard, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner()).0;
        };
        self.sleepers.fetch_sub(1, Ordering::SeqCst);
        ready
    }

    /// Wakes the sleepers after progress was stored with `SeqCst`.
    fn notify(&self) {
        if self.sleepers.load(Ordering::SeqCst) > 0 {
            drop(lock(&self.lock));
            self.cv.notify_all();
        }
    }
}

struct Shared<'f, 'a, 's> {
    f: &'f Frame<'a>,
    rows: &'f RowsView<'f>,
    slots: Vec<Mutex<&'f mut [Mb]>>,
    strips: Vec<Mutex<Strip<'f>>>,
    modes: Mutex<Modes<'a, 's>>,
    modes_done: AtomicUsize,
    parts: Vec<Mutex<BoolDecoder<'a>>>,
    sched: Mutex<Sched>,
    sched_cv: Condvar,
    wake: Waker,
    stop: AtomicBool,
    error: Mutex<Option<String>>,
    lanes: usize,
    whole: bool,
    stride: usize,
    uv_stride: usize,
}

/// The shared parts of [`Rows`], without the slots.
struct RowsView<'r> {
    edge: &'r [Vec<AtomicU64>; 3],
    seam: &'r [AtomicU64],
    nz: &'r [AtomicU16],
    parsed: &'r [AtomicUsize],
    built: &'r [AtomicUsize],
    filtered: &'r [AtomicUsize],
}

/// Decodes the macroblocks of a frame into `pic` on up to `threads` threads.
pub(super) fn decode(
    f: &Frame,
    rows: &mut Rows,
    d: BoolDecoder,
    tokens: Vec<BoolDecoder>,
    segments: &mut [u8],
    pic: &mut Picture,
    threads: usize,
) -> Result<(), String> {
    let (mbw, mbh) = (f.mbw, f.mbh);
    let threads = threads.clamp(1, mbh);
    // Parsing is a quarter to a third of the work: a parsing thread for
    // about every three, when the partitions allow it.
    let lanes = tokens.len().min(threads.div_ceil(3)).max(1);
    let slot_count = (2 * threads).min(mbh).max(2);
    rows.prepare(mbw, mbh, slot_count);
    let Rows { slots, edge, seam, nz, parsed, built, filtered, .. } = rows;
    let view = RowsView { edge, seam, nz, parsed, built, filtered };

    let (stride, uv_stride) = (pic.stride, pic.uv_stride);
    let ys = &mut pic.y[BORDER * stride..(BORDER + 16 * mbh) * stride];
    let us = &mut pic.u[BORDER / 2 * uv_stride..(BORDER / 2 + 8 * mbh) * uv_stride];
    let vs = &mut pic.v[BORDER / 2 * uv_stride..(BORDER / 2 + 8 * mbh) * uv_stride];
    // One thread builds the rows in order: its filter finds the rows above
    // as the row above left them.
    let whole = threads == 1;
    let rows_each = if whole { mbh } else { 1 };
    let strips = ys
        .chunks_exact_mut(16 * rows_each * stride)
        .zip(us.chunks_exact_mut(8 * rows_each * uv_stride))
        .zip(vs.chunks_exact_mut(8 * rows_each * uv_stride))
        .map(|((y, u), v)| Mutex::new(Strip { y, u, v, y0: 0, c0: 0 }))
        .collect();
    let s = Shared {
        f,
        rows: &view,
        slots: slots.iter_mut().map(|s| Mutex::new(&mut s[..])).collect(),
        strips,
        modes: Mutex::new(Modes {
            d,
            above: vec![MbInfo::default(); mbw + 1],
            row: vec![MbInfo::default(); mbw + 1],
            segments,
        }),
        modes_done: AtomicUsize::new(0),
        parts: tokens.into_iter().map(Mutex::new).collect(),
        sched: Mutex::new(Sched {
            next_parse: 0,
            next_build: 0,
            parsing: 0,
            lanes,
            parsed: vec![false; mbh],
            built: vec![false; mbh],
        }),
        sched_cv: Condvar::new(),
        wake: Waker::default(),
        stop: AtomicBool::new(false),
        error: Mutex::new(None),
        lanes,
        whole,
        stride,
        uv_stride,
    };
    if threads == 1 {
        work(&s);
    } else {
        let tasks: Vec<Box<dyn FnOnce() + Send + '_>> =
            (0..threads).map(|_| Box::new(|| work(&s)) as Box<dyn FnOnce() + Send + '_>).collect();
        crate::pool::run_all(tasks);
    }
    let error = lock(&s.error).take();
    drop(s);
    if error.is_some() {
        // Rows parsed and never built keep their coefficients.
        slots.clear();
    }
    error.map_or(Ok(()), Err)
}

/// Stops every thread when a job panics.
struct StopOnUnwind<'x, 'f, 'a, 's>(&'x Shared<'f, 'a, 's>);

impl Drop for StopOnUnwind<'_, '_, '_, '_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.fail("a row panicked".into());
        }
    }
}

impl Shared<'_, '_, '_> {
    fn fail(&self, why: String) {
        lock(&self.error).get_or_insert(why);
        self.stop.store(true, Ordering::SeqCst);
        drop(lock(&self.sched));
        self.sched_cv.notify_all();
        drop(lock(&self.wake.lock));
        self.wake.cv.notify_all();
    }

    /// Waits until `counter` reaches `n`; false when decoding stopped.
    fn wait(&self, counter: &AtomicUsize, n: usize) -> bool {
        self.wake.wait(&self.stop, || counter.load(Ordering::Acquire) >= n)
    }

    fn publish(&self, counter: &AtomicUsize, n: usize) {
        counter.store(n, Ordering::SeqCst);
        self.wake.notify();
    }
}

/// Runs jobs until none are left.
fn work(s: &Shared) {
    let slots = s.slots.len();
    let mut sched = lock(&s.sched);
    loop {
        if s.stop.load(Ordering::Relaxed) || sched.next_build == s.f.mbh {
            return;
        }
        let Some(job) = sched.claim(slots) else {
            sched = s.sched_cv.wait(sched).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        if sched.next_build == s.f.mbh {
            // Nothing left to start: the idle threads can go.
            s.sched_cv.notify_all();
        }
        drop(sched);
        let guard = StopOnUnwind(s);
        let result = match job {
            Job::Parse(my) => parse_row(s, my),
            Job::Build(my) => build_row(s, my),
        };
        drop(guard);
        if let Err(why) = result {
            s.fail(why);
        }
        sched = lock(&s.sched);
        match job {
            Job::Parse(my) => {
                sched.parsed[my] = true;
                sched.parsing -= 1;
            }
            Job::Build(my) => sched.built[my] = true,
        }
        // A job done lets at most two start: this thread takes one.
        s.sched_cv.notify_one();
    }
}

/// Parses row `my`: its modes, then its tokens.
fn parse_row(s: &Shared, my: usize) -> Result<(), String> {
    let (f, r) = (s.f, s.rows);
    let mut slot = lock(&s.slots[s.slot(my)]);
    if !s.wake.wait(&s.stop, || s.modes_done.load(Ordering::Acquire) >= my) {
        return Ok(());
    }
    {
        let mut m = lock(&s.modes);
        parse_modes(f, &mut m, my, &mut slot);
        if m.d.overrun() > 2 {
            return Err("the VP8 data ends early".into());
        }
    }
    s.publish(&s.modes_done, my + 1);
    if s.whole {
        // A single thread reads the tokens as it builds the row.
        return Ok(());
    }

    let parts = s.parts.len();
    if my >= parts && !s.wait(&r.parsed[my - parts], f.mbw) {
        return Ok(());
    }
    let mut td = lock(&s.parts[my % parts]);
    // Rows parsing side by side: the token contexts of the row above.
    let side_by_side = s.lanes > 1;
    let mut left = [false; 9];
    for (mx, mb) in slot.iter_mut().enumerate() {
        if side_by_side && my > 0 && !s.wait(&r.parsed[my - 1], mx + 1) {
            return Ok(());
        }
        s.parse_tokens(&mut td, mb, mx, &mut left);
        if side_by_side {
            s.publish(&r.parsed[my], mx + 1);
        }
    }
    if td.overrun() > 2 {
        return Err("the VP8 data ends early".into());
    }
    s.publish(&r.parsed[my], f.mbw);
    Ok(())
}

/// Macroblocks reconstructed between runs of the loop filter.
const CHUNK: usize = 8;

/// Predicts, reconstructs and filters row `my`.
fn build_row(s: &Shared, my: usize) -> Result<(), String> {
    let (f, r) = (s.f, s.rows);
    let mbw = f.mbw;
    let mut slot = lock(&s.slots[s.slot(my)]);
    let mut strip = lock(&s.strips[if s.whole { 0 } else { my }]);
    if s.whole {
        (strip.y0, strip.c0) = (16 * my * s.stride, 8 * my * s.uv_stride);
    }
    let filtering = f.h.level > 0;
    let below = my + 1 < f.mbh;
    let mut tokens = s.whole.then(|| (lock(&s.parts[my % s.parts.len()]), [false; 9]));
    // Filtering a macroblock changes the left column the next one predicts
    // from: the filter follows a few macroblocks behind.
    let mut done = 0;
    for mx in 0..mbw {
        let mb = &mut slot[mx];
        if let Some((td, left)) = &mut tokens {
            s.parse_tokens(td, mb, mx, left);
        }
        if mb.ref_frame == 0 && my > 0 && !s.wait(&r.built[my - 1], (mx + 2).min(mbw)) {
            return Ok(());
        }
        build_mb(s, mb, &mut strip, mx, my)?;
        if below {
            s.save_edge(&strip, mx, my);
        }
        s.publish(&r.built[my], mx + 1);
        if filtering && (mx % CHUNK == CHUNK - 1 || mx + 1 == mbw) {
            let to = if mx + 1 == mbw { mbw } else { mx };
            for k in done..to {
                if !s.filter_mb(&slot[k], &mut strip, k, my) {
                    return Ok(());
                }
            }
            done = to;
        }
    }
    if tokens.is_some_and(|(td, _)| td.overrun() > 2) {
        return Err("the VP8 data ends early".into());
    }
    if filtering && !s.whole {
        if below {
            s.save_seam(&strip, mbw - 1, my);
            s.publish(&r.filtered[my], mbw);
        }
        if my > 0 {
            // The filter of this row was the last to change the one above.
            drop(strip);
            if !s.wait(&r.filtered[my - 1], mbw) {
                return Ok(());
            }
            let mut above = lock(&s.strips[my - 1]);
            s.restore_seam(&mut above, my - 1);
        }
    }
    Ok(())
}

impl Shared<'_, '_, '_> {
    /// Reads the tokens of macroblock `mx` of a row, with the non-zero flags
    /// left of it in `left`.
    fn parse_tokens(&self, td: &mut BoolDecoder, mb: &mut Mb, mx: usize, left: &mut [bool; 9]) {
        let nz = &self.rows.nz[mx];
        let bits = nz.load(Ordering::Relaxed);
        let mut top: [bool; 9] = std::array::from_fn(|k| bits >> k & 1 == 1);
        parse_tokens(self.f, td, mb, &mut top, left);
        nz.store(top.iter().enumerate().fold(0, |b, (k, &t)| b | (t as u16) << k), Ordering::Relaxed);
    }

    /// Keeps the bottom pixel row of macroblock (`mx`, `my`) for the row below.
    fn save_edge(&self, st: &Strip, mx: usize, my: usize) {
        let (mbw, [ey, eu, ev]) = (self.f.mbw, self.rows.edge);
        let (ys, cs) = (self.stride, self.uv_stride);
        let y = &st.y[st.y0 + 15 * ys + BORDER + 16 * mx..][..16];
        let i = self.slot(my) * mbw + mx;
        store_words(&ey[i * 2..][..2], y);
        let c = st.c0 + 7 * cs + BORDER / 2 + 8 * mx;
        store_words(&eu[i..][..1], &st.u[c..c + 8]);
        store_words(&ev[i..][..1], &st.v[c..c + 8]);
    }

    /// The unfiltered pixels above macroblock (`mx`, `my`), `my` > 0: the
    /// corner, 16 luma pixels and 4 to the right; the corner and 8 of each
    /// chroma plane.
    fn above_edge(&self, mx: usize, my: usize) -> ([u8; 21], [u8; 9], [u8; 9]) {
        let (mbw, [ey, eu, ev]) = (self.f.mbw, self.rows.edge);
        // Luma from 8 left of the macroblock to 8 past it.
        let mut w = [0u8; 32];
        let row = self.slot(my - 1) * mbw * 2;
        let first = if mx > 0 { 2 * mx - 1 } else { 2 * mx };
        let last = (2 * mx + 3).min(2 * mbw);
        load_words(&ey[row + first..row + last], &mut w[8 * (first + 1 - 2 * mx)..]);
        let mut y = [0u8; 21];
        y[0] = if mx == 0 { 129 } else { w[7] };
        y[1..17].copy_from_slice(&w[8..24]);
        if mx + 1 == mbw {
            y[17..21].fill(w[23]);
        } else {
            y[17..21].copy_from_slice(&w[24..28]);
        }
        let chroma = |e: &[AtomicU64]| {
            let mut w = [0u8; 16];
            let i = self.slot(my - 1) * mbw + mx;
            if mx > 0 {
                load_words(&e[i - 1..i + 1], &mut w);
            } else {
                load_words(&e[i..i + 1], &mut w[8..]);
            }
            let mut c = [0u8; 9];
            c[0] = if mx == 0 { 129 } else { w[7] };
            c[1..].copy_from_slice(&w[8..]);
            c
        };
        (y, chroma(eu), chroma(ev))
    }

    /// The seam words of macroblock (`mx`, `my`).
    fn seam(&self, mx: usize, my: usize) -> &[AtomicU64] {
        &self.rows.seam[(self.slot(my) * self.f.mbw + mx) * SEAM..][..SEAM]
    }

    fn slot(&self, my: usize) -> usize {
        my % self.slots.len()
    }

    /// Hands the bottom four pixel rows of macroblock (`mx`, `my`) to the
    /// filter of the row below.
    fn save_seam(&self, st: &Strip, mx: usize, my: usize) {
        let (ys, cs) = (self.stride, self.uv_stride);
        let mut a = Above::default();
        for r in 0..4 {
            a.y[r].copy_from_slice(&st.y[st.y0 + (12 + r) * ys + BORDER + 16 * mx..][..16]);
            let c = st.c0 + (4 + r) * cs + BORDER / 2 + 8 * mx;
            a.u[r].copy_from_slice(&st.u[c..c + 8]);
            a.v[r].copy_from_slice(&st.v[c..c + 8]);
        }
        store_above(self.seam(mx, my), &a);
    }

    /// Puts the bottom four pixel rows of row `my` back into its strip.
    fn restore_seam(&self, st: &mut Strip, my: usize) {
        let (ys, cs) = (self.stride, self.uv_stride);
        for mx in 0..self.f.mbw {
            let a = load_above(self.seam(mx, my));
            for r in 0..4 {
                st.y[st.y0 + (12 + r) * ys + BORDER + 16 * mx..][..16].copy_from_slice(&a.y[r]);
                let c = st.c0 + (4 + r) * cs + BORDER / 2 + 8 * mx;
                st.u[c..c + 8].copy_from_slice(&a.u[r]);
                st.v[c..c + 8].copy_from_slice(&a.v[r]);
            }
        }
    }

    /// Filters macroblock (`mx`, `my`), then hands the bottom rows of the one
    /// left of it, which no filter of this row changes any more, to the row
    /// below. False when decoding stopped.
    fn filter_mb(&self, mb: &Mb, st: &mut Strip, mx: usize, my: usize) -> bool {
        let (f, r) = (self.f, self.rows);
        let class = match mb.ymode {
            B_PRED => 0,
            ZEROMV => 1,
            SPLITMV => 3,
            m if m >= NEARESTMV => 2,
            _ => 1,
        };
        let level = f.levels[mb.segment as usize][mb.ref_frame as usize][class];
        if level > 0 {
            let lim = f.limits[level as usize];
            let inner = mb.any || mb.ymode == B_PRED || mb.ymode == SPLITMV;
            let e = Edges { left: mx > 0, top: my > 0, inner };
            let (ys, cs) = (self.stride, self.uv_stride);
            let (yo, co) = (st.y0 + BORDER + 16 * mx, st.c0 + BORDER / 2 + 8 * mx);
            let mut above = None;
            if my > 0 && !self.whole {
                if !self.wait(&r.filtered[my - 1], mx + 1) {
                    return false;
                }
                above = Some(load_above(self.seam(mx, my - 1)));
            }
            if f.h.simple_filter {
                filter::filter_mb_simple(st.y, ys, yo, above.as_mut(), lim, e);
            } else {
                filter::filter_mb(st.y, ys, yo, st.u, st.v, cs, co, above.as_mut(), lim, e);
            }
            if let Some(a) = &above {
                store_above(self.seam(mx, my - 1), a);
            }
        }
        if mx > 0 && my + 1 < f.mbh && !self.whole {
            self.save_seam(st, mx - 1, my);
            self.publish(&r.filtered[my], mx);
        }
        true
    }
}

/// Words of a macroblock's seam: four rows of 16 luma pixels, then four of
/// 8 U and four of 8 V pixels.
const SEAM: usize = 16;

fn load_above(w: &[AtomicU64]) -> Above {
    let get = |k: usize| w[k].load(Ordering::Relaxed).to_ne_bytes();
    let mut a = Above::default();
    for r in 0..4 {
        a.y[r][..8].copy_from_slice(&get(2 * r));
        a.y[r][8..].copy_from_slice(&get(2 * r + 1));
        a.u[r] = get(8 + r);
        a.v[r] = get(12 + r);
    }
    a
}

fn store_above(w: &[AtomicU64], a: &Above) {
    let put = |k: usize, b: &[u8]| {
        w[k].store(u64::from_ne_bytes(b.try_into().unwrap_or_default()), Ordering::Relaxed);
    };
    for r in 0..4 {
        put(2 * r, &a.y[r][..8]);
        put(2 * r + 1, &a.y[r][8..]);
        put(8 + r, &a.u[r]);
        put(12 + r, &a.v[r]);
    }
}

fn store_words(dst: &[AtomicU64], src: &[u8]) {
    for (d, c) in dst.iter().zip(src.as_chunks::<8>().0) {
        d.store(u64::from_ne_bytes(*c), Ordering::Relaxed);
    }
}

fn load_words(src: &[AtomicU64], dst: &mut [u8]) {
    for (s, c) in src.iter().zip(dst.as_chunks_mut::<8>().0) {
        *c = s.load(Ordering::Relaxed).to_ne_bytes();
    }
}

/// Reads the modes of row `my` into `out`.
fn parse_modes(f: &Frame, m: &mut Modes, my: usize, out: &mut [Mb]) {
    let (h, seg, mbw) = (f.h, f.seg, f.mbw);
    let d = &mut m.d;
    m.row[0] = MbInfo::default();
    for (mx, mb) in out.iter_mut().enumerate() {
        let i = my * mbw + mx;
        if seg.update_map {
            let p = seg.probs;
            m.segments[i] = if d.read(p[0]) { 2 + d.read(p[2]) as u8 } else { d.read(p[1]) as u8 };
        } else if h.key {
            m.segments[i] = 0;
        }
        mb.segment = if seg.enabled { m.segments[i] } else { 0 };
        mb.skip = h.skip_prob.is_some_and(|p| d.read(p));

        let (above, left, above_left) = (m.above[mx + 1], m.row[mx], m.above[mx]);
        let mut info = MbInfo::default();
        let mut bmodes = [B_DC_PRED; 16];
        let mut uvmode = DC_PRED;
        let mut mvs = [Mv::ZERO; 16];
        let mut split = 0;
        if h.key {
            info.ymode = read_tree(d, &KF_YMODE_TREE, &KF_YMODE_PROBS);
            if info.ymode == B_PRED {
                for b in 0..16 {
                    let a = if b < 4 { above.bottom_modes[b] } else { bmodes[b - 4] };
                    let l = if b & 3 == 0 { left.right_modes[b >> 2] } else { bmodes[b - 1] };
                    bmodes[b] = read_tree(d, &BMODE_TREE, &KF_BMODE_PROBS[a as usize][l as usize]);
                }
            } else {
                bmodes = [implied_bmode(info.ymode); 16];
            }
            uvmode = read_tree(d, &UV_MODE_TREE, &KF_UV_MODE_PROBS);
        } else if !d.read(h.prob_intra) {
            info.ymode = read_tree(d, &YMODE_TREE, &f.probs.ymode);
            if info.ymode == B_PRED {
                for m in &mut bmodes {
                    *m = read_tree(d, &BMODE_TREE, &BMODE_PROBS);
                }
            }
            uvmode = read_tree(d, &UV_MODE_TREE, &f.probs.uvmode);
        } else {
            info.ref_frame = if d.read(h.prob_last) { 2 + d.read(h.prob_golden) as u8 } else { 1 };
            let (near, cnt) = inter::near_mvs(&above, &left, &above_left, info.ref_frame, &h.sign_bias);
            let probs: [u8; 4] = std::array::from_fn(|k| MODE_CONTEXTS[cnt[k]][k]);
            info.ymode = read_tree(d, &MV_REF_TREE, &probs);
            let bounds = Bounds::new(mx, my, mbw, f.mbh);
            info.mv = match info.ymode {
                NEARESTMV => bounds.clamp(near[1]),
                NEARMV => bounds.clamp(near[2]),
                ZEROMV => Mv::ZERO,
                NEWMV => inter::read_mv(d, &f.probs.mv) + bounds.clamp(near[0]),
                _ => {
                    let best = bounds.clamp(near[0]);
                    let s;
                    (s, mvs) = inter::read_split(d, &above, &left, best, &f.probs.mv);
                    split = s as u8;
                    mvs[15]
                }
            };
            if info.ymode != SPLITMV {
                mvs = [info.mv; 16];
            }
        }
        for k in 0..4 {
            info.bottom[k] = mvs[12 + k];
            info.right[k] = mvs[4 * k + 3];
            info.bottom_modes[k] = bmodes[12 + k];
            info.right_modes[k] = bmodes[4 * k + 3];
        }
        m.row[mx + 1] = info;
        (mb.ymode, mb.uvmode, mb.ref_frame, mb.split) = (info.ymode, uvmode, info.ref_frame, split);
        (mb.bmodes, mb.mvs) = (bmodes, mvs);
    }
    std::mem::swap(&mut m.above, &mut m.row);
}

/// Band of each scan position, and of the position past the last.
const BANDS: [usize; 17] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0];

/// The size of a token past ONE, its sign not yet read.
#[inline(always)]
fn large_value(d: &mut BoolDecoder, p: &[u8; 11]) -> i32 {
    if !d.read(p[3]) {
        if !d.read(p[4]) { 2 } else { 3 + d.read(p[5]) as i32 }
    } else if !d.read(p[6]) {
        if !d.read(p[7]) { 5 + d.read(159) as i32 } else { 7 + 2 * d.read(165) as i32 + d.read(145) as i32 }
    } else {
        let cat = if !d.read(p[8]) { 2 + d.read(p[9]) as usize } else { 4 + d.read(p[10]) as usize };
        let mut extra = 0;
        for &pr in CAT_PROBS[cat] {
            extra = (extra << 1) | d.read(pr) as u32;
        }
        (CAT_BASE[cat] + extra) as i32
    }
}

/// Reads one block's tokens from scan position `first` into dequantized
/// raster coefficients. Returns the scan position past the last token.
#[inline(always)]
fn read_block(d: &mut BoolDecoder, probs: &[[[u8; 11]; 3]; 8], ctx: usize, first: usize, dq: [i32; 2], out: &mut [i16; 16]) -> usize {
    let mut n = first;
    let mut p = &probs[BANDS[n]][ctx];
    while n < 16 {
        if !d.read(p[0]) {
            return n;
        }
        while !d.read(p[1]) {
            n += 1;
            if n == 16 {
                return 16;
            }
            p = &probs[BANDS[n]][0];
        }
        let (v, next) = if !d.read(p[2]) { (1, 1) } else { (large_value(d, p), 2) };
        let v = if d.read(128) { -v } else { v };
        // Stored in 16 bits, as decoders keep coefficients.
        out[ZIGZAG[n]] = (v * dq[(n > 0) as usize]) as i16;
        n += 1;
        p = &probs[BANDS[n]][next];
    }
    16
}

/// Reads a macroblock's tokens, with the non-zero flags above it in `t` and
/// left of it in `left`, which it updates.
fn parse_tokens(f: &Frame, td: &mut BoolDecoder, mb: &mut Mb, t: &mut [bool; 9], left: &mut [bool; 9]) {
    let has_y2 = mb.ymode != B_PRED && mb.ymode != SPLITMV;
    let co = &mut mb.co;
    let mut any = false;
    co.eob = [0; 25];
    if mb.skip {
        t[..8].fill(false);
        left[..8].fill(false);
        if has_y2 {
            t[8] = false;
            left[8] = false;
        }
    } else {
        let q = &f.quant[mb.segment as usize];
        let probs = &f.probs.coeff;
        let first = if has_y2 {
            let eob = read_block(td, &probs[1], t[8] as usize + left[8] as usize, 0, q.y2, &mut co.c[24]);
            let nz = eob > 0;
            (t[8], left[8]) = (nz, nz);
            co.eob[24] = eob as u8;
            any |= nz;
            1
        } else {
            0
        };
        let ty = if has_y2 { 0 } else { 3 };
        for b in 0..16 {
            let (bx, by) = (b & 3, b >> 2);
            let ctx = t[bx] as usize + left[by] as usize;
            let eob = read_block(td, &probs[ty], ctx, first, q.y1, &mut co.c[b]);
            let nz = eob > first;
            (t[bx], left[by]) = (nz, nz);
            co.eob[b] = eob as u8;
            any |= nz;
        }
        for b in 16..24 {
            let k = (b - 16) >> 2;
            let (bx, by) = (b & 1, (b >> 1) & 1);
            let (ti, li) = (4 + 2 * k + bx, 4 + 2 * k + by);
            let eob = read_block(td, &probs[2], t[ti] as usize + left[li] as usize, 0, q.uv, &mut co.c[b]);
            let nz = eob > 0;
            (t[ti], left[li]) = (nz, nz);
            co.eob[b] = eob as u8;
            any |= nz;
        }
    }
    mb.any = any;
}

/// Predicts and reconstructs macroblock (`mx`, `my`) into its row's strip,
/// and clears its coefficients.
fn build_mb(s: &Shared, mb: &mut Mb, st: &mut Strip, mx: usize, my: usize) -> Result<(), String> {
    let (f, h) = (s.f, s.f.h);
    let (ys, cs) = (s.stride, s.uv_stride);
    let co = &mut mb.co;
    let has_y2 = mb.ymode != B_PRED && mb.ymode != SPLITMV;
    if has_y2 && co.eob[24] > 0 {
        let block: [i32; 16] = std::array::from_fn(|k| co.c[24][k] as i32);
        let dc = iwht(&block);
        for b in 0..16 {
            co.c[b][0] = dc[b] as i16;
            if dc[b] != 0 && co.eob[b] == 0 {
                co.eob[b] = 1;
            }
        }
    }
    let (x0, y0) = (mx * 16, my * 16);
    let yo = st.y0 + BORDER + x0;
    let co0 = st.c0 + BORDER / 2 + mx * 8;
    if mb.ref_frame == 0 {
        let (ay, au, av) = if my > 0 { s.above_edge(mx, my) } else { ([127; 21], [127; 9], [127; 9]) };
        intra_luma(st.y, ys, yo, &ay, my > 0, mx > 0, mb.ymode, &mb.bmodes, co);
        for (k, (plane, above)) in [(&mut *st.u, &au), (&mut *st.v, &av)].into_iter().enumerate() {
            intra_chroma(plane, cs, co0, above, my > 0, mx > 0, mb.uvmode, co, 16 + 4 * k);
        }
    } else {
        let [ry, ru, rv] = f.planes[mb.ref_frame as usize - 1].as_ref().ok_or("missing reference")?;
        let mvs = &mb.mvs;
        if mb.ymode != SPLITMV {
            inter::predict::<16, 16>(ry, x0, y0, mvs[0], h.bilinear, st.y, yo, ys);
        } else if mb.split < 3 {
            for (q, b) in [0, 2, 8, 10].into_iter().enumerate() {
                let (x, y) = (8 * (q & 1), 8 * (q >> 1));
                let o = yo + y * ys + x;
                inter::predict::<8, 8>(ry, x0 + x, y0 + y, mvs[b], h.bilinear, st.y, o, ys);
            }
        } else {
            for (b, &mv) in mvs.iter().enumerate() {
                let (x, y) = (4 * (b & 3), 4 * (b >> 2));
                let o = yo + y * ys + x;
                inter::predict::<4, 4>(ry, x0 + x, y0 + y, mv, h.bilinear, st.y, o, ys);
            }
        }
        let (cx, cy) = (mx * 8, my * 8);
        if mb.ymode != SPLITMV {
            let mut c = mvs[0];
            c.x = (c.x + 1 + (c.x >> 31) * 2) / 2;
            c.y = (c.y + 1 + (c.y >> 31) * 2) / 2;
            if h.full_pixel {
                (c.x, c.y) = (c.x & !7, c.y & !7);
            }
            inter::predict::<8, 8>(ru, cx, cy, c, h.bilinear, st.u, co0, cs);
            inter::predict::<8, 8>(rv, cx, cy, c, h.bilinear, st.v, co0, cs);
        } else {
            for (q, b) in [0, 2, 8, 10].into_iter().enumerate() {
                let sum = mvs[b] + mvs[b + 1] + mvs[b + 4] + mvs[b + 5];
                let avg = |v: i32| {
                    let v = (if v < 0 { v - 4 } else { v + 4 }) / 8;
                    if h.full_pixel { v & !7 } else { v }
                };
                let c = Mv { x: avg(sum.x), y: avg(sum.y) };
                let (x, y) = (4 * (q & 1), 4 * (q >> 1));
                let o = co0 + y * cs + x;
                inter::predict::<4, 4>(ru, cx + x, cy + y, c, h.bilinear, st.u, o, cs);
                inter::predict::<4, 4>(rv, cx + x, cy + y, c, h.bilinear, st.v, o, cs);
            }
        }
        for b in 0..16 {
            let o = yo + 4 * (b >> 2) * ys + 4 * (b & 3);
            residual(co, b, st.y, o, ys);
        }
        for b in 16..24 {
            let k = b - 16;
            let o = co0 + 4 * ((k >> 1) & 1) * cs + 4 * (k & 1);
            let plane = if k < 4 { &mut *st.u } else { &mut *st.v };
            residual(co, b, plane, o, cs);
        }
    }
    for (c, &eob) in co.c.iter_mut().zip(&co.eob) {
        if eob > 0 {
            *c = [0; 16];
        }
    }
    Ok(())
}

/// Adds block `b`'s residual to the 4x4 pixels at `o`.
#[inline(always)]
fn residual(co: &Coeffs, b: usize, plane: &mut [u8], o: usize, stride: usize) {
    match co.eob[b] {
        0 => {}
        1 => dc_add_in_place(co.c[b][0], plane, o, stride),
        _ => idct_add_in_place(&co.c[b], plane, o, stride),
    }
}

/// Predicts and reconstructs an intra macroblock's luma at `yo`, from the
/// pixels above it in `top` (the corner, 16 above and 4 above-right) and
/// the column left of it. Edges outside the frame read 127 above and 129 to
/// the left.
#[allow(clippy::too_many_arguments)]
fn intra_luma(
    y: &mut [u8],
    s: usize,
    yo: usize,
    top: &[u8; 21],
    have_above: bool,
    have_left: bool,
    ymode: u8,
    bmodes: &[u8; 16],
    co: &Coeffs,
) {
    // Row 0: the corner, 16 pixels above and 4 above-right; column 0: the left.
    const W: usize = 21;
    let mut cv = [0u8; 17 * W];
    cv[..W].copy_from_slice(top);
    for r in 0..16 {
        cv[(r + 1) * W] = if have_left { y[yo + r * s - 1] } else { 129 };
    }
    if ymode == B_PRED {
        for (b, &mode) in bmodes.iter().enumerate() {
            let (bx, by) = (b & 3, b >> 2);
            let top = 4 * by * W + 4 * bx;
            let mut a = [0u8; 8];
            a[..4].copy_from_slice(&cv[top + 1..top + 5]);
            // The right column takes its above-right from the macroblock row above.
            let ar = if bx == 3 { 17 } else { top + 5 };
            a[4..].copy_from_slice(&cv[ar..ar + 4]);
            let l: [u8; 4] = std::array::from_fn(|r| cv[top + (r + 1) * W]);
            let mut pred = [0u8; 16];
            predict_sub(mode, &a, &l, cv[top], &mut pred);
            for r in 0..4 {
                cv[top + (r + 1) * W + 1..][..4].copy_from_slice(&pred[4 * r..4 * r + 4]);
            }
            residual(co, b, &mut cv, top + W + 1, W);
        }
        for r in 0..16 {
            y[yo + r * s..][..16].copy_from_slice(&cv[(r + 1) * W + 1..][..16]);
        }
    } else {
        let above: [u8; 16] = std::array::from_fn(|i| cv[1 + i]);
        let left: [u8; 16] = std::array::from_fn(|r| cv[(r + 1) * W]);
        let mut pred = [0u8; 256];
        predict_block(ymode, 16, &above, &left, cv[0], have_above, have_left, &mut pred);
        for r in 0..16 {
            y[yo + r * s..][..16].copy_from_slice(&pred[16 * r..16 * r + 16]);
        }
        for b in 0..16 {
            residual(co, b, y, yo + 4 * (b >> 2) * s + 4 * (b & 3), s);
        }
    }
}

/// Predicts and reconstructs an intra macroblock's chroma plane at `o`
/// from the corner and 8 pixels above in `top`, its blocks' coefficients
/// starting at `first`.
#[allow(clippy::too_many_arguments)]
fn intra_chroma(
    plane: &mut [u8],
    s: usize,
    o: usize,
    top: &[u8; 9],
    have_above: bool,
    have_left: bool,
    mode: u8,
    co: &Coeffs,
    first: usize,
) {
    let mut above = [0u8; 8];
    above.copy_from_slice(&top[1..]);
    let mut left = [129u8; 8];
    if have_left {
        for (r, l) in left.iter_mut().enumerate() {
            *l = plane[o + r * s - 1];
        }
    }
    let mut pred = [0u8; 64];
    predict_block(mode, 8, &above, &left, top[0], have_above, have_left, &mut pred);
    for r in 0..8 {
        plane[o + r * s..][..8].copy_from_slice(&pred[8 * r..8 * r + 8]);
    }
    for b in 0..4 {
        residual(co, first + b, plane, o + 4 * (b >> 1) * s + 4 * (b & 1), s);
    }
}
