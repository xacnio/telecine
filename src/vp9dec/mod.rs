//! VP9 decoding on the CPU, written from the VP9 bitstream specification:
//! profiles 0 to 3, 8 to 12 bits, every chroma format (given out as 4:2:0),
//! scaled references, segmentation, lossless blocks, superframes and
//! frames shown again. Tile columns decode on threads of their own while
//! the loop filter follows a row behind.
//!
//! Pictures come out as NV12, or P010 above 8 bits.

#![allow(clippy::needless_range_loop)] // index loops mirror the spec

mod adapt;
mod block;
mod bool;
mod header;
mod lf;
mod recon;
mod tables;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::error::{Error, Result};
use crate::video_decode::{Backend, DecodedFrame};
use crate::vp9::probs::Probs;
use crate::vp9::tables::{AC_QLOOKUP, AC_QLOOKUP_10, AC_QLOOKUP_12, DC_QLOOKUP, DC_QLOOKUP_10, DC_QLOOKUP_12};
use crate::vp9::{Header, Parser, Pixel, Segmentation};

/// A frame that doesn't decode: cut short, or not a stream this could be.
#[derive(Debug)]
struct Fail;

/// A motion vector in eighths of a luma sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Mv {
    pub row: i16,
    pub col: i16,
}

impl Mv {
    pub fn new(row: i32, col: i32) -> Self {
        Self { row: row as i16, col: col as i16 }
    }
}

/// Mode info of an 8x8 unit: that of the block covering it.
#[derive(Clone, Copy, Debug, Default)]
struct Mi {
    pub bsize: u8,
    pub skip: bool,
    pub tx: u8,
    pub y_mode: u8,
    pub uv_mode: u8,
    pub seg: u8,
    pub filter: u8,
    /// Intra 0, then last, golden and altref; -1 for none.
    pub ref_frame: [i8; 2],
    pub sub_modes: [u8; 4],
    pub mv: [[Mv; 4]; 2],
}

/// A slice that threads write at indices only one of them touches.
struct Shared<T> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: Threads read and write distinct elements, or wait for each other.
unsafe impl<T: Send> Send for Shared<T> {}
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T: Copy> Shared<T> {
    fn new(v: &mut [T]) -> Self {
        Self { ptr: v.as_mut_ptr(), len: v.len() }
    }

    #[inline]
    pub fn get(&self, i: usize) -> T {
        assert!(i < self.len);
        // SAFETY: In bounds; no thread writes it meanwhile.
        unsafe { self.ptr.add(i).read() }
    }

    #[inline]
    pub fn set(&self, i: usize, v: T) {
        assert!(i < self.len);
        // SAFETY: In bounds; only this thread touches it meanwhile.
        unsafe { self.ptr.add(i).write(v) }
    }
}

/// Samples around a picture's edges, which unscaled motion vectors never
/// reach past.
const BORDER: usize = 80;

struct Plane<P> {
    pub data: Vec<P>,
    pub stride: usize,
    /// Index of the top-left sample.
    pub origin: usize,
}

/// A decoded picture, its planes as big as its superblocks and a border
/// around them.
struct Picture<P> {
    pub planes: [Plane<P>; 3],
    pub width: u32,
    pub height: u32,
    pub ss: (usize, usize),
    pub bit_depth: u8,
    pub color_space: u8,
    pub full_range: bool,
}

impl<P: Pixel> Picture<P> {
    fn new(width: u32, height: u32, ss: (usize, usize), bit_depth: u8) -> Self {
        let sb_w = (width as usize).div_ceil(64) * 64;
        let sb_h = (height as usize).div_ceil(64) * 64;
        let planes = std::array::from_fn(|i| {
            let (sx, sy) = if i > 0 { ss } else { (0, 0) };
            let stride = (sb_w >> sx) + 2 * BORDER;
            let rows = (sb_h >> sy) + 2 * BORDER;
            Plane { data: vec![P::default(); stride * rows], stride, origin: BORDER * stride + BORDER }
        });
        Self { planes, width, height, ss, bit_depth, color_space: 0, full_range: false }
    }

    fn fits(&self, width: u32, height: u32, ss: (usize, usize), bit_depth: u8) -> bool {
        (self.width, self.height, self.ss, self.bit_depth) == (width, height, ss, bit_depth)
    }

    /// Visible size of a plane.
    fn size(&self, plane: usize) -> (usize, usize) {
        let (sx, sy) = if plane > 0 { self.ss } else { (0, 0) };
        ((self.width as usize + sx) >> sx, (self.height as usize + sy) >> sy)
    }

    fn ptr(&mut self, plane: usize) -> PlanePtr<P> {
        let p = &mut self.planes[plane];
        let len = p.data.len() as isize;
        let origin = p.origin as isize;
        PlanePtr {
            // SAFETY: The origin is inside the plane.
            ptr: unsafe { p.data.as_mut_ptr().offset(origin) },
            stride: p.stride as isize,
            lo: -origin,
            hi: len - origin,
        }
    }

    /// Repeats the visible edges into the rest of each plane, for motion
    /// vectors pointing outside.
    fn extend(&mut self) {
        for i in 0..3 {
            let (w, h) = self.size(i);
            let p = &mut self.planes[i];
            let stride = p.stride;
            let top = p.origin - BORDER;
            for y in 0..h {
                let row = &mut p.data[top + y * stride..top + (y + 1) * stride];
                let (left, right) = (row[BORDER], row[BORDER + w - 1]);
                row[..BORDER].fill(left);
                row[BORDER + w..].fill(right);
            }
            let first = top;
            let last = top + (h - 1) * stride;
            for y in 0..BORDER {
                p.data.copy_within(first..first + stride, first - (y + 1) * stride);
            }
            let rows = p.data.len() / stride;
            for y in (p.origin / stride + h)..rows {
                p.data.copy_within(last..last + stride, y * stride);
            }
        }
    }
}

/// A plane being decoded, which threads write in parts of their own.
struct PlanePtr<P> {
    ptr: *mut P,
    stride: isize,
    lo: isize,
    hi: isize,
}

// SAFETY: Threads write distinct blocks, or wait for each other.
unsafe impl<P: Send> Send for PlanePtr<P> {}
unsafe impl<P: Send> Sync for PlanePtr<P> {}

impl<P: Copy> PlanePtr<P> {
    #[inline]
    pub fn stride(&self) -> isize {
        self.stride
    }

    #[inline]
    fn index(&self, x: isize, y: isize, len: usize) -> isize {
        let at = y * self.stride + x;
        assert!(at >= self.lo && at + len as isize <= self.hi);
        at
    }

    #[inline]
    pub fn get(&self, x: isize, y: isize) -> P {
        let at = self.index(x, y, 1);
        // SAFETY: In bounds, and no thread writes it meanwhile.
        unsafe { self.ptr.offset(at).read() }
    }

    /// The samples from (x, y) to the right.
    ///
    /// # Safety
    ///
    /// No other thread writes them while the slice lives, and the caller
    /// holds no other slice of them.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn row(&self, x: isize, y: isize, len: usize) -> &mut [P] {
        let at = self.index(x, y, len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.offset(at), len) }
    }

    /// The sample at (x, y) with 8 rows and columns around it in bounds.
    #[inline]
    pub fn at(&self, x: isize, y: isize) -> *mut P {
        let at = self.index(x, y, 1);
        assert!(at - 8 * self.stride - 8 >= self.lo && at + 8 * self.stride + 8 < self.hi);
        // SAFETY: In bounds.
        unsafe { self.ptr.offset(at) }
    }
}

/// A reference as a frame uses it.
struct RefView<'a, P> {
    pub pic: &'a Picture<P>,
    pub x_scale: i32,
    pub y_scale: i32,
    pub scaled: bool,
    /// Within the sizes a reference may have.
    pub valid: bool,
}

/// Everything the tiles of a frame share.
struct FrameShared<'a, P: Pixel> {
    pub h: &'a Header,
    pub fc: &'a Probs,
    pub modes: header::Modes,
    pub mi_cols: usize,
    pub mi_rows: usize,
    pub ss_x: usize,
    pub ss_y: usize,
    pub bit_depth: u32,
    pub lossless: bool,
    pub intra: bool,
    pub allow_hp: bool,
    pub seg: &'a Segmentation,
    /// DC and AC steps by segment, luma then chroma.
    pub dequant: [[[i32; 2]; 2]; 8],
    pub prev_seg: Option<&'a [u8]>,
    pub seg_map: Shared<u8>,
    pub grid: Shared<Mi>,
    pub prev_grid: Option<&'a [Mi]>,
    pub cur: [PlanePtr<P>; 3],
    pub refs: [Option<RefView<'a, P>>; 3],
}

/// How far each job has come, for the jobs that wait on it.
struct Progress {
    done: Vec<AtomicUsize>,
    waiting: AtomicUsize,
    lock: Mutex<()>,
    wake: Condvar,
}

impl Progress {
    fn new(n: usize) -> Self {
        Self { done: (0..n).map(|_| AtomicUsize::new(0)).collect(), waiting: 0.into(), lock: Mutex::new(()), wake: Condvar::new() }
    }

    fn set(&self, i: usize, v: usize) {
        self.done[i].store(v, Ordering::SeqCst);
        if self.waiting.load(Ordering::SeqCst) > 0 {
            let _lock = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.wake.notify_all();
        }
    }

    fn wait(&self, i: usize, v: usize) {
        for _ in 0..200 {
            if self.done[i].load(Ordering::SeqCst) >= v {
                return;
            }
            std::hint::spin_loop();
        }
        let mut lock = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.waiting.fetch_add(1, Ordering::SeqCst);
        while self.done[i].load(Ordering::SeqCst) < v {
            lock = self.wake.wait(lock).unwrap_or_else(|e| e.into_inner());
        }
        self.waiting.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Sample types the decoder runs on, and where their pictures are kept.
trait Depth: Pixel {
    fn slot(pic: Arc<Picture<Self>>) -> Slot;
    fn picture(slot: &Slot) -> Option<&Arc<Picture<Self>>>;
    fn unslot(slot: Slot) -> Option<Arc<Picture<Self>>>;
    fn spare(d: &mut Vp9Decoder) -> &mut Vec<Picture<Self>>;
}

impl Depth for u8 {
    fn slot(pic: Arc<Picture<Self>>) -> Slot {
        Slot::B8(pic)
    }
    fn picture(slot: &Slot) -> Option<&Arc<Picture<Self>>> {
        match slot {
            Slot::B8(p) => Some(p),
            Slot::B16(_) => None,
        }
    }
    fn unslot(slot: Slot) -> Option<Arc<Picture<Self>>> {
        match slot {
            Slot::B8(p) => Some(p),
            Slot::B16(_) => None,
        }
    }
    fn spare(d: &mut Vp9Decoder) -> &mut Vec<Picture<Self>> {
        &mut d.spare8
    }
}

impl Depth for u16 {
    fn slot(pic: Arc<Picture<Self>>) -> Slot {
        Slot::B16(pic)
    }
    fn picture(slot: &Slot) -> Option<&Arc<Picture<Self>>> {
        match slot {
            Slot::B16(p) => Some(p),
            Slot::B8(_) => None,
        }
    }
    fn unslot(slot: Slot) -> Option<Arc<Picture<Self>>> {
        match slot {
            Slot::B16(p) => Some(p),
            Slot::B8(_) => None,
        }
    }
    fn spare(d: &mut Vp9Decoder) -> &mut Vec<Picture<Self>> {
        &mut d.spare16
    }
}

#[derive(Clone)]
enum Slot {
    B8(Arc<Picture<u8>>),
    B16(Arc<Picture<u16>>),
}

/// What the next frame needs of the last one decoded.
#[derive(Clone, Copy)]
struct Last {
    width: u32,
    height: u32,
    show: bool,
    intra: bool,
    key: bool,
}

/// Pictures bigger than this are taken for damage.
const MAX_SAMPLES: u64 = 8192 * 8192;

/// A VP9 decoder: frames in as their container holds them, pictures out
/// in the order they are shown.
pub(crate) struct Vp9Decoder {
    parser: Parser,
    refs: [Option<Slot>; 8],
    contexts: Box<[Probs; 4]>,
    grid: Vec<Mi>,
    prev_grid: Vec<Mi>,
    seg_map: Vec<u8>,
    prev_seg: Vec<u8>,
    last: Option<Last>,
    spare8: Vec<Picture<u8>>,
    spare16: Vec<Picture<u16>>,
    ready: VecDeque<DecodedFrame>,
    /// A key or intra-only frame came since the start or the last reset.
    keyed: bool,
    /// Tile columns decode on this many threads at most.
    threads: usize,
    /// Every picture shown, as decoded, for tests to check.
    #[cfg(test)]
    shown: Vec<Slot>,
}

impl Vp9Decoder {
    pub fn new() -> Self {
        Self {
            parser: Parser::default(),
            refs: Default::default(),
            contexts: Box::new(std::array::from_fn(|_| Probs::default())),
            grid: Vec::new(),
            prev_grid: Vec::new(),
            seg_map: Vec::new(),
            prev_seg: Vec::new(),
            last: None,
            spare8: Vec::new(),
            spare16: Vec::new(),
            ready: VecDeque::new(),
            keyed: false,
            threads: usize::MAX,
            #[cfg(test)]
            shown: Vec::new(),
        }
    }

    /// Decodes a packet: a frame, or a superframe's frames. Frames before
    /// the first key frame are dropped.
    pub fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        let start = self.ready.len();
        #[cfg(test)]
        let shown = self.shown.len();
        for frame in crate::vp9::frames(data) {
            if let Err(Fail) = self.frame(frame, time) {
                self.reset();
                return Err(Error::Unsupported("VP9 frame doesn't decode".into()));
            }
        }
        // A packet shows one picture: the last, as with spatial layers.
        if self.ready.len() > start + 1 {
            self.ready.drain(start..self.ready.len() - 1);
        }
        #[cfg(test)]
        if self.shown.len() > shown + 1 {
            self.shown.drain(shown..self.shown.len() - 1);
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        let threads = self.threads;
        *self = Self::new();
        self.threads = threads;
    }

    pub fn receive(&mut self) -> Option<DecodedFrame> {
        self.ready.pop_front()
    }

    fn frame(&mut self, data: &[u8], time: i64) -> Result<(), Fail> {
        // Before a keyframe an inter frame's header may not even parse.
        let Some(h) = self.parser.parse(data) else { return if self.keyed { Err(Fail) } else { Ok(()) } };
        if let Some(slot) = h.show_existing {
            if !self.keyed {
                return Ok(());
            }
            let slot = self.refs[slot as usize].clone().ok_or(Fail)?;
            let shown = match &slot {
                Slot::B8(p) => output(p, time),
                Slot::B16(p) => output(p, time),
            };
            self.ready.push_back(shown);
            #[cfg(test)]
            self.shown.push(slot);
            return Ok(());
        }
        if !self.keyed {
            if !(h.key || h.intra_only) {
                return Ok(());
            }
            self.keyed = true;
        }
        if h.width as u64 * h.height as u64 > MAX_SAMPLES || h.width > 65536 || h.height > 65536 {
            return Err(Fail);
        }
        if h.bit_depth == 8 { self.decode_frame::<u8>(data, &h, time) } else { self.decode_frame::<u16>(data, &h, time) }
    }

    fn decode_frame<P: Depth>(&mut self, data: &[u8], h: &Header, time: i64) -> Result<(), Fail> {
        let intra = h.key || h.intra_only;
        let (width, height) = (h.width, h.height);
        let mi_cols = (width as usize).div_ceil(8);
        let mi_rows = (height as usize).div_ceil(8);
        let ss = (h.subsampling.0 as usize, h.subsampling.1 as usize);

        // The references, scaled if their size differs.
        let mut refs: [Option<Arc<Picture<P>>>; 3] = Default::default();
        if !intra {
            let mut any = false;
            for i in 0..3 {
                let slot = self.refs[h.refs[i] as usize].as_ref().ok_or(Fail)?;
                let pic = P::picture(slot).ok_or(Fail)?;
                if pic.ss != ss || pic.bit_depth != h.bit_depth {
                    return Err(Fail);
                }
                let (rw, rh) = (pic.width, pic.height);
                any |= 2 * width >= rw && 2 * height >= rh && width <= 16 * rw && height <= 16 * rh;
                refs[i] = Some(pic.clone());
            }
            if !any {
                return Err(Fail);
            }
        }
        let ref_views: [Option<RefView<P>>; 3] = std::array::from_fn(|i| {
            refs[i].as_deref().map(|pic| {
                let (rw, rh) = (pic.width, pic.height);
                let x_scale = ((rw as i64) << 14) / width as i64;
                let y_scale = ((rh as i64) << 14) / height as i64;
                RefView {
                    pic,
                    x_scale: x_scale as i32,
                    y_scale: y_scale as i32,
                    scaled: x_scale != 1 << 14 || y_scale != 1 << 14,
                    valid: 2 * width >= rw && 2 * height >= rh && width <= 16 * rw && height <= 16 * rh,
                }
            })
        });

        let last = self.last;
        let same_size = last.is_some_and(|l| l.width == width && l.height == height);
        let cells = mi_rows * mi_cols;
        if !same_size || intra || h.error_resilient || self.prev_seg.len() != cells {
            self.prev_seg.clear();
            self.prev_seg.resize(cells, 0);
        }
        self.seg_map.resize(cells, 0);
        self.grid.resize(cells, Mi::default());
        let use_prev = !h.error_resilient && same_size && last.is_some_and(|l| l.show && !l.intra);

        // Probabilities.
        if intra || h.error_resilient {
            if h.key || h.error_resilient || h.reset_context == 3 {
                *self.contexts = std::array::from_fn(|_| Probs::default());
            } else if h.reset_context == 2 {
                self.contexts[h.coded_context as usize] = Probs::default();
            }
        }
        let pre = self.contexts[h.context as usize].clone();
        let mut fc = pre.clone();
        let lossless = h.base_q == 0 && h.y_dc == 0 && h.uv_dc == 0 && h.uv_ac == 0;
        let start = h.header_bytes as usize;
        let end = start + h.compressed_bytes as usize;
        let modes = header::read(data.get(start..end).ok_or(Fail)?, h, lossless, &mut fc).ok_or(Fail)?;

        let seg = &h.segmentation;
        let (dc_table, ac_table) = match h.bit_depth {
            8 => (&DC_QLOOKUP, &AC_QLOOKUP),
            10 => (&DC_QLOOKUP_10, &AC_QLOOKUP_10),
            _ => (&DC_QLOOKUP_12, &AC_QLOOKUP_12),
        };
        let q = |i: i32, delta: i8, table: &[i32; 256]| table[(i + delta as i32).clamp(0, 255) as usize];
        let dequant = std::array::from_fn(|id| {
            let mut qi = h.base_q as i32;
            if seg.enabled && seg.features[id][0] {
                let data = seg.data[id][0] as i32;
                qi = if seg.abs_delta { data } else { qi + data }.clamp(0, 255);
            }
            [[q(qi, h.y_dc, dc_table), q(qi, 0, ac_table)], [q(qi, h.uv_dc, dc_table), q(qi, h.uv_ac, ac_table)]]
        });

        // The tiles' data.
        let tile_cols = 1usize << h.tile_cols_log2;
        let tile_rows = 1usize << h.tile_rows_log2;
        let mut tiles = vec![Vec::with_capacity(tile_rows); tile_cols];
        let mut rest = data.get(end..).ok_or(Fail)?;
        for row in 0..tile_rows {
            for col in 0..tile_cols {
                let last_tile = row == tile_rows - 1 && col == tile_cols - 1;
                let size = if last_tile {
                    rest.len()
                } else {
                    let size = u32::from_be_bytes(rest.get(..4).ok_or(Fail)?.try_into().map_err(|_| Fail)?) as usize;
                    rest = &rest[4..];
                    size
                };
                let (tile, after) = rest.split_at_checked(size).ok_or(Fail)?;
                tiles[col].push(tile);
                rest = after;
            }
        }
        let offset = |i: usize, n: usize, log2: u8| (((i * n.div_ceil(8)) >> log2) * 8).min(n);
        let row_ranges: Vec<Range<usize>> =
            (0..tile_rows).map(|i| offset(i, mi_rows, h.tile_rows_log2)..offset(i + 1, mi_rows, h.tile_rows_log2)).collect();

        let mut pic = P::spare(self)
            .iter()
            .position(|p| p.fits(width, height, ss, h.bit_depth))
            .map(|i| P::spare(self).swap_remove(i))
            .unwrap_or_else(|| Picture::new(width, height, ss, h.bit_depth));
        (pic.color_space, pic.full_range) = (h.color_space, h.full_range);
        let cur = [pic.ptr(0), pic.ptr(1), pic.ptr(2)];
        let prev_grid = std::mem::take(&mut self.prev_grid);
        let prev_seg = std::mem::take(&mut self.prev_seg);
        let shared = FrameShared {
            h,
            fc: &fc,
            modes,
            mi_cols,
            mi_rows,
            ss_x: ss.0,
            ss_y: ss.1,
            bit_depth: h.bit_depth as u32,
            lossless,
            intra,
            allow_hp: h.high_precision_mv,
            seg,
            dequant,
            prev_seg: seg.enabled.then_some(&prev_seg[..]),
            seg_map: Shared::new(&mut self.seg_map),
            grid: Shared::new(&mut self.grid),
            prev_grid: (use_prev && prev_grid.len() == cells).then_some(&prev_grid[..]),
            cur,
            refs: ref_views,
        };
        let levels = lf::Levels::new(h, seg);
        let filter = lf::Frame {
            planes: &shared.cur,
            grid: &shared.grid,
            mi_rows,
            mi_cols,
            ss,
            levels: &levels,
            bits: h.bit_depth as u32,
        };
        let cols: Vec<(usize, usize)> = (0..tile_cols)
            .map(|i| (offset(i, mi_cols, h.tile_cols_log2), offset(i + 1, mi_cols, h.tile_cols_log2)))
            .collect();
        let result = run(&shared, &tiles, &cols, &row_ranges, (h.filter_level > 0).then_some(&filter), self.threads);
        self.prev_grid = prev_grid;
        self.prev_seg = prev_seg;
        let counts = result?;

        if !h.error_resilient && !h.parallel {
            let frame = adapt::Frame {
                intra,
                last_key: last.is_some_and(|l| l.key),
                switchable: h.interp_filter == 4,
                tx_select: modes.tx_mode == header::TX_MODE_SELECT,
                allow_hp: h.high_precision_mv,
            };
            adapt::adapt(&mut fc, &pre, &counts, &frame);
        }
        if h.refresh_context {
            self.contexts[h.context as usize] = fc;
        }
        if seg.enabled && seg.update_map {
            std::mem::swap(&mut self.prev_seg, &mut self.seg_map);
        }
        std::mem::swap(&mut self.grid, &mut self.prev_grid);
        self.last = Some(Last { width, height, show: h.show, intra, key: h.key });

        if h.refresh != 0 {
            pic.extend();
        }
        let pic = Arc::new(pic);
        if h.show {
            self.ready.push_back(output(&pic, time));
            #[cfg(test)]
            self.shown.push(P::slot(pic.clone()));
        }
        let mut old = Vec::new();
        for i in 0..8 {
            if h.refresh >> i & 1 == 1 {
                old.extend(self.refs[i].replace(P::slot(pic.clone())));
            }
        }
        for slot in old {
            if let Some(pic) = P::unslot(slot) {
                self.recycle(pic);
            }
        }
        self.recycle(pic);
        Ok(())
    }

    /// Keeps a picture no reference holds any more for the next frames.
    fn recycle<P: Depth>(&mut self, pic: Arc<Picture<P>>) {
        if Arc::strong_count(&pic) == 1
            && let Ok(pic) = Arc::try_unwrap(pic)
            && P::spare(self).len() < 2
        {
            P::spare(self).push(pic);
        }
    }
}

impl Default for Vp9Decoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Decodes the tile columns on threads, the loop filter following.
fn run<'a, P: Pixel>(
    f: &FrameShared<'a, P>,
    tiles: &[Vec<&'a [u8]>],
    cols: &[(usize, usize)],
    rows: &[Range<usize>],
    filter: Option<&lf::Frame<P>>,
    threads: usize,
) -> Result<adapt::Counts, Fail> {
    let sb_rows = f.mi_rows.div_ceil(8);
    let sb_cols = f.mi_cols.div_ceil(8);
    let decoded = Progress::new(cols.len());
    let filtered = Progress::new(sb_rows);
    let failed = AtomicBool::new(false);
    let counts: Vec<Mutex<Option<adapt::Counts>>> = cols.iter().map(|_| Mutex::new(None)).collect();
    let lf_jobs = if filter.is_some() { sb_rows } else { 0 };
    let jobs = cols.len() + lf_jobs;
    let next = AtomicUsize::new(0);
    let work = || loop {
        let j = next.fetch_add(1, Ordering::Relaxed);
        if j >= jobs {
            break;
        }
        if let Some(&(start, end)) = cols.get(j) {
            let mut tile = block::Tile::new(f, start, end);
            let mut ok = true;
            for (data, range) in tiles[j].iter().zip(rows) {
                if failed.load(Ordering::Relaxed)
                    || tile.rows(data, range.clone(), |sb_row| decoded.set(j, sb_row + 1)).is_err()
                {
                    ok = false;
                    break;
                }
            }
            if !ok {
                failed.store(true, Ordering::Relaxed);
            }
            decoded.set(j, sb_rows);
            *counts[j].lock().unwrap_or_else(|e| e.into_inner()) = Some(tile.counts);
        } else if let Some(filter) = filter {
            let row = j - cols.len();
            for col in 0..cols.len() {
                decoded.wait(col, (row + 2).min(sb_rows));
            }
            for sb_col in 0..sb_cols {
                if row > 0 {
                    filtered.wait(row - 1, (sb_col + 2).min(sb_cols));
                }
                if !failed.load(Ordering::Relaxed) {
                    lf::superblock(filter, row, sb_col);
                }
                filtered.set(row, sb_col + 1);
            }
        }
    };
    let width = crate::pool::width().min(threads).min(jobs).max(1);
    let work = &work;
    let tasks: Vec<Box<dyn FnOnce() + Send + '_>> = (0..width).map(|_| Box::new(work) as Box<dyn FnOnce() + Send>).collect();
    crate::pool::run_all(tasks);
    if failed.load(Ordering::Relaxed) {
        return Err(Fail);
    }
    let mut total = adapt::counts();
    for c in counts {
        if let Some(c) = c.into_inner().unwrap_or_else(|e| e.into_inner()) {
            for (t, v) in total.iter_mut().zip(c) {
                t[0] += v[0];
                t[1] += v[1];
            }
        }
    }
    Ok(total)
}

/// The picture as NV12, or P010 above 8 bits, chroma brought to 4:2:0.
fn output<P: Pixel>(pic: &Picture<P>, time: i64) -> DecodedFrame {
    let (w, hh) = (pic.width as usize, pic.height as usize);
    let (ew, eh) = (w.next_multiple_of(2), hh.next_multiple_of(2));
    let wide = pic.bit_depth > 8;
    let bytes = if wide { 2 } else { 1 };
    let stride = ew * bytes;
    let mut data = vec![0u8; stride * eh * 3 / 2];
    let (luma, chroma) = data.split_at_mut(stride * eh);
    let shift = 16 - pic.bit_depth as u32;
    let put = |out: &mut [u8], i: usize, v: i32| {
        if wide {
            out[i * 2..i * 2 + 2].copy_from_slice(&((v as u16) << shift).to_le_bytes());
        } else {
            out[i] = v as u8;
        }
    };
    let row = |plane: usize, y: usize| {
        let p = &pic.planes[plane];
        let (w, _) = pic.size(plane);
        &p.data[p.origin + y * p.stride..][..w]
    };
    for (y, out) in luma.chunks_exact_mut(stride).enumerate() {
        let src = row(0, y.min(hh - 1));
        if wide {
            for (o, s) in out.as_chunks_mut::<2>().0.iter_mut().zip(src) {
                *o = ((s.get() as u16) << shift).to_le_bytes();
            }
        } else {
            for (o, s) in out.iter_mut().zip(src) {
                *o = s.get() as u8;
            }
        }
        if ew > w {
            put(out, w, src[w - 1].get());
        }
    }
    let (cw, ch) = pic.size(1);
    let (sx, sy) = pic.ss;
    for (y, out) in chroma.chunks_exact_mut(stride).enumerate() {
        if (sx, sy) == (1, 1) {
            let (u, v) = (row(1, y), row(2, y));
            if wide {
                for ((o, &u), &v) in out.as_chunks_mut::<4>().0.iter_mut().zip(u).zip(v) {
                    o[..2].copy_from_slice(&((u.get() as u16) << shift).to_le_bytes());
                    o[2..].copy_from_slice(&((v.get() as u16) << shift).to_le_bytes());
                }
            } else {
                for ((o, &u), &v) in out.as_chunks_mut::<2>().0.iter_mut().zip(u).zip(v) {
                    *o = [u.get() as u8, v.get() as u8];
                }
            }
            continue;
        }
        for x in 0..ew / 2 {
            for plane in 1..3 {
                let at = |dx: usize, dy: usize| {
                    let px = ((x << (1 - sx)) + dx).min(cw - 1);
                    let py = ((y << (1 - sy)) + dy).min(ch - 1);
                    row(plane, py)[px].get()
                };
                let v = match (sx, sy) {
                    (1, 0) => (at(0, 0) + at(0, 1) + 1) >> 1,
                    (0, 1) => (at(0, 0) + at(1, 0) + 1) >> 1,
                    _ => (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1) + 2) >> 2,
                };
                put(out, x * 2 + plane - 1, v);
            }
        }
    }
    let shown = |n: usize| if n > 1 { n & !1 } else { n };
    let mut frame = DecodedFrame::from_planes(data, stride, eh, shown(w) as u32, shown(hh) as u32, pic.bit_depth, time);
    frame.full_range = pic.full_range;
    frame.matrix = crate::vp9::matrix(pic.color_space);
    frame
}

impl Backend for Vp9Decoder {
    fn configure(&mut self, _record: &[u8]) -> Result<()> {
        Ok(())
    }

    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        Vp9Decoder::decode(self, data, time)
    }

    fn flush(&mut self) -> Result<()> {
        Ok(())
    }

    fn reset(&mut self) {
        Vp9Decoder::reset(self)
    }

    fn receive(&mut self) -> Option<DecodedFrame> {
        Vp9Decoder::receive(self)
    }
}
