//! Decoding a picture's slice segments (7.3.8, 8.4 to 8.6): the coding
//! tree, tiles and wavefront substreams, prediction, residuals and
//! reconstruction, with the in-loop filters following row by row.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use super::cabac::{self, Cabac, Contexts};
use super::filter;
use super::inter::{self, Weight};
use super::intra;
use super::palette::Predictor;
use super::picture::{Motion, Picture};
use super::tables::*;
use crate::hevc::{self, Pps, Slice, Sps};

/// Zero bytes after the slice data.
pub(super) const PADDING: usize = 16;

/// A reference picture as a slice sees it.
#[derive(Clone)]
pub(super) struct RefPic {
    pub pic: Arc<Picture>,
    pub poc: i32,
    pub long: bool,
}

/// One slice segment to decode.
pub(super) struct SliceJob {
    pub header: Slice,
    /// The NAL unit without emulation prevention, [`PADDING`] zeros after it.
    pub data: Vec<u8>,
    /// Where `slice_segment_data()` starts in `data`.
    pub start: usize,
    /// Where each substream starts in `data`, by the entry points; empty
    /// when they don't add up.
    pub substreams: Vec<usize>,
    pub lists: [Vec<RefPic>; 2],
}

/// One picture to decode.
pub(super) struct PictureJob {
    pub pic: Arc<Picture>,
    pub sps: Arc<Sps>,
    pub pps: Arc<Pps>,
    pub slices: Vec<SliceJob>,
    /// What parts no slice covers are copied from.
    pub fallback: Option<Arc<Picture>>,
    /// Threads that may decode wavefront rows of the picture together.
    pub row_threads: usize,
    #[cfg(test)]
    pub hash: Option<super::hash::Expected>,
}

/// [`Block::flags`].
pub(super) const INTRA: u8 = 1;
pub(super) const SKIP: u8 = 2;
/// Left alone by the in-loop filters: PCM with its filter off, or lossless.
pub(super) const NO_FILTER: u8 = 4;
pub(super) const PCM: u8 = 8;
/// In a luma transform block with coefficients.
pub(super) const CODED: u8 = 16;
/// Palette coded: the deblocking filter leaves it alone.
pub(super) const PALETTE: u8 = 32;

/// What later blocks and the filters need of a decoded 4x4 luma block.
#[derive(Clone, Copy, Default)]
pub(super) struct Block {
    pub flags: u8,
    pub depth: u8,
    pub mode: u8,
    pub qp: i8,
}

/// Sample adaptive offsets of one CTB for each component.
#[derive(Clone, Copy, Default)]
pub(super) struct Sao {
    /// 0 off, 1 band, 2 edge.
    pub kind: [u8; 3],
    /// Band position or edge class.
    pub band: [u8; 3],
    pub offsets: [[i16; 4]; 3],
}

/// Geometry of a picture with its tiles (6.5).
pub(super) struct Layout {
    pub width: usize,
    pub height: usize,
    pub ctb_log2: u32,
    pub ctb: usize,
    /// Size in CTBs.
    pub wc: usize,
    pub hc: usize,
    pub min_tb_log2: u32,
    pub rs_to_ts: Vec<u32>,
    pub ts_to_rs: Vec<u32>,
    /// Tile of each CTB in raster order.
    pub tile: Vec<u16>,
    /// First CTB column of the tile of each CTB column.
    pub tile_x0: Vec<u16>,
    /// `MinTbAddrZs` of the CTB-aligned picture, rows of `wtb`.
    pub zs: Vec<u32>,
    pub wtb: usize,
}

impl Layout {
    pub fn new(sps: &Sps, pps: &Pps) -> Self {
        let ctb_log2 = sps.log2_min_cb + sps.log2_diff_max_min_cb;
        let ctb = 1usize << ctb_log2;
        let (width, height) = (sps.width as usize, sps.height as usize);
        let (wc, hc) = (width.div_ceil(ctb), height.div_ceil(ctb));
        let bounds = |count: usize, tiles: usize, coded: &[u32]| -> Vec<usize> {
            let mut b = vec![0];
            for i in 0..tiles {
                let size = if pps.uniform_spacing || !pps.tiles {
                    (i + 1) * count / tiles - i * count / tiles
                } else if i + 1 < tiles {
                    coded.get(i).copied().unwrap_or(1) as usize
                } else {
                    count.saturating_sub(b[i])
                };
                b.push((b[i] + size).min(count));
            }
            *b.last_mut().unwrap() = count;
            b
        };
        let (columns, rows) = if pps.tiles {
            ((pps.tile_columns_minus1 as usize + 1).min(wc), (pps.tile_rows_minus1 as usize + 1).min(hc))
        } else {
            (1, 1)
        };
        let col_bd = bounds(wc, columns, &pps.column_widths);
        let row_bd = bounds(hc, rows, &pps.row_heights);
        let tile_of = |bd: &[usize], v: usize| bd.iter().rposition(|&b| b <= v).unwrap_or(0).min(bd.len() - 2);
        let mut rs_to_ts = vec![0u32; wc * hc];
        let mut tile = vec![0u16; wc * hc];
        for rs in 0..wc * hc {
            let (tx, ty) = (rs % wc, rs / wc);
            let (ti, tj) = (tile_of(&col_bd, tx), tile_of(&row_bd, ty));
            let mut v = 0;
            for i in 0..ti {
                v += (row_bd[tj + 1] - row_bd[tj]) * (col_bd[i + 1] - col_bd[i]);
            }
            for j in 0..tj {
                v += wc * (row_bd[j + 1] - row_bd[j]);
            }
            v += (ty - row_bd[tj]) * (col_bd[ti + 1] - col_bd[ti]) + tx - col_bd[ti];
            rs_to_ts[rs] = v as u32;
            tile[rs] = (tj * columns + ti) as u16;
        }
        let mut ts_to_rs = vec![0u32; wc * hc];
        for (rs, &ts) in rs_to_ts.iter().enumerate() {
            ts_to_rs[ts as usize] = rs as u32;
        }
        let tile_x0 = (0..wc).map(|x| col_bd[tile_of(&col_bd, x)] as u16).collect();
        let min_tb_log2 = sps.log2_min_tb.min(ctb_log2);
        let shift = ctb_log2 - min_tb_log2;
        let (wtb, htb) = (wc << shift, hc << shift);
        let mut zs = vec![0u32; wtb * htb];
        for y in 0..htb {
            for x in 0..wtb {
                let rs = (y >> shift) * wc + (x >> shift);
                let mut v = rs_to_ts[rs] << (2 * shift);
                for i in 0..shift {
                    let m = 1usize << i;
                    v += (if m & x != 0 { m * m } else { 0 } + if m & y != 0 { 2 * m * m } else { 0 }) as u32;
                }
                zs[y * wtb + x] = v;
            }
        }
        Self { width, height, ctb_log2, ctb, wc, hc, min_tb_log2, rs_to_ts, ts_to_rs, tile, tile_x0, zs, wtb }
    }

    #[inline(always)]
    pub fn zs_at(&self, x: usize, y: usize) -> u32 {
        self.zs[(y >> self.min_tb_log2) * self.wtb + (x >> self.min_tb_log2)]
    }

    #[inline(always)]
    pub fn ctb_of(&self, x: usize, y: usize) -> usize {
        (y >> self.ctb_log2) * self.wc + (x >> self.ctb_log2)
    }
}

/// What the filters need of each slice segment.
#[derive(Clone, Copy, Default)]
pub(super) struct SliceFilter {
    pub deblock: bool,
    pub beta_offset: i32,
    pub tc_offset: i32,
    pub across_slices: bool,
    pub sao_luma: bool,
    pub sao_chroma: bool,
}

/// Values the threads decoding a picture share. Each is written by one
/// thread before others read it, the order of wavefront rows keeping them
/// apart.
pub(super) struct Cells<T>(Vec<UnsafeCell<T>>);

// SAFETY: See above; no element is written while another thread reads it.
unsafe impl<T: Send> Sync for Cells<T> {}

impl<T> Default for Cells<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T: Copy> Cells<T> {
    fn reset(&mut self, len: usize, value: T) {
        self.0.clear();
        self.0.resize_with(len, || UnsafeCell::new(value));
    }

    #[inline(always)]
    pub fn get(&self, i: usize) -> T {
        // SAFETY: No thread writes this element now (see the type).
        unsafe { *self.0[i].get() }
    }

    #[inline(always)]
    pub fn set(&self, i: usize, value: T) {
        // SAFETY: Only this thread touches this element now (see the type).
        unsafe { *self.0[i].get() = value }
    }
}

/// SliceAddrRs of each CTB, which threads decoding other tiles or slices
/// of the picture may look at while it is written.
#[derive(Default)]
pub(super) struct Addrs(Vec<AtomicI32>);

impl Addrs {
    fn reset(&mut self, len: usize, value: i32) {
        self.0.clear();
        self.0.resize_with(len, || AtomicI32::new(value));
    }

    #[inline(always)]
    pub fn get(&self, i: usize) -> i32 {
        self.0[i].load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn set(&self, i: usize, value: i32) {
        self.0[i].store(value, Ordering::Relaxed)
    }
}

/// What the threads decoding a picture share.
#[derive(Default)]
pub(super) struct Grid {
    /// 4x4 blocks of the CTB-aligned picture, rows of `w4`.
    pub blocks: Cells<Block>,
    pub w4: usize,
    /// Boundary strength of the left and the top edge of each 4x4 block.
    pub bs_v: Cells<u8>,
    pub bs_h: Cells<u8>,
    /// Slice segment index of each CTB, `u16::MAX` before it is decoded.
    pub ctb_slice: Cells<u16>,
    /// SliceAddrRs of each CTB, -1 before it is decoded.
    pub ctb_addr: Addrs,
    pub sao: Cells<Sao>,
    pub filters: Vec<SliceFilter>,
    pub scales: Option<(hevc::ScalingLists, Box<Scales>)>,
    /// Whether the picture uses scaling lists.
    pub scaling: bool,
}

/// Buffers of one decoding thread.
pub(super) struct Local {
    pub mc: inter::Buffers,
    pub pred: [Vec<i16>; 2],
    pub coeffs: Vec<i32>,
    /// The luma residual, for cross-component prediction.
    pub res_y: Vec<i32>,
    /// Residuals of the three components of a transform unit with the
    /// adaptive colour transform.
    pub act: [Vec<i32>; 3],
    /// Samples of the picture itself a block is predicted from.
    pub copy: Vec<u16>,
}

impl Default for Local {
    fn default() -> Self {
        Self {
            mc: Default::default(),
            pred: [vec![0; 64 * 64], vec![0; 64 * 64]],
            coeffs: vec![0; 32 * 32],
            res_y: vec![0; 32 * 32],
            act: [vec![0; 32 * 32], vec![0; 32 * 32], vec![0; 32 * 32]],
            copy: Vec::new(),
        }
    }
}

/// State of a picture decoded one CTB after another.
#[derive(Default)]
pub(super) struct Seq {
    /// CTBs left to decode in each CTB row.
    row_left: Vec<u32>,
    /// Complete rows from the top.
    rows: usize,
    wpp: Option<(Contexts, Predictor)>,
    dependent: Option<(Contexts, i32, Predictor)>,
    pub filter: filter::State,
}

/// Per thread buffers kept from picture to picture.
#[derive(Default)]
pub(super) struct Scratch {
    layout: Option<(Arc<Sps>, Arc<Pps>, Arc<Layout>)>,
    pub g: Grid,
    pub t: Local,
    pub seq: Seq,
    /// Buffers of the threads helping with wavefront rows.
    helpers: Vec<Local>,
}

/// How far each CTB row of a picture decoded by rows, tiles or slices in
/// parallel has come.
struct Rows {
    /// CTBs done in each row.
    done: Vec<AtomicUsize>,
    /// The contexts and palette predictor after each row's second CTB.
    contexts: Vec<Mutex<Option<(Contexts, Predictor)>>>,
    /// Chains of CTBs finished, when the picture is decoded by chains, or
    /// 1 once a picture decoded one CTB after another is.
    finished: AtomicUsize,
    lock: Mutex<()>,
    changed: Condvar,
}

impl Rows {
    fn new(hc: usize) -> Self {
        Self {
            done: (0..hc).map(|_| AtomicUsize::new(0)).collect(),
            contexts: (0..hc).map(|_| Mutex::new(None)).collect(),
            finished: AtomicUsize::new(0),
            lock: Mutex::new(()),
            changed: Condvar::new(),
        }
    }

    fn set(&self, row: usize, done: usize) {
        self.done[row].store(done, Ordering::Release);
        self.notify();
    }

    fn add(&self, row: usize) {
        self.done[row].fetch_add(1, Ordering::Release);
        self.notify();
    }

    fn notify(&self) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.changed.notify_all();
    }

    /// Waits until `row` has `count` CTBs done.
    fn wait(&self, row: usize, count: usize) {
        self.wait_for(|| self.done[row].load(Ordering::Acquire) >= count);
    }

    fn wait_for(&self, ready: impl Fn() -> bool) {
        if ready() {
            return;
        }
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while !ready() {
            guard = self.changed.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Scaling factors m[x][y] by size, for the six matrices (8.6.4.2).
pub(super) struct Scales {
    pub m: [[Vec<u8>; 6]; 4],
}

impl Scales {
    fn new(l: &hevc::ScalingLists) -> Box<Self> {
        let mut m: [[Vec<u8>; 6]; 4] = Default::default();
        for (size, lists) in m.iter_mut().enumerate() {
            let n = 4usize << size;
            for (matrix, out) in lists.iter_mut().enumerate() {
                // 32x32 chroma matrices (4:4:4 only) are the 16x16 ones' lists.
                let (size_c, coded) = if size == 3 && matrix % 3 != 0 { (2, matrix) } else { (size, matrix) };
                *out = vec![0; n * n];
                let list = &l.lists[size_c][coded];
                if size == 0 {
                    for (i, &(x, y)) in SCAN4[0].iter().enumerate() {
                        out[y as usize * 4 + x as usize] = list[i];
                    }
                    continue;
                }
                let up = n / 8;
                for (i, &(x, y)) in DIAG8.iter().enumerate() {
                    for j in 0..up {
                        for k in 0..up {
                            out[(y as usize * up + j) * n + x as usize * up + k] = list[i];
                        }
                    }
                }
                if size >= 2 {
                    out[0] = l.dc[size_c - 2][coded];
                }
            }
        }
        Box::new(Self { m })
    }
}

fn bad<T>() -> Result<T, ()> {
    Err(())
}

/// Decodes a picture, publishing rows as they become final.
pub(super) fn decode_picture(job: &PictureJob, s: &mut Scratch) {
    let layout = match &s.layout {
        Some((sps, pps, l)) if Arc::ptr_eq(sps, &job.sps) && Arc::ptr_eq(pps, &job.pps) => l.clone(),
        _ => {
            let l = Arc::new(Layout::new(&job.sps, &job.pps));
            s.layout = Some((job.sps.clone(), job.pps.clone(), l.clone()));
            l
        }
    };
    let pic = &*job.pic;
    let l = &*layout;
    let w4 = (l.wc * l.ctb) / 4;
    let h4 = (l.hc * l.ctb) / 4;
    let ctbs = l.wc * l.hc;
    let g = &mut s.g;
    g.w4 = w4;
    g.blocks.reset(w4 * h4, Block::default());
    g.bs_v.reset(w4 * h4, 0);
    g.bs_h.reset(w4 * h4, 0);
    g.ctb_slice.reset(ctbs, u16::MAX);
    g.ctb_addr.reset(ctbs, -1);
    g.sao.reset(ctbs, Sao::default());
    g.filters.clear();
    for slice in &job.slices {
        let h = &slice.header;
        g.filters.push(SliceFilter {
            deblock: !h.deblocking_disabled,
            beta_offset: h.beta_offset_div2 * 2,
            tc_offset: h.tc_offset_div2 * 2,
            across_slices: h.loop_filter_across_slices,
            sao_luma: h.sao_luma,
            sao_chroma: h.sao_chroma,
        });
    }
    let scaling = job.sps.scaling.as_ref().map(|s| job.pps.scaling.as_ref().unwrap_or(s));
    g.scaling = scaling.is_some();
    if let Some(lists) = scaling {
        let fresh = match &g.scales {
            Some((old, _)) => old.lists != lists.lists || old.dc != lists.dc,
            None => true,
        };
        if fresh {
            g.scales = Some((lists.clone(), Scales::new(lists)));
        }
    }
    let seq = &mut s.seq;
    seq.row_left.clear();
    seq.row_left.resize(l.hc, l.wc as u32);
    seq.rows = 0;
    seq.wpp = None;
    seq.dependent = None;
    // SAFETY: Nothing reads a picture's motion before its rows are published.
    unsafe { pic.motion.write(0..pic.motion.len()) }.fill(Motion::INTRA);
    seq.filter.start(job, l);

    if by_rows(job, l) {
        decode_rows(job, l, s);
    } else if let Some(chains) = chains(job, l) {
        decode_chains(job, l, s, &chains);
    } else if job.row_threads > 1 && !job.pps.scc.curr_pic_ref {
        decode_piped(job, l, s);
    } else {
        decode_slices(job, l, &s.g, &mut s.t, &mut s.seq, None);
    }
    let rest = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        conceal(job, l, &s.g);
        filter::finish(job, l, &s.g, &mut s.seq.filter);
    }));
    if rest.is_err() {
        pic.publish(pic.height);
    }
}

/// Decodes the slice segments of a picture one CTB after another, filtering
/// rows as they complete unless `rows` takes them to another thread.
fn decode_slices(job: &PictureJob, l: &Layout, g: &Grid, t: &mut Local, seq: &mut Seq, rows: Option<&Rows>) {
    let mut previous_addr = -1;
    for (index, slice) in job.slices.iter().enumerate() {
        let h = &slice.header;
        let addr = if h.dependent && previous_addr >= 0 { previous_addr } else { h.address as i32 };
        previous_addr = addr;
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = Dec::new(job, l, g, t, Some(&mut *seq), rows, index, addr).slice(None);
        }));
        if run.is_err() {
            break;
        }
    }
}

/// Decodes a picture one CTB after another while a thread of its own
/// deblocks and filters the rows already decoded.
fn decode_piped(job: &PictureJob, l: &Layout, s: &mut Scratch) {
    let rows = Rows::new(l.hc);
    let Scratch { g, t, seq, .. } = s;
    let g = &*g;
    let mut filter = std::mem::take(&mut seq.filter);
    let piped = std::thread::scope(|scope| {
        let (rows, filter) = (&rows, &mut filter);
        let work = move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut complete = 0;
                loop {
                    let all = || rows.finished.load(Ordering::Acquire) > 0;
                    rows.wait_for(|| complete >= l.hc || rows.done[complete].load(Ordering::Acquire) >= l.wc || all());
                    while complete < l.hc && rows.done[complete].load(Ordering::Acquire) >= l.wc {
                        complete += 1;
                    }
                    filter::rows_decoded(job, l, g, filter, complete);
                    if complete >= l.hc || all() {
                        break;
                    }
                }
            }));
        };
        if std::thread::Builder::new().name("hevc filter".into()).spawn_scoped(scope, work).is_err() {
            return false;
        }
        decode_slices(job, l, g, t, seq, Some(rows));
        rows.finished.store(1, Ordering::Release);
        rows.notify();
        true
    });
    seq.filter = filter;
    if !piped {
        decode_slices(job, l, g, t, seq, None);
    }
}

/// Whether the picture is one slice of wavefront rows whose entry points
/// say where each starts, which threads can then decode together.
fn by_rows(job: &PictureJob, l: &Layout) -> bool {
    let [slice] = &job.slices[..] else { return false };
    job.row_threads > 1
        && job.pps.entropy_sync
        && !job.pps.tiles
        && l.hc > 1
        && slice.header.address == 0
        && slice.substreams.len() == l.hc
}

/// Decodes the rows of a [`by_rows`] picture on helper threads, each row
/// a CTB or two behind the one above, and filters rows here as they
/// complete.
fn decode_rows(job: &PictureJob, l: &Layout, s: &mut Scratch) {
    let threads = job.row_threads.min(l.hc);
    let rows = Rows::new(l.hc);
    if s.helpers.len() < threads {
        s.helpers.resize_with(threads, Local::default);
    }
    let (g, seq, helpers) = (&s.g, &mut s.seq, &mut s.helpers[..threads]);
    std::thread::scope(|scope| {
        for (i, t) in helpers.iter_mut().enumerate() {
            let rows = &rows;
            let work = move || {
                for r in (i..l.hc).step_by(threads) {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _ = Dec::new(job, l, g, t, None, Some(rows), 0, 0).row(r);
                    }));
                    // Whatever became of it, the rows below go on.
                    rows.set(r, l.wc);
                }
            };
            if std::thread::Builder::new().name(format!("hevc decode rows {i}")).spawn_scoped(scope, work).is_err() {
                for r in (i..l.hc).step_by(threads) {
                    rows.set(r, l.wc);
                }
            }
        }
        let mut complete = 0;
        while complete < l.hc {
            rows.wait(complete, l.wc);
            while complete < l.hc && rows.done[complete].load(Ordering::Acquire) >= l.wc {
                complete += 1;
            }
            filter::rows_decoded(job, l, g, &mut seq.filter, complete);
        }
    });
}

/// Part of a slice segment one thread decodes: the segment, its
/// SliceAddrRs, the tile start it begins at if not the segment's own start,
/// with where its substream begins, and the CTB in tile scan it stops at.
struct Run {
    index: usize,
    addr: i32,
    from: Option<(usize, usize)>,
    limit: usize,
}

/// CTBs that don't depend on others of the picture: runs of segments from
/// a tile start or an independent slice segment on, with the CTB in tile
/// scan each chain starts at.
struct Chain {
    start: usize,
    runs: Vec<Run>,
}

/// The chains of a picture of several tiles or slices that threads can
/// decode side by side, or `None` when there is one chain, no threads to
/// spare or the segments are out of order.
fn chains(job: &PictureJob, l: &Layout) -> Option<Vec<Chain>> {
    if job.row_threads < 2 || (job.slices.len() < 2 && !job.pps.tiles) {
        return None;
    }
    let total = l.wc * l.hc;
    let mut starts = Vec::with_capacity(job.slices.len());
    for slice in &job.slices {
        let rs = slice.header.address as usize;
        let ts = *l.rs_to_ts.get(rs)? as usize;
        if starts.last().is_some_and(|&last| ts <= last) {
            return None;
        }
        starts.push(ts);
    }
    let tile_start = |ts: usize| ts == 0 || l.tile[l.ts_to_rs[ts] as usize] != l.tile[l.ts_to_rs[ts - 1] as usize];
    let row_start = |ts: usize| {
        let x = l.ts_to_rs[ts] as usize % l.wc;
        job.pps.entropy_sync && x == l.tile_x0[x] as usize
    };
    let mut chains: Vec<Chain> = Vec::new();
    let mut previous_addr = -1;
    for (index, slice) in job.slices.iter().enumerate() {
        let h = &slice.header;
        let addr = if h.dependent && previous_addr >= 0 { previous_addr } else { h.address as i32 };
        previous_addr = addr;
        let (begin, end) = (starts[index], starts.get(index + 1).copied().unwrap_or(total));
        // Where the segment's pieces begin: its start, then each tile start
        // its substreams reach.
        let mut pieces = vec![(begin, None)];
        let mut substream = 0;
        for ts in begin + 1..end {
            if tile_start(ts) || row_start(ts) {
                substream += 1;
                let Some(&at) = slice.substreams.get(substream) else { break };
                if tile_start(ts) {
                    pieces.push((ts, Some((ts, at))));
                }
            }
        }
        for (i, &(ts, from)) in pieces.iter().enumerate() {
            let limit = pieces.get(i + 1).map_or(end, |p| p.0);
            let run = Run { index, addr, from, limit };
            match chains.last_mut() {
                Some(chain) if from.is_none() && h.dependent && !tile_start(ts) => chain.runs.push(run),
                _ => chains.push(Chain { start: ts, runs: vec![run] }),
            }
        }
    }
    (chains.len() > 1).then_some(chains)
}

/// Decodes the [`chains`] of a picture on helper threads, the first ones
/// first, and filters rows here as they complete.
fn decode_chains(job: &PictureJob, l: &Layout, s: &mut Scratch, chains: &[Chain]) {
    let threads = job.row_threads.min(chains.len());
    let rows = Rows::new(l.hc);
    let next = AtomicUsize::new(0);
    // The chain of each CTB in tile scan, by where it starts.
    let mut chain_of = vec![0u32; l.wc * l.hc];
    for (i, chain) in chains.iter().enumerate() {
        let end = chains.get(i + 1).map_or(chain_of.len(), |c| c.start);
        chain_of[chain.start..end].fill(chain.start as u32);
    }
    if s.helpers.len() < threads {
        s.helpers.resize_with(threads, Local::default);
    }
    let (g, seq, helpers) = (&s.g, &mut s.seq, &mut s.helpers[..threads]);
    let mut fixed = 0;
    std::thread::scope(|scope| {
        let mut spawned = 0;
        for (i, t) in helpers.iter_mut().enumerate() {
            let (rows, next) = (&rows, &next);
            let work = move || {
                loop {
                    let n = next.fetch_add(1, Ordering::Relaxed);
                    let Some(chain) = chains.get(n) else { break };
                    let mut own = Seq::default();
                    for run in &chain.runs {
                        let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let mut d = Dec::new(job, l, g, t, Some(&mut own), Some(rows), run.index, run.addr);
                            d.limit = run.limit;
                            d.chain = chain.start;
                            let _ = d.slice(run.from);
                        }));
                        if decoded.is_err() {
                            break;
                        }
                    }
                    rows.finished.fetch_add(1, Ordering::Release);
                    rows.notify();
                }
            };
            if std::thread::Builder::new().name(format!("hevc decode tiles {i}")).spawn_scoped(scope, work).is_ok() {
                spawned += 1;
            }
        }
        if spawned == 0 {
            // Left to be concealed.
            rows.finished.store(chains.len(), Ordering::Release);
        }
        let mut complete = 0;
        loop {
            let all = || rows.finished.load(Ordering::Acquire) >= chains.len();
            rows.wait_for(|| complete >= l.hc || rows.done[complete].load(Ordering::Acquire) >= l.wc || all());
            while complete < l.hc && rows.done[complete].load(Ordering::Acquire) >= l.wc {
                complete += 1;
            }
            chain_edges(job, l, g, &mut s.t, &chain_of, fixed..complete);
            fixed = complete;
            filter::rows_decoded(job, l, g, &mut seq.filter, complete);
            if complete >= l.hc || all() {
                break;
            }
        }
    });
    chain_edges(job, l, g, &mut s.t, &chain_of, fixed..l.hc);
}

/// Finds the strengths of the CTB edges in `rows` whose other side another
/// chain decoded, which the thread decoding the CTB left alone.
fn chain_edges(job: &PictureJob, l: &Layout, g: &Grid, t: &mut Local, chain_of: &[u32], rows: std::ops::Range<usize>) {
    if rows.is_empty() {
        return;
    }
    let d = Dec::new(job, l, g, t, None, None, 0, 0);
    for rs in rows.start * l.wc..rows.end * l.wc {
        let chain = chain_of[l.rs_to_ts[rs] as usize] as usize;
        let (x, y) = (rs % l.wc, rs / l.wc);
        if x > 0 && (l.rs_to_ts[rs - 1] as usize) < chain {
            d.ctb_edge(rs, true);
        }
        if y > 0 && (l.rs_to_ts[rs - l.wc] as usize) < chain {
            d.ctb_edge(rs, false);
        }
    }
}

/// Fills the CTBs no slice decoded from the fallback picture, or grey.
fn conceal(job: &PictureJob, l: &Layout, g: &Grid) {
    let pic = &*job.pic;
    let depth = job.sps.bit_depth_luma;
    let depth_c = job.sps.bit_depth_chroma;
    let same = |f: &&Arc<Picture>| f.width == pic.width && f.height == pic.height && f.chroma == pic.chroma;
    let fallback = job.fallback.as_ref().filter(same);
    if let Some(f) = fallback {
        f.wait(f.height);
    }
    let c = pic.chroma;
    let planes = if c.planes { 3 } else { 1 };
    for rs in 0..l.wc * l.hc {
        if g.ctb_slice.get(rs) != u16::MAX {
            continue;
        }
        let (x0, y0) = ((rs % l.wc) * l.ctb, (rs / l.wc) * l.ctb);
        let (x1, y1) = ((x0 + l.ctb).min(pic.width), (y0 + l.ctb).min(pic.height));
        for plane in 0..planes {
            let grey = if plane == 0 { 1u16 << (depth - 1) } else { 1 << (depth_c - 1) };
            let (sx, sy) = if plane == 0 { (0, 0) } else { (c.sx, c.sy) };
            let (buf, source) = match plane {
                0 => (&pic.luma, fallback.map(|f| &f.luma)),
                1 => (&pic.cb, fallback.map(|f| &f.cb)),
                _ => (&pic.cr, fallback.map(|f| &f.cr)),
            };
            let stride = pic.width >> sx;
            for y in y0 >> sy..y1 >> sy {
                let range = y * stride + (x0 >> sx)..y * stride + (x1 >> sx);
                // SAFETY: These rows aren't published yet; the fallback's are final.
                let row = unsafe { buf.write(range.clone()) };
                match source {
                    Some(src) => row.copy_from_slice(unsafe { src.read(range) }),
                    None => row.fill(grey),
                }
            }
        }
        for y in (y0..y1).step_by(4) {
            for x in (x0..x1).step_by(4) {
                g.blocks.set((y / 4) * g.w4 + x / 4, Block { flags: INTRA | NO_FILTER, depth: 0, mode: 1, qp: 26 });
            }
        }
        g.ctb_slice.set(rs, u16::MAX - 1);
        g.ctb_addr.set(rs, -2);
    }
}

/// Decoding state of one slice segment.
pub(super) struct Dec<'a> {
    pub job: &'a PictureJob,
    pub slice: &'a SliceJob,
    pub h: &'a Slice,
    pub sps: &'a Sps,
    pub pps: &'a Pps,
    pub l: &'a Layout,
    pub pic: &'a Picture,
    pub g: &'a Grid,
    pub t: &'a mut Local,
    /// The picture's state when it is decoded one CTB after another.
    seq: Option<&'a mut Seq>,
    /// Progress of the rows when they are decoded in parallel.
    rows: Option<&'a Rows>,
    /// The CTBs this segment may decode end at this one in tile scan; the
    /// chain of CTBs it is part of starts at `chain`.
    limit: usize,
    pub chain: usize,
    pub index: usize,
    /// SliceAddrRs.
    pub addr: i32,
    pub slice_qp: i32,
    pub init_type: usize,
    pub depth_y: u32,
    pub depth_c: u32,
    /// QpY of the current CU, the QG's prediction and the last CU's.
    pub qp_y: i32,
    qp_pred: i32,
    pub last_qp: i32,
    first_qg: bool,
    pub qp_delta_coded: bool,
    pub qp_delta: i32,
    pub log2_qg: u32,
    pub max_merge: usize,
    /// The CTB being decoded: raster address and top-left sample.
    pub ctb_rs: usize,
    pub ctb_x: usize,
    pub ctb_y: usize,
    /// Explicit weights by list and reference: luma, Cb, Cr.
    pub weights: Option<[Vec<[Weight; 3]>; 2]>,
    /// Whether no reference comes after the picture (NoBackwardPredFlag).
    pub no_backward: bool,
    /// IntraPredModeC of the current CU, by prediction block in 4:4:4.
    pub chroma_modes: [u32; 4],
    /// Whether intra_chroma_pred_mode is 4 for each.
    pub chroma_dm: [bool; 4],
    pub bypass: bool,
    /// ChromaArrayType, and log2 of SubWidthC and SubHeightC.
    pub cat: u32,
    pub sx: u32,
    pub sy: u32,
    /// CuQpOffsetCb and CuQpOffsetCr, and IsCuChromaQpOffsetCoded.
    pub cu_qp_offset: [i32; 2],
    pub cu_qp_offset_coded: bool,
    pub log2_chroma_qg: u32,
    /// The palette predictor, and the one slices, tiles and rows start with.
    pub palette: Predictor,
    fresh_palette: Predictor,
    /// tu_residual_act_flag of the transform unit.
    pub act: bool,
    /// TwoVersionsOfCurrDecPicFlag.
    pub two_versions: bool,
}

impl<'a> Dec<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        job: &'a PictureJob,
        l: &'a Layout,
        g: &'a Grid,
        t: &'a mut Local,
        seq: Option<&'a mut Seq>,
        rows: Option<&'a Rows>,
        index: usize,
        addr: i32,
    ) -> Self {
        let slice = &job.slices[index];
        let h = &slice.header;
        let (sps, pps) = (&*job.sps, &*job.pps);
        let depth_y = sps.bit_depth_luma;
        let depth_c = sps.bit_depth_chroma;
        let slice_qp = 26 + pps.init_qp_minus26 + h.qp_delta;
        let init_type = match h.kind {
            hevc::I => 0,
            hevc::P => 1 + h.cabac_init as usize,
            _ => 2 - h.cabac_init as usize,
        };
        let weights = h.weights.as_ref().map(|w| {
            let chroma_log2 = (w.luma_log2_denom as i32 + w.delta_chroma_log2_denom).clamp(0, 7) as u32;
            let high = sps.rext.high_precision_offsets;
            let (sy, sc) = if high { (0, 0) } else { (depth_y - 8, depth_c - 8) };
            let half = if high { 1 << (depth_c - 1) } else { 128 };
            [0, 1].map(|list| {
                (0..slice.lists[list].len())
                    .map(|i| {
                        let (dw, off) = w.luma.get(list).and_then(|v| v.get(i)).copied().unwrap_or((0, 0));
                        let luma = Weight { w: (1 << w.luma_log2_denom) + dw, o: off << sy, log2: w.luma_log2_denom };
                        let chroma = w.chroma.get(list).and_then(|v| v.get(i)).copied().unwrap_or([(0, 0); 2]);
                        let [cb, cr] = chroma.map(|(dw, doff)| {
                            let weight = (1 << chroma_log2) + dw;
                            let o = (half + doff - ((half * weight) >> chroma_log2)).clamp(-half, half - 1);
                            Weight { w: weight, o: o << sc, log2: chroma_log2 }
                        });
                        [luma, cb, cr]
                    })
                    .collect()
            })
        });
        let poc = job.pic.poc;
        let no_backward = slice.lists.iter().flatten().all(|r| r.poc <= poc);
        let log2_qg = (l.ctb_log2).saturating_sub(pps.diff_cu_qp_delta_depth);
        let chroma = job.pic.chroma;
        let cat = if chroma.planes { sps.chroma_format } else { 0 };
        let log2_chroma_qg = l.ctb_log2.saturating_sub(pps.rext.chroma_qp_offsets.as_ref().map_or(0, |o| o.0));
        let fresh_palette = Predictor::initial(sps, pps);
        Self {
            job,
            slice,
            h,
            sps,
            pps,
            l,
            pic: &job.pic,
            g,
            t,
            seq,
            rows,
            limit: l.wc * l.hc,
            chain: 0,
            index,
            addr,
            slice_qp,
            init_type,
            depth_y,
            depth_c,
            qp_y: slice_qp,
            qp_pred: slice_qp,
            last_qp: slice_qp,
            first_qg: true,
            qp_delta_coded: false,
            qp_delta: 0,
            bypass: false,
            log2_qg,
            max_merge: 5usize.saturating_sub(h.five_minus_max_num_merge_cand as usize).max(1),
            ctb_rs: 0,
            ctb_x: 0,
            ctb_y: 0,
            weights,
            no_backward,
            chroma_modes: [0; 4],
            chroma_dm: [false; 4],
            cat,
            sx: chroma.sx,
            sy: chroma.sy,
            cu_qp_offset: [0; 2],
            cu_qp_offset_coded: false,
            log2_chroma_qg,
            palette: fresh_palette,
            fresh_palette,
            act: false,
            two_versions: pps.scc.curr_pic_ref && (sps.sao || !pps.deblocking_disabled || pps.deblocking_override),
        }
    }

    #[inline(always)]
    pub fn block(&self, x: usize, y: usize) -> Block {
        self.g.blocks.get((y >> 2) * self.g.w4 + (x >> 2))
    }

    /// Whether the luma sample at `xn`, `yn` is decoded and in the slice
    /// and tile of the block at `xc`, `yc` (6.4.1).
    #[inline(always)]
    pub fn available(&self, xc: usize, yc: usize, xn: isize, yn: isize) -> bool {
        if xn < 0 || yn < 0 || xn as usize >= self.l.width || yn as usize >= self.l.height {
            return false;
        }
        let (xn, yn) = (xn as usize, yn as usize);
        if self.l.zs_at(xn, yn) > self.l.zs_at(xc, yc) {
            return false;
        }
        let ctb = self.l.ctb_of(xn, yn);
        self.l.tile[ctb] == self.l.tile[self.ctb_rs] && self.g.ctb_addr.get(ctb) == self.addr
    }

    /// Motion of the 4x4 block at luma `x`, `y` of this picture.
    #[inline(always)]
    pub fn motion(&self, x: usize, y: usize) -> Motion {
        let at = (y >> 2) * (self.pic.width >> 2) + (x >> 2);
        // SAFETY: This thread writes the picture's motion; nothing else
        // reads it before its rows are published.
        unsafe { self.pic.motion.read(at..at + 1)[0] }
    }

    fn set_blocks(&mut self, x0: usize, y0: usize, size: usize, f: impl Fn(&mut Block)) {
        let w4 = self.g.w4;
        for y in (y0 >> 2)..((y0 + size) >> 2) {
            for i in y * w4 + (x0 >> 2)..y * w4 + ((x0 + size) >> 2) {
                let mut b = self.g.blocks.get(i);
                f(&mut b);
                self.g.blocks.set(i, b);
            }
        }
    }

    /// The slice segment's CTUs (7.3.8.1), or those from `from`: a tile
    /// start in it, with where its substream begins.
    fn slice(&mut self, from: Option<(usize, usize)>) -> Result<(), ()> {
        let l = self.l;
        let total = l.wc * l.hc;
        let first_rs = self.h.address as usize;
        if first_rs >= total || !(-(6 * (self.depth_y as i32 - 8))..=51).contains(&self.slice_qp) {
            return bad();
        }
        let data = &self.slice.data[..];
        let (mut ts, start) = from.unwrap_or((l.rs_to_ts[first_rs] as usize, self.slice.start));
        let fresh = cabac::contexts(self.init_type, self.slice_qp);
        let mut c = Cabac::new(data, start, fresh);
        let mut first = true;
        if from.is_none()
            && self.h.dependent
            && let Some((_, qp, _)) = self.seq.as_ref().and_then(|s| s.dependent)
        {
            self.last_qp = qp;
            self.first_qg = false;
        }
        loop {
            let rs = l.ts_to_rs[ts] as usize;
            let (cx, cy) = (rs % l.wc, rs / l.wc);
            let new_tile = ts == 0 || l.tile[rs] != l.tile[l.ts_to_rs[ts - 1] as usize];
            let row_start = self.pps.entropy_sync && cx == l.tile_x0[cx] as usize;
            self.ctb_rs = rs;
            (self.ctb_x, self.ctb_y) = (cx << l.ctb_log2, cy << l.ctb_log2);
            if !first && (new_tile || row_start) {
                c.start(c.aligned_position());
            }
            if first || new_tile || row_start {
                // The CTB above and to the right, for wavefronts.
                let up = || cx + 1 < l.wc && self.available(self.ctb_x, self.ctb_y, (self.ctb_x + l.ctb) as isize, self.ctb_y as isize - 1);
                let start = (fresh, self.fresh_palette);
                (c.ctx, self.palette) = if new_tile {
                    start
                } else if row_start {
                    match self.seq.as_ref().and_then(|s| s.wpp) {
                        Some(saved) if up() => saved,
                        _ => start,
                    }
                } else if self.h.dependent {
                    self.seq.as_ref().and_then(|s| s.dependent).map_or(start, |d| (d.0, d.2))
                } else {
                    start
                };
                if new_tile || row_start || (first && !self.h.dependent) {
                    self.first_qg = true;
                }
            }
            first = false;
            self.g.ctb_addr.set(rs, self.addr);
            self.g.ctb_slice.set(rs, self.index as u16);
            self.sao_syntax(&mut c, cx, cy)?;
            self.quadtree(&mut c, self.ctb_x, self.ctb_y, l.ctb_log2, 0)?;
            let end = c.terminate() == 1;
            if self.pps.entropy_sync
                && cx == l.tile_x0[cx] as usize + 1
                && let Some(seq) = self.seq.as_deref_mut()
            {
                seq.wpp = Some((c.ctx, self.palette));
            }
            if c.overrun() {
                return bad();
            }
            self.ctb_done(cy);
            ts += 1;
            if end {
                if self.pps.dependent_slices
                    && let Some(seq) = self.seq.as_deref_mut()
                {
                    seq.dependent = Some((c.ctx, self.last_qp, self.palette));
                }
                return Ok(());
            }
            if ts >= total {
                return bad();
            }
            let next = l.ts_to_rs[ts] as usize;
            let nx = next % l.wc;
            let subset = (self.pps.tiles && l.tile[next] != l.tile[rs]) || (self.pps.entropy_sync && nx == l.tile_x0[nx] as usize);
            if subset && c.terminate() != 1 {
                return bad();
            }
            if ts >= self.limit {
                // The next tile is another thread's.
                return Ok(());
            }
        }
    }

    /// One CTB decoded; the filters take the rows that are complete.
    fn ctb_done(&mut self, row: usize) {
        if let Some(rows) = self.rows {
            if self.seq.is_some() {
                rows.add(row);
            } else {
                rows.set(row, self.ctb_rs % self.l.wc + 1);
            }
            return;
        }
        let Some(seq) = self.seq.as_deref_mut() else { return };
        seq.row_left[row] = seq.row_left[row].saturating_sub(1);
        if seq.row_left[row] == 0 {
            while seq.rows < self.l.hc && seq.row_left[seq.rows] == 0 {
                seq.rows += 1;
            }
            filter::rows_decoded(self.job, self.l, self.g, &mut seq.filter, seq.rows);
        }
    }

    /// One wavefront row of a picture of one slice, the row above being
    /// decoded at the same time: each CTB waits for the one above and to
    /// its right.
    fn row(&mut self, r: usize) -> Result<(), ()> {
        let (l, Some(rows)) = (self.l, self.rows) else { return bad() };
        if !(-(6 * (self.depth_y as i32 - 8))..=51).contains(&self.slice_qp) {
            return bad();
        }
        let start = *self.slice.substreams.get(r).ok_or(())?;
        let fresh = cabac::contexts(self.init_type, self.slice_qp);
        let mut ctx = fresh;
        if r > 0 && l.wc > 1 {
            rows.wait(r - 1, 2);
            if let Some((above, palette)) = *rows.contexts[r - 1].lock().unwrap_or_else(|e| e.into_inner()) {
                ctx = above;
                self.palette = palette;
            }
        }
        let mut c = Cabac::new(&self.slice.data, start, ctx);
        self.first_qg = true;
        for cx in 0..l.wc {
            if r > 0 {
                rows.wait(r - 1, (cx + 2).min(l.wc));
            }
            let rs = r * l.wc + cx;
            self.ctb_rs = rs;
            (self.ctb_x, self.ctb_y) = (cx << l.ctb_log2, r << l.ctb_log2);
            self.g.ctb_addr.set(rs, self.addr);
            self.g.ctb_slice.set(rs, self.index as u16);
            self.sao_syntax(&mut c, cx, r)?;
            self.quadtree(&mut c, self.ctb_x, self.ctb_y, l.ctb_log2, 0)?;
            let end = c.terminate() == 1;
            if cx == 1 {
                *rows.contexts[r].lock().unwrap_or_else(|e| e.into_inner()) = Some((c.ctx, self.palette));
            }
            if c.overrun() {
                return bad();
            }
            self.ctb_done(r);
            if end {
                break;
            }
        }
        Ok(())
    }

    /// sao() (7.3.8.3).
    fn sao_syntax(&mut self, c: &mut Cabac, cx: usize, cy: usize) -> Result<(), ()> {
        if !self.h.sao_luma && !self.h.sao_chroma {
            return Ok(());
        }
        let l = self.l;
        let rs = cy * l.wc + cx;
        if cx > 0 {
            let left = rs - 1;
            if l.tile[left] == l.tile[rs] && self.g.ctb_addr.get(left) == self.addr && c.decision(SAO_MERGE) == 1 {
                self.g.sao.set(rs, self.g.sao.get(left));
                return Ok(());
            }
        }
        if cy > 0 {
            let up = rs - l.wc;
            if l.tile[up] == l.tile[rs] && self.g.ctb_addr.get(up) == self.addr && c.decision(SAO_MERGE) == 1 {
                self.g.sao.set(rs, self.g.sao.get(up));
                return Ok(());
            }
        }
        let mut sao = Sao::default();
        for ci in 0..3 {
            if (ci == 0 && !self.h.sao_luma) || (ci > 0 && !self.h.sao_chroma) {
                continue;
            }
            if ci == 2 {
                sao.kind[2] = sao.kind[1];
                sao.band[2] = sao.band[1];
            } else if c.decision(SAO_TYPE) == 0 {
                sao.kind[ci] = 0;
            } else {
                sao.kind[ci] = if c.bypass() == 0 { 1 } else { 2 };
            }
            if sao.kind[ci] == 0 {
                continue;
            }
            let depth = if ci == 0 { self.depth_y } else { self.depth_c };
            let max = (1 << (depth.min(10) - 5)) - 1;
            let mut abs = [0i16; 4];
            for a in &mut abs {
                let mut v = 0;
                while v < max && c.bypass() == 1 {
                    v += 1;
                }
                *a = v;
            }
            let r = &self.pps.rext;
            let scale = if ci == 0 { r.log2_sao_offset_scale_luma } else { r.log2_sao_offset_scale_chroma };
            if sao.kind[ci] == 1 {
                for (i, a) in abs.iter().enumerate() {
                    let negative = *a != 0 && c.bypass() == 1;
                    sao.offsets[ci][i] = if negative { -*a } else { *a } << scale;
                }
                sao.band[ci] = c.bypass_bits(5) as u8;
            } else {
                sao.offsets[ci] = [abs[0] << scale, abs[1] << scale, -(abs[2] << scale), -(abs[3] << scale)];
                if ci == 0 {
                    sao.band[0] = c.bypass_bits(2) as u8;
                }
                if ci == 1 {
                    sao.band[1] = c.bypass_bits(2) as u8;
                }
            }
        }
        self.g.sao.set(rs, sao);
        Ok(())
    }

    /// coding_quadtree() (7.3.8.4).
    fn quadtree(&mut self, c: &mut Cabac, x0: usize, y0: usize, log2: u32, depth: u32) -> Result<(), ()> {
        let size = 1usize << log2;
        let split = if x0 + size <= self.l.width && y0 + size <= self.l.height && log2 > self.sps.log2_min_cb {
            let mut inc = 0;
            if self.available(x0, y0, x0 as isize - 1, y0 as isize) && self.block(x0 - 1, y0).depth as u32 > depth {
                inc += 1;
            }
            if self.available(x0, y0, x0 as isize, y0 as isize - 1) && self.block(x0, y0 - 1).depth as u32 > depth {
                inc += 1;
            }
            c.decision(SPLIT_CU + inc) == 1
        } else {
            log2 > self.sps.log2_min_cb
        };
        if log2 >= self.log2_qg {
            self.qp_delta_coded = false;
            self.qp_delta = 0;
            self.start_qg(x0, y0);
        }
        if self.h.cu_chroma_qp_offset && log2 >= self.log2_chroma_qg {
            self.cu_qp_offset_coded = false;
        }
        if split {
            let half = size / 2;
            for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                let (x1, y1) = (x0 + dx, y0 + dy);
                if x1 < self.l.width && y1 < self.l.height {
                    self.quadtree(c, x1, y1, log2 - 1, depth + 1)?;
                }
            }
            Ok(())
        } else {
            self.coding_unit(c, x0, y0, log2, depth)
        }
    }

    /// qPY_PRED of the quantization group at `x`, `y` (8.6.1).
    fn start_qg(&mut self, x: usize, y: usize) {
        if self.first_qg {
            self.last_qp = self.slice_qp;
            self.first_qg = false;
        }
        let prev = self.last_qp;
        let a = if x > self.ctb_x { self.block(x - 1, y).qp as i32 } else { prev };
        let b = if y > self.ctb_y { self.block(x, y - 1).qp as i32 } else { prev };
        self.qp_pred = (a + b + 1) >> 1;
        self.qp_y = self.qp_pred;
    }

    pub fn update_qp(&mut self) {
        let offset = 6 * (self.depth_y as i32 - 8);
        self.qp_y = ((self.qp_pred + self.qp_delta + 52 + 2 * offset) % (52 + offset)) - offset;
    }

    /// coding_unit() (7.3.8.5).
    fn coding_unit(&mut self, c: &mut Cabac, x0: usize, y0: usize, log2: u32, depth: u32) -> Result<(), ()> {
        let size = 1usize << log2;
        self.bypass = self.pps.transquant_bypass && c.decision(BYPASS) == 1;
        self.act = false;
        self.update_qp();
        let mut skip = false;
        if self.h.kind != hevc::I {
            let mut inc = 0;
            if self.available(x0, y0, x0 as isize - 1, y0 as isize) && self.block(x0 - 1, y0).flags & SKIP != 0 {
                inc += 1;
            }
            if self.available(x0, y0, x0 as isize, y0 as isize - 1) && self.block(x0, y0 - 1).flags & SKIP != 0 {
                inc += 1;
            }
            skip = c.decision(CU_SKIP + inc) == 1;
        }
        let bypass = self.bypass;
        let base = if bypass { NO_FILTER } else { 0 };
        let mut intra = false;
        let mut part = Part::P2Nx2N;
        if skip {
            self.set_blocks(x0, y0, size, |b| *b = Block { flags: SKIP | base, depth: depth as u8, mode: 1, qp: 0 });
            self.prediction_unit(c, x0, y0, size, (x0, y0, size, size), 0, part, true)?;
            self.pu_edges(x0, y0, size, part);
            self.cu_edges(x0, y0, size);
        } else {
            intra = self.h.kind == hevc::I || c.decision(PRED_MODE) == 1;
            let max_tb = self.sps.log2_min_tb + self.sps.log2_diff_max_min_tb;
            if intra && self.sps.scc.palette.is_some() && log2 <= max_tb && c.decision(PALETTE_MODE) == 1 {
                let flags = INTRA | PALETTE | base;
                self.set_blocks(x0, y0, size, |b| *b = Block { flags, depth: depth as u8, mode: 1, qp: 0 });
                self.palette_coding(c, x0, y0, log2)?;
                self.cu_edges(x0, y0, size);
                self.finish_cu(x0, y0, size);
                return Ok(());
            }
            if !intra || log2 == self.sps.log2_min_cb {
                part = self.part_mode(c, intra, log2)?;
            }
            let flags = if intra { INTRA | base } else { base };
            self.set_blocks(x0, y0, size, |b| *b = Block { flags, depth: depth as u8, mode: 1, qp: 0 });
            let mut merge_2nx2n = false;
            if intra {
                let pcm = part == Part::P2Nx2N
                    && self.sps.pcm.is_some_and(|p| {
                        log2 >= p.log2_min_size as u32 && log2 <= (p.log2_min_size + p.log2_diff_size) as u32
                    })
                    && c.terminate() == 1;
                if pcm {
                    self.pcm(c, x0, y0, log2)?;
                    self.cu_edges(x0, y0, size);
                    self.finish_cu(x0, y0, size);
                    return Ok(());
                }
                self.intra_modes(c, x0, y0, size, part == Part::NxN)?;
            } else {
                let half = size / 2;
                let quarter = size / 4;
                let pus: &[(usize, usize, usize, usize)] = match part {
                    Part::P2Nx2N => &[(0, 0, size, size)],
                    Part::P2NxN => &[(0, 0, size, half), (0, half, size, half)],
                    Part::Nx2N => &[(0, 0, half, size), (half, 0, half, size)],
                    Part::P2NxnU => &[(0, 0, size, quarter), (0, quarter, size, size - quarter)],
                    Part::P2NxnD => &[(0, 0, size, size - quarter), (0, size - quarter, size, quarter)],
                    Part::NLx2N => &[(0, 0, quarter, size), (quarter, 0, size - quarter, size)],
                    Part::NRx2N => &[(0, 0, size - quarter, size), (size - quarter, 0, quarter, size)],
                    Part::NxN => &[(0, 0, half, half), (half, 0, half, half), (0, half, half, half), (half, half, half, half)],
                };
                for (i, &(dx, dy, w, h)) in pus.iter().enumerate() {
                    let merge = self.prediction_unit(c, x0, y0, size, (x0 + dx, y0 + dy, w, h), i, part, false)?;
                    if i == 0 {
                        merge_2nx2n = merge && part == Part::P2Nx2N;
                    }
                }
                self.pu_edges(x0, y0, size, part);
            }
            let root = intra || merge_2nx2n || c.decision(RQT_ROOT) == 1;
            if root {
                let max_depth = if intra {
                    self.sps.max_transform_depth_intra + (part == Part::NxN) as u32
                } else {
                    self.sps.max_transform_depth_inter
                };
                let cu = CuInfo { x0, y0, size, intra, part, max_depth };
                self.transform_tree(c, &cu, x0, y0, x0, y0, log2, 0, 0, [[false; 2]; 2])?;
            } else {
                self.cu_edges(x0, y0, size);
            }
        }
        let _ = intra;
        self.finish_cu(x0, y0, size);
        Ok(())
    }

    fn finish_cu(&mut self, x0: usize, y0: usize, size: usize) {
        let qp = self.qp_y as i8;
        self.set_blocks(x0, y0, size, |b| b.qp = qp);
        self.last_qp = self.qp_y;
    }

    /// part_mode (9.3.3.7).
    fn part_mode(&mut self, c: &mut Cabac, intra: bool, log2: u32) -> Result<Part, ()> {
        if c.decision(PART_MODE) == 1 {
            return Ok(Part::P2Nx2N);
        }
        if intra {
            return Ok(Part::NxN);
        }
        let min = log2 == self.sps.log2_min_cb;
        let horizontal = c.decision(PART_MODE + 1) == 1;
        if min {
            if horizontal {
                return Ok(Part::P2NxN);
            }
            if log2 == 3 {
                return Ok(Part::Nx2N);
            }
            return Ok(if c.decision(PART_MODE + 2) == 1 { Part::Nx2N } else { Part::NxN });
        }
        if !self.sps.amp {
            return Ok(if horizontal { Part::P2NxN } else { Part::Nx2N });
        }
        let symmetric = c.decision(PART_MODE + 3) == 1;
        Ok(match (horizontal, symmetric) {
            (true, true) => Part::P2NxN,
            (false, true) => Part::Nx2N,
            (true, false) => {
                if c.bypass() == 0 {
                    Part::P2NxnU
                } else {
                    Part::P2NxnD
                }
            }
            (false, false) => {
                if c.bypass() == 0 {
                    Part::NLx2N
                } else {
                    Part::NRx2N
                }
            }
        })
    }

    /// pcm_sample() and its reconstruction (8.4.4.1).
    fn pcm(&mut self, c: &mut Cabac, x0: usize, y0: usize, log2: u32) -> Result<(), ()> {
        let p = self.sps.pcm.unwrap_or_default();
        let size = 1usize << log2;
        let data = &self.slice.data;
        let mut bit = c.aligned_position() * 8;
        let mut read = |n: u32| -> u16 {
            let mut v = 0u32;
            for _ in 0..n {
                let b = data.get(bit / 8).map_or(0, |byte| (byte >> (7 - bit % 8)) & 1);
                v = (v << 1) | b as u32;
                bit += 1;
            }
            v as u16
        };
        let (dy, dc) = (p.bit_depth_luma as u32, p.bit_depth_chroma as u32);
        let (sy, sc) = (self.depth_y.saturating_sub(dy), self.depth_c.saturating_sub(dc));
        let w = self.pic.width;
        for y in 0..size {
            // SAFETY: Rows of the CTB being decoded aren't published.
            let row = unsafe { self.pic.luma.write((y0 + y) * w + x0..(y0 + y) * w + x0 + size) };
            for v in row {
                *v = read(dy) << sy;
            }
        }
        let (cw, sx, sy) = (self.pic.cw, self.sx, self.sy);
        let planes: &[_] = if self.cat != 0 { &[&self.pic.cb, &self.pic.cr] } else { &[] };
        for plane in planes {
            for y in 0..size >> sy {
                let at = ((y0 >> sy) + y) * cw + (x0 >> sx);
                // SAFETY: As above.
                let row = unsafe { plane.write(at..at + (size >> sx)) };
                for v in row {
                    *v = read(dc) << sc;
                }
            }
        }
        let end = bit.div_ceil(8);
        if end > data.len() {
            return bad();
        }
        c.start(end);
        let extra = if p.loop_filter_disabled { NO_FILTER } else { 0 };
        self.set_blocks(x0, y0, size, |b| b.flags |= PCM | extra);
        Ok(())
    }

    /// The luma prediction modes of the PBs and the chroma mode (8.4.2, 8.4.3).
    fn intra_modes(&mut self, c: &mut Cabac, x0: usize, y0: usize, size: usize, nxn: bool) -> Result<(), ()> {
        let (parts, pb) = if nxn { (4, size / 2) } else { (1, size) };
        let mut prev = [false; 4];
        for p in prev.iter_mut().take(parts) {
            *p = c.decision(PREV_INTRA) == 1;
        }
        let mut modes = [0u32; 4];
        for (i, &flag) in prev.iter().enumerate().take(parts) {
            let (x, y) = (x0 + (i % 2) * pb, y0 + (i / 2) * pb);
            let cand = |this: &Self, xn: isize, yn: isize, above: bool| -> u32 {
                if !this.available(x, y, xn, yn) {
                    return intra::DC;
                }
                let b = this.block(xn as usize, yn as usize);
                if b.flags & INTRA == 0 || b.flags & PCM != 0 || (above && (yn as usize) < this.ctb_y) {
                    return intra::DC;
                }
                b.mode as u32
            };
            let a = cand(self, x as isize - 1, y as isize, false);
            let b = cand(self, x as isize, y as isize - 1, true);
            let mut list = if a == b {
                if a < 2 { [intra::PLANAR, intra::DC, 26] } else { [a, 2 + ((a + 29) % 32), 2 + ((a - 2 + 1) % 32)] }
            } else {
                let third = if a != intra::PLANAR && b != intra::PLANAR {
                    intra::PLANAR
                } else if a != intra::DC && b != intra::DC {
                    intra::DC
                } else {
                    26
                };
                [a, b, third]
            };
            let mode = if flag {
                let idx = if c.bypass() == 0 {
                    0
                } else if c.bypass() == 0 {
                    1
                } else {
                    2
                };
                list[idx]
            } else {
                let mut mode = c.bypass_bits(5);
                list.sort_unstable();
                for m in list {
                    if mode >= m {
                        mode += 1;
                    }
                }
                mode
            };
            modes[i] = mode;
            self.set_blocks(x, y, pb, |b| b.mode = mode as u8);
        }
        // One chroma mode, or one for each block in 4:4:4.
        let count = match self.cat {
            0 => 0,
            3 => parts,
            _ => 1,
        };
        for i in 0..count {
            let luma = modes[i];
            let chroma = if c.decision(INTRA_CHROMA) == 0 { 4 } else { c.bypass_bits(2) };
            let mut mode = match chroma {
                4 => luma,
                n => {
                    let m = [intra::PLANAR, 26, 10, intra::DC][n as usize];
                    if m == luma { 34 } else { m }
                }
            };
            if self.cat == 2 {
                mode = MODE_422[mode as usize] as u32;
            }
            self.chroma_modes[i] = mode;
            self.chroma_dm[i] = chroma == 4;
        }
        if count == 1 {
            self.chroma_modes = [self.chroma_modes[0]; 4];
            self.chroma_dm = [self.chroma_dm[0]; 4];
        }
        Ok(())
    }
}

/// PartMode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Part {
    P2Nx2N,
    P2NxN,
    Nx2N,
    NxN,
    P2NxnU,
    P2NxnD,
    NLx2N,
    NRx2N,
}

/// The coding unit a transform tree belongs to.
pub(super) struct CuInfo {
    pub x0: usize,
    pub y0: usize,
    pub size: usize,
    pub intra: bool,
    pub part: Part,
    pub max_depth: u32,
}

