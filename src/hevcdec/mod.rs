//! HEVC decoding on the CPU, written from ITU-T H.265: Main, Main 10, Main
//! Still Picture, the range extensions' profiles (4:0:0 to 4:4:4, up to
//! 16 bits, separate colour planes) and the screen content coding ones
//! (palette mode, intra block copy, adaptive colour transform, integer
//! motion vectors). Parameter sets, reference picture sets and output order
//! come from [`hwdec`](crate::hwdec); this side decodes the slices, one
//! picture a thread, each waiting on the rows of its references, and the
//! wavefront rows, tiles or slices of a picture on the threads left over;
//! a picture of one chain of CTBs has its rows filtered on another thread.

pub(crate) mod cabac;
pub(crate) mod filter;
#[cfg(test)]
mod hash;
mod inter;
pub(crate) mod intra;
mod mv;
mod palette;
mod picture;
mod residual;
mod slice;
pub(crate) mod tables;
pub(crate) mod transform;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::bitstream::Signal;
use crate::error::{Error, Result};
use crate::hwdec::{self, h264, hevc, vp9, Accel, Layout, Shown};
use crate::video_decode::{Backend, DecodedFrame};
use crate::VideoCodec;
use picture::{Buffers, Chroma, Picture};
use slice::{PictureJob, RefPic, Scratch, SliceJob};

/// A decoded picture: its visible part as packed NV12, or P010 above 8 bits.
pub(crate) struct Frame {
    /// `rows` rows of luma, then half as many of Cb and Cr interleaved,
    /// each `stride` bytes.
    pub data: Vec<u8>,
    pub stride: usize,
    pub rows: usize,
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub time: i64,
    pub signal: Signal,
}

/// An HEVC decoder: access units in, pictures out in display order.
pub(crate) struct HevcDecoder {
    front: hwdec::Decoder,
    cpu: Cpu,
    /// Flushed: every picture still waiting comes out.
    flushed: bool,
    /// The visible pictures at full resolution, planar, as reference
    /// decoders write them.
    #[cfg(test)]
    planar: Option<Vec<u8>>,
}

impl HevcDecoder {
    pub fn new() -> Result<Self> {
        Self::with_threads(threads())
    }

    fn with_threads(threads: usize) -> Result<Self> {
        Ok(Self {
            front: hwdec::Decoder::new(VideoCodec::Hevc)?,
            cpu: Cpu::new(threads),
            flushed: false,
            #[cfg(test)]
            planar: None,
        })
    }

    /// Takes an `hvcC` record.
    pub fn configure(&mut self, record: &[u8]) -> Result<()> {
        self.front.configure(&mut self.cpu, record)
    }

    /// Decodes one access unit, Annex B or length-prefixed after `configure`.
    pub fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        self.flushed = false;
        #[cfg(test)]
        if self.cpu.verify.is_some() {
            self.cpu.expected = hash::find(data);
        }
        self.front.decode(&mut self.cpu, data, time)
    }

    pub fn flush(&mut self) -> Result<()> {
        self.flushed = true;
        self.front.flush(&mut self.cpu)
    }

    pub fn reset(&mut self) {
        self.front.reset();
        self.cpu.reset();
        self.flushed = false;
    }

    /// The next picture in display order. While more units come, one still
    /// decoding waits unless too many are queued.
    pub fn receive(&mut self) -> Option<Frame> {
        let (pic, _, _) = self.cpu.shown.front()?;
        if !pic.done() && !self.flushed && self.cpu.shown.len() <= self.cpu.lag {
            return None;
        }
        let (pic, time, shown) = self.cpu.shown.pop_front()?;
        pic.wait_all();
        #[cfg(test)]
        if let Some(out) = &mut self.planar {
            tests::planar(&pic, shown, self.cpu.depths, out);
        }
        let frame = pack(&pic, time, shown, self.cpu.depths);
        self.cpu.reclaim(pic);
        Some(frame)
    }
}

impl Backend for HevcDecoder {
    fn configure(&mut self, record: &[u8]) -> Result<()> {
        HevcDecoder::configure(self, record)
    }
    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        HevcDecoder::decode(self, data, time)
    }
    fn flush(&mut self) -> Result<()> {
        HevcDecoder::flush(self)
    }
    fn reset(&mut self) {
        HevcDecoder::reset(self)
    }
    fn receive(&mut self) -> Option<DecodedFrame> {
        HevcDecoder::receive(self).map(Frame::into_decoded)
    }
}

impl Frame {
    fn into_decoded(self) -> DecodedFrame {
        let mut frame = DecodedFrame::from_planes(self.data, self.stride, self.rows, self.width, self.height, self.bit_depth, self.time);
        frame.sample_aspect = self.signal.sample_aspect;
        frame.full_range = self.signal.full_range;
        frame.matrix = self.signal.matrix;
        frame.primaries = self.signal.primaries;
        frame.transfer = self.signal.transfer;
        frame
    }
}

/// Threads for decoding: the machine's cores, up to 16.
fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(16)
}

/// The visible part of the picture as packed NV12, or P010 when either
/// plane has more than 8 bits, samples in the top bits. 4:2:2 and 4:4:4
/// chroma is averaged down to 4:2:0; monochrome gets grey chroma.
fn pack(pic: &Picture, time: i64, shown: Shown, (depth_y, depth_c): (u32, u32)) -> Frame {
    let (x, y, width, height) = shown.area;
    let (x, y, w, h) = (x as usize, y as usize, (width as usize).min(pic.width), (height as usize).min(pic.height));
    let (x, y) = (x.min(pic.width - w), y.min(pic.height - h));
    let luma = pic.luma_rows();
    let (c, pcw, pch, [cb, cr]) = pic.shown_chroma();
    let wide = depth_y > 8 || depth_c > 8;
    let bytes = 1 + wide as usize;
    let (sy, sc) = if wide { (16 - depth_y, 16 - depth_c) } else { (0, 0) };
    let stride = w * bytes;
    let rows = h;
    let mut data = vec![0u8; stride * (rows + rows / 2)];
    let (top, bottom) = data.split_at_mut(stride * rows);
    for (out, row) in top.chunks_exact_mut(stride).zip(luma.chunks_exact(pic.width).skip(y)) {
        let row = &row[x..x + w];
        if wide {
            for (o, &v) in out.as_chunks_mut::<2>().0.iter_mut().zip(row) {
                *o = (v << sy).to_le_bytes();
            }
        } else {
            for (o, &v) in out.iter_mut().zip(row) {
                *o = v as u8;
            }
        }
    }
    let (cx, cw) = (x / 2, w / 2);
    let mut pair = vec![0u16; 2 * cw];
    for (r, out) in bottom.chunks_exact_mut(stride).enumerate() {
        if !c.planes {
            pair.fill(1 << (depth_c - 1));
        } else {
            // The chroma lines and columns under each output sample.
            let (a, b) = if c.sy == 1 { (y / 2 + r, y / 2 + r) } else { (y + 2 * r, (y + 2 * r + 1).min(pch - 1)) };
            for (k, plane) in [cb, cr].into_iter().enumerate() {
                let (la, lb) = (&plane[a * pcw..(a + 1) * pcw], &plane[b * pcw..(b + 1) * pcw]);
                for (i, o) in pair.iter_mut().skip(k).step_by(2).enumerate() {
                    *o = if c.sx == 1 {
                        let v = cx + i;
                        ((la[v] as u32 + lb[v] as u32 + 1) >> 1) as u16
                    } else {
                        let (u, v) = (x + 2 * i, (x + 2 * i + 1).min(pcw - 1));
                        ((la[u] as u32 + la[v] as u32 + lb[u] as u32 + lb[v] as u32 + 2) >> 2) as u16
                    };
                }
            }
        }
        if wide {
            for (o, &v) in out.as_chunks_mut::<2>().0.iter_mut().zip(&pair) {
                *o = (v << sc).to_le_bytes();
            }
        } else {
            for (o, &v) in out.iter_mut().zip(&pair) {
                *o = v as u8;
            }
        }
    }
    let bit_depth = if wide { depth_y.max(depth_c) as u8 } else { 8 };
    Frame { data, stride, rows, width: w as u32, height: h as u32, bit_depth, time, signal: shown.signal }
}

/// Worker threads taking whole pictures in decoding order.
struct Workers {
    send: Option<SyncSender<Job>>,
    threads: Vec<JoinHandle<()>>,
}

struct Job {
    picture: PictureJob,
    generation: u64,
}

impl Workers {
    fn start(count: usize, generation: Arc<AtomicU64>) -> Self {
        let (send, receive) = sync_channel::<Job>(count);
        let receive = Arc::new(Mutex::new(receive));
        let threads = (0..count)
            .filter_map(|i| {
                let receive: Arc<Mutex<Receiver<Job>>> = receive.clone();
                let generation = generation.clone();
                std::thread::Builder::new()
                    .name(format!("hevc decode {i}"))
                    .spawn(move || {
                        let mut scratch = Scratch::default();
                        loop {
                            let job = match receive.lock() {
                                Ok(r) => r.recv(),
                                Err(_) => break,
                            };
                            let Ok(job) = job else { break };
                            if job.generation == generation.load(Ordering::Acquire) {
                                slice::decode_picture(&job.picture, &mut scratch);
                            } else {
                                job.picture.pic.publish(job.picture.pic.height);
                            }
                        }
                    })
                    .ok()
            })
            .collect();
        Self { send: Some(send), threads }
    }
}

impl Drop for Workers {
    fn drop(&mut self) {
        self.send = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// The decoding side of [`hwdec`]: pictures by surface slot.
struct Cpu {
    slots: Vec<Option<Arc<Picture>>>,
    shown: VecDeque<(Arc<Picture>, i64, Shown)>,
    /// Pictures that may be queued for output while still decoding.
    lag: usize,
    count: usize,
    workers: Option<Workers>,
    generation: Arc<AtomicU64>,
    spare: Vec<Buffers>,
    next_id: u32,
    /// Coded size in luma samples.
    size: (usize, usize),
    /// Bit depths of luma and chroma.
    depths: (u32, u32),
    /// The picture decoded last, for what a picture's slices leave out.
    last: Option<Arc<Picture>>,
    /// The last parameter sets, shared by the pictures that use them.
    sets: Option<(Arc<crate::hevc::Sps>, Arc<crate::hevc::Pps>)>,
    #[cfg(test)]
    verify: Option<Arc<hash::Results>>,
    #[cfg(test)]
    expected: Vec<hash::Digest>,
    /// Threads for wavefront rows, fixed.
    #[cfg(test)]
    rows: Option<usize>,
}

impl Cpu {
    fn new(count: usize) -> Self {
        Self {
            slots: Vec::new(),
            shown: VecDeque::new(),
            lag: count,
            count,
            workers: None,
            generation: Arc::new(AtomicU64::new(0)),
            spare: Vec::new(),
            next_id: 0,
            size: (0, 0),
            depths: (8, 8),
            last: None,
            sets: None,
            #[cfg(test)]
            verify: None,
            #[cfg(test)]
            expected: Vec::new(),
            #[cfg(test)]
            rows: None,
        }
    }

    fn reset(&mut self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.shown.clear();
        self.slots.clear();
        self.last = None;
    }

    /// Keeps a picture's buffers when nothing else holds it.
    fn reclaim(&mut self, pic: Arc<Picture>) {
        if let Ok(mut p) = Arc::try_unwrap(pic)
            && self.spare.len() < 6
            && (p.width, p.height) == self.size
        {
            for c in p.colour.take().into_iter().flatten() {
                self.reclaim(c);
            }
            self.spare.push(p.into_buffers());
        }
    }

    /// Threads for the wavefront rows of the next picture: those not busy
    /// with other pictures.
    fn row_threads(&self) -> usize {
        #[cfg(test)]
        if let Some(n) = self.rows {
            return n;
        }
        let busy = self.slots.iter().flatten().filter(|p| !p.complete()).count();
        self.count.saturating_sub(busy).max(1)
    }

    /// The parameter sets as shared values, the same as last time's when equal.
    fn sets(&mut self, p: &hevc::Picture) -> (Arc<crate::hevc::Sps>, Arc<crate::hevc::Pps>) {
        if let Some((sps, pps)) = &self.sets
            && same_sps(sps, &p.sps)
            && same_pps(pps, &p.pps)
        {
            return (sps.clone(), pps.clone());
        }
        let sets = (Arc::new(p.sps.clone()), Arc::new(p.pps.clone()));
        self.sets = Some(sets.clone());
        sets
    }
}

impl Cpu {
    /// The picture of colour plane `k` (the only one without separate
    /// planes), holding the Cb and Cr ones in `colour`, and its slices.
    fn plane(
        &mut self,
        p: &hevc::Picture,
        k: usize,
        separate: bool,
        chroma: Chroma,
        colour: Option<[Arc<Picture>; 2]>,
    ) -> (Arc<Picture>, Vec<SliceJob>) {
        let (width, height) = self.size;
        let slot = |this: &Self, slot: usize| this.slots.get(slot).cloned().flatten().map(|pic| Picture::plane(&pic, k));
        // What stands in for a reference that is missing.
        let stand_in = p.refs.iter().find_map(|r| slot(self, r.slot)).or_else(|| self.last.as_ref().map(|l| Picture::plane(l, k)));
        let mut pending = Vec::with_capacity(p.slices.len());
        let mut refs_by_slice = Vec::with_capacity(p.slices.len());
        for unit in &p.slices {
            let Some(header) = unit.header.clone() else { continue };
            if separate && header.colour_plane as usize != k {
                continue;
            }
            // `None` for the picture itself, which doesn't exist yet.
            let mut lists: [Vec<Option<RefPic>>; 2] = Default::default();
            let mut complete = true;
            for (l, list) in lists.iter_mut().enumerate() {
                for &at in &unit.lists[l] {
                    if at == Some(hevc::CURRENT) {
                        list.push(None);
                        continue;
                    }
                    let found = at.and_then(|i| {
                        let r = p.refs.get(i)?;
                        Some(RefPic { pic: slot(self, r.slot)?, poc: r.poc, long: r.long_term })
                    });
                    match found.or_else(|| stand_in.clone().map(|pic| RefPic { pic, poc: p.poc - 1, long: false })) {
                        Some(r) => list.push(Some(r)),
                        None => complete = false,
                    }
                }
            }
            if !complete {
                continue;
            }
            let nal = p.nal(unit);
            let data = unit_data(nal);
            let start = header.header_bytes as usize;
            if start >= data.len() {
                continue;
            }
            let substreams = substreams(nal, start, &header, data.len() - slice::PADDING);
            // The picture is a long-term reference of its own while it decodes.
            let key = |r: &Option<RefPic>| r.as_ref().map_or((p.poc, true), |r| (r.poc, r.long));
            refs_by_slice.push([0, 1].map(|l| lists[l].iter().map(key).collect()));
            pending.push((header, data, start, substreams, lists));
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let buffers = self.spare.iter().position(|b| b.fits(width, height, chroma)).map(|i| self.spare.swap_remove(i));
        let mut pic = Picture::new(id, p.poc, width, height, chroma, buffers, refs_by_slice);
        pic.colour = colour;
        let pic = Arc::new(pic);
        let current = || RefPic { pic: pic.clone(), poc: p.poc, long: true };
        let slices = pending
            .into_iter()
            .map(|(header, data, start, substreams, lists)| {
                let lists = lists.map(|list| list.into_iter().map(|r| r.unwrap_or_else(current)).collect());
                SliceJob { header, data, start, substreams, lists }
            })
            .collect();
        (pic, slices)
    }
}

/// What of two SPSs matters to decoding slices.
fn same_sps(a: &crate::hevc::Sps, b: &crate::hevc::Sps) -> bool {
    (a.width, a.height, a.bit_depth_luma, a.bit_depth_chroma, a.log2_min_cb, a.log2_diff_max_min_cb, a.log2_min_tb)
        == (b.width, b.height, b.bit_depth_luma, b.bit_depth_chroma, b.log2_min_cb, b.log2_diff_max_min_cb, b.log2_min_tb)
        && (a.log2_diff_max_min_tb, a.max_transform_depth_inter, a.max_transform_depth_intra, a.amp, a.sao)
            == (b.log2_diff_max_min_tb, b.max_transform_depth_inter, b.max_transform_depth_intra, b.amp, b.sao)
        && (a.temporal_mvp, a.strong_intra_smoothing, a.chroma_format, a.rext)
            == (b.temporal_mvp, b.strong_intra_smoothing, b.chroma_format, b.rext)
        && a.scc == b.scc
        && a.scaling.as_ref().map(|s| (s.lists, s.dc)) == b.scaling.as_ref().map(|s| (s.lists, s.dc))
        && a.pcm.map(|p| (p.bit_depth_luma, p.bit_depth_chroma, p.log2_min_size, p.log2_diff_size, p.loop_filter_disabled))
            == b.pcm.map(|p| (p.bit_depth_luma, p.bit_depth_chroma, p.log2_min_size, p.log2_diff_size, p.loop_filter_disabled))
}

fn same_pps(a: &crate::hevc::Pps, b: &crate::hevc::Pps) -> bool {
    let key = |p: &crate::hevc::Pps| {
        (
            (p.dependent_slices, p.sign_data_hiding, p.init_qp_minus26, p.constrained_intra_pred, p.transform_skip, p.cu_qp_delta),
            (p.diff_cu_qp_delta_depth, p.cb_qp_offset, p.cr_qp_offset, p.transquant_bypass, p.tiles, p.entropy_sync),
            (p.tile_columns_minus1, p.tile_rows_minus1, p.uniform_spacing, p.column_widths.clone(), p.row_heights.clone()),
            (p.loop_filter_across_tiles, p.log2_parallel_merge_level, p.scaling.as_ref().map(|s| (s.lists, s.dc))),
            (p.rext.clone(), p.scc.clone()),
        )
    };
    key(a) == key(b)
}

impl Accel for Cpu {
    const LONG_SLICES: bool = true;
    const HIGH: bool = true;

    fn fits(&self, layout: &Layout) -> bool {
        self.size == (layout.width as usize, layout.height as usize)
    }

    fn prepare(&mut self, layout: Layout) -> Result<()> {
        if !self.fits(&layout) {
            self.size = (layout.width as usize, layout.height as usize);
            self.slots.clear();
            self.spare.clear();
            self.last = None;
        }
        Ok(())
    }

    fn free_slot(&self, held: &dyn Fn(usize) -> bool) -> Result<usize> {
        Ok((0..self.slots.len()).find(|&i| !held(i)).unwrap_or(self.slots.len()))
    }

    fn output(&mut self, slot: usize, time: i64, shown: Shown) {
        if let Some(Some(pic)) = self.slots.get(slot) {
            self.shown.push_back((pic.clone(), time, shown));
        }
    }

    fn h264(&mut self, _: &h264::Picture) -> Result<()> {
        Err(Error::Unsupported("this decoder takes HEVC only".into()))
    }

    fn hevc(&mut self, p: &hevc::Picture) -> Result<()> {
        let sps = &p.sps;
        let (width, height) = (sps.width as usize, sps.height as usize);
        if width == 0 || height == 0 || width % 8 != 0 || height % 8 != 0 {
            return Err(Error::Unsupported("bad HEVC picture size".into()));
        }
        // Separate colour planes decode as three monochrome pictures at the luma bit depth.
        let separate = sps.separate_planes;
        self.depths = (sps.bit_depth_luma, if separate { sps.bit_depth_luma } else { sps.bit_depth_chroma });
        let chroma = Chroma::new(if separate { 0 } else { sps.chroma_format });
        let (sps, pps) = self.sets(p);
        let row_threads = self.row_threads();
        // Cr and Cb first, which the Y plane holds.
        let mut planes: Vec<(Arc<Picture>, Vec<SliceJob>)> = Vec::new();
        for k in (0..if separate { 3 } else { 1 }).rev() {
            let colour = (k == 0 && separate).then(|| [planes[1].0.clone(), planes[0].0.clone()]);
            planes.push(self.plane(p, k, separate, chroma, colour));
        }
        planes.reverse();
        let main = planes[0].0.clone();
        #[cfg(test)]
        let mut hash = self.verify.clone().map(|results| {
            let whole = separate.then(|| main.clone());
            hash::Expected { digests: std::mem::take(&mut self.expected), results, whole }
        });
        #[cfg(test)]
        let last = planes.len() - 1;
        let jobs: Vec<PictureJob> = planes
            .into_iter()
            .enumerate()
            .map(|(k, (pic, slices))| PictureJob {
                pic,
                sps: sps.clone(),
                pps: pps.clone(),
                slices,
                fallback: self.last.as_ref().map(|f| Picture::plane(f, k)),
                row_threads,
                #[cfg(test)]
                hash: if k == last { hash.take() } else { None },
            })
            .collect();
        if p.slot >= self.slots.len() {
            self.slots.resize(p.slot + 1, None);
        }
        if let Some(old) = self.slots[p.slot].replace(main.clone()) {
            self.reclaim(old);
        }
        self.last = Some(main);
        let generation = self.generation.load(Ordering::Acquire);
        let workers = self.workers.get_or_insert_with(|| Workers::start(self.count, self.generation.clone()));
        for job in jobs {
            let job = Job { picture: job, generation };
            if let Some(Err(e)) = workers.send.as_ref().map(|s| s.send(job)) {
                // No thread to decode on: the picture is decoded here.
                let mut scratch = Scratch::default();
                slice::decode_picture(&e.0.picture, &mut scratch);
            }
        }
        Ok(())
    }
    fn vp9(&mut self, _: &vp9::Picture) -> Result<()> {
        Err(Error::Unsupported("this decoder takes HEVC only".into()))
    }
}

/// Where each substream of a slice segment starts in its RBSP, `start`
/// being the first, by the entry points (which count bytes of the NAL
/// unit); empty when they run past its `len` bytes.
fn substreams(nal: &[u8], start: usize, header: &crate::hevc::Slice, len: usize) -> Vec<usize> {
    // Places of the emulation prevention bytes in the NAL unit.
    let mut skipped = Vec::new();
    let mut zeros = 0;
    for (i, &b) in nal.iter().enumerate() {
        if zeros >= 2 && b == 3 {
            skipped.push(i);
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
    let mut at = start;
    for &p in &skipped {
        if p <= at {
            at += 1;
        }
    }
    let mut out = vec![start];
    for &offset in &header.entry_points {
        at += offset as usize + 1;
        let rbsp = at - skipped.iter().take_while(|&&p| p < at).count();
        if rbsp >= len {
            return Vec::new();
        }
        out.push(rbsp);
    }
    out
}

/// A slice NAL unit without emulation prevention bytes, padded.
fn unit_data(nal: &[u8]) -> Vec<u8> {
    let mut data = crate::bitstream::rbsp(nal);
    data.extend_from_slice(&[0; slice::PADDING]);
    data
}

#[cfg(test)]
mod tests;

