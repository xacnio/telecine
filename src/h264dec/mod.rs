//! H.264 decoding on the CPU: Constrained Baseline, Main and the High
//! profiles up to High 4:4:4 Predictive (8 to 14 bits, monochrome to 4:4:4,
//! lossless), frames, field pictures and MBAFF frames, written from ITU-T
//! H.264. Parameter sets, reference marking, lists and output order come
//! from [`hwdec`](crate::hwdec); this side decodes the slices, one picture
//! a thread, each waiting on the rows of its references. Interlaced frames
//! come out deinterlaced unless asked not to.

mod bits;
mod cabac;
mod cabac_mb;
mod cavlc;
mod deblock;
mod fmo;
mod idct;
mod inter;
mod intra;
mod mbaff;
mod picture;
mod slice;
mod switching;
mod tables;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::bitstream::{rbsp, Signal};
use crate::error::Result;
use crate::hwdec::{self, h264, hevc, vp9, Accel, Layout, Shown};
use crate::deinterlace::{lone_field, progressive};
use crate::VideoCodec;
use picture::{AnyPic, Buffers, Format, Picture, Sample};
use slice::{PictureJob, RefPic, Scratch, SliceJob};

/// Slice data that can't be decoded; the rest of the slice is concealed.
#[derive(Debug)]
pub(crate) enum Error {
    Bad,
}

/// A decoded picture: its visible part as packed NV12, or P010 above 8
/// bits.
pub(crate) struct Frame {
    /// `rows` rows of luma, then half as many of Cb and Cr interleaved,
    /// each `stride` bytes. Samples above 8 bits take two bytes, little
    /// endian, the value in the top bits.
    pub data: Vec<u8>,
    pub stride: usize,
    pub rows: usize,
    pub width: u32,
    pub height: u32,
    pub time: i64,
    pub signal: Signal,
    /// 8, or up to 14.
    pub bit_depth: u8,
    /// Two fields from different times woven together.
    pub interlaced: bool,
    pub top_field_first: bool,
}

/// An H.264 decoder: access units in, pictures out in display order.
pub(crate) struct H264Decoder {
    front: hwdec::Decoder,
    cpu: Cpu,
    /// Flushed: every picture still waiting comes out.
    flushed: bool,
    deinterlace: bool,
    /// The last interlaced frame as it was decoded, woven, to tell moving
    /// areas from still ones in the next.
    prev: Option<Frame>,
}

impl H264Decoder {
    pub fn new() -> Result<Self> {
        let front = hwdec::Decoder::new(VideoCodec::H264)?;
        Ok(Self { front, cpu: Cpu::new(threads()), flushed: false, deinterlace: true, prev: None })
    }

    /// Whether interlaced frames come out deinterlaced (the default), or
    /// as their two fields woven together.
    pub fn set_deinterlace(&mut self, on: bool) {
        self.deinterlace = on;
        self.prev = None;
    }

    /// Takes an `avcC` record.
    pub fn configure(&mut self, record: &[u8]) -> Result<()> {
        self.front.configure(&mut self.cpu, record)
    }

    /// Decodes one access unit, Annex B or length-prefixed after `configure`.
    pub fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        self.flushed = false;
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
        self.prev = None;
    }

    /// The next picture in display order. While more units come, one still
    /// decoding waits unless too many are queued.
    pub fn receive(&mut self) -> Option<Frame> {
        let (pic, time, shown) = self.next()?;
        let woven = match &pic {
            AnyPic::Narrow(p) => packed(p, time, shown),
            AnyPic::Wide(p) => packed(p, time, shown),
        };
        self.cpu.reclaim(pic);
        Some(if !woven.interlaced || !self.deinterlace {
            self.prev = None;
            woven
        } else if shown.fields != 3 {
            self.prev = None;
            lone_field(woven, shown.fields == 2)
        } else {
            let prev = self.prev.take().filter(|p| (p.stride, p.rows, p.bit_depth) == (woven.stride, woven.rows, woven.bit_depth));
            let out = progressive(&woven, prev.as_ref());
            self.prev = Some(woven);
            out
        })
    }

    /// The next picture to show, decoded.
    fn next(&mut self) -> Option<(AnyPic, i64, Shown)> {
        let (pic, _, _) = self.cpu.shown.front()?;
        if !pic.complete() && !self.flushed && self.cpu.shown.len() <= self.cpu.lag {
            return None;
        }
        let (pic, time, shown) = self.cpu.shown.pop_front()?;
        pic.wait_all();
        Some((pic, time, shown))
    }
}

/// Threads for decoding: the machine's cores, up to 16.
fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(16)
}

/// The visible part of the picture as packed NV12 or P010. 4:2:2 and
/// 4:4:4 chroma is averaged down to 4:2:0, in line pairs of the same field
/// when the picture is interlaced.
fn packed<T: Sample>(pic: &Picture<T>, time: i64, shown: Shown) -> Frame {
    let (x, y, width, height) = shown.area;
    let (x, y, w, h) = (x as usize, y as usize, width as usize, height as usize);
    let format = pic.format;
    let depth = format.depth;
    let bit_depth = depth[0].max(depth[1]);
    let wide = bit_depth > 8;
    let bytes = 1 + wide as usize;
    let cs = pic.strides().1;
    let (cx, cw) = (x / 2, (x + w) / 2 - x / 2);
    let size = (w * h + cw * 2 * (h / 2)) * bytes;
    let mut data = Vec::with_capacity(size);
    let planes = [0, 1, 2].map(|p| pic.view(p, None));
    for r in y..y + h {
        let row = &planes[0].line(r)[x..x + w];
        if let Some(b) = T::bytes(row) {
            data.extend_from_slice(b);
        } else {
            let at = data.len();
            data.resize(at + w * bytes, 0);
            put_row(&mut data[at..], row, wide, 16 - depth[0] as u32);
        }
    }
    let at = data.len();
    data.resize(size, 0);
    let last = pic.height_mbs * pic.chroma_mb_height() - 1;
    let mut pair = vec![T::default(); 2 * cw];
    for (out, r) in data[at..].chunks_exact_mut(cw * 2 * bytes).zip(0..h / 2) {
        // The chroma lines this output line takes.
        let (a, b) = match format.chroma {
            0 | 1 => (y / 2 + r, y / 2 + r),
            _ if shown.interlaced => (y + (r & 1) + (r >> 1) * 4, (y + (r & 1) + (r >> 1) * 4 + 2).min(last)),
            _ => (y + 2 * r, (y + 2 * r + 1).min(last)),
        };
        let [(ua, ub), (va, vb)] = [1, 2].map(|p| (planes[p].line(a), planes[p].line(b)));
        if format.chroma <= 1
            && let (Some(u), Some(v)) = (T::bytes(&ua[cx..cx + cw]), T::bytes(&va[cx..cx + cw]))
        {
            for (o, (&u, &v)) in out.as_chunks_mut::<2>().0.iter_mut().zip(u.iter().zip(v)) {
                *o = [u, v];
            }
            continue;
        }
        for (i, o) in pair.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            for (k, (la, lb)) in [(ua, ub), (va, vb)].into_iter().enumerate() {
                let v = match format.chroma {
                    0 | 1 => la[cx + i].int(),
                    2 => (la[cx + i].int() + lb[cx + i].int() + 1) >> 1,
                    _ => {
                        let (c, d) = (x + 2 * i, (x + 2 * i + 1).min(cs - 1));
                        (la[c].int() + la[d].int() + lb[c].int() + lb[d].int() + 2) >> 2
                    }
                };
                o[k] = T::of(v);
            }
        }
        put_row(out, &pair, wide, 16 - depth[1] as u32);
    }
    let (interlaced, top_field_first) = (shown.interlaced, shown.top_field_first);
    Frame { data, stride: w * bytes, rows: h, width, height, time, signal: shown.signal, bit_depth, interlaced, top_field_first }
}

/// Samples as bytes: P010 keeps the value in the top bits, `shift` up.
#[inline(always)]
fn put_row<T: Sample>(out: &mut [u8], row: &[T], wide: bool, shift: u32) {
    if let Some(b) = T::bytes(row) {
        out.copy_from_slice(b);
    } else if wide {
        for (o, v) in out.as_chunks_mut::<2>().0.iter_mut().zip(row) {
            *o = ((v.int() << shift) as u16).to_le_bytes();
        }
    } else {
        for (o, v) in out.iter_mut().zip(row) {
            *o = v.int() as u8;
        }
    }
}

/// A decoded picture's visible samples in its own format, for tests.
#[cfg(test)]
struct Planes {
    width: usize,
    height: usize,
    format: Format,
    /// Luma, Cb and Cr, each its width wide; none for monochrome chroma.
    planes: [Vec<u16>; 3],
}

#[cfg(test)]
impl H264Decoder {
    /// [`receive`](Self::receive) in the picture's own format.
    fn receive_planes(&mut self) -> Option<Planes> {
        let (pic, _, shown) = self.next()?;
        let planes = match &pic {
            AnyPic::Narrow(p) => planes(p, shown),
            AnyPic::Wide(p) => planes(p, shown),
        };
        self.cpu.reclaim(pic);
        Some(planes)
    }
}

#[cfg(test)]
fn planes<T: Sample>(pic: &Picture<T>, shown: Shown) -> Planes {
    let (x, y, w, h) = shown.area;
    let (x, y, w, h) = (x as usize, y as usize, w as usize, h as usize);
    let format = pic.format;
    let (sx, sy) = format.shift();
    let cut = |p: usize, x: usize, y: usize, w: usize, h: usize| -> Vec<u16> {
        let v = pic.view(p, None);
        (y..y + h).flat_map(|r| v.line(r)[x..x + w].iter().map(|v| v.int() as u16)).collect()
    };
    let chroma = |p: usize| if format.chroma == 0 { Vec::new() } else { cut(p, x >> sx, y >> sy, w >> sx, h >> sy) };
    Planes { width: w, height: h, format, planes: [cut(0, x, y, w, h), chroma(1), chroma(2)] }
}

/// A picture to decode, of either sample size.
enum Work {
    Narrow(Box<PictureJob<u8>>),
    Wide(Box<PictureJob<u16>>),
}

/// Worker threads taking whole pictures in decoding order.
struct Workers {
    send: Option<SyncSender<Job>>,
    threads: Vec<JoinHandle<()>>,
}

struct Job {
    picture: Work,
    generation: u64,
}

/// A worker's buffers for both sample sizes.
#[derive(Default)]
struct Scratches {
    narrow: Scratch<u8>,
    wide: Scratch<u16>,
}

impl Work {
    fn run(&self, scratch: &mut Scratches) {
        match self {
            Self::Narrow(job) => slice::decode_picture(job, &mut scratch.narrow),
            Self::Wide(job) => slice::decode_picture(job, &mut scratch.wide),
        }
    }

    /// Marks the picture done without decoding it.
    fn drop_picture(&self) {
        match self {
            Self::Narrow(job) => job.pic.publish(job.field, job.pic.height_mbs),
            Self::Wide(job) => job.pic.publish(job.field, job.pic.height_mbs),
        }
    }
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
                    .name(format!("h264 decode {i}"))
                    .spawn(move || {
                        let mut scratch = Scratches::default();
                        loop {
                            let job = match receive.lock() {
                                Ok(r) => r.recv(),
                                Err(_) => break,
                            };
                            let Ok(job) = job else { break };
                            if job.generation == generation.load(Ordering::Acquire) {
                                job.picture.run(&mut scratch);
                            } else {
                                job.picture.drop_picture();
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
    slots: Vec<Option<AnyPic>>,
    shown: VecDeque<(AnyPic, i64, Shown)>,
    /// Pictures that may be queued for output while still decoding.
    lag: usize,
    count: usize,
    workers: Option<Workers>,
    generation: Arc<AtomicU64>,
    spare: Vec<Buffers<u8>>,
    spare_wide: Vec<Buffers<u16>>,
    next_id: u32,
    /// Size in macroblocks, and the bit depth of the layout.
    size: (usize, usize),
    bit_depth: u8,
    /// The picture decoded last, for what a picture's slices leave out.
    last: Option<AnyPic>,
    /// Slots whose pictures have one field decoded, and the other field.
    lone: Vec<(usize, usize)>,
}

/// What the decoder keeps apart for each sample size.
trait Kept: Sample {
    fn spare(cpu: &mut Cpu) -> &mut Vec<Buffers<Self>>;
    fn work(job: PictureJob<Self>) -> Work;
}

impl Kept for u8 {
    fn spare(cpu: &mut Cpu) -> &mut Vec<Buffers<Self>> {
        &mut cpu.spare
    }
    fn work(job: PictureJob<Self>) -> Work {
        Work::Narrow(Box::new(job))
    }
}

impl Kept for u16 {
    fn spare(cpu: &mut Cpu) -> &mut Vec<Buffers<Self>> {
        &mut cpu.spare_wide
    }
    fn work(job: PictureJob<Self>) -> Work {
        Work::Wide(Box::new(job))
    }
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
            spare_wide: Vec::new(),
            next_id: 0,
            size: (0, 0),
            bit_depth: 8,
            last: None,
            lone: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        self.shown.clear();
        self.slots.clear();
        self.last = None;
        self.lone.clear();
    }

    /// Keeps a picture's buffers when nothing else holds it.
    fn reclaim(&mut self, pic: AnyPic) {
        match pic {
            AnyPic::Narrow(p) => self.keep(p),
            AnyPic::Wide(p) => self.keep(p),
        }
    }

    fn keep<T: Kept>(&mut self, pic: Arc<Picture<T>>) {
        let size = self.size;
        if let Ok(p) = Arc::try_unwrap(pic)
            && (p.width_mbs, p.height_mbs) == size
            && T::spare(self).len() < 4
        {
            T::spare(self).push(p.into_buffers());
        }
    }

    /// A picture of sample type `T` and layout `format` from a slot.
    fn typed<T: Sample>(pic: Option<&AnyPic>, format: Format) -> Option<Arc<Picture<T>>> {
        T::get(pic?).filter(|p| p.format == format).cloned()
    }

    /// A reference picture from a place in `refs`, a field of one for a
    /// field picture.
    fn reference<T: Sample>(&self, refs: &[h264::RefFrame], at: Option<usize>, format: Format, fields: bool) -> Option<RefPic<T>> {
        let at = at?;
        let (i, field) = if fields { (at >> 1, Some(at & 1)) } else { (at, None) };
        let r = refs.get(i)?;
        let pic = Self::typed::<T>(self.slots.get(r.slot)?.as_ref(), format)?;
        let pocs = [r.top, r.bottom];
        let poc = field.map_or(r.top.min(r.bottom), |f| pocs[f]);
        Some(RefPic { key: pic.key(field), field, pic, poc, pocs, long: r.long_term })
    }

    /// Queues picture `p` for decoding with samples of type `T`.
    fn submit<T: Kept>(&mut self, p: &h264::Picture, format: Format) -> Result<()> {
        let (width, height) = (p.sps.width_in_mbs as usize, p.sps.height_in_mbs as usize);
        let field = p.header.field.then_some(p.header.bottom as usize);
        let poc = field.map_or(p.top.min(p.bottom), |f| [p.top, p.bottom][f]);
        let sps = Arc::new(p.sps.clone());
        let pps = Arc::new(p.pps.clone());
        // Primary slices, then redundant ones by redundant_pic_cnt.
        let mut units: Vec<&h264::SliceUnit> = p.slices.iter().filter(|u| u.header.is_some()).collect();
        units.sort_by_key(|u| u.header.as_ref().map_or(0, |h| h.redundant_pic_cnt));
        let primary = units.iter().take_while(|u| u.header.as_ref().is_some_and(|h| h.redundant_pic_cnt == 0)).count();
        let groups = pps.slice_groups.as_deref().map(|g| {
            let cycle = p.header.slice_group_change_cycle;
            fmo::mb_groups(&p.sps, g, field.is_some(), cycle)
        });
        // Slices in any order but without slice groups decode by first macroblock.
        let key = |u: &&h264::SliceUnit| u.header.as_ref().map_or((0, 0), |h| (h.colour_plane, h.first_mb));
        if groups.is_none() && !units[..primary].is_sorted_by_key(key) {
            units[..primary].sort_by_key(key);
        }
        let deferred = groups.is_some() || primary < units.len();
        let mut slices = Vec::with_capacity(units.len());
        let mut filters = Vec::with_capacity(units.len());
        let mut refs_by_slice = Vec::with_capacity(units.len());
        let last = Self::typed::<T>(self.last.as_ref(), format);
        // What stands in for a reference that is missing.
        let stand_in = p.refs.iter().find_map(|r| Self::typed::<T>(self.slots.get(r.slot)?.as_ref(), format)).or_else(|| last.clone());
        for unit in units {
            let Some(header) = unit.header.clone() else { continue };
            let mut lists: [Vec<RefPic<T>>; 2] = Default::default();
            let mut complete = true;
            for (l, list) in lists.iter_mut().enumerate() {
                for &at in &unit.lists[l] {
                    match self.reference(&p.refs, at, format, field.is_some()).or_else(|| {
                        let pocs = [poc - 1; 2];
                        stand_in.clone().map(|pic| RefPic { key: pic.key(field), field, pic, poc: poc - 1, pocs, long: false })
                    }) {
                        Some(r) => list.push(r),
                        None => complete = false,
                    }
                }
            }
            if !complete {
                continue;
            }
            let nal = p.nal(unit);
            let mut data = rbsp(nal);
            data.extend_from_slice(&[0; bits::PADDING]);
            let partitioned = crate::h264::nal_type(nal) == crate::h264::PARTITION_A;
            let parts = unit.parts.map(|part| {
                let nal = &p.data[part?.0..part?.0 + part?.1];
                let at = crate::h264::partition(nal, &p.sps, &p.pps)?.header_bits as usize - 8;
                let mut data = rbsp(nal);
                data.extend_from_slice(&[0; bits::PADDING]);
                Some((data, at))
            });
            let ids: [Vec<u32>; 2] = [0, 1].map(|l| lists[l].iter().map(|r| r.key).collect());
            filters.push(deblock::SliceFilter {
                disable: header.disable_deblocking_filter_idc,
                alpha_offset: header.alpha_offset_div2 * 2,
                beta_offset: header.beta_offset_div2 * 2,
                chroma_offset: [pps.chroma_qp_index_offset, pps.second_chroma_qp_index_offset],
                refs: ids.clone(),
            });
            refs_by_slice.push(ids);
            slices.push(SliceJob { header, data, lists, partitioned, parts });
        }
        if p.slot >= self.slots.len() {
            self.slots.resize(p.slot + 1, None);
        }
        // A second field goes into its first field's picture.
        let first = if p.second { Self::typed::<T>(self.slots[p.slot].as_ref(), format).filter(|f| f.fields) } else { None };
        self.lone.retain(|l| l.0 != p.slot);
        let pic = match first {
            Some(pic) => pic,
            None => {
                let id = self.next_id;
                self.next_id = self.next_id.wrapping_add(1) & (u32::MAX >> 2);
                let spare = T::spare(self);
                let buffers = spare.iter().position(|b| b.fits(width, height, format)).map(|i| spare.swap_remove(i));
                let pic = Arc::new(Picture::new(id, width, height, format, field.is_some(), buffers));
                if let Some(old) = self.slots[p.slot].replace(T::wrap(pic.clone())) {
                    self.reclaim(old);
                }
                if let Some(f) = field {
                    self.lone.push((p.slot, 1 - f));
                }
                pic
            }
        };
        let _ = pic.slices[field.unwrap_or(0)].set(refs_by_slice);
        let pocs = [p.top, p.bottom];
        let job =
            PictureJob { pic: pic.clone(), sps, pps, field, poc, pocs, slices, filters, fallback: last, groups, deferred };
        self.last = Some(T::wrap(pic));
        let generation = self.generation.load(Ordering::Acquire);
        let workers = self.workers.get_or_insert_with(|| Workers::start(self.count, self.generation.clone()));
        let job = Job { picture: T::work(job), generation };
        match workers.send.as_ref().map(|s| s.send(job)) {
            Some(Ok(())) => Ok(()),
            Some(Err(e)) => {
                // No thread to decode on: the picture is decoded here.
                e.0.picture.run(&mut Scratches::default());
                Ok(())
            }
            None => Ok(()),
        }
    }
}

impl Accel for Cpu {
    const LONG_SLICES: bool = true;
    const MONOCHROME: bool = true;
    const HIGH: bool = true;
    const GAPS: bool = true;
    const FIELDS: bool = true;
    const EXTENDED: bool = true;

    fn fits(&self, layout: &Layout) -> bool {
        self.size == (layout.width as usize / 16, layout.height as usize / 16) && self.bit_depth == layout.bit_depth
    }

    fn prepare(&mut self, layout: Layout) -> Result<()> {
        if !self.fits(&layout) {
            self.size = (layout.width as usize / 16, layout.height as usize / 16);
            self.bit_depth = layout.bit_depth;
            self.slots.clear();
            self.spare.clear();
            self.spare_wide.clear();
            self.lone.clear();
            self.last = None;
        }
        Ok(())
    }

    fn free_slot(&self, held: &dyn Fn(usize) -> bool) -> Result<usize> {
        Ok((0..self.slots.len()).find(|&i| !held(i)).unwrap_or(self.slots.len()))
    }

    fn output(&mut self, slot: usize, time: i64, shown: Shown) {
        // A field that never got its pair: the other one is left as it is.
        if let Some(i) = self.lone.iter().position(|l| l.0 == slot)
            && let Some(Some(pic)) = self.slots.get(slot)
        {
            let f = self.lone.swap_remove(i).1;
            match pic {
                AnyPic::Narrow(p) => p.publish(Some(f), p.height_mbs),
                AnyPic::Wide(p) => p.publish(Some(f), p.height_mbs),
            }
        }
        if let Some(Some(pic)) = self.slots.get(slot) {
            self.shown.push_back((pic.clone(), time, shown));
        }
    }

    fn h264(&mut self, p: &h264::Picture) -> Result<()> {
        let sps = &p.sps;
        let (chroma, separate) = (sps.chroma_format as u8, sps.separate_planes);
        let luma = sps.bit_depth_luma as u8;
        // Planes coded as monochrome take the luma depth.
        let depth = [luma, if chroma == 0 || separate { luma } else { sps.bit_depth_chroma as u8 }];
        let format = Format { chroma, separate, depth };
        if depth == [8, 8] { self.submit::<u8>(p, format) } else { self.submit::<u16>(p, format) }
    }

    fn hevc(&mut self, _: &hevc::Picture) -> Result<()> {
        Err(crate::Error::Unsupported("this decoder takes H.264 only".into()))
    }

    fn vp9(&mut self, _: &vp9::Picture) -> Result<()> {
        Err(crate::Error::Unsupported("this decoder takes H.264 only".into()))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::bitstream::nal_units;

    /// Annex B split into access units: a new one starts at a parameter
    /// set, delimiter or SEI after a slice, or at the first slice of a new
    /// primary picture (7.4.1.2.4), which may not be its first macroblock's.
    pub(super) fn access_units(data: &[u8]) -> Vec<Vec<u8>> {
        use crate::h264 as syntax;
        let mut units = Vec::new();
        let mut unit = Vec::new();
        let mut slices = false;
        let (mut sps, mut pps) = (vec![None; 32], vec![None; 256]);
        let mut current = None;
        let mut firsts = Vec::new();
        for nal in nal_units(data) {
            let kind = syntax::nal_type(nal);
            if kind == syntax::SPS
                && let Some((id, s)) = syntax::sps(nal)
            {
                sps[id as usize & 31] = Some(s);
            }
            if kind == syntax::PPS
                && let Some((id, p)) = syntax::pps_for(nal, 1).or_else(|| syntax::pps_for(nal, 3))
            {
                pps[id as usize & 255] = Some(p);
            }
            let slice = syntax::is_slice(kind) || kind == syntax::PARTITION_A;
            let header = slice.then(|| {
                let id = syntax::slice_start(nal)?.2 as usize;
                let p = pps.get(id)?.as_ref()?;
                let h = syntax::slice(nal, sps.get(p.sps as usize)?.as_ref()?, p)?;
                let idr = (kind == syntax::IDR).then_some(h.idr_pic_id);
                let reference = syntax::ref_idc(nal) != 0;
                let key = (id, h.frame_num, h.field, h.bottom, reference, idr, h.poc_lsb, h.delta_poc_bottom, h.delta_poc);
                Some((key, (h.colour_plane, h.first_mb), h.redundant_pic_cnt))
            });
            let first = match header.flatten() {
                Some((key, at, 0)) => {
                    let new = current != Some(key) || firsts.contains(&at);
                    if new {
                        current = Some(key);
                        firsts.clear();
                    }
                    firsts.push(at);
                    new
                }
                _ => false,
            };
            if slices && (matches!(kind, 6..=9) || first) {
                units.push(std::mem::take(&mut unit));
                slices = false;
            }
            slices |= slice;
            unit.extend_from_slice(&[0, 0, 0, 1]);
            unit.extend_from_slice(nal);
        }
        if !unit.is_empty() {
            units.push(unit);
        }
        units
    }

    static RECORDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    /// Residual bit ranges of each slice decoded while recording, and
    /// whether their macroblock is intra.
    static RECORDED: std::sync::Mutex<Vec<Vec<(usize, usize, bool)>>> = std::sync::Mutex::new(Vec::new());

    /// A new slice (`None`), or the residual of a macroblock of the last.
    pub(super) fn record(range: Option<(usize, usize, bool)>) {
        if RECORDING.load(std::sync::atomic::Ordering::Relaxed) {
            let mut log = RECORDED.lock().unwrap();
            match range {
                None => log.push(Vec::new()),
                Some(r) => log.last_mut().unwrap().push(r),
            }
        }
    }

    /// The pictures of `data`, interlaced ones woven.
    pub(crate) fn decode_all(data: &[u8]) -> Result<Vec<Frame>> {
        let mut d = H264Decoder::new()?;
        d.set_deinterlace(false);
        let mut frames = Vec::new();
        for (i, unit) in access_units(data).iter().enumerate() {
            d.decode(unit, i as i64)?;
            while let Some(f) = d.receive() {
                frames.push(f);
            }
        }
        d.flush()?;
        while let Some(f) = d.receive() {
            frames.push(f);
        }
        Ok(frames)
    }

    fn checksum(frames: &[Frame]) -> u64 {
        frames.iter().flat_map(|f| &f.data).fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
    }

    /// The shared test streams decode to what `ffmpeg -f rawvideo` gives:
    /// B-pyramid, weighted prediction and marking in `a.264`, CAVLC slices
    /// in `b.264`, scaling lists in `f.264`.
    #[test]
    fn matches_checksums() {
        let cases: [(&str, &[u8], u64); 3] = [
            ("a.264", include_bytes!("../hwdec/testdata/a.264"), 0xb28efe247e3857cd),
            ("b.264", include_bytes!("../hwdec/testdata/b.264"), 0xafc87e3b822e29d1),
            ("f.264", include_bytes!("../hwdec/testdata/f.264"), 0x0ae3e3a340d8435a),
        ];
        for (name, data, expected) in cases {
            let frames = decode_all(data).unwrap();
            assert_eq!((frames.len(), checksum(&frames)), (12, expected), "{name}");
        }
    }

    /// x264 `--tff` codes MBAFF frames; they decode woven, as
    /// `ffmpeg -f rawvideo` gives them, marked top field first.
    #[test]
    fn decodes_mbaff() {
        let frames = decode_all(include_bytes!("testdata/mbaff.264")).unwrap();
        assert!(frames.iter().all(|f| f.interlaced && f.top_field_first));
        assert_eq!((frames.len(), checksum(&frames)), (2, 0x55c0_ef4d_022d_ffa5));
    }

    /// Deinterlaced by default: the first field's lines stay as decoded.
    #[test]
    fn deinterlaces_mbaff() {
        let woven = decode_all(include_bytes!("testdata/mbaff.264")).unwrap();
        let mut d = H264Decoder::new().unwrap();
        let mut frames = Vec::new();
        for (i, unit) in access_units(include_bytes!("testdata/mbaff.264")).iter().enumerate() {
            d.decode(unit, i as i64).unwrap();
            frames.extend(std::iter::from_fn(|| d.receive()));
        }
        d.flush().unwrap();
        frames.extend(std::iter::from_fn(|| d.receive()));
        assert_eq!(frames.len(), woven.len());
        for (f, w) in frames.iter().zip(&woven) {
            assert!(!f.interlaced && f.top_field_first);
            let rows = f.data.chunks(f.stride).zip(w.data.chunks(w.stride));
            assert!(rows.take(f.rows).step_by(2).all(|(a, b)| a == b));
        }
    }

    /// Where a decoded picture first differs from the reference planes of
    /// a `w` x `h` picture: plane, x, y. Only the frame's own (even) size
    /// counts.
    pub(super) fn differs(f: &Frame, reference: &[u8], w: usize, h: usize, gray: bool) -> Option<(usize, usize, usize)> {
        let (fw, fh) = ((f.width as usize).min(w), (f.height as usize).min(h));
        for y in 0..fh {
            for x in 0..fw {
                if f.data[y * f.stride + x] != reference[y * w + x] {
                    return Some((0, x, y));
                }
            }
        }
        if gray {
            return None;
        }
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let chroma = &f.data[f.stride * f.rows..];
        for p in 0..2 {
            let plane = &reference[w * h + p * cw * ch..];
            for y in 0..fh / 2 {
                for x in 0..fw / 2 {
                    if chroma[y * f.stride + x * 2 + p] != plane[y * cw + x] {
                        return Some((1 + p, x, y));
                    }
                }
            }
        }
        None
    }

    /// Every `.264` in `TC_H264_STREAMS` against the `.yuv` beside it, which
    /// ffmpeg decoded, with its size and format in the `.txt`.
    #[test]
    #[ignore]
    fn matches_references() {
        let dir = std::path::PathBuf::from(std::env::var("TC_H264_STREAMS").expect("TC_H264_STREAMS"));
        let only = std::env::var("TC_H264_ONLY").ok();
        let mut names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "264" || e == "h264" || e == "26l" || e == "jsv" || e == "avc" || e == "jvt"))
            .filter(|p| only.as_ref().is_none_or(|o| p.file_stem().unwrap().to_string_lossy().contains(o.as_str())))
            .collect();
        names.sort();
        let mut failed = Vec::new();
        for path in names {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            let Ok(info) = std::fs::read_to_string(path.with_extension("txt")) else { continue };
            let info: Vec<&str> = info.split_whitespace().collect();
            let gray = info.get(2) == Some(&"gray");
            let data = std::fs::read(&path).unwrap();
            let profile = nal_units(&data).find(|n| crate::h264::nal_type(n) == crate::h264::SPS).and_then(|n| n.get(1).copied()).unwrap_or(0);
            let frames = match decode_all(&data) {
                Ok(f) => f,
                Err(e) => {
                    println!("{name} [{profile}]: {e}");
                    failed.push(name);
                    continue;
                }
            };
            // Without a size from the reference decoder, the stream's own.
            let (w, h): (usize, usize) = match (info[0].parse().unwrap(), frames.first()) {
                (0, Some(f)) => (f.width as usize, f.height as usize),
                (w, _) => (w, info[1].parse().unwrap()),
            };
            if w == 0 {
                println!("{name} [{profile}]: no pictures");
                failed.push(name);
                continue;
            }
            let reference = std::fs::read(path.with_extension("yuv")).unwrap();
            let size = if gray { w * h } else { w * h + 2 * w.div_ceil(2) * h.div_ceil(2) };
            let expected = reference.len() / size;
            let mut first = None;
            let mut bad = 0;
            for (i, (f, r)) in frames.iter().zip(reference.chunks_exact(size)).enumerate() {
                if let Some(at) = differs(f, r, w, h, gray) {
                    bad += 1;
                    first.get_or_insert((i, at));
                }
            }
            let ok = bad == 0 && frames.len() == expected;
            println!("{name} [{profile}]: {} of {expected} frames, {bad} differ{}", frames.len(), first.map_or(String::new(), |(i, (p, x, y))| format!(", first {i} plane {p} at {x},{y}")));
            if !ok {
                failed.push(name);
            }
        }
        assert!(failed.is_empty(), "{failed:?}");
    }

    /// Every conformance stream under `TC_H264_CONF` (a directory for each,
    /// the reference YUV beside the stream) against its reference, or
    /// against `<name>.yuv` in `TC_H264_REFS` with `<name>.txt` giving
    /// `width height pix_fmt` when the directory has none.
    #[test]
    #[ignore]
    fn matches_conformance() {
        let root = std::path::PathBuf::from(std::env::var("TC_H264_CONF").expect("TC_H264_CONF"));
        let refs = std::env::var("TC_H264_REFS").ok().map(std::path::PathBuf::from);
        let only = std::env::var("TC_H264_ONLY").ok();
        let is_stream = |p: &std::path::Path| {
            let e = p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            ["264", "jsv", "26l", "bits", "h264", "avc", "jvt", "bit"].contains(&e.as_str())
        };
        let is_yuv = |p: &std::path::Path| {
            let e = p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            e == "yuv" || e == "qcif"
        };
        let mut dirs: Vec<_> = std::fs::read_dir(&root).unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_dir()).collect();
        dirs.sort();
        let (mut passed, mut total) = (0, 0);
        for dir in dirs {
            let name = dir.file_name().unwrap().to_string_lossy().into_owned();
            if only.as_ref().is_some_and(|o| !o.split(',').any(|o| name.contains(o))) {
                continue;
            }
            // Some archives keep their files a directory down.
            let mut files = Vec::new();
            let mut walk = vec![dir.clone()];
            while let Some(d) = walk.pop() {
                for p in std::fs::read_dir(&d).unwrap().filter_map(|e| e.ok().map(|e| e.path())) {
                    if p.is_dir() {
                        if !p.ends_with("__MACOSX") {
                            walk.push(p);
                        }
                    } else {
                        files.push(p);
                    }
                }
            }
            files.sort();
            let Some(stream) = files.iter().find(|p| is_stream(p)) else { continue };
            let data = std::fs::read(stream).unwrap();
            let sps = nal_units(&data).find(|n| crate::h264::nal_type(n) == crate::h264::SPS).and_then(crate::h264::sps).map(|s| s.1);
            let profile = nal_units(&data).find(|n| crate::h264::nal_type(n) == crate::h264::SPS).and_then(|n| n.get(1).copied()).unwrap_or(0);
            let info = sps.map_or(String::from("?"), |s| {
                let scan = if s.frame_mbs_only { "p" } else if s.mbaff { "mbaff" } else { "field" };
                format!("{profile} {}:{} {}b {scan}", s.chroma_format, s.separate_planes as u8, s.bit_depth_luma.max(s.bit_depth_chroma))
            });
            total += 1;
            // References: the directory's, else one decoded elsewhere.
            let mut candidates: Vec<(Vec<u8>, bool)> = files.iter().filter(|p| is_yuv(p)).map(|p| (std::fs::read(p).unwrap(), false)).collect();
            if candidates.is_empty()
                && let Some(r) = &refs
                && let Ok(yuv) = std::fs::read(r.join(format!("{name}.yuv")))
            {
                let txt = std::fs::read_to_string(r.join(format!("{name}.txt"))).unwrap_or_default();
                candidates.push((yuv, txt.contains("gray")));
            }
            if candidates.is_empty() {
                println!("{name} [{info}]: no reference");
                continue;
            }
            let mut d = H264Decoder::new().unwrap();
            let mut frames = Vec::new();
            let mut failed = None;
            for (i, unit) in access_units(&data).iter().enumerate() {
                if let Err(e) = d.decode(unit, i as i64) {
                    failed = Some(e.to_string());
                    break;
                }
                while let Some(f) = d.receive_planes() {
                    frames.push(f);
                }
            }
            if failed.is_none() {
                let _ = d.flush();
                while let Some(f) = d.receive_planes() {
                    frames.push(f);
                }
            }
            if let Some(e) = failed {
                println!("{name} [{info}]: FAIL {e}");
                continue;
            }
            let Some(first) = frames.first() else {
                println!("{name} [{info}]: FAIL no pictures");
                continue;
            };
            let mut report = String::new();
            let mut ok = false;
            for (yuv, gray) in &candidates {
                let (w, h, f) = (first.width, first.height, first.format);
                let bytes = if f.depth[0].max(f.depth[1]) > 8 { 2 } else { 1 };
                let (sx, sy) = f.shift();
                let (cw, ch) = if f.chroma == 0 { (w.div_ceil(2), h.div_ceil(2)) } else { (w >> sx, h >> sy) };
                let full = (w * h + 2 * cw * ch) * bytes;
                let size = if *gray || yuv.len() % full != 0 && yuv.len() % (w * h * bytes) == 0 { w * h * bytes } else { full };
                let sample = |b: &[u8], i: usize| if bytes == 2 { u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) } else { b[i] as u16 };
                let grey = 1u16 << (f.depth[1] - 1);
                let mut bad = 0;
                let mut first_bad = None;
                for (n, (p, r)) in frames.iter().zip(yuv.chunks_exact(size)).enumerate() {
                    let planes = if size == full { 3 } else { 1 };
                    let mut at = 0;
                    'planes: for (k, plane) in p.planes.iter().enumerate().take(planes) {
                        let (pw, ph) = if k == 0 { (w, h) } else { (cw, ch) };
                        for i in 0..pw * ph {
                            let v = plane.get(i).copied().unwrap_or(grey);
                            if v != sample(&r[at..], i) {
                                bad += 1;
                                first_bad.get_or_insert((n, k, i % pw, i / pw, v, sample(&r[at..], i)));
                                break 'planes;
                            }
                        }
                        at += pw * ph * bytes;
                    }
                }
                let expected = yuv.len() / size;
                let good = bad == 0 && frames.len() == expected;
                report = format!("{} of {expected} frames, {bad} differ{}", frames.len(), first_bad.map_or(String::new(), |(n, k, x, y, v, e)| format!(", first {n} plane {k} at {x},{y}: {v} for {e}")));
                if good {
                    ok = true;
                    break;
                }
            }
            passed += ok as usize;
            println!("{name} [{info}]: {} {report}", if ok { "PASS" } else { "FAIL" });
        }
        println!("{passed} of {total} pass");
    }

    /// The pictures of `data` decoded on one thread, as planes.
    fn decode_planes(data: &[u8]) -> Vec<Planes> {
        let mut d = H264Decoder::new().unwrap();
        d.cpu = Cpu::new(1);
        let mut frames = Vec::new();
        for (i, unit) in access_units(data).iter().enumerate() {
            d.decode(unit, i as i64).unwrap();
            frames.extend(std::iter::from_fn(|| d.receive_planes()));
        }
        d.flush().unwrap();
        frames.extend(std::iter::from_fn(|| d.receive_planes()));
        frames
    }

    /// The CAVLC stream in `TC_H264_PARTITION` (no I_PCM, no constrained
    /// intra prediction, slices in order) recoded with its non-IDR slices
    /// as data partitions A, B and C decodes as it did.
    #[test]
    #[ignore]
    fn decodes_data_partitions() {
        use crate::bit_writer::BitWriter;
        use crate::h264 as syntax;
        let data = std::fs::read(std::env::var("TC_H264_PARTITION").expect("TC_H264_PARTITION")).unwrap();
        RECORDING.store(true, std::sync::atomic::Ordering::Relaxed);
        let whole = decode_planes(&data);
        RECORDING.store(false, std::sync::atomic::Ordering::Relaxed);
        let mut records = std::mem::take(&mut *RECORDED.lock().unwrap()).into_iter();
        let (mut sps, mut pps) = (vec![None; 32], vec![None; 256]);
        let mut out = Vec::new();
        let (mut split, mut intra, mut inter) = (0, 0, 0);
        for nal in nal_units(&data) {
            let kind = syntax::nal_type(nal);
            if kind == syntax::SPS {
                let (id, s) = syntax::sps(nal).unwrap();
                sps[id as usize] = Some(s);
            }
            if kind == syntax::PPS {
                let (id, p) = syntax::pps_for(nal, 1).unwrap();
                assert!(!p.constrained_intra_pred && !p.cabac);
                pps[id as usize] = Some(p);
            }
            if !syntax::is_slice(kind) {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(nal);
                continue;
            }
            let p = pps[syntax::slice_start(nal).unwrap().2 as usize].as_ref().unwrap();
            let h = syntax::slice(nal, sps[p.sps as usize].as_ref().unwrap(), p).unwrap();
            let ranges = records.next().expect("a slice decoded");
            if kind == syntax::IDR {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(nal);
                continue;
            }
            let rbsp = crate::bitstream::rbsp(&nal[1..]);
            let bit = |i: usize| rbsp[i / 8] >> (7 - i % 8) & 1 == 1;
            let last = rbsp.iter().rposition(|&b| b != 0).unwrap();
            let stop = last * 8 + 7 - rbsp[last].trailing_zeros() as usize;
            let end = h.header_bits as usize - 8;
            let ue = |w: &mut BitWriter, v: u32| {
                let n = 32 - (v + 1).leading_zeros();
                w.put(0, n - 1);
                w.put(v + 1, n);
            };
            // Partition A: the header, slice_id, then all but the residual.
            let mut a = BitWriter::new();
            (0..end).for_each(|i| a.bit(bit(i)));
            ue(&mut a, h.first_mb);
            let mut parts = [BitWriter::new(), BitWriter::new()];
            for w in &mut parts {
                ue(w, h.first_mb);
                if p.redundant_pic_cnt_present {
                    ue(w, h.redundant_pic_cnt);
                }
            }
            let mut at = end;
            for &(from, to, is_intra) in &ranges {
                (at..from).for_each(|i| a.bit(bit(i)));
                (from..to).for_each(|i| parts[!is_intra as usize].bit(bit(i)));
                *if is_intra { &mut intra } else { &mut inter } += to - from;
                at = to;
            }
            (at..stop).for_each(|i| a.bit(bit(i)));
            let header = nal[0] & 0x60;
            let rest = [syntax::PARTITION_B, syntax::PARTITION_C].into_iter().zip(parts);
            for (kind, mut w) in [(syntax::PARTITION_A, a)].into_iter().chain(rest) {
                w.bit(true);
                out.extend_from_slice(&crate::h264_write::nal(header | kind, &w.finish()));
            }
            split += 1;
        }
        assert!(records.next().is_none());
        let parted = decode_planes(&out);
        let pictures = whole.len();
        println!("{split} slices partitioned, {intra} bits of intra residual and {inter} of inter, {pictures} pictures");
        assert_eq!(parted.len(), whole.len());
        for (i, (a, b)) in parted.iter().zip(&whole).enumerate() {
            assert!(a.planes == b.planes, "picture {i} differs");
        }
        // Without partitions C, the pictures still come, without inter residual.
        let lost: Vec<u8> = nal_units(&out)
            .filter(|n| syntax::nal_type(n) != syntax::PARTITION_C)
            .flat_map(|n| [&[0, 0, 0, 1][..], n].concat())
            .collect();
        assert_eq!(decode_planes(&lost).len(), whole.len());
    }

    /// Decodes the H.264 in the file `TC_H264_SPEED` (MPEG-TS, MP4 or MKV)
    /// as a player would, unit by unit, and prints the rate; interlaced
    /// frames stay woven with `TC_H264_WOVEN` set.
    #[test]
    #[ignore]
    fn decodes_fast_enough() {
        use crate::{Demuxer, TrackKind};
        let path = std::env::var("TC_H264_SPEED").expect("TC_H264_SPEED");
        let mut demuxer = Demuxer::new(std::io::BufReader::new(std::fs::File::open(path).unwrap())).unwrap();
        let track = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).unwrap().clone();
        let mut units = Vec::new();
        while let Some(packet) = demuxer.read().unwrap() {
            if packet.track == track.id {
                units.push((packet.data.to_vec(), packet.pts));
            }
        }
        let threads = std::env::var("TC_H264_THREADS").ok().and_then(|t| t.parse().ok()).unwrap_or_else(threads);
        for round in 0..3 {
            let mut d = H264Decoder::new().unwrap();
            d.cpu = Cpu::new(threads);
            d.set_deinterlace(std::env::var_os("TC_H264_WOVEN").is_none());
            if !track.config.is_empty() {
                d.configure(&track.config).unwrap();
            }
            let started = std::time::Instant::now();
            let mut frames = 0;
            for (data, time) in &units {
                d.decode(data, *time).unwrap();
                while d.receive().is_some() {
                    frames += 1;
                }
            }
            d.flush().unwrap();
            while d.receive().is_some() {
                frames += 1;
            }
            let took = started.elapsed();
            println!("round {round}: {frames} frames in {took:.2?}, {:.1} fps", frames as f64 / took.as_secs_f64());
            assert_eq!(frames, units.len());
        }
    }
}
