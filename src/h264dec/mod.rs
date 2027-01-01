//! H.264 decoding on the CPU: Constrained Baseline, Main and High
//! profiles, 8-bit 4:2:0 and monochrome, progressive frames, written from
//! ITU-T H.264. Parameter sets, reference marking, lists and output order
//! come from [`hwdec`](crate::hwdec); this side decodes the slices, one
//! picture a thread, each waiting on the rows of its references.

mod bits;
mod cabac;
mod cabac_mb;
mod cavlc;
mod deblock;
mod idct;
mod inter;
mod intra;
mod picture;
mod slice;
mod tables;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::bitstream::{rbsp, Signal};
use crate::error::Result;
use crate::hwdec::{self, h264, hevc, vp9, Accel, Layout, Shown};
use crate::VideoCodec;
use picture::{Buffers, Picture};
use slice::{PictureJob, RefPic, Scratch, SliceJob};

/// Slice data that can't be decoded; the rest of the slice is concealed.
#[derive(Debug)]
pub(crate) enum Error {
    Bad,
}

/// A decoded picture: its visible part as packed NV12.
pub(crate) struct Frame {
    /// `rows` rows of luma, then half as many of Cb and Cr interleaved,
    /// each `stride` bytes.
    pub data: Vec<u8>,
    pub stride: usize,
    pub rows: usize,
    pub width: u32,
    pub height: u32,
    pub time: i64,
    pub signal: Signal,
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
}

impl H264Decoder {
    pub fn new() -> Result<Self> {
        Ok(Self { front: hwdec::Decoder::new(VideoCodec::H264)?, cpu: Cpu::new(threads()), flushed: false })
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
    }

    /// The next picture in display order. While more units come, one still
    /// decoding waits unless too many are queued.
    pub fn receive(&mut self) -> Option<Frame> {
        let (pic, _, _) = self.cpu.shown.front()?;
        if !pic.complete() && !self.flushed && self.cpu.shown.len() <= self.cpu.lag {
            return None;
        }
        let (pic, time, shown) = self.cpu.shown.pop_front()?;
        pic.wait(pic.height_mbs);
        let frame = nv12(&pic, time, shown);
        self.cpu.reclaim(pic);
        Some(frame)
    }
}

/// Threads for decoding: the machine's cores, up to 16.
fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(16)
}

/// The visible part of the picture as packed NV12.
fn nv12(pic: &Picture, time: i64, shown: Shown) -> Frame {
    let (x, y, width, height) = shown.area;
    let (x, y, w, h) = (x as usize, y as usize, width as usize, height as usize);
    let stride = pic.width_mbs * 16;
    let (luma, cb, cr) = (pic.luma_rows(), pic.chroma_rows(0), pic.chroma_rows(1));
    let mut data = Vec::with_capacity(w * h * 3 / 2);
    for row in luma.chunks_exact(stride).skip(y).take(h) {
        data.extend_from_slice(&row[x..x + w]);
    }
    let cs = stride / 2;
    let (cx, cw) = (x / 2, (x + w) / 2 - x / 2);
    if cw > 0 {
        let start = data.len();
        data.resize(start + cw * 2 * (h / 2), 0);
        let rows = cb.chunks_exact(cs).zip(cr.chunks_exact(cs)).skip(y / 2);
        for (out, (u, v)) in data[start..].chunks_exact_mut(cw * 2).zip(rows) {
            for (o, (&u, &v)) in out.as_chunks_mut::<2>().0.iter_mut().zip(u[cx..cx + cw].iter().zip(&v[cx..cx + cw])) {
                o[0] = u;
                o[1] = v;
            }
        }
    }
    Frame {
        data,
        stride: w,
        rows: h,
        width,
        height,
        time,
        signal: shown.signal,
        interlaced: false,
        top_field_first: false,
    }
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
                    .name(format!("h264 decode {i}"))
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
                                job.picture.pic.publish(job.picture.pic.height_mbs);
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
    /// Size in macroblocks.
    size: (usize, usize),
    /// The picture decoded last, for what a picture's slices leave out.
    last: Option<Arc<Picture>>,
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
            last: None,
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
        if let Ok(p) = Arc::try_unwrap(pic)
            && self.spare.len() < 4
            && (p.width_mbs, p.height_mbs) == self.size
        {
            self.spare.push(p.into_buffers());
        }
    }

    /// A reference picture from a place in `refs`.
    fn reference(&self, refs: &[h264::RefFrame], at: Option<usize>) -> Option<RefPic> {
        let r = refs.get(at?)?;
        let pic = self.slots.get(r.slot)?.clone()?;
        Some(RefPic { id: pic.id, pic, poc: r.top.min(r.bottom), long: r.long_term })
    }
}

impl Accel for Cpu {
    const LONG_SLICES: bool = true;
    const MONOCHROME: bool = true;
    const GAPS: bool = true;

    fn fits(&self, layout: &Layout) -> bool {
        self.size == (layout.width as usize / 16, layout.height as usize / 16)
    }

    fn prepare(&mut self, layout: Layout) -> Result<()> {
        if !self.fits(&layout) {
            self.size = (layout.width as usize / 16, layout.height as usize / 16);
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

    fn h264(&mut self, p: &h264::Picture) -> Result<()> {
        if p.sps.mbaff {
            return Err(crate::Error::Unsupported("interlaced H.264 (MBAFF) isn't decoded on the CPU".into()));
        }
        let (width, height) = (p.sps.width_in_mbs as usize, p.sps.height_in_mbs as usize);
        let sps = Arc::new(p.sps.clone());
        let pps = Arc::new(p.pps.clone());
        let mut slices = Vec::with_capacity(p.slices.len());
        let mut filters = Vec::with_capacity(p.slices.len());
        let mut refs_by_slice = Vec::with_capacity(p.slices.len());
        // What stands in for a reference that is missing.
        let stand_in = p.refs.iter().find_map(|r| self.slots.get(r.slot).cloned().flatten()).or_else(|| self.last.clone());
        for unit in &p.slices {
            let Some(header) = unit.header.clone() else { continue };
            if header.kind == crate::h264::SP || header.kind == crate::h264::SI {
                return Err(crate::Error::Unsupported("SP and SI slices (Extended profile) aren't decoded".into()));
            }
            let mut lists: [Vec<RefPic>; 2] = Default::default();
            let mut complete = true;
            for (l, list) in lists.iter_mut().enumerate() {
                for &at in &unit.lists[l] {
                    match self.reference(&p.refs, at).or_else(|| {
                        stand_in.clone().map(|pic| RefPic { id: pic.id, pic, poc: p.top.min(p.bottom) - 1, long: false })
                    }) {
                        Some(r) => list.push(r),
                        None => complete = false,
                    }
                }
            }
            if !complete {
                continue;
            }
            let mut data = rbsp(p.nal(unit));
            data.extend_from_slice(&[0; bits::PADDING]);
            let ids: [Vec<u32>; 2] = [0, 1].map(|l| lists[l].iter().map(|r| r.id).collect());
            filters.push(deblock::SliceFilter {
                disable: header.disable_deblocking_filter_idc,
                alpha_offset: header.alpha_offset_div2 * 2,
                beta_offset: header.beta_offset_div2 * 2,
                chroma_offset: [pps.chroma_qp_index_offset, pps.second_chroma_qp_index_offset],
                refs: ids.clone(),
            });
            refs_by_slice.push(ids);
            slices.push(SliceJob { header, data, lists });
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let buffers = self.spare.iter().position(|b| b.fits(width, height)).map(|i| self.spare.swap_remove(i));
        let pic = Arc::new(Picture::new(id, width, height, buffers, refs_by_slice));
        let job = PictureJob {
            pic: pic.clone(),
            sps,
            pps,
            poc: p.top.min(p.bottom),
            slices,
            filters,
            fallback: self.last.clone(),
        };
        if p.slot >= self.slots.len() {
            self.slots.resize(p.slot + 1, None);
        }
        if let Some(old) = self.slots[p.slot].replace(pic.clone()) {
            self.reclaim(old);
        }
        self.last = Some(pic);
        let generation = self.generation.load(Ordering::Acquire);
        let workers = self.workers.get_or_insert_with(|| Workers::start(self.count, self.generation.clone()));
        let job = Job { picture: job, generation };
        match workers.send.as_ref().map(|s| s.send(job)) {
            Some(Ok(())) => Ok(()),
            Some(Err(e)) => {
                // No thread to decode on: the picture is decoded here.
                let mut scratch = Scratch::default();
                slice::decode_picture(&e.0.picture, &mut scratch);
                Ok(())
            }
            None => Ok(()),
        }
    }

    fn hevc(&mut self, _: &hevc::Picture) -> Result<()> {
        Err(crate::Error::Unsupported("this decoder takes H.264 only".into()))
    }

    fn vp9(&mut self, _: &vp9::Picture) -> Result<()> {
        Err(crate::Error::Unsupported("this decoder takes H.264 only".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::nal_units;

    /// Annex B split into access units: a new one starts at a parameter
    /// set, delimiter or SEI after a slice, or at a slice whose first
    /// macroblock is 0.
    pub(super) fn access_units(data: &[u8]) -> Vec<Vec<u8>> {
        let mut units = Vec::new();
        let mut unit = Vec::new();
        let mut slices = false;
        for nal in nal_units(data) {
            let kind = crate::h264::nal_type(nal);
            let first = crate::h264::is_slice(kind) && crate::h264::slice_start(nal).is_some_and(|s| s.0 == 0);
            if slices && (matches!(kind, 6..=9) || first) {
                units.push(std::mem::take(&mut unit));
                slices = false;
            }
            slices |= crate::h264::is_slice(kind);
            unit.extend_from_slice(&[0, 0, 0, 1]);
            unit.extend_from_slice(nal);
        }
        if !unit.is_empty() {
            units.push(unit);
        }
        units
    }

    pub(super) fn decode_all(data: &[u8]) -> Result<Vec<Frame>> {
        let mut d = H264Decoder::new()?;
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

    /// x264 `--tff` codes MBAFF frames, which the CPU decoder refuses.
    #[test]
    fn refuses_interlaced() {
        let err = decode_all(include_bytes!("testdata/mbaff.264")).err();
        assert!(matches!(err, Some(crate::Error::Unsupported(_))), "{err:?}");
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

    /// Decodes the H.264 in the file `TC_H264_SPEED` (MPEG-TS, MP4 or MKV)
    /// as a player would, unit by unit, and prints the rate.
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
