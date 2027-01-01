//! AVI files: RIFF AVI 1.0 and OpenDML AVI 2.0 (`AVIX` parts, `indx` and
//! `ix##` indexes), read chunk by chunk. Opened whole, the index gives the
//! keyframes, the length and seeking.

use std::collections::VecDeque;
use std::io::Read;

use super::{ac3_programme, dts_frame, elementary, sps_size, Input, Packet, Track, TrackKind};
use crate::bitstream::nal_units;
use crate::clock::HNS_PER_SEC;
use crate::codec::AudioCodec;
use crate::error::{Error, Result};
use crate::vt_stream::{record_units, units, Nals, Reorder};
use crate::{h264, hevc, VideoCodec};

pub(super) fn is_avi(head: &[u8]) -> bool {
    head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"AVI "
}

/// Chunks larger than this aren't read.
const MAX_CHUNK: u64 = 256 << 20;

/// PCM frames a packet holds at most.
const PCM_PACKET: usize = 4096;

fn le16(b: &[u8], at: usize) -> u16 {
    b.get(at..at + 2).map_or(0, |b| u16::from_le_bytes([b[0], b[1]]))
}

fn le32(b: &[u8], at: usize) -> u32 {
    b.get(at..at + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
}

fn le64(b: &[u8], at: usize) -> u64 {
    b.get(at..at + 8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()))
}

/// The children of a RIFF list's body: each chunk's id and body.
fn chunks(mut body: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let id: [u8; 4] = body.get(..4)?.try_into().unwrap();
        let size = le32(body, 4) as usize;
        let inner = body.get(8..)?;
        let inner = &inner[..size.min(inner.len())];
        body = body.get(8 + size + size % 2..).unwrap_or(&[]);
        Some((id, inner))
    })
}

/// The stream a `##xx` chunk id belongs to.
fn stream_number(id: &[u8; 4]) -> Option<usize> {
    let digit = |b: u8| (b as char).to_digit(10);
    Some((digit(id[0])? * 10 + digit(id[1])?) as usize)
}

/// A packet of sound, all of it a keyframe.
fn sound(track: u32, data: Vec<u8>, pts: i64, duration: i64) -> Packet {
    Packet { track, data, pts, dts: pts, duration, keyframe: true, discontinuity: false }
}

/// The video codec a `BITMAPINFOHEADER`'s compression names, among those
/// decoded here.
fn video_codec(fourcc: [u8; 4]) -> Option<VideoCodec> {
    let upper = fourcc.map(|b| b.to_ascii_uppercase());
    Some(match &upper {
        b"H264" | b"X264" | b"AVC1" | b"DAVC" | b"SMV2" | b"VSSH" | b"Q264" | b"V264" | b"GAVC" | b"UMSV" | b"TSHD"
        | b"INMC" => VideoCodec::H264,
        b"HEVC" | b"H265" | b"HVC1" | b"HEV1" | b"X265" => VideoCodec::Hevc,
        b"MPG1" | b"MPG2" | b"MPEG" | b"PIM1" | b"PIM2" | b"MMES" | b"EM2V" | b"M2V1" | b"MPGV" => VideoCodec::Mpeg2,
        b"VP80" => VideoCodec::Vp8,
        b"VP90" => VideoCodec::Vp9,
        b"AV01" => VideoCodec::Av1,
        b"APCN" | b"APCH" | b"APCS" | b"APCO" | b"AP4H" | b"AP4X" => VideoCodec::ProRes,
        _ if crate::mjpeg::is_avi_code(&fourcc) => VideoCodec::Mjpeg,
        // MPEG-1 and MPEG-2 by number.
        _ if matches!(u32::from_le_bytes(fourcc), 0x1000_0001 | 0x1000_0002) => VideoCodec::Mpeg2,
        _ => return None,
    })
}

/// Compressed audio whose chunks may cut frames anywhere: it is cut into
/// frames again.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cut {
    Mpeg,
    Adts,
    Ac3,
    Dts,
}

#[derive(Clone, Copy, PartialEq)]
enum Content {
    Video(VideoCodec),
    Pcm { block: usize },
    /// A raw AAC frame a chunk.
    Aac,
    Cut(Cut),
}

/// A frame cut from a byte stream.
struct Frame {
    length: usize,
    /// Header bytes a decoder doesn't take.
    header: usize,
    samples: i64,
    rate: u32,
    channels: u16,
    codec: AudioCodec,
    /// ADTS: the `AudioSpecificConfig` its header gives.
    config: Vec<u8>,
}

/// The frame `b` starts: `None` if it isn't all there yet, `Some(None)` if
/// none starts here.
fn cut_frame(kind: Cut, b: &[u8]) -> Option<Option<Frame>> {
    let frame = match kind {
        Cut::Mpeg | Cut::Adts => {
            if b.len() < 9 {
                return None;
            }
            let Some(f) = (if kind == Cut::Mpeg { elementary::mpeg(b) } else { elementary::adts(b) }) else {
                return Some(None);
            };
            if f.length > b.len() {
                return None;
            }
            let (length, header, samples) = (f.length, f.header, f.samples);
            Frame { length, header, samples, rate: f.rate, channels: f.channels, codec: f.codec, config: f.config }
        }
        Cut::Ac3 => {
            let length = ac3_programme(b)?;
            let h = crate::ac3::Header::parse(b).filter(|_| length > 0);
            let Some(h) = h else { return Some(None) };
            let channels = crate::ac3::stream_format(&b[..length]).map_or(0, |f| f.1);
            let codec = if h.eac3 { AudioCodec::Eac3 } else { AudioCodec::Ac3 };
            Frame { length, header: 0, samples: 256 * h.blocks as i64, rate: h.rate, channels, codec, config: Vec::new() }
        }
        Cut::Dts => {
            let length = dts_frame(b)?;
            let h = crate::dts::Header::parse(b).filter(|_| length > 0);
            let Some(h) = h else { return Some(None) };
            let (rate, channels) = crate::dts::stream_format(&b[..length]).unwrap_or((h.rate, 0));
            let samples = 32 * h.blocks as i64;
            Frame { length, header: 0, samples, rate, channels, codec: AudioCodec::Dts, config: Vec::new() }
        }
    };
    Some(Some(frame))
}

/// Whether a frame starts decoding, from its own bits.
fn is_key(codec: VideoCodec, data: &[u8], length_size: usize, indexed: Option<bool>) -> bool {
    match codec {
        VideoCodec::H264 => units(data, length_size).iter().any(|nal| {
            let kind = h264::nal_type(nal);
            kind == h264::IDR
                || (indexed == Some(true)
                    && h264::is_slice(kind)
                    && h264::slice_start(nal).is_some_and(|(_, t, _)| t == h264::I || t == h264::SI))
        }),
        VideoCodec::Hevc => units(data, length_size).iter().any(|nal| nal.len() > 1 && hevc::is_irap(hevc::nal_type(nal))),
        VideoCodec::Vp8 => data.first().is_some_and(|b| b & 1 == 0),
        VideoCodec::Vp9 => crate::vp9::keyframe_size(data).is_some(),
        VideoCodec::Av1 => indexed == Some(true) || av1_sequence_header(data),
        VideoCodec::Mpeg2 => crate::mpeg2::starts_intra(data),
        VideoCodec::ProRes | VideoCodec::Mjpeg => true,
    }
}

/// Whether AV1 OBUs hold a sequence header, as a keyframe's temporal unit
/// does.
fn av1_sequence_header(mut data: &[u8]) -> bool {
    while let Some(&header) = data.first() {
        let extension = (header >> 2 & 1) as usize;
        let mut at = 1 + extension;
        let size = if header & 2 != 0 {
            let (mut size, mut shift) = (0usize, 0);
            loop {
                let Some(&b) = data.get(at) else { return false };
                at += 1;
                size |= ((b & 0x7f) as usize) << shift;
                shift += 7;
                if b & 0x80 == 0 || shift > 56 {
                    break;
                }
            }
            size
        } else {
            data.len().saturating_sub(at)
        };
        if header >> 3 & 15 == 1 {
            return true;
        }
        data = data.get(at + size..).unwrap_or(&[]);
    }
    false
}

/// An index entry: where a chunk's data is, and the chunks and bytes of
/// its stream before it.
#[derive(Clone, Copy)]
struct Entry {
    at: u64,
    size: u32,
    key: bool,
    chunks: u64,
    bytes: u64,
}

/// H.264 and HEVC in AVI carry decoding times only: the presentation times
/// come from the picture order, the pictures shown in turn taking the
/// frames' times, and decoding times go back by the pictures that may wait.
struct Order {
    nals: Nals,
    shown: Reorder<u64>,
    /// Pictures that may wait before they show, from the first picture.
    delay: Option<u32>,
    /// The times of the pictures so far in decoding order, not yet given out.
    slots: VecDeque<i64>,
    /// Packets in decoding order, with the picture still waiting for its
    /// time, and their number since the start.
    waiting: VecDeque<(Packet, Option<u64>, u64)>,
    /// The chunk times of the packets since the start, from the `first`.
    stamps: VecDeque<i64>,
    first: u64,
    count: u64,
    length_size: usize,
}

impl Order {
    fn new(codec: VideoCodec, length_size: usize) -> Self {
        Self {
            nals: Nals::new(codec).keep_leading(),
            shown: Reorder::default(),
            delay: None,
            slots: VecDeque::new(),
            waiting: VecDeque::new(),
            stamps: VecDeque::new(),
            first: 0,
            count: 0,
            length_size,
        }
    }

    /// Takes a packet timed by its chunk; false if its pictures can't be
    /// ordered (field pictures), and then nothing waits any more.
    fn push(&mut self, packet: Packet, frame: i64, queue: &mut VecDeque<Packet>) -> bool {
        let number = self.first + self.stamps.len() as u64;
        self.stamps.push_back(packet.dts);
        let mut pictures = Vec::new();
        for nal in units(&packet.data, self.length_size) {
            if self.nals.nal(nal, 0, &mut pictures).is_err() {
                self.waiting.push_back((packet, None, number));
                self.finish(frame, queue);
                return false;
            }
        }
        self.nals.finish(&mut pictures);
        let mut seq = None;
        if let Some(picture) = pictures.first() {
            if picture.restart {
                self.shown.drain();
                self.assign();
            }
            self.delay.get_or_insert(picture.reorder);
            self.count += 1;
            self.shown.push(picture.poc, picture.reorder, self.count);
            self.slots.push_back(packet.dts);
            seq = Some(self.count);
        }
        self.waiting.push_back((packet, seq, number));
        self.assign();
        self.release(frame, queue);
        true
    }

    /// Gives the pictures whose turn to show came the next frames' times.
    fn assign(&mut self) {
        while let Some(seq) = self.shown.pop() {
            let Some(slot) = self.slots.pop_front() else { break };
            if let Some(w) = self.waiting.iter_mut().find(|w| w.1 == Some(seq)) {
                w.0.pts = slot;
                w.1 = None;
            }
        }
    }

    /// Queues the packets in front whose times are known: each decodes at
    /// the time of the packet `delay` before it, the first ones as many
    /// frames before the first.
    fn release(&mut self, frame: i64, queue: &mut VecDeque<Packet>) {
        let delay = self.delay.unwrap_or(0) as u64;
        while self.waiting.front().is_some_and(|w| w.1.is_none()) {
            let (mut packet, _, number) = self.waiting.pop_front().unwrap();
            let dts = match number.checked_sub(delay) {
                Some(before) => self.stamps.get((before - self.first) as usize).copied().unwrap_or(packet.dts),
                None => {
                    let known = (self.stamps.len() as u64 - 1).min(delay);
                    let gap = if known > 0 { (self.stamps[known as usize] - self.stamps[0]) / known as i64 } else { frame };
                    self.stamps[0] - (delay - number) as i64 * gap
                }
            };
            packet.dts = dts.min(packet.pts);
            queue.push_back(packet);
        }
        // The times still needed: from `delay` before the oldest packet waiting.
        let oldest = self.waiting.front().map_or(self.first + self.stamps.len() as u64, |w| w.2);
        while self.stamps.len() > delay as usize + 1 && self.first + delay < oldest {
            self.stamps.pop_front();
            self.first += 1;
        }
    }

    /// Queues everything waiting, at the end or before a jump.
    fn finish(&mut self, frame: i64, queue: &mut VecDeque<Packet>) {
        self.shown.drain();
        self.assign();
        for w in &mut self.waiting {
            w.1 = None;
        }
        self.release(frame, queue);
    }

    fn reset(&mut self) {
        self.nals.reset();
        self.shown.clear();
        self.slots.clear();
        self.waiting.clear();
        self.stamps.clear();
        self.first = 0;
    }
}

struct Stream {
    /// Index in the tracks, when the stream is read.
    track: Option<usize>,
    video: bool,
    content: Option<Content>,
    scale: u64,
    rate: u64,
    start: u64,
    /// Bytes of a unit of `scale` / `rate`; 0 when each chunk is one.
    sample_size: u64,
    /// In units, as the header says.
    length: u64,
    /// Chunks and bytes read so far.
    chunks: u64,
    bytes: u64,
    /// The `indx` super index: where each `ix##` chunk is.
    parts: Vec<u64>,
    index: Vec<Entry>,
    /// Parameter sets kept apart in Annex B, put before keyframes that
    /// come without them.
    sets: Vec<u8>,
    /// Length prefixes of H.264 and HEVC after a decoder configuration
    /// record, 0 for Annex B.
    length_size: usize,
    /// Cut audio: bytes not cut yet, where in the stream they start, and
    /// where chunks start and their times.
    buffer: Vec<u8>,
    buffer_at: u64,
    starts: VecDeque<(u64, i64)>,
    /// The last frame's time and the samples after it, at a rate.
    counted: Option<(i64, i64, u32)>,
    order: Option<Box<Order>>,
    /// MPEG video: frames cut and timed from the pictures' order, from
    /// the time of the first frame read.
    pictures: Option<(Box<crate::mpeg2::Packetizer>, Option<i64>)>,
    /// Chunks before this byte of the file are passed over: video before
    /// the keyframe a seek went to.
    from: u64,
}

impl Stream {
    /// The time `units` of `scale` / `rate` after the stream starts.
    fn time(&self, units: u64) -> i64 {
        ((self.start + units) as i128 * self.scale as i128 * HNS_PER_SEC as i128 / self.rate.max(1) as i128) as i64
    }

    /// When the byte `bytes` of fixed-size samples plays.
    fn byte_time(&self, bytes: u64) -> i64 {
        let size = self.sample_size.max(1) as i128;
        let units = self.start as i128 * size + bytes as i128;
        (units * self.scale as i128 * HNS_PER_SEC as i128 / (self.rate.max(1) as i128 * size)) as i64
    }

    /// When the chunk after `chunks` chunks and `bytes` bytes plays.
    fn chunk_time(&self, chunks: u64, bytes: u64) -> i64 {
        if self.sample_size == 0 { self.time(chunks) } else { self.byte_time(bytes) }
    }

    /// Chunks a chunk of `size` bytes counts for: an empty video chunk is a
    /// frame dropped, an empty audio chunk nothing.
    fn counts(&self, size: usize) -> u64 {
        (self.video || size > 0) as u64
    }

    fn frame(&self) -> i64 {
        self.time(1) - self.time(0)
    }

    /// What the index says of the chunk whose data is at `at`.
    fn indexed(&self, at: u64) -> Option<bool> {
        let i = self.index.binary_search_by_key(&at, |e| e.at).ok()?;
        Some(self.index[i].key)
    }

    /// Forgets what was read, to go on from the chunk after `chunks` and
    /// `bytes`.
    fn reset(&mut self, chunks: u64, bytes: u64) {
        (self.chunks, self.bytes) = (chunks, bytes);
        self.buffer.clear();
        self.buffer_at = bytes;
        self.starts.clear();
        self.counted = None;
        if let Some(order) = &mut self.order {
            order.reset();
        }
        if let Some((pictures, base)) = &mut self.pictures {
            pictures.reset();
            *base = None;
        }
        self.from = 0;
    }

    /// When an audio frame starting at byte `at` of the stream plays:
    /// counted on from the frames before while that stays within half a
    /// frame of what the chunks say.
    fn audio_time(&mut self, at: u64, samples: i64, rate: u32) -> i64 {
        let counted = self.counted.filter(|c| c.2 == rate).map(|(base, n, r)| base + super::to_hns(n, r));
        let said = if self.sample_size > 0 {
            self.byte_time(at)
        } else if let Some(&(_, time)) = self.starts.iter().find(|s| s.0 == at) {
            time
        } else if let Some(counted) = counted {
            counted
        } else {
            self.starts.iter().rev().find(|s| s.0 <= at).map_or(0, |s| s.1)
        };
        let half = super::to_hns(samples, rate) / 2;
        let time = match counted {
            Some(c) if (c - said).abs() <= half => c,
            _ => said,
        };
        match &mut self.counted {
            Some(c) if Some(time) == counted => c.1 += samples,
            c => *c = Some((time, samples, rate)),
        }
        time
    }
}

#[derive(Default)]
pub(super) struct Avi {
    pub changed: bool,
    pub duration: Option<i64>,
    /// The stream headers were read.
    pub ready: bool,
    streams: Vec<Stream>,
    /// Frames of the whole file from the OpenDML header, or the main header.
    total_frames: u64,
    /// Where the first `movi` list's four-character code is.
    movi: Option<u64>,
    indexed: bool,
}

impl Avi {
    /// Reads one chunk, or goes into a list; false at the end.
    pub fn step<R: Read>(
        &mut self,
        input: &mut Input<R>,
        tracks: &mut Vec<Track>,
        queue: &mut VecDeque<Packet>,
    ) -> Result<bool> {
        let at = input.position;
        let Some(head) = input.take(8)? else {
            self.finish(tracks, queue);
            return Ok(false);
        };
        let id: [u8; 4] = head[..4].try_into().unwrap();
        let size = le32(&head, 4) as u64;
        let pad = size % 2;
        let skip = |input: &mut Input<R>, n: u64| input.go_to(input.position + n);
        let more = match &id {
            // Sizes of the file and its lists are passed over: they are often
            // wrong in files cut short or still being written.
            b"RIFF" => input.take(4)?.is_some(),
            b"LIST" => match input.take(4)?.as_deref() {
                None => false,
                Some(b"movi") => {
                    self.movi.get_or_insert(at + 8);
                    if !self.ready {
                        return Err(Error::Unsupported("an AVI file without stream headers".into()));
                    }
                    true
                }
                Some(b"rec ") => true,
                Some(b"hdrl") if !self.ready => match input.take(size.saturating_sub(4).min(MAX_CHUNK) as usize)? {
                    Some(body) => {
                        self.header(&body, tracks);
                        skip(input, pad)?
                    }
                    None => false,
                },
                Some(_) => skip(input, size.saturating_sub(4) + pad)?,
            },
            _ => match stream_number(&id).filter(|&n| self.streams.get(n).is_some_and(|s| s.track.is_some())) {
                // Palette changes.
                Some(_) if &id[2..] == b"pc" => skip(input, size + pad)?,
                Some(n) if size <= MAX_CHUNK => match input.take(size as usize)? {
                    Some(body) => {
                        self.chunk(n, at + 8, body, tracks, queue);
                        skip(input, pad)?
                    }
                    None => false,
                },
                _ => skip(input, size + pad)?,
            },
        };
        if !more {
            self.finish(tracks, queue);
        }
        Ok(more)
    }

    /// The `hdrl` list: the streams and their tracks.
    fn header(&mut self, body: &[u8], tracks: &mut Vec<Track>) {
        for (id, inner) in chunks(body) {
            match (&id, inner.get(..4)) {
                (b"avih", _) => self.total_frames = le32(inner, 16) as u64,
                (b"LIST", Some(b"strl")) => self.stream(&inner[4..], tracks),
                (b"LIST", Some(b"odml")) => {
                    for (id, dmlh) in chunks(&inner[4..]) {
                        if &id == b"dmlh" {
                            self.total_frames = self.total_frames.max(le32(dmlh, 0) as u64);
                        }
                    }
                }
                _ => {}
            }
        }
        self.ready = true;
        self.changed = true;
        self.duration = self.stated_length();
    }

    /// A `strl` list: one stream.
    fn stream(&mut self, body: &[u8], tracks: &mut Vec<Track>) {
        let (mut strh, mut strf, mut parts) = (&[][..], &[][..], Vec::new());
        for (id, inner) in chunks(body) {
            match &id {
                b"strh" => strh = inner,
                b"strf" => strf = inner,
                b"indx" => parts = super_index(inner),
                _ => {}
            }
        }
        let number = self.streams.len();
        let mut stream = Stream {
            track: None,
            video: strh.get(..4) == Some(b"vids"),
            content: None,
            scale: le32(strh, 20).max(1) as u64,
            rate: le32(strh, 24).max(1) as u64,
            start: le32(strh, 28) as u64,
            sample_size: le32(strh, 44) as u64,
            length: le32(strh, 32) as u64,
            chunks: 0,
            bytes: 0,
            parts,
            index: Vec::new(),
            sets: Vec::new(),
            length_size: 0,
            buffer: Vec::new(),
            buffer_at: 0,
            starts: VecDeque::new(),
            counted: None,
            order: None,
            pictures: None,
            from: 0,
        };
        let made = match strh.get(..4) {
            Some(b"vids") => Self::video_track(&mut stream, strf),
            Some(b"auds") => Self::audio_track(&mut stream, strf),
            _ => None,
        };
        if let Some((kind, config)) = made {
            stream.track = Some(tracks.len());
            let id = number as u32 + 1;
            tracks.push(Track { id, kind, config, language: None, audio_start: None, audio_end: None });
        }
        self.streams.push(stream);
    }

    /// A video stream's track, from its `BITMAPINFOHEADER`.
    fn video_track(stream: &mut Stream, strf: &[u8]) -> Option<(TrackKind, Vec<u8>)> {
        let codec = video_codec(strf.get(16..20)?.try_into().unwrap())?;
        let width = le32(strf, 4) as i32;
        let height = le32(strf, 8) as i32;
        // Writers count what follows the 40 bytes in the header's size, or not.
        let extra = strf.get(40..).unwrap_or_default();
        stream.sample_size = 0;
        let mut config = Vec::new();
        match codec {
            VideoCodec::H264 | VideoCodec::Hevc => {
                if extra.first() == Some(&1) {
                    if let Ok((length_size, _)) = record_units(codec, extra) {
                        stream.length_size = length_size;
                        config = extra.to_vec();
                    }
                } else if nal_units(extra).next().is_some() {
                    stream.sets = extra.to_vec();
                }
                stream.order = Some(Box::new(Order::new(codec, stream.length_size)));
                if stream.length_size > 0 {
                    // The parameter sets come from the record.
                    let order = stream.order.as_mut().unwrap();
                    for nal in record_units(codec, extra).map(|r| r.1).unwrap_or_default() {
                        let _ = order.nals.nal(nal, 0, &mut Vec::new());
                    }
                }
            }
            VideoCodec::Mpeg2 => {
                config = crate::mpeg2::sequence_headers(extra).unwrap_or_default();
                stream.pictures = Some((Box::new(crate::mpeg2::Packetizer::new()), None));
            }
            VideoCodec::Av1 if extra.first() == Some(&0x81) => config = extra.to_vec(),
            VideoCodec::ProRes => config = strf[16..20].to_ascii_lowercase(),
            _ => {}
        }
        stream.content = Some(Content::Video(codec));
        Some((TrackKind::Video { codec, width: width.unsigned_abs(), height: height.unsigned_abs() }, config))
    }

    /// An audio stream's track, from its `WAVEFORMATEX`.
    fn audio_track(stream: &mut Stream, strf: &[u8]) -> Option<(TrackKind, Vec<u8>)> {
        let mut tag = le16(strf, 0);
        let channels = le16(strf, 2);
        let rate = le32(strf, 4);
        let block = le16(strf, 12) as usize;
        let bits = le16(strf, 14) as u32;
        let extra = strf.get(18..18 + le16(strf, 16) as usize).unwrap_or_default();
        // WAVE_FORMAT_EXTENSIBLE: the real tag starts the sub-format GUID,
        // but for E-AC-3's GUID of its own.
        if tag == 0xfffe && extra.len() >= 22 {
            const EAC3: [u8; 16] =
                [0xaf, 0x87, 0xfb, 0xa7, 0x02, 0x2d, 0xfb, 0x42, 0xa4, 0xd4, 0x05, 0xcd, 0x93, 0x84, 0x3b, 0xdd];
            tag = if extra[6..22] == EAC3 { 0x2000 } else { le16(extra, 6) };
        }
        if channels == 0 || rate == 0 {
            return None;
        }
        let lc_config = || {
            let index = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350]
                .iter()
                .position(|&r| r == rate)
                .unwrap_or(4) as u8;
            let channels = channels.min(7) as u8;
            vec![(2 << 3) | (index >> 1), ((index & 1) << 7) | (channels << 3)]
        };
        let (content, codec, config) = match tag {
            1 | 3 => {
                let config = super::pcm_config(bits, tag == 3);
                super::pcm_format(&config)?;
                if block != channels as usize * bits as usize / 8 {
                    return None;
                }
                stream.sample_size = block as u64;
                (Content::Pcm { block }, AudioCodec::Pcm, config)
            }
            0x50 | 0x55 => (Content::Cut(Cut::Mpeg), AudioCodec::Mp3, Vec::new()),
            0x1600 | 0x1602 => (Content::Cut(Cut::Adts), AudioCodec::Aac, lc_config()),
            0xff | 0x706d | 0x4143 | 0xa106 => {
                let config = if extra.is_empty() { lc_config() } else { extra.to_vec() };
                (Content::Aac, AudioCodec::Aac, config)
            }
            0x2000 => (Content::Cut(Cut::Ac3), AudioCodec::Ac3, Vec::new()),
            0x2001 => (Content::Cut(Cut::Dts), AudioCodec::Dts, Vec::new()),
            _ => return None,
        };
        // Chunks counted by their number when the stream says each is a unit
        // of its rate; a scale of 1 only counts bytes.
        if stream.sample_size == 0 && stream.scale == 1 {
            stream.sample_size = 1;
        }
        stream.content = Some(content);
        Some((TrackKind::Audio { codec, sample_rate: rate, channels }, config))
    }

    /// How long the headers say the streams last.
    fn stated_length(&self) -> Option<i64> {
        let mut longest = None;
        for s in self.streams.iter().filter(|s| s.track.is_some()) {
            let mut units = s.length;
            if matches!(s.content, Some(Content::Video(_))) {
                units = units.max(self.total_frames);
            }
            longest = longest.max(Some(s.time(units) - s.time(0)));
        }
        longest.filter(|&l| l > 0)
    }

    /// A chunk of stream `n` whose data starts at byte `at` of the file.
    fn chunk(&mut self, n: usize, at: u64, data: Vec<u8>, tracks: &mut [Track], queue: &mut VecDeque<Packet>) {
        let s = &mut self.streams[n];
        let (chunks, bytes) = (s.chunks, s.bytes);
        s.chunks += s.counts(data.len());
        s.bytes += data.len() as u64;
        let (Some(t), Some(content)) = (s.track, s.content) else { return };
        if at < s.from || data.is_empty() {
            return;
        }
        let id = tracks[t].id;
        let time = s.chunk_time(chunks, bytes);
        match content {
            Content::Video(codec) => {
                let key = is_key(codec, &data, s.length_size, s.indexed(at));
                self.video(n, codec, data, time, key, tracks, queue);
            }
            Content::Pcm { block } => {
                for (i, piece) in data.chunks(PCM_PACKET * block).enumerate() {
                    let from = bytes + (i * PCM_PACKET * block) as u64;
                    let pts = s.byte_time(from);
                    let duration = s.byte_time(from + piece.len() as u64) - pts;
                    queue.push_back(sound(id, piece.to_vec(), pts, duration));
                }
            }
            Content::Aac
                if tracks[t].config.is_empty() || !elementary::adts(&data).is_some_and(|f| f.length <= data.len()) =>
            {
                let TrackKind::Audio { sample_rate, .. } = tracks[t].kind else { return };
                let samples = if crate::aac::sbr_config(&tracks[t].config) { 2048 } else { 1024 };
                s.starts.clear();
                s.starts.push_back((bytes, time));
                let pts = s.audio_time(bytes, samples, sample_rate);
                let duration = super::to_hns(samples, sample_rate);
                queue.push_back(sound(id, data, pts, duration));
            }
            // ADTS frames under a raw AAC tag.
            Content::Aac => {
                s.content = Some(Content::Cut(Cut::Adts));
                self.cut(n, Cut::Adts, data, bytes, time, tracks, queue);
            }
            Content::Cut(kind) => self.cut(n, kind, data, bytes, time, tracks, queue),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn video(
        &mut self,
        n: usize,
        codec: VideoCodec,
        mut data: Vec<u8>,
        time: i64,
        key: bool,
        tracks: &mut [Track],
        queue: &mut VecDeque<Packet>,
    ) {
        let s = &mut self.streams[n];
        let track = &mut tracks[s.track.unwrap()];
        let mut size = None;
        match codec {
            VideoCodec::H264 | VideoCodec::Hevc => {
                size = units(&data, s.length_size).iter().find_map(|nal| sps_size(codec, nal));
                let has_sps = size.is_some();
                if key && !has_sps && !s.sets.is_empty() {
                    data.splice(0..0, s.sets.iter().copied());
                }
            }
            VideoCodec::Vp8 if key => size = crate::webp::vp8::frame_size(&data).map(|(w, h)| (w as u32, h as u32)),
            VideoCodec::Vp9 if key => size = crate::vp9::keyframe_size(&data),
            _ => {}
        }
        if let (Some(size), TrackKind::Video { width, height, .. }) = (size, &mut track.kind)
            && size != (*width, *height)
        {
            (*width, *height) = size;
            self.changed = true;
        }
        let packet =
            Packet { track: track.id, data, pts: time, dts: time, duration: s.frame(), keyframe: key, discontinuity: false };
        let frame = s.frame();
        if let Some((pictures, base)) = &mut s.pictures {
            let base = *base.get_or_insert(time);
            pictures.push(&packet.data, None, None);
            while let Some(f) = pictures.next() {
                queue.push_back(Packet {
                    track: packet.track,
                    data: f.data,
                    pts: f.pts + base,
                    dts: f.dts + base,
                    duration: f.duration,
                    keyframe: f.key,
                    discontinuity: false,
                });
            }
            if let (Some(seq), TrackKind::Video { width, height, .. }) = (pictures.sequence(), &mut track.kind)
                && (seq.width, seq.height) != (*width, *height)
            {
                (*width, *height) = (seq.width, seq.height);
                self.changed = true;
            }
            return;
        }
        if let Some(order) = &mut s.order {
            if !order.push(packet, frame, queue) {
                s.order = None;
            }
            return;
        }
        queue.push_back(packet);
    }

    /// Cuts audio into frames, timed by the chunks they start in.
    #[allow(clippy::too_many_arguments)]
    fn cut(
        &mut self,
        n: usize,
        kind: Cut,
        data: Vec<u8>,
        bytes: u64,
        time: i64,
        tracks: &mut [Track],
        queue: &mut VecDeque<Packet>,
    ) {
        let s = &mut self.streams[n];
        if s.buffer.is_empty() {
            s.buffer_at = bytes;
        }
        s.buffer.extend_from_slice(&data);
        s.starts.push_back((bytes, time));
        let track = &mut tracks[s.track.unwrap()];
        let mut at = 0;
        while at < s.buffer.len() {
            let frame = match cut_frame(kind, &s.buffer[at..]) {
                None => break,
                Some(None) => {
                    at += 1;
                    continue;
                }
                Some(Some(frame)) => frame,
            };
            let payload = s.buffer[at + frame.header..at + frame.length].to_vec();
            if let TrackKind::Audio { codec, sample_rate, channels } = &mut track.kind {
                let mut format = (frame.codec, frame.rate, if frame.channels == 0 { *channels } else { frame.channels });
                // ADTS: the config its header gives, with SBR where the first frame has it.
                let known = crate::aac::core_config(&track.config);
                let config = (kind == Cut::Adts && known.as_ref().map(|c| &c[..]) != Some(&frame.config[..]))
                    .then(|| match crate::aac::implicit_sbr(&frame.config, &payload) {
                        Some((config, rate, count)) => {
                            (format.1, format.2) = (rate, count);
                            config
                        }
                        None => frame.config.clone(),
                    });
                if format != (*codec, *sample_rate, *channels) || config.is_some() {
                    (*codec, *sample_rate, *channels) = format;
                    if let Some(config) = config {
                        track.config = config;
                    }
                    self.changed = true;
                }
            }
            let pts = s.audio_time(s.buffer_at + at as u64, frame.samples, frame.rate);
            let duration = super::to_hns(frame.samples, frame.rate);
            queue.push_back(sound(track.id, payload, pts, duration));
            at += frame.length;
        }
        // Bytes that start no frame are let go past a megabyte.
        if at == 0 && s.buffer.len() > 1 << 20 {
            at = s.buffer.len() - 16;
        }
        s.buffer.drain(..at);
        s.buffer_at += at as u64;
        while s.starts.len() > 1 && s.starts[1].0 <= s.buffer_at {
            s.starts.pop_front();
        }
    }

    /// Queues what waits, at the end of the file.
    fn finish(&mut self, tracks: &mut [Track], queue: &mut VecDeque<Packet>) {
        for s in &mut self.streams {
            let frame = s.frame();
            if let Some(order) = &mut s.order {
                order.finish(frame, queue);
            }
            if let (Some((pictures, Some(base))), Some(t)) = (&mut s.pictures, s.track) {
                pictures.finish();
                while let Some(f) = pictures.next() {
                    let (pts, dts) = (f.pts + *base, f.dts + *base);
                    let track = tracks[t].id;
                    let (data, duration, keyframe) = (f.data, f.duration, f.key);
                    queue.push_back(Packet { track, data, pts, dts, duration, keyframe, discontinuity: false });
                }
            }
        }
    }

    /// Reads the index of a file opened whole: the OpenDML indexes, else
    /// `idx1`. Reading goes on where it was.
    pub fn index<R: Read>(&mut self, input: &mut Input<R>) -> Result<()> {
        let (Some(length), true, true) = (input.length, input.seek.is_some(), self.ready) else { return Ok(()) };
        let back = input.position;
        let mut found = false;
        for n in 0..self.streams.len() {
            for part in std::mem::take(&mut self.streams[n].parts) {
                input.go_to(part)?;
                let Some(head) = input.take(8)? else { continue };
                let size = le32(&head, 4) as u64;
                if size > MAX_CHUNK || part + size > length {
                    continue;
                }
                let Some(body) = input.take(size as usize)? else { continue };
                standard_index(&body, &mut self.streams[n].index);
            }
            found |= !self.streams[n].index.is_empty();
        }
        if !found {
            self.read_idx1(input, length)?;
        }
        for s in &mut self.streams {
            s.index.sort_by_key(|e| e.at);
            s.index.dedup_by_key(|e| e.at);
            let (mut chunks, mut bytes) = (0, 0);
            for e in &mut s.index {
                (e.chunks, e.bytes) = (chunks, bytes);
                chunks += s.video as u64 | (e.size > 0) as u64;
                bytes += e.size as u64;
            }
        }
        self.indexed = self.streams.iter().any(|s| s.track.is_some() && !s.index.is_empty());
        if self.indexed {
            let ends = self.streams.iter().filter(|s| s.track.is_some() && !s.index.is_empty()).map(|s| {
                let last = s.index.last().unwrap();
                s.chunk_time(last.chunks + s.counts(last.size as usize), last.bytes + last.size as u64) - s.time(0)
            });
            self.duration = ends.max().filter(|&d| d > 0).or(self.duration);
        }
        input.go_to(back)?;
        Ok(())
    }

    /// The `idx1` chunk after the first `movi` list.
    fn read_idx1<R: Read>(&mut self, input: &mut Input<R>, length: u64) -> Result<()> {
        let mut at = 12u64;
        let mut movi = self.movi;
        let mut idx1 = None;
        while at + 8 <= length {
            input.go_to(at)?;
            let Some(head) = input.take(12)? else { break };
            let size = le32(&head, 4) as u64;
            match &head[..4] {
                b"LIST" if &head[8..12] == b"movi" => {
                    movi.get_or_insert(at + 8);
                }
                b"idx1" => {
                    idx1 = Some((at + 8, size));
                    break;
                }
                _ => {}
            }
            if size == 0 && &head[..4] == b"LIST" {
                break;
            }
            at += 8 + size + size % 2;
        }
        let (Some((from, size)), Some(movi)) = (idx1, movi) else { return Ok(()) };
        if size > MAX_CHUNK {
            return Ok(());
        }
        input.go_to(from)?;
        let Some(body) = input.take(size as usize)? else { return Ok(()) };
        let number = |e: &[u8; 16]| stream_number(e[..4].try_into().unwrap());
        let entries: Vec<&[u8; 16]> = body.as_chunks::<16>().0.iter().filter(|e| number(e).is_some()).collect();
        // Offsets count from the `movi` code, or from the file's start.
        let mut base = movi;
        if let Some(first) = entries.first() {
            let offset = le32(&first[..], 8) as u64;
            for candidate in [movi, 0] {
                input.go_to(candidate + offset)?;
                if input.take(4)?.as_deref() == Some(&first[..4]) {
                    base = candidate;
                    break;
                }
            }
        }
        for e in entries {
            let n = stream_number(e[..4].try_into().unwrap()).unwrap();
            if let Some(s) = self.streams.get_mut(n)
                && &e[2..4] != b"pc"
            {
                let at = base + le32(e, 8) as u64 + 8;
                s.index.push(Entry { at, size: le32(e, 12), key: le32(e, 4) & 0x10 != 0, chunks: 0, bytes: 0 });
            }
        }
        Ok(())
    }

    /// Goes to the last keyframe of the first video stream at or before
    /// `time`, the other streams from a frame before it, and gives its time
    /// and track.
    pub fn seek<R: Read>(&mut self, input: &mut Input<R>, time: i64, tracks: &[Track]) -> Result<Option<(i64, u32)>> {
        if !self.indexed || input.seek.is_none() {
            return Ok(None);
        }
        let read = |s: &Stream| s.track.is_some() && !s.index.is_empty();
        let video = self.streams.iter().position(|s| read(s) && matches!(s.content, Some(Content::Video(_))));
        let Some(lead) = video.or_else(|| self.streams.iter().position(read)) else { return Ok(None) };
        let s = &self.streams[lead];
        let entry_time = |s: &Stream, e: &Entry| s.chunk_time(e.chunks, e.bytes);
        let keys = || s.index.iter().filter(|e| e.key && e.size > 0);
        let key = keys().take_while(|e| entry_time(s, e) <= time).last().or_else(|| keys().next()).unwrap_or(&s.index[0]);
        let (key, key_time) = (*key, entry_time(s, key));
        let mut start = key.at;
        for (n, other) in self.streams.iter().enumerate() {
            if n == lead || !read(other) {
                continue;
            }
            let before = other.index.partition_point(|e| entry_time(other, e) <= key_time);
            if let Some(e) = other.index.get(before.saturating_sub(2)) {
                start = start.min(e.at);
            }
        }
        for (n, s) in self.streams.iter_mut().enumerate() {
            let next = s.index.partition_point(|e| e.at < start);
            let (chunks, bytes) = match s.index.get(next) {
                Some(e) => (e.chunks, e.bytes),
                None => s.index.last().map_or((0, 0), |e| (e.chunks + s.counts(e.size as usize), e.bytes + e.size as u64)),
            };
            s.reset(chunks, bytes);
            if n == lead {
                s.from = key.at;
            }
        }
        input.go_to(start - 8)?;
        let track = tracks[self.streams[lead].track.unwrap()].id;
        Ok(Some((key_time, track)))
    }
}

/// The `ix##` chunks an `indx` super index lists; empty for any other index.
fn super_index(indx: &[u8]) -> Vec<u64> {
    // wLongsPerEntry, bIndexSubType, bIndexType (0: of indexes), entries in use.
    if indx.get(3) != Some(&0) {
        return Vec::new();
    }
    let count = le32(indx, 4) as usize;
    let entries = indx.get(24..).unwrap_or_default().as_chunks::<16>().0;
    entries.iter().take(count).map(|e| le64(e, 0)).filter(|&at| at > 0).collect()
}

/// The entries of a standard index (`ix##`, or an `indx` of chunks).
fn standard_index(body: &[u8], out: &mut Vec<Entry>) {
    let longs = le16(body, 0) as usize;
    if body.get(3) != Some(&1) || longs < 2 {
        return;
    }
    let count = le32(body, 4) as usize;
    let base = le64(body, 12);
    for e in body.get(24..).unwrap_or_default().chunks_exact(longs * 4).take(count) {
        let size = le32(e, 4);
        let at = base + le32(e, 0) as u64;
        out.push(Entry { at, size: size & 0x7fff_ffff, key: size & 0x8000_0000 == 0, chunks: 0, bytes: 0 });
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::super::{to_hns, Format};
    use super::*;
    use crate::Demuxer;

    /// x264 with pyramid B-frames, a keyframe every 20 frames, and MP3.
    const H264_MP3: &[u8] = include_bytes!("testdata/h264_mp3.avi");
    /// MPEG-2 video with B-frames, AC-3 and 8-bit PCM.
    const MPEG2_AC3_U8: &[u8] = include_bytes!("testdata/mpeg2_ac3_u8.avi");

    fn packets(demuxer: &mut Demuxer<impl Read>) -> Vec<Packet> {
        std::iter::from_fn(|| demuxer.read().unwrap()).collect()
    }

    fn of(packets: &[Packet], track: u32) -> Vec<&Packet> {
        packets.iter().filter(|p| p.track == track).collect()
    }

    /// Reads without seeking.
    struct Stream<'a>(&'a [u8]);

    impl Read for Stream<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.0.read(buf)
        }
    }

    #[test]
    fn times_pictures_by_their_order() {
        let mut demuxer = Demuxer::open(Cursor::new(H264_MP3)).unwrap();
        assert_eq!(demuxer.tracks()[0].kind, TrackKind::Video { codec: VideoCodec::H264, width: 64, height: 48 });
        assert_eq!(demuxer.tracks()[1].kind, TrackKind::Audio { codec: AudioCodec::Mp3, sample_rate: 44100, channels: 1 });
        assert_eq!(demuxer.duration(), Some(20_375_510));
        let all = packets(&mut demuxer);
        let (video, audio) = (of(&all, 1), of(&all, 2));
        assert_eq!((video.len(), audio.len()), (50, 78));
        // As the same encoding in MP4 times them.
        let shown: Vec<i64> = video.iter().take(12).map(|p| p.pts / 10_000).collect();
        assert_eq!(shown, [0, 160, 80, 40, 120, 320, 240, 200, 280, 480, 400, 360]);
        let decoded: Vec<i64> = video.iter().map(|p| p.dts).collect();
        assert!(decoded.windows(2).all(|w| w[0] < w[1]) && decoded[0] == -800_000);
        assert!(video.iter().all(|p| p.dts <= p.pts));
        let mut times: Vec<i64> = video.iter().map(|p| p.pts).collect();
        times.sort_unstable();
        assert_eq!(times, (0..50).map(|i| i * 400_000).collect::<Vec<_>>());
        let keys: Vec<i64> = video.iter().filter(|p| p.keyframe).map(|p| p.pts).collect();
        assert_eq!(keys, [0, 8_000_000, 16_000_000]);
        // MP3 frames one a chunk, after three empty chunks that count for nothing.
        assert!(audio.iter().enumerate().all(|(i, p)| p.pts == to_hns(i as i64 * 1152, 44100)));
        assert_eq!(demuxer.tracks()[1].mpeg_audio_layer(), Some(3));
    }

    #[test]
    fn reads_as_a_stream() {
        let whole = packets(&mut Demuxer::open(Cursor::new(H264_MP3)).unwrap());
        let mut demuxer = Demuxer::new(Stream(H264_MP3)).unwrap();
        let streamed = packets(&mut demuxer);
        assert_eq!(streamed.len(), whole.len());
        for (a, b) in streamed.iter().zip(&whole) {
            assert_eq!((a.track, a.pts, a.dts, &a.data), (b.track, b.pts, b.dts, &b.data));
        }
    }

    fn check_seeks(data: Vec<u8>) {
        let whole = packets(&mut Demuxer::open(Cursor::new(data.clone())).unwrap());
        let keys: Vec<i64> = of(&whole, 1).iter().filter(|p| p.keyframe).map(|p| p.pts).collect();
        let mut demuxer = Demuxer::open(Cursor::new(data)).unwrap();
        for target in [12_000_000, 3_000_000, 19_000_000, 0, 8_000_000] {
            let at = demuxer.seek(target).unwrap();
            assert_eq!(at, keys.iter().copied().filter(|&k| k <= target).max().unwrap());
            let after = packets(&mut demuxer);
            let first = after.iter().find(|p| p.track == 1).unwrap();
            assert!(first.keyframe && first.pts == at);
            // The sound from the frame playing at the keyframe on.
            let sound = after.iter().find(|p| p.track == 2).unwrap();
            assert!(sound.pts <= at && sound.pts + sound.duration > at, "{} {at}", sound.pts);
            assert_eq!(of(&after, 2).len(), of(&whole, 2).iter().filter(|p| p.pts >= sound.pts).count());
        }
    }

    #[test]
    fn seeks_by_the_index() {
        check_seeks(H264_MP3.to_vec());
    }

    fn chunk(id: &[u8], body: &[u8]) -> Vec<u8> {
        let mut out = [id, &(body.len() as u32).to_le_bytes()[..], body].concat();
        if body.len() % 2 == 1 {
            out.push(0);
        }
        out
    }

    fn list(kind: &[u8], body: &[u8]) -> Vec<u8> {
        chunk(b"LIST", &[kind, body].concat())
    }

    /// The file rewritten as OpenDML: two RIFF parts, `indx` super indexes
    /// pointing at an `ix##` index in each part, no `idx1`.
    fn opendml(avi: &[u8]) -> Vec<u8> {
        let riff = &avi[12..];
        let body_of = |kind: &[u8]| chunks(riff).find(|c| &c.0 == b"LIST" && &c.1[..4] == kind).unwrap().1;
        let (hdrl, movi) = (body_of(b"hdrl"), body_of(b"movi"));
        let idx1 = chunks(riff).find(|c| &c.0 == b"idx1").unwrap().1;
        let frames: Vec<([u8; 4], &[u8])> = chunks(&movi[4..]).filter(|c| stream_number(&c.0).is_some()).collect();
        let keys: Vec<bool> = idx1.as_chunks::<16>().0.iter().map(|e| le32(e, 4) & 0x10 != 0).collect();
        assert_eq!(keys.len(), frames.len());
        let avih = chunks(&hdrl[4..]).find(|c| &c.0 == b"avih").unwrap().1;
        let strls: Vec<&[u8]> = chunks(&hdrl[4..]).filter(|c| &c.0 == b"LIST").map(|c| c.1).collect();
        // The header has the same size whatever the indexes' places.
        let header = |parts: &[Vec<(u64, u32)>]| {
            let mut body = chunk(b"avih", avih);
            for (n, strl) in strls.iter().enumerate() {
                let mut indx = vec![4, 0, 0, 0];
                indx.extend_from_slice(&2u32.to_le_bytes());
                indx.extend_from_slice(&frames.iter().find(|f| stream_number(&f.0) == Some(n)).unwrap().0);
                indx.extend_from_slice(&[0; 12]);
                for &(at, size) in &parts[n] {
                    indx.extend_from_slice(&at.to_le_bytes());
                    indx.extend_from_slice(&size.to_le_bytes());
                    indx.extend_from_slice(&0u32.to_le_bytes());
                }
                let kept = chunks(&strl[4..]).filter(|c| matches!(&c.0, b"strh" | b"strf")).map(|c| chunk(&c.0, c.1));
                body.extend(list(b"strl", &[kept.collect::<Vec<_>>().concat(), chunk(b"indx", &indx)].concat()));
            }
            list(b"hdrl", &body)
        };
        let mut parts = vec![vec![(0, 0); 2]; strls.len()];
        let head_len = header(&parts).len();
        // Each part: its chunks, then a standard index of each stream.
        let mut movis = Vec::new();
        let mut at = 12 + head_len;
        let half = frames.len() / 2;
        for (p, range) in [0..half, half..frames.len()].into_iter().enumerate() {
            let list_at = at + if p == 0 { 0 } else { 12 };
            let base = list_at as u64 + 8;
            let mut body = b"movi".to_vec();
            let mut placed = Vec::new();
            for i in range {
                placed.push((i, base + body.len() as u64 + 8));
                body.extend(chunk(&frames[i].0, frames[i].1));
            }
            for (n, part) in parts.iter_mut().enumerate() {
                let mine: Vec<(usize, u64)> =
                    placed.iter().copied().filter(|&(i, _)| stream_number(&frames[i].0) == Some(n)).collect();
                let mut ix = vec![2, 0, 0, 1];
                ix.extend_from_slice(&(mine.len() as u32).to_le_bytes());
                ix.extend_from_slice(&frames[mine[0].0].0);
                ix.extend_from_slice(&base.to_le_bytes());
                ix.extend_from_slice(&0u32.to_le_bytes());
                for &(i, data_at) in &mine {
                    ix.extend_from_slice(&((data_at - base) as u32).to_le_bytes());
                    let delta = if keys[i] { 0 } else { 0x8000_0000 };
                    ix.extend_from_slice(&(frames[i].1.len() as u32 | delta).to_le_bytes());
                }
                part[p] = (base + body.len() as u64, 8 + ix.len() as u32);
                body.extend(chunk(format!("ix{n:02}").as_bytes(), &ix));
            }
            let movi = chunk(b"LIST", &body);
            at = list_at + movi.len();
            movis.push(movi);
        }
        let mut file = chunk(b"RIFF", &[&b"AVI "[..], &header(&parts), &movis[0]].concat());
        assert_eq!(file.len(), 12 + head_len + movis[0].len());
        file.extend(chunk(b"RIFF", &[&b"AVIX"[..], &movis[1]].concat()));
        file
    }

    #[test]
    fn reads_opendml_indexes() {
        let converted = opendml(H264_MP3);
        assert!(converted.windows(4).any(|w| w == b"AVIX") && !converted.windows(4).any(|w| w == b"idx1"));
        let whole = packets(&mut Demuxer::open(Cursor::new(H264_MP3)).unwrap());
        let mut demuxer = Demuxer::open(Cursor::new(converted.clone())).unwrap();
        let Format::Avi(avi) = &demuxer.format else { panic!() };
        assert!(avi.indexed && avi.streams.iter().all(|s| s.index.len() > 40));
        let read = packets(&mut demuxer);
        assert_eq!(read.len(), whole.len());
        let same = |a: &Packet, b: &Packet| (a.track, a.pts, a.keyframe, &a.data) == (b.track, b.pts, b.keyframe, &b.data);
        assert!(read.iter().zip(&whole).all(|(a, b)| same(a, b)));
        check_seeks(converted);
    }

    #[test]
    fn reads_mpeg2_ac3_and_8_bit_pcm() {
        let mut demuxer = Demuxer::open(Cursor::new(MPEG2_AC3_U8)).unwrap();
        let all = packets(&mut demuxer);
        let tracks = demuxer.tracks();
        assert_eq!(tracks[0].kind, TrackKind::Video { codec: VideoCodec::Mpeg2, width: 64, height: 48 });
        assert_eq!(tracks[0].is_mpeg1_video(), Some(false));
        assert_eq!(tracks[1].kind, TrackKind::Audio { codec: AudioCodec::Ac3, sample_rate: 48000, channels: 1 });
        assert!(!tracks[1].config.is_empty());
        assert_eq!(tracks[2].kind, TrackKind::Audio { codec: AudioCodec::Pcm, sample_rate: 22050, channels: 1 });
        assert_eq!(tracks[2].config, [8, 0]);
        let (video, ac3, pcm) = (of(&all, 1), of(&all, 2), of(&all, 3));
        assert_eq!((video.len(), ac3.len()), (30, 38));
        // B-frames show before the reference frame decoded ahead of them.
        let shown: Vec<i64> = video.iter().take(7).map(|p| p.pts / 10_000).collect();
        assert_eq!(shown, [0, 120, 40, 80, 240, 160, 200]);
        assert!(ac3.iter().enumerate().all(|(i, p)| p.pts == i as i64 * 320_000 && p.duration == 320_000));
        // One byte a sample, the last packet ending where the samples do.
        let end = pcm.last().map_or(0, |p| ((p.pts + p.duration) * 22050 / 10_000_000) as usize);
        assert_eq!(pcm.iter().map(|p| p.data.len()).sum::<usize>(), end);
        // A keyframe every 12 pictures.
        let keys: Vec<i64> = video.iter().filter(|p| p.keyframe).map(|p| p.pts).collect();
        assert_eq!(keys, [0, 4_800_000, 9_600_000]);
    }

    #[test]
    fn finds_sound_frames_cut_across_chunks() {
        // MP3 frames of 52 and 53 bytes in chunks of 50.
        let mut avi = Avi::default();
        let strf = [0x55, 0, 1, 0, 0x22, 0x56, 0, 0, 0xd0, 0x07, 0, 0, 1, 0, 0, 0, 0, 0];
        let mut stream_header = [0u8; 56];
        stream_header[..4].copy_from_slice(b"auds");
        stream_header[20..24].copy_from_slice(&1u32.to_le_bytes());
        stream_header[24..28].copy_from_slice(&2000u32.to_le_bytes());
        stream_header[44..48].copy_from_slice(&1u32.to_le_bytes());
        let strl = [&b"strh"[..], &56u32.to_le_bytes(), &stream_header, b"strf", &18u32.to_le_bytes(), &strf].concat();
        let hdrl = [&b"LIST"[..], &(strl.len() as u32 + 4).to_le_bytes(), b"strl", &strl].concat();
        let mut tracks = Vec::new();
        avi.header(&hdrl, &mut tracks);
        // MPEG-2 Layer III, 16 kbit/s at 22.05 kHz, mono.
        let frame = |padding: u8| {
            let mut f = vec![0xff, 0xf3, 0x20 | padding << 1, 0xc4];
            f.resize(52 + padding as usize, 0);
            f
        };
        let stream: Vec<u8> = (0..8).flat_map(|i| frame(i % 2)).collect();
        let mut queue = VecDeque::new();
        for (i, piece) in stream.chunks(50).enumerate() {
            avi.chunk(0, 100 + i as u64 * 58, piece.to_vec(), &mut tracks, &mut queue);
        }
        let sizes: Vec<usize> = queue.iter().map(|p| p.data.len()).collect();
        assert_eq!(sizes, [52, 53, 52, 53, 52, 53, 52, 53]);
        assert!(queue.iter().enumerate().all(|(i, p)| p.pts == to_hns(i as i64 * 576, 22050)));
        assert_eq!(tracks[0].kind, TrackKind::Audio { codec: AudioCodec::Mp3, sample_rate: 22050, channels: 1 });
    }
}
