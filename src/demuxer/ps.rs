//! MPEG program streams (`.mpg`, `.mpeg`, `.vob`, `.m2p`): packs of PES
//! packets in the MPEG-1 (ISO/IEC 11172-1) or MPEG-2 (ISO/IEC 13818-1)
//! syntax, with the substreams DVDs keep in private stream 1; and bare MPEG
//! video elementary streams (`.m2v`, `.m1v`), which carry no times.

use std::collections::{HashMap, VecDeque};
use std::io::Read;

use super::lossless::pcm_config;
use super::{to_hns, Content, Input, Keys, Packet, Stream, Track, TrackKind, Ts};
use crate::clock::HNS_PER_SEC;
use crate::codec::AudioCodec;
use crate::error::Result;
use crate::subtitle::SubtitleCodec;
use crate::VideoCodec;

/// The track of a bare video stream.
const ES_TRACK: u16 = 0xe0;

/// Whether `head` starts a program stream: a pack header.
pub(super) fn is_program(head: &[u8]) -> bool {
    head.starts_with(&[0, 0, 1, 0xba])
}

/// Whether `head` starts a bare MPEG video stream: a sequence header.
pub(super) fn is_video(head: &[u8]) -> bool {
    let zeros = head.iter().take_while(|&&b| b == 0).count();
    zeros >= 2 && head.get(zeros..zeros + 2) == Some(&[1, 0xb3])
}

pub(super) struct Ps {
    /// A bare video stream rather than packs.
    pub bare: bool,
    streams: HashMap<u16, Stream>,
    /// DVD subpicture units being gathered: their bytes, time and where
    /// they started.
    units: HashMap<u16, (Vec<u8>, Option<i64>, u64)>,
    /// DVD LPCM substreams.
    lpcm: HashMap<u16, Lpcm>,
    clock: Option<i64>,
    pub changed: bool,
    pub keys: Keys,
    /// From the first time to the end of the last frame, when the file was
    /// opened whole.
    pub duration: Option<i64>,
    /// PES packets read since the start.
    pub packets: u64,
}

impl Ps {
    pub fn new(bare: bool) -> Self {
        Self {
            bare,
            streams: HashMap::new(),
            units: HashMap::new(),
            lpcm: HashMap::new(),
            clock: None,
            changed: false,
            keys: Keys::default(),
            duration: None,
            packets: 0,
        }
    }

    /// Forgets what is in progress, to read on from somewhere else.
    pub fn reset(&mut self) {
        for stream in self.streams.values_mut() {
            stream.reset();
        }
        self.units.clear();
        self.lpcm.clear();
    }

    /// Whether enough was read to know the tracks: every stream of a DVD
    /// shows within its first packs.
    pub fn settled(&self) -> bool {
        self.packets >= if self.bare { 1 } else { 200 }
    }

    pub fn step<R: Read>(
        &mut self,
        input: &mut Input<R>,
        tracks: &mut Vec<Track>,
        queue: &mut VecDeque<Packet>,
    ) -> Result<bool> {
        if self.bare {
            return self.bare_step(input, tracks, queue);
        }
        let at = input.position;
        let Some(head) = input.take(4)? else {
            self.end(tracks, queue);
            return Ok(false);
        };
        if head[..3] != [0, 0, 1] {
            // Lost: on to the next start code.
            input.unread(&head[1..]);
            if !input.find(&[0, 0, 1], super::SCAN)? {
                self.end(tracks, queue);
                return Ok(false);
            }
            return Ok(true);
        }
        let code = head[3];
        match code {
            0xba => {
                let Some(first) = input.take(1)? else {
                    self.end(tracks, queue);
                    return Ok(false);
                };
                // MPEG-2 packs have ten bytes and stuffing, MPEG-1 packs eight.
                if first[0] >> 6 == 1 {
                    let Some(rest) = input.take(9)? else { return Ok(false) };
                    input.take((rest[8] & 7) as usize)?;
                } else {
                    input.take(7)?;
                }
            }
            0xb9 => {}
            0xbd | 0xc0..=0xef => {
                let Some(length) = input.take(2)? else {
                    self.end(tracks, queue);
                    return Ok(false);
                };
                let length = u16::from_be_bytes([length[0], length[1]]) as usize;
                // A file cut short still gives what it has of the last one.
                let mut body = vec![0; length];
                let got = input.fill(&mut body)?;
                body.truncate(got);
                self.packets += 1;
                self.pes(code, &body, at, tracks, queue);
                if got < length {
                    self.end(tracks, queue);
                    return Ok(false);
                }
            }
            0xbb..=0xff => {
                let Some(length) = input.take(2)? else { return Ok(false) };
                input.take(u16::from_be_bytes([length[0], length[1]]) as usize)?;
            }
            // A start code of the video outside any PES: not a pack.
            _ => {}
        }
        Ok(true)
    }

    /// Reads on in a bare video stream.
    fn bare_step<R: Read>(
        &mut self,
        input: &mut Input<R>,
        tracks: &mut Vec<Track>,
        queue: &mut VecDeque<Packet>,
    ) -> Result<bool> {
        let at = input.position;
        let mut chunk = vec![0; 64 << 10];
        let got = input.fill(&mut chunk)?;
        chunk.truncate(got);
        if got == 0 {
            self.end(tracks, queue);
            return Ok(false);
        }
        self.packets += 1;
        let first = at == 0;
        let stream = self.stream(ES_TRACK, Content::Mpeg2Video, tracks);
        // Times count from 0 at the start.
        stream.pts = first.then_some(0);
        stream.dts = None;
        self.deliver(ES_TRACK, chunk, at, tracks, queue);
        Ok(true)
    }

    /// Takes one PES packet of stream `code`, without its start code and
    /// length, that started at `at`.
    fn pes(&mut self, code: u8, body: &[u8], at: u64, tracks: &mut Vec<Track>, queue: &mut VecDeque<Packet>) {
        let Some((pts, dts, payload)) = pes_header(body) else { return };
        let (id, content, payload) = match code {
            0xe0..=0xef => (code as u16, Content::Mpeg2Video, payload),
            0xc0..=0xdf => (code as u16, Content::Mpeg, payload),
            _ => {
                let Some(&sub) = payload.first() else { return };
                match sub {
                    // AC-3 and DTS after their frame count and pointer.
                    0x80..=0x87 => (0xbd00 | sub as u16, Content::Ac3, payload.get(4..).unwrap_or_default()),
                    0x88..=0x8f => (0xbd00 | sub as u16, Content::Dts, payload.get(4..).unwrap_or_default()),
                    0xa0..=0xa7 => {
                        self.lpcm(0xbd00 | sub as u16, payload, pts, at, tracks, queue);
                        return;
                    }
                    0x20..=0x3f => (0xbd00 | sub as u16, Content::Subtitles(SubtitleCodec::VobSub), &payload[1..]),
                    // AC-3 with no substream header, as some files keep it.
                    0x0b if payload.get(1) == Some(&0x77) => (0xbd00, Content::Ac3, payload),
                    _ => return,
                }
            }
        };
        if content == Content::Subtitles(SubtitleCodec::VobSub) {
            self.subpicture(id, payload, pts, at, tracks, queue);
            return;
        }
        let stream = self.stream(id, content, tracks);
        stream.pts = pts;
        stream.dts = dts.or(pts);
        self.deliver(id, payload.to_vec(), at, tracks, queue);
    }

    /// Gathers a subpicture unit, which may span PES packets: its first two
    /// bytes give its size.
    fn subpicture(
        &mut self,
        id: u16,
        data: &[u8],
        pts: Option<i64>,
        at: u64,
        tracks: &mut Vec<Track>,
        queue: &mut VecDeque<Packet>,
    ) {
        let unit = self.units.entry(id).or_insert_with(|| (Vec::new(), None, at));
        if unit.0.is_empty() {
            *unit = (Vec::new(), pts, at);
        }
        unit.0.extend_from_slice(data);
        let size = unit.0.get(..2).map_or(usize::MAX, |b| u16::from_be_bytes([b[0], b[1]]) as usize);
        if unit.0.len() < size {
            return;
        }
        let (data, pts, at) = std::mem::take(unit);
        let stream = self.stream(id, Content::Subtitles(SubtitleCodec::VobSub), tracks);
        stream.pts = pts;
        stream.dts = pts;
        self.deliver(id, data, at, tracks, queue);
    }

    /// Takes a DVD LPCM PES payload: a substream header giving the format,
    /// then big-endian samples, which come out little-endian, 20-bit ones
    /// as 24-bit.
    fn lpcm(
        &mut self,
        id: u16,
        payload: &[u8],
        pts: Option<i64>,
        at: u64,
        tracks: &mut Vec<Track>,
        queue: &mut VecDeque<Packet>,
    ) {
        let Some(head) = payload.get(..7) else { return };
        let bits = [16, 20, 24, 0][(head[5] >> 6) as usize];
        let rate = [48_000, 96_000, 44_100, 32_000][(head[5] >> 4 & 3) as usize];
        let channels = (head[5] & 7) as u16 + 1;
        if bits == 0 {
            return;
        }
        let kept = if bits == 16 { 16 } else { 24 };
        let kind = TrackKind::Audio { codec: AudioCodec::Pcm, sample_rate: rate, channels };
        match tracks.iter_mut().find(|t| t.id == id as u32) {
            Some(track) if track.kind == kind => {}
            Some(track) => {
                (track.kind, track.config) = (kind, pcm_config(kept, false));
                self.changed = true;
                self.lpcm.remove(&id);
            }
            None => {
                let track = Track {
                    id: id as u32,
                    kind,
                    config: pcm_config(kept, false),
                    language: None,
                    audio_start: None,
                    audio_end: None,
                };
                let place = tracks.iter().position(|t| t.id > id as u32).unwrap_or(tracks.len());
                tracks.insert(place, track);
                self.changed = true;
            }
        }
        let lpcm = self.lpcm.entry(id).or_default();
        // 20- and 24-bit samples come in pairs per channel.
        let group = if bits == 16 { 2 * channels as usize } else { bits as usize * channels as usize * 2 / 8 };
        let frames = if bits == 16 { 1 } else { 2 };
        // The time of the first byte: the PES time is the first frame's the
        // pointer shows, counted from the pointer field's last byte.
        let first = (u16::from_be_bytes([head[2], head[3]]) as usize + 3).saturating_sub(7);
        let time = pts.map(|t| {
            let t = to_hns(Ts::unwrap(&mut self.clock, t), 90_000);
            t - to_hns(((lpcm.carry.len() + first) / group * frames) as i64, rate)
        });
        // Counted on from the samples before unless the PES time drifts off.
        let next = lpcm.next.filter(|&(base, done)| time.is_none_or(|t| (base + to_hns(done, rate) - t).abs() < HNS_PER_SEC / 50));
        let (base, done) = match (next, time) {
            (Some(next), _) => next,
            (None, Some(t)) => (t, 0),
            (None, None) => return,
        };
        let mut bytes = std::mem::take(&mut lpcm.carry);
        bytes.extend_from_slice(&payload[7..]);
        let whole = bytes.len() / group * group;
        lpcm.carry = bytes.split_off(whole);
        if whole == 0 {
            lpcm.next = Some((base, done));
            return;
        }
        let count = (whole / group * frames) as i64;
        let data = lpcm_samples(&bytes, bits, channels as usize);
        lpcm.next = Some((base, done + count));
        let pts = base + to_hns(done, rate);
        self.keys.note(id as u32, pts, at);
        queue.push_back(Packet {
            track: id as u32,
            data,
            pts,
            dts: pts,
            duration: to_hns(count, rate),
            keyframe: true,
            discontinuity: false,
        });
    }

    /// The stream of track `id`, and its track, made when first seen.
    fn stream(&mut self, id: u16, content: Content, tracks: &mut Vec<Track>) -> &mut Stream {
        if !tracks.iter().any(|t| t.id == id as u32) {
            let kind = match content {
                Content::Mpeg2Video => TrackKind::Video { codec: VideoCodec::Mpeg2, width: 0, height: 0 },
                Content::Ac3 => TrackKind::Audio { codec: AudioCodec::Ac3, sample_rate: 0, channels: 0 },
                Content::Dts => TrackKind::Audio { codec: AudioCodec::Dts, sample_rate: 0, channels: 0 },
                Content::Subtitles(codec) => TrackKind::Subtitle { codec },
                _ => TrackKind::Audio { codec: AudioCodec::Mp3, sample_rate: 0, channels: 0 },
            };
            let track = Track { id: id as u32, kind, config: Vec::new(), language: None, audio_start: None, audio_end: None };
            // Tracks in the order of their stream numbers, video first.
            let at = tracks.iter().position(|t| t.id > id as u32).unwrap_or(tracks.len());
            tracks.insert(at, track);
            self.changed = true;
        }
        self.streams.entry(id).or_insert_with(|| Stream::new(content))
    }

    /// Hands a PES payload, its times set, to the stream's packets.
    fn deliver(&mut self, id: u16, data: Vec<u8>, at: u64, tracks: &mut [Track], queue: &mut VecDeque<Packet>) {
        let stream = self.streams.get_mut(&id).unwrap();
        // MPEG audio frames run across PES packets: the bytes wait to be whole.
        let data = if stream.content == Content::Mpeg {
            match mpeg_frames(stream, data) {
                Some(data) => data,
                None => return,
            }
        } else {
            data
        };
        stream.pes = data;
        stream.pes_at = at;
        stream.started = true;
        Ts::finish(id, stream, (&mut self.clock, &mut self.changed, &mut self.keys), tracks, queue);
    }

    /// The end of the stream: what every stream still holds comes out.
    fn end(&mut self, tracks: &mut [Track], queue: &mut VecDeque<Packet>) {
        let mut ids: Vec<u16> = self.streams.keys().copied().collect();
        ids.sort_unstable();
        for id in ids {
            let stream = self.streams.get_mut(&id).unwrap();
            Ts::last_pictures(id, stream, queue);
        }
        let _ = tracks;
    }
}

/// A DVD LPCM substream being read.
#[derive(Default)]
struct Lpcm {
    /// Bytes of a sample group the last PES cut off.
    carry: Vec<u8>,
    /// The time samples are counted from, 100 ns, and how many came since.
    next: Option<(i64, i64)>,
}

/// Whole groups of big-endian DVD LPCM samples as little-endian ones: 16-bit
/// samples one after another, 20- and 24-bit ones in pairs per channel, the
/// top 16 bits of each sample of the pair first, then their low bits.
fn lpcm_samples(data: &[u8], bits: u32, channels: usize) -> Vec<u8> {
    if bits == 16 {
        return data.as_chunks::<2>().0.iter().flat_map(|&[a, b]| [b, a]).collect();
    }
    let count = 2 * channels;
    let group = count * bits as usize / 8;
    let mut out = Vec::with_capacity(data.len() / group * count * 3);
    for g in data.chunks_exact(group) {
        let (high, low) = g.split_at(count * 2);
        for i in 0..count {
            let low = if bits == 24 {
                low[i]
            } else {
                // Two 4-bit parts a byte, the first high.
                let shift = if i % 2 == 0 { 4 } else { 0 };
                ((low[i / 2] >> shift) & 0x0f) << 4
            };
            out.extend_from_slice(&[low, high[2 * i + 1], high[2 * i]]);
        }
    }
    out
}

/// The times and payload of a PES packet's body, in either syntax.
fn pes_header(body: &[u8]) -> Option<(Option<i64>, Option<i64>, &[u8])> {
    let time = |b: &[u8]| -> Option<i64> {
        let b = b.get(..5)?;
        Some(
            ((b[0] as i64 >> 1) & 7) << 30
                | (b[1] as i64) << 22
                | ((b[2] as i64) >> 1) << 15
                | (b[3] as i64) << 7
                | (b[4] as i64) >> 1,
        )
    };
    if body.first()? >> 6 == 2 {
        let flags = *body.get(1)?;
        let end = 3 + *body.get(2)? as usize;
        let pts = if flags & 0x80 != 0 { time(body.get(3..)?) } else { None };
        let dts = if flags & 0xc0 == 0xc0 { time(body.get(8..)?) } else { None };
        return Some((pts, dts, body.get(end..)?));
    }
    // MPEG-1: stuffing, a buffer size, then the times.
    let mut at = body.iter().take(16).take_while(|&&b| b == 0xff).count();
    if body.get(at)? >> 6 == 1 {
        at += 2;
    }
    let b = *body.get(at)?;
    let (pts, dts, len) = match b >> 4 {
        2 => (time(&body[at..]), None, 5),
        3 => (time(&body[at..]), time(body.get(at + 5..)?), 10),
        _ if b == 0x0f => (None, None, 1),
        _ => return None,
    };
    Some((pts, dts, body.get(at + len..)?))
}

/// The whole MPEG audio frames of what the stream carried over and `data`,
/// if any; the rest waits. The PES time goes to the first frame that
/// starts in it, so it moves back over a frame carried over.
fn mpeg_frames(stream: &mut Stream, data: Vec<u8>) -> Option<Vec<u8>> {
    let mut bytes = std::mem::take(&mut stream.carry);
    let carried = bytes.len();
    bytes.extend_from_slice(&data);
    let (mut at, mut whole, mut first) = (0, 0, None);
    while at + 4 <= bytes.len() {
        match super::elementary::mpeg_span(&bytes[at..]) {
            Some((length, ticks)) if at + length <= bytes.len() => {
                first.get_or_insert((at, ticks));
                at += length;
                whole = at;
            }
            Some(_) => break,
            None => at += 1,
        }
    }
    stream.carry = bytes.split_off(whole);
    if let Some((start, ticks)) = first
        && start < carried
    {
        stream.pts = stream.pts.map(|t| t - ticks);
    }
    (whole > 0).then_some(bytes)
}

#[cfg(test)]
mod tests {
    use super::lpcm_samples;

    #[test]
    fn lpcm_grouping() {
        assert_eq!(lpcm_samples(&[1, 2, 3, 4], 16, 2), [2, 1, 4, 3]);
        let high = [0x11, 0x12, 0x21, 0x22, 0x31, 0x32, 0x41, 0x42];
        let wide = [&high[..], &[0xa, 0xb, 0xc, 0xd]].concat();
        let want = [0xa, 0x12, 0x11, 0xb, 0x22, 0x21, 0xc, 0x32, 0x31, 0xd, 0x42, 0x41];
        assert_eq!(lpcm_samples(&wide, 24, 2), want);
        let packed = [&high[..], &[0x12, 0x34]].concat();
        let want = [0x10, 0x12, 0x11, 0x20, 0x22, 0x21, 0x30, 0x32, 0x31, 0x40, 0x42, 0x41];
        assert_eq!(lpcm_samples(&packed, 20, 2), want);
    }
}
