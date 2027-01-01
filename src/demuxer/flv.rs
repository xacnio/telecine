//! FLV files: the legacy tags (H.264, AAC, MP3, PCM) and Enhanced RTMP's
//! (v1 and v2: codecs by FourCC, multitrack, timestamp offsets in
//! nanoseconds). Opened whole, seeking goes by the tags' keyframe flags.

use std::collections::VecDeque;
use std::io::Read;

use super::{config_units, elementary, sps_size, to_hns, webm, Input, Packet, Track, TrackKind, SCAN};
use crate::codec::AudioCodec;
use crate::error::Result;
use crate::rtmp::Amf;
use crate::VideoCodec;

pub(super) fn is_flv(head: &[u8]) -> bool {
    head.len() >= 9 && head.starts_with(b"FLV") && head[3] == 1
}

const AUDIO: u8 = 8;
const VIDEO: u8 = 9;
const SCRIPT: u8 = 18;

/// Tags larger than this aren't read.
const MAX_TAG: usize = 64 << 20;

/// Enhanced RTMP's packet types for ModEx and multitrack.
const VIDEO_MOD_EX: u8 = 7;
const VIDEO_MULTITRACK: u8 = 6;
const AUDIO_MOD_EX: u8 = 7;
const AUDIO_MULTITRACK: u8 = 5;

fn be24(b: &[u8]) -> u32 {
    (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32
}

/// A signed 24-bit composition time offset.
fn si24(b: &[u8]) -> i64 {
    ((be24(b) << 8) as i32 >> 8) as i64
}

#[derive(Clone, Copy, PartialEq)]
enum Sound {
    Aac,
    Mp3,
    /// Little-endian samples of this many bytes of every channel.
    Pcm(usize),
    Opus,
    Flac,
    Ac3,
}

#[derive(Clone, Copy, PartialEq)]
enum Codec {
    Video(VideoCodec),
    Audio(Sound),
}

struct Stream {
    video: bool,
    /// The Enhanced RTMP track id, 0 for legacy tags.
    number: u8,
    /// Index in the tracks.
    track: usize,
    codec: Codec,
}

/// A tag's place, time and kind, for seeking.
#[derive(Clone, Copy)]
struct Tag {
    at: u64,
    /// Milliseconds.
    time: i64,
    video: bool,
    key: bool,
}

/// What a tag's header gives: the Enhanced RTMP packet type, or the legacy
/// codec's, and the codec's four-character code.
struct Header {
    frame_type: u8,
    packet: u8,
    fourcc: [u8; 4],
    /// Nanoseconds after the tag's time.
    nanos: i64,
}

/// Each track's part of an Enhanced RTMP message: its FourCC, track id and
/// body.
fn tracks_of(mut body: &[u8], multitrack: Option<u8>, mut fourcc: [u8; 4]) -> Vec<([u8; 4], u8, &[u8])> {
    let Some(kind) = multitrack else { return vec![(fourcc, 0, body)] };
    let mut out = Vec::new();
    while !body.is_empty() {
        // Many tracks of many codecs: each has its own FourCC.
        if kind == 2 {
            let Some(f) = body.get(..4) else { break };
            fourcc = f.try_into().unwrap();
            body = &body[4..];
        }
        let Some(&id) = body.first() else { break };
        body = &body[1..];
        if kind == 0 {
            out.push((fourcc, id, body));
            break;
        }
        let Some(size) = body.get(..3).map(|b| be24(b) as usize) else { break };
        let Some(part) = body.get(3..3 + size) else { break };
        out.push((fourcc, id, part));
        body = &body[3 + size..];
    }
    out
}

/// Reads an Enhanced RTMP header after its first byte: the ModEx
/// extensions, then multitrack's type; gives the header, the multitrack
/// kind and where the body starts.
fn ex_header(
    body: &[u8],
    frame_type: u8,
    mut packet: u8,
    mod_ex: u8,
    multitrack: u8,
) -> Option<(Header, Option<u8>, usize)> {
    let mut at = 1;
    let mut nanos = 0;
    while packet == mod_ex {
        let mut size = *body.get(at)? as usize + 1;
        at += 1;
        if size == 256 {
            size = u16::from_be_bytes(body.get(at..at + 2)?.try_into().ok()?) as usize + 1;
            at += 2;
        }
        let data = body.get(at..at + size)?;
        at += size;
        let next = *body.get(at)?;
        at += 1;
        // TimestampOffsetNano.
        if next >> 4 == 0 && data.len() >= 3 {
            nanos = be24(data) as i64;
        }
        packet = next & 15;
    }
    let mut kind = None;
    if packet == multitrack {
        let b = *body.get(at)?;
        at += 1;
        kind = Some(b >> 4);
        packet = b & 15;
    }
    let mut fourcc = [0; 4];
    if kind != Some(2) {
        fourcc = body.get(at..at + 4)?.try_into().ok()?;
        at += 4;
    }
    Some((Header { frame_type, packet, fourcc, nanos }, kind, at))
}

#[derive(Default)]
pub(super) struct Flv {
    pub changed: bool,
    pub duration: Option<i64>,
    started: bool,
    /// What the file header says it holds, and which of them came.
    has: [bool; 2],
    seen: [bool; 2],
    /// The times of the first and the latest tag of sound or picture, in ms.
    span: Option<(i64, i64)>,
    streams: Vec<Stream>,
    /// Where the first tag starts.
    data_at: u64,
    /// The picture size `onMetaData` gives, for codecs whose
    /// configuration doesn't.
    size: (u32, u32),
    /// Every tag, read when a seek first needs them.
    tags: Option<Vec<Tag>>,
}

impl Flv {
    /// Whether every kind of stream the header says came, with its format,
    /// and a second of tags was read for tracks of multitrack messages.
    pub fn ready(&self, tracks: &[Track]) -> bool {
        let complete = |t: &Track| match t.kind {
            TrackKind::Video { width, .. } => width > 0,
            TrackKind::Audio { sample_rate, .. } => sample_rate > 0,
            TrackKind::Subtitle { .. } => true,
        };
        let settled = self.span.is_some_and(|(first, last)| last - first >= 1000);
        self.started && settled && (0..2).all(|i| !self.has[i] || self.seen[i]) && tracks.iter().all(complete)
    }

    /// Reads one tag; false at the end.
    pub fn step<R: Read>(
        &mut self,
        input: &mut Input<R>,
        tracks: &mut Vec<Track>,
        queue: &mut VecDeque<Packet>,
    ) -> Result<bool> {
        if !self.started {
            let Some(head) = input.take(9)? else { return Ok(false) };
            self.has = [head[4] & 4 != 0, head[4] & 1 != 0];
            let offset = u32::from_be_bytes(head[5..9].try_into().unwrap()) as u64;
            // The first previous tag size.
            if !input.go_to(offset.max(9) + 4)? {
                return Ok(false);
            }
            self.data_at = input.position;
            self.started = true;
        }
        let Some(head) = input.take(11)? else { return Ok(false) };
        let kind = head[0] & 0x1f;
        let size = be24(&head[1..4]) as usize;
        if !matches!(kind, AUDIO | VIDEO | SCRIPT) || be24(&head[8..11]) != 0 || size > MAX_TAG {
            // Damage: on to the next byte that starts a tag.
            input.unread(&head[1..]);
            return self.resync(input);
        }
        let time = (be24(&head[4..7]) | (head[7] as u32) << 24) as i32 as i64;
        let Some(body) = input.take(size)? else { return Ok(false) };
        input.take(4)?;
        // Encrypted tags are left out.
        if head[0] & 0x20 != 0 || body.is_empty() {
            return Ok(true);
        }
        if kind != SCRIPT {
            let (first, _) = *self.span.get_or_insert((time, time));
            self.span = Some((first, time));
        }
        match kind {
            AUDIO => {
                self.seen[0] = true;
                self.audio(&body, time, tracks, queue);
            }
            VIDEO => {
                self.seen[1] = true;
                self.video(&body, time, tracks, queue);
            }
            _ => self.script(&body),
        }
        Ok(true)
    }

    /// Reads on to where a tag starts again; false if none does.
    fn resync<R: Read>(&mut self, input: &mut Input<R>) -> Result<bool> {
        let mut looked = 0u64;
        while looked < SCAN {
            let Some(head) = input.take(11)? else { return Ok(false) };
            let size = be24(&head[1..4]) as usize;
            if matches!(head[0] & 0x1f, AUDIO | VIDEO | SCRIPT) && be24(&head[8..11]) == 0 && size < MAX_TAG {
                input.unread(&head);
                return Ok(true);
            }
            input.unread(&head[1..]);
            looked += 1;
        }
        Ok(false)
    }

    /// `onMetaData`: the length and the picture size.
    fn script(&mut self, body: &[u8]) {
        let mut data = body;
        if Amf::read(&mut data) != Some(Amf::str("onMetaData")) {
            return;
        }
        let Some(Amf::Map(props) | Amf::Object(props)) = Amf::read(&mut data) else { return };
        let number = |name: &str| props.iter().find(|(n, _)| n == name).and_then(|(_, v)| match v {
            Amf::Number(n) if n.is_finite() && *n > 0. => Some(*n),
            _ => None,
        });
        if let Some(seconds) = number("duration") {
            self.duration = Some((seconds * 1e7).round() as i64);
        }
        if let (Some(w), Some(h)) = (number("width"), number("height")) {
            self.size = (w as u32, h as u32);
        }
    }

    /// The stream of `video` track `number`, made or remade for `codec`.
    fn stream(&mut self, video: bool, number: u8, codec: Codec, tracks: &mut Vec<Track>) -> usize {
        if let Some(s) = self.streams.iter().position(|s| s.video == video && s.number == number) {
            if self.streams[s].codec != codec {
                self.streams[s].codec = codec;
                let t = self.streams[s].track;
                tracks[t].kind = Self::kind(codec, self.size);
                tracks[t].config.clear();
                self.changed = true;
            }
            return s;
        }
        let id = tracks.len() as u32 + 1;
        let kind = Self::kind(codec, self.size);
        tracks.push(Track { id, kind, config: Vec::new(), language: None, audio_start: None, audio_end: None });
        self.streams.push(Stream { video, number, track: tracks.len() - 1, codec });
        self.changed = true;
        self.streams.len() - 1
    }

    fn kind(codec: Codec, (width, height): (u32, u32)) -> TrackKind {
        match codec {
            Codec::Video(codec) => TrackKind::Video { codec, width, height },
            Codec::Audio(sound) => {
                let codec = match sound {
                    Sound::Aac => AudioCodec::Aac,
                    Sound::Mp3 => AudioCodec::Mp3,
                    Sound::Pcm(_) => AudioCodec::Pcm,
                    Sound::Opus => AudioCodec::Opus,
                    Sound::Flac => AudioCodec::Flac,
                    Sound::Ac3 => AudioCodec::Ac3,
                };
                TrackKind::Audio { codec, sample_rate: 0, channels: 0 }
            }
        }
    }

    fn video(&mut self, body: &[u8], time: i64, tracks: &mut Vec<Track>, queue: &mut VecDeque<Packet>) {
        let b = body[0];
        if b & 0x80 == 0 {
            // Legacy: AVC, and HEVC as codec 12 some servers use.
            let codec = match b & 15 {
                7 => VideoCodec::H264,
                12 => VideoCodec::Hevc,
                _ => return,
            };
            if b >> 4 == 5 || body.len() < 5 {
                return;
            }
            let fourcc = if codec == VideoCodec::H264 { *b"avc1" } else { *b"hvc1" };
            let header = Header { frame_type: b >> 4, packet: body[1], fourcc, nanos: 0 };
            self.video_track(&header, 0, (si24(&body[2..5]), &body[5..]), time, tracks, queue);
            return;
        }
        let Some((header, multitrack, at)) = ex_header(body, b >> 4 & 7, b & 15, VIDEO_MOD_EX, VIDEO_MULTITRACK) else {
            return;
        };
        // Commands carry no picture.
        if header.frame_type == 5 && header.packet != 4 {
            return;
        }
        for (fourcc, number, part) in tracks_of(&body[at..], multitrack, header.fourcc) {
            let header = Header { fourcc, ..header };
            // Coded frames give an offset only for these codecs; CodedFramesX none.
            let frame = match (header.packet, &fourcc) {
                (1, b"avc1" | b"hvc1" | b"vvc1") if part.len() >= 3 => (si24(part), &part[3..]),
                _ => (0, part),
            };
            self.video_track(&header, number, frame, time, tracks, queue);
        }
    }

    /// A video track's packet, for coded frames with its composition offset
    /// in milliseconds.
    fn video_track(
        &mut self,
        h: &Header,
        number: u8,
        (offset, body): (i64, &[u8]),
        time: i64,
        tracks: &mut Vec<Track>,
        queue: &mut VecDeque<Packet>,
    ) {
        let codec = match &h.fourcc {
            b"avc1" => VideoCodec::H264,
            b"hvc1" => VideoCodec::Hevc,
            b"av01" => VideoCodec::Av1,
            b"vp09" => VideoCodec::Vp9,
            b"vp08" => VideoCodec::Vp8,
            // What this crate's stream writer sends for these.
            b"mp2v" => VideoCodec::Mpeg2,
            b"apcn" => VideoCodec::ProRes,
            _ => return,
        };
        let s = self.stream(true, number, Codec::Video(codec), tracks);
        let track = &mut tracks[self.streams[s].track];
        match h.packet {
            // SequenceStart.
            0 => {
                let config = match codec {
                    VideoCodec::Vp8 | VideoCodec::Vp9 => Vec::new(),
                    VideoCodec::Mpeg2 => crate::mpeg2::sequence_headers(body).unwrap_or_default(),
                    VideoCodec::ProRes => b"apcn".to_vec(),
                    _ => body.to_vec(),
                };
                let size = config_units(codec, &config).iter().find_map(|nal| sps_size(codec, nal));
                if let (Some(size), TrackKind::Video { width, height, .. }) = (size, &mut track.kind) {
                    (*width, *height) = size;
                }
                if track.config != config || size.is_some() {
                    track.config = config;
                    self.changed = true;
                }
            }
            1 | 3 if !body.is_empty() => {
                let data = body.to_vec();
                let key = matches!(h.frame_type, 1 | 4);
                let size = match codec {
                    VideoCodec::Vp8 if key => crate::webp::vp8::frame_size(&data).map(|(w, h)| (w as u32, h as u32)),
                    VideoCodec::Vp9 if key => crate::vp9::keyframe_size(&data),
                    _ => None,
                };
                if let (Some(size), TrackKind::Video { width, height, .. }) = (size, &mut track.kind)
                    && size != (*width, *height)
                {
                    (*width, *height) = size;
                    self.changed = true;
                }
                let dts = time * 10_000 + h.nanos / 100;
                let pts = dts + offset * 10_000;
                let track = track.id;
                queue.push_back(Packet { track, data, pts, dts, duration: 0, keyframe: key, discontinuity: false });
            }
            _ => {}
        }
    }

    fn audio(&mut self, body: &[u8], time: i64, tracks: &mut Vec<Track>, queue: &mut VecDeque<Packet>) {
        let b = body[0];
        if b >> 4 != 9 {
            let bytes = if b & 2 != 0 { 2 } else { 1 };
            let channels = (b & 1) as usize + 1;
            let (sound, packet, data) = match b >> 4 {
                10 if body.len() >= 2 => (Sound::Aac, body[1], &body[2..]),
                2 | 14 => (Sound::Mp3, 1, &body[1..]),
                // Platform endian, taken as little endian as every platform it
                // was written on was.
                0 | 3 => (Sound::Pcm(bytes * channels), 1, &body[1..]),
                _ => return,
            };
            let header = Header { frame_type: 0, packet, fourcc: [0; 4], nanos: 0 };
            let s = self.stream(false, 0, Codec::Audio(sound), tracks);
            let kind = &mut tracks[self.streams[s].track].kind;
            if let (Sound::Pcm(_), TrackKind::Audio { sample_rate, channels: count, .. }) = (sound, kind)
                && *sample_rate == 0
            {
                *sample_rate = [5512, 11025, 22050, 44100][(b >> 2 & 3) as usize];
                *count = channels as u16;
                tracks[self.streams[s].track].config = super::pcm_config(bytes as u32 * 8, false);
                self.changed = true;
            }
            self.audio_track(s, &header, data, time, tracks, queue);
            return;
        }
        let Some((header, multitrack, at)) = ex_header(body, 0, b & 15, AUDIO_MOD_EX, AUDIO_MULTITRACK) else { return };
        for (fourcc, number, part) in tracks_of(&body[at..], multitrack, header.fourcc) {
            let sound = match &fourcc {
                b"mp4a" => Sound::Aac,
                b".mp3" => Sound::Mp3,
                b"Opus" => Sound::Opus,
                b"fLaC" => Sound::Flac,
                b"ac-3" | b"ec-3" => Sound::Ac3,
                _ => continue,
            };
            let s = self.stream(false, number, Codec::Audio(sound), tracks);
            self.audio_track(s, &Header { fourcc, ..header }, part, time, tracks, queue);
        }
    }

    fn audio_track(
        &mut self,
        s: usize,
        h: &Header,
        data: &[u8],
        time: i64,
        tracks: &mut [Track],
        queue: &mut VecDeque<Packet>,
    ) {
        let Codec::Audio(sound) = self.streams[s].codec else { return };
        let track = &mut tracks[self.streams[s].track];
        if h.packet == 0 {
            // SequenceStart: the codec's configuration.
            let (config, format) = match sound {
                Sound::Aac => (data.to_vec(), crate::aac::AacDecoder::new(data).ok().map(|d| d.format())),
                Sound::Opus => {
                    // Without one, a single stream of one or two channels.
                    let mut head = data.to_vec();
                    if head.len() < 19 || !head.starts_with(b"OpusHead") {
                        head = b"OpusHead\x01\x02\0\0\x80\xbb\0\0\0\0\0".to_vec();
                    }
                    let channels = head[9] as u16;
                    (head, Some((48_000, channels)))
                }
                Sound::Flac => {
                    let rest = data.strip_prefix(b"fLaC").unwrap_or(data);
                    // The STREAMINFO block, after its block header.
                    let header = rest.len() >= 38 && rest[0] & 0x7f == 0 && be24(&rest[1..4]) == 34;
                    let info = if header { &rest[4..38] } else { rest };
                    let info = info.get(..34).unwrap_or_default();
                    (info.to_vec(), crate::flac::StreamInfo::parse(info).map(|i| (i.rate, i.channels)))
                }
                _ => return,
            };
            if let (Some((rate, count)), TrackKind::Audio { sample_rate, channels, .. }) = (format, &mut track.kind) {
                (*sample_rate, *channels) = (rate, count);
            }
            track.config = config;
            self.changed = true;
            return;
        }
        if h.packet != 1 || data.is_empty() {
            return;
        }
        let TrackKind::Audio { codec, sample_rate, channels } = &mut track.kind else { return };
        // The format from the frames, for codecs that carry it there.
        let mut duration = 0;
        match sound {
            Sound::Aac | Sound::Opus | Sound::Flac if track.config.is_empty() => return,
            Sound::Aac => {
                let samples = if crate::aac::sbr_config(&track.config) { 2048 } else { 1024 };
                duration = to_hns(samples, *sample_rate);
            }
            Sound::Opus => duration = webm::opus_length(data).unwrap_or(0),
            Sound::Flac => duration = crate::flac::header(data).map_or(0, |f| to_hns(f.block as i64, *sample_rate)),
            Sound::Pcm(bytes) => duration = to_hns((data.len() / bytes) as i64, *sample_rate),
            Sound::Mp3 => {
                let mut at = 0;
                while let Some(frame) = data.get(at..).and_then(elementary::mpeg) {
                    if (frame.rate, frame.channels) != (*sample_rate, *channels) {
                        (*sample_rate, *channels) = (frame.rate, frame.channels);
                        self.changed = true;
                    }
                    duration += to_hns(frame.samples, frame.rate);
                    at += frame.length;
                }
            }
            Sound::Ac3 => {
                if let Some(header) = crate::ac3::Header::parse(data) {
                    let count = crate::ac3::stream_format(data).map_or(*channels, |f| f.1);
                    let kind = if header.eac3 { AudioCodec::Eac3 } else { AudioCodec::Ac3 };
                    if (kind, header.rate, count) != (*codec, *sample_rate, *channels) {
                        (*codec, *sample_rate, *channels) = (kind, header.rate, count);
                        self.changed = true;
                    }
                    duration = to_hns(256 * header.blocks as i64, header.rate);
                }
            }
        }
        let pts = time * 10_000 + h.nanos / 100;
        let (track, data) = (track.id, data.to_vec());
        queue.push_back(Packet { track, data, pts, dts: pts, duration, keyframe: true, discontinuity: false });
    }

    /// The length of a file opened whole that doesn't state it: the time of
    /// its last tag, found through the last tag's size at the end.
    pub fn measure<R: Read>(&mut self, input: &mut Input<R>) -> Result<()> {
        let (Some(length), true) = (input.length, input.seek.is_some()) else { return Ok(()) };
        if self.duration.is_some() || length < self.data_at + 15 {
            return Ok(());
        }
        let back = input.position;
        input.go_to(length - 4)?;
        if let Some(last) = input.take(4)? {
            let size = u32::from_be_bytes(last.try_into().unwrap()) as u64;
            if size >= 11 && size + 4 <= length - self.data_at {
                input.go_to(length - 4 - size)?;
                if let Some(head) = input.take(11)?
                    && matches!(head[0] & 0x1f, AUDIO | VIDEO)
                {
                    let time = (be24(&head[4..7]) | (head[7] as u32) << 24) as i32 as i64;
                    self.duration = Some(time * 10_000).filter(|&d| d > 0);
                }
            }
        }
        input.go_to(back)?;
        Ok(())
    }

    /// Every tag's place, time and kind, read from the tags' headers.
    fn read_tags<R: Read>(&self, input: &mut Input<R>, length: u64) -> Result<Vec<Tag>> {
        let mut tags = Vec::new();
        let mut at = self.data_at;
        while at + 11 < length {
            input.go_to(at)?;
            let Some(head) = input.take(12)? else { break };
            let kind = head[0] & 0x1f;
            if !matches!(kind, AUDIO | VIDEO | SCRIPT) || be24(&head[8..11]) != 0 {
                break;
            }
            let time = (be24(&head[4..7]) | (head[7] as u32) << 24) as i32 as i64;
            // Legacy or Enhanced RTMP, a keyframe's frame type is 1.
            let b = head[11];
            let key = kind == VIDEO && if b & 0x80 == 0 { b >> 4 == 1 } else { b >> 4 & 7 == 1 };
            tags.push(Tag { at, time, video: kind == VIDEO, key });
            at += 11 + be24(&head[1..4]) as u64 + 4;
        }
        Ok(tags)
    }

    /// Goes to the last video keyframe at or before `time`, from a little
    /// before it for the sound, and gives its time and track.
    pub fn seek<R: Read>(&mut self, input: &mut Input<R>, time: i64, tracks: &[Track]) -> Result<Option<(i64, u32)>> {
        let (Some(length), true) = (input.length, input.seek.is_some() && self.started) else { return Ok(None) };
        if self.tags.is_none() {
            self.tags = Some(self.read_tags(input, length)?);
        }
        let tags = self.tags.as_ref().unwrap();
        let video = tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. }));
        let Some(track) = video.or(tracks.first()).map(|t| t.id) else { return Ok(None) };
        let ms = time.div_euclid(10_000);
        let wanted = |t: &&Tag| if video.is_some() { t.key } else { !t.video };
        let before = tags.iter().filter(wanted).take_while(|t| t.time <= ms).last();
        let Some(key) = before.or_else(|| tags.iter().find(wanted)) else { return Ok(None) };
        // Tags of the half second before it, for sound muxed after the picture.
        let i = tags.iter().position(|t| t.at == key.at).unwrap();
        let first = tags[..i].iter().rposition(|t| t.time < key.time - 500).map_or(0, |p| p + 1);
        input.go_to(tags[first].at)?;
        Ok(Some((key.time * 10_000, track)))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::super::Format;
    use super::*;
    use crate::Demuxer;

    /// H.264 with B-frames and AAC.
    const H264_AAC: &[u8] = include_bytes!("testdata/h264_aac.flv");
    /// Enhanced RTMP: HEVC, FLAC, and Opus as track 1 of a multitrack
    /// message.
    const HEVC_FLAC_OPUS: &[u8] = include_bytes!("testdata/hevc_flac_opus.flv");

    fn packets(demuxer: &mut Demuxer<impl Read>) -> Vec<Packet> {
        std::iter::from_fn(|| demuxer.read().unwrap()).collect()
    }

    fn track_of(demuxer: &Demuxer<impl Read>, wanted: impl Fn(&TrackKind) -> bool) -> u32 {
        demuxer.tracks().iter().find(|t| wanted(&t.kind)).unwrap().id
    }

    #[test]
    fn reads_classic_tags() {
        let mut demuxer = Demuxer::open(Cursor::new(H264_AAC)).unwrap();
        assert!(matches!(demuxer.format, Format::Flv(_)));
        let tracks = demuxer.tracks().to_vec();
        assert_eq!(tracks.len(), 2);
        let video = track_of(&demuxer, |k| *k == TrackKind::Video { codec: VideoCodec::H264, width: 64, height: 48 });
        let audio = track_of(&demuxer, |k| matches!(k, TrackKind::Audio { codec: AudioCodec::Aac, channels: 1, .. }));
        let all = packets(&mut demuxer);
        let pictures: Vec<&Packet> = all.iter().filter(|p| p.track == video).collect();
        let sound: Vec<&Packet> = all.iter().filter(|p| p.track == audio).collect();
        assert_eq!((pictures.len(), sound.len()), (50, 88));
        // The composition offset puts the first picture after its decoding.
        assert_eq!((pictures[0].dts, pictures[0].pts), (0, 800_000));
        assert!(pictures[0].keyframe && pictures.iter().all(|p| p.pts >= p.dts));
        assert!(pictures.windows(2).all(|w| w[0].dts < w[1].dts));
        assert!(sound.iter().all(|p| p.duration > 0 && p.pts == p.dts));
        assert!(demuxer.duration().is_some_and(|d| (19_000_000..21_000_000).contains(&d)));
    }

    #[test]
    fn reads_enhanced_tags() {
        let mut demuxer = Demuxer::open(Cursor::new(HEVC_FLAC_OPUS)).unwrap();
        let audio = |codec, sample_rate| TrackKind::Audio { codec, sample_rate, channels: 1 };
        let video = track_of(&demuxer, |k| *k == TrackKind::Video { codec: VideoCodec::Hevc, width: 64, height: 48 });
        let flac = track_of(&demuxer, |k| *k == audio(AudioCodec::Flac, 44100));
        let opus = track_of(&demuxer, |k| *k == audio(AudioCodec::Opus, 48000));
        let all = packets(&mut demuxer);
        let count = |track| all.iter().filter(|p| p.track == track).count();
        assert_eq!((count(video), count(flac), count(opus)), (50, 87, 101));
        let tracks = demuxer.tracks();
        assert_eq!(tracks.iter().find(|t| t.id == flac).unwrap().config.len(), 34);
        assert!(tracks.iter().find(|t| t.id == opus).unwrap().config.starts_with(b"OpusHead"));
        assert!(all.iter().filter(|p| p.track == opus).all(|p| p.duration == 200_000));
    }

    #[test]
    fn reads_as_a_stream() {
        let whole = packets(&mut Demuxer::open(Cursor::new(HEVC_FLAC_OPUS)).unwrap());
        let mut demuxer = Demuxer::new(HEVC_FLAC_OPUS).unwrap();
        let streamed = packets(&mut demuxer);
        assert_eq!(streamed.len(), whole.len());
        let same = |a: &Packet, b: &Packet| (a.track, a.pts, a.dts, &a.data) == (b.track, b.pts, b.dts, &b.data);
        assert!(streamed.iter().zip(&whole).all(|(a, b)| same(a, b)));
    }

    #[test]
    fn seeks_to_keyframes() {
        for file in [H264_AAC, HEVC_FLAC_OPUS] {
            let whole = packets(&mut Demuxer::open(Cursor::new(file)).unwrap());
            let mut demuxer = Demuxer::open(Cursor::new(file)).unwrap();
            let video = track_of(&demuxer, |k| matches!(k, TrackKind::Video { .. }));
            let keys: Vec<i64> = whole.iter().filter(|p| p.track == video && p.keyframe).map(|p| p.pts).collect();
            assert!(keys.len() > 1);
            for target in [15_000_000, 2_000_000, 0, 11_000_000] {
                let at = demuxer.seek(target).unwrap();
                assert_eq!(at, keys.iter().copied().filter(|&k| k <= target).max().unwrap_or(keys[0]));
                let after = packets(&mut demuxer);
                let first = after.iter().find(|p| p.track == video).unwrap();
                assert!(first.keyframe && first.pts == at);
                for t in demuxer.tracks().iter().filter(|t| t.id != video) {
                    let sound = after.iter().find(|p| p.track == t.id).unwrap();
                    assert!(sound.pts <= at.max(sound.duration), "{} {at}", sound.pts);
                }
            }
        }
    }

    fn tag(kind: u8, time: u32, body: &[u8]) -> Vec<u8> {
        let mut out = vec![kind];
        out.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
        out.extend_from_slice(&time.to_be_bytes()[1..]);
        out.extend_from_slice(&[(time >> 24) as u8, 0, 0, 0]);
        out.extend_from_slice(body);
        out.extend_from_slice(&(11 + body.len() as u32).to_be_bytes());
        out
    }

    #[test]
    fn reads_mod_ex_and_many_tracks() {
        let mut file = b"FLV\x01\x05\0\0\0\x09\0\0\0\0".to_vec();
        // Two VP9 tracks in one message, with a 0.5 ms offset in nanoseconds.
        let mut video = vec![0x80 | 2 << 4 | VIDEO_MOD_EX, 2, 0x07, 0xa1, 0x20, VIDEO_MULTITRACK, 1 << 4 | 1];
        video.extend_from_slice(b"vp09");
        for (id, data) in [(0u8, &[1u8, 2, 3][..]), (3, &[4, 5])] {
            video.push(id);
            video.extend_from_slice(&(data.len() as u32).to_be_bytes()[1..]);
            video.extend_from_slice(data);
        }
        // Two Opus tracks of their own codec each, with no sequence start
        // before the second: one stream of 20 ms.
        let mut audio = vec![9 << 4 | AUDIO_MULTITRACK, 2 << 4];
        for id in [0u8, 1] {
            audio.extend_from_slice(b"Opus");
            audio.extend_from_slice(&[id, 0, 0, 0]);
        }
        let mut frames = vec![9 << 4 | AUDIO_MULTITRACK, 2 << 4 | 1];
        for id in [0u8, 1] {
            frames.extend_from_slice(b"Opus");
            frames.extend_from_slice(&[id, 0, 0, 1, 0xf8]);
        }
        for t in [tag(VIDEO, 40, &video), tag(AUDIO, 0, &audio), tag(AUDIO, 20, &frames)] {
            file.extend(t);
        }
        let mut demuxer = Demuxer::new(Cursor::new(file)).unwrap();
        let all = packets(&mut demuxer);
        let kinds: Vec<&TrackKind> = demuxer.tracks().iter().map(|t| &t.kind).collect();
        assert_eq!(kinds.len(), 4);
        assert!(matches!(kinds[0], TrackKind::Video { codec: VideoCodec::Vp9, .. }));
        assert!(matches!(kinds[1], TrackKind::Video { codec: VideoCodec::Vp9, .. }));
        assert_eq!(kinds[2], &TrackKind::Audio { codec: AudioCodec::Opus, sample_rate: 48000, channels: 2 });
        let got: Vec<(u32, i64, usize)> = all.iter().map(|p| (p.track, p.pts, p.data.len())).collect();
        assert_eq!(got, [(1, 405_000, 3), (2, 405_000, 2), (3, 200_000, 1), (4, 200_000, 1)]);
        assert!(all[2].duration == 200_000 && !all[0].keyframe);
    }
}
