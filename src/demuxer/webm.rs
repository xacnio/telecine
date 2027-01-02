//! WebM and Matroska as they arrive: the segment is walked element by element,
//! so unknown sizes (live streams) and files cut short read as far as they go.

use std::collections::{HashMap, VecDeque};
use std::io::Read;

use super::{Input, Keys, Packet, Track, TrackKind};
use crate::codec::AudioCodec;
use crate::subtitle::SubtitleCodec;
use crate::error::Result;
use crate::{vp9, VideoCodec};

const SEGMENT: u32 = 0x1853_8067;
const CLUSTER: u32 = 0x1F43_B675;
const INFO: u32 = 0x1549_A966;
const TRACKS: u32 = 0x1654_AE6B;
const TIMECODE_SCALE: u32 = 0x2A_D7B1;
const DURATION: u32 = 0x4489;
const TITLE: u32 = 0x7BA9;
const TAGS: u32 = 0x1254_C367;
const ATTACHMENTS: u32 = 0x1941_A469;
const ATTACHED_FILE: u32 = 0x61A7;
const TAG: u32 = 0x7373;
const TARGETS: u32 = 0x63C0;
const TARGET_TYPE_VALUE: u32 = 0x68CA;
const SIMPLE_TAG: u32 = 0x67C8;
const TAG_NAME: u32 = 0x45A3;
const TAG_STRING: u32 = 0x4487;
const CLUSTER_TIME: u32 = 0xE7;
const SIMPLE_BLOCK: u32 = 0xA3;
const BLOCK_GROUP: u32 = 0xA0;
const BLOCK: u32 = 0xA1;
const BLOCK_DURATION: u32 = 0x9B;
const REFERENCE_BLOCK: u32 = 0xFB;
const DISCARD_PADDING: u32 = 0x75A2;
const TRACK_ENTRY: u32 = 0xAE;
const TRACK_NUMBER: u32 = 0xD7;
const CODEC_ID: u32 = 0x86;
const CODEC_PRIVATE: u32 = 0x63A2;
const LANGUAGE: u32 = 0x22_B59C;
const DEFAULT_DURATION: u32 = 0x23_E383;
const CODEC_DELAY: u32 = 0x56AA;
const VIDEO: u32 = 0xE0;
const PIXEL_WIDTH: u32 = 0xB0;
const PIXEL_HEIGHT: u32 = 0xBA;
const FIELD_ORDER: u32 = 0x9D;
const AUDIO: u32 = 0xE1;
const SAMPLING_FREQUENCY: u32 = 0xB5;
const OUTPUT_SAMPLING_FREQUENCY: u32 = 0x78B5;
const CHANNELS: u32 = 0x9F;
const BIT_DEPTH: u32 = 0x6264;

/// Larger elements than this aren't held in memory: they're skipped.
const MAX_ELEMENT: u64 = 64 << 20;

/// The picture size a VP8 or VP9 keyframe gives.
fn keyframe_size(codec: VideoCodec, frame: &[u8]) -> Option<(u32, u32)> {
    match codec {
        VideoCodec::Vp8 => crate::webp::vp8::frame_size(frame).map(|(w, h)| (w as u32, h as u32)),
        _ => vp9::keyframe_size(frame),
    }
}

struct MkvTrack {
    /// In nanoseconds, 0 when the file doesn't say.
    default_duration: u64,
    /// WebM's WebVTT: each block's cue identifier and settings lines go
    /// before its text, and are left out.
    vtt_lines: bool,
    /// VP8 or VP9 waiting for a keyframe to learn the size.
    size_later: Option<VideoCodec>,
    sample_rate: u32,
    audio: Option<AudioCodec>,
    /// What the decoder leaves out itself, in 100 ns units: Opus's codec
    /// delay, Layer III's 529 samples. Vorbis's codec delay is the first
    /// block's, which gives no sound: its packets are moved back by it.
    decoder_delay: i64,
    /// 100 ns every packet is moved back by: Vorbis's codec delay, that of
    /// MP3 less the decoder's 529 samples, and that of codecs whose decoders
    /// know of no priming (AAC, AC-3). Their sound then starts at 0.
    shift: i64,
    /// Where the next audio frame starts, counted from the frames before,
    /// which block times round.
    flow: Option<i64>,
    /// Vorbis: its headers and the last block size, which its frames' lengths need.
    vorbis: Option<(Box<crate::vorbis::Setup>, Option<usize>)>,
    /// PCM: bytes a sample of every channel takes.
    pcm_bytes: usize,
}

impl MkvTrack {
    /// How long an audio frame plays, in 100 ns units, when its codec says.
    fn length(&mut self, codec: AudioCodec, frame: &[u8]) -> Option<i64> {
        if self.pcm_bytes > 0 && self.sample_rate > 0 {
            return Some((frame.len() / self.pcm_bytes) as i64 * 10_000_000 / self.sample_rate as i64);
        }
        let Some((setup, last)) = &mut self.vorbis else { return audio_length(codec, frame, self.sample_rate) };
        let block = setup.block_of(frame)?;
        let samples = last.map_or(0, |last| last / 4 + block / 4);
        *last = Some(block);
        (self.sample_rate > 0).then(|| samples as i64 * 10_000_000 / self.sample_rate as i64)
    }
}

#[derive(Default)]
pub(super) struct Mkv {
    pub seen_tracks: bool,
    pub changed: bool,
    /// Nanoseconds per timecode tick.
    scale: u64,
    /// In timecode ticks.
    length: Option<f64>,
    cluster_time: i64,
    /// Where the cluster being read starts.
    cluster_at: u64,
    tracks: HashMap<u32, MkvTrack>,
    pub keys: Keys,
    /// A cluster was reached.
    pub in_cluster: bool,
    /// The file's title and its tags for the whole file.
    pub metadata: Vec<(String, String)>,
    /// The attached cover picture.
    pub cover: Option<Vec<u8>>,
}

/// An EBML number read from the stream, with whether all its value bits are
/// set (an unknown size).
fn read_vint<R: Read>(input: &mut Input<R>, size: bool) -> Result<Option<(u64, bool)>> {
    let Some(first) = input.take(1)? else { return Ok(None) };
    let first = first[0];
    if first == 0 {
        // Not a number: the caller skips the byte.
        return Ok(Some((0, true)));
    }
    let len = first.leading_zeros() as usize + 1;
    let Some(rest) = input.take(len - 1)? else { return Ok(None) };
    let mut value = if size { first as u64 & (0xff >> len) } else { first as u64 };
    for b in rest {
        value = value << 8 | b as u64;
    }
    let all_ones = size && value == (1u64 << (7 * len)) - 1;
    Ok(Some((value, all_ones)))
}

/// An element in memory: its id, body and what follows it.
fn element(data: &[u8]) -> Option<(u32, &[u8], &[u8])> {
    let (id, n) = vint(data, false)?;
    let (size, m) = vint(&data[n..], true)?;
    let body = data.get(n + m..)?;
    let size = (size as usize).min(body.len());
    Some((id as u32, &body[..size], &body[size..]))
}

fn vint(data: &[u8], size: bool) -> Option<(u64, usize)> {
    let first = *data.first()?;
    if first == 0 {
        return None;
    }
    let len = first.leading_zeros() as usize + 1;
    let bytes = data.get(..len)?;
    let mut value = if size { first as u64 & (0xff >> len) } else { first as u64 };
    for &b in &bytes[1..] {
        value = value << 8 | b as u64;
    }
    Some((value, len))
}

fn uint(body: &[u8]) -> u64 {
    body.iter().take(8).fold(0, |n, &b| n << 8 | b as u64)
}

fn sint(body: &[u8]) -> i64 {
    let bits = body.len().min(8) as u32 * 8;
    if bits == 0 {
        return 0;
    }
    ((uint(body) << (64 - bits)) as i64) >> (64 - bits)
}

fn float(body: &[u8]) -> f64 {
    match body.len() {
        4 => f32::from_be_bytes(body.try_into().unwrap()) as f64,
        8 => f64::from_be_bytes(body.try_into().unwrap()),
        _ => 0.,
    }
}

/// Calls `each` for every child element of `body`.
fn children<'a>(mut body: &'a [u8], mut each: impl FnMut(u32, &'a [u8])) {
    while let Some((id, inner, rest)) = element(body) {
        each(id, inner);
        body = rest;
    }
}

impl Mkv {
    /// What the segment's info says it lasts, in 100 ns units.
    pub fn duration(&self) -> Option<i64> {
        let scale = if self.scale == 0 { 1_000_000 } else { self.scale };
        self.length.map(|ticks| (ticks * scale as f64 / 100.).round() as i64)
    }

    /// Goes on from the next cluster at or after where `input` is, looking
    /// as far as `limit` bytes; false if there's none.
    pub fn resync<R: Read>(&mut self, input: &mut Input<R>, limit: u64) -> Result<bool> {
        self.cluster_time = 0;
        for track in self.tracks.values_mut() {
            if let Some((_, last)) = &mut track.vorbis {
                *last = None;
            }
        }
        input.find(&CLUSTER.to_be_bytes(), limit)
    }

    /// Reads one element, going into the segment and its clusters; false
    /// at the end.
    pub fn step<R: Read>(&mut self, input: &mut Input<R>, tracks: &mut Vec<Track>, queue: &mut VecDeque<Packet>) -> Result<bool> {
        let at = input.position;
        let Some((id, _)) = read_vint(input, false)? else { return Ok(false) };
        if id == 0 || id > u32::MAX as u64 {
            // Damage: read on until something parses.
            return Ok(true);
        }
        let Some((size, unknown)) = read_vint(input, true)? else { return Ok(false) };
        let id = id as u32;
        // The segment and clusters are walked into, whatever their size says.
        if id == CLUSTER {
            self.cluster_at = at;
            self.in_cluster = true;
        }
        if id == SEGMENT || id == CLUSTER {
            return Ok(true);
        }
        if unknown {
            // Nothing else is read with an unknown size; its children come next.
            return Ok(true);
        }
        let wanted = matches!(id, INFO | TRACKS | TAGS | ATTACHMENTS | CLUSTER_TIME | SIMPLE_BLOCK | BLOCK_GROUP);
        if !wanted || size > MAX_ELEMENT {
            let mut left = size;
            while left > 0 {
                let step = left.min(1 << 20);
                if input.take(step as usize)?.is_none() {
                    return Ok(false);
                }
                left -= step;
            }
            return Ok(true);
        }
        let Some(body) = input.take(size as usize)? else { return Ok(false) };
        match id {
            INFO => children(&body, |id, b| match id {
                TIMECODE_SCALE => self.scale = uint(b),
                DURATION => self.length = Some(float(b)).filter(|d| d.is_finite() && *d > 0.),
                TITLE => crate::metadata::set(&mut self.metadata, "title", &String::from_utf8_lossy(b)),
                _ => {}
            }),
            TAGS => self.tags(&body),
            ATTACHMENTS => self.attachments(&body),
            TRACKS => self.tracks(&body, tracks),
            CLUSTER_TIME => self.cluster_time = uint(&body) as i64,
            SIMPLE_BLOCK => self.block(&body, None, None, 0, tracks, queue),
            BLOCK_GROUP => {
                let (mut block, mut duration, mut referenced, mut discard) = (None, None, false, 0);
                children(&body, |id, b| match id {
                    BLOCK => block = Some(b),
                    BLOCK_DURATION => duration = Some(uint(b)),
                    REFERENCE_BLOCK => referenced = true,
                    DISCARD_PADDING => discard = sint(b),
                    _ => {}
                });
                if let Some(block) = block {
                    self.block(block, Some(!referenced), duration, discard, tracks, queue);
                }
            }
            _ => {}
        }
        Ok(true)
    }

    /// The cover among the attached files: the picture named `cover`, else
    /// the first picture.
    fn attachments(&mut self, body: &[u8]) {
        let mut first = None;
        children(body, |id, file| {
            if id != ATTACHED_FILE {
                return;
            }
            let (mut name, mut mime, mut data) = ("", "", None);
            children(file, |id, b| match id {
                0x466E => name = std::str::from_utf8(b).unwrap_or(""),
                0x4660 => mime = std::str::from_utf8(b).unwrap_or(""),
                0x465C => data = Some(b),
                _ => {}
            });
            let Some(data) = data.filter(|_| mime.starts_with("image/")) else { return };
            if name.to_ascii_lowercase().starts_with("cover") && self.cover.is_none() {
                self.cover = Some(data.to_vec());
            }
            first.get_or_insert(data);
        });
        if self.cover.is_none() {
            self.cover = first.map(<[u8]>::to_vec);
        }
    }

    /// The simple tags of the `Tags` whose target is the whole file, as
    /// lowercase keys; tags of tracks, chapters or editions are left out.
    fn tags(&mut self, body: &[u8]) {
        children(body, |id, tag| {
            if id != TAG {
                return;
            }
            let mut whole = true;
            let mut found = Vec::new();
            children(tag, |id, b| match id {
                TARGETS => children(b, |id, b| match id {
                    TARGET_TYPE_VALUE => whole &= uint(b) >= 50,
                    // Tags of a track, edition, chapter or attachment: 0 is all of them.
                    0x63C5 | 0x63C9 | 0x63C4 | 0x63C6 => whole &= uint(b) == 0,
                    _ => {}
                }),
                SIMPLE_TAG => {
                    let (mut name, mut value) = (None, None);
                    children(b, |id, b| match id {
                        TAG_NAME => name = Some(String::from_utf8_lossy(b).into_owned()),
                        TAG_STRING => value = Some(String::from_utf8_lossy(b).trim_end_matches('\0').to_string()),
                        _ => {}
                    });
                    if let (Some(name), Some(value)) = (name, value) {
                        found.push((name, value));
                    }
                }
                _ => {}
            });
            if whole {
                for (name, value) in found {
                    if !self.metadata.iter().any(|(k, _)| *k == crate::metadata::key(&name)) {
                        crate::metadata::set(&mut self.metadata, &name, &value);
                    }
                }
            }
        });
    }

    fn tracks(&mut self, body: &[u8], tracks: &mut Vec<Track>) {
        tracks.clear();
        self.tracks.clear();
        children(body, |id, entry| {
            if id != TRACK_ENTRY {
                return;
            }
            let (mut number, mut codec, mut config, mut language) = (0u32, "", Vec::new(), None);
            let (mut width, mut height, mut rate, mut channels, mut default_duration) = (0u32, 0u32, 0f64, 1u16, 0u64);
            let mut output_rate = 0f64;
            let (mut codec_delay, mut bits, mut field_order) = (0u64, 0u32, 2u64);
            children(entry, |id, b| match id {
                TRACK_NUMBER => number = uint(b) as u32,
                CODEC_ID => codec = std::str::from_utf8(b).unwrap_or("").trim_end_matches('\0'),
                CODEC_PRIVATE => config = b.to_vec(),
                LANGUAGE => language = std::str::from_utf8(b).ok().map(|s| s.trim_end_matches('\0').to_string()),
                DEFAULT_DURATION => default_duration = uint(b),
                CODEC_DELAY => codec_delay = uint(b),
                VIDEO => children(b, |id, b| match id {
                    PIXEL_WIDTH => width = uint(b) as u32,
                    PIXEL_HEIGHT => height = uint(b) as u32,
                    FIELD_ORDER => field_order = uint(b),
                    _ => {}
                }),
                AUDIO => children(b, |id, b| match id {
                    SAMPLING_FREQUENCY => rate = float(b),
                    OUTPUT_SAMPLING_FREQUENCY => output_rate = float(b),
                    CHANNELS => channels = uint(b) as u16,
                    BIT_DEPTH => bits = uint(b) as u32,
                    _ => {}
                }),
                _ => {}
            });
            let video = match codec {
                "V_VP9" => Some(VideoCodec::Vp9),
                "V_VP8" => Some(VideoCodec::Vp8),
                "V_MPEG4/ISO/AVC" => Some(VideoCodec::H264),
                "V_MPEGH/ISO/HEVC" => Some(VideoCodec::Hevc),
                "V_AV1" => Some(VideoCodec::Av1),
                "V_MPEG2" | "V_MPEG1" => Some(VideoCodec::Mpeg2),
                // CodecPrivate holds the profile's four-character code.
                "V_PRORES" => Some(VideoCodec::ProRes),
                // The decoder takes the field order as its configuration;
                // VFW's private data is a `BITMAPINFOHEADER`.
                "V_MJPEG" => Some(VideoCodec::Mjpeg),
                "V_MS/VFW/FOURCC" if config.get(16..20).is_some_and(crate::mjpeg::is_avi_code) => {
                    Some(VideoCodec::Mjpeg)
                }
                _ => None,
            };
            if video == Some(VideoCodec::Mjpeg) {
                config = crate::mjpeg::field_order(field_order);
            }
            let audio = match codec {
                "A_AAC" => Some(AudioCodec::Aac),
                "A_OPUS" => Some(AudioCodec::Opus),
                "A_MPEG/L3" | "A_MPEG/L2" | "A_MPEG/L1" => Some(AudioCodec::Mp3),
                "A_FLAC" => Some(AudioCodec::Flac),
                "A_ALAC" => Some(AudioCodec::Alac),
                "A_VORBIS" => Some(AudioCodec::Vorbis),
                "A_AC3" | "A_AC3/BSID9" | "A_AC3/BSID10" => Some(AudioCodec::Ac3),
                "A_EAC3" => Some(AudioCodec::Eac3),
                "A_DTS" | "A_DTS/EXPRESS" | "A_DTS/LOSSLESS" => Some(AudioCodec::Dts),
                // Little endian samples of the track's bit depth.
                "A_PCM/INT/LIT" | "A_PCM/FLOAT/IEEE" => {
                    let float = codec == "A_PCM/FLOAT/IEEE";
                    config = super::pcm_config(bits, float);
                    super::pcm_format(&config).map(|_| AudioCodec::Pcm)
                }
                _ => None,
            };
            let subtitle = match codec {
                "S_TEXT/UTF8" => Some(SubtitleCodec::Text),
                "S_TEXT/ASS" | "S_TEXT/SSA" | "S_ASS" | "S_SSA" => Some(SubtitleCodec::Ass),
                "S_TEXT/WEBVTT" | "D_WEBVTT/SUBTITLES" | "D_WEBVTT/CAPTIONS" => Some(SubtitleCodec::WebVtt),
                "S_HDMV/PGS" => Some(SubtitleCodec::Pgs),
                "S_VOBSUB" => Some(SubtitleCodec::VobSub),
                "S_DVBSUB" => Some(SubtitleCodec::Dvb),
                _ => None,
            };
            let kind = if let Some(codec) = video {
                TrackKind::Video { codec, width, height }
            } else if let Some(codec) = audio {
                // SBR doubles the rate; frames hold 1024 samples at the first.
                let rate = if output_rate > 0.0 { output_rate } else { rate };
                TrackKind::Audio { codec, sample_rate: rate.round() as u32, channels }
            } else if let Some(codec) = subtitle {
                TrackKind::Subtitle { codec }
            } else {
                return;
            };
            if number == 0 {
                return;
            }
            let size_later = video.filter(|v| matches!(v, VideoCodec::Vp8 | VideoCodec::Vp9) && width == 0);
            // MP3's codec delay counts Layer III's 529 decoder samples, which
            // the decoder leaves out itself.
            let layer3 = if rate > 0.0 { (529.0 * 1e7 / rate).round() as i64 } else { 0 };
            let decoder_delay = match audio {
                Some(AudioCodec::Opus | AudioCodec::Vorbis) => codec_delay as i64 / 100,
                Some(AudioCodec::Mp3) => layer3.max(codec_delay as i64 / 100),
                _ => 0,
            };
            let shift = match audio {
                Some(AudioCodec::Vorbis) => decoder_delay,
                Some(AudioCodec::Mp3) if codec_delay > 0 => decoder_delay - layer3,
                Some(AudioCodec::Opus | AudioCodec::Mp3) | None => 0,
                Some(_) => codec_delay as i64 / 100,
            };
            let sample_rate = rate.round() as u32;
            // ALAC's cookie alone, whatever wraps it.
            let config = match audio {
                Some(AudioCodec::Alac) => crate::alac::AlacConfig::cookie(&config).map_or(config.clone(), <[u8]>::to_vec),
                _ => config,
            };
            let vorbis = (audio == Some(AudioCodec::Vorbis)).then(|| crate::vorbis::Setup::parse(&config)).flatten().map(|s| (Box::new(s), None));
            let pcm_bytes = match audio {
                Some(AudioCodec::Pcm) => bits.div_ceil(8) as usize * channels as usize,
                _ => 0,
            };
            let track = MkvTrack {
                default_duration,
                vtt_lines: codec.starts_with("D_WEBVTT"),
                size_later,
                sample_rate,
                audio,
                decoder_delay,
                shift,
                flow: None,
                vorbis,
                pcm_bytes,
            };
            self.tracks.insert(number, track);
            let language = language.filter(|l| l != "und");
            let audio_start = match audio {
                Some(AudioCodec::Mp3) if codec_delay > 0 => Some(0),
                Some(AudioCodec::Vorbis) => None,
                _ if shift > 0 => Some(0),
                _ => None,
            };
            tracks.push(Track { id: number, kind, config, language, audio_start, audio_end: None });
        });
        self.seen_tracks = true;
        self.changed = true;
    }

    fn block(
        &mut self,
        block: &[u8],
        key: Option<bool>,
        duration: Option<u64>,
        discard: i64,
        tracks: &mut [Track],
        queue: &mut VecDeque<Packet>,
    ) {
        let Some((number, n)) = vint(block, true) else { return };
        let number = number as u32;
        let Some(track) = self.tracks.get_mut(&number) else { return };
        let Some(head) = block.get(n..n + 3) else { return };
        let offset = i16::from_be_bytes([head[0], head[1]]) as i64;
        let flags = head[2];
        let key = key.unwrap_or(flags & 0x80 != 0);
        let data = &block[n + 3..];
        let frames = match lace(data, (flags >> 1) & 3) {
            Some(frames) => frames,
            None => return,
        };
        let scale = if self.scale == 0 { 1_000_000 } else { self.scale };
        let ns = |ticks: i64| (ticks as i128 * scale as i128 / 100) as i64;
        let start = ns(self.cluster_time + offset);
        // Laced frames follow one another by the track's frame length.
        let each = if track.default_duration > 0 {
            track.default_duration as i64 / 100
        } else if let Some(d) = duration.filter(|_| frames.len() > 1) {
            ns(d as i64) / frames.len() as i64
        } else if track.sample_rate > 0 {
            1024 * 10_000_000 / track.sample_rate as i64
        } else {
            0
        };
        let length = match duration {
            Some(d) if frames.len() == 1 => ns(d as i64),
            _ => each,
        };
        // Audio frames counted on from the ones before, as block times are
        // rounded to the timecode scale.
        let tick = ns(1).max(1);
        let mut last_at = start;
        let mut last_length = None;
        if let Some(codec) = track.audio {
            for (i, frame) in frames.iter().enumerate() {
                let pts = start + each * i as i64;
                let at = track.flow.filter(|f| (f - pts).abs() <= tick).unwrap_or(pts);
                last_at = at;
                last_length = track.length(codec, frame);
                track.flow = last_length.map(|l| at + l);
            }
        }
        // A PCM block lasts as long as its samples.
        let length = match last_length {
            Some(l) if track.pcm_bytes > 0 && frames.len() == 1 => l,
            _ => length,
        };
        // Padding at the end of the block (nanoseconds) marks where the
        // sound ends: the last frame's whole length less it. Writers may
        // already shorten the block's duration by it.
        if discard > 0
            && track.audio.is_some()
            && let Some(t) = tracks.iter_mut().find(|t| t.id == number)
        {
            let whole = last_length.unwrap_or(each.max(length));
            t.audio_end = Some(last_at + whole - discard / 100 - track.decoder_delay.max(track.shift));
            self.changed = true;
        }
        let shift = track.shift;
        for (i, frame) in frames.into_iter().enumerate() {
            if key
                && let Some(codec) = track.size_later
                && let Some((width, height)) = keyframe_size(codec, frame)
                && let Some(t) = tracks.iter_mut().find(|t| t.id == number)
            {
                t.kind = TrackKind::Video { codec, width, height };
                track.size_later = None;
                self.changed = true;
            }
            let pts = start + each * i as i64 - shift;
            if key {
                self.keys.note(number, pts, self.cluster_at);
            }
            let data = match track.vtt_lines {
                true => frame.splitn(3, |&b| b == b'\n').nth(2).unwrap_or_default().to_vec(),
                false => frame.to_vec(),
            };
            queue.push_back(Packet {
                track: number,
                data,
                pts,
                dts: pts,
                duration: length,
                keyframe: key,
                discontinuity: false,
            });
        }
    }
}

/// How long an audio frame plays, in 100 ns units, when its codec says.
fn audio_length(codec: AudioCodec, frame: &[u8], rate: u32) -> Option<i64> {
    let samples = |count: i64| (rate > 0).then(|| count * 10_000_000 / rate as i64);
    match codec {
        AudioCodec::Opus => opus_length(frame),
        AudioCodec::Aac => samples(1024),
        AudioCodec::Mp3 => {
            // MPEG-1 Layer III holds 1152 samples, MPEG-2 and 2.5 half as many.
            let header = frame.get(1)?;
            samples(if header >> 3 & 3 == 3 { 1152 } else { 576 })
        }
        _ => None,
    }
}

/// How long an Opus packet plays, in 100 ns units, from its TOC byte
/// (RFC 6716, section 3.1).
pub(crate) fn opus_length(packet: &[u8]) -> Option<i64> {
    let toc = *packet.first()?;
    let config = toc >> 3;
    // Frame lengths in tenths of a millisecond.
    let frame = match config {
        0..=11 => [100, 200, 400, 600][config as usize % 4],
        12..=15 => [100, 200][config as usize % 2],
        _ => [25, 50, 100, 200][config as usize % 4],
    };
    let count = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => (*packet.get(1)? & 0x3f) as i64,
    };
    Some(frame * count * 1000)
}

/// The frames of a block: one, or several laced.
fn lace(data: &[u8], lacing: u8) -> Option<Vec<&[u8]>> {
    if lacing == 0 {
        return Some(vec![data]);
    }
    let count = *data.first()? as usize + 1;
    let mut at = 1;
    let mut sizes = Vec::with_capacity(count);
    match lacing {
        // Xiph: each size as a run of 255s and a last byte.
        1 => {
            for _ in 0..count - 1 {
                let mut size = 0;
                loop {
                    let b = *data.get(at)?;
                    at += 1;
                    size += b as usize;
                    if b != 255 {
                        break;
                    }
                }
                sizes.push(size);
            }
        }
        // Fixed: all the same size.
        2 => {
            let size = (data.len() - 1) / count;
            sizes = vec![size; count - 1];
        }
        // EBML: the first size, then signed differences.
        _ => {
            let (first, n) = vint(&data[at..], true)?;
            at += n;
            sizes.push(first as usize);
            for _ in 1..count - 1 {
                let (raw, n) = vint(&data[at..], true)?;
                at += n;
                let bias = (1i64 << (7 * n - 1)) - 1;
                let size = *sizes.last()? as i64 + (raw as i64 - bias);
                sizes.push(usize::try_from(size).ok()?);
            }
        }
    }
    let mut frames = Vec::with_capacity(count);
    for size in sizes {
        frames.push(data.get(at..at + size)?);
        at += size;
    }
    frames.push(data.get(at..)?);
    Some(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_signed_numbers() {
        assert_eq!(sint(&[0x7f]), 127);
        assert_eq!(sint(&[0xff]), -1);
        assert_eq!(sint(&[0xff, 0x38]), -200);
        assert_eq!(sint(&[0x00, 0xce, 0x00, 0x00]), 13_500_416);
    }

    #[test]
    fn times_opus_packets() {
        // CELT 20 ms, one frame; SILK 60 ms, two; CELT 2.5 ms, four coded.
        assert_eq!(opus_length(&[31 << 3]), Some(200_000));
        assert_eq!(opus_length(&[3 << 3 | 1]), Some(1_200_000));
        assert_eq!(opus_length(&[16 << 3 | 3, 4]), Some(100_000));
    }

    /// A VP8 track that gives no size takes it from its first keyframe.
    #[test]
    fn vp8_size_from_the_keyframe() {
        let element = |id: u8, body: &[u8]| [&[id, 0x80 | body.len() as u8], body].concat();
        let entry = [element(0xD7, &[1]), element(0x86, b"V_VP8"), element(0xE0, &[])].concat();
        let mut mkv = Mkv { scale: 1_000_000, ..Default::default() };
        let mut tracks = Vec::new();
        mkv.tracks(&element(0xAE, &entry), &mut tracks);
        assert!(matches!(tracks[0].kind, TrackKind::Video { codec: VideoCodec::Vp8, width: 0, .. }));
        // Track 1 at time 0, a keyframe of 71x45.
        let frame = [0x50, 0x01, 0x00, 0x9d, 0x01, 0x2a, 71, 0, 45, 0];
        let block = [[0x81, 0, 0, 0x80].as_slice(), &frame].concat();
        mkv.block(&block, None, None, 0, &mut tracks, &mut VecDeque::new());
        assert!(matches!(tracks[0].kind, TrackKind::Video { codec: VideoCodec::Vp8, width: 71, height: 45 }));
    }

    /// The last block's padding ends the sound where the frames counted on
    /// from the first say, less what the decoder leaves out itself.
    #[test]
    fn discard_padding_ends_the_track() {
        let mut mkv = Mkv { scale: 1_000_000, ..Default::default() };
        let delay = 65_000;
        let track = MkvTrack {
            vtt_lines: false,
            default_duration: 20_000_000,
            size_later: None,
            sample_rate: 48_000,
            audio: Some(AudioCodec::Opus),
            decoder_delay: delay,
            shift: 0,
            flow: None,
            vorbis: None,
            pcm_bytes: 0,
        };
        mkv.tracks.insert(1, track);
        let kind = TrackKind::Audio { codec: AudioCodec::Opus, sample_rate: 48_000, channels: 1 };
        let mut tracks = vec![Track { id: 1, kind, config: Vec::new(), language: None, audio_start: None, audio_end: None }];
        let mut queue = VecDeque::new();
        // Track 1, a time, no flags, a 20 ms CELT packet.
        let block = |ms: i16| [[0x81].as_slice(), &ms.to_be_bytes(), &[0, 31 << 3, 0]].concat();
        // Three 20 ms frames, then the padded last one.
        for frame in 0..3 {
            mkv.block(&block(frame * 20), Some(true), None, 0, &mut tracks, &mut queue);
        }
        assert_eq!(tracks[0].audio_end, None);
        mkv.block(&block(60), Some(true), Some(7), 13_500_000, &mut tracks, &mut queue);
        assert_eq!(tracks[0].audio_end, Some(600_000 + 200_000 - 135_000 - delay));
        assert!(mkv.changed);
    }
}
