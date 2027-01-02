//! Matroska output. Each fragment the writer builds becomes one cluster, written
//! whole, so a crash leaves a playable file like the fragmented MP4 does. The
//! seek index, the duration and the segment size are filled in at the end.

use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use crate::clock::HNS_PER_SEC;
use crate::demux::{self, Media, TrackInfo};
use crate::codec::AudioCodec;
use crate::subtitle::SubtitleCodec;
use crate::error::{Error, Result};
use crate::mux::VIDEO_TRACK;
use crate::output::Fragment;

const EBML: u32 = 0x1A45_DFA3;
const SEGMENT: u32 = 0x1853_8067;
const SEEK_HEAD: u32 = 0x114D_9B74;
const SEEK: u32 = 0x4DBB;
const SEEK_ID: u32 = 0x53AB;
const SEEK_POSITION: u32 = 0x53AC;
const INFO: u32 = 0x1549_A966;
const TRACKS: u32 = 0x1654_AE6B;
const CLUSTER: u32 = 0x1F43_B675;
const CUES: u32 = 0x1C53_BB6B;
const ATTACHMENTS: u32 = 0x1941_A469;
const VOID: u32 = 0xEC;
const DURATION: u32 = 0x4489;

/// Room kept after the header for the seek head written at the end.
const SEEK_ROOM: usize = 96;

/// An EBML element ID, written as is: its length marker is part of the value.
fn id(out: &mut Vec<u8>, id: u32) {
    let bytes = id.to_be_bytes();
    let skip = bytes.iter().position(|&b| b != 0).unwrap_or(3);
    out.extend_from_slice(&bytes[skip..]);
}

/// A size as a variable-length integer, in `width` bytes (1 to 8).
fn size(out: &mut Vec<u8>, value: u64, width: usize) {
    let marked = value | 1 << (7 * width);
    out.extend_from_slice(&marked.to_be_bytes()[8 - width..]);
}

fn size_width(value: u64) -> usize {
    (1..8).find(|&w| value < (1 << (7 * w)) - 1).unwrap_or(8)
}

pub(crate) fn element(out: &mut Vec<u8>, kind: u32, body: &[u8]) {
    id(out, kind);
    size(out, body.len() as u64, size_width(body.len() as u64));
    out.extend_from_slice(body);
}

pub(crate) fn uint(out: &mut Vec<u8>, kind: u32, value: u64) {
    let bytes = value.to_be_bytes();
    let skip = bytes.iter().position(|&b| b != 0).unwrap_or(7);
    element(out, kind, &bytes[skip..]);
}

/// A signed integer in as few bytes as keep its sign.
fn sint(out: &mut Vec<u8>, kind: u32, value: i64) {
    let bytes = value.to_be_bytes();
    let sign = if value < 0 { 0xff } else { 0 };
    let skip = (0..7).find(|&i| bytes[i] != sign || (bytes[i + 1] ^ sign) & 0x80 != 0).unwrap_or(7);
    element(out, kind, &bytes[skip..]);
}

fn float(out: &mut Vec<u8>, kind: u32, value: f64) {
    element(out, kind, &value.to_be_bytes());
}

pub(crate) fn text(out: &mut Vec<u8>, kind: u32, value: &str) {
    element(out, kind, value.as_bytes());
}

fn tracks_element(tracks: &[TrackInfo], webm: bool) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    let mut default_audio = true;
    for (i, track) in tracks.iter().enumerate() {
        let mut entry = Vec::new();
        uint(&mut entry, 0xD7, i as u64 + 1);
        uint(&mut entry, 0x73C5, 0x7465_6c00 + i as u64 + 1);
        uint(&mut entry, 0x9C, 0);
        match &track.media {
            Media::Video { fourcc, width, height } => {
                uint(&mut entry, 0x83, 1);
                let codec = match fourcc {
                    b"avc1" | b"avc3" => "V_MPEG4/ISO/AVC",
                    // ffmpeg writes HEVC as `hev1`.
                    b"hvc1" | b"hev1" => "V_MPEGH/ISO/HEVC",
                    b"av01" => "V_AV1",
                    b"vp09" => "V_VP9",
                    b"vp08" => "V_VP8",
                    // The sequence header as the private data.
                    b"mp2v" if crate::mpeg2::is_mpeg1(&track.config) => "V_MPEG1",
                    b"mp2v" => "V_MPEG2",
                    // The profile's code as the private data.
                    code if crate::prores::is_prores(code) => "V_PRORES",
                    // The field order as the configuration, kept in the video element.
                    b"jpeg" => "V_MJPEG",
                    _ => return Err(Error::Unsupported("a video codec Matroska output can't carry".into())),
                };
                text(&mut entry, 0x86, codec);
                // VP8 and VP9 need no private data; their `vpcC` isn't Matroska's.
                if !matches!(fourcc, b"vp08" | b"vp09" | b"jpeg") {
                    element(&mut entry, 0x63A2, &track.config);
                }
                let mut video = Vec::new();
                uint(&mut video, 0xB0, *width as u64);
                uint(&mut video, 0xBA, *height as u64);
                let jpeg = fourcc == b"jpeg";
                match track.config.as_slice() {
                    crate::mjpeg::TOP_FIRST if jpeg => uint(&mut video, 0x9D, 1),
                    crate::mjpeg::BOTTOM_FIRST if jpeg => uint(&mut video, 0x9D, 6),
                    _ => {}
                }
                // BT.709, limited range; JPEG's full-range BT.601 YCbCr.
                let mut colour = Vec::new();
                let (matrix, range, unsaid) = if jpeg { (6, 2, 2) } else { (1, 1, 1) };
                uint(&mut colour, 0x55B1, matrix);
                uint(&mut colour, 0x55B9, range);
                uint(&mut colour, 0x55BA, unsaid);
                uint(&mut colour, 0x55BB, unsaid);
                element(&mut video, 0x55B0, &colour);
                element(&mut entry, 0xE0, &video);
            }
            Media::Subtitle { codec, default, forced, language } => {
                uint(&mut entry, 0x83, 0x11);
                // WebVTT as WebM has it, which Matroska readers take too.
                let id = match codec {
                    SubtitleCodec::WebVtt => "D_WEBVTT/SUBTITLES",
                    SubtitleCodec::Ass => "S_TEXT/ASS",
                    SubtitleCodec::Pgs => "S_HDMV/PGS",
                    SubtitleCodec::VobSub => "S_VOBSUB",
                    SubtitleCodec::Dvb => "S_DVBSUB",
                    _ => "S_TEXT/UTF8",
                };
                text(&mut entry, 0x86, id);
                if !track.config.is_empty() && *codec != SubtitleCodec::WebVtt {
                    element(&mut entry, 0x63A2, &track.config);
                }
                uint(&mut entry, 0x88, *default as u64);
                if *forced {
                    uint(&mut entry, 0x55AA, 1);
                }
                match language.as_deref() {
                    Some(code) if code.len() == 3 && code.bytes().all(|c| c.is_ascii_lowercase()) => {
                        text(&mut entry, 0x22B59C, code)
                    }
                    Some(code) if !webm => {
                        text(&mut entry, 0x22B59C, "und");
                        text(&mut entry, 0x22B59D, code);
                    }
                    _ => text(&mut entry, 0x22B59C, "und"),
                }
            }
            Media::Audio { codec, sample_rate, channels } => {
                uint(&mut entry, 0x83, 2);
                match codec {
                    AudioCodec::Aac | AudioCodec::HeAac | AudioCodec::HeAacV2 => {
                        text(&mut entry, 0x86, "A_AAC");
                        element(&mut entry, 0x63A2, &track.config);
                    }
                    // The layer from the frame header the track holds, if any.
                    AudioCodec::Mp3 => text(&mut entry, 0x86, match track.config.get(1).map(|b| b >> 1 & 3) {
                        Some(3) => "A_MPEG/L1",
                        Some(2) => "A_MPEG/L2",
                        _ => "A_MPEG/L3",
                    }),
                    AudioCodec::Opus => {
                        text(&mut entry, 0x86, "A_OPUS");
                        element(&mut entry, 0x63A2, &track.config);
                        // 80 ms of pre-roll after a seek.
                        uint(&mut entry, 0x56BB, 80_000_000);
                    }
                    AudioCodec::Flac => {
                        text(&mut entry, 0x86, "A_FLAC");
                        let mut private = b"fLaC".to_vec();
                        private.extend_from_slice(&(0x8000_0000u32 | track.config.len() as u32).to_be_bytes());
                        private.extend_from_slice(&track.config);
                        element(&mut entry, 0x63A2, &private);
                    }
                    AudioCodec::Pcm => match crate::demuxer::pcm_format(&track.config) {
                        Some((_, true)) => text(&mut entry, 0x86, "A_PCM/FLOAT/IEEE"),
                        Some(_) => text(&mut entry, 0x86, "A_PCM/INT/LIT"),
                        None => return Err(Error::Unsupported("PCM of an unknown format in Matroska output".into())),
                    },
                    AudioCodec::Alac => {
                        text(&mut entry, 0x86, "A_ALAC");
                        element(&mut entry, 0x63A2, &track.config);
                    }
                    AudioCodec::Vorbis => {
                        text(&mut entry, 0x86, "A_VORBIS");
                        element(&mut entry, 0x63A2, &track.config);
                    }
                    AudioCodec::Ac3 => text(&mut entry, 0x86, "A_AC3"),
                    AudioCodec::Eac3 => text(&mut entry, 0x86, "A_EAC3"),
                    AudioCodec::Dts => text(&mut entry, 0x86, "A_DTS"),
                }
                if track.delay > 0 {
                    uint(&mut entry, 0x56AA, track.delay * 1_000_000_000 / track.timescale.max(1) as u64);
                }
                // Only the first audio track plays by default.
                uint(&mut entry, 0x88, default_audio as u64);
                default_audio = false;
                let mut audio = Vec::new();
                // With SBR the rate is the core's, the output rate follows.
                if *codec == AudioCodec::Aac && crate::aac::sbr_config(&track.config) {
                    float(&mut audio, 0xB5, (*sample_rate / 2) as f64);
                    float(&mut audio, 0x78B5, *sample_rate as f64);
                } else {
                    float(&mut audio, 0xB5, *sample_rate as f64);
                }
                uint(&mut audio, 0x9F, *channels as u64);
                if *codec == AudioCodec::Pcm
                    && let Some((bits, _)) = crate::demuxer::pcm_format(&track.config)
                {
                    uint(&mut audio, 0x6264, bits as u64);
                }
                element(&mut entry, 0xE1, &audio);
            }
        }
        if let Some(name) = &track.name {
            text(&mut entry, 0x536E, name);
        }
        element(&mut body, 0xAE, &entry);
    }
    let mut out = Vec::new();
    element(&mut out, TRACKS, &body);
    Ok(out)
}

/// The file's tags but its title, which the segment's info holds, for the
/// whole segment, their names in capitals as Matroska has them; nothing
/// without any.
fn tags_element(metadata: &[(String, String)]) -> Vec<u8> {
    let mut tag = Vec::new();
    element(&mut tag, 0x63C0, &[]);
    for (key, value) in metadata.iter().filter(|(key, _)| key != "title") {
        let mut simple = Vec::new();
        text(&mut simple, 0x45A3, &key.to_ascii_uppercase());
        text(&mut simple, 0x4487, value);
        element(&mut tag, 0x67C8, &simple);
    }
    let mut out = Vec::new();
    if metadata.iter().any(|(key, _)| key != "title") {
        let mut tags = Vec::new();
        element(&mut tags, 0x7373, &tag);
        element(&mut out, 0x1254_C367, &tags);
    }
    out
}

/// The cover picture as an attachment named `cover.jpg` (or `.png`), as
/// players look for it; nothing without one.
fn attachments_element(cover: Option<&[u8]>) -> Vec<u8> {
    let mut out = Vec::new();
    let Some(cover) = cover else { return out };
    let mime = crate::metadata::image_mime(cover);
    let mut file = Vec::new();
    text(&mut file, 0x466E, &format!("cover.{}", crate::metadata::image_extension(mime)));
    text(&mut file, 0x4660, mime);
    element(&mut file, 0x465C, cover);
    // Any number but 0 names it; this one stays the same for the same picture.
    let uid = cover.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    uint(&mut file, 0x46AE, uid.max(1));
    let mut attached = Vec::new();
    element(&mut attached, 0x61A7, &file);
    element(&mut out, ATTACHMENTS, &attached);
    out
}

/// A Matroska file being written.
pub(crate) struct MkvSink {
    out: BufWriter<File>,
    offset: u64,
    /// File offset where the segment's data starts; positions count from here.
    segment_data: u64,
    seek_room_at: u64,
    duration_at: u64,
    info_at: u64,
    tracks_at: u64,
    tracks: Vec<TrackInfo>,
    /// Subtracted from every time, 100 ns.
    base: Option<i64>,
    end_ms: i64,
    /// `(time ms, cluster position)` of clusters that start with a keyframe.
    cues: Vec<(u64, u64)>,
    block: Vec<u8>,
}

impl MkvSink {
    /// Starts `path`; as WebM when `webm`, which takes AV1, VP8 or VP9 and
    /// Opus or Vorbis only.
    pub fn create(path: &Path, init: &[u8], webm: bool) -> Result<Self> {
        let tracks = demux::tracks(init).ok_or(Error::Unsupported("an MP4 header this crate can't read".into()))?;
        let fits_webm = |t: &TrackInfo| match &t.media {
            Media::Video { fourcc, .. } => matches!(fourcc, b"av01" | b"vp08" | b"vp09"),
            Media::Audio { codec, .. } => matches!(codec, AudioCodec::Opus | AudioCodec::Vorbis),
            Media::Subtitle { codec, .. } => *codec == SubtitleCodec::WebVtt,
        };
        if webm && !tracks.iter().all(fits_webm) {
            return Err(Error::Unsupported(
                "WebM carries AV1, VP8 or VP9 video, Opus or Vorbis sound and WebVTT subtitles only".into(),
            ));
        }
        let mut head = Vec::new();
        let mut ebml = Vec::new();
        uint(&mut ebml, 0x4286, 1);
        uint(&mut ebml, 0x42F7, 1);
        uint(&mut ebml, 0x42F2, 4);
        uint(&mut ebml, 0x42F3, 8);
        text(&mut ebml, 0x4282, if webm { "webm" } else { "matroska" });
        uint(&mut ebml, 0x4287, 4);
        uint(&mut ebml, 0x4285, 2);
        element(&mut head, EBML, &ebml);
        // Unknown size until the end, so a cut-off file still reads.
        id(&mut head, SEGMENT);
        head.extend_from_slice(&[0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
        let segment_data = head.len() as u64;

        let seek_room_at = head.len() as u64;
        void(&mut head, SEEK_ROOM);

        let info_at = head.len() as u64;
        let metadata = crate::metadata::from_init(init);
        let mut info = Vec::new();
        uint(&mut info, 0x2AD7B1, 1_000_000);
        text(&mut info, 0x4D80, "telecine");
        text(&mut info, 0x5741, "telecine");
        if let Some((_, title)) = metadata.iter().find(|(key, _)| key == "title") {
            text(&mut info, 0x7BA9, title);
        }
        let duration_in_info = info.len();
        float(&mut info, DURATION, 0.);
        id(&mut head, INFO);
        size(&mut head, info.len() as u64, size_width(info.len() as u64));
        // Duration's value: after its 2-byte ID and 1-byte size.
        let duration_at = head.len() as u64 + duration_in_info as u64 + 3;
        head.extend_from_slice(&info);

        let tracks_at = head.len() as u64;
        head.extend_from_slice(&tracks_element(&tracks, webm)?);
        head.extend_from_slice(&tags_element(&metadata));
        // WebM has no attachments.
        if !webm {
            head.extend_from_slice(&attachments_element(crate::metadata::cover_from_init(init).as_deref()));
        }
        let chapters = demux::find(init, b"moov").map_or_else(Vec::new, |moov| crate::chapters::from_moov(&moov[8..]));
        head.extend_from_slice(&crate::chapters::matroska_element(&chapters));

        let mut out = BufWriter::with_capacity(4 << 20, File::create(path)?);
        out.write_all(&head)?;
        out.flush()?;
        Ok(Self {
            out,
            offset: head.len() as u64,
            segment_data,
            seek_room_at,
            duration_at,
            info_at,
            tracks_at,
            tracks,
            base: None,
            end_ms: 0,
            cues: Vec::new(),
            block: Vec::new(),
        })
    }

    pub fn bytes(&self) -> u64 {
        self.offset
    }

    /// Writes a fragment as one cluster. `data` is the `moof` and its `mdat`.
    pub fn fragment(&mut self, fragment: &Fragment, data: &[u8]) -> Result<()> {
        if self.base.is_none() && !fragment.key {
            return Ok(());
        }
        let base = *self.base.get_or_insert(fragment.start);
        let runs = demux::runs(&data[..fragment.moof_len])
            .ok_or(Error::Unsupported("a fragment this crate can't read".into()))?;

        // (decode time, presentation ms, track number, key, bytes, duration ms,
        // WebVTT, discard padding ns) per sample. Blocks carry presentation times but must stay in
        // decode order.
        let mut blocks = Vec::new();
        let vtt: Vec<usize> = (0..self.tracks.len())
            .filter(|&i| matches!(self.tracks[i].media, Media::Subtitle { codec: SubtitleCodec::WebVtt, .. }))
            .collect();
        for run in &runs {
            let Some(index) = self.tracks.iter().position(|t| t.id == run.track) else { continue };
            let track = &self.tracks[index];
            let scale = track.timescale.max(1) as i128;
            let mut at = run.data_offset as usize;
            let mut time = run.time as i128;
            // Video blocks hide the B-frame delay; audio ones keep it and the
            // track's CodecDelay says to drop it.
            let shift = if matches!(track.media, Media::Audio { .. }) { 0 } else { track.delay as i128 };
            // Matroska's ProRes frames go without their size and `icpf`.
            let skip = match &track.media {
                Media::Video { fourcc, .. } if crate::prores::is_prores(fourcc) => 8,
                _ => 0,
            };
            // Subtitles: each sample its length in milliseconds and the packet;
            // the gaps between them are empty.
            let subtitle = matches!(track.media, Media::Subtitle { .. });
            for (i, sample) in run.samples.iter().enumerate() {
                let padding = fragment.padding.iter().find(|p| p.0 == run.track && p.1 == i as u32).map_or(0, |p| p.2);
                let discard = padding as i64 * 1_000_000_000 / scale as i64;
                let pts = time + sample.offset as i128 - shift;
                // To the nearest millisecond.
                let ms = ((pts * HNS_PER_SEC as i128 / scale) as i64 - base + 5_000).div_euclid(10_000);
                let decode = (time * HNS_PER_SEC as i128 / scale) as i64;
                let heard = time + sample.duration as i128 - padding as i128 - track.delay as i128;
                let end = (heard * HNS_PER_SEC as i128 / scale) as i64;
                if !subtitle {
                    self.end_ms = self.end_ms.max((end - base) / 10_000);
                }
                let bytes = data
                    .get(at..at + sample.size as usize)
                    .ok_or(Error::Unsupported("a fragment shorter than its samples".into()))?;
                at += sample.size as usize;
                time += sample.duration as i128;
                let bytes = bytes.get(skip..).unwrap_or_default();
                if subtitle {
                    if bytes.len() > 4 {
                        let length = u32::from_be_bytes(bytes[..4].try_into().unwrap()) as u64;
                        let is_vtt = vtt.contains(&index);
                        blocks.push((decode, ms, index as u8 + 1, true, &bytes[4..], Some(length), is_vtt, 0));
                    }
                    continue;
                }
                blocks.push((decode, ms, index as u8 + 1, sample.key, bytes, None, false, discard));
            }
        }
        if blocks.is_empty() {
            return Ok(());
        }
        blocks.sort_by_key(|b| b.0);
        let cluster_time = blocks.iter().map(|b| b.1).min().unwrap_or(0).max(0);

        let mut body = std::mem::take(&mut self.block);
        body.clear();
        uint(&mut body, 0xE7, cluster_time as u64);
        for (_, ms, track, key, bytes, length, vtt, discard) in blocks {
            let relative = (ms - cluster_time).clamp(i16::MIN as i64, i16::MAX as i64) as i16;
            if let Some(length) = length.filter(|&l| l > 0) {
                // A block group, for its duration. WebVTT's cue identifier
                // and settings lines, empty, go before the text.
                let lines: &[u8] = if vtt { b"\n\n" } else { b"" };
                let mut group = Vec::with_capacity(bytes.len() + 16);
                id(&mut group, 0xA1);
                size(&mut group, (lines.len() + bytes.len()) as u64 + 4, 8);
                group.push(0x80 | track);
                group.extend_from_slice(&relative.to_be_bytes());
                group.push(0);
                group.extend_from_slice(lines);
                group.extend_from_slice(bytes);
                uint(&mut group, 0x9B, length);
                element(&mut body, 0xA0, &group);
                continue;
            }
            if discard > 0 {
                // A block group, for the padding its decoded end has.
                let mut group = Vec::with_capacity(bytes.len() + 24);
                id(&mut group, 0xA1);
                size(&mut group, bytes.len() as u64 + 4, 8);
                group.push(0x80 | track);
                group.extend_from_slice(&relative.to_be_bytes());
                group.push(0);
                group.extend_from_slice(bytes);
                sint(&mut group, 0x75A2, discard);
                element(&mut body, 0xA0, &group);
                continue;
            }
            id(&mut body, 0xA3);
            size(&mut body, bytes.len() as u64 + 4, 8);
            body.push(0x80 | track);
            body.extend_from_slice(&relative.to_be_bytes());
            body.push(if key { 0x80 } else { 0 });
            body.extend_from_slice(bytes);
        }
        let position = self.offset - self.segment_data;
        let video = self.tracks.iter().position(|t| t.id == VIDEO_TRACK).map(|i| i + 1);
        if fragment.key && video.is_some() {
            self.cues.push((cluster_time as u64, position));
        }
        let mut head = Vec::with_capacity(12);
        id(&mut head, CLUSTER);
        size(&mut head, body.len() as u64, 8);
        self.out.write_all(&head)?;
        self.out.write_all(&body)?;
        // Each cluster reaches the disk whole.
        self.out.flush()?;
        self.offset += (head.len() + body.len()) as u64;
        self.block = body;
        Ok(())
    }

    /// Writes the seek index and fills in the seek head, duration and size.
    pub fn finish(mut self) -> Result<u64> {
        self.out.flush()?;
        let video = self.tracks.iter().position(|t| t.id == VIDEO_TRACK).map_or(1, |i| i + 1) as u64;
        let layout = Layout {
            segment_data: self.segment_data,
            seek_room_at: self.seek_room_at,
            duration_at: self.duration_at,
            info_at: self.info_at,
            tracks_at: self.tracks_at,
        };
        close(self.out.get_mut(), &layout, self.offset, video, &self.cues, self.end_ms)
    }
}

/// Where the parts filled in at the end are, as file offsets.
struct Layout {
    segment_data: u64,
    seek_room_at: u64,
    duration_at: u64,
    info_at: u64,
    tracks_at: u64,
}

/// Appends the cues at `end` and fills in the seek head, duration and segment
/// size. The size goes last: a file with a known size is finished.
fn close(file: &mut File, layout: &Layout, end: u64, video: u64, cues: &[(u64, u64)], end_ms: i64) -> Result<u64> {
    let mut body = Vec::new();
    for &(time, position) in cues {
        let mut point = Vec::new();
        uint(&mut point, 0xB3, time);
        let mut positions = Vec::new();
        uint(&mut positions, 0xF7, video);
        uint(&mut positions, 0xF1, position);
        element(&mut point, 0xB7, &positions);
        element(&mut body, 0xBB, &point);
    }
    let mut index = Vec::new();
    element(&mut index, CUES, &body);
    file.seek(SeekFrom::Start(end))?;
    file.write_all(&index)?;
    let total = end + index.len() as u64;

    let mut seek = Vec::new();
    for (kind, at) in [(INFO, layout.info_at), (TRACKS, layout.tracks_at), (CUES, end)] {
        let mut entry = Vec::new();
        let mut kind_bytes = Vec::new();
        id(&mut kind_bytes, kind);
        element(&mut entry, SEEK_ID, &kind_bytes);
        uint(&mut entry, SEEK_POSITION, at - layout.segment_data);
        element(&mut seek, SEEK, &entry);
    }
    let mut head = Vec::new();
    element(&mut head, SEEK_HEAD, &seek);
    let rest = SEEK_ROOM - head.len();
    void(&mut head, rest);
    file.seek(SeekFrom::Start(layout.seek_room_at))?;
    file.write_all(&head)?;
    file.seek(SeekFrom::Start(layout.duration_at))?;
    file.write_all(&(end_ms.max(0) as f64).to_be_bytes())?;
    file.sync_all()?;
    file.seek(SeekFrom::Start(layout.segment_data - 8))?;
    let mut length = Vec::new();
    size(&mut length, total - layout.segment_data, 8);
    file.write_all(&length)?;
    file.sync_all()?;
    Ok(total)
}

/// Finishes a Matroska file this crate was writing when the process ended:
/// drops a cluster cut off midway and writes what `finish` would have.
/// False if the file was already finished.
pub(crate) fn repair(path: &Path) -> Result<bool> {
    use std::io::Read;
    let bad = || Error::Unsupported("not a Matroska file this crate wrote".into());
    let mut file = std::fs::OpenOptions::new().read(true).write(true).open(path)?;
    let length = file.metadata()?.len();
    let mut head = Vec::new();
    (&mut file).take(1 << 20).read_to_end(&mut head)?;

    let segment_at = match header_at(&head, 0) {
        Some((EBML, header, len)) if len != usize::MAX => header + len,
        _ => return Err(bad()),
    };
    let (kind, id_len) = read_vint(&head[segment_at..], false).ok_or_else(bad)?;
    let (segment_size, size_len) = read_vint(head.get(segment_at + id_len..).ok_or_else(bad)?, true).ok_or_else(bad)?;
    if kind as u32 != SEGMENT || size_len != 8 {
        return Err(bad());
    }
    if segment_size != u64::MAX {
        return Ok(false);
    }
    let segment_data = segment_at + id_len + size_len;

    // The header elements, up to the first cluster.
    let (mut seek_room_at, mut duration_at, mut info_at, mut tracks_at, mut video) = (None, None, None, None, None);
    let mut at = segment_data;
    let first_cluster = loop {
        let (kind, header, len) = header_at(&head, at).ok_or_else(bad)?;
        let body = at + header;
        if kind == CLUSTER {
            break at;
        }
        if len == usize::MAX || body + len > head.len() {
            return Err(bad());
        }
        match kind {
            VOID if seek_room_at.is_none() => seek_room_at = Some(at),
            INFO => {
                info_at = Some(at);
                let mut inner = body;
                while inner < body + len {
                    let (kind, header, len) = inside(&head, inner).ok_or_else(bad)?;
                    if kind == DURATION && len == 8 {
                        duration_at = Some(inner + header);
                    }
                    inner += header + len;
                }
            }
            TRACKS => {
                tracks_at = Some(at);
                let mut entry = body;
                while entry < body + len {
                    let (_, header, entry_len) = inside(&head, entry).ok_or_else(bad)?;
                    let (mut field, mut number, mut kind) = (entry + header, 0, 0);
                    while field < entry + header + entry_len {
                        let (id, header, len) = inside(&head, field).ok_or_else(bad)?;
                        let value = read_uint(&head[field + header..field + header + len]);
                        match id {
                            0xD7 => number = value,
                            0x83 => kind = value,
                            _ => {}
                        }
                        field += header + len;
                    }
                    if kind == 1 {
                        video = Some(number);
                    }
                    entry += header + entry_len;
                }
            }
            _ => {}
        }
        at = body + len;
    };
    let layout = Layout {
        segment_data: segment_data as u64,
        seek_room_at: seek_room_at.ok_or_else(bad)? as u64,
        duration_at: duration_at.ok_or_else(bad)? as u64,
        info_at: info_at.ok_or_else(bad)? as u64,
        tracks_at: tracks_at.ok_or_else(bad)? as u64,
    };

    // Whole clusters: their cues and the last frame's end.
    let mut at = first_cluster as u64;
    let (mut cues, mut end_ms) = (Vec::new(), 0i64);
    let mut cluster = Vec::new();
    loop {
        let mut header = [0u8; 12];
        file.seek(SeekFrom::Start(at))?;
        let got = (&mut file).take(12).read(&mut header)?;
        let Some((CLUSTER, header_len, len)) = header_at(&header[..got], 0) else { break };
        let next = at + (header_len + len) as u64;
        if len == usize::MAX || next > length {
            break;
        }
        cluster.resize(len, 0);
        file.seek(SeekFrom::Start(at + header_len as u64))?;
        file.read_exact(&mut cluster)?;
        let (mut time, mut first_video, mut frames) = (0i64, None, Vec::new());
        let mut inner = 0;
        while let Some((kind, header, len)) = inside(&cluster, inner) {
            let body = &cluster[inner + header..inner + header + len];
            match kind {
                0xE7 => time = read_uint(body) as i64,
                0xA3 => {
                    if let Some((track, n)) = read_vint(body, true)
                        && let Some(rest) = body.get(n..n + 3)
                    {
                        let ms = time + i16::from_be_bytes([rest[0], rest[1]]) as i64;
                        end_ms = end_ms.max(ms);
                        if Some(track) == video {
                            first_video.get_or_insert(rest[2] & 0x80 != 0);
                            frames.push(ms);
                        }
                    }
                }
                _ => {}
            }
            inner += header + len;
        }
        if first_video == Some(true) {
            cues.push((time.max(0) as u64, at - layout.segment_data));
        }
        // The last frame lasts as long as the cluster's average frame.
        frames.sort_unstable();
        if let (Some(first), Some(last)) = (frames.first(), frames.last())
            && frames.len() > 1
        {
            end_ms = end_ms.max(last + (last - first) / (frames.len() as i64 - 1));
        }
        at = next;
    }
    if at == first_cluster as u64 {
        return Err(Error::Unsupported("nothing was recorded".into()));
    }
    file.set_len(at)?;
    close(&mut file, &layout, at, video.unwrap_or(1), &cues, end_ms)?;
    Ok(true)
}

/// `(id, header length, body length)` of the element at `at`; the body may
/// run past `data`. An unknown size is `usize::MAX`.
fn header_at(data: &[u8], at: usize) -> Option<(u32, usize, usize)> {
    let (id, id_len) = read_vint(data.get(at..)?, false)?;
    let (len, len_len) = read_vint(data.get(at + id_len..)?, true)?;
    let len = if len == u64::MAX { usize::MAX } else { usize::try_from(len).ok()? };
    Some((id as u32, id_len + len_len, len))
}

/// Like [`header_at`], for an element whose body is inside `data`.
fn inside(data: &[u8], at: usize) -> Option<(u32, usize, usize)> {
    let (id, header, len) = header_at(data, at)?;
    (len != usize::MAX && at + header + len <= data.len()).then_some((id, header, len))
}

/// A Void element taking exactly `total` bytes (at least 2).
fn void(out: &mut Vec<u8>, total: usize) {
    id(out, VOID);
    let width = if total - 1 > 127 { 8 } else { 1 };
    size(out, (total - 1 - width) as u64, width);
    out.resize(out.len() + total - 1 - width, 0);
}

/// An EBML variable-length number; IDs keep their marker bit, sizes drop it
/// (and all ones mean unknown, returned as `u64::MAX`).
fn read_vint(data: &[u8], size: bool) -> Option<(u64, usize)> {
    let first = *data.first()?;
    let len = first.leading_zeros() as usize + 1;
    if len > 8 {
        return None;
    }
    let bytes = data.get(..len)?;
    let mut value = if size { (first as u64) & ((1u64 << (8 - len)) - 1) } else { first as u64 };
    for &b in &bytes[1..] {
        value = value << 8 | b as u64;
    }
    if size && value == (1u64 << (7 * len)) - 1 {
        return Some((u64::MAX, len));
    }
    Some((value, len))
}

fn read_uint(data: &[u8]) -> u64 {
    data.iter().fold(0, |v, &b| v << 8 | b as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_ebml_numbers() {
        let mut out = Vec::new();
        uint(&mut out, 0x4286, 1);
        assert_eq!(out, [0x42, 0x86, 0x81, 0x01]);
        let mut out = Vec::new();
        size(&mut out, 5, 8);
        assert_eq!(out, [0x01, 0, 0, 0, 0, 0, 0, 5]);
        let mut out = Vec::new();
        void(&mut out, SEEK_ROOM);
        assert_eq!(out.len(), SEEK_ROOM);
        let mut out = Vec::new();
        void(&mut out, 10);
        assert_eq!(out.len(), 10);
    }
}
