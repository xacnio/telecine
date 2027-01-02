//! Fragmented MP4 writer.
//!
//! The init segment is built at the first keyframe, then a fragment at every
//! keyframe and at least every half second, handed to [`Outputs`]. A crash
//! loses at most the fragment being built; a file up to it stays playable. `mfra` at the end of a file
//! gives players a seek index.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::Mutex;

use crate::bitstream::{self, ParameterSets};
use crate::clock::{rescale, HNS_PER_SEC};
use crate::error::{Error, Result};
use crate::output::{Fragment, Outputs};
use crate::stream::StreamInfo;
use crate::VideoCodec;
use crate::codec::AudioCodec;

pub(crate) struct Packet {
    /// Presentation time, 100 ns from the recording start.
    pub pts: i64,
    /// Decode time, 100 ns from the recording start.
    pub dts: i64,
    pub key: bool,
    pub data: Vec<u8>,
}

pub(crate) enum MuxMsg {
    Video(Packet),
    Audio(usize, Packet),
    /// A packet and its samples per channel, where packets differ in length,
    /// and how many of them at its end are padding the file hides.
    AudioSized(usize, Packet, u32, u32),
    /// More samples the file hides at the start of an audio track; only
    /// before the first video packet.
    AudioDelay(usize, u32),
    VideoEnd,
    AudioEnd(usize),
}

pub(crate) struct MuxConfig {
    pub codec: VideoCodec,
    /// Nominal video bitrate, for the stream's metadata.
    pub kbps: u32,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// The source's decoder configuration, for copied video whose
    /// keyframes don't carry it.
    pub video_config: Vec<u8>,
    pub audio: Vec<AudioTrack>,
    /// 100 ns of the start an edit list hides: playback starts this far after
    /// the first keyframe.
    pub trim: i64,
}

#[derive(Clone)]
pub(crate) struct AudioTrack {
    pub name: String,
    pub codec: AudioCodec,
    /// Samples per packet, or the usual count where they differ.
    pub frame: u32,
    pub sample_rate: u32,
    pub channels: u32,
    pub bitrate: u32,
    pub config: Vec<u8>,
    /// Samples the encoder puts before the audio, hidden with an edit list.
    pub delay: u32,
}

#[derive(Default)]
pub(crate) struct MuxStats {
    pub bytes: AtomicU64,
    pub video_samples: AtomicU64,
    pub audio_samples: AtomicU64,
}

pub(crate) const VIDEO_TRACK: u32 = 1;

fn audio_track_id(index: usize) -> u32 {
    VIDEO_TRACK + 1 + index as u32
}

struct VideoSample {
    dts: i64,
    pts: i64,
    key: bool,
    data: Vec<u8>,
}

/// Packets of one audio track waiting for their fragment.
struct AudioQueue {
    rate: u32,
    /// Packets, their samples per channel and the padding at their end.
    packets: VecDeque<(Packet, u32, u32)>,
    /// Samples queued.
    queued: u64,
    /// Start of the first packet, 100 ns.
    base: Option<i64>,
    /// Samples already written.
    written: u64,
    /// Padding at the end of the packets so far: that of the last ones,
    /// which are all padding but the first.
    padding: u64,
    done: bool,
}

impl AudioQueue {
    fn sample_time(&self, base: i64, samples: u64) -> i64 {
        base + (samples as i128 * HNS_PER_SEC as i128 / self.rate as i128) as i64
    }

    /// Where the queued audio ends, 100 ns.
    fn end(&self) -> i64 {
        match self.base {
            Some(base) => self.sample_time(base, self.written + self.queued),
            None => i64::MIN,
        }
    }

    fn push(&mut self, packet: Packet, samples: u32, padding: u32) {
        self.base.get_or_insert(packet.pts);
        self.queued += samples as u64;
        let padding = padding.min(samples);
        self.padding = if padding == samples { self.padding + padding as u64 } else { padding as u64 };
        self.packets.push_back((packet, samples, padding));
    }

    /// Packets that start before `end`, all of them without one.
    fn take(&mut self, track: u32, end: Option<i64>) -> Option<AudioPart> {
        let base = self.base?;
        let mut packets = Vec::new();
        let mut taken = 0u64;
        while let Some(&(_, samples, _)) = self.packets.front() {
            if let Some(end) = end
                && self.sample_time(base, self.written + taken) >= end
            {
                break;
            }
            packets.push(self.packets.pop_front().unwrap());
            taken += samples as u64;
        }
        if packets.is_empty() {
            return None;
        }
        let time = rescale(base, self.rate).max(0) as u64 + self.written;
        self.written += taken;
        self.queued -= taken;
        Some(AudioPart { track, rate: self.rate, time, packets })
    }
}

struct AudioPart {
    track: u32,
    rate: u32,
    /// Decode time of the first packet, in the track's timescale.
    time: u64,
    packets: Vec<(Packet, u32, u32)>,
}

pub(crate) fn run(mut cfg: MuxConfig, rx: Receiver<MuxMsg>, outputs: &Mutex<Outputs>, stats: &MuxStats) -> Result<()> {
    let mut writer = Writer { sequence: 0, video_scale: cfg.fps * 1000, outputs, stats, audio_only: false };
    let size = (cfg.width > 0 && cfg.height > 0).then_some((cfg.width, cfg.height));
    let mut sets = ParameterSets { av1_size: size, ..Default::default() };
    let mut started = false;
    let mut gop: Vec<VideoSample> = Vec::new();
    let mut next: Vec<VideoSample> = Vec::new();
    let mut boundary: Option<i64> = None;
    let mut audio: Vec<AudioQueue> = cfg
        .audio
        .iter()
        .map(|t| {
            let rate = t.sample_rate;
            AudioQueue { rate, packets: VecDeque::new(), queued: 0, base: None, written: 0, padding: 0, done: false }
        })
        .collect();
    let mut video_done = false;
    // With B-frames decode times start below zero. Everything shifts up by that
    // delay and an edit list hides it again, so presentation still starts at 0.
    let mut delay: Option<i64> = None;
    let chunk = (cfg.fps as usize / 2).max(1);
    let mut scratch = Vec::new();

    let take_all = |audio: &mut [AudioQueue], end: Option<i64>| -> Vec<AudioPart> {
        audio.iter_mut().enumerate().filter_map(|(i, q)| q.take(audio_track_id(i), end)).collect()
    };

    for msg in rx {
        match msg {
            MuxMsg::Video(mut packet) => {
                let shift = *delay.get_or_insert((-packet.dts).max(0));
                packet.dts += shift;
                packet.pts += shift;
                if !started {
                    if !packet.key {
                        continue;
                    }
                    bitstream::to_sample(cfg.codec, &packet.data, &mut sets, &mut scratch);
                    writer.init(&cfg, &sets, &packet.data, delay.unwrap_or(0))?;
                    started = true;
                } else {
                    bitstream::to_sample(cfg.codec, &packet.data, &mut sets, &mut scratch);
                }
                let sample =
                    VideoSample { dts: packet.dts, pts: packet.pts, key: packet.key, data: std::mem::take(&mut scratch) };
                writer.outputs.lock().unwrap().stream_video(sample.dts, sample.pts, sample.key, &sample.data);
                // Short fragments keep a replay save and a crash close to the present.
                let pending = if boundary.is_some() { next.len() } else { gop.len() };
                if !gop.is_empty() && (sample.key || pending >= chunk) {
                    if let Some(end) = boundary.take() {
                        // A new boundary before audio caught up: write the older interval now.
                        let parts = take_all(&mut audio, Some(end));
                        writer.fragment(&gop, end, &parts)?;
                        gop = std::mem::take(&mut next);
                    }
                    boundary = Some(sample.dts);
                }
                if boundary.is_some() { next.push(sample) } else { gop.push(sample) }
            }
            MuxMsg::Audio(..) | MuxMsg::AudioSized(..) => {
                let (track, packet, samples, padding) = match msg {
                    MuxMsg::AudioSized(track, packet, samples, padding) => (track, packet, samples, padding),
                    MuxMsg::Audio(track, packet) => (track, packet, cfg.audio.get(track).map_or(0, |t| t.frame), 0),
                    _ => unreachable!(),
                };
                // On the video's shifted timeline, like the file, and early by the
                // encoder delay, as FLV can't say to skip it.
                if let (Some(delay), Some(info)) = (delay, cfg.audio.get(track)) {
                    let priming = info.delay as i64 * 10_000_000 / info.sample_rate as i64;
                    writer.outputs.lock().unwrap().stream_audio(track, packet.pts + delay - priming, &packet.data);
                }
                if let Some(queue) = audio.get_mut(track) {
                    queue.push(packet, samples, padding);
                }
            }
            MuxMsg::AudioDelay(track, samples) => {
                if let Some(track) = cfg.audio.get_mut(track).filter(|_| !started) {
                    track.delay += samples;
                }
            }
            MuxMsg::VideoEnd => video_done = true,
            MuxMsg::AudioEnd(track) => {
                if let Some(queue) = audio.get_mut(track) {
                    queue.done = true;
                }
            }
        }

        if let Some(end) = boundary {
            let caught_up = audio.iter().all(|q| q.done || q.end() >= end);
            if caught_up {
                let parts = take_all(&mut audio, Some(end));
                writer.fragment(&gop, end, &parts)?;
                gop = std::mem::take(&mut next);
                boundary = None;
            }
        }
        if video_done && audio.iter().all(|q| q.done) {
            break;
        }
    }

    if !started {
        return Err(Error::Stopped("the video encoder (no keyframe arrived)"));
    }
    // What's left: the pending interval, then the last one.
    let frame = 10_000_000 / cfg.fps as i64;
    if let Some(end) = boundary.take() {
        let parts = take_all(&mut audio, Some(end));
        writer.fragment(&gop, end, &parts)?;
        gop = std::mem::take(&mut next);
    }
    if !gop.is_empty() {
        let end = gop.last().map_or(0, |s| s.dts + frame);
        let parts = take_all(&mut audio, None);
        writer.fragment(&gop, end, &parts)?;
    }
    writer.finish(&audio)
}

/// Like [`run`] for audio tracks alone, with no video: a fragment about
/// every second of sound. Video messages are left out.
pub(crate) fn run_audio(
    mut cfg: MuxConfig,
    rx: Receiver<MuxMsg>,
    outputs: &Mutex<Outputs>,
    stats: &MuxStats,
) -> Result<()> {
    let mut writer = Writer { sequence: 0, video_scale: 1000, outputs, stats, audio_only: true };
    let queue = |rate| AudioQueue {
        rate,
        packets: VecDeque::new(),
        queued: 0,
        base: None,
        written: 0,
        padding: 0,
        done: false,
    };
    let mut audio: Vec<AudioQueue> = cfg.audio.iter().map(|t| queue(t.sample_rate)).collect();
    let mut started = false;
    let mut boundary = HNS_PER_SEC;
    let take_all = |audio: &mut [AudioQueue], end: Option<i64>| -> Vec<AudioPart> {
        audio.iter_mut().enumerate().filter_map(|(i, q)| q.take(audio_track_id(i), end)).collect()
    };
    for msg in rx {
        match msg {
            MuxMsg::Audio(track, packet) => {
                let samples = cfg.audio.get(track).map_or(0, |t| t.frame);
                if let Some(queue) = audio.get_mut(track) {
                    queue.push(packet, samples, 0);
                }
            }
            MuxMsg::AudioSized(track, packet, samples, padding) => {
                if let Some(queue) = audio.get_mut(track) {
                    queue.push(packet, samples, padding);
                }
            }
            MuxMsg::AudioDelay(track, samples) => {
                if let Some(track) = cfg.audio.get_mut(track).filter(|_| !started) {
                    track.delay += samples;
                }
            }
            MuxMsg::AudioEnd(track) => {
                if let Some(queue) = audio.get_mut(track) {
                    queue.done = true;
                }
            }
            MuxMsg::Video(_) | MuxMsg::VideoEnd => {}
        }
        if !started && audio.iter().any(|q| q.base.is_some()) {
            writer.init(&cfg, &ParameterSets::default(), &[], 0)?;
            started = true;
        }
        while started
            && audio.iter().any(|q| !q.packets.is_empty())
            && audio.iter().all(|q| q.done || q.end() >= boundary)
        {
            let parts = take_all(&mut audio, Some(boundary));
            writer.fragment(&[], boundary, &parts)?;
            boundary += HNS_PER_SEC;
        }
        if audio.iter().all(|q| q.done) {
            break;
        }
    }
    if !started {
        return Err(Error::Unsupported("no audio to write".into()));
    }
    let end = audio.iter().map(AudioQueue::end).max().unwrap_or(boundary);
    let parts = take_all(&mut audio, None);
    writer.fragment(&[], end, &parts)?;
    writer.finish(&audio)
}

struct Writer<'a> {
    sequence: u32,
    video_scale: u32,
    outputs: &'a Mutex<Outputs>,
    stats: &'a MuxStats,
    /// No video track: every fragment starts a file.
    audio_only: bool,
}

impl Writer<'_> {
    /// `delay`: 100 ns the video timeline starts late by.
    /// `key`: the first keyframe as it came. `delay`: 100 ns the video
    /// timeline starts late by.
    fn init(&mut self, cfg: &MuxConfig, sets: &ParameterSets, key: &[u8], delay: i64) -> Result<()> {
        let given = (!cfg.video_config.is_empty()).then(|| cfg.video_config.clone());
        let config = match cfg.codec {
            VideoCodec::H264 => bitstream::avcc(sets),
            VideoCodec::Hevc => bitstream::hvcc(sets),
            VideoCodec::Av1 => bitstream::av1c(sets).or(given),
            // A copied `vpcC` as it was, else one from the keyframe.
            VideoCodec::Vp9 | VideoCodec::Vp8 => given.filter(|c| c.len() >= 12 && c[0] == 1).or_else(|| {
                let mut config = bitstream::vpcc(cfg.width, cfg.height, cfg.fps);
                if let Some((profile, depth)) = bitstream::vp_format(cfg.codec, key) {
                    config[4] = profile;
                    config[6] = depth << 4 | (config[6] & 0x0f);
                }
                Some(config)
            }),
            // The sequence header and its extensions.
            VideoCodec::Mpeg2 => crate::mpeg2::sequence_headers(key).or(given),
            // The profile's code, which names the sample entry.
            VideoCodec::ProRes => given.filter(|c| crate::prores::is_prores(c)),
            // The field order, if the source gave it.
            VideoCodec::Mjpeg => Some(given.unwrap_or_default()),
        }
        .ok_or(Error::Unsupported("the first keyframe had no parameter sets".into()));
        let config = if self.audio_only { Vec::new() } else { config? };

        let mut b = Boxes::default();
        let ftyp = b.open(b"ftyp");
        b.raw(b"isom");
        b.u32(0x200);
        for brand in [b"isom", b"iso6", b"iso2", b"mp41"] {
            b.raw(brand);
        }
        if cfg.codec == VideoCodec::Av1 {
            b.raw(b"av01");
        }
        b.close(ftyp);

        let moov = b.open(b"moov");
        let mvhd = b.full(b"mvhd", 0, 0);
        b.u32(0);
        b.u32(0);
        b.u32(1000);
        b.u32(0);
        b.u32(0x0001_0000);
        b.u16(0x0100);
        b.zeros(10);
        matrix(&mut b);
        b.zeros(24);
        b.u32(audio_track_id(cfg.audio.len()));
        b.close(mvhd);

        // Video track.
        let trak = b.open(b"trak");
        tkhd(&mut b, VIDEO_TRACK, 3, 0, false, cfg.width, cfg.height);
        if delay + cfg.trim > 0 {
            edit(&mut b, rescale(delay + cfg.trim, self.video_scale) as u32);
        }
        let mdia = b.open(b"mdia");
        mdhd(&mut b, self.video_scale);
        hdlr(&mut b, b"vide", "VideoHandler");
        let minf = b.open(b"minf");
        let vmhd = b.full(b"vmhd", 0, 1);
        b.zeros(8);
        b.close(vmhd);
        dinf(&mut b);
        let stbl = b.open(b"stbl");
        let stsd = b.full(b"stsd", 0, 0);
        b.u32(1);
        let entry = b.open(match cfg.codec {
            VideoCodec::H264 => b"avc1",
            VideoCodec::Hevc => b"hvc1",
            VideoCodec::Av1 => b"av01",
            VideoCodec::Vp9 => b"vp09",
            VideoCodec::Vp8 => b"vp08",
            VideoCodec::Mpeg2 => b"mp4v",
            VideoCodec::ProRes => config.as_chunks().0.first().unwrap_or(b"apcn"),
            VideoCodec::Mjpeg => b"jpeg",
        });
        b.zeros(6);
        b.u16(1);
        b.zeros(16);
        b.u16(cfg.width as u16);
        b.u16(cfg.height as u16);
        b.u32(0x0048_0000);
        b.u32(0x0048_0000);
        b.u32(0);
        b.u16(1);
        b.zeros(32);
        b.u16(0x0018);
        b.u16(0xffff);
        if cfg.codec == VideoCodec::Mpeg2 {
            // MPEG-1 or MPEG-2 Main video, as a visual stream.
            let object = if crate::mpeg2::is_mpeg1(&config) { 0x6a } else { 0x61 };
            esds(&mut b, object, 0x11, 0, Some(&config));
        } else if cfg.codec == VideoCodec::Mjpeg {
            // Two fields a frame, in the order given.
            let detail = match config.as_slice() {
                crate::mjpeg::TOP_FIRST => Some(1),
                crate::mjpeg::BOTTOM_FIRST => Some(6),
                _ => None,
            };
            if let Some(detail) = detail {
                let fiel = b.open(b"fiel");
                b.raw(&[2, detail]);
                b.close(fiel);
            }
        } else if cfg.codec != VideoCodec::ProRes {
            let decoder = b.open(match cfg.codec {
                VideoCodec::H264 => b"avcC",
                VideoCodec::Hevc => b"hvcC",
                VideoCodec::Av1 => b"av1C",
                _ => b"vpcC",
            });
            b.raw(&config);
            b.close(decoder);
        }
        // BT.709, limited range; JPEG's full-range BT.601 YCbCr.
        let colr = b.open(b"colr");
        b.raw(b"nclx");
        if cfg.codec == VideoCodec::Mjpeg {
            b.u16(2);
            b.u16(2);
            b.u16(6);
            b.u8(0x80);
        } else {
            b.u16(1);
            b.u16(1);
            b.u16(1);
            b.u8(0);
        }
        b.close(colr);
        b.close(entry);
        b.close(stsd);
        empty_tables(&mut b);
        b.close(stbl);
        b.close(minf);
        b.close(mdia);
        b.close(trak);
        if self.audio_only {
            b.data.truncate(trak);
        }

        for (i, audio) in cfg.audio.iter().enumerate() {
            let trak = b.open(b"trak");
            // Only the first audio track plays by default; the rest are alternates.
            let flags = if i == 0 { 3 } else { 2 };
            tkhd(&mut b, audio_track_id(i), flags, 1, true, 0, 0);
            let skip = audio.delay + rescale(cfg.trim, audio.sample_rate) as u32;
            if skip > 0 {
                edit(&mut b, skip);
            }
            let mdia = b.open(b"mdia");
            mdhd(&mut b, audio.sample_rate);
            hdlr(&mut b, b"soun", &audio.name);
            let minf = b.open(b"minf");
            let smhd = b.full(b"smhd", 0, 0);
            b.u32(0);
            b.close(smhd);
            dinf(&mut b);
            let stbl = b.open(b"stbl");
            let stsd = b.full(b"stsd", 0, 0);
            b.u32(1);
            let pcm = crate::demuxer::pcm_format(&audio.config);
            let entry = b.open(match audio.codec {
                AudioCodec::Aac | AudioCodec::HeAac | AudioCodec::HeAacV2 | AudioCodec::Mp3 => b"mp4a",
                // Only ever on the way to Matroska, as object type 0xDD.
                AudioCodec::Vorbis => b"mp4a",
                AudioCodec::Opus => b"Opus",
                AudioCodec::Flac => b"fLaC",
                AudioCodec::Pcm if pcm.is_some_and(|(_, float)| float) => b"fpcm",
                AudioCodec::Pcm => b"ipcm",
                AudioCodec::Alac => b"alac",
                // Without the box a source MP4 gave, only on the way to
                // Matroska or MPEG-TS, which don't need it.
                AudioCodec::Ac3 => b"ac-3",
                AudioCodec::Eac3 => b"ec-3",
                // The sample entry by the stream construction the box tells.
                AudioCodec::Dts => match audio.config.get(13).map(|b| b >> 1 & 0x1f) {
                    None | Some(1 | 2 | 4) => b"dtsc",
                    Some(17) => b"dtsl",
                    Some(18) => b"dtse",
                    Some(_) => b"dtsh",
                },
            });
            b.zeros(6);
            b.u16(1);
            b.zeros(8);
            b.u16(audio.channels as u16);
            // FLAC's sample size as its STREAMINFO says.
            let flac = (audio.codec == AudioCodec::Flac).then(|| crate::flac::StreamInfo::parse(&audio.config));
            b.u16(flac.flatten().map_or(16, |info| info.bits) as u16);
            b.u32(0);
            b.u32(audio.sample_rate << 16);
            match audio.codec {
                AudioCodec::Aac | AudioCodec::HeAac | AudioCodec::HeAacV2 => {
                    esds(&mut b, 0x40, 0x15, audio.bitrate, Some(&audio.config));
                }
                // MPEG-1 audio; layers 1 and 2 as MPEG-4 audio object types 32
                // and 33, which say the layer.
                AudioCodec::Mp3 => match mpeg_audio_config(audio) {
                    Some(config) => esds(&mut b, 0x40, 0x15, audio.bitrate, Some(&config)),
                    None => esds(&mut b, 0x6b, 0x15, audio.bitrate, None),
                },
                AudioCodec::Opus => dops(&mut b, &audio.config),
                AudioCodec::Pcm => {
                    // Little endian, and the sample size.
                    let pcmc = b.full(b"pcmC", 0, 0);
                    b.u8(1);
                    b.u8(pcm.map_or(16, |(bits, _)| bits) as u8);
                    b.close(pcmc);
                }
                AudioCodec::Alac => {
                    let alac = b.full(b"alac", 0, 0);
                    b.raw(&audio.config);
                    b.close(alac);
                }
                AudioCodec::Vorbis => esds(&mut b, 0xdd, 0x15, audio.bitrate, Some(&audio.config)),
                AudioCodec::Ac3 | AudioCodec::Eac3 | AudioCodec::Dts if audio.config.is_empty() => {}
                AudioCodec::Ac3 | AudioCodec::Eac3 => {
                    let specific = b.open(if audio.codec == AudioCodec::Ac3 { b"dac3" } else { b"dec3" });
                    b.raw(&audio.config);
                    b.close(specific);
                }
                AudioCodec::Dts => {
                    let specific = b.open(b"ddts");
                    b.raw(&audio.config);
                    b.close(specific);
                }
                AudioCodec::Flac => {
                    let dfla = b.full(b"dfLa", 0, 0);
                    // The last metadata block: STREAMINFO.
                    b.u32(0x8000_0000 | audio.config.len() as u32);
                    b.raw(&audio.config);
                    b.close(dfla);
                }
            }
            b.close(entry);
            b.close(stsd);
            empty_tables(&mut b);
            b.close(stbl);
            b.close(minf);
            b.close(mdia);
            let udta = b.open(b"udta");
            let name = b.open(b"name");
            b.raw(audio.name.as_bytes());
            b.close(name);
            b.close(udta);
            b.close(trak);
        }

        let mvex = b.open(b"mvex");
        let tracks = (0..=cfg.audio.len()).map(|i| VIDEO_TRACK + i as u32);
        for track in tracks.filter(|&t| t != VIDEO_TRACK || !self.audio_only) {
            let trex = b.full(b"trex", 0, 0);
            b.u32(track);
            b.u32(1);
            b.u32(0);
            b.u32(0);
            b.u32(0);
            b.close(trex);
        }
        b.close(mvex);
        b.close(moov);
        let mut outputs = self.outputs.lock().unwrap();
        outputs.set_stream_info(StreamInfo {
            codec: cfg.codec,
            width: cfg.width,
            height: cfg.height,
            fps: cfg.fps,
            video_kbps: cfg.kbps,
            video_config: config,
            audio: cfg.audio.clone(),
        });
        outputs.init(b.data)
    }

    fn fragment(&mut self, video: &[VideoSample], end: i64, audio: &[AudioPart]) -> Result<()> {
        if video.is_empty() && audio.is_empty() {
            return Ok(());
        }
        self.sequence += 1;
        let scale = self.video_scale;
        let video_times: Vec<i64> = video.iter().map(|s| rescale(s.dts, scale).max(0)).collect();

        let mut b = Boxes::default();
        let moof = b.open(b"moof");
        let mfhd = b.full(b"mfhd", 0, 0);
        let sequence_at = b.data.len();
        b.u32(self.sequence);
        b.close(mfhd);
        let mut times = Vec::new();
        let mut padding = Vec::new();

        // Where each trun's data offset goes, and the bytes before its data in the mdat.
        let mut offsets: Vec<(usize, usize)> = Vec::new();
        let mut data_bytes = 0usize;
        if !video.is_empty() {
            let traf = b.open(b"traf");
            let tfhd = b.full(b"tfhd", 0, 0x02_0000);
            b.u32(VIDEO_TRACK);
            b.close(tfhd);
            let tfdt = b.full(b"tfdt", 1, 0);
            times.push((b.data.len(), scale, VIDEO_TRACK));
            b.u64(video_times[0] as u64);
            b.close(tfdt);
            // data offset, duration, size, flags, composition offset.
            let trun = b.full(b"trun", 1, 0x0001 | 0x0100 | 0x0200 | 0x0400 | 0x0800);
            b.u32(video.len() as u32);
            offsets.push((b.data.len(), data_bytes));
            b.u32(0);
            let end_time = rescale(end, scale).max(0);
            for (i, sample) in video.iter().enumerate() {
                let next = video_times.get(i + 1).copied().unwrap_or(end_time);
                b.u32((next - video_times[i]).max(1) as u32);
                b.u32(sample.data.len() as u32);
                b.u32(if sample.key { 0x0200_0000 } else { 0x0101_0000 });
                b.i32((rescale(sample.pts, scale) - rescale(sample.dts, scale)) as i32);
            }
            b.close(trun);
            b.close(traf);
            data_bytes += video.iter().map(|s| s.data.len()).sum::<usize>();
        }
        for part in audio {
            let traf = b.open(b"traf");
            let tfhd = b.full(b"tfhd", 0, 0x02_0000);
            b.u32(part.track);
            b.close(tfhd);
            let tfdt = b.full(b"tfdt", 1, 0);
            times.push((b.data.len(), part.rate, part.track));
            b.u64(part.time);
            b.close(tfdt);
            let trun = b.full(b"trun", 0, 0x0001 | 0x0100 | 0x0200);
            b.u32(part.packets.len() as u32);
            offsets.push((b.data.len(), data_bytes));
            b.u32(0);
            for (i, (packet, samples, pad)) in part.packets.iter().enumerate() {
                b.u32(*samples);
                b.u32(packet.data.len() as u32);
                if *pad > 0 {
                    padding.push((part.track, i as u32, *pad));
                }
            }
            b.close(trun);
            b.close(traf);
            data_bytes += part.packets.iter().map(|(p, ..)| p.data.len()).sum::<usize>();
        }
        b.close(moof);

        let moof_size = b.data.len() as u32;
        for (at, before) in offsets {
            b.data[at..at + 4].copy_from_slice(&(moof_size + 8 + before as u32).to_be_bytes());
        }

        b.u32((8 + data_bytes) as u32);
        b.raw(b"mdat");
        let moof_len = b.data.len() - 8;
        let mut data = b.data;
        data.reserve(data_bytes);
        for sample in video {
            data.extend_from_slice(&sample.data);
        }
        let mut audio_samples = 0;
        // Audio alone keeps its timeline from 0, where the recording starts.
        let mut start = if self.audio_only { 0 } else { video.first().map_or(i64::MAX, |s| s.dts) };
        for part in audio {
            for (packet, ..) in &part.packets {
                data.extend_from_slice(&packet.data);
            }
            audio_samples += part.packets.len() as u64;
            start = start.min((part.time as i128 * HNS_PER_SEC as i128 / part.rate as i128) as i64);
        }
        let key = self.audio_only || video.first().is_some_and(|s| s.key);
        let fragment = Fragment { data, moof_len, sequence_at, times, start, end, key, padding };
        let mut outputs = self.outputs.lock().unwrap();
        outputs.fragment(fragment)?;
        self.stats.bytes.store(outputs.file_bytes(), Ordering::Relaxed);
        drop(outputs);
        self.stats.video_samples.fetch_add(video.len() as u64, Ordering::Relaxed);
        self.stats.audio_samples.fetch_add(audio_samples, Ordering::Relaxed);
        Ok(())
    }

    /// Finishes the open file and the stream, if any. `audio`'s padding at
    /// the end of each track is hidden where the file can say so.
    fn finish(self, audio: &[AudioQueue]) -> Result<()> {
        let stream = self.outputs.lock().unwrap().take_stream();
        if let Some(stream) = stream {
            let stats = stream.finish();
            self.outputs.lock().unwrap().ended_stream = Some(stats);
        }
        let file = self.outputs.lock().unwrap().take_file();
        if let Some(mut file) = file {
            for (i, queue) in audio.iter().enumerate() {
                file.pad_end(audio_track_id(i), queue.padding);
            }
            self.stats.bytes.store(file.finish()?, Ordering::Relaxed);
        }
        Ok(())
    }
}

/// `mfra` with a `tfra` over `track`, the video's or the first audio's:
/// `(decode time, moof offset)` per fragment.
pub(crate) fn mfra(track: u32, index: &[(u64, u64)]) -> Vec<u8> {
    let mut b = Boxes::default();
    let mfra = b.open(b"mfra");
    let tfra = b.full(b"tfra", 1, 0);
    b.u32(track);
    // 1-byte traf, trun and sample numbers.
    b.u32(0);
    b.u32(index.len() as u32);
    for &(time, offset) in index {
        b.u64(time);
        b.u64(offset);
        b.u8(1);
        b.u8(1);
        b.u8(1);
    }
    b.close(tfra);
    let mfro = b.full(b"mfro", 0, 0);
    let size_at = b.data.len();
    b.u32(0);
    b.close(mfro);
    b.close(mfra);
    let total = b.data.len() as u32;
    b.data[size_at..size_at + 4].copy_from_slice(&total.to_be_bytes());
    b.data
}

#[derive(Default)]
pub(crate) struct Boxes {
    pub data: Vec<u8>,
}

impl Boxes {
    pub fn open(&mut self, kind: &[u8; 4]) -> usize {
        let at = self.data.len();
        self.data.extend_from_slice(&[0, 0, 0, 0]);
        self.data.extend_from_slice(kind);
        at
    }

    pub fn full(&mut self, kind: &[u8; 4], version: u8, flags: u32) -> usize {
        let at = self.open(kind);
        self.u32(((version as u32) << 24) | flags);
        at
    }

    pub fn close(&mut self, at: usize) {
        let size = (self.data.len() - at) as u32;
        self.data[at..at + 4].copy_from_slice(&size.to_be_bytes());
    }

    pub fn raw(&mut self, bytes: &[u8]) {
        self.data.extend_from_slice(bytes);
    }

    pub fn zeros(&mut self, n: usize) {
        self.data.resize(self.data.len() + n, 0);
    }

    pub fn u8(&mut self, v: u8) {
        self.data.push(v);
    }

    pub fn u16(&mut self, v: u16) {
        self.raw(&v.to_be_bytes());
    }

    pub fn u32(&mut self, v: u32) {
        self.raw(&v.to_be_bytes());
    }

    pub fn i32(&mut self, v: i32) {
        self.raw(&v.to_be_bytes());
    }

    pub fn u64(&mut self, v: u64) {
        self.raw(&v.to_be_bytes());
    }
}

fn matrix(b: &mut Boxes) {
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        b.u32(v);
    }
}

/// `flags`: 1 enabled, 2 in the movie.
pub(crate) fn tkhd(b: &mut Boxes, track: u32, flags: u32, group: u16, audio: bool, width: u32, height: u32) {
    let tkhd = b.full(b"tkhd", 0, flags);
    b.u32(0);
    b.u32(0);
    b.u32(track);
    b.u32(0);
    b.u32(0);
    b.zeros(8);
    b.u16(0);
    b.u16(group);
    b.u16(if audio { 0x0100 } else { 0 });
    b.u16(0);
    matrix(b);
    b.u32(width << 16);
    b.u32(height << 16);
    b.close(tkhd);
}

fn mdhd(b: &mut Boxes, timescale: u32) {
    let mdhd = b.full(b"mdhd", 0, 0);
    b.u32(0);
    b.u32(0);
    b.u32(timescale);
    b.u32(0);
    // "und"
    b.u16(0x55c4);
    b.u16(0);
    b.close(mdhd);
}

pub(crate) fn hdlr(b: &mut Boxes, kind: &[u8; 4], name: &str) {
    let hdlr = b.full(b"hdlr", 0, 0);
    b.u32(0);
    b.raw(kind);
    b.zeros(12);
    b.raw(name.as_bytes());
    b.u8(0);
    b.close(hdlr);
}

pub(crate) fn dinf(b: &mut Boxes) {
    let dinf = b.open(b"dinf");
    let dref = b.full(b"dref", 0, 0);
    b.u32(1);
    // Self-contained.
    let url = b.full(b"url ", 0, 1);
    b.close(url);
    b.close(dref);
    b.close(dinf);
}

pub(crate) fn empty_tables(b: &mut Boxes) {
    for kind in [b"stts", b"stsc", b"stco"] {
        let table = b.full(kind, 0, 0);
        b.u32(0);
        b.close(table);
    }
    let stsz = b.full(b"stsz", 0, 0);
    b.u32(0);
    b.u32(0);
    b.close(stsz);
}

/// An edit list that starts presentation `media_time` into the media; 0
/// duration means all fragments.
pub(crate) fn edit(b: &mut Boxes, media_time: u32) {
    let edts = b.open(b"edts");
    let elst = b.full(b"elst", 0, 0);
    b.u32(1);
    b.u32(0);
    b.u32(media_time);
    b.u32(0x0001_0000);
    b.close(elst);
    b.close(edts);
}

/// `dOps` from an `OpusHead`.
fn dops(b: &mut Boxes, head: &[u8]) {
    let dops = b.open(b"dOps");
    b.u8(0);
    b.u8(head.get(9).copied().unwrap_or(2));
    b.u16(u16::from_le_bytes([head.get(10).copied().unwrap_or(0), head.get(11).copied().unwrap_or(0)]));
    b.u32(u32::from_le_bytes(head.get(12..16).and_then(|r| r.try_into().ok()).unwrap_or([0x80, 0xbb, 0, 0])));
    b.u16(u16::from_le_bytes([head.get(16).copied().unwrap_or(0), head.get(17).copied().unwrap_or(0)]));
    // The mapping family, and the stream counts and channel mapping of the others.
    match head.get(18..) {
        Some([family, table @ ..]) if *family != 0 && table.len() >= 2 => {
            b.u8(*family);
            b.raw(table);
        }
        _ => b.u8(0),
    }
    b.close(dops);
}

/// An `esds` with one decoder configuration: `object` type, `stream`
/// type byte and the decoder's specific information.
fn esds(b: &mut Boxes, object: u8, stream: u8, bitrate: u32, info: Option<&[u8]>) {
    // A size in one byte, else in four of seven bits each.
    let width = |len: usize| if len < 0x80 { 1 } else { 4 };
    let size = |b: &mut Boxes, len: usize| {
        if len >= 0x80 {
            b.raw(&[0x80 | (len >> 21) as u8 & 0x7f, 0x80 | (len >> 14) as u8 & 0x7f, 0x80 | (len >> 7) as u8 & 0x7f]);
        }
        b.u8(len as u8 & 0x7f);
    };
    let esds = b.full(b"esds", 0, 0);
    let decoder_len = 13 + info.map_or(0, |i| 1 + width(i.len()) + i.len());
    b.u8(0x03);
    size(b, 3 + 1 + width(decoder_len) + decoder_len + 3);
    b.u16(0);
    b.u8(0);
    b.u8(0x04);
    size(b, decoder_len);
    b.u8(object);
    b.u8(stream);
    b.raw(&[0, 0, 0]);
    b.u32(bitrate);
    b.u32(bitrate);
    if let Some(info) = info {
        b.u8(0x05);
        size(b, info.len());
        b.raw(info);
    }
    b.u8(0x06);
    b.u8(1);
    b.u8(2);
    b.close(esds);
}

/// The AudioSpecificConfig of MPEG-1/2 layer 1 or 2 audio, whose `config`
/// is a frame header; `None` for layer 3.
fn mpeg_audio_config(audio: &AudioTrack) -> Option<Vec<u8>> {
    let layer = 4 - (audio.config.get(1)? >> 1 & 3);
    if !(1..=2).contains(&layer) {
        return None;
    }
    const RATES: [u32; 12] =
        [96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025, 8_000];
    let index = RATES.iter().position(|&r| r == audio.sample_rate)? as u32;
    // Object type 31 then 32 or 33 past it, the rate, the channels, and no extension.
    let bits = 31 << 15 | (layer as u32 - 1) << 9 | index << 5 | audio.channels.min(2) << 1;
    Some(vec![(bits >> 12) as u8, (bits >> 4) as u8, (bits << 4) as u8])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mp2_is_told_by_its_object_type() {
        let header = vec![0xff, 0xfd, 0xa4, 0xc0];
        let track = AudioTrack {
            name: String::new(),
            codec: AudioCodec::Mp3,
            frame: 1152,
            sample_rate: 48_000,
            channels: 1,
            bitrate: 0,
            config: header,
            delay: 0,
        };
        let config = mpeg_audio_config(&track).unwrap();
        assert_eq!(config, [0xf8, 0x26, 0x20]);
        let mut b = Boxes::default();
        esds(&mut b, 0x40, 0x15, 0, Some(&config));
        assert_eq!(crate::demux::audio_config(&b.data[12..]), Some((0x40, config)));
        // A sequence header past 127 bytes takes longer sizes.
        let mut b = Boxes::default();
        esds(&mut b, 0x61, 0x11, 0, Some(&[7; 200]));
        assert_eq!(crate::demux::audio_config(&b.data[12..]), Some((0x61, vec![7; 200])));
        let mp3 = AudioTrack { config: vec![0xff, 0xfb, 0xa4, 0xc0], ..track };
        assert!(mpeg_audio_config(&mp3).is_none());
    }
}
