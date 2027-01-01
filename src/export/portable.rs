//! Exporting on macOS and Linux: the video decoded by the GPU's or the CPU's
//! decoder, cropped, turned, scaled and watermarked on the CPU, and encoded
//! by the GPU's encoder or a CPU one; each audio track decoded, cut, brought
//! to a loudness and encoded, or copied, on a thread of its own.

use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::sound::SoundOut;
use super::{container_for, output_size, Export, ExportStats, Rotation};
use crate::clock::HNS_PER_SEC;
use crate::codec::AudioCodec;
use crate::error::{Error, Result};
use crate::frame::{limit_range, turn_plane, Overlay, Scaler};
use crate::loudness::{Limiter, LoudnessMeter};
use crate::media;
use crate::mux::{self, AudioTrack, MuxConfig, MuxMsg, MuxStats, Packet};
use crate::output::Outputs;
use crate::tuning::Encoder;
use crate::video_decode::DecodedFrame;
use crate::video_reader::{open_demuxer, VideoReader};
use crate::{AudioDecoder, Demuxer, Track, TrackKind};

/// The sound of an export: 48 kHz stereo, as on Windows.
const SAMPLE_RATE: u32 = 48_000;
const CHANNELS: u32 = 2;

impl Export {
    pub(super) fn export(self, mut progress: impl FnMut(f64) -> bool) -> Result<ExportStats> {
        let began = Instant::now();
        let info = media::probe(&self.source)?;
        let source_video = info.video.clone().ok_or(Error::Unsupported("the source has no video".into()))?;
        let duration = (info.duration.as_nanos() / 100) as i64;
        let (start, end) = match &self.range {
            Some(range) => ((range.start.as_nanos() / 100) as i64, ((range.end.as_nanos() / 100) as i64).min(duration)),
            None => (0, duration),
        };
        if end <= start {
            return Err(Error::Unsupported("an empty range".into()));
        }
        let fps = source_video.fps.round().max(1.0) as u32;
        let (mut shown_w, mut shown_h) = match self.crop {
            Some((x, y, w, h)) => {
                let (x, y) = (x.min(source_video.width.saturating_sub(2)), y.min(source_video.height.saturating_sub(2)));
                (w.clamp(2, source_video.width - x), h.clamp(2, source_video.height - y))
            }
            None => (source_video.width, source_video.height),
        };
        let turns = self.rotation.map_or(0, Rotation::turns);
        if turns % 2 == 1 {
            (shown_w, shown_h) = (shown_h, shown_w);
        }
        let (width, height) = output_size(shown_w, shown_h, self.max_height);
        let container = match self.container {
            Some(container) => container,
            None => container_for(&self.target)?,
        };

        let tracks: Vec<Track> =
            open_demuxer(&self.source)?.tracks().iter().filter(|t| matches!(t.kind, TrackKind::Audio { .. })).cloned().collect();
        // Tracks already in the codec asked for, whose sound nothing changes,
        // are copied; the others are encoded.
        let copies: Vec<bool> = tracks.iter().map(|t| self.loudness.is_none() && copies_as(t, self.audio_codec)).collect();
        let encoded = self.audio_codec;
        container.check(self.codec, (!tracks.is_empty()).then_some(encoded))?;
        if copies.iter().any(|&c| c) {
            container.check(self.codec, Some(AudioCodec::Aac))?;
        }

        let mut video = VideoReader::open(&self.source, self.decoder)?;
        let origin = video.origin();

        // Audio tracks each decode and encode on a thread of their own; the
        // encoders are made first, as the file header describes them.
        let names = info.audio.iter().map(|a| a.name.clone()).collect::<Vec<_>>();
        let mut audio_threads = Vec::new();
        let mut audio_tracks = Vec::new();
        let mut go_tx = Vec::new();
        for (index, (track, copy)) in tracks.into_iter().zip(copies).enumerate() {
            let name = names.get(index).cloned().flatten().unwrap_or_else(|| format!("Track {}", index + 1));
            let (go, go_rx) = mpsc::channel::<SyncSender<MuxMsg>>();
            go_tx.push(go);
            let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<AudioTrack>>(1);
            let (source, codec, kbps, loudness) = (self.source.clone(), self.audio_codec, self.audio_kbps, self.loudness);
            audio_threads.push(std::thread::spawn(move || -> Result<()> {
                let cut = Cut { path: &source, track: &track, origin, range: (start, end) };
                let job = if copy {
                    cut.copy_start().map(|(described, first)| (described, Job::Copy(first)))
                } else {
                    SoundOut::new(codec, SAMPLE_RATE, CHANNELS, kbps).map(|encoder| (encoder.track(&name), Job::Encode(encoder)))
                };
                let job = match job {
                    Ok((mut described, job)) => {
                        described.name = name;
                        let _ = ready_tx.send(Ok(described));
                        job
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return Ok(());
                    }
                };
                let Ok(mux) = go_rx.recv() else { return Ok(()) };
                let result = match job {
                    Job::Copy(first) => cut.copy(first, index, &mux),
                    Job::Encode(encoder) => cut.encode(encoder, loudness, index, &mux),
                };
                let _ = mux.send(MuxMsg::AudioEnd(index));
                result
            }));
            audio_tracks.push(ready_rx.recv().map_err(|_| Error::Stopped("an audio track"))??);
        }

        let outputs = Arc::new(Mutex::new(Outputs::new(Some(self.target.clone()), container, None, None)?));
        let stats = Arc::new(MuxStats {
            bytes: AtomicU64::new(0),
            video_samples: AtomicU64::new(0),
            audio_samples: AtomicU64::new(0),
        });
        let (mux_tx, mux_rx) = mpsc::sync_channel::<MuxMsg>(fps as usize * 2 + 256);
        let mut encoder = VideoOut::open(&self, (width, height), fps, mux_tx.clone())?;
        let mut picture = Pipeline::new(self.crop, turns, (width, height), self.watermark.as_ref());
        let writer = {
            let (outputs, stats) = (outputs.clone(), stats.clone());
            let cfg = MuxConfig { codec: self.codec, kbps: self.rate.nominal_kbps(), width, height, fps, audio: audio_tracks, trim: 0 };
            std::thread::Builder::new()
                .name("telecine export writer".into())
                .spawn(move || mux::run(cfg, mux_rx, &outputs, &stats))
                .map_err(Error::Io)?
        };
        for go in go_tx {
            let _ = go.send(mux_tx.clone());
        }
        drop(mux_tx);

        let frame_hns = HNS_PER_SEC / fps as i64;
        let mut frames = 0u64;
        let mut cancelled = false;
        let mut last_time = -1;
        let video_result = std::thread::scope(|scope| -> Result<()> {
            if start > 0 {
                video.seek(start)?;
            }
            // Decoding runs beside the picture work and the encoder.
            let (decoded_tx, decoded_rx) = mpsc::sync_channel::<Result<DecodedFrame>>(4);
            scope.spawn(move || {
                loop {
                    let next = video.read().transpose();
                    let last = !matches!(next, Some(Ok(_)));
                    if next.is_none_or(|next| decoded_tx.send(next).is_err()) || last {
                        break;
                    }
                }
            });
            for decoded in decoded_rx {
                let decoded = decoded?;
                let time = decoded.time;
                if time >= end {
                    break;
                }
                // Frames before the cut decode only to reach it.
                if time + frame_hns / 2 < start {
                    continue;
                }
                let pts = (time - start).max(0).max(last_time + 1);
                last_time = pts;
                encoder.encode(picture.frame(&decoded)?, pts)?;
                frames += 1;
                if !progress((pts as f64 / (end - start) as f64).clamp(0.0, 1.0)) {
                    cancelled = true;
                    break;
                }
            }
            Ok(())
        });
        let finished = encoder.finish();
        let audio_result: Result<Vec<()>> =
            audio_threads.into_iter().map(|t| t.join().map_err(|_| Error::Stopped("an audio track"))?).collect();
        let written = writer.join().map_err(|_| Error::Stopped("the file writer"))?;
        video_result?;
        finished?;
        audio_result?;
        written?;
        if cancelled {
            return Err(Error::Stopped("the export (cancelled)"));
        }
        progress(1.0);
        let seconds = (end - start) as f64 / HNS_PER_SEC as f64;
        Ok(ExportStats {
            frames,
            duration: Duration::from_nanos((end - start) as u64 * 100),
            bytes: stats.bytes.load(std::sync::atomic::Ordering::Relaxed),
            width,
            height,
            speed: seconds / began.elapsed().as_secs_f64().max(1e-6),
        })
    }
}

/// Whether `track` is copied for `codec`: AAC-LC to AAC.
fn copies_as(track: &Track, codec: AudioCodec) -> bool {
    let TrackKind::Audio { codec: source, sample_rate, channels } = track.kind else { return false };
    // AudioSpecificConfig: the object type in the top five bits, 2 for LC.
    let lc = track.config.first().is_some_and(|b| b >> 3 == 2);
    codec == AudioCodec::Aac && source == AudioCodec::Aac && lc && sample_rate > 0 && channels > 0
}

/// What an audio track's thread does once the writer runs.
enum Job {
    /// Copies the packets from the one at this time on the packets' clock.
    Copy(i64),
    Encode(SoundOut),
}

/// One audio track's part of the export.
struct Cut<'a> {
    path: &'a Path,
    track: &'a Track,
    /// The packets' time of the video's first frame.
    origin: i64,
    /// 100 ns from the first frame.
    range: (i64, i64),
}

impl Cut<'_> {
    /// The file opened at a second before the cut, or at its start.
    fn open(&self) -> Result<Demuxer<std::io::BufReader<std::fs::File>>> {
        let mut demuxer = open_demuxer(self.path)?;
        if self.range.0 > 0 {
            // Decoders time their first output after a seek loosely: start a
            // second early, so that happens before the cut.
            match demuxer.seek((self.range.0 + self.origin - HNS_PER_SEC).max(self.origin)) {
                Ok(_) => {}
                // Read from the start instead.
                Err(Error::Unsupported(_)) => demuxer = open_demuxer(self.path)?,
                Err(err) => return Err(err),
            }
        }
        Ok(demuxer)
    }

    /// Decodes the part of the track inside the cut as 48 kHz stereo, with
    /// silence for gaps, as one sample count from the cut's start.
    fn read(&self, mut each: impl FnMut(&[f32]) -> Result<()>) -> Result<()> {
        let channels = CHANNELS as usize;
        let mut demuxer = self.open()?;
        let mut decoder = AudioDecoder::for_track(self.track, Some((SAMPLE_RATE, CHANNELS as u16)))?;
        let to_frames = |t: i64| (t as i128 * SAMPLE_RATE as i128 / HNS_PER_SEC as i128) as i64;
        let (first, last) = (to_frames(self.range.0), to_frames(self.range.1));
        let mut written = 0i64;
        let silence = vec![0f32; 4096 * channels];
        loop {
            let packet = demuxer.read()?;
            match &packet {
                Some(packet) if packet.track == self.track.id => {
                    decoder.set_audio_end(demuxer.tracks().iter().find(|t| t.id == self.track.id).and_then(|t| t.audio_end));
                    decoder.decode(&packet.data, packet.pts)?
                }
                Some(_) => continue,
                None => decoder.flush()?,
            }
            while let Some(decoded) = decoder.receive() {
                let at = to_frames(decoded.time - self.origin);
                if at >= last {
                    return Ok(());
                }
                // A gap in the source, or audio that starts after the cut: silence keeps the sync.
                let expected = first + written;
                if at > expected + 32 {
                    let mut gap = (at.min(last) - expected) as usize;
                    written += gap as i64;
                    while gap > 0 {
                        let piece = gap.min(4096);
                        each(&silence[..piece * channels])?;
                        gap -= piece;
                    }
                }
                let count = decoded.samples.len() as i64 / channels as i64;
                // The part inside the cut, on the output's own sample count so it has no gaps.
                let skip = (first + written - at).clamp(0, count);
                let take = (last - at).clamp(0, count);
                if take <= skip {
                    continue;
                }
                each(&decoded.samples[skip as usize * channels..take as usize * channels])?;
                written += take - skip;
            }
            if packet.is_none() {
                return Ok(());
            }
        }
    }

    /// Decodes, cuts and encodes the track, first measuring it if it is to
    /// be brought to a loudness.
    fn encode(&self, mut encoder: SoundOut, loudness: Option<f64>, index: usize, mux: &SyncSender<MuxMsg>) -> Result<()> {
        let mut limiter = None;
        if let Some(target) = loudness {
            let mut meter = LoudnessMeter::new(SAMPLE_RATE, CHANNELS);
            self.read(|samples| {
                meter.push(samples);
                Ok(())
            })?;
            if let Some(measured) = meter.integrated() {
                let gain = 10f64.powf(((target - measured).min(30.0)) / 20.0) as f32;
                limiter = Some(Limiter::new(SAMPLE_RATE, CHANNELS, gain, 10f32.powf(-1.0 / 20.0)));
            }
        }
        let mut packets = Vec::new();
        let mut limited = Vec::new();
        let send = |packets: &mut Vec<Packet>| -> Result<()> {
            for packet in packets.drain(..) {
                mux.send(MuxMsg::Audio(index, packet)).map_err(|_| Error::Stopped("the file writer"))?;
            }
            Ok(())
        };
        self.read(|samples| {
            match &mut limiter {
                Some(limiter) => {
                    limited.clear();
                    limiter.push(samples, &mut limited);
                    encoder.encode(&limited, &mut packets)?;
                }
                None => encoder.encode(samples, &mut packets)?,
            }
            send(&mut packets)
        })?;
        if let Some(limiter) = &mut limiter {
            limited.clear();
            limiter.finish(&mut limited);
            encoder.encode(&limited, &mut packets)?;
        }
        encoder.finish(&mut packets)?;
        send(&mut packets)
    }

    /// How a copied track is described, and the time of its first packet:
    /// the one before the packet the cut starts in, so the decoder has the
    /// overlap it needs; an edit list hides what comes before the cut.
    fn copy_start(&self) -> Result<(AudioTrack, i64)> {
        let TrackKind::Audio { sample_rate, channels, .. } = self.track.kind else {
            return Err(Error::Unsupported("not an audio track".into()));
        };
        let frame = 1024;
        let frame_hns = frame as i64 * HNS_PER_SEC / sample_rate as i64;
        let mut demuxer = self.open()?;
        let first = loop {
            let Some(packet) = demuxer.read()? else {
                return Err(Error::Unsupported("the audio track has nothing in the range".into()));
            };
            if packet.track != self.track.id {
                continue;
            }
            let time = packet.pts - self.origin;
            if time >= self.range.1 {
                return Err(Error::Unsupported("the audio track has nothing in the range".into()));
            }
            if time + frame_hns > self.range.0 - frame_hns {
                break packet;
            }
        };
        let skipped = self.range.0 - (first.pts - self.origin);
        let described = AudioTrack {
            name: String::new(),
            codec: AudioCodec::Aac,
            frame,
            sample_rate,
            channels: channels as u32,
            bitrate: 0,
            config: self.track.config.clone(),
            delay: (skipped.max(0) as i128 * sample_rate as i128 / HNS_PER_SEC as i128) as u32,
        };
        Ok((described, first.pts))
    }

    /// Copies the track's packets from the one at `base` to the end of the
    /// cut, timed from it.
    fn copy(&self, base: i64, index: usize, mux: &SyncSender<MuxMsg>) -> Result<()> {
        let mut demuxer = self.open()?;
        // Back to where `copy_start` stopped.
        while let Some(packet) = demuxer.read()? {
            if packet.track == self.track.id && packet.pts >= base {
                if packet.pts - self.origin >= self.range.1 {
                    break;
                }
                let pts = packet.pts - base;
                let packet = Packet { pts, dts: pts, key: true, data: packet.data };
                mux.send(MuxMsg::Audio(index, packet)).map_err(|_| Error::Stopped("the file writer"))?;
            }
        }
        Ok(())
    }
}

/// A decoded frame into the export's NV12: BT.709 limited range, cropped,
/// scaled, turned and watermarked.
struct Pipeline {
    crop: Option<(u32, u32, u32, u32)>,
    turns: u32,
    size: (u32, u32),
    overlay: Option<Overlay>,
    /// The source size the scalers were made for, and them.
    scalers: Option<((u32, u32), Scaler, Scaler)>,
    scaled: Vec<u8>,
    turned: Vec<u8>,
    range: Vec<u8>,
}

impl Pipeline {
    fn new(crop: Option<(u32, u32, u32, u32)>, turns: u32, size: (u32, u32), watermark: Option<&super::Watermark>) -> Self {
        let overlay = watermark.map(|watermark| {
            let (picture, place) = watermark.placed(size);
            Overlay::new(&picture, watermark.opacity, place)
        });
        Self { crop, turns, size, overlay, scalers: None, scaled: Vec::new(), turned: Vec::new(), range: Vec::new() }
    }

    /// The part of a `width` x `height` picture kept, on even numbers.
    fn area(&self, (width, height): (u32, u32)) -> (u32, u32, u32, u32) {
        match self.crop {
            Some((x, y, w, h)) => {
                let (x, y) = (x.min(width.saturating_sub(2)) & !1, y.min(height.saturating_sub(2)) & !1);
                (x, y, w.clamp(2, width - x) & !1, h.clamp(2, height - y) & !1)
            }
            None => (0, 0, width & !1, height & !1),
        }
    }

    fn frame(&mut self, frame: &DecodedFrame) -> Result<&[u8]> {
        let (source_w, source_h) = (frame.width, frame.height);
        let mut nv12 = crate::video_decode::nv12(frame);
        // Tone mapping leaves limited range; full range SDR goes there too.
        if frame.full_range && !frame.is_hdr() {
            self.range.clear();
            self.range.extend_from_slice(&nv12);
            limit_range(&mut self.range, source_w as usize * source_h as usize);
            nv12 = std::borrow::Cow::Borrowed(&self.range);
        }
        let (x, y, w, h) = self.area((source_w, source_h));
        let (out_w, out_h) = self.size;
        // Scaled before turning: the scalers' output is the turned size's other way round.
        let (scaled_w, scaled_h) = if self.turns % 2 == 1 { (out_h, out_w) } else { (out_w, out_h) };
        if self.scalers.as_ref().is_none_or(|(size, ..)| *size != (source_w, source_h)) {
            let luma = Scaler::new((w, h), (scaled_w, scaled_h), 1);
            let chroma = Scaler::new((w / 2, h / 2), (scaled_w / 2, scaled_h / 2), 2);
            self.scalers = Some(((source_w, source_h), luma, chroma));
        }
        let (_, luma, chroma) = self.scalers.as_mut().unwrap();
        let stride = source_w as usize;
        let plane = scaled_w as usize * scaled_h as usize;
        self.scaled.resize(plane * 3 / 2, 0);
        let (source_luma, source_chroma) = nv12.split_at(stride * source_h as usize);
        let (scaled_luma, scaled_chroma) = self.scaled.split_at_mut(plane);
        luma.run(source_luma, y as usize * stride + x as usize, stride, scaled_luma);
        chroma.run(source_chroma, y as usize / 2 * stride + x as usize, stride, scaled_chroma);
        let out = if self.turns.is_multiple_of(4) {
            &mut self.scaled
        } else {
            self.turned.resize(plane * 3 / 2, 0);
            let (turned_luma, turned_chroma) = self.turned.split_at_mut(plane);
            let (scaled_luma, scaled_chroma) = self.scaled.split_at(plane);
            turn_plane(scaled_luma, (scaled_w as usize, scaled_h as usize), 1, self.turns, turned_luma);
            turn_plane(scaled_chroma, (scaled_w as usize / 2, scaled_h as usize / 2), 2, self.turns, turned_chroma);
            &mut self.turned
        };
        if let Some(overlay) = &self.overlay {
            overlay.draw(out, out_w as usize, plane);
        }
        Ok(out)
    }
}

/// The video encoder of an export, taking tight NV12 frames.
struct VideoOut {
    kind: Kind,
    size: (u32, u32),
    mux: SyncSender<MuxMsg>,
    packets: Vec<Packet>,
}

enum Kind {
    #[cfg(target_os = "linux")]
    Linux(crate::linux::encoder::VideoEncoder),
    #[cfg(target_os = "macos")]
    VideoToolbox(crate::macos::video::VideoEncoder),
    #[cfg(target_os = "macos")]
    Cpu(crate::soft::SoftCodec),
}

/// The CPU encoder an [`Encoder`] names, and the codec it encodes.
#[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
fn cpu_encoder(encoder: Encoder) -> Option<(crate::soft::Library, crate::VideoCodec, crate::Preset)> {
    use crate::soft::Library;
    use crate::VideoCodec;
    match encoder {
        Encoder::Hardware => None,
        #[cfg(feature = "x264")]
        Encoder::X264(preset) => Some((Library::X264, VideoCodec::H264, preset)),
        #[cfg(feature = "x265")]
        Encoder::X265(preset) => Some((Library::X265, VideoCodec::Hevc, preset)),
        #[cfg(feature = "svt-av1")]
        Encoder::SvtAv1(preset) => Some((Library::Svt, VideoCodec::Av1, preset)),
    }
}

/// The CPU encoders' speed: the one asked for, else VP8's and VP9's from the tuning.
fn cpu_preset(export: &Export, asked: Option<crate::soft::Preset>) -> crate::soft::Preset {
    match asked {
        Some(preset) => preset,
        None if matches!(export.codec, crate::VideoCodec::Vp8 | crate::VideoCodec::Vp9) => {
            crate::soft::Preset::vpx(export.tuning.preset)
        }
        None => crate::soft::Preset::default(),
    }
}

impl VideoOut {
    fn open(export: &Export, (width, height): (u32, u32), fps: u32, mux: SyncSender<MuxMsg>) -> Result<Self> {
        let keyint = fps * 2;
        let rate = (export.rate, export.tuning.cbr_buffer_ms);
        #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
        let cpu = cpu_encoder(export.encoder);
        #[cfg(not(any(feature = "x264", feature = "x265", feature = "svt-av1")))]
        let cpu: Option<(crate::soft::Library, crate::VideoCodec, crate::soft::Preset)> = {
            let Encoder::Hardware = export.encoder;
            None
        };
        #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
        if let Some((library, codec, _)) = cpu
            && codec != export.codec
        {
            return Err(Error::Unsupported(format!("{} encodes {codec:?} only", library.name())));
        }
        #[cfg(target_os = "linux")]
        let kind = {
            use crate::linux::encoder::{EncoderSettings, VideoEncoder};
            let (encoder, _name) = VideoEncoder::open(&EncoderSettings {
                codec: export.codec,
                width,
                height,
                fps,
                keyint,
                rate,
                gpu: cpu.is_none(),
                preset: cpu_preset(export, cpu.map(|c| c.2)),
            })?;
            Kind::Linux(encoder)
        };
        #[cfg(target_os = "macos")]
        let kind = {
            let _ = rate;
            let gpu = cpu.is_none() && matches!(export.codec, crate::VideoCodec::H264 | crate::VideoCodec::Hevc);
            if gpu {
                let settings = crate::macos::video::VideoSettings {
                    codec: export.codec,
                    width,
                    height,
                    fps,
                    rate: export.rate,
                    keyframe_secs: 2,
                    nv12: true,
                };
                Kind::VideoToolbox(crate::macos::video::VideoEncoder::new(&settings, mux.clone())?)
            } else {
                Self::cpu(export, (width, height, fps, keyint), rate)?
            }
        };
        Ok(Self { kind, size: (width, height), mux, packets: Vec::new() })
    }

    /// A CPU encoder on macOS, for AV1, VP8 and VP9 or when one is asked for.
    #[cfg(target_os = "macos")]
    fn cpu(export: &Export, size: (u32, u32, u32, u32), rate: (crate::RateControl, u32)) -> Result<Kind> {
        use crate::soft::Library;
        let own = match export.codec {
            crate::VideoCodec::Vp8 => Some(Library::Vp8),
            crate::VideoCodec::Vp9 => Some(Library::Vp9),
            _ => None,
        };
        if let Some(library) = own.filter(|_| export.encoder == Encoder::Hardware) {
            let (width, height, fps, keyint) = size;
            let preset = cpu_preset(export, None);
            let codec = crate::soft::SoftCodec::new(library, width, height, fps, keyint, preset, rate)?;
            return Ok(Kind::Cpu(codec));
        }
        #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
        {
            let chosen = cpu_encoder(export.encoder).or(match export.codec {
                #[cfg(feature = "svt-av1")]
                crate::VideoCodec::Av1 => Some((crate::soft::Library::Svt, crate::VideoCodec::Av1, crate::Preset::default())),
                _ => None,
            });
            if let Some((library, _, preset)) = chosen {
                let (width, height, fps, keyint) = size;
                return Ok(Kind::Cpu(crate::soft::SoftCodec::new(library, width, height, fps, keyint, preset, rate)?));
            }
        }
        let _ = (size, rate);
        Err(Error::Unsupported(format!(
            "no encoder for {:?}: VideoToolbox encodes H.264 and HEVC, the svt-av1 feature AV1, the CPU VP8 and VP9",
            export.codec
        )))
    }

    /// Encodes tight NV12 of the export's size at `pts` (100 ns).
    fn encode(&mut self, nv12: &[u8], pts: i64) -> Result<()> {
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        if nv12.len() < width * height * 3 / 2 {
            return Err(Error::Unsupported("a frame smaller than the export".into()));
        }
        let (y, uv) = nv12.split_at(width * height);
        match &mut self.kind {
            #[cfg(target_os = "macos")]
            Kind::VideoToolbox(encoder) => {
                // Its packets go to the writer from its own thread.
                let _ = (y, uv);
                encoder.encode_nv12(nv12, width, self.size, pts)?
            }
            // SAFETY: Both planes are borrowed for the call.
            #[cfg(target_os = "linux")]
            Kind::Linux(encoder) => unsafe { encoder.encode(y.as_ptr(), width, uv.as_ptr(), width, pts, &mut self.packets) }?,
            // SAFETY: As above.
            #[cfg(target_os = "macos")]
            Kind::Cpu(encoder) => unsafe { encoder.encode(y.as_ptr(), width, uv.as_ptr(), width, pts, &mut self.packets) }?,
        }
        self.send()
    }

    fn send(&mut self) -> Result<()> {
        for packet in self.packets.drain(..) {
            self.mux.send(MuxMsg::Video(packet)).map_err(|_| Error::Stopped("the file writer"))?;
        }
        Ok(())
    }

    /// Sends what the encoder still holds.
    fn drain(&mut self) -> Result<()> {
        loop {
            let packet = match &mut self.kind {
                #[cfg(target_os = "linux")]
                Kind::Linux(encoder) => encoder.drain()?,
                #[cfg(target_os = "macos")]
                Kind::VideoToolbox(_) => None,
                #[cfg(target_os = "macos")]
                Kind::Cpu(encoder) => encoder.drain()?,
            };
            let Some(packet) = packet else { break };
            self.packets.push(packet);
        }
        self.send()
    }

    /// Takes what the encoder holds and ends the video track.
    fn finish(mut self) -> Result<()> {
        let drained = self.drain();
        match self.kind {
            // It ends the track itself.
            #[cfg(target_os = "macos")]
            Kind::VideoToolbox(encoder) => drained.and(encoder.finish()),
            #[allow(unreachable_patterns)]
            _ => {
                let _ = self.mux.send(MuxMsg::VideoEnd);
                drained
            }
        }
    }
}

#[cfg(all(test, target_os = "linux", feature = "x264"))]
mod run_tests {
    use std::path::PathBuf;

    use super::*;
    use crate::{Corner, Picture, RateControl, Watermark};

    /// The size, frame count and audio tracks of `path`, decoded with this
    /// crate's own demuxer and decoders.
    fn read_back(path: &Path) -> ((u32, u32), usize, Vec<AudioCodec>) {
        let mut reader = VideoReader::open(path, crate::Decoder::Cpu).unwrap();
        let mut frames = 0;
        let mut size = (0, 0);
        while let Some(frame) = reader.read().unwrap() {
            size = (frame.width, frame.height);
            frames += 1;
        }
        let demuxer = open_demuxer(path).unwrap();
        let audio = demuxer
            .tracks()
            .iter()
            .filter_map(|t| match t.kind {
                TrackKind::Audio { codec, .. } => Some(codec),
                _ => None,
            })
            .collect();
        (size, frames, audio)
    }

    // TC_EXPORT_SRC=<file> TC_EXPORT_DIR=<dir> cargo test --lib --no-default-features --features opus,x264 exports -- --ignored --nocapture
    /// Exports `TC_EXPORT_SRC` in several ways into `TC_EXPORT_DIR` with
    /// x264, and reads each back: cut, crop, turn, scale, watermark and
    /// loudness, and a cancel.
    #[test]
    #[ignore = "needs TC_EXPORT_SRC and TC_EXPORT_DIR"]
    fn exports() {
        let src = std::env::var("TC_EXPORT_SRC").unwrap();
        let dir = PathBuf::from(std::env::var("TC_EXPORT_DIR").unwrap());
        let info = media::probe(&src).unwrap();
        let video = info.video.unwrap();
        let cut = Duration::from_millis(5_500)..Duration::from_millis(12_250);
        let x264 = Encoder::X264(crate::Preset::Veryfast);
        let logo = Picture { width: 64, height: 32, pixels: (0..64 * 32).flat_map(|i| [40, 200, (i % 64 * 4) as u8, 160]).collect() };
        let jobs: Vec<(&str, Export, (u32, u32))> = vec![
            ("whole.mp4", Export::new(&src, dir.join("whole.mp4")).encoder(x264), (video.width, video.height)),
            ("cut.mp4", Export::new(&src, dir.join("cut.mp4")).range(cut.clone()).encoder(x264), (video.width, video.height)),
            (
                "cut_opus.mkv",
                Export::new(&src, dir.join("cut_opus.mkv")).range(cut.clone()).encoder(x264).audio_codec(AudioCodec::Opus),
                (video.width, video.height),
            ),
            (
                "crop_turn_scale.mp4",
                Export::new(&src, dir.join("crop_turn_scale.mp4"))
                    .range(cut.clone())
                    .encoder(x264)
                    .crop(100, 50, 640, 360)
                    .rotate(Rotation::Clockwise)
                    .max_height(480),
                (270, 480),
            ),
            (
                "watermark_loud.mp4",
                Export::new(&src, dir.join("watermark_loud.mp4"))
                    .range(cut.clone())
                    .encoder(x264)
                    .rate(RateControl::Quality(70))
                    .watermark(Watermark::new(logo).corner(Corner::TopRight).width(128).opacity(0.8))
                    .loudness(-14.0),
                (video.width, video.height),
            ),
            (
                "half_turn.ts",
                Export::new(&src, dir.join("half_turn.ts")).range(cut.clone()).encoder(x264).rotate(Rotation::HalfTurn).max_height(360),
                ((video.width * 360 / video.height) & !1, 360),
            ),
        ];
        for (name, job, size) in jobs {
            let mut calls = 0;
            let stats = job
                .run(|_| {
                    calls += 1;
                    true
                })
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let (read_size, frames, audio) = read_back(&dir.join(name));
            eprintln!("{name}: {stats:?} ({calls} progress calls), read back {read_size:?} {frames} frames, audio {audio:?}");
            assert_eq!((stats.width, stats.height), size, "{name}");
            assert_eq!(read_size, size, "{name}");
            assert_eq!(frames as u64, stats.frames, "{name}");
            assert_eq!(audio.len(), info.audio.len(), "{name}");
        }
        let cancelled = Export::new(&src, dir.join("cancelled.mp4")).encoder(x264).run(|done| done < 0.3);
        eprintln!("cancelled: {cancelled:?}, file left: {}", dir.join("cancelled.mp4").exists());
        assert!(matches!(cancelled, Err(Error::Stopped(_))));
        assert!(!dir.join("cancelled.mp4").exists());
    }
}
