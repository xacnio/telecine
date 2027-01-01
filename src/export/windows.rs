//! Exporting on the GPU: the crate's demuxer reads and `VideoDecoder`
//! decodes into textures (Media Foundation or NVDEC when asked for, or
//! for files the demuxer doesn't read), the video processor crops, turns,
//! scales and tone maps, and a GPU or CPU encoder encodes.

use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_SAMPLE_DESC};

use super::audio;
use super::timeline::Timeline;
use super::{container_for, output_size, Export, ExportStats, Rotation};
use crate::codec::AudioCodec;
use crate::clock::HNS_PER_SEC;
use crate::convert::{Converter, Samples, ToneMap};
use crate::encode::sound::SoundEncoder;
use crate::encode::video::VideoConfig;
use crate::encode::ActiveEncoder;
use crate::error::{Error, Result};
use crate::gpu::Gpu;
use crate::loudness::LoudnessMeter;
use crate::media;
use crate::mf;
use crate::mux::{self, AudioTrack, MuxConfig, MuxMsg, MuxStats, Packet};
use crate::nvdec::{Decoder, Nv12, NvdecReader};
use crate::output::Outputs;
use crate::overlay::{Fade, Overlay};
use crate::reader::{self, Frame, Reader, StreamKind};
use crate::recorder::describe;
use crate::video_reader::VideoReader;
use crate::{DecodedFrame, FrameReader};

pub(super) mod join;

impl Export {
    pub(super) fn export(self, mut progress: impl FnMut(f64) -> bool) -> Result<ExportStats> {
        let began = Instant::now();
        let info = media::probe(&self.source)?;
        let duration = (info.duration.as_nanos() / 100) as i64;
        let (start, end) = match &self.range {
            Some(range) => ((range.start.as_nanos() / 100) as i64, ((range.end.as_nanos() / 100) as i64).min(duration)),
            None => (0, duration),
        };
        if end <= start {
            return Err(Error::Unsupported("an empty range".into()));
        }
        if self.no_video {
            return self.export_sound(&info, (start, end), progress);
        }
        let source_video = info.video.clone().ok_or(Error::Unsupported("the source has no video".into()))?;
        let rate = self.output_rate(source_video.fps);
        let exact_fps = rate.map_or(source_video.fps, |(num, den)| num as f64 / den as f64).max(1.0);
        let fps = exact_fps.round().max(1.0) as u32;
        let length = ((end - start) as f64 / self.speed).round() as i64;
        let gpu = Gpu::new()?;
        let mut video = Video::open(&self.source, &gpu, self.decoder)?;
        // Pixels that aren't square become square ones.
        let aspect = video.pixel_aspect(&self.source)?;
        let (mut shown_w, mut shown_h) = match self.crop {
            Some((x, y, w, h)) => {
                let (x, y) = (x.min(source_video.width.saturating_sub(2)), y.min(source_video.height.saturating_sub(2)));
                (w.clamp(2, source_video.width - x), h.clamp(2, source_video.height - y))
            }
            None => (source_video.width, source_video.height),
        };
        if let Some((num, den)) = aspect {
            shown_w = ((shown_w as u64 * num as u64 + den as u64 / 2) / den as u64).max(2) as u32;
        }
        let turns = self.rotation.map_or(0, Rotation::turns);
        if turns % 2 == 1 {
            (shown_w, shown_h) = (shown_h, shown_w);
        }
        let (width, height) = output_size(shown_w, shown_h, self.max_height);
        let container = match self.container {
            Some(container) => container,
            None => container_for(&self.target)?,
        };
        let picture = (source_video.width, source_video.height);

        // The crate's demuxer and decoders read the audio, as on macOS and
        // Linux; Media Foundation only what the demuxer can't read.
        let names = info.audio.iter().map(|a| a.name.clone()).collect::<Vec<_>>();
        let settings = self.audio_settings();
        let replaced = self.added_audio.as_ref().is_some_and(|(_, replace)| *replace);
        let demuxed = self.no_audio || replaced || audio::audio_tracks(&self.source).is_ok();
        let mut audio = if demuxed {
            let origin = match &video {
                Video::Own(reader) => reader.origin(),
                _ => audio::video_origin(&self.source).unwrap_or(0),
            };
            let planned = self.planned_audio(&names, origin, (start, end), length)?;
            let copies = planned.iter().any(|p| matches!(&p.inputs[..], [i] if i.retimed && settings.copies(&i.track)));
            container.check(self.codec, (!planned.is_empty()).then_some(self.audio_codec))?;
            if copies {
                container.check(self.codec, Some(AudioCodec::Aac))?;
            }
            Audio::Own(audio::Tracks::open(planned, &settings, length)?)
        } else if self.added_audio.is_some() || self.mix_audio {
            return Err(Error::Unsupported("adding or mixing audio needs a source this crate's demuxer reads".into()));
        } else {
            container.check(self.codec, (!info.audio.is_empty()).then_some(self.audio_codec))?;
            // Audio times count from the first frame shown on Media Foundation's clock.
            let origin = media::first_shown(&self.source);
            Audio::Media(MediaAudio::open(&self, &names, origin, (start, end), length)?)
        };

        let outputs = Outputs::new(Some(self.target.clone()), container, None, None)?;
        let outputs = Arc::new(Mutex::new(outputs.with_metadata(self.file_metadata())));
        let stats = Arc::new(MuxStats {
            bytes: AtomicU64::new(0),
            video_samples: AtomicU64::new(0),
            audio_samples: AtomicU64::new(0),
        });
        let (mux_tx, mux_rx) = mpsc::sync_channel::<MuxMsg>(fps as usize * 2 + 256);
        let keyint = self.keyint(exact_fps);
        let (codec, rate_control, tuning) = (self.codec, self.rate, self.tuning);
        let config = VideoConfig { codec, width, height, fps, rate: rate_control, keyint, tuning };
        let encoder = ActiveEncoder::new(&gpu, self.encoder, &config, mux_tx.clone())?;
        let mut converter = Converter::new(&gpu, (width, height), fps, encoder.textures().to_vec())?;
        converter.set_view(self.crop, turns);
        converter.set_flip(self.flip);
        converter.set_pixel_aspect(aspect.unwrap_or((1, 1)));
        let overlay = match &self.watermark {
            Some(watermark) => {
                let (picture, place) = watermark.placed((width, height));
                Some(Overlay::new(&gpu, &picture, watermark.opacity, place, encoder.textures())?)
            }
            None => None,
        };
        let writer = {
            let (outputs, stats) = (outputs.clone(), stats.clone());
            let audio = audio.described();
            let kbps = self.rate.nominal_kbps();
            let cfg = MuxConfig { codec: self.codec, kbps, width, height, fps, video_config: Vec::new(), audio, trim: 0 };
            std::thread::Builder::new()
                .name("telecine export writer".into())
                .spawn(move || mux::run(cfg, mux_rx, &outputs, &stats))
                .map_err(Error::Io)?
        };
        audio.start(&mux_tx);
        drop(mux_tx);

        let frame_hns = (HNS_PER_SEC as f64 / source_video.fps.max(1.0)) as i64;
        let out_frame = (HNS_PER_SEC as f64 / exact_fps) as i64;
        let mut timeline = Timeline::new(start, self.speed, rate, length);
        let fades = self.fades_hns();
        let fade = match fades != (0, 0) {
            true => Some(Fade::new(&gpu, encoder.textures())?),
            false => None,
        };
        // The last picture as it was, to show again.
        let held = match rate {
            Some(_) => Some(copy_of(&gpu, &encoder.textures()[0])?),
            None => None,
        };
        let mut out = Out { gpu: &gpu, encoder: &encoder, fade: fade.as_ref(), held: held.as_ref(), frames: 0 };
        let mut uploaded: Uploaded = None;
        let mut readback = FrameReader::new();
        let mut tone_map: Option<ToneMap> = None;
        let mut cancelled = false;
        let mut last_time = None;
        let video_result = std::thread::scope(|scope| -> Result<()> {
            if start > 0 {
                video.seek(start)?;
            }
            // The CPU's decoding runs beside the rest, as on macOS and Linux.
            // GPU pictures stay here: their surfaces go back to the decoder
            // as the next ones are read.
            let (decoded_tx, decoded_rx) = mpsc::sync_channel::<Result<Sent>>(1);
            let mut direct = None;
            if !matches!(&video, Video::Own(reader) if reader.is_cpu()) {
                direct = Some(&mut video);
            } else if let Video::Own(reader) = &mut video {
                scope.spawn(move || {
                    loop {
                        let next = reader.read().transpose();
                        let last = !matches!(next, Some(Ok(_)));
                        if next.is_none_or(|next| decoded_tx.send(next.map(Sent)).is_err()) || last {
                            break;
                        }
                    }
                });
            }
            loop {
                let decoded = match &mut direct {
                    Some(video) => match video.read()? {
                        Some(decoded) => decoded,
                        None => break,
                    },
                    None => match decoded_rx.recv() {
                        Ok(next) => Decoded::Own(next?.0),
                        Err(_) => break,
                    },
                };
                let time = decoded.time();
                if time >= end {
                    break;
                }
                // Frames before the cut decode only to reach it.
                if time + frame_hns / 2 < start {
                    continue;
                }
                last_time = Some(time);
                let placed = timeline.place(time);
                for &pts in &placed.repeats {
                    out.repeat(pts, timeline.fade(pts, out_frame, fades))?;
                }
                let Some(&pts) = placed.times.last() else { continue };
                let (ticket, slot) = acquire(&encoder)?;
                let scratch = (&mut readback, &mut tone_map, &mut uploaded);
                convert_frame(&gpu, &mut converter, decoded, picture, slot, scratch)?;
                if let Some(overlay) = &overlay {
                    overlay.draw(slot)?;
                }
                out.submit(ticket, slot, &placed.times, |pts| timeline.fade(pts, out_frame, fades))?;
                if !progress((pts as f64 / length as f64).clamp(0.0, 1.0)) {
                    cancelled = true;
                    break;
                }
            }
            if !cancelled && let Some(time) = last_time {
                for pts in timeline.tail(time + frame_hns) {
                    out.repeat(pts, timeline.fade(pts, out_frame, fades))?;
                }
            }
            Ok(())
        });
        let frames = out.frames;
        let finished = encoder.finish();
        let audio_result = audio.join();
        let written = writer.join().map_err(|_| Error::Stopped("the file writer"))?;
        video_result?;
        finished?;
        audio_result?;
        written?;
        if cancelled {
            return Err(Error::Stopped("the export (cancelled)"));
        }
        progress(1.0);
        let seconds = length as f64 / HNS_PER_SEC as f64;
        Ok(ExportStats {
            frames,
            duration: Duration::from_nanos(length as u64 * 100),
            bytes: stats.bytes.load(std::sync::atomic::Ordering::Relaxed),
            width,
            height,
            speed: seconds / began.elapsed().as_secs_f64().max(1e-6),
        })
    }
}

/// Where the export's pictures go: kept to show again, darkened for a
/// fade, then encoded.
struct Out<'a> {
    gpu: &'a Gpu,
    encoder: &'a ActiveEncoder,
    fade: Option<&'a Fade>,
    held: Option<&'a ID3D11Texture2D>,
    frames: u64,
}

impl Out<'_> {
    /// Encodes the picture in `slot` at each of `times`, from the first;
    /// `level` says how bright it is at a time.
    fn submit(
        &mut self,
        ticket: crate::encode::Ticket,
        slot: usize,
        times: &[i64],
        level: impl Fn(i64) -> f32,
    ) -> Result<()> {
        let texture = &self.encoder.textures()[slot];
        if let Some(held) = self.held {
            unsafe { self.gpu.context.CopyResource(held, texture) };
        }
        self.darken(slot, level(times[0]))?;
        self.encoder.submit(ticket, times[0])?;
        self.frames += 1;
        for &pts in &times[1..] {
            self.repeat(pts, level(pts))?;
        }
        Ok(())
    }

    /// Encodes the picture kept again at `pts`, at `level`.
    fn repeat(&mut self, pts: i64, level: f32) -> Result<()> {
        let Some(held) = self.held else { return Ok(()) };
        let (ticket, slot) = acquire(self.encoder)?;
        unsafe { self.gpu.context.CopyResource(&self.encoder.textures()[slot], held) };
        self.darken(slot, level)?;
        self.encoder.submit(ticket, pts)?;
        self.frames += 1;
        Ok(())
    }

    fn darken(&self, slot: usize, level: f32) -> Result<()> {
        match self.fade {
            Some(fade) if level < 1.0 => fade.draw(slot, level),
            _ => Ok(()),
        }
    }
}

/// An empty texture like `texture`, to copy it into.
fn copy_of(gpu: &Gpu, texture: &ID3D11Texture2D) -> Result<ID3D11Texture2D> {
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    unsafe { texture.GetDesc(&mut desc) };
    desc.MiscFlags = 0;
    desc.CPUAccessFlags = 0;
    desc.Usage = D3D11_USAGE_DEFAULT;
    let mut made = None;
    unsafe { gpu.device.CreateTexture2D(&desc, None, Some(&mut made)) }
        .map_err(|e| Error::Windows { context: "Creating a frame copy", source: e })?;
    made.ok_or(Error::Unsupported("no frame copy".into()))
}

/// The audio of an export.
enum Audio {
    Own(audio::Tracks),
    Media(MediaAudio),
}

impl Audio {
    fn described(&self) -> Vec<AudioTrack> {
        match self {
            Self::Own(tracks) => tracks.described.clone(),
            Self::Media(tracks) => tracks.described.clone(),
        }
    }

    fn start(&mut self, mux: &SyncSender<MuxMsg>) {
        let go = match self {
            Self::Own(tracks) => return tracks.start(mux),
            Self::Media(tracks) => &mut tracks.go,
        };
        for go in go.drain(..) {
            let _ = go.send(mux.clone());
        }
    }

    fn join(self) -> Result<()> {
        match self {
            Self::Own(tracks) => tracks.join(),
            Self::Media(tracks) => {
                tracks.threads.into_iter().try_for_each(|t| t.join().map_err(|_| Error::Stopped("an audio track"))?)
            }
        }
    }
}

/// Audio tracks Media Foundation decodes, of files the crate's demuxer
/// doesn't read, each on a thread of its own.
struct MediaAudio {
    described: Vec<AudioTrack>,
    threads: Vec<std::thread::JoinHandle<Result<()>>>,
    go: Vec<mpsc::Sender<SyncSender<MuxMsg>>>,
}

impl MediaAudio {
    /// `origin`: Media Foundation's time of the first frame shown. `length`
    /// is the output's, 100 ns.
    fn open(
        export: &Export,
        names: &[Option<String>],
        origin: i64,
        (start, end): (i64, i64),
        length: i64,
    ) -> Result<Self> {
        let streams = Reader::open(&export.source)?.streams();
        let audio = streams.iter().filter(|s| matches!(s.kind, StreamKind::Audio { .. }));
        let all: Vec<u32> = audio.map(|s| s.index).collect();
        let picked = match &export.audio_tracks {
            Some(tracks) => tracks.clone(),
            None => (0..all.len()).collect(),
        };
        let mut out = Self { described: Vec::new(), threads: Vec::new(), go: Vec::new() };
        for (index, track) in picked.into_iter().enumerate() {
            let stream = *all.get(track).ok_or_else(|| {
                Error::Unsupported(format!("no audio track {}: the source has {}", track + 1, all.len()))
            })?;
            let name = names.get(track).cloned().flatten().unwrap_or_else(|| format!("Track {}", track + 1));
            let (go, go_rx) = mpsc::channel::<SyncSender<MuxMsg>>();
            out.go.push(go);
            let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<AudioTrack>>(1);
            let (source, settings) = (export.source.clone(), export.audio_settings());
            out.threads.push(std::thread::spawn(move || -> Result<()> {
                mf::com_thread()?;
                let (rate, channels) = settings.format();
                let setup = (|| {
                    let encoder = SoundEncoder::new(settings.codec, rate, channels as u32, settings.kbps)?;
                    let reader = Reader::open(&source)?;
                    reader.select(&[stream])?;
                    reader.audio_as_float_at(stream, rate, channels as u32)?;
                    Ok((encoder, reader))
                })();
                let (encoder, reader) = match setup {
                    Ok(parts) => parts,
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return Ok(());
                    }
                };
                let _ = ready_tx.send(Ok(describe(&name, &encoder)));
                let Ok(mux) = go_rx.recv() else { return Ok(()) };
                let format = (rate, channels);
                let cut = MediaCut { reader: &reader, stream, range: (start, end), late: origin, format };
                let result = audio_track(&cut, encoder, index, &settings, length, &mux);
                let _ = mux.send(MuxMsg::AudioEnd(index));
                result
            }));
            out.described.push(ready_rx.recv().map_err(|_| Error::Stopped("an audio track"))??);
        }
        Ok(out)
    }
}

/// A texture pictures the CPU holds are copied into, and its size.
type Uploaded = Option<(ID3D11Texture2D, (u32, u32))>;

/// Scales and converts a decoded picture of the `picture` size into the
/// encoder's slot `slot`: on the video processor, tone mapped first if HDR,
/// or read back and uploaded where the processor can't read it.
fn convert_frame(
    gpu: &Gpu,
    converter: &mut Converter,
    decoded: Decoded,
    picture: (u32, u32),
    slot: usize,
    (readback, tone_map, uploaded): (&mut FrameReader, &mut Option<ToneMap>, &mut Uploaded),
) -> Result<()> {
    match decoded {
        Decoded::Own(frame) => {
            let (size, samples) = ((frame.width, frame.height), own_samples(&frame));
            let area = (frame.x, frame.y, frame.width, frame.height);
            let texture = frame.texture.as_ref();
            if let Some(texture) = texture
                && frame.is_hdr()
                && frame.bit_depth > 8
            {
                let tone_map = match tone_map {
                    Some(tone_map) => tone_map,
                    None => tone_map.insert(ToneMap::new(&gpu.device)?),
                };
                let hlg = frame.transfer == 18;
                let sdr = tone_map.run(texture, frame.index, area, hlg, frame.full_range)?;
                converter.convert_picture(&sdr, 0, (0, 0, size.0 & !1, size.1 & !1), Samples::BT709, slot)?;
            } else if let Some(texture) = texture
                && converter.takes(samples, size)?
            {
                converter.convert_picture(texture, frame.index, area, samples, slot)?;
            } else {
                // What the video processor can't read the CPU
                // narrows to 8 bits.
                let nv12 = readback.nv12(&frame)?;
                let texture = upload(gpu, &nv12, frame.width, frame.height, uploaded)?;
                let samples = match frame.is_hdr() {
                    true => Samples::BT709,
                    false => Samples::of(8, frame.matrix, frame.transfer, frame.full_range),
                };
                converter.convert_picture(&texture, 0, (0, 0, frame.width, frame.height), samples, slot)?;
            }
        }
        Decoded::Media(sample, _) => match reader::frame_of(sample)? {
            Frame::Gpu(texture, slice) => converter.convert_decoded(&texture, slice, picture, slot)?,
            Frame::Memory(sample) => {
                let texture = upload_sample(gpu, &sample, uploaded)?;
                converter.convert_decoded(&texture, 0, picture, slot)?;
            }
        },
        Decoded::Nvdec(frame, _) => {
            let texture = upload(gpu, frame.data, frame.stride(), frame.rows(), uploaded)?;
            converter.convert_decoded(&texture, 0, picture, slot)?;
        }
    }
    Ok(())
}

/// Waits for a free encoder slot; an export has no deadline, only a stall limit.
fn acquire(encoder: &ActiveEncoder) -> Result<(crate::encode::Ticket, usize)> {
    encoder.wait_acquire(Duration::from_secs(20)).ok_or(Error::Stopped("the video encoder (stalled)"))
}

/// One audio stream Media Foundation reads, cut at `range` with `late`
/// its time of the first frame, at `format`.
struct MediaCut<'a> {
    reader: &'a Reader,
    stream: u32,
    range: (i64, i64),
    late: i64,
    format: (u32, u16),
}

/// Decodes, cuts, retimes, fades and encodes one audio track with Media
/// Foundation, first measuring it if it is to be brought to a loudness.
fn audio_track(
    cut: &MediaCut,
    mut encoder: SoundEncoder,
    track: usize,
    settings: &audio::Settings,
    length: i64,
    mux: &SyncSender<MuxMsg>,
) -> Result<()> {
    let (rate, channels) = cut.format;
    let total = audio::frames(length, rate);
    let mut loudness = None;
    if let Some(target) = settings.loudness {
        let mut meter = LoudnessMeter::new(rate, channels as u32);
        cut.timed(settings, total, |samples| {
            meter.push(samples);
            Ok(())
        })?;
        loudness = meter.integrated().map(|measured| (target, measured));
        cut.reader.seek(0)?;
    }
    let mut post = audio::Post::new(settings, total, loudness, false);
    let mut written = 0i64;
    let mut packets: Vec<Packet> = Vec::new();
    let mut processed = Vec::new();
    let mut encode = |samples: &[f32], packets: &mut Vec<Packet>| -> Result<()> {
        let pts = (written as i128 * HNS_PER_SEC as i128 / rate as i128) as i64;
        encoder.encode(samples, pts, packets)?;
        written += (samples.len() / channels as usize) as i64;
        Ok(())
    };
    let send = |packets: &mut Vec<Packet>| -> Result<()> {
        for packet in packets.drain(..) {
            mux.send(MuxMsg::Audio(track, packet)).map_err(|_| Error::Stopped("the file writer"))?;
        }
        Ok(())
    };
    cut.timed(settings, total, |samples| {
        processed.clear();
        post.push(samples, &mut processed);
        encode(&processed, &mut packets)?;
        send(&mut packets)
    })?;
    processed.clear();
    post.finish(&mut processed);
    encode(&processed, &mut packets)?;
    encoder.drain(&mut packets)?;
    send(&mut packets)
}

impl MediaCut<'_> {
    /// The cut on the output's clock, at most `total` frames.
    fn timed(
        &self,
        settings: &audio::Settings,
        total: usize,
        mut each: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let channels = self.format.1 as usize;
        let mut timed = audio::Timed::new(true, settings);
        let (mut left, mut out, mut silence) = (total, Vec::new(), Vec::new());
        let mut give = |out: &[f32]| -> Result<()> {
            let count = (out.len() / channels).min(left);
            left -= count;
            if count > 0 { each(&out[..count * channels]) } else { Ok(()) }
        };
        read_cut(self, |piece| {
            out.clear();
            match piece {
                Piece::Pcm(samples) => timed.push(samples, &mut out),
                Piece::Silence(frames) => {
                    silence.clear();
                    silence.resize(frames * channels, 0.0);
                    timed.push(&silence, &mut out);
                }
            }
            give(&out)
        })?;
        out.clear();
        timed.finish(&mut out);
        give(&out)
    }
}

/// Audio of a cut, in order.
enum Piece<'a> {
    /// Interleaved samples in -1..1.
    Pcm(&'a [f32]),
    /// Frames of silence, for a gap in the source.
    Silence(usize),
}

/// Reads the part of the track inside the cut's range, with silence for
/// gaps, as one sample count from the cut's start.
fn read_cut(cut: &MediaCut, mut each: impl FnMut(Piece) -> Result<()>) -> Result<()> {
    let (reader, stream, (start, end), late) = (cut.reader, cut.stream, cut.range, cut.late);
    let (rate, channels) = (cut.format.0, cut.format.1 as usize);
    let to_frames = |t: i64| (t as i128 * rate as i128 / HNS_PER_SEC as i128) as i64;
    let (first, last) = (to_frames(start), to_frames(end));
    // Decoders time their first output after a seek loosely: start a second
    // early, so that happens before the cut.
    if start > 0 {
        reader.seek((start + late - HNS_PER_SEC).max(0))?;
    }
    let mut written = 0i64;
    while let Some(decoded) = reader.read(stream)? {
        let at = to_frames(decoded.time - late);
        if at >= last {
            break;
        }
        // A gap in the source, or audio that starts after the cut: silence keeps the sync.
        let expected = first + written;
        if at > expected + 32 {
            let gap = (at.min(last) - expected) as usize;
            each(Piece::Silence(gap))?;
            written += gap as i64;
        }
        let pcm = reader::with_data(&decoded.sample, |data| {
            data.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect::<Vec<f32>>()
        })?;
        let count = (pcm.len() / channels) as i64;
        // The part inside the cut, on the output's own sample count so it has no gaps.
        let skip = (first + written - at).clamp(0, count);
        let take = (last - at).clamp(0, count);
        if take <= skip {
            continue;
        }
        each(Piece::Pcm(&pcm[skip as usize * channels..take as usize * channels]))?;
        written += take - skip;
    }
    Ok(())
}

/// A picture the CPU decoded, handed to the export's thread. Its texture
/// is one of several the decoder writes in turn, and the one-picture queue
/// keeps it from coming round again before the picture is converted.
struct Sent(DecodedFrame);

// SAFETY: The texture's device has its multithread protection on.
unsafe impl Send for Sent {}

/// How the video processor reads a picture of `VideoDecoder`.
fn own_samples(frame: &DecodedFrame) -> Samples {
    Samples::of(frame.bit_depth, frame.matrix, frame.transfer, frame.full_range)
}

/// The source video: read by the crate's demuxer and decoded into textures
/// by `VideoDecoder`, or read by Media Foundation and decoded by it or by
/// NVDEC, D3D11 or the CPU. Frame times count from the first frame shown,
/// as on macOS and Linux; the two readers' clocks differ, so each takes
/// its own first frame's time.
enum Video {
    Own(Box<VideoReader>),
    Media(Reader, u32, i64),
    Nvdec(NvdecReader, i64),
}

/// A frame of [`Video`].
enum Decoded<'a> {
    Own(DecodedFrame),
    Media(windows::Win32::Media::MediaFoundation::IMFSample, i64),
    Nvdec(Nv12<'a>, i64),
}

impl Decoded<'_> {
    /// The time from the first frame shown.
    fn time(&self) -> i64 {
        match self {
            Self::Own(frame) => frame.time,
            Self::Media(_, time) => *time,
            Self::Nvdec(frame, origin) => frame.time - origin,
        }
    }
}

impl Video {
    /// The crate's demuxer and `VideoDecoder` read it on `gpu` unless
    /// `decoder` asks for Media Foundation or NVDEC. With [`Decoder::Auto`],
    /// Media Foundation takes what the demuxer or the decoders don't read,
    /// then the GPU decoders what Media Foundation can read but not decode.
    fn open(path: &Path, gpu: &Gpu, decoder: Decoder) -> Result<Self> {
        let own = || VideoReader::open_on(path, decoder, &gpu.device).map(|reader| Self::Own(Box::new(reader)));
        let media = || -> Result<Self> {
            let reader = Reader::open_gpu(path, &gpu.manager)?;
            let stream = reader
                .streams()
                .into_iter()
                .find(|s| matches!(s.kind, StreamKind::Video { .. }))
                .ok_or(Error::Unsupported("the source has no video".into()))?
                .index;
            reader.select(&[stream])?;
            reader.video_as_nv12(stream)?;
            Ok(Self::Media(reader, stream, media::first_shown(path)))
        };
        let gpu_decoder = |kind| {
            NvdecReader::open(path, Some(&gpu.device), (0, 0), kind).map(|r| Self::Nvdec(r, media::first_shown(path)))
        };
        match decoder {
            Decoder::MediaFoundation => media(),
            Decoder::Nvdec => gpu_decoder(decoder),
            Decoder::D3d11va | Decoder::Cpu => own(),
            Decoder::Auto => own().or_else(|first| {
                media().or_else(|second| {
                    gpu_decoder(Decoder::Auto).map_err(|third| {
                        let why = format!("{first}; Media Foundation: {second}; {third}");
                        Error::Unsupported(format!("no decoder for the video: {why}"))
                    })
                })
            }),
        }
    }

    /// The width and height of the video's pixels, when they aren't square:
    /// as the first frame says, or Media Foundation.
    fn pixel_aspect(&mut self, path: &Path) -> Result<Option<(u32, u32)>> {
        let Self::Own(reader) = self else { return Ok(media::pixel_aspect(path)) };
        let (num, den) = reader.read()?.map_or((1, 1), |frame| frame.sample_aspect);
        reader.seek(0)?;
        Ok((num > 0 && den > 0 && num != den).then_some((num, den)))
    }

    /// Goes to the keyframe at or before `time` from the first frame. Media
    /// Foundation goes that far before it on its own clock, as it lands
    /// loosely in MPEG streams.
    fn seek(&mut self, time: i64) -> Result<()> {
        match self {
            Self::Own(reader) => reader.seek(time),
            Self::Media(reader, ..) => reader.seek(time),
            Self::Nvdec(reader, _) => reader.seek(time),
        }
    }

    fn read(&mut self) -> Result<Option<Decoded<'_>>> {
        Ok(match self {
            Self::Own(reader) => reader.read()?.map(Decoded::Own),
            Self::Media(reader, stream, origin) => {
                reader.read(*stream)?.map(|d| Decoded::Media(d.sample, d.time - *origin))
            }
            Self::Nvdec(reader, origin) => reader.read()?.map(|frame| Decoded::Nvdec(frame, *origin)),
        })
    }
}

/// Copies a frame Media Foundation left in system memory into a GPU texture.
fn upload_sample(
    gpu: &Gpu,
    sample: &windows::Win32::Media::MediaFoundation::IMFSample,
    texture: &mut Option<(ID3D11Texture2D, (u32, u32))>,
) -> Result<ID3D11Texture2D> {
    let stride = reader::pitch(sample)?;
    reader::with_data(sample, |data| -> Result<ID3D11Texture2D> {
        // NV12: luma rows, then half as many chroma rows, at the same stride.
        let rows = (data.len() as u32 / stride) * 2 / 3;
        upload(gpu, data, stride, rows & !1, texture)
    })?
}

/// Copies NV12 rows `stride` bytes apart into a GPU texture.
fn upload(
    gpu: &Gpu,
    data: &[u8],
    stride: u32,
    rows: u32,
    texture: &mut Option<(ID3D11Texture2D, (u32, u32))>,
) -> Result<ID3D11Texture2D> {
    let size = (stride, rows);
    {
        if texture.as_ref().is_none_or(|(_, s)| *s != size) {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: size.0,
                Height: size.1,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_DEFAULT,
                // The video processor reads only textures it could also render to.
                BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0) as u32,
                ..Default::default()
            };
            let mut made = None;
            unsafe { gpu.device.CreateTexture2D(&desc, None, Some(&mut made)) }
                .map_err(|e| Error::Windows { context: "Creating an upload texture", source: e })?;
            *texture = made.map(|t| (t, size));
        }
        let (target, _) = texture.as_ref().ok_or(Error::Unsupported("no upload texture".into()))?;
        unsafe { gpu.context.UpdateSubresource(target, 0, None, data.as_ptr() as _, stride, 0) };
        Ok(target.clone())
    }
}

#[cfg(test)]
mod run_tests {
    use std::path::PathBuf;

    use super::*;
    use crate::{AudioCodec, RateControl, VideoCodec};

    /// Exports `TC_EXPORT_SRC` in several ways into `TC_EXPORT_DIR`.
    #[test]
    #[ignore = "needs TC_EXPORT_SRC and TC_EXPORT_DIR"]
    fn exports() {
        let src = std::env::var("TC_EXPORT_SRC").unwrap();
        let dir = PathBuf::from(std::env::var("TC_EXPORT_DIR").unwrap());
        let cut = Duration::from_millis(5_500)..Duration::from_millis(12_250);
        #[allow(unused_mut)]
        let mut jobs: Vec<(&str, Export)> = vec![
            ("whole.mp4", Export::new(&src, dir.join("whole.mp4"))),
            ("cut.mp4", Export::new(&src, dir.join("cut.mp4")).range(cut.clone())),
            ("cut720_hevc.mkv", Export::new(&src, dir.join("cut720_hevc.mkv")).range(cut.clone()).codec(VideoCodec::Hevc).max_height(720).audio_codec(AudioCodec::Opus)),
            ("cut_av1.mov", Export::new(&src, dir.join("cut_av1.mov")).range(cut.clone()).codec(VideoCodec::Av1).rate(RateControl::Quality(70))),
            ("cut_flac.mkv", Export::new(&src, dir.join("cut_flac.mkv")).range(cut.clone()).audio_codec(AudioCodec::Flac)),
        ];
        #[cfg(feature = "x264")]
        jobs.push(("cut_x264.mp4", Export::new(&src, dir.join("cut_x264.mp4")).range(cut).encoder(crate::Encoder::X264(crate::Preset::Veryfast)).audio_codec(AudioCodec::Mp3)));
        for (name, job) in jobs {
            let mut calls = 0;
            let result = job.run(|_| {
                calls += 1;
                true
            });
            eprintln!("{name}: {result:?} ({calls} progress calls)");
        }
        let cancelled = Export::new(&src, dir.join("cancelled.mp4")).run(|done| done < 0.3);
        eprintln!("cancelled: {cancelled:?}, file left: {}", dir.join("cancelled.mp4").exists());
    }
}

