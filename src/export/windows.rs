//! Exporting on the GPU: Media Foundation or NVDEC decodes, the video
//! processor crops, turns and scales, and a GPU or CPU encoder encodes.

use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_SAMPLE_DESC};

use super::{container_for, output_size, Export, ExportStats, Rotation};
use crate::audio::{CHANNELS, SAMPLE_RATE};
use crate::clock::HNS_PER_SEC;
use crate::convert::Converter;
use crate::encode::sound::SoundEncoder;
use crate::encode::video::VideoConfig;
use crate::encode::ActiveEncoder;
use crate::error::{Error, Result};
use crate::gpu::Gpu;
use crate::loudness::{Limiter, LoudnessMeter};
use crate::media;
use crate::mf;
use crate::mux::{self, AudioTrack, MuxConfig, MuxMsg, MuxStats, Packet};
use crate::nvdec::{Decoder, Nv12, NvdecReader};
use crate::output::Outputs;
use crate::overlay::Overlay;
use crate::reader::{self, Frame, Reader, StreamKind};
use crate::recorder::describe;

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
        let has_audio = !info.audio.is_empty();
        container.check(self.codec, has_audio.then_some(self.audio_codec))?;

        let gpu = Gpu::new()?;
        let mut video = Video::open(&self.source, &gpu, self.decoder)?;
        let streams = Reader::open(&self.source)?.streams();
        let picture = (source_video.width, source_video.height);
        let late = reported_late(&self.source, &info.container);

        // Audio tracks each decode and encode on a thread of their own; the
        // encoders are made first, as the file header describes them.
        let audio_streams: Vec<u32> =
            streams.iter().filter(|s| matches!(s.kind, StreamKind::Audio { .. })).map(|s| s.index).collect();
        let mut audio_threads = Vec::new();
        let mut audio_tracks = Vec::new();
        let (go_tx, go_rx): (Vec<_>, Vec<_>) = audio_streams.iter().map(|_| mpsc::channel::<SyncSender<MuxMsg>>()).unzip();
        for (track, (&stream, go)) in audio_streams.iter().zip(go_rx).enumerate() {
            let name = info.audio.get(track).and_then(|a| a.name.clone()).unwrap_or_else(|| format!("Track {}", track + 1));
            let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<AudioTrack>>(1);
            let (source, codec, kbps, loudness) = (self.source.clone(), self.audio_codec, self.audio_kbps, self.loudness);
            let track_late = late.1.get(track).copied().unwrap_or(0);
            audio_threads.push(std::thread::spawn(move || -> Result<()> {
                mf::com_thread()?;
                let setup = (|| {
                    let encoder = SoundEncoder::new(codec, SAMPLE_RATE, CHANNELS, kbps)?;
                    let reader = Reader::open(&source)?;
                    reader.select(&[stream])?;
                    reader.audio_as_pcm(stream, SAMPLE_RATE, CHANNELS)?;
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
                let Ok(mux) = go.recv() else { return Ok(()) };
                let result = audio_track(&reader, stream, encoder, track, (start, end), track_late, loudness, &mux);
                let _ = mux.send(MuxMsg::AudioEnd(track));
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
        let config = VideoConfig { codec: self.codec, width, height, fps, rate: self.rate, keyframe_secs: 2, tuning: self.tuning };
        let encoder = ActiveEncoder::new(&gpu, self.encoder, &config, mux_tx.clone())?;
        let mut converter = Converter::new(&gpu, (width, height), fps, encoder.textures().to_vec())?;
        converter.set_view(self.crop, turns);
        let overlay = match &self.watermark {
            Some(watermark) => {
                let (picture, place) = watermark.placed((width, height));
                Some(Overlay::new(&gpu, &picture, watermark.opacity, place, encoder.textures())?)
            }
            None => None,
        };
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
        let mut uploaded: Option<(ID3D11Texture2D, (u32, u32))> = None;
        let mut frames = 0u64;
        let mut cancelled = false;
        let mut last_time = -1;
        let video_result = (|| -> Result<()> {
            if start > 0 {
                video.seek(start)?;
            }
            while let Some(decoded) = video.read()? {
                let time = decoded.time() - late.0;
                if time >= end {
                    break;
                }
                // Frames before the cut decode only to reach it.
                if time + frame_hns / 2 < start {
                    continue;
                }
                let pts = (time - start).max(0).max(last_time + 1);
                last_time = pts;
                let (ticket, slot) = acquire(&encoder)?;
                match decoded {
                    Decoded::Media(sample, _) => match reader::frame_of(sample)? {
                        Frame::Gpu(texture, slice) => converter.convert_decoded(&texture, slice, picture, slot)?,
                        Frame::Memory(sample) => {
                            let texture = upload_sample(&gpu, &sample, &mut uploaded)?;
                            converter.convert_decoded(&texture, 0, picture, slot)?;
                        }
                    },
                    Decoded::Nvdec(frame) => {
                        let texture = upload(&gpu, frame.data, frame.stride(), frame.rows(), &mut uploaded)?;
                        converter.convert_decoded(&texture, 0, picture, slot)?;
                    }
                }
                if let Some(overlay) = &overlay {
                    overlay.draw(slot)?;
                }
                encoder.submit(ticket, pts)?;
                frames += 1;
                if !progress((pts as f64 / (end - start) as f64).clamp(0.0, 1.0)) {
                    cancelled = true;
                    break;
                }
            }
            Ok(())
        })();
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

/// How much later than true the source reader times the video and each audio
/// track, 100 ns: it applies no MP4 edit list and no Matroska codec delay, so
/// encoder delay and B-frame delay come out as late audio and video.
pub(crate) fn reported_late(path: &Path, container: &str) -> (i64, Vec<i64>) {
    match container {
        "mp4" | "mov" => {
            let Some(tracks) = media::read_moov(path).ok().and_then(|moov| crate::demux::tracks(&moov)) else {
                return (0, Vec::new());
            };
            let to_hns = |t: &crate::demux::TrackInfo| t.delay as i64 * HNS_PER_SEC / t.timescale.max(1) as i64;
            let video = tracks.iter().find(|t| matches!(t.media, crate::demux::Media::Video { .. })).map_or(0, to_hns);
            let delays = tracks
                .iter()
                .filter(|t| matches!(t.media, crate::demux::Media::Audio { .. }))
                .map(to_hns)
                .collect();
            (video, delays)
        }
        "matroska" | "webm" => {
            let Some(tracks) = crate::mkv::read_tracks(path) else { return (0, Vec::new()) };
            let ns = |t: &crate::mkv::ReadTrack| t.delay_ns as i64 / 100;
            let video = tracks.iter().find(|t| t.kind == 1).map_or(0, ns);
            let delays = tracks.iter().filter(|t| t.kind == 2).map(ns).collect();
            (video, delays)
        }
        _ => (0, Vec::new()),
    }
}

/// Waits for a free encoder slot; an export has no deadline, only a stall limit.
fn acquire(encoder: &ActiveEncoder) -> Result<(crate::encode::Ticket, usize)> {
    encoder.wait_acquire(Duration::from_secs(20)).ok_or(Error::Stopped("the video encoder (stalled)"))
}

/// Decodes, cuts and encodes one audio track, first measuring it if it is to
/// be brought to a loudness.
#[allow(clippy::too_many_arguments)]
fn audio_track(
    reader: &Reader,
    stream: u32,
    mut encoder: SoundEncoder,
    track: usize,
    range: (i64, i64),
    late: i64,
    loudness: Option<f64>,
    mux: &SyncSender<MuxMsg>,
) -> Result<()> {
    let channels = CHANNELS as usize;
    let mut limiter = None;
    if let Some(target) = loudness {
        let mut meter = LoudnessMeter::new(SAMPLE_RATE, CHANNELS);
        let mut scratch = Vec::new();
        read_cut(reader, stream, range, late, |piece| {
            to_float(piece, &mut scratch);
            meter.push(&scratch);
            Ok(())
        })?;
        if let Some(measured) = meter.integrated() {
            let gain = 10f64.powf(((target - measured).min(30.0)) / 20.0) as f32;
            limiter = Some(Limiter::new(SAMPLE_RATE, CHANNELS, gain, 10f32.powf(-1.0 / 20.0)));
        }
        reader.seek(0)?;
    }

    let mut written = 0i64;
    let mut packets: Vec<Packet> = Vec::new();
    let (mut float, mut limited, mut pcm) = (Vec::new(), Vec::new(), Vec::new());
    let mut encode = |samples: &[i16], packets: &mut Vec<Packet>| -> Result<()> {
        let pts = (written as i128 * HNS_PER_SEC as i128 / SAMPLE_RATE as i128) as i64;
        encoder.encode(samples, pts, packets)?;
        written += (samples.len() / channels) as i64;
        Ok(())
    };
    let send = |packets: &mut Vec<Packet>| -> Result<()> {
        for packet in packets.drain(..) {
            mux.send(MuxMsg::Audio(track, packet)).map_err(|_| Error::Stopped("the file writer"))?;
        }
        Ok(())
    };
    read_cut(reader, stream, range, late, |piece| {
        match &mut limiter {
            Some(limiter) => {
                to_float(piece, &mut float);
                limited.clear();
                limiter.push(&float, &mut limited);
                to_pcm(&limited, &mut pcm);
                encode(&pcm, &mut packets)?;
            }
            None => match piece {
                Piece::Pcm(samples) => encode(samples, &mut packets)?,
                Piece::Silence(frames) => encode(&vec![0; frames * channels], &mut packets)?,
            },
        }
        send(&mut packets)
    })?;
    if let Some(limiter) = &mut limiter {
        limited.clear();
        limiter.finish(&mut limited);
        to_pcm(&limited, &mut pcm);
        encode(&pcm, &mut packets)?;
    }
    encoder.drain(&mut packets)?;
    send(&mut packets)
}

/// Audio of a cut, in order.
enum Piece<'a> {
    /// Interleaved samples.
    Pcm(&'a [i16]),
    /// Frames of silence, for a gap in the source.
    Silence(usize),
}

fn to_float(piece: Piece, out: &mut Vec<f32>) {
    out.clear();
    match piece {
        Piece::Pcm(samples) => out.extend(samples.iter().map(|&s| s as f32 / 32768.0)),
        Piece::Silence(frames) => out.resize(frames * CHANNELS as usize, 0.0),
    }
}

fn to_pcm(samples: &[f32], out: &mut Vec<i16>) {
    out.clear();
    out.extend(samples.iter().map(|&s| (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16));
}

/// Reads the part of the track inside `(start, end)`, with silence for gaps,
/// as one sample count from the cut's start.
fn read_cut(
    reader: &Reader,
    stream: u32,
    (start, end): (i64, i64),
    late: i64,
    mut each: impl FnMut(Piece) -> Result<()>,
) -> Result<()> {
    let channels = CHANNELS as usize;
    let to_frames = |t: i64| (t as i128 * SAMPLE_RATE as i128 / HNS_PER_SEC as i128) as i64;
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
            data.as_chunks::<2>().0.iter().map(|&b| i16::from_le_bytes(b)).collect::<Vec<i16>>()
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

/// The source video, decoded by Media Foundation, or by NVDEC, D3D11 or the CPU.
enum Video {
    Media(Reader, u32),
    Nvdec(NvdecReader),
}

/// A frame of [`Video`].
enum Decoded<'a> {
    Media(windows::Win32::Media::MediaFoundation::IMFSample, i64),
    Nvdec(Nv12<'a>),
}

impl Decoded<'_> {
    fn time(&self) -> i64 {
        match self {
            Self::Media(_, time) => *time,
            Self::Nvdec(frame) => frame.time,
        }
    }
}

impl Video {
    /// Media Foundation decodes on `gpu` unless `decoder` says otherwise; with
    /// [`Decoder::Auto`], the GPU decoders take what it has no decoder for.
    fn open(path: &Path, gpu: &Gpu, decoder: Decoder) -> Result<Self> {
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
            Ok(Self::Media(reader, stream))
        };
        let gpu_decoder = |kind| NvdecReader::open(path, Some(&gpu.device), (0, 0), kind).map(Self::Nvdec);
        match decoder {
            Decoder::MediaFoundation => media(),
            Decoder::Nvdec | Decoder::D3d11va | Decoder::Cpu => gpu_decoder(decoder),
            Decoder::Auto => media().or_else(|first| {
                gpu_decoder(Decoder::Auto)
                    .map_err(|second| Error::Unsupported(format!("no decoder for the video: {first}; {second}")))
            }),
        }
    }

    fn seek(&mut self, time: i64) -> Result<()> {
        match self {
            Self::Media(reader, _) => reader.seek(time),
            Self::Nvdec(reader) => reader.seek(time),
        }
    }

    fn read(&mut self) -> Result<Option<Decoded<'_>>> {
        Ok(match self {
            Self::Media(reader, stream) => reader.read(*stream)?.map(|d| Decoded::Media(d.sample, d.time)),
            Self::Nvdec(reader) => reader.read()?.map(Decoded::Nvdec),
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
