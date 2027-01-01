//! Exporting on macOS and Linux: the video decoded by the GPU's or the CPU's
//! decoder, cropped, turned, scaled and watermarked on the CPU, and encoded
//! by the GPU's encoder or a CPU one.

use std::sync::atomic::AtomicU64;
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::layout::Layout;
use super::timeline::{Pass, Timeline};
use super::{audio, color, container_for, Export, ExportStats, Rotation};
use crate::clock::HNS_PER_SEC;
use crate::codec::AudioCodec;
use crate::error::{Error, Result};
use crate::frame::{darken, flip_plane, limit_range, turn_plane, Overlay, Scaler};
use crate::media;
use crate::mux::{self, MuxConfig, MuxMsg, MuxStats, Packet};
use crate::output::Outputs;
use crate::tuning::Encoder;
use crate::video_decode::DecodedFrame;
use crate::video_reader::VideoReader;

pub(super) mod join;
pub(super) mod stills;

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
        let length = self.output_length((start, end));
        // Pixels that aren't square become square ones: the first frame
        // says how they are.
        let mut video = VideoReader::open(&self.source, self.decoder)?;
        let aspect = video.read()?.map_or((1, 1), |frame| frame.sample_aspect);
        video.seek(0)?;
        let turns = self.rotation.map_or(0, Rotation::turns);
        let layout = self.layout((source_video.width, source_video.height), aspect);
        let (width, height) = layout.size;
        let container = match self.container {
            Some(container) => container,
            None => container_for(&self.target)?,
        };

        let origin = video.origin();
        let names = info.audio.iter().map(|a| a.name.clone()).collect::<Vec<_>>();
        let planned = self.planned_audio(&names, origin, (start, end), length)?;
        let settings = self.audio_settings();
        // Tracks already in the codec asked for, whose sound nothing changes,
        // are copied; the others are encoded.
        let copies = planned.iter().any(|p| matches!(&p.inputs[..], [i] if i.retimed && settings.copies(&i.track)));
        container.check(self.codec, (!planned.is_empty()).then_some(self.audio_codec))?;
        if copies {
            container.check(self.codec, Some(AudioCodec::Aac))?;
        }
        let mut audio_tracks = audio::Tracks::open(planned, &settings, length)?;

        let outputs = Outputs::new(Some(self.target.clone()), container, None, None)?;
        let outputs = outputs.with_metadata(self.file_metadata()).with_side(&self.side(start, end));
        let outputs = Arc::new(Mutex::new(outputs));
        let stats = Arc::new(MuxStats {
            bytes: AtomicU64::new(0),
            video_samples: AtomicU64::new(0),
            audio_samples: AtomicU64::new(0),
        });
        let (mux_tx, mux_rx) = mpsc::sync_channel::<MuxMsg>(fps as usize * 2 + 256);
        let keyint = self.keyint(exact_fps);
        let mut encoder = VideoOut::open(&self, (width, height), (fps, keyint), mux_tx.clone())?;
        let mut picture = Pipeline::laid_out(&layout, (self.flip, turns), color::yuv(self.pad_color), &self.color)
            .watermarked(self.watermark.as_ref());
        let writer = {
            let (outputs, stats) = (outputs.clone(), stats.clone());
            let audio = audio_tracks.described.clone();
            let kbps = self.rate.nominal_kbps();
            let cfg = MuxConfig { codec: self.codec, kbps, width, height, fps, video_config: Vec::new(), audio, trim: 0 };
            std::thread::Builder::new()
                .name("telecine export writer".into())
                .spawn(move || mux::run(cfg, mux_rx, &outputs, &stats))
                .map_err(Error::Io)?
        };
        audio_tracks.start(&mux_tx);
        drop(mux_tx);

        let frame_hns = (HNS_PER_SEC as f64 / source_video.fps.max(1.0)) as i64;
        let luma = width as usize * height as usize;
        let passes = self.passes((start, end), frame_hns, luma * 3 / 2);
        let mut show = Show {
            out: Out { encoder: &mut encoder, frames: 0, faded: Vec::new(), luma },
            timeline: Timeline::new(0, self.speed, rate, length),
            fades: self.fades_hns(),
            out_frame: (HNS_PER_SEC as f64 / exact_fps) as i64,
            length,
            held: Vec::new(),
            hold: rate.is_some(),
            last: None,
        };
        let mut cancelled = false;
        let video_result = (|| -> Result<()> {
            for pass in &passes {
                let go_on = match pass.reversed {
                    false => forward(&mut video, pass, &mut picture, &mut show, &mut progress)?,
                    true => backward(&mut video, pass, &mut picture, &mut show, &mut progress)?,
                };
                if !go_on {
                    cancelled = true;
                    return Ok(());
                }
            }
            if let Some(time) = show.last {
                for pts in show.timeline.tail(time + frame_hns) {
                    show.repeat(pts)?;
                }
            }
            Ok(())
        })();
        let frames = show.out.frames;
        let finished = encoder.finish();
        let audio_result = audio_tracks.join();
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

/// Reads the frames of a forward pass, decoding beside the picture work and
/// the encoder. False when `progress` cancels.
fn forward(
    video: &mut VideoReader,
    pass: &Pass,
    picture: &mut Pipeline,
    show: &mut Show,
    progress: &mut dyn FnMut(f64) -> bool,
) -> Result<bool> {
    if let Some(at) = pass.seek {
        video.seek(at)?;
    }
    std::thread::scope(|scope| {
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
            if pass.past(decoded.time) {
                break;
            }
            // Frames before the cut decode only to reach it.
            if !pass.takes(decoded.time) {
                continue;
            }
            let times = show.place(pass.time(decoded.time))?;
            if times.is_empty() {
                continue;
            }
            let nv12 = picture.frame(&decoded)?;
            if !show.show(nv12, &times, progress)? {
                return Ok(false);
            }
        }
        Ok(true)
    })
}

/// Decodes a piece of the range, then shows its frames last first. False
/// when `progress` cancels.
fn backward(
    video: &mut VideoReader,
    pass: &Pass,
    picture: &mut Pipeline,
    show: &mut Show,
    progress: &mut dyn FnMut(f64) -> bool,
) -> Result<bool> {
    if let Some(at) = pass.seek {
        video.seek(at)?;
    }
    let mut pictures = Vec::new();
    while let Some(decoded) = video.read()? {
        if pass.past(decoded.time) {
            break;
        }
        if pass.takes(decoded.time) {
            pictures.push((decoded.time, picture.frame(&decoded)?.to_vec()));
        }
    }
    for (time, nv12) in pictures.iter().rev() {
        let times = show.place(pass.time(*time))?;
        if !times.is_empty() && !show.show(nv12, &times, progress)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The export's frames placed on its clock and shown: the last one kept to
/// show again where frames are missing.
struct Show<'a> {
    out: Out<'a>,
    timeline: Timeline,
    fades: (i64, i64),
    /// How long an output frame is, 100 ns.
    out_frame: i64,
    length: i64,
    held: Vec<u8>,
    /// Whether frames can be shown again: with a frame rate.
    hold: bool,
    /// The time of the last frame placed.
    last: Option<i64>,
}

impl Show<'_> {
    /// Places the frame at `time` on the export's clock, first showing the
    /// one before again where it is due; the times it is shown at, none
    /// when it is dropped.
    fn place(&mut self, time: i64) -> Result<Vec<i64>> {
        self.last = Some(time);
        let placed = self.timeline.place(time);
        for &pts in &placed.repeats {
            self.repeat(pts)?;
        }
        Ok(placed.times)
    }

    /// Shows the frame kept again at `pts`.
    fn repeat(&mut self, pts: i64) -> Result<()> {
        let level = self.timeline.fade(pts, self.out_frame, self.fades);
        self.out.send(&self.held, pts, level)
    }

    /// Shows `nv12` at `times`. False when `progress` cancels.
    fn show(&mut self, nv12: &[u8], times: &[i64], progress: &mut dyn FnMut(f64) -> bool) -> Result<bool> {
        if self.hold {
            self.held.clear();
            self.held.extend_from_slice(nv12);
        }
        for &pts in times {
            self.out.send(nv12, pts, self.timeline.fade(pts, self.out_frame, self.fades))?;
        }
        let at = times.last().copied().unwrap_or(0);
        Ok(progress((at as f64 / self.length.max(1) as f64).clamp(0.0, 1.0)))
    }
}

/// Where the export's pictures go: darkened for a fade, then encoded.
struct Out<'a> {
    encoder: &'a mut VideoOut,
    frames: u64,
    faded: Vec<u8>,
    luma: usize,
}

impl Out<'_> {
    fn send(&mut self, nv12: &[u8], pts: i64, level: f32) -> Result<()> {
        let nv12 = if level < 1.0 {
            self.faded.clear();
            self.faded.extend_from_slice(nv12);
            darken(&mut self.faded, self.luma, level);
            &self.faded
        } else {
            nv12
        };
        self.encoder.encode(nv12, pts)?;
        self.frames += 1;
        Ok(())
    }
}

/// A decoded frame into the export's NV12: BT.709 limited range, cropped,
/// scaled, turned, its colours changed, put in its place and watermarked.
struct Pipeline {
    crop: Option<(u32, u32, u32, u32)>,
    /// Mirrored left to right and top to bottom, before turning.
    flip: (bool, bool),
    turns: u32,
    /// The picture's size.
    size: (u32, u32),
    overlay: Option<Overlay>,
    /// Tables for the luma and chroma samples, when the colours change.
    color: Option<([u8; 256], [u8; 256])>,
    /// The output the picture goes into, bars around it.
    canvas: Option<Canvas>,
    /// The source size the scalers were made for, and them.
    scalers: Option<((u32, u32), Scaler, Scaler)>,
    scaled: Vec<u8>,
    turned: Vec<u8>,
    range: Vec<u8>,
}

impl Pipeline {
    fn new(
        crop: Option<(u32, u32, u32, u32)>,
        (flip, turns): ((bool, bool), u32),
        size: (u32, u32),
        watermark: Option<&super::Watermark>,
    ) -> Self {
        let overlay = watermark.map(|watermark| {
            let (picture, place) = watermark.placed(size);
            Overlay::new(&picture, watermark.opacity, place)
        });
        let (scaled, turned, range) = (Vec::new(), Vec::new(), Vec::new());
        Self { crop, flip, turns, size, overlay, color: None, canvas: None, scalers: None, scaled, turned, range }
    }

    /// For an export's `layout`, bars `pad` (Y, Cb and Cr), colours changed by `color`.
    fn laid_out(layout: &Layout, flip_turns: ((bool, bool), u32), pad: [u8; 3], color: &color::Color) -> Self {
        let (x, y, w, h) = layout.place;
        let mut pipeline = Self::new(Some(layout.crop), flip_turns, (w, h), None);
        pipeline.color = color.changes().then(|| color.tables());
        if layout.padded() {
            let (width, height) = (layout.size.0 as usize, layout.size.1 as usize);
            let mut data = vec![pad[0]; width * height];
            data.extend([pad[1], pad[2]].iter().cycle().take(width * height / 2));
            pipeline.canvas = Some(Canvas { at: (x as usize, y as usize), width, data });
        }
        pipeline
    }

    /// Draws `watermark` over the output.
    fn watermarked(mut self, watermark: Option<&super::Watermark>) -> Self {
        let size = match &self.canvas {
            Some(canvas) => (canvas.width as u32, (canvas.data.len() / canvas.width * 2 / 3) as u32),
            None => self.size,
        };
        self.overlay = watermark.map(|watermark| {
            let (picture, place) = watermark.placed(size);
            Overlay::new(&picture, watermark.opacity, place)
        });
        self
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
        if self.flip != (false, false) {
            flip_plane(scaled_luma, (scaled_w as usize, scaled_h as usize), 1, self.flip);
            flip_plane(scaled_chroma, (scaled_w as usize / 2, scaled_h as usize / 2), 2, self.flip);
        }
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
        if let Some(tables) = &self.color {
            color::apply(out, plane, tables);
        }
        let (out, out_w) = match &mut self.canvas {
            Some(canvas) => {
                canvas.put(out, (out_w as usize, out_h as usize));
                (&mut canvas.data, canvas.width)
            }
            None => (out, out_w as usize),
        };
        if let Some(overlay) = &self.overlay {
            let luma = out.len() * 2 / 3;
            overlay.draw(out, out_w, luma);
        }
        Ok(out)
    }
}

/// An output picture with bars, the picture's place in it.
struct Canvas {
    at: (usize, usize),
    width: usize,
    data: Vec<u8>,
}

impl Canvas {
    /// Copies a tight NV12 `picture` of `(w, h)` into its place.
    fn put(&mut self, picture: &[u8], (w, h): (usize, usize)) {
        let ((x, y), width, plane) = (self.at, self.width, self.data.len() * 2 / 3);
        let (luma, chroma) = self.data.split_at_mut(plane);
        for row in 0..h {
            luma[(y + row) * width + x..][..w].copy_from_slice(&picture[row * w..][..w]);
        }
        let from = &picture[w * h..];
        for row in 0..h / 2 {
            chroma[(y / 2 + row) * width + x..][..w].copy_from_slice(&from[row * w..][..w]);
        }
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
    fn open(
        export: &Export,
        (width, height): (u32, u32),
        (fps, keyint): (u32, u32),
        mux: SyncSender<MuxMsg>,
    ) -> Result<Self> {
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
                    keyint,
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

    use std::path::Path;

    use super::*;
    use crate::video_reader::open_demuxer;
    use crate::{Corner, Picture, RateControl, TrackKind, Watermark};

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
