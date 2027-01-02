//! Pictures, and a sound, into a video: a cover picture over a song, a
//! slideshow, or a numbered sequence of frames.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::audio::{self, Tracks};
use super::join::fit;
use super::{container_for, Export, ExportStats};
use crate::clock::HNS_PER_SEC;
use crate::codec::{AudioCodec, RateControl, VideoCodec};
use crate::demuxer::open_demuxer;
use crate::error::{Error, Result};
use crate::frame::{to_nv12, Nv12, Scaler};
use crate::image::Picture;
use crate::mux::{self, AudioTrack, MuxConfig, MuxMsg, MuxStats, Packet};
use crate::output::{Container, FileTags, Outputs};
use crate::tuning::{Encoder, Tuning};
use crate::{Track, TrackKind};

#[cfg(not(windows))]
use super::portable::stills::StillOut;
#[cfg(windows)]
use super::windows::stills::StillOut;

/// Pictures made into a video, with a sound if given: a cover picture
/// over a song, a slideshow, or a numbered sequence of frames.
///
/// Each picture is scaled to fit the video's size, the first picture's
/// by default (at most 1080 pixels tall), with black bars where its shape
/// differs, and shown until the next one. With a sound the video lasts as
/// long as the sound, the last picture shown to its end; the sound is
/// copied when the container carries it as it is, else encoded.
///
/// Without a [`duration`](Self::duration), each picture is one frame at
/// the [`frame_rate`](Self::frame_rate), 25 a second by default, as for
/// frames saved from a video; with a sound they share its length instead.
/// Pictures shown for a while go at 1 frame a second (10 where their
/// time isn't whole seconds), a keyframe every 2 seconds, so the file
/// stays small and seeks well.
///
/// ```no_run
/// // A song's video, its cover on screen.
/// telecine::Slideshow::new(["cover.jpg"], "song.mp4").sound("song.mp3").run(|_| true)?;
/// // Four seconds a picture.
/// telecine::Slideshow::new(["a.jpg", "b.png", "c.webp"], "show.mp4")
///     .duration(std::time::Duration::from_secs(4))
///     .size(1920, 1080)
///     .run(|_| true)?;
/// # Ok::<(), telecine::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Slideshow {
    pictures: Vec<PathBuf>,
    sound: Option<PathBuf>,
    hold: Option<Duration>,
    rate: Option<(u32, u32)>,
    size: Option<(u32, u32)>,
    audio_codec: Option<AudioCodec>,
    /// The target, the encoder's settings and the tags.
    export: Export,
}

impl Slideshow {
    /// `pictures`, in order, into `target`, in the container its extension
    /// names; H.264 at constant quality 70 on the GPU.
    pub fn new(pictures: impl IntoIterator<Item = impl AsRef<Path>>, target: impl AsRef<Path>) -> Self {
        let pictures: Vec<PathBuf> = pictures.into_iter().map(|p| p.as_ref().to_path_buf()).collect();
        let export = Export::new(pictures.first().cloned().unwrap_or_default(), target).rate(RateControl::Quality(70));
        Self { pictures, sound: None, hold: None, rate: None, size: None, audio_codec: None, export }
    }

    /// The pictures a pattern such as `frames/%04d.png` names (`%d`, or
    /// `%0Nd` for numbers N digits wide), from 0 or 1 up to the first
    /// number missing.
    pub fn numbered(pattern: impl AsRef<Path>, target: impl AsRef<Path>) -> Result<Self> {
        let pattern = pattern.as_ref();
        let pictures = crate::media::Pattern::parse(pattern)?.existing(None);
        if pictures.is_empty() {
            return Err(Error::Unsupported(format!("no pictures named like {}", pattern.display())));
        }
        Ok(Self::new(pictures, target))
    }

    /// The pictures, in order.
    pub fn pictures(&self) -> &[PathBuf] {
        &self.pictures
    }

    /// How long each picture is shown.
    pub fn duration(mut self, each: Duration) -> Self {
        self.hold = Some(each);
        self
    }

    /// Frames a second as a fraction, such as 30 / 1 or 30000 / 1001.
    pub fn frame_rate(mut self, numerator: u32, denominator: u32) -> Self {
        self.rate = Some((numerator.max(1), denominator.max(1)));
        self
    }

    /// The video's size; each picture fits in it with black bars.
    pub fn size(mut self, width: u32, height: u32) -> Self {
        self.size = Some((width.max(2) & !1, height.max(2) & !1));
        self
    }

    /// The first audio track of this file as the sound; the video lasts as
    /// long. Its tags go into the video, as an export keeps its source's.
    pub fn sound(mut self, path: impl AsRef<Path>) -> Self {
        self.sound = Some(path.as_ref().to_path_buf());
        self
    }

    /// The video codec; see [`Export::codec`].
    pub fn codec(mut self, codec: VideoCodec) -> Self {
        self.export = self.export.codec(codec);
        self
    }

    /// Which encoder; see [`Export::encoder`].
    pub fn encoder(mut self, encoder: Encoder) -> Self {
        self.export = self.export.encoder(encoder);
        self
    }

    /// The encoder's settings; see [`Export::tuning`].
    pub fn tuning(mut self, tuning: Tuning) -> Self {
        self.export = self.export.tuning(tuning);
        self
    }

    /// The video rate control; constant quality 70 by default.
    pub fn rate(mut self, rate: RateControl) -> Self {
        self.export = self.export.rate(rate);
        self
    }

    /// Seconds from one keyframe to the next, 2 by default.
    pub fn keyframe_interval(mut self, secs: f64) -> Self {
        self.export = self.export.keyframe_interval(secs);
        self
    }

    /// Encodes the sound in this codec unless it is in it already. By
    /// default it is copied where the container carries it, else encoded
    /// as AAC, or Opus for WebM.
    pub fn audio_codec(mut self, codec: AudioCodec) -> Self {
        self.audio_codec = Some(codec);
        self
    }

    /// The bitrate of encoded sound, 192 kbit/s by default.
    pub fn audio_bitrate_kbps(mut self, kbps: u32) -> Self {
        self.export = self.export.audio_bitrate_kbps(kbps);
        self
    }

    /// Overrides the container chosen by the target's extension.
    pub fn container(mut self, container: Container) -> Self {
        self.export = self.export.container(container);
        self
    }

    /// Tags the file; see [`Export::metadata`].
    pub fn metadata(mut self, key: &str, value: &str) -> Self {
        self.export = self.export.metadata(key, value);
        self
    }

    /// Puts `picture` in the file as its cover; see [`Export::cover`]. The
    /// sound's cover is kept without one.
    pub fn cover(mut self, picture: Vec<u8>) -> Self {
        self.export = self.export.cover(picture);
        self
    }

    /// Leaves out the sound's tags and cover.
    pub fn strip_metadata(mut self) -> Self {
        self.export = self.export.strip_metadata();
        self
    }

    /// Makes the video, calling `progress` with the share done (0 to 1).
    /// `progress` returning `false` cancels: the partial target is deleted
    /// and [`Error::Stopped`] returned.
    pub fn run(self, progress: impl FnMut(f64) -> bool + Send) -> Result<ExportStats> {
        if self.pictures.is_empty() {
            return Err(Error::Unsupported("no pictures".into()));
        }
        let target = self.export.target.clone();
        if self.pictures.iter().chain(&self.sound).any(|p| super::join::same_file(p, &target)) {
            return Err(Error::Unsupported("the target is one of the inputs".into()));
        }
        // On a thread of its own, as an export: on Windows its work is in the MTA.
        let result = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    #[cfg(windows)]
                    crate::mf::com_thread()?;
                    self.make(progress)
                })
                .join()
                .unwrap_or(Err(Error::Stopped("the slideshow")))
        });
        if result.is_err() {
            let _ = std::fs::remove_file(&target);
        }
        result
    }

    fn make(mut self, mut progress: impl FnMut(f64) -> bool) -> Result<ExportStats> {
        let began = Instant::now();
        let first = Picture::open(&self.pictures[0])?;
        let (width, height) = self.size.unwrap_or_else(|| default_size((first.width, first.height)));
        let sound = match &self.sound {
            Some(path) => Some(Sound::open(path)?),
            None => None,
        };
        let (starts, length) = self.timing(sound.as_ref().map(|s| s.length))?;
        let rate = self.rate.unwrap_or(match (self.hold, &sound) {
            (None, None) => (25, 1),
            (Some(hold), _) if hold.subsec_nanos() != 0 => (10, 1),
            _ => (1, 1),
        });
        let exact_fps = rate.0 as f64 / rate.1 as f64;
        let fps = exact_fps.round().clamp(1.0, 240.0) as u32;
        let keyint = self.export.keyint(exact_fps);
        let container = match self.export.container {
            Some(container) => container,
            None => container_for(&self.export.target)?,
        };
        container.check(self.export.codec, None)?;

        // The sound's tags, as an export keeps its source's.
        if let Some(path) = &self.sound {
            self.export.source = path.clone();
        }
        let tags = match self.sound.is_some() {
            true => self.export.file_metadata(),
            false => FileTags { tags: self.export.metadata.clone(), cover: self.export.cover.clone() },
        };
        let mut sound_out = match sound {
            Some(sound) => Some(sound.plan(&self, container, length)?),
            None => None,
        };
        let described = sound_out.as_ref().map(SoundPlan::described).unwrap_or_default();

        let outputs = Outputs::new(Some(self.export.target.clone()), container, None, None)?.with_metadata(tags);
        let outputs = Arc::new(Mutex::new(outputs));
        let stats = Arc::new(MuxStats {
            bytes: AtomicU64::new(0),
            video_samples: AtomicU64::new(0),
            audio_samples: AtomicU64::new(0),
        });
        let (mux_tx, mux_rx) = mpsc::sync_channel::<MuxMsg>(fps as usize * 2 + 256);
        let mut encoder = StillOut::open(&self.export, (width, height), (fps, keyint), mux_tx.clone())?;
        let writer = {
            let (outputs, stats) = (outputs.clone(), stats.clone());
            let kbps = self.export.rate.nominal_kbps();
            let codec = self.export.codec;
            let video_config = Vec::new();
            let cfg = MuxConfig { codec, kbps, width, height, fps, video_config, audio: described, trim: 0 };
            std::thread::Builder::new()
                .name("telecine slideshow writer".into())
                .spawn(move || mux::run(cfg, mux_rx, &outputs, &stats))
                .map_err(Error::Io)?
        };
        if let Some(plan) = &mut sound_out {
            plan.start(&mux_tx)?;
        }
        drop(mux_tx);

        // Each picture from the tick nearest its start to the next one's.
        let ticks = Ticks { rate, length };
        let first_ticks: Vec<i64> = starts.iter().map(|&s| ticks.nearest(s)).collect();
        let end = ticks.end();
        let shown: Vec<(usize, i64, i64)> = (0..starts.len())
            .map(|i| (i, first_ticks[i], first_ticks.get(i + 1).copied().unwrap_or(end).min(end)))
            .filter(|&(_, from, to)| to > from)
            .collect();
        let mut frames = 0u64;
        let mut cancelled = false;
        let pictures = &self.pictures;
        let video_result = std::thread::scope(|scope| -> Result<()> {
            // Pictures load and convert beside the encoder.
            let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<Vec<u8>>>(2);
            let wanted: Vec<usize> = shown.iter().map(|s| s.0).collect();
            let mut first = Some(first);
            scope.spawn(move || {
                for index in wanted {
                    let picture = match first.take().filter(|_| index == 0) {
                        Some(picture) => Ok(picture),
                        None => Picture::open(&pictures[index]),
                    };
                    let nv12 = picture.map(|p| nv12_of(&p, (width, height)));
                    if ready_tx.send(nv12).is_err() {
                        break;
                    }
                }
            });
            for &(_, from, to) in &shown {
                let nv12 = ready_rx.recv().map_err(|_| Error::Stopped("the picture reader"))??;
                for k in from..to {
                    let mut pts = ticks.time(k);
                    // The last frame ends with the video, as the file gives it a frame's time.
                    if k + 1 == end && k > 0 {
                        pts = pts.min(length - ticks.time(1)).max(ticks.time(k - 1) + 1);
                    }
                    encoder.encode(&nv12, pts)?;
                    frames += 1;
                    if !progress((pts as f64 / length.max(1) as f64).clamp(0.0, 1.0)) {
                        cancelled = true;
                        return Ok(());
                    }
                }
            }
            Ok(())
        });
        let finished = encoder.finish();
        let audio_result = sound_out.map_or(Ok(()), SoundPlan::join);
        let written = writer.join().map_err(|_| Error::Stopped("the file writer"))?;
        video_result?;
        finished?;
        audio_result?;
        written?;
        if cancelled {
            return Err(Error::Stopped("the slideshow (cancelled)"));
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

    /// When each picture starts and how long the video is, 100 ns; with a
    /// sound `sound` long.
    fn timing(&self, sound: Option<i64>) -> Result<(Vec<i64>, i64)> {
        let count = self.pictures.len() as i64;
        let hns = |d: Duration| (d.as_nanos() / 100) as i64;
        let (starts, length): (Vec<i64>, i64) = match (self.hold.map(hns), sound) {
            (Some(hold), _) if hold <= 0 => return Err(Error::Unsupported("pictures shown for no time".into())),
            (Some(hold), Some(length)) => ((0..count).map(|i| i * hold).take_while(|&s| s < length).collect(), length),
            (Some(hold), None) => ((0..count).map(|i| i * hold).collect(), count * hold),
            (None, Some(length)) => {
                ((0..count).map(|i| (i as i128 * length as i128 / count as i128) as i64).collect(), length)
            }
            (None, None) => {
                let (num, den) = self.rate.unwrap_or((25, 1));
                let at = |i: i64| (i as i128 * den as i128 * HNS_PER_SEC as i128 / num as i128) as i64;
                ((0..count).map(at).collect(), at(count))
            }
        };
        if length <= 0 {
            return Err(Error::Unsupported("the sound has no length".into()));
        }
        Ok((starts, length))
    }
}

/// The ticks of the video's frame rate, within its length.
struct Ticks {
    rate: (u32, u32),
    length: i64,
}

impl Ticks {
    fn time(&self, k: i64) -> i64 {
        let (num, den) = self.rate;
        ((k as i128 * den as i128 * HNS_PER_SEC as i128 + num as i128 / 2) / num as i128) as i64
    }

    fn nearest(&self, time: i64) -> i64 {
        let (num, den) = self.rate;
        let per = den as i128 * HNS_PER_SEC as i128;
        ((time as i128 * num as i128 + per / 2) / per) as i64
    }

    /// The first tick at or after the end, at least one.
    fn end(&self) -> i64 {
        let (num, den) = self.rate;
        let per = den as i128 * HNS_PER_SEC as i128;
        (((self.length as i128 * num as i128 + per - 1) / per) as i64).max(1)
    }
}

/// The first picture's size, at most 1080 pixels tall, on even numbers.
fn default_size((width, height): (u32, u32)) -> (u32, u32) {
    super::output_size(width, height, Some(1080))
}

/// `picture` fitted into a black `size` frame as BT.709 NV12; transparent
/// parts are black.
fn nv12_of(picture: &Picture, (width, height): (u32, u32)) -> Vec<u8> {
    let (x, y, w, h) = fit((picture.width, picture.height), (width, height));
    let mut scaled = vec![0u8; w as usize * h as usize * 4];
    let stride = picture.width as usize * 4;
    Scaler::new((picture.width, picture.height), (w, h), 4).run(&picture.pixels, 0, stride, &mut scaled);
    let mut canvas = vec![0u8; width as usize * height as usize * 4];
    for px in canvas.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
    let row = w as usize * 4;
    for (r, line) in scaled.chunks_exact(row).enumerate() {
        let at = ((y as usize + r) * width as usize + x as usize) * 4;
        for (out, px) in canvas[at..at + row].as_chunks_mut::<4>().0.iter_mut().zip(line.as_chunks::<4>().0) {
            let alpha = px[3] as u32;
            for c in 0..3 {
                out[c] = ((px[c] as u32 * alpha + 127) / 255) as u8;
            }
        }
    }
    let mut nv12 = Nv12::new(width, height);
    to_nv12(&canvas, (width as usize, height as usize), &mut nv12);
    nv12.data
}

/// The sound of a slideshow.
struct Sound {
    path: PathBuf,
    track: Track,
    length: i64,
}

impl Sound {
    fn open(path: &Path) -> Result<Self> {
        let demuxer = open_demuxer(path)?;
        let track = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Audio { .. })).cloned();
        let track = track.ok_or_else(|| Error::Unsupported(format!("{} has no audio", path.display())))?;
        let length = (crate::media::probe(path)?.duration.as_nanos() / 100) as i64;
        Ok(Self { path: path.to_path_buf(), track, length })
    }

    /// Copied when the container carries it as it is and no other codec
    /// is asked for, else encoded.
    fn plan(self, show: &Slideshow, container: Container, length: i64) -> Result<SoundPlan> {
        let TrackKind::Audio { codec, .. } = self.track.kind else { unreachable!() };
        let name = self.path.file_stem().map_or_else(|| "Sound".to_string(), |s| s.to_string_lossy().into_owned());
        if show.audio_codec.is_none_or(|asked| asked == codec)
            && let Ok(mut described) = crate::packet_recorder::copied(&self.track, name.clone())
            && container.check(show.export.codec, Some(described.codec)).is_ok()
            && container.carries(&described).is_ok()
        {
            described.name = name;
            // Priming before where the sound starts, hidden.
            let mut demuxer = open_demuxer(&self.path)?;
            let first = std::iter::from_fn(|| demuxer.read().ok().flatten()).find(|p| p.track == self.track.id);
            let first = first.map_or(0, |p| p.pts);
            let rate = described.sample_rate;
            described.delay += crate::packet_recorder::priming(codec, rate, self.track.audio_start, first);
            return Ok(SoundPlan::Copy { sound: self, described, length, thread: None });
        }
        let usual = if container == Container::WebM { AudioCodec::Opus } else { AudioCodec::Aac };
        let codec = show.audio_codec.unwrap_or(usual);
        container.check(show.export.codec, Some(codec))?;
        let mut settings = show.export.audio_settings();
        settings.codec = codec;
        let planned = audio::added_input(&self.path, 0, length)?;
        Ok(SoundPlan::Encode(Tracks::open(vec![planned], &settings, length)?))
    }
}

/// The sound copied or encoded.
enum SoundPlan {
    Copy { sound: Sound, described: AudioTrack, length: i64, thread: Option<std::thread::JoinHandle<Result<()>>> },
    Encode(Tracks),
}

impl SoundPlan {
    fn described(&self) -> Vec<AudioTrack> {
        match self {
            Self::Copy { described, .. } => vec![described.clone()],
            Self::Encode(tracks) => tracks.described.clone(),
        }
    }

    fn start(&mut self, mux: &SyncSender<MuxMsg>) -> Result<()> {
        match self {
            Self::Encode(tracks) => tracks.start(mux),
            Self::Copy { sound, described, length, thread } => {
                let (path, track, described, length, mux) =
                    (sound.path.clone(), sound.track.clone(), described.clone(), *length, mux.clone());
                let spawned = std::thread::Builder::new().name("telecine sound copy".into()).spawn(move || {
                    let result = copy_sound(&path, &track, &described, length, &mux);
                    let _ = mux.send(MuxMsg::AudioEnd(0));
                    result
                });
                *thread = Some(spawned.map_err(Error::Io)?);
            }
        }
        Ok(())
    }

    fn join(self) -> Result<()> {
        match self {
            Self::Encode(tracks) => tracks.join(),
            Self::Copy { thread, .. } => {
                thread.map_or(Ok(()), |t| t.join().unwrap_or(Err(Error::Stopped("the sound copy"))))
            }
        }
    }
}

/// Copies the packets of `track` of `path` as audio track 0, timed from
/// the first, up to `length` (100 ns) after the priming the file hides. The
/// rest of the packet that reaches past it, or past where the sound ends,
/// is padding the file hides too.
fn copy_sound(path: &Path, track: &Track, described: &AudioTrack, length: i64, mux: &SyncSender<MuxMsg>) -> Result<()> {
    use crate::packet_recorder::{decoder_delay, split, Sizes};
    let mut demuxer = open_demuxer(path)?;
    let mut sizes = Sizes::new(described);
    let rate = described.sample_rate.max(1) as i64;
    let hns = HNS_PER_SEC as i128;
    let to_samples = |t: i64| (t as i128 * rate as i128 + hns / 2).div_euclid(hns) as i64;
    let mut at = 0i64;
    let mut first = None;
    while let Some(packet) = demuxer.read()? {
        if packet.track != track.id {
            continue;
        }
        // In samples from the first packet, as the file has them.
        let first = *first.get_or_insert(packet.pts);
        let mut stop = to_samples(length) + described.delay as i64;
        if let Some(end) = demuxer.tracks().iter().find(|t| t.id == track.id).and_then(|t| t.audio_end) {
            stop = stop.min(to_samples(end + decoder_delay(track) - first));
        }
        let pieces = split(described.codec, &packet.data);
        let count = pieces.len().max(1) as i64;
        for piece in pieces {
            if at >= stop {
                return Ok(());
            }
            let pts = at * HNS_PER_SEC / rate;
            let samples = sizes.samples(piece, packet.duration / count);
            let padding = (at + samples as i64 - stop).clamp(0, samples as i64) as u32;
            at += samples as i64;
            let packet = Packet { pts, dts: pts, key: true, data: piece.to_vec() };
            let message = MuxMsg::AudioSized(0, packet, samples, padding);
            mux.send(message).map_err(|_| Error::Stopped("the file writer"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_the_pictures() {
        let show = |hold: Option<u64>| {
            let mut show = Slideshow::new(["a.png", "b.png", "c.png"], "x.mp4");
            if let Some(ms) = hold {
                show = show.duration(Duration::from_millis(ms));
            }
            show
        };
        let s = HNS_PER_SEC;
        assert_eq!(show(None).timing(None).unwrap(), (vec![0, s / 25, 2 * s / 25], 3 * s / 25));
        assert_eq!(show(Some(2000)).timing(None).unwrap(), (vec![0, 2 * s, 4 * s], 6 * s));
        assert_eq!(show(None).timing(Some(9 * s)).unwrap(), (vec![0, 3 * s, 6 * s], 9 * s));
        // The last picture to the end of the sound; those after it left out.
        assert_eq!(show(Some(5000)).timing(Some(12 * s)).unwrap(), (vec![0, 5 * s, 10 * s], 12 * s));
        assert_eq!(show(Some(5000)).timing(Some(7 * s)).unwrap(), (vec![0, 5 * s], 7 * s));
        let ticks = Ticks { rate: (1, 1), length: 7 * s + 1 };
        assert_eq!((ticks.end(), ticks.nearest(s * 5 / 2 - 1), ticks.time(3)), (8, 2, 3 * s));
    }

    #[test]
    fn fits_pictures_in_black() {
        // A white picture twice as wide as tall, into a square: bars above and below.
        let white = Picture { width: 8, height: 4, pixels: vec![255; 8 * 4 * 4] };
        let nv12 = nv12_of(&white, (8, 8));
        let luma = &nv12[..64];
        assert!(luma[..16].iter().all(|&y| y == 16), "{luma:?}");
        assert!(luma[16..48].iter().all(|&y| y == 235), "{luma:?}");
        assert!(luma[48..].iter().all(|&y| y == 16), "{luma:?}");
        assert!(nv12[64..].iter().all(|&c| c == 128));
        assert_eq!(default_size((3000, 3000)), (1080, 1080));
        assert_eq!(default_size((641, 479)), (640, 478));
    }

    const SOUND: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/export/testdata/two_tracks.mp4");

    /// A scratch directory for one test, removed after.
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("telecine-slides-{}-{name}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        /// A `width` x `height` picture of one colour, saved as `name`.
        fn picture(&self, name: &str, (width, height): (u32, u32), bgra: [u8; 4]) -> PathBuf {
            let path = self.0.join(name);
            let pixels = bgra.repeat(width as usize * height as usize);
            Picture { width, height, pixels }.save(&path).unwrap();
            path
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// VP9, which every system encodes on the CPU; None without a GPU on
    /// Windows, where the picture work needs one.
    fn vp9(show: Slideshow) -> Option<ExportStats> {
        #[cfg(windows)]
        if crate::gpu::Gpu::new().is_err() {
            return None;
        }
        Some(show.codec(VideoCodec::Vp9).run(|_| true).unwrap())
    }

    /// The frames' count and size, the first frame's top left and middle
    /// luma, and the audio codecs.
    fn read_back(path: &Path) -> (usize, (u32, u32), (u8, u8), Vec<AudioCodec>) {
        let mut reader = crate::video_reader::VideoReader::open(path, crate::Decoder::Cpu).unwrap();
        let (mut count, mut size, mut luma) = (0, (0, 0), (0, 0));
        let mut readback = crate::FrameReader::new();
        while let Some(frame) = reader.read().unwrap() {
            if count == 0 {
                size = (frame.width, frame.height);
                let bgra = readback.bgra(&frame, frame.width, frame.height).unwrap().to_vec();
                let at = |x: u32, y: u32| bgra[((y * frame.width + x) * 4 + 1) as usize];
                luma = (at(0, 0), at(frame.width / 2, frame.height / 2));
            }
            count += 1;
        }
        let audio = open_demuxer(path)
            .unwrap()
            .tracks()
            .iter()
            .filter_map(|t| match t.kind {
                TrackKind::Audio { codec, .. } => Some(codec),
                _ => None,
            })
            .collect();
        (count, size, luma, audio)
    }

    fn length(path: &Path) -> f64 {
        crate::media::probe(path).unwrap().duration.as_secs_f64()
    }

    #[test]
    fn a_picture_lasts_as_long_as_its_sound() {
        let dir = Scratch::new("cover");
        let cover = dir.picture("cover.png", (64, 48), [40, 200, 90, 255]);
        let sound = length(Path::new(SOUND));
        // AAC copied into Matroska.
        let out = dir.0.join("song.mkv");
        let Some(stats) = vp9(Slideshow::new([&cover], &out).sound(SOUND)) else { return };
        assert_eq!((stats.frames, stats.width, stats.height), (2, 64, 48));
        let (frames, size, (_, middle), audio) = read_back(&out);
        assert_eq!((frames, size, audio), (2, (64, 48), vec![AudioCodec::Aac]));
        assert!(middle > 100, "{middle}");
        assert!((length(&out) - sound).abs() < 0.05, "{} against {sound}", length(&out));

        // MP3 copied into MP4, FLAC encoded as Opus into WebM.
        let mp3 = dir.0.join("tone.mp3");
        crate::save_audio(SOUND, 0, &mp3).unwrap();
        let out = dir.0.join("song.mp4");
        vp9(Slideshow::new([&cover], &out).sound(&mp3)).unwrap();
        assert_eq!(read_back(&out).3, vec![AudioCodec::Mp3]);
        assert!((length(&out) - length(&mp3)).abs() < 0.05, "{} against {}", length(&out), length(&mp3));
        let flac = dir.0.join("tone.flac");
        crate::save_audio(SOUND, 0, &flac).unwrap();
        let out = dir.0.join("song.webm");
        if cfg!(any(windows, feature = "opus")) {
            vp9(Slideshow::new([&cover], &out).sound(&flac)).unwrap();
            assert_eq!(read_back(&out).3, vec![AudioCodec::Opus]);
            assert!((length(&out) - sound).abs() < 0.05, "{} against {sound}", length(&out));
        }
    }

    #[test]
    fn a_slideshow_fits_each_picture() {
        let dir = Scratch::new("show");
        let wide = dir.picture("a.png", (96, 48), [255, 255, 255, 255]);
        let tall = dir.picture("b.jpg", (30, 60), [0, 0, 255, 255]);
        let square = dir.picture("c.bmp", (50, 50), [0, 255, 0, 255]);
        let out = dir.0.join("show.mkv");
        let show = Slideshow::new([&wide, &tall, &square], &out).duration(Duration::from_millis(1500)).frame_rate(2, 1);
        let Some(stats) = vp9(show) else { return };
        assert_eq!((stats.frames, stats.width, stats.height), (9, 96, 48));
        let (frames, size, (corner, middle), _) = read_back(&out);
        assert_eq!((frames, size), (9, (96, 48)));
        assert!(corner > 200 && middle > 200, "{corner} {middle}");
        assert!((length(&out) - 4.5).abs() < 0.05, "{}", length(&out));

        // A numbered sequence, one frame each, into a square with bars.
        for (k, picture) in [&wide, &tall, &square].into_iter().enumerate() {
            std::fs::copy(picture, dir.0.join(format!("f-{:03}.png", k + 1))).unwrap_or_else(|_| {
                Picture::open(picture).unwrap().save(&dir.0.join(format!("f-{:03}.png", k + 1))).unwrap();
                0
            });
        }
        let out = dir.0.join("frames.mkv");
        let show = Slideshow::numbered(dir.0.join("f-%03d.png"), &out).unwrap().size(64, 64);
        let Some(stats) = vp9(show) else { return };
        assert_eq!((stats.frames, stats.width, stats.height), (3, 64, 64));
        let (frames, size, (corner, middle), _) = read_back(&out);
        assert_eq!((frames, size), (3, (64, 64)));
        assert!(corner < 30 && middle > 200, "{corner} {middle}");
        assert!((length(&out) - 0.12).abs() < 0.02, "{}", length(&out));
    }
}
