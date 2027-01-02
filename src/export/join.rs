//! Joining files one after another: copied when their tracks match, else
//! encoded again into one size with the export's encoders.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::audio::{self, Input, CHANNELS, SAMPLE_RATE};
use super::sound::SoundOut;
use super::{container_for, output_size, Export};
use crate::clock::HNS_PER_SEC;
use crate::codec::{AudioCodec, RateControl, VideoCodec};
use crate::error::{Error, Result};
use crate::media;
use crate::mux::{self, AudioTrack, MuxConfig, MuxMsg, MuxStats};
use crate::output::{Container, Outputs};
use crate::tuning::{Encoder, Tuning};
use crate::{Decoder, Track};

/// How [`Join`] joins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum JoinMethod {
    /// Copies when every file has the first one's tracks and formats,
    /// else encodes.
    #[default]
    Auto,
    /// Copies the packets as they are; fails when the files differ.
    Copy,
    /// Encodes again, whatever the files are.
    Encode,
}

/// What [`Join::run`] wrote.
#[derive(Clone, Debug, Default)]
pub struct JoinStats {
    /// The packets were copied, not encoded again.
    pub copied: bool,
    /// Length of the file.
    pub duration: Duration,
    /// Size of the file.
    pub bytes: u64,
    /// Width of the video, when encoded.
    pub width: u32,
    /// Height of the video, when encoded.
    pub height: u32,
}

/// Joins files one after another into one.
///
/// Files whose tracks match the first one's (the same video codec, size
/// and settings, as many audio tracks in the same formats), such as clips
/// of one camera or recorder, are copied without encoding, each going on
/// where the one before ended. Fragmented MP4 recordings with the same
/// tracks are joined as [`join`](crate::join) does.
///
/// Files that differ in size, codec, frame rate or sound are encoded again
/// as an [`Export`] encodes: each picture scaled into the first file's size
/// (or [`size`](Self::size)) with black bars where its shape differs, the
/// sound as 48 kHz stereo with silence where a file has none. Frames keep
/// their times, so files of other frame rates keep theirs. The first
/// file's tags are kept.
///
/// ```no_run
/// let stats = telecine::Join::new(["a.mp4", "b.mkv", "c.mov"], "all.mp4")
///     .size(1920, 1080)
///     .run(|done| { println!("{:.0}%", done * 100.0); true })?;
/// println!("copied: {}", stats.copied);
/// # Ok::<(), telecine::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Join {
    sources: Vec<PathBuf>,
    method: JoinMethod,
    size: Option<(u32, u32)>,
    /// The encoding settings, container and tags.
    export: Export,
}

impl Join {
    /// Joins `sources`, in order, into `target`, in the container its
    /// extension names; encoding, when it has to, as [`Export::new`] does.
    pub fn new(sources: impl IntoIterator<Item = impl AsRef<Path>>, target: impl AsRef<Path>) -> Self {
        let sources: Vec<PathBuf> = sources.into_iter().map(|s| s.as_ref().to_path_buf()).collect();
        let first = sources.first().cloned().unwrap_or_default();
        Self { sources, method: JoinMethod::Auto, size: None, export: Export::new(first, target) }
    }

    /// Copy, encode, or copy when it can; see [`JoinMethod`].
    pub fn method(mut self, method: JoinMethod) -> Self {
        self.method = method;
        self
    }

    /// When encoding, the size of the video: each file is scaled into it,
    /// keeping its shape, with black bars. The first file's by default.
    pub fn size(mut self, width: u32, height: u32) -> Self {
        self.size = Some((width.max(2) & !1, height.max(2) & !1));
        self
    }

    /// When encoding, the video codec; see [`Export::codec`].
    pub fn codec(mut self, codec: VideoCodec) -> Self {
        self.export = self.export.codec(codec);
        self
    }

    /// When encoding, which encoder; see [`Export::encoder`].
    pub fn encoder(mut self, encoder: Encoder) -> Self {
        self.export = self.export.encoder(encoder);
        self
    }

    /// When encoding, the encoder's settings; see [`Export::tuning`].
    pub fn tuning(mut self, tuning: Tuning) -> Self {
        self.export = self.export.tuning(tuning);
        self
    }

    /// When encoding, which decoder reads the files; see [`Export::decoder`].
    pub fn decoder(mut self, decoder: Decoder) -> Self {
        self.export = self.export.decoder(decoder);
        self
    }

    /// When encoding, the video rate control; see [`Export::rate`].
    pub fn rate(mut self, rate: RateControl) -> Self {
        self.export = self.export.rate(rate);
        self
    }

    /// When encoding, seconds from one keyframe to the next; see
    /// [`Export::keyframe_interval`].
    pub fn keyframe_interval(mut self, secs: f64) -> Self {
        self.export = self.export.keyframe_interval(secs);
        self
    }

    /// When encoding, the audio codec, AAC by default.
    pub fn audio_codec(mut self, codec: AudioCodec) -> Self {
        self.export = self.export.audio_codec(codec);
        self
    }

    /// When encoding, the audio bitrate, 192 kbit/s by default.
    pub fn audio_bitrate_kbps(mut self, kbps: u32) -> Self {
        self.export = self.export.audio_bitrate_kbps(kbps);
        self
    }

    /// Overrides the container chosen by the target's extension.
    pub fn container(mut self, container: Container) -> Self {
        self.export = self.export.container(container);
        self
    }

    /// Tags the file; see [`Export::metadata`]. The first file's tags are kept.
    pub fn metadata(mut self, key: &str, value: &str) -> Self {
        self.export = self.export.metadata(key, value);
        self
    }

    /// Leaves out the first file's tags; see [`Export::strip_metadata`].
    pub fn strip_metadata(mut self) -> Self {
        self.export = self.export.strip_metadata();
        self
    }

    /// Joins, calling `progress` with the share done (0 to 1) as it goes.
    /// `progress` returning `false` cancels: the partial target is deleted
    /// and [`Error::Stopped`] returned.
    pub fn run(self, mut progress: impl FnMut(f64) -> bool + Send) -> Result<JoinStats> {
        if self.sources.is_empty() {
            return Err(Error::Unsupported("nothing to join".into()));
        }
        let target = self.export.target.clone();
        if self.sources.iter().any(|s| same_file(s, &target)) {
            return Err(Error::Unsupported("the target is one of the files to join".into()));
        }
        let container = match self.export.container {
            Some(container) => container,
            None => container_for(&target)?,
        };
        let mut copy = self.method != JoinMethod::Encode;
        if self.method == JoinMethod::Auto {
            copy = crate::join::all_fragmented(&self.sources) || crate::join::copy_mismatch(&self.sources)?.is_none();
        }
        if !copy {
            return self.encode(container, progress);
        }
        let tags = self.copied_metadata();
        let duration = if crate::join::all_fragmented(&self.sources) {
            let duration = crate::join::join_fragments(&self.sources, &target, container, Some(&tags))?;
            progress(1.0);
            duration
        } else {
            if let Some(why) = crate::join::copy_mismatch(&self.sources)? {
                return Err(Error::Unsupported(format!("{why}: encode to join them")));
            }
            crate::join::copy_join(&self.sources, &target, container, &tags, &mut progress)?
        };
        let bytes = std::fs::metadata(&target).map_or(0, |m| m.len());
        Ok(JoinStats { copied: true, duration, bytes, width: 0, height: 0 })
    }

    /// The tags of a copy: the first file's unless stripped, then those given.
    fn copied_metadata(&self) -> Vec<(String, String)> {
        let mut tags = Vec::new();
        if self.export.keep_metadata
            && let Ok(demuxer) = crate::demuxer::open_demuxer(&self.export.source)
        {
            tags = demuxer.metadata().to_vec();
        }
        for (key, value) in &self.export.metadata {
            crate::metadata::set(&mut tags, key, value);
        }
        tags
    }

    fn encode(self, container: Container, progress: impl FnMut(f64) -> bool + Send) -> Result<JoinStats> {
        let target = self.export.target.clone();
        // On a thread of its own, as an export: on Windows its work is in the MTA.
        let result = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    #[cfg(windows)]
                    crate::mf::com_thread()?;
                    self.encode_here(container, progress)
                })
                .join()
                .unwrap_or(Err(Error::Stopped("the join")))
        });
        if result.is_err() {
            let _ = std::fs::remove_file(&target);
        }
        result
    }

    fn encode_here(self, container: Container, mut progress: impl FnMut(f64) -> bool) -> Result<JoinStats> {
        // Each file's length, and where it starts in the join.
        let mut pieces = Vec::new();
        let mut at = 0;
        for source in &self.sources {
            let info = media::probe(source)?;
            let video = info.video.ok_or_else(|| Error::Unsupported(format!("{} has no video", source.display())))?;
            let length = (info.duration.as_nanos() / 100) as i64;
            if length <= 0 {
                return Err(Error::Unsupported(format!("{} has no length", source.display())));
            }
            let tracks = audio::audio_tracks(source)?;
            let names = info.audio.iter().map(|a| a.name.clone()).collect();
            let size = (video.width, video.height);
            pieces.push(Piece { path: source.clone(), offset: at, length, size, fps: video.fps, tracks, names });
            at += length;
        }
        let first = &pieces[0];
        let fps = first.fps.round().clamp(1.0, 240.0) as u32;
        let (width, height) = match self.size {
            Some(size) => size,
            None => {
                let aspect = crate::video_reader::VideoReader::open(&first.path, self.export.decoder)
                    .and_then(|mut reader| reader.read())
                    .ok()
                    .flatten()
                    .map_or((1, 1), |frame| frame.sample_aspect);
                let mut width = first.size.0;
                if aspect.0 > 0 && aspect.1 > 0 && aspect.0 != aspect.1 {
                    width = ((width as u64 * aspect.0 as u64 + aspect.1 as u64 / 2) / aspect.1 as u64).max(2) as u32;
                }
                output_size(width, first.size.1, None)
            }
        };
        let tracks = pieces.iter().map(|p| p.tracks.len()).max().unwrap_or(0);
        let codec = self.export.codec;
        container.check(codec, (tracks > 0).then_some(self.export.audio_codec))?;

        let mut metadata = self.copied_metadata();
        metadata.retain(|(key, _)| key != "encoder" || self.export.metadata.iter().any(|(k, _)| k == key));
        let outputs = Outputs::new(Some(self.export.target.clone()), container, None, None)?.with_metadata(metadata);
        let outputs = Arc::new(Mutex::new(outputs));
        let stats = Arc::new(MuxStats {
            bytes: AtomicU64::new(0),
            video_samples: AtomicU64::new(0),
            audio_samples: AtomicU64::new(0),
        });
        let (mux_tx, mux_rx) = mpsc::sync_channel::<MuxMsg>(fps as usize * 2 + 256);
        let pieces = Arc::new(pieces);
        let mut described = Vec::new();
        let mut threads = Vec::new();
        for track in 0..tracks {
            let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<AudioTrack>>(1);
            let (pieces, mux) = (pieces.clone(), mux_tx.clone());
            let (codec, kbps) = (self.export.audio_codec, self.export.audio_kbps);
            threads.push(std::thread::spawn(move || -> Result<()> {
                #[cfg(windows)]
                crate::mf::com_thread()?;
                let name = pieces.iter().find_map(|p| p.names.get(track).cloned().flatten());
                let name = name.unwrap_or_else(|| format!("Track {}", track + 1));
                let encoder = match SoundOut::new(codec, SAMPLE_RATE, CHANNELS as u32, kbps) {
                    Ok(encoder) => {
                        let _ = ready_tx.send(Ok(encoder.track(&name)));
                        encoder
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return Ok(());
                    }
                };
                let result = sound(&pieces, track, encoder, &mux);
                let _ = mux.send(MuxMsg::AudioEnd(track));
                result
            }));
            described.push(ready_rx.recv().map_err(|_| Error::Stopped("an audio track"))??);
        }
        let writer = {
            let (outputs, stats) = (outputs.clone(), stats.clone());
            let kbps = self.export.rate.nominal_kbps();
            let audio = described;
            let cfg = MuxConfig { codec, kbps, width, height, fps, video_config: Vec::new(), audio, trim: 0 };
            std::thread::Builder::new()
                .name("telecine join writer".into())
                .spawn(move || mux::run(cfg, mux_rx, &outputs, &stats))
                .map_err(Error::Io)?
        };
        let total = pieces.last().map_or(1, |p| p.offset + p.length).max(1);
        #[cfg(windows)]
        let video = super::windows::join::video(&self.export, &pieces, (width, height), fps, mux_tx, &mut progress);
        #[cfg(not(windows))]
        let video = super::portable::join::video(&self.export, &pieces, (width, height), fps, mux_tx, &mut progress);
        let audio_result: Result<()> =
            threads.into_iter().try_for_each(|t| t.join().map_err(|_| Error::Stopped("an audio track"))?);
        let written = writer.join().map_err(|_| Error::Stopped("the file writer"))?;
        let cancelled = video?;
        audio_result?;
        written?;
        if cancelled {
            return Err(Error::Stopped("the join (cancelled)"));
        }
        progress(1.0);
        Ok(JoinStats {
            copied: false,
            duration: Duration::from_nanos(total as u64 * 100),
            bytes: stats.bytes.load(std::sync::atomic::Ordering::Relaxed),
            width,
            height,
        })
    }
}

/// One file of an encoded join.
pub(super) struct Piece {
    pub path: PathBuf,
    /// Where it starts in the join, 100 ns.
    pub offset: i64,
    /// How long it plays, 100 ns.
    pub length: i64,
    /// Its picture's size.
    pub size: (u32, u32),
    pub fps: f64,
    /// Its audio tracks, and their titles.
    tracks: Vec<Track>,
    names: Vec<Option<String>>,
}

/// Encodes audio track `track` of every piece one after another, each cut or
/// filled with silence to the piece's length; silence for pieces without it.
fn sound(pieces: &[Piece], track: usize, mut encoder: SoundOut, mux: &SyncSender<MuxMsg>) -> Result<()> {
    let channels = CHANNELS as usize;
    let to_frames = |t: i64| (t as i128 * SAMPLE_RATE as i128 / HNS_PER_SEC as i128) as i64;
    let mut packets = Vec::new();
    let send = |packets: &mut Vec<mux::Packet>| -> Result<()> {
        for packet in packets.drain(..) {
            mux.send(MuxMsg::Audio(track, packet)).map_err(|_| Error::Stopped("the file writer"))?;
        }
        Ok(())
    };
    let silence = vec![0f32; 4096 * channels];
    let mut written = 0i64;
    for piece in pieces {
        // The sample count the piece ends at, so rounding doesn't add up.
        let end = to_frames(piece.offset + piece.length);
        if let Some(source) = piece.tracks.get(track) {
            let origin = crate::demuxer::first_shown(&piece.path, video_id(&piece.path)?)?;
            let path = piece.path.clone();
            let cut = Input { path, track: source.clone(), origin, range: (0, piece.length), retimed: false };
            cut.read((SAMPLE_RATE, CHANNELS), |samples| {
                let room = ((end - written).max(0) as usize).min(samples.len() / channels);
                encoder.encode(&samples[..room * channels], &mut packets)?;
                written += room as i64;
                send(&mut packets)
            })?;
        }
        while written < end {
            let piece = ((end - written) as usize).min(4096);
            encoder.encode(&silence[..piece * channels], &mut packets)?;
            written += piece as i64;
            send(&mut packets)?;
        }
    }
    encoder.finish(&mut packets)?;
    encoder.send_last(track, &mut packets, mux)
}

/// The id of the first video track of `path`.
fn video_id(path: &Path) -> Result<u32> {
    let demuxer = crate::demuxer::open_demuxer(path)?;
    let video = demuxer.tracks().iter().find(|t| matches!(t.kind, crate::TrackKind::Video { .. }));
    Ok(video.ok_or(Error::Unsupported("the file has no video".into()))?.id)
}

/// Whether `a` and `b` name the same file.
pub(super) fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// Where a picture of `size` goes in a `frame`: as large as fits with its
/// shape, centered, on even numbers.
#[cfg_attr(windows, allow(dead_code))]
pub(super) fn fit(size: (u32, u32), frame: (u32, u32)) -> (u32, u32, u32, u32) {
    let (w, h) = (size.0.max(1) as u64, size.1.max(1) as u64);
    let (fw, fh) = (frame.0 as u64, frame.1 as u64);
    let (out_w, out_h) = if w * fh >= h * fw { (fw, (h * fw + w / 2) / w) } else { ((w * fh + h / 2) / h, fh) };
    let (out_w, out_h) = ((out_w as u32).clamp(2, frame.0) & !1, (out_h as u32).clamp(2, frame.1) & !1);
    (((frame.0 - out_w) / 2) & !1, ((frame.1 - out_h) / 2) & !1, out_w, out_h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_pictures_with_bars() {
        assert_eq!(fit((1920, 1080), (1280, 720)), (0, 0, 1280, 720));
        assert_eq!(fit((640, 480), (1280, 720)), (160, 0, 960, 720));
        assert_eq!(fit((1080, 1920), (1280, 720)), (438, 0, 404, 720));
        assert_eq!(fit((1920, 800), (1280, 720)), (0, 94, 1280, 532));
    }
}
