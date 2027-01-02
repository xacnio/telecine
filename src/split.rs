//! Cutting a file into parts without encoding again, at keyframes.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::clock::HNS_PER_SEC;
use crate::demuxer::{open_demuxer, Packet};
use crate::error::{Error, Result};
use crate::join::{frame_rate, parts, Parts};
use crate::output::Container;
use crate::packet_recorder::PacketRecorder;

/// Cuts a file into parts one after another without encoding, each
/// starting at a keyframe: every so long, at given times or before a part
/// grows past a size. Parts are named after the target with a number:
/// `clip.mp4` gives `clip-001.mp4`, `clip-002.mp4`, and so on. Each part's
/// times start at zero; the source's tags are kept.
///
/// A part starts at the first keyframe at or after its time, so parts are
/// as long as the keyframes allow.
///
/// ```no_run
/// use std::time::Duration;
/// let parts = telecine::Split::new("long.mp4", "part.mp4").every(Duration::from_secs(60)).run(|_| true)?;
/// for part in parts {
///     println!("{}: {:.1} s", part.path.display(), part.duration.as_secs_f64());
/// }
/// # Ok::<(), telecine::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Split {
    source: PathBuf,
    target: PathBuf,
    every: Option<Duration>,
    at: Vec<Duration>,
    max_bytes: Option<u64>,
    container: Option<Container>,
    metadata: Vec<(String, String)>,
    keep_metadata: bool,
}

/// A part [`Split::run`] wrote.
#[derive(Clone, Debug)]
pub struct SplitPart {
    /// Where it is.
    pub path: PathBuf,
    /// Where it starts in the source, from the source's first keyframe.
    pub start: Duration,
    /// How long it plays.
    pub duration: Duration,
    /// Its size.
    pub bytes: u64,
}

impl Split {
    /// Splits `source` into parts named after `target`, in the container
    /// `target`'s extension names.
    pub fn new(source: impl AsRef<Path>, target: impl AsRef<Path>) -> Self {
        Self {
            source: source.as_ref().to_path_buf(),
            target: target.as_ref().to_path_buf(),
            every: None,
            at: Vec::new(),
            max_bytes: None,
            container: None,
            metadata: Vec::new(),
            keep_metadata: true,
        }
    }

    /// Starts a part every `length`.
    pub fn every(mut self, length: Duration) -> Self {
        self.every = Some(length);
        self
    }

    /// Starts parts at these times from the start.
    pub fn at(mut self, times: impl IntoIterator<Item = Duration>) -> Self {
        self.at = times.into_iter().collect();
        self.at.sort();
        self
    }

    /// Starts a new part before one would grow past `bytes`, unless a
    /// single stretch from keyframe to keyframe is larger.
    pub fn max_bytes(mut self, bytes: u64) -> Self {
        self.max_bytes = Some(bytes.max(1));
        self
    }

    /// Overrides the container chosen by the target's extension.
    pub fn container(mut self, container: Container) -> Self {
        self.container = Some(container);
        self
    }

    /// Tags each part; see [`PacketRecorderBuilder::metadata`](crate::PacketRecorderBuilder::metadata).
    /// The source's tags are kept.
    pub fn metadata(mut self, key: &str, value: &str) -> Self {
        self.metadata.retain(|(k, _)| *k != crate::metadata::key(key));
        self.metadata.push((crate::metadata::key(key), value.to_string()));
        self
    }

    /// Leaves out the source's tags.
    pub fn strip_metadata(mut self) -> Self {
        self.keep_metadata = false;
        self
    }

    /// Where part `index` (from 0) goes.
    fn part_path(&self, index: usize) -> PathBuf {
        let stem = self.target.file_stem().map_or_else(|| "part".into(), |s| s.to_string_lossy().into_owned());
        let mut name = format!("{stem}-{:03}", index + 1);
        if let Some(extension) = self.target.extension() {
            name = format!("{name}.{}", extension.to_string_lossy());
        }
        self.target.with_file_name(name)
    }

    /// Splits, calling `progress` with the share done (0 to 1) as it goes;
    /// `progress` returning `false` stops after the part being written.
    pub fn run(self, mut progress: impl FnMut(f64) -> bool) -> Result<Vec<SplitPart>> {
        if self.every.is_none() && self.at.is_empty() && self.max_bytes.is_none() {
            return Err(Error::Unsupported("say where to split: every, at or max_bytes".into()));
        }
        if self.every.is_some_and(|d| d.is_zero()) {
            return Err(Error::Unsupported("parts can't be empty".into()));
        }
        let container = match self.container {
            Some(container) => container,
            None => container_for(&self.target)?,
        };
        let mut demuxer = open_demuxer(&self.source)?;
        let Parts { video, audio } = parts(&demuxer).ok_or_else(|| Error::Unsupported("the file has no video".into()))?;
        let fps = frame_rate(&mut demuxer, video.id).unwrap_or(60);
        let mut demuxer = open_demuxer(&self.source)?;
        let mut tags = if self.keep_metadata { demuxer.metadata().to_vec() } else { Vec::new() };
        let cover = demuxer.cover().filter(|_| self.keep_metadata).map(<[u8]>::to_vec);
        for (key, value) in &self.metadata {
            crate::metadata::set(&mut tags, key, value);
        }
        let length = demuxer.duration().unwrap_or(0).max(1);
        let audio_ids: Vec<u32> = audio.iter().map(|t| t.id).collect();

        let mut writer = Writer {
            split: &self,
            container,
            fps,
            video: &video,
            audio: &audio,
            tags: &tags,
            cover: cover.as_deref(),
            recorder: None,
            written: Vec::new(),
            bytes: 0,
            origin: None,
            next_time: 0,
            times: self.at.iter().map(|t| (t.as_nanos() / 100) as i64).collect(),
            audio_ends: Vec::new(),
        };
        writer.next_time = writer.next_cut(-1);
        // Stretches from one keyframe to the next, and sound not yet placed.
        let mut gops: VecDeque<Gop> = VecDeque::new();
        let mut sound: Vec<Packet> = Vec::new();
        let mut stopped = false;
        while let Some(packet) = demuxer.read()? {
            if packet.track == video.id {
                if packet.keyframe {
                    if gops.len() >= 2 {
                        let mut gop = gops.pop_front().unwrap();
                        gop.take(&mut sound, Some(gops[0].key));
                        writer.audio_ends = audio_ends(&demuxer, &audio_ids);
                        writer.gop(gop)?;
                        let first = writer.origin.unwrap_or(0);
                        if !progress(((gops[0].key - first) as f64 / length as f64).clamp(0.0, 1.0)) {
                            stopped = true;
                            break;
                        }
                    }
                    gops.push_back(Gop { key: packet.pts, packets: Vec::new(), bytes: 0 });
                }
                // Pictures before the first keyframe can't be shown.
                if let Some(gop) = gops.back_mut() {
                    gop.bytes += packet.data.len() as u64;
                    gop.packets.push(packet);
                }
            } else if audio_ids.contains(&packet.track) {
                sound.push(packet);
            }
        }
        if !stopped {
            // Some files say where the sound ends only near it.
            writer.audio_ends = audio_ends(&demuxer, &audio_ids);
            while let Some(mut gop) = gops.pop_front() {
                let end = gops.front().map(|g| g.key);
                gop.take(&mut sound, end);
                writer.gop(gop)?;
            }
        }
        writer.close()?;
        progress(1.0);
        if writer.written.is_empty() {
            return Err(Error::Unsupported("the file has no keyframe".into()));
        }
        Ok(writer.written)
    }
}

/// Video from a keyframe to the next, with the sound that plays along.
struct Gop {
    key: i64,
    packets: Vec<Packet>,
    bytes: u64,
}

impl Gop {
    /// Takes the sound before `end` (all of it without one) out of `sound`,
    /// and puts everything in the order it plays.
    fn take(&mut self, sound: &mut Vec<Packet>, end: Option<i64>) {
        let (mut mine, rest): (Vec<Packet>, Vec<Packet>) = sound.drain(..).partition(|p| end.is_none_or(|e| p.pts < e));
        *sound = rest;
        self.bytes += mine.iter().map(|p| p.data.len() as u64).sum::<u64>();
        mine.sort_by_key(|p| p.pts);
        // Sound goes in before the first picture decoded after it starts;
        // pictures keep their order.
        let pictures = std::mem::take(&mut self.packets);
        let mut mine = mine.into_iter().peekable();
        for picture in pictures {
            while let Some(sound) = mine.next_if(|s| s.pts <= picture.dts) {
                self.packets.push(sound);
            }
            self.packets.push(picture);
        }
        self.packets.extend(mine);
    }
}

/// The parts being written.
struct Writer<'a> {
    split: &'a Split,
    container: Container,
    fps: u32,
    video: &'a crate::Track,
    audio: &'a [crate::Track],
    tags: &'a [(String, String)],
    cover: Option<&'a [u8]>,
    recorder: Option<PacketRecorder>,
    written: Vec<SplitPart>,
    /// Bytes of the part being written.
    bytes: u64,
    /// The first keyframe's time.
    origin: Option<i64>,
    /// When the next part starts, from the origin.
    next_time: i64,
    /// `at` in 100 ns.
    times: Vec<i64>,
    /// Where each audio track's sound ends, as far as the source said yet.
    audio_ends: Vec<(u32, Option<i64>)>,
}

impl Writer<'_> {
    /// The first cut after `time` from the origin, `i64::MAX` without one.
    fn next_cut(&self, time: i64) -> i64 {
        let every = self.split.every.map(|d| (d.as_nanos() / 100) as i64).filter(|&d| d > 0);
        let by_every = every.map_or(i64::MAX, |d| (time.max(-1) / d + 1) * d);
        let by_time = self.times.iter().copied().find(|&t| t > time).unwrap_or(i64::MAX);
        by_every.min(by_time)
    }

    fn gop(&mut self, gop: Gop) -> Result<()> {
        let origin = *self.origin.get_or_insert(gop.key);
        let at = gop.key - origin;
        let mut cut = self.recorder.is_some() && at >= self.next_time;
        // Container overhead on top of the packets: a little for each, and the header.
        let estimate = |bytes: u64| bytes + bytes / 50 + 4096;
        if let Some(max) = self.split.max_bytes
            && self.recorder.is_some()
            && estimate(self.bytes + gop.bytes) > max
        {
            cut = true;
        }
        if cut {
            self.close()?;
        }
        if at >= self.next_time {
            self.next_time = self.next_cut(at);
        }
        if self.recorder.is_none() {
            let path = self.split.part_path(self.written.len());
            let mut builder = PacketRecorder::builder(self.video, self.audio.to_vec())
                .file(&path)
                .container(self.container)
                .fps(self.fps);
            for (key, value) in self.tags {
                builder = builder.metadata(key, value);
            }
            if let Some(cover) = self.cover {
                builder = builder.cover(cover);
            }
            self.recorder = Some(builder.start()?);
            self.bytes = 0;
            self.written.push(SplitPart { path, start: hns(at), duration: Duration::ZERO, bytes: 0 });
        }
        let frame = HNS_PER_SEC / self.fps as i64;
        let recorder = self.recorder.as_mut().unwrap();
        for &(track, end) in &self.audio_ends {
            recorder.set_audio_end(track, end);
        }
        let part = self.written.last_mut().unwrap();
        for packet in &gop.packets {
            recorder.write(packet)?;
            if packet.track == self.video.id {
                let end = hns((packet.pts + frame - origin).max(0));
                part.duration = part.duration.max(end.saturating_sub(part.start));
            }
        }
        self.bytes += gop.bytes;
        Ok(())
    }

    /// Finishes the part being written.
    fn close(&mut self) -> Result<()> {
        if let Some(recorder) = self.recorder.take() {
            recorder.finish()?;
            if let Some(part) = self.written.last_mut() {
                part.bytes = std::fs::metadata(&part.path).map_or(0, |m| m.len());
            }
        }
        Ok(())
    }
}

/// Where the tracks `ids` of `demuxer` end their sound, as far as it knows.
fn audio_ends<R: std::io::Read>(demuxer: &crate::Demuxer<R>, ids: &[u32]) -> Vec<(u32, Option<i64>)> {
    ids.iter().map(|&id| (id, demuxer.tracks().iter().find(|t| t.id == id).and_then(|t| t.audio_end))).collect()
}

fn hns(value: i64) -> Duration {
    Duration::from_nanos(value.max(0) as u64 * 100)
}

/// The container a file name's extension names.
pub(crate) fn container_for(path: &Path) -> Result<Container> {
    match path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
        Some("mp4" | "m4v") => Ok(Container::Mp4),
        Some("mkv") => Ok(Container::Mkv),
        Some("webm") => Ok(Container::WebM),
        Some("ts" | "m2ts" | "mts") => Ok(Container::Ts),
        Some("mov") => Ok(Container::Mov),
        _ => Err(Error::Unsupported(format!("no container for {}; give one with container", path.display()))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::join::tests::{contents, remux, scratch};

    #[test]
    fn splits_at_keyframes_and_joins_back() {
        let dir = scratch("split");
        let source = dir.join("whole.mkv");
        remux("h264_aac.flv", &source, Container::Mkv, "whole");
        let (pictures, keys, _, sound, _) = contents(&source);
        for (name, split) in [
            ("every.mp4", Split::new(&source, dir.join("every.mp4")).every(Duration::from_millis(500))),
            ("at.ts", Split::new(&source, dir.join("at.ts")).at([Duration::from_millis(900)])),
            ("size.mkv", Split::new(&source, dir.join("size.mkv")).max_bytes(1)),
        ] {
            let parts = split.metadata("comment", "part").run(|_| true).unwrap();
            // Each keyframe starts a part, but for `at` which starts one more.
            let expected = if name == "at.ts" { 2 } else { keys };
            assert_eq!(parts.len(), expected, "{name}");
            let mut total = (0, 0, 0);
            for part in &parts {
                let (p, k, _, s, _) = contents(&part.path);
                assert!(k >= 1 && part.bytes > 0, "{name}");
                total = (total.0 + p, total.1 + k, total.2 + s);
                if !name.ends_with(".ts") {
                    let tags = open_demuxer(&part.path).unwrap().metadata().to_vec();
                    assert_eq!(tags, [("title", "whole"), ("comment", "part")].map(|(k, v)| (k.into(), v.into())));
                }
            }
            assert_eq!((total.0, total.1), (pictures, keys), "{name}");
            let kept = total.2 + 2 * parts.len() >= sound && total.2 <= sound + parts.len();
            assert!(kept, "{name}: {} of {sound}", total.2);
            assert_eq!(parts[0].start, Duration::ZERO);
            assert!(parts.windows(2).all(|w| w[0].start + w[0].duration <= w[1].start + Duration::from_millis(1)));
            // Joined back, the parts are the whole again.
            let paths: Vec<PathBuf> = parts.iter().map(|p| p.path.clone()).collect();
            let joined = dir.join(format!("joined-{name}"));
            crate::join::copy_join(&paths, &joined, container_for(&joined).unwrap(), &[], |_| true).unwrap();
            assert_eq!(contents(&joined).0, pictures, "{name}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
