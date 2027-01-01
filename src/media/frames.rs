//! Frames of a video saved as numbered pictures, decoded in one pass.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

use crate::clock::HNS_PER_SEC;
use crate::error::{Error, Result};
use crate::image::Picture;
use crate::video_reader::{shown_size, VideoReader};
use crate::{Decoder, FrameReader};

/// Saves frames of a video as numbered pictures: every frame, or one at
/// each tick of a rate. The video is decoded once from the start of the
/// range to its end, and the pictures are encoded on a few threads beside
/// it.
///
/// ```no_run
/// use std::time::Duration;
/// let stats = telecine::media::Frames::new("in.mp4", "out/frame-%04d.jpg")
///     .every(Duration::from_secs(10))
///     .width(640)
///     .run(|_| true)?;
/// println!("{} pictures", stats.frames);
/// # Ok::<(), telecine::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Frames {
    source: PathBuf,
    pattern: PathBuf,
    /// Pictures a second, or every frame.
    rate: Option<f64>,
    range: Option<Range<Duration>>,
    width: Option<u32>,
    height: Option<u32>,
    quality: u8,
    first: u64,
    decoder: Decoder,
}

/// What [`Frames::run`] saved.
#[derive(Clone, Debug, Default)]
pub struct FramesStats {
    /// Pictures written.
    pub frames: u64,
    /// Their width.
    pub width: u32,
    /// Their height.
    pub height: u32,
    /// The last one's path.
    pub last: Option<PathBuf>,
}

impl Frames {
    /// Every frame of `source` as pictures named by `pattern`: a path whose
    /// file name holds `%d`, or `%0Nd` for numbers N digits wide, such as
    /// `out/frame-%04d.png`, counting from 1. The extension names the
    /// format, as [`Picture::save`] takes it.
    pub fn new(source: impl AsRef<Path>, pattern: impl AsRef<Path>) -> Self {
        Self {
            source: source.as_ref().to_path_buf(),
            pattern: pattern.as_ref().to_path_buf(),
            rate: None,
            range: None,
            width: None,
            height: None,
            quality: 90,
            first: 1,
            decoder: Decoder::Auto,
        }
    }

    /// One picture each `interval`: the frame nearest each tick.
    pub fn every(mut self, interval: Duration) -> Self {
        self.rate = Some(1.0 / interval.as_secs_f64().max(1e-3));
        self
    }

    /// `fps` pictures a second: the frame nearest each tick, a frame
    /// again where the video has fewer.
    pub fn fps(mut self, fps: f64) -> Self {
        self.rate = Some(fps.clamp(1e-3, 1000.0));
        self
    }

    /// Only this part of the video.
    pub fn range(mut self, range: Range<Duration>) -> Self {
        self.range = Some(range);
        self
    }

    /// Pictures this wide; with no [`height`](Self::height), keeping the
    /// shape. The video's own size by default, wider or narrower where its
    /// pixels aren't square.
    pub fn width(mut self, width: u32) -> Self {
        self.width = Some(width.max(1));
        self
    }

    /// Pictures this tall; with no [`width`](Self::width), keeping the shape.
    pub fn height(mut self, height: u32) -> Self {
        self.height = Some(height.max(1));
        self
    }

    /// Quality of JPEG, WebP, AVIF, HEIC and JPEG XR pictures, 1 to 100, 90
    /// by default.
    pub fn quality(mut self, quality: u8) -> Self {
        self.quality = quality.clamp(1, 100);
        self
    }

    /// The number of the first picture, 1 by default.
    pub fn first_number(mut self, number: u64) -> Self {
        self.first = number;
        self
    }

    /// Which decoder decodes the video; see [`Decoder`].
    pub fn decoder(mut self, decoder: Decoder) -> Self {
        self.decoder = decoder;
        self
    }

    /// Saves the pictures, calling `progress` with the share done (0 to 1).
    /// `progress` returning `false` stops: the pictures saved so far stay.
    pub fn run(self, mut progress: impl FnMut(f64) -> bool) -> Result<FramesStats> {
        let pattern = Pattern::parse(&self.pattern)?;
        Picture::format_of(&self.pattern)?;
        if let Some(dir) = self.pattern.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(Error::Io)?;
        }
        let mut reader = VideoReader::open(&self.source, self.decoder)?;
        let stated = reader.duration().filter(|&d| d > 0).or_else(|| super::fragmented_duration(&self.source));
        let (start, end) = match &self.range {
            Some(range) => (hns(range.start), hns(range.end)),
            None => (0, i64::MAX),
        };
        let end = end.min(stated.map_or(i64::MAX, |d| d.max(1)));
        if end <= start {
            return Err(Error::Unsupported("an empty range".into()));
        }
        if start > 0 {
            reader.seek(start)?;
        }
        let mut ticks = self.rate.map(|fps| Ticks { start, step: HNS_PER_SEC as f64 / fps, next: 0 });
        let mut converter = FrameReader::new();
        let mut size = None;
        let mut stats = FramesStats::default();
        let mut number = self.first;
        let mut last_time: Option<i64> = None;
        let span = if end == i64::MAX { stated.unwrap_or(0) - start } else { end - start };
        let quality = self.quality;
        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = mpsc::sync_channel::<(PathBuf, Picture)>(8);
            let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
            let threads = std::thread::available_parallelism().map_or(2, |n| n.get() / 2).clamp(1, 4);
            let savers: Vec<_> = (0..threads)
                .map(|_| {
                    let rx = rx.clone();
                    scope.spawn(move || -> Result<()> {
                        loop {
                            let next = rx.lock().map_err(|_| Error::Stopped("a picture writer"))?.recv();
                            let Ok((path, picture)) = next else { return Ok(()) };
                            picture.save_with_quality(&path, quality)?;
                        }
                    })
                })
                .collect();
            let decoded = (|| -> Result<()> {
                while let Some(frame) = reader.read()? {
                    let time = frame.time;
                    let gap = last_time.map_or(0, |last| (time - last).max(0));
                    last_time = Some(time);
                    let shown = match &mut ticks {
                        // Before the range, or within a millisecond of it as rounding leaves times.
                        None if time + HNS_PER_SEC / 1000 < start => 0,
                        None => 1,
                        // The ticks this frame is nearest to, as far as the gap before it tells.
                        Some(ticks) => ticks.take(time + gap / 2, end),
                    };
                    if time >= end {
                        break;
                    }
                    if shown > 0 {
                        let (w, h) = *size.get_or_insert_with(|| self.size(shown_size(&frame)));
                        let pixels = converter.bgra(&frame, w, h)?.to_vec();
                        let picture = Picture { width: w, height: h, pixels: opaque(pixels) };
                        for _ in 0..shown {
                            let path = pattern.path(number);
                            let stopped = |_| Error::Stopped("the picture writers");
                            tx.send((path.clone(), picture.clone())).map_err(stopped)?;
                            stats.last = Some(path);
                            number += 1;
                            stats.frames += 1;
                        }
                    }
                    let done = if span > 0 { (time - start) as f64 / span as f64 } else { 0.0 };
                    if !progress(done.clamp(0.0, 1.0)) {
                        break;
                    }
                }
                Ok(())
            })();
            drop(tx);
            let saved: Result<()> =
                savers.into_iter().try_for_each(|s| s.join().unwrap_or(Err(Error::Stopped("a picture writer"))));
            decoded?;
            saved
        })?;
        if stats.frames == 0 {
            return Err(Error::Unsupported("the range has no frames".into()));
        }
        (stats.width, stats.height) = size.unwrap_or_default();
        progress(1.0);
        Ok(stats)
    }

    /// The pictures' size for frames shown at `shown`.
    fn size(&self, (w, h): (u32, u32)) -> (u32, u32) {
        let (w, h) = (w.max(1) as u64, h.max(1) as u64);
        let keep = |given: u32, of: u64, other: u64| ((given as u64 * other + of / 2) / of).max(1) as u32;
        match (self.width, self.height) {
            (Some(width), Some(height)) => (width, height),
            (Some(width), None) => (width, keep(width, w, h)),
            (None, Some(height)) => (keep(height, h, w), height),
            (None, None) => (w as u32, h as u32),
        }
    }
}

/// `d` in 100 ns units, at most `i64::MAX`.
fn hns(d: Duration) -> i64 {
    (d.as_nanos() / 100).min(i64::MAX as u128) as i64
}

/// The ticks pictures are taken at.
struct Ticks {
    start: i64,
    step: f64,
    next: u64,
}

impl Ticks {
    fn at(&self, k: u64) -> i64 {
        self.start + (k as f64 * self.step).round() as i64
    }

    /// Takes the ticks up to `until` before `end`; how many.
    fn take(&mut self, until: i64, end: i64) -> u32 {
        let mut count = 0;
        while self.at(self.next) <= until + HNS_PER_SEC / 1000 && self.at(self.next) < end {
            self.next += 1;
            count += 1;
        }
        count
    }
}

/// The decoder leaves the fourth byte undefined.
fn opaque(mut bgra: Vec<u8>) -> Vec<u8> {
    for px in bgra.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
    bgra
}

/// A file name pattern with a number in it: `%d`, or `%0Nd`.
pub(crate) struct Pattern {
    dir: Option<PathBuf>,
    before: String,
    width: usize,
    after: String,
}

impl Pattern {
    pub(crate) fn parse(path: &Path) -> Result<Self> {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let bad = || Error::Unsupported(format!("{}: give a file name with %d or %04d in it", path.display()));
        let at = name.find('%').ok_or_else(bad)?;
        let rest = &name[at + 1..];
        let digits = rest.find('d').ok_or_else(bad)?;
        let spec = &rest[..digits];
        let width = match spec {
            "" => 0,
            spec if spec.bytes().all(|b| b.is_ascii_digit()) => spec.parse::<usize>().map_err(|_| bad())?.min(20),
            _ => return Err(bad()),
        };
        let after = &rest[digits + 1..];
        if after.contains('%') {
            return Err(bad());
        }
        let dir = path.parent().filter(|d| !d.as_os_str().is_empty()).map(Path::to_path_buf);
        Ok(Self { dir, before: name[..at].to_string(), width, after: after.to_string() })
    }

    /// The path of picture `number`.
    pub(crate) fn path(&self, number: u64) -> PathBuf {
        let name = format!("{}{number:0width$}{}", self.before, self.after, width = self.width);
        match &self.dir {
            Some(dir) => dir.join(name),
            None => PathBuf::from(name),
        }
    }

    /// The paths of pictures from `first` on that exist, in order, up to
    /// the first missing one; from 0 or 1 when `first` is `None`.
    pub(crate) fn existing(&self, first: Option<u64>) -> Vec<PathBuf> {
        let first = first.unwrap_or(if self.path(0).is_file() { 0 } else { 1 });
        (first..).map(|n| self.path(n)).take_while(|p| p.is_file()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_file_names() {
        let pattern = Pattern::parse(Path::new("out/frame-%04d.png")).unwrap();
        assert_eq!(pattern.path(7), Path::new("out").join("frame-0007.png"));
        assert_eq!(pattern.path(12345), Path::new("out").join("frame-12345.png"));
        assert_eq!(Pattern::parse(Path::new("%d.jpg")).unwrap().path(3), PathBuf::from("3.jpg"));
        assert!(Pattern::parse(Path::new("frame.png")).is_err());
        assert!(Pattern::parse(Path::new("a%sd.png")).is_err());
        assert!(Pattern::parse(Path::new("a%d%d.png")).is_err());
    }

    #[test]
    fn takes_the_nearest_ticks() {
        let mut ticks = Ticks { start: 0, step: HNS_PER_SEC as f64, next: 0 };
        // Frames at 0.4 s apart: each takes the ticks before it and half a gap after.
        let frame_at = |k: i64| k * 4_000_000 + if k > 0 { 2_000_000 } else { 0 };
        let taken: Vec<u32> = (0..10).map(|k| ticks.take(frame_at(k), i64::MAX)).collect();
        assert_eq!(taken, [1, 0, 1, 0, 0, 1, 0, 1, 0, 0]);
    }

    /// Every frame, one a second and a part, at a size, read back.
    #[test]
    fn saves_frames() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/media/testdata/dts.vob");
        let dir = std::env::temp_dir().join(format!("telecine-frames-{}", std::process::id()));
        let all = Frames::new(&source, dir.join("all/f-%03d.png")).run(|_| true).unwrap();
        assert_eq!((all.frames, all.width, all.height), (15, 96, 64));
        assert!(dir.join("all/f-001.png").is_file() && dir.join("all/f-015.png").is_file());
        assert!(!dir.join("all/f-016.png").exists());
        let pattern = Pattern::parse(&dir.join("all/f-%03d.png")).unwrap();
        assert_eq!(pattern.existing(None).len(), 15);

        // Ticks at 0, 0.2 and 0.4 s.
        let every = Frames::new(&source, dir.join("every/%d.jpg")).every(Duration::from_millis(200)).height(32);
        let every = every.run(|_| true).unwrap();
        assert_eq!((every.frames, every.width, every.height), (3, 48, 32));
        let picture = Picture::open(&dir.join("every/3.jpg")).unwrap();
        assert_eq!((picture.width, picture.height), (48, 32));

        let cut = Frames::new(&source, dir.join("cut/%02d.bmp"))
            .range(Duration::from_millis(200)..Duration::from_millis(400))
            .width(20)
            .height(10)
            .run(|_| true)
            .unwrap();
        assert_eq!((cut.frames, cut.width, cut.height), (5, 20, 10));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
