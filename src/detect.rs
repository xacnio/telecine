//! Finding silence, black pictures and scene changes in a file.
//!
//! The sound is decoded at its own rate and read sample by sample. The
//! pictures are decoded one after another and each is read off as its luma:
//! the share of dark pixels and their mean for black, and a small copy of
//! the picture compared with the last one for scene changes. Nothing is
//! encoded.

use std::borrow::Cow;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::clock::HNS_PER_SEC;
use crate::error::{Error, Result};
use crate::export::audio::{self, Input};
use crate::video_reader::VideoReader;
use crate::{Decoder, FrameReader, TrackKind};

/// Finds where a file is silent, where its picture is black and where its
/// scenes change.
///
/// Times count from the start of the file as players show it, as
/// [`Export::range`](crate::Export::range) takes them.
///
/// ```no_run
/// use std::time::Duration;
/// let found = telecine::Detect::new("in.mp4")
///     .silence(-50.0, Duration::from_millis(500))
///     .black(0.1, Duration::from_millis(500))
///     .scenes(10.0)
///     .run(|_| true)?;
/// for range in &found.silence {
///     println!("silent from {:?} to {:?}", range.start, range.end);
/// }
/// for scene in &found.scenes {
///     println!("new scene at {:?}", scene.at);
/// }
/// # Ok::<(), telecine::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Detect {
    source: PathBuf,
    range: Option<Range<Duration>>,
    silence: Option<(f64, Duration)>,
    black: Option<(f64, Duration)>,
    black_share: f64,
    scenes: Option<f64>,
    audio_tracks: Option<Vec<usize>>,
    decoder: Decoder,
}

/// What [`Detect::run`] found, in order of time.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Detection {
    /// Where the sound is silent.
    pub silence: Vec<Range<Duration>>,
    /// Where the picture is black.
    pub black: Vec<Range<Duration>>,
    /// Where a new scene starts.
    pub scenes: Vec<SceneChange>,
}

/// A cut from one scene to another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneChange {
    /// The time of the first frame of the new scene.
    pub at: Duration,
    /// How much the picture changed, 0 to 100.
    pub score: f64,
}

impl Detect {
    /// Looks through all of `source`, for nothing yet: ask with
    /// [`silence`](Self::silence), [`black`](Self::black) and
    /// [`scenes`](Self::scenes).
    pub fn new(source: impl AsRef<Path>) -> Self {
        Self {
            source: source.as_ref().to_path_buf(),
            range: None,
            silence: None,
            black: None,
            black_share: 0.98,
            scenes: None,
            audio_tracks: None,
            decoder: Decoder::Auto,
        }
    }

    /// Only this part of the source.
    pub fn range(mut self, range: Range<Duration>) -> Self {
        self.range = Some(range);
        self
    }

    /// Finds stretches at least `min` long where no sample of any channel
    /// is above `threshold_db` (dBFS), such as -50 dB and half a second.
    /// Where the file has several audio tracks, it is silent where every
    /// one is, unless [`audio_tracks`](Self::audio_tracks) picks some.
    pub fn silence(mut self, threshold_db: f64, min: Duration) -> Self {
        self.silence = Some((threshold_db, min));
        self
    }

    /// Finds stretches at least `min` long where the picture is black: at
    /// least 98% of its pixels (see [`black_share`](Self::black_share)), and
    /// their mean, are at most `threshold` of the way from black to white,
    /// such as 0.1.
    pub fn black(mut self, threshold: f64, min: Duration) -> Self {
        self.black = Some((threshold.clamp(0.0, 1.0), min));
        self
    }

    /// The share of a picture's pixels, 0 to 1, that have to be dark for it
    /// to count as black; 0.98 by default.
    pub fn black_share(mut self, share: f64) -> Self {
        self.black_share = share.clamp(0.0, 1.0);
        self
    }

    /// Finds the frames where the picture changes by more than `threshold`,
    /// 0 to 100, such as 10: a small copy of each picture is compared with
    /// the last one's, and the change beyond the one before counts, so
    /// steady motion doesn't.
    pub fn scenes(mut self, threshold: f64) -> Self {
        self.scenes = Some(threshold.max(0.0));
        self
    }

    /// Listens to these audio tracks only, counted from 0.
    pub fn audio_tracks(mut self, tracks: impl IntoIterator<Item = usize>) -> Self {
        self.audio_tracks = Some(tracks.into_iter().collect());
        self
    }

    /// Which decoder reads the pictures; see [`Decoder`].
    pub fn decoder(mut self, decoder: Decoder) -> Self {
        self.decoder = decoder;
        self
    }

    /// Looks, calling `progress` with the share done (0 to 1) as it goes;
    /// `progress` returning `false` stops with [`Error::Stopped`].
    pub fn run(self, progress: impl FnMut(f64) -> bool + Send) -> Result<Detection> {
        on_own_thread(|| self.find(progress))
    }

    /// The range from the first sound to the last: where a silence, as
    /// [`silence`](Self::silence) sets it (-50 dB and half a second unless
    /// given), starts the range or ends it, that silence is left out. A
    /// range silent throughout stays as it is.
    pub fn sound_range(self) -> Result<Range<Duration>> {
        on_own_thread(|| {
            let (start, end) = self.bounds()?;
            let (threshold, min) = self.silence.unwrap_or((-50.0, Duration::from_millis(500)));
            let silence = self.silence_in((start, end), threshold, min, &mut |_| true)?;
            let (from, to) = trimmed((start, end), &silence);
            Ok(duration(from)..duration(to))
        })
    }

    /// The range in 100 ns, cut to the file's length.
    fn bounds(&self) -> Result<(i64, i64)> {
        let length = (crate::media::probe(&self.source)?.duration.as_nanos() / 100) as i64;
        let (start, end) = match &self.range {
            Some(range) => ((range.start.as_nanos() / 100) as i64, ((range.end.as_nanos() / 100) as i64).min(length)),
            None => (0, length),
        };
        if end <= start {
            return Err(Error::Unsupported("an empty range".into()));
        }
        Ok((start, end))
    }

    fn find(&self, mut progress: impl FnMut(f64) -> bool + Send) -> Result<Detection> {
        let (start, end) = self.bounds()?;
        let length = (end - start) as f64;
        let pictures = self.black.is_some() || self.scenes.is_some();
        let mut found = Detection::default();
        let Some((threshold, min)) = self.silence else {
            if pictures {
                (found.black, found.scenes) = self.pictures((start, end), &mut |at| progress(at as f64 / length))?;
            }
            return Ok(found);
        };
        if !pictures {
            let silence = self.silence_in((start, end), threshold, min, &mut |at| progress(at as f64 / length))?;
            found.silence = silence.into_iter().map(|(a, b)| duration(a)..duration(b)).collect();
            return Ok(found);
        }
        // The sound on a thread of its own; the pictures, slower, report.
        let stop = std::sync::atomic::AtomicBool::new(false);
        let (silence, pictures) = std::thread::scope(|scope| {
            let sound = scope.spawn(|| {
                #[cfg(windows)]
                crate::mf::com_thread()?;
                self.silence_in((start, end), threshold, min, &mut |_| {
                    !stop.load(std::sync::atomic::Ordering::Relaxed)
                })
            });
            let pictures = self.pictures((start, end), &mut |at| progress(at as f64 / length));
            if pictures.is_err() {
                stop.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            (sound.join().unwrap_or(Err(Error::Stopped("the sound"))), pictures)
        });
        (found.black, found.scenes) = pictures?;
        found.silence = silence?.into_iter().map(|(a, b)| duration(a)..duration(b)).collect();
        Ok(found)
    }

    /// The silences of `(start, end)` in 100 ns: where every track listened
    /// to is silent, at least `min` long. `going` gets the time reached and
    /// stops the reading when it says `false`.
    fn silence_in(
        &self,
        (start, end): (i64, i64),
        threshold: f64,
        min: Duration,
        going: &mut dyn FnMut(i64) -> bool,
    ) -> Result<Vec<(i64, i64)>> {
        let all = audio::audio_tracks(&self.source)?;
        let picked: Vec<usize> = match &self.audio_tracks {
            Some(tracks) => tracks.clone(),
            None => (0..all.len()).collect(),
        };
        if picked.is_empty() {
            return Err(Error::Unsupported("the source has no audio".into()));
        }
        // Times count from the first frame shown, as in an export.
        let origin = audio::video_origin(&self.source).unwrap_or(0);
        let min = (min.as_nanos() / 100) as i64;
        let threshold = 10f64.powf(threshold / 20.0) as f32;
        let mut common: Option<Vec<(i64, i64)>> = None;
        let count = picked.len() as i64;
        for (k, index) in picked.into_iter().enumerate() {
            let track = all.get(index).cloned().ok_or_else(|| {
                Error::Unsupported(format!("no audio track {}: the source has {}", index + 1, all.len()))
            })?;
            // At its own rate and channels, so the times are the samples'.
            let format = match track.kind {
                TrackKind::Audio { sample_rate, channels, .. } if sample_rate > 0 && channels > 0 => {
                    (sample_rate, channels)
                }
                _ => (48_000, 2),
            };
            let (to_frames, to_hns) = (|t: i64| frames(t, format.0), |n: usize| hns(n, format.0));
            let input = Input { path: self.source.clone(), track, origin, range: (start, end), retimed: false };
            let mut runs = Silence::new(format.1, threshold, to_frames(min));
            input.read(format, |samples| {
                runs.push(samples);
                // Each track a share of the way.
                match going(start + (k as i64 * (end - start) + to_hns(runs.at)) / count) {
                    true => Ok(()),
                    false => Err(Error::Stopped("the detection")),
                }
            })?;
            // A track that ends early is silent after it.
            runs.finish(to_frames(end - start));
            let ranges: Vec<(i64, i64)> =
                runs.runs.iter().map(|&(a, b)| (start + to_hns(a), start + to_hns(b))).collect();
            common = Some(match common {
                None => ranges,
                Some(before) => overlap(&before, &ranges).into_iter().filter(|(a, b)| b - a >= min).collect(),
            });
        }
        Ok(common.unwrap_or_default())
    }

    /// The black stretches and the scene changes of `(start, end)`, in
    /// order. `going` gets the time reached.
    #[allow(clippy::type_complexity)]
    fn pictures(
        &self,
        (start, end): (i64, i64),
        going: &mut dyn FnMut(i64) -> bool,
    ) -> Result<(Vec<Range<Duration>>, Vec<SceneChange>)> {
        let mut video = VideoReader::open(&self.source, self.decoder)?;
        if start > 0 {
            video.seek(start)?;
        }
        let mut readback = FrameReader::new();
        let mut black = self.black.map(|(threshold, min)| Black::new(threshold, self.black_share, min));
        let mut scenes = self.scenes.map(Scenes::new);
        // The last frame's time, how long a frame lasts, and the last frame
        // looked at.
        let (mut last, mut step, mut seen) = (None::<i64>, 0i64, None::<i64>);
        while let Some(frame) = video.read()? {
            if let Some(last) = last
                && frame.time > last
            {
                step = frame.time - last;
            }
            last = Some(frame.time);
            // Seeking goes to the keyframe before the start: the frames over
            // before it are passed over, and the one showing at it counts
            // from it.
            if frame.time + step.max(1) <= start {
                continue;
            }
            if frame.time >= end {
                break;
            }
            let time = frame.time.max(start);
            seen = Some(time);
            let picture = luma(&frame, &mut readback)?;
            let levels = levels(frame.full_range);
            let size = (frame.width as usize, frame.height as usize);
            if let Some(black) = &mut black {
                black.push(time, &picture[..size.0 * size.1], levels);
            }
            if let Some(scenes) = &mut scenes {
                scenes.push(time, &picture[..size.0 * size.1], size, levels);
            }
            if !going(time) {
                return Err(Error::Stopped("the detection"));
            }
        }
        let finish = seen.map_or(start, |t| (t + step.max(0)).min(end));
        let black = black.map_or_else(Vec::new, |black| black.finish(finish));
        Ok((black, scenes.map_or_else(Vec::new, |s| s.found)))
    }
}

/// Runs `work` on a thread of its own, so on Windows it is in the MTA
/// whatever the caller's thread is.
fn on_own_thread<T: Send>(work: impl FnOnce() -> Result<T> + Send) -> Result<T> {
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                #[cfg(windows)]
                crate::mf::com_thread()?;
                work()
            })
            .join()
            .unwrap_or(Err(Error::Stopped("the detection")))
    })
}

fn duration(hns: i64) -> Duration {
    Duration::from_nanos(hns.max(0) as u64 * 100)
}

/// Sample frames at `rate` in `hns` 100 ns.
fn frames(hns: i64, rate: u32) -> usize {
    (hns.max(0) as i128 * rate as i128 / HNS_PER_SEC as i128) as usize
}

/// 100 ns in `frames` sample frames at `rate`, rounded.
fn hns(frames: usize, rate: u32) -> i64 {
    ((frames as i128 * HNS_PER_SEC as i128 + rate as i128 / 2) / rate as i128) as i64
}

/// The range left when the silences that start or end `range` are left
/// out; all of it when it is silent throughout.
pub(crate) fn trimmed((start, end): (i64, i64), silence: &[(i64, i64)]) -> (i64, i64) {
    let from = silence.first().filter(|s| s.0 <= start).map_or(start, |s| s.1);
    let to = silence.last().filter(|s| s.1 >= end).map_or(end, |s| s.0);
    if from >= to { (start, end) } else { (from, to) }
}

/// Where two sorted lists of ranges overlap.
fn overlap(a: &[(i64, i64)], b: &[(i64, i64)]) -> Vec<(i64, i64)> {
    let (mut i, mut j, mut out) = (0, 0, Vec::new());
    while i < a.len() && j < b.len() {
        let (from, to) = (a[i].0.max(b[j].0), a[i].1.min(b[j].1));
        if from < to {
            out.push((from, to));
        }
        if a[i].1 < b[j].1 { i += 1 } else { j += 1 }
    }
    out
}

/// Runs of silent sample frames: every channel at most `threshold`.
struct Silence {
    channels: usize,
    threshold: f32,
    /// Fewest frames a run has to last.
    min: usize,
    /// Frames seen.
    at: usize,
    /// Where the current run started.
    from: Option<usize>,
    runs: Vec<(usize, usize)>,
}

impl Silence {
    fn new(channels: u16, threshold: f32, min: usize) -> Self {
        Self { channels: channels as usize, threshold, min: min.max(1), at: 0, from: None, runs: Vec::new() }
    }

    fn push(&mut self, samples: &[f32]) {
        for frame in samples.chunks_exact(self.channels) {
            let loud = frame.iter().any(|s| s.abs() > self.threshold);
            match (loud, self.from) {
                (true, Some(from)) => {
                    self.from = None;
                    if self.at - from >= self.min {
                        self.runs.push((from, self.at));
                    }
                }
                (false, None) => self.from = Some(self.at),
                _ => {}
            }
            self.at += 1;
        }
    }

    /// Ends the sound at `total` frames, silent from where it stopped.
    fn finish(&mut self, total: usize) {
        let end = total.max(self.at);
        if let Some(from) = self.from.take().or((self.at < end).then_some(self.at))
            && end - from >= self.min
        {
            self.runs.push((from, end));
        }
    }
}

/// The luma code values of black and white.
fn levels(full_range: bool) -> (f64, f64) {
    if full_range { (0.0, 255.0) } else { (16.0, 235.0) }
}

/// The frame's luma plane, tight, 8 bits a sample.
#[cfg(windows)]
fn luma<'a>(frame: &'a crate::DecodedFrame, readback: &mut FrameReader) -> Result<Cow<'a, [u8]>> {
    readback.nv12(frame).map(Cow::Owned)
}

/// The frame's luma plane, tight, 8 bits a sample.
#[cfg(not(windows))]
fn luma<'a>(frame: &'a crate::DecodedFrame, _: &mut FrameReader) -> Result<Cow<'a, [u8]>> {
    Ok(crate::video_decode::nv12(frame))
}

/// Black stretches.
struct Black {
    /// Highest luma of a dark pixel, as a share of the way to white.
    threshold: f64,
    share: f64,
    min: i64,
    /// Where the current stretch started.
    from: Option<i64>,
    found: Vec<Range<Duration>>,
}

impl Black {
    fn new(threshold: f64, share: f64, min: Duration) -> Self {
        Self { threshold, share, min: (min.as_nanos() / 100) as i64, from: None, found: Vec::new() }
    }

    fn push(&mut self, time: i64, luma: &[u8], (black, white): (f64, f64)) {
        let limit = black + self.threshold * (white - black);
        let cut = limit.floor().clamp(0.0, 255.0) as u8;
        let (mut dark, mut sum) = (0usize, 0u64);
        for &y in luma {
            dark += (y <= cut) as usize;
            sum += y as u64;
        }
        let pixels = luma.len().max(1);
        let is_black = dark as f64 >= self.share * pixels as f64 && sum as f64 / pixels as f64 <= limit;
        match (is_black, self.from) {
            (true, None) => self.from = Some(time),
            (false, Some(from)) => {
                self.from = None;
                self.close(from, time);
            }
            _ => {}
        }
    }

    fn close(&mut self, from: i64, to: i64) {
        if to - from >= self.min {
            self.found.push(duration(from)..duration(to));
        }
    }

    /// Ends the pictures at `end`.
    fn finish(mut self, end: i64) -> Vec<Range<Duration>> {
        if let Some(from) = self.from.take() {
            self.close(from, end);
        }
        self.found
    }
}

/// Columns of the small picture scenes are told apart on.
const GRID: usize = 64;

/// Scene changes: each picture made small, and compared with the last.
struct Scenes {
    threshold: f64,
    small: Vec<f32>,
    last: Vec<f32>,
    /// How much the last picture changed from the one before it.
    change: Option<f64>,
    found: Vec<SceneChange>,
}

impl Scenes {
    fn new(threshold: f64) -> Self {
        Self { threshold, small: Vec::new(), last: Vec::new(), change: None, found: Vec::new() }
    }

    fn push(&mut self, time: i64, luma: &[u8], (width, height): (usize, usize), (black, white): (f64, f64)) {
        shrink(luma, (width, height), &mut self.small);
        if self.last.len() == self.small.len() {
            let sum: f64 = self.small.iter().zip(&self.last).map(|(a, b)| (a - b).abs() as f64).sum();
            let change = 100.0 * sum / self.small.len().max(1) as f64 / (white - black);
            let score = (change - self.change.unwrap_or(0.0)).clamp(0.0, 100.0);
            if score > self.threshold {
                self.found.push(SceneChange { at: duration(time), score });
            }
            self.change = Some(change);
        } else {
            self.change = None;
        }
        std::mem::swap(&mut self.small, &mut self.last);
    }
}

/// The mean of each cell of a grid [`GRID`] wide, as many tall as keep the
/// shape, over a `width` by `height` plane.
fn shrink(luma: &[u8], (width, height): (usize, usize), out: &mut Vec<f32>) {
    let columns = GRID.min(width).max(1);
    let rows = (columns * height / width.max(1)).clamp(1, height.max(1));
    let edges: Vec<usize> = (0..=columns).map(|c| c * width / columns).collect();
    let mut sums = vec![0u32; columns * rows];
    let mut lines = vec![0usize; rows];
    for (y, line) in luma.chunks_exact(width).take(height).enumerate() {
        lines[y * rows / height] += 1;
        let row = &mut sums[y * rows / height * columns..][..columns];
        for (sum, span) in row.iter_mut().zip(edges.windows(2)) {
            *sum += line[span[0]..span[1]].iter().map(|&v| v as u32).sum::<u32>();
        }
    }
    out.clear();
    for (cell, sum) in sums.iter().enumerate() {
        let (row, column) = (cell / columns, cell % columns);
        let pixels = ((edges[column + 1] - edges[column]) * lines[row]).max(1);
        out.push(*sum as f32 / pixels as f32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 4 s of a 128 x 72 picture at 10 fps: a test picture, black from 1 s,
    /// bars from 2 s, another test picture from 3 s; FLAC at 8 kHz, a tone
    /// from 0.6 to 1.5 s and from 2.3 to 3.4 s.
    const CUTS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/detect/testdata/cuts.mkv");

    fn ms(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }

    fn near(found: &[Range<Duration>], expected: &[(u64, u64)]) -> bool {
        let close = |a: Duration, b: u64| (a.as_secs_f64() * 1000.0 - b as f64).abs() < 2.0;
        found.len() == expected.len()
            && found.iter().zip(expected).all(|(f, e)| close(f.start, e.0) && close(f.end, e.1))
    }

    #[test]
    fn finds_silence_black_and_cuts_in_a_file() {
        let found = Detect::new(CUTS)
            .silence(-50.0, ms(500))
            .black(0.1, ms(500))
            .scenes(10.0)
            .decoder(Decoder::Cpu)
            .run(|_| true)
            .unwrap();
        assert!(near(&found.silence, &[(0, 600), (1500, 2300), (3400, 4000)]), "{:?}", found.silence);
        assert_eq!(found.black, [ms(1000)..ms(2000)]);
        let cuts: Vec<Duration> = found.scenes.iter().map(|s| s.at).collect();
        assert_eq!(cuts, [ms(1000), ms(2000), ms(3000)], "{:?}", found.scenes);
        // Over a part: the black started before it.
        let found = Detect::new(CUTS).black(0.1, ms(300)).decoder(Decoder::Cpu).range(ms(1450)..ms(3000)).run(|_| true);
        assert_eq!(found.unwrap().black, [ms(1450)..ms(2000)]);
    }

    #[test]
    fn sound_range_leaves_out_the_silent_ends() {
        let range = Detect::new(CUTS).sound_range().unwrap();
        assert!(near(&[range], &[(600, 3400)]));
        let range = Detect::new(CUTS).range(ms(1000)..ms(2000)).sound_range().unwrap();
        assert!(near(&[range], &[(1000, 1500)]));
        // Shorter silences stay.
        let range = Detect::new(CUTS).silence(-50.0, ms(700)).sound_range().unwrap();
        assert!(near(std::slice::from_ref(&range), &[(0, 4000)]), "{range:?}");
    }

    #[test]
    fn finds_runs_of_silence_at_least_so_long() {
        let mut runs = Silence::new(1, 0.01, 100);
        let mut samples = vec![0.5f32; 50];
        samples.extend(vec![0.0; 150]);
        samples.extend(vec![0.5; 10]);
        samples.extend(vec![0.001; 99]);
        samples.extend(vec![-0.5; 10]);
        samples.extend(vec![0.0; 30]);
        for chunk in samples.chunks(7) {
            runs.push(chunk);
        }
        runs.finish(samples.len() + 100);
        assert_eq!(runs.runs, [(50, 200), (319, 449)]);
    }

    #[test]
    fn overlaps_and_trims() {
        let a = [(0, 10), (20, 40), (50, 60)];
        let b = [(5, 25), (30, 55)];
        assert_eq!(overlap(&a, &b), [(5, 10), (20, 25), (30, 40), (50, 55)]);
        assert_eq!(trimmed((0, 100), &[(0, 10), (40, 50), (90, 100)]), (10, 90));
        assert_eq!(trimmed((0, 100), &[(40, 50)]), (0, 100));
        assert_eq!(trimmed((0, 100), &[(0, 100)]), (0, 100));
    }

    #[test]
    fn black_needs_most_pixels_dark() {
        let mut black = Black::new(0.1, 0.98, Duration::from_millis(30));
        let dark = vec![16u8; 100];
        let mut speck = dark.clone();
        speck[0] = 235;
        let mut bright = dark.clone();
        bright[..5].fill(235);
        for (i, frame) in [&bright, &dark, &speck, &dark, &bright, &dark].iter().enumerate() {
            black.push(i as i64 * 400_000, frame, levels(false));
        }
        let found = black.finish(2_400_000);
        assert_eq!(found, [duration(400_000)..duration(1_600_000), duration(2_000_000)..duration(2_400_000)]);
    }

    #[test]
    fn scenes_are_cuts_not_motion() {
        let mut scenes = Scenes::new(10.0);
        // A bar moving across, then another picture.
        let picture = |shift: usize, base: u8| -> Vec<u8> {
            (0..64 * 36).map(|i| if (i % 64 + shift) % 64 < 8 { 200 } else { base }).collect()
        };
        for n in 0..10 {
            scenes.push(n * 400_000, &picture(n as usize, 30), (64, 36), levels(false));
        }
        for n in 10..14 {
            scenes.push(n * 400_000, &picture(n as usize, 140), (64, 36), levels(false));
        }
        assert_eq!(scenes.found.len(), 1);
        assert_eq!(scenes.found[0].at, duration(4_000_000));
    }
}
