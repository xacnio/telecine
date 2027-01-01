//! What a media file holds, thumbnails, frames as pictures, animations and
//! audio waveforms.

use std::io::Read;
use std::path::Path;
use std::time::Duration;

use crate::clock::HNS_PER_SEC;
use crate::error::{Error, Result};
use crate::image::Picture;

mod frames;
mod portable;
#[cfg(windows)]
mod windows;

pub use frames::{Frames, FramesStats};
pub(crate) use frames::Pattern;

#[cfg(any(target_os = "macos", target_os = "linux"))]
pub use portable::{animation, probe, thumbnail, thumbnail_sheet, waveform};
#[cfg(windows)]
pub use self::windows::{animation, probe, thumbnail, thumbnail_sheet, waveform};
#[cfg(all(windows, test))]
pub(crate) use self::windows::thumbnail_with;
#[cfg(windows)]
pub(crate) use self::windows::{first_shown, pixel_aspect};

/// What [`probe`] found in a file.
#[derive(Clone, Debug, Default)]
pub struct MediaInfo {
    /// Length of the file.
    pub duration: Duration,
    /// `mp4`, `mov`, `matroska`, `webm`, `mpegts`, `flv` or the file's extension.
    pub container: String,
    /// The whole file's bits per second.
    pub bitrate: u64,
    /// The first video stream.
    pub video: Option<VideoInfo>,
    /// Every audio stream.
    pub audio: Vec<AudioInfo>,
}

#[derive(Clone, Debug, Default)]
/// A video stream.
pub struct VideoInfo {
    /// `h264`, `hevc`, `av1`, `vp9`, `vp8`, `mpeg2video`, `mpeg1video`,
    /// `prores`, `mjpeg` or the stream's fourcc.
    pub codec: String,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Frames per second, as the file states it.
    pub fps: f64,
    /// Bits per second, 0 when the file doesn't say.
    pub bitrate: u64,
}

#[derive(Clone, Debug, Default)]
/// An audio stream.
pub struct AudioInfo {
    /// `aac`, `opus`, `mp3`, `mp2`, `flac`, `pcm`, `alac`, `vorbis`, `ac3`,
    /// `eac3`, `dts` or the stream's fourcc.
    pub codec: String,
    /// Channels, 2 for stereo.
    pub channels: u32,
    /// Samples per second.
    pub sample_rate: u32,
    /// Bits per second, 0 when the file doesn't say.
    pub bitrate: u64,
    /// The track's title, when the file has one.
    pub name: Option<String>,
}

/// The cover picture of `path` as the file holds it, JPEG or PNG: see
/// [`Demuxer::cover`](crate::Demuxer::cover). `None` when it has none.
pub fn cover(path: impl AsRef<Path>) -> Result<Option<Vec<u8>>> {
    Ok(crate::demuxer::open_demuxer(path.as_ref())?.cover().map(<[u8]>::to_vec))
}

/// Tiles `columns` x `rows` frames from evenly through `duration` (100 ns)
/// into one picture at most `width` pixels wide and saves it to `out`;
/// `frame(at, width)` gives each.
fn sheet(
    duration: i64,
    (columns, rows): (u32, u32),
    width: u32,
    out: &Path,
    mut frame: impl FnMut(Duration, u32) -> Result<Picture>,
) -> Result<()> {
    let (columns, rows) = (columns.max(1), rows.max(1));
    const GAP: u32 = 2;
    let tile = (width.saturating_sub(GAP * (columns + 1)) / columns).max(2) & !1;
    let count = columns * rows;
    let mut tiles = Vec::with_capacity(count as usize);
    for i in 0..count {
        let at = (duration as i128 * (2 * i as i128 + 1) / (2 * count as i128)) as u64;
        tiles.push(frame(Duration::from_nanos(at * 100), tile)?);
    }
    let tile_height = tiles[0].height;
    let (sheet_w, sheet_h) = (GAP + columns * (tile + GAP), GAP + rows * (tile_height + GAP));
    let mut pixels = vec![0u8; sheet_w as usize * sheet_h as usize * 4];
    for px in pixels.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }
    for (i, picture) in tiles.iter().enumerate() {
        let (x, y) = (GAP + (i as u32 % columns) * (tile + GAP), GAP + (i as u32 / columns) * (tile_height + GAP));
        let row_bytes = picture.width.min(tile) as usize * 4;
        for (row, line) in picture.pixels.chunks_exact(picture.width as usize * 4).take(tile_height as usize).enumerate() {
            let at = ((y as usize + row) * sheet_w as usize + x as usize) * 4;
            pixels[at..at + row_bytes].copy_from_slice(&line[..row_bytes]);
        }
    }
    Picture { width: sheet_w, height: sheet_h, pixels }.save(out)
}

/// The frames of an animation: the one on screen at each tick of its clock,
/// from decoded frames given in order.
struct Ticks {
    frames: Vec<Vec<u8>>,
    last: Option<Vec<u8>>,
    start: i64,
    end: i64,
    step: f64,
    /// Frames at most, about 1 GB.
    most: usize,
}

impl Ticks {
    fn new((start, end): (i64, i64), fps: u32, frame_bytes: usize) -> Self {
        let step = HNS_PER_SEC as f64 / fps as f64;
        Self { frames: Vec::new(), last: None, start, end, step, most: (1usize << 30) / frame_bytes.max(1) }
    }

    fn tick(&self, k: usize) -> i64 {
        self.start + (k as f64 * self.step) as i64
    }

    /// Takes the frame decoded at `time`; false once past the end.
    fn push(&mut self, time: i64, mut bgra: Vec<u8>) -> Result<bool> {
        // The decoder leaves the fourth byte undefined.
        for px in bgra.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        // A frame within a millisecond of a tick, as rounding leaves it, is on time.
        while self.tick(self.frames.len()) < time.min(self.end) - HNS_PER_SEC / 1000 {
            match &self.last {
                Some(frame) => self.frames.push(frame.clone()),
                // Nothing decoded before the range: start at this frame.
                None => break,
            }
            if self.frames.len() > self.most {
                return Err(Error::Unsupported("too many frames for an animation: shorten it or make it smaller".into()));
            }
        }
        self.last = Some(bgra);
        Ok(time < self.end)
    }

    /// Every frame, the last held to the end.
    fn finish(mut self) -> Result<Vec<Vec<u8>>> {
        if let Some(frame) = self.last.take() {
            while self.tick(self.frames.len()) < self.end && self.frames.len() <= self.most {
                self.frames.push(frame.clone());
            }
        }
        if self.frames.is_empty() {
            return Err(Error::Unsupported("the range has no frames".into()));
        }
        Ok(self.frames)
    }
}

/// Saves `frames` at `fps` as an animated WebP when `out` ends in `.webp`,
/// else as a GIF.
fn save_animation(frames: Vec<Vec<u8>>, (width, height): (u32, u32), fps: u32, out: &Path) -> Result<()> {
    use std::io::BufWriter;
    if out.extension().is_some_and(|e| e.eq_ignore_ascii_case("webp")) {
        let millis = |k: usize| k as u64 * 1000 / fps as u64;
        let frames = frames
            .into_iter()
            .enumerate()
            .map(|(k, pixels)| crate::AnimationFrame { pixels, duration: Duration::from_millis(millis(k + 1) - millis(k)) })
            .collect();
        return crate::Animation { width, height, frames, loops: 0 }.save(out);
    }
    let mut histogram = crate::gif::Histogram::new();
    for frame in &frames {
        histogram.add(frame);
    }
    let file = std::fs::File::create(out).map_err(Error::Io)?;
    let mut gif = crate::gif::GifWriter::new(BufWriter::new(file), width as u16, height as u16, histogram.palette())
        .map_err(Error::Io)?;
    let centis = |k: usize| (k as u64 * 100 / fps as u64) as u32;
    for (k, frame) in frames.iter().enumerate() {
        gif.frame(frame, centis(k + 1) - centis(k)).map_err(Error::Io)?;
    }
    gif.finish().map_err(Error::Io)?;
    Ok(())
}

/// How a waveform's time maps to its columns.
#[derive(Clone, Copy)]
struct Columns {
    start: i64,
    end: i64,
    width: u32,
}

impl Columns {
    fn time_of(&self, column: u32) -> i64 {
        self.start + ((self.end - self.start) as i128 * column as i128 / self.width as i128) as i64
    }
}

/// Decodes a waveform's columns in slices side by side, `levels(slice)`
/// each, and draws them as white bars on a transparent PNG.
fn draw_waveform(
    columns: Columns,
    height: u32,
    out: &Path,
    levels: impl Fn(std::ops::Range<u32>) -> Result<Vec<(f64, u64)>> + Sync,
) -> Result<()> {
    let Columns { start, end, width } = columns;
    // Long files decode in slices side by side, each filling its own columns.
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let slices = (((end - start) / (30 * HNS_PER_SEC)) as usize).clamp(1, threads.min(width as usize));
    let results: Vec<Result<Vec<(f64, u64)>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..slices)
            .map(|i| {
                let first = i as u32 * width / slices as u32;
                let last = (i as u32 + 1) * width / slices as u32;
                let levels = &levels;
                scope.spawn(move || levels(first..last))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or(Err(Error::Stopped("a waveform thread")))).collect()
    });
    let mut level = Vec::with_capacity(width as usize);
    for result in results {
        level.extend(result?);
    }

    let mut pixels = vec![0u8; width as usize * height as usize * 4];
    let middle = height as f64 / 2.0;
    for (x, &(sum, count)) in level.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let reach = (sum / count as f64).cbrt().min(1.0) * middle;
        let top = (middle - reach).floor().max(0.0) as usize;
        let bottom = ((middle + reach).ceil() as usize).min(height as usize);
        for y in top..bottom {
            let at = (y * width as usize + x) * 4;
            pixels[at..at + 4].copy_from_slice(&[255, 255, 255, 255]);
        }
    }
    Picture { width, height, pixels }.save(out)
}

/// Frame rate from the first compressed frames' times, 100 ns.
fn rate_of(mut times: Vec<i64>) -> Option<f64> {
    times.sort_unstable();
    let gaps: Vec<i64> = times.windows(2).map(|w| w[1] - w[0]).filter(|&g| g > 0).collect();
    let mut sorted = gaps.clone();
    sorted.sort_unstable();
    let median = *sorted.get(sorted.len() / 2)?;
    // The mean of ordinary gaps, as times may be rounded to the millisecond.
    // Frames still to come in decode order leave longer gaps; skip those.
    let usual: Vec<i64> = gaps.into_iter().filter(|&g| g * 2 < median * 3).collect();
    let fps = usual.len() as f64 * HNS_PER_SEC as f64 / usual.iter().sum::<i64>() as f64;
    // Snap to the usual rates, as times are rounded to the millisecond.
    let usual = [23.976, 24.0, 25.0, 29.97, 30.0, 48.0, 50.0, 59.94, 60.0, 90.0, 100.0, 119.88, 120.0, 144.0, 165.0, 240.0];
    let nearest = usual.into_iter().min_by(|a, b| (a - fps).abs().total_cmp(&(b - fps).abs()))?;
    Some(if (nearest - fps).abs() / nearest < 0.01 { nearest } else { fps })
}

/// The length of a fragmented MP4 or MOV from its fragments, or `None` for any
/// other file. Media Foundation reads such a file's length from its index or
/// an `mehd`, and without an `mehd` it misses the last fragment.
pub fn fragmented_length(path: impl AsRef<Path>) -> Option<Duration> {
    fragmented_duration(path.as_ref()).map(|d| Duration::from_nanos(d as u64 * 100))
}

/// The span of a fragmented MP4's fragments, 100 ns.
fn fragmented_duration(path: &Path) -> Option<i64> {
    let mut file = std::fs::File::open(path).ok()?;
    let scanned = crate::demux::scan(&mut file).ok()?;
    let first = scanned.fragments.iter().map(|f| f.fragment.start).min()?;
    let last = scanned.fragments.iter().map(|f| f.fragment.end).max()?;
    (last > first).then_some(last - first)
}

/// The container by its first bytes.
fn container_of(path: &Path) -> String {
    let mut head = [0u8; 64];
    let read = std::fs::File::open(path).and_then(|mut f| f.read(&mut head)).unwrap_or(0);
    let head = &head[..read];
    if head.len() >= 12 && &head[4..8] == b"ftyp" {
        return if &head[8..12] == b"qt  " { "mov" } else { "mp4" }.into();
    }
    if head.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        return if head.windows(4).any(|w| w == b"webm") { "webm" } else { "matroska" }.into();
    }
    if head.starts_with(b"FLV") {
        return "flv".into();
    }
    if head.first() == Some(&0x47) {
        return "mpegts".into();
    }
    if head.starts_with(&[0, 0, 1, 0xba]) {
        return "mpeg".into();
    }
    path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

/// Audio track titles from an MP4 or MOV written by this crate or ffmpeg.
fn track_names(path: &Path) -> Vec<Option<String>> {
    let Ok(data) = read_moov(path) else { return Vec::new() };
    crate::demux::tracks(&data)
        .unwrap_or_default()
        .into_iter()
        .filter(|t| matches!(t.media, crate::demux::Media::Audio { .. }))
        .map(|t| t.name)
        .collect()
}

/// The file's `moov` box, found by walking the top-level boxes.
pub(crate) fn read_moov(path: &Path) -> std::io::Result<Vec<u8>> {
    use std::io::{Seek, SeekFrom};
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    let mut at = 0u64;
    while at + 8 <= len {
        let mut header = [0u8; 16];
        file.seek(SeekFrom::Start(at))?;
        file.read_exact(&mut header[..8])?;
        let mut size = u32::from_be_bytes(header[..4].try_into().unwrap()) as u64;
        if size == 1 {
            file.read_exact(&mut header[8..16])?;
            size = u64::from_be_bytes(header[8..16].try_into().unwrap());
        } else if size == 0 {
            size = len - at;
        }
        if size < 8 {
            break;
        }
        if &header[4..8] == b"moov" && size < 256 << 20 {
            let mut moov = vec![0u8; size as usize];
            file.seek(SeekFrom::Start(at))?;
            file.read_exact(&mut moov)?;
            return Ok(moov);
        }
        at += size;
    }
    Err(std::io::ErrorKind::NotFound.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A program stream of MPEG-2 video and DTS sound, as DVDs have, reads
    /// through the crate's own demuxer and decoders on every system.
    #[test]
    fn reads_a_program_stream_with_dts() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/media/testdata/dts.vob");
        let info = probe(&path).unwrap();
        let video = info.video.unwrap();
        assert_eq!((video.codec.as_str(), video.width, video.height, video.fps.round()), ("mpeg2video", 96, 64, 25.0));
        assert_eq!(info.audio.iter().map(|a| (a.codec.as_str(), a.channels)).collect::<Vec<_>>(), [("dts", 2)]);
        assert!((info.duration.as_secs_f64() - 0.6).abs() < 0.05, "{:?}", info.duration);
        let dir = std::env::temp_dir().join(format!("telecine-dts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        thumbnail(&path, Duration::from_millis(300), 48, dir.join("thumb.png")).unwrap();
        let thumb = Picture::open(&dir.join("thumb.png")).unwrap();
        assert_eq!((thumb.width, thumb.height), (48, 32));
        waveform(&path, None, 60, 20, dir.join("wave.png")).unwrap();
        // The tone fills the whole length.
        let wave = Picture::open(&dir.join("wave.png")).unwrap();
        let drawn = (0..60).filter(|x| (0..20).any(|y| wave.pixels[(y * 60 + x) * 4 + 3] > 0)).count();
        assert!(drawn >= 58, "{drawn} columns drawn");
        animation(&path, None, 48, 10, dir.join("clip.gif")).unwrap();
        // Ticks from 0 to 0.6 s: with its sound the file lasts a little longer.
        assert_eq!(crate::Animation::open(dir.join("clip.gif")).unwrap().frames.len(), 7);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Probes every file in `TC_MEDIA_DIR` and writes its thumbnail and waveform next to it.
    #[test]
    #[ignore = "needs TC_MEDIA_DIR"]
    fn media_dir() {
        let dir = std::env::var("TC_MEDIA_DIR").unwrap();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if matches!(ext, "jpg" | "png") {
                continue;
            }
            eprintln!("{}: {:?}", path.display(), probe(&path));
            let started = std::time::Instant::now();
            let thumb = thumbnail(&path, Duration::from_secs(1), 320, path.with_extension(format!("{ext}.jpg")));
            let thumbed = started.elapsed();
            let wave = waveform(&path, None, 1000, 64, path.with_extension(format!("{ext}.png")));
            eprintln!("  thumbnail {thumb:?} in {thumbed:?}, waveform {wave:?} in {:?}", started.elapsed() - thumbed);
        }
    }
}
