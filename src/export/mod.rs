//! Cutting and re-encoding a media file.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::codec::{AudioCodec, RateControl, VideoCodec};
use crate::error::{Error, Result};
use crate::image::Picture;
use crate::output::Container;
use crate::tuning::{Encoder, Tuning};
use crate::Decoder;

pub use join::{Join, JoinMethod, JoinStats};
pub(crate) use sound::silent_packet;

mod audio;
mod join;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod portable;
mod sound;
#[cfg(windows)]
mod windows;

/// Cuts a part of a file and encodes it again. Every audio track is kept,
/// with its title.
///
/// The crate's [`Demuxer`](crate::Demuxer) reads the source and
/// [`VideoDecoder`](crate::VideoDecoder)'s decoders decode it. On Windows
/// the video stays on the GPU from decode to encode: the video processor
/// crops, turns and scales it and shaders tone map HDR; Media Foundation
/// reads only files the demuxer doesn't. On macOS and Linux the CPU crops,
/// turns, scales and draws the watermark, and the GPU's encoder encodes
/// where it has one for the codec, else a CPU encoder built in.
///
/// ```no_run
/// use std::time::Duration;
/// telecine::Export::new("in.mp4", "clip.mp4")
///     .range(Duration::from_secs(10)..Duration::from_secs(25))
///     .run(|done| { println!("{:.0}%", done * 100.0); true })?;
/// # Ok::<(), telecine::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Export {
    source: PathBuf,
    target: PathBuf,
    range: Option<Range<Duration>>,
    codec: VideoCodec,
    encoder: Encoder,
    tuning: Tuning,
    decoder: Decoder,
    rate: RateControl,
    max_height: Option<u32>,
    container: Option<Container>,
    audio_codec: AudioCodec,
    audio_kbps: u32,
    crop: Option<(u32, u32, u32, u32)>,
    rotation: Option<Rotation>,
    watermark: Option<Watermark>,
    loudness: Option<f64>,
    metadata: Vec<(String, String)>,
    keep_metadata: bool,
}

/// A turn of the picture, for [`Export::rotate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rotation {
    /// A quarter turn clockwise.
    Clockwise,
    /// Upside down.
    HalfTurn,
    /// A quarter turn counterclockwise.
    Counterclockwise,
}

impl Rotation {
    fn turns(self) -> u32 {
        match self {
            Self::Clockwise => 1,
            Self::HalfTurn => 2,
            Self::Counterclockwise => 3,
        }
    }
}

/// A corner of the picture, for [`Watermark::corner`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Corner {
    /// Top left.
    TopLeft,
    /// Top right.
    TopRight,
    /// Bottom left.
    BottomLeft,
    /// Bottom right.
    #[default]
    BottomRight,
}

/// A picture, such as a logo, drawn over every frame of an [`Export`].
///
/// ```no_run
/// use telecine::{Corner, Export, Picture, Watermark};
/// let logo = Picture::open("logo.png".as_ref())?;
/// Export::new("in.mp4", "out.mp4")
///     .watermark(Watermark::new(logo).corner(Corner::TopRight).width(240).opacity(0.8))
///     .run(|_| true)?;
/// # Ok::<(), telecine::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct Watermark {
    picture: Picture,
    corner: Corner,
    margin: Option<u32>,
    width: Option<u32>,
    opacity: f32,
}

impl Watermark {
    /// `picture` in the bottom right corner, at its own size but at most a
    /// quarter of the video's width, fully opaque where it is.
    pub fn new(picture: Picture) -> Self {
        Self { picture, corner: Corner::default(), margin: None, width: None, opacity: 1.0 }
    }

    /// The corner it sits in.
    pub fn corner(mut self, corner: Corner) -> Self {
        self.corner = corner;
        self
    }

    /// Pixels between it and the video's edges; 3% of the video's height by default.
    pub fn margin(mut self, pixels: u32) -> Self {
        self.margin = Some(pixels);
        self
    }

    /// Its width on the video in pixels, keeping its aspect ratio.
    pub fn width(mut self, pixels: u32) -> Self {
        self.width = Some(pixels.max(2));
        self
    }

    /// 0 (invisible) to 1 (as the picture is).
    pub fn opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self
    }

    /// The picture as drawn, and where on a `(width, height)` video, all even.
    fn placed(&self, (width, height): (u32, u32)) -> (Picture, (u32, u32, u32, u32)) {
        let p = &self.picture;
        let w = self.width.unwrap_or(p.width.min(width / 4)).clamp(2, width) & !1;
        let h = ((p.height as u64 * w as u64 / p.width.max(1) as u64) as u32).clamp(2, height) & !1;
        let margin = self.margin.unwrap_or(height * 3 / 100);
        let x = match self.corner {
            Corner::TopLeft | Corner::BottomLeft => margin,
            _ => width.saturating_sub(w + margin),
        };
        let y = match self.corner {
            Corner::TopLeft | Corner::TopRight => margin,
            _ => height.saturating_sub(h + margin),
        };
        let (x, y) = (x.min(width - w) & !1, y.min(height - h) & !1);
        (p.scaled(w), (x, y, w, h))
    }
}

/// What [`Export::run`] wrote.
#[derive(Clone, Debug, Default)]
pub struct ExportStats {
    /// Video frames written.
    pub frames: u64,
    /// Length of the export.
    pub duration: Duration,
    /// Size of the file.
    pub bytes: u64,
    /// Width of the video, after scaling.
    pub width: u32,
    /// Height of the video, after scaling.
    pub height: u32,
    /// Seconds of video encoded per second of work.
    pub speed: f64,
}

impl Export {
    /// The whole of `source` to `target` as H.264 at 20 Mbit/s on the GPU
    /// with AAC audio, in the container `target`'s extension names: `.mp4`,
    /// `.m4v`, `.mkv` or `.mov`. Linux has no AAC encoder yet: there the
    /// audio is Opus unless the source's AAC can be copied as it is.
    pub fn new(source: impl AsRef<Path>, target: impl AsRef<Path>) -> Self {
        Self {
            source: source.as_ref().to_path_buf(),
            target: target.as_ref().to_path_buf(),
            range: None,
            codec: VideoCodec::H264,
            encoder: Encoder::Hardware,
            tuning: Tuning::default(),
            decoder: Decoder::Auto,
            rate: RateControl::Cbr { kbps: 20_000 },
            max_height: None,
            container: None,
            audio_codec: AudioCodec::Aac,
            audio_kbps: 192,
            crop: None,
            rotation: None,
            watermark: None,
            loudness: None,
            metadata: Vec::new(),
            keep_metadata: true,
        }
    }

    /// Only this part of the source.
    pub fn range(mut self, range: Range<Duration>) -> Self {
        self.range = Some(range);
        self
    }

    /// The video codec, H.264 by default.
    pub fn codec(mut self, codec: VideoCodec) -> Self {
        self.codec = codec;
        self
    }

    /// Which encoder; the GPU's by default.
    pub fn encoder(mut self, encoder: Encoder) -> Self {
        self.encoder = encoder;
        self
    }

    /// Encoder settings beyond the rate; see [`Tuning`].
    pub fn tuning(mut self, tuning: Tuning) -> Self {
        self.tuning = tuning;
        self
    }

    /// Which decoder reads the source; see [`Decoder`].
    pub fn decoder(mut self, decoder: Decoder) -> Self {
        self.decoder = decoder;
        self
    }

    /// The video rate control, 20 Mbit/s CBR by default.
    pub fn rate(mut self, rate: RateControl) -> Self {
        self.rate = rate;
        self
    }

    /// Scales taller sources down to `height`, keeping the aspect ratio.
    pub fn max_height(mut self, height: u32) -> Self {
        self.max_height = Some(height);
        self
    }

    /// Overrides the container chosen by the target's extension.
    pub fn container(mut self, container: Container) -> Self {
        self.container = Some(container);
        self
    }

    /// The audio codec, AAC by default. A track already in it, AAC-LC, is
    /// copied without encoding on macOS and Linux when nothing changes its
    /// sound (no [`loudness`](Self::loudness)).
    pub fn audio_codec(mut self, codec: AudioCodec) -> Self {
        self.audio_codec = codec;
        self
    }

    /// The audio bitrate, 192 kbit/s by default. Lossless codecs ignore it.
    pub fn audio_bitrate_kbps(mut self, kbps: u32) -> Self {
        self.audio_kbps = kbps;
        self
    }

    /// Keeps only `width` by `height` pixels of the picture from `x`, `y`
    /// (rounded to even numbers), before turning and scaling.
    pub fn crop(mut self, x: u32, y: u32, width: u32, height: u32) -> Self {
        self.crop = Some((x, y, width, height));
        self
    }

    /// Turns the picture. On Windows it needs a GPU whose video processor can.
    pub fn rotate(mut self, rotation: Rotation) -> Self {
        self.rotation = Some(rotation);
        self
    }

    /// Draws a picture over every frame.
    pub fn watermark(mut self, watermark: Watermark) -> Self {
        self.watermark = Some(watermark);
        self
    }

    /// Brings each audio track to `lufs` integrated loudness, as EBU R128
    /// measures it, with a limiter keeping peaks under -1 dBFS. -14 suits
    /// most streaming sites, -23 broadcast. The audio is read twice: once to
    /// measure, once to encode. Gain is at most 30 dB.
    pub fn loudness(mut self, lufs: f64) -> Self {
        self.loudness = Some(lufs);
        self
    }

    /// Tags the file with `key` set to `value`, such as `title` or `comment`,
    /// over the source's tags, which are kept; an empty value takes the key
    /// out. MP4 and MOV keep tags in their `udta`, Matroska and WebM in their
    /// title and tags; MPEG-TS keeps none. Keys are lowercase; see
    /// [`Demuxer::metadata`](crate::Demuxer::metadata).
    pub fn metadata(mut self, key: &str, value: &str) -> Self {
        let key = crate::metadata::key(key);
        self.metadata.retain(|(k, _)| *k != key);
        self.metadata.push((key, value.to_string()));
        self
    }

    /// Leaves out the source's tags; those given with
    /// [`metadata`](Self::metadata) are still written.
    pub fn strip_metadata(mut self) -> Self {
        self.keep_metadata = false;
        self
    }

    /// The tags the file gets: the source's unless stripped, then those given.
    fn file_metadata(&self) -> Vec<(String, String)> {
        let mut tags = Vec::new();
        if self.keep_metadata
            && let Ok(demuxer) = crate::demuxer::open_demuxer(&self.source)
        {
            tags = demuxer.metadata().to_vec();
            // It named the source's encoder.
            tags.retain(|(key, _)| key != "encoder");
        }
        for (key, value) in &self.metadata {
            crate::metadata::set(&mut tags, key, value);
        }
        tags
    }

    /// Exports, calling `progress` with the share done (0 to 1) as it goes.
    /// `progress` returning `false` cancels: the partial target is deleted
    /// and [`Error::Stopped`] returned.
    pub fn run(self, progress: impl FnMut(f64) -> bool + Send) -> Result<ExportStats> {
        // On a thread of its own, so on Windows the work is in the MTA whatever
        // the caller's thread is.
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    #[cfg(windows)]
                    crate::mf::com_thread()?;
                    let target = self.target.clone();
                    let result = self.export(progress);
                    if result.is_err() {
                        let _ = std::fs::remove_file(&target);
                    }
                    result
                })
                .join()
                .unwrap_or(Err(Error::Stopped("the export")))
        })
    }
}

/// The source size, scaled down to `max_height` if taller, on even numbers.
fn output_size(width: u32, height: u32, max_height: Option<u32>) -> (u32, u32) {
    match max_height {
        Some(max) if height > max && max > 0 => {
            let scaled = (width as u64 * max as u64 + height as u64 / 2) / height as u64;
            ((scaled as u32).max(2) & !1, max.max(2) & !1)
        }
        _ => (width.max(2) & !1, height.max(2) & !1),
    }
}

fn container_for(path: &Path) -> Result<Container> {
    match path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
        Some("mp4" | "m4v") => Ok(Container::Mp4),
        Some("mkv") => Ok(Container::Mkv),
        Some("webm") => Ok(Container::WebM),
        Some("ts" | "m2ts" | "mts") => Ok(Container::Ts),
        Some("mov") => Ok(Container::Mov),
        _ => Err(Error::Unsupported(format!("no container for {}; give one with Export::container", path.display()))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_to_the_height_cap() {
        assert_eq!(output_size(1920, 1080, Some(720)), (1280, 720));
        assert_eq!(output_size(2560, 1080, Some(720)), (1706, 720));
        assert_eq!(output_size(1280, 720, Some(1080)), (1280, 720));
        assert_eq!(output_size(1281, 721, None), (1280, 720));
    }
}

