//! Cutting and re-encoding a media file.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::codec::{AudioCodec, RateControl, VideoCodec};
use crate::error::{Error, Result};
use crate::image::Picture;
use crate::output::{Container, FileTags};
use crate::tuning::{Encoder, Tuning};
use crate::Decoder;

pub use bars::detect_crop;
pub use join::{Join, JoinMethod, JoinStats};
pub use slideshow::Slideshow;
pub(crate) use sound::silent_packet;

mod alone;
pub(crate) mod audio;
mod bars;
mod color;
mod join;
mod layout;
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod portable;
#[cfg(test)]
mod round_trip;
mod slideshow;
mod sound;
mod stretch;
mod timeline;
#[cfg(windows)]
mod windows;

/// Cuts a part of a file and encodes it again. Every audio track is kept,
/// with its title, unless [`audio_tracks`](Self::audio_tracks) picks some or
/// [`mix_audio`](Self::mix_audio) mixes them.
///
/// The picture goes through these in order: the [crop](Self::crop),
/// square pixels, the [mirror](Self::flip) and the [turn](Self::rotate),
/// the [fit](Self::fit) into a size or the [height cap](Self::max_height),
/// the colours ([brightness](Self::brightness) and the others, not on the
/// fit's bars), the [watermark](Self::watermark) and the fades.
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
    normalize: Option<f64>,
    trim_silence: Option<(f64, Duration)>,
    metadata: Vec<(String, String)>,
    keep_metadata: bool,
    cover: Option<Vec<u8>>,
    flip: (bool, bool),
    frame_rate: Option<(u32, u32)>,
    keyframe_secs: Option<f64>,
    speed: f64,
    fades: (Duration, Duration),
    no_audio: bool,
    no_video: bool,
    audio_tracks: Option<Vec<usize>>,
    mix_audio: bool,
    added_audio: Option<(PathBuf, bool)>,
    audio_offset: f64,
    volume: f32,
    channels: Option<u16>,
    sample_rate: Option<u32>,
    auto_crop: bool,
    fit: Option<(u32, u32, FitMode)>,
    pad_color: [u8; 3],
    color: color::Color,
    reverse: bool,
    loops: u32,
    /// Bytes of output frames held at once when playing backwards.
    reverse_budget: usize,
    subtitles: Vec<crate::SubtitleTrack>,
    keep_subtitles: bool,
    chapters: Option<Vec<crate::Chapter>>,
    keep_chapters: bool,
    hls_segment: Option<Duration>,
}

/// Bytes of frames an export playing backwards holds at once.
const REVERSE_BUDGET: usize = 1 << 30;

/// How [`Export::fit`] fills its size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FitMode {
    /// The whole picture, as large as fits, with bars of the
    /// [pad colour](Export::pad_color) around it.
    #[default]
    Pad,
    /// The picture fills the size; what overflows is cut, as much on each side.
    Crop,
}

/// A mirroring of the picture, for [`Export::flip`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flip {
    /// Left and right swap.
    Horizontal,
    /// Top and bottom swap.
    Vertical,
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
            normalize: None,
            trim_silence: None,
            metadata: Vec::new(),
            keep_metadata: true,
            cover: None,
            flip: (false, false),
            frame_rate: None,
            keyframe_secs: None,
            speed: 1.0,
            fades: (Duration::ZERO, Duration::ZERO),
            no_audio: false,
            no_video: false,
            audio_tracks: None,
            mix_audio: false,
            added_audio: None,
            audio_offset: 0.0,
            volume: 1.0,
            channels: None,
            sample_rate: None,
            auto_crop: false,
            fit: None,
            pad_color: [0, 0, 0],
            color: color::Color::default(),
            reverse: false,
            loops: 1,
            reverse_budget: REVERSE_BUDGET,
            subtitles: Vec::new(),
            keep_subtitles: true,
            chapters: None,
            keep_chapters: true,
            hls_segment: None,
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
    /// copied without encoding when nothing changes its sound (no
    /// [`loudness`](Self::loudness), [`normalize`](Self::normalize), volume,
    /// speed or fade, not mixed, and no rate or channel count).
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

    /// Crops the black bars around the picture, as [`detect_crop`] finds
    /// them over the range, in place of a [`crop`](Self::crop).
    pub fn auto_crop(mut self) -> Self {
        self.auto_crop = true;
        self
    }

    /// Makes the video exactly `width` by `height` (rounded to even
    /// numbers), such as 1080 by 1920 for a vertical clip: the picture,
    /// cropped, mirrored and turned, is scaled to fit with bars around it,
    /// or to fill with its overflow cut. A [`max_height`](Self::max_height)
    /// scales the size down, keeping its shape.
    pub fn fit(mut self, width: u32, height: u32, mode: FitMode) -> Self {
        self.fit = Some((width.max(2), height.max(2), mode));
        self
    }

    /// The colour of the bars [`fit`](Self::fit) pads with, as red, green
    /// and blue; black by default.
    pub fn pad_color(mut self, red: u8, green: u8, blue: u8) -> Self {
        self.pad_color = [red, green, blue];
        self
    }

    /// Lightens (up to 1) or darkens (down to -1) the picture by that share
    /// of the range from black to white.
    pub fn brightness(mut self, amount: f32) -> Self {
        self.color.brightness = if amount.is_finite() { amount.clamp(-1.0, 1.0) } else { 0.0 };
        self
    }

    /// Stretches the picture's tones away from mid grey by `factor`, 1
    /// leaving them; 0 is flat grey, 2 twice the contrast, at most 4. The
    /// colours' strength goes with it.
    pub fn contrast(mut self, factor: f32) -> Self {
        self.color.contrast = if factor.is_finite() { factor.clamp(0.0, 4.0) } else { 1.0 };
        self
    }

    /// Strengthens the colours by `factor`, 0 (grey) to 3; 1 leaves them.
    pub fn saturation(mut self, factor: f32) -> Self {
        self.color.saturation = if factor.is_finite() { factor.clamp(0.0, 3.0) } else { 1.0 };
        self
    }

    /// Gamma correction, 0.1 to 10: above 1 lifts the shadows and mid
    /// tones, below 1 deepens them; black and white stay.
    pub fn gamma(mut self, gamma: f32) -> Self {
        self.color.gamma = if gamma.is_finite() { gamma.clamp(0.1, 10.0) } else { 1.0 };
        self
    }

    /// Takes the colour out: [`saturation`](Self::saturation) 0.
    pub fn grayscale(self) -> Self {
        self.saturation(0.0)
    }

    /// Plays the range backwards, picture and sound. The frames are decoded
    /// forward in pieces of up to 1 GiB of output pictures, each from the
    /// keyframe before it, and written last first: a longer range takes
    /// longer, not more memory. The sound of the range is held whole,
    /// about 23 MB a minute a track.
    pub fn reverse(mut self) -> Self {
        self.reverse = true;
        self
    }

    /// Plays the range `count` times in a row, picture and sound running
    /// on; the fades come at the start and the end of the whole.
    pub fn loops(mut self, count: u32) -> Self {
        self.loops = count.max(1);
        self
    }

    /// Turns the picture. On Windows it needs a GPU whose video processor can.
    pub fn rotate(mut self, rotation: Rotation) -> Self {
        self.rotation = Some(rotation);
        self
    }

    /// Mirrors the picture, before it is turned. Both ways together turn it
    /// upside down. On Windows it needs a GPU whose video processor can.
    pub fn flip(mut self, flip: Flip) -> Self {
        match flip {
            Flip::Horizontal => self.flip.0 = true,
            Flip::Vertical => self.flip.1 = true,
        }
        self
    }

    /// Writes `numerator / denominator` frames a second, such as 30000/1001,
    /// dropping or repeating frames by their time. By default the source's
    /// frames are kept as they come; with a [`speed`](Self::speed) the
    /// source's rate is kept.
    pub fn frame_rate(mut self, numerator: u32, denominator: u32) -> Self {
        self.frame_rate = (numerator > 0 && denominator > 0).then_some((numerator, denominator));
        self
    }

    /// Seconds from one keyframe to the next, 2 by default; at least one
    /// frame, at most a minute. Every encoder takes it.
    pub fn keyframe_interval(mut self, secs: f64) -> Self {
        self.keyframe_secs = Some(secs.clamp(0.0, 60.0));
        self
    }

    /// Plays `factor` times as fast, 0.25 to 4: frames are retimed and the
    /// sound is stretched or squeezed to match, keeping its pitch. The range
    /// is the source's; the output is as long divided by the factor.
    pub fn speed(mut self, factor: f64) -> Self {
        self.speed = if factor.is_finite() { factor.clamp(0.25, 4.0) } else { 1.0 };
        self
    }

    /// Fades the picture in from black and the sound in from silence over
    /// this long at the start of the output.
    pub fn fade_in(mut self, length: Duration) -> Self {
        self.fades.0 = length;
        self
    }

    /// Fades the picture out to black and the sound to silence over this
    /// long at the end of the output.
    pub fn fade_out(mut self, length: Duration) -> Self {
        self.fades.1 = length;
        self
    }

    /// Leaves the audio out.
    pub fn no_audio(mut self) -> Self {
        self.no_audio = true;
        self
    }

    /// Leaves the video out: the audio alone in the container, MP4, MOV,
    /// Matroska or WebM.
    pub fn no_video(mut self) -> Self {
        self.no_video = true;
        self
    }

    /// Keeps only these audio tracks of the source, counted from 0, in this order.
    pub fn audio_tracks(mut self, tracks: impl IntoIterator<Item = usize>) -> Self {
        self.audio_tracks = Some(tracks.into_iter().collect());
        self
    }

    /// Mixes every audio track, an [added](Self::add_audio) one too, into
    /// one, each in its place in time, such as a game's sound and a
    /// microphone recorded beside it. A limiter keeps the sum under full
    /// scale.
    pub fn mix_audio(mut self) -> Self {
        self.mix_audio = true;
        self
    }

    /// Adds the first audio track of another file as one more track, from
    /// the output's start (see [`audio_offset`](Self::audio_offset)), cut
    /// to the output's length. It plays at its own speed whatever the
    /// [`speed`](Self::speed).
    pub fn add_audio(mut self, path: impl AsRef<Path>) -> Self {
        self.added_audio = Some((path.as_ref().to_path_buf(), false));
        self
    }

    /// Like [`add_audio`](Self::add_audio), in place of the source's audio.
    pub fn replace_audio(mut self, path: impl AsRef<Path>) -> Self {
        self.added_audio = Some((path.as_ref().to_path_buf(), true));
        self
    }

    /// Seconds into the output the added audio starts at; below zero, how
    /// far into its file the output starts.
    pub fn audio_offset(mut self, secs: f64) -> Self {
        self.audio_offset = if secs.is_finite() { secs } else { 0.0 };
        self
    }

    /// Multiplies the sound by `gain`, after the [`loudness`](Self::loudness)
    /// or [`normalize`](Self::normalize) if there is one. Above 1 a limiter
    /// keeps peaks under full scale.
    pub fn volume(mut self, gain: f32) -> Self {
        self.volume = if gain.is_finite() { gain.max(0.0) } else { 1.0 };
        self
    }

    /// [`volume`](Self::volume) in decibels.
    pub fn volume_db(self, db: f32) -> Self {
        self.volume(10f32.powf(db / 20.0))
    }

    /// Mixes the sound down to 1 (mono) or 2 (stereo) channels; 2 by
    /// default. Surround sound takes the usual weights: centre and
    /// surrounds at -3 dB, LFE left out.
    pub fn channels(mut self, channels: u16) -> Self {
        self.channels = Some(channels.clamp(1, 2));
        self
    }

    /// Resamples the sound to `hz`; 48 kHz by default. The codec has to take
    /// the rate: Opus takes 8, 12, 16, 24 and 48 kHz, AAC and MP3 the usual
    /// ones.
    pub fn sample_rate(mut self, hz: u32) -> Self {
        self.sample_rate = Some(hz.clamp(8_000, 192_000));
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

    /// Brings each audio track's highest sample to `db` dBFS, at most 0,
    /// such as -1: one gain for the whole track, up or down, so nothing is
    /// limited. Unlike [`loudness`](Self::loudness) it goes by the peak,
    /// not by how loud the track sounds, so two tracks normalized alike can
    /// sound far apart. The audio is read twice; gain is at most 30 dB.
    /// With a loudness too, the loudness sets the level and `db` is its
    /// limiter's ceiling instead of -1 dBFS. The order: fades, the level,
    /// then the [`volume`](Self::volume).
    pub fn normalize(mut self, db: f64) -> Self {
        self.normalize = db.is_finite().then_some(db.min(0.0));
        self
    }

    /// Leaves out the silence at the start and the end of the range,
    /// picture and sound: stretches at least `min` long where no sample of
    /// the source's audio tracks (those [`audio_tracks`](Self::audio_tracks)
    /// picks) is above `threshold_db` dBFS, such as -50 dB and half a
    /// second. The audio is read once more first; see
    /// [`Detect::sound_range`](crate::Detect::sound_range). Nothing is cut
    /// from a range silent throughout.
    pub fn trim_silence(mut self, threshold_db: f64, min: Duration) -> Self {
        self.trim_silence = Some((threshold_db, min));
        self
    }

    /// Tags the file with `key` set to `value`, such as `title` or `comment`,
    /// over the source's tags, which are kept; an empty value takes the key
    /// out. MP4 and MOV keep tags in their `udta`, Matroska and WebM in their
    /// title and tags; MPEG-TS keeps the title alone, as its service's name
    /// (and `service_provider` as the provider). Keys are lowercase; see
    /// [`Demuxer::metadata`](crate::Demuxer::metadata).
    pub fn metadata(mut self, key: &str, value: &str) -> Self {
        let key = crate::metadata::key(key);
        self.metadata.retain(|(k, _)| *k != key);
        self.metadata.push((key, value.to_string()));
        self
    }

    /// Leaves out the source's tags and cover picture; those given with
    /// [`metadata`](Self::metadata) and [`cover`](Self::cover) are still
    /// written.
    pub fn strip_metadata(mut self) -> Self {
        self.keep_metadata = false;
        self
    }

    /// Puts `picture` (JPEG or PNG, as its file holds it) in the file as
    /// its cover, in place of the source's: the `covr` item of MP4 and MOV,
    /// an attachment named `cover.jpg` (or `.png`) in Matroska. The
    /// source's cover is kept without one; see [`Demuxer::cover`]. WebM
    /// and MPEG-TS have no place for one.
    ///
    /// [`Demuxer::cover`]: crate::Demuxer::cover
    pub fn cover(mut self, picture: Vec<u8>) -> Self {
        self.cover = (!picture.is_empty()).then_some(picture);
        self
    }

    /// Adds a subtitle track, its times on the source's timeline, so a
    /// [`range`](Self::range) cuts it like the source's own. The source's
    /// subtitle tracks are kept too, unless [`no_subtitles`](Self::no_subtitles);
    /// see [`PacketRecorderBuilder::subtitle`](crate::PacketRecorderBuilder::subtitle)
    /// for the formats each container takes.
    pub fn subtitle(mut self, track: crate::SubtitleTrack) -> Self {
        self.subtitles.push(track);
        self
    }

    /// Leaves out the source's subtitle tracks, which are kept by default
    /// where the container carries them.
    pub fn no_subtitles(mut self) -> Self {
        self.keep_subtitles = false;
        self
    }

    /// Sets the chapters, their times on the source's timeline, in place of
    /// the source's; the [`range`](Self::range) cuts them. MP4, MOV,
    /// Matroska and WebM keep chapters.
    pub fn chapters(mut self, chapters: impl IntoIterator<Item = crate::Chapter>) -> Self {
        self.chapters = Some(chapters.into_iter().collect());
        self
    }

    /// Leaves out the source's chapters, which are kept by default.
    pub fn no_chapters(mut self) -> Self {
        self.keep_chapters = false;
        self
    }

    /// For a target ending in `.m3u8`, an HLS playlist with MPEG-TS
    /// segments (fragmented MP4 ones with
    /// [`container`](Self::container)`(Container::Mp4Fragmented)`): how long
    /// the segments are at least, cut at keyframes; 6 s by default. See
    /// [`PacketRecorderBuilder::hls_segment`](crate::PacketRecorderBuilder::hls_segment).
    pub fn hls_segment(mut self, length: Duration) -> Self {
        self.hls_segment = Some(length);
        self
    }

    /// The subtitles and chapters of an output of the source from `start`
    /// to `end` (100 ns from its first frame).
    fn side(&self, start: i64, end: i64) -> crate::side::Side {
        let mut subtitles = Vec::new();
        if self.keep_subtitles {
            subtitles = crate::SubtitleTrack::from_file(&self.source).unwrap_or_default();
        }
        subtitles.extend(self.subtitles.iter().cloned());
        for track in &mut subtitles {
            track.clip(start, end);
            if self.reverse {
                track.reverse(end - start);
            }
            track.repeat(end - start, self.loops);
            track.speed(self.speed);
        }
        let mut chapters = match (&self.chapters, self.keep_chapters) {
            (Some(given), _) => given.clone(),
            (None, true) => crate::chapters(&self.source).unwrap_or_default(),
            (None, false) => Vec::new(),
        };
        chapters = crate::chapters::cut(&chapters, start, end);
        if self.reverse {
            chapters = crate::chapters::reverse(&chapters, end - start);
        }
        chapters = crate::chapters::repeat(&chapters, end - start, self.loops);
        crate::chapters::speed(&mut chapters, self.speed);
        crate::side::Side { subtitles, chapters, trim: 0, hls_segment: self.hls_segment }
    }

    /// The tags and cover the file gets: the source's unless stripped, then
    /// those given.
    fn file_metadata(&self) -> FileTags {
        let (mut tags, mut cover) = (Vec::new(), None);
        if self.keep_metadata
            && let Ok(demuxer) = crate::demuxer::open_demuxer(&self.source)
        {
            tags = demuxer.metadata().to_vec();
            // It named the source's encoder.
            tags.retain(|(key, _)| key != "encoder");
            cover = demuxer.cover().map(<[u8]>::to_vec);
        }
        for (key, value) in &self.metadata {
            crate::metadata::set(&mut tags, key, value);
        }
        FileTags { tags, cover: self.cover.clone().or(cover) }
    }

    /// Exports, calling `progress` with the share done (0 to 1) as it goes.
    /// `progress` returning `false` cancels: the partial target is deleted
    /// and [`Error::Stopped`] returned.
    pub fn run(self, progress: impl FnMut(f64) -> bool + Send) -> Result<ExportStats> {
        // On a thread of its own, so on Windows the work is in the MTA whatever
        // the caller's thread is.
        self.check()?;
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    #[cfg(windows)]
                    crate::mf::com_thread()?;
                    let target = self.target.clone();
                    let result = self
                        .trimmed()
                        .and_then(|mut export| export.resolve_crop().map(|_| export))
                        .and_then(|export| export.export(progress));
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

impl Export {
    /// What the audio tracks do.
    fn audio_settings(&self) -> audio::Settings {
        audio::Settings {
            codec: self.audio_codec,
            kbps: self.audio_kbps,
            loudness: self.loudness,
            normalize: self.normalize,
            volume: self.volume,
            rate: self.sample_rate,
            channels: self.channels,
            speed: self.speed,
            fades: (self.fades.0.as_secs_f64(), self.fades.1.as_secs_f64()),
            mix: self.mix_audio,
            reverse: self.reverse,
            loops: self.loops,
        }
    }

    /// The output's length for the `(start, end)` range, 100 ns.
    fn output_length(&self, (start, end): (i64, i64)) -> i64 {
        ((end - start) as f64 * self.loops as f64 / self.speed).round() as i64
    }

    /// The crop, found when it is automatic.
    fn resolve_crop(&mut self) -> Result<()> {
        if self.auto_crop && !self.no_video {
            let (x, y, w, h) = detect_crop(&self.source, self.range.clone())?;
            self.crop = Some((x, y, w, h));
        }
        Ok(())
    }

    /// Lays out a `source` picture of `aspect` pixels.
    fn layout(&self, source: (u32, u32), aspect: (u32, u32)) -> layout::Layout {
        let turns = self.rotation.map_or(0, Rotation::turns);
        layout::layout(source, aspect, self.crop, turns, self.fit, self.max_height)
    }

    /// The reads through the source of an export of `(start, end)` with
    /// frames `frame` long, whose output pictures are `bytes` each.
    fn passes(&self, range: (i64, i64), frame: i64, bytes: usize) -> Vec<timeline::Pass> {
        let piece = self.reverse.then(|| (self.reverse_budget / bytes.max(1)).max(2));
        timeline::passes(range, frame, self.loops, piece)
    }

    /// The output's audio tracks and what each is made of: the source's
    /// from `origin` (its packets' time of the first frame) over `range`,
    /// an added file's, mixed or not, into an output `length` long.
    fn planned_audio(
        &self,
        names: &[Option<String>],
        origin: i64,
        range: (i64, i64),
        length: i64,
    ) -> Result<Vec<audio::Planned>> {
        if self.no_audio {
            return Ok(Vec::new());
        }
        let replaced = self.added_audio.as_ref().is_some_and(|(_, replace)| *replace);
        let mut planned = match replaced {
            true => Vec::new(),
            false => audio::source_inputs(&self.source, self.audio_tracks.as_deref(), names, origin, range)?,
        };
        if let Some((path, _)) = &self.added_audio {
            let offset = (self.audio_offset * crate::clock::HNS_PER_SEC as f64).round() as i64;
            planned.push(audio::added_input(path, offset, length)?);
        }
        Ok(audio::mixed(planned, &self.audio_settings()))
    }

    /// The export with its range cut to the sound, when asked.
    fn trimmed(mut self) -> Result<Self> {
        let Some((threshold, min)) = self.trim_silence else { return Ok(self) };
        let mut detect = crate::Detect::new(&self.source).silence(threshold, min);
        if let Some(range) = self.range.clone() {
            detect = detect.range(range);
        }
        if let Some(tracks) = self.audio_tracks.clone() {
            detect = detect.audio_tracks(tracks);
        }
        self.range = Some(detect.sound_range()?);
        Ok(self)
    }

    /// The output's frame rate as a fraction when frames go onto its ticks:
    /// the one asked for, else the source's when the speed changes.
    fn output_rate(&self, source_fps: f64) -> Option<(u32, u32)> {
        self.frame_rate.or((self.speed != 1.0).then(|| timeline::fraction(source_fps)))
    }

    /// Frames from one keyframe to the next at `fps`.
    fn keyint(&self, fps: f64) -> u32 {
        (self.keyframe_secs.unwrap_or(2.0) * fps).round().max(1.0) as u32
    }

    /// The fades as 100 ns.
    fn fades_hns(&self) -> (i64, i64) {
        ((self.fades.0.as_nanos() / 100) as i64, (self.fades.1.as_nanos() / 100) as i64)
    }

    /// Fails early on what can't be done.
    fn check(&self) -> Result<()> {
        if self.no_audio && self.no_video {
            return Err(Error::Unsupported("nothing to export: no audio and no video".into()));
        }
        if self.no_audio && (self.added_audio.is_some() || self.mix_audio) {
            return Err(Error::Unsupported("adding or mixing audio needs the audio: leave out no_audio".into()));
        }
        Ok(())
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
        // An HLS playlist of MPEG-TS segments.
        Some("m3u8") => Ok(Container::Ts),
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

