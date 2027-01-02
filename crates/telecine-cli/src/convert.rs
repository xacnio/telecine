//! `telecine convert`, `join` and `repair`.

use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use telecine::{AudioCodec, Container, Demuxer, PacketRecorder, Repair, TrackKind, VideoCodec};

use crate::{container_for, describe, parse_time, Result, HNS};

#[derive(clap::Args)]
pub struct Args {
    /// The file to read, or an HLS playlist's http(s) address, which is
    /// copied as it arrives, or a picture to save in another format or
    /// make into a video with the sound of --replace-audio.
    input: PathBuf,
    /// For HLS: the best variant at most this tall.
    #[arg(long)]
    hls_height: Option<u32>,
    /// The file to write (.mp4, .mov, .mkv, .webm or .ts), an HLS playlist
    /// (.m3u8) with its segments beside it, the sound alone (.wav, .flac, .aac
    /// or .mp3), a subtitle track alone (.srt, .vtt or .ass), an rtmp:// or
    /// rtmps:// address to stream to, or for a picture: .jpg, .png, .webp,
    /// .avif, .heic, .bmp, .tif, .gif or .jxr. Animated GIF, WebP and PNG
    /// (APNG) convert to each other, keeping frame times and loop count.
    output: String,
    /// Copies the video and audio as they are, where the output carries
    /// them, without encoding: fast and lossless.
    #[arg(long)]
    copy: bool,
    /// Writes fragmented MP4 or MOV, which plays up to a crash.
    #[arg(long)]
    fragmented: bool,
    /// Starts here: seconds, or [hh:]mm:ss[.ms]. A copy to a regular MP4 or
    /// MOV plays from exactly here; other copies start at the keyframe
    /// before it, or after it in files that can't seek.
    #[arg(long, short = 's', value_parser = parse_time)]
    start: Option<Duration>,
    /// Ends here.
    #[arg(long, short = 'e', value_parser = parse_time)]
    end: Option<Duration>,
    /// Sends packets no faster than they play, as for a live stream. On by
    /// default when streaming.
    #[arg(long)]
    realtime: bool,
    /// Video codec to encode to.
    #[arg(long, value_enum, default_value = "h264")]
    codec: CodecArg,
    /// Encoder: the GPU's, or x264, x265 or SVT-AV1 on the CPU when built in.
    #[arg(long, value_enum, default_value = "gpu")]
    encoder: EncoderArg,
    /// Preset of the CPU encoders; VP8 and VP9 take fast and slower as
    /// their slower, better speed.
    #[arg(long, value_enum, default_value = "veryfast")]
    preset: PresetArg,
    /// Bitrate in kbit/s: constant, or the average with --max-bitrate.
    #[arg(long, default_value_t = 20_000)]
    bitrate: u32,
    /// Ceiling in kbit/s: makes the bitrate variable.
    #[arg(long)]
    max_bitrate: Option<u32>,
    /// Constant quality from 1 (smallest) to 100 (best) instead of a bitrate;
    /// for pictures and animations, the quality of a JPEG, WebP, AVIF, HEIC or
    /// JPEG XR (90; WebP and JPEG XR are lossless at 100).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=100))]
    quality: Option<u8>,
    /// Scales the video or picture down to this height at most.
    #[arg(long)]
    height: Option<u32>,
    /// Audio codec to encode to.
    #[arg(long, value_enum, default_value = "aac")]
    audio: AudioArg,
    /// Audio bitrate in kbit/s.
    #[arg(long, default_value_t = 192)]
    audio_bitrate: u32,
    /// Video decoder for encoding.
    #[arg(long, value_enum, default_value = "auto")]
    decoder: DecoderArg,
    /// Keeps only this part of the picture: width:height:x:y in pixels, or
    /// auto to cut the black bars found in frames across the range.
    #[arg(long, value_parser = parse_crop)]
    crop: Option<CropArg>,
    /// Turns the picture clockwise by 90, 180 or 270 degrees.
    #[arg(long, value_parser = ["90", "180", "270"])]
    rotate: Option<String>,
    /// Draws this picture (PNG, JPEG, ...) over the video.
    #[arg(long)]
    watermark: Option<PathBuf>,
    /// Corner for the watermark.
    #[arg(long, value_enum, default_value = "bottom-right")]
    watermark_corner: CornerArg,
    /// Width of the watermark in pixels; at most a quarter of the video by default.
    #[arg(long)]
    watermark_width: Option<u32>,
    /// Opacity of the watermark, 0 to 1.
    #[arg(long, default_value_t = 1.0)]
    watermark_opacity: f32,
    /// Brings the audio to this loudness in LUFS, such as -14 or -23.
    #[arg(long, allow_negative_numbers = true)]
    loudness: Option<f64>,
    /// Brings the audio's highest peak to this level in dBFS, such as -3,
    /// or -1 when not given: one gain for each whole track. It goes by the
    /// peak, not by how loud it sounds as --loudness does; with --loudness
    /// it is the limiter's ceiling instead. Comes before --volume.
    #[arg(long, value_name = "DB", num_args = 0..=1, default_missing_value = "-1",
          value_parser = crate::detect::parse_db, allow_negative_numbers = true)]
    normalize: Option<f64>,
    /// Cuts the silence at the start and the end of the range, picture and
    /// sound. With --copy the start goes back to a keyframe, except in a
    /// regular MP4 or MOV.
    #[arg(long)]
    trim_silence: bool,
    #[command(flatten)]
    silence: crate::detect::SilenceArgs,
    /// Audio tracks to keep, from 1, such as 2 or 1,3; all by default. For a
    /// .wav, .flac, .aac or .mp3 output: the one to save, the first by default.
    #[arg(long, value_delimiter = ',', value_parser = parse_track)]
    audio_track: Vec<usize>,
    /// Leaves the audio out.
    #[arg(long)]
    no_audio: bool,
    /// Leaves the video out: the audio alone in .mp4, .mov, .mkv or .webm.
    #[arg(long)]
    no_video: bool,
    /// Frame rate, such as 30 or 30000/1001: frames are dropped or repeated
    /// by their time.
    #[arg(long, value_parser = parse_rate)]
    fps: Option<(u32, u32)>,
    /// Seconds from one keyframe to the next.
    #[arg(long, default_value_t = 2.0)]
    keyframe_interval: f64,
    /// Plays this many times as fast, 0.25 to 4; the sound keeps its pitch.
    #[arg(long)]
    speed: Option<f64>,
    /// Fades in from black and silence over this many seconds.
    #[arg(long)]
    fade_in: Option<f64>,
    /// Fades out to black and silence over this many seconds at the end.
    #[arg(long)]
    fade_out: Option<f64>,
    /// Mirrors the picture, before --rotate turns it.
    #[arg(long, value_enum)]
    flip: Option<FlipArg>,
    /// Makes the video exactly this size, such as 1080x1920 for a vertical
    /// clip, after --crop, --flip and --rotate; --height scales it down.
    #[arg(long, value_parser = parse_size)]
    fit: Option<(u32, u32)>,
    /// How --fit fills the size: pad shows the whole picture with bars
    /// around it, crop fills it and cuts what overflows, as much on each side.
    #[arg(long, value_enum, default_value = "pad")]
    fit_mode: FitModeArg,
    /// Colour of the bars --fit pads with: a name (black, white, grey, red,
    /// green, blue) or RRGGBB.
    #[arg(long, value_parser = parse_color, default_value = "black")]
    pad_color: [u8; 3],
    /// Lightens (up to 1) or darkens (down to -1) the picture.
    #[arg(long, allow_negative_numbers = true, value_parser = parse_amount(-1.0, 1.0))]
    brightness: Option<f32>,
    /// Contrast as a factor: 1 leaves it, 0 is flat grey, 2 twice as strong.
    #[arg(long, value_parser = parse_amount(0.0, 4.0))]
    contrast: Option<f32>,
    /// Colour strength as a factor, 0 (grey) to 3; 1 leaves it.
    #[arg(long, value_parser = parse_amount(0.0, 3.0))]
    saturation: Option<f32>,
    /// Gamma correction, 0.1 to 10: above 1 lifts the shadows.
    #[arg(long, value_parser = parse_amount(0.1, 10.0))]
    gamma: Option<f32>,
    /// Takes the colour out, as --saturation 0.
    #[arg(long)]
    grayscale: bool,
    /// Plays the range backwards, picture and sound. The frames are decoded
    /// in pieces of up to 1 GiB, each from the keyframe before it; the sound
    /// is held whole, about 23 MB a minute a track.
    #[arg(long)]
    reverse: bool,
    /// Plays the range this many times in a row; with --copy too.
    #[arg(long = "loop", value_name = "COUNT", value_parser = clap::value_parser!(u32).range(1..=1000))]
    loops: Option<u32>,
    /// Audio gain: decibels such as -6dB or 3dB, or a factor such as 0.5.
    /// Comes after --loudness; a limiter keeps a gain from clipping.
    #[arg(long, value_parser = parse_volume, allow_hyphen_values = true)]
    volume: Option<f32>,
    /// Mixes the audio down to 1 (mono) or 2 (stereo) channels.
    #[arg(long, value_parser = clap::value_parser!(u16).range(1..=2))]
    channels: Option<u16>,
    /// Resamples the audio to this rate in Hz, such as 44100.
    #[arg(long, value_parser = clap::value_parser!(u32).range(8_000..=192_000))]
    sample_rate: Option<u32>,
    /// Mixes all audio tracks into one, each in its place in time, such as
    /// a game's sound and a microphone.
    #[arg(long)]
    mix_audio: bool,
    /// Adds the first audio track of this file as one more track, cut to
    /// the video's length.
    #[arg(long, conflicts_with = "replace_audio")]
    add_audio: Option<PathBuf>,
    /// Uses the first audio track of this file instead of the source's.
    #[arg(long)]
    replace_audio: Option<PathBuf>,
    /// Seconds into the output the added audio starts at; below zero, how
    /// far into its file the output starts.
    #[arg(long, allow_negative_numbers = true, default_value_t = 0.0)]
    audio_offset: f64,
    /// Puts this picture in the output as its cover: in MP4, MOV, MKV, MP3
    /// and FLAC. The source's cover is kept otherwise.
    #[arg(long)]
    cover: Option<PathBuf>,
    /// Adds a subtitle file (.srt, .vtt or .ass) as a track, timed like the
    /// input; a language, default and forced may follow, such as
    /// subs.srt:eng or subs.srt:ger:forced. Again for more.
    #[arg(long, value_name = "FILE[:LANG]")]
    add_sub: Vec<String>,
    /// Leaves out the input's subtitle tracks, which are kept where the
    /// output carries them: all in .mkv, text in .mp4 and .mov, WebVTT and
    /// text in .webm.
    #[arg(long)]
    no_subs: bool,
    /// For a .srt, .vtt or .ass output: the subtitle track to save, from 1.
    #[arg(long, default_value_t = 1, value_parser = parse_track)]
    sub_track: usize,
    /// Sets the chapters from a file of lines such as "00:01:30 The storm",
    /// or in the ;FFMETADATA1 format, timed like the input.
    #[arg(long, conflicts_with = "no_chapters")]
    chapters: Option<PathBuf>,
    /// Leaves out the input's chapters, which are kept in .mp4, .mov, .mkv
    /// and .webm outputs.
    #[arg(long)]
    no_chapters: bool,
    /// For an .m3u8 output: seconds a segment lasts at least, cut at the
    /// keyframe that reaches it.
    #[arg(long, default_value_t = 6.0)]
    hls_time: f64,
    /// For an .m3u8 output: fragmented MP4 segments instead of MPEG-TS.
    #[arg(long)]
    hls_fmp4: bool,
    #[command(flatten)]
    tags: TagArgs,
}

/// A subtitle file with its language and flags, from `file[:lang][:default][:forced]`.
fn added_sub(spec: &str) -> Result<telecine::SubtitleTrack> {
    let mut path = spec;
    let (mut language, mut default, mut forced) = (None, false, false);
    // Suffixes from the right: a drive letter's colon is followed by a path.
    while let Some((head, tail)) = path.rsplit_once(':') {
        let word = tail.trim().to_ascii_lowercase();
        match word.as_str() {
            "default" => default = true,
            "forced" => forced = true,
            _ if language.is_none()
                && (2..=8).contains(&word.len())
                && word.chars().all(|c| c.is_ascii_alphabetic() || c == '-') =>
            {
                language = Some(word)
            }
            _ => break,
        }
        path = head;
    }
    let opened = telecine::SubtitleTrack::open(path).map_err(|e| format!("{path}: {e}"))?;
    let mut track = opened.default(default).forced(forced);
    if let Some(language) = language {
        track = track.language(&language);
    }
    Ok(track)
}

/// The chapters from `start` to `end` of `chapters`, timed from `start`: the
/// one playing at `start` begins at 0.
fn cut_chapters(chapters: &[telecine::Chapter], start: Duration, end: Option<Duration>) -> Vec<telecine::Chapter> {
    let mut out = Vec::new();
    for (i, chapter) in chapters.iter().enumerate() {
        let next = chapters.get(i + 1).map(|c| c.start);
        if end.is_some_and(|e| chapter.start >= e) || next.is_some_and(|n| n <= start) {
            continue;
        }
        out.push(telecine::Chapter::new(chapter.start.saturating_sub(start), chapter.title.clone()));
    }
    out
}

/// The chapters asked for: from `--chapters`, else the input's unless left out.
fn wanted_chapters(args: &Args) -> Result<Option<Vec<telecine::Chapter>>> {
    if let Some(path) = &args.chapters {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        return Ok(Some(telecine::parse_chapters(&text)?));
    }
    Ok(None)
}

/// The tags of an MP4, MOV, MKV or WebM output.
#[derive(clap::Args)]
pub(crate) struct TagArgs {
    /// The file's title.
    #[arg(long)]
    title: Option<String>,
    /// A tag as key=value, such as artist=Someone or comment=Text; again for
    /// more. An empty value takes the key out. The source's tags are kept.
    #[arg(long = "metadata", value_name = "KEY=VALUE", value_parser = parse_tag)]
    metadata: Vec<(String, String)>,
    /// Leaves out the source's tags and cover; --title, --metadata and
    /// --cover still go in.
    #[arg(long)]
    pub(crate) strip_metadata: bool,
}

impl TagArgs {
    /// The tags given, the title first.
    pub(crate) fn given(&self) -> Vec<(String, String)> {
        let title = self.title.iter().map(|t| ("title".to_string(), t.clone()));
        title.chain(self.metadata.iter().cloned()).collect()
    }

    /// The tags of a copy: the source's unless stripped, then those given.
    pub(crate) fn over(&self, source: &[(String, String)]) -> Vec<(String, String)> {
        let mut tags: Vec<(String, String)> = if self.strip_metadata { Vec::new() } else { source.to_vec() };
        for (key, value) in self.given() {
            let key = key.to_ascii_lowercase();
            tags.retain(|(k, _)| *k != key);
            if !value.is_empty() {
                tags.push((key, value));
            }
        }
        tags
    }
}

fn parse_tag(text: &str) -> std::result::Result<(String, String), String> {
    match text.split_once('=') {
        Some((key, value)) if !key.trim().is_empty() => Ok((key.trim().to_string(), value.to_string())),
        _ => Err(format!("not a tag: {text} (give key=value)")),
    }
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum FlipArg {
    Horizontal,
    Vertical,
}

/// A track number, from 1.
pub(crate) fn parse_track(text: &str) -> std::result::Result<usize, String> {
    match text.trim().parse::<usize>() {
        Ok(n) if n > 0 => Ok(n),
        _ => Err("give track numbers from 1".into()),
    }
}

/// A frame rate: a number or a fraction such as 30000/1001.
pub(crate) fn parse_rate(text: &str) -> std::result::Result<(u32, u32), String> {
    let number = |text: &str| text.trim().parse::<u32>().map_err(|e| e.to_string());
    let (num, den) = match text.split_once('/') {
        Some((num, den)) => (number(num)?, number(den)?),
        None => {
            let fps = text.trim().parse::<f64>().map_err(|e| e.to_string())?;
            ((fps * 1000.0).round() as u32, 1000)
        }
    };
    if num == 0 || den == 0 || num as f64 / den as f64 > 1000.0 {
        return Err("give a rate such as 30 or 30000/1001".into());
    }
    Ok((num, den))
}

/// A gain: decibels with dB after them, else a factor.
fn parse_volume(text: &str) -> std::result::Result<f32, String> {
    let text = text.trim();
    let lower = text.to_ascii_lowercase();
    let gain = match lower.strip_suffix("db") {
        Some(db) => 10f32.powf(db.trim().parse::<f32>().map_err(|e| e.to_string())? / 20.0),
        None => text.parse::<f32>().map_err(|e| e.to_string())?,
    };
    if !gain.is_finite() || gain < 0.0 {
        return Err("give decibels such as -6dB, or a factor such as 0.5".into());
    }
    Ok(gain)
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum CornerArg {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

/// `--crop`: an area, or the black bars' inside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CropArg {
    Auto,
    /// Width, height, x and y.
    Area(u32, u32, u32, u32),
}

fn parse_crop(text: &str) -> std::result::Result<CropArg, String> {
    if text.trim().eq_ignore_ascii_case("auto") {
        return Ok(CropArg::Auto);
    }
    let parts: Vec<u32> = text.split(':').map(|p| p.trim().parse::<u32>()).collect::<std::result::Result<_, _>>().map_err(|e| e.to_string())?;
    match parts[..] {
        [w, h] => Ok(CropArg::Area(w, h, 0, 0)),
        [w, h, x, y] => Ok(CropArg::Area(w, h, x, y)),
        _ => Err("give width:height:x:y or auto".into()),
    }
}

/// A size such as 1080x1920.
fn parse_size(text: &str) -> std::result::Result<(u32, u32), String> {
    let bad = || format!("not a size: {text} (give width x height, such as 1080x1920)");
    let lower = text.trim().to_ascii_lowercase();
    let (w, h) = lower.split_once('x').ok_or_else(bad)?;
    match (w.trim().parse::<u32>(), h.trim().parse::<u32>()) {
        (Ok(w), Ok(h)) if (2..=16_384).contains(&w) && (2..=16_384).contains(&h) => Ok((w, h)),
        _ => Err(bad()),
    }
}

/// A colour: a name, or red, green and blue as RRGGBB, with # or not.
fn parse_color(text: &str) -> std::result::Result<[u8; 3], String> {
    let text = text.trim().to_ascii_lowercase();
    let named = match text.as_str() {
        "black" => Some([0, 0, 0]),
        "white" => Some([255, 255, 255]),
        "grey" | "gray" => Some([128, 128, 128]),
        "red" => Some([255, 0, 0]),
        "green" => Some([0, 255, 0]),
        "blue" => Some([0, 0, 255]),
        _ => None,
    };
    if let Some(rgb) = named {
        return Ok(rgb);
    }
    let hex = text.trim_start_matches('#').trim_start_matches("0x");
    let channel = |i: usize| hex.get(i..i + 2).and_then(|h| u8::from_str_radix(h, 16).ok());
    match (hex.len(), channel(0), channel(2), channel(4)) {
        (6, Some(r), Some(g), Some(b)) => Ok([r, g, b]),
        _ => Err(format!("not a colour: {text} (give a name such as black, or RRGGBB)")),
    }
}

/// A number from `low` to `high`.
fn parse_amount(low: f32, high: f32) -> impl Fn(&str) -> std::result::Result<f32, String> + Clone {
    move |text| match text.trim().parse::<f32>() {
        Ok(v) if (low..=high).contains(&v) => Ok(v),
        _ => Err(format!("give a number from {low} to {high}")),
    }
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum FitModeArg {
    Pad,
    Crop,
}

#[derive(Clone, Copy, clap::ValueEnum)]
pub(crate) enum CodecArg {
    H264,
    Hevc,
    Av1,
    /// On the CPU everywhere.
    Vp8,
    /// On the CPU everywhere.
    Vp9,
}

#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum EncoderArg {
    Gpu,
    X264,
    X265,
    Svt,
}

#[derive(Clone, Copy, clap::ValueEnum)]
pub(crate) enum PresetArg {
    Ultrafast,
    Superfast,
    Veryfast,
    Faster,
    Fast,
    Medium,
    Slow,
}

#[derive(Clone, Copy, clap::ValueEnum)]
pub(crate) enum AudioArg {
    Aac,
    HeAac,
    HeAacV2,
    Opus,
    Mp3,
    Flac,
}

#[derive(Clone, Copy, clap::ValueEnum)]
pub(crate) enum DecoderArg {
    Auto,
    #[cfg(windows)]
    Mf,
    #[cfg(any(windows, target_os = "linux"))]
    Nvdec,
    #[cfg(windows)]
    D3d11,
    #[cfg(target_os = "linux")]
    Vaapi,
    #[cfg(target_os = "macos")]
    Videotoolbox,
    Cpu,
}

impl From<DecoderArg> for telecine::Decoder {
    fn from(decoder: DecoderArg) -> Self {
        use telecine::Decoder;
        match decoder {
            DecoderArg::Auto => Decoder::Auto,
            #[cfg(windows)]
            DecoderArg::Mf => Decoder::MediaFoundation,
            #[cfg(any(windows, target_os = "linux"))]
            DecoderArg::Nvdec => Decoder::Nvdec,
            #[cfg(windows)]
            DecoderArg::D3d11 => Decoder::D3d11va,
            #[cfg(target_os = "linux")]
            DecoderArg::Vaapi => Decoder::VaApi,
            #[cfg(target_os = "macos")]
            DecoderArg::Videotoolbox => Decoder::VideoToolbox,
            DecoderArg::Cpu => Decoder::Cpu,
        }
    }
}

impl From<CodecArg> for VideoCodec {
    fn from(codec: CodecArg) -> Self {
        match codec {
            CodecArg::H264 => VideoCodec::H264,
            CodecArg::Hevc => VideoCodec::Hevc,
            CodecArg::Av1 => VideoCodec::Av1,
            CodecArg::Vp8 => VideoCodec::Vp8,
            CodecArg::Vp9 => VideoCodec::Vp9,
        }
    }
}

impl From<AudioArg> for AudioCodec {
    fn from(codec: AudioArg) -> Self {
        match codec {
            AudioArg::Aac => AudioCodec::Aac,
            AudioArg::HeAac => AudioCodec::HeAac,
            AudioArg::HeAacV2 => AudioCodec::HeAacV2,
            AudioArg::Opus => AudioCodec::Opus,
            AudioArg::Mp3 => AudioCodec::Mp3,
            AudioArg::Flac => AudioCodec::Flac,
        }
    }
}

#[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
pub(crate) fn preset(preset: PresetArg) -> telecine::Preset {
    use telecine::Preset;
    match preset {
        PresetArg::Ultrafast => Preset::Ultrafast,
        PresetArg::Superfast => Preset::Superfast,
        PresetArg::Veryfast => Preset::Veryfast,
        PresetArg::Faster => Preset::Faster,
        PresetArg::Fast => Preset::Fast,
        PresetArg::Medium => Preset::Medium,
        PresetArg::Slow => Preset::Slow,
    }
}

pub(crate) fn rate(bitrate: u32, max_bitrate: Option<u32>, quality: Option<u8>) -> telecine::RateControl {
    use telecine::RateControl;
    match (quality, max_bitrate) {
        (Some(q), _) => RateControl::Quality(q),
        (None, Some(max)) => RateControl::Vbr { kbps: bitrate, max_kbps: max.max(bitrate) },
        (None, None) => RateControl::Cbr { kbps: bitrate },
    }
}

pub fn run(args: Args) -> Result<()> {
    let stream = args.output.starts_with("rtmp://") || args.output.starts_with("rtmps://");
    if may_move(&args.input) && keeps_motion(std::path::Path::new(&args.output)) {
        // Stills, and what this crate can't read, go the way of other pictures.
        if let Ok(animation) = telecine::Animation::open(&args.input)
            && animation.frames.len() > 1
        {
            return save_animation(&args, animation);
        }
    }
    let extension = std::path::Path::new(&args.output).extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
    if matches!(extension.as_deref(), Some("wav" | "flac" | "aac" | "mp3")) {
        if args.trim_silence || args.normalize.is_some() {
            return Err("--trim-silence and --normalize need a container: write .mka or .mp4 with --no-video".into());
        }
        let track = args.audio_track.first().copied().unwrap_or(1);
        let stats = match (&args.cover, args.tags.strip_metadata) {
            (Some(path), _) => {
                let cover = crate::picture::cover_bytes(path)?;
                telecine::save_audio_with_cover(&args.input, track - 1, &args.output, Some(&cover))?
            }
            (None, true) => telecine::save_audio_with_cover(&args.input, track - 1, &args.output, None)?,
            (None, false) => telecine::save_audio(&args.input, track - 1, &args.output)?,
        };
        eprintln!(
            "wrote {:.3} s, {} Hz, {}{}",
            stats.samples as f64 / stats.sample_rate.max(1) as f64,
            stats.sample_rate,
            crate::channel_name(stats.channels),
            if stats.copied { ", copied" } else { "" }
        );
        return Ok(());
    }
    if matches!(extension.as_deref(), Some(e) if PICTURES.contains(&e)) {
        return picture(&args);
    }
    if matches!(extension.as_deref(), Some("srt" | "vtt" | "ass" | "ssa")) {
        return save_subtitles(&args);
    }
    let input = args.input.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
    if matches!(input.as_deref(), Some(e) if PICTURES.contains(&e)) && !crate::is_url(&args.input) {
        return picture_video(args);
    }
    if args.copy || stream || crate::is_url(&args.input) {
        let filters = args.crop.is_some()
            || args.rotate.is_some()
            || args.watermark.is_some()
            || args.loudness.is_some()
            || args.normalize.is_some();
        if filters {
            let filters = "--crop, --rotate, --watermark, --loudness and --normalize";
            return Err(format!("{filters} need encoding: leave out --copy").into());
        }
        let picture = args.fit.is_some()
            || args.brightness.is_some()
            || args.contrast.is_some()
            || args.saturation.is_some()
            || args.gamma.is_some()
            || args.grayscale
            || args.reverse;
        if picture {
            return Err("--fit, the colour options and --reverse need encoding: leave out --copy".into());
        }
        if args.loops.is_some_and(|n| n > 1) && (stream || crate::is_url(&args.input)) {
            return Err("--loop copies files only: give a file, not an address or a stream".into());
        }
        let effects = args.fps.is_some()
            || args.speed.is_some()
            || args.fade_in.is_some()
            || args.fade_out.is_some()
            || args.flip.is_some()
            || args.volume.is_some()
            || args.channels.is_some()
            || args.sample_rate.is_some()
            || args.mix_audio
            || args.add_audio.is_some()
            || args.replace_audio.is_some();
        if effects {
            return Err("--fps, --speed, the fades, --flip, --volume, --channels, --sample-rate and mixing or adding \
                        audio need encoding: leave out --copy"
                .into());
        }
        if args.no_audio && args.no_video {
            return Err("--no-audio and --no-video leave nothing".into());
        }
        if args.trim_silence {
            if crate::is_url(&args.input) {
                return Err("--trim-silence needs a file, not a stream".into());
            }
            return copy(trimmed(args)?, stream);
        }
        copy(args, stream)
    } else {
        encode(args)
    }
}

fn extension(path: &std::path::Path) -> String {
    path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase()
}

/// Whether the input may move: a GIF, WebP or JPEG XL file, or a PNG file with an
/// animation control chunk before its picture.
fn may_move(path: &std::path::Path) -> bool {
    match extension(path).as_str() {
        "gif" | "webp" | "jxl" => true,
        "png" | "apng" => {
            use std::io::Read;
            let mut head = Vec::new();
            let read = File::open(path).and_then(|f| f.take(1 << 16).read_to_end(&mut head));
            let at = |tag: &[u8]| head.windows(4).position(|w| w == tag);
            read.is_ok() && at(b"acTL").is_some_and(|a| at(b"IDAT").is_none_or(|i| a < i))
        }
        _ => false,
    }
}

/// Whether the output keeps an animation: GIF, WebP, APNG or JPEG XL.
fn keeps_motion(path: &std::path::Path) -> bool {
    matches!(extension(path).as_str(), "gif" | "webp" | "png" | "apng" | "jxl")
}

/// A GIF, WebP or APNG animation into another, cropped, turned and scaled on
/// the way.
fn save_animation(args: &Args, mut animation: telecine::Animation) -> Result<()> {
    if args.crop == Some(CropArg::Auto) {
        return Err("--crop auto is for videos: give width:height:x:y".into());
    }
    if let Some(CropArg::Area(w, h, x, y)) = args.crop {
        animation = animation.cropped(x, y, w, h);
    }
    if let Some(degrees) = &args.rotate {
        animation = animation.rotated(match degrees.as_str() {
            "90" => 1,
            "180" => 2,
            _ => 3,
        });
    }
    if let Some(height) = args.height {
        animation = animation.scaled_to_height(height);
    }
    let output = std::path::Path::new(&args.output);
    animation.save_with_quality(output, args.quality.unwrap_or(90))?;
    let bytes = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    let loops = match animation.loops {
        0 => "looping".to_string(),
        1 => "playing once".to_string(),
        n => format!("playing {n} times"),
    };
    eprintln!(
        "wrote {}x{}, {} frames, {:.2} s {loops}, {:.1} KB",
        animation.width,
        animation.height,
        animation.frames.len(),
        animation.duration().as_secs_f64(),
        bytes as f64 / 1024.0
    );
    Ok(())
}

/// Extensions of the pictures `convert` writes.
const PICTURES: [&str; 16] =
    ["jpg", "jpeg", "png", "webp", "jxl", "avif", "bmp", "tif", "tiff", "gif", "heic", "heif", "hif", "jxr", "wdp", "hdp"];

/// A picture into another format, cropped, turned and scaled on the way.
fn picture(args: &Args) -> Result<()> {
    let input = args.input.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
    if matches!(input.as_deref(), Some("mp4" | "m4v" | "mov" | "mkv" | "webm" | "ts" | "m2ts" | "mts" | "flv" | "avi")) {
        return Err("to save a frame of a video, use telecine thumbnail".into());
    }
    if args.crop == Some(CropArg::Auto) {
        return Err("--crop auto is for videos: give width:height:x:y".into());
    }
    let mut picture = telecine::Picture::open(&args.input)?;
    if let Some(CropArg::Area(w, h, x, y)) = args.crop {
        picture = picture.cropped(x, y, w, h);
    }
    if let Some(degrees) = &args.rotate {
        picture = picture.rotated(match degrees.as_str() {
            "90" => 1,
            "180" => 2,
            _ => 3,
        });
    }
    if let Some(height) = args.height {
        picture = picture.scaled_to_height(height);
    }
    let output = std::path::Path::new(&args.output);
    picture.save_with_quality(output, args.quality.unwrap_or(90))?;
    let bytes = std::fs::metadata(output).map(|m| m.len()).unwrap_or(0);
    eprintln!("wrote {}x{}, {:.1} KB", picture.width, picture.height, bytes as f64 / 1024.0);
    Ok(())
}

/// The arguments with --start and --end moved in to where the sound starts
/// and ends.
fn trimmed(mut args: Args) -> Result<Args> {
    let mut detect = telecine::Detect::new(&args.input).silence(args.silence.silence_threshold, args.silence.min());
    if args.start.is_some() || args.end.is_some() {
        detect = detect.range(args.start.unwrap_or_default()..args.end.unwrap_or(Duration::from_secs(1 << 40)));
    }
    if !args.audio_track.is_empty() {
        detect = detect.audio_tracks(args.audio_track.iter().map(|n| n - 1));
    }
    let range = detect.sound_range()?;
    (args.start, args.end) = (Some(range.start), Some(range.end));
    Ok(args)
}

/// A picture into a video, as long as the sound of --replace-audio or
/// --add-audio, else as --end says (5 seconds by default).
fn picture_video(args: Args) -> Result<()> {
    let output = PathBuf::from(&args.output);
    let container =
        container_for(&output, args.fragmented).ok_or("the output must end in .mp4, .mov, .mkv, .webm or .ts")?;
    let (encoder, codec) = encoder_for(args.encoder, args.preset, args.codec)?;
    let rate = match (args.quality, args.max_bitrate) {
        (None, Some(_)) => rate(args.bitrate, args.max_bitrate, None),
        (quality, _) => telecine::RateControl::Quality(quality.unwrap_or(70)),
    };
    let mut show = telecine::Slideshow::new([&args.input], &output)
        .container(container)
        .codec(codec)
        .encoder(encoder)
        .rate(rate)
        .keyframe_interval(args.keyframe_interval)
        .audio_bitrate_kbps(args.audio_bitrate);
    match args.replace_audio.as_ref().or(args.add_audio.as_ref()) {
        Some(sound) => show = show.sound(sound),
        None => show = show.duration(args.end.unwrap_or(Duration::from_secs(5))),
    }
    if let Some((num, den)) = args.fps {
        show = show.frame_rate(num, den);
    }
    if let Some(height) = args.height {
        let picture = telecine::Picture::open(&args.input)?;
        let width = (height as u64 * picture.width as u64 / picture.height.max(1) as u64) as u32;
        show = show.size(width, height);
    }
    if args.tags.strip_metadata {
        show = show.strip_metadata();
    }
    for (key, value) in args.tags.given() {
        show = show.metadata(&key, &value);
    }
    if let Some(path) = &args.cover {
        show = show.cover(crate::picture::cover_bytes(path)?);
    }
    let stats = show.run(|_| true)?;
    eprintln!(
        "wrote {} frames, {}x{}, {:.1} s, {:.1} MB",
        stats.frames,
        stats.width,
        stats.height,
        stats.duration.as_secs_f64(),
        stats.bytes as f64 / 1e6
    );
    Ok(())
}

/// One subtitle track of the input saved alone, cut to the range.
fn save_subtitles(args: &Args) -> Result<()> {
    let tracks = telecine::SubtitleTrack::from_file(&args.input)?;
    if tracks.is_empty() {
        return Err("the input has no subtitle tracks".into());
    }
    let track = tracks
        .get(args.sub_track - 1)
        .ok_or_else(|| format!("no subtitle track {}: the input has {}", args.sub_track, tracks.len()))?
        .clone();
    let track = match (args.start, args.end) {
        (None, None) => track,
        (start, end) => track.cut(start.unwrap_or_default()..end.unwrap_or(Duration::MAX)),
    };
    track.save(&args.output)?;
    eprintln!("wrote {} subtitles", track.len());
    Ok(())
}

/// The container an output is written in; an HLS playlist's segments are
/// MPEG-TS or, with --hls-fmp4, fragmented MP4.
fn output_container(args: &Args, path: &std::path::Path) -> Result<Container> {
    let fragmented = args.fragmented || (args.hls_fmp4 && telecine_playlist(path));
    Ok(container_for(path, fragmented).ok_or("the output must end in .mp4, .mov, .mkv, .webm, .ts or .m3u8")?)
}

fn telecine_playlist(path: &std::path::Path) -> bool {
    extension(path) == "m3u8"
}

/// Packets as they are into the new container or the stream.
fn copy(args: Args, stream: bool) -> Result<()> {
    let (mut demuxer, _) = crate::open_input(&args.input, args.hls_height)?;
    let tracks = demuxer.tracks().to_vec();
    let video = match args.no_video {
        true => None,
        false => {
            let video = tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. }));
            Some(video.ok_or("copying needs a video track; --no-video copies the audio alone")?.clone())
        }
    };
    let sources: Vec<&telecine::Track> = tracks.iter().filter(|t| matches!(t.kind, TrackKind::Audio { .. })).collect();
    let picked: Vec<&telecine::Track> = match (args.no_audio, args.audio_track.is_empty()) {
        (true, _) => Vec::new(),
        (false, true) => sources.clone(),
        (false, false) => args
            .audio_track
            .iter()
            .map(|&n| {
                let missing = || format!("no audio track {n}: the input has {}", sources.len());
                sources.get(n - 1).copied().ok_or_else(missing)
            })
            .collect::<std::result::Result<_, _>>()?,
    };
    let mut audio = Vec::new();
    for track in picked {
        match track.kind {
            TrackKind::Audio { sample_rate, .. } if sample_rate > 0 => audio.push(track.clone()),
            _ => eprintln!("leaving out track {} ({}): its format isn't known", track.id, describe(track)),
        }
    }
    let fps = if crate::is_url(&args.input) { None } else { demuxer_fps(&args.input) }.unwrap_or(60);
    let kept: Vec<u32> = video.iter().chain(&audio).map(|t| t.id).collect();
    let mut builder = match &video {
        Some(video) => PacketRecorder::builder(video, audio),
        None => PacketRecorder::audio_builder(audio),
    }
    .fps(fps);
    for (key, value) in args.tags.over(demuxer.metadata()) {
        builder = builder.metadata(&key, &value);
    }
    let cover = match &args.cover {
        Some(path) => Some(crate::picture::cover_bytes(path)?),
        None => demuxer.cover().filter(|_| !args.tags.strip_metadata).map(<[u8]>::to_vec),
    };
    if let Some(cover) = &cover {
        builder = builder.cover(cover);
    }

    let mut edits = false;
    if stream {
        builder = builder.stream(&args.output);
    } else {
        let path = PathBuf::from(&args.output);
        let container = output_container(&args, &path)?;
        builder = builder.file(&path).container(container);
        edits = matches!(container, Container::Mp4 | Container::Mov) && !telecine_playlist(&path);
        if telecine_playlist(&path) {
            builder = builder.hls_segment(Duration::from_secs_f64(args.hls_time.max(0.1)));
        }
    }
    let start = args.start.map(|d| (d.as_nanos() / 100) as i64);
    let end = args.end.map(|d| (d.as_nanos() / 100) as i64);
    let rounds = args.loops.unwrap_or(1).max(1);
    // Files that can seek go to the keyframe before the start, and regular MP4
    // and MOV outputs hide what comes before the start with an edit list; a
    // loop plays each round from that keyframe. Files that can't seek start
    // at the first keyframe after it.
    let mut first_seek = None;
    // Where the output plays from, on the input's timeline.
    let mut zero = start.unwrap_or(0);
    if let Some(start) = start {
        first_seek = seek(&mut demuxer, start)?;
        if let Some(key) = first_seek {
            if edits && rounds == 1 {
                builder = builder.trim(start - key);
            } else {
                zero = key;
            }
        }
    }
    if !stream && !crate::is_url(&args.input) {
        let hns = |t: i64| Duration::from_nanos(t.max(0) as u64 * 100);
        let (from, to) = (hns(zero), end.map(hns));
        for track in side_subtitles(&args)? {
            builder = builder.subtitle(track.cut(from..to.unwrap_or(Duration::MAX)));
        }
        let chapters = match wanted_chapters(&args)? {
            Some(given) => given,
            None if args.no_chapters => Vec::new(),
            None => telecine::chapters(&args.input).unwrap_or_default(),
        };
        builder = builder.chapters(cut_chapters(&chapters, from, to));
    }
    let mut recorder = builder.start()?;
    // A stream from the web comes in real time already.
    let realtime = (args.realtime || stream) && !crate::is_url(&args.input);
    let began = Instant::now();
    let mut paced: Option<i64> = None;
    let mut written = 0u64;
    let mut last_report = Instant::now();
    // The track that starts and ends the copy: the video, else any audio.
    let leads = |track: u32| video.as_ref().map_or(kept.contains(&track), |v| v.id == track);
    // Each round's packets come this much later than the file has them, and
    // no track's go back in time.
    let mut shift = 0i64;
    let mut last: std::collections::HashMap<u32, i64> = std::collections::HashMap::new();
    let frame = HNS / fps.max(1) as i64;
    for round in 0..rounds {
        let mut sought = first_seek;
        if round > 0 {
            demuxer = crate::open_input(&args.input, args.hls_height)?.0;
            sought = match start {
                Some(start) => seek(&mut demuxer, start)?,
                None => None,
            };
        }
        // Where the sound ends hides its padding in the last round only.
        let last_round = round + 1 == rounds;
        if !last_round {
            for track in &kept {
                recorder.set_audio_end(*track, None);
            }
        }
        // Times count from the first packet, as players show them.
        let mut origin = sought.map(|_| 0);
        let mut started = start.is_none() || sought.is_some();
        // Where the round's leading track starts and ends, on the file's clock.
        let mut span: Option<(i64, i64)> = None;
        while let Some(mut packet) = demuxer.read()? {
            let origin = *origin.get_or_insert(packet.pts);
            let at = packet.pts - origin;
            if !started {
                let key = packet.keyframe || video.is_none();
                if leads(packet.track) && key && start.is_some_and(|s| at >= s) {
                    started = true;
                } else {
                    continue;
                }
            }
            if end.is_some_and(|e| at >= e) && leads(packet.track) {
                break;
            }
            if leads(packet.track) {
                let ends = packet.pts + if packet.duration > 0 { packet.duration } else { frame };
                span = Some(span.map_or((packet.pts, ends), |(from, to)| (from.min(packet.pts), to.max(ends))));
            }
            packet.pts += shift;
            packet.dts += shift;
            if rounds > 1 && !leads(packet.track) {
                // Sound overlapping the round before is left out.
                if last.get(&packet.track).is_some_and(|&t| packet.pts <= t) {
                    continue;
                }
                last.insert(packet.track, packet.pts);
            }
            if realtime {
                let first = *paced.get_or_insert(packet.pts);
                let due = Duration::from_nanos(((packet.pts - first).max(0) * 100) as u64);
                if let Some(wait) = due.checked_sub(began.elapsed()) {
                    std::thread::sleep(wait);
                }
            }
            if last_round {
                // Some files say where the sound ends only near the end.
                let end = demuxer.tracks().iter().find(|t| t.id == packet.track).and_then(|t| t.audio_end);
                recorder.set_audio_end(packet.track, end.map(|e| e + shift));
            }
            recorder.write(&packet)?;
            written += kept.contains(&packet.track) as u64;
            if last_report.elapsed() > Duration::from_secs(1) {
                last_report = Instant::now();
                eprint!("\r{} packets, {}", written, crate::clock(at + shift));
            }
        }
        shift += span.map_or(0, |(from, to)| to - from);
    }
    recorder.finish()?;
    eprintln!("\rwrote {written} packets in {:.1} s", began.elapsed().as_secs_f64());
    Ok(())
}

/// Goes to the keyframe before `start`; where it is, or None when the file
/// can't seek.
fn seek(demuxer: &mut Demuxer<crate::Source>, start: i64) -> Result<Option<i64>> {
    match demuxer.seek(start) {
        Ok(key) => Ok(Some(key)),
        Err(telecine::Error::Unsupported(_)) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// The input's subtitle tracks unless left out, then those added, on the
/// input's timeline.
fn side_subtitles(args: &Args) -> Result<Vec<telecine::SubtitleTrack>> {
    let mut tracks = Vec::new();
    if !args.no_subs {
        tracks = telecine::SubtitleTrack::from_file(&args.input).unwrap_or_default();
    }
    for spec in &args.add_sub {
        tracks.push(added_sub(spec)?);
    }
    Ok(tracks)
}

/// The video's frame rate rounded, for the file's time scale.
fn demuxer_fps(path: &PathBuf) -> Option<u32> {
    let mut demuxer = Demuxer::open(BufReader::new(File::open(path).ok()?)).ok()?;
    let video = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Video { .. }))?.id;
    let mut times = Vec::new();
    while times.len() < 120 {
        match demuxer.read() {
            Ok(Some(p)) if p.track == video => times.push(p.pts),
            Ok(Some(_)) => {}
            _ => break,
        }
    }
    times.sort_unstable();
    let mut gaps: Vec<i64> = times.windows(2).map(|w| w[1] - w[0]).filter(|&g| g > 0).collect();
    gaps.sort_unstable();
    let gap = *gaps.get(gaps.len() / 2)?;
    Some(((HNS as f64 / gap as f64).round() as u32).clamp(1, 240))
}

fn encode(args: Args) -> Result<()> {
    use telecine::{Corner, Encoder, Export, Picture, Rotation, Watermark};
    let output = PathBuf::from(&args.output);
    let container = output_container(&args, &output)?;
    let encoder = match args.encoder {
        EncoderArg::Gpu => Encoder::Hardware,
        #[cfg(feature = "x264")]
        EncoderArg::X264 => Encoder::X264(preset(args.preset)),
        #[cfg(feature = "x265")]
        EncoderArg::X265 => Encoder::X265(preset(args.preset)),
        #[cfg(feature = "svt-av1")]
        EncoderArg::Svt => Encoder::SvtAv1(preset(args.preset)),
        #[allow(unreachable_patterns)]
        _ => return Err("this build has no such encoder: build with the x264, x265 or svt-av1 feature".into()),
    };
    let codec = match args.encoder {
        EncoderArg::X264 => VideoCodec::H264,
        EncoderArg::X265 => VideoCodec::Hevc,
        EncoderArg::Svt => VideoCodec::Av1,
        EncoderArg::Gpu => args.codec.into(),
    };
    let decoder = telecine::Decoder::from(args.decoder);
    let mut export = Export::new(&args.input, &output)
        .codec(codec)
        .encoder(encoder)
        .decoder(decoder)
        .rate(rate(args.bitrate, args.max_bitrate, args.quality))
        .container(container)
        .audio_codec(args.audio.into())
        .audio_bitrate_kbps(args.audio_bitrate);
    if matches!(codec, VideoCodec::Vp8 | VideoCodec::Vp9) {
        let slow = matches!(args.preset, PresetArg::Fast | PresetArg::Medium | PresetArg::Slow);
        export = export.tuning(telecine::Tuning { preset: if slow { 5 } else { 4 }, ..Default::default() });
    }
    if let Some(height) = args.height {
        export = export.max_height(height);
    }
    match args.crop {
        Some(CropArg::Area(w, h, x, y)) => export = export.crop(x, y, w, h),
        Some(CropArg::Auto) => {
            let range = (args.start.is_some() || args.end.is_some())
                .then(|| args.start.unwrap_or_default()..args.end.unwrap_or(Duration::from_secs(1 << 40)));
            let (x, y, w, h) = telecine::detect_crop(&args.input, range)?;
            let size = telecine::media::probe(&args.input)?.video.map(|v| (v.width, v.height));
            match size {
                Some((width, height)) if (w, h) != (width & !1, height & !1) => {
                    eprintln!("black bars: keeping {w}x{h} at {x},{y} of {width}x{height} (--crop {w}:{h}:{x}:{y})")
                }
                _ => eprintln!("no black bars found"),
            }
            export = export.crop(x, y, w, h);
        }
        None => {}
    }
    if let Some(degrees) = &args.rotate {
        export = export.rotate(match degrees.as_str() {
            "90" => Rotation::Clockwise,
            "180" => Rotation::HalfTurn,
            _ => Rotation::Counterclockwise,
        });
    }
    if let Some(path) = &args.watermark {
        let corner = match args.watermark_corner {
            CornerArg::TopLeft => Corner::TopLeft,
            CornerArg::TopRight => Corner::TopRight,
            CornerArg::BottomLeft => Corner::BottomLeft,
            CornerArg::BottomRight => Corner::BottomRight,
        };
        let mut watermark = Watermark::new(Picture::open(path)?).corner(corner).opacity(args.watermark_opacity);
        if let Some(width) = args.watermark_width {
            watermark = watermark.width(width);
        }
        export = export.watermark(watermark);
    }
    if let Some(lufs) = args.loudness {
        export = export.loudness(lufs);
    }
    if let Some(db) = args.normalize {
        export = export.normalize(db);
    }
    if args.trim_silence {
        export = export.trim_silence(args.silence.silence_threshold, args.silence.min());
    }
    if args.tags.strip_metadata {
        export = export.strip_metadata();
    }
    for (key, value) in args.tags.given() {
        export = export.metadata(&key, &value);
    }
    if let Some(path) = &args.cover {
        export = export.cover(crate::picture::cover_bytes(path)?);
    }
    export = effects(export, &args);
    if args.no_subs {
        export = export.no_subtitles();
    }
    for spec in &args.add_sub {
        export = export.subtitle(added_sub(spec)?);
    }
    if args.no_chapters {
        export = export.no_chapters();
    }
    if let Some(chapters) = wanted_chapters(&args)? {
        export = export.chapters(chapters);
    }
    if telecine_playlist(&output) {
        export = export.hls_segment(Duration::from_secs_f64(args.hls_time.max(0.1)));
    }
    if args.start.is_some() || args.end.is_some() {
        export = export.range(args.start.unwrap_or_default()..args.end.unwrap_or(Duration::from_secs(1 << 40)));
    }
    let mut shown = -1;
    let audio_alone = args.no_video;
    let stats = export.run(|done| {
        let percent = (done * 100.0) as i32;
        if percent != shown {
            shown = percent;
            eprint!("\r{percent:3}%");
        }
        true
    })?;
    if audio_alone {
        let (seconds, megabytes) = (stats.duration.as_secs_f64(), stats.bytes as f64 / 1e6);
        eprintln!("\rwrote {seconds:.1} s of audio, {megabytes:.1} MB, {:.1}x speed", stats.speed);
        return Ok(());
    }
    eprintln!(
        "\rwrote {} frames, {}x{}, {:.1} s, {:.1} MB, {:.1}x speed",
        stats.frames,
        stats.width,
        stats.height,
        stats.duration.as_secs_f64(),
        stats.bytes as f64 / 1e6,
        stats.speed
    );
    Ok(())
}

/// The frame rate, speed, fades, flip, fit, colour, reverse, loop, audio and
/// track options on `export`.
fn effects(mut export: telecine::Export, args: &Args) -> telecine::Export {
    if let Some((num, den)) = args.fps {
        export = export.frame_rate(num, den);
    }
    export = export.keyframe_interval(args.keyframe_interval);
    if let Some(speed) = args.speed {
        export = export.speed(speed);
    }
    if let Some(secs) = args.fade_in {
        export = export.fade_in(Duration::from_secs_f64(secs.max(0.0)));
    }
    if let Some(secs) = args.fade_out {
        export = export.fade_out(Duration::from_secs_f64(secs.max(0.0)));
    }
    match args.flip {
        Some(FlipArg::Horizontal) => export = export.flip(telecine::Flip::Horizontal),
        Some(FlipArg::Vertical) => export = export.flip(telecine::Flip::Vertical),
        None => {}
    }
    if let Some((width, height)) = args.fit {
        let mode = match args.fit_mode {
            FitModeArg::Pad => telecine::FitMode::Pad,
            FitModeArg::Crop => telecine::FitMode::Crop,
        };
        let [r, g, b] = args.pad_color;
        export = export.fit(width, height, mode).pad_color(r, g, b);
    }
    if let Some(amount) = args.brightness {
        export = export.brightness(amount);
    }
    if let Some(factor) = args.contrast {
        export = export.contrast(factor);
    }
    if let Some(factor) = args.saturation {
        export = export.saturation(factor);
    }
    if let Some(gamma) = args.gamma {
        export = export.gamma(gamma);
    }
    if args.grayscale {
        export = export.grayscale();
    }
    if args.reverse {
        export = export.reverse();
    }
    if let Some(count) = args.loops {
        export = export.loops(count);
    }
    if let Some(gain) = args.volume {
        export = export.volume(gain);
    }
    if let Some(channels) = args.channels {
        export = export.channels(channels);
    }
    if let Some(hz) = args.sample_rate {
        export = export.sample_rate(hz);
    }
    if !args.audio_track.is_empty() {
        export = export.audio_tracks(args.audio_track.iter().map(|n| n - 1));
    }
    if args.no_audio {
        export = export.no_audio();
    }
    if args.no_video {
        export = export.no_video();
    }
    if args.mix_audio {
        export = export.mix_audio();
    }
    if let Some(path) = &args.add_audio {
        export = export.add_audio(path);
    }
    if let Some(path) = &args.replace_audio {
        export = export.replace_audio(path);
    }
    export.audio_offset(args.audio_offset)
}

#[derive(clap::Args)]
pub struct JoinArgs {
    /// The files to join, in order. Fragmented MP4 recordings and clips
    /// whose tracks match (codec, size and settings, as many audio tracks)
    /// are copied without encoding; files that differ are encoded into one.
    #[arg(required = true, num_args = 2..)]
    inputs: Vec<PathBuf>,
    /// The file to write (.mp4, .mov, .mkv, .webm or .ts).
    #[arg(long, short = 'o')]
    output: PathBuf,
    /// Writes fragmented MP4 or MOV.
    #[arg(long)]
    fragmented: bool,
    /// Copies without encoding; fails if the files differ.
    #[arg(long, conflicts_with = "encode")]
    copy: bool,
    /// Encodes again even if the files match.
    #[arg(long)]
    encode: bool,
    /// When encoding: the width of the video, the first file's by default.
    /// Each file is scaled to fit, with black bars where its shape differs.
    #[arg(long)]
    width: Option<u32>,
    /// When encoding: the height of the video, the first file's by default.
    #[arg(long)]
    height: Option<u32>,
    /// When encoding: the video codec.
    #[arg(long, value_enum, default_value = "h264")]
    codec: CodecArg,
    /// When encoding: the GPU's encoder, or x264, x265 or SVT-AV1 on the CPU
    /// when built in.
    #[arg(long, value_enum, default_value = "gpu")]
    encoder: EncoderArg,
    /// Preset of the CPU encoders.
    #[arg(long, value_enum, default_value = "veryfast")]
    preset: PresetArg,
    /// When encoding: bitrate in kbit/s, constant, or the average with
    /// --max-bitrate.
    #[arg(long, default_value_t = 20_000)]
    bitrate: u32,
    /// Ceiling in kbit/s: makes the bitrate variable.
    #[arg(long)]
    max_bitrate: Option<u32>,
    /// Constant quality from 1 (smallest) to 100 (best) instead of a bitrate.
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=100))]
    quality: Option<u8>,
    /// When encoding: the audio codec. Files without sound get silence.
    #[arg(long, value_enum, default_value = "aac")]
    audio: AudioArg,
    /// Audio bitrate in kbit/s.
    #[arg(long, default_value_t = 192)]
    audio_bitrate: u32,
    /// Video decoder for encoding.
    #[arg(long, value_enum, default_value = "auto")]
    decoder: DecoderArg,
    /// When encoding: seconds from one keyframe to the next.
    #[arg(long, default_value_t = 2.0)]
    keyframe_interval: f64,
    #[command(flatten)]
    tags: TagArgs,
}

/// The encoder `encoder` and `preset` name, and the codec it encodes.
pub(crate) fn encoder_for(
    encoder: EncoderArg,
    preset: PresetArg,
    codec: CodecArg,
) -> Result<(telecine::Encoder, VideoCodec)> {
    use telecine::Encoder;
    let _ = preset;
    let chosen = match encoder {
        EncoderArg::Gpu => Encoder::Hardware,
        #[cfg(feature = "x264")]
        EncoderArg::X264 => Encoder::X264(self::preset(preset)),
        #[cfg(feature = "x265")]
        EncoderArg::X265 => Encoder::X265(self::preset(preset)),
        #[cfg(feature = "svt-av1")]
        EncoderArg::Svt => Encoder::SvtAv1(self::preset(preset)),
        #[allow(unreachable_patterns)]
        _ => return Err("this build has no such encoder: build with the x264, x265 or svt-av1 feature".into()),
    };
    let codec = match encoder {
        EncoderArg::X264 => VideoCodec::H264,
        EncoderArg::X265 => VideoCodec::Hevc,
        EncoderArg::Svt => VideoCodec::Av1,
        EncoderArg::Gpu => codec.into(),
    };
    Ok((chosen, codec))
}

pub fn join(args: JoinArgs) -> Result<()> {
    use telecine::{Join, JoinMethod};
    let container = container_for(&args.output, args.fragmented).ok_or("the output must end in .mp4, .mov, .mkv, .webm or .ts")?;
    let (encoder, codec) = encoder_for(args.encoder, args.preset, args.codec)?;
    let method = match (args.copy, args.encode) {
        (true, _) => JoinMethod::Copy,
        (_, true) => JoinMethod::Encode,
        _ => JoinMethod::Auto,
    };
    let mut join = Join::new(&args.inputs, &args.output)
        .method(method)
        .container(container)
        .codec(codec)
        .encoder(encoder)
        .decoder(telecine::Decoder::from(args.decoder))
        .rate(rate(args.bitrate, args.max_bitrate, args.quality))
        .audio_codec(args.audio.into())
        .audio_bitrate_kbps(args.audio_bitrate)
        .keyframe_interval(args.keyframe_interval);
    if matches!(codec, VideoCodec::Vp8 | VideoCodec::Vp9) {
        let slow = matches!(args.preset, PresetArg::Fast | PresetArg::Medium | PresetArg::Slow);
        join = join.tuning(telecine::Tuning { preset: if slow { 5 } else { 4 }, ..Default::default() });
    }
    if args.width.is_some() || args.height.is_some() {
        // The other side from the first file's shape.
        let first = telecine::media::probe(&args.inputs[0])?.video.ok_or("the first file has no video")?;
        let (w, h) = (first.width.max(1) as u64, first.height.max(1) as u64);
        let (width, height) = match (args.width, args.height) {
            (Some(width), Some(height)) => (width, height),
            (Some(width), None) => (width, (width as u64 * h / w) as u32),
            (None, Some(height)) => ((height as u64 * w / h) as u32, height),
            (None, None) => unreachable!(),
        };
        join = join.size(width, height);
    }
    if args.tags.strip_metadata {
        join = join.strip_metadata();
    }
    for (key, value) in args.tags.given() {
        join = join.metadata(&key, &value);
    }
    let mut shown = -1;
    let stats = join.run(|done| {
        let percent = (done * 100.0) as i32;
        if percent != shown {
            shown = percent;
            eprint!("\r{percent:3}%");
        }
        true
    })?;
    let how = if stats.copied { "copied".to_string() } else { format!("encoded, {}x{}", stats.width, stats.height) };
    eprintln!(
        "\rwrote {} ({:.1} s, {:.1} MB, {how})",
        args.output.display(),
        stats.duration.as_secs_f64(),
        stats.bytes as f64 / 1e6
    );
    Ok(())
}

#[derive(clap::Args)]
pub struct SplitArgs {
    /// The file to cut into parts.
    input: PathBuf,
    /// Names the parts: clip.mp4 writes clip-001.mp4, clip-002.mp4 and on;
    /// the input's name by default. The extension picks the container
    /// (.mp4, .mov, .mkv, .webm or .ts).
    #[arg(long, short = 'o')]
    output: Option<PathBuf>,
    /// Starts a part every so long: seconds, or [hh:]mm:ss[.ms]. Parts start
    /// at the first keyframe at or after it.
    #[arg(long, value_parser = parse_time)]
    every: Option<Duration>,
    /// Starts parts at these times, separated by commas.
    #[arg(long, value_delimiter = ',', value_parser = parse_time)]
    at: Vec<Duration>,
    /// Keeps each part under this many megabytes, where keyframes allow.
    #[arg(long)]
    size: Option<f64>,
    /// Starts parts at the scene changes (see telecine detect).
    #[arg(long)]
    at_scenes: bool,
    /// Starts parts in the middle of each silence.
    #[arg(long)]
    at_silence: bool,
    #[command(flatten)]
    scene_level: crate::detect::SceneArgs,
    #[command(flatten)]
    silence: crate::detect::SilenceArgs,
    /// Writes fragmented MP4 or MOV.
    #[arg(long)]
    fragmented: bool,
    #[command(flatten)]
    tags: TagArgs,
}

pub fn split(args: SplitArgs) -> Result<()> {
    if args.every.is_none() && args.at.is_empty() && args.size.is_none() && !args.at_scenes && !args.at_silence {
        return Err("give --every, --at, --size, --at-scenes or --at-silence".into());
    }
    let output = args.output.clone().unwrap_or_else(|| args.input.clone());
    let container = container_for(&output, args.fragmented)
        .ok_or("the parts must end in .mp4, .mov, .mkv, .webm or .ts: give --output")?;
    let mut at = args.at.clone();
    if args.at_scenes || args.at_silence {
        let scenes = args.at_scenes.then_some(args.scene_level.scene_threshold);
        let found = crate::detect::split_points(&args.input, scenes, args.at_silence.then_some(&args.silence))?;
        eprintln!("cutting at {} points found", found.len());
        at.extend(found);
    }
    let mut split = telecine::Split::new(&args.input, &output).container(container).at(at);
    if let Some(every) = args.every {
        split = split.every(every);
    }
    if let Some(megabytes) = args.size {
        split = split.max_bytes((megabytes * 1e6) as u64);
    }
    if args.tags.strip_metadata {
        split = split.strip_metadata();
    }
    for (key, value) in args.tags.given() {
        split = split.metadata(&key, &value);
    }
    let mut shown = -1;
    let parts = split.run(|done| {
        let percent = (done * 100.0) as i32;
        if percent != shown {
            shown = percent;
            eprint!("\r{percent:3}%");
        }
        true
    })?;
    eprintln!("\r    ");
    for part in &parts {
        eprintln!(
            "wrote {} ({} to {}, {:.1} MB)",
            part.path.display(),
            crate::clock((part.start.as_nanos() / 100) as i64),
            crate::clock(((part.start + part.duration).as_nanos() / 100) as i64),
            part.bytes as f64 / 1e6
        );
    }
    Ok(())
}

#[derive(clap::Args)]
pub struct RepairArgs {
    /// A recording this library was writing when its program ended.
    file: PathBuf,
    /// What it was written as: mp4, fmp4, mov, fmov or mkv. By default the
    /// extension says, fragmented for .mp4 and .mov.
    #[arg(long)]
    container: Option<String>,
}

pub fn repair(args: RepairArgs) -> Result<()> {
    let container = match args.container.as_deref() {
        Some("mp4") => Container::Mp4,
        Some("fmp4") => Container::Mp4Fragmented,
        Some("mov") => Container::Mov,
        Some("fmov") => Container::MovFragmented,
        Some("mkv") => Container::Mkv,
        Some("webm") => Container::WebM,
        Some("ts") => Container::Ts,
        Some(other) => return Err(format!("unknown container {other}").into()),
        None => container_for(&args.file, true).ok_or("give --container: the extension doesn't say")?,
    };
    match telecine::repair(&args.file, container)? {
        Repair::Intact => eprintln!("{} was already finished", args.file.display()),
        Repair::Repaired => eprintln!("finished {}", args.file.display()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_rates_and_gains() {
        assert_eq!(parse_rate("30000/1001"), Ok((30_000, 1001)));
        assert_eq!(parse_rate("25"), Ok((25_000, 1000)));
        assert_eq!(parse_rate("23.976"), Ok((23_976, 1000)));
        assert!(parse_rate("0").is_err() && parse_rate("30/0").is_err());
        assert!((parse_volume("-6dB").unwrap() - 0.501).abs() < 1e-3);
        assert!((parse_volume("3 db").unwrap() - 1.413).abs() < 1e-3);
        assert_eq!(parse_volume("0.5"), Ok(0.5));
        assert!(parse_volume("-1").is_err());
    }

    #[test]
    fn reads_crops_sizes_and_colours() {
        assert_eq!(parse_crop("auto"), Ok(CropArg::Auto));
        assert_eq!(parse_crop("640:360:10:20"), Ok(CropArg::Area(640, 360, 10, 20)));
        assert_eq!(parse_size("1080x1920"), Ok((1080, 1920)));
        assert!(parse_size("1080").is_err() && parse_size("0x5").is_err());
        assert_eq!(parse_color("white"), Ok([255, 255, 255]));
        assert_eq!(parse_color("#FF8000"), Ok([255, 128, 0]));
        assert!(parse_color("12345").is_err());
        assert_eq!(parse_amount(-1.0, 1.0)("-0.5"), Ok(-0.5));
        assert!(parse_amount(0.0, 3.0)("4").is_err());
    }

    #[test]
    fn reads_added_subtitles_and_cuts_chapters() {
        let dir = std::env::temp_dir().join(format!("telecine-cli-subs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.srt");
        std::fs::write(&path, "1\n00:00:01,000 --> 00:00:02,000\nHi\n").unwrap();
        let track = added_sub(&format!("{}:ger:forced", path.display())).unwrap();
        assert_eq!((track.language_code(), track.is_forced(), track.is_default()), (Some("ger"), true, false));
        let track = added_sub(&path.display().to_string()).unwrap();
        assert_eq!((track.language_code(), track.len()), (None, 1));
        assert!(added_sub(&format!("{}:eng", dir.join("missing.srt").display())).is_err());
        std::fs::remove_dir_all(&dir).unwrap();

        let secs = Duration::from_secs;
        let chapter = |s: u64, title: &str| telecine::Chapter::new(secs(s), title);
        let list = [chapter(0, "A"), chapter(10, "B"), chapter(20, "C")];
        let cut = cut_chapters(&list, secs(12), Some(secs(20)));
        assert_eq!(cut, [telecine::Chapter::new(secs(0), "B")]);
        assert_eq!(cut_chapters(&list, secs(0), None), list);
    }
}
