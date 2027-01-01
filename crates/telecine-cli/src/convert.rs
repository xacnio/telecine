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
    /// copied as it arrives, or a picture to save in another format.
    input: PathBuf,
    /// For HLS: the best variant at most this tall.
    #[arg(long)]
    hls_height: Option<u32>,
    /// The file to write (.mp4, .mov, .mkv, .webm or .ts), the sound alone (.wav,
    /// .flac, .aac or .mp3), an rtmp:// or rtmps:// address to stream to, or
    /// for a picture: .jpg, .png, .webp, .avif, .heic, .bmp, .tif, .gif or .jxr.
    /// Animated GIF, WebP and PNG (APNG) convert to each other, keeping frame
    /// times and loop count.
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
    /// Keeps only this part of the picture: width:height:x:y in pixels.
    #[arg(long, value_parser = parse_crop)]
    crop: Option<(u32, u32, u32, u32)>,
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
    /// For a .wav, .flac, .aac or .mp3 output: which audio track to save, from 1.
    #[arg(long, default_value_t = 1)]
    audio_track: usize,
    #[command(flatten)]
    tags: TagArgs,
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
    /// Leaves out the source's tags; --title and --metadata still go in.
    #[arg(long)]
    strip_metadata: bool,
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
enum CornerArg {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

fn parse_crop(text: &str) -> std::result::Result<(u32, u32, u32, u32), String> {
    let parts: Vec<u32> = text.split(':').map(|p| p.trim().parse::<u32>()).collect::<std::result::Result<_, _>>().map_err(|e| e.to_string())?;
    match parts[..] {
        [w, h] => Ok((w, h, 0, 0)),
        [w, h, x, y] => Ok((w, h, x, y)),
        _ => Err("give width:height:x:y".into()),
    }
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
enum DecoderArg {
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
        let stats = telecine::save_audio(&args.input, args.audio_track.max(1) - 1, &args.output)?;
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
    if args.copy || stream || crate::is_url(&args.input) {
        let filters = args.crop.is_some() || args.rotate.is_some() || args.watermark.is_some() || args.loudness.is_some();
        if filters {
            return Err("--crop, --rotate, --watermark and --loudness need encoding: leave out --copy".into());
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
    if let Some((w, h, x, y)) = args.crop {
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
    let mut picture = telecine::Picture::open(&args.input)?;
    if let Some((w, h, x, y)) = args.crop {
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

/// Packets as they are into the new container or the stream.
fn copy(args: Args, stream: bool) -> Result<()> {
    let (mut demuxer, _) = crate::open_input(&args.input, args.hls_height)?;
    let tracks = demuxer.tracks().to_vec();
    let video = tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. }));
    let video = video.ok_or("copying needs a video track")?.clone();
    let mut audio = Vec::new();
    for track in tracks.iter().filter(|t| matches!(t.kind, TrackKind::Audio { .. })) {
        match track.kind {
            TrackKind::Audio { sample_rate, .. } if sample_rate > 0 => audio.push(track.clone()),
            _ => eprintln!("leaving out track {} ({}): its format isn't known", track.id, describe(track)),
        }
    }
    let fps = if crate::is_url(&args.input) { None } else { demuxer_fps(&args.input) }.unwrap_or(60);
    let mut builder = PacketRecorder::builder(&video, audio).fps(fps);
    for (key, value) in args.tags.over(demuxer.metadata()) {
        builder = builder.metadata(&key, &value);
    }
    let mut edits = false;
    if stream {
        builder = builder.stream(&args.output);
    } else {
        let path = PathBuf::from(&args.output);
        let container = container_for(&path, args.fragmented).ok_or("the output must end in .mp4, .mov, .mkv, .webm or .ts")?;
        builder = builder.file(&path).container(container);
        edits = matches!(container, Container::Mp4 | Container::Mov);
    }
    let start = args.start.map(|d| (d.as_nanos() / 100) as i64);
    let end = args.end.map(|d| (d.as_nanos() / 100) as i64);
    // Times count from the first packet, as players show them.
    let mut origin = None;
    // Files that can seek go to the keyframe before the start, and regular MP4
    // and MOV outputs hide what comes before the start with an edit list.
    // Files that can't seek start at the first keyframe after it.
    let mut started = start.is_none();
    if let Some(start) = start {
        match demuxer.seek(start) {
            Ok(key) => {
                (origin, started) = (Some(0), true);
                if edits {
                    builder = builder.trim(start - key);
                }
            }
            Err(telecine::Error::Unsupported(_)) => {}
            Err(e) => return Err(e.into()),
        }
    }
    let mut recorder = builder.start()?;
    // A stream from the web comes in real time already.
    let realtime = (args.realtime || stream) && !crate::is_url(&args.input);
    let began = Instant::now();
    let mut paced: Option<i64> = None;
    let mut written = 0u64;
    let mut last_report = Instant::now();
    while let Some(packet) = demuxer.read()? {
        let origin = *origin.get_or_insert(packet.pts);
        let at = packet.pts - origin;
        if !started {
            if packet.track == video.id && packet.keyframe && start.is_some_and(|s| at >= s) {
                started = true;
            } else {
                continue;
            }
        }
        if end.is_some_and(|e| at >= e) && packet.track == video.id {
            break;
        }
        if realtime {
            let first = *paced.get_or_insert(packet.pts);
            let due = Duration::from_nanos(((packet.pts - first).max(0) * 100) as u64);
            if let Some(wait) = due.checked_sub(began.elapsed()) {
                std::thread::sleep(wait);
            }
        }
        recorder.write(&packet)?;
        written += 1;
        if last_report.elapsed() > Duration::from_secs(1) {
            last_report = Instant::now();
            eprint!("\r{} packets, {}", written, crate::clock(at));
        }
    }
    recorder.finish()?;
    eprintln!("\rwrote {written} packets in {:.1} s", began.elapsed().as_secs_f64());
    Ok(())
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
    let container = container_for(&output, args.fragmented).ok_or("the output must end in .mp4, .mov, .mkv, .webm or .ts")?;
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
    if let Some((w, h, x, y)) = args.crop {
        export = export.crop(x, y, w, h);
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
    if args.tags.strip_metadata {
        export = export.strip_metadata();
    }
    for (key, value) in args.tags.given() {
        export = export.metadata(&key, &value);
    }
    if args.start.is_some() || args.end.is_some() {
        export = export.range(args.start.unwrap_or_default()..args.end.unwrap_or(Duration::from_secs(1 << 40)));
    }
    let mut shown = -1;
    let stats = export.run(|done| {
        let percent = (done * 100.0) as i32;
        if percent != shown {
            shown = percent;
            eprint!("\r{percent:3}%");
        }
        true
    })?;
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
    #[command(flatten)]
    tags: TagArgs,
}

/// The encoder `encoder` and `preset` name, and the codec it encodes.
fn encoder_for(encoder: EncoderArg, preset: PresetArg, codec: CodecArg) -> Result<(telecine::Encoder, VideoCodec)> {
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
        .audio_bitrate_kbps(args.audio_bitrate);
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
    /// Writes fragmented MP4 or MOV.
    #[arg(long)]
    fragmented: bool,
    #[command(flatten)]
    tags: TagArgs,
}

pub fn split(args: SplitArgs) -> Result<()> {
    if args.every.is_none() && args.at.is_empty() && args.size.is_none() {
        return Err("give --every, --at or --size".into());
    }
    let output = args.output.clone().unwrap_or_else(|| args.input.clone());
    let container = container_for(&output, args.fragmented)
        .ok_or("the parts must end in .mp4, .mov, .mkv, .webm or .ts: give --output")?;
    let mut split = telecine::Split::new(&args.input, &output).container(container).at(args.at.iter().copied());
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
