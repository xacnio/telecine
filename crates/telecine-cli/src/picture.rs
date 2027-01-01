//! Pictures from a video: one frame, a contact sheet, numbered frames, or an
//! animated GIF or WebP; and pictures made into a video.

use std::path::PathBuf;
use std::time::Duration;

use crate::convert::{encoder_for, parse_rate, AudioArg, CodecArg, EncoderArg, PresetArg, TagArgs};
use crate::{container_for, parse_time, Result};

#[derive(clap::Args)]
pub struct ThumbnailArgs {
    /// The video.
    input: PathBuf,
    /// The picture to write: .jpg, .png or .bmp.
    output: PathBuf,
    /// The frame shown at this time: seconds, or [hh:]mm:ss[.ms].
    #[arg(long, short = 't', value_parser = parse_time, default_value = "0")]
    at: Duration,
    /// Width in pixels, keeping the aspect ratio.
    #[arg(long, default_value_t = 640)]
    width: u32,
    /// A sheet of frames from evenly through the video instead, as
    /// columns x rows, such as 4x4.
    #[arg(long, value_parser = parse_grid)]
    sheet: Option<(u32, u32)>,
}

#[derive(clap::Args)]
pub struct GifArgs {
    /// The video.
    input: PathBuf,
    /// The animation to write: .gif, or .webp for an animated WebP.
    output: PathBuf,
    /// Starts here.
    #[arg(long, short = 's', value_parser = parse_time)]
    start: Option<Duration>,
    /// Ends here.
    #[arg(long, short = 'e', value_parser = parse_time)]
    end: Option<Duration>,
    /// Width in pixels, keeping the aspect ratio.
    #[arg(long, default_value_t = 480)]
    width: u32,
    /// Frames a second, at most 50.
    #[arg(long, default_value_t = 15)]
    fps: u32,
}

#[derive(clap::Args)]
pub struct CoverArgs {
    /// The file whose cover picture to save: MP4, MOV, M4A, Matroska, MP3
    /// or FLAC.
    input: PathBuf,
    /// The picture to write: the cover as it is for the format it is in
    /// (.jpg for JPEG, .png for PNG), else converted.
    output: PathBuf,
}

#[derive(clap::Args)]
pub struct FramesArgs {
    /// The video.
    input: PathBuf,
    /// Where the pictures go: a name with %d or %04d for the number, such
    /// as out/frame-%04d.png, or a directory, where they are named
    /// frame-00001 and on in the --format.
    output: PathBuf,
    /// The pictures' format in a directory.
    #[arg(long, value_enum, default_value = "png")]
    format: FormatArg,
    /// One picture every so long: seconds, or [hh:]mm:ss[.ms]. Every frame
    /// without this or --fps.
    #[arg(long, value_parser = parse_time, conflicts_with = "fps")]
    every: Option<Duration>,
    /// Pictures a second, such as 1 or 0.5.
    #[arg(long)]
    fps: Option<f64>,
    /// Starts here.
    #[arg(long, short = 's', value_parser = parse_time)]
    start: Option<Duration>,
    /// Ends here.
    #[arg(long, short = 'e', value_parser = parse_time)]
    end: Option<Duration>,
    /// Width in pixels; keeping the aspect ratio without --height.
    #[arg(long)]
    width: Option<u32>,
    /// Height in pixels; keeping the aspect ratio without --width.
    #[arg(long)]
    height: Option<u32>,
    /// Quality of JPEG and WebP pictures, 1 to 100.
    #[arg(long, default_value_t = 90, value_parser = clap::value_parser!(u8).range(1..=100))]
    quality: u8,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum FormatArg {
    Png,
    Jpg,
    Webp,
    Bmp,
}

#[derive(clap::Args)]
pub struct SlideshowArgs {
    /// The pictures, in order, or one name with %d or %04d in it for a
    /// numbered sequence, such as frames/%04d.png.
    #[arg(required = true)]
    pictures: Vec<PathBuf>,
    /// The file to write (.mp4, .mov, .mkv, .webm or .ts).
    #[arg(long, short = 'o')]
    output: PathBuf,
    /// A sound to play under them, such as a song: the video lasts as long.
    /// Copied when the output carries it, else encoded.
    #[arg(long)]
    sound: Option<PathBuf>,
    /// How long each picture shows: seconds, or [hh:]mm:ss[.ms]. By default
    /// a numbered sequence is one frame each at --fps; other pictures share
    /// the sound's length, or show 5 seconds each without one.
    #[arg(long, value_parser = parse_time)]
    duration: Option<Duration>,
    /// Frame rate, such as 25 or 30000/1001: 25 for a sequence, else 1
    /// (10 when --duration isn't whole seconds).
    #[arg(long, value_parser = parse_rate)]
    fps: Option<(u32, u32)>,
    /// Width of the video; the first picture's by default (at most 1080
    /// pixels tall). Each picture fits with black bars.
    #[arg(long)]
    width: Option<u32>,
    /// Height of the video.
    #[arg(long)]
    height: Option<u32>,
    /// Video codec.
    #[arg(long, value_enum, default_value = "h264")]
    codec: CodecArg,
    /// The GPU's encoder, or x264, x265 or SVT-AV1 on the CPU when built in.
    #[arg(long, value_enum, default_value = "gpu")]
    encoder: EncoderArg,
    /// Preset of the CPU encoders.
    #[arg(long, value_enum, default_value = "veryfast")]
    preset: PresetArg,
    /// Bitrate in kbit/s instead of a quality: constant, or the average with
    /// --max-bitrate.
    #[arg(long, conflicts_with = "quality")]
    bitrate: Option<u32>,
    /// Ceiling in kbit/s: makes the bitrate variable.
    #[arg(long, requires = "bitrate")]
    max_bitrate: Option<u32>,
    /// Constant quality from 1 (smallest) to 100 (best).
    #[arg(long, default_value_t = 70, value_parser = clap::value_parser!(u8).range(1..=100))]
    quality: u8,
    /// Encodes the sound in this codec; by default it is copied where the
    /// output carries it, else encoded as AAC (Opus for WebM).
    #[arg(long, value_enum)]
    audio: Option<AudioArg>,
    /// Audio bitrate in kbit/s, when encoding it.
    #[arg(long, default_value_t = 192)]
    audio_bitrate: u32,
    /// Seconds from one keyframe to the next.
    #[arg(long, default_value_t = 2.0)]
    keyframe_interval: f64,
    /// Puts this picture in the output as its cover; the sound's cover is
    /// kept otherwise.
    #[arg(long)]
    cover: Option<PathBuf>,
    #[command(flatten)]
    tags: TagArgs,
}

fn parse_grid(text: &str) -> std::result::Result<(u32, u32), String> {
    let (columns, rows) = text.split_once(['x', 'X']).ok_or("give columns x rows, such as 4x4")?;
    let number = |t: &str| t.trim().parse::<u32>().ok().filter(|&n| (1..=32).contains(&n)).ok_or("1 to 32 a side");
    Ok((number(columns)?, number(rows)?))
}

pub fn thumbnail(args: ThumbnailArgs) -> Result<()> {
    match args.sheet {
        Some((columns, rows)) => telecine::media::thumbnail_sheet(&args.input, columns, rows, args.width, &args.output)?,
        None => telecine::media::thumbnail(&args.input, args.at, args.width, &args.output)?,
    }
    eprintln!("wrote {}", args.output.display());
    Ok(())
}

pub fn gif(args: GifArgs) -> Result<()> {
    let range = (args.start.is_some() || args.end.is_some())
        .then(|| args.start.unwrap_or_default()..args.end.unwrap_or(Duration::from_secs(1 << 40)));
    telecine::media::animation(&args.input, range, args.width, args.fps, &args.output)?;
    let bytes = std::fs::metadata(&args.output).map(|m| m.len()).unwrap_or(0);
    eprintln!("wrote {}, {:.1} MB", args.output.display(), bytes as f64 / 1e6);
    Ok(())
}

pub fn frames(args: FramesArgs) -> Result<()> {
    let pattern = if args.output.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains('%')) {
        args.output.clone()
    } else {
        let extension = match args.format {
            FormatArg::Png => "png",
            FormatArg::Jpg => "jpg",
            FormatArg::Webp => "webp",
            FormatArg::Bmp => "bmp",
        };
        args.output.join(format!("frame-%05d.{extension}"))
    };
    let mut frames = telecine::media::Frames::new(&args.input, &pattern).quality(args.quality);
    if let Some(every) = args.every {
        frames = frames.every(every);
    }
    if let Some(fps) = args.fps {
        frames = frames.fps(fps);
    }
    if args.start.is_some() || args.end.is_some() {
        frames = frames.range(args.start.unwrap_or_default()..args.end.unwrap_or(Duration::from_secs(1 << 40)));
    }
    if let Some(width) = args.width {
        frames = frames.width(width);
    }
    if let Some(height) = args.height {
        frames = frames.height(height);
    }
    let mut shown = -1;
    let stats = frames.run(|done| {
        let percent = (done * 100.0) as i32;
        if percent != shown {
            shown = percent;
            eprint!("\r{percent:3}%");
        }
        true
    })?;
    let last = stats.last.map(|p| p.display().to_string()).unwrap_or_default();
    eprintln!("\rwrote {} pictures, {}x{}, the last {last}", stats.frames, stats.width, stats.height);
    Ok(())
}

pub fn slideshow(args: SlideshowArgs) -> Result<()> {
    let numbered = matches!(&args.pictures[..],
        [one] if one.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains('%')));
    let mut show = match numbered {
        true => telecine::Slideshow::numbered(&args.pictures[0], &args.output)?,
        false => telecine::Slideshow::new(&args.pictures, &args.output),
    };
    let container = container_for(&args.output, false).ok_or("the output must end in .mp4, .mov, .mkv, .webm or .ts")?;
    show = show.container(container);
    if let Some(sound) = &args.sound {
        show = show.sound(sound);
    }
    let (num, den) = args.fps.unwrap_or((25, 1));
    match (args.duration, numbered) {
        (Some(each), _) => show = show.duration(each),
        // One frame each, with a sound too.
        (None, true) => show = show.duration(Duration::from_secs_f64(den as f64 / num as f64)).frame_rate(num, den),
        (None, false) if args.sound.is_none() => show = show.duration(Duration::from_secs(5)),
        (None, false) => {}
    }
    if let Some((num, den)) = args.fps {
        show = show.frame_rate(num, den);
    }
    if args.width.is_some() || args.height.is_some() {
        let picture = telecine::Picture::open(&show.pictures()[0])?;
        let (w, h) = (picture.width.max(1) as u64, picture.height.max(1) as u64);
        let (width, height) = match (args.width, args.height) {
            (Some(width), Some(height)) => (width, height),
            (Some(width), None) => (width, (width as u64 * h / w) as u32),
            (None, Some(height)) => ((height as u64 * w / h) as u32, height),
            (None, None) => unreachable!(),
        };
        show = show.size(width, height);
    }
    let (encoder, codec) = encoder_for(args.encoder, args.preset, args.codec)?;
    let rate = match args.bitrate {
        Some(bitrate) => crate::convert::rate(bitrate, args.max_bitrate, None),
        None => telecine::RateControl::Quality(args.quality),
    };
    show = show.codec(codec).encoder(encoder).rate(rate).keyframe_interval(args.keyframe_interval);
    show = show.audio_bitrate_kbps(args.audio_bitrate);
    if let Some(audio) = args.audio {
        show = show.audio_codec(audio.into());
    }
    if args.tags.strip_metadata {
        show = show.strip_metadata();
    }
    for (key, value) in args.tags.given() {
        show = show.metadata(&key, &value);
    }
    if let Some(path) = &args.cover {
        show = show.cover(cover_bytes(path)?);
    }
    let mut shown = -1;
    let stats = show.run(|done| {
        let percent = (done * 100.0) as i32;
        if percent != shown {
            shown = percent;
            eprint!("\r{percent:3}%");
        }
        true
    })?;
    eprintln!(
        "\rwrote {} frames, {}x{}, {:.1} s, {:.1} MB",
        stats.frames,
        stats.width,
        stats.height,
        stats.duration.as_secs_f64(),
        stats.bytes as f64 / 1e6
    );
    Ok(())
}

/// `JPEG`, `PNG` or what else a picture's first bytes say.
pub(crate) fn cover_kind(data: &[u8]) -> &'static str {
    if data.starts_with(&[0xff, 0xd8]) {
        "JPEG"
    } else if data.starts_with(b"\x89PNG") {
        "PNG"
    } else if data.starts_with(b"BM") {
        "BMP"
    } else if data.starts_with(b"GIF8") {
        "GIF"
    } else if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
        "WebP"
    } else {
        "picture"
    }
}

/// A picture file's bytes to embed as a cover: JPEG and PNG as they are,
/// other pictures as JPEG.
pub(crate) fn cover_bytes(path: &std::path::Path) -> Result<Vec<u8>> {
    let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if matches!(cover_kind(&data), "JPEG" | "PNG") {
        return Ok(data);
    }
    let picture = telecine::Picture::open(path)?;
    let temp = std::env::temp_dir().join(format!("telecine-cover-{}.jpg", std::process::id()));
    picture.save_with_quality(&temp, 92)?;
    let data = std::fs::read(&temp);
    let _ = std::fs::remove_file(&temp);
    Ok(data?)
}

pub fn cover(args: CoverArgs) -> Result<()> {
    let data = telecine::media::cover(&args.input)?.ok_or("the file has no cover picture")?;
    let kind = cover_kind(&data);
    let extension = args.output.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let same = match kind {
        "JPEG" => matches!(extension.as_str(), "jpg" | "jpeg" | "jpe" | "jfif"),
        "PNG" => extension == "png",
        _ => false,
    };
    if same {
        std::fs::write(&args.output, &data)?;
    } else {
        // Through a file of its own format, which the picture reader takes.
        let own = match kind {
            "PNG" => "png",
            "BMP" => "bmp",
            "GIF" => "gif",
            "WebP" => "webp",
            _ => "jpg",
        };
        let temp = std::env::temp_dir().join(format!("telecine-cover-{}.{own}", std::process::id()));
        std::fs::write(&temp, &data)?;
        let picture = telecine::Picture::open(&temp);
        let _ = std::fs::remove_file(&temp);
        picture?.save(&args.output)?;
    }
    eprintln!("wrote {} ({kind} cover, {:.1} KB)", args.output.display(), data.len() as f64 / 1024.0);
    Ok(())
}
