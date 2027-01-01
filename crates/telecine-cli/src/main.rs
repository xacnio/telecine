//! The `telecine` command: reads, converts, records and plays media with the
//! telecine library.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use clap::{Parser, Subcommand};
use telecine::{AudioCodec, Container, Demuxer, SubtitleCodec, Track, TrackKind, VideoCodec};

mod convert;
mod detect;
mod picture;
#[cfg(any(windows, target_os = "linux", target_os = "macos"))]
mod play;
mod probe;
mod record;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Parser)]
#[command(name = "telecine", version, about = "Probe, convert, record and play media")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Shows a file's tracks, length and packets.
    Probe(probe::Args),
    /// Copies a file into another container or streams it, or encodes it again.
    Convert(Box<convert::Args>),
    /// Joins files one after another: copied when their tracks match, else
    /// encoded into one size.
    Join(convert::JoinArgs),
    /// Cuts a file into parts at keyframes, without encoding.
    Split(convert::SplitArgs),
    /// Finds where a file is silent, where its picture is black and where
    /// its scenes change.
    Detect(detect::Args),
    /// Finishes a recording that was cut off, such as by a crash.
    Repair(convert::RepairArgs),
    /// Records the screen and its sound.
    Record(record::Args),
    /// Lists the playback devices and microphones a recording can take.
    AudioDevices,
    /// Plays a file in a window.
    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    Play(play::Args),
    /// Saves a frame, or a sheet of frames, as a picture.
    Thumbnail(picture::ThumbnailArgs),
    /// Saves part of a video as an animated GIF or WebP.
    Gif(picture::GifArgs),
    /// Saves frames of a video as numbered pictures: every frame, or one
    /// every so long.
    Frames(picture::FramesArgs),
    /// Makes pictures into a video: a cover over a song, a slideshow, or a
    /// numbered sequence of frames.
    Slideshow(picture::SlideshowArgs),
    /// Saves a file's cover picture.
    Cover(picture::CoverArgs),
}

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Command::Probe(args) => probe::run(args),
        Command::Convert(args) => convert::run(*args),
        Command::Join(args) => convert::join(args),
        Command::Split(args) => convert::split(args),
        Command::Detect(args) => detect::run(args),
        Command::Repair(args) => convert::repair(args),
        Command::Record(args) => record::run(args),
        Command::AudioDevices => record::devices(),
        #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
        Command::Play(args) => play::run(args),
        Command::Thumbnail(args) => picture::thumbnail(args),
        Command::Gif(args) => picture::gif(args),
        Command::Frames(args) => picture::frames(args),
        Command::Slideshow(args) => picture::slideshow(args),
        Command::Cover(args) => picture::cover(args),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("telecine: {err}");
            ExitCode::FAILURE
        }
    }
}

/// 100 ns units per second, the library's time unit.
const HNS: i64 = 10_000_000;

/// `90`, `1:30`, `01:02:03.5` or `2.5s` as a duration.
/// A file opened whole, or an HLS address read as it arrives.
enum Source {
    File(BufReader<File>),
    #[cfg(feature = "hls")]
    Hls(Box<telecine::Hls>),
}

impl Read for Source {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::File(file) => file.read(buf),
            #[cfg(feature = "hls")]
            Self::Hls(hls) => hls.read(buf),
        }
    }
}

impl Seek for Source {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        match self {
            Self::File(file) => file.seek(to),
            #[cfg(feature = "hls")]
            Self::Hls(_) => Err(std::io::Error::other("a stream can't seek")),
        }
    }
}

/// Whether `input` is a web address rather than a file.
fn is_url(input: &Path) -> bool {
    input.to_str().is_some_and(|s| s.get(..7).is_some_and(|h| h.eq_ignore_ascii_case("http://")) || s.get(..8).is_some_and(|h| h.eq_ignore_ascii_case("https://")))
}

/// Opens a file, or an HLS playlist at an http(s) address with its best
/// variant at most `height` tall; whether it is a live stream.
fn open_input(input: &Path, height: Option<u32>) -> Result<(Demuxer<Source>, bool)> {
    if is_url(input) {
        #[cfg(feature = "hls")]
        {
            let mut builder = telecine::Hls::builder(input.to_string_lossy());
            if let Some(height) = height {
                builder = builder.max_height(height);
            }
            let hls = builder.open()?;
            if let Some(v) = hls.variant() {
                eprintln!("variant {}x{} {} kbit/s{}", v.width, v.height, v.bandwidth / 1000, if hls.is_live() { ", live" } else { "" });
            }
            let live = hls.is_live();
            return Ok((Demuxer::new(Source::Hls(Box::new(hls)))?, live));
        }
        #[cfg(not(feature = "hls"))]
        return Err("web addresses need the hls feature".into());
    }
    let _ = height;
    let file = File::open(input).map_err(|e| format!("{}: {e}", input.display()))?;
    Ok((Demuxer::open(Source::File(BufReader::new(file)))?, false))
}

fn parse_time(text: &str) -> std::result::Result<Duration, String> {
    let bad = || format!("not a time: {text}");
    let text = text.trim().trim_end_matches('s');
    let mut seconds = 0.0;
    for part in text.split(':') {
        let value: f64 = part.parse().map_err(|_| bad())?;
        if value.is_nan() || value < 0.0 {
            return Err(bad());
        }
        seconds = seconds * 60.0 + value;
    }
    Ok(Duration::from_secs_f64(seconds))
}

/// `WxH` as a size.
fn parse_size(text: &str) -> std::result::Result<(u32, u32), String> {
    text.split_once(['x', 'X'])
        .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
        .ok_or_else(|| format!("not a size: {text} (give WxH)"))
}

/// A time in 100 ns units as `hh:mm:ss.mmm`, negative ones with a sign.
fn clock(hns: i64) -> String {
    let sign = if hns < 0 { "-" } else { "" };
    let ms = hns.unsigned_abs() / 10_000;
    format!("{sign}{:02}:{:02}:{:02}.{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

/// The container a file name's extension asks for.
fn container_for(path: &Path, fragmented: bool) -> Option<Container> {
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    Some(match (extension.as_str(), fragmented) {
        ("mp4" | "m4v", false) => Container::Mp4,
        ("mp4" | "m4v", true) => Container::Mp4Fragmented,
        ("mov", false) => Container::Mov,
        ("mov", true) => Container::MovFragmented,
        ("mkv" | "mka", _) => Container::Mkv,
        ("webm", _) => Container::WebM,
        ("ts" | "m2ts" | "mts", _) => Container::Ts,
        // An HLS playlist: MPEG-TS segments, or fragmented MP4 ones.
        ("m3u8", false) => Container::Ts,
        ("m3u8", true) => Container::Mp4Fragmented,
        _ => return None,
    })
}

/// The codec's name; for ProRes the profile's, from the four-character
/// code the demuxer keeps as the track's config.
fn video_name(codec: VideoCodec, config: &[u8]) -> &'static str {
    const PRORES: [(&[u8], &str); 6] = [
        (b"apco", "ProRes 422 Proxy"),
        (b"apcs", "ProRes 422 LT"),
        (b"apcn", "ProRes 422"),
        (b"apch", "ProRes 422 HQ"),
        (b"ap4h", "ProRes 4444"),
        (b"ap4x", "ProRes 4444 XQ"),
    ];
    match codec {
        VideoCodec::H264 => "H.264",
        VideoCodec::Hevc => "HEVC",
        VideoCodec::Av1 => "AV1",
        VideoCodec::Vp9 => "VP9",
        VideoCodec::Vp8 => "VP8",
        VideoCodec::Mpeg2 => "MPEG-2",
        VideoCodec::ProRes => PRORES.iter().find(|(code, _)| *code == config).map_or("ProRes", |(_, name)| name),
        VideoCodec::Mjpeg => "Motion JPEG",
        _ => "video",
    }
}

fn audio_name(codec: AudioCodec) -> &'static str {
    match codec {
        AudioCodec::Aac => "AAC",
        AudioCodec::Opus => "Opus",
        AudioCodec::Mp3 => "MP3",
        AudioCodec::Flac => "FLAC",
        AudioCodec::Pcm => "PCM",
        AudioCodec::Alac => "ALAC",
        AudioCodec::Vorbis => "Vorbis",
        AudioCodec::Ac3 => "AC-3",
        AudioCodec::Eac3 => "E-AC-3",
        AudioCodec::Dts => "DTS",
        _ => "other",
    }
}

/// A track's codec, with MPEG audio's layer and MPEG-1 video told apart.
fn codec_name(track: &Track) -> &'static str {
    match track.kind {
        TrackKind::Video { .. } if track.is_mpeg1_video() == Some(true) => "MPEG-1",
        TrackKind::Video { codec, .. } => video_name(codec, &track.config),
        TrackKind::Audio { codec, .. } => match track.mpeg_audio_layer() {
            Some(1) => "MP1",
            Some(2) => "MP2",
            _ => audio_name(codec),
        },
        TrackKind::Subtitle { codec } => subtitle_name(codec),
    }
}

/// What a track carries, in a few words.
fn describe(track: &Track) -> String {
    let name = codec_name(track);
    match track.kind {
        TrackKind::Video { width, height, .. } => format!("video {name} {width}x{height}"),
        TrackKind::Audio { sample_rate, channels, .. } => format!("audio {name} {sample_rate} Hz {}", channel_name(channels)),
        TrackKind::Subtitle { .. } => format!("subtitles {name}"),
    }
}

/// `mono`, `stereo`, `5.1`, `7.1` or so many channels.
fn channel_name(channels: u16) -> String {
    match channels {
        1 => "mono".to_string(),
        2 => "stereo".to_string(),
        6 => "5.1".to_string(),
        8 => "7.1".to_string(),
        n => format!("{n} channels"),
    }
}

fn subtitle_name(codec: SubtitleCodec) -> &'static str {
    match codec {
        SubtitleCodec::Text => "SubRip",
        SubtitleCodec::Ass => "ASS",
        SubtitleCodec::WebVtt => "WebVTT",
        SubtitleCodec::MovText => "timed text",
        SubtitleCodec::Pgs => "PGS",
        SubtitleCodec::VobSub => "VobSub",
        SubtitleCodec::Dvb => "DVB",
        _ => "other",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_times() {
        assert_eq!(parse_time("90"), Ok(Duration::from_secs(90)));
        assert_eq!(parse_time("1:30"), Ok(Duration::from_secs(90)));
        assert_eq!(parse_time("01:00:02.5"), Ok(Duration::from_secs_f64(3602.5)));
        assert_eq!(parse_time("2.5s"), Ok(Duration::from_secs_f64(2.5)));
        assert!(parse_time("x").is_err());
        assert!(parse_time("-1").is_err());
        assert_eq!(clock(36_025_000_000), "01:00:02.500");
        assert_eq!(clock(-5_000_000), "-00:00:00.500");
    }

    #[test]
    fn converts_animations_both_ways() {
        let dir = std::env::temp_dir().join(format!("telecine-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let frames = (0..3u8)
            .map(|k| telecine::AnimationFrame {
                pixels: (0..8 * 6).flat_map(|i: u8| if (i + k).is_multiple_of(5) { [0; 4] } else { [i * 5, k * 80, 200, 255] }).collect(),
                duration: Duration::from_millis(50 + 10 * k as u64),
            })
            .collect();
        let animation = telecine::Animation { width: 8, height: 6, frames, loops: 0 };
        let (gif, webp, back) = (dir.join("a.gif"), dir.join("b.webp"), dir.join("c.gif"));
        animation.save(&gif).unwrap();
        for (from, to) in [(&gif, &webp), (&webp, &back)] {
            let cli = Cli::try_parse_from(["telecine", "convert", from.to_str().unwrap(), to.to_str().unwrap(), "--quality", "100"]).unwrap();
            let Command::Convert(args) = cli.command else { unreachable!() };
            convert::run(*args).unwrap();
        }
        assert_eq!(telecine::Animation::open(&webp).unwrap(), animation);
        assert_eq!(telecine::Animation::open(&back).unwrap(), animation);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn run(args: &[&str]) -> Result<()> {
        let words = std::iter::once("telecine").chain(args.iter().copied());
        let cli = Cli::try_parse_from(words).map_err(|e| e.to_string())?;
        match cli.command {
            Command::Convert(args) => convert::run(*args),
            Command::Frames(args) => picture::frames(args),
            Command::Cover(args) => picture::cover(args),
            Command::Slideshow(args) => picture::slideshow(args),
            _ => unreachable!(),
        }
    }

    #[test]
    fn saves_frames_and_covers() {
        let dir = std::env::temp_dir().join(format!("telecine-cli-frames-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = |name: &str| dir.join(name).to_str().unwrap().to_string();
        let video = concat!(env!("CARGO_MANIFEST_DIR"), "/../../src/media/testdata/dts.vob");
        // One a fifth of a second into a directory, and every frame by a pattern.
        run(&["frames", video, &path("every"), "--every", "0.2", "--format", "jpg"]).unwrap();
        let names = |sub: &str| {
            let entries = std::fs::read_dir(dir.join(sub)).unwrap();
            let mut names: Vec<String> = entries.map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
            names.sort();
            names
        };
        assert_eq!(names("every"), ["frame-00001.jpg", "frame-00002.jpg", "frame-00003.jpg"]);
        run(&["frames", video, &path("all/%03d.png"), "-s", "0.2", "--height", "32"]).unwrap();
        assert_eq!(names("all").len(), 10);
        assert_eq!(telecine::Picture::open(&dir.join("all/001.png")).unwrap().width, 48);

        // A cover into an MP3, then out of it as it went in.
        let art = path("all/001.png");
        run(&["convert", video, &path("sound.mp3"), "--cover", &art]).unwrap();
        run(&["cover", &path("sound.mp3"), &path("back.png")]).unwrap();
        assert_eq!(std::fs::read(dir.join("back.png")).unwrap(), std::fs::read(&art).unwrap());
        run(&["convert", &path("sound.mp3"), &path("bare.mp3"), "--strip-metadata"]).unwrap();
        assert!(run(&["cover", &path("bare.mp3"), &path("none.png")]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
