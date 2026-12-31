//! Pictures from a video: one frame, a contact sheet, or an animated GIF or WebP.

use std::path::PathBuf;
use std::time::Duration;

use crate::{parse_time, Result};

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
