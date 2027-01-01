//! `telecine detect`: where a file is silent, black or cuts to a new scene.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use telecine::{Detect, Detection};

use crate::convert::DecoderArg;
use crate::{clock, parse_time, Result};

#[derive(clap::Args)]
pub struct Args {
    /// The file to look through.
    input: PathBuf,
    /// Finds silence. With none of --silence, --black and --scenes, all
    /// three are looked for, as far as the file has sound and picture.
    #[arg(long)]
    silence: bool,
    /// Finds black pictures.
    #[arg(long)]
    black: bool,
    /// Finds scene changes.
    #[arg(long)]
    scenes: bool,
    #[command(flatten)]
    silence_levels: SilenceArgs,
    /// Pixels darker than this, 0 (black) to 1 (white), count as dark; a
    /// picture is black when 98% of its pixels, and their mean, are.
    #[arg(long, default_value_t = 0.1)]
    black_threshold: f64,
    /// The shortest black stretch found, in seconds.
    #[arg(long, default_value_t = 0.5)]
    black_min: f64,
    #[command(flatten)]
    scene_level: SceneArgs,
    /// Audio tracks to listen to, from 1, such as 2 or 1,3; silence is where
    /// all of them are silent. All by default.
    #[arg(long, value_delimiter = ',', value_parser = crate::convert::parse_track)]
    audio_track: Vec<usize>,
    /// Starts here: seconds, or [hh:]mm:ss[.ms].
    #[arg(long, short = 's', value_parser = parse_time)]
    start: Option<Duration>,
    /// Ends here.
    #[arg(long, short = 'e', value_parser = parse_time)]
    end: Option<Duration>,
    /// Video decoder.
    #[arg(long, value_enum, default_value = "auto")]
    decoder: DecoderArg,
    /// Writes JSON instead of text.
    #[arg(long)]
    json: bool,
}

/// What counts as silence.
#[derive(clap::Args)]
pub(crate) struct SilenceArgs {
    /// Sound at or under this level, in dBFS such as -50 or -50dB, is
    /// silence.
    #[arg(long, default_value = "-50", value_parser = parse_db, allow_hyphen_values = true)]
    pub silence_threshold: f64,
    /// The shortest silence found, in seconds.
    #[arg(long, default_value_t = 0.5)]
    pub silence_min: f64,
}

impl SilenceArgs {
    pub(crate) fn min(&self) -> Duration {
        Duration::from_secs_f64(self.silence_min.max(0.0))
    }
}

/// What counts as a scene change.
#[derive(clap::Args)]
pub(crate) struct SceneArgs {
    /// How much the picture has to change at a cut, 0 to 100.
    #[arg(long, default_value_t = 10.0)]
    pub scene_threshold: f64,
}

/// Decibels, with dB after them or not.
pub(crate) fn parse_db(text: &str) -> std::result::Result<f64, String> {
    let lower = text.trim().to_ascii_lowercase();
    let number = lower.strip_suffix("db").unwrap_or(&lower).trim();
    let db: f64 = number.parse().map_err(|_| format!("not decibels: {text}"))?;
    if db.is_finite() { Ok(db) } else { Err(format!("not decibels: {text}")) }
}

pub fn run(args: Args) -> Result<()> {
    let mut wanted = (args.silence, args.black, args.scenes);
    if wanted == (false, false, false) {
        let info = telecine::media::probe(&args.input)?;
        let picture = info.video.is_some();
        wanted = (!info.audio.is_empty(), picture, picture);
    }
    let mut detect = Detect::new(&args.input).decoder(args.decoder.into());
    if wanted.0 {
        detect = detect.silence(args.silence_levels.silence_threshold, args.silence_levels.min());
    }
    if wanted.1 {
        detect = detect.black(args.black_threshold, Duration::from_secs_f64(args.black_min.max(0.0)));
    }
    if wanted.2 {
        detect = detect.scenes(args.scene_level.scene_threshold);
    }
    if !args.audio_track.is_empty() {
        detect = detect.audio_tracks(args.audio_track.iter().map(|n| n - 1));
    }
    if args.start.is_some() || args.end.is_some() {
        detect = detect.range(args.start.unwrap_or_default()..args.end.unwrap_or(Duration::from_secs(1 << 40)));
    }
    let found = with_progress(|progress| detect.run(progress))?;
    let mut out = std::io::stdout().lock();
    if args.json {
        writeln!(out, "{}", json(&found))?;
    } else {
        for line in lines(&found) {
            writeln!(out, "{line}")?;
        }
    }
    Ok(())
}

/// Runs `work`, showing its progress on stderr.
pub(crate) fn with_progress<T>(
    work: impl FnOnce(&mut (dyn FnMut(f64) -> bool + Send)) -> telecine::Result<T>,
) -> Result<T> {
    let mut shown = -1;
    let result = work(&mut |done| {
        let percent = (done * 100.0) as i32;
        if percent != shown {
            shown = percent;
            eprint!("\r{percent:3}%");
        }
        true
    });
    eprint!("\r    \r");
    Ok(result?)
}

fn seconds(time: Duration) -> String {
    format!("{:.3}", time.as_secs_f64())
}

/// What was found as lines of text, in order of time.
fn lines(found: &Detection) -> Vec<String> {
    let hns = |time: Duration| (time.as_nanos() / 100) as i64;
    let range = |kind: &str, r: &std::ops::Range<Duration>| {
        let length = seconds(r.end.saturating_sub(r.start));
        (r.start, format!("{kind:<8} {} to {}  ({length} s)", clock(hns(r.start)), clock(hns(r.end))))
    };
    let mut lines: Vec<(Duration, String)> = Vec::new();
    lines.extend(found.silence.iter().map(|r| range("silence", r)));
    lines.extend(found.black.iter().map(|r| range("black", r)));
    lines.extend(found.scenes.iter().map(|s| (s.at, format!("scene    {}  score {:.1}", clock(hns(s.at)), s.score))));
    lines.sort_by_key(|(at, _)| *at);
    lines.into_iter().map(|(_, line)| line).collect()
}

/// What was found as JSON, times in seconds.
fn json(found: &Detection) -> String {
    let ranges = |list: &[std::ops::Range<Duration>]| {
        let items: Vec<String> = list
            .iter()
            .map(|r| {
                let length = seconds(r.end.saturating_sub(r.start));
                format!("{{\"start\":{},\"end\":{},\"duration\":{length}}}", seconds(r.start), seconds(r.end))
            })
            .collect();
        format!("[{}]", items.join(","))
    };
    let scenes: Vec<String> =
        found.scenes.iter().map(|s| format!("{{\"time\":{},\"score\":{:.2}}}", seconds(s.at), s.score)).collect();
    format!(
        "{{\"silence\":{},\"black\":{},\"scenes\":[{}]}}",
        ranges(&found.silence),
        ranges(&found.black),
        scenes.join(",")
    )
}

/// Where `split --at-scenes` and `--at-silence` cut `input`: at each scene
/// change, and in the middle of each silence inside the file.
pub(crate) fn split_points(input: &Path, scenes: Option<f64>, silence: Option<&SilenceArgs>) -> Result<Vec<Duration>> {
    let mut detect = Detect::new(input);
    if let Some(threshold) = scenes {
        detect = detect.scenes(threshold);
    }
    if let Some(levels) = silence {
        detect = detect.silence(levels.silence_threshold, levels.min());
    }
    let length = telecine::media::probe(input)?.duration;
    let found = with_progress(|progress| detect.run(progress))?;
    let middles = found
        .silence
        .iter()
        .filter(|r| r.start > Duration::ZERO && r.end < length)
        .map(|r| r.start + (r.end - r.start) / 2);
    let mut points: Vec<Duration> = found.scenes.iter().map(|s| s.at).chain(middles).collect();
    points.sort();
    Ok(points)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_what_was_found() {
        let ms = Duration::from_millis;
        let mut found = Detection::default();
        found.silence.push(ms(0)..ms(700));
        found.black.push(ms(2000)..ms(3000));
        found.scenes.push(telecine::SceneChange { at: ms(3000), score: 41.25 });
        assert_eq!(
            lines(&found),
            [
                "silence  00:00:00.000 to 00:00:00.700  (0.700 s)",
                "black    00:00:02.000 to 00:00:03.000  (1.000 s)",
                "scene    00:00:03.000  score 41.2",
            ]
        );
        assert_eq!(
            json(&found),
            "{\"silence\":[{\"start\":0.000,\"end\":0.700,\"duration\":0.700}],\
             \"black\":[{\"start\":2.000,\"end\":3.000,\"duration\":1.000}],\
             \"scenes\":[{\"time\":3.000,\"score\":41.25}]}"
        );
        assert_eq!(parse_db("-50dB"), Ok(-50.0));
        assert_eq!(parse_db(" -3.5 "), Ok(-3.5));
        assert!(parse_db("loud").is_err());
    }
}
