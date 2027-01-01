//! `telecine probe`: what a file holds, as ffprobe shows it.

use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use telecine::{Packet, Track, TrackKind};

use crate::{clock, describe, Result, HNS};

#[derive(clap::Args)]
pub struct Args {
    /// The file to read: MP4, MOV, MPEG-TS, MPEG-PS, Matroska, WebM, AVI, FLV,
    /// MP3 or AAC, or an HLS playlist's http(s) address.
    input: PathBuf,
    /// Reads this much of the media at most; a live stream stops after 10 s
    /// unless this says.
    #[arg(long, short = 't', value_parser = crate::parse_time)]
    duration: Option<std::time::Duration>,
    /// For HLS: the best variant at most this tall.
    #[arg(long)]
    hls_height: Option<u32>,
    /// Lists every packet too.
    #[arg(long)]
    packets: bool,
    /// Writes JSON instead of text.
    #[arg(long)]
    json: bool,
}

#[derive(Default)]
struct Totals {
    packets: u64,
    keyframes: u64,
    bytes: u64,
    first: Option<i64>,
    end: i64,
    times: Vec<i64>,
    discontinuities: u64,
}

impl Totals {
    fn add(&mut self, packet: &Packet) {
        self.packets += 1;
        self.keyframes += packet.keyframe as u64;
        self.bytes += packet.data.len() as u64;
        self.first = Some(self.first.map_or(packet.pts, |f| f.min(packet.pts)));
        self.end = self.end.max(packet.pts + packet.duration.max(0));
        self.times.push(packet.pts);
        self.discontinuities += packet.discontinuity as u64;
    }

    /// Frames per second from the usual gap between pictures.
    fn rate(&self) -> Option<f64> {
        let mut times = self.times.clone();
        times.sort_unstable();
        let mut gaps: Vec<i64> = times.windows(2).map(|w| w[1] - w[0]).filter(|&g| g > 0).collect();
        gaps.sort_unstable();
        gaps.get(gaps.len() / 2).map(|&g| HNS as f64 / g as f64)
    }

    fn span(&self) -> i64 {
        self.first.map_or(0, |f| self.end - f)
    }

    fn kbps(&self) -> Option<f64> {
        let span = self.span();
        (span > 0).then_some(self.bytes as f64 * 8.0 / (span as f64 / HNS as f64) / 1000.0)
    }
}

fn json_string(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn seconds(hns: i64) -> String {
    format!("{:.6}", hns as f64 / HNS as f64)
}

fn track_json(track: &Track, totals: Option<&Totals>) -> String {
    let mut fields = vec![format!("\"id\":{}", track.id)];
    match track.kind {
        TrackKind::Video { width, height, .. } => {
            fields.push("\"type\":\"video\"".into());
            fields.push(format!("\"codec\":{}", json_string(crate::codec_name(track))));
            fields.push(format!("\"width\":{width},\"height\":{height}"));
        }
        TrackKind::Audio { sample_rate, channels, .. } => {
            fields.push("\"type\":\"audio\"".into());
            fields.push(format!("\"codec\":{}", json_string(crate::codec_name(track))));
            fields.push(format!("\"sample_rate\":{sample_rate},\"channels\":{channels}"));
        }
        TrackKind::Subtitle { .. } => {
            fields.push("\"type\":\"subtitle\"".into());
            fields.push(format!("\"codec\":{}", json_string(crate::codec_name(track))));
        }
    }
    if let Some(language) = &track.language {
        fields.push(format!("\"language\":{}", json_string(language)));
    }
    if let Some(start) = track.audio_start {
        fields.push(format!("\"audio_start\":{}", seconds(start)));
    }
    if let Some(end) = track.audio_end {
        fields.push(format!("\"audio_end\":{}", seconds(end)));
    }
    if let Some(t) = totals {
        fields.push(format!("\"packets\":{},\"keyframes\":{},\"bytes\":{}", t.packets, t.keyframes, t.bytes));
        if let Some(first) = t.first {
            fields.push(format!("\"start\":{},\"end\":{}", seconds(first), seconds(t.end)));
        }
        if let Some(kbps) = t.kbps() {
            fields.push(format!("\"kbps\":{kbps:.1}"));
        }
        if matches!(track.kind, TrackKind::Video { .. })
            && let Some(rate) = t.rate()
        {
            fields.push(format!("\"fps\":{rate:.3}"));
        }
        fields.push(format!("\"discontinuities\":{}", t.discontinuities));
    }
    format!("{{{}}}", fields.join(","))
}

pub fn run(args: Args) -> Result<()> {
    let (mut demuxer, live) = crate::open_input(&args.input, args.hls_height)?;
    let limit = args.duration.or(live.then_some(std::time::Duration::from_secs(10)));
    let limit = limit.map(|d| (d.as_nanos() / 100) as i64);
    let mut first_time = None;
    let out = std::io::stdout();
    let mut out = BufWriter::new(out.lock());
    let name = args.input.display().to_string();

    // Every track seen, in the order first seen; a stream can change them.
    let mut tracks: Vec<Track> = demuxer.tracks().to_vec();
    let mut version = demuxer.tracks_version();
    let mut changes: Vec<(u64, i64)> = Vec::new();
    let mut totals: BTreeMap<u32, Totals> = BTreeMap::new();
    let mut count = 0u64;
    let metadata = demuxer.metadata().to_vec();
    let cover = demuxer.cover().map(|c| (crate::picture::cover_kind(c), c.len()));
    let chapters = match crate::is_url(&args.input) {
        true => Vec::new(),
        false => telecine::chapters(&args.input).unwrap_or_default(),
    };
    if args.json {
        write!(out, "{{\"file\":{},\"duration\":", json_string(&name))?;
        match demuxer.duration() {
            Some(d) => write!(out, "{}", seconds(d))?,
            None => write!(out, "null")?,
        }
        let tags: Vec<String> =
            metadata.iter().map(|(k, v)| format!("{}:{}", json_string(k), json_string(v))).collect();
        write!(out, ",\"tags\":{{{}}}", tags.join(","))?;
        match cover {
            Some((kind, bytes)) => write!(out, ",\"cover\":{{\"format\":{},\"bytes\":{bytes}}}", json_string(kind))?,
            None => write!(out, ",\"cover\":null")?,
        }
        let list: Vec<String> = chapters
            .iter()
            .map(|c| {
                let start = seconds((c.start.as_nanos() / 100) as i64);
                format!("{{\"start\":{start},\"title\":{}}}", json_string(&c.title))
            })
            .collect();
        write!(out, ",\"chapters\":[{}]", list.join(","))?;
        if args.packets {
            write!(out, ",\"packets\":[")?;
        }
    }
    while let Some(packet) = demuxer.read()? {
        let first = *first_time.get_or_insert(packet.pts);
        if limit.is_some_and(|l| packet.pts - first >= l) {
            break;
        }
        if demuxer.tracks_version() != version {
            version = demuxer.tracks_version();
            changes.push((count, packet.pts));
            for track in demuxer.tracks() {
                if let Some(old) = tracks.iter_mut().find(|t| t.id == track.id) {
                    *old = track.clone();
                } else {
                    tracks.push(track.clone());
                }
            }
        }
        if args.packets {
            if args.json {
                write!(
                    out,
                    "{}{{\"track\":{},\"pts\":{},\"dts\":{},\"duration\":{},\"size\":{},\"keyframe\":{},\"discontinuity\":{}}}",
                    if count > 0 { "," } else { "" },
                    packet.track,
                    seconds(packet.pts),
                    seconds(packet.dts),
                    seconds(packet.duration),
                    packet.data.len(),
                    packet.keyframe,
                    packet.discontinuity
                )?;
            } else {
                writeln!(
                    out,
                    "packet track={} pts={} dts={} duration={} size={} flags={}{}",
                    packet.track,
                    seconds(packet.pts),
                    seconds(packet.dts),
                    seconds(packet.duration),
                    packet.data.len(),
                    if packet.keyframe { "K" } else { "_" },
                    if packet.discontinuity { "D" } else { "_" }
                )?;
            }
        }
        totals.entry(packet.track).or_default().add(&packet);
        count += 1;
    }
    // What the packets told of the tracks, such as MPEG audio's layer.
    for track in demuxer.tracks() {
        if let Some(old) = tracks.iter_mut().find(|t| t.id == track.id && t.kind == track.kind) {
            old.config.clone_from(&track.config);
        }
    }

    if args.json {
        if args.packets {
            write!(out, "]")?;
        }
        let list: Vec<String> = tracks.iter().map(|t| track_json(t, totals.get(&t.id))).collect();
        let changes: Vec<String> = changes.iter().map(|(n, pts)| format!("{{\"packet\":{n},\"pts\":{}}}", seconds(*pts))).collect();
        writeln!(out, ",\"tracks\":[{}],\"track_changes\":[{}],\"packet_count\":{count}}}", list.join(","), changes.join(","))?;
        return Ok(out.flush()?);
    }

    writeln!(out, "{name}")?;
    match demuxer.duration() {
        Some(d) => writeln!(out, "  duration {}", clock(d))?,
        None => writeln!(out, "  duration not given")?,
    }
    for (key, value) in &metadata {
        writeln!(out, "  {key}: {value}")?;
    }
    if let Some((kind, bytes)) = cover {
        writeln!(out, "  cover: {kind}, {:.1} KB", bytes as f64 / 1024.0)?;
    }
    for (i, chapter) in chapters.iter().enumerate() {
        writeln!(out, "  chapter {}: {} {}", i + 1, clock((chapter.start.as_nanos() / 100) as i64), chapter.title)?;
    }
    for track in &tracks {
        let mut line = format!("  track {}: {}", track.id, describe(track));
        if let Some(language) = &track.language {
            line += &format!(" [{language}]");
        }
        if let Some(t) = totals.get(&track.id) {
            if matches!(track.kind, TrackKind::Video { .. })
                && let Some(rate) = t.rate()
            {
                line += &format!(", {rate:.2} fps");
            }
            if let Some(kbps) = t.kbps() {
                line += &format!(", {kbps:.0} kbit/s");
            }
            line += &format!(", {} packets", t.packets);
            if matches!(track.kind, TrackKind::Video { .. }) {
                line += &format!(" ({} keyframes)", t.keyframes);
            }
            if let Some(first) = t.first {
                line += &format!(", {} to {}", clock(first), clock(t.end));
            }
            if t.discontinuities > 0 {
                line += &format!(", {} clock jumps", t.discontinuities);
            }
        } else {
            line += ", no packets";
        }
        if track.audio_start.is_some() || track.audio_end.is_some() {
            let show = |t: Option<i64>| t.map_or("-".to_string(), clock);
            line += &format!(", sound from {} to {}", show(track.audio_start), show(track.audio_end));
        }
        writeln!(out, "{line}")?;
    }
    for (n, pts) in &changes {
        writeln!(out, "  tracks change at packet {n} ({})", clock(*pts))?;
    }
    writeln!(out, "  {count} packets")?;
    Ok(out.flush()?)
}
