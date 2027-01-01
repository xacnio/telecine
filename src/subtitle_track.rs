//! Subtitle tracks to write into files: SubRip, WebVTT and SubStation files
//! read with their tags, a media file's own tracks read whole, and SubRip or
//! WebVTT written back out. 3GPP timed text, as MP4 keeps it, is turned into
//! SubRip text and back.

use std::ops::Range;
use std::path::Path;
use std::time::Duration;

use crate::clock::HNS_PER_SEC;
use crate::demuxer::{open_demuxer, TrackKind};
use crate::error::{Error, Result};
use crate::subtitle::{self, Cue, SubtitleCodec};

/// One subtitle: when it shows, in 100 ns, and its packet as the track's
/// format keeps it. `end == start` when the format doesn't say.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Event {
    pub start: i64,
    pub end: i64,
    pub data: Vec<u8>,
}

/// A subtitle track to write into a file with
/// [`PacketRecorderBuilder::subtitle`](crate::PacketRecorderBuilder::subtitle)
/// or [`Export::subtitle`](crate::Export::subtitle), or to save as SubRip or
/// WebVTT.
///
/// Matroska takes every format: SubRip text (`S_TEXT/UTF8`), WebVTT,
/// SubStation Alpha and the picture formats PGS, VobSub and DVB. WebM takes
/// WebVTT, and SubRip and SubStation text as WebVTT. MP4 and MOV take text
/// as 3GPP timed text (`tx3g`), bold, italic and underline kept. MPEG-TS
/// takes none.
///
/// ```no_run
/// let subs = telecine::SubtitleTrack::open("film.en.srt")?.language("eng").default(true);
/// telecine::Export::new("film.mp4", "film.mkv").subtitle(subs).run(|_| true)?;
/// # Ok::<(), telecine::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubtitleTrack {
    /// Text tracks are [`SubtitleCodec::Text`], `WebVtt` or `Ass`; 3GPP
    /// text is read as SubRip text.
    codec: SubtitleCodec,
    /// SubStation's script header, WebVTT's header, VobSub's index.
    config: Vec<u8>,
    language: Option<String>,
    name: Option<String>,
    default: bool,
    forced: bool,
    events: Vec<Event>,
}

impl SubtitleTrack {
    /// Reads a SubRip (`.srt`), WebVTT (`.vtt`) or SubStation Alpha (`.ass`,
    /// `.ssa`) file, tags and styles kept.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)?;
        let text = decode_text(&bytes);
        let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let track = match extension.as_str() {
            "ass" | "ssa" => Self::from_ass(&text),
            "vtt" => Self::from_text(SubtitleCodec::WebVtt, &text),
            "srt" => Self::from_text(SubtitleCodec::Text, &text),
            _ if text.trim_start().starts_with("WEBVTT") => Self::from_text(SubtitleCodec::WebVtt, &text),
            _ if text.contains("[Events]") => Self::from_ass(&text),
            _ => Self::from_text(SubtitleCodec::Text, &text),
        };
        if track.events.is_empty() {
            return Err(Error::Unsupported(format!("no subtitles in {}", path.display())));
        }
        Ok(track)
    }

    /// Text subtitles from a SubRip or WebVTT file's contents.
    fn from_text(codec: SubtitleCodec, text: &str) -> Self {
        let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n").replace('\r', "\n");
        let mut events = Vec::new();
        let mut header = Vec::new();
        for block in text.split("\n\n") {
            let mut lines = block.lines().skip_while(|l| l.trim().is_empty()).peekable();
            // A number or a WebVTT identifier may come before the times.
            let Some(mut first) = lines.next() else { continue };
            if !first.contains("-->") {
                match lines.peek() {
                    Some(next) if next.contains("-->") => first = lines.next().unwrap_or_default(),
                    // WebVTT's header, styles and notes.
                    _ => {
                        if events.is_empty() && codec == SubtitleCodec::WebVtt && !first.starts_with("NOTE") {
                            header.push(block.trim().to_string());
                        }
                        continue;
                    }
                }
            }
            let Some((start, end)) = first.split_once("-->") else { continue };
            let end = end.split_whitespace().next().unwrap_or("");
            let (Some(start), Some(end)) = (subtitle::cue_time(start.trim()), subtitle::cue_time(end)) else {
                continue;
            };
            let body: Vec<&str> = lines.map(str::trim_end).collect();
            let body = body.join("\n").trim_matches('\n').to_string();
            if !body.is_empty() && end > start {
                events.push(Event { start, end, data: body.into_bytes() });
            }
        }
        events.sort_by_key(|e| e.start);
        let config = if codec == SubtitleCodec::WebVtt { header.join("\n\n").into_bytes() } else { Vec::new() };
        Self::new(codec, config, events)
    }

    /// A SubStation Alpha script: its header as the config and each
    /// dialogue line as Matroska keeps it.
    fn from_ass(text: &str) -> Self {
        let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n").replace('\r', "\n");
        let mut header = String::new();
        let mut events = Vec::new();
        let mut in_events = false;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with('[') {
                in_events = trimmed.eq_ignore_ascii_case("[events]");
                header.push_str(line);
                header.push('\n');
                continue;
            }
            if in_events {
                if let Some(dialogue) = trimmed.strip_prefix("Dialogue:") {
                    // Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text.
                    let fields: Vec<&str> = dialogue.trim_start().splitn(10, ',').collect();
                    if fields.len() < 10 {
                        continue;
                    }
                    let (Some(start), Some(end)) = (ass_time(fields[1]), ass_time(fields[2])) else { continue };
                    let order = events.len();
                    let rest = [fields[0], fields[3], fields[4], fields[5], fields[6], fields[7], fields[8], fields[9]];
                    let data = format!("{order},{}", rest.join(","));
                    events.push(Event { start, end: end.max(start), data: data.into_bytes() });
                } else if trimmed.starts_with("Format:") {
                    header.push_str(line);
                    header.push('\n');
                }
                continue;
            }
            header.push_str(line);
            header.push('\n');
        }
        events.sort_by_key(|e| e.start);
        Self::new(SubtitleCodec::Ass, header.into_bytes(), events)
    }

    /// A track of picture packets, for tests.
    #[cfg(test)]
    pub(crate) fn pictures(codec: SubtitleCodec, config: Vec<u8>, events: Vec<Event>) -> Self {
        Self::new(codec, config, events)
    }

    fn new(codec: SubtitleCodec, config: Vec<u8>, events: Vec<Event>) -> Self {
        Self { codec, config, language: None, name: None, default: false, forced: false, events }
    }

    /// Every subtitle track of a media file (MP4, MOV, Matroska, WebM,
    /// MPEG-TS, MPEG-PS), each packet read, with its language. Times count
    /// from the first video keyframe, where a copy of the whole file starts,
    /// or the first packet of a file without video (or 0 where an MP4 edit
    /// list starts playback after that keyframe).
    pub fn from_file(path: impl AsRef<Path>) -> Result<Vec<Self>> {
        let (mut tracks, zero) = read_file(path.as_ref())?;
        for track in &mut tracks {
            track.shift(-zero);
        }
        Ok(tracks)
    }

    /// Its language, an ISO 639-2 code such as `eng`.
    pub fn language(mut self, code: &str) -> Self {
        let code = code.trim();
        self.language = (!code.is_empty()).then(|| code.to_string());
        self
    }

    /// Its title, shown in players' track menus.
    pub fn name(mut self, name: &str) -> Self {
        self.name = (!name.is_empty()).then(|| name.to_string());
        self
    }

    /// Whether players show it unless told otherwise.
    pub fn default(mut self, on: bool) -> Self {
        self.default = on;
        self
    }

    /// Whether it is forced: shown whatever the viewer picked, as for
    /// foreign dialogue. Matroska keeps this; MP4 doesn't.
    pub fn forced(mut self, on: bool) -> Self {
        self.forced = on;
        self
    }

    /// The format of its packets.
    pub fn codec(&self) -> SubtitleCodec {
        self.codec
    }

    /// Its language, if known.
    pub fn language_code(&self) -> Option<&str> {
        self.language.as_deref()
    }

    /// Its title, if any.
    pub fn title(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Whether it plays by default.
    pub fn is_default(&self) -> bool {
        self.default
    }

    /// Whether it is forced.
    pub fn is_forced(&self) -> bool {
        self.forced
    }

    /// How many subtitles it has.
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Whether it has none.
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Its subtitles as plain text; empty text for pictures.
    pub fn cues(&self) -> Vec<Cue> {
        self.events
            .iter()
            .map(|e| Cue { start: e.start, end: e.end, text: subtitle::subtitle_text(self.codec, &e.data) })
            .collect()
    }

    /// The part within `range` (from the start of the track's times),
    /// timed from the range's start; subtitles across its ends are cut.
    pub fn cut(mut self, range: Range<Duration>) -> Self {
        let hns = |d: Duration| (d.as_nanos() / 100).min(i64::MAX as u128) as i64;
        self.clip(hns(range.start), hns(range.end));
        self
    }

    /// Keeps what shows between `from` and `to` (100 ns), timed from `from`.
    pub(crate) fn clip(&mut self, from: i64, to: i64) {
        // Pictures say nothing of their end: one that starts in the range stays.
        self.events.retain(|e| e.start < to && (e.end > from || (e.end == e.start && e.start >= from)));
        for e in &mut self.events {
            let length = e.end - e.start;
            e.start = e.start.max(from) - from;
            e.end = if length == 0 { e.start } else { e.end.min(to) - from };
        }
    }

    /// Moves every time by `by` (100 ns), dropping what would start before 0.
    pub(crate) fn shift(&mut self, by: i64) {
        for e in &mut self.events {
            e.start += by;
            e.end += by;
        }
        self.events.retain(|e| e.end > 0 || (e.end == e.start && e.start >= 0));
        for e in &mut self.events {
            e.start = e.start.max(0);
        }
    }

    /// Mirrors the times in a part `length` (100 ns) long, for playing it
    /// backwards.
    pub(crate) fn reverse(&mut self, length: i64) {
        for e in &mut self.events {
            (e.start, e.end) = ((length - e.end).max(0), (length - e.start).max(0));
        }
        self.events.sort_by_key(|e| e.start);
    }

    /// Repeats the subtitles `count` times, each pass `length` (100 ns)
    /// after the last.
    pub(crate) fn repeat(&mut self, length: i64, count: u32) {
        let once = self.events.clone();
        for pass in 1..i64::from(count) {
            let shift = pass * length;
            self.events.extend(once.iter().map(|e| Event { start: e.start + shift, end: e.end + shift, ..e.clone() }));
        }
    }

    /// Divides every time by `speed`.
    pub(crate) fn speed(&mut self, speed: f64) {
        if speed == 1.0 || speed <= 0.0 {
            return;
        }
        for e in &mut self.events {
            e.start = (e.start as f64 / speed).round() as i64;
            e.end = (e.end as f64 / speed).round() as i64;
        }
    }

    pub(crate) fn events(&self) -> &[Event] {
        &self.events
    }

    pub(crate) fn config(&self) -> &[u8] {
        &self.config
    }

    /// SubRip text of each subtitle, with the tags SubRip has.
    fn texts(&self, vtt: bool) -> Result<Vec<(i64, i64, String)>> {
        if self.codec.is_picture() {
            return Err(Error::Unsupported("picture subtitles can't be saved as text".into()));
        }
        let mut out = Vec::new();
        for e in &self.events {
            let text = match self.codec {
                SubtitleCodec::Text => {
                    let raw = String::from_utf8_lossy(&e.data).into_owned();
                    if vtt { vtt_text(&raw) } else { raw }
                }
                SubtitleCodec::WebVtt => {
                    let raw = String::from_utf8_lossy(&e.data).into_owned();
                    if vtt { raw } else { basic_tags(&unescape(&raw), false) }
                }
                _ => subtitle::subtitle_text(self.codec, &e.data),
            };
            if !text.trim().is_empty() {
                out.push((e.start, e.end.max(e.start), text));
            }
        }
        Ok(out)
    }

    /// The track as a SubRip file.
    pub fn to_srt(&self) -> Result<String> {
        let mut out = String::new();
        for (i, (start, end, text)) in self.texts(false)?.iter().enumerate() {
            out.push_str(&format!("{}\n{} --> {}\n{}\n\n", i + 1, clock(*start, ','), clock(*end, ','), text));
        }
        Ok(out)
    }

    /// The track as a WebVTT file.
    pub fn to_vtt(&self) -> Result<String> {
        let mut out = String::from("WEBVTT\n\n");
        if self.codec == SubtitleCodec::WebVtt {
            let header = String::from_utf8_lossy(&self.config);
            // The header's own first line is the one above.
            let rest = header.trim().strip_prefix("WEBVTT").map(|r| r.split_once("\n\n").map_or("", |(_, r)| r));
            if let Some(rest) = rest.filter(|r| !r.trim().is_empty()) {
                out.push_str(rest.trim());
                out.push_str("\n\n");
            }
        }
        for (start, end, text) in self.texts(true)? {
            out.push_str(&format!("{} --> {}\n{}\n\n", clock(start, '.'), clock(end, '.'), text));
        }
        Ok(out)
    }

    /// Saves the track as SubRip (`.srt`), WebVTT (`.vtt`), or for
    /// SubStation tracks also as `.ass`, by the extension.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let text = match extension.as_str() {
            "srt" => self.to_srt()?,
            "vtt" => self.to_vtt()?,
            "ass" | "ssa" if self.codec == SubtitleCodec::Ass => self.to_ass(),
            _ => return Err(Error::Unsupported("subtitles save as .srt or .vtt".into())),
        };
        std::fs::write(path, text)?;
        Ok(())
    }

    /// A SubStation script from the header and the events.
    fn to_ass(&self) -> String {
        let mut out = String::from_utf8_lossy(&self.config).trim_end().to_string();
        if !out.contains("[Events]") {
            out.push_str("\n\n[Events]\n");
            out.push_str("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text");
        }
        out.push('\n');
        for e in &self.events {
            let text = String::from_utf8_lossy(&e.data);
            // ReadOrder, Layer, Style, Name, MarginL, MarginR, MarginV, Effect, Text.
            let fields: Vec<&str> = text.splitn(9, ',').collect();
            if fields.len() < 9 {
                continue;
            }
            let (start, end) = (ass_clock(e.start), ass_clock(e.end));
            out.push_str(&format!("Dialogue: {},{start},{end},{}\n", fields[1], fields[2..].join(",")));
        }
        out
    }

    /// The events as the container takes them: for MP4 and MOV, 3GPP text;
    /// for WebM, WebVTT. `None` where it can't carry the track.
    pub(crate) fn for_container(&self, container: crate::Container) -> Option<SubtitleTrack> {
        use crate::Container::*;
        let mut track = self.clone();
        match container {
            Ts => None,
            Mkv => Some(track),
            WebM => match self.codec {
                SubtitleCodec::WebVtt => Some(track),
                SubtitleCodec::Text | SubtitleCodec::Ass => {
                    let texts = self.texts(true).ok()?;
                    track.codec = SubtitleCodec::WebVtt;
                    track.config = b"WEBVTT".to_vec();
                    let event = |(start, end, t): (i64, i64, String)| Event { start, end, data: t.into_bytes() };
                    track.events = texts.into_iter().map(event).collect();
                    Some(track)
                }
                _ => None,
            },
            Mp4 | Mp4Fragmented | Mov | MovFragmented => {
                if self.codec.is_picture() {
                    return None;
                }
                let vtt = self.codec == SubtitleCodec::WebVtt;
                let texts = self.texts(false).ok()?;
                track.codec = SubtitleCodec::MovText;
                track.config = Vec::new();
                track.events = texts
                    .into_iter()
                    .map(|(start, end, text)| Event { start, end, data: to_tx3g(&text, vtt) })
                    .collect();
                Some(track)
            }
        }
    }
}

/// UTF-8, or UTF-16 with its byte order mark, or Latin-1.
fn decode_text(bytes: &[u8]) -> String {
    let units = |big: bool| -> String {
        let units: Vec<u16> = bytes[2..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| if big { u16::from_be_bytes(*c) } else { u16::from_le_bytes(*c) })
            .collect();
        String::from_utf16_lossy(&units)
    };
    match bytes {
        [0xff, 0xfe, ..] => units(false),
        [0xfe, 0xff, ..] => units(true),
        _ => match std::str::from_utf8(bytes) {
            Ok(text) => text.to_string(),
            Err(_) => bytes.iter().map(|&b| b as char).collect(),
        },
    }
}

/// Reads every subtitle track of `path`, and the time copies start at on
/// the packets' clock.
fn read_file(path: &Path) -> Result<(Vec<SubtitleTrack>, i64)> {
    let mut demuxer = open_demuxer(path)?;
    let tracks = demuxer.tracks().to_vec();
    let video = tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).map(|t| t.id);
    let mut out: Vec<(u32, SubtitleTrack)> = Vec::new();
    for track in &tracks {
        if let TrackKind::Subtitle { codec } = track.kind {
            // 3GPP text becomes SubRip text.
            let kept = if codec == SubtitleCodec::MovText { SubtitleCodec::Text } else { codec };
            let mut sub = SubtitleTrack::new(kept, track.config.clone(), Vec::new());
            sub.language = track.language.clone();
            out.push((track.id, sub));
        }
    }
    let mut zero = None;
    let mut first = None;
    if out.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let codecs: Vec<(u32, SubtitleCodec)> = tracks
        .iter()
        .filter_map(|t| match t.kind {
            TrackKind::Subtitle { codec } => Some((t.id, codec)),
            _ => None,
        })
        .collect();
    while let Some(packet) = demuxer.read()? {
        first.get_or_insert(packet.pts);
        if Some(packet.track) == video && packet.keyframe && zero.is_none() {
            zero = Some(packet.pts);
        }
        let Some(&(_, codec)) = codecs.iter().find(|(id, _)| *id == packet.track) else { continue };
        let Some((_, track)) = out.iter_mut().find(|(id, _)| *id == packet.track) else { continue };
        let data = match codec {
            SubtitleCodec::MovText => match from_tx3g(&packet.data) {
                Some(text) if !text.is_empty() => text.into_bytes(),
                _ => continue,
            },
            SubtitleCodec::WebVtt if subtitle::is_boxes(&packet.data) => {
                let text = vttc_text(&packet.data);
                if text.is_empty() {
                    continue;
                }
                text.into_bytes()
            }
            _ if packet.data.is_empty() => continue,
            _ => packet.data,
        };
        let end = packet.pts + packet.duration.max(0);
        track.events.push(Event { start: packet.pts, end, data });
    }
    // Times below zero are before where an edit list starts playback.
    let zero = zero.or(first).unwrap_or(0).max(0);
    let mut tracks: Vec<SubtitleTrack> = out.into_iter().map(|(_, t)| t).collect();
    for track in &mut tracks {
        track.events.sort_by_key(|e| e.start);
    }
    Ok((tracks, zero))
}

/// The cue text of an MP4 WebVTT sample: each `vttc`'s `payl`.
fn vttc_text(data: &[u8]) -> String {
    let mut lines = Vec::new();
    for (kind, body) in subtitle::boxes(data) {
        if kind == *b"vttc" {
            for (kind, text) in subtitle::boxes(body) {
                if kind == *b"payl" {
                    lines.push(String::from_utf8_lossy(text).trim_end().to_string());
                }
            }
        }
    }
    lines.join("\n")
}

/// `hh:mm:ss,mmm` with `sep` before the milliseconds.
fn clock(hns: i64, sep: char) -> String {
    let ms = hns.max(0) / 10_000;
    format!("{:02}:{:02}:{:02}{sep}{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

/// SubStation's `h:mm:ss.cc`.
fn ass_clock(hns: i64) -> String {
    let cs = hns.max(0) / 100_000;
    format!("{}:{:02}:{:02}.{:02}", cs / 360_000, cs / 6000 % 60, cs / 100 % 60, cs % 100)
}

fn ass_time(text: &str) -> Option<i64> {
    let (clock, fraction) = text.trim().rsplit_once('.')?;
    let mut seconds = 0i64;
    for part in clock.split(':') {
        seconds = seconds * 60 + part.trim().parse::<i64>().ok()?;
    }
    let digits = fraction.trim();
    let scale = 10i64.pow(7u32.checked_sub(digits.len() as u32)?);
    Some(seconds * HNS_PER_SEC + digits.parse::<i64>().ok()? * scale)
}

/// WebVTT's escapes read.
fn unescape(text: &str) -> String {
    text.replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", "\u{a0}").replace("&amp;", "&")
}

/// SubRip text as WebVTT cue text: `&` escaped and only bold, italic and
/// underline tags kept.
fn vtt_text(text: &str) -> String {
    let kept = basic_tags(text, true);
    let mut out = String::with_capacity(kept.len());
    let mut rest = kept.as_str();
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        let named = |end: usize| end < 8 && tail[1..end].chars().all(|c| c.is_ascii_alphanumeric() || c == '#');
        let entity = tail.find(';').is_some_and(named);
        out.push_str(if entity { "&" } else { "&amp;" });
        rest = &tail[1..];
    }
    out.push_str(rest);
    out
}

/// `text` with every tag but `<b>`, `<i>` and `<u>` (and their ends) left
/// out; a `<` that starts no tag is escaped when `escape`.
fn basic_tags(text: &str, escape: bool) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('<') {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        match tail.find('>') {
            Some(end) => {
                let tag = tail[1..end].trim().to_ascii_lowercase();
                if matches!(tag.as_str(), "b" | "i" | "u" | "/b" | "/i" | "/u") {
                    out.push_str(&tail[..=end]);
                }
                rest = &tail[end + 1..];
            }
            None => {
                out.push_str(if escape { "&lt;" } else { "<" });
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Bold, italic and underline in 3GPP's face style flags.
const FACES: [(&str, u8); 3] = [("b", 1), ("i", 2), ("u", 4)];

/// A 3GPP timed text sample: the text without its tags and, where bold,
/// italic or underline tags were, a `styl` box of style records.
pub(crate) fn to_tx3g(text: &str, entities: bool) -> Vec<u8> {
    let mut plain = String::with_capacity(text.len());
    // (first char, end char, face flags)
    let mut runs: Vec<(u16, u16, u8)> = Vec::new();
    let (mut face, mut chars, mut run_start) = (0u8, 0u16, 0u16);
    let mut rest = text;
    // Ends the run of `face` at `chars` when the face changes to `new`.
    fn change(face: u8, new: u8, chars: u16, run_start: &mut u16, runs: &mut Vec<(u16, u16, u8)>) {
        if new != face {
            if face != 0 && chars > *run_start {
                runs.push((*run_start, chars, face));
            }
            *run_start = chars;
        }
    }
    loop {
        let next = rest.find('<');
        let piece = &rest[..next.unwrap_or(rest.len())];
        let piece = if entities { unescape(piece) } else { piece.to_string() };
        chars = chars.saturating_add(piece.chars().count() as u16);
        plain.push_str(&piece);
        let Some(at) = next else { break };
        let tail = &rest[at..];
        let Some(end) = tail.find('>') else {
            plain.push('<');
            chars = chars.saturating_add(1);
            rest = &tail[1..];
            continue;
        };
        let tag = tail[1..end].trim().to_ascii_lowercase();
        let (closing, name) = match tag.strip_prefix('/') {
            Some(name) => (true, name.trim()),
            None => (false, tag.split_whitespace().next().unwrap_or("")),
        };
        if let Some(&(_, flag)) = FACES.iter().find(|(n, _)| *n == name) {
            let new = if closing { face & !flag } else { face | flag };
            change(face, new, chars, &mut run_start, &mut runs);
            face = new;
        }
        rest = &tail[end + 1..];
    }
    change(face, 0, chars, &mut run_start, &mut runs);
    let mut out = Vec::with_capacity(plain.len() + 16);
    out.extend_from_slice(&(plain.len().min(u16::MAX as usize) as u16).to_be_bytes());
    out.extend_from_slice(&plain.as_bytes()[..plain.len().min(u16::MAX as usize)]);
    if !runs.is_empty() {
        out.extend_from_slice(&(10 + 12 * runs.len() as u32).to_be_bytes());
        out.extend_from_slice(b"styl");
        out.extend_from_slice(&(runs.len() as u16).to_be_bytes());
        for (start, end, face) in runs {
            out.extend_from_slice(&start.to_be_bytes());
            out.extend_from_slice(&end.to_be_bytes());
            // Font 1, the face, 18 pixels, opaque white.
            out.extend_from_slice(&1u16.to_be_bytes());
            out.extend_from_slice(&[face, 18, 0xff, 0xff, 0xff, 0xff]);
        }
    }
    out
}

/// A 3GPP timed text sample as SubRip text, its bold, italic and underline
/// style records as tags. `None` if it isn't one.
pub(crate) fn from_tx3g(data: &[u8]) -> Option<String> {
    let length = u16::from_be_bytes(data.get(..2)?.try_into().ok()?) as usize;
    let text = data.get(2..2 + length)?;
    let text = match text {
        [0xfe, 0xff, rest @ ..] => {
            let units: Vec<u16> = rest.as_chunks::<2>().0.iter().map(|c| u16::from_be_bytes(*c)).collect();
            String::from_utf16_lossy(&units)
        }
        _ => String::from_utf8_lossy(text).into_owned(),
    };
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut styles: Vec<(usize, usize, u8)> = Vec::new();
    for (kind, body) in subtitle::boxes(&data[2 + length..]) {
        if kind != *b"styl" {
            continue;
        }
        let count = u16::from_be_bytes(body.get(..2)?.try_into().ok()?) as usize;
        for record in body.get(2..)?.as_chunks::<12>().0.iter().take(count) {
            let start = u16::from_be_bytes([record[0], record[1]]) as usize;
            let end = u16::from_be_bytes([record[2], record[3]]) as usize;
            if record[6] & 7 != 0 && end > start {
                styles.push((start, end, record[6] & 7));
            }
        }
    }
    if styles.is_empty() {
        return Some(text.trim_end().to_string());
    }
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(text.len() + 16 * styles.len());
    for (i, c) in chars.iter().map(Some).chain([None]).enumerate() {
        // Ends first, in the opposite order of the starts.
        for &(start, end, face) in styles.iter().rev() {
            if start < i && end.min(n) == i {
                for &(name, flag) in FACES.iter().rev() {
                    if face & flag != 0 {
                        out.push_str(&format!("</{name}>"));
                    }
                }
            }
        }
        let Some(&c) = c else { break };
        for &(start, _, face) in &styles {
            if start == i {
                for &(name, flag) in &FACES {
                    if face & flag != 0 {
                        out.push_str(&format!("<{name}>"));
                    }
                }
            }
        }
        out.push(c);
    }
    Some(out.trim_end().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRT: &str = "1\n00:00:01,000 --> 00:00:02,500\n<i>Hello</i> there\n\n\
                       2\n00:00:03,000 --> 00:00:04,000\nA & <b>bold</b>\nsecond line\n\n";

    #[test]
    fn reads_and_writes_subrip() {
        let track = SubtitleTrack::from_text(SubtitleCodec::Text, &SRT.replace('\n', "\r\n"));
        assert_eq!(track.len(), 2);
        assert_eq!(track.to_srt().unwrap(), SRT);
        let vtt = track.to_vtt().unwrap();
        let want = "WEBVTT\n\n00:00:01.000 --> 00:00:02.500\n<i>Hello</i> there\n\n\
                    00:00:03.000 --> 00:00:04.000\nA &amp; <b>bold</b>\nsecond line\n\n";
        assert_eq!(vtt, want);
        let back = SubtitleTrack::from_text(SubtitleCodec::WebVtt, &vtt);
        assert_eq!(back.to_srt().unwrap(), SRT);
    }

    #[test]
    fn cuts_and_shifts() {
        let track = SubtitleTrack::from_text(SubtitleCodec::Text, SRT);
        let track = track.cut(Duration::from_secs(2)..Duration::from_millis(3500));
        let cues = track.cues();
        assert_eq!(cues.len(), 2);
        assert_eq!((cues[0].start, cues[0].end), (0, 5_000_000));
        assert_eq!((cues[1].start, cues[1].end), (10_000_000, 15_000_000));

        let mut back = track.clone();
        back.reverse(20_000_000);
        back.repeat(20_000_000, 2);
        let times: Vec<_> = back.cues().iter().map(|c| (c.start, c.end)).collect();
        let want = [(5, 10), (15, 20), (25, 30), (35, 40)].map(|(s, e)| (s * 1_000_000, e * 1_000_000));
        assert_eq!(times, want);
    }

    #[test]
    fn timed_text_keeps_styles() {
        let sample = to_tx3g("<i>Hello</i> there <b>x</b>\nnext", false);
        assert_eq!(&sample[..2], &[0, 18]);
        assert_eq!(subtitle::subtitle_text(SubtitleCodec::MovText, &sample), "Hello there x\nnext");
        assert_eq!(from_tx3g(&sample).unwrap(), "<i>Hello</i> there <b>x</b>\nnext");
        assert_eq!(from_tx3g(&to_tx3g("A &amp; <u>B</u>", true)).unwrap(), "A & <u>B</u>");
        assert_eq!(from_tx3g(&to_tx3g("<b>All bold</b>", false)).unwrap(), "<b>All bold</b>");
    }

    #[test]
    fn reads_substation() {
        let ass = "[Script Info]\nScriptType: v4.00+\n\n[Events]\n\
                   Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
                   Dialogue: 0,0:00:01.00,0:00:02.50,Default,,0,0,0,,Hi\\Nthere\n";
        let track = SubtitleTrack::from_ass(ass);
        assert_eq!(track.events[0].data, b"0,0,Default,,0,0,0,,Hi\\Nthere");
        assert_eq!((track.events[0].start, track.events[0].end), (10_000_000, 25_000_000));
        assert_eq!(track.to_srt().unwrap(), "1\n00:00:01,000 --> 00:00:02,500\nHi\nthere\n\n");
        assert!(track.to_ass().ends_with("Dialogue: 0,0:00:01.00,0:00:02.50,Default,,0,0,0,,Hi\\Nthere\n"));
    }
}
