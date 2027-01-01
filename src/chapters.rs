//! Chapters: read from MP4 and MOV (a Nero `chpl` box or a QuickTime chapter
//! track) and from Matroska, written into MP4 and MOV as a `chpl` box and into
//! Matroska as its `Chapters`.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Duration;

use crate::demux::{children, find, u32_at};
use crate::error::{Error, Result};

/// A chapter: where it starts and its title.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Chapter {
    /// Where it starts, from the start of the file.
    pub start: Duration,
    /// Its title.
    pub title: String,
}

impl Chapter {
    /// A chapter starting at `start`.
    pub fn new(start: Duration, title: impl Into<String>) -> Self {
        Self { start, title: title.into() }
    }

    fn hns(&self) -> i64 {
        (self.start.as_nanos() / 100).min(i64::MAX as u128) as i64
    }
}

fn from_hns(hns: i64) -> Duration {
    Duration::from_nanos(hns.max(0) as u64 * 100)
}

/// The chapters of an MP4, MOV, Matroska or WebM file, by start; empty for
/// a file without any or of another format.
pub fn chapters(path: impl AsRef<Path>) -> Result<Vec<Chapter>> {
    let mut file = BufReader::new(File::open(path.as_ref())?);
    let mut head = [0u8; 8];
    let got = file.read(&mut head)?;
    file.seek(SeekFrom::Start(0))?;
    let mut found = match &head[..got] {
        [0x1a, 0x45, 0xdf, 0xa3, ..] => matroska(&mut file)?,
        _ if got == 8 && matches!(&head[4..], b"ftyp" | b"moov" | b"wide" | b"mdat" | b"free" | b"skip") => {
            mp4(&mut file)?
        }
        _ => Vec::new(),
    };
    found.sort_by_key(|c| c.start);
    Ok(found)
}

/// Chapters from a text file: lines of a time (seconds, or `[hh:]mm:ss[.ms]`)
/// and a title, such as `00:01:30 The storm`; or the `;FFMETADATA1` format,
/// `[CHAPTER]` sections with `TIMEBASE`, `START` and `title`.
pub fn parse_chapters(text: &str) -> Result<Vec<Chapter>> {
    let text = text.trim_start_matches('\u{feff}');
    let mut out = Vec::new();
    if text.trim_start().starts_with(";FFMETADATA") || text.contains("[CHAPTER]") {
        let mut section: Option<(i64, i64, Option<i64>, String)> = None;
        let flush = |section: &mut Option<(i64, i64, Option<i64>, String)>, out: &mut Vec<Chapter>| {
            if let Some((num, den, Some(start), title)) = section.take() {
                let hns = (start as i128 * num as i128 * 10_000_000 / den.max(1) as i128) as i64;
                out.push(Chapter { start: from_hns(hns), title });
            }
        };
        for line in text.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                flush(&mut section, &mut out);
                if line.eq_ignore_ascii_case("[CHAPTER]") {
                    section = Some((1, 1000, None, String::new()));
                }
                continue;
            }
            let (Some(s), Some((key, value))) = (section.as_mut(), line.split_once('=')) else { continue };
            match key.trim().to_ascii_lowercase().as_str() {
                "timebase" => {
                    if let Some((num, den)) = value.split_once('/') {
                        s.0 = num.trim().parse().unwrap_or(1);
                        s.1 = den.trim().parse().unwrap_or(1000);
                    }
                }
                "start" => s.2 = value.trim().parse().ok(),
                "title" => s.3 = value.trim().to_string(),
                _ => {}
            }
        }
        flush(&mut section, &mut out);
    } else {
        for (n, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            let (time, title) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
            let missing = || Error::Unsupported(format!("line {}: no time in {line:?}", n + 1));
            let start = parse_clock(time).ok_or_else(missing)?;
            let title = title.trim();
            let title = if title.is_empty() { format!("Chapter {}", out.len() + 1) } else { title.to_string() };
            out.push(Chapter { start, title });
        }
    }
    if out.is_empty() {
        return Err(Error::Unsupported("no chapters found".into()));
    }
    out.sort_by_key(|c| c.start);
    Ok(out)
}

/// Seconds, or `[hh:]mm:ss[.fraction]`.
fn parse_clock(text: &str) -> Option<Duration> {
    let mut seconds = 0f64;
    for part in text.split(':') {
        let value: f64 = part.trim().parse().ok().filter(|v: &f64| v.is_finite() && *v >= 0.0)?;
        seconds = seconds * 60.0 + value;
    }
    Some(Duration::from_secs_f64(seconds))
}

/// The chapters shown from `from` to `to` (100 ns), timed from `from`: the
/// one playing at `from` starts at 0.
pub(crate) fn cut(chapters: &[Chapter], from: i64, to: i64) -> Vec<Chapter> {
    let mut out: Vec<Chapter> = Vec::new();
    for (i, chapter) in chapters.iter().enumerate() {
        let next = chapters.get(i + 1).map_or(i64::MAX, Chapter::hns);
        if chapter.hns() >= to || next <= from {
            continue;
        }
        out.push(Chapter { start: from_hns(chapter.hns() - from), title: chapter.title.clone() });
    }
    out
}

/// Chapters of a part `length` (100 ns) long played backwards: each keeps
/// its span, mirrored.
pub(crate) fn reverse(chapters: &[Chapter], length: i64) -> Vec<Chapter> {
    let mut out = Vec::new();
    for (i, chapter) in chapters.iter().enumerate().rev() {
        let end = chapters.get(i + 1).map_or(length, Chapter::hns).min(length);
        out.push(Chapter { start: from_hns(length - end), title: chapter.title.clone() });
    }
    out
}

/// Chapters repeated `count` times, each pass `length` (100 ns) after the
/// last.
pub(crate) fn repeat(chapters: &[Chapter], length: i64, count: u32) -> Vec<Chapter> {
    let pass = |n: i64| chapters.iter().map(move |c| Chapter { start: from_hns(c.hns() + n * length), ..c.clone() });
    (0..i64::from(count)).flat_map(pass).collect()
}

/// Chapters scaled for playback at `speed`.
pub(crate) fn speed(chapters: &mut [Chapter], speed: f64) {
    if speed > 0.0 && speed != 1.0 {
        for chapter in chapters {
            chapter.start = chapter.start.div_f64(speed);
        }
    }
}

/// A Nero `chpl` box: 100 ns starts and titles of up to 255 bytes.
fn chpl(chapters: &[Chapter]) -> Vec<u8> {
    let mut b = crate::mux::Boxes::default();
    let at = b.full(b"chpl", 1, 0);
    b.u32(0);
    let count = chapters.len().min(255);
    b.u8(count as u8);
    for chapter in &chapters[..count] {
        b.u64(chapter.hns() as u64);
        let title = cut_utf8(&chapter.title, 255);
        b.u8(title.len() as u8);
        b.raw(title.as_bytes());
    }
    b.close(at);
    b.data
}

/// At most `max` bytes of `text`, on a character boundary.
fn cut_utf8(text: &str, max: usize) -> &str {
    let mut end = text.len().min(max);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

/// `init` (`ftyp` + `moov`) with `chapters` in a `chpl` in the `udta` of
/// its `moov`, in place of one it had.
pub(crate) fn with_chapters(init: &[u8], chapters: &[Chapter]) -> Vec<u8> {
    let mut out = Vec::with_capacity(init.len() + 64 * chapters.len());
    for (kind, _, item) in children(init) {
        if &kind != b"moov" {
            out.extend_from_slice(item);
            continue;
        }
        let mut body: Vec<u8> = Vec::with_capacity(item.len());
        let mut udta: Vec<u8> = Vec::new();
        for (kind, _, child) in children(&item[8..]) {
            if &kind == b"udta" {
                let kept = children(&child[8..]).filter(|(kind, ..)| kind != b"chpl");
                udta.extend(kept.flat_map(|(_, _, c)| c.to_vec()));
            } else {
                body.extend_from_slice(child);
            }
        }
        if !chapters.is_empty() {
            udta.extend_from_slice(&chpl(chapters));
        }
        if !udta.is_empty() {
            body.extend_from_slice(&(udta.len() as u32 + 8).to_be_bytes());
            body.extend_from_slice(b"udta");
            body.extend_from_slice(&udta);
        }
        out.extend_from_slice(&(body.len() as u32 + 8).to_be_bytes());
        out.extend_from_slice(b"moov");
        out.extend_from_slice(&body);
    }
    out
}

/// The chapters of a `moov` body's `chpl`.
pub(crate) fn from_moov(moov: &[u8]) -> Vec<Chapter> {
    let mut out = Vec::new();
    let Some(chpl) = find(moov, b"udta").and_then(|udta| find(&udta[8..], b"chpl")) else { return out };
    let version = chpl.get(8).copied().unwrap_or(0);
    let mut at = if version == 1 { 16 } else { 12 };
    let Some(&count) = chpl.get(at) else { return out };
    at += 1;
    for _ in 0..count {
        let Some(start) = chpl.get(at..at + 8).map(|b| u64::from_be_bytes(b.try_into().unwrap())) else { break };
        let Some(&len) = chpl.get(at + 8) else { break };
        let Some(title) = chpl.get(at + 9..at + 9 + len as usize) else { break };
        let title = String::from_utf8_lossy(title).into_owned();
        out.push(Chapter { start: from_hns(start.min(i64::MAX as u64) as i64), title });
        at += 9 + len as usize;
    }
    out
}

/// The chapters of an MP4 or MOV file: its `chpl`, else its QuickTime
/// chapter track.
fn mp4(file: &mut BufReader<File>) -> Result<Vec<Chapter>> {
    let length = file.get_ref().metadata()?.len();
    let mut at = 0u64;
    let moov = loop {
        if at + 8 > length {
            return Ok(Vec::new());
        }
        file.seek(SeekFrom::Start(at))?;
        let mut head = [0u8; 16];
        file.read_exact(&mut head[..8])?;
        let mut size = u32::from_be_bytes(head[..4].try_into().unwrap()) as u64;
        let mut header = 8;
        if size == 1 {
            file.read_exact(&mut head[8..])?;
            size = u64::from_be_bytes(head[8..].try_into().unwrap());
            header = 16;
        } else if size == 0 {
            size = length - at;
        }
        if size < header {
            return Ok(Vec::new());
        }
        if &head[4..8] == b"moov" {
            let mut body = vec![0u8; (size - header).min(256 << 20) as usize];
            file.read_exact(&mut body)?;
            break body;
        }
        at += size;
    };
    let found = from_moov(&moov);
    if !found.is_empty() {
        return Ok(found);
    }
    // A track another one names in its `tref`/`chap`.
    let mut chapter_track = None;
    for (_, _, trak) in children(&moov).filter(|(kind, ..)| kind == b"trak") {
        if let Some(chap) = find(&trak[8..], b"tref").and_then(|tref| find(&tref[8..], b"chap")) {
            chapter_track = u32_at(chap, 8);
        }
    }
    let Some(id) = chapter_track else { return Ok(Vec::new()) };
    for (_, _, trak) in children(&moov).filter(|(kind, ..)| kind == b"trak") {
        let body = &trak[8..];
        let Some(tkhd) = find(body, b"tkhd") else { continue };
        if u32_at(tkhd, if tkhd.get(8) == Some(&1) { 28 } else { 20 }) != Some(id) {
            continue;
        }
        let scale = find(body, b"mdia")
            .and_then(|mdia| find(&mdia[8..], b"mdhd"))
            .and_then(|mdhd| u32_at(mdhd, if mdhd.get(8) == Some(&1) { 28 } else { 20 }))
            .filter(|&s| s > 0)
            .unwrap_or(1000);
        let mut out = Vec::new();
        for sample in crate::demuxer::sample_table(body, id, 0) {
            let mut data = vec![0u8; sample.size.min(4096) as usize];
            file.seek(SeekFrom::Start(sample.offset))?;
            if file.read_exact(&mut data).is_err() {
                break;
            }
            let Some(len) = data.get(..2).map(|l| u16::from_be_bytes([l[0], l[1]]) as usize) else { continue };
            let title = crate::subtitle_track::from_tx3g(&data).unwrap_or_else(|| {
                String::from_utf8_lossy(data.get(2..2 + len).unwrap_or_default()).into_owned()
            });
            let hns = (sample.dts as i128 * 10_000_000 / scale as i128) as i64;
            out.push(Chapter { start: from_hns(hns), title });
        }
        return Ok(out);
    }
    Ok(Vec::new())
}

const SEGMENT: u64 = 0x1853_8067;
const CHAPTERS: u32 = 0x1043_A770;
const EDITION: u32 = 0x45B9;
const EDITION_DEFAULT: u32 = 0x45DB;
const ATOM: u32 = 0xB6;
const ATOM_UID: u32 = 0x73C4;
const TIME_START: u32 = 0x91;
const HIDDEN: u32 = 0x98;
const DISPLAY: u32 = 0x80;
const STRING: u32 = 0x85;
const LANGUAGE: u32 = 0x437C;

/// An EBML number at the reader: an ID keeps its marker, a size doesn't and
/// is `u64::MAX` when unknown.
fn vint(file: &mut impl Read, size: bool) -> Result<Option<u64>> {
    let mut first = [0u8];
    if file.read(&mut first)? == 0 {
        return Ok(None);
    }
    let len = first[0].leading_zeros() as usize + 1;
    if len > 8 {
        return Ok(None);
    }
    let mut rest = [0u8; 8];
    file.read_exact(&mut rest[..len - 1])?;
    let mut value = if size { first[0] as u64 & ((1u64 << (8 - len)) - 1) } else { first[0] as u64 };
    for &b in &rest[..len - 1] {
        value = value << 8 | b as u64;
    }
    if size && value == (1u64 << (7 * len)) - 1 {
        return Ok(Some(u64::MAX));
    }
    Ok(Some(value))
}

/// The chapters of a Matroska file: the top-level elements of its segment
/// read until its `Chapters`, clusters skipped by their size.
fn matroska(file: &mut BufReader<File>) -> Result<Vec<Chapter>> {
    let length = file.get_ref().metadata()?.len();
    // The EBML header, then the segment.
    let (Some(_), Some(size)) = (vint(file, false)?, vint(file, true)?) else { return Ok(Vec::new()) };
    file.seek(SeekFrom::Current(size as i64))?;
    let (Some(SEGMENT), Some(_)) = (vint(file, false)?, vint(file, true)?) else { return Ok(Vec::new()) };
    while let Some(id) = vint(file, false)? {
        let Some(size) = vint(file, true)? else { break };
        let at = file.stream_position()?;
        if size == u64::MAX || at + size > length {
            break;
        }
        if id == CHAPTERS as u64 {
            let mut body = vec![0u8; size.min(16 << 20) as usize];
            file.read_exact(&mut body)?;
            return Ok(read_chapters(&body));
        }
        file.seek(SeekFrom::Start(at + size))?;
    }
    Ok(Vec::new())
}

/// Elements of an EBML body: `(id, body)`.
fn elements(data: &[u8]) -> impl Iterator<Item = (u32, &[u8])> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let mut cursor = data.get(at..)?;
        let before = cursor.len();
        let id = vint(&mut cursor, false).ok()??;
        let size = vint(&mut cursor, true).ok()??;
        let header = before - cursor.len();
        let body = data.get(at + header..at + header + usize::try_from(size).ok()?)?;
        at += header + body.len();
        Some((id as u32, body))
    })
}

fn uint(data: &[u8]) -> u64 {
    data.iter().fold(0, |v, &b| v << 8 | b as u64)
}

/// The chapters of a `Chapters` body: its default edition's, else its first's.
fn read_chapters(body: &[u8]) -> Vec<Chapter> {
    let editions: Vec<&[u8]> = elements(body).filter(|(id, _)| *id == EDITION).map(|(_, b)| b).collect();
    let default = editions.iter().find(|e| elements(e).any(|(id, b)| id == EDITION_DEFAULT && uint(b) == 1));
    let Some(edition) = default.or(editions.first()) else { return Vec::new() };
    let mut out = Vec::new();
    for (_, atom) in elements(edition).filter(|(id, _)| *id == ATOM) {
        let (mut start, mut title, mut hidden) = (0u64, String::new(), false);
        for (id, b) in elements(atom) {
            match id {
                TIME_START => start = uint(b),
                HIDDEN => hidden = uint(b) == 1,
                DISPLAY if title.is_empty() => {
                    if let Some((_, s)) = elements(b).find(|(id, _)| *id == STRING) {
                        title = String::from_utf8_lossy(s).trim_end_matches('\0').to_string();
                    }
                }
                _ => {}
            }
        }
        if !hidden {
            out.push(Chapter { start: Duration::from_nanos(start), title });
        }
    }
    out
}

/// A Matroska `Chapters` element of one edition; nothing without chapters.
pub(crate) fn matroska_element(chapters: &[Chapter]) -> Vec<u8> {
    use crate::mkv::{element, text, uint as put};
    if chapters.is_empty() {
        return Vec::new();
    }
    let mut edition = Vec::new();
    put(&mut edition, 0x45BC, 0x7465_6c63);
    for (i, chapter) in chapters.iter().enumerate() {
        let mut atom = Vec::new();
        put(&mut atom, ATOM_UID, 0x7465_6c00_0000 + i as u64 + 1);
        put(&mut atom, TIME_START, chapter.start.as_nanos().min(u64::MAX as u128) as u64);
        let mut display = Vec::new();
        text(&mut display, STRING, &chapter.title);
        text(&mut display, LANGUAGE, "und");
        element(&mut atom, DISPLAY, &display);
        element(&mut edition, ATOM, &atom);
    }
    let mut body = Vec::new();
    element(&mut body, EDITION, &edition);
    let mut out = Vec::new();
    element(&mut out, CHAPTERS, &body);
    out
}

/// The chapters a `Chapters` element holds, for tests.
#[cfg(test)]
pub(crate) fn read_element(element: &[u8]) -> Vec<Chapter> {
    elements(element).find(|(id, _)| *id == CHAPTERS).map_or_else(Vec::new, |(_, b)| read_chapters(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(secs: f64, title: &str) -> Chapter {
        Chapter::new(Duration::from_secs_f64(secs), title)
    }

    #[test]
    fn reads_chapter_files() {
        let simple = "00:00:00 Start\n1:30 Middle part\n# a note\n01:00:02.5 End\n";
        assert_eq!(parse_chapters(simple).unwrap(), vec![at(0.0, "Start"), at(90.0, "Middle part"), at(3602.5, "End")]);
        let meta = ";FFMETADATA1\ntitle=x\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=5000\ntitle=One\n\
                    [CHAPTER]\nTIMEBASE=1/10\nSTART=50\ntitle=Two\n";
        assert_eq!(parse_chapters(meta).unwrap(), vec![at(0.0, "One"), at(5.0, "Two")]);
        assert!(parse_chapters("nonsense here").is_err());
    }

    #[test]
    fn cuts_and_round_trips() {
        let list = vec![at(0.0, "A"), at(10.0, "B"), at(20.0, "C"), at(30.0, "D")];
        let cut = cut(&list, 150_000_000, 250_000_000);
        assert_eq!(cut, vec![at(0.0, "B"), at(5.0, "C")]);
        let back = reverse(&cut, 100_000_000);
        assert_eq!(back, vec![at(0.0, "C"), at(5.0, "B")]);
        assert_eq!(repeat(&back, 100_000_000, 2)[2..], [at(10.0, "C"), at(15.0, "B")]);

        let mut b = crate::mux::Boxes::default();
        let moov = b.open(b"moov");
        let mvhd = b.full(b"mvhd", 0, 0);
        b.close(mvhd);
        b.close(moov);
        let init = with_chapters(&b.data, &list);
        let moov = find(&init, b"moov").unwrap();
        assert_eq!(from_moov(&moov[8..]), list);
        // Again: one `chpl` still.
        let again = with_chapters(&init, &list[..2]);
        assert_eq!(from_moov(&find(&again, b"moov").unwrap()[8..]), list[..2]);
        assert_eq!(read_element(&matroska_element(&list)), list);
    }
}
