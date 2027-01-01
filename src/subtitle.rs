//! Subtitle text: what a subtitle packet says, and SubRip and WebVTT files.

use crate::clock::HNS_PER_SEC;

/// A subtitle format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SubtitleCodec {
    /// UTF-8 text as SubRip keeps it, with its few HTML-like tags
    /// (Matroska `S_TEXT/UTF8`).
    Text,
    /// SubStation Alpha and Advanced SubStation Alpha events, the track's
    /// config holding the script's header (Matroska `S_TEXT/ASS`,
    /// `S_TEXT/SSA`).
    Ass,
    /// WebVTT cues (Matroska `S_TEXT/WEBVTT`, MP4 `wvtt`).
    WebVtt,
    /// 3GPP timed text (MP4 `tx3g`).
    MovText,
    /// Blu-ray presentation graphics (Matroska `S_HDMV/PGS`, MPEG-TS
    /// stream type 0x90), pictures.
    Pgs,
    /// DVD subpictures (Matroska `S_VOBSUB`), pictures.
    VobSub,
    /// DVB subtitles (Matroska `S_DVBSUB`, MPEG-TS), pictures.
    Dvb,
}

impl SubtitleCodec {
    /// Whether the format carries pictures, which
    /// [`SubtitleDecoder`](crate::SubtitleDecoder) reads, not text.
    pub fn is_picture(self) -> bool {
        matches!(self, Self::Pgs | Self::VobSub | Self::Dvb)
    }
}

/// One subtitle and when it shows, in 100 ns units.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cue {
    /// When it appears.
    pub start: i64,
    /// When it goes.
    pub end: i64,
    /// Plain text, lines split by `\n`.
    pub text: String,
}

/// The plain text of one subtitle packet: tags and styling left out, lines
/// split by `\n`. Empty for a packet that clears the screen, and for
/// picture formats.
pub fn subtitle_text(codec: SubtitleCodec, data: &[u8]) -> String {
    match codec {
        SubtitleCodec::Pgs | SubtitleCodec::VobSub | SubtitleCodec::Dvb => String::new(),
        SubtitleCodec::Text => plain(&String::from_utf8_lossy(data)),
        // Matroska keeps the cue's text as it is.
        SubtitleCodec::WebVtt if !is_boxes(data) => plain(&String::from_utf8_lossy(data)),
        SubtitleCodec::WebVtt => {
            // MP4 keeps each cue in a `vttc` box, its text in a `payl`.
            let mut lines = Vec::new();
            for (kind, body) in boxes(data) {
                if kind == *b"vttc" {
                    for (kind, text) in boxes(body) {
                        if kind == *b"payl" {
                            lines.push(plain(&String::from_utf8_lossy(text)));
                        }
                    }
                }
            }
            lines.join("\n")
        }
        SubtitleCodec::Ass => {
            let text = String::from_utf8_lossy(data);
            // ReadOrder, Layer, Style, Name, MarginL, MarginR, MarginV, Effect, Text.
            let event = text.splitn(9, ',').nth(8).unwrap_or(&text);
            ass(event)
        }
        SubtitleCodec::MovText => {
            let Some(length) = data.get(..2).map(|b| u16::from_be_bytes([b[0], b[1]]) as usize) else {
                return String::new();
            };
            let text = data.get(2..2 + length).unwrap_or(&data[2..]);
            let text = match text {
                [0xfe, 0xff, rest @ ..] => {
                    String::from_utf16_lossy(&rest.as_chunks::<2>().0.iter().map(|c| u16::from_be_bytes(*c)).collect::<Vec<_>>())
                }
                _ => String::from_utf8_lossy(text).into_owned(),
            };
            text.replace("\r\n", "\n").replace('\r', "\n").trim().to_string()
        }
    }
}

/// Whether `data` reads as MP4 boxes that fill it exactly.
pub(crate) fn is_boxes(data: &[u8]) -> bool {
    let mut at = 0;
    while at + 8 <= data.len() {
        let size = u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]) as usize;
        if size < 8 || !data[at + 4..at + 8].iter().all(u8::is_ascii_alphanumeric) {
            return false;
        }
        at += size;
    }
    at == data.len() && !data.is_empty()
}

pub(crate) fn boxes(data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let head = data.get(at..at + 8)?;
        let size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        let body = data.get(at + 8..at.checked_add(size)?).filter(|_| size >= 8)?;
        at += size;
        Some(([head[4], head[5], head[6], head[7]], body))
    })
}

/// Text with `<...>` tags left out and the usual entities read.
fn plain(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut tag = false;
    for c in text.chars() {
        match c {
            '<' => tag = true,
            '>' if tag => tag = false,
            _ if !tag => out.push(c),
            _ => {}
        }
    }
    // SubRip files written with ASS habits.
    let out = if out.contains('{') { ass(&out) } else { out };
    out.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", "\u{a0}")
        .replace("&amp;", "&")
        .replace("\r\n", "\n")
        .lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string()
}

/// An ASS event's text: override blocks and drawings left out.
fn ass(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    let mut drawing = false;
    while let Some(c) = chars.next() {
        match c {
            '{' => {
                let block: String = chars.by_ref().take_while(|&c| c != '}').collect();
                // `\p1` and up start a drawing, `\p0` ends it.
                for tag in block.split('\\') {
                    if let Some(level) = tag.strip_prefix('p').filter(|l| !l.is_empty() && l.chars().all(|c| c.is_ascii_digit())) {
                        drawing = level != "0";
                    }
                }
            }
            '\\' if matches!(chars.peek(), Some('N' | 'n')) => {
                chars.next();
                out.push('\n');
            }
            '\\' if chars.peek() == Some(&'h') => {
                chars.next();
                out.push('\u{a0}');
            }
            _ if drawing => {}
            _ => out.push(c),
        }
    }
    out.lines().map(str::trim).collect::<Vec<_>>().join("\n").trim().to_string()
}

/// The cues of a SubRip (`.srt`) or WebVTT (`.vtt`) file, by start.
pub fn parse_subtitles(text: &str) -> Vec<Cue> {
    let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n").replace('\r', "\n");
    let mut cues = Vec::new();
    for block in text.split("\n\n") {
        let mut lines = block.lines().skip_while(|l| l.trim().is_empty());
        // A number or a WebVTT identifier may come before the times.
        let Some(mut first) = lines.next() else { continue };
        if !first.contains("-->") {
            let Some(next) = lines.next() else { continue };
            first = next;
        }
        let Some((start, end)) = first.split_once("-->") else { continue };
        let end = end.split_whitespace().next().unwrap_or("");
        let (Some(start), Some(end)) = (cue_time(start.trim()), cue_time(end)) else { continue };
        let text = plain(&lines.collect::<Vec<_>>().join("\n"));
        if !text.is_empty() && end > start {
            cues.push(Cue { start, end, text });
        }
    }
    cues.sort_by_key(|c| c.start);
    cues
}

/// `hh:mm:ss,mmm`, `hh:mm:ss.mmm` or `mm:ss.mmm`.
pub(crate) fn cue_time(text: &str) -> Option<i64> {
    let (clock, fraction) = text.rsplit_once([',', '.'])?;
    let mut seconds = 0i64;
    for part in clock.split(':') {
        seconds = seconds.checked_mul(60)?.checked_add(part.trim().parse::<i64>().ok()?)?;
    }
    let digits = fraction.trim();
    if digits.is_empty() || digits.len() > 9 || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let fraction = digits.parse::<i64>().ok()? * 10i64.pow(9 - digits.len() as u32) / 100;
    seconds.checked_mul(HNS_PER_SEC)?.checked_add(fraction)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_subrip_and_webvtt() {
        let srt = "\u{feff}1\r\n00:00:01,500 --> 00:00:03,000\r\n<i>Hello</i>\r\nthere\r\n\r\n2\r\n00:01:02,000 --> 00:01:04,250\r\nA &amp; B\r\n";
        let cues = parse_subtitles(srt);
        assert_eq!(cues.len(), 2);
        assert_eq!((cues[0].start, cues[0].end, cues[0].text.as_str()), (15_000_000, 30_000_000, "Hello\nthere"));
        assert_eq!((cues[1].start, cues[1].end, cues[1].text.as_str()), (620_000_000, 642_500_000, "A & B"));

        let vtt = "WEBVTT\n\nintro\n00:01.000 --> 00:02.000 align:start\n<v Bob>Hi</v>\n\n01:00:00.000 --> 01:00:01.000\nLater\n";
        let cues = parse_subtitles(vtt);
        assert_eq!(cues.len(), 2);
        assert_eq!((cues[0].start, cues[0].text.as_str()), (10_000_000, "Hi"));
        assert_eq!(cues[1].start, 36_000_000_000);
    }

    #[test]
    fn reads_packets() {
        assert_eq!(subtitle_text(SubtitleCodec::Text, b"<b>Bold</b> text\n<i>two</i>"), "Bold text\ntwo");
        assert_eq!(
            subtitle_text(SubtitleCodec::Ass, b"3,0,Default,,0,0,0,,{\\an8\\i1}Top\\Nline{\\p1}m 0 0 l 10 10{\\p0} end"),
            "Top\nline end"
        );
        assert_eq!(subtitle_text(SubtitleCodec::MovText, b"\0\x05Hello\0\0\0\x0cstyl"), "Hello");
        assert_eq!(subtitle_text(SubtitleCodec::MovText, b"\0\0"), "");
        let mut vttc = Vec::new();
        let payl = b"Cue <c.yellow>text</c>";
        vttc.extend((8 + 8 + payl.len() as u32).to_be_bytes());
        vttc.extend(b"vttc");
        vttc.extend((8 + payl.len() as u32).to_be_bytes());
        vttc.extend(b"payl");
        vttc.extend(payl);
        assert_eq!(subtitle_text(SubtitleCodec::WebVtt, &vttc), "Cue text");
        assert_eq!(subtitle_text(SubtitleCodec::WebVtt, b"\0\0\0\x08vtte"), "");
        assert_eq!(subtitle_text(SubtitleCodec::WebVtt, b"Plain cue"), "Plain cue");
    }
}
