//! File tags such as the title, artist and comment: read from MP4, MOV and
//! Matroska, written into MP4 and MOV (`udta`/`meta`/`ilst`, as players read
//! them) and Matroska (the segment's title and its `Tags`). A cover picture
//! goes with them as the `covr` item.
//!
//! Keys are lowercase: `title`, `artist`, `album_artist`, `album`,
//! `comment`, `date`, `genre`, `composer`, `encoder`, `description`,
//! `copyright` and so on. Other keys go into MP4 as freeform items.

use crate::demux::{children, find, u32_at};
use crate::mux::Boxes;

/// Keys and the iTunes-style MP4 items they are written as.
const ITEMS: [(&str, &[u8; 4]); 18] = [
    ("title", b"\xa9nam"),
    ("artist", b"\xa9ART"),
    ("album_artist", b"aART"),
    ("album", b"\xa9alb"),
    ("comment", b"\xa9cmt"),
    ("date", b"\xa9day"),
    ("genre", b"\xa9gen"),
    ("composer", b"\xa9wrt"),
    ("encoder", b"\xa9too"),
    ("description", b"desc"),
    ("copyright", b"cprt"),
    ("grouping", b"\xa9grp"),
    ("lyrics", b"\xa9lyr"),
    ("synopsis", b"ldes"),
    ("show", b"tvsh"),
    ("network", b"tvnn"),
    ("episode_id", b"tven"),
    ("keywords", b"keyw"),
];

/// Freeform items name their key under this.
const FREEFORM: &str = "com.apple.iTunes";

/// `key` as this crate keeps it: lowercase, trimmed.
pub(crate) fn key(key: &str) -> String {
    key.trim().to_ascii_lowercase()
}

/// Sets `key` to `value` in `tags`, replacing it; an empty value removes it.
pub(crate) fn set(tags: &mut Vec<(String, String)>, key: &str, value: &str) {
    let key = self::key(key);
    if key.is_empty() {
        return;
    }
    tags.retain(|(k, _)| *k != key);
    if !value.is_empty() {
        tags.push((key, value.to_string()));
    }
}

/// A `udta` box holding `tags` and `cover` as an iTunes-style `meta`/`ilst`.
fn udta(tags: &[(String, String)], cover: Option<&[u8]>) -> Vec<u8> {
    let mut b = Boxes::default();
    let udta = b.open(b"udta");
    let meta = b.full(b"meta", 0, 0);
    let hdlr = b.full(b"hdlr", 0, 0);
    b.u32(0);
    b.raw(b"mdir");
    b.raw(b"appl");
    b.zeros(8);
    b.u8(0);
    b.close(hdlr);
    let ilst = b.open(b"ilst");
    for (key, value) in tags {
        match ITEMS.iter().find(|(k, _)| k == key) {
            Some((_, code)) => {
                let item = b.open(code);
                data(&mut b, value);
                b.close(item);
            }
            None => {
                let item = b.open(b"----");
                let mean = b.full(b"mean", 0, 0);
                b.raw(FREEFORM.as_bytes());
                b.close(mean);
                let name = b.full(b"name", 0, 0);
                b.raw(key.as_bytes());
                b.close(name);
                data(&mut b, value);
                b.close(item);
            }
        }
    }
    if let Some(cover) = cover {
        let item = b.open(b"covr");
        let data = b.open(b"data");
        b.u32(match image_mime(cover) {
            "image/jpeg" => 13,
            "image/png" => 14,
            "image/bmp" => 27,
            _ => 0,
        });
        b.u32(0);
        b.raw(cover);
        b.close(data);
        b.close(item);
    }
    b.close(ilst);
    b.close(meta);
    b.close(udta);
    b.data
}

/// The MIME type of a picture by its first bytes: JPEG, PNG, BMP, GIF or
/// WebP, else `application/octet-stream`.
pub(crate) fn image_mime(data: &[u8]) -> &'static str {
    if data.starts_with(&[0xff, 0xd8, 0xff]) {
        "image/jpeg"
    } else if data.starts_with(b"\x89PNG") {
        "image/png"
    } else if data.starts_with(b"BM") {
        "image/bmp"
    } else if data.starts_with(b"GIF8") {
        "image/gif"
    } else if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
        "image/webp"
    } else {
        "application/octet-stream"
    }
}

/// The file name extension for a picture's MIME type.
pub(crate) fn image_extension(mime: &str) -> &'static str {
    match mime {
        "image/png" => "png",
        "image/bmp" => "bmp",
        "image/gif" => "gif",
        "image/webp" => "webp",
        _ => "jpg",
    }
}

/// The cover picture of an MP4 or MOV `moov` body: the first `covr` item.
pub(crate) fn cover_from_moov(moov: &[u8]) -> Option<Vec<u8>> {
    let udta = find(moov, b"udta")?;
    let meta = find(&udta[8..], b"meta")?;
    let body = if meta.get(16..20) == Some(b"hdlr") { &meta[12..] } else { &meta[8..] };
    let ilst = find(body, b"ilst")?;
    let covr = find(&ilst[8..], b"covr")?;
    let data = find(&covr[8..], b"data")?;
    data.get(16..).filter(|d| !d.is_empty()).map(<[u8]>::to_vec)
}

/// The cover picture an init segment carries.
pub(crate) fn cover_from_init(init: &[u8]) -> Option<Vec<u8>> {
    find(init, b"moov").and_then(|moov| cover_from_moov(&moov[8..]))
}

/// A `data` box of UTF-8 text.
fn data(b: &mut Boxes, value: &str) {
    let data = b.open(b"data");
    b.u32(1);
    b.u32(0);
    b.raw(value.as_bytes());
    b.close(data);
}

/// `init` (`ftyp` + `moov`) with `tags` in a `udta` at the end of its
/// `moov`, in place of one it had, keeping the cover picture it had; with
/// neither, without a `udta`.
pub(crate) fn with_tags(init: &[u8], tags: &[(String, String)]) -> Vec<u8> {
    with_tags_and_cover(init, tags, cover_from_init(init).as_deref())
}

/// `init` with `tags` and `cover` in a `udta`, in place of one it had.
pub(crate) fn with_tags_and_cover(init: &[u8], tags: &[(String, String)], cover: Option<&[u8]>) -> Vec<u8> {
    let mut out = Vec::with_capacity(init.len() + 256);
    for (kind, _, item) in children(init) {
        if &kind != b"moov" {
            out.extend_from_slice(item);
            continue;
        }
        let mut body: Vec<u8> = Vec::with_capacity(item.len());
        for (kind, _, child) in children(&item[8..]) {
            if &kind != b"udta" {
                body.extend_from_slice(child);
            }
        }
        if !tags.is_empty() || cover.is_some() {
            body.extend_from_slice(&udta(tags, cover));
        }
        out.extend_from_slice(&(body.len() as u32 + 8).to_be_bytes());
        out.extend_from_slice(b"moov");
        out.extend_from_slice(&body);
    }
    out
}

/// The tags of an MP4 or MOV `moov` body: its iTunes-style `ilst`, its
/// QuickTime `mdta` keys and its classic `©xxx` user data.
pub(crate) fn from_moov(moov: &[u8]) -> Vec<(String, String)> {
    let mut tags = Vec::new();
    let Some(udta) = find(moov, b"udta") else { return tags };
    for (kind, _, item) in children(&udta[8..]) {
        match &kind {
            b"meta" => meta(item, &mut tags),
            // QuickTime text: a length, a language, the text.
            [0xa9, ..] => {
                let known = ITEMS.iter().find(|(_, code)| **code == kind).map(|(k, _)| k.to_string());
                let Some(key) = known else { continue };
                let length = item.get(8..10).map_or(0, |l| u16::from_be_bytes([l[0], l[1]]) as usize);
                if let Some(text) = item.get(12..12 + length) {
                    push(&mut tags, key, &String::from_utf8_lossy(text));
                }
            }
            _ => {}
        }
    }
    tags
}

/// Adds a tag that isn't there yet.
fn push(tags: &mut Vec<(String, String)>, key: String, value: &str) {
    let value = value.trim_end_matches('\0');
    if !key.is_empty() && !value.is_empty() && !tags.iter().any(|(k, _)| *k == key) {
        tags.push((key, value.to_string()));
    }
}

/// The items of a `meta` box, a full box in MP4 and a plain one in QuickTime.
fn meta(item: &[u8], tags: &mut Vec<(String, String)>) {
    let body = if item.get(16..20) == Some(b"hdlr") { &item[12..] } else { &item[8..] };
    let handler = find(body, b"hdlr").and_then(|h| h.get(16..20));
    let mut keys = Vec::new();
    if handler == Some(b"mdta")
        && let Some(found) = find(body, b"keys")
    {
        keys = children(found.get(16..).unwrap_or_default())
            .map(|(_, _, key)| {
                let name = String::from_utf8_lossy(key.get(8..).unwrap_or_default()).into_owned();
                let name = name.strip_prefix("com.apple.quicktime.").map(str::to_string).unwrap_or(name);
                self::key(&name)
            })
            .collect();
    }
    let Some(ilst) = find(body, b"ilst") else { return };
    for (kind, _, item) in children(&ilst[8..]) {
        let (mut name, mut text) = (None, None);
        for (part, _, content) in children(&item[8..]) {
            match &part {
                b"name" => name = content.get(12..).map(|n| String::from_utf8_lossy(n).into_owned()),
                b"data" => text = value(content),
                _ => {}
            }
        }
        let Some(text) = text else { continue };
        let key = if handler == Some(b"mdta") {
            keys.get((u32::from_be_bytes(kind) as usize).wrapping_sub(1)).cloned()
        } else if &kind == b"----" {
            name.map(|n| self::key(&n))
        } else {
            ITEMS.iter().find(|(_, code)| **code == kind).map(|(k, _)| k.to_string())
        };
        if let Some(key) = key {
            push(tags, key, &text);
        }
    }
}

/// A `data` box's value as text: UTF-8 or UTF-16, or a big-endian integer.
fn value(data: &[u8]) -> Option<String> {
    let kind = u32_at(data, 8)? & 0x00ff_ffff;
    let bytes = data.get(16..)?;
    match kind {
        1 => Some(String::from_utf8_lossy(bytes).into_owned()),
        2 => {
            let units: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_be_bytes(c)).collect();
            Some(String::from_utf16_lossy(&units))
        }
        21 | 22 if (1..=8).contains(&bytes.len()) => {
            let value = bytes.iter().fold(0u64, |n, &b| n << 8 | b as u64);
            let bits = bytes.len() as u32 * 8;
            let signed = ((value << (64 - bits)) as i64) >> (64 - bits);
            Some(if kind == 21 { signed.to_string() } else { value.to_string() })
        }
        _ => None,
    }
}

/// The tags an init segment this crate wrote carries.
pub(crate) fn from_init(init: &[u8]) -> Vec<(String, String)> {
    find(init, b"moov").map_or_else(Vec::new, |moov| from_moov(&moov[8..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_and_reads_mp4_tags() {
        let mut tags = Vec::new();
        set(&mut tags, "Title", "A trip");
        set(&mut tags, "comment", "first");
        set(&mut tags, "location_name", "Harbour");
        set(&mut tags, "comment", "second");
        set(&mut tags, "artist", "someone");
        set(&mut tags, "artist", "");
        let mut b = Boxes::default();
        let ftyp = b.open(b"ftyp");
        b.raw(b"isom");
        b.close(ftyp);
        let moov = b.open(b"moov");
        let mvhd = b.full(b"mvhd", 0, 0);
        b.close(mvhd);
        let udta = b.open(b"udta");
        b.close(udta);
        b.close(moov);
        let init = with_tags(&b.data, &tags);
        let read = from_init(&init);
        let expected = [("title", "A trip"), ("location_name", "Harbour"), ("comment", "second")];
        assert_eq!(read, expected.map(|(k, v)| (k.into(), v.into())));
        // The old `udta` went: one is left.
        let moov = find(&init, b"moov").unwrap();
        assert_eq!(children(&moov[8..]).filter(|(k, ..)| k == b"udta").count(), 1);
        assert!(from_init(&with_tags(&init, &[])).is_empty());
        assert_eq!(with_tags(&init, &[]).len(), b.data.len() - 8);

        // A cover goes with the tags, and stays when the tags change.
        let jpeg = [0xff, 0xd8, 0xff, 0xe0, 1, 2, 3, 0xff, 0xd9];
        let covered = with_tags_and_cover(&init, &tags, Some(&jpeg));
        assert_eq!(from_init(&covered), from_init(&init));
        assert_eq!(cover_from_init(&covered).as_deref(), Some(&jpeg[..]));
        let retagged = with_tags(&covered, &[("title".into(), "B".into())]);
        assert_eq!(cover_from_init(&retagged).as_deref(), Some(&jpeg[..]));
        assert_eq!(from_init(&retagged), [("title".to_string(), "B".to_string())]);
        assert_eq!(cover_from_init(&with_tags_and_cover(&retagged, &[], None)), None);
    }
}
