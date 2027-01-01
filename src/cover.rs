//! Cover pictures in audio files: an ID3v2 tag's `APIC` frame in front of
//! MP3 (ID3v2.2 to 2.4 read, 2.3 written) and FLAC's PICTURE block.

use crate::metadata::image_mime;

/// ID3 and FLAC's number for a front cover.
const FRONT_COVER: u8 = 3;

/// The cover of an ID3v2 tag, `tag` from its `ID3` on: the front cover's
/// picture, else the first picture.
pub(crate) fn from_id3(tag: &[u8]) -> Option<Vec<u8>> {
    if tag.len() < 10 || &tag[..3] != b"ID3" {
        return None;
    }
    let (version, flags) = (tag[3], tag[5]);
    let size = synchsafe(&tag[6..10]) as usize;
    let mut body = tag.get(10..10 + size.min(tag.len() - 10))?.to_vec();
    // Version 2.4 marks it on each frame instead.
    if flags & 0x80 != 0 && version < 4 {
        body = resync(&body);
    }
    let mut at = 0;
    if flags & 0x40 != 0 && version >= 3 {
        let extended = u32::from_be_bytes(body.get(..4)?.try_into().ok()?);
        at = if version == 4 { synchsafe(&body[..4]) as usize } else { extended as usize + 4 };
    }
    let (header, id_len) = if version == 2 { (6, 3) } else { (10, 4) };
    let mut first = None;
    while at + header <= body.len() && body[at] != 0 {
        let id = &body[at..at + id_len];
        let size = match version {
            2 => u32::from_be_bytes([0, body[at + 3], body[at + 4], body[at + 5]]) as usize,
            3 => u32::from_be_bytes(body[at + 4..at + 8].try_into().ok()?) as usize,
            _ => synchsafe(&body[at + 4..at + 8]) as usize,
        };
        let frame_flags = if version >= 3 { u16::from_be_bytes([body[at + 8], body[at + 9]]) } else { 0 };
        let start = at + header;
        let Some(data) = body.get(start..start + size) else { break };
        at = start + size;
        if (version == 2 && id != b"PIC") || (version > 2 && id != b"APIC") {
            continue;
        }
        let mut data = data.to_vec();
        // Compressed or encrypted frames are left out.
        let (compressed, encrypted) = match version {
            3 => (frame_flags & 0x0080 != 0, frame_flags & 0x0040 != 0),
            4 => (frame_flags & 0x0008 != 0, frame_flags & 0x0004 != 0),
            _ => (false, false),
        };
        if compressed || encrypted {
            continue;
        }
        if version == 4 {
            if frame_flags & 0x0001 != 0 {
                data.drain(..4.min(data.len()));
            }
            if frame_flags & 0x0002 != 0 || flags & 0x80 != 0 {
                data = resync(&data);
            }
        }
        let Some((kind, picture)) = apic(&data, version == 2) else { continue };
        if kind == FRONT_COVER {
            return Some(picture.to_vec());
        }
        first.get_or_insert_with(|| picture.to_vec());
    }
    first
}

/// The picture type and picture of an `APIC` frame body, or of a `PIC`.
fn apic(data: &[u8], v22: bool) -> Option<(u8, &[u8])> {
    let encoding = *data.first()?;
    let mut at = 1;
    if v22 {
        at += 3;
    } else {
        at += data.get(at..)?.iter().position(|&b| b == 0)? + 1;
    }
    let kind = *data.get(at)?;
    at += 1;
    // The description ends in one zero byte, or two on a two-byte boundary in UTF-16.
    let rest = data.get(at..)?;
    let end = match encoding {
        1 | 2 => rest.as_chunks::<2>().0.iter().position(|c| c == &[0, 0])? * 2 + 2,
        _ => rest.iter().position(|&b| b == 0)? + 1,
    };
    let picture = rest.get(end..)?;
    (!picture.is_empty()).then_some((kind, picture))
}

fn synchsafe(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0, |n, &b| n << 7 | (b & 0x7f) as u32)
}

/// Undoes unsynchronisation: each 0xff 0x00 back to 0xff.
fn resync(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut last = 0u8;
    for &b in data {
        if !(last == 0xff && b == 0) {
            out.push(b);
        }
        last = b;
    }
    out
}

/// An ID3v2.3 tag holding `cover` as the front cover.
pub(crate) fn id3_tag(cover: &[u8]) -> Vec<u8> {
    let mut frame = vec![0u8];
    frame.extend_from_slice(image_mime(cover).as_bytes());
    frame.extend_from_slice(&[0, FRONT_COVER, 0]);
    frame.extend_from_slice(cover);
    let mut body = b"APIC".to_vec();
    body.extend_from_slice(&(frame.len() as u32).to_be_bytes());
    body.extend_from_slice(&[0, 0]);
    body.extend_from_slice(&frame);
    let size = body.len() as u32;
    let mut tag = b"ID3\x03\x00\x00".to_vec();
    tag.extend((0..4).rev().map(|i| (size >> (7 * i) & 0x7f) as u8));
    tag.extend_from_slice(&body);
    tag
}

/// The picture of a FLAC PICTURE block's body.
pub(crate) fn from_flac_picture(body: &[u8]) -> Option<(u32, Vec<u8>)> {
    let u32_at = |at: usize| body.get(at..at + 4).map(|b| u32::from_be_bytes(b.try_into().unwrap()) as usize);
    let kind = u32_at(0)?;
    let mut at = 8 + u32_at(4)?;
    at += 4 + u32_at(at)?;
    // Width, height, depth and colours.
    at += 16;
    let length = u32_at(at)?;
    let picture = body.get(at + 4..at + 4 + length)?;
    (!picture.is_empty()).then(|| (kind as u32, picture.to_vec()))
}

/// The body of a FLAC PICTURE block holding `cover` as the front cover.
pub(crate) fn flac_picture(cover: &[u8]) -> Vec<u8> {
    let mime = image_mime(cover);
    let (width, height, depth) = size_of(cover).unwrap_or((0, 0, 0));
    let mut body = Vec::with_capacity(cover.len() + 64);
    for value in [FRONT_COVER as u32, mime.len() as u32] {
        body.extend_from_slice(&value.to_be_bytes());
    }
    body.extend_from_slice(mime.as_bytes());
    for value in [0, width, height, depth, 0, cover.len() as u32] {
        body.extend_from_slice(&value.to_be_bytes());
    }
    body.extend_from_slice(cover);
    body
}

/// Width, height and bits per pixel of a JPEG or PNG picture, from its
/// headers.
pub(crate) fn size_of(data: &[u8]) -> Option<(u32, u32, u32)> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") && data.get(12..16) == Some(b"IHDR") {
        let be = |at: usize| u32::from_be_bytes(data[at..at + 4].try_into().unwrap());
        let (bits, colour) = (*data.get(24)? as u32, *data.get(25)?);
        let channels = match colour {
            2 => 3,
            4 => 2,
            6 => 4,
            _ => 1,
        };
        return (data.len() >= 24).then(|| (be(16), be(20), bits * channels));
    }
    if !data.starts_with(&[0xff, 0xd8]) {
        return None;
    }
    let mut at = 2;
    while at + 4 <= data.len() {
        if data[at] != 0xff {
            return None;
        }
        let marker = data[at + 1];
        if marker == 0xff {
            at += 1;
            continue;
        }
        let length = u16::from_be_bytes([data[at + 2], data[at + 3]]) as usize;
        // Start of frame markers, all but DHT, JPG and DAC.
        if matches!(marker, 0xc0..=0xcf) && !matches!(marker, 0xc4 | 0xc8 | 0xcc) {
            let frame = data.get(at + 4..at + 10)?;
            let (height, width) = (u16::from_be_bytes([frame[1], frame[2]]), u16::from_be_bytes([frame[3], frame[4]]));
            return Some((width as u32, height as u32, frame[0] as u32 * frame[5] as u32));
        }
        at += 2 + length;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const JPEG: [u8; 20] = [
        0xff, 0xd8, 0xff, 0xc0, 0, 11, 8, 0, 48, 0, 64, 3, 1, 0x22, 0, 0xff, 0xda, 0, 2, 0xff,
    ];

    #[test]
    fn reads_back_what_it_writes() {
        let tag = id3_tag(&JPEG);
        assert_eq!(from_id3(&tag).as_deref(), Some(&JPEG[..]));
        let block = flac_picture(&JPEG);
        assert_eq!(from_flac_picture(&block), Some((3, JPEG.to_vec())));
        assert_eq!(size_of(&JPEG), Some((64, 48, 24)));
    }

    #[test]
    fn reads_other_tags() {
        // ID3v2.4: a text frame, then a back cover and a front cover, the
        // second unsynchronised with a data length in front, in UTF-16.
        let frame = |id: &[u8], flags: u16, body: &[u8]| {
            let mut f = id.to_vec();
            f.extend((0..4).rev().map(|i| (body.len() as u32 >> (7 * i) & 0x7f) as u8));
            f.extend_from_slice(&flags.to_be_bytes());
            f.extend_from_slice(body);
            f
        };
        let back = [&[0u8][..], b"image/png\0", &[4], b"\0", b"\x89PNG"].concat();
        let description = [0xff, 0xfe, b'a', 0, 0, 0];
        let front = [&[0, 0, 0, 7][..], &[1], b"image/jpeg\0", &[3], &description, &[0xff, 0, 0xd8]].concat();
        let body = [frame(b"TIT2", 0, b"\0Song"), frame(b"APIC", 0, &back), frame(b"APIC", 3, &front)].concat();
        let mut tag = b"ID3\x04\x00\x00".to_vec();
        tag.extend((0..4).rev().map(|i| (body.len() as u32 >> (7 * i) & 0x7f) as u8));
        tag.extend_from_slice(&body);
        assert_eq!(from_id3(&tag), Some(vec![0xff, 0xd8]));
        // ID3v2.2's PIC.
        let pic = [&[0u8][..], b"PNG", &[3], b"\0", b"\x89PNG"].concat();
        let mut v22 = b"ID3\x02\x00\x00\x00\x00\x00".to_vec();
        v22.push((6 + pic.len()) as u8);
        v22.extend_from_slice(b"PIC");
        v22.extend_from_slice(&(pic.len() as u32).to_be_bytes()[1..]);
        v22.extend_from_slice(&pic);
        assert_eq!(from_id3(&v22), Some(b"\x89PNG".to_vec()));
    }

    /// A cover put in MP4, Matroska, MP3 and FLAC reads back as it was, and
    /// stays through copies and conversions between them unless left out.
    #[test]
    fn covers_go_through_files() {
        use crate::output::Container;
        use crate::{Demuxer, PacketRecorder, TrackKind};
        let source = concat!(env!("CARGO_MANIFEST_DIR"), "/src/export/testdata/two_tracks.mp4");
        let dir = std::env::temp_dir().join(format!("telecine-cover-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let art = dir.join("art.jpg");
        let pixels = (0..48 * 32).flat_map(|i: u32| [(i * 5) as u8, (i / 48 * 8) as u8, 90, 255]).collect();
        crate::Picture { width: 48, height: 32, pixels }.save(&art).unwrap();
        let jpeg = std::fs::read(&art).unwrap();
        let cover_of = |name: &str| crate::media::cover(dir.join(name)).unwrap();

        // Copied into MP4 and Matroska with the cover, then copied on without it given.
        let copy = |from: &std::path::Path, name: &str, container: Container, cover: Option<&[u8]>| {
            let mut demuxer = crate::demuxer::open_demuxer(from).unwrap();
            let video = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).unwrap().clone();
            let audio: Vec<_> =
                demuxer.tracks().iter().filter(|t| matches!(t.kind, TrackKind::Audio { .. })).cloned().collect();
            let mut builder = PacketRecorder::builder(&video, audio).file(dir.join(name)).container(container).fps(30);
            if let Some(cover) = cover.or(demuxer.cover()) {
                builder = builder.cover(cover);
            }
            let mut recorder = builder.start().unwrap();
            while let Some(packet) = demuxer.read().unwrap() {
                recorder.write(&packet).unwrap();
            }
            recorder.finish().unwrap();
        };
        copy(source.as_ref(), "a.mp4", Container::Mp4, Some(&jpeg));
        assert_eq!(cover_of("a.mp4").as_deref(), Some(&jpeg[..]));
        copy(&dir.join("a.mp4"), "b.mkv", Container::Mkv, None);
        assert_eq!(cover_of("b.mkv").as_deref(), Some(&jpeg[..]));
        copy(&dir.join("b.mkv"), "c.mov", Container::Mov, None);
        assert_eq!(cover_of("c.mov").as_deref(), Some(&jpeg[..]));

        // The sound alone as MP3 and FLAC, and back.
        crate::save_audio(dir.join("b.mkv"), 0, dir.join("d.mp3")).unwrap();
        assert_eq!(cover_of("d.mp3").as_deref(), Some(&jpeg[..]));
        crate::save_audio(dir.join("d.mp3"), 0, dir.join("e.flac")).unwrap();
        assert_eq!(cover_of("e.flac").as_deref(), Some(&jpeg[..]));
        crate::save_audio(dir.join("e.flac"), 0, dir.join("f.mp3")).unwrap();
        assert_eq!(cover_of("f.mp3").as_deref(), Some(&jpeg[..]));
        // The tag doesn't move the sound: the same length as without it.
        crate::save_audio_with_cover(dir.join("e.flac"), 0, dir.join("g.mp3"), None).unwrap();
        assert_eq!(cover_of("g.mp3"), None);
        let length = |name: &str| Demuxer::open(std::fs::File::open(dir.join(name)).unwrap()).unwrap().duration();
        assert_eq!(length("f.mp3"), length("g.mp3"));
        assert!(length("f.mp3").is_some());
        let size = |name: &str| std::fs::metadata(dir.join(name)).unwrap().len();
        assert!(size("f.mp3") > size("g.mp3") + jpeg.len() as u64);

        // An export keeps the source's, takes another, or leaves it out.
        #[cfg(any(windows, target_os = "macos", target_os = "linux"))]
        {
            use crate::{AudioCodec, Export};
            let sound =
                |name: &str| Export::new(dir.join("a.mp4"), dir.join(name)).no_video().audio_codec(AudioCodec::Flac);
            sound("h.mkv").run(|_| true).unwrap();
            assert_eq!(cover_of("h.mkv").as_deref(), Some(&jpeg[..]));
            sound("i.mp4").cover(b"\x89PNG\r\n\x1a\nnot really".to_vec()).run(|_| true).unwrap();
            assert_eq!(cover_of("i.mp4").as_deref(), Some(&b"\x89PNG\r\n\x1a\nnot really"[..]));
            sound("j.mp4").strip_metadata().run(|_| true).unwrap();
            assert_eq!(cover_of("j.mp4"), None);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
