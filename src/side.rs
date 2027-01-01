//! What files carry beside the video and the sound: subtitle tracks and
//! chapters. They go into the init segment the writer builds and, for
//! subtitles, into each fragment as it passes to the files, so every
//! container's sink finds them where it finds the other tracks.
//!
//! For MP4 and MOV a subtitle track is 3GPP text. For Matroska and WebM it is
//! a sample entry of this crate's own, `tsub`, that only the Matroska writer
//! reads: the format, the flags and the language, and each sample its
//! length in milliseconds before the packet, so cues may overlap.

use std::time::Duration;
#[cfg(test)]
use std::path::Path;

use crate::chapters::{self, Chapter};
use crate::demux::{children, find, u32_at};
use crate::mux::{self, Boxes};
use crate::output::{Container, Fragment};
use crate::subtitle::SubtitleCodec;
use crate::subtitle_track::SubtitleTrack;

/// Subtitle tracks and chapters for a file, times from where it plays.
#[derive(Clone, Debug, Default)]
pub(crate) struct Side {
    pub subtitles: Vec<SubtitleTrack>,
    pub chapters: Vec<Chapter>,
    /// 100 ns an edit list hides at the start, as it does the video's.
    pub trim: i64,
    /// Length of HLS segments, for a playlist target.
    pub hls_segment: Option<Duration>,
}

/// Subtitles' timescale: milliseconds.
const SCALE: u32 = 1000;

/// A subtitle track on its way into the fragments.
struct Placed {
    id: u32,
    track: SubtitleTrack,
    /// Matroska's own entry rather than 3GPP text.
    own: bool,
    /// The next event to write.
    next: usize,
    /// Where the samples written so far end, in milliseconds.
    time: i64,
}

/// [`Side`] as the writer's outputs apply it.
#[derive(Default)]
pub(crate) struct SideWriter {
    tracks: Vec<Placed>,
    chapters: Vec<Chapter>,
    trim_ms: i64,
}

fn ms(hns: i64) -> i64 {
    hns.div_euclid(10_000)
}

/// The byte a format has in `tsub`.
fn code(codec: SubtitleCodec) -> u8 {
    match codec {
        SubtitleCodec::Ass => 1,
        SubtitleCodec::WebVtt => 2,
        SubtitleCodec::Pgs => 3,
        SubtitleCodec::VobSub => 4,
        SubtitleCodec::Dvb => 5,
        _ => 0,
    }
}

/// The format of a `tsub` code.
pub(crate) fn codec_of(code: u8) -> SubtitleCodec {
    match code {
        1 => SubtitleCodec::Ass,
        2 => SubtitleCodec::WebVtt,
        3 => SubtitleCodec::Pgs,
        4 => SubtitleCodec::VobSub,
        5 => SubtitleCodec::Dvb,
        _ => SubtitleCodec::Text,
    }
}

impl SideWriter {
    /// What `container` can carry of `side`; subtitles it can't are left out.
    pub fn new(side: &Side, container: Container) -> Self {
        let own = matches!(container, Container::Mkv | Container::WebM);
        let tracks = side
            .subtitles
            .iter()
            .filter_map(|t| t.for_container(container))
            .filter(|t| !t.is_empty())
            .map(|track| Placed { id: 0, track, own, next: 0, time: 0 })
            .collect();
        let chapters = if container == Container::Ts { Vec::new() } else { side.chapters.clone() };
        Self { tracks, chapters, trim_ms: ms(side.trim.max(0)) }
    }

    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty() && self.chapters.is_empty()
    }

    /// `init` with the subtitle tracks and the chapters.
    pub fn init(&mut self, init: &[u8]) -> Vec<u8> {
        let mut init = match self.chapters.is_empty() {
            true => init.to_vec(),
            false => chapters::with_chapters(init, &self.chapters),
        };
        if self.tracks.is_empty() {
            return init;
        }
        let Some(moov) = find(&init, b"moov") else { return init };
        let body = &moov[8..];
        let traks = children(body).filter(|(kind, ..)| kind == b"trak");
        let tkhds = traks.filter_map(|(_, _, trak)| find(&trak[8..], b"tkhd"));
        let mut last = 0;
        let mut size = (0, 0);
        for tkhd in tkhds {
            let long = tkhd.get(8) == Some(&1);
            last = last.max(u32_at(tkhd, if long { 28 } else { 20 }).unwrap_or(0));
            let (w, h) = (u32_at(tkhd, if long { 96 } else { 84 }), u32_at(tkhd, if long { 100 } else { 88 }));
            if let (Some(w), Some(h)) = (w, h)
                && w > 0
                && size == (0, 0)
            {
                size = (w >> 16, h >> 16);
            }
        }
        for (i, placed) in self.tracks.iter_mut().enumerate() {
            placed.id = last + 1 + i as u32;
        }
        let traks: Vec<u8> = self.tracks.iter().flat_map(|p| trak(p, size, self.trim_ms)).collect();
        let next_id = last + 1 + self.tracks.len() as u32;
        let mut out = Vec::with_capacity(body.len() + traks.len() + 64);
        let mut placed = false;
        for (kind, _, item) in children(body) {
            match &kind {
                b"mvhd" if item.len() >= 108 && item[8] == 0 => {
                    let mut mvhd = item.to_vec();
                    mvhd[104..108].copy_from_slice(&next_id.to_be_bytes());
                    out.extend_from_slice(&mvhd);
                }
                b"mvex" => {
                    if !placed {
                        out.extend_from_slice(&traks);
                        placed = true;
                    }
                    let mut b = Boxes::default();
                    let mvex = b.open(b"mvex");
                    b.raw(&item[8..]);
                    for p in &self.tracks {
                        let trex = b.full(b"trex", 0, 0);
                        b.u32(p.id);
                        b.u32(1);
                        b.u32(0);
                        b.u32(0);
                        b.u32(0);
                        b.close(trex);
                    }
                    b.close(mvex);
                    out.extend_from_slice(&b.data);
                }
                b"udta" if !placed => {
                    out.extend_from_slice(&traks);
                    placed = true;
                    out.extend_from_slice(item);
                }
                _ => out.extend_from_slice(item),
            }
        }
        if !placed {
            out.extend_from_slice(&traks);
        }
        let mut rebuilt = Vec::with_capacity(init.len() + traks.len() + 64);
        for (kind, _, item) in children(&init) {
            if &kind == b"moov" {
                rebuilt.extend_from_slice(&(out.len() as u32 + 8).to_be_bytes());
                rebuilt.extend_from_slice(b"moov");
                rebuilt.extend_from_slice(&out);
            } else {
                rebuilt.extend_from_slice(item);
            }
        }
        init = rebuilt;
        init
    }

    /// Adds the subtitles that start before the fragment's end to it, with
    /// the gaps before them.
    pub fn fragment(&mut self, fragment: &mut Fragment) {
        if self.tracks.is_empty() || fragment.moof_len < 8 || fragment.data.len() < fragment.moof_len + 8 {
            return;
        }
        let end = fragment.end;
        let trim = self.trim_ms;
        let mut parts: Vec<Part> = Vec::new();
        for p in &mut self.tracks {
            let first = p.time;
            let mut samples = Vec::new();
            let events = p.track.events();
            while let Some(event) = events.get(p.next).filter(|e| e.start < end) {
                let start = (ms(event.start) + trim).max(p.time);
                let stop = ms(event.end) + trim;
                let next = events.get(p.next + 1).map(|e| ms(e.start) + trim);
                p.next += 1;
                // 3GPP text can't overlap: a cue ends where the next starts.
                let shown = match (p.own, next) {
                    (_, Some(next)) if stop <= start => next - start,
                    (false, Some(next)) => stop.min(next) - start,
                    _ => stop - start,
                };
                if shown <= 0 && !p.own {
                    continue;
                }
                if start > p.time {
                    let gap = if p.own { Vec::new() } else { vec![0, 0] };
                    samples.push(((start - p.time) as u32, gap));
                    p.time = start;
                }
                let data = if p.own {
                    let mut data = ((stop - start).max(0) as u32).to_be_bytes().to_vec();
                    data.extend_from_slice(&event.data);
                    data
                } else {
                    event.data.clone()
                };
                let shown = shown.max(0);
                samples.push((shown as u32, data));
                p.time += shown;
            }
            if !samples.is_empty() {
                parts.push((p.id, first, samples));
            }
        }
        if !parts.is_empty() {
            append(fragment, &parts);
        }
    }
}

/// A subtitle track's `trak`.
fn trak(p: &Placed, (width, height): (u32, u32), trim_ms: i64) -> Vec<u8> {
    let track = &p.track;
    let mut b = Boxes::default();
    let trak = b.open(b"trak");
    // Enabled when it plays by default; a group of its own.
    mux::tkhd(&mut b, p.id, if track.is_default() { 3 } else { 2 }, 2, false, width, height);
    if trim_ms > 0 {
        mux::edit(&mut b, trim_ms as u32);
    }
    let mdia = b.open(b"mdia");
    let mdhd = b.full(b"mdhd", 0, 0);
    b.u32(0);
    b.u32(0);
    b.u32(SCALE);
    b.u32(0);
    b.u16(language_code(track.language_code()));
    b.u16(0);
    b.close(mdhd);
    mux::hdlr(&mut b, if p.own { b"subt" } else { b"sbtl" }, track.title().unwrap_or("SubtitleHandler"));
    let minf = b.open(b"minf");
    let nmhd = b.full(b"nmhd", 0, 0);
    b.close(nmhd);
    mux::dinf(&mut b);
    let stbl = b.open(b"stbl");
    let stsd = b.full(b"stsd", 0, 0);
    b.u32(1);
    if p.own {
        let entry = b.open(b"tsub");
        b.zeros(6);
        b.u16(1);
        b.u8(code(track.codec()));
        b.u8(track.is_default() as u8 | (track.is_forced() as u8) << 1);
        if let Some(language) = track.language_code() {
            let tlng = b.open(b"tlng");
            b.raw(language.as_bytes());
            b.close(tlng);
        }
        if !track.config().is_empty() {
            let tcpr = b.open(b"tcpr");
            b.raw(track.config());
            b.close(tcpr);
        }
        b.close(entry);
    } else {
        let entry = b.open(b"tx3g");
        b.zeros(6);
        b.u16(1);
        // Display flags; centred at the bottom; no background.
        b.u32(0);
        b.u8(1);
        b.u8(0xff);
        b.u32(0);
        // The default text box, then the default style: font 1, 18 pixels, opaque white.
        b.zeros(8);
        b.u16(0);
        b.u16(0);
        b.u16(1);
        b.u8(0);
        b.u8(18);
        b.u32(0xffff_ffff);
        let ftab = b.open(b"ftab");
        b.u16(1);
        b.u16(1);
        // The font players and converters take as the default.
        b.u8(5);
        b.raw(b"Arial");
        b.close(ftab);
        b.close(entry);
    }
    b.close(stsd);
    mux::empty_tables(&mut b);
    b.close(stbl);
    b.close(minf);
    b.close(mdia);
    if let Some(title) = track.title() {
        let udta = b.open(b"udta");
        let name = b.open(b"name");
        b.raw(title.as_bytes());
        b.close(name);
        b.close(udta);
    }
    b.close(trak);
    b.data
}

/// An ISO 639-2 code packed as `mdhd` keeps it; `und` for anything else.
fn language_code(language: Option<&str>) -> u16 {
    let code = language.filter(|l| l.len() == 3 && l.bytes().all(|c| c.is_ascii_lowercase())).unwrap_or("und");
    code.bytes().fold(0u16, |v, c| v << 5 | (c - 0x60) as u16)
}

/// One track's samples for a fragment: the track, the first sample's
/// time and each sample's duration and bytes.
type Part = (u32, i64, Vec<(u32, Vec<u8>)>);

/// `fragment` with a `traf` for each part at the end of its `moof` and the
/// samples at the end of its `mdat`.
fn append(fragment: &mut Fragment, parts: &[Part]) {
    let moof_len = fragment.moof_len;
    let old_data = fragment.data.len() - moof_len - 8;
    let mut b = Boxes::default();
    // Where each new `trun`'s data offset goes, and the bytes before its samples.
    let mut offsets = Vec::new();
    let mut tfdts = Vec::new();
    let mut added = 0usize;
    for (track, first, samples) in parts {
        let traf = b.open(b"traf");
        let tfhd = b.full(b"tfhd", 0, 0x02_0000);
        b.u32(*track);
        b.close(tfhd);
        let tfdt = b.full(b"tfdt", 1, 0);
        tfdts.push((b.data.len(), *track));
        b.u64((*first).max(0) as u64);
        b.close(tfdt);
        let trun = b.full(b"trun", 0, 0x0001 | 0x0100 | 0x0200);
        b.u32(samples.len() as u32);
        offsets.push((b.data.len(), added));
        b.u32(0);
        for (duration, data) in samples {
            b.u32(*duration);
            b.u32(data.len() as u32);
            added += data.len();
        }
        b.close(trun);
        b.close(traf);
    }
    let grow = b.data.len();
    let new_moof = moof_len + grow;
    let mut data = Vec::with_capacity(fragment.data.len() + grow + added);
    data.extend_from_slice(&fragment.data[..moof_len]);
    data[..4].copy_from_slice(&(new_moof as u32).to_be_bytes());
    // The old samples moved by what the `moof` grew.
    for (kind, at, traf) in children(&fragment.data[8..moof_len]) {
        if &kind != b"traf" {
            continue;
        }
        for (kind, inner, trun) in children(&traf[8..]) {
            if &kind == b"trun" && u32_at(trun, 8).is_some_and(|f| f & 1 != 0) && trun.len() >= 20 {
                let pos = 8 + at + 8 + inner + 16;
                let value = u32_at(&data, pos).unwrap_or(0) as usize + grow;
                data[pos..pos + 4].copy_from_slice(&(value as u32).to_be_bytes());
            }
        }
    }
    for (at, before) in offsets {
        let value = (new_moof + 8 + old_data + before) as u32;
        b.data[at..at + 4].copy_from_slice(&value.to_be_bytes());
    }
    for (at, track) in tfdts {
        fragment.times.push((moof_len + at, SCALE, track));
    }
    data.extend_from_slice(&b.data);
    data.extend_from_slice(&((8 + old_data + added) as u32).to_be_bytes());
    data.extend_from_slice(b"mdat");
    data.extend_from_slice(&fragment.data[moof_len + 8..]);
    for (_, _, samples) in parts {
        for (_, sample) in samples {
            data.extend_from_slice(sample);
        }
    }
    fragment.data = data;
    fragment.moof_len = new_moof;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demuxer::open_demuxer;
    use crate::join::tests::scratch;
    use crate::join::{parts, Parts};
    use crate::{Chapter, PacketRecorder};

    const SRT: &str = "1\n00:00:00,200 --> 00:00:00,800\n<i>Hello</i> there\n\n\
                       2\n00:00:01,000 --> 00:00:01,500\nA & <b>bold</b>\nsecond line\n\n";

    /// Copies the test file `name` into `target` with `side`.
    fn write(name: &str, target: &Path, container: Container, side: &Side, trim: i64) {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/demuxer/testdata").join(name);
        let mut demuxer = open_demuxer(&source).unwrap();
        let Parts { video, audio } = parts(&demuxer).unwrap();
        let mut builder = PacketRecorder::builder(&video, audio).file(target).container(container).fps(25);
        builder = builder.chapters(side.chapters.clone());
        for track in &side.subtitles {
            builder = builder.subtitle(track.clone());
        }
        if let Some(length) = side.hls_segment {
            builder = builder.hls_segment(length);
        }
        let mut recorder = builder.trim(trim).start().unwrap();
        while let Some(packet) = demuxer.read().unwrap() {
            recorder.write(&packet).unwrap();
        }
        recorder.finish().unwrap();
    }

    fn srt(dir: &Path) -> SubtitleTrack {
        let path = dir.join("in.srt");
        std::fs::write(&path, SRT.replace('\n', "\r\n")).unwrap();
        SubtitleTrack::open(&path).unwrap()
    }

    #[test]
    fn writes_subtitles_and_chapters() {
        let dir = scratch("side");
        let ass = "[Script Info]\nScriptType: v4.00+\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, \
                   MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:00.50,0:00:01.20,Default,,0,0,0,,{\\i1}Hi{\\i0}\n";
        std::fs::write(dir.join("in.ass"), ass).unwrap();
        let chapters = vec![Chapter::new(Duration::ZERO, "Start"), Chapter::new(Duration::from_millis(1200), "Later")];
        let side = Side {
            subtitles: vec![
                srt(&dir).language("eng").default(true),
                SubtitleTrack::open(dir.join("in.ass")).unwrap().language("fre").forced(true),
            ],
            chapters: chapters.clone(),
            ..Side::default()
        };
        let outputs = [Container::Mkv, Container::Mp4, Container::Mov, Container::Ts];
        for (name, container) in ["out.mkv", "out.mp4", "out.mov", "out.ts"].into_iter().zip(outputs) {
            let path = dir.join(name);
            write("h264_aac.flv", &path, container, &side, 0);
            let read = SubtitleTrack::from_file(&path).unwrap();
            if container == Container::Ts {
                assert!(read.is_empty() && crate::chapters(&path).unwrap().is_empty(), "{name}");
                continue;
            }
            assert_eq!(read.len(), 2, "{name}");
            assert_eq!(read[0].to_srt().unwrap(), SRT, "{name}");
            assert_eq!(read[0].language_code(), Some("eng"), "{name}");
            let second = read[1].cues();
            let first = (second[0].start, second[0].end, second[0].text.as_str());
            assert_eq!(first, (5_000_000, 12_000_000, "Hi"), "{name}");
            assert_eq!(read[1].language_code(), Some("fre"), "{name}");
            if container == Container::Mkv {
                assert_eq!(read[1].codec(), SubtitleCodec::Ass);
                assert!(String::from_utf8_lossy(read[1].config()).contains("ScriptType: v4.00+"));
            }
            assert_eq!(crate::chapters(&path).unwrap(), chapters, "{name}");
        }
        // Matroska's flags.
        let mkv = std::fs::read(dir.join("out.mkv")).unwrap();
        assert!(mkv.windows(4).any(|w| w == [0x55, 0xAA, 0x81, 0x01]), "forced flag");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn copies_picture_subtitles_into_matroska() {
        use crate::subtitle_track::Event;
        let dir = scratch("side-pictures");
        // Packets as they are: PGS display sets, VobSub with its index.
        let event = |ms: i64, data: &[u8]| Event { start: ms * 10_000, end: ms * 10_000, data: data.to_vec() };
        let sets = vec![event(300, b"\x16set one"), event(900, b"\x80end")];
        let pgs = SubtitleTrack::pictures(SubtitleCodec::Pgs, Vec::new(), sets);
        let idx = b"# VobSub index file, v7\nsize: 720x480\n".to_vec();
        let vobsub = SubtitleTrack::pictures(SubtitleCodec::VobSub, idx.clone(), vec![event(500, b"\0\x10spu")]);
        let side = Side { subtitles: vec![pgs.clone().language("ger"), vobsub.clone()], ..Side::default() };
        let path = dir.join("pictures.mkv");
        write("h264_aac.flv", &path, Container::Mkv, &side, 0);
        let read = SubtitleTrack::from_file(&path).unwrap();
        assert_eq!(read.len(), 2);
        assert_eq!((read[0].codec(), read[0].language_code()), (SubtitleCodec::Pgs, Some("ger")));
        assert_eq!(read[0].events(), pgs.events());
        assert_eq!((read[1].codec(), read[1].config()), (SubtitleCodec::VobSub, &idx[..]));
        assert_eq!(read[1].events(), vobsub.events());
        // MP4 can't carry them.
        let path = dir.join("pictures.mp4");
        write("h264_aac.flv", &path, Container::Mp4, &side, 0);
        assert!(SubtitleTrack::from_file(&path).unwrap().is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn cuts_at_the_start_of_a_copy() {
        let dir = scratch("side-cut");
        // An MP4 copy that plays from 0.6 s: its edit list hides what is before.
        let cut = |t: SubtitleTrack| t.cut(Duration::from_millis(600)..Duration::from_secs(10));
        let chapters = [Chapter::new(Duration::ZERO, "A"), Chapter::new(Duration::from_secs(1), "B")];
        let side = Side {
            subtitles: vec![cut(srt(&dir))],
            chapters: crate::chapters::cut(&chapters, 6_000_000, i64::MAX),
            ..Side::default()
        };
        for (name, container, trim) in [("cut.mp4", Container::Mp4, 6_000_000), ("cut.mkv", Container::Mkv, 0)] {
            let path = dir.join(name);
            write("h264_aac.flv", &path, container, &side, trim);
            let read = SubtitleTrack::from_file(&path).unwrap();
            let cues = read[0].cues();
            let times: Vec<(i64, i64)> = cues.iter().map(|c| (c.start, c.end)).collect();
            assert_eq!(times, [(0, 2_000_000), (4_000_000, 9_000_000)], "{name}");
            let found = crate::chapters(&path).unwrap();
            let want = [Chapter::new(Duration::ZERO, "A"), Chapter::new(Duration::from_millis(400), "B")];
            assert_eq!(found, want, "{name}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn packs_languages() {
        assert_eq!(language_code(Some("eng")), 0x15c7);
        assert_eq!(language_code(None), 0x55c4);
        assert_eq!(language_code(Some("en")), 0x55c4);
    }
}
