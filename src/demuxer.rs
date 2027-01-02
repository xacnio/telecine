//! Packets from a stream as it arrives: MPEG-TS (HLS segments, broadcasts),
//! MP4 and MOV, fragmented (HLS and DASH segments, live recordings) or not,
//! WebM or Matroska, MPEG program streams (`.mpg`, `.vob`), AVI, FLV, and
//! bare MP3, AAC (ADTS) and MPEG video files, read from any
//! [`Read`] without seeking; or from a file that seeks, with seeking to a
//! time.

mod avi;
#[cfg(all(test, windows))]
mod compare;
mod elementary;
mod flv;
mod lossless;
mod ogg;
mod ps;
mod webm;

pub(crate) use elementary::mpeg_length;
pub(crate) use lossless::{pcm_config, pcm_format};
pub(crate) use webm::opus_length;

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Seek, SeekFrom};

use crate::bitstream::nal_units;
use crate::clock::HNS_PER_SEC;
use crate::demux::{self, children, find, u32_at, Media};
use crate::codec::AudioCodec;
use crate::subtitle::SubtitleCodec;
use crate::error::{Error, Result};
use crate::{h264, hevc, VideoCodec};

/// What a track carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrackKind {
    /// A video track.
    Video {
        /// The codec.
        codec: VideoCodec,
        /// Visible width, 0 while the stream hasn't said.
        width: u32,
        /// Visible height, 0 while the stream hasn't said.
        height: u32,
    },
    /// An audio track.
    Audio {
        /// The codec; MPEG audio of any layer shows as MP3.
        codec: AudioCodec,
        /// 0 while the stream hasn't said.
        sample_rate: u32,
        /// 0 while the stream hasn't said.
        channels: u16,
    },
    /// A subtitle track; [`subtitle_text`](crate::subtitle_text) reads the
    /// packets of text formats, [`SubtitleDecoder`](crate::SubtitleDecoder)
    /// those of picture formats.
    Subtitle {
        /// The format.
        codec: SubtitleCodec,
    },
}

/// A track of the stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Track {
    /// The MP4 or Matroska track number, the MPEG-TS PID, an AVI stream's
    /// number plus one, an FLV track's place in the order tracks came, or 1
    /// for a bare audio file.
    pub id: u32,
    /// What it carries.
    pub kind: TrackKind,
    /// The decoder configuration: `avcC`, `hvcC` or `av1C` for MP4 and
    /// Matroska video (give it to
    /// [`VideoDecoder::configure`](crate::VideoDecoder::configure)), the
    /// `AudioSpecificConfig` for AAC, `OpusHead` for Opus, the three headers
    /// in Xiph lacing for Vorbis, the magic cookie for ALAC. MPEG-1 and
    /// MPEG-2 video: the sequence header and its extensions, MPEG audio: the
    /// first frame's 4-byte header, either filled in once the first packet
    /// is read if the container doesn't give it. ProRes: the profile's
    /// four-character code (`apco`, `apcs`, `apcn`, `apch`, `ap4h` or
    /// `ap4x`). Empty for MPEG-TS H.264 and HEVC and for VP9, whose decoders
    /// need none.
    pub config: Vec<u8>,
    /// ISO 639-2 language code, when the stream gives one.
    pub language: Option<String>,
    /// Where the sound starts, in 100 ns units on the packets' clock, when
    /// the stream says decoded audio before it is encoder priming (an MP4
    /// edit list, the encoder delay of an MP3 LAME tag).
    /// [`AudioDecoder::for_track`](crate::AudioDecoder::for_track) leaves
    /// that out.
    pub audio_start: Option<i64>,
    /// Where the sound ends, when the stream says decoded audio after it is
    /// encoder padding (an MP3 LAME tag).
    pub audio_end: Option<i64>,
}

impl Track {
    /// MPEG audio's layer, 1 to 3 (MP3 is layer 3, MP2 layer 2), once the
    /// first frame was read: all show as [`AudioCodec::Mp3`].
    pub fn mpeg_audio_layer(&self) -> Option<u8> {
        match self.kind {
            TrackKind::Audio { codec: AudioCodec::Mp3, .. } => match self.config.get(1).map(|b| (b >> 1) & 3) {
                Some(layer @ 1..=3) => Some(4 - layer),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether MPEG video is MPEG-1 rather than MPEG-2, once its sequence
    /// header was read: both show as [`VideoCodec::Mpeg2`].
    pub fn is_mpeg1_video(&self) -> Option<bool> {
        match self.kind {
            TrackKind::Video { codec: VideoCodec::Mpeg2, .. } if !self.config.is_empty() => {
                Some(crate::mpeg2::is_mpeg1(&self.config))
            }
            _ => None,
        }
    }
}

/// One coded frame of a track.
#[derive(Clone, Debug)]
pub struct Packet {
    /// [`Track::id`] of its track.
    pub track: u32,
    /// MPEG-TS video: an Annex B access unit. MP4, Matroska and FLV video:
    /// length-prefixed NAL units as `config` says. AVI: either, as `config`
    /// says (empty for Annex B). VP8: a frame. VP9: a
    /// frame or a superframe. MPEG-1 and MPEG-2 video: a coded frame with
    /// the headers before it. AAC: one raw frame without an ADTS header.
    pub data: Vec<u8>,
    /// Presentation time in 100 ns units, on the stream's own clock: MPEG-TS
    /// times wrap no more, so they only grow.
    pub pts: i64,
    /// Decoding time in 100 ns units. Matroska and WebM keep none: there
    /// it is `pts`, and packets come in decoding order.
    pub dts: i64,
    /// In 100 ns units, 0 when the stream doesn't say.
    pub duration: i64,
    /// Decoding can start here. Every audio packet is one.
    pub keyframe: bool,
    /// The stream's clock jumps here (an MPEG-TS discontinuity, such as a
    /// splice): times before don't relate to times from here on.
    pub discontinuity: bool,
}

/// Reads packets from MPEG-TS, MPEG-PS, MP4, MOV, WebM, Matroska, AVI, FLV
/// or a bare MP3, AAC (ADTS) or MPEG-1/MPEG-2 video file, told apart by the
/// first bytes.
///
/// Over a plain [`Read`], an MP4 whose `moov` comes after the media is held
/// in memory until the `moov` arrives; [`Demuxer::open`] reads it in place.
///
/// ```no_run
/// # fn run(segments: impl std::io::Read) -> telecine::Result<()> {
/// let mut demuxer = telecine::Demuxer::new(segments)?;
/// for track in demuxer.tracks() {
///     println!("{} {:?}", track.id, track.kind);
/// }
/// while let Some(packet) = demuxer.read()? {
///     // packet.track, packet.data, packet.pts ...
/// }
/// # Ok(()) }
/// ```
pub struct Demuxer<R: Read> {
    input: Input<R>,
    format: Format,
    tracks: Vec<Track>,
    version: u32,
    queue: VecDeque<Packet>,
    ended: bool,
    /// What to leave out after a seek that landed before the keyframe.
    skip: Option<Skip>,
}

/// Packets read past after a seek of MPEG-TS or Matroska, which goes on from
/// a little before the keyframe so the sound around it comes too.
#[derive(Clone, Copy)]
struct Skip {
    track: u32,
    key: i64,
    found: bool,
}

impl Skip {
    fn drops(&mut self, packet: &Packet) -> bool {
        if packet.track == self.track {
            if !self.found && packet.keyframe && packet.pts >= self.key {
                self.found = true;
            }
            return !self.found;
        }
        // Other tracks start with the frame that plays at the keyframe.
        if packet.duration > 0 { packet.pts + packet.duration <= self.key } else { packet.pts < self.key }
    }
}

/// Keyframes of one track noted while scanning for a seek: their time and
/// where to read from to get them.
#[derive(Default)]
struct Keys {
    track: Option<u32>,
    found: Vec<(i64, u64)>,
}

impl Keys {
    fn note(&mut self, track: u32, time: i64, at: u64) {
        if self.track == Some(track) {
            self.found.push((time, at));
        }
    }
}

/// How far a seek reads looking for a keyframe.
const SCAN: u64 = 64 << 20;

enum Format {
    Ts(Box<Ts>),
    Mp4(Box<Mp4>),
    Mkv(Box<webm::Mkv>),
    Audio(Box<elementary::Elementary>),
    Wav(Box<lossless::Wav>),
    Flac(Box<lossless::Flac>),
    Ogg(Box<ogg::Ogg>),
    /// MPEG program streams and bare MPEG video.
    Ps(Box<ps::Ps>),
    Avi(Box<avi::Avi>),
    Flv(Box<flv::Flv>),
}

/// How far [`Demuxer::new`] reads ahead for the tracks' sizes and formats.
const LOOK_AHEAD: u64 = 8 << 20;

impl<R: Read> Demuxer<R> {
    /// Reads until the tracks are known: the PMT and the first frames of
    /// MPEG-TS, the `moov` of MP4, the tracks of WebM. Packets read on the
    /// way are kept.
    pub fn new(reader: R) -> Result<Self> {
        let mut input = Input { reader, prefix: Vec::new(), at: 0, position: 0, seek: None, length: None };
        let mut head = vec![0u8; TS_PACKET * 2];
        let got = input.fill(&mut head)?;
        head.truncate(got);
        let ts = head.first() == Some(&0x47) && (got < TS_PACKET * 2 || head[TS_PACKET] == 0x47);
        let mp4 = head.get(4..8).is_some_and(|kind| {
            matches!(kind, b"ftyp" | b"styp" | b"moov" | b"moof" | b"sidx" | b"free" | b"emsg" | b"prft" | b"mdat")
        });
        let mkv = head.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]);
        let format = if ts {
            Format::Ts(Box::default())
        } else if mp4 {
            Format::Mp4(Box::default())
        } else if mkv {
            Format::Mkv(Box::default())
        } else if avi::is_avi(&head) {
            Format::Avi(Box::default())
        } else if flv::is_flv(&head) {
            Format::Flv(Box::default())
        } else if ps::is_program(&head) {
            Format::Ps(Box::new(ps::Ps::new(false)))
        } else if ps::is_video(&head) {
            Format::Ps(Box::new(ps::Ps::new(true)))
        } else if lossless::is_wav(&head) && elementary::dts_in_wav(&head).is_none() {
            Format::Wav(Box::new(lossless::Wav::new()))
        } else if lossless::is_flac(&head) {
            Format::Flac(Box::new(lossless::Flac::new()))
        } else if ogg::is_ogg(&head) {
            Format::Ogg(Box::new(ogg::Ogg::new()))
        } else if elementary::detect(&head) || elementary::dts_in_wav(&head).is_some() {
            Format::Audio(Box::new(elementary::Elementary::new(&head)))
        } else {
            return Err(Error::Unsupported(
                "the stream is none of MPEG-TS, MPEG-PS, MP4, WebM, AVI, FLV, Ogg, MPEG video, MP3, AAC, AC-3, DTS, WAV or FLAC"
                    .into(),
            ));
        };
        // The bytes looked at are handed out again from the start.
        input.prefix = head;
        input.position = 0;
        let mut demuxer = Self { input, format, tracks: Vec::new(), version: 0, queue: VecDeque::new(), ended: false, skip: None };
        while !demuxer.known() && !demuxer.ended && demuxer.input.position < LOOK_AHEAD {
            demuxer.step()?;
        }
        // Matroska's tags come after its tracks, before the first cluster.
        while matches!(&demuxer.format, Format::Mkv(mkv) if !mkv.in_cluster)
            && !demuxer.ended
            && demuxer.input.position < LOOK_AHEAD
        {
            demuxer.step()?;
        }
        // AC-3 and DTS take their config from a first frame.
        while !matches!(demuxer.format, Format::Mp4(_))
            && unlearned(&demuxer.tracks, &demuxer.queue)
            && !demuxer.ended
            && demuxer.input.position < LOOK_AHEAD
        {
            demuxer.step()?;
        }
        for packet in &demuxer.queue {
            learn(&mut demuxer.tracks, packet);
        }
        Ok(demuxer)
    }

    /// The tracks found so far.
    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    /// How long the media plays, in 100 ns units, when the container says:
    /// the `mvhd` (or `mehd`) of MP4 and MOV, the duration of Matroska, the
    /// Xing or VBRI frame count of an MP3; for MPEG-TS opened with
    /// [`open`](Self::open), from its first and last times. `None` for
    /// streams.
    pub fn duration(&self) -> Option<i64> {
        match &self.format {
            Format::Ts(ts) => ts.duration,
            Format::Mp4(mp4) => mp4.duration,
            Format::Mkv(mkv) => mkv.duration(),
            Format::Audio(audio) => audio.duration,
            Format::Wav(wav) => wav.duration,
            Format::Flac(flac) => flac.duration,
            Format::Ogg(ogg) => ogg.duration,
            Format::Ps(ps) => ps.duration,
            Format::Avi(avi) => avi.duration,
            Format::Flv(flv) => flv.duration,
        }
    }

    /// The file's tags, such as its title, artist or comment, with lowercase
    /// keys (`title`, `artist`, `comment`, `date`, `encoder`, ...): from the
    /// `udta` of MP4 and MOV (iTunes-style items, QuickTime keys and user
    /// data), from the segment title and the tags of Matroska and WebM for
    /// the whole file; an MPEG-TS service's name (as `title`) and provider
    /// (`service_provider`). Empty for other formats.
    pub fn metadata(&self) -> &[(String, String)] {
        match &self.format {
            Format::Mp4(mp4) => &mp4.metadata,
            Format::Mkv(mkv) => &mkv.metadata,
            Format::Ts(ts) => &ts.metadata,
            _ => &[],
        }
    }

    /// The file's cover picture, as its bytes (JPEG or PNG, as the file
    /// holds it): the `covr` item of MP4 and MOV, the picture attached to
    /// Matroska (the one named `cover`, else the first picture), the
    /// `APIC` of an MP3's ID3v2 tag or the PICTURE block of FLAC, the front
    /// cover where there are several. `None` for other formats.
    pub fn cover(&self) -> Option<&[u8]> {
        match &self.format {
            Format::Mp4(mp4) => mp4.cover.as_deref(),
            Format::Mkv(mkv) => mkv.cover.as_deref(),
            Format::Audio(audio) => audio.cover.as_deref(),
            Format::Flac(flac) => flac.cover.as_deref(),
            _ => None,
        }
    }

    /// Goes up whenever [`tracks`](Self::tracks) changes: a new PMT or
    /// `moov`, or a size or format learned from the stream.
    pub fn tracks_version(&self) -> u32 {
        self.version
    }

    /// The next packet, or `None` at the end of the stream.
    pub fn read(&mut self) -> Result<Option<Packet>> {
        loop {
            if let Some(packet) = self.queue.pop_front() {
                if let Some(skip) = &mut self.skip {
                    if skip.drops(&packet) {
                        continue;
                    }
                    if skip.found && packet.pts > skip.key + 5 * HNS_PER_SEC {
                        self.skip = None;
                    }
                }
                learn(&mut self.tracks, &packet);
                return Ok(Some(packet));
            }
            if self.ended || !self.step()? {
                return Ok(None);
            }
        }
    }

    /// Whether every track's kind is complete.
    fn known(&self) -> bool {
        let complete = |t: &Track| match t.kind {
            TrackKind::Video { width, .. } => width > 0,
            TrackKind::Audio { sample_rate, .. } => sample_rate > 0,
            TrackKind::Subtitle { .. } => true,
        };
        match &self.format {
            Format::Ts(ts) => ts.pmt_seen && self.tracks.iter().all(complete),
            Format::Mp4(mp4) => mp4.seen_moov,
            Format::Mkv(mkv) => mkv.seen_tracks && self.tracks.iter().all(complete),
            Format::Audio(_) | Format::Wav(_) | Format::Flac(_) => !self.tracks.is_empty(),
            Format::Ogg(ogg) => ogg.ready,
            Format::Ps(ps) => ps.settled() && self.tracks.iter().all(complete),
            Format::Avi(avi) => avi.ready,
            Format::Flv(flv) => flv.ready(&self.tracks),
        }
    }

    /// Reads one TS packet, MP4 box or WebM element; false at the end.
    fn step(&mut self) -> Result<bool> {
        let (more, changed) = match &mut self.format {
            Format::Ts(ts) => (ts.step(&mut self.input, &mut self.tracks, &mut self.queue)?, std::mem::take(&mut ts.changed)),
            Format::Mp4(mp4) => (mp4.step(&mut self.input, &mut self.tracks, &mut self.queue)?, std::mem::take(&mut mp4.changed)),
            Format::Mkv(mkv) => (mkv.step(&mut self.input, &mut self.tracks, &mut self.queue)?, std::mem::take(&mut mkv.changed)),
            Format::Audio(audio) => {
                (audio.step(&mut self.input, &mut self.tracks, &mut self.queue)?, std::mem::take(&mut audio.changed))
            }
            Format::Wav(wav) => (wav.step(&mut self.input, &mut self.tracks, &mut self.queue)?, std::mem::take(&mut wav.changed)),
            Format::Flac(flac) => {
                (flac.step(&mut self.input, &mut self.tracks, &mut self.queue)?, std::mem::take(&mut flac.changed))
            }
            Format::Ogg(ogg) => (ogg.step(&mut self.input, &mut self.tracks, &mut self.queue)?, std::mem::take(&mut ogg.changed)),
            Format::Ps(ps) => (ps.step(&mut self.input, &mut self.tracks, &mut self.queue)?, std::mem::take(&mut ps.changed)),
            Format::Avi(avi) => (avi.step(&mut self.input, &mut self.tracks, &mut self.queue)?, std::mem::take(&mut avi.changed)),
            Format::Flv(flv) => (flv.step(&mut self.input, &mut self.tracks, &mut self.queue)?, std::mem::take(&mut flv.changed)),
        };
        if changed {
            self.version += 1;
        }
        if !more {
            self.ended = true;
        }
        Ok(more || !self.queue.is_empty())
    }
}

impl<R: Read + Seek> Demuxer<R> {
    /// Opens a whole file, or anything else that seeks such as ranged HTTP:
    /// MP4 and MOV are read sample by sample in place, with the `moov`
    /// before or after the media, and [`seek`](Self::seek) works on them.
    /// AVI seeks by its index, FLV by its tags' keyframe flags, and both
    /// get their length from the file.
    /// Anything else is read as [`new`](Self::new) reads it.
    pub fn open(mut reader: R) -> Result<Self> {
        let seek: fn(&mut R, u64) -> std::io::Result<u64> = |r, to| r.seek(SeekFrom::Start(to));
        if let Some(moov) = find_moov(&mut reader)? {
            let (mut mp4, mut tracks, mut queue) = (Mp4::default(), Vec::new(), VecDeque::new());
            mp4.moov(&moov, &mut tracks, &mut queue);
            if !mp4.table.is_empty() {
                mp4.direct = true;
                mp4.changed = false;
                // An unknown position, so the first sample is sought.
                let input = Input { reader, prefix: Vec::new(), at: 0, position: u64::MAX, seek: Some(seek), length: None };
                let format = Format::Mp4(Box::new(mp4));
                return Ok(Self { input, format, tracks, version: 1, queue, ended: false, skip: None });
            }
        }
        let length = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        let mut demuxer = Self::new(reader)?;
        demuxer.input.seek = Some(seek);
        demuxer.input.length = Some(length);
        if matches!(&demuxer.format, Format::Ts(_)) || matches!(&demuxer.format, Format::Ps(ps) if !ps.bare) {
            demuxer.measure()?;
        }
        match &mut demuxer.format {
            Format::Ogg(ogg) => ogg.measure(&mut demuxer.input, &mut demuxer.tracks)?,
            Format::Avi(avi) => avi.index(&mut demuxer.input)?,
            Format::Flv(flv) => flv.measure(&mut demuxer.input)?,
            _ => {}
        }
        Ok(demuxer)
    }

    /// The length of an MPEG-TS from its first time to the end of its last
    /// frame, read from its start and its last megabytes; reading starts
    /// over after.
    fn measure(&mut self) -> Result<()> {
        let Some(first) = self.queue.iter().map(|p| p.pts).min() else { return Ok(()) };
        let (tracks, version) = (self.tracks.clone(), self.version);
        self.restart(self.input.length.unwrap_or(0).saturating_sub(4 << 20))?;
        let mut last = None;
        while self.step()? {
            last = self.queue.drain(..).map(|p| p.pts + p.duration).chain(last).max();
        }
        self.restart(0)?;
        while !self.known() && !self.ended && self.input.position < LOOK_AHEAD {
            self.step()?;
        }
        (self.tracks, self.version) = (tracks, version);
        let duration = last.map(|l| l - first).filter(|&d| d > 0);
        match &mut self.format {
            Format::Ts(ts) => ts.duration = duration,
            Format::Ps(ps) => ps.duration = duration,
            _ => {}
        }
        Ok(())
    }

    /// Reads on from byte `at` with nothing of before kept: MPEG-TS from the
    /// packet there, Matroska from the next cluster.
    fn restart(&mut self, at: u64) -> Result<()> {
        self.queue.clear();
        self.skip = None;
        self.ended = false;
        match &mut self.format {
            Format::Ts(ts) => {
                ts.reset();
                self.input.go_to(at - at % TS_PACKET as u64)?;
            }
            Format::Mkv(mkv) => {
                self.input.go_to(at)?;
                if !mkv.resync(&mut self.input, SCAN)? {
                    self.ended = true;
                }
            }
            Format::Ps(ps) => {
                ps.reset();
                self.input.go_to(at)?;
            }
            _ => self.input.go_to(at).map(|_| ())?,
        }
        Ok(())
    }

    /// The keyframes of `track` noted so far, and stops noting them.
    fn keys(&mut self, track: Option<u32>) -> Option<&mut Keys> {
        let keys = match &mut self.format {
            Format::Ts(ts) => &mut ts.keys,
            Format::Mkv(mkv) => &mut mkv.keys,
            Format::Ps(ps) => &mut ps.keys,
            _ => return None,
        };
        keys.track = track;
        Some(keys)
    }

    /// The first keyframe of `track` at or after byte `at`.
    fn first_key(&mut self, track: u32, at: u64) -> Result<Option<(i64, u64)>> {
        self.restart(at)?;
        self.keys(Some(track)).unwrap().found.clear();
        let limit = self.input.position.saturating_add(SCAN);
        while !self.ended && self.input.position < limit {
            self.step()?;
            self.queue.clear();
            if let Some(&key) = self.keys(Some(track)).unwrap().found.first() {
                return Ok(Some(key));
            }
        }
        Ok(None)
    }

    /// [`seek`](Self::seek) for MPEG-TS and Matroska: halves the file
    /// down to a megabyte by the first keyframe after each middle, then
    /// reads on to the last keyframe at or before `time`.
    fn seek_by_reading(&mut self, time: i64) -> Result<Option<i64>> {
        let Some(length) = self.input.length else { return Ok(None) };
        let video = self.tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. }));
        let Some(track) = video.or(self.tracks.first()).map(|t| t.id) else { return Ok(None) };
        let Some(mut best) = self.first_key(track, 0)? else { return Ok(None) };
        if best.0 < time {
            let (mut low, mut high) = (0, length);
            while high - low > 1 << 20 {
                let middle = low + (high - low) / 2;
                match self.first_key(track, middle)? {
                    Some(key) if key.0 <= time => {
                        best = best.max(key);
                        low = middle;
                    }
                    _ => high = middle,
                }
            }
            // Read on from it through the keyframes still before `time`.
            self.restart(best.1)?;
            self.keys(Some(track)).unwrap().found.clear();
            'scan: while !self.ended {
                self.step()?;
                self.queue.clear();
                for &key in &std::mem::take(&mut self.keys(Some(track)).unwrap().found) {
                    if key.0 > time {
                        break 'scan;
                    }
                    best = best.max(key);
                }
            }
        }
        self.keys(None);
        // Some of the file before it, for sound muxed ahead of the picture: a
        // second of MPEG-TS, and of Matroska, which goes on from the next
        // cluster, five to reach the one before.
        let seconds = if matches!(self.format, Format::Mkv(_)) { 5 } else { 1 };
        let back = match self.duration() {
            Some(d) if d > 0 => (length as i128 * seconds * HNS_PER_SEC as i128 / d as i128) as u64,
            _ => 1 << 20,
        };
        self.restart(best.1.saturating_sub(back.clamp(256 << 10, 16 << 20)))?;
        self.skip = Some(Skip { track, key: best.0, found: false });
        Ok(Some(best.0))
    }

    /// [`seek`](Self::seek) for AVI and FLV, whose index gives keyframes by
    /// their decoding time: a keyframe shown after `time` makes it go to the
    /// one before.
    fn seek_by_index(&mut self, time: i64) -> Result<Option<i64>> {
        let mut before = time;
        loop {
            let found = match &mut self.format {
                Format::Avi(avi) => avi.seek(&mut self.input, before, &self.tracks)?,
                Format::Flv(flv) => flv.seek(&mut self.input, before, &self.tracks)?,
                _ => None,
            };
            let Some((decoded, track)) = found else { return Ok(None) };
            self.queue.clear();
            self.ended = false;
            self.skip = None;
            // The keyframe's own time, which its picture order can put later.
            let first_key = |queue: &VecDeque<Packet>| queue.iter().find(|p| p.track == track && p.keyframe).map(|p| p.pts);
            let limit = self.input.position.saturating_add(SCAN);
            while first_key(&self.queue).is_none() && !self.ended && self.input.position < limit {
                self.step()?;
            }
            let key = first_key(&self.queue).unwrap_or(decoded);
            if key > time && decoded > 0 && decoded <= before {
                before = decoded - 1;
                continue;
            }
            self.skip = Some(Skip { track, key, found: false });
            return Ok(Some(key));
        }
    }

    /// Goes to the last keyframe of the first video track at or before
    /// `time` (100 ns units), or the first keyframe, and returns its time.
    /// Other tracks start there too, audio one frame early so its decoder
    /// gets the first frame right. For MP4, MOV, MPEG-TS, MPEG-PS, Matroska,
    /// AVI, FLV, WAV, FLAC and Ogg opened with [`open`](Self::open): MP4, MOV
    /// and AVI by their index, FLV by its keyframes, WAV exactly, the others
    /// by reading parts of the file. Reset the decoders after it.
    pub fn seek(&mut self, time: i64) -> Result<i64> {
        let unsupported = || {
            Error::Unsupported(
                "seeking takes MP4, MOV, MPEG-TS, MPEG-PS, Matroska, AVI, FLV, WAV, FLAC or Ogg opened with Demuxer::open".into(),
            )
        };
        let lossless = match &mut self.format {
            Format::Wav(wav) => Some(wav.seek(&mut self.input, time)?),
            Format::Flac(flac) => Some(flac.seek(&mut self.input, time)?),
            Format::Ogg(ogg) => Some(ogg.seek(&mut self.input, time)?),
            _ => None,
        };
        if let Some(at) = lossless {
            self.queue.clear();
            self.ended = false;
            return at.ok_or_else(unsupported);
        }
        if matches!(self.format, Format::Avi(_) | Format::Flv(_)) {
            return self.seek_by_index(time)?.ok_or_else(unsupported);
        }
        if matches!(&self.format, Format::Ts(_) | Format::Mkv(_)) || matches!(&self.format, Format::Ps(ps) if !ps.bare) {
            return self.seek_by_reading(time)?.ok_or_else(unsupported);
        }
        let Format::Mp4(mp4) = &mut self.format else { return Err(unsupported()) };
        let at = mp4.seek(time, &self.tracks).ok_or_else(unsupported)?;
        self.queue.clear();
        self.ended = false;
        Ok(at)
    }
}

/// The `moov` of an MP4 or MOV, found by walking the top-level boxes.
fn find_moov<R: Read + Seek>(reader: &mut R) -> Result<Option<Vec<u8>>> {
    let length = reader.seek(SeekFrom::End(0))?;
    let mut at = 0u64;
    while at + 8 <= length {
        reader.seek(SeekFrom::Start(at))?;
        let mut head = [0u8; 16];
        reader.read_exact(&mut head[..8])?;
        let kind: [u8; 4] = head[4..8].try_into().unwrap();
        if !kind.iter().all(|b| b.is_ascii_alphanumeric() || *b == b' ') {
            return Ok(None);
        }
        let (size, head_len) = match u32_at(&head, 0).unwrap() {
            1 => {
                reader.read_exact(&mut head[8..])?;
                (u64::from_be_bytes(head[8..].try_into().unwrap()), 16)
            }
            0 => (length - at, 8),
            size => (size as u64, 8),
        };
        if size < head_len || at + size > length {
            return Ok(None);
        }
        if &kind == b"moov" {
            if size > 1 << 30 {
                return Err(Error::Unsupported("the moov is too large".into()));
            }
            let mut body = vec![0u8; (size - head_len) as usize];
            reader.read_exact(&mut body)?;
            return Ok(Some(body));
        }
        at += size;
    }
    Ok(None)
}

/// The reader with the bytes looked at first put back in front.
struct Input<R> {
    reader: R,
    prefix: Vec<u8>,
    at: usize,
    /// Bytes handed out so far, or where in the stream after a seek.
    position: u64,
    /// How to seek, when the reader can.
    seek: Option<fn(&mut R, u64) -> std::io::Result<u64>>,
    /// How long the file is, when it was opened whole.
    length: Option<u64>,
}

impl<R: Read> Input<R> {
    /// Fills as much of `buf` as the stream has; fewer bytes only at its end.
    fn fill(&mut self, buf: &mut [u8]) -> Result<usize> {
        let mut got = 0;
        if self.at < self.prefix.len() {
            let n = (self.prefix.len() - self.at).min(buf.len());
            buf[..n].copy_from_slice(&self.prefix[self.at..self.at + n]);
            self.at += n;
            got = n;
        }
        while got < buf.len() {
            match self.reader.read(&mut buf[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err.into()),
            }
        }
        self.position += got as u64;
        Ok(got)
    }

    /// Reads `len` bytes; `None` if the stream ends first. Memory grows
    /// with what arrives, so a damaged length can't claim gigabytes at once.
    fn take(&mut self, len: usize) -> Result<Option<Vec<u8>>> {
        let mut data = Vec::new();
        while data.len() < len {
            let at = data.len();
            data.resize(at + (len - at).min(1 << 20), 0);
            let got = self.fill(&mut data[at..])?;
            if at + got < data.len() {
                return Ok(None);
            }
        }
        Ok(Some(data))
    }

    /// Moves to `to`, seeking where the reader can and reading forward
    /// where it can't; false at the end of the stream or if `to` is behind.
    fn go_to(&mut self, to: u64) -> Result<bool> {
        if to == self.position {
            return Ok(true);
        }
        // A short way forward is read rather than sought, as a seek drops
        // what the reader buffered.
        if let Some(seek) = self.seek.filter(|_| to < self.position || to - self.position > 64 << 10) {
            self.at = self.prefix.len();
            seek(&mut self.reader, to)?;
            self.position = to;
            return Ok(true);
        }
        let Some(mut left) = to.checked_sub(self.position) else { return Ok(false) };
        while left > 0 {
            let step = left.min(1 << 20);
            if self.take(step as usize)?.is_none() {
                return Ok(false);
            }
            left -= step;
        }
        Ok(true)
    }

    /// Reads on to the first `pattern`, looking as far as `limit` bytes, and
    /// stops before it; false if it isn't there.
    fn find(&mut self, pattern: &[u8], limit: u64) -> Result<bool> {
        let mut window: Vec<u8> = Vec::new();
        let mut looked = 0u64;
        while looked < limit {
            let at = window.len();
            window.resize(at + (64 << 10), 0);
            let got = self.fill(&mut window[at..])?;
            window.truncate(at + got);
            looked += got as u64;
            if let Some(i) = window.windows(pattern.len()).position(|w| w == pattern) {
                // What was read from it on is handed out again.
                let back = window.split_off(i);
                self.position -= back.len() as u64;
                let mut prefix = back;
                prefix.extend_from_slice(&self.prefix[self.at.min(self.prefix.len())..]);
                self.prefix = prefix;
                self.at = 0;
                return Ok(true);
            }
            if got == 0 {
                return Ok(false);
            }
            // A pattern cut in two is found with the next read.
            window.drain(..window.len().saturating_sub(pattern.len() - 1));
        }
        Ok(false)
    }

    /// Hands `data`, just read, out again.
    fn unread(&mut self, data: &[u8]) {
        let mut prefix = data.to_vec();
        prefix.extend_from_slice(&self.prefix[self.at.min(self.prefix.len())..]);
        self.prefix = prefix;
        self.at = 0;
        self.position -= data.len() as u64;
    }

    /// Reads everything left.
    fn rest(&mut self) -> Result<Vec<u8>> {
        let mut data = self.prefix.split_off(self.at.min(self.prefix.len()));
        self.at = self.prefix.len();
        self.reader.read_to_end(&mut data)?;
        self.position += data.len() as u64;
        Ok(data)
    }
}

fn to_hns(time: i64, scale: u32) -> i64 {
    (time as i128 * HNS_PER_SEC as i128).div_euclid(scale.max(1) as i128) as i64
}

/// The visible size an SPS gives.
fn sps_size(codec: VideoCodec, nal: &[u8]) -> Option<(u32, u32)> {
    match codec {
        VideoCodec::H264 if h264::nal_type(nal) == h264::SPS => {
            let (_, sps) = h264::sps(nal)?;
            let [l, r, t, b] = sps.crop;
            Some((sps.width().saturating_sub(l + r), sps.height().saturating_sub(t + b)))
        }
        VideoCodec::Hevc if hevc::nal_type(nal) == hevc::SPS => {
            let (_, sps) = hevc::sps(nal)?;
            let [l, r, t, b] = sps.crop;
            Some((sps.width.saturating_sub(l + r), sps.height.saturating_sub(t + b)))
        }
        _ => None,
    }
}

/// Fills in the configuration of MPEG audio and video the container
/// didn't give, from the track's first packet.
fn learn(tracks: &mut [Track], packet: &Packet) {
    let Some(track) = tracks.iter_mut().find(|t| t.id == packet.track && t.config.is_empty()) else { return };
    match track.kind {
        TrackKind::Audio { codec: AudioCodec::Mp3, .. } => {
            if let Some(h) = packet.data.get(..4).filter(|h| h[0] == 0xff && h[1] & 0xe0 == 0xe0 && h[1] & 6 != 0) {
                track.config = h.to_vec();
            }
        }
        TrackKind::Video { codec: VideoCodec::Mpeg2, .. } => {
            if let Some(headers) = crate::mpeg2::sequence_headers(&packet.data) {
                track.config = headers;
            }
        }
        // The body of the MP4 box that describes the stream, as MP4 gives it.
        TrackKind::Audio { codec: AudioCodec::Ac3 | AudioCodec::Eac3, .. } => {
            track.config = crate::ac3::specific(&packet.data).unwrap_or_default();
        }
        TrackKind::Audio { codec: AudioCodec::Dts, .. } => {
            track.config = crate::dts::specific(&packet.data).unwrap_or_default();
        }
        _ => {}
    }
}

/// Whether a track still waits for the first packet its config comes from.
fn unlearned(tracks: &[Track], queue: &VecDeque<Packet>) -> bool {
    tracks.iter().any(|t| {
        matches!(t.kind, TrackKind::Audio { codec: AudioCodec::Ac3 | AudioCodec::Eac3 | AudioCodec::Dts, .. })
            && t.config.is_empty()
            && !queue.iter().any(|p| p.track == t.id)
    })
}

/// Video packets looked at for the time of the first frame shown.
const FIRST_PACKETS: usize = 32;

/// The file opened for reading, MP4 and MOV by their index.
pub(crate) fn open_demuxer(path: &std::path::Path) -> Result<Demuxer<std::io::BufReader<std::fs::File>>> {
    let file = std::fs::File::open(path).map_err(Error::Io)?;
    Demuxer::open(std::io::BufReader::with_capacity(1 << 20, file))
}

/// The time the first frame shows at on the packets' clock: the earliest of
/// the first video packets, which come in decoding order.
pub(crate) fn first_shown(path: &std::path::Path, track: u32) -> Result<i64> {
    let mut demuxer = open_demuxer(path)?;
    let mut first: Option<i64> = None;
    let mut seen = 0;
    while seen < FIRST_PACKETS {
        let Some(packet) = demuxer.read()? else { break };
        if packet.track == track {
            first = Some(first.map_or(packet.pts, |f| f.min(packet.pts)));
            seen += 1;
        }
    }
    Ok(first.unwrap_or(0))
}

// MPEG-TS.

const TS_PACKET: usize = 188;
/// 2^33: where 90 kHz times wrap.
const WRAP: i64 = 1 << 33;

#[derive(Clone, Copy, PartialEq)]
enum Content {
    H264,
    Hevc,
    /// MPEG-1 or MPEG-2 video, cut into frames again whatever the PES hold.
    Mpeg2Video,
    /// AAC in ADTS frames.
    Adts,
    /// MPEG-1/2 audio, layer 3 or below.
    Mpeg,
    /// AC-3 or E-AC-3 sync frames.
    Ac3,
    /// DTS core frames, each with the DTS-HD extension substream after it.
    Dts,
    /// Opus access units, each after its control header.
    Opus,
    /// AES3 sound as SMPTE 302M carries it.
    Aes3,
    /// Picture subtitles, a packet a PES.
    Subtitles(SubtitleCodec),
}

/// Bytes of the AC-3 programme `data` starts: an independent frame of
/// substream 0 and the frames up to the next one or the end. 0 if `data`
/// starts none, `None` if it isn't all there yet.
fn ac3_programme(data: &[u8]) -> Option<usize> {
    if data.len() < 6 {
        return None;
    }
    let Some(h) = crate::ac3::Header::parse(data).filter(|h| h.kind != 1 && h.substream == 0) else { return Some(0) };
    let mut length = h.size;
    loop {
        match data.len().checked_sub(length)? {
            0 => return Some(length),
            1..6 => return None,
            _ => {}
        }
        match crate::ac3::Header::parse(&data[length..]) {
            Some(next) if next.kind == 1 || next.substream != 0 => {
                if data.len() < length + next.size {
                    return None;
                }
                length += next.size;
            }
            _ => return Some(length),
        }
    }
}

/// Bytes of the DTS frame `data` starts: a core frame and the extension
/// substream after it, if any. 0 if `data` starts none, `None` if it isn't
/// all there yet.
fn dts_frame(data: &[u8]) -> Option<usize> {
    if data.len() < 16 {
        return None;
    }
    let Some(h) = crate::dts::Header::parse(data) else { return Some(0) };
    match data.len().checked_sub(h.size)? {
        0 => Some(h.size),
        1..16 => None,
        _ => match crate::dts::hd_size(&data[h.size..]) {
            Some(size) if data.len() < h.size + size => None,
            Some(size) => Some(h.size + size),
            None => Some(h.size),
        },
    }
}

/// The Opus access unit `data` starts after its control header, the
/// samples its start trim cuts and the bytes it takes, header included.
fn opus_unit(data: &[u8]) -> Option<(&[u8], u16, usize)> {
    if data.len() < 3 || data[0] != 0x7f || data[1] & 0xe0 != 0xe0 {
        return None;
    }
    let flags = data[1];
    let (mut at, mut size) = (2, 0);
    loop {
        let byte = *data.get(at)?;
        at += 1;
        size += byte as usize;
        if byte != 255 {
            break;
        }
    }
    let mut trim = 0;
    if flags & 0x10 != 0 {
        trim = u16::from_be_bytes(data.get(at..at + 2)?.try_into().ok()?) & 0x1fff;
        at += 2;
    }
    if flags & 0x08 != 0 {
        at += 2;
    }
    if flags & 0x04 != 0 {
        at += 1 + *data.get(at)? as usize;
    }
    Some((data.get(at..at + size)?, trim, at + size))
}

/// An `OpusHead` with no pre-skip from the body of the Opus audio
/// descriptor: its channel configuration code, and for 0x81 the
/// configuration after it.
pub(crate) fn opus_descriptor(body: &[u8]) -> Option<Vec<u8>> {
    let code = *body.first()?;
    // Channels, mapping family, streams, coupled streams, mapping.
    let (channels, family, streams, coupled, mapping): (u8, u8, u8, u8, Vec<u8>) = match code {
        0x00 => (2, 255, 1, 1, vec![0, 1]),
        0x01 | 0x02 => (code, 0, 1, code - 1, Vec::new()),
        0x03..=0x08 => {
            const STREAMS: [(u8, u8, &[u8]); 6] = [
                (2, 1, &[0, 2, 1]),
                (2, 2, &[0, 1, 2, 3]),
                (3, 2, &[0, 4, 1, 2, 3]),
                (4, 2, &[0, 4, 1, 2, 3, 5]),
                (4, 3, &[0, 4, 1, 2, 3, 5, 6]),
                (5, 3, &[0, 6, 1, 2, 3, 4, 5, 7]),
            ];
            let (streams, coupled, mapping) = STREAMS[code as usize - 3];
            (code, 1, streams, coupled, mapping.to_vec())
        }
        0x80 => (2, 255, 2, 0, vec![0, 1]),
        0x81 => {
            let (channels, family) = (*body.get(1)?, *body.get(2)?);
            if family == 0 {
                (channels, 0, 1, channels.saturating_sub(1), Vec::new())
            } else {
                // Fields as wide as their largest value needs.
                let width = |n: u32| 32 - n.saturating_sub(1).leading_zeros();
                let mut r = crate::bitstream::Bits::new(body.get(3..)?);
                let streams = r.bits(width(channels as u32))? as u8 + 1;
                let coupled = r.bits(width(streams as u32 + 1))? as u8;
                let bits = width(streams as u32 + coupled as u32 + 1);
                let mapping = (0..channels).map(|_| r.bits(bits).map(|m| m as u8)).collect::<Option<_>>()?;
                (channels, family, streams, coupled, mapping)
            }
        }
        0x82..=0x88 => (code - 0x80, 1, code - 0x80, 0, (0..code - 0x80).collect()),
        _ => return None,
    };
    let mut head = b"OpusHead".to_vec();
    head.extend_from_slice(&[1, channels, 0, 0]);
    head.extend_from_slice(&48_000u32.to_le_bytes());
    head.extend_from_slice(&[0, 0, family]);
    if family != 0 {
        head.extend_from_slice(&[streams, coupled]);
        head.extend_from_slice(&mapping);
    }
    Some(head)
}

/// An elementary stream of the program.
struct Stream {
    content: Content,
    /// The PES being collected and its times in 90 kHz.
    pes: Vec<u8>,
    started: bool,
    expected: Option<usize>,
    pts: Option<i64>,
    dts: Option<i64>,
    random_access: bool,
    /// ADTS bytes of a frame the last PES cut off, and when that frame
    /// plays: a 90 kHz time and samples after it.
    carry: Vec<u8>,
    next_audio: Option<(i64, i64)>,
    last_pts: i64,
    continuity: Option<u8>,
    /// The next PES starts a new timeline.
    discontinuity: bool,
    /// A video PES begun while its first bytes still end the previous
    /// picture, as some muxers start them early.
    next: Option<NextPes>,
    /// Where the PES being collected starts in the file.
    pes_at: u64,
    /// MPEG-1 and MPEG-2 video: frames cut from the PES.
    pictures: Option<Box<crate::mpeg2::Packetizer>>,
}

impl Stream {
    fn new(content: Content) -> Self {
        Self {
            content,
            pes: Vec::new(),
            started: false,
            expected: None,
            pts: None,
            dts: None,
            random_access: false,
            carry: Vec::new(),
            next_audio: None,
            last_pts: 0,
            continuity: None,
            discontinuity: false,
            next: None,
            pes_at: 0,
            pictures: (content == Content::Mpeg2Video).then(|| Box::new(crate::mpeg2::Packetizer::new())),
        }
    }

    /// Forgets the PES in progress, to read on from somewhere else.
    fn reset(&mut self) {
        *self = Self { last_pts: self.last_pts, ..Self::new(self.content) };
    }
}

/// A started video PES waiting for its first start code.
struct NextPes {
    pts: Option<i64>,
    dts: Option<i64>,
    expected: Option<usize>,
    random_access: bool,
    discontinuity: bool,
    data: Vec<u8>,
    at: u64,
}

#[derive(Default)]
struct Ts {
    pmt_pid: Option<u16>,
    pmt_version: Option<u8>,
    pmt_seen: bool,
    sections: HashMap<u16, Vec<u8>>,
    streams: HashMap<u16, Stream>,
    /// The last time seen, 90 kHz and unwrapped, for all streams alike so they
    /// stay together across a wrap.
    clock: Option<i64>,
    changed: bool,
    /// Where the TS packet being read starts.
    at: u64,
    /// From the first time to the end of the last frame, when the file was
    /// opened whole.
    duration: Option<i64>,
    keys: Keys,
    /// The service's name and provider, from the SDT.
    metadata: Vec<(String, String)>,
}

impl Ts {
    /// Forgets the PES in progress, to read on from somewhere else.
    fn reset(&mut self) {
        self.sections.clear();
        for stream in self.streams.values_mut() {
            stream.reset();
        }
    }

    fn step<R: Read>(&mut self, input: &mut Input<R>, tracks: &mut Vec<Track>, queue: &mut VecDeque<Packet>) -> Result<bool> {
        self.at = input.position;
        let Some(mut packet) = input.take(TS_PACKET)? else {
            self.finish_all(tracks, queue);
            return Ok(false);
        };
        // Lost sync: slide to the next sync byte.
        while packet[0] != 0x47 {
            let Some(skip) = packet.iter().skip(1).position(|&b| b == 0x47).map(|i| i + 1) else {
                match input.take(TS_PACKET)? {
                    Some(next) => {
                        packet = next;
                        continue;
                    }
                    None => {
                        self.finish_all(tracks, queue);
                        return Ok(false);
                    }
                }
            };
            packet.drain(..skip);
            self.at += skip as u64;
            let Some(more) = input.take(skip)? else {
                self.finish_all(tracks, queue);
                return Ok(false);
            };
            packet.extend_from_slice(&more);
        }
        self.packet(&packet, tracks, queue);
        Ok(true)
    }

    fn packet(&mut self, p: &[u8], tracks: &mut Vec<Track>, queue: &mut VecDeque<Packet>) {
        if p[1] & 0x80 != 0 {
            return;
        }
        let start = p[1] & 0x40 != 0;
        let pid = u16::from_be_bytes([p[1] & 0x1f, p[2]]);
        let control = (p[3] >> 4) & 3;
        let continuity = p[3] & 0x0f;
        let mut at = 4;
        let (mut random_access, mut discontinuity) = (false, false);
        if control & 2 != 0 {
            let len = p[4] as usize;
            random_access = len > 0 && p[5] & 0x40 != 0;
            discontinuity = len > 0 && p[5] & 0x80 != 0;
            at = 5 + len;
        }
        if control & 1 == 0 || at >= TS_PACKET {
            return;
        }
        let payload = &p[at..];
        if pid == 0 || pid == 0x11 || Some(pid) == self.pmt_pid {
            self.section(pid, start, payload, tracks);
            return;
        }
        let Some(stream) = self.streams.get_mut(&pid) else {
            return;
        };
        // A packet sent twice comes with the same counter.
        if stream.continuity == Some(continuity) && !start && !discontinuity {
            return;
        }
        stream.continuity = Some(continuity);
        let video = matches!(stream.content, Content::H264 | Content::Hevc);
        if let Some(next) = stream.next.as_mut()
            && !start
        {
            next.random_access |= random_access;
            next.discontinuity |= discontinuity;
            next.data.extend_from_slice(payload);
            self.settle(pid, false, tracks, queue);
            return;
        }
        if start {
            // A third PES before the second found its start: the second was all tail.
            if stream.next.is_some() {
                self.settle(pid, true, tracks, queue);
            }
            let stream = self.streams.get_mut(&pid).unwrap();
            if !(video && stream.started) {
                Self::finish(pid, stream, (&mut self.clock, &mut self.changed, &mut self.keys), tracks, queue);
                stream.random_access = random_access;
            }
        }
        let stream = self.streams.get_mut(&pid).unwrap();
        if start {
            let header = payload;
            if header.len() < 9 || header[..3] != [0, 0, 1] {
                Self::finish(pid, stream, (&mut self.clock, &mut self.changed, &mut self.keys), tracks, queue);
                return;
            }
            let length = u16::from_be_bytes([header[4], header[5]]) as usize;
            let flags = header[7];
            let header_len = 9 + header[8] as usize;
            let time = |b: &[u8]| -> Option<i64> {
                let b = b.get(..5)?;
                Some(
                    ((b[0] as i64 >> 1) & 7) << 30
                        | (b[1] as i64) << 22
                        | ((b[2] as i64) >> 1) << 15
                        | (b[3] as i64) << 7
                        | (b[4] as i64) >> 1,
                )
            };
            let pts = if flags & 0x80 != 0 { header.get(9..).and_then(time) } else { None };
            let next = NextPes {
                pts,
                dts: if flags & 0xc0 == 0xc0 { header.get(14..).and_then(time) } else { pts },
                expected: (length > 0).then(|| length.saturating_sub(header_len - 6)),
                random_access,
                discontinuity,
                data: header.get(header_len..).unwrap_or_default().to_vec(),
                at: self.at,
            };
            if video && stream.started {
                // Bytes before the first start code end the previous picture.
                stream.next = Some(next);
                self.settle(pid, false, tracks, queue);
                return;
            }
            stream.discontinuity |= next.discontinuity;
            Self::open(stream, next, 0);
        } else if stream.started {
            stream.discontinuity |= discontinuity;
            stream.random_access |= random_access;
            stream.pes.extend_from_slice(payload);
        } else {
            return;
        }
        if stream.expected.is_some_and(|n| stream.pes.len() >= n) {
            Self::finish(pid, stream, (&mut self.clock, &mut self.changed, &mut self.keys), tracks, queue);
        }
    }

    /// Makes `next` the PES being collected, without its first `skip` bytes.
    fn open(stream: &mut Stream, next: NextPes, skip: usize) {
        stream.pts = next.pts;
        stream.dts = next.dts;
        stream.expected = next.expected.map(|n| n.saturating_sub(skip));
        stream.random_access = next.random_access;
        stream.pes_at = next.at;
        stream.pes.clear();
        stream.pes.extend_from_slice(&next.data[skip..]);
        stream.started = true;
    }

    /// Once the waiting PES shows its first start code, or when `force`d:
    /// gives the bytes before it to the previous PES, finishes that one and
    /// opens the waiting one.
    fn settle(&mut self, pid: u16, force: bool, tracks: &mut [Track], queue: &mut VecDeque<Packet>) {
        let stream = self.streams.get_mut(&pid).unwrap();
        let Some(next) = stream.next.as_ref() else { return };
        let split = match crate::bitstream::find_start(&next.data, 0) {
            // A zero before `00 00 01` belongs to a four-byte start code.
            Some((code, _)) => code - (code > 0 && next.data[code - 1] == 0) as usize,
            None if force => next.data.len(),
            // The start code may reach into the next packet.
            None => return,
        };
        let next = stream.next.take().unwrap();
        stream.pes.extend_from_slice(&next.data[..split]);
        Self::finish(pid, stream, (&mut self.clock, &mut self.changed, &mut self.keys), tracks, queue);
        stream.discontinuity |= next.discontinuity;
        if split < next.data.len() || !force {
            Self::open(stream, next, split);
            if stream.expected.is_some_and(|n| stream.pes.len() >= n) {
                Self::finish(pid, stream, (&mut self.clock, &mut self.changed, &mut self.keys), tracks, queue);
            }
        }
    }

    fn finish_all(&mut self, tracks: &mut [Track], queue: &mut VecDeque<Packet>) {
        let mut pids: Vec<u16> = self.streams.keys().copied().collect();
        pids.sort_unstable();
        for pid in pids {
            self.settle(pid, true, tracks, queue);
            let stream = self.streams.get_mut(&pid).unwrap();
            Self::finish(pid, stream, (&mut self.clock, &mut self.changed, &mut self.keys), tracks, queue);
            Self::last_pictures(pid, stream, queue);
        }
    }

    /// The frames of MPEG video still held, at the end of the stream.
    fn last_pictures(pid: u16, stream: &mut Stream, queue: &mut VecDeque<Packet>) {
        if let Some(pictures) = &mut stream.pictures {
            pictures.finish();
            Self::pictures_out(pid, pictures, false, queue);
        }
    }

    /// Queues the MPEG video frames cut so far.
    fn pictures_out(pid: u16, pictures: &mut crate::mpeg2::Packetizer, discontinuity: bool, queue: &mut VecDeque<Packet>) {
        let mut first = discontinuity;
        while let Some(f) = pictures.next() {
            queue.push_back(Packet {
                track: pid as u32,
                data: f.data,
                pts: f.pts,
                dts: f.dts,
                duration: f.duration,
                keyframe: f.key,
                discontinuity: std::mem::take(&mut first),
            });
        }
    }

    /// Unwraps a 90 kHz time next to the last one seen.
    fn unwrap(clock: &mut Option<i64>, raw: i64) -> i64 {
        let time = match *clock {
            None => raw,
            Some(last) => {
                let base = last - last.rem_euclid(WRAP);
                [base - WRAP + raw, base + raw, base + WRAP + raw].into_iter().min_by_key(|t| (t - last).abs()).unwrap()
            }
        };
        *clock = Some(time);
        time
    }

    /// Turns the collected PES into packets.
    fn finish(
        pid: u16,
        stream: &mut Stream,
        (clock, changed, keys): (&mut Option<i64>, &mut bool, &mut Keys),
        tracks: &mut [Track],
        queue: &mut VecDeque<Packet>,
    ) {
        if !stream.started {
            return;
        }
        stream.started = false;
        let data = std::mem::take(&mut stream.pes);
        let discontinuity = std::mem::take(&mut stream.discontinuity);
        if discontinuity {
            *clock = None;
            stream.carry.clear();
            stream.next_audio = None;
        }
        let pts = stream.pts.map(|t| Self::unwrap(clock, t));
        let dts = stream.dts.map(|t| Self::unwrap(clock, t)).or(pts);
        let Some(track) = tracks.iter_mut().find(|t| t.id == pid as u32) else {
            return;
        };
        let hns = |t: i64| to_hns(t, 90_000);
        match stream.content {
            Content::H264 | Content::Hevc => {
                let codec = if stream.content == Content::H264 { VideoCodec::H264 } else { VideoCodec::Hevc };
                let mut key = stream.random_access;
                for nal in nal_units(&data) {
                    if nal.len() < 2 {
                        continue;
                    }
                    key |= match codec {
                        VideoCodec::H264 => h264::nal_type(nal) == h264::IDR,
                        _ => hevc::is_irap(hevc::nal_type(nal)),
                    };
                    if let TrackKind::Video { width, height, .. } = &mut track.kind
                        && let Some(size) = sps_size(codec, nal)
                        && size != (*width, *height)
                    {
                        (*width, *height) = size;
                        *changed = true;
                    }
                }
                let pts = pts.unwrap_or(stream.last_pts);
                stream.last_pts = pts;
                let dts = dts.unwrap_or(pts);
                if key {
                    keys.note(pid as u32, hns(pts), stream.pes_at);
                }
                queue.push_back(Packet { track: pid as u32, data, pts: hns(pts), dts: hns(dts), duration: 0, keyframe: key, discontinuity });
            }
            Content::Mpeg2Video => {
                let Some(pictures) = &mut stream.pictures else { return };
                if discontinuity {
                    // The frames before the jump keep the times before it.
                    pictures.finish();
                    Self::pictures_out(pid, pictures, false, queue);
                }
                if let Some(pts) = pts
                    && crate::mpeg2::starts_intra(&data)
                {
                    keys.note(pid as u32, hns(pts), stream.pes_at);
                }
                pictures.push(&data, pts.map(hns), dts.map(hns));
                if let (Some(s), TrackKind::Video { width, height, .. }) = (pictures.sequence(), &mut track.kind)
                    && (s.width, s.height) != (*width, *height)
                {
                    (*width, *height) = (s.width, s.height);
                    *changed = true;
                }
                Self::pictures_out(pid, pictures, discontinuity, queue);
            }
            Content::Mpeg => {
                if let (Some(h), TrackKind::Audio { sample_rate, channels, .. }) = (data.get(..4), &mut track.kind)
                    && h[0] == 0xff
                    && h[1] & 0xe0 == 0xe0
                {
                    let version = (h[1] >> 3) & 3;
                    let base = [44_100, 48_000, 32_000].get(((h[2] >> 2) & 3) as usize).copied().unwrap_or(0);
                    let rate = match version {
                        3 => base,
                        2 => base / 2,
                        _ => base / 4,
                    };
                    let count = if h[3] >> 6 == 3 { 1 } else { 2 };
                    if (rate, count) != (*sample_rate, *channels) {
                        (*sample_rate, *channels) = (rate, count);
                        *changed = true;
                    }
                }
                let pts = pts.unwrap_or(stream.last_pts);
                stream.last_pts = pts;
                keys.note(pid as u32, hns(pts), stream.pes_at);
                queue.push_back(Packet { track: pid as u32, data, pts: hns(pts), dts: hns(pts), duration: 0, keyframe: true, discontinuity });
            }
            Content::Subtitles(_) => {
                let pts = pts.unwrap_or(stream.last_pts);
                stream.last_pts = pts;
                queue.push_back(Packet { track: pid as u32, data, pts: hns(pts), dts: hns(pts), duration: 0, keyframe: true, discontinuity });
            }
            Content::Adts => {
                let mut bytes = std::mem::take(&mut stream.carry);
                // Frames that start in this PES play from its time on.
                let from_pes = pts.map(|t| (t, 0));
                let mut time = if bytes.is_empty() { from_pes.or(stream.next_audio) } else { stream.next_audio.or(from_pes) };
                bytes.extend_from_slice(&data);
                let mut first = discontinuity;
                let mut at = 0;
                while at + 7 <= bytes.len() {
                    let h = &bytes[at..];
                    if h[0] != 0xff || h[1] & 0xf6 != 0xf0 {
                        at += 1;
                        continue;
                    }
                    let length = ((h[3] as usize & 3) << 11) | (h[4] as usize) << 3 | (h[5] as usize) >> 5;
                    let header = if h[1] & 1 == 1 { 7 } else { 9 };
                    if length < header {
                        at += 1;
                        continue;
                    }
                    if at + length > bytes.len() {
                        break;
                    }
                    let profile = (h[2] >> 6) + 1;
                    let rate_index = (h[2] >> 2) & 0xf;
                    let channel_config = ((h[2] & 1) << 2) | (h[3] >> 6);
                    const RATES: [u32; 13] = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];
                    let rate = RATES.get(rate_index as usize).copied().unwrap_or(48_000);
                    let blocks = (h[6] & 3) as i64 + 1;
                    let config = [(profile << 3) | (rate_index >> 1), ((rate_index & 1) << 7) | (channel_config << 3)];
                    if let TrackKind::Audio { sample_rate, channels, .. } = &mut track.kind
                        && crate::aac::core_config(&track.config) != Some(config)
                    {
                        // Frames stay timed at the core rate.
                        let count = if channel_config == 7 { 8 } else { channel_config as u16 };
                        (track.config, *sample_rate, *channels) = crate::aac::implicit_sbr(&config, &h[header..length])
                            .unwrap_or((config.to_vec(), rate, count));
                        *changed = true;
                    }
                    // Counted in samples, so frame lengths don't round.
                    let (base, samples) = time.unwrap_or((0, 0));
                    let t = hns(base) + to_hns(samples, rate);
                    keys.note(pid as u32, t, stream.pes_at);
                    queue.push_back(Packet {
                        track: pid as u32,
                        data: h[header..length].to_vec(),
                        pts: t,
                        dts: t,
                        duration: to_hns(1024 * blocks, rate),
                        keyframe: true,
                        discontinuity: std::mem::take(&mut first),
                    });
                    time = Some((base, samples + 1024 * blocks));
                    at += length;
                }
                stream.carry = bytes[at..].to_vec();
                stream.next_audio = time;
            }
            Content::Dts => {
                let mut bytes = std::mem::take(&mut stream.carry);
                let from_pes = pts.map(|t| (t, 0));
                let mut time = if bytes.is_empty() { from_pes.or(stream.next_audio) } else { stream.next_audio.or(from_pes) };
                bytes.extend_from_slice(&data);
                let mut first = discontinuity;
                let mut at = 0;
                while let Some(length) = dts_frame(&bytes[at..]) {
                    if length == 0 {
                        at += 1;
                        continue;
                    }
                    let frame = &bytes[at..at + length];
                    let Some(h) = crate::dts::Header::parse(frame) else { break };
                    let (rate, count) = crate::dts::stream_format(frame).unwrap_or((h.rate, 2));
                    if let TrackKind::Audio { sample_rate, channels, .. } = &mut track.kind
                        && (*sample_rate, *channels) != (rate, count)
                    {
                        (*sample_rate, *channels) = (rate, count);
                        *changed = true;
                    }
                    let samples_in = 32 * h.blocks as i64;
                    let (base, samples) = time.unwrap_or((0, 0));
                    let t = hns(base) + to_hns(samples, rate);
                    keys.note(pid as u32, t, stream.pes_at);
                    queue.push_back(Packet {
                        track: pid as u32,
                        data: frame.to_vec(),
                        pts: t,
                        dts: t,
                        duration: to_hns(samples_in, rate),
                        keyframe: true,
                        discontinuity: std::mem::take(&mut first),
                    });
                    time = Some((base, samples + samples_in));
                    at += length;
                }
                stream.carry = bytes[at..].to_vec();
                stream.next_audio = time;
            }
            Content::Opus => {
                let mut time = pts.map(|t| (t, 0)).or(stream.next_audio);
                let mut first = discontinuity;
                let mut rest = &data[..];
                while let Some((unit, start_trim, used)) = opus_unit(rest) {
                    rest = &rest[used..];
                    let Some(length) = webm::opus_length(unit) else { continue };
                    let samples_in = length * 48_000 / HNS_PER_SEC;
                    if let TrackKind::Audio { sample_rate, channels, .. } = &mut track.kind
                        && *sample_rate == 0
                        && track.config.len() >= 19
                    {
                        // The first unit's trim is the stream's pre-skip.
                        track.config[10..12].copy_from_slice(&start_trim.to_le_bytes());
                        (*sample_rate, *channels) = (48_000, track.config[9] as u16);
                        if start_trim > 0 {
                            track.audio_start = Some(0);
                        }
                        *changed = true;
                    }
                    let (base, samples) = time.unwrap_or((0, 0));
                    let t = hns(base) + to_hns(samples, 48_000);
                    keys.note(pid as u32, t, stream.pes_at);
                    queue.push_back(Packet {
                        track: pid as u32,
                        data: unit.to_vec(),
                        pts: t,
                        dts: t,
                        duration: length,
                        keyframe: true,
                        discontinuity: std::mem::take(&mut first),
                    });
                    time = Some((base, samples + samples_in));
                }
                stream.next_audio = time;
            }
            Content::Aes3 => {
                let Some((pcm, channels, bits)) = crate::ts::aes3_samples(&data) else { return };
                if let TrackKind::Audio { sample_rate, channels: count, .. } = &mut track.kind
                    && (*sample_rate, *count, pcm_format(&track.config)) != (48_000, channels, Some((bits, false)))
                {
                    (*sample_rate, *count, track.config) = (48_000, channels, pcm_config(bits, false));
                    *changed = true;
                }
                let frames = (pcm.len() / (bits as usize / 8 * channels as usize)) as i64;
                let pts = pts.unwrap_or(stream.last_pts);
                stream.last_pts = pts + frames * 90_000 / 48_000;
                keys.note(pid as u32, hns(pts), stream.pes_at);
                queue.push_back(Packet {
                    track: pid as u32,
                    data: pcm,
                    pts: hns(pts),
                    dts: hns(pts),
                    duration: to_hns(frames, 48_000),
                    keyframe: true,
                    discontinuity,
                });
            }
            Content::Ac3 => {
                let mut bytes = std::mem::take(&mut stream.carry);
                let from_pes = pts.map(|t| (t, 0));
                let mut time = if bytes.is_empty() { from_pes.or(stream.next_audio) } else { stream.next_audio.or(from_pes) };
                bytes.extend_from_slice(&data);
                let mut first = discontinuity;
                let mut at = 0;
                while let Some(length) = ac3_programme(&bytes[at..]) {
                    if length == 0 {
                        at += 1;
                        continue;
                    }
                    let frames = &bytes[at..at + length];
                    let Some(h) = crate::ac3::Header::parse(frames) else { break };
                    let (rate, count) = crate::ac3::stream_format(frames).unwrap_or((h.rate, 2));
                    let eac3 = h.eac3 || length > h.size;
                    if let TrackKind::Audio { codec, sample_rate, channels } = &mut track.kind
                        && (*sample_rate, *channels) != (rate, count)
                    {
                        (*sample_rate, *channels) = (rate, count);
                        if eac3 {
                            *codec = AudioCodec::Eac3;
                        }
                        *changed = true;
                    }
                    let samples_in = 256 * h.blocks as i64;
                    let (base, samples) = time.unwrap_or((0, 0));
                    let t = hns(base) + to_hns(samples, rate);
                    keys.note(pid as u32, t, stream.pes_at);
                    queue.push_back(Packet {
                        track: pid as u32,
                        data: frames.to_vec(),
                        pts: t,
                        dts: t,
                        duration: to_hns(samples_in, rate),
                        keyframe: true,
                        discontinuity: std::mem::take(&mut first),
                    });
                    time = Some((base, samples + samples_in));
                    at += length;
                }
                stream.carry = bytes[at..].to_vec();
                stream.next_audio = time;
            }
        }
    }

    /// Collects PSI sections of the PAT or PMT.
    fn section(&mut self, pid: u16, start: bool, payload: &[u8], tracks: &mut Vec<Track>) {
        let mut buffer = self.sections.remove(&pid).unwrap_or_default();
        if start {
            let pointer = payload[0] as usize;
            if !buffer.is_empty() {
                buffer.extend_from_slice(payload.get(1..1 + pointer).unwrap_or_default());
                self.tables(pid, buffer, tracks);
            }
            buffer = payload.get(1 + pointer..).unwrap_or_default().to_vec();
        } else if buffer.is_empty() {
            return;
        } else {
            buffer.extend_from_slice(payload);
        }
        let rest = self.tables(pid, buffer, tracks);
        if !rest.is_empty() {
            self.sections.insert(pid, rest);
        }
    }

    /// Reads the complete sections at the front of `data`; returns what's left.
    fn tables(&mut self, pid: u16, mut data: Vec<u8>, tracks: &mut Vec<Track>) -> Vec<u8> {
        loop {
            if data.first().is_none_or(|&b| b == 0xff) {
                return Vec::new();
            }
            if data.len() < 3 {
                return data;
            }
            let len = 3 + (u16::from_be_bytes([data[1], data[2]]) & 0xfff) as usize;
            if data.len() < len {
                return data;
            }
            let section: Vec<u8> = data.drain(..len).collect();
            match (pid, section[0]) {
                (0, 0) => self.pat(&section),
                // The service's name as the title.
                (0x11, 0x42) => {
                    if let Some((provider, name)) = crate::ts::read_sdt(&section) {
                        crate::metadata::set(&mut self.metadata, "title", &name);
                        crate::metadata::set(&mut self.metadata, "service_provider", &provider);
                    }
                }
                (_, 2) => self.pmt(&section, tracks),
                _ => {}
            }
        }
    }

    fn pat(&mut self, s: &[u8]) {
        let end = s.len().saturating_sub(4);
        let mut at = 8;
        while at + 4 <= end {
            let program = u16::from_be_bytes([s[at], s[at + 1]]);
            let pid = u16::from_be_bytes([s[at + 2] & 0x1f, s[at + 3]]);
            if program != 0 {
                if self.pmt_pid != Some(pid) {
                    self.pmt_pid = Some(pid);
                    self.pmt_version = None;
                }
                return;
            }
            at += 4;
        }
    }

    fn pmt(&mut self, s: &[u8], tracks: &mut Vec<Track>) {
        if s.len() < 16 || s[5] & 1 == 0 {
            return;
        }
        let version = (s[5] >> 1) & 0x1f;
        if self.pmt_version == Some(version) {
            return;
        }
        self.pmt_version = Some(version);
        self.pmt_seen = true;
        let end = s.len() - 4;
        let mut at = 12 + (u16::from_be_bytes([s[10], s[11]]) & 0xfff) as usize;
        let mut found = Vec::new();
        while at + 5 <= end {
            let stream_type = s[at];
            let pid = u16::from_be_bytes([s[at + 1] & 0x1f, s[at + 2]]);
            let info_len = (u16::from_be_bytes([s[at + 3], s[at + 4]]) & 0xfff) as usize;
            let info = s.get(at + 5..(at + 5 + info_len).min(end)).unwrap_or_default();
            at += 5 + info_len;
            let mut language = None;
            let mut registration = [0u8; 4];
            let mut ac3 = None;
            let mut dts = false;
            let mut opus = None;
            // DVB subtitles: their pages.
            let mut subtitling = None;
            let mut d = 0;
            while d + 2 <= info.len() {
                let (tag, len) = (info[d], info[d + 1] as usize);
                let body = info.get(d + 2..d + 2 + len).unwrap_or_default();
                match tag {
                    0x05 if body.len() >= 4 => registration.copy_from_slice(&body[..4]),
                    0x0a if body.len() >= 3 => {
                        language = Some(String::from_utf8_lossy(&body[..3]).into_owned()).filter(|l| l != "und")
                    }
                    0x6a => ac3 = Some(AudioCodec::Ac3),
                    0x7a => ac3 = Some(AudioCodec::Eac3),
                    // The DTS descriptor, or the DTS-HD one among the extension descriptors.
                    0x7b => dts = true,
                    0x7f if body.first() == Some(&0x0e) => dts = true,
                    0x7f if body.first() == Some(&0x80) => opus = opus_descriptor(&body[1..]),
                    0x59 if body.len() >= 8 => {
                        language = Some(String::from_utf8_lossy(&body[..3]).into_owned()).filter(|l| l != "und");
                        subtitling = Some(body[4..8].to_vec());
                    }
                    _ => {}
                }
                d += 2 + len;
            }
            let content = match stream_type {
                // 0x80 is MPEG-2 video in DigiCipher II (US cable) streams.
                0x01 | 0x02 | 0x80 => Content::Mpeg2Video,
                0x1b => Content::H264,
                0x24 => Content::Hevc,
                0x06 if &registration == b"HEVC" => Content::Hevc,
                0x0f => Content::Adts,
                0x03 | 0x04 => Content::Mpeg,
                0x81 | 0x87 => Content::Ac3,
                0x06 if ac3.is_some() || &registration == b"AC-3" || &registration == b"EAC3" => Content::Ac3,
                0x82 | 0x85 | 0x86 | 0x88 => Content::Dts,
                0x06 if dts || matches!(&registration, b"DTS1" | b"DTS2" | b"DTS3") => Content::Dts,
                0x06 if &registration == b"Opus" => Content::Opus,
                0x06 if &registration == b"BSSD" => Content::Aes3,
                0x90 => Content::Subtitles(SubtitleCodec::Pgs),
                0x06 if subtitling.is_some() => Content::Subtitles(SubtitleCodec::Dvb),
                _ => continue,
            };
            let ac3 = match (stream_type, &registration) {
                (0x87, _) | (_, b"EAC3") => AudioCodec::Eac3,
                _ => ac3.unwrap_or(AudioCodec::Ac3),
            };
            // Opus without its descriptor: stereo.
            let config = match content {
                Content::Opus => opus.or_else(|| opus_descriptor(&[2])).unwrap_or_default(),
                _ => subtitling.unwrap_or_default(),
            };
            found.push((pid, content, language, config, ac3));
        }
        let mut old = std::mem::take(&mut self.streams);
        let old_tracks = std::mem::take(tracks);
        for (pid, content, language, config, ac3) in found {
            let kind = match content {
                Content::H264 => TrackKind::Video { codec: VideoCodec::H264, width: 0, height: 0 },
                Content::Hevc => TrackKind::Video { codec: VideoCodec::Hevc, width: 0, height: 0 },
                Content::Mpeg2Video => TrackKind::Video { codec: VideoCodec::Mpeg2, width: 0, height: 0 },
                Content::Adts => TrackKind::Audio { codec: AudioCodec::Aac, sample_rate: 0, channels: 0 },
                Content::Mpeg => TrackKind::Audio { codec: AudioCodec::Mp3, sample_rate: 0, channels: 0 },
                Content::Ac3 => TrackKind::Audio { codec: ac3, sample_rate: 0, channels: 0 },
                Content::Dts => TrackKind::Audio { codec: AudioCodec::Dts, sample_rate: 0, channels: 0 },
                Content::Opus => TrackKind::Audio { codec: AudioCodec::Opus, sample_rate: 0, channels: 0 },
                Content::Aes3 => TrackKind::Audio { codec: AudioCodec::Pcm, sample_rate: 0, channels: 0 },
                Content::Subtitles(codec) => TrackKind::Subtitle { codec },
            };
            // A stream that stays keeps what was learned of it.
            let stream = old.remove(&pid).filter(|s| s.content == content);
            let kept = old_tracks.iter().find(|t| t.id == pid as u32).filter(|_| stream.is_some());
            tracks.push(match kept {
                Some(t) => Track { language, ..t.clone() },
                None => Track { id: pid as u32, kind, config, language, audio_start: None, audio_end: None },
            });
            self.streams.insert(
                pid,
                stream.unwrap_or_else(|| Stream::new(content)),
            );
        }
        if *tracks != old_tracks {
            self.changed = true;
        }
    }
}

// Fragmented MP4.

#[derive(Clone, Copy, Default)]
struct Defaults {
    duration: u32,
    size: u32,
    flags: u32,
}

/// What the `moov` says of a track.
struct Mp4Track {
    timescale: u32,
    /// Media time presentation starts at, in the timescale.
    delay: i64,
    defaults: Defaults,
    /// Decoding time the next fragment without a `tfdt` starts at.
    next: u64,
    video: Option<VideoCodec>,
    pcm: demux::PcmStorage,
}

/// One sample, placed from the start of its `moof`, or of the file for
/// a `moov`'s table.
#[derive(Clone)]
pub(crate) struct Placed {
    track: u32,
    pub offset: u64,
    pub size: u32,
    pub dts: u64,
    duration: u32,
    composition: i32,
    key: bool,
}

#[derive(Default)]
struct Mp4 {
    seen_moov: bool,
    changed: bool,
    tracks: HashMap<u32, Mp4Track>,
    /// Samples of the last `moof` and where it started in the stream.
    samples: Vec<Placed>,
    moof_at: u64,
    /// The samples the `moov` lists, by where they are in the file, and
    /// the next one to read.
    table: Vec<Placed>,
    cursor: usize,
    /// Reads the table by seeking, past the box structure.
    direct: bool,
    /// Inside an `mdat` the table points into: where it ends, if it says.
    mdat_end: Option<Option<u64>>,
    /// `mdat`s that came before the `moov`, kept until it tells what's in them.
    early: Vec<(u64, Vec<u8>)>,
    /// After a seek: per track, the decoding time reading starts from.
    from: HashMap<u32, u64>,
    /// What the `moov` says the media lasts, in 100 ns units.
    duration: Option<i64>,
    /// The file's tags.
    metadata: Vec<(String, String)>,
    cover: Option<Vec<u8>>,
}

impl Mp4 {
    fn step<R: Read>(&mut self, input: &mut Input<R>, tracks: &mut Vec<Track>, queue: &mut VecDeque<Packet>) -> Result<bool> {
        if self.direct {
            return self.next_sample(input, None, queue);
        }
        if let Some(end) = self.mdat_end {
            return self.next_sample(input, Some(end), queue);
        }
        let at = input.position;
        let Some(head) = input.take(8)? else {
            return Ok(false);
        };
        let kind: [u8; 4] = head[4..8].try_into().unwrap();
        let (size, head_len) = match u32_at(&head, 0).unwrap() {
            1 => {
                let Some(large) = input.take(8)? else {
                    return Ok(false);
                };
                (Some(u64::from_be_bytes(large.try_into().unwrap())), 16u64)
            }
            0 => (None, 8),
            size => (Some(size as u64), 8),
        };
        if size.is_some_and(|s| s < head_len) {
            return Err(Error::Unsupported("a broken MP4 box".into()));
        }
        if &kind == b"mdat" && !self.table.is_empty() {
            // Samples are read out of it one by one.
            self.mdat_end = Some(size.map(|s| at + s));
            return Ok(true);
        }
        let body = match size {
            Some(size) => match input.take((size - head_len) as usize)? {
                Some(body) => body,
                None => return Ok(false),
            },
            None => input.rest()?,
        };
        match &kind {
            b"moov" => self.moov(&body, tracks, queue),
            b"moof" => {
                self.moof_at = at;
                self.samples = self.moof(&body);
            }
            b"mdat" if !self.seen_moov => self.early.push((at + head_len, body)),
            b"mdat" => self.mdat(at + head_len, &body, queue),
            _ => {}
        }
        Ok(size.is_some())
    }

    /// Reads the next sample of the table: anywhere when `end` is `None`
    /// (seeking), else up to the end of the `mdat` being read.
    fn next_sample<R: Read>(&mut self, input: &mut Input<R>, end: Option<Option<u64>>, queue: &mut VecDeque<Packet>) -> Result<bool> {
        while let Some(s) = self.table.get(self.cursor) {
            let skipped = self.from.get(&s.track).is_some_and(|&from| s.dts < from)
                || (end.is_some() && s.offset < input.position);
            if skipped {
                self.cursor += 1;
                continue;
            }
            if let Some(Some(end)) = end
                && s.offset + s.size as u64 > end
            {
                break;
            }
            let s = self.table[self.cursor].clone();
            self.cursor += 1;
            if !input.go_to(s.offset)? {
                return Ok(false);
            }
            let Some(data) = input.take(s.size as usize)? else {
                // Past the end: a damaged table where seeking, else the stream ended.
                if end.is_none() {
                    input.position = u64::MAX;
                    continue;
                }
                return Ok(false);
            };
            if let Some(packet) = self.packet(&s, data) {
                queue.push_back(packet);
            }
            return Ok(true);
        }
        match end {
            // The rest of the `mdat` holds nothing listed.
            Some(Some(end)) => {
                self.mdat_end = None;
                input.go_to(end)
            }
            _ => Ok(false),
        }
    }

    /// A sample as a packet.
    fn packet(&self, s: &Placed, mut data: Vec<u8>) -> Option<Packet> {
        let track = self.tracks.get(&s.track)?;
        track.pcm.convert(&mut data);
        let scale = track.timescale;
        let dts = s.dts as i64 - track.delay;
        let pts = dts + s.composition as i64;
        Some(Packet {
            track: s.track,
            data,
            pts: to_hns(pts, scale),
            dts: to_hns(dts, scale),
            duration: to_hns(s.duration as i64, scale),
            keyframe: s.key || track.video.is_none(),
            discontinuity: false,
        })
    }

    /// Picks where reading starts for `time`; `None` without a table read by seeking.
    fn seek(&mut self, time: i64, tracks: &[Track]) -> Option<i64> {
        if !self.direct {
            return None;
        }
        let pts_of = |s: &Placed| {
            let track = &self.tracks[&s.track];
            to_hns(s.dts as i64 - track.delay + s.composition as i64, track.timescale)
        };
        let video = tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. }) && self.tracks.contains_key(&t.id)).map(|t| t.id);
        let mut from = HashMap::new();
        let mut target = time.max(0);
        if let Some(video) = video {
            let keys = self.table.iter().filter(|s| s.track == video && s.key);
            let before = keys.clone().filter(|s| pts_of(s) <= time).max_by_key(|s| s.dts);
            let key = before.or_else(|| keys.min_by_key(|s| s.dts))?;
            target = pts_of(key);
            from.insert(video, key.dts);
        }
        for &id in self.tracks.keys() {
            if Some(id) == video {
                continue;
            }
            // One sample before the one playing at the target: audio
            // decoders need the frame before to get the first one right.
            let mut before: Vec<u64> = self.table.iter().filter(|s| s.track == id && pts_of(s) <= target).map(|s| s.dts).collect();
            before.sort_unstable();
            from.insert(id, before.len().checked_sub(2).map_or(0, |i| before[i]));
        }
        self.cursor = self.table.iter().position(|s| from.get(&s.track).is_none_or(|&f| s.dts >= f)).unwrap_or(self.table.len());
        self.from = from;
        Some(target)
    }

    fn moov(&mut self, body: &[u8], tracks: &mut Vec<Track>, queue: &mut VecDeque<Packet>) {
        self.seen_moov = true;
        self.changed = true;
        self.table.clear();
        self.cursor = 0;
        self.duration = movie_duration(body);
        self.metadata = crate::metadata::from_moov(body);
        self.cover = crate::metadata::cover_from_moov(body);
        let mut defaults = HashMap::new();
        if let Some(mvex) = find(body, b"mvex") {
            for (_, _, trex) in children(&mvex[8..]).filter(|(kind, ..)| kind == b"trex") {
                if let (Some(id), Some(duration), Some(size), Some(flags)) =
                    (u32_at(trex, 12), u32_at(trex, 20), u32_at(trex, 24), u32_at(trex, 28))
                {
                    defaults.insert(id, Defaults { duration, size, flags });
                }
            }
        }
        self.tracks.clear();
        tracks.clear();
        for (_, _, trak) in children(body).filter(|(kind, ..)| kind == b"trak") {
            let Some(info) = demux::track(&trak[8..]) else {
                continue;
            };
            let language = find(&trak[8..], b"mdia").and_then(|mdia| find(&mdia[8..], b"mdhd")).and_then(|mdhd| {
                let code = u16::from_be_bytes(mdhd.get(if mdhd.get(8) == Some(&1) { 40..42 } else { 28..30 })?.try_into().ok()?);
                let letters: String = [10, 5, 0].iter().map(|s| (((code >> s) & 0x1f) as u8 + 0x60) as char).collect();
                (letters.chars().all(|c| c.is_ascii_lowercase()) && letters != "und").then_some(letters)
            });
            let (kind, video) = match info.media {
                Media::Video { fourcc, width, height } => {
                    let codec = match &fourcc {
                        b"avc1" | b"avc3" => VideoCodec::H264,
                        b"hvc1" | b"hev1" => VideoCodec::Hevc,
                        b"av01" => VideoCodec::Av1,
                        b"vp09" => VideoCodec::Vp9,
                        b"mp2v" => VideoCodec::Mpeg2,
                        code if crate::prores::is_prores(code) => VideoCodec::ProRes,
                        code if crate::mjpeg::is_mov_code(code) => VideoCodec::Mjpeg,
                        _ => continue,
                    };
                    let (mut width, mut height) = (width as u32, height as u32);
                    // The record's SPS gives the visible size where it can.
                    if let Some(size) = config_units(codec, &info.config).into_iter().find_map(|nal| sps_size(codec, &nal)) {
                        (width, height) = size;
                    }
                    (TrackKind::Video { codec, width, height }, Some(codec))
                }
                Media::Audio { codec, sample_rate, channels } => (TrackKind::Audio { codec, sample_rate, channels }, None),
                Media::Subtitle { codec, .. } => (TrackKind::Subtitle { codec }, None),
            };
            let audio = matches!(kind, TrackKind::Audio { .. });
            // PCM that QuickTime lists frame by frame is read a chunk at a time.
            let frame = match (&kind, pcm_format(&info.config)) {
                (TrackKind::Audio { codec: AudioCodec::Pcm, channels, .. }, Some((bits, _))) => {
                    bits / 8 * *channels as u32
                }
                _ => 0,
            };
            self.table.extend(sample_table(&trak[8..], info.id, frame));
            // Empty edits first start the track that late.
            let scale = movie_timescale(body).unwrap_or(info.timescale);
            let lead = (info.lead as u128 * info.timescale as u128 / scale.max(1) as u128) as i64;
            // Audio the edit list leaves out is the encoder's priming and padding.
            let audio_start = (audio && info.delay > 0).then(|| to_hns(info.lead as i64, scale));
            // The edit counts Layer III's 529 decoder samples, which the
            // decoder leaves out itself.
            let delay = match kind {
                TrackKind::Audio { codec: AudioCodec::Mp3, sample_rate, .. } if sample_rate > 0 => {
                    info.delay.saturating_sub(529 * info.timescale as u64 / sample_rate as u64)
                }
                _ => info.delay,
            };
            let audio_end = info.edit.filter(|_| audio).map(|edit| to_hns((info.lead + edit) as i64, scale));
            self.tracks.insert(info.id, Mp4Track {
                timescale: info.timescale,
                delay: delay as i64 - lead,
                defaults: defaults.get(&info.id).copied().unwrap_or_default(),
                next: 0,
                video,
                pcm: info.pcm,
            });
            tracks.push(Track { id: info.id, kind, config: info.config, language, audio_start, audio_end });
        }
        // Read in file order; tracks interleave there.
        self.table.sort_by_key(|s| s.offset);
        // Media that came first.
        for (data_at, body) in std::mem::take(&mut self.early) {
            let end = data_at + body.len() as u64;
            while let Some(s) = self.table.get(self.cursor).filter(|s| s.offset + s.size as u64 <= end) {
                let at = s.offset.checked_sub(data_at).map(|at| at as usize);
                if let Some(data) = at.and_then(|at| body.get(at..at + s.size as usize))
                    && let Some(packet) = self.packet(s, data.to_vec())
                {
                    queue.push_back(packet);
                }
                self.cursor += 1;
            }
        }
    }

    /// Places the samples of a `moof` body.
    fn moof(&mut self, body: &[u8]) -> Vec<Placed> {
        let mut out = Vec::new();
        // Without a base offset, a track's data follows the previous track's.
        let mut previous_end = 0u64;
        for (_, _, traf) in children(body).filter(|(kind, ..)| kind == b"traf") {
            let traf = &traf[8..];
            let Some(tfhd) = find(traf, b"tfhd") else { continue };
            let (Some(flags), Some(id)) = (u32_at(tfhd, 8), u32_at(tfhd, 12)) else { continue };
            let Some(track) = self.tracks.get_mut(&id) else { continue };
            let mut defaults = track.defaults;
            let mut at = 16;
            let mut base = None;
            if flags & 0x1 != 0 {
                base = tfhd.get(16..24).map(|b| u64::from_be_bytes(b.try_into().unwrap()));
                at += 8;
            }
            if flags & 0x2 != 0 {
                at += 4;
            }
            for (bit, field) in [(0x8, &mut defaults.duration), (0x10, &mut defaults.size), (0x20, &mut defaults.flags)] {
                if flags & bit != 0 {
                    *field = u32_at(tfhd, at).unwrap_or(*field);
                    at += 4;
                }
            }
            // An absolute base counts from the stream start, else from the `moof`.
            let base = match base {
                Some(base) => base.saturating_sub(self.moof_at),
                None if flags & 0x20000 != 0 => 0,
                None => previous_end,
            };
            let mut time = find(traf, b"tfdt")
                .and_then(|tfdt| {
                    if tfdt.get(8) == Some(&1) {
                        tfdt.get(12..20).map(|b| u64::from_be_bytes(b.try_into().unwrap()))
                    } else {
                        u32_at(tfdt, 12).map(u64::from)
                    }
                })
                .unwrap_or(track.next);
            let mut data_at = base;
            for (_, _, trun) in children(traf).filter(|(kind, ..)| kind == b"trun") {
                let (Some(version), Some(flags), Some(count)) = (trun.get(8).copied(), u32_at(trun, 8), u32_at(trun, 12)) else {
                    continue;
                };
                let flags = flags & 0x00ff_ffff;
                // A damaged count can't ask for more samples than an mdat could hold.
                let count = count.min(1 << 20);
                let mut at = 16;
                if flags & 0x1 != 0 {
                    data_at = (base as i64 + u32_at(trun, at).unwrap_or(0) as i32 as i64).max(0) as u64;
                    at += 4;
                }
                let mut first_flags = None;
                if flags & 0x4 != 0 {
                    first_flags = u32_at(trun, at);
                    at += 4;
                }
                for i in 0..count {
                    let mut field = |bit: u32, default: u32| -> Option<u32> {
                        if flags & bit == 0 {
                            return Some(default);
                        }
                        let value = u32_at(trun, at)?;
                        at += 4;
                        Some(value)
                    };
                    let (Some(duration), Some(size), Some(sample_flags), Some(composition)) = (
                        field(0x100, defaults.duration),
                        field(0x200, defaults.size),
                        field(0x400, defaults.flags),
                        field(0x800, 0),
                    ) else {
                        break;
                    };
                    let sample_flags = if i == 0 { first_flags.unwrap_or(sample_flags) } else { sample_flags };
                    let composition = if version == 0 { composition.min(i32::MAX as u32) as i32 } else { composition as i32 };
                    out.push(Placed {
                        track: id,
                        offset: data_at,
                        size,
                        dts: time,
                        duration,
                        composition,
                        key: sample_flags & 0x0001_0000 == 0,
                    });
                    data_at = data_at.saturating_add(size as u64);
                    time = time.saturating_add(duration as u64);
                }
            }
            track.next = time;
            previous_end = data_at;
        }
        out
    }

    /// Cuts the samples of the last `moof` out of an `mdat` body at `data_at`.
    fn mdat(&mut self, data_at: u64, body: &[u8], queue: &mut VecDeque<Packet>) {
        let mut packets = Vec::new();
        for s in std::mem::take(&mut self.samples) {
            let Some(start) = self.moof_at.saturating_add(s.offset).checked_sub(data_at) else { continue };
            let Some(data) = body.get(start as usize..(start as usize).saturating_add(s.size as usize)) else { continue };
            packets.extend(self.packet(&s, data.to_vec()));
        }
        // Tracks interleave by decoding time.
        packets.sort_by_key(|p| p.dts);
        queue.extend(packets);
    }
}

/// The `mvhd` timescale of a `moov` body.
fn movie_timescale(moov: &[u8]) -> Option<u32> {
    let mvhd = find(moov, b"mvhd")?;
    u32_at(mvhd, if mvhd.get(8) == Some(&1) { 28 } else { 20 }).filter(|&t| t > 0)
}

/// The `mvhd` duration of a `moov` body, or for fragments the `mehd` one.
fn movie_duration(moov: &[u8]) -> Option<i64> {
    let mvhd = find(moov, b"mvhd")?;
    let wide = mvhd.get(8) == Some(&1);
    let (timescale, duration) = if wide {
        (u32_at(mvhd, 28)?, u64::from_be_bytes(mvhd.get(32..40)?.try_into().ok()?))
    } else {
        (u32_at(mvhd, 20)?, u32_at(mvhd, 24)? as u64)
    };
    // Zero or all ones: not known.
    let known = |d: u64| d != 0 && d != u32::MAX as u64 && d != u64::MAX;
    let duration = if known(duration) {
        duration
    } else {
        let mehd = find(&find(moov, b"mvex")?[8..], b"mehd")?;
        let d = if mehd.get(8) == Some(&1) { u64::from_be_bytes(mehd.get(12..20)?.try_into().ok()?) } else { u32_at(mehd, 12)? as u64 };
        known(d).then_some(d)?
    };
    Some(to_hns(duration.min(i64::MAX as u64) as i64, timescale))
}

/// The samples a track's `stbl` lists, placed in the file.
/// The samples a `moov` lists for a track. `frame`: bytes of a PCM
/// frame, for PCM tracks; their samples of single frames are joined up
/// within each chunk.
pub(crate) fn sample_table(trak: &[u8], track: u32, frame: u32) -> Vec<Placed> {
    let stbl = find(trak, b"mdia")
        .and_then(|mdia| find(&mdia[8..], b"minf"))
        .and_then(|minf| find(&minf[8..], b"stbl"))
        .map(|stbl| &stbl[8..]);
    let Some(stbl) = stbl else { return Vec::new() };
    // A full box's entries, after its version, flags and count.
    let table = |name: &[u8; 4]| find(stbl, name).and_then(|b| Some((u32_at(b, 12)? as usize, b.get(16..)?)));
    let Some((fixed, stsz)) = table(b"stsz") else { return Vec::new() };
    // `stsz` has the fixed size where the count goes in other tables.
    let (count, sizes) = (u32_at(stsz, 0).unwrap_or(0) as usize, stsz.get(4..).unwrap_or_default());
    let count = if fixed == 0 { count.min(sizes.len() / 4) } else { count.min(1 << 22) };
    // QuickTime's PCM may say a size of 1 for each frame.
    let fixed = if fixed != 0 && (fixed as u32) < frame { frame as usize } else { fixed };
    let size_of = |i: usize| if fixed != 0 { fixed as u32 } else { u32_at(sizes, i * 4).unwrap_or(0) };
    let offsets: Vec<u64> = if let Some((n, data)) = table(b"stco") {
        data.as_chunks::<4>().0.iter().take(n).map(|b| u32::from_be_bytes(*b) as u64).collect()
    } else if let Some((n, data)) = table(b"co64") {
        data.as_chunks::<8>().0.iter().take(n).map(|b| u64::from_be_bytes(*b)).collect()
    } else {
        return Vec::new();
    };
    let Some((n, stsc)) = table(b"stsc") else { return Vec::new() };
    let runs: Vec<(u32, u32)> = stsc.as_chunks::<12>().0.iter().take(n).map(|e| (u32_at(e, 0).unwrap(), u32_at(e, 4).unwrap())).collect();

    let mut out = Vec::with_capacity(count);
    let mut run = 0;
    for (i, &chunk) in offsets.iter().enumerate() {
        let number = i as u32 + 1;
        while runs.get(run + 1).is_some_and(|r| r.0 <= number) {
            run += 1;
        }
        let Some(&(_, per_chunk)) = runs.get(run) else { break };
        let mut at = chunk;
        for _ in 0..per_chunk {
            if out.len() >= count {
                break;
            }
            let size = size_of(out.len());
            out.push(Placed { track, offset: at, size, dts: 0, duration: 0, composition: 0, key: true });
            at += size as u64;
        }
    }
    if let Some((n, stts)) = table(b"stts") {
        let (mut time, mut i) = (0u64, 0);
        for entry in stts.as_chunks::<8>().0.iter().take(n) {
            let (repeat, delta) = (u32_at(entry, 0).unwrap(), u32_at(entry, 4).unwrap());
            for _ in 0..repeat {
                let Some(s) = out.get_mut(i) else { break };
                (s.dts, s.duration) = (time, delta);
                time += delta as u64;
                i += 1;
            }
        }
    }
    if let Some((n, ctts)) = table(b"ctts") {
        let mut i = 0;
        for entry in ctts.as_chunks::<8>().0.iter().take(n) {
            let (repeat, offset) = (u32_at(entry, 0).unwrap(), u32_at(entry, 4).unwrap() as i32);
            for _ in 0..repeat {
                let Some(s) = out.get_mut(i) else { break };
                s.composition = offset;
                i += 1;
            }
        }
    }
    if frame > 0 && fixed as u32 == frame {
        // Runs of frames next to each other, up to 4096 a packet.
        let mut joined: Vec<Placed> = Vec::with_capacity(out.len() / 1024 + 1);
        for s in out {
            match joined.last_mut() {
                Some(last)
                    if last.offset + last.size as u64 == s.offset
                        && last.size < 4096 * frame
                        && last.dts + last.duration as u64 == s.dts =>
                {
                    last.size += s.size;
                    last.duration += s.duration;
                }
                _ => joined.push(s),
            }
        }
        return joined;
    }
    // Without `stss` every sample is a keyframe.
    if let Some((n, stss)) = table(b"stss") {
        for s in &mut out {
            s.key = false;
        }
        for entry in stss.as_chunks::<4>().0.iter().take(n) {
            if let Some(s) = (u32::from_be_bytes(*entry) as usize).checked_sub(1).and_then(|i| out.get_mut(i)) {
                s.key = true;
            }
        }
    }
    out
}

/// The parameter sets an `avcC` or `hvcC` holds.
pub(crate) fn config_units(codec: VideoCodec, record: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut read = |at: &mut usize| -> Option<()> {
        let size = u16::from_be_bytes(record.get(*at..*at + 2)?.try_into().ok()?) as usize;
        out.push(record.get(*at + 2..*at + 2 + size)?.to_vec());
        *at += 2 + size;
        Some(())
    };
    match codec {
        VideoCodec::H264 => {
            // SPS count in the low bits of byte 5, then the PPS count after them.
            let mut at = 6;
            let mut complete = true;
            for _ in 0..record.get(5).map_or(0, |c| c & 0x1f) {
                if read(&mut at).is_none() {
                    complete = false;
                    break;
                }
            }
            if complete && let Some(&count) = record.get(at) {
                at += 1;
                for _ in 0..count {
                    if read(&mut at).is_none() {
                        break;
                    }
                }
            }
        }
        VideoCodec::Hevc => {
            let mut at = 23;
            'arrays: for _ in 0..record.get(22).copied().unwrap_or(0) {
                let Some(count) = record.get(at + 1..at + 3).map(|b| u16::from_be_bytes([b[0], b[1]])) else { break };
                at += 3;
                for _ in 0..count {
                    if read(&mut at).is_none() {
                        break 'arrays;
                    }
                }
            }
        }
        VideoCodec::Av1
        | VideoCodec::Vp9
        | VideoCodec::Vp8
        | VideoCodec::Mpeg2
        | VideoCodec::ProRes
        | VideoCodec::Mjpeg => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_opus_access_units() {
        // A unit of 3 bytes trimming 312 samples, then one of 300 with an extension.
        let mut data = vec![0x7f, 0xf0, 3, 0x01, 0x38, 0xf8, 0xff, 0xfe];
        data.extend_from_slice(&[0x7f, 0xe4, 0xff, 45, 2, 9, 9]);
        data.extend(std::iter::repeat_n(0xf8, 300));
        let (unit, trim, used) = opus_unit(&data).unwrap();
        assert_eq!((unit, trim, used), (&[0xf8, 0xff, 0xfe][..], 312, 8));
        let (unit, trim, _) = opus_unit(&data[used..]).unwrap();
        assert_eq!((unit.len(), trim), (300, 0));
        // Codes 1 to 8 as the Vorbis channel order has them.
        let head = opus_descriptor(&[6]).unwrap();
        assert_eq!(head[9..], [6, 0, 0, 0x80, 0xbb, 0, 0, 0, 0, 1, 4, 2, 0, 4, 1, 2, 3, 5]);
        // Spelled out: 4 channels in 3 streams, 1 coupled, mapping 0 1 2 3 in 3 bits each.
        let head = opus_descriptor(&[0x81, 4, 1, 0b1001_0000, 0b0101_0011]).unwrap();
        assert_eq!(head[18..], [1, 3, 1, 0, 1, 2, 3]);
    }

    /// Video NAL units that carry pictures, whatever the framing.
    fn pictures(packet: &Packet, length_prefixed: bool, hevc: bool) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        if length_prefixed {
            let mut rest = &packet.data[..];
            while rest.len() > 4 {
                let size = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
                out.push(rest[4..4 + size].to_vec());
                rest = &rest[4 + size..];
            }
        } else {
            out = nal_units(&packet.data).map(<[u8]>::to_vec).collect();
        }
        // H.264 slices, or HEVC VCL units.
        out.retain(|nal| if hevc { (nal[0] >> 1) & 0x3f < 32 } else { (1..=5).contains(&(nal[0] & 0x1f)) });
        out
    }

    struct Read {
        tracks: Vec<Track>,
        video: Vec<(i64, i64, bool, Vec<Vec<u8>>)>,
        audio: Vec<(i64, Vec<u8>)>,
        all: Vec<Packet>,
    }

    /// Reads a file through `new`, or through `open` when `open`.
    fn read_all(path: &std::path::Path, open: bool) -> Read {
        let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let mut demuxer = if open { Demuxer::open(file).unwrap() } else { Demuxer::new(file).unwrap() };
        let tracks = demuxer.tracks().to_vec();
        let version = demuxer.tracks_version();
        let video_id = tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).unwrap().id;
        let audio_id = tracks.iter().find(|t| matches!(t.kind, TrackKind::Audio { .. })).unwrap().id;
        let video = tracks.iter().find(|t| t.id == video_id).unwrap();
        let prefixed = !video.config.is_empty();
        let hevc = matches!(video.kind, TrackKind::Video { codec: VideoCodec::Hevc, .. });
        let (mut video, mut audio, mut all) = (Vec::new(), Vec::new(), Vec::new());
        while let Some(p) = demuxer.read().unwrap() {
            if p.track == video_id {
                video.push((p.pts, p.dts, p.keyframe, pictures(&p, prefixed, hevc)));
            } else if p.track == audio_id {
                audio.push((p.pts, p.data.clone()));
            }
            all.push(p);
        }
        assert_eq!(demuxer.tracks_version(), version, "{}: tracks changed while reading", path.display());
        Read { tracks, video, audio, all }
    }

    /// Reads every file in TC_DEMUX_DIR, the same encoding in different
    /// containers, through `new` and `open`, and checks they give the same
    /// packets and times as `reference.mp4` there.
    #[test]
    #[ignore = "needs TC_DEMUX_DIR"]
    fn same_packets_from_every_container() {
        let dir = std::path::PathBuf::from(std::env::var("TC_DEMUX_DIR").unwrap());
        let reference = read_all(&dir.join("reference.mp4"), false);
        // Muxers may stretch a track's first sample, so times count from the
        // second; MPEG-TS rounds them to 90 kHz ticks, Matroska to milliseconds.
        let close = |a: &[i64], b: &[i64], within: i64| {
            let (a0, b0) = (a[1], b[1]);
            let bad = a.iter().zip(b).skip(1).position(|(x, y)| ((x - a0) - (y - b0)).abs() > within);
            if let Some(i) = bad.map(|i| i + 1) {
                eprintln!("  differ at {i}: {:?} vs {:?}", a[i.saturating_sub(1)..(i + 3).min(a.len())].iter().map(|x| x - a0).collect::<Vec<_>>(), b[i.saturating_sub(1)..(i + 3).min(b.len())].iter().map(|x| x - b0).collect::<Vec<_>>());
            }
            bad.is_none()
        };
        let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
        names.sort();
        for (path, open) in names.iter().flat_map(|p| [(p, false), (p, true)]) {
            let r = read_all(path, open);
            let video_same = r.video.len() == reference.video.len()
                && r.video.iter().zip(&reference.video).all(|(a, b)| a.3 == b.3 && a.2 == b.2);
            let audio_same = r.audio.len() == reference.audio.len() && r.audio.iter().zip(&reference.audio).all(|(a, b)| a.1 == b.1);
            let pts = |v: &[(i64, i64, bool, Vec<Vec<u8>>)]| v.iter().map(|x| x.0).collect::<Vec<_>>();
            let dts = |v: &[(i64, i64, bool, Vec<Vec<u8>>)]| v.iter().map(|x| x.1).collect::<Vec<_>>();
            let apts = |v: &[(i64, Vec<u8>)]| v.iter().map(|x| x.0).collect::<Vec<_>>();
            // Matroska keeps no decoding times.
            let matroska = path.extension().is_some_and(|e| e == "mkv" || e == "webm");
            let within = if matroska { 10_000 } else { 112 };
            let times_same = close(&pts(&r.video), &pts(&reference.video), within)
                && (matroska || close(&dts(&r.video), &dts(&reference.video), within))
                && close(&apts(&r.audio), &apts(&reference.audio), within);
            let keys = r.video.iter().filter(|v| v.2).count();
            eprintln!(
                "{}{}: {:?}; {} video ({keys} key), {} audio; same video {video_same}, audio {audio_same}, times {times_same}; first pts {} / {}",
                path.file_name().unwrap().to_string_lossy(),
                if open { " (open)" } else { "" },
                r.tracks.iter().map(|t| (t.id, &t.kind, t.config.len(), &t.language)).collect::<Vec<_>>(),
                r.video.len(),
                r.audio.len(),
                r.video[0].0,
                r.audio[0].0,
            );
            assert!(video_same && audio_same && times_same);
            assert!(matroska || r.all.windows(2).all(|w| w[0].track != w[1].track || w[0].dts <= w[1].dts));
        }
    }

    /// Opens TC_SEEK_FILE, an MP4, MOV, MPEG-TS or Matroska, seeks to times across it and
    /// checks each lands on the right keyframe and reads on as from the start.
    #[test]
    #[ignore = "needs TC_SEEK_FILE"]
    fn seeks() {
        let path = std::path::PathBuf::from(std::env::var("TC_SEEK_FILE").unwrap());
        let whole = read_all(&path, true);
        let video_id = whole.tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).unwrap().id;
        let keys: Vec<i64> = whole.video.iter().filter(|v| v.2).map(|v| v.0).collect();
        let end = whole.video.iter().map(|v| v.0).max().unwrap();
        let first = whole.all.iter().map(|p| p.pts).min().unwrap();
        let file = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
        let mut demuxer = Demuxer::open(file).unwrap();
        let duration = demuxer.duration().unwrap();
        eprintln!("duration {duration}, last picture at {end}, first time {first}");
        assert!(duration > end - first && duration < end - first + HNS_PER_SEC / 2);
        for i in 0..=12 {
            // Back and forth, before the start and past the end.
            let target = match i {
                0 => -HNS_PER_SEC,
                12 => end + HNS_PER_SEC,
                _ => (i as i64 * 7 % 11) * end / 10,
            };
            let at = demuxer.seek(target).unwrap();
            let expected = keys.iter().copied().filter(|&k| k <= target).max().unwrap_or(keys[0]);
            let mut video = Vec::new();
            let mut audio = Vec::new();
            for _ in 0..200 {
                let Some(p) = demuxer.read().unwrap() else { break };
                if p.track == video_id {
                    video.push((p.pts, p.data));
                } else {
                    audio.push(p.pts);
                }
            }
            let start = whole.video.iter().position(|v| v.0 == at).unwrap();
            let same = video.iter().zip(&whole.all.iter().filter(|p| p.track == video_id).collect::<Vec<_>>()[start..]).all(|(a, b)| a.0 == b.pts && a.1 == b.data);
            let audio_ok = audio.first().is_none_or(|&a| a <= at && a > at - HNS_PER_SEC / 10);
            eprintln!("seek {target}: at {at} (key {expected}), {} video then, same {same}, audio from {:?}", video.len(), audio.first());
            assert_eq!(at, expected);
            assert!(same && video[0].0 == at && audio_ok);
        }
    }

    /// Reads TC_TS_FILE, an MPEG-TS whose video PES start before the previous
    /// picture ends, and compares the video packet sizes with TC_TS_SIZES:
    /// `ffprobe -select_streams v -show_packets -show_entries packet=pts,dts,size,flags -of csv`.
    #[test]
    #[ignore = "needs TC_TS_FILE and TC_TS_SIZES"]
    fn splits_video_at_pictures() {
        let file = std::fs::File::open(std::env::var("TC_TS_FILE").unwrap()).unwrap();
        let mut demuxer = Demuxer::new(std::io::BufReader::new(file)).unwrap();
        let video = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).unwrap().id;
        let mut sizes = Vec::new();
        while let Some(p) = demuxer.read().unwrap() {
            if p.track == video {
                assert!(p.data.starts_with(&[0, 0, 1]) || p.data.starts_with(&[0, 0, 0, 1]), "packet {}", sizes.len());
                sizes.push(p.data.len());
            }
        }
        let expected: Vec<usize> = std::fs::read_to_string(std::env::var("TC_TS_SIZES").unwrap())
            .unwrap()
            .lines()
            .filter_map(|l| l.split(',').nth(3)?.parse().ok())
            .collect();
        let first = sizes.iter().zip(&expected).position(|(a, b)| a != b);
        eprintln!("{} packets, ffprobe {}; first difference {first:?}", sizes.len(), expected.len());
        assert_eq!(sizes, expected);
    }

    /// An MPEG-2 program stream, an MPEG-1 system stream, both with a time
    /// on the first piece alone, and the bare video give the same frames.
    #[test]
    fn reads_mpeg_program_streams() {
        let clip = crate::mpeg2dec::tests::CLIP;
        let pts = |v: u64| {
            let mut b = [0x21 | (v >> 29 & 0xe) as u8, (v >> 22) as u8, (v >> 14 | 1) as u8, (v >> 7) as u8, 0];
            b[4] = (v << 1 | 1) as u8;
            b
        };
        let mut program = [Vec::new(), Vec::new()];
        for (mpeg1, out) in [false, true].into_iter().zip(&mut program) {
            for (i, piece) in clip.chunks(700).enumerate() {
                if mpeg1 {
                    out.extend_from_slice(&[0, 0, 1, 0xba, 0x21, 0, 1, 0, 1, 0x80, 0, 1]);
                } else {
                    out.extend_from_slice(&[0, 0, 1, 0xba, 0x44, 0, 4, 0, 4, 1, 1, 0x89, 0xc3, 0xf8]);
                }
                let header: Vec<u8> = match (mpeg1, i) {
                    (true, 0) => pts(9000).to_vec(),
                    (true, _) => vec![0x0f],
                    (false, 0) => [&[0x80, 0x80, 5][..], &pts(9000)].concat(),
                    (false, _) => vec![0x80, 0, 0],
                };
                out.extend_from_slice(&[0, 0, 1, 0xe0]);
                out.extend_from_slice(&((header.len() + piece.len()) as u16).to_be_bytes());
                out.extend_from_slice(&header);
                out.extend_from_slice(piece);
            }
            out.extend_from_slice(&[0, 0, 1, 0xb9]);
        }
        let [mpeg2, mpeg1] = program;
        for data in [mpeg2, mpeg1, clip.to_vec()] {
            let mut demuxer = Demuxer::new(std::io::Cursor::new(data)).unwrap();
            let [track] = demuxer.tracks() else { panic!("{:?}", demuxer.tracks()) };
            assert!(matches!(track.kind, TrackKind::Video { codec: VideoCodec::Mpeg2, width: 64, height: 48, .. }));
            let mut packets = Vec::new();
            while let Some(p) = demuxer.read().unwrap() {
                packets.push(p);
            }
            assert_eq!(packets.len(), 16);
            assert!(packets.iter().flat_map(|p| &p.data).eq(clip));
            assert!(packets[0].keyframe && packets[8].keyframe);
            // Every frame 40 ms after the one before it in display order.
            let mut times: Vec<_> = packets.iter().map(|p| p.pts).collect();
            times.sort();
            assert!(times.windows(2).all(|w| w[1] - w[0] == 400_000), "{times:?}");
            assert!(packets.iter().all(|p| p.dts <= p.pts && p.duration == 400_000));
        }
    }

    /// Reads every file in TC_BARE_AUDIO_DIR, bare MP3, MP2 and ADTS of
    /// three seconds, and on Windows decodes them.
    #[test]
    #[ignore = "needs TC_BARE_AUDIO_DIR"]
    fn reads_bare_audio() {
        let dir = std::path::PathBuf::from(std::env::var("TC_BARE_AUDIO_DIR").unwrap());
        let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
        names.sort();
        for path in names {
            let file = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
            let mut demuxer = Demuxer::new(file).unwrap();
            let track = demuxer.tracks()[0].clone();
            let mut packets = Vec::new();
            while let Some(p) = demuxer.read().unwrap() {
                packets.push(p);
            }
            let last = packets.last().unwrap();
            let total = last.pts + last.duration;
            // Times count samples, so a frame length rounds either way by one.
            let even = packets.windows(2).all(|w| (w[1].pts - w[0].pts - w[0].duration).abs() <= 1);
            #[cfg(windows)]
            let decoded = {
                let mut decoder = crate::AudioDecoder::for_track(&track, None).unwrap();
                let mut samples = 0;
                for p in &packets {
                    decoder.decode(&p.data, p.pts).unwrap();
                    while let Some(frame) = decoder.receive() {
                        samples += frame.len();
                    }
                }
                decoder.flush().unwrap();
                while let Some(frame) = decoder.receive() {
                    samples += frame.len();
                }
                let TrackKind::Audio { sample_rate, .. } = track.kind else { unreachable!() };
                samples as f64 / sample_rate as f64
            };
            #[cfg(not(windows))]
            let decoded = total as f64 / HNS_PER_SEC as f64;
            eprintln!(
                "{}: {:?}, {} packets over {:.3} s, even {even}, duration {:?}, decoded {decoded:.3} s",
                path.file_name().unwrap().to_string_lossy(),
                track.kind,
                packets.len(),
                total as f64 / HNS_PER_SEC as f64,
                demuxer.duration().map(|d| d as f64 / HNS_PER_SEC as f64),
            );
            assert!(even && (2.95..3.2).contains(&(total as f64 / HNS_PER_SEC as f64)));
            assert!((2.95..3.2).contains(&decoded));
            assert!(demuxer.duration().is_none_or(|d| (2.95..3.1).contains(&(d as f64 / HNS_PER_SEC as f64))));
        }
    }

    /// Marks a discontinuity on a keyframe in the second half of
    /// TC_DEMUX_DIR's `a.ts` and finds it on that packet alone.
    #[test]
    #[ignore = "needs TC_DEMUX_DIR"]
    fn flags_discontinuities() {
        let dir = std::path::PathBuf::from(std::env::var("TC_DEMUX_DIR").unwrap());
        let mut data = std::fs::read(dir.join("a.ts")).unwrap();
        let count = data.len() / TS_PACKET;
        let marked = (count / 2..count)
            .find(|&i| {
                let p = &data[i * TS_PACKET..];
                p[1] & 0x40 != 0 && p[3] & 0x20 != 0 && p[4] > 0 && p[5] & 0x40 != 0
            })
            .unwrap();
        data[marked * TS_PACKET + 5] |= 0x80;
        let pid = u16::from_be_bytes([data[marked * TS_PACKET + 1] & 0x1f, data[marked * TS_PACKET + 2]]) as u32;
        let mut demuxer = Demuxer::new(&data[..]).unwrap();
        let mut flagged = Vec::new();
        while let Some(p) = demuxer.read().unwrap() {
            if p.discontinuity {
                flagged.push((p.track, p.keyframe));
            }
        }
        assert_eq!(flagged, [(pid, true)]);
    }

    /// Reads TC_DEMUX_DIR's files damaged: bytes changed and the end cut off.
    #[test]
    #[ignore = "needs TC_DEMUX_DIR"]
    fn survives_damage() {
        let dir = std::path::PathBuf::from(std::env::var("TC_DEMUX_DIR").unwrap());
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for entry in std::fs::read_dir(&dir).unwrap() {
            let original = std::fs::read(entry.unwrap().path()).unwrap();
            for round in 0..20 {
                let mut data = original.clone();
                for _ in 0..(round + 1) * 20 {
                    let at = next() as usize % data.len();
                    data[at] = next() as u8;
                }
                data.truncate(data.len() - next() as usize % (data.len() / 4));
                if let Ok(mut demuxer) = Demuxer::new(&data[..]) {
                    let mut count = 0;
                    while let Ok(Some(_)) = demuxer.read() {
                        count += 1;
                    }
                    assert!(count < 1_000_000);
                }
                if let Ok(mut demuxer) = Demuxer::open(std::io::Cursor::new(&data[..])) {
                    let mut count = 0;
                    while let Ok(Some(_)) = demuxer.read() {
                        count += 1;
                    }
                    assert!(count < 1_000_000);
                    let _ = demuxer.seek(count as i64 * 1000);
                    while let Ok(Some(_)) = demuxer.read() {}
                }
            }
        }
    }

    /// Decodes TC_DEMUX_DIR's video through [`crate::VideoDecoder`]: every
    /// frame comes out, in presentation order.
    #[test]
    #[cfg(windows)]
    #[ignore = "needs a GPU and TC_DEMUX_DIR"]
    fn decodes_what_it_reads() {
        let dir = std::path::PathBuf::from(std::env::var("TC_DEMUX_DIR").unwrap());
        let device = crate::d3d11va::tests::device();
        let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
        names.sort();
        for path in names {
            let mut demuxer = Demuxer::new(std::io::BufReader::new(std::fs::File::open(&path).unwrap())).unwrap();
            let track = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).unwrap().clone();
            let TrackKind::Video { codec, .. } = track.kind else { unreachable!() };
            let mut decoder = crate::VideoDecoder::new(&device, codec).unwrap();
            if !track.config.is_empty() {
                decoder.configure(&track.config).unwrap();
            }
            let (mut sent, mut times) = (0, Vec::new());
            while let Some(p) = demuxer.read().unwrap() {
                if p.track != track.id {
                    continue;
                }
                sent += 1;
                decoder.decode(&p.data, p.pts).unwrap();
                while let Some(f) = decoder.receive() {
                    times.push(f.time);
                }
            }
            decoder.flush().unwrap();
            while let Some(f) = decoder.receive() {
                times.push(f.time);
            }
            eprintln!("{}: {sent} sent, {} decoded", path.file_name().unwrap().to_string_lossy(), times.len());
            assert_eq!(times.len(), sent);
            assert!(times.windows(2).all(|w| w[0] < w[1]));
        }
    }
}
