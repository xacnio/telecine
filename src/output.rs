//! Where the writer's output goes: a file, the replay buffer, a live stream.
//!
//! The writer builds every fragment once. Each file restarts the timeline at
//! zero by patching the fragment's `mfhd` sequence and `tfdt` times, so a file
//! can start on any fragment: a replay save, or a recording started mid-session.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::clock::{rescale, HNS_PER_SEC};
use crate::codec::{AudioCodec, VideoCodec};
use crate::error::{Error, Result};
use crate::mux::{mfra, AudioTrack, VIDEO_TRACK};
use crate::mkv::MkvSink;
use crate::ts::TsSink;
use crate::hls_out::HlsSink;
use crate::side::{Side, SideWriter};
use crate::remux;
use crate::segments::{self, DiskRing};
use crate::stream::{Stream, StreamInfo, StreamStats};

/// One `moof` + `mdat`, with what a file needs to rebase it.
pub(crate) struct Fragment {
    /// The `moof` and, unless it is read from a file, the `mdat`.
    pub data: Vec<u8>,
    /// Length of the `moof`; only this part is patched.
    pub moof_len: usize,
    /// Offset of the `mfhd` sequence number.
    pub sequence_at: usize,
    /// `(offset, timescale, track)` of each `tfdt` decode time.
    pub times: Vec<(usize, u32, u32)>,
    /// Earliest track start and the video end, 100 ns.
    pub start: i64,
    pub end: i64,
    /// Starts with a keyframe: a file or a replay may begin here.
    pub key: bool,
    /// `(track, sample, samples)`: audio samples at the end of a track's
    /// `sample`th sample here that are encoder padding, for Matroska's
    /// discard padding.
    pub padding: Vec<(u32, u32, u32)>,
}

/// The file format of recordings, replay saves and files started mid-session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Container {
    /// Regular MP4 with the index in front. Written fragmented, so a crash still
    /// leaves a playable file, then rewritten when the file is finished.
    Mp4,
    /// Fragmented MP4: playable up to the last half second after a crash.
    #[default]
    Mp4Fragmented,
    /// Regular QuickTime MOV, finished like [`Container::Mp4`].
    Mov,
    /// Fragmented QuickTime MOV.
    MovFragmented,
    /// Matroska: playable up to the last half second after a crash.
    Mkv,
    /// WebM: Matroska for the web, with AV1, VP8 or VP9 video and Opus or
    /// Vorbis sound.
    WebM,
    /// MPEG transport stream, as broadcast and HLS use: H.264, HEVC or MPEG-2
    /// video with AAC, MP3, MP2, Opus, AC-3, E-AC-3 or DTS. Playable up to the
    /// last packet after a crash.
    Ts,
}

impl Container {
    /// Rewritten with the index in front when finished.
    fn progressive(self) -> bool {
        matches!(self, Self::Mp4 | Self::Mov)
    }

    /// Fails before anything is encoded when this container can't carry the codecs.
    pub(crate) fn check(self, video: VideoCodec, audio: Option<AudioCodec>) -> Result<()> {
        use AudioCodec::*;
        match self {
            Self::Mp4 | Self::Mp4Fragmented if video == VideoCodec::ProRes => {
                Err(Error::Unsupported("MP4 doesn't carry ProRes; MOV and Matroska do".into()))
            }
            Self::Mp4 | Self::Mp4Fragmented if video == VideoCodec::Mjpeg => {
                Err(Error::Unsupported("MP4 output doesn't carry Motion JPEG; MOV and Matroska do".into()))
            }
            Self::WebM if !matches!(video, VideoCodec::Av1 | VideoCodec::Vp9 | VideoCodec::Vp8) => {
                Err(Error::Unsupported("WebM carries AV1, VP8 or VP9 video only".into()))
            }
            Self::WebM if audio.is_some_and(|a| !matches!(a, Opus | Vorbis)) => {
                Err(Error::Unsupported("WebM carries Opus or Vorbis sound only".into()))
            }
            Self::Ts if !matches!(video, VideoCodec::H264 | VideoCodec::Hevc | VideoCodec::Mpeg2) => {
                Err(Error::Unsupported("MPEG-TS output carries H.264, HEVC and MPEG-2 video".into()))
            }
            Self::Ts if audio.is_some_and(|a| !matches!(a, Aac | HeAac | HeAacV2 | Mp3 | Opus | Ac3 | Eac3 | Dts | Pcm)) => {
                Err(Error::Unsupported("MPEG-TS output carries AAC, MP3, MP2, Opus, AC-3, E-AC-3, DTS or PCM sound".into()))
            }
            Self::Mp4 | Self::Mp4Fragmented | Self::Mov | Self::MovFragmented if audio == Some(Vorbis) => {
                Err(Error::Unsupported("MP4 and MOV output don't carry Vorbis".into()))
            }
            _ => Ok(()),
        }
    }

    /// Fails when this container can't carry a copied audio track as it is.
    pub(crate) fn carries(self, audio: &AudioTrack) -> Result<()> {
        let mp4 = matches!(self, Self::Mp4 | Self::Mp4Fragmented | Self::Mov | Self::MovFragmented);
        // Their sample entries need a configuration box, from an MP4 source or a first frame.
        let from_mp4 = |name: &str| Err(Error::Unsupported(format!("MP4 and MOV output need a frame of {name} first")));
        match audio.codec {
            AudioCodec::Ac3 if mp4 && audio.config.is_empty() => from_mp4("AC-3"),
            AudioCodec::Eac3 if mp4 && audio.config.is_empty() => from_mp4("E-AC-3"),
            AudioCodec::Dts if mp4 && audio.config.len() < 14 => from_mp4("DTS"),
            // ISO's PCM sample entries take 16 bits and up; QuickTime's take 8.
            AudioCodec::Pcm
                if matches!(self, Self::Mp4 | Self::Mp4Fragmented)
                    && crate::demuxer::pcm_format(&audio.config).is_some_and(|(bits, _)| bits == 8) =>
            {
                Err(Error::Unsupported("MP4 output carries PCM of 16 bits and up; MOV takes 8-bit".into()))
            }
            // As SMPTE 302M.
            AudioCodec::Pcm
                if self == Self::Ts
                    && (audio.sample_rate != 48_000
                        || !matches!(audio.channels, 2 | 4 | 6 | 8)
                        || !matches!(crate::demuxer::pcm_format(&audio.config), Some((16 | 24, false)))) =>
            {
                Err(Error::Unsupported("MPEG-TS output carries PCM of 16 or 24 bits at 48 kHz in 2, 4, 6 or 8 channels".into()))
            }
            _ => Ok(()),
        }
    }
}

/// What a file holds besides its tracks: its tags and a cover picture.
#[derive(Clone, Debug, Default)]
pub(crate) struct FileTags {
    pub tags: Vec<(String, String)>,
    /// JPEG or PNG.
    pub cover: Option<Vec<u8>>,
}

impl From<Vec<(String, String)>> for FileTags {
    fn from(tags: Vec<(String, String)>) -> Self {
        Self { tags, cover: None }
    }
}

/// A file being written, in any container.
pub(crate) enum FileSink {
    Mp4(Mp4File),
    Mkv(MkvSink),
    Ts(TsSink),
    /// An HLS playlist and its segments.
    Hls(HlsSink),
}

impl FileSink {
    pub fn create(path: &Path, init: &[u8], container: Container) -> Result<Self> {
        Self::create_segmented(path, init, container, None)
    }

    /// Like [`FileSink::create`]; a playlist (`.m3u8`) gets segments of
    /// `segment` (100 ns), 6 s by default.
    pub fn create_segmented(path: &Path, init: &[u8], container: Container, segment: Option<i64>) -> Result<Self> {
        if crate::hls_out::is_playlist(path) {
            return Ok(Self::Hls(HlsSink::create(path, init, container, segment)?));
        }
        Ok(match container {
            Container::Mkv => Self::Mkv(MkvSink::create(path, init, false)?),
            Container::WebM => Self::Mkv(MkvSink::create(path, init, true)?),
            Container::Ts => Self::Ts(TsSink::create(path, init)?),
            _ => Self::Mp4(Mp4File::create(path, init, container)?),
        })
    }

    pub fn bytes(&self) -> u64 {
        match self {
            Self::Mp4(file) => file.bytes(),
            Self::Mkv(file) => file.bytes(),
            Self::Ts(file) => file.bytes(),
            Self::Hls(file) => file.bytes(),
        }
    }

    pub fn fragment(&mut self, fragment: &Fragment) -> Result<()> {
        match self {
            Self::Mp4(file) => file.fragment(fragment),
            Self::Mkv(file) => file.fragment(fragment, &fragment.data),
            Self::Ts(file) => file.fragment(fragment, &fragment.data),
            Self::Hls(file) => file.fragment(fragment, &fragment.data),
        }
    }

    /// Like [`FileSink::fragment`] for a fragment whose `mdat` is read from `mdat`.
    pub fn fragment_from(&mut self, fragment: &Fragment, mdat: &mut impl Read) -> Result<()> {
        match self {
            Self::Mp4(file) => file.fragment_from(fragment, mdat),
            Self::Mkv(file) => {
                let mut data = fragment.data[..fragment.moof_len].to_vec();
                mdat.read_to_end(&mut data)?;
                file.fragment(fragment, &data)
            }
            Self::Ts(file) => {
                let mut data = fragment.data[..fragment.moof_len].to_vec();
                mdat.read_to_end(&mut data)?;
                file.fragment(fragment, &data)
            }
            Self::Hls(file) => {
                let mut data = fragment.data[..fragment.moof_len].to_vec();
                mdat.read_to_end(&mut data)?;
                file.fragment(fragment, &data)
            }
        }
    }

    /// Hides `samples` of encoder padding at the end of audio track `track`
    /// where the container says so at the end: a regular MP4's edit list.
    pub fn pad_end(&mut self, track: u32, samples: u64) {
        if let Self::Mp4(file) = self
            && samples > 0
        {
            file.padding.push((track, samples));
        }
    }

    pub fn finish(self) -> Result<u64> {
        match self {
            Self::Mp4(file) => file.finish(),
            Self::Mkv(file) => file.finish(),
            Self::Ts(file) => file.finish(),
            Self::Hls(file) => file.finish(),
        }
    }
}

/// A fragmented MP4 file being written.
pub(crate) struct Mp4File {
    path: PathBuf,
    container: Container,
    out: BufWriter<File>,
    offset: u64,
    sequence: u32,
    /// Subtracted from every time, 100 ns.
    base: Option<i64>,
    /// `(decode time, moof offset)` per fragment of the track indexed: the
    /// video, or the first audio track of a file without one.
    index: Vec<(u64, u64)>,
    index_track: Option<u32>,
    /// Video end so far, 100 ns after `base`.
    end: i64,
    /// Where the `mehd` length goes in the file, and the movie timescale.
    mehd: Option<(u64, u32)>,
    /// `(track, samples)` of padding the edit lists leave out.
    padding: Vec<(u32, u64)>,
}

impl Mp4File {
    pub fn create(path: &Path, init: &[u8], container: Container) -> Result<Self> {
        let file = File::create(path)?;
        let mut sink = Self {
            path: path.to_path_buf(),
            container,
            out: BufWriter::with_capacity(4 << 20, file),
            offset: 0,
            sequence: 0,
            base: None,
            index: Vec::new(),
            index_track: None,
            end: 0,
            mehd: None,
            padding: Vec::new(),
        };
        // A fragmented file says its length in an `mehd`, filled in by `finish`;
        // players read it as the length. A regular file gets a new index instead.
        let with = (!container.progressive()).then(|| with_mehd(init)).flatten();
        let init = with.as_ref().map_or(init, |(init, ..)| init.as_slice());
        let ftyp = u32::from_be_bytes(init[..4].try_into().unwrap()) as usize;
        match container {
            Container::Mov | Container::MovFragmented => {
                // The init segment starts with its `ftyp`; QuickTime wants its own,
                // and its own PCM sample entries.
                sink.write(&remux::qt_ftyp())?;
                sink.write(&remux::qt_pcm(&init[ftyp..]))?;
            }
            _ => sink.write(init)?,
        }
        if let Some((_, at, timescale)) = with {
            sink.mehd = Some((sink.offset - (init.len() - at) as u64, timescale));
        }
        Ok(sink)
    }

    pub fn bytes(&self) -> u64 {
        self.offset
    }

    fn write(&mut self, data: &[u8]) -> Result<()> {
        self.out.write_all(data)?;
        self.offset += data.len() as u64;
        Ok(())
    }

    pub fn fragment(&mut self, fragment: &Fragment) -> Result<()> {
        if self.moof(fragment)? {
            self.write(&fragment.data[fragment.moof_len..])?;
            // Each fragment reaches the disk whole.
            self.out.flush()?;
        }
        Ok(())
    }

    pub fn fragment_from(&mut self, fragment: &Fragment, mdat: &mut impl Read) -> Result<()> {
        if self.moof(fragment)? {
            self.offset += std::io::copy(mdat, &mut self.out)?;
            self.out.flush()?;
        }
        Ok(())
    }

    /// Writes the rebased `moof`; false while waiting for the first keyframe.
    fn moof(&mut self, fragment: &Fragment) -> Result<bool> {
        if self.base.is_none() && !fragment.key {
            return Ok(false);
        }
        let base = *self.base.get_or_insert(fragment.start);
        self.end = self.end.max(fragment.end - base);
        self.sequence += 1;
        let mut moof = fragment.data[..fragment.moof_len].to_vec();
        moof[fragment.sequence_at..fragment.sequence_at + 4].copy_from_slice(&self.sequence.to_be_bytes());
        // The video track comes first in a fragment that has one.
        let first = fragment.times.first().map(|t| t.2);
        let indexed = *self.index_track.get_or_insert(first.unwrap_or(VIDEO_TRACK));
        for &(at, timescale, track) in &fragment.times {
            let time = u64::from_be_bytes(moof[at..at + 8].try_into().unwrap());
            let time = time.saturating_sub(rescale(base, timescale).max(0) as u64);
            moof[at..at + 8].copy_from_slice(&time.to_be_bytes());
            if track == indexed && fragment.key {
                self.index.push((time, self.offset));
            }
        }
        self.write(&moof)?;
        Ok(true)
    }

    /// Ends the file and, for a regular MP4 or MOV, rewrites it with the index
    /// in front. If that fails the fragmented file stays.
    pub fn finish(mut self) -> Result<u64> {
        let index = std::mem::take(&mut self.index);
        self.write(&mfra(self.index_track.unwrap_or(VIDEO_TRACK), &index))?;
        self.out.flush()?;
        if let Some((at, timescale)) = self.mehd {
            let file = self.out.get_mut();
            file.seek(SeekFrom::Start(at))?;
            file.write_all(&(rescale(self.end, timescale).max(0) as u64).to_be_bytes())?;
            file.seek(SeekFrom::End(0))?;
        }
        self.out.get_ref().sync_all()?;
        if !self.container.progressive() {
            return Ok(self.offset);
        }
        let Self { path, container, out, padding, .. } = self;
        drop(out);
        let temp = remux_temp(&path);
        let result = File::open(&path)
            .map_err(Error::from)
            .and_then(|mut src| remux::progressive(&mut src, &temp, container, &padding));
        match result {
            Ok(size) => {
                std::fs::rename(&temp, &path)?;
                Ok(size)
            }
            Err(err) => {
                let _ = std::fs::remove_file(&temp);
                Err(Error::Unsupported(format!("{err}; the fragmented file was kept")))
            }
        }
    }
}

/// The movie timescale and, if `init` has one, where a version 1 `mehd`
/// keeps the length; also where `mvex` is, for adding one.
fn mehd_in(init: &[u8]) -> Option<(u32, Option<usize>, Option<usize>)> {
    use crate::demux::{children, u32_at};
    let (_, moov_at, moov) = children(init).find(|(kind, ..)| kind == b"moov")?;
    let mut timescale = None;
    let (mut mvex_at, mut mehd_at) = (None, None);
    for (kind, at, body) in children(&moov[8..]) {
        match &kind {
            b"mvhd" => timescale = u32_at(body, if body.get(8) == Some(&1) { 28 } else { 20 }),
            b"mvex" => {
                let at = moov_at + 8 + at;
                mvex_at = Some(at);
                mehd_at = children(&body[8..])
                    .find(|(kind, _, mehd)| kind == b"mehd" && mehd.get(8) == Some(&1) && mehd.len() >= 20)
                    .map(|(_, mehd, _)| at + 8 + mehd + 12);
            }
            _ => {}
        }
    }
    Some((timescale.filter(|&t| t > 0)?, mehd_at, mvex_at))
}

/// Where `init` keeps its length in a version 1 `mehd`, and the movie timescale.
pub(crate) fn mehd_field(init: &[u8]) -> Option<(usize, u32)> {
    let (timescale, mehd_at, _) = mehd_in(init)?;
    Some((mehd_at?, timescale))
}

/// `init` with an empty version 1 `mehd` at the start of its `mvex`, where its
/// length goes, and the movie timescale. `None` if `init` has no `mvex` or
/// already has an `mehd`.
fn with_mehd(init: &[u8]) -> Option<(Vec<u8>, usize, u32)> {
    let (timescale, None, Some(mvex_at)) = mehd_in(init)? else { return None };
    let moov_at = crate::demux::children(init).find(|(kind, ..)| kind == b"moov")?.1;
    let mut out = init.to_vec();
    out.splice(mvex_at + 8..mvex_at + 8, [&20u32.to_be_bytes()[..], b"mehd", &[1, 0, 0, 0], &[0; 8]].concat());
    for at in [moov_at, mvex_at] {
        let size = crate::demux::u32_at(&out, at)? + 20;
        out[at..at + 4].copy_from_slice(&size.to_be_bytes());
    }
    Some((out, mvex_at + 8 + 12, timescale))
}

/// Where a regular MP4 or MOV is rewritten before it replaces the file.
pub(crate) fn remux_temp(path: &Path) -> PathBuf {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".remux");
    path.with_file_name(name)
}

/// The last seconds of fragments, in memory.
pub(crate) struct Ring {
    window: i64,
    fragments: VecDeque<Arc<Fragment>>,
    bytes: usize,
}

impl Ring {
    pub fn new(seconds: u32) -> Self {
        Self { window: seconds as i64 * HNS_PER_SEC, fragments: VecDeque::new(), bytes: 0 }
    }

    fn push(&mut self, fragment: Arc<Fragment>) {
        self.bytes += fragment.data.len();
        self.fragments.push_back(fragment);
        // Drop the oldest keyframe interval while the rest still cover the window.
        let end = self.fragments.back().map_or(0, |f| f.end);
        while let Some(next) = self.fragments.iter().skip(1).position(|f| f.key).map(|i| i + 1) {
            if end - self.fragments[next].start < self.window {
                break;
            }
            for old in self.fragments.drain(..next) {
                self.bytes -= old.data.len();
            }
        }
    }
}

/// Where the replay buffer lives.
enum Buffer {
    Memory(Ring),
    Disk(DiskRing),
}

/// The writer's outputs, shared with the recorder so files can start and stop
/// while it runs.
pub(crate) struct Outputs {
    init: Option<Arc<Vec<u8>>>,
    /// A file waiting for the init segment.
    pending: Option<PathBuf>,
    file: Option<FileSink>,
    ring: Option<Buffer>,
    container: Container,
    stream: Option<Stream>,
    stream_info: Option<StreamInfo>,
    /// Stats of the stream the writer ended last.
    pub ended_stream: Option<StreamStats>,
    /// Tags written into files.
    metadata: Vec<(String, String)>,
    /// A cover picture written into files.
    cover: Option<Vec<u8>>,
    /// Subtitle tracks and chapters written into files.
    side: SideWriter,
    /// HLS segment length, 100 ns.
    segment: Option<i64>,
}

impl Outputs {
    pub fn new(
        file: Option<PathBuf>,
        container: Container,
        replay_secs: Option<u32>,
        replay_dir: Option<&Path>,
    ) -> Result<Self> {
        let ring = match (replay_secs, replay_dir) {
            (Some(secs), Some(dir)) => Some(Buffer::Disk(DiskRing::new(dir, secs)?)),
            (Some(secs), None) => Some(Buffer::Memory(Ring::new(secs))),
            (None, _) => None,
        };
        Ok(Self {
            init: None,
            pending: file,
            file: None,
            ring,
            container,
            stream: None,
            stream_info: None,
            ended_stream: None,
            metadata: Vec::new(),
            cover: None,
            side: SideWriter::default(),
            segment: None,
        })
    }

    /// Subtitle tracks and chapters for the files, where the container
    /// carries them; none go into an HLS playlist's segments.
    pub fn with_side(mut self, side: &Side) -> Self {
        let playlist = self.pending.as_deref().is_some_and(crate::hls_out::is_playlist);
        let mut side = side.clone();
        if playlist {
            (side.subtitles, side.chapters) = (Vec::new(), Vec::new());
        }
        self.side = SideWriter::new(&side, self.container);
        self.segment = side.hls_segment.map(|d| (d.as_nanos() / 100).min(i64::MAX as u128) as i64);
        self
    }

    /// Tags for the files, and a cover picture, in the init segment's `moov`.
    pub fn with_metadata(mut self, metadata: impl Into<FileTags>) -> Self {
        let FileTags { tags, cover } = metadata.into();
        (self.metadata, self.cover) = (tags, cover);
        self
    }

    pub fn init(&mut self, data: Vec<u8>) -> Result<()> {
        let data = match (self.metadata.is_empty(), &self.cover) {
            (true, None) => data,
            (_, cover) => crate::metadata::with_tags_and_cover(&data, &self.metadata, cover.as_deref()),
        };
        let data = if self.side.is_empty() { data } else { self.side.init(&data) };
        self.init = Some(Arc::new(data));
        if let Some(path) = self.pending.take() {
            self.open(&path)?;
        }
        Ok(())
    }

    fn open(&mut self, path: &Path) -> Result<()> {
        let init = self.init.as_ref().expect("init segment");
        self.file = Some(FileSink::create_segmented(path, init, self.container, self.segment)?);
        Ok(())
    }

    pub fn fragment(&mut self, mut fragment: Fragment) -> Result<()> {
        self.side.fragment(&mut fragment);
        if let Some(file) = &mut self.file {
            file.fragment(&fragment)?;
        }
        match &mut self.ring {
            Some(Buffer::Memory(ring)) => ring.push(Arc::new(fragment)),
            Some(Buffer::Disk(ring)) => ring.push(self.init.as_ref().expect("init segment"), &fragment)?,
            None => {}
        }
        Ok(())
    }

    pub fn set_stream_info(&mut self, info: StreamInfo) {
        self.stream_info = Some(info);
    }

    /// A video sample for the stream, with times shifted like the file's.
    pub fn stream_video(&mut self, dts: i64, pts: i64, key: bool, data: &[u8]) {
        if let (Some(stream), Some(info)) = (&mut self.stream, &self.stream_info) {
            stream.video(info, dts, pts, key, data);
        }
    }

    pub fn stream_audio(&mut self, track: usize, pts: i64, data: &[u8]) {
        if let (Some(stream), Some(info)) = (&mut self.stream, &self.stream_info) {
            stream.audio(info, track, pts, data);
        }
    }

    /// Installs a connected stream; it starts at the next keyframe. A stream
    /// that already failed is replaced.
    pub fn start_stream(&mut self, stream: Stream) -> Result<Option<Stream>> {
        if self.stream.as_ref().is_some_and(|s| s.stats().live) {
            return Err(Error::Unsupported("a stream is already running".into()));
        }
        Ok(self.stream.replace(stream))
    }

    /// Takes the stream; finish it outside the lock.
    pub fn take_stream(&mut self) -> Option<Stream> {
        self.stream.take()
    }

    pub fn stream_stats(&self) -> Option<StreamStats> {
        self.stream.as_ref().map(Stream::stats)
    }

    pub fn file_bytes(&self) -> u64 {
        self.file.as_ref().map_or(0, FileSink::bytes)
    }

    pub fn replay_bytes(&self) -> u64 {
        match &self.ring {
            Some(Buffer::Memory(ring)) => ring.bytes as u64,
            Some(Buffer::Disk(ring)) => ring.bytes(),
            None => 0,
        }
    }

    pub fn start_file(&mut self, path: &Path) -> Result<()> {
        if self.file.is_some() || self.pending.is_some() {
            return Err(Error::Unsupported("a file is already being written".into()));
        }
        match self.init {
            Some(_) => self.open(path),
            None => {
                self.pending = Some(path.to_path_buf());
                Ok(())
            }
        }
    }

    /// Takes the open file; finish it outside the lock.
    pub fn take_file(&mut self) -> Option<FileSink> {
        self.pending = None;
        self.file.take()
    }

    /// What a replay save needs, taken under the lock: the buffered fragments,
    /// or handles to the segment files.
    pub fn replay(&self) -> Result<Replay> {
        let nothing = || Error::Unsupported("nothing buffered yet".into());
        match &self.ring {
            None => Err(Error::Unsupported("no replay buffer".into())),
            Some(Buffer::Memory(ring)) => {
                let init = self.init.clone().ok_or_else(nothing)?;
                if ring.fragments.is_empty() {
                    return Err(nothing());
                }
                let fragments = ring.fragments.iter().cloned().collect();
                Ok(Replay { container: self.container, source: Source::Memory { init, fragments } })
            }
            Some(Buffer::Disk(ring)) => Ok(Replay { container: self.container, source: Source::Disk(ring.files()) }),
        }
    }
}

/// A snapshot of the replay buffer.
pub(crate) struct Replay {
    container: Container,
    source: Source,
}

enum Source {
    Memory { init: Arc<Vec<u8>>, fragments: Vec<Arc<Fragment>> },
    Disk(Vec<File>),
}

/// Writes the newest `seconds` (all when `None`) of a replay to `path`.
pub(crate) fn save_replay(path: &Path, replay: Replay, seconds: Option<u32>) -> Result<Duration> {
    let (init, fragments) = match replay.source {
        Source::Memory { init, fragments } => (init, fragments),
        Source::Disk(files) => return segments::save(path, files, seconds, replay.container),
    };
    let (first, length) = clip(&fragments, |f| f.as_ref(), seconds);
    let mut sink = FileSink::create(path, &init, replay.container)?;
    for fragment in &fragments[first..] {
        sink.fragment(fragment)?;
    }
    sink.finish()?;
    Ok(length)
}

/// The fragment a clip of the newest `seconds` starts at, and the clip's length.
pub(crate) fn clip<T>(items: &[T], fragment: impl Fn(&T) -> &Fragment, seconds: Option<u32>) -> (usize, Duration) {
    let end = items.last().map_or(0, |f| fragment(f).end);
    let first = match seconds {
        // The latest keyframe that still starts early enough.
        Some(secs) => {
            let from = end - secs as i64 * HNS_PER_SEC;
            items.iter().rposition(|f| fragment(f).key && fragment(f).start <= from).unwrap_or(0)
        }
        None => 0,
    };
    let start = items.get(first).map_or(end, |f| fragment(f).start);
    (first, Duration::from_nanos(((end - start).max(0) * 100) as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fragment(start_secs: f64, key: bool) -> Arc<Fragment> {
        let at = |secs: f64| (secs * HNS_PER_SEC as f64) as i64;
        Arc::new(Fragment {
            data: vec![0; 10],
            moof_len: 0,
            sequence_at: 0,
            times: Vec::new(),
            start: at(start_secs),
            end: at(start_secs + 0.5),
            key,
            padding: Vec::new(),
        })
    }

    #[test]
    fn ring_keeps_the_window_from_a_keyframe() {
        let mut ring = Ring::new(3);
        // A keyframe every 2 s, a fragment every 0.5 s, 10 s in all.
        for i in 0..20 {
            ring.push(fragment(i as f64 * 0.5, i % 4 == 0));
        }
        let first = ring.fragments.front().unwrap();
        assert!(first.key);
        // Ends at 10 s: from the 8 s keyframe only 2 s remain, so the 6 s one stays first.
        assert_eq!(first.start, 6 * HNS_PER_SEC);
        assert_eq!(ring.bytes, ring.fragments.len() * 10);
    }
}
