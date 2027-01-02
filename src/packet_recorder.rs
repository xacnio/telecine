//! Recording packets that are already coded, such as a live stream read with
//! [`Demuxer`](crate::Demuxer): to a file, a replay buffer and an RTMP
//! stream, without decoding or encoding anything.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::clock::HNS_PER_SEC;
use crate::demuxer::{config_units, Packet, Track, TrackKind};
use crate::codec::AudioCodec;
use crate::error::{Error, Result};
use crate::mux::{self, AudioTrack, MuxConfig, MuxMsg, MuxStats};
use crate::output::{self, Container, FileTags, Outputs};
use crate::stream::{Stream, StreamStats};
use crate::VideoCodec;

/// Audio packets held until the first video keyframe.
const EARLY_PACKETS: usize = 256;

/// Sets up a [`PacketRecorder`].
pub struct PacketRecorderBuilder {
    /// None for audio alone.
    video: Option<Track>,
    audio: Vec<Track>,
    path: Option<PathBuf>,
    container: Container,
    replay_secs: Option<u32>,
    replay_dir: Option<PathBuf>,
    stream: Option<String>,
    stream_tracks: Vec<usize>,
    stream_attempts: u32,
    fps: u32,
    trim: i64,
    metadata: Vec<(String, String)>,
    cover: Option<Vec<u8>>,
    side: crate::side::Side,
}

impl PacketRecorderBuilder {
    /// Writes a file from the first keyframe on.
    pub fn file(mut self, path: impl AsRef<Path>) -> Self {
        self.path = Some(path.as_ref().to_path_buf());
        self
    }

    /// The file's container; fragmented MP4 by default.
    pub fn container(mut self, container: Container) -> Self {
        self.container = container;
        self
    }

    /// Keeps the last `seconds` in memory for
    /// [`PacketRecorder::save_replay`].
    pub fn replay_buffer(mut self, seconds: u32) -> Self {
        self.replay_secs = Some(seconds);
        self
    }

    /// Keeps the replay buffer in segment files in `dir` instead of memory.
    pub fn replay_on_disk(mut self, dir: impl AsRef<Path>) -> Self {
        self.replay_dir = Some(dir.as_ref().to_path_buf());
        self
    }

    /// Streams to an `rtmp://` or `rtmps://` address too.
    pub fn stream(mut self, url: impl Into<String>) -> Self {
        self.stream = Some(url.into());
        self
    }

    /// Which audio tracks the stream carries, by their place among the audio
    /// tracks given; the first by default.
    pub fn stream_tracks(mut self, tracks: impl IntoIterator<Item = usize>) -> Self {
        self.stream_tracks = tracks.into_iter().collect();
        self
    }

    /// Frame rate for the file's time scale, the fragment length and the
    /// stream's metadata. 60 by default, which keeps exact times for every
    /// common rate but 23.976.
    pub fn fps(mut self, fps: u32) -> Self {
        self.fps = fps.max(1);
        self
    }

    /// Starts playback of an MP4 or MOV file `hns` (100 ns units) after the
    /// first keyframe, with an edit list, so a cut can start between
    /// keyframes. Pictures before that point are still in the file for the
    /// decoder; audio keeps one packet before it. For one file only: it
    /// fails with Matroska, which can't say this, and with a replay buffer.
    /// The stream starts at the keyframe.
    pub fn trim(mut self, hns: i64) -> Self {
        self.trim = hns.max(0);
        self
    }

    /// Tags the file with `key` set to `value`, such as `title` or
    /// `comment`, in an MP4's or MOV's `udta` and a Matroska file's tags;
    /// MPEG-TS keeps the title as its service's name, with `service_provider`
    /// as the provider. An empty value takes the key out again. Keys are
    /// lowercase; see
    /// [`Demuxer::metadata`](crate::Demuxer::metadata).
    pub fn metadata(mut self, key: &str, value: &str) -> Self {
        crate::metadata::set(&mut self.metadata, key, value);
        self
    }

    /// Puts `picture` (JPEG or PNG) in the file as its cover: the `covr`
    /// item of MP4 and MOV, an attachment named `cover.jpg` (or `.png`) in
    /// Matroska. WebM and MPEG-TS have no place for one.
    pub fn cover(mut self, picture: &[u8]) -> Self {
        self.cover = (!picture.is_empty()).then(|| picture.to_vec());
        self
    }

    /// Adds a subtitle track to the file, its times from where the file
    /// plays (the first keyframe, or the [`trim`](Self::trim) point).
    /// Matroska takes every format, WebM WebVTT (text turned into it), MP4
    /// and MOV text as 3GPP timed text; a track the container can't carry,
    /// or any in MPEG-TS or an HLS playlist, is left out. Subtitles that
    /// start after the video ends are left out.
    pub fn subtitle(mut self, track: crate::SubtitleTrack) -> Self {
        self.side.subtitles.push(track);
        self
    }

    /// Chapters for an MP4, MOV, Matroska or WebM file, their times from
    /// where the file plays.
    pub fn chapters(mut self, chapters: impl IntoIterator<Item = crate::Chapter>) -> Self {
        self.side.chapters = chapters.into_iter().collect();
        self
    }

    /// For a file ending in `.m3u8`, an HLS playlist: how long its segments
    /// are at least, cut at the keyframe that reaches it; 6 s by default.
    /// Segments are MPEG-TS for [`Container::Ts`] and fragmented MP4 for
    /// [`Container::Mp4Fragmented`], named after the playlist: `stream0.ts`,
    /// `stream1.ts`, or `stream_init.mp4` and `stream0.m4s`.
    pub fn hls_segment(mut self, length: Duration) -> Self {
        self.side.hls_segment = Some(length);
        self
    }

    /// Starts the writer.
    pub fn start(self) -> Result<PacketRecorder> {
        if self.path.is_none() && self.replay_secs.is_none() && self.stream.is_none() {
            return Err(Error::Unsupported("nothing to write: give a file, a replay buffer or a stream".into()));
        }
        let (codec, width, height) = match &self.video {
            Some(video) => match video.kind {
                TrackKind::Video { codec, width, height } => (codec, width, height),
                _ => return Err(Error::Unsupported("the first track has to be video".into())),
            },
            // Any video codec the container carries, for its checks of the audio.
            None if self.container == Container::WebM => (VideoCodec::Vp9, 0, 0),
            None => (VideoCodec::H264, 0, 0),
        };
        if self.video.is_none() {
            if self.audio.is_empty() {
                return Err(Error::Unsupported("nothing to record: no video and no audio".into()));
            }
            if self.replay_secs.is_some() || self.stream.is_some() || self.container == Container::Ts {
                return Err(Error::Unsupported("audio alone goes only to an MP4, MOV, Matroska or WebM file".into()));
            }
        }
        let mut audio = Vec::new();
        for (i, track) in self.audio.iter().enumerate() {
            let name = track.language.clone().unwrap_or_else(|| format!("Track {}", i + 1));
            let described = copied(track, name)?;
            self.container.check(codec, Some(described.codec))?;
            self.container.carries(&described)?;
            audio.push(described);
        }
        if audio.is_empty() {
            self.container.check(codec, None)?;
        }
        let edits = matches!(self.container, Container::Mp4 | Container::Mp4Fragmented | Container::Mov | Container::MovFragmented);
        if self.trim > 0 && (!edits || self.replay_secs.is_some()) {
            return Err(Error::Unsupported("only an MP4 or MOV file can start between keyframes".into()));
        }
        if let Some(&track) = self.stream_tracks.iter().find(|&&t| t >= audio.len().max(1)) {
            return Err(Error::Unsupported(format!("no audio track {track} to stream")));
        }
        let side = crate::side::Side { trim: self.trim, ..self.side.clone() };
        let mut outputs = Outputs::new(self.path.clone(), self.container, self.replay_secs, self.replay_dir.as_deref())?
            .with_metadata(FileTags { tags: self.metadata.clone(), cover: self.cover.clone() })
            .with_side(&side);
        if let Some(url) = &self.stream {
            outputs.start_stream(Stream::connect(url, codec, self.fps, self.stream_tracks.clone(), self.stream_attempts)?)?;
        }
        let outputs = Arc::new(Mutex::new(outputs));
        let stats = Arc::new(MuxStats { bytes: AtomicU64::new(0), video_samples: AtomicU64::new(0), audio_samples: AtomicU64::new(0) });
        let (tx, rx) = mpsc::sync_channel::<MuxMsg>(1024);
        // Audio from one packet before the trim, so its decoder warms up.
        let audio_from = audio.iter().map(|a| (self.trim - a.frame as i64 * HNS_PER_SEC / a.sample_rate as i64).max(0)).collect();
        let sizes = audio.iter().map(Sizes::new).collect();
        let video_config = self.video.as_ref().map(|v| v.config.clone()).unwrap_or_default();
        let audio_only = self.video.is_none();
        let cfg = MuxConfig { codec, kbps: 0, width, height, fps: self.fps, video_config, audio, trim: self.trim };
        let writer = {
            let (outputs, stats) = (outputs.clone(), stats.clone());
            std::thread::Builder::new()
                .name("telecine packet writer".into())
                .spawn(move || match audio_only {
                    true => mux::run_audio(cfg, rx, &outputs, &stats),
                    false => mux::run(cfg, rx, &outputs, &stats),
                })
                .map_err(Error::Io)?
        };
        let config = self.video.as_ref().map(|v| v.config.clone()).unwrap_or_default();
        let parameter_sets = config_units(codec, &config);
        Ok(PacketRecorder {
            tx: Some(tx),
            writer: Some(writer),
            outputs,
            stats,
            codec,
            fps: self.fps,
            video_id: self.video.as_ref().map(|v| v.id),
            audio_ids: self.audio.iter().map(|t| t.id).collect(),
            audio_from,
            sizes,
            length_prefixed: matches!(codec, VideoCodec::H264 | VideoCodec::Hevc) && !config.is_empty(),
            config,
            key: None,
            early: Vec::new(),
            lead: vec![0; self.audio.len()],
            reorder: None,
            audio_starts: self.audio.iter().map(|t| t.audio_start).collect(),
            audio_ends: self.audio.iter().map(|t| t.audio_end).collect(),
            decoder_delays: self.audio.iter().map(decoder_delay).collect(),
            trim: self.trim,
            parameter_sets,
            origin: None,
            offset: 0,
            last: i64::MIN,
            stream_tracks: self.stream_tracks,
            stream_attempts: self.stream_attempts,
            scratch: Vec::new(),
        })
    }
}

/// Records packets that are already coded, as a [`Demuxer`](crate::Demuxer)
/// reads them. Writes a file (MP4, MOV, Matroska, WebM or MPEG-TS), keeps a
/// replay buffer and streams over RTMP, the same outputs as
/// [`Recorder`](crate::Recorder), with nothing decoded or encoded.
///
/// Any video codec the demuxer reads is taken, and audio in AAC, MP3, MP2,
/// Opus, FLAC, Vorbis, ALAC, AC-3, E-AC-3, DTS or PCM, where the container
/// carries it: [`PacketRecorderBuilder::start`] fails on a track it can't.
/// MP4 and MOV take AC-3, E-AC-3 and DTS only from an MP4 or MOV source,
/// whose track holds the configuration they need. ProRes and Motion JPEG go
/// into MOV and Matroska only.
///
/// Recording starts at the first video keyframe; times start at 0 there.
/// Jumps in the source's clock ([`Packet::discontinuity`]) are closed up, so
/// the file plays straight through.
///
/// ```no_run
/// # fn run(mut demuxer: telecine::Demuxer<std::fs::File>) -> telecine::Result<()> {
/// let tracks = demuxer.tracks().to_vec();
/// let video = tracks.iter().find(|t| matches!(t.kind, telecine::TrackKind::Video { .. })).unwrap();
/// let audio: Vec<_> = tracks.iter().filter(|t| matches!(t.kind, telecine::TrackKind::Audio { .. })).cloned().collect();
/// let mut recorder = telecine::PacketRecorder::builder(video, audio).replay_buffer(60).start()?;
/// while let Some(packet) = demuxer.read()? {
///     recorder.write(&packet)?;
/// }
/// recorder.save_replay("clip.mp4", Some(30))?;
/// recorder.finish()?;
/// # Ok(()) }
/// ```
pub struct PacketRecorder {
    tx: Option<SyncSender<MuxMsg>>,
    writer: Option<JoinHandle<Result<()>>>,
    outputs: Arc<Mutex<Outputs>>,
    stats: Arc<MuxStats>,
    codec: VideoCodec,
    fps: u32,
    /// None for audio alone.
    video_id: Option<u32>,
    audio_ids: Vec<u32>,
    /// Per audio track, the first time kept on the file's timeline.
    audio_from: Vec<i64>,
    /// Per audio track, how long its packets are.
    sizes: Vec<Sizes>,
    length_prefixed: bool,
    /// The video track's decoder configuration.
    config: Vec<u8>,
    /// The first keyframe's time, while packets after it are held.
    key: Option<i64>,
    /// Audio read before the first keyframe, then everything from it on
    /// until it begins.
    early: Vec<Packet>,
    /// Per audio track, how far its times go late, as the file hides the
    /// sound before the first keyframe.
    lead: Vec<i64>,
    /// Decode times for video whose source gives none.
    reorder: Option<Reorder>,
    /// Per audio track, where its sound starts, if the source says.
    audio_starts: Vec<Option<i64>>,
    /// Per audio track, where its sound ends, if the source says: what
    /// decodes after it is padding the file hides.
    audio_ends: Vec<Option<i64>>,
    /// Per audio track, 100 ns its decoder's output starts before the
    /// sound its packets' times say: samples the decoder drops itself.
    decoder_delays: Vec<i64>,
    trim: i64,
    /// From the track's `avcC`/`hvcC`, put in front of keyframes.
    parameter_sets: Vec<Vec<u8>>,
    /// Source time recording starts at.
    origin: Option<i64>,
    /// Added to source times after a jump in the source's clock.
    offset: i64,
    /// The latest time written, on the file's timeline.
    last: i64,
    stream_tracks: Vec<usize>,
    stream_attempts: u32,
    scratch: Vec<u8>,
}

impl PacketRecorder {
    /// A recorder for `video` and the given audio tracks, from
    /// [`Demuxer::tracks`](crate::Demuxer::tracks).
    pub fn builder(video: &Track, audio: impl IntoIterator<Item = Track>) -> PacketRecorderBuilder {
        Self::with_video(Some(video.clone()), audio)
    }

    /// A recorder for audio tracks alone, into an MP4, MOV, Matroska or WebM
    /// file: no replay buffer or stream. Recording starts at the first
    /// packet; times start at 0 there.
    pub fn audio_builder(audio: impl IntoIterator<Item = Track>) -> PacketRecorderBuilder {
        Self::with_video(None, audio)
    }

    fn with_video(video: Option<Track>, audio: impl IntoIterator<Item = Track>) -> PacketRecorderBuilder {
        PacketRecorderBuilder {
            video,
            audio: audio.into_iter().collect(),
            path: None,
            container: Container::default(),
            replay_secs: None,
            replay_dir: None,
            stream: None,
            stream_tracks: vec![0],
            stream_attempts: 5,
            fps: 60,
            trim: 0,
            metadata: Vec::new(),
            cover: None,
            side: crate::side::Side::default(),
        }
    }

    /// Writes one packet. Packets of other tracks are skipped.
    pub fn write(&mut self, packet: &Packet) -> Result<()> {
        let video = Some(packet.track) == self.video_id;
        let audio = self.audio_ids.iter().position(|&id| id == packet.track);
        if !video && audio.is_none() {
            return Ok(());
        }
        if self.origin.is_none() && self.video_id.is_none() {
            // Audio alone starts at once.
            self.origin = Some(packet.pts);
            for i in 0..self.audio_ids.len() {
                let samples = self.priming(i, packet.pts);
                if samples > 0 {
                    self.send(MuxMsg::AudioDelay(i, samples))?;
                }
            }
        }
        let Some(origin) = self.origin else {
            // Held from the first keyframe until the sound reaches it: sound
            // stored around the keyframe may start before it.
            if let Some(key) = self.key {
                self.early.push(packet.clone());
                let reached = |id: &u32| self.early.iter().any(|p| p.track == *id && p.pts >= key);
                let late = packet.pts - key > HNS_PER_SEC || self.early.len() > EARLY_PACKETS;
                if late || self.audio_ids.iter().all(reached) {
                    self.begin()?;
                }
            } else if video && packet.keyframe {
                self.key = Some(packet.pts);
                self.early.retain(|p| p.pts > packet.pts - HNS_PER_SEC);
                self.early.push(packet.clone());
                self.reorder = (packet.dts == packet.pts
                    && matches!(self.codec, VideoCodec::H264 | VideoCodec::Hevc | VideoCodec::Mpeg2))
                    .then(Reorder::default);
            } else if audio.is_some() && self.early.len() < EARLY_PACKETS {
                self.early.push(packet.clone());
            }
            return Ok(());
        };
        let place = |t: i64, offset: i64| t - origin + offset;
        // A jump in the source clock: carry on one frame after the latest time.
        if packet.discontinuity && self.last > i64::MIN && (place(packet.pts, self.offset) - self.last).abs() > HNS_PER_SEC {
            self.offset = self.last + HNS_PER_SEC / self.fps as i64 - (packet.pts - origin);
        }
        let (pts, dts) = (place(packet.pts, self.offset), place(packet.dts, self.offset));
        let Some(audio) = audio else {
            let frame = HNS_PER_SEC / self.fps.max(1) as i64;
            let dts = self.reorder.as_mut().map_or(dts, |r| r.dts(pts, frame));
            let mut data = std::mem::take(&mut self.scratch);
            data.clear();
            self.annex_b(packet, &mut data);
            self.last = self.last.max(pts);
            return self.send(MuxMsg::Video(mux::Packet { pts, dts, key: packet.keyframe, data }));
        };
        // One frame a sample: MPEG-TS and MPEG-PS packets can hold several.
        let frames = split(self.sizes[audio].codec, &packet.data);
        let duration = if frames.len() == 1 { packet.duration } else { 0 };
        let mut at = pts;
        let rate = self.sizes[audio].rate as i64;
        // Where the sound ends, on the file's timeline as the packets' raw sound.
        let delay = self.decoder_delays[audio] + self.lead[audio];
        let stop = self.audio_ends[audio].map(|end| place(end, self.offset) + delay);
        for frame in frames {
            let samples = self.sizes[audio].samples(frame, duration);
            let time = at;
            at += samples as i64 * HNS_PER_SEC / rate;
            let from = self.audio_from[audio];
            // Too early, unless it adds no sound, like Vorbis' first packet.
            if time < from && samples > 0 {
                self.sizes[audio].restart();
                continue;
            }
            let time = time.max(from) + self.lead[audio];
            self.last = self.last.max(time);
            let padding = padding(time, samples, rate as u32, stop);
            let sample = mux::Packet { pts: time, dts: time, key: true, data: frame.to_vec() };
            self.send(MuxMsg::AudioSized(audio, sample, samples, padding))?;
        }
        Ok(())
    }

    /// Starts at the keyframe held with the packets after it.
    fn begin(&mut self) -> Result<()> {
        let Some(origin) = self.key.take() else { return Ok(()) };
        self.origin = Some(origin);
        if self.trim == 0 {
            self.lead_in(origin)?;
        }
        for early in std::mem::take(&mut self.early) {
            self.write(&early)?;
        }
        Ok(())
    }

    /// Sound that starts before the first keyframe at `origin` and plays on
    /// past it is kept: the file hides its start.
    fn lead_in(&mut self, origin: i64) -> Result<()> {
        for (i, id) in self.audio_ids.clone().into_iter().enumerate() {
            let (codec, rate) = (self.sizes[i].codec, self.sizes[i].rate as i64);
            let to_samples = |t: i64| ((t as i128 * rate as i128 + HNS_PER_SEC as i128 / 2) / HNS_PER_SEC as i128) as u32;
            let mut samples = 0;
            // The packet before the keyframe, which also primes the decoder.
            let before = |p: &&Packet| p.track == id && p.pts < origin && to_samples(origin - p.pts) > 0;
            let start = self.early.iter().filter(before).map(|p| p.pts).max();
            // Vorbis' first packet adds no sound: its time isn't the sound's.
            if codec != AudioCodec::Vorbis
                && let Some(start) = start.filter(|&s| to_samples(origin - s) <= self.sizes[i].frame)
            {
                samples = to_samples(origin - start);
                self.lead[i] = samples as i64 * HNS_PER_SEC / rate;
                self.audio_from[i] = start - origin;
            }
            samples += self.mp3_priming(i, origin);
            if samples > 0 {
                self.send(MuxMsg::AudioDelay(i, samples))?;
            }
        }
        Ok(())
    }

    /// Where track `id`'s sound ends, on the packets' clock: the rest of the
    /// packet it ends in, and the packets after, are padding the file hides,
    /// with an MP4 or MOV file's edit list or Matroska's discard padding.
    /// Taken from the track's [`Track::audio_end`] at the start; set it
    /// again when the demuxer learns it while reading, and to `None` when
    /// more of the sound follows, as when files are joined.
    pub fn set_audio_end(&mut self, id: u32, end: Option<i64>) {
        if let Some(i) = self.audio_ids.iter().position(|&a| a == id) {
            self.audio_ends[i] = end;
        }
    }

    /// Samples from `origin`, the first packet of audio alone, that the
    /// file hides; see [`priming`].
    fn priming(&self, i: usize, origin: i64) -> u32 {
        priming(self.sizes[i].codec, self.sizes[i].rate, self.audio_starts[i], origin)
    }

    /// [`priming`] of MP3 alone: the priming of other codecs before the
    /// first keyframe is hidden as the sound before it.
    fn mp3_priming(&self, i: usize, origin: i64) -> u32 {
        match self.sizes[i].codec {
            AudioCodec::Mp3 => self.priming(i, origin),
            _ => 0,
        }
    }

    /// The packet's video as the writer takes it: H.264 and HEVC as Annex B
    /// with the track's parameter sets in front of keyframes, MPEG video
    /// with its sequence header in front of them, ProRes frames with their
    /// size and `icpf` in front, which Matroska leaves out, and Motion JPEG
    /// of QuickTime's format B as plain JPEG.
    fn annex_b(&self, packet: &Packet, out: &mut Vec<u8>) {
        if self.codec == VideoCodec::Mjpeg {
            out.extend_from_slice(&crate::mjpeg::plain(&packet.data));
            return;
        }
        if self.codec == VideoCodec::ProRes && packet.data.get(4..8) != Some(b"icpf") {
            out.extend_from_slice(&(packet.data.len() as u32 + 8).to_be_bytes());
            out.extend_from_slice(b"icpf");
        }
        if self.codec == VideoCodec::Mpeg2 && packet.keyframe && !packet.data.starts_with(&[0, 0, 1, 0xb3]) {
            out.extend_from_slice(&self.config);
        }
        if !self.length_prefixed {
            out.extend_from_slice(&packet.data);
            return;
        }
        if packet.keyframe {
            for set in &self.parameter_sets {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(set);
            }
        }
        let mut rest = &packet.data[..];
        while rest.len() > 4 {
            let size = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
            let Some(nal) = rest.get(4..4 + size) else { break };
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(nal);
            rest = &rest[4 + size..];
        }
    }

    fn send(&mut self, message: MuxMsg) -> Result<()> {
        let sent = self.tx.as_ref().is_some_and(|tx| tx.send(message).is_ok());
        if sent {
            return Ok(());
        }
        // The writer stopped: its own error says why.
        match self.writer.take().map(JoinHandle::join) {
            Some(Ok(Err(err))) => Err(err),
            _ => Err(Error::Stopped("the packet writer")),
        }
    }

    /// Bytes written to the file so far.
    pub fn bytes_written(&self) -> u64 {
        self.stats.bytes.load(Ordering::Relaxed)
    }

    /// Memory, or disk space, the replay buffer holds.
    pub fn replay_bytes(&self) -> u64 {
        self.outputs.lock().unwrap().replay_bytes()
    }

    /// Writes the replay buffer, or its newest `seconds`, to `path` and
    /// returns the length saved. Recording goes on.
    pub fn save_replay(&self, path: impl AsRef<Path>, seconds: Option<u32>) -> Result<Duration> {
        let replay = self.outputs.lock().unwrap().replay()?;
        output::save_replay(path.as_ref(), replay, seconds)
    }

    /// Starts writing a file from the next keyframe on. Fails if a file is
    /// already open.
    pub fn start_file(&self, path: impl AsRef<Path>) -> Result<()> {
        self.outputs.lock().unwrap().start_file(path.as_ref())
    }

    /// Finishes the file and returns its size. The replay buffer and the
    /// stream go on.
    pub fn stop_file(&self) -> Result<u64> {
        let file = self.outputs.lock().unwrap().take_file();
        file.map(|f| f.finish()).unwrap_or_else(|| Err(Error::Unsupported("no file is being written".into())))
    }

    /// Starts streaming to an `rtmp://` or `rtmps://` address from the next
    /// keyframe on. Blocks while connecting.
    pub fn start_stream(&self, url: &str) -> Result<()> {
        let stream = Stream::connect(url, self.codec, self.fps, self.stream_tracks.clone(), self.stream_attempts)?;
        if let Some(old) = self.outputs.lock().unwrap().start_stream(stream)? {
            old.finish();
        }
        Ok(())
    }

    /// Ends the stream and returns its stats.
    pub fn stop_stream(&self) -> Result<StreamStats> {
        let stream = self.outputs.lock().unwrap().take_stream();
        stream.map(Stream::finish).ok_or_else(|| Error::Unsupported("no stream is running".into()))
    }

    /// Writes what's left and closes the file and the stream.
    pub fn finish(mut self) -> Result<()> {
        self.close()
    }

    fn close(&mut self) -> Result<()> {
        if self.tx.is_some() {
            self.begin()?;
        }
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(MuxMsg::VideoEnd);
            for track in 0..self.audio_ids.len() {
                let _ = tx.send(MuxMsg::AudioEnd(track));
            }
        }
        match self.writer.take().map(JoinHandle::join) {
            Some(Ok(result)) => result,
            Some(Err(_)) => Err(Error::Stopped("the packet writer")),
            None => Ok(()),
        }
    }
}

impl Drop for PacketRecorder {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// How the writer describes a copied audio track.
pub(crate) fn copied(track: &Track, name: String) -> Result<AudioTrack> {
    let TrackKind::Audio { codec, sample_rate, channels } = track.kind else {
        return Err(Error::Unsupported(format!("track {} isn't audio", track.id)));
    };
    let unknown = || Error::Unsupported(format!("audio track {} has no known format yet", track.id));
    if sample_rate == 0 {
        return Err(unknown());
    }
    let frame = match codec {
        // HE-AAC frames hold 2048 samples at the output rate.
        AudioCodec::Aac | AudioCodec::HeAac | AudioCodec::HeAacV2 if track.config.is_empty() => return Err(unknown()),
        AudioCodec::Aac | AudioCodec::HeAac | AudioCodec::HeAacV2 if crate::aac::sbr_config(&track.config) => 2048,
        AudioCodec::Aac | AudioCodec::HeAac | AudioCodec::HeAacV2 => 1024,
        AudioCodec::Mp3 => match track.mpeg_audio_layer() {
            Some(1) => 384,
            Some(3) | None if sample_rate < 32_000 => 576,
            _ => 1152,
        },
        AudioCodec::Ac3 | AudioCodec::Eac3 => 1536,
        AudioCodec::Dts => 512,
        AudioCodec::Opus => 960,
        AudioCodec::Vorbis => 1024,
        AudioCodec::Flac => crate::flac::StreamInfo::parse(&track.config).ok_or_else(unknown)?.max_block,
        AudioCodec::Alac => crate::alac::AlacConfig::parse(&track.config).ok_or_else(unknown)?.frame_length,
        AudioCodec::Pcm => 1024,
    };
    if matches!(codec, AudioCodec::Opus | AudioCodec::Vorbis | AudioCodec::Pcm) && track.config.is_empty() {
        return Err(unknown());
    }
    // FLAC as the writer takes it: the STREAMINFO body alone.
    let config = match track.config.strip_prefix(b"fLaC") {
        Some(blocks) if codec == AudioCodec::Flac => blocks.get(4..38).ok_or_else(unknown)?.to_vec(),
        _ => track.config.clone(),
    };
    Ok(AudioTrack {
        name,
        codec,
        frame,
        // Opus plays at 48 kHz, whatever rate went in.
        sample_rate: if codec == AudioCodec::Opus { 48_000 } else { sample_rate },
        channels: channels.max(1) as u32,
        bitrate: 0,
        config,
        // Opus' pre-skip, where the packets' times leave it out. A source
        // that moves them back by it says where the sound starts instead,
        // and the sound before that is hidden.
        delay: match (codec, track.config.get(10..12)) {
            (AudioCodec::Opus, Some(&[low, high])) if track.audio_start.is_none() => {
                u16::from_le_bytes([low, high]) as u32
            }
            _ => 0,
        },
    })
}

/// Samples from `origin`, where a copy starts, that the file hides when the
/// source says its sound starts at `start`: the encoder's delay, if the
/// sound starts after `origin`, and for MP3 the decoder's 529 samples, which
/// this crate's decoder leaves out and the file's edit or codec delay counts.
pub(crate) fn priming(codec: AudioCodec, rate: u32, start: Option<i64>, origin: i64) -> u32 {
    let Some(start) = start else { return 0 };
    let delay = (start - origin).max(0) as i128 * rate as i128;
    let samples = ((delay + HNS_PER_SEC as i128 / 2) / HNS_PER_SEC as i128) as u32;
    samples + if codec == AudioCodec::Mp3 { 529 } else { 0 }
}

/// Samples at the end of an audio packet of `samples` at `time` (100 ns) that
/// are padding: past `stop`, where the sound ends.
pub(crate) fn padding(time: i64, samples: u32, rate: u32, stop: Option<i64>) -> u32 {
    let Some(stop) = stop else { return 0 };
    let audible = ((stop - time) as i128 * rate as i128 + HNS_PER_SEC as i128 / 2).div_euclid(HNS_PER_SEC as i128);
    samples - audible.clamp(0, samples as i128) as u32
}

/// 100 ns a track's decoder drops at the start of its output that the
/// packets' times leave out: Layer III's 529 samples, and Opus's pre-skip
/// where the source doesn't move the packets back by it.
pub(crate) fn decoder_delay(track: &Track) -> i64 {
    let TrackKind::Audio { codec, sample_rate, .. } = track.kind else { return 0 };
    match (codec, track.config.get(10..12)) {
        (AudioCodec::Mp3, _) if track.mpeg_audio_layer().is_none_or(|l| l == 3) => {
            529 * HNS_PER_SEC / sample_rate.max(1) as i64
        }
        (AudioCodec::Opus, Some(&[low, high])) if track.audio_start.is_none() => {
            u16::from_le_bytes([low, high]) as i64 * HNS_PER_SEC / 48_000
        }
        _ => 0,
    }
}

/// The frames of an MPEG audio, AC-3, E-AC-3 or DTS packet; other packets
/// whole. An E-AC-3 frame keeps the dependent frames after it, a DTS frame
/// its extension substream.
pub(crate) fn split(codec: AudioCodec, data: &[u8]) -> Vec<&[u8]> {
    let length = |rest: &[u8]| -> Option<usize> {
        match codec {
            AudioCodec::Mp3 => crate::demuxer::mpeg_length(rest),
            AudioCodec::Ac3 | AudioCodec::Eac3 => crate::ac3::Header::parse(rest).map(|h| h.size),
            AudioCodec::Dts if rest.starts_with(&[0x7f, 0xfe, 0x80, 0x01]) => {
                let core = crate::dts::Header::parse(rest)?.size;
                Some(core + rest.get(core..).and_then(crate::dts::hd_size).unwrap_or(0))
            }
            _ => None,
        }
    };
    let mut frames = Vec::new();
    let mut rest = data;
    while !rest.is_empty() {
        let mut end = match length(rest) {
            Some(len) if len > 0 && len <= rest.len() => len,
            _ => rest.len(),
        };
        // E-AC-3: dependent frames join it.
        while end < rest.len()
            && codec == AudioCodec::Eac3
            && let Some(len) = crate::ac3::Header::parse(&rest[end..]).filter(|h| h.kind == 1).map(|h| h.size)
        {
            end = (end + len).min(rest.len());
        }
        frames.push(&rest[..end]);
        rest = &rest[end..];
    }
    frames
}

/// Packets of reordered video whose source keeps presentation times alone
/// may come before this many others they show after.
const REORDER: usize = 4;

/// Decode times from presentation times, for packets in decode order: the
/// earliest time not yet used, from `REORDER` packets back.
#[derive(Default)]
struct Reorder {
    times: std::collections::BinaryHeap<std::cmp::Reverse<i64>>,
    seen: usize,
    first: i64,
}

impl Reorder {
    fn dts(&mut self, pts: i64, frame: i64) -> i64 {
        if self.seen == 0 {
            self.first = pts;
        }
        self.times.push(std::cmp::Reverse(pts));
        self.seen += 1;
        if self.seen <= REORDER {
            return self.first - (REORDER + 1 - self.seen) as i64 * frame;
        }
        self.times.pop().map_or(pts, |t| t.0)
    }
}

/// Samples per channel in each packet of a track.
pub(crate) struct Sizes {
    codec: AudioCodec,
    rate: u32,
    frame: u32,
    /// PCM: bytes a sample of every channel takes.
    pcm: u32,
    /// Vorbis: the setup header and the block size before.
    vorbis: Option<(Box<crate::vorbis::Setup>, Option<usize>)>,
}

impl Sizes {
    pub(crate) fn new(track: &AudioTrack) -> Self {
        let pcm = crate::demuxer::pcm_format(&track.config).map_or(0, |(bits, _)| bits.div_ceil(8) * track.channels);
        let vorbis = (track.codec == AudioCodec::Vorbis)
            .then(|| crate::vorbis::Setup::parse(&track.config))
            .flatten()
            .map(|setup| (Box::new(setup), None));
        Self { codec: track.codec, rate: track.sample_rate, frame: track.frame, pcm, vorbis }
    }

    /// Packets before were left out: the next one decodes first.
    fn restart(&mut self) {
        if let Some((_, last)) = &mut self.vorbis {
            *last = None;
        }
    }

    /// Samples in the packet `data`, `duration` long if its stream says.
    pub(crate) fn samples(&mut self, data: &[u8], duration: i64) -> u32 {
        let counted = match self.codec {
            AudioCodec::Mp3 => crate::mpeg_audio::Header::parse(data).ok().map(|h| match (h.layer, h.lsf) {
                (1, _) => 384,
                (3, true) => 576,
                _ => 1152,
            }),
            AudioCodec::Ac3 | AudioCodec::Eac3 => crate::ac3::Header::parse(data).map(|h| h.blocks as u32 * 256),
            AudioCodec::Dts => crate::dts::Packing::of(data)
                .and_then(|packing| crate::dts::Header::parse(&packing.pack(&data[..data.len().min(32) & !1])))
                .map(|h| h.blocks as u32 * 32),
            AudioCodec::Opus => crate::demuxer::opus_length(data).map(|hns| (hns * 48_000 / HNS_PER_SEC) as u32),
            AudioCodec::Flac => crate::flac::header(data).map(|h| h.block),
            AudioCodec::Pcm => (self.pcm > 0).then(|| data.len() as u32 / self.pcm),
            AudioCodec::Vorbis => self.vorbis.as_mut().and_then(|(setup, last)| {
                let block = setup.block_of(data)?;
                let samples = last.map_or(0, |last| last / 4 + block / 4);
                *last = Some(block);
                Some(samples as u32)
            }),
            AudioCodec::Aac | AudioCodec::HeAac | AudioCodec::HeAacV2 | AudioCodec::Alac => None,
        };
        let given = (duration > 0 && self.codec != AudioCodec::Aac)
            .then(|| ((duration as i128 * self.rate as i128 + HNS_PER_SEC as i128 / 2) / HNS_PER_SEC as i128) as u32);
        counted.or(given).unwrap_or(self.frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Demuxer;

    #[test]
    fn splits_mpeg_audio_into_frames() {
        // MPEG-1 layer 2, 192 kbit/s, 48 kHz, mono: 576 bytes a frame.
        let mut frame = vec![0xff, 0xfd, 0xa4, 0xc0];
        frame.resize(576, 0);
        let packet = [&frame[..], &frame[..], &frame[..100]].concat();
        let frames = split(AudioCodec::Mp3, &packet);
        assert_eq!(frames.iter().map(|f| f.len()).collect::<Vec<_>>(), [576, 576, 100]);
        assert_eq!(split(AudioCodec::Aac, &packet).len(), 1);
    }

    #[test]
    fn decode_times_come_before_their_pictures() {
        // I P B B P B B, shown in order 0 3 1 2 6 4 5.
        let mut reorder = Reorder::default();
        let shown = [0, 3, 1, 2, 6, 4, 5];
        let decoded: Vec<i64> = shown.iter().map(|&t| reorder.dts(t, 1)).collect();
        assert!(decoded.windows(2).all(|w| w[0] < w[1]));
        assert!(decoded.iter().zip(shown).all(|(&dts, pts)| dts <= pts));
    }

    fn open(path: &Path) -> Demuxer<std::io::BufReader<std::fs::File>> {
        Demuxer::new(std::io::BufReader::new(std::fs::File::open(path).unwrap())).unwrap()
    }

    /// Presentation time, keyframe and picture NAL units of each video packet.
    type Video = Vec<(i64, bool, Vec<Vec<u8>>)>;

    /// Video pictures as NAL units without start codes or lengths, and audio frames.
    fn contents(path: &Path) -> (Video, Vec<(i64, Vec<u8>)>) {
        let mut demuxer = open(path);
        let tracks = demuxer.tracks().to_vec();
        let video = tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).unwrap().clone();
        let audio = tracks.iter().find(|t| matches!(t.kind, TrackKind::Audio { .. })).unwrap().id;
        let (mut v, mut a) = (Vec::new(), Vec::new());
        while let Some(p) = demuxer.read().unwrap() {
            if p.track == video.id {
                let mut nals = Vec::new();
                if video.config.is_empty() {
                    nals.extend(crate::bitstream::nal_units(&p.data).map(<[u8]>::to_vec));
                } else {
                    let mut rest = &p.data[..];
                    while rest.len() > 4 {
                        let n = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
                        nals.push(rest[4..4 + n].to_vec());
                        rest = &rest[4 + n..];
                    }
                }
                // Pictures only: H.264 slices, HEVC VCL units.
                nals.retain(|n| match video.kind {
                    TrackKind::Video { codec: VideoCodec::Hevc, .. } => (n[0] >> 1) & 0x3f < 32,
                    _ => (1..=5).contains(&(n[0] & 0x1f)),
                });
                v.push((p.pts, p.keyframe, nals));
            } else if p.track == audio {
                a.push((p.pts, p.data));
            }
        }
        (v, a)
    }

    fn record(source: &Path, file: &Path, container: Container, replay: Option<&Path>, twice: bool) {
        let mut data = std::fs::read(source).unwrap();
        if twice {
            // The same stream again, its clock starting over at a marked
            // discontinuity on the first video packet with an adaptation field.
            let mut again = data.clone();
            let marked = (0..again.len() / 188)
                .find(|&i| {
                    let p = &again[i * 188..];
                    p[1] & 0x40 != 0 && p[3] & 0x20 != 0 && p[4] > 0 && p[5] & 0x40 != 0
                })
                .unwrap();
            again[marked * 188 + 5] |= 0x80;
            data.extend_from_slice(&again);
        }
        let mut demuxer = Demuxer::new(&data[..]).unwrap();
        let tracks = demuxer.tracks().to_vec();
        let video = tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).unwrap();
        let audio: Vec<Track> = tracks.iter().filter(|t| matches!(t.kind, TrackKind::Audio { .. })).cloned().collect();
        let mut builder = PacketRecorder::builder(video, audio).file(file).container(container);
        if replay.is_some() {
            builder = builder.replay_buffer(120);
        }
        let mut recorder = builder.start().unwrap();
        while let Some(p) = demuxer.read().unwrap() {
            recorder.write(&p).unwrap();
        }
        if let Some(replay) = replay {
            // Reading runs far ahead of the writer: let it catch up first.
            let mut held = 0;
            while recorder.replay_bytes() != held || held == 0 {
                held = recorder.replay_bytes();
                std::thread::sleep(Duration::from_millis(300));
            }
            recorder.save_replay(replay, None).unwrap();
        }
        recorder.finish().unwrap();
    }

    /// MP3 copied alone into MP4 and Matroska keeps the LAME tag's gaps: the
    /// file hides the encoder's delay and its padding, and the sound starts
    /// at 0 and ends after 0.3 s.
    #[test]
    fn mp3_alone_keeps_its_gaps() {
        let dir = crate::join::tests::scratch("mp3-alone");
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/demuxer/testdata/sine_lame.mp3");
        for (name, container) in [("copy.m4a", Container::Mp4), ("copy.mka", Container::Mkv)] {
            let target = dir.join(name);
            let mut demuxer = Demuxer::open(std::io::BufReader::new(std::fs::File::open(&source).unwrap())).unwrap();
            let track = demuxer.tracks()[0].clone();
            let mut recorder = PacketRecorder::audio_builder([track]).file(&target).container(container).start().unwrap();
            while let Some(packet) = demuxer.read().unwrap() {
                recorder.write(&packet).unwrap();
            }
            recorder.finish().unwrap();
            let (decoded, first) = crate::test_signals::decode_file(&target);
            assert_eq!((first, decoded.len()), (0, 14_400), "{name}");
            assert_eq!(crate::test_signals::sine_shift(&decoded, 48_000, (440.0, 0.125, 14_400), 150), 0, "{name}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// AAC and MP3 copied from MP4 into MP4 and Matroska, with their video
    /// and alone, keep where the sound starts and ends: the encoder's
    /// priming and padding are hidden, 0.92 s of sound stays.
    #[test]
    fn copies_hide_priming_and_padding() {
        let dir = crate::join::tests::scratch("copy-gaps");
        for source in ["flash_aac.mp4", "flash_mp3.mp4"] {
            let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/demuxer/testdata").join(source);
            for (name, container, alone) in [
                ("copy.mp4", Container::Mp4, false),
                ("copy.mkv", Container::Mkv, false),
                ("copy.m4a", Container::Mp4, true),
                ("copy.mka", Container::Mkv, true),
            ] {
                let target = dir.join(name);
                let mut demuxer = open(&source);
                let tracks = demuxer.tracks().to_vec();
                let audio = tracks.iter().filter(|t| matches!(t.kind, TrackKind::Audio { .. })).cloned();
                let builder = match alone {
                    true => PacketRecorder::audio_builder(audio),
                    false => PacketRecorder::builder(&tracks[0], audio).fps(25),
                };
                let mut recorder = builder.file(&target).container(container).start().unwrap();
                while let Some(packet) = demuxer.read().unwrap() {
                    recorder.write(&packet).unwrap();
                }
                recorder.finish().unwrap();
                let (decoded, first) = crate::test_signals::decode_file(&target);
                // At 0 but for rounding.
                assert_eq!((first.abs() <= 1, decoded.len()), (true, 44_160), "{} {name}", source.display());
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Sound that starts after the first keyframe starts late in MP4 too,
    /// whose edit list starts it with an empty edit, as in Matroska.
    #[test]
    fn late_sound_keeps_its_start() {
        let dir = crate::join::tests::scratch("late-sound");
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/demuxer/testdata/flash_aac.mp4");
        let late = HNS_PER_SEC / 10;
        let mut starts = Vec::new();
        for (name, container) in [("late.mp4", Container::Mp4), ("late.mkv", Container::Mkv)] {
            let target = dir.join(name);
            let mut demuxer = open(&source);
            let tracks = demuxer.tracks().to_vec();
            let builder = PacketRecorder::builder(&tracks[0], [tracks[1].clone()]).fps(25);
            let mut recorder = builder.file(&target).container(container).start().unwrap();
            let mut kept = None;
            while let Some(packet) = demuxer.read().unwrap() {
                if packet.track == tracks[1].id && packet.pts < late {
                    continue;
                }
                if packet.track == tracks[1].id {
                    kept.get_or_insert(packet.pts);
                }
                recorder.write(&packet).unwrap();
            }
            recorder.finish().unwrap();
            let mut written = open(&target);
            let audio = written.tracks().iter().find(|t| matches!(t.kind, TrackKind::Audio { .. })).unwrap().id;
            let first = std::iter::from_fn(|| written.read().unwrap()).find(|p| p.track == audio).unwrap().pts;
            // Matroska keeps milliseconds.
            assert!((first - kept.unwrap()).abs() <= 5_000, "{name}: {first} against {}", kept.unwrap());
            starts.push(first);
        }
        assert!((starts[0] - starts[1]).abs() <= 5_000, "{starts:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Records TC_PACKETS_SRC (MPEG-TS or fragmented MP4) into TC_PACKETS_OUT
    /// as MP4, MKV and a replay save, reads the MP4s back and compares them
    /// with the source; then records the source twice over with a clock jump.
    #[test]
    #[ignore = "needs TC_PACKETS_SRC and TC_PACKETS_OUT"]
    fn records_what_it_reads() {
        let source = PathBuf::from(std::env::var("TC_PACKETS_SRC").unwrap());
        let out = PathBuf::from(std::env::var("TC_PACKETS_OUT").unwrap());
        let (file, replay) = (out.join("file.mp4"), out.join("replay.mp4"));
        record(&source, &file, Container::Mp4Fragmented, Some(&replay), false);
        record(&source, &out.join("file.mkv"), Container::Mkv, None, false);
        let (src_video, src_audio) = contents(&source);
        for (path, whole) in [(&file, true), (&replay, false)] {
            let (video, audio) = contents(path);
            let start = src_video.iter().position(|v| v.1).unwrap();
            // A replay saved while writing lacks the fragment still being built.
            let count_right = if whole { video.len() == src_video.len() - start } else { video.len() * 2 > src_video.len() };
            let same_video = count_right && video.iter().zip(&src_video[start..]).all(|(a, b)| a.2 == b.2 && a.1 == b.1);
            let video_times = video
                .iter()
                .zip(&src_video[start..])
                .all(|(a, b)| ((a.0 - video[0].0) - (b.0 - src_video[start].0)).abs() <= 200);
            let first = src_audio.iter().position(|a| a.1 == audio[0].1).unwrap();
            let same_audio = (!whole || audio.len() == src_audio.len() - first)
                && audio.iter().zip(&src_audio[first..]).all(|(a, b)| a.1 == b.1);
            // Audio sits against the video as it did in the source.
            let lead = |a: i64, v: i64| a - v;
            let sync = (lead(audio[0].0, video[0].0) - lead(src_audio[first].0, src_video[start].0)).abs();
            eprintln!(
                "{}: {} video, {} audio; same video {same_video}, times {video_times}, audio {same_audio}, sync off by {:.2} ms",
                path.file_name().unwrap().to_string_lossy(),
                video.len(),
                audio.len(),
                sync as f64 / 10_000.0
            );
            assert!(same_video && video_times && same_audio && sync < 10_000);
        }
        if source.extension().is_some_and(|e| e == "ts") {
            let twice = out.join("twice.mp4");
            record(&source, &twice, Container::Mp4Fragmented, None, true);
            let (video, audio) = contents(&twice);
            let span = (video.last().unwrap().0 - video[0].0) as f64 / HNS_PER_SEC as f64;
            eprintln!("twice.mp4: {} video over {span:.2} s, {} audio", video.len(), audio.len());
            assert_eq!(video.len(), 2 * src_video.len());
            let mut times: Vec<i64> = video.iter().map(|v| v.0).collect();
            times.sort_unstable();
            assert!(times.windows(2).all(|w| w[1] > w[0]));
        }
    }
}
