//! Recording on macOS and Linux: the builder, the running recorder and the
//! audio tracks. The platform modules capture and encode the video.
//!
//! ```text
//! capture ─► frame ─► pacer (fps) ─► video encoder ─┐
//! sound (per track) ─► audio encoder ───────────────┴► writer
//! ```

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

#[cfg(target_os = "linux")]
use crate::linux as platform;
#[cfg(target_os = "macos")]
use crate::macos as platform;
use platform::Source;
use crate::clock::{now_hns, Pauses, HNS_PER_SEC};
use crate::codec::{AudioCodec, RateControl, VideoCodec};
use crate::error::{Error, Result};
use crate::mux::{self, AudioTrack, MuxConfig, MuxMsg, MuxStats};
use crate::output::{self, Container, Outputs};
use crate::stream::{Stream, StreamStats};

/// Settings for a recording. Start it with [`RecorderBuilder::start`].
#[derive(Clone, Debug)]
pub struct RecorderBuilder {
    pub(crate) path: Option<PathBuf>,
    pub(crate) replay_secs: Option<u32>,
    pub(crate) replay_dir: Option<PathBuf>,
    pub(crate) stream: Option<String>,
    pub(crate) container: Container,
    pub(crate) stream_tracks: Vec<usize>,
    pub(crate) stream_attempts: u32,
    pub(crate) source: Source,
    pub(crate) codec: VideoCodec,
    pub(crate) fps: u32,
    pub(crate) rate: RateControl,
    pub(crate) size: Option<(u32, u32)>,
    pub(crate) max_height: Option<u32>,
    pub(crate) area: Option<(u32, u32, u32, u32)>,
    pub(crate) keyframe_secs: u32,
    pub(crate) cursor: bool,
    pub(crate) system_audio: bool,
    pub(crate) microphone: bool,
    #[cfg(target_os = "macos")]
    pub(crate) exclude_own_audio: bool,
    pub(crate) audio_bitrate_kbps: u32,
    pub(crate) audio_rate: u32,
    pub(crate) audio_codec: AudioCodec,
    #[cfg(all(target_os = "linux", any(feature = "x264", feature = "x265", feature = "svt-av1")))]
    pub(crate) preset: crate::Preset,
    #[cfg(target_os = "linux")]
    pub(crate) portal_token: Option<String>,
    #[cfg(target_os = "linux")]
    pub(crate) gpu_encoding: bool,
}

impl RecorderBuilder {
    /// Records the main display to `path` (fragmented MP4) at 60 fps, H.264
    /// 20 Mbit/s, with system audio as AAC.
    pub fn new(path: impl AsRef<Path>) -> Self {
        Self { path: Some(path.as_ref().to_path_buf()), ..Self::replay_only(0) }
    }

    /// Keeps the last `seconds` in memory and writes no file until asked: see
    /// [`Recorder::save_replay`] and [`Recorder::start_file`].
    pub fn replay_only(seconds: u32) -> Self {
        Self {
            path: None,
            replay_secs: (seconds > 0).then_some(seconds),
            replay_dir: None,
            stream: None,
            container: Container::default(),
            stream_tracks: vec![0],
            stream_attempts: 20,
            source: Source::PrimaryMonitor,
            codec: VideoCodec::H264,
            fps: 60,
            rate: RateControl::Cbr { kbps: 20_000 },
            size: None,
            max_height: None,
            area: None,
            keyframe_secs: 2,
            cursor: true,
            system_audio: true,
            microphone: false,
            #[cfg(target_os = "macos")]
            exclude_own_audio: false,
            #[cfg(all(target_os = "linux", any(feature = "x264", feature = "x265", feature = "svt-av1")))]
            preset: crate::Preset::default(),
            #[cfg(target_os = "linux")]
            portal_token: None,
            #[cfg(target_os = "linux")]
            gpu_encoding: true,
            audio_bitrate_kbps: 160,
            audio_rate: 48_000,
            audio_codec: AudioCodec::Aac,
        }
    }

    /// Writes a file to `path` from the start, as [`RecorderBuilder::new`] does.
    pub fn file(mut self, path: impl AsRef<Path>) -> Self {
        self.path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Also keeps the last `seconds` in memory for [`Recorder::save_replay`].
    pub fn replay_buffer(mut self, seconds: u32) -> Self {
        self.replay_secs = Some(seconds);
        self
    }

    /// Keeps the replay buffer in segment files under `dir` instead of memory.
    /// See [`save_replay_segments`](crate::save_replay_segments).
    pub fn replay_on_disk(mut self, dir: impl AsRef<Path>) -> Self {
        self.replay_dir = Some(dir.as_ref().to_path_buf());
        self
    }

    /// Also streams to an `rtmp://` or `rtmps://` address. Connects before
    /// recording starts, so a refused key fails [`RecorderBuilder::start`].
    pub fn stream(mut self, url: impl Into<String>) -> Self {
        self.stream = Some(url.into());
        self
    }

    /// The audio tracks the stream carries, by their index in the file.
    /// Defaults to `[0]`.
    pub fn stream_tracks(mut self, tracks: impl IntoIterator<Item = usize>) -> Self {
        self.stream_tracks = tracks.into_iter().collect();
        self
    }

    /// How many times a lost stream connection is tried again; 20 by default.
    pub fn stream_reconnect(mut self, attempts: u32) -> Self {
        self.stream_attempts = attempts;
        self
    }

    /// The format of the file, replay saves and files started later.
    pub fn container(mut self, container: Container) -> Self {
        self.container = container;
        self
    }

    /// What to record, the main display by default.
    pub fn source(mut self, source: Source) -> Self {
        self.source = source;
        self
    }

    /// Picks the monitor or window chosen in an earlier screen sharing
    /// dialog without asking again: [`Info::portal_token`] of that recording.
    /// The desktop may still ask, and then a new token comes back.
    #[cfg(target_os = "linux")]
    pub fn portal_token(mut self, token: impl Into<String>) -> Self {
        self.portal_token = Some(token.into());
        self
    }

    /// Encodes H.264 on the GPU through VA-API when a GPU there takes it,
    /// the default; otherwise, or for HEVC and AV1, on the CPU with the
    /// x264, x265 or svt-av1 feature. [`Info::encoder`] says which ran.
    #[cfg(target_os = "linux")]
    pub fn gpu_encoding(mut self, on: bool) -> Self {
        self.gpu_encoding = on;
        self
    }

    /// H.264 (the default) or HEVC; on Linux also AV1.
    pub fn codec(mut self, codec: VideoCodec) -> Self {
        self.codec = codec;
        self
    }

    /// Frames per second, 1 to 240; 60 by default.
    pub fn fps(mut self, fps: u32) -> Self {
        self.fps = fps.clamp(1, 240);
        self
    }

    /// Constant bitrate; shorthand for [`RateControl::Cbr`].
    pub fn bitrate_kbps(mut self, kbps: u32) -> Self {
        self.rate = RateControl::Cbr { kbps };
        self
    }

    /// How the encoder spends bits, 20 Mbit/s CBR by default. On macOS the
    /// quantizer modes map to the encoder's quality scale.
    pub fn rate_control(mut self, rate: RateControl) -> Self {
        self.rate = rate;
        self
    }

    /// Output size. Defaults to the source size in physical pixels.
    pub fn size(mut self, width: u32, height: u32) -> Self {
        self.size = Some((width.max(2) & !1, height.max(2) & !1));
        self
    }

    /// Scales the picture down to at most `height` lines, keeping its aspect
    /// ratio. [`RecorderBuilder::size`] wins over this.
    pub fn max_height(mut self, height: u32) -> Self {
        self.max_height = Some(height);
        self
    }

    /// Records only this rectangle of a display, in its physical pixels.
    pub fn area(mut self, x: u32, y: u32, width: u32, height: u32) -> Self {
        self.area = Some((x, y, width.max(2), height.max(2)));
        self
    }

    /// Seconds between keyframes, which is also the fragment length.
    pub fn keyframe_interval(mut self, secs: u32) -> Self {
        self.keyframe_secs = secs.max(1);
        self
    }

    /// Draws the mouse pointer, on by default.
    pub fn cursor(mut self, on: bool) -> Self {
        self.cursor = on;
        self
    }

    /// Records what the system plays as a track, on by default. macOS 13 or
    /// later; on Linux the default output's monitor.
    pub fn system_audio(mut self, on: bool) -> Self {
        self.system_audio = on;
        self
    }

    /// Records the default microphone as a track of its own, after the system
    /// sound. macOS 15 or later.
    pub fn microphone(mut self, on: bool) -> Self {
        self.microphone = on;
        self
    }

    /// Leaves this app's own sound out of the system audio.
    #[cfg(target_os = "macos")]
    pub fn exclude_own_audio(mut self, on: bool) -> Self {
        self.exclude_own_audio = on;
        self
    }

    /// Audio bitrate per track; 160 by default. FLAC ignores it.
    pub fn audio_bitrate_kbps(mut self, kbps: u32) -> Self {
        self.audio_bitrate_kbps = kbps;
        self
    }

    /// Audio samples per second, 48000 (the default) or 44100. Opus takes
    /// only 48000.
    pub fn audio_sample_rate(mut self, rate: u32) -> Self {
        self.audio_rate = rate;
        self
    }

    /// The codec of every audio track: [`AudioCodec::Aac`] (the default),
    /// [`AudioCodec::Opus`] (with the opus feature), [`AudioCodec::Mp3`] or
    /// [`AudioCodec::Flac`].
    pub fn audio_codec(mut self, codec: AudioCodec) -> Self {
        self.audio_codec = codec;
        self
    }

    /// The CPU encoder's speed preset.
    #[cfg(all(target_os = "linux", any(feature = "x264", feature = "x265", feature = "svt-av1")))]
    pub fn preset(mut self, preset: crate::Preset) -> Self {
        self.preset = preset;
        self
    }

    /// Starts recording. Returns once frames are flowing.
    pub fn start(self) -> Result<Recorder> {
        if self.path.is_none() && self.replay_secs.is_none() && self.stream.is_none() {
            return Err(Error::Unsupported("nothing to write: give a path, a replay buffer or a stream".into()));
        }
        match (self.audio_rate, self.audio_codec) {
            (44_100, AudioCodec::Opus) => return Err(Error::Unsupported("Opus takes only 48 kHz audio".into())),
            (44_100 | 48_000, _) => {}
            (rate, _) => return Err(Error::Unsupported(format!("{rate} Hz audio; 44100 or 48000 are supported"))),
        }
        let tracks = self.system_audio as usize + self.microphone as usize;
        self.container.check(self.codec, (tracks > 0).then_some(self.audio_codec))?;
        if let Some(&track) = self.stream_tracks.iter().find(|&&t| t >= tracks.max(1)) {
            return Err(Error::Unsupported(format!("no audio track {track} to stream")));
        }
        let mut outputs = Outputs::new(self.path.clone(), self.container, self.replay_secs, self.replay_dir.as_deref())?;
        if let Some(url) = &self.stream {
            let tracks = self.stream_tracks.clone();
            outputs.start_stream(Stream::connect(url, self.codec, self.fps, tracks, self.stream_attempts)?)?;
        }
        let outputs = Arc::new(Mutex::new(outputs));
        let stop = Arc::new(AtomicBool::new(false));
        let pauses = Arc::new(Pauses::default());
        let counters = Arc::new(Counters::default());
        let (codec, fps, stream_tracks, stream_attempts) =
            (self.codec, self.fps, self.stream_tracks.clone(), self.stream_attempts);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let thread = {
            let running =
                Running { stop: stop.clone(), pauses: pauses.clone(), counters: counters.clone(), outputs: outputs.clone() };
            std::thread::Builder::new()
                .name("telecine video".into())
                .spawn(move || platform::run(self, running, ready_tx))
                .map_err(Error::Io)?
        };
        match ready_rx.recv() {
            Ok(Ok(info)) => Ok(Recorder {
                stop,
                pauses,
                counters,
                outputs,
                thread: Some(thread),
                info,
                codec,
                fps,
                stream_tracks,
                stream_attempts,
            }),
            Ok(Err(err)) => {
                let _ = thread.join();
                Err(err)
            }
            Err(_) => Err(thread.join().ok().and_then(Result::err).unwrap_or(Error::Stopped("the recorder"))),
        }
    }
}

/// What the recording runs with.
#[derive(Clone, Debug)]
pub struct Info {
    /// The encoder's name, such as "VideoToolbox HEVC".
    pub encoder: String,
    /// Width of the video.
    pub width: u32,
    /// Height of the video.
    pub height: u32,
    /// Picks the same source next time: see [`RecorderBuilder::portal_token`].
    /// `None` without the screen sharing dialog, or when the desktop doesn't
    /// remember choices.
    #[cfg(target_os = "linux")]
    pub portal_token: Option<String>,
}

/// What happened during a recording.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Length of the recording, without its pauses.
    pub duration: Duration,
    /// Frames the capture service delivered.
    pub frames_captured: u64,
    /// Frames sent to the encoder.
    pub frames_encoded: u64,
    /// Frames repeated because nothing new was captured in time.
    pub frames_repeated: u64,
    /// Frames skipped because the pacer fell behind or the encoder dropped them.
    pub frames_dropped: u64,
    /// Video packets written.
    pub video_samples: u64,
    /// Audio packets written.
    pub audio_samples: u64,
    /// Bytes written to the file.
    pub bytes: u64,
    /// The stream that was running when the recording stopped.
    pub stream: Option<StreamStats>,
}

#[derive(Default)]
pub(crate) struct Counters {
    pub encoded: AtomicU64,
    pub repeated: AtomicU64,
    pub dropped: AtomicU64,
    pub captured: AtomicU64,
    duration_hns: AtomicI64,
    mux: MuxStats,
}

/// What the platform's recording thread shares with the [`Recorder`].
pub(crate) struct Running {
    pub stop: Arc<AtomicBool>,
    pub pauses: Arc<Pauses>,
    pub counters: Arc<Counters>,
    outputs: Arc<Mutex<Outputs>>,
}

/// A running recording. Call [`Recorder::stop`] to finish the file.
pub struct Recorder {
    stop: Arc<AtomicBool>,
    pauses: Arc<Pauses>,
    counters: Arc<Counters>,
    outputs: Arc<Mutex<Outputs>>,
    thread: Option<JoinHandle<Result<()>>>,
    info: Info,
    codec: VideoCodec,
    fps: u32,
    stream_tracks: Vec<usize>,
    stream_attempts: u32,
}

impl Recorder {
    /// Settings for a recording to `path`.
    pub fn builder(path: impl AsRef<Path>) -> RecorderBuilder {
        RecorderBuilder::new(path)
    }

    /// What the recording runs with.
    pub fn info(&self) -> &Info {
        &self.info
    }

    /// Pauses or resumes. Paused time is cut out of the file.
    pub fn set_paused(&self, paused: bool) {
        self.pauses.set(paused);
    }

    /// Whether [`Recorder::set_paused`] paused it.
    pub fn is_paused(&self) -> bool {
        self.pauses.is_paused()
    }

    /// False once the recording stopped on its own, such as on an error.
    pub fn is_running(&self) -> bool {
        self.thread.as_ref().is_some_and(|thread| !thread.is_finished())
    }

    /// Frames sent to the encoder so far.
    pub fn frames_encoded(&self) -> u64 {
        self.counters.encoded.load(Ordering::Relaxed)
    }

    /// Bytes written to the current file so far.
    pub fn bytes_written(&self) -> u64 {
        self.counters.mux.bytes.load(Ordering::Relaxed)
    }

    /// Memory, or disk space, the replay buffer holds.
    pub fn replay_bytes(&self) -> u64 {
        self.outputs.lock().unwrap().replay_bytes()
    }

    /// Writes the replay buffer, or its newest `seconds`, to `path` and returns
    /// the length saved. Recording goes on.
    pub fn save_replay(&self, path: impl AsRef<Path>, seconds: Option<u32>) -> Result<Duration> {
        let replay = self.outputs.lock().unwrap().replay()?;
        output::save_replay(path.as_ref(), replay, seconds)
    }

    /// Starts writing a file while recording, from the next keyframe on.
    pub fn start_file(&self, path: impl AsRef<Path>) -> Result<()> {
        self.outputs.lock().unwrap().start_file(path.as_ref())
    }

    /// Finishes the current file and returns its size. Recording goes on.
    pub fn stop_file(&self) -> Result<u64> {
        let file = self.outputs.lock().unwrap().take_file();
        match file {
            Some(file) => file.finish(),
            None => Err(Error::Unsupported("no file is being written".into())),
        }
    }

    /// Starts streaming to an `rtmp://` or `rtmps://` address from the next
    /// keyframe on, replacing a running stream.
    pub fn start_stream(&self, url: &str) -> Result<()> {
        let stream = Stream::connect(url, self.codec, self.fps, self.stream_tracks.clone(), self.stream_attempts)?;
        if let Some(old) = self.outputs.lock().unwrap().start_stream(stream)? {
            old.finish();
        }
        Ok(())
    }

    /// Ends the stream and returns its stats. Recording goes on.
    pub fn stop_stream(&self) -> Result<StreamStats> {
        let stream = self.outputs.lock().unwrap().take_stream();
        stream.map(Stream::finish).ok_or_else(|| Error::Unsupported("no stream is running".into()))
    }

    /// How the stream is doing.
    pub fn stream_stats(&self) -> Option<StreamStats> {
        self.outputs.lock().unwrap().stream_stats()
    }

    /// Stops, finishes the file and returns what happened.
    pub fn stop(mut self) -> Result<Stats> {
        self.stop.store(true, Ordering::Release);
        let result = self.thread.take().unwrap().join().map_err(|_| Error::Stopped("the recorder"))?;
        result?;
        let c = &self.counters;
        Ok(Stats {
            duration: Duration::from_nanos(c.duration_hns.load(Ordering::Relaxed).max(0) as u64 * 100),
            frames_captured: c.captured.load(Ordering::Relaxed),
            frames_encoded: c.encoded.load(Ordering::Relaxed),
            frames_repeated: c.repeated.load(Ordering::Relaxed),
            frames_dropped: c.dropped.load(Ordering::Relaxed),
            video_samples: c.mux.video_samples.load(Ordering::Relaxed),
            audio_samples: c.mux.audio_samples.load(Ordering::Relaxed),
            bytes: c.mux.bytes.load(Ordering::Relaxed),
            stream: self.outputs.lock().unwrap().ended_stream.take(),
        })
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// `size` scaled down to `max_height` lines, both even.
pub(crate) fn fit((width, height): (u32, u32), max_height: Option<u32>) -> (u32, u32) {
    let (width, height) = match max_height {
        Some(max) if max < height => ((width as u64 * max as u64 / height as u64) as u32, max),
        _ => (width, height),
    };
    (width.max(2) & !1, height.max(2) & !1)
}

/// Captured sound: interleaved stereo at the recording's rate.
pub(crate) struct AudioChunk {
    /// When its first sample was heard, on the recording clock.
    pub at: i64,
    pub pcm: Vec<f32>,
}

/// An audio track's encoder.
pub(crate) trait SoundEncoder: Send + 'static {
    /// Encodes interleaved stereo and appends finished packets, timed from
    /// the first sample given.
    fn encode(&mut self, pcm: &[f32], out: &mut Vec<mux::Packet>) -> Result<()>;
    /// Encodes what's left.
    fn finish(&mut self, out: &mut Vec<mux::Packet>) -> Result<()>;
}

/// An audio track ready to record.
pub(crate) struct AudioSource<E> {
    pub track: AudioTrack,
    pub encoder: E,
    pub rx: Receiver<AudioChunk>,
}

/// The writer and the audio threads, running on the recording clock.
pub(crate) struct Started {
    pub start: i64,
    writer: JoinHandle<Result<()>>,
    audio: Vec<JoinHandle<Result<()>>>,
}

/// Starts the writer and the audio threads. The recording clock starts here.
pub(crate) fn begin<E: SoundEncoder>(
    cfg: &RecorderBuilder,
    (width, height): (u32, u32),
    sources: Vec<AudioSource<E>>,
    (mux_tx, mux_rx): (&SyncSender<MuxMsg>, Receiver<MuxMsg>),
    running: &Running,
) -> Result<Started> {
    let writer = {
        let (outputs, counters) = (running.outputs.clone(), running.counters.clone());
        let mux_cfg = MuxConfig {
            codec: cfg.codec,
            kbps: cfg.rate.nominal_kbps(),
            width,
            height,
            fps: cfg.fps,
            audio: sources.iter().map(|s| s.track.clone()).collect(),
            trim: 0,
        };
        std::thread::Builder::new()
            .name("telecine writer".into())
            .spawn(move || mux::run(mux_cfg, mux_rx, &outputs, &counters.mux))
            .map_err(Error::Io)?
    };
    let start = now_hns();
    let mut audio = Vec::new();
    for (index, source) in sources.into_iter().enumerate() {
        let (stop, pauses, mux) = (running.stop.clone(), running.pauses.clone(), mux_tx.clone());
        let rate = cfg.audio_rate;
        audio.push(
            std::thread::Builder::new()
                .name(format!("telecine audio {index}"))
                .spawn(move || audio_thread(source.rx, source.encoder, (index, rate), start, &stop, &pauses, mux))
                .map_err(Error::Io)?,
        );
    }
    Ok(Started { start, writer, audio })
}

impl Started {
    /// Once the video ended: notes the length, waits for the audio tracks
    /// and the writer.
    pub fn finish(self, running: &Running) -> Result<()> {
        running.stop.store(true, Ordering::Release);
        let now = now_hns();
        let end = running.pauses.unpaused(now).unwrap_or(now - running.pauses.total());
        running.counters.duration_hns.store((end - self.start).max(0), Ordering::Relaxed);
        let audio: Result<Vec<()>> =
            self.audio.into_iter().map(|t| t.join().map_err(|_| Error::Stopped("an audio track"))?).collect();
        let written = self.writer.join().map_err(|_| Error::Stopped("the file writer"))?;
        audio?;
        written
    }
}

/// Gaps longer than this are filled with silence (10 ms).
fn gap(rate: u32) -> i64 {
    rate as i64 / 100
}

/// Sound can arrive this late; silence is filled only behind it (100 ms).
fn latency(rate: u32) -> i64 {
    rate as i64 / 10
}

/// Lines captured sound up with the recording clock and encodes it as `track`.
fn audio_thread(
    rx: Receiver<AudioChunk>,
    mut aac: impl SoundEncoder,
    (track, rate): (usize, u32),
    start: i64,
    stop: &AtomicBool,
    pauses: &Pauses,
    mux: SyncSender<MuxMsg>,
) -> Result<()> {
    let to_frames = |hns: i64| ((hns - start) as i128 * rate as i128 / HNS_PER_SEC as i128) as i64;
    let mut written = 0i64;
    let mut pcm: Vec<f32> = Vec::new();
    let mut packets = Vec::new();
    let send = |packets: &mut Vec<mux::Packet>| -> Result<()> {
        for packet in packets.drain(..) {
            mux.send(MuxMsg::Audio(track, packet)).map_err(|_| Error::Stopped("the file writer"))?;
        }
        Ok(())
    };
    let silence = |pcm: &mut Vec<f32>, frames: i64| pcm.resize(pcm.len() + frames.max(0) as usize * 2, 0.0);

    loop {
        let chunk = match rx.recv_timeout(Duration::from_millis(20)) {
            Ok(chunk) => Some(chunk),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        let idle = chunk.is_none();
        if let Some(chunk) = chunk {
            // Sound from while the recording was paused is dropped.
            if let Some(at) = pauses.unpaused(chunk.at) {
                let at = to_frames(at);
                let frames = (chunk.pcm.len() / 2) as i64;
                let mut skip = 0;
                if at > written + gap(rate) {
                    silence(&mut pcm, at - written);
                    written = at;
                } else if at < written {
                    // Overlaps silence already written, or predates the start.
                    skip = (written - at).min(frames);
                }
                pcm.extend_from_slice(&chunk.pcm[skip as usize * 2..]);
                written += frames - skip;
            }
        } else if let Some(now) = pauses.unpaused(now_hns()) {
            // Nothing playing: keep the track running with silence.
            let target = to_frames(now) - latency(rate);
            if target > written + gap(rate) {
                silence(&mut pcm, target - written);
                written = target;
            }
        }
        if !pcm.is_empty() {
            aac.encode(&pcm, &mut packets)?;
            pcm.clear();
            send(&mut packets)?;
        }
        if stop.load(Ordering::Acquire) && idle {
            break;
        }
    }
    // Pad to the stop time so the track ends with the video.
    if let Some(now) = pauses.unpaused(now_hns()) {
        silence(&mut pcm, to_frames(now) - written);
    }
    aac.encode(&pcm, &mut packets)?;
    aac.finish(&mut packets)?;
    send(&mut packets)?;
    let _ = mux.send(MuxMsg::AudioEnd(track));
    Ok(())
}
