//! Recording on macOS and Linux: the builder, the running recorder and the
//! audio tracks. The platform modules capture and encode the video.
//!
//! ```text
//! capture ─► frame ─► pacer (fps) ─► video encoder ─┐
//! sound (per track) ─► audio encoder ───────────────┴► writer
//! ```

use std::collections::VecDeque;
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
use crate::audio_input::{AudioInput, AudioSource, Level};
use crate::clock::{now_hns, Pauses, HNS_PER_SEC};
use crate::denoise::{self, Denoiser};
use crate::codec::{AudioCodec, RateControl, VideoCodec};
use crate::error::{Error, Result};
use crate::image::Picture;
use crate::mux::{self, AudioTrack, MuxConfig, MuxMsg, MuxStats};
use crate::output::{self, Container, Outputs};
use crate::sound_encode::SoundEncoder as Encoder;
use crate::stream::{Stream, StreamStats};

/// Priority of the recording against other programs, a game above all.
///
/// macOS and Linux have no public way to raise a process's GPU scheduling
/// priority, so this raises the threads that capture and feed the encoder
/// instead: on macOS to the user-interactive quality of service, on Linux to
/// nice -10, or for `Realtime` the round-robin real-time policy. Linux allows
/// either only with `CAP_SYS_NICE` or a high enough `RLIMIT_NICE` or
/// `RLIMIT_RTPRIO`; [`Info::gpu_priority`] says what took effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum GpuPriority {
    /// Leave the priority alone.
    Normal,
    /// Ahead of normal threads.
    #[default]
    High,
    /// Real-time scheduling on Linux; the same as `High` on macOS.
    Realtime,
}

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
    pub(crate) client_area: bool,
    pub(crate) secondary_windows: Option<bool>,
    pub(crate) gpu_priority: GpuPriority,
    pub(crate) audio: Vec<AudioInput>,
    pub(crate) mix_name: String,
    #[cfg(target_os = "macos")]
    pub(crate) exclude_own_audio: bool,
    pub(crate) audio_bitrate_kbps: u32,
    pub(crate) audio_rate: u32,
    pub(crate) audio_codec: AudioCodec,
    pub(crate) flac_bits: u32,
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
            client_area: true,
            secondary_windows: None,
            gpu_priority: GpuPriority::default(),
            audio: vec![AudioInput::new(AudioSource::System, "System")],
            mix_name: "Mix".into(),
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
            flac_bits: 24,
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

    /// For a window source, records only its client area, without the title
    /// bar and borders. On by default. On X11 that is the application's own
    /// window inside the window manager's frame; on macOS the window less the
    /// system's standard title bar height, unless it fills a display. Under
    /// Wayland the desktop decides what a picked window shows.
    pub fn client_area(mut self, on: bool) -> Self {
        self.client_area = on;
        self
    }

    /// Whether a window's menus and pop-ups are recorded with it; off by
    /// default. On X11 these are the windows of the same X client stacked over
    /// it; other windows in front of it never show (given the Composite
    /// extension). On macOS this records the window's app on the window's
    /// display, cut to the window: its menus show, and so do windows it opens
    /// later, but the window can't leave that display.
    pub fn secondary_windows(mut self, on: bool) -> Self {
        self.secondary_windows = Some(on);
        self
    }

    /// How the recording's threads are scheduled against a game's. High by
    /// default. See [`GpuPriority`] for what each system does.
    pub fn gpu_priority(mut self, priority: GpuPriority) -> Self {
        self.gpu_priority = priority;
        self
    }

    /// Records what the system plays as the first track, on by default.
    /// macOS 13 or later; on Linux the default output's monitor.
    pub fn system_audio(mut self, on: bool) -> Self {
        self.audio.retain(|a| a.source != AudioSource::System);
        if on {
            self.audio.insert(0, AudioInput::new(AudioSource::System, "System"));
        }
        self
    }

    /// Records the default microphone as a track of its own, after the
    /// other sources.
    pub fn microphone(mut self, on: bool) -> Self {
        self.audio.retain(|a| a.source != AudioSource::Microphone(None));
        if on {
            self.audio.push(AudioInput::new(AudioSource::Microphone(None), "Microphone"));
        }
        self
    }

    /// Audio sources, in place of the ones set before. Their tracks follow in
    /// this order after the mix track, which exists when any source is
    /// mixed. The first track plays by default.
    pub fn audio_tracks(mut self, tracks: impl IntoIterator<Item = AudioInput>) -> Self {
        self.audio = tracks.into_iter().collect();
        self
    }

    /// Title of the mix track; "Mix" by default.
    pub fn mix_track_name(mut self, name: impl Into<String>) -> Self {
        self.mix_name = name.into();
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
    /// [`AudioCodec::HeAac`] or [`AudioCodec::HeAacV2`] for low bitrates,
    /// [`AudioCodec::Opus`] (with the opus feature), [`AudioCodec::Mp3`] or
    /// [`AudioCodec::Flac`].
    pub fn audio_codec(mut self, codec: AudioCodec) -> Self {
        self.audio_codec = codec;
        self
    }

    /// Bits per sample of FLAC tracks: 24 (the default) keeps everything
    /// the sound is mixed with, 16 makes smaller files, rounded without
    /// dither. Other values take the nearer of the two.
    pub fn flac_bits(mut self, bits: u32) -> Self {
        self.flac_bits = if bits > 20 { 24 } else { 16 };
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
        if let Some(input) = self.audio.iter().find(|a| !a.own_track && a.mix.is_none()) {
            return Err(Error::Unsupported(format!("audio input \"{}\" has no track and isn't mixed", input.name)));
        }
        if self.audio_rate != 48_000 && self.audio.iter().any(|a| a.noise_suppression) {
            return Err(Error::Unsupported("noise suppression takes only 48 kHz audio".into()));
        }
        let tracks = self.audio.iter().any(|a| a.mix.is_some()) as usize + self.audio.iter().filter(|a| a.own_track).count();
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
        let levels: Arc<[Arc<Level>]> = self.audio.iter().map(|a| Arc::new(Level::new(a.muted, a.gain))).collect();
        let live = Arc::new(Live::default());
        let (codec, fps, stream_tracks, stream_attempts) =
            (self.codec, self.fps, self.stream_tracks.clone(), self.stream_attempts);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let thread = {
            let running = Running {
                stop: stop.clone(),
                pauses: pauses.clone(),
                counters: counters.clone(),
                outputs: outputs.clone(),
                levels: levels.clone(),
                live: live.clone(),
            };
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
                levels,
                live,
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
    /// The priority that took effect.
    pub gpu_priority: GpuPriority,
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
    /// Each audio input's volume.
    pub levels: Arc<[Arc<Level>]>,
    pub live: Arc<Live>,
}

/// What the [`Recorder`] asks of the capture while it runs.
#[derive(Default)]
pub(crate) struct Live {
    /// The cover picture, and a number that changes with it.
    pub cover: Mutex<(u64, Option<Arc<Picture>>)>,
    pub frozen: AtomicBool,
    /// Where the area moves to.
    pub moved: Mutex<Option<(u32, u32)>>,
    /// A capture restart asked for, and where its outcome goes.
    pub restart: Mutex<Option<SyncSender<Result<()>>>>,
    /// Snapshots asked for: the widest each may be, and where it goes.
    snapshots: Mutex<Vec<(u32, SyncSender<Picture>)>>,
}

impl Live {
    /// The cover when it changed since `version`, which it updates.
    pub fn cover_since(&self, version: &mut u64) -> Option<Option<Arc<Picture>>> {
        let cover = self.cover.lock().unwrap();
        (cover.0 != *version).then(|| {
            *version = cover.0;
            cover.1.clone()
        })
    }

    /// Whether a snapshot waits.
    pub fn wants_snapshot(&self) -> bool {
        !self.snapshots.lock().unwrap().is_empty()
    }

    /// Answers the snapshots waiting with `picture`, made only when one does.
    pub fn answer_snapshots(&self, picture: impl FnOnce() -> Option<Picture>) {
        let waiting = std::mem::take(&mut *self.snapshots.lock().unwrap());
        if waiting.is_empty() {
            return;
        }
        if let Some(picture) = picture() {
            for (width, tx) in waiting {
                let _ = tx.send(picture.scaled(width));
            }
        }
    }
}

/// A running recording. Call [`Recorder::stop`] to finish the file.
pub struct Recorder {
    stop: Arc<AtomicBool>,
    pauses: Arc<Pauses>,
    counters: Arc<Counters>,
    outputs: Arc<Mutex<Outputs>>,
    levels: Arc<[Arc<Level>]>,
    live: Arc<Live>,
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

    /// Mutes or unmutes audio input `input`, counted in the order given to
    /// [`RecorderBuilder::audio_tracks`]. Its track and its part of the mix
    /// go silent; the track keeps running.
    pub fn set_muted(&self, input: usize, muted: bool) -> Result<()> {
        self.level(input)?.set_muted(muted);
        Ok(())
    }

    /// Whether audio input `input` is muted.
    pub fn is_muted(&self, input: usize) -> Result<bool> {
        Ok(self.level(input)?.is_muted())
    }

    /// Sets the volume of audio input `input`, 1.0 for the level as captured.
    pub fn set_gain(&self, input: usize, gain: f32) -> Result<()> {
        self.level(input)?.set_gain(gain);
        Ok(())
    }

    /// The volume of audio input `input`.
    pub fn gain(&self, input: usize) -> Result<f32> {
        Ok(self.level(input)?.gain())
    }

    fn level(&self, input: usize) -> Result<&Level> {
        self.levels.get(input).map(|l| &**l).ok_or_else(|| Error::Unsupported(format!("no audio input {input}")))
    }

    /// Moves the recorded [`area`](RecorderBuilder::area) to `x`, `y` of the
    /// source; its size stays and it stops at the source's edges.
    pub fn move_area(&self, x: u32, y: u32) {
        *self.live.moved.lock().unwrap() = Some((x, y));
    }

    /// Records `picture` instead of the capture until called with `None`, such
    /// as a card while the recorded window is hidden. It is scaled to the
    /// recording size.
    pub fn set_cover(&self, picture: Option<Picture>) {
        let mut cover = self.live.cover.lock().unwrap();
        cover.0 += 1;
        cover.1 = picture.map(Arc::new);
    }

    /// Keeps recording the frame captured last, ignoring new captures, until
    /// called with `false`. A cover still wins. [`Recorder::snapshot`] goes on
    /// showing the capture.
    pub fn set_frozen(&self, frozen: bool) {
        self.live.frozen.store(frozen, Ordering::Relaxed);
    }

    /// Opens a new capture of the same source; the recording goes on. Fails,
    /// keeping the old capture, when the source can't be opened again.
    pub fn restart_capture(&self) -> Result<()> {
        if !self.is_running() {
            return Err(Error::Stopped("the recorder"));
        }
        let (tx, rx) = mpsc::sync_channel(1);
        *self.live.restart.lock().unwrap() = Some(tx);
        rx.recv_timeout(Duration::from_secs(5)).map_err(|_| Error::Stopped("the recorder"))?
    }

    /// What is being recorded right now, at most `max_width` wide: the cover if
    /// one is set, else the latest captured frame. `None` before the first frame.
    pub fn snapshot(&self, max_width: u32) -> Option<Picture> {
        if let Some(cover) = self.live.cover.lock().unwrap().1.clone() {
            return Some(cover.scaled(max_width));
        }
        if !self.is_running() {
            return None;
        }
        let (tx, rx) = mpsc::sync_channel(1);
        self.live.snapshots.lock().unwrap().push((max_width, tx));
        rx.recv_timeout(Duration::from_secs(1)).ok()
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

/// An audio input the platform opened: its sound, and what keeps the
/// capture running until the recording ends.
pub(crate) struct Opened {
    pub rx: Receiver<AudioChunk>,
    pub keep: Box<dyn Send>,
}

/// PCM from one input for the mix; `None` once the input ended.
type MixMsg = (usize, Option<Vec<f32>>);

/// Where an input's sound goes: its own track, the mix, or both.
struct Outlet {
    track: Option<(usize, Encoder)>,
    mix: Option<(usize, mpsc::Sender<MixMsg>)>,
    level: Arc<Level>,
    denoiser: Option<Denoiser>,
}

/// Every audio input opened and its tracks laid out: the mix first when any
/// input is mixed, then each input with a track of its own, in order.
pub(crate) struct Audio {
    tracks: Vec<AudioTrack>,
    inputs: Vec<(Opened, Outlet, i64)>,
    mix: Option<(usize, Vec<f32>, Receiver<MixMsg>, Encoder)>,
}

impl Audio {
    /// Opens the inputs through `open`, so a missing device fails the start.
    pub fn open(
        cfg: &RecorderBuilder,
        levels: &[Arc<Level>],
        mut open: impl FnMut(&AudioSource) -> Result<Opened>,
    ) -> Result<Self> {
        let encoder = || Encoder::with_bits(cfg.audio_codec, cfg.audio_rate, 2, cfg.audio_bitrate_kbps, cfg.flac_bits);
        let mut tracks = Vec::new();
        let weights: Vec<f32> = cfg.audio.iter().filter_map(|a| a.mix).collect();
        let (mix, mix_tx) = if weights.is_empty() {
            (None, None)
        } else {
            let (tx, rx) = mpsc::channel();
            let encoder = encoder()?;
            tracks.push(encoder.track(&cfg.mix_name));
            (Some((0, weights, rx, encoder)), Some(tx))
        };
        let mut inputs = Vec::new();
        let mut slot = 0;
        for (index, input) in cfg.audio.iter().enumerate() {
            let track = if input.own_track {
                let encoder = encoder()?;
                tracks.push(encoder.track(&input.name));
                Some((tracks.len() - 1, encoder))
            } else {
                None
            };
            let mix = match (&mix_tx, input.mix) {
                (Some(tx), Some(_)) => {
                    slot += 1;
                    Some((slot - 1, tx.clone()))
                }
                _ => None,
            };
            // Earlier by the offset asked for, and by the denoiser's delay.
            let mut offset = input.offset_ms as i64 * 10_000;
            if input.noise_suppression {
                offset += denoise::LATENCY as i64 * HNS_PER_SEC / cfg.audio_rate as i64;
            }
            let denoiser = input.noise_suppression.then(|| Denoiser::new(2));
            let opened = open(&input.source)?;
            inputs.push((opened, Outlet { track, mix, level: levels[index].clone(), denoiser }, offset));
        }
        Ok(Self { tracks, inputs, mix })
    }

    /// The tracks the file describes.
    pub fn tracks(&self) -> Vec<AudioTrack> {
        self.tracks.clone()
    }
}

/// The writer and the audio threads, running on the recording clock.
pub(crate) struct Started {
    pub start: i64,
    writer: JoinHandle<Result<()>>,
    audio: Vec<JoinHandle<Result<()>>>,
    keep: Vec<Box<dyn Send>>,
}

/// Starts the writer and the audio threads. The recording clock starts here.
pub(crate) fn begin(
    cfg: &RecorderBuilder,
    (width, height): (u32, u32),
    audio: Audio,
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
            video_config: Vec::new(),
            audio: audio.tracks.clone(),
            trim: 0,
        };
        std::thread::Builder::new()
            .name("telecine writer".into())
            .spawn(move || mux::run(mux_cfg, mux_rx, &outputs, &counters.mux))
            .map_err(Error::Io)?
    };
    let start = now_hns();
    let rate = cfg.audio_rate;
    let mut threads = Vec::new();
    let mut keep = Vec::new();
    if let Some((track, weights, rx, encoder)) = audio.mix {
        let mux = mux_tx.clone();
        threads.push(
            std::thread::Builder::new()
                .name("telecine mix".into())
                .spawn(move || mix_thread((track, rate), &weights, rx, encoder, mux))
                .map_err(Error::Io)?,
        );
    }
    for (index, (opened, outlet, offset)) in audio.inputs.into_iter().enumerate() {
        let (stop, pauses, mux) = (running.stop.clone(), running.pauses.clone(), mux_tx.clone());
        keep.push(opened.keep);
        let rx = opened.rx;
        threads.push(
            std::thread::Builder::new()
                .name(format!("telecine audio {index}"))
                .spawn(move || input_thread(rx, outlet, (rate, offset), start, &stop, &pauses, mux))
                .map_err(Error::Io)?,
        );
    }
    Ok(Started { start, writer, audio: threads, keep })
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
        drop(self.keep);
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

/// Scales stereo `pcm` from gain `from` to `to`, sliding across it so a
/// change doesn't click.
fn apply_gain(pcm: &mut [f32], from: f32, to: f32) {
    if from == 1.0 && to == 1.0 {
        return;
    }
    if from == 0.0 && to == 0.0 {
        pcm.fill(0.0);
        return;
    }
    let frames = (pcm.len() / 2).max(1);
    for (i, frame) in pcm.chunks_mut(2).enumerate() {
        let gain = from + (to - from) * (i + 1) as f32 / frames as f32;
        for s in frame {
            *s *= gain;
        }
    }
}

fn send(packets: &mut Vec<mux::Packet>, track: usize, mux: &SyncSender<MuxMsg>) -> Result<()> {
    for packet in packets.drain(..) {
        mux.send(MuxMsg::Audio(track, packet)).map_err(|_| Error::Stopped("the file writer"))?;
    }
    Ok(())
}

/// Lines an input's sound up with the recording clock, sample-counted from
/// the start, and hands it to its track and the mix.
fn input_thread(
    rx: Receiver<AudioChunk>,
    mut outlet: Outlet,
    (rate, offset): (u32, i64),
    start: i64,
    stop: &AtomicBool,
    pauses: &Pauses,
    mux: SyncSender<MuxMsg>,
) -> Result<()> {
    let result = pump(rx, &mut outlet, (rate, offset), start, stop, pauses, &mux);
    if let Some((track, _)) = &outlet.track {
        let _ = mux.send(MuxMsg::AudioEnd(*track));
    }
    if let Some((slot, mix)) = &outlet.mix {
        let _ = mix.send((*slot, None));
    }
    result
}

fn pump(
    rx: Receiver<AudioChunk>,
    outlet: &mut Outlet,
    (rate, offset): (u32, i64),
    start: i64,
    stop: &AtomicBool,
    pauses: &Pauses,
    mux: &SyncSender<MuxMsg>,
) -> Result<()> {
    let to_frames = |hns: i64| ((hns - start) as i128 * rate as i128 / HNS_PER_SEC as i128) as i64;
    let mut written = 0i64;
    let mut pcm: Vec<f32> = Vec::new();
    let mut packets = Vec::new();
    let mut gain = outlet.level.current();
    let silence = |pcm: &mut Vec<f32>, frames: i64| pcm.resize(pcm.len() + frames.max(0) as usize * 2, 0.0);
    let mut flush = |pcm: &mut Vec<f32>| -> Result<()> {
        if pcm.is_empty() {
            return Ok(());
        }
        if let Some(denoiser) = &mut outlet.denoiser {
            denoiser.process(pcm);
        }
        let to = outlet.level.current();
        apply_gain(pcm, gain, to);
        gain = to;
        if let Some((slot, mix)) = &outlet.mix {
            // A closed mix only ends the mix; the track goes on.
            let _ = mix.send((*slot, Some(pcm.clone())));
        }
        if let Some((track, encoder)) = &mut outlet.track {
            SoundEncoder::encode(encoder, pcm, &mut packets)?;
            send(&mut packets, *track, mux)?;
        }
        pcm.clear();
        Ok(())
    };

    // Once stopped: the last frame, and how long late sound is waited for.
    let mut end: Option<(i64, i64)> = None;
    loop {
        let chunk = match rx.recv_timeout(Duration::from_millis(20)) {
            Ok(chunk) => Some(chunk),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        let idle = chunk.is_none();
        if end.is_none() && stop.load(Ordering::Acquire) {
            let now = now_hns();
            let last = pauses.unpaused(now).map_or(written, to_frames);
            end = Some((last, now + HNS_PER_SEC / 2));
        }
        if let Some(chunk) = chunk {
            // Sound from while the recording was paused is dropped.
            if let Some(at) = pauses.unpaused(chunk.at - offset) {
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
        } else if let Some(now) = pauses.unpaused(now_hns() - offset) {
            // Nothing playing: keep the track running with silence.
            let target = to_frames(now) - latency(rate);
            if target > written + gap(rate) {
                silence(&mut pcm, target - written);
                written = target;
            }
        }
        if let Some((last, until)) = end {
            // Sources keep sending; nothing past the stop goes in.
            if written > last {
                let cut = ((written - last) as usize * 2).min(pcm.len());
                pcm.truncate(pcm.len() - cut);
                written = last;
            }
            if idle || written >= last || now_hns() > until {
                break;
            }
        }
        flush(&mut pcm)?;
    }
    // Pad to the stop time so the track ends with the video.
    let last = match end {
        Some((last, _)) => last,
        None => pauses.unpaused(now_hns()).map_or(written, to_frames),
    };
    silence(&mut pcm, last - written);
    flush(&mut pcm)?;
    if let Some((track, encoder)) = &mut outlet.track {
        SoundEncoder::finish(encoder, &mut packets)?;
        send(&mut packets, *track, mux)?;
    }
    Ok(())
}

/// Adds the inputs' sound with their weights and encodes the sum as
/// `track`, as far as every running input has delivered.
fn mix_thread(
    (track, rate): (usize, u32),
    weights: &[f32],
    rx: Receiver<MixMsg>,
    mut encoder: Encoder,
    mux: SyncSender<MuxMsg>,
) -> Result<()> {
    let result = mix_loop(rate, weights, rx, &mut encoder, track, &mux);
    let _ = mux.send(MuxMsg::AudioEnd(track));
    result
}

fn mix_loop(
    rate: u32,
    weights: &[f32],
    rx: Receiver<MixMsg>,
    encoder: &mut Encoder,
    track: usize,
    mux: &SyncSender<MuxMsg>,
) -> Result<()> {
    let mut queues: Vec<VecDeque<f32>> = vec![VecDeque::new(); weights.len()];
    let mut ended = vec![false; weights.len()];
    let mut out: Vec<f32> = Vec::new();
    let mut packets = Vec::new();
    let mut mix_out = |queues: &mut [VecDeque<f32>], samples: usize| -> Result<()> {
        out.clear();
        out.extend((0..samples).map(|_| {
            queues.iter_mut().zip(weights).map(|(queue, &weight)| queue.pop_front().map_or(0.0, |s| s * weight)).sum::<f32>()
        }));
        SoundEncoder::encode(encoder, &out, &mut packets)?;
        send(&mut packets, track, mux)
    };
    loop {
        match rx.recv() {
            Ok((slot, Some(pcm))) => queues[slot].extend(pcm),
            Ok((slot, None)) => ended[slot] = true,
            Err(_) => break,
        }
        if ended.iter().all(|&e| e) {
            break;
        }
        // An ended input adds silence from here on.
        let ready = queues.iter().zip(&ended).filter(|(_, e)| !**e).map(|(q, _)| q.len()).min().unwrap_or(0);
        if ready >= gap(rate) as usize * 2 {
            mix_out(&mut queues, ready)?;
        }
    }
    // Every input padded itself to the stop time; mix what is left.
    let rest = queues.iter().map(VecDeque::len).max().unwrap_or(0);
    if rest > 0 {
        mix_out(&mut queues, rest)?;
    }
    SoundEncoder::finish(encoder, &mut packets)?;
    send(&mut packets, track, mux)
}
