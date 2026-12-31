//! The recording pipeline.
//!
//! ```text
//! capture callback ─► BGRA texture ─┐
//!                                   ├► pacer (fps) ─► NV12 pool ─► encoder ─┐
//! WASAPI (per track) ─► audio ──────┼───────────────────────────────────────┴► fMP4 writer
//! ```
//!
//! Pixels never leave the GPU. The pacer emits frames at a constant rate on the
//! QPC clock, which the audio track is counted on too, so they stay in sync.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_WAS_STILL_DRAWING;
use windows::Win32::System::Threading::{AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW};

use crate::codec::{RateControl, VideoCodec};
use crate::audio::{self, AudioSource, AudioStats, Input, Level, MixMsg, Outlet};
use crate::capture::{Capture, CaptureOptions, Latest, Shared, Source};
use crate::clock::{now_hns, Pauses, Timer, HNS_PER_SEC};
use crate::denoise::{self, Denoiser};
use crate::encode::sound::{AudioCodec, SoundEncoder};
use crate::encode::video::VideoConfig;
use crate::encode::{ActiveEncoder, Encoder, Tuning};
use crate::error::{Error, Result};
use crate::gpu::{Gpu, GpuPriority};
use crate::gpu_timer::GpuTimer;
use crate::image::Picture;
use crate::mf::Mta;
use crate::mux::{self, AudioTrack, MuxConfig, MuxMsg, MuxStats};
use crate::output::{self, Container, Outputs};
use crate::stream::{Stream, StreamStats};
use crate::{convert::Converter, mf};

/// One audio source of the recording: a track of its own, part of the mix
/// track, or both.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioInput {
    /// What to capture.
    pub source: AudioSource,
    /// Track title players show.
    pub name: String,
    /// Weight in the mix track, 1.0 for the level as captured; `None` leaves it out.
    pub mix: Option<f32>,
    /// Gets a track of its own.
    pub own_track: bool,
    /// Moves the sound this many milliseconds earlier (later when negative),
    /// for audio paths that hand it over late, like some virtual devices.
    pub offset_ms: i32,
    /// Starts muted; see [`Recorder::set_muted`].
    pub muted: bool,
    /// Volume, 1.0 for the level as captured; see [`Recorder::set_gain`].
    pub gain: f32,
    /// Takes background noise out, for a microphone. Needs 48 kHz audio
    /// and delays the source by 20 ms, which the recording makes up for.
    pub noise_suppression: bool,
}

impl AudioInput {
    /// A track of its own, not in the mix.
    pub fn new(source: AudioSource, name: impl Into<String>) -> Self {
        Self {
            source,
            name: name.into(),
            mix: None,
            own_track: true,
            offset_ms: 0,
            muted: false,
            gain: 1.0,
            noise_suppression: false,
        }
    }

    /// Starts muted.
    pub fn muted(mut self, muted: bool) -> Self {
        self.muted = muted;
        self
    }

    /// Scales the volume by `gain`, 1.0 for the level as captured.
    pub fn gain(mut self, gain: f32) -> Self {
        self.gain = gain;
        self
    }

    /// Takes background noise out, such as fans and hiss on a microphone.
    pub fn noise_suppression(mut self, on: bool) -> Self {
        self.noise_suppression = on;
        self
    }

    /// Moves the sound `ms` milliseconds earlier, or later when negative.
    pub fn offset_ms(mut self, ms: i32) -> Self {
        self.offset_ms = ms;
        self
    }

    /// Also adds it to the mix track with `weight`.
    pub fn mixed(mut self, weight: f32) -> Self {
        self.mix = Some(weight);
        self
    }

    /// Only in the mix track, with `weight`.
    pub fn mix_only(mut self, weight: f32) -> Self {
        self.mix = Some(weight);
        self.own_track = false;
        self
    }
}

/// Settings for a recording. Start it with [`RecorderBuilder::start`].
#[derive(Clone, Debug)]
pub struct RecorderBuilder {
    path: Option<PathBuf>,
    replay_secs: Option<u32>,
    replay_dir: Option<PathBuf>,
    stream: Option<String>,
    container: Container,
    stream_tracks: Vec<usize>,
    stream_attempts: u32,
    source: Source,
    codec: VideoCodec,
    fps: u32,
    rate: RateControl,
    encoder: Encoder,
    tuning: Tuning,
    size: Option<(u32, u32)>,
    max_height: Option<u32>,
    keyframe_secs: u32,
    cursor: bool,
    client_area: bool,
    area: Option<(u32, u32, u32, u32)>,
    secondary_windows: Option<bool>,
    audio: Vec<AudioInput>,
    audio_bitrate_kbps: u32,
    audio_codec: AudioCodec,
    audio_rate: u32,
    mix_name: String,
    gpu_priority: GpuPriority,
}

impl RecorderBuilder {
    /// Records the primary monitor to `path` (fragmented MP4) at 60 fps, H.264 20 Mbit/s,
    /// with system audio.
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
            encoder: Encoder::Hardware,
            tuning: Tuning::default(),
            size: None,
            max_height: None,
            keyframe_secs: 2,
            cursor: true,
            client_area: true,
            area: None,
            secondary_windows: None,
            audio: vec![AudioInput::new(AudioSource::System, "System Audio")],
            audio_bitrate_kbps: 192,
            audio_codec: AudioCodec::Aac,
            audio_rate: audio::SAMPLE_RATE,
            mix_name: "Mix".into(),
            gpu_priority: GpuPriority::default(),
        }
    }

    /// Writes a file to `path` from the start, as [`RecorderBuilder::new`] does.
    pub fn file(mut self, path: impl AsRef<Path>) -> Self {
        self.path = Some(path.as_ref().to_path_buf());
        self
    }

    /// Also keeps the last `seconds` in memory for [`Recorder::save_replay`].
    pub fn replay_buffer(mut self, seconds: u32) -> Self {
        self.replay_secs = (seconds > 0).then_some(seconds);
        self
    }

    /// Keeps the replay buffer in segment files under `dir` instead of memory,
    /// for buffers of minutes. The files outlive the recorder and a crash: see
    /// [`save_replay_segments`](crate::save_replay_segments) and
    /// [`clear_replay_segments`](crate::clear_replay_segments). Give the buffer
    /// a folder of its own.
    pub fn replay_on_disk(mut self, dir: impl AsRef<Path>) -> Self {
        self.replay_dir = Some(dir.as_ref().to_path_buf());
        self
    }

    /// Also streams to an `rtmp://` or `rtmps://` address, such as
    /// `rtmps://a.rtmps.youtube.com/live2/<key>`. The stream carries the first
    /// audio track; HEVC and AV1 go as Enhanced RTMP. Connects before recording
    /// starts, so a refused key fails [`RecorderBuilder::start`].
    pub fn stream(mut self, url: impl Into<String>) -> Self {
        self.stream = Some(url.into());
        self
    }

    /// The audio tracks the stream carries, by their index in the file (the mix
    /// track, when there is one, is 0). The first is the stream's audio; the
    /// rest go as Enhanced RTMP multitrack audio, such as `[0, 1]` for a Twitch
    /// VOD track in track 1. Defaults to `[0]`.
    pub fn stream_tracks(mut self, tracks: impl IntoIterator<Item = usize>) -> Self {
        self.stream_tracks = tracks.into_iter().collect();
        self
    }

    /// How many times a lost stream connection is tried again, waiting 1, 2, 4,
    /// 8 and then 10 seconds between tries. 20 by default; 0 ends the stream
    /// at the first error. The recording goes on either way.
    pub fn stream_reconnect(mut self, attempts: u32) -> Self {
        self.stream_attempts = attempts;
        self
    }

    /// The format of the file, replay saves and files started later.
    /// [`Container::Mp4Fragmented`] by default.
    pub fn container(mut self, container: Container) -> Self {
        self.container = container;
        self
    }

    /// What to record, the primary monitor by default.
    pub fn source(mut self, source: Source) -> Self {
        self.source = source;
        self
    }

    /// The video codec, H.264 by default.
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
        self.rate = RateControl::Cbr { kbps: kbps.max(100) };
        self
    }

    /// The GPU's encoder by default.
    pub fn encoder(mut self, encoder: Encoder) -> Self {
        self.encoder = encoder;
        self
    }

    /// Encoder settings beyond the rate; see [`Tuning`].
    pub fn tuning(mut self, tuning: Tuning) -> Self {
        self.tuning = tuning;
        self
    }

    /// How the encoder spends bits, 20 Mbit/s CBR by default.
    pub fn rate_control(mut self, rate: RateControl) -> Self {
        self.rate = match rate {
            RateControl::Cbr { kbps } => RateControl::Cbr { kbps: kbps.max(100) },
            RateControl::Vbr { kbps, max_kbps } => {
                let kbps = kbps.max(100);
                RateControl::Vbr { kbps, max_kbps: max_kbps.max(kbps) }
            }
            RateControl::Quality(q) => RateControl::Quality(q.clamp(1, 100)),
            RateControl::TargetQuality { cq, kbps, max_kbps } => {
                let kbps = kbps.max(100);
                RateControl::TargetQuality { cq, kbps, max_kbps: max_kbps.max(kbps) }
            }
            RateControl::ConstantQp(qp) => RateControl::ConstantQp(qp),
            RateControl::Lossless => RateControl::Lossless,
        };
        self
    }

    /// Output size. Defaults to the source size; the picture keeps its aspect ratio.
    pub fn size(mut self, width: u32, height: u32) -> Self {
        self.size = Some((width.max(2) & !1, height.max(2) & !1));
        self
    }

    /// Scales the picture down to at most `height` lines, keeping its aspect
    /// ratio. [`RecorderBuilder::size`] wins over this.
    pub fn max_height(mut self, height: u32) -> Self {
        self.max_height = Some(height.max(2));
        self
    }

    /// Records only this rectangle of the source, in its physical pixels, such
    /// as part of a monitor.
    pub fn area(mut self, x: u32, y: u32, width: u32, height: u32) -> Self {
        self.area = Some((x, y, width.max(2), height.max(2)));
        self
    }

    /// Whether a window's menus and pop-ups are recorded with it. Windows 11
    /// 24H2 and later; the system's choice otherwise.
    pub fn secondary_windows(mut self, on: bool) -> Self {
        self.secondary_windows = Some(on);
        self
    }

    /// Seconds between keyframes, which is also the fragment length.
    pub fn keyframe_interval(mut self, secs: u32) -> Self {
        self.keyframe_secs = secs.clamp(1, 10);
        self
    }

    /// Draws the mouse pointer, on by default.
    pub fn cursor(mut self, on: bool) -> Self {
        self.cursor = on;
        self
    }

    /// For a window source, records only its client area, without the title bar
    /// and borders. On by default.
    pub fn client_area(mut self, on: bool) -> Self {
        self.client_area = on;
        self
    }

    /// Records system audio as the only track, or no audio.
    pub fn system_audio(mut self, on: bool) -> Self {
        self.audio = if on { vec![AudioInput::new(AudioSource::System, "System Audio")] } else { Vec::new() };
        self
    }

    /// Audio sources. Their tracks follow in this order after the mix track,
    /// which exists when any source is mixed. The first track plays by default.
    pub fn audio_tracks(mut self, tracks: impl IntoIterator<Item = AudioInput>) -> Self {
        self.audio = tracks.into_iter().collect();
        self
    }

    /// Title of the mix track; "Mix" by default.
    pub fn mix_track_name(mut self, name: impl Into<String>) -> Self {
        self.mix_name = name.into();
        self
    }

    /// Audio bitrate. AAC supports 96, 128, 160 and 192; FLAC ignores it.
    pub fn audio_bitrate_kbps(mut self, kbps: u32) -> Self {
        self.audio_bitrate_kbps = kbps;
        self
    }

    /// Audio samples per second, 48000 (the default) or 44100. Opus takes only 48000.
    pub fn audio_sample_rate(mut self, rate: u32) -> Self {
        self.audio_rate = rate;
        self
    }

    /// The codec of every audio track. [`AudioCodec::Aac`] by default.
    pub fn audio_codec(mut self, codec: AudioCodec) -> Self {
        self.audio_codec = codec;
        self
    }

    /// GPU scheduling priority for the whole process, so a game that fills the GPU
    /// can't starve the recording. Defaults to [`GpuPriority::High`].
    pub fn gpu_priority(mut self, priority: GpuPriority) -> Self {
        self.gpu_priority = priority;
        self
    }

    /// Starts recording. Returns once frames are flowing into the encoder setup.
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
        self.container.check(self.codec, (!self.audio.is_empty()).then_some(self.audio_codec))?;
        let mut outputs = Outputs::new(self.path.clone(), self.container, self.replay_secs, self.replay_dir.as_deref())?;
        let tracks = self.audio.iter().any(|a| a.mix.is_some()) as usize
            + self.audio.iter().filter(|a| a.own_track).count();
        if let Some(&track) = self.stream_tracks.iter().find(|&&t| t >= tracks.max(1)) {
            return Err(Error::Unsupported(format!("no audio track {track} to stream")));
        }
        if let Some(url) = &self.stream {
            let tracks = self.stream_tracks.clone();
            outputs.start_stream(Stream::connect(url, self.codec, self.fps, tracks, self.stream_attempts)?)?;
        }
        mf::startup()?;
        let outputs = Arc::new(Mutex::new(outputs));
        let (codec, fps, stream_tracks, stream_attempts, audio_rate) =
            (self.codec, self.fps, self.stream_tracks.clone(), self.stream_attempts, self.audio_rate);
        let stop = Arc::new(AtomicBool::new(false));
        let counters = Arc::new(Counters::default());
        let pauses = Arc::new(Pauses::default());
        let cover = Arc::new(Cover::default());
        let restart = Arc::new(Mutex::new(None));
        let levels: Arc<[Arc<Level>]> = self.audio.iter().map(|a| Arc::new(Level::new(a.muted, a.gain))).collect();
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let thread = {
            let running = Running {
                stop: stop.clone(),
                pauses: pauses.clone(),
                cover: cover.clone(),
                restart: restart.clone(),
                levels: levels.clone(),
            };
            let counters = counters.clone();
            std::thread::Builder::new()
                .name("telecine video".into())
                .spawn({
                    let outputs = outputs.clone();
                    move || video_thread(self, running, counters, outputs, ready_tx)
                })
                .map_err(Error::Io)?
        };
        match ready_rx.recv() {
            Ok(Ok((info, peek))) => Ok(Recorder {
                pauses,
                levels,
                cover,
                restart,
                peek,
                stop,
                counters,
                outputs,
                thread: Some(thread),
                info,
                codec,
                fps,
                stream_tracks,
                stream_attempts,
                audio_rate,
            }),
            Ok(Err(err)) => {
                let _ = thread.join();
                Err(err)
            }
            Err(_) => Err(thread.join().ok().and_then(Result::err).unwrap_or(Error::Stopped("the recorder"))),
        }
    }
}

/// What the recorder runs on.
#[derive(Clone, Debug)]
pub struct Info {
    /// The encoder's name, such as "NVENC HEVC".
    pub encoder: String,
    /// The GPU's name.
    pub adapter: String,
    /// Width of the video.
    pub width: u32,
    /// Height of the video.
    pub height: u32,
    /// The GPU priority that took effect.
    pub gpu_priority: GpuPriority,
}

/// A running recording. Call [`Recorder::stop`] to finish the file.
pub struct Recorder {
    stop: Arc<AtomicBool>,
    counters: Arc<Counters>,
    outputs: Arc<Mutex<Outputs>>,
    thread: Option<JoinHandle<Result<()>>>,
    info: Info,
    codec: VideoCodec,
    fps: u32,
    stream_tracks: Vec<usize>,
    stream_attempts: u32,
    audio_rate: u32,
    pauses: Arc<Pauses>,
    cover: Arc<Cover>,
    restart: Arc<Restart>,
    levels: Arc<[Arc<Level>]>,
    peek: Peek,
}

/// A pending capture restart and where to send how it went.
type Restart = Mutex<Option<SyncSender<Result<()>>>>;

/// The latest capture and the device to read it with, for snapshots.
struct Peek {
    shared: Arc<Shared>,
    gpu: Mutex<Mta<(ID3D11Device, ID3D11DeviceContext)>>,
}

/// A picture recorded in place of the capture, and its version.
#[derive(Default)]
struct Cover {
    state: Mutex<(u64, Option<Arc<Picture>>)>,
    /// Keep recording the frame captured last; see [`Recorder::set_frozen`].
    frozen: AtomicBool,
}

/// Counts from a finished recording.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Length of the recording, without its pauses.
    pub duration: Duration,
    /// Frames the capture API delivered.
    pub frames_captured: u64,
    /// Frames sent to the encoder.
    pub frames_encoded: u64,
    /// Frames repeated because nothing new was captured in time.
    pub frames_repeated: u64,
    /// Frames skipped because the encoder or the pacer fell behind.
    pub frames_dropped: u64,
    /// Video packets written.
    pub video_samples: u64,
    /// Audio packets written.
    pub audio_samples: u64,
    /// Each audio track and source.
    pub audio: Vec<AudioTrackStats>,
    /// Bytes written to the file.
    pub bytes: u64,
    /// The stream that was running when the recording stopped.
    pub stream: Option<StreamStats>,
    /// Average time to convert and submit one frame, CPU side, in microseconds.
    pub submit_avg_us: f64,
    /// Worst time to convert and submit one frame, CPU side.
    pub submit_max_us: f64,
    /// Average GPU time to copy one captured frame.
    pub gpu_copy_avg_us: f64,
    /// Average GPU time to convert one frame for the encoder.
    pub gpu_convert_avg_us: f64,
    /// Worst GPU time to convert one frame.
    pub gpu_convert_max_us: f64,
    /// All of our GPU work, in milliseconds per second of recording.
    pub gpu_ms_per_sec: f64,
}

/// Counts for the mix track or one audio source.
#[derive(Clone, Debug, Default)]
pub struct AudioTrackStats {
    /// The track or source.
    pub name: String,
    /// Packets encoded.
    pub packets: u64,
    /// Silence filled into gaps the source left.
    pub silence_ms: u64,
}

#[derive(Default, Clone, Copy)]
struct GpuTotals {
    copy_ns: u64,
    copies: u64,
    convert_ns: u64,
    convert_max_ns: u64,
    converts: u64,
}

#[derive(Default)]
struct Counters {
    captured: AtomicU64,
    encoded: AtomicU64,
    repeated: AtomicU64,
    dropped: AtomicU64,
    submit_total_hns: AtomicU64,
    submit_max_hns: AtomicU64,
    duration_hns: AtomicU64,
    gpu: std::sync::Mutex<GpuTotals>,
    mux: MuxStats,
    audio: std::sync::Mutex<Vec<(String, Arc<AudioStats>)>>,
}

impl Recorder {
    /// A recorder writing `path`; see [`RecorderBuilder`].
    pub fn builder(path: impl AsRef<Path>) -> RecorderBuilder {
        RecorderBuilder::new(path)
    }

    /// What the recording runs on.
    pub fn info(&self) -> &Info {
        &self.info
    }

    /// Pauses or resumes. The paused time is left out of the file, the replay
    /// buffer and the stream, as if it never happened.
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
        self.peek.shared.move_area(x, y);
    }

    /// Records `picture` instead of the capture until called with `None`, such
    /// as a card while the recorded window is minimized. It is scaled to the
    /// recording size.
    pub fn set_cover(&self, picture: Option<Picture>) {
        let mut state = self.cover.state.lock().unwrap();
        state.0 += 1;
        state.1 = picture.map(Arc::new);
    }

    /// Keeps recording the frame captured last, ignoring new captures, until
    /// called with `false`; such as while a window is minimized or comes back
    /// black. A cover still wins. [`Recorder::snapshot`] goes on showing the capture.
    pub fn set_frozen(&self, frozen: bool) {
        self.cover.frozen.store(frozen, Ordering::Relaxed);
    }

    /// Opens a new capture session for the same source; the recording goes on.
    /// A window restored from exclusive-fullscreen minimize can keep a session
    /// that delivers about one frame a second, which this mends. Fails, keeping
    /// the old session, while the window is still minimized.
    pub fn restart_capture(&self) -> Result<()> {
        if !self.is_running() {
            return Err(Error::Stopped("the recorder"));
        }
        let (tx, rx) = mpsc::sync_channel(1);
        *self.restart.lock().unwrap() = Some(tx);
        rx.recv_timeout(Duration::from_secs(2)).map_err(|_| Error::Stopped("the recorder"))?
    }

    /// What is being recorded right now, at most `max_width` wide: the cover if
    /// one is set, else the latest captured frame. `None` before the first frame.
    pub fn snapshot(&self, max_width: u32) -> Option<Picture> {
        if let Some(cover) = self.cover.state.lock().unwrap().1.clone() {
            return Some(cover.scaled(max_width));
        }
        let gpu = self.peek.gpu.lock().unwrap();
        let (device, context) = gpu.get();
        let (staging, width, height) = {
            let latest = self.peek.shared.latest.lock().unwrap();
            let texture = latest.texture.as_ref()?;
            let (width, height) = latest.size;
            let desc = D3D11_TEXTURE2D_DESC {
                Width: width,
                Height: height,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
            };
            let mut staging = None;
            unsafe { device.CreateTexture2D(&desc, None, Some(&mut staging)) }.ok()?;
            let staging = staging?;
            let region = D3D11_BOX { left: 0, top: 0, front: 0, right: width, bottom: height, back: 1 };
            unsafe { context.CopySubresourceRegion(&staging, 0, 0, 0, 0, texture, 0, Some(&region)) };
            (staging, width, height)
        };
        // Polled, so the shared context isn't held while the GPU catches up.
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        let until = std::time::Instant::now() + Duration::from_secs(1);
        loop {
            let flags = D3D11_MAP_FLAG_DO_NOT_WAIT.0 as u32;
            match unsafe { context.Map(&staging, 0, D3D11_MAP_READ, flags, Some(&mut mapped)) } {
                Ok(()) => break,
                Err(err) if err.code() == DXGI_ERROR_WAS_STILL_DRAWING && std::time::Instant::now() < until => {
                    std::thread::sleep(Duration::from_millis(1))
                }
                Err(_) => return None,
            }
        }
        let row = width as usize * 4;
        let mut pixels = Vec::with_capacity(row * height as usize);
        for y in 0..height as usize {
            let line = unsafe { std::slice::from_raw_parts((mapped.pData as *const u8).add(y * mapped.RowPitch as usize), row) };
            pixels.extend_from_slice(line);
        }
        unsafe { context.Unmap(&staging, 0) };
        // The capture's alpha means nothing.
        pixels.as_chunks_mut::<4>().0.iter_mut().for_each(|px| px[3] = 255);
        Some(Picture { width, height, pixels }.scaled(max_width))
    }

    /// False once the recording ended by itself, after an error that
    /// [`Recorder::stop`] returns.
    pub fn is_running(&self) -> bool {
        self.thread.as_ref().is_some_and(|thread| !thread.is_finished())
    }

    /// Frames sent to the encoder so far. It stands still while paused.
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

    /// Writes the replay buffer, or its newest `seconds`, to `path` and returns the
    /// length saved. Recording goes on. The clip starts on a keyframe, so it can be
    /// up to one keyframe interval longer than asked.
    pub fn save_replay(&self, path: impl AsRef<Path>, seconds: Option<u32>) -> Result<Duration> {
        let replay = self.outputs.lock().unwrap().replay()?;
        output::save_replay(path.as_ref(), replay, seconds)
    }

    /// Starts writing a file while recording, from the next keyframe on. Fails if a
    /// file is already open.
    pub fn start_file(&self, path: impl AsRef<Path>) -> Result<()> {
        self.outputs.lock().unwrap().start_file(path.as_ref())
    }

    /// Finishes the file started with [`Recorder::start_file`] or given to the
    /// builder, and returns its size. Recording and the replay buffer go on.
    pub fn stop_file(&self) -> Result<u64> {
        let file = self.outputs.lock().unwrap().take_file();
        match file {
            Some(file) => file.finish(),
            None => Err(Error::Unsupported("no file is being written".into())),
        }
    }

    /// Starts streaming to an `rtmp://` or `rtmps://` address from the next
    /// keyframe on; see [`RecorderBuilder::stream`]. Blocks while connecting.
    pub fn start_stream(&self, url: &str) -> Result<()> {
        let tracks = self.stream_tracks.clone();
        let stream = Stream::connect(url, self.codec, self.fps, tracks, self.stream_attempts)?;
        let old = self.outputs.lock().unwrap().start_stream(stream)?;
        if let Some(old) = old {
            old.finish();
        }
        Ok(())
    }

    /// Ends the stream and returns its stats. Recording goes on.
    pub fn stop_stream(&self) -> Result<StreamStats> {
        let stream = self.outputs.lock().unwrap().take_stream();
        stream.map(Stream::finish).ok_or_else(|| Error::Unsupported("no stream is running".into()))
    }

    /// How the stream is doing. A stream that failed stays here, with its error,
    /// until [`Recorder::stop_stream`] or a new [`Recorder::start_stream`].
    pub fn stream_stats(&self) -> Option<StreamStats> {
        self.outputs.lock().unwrap().stream_stats()
    }

    /// Stops, finishes the file and returns what happened.
    pub fn stop(mut self) -> Result<Stats> {
        self.stop.store(true, Ordering::Release);
        let result = self.thread.take().unwrap().join().map_err(|_| Error::Stopped("the recorder"))?;
        result?;
        let c = &self.counters;
        let encoded = c.encoded.load(Ordering::Relaxed);
        let gpu = *c.gpu.lock().unwrap();
        let duration_secs = c.duration_hns.load(Ordering::Relaxed) as f64 / HNS_PER_SEC as f64;
        let avg = |ns: u64, n: u64| ns as f64 / n.max(1) as f64 / 1000.;
        Ok(Stats {
            gpu_copy_avg_us: avg(gpu.copy_ns, gpu.copies),
            gpu_convert_avg_us: avg(gpu.convert_ns, gpu.converts),
            gpu_convert_max_us: gpu.convert_max_ns as f64 / 1000.,
            gpu_ms_per_sec: (gpu.copy_ns + gpu.convert_ns) as f64 / 1e6 / duration_secs.max(0.001),
            duration: Duration::from_nanos(c.duration_hns.load(Ordering::Relaxed) * 100),
            frames_captured: c.captured.load(Ordering::Relaxed),
            frames_encoded: encoded,
            frames_repeated: c.repeated.load(Ordering::Relaxed),
            frames_dropped: c.dropped.load(Ordering::Relaxed),
            video_samples: c.mux.video_samples.load(Ordering::Relaxed),
            audio_samples: c.mux.audio_samples.load(Ordering::Relaxed),
            audio: c
                .audio
                .lock()
                .unwrap()
                .iter()
                .map(|(name, stats)| AudioTrackStats {
                    name: name.clone(),
                    packets: stats.packets.load(Ordering::Relaxed),
                    silence_ms: stats.silence_frames.load(Ordering::Relaxed) * 1000 / self.audio_rate as u64,
                })
                .collect(),
            bytes: c.mux.bytes.load(Ordering::Relaxed),
            submit_avg_us: c.submit_total_hns.load(Ordering::Relaxed) as f64 / encoded.max(1) as f64 / 10.,
            submit_max_us: c.submit_max_hns.load(Ordering::Relaxed) as f64 / 10.,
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

/// What the recorder's threads share with the [`Recorder`].
struct Running {
    stop: Arc<AtomicBool>,
    pauses: Arc<Pauses>,
    cover: Arc<Cover>,
    restart: Arc<Restart>,
    /// Each audio input's volume.
    levels: Arc<[Arc<Level>]>,
}

/// `size` scaled down to `max_height` lines, both even.
fn fit((width, height): (u32, u32), max_height: Option<u32>) -> (u32, u32) {
    let (width, height) = match max_height {
        Some(max) if max < height => ((width as u64 * max as u64 / height as u64) as u32, max),
        _ => (width, height),
    };
    (width.max(2) & !1, height.max(2) & !1)
}

fn video_thread(
    cfg: RecorderBuilder,
    running: Running,
    counters: Arc<Counters>,
    outputs: Arc<Mutex<Outputs>>,
    ready: SyncSender<Result<(Info, Peek)>>,
) -> Result<()> {
    let Running { stop, pauses, cover, restart, levels } = running;
    let setup = (|| {
        mf::com_thread()?;
        let gpu = Gpu::new()?;
        let gpu_priority = crate::gpu::set_priority(cfg.gpu_priority);
        let options = CaptureOptions {
            cursor: cfg.cursor,
            fps: cfg.fps,
            client_area: cfg.client_area,
            area: cfg.area,
            secondary_windows: cfg.secondary_windows,
        };
        let capture = Capture::start(&gpu, cfg.source, &options)?;
        let (width, height) = cfg.size.unwrap_or_else(|| fit(capture.size, cfg.max_height));
        let video = VideoConfig {
            codec: cfg.codec,
            width,
            height,
            fps: cfg.fps,
            rate: cfg.rate,
            keyframe_secs: cfg.keyframe_secs,
            tuning: cfg.tuning,
        };
        // Open every audio source first, so a missing device fails the start.
        // The mix is track 0 when there is one; then the sources with tracks.
        let mut tracks = Vec::new();
        let weights: Vec<f32> = cfg.audio.iter().filter_map(|a| a.mix).collect();
        let mix_tx = if weights.is_empty() {
            None
        } else {
            let (tx, rx) = mpsc::channel();
            tracks.push(AudioThread::mix(&cfg.mix_name, weights, rx, (cfg.audio_codec, cfg.audio_bitrate_kbps, cfg.audio_rate), &counters)?);
            Some(tx)
        };
        let (mut next_track, mut next_slot) = (tracks.len(), 0);
        for (index, input) in cfg.audio.iter().enumerate() {
            let track = input.own_track.then(|| {
                next_track += 1;
                next_track - 1
            });
            let mix = match (&mix_tx, input.mix) {
                (Some(tx), Some(_)) => {
                    next_slot += 1;
                    Some((next_slot - 1, tx.clone()))
                }
                _ => None,
            };
            let running = (&stop, &pauses);
            let outlet = (track, mix, levels[index].clone());
            tracks.push(AudioThread::source(index, input, outlet, (cfg.audio_codec, cfg.audio_bitrate_kbps, cfg.audio_rate), running, &counters)?);
        }
        drop(mix_tx);
        let audio_tracks: Vec<AudioTrack> = tracks.iter_mut().filter_map(|t| t.track.take()).collect();

        // About two seconds of packets; the writer only stalls on a stalled disk.
        let (mux_tx, mux_rx) = mpsc::sync_channel::<MuxMsg>(cfg.fps as usize * 2 + 256);
        let encoder = ActiveEncoder::new(&gpu, cfg.encoder, &video, mux_tx.clone())?;
        let converter = Converter::new(&gpu, (width, height), cfg.fps, encoder.textures().to_vec())?;
        let mut converter = converter;
        let info = Info { encoder: encoder.name().to_string(), adapter: gpu.adapter.clone(), width, height, gpu_priority };

        // Start the clock on a live pipeline: first frame in, encoder asking, converter built.
        let until = std::time::Instant::now() + Duration::from_secs(1);
        while capture.shared.arrived.load(Ordering::Acquire) == 0 && std::time::Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        encoder.wait_ready(Duration::from_secs(2));
        if let Some((sample, slot)) = encoder.acquire() {
            converter.convert(&capture.shared.latest.lock().unwrap(), slot)?;
            encoder.release(sample);
        }

        let writer = {
            let counters = counters.clone();
            let mux_cfg = MuxConfig {
                codec: cfg.codec,
                kbps: cfg.rate.nominal_kbps(),
                width,
                height,
                fps: cfg.fps,
                audio: audio_tracks,
                trim: 0,
            };
            std::thread::Builder::new()
                .name("telecine writer".into())
                .spawn(move || mux::run(mux_cfg, mux_rx, &outputs, &counters.mux))
                .map_err(Error::Io)?
        };
        let start = now_hns();
        let audio_threads: Vec<JoinHandle<Result<()>>> =
            tracks.into_iter().map(|t| t.begin(start, mux_tx.clone())).collect();
        drop(mux_tx);
        Ok((gpu, capture, encoder, converter, writer, audio_threads, start, info))
    })();

    let (gpu, capture, encoder, mut converter, writer, audio_threads, start, info) = match setup {
        Ok(parts) => parts,
        Err(err) => {
            let _ = ready.send(Err(err));
            return Ok(());
        }
    };
    let peek = Peek {
        shared: capture.shared.clone(),
        gpu: Mutex::new(Mta((gpu.device.clone(), gpu.context.clone()))),
    };
    let _ = ready.send(Ok((info, peek)));

    let running = Running { stop: stop.clone(), pauses, cover, restart, levels };
    let paced = pace(&cfg, &gpu, &running, &counters, &capture, &encoder, &mut converter, start);
    stop.store(true, Ordering::Release);
    capture.stop();
    let finished = encoder.finish();
    let audio_result: Result<Vec<()>> =
        audio_threads.into_iter().map(|t| t.join().map_err(|_| Error::Stopped("an audio track"))?).collect();
    let written = writer.join().map_err(|_| Error::Stopped("the file writer"))?;
    counters.captured.store(capture.shared.arrived.load(Ordering::Relaxed), Ordering::Relaxed);
    if let Some(timer) = capture.shared.copy_timer.lock().unwrap().as_mut() {
        settle(&gpu, timer);
        let mut totals = counters.gpu.lock().unwrap();
        totals.copy_ns = timer.total_ns;
        totals.copies = timer.count;
    }
    drop(gpu);
    paced?;
    finished?;
    audio_result?;
    written
}

/// A source's own track, its slot in the mix, and its volume.
type Route = (Option<usize>, Option<(usize, Sender<MixMsg>)>, Arc<Level>);

/// An audio thread, opened and waiting for the recording clock.
struct AudioThread {
    /// The track it writes, if any.
    track: Option<AudioTrack>,
    start: SyncSender<(i64, SyncSender<MuxMsg>)>,
    thread: JoinHandle<Result<()>>,
}

pub(crate) fn describe(name: &str, aac: &SoundEncoder) -> AudioTrack {
    AudioTrack {
        name: name.to_string(),
        codec: aac.codec,
        frame: aac.frame,
        delay: aac.delay,
        sample_rate: aac.sample_rate,
        channels: aac.channels,
        bitrate: aac.bitrate,
        config: aac.config(),
    }
}

impl AudioThread {
    /// Runs `open` on a new thread, then `run` once the recording starts.
    fn spawn<T>(
        name: String,
        open: impl FnOnce() -> Result<(Option<AudioTrack>, T)> + Send + 'static,
        run: impl FnOnce(T, i64, SyncSender<MuxMsg>) -> Result<()> + Send + 'static,
    ) -> Result<Self> {
        let (opened_tx, opened_rx) = mpsc::sync_channel::<Result<Option<AudioTrack>>>(1);
        let (start_tx, start_rx) = mpsc::sync_channel::<(i64, SyncSender<MuxMsg>)>(1);
        let thread = std::thread::Builder::new()
            .name(name)
            .spawn(move || {
                let parts = match open() {
                    Ok((track, parts)) => {
                        let _ = opened_tx.send(Ok(track));
                        parts
                    }
                    Err(err) => {
                        let _ = opened_tx.send(Err(err));
                        return Ok(());
                    }
                };
                // Dropped without a start: the recording never began.
                let Ok((start, mux)) = start_rx.recv() else { return Ok(()) };
                run(parts, start, mux)
            })
            .map_err(Error::Io)?;
        match opened_rx.recv() {
            Ok(Ok(track)) => Ok(Self { track, start: start_tx, thread }),
            Ok(Err(err)) => {
                let _ = thread.join();
                Err(err)
            }
            Err(_) => {
                let _ = thread.join();
                Err(Error::Stopped("an audio track"))
            }
        }
    }

    fn source(
        index: usize,
        input: &AudioInput,
        (track, mix, level): Route,
        (codec, kbps, rate): (AudioCodec, u32, u32),
        (stop, pauses): (&Arc<AtomicBool>, &Arc<Pauses>),
        counters: &Counters,
    ) -> Result<Self> {
        let stats = Arc::new(AudioStats::default());
        counters.audio.lock().unwrap().push((input.name.clone(), stats.clone()));
        let (source, name, stop, pauses) = (input.source.clone(), input.name.clone(), stop.clone(), pauses.clone());
        let denoise = input.noise_suppression;
        let mut offset = input.offset_ms as i64 * 10_000;
        if denoise {
            // Taken as captured earlier by as much as the denoiser holds it back.
            offset += denoise::LATENCY as i64 * HNS_PER_SEC / rate as i64;
        }
        Self::spawn(
            format!("telecine audio {index}"),
            move || {
                mf::com_thread()?;
                let input = Input::open(&source, rate)?.offset(offset);
                let track = match track {
                    Some(track) => Some((track, SoundEncoder::new(codec, rate, audio::CHANNELS, kbps)?)),
                    None => None,
                };
                let described = track.as_ref().map(|(_, aac)| describe(&name, aac));
                let denoiser = denoise.then(|| Denoiser::new(audio::CHANNELS as usize));
                Ok((described, (input, Outlet { track, mix, level, denoiser })))
            },
            move |(input, outlet), start, mux| audio::run(input, start, outlet, &stop, &pauses, mux, &stats),
        )
    }

    fn mix(
        name: &str,
        weights: Vec<f32>,
        rx: Receiver<MixMsg>,
        (codec, kbps, rate): (AudioCodec, u32, u32),
        counters: &Counters,
    ) -> Result<Self> {
        let stats = Arc::new(AudioStats::default());
        counters.audio.lock().unwrap().push((name.to_string(), stats.clone()));
        let name = name.to_string();
        Self::spawn(
            "telecine audio mix".into(),
            move || {
                mf::com_thread()?;
                let aac = SoundEncoder::new(codec, rate, audio::CHANNELS, kbps)?;
                Ok((Some(describe(&name, &aac)), aac))
            },
            move |aac, _, mux| audio::mix((0, rate), &weights, rx, aac, mux, &stats),
        )
    }

    fn begin(self, start: i64, mux: SyncSender<MuxMsg>) -> JoinHandle<Result<()>> {
        let _ = self.start.send((start, mux));
        self.thread
    }
}

/// `picture` as a texture the converter can read.
fn cover_texture(gpu: &Gpu, picture: &Picture) -> windows::core::Result<(ID3D11Texture2D, (u32, u32))> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: picture.width.max(1),
        Height: picture.height.max(1),
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };
    if picture.pixels.len() < picture.width as usize * picture.height as usize * 4 {
        return Err(windows::Win32::Foundation::E_INVALIDARG.into());
    }
    let data = D3D11_SUBRESOURCE_DATA {
        pSysMem: picture.pixels.as_ptr() as *const _,
        SysMemPitch: picture.width * 4,
        SysMemSlicePitch: 0,
    };
    let mut texture = None;
    unsafe { gpu.device.CreateTexture2D(&desc, Some(&data), Some(&mut texture))? };
    let texture = texture.ok_or(windows::Win32::Foundation::E_FAIL)?;
    Ok((texture, (picture.width, picture.height)))
}

/// A copy of the captured frame in `latest`, as version `generation`.
fn hold(gpu: &Gpu, latest: &Latest, generation: u64) -> Option<Latest> {
    let source = latest.texture.as_ref()?;
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    unsafe { source.GetDesc(&mut desc) };
    let mut texture = None;
    unsafe { gpu.device.CreateTexture2D(&desc, None, Some(&mut texture)) }.ok()?;
    let texture = texture?;
    unsafe { gpu.context.CopyResource(&texture, source) };
    Some(Latest { texture: Some(texture), size: latest.size, generation })
}

/// Waits briefly for the last timing queries.
fn settle(gpu: &Gpu, timer: &mut GpuTimer) {
    unsafe { gpu.context.Flush() };
    for _ in 0..50 {
        timer.collect(&gpu.context);
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[allow(clippy::too_many_arguments)]
fn pace(
    cfg: &RecorderBuilder,
    gpu: &Gpu,
    running: &Running,
    counters: &Counters,
    capture: &Capture,
    encoder: &ActiveEncoder,
    converter: &mut Converter,
    start: i64,
) -> Result<()> {
    let Running { stop, pauses, cover, restart, .. } = running;
    let mut task = 0;
    let mmcss = unsafe { AvSetMmThreadCharacteristicsW(windows::core::w!("Capture"), &mut task) };
    let timer = Timer::new()?;
    let fps = cfg.fps as i64;
    // Clock time of frame `index`, after `paused` of pauses.
    let time_of = |index: i64, paused: i64| start + paused + (index as i128 * HNS_PER_SEC as i128 / fps as i128) as i64;
    let mut index: i64 = 0;
    let mut last_arrived = 0;
    let mut gpu_timer = GpuTimer::new(&gpu.device);
    // The cover as a texture, and the version it was made from.
    let mut covered: (u64, Option<Latest>) = (0, None);
    // A copy of the capture while frozen, and how many were made.
    let (mut held, mut holds): (Option<Latest>, u64) = (None, 0);

    while !stop.load(Ordering::Acquire) {
        if let Some(reply) = restart.lock().unwrap().take() {
            let _ = reply.send(capture.restart(gpu));
        }
        if pauses.is_paused() {
            timer.wait_until(now_hns() + HNS_PER_SEC / 200);
            continue;
        }
        let paused = pauses.total();
        timer.wait_until(time_of(index, paused));
        let now = now_hns();
        // Fell more than a frame behind (system stall): skip to now to stay in sync with audio.
        let due = ((now - start - paused) as i128 * fps as i128 / HNS_PER_SEC as i128) as i64;
        if due > index + 1 {
            counters.dropped.fetch_add((due - index) as u64, Ordering::Relaxed);
            index = due;
        }
        {
            let state = cover.state.lock().unwrap();
            if state.0 != covered.0 {
                let texture = state.1.as_ref().and_then(|picture| cover_texture(gpu, picture).ok());
                let generation = u64::MAX - state.0;
                covered = (state.0, texture.map(|(texture, size)| Latest { texture: Some(texture), size, generation }));
            }
        }
        if !cover.frozen.load(Ordering::Relaxed) {
            held = None;
        } else if held.is_none() {
            holds += 1;
            held = hold(gpu, &capture.shared.latest.lock().unwrap(), u64::MAX / 2 + holds);
        }
        let arrived = capture.shared.arrived.load(Ordering::Acquire);
        if arrived > 0 || covered.1.is_some() {
            let mut ticket = encoder.acquire();
            // The encoder can be busy for a moment, as a hardware one is after its
            // first frame: wait up to most of a frame before dropping this one.
            let deadline = time_of(index + 1, paused) - HNS_PER_SEC / fps / 4;
            while ticket.is_none() && now_hns() < deadline {
                timer.wait_until(now_hns() + 5_000);
                ticket = encoder.acquire();
            }
            match ticket {
                Some((sample, slot)) => {
                    let began = now_hns();
                    {
                        let captured;
                        let latest = match (&covered.1, &held) {
                            (Some(cover), _) => cover,
                            (None, Some(held)) => held,
                            (None, None) => {
                                captured = capture.shared.latest.lock().unwrap();
                                &*captured
                            }
                        };
                        match gpu_timer.as_mut() {
                            Some(timer) => timer.time(&gpu.context, || converter.convert(latest, slot))?,
                            None => converter.convert(latest, slot)?,
                        }
                    }
                    encoder.submit(sample, time_of(index, paused) - start - paused)?;
                    let spent = (now_hns() - began).max(0) as u64;
                    counters.submit_total_hns.fetch_add(spent, Ordering::Relaxed);
                    counters.submit_max_hns.fetch_max(spent, Ordering::Relaxed);
                    counters.encoded.fetch_add(1, Ordering::Relaxed);
                    if arrived == last_arrived && covered.1.is_none() {
                        counters.repeated.fetch_add(1, Ordering::Relaxed);
                    }
                    last_arrived = arrived;
                }
                None => {
                    counters.dropped.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        index += 1;
    }
    // Stopped while paused: the pause ends here.
    pauses.set(false);
    counters.duration_hns.store((now_hns() - start - pauses.total()).max(0) as u64, Ordering::Relaxed);
    if let Some(timer) = gpu_timer.as_mut() {
        settle(gpu, timer);
        let mut totals = counters.gpu.lock().unwrap();
        totals.convert_ns = timer.total_ns;
        totals.convert_max_ns = timer.max_ns;
        totals.converts = timer.count;
    }
    if let Ok(handle) = mmcss {
        unsafe {
            let _ = AvRevertMmThreadCharacteristics(handle);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// A window of the test's own that turns white, and a beep, at known
    /// moments: when the screen showed the change and when the speakers took
    /// the beep's first sample.
    mod stimulus {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc;

        use windows::core::w;
        use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, WPARAM};
        use windows::Win32::Graphics::Dwm::DwmFlush;
        use windows::Win32::Graphics::Gdi::{BeginPaint, CreateSolidBrush, DeleteObject, EndPaint, FillRect, RedrawWindow, PAINTSTRUCT, RDW_INVALIDATE, RDW_UPDATENOW};
        use windows::Win32::Media::Audio::*;
        use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CLSCTX_ALL, COINIT_MULTITHREADED};
        use windows::Win32::UI::WindowsAndMessaging::*;

        use crate::clock::now_hns;

        static WHITE: AtomicBool = AtomicBool::new(false);

        extern "system" fn proc(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
            unsafe {
                if message == WM_PAINT {
                    let mut paint = PAINTSTRUCT::default();
                    let dc = BeginPaint(hwnd, &mut paint);
                    let colour = if WHITE.load(Ordering::SeqCst) { 0x00ff_ffff } else { 0 };
                    let brush = CreateSolidBrush(windows::Win32::Foundation::COLORREF(colour));
                    FillRect(dc, &paint.rcPaint, brush);
                    let _ = DeleteObject(brush.into());
                    let _ = EndPaint(hwnd, &paint);
                    return LRESULT(0);
                }
                DefWindowProcW(hwnd, message, wparam, lparam)
            }
        }

        /// Starts the window; each `true`/`false` sent paints it white or
        /// black and answers with when the screen showed it.
        pub fn window() -> (isize, mpsc::Sender<bool>, mpsc::Receiver<i64>) {
            let (hwnd_tx, hwnd_rx) = mpsc::channel();
            let (tx, rx) = mpsc::channel::<bool>();
            let (done_tx, done_rx) = mpsc::channel();
            std::thread::spawn(move || unsafe {
                let class = WNDCLASSW { lpfnWndProc: Some(proc), hInstance: HINSTANCE::default(), lpszClassName: w!("telecine-sync-test"), ..Default::default() };
                RegisterClassW(&class);
                let hwnd = CreateWindowExW(WS_EX_TOPMOST, w!("telecine-sync-test"), w!("telecine sync test"), WS_POPUP | WS_VISIBLE, 40, 40, 320, 180, None, None, None, None).unwrap();
                let _ = hwnd_tx.send(hwnd.0 as isize);
                loop {
                    let mut message = MSG::default();
                    while PeekMessageW(&mut message, None, 0, 0, PM_REMOVE).as_bool() {
                        DispatchMessageW(&message);
                    }
                    match rx.recv_timeout(std::time::Duration::from_millis(5)) {
                        Ok(white) => {
                            WHITE.store(white, Ordering::SeqCst);
                            let _ = RedrawWindow(Some(hwnd), None, None, RDW_INVALIDATE | RDW_UPDATENOW);
                            // The composition that shows it.
                            let _ = DwmFlush();
                            let _ = done_tx.send(now_hns());
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(_) => {
                            let _ = DestroyWindow(hwnd);
                            return;
                        }
                    }
                }
            });
            (hwnd_rx.recv().unwrap(), tx, done_rx)
        }

        /// Starts playing silence; each `()` sent puts a 50 ms beep next in
        /// line and answers with when the speakers took its first sample.
        pub fn speaker() -> (mpsc::Sender<()>, mpsc::Receiver<i64>) {
            let (tx, rx) = mpsc::channel::<()>();
            let (done_tx, done_rx) = mpsc::channel();
            std::thread::spawn(move || unsafe {
                CoInitializeEx(None, COINIT_MULTITHREADED).ok().unwrap();
                let devices: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).unwrap();
                let client: IAudioClient = devices.GetDefaultAudioEndpoint(eRender, eConsole).unwrap().Activate(CLSCTX_ALL, None).unwrap();
                let format = WAVEFORMATEX { wFormatTag: 3, nChannels: 2, nSamplesPerSec: 48_000, nAvgBytesPerSec: 384_000, nBlockAlign: 8, wBitsPerSample: 32, cbSize: 0 };
                let flags = AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
                client.Initialize(AUDCLNT_SHAREMODE_SHARED, flags, 300_000, 0, &format, None).unwrap();
                let size = client.GetBufferSize().unwrap();
                let render: IAudioRenderClient = client.GetService().unwrap();
                let clock: IAudioClock = client.GetService().unwrap();
                let frequency = clock.GetFrequency().unwrap();
                client.Start().unwrap();
                let mut written = 0u64;
                let mut beep: Option<(u64, u64)> = None; // (first frame, frames left)
                let mut waiting: Option<u64> = None;
                loop {
                    match rx.try_recv() {
                        Ok(()) => {
                            beep = Some((written, 2400));
                            waiting = Some(written);
                        }
                        Err(mpsc::TryRecvError::Disconnected) => {
                            let _ = client.Stop();
                            return;
                        }
                        Err(mpsc::TryRecvError::Empty) => {}
                    }
                    let free = size - client.GetCurrentPadding().unwrap();
                    if free > 0 {
                        let out = std::slice::from_raw_parts_mut(render.GetBuffer(free).unwrap() as *mut f32, free as usize * 2);
                        for (i, frame) in out.chunks_mut(2).enumerate() {
                            let n = written + i as u64;
                            let value = match beep {
                                Some((first, left)) if n >= first && n < first + left => 0.3 * ((n - first) as f32 * std::f32::consts::TAU * 1000.0 / 48_000.0).sin(),
                                _ => 0.0,
                            };
                            frame.fill(value);
                        }
                        render.ReleaseBuffer(free, 0).unwrap();
                        written += free as u64;
                    }
                    if let Some(first) = waiting {
                        let (mut position, mut qpc) = (0, 0);
                        clock.GetPosition(&mut position, Some(&mut qpc)).unwrap();
                        let played = position * 48_000 / frequency;
                        if played >= first {
                            let back = (played - first) as i64 * 10_000_000 / 48_000;
                            let _ = done_tx.send(qpc as i64 - back);
                            waiting = None;
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            });
            (tx, done_rx)
        }
    }

    /// Where `values` first rises above `level` after `from`, for each run.
    fn onsets(times: &[i64], values: &[f32], level: f32, gap: i64) -> Vec<i64> {
        let mut found: Vec<i64> = Vec::new();
        for (i, (&t, &v)) in times.iter().zip(values).enumerate() {
            if v > level && (i == 0 || values[i - 1] <= level) && found.last().is_none_or(|&l| t - l > gap) {
                found.push(t);
            }
        }
        found
    }

    /// Flashes a window of its own with a beep at moments it knows, records
    /// that window and the speakers, and checks how far apart the file puts
    /// them against how far apart they really were. Virtual output devices
    /// can hand the sound over late; TC_SYNC_OFFSET_MS takes that out.
    #[test]
    #[ignore = "shows a window, beeps and records both; needs TC_REC_DIR"]
    fn keeps_sound_with_picture() {
        let dir = PathBuf::from(std::env::var("TC_REC_DIR").unwrap());
        let path = dir.join("sync.mp4");
        let offset = std::env::var("TC_SYNC_OFFSET_MS").map_or(0, |ms| ms.parse().unwrap());
        let (hwnd, flash, flashed) = stimulus::window();
        let (beep, beeped) = stimulus::speaker();
        std::thread::sleep(Duration::from_millis(500));
        let recorder = Recorder::builder(&path)
            .container(Container::Mp4)
            .source(Source::Window(hwnd))
            .fps(60)
            .bitrate_kbps(2000)
            .audio_tracks([crate::AudioInput::new(AudioSource::System, "System").offset_ms(offset)])
            .audio_codec(match std::env::var("TC_SYNC_AUDIO").as_deref() {
                Ok("opus") => AudioCodec::Opus,
                Ok("flac") => AudioCodec::Flac,
                _ => AudioCodec::Aac,
            })
            .start()
            .unwrap();
        std::thread::sleep(Duration::from_millis(1500));
        let mut truth = Vec::new();
        for _ in 0..6 {
            beep.send(()).unwrap();
            flash.send(true).unwrap();
            let shown = flashed.recv().unwrap();
            let heard = beeped.recv().unwrap();
            truth.push(heard - shown);
            std::thread::sleep(Duration::from_millis(300));
            flash.send(false).unwrap();
            flashed.recv().unwrap();
            std::thread::sleep(Duration::from_millis(700));
        }
        recorder.stop().unwrap();
        drop((flash, beep));

        // Brightness of every picture and loudness of every millisecond.
        let file = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
        let mut demuxer = crate::Demuxer::open(file).unwrap();
        let tracks = demuxer.tracks().to_vec();
        let video = tracks.iter().find(|t| matches!(t.kind, crate::TrackKind::Video { .. })).unwrap().clone();
        let audio = tracks.iter().find(|t| matches!(t.kind, crate::TrackKind::Audio { .. })).unwrap().clone();
        let crate::TrackKind::Video { codec, .. } = video.kind else { unreachable!() };
        let device = crate::d3d11va::tests::device();
        let mut decoder = crate::VideoDecoder::new(&device, codec).unwrap();
        decoder.configure(&video.config).unwrap();
        let mut reader = crate::FrameReader::new();
        let ffmpeg = std::env::var_os("TC_SYNC_FFMPEG");
        let mut sound = ffmpeg.is_none().then(|| crate::AudioDecoder::for_track(&audio, Some((48_000, 1))).unwrap());
        let (mut picture_times, mut brightness) = (Vec::new(), Vec::new());
        let (mut sound_times, mut loudness) = (Vec::new(), Vec::new());
        let mut take = |decoder: &mut crate::VideoDecoder| {
            while let Some(frame) = decoder.receive() {
                let pixels = reader.bgra(&frame, 16, 9).unwrap();
                picture_times.push(frame.time);
                brightness.push(pixels.iter().map(|&b| b as f32).sum::<f32>() / pixels.len() as f32);
            }
        };
        // The 1 kHz share of each millisecond, over the 5 ms around it: other
        // sounds playing on the computer don't count.
        let mut samples: Vec<f32> = Vec::new();
        let mut first_time = None;
        let mut hear = |sound: &mut crate::AudioDecoder| {
            while let Some(frame) = sound.receive() {
                first_time.get_or_insert(frame.time);
                samples.extend_from_slice(&frame.samples);
            }
        };
        while let Some(packet) = demuxer.read().unwrap() {
            if packet.track == video.id {
                decoder.decode(&packet.data, packet.pts).unwrap();
                take(&mut decoder);
            } else if packet.track == audio.id
                && let Some(sound) = &mut sound
            {
                sound.decode(&packet.data, packet.pts).unwrap();
                hear(sound);
            }
        }
        decoder.flush().unwrap();
        take(&mut decoder);
        if let Some(sound) = &mut sound {
            sound.flush().unwrap();
            hear(sound);
        }
        if let Some(ffmpeg) = &ffmpeg {
            let out = std::process::Command::new(ffmpeg)
                .args(["-v", "error", "-i", path.to_str().unwrap(), "-map", "0:a", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"])
                .output()
                .unwrap();
            samples = out.stdout.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            first_time = Some(0);
        }

        for (i, window) in samples.windows(240).step_by(48).enumerate() {
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for (n, &x) in window.iter().enumerate() {
                let phase = n as f32 * std::f32::consts::TAU * 1000.0 / 48_000.0;
                re += x * phase.cos();
                im += x * phase.sin();
            }
            let tone = (re * re + im * im).sqrt() * 2.0 / window.len() as f32;
            sound_times.push(first_time.unwrap_or(0) + i as i64 * 10_000);
            loudness.push(tone);
        }
        let flashes = onsets(&picture_times, &brightness, 128.0, 5_000_000);
        let beeps = onsets(&sound_times, &loudness, 0.1, 5_000_000);
        assert_eq!(beeps.len(), 6, "beeps found");
        eprintln!("really apart (ms): {:?}", truth.iter().map(|t| t / 10_000).collect::<Vec<_>>());
        eprintln!("flashes {:?}", flashes.iter().map(|t| t / 10_000).collect::<Vec<_>>());
        eprintln!("beeps   {:?}", beeps.iter().map(|t| t / 10_000).collect::<Vec<_>>());
        let mut errors: Vec<i64> = flashes
            .iter()
            .zip(&truth)
            .filter_map(|(&f, &t)| beeps.iter().map(|&b| b - f).filter(|d| d.abs() < 5_000_000).min_by_key(|d| (d - t).abs()).map(|d| d - t))
            .collect();
        errors.sort_unstable();
        eprintln!("sound later than it should be (ms): {:?}", errors.iter().map(|e| e / 10_000).collect::<Vec<_>>());
        assert_eq!(flashes.len(), 6, "flashes found");
        let median = errors[errors.len() / 2];
        assert!(errors[errors.len() - 1] - errors[0] < 300_000, "sound drifts");
        assert!(median.abs() < 400_000, "sound off by {} ms", median / 10_000);
    }

    #[test]
    fn fits_to_the_height_cap() {
        assert_eq!(fit((2560, 1440), Some(1080)), (1920, 1080));
        assert_eq!(fit((1281, 721), None), (1280, 720));
        assert_eq!(fit((1280, 720), Some(1080)), (1280, 720));
    }

    /// Records part of the primary monitor with a pause and a cover; the cover
    /// is checked by its colour, the screen itself is never looked at.
    #[test]
    #[ignore = "records the screen; needs TC_REC_DIR"]
    fn pauses_covers_and_crops() {
        let dir = PathBuf::from(std::env::var("TC_REC_DIR").unwrap());
        let path = dir.join("pause_cover.mp4");
        let recorder = Recorder::builder(&path)
            .container(Container::Mp4)
            .fps(30)
            .bitrate_kbps(4000)
            .area(0, 0, 640, 360)
            .start()
            .unwrap();
        let wait = |secs: f64| std::thread::sleep(Duration::from_secs_f64(secs));
        wait(1.5);
        recorder.set_paused(true);
        assert!(recorder.is_paused());
        wait(1.0);
        recorder.set_paused(false);
        wait(1.0);
        let magenta = Picture { width: 320, height: 180, pixels: [255, 0, 255, 255].repeat(320 * 180) };
        recorder.set_cover(Some(magenta.clone()));
        wait(0.5);
        assert_eq!(recorder.snapshot(160).unwrap().pixels[..4], [255, 0, 255, 255]);
        wait(0.5);
        recorder.set_cover(None);
        wait(0.5);
        // A new session sends its first frame at once.
        let arrived = || recorder.peek.shared.arrived.load(Ordering::Acquire);
        let before = arrived();
        recorder.restart_capture().unwrap();
        wait(0.3);
        assert!(arrived() > before, "no frame after the restart");
        // Frozen, the recording goes on with the held frame.
        let encoded = recorder.frames_encoded();
        recorder.set_frozen(true);
        wait(0.3);
        recorder.set_frozen(false);
        assert!(recorder.frames_encoded() >= encoded + 8, "frames stopped while frozen");
        let began = Instant::now();
        let shot = recorder.snapshot(320).unwrap();
        eprintln!("snapshot {}x{} in {:?}", shot.width, shot.height, began.elapsed());
        assert_eq!((shot.width, shot.height), (320, 180));
        wait(0.5);
        let stats = recorder.stop().unwrap();
        eprintln!("{stats:?}");

        let info = crate::media::probe(&path).unwrap();
        eprintln!("{info:?}");
        let video = info.video.unwrap();
        assert_eq!((video.width, video.height), (640, 360));
        assert!((info.duration.as_secs_f64() - 5.1).abs() < 0.2, "{:?}", info.duration);

        // The cover ran from 2.5 s to 3.5 s of the file.
        crate::mf::com_any();
        let reader = crate::reader::Reader::open(&path).unwrap();
        let streams = reader.streams();
        let stream = streams.iter().find(|s| matches!(s.kind, crate::reader::StreamKind::Video { .. })).unwrap().index;
        reader.select(&[stream]).unwrap();
        reader.video_as_bgra(stream, 640, 360).unwrap();
        reader.seek(28_000_000).unwrap();
        let pixel = loop {
            let decoded = reader.read(stream).unwrap().unwrap();
            if decoded.time >= 29_000_000 {
                let data = crate::reader::bytes(&decoded.sample).unwrap();
                let at = (180 * 640 + 320) * 4;
                break data[at..at + 4].to_vec();
            }
        };
        eprintln!("pixel inside the cover: {pixel:?}");
        assert!(pixel[0] > 230 && pixel[1] < 25 && pixel[2] > 230);
    }
}
