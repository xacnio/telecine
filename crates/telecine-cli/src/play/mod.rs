//! `telecine play`: a file in a window, its sound through the default output,
//! kept in step. What a key does, the clock, the playing threads and the
//! subtitles live here; each system brings its window, its way of drawing a
//! picture and its sound output.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use telecine::{Cue, DecodedFrame, Demuxer, Packet, SubtitleCodec, SubtitlePiece, Track, TrackKind, VideoCodec, VideoDecoder};

use crate::{Result, HNS};

mod audio;
mod video;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
use self::windows as system;

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
use self::linux as system;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use self::macos as system;

#[derive(clap::Args)]
pub struct Args {
    /// The file to play: MP4, MOV, MPEG-TS, MPEG-PS, Matroska, WebM, AVI, FLV,
    /// MP3 or AAC, or an HLS playlist's http(s) address.
    input: PathBuf,
    /// Starts here: seconds, or [hh:]mm:ss[.ms]. Not for streams.
    #[arg(long, short = 's', value_parser = crate::parse_time)]
    start: Option<Duration>,
    /// For HLS: the best variant at most this tall.
    #[arg(long)]
    hls_height: Option<u32>,
    /// Volume in percent, 0 to 200.
    #[arg(long, default_value_t = 100)]
    volume: u32,
    /// The sound track to play, counting from 1. A switches while playing.
    #[arg(long, default_value_t = 1)]
    audio_track: usize,
    /// Speed, 0.25 to 4; the sound keeps its pitch.
    #[arg(long, default_value_t = 1.0)]
    speed: f64,
    /// Starts again at the end.
    #[arg(long = "loop")]
    looping: bool,
    /// A SubRip or WebVTT file to show. One beside the input with its name
    /// and .srt or .vtt is found by itself.
    #[arg(long)]
    sub: Option<PathBuf>,
    /// Starts with subtitles off. S switches between them while playing.
    #[arg(long)]
    no_subs: bool,
    /// Plays without sound.
    #[arg(long)]
    mute: bool,
    /// Starts full screen.
    #[arg(long)]
    fullscreen: bool,
    /// Keeps the window open at the end.
    #[arg(long)]
    keep_open: bool,
    /// Prints how many pictures were drawn and skipped, and how late.
    #[arg(long)]
    stats: bool,
    /// Closes after playing this long, for tests.
    #[arg(long, hide = true, value_parser = crate::parse_time)]
    quit_after: Option<Duration>,
}

/// Speeds the keys step through, in thousandths.
const SPEEDS: [u32; 9] = [250, 500, 750, 1000, 1250, 1500, 2000, 3000, 4000];

/// A window on the screen: it takes keys, the mouse and dropped files, and
/// the picture's thread draws in it with its [`Painter`].
pub(crate) trait Screen: Sized {
    type Painter: Painter;
    type Sound: SoundOut;

    /// A window sized for a picture this big, or for sound alone when its
    /// height is 0.
    fn create(picture: (u32, u32), fullscreen: bool) -> Result<Self>;
    /// Starts showing `shared`.
    fn attach(&mut self, shared: &Arc<Shared>);
    /// The size to draw at, in pixels.
    fn size(&self) -> (u32, u32);
    /// What the picture's thread needs to draw here.
    fn target(&self) -> <Self::Painter as Painter>::Target;
    /// What happened within `timeout`; returns early once anything did.
    fn poll(&mut self, timeout: Duration) -> Vec<Command>;
    fn set_title(&mut self, title: &str);
    fn toggle_fullscreen(&mut self);
    fn fullscreen(&self) -> bool;
    /// Sizes the window for a new picture, unless it fills the screen.
    fn fit(&mut self, picture: (u32, u32));
    fn close(&mut self);
}

/// What shows over a picture.
#[derive(Clone, Copy)]
pub(crate) enum Subtitle<'a> {
    Text(&'a str),
    /// A picture made for a video of `size`, placed on it.
    Picture { piece: &'a SubtitlePiece, size: (u32, u32) },
}

impl Subtitle<'_> {
    /// Where a picture subtitle lands on a picture drawn at `area` (x, y,
    /// width, height): the same, in the same units.
    pub fn place(piece: &SubtitlePiece, size: (u32, u32), area: (f64, f64, f64, f64)) -> (f64, f64, f64, f64) {
        let (sx, sy) = (area.2 / size.0.max(1) as f64, area.3 / size.1.max(1) as f64);
        (area.0 + piece.x as f64 * sx, area.1 + piece.y as f64 * sy, piece.picture.width as f64 * sx, piece.picture.height as f64 * sy)
    }
}

/// BGRA with its colours multiplied by alpha, as GPUs blend.
#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn premultiplied(pixels: &[u8]) -> Vec<u8> {
    let mut out = pixels.to_vec();
    for px in out.as_chunks_mut::<4>().0 {
        let a = px[3] as u32;
        for c in &mut px[..3] {
            *c = ((*c as u32 * a + 127) / 255) as u8;
        }
    }
    out
}

/// Draws pictures in a window, on the picture's thread.
pub(crate) trait Painter: Sized {
    type Target: Send + 'static;

    fn new(target: Self::Target, size: (u32, u32)) -> Result<Self>;
    /// A decoder whose pictures this painter draws.
    fn decoder(&self, codec: VideoCodec) -> Result<VideoDecoder>;
    fn resize(&mut self, size: (u32, u32)) -> Result<()>;
    /// Draws `frame` fitted in the window, `subtitle` over it.
    fn draw(&mut self, frame: &DecodedFrame, subtitle: Option<Subtitle<'_>>) -> Result<()>;
}

/// The default sound output, 48 kHz interleaved stereo f32.
pub(crate) trait SoundOut: Sized {
    fn open() -> Result<Self>;
    /// Frames it holds at most.
    fn size(&self) -> u32;
    /// Frames written and not yet heard.
    fn queued(&self) -> Result<u32>;
    /// How long after leaving the queue a sample is heard, in 100 ns.
    fn latency(&self) -> i64;
    /// Whether it ran out, `queued` being what it said it holds.
    fn dry(&self, queued: u32) -> bool {
        queued < audio::DRY
    }
    fn running(&self) -> bool;
    fn start(&mut self) -> Result<()>;
    /// Stops playing; what is queued stays for the next start.
    fn stop(&mut self) -> Result<()>;
    /// Stops and drops what is queued, for a seek.
    fn reset(&mut self) -> Result<()>;
    /// Queues `frames` frames of interleaved stereo scaled by `gain`.
    fn write(&mut self, samples: impl Iterator<Item = f32>, frames: u32, gain: f32) -> Result<()>;
}

/// What the window asks for.
#[derive(Debug, PartialEq)]
pub(crate) enum Command {
    Pause,
    /// On or back, in 100 ns.
    Seek(i64),
    /// To that tenth of the file.
    Tenth(u32),
    /// One picture on, or back.
    Step(bool),
    /// A step through the speeds, or back to normal with 0.
    Speed(i32),
    Volume(i32),
    Mute,
    NextAudio,
    NextSubtitles,
    Loop,
    Fullscreen,
    /// Out of full screen, or else quit.
    Escape,
    Quit,
    /// Another file dropped on the window.
    Open(PathBuf),
    /// The window's new size in pixels. Windows stores it straight away.
    #[cfg_attr(windows, allow(dead_code))]
    Size(u32, u32),
    /// The window needs its picture again.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    Redraw,
}

/// A key as the window's system names it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Key {
    Space,
    Left,
    Right,
    Up,
    Down,
    PageUp,
    PageDown,
    Backspace,
    Escape,
    Char(char),
}

impl Key {
    /// What the key does in the player.
    pub fn command(self) -> Option<Command> {
        Some(match self {
            Self::Space => Command::Pause,
            Self::Left => Command::Seek(-5 * HNS),
            Self::Right => Command::Seek(5 * HNS),
            Self::PageUp => Command::Seek(60 * HNS),
            Self::PageDown => Command::Seek(-60 * HNS),
            Self::Up => Command::Volume(10),
            Self::Down => Command::Volume(-10),
            Self::Backspace => Command::Speed(0),
            Self::Escape => Command::Escape,
            Self::Char(c) => match c.to_ascii_lowercase() {
                'm' => Command::Mute,
                'a' => Command::NextAudio,
                'l' => Command::Loop,
                's' => Command::NextSubtitles,
                'f' => Command::Fullscreen,
                'q' => Command::Quit,
                '.' => Command::Step(true),
                ',' => Command::Step(false),
                '[' | '-' => Command::Speed(-1),
                ']' | '+' | '=' => Command::Speed(1),
                c @ '0'..='9' => Command::Tenth(c as u32 - '0' as u32),
                _ => return None,
            },
        })
    }
}

/// Where playback is: the sound's position when there is sound, the wall
/// clock otherwise.
pub(crate) struct Clock {
    state: Mutex<Option<(i64, Instant, bool)>>,
    /// Thousandths: 1000 is normal speed.
    speed: AtomicU32,
}

impl Clock {
    fn new(speed: u32) -> Self {
        Self { state: Mutex::new(None), speed: AtomicU32::new(speed) }
    }

    /// The time playing now, once anything set it.
    pub fn now(&self) -> Option<i64> {
        let state = self.state.lock().unwrap();
        let speed = self.speed() as i64;
        state.map(|(time, at, running)| if running { time + at.elapsed().as_nanos() as i64 / 100 * speed / 1000 } else { time })
    }

    /// Whether it moves: set, not paused, and with sound, the sound started.
    pub fn running(&self) -> bool {
        self.state.lock().unwrap().is_some_and(|(_, _, running)| running)
    }

    pub fn set(&self, time: i64, running: bool) {
        *self.state.lock().unwrap() = Some((time, Instant::now(), running));
    }

    pub fn speed(&self) -> u32 {
        self.speed.load(Ordering::SeqCst)
    }

    fn set_speed(&self, speed: u32) {
        let mut state = self.state.lock().unwrap();
        if let Some((time, at, running)) = state.as_mut()
            && *running
        {
            *time += at.elapsed().as_nanos() as i64 / 100 * self.speed() as i64 / 1000;
            *at = Instant::now();
        }
        self.speed.store(speed, Ordering::SeqCst);
    }
}

/// What the window and the two playing threads share.
pub(crate) struct Shared {
    pub path: PathBuf,
    pub clock: Clock,
    pub paused: AtomicBool,
    pub quit: AtomicBool,
    /// Percent; 0 while muted.
    pub volume: AtomicU32,
    muted_volume: AtomicU32,
    /// Bumped on every seek; `target` is where to.
    pub generation: AtomicU64,
    pub target: AtomicI64,
    /// Client size as width << 32 | height, and whether it changed.
    pub size: AtomicU64,
    pub resized: AtomicBool,
    pub video_done: AtomicBool,
    pub audio_done: AtomicBool,
    /// The seek generation, plus one, whose first picture is on screen: the
    /// sound waits for it so both start together.
    pub video_ready: AtomicU64,
    /// Pictures drawn and skipped, and the latest any was drawn, in 100 ns.
    pub drawn: AtomicU64,
    pub skipped: AtomicU64,
    pub worst_late: AtomicI64,
    /// How far from the clock the pictures were drawn, added up, in 100 ns.
    pub offset: AtomicI64,
    /// Times the sound output ran dry while playing.
    pub underruns: AtomicU64,
    /// The sound drives the clock.
    pub has_audio: bool,
    video: bool,
    /// The file's sound tracks and which one plays.
    pub audio_tracks: Vec<Track>,
    pub audio_choice: AtomicUsize,
    looping: AtomicBool,
    /// Asks the picture for one more while paused; `stepped` once it went
    /// ahead of the sound.
    pub step: AtomicBool,
    stepped: AtomicBool,
    /// How long a picture lasts, from the last two.
    pub frame_length: AtomicI64,
    /// Subtitles to choose from, and which shows: 0 for none.
    subtitles: Vec<Subtitles>,
    subtitle_choice: AtomicUsize,
    seekable: bool,
    duration: Option<i64>,
    /// The first time in the file: MPEG-TS seldom starts at 0.
    origin: i64,
    /// A note for the title bar, and until when.
    note: Mutex<Option<(String, Instant)>>,
}

impl Shared {
    pub fn client_size(&self) -> (u32, u32) {
        let size = self.size.load(Ordering::Relaxed);
        ((size >> 32) as u32, size as u32)
    }

    pub fn store_size(&self, width: u32, height: u32) {
        self.size.store((width as u64) << 32 | height as u64, Ordering::SeqCst);
        self.resized.store(true, Ordering::SeqCst);
    }

    pub fn note(&self, text: impl Into<String>) {
        *self.note.lock().unwrap() = Some((text.into(), Instant::now() + Duration::from_secs(2)));
    }

    /// Goes to `time` from the start of the file.
    fn seek_to(&self, time: i64) {
        if !self.seekable {
            self.note("this file can't seek");
            return;
        }
        let time = self.origin + time.clamp(0, self.duration.unwrap_or(i64::MAX).saturating_sub(HNS / 2).max(0));
        self.target.store(time, Ordering::SeqCst);
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.video_done.store(!self.has_video(), Ordering::SeqCst);
        self.audio_done.store(!self.has_audio, Ordering::SeqCst);
        // With sound, the clock waits for it to start again.
        self.clock.set(time, !self.paused.load(Ordering::SeqCst) && !self.has_audio);
    }

    fn seek_by(&self, delta: i64) {
        let now = self.clock.now().map_or(0, |t| t - self.origin);
        self.seek_to(now + delta);
    }

    pub fn has_video(&self) -> bool {
        self.video
    }

    fn toggle_pause(&self) {
        let paused = !self.paused.load(Ordering::SeqCst);
        self.paused.store(paused, Ordering::SeqCst);
        if !paused && self.stepped.swap(false, Ordering::SeqCst) {
            // The picture went on alone: both start again from it.
            self.seek_by(0);
            return;
        }
        if let Some(now) = self.clock.now() {
            self.clock.set(now, !paused);
        }
    }

    /// One picture on or back, paused.
    fn step(&self, forward: bool) {
        if !self.video {
            return;
        }
        if !self.seekable {
            self.note("a stream can't step");
            return;
        }
        if !self.paused.swap(true, Ordering::SeqCst)
            && let Some(now) = self.clock.now()
        {
            self.clock.set(now, false);
        }
        if forward {
            self.stepped.store(true, Ordering::SeqCst);
            self.step.store(true, Ordering::SeqCst);
        } else {
            self.seek_by(-self.frame_length.load(Ordering::SeqCst));
        }
    }

    /// A step through `SPEEDS`, or back to normal with 0.
    fn change_speed(&self, step: i32) {
        if !self.seekable {
            self.note("a stream plays at its own speed");
            return;
        }
        let now = self.clock.speed();
        let at = SPEEDS.iter().position(|&s| s >= now).unwrap_or(SPEEDS.len() - 1) as i32;
        let speed = if step == 0 { 1000 } else { SPEEDS[(at + step).clamp(0, SPEEDS.len() as i32 - 1) as usize] };
        self.clock.set_speed(speed);
        self.note(format!("speed {}x", speed as f64 / 1000.0));
        if self.has_audio {
            // The sound starts again at the new speed.
            self.seek_by(0);
        }
    }

    fn next_audio(&self) {
        let count = self.audio_tracks.len();
        if count < 2 {
            self.note("no other sound track");
            return;
        }
        if !self.seekable {
            self.note("a stream keeps its sound track");
            return;
        }
        let choice = (self.audio_choice.load(Ordering::SeqCst) + 1) % count;
        self.audio_choice.store(choice, Ordering::SeqCst);
        let track = &self.audio_tracks[choice];
        let language = track.language.as_deref().map(|l| format!(" {l}")).unwrap_or_default();
        let codec = match track.kind {
            TrackKind::Audio { channels, .. } => format!(" {}, {channels} ch", crate::codec_name(track)),
            _ => String::new(),
        };
        self.note(format!("sound {}/{count}{language}{codec}", choice + 1));
        self.seek_by(0);
    }

    fn next_subtitles(&self) {
        let count = self.subtitles.len();
        if count == 0 {
            self.note("no subtitles");
            return;
        }
        let choice = (self.subtitle_choice.load(Ordering::SeqCst) + 1) % (count + 1);
        self.subtitle_choice.store(choice, Ordering::SeqCst);
        match self.subtitles.get(choice.wrapping_sub(1)) {
            None => self.note("subtitles off"),
            Some(subtitles) => {
                self.note(format!("subtitles {choice}/{count}: {}", subtitles.label()));
                // A track's earlier cues come in again from a little before.
                if matches!(subtitles, Subtitles::Track { .. }) && self.seekable && self.video {
                    self.seek_by(0);
                }
            }
        }
    }

    /// The subtitle track whose packets the picture's thread keeps, if one
    /// shows.
    pub fn subtitle_track(&self) -> Option<(u32, SubtitleCodec)> {
        match self.subtitles.get(self.subtitle_choice.load(Ordering::Relaxed).wrapping_sub(1))? {
            Subtitles::Track { id, codec, .. } => Some((*id, *codec)),
            Subtitles::File { .. } => None,
        }
    }

    /// What shows at `time`: from the file chosen, or from `cues` read from
    /// the chosen track.
    pub fn subtitle_at(&self, time: i64, cues: &[Cue]) -> Option<String> {
        let cues = match self.subtitles.get(self.subtitle_choice.load(Ordering::Relaxed).wrapping_sub(1))? {
            Subtitles::Track { .. } => cues,
            Subtitles::File { cues, .. } => {
                // Sorted by start: only those started by now count.
                &cues[..cues.partition_point(|c| c.start <= time)]
            }
        };
        let text: Vec<&str> = cues.iter().filter(|c| c.start <= time && time < c.end).map(|c| c.text.as_str()).collect();
        (!text.is_empty()).then(|| text.join("\n"))
    }

    fn toggle_loop(&self) {
        let looping = !self.looping.load(Ordering::SeqCst);
        self.looping.store(looping, Ordering::SeqCst);
        self.note(if looping { "loop on" } else { "loop off" });
    }

    fn change_volume(&self, step: i32) {
        let volume = (self.volume.load(Ordering::Relaxed) as i32 + step).clamp(0, 200) as u32;
        self.volume.store(volume, Ordering::Relaxed);
        self.note(format!("volume {volume}%"));
    }

    fn toggle_mute(&self) {
        let volume = self.volume.load(Ordering::Relaxed);
        if volume > 0 {
            self.muted_volume.store(volume, Ordering::Relaxed);
            self.volume.store(0, Ordering::Relaxed);
            self.note("muted");
        } else {
            let back = self.muted_volume.load(Ordering::Relaxed).max(10);
            self.volume.store(back, Ordering::Relaxed);
            self.note(format!("volume {back}%"));
        }
    }

    /// Does what a command asks of playback; the window's own are left out.
    fn apply(&self, command: &Command) {
        match *command {
            Command::Pause => self.toggle_pause(),
            Command::Seek(delta) => self.seek_by(delta),
            Command::Tenth(tenth) => {
                if let Some(duration) = self.duration {
                    self.seek_to(duration * tenth as i64 / 10);
                }
            }
            Command::Step(forward) => self.step(forward),
            Command::Speed(step) => self.change_speed(step),
            Command::Volume(step) => self.change_volume(step),
            Command::Mute => self.toggle_mute(),
            Command::NextAudio => self.next_audio(),
            Command::NextSubtitles => self.next_subtitles(),
            Command::Loop => self.toggle_loop(),
            Command::Size(width, height) => self.store_size(width, height),
            Command::Redraw => self.resized.store(true, Ordering::SeqCst),
            Command::Fullscreen | Command::Escape | Command::Quit | Command::Open(_) => {}
        }
    }

    fn title(&self) -> String {
        let name = self.path.file_name().map_or_else(|| self.path.display().to_string(), |n| n.to_string_lossy().into_owned());
        let now = self.clock.now().map_or("--:--".to_string(), |t| short((t - self.origin).max(0)));
        let total = self.duration.map(|d| format!(" / {}", short(d))).unwrap_or_default();
        let paused = if self.paused.load(Ordering::Relaxed) { "  paused" } else { "" };
        let speed = match self.clock.speed() {
            1000 => String::new(),
            speed => format!("  {}x", speed as f64 / 1000.0),
        };
        let looping = if self.looping.load(Ordering::Relaxed) { "  loop" } else { "" };
        let note = match &*self.note.lock().unwrap() {
            Some((text, until)) if Instant::now() < *until => format!("  {text}"),
            _ => String::new(),
        };
        format!("{name}  {now}{total}{paused}{speed}{looping}{note}")
    }
}

/// `m:ss` or `h:mm:ss`.
fn short(hns: i64) -> String {
    let s = hns / HNS;
    if s >= 3600 { format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) } else { format!("{}:{:02}", s / 60, s % 60) }
}

/// Subtitles to choose from.
enum Subtitles {
    Track { id: u32, codec: SubtitleCodec, label: String },
    File { cues: Vec<Cue>, label: String },
}

impl Subtitles {
    fn label(&self) -> &str {
        match self {
            Self::Track { label, .. } | Self::File { label, .. } => label,
        }
    }

    /// A SubRip or WebVTT file, its times moved on by `origin`.
    fn file(path: &Path, origin: i64) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let text = match String::from_utf8(bytes) {
            Ok(text) => text,
            // Older files are in the system's own code page.
            Err(e) => system::ansi(e.as_bytes()),
        };
        let mut cues = telecine::parse_subtitles(&text);
        if cues.is_empty() {
            return Err(format!("{}: no subtitles in it", path.display()).into());
        }
        for cue in &mut cues {
            cue.start += origin;
            cue.end += origin;
        }
        let label = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
        Ok(Self::File { cues, label })
    }
}

/// Text in the Windows code page of the user's language: 1254 for Turkish,
/// 1252 otherwise. Subtitle files written on Windows come in these.
#[cfg(not(windows))]
fn code_page_text(bytes: &[u8]) -> String {
    let turkish = ["LC_ALL", "LC_CTYPE", "LANG"]
        .iter()
        .find_map(|name| std::env::var(name).ok().filter(|v| !v.is_empty()))
        .is_some_and(|v| v.starts_with("tr"));
    // 0x80 to 0x9f in 1252; the rest is Latin-1.
    const HIGH: [char; 32] = [
        '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8d}', 'Ž', '\u{8f}', '\u{90}', '‘', '’',
        '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9d}', 'ž', 'Ÿ',
    ];
    bytes
        .iter()
        .map(|&b| match (b, turkish) {
            (0x80..=0x9f, _) => HIGH[b as usize - 0x80],
            (0xd0, true) => 'Ğ',
            (0xdd, true) => 'İ',
            (0xde, true) => 'Ş',
            (0xf0, true) => 'ğ',
            (0xfd, true) => 'ı',
            (0xfe, true) => 'ş',
            _ => b as char,
        })
        .collect()
}

/// Where a playing thread gets its packets: a file opened for it alone, or
/// the one reader of a stream, which can't be opened twice alike.
pub enum Packets {
    File(Demuxer<crate::Source>),
    Feed { rx: Receiver<Packet>, tracks: Arc<Mutex<(u32, Vec<Track>)>> },
}

impl Packets {
    fn file(path: &Path) -> Result<Self> {
        Ok(Self::File(crate::open_input(path, None)?.0))
    }

    /// The next packet; `None` at the end, or when quitting.
    pub fn read(&mut self, shared: &Shared) -> Result<Option<Packet>> {
        match self {
            Self::File(demuxer) => Ok(demuxer.read()?),
            Self::Feed { rx, .. } => loop {
                match rx.recv_timeout(Duration::from_millis(100)) {
                    Ok(packet) => return Ok(Some(packet)),
                    Err(RecvTimeoutError::Timeout) if !shared.quit.load(Ordering::SeqCst) => {}
                    Err(_) => return Ok(None),
                }
            },
        }
    }

    pub fn seek(&mut self, time: i64) -> Result<i64> {
        match self {
            Self::File(demuxer) => Ok(demuxer.seek(time)?),
            Self::Feed { .. } => Err("a stream can't seek".into()),
        }
    }

    pub fn tracks_version(&self) -> u32 {
        match self {
            Self::File(demuxer) => demuxer.tracks_version(),
            Self::Feed { tracks, .. } => tracks.lock().unwrap().0,
        }
    }

    pub fn track(&self, id: u32) -> Option<Track> {
        match self {
            Self::File(demuxer) => demuxer.tracks().iter().find(|t| t.id == id).cloned(),
            Self::Feed { tracks, .. } => tracks.lock().unwrap().1.iter().find(|t| t.id == id).cloned(),
        }
    }
}

/// Reads a stream on a thread of its own and hands each track's packets to
/// the thread that plays it.
fn feed(
    mut demuxer: Demuxer<crate::Source>,
    first: Vec<Packet>,
    video: Option<u32>,
    audio: Option<u32>,
    shared: Arc<Shared>,
) -> (Option<Packets>, Option<Packets>) {
    let tracks = Arc::new(Mutex::new((demuxer.tracks_version(), demuxer.tracks().to_vec())));
    // Some seconds of packets ahead at most, so a paused player stops reading.
    let channel = |on: Option<u32>| on.map(|_| mpsc::sync_channel::<Packet>(2048));
    let (video_channel, audio_channel) = (channel(video), channel(audio));
    let mut outs: Vec<(u32, SyncSender<Packet>)> = Vec::new();
    outs.extend(video.zip(video_channel.as_ref().map(|c| c.0.clone())));
    outs.extend(audio.zip(audio_channel.as_ref().map(|c| c.0.clone())));
    let shared_tracks = tracks.clone();
    std::thread::spawn(move || {
        let send = |packet: Packet, outs: &mut Vec<(u32, SyncSender<Packet>)>| {
            // A thread that stopped, such as sound with no decoder, is left out.
            if let Some(i) = outs.iter().position(|(id, _)| *id == packet.track)
                && outs[i].1.send(packet).is_err()
            {
                outs.remove(i);
            }
        };
        for packet in first {
            send(packet, &mut outs);
        }
        while !shared.quit.load(Ordering::SeqCst) && !outs.is_empty() {
            match demuxer.read() {
                Ok(Some(packet)) => {
                    if demuxer.tracks_version() != shared_tracks.lock().unwrap().0 {
                        *shared_tracks.lock().unwrap() = (demuxer.tracks_version(), demuxer.tracks().to_vec());
                    }
                    send(packet, &mut outs);
                }
                Ok(None) => break,
                Err(e) => {
                    shared.note(format!("the stream stopped: {e}"));
                    break;
                }
            }
        }
    });
    let packets = |channel: Option<(SyncSender<Packet>, Receiver<Packet>)>| {
        channel.map(|(_, rx)| Packets::Feed { rx, tracks: tracks.clone() })
    };
    (packets(video_channel), packets(audio_channel))
}

/// A playing thread; `true` beside it for the picture's.
type Player = std::thread::JoinHandle<std::result::Result<(), String>>;

/// One file being played.
struct Session {
    shared: Arc<Shared>,
    video: Option<(Track, Packets)>,
    audio: Option<(Track, Packets)>,
    picture: (u32, u32),
    start: Option<Duration>,
}

impl Session {
    /// Opens `input`; the volume, speed and loop carry on from `before`.
    fn open(args: &Args, input: &Path, start: Option<Duration>, audio_track: usize, before: Option<&Shared>) -> Result<Self> {
        let (mut demuxer, live) = crate::open_input(input, args.hls_height)?;
        let stream = crate::is_url(input);
        let tracks = demuxer.tracks().to_vec();
        let video = tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).cloned();
        let audio_tracks: Vec<Track> = tracks.iter().filter(|t| matches!(t.kind, TrackKind::Audio { .. })).cloned().collect();
        if video.is_none() && audio_tracks.is_empty() {
            return Err("nothing to play: no audio or video track".into());
        }
        if audio_track == 0 || (audio_track > audio_tracks.len() && !audio_tracks.is_empty()) {
            return Err(format!("--audio-track: the file has {} sound tracks", audio_tracks.len()).into());
        }
        let audio_choice = audio_track - 1;
        let audio = audio_tracks.get(audio_choice).cloned();
        let seekable = !stream && demuxer.seek(0).is_ok();
        let mut first = Vec::new();
        for _ in 0..16 {
            let Ok(Some(packet)) = demuxer.read() else { break };
            first.push(packet);
        }
        let origin = first.iter().map(|p| p.pts).min();
        let has_audio = audio.is_some();
        // A file named on the command line first, then one found beside the
        // input, then the input's own tracks.
        let mut subtitles = Vec::new();
        let named = args.sub.as_ref().filter(|_| before.is_none());
        let beside = match named.is_some() || stream {
            true => None,
            false => ["srt", "vtt"].iter().map(|e| input.with_extension(e)).find(|p| p.is_file()),
        };
        for path in named.into_iter().chain(beside.as_ref()) {
            subtitles.push(Subtitles::file(path, origin.unwrap_or(0))?);
        }
        for track in &tracks {
            if let TrackKind::Subtitle { codec } = track.kind {
                let language = track.language.as_deref().map(|l| format!("{l} ")).unwrap_or_default();
                let label = format!("{language}{}", crate::subtitle_name(codec));
                subtitles.push(Subtitles::Track { id: track.id, codec, label });
            }
        }
        let subtitle_choice = usize::from(!subtitles.is_empty() && !args.no_subs);
        let (volume, muted_volume, speed, looping) = match before {
            Some(before) => (
                before.volume.load(Ordering::Relaxed),
                before.muted_volume.load(Ordering::Relaxed),
                before.clock.speed(),
                before.looping.load(Ordering::Relaxed),
            ),
            None => (
                if args.mute { 0 } else { args.volume.min(200) },
                args.volume.clamp(10, 200),
                (args.speed.clamp(0.25, 4.0) * 1000.0).round() as u32,
                args.looping,
            ),
        };
        let shared = Arc::new(Shared {
            path: input.to_path_buf(),
            clock: Clock::new(if seekable { speed } else { 1000 }),
            paused: AtomicBool::new(false),
            quit: AtomicBool::new(false),
            volume: AtomicU32::new(volume),
            muted_volume: AtomicU32::new(muted_volume),
            generation: AtomicU64::new(0),
            target: AtomicI64::new(0),
            size: AtomicU64::new(0),
            resized: AtomicBool::new(false),
            video_done: AtomicBool::new(video.is_none()),
            audio_done: AtomicBool::new(!has_audio),
            video_ready: AtomicU64::new(0),
            drawn: AtomicU64::new(0),
            skipped: AtomicU64::new(0),
            worst_late: AtomicI64::new(0),
            offset: AtomicI64::new(0),
            underruns: AtomicU64::new(0),
            has_audio,
            video: video.is_some(),
            audio_tracks,
            audio_choice: AtomicUsize::new(audio_choice),
            looping: AtomicBool::new(looping),
            step: AtomicBool::new(false),
            stepped: AtomicBool::new(false),
            frame_length: AtomicI64::new(HNS / 30),
            subtitles,
            subtitle_choice: AtomicUsize::new(subtitle_choice),
            seekable,
            duration: demuxer.duration().filter(|_| !live),
            origin: origin.unwrap_or(0),
            note: Mutex::new(None),
        });
        // A file is opened again by each thread; a stream is read once.
        let (video_packets, audio_packets) = if stream {
            feed(demuxer, first, video.as_ref().map(|t| t.id), audio.as_ref().map(|t| t.id), shared.clone())
        } else {
            drop(demuxer);
            let open = |on: bool| on.then(|| Packets::file(input)).transpose();
            (open(video.is_some())?, open(audio.is_some())?)
        };
        let picture = match video.as_ref().map(|t| &t.kind) {
            Some(TrackKind::Video { width, height, .. }) if *width > 0 && *height > 0 => (*width, *height),
            Some(_) => (1280, 720),
            None => (640, 0),
        };
        Ok(Self { shared, video: video.zip(video_packets), audio: audio.zip(audio_packets), picture, start })
    }

    /// Starts playing in `screen`.
    fn start<S: Screen>(&mut self, screen: &mut S) -> Result<Vec<(bool, Player)>> {
        let shared = self.shared.clone();
        screen.attach(&shared);
        let (width, height) = screen.size();
        shared.store_size(width, height);
        if let Some(start) = self.start {
            shared.seek_to((start.as_nanos() / 100) as i64);
        }
        screen.set_title(&shared.title());
        let mut threads = Vec::new();
        if let Some((track, packets)) = self.video.take() {
            let shared = shared.clone();
            let target = screen.target();
            threads.push((true, std::thread::Builder::new().name("video".into()).spawn(move || {
                let result = video::run::<S::Painter>(packets, track, &shared, target);
                shared.video_done.store(true, Ordering::SeqCst);
                if let Err(e) = &result {
                    shared.note(format!("no picture: {e}"));
                }
                result.map_err(|e| e.to_string())
            })?));
        }
        if let Some((_, packets)) = self.audio.take() {
            let shared = shared.clone();
            threads.push((false, std::thread::Builder::new().name("audio".into()).spawn(move || {
                let result = audio::run::<S::Sound>(packets, &shared);
                if let Err(e) = &result {
                    // Picture on without sound: the wall clock takes over.
                    shared.note(format!("no sound: {e}"));
                    let now = shared.clock.now();
                    shared.clock.set(now.unwrap_or(0), !shared.paused.load(Ordering::SeqCst));
                }
                shared.audio_done.store(true, Ordering::SeqCst);
                result.map_err(|e| e.to_string())
            })?));
        }
        Ok(threads)
    }
}

pub fn run(args: Args) -> Result<()> {
    let mut session = Session::open(&args, &args.input, args.start, args.audio_track, None)?;
    let mut screen = system::Window::create(session.picture, args.fullscreen)?;
    loop {
        let threads = session.start(&mut screen)?;
        let shared = session.shared.clone();
        let next = events(&args, &shared, &mut screen);
        shared.quit.store(true, Ordering::SeqCst);
        if next.is_none() {
            screen.close();
        }
        let mut failure = None;
        for (video, thread) in threads {
            match thread.join() {
                Ok(Err(e)) if video => failure = Some(format!("the picture: {e}")),
                Ok(Err(e)) => eprintln!("telecine: the sound: {e}"),
                Err(_) => failure = Some("a playing thread panicked".to_string()),
                Ok(Ok(())) => {}
            }
        }
        if args.stats {
            let drawn = shared.drawn.load(Ordering::SeqCst);
            eprintln!(
                "{}: {} pictures drawn, {} skipped, the latest {:.1} ms late, {:.1} ms from the clock on average, {} sound underruns",
                shared.path.display(),
                drawn,
                shared.skipped.load(Ordering::SeqCst),
                shared.worst_late.load(Ordering::SeqCst) as f64 / 10_000.0,
                shared.offset.load(Ordering::SeqCst) as f64 / 10_000.0 / drawn.max(1) as f64,
                shared.underruns.load(Ordering::SeqCst),
            );
        }
        match next {
            Some(next) => {
                if let Some(e) = failure {
                    eprintln!("telecine: {e}");
                }
                session = next;
                screen.fit(session.picture);
            }
            None => return failure.map_or(Ok(()), |e| Err(e.into())),
        }
    }
}


/// Runs the window until it closes, or until a dropped file opens.
fn events<S: Screen>(args: &Args, shared: &Shared, screen: &mut S) -> Option<Session> {
    let started = Instant::now();
    loop {
        for command in screen.poll(Duration::from_millis(200)) {
            match command {
                Command::Quit => return None,
                Command::Escape if screen.fullscreen() => screen.toggle_fullscreen(),
                Command::Escape => return None,
                Command::Fullscreen => screen.toggle_fullscreen(),
                Command::Open(path) => match Session::open(args, &path, None, 1, Some(shared)) {
                    Ok(session) => return Some(session),
                    Err(e) => {
                        let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
                        shared.note(format!("can't play {name}: {e}"));
                    }
                },
                command => shared.apply(&command),
            }
        }
        screen.set_title(&shared.title());
        let done = shared.video_done.load(Ordering::SeqCst) && shared.audio_done.load(Ordering::SeqCst);
        let paused = shared.paused.load(Ordering::SeqCst);
        if done && !paused && shared.looping.load(Ordering::SeqCst) && shared.seekable {
            shared.seek_to(0);
        } else if done && !args.keep_open && !paused {
            return None;
        }
        if args.quit_after.is_some_and(|after| started.elapsed() >= after) {
            return None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shows_short_times() {
        assert_eq!(short(0), "0:00");
        assert_eq!(short(65 * 10_000_000), "1:05");
        assert_eq!(short(605 * 10_000_000), "10:05");
        assert_eq!(short(3_725 * 10_000_000), "1:02:05");
    }

    #[test]
    fn maps_keys() {
        assert_eq!(Key::Space.command(), Some(Command::Pause));
        assert_eq!(Key::PageDown.command(), Some(Command::Seek(-60 * HNS)));
        assert_eq!(Key::Char('M').command(), Some(Command::Mute));
        assert_eq!(Key::Char('7').command(), Some(Command::Tenth(7)));
        assert_eq!(Key::Char('+').command(), Some(Command::Speed(1)));
        assert_eq!(Key::Char(',').command(), Some(Command::Step(false)));
        assert_eq!(Key::Char('x').command(), None);
    }

    #[cfg(not(windows))]
    #[test]
    fn reads_code_pages() {
        assert_eq!(code_page_text(b"caf\xe9 \x80"), "café €");
    }
}
