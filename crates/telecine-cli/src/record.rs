//! `telecine record`: the screen and its sound to a file, a stream or both.

use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use telecine::{AudioInput, AudioSource, Recorder, VideoCodec};

use crate::convert::{AudioArg, CodecArg, EncoderArg, PresetArg};
use crate::{container_for, parse_size, parse_time, Result};

#[derive(clap::Args)]
pub struct Args {
    /// The file to write: .mp4, .mov, .mkv, .webm or .ts.
    output: PathBuf,
    /// Stops after this long; otherwise Enter stops.
    #[arg(long, short = 't', value_parser = parse_time)]
    duration: Option<Duration>,
    /// Waits this long before starting.
    #[arg(long, value_parser = parse_time)]
    delay: Option<Duration>,
    /// Video codec.
    #[arg(long, value_enum, default_value = "h264")]
    codec: CodecArg,
    /// Frames per second.
    #[arg(long, default_value_t = 60)]
    fps: u32,
    /// Bitrate in kbit/s: constant, or the average with --max-bitrate.
    #[arg(long, default_value_t = 20_000)]
    bitrate: u32,
    /// Ceiling in kbit/s: makes the bitrate variable.
    #[arg(long)]
    max_bitrate: Option<u32>,
    /// Constant quality from 1 (smallest) to 100 (best) instead of a bitrate.
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=100))]
    quality: Option<u8>,
    /// Encoder: the GPU's, or x264, x265 or SVT-AV1 on the CPU when built in.
    #[arg(long, value_enum, default_value = "gpu")]
    encoder: EncoderArg,
    /// Preset of the CPU encoders.
    #[arg(long, value_enum, default_value = "veryfast")]
    preset: PresetArg,
    /// Scales the picture to WxH.
    #[arg(long, value_parser = parse_size)]
    size: Option<(u32, u32)>,
    /// Scales the picture down to this height at most.
    #[arg(long)]
    max_height: Option<u32>,
    /// Writes a regular MP4 or MOV, rewritten at the end, instead of a
    /// fragmented one that plays up to a crash.
    #[arg(long)]
    regular: bool,
    /// Leaves the mouse pointer out.
    #[arg(long)]
    no_cursor: bool,
    /// Streams to an rtmp:// or rtmps:// address too.
    #[arg(long)]
    stream: Option<String>,
    /// Keeps the last this many seconds in memory: type s and Enter to save
    /// them next to the output.
    #[arg(long)]
    replay: Option<u32>,
    /// Audio codec.
    #[arg(long, value_enum, default_value = "aac")]
    audio: AudioArg,
    /// Audio bitrate in kbit/s.
    #[arg(long, default_value_t = 192)]
    audio_bitrate: u32,
    /// Records the first visible window whose title holds this text.
    #[cfg(windows)]
    #[arg(long)]
    window: Option<String>,
    /// Keeps the window's title bar and borders.
    #[arg(long)]
    full_window: bool,
    /// Moves the sound this many milliseconds earlier (later when negative),
    /// for output devices that hand it over late.
    #[arg(long, default_value_t = 0, allow_hyphen_values = true)]
    audio_offset: i32,
    /// Audio tracks, comma separated: system, mic, app (the program) and
    /// others (all but it), mic:ID and out:ID for a microphone or playback
    /// device from `telecine audio-devices`, or none. `name+0.5` also mixes
    /// the source into a first "Mix" track at that level, `name*0.5` only
    /// into it.
    #[arg(long, default_value = "system")]
    tracks: String,
    /// Takes background noise out of the microphone.
    #[arg(long)]
    denoise: bool,
    /// The program the app and others tracks follow, by its process id.
    #[cfg(not(windows))]
    #[arg(long)]
    pid: Option<u32>,
    /// Records this monitor, by its place in the list.
    #[cfg(not(windows))]
    #[arg(long)]
    monitor: Option<u32>,
    /// Records this window, by its id.
    #[cfg(not(windows))]
    #[arg(long)]
    window_id: Option<u32>,
    /// Lets you pick a monitor or a window in the desktop's screen sharing
    /// dialog, which works under Wayland. A Wayland session picks a monitor
    /// this way by default.
    #[cfg(target_os = "linux")]
    #[arg(long, value_parser = ["monitor", "window"])]
    pick: Option<String>,
    /// Picks what an earlier dialog chose without asking: the token the
    /// recording printed then.
    #[cfg(target_os = "linux")]
    #[arg(long)]
    portal_token: Option<String>,
}

/// What a line typed while recording asks for.
enum Command {
    Stop,
    Pause,
    Save,
    /// Mutes or unmutes an audio track, counted from 1.
    Mute(usize),
}

fn commands() -> mpsc::Receiver<Command> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            let line = line.trim();
            let command = match line {
                "p" => Command::Pause,
                "s" => Command::Save,
                "m" => Command::Mute(1),
                _ if line.starts_with('m') && line[1..].trim().parse::<usize>().is_ok() => {
                    Command::Mute(line[1..].trim().parse().unwrap_or(1))
                }
                _ => Command::Stop,
            };
            if tx.send(command).is_err() {
                break;
            }
        }
    });
    rx
}

/// `name-replay-N.ext` next to `path`.
fn replay_path(path: &Path, n: u32) -> PathBuf {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("record");
    let extension = path.extension().and_then(|s| s.to_str()).unwrap_or("mp4");
    path.with_file_name(format!("{stem}-replay-{n}.{extension}"))
}

/// Runs the recording until it is told to stop or its time is up.
fn drive(recorder: &Recorder, args: &Args) -> Result<()> {
    let rx = commands();
    eprintln!(
        "Enter stops, p and Enter pauses or resumes{}, m N and Enter mutes or unmutes audio track N",
        if args.replay.is_some() { ", s and Enter saves the replay" } else { "" }
    );
    let began = Instant::now();
    let mut saved = 0;
    let mut input = true;
    loop {
        let left = args.duration.map(|d| d.saturating_sub(began.elapsed()));
        if left == Some(Duration::ZERO) {
            break;
        }
        let wait = left.unwrap_or(Duration::MAX).min(Duration::from_secs(1));
        let next = if input { rx.recv_timeout(wait) } else { std::thread::sleep(wait); Err(mpsc::RecvTimeoutError::Timeout) };
        match next {
            Ok(Command::Stop) => break,
            Ok(Command::Pause) => {
                let paused = !recorder.is_paused();
                recorder.set_paused(paused);
                eprintln!("{}", if paused { "paused" } else { "recording" });
            }
            Ok(Command::Save) => {
                saved += 1;
                let path = replay_path(&args.output, saved);
                match recorder.save_replay(&path, None) {
                    Ok(length) => eprintln!("saved {:.1} s to {}", length.as_secs_f64(), path.display()),
                    Err(e) => eprintln!("saving the replay: {e}"),
                }
            }
            Ok(Command::Mute(n)) => {
                let input = n.saturating_sub(1);
                match recorder.is_muted(input).and_then(|muted| recorder.set_muted(input, !muted).map(|_| !muted)) {
                    Ok(muted) => eprintln!("audio track {n} {}", if muted { "muted" } else { "on" }),
                    Err(e) => eprintln!("{e}"),
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                eprint!(
                    "\r{} {} frames, {:.1} MB ",
                    crate::clock(began.elapsed().as_nanos() as i64 / 100),
                    recorder.frames_encoded(),
                    recorder.bytes_written() as f64 / 1e6
                );
            }
            // No input to stop it: the time given does, or the end of input.
            Err(mpsc::RecvTimeoutError::Disconnected) if args.duration.is_none() => break,
            Err(mpsc::RecvTimeoutError::Disconnected) => input = false,
        }
    }
    eprintln!();
    Ok(())
}

fn codec(args: &Args) -> VideoCodec {
    match args.encoder {
        EncoderArg::X264 => VideoCodec::H264,
        EncoderArg::X265 => VideoCodec::Hevc,
        EncoderArg::Svt => VideoCodec::Av1,
        EncoderArg::Gpu => args.codec.into(),
    }
}

/// The sound sources `--tracks` names; `pid` is the program app and others
/// follow.
fn audio_inputs(args: &Args, pid: Option<u32>) -> Result<Vec<AudioInput>> {
    let mut audio = Vec::new();
    for part in args.tracks.split(',').map(str::trim).filter(|t| !t.is_empty() && *t != "none") {
        let (name, mix) = match part.find(['+', '*']) {
            Some(at) => (&part[..at], Some((&part[at..at + 1], part[at + 1..].parse().unwrap_or(1.0)))),
            None => (part, None),
        };
        let need_pid = || pid.ok_or(if cfg!(windows) { "the app and others tracks need --window" } else { "the app and others tracks need --pid" });
        let (kind, id) = name.split_once(':').map_or((name, None), |(kind, id)| (kind, Some(id.to_string())));
        let input = match (kind, id) {
            ("system", None) => AudioInput::new(AudioSource::System, "System Audio"),
            ("mic", id) => AudioInput::new(AudioSource::Microphone(id), "Microphone"),
            ("out", Some(id)) => AudioInput::new(AudioSource::Playback(id), "Playback"),
            ("app", None) => AudioInput::new(AudioSource::Process(need_pid()?), "Application"),
            ("others", None) => AudioInput::new(AudioSource::SystemExcept(need_pid()?), "Other Apps"),
            _ => return Err(format!("unknown audio track {name}").into()),
        };
        let input = input.offset_ms(args.audio_offset).noise_suppression(args.denoise && kind == "mic");
        audio.push(match mix {
            Some(("+", weight)) => input.mixed(weight),
            Some((_, weight)) => input.mix_only(weight),
            None => input,
        });
    }
    Ok(audio)
}

/// `telecine audio-devices`: the playback devices and microphones.
pub fn devices() -> Result<()> {
    for device in telecine::audio_devices()? {
        let kind = if device.input { "mic" } else { "out" };
        let default = if device.default { " (default)" } else { "" };
        println!("{kind}:{}  {}{default}", device.id, device.name);
    }
    Ok(())
}

#[cfg(windows)]
pub fn run(args: Args) -> Result<()> {
    use telecine::{Encoder, Source};

    let container = container_for(&args.output, !args.regular).ok_or("the output must end in .mp4, .mov, .mkv, .webm or .ts")?;
    let (source, pid) = match &args.window {
        Some(title) => {
            let (hwnd, pid) = window::find(title).ok_or_else(|| format!("no visible window titled like {title}"))?;
            (Source::Window(hwnd), Some(pid))
        }
        None => (Source::PrimaryMonitor, None),
    };
    let audio = audio_inputs(&args, pid)?;
    let encoder = match args.encoder {
        EncoderArg::Gpu => Encoder::Hardware,
        #[cfg(feature = "x264")]
        EncoderArg::X264 => Encoder::X264(crate::convert::preset(args.preset)),
        #[cfg(feature = "x265")]
        EncoderArg::X265 => Encoder::X265(crate::convert::preset(args.preset)),
        #[cfg(feature = "svt-av1")]
        EncoderArg::Svt => Encoder::SvtAv1(crate::convert::preset(args.preset)),
        #[allow(unreachable_patterns)]
        _ => return Err("this build has no such encoder: build with the x264, x265 or svt-av1 feature".into()),
    };
    let mut builder = Recorder::builder(&args.output)
        .container(container)
        .source(source)
        .codec(codec(&args))
        .fps(args.fps)
        .rate_control(crate::convert::rate(args.bitrate, args.max_bitrate, args.quality))
        .encoder(encoder)
        .cursor(!args.no_cursor)
        .client_area(!args.full_window)
        .audio_tracks(audio)
        .audio_codec(args.audio.into())
        .audio_bitrate_kbps(args.audio_bitrate);
    if let Some((w, h)) = args.size {
        builder = builder.size(w, h);
    }
    if let Some(height) = args.max_height {
        builder = builder.max_height(height);
    }
    if let Some(url) = &args.stream {
        builder = builder.stream(url);
    }
    if let Some(seconds) = args.replay {
        builder = builder.replay_buffer(seconds);
    }
    if let Some(delay) = args.delay {
        std::thread::sleep(delay);
    }
    let recorder = builder.start()?;
    let info = recorder.info();
    eprintln!("recording {}x{} with {} on {} to {}", info.width, info.height, info.encoder, info.adapter, args.output.display());
    drive(&recorder, &args)?;
    let stats = recorder.stop()?;
    eprintln!(
        "wrote {}: {:.1} s, {} frames ({} dropped), {:.1} MB",
        args.output.display(),
        stats.duration.as_secs_f64(),
        stats.frames_encoded,
        stats.frames_dropped,
        stats.bytes as f64 / 1e6
    );
    Ok(())
}

#[cfg(not(windows))]
pub fn run(args: Args) -> Result<()> {
    use telecine::Source;

    let container = container_for(&args.output, !args.regular).ok_or("the output must end in .mp4, .mov, .mkv, .webm or .ts")?;
    let source = match (args.window_id, args.monitor) {
        (Some(id), _) => Source::Window(id),
        (None, Some(n)) => Source::Monitor(n),
        (None, None) => Source::PrimaryMonitor,
    };
    #[cfg(target_os = "linux")]
    let source = match args.pick.as_deref() {
        Some("window") => Source::PickWindow,
        Some(_) => Source::PickMonitor,
        None => source,
    };
    let _ = &args.preset;
    let mut builder = Recorder::builder(&args.output)
        .container(container)
        .source(source)
        .codec(codec(&args))
        .fps(args.fps)
        .rate_control(crate::convert::rate(args.bitrate, args.max_bitrate, args.quality))
        .cursor(!args.no_cursor)
        .client_area(!args.full_window)
        .audio_tracks(audio_inputs(&args, args.pid)?)
        .audio_codec(args.audio.into())
        .audio_bitrate_kbps(args.audio_bitrate);
    #[cfg(all(target_os = "linux", any(feature = "x264", feature = "x265", feature = "svt-av1")))]
    {
        builder = builder.preset(crate::convert::preset(args.preset));
    }
    #[cfg(target_os = "linux")]
    {
        builder = builder.gpu_encoding(matches!(args.encoder, EncoderArg::Gpu));
    }
    if let Some((w, h)) = args.size {
        builder = builder.size(w, h);
    }
    if let Some(height) = args.max_height {
        builder = builder.max_height(height);
    }
    if let Some(url) = &args.stream {
        builder = builder.stream(url);
    }
    if let Some(seconds) = args.replay {
        builder = builder.replay_buffer(seconds);
    }
    #[cfg(target_os = "linux")]
    if let Some(token) = &args.portal_token {
        builder = builder.portal_token(token);
    }
    if let Some(delay) = args.delay {
        std::thread::sleep(delay);
    }
    let recorder = builder.start()?;
    let info = recorder.info();
    eprintln!("recording {}x{} with {} to {}", info.width, info.height, info.encoder, args.output.display());
    #[cfg(target_os = "linux")]
    if let Some(token) = &info.portal_token {
        eprintln!("--portal-token {token} picks the same source next time");
    }
    drive(&recorder, &args)?;
    let stats = recorder.stop()?;
    eprintln!(
        "wrote {}: {:.1} s, {} frames ({} dropped), {:.1} MB",
        args.output.display(),
        stats.duration.as_secs_f64(),
        stats.frames_encoded,
        stats.frames_dropped,
        stats.bytes as f64 / 1e6
    );
    Ok(())
}

#[cfg(windows)]
mod window {
    use windows::Win32::Foundation::{HWND, LPARAM};
    use windows::Win32::UI::WindowsAndMessaging::{EnumWindows, GetWindowTextW, GetWindowThreadProcessId, IsWindowVisible};
    use windows_core::BOOL;

    struct Search {
        needle: String,
        found: Option<(isize, u32)>,
    }

    unsafe extern "system" fn visit(hwnd: HWND, data: LPARAM) -> BOOL {
        // SAFETY: `data` is the `Search` that `find` passed, alive for the call.
        let search = unsafe { &mut *(data.0 as *mut Search) };
        let mut title = [0u16; 512];
        // SAFETY: Plain queries on a window handle the system gave.
        let (visible, length) = unsafe { (IsWindowVisible(hwnd).as_bool(), GetWindowTextW(hwnd, &mut title)) };
        let title = String::from_utf16_lossy(&title[..length.max(0) as usize]).to_lowercase();
        if visible && !title.is_empty() && title.contains(&search.needle) {
            let mut pid = 0;
            // SAFETY: As above.
            unsafe { GetWindowThreadProcessId(hwnd, Some(&mut pid)) };
            search.found = Some((hwnd.0 as isize, pid));
            return false.into();
        }
        true.into()
    }

    /// The first visible top-level window whose title holds `text`, and its process.
    pub fn find(text: &str) -> Option<(isize, u32)> {
        let mut search = Search { needle: text.to_lowercase(), found: None };
        // SAFETY: The callback only uses `search` during the call.
        let _ = unsafe { EnumWindows(Some(visit), LPARAM(&mut search as *mut Search as isize)) };
        search.found
    }
}
