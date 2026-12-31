//! Records the primary monitor and prints what it cost.
//!
//! `cargo run --release --example record -- [seconds] [h264|hevc|av1] [fps] [kbps] [output]`
//! Options: `--window <process name>` records that process's main window,
//! `--delay <seconds>` waits before starting, `--tracks system,app,mic,others`
//! picks the audio tracks (`app` is the window's process, `others` everything but it;
//! `system+` also mixes it into a first "Mix" track, `mic*0.5` puts it only in the mix,
//! at half level),
//! `--size WxH` scales the output, `--full-window` keeps the title bar and borders, `--rc cbr|vbr|q<1-100>|qp<0-51>`
//! picks the rate control (vbr peaks at 1.5x the bitrate). `--replay <seconds>` keeps
//! a replay buffer instead: halfway it starts `<output>.file.mp4`, at the end it saves
//! the buffer (or its last `--clip <seconds>`) to `<output>` and stops the file.
//! `--replay-dir <dir>` keeps that buffer on disk and, after stopping, also saves it
//! from the segments to `<output>.segments.mp4`. `--recover <dir> [output]` only
//! saves what a recorder left in `<dir>`, such as after a crash. `--stream <url>`
//! also streams to an RTMP server, `--stream-tracks 0,1` with those audio tracks.
//! `--container mp4|fmp4|mov|fmov|mkv` picks the file format (fragmented MP4 by default),
//! `--audio aac|opus|mp3|flac` the audio codec. `--x264`, `--x265` or `--svt <preset>`
//! encodes on the CPU. `--tuning p6,la8,taq,saq8` sets the NVENC preset, lookahead
//! frames, temporal AQ and spatial AQ strength.

use std::time::{Duration, Instant};

use telecine::{AudioCodec, AudioInput, AudioSource, Container, Encoder, RateControl, Recorder, RecorderBuilder, Source, Tuning, VideoCodec, Preset};
use windows::Win32::Foundation::{HWND, LPARAM};
use windows::Win32::UI::WindowsAndMessaging::{EnumWindows, GetWindowThreadProcessId, IsWindowVisible};
use windows::core::BOOL;
use windows::Win32::Foundation::FILETIME;
use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};

fn cpu_time() -> Duration {
    let (mut created, mut exited, mut kernel, mut user) =
        (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
    unsafe {
        let _ = GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user);
    }
    let ticks = |t: FILETIME| ((t.dwHighDateTime as u64) << 32) | t.dwLowDateTime as u64;
    Duration::from_nanos((ticks(kernel) + ticks(user)) * 100)
}

/// The first visible top-level window of the first process named `name`, and that process.
fn find_window(name: &str) -> Option<(isize, u32)> {
    let output = std::process::Command::new("tasklist")
        .args(["/FI", &format!("IMAGENAME eq {name}.exe"), "/FO", "CSV", "/NH"])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    let pid: u32 = text.split(',').nth(1)?.trim_matches('"').parse().ok()?;
    struct Search {
        pid: u32,
        found: Vec<HWND>,
    }
    unsafe extern "system" fn visit(hwnd: HWND, data: LPARAM) -> BOOL {
        let search = unsafe { &mut *(data.0 as *mut Search) };
        let mut pid = 0;
        unsafe { GetWindowThreadProcessId(hwnd, Some(&mut pid)) };
        if pid == search.pid && unsafe { IsWindowVisible(hwnd) }.as_bool() {
            search.found.push(hwnd);
        }
        true.into()
    }
    let mut search = Search { pid, found: Vec::new() };
    unsafe {
        let _ = EnumWindows(Some(visit), LPARAM(&mut search as *mut Search as isize));
    }
    search.found.first().map(|hwnd| (hwnd.0 as isize, pid))
}

fn main() -> telecine::Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let mut take = |flag: &str| {
        let at = args.iter().position(|a| a == flag)?;
        let value = args.get(at + 1).cloned();
        args.drain(at..(at + 2).min(args.len()));
        value
    };
    let window = take("--window");
    let delay: u64 = take("--delay").and_then(|d| d.parse().ok()).unwrap_or(0);
    let size: Option<(u32, u32)> = take("--size").and_then(|s| {
        let (w, h) = s.split_once('x')?;
        Some((w.parse().ok()?, h.parse().ok()?))
    });
    let preset = |name: &str| match name {
        "ultrafast" => Preset::Ultrafast,
        "superfast" => Preset::Superfast,
        "faster" => Preset::Faster,
        "fast" => Preset::Fast,
        "medium" => Preset::Medium,
        "slow" => Preset::Slow,
        _ => Preset::Veryfast,
    };
    let encoder = match (take("--x264"), take("--x265"), take("--svt")) {
        (Some(name), _, _) => Encoder::X264(preset(&name)),
        (_, Some(name), _) => Encoder::X265(preset(&name)),
        (_, _, Some(name)) => Encoder::SvtAv1(preset(&name)),
        _ => Encoder::Hardware,
    };
    let replay: Option<u32> = take("--replay").and_then(|s| s.parse().ok());
    let replay_dir = take("--replay-dir");
    let stream = take("--stream");
    let stream_tracks: Option<Vec<usize>> =
        take("--stream-tracks").map(|s| s.split(',').filter_map(|t| t.parse().ok()).collect());
    let clip: Option<u32> = take("--clip").and_then(|s| s.parse().ok());
    let container = match take("--container").as_deref() {
        Some("mp4") => Container::Mp4,
        Some("mov") => Container::Mov,
        Some("fmov") => Container::MovFragmented,
        Some("mkv") => Container::Mkv,
        _ => Container::Mp4Fragmented,
    };
    let audio_codec = match take("--audio").as_deref() {
        Some("opus") => AudioCodec::Opus,
        Some("mp3") => AudioCodec::Mp3,
        Some("flac") => AudioCodec::Flac,
        _ => AudioCodec::Aac,
    };
    if let Some(dir) = take("--recover") {
        let path = args.first().cloned().unwrap_or_else(|| "recovered.mp4".into());
        let saved = telecine::save_replay_segments(&dir, &path, clip, container)?;
        println!("saved {saved:?} to {path}");
        return Ok(());
    }
    let mut tuning = Tuning::default();
    for part in take("--tuning").unwrap_or_default().split(',') {
        let number = |prefix: &str| part.strip_prefix(prefix).and_then(|n| n.parse().ok());
        match part {
            "taq" => tuning.temporal_aq = true,
            _ if part.starts_with("saq") => tuning.spatial_aq = number("saq").unwrap_or(8),
            _ if part.starts_with("la") => tuning.lookahead = number("la").unwrap_or(8),
            _ if part.starts_with('p') => tuning.preset = number("p").unwrap_or(4),
            _ => {}
        }
    }
    let rc = take("--rc").unwrap_or_else(|| "cbr".into());
    let tracks = take("--tracks").unwrap_or_else(|| "system".into());
    let full_window = match args.iter().position(|a| a == "--full-window") {
        Some(at) => {
            args.remove(at);
            true
        }
        None => false,
    };
    let (source, pid) = match &window {
        Some(name) => match find_window(name) {
            Some((hwnd, pid)) => (Source::Window(hwnd), Some(pid)),
            None => {
                eprintln!("no window for {name}");
                std::process::exit(1);
            }
        },
        None => (Source::PrimaryMonitor, None),
    };
    let need_pid = || {
        pid.unwrap_or_else(|| {
            eprintln!("app and others tracks need --window");
            std::process::exit(1);
        })
    };
    let audio: Vec<AudioInput> = tracks
        .split(',')
        .filter(|t| !t.is_empty() && *t != "none")
        .map(|t| match t.find(['+', '*']) {
            Some(at) => (&t[..at], Some((&t[at..at + 1], t[at + 1..].parse().unwrap_or(1.0)))),
            None => (t, None),
        })
        .map(|(t, mix)| {
            let input = match t {
                "system" => AudioInput::new(AudioSource::System, "System Audio"),
                "app" => AudioInput::new(AudioSource::Process(need_pid()), "Game"),
                "others" => AudioInput::new(AudioSource::SystemExcept(need_pid()), "Other Apps"),
                "mic" => AudioInput::new(AudioSource::Microphone(None), "Microphone"),
                other => {
                    eprintln!("unknown track {other}");
                    std::process::exit(1);
                }
            };
            match mix {
                Some(("+", weight)) => input.mixed(weight),
                Some((_, weight)) => input.mix_only(weight),
                None => input,
            }
        })
        .collect();
    std::thread::sleep(Duration::from_secs(delay));
    let secs: u64 = args.first().and_then(|a| a.parse().ok()).unwrap_or(10);
    let codec = match args.get(1).map(String::as_str) {
        Some("hevc") => VideoCodec::Hevc,
        Some("av1") => VideoCodec::Av1,
        _ => VideoCodec::H264,
    };
    let fps: u32 = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(60);
    let kbps: u32 = args.get(3).and_then(|a| a.parse().ok()).unwrap_or(20_000);
    let path = args.get(4).cloned().unwrap_or_else(|| "record.mp4".into());
    let rate = match rc.as_str() {
        "vbr" => RateControl::Vbr { kbps, max_kbps: kbps * 3 / 2 },
        q if q.starts_with("qp") => RateControl::ConstantQp(q[2..].parse().unwrap_or(23)),
        q if q.starts_with('q') => RateControl::Quality(q[1..].parse().unwrap_or(70)),
        _ => RateControl::Cbr { kbps },
    };

    let mut builder = match replay {
        Some(secs) => RecorderBuilder::replay_only(secs),
        None => Recorder::builder(&path),
    };
    if let Some((w, h)) = size {
        builder = builder.size(w, h);
    }
    if let Some(dir) = &replay_dir {
        builder = builder.replay_on_disk(dir);
    }
    builder = builder.container(container).audio_codec(audio_codec);
    if let Some(url) = &stream {
        builder = builder.stream(url);
    }
    if let Some(tracks) = stream_tracks {
        builder = builder.stream_tracks(tracks);
    }
    let recorder = builder
        .source(source)
        .codec(codec)
        .fps(fps)
        .rate_control(rate)
        .encoder(encoder)
        .tuning(tuning)
        .client_area(!full_window)
        .audio_tracks(audio)
        .start()?;
    let info = recorder.info().clone();
    println!(
        "recording {}x{} {codec:?} {fps} fps {rate:?} on {} ({}), GPU priority {:?}",
        info.width, info.height, info.adapter, info.encoder, info.gpu_priority
    );

    let (wall, cpu) = (Instant::now(), cpu_time());
    if replay.is_some() {
        let file = format!("{path}.file.mp4");
        std::thread::sleep(Duration::from_secs(secs / 2));
        recorder.start_file(&file)?;
        std::thread::sleep(Duration::from_secs(secs - secs / 2));
        println!("replay buffer holds {:.1} MB", recorder.replay_bytes() as f64 / 1e6);
        let began = Instant::now();
        let saved = recorder.save_replay(&path, clip)?;
        println!("saved {saved:?} of replay in {:?}", began.elapsed());
        let size = recorder.stop_file()?;
        println!("stopped {file}: {:.1} MB", size as f64 / 1e6);
    } else {
        std::thread::sleep(Duration::from_secs(secs));
    }
    let stats = recorder.stop()?;
    let (wall, cpu) = (wall.elapsed(), cpu_time() - cpu);
    if let Some(dir) = &replay_dir {
        let began = Instant::now();
        let saved = telecine::save_replay_segments(dir, format!("{path}.segments.mp4"), None, container)?;
        println!("saved {saved:?} from the segments in {:?}", began.elapsed());
    }

    let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as f64;
    let share = cpu.as_secs_f64() / wall.as_secs_f64();
    println!("{stats:#?}");
    println!(
        "cpu: {:.1}% of one core, {:.2}% of the machine; {:.1} Mbit/s; wrote {path}",
        share * 100.,
        share * 100. / cores,
        stats.bytes as f64 * 8. / stats.duration.as_secs_f64().max(0.001) / 1e6,
    );
    Ok(())
}
