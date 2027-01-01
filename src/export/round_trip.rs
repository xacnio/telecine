//! Exports of a small file, read back: frame counts, lengths, channels,
//! fades, mirroring and the audio tracks' timing.
//!
//! `testdata/two_tracks.mp4`: 2 s of a 128 x 72 test picture at 30 fps,
//! H.264 without B-frames, a keyframe a second; AAC track "Tone", 440 Hz at
//! half scale, and track "Late", 880 Hz from 1 s on. The exports are VP9 and
//! FLAC, which every system encodes on the CPU, and lossless sound.

use std::path::{Path, PathBuf};
use std::time::Duration;

use super::{Export, ExportStats, Flip};
use crate::codec::{AudioCodec, VideoCodec};
use crate::demuxer::open_demuxer;
use crate::video_reader::VideoReader;
use crate::{AudioDecoder, Decoder, FrameReader, TrackKind};

const SOURCE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/export/testdata/two_tracks.mp4");

/// A scratch file for one test.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        Self(std::env::temp_dir().join(format!("telecine-export-{}-{name}", std::process::id())))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Exports with VP9 and FLAC; None where the system can't (no GPU on
/// Windows, where the picture work needs one).
fn export(name: &str, job: impl FnOnce(Export) -> Export) -> Option<(Scratch, ExportStats)> {
    #[cfg(windows)]
    if crate::gpu::Gpu::new().is_err() {
        eprintln!("no GPU: leaving out {name}");
        return None;
    }
    let out = Scratch::new(name);
    let base = Export::new(SOURCE, &out.0)
        .codec(VideoCodec::Vp9)
        .rate(crate::RateControl::Quality(60))
        .audio_codec(AudioCodec::Flac);
    let stats = job(base).run(|_| true).unwrap_or_else(|e| panic!("{name}: {e}"));
    Some((out, stats))
}

/// Each frame's mean brightness (0 to 255) and the first frame's BGRA.
fn frames(path: &Path) -> (Vec<f64>, Vec<u8>, (u32, u32)) {
    let mut reader = VideoReader::open(path, Decoder::Cpu).unwrap();
    let mut readback = FrameReader::new();
    let (mut means, mut first, mut size) = (Vec::new(), Vec::new(), (0, 0));
    while let Some(frame) = reader.read().unwrap() {
        size = (frame.width, frame.height);
        let bgra = readback.bgra(&frame, frame.width, frame.height).unwrap();
        let sum: u64 = bgra.as_chunks::<4>().0.iter().map(|p| p[0] as u64 + p[1] as u64 + p[2] as u64).sum();
        means.push(sum as f64 / (bgra.len() / 4 * 3) as f64);
        if first.is_empty() {
            first = bgra.to_vec();
        }
    }
    (means, first, size)
}

/// Every audio track decoded: its title, rate, channels and samples.
fn sound(path: &Path) -> Vec<(u32, u16, Vec<f32>)> {
    let mut demuxer = open_demuxer(path).unwrap();
    let tracks: Vec<_> =
        demuxer.tracks().iter().filter(|t| matches!(t.kind, TrackKind::Audio { .. })).cloned().collect();
    let mut decoders: Vec<_> = tracks.iter().map(|t| AudioDecoder::for_track(t, None).unwrap()).collect();
    let mut samples = vec![Vec::new(); tracks.len()];
    let mut take = |decoders: &mut Vec<AudioDecoder>| {
        for (decoder, samples) in decoders.iter_mut().zip(&mut samples) {
            while let Some(frame) = decoder.receive() {
                samples.extend_from_slice(&frame.samples);
            }
        }
    };
    while let Some(packet) = demuxer.read().unwrap() {
        if let Some(i) = tracks.iter().position(|t| t.id == packet.track) {
            decoders[i].decode(&packet.data, packet.pts).unwrap();
        }
        take(&mut decoders);
    }
    decoders.iter_mut().for_each(|d| d.flush().unwrap());
    take(&mut decoders);
    decoders.iter().zip(samples).map(|(d, s)| (d.output_format().0, d.output_format().1, s)).collect()
}

/// The level of `hz` in the first channel of `samples` from `from` to `to`
/// seconds: 1 for a full scale sine.
fn level(samples: &[f32], (rate, channels): (u32, u16), hz: f64, (from, to): (f64, f64)) -> f64 {
    let pick = |s: f64| ((s * rate as f64) as usize).min(samples.len() / channels as usize);
    let (a, b) = (pick(from), pick(to));
    let (mut re, mut im) = (0.0, 0.0);
    for n in a..b {
        let x = samples[n * channels as usize] as f64;
        let phase = std::f64::consts::TAU * hz * n as f64 / rate as f64;
        (re, im) = (re + x * phase.cos(), im + x * phase.sin());
    }
    2.0 * (re * re + im * im).sqrt() / (b - a).max(1) as f64
}

#[test]
fn frame_rates_drop_and_repeat() {
    let Some((out, stats)) = export("fps.mkv", |e| e.frame_rate(60, 1)) else { return };
    assert_eq!((stats.frames, frames(&out.0).0.len()), (120, 120));
    let Some((out, stats)) = export("ntsc.mkv", |e| {
        e.frame_rate(30_000, 1001).range(Duration::from_millis(500)..Duration::from_millis(1500))
    }) else {
        return;
    };
    assert_eq!((stats.frames, frames(&out.0).0.len()), (30, 30));
}

#[test]
fn speed_retimes_picture_and_sound() {
    let Some((out, stats)) = export("fast.mkv", |e| e.speed(2.0)) else { return };
    assert_eq!(stats.frames, 30);
    assert_eq!(frames(&out.0).0.len(), 30);
    let tracks = sound(&out.0);
    let (rate, channels, samples) = &tracks[0];
    let seconds = samples.len() as f64 / *channels as f64 / *rate as f64;
    assert!((seconds - 1.0).abs() < 0.01, "{seconds} s");
    // The same pitch, and the late track half as late.
    assert!(level(samples, (*rate, *channels), 440.0, (0.1, 0.9)) > 0.45);
    let (rate, channels, late) = &tracks[1];
    assert!(level(late, (*rate, *channels), 880.0, (0.05, 0.45)) < 0.01);
    assert!(level(late, (*rate, *channels), 880.0, (0.55, 0.95)) > 0.45);
}

#[test]
fn fades_start_and_end_in_black_and_silence() {
    let fade = Duration::from_millis(500);
    let Some((out, _)) = export("fade.mkv", |e| e.fade_in(fade).fade_out(fade)) else { return };
    let (means, ..) = frames(&out.0);
    assert!(means[0] < 2.0 && means[59] < 2.0, "{} {}", means[0], means[59]);
    // Half way into the fade in, about half as bright as the middle.
    assert!((means[7] / means[30] - 0.47).abs() < 0.08, "{} {}", means[7], means[30]);
    let (rate, channels, samples) = &sound(&out.0)[0];
    let format = (*rate, *channels);
    assert!(level(samples, format, 440.0, (0.0, 0.05)) < 0.03);
    assert!(level(samples, format, 440.0, (1.95, 2.0)) < 0.03);
    assert!((level(samples, format, 440.0, (0.2, 0.3)) - 0.25).abs() < 0.03);
    assert!((level(samples, format, 440.0, (0.8, 1.2)) - 0.5).abs() < 0.02);
}

#[test]
fn mixes_down_and_resamples() {
    let Some((out, _)) = export("mono.mkv", |e| e.channels(1).sample_rate(44_100).volume_db(-6.0)) else { return };
    for (rate, channels, samples) in sound(&out.0) {
        assert_eq!((rate, channels), (44_100, 1));
        assert!((samples.len() as f64 / 44_100.0 - 2.0).abs() < 0.01);
    }
    let (rate, channels, samples) = &sound(&out.0)[0];
    assert!((level(samples, (*rate, *channels), 440.0, (0.5, 1.5)) - 0.25).abs() < 0.01);
}

#[test]
fn mixes_tracks_in_their_places() {
    let Some((out, _)) = export("mix.mkv", |e| e.mix_audio()) else { return };
    let tracks = sound(&out.0);
    assert_eq!(tracks.len(), 1);
    let (rate, channels, samples) = &tracks[0];
    let format = (*rate, *channels);
    assert!((level(samples, format, 440.0, (0.1, 0.9)) - 0.5).abs() < 0.02);
    assert!(level(samples, format, 880.0, (0.1, 0.9)) < 0.01);
    assert!((level(samples, format, 880.0, (1.1, 1.9)) - 0.5).abs() < 0.02);
}

#[test]
fn adds_and_replaces_sound() {
    // The file's own first track again, half a second in.
    let Some((out, _)) = export("add.mkv", |e| e.add_audio(SOURCE).audio_offset(0.5)) else { return };
    let tracks = sound(&out.0);
    assert_eq!(tracks.len(), 3);
    let (rate, channels, added) = &tracks[2];
    let format = (*rate, *channels);
    assert!(level(added, format, 440.0, (0.0, 0.45)) < 0.01);
    assert!((level(added, format, 440.0, (0.6, 1.9)) - 0.5).abs() < 0.02);
    let Some((out, _)) = export("replace.mkv", |e| e.replace_audio(SOURCE).audio_offset(-1.5)) else { return };
    let tracks = sound(&out.0);
    assert_eq!(tracks.len(), 1);
    let (rate, channels, replaced) = &tracks[0];
    // Half a second of the added file, then nothing.
    let seconds = replaced.len() as f64 / *channels as f64 / *rate as f64;
    assert!((seconds - 0.5).abs() < 0.03, "{seconds} s");
}

#[test]
fn leaves_out_audio_or_video_and_picks_tracks() {
    let Some((out, stats)) = export("alone.mkv", |e| e.no_video().metadata("title", "Sound")) else { return };
    assert_eq!(stats.frames, 0);
    let demuxer = open_demuxer(&out.0).unwrap();
    assert!(demuxer.tracks().iter().all(|t| matches!(t.kind, TrackKind::Audio { .. })));
    assert_eq!(demuxer.tracks().len(), 2);
    assert!(demuxer.metadata().iter().any(|(k, v)| k == "title" && v == "Sound"));
    let Some((out, _)) = export("silent.mkv", |e| e.no_audio()) else { return };
    assert!(open_demuxer(&out.0).unwrap().tracks().iter().all(|t| matches!(t.kind, TrackKind::Video { .. })));
    let Some((out, _)) = export("second.mkv", |e| e.audio_tracks([1])) else { return };
    let tracks = sound(&out.0);
    assert_eq!(tracks.len(), 1);
    let (rate, channels, samples) = &tracks[0];
    assert!(level(samples, (*rate, *channels), 880.0, (1.1, 1.9)) > 0.45);
}

#[test]
fn flips_before_turning() {
    let Some((plain, _)) = export("plain.mkv", |e| e) else { return };
    let Some((flipped, _)) = export("flip.mkv", |e| e.flip(Flip::Horizontal).flip(Flip::Vertical)) else { return };
    let Some((turned, _)) = export("turn.mkv", |e| e.rotate(super::Rotation::HalfTurn)) else { return };
    let ((_, a, size), (_, b, _), (_, c, _)) = (frames(&plain.0), frames(&flipped.0), frames(&turned.0));
    // Both ways is a half turn: the same picture, the plain one backwards.
    let differ = |x: &[u8], y: &[u8]| x.iter().zip(y).map(|(p, q)| p.abs_diff(*q) as f64).sum::<f64>() / x.len() as f64;
    let backwards: Vec<u8> = a.as_chunks::<4>().0.iter().rev().flatten().copied().collect();
    assert_eq!(size, (128, 72));
    assert!(differ(&b, &c) < 3.0, "{}", differ(&b, &c));
    assert!(differ(&b, &backwards) < 6.0, "{}", differ(&b, &backwards));
    assert!(differ(&b, &a) > 20.0, "{}", differ(&b, &a));
}

#[test]
fn keyframes_come_at_the_interval() {
    let Some((out, _)) = export("keys.mkv", |e| e.keyframe_interval(0.5)) else { return };
    let mut demuxer = open_demuxer(&out.0).unwrap();
    let mut keys = Vec::new();
    while let Some(packet) = demuxer.read().unwrap() {
        let video = demuxer.tracks().iter().any(|t| t.id == packet.track && matches!(t.kind, TrackKind::Video { .. }));
        if video && packet.keyframe {
            keys.push(packet.pts);
        }
    }
    assert_eq!(keys.len(), 4, "{keys:?}");
}

#[test]
fn trims_the_silence_at_the_ends() {
    // The late track is silent for its first second.
    let Some((out, stats)) = export("trim.mkv", |e| e.audio_tracks([1]).trim_silence(-50.0, Duration::from_millis(500)))
    else {
        return;
    };
    assert_eq!(stats.frames, 30);
    let (rate, channels, samples) = &sound(&out.0)[0];
    let seconds = samples.len() as f64 / *channels as f64 / *rate as f64;
    assert!((seconds - 1.0).abs() < 0.01, "{seconds} s");
    assert!(level(samples, (*rate, *channels), 880.0, (0.0, 0.1)) > 0.45);
}

#[test]
fn normalize_brings_the_peak_to_its_level() {
    let Some((out, _)) = export("normalize.mkv", |e| e.normalize(-3.0).audio_tracks([0])) else { return };
    let (_, _, samples) = &sound(&out.0)[0];
    let peak = samples.iter().fold(0f32, |m, s| m.max(s.abs()));
    assert!((peak - 10f32.powf(-3.0 / 20.0)).abs() < 2e-3, "{peak}");
}
