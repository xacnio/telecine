//! Exports of a small file, read back: frame counts, lengths, channels,
//! fades, mirroring, fitting, colours, playing backwards and looping, and
//! the audio tracks' timing.
//!
//! `testdata/two_tracks.mp4`: 2 s of a 128 x 72 test picture at 30 fps,
//! H.264 without B-frames, a keyframe a second; AAC track "Tone", 440 Hz at
//! half scale, and track "Late", 880 Hz from 1 s on. The exports are VP9 and
//! FLAC, which every system encodes on the CPU, and lossless sound.

use std::path::{Path, PathBuf};
use std::time::Duration;

use super::color::Color;
use super::{detect_crop, Export, ExportStats, FitMode, Flip};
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
    export_from(Path::new(SOURCE), name, job)
}

/// [`export`] of another source.
fn export_from(source: &Path, name: &str, job: impl FnOnce(Export) -> Export) -> Option<(Scratch, ExportStats)> {
    #[cfg(windows)]
    if crate::gpu::Gpu::new().is_err() {
        eprintln!("no GPU: leaving out {name}");
        return None;
    }
    let out = Scratch::new(name);
    let base = Export::new(source, &out.0)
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

/// Each frame's picture as tight NV12, and the size.
fn pictures(path: &Path) -> (Vec<Vec<u8>>, (u32, u32)) {
    let mut reader = VideoReader::open(path, Decoder::Cpu).unwrap();
    #[cfg(windows)]
    let mut readback = FrameReader::new();
    let (mut all, mut size) = (Vec::new(), (0, 0));
    while let Some(frame) = reader.read().unwrap() {
        size = (frame.width, frame.height);
        #[cfg(windows)]
        all.push(readback.nv12(&frame).unwrap());
        #[cfg(not(windows))]
        all.push(crate::video_decode::nv12(&frame).into_owned());
    }
    (all, size)
}

/// The mean difference of two pictures' samples.
fn differ(a: &[u8], b: &[u8]) -> f64 {
    a.iter().zip(b).map(|(p, q)| p.abs_diff(*q) as f64).sum::<f64>() / a.len().min(b.len()).max(1) as f64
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
            // Matroska tells where the sound ends only in its last block.
            let end = demuxer.tracks().iter().find(|t| t.id == packet.track).and_then(|t| t.audio_end);
            decoders[i].set_audio_end(end);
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

/// Encoded sound hides the encoder's padding at its end as it does its
/// priming: AAC, MP3 and Opus last as long as FLAC, in MP4 and Matroska.
#[test]
fn encoded_sound_keeps_its_length() {
    let Some((out, _)) = export("length.mkv", |e| e.no_video()) else { return };
    let (_, channels, samples) = &sound(&out.0)[0];
    let (lossless, channels) = (samples.len(), *channels as usize);
    let mut codecs = vec![AudioCodec::Aac, AudioCodec::Mp3];
    #[cfg(feature = "opus")]
    codecs.push(AudioCodec::Opus);
    for codec in codecs {
        for name in [format!("length-{codec:?}.mp4"), format!("length-{codec:?}.mkv")] {
            let Some((out, _)) = export(&name, |e| e.no_video().audio_codec(codec)) else { return };
            // A copied track keeps the one sample the decoded ones lose at the start.
            let length = sound(&out.0)[0].2.len();
            assert!(length.abs_diff(lossless) <= channels, "{name}: {length} against {lossless}");
        }
    }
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

#[test]
fn fits_into_a_size_with_bars_or_cut() {
    let fit = |mode| move |e: Export| e.fit(96, 128, mode);
    let Some((red, stats)) = export("pad_red.mkv", |e| fit(FitMode::Pad)(e).pad_color(255, 0, 0)) else { return };
    assert_eq!((stats.width, stats.height), (96, 128));
    let (red, size) = pictures(&red.0);
    assert_eq!(size, (96, 128));
    // 128 x 72 into 96 wide is 54 high, from row 36; red is Y 63, Cb 102, Cr 240.
    let picture = &red[0];
    let (luma, chroma) = picture.split_at(96 * 128);
    let bar = |rows: std::ops::Range<usize>| {
        let y = luma[rows.start * 96..rows.end * 96].iter().map(|&v| v as f64).sum::<f64>() / (rows.len() * 96) as f64;
        let c = &chroma[rows.start / 2 * 96..rows.end / 2 * 96];
        let cb = c.iter().step_by(2).map(|&v| v as f64).sum::<f64>() / (c.len() / 2) as f64;
        let cr = c.iter().skip(1).step_by(2).map(|&v| v as f64).sum::<f64>() / (c.len() / 2) as f64;
        (y, cb, cr)
    };
    for rows in [0..32, 94..128] {
        let (y, cb, cr) = bar(rows.clone());
        let red = (y - 63.0).abs() < 2.0 && (cb - 102.0).abs() < 2.0 && (cr - 240.0).abs() < 3.0;
        assert!(red, "{rows:?}: {y} {cb} {cr}");
    }
    // Black bars are found again, and cropped.
    let Some((black, _)) = export("pad_black.mkv", fit(FitMode::Pad)) else { return };
    let (x, y, w, h) = detect_crop(&black.0, None).unwrap();
    assert!(x == 0 && w == 96 && y.abs_diff(36) <= 2 && h.abs_diff(54) <= 4, "{x} {y} {w} {h}");
    let Some((cropped, stats)) = export_from(&black.0, "auto_crop.mkv", |e| e.auto_crop()) else { return };
    assert_eq!((stats.width, stats.height), (w, h));
    let (pictures_cropped, _) = pictures(&cropped.0);
    let dark = pictures_cropped[0][..(w * 2) as usize].iter().filter(|&&v| v < 24).count();
    assert!(dark < 8, "{dark} dark samples in the top rows");
    // Filling the size, nothing is black.
    let Some((cut, stats)) = export("cut.mkv", fit(FitMode::Crop)) else { return };
    assert_eq!((stats.width, stats.height), (96, 128));
    assert_eq!(detect_crop(&cut.0, None).unwrap(), (0, 0, 96, 128));
    // The middle of the source, stretched to the height.
    let turn = |e: Export| fit(FitMode::Crop)(e).rotate(super::Rotation::Clockwise);
    let Some((turned, stats)) = export("turn_cut.mkv", turn) else { return };
    assert_eq!((stats.width, stats.height), (96, 128));
    assert!(pictures(&turned.0).0.len() == 60);
}

#[test]
fn colours_change_as_the_sums_say() {
    let fine = crate::RateControl::Quality(95);
    let Some((plain, _)) = export("colour_plain.mkv", |e| e.rate(fine)) else { return };
    let (plain, _) = pictures(&plain.0);
    let luma = 128 * 72;
    // The mean luma, and the chroma's mean distance from grey.
    let measure = |picture: &[u8]| {
        let (y, c) = picture.split_at(luma);
        let y = y.iter().map(|&v| v as f64).sum::<f64>() / luma as f64;
        let c = c.iter().map(|&v| (v as f64 - 128.0).abs()).sum::<f64>() / c.len() as f64;
        (y, c)
    };
    let cases: [(&str, Color); 5] = [
        ("bright", Color { brightness: 0.2, ..Color::default() }),
        ("contrast", Color { contrast: 1.5, ..Color::default() }),
        ("grey", Color { saturation: 0.0, ..Color::default() }),
        ("gamma", Color { gamma: 2.0, ..Color::default() }),
        ("all", Color { brightness: -0.1, contrast: 0.8, saturation: 1.6, gamma: 0.7 }),
    ];
    for (name, color) in cases {
        let job = |e: Export| {
            let e = e.rate(fine).brightness(color.brightness).contrast(color.contrast);
            e.saturation(color.saturation).gamma(color.gamma)
        };
        let Some((out, _)) = export(&format!("colour_{name}.mkv"), job) else { return };
        let (changed, _) = pictures(&out.0);
        let tables = color.tables();
        for k in [0, 20, 45] {
            let mut expected = plain[k].clone();
            super::color::apply(&mut expected, luma, &tables);
            let ((y, c), (want_y, want_c)) = (measure(&changed[k]), measure(&expected));
            eprintln!("{name} frame {k}: luma {y:.2} (sums {want_y:.2}), chroma {c:.2} (sums {want_c:.2})");
            assert!((y - want_y).abs() < 0.6 && (c - want_c).abs() < 0.6, "{name} frame {k}");
        }
        if color.saturation == 0.0 {
            assert!(changed[0][luma..].iter().all(|&v| v.abs_diff(128) <= 2));
        }
    }
}

#[test]
fn plays_backwards() {
    let Some((forward, _)) = export("forward.mkv", |e| e) else { return };
    let Some((backward, stats)) = export("backward.mkv", |e| e.reverse()) else { return };
    // In pieces of seven frames, each decoded from the keyframe before it.
    let Some((pieces, _)) = export("pieces.mkv", |mut e| {
        e.reverse_budget = 128 * 72 * 3 / 2 * 7;
        e.reverse()
    }) else {
        return;
    };
    assert_eq!(stats.frames, 60);
    let (forward, _) = pictures(&forward.0);
    for path in [&backward.0, &pieces.0] {
        let (backward, _) = pictures(path);
        assert_eq!(backward.len(), 60);
        // Each frame is most like the forward one as far from the end.
        for (i, picture) in backward.iter().enumerate() {
            let nearest = (0..60).min_by(|&a, &b| {
                differ(picture, &forward[a]).total_cmp(&differ(picture, &forward[b]))
            });
            assert_eq!(nearest, Some(59 - i), "frame {i} of {}", path.display());
        }
    }
    // The late track's tone comes first.
    let (rate, channels, late) = &sound(&backward.0)[1];
    let format = (*rate, *channels);
    assert!((late.len() as f64 / *channels as f64 / *rate as f64 - 2.0).abs() < 0.01);
    assert!(level(late, format, 880.0, (0.1, 0.9)) > 0.45);
    assert!(level(late, format, 880.0, (1.1, 1.9)) < 0.01);
}

#[test]
fn loops_run_on() {
    let range = Duration::from_millis(500)..Duration::from_millis(1500);
    let Some((out, stats)) = export("loops.mkv", |e| e.range(range.clone()).loops(3)) else { return };
    assert_eq!((stats.frames, stats.duration), (90, Duration::from_secs(3)));
    let (pictures, _) = pictures(&out.0);
    assert_eq!(pictures.len(), 90);
    // Each round starts with the same frame.
    assert!(differ(&pictures[0], &pictures[30]) < 4.0 && differ(&pictures[0], &pictures[60]) < 4.0);
    assert!(differ(&pictures[0], &pictures[15]) > 10.0);
    let (rate, channels, late) = &sound(&out.0)[1];
    let format = (*rate, *channels);
    assert!((late.len() as f64 / *channels as f64 / *rate as f64 - 3.0).abs() < 0.01);
    for round in 0..3 {
        let at = round as f64;
        assert!(level(late, format, 880.0, (at + 0.05, at + 0.45)) < 0.01, "round {round}");
        assert!(level(late, format, 880.0, (at + 0.55, at + 0.95)) > 0.45, "round {round}");
    }
    // Backwards too.
    let Some((out, stats)) = export("loops_back.mkv", |e| e.range(range).loops(2).reverse()) else { return };
    assert_eq!(stats.frames, 60);
    let (rate, channels, late) = &sound(&out.0)[1];
    let format = (*rate, *channels);
    assert!(level(late, format, 880.0, (1.05, 1.45)) > 0.45);
    assert!(level(late, format, 880.0, (1.55, 1.95)) < 0.01);
}
