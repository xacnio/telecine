//! Reads and decodes every file in a folder with telecine and with FFmpeg and
//! reports where they part: packets, video frames, audio samples, seeking
//! and track changes.
//!
//! ```text
//! TC_COMPARE_DIR=<folder> [TC_FFMPEG_DIR=<bin>] cargo test --lib matches_ffmpeg -- --ignored --nocapture
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use super::{Demuxer, Packet, Track, TrackKind};
use crate::clock::HNS_PER_SEC;
use crate::{AudioDecoder, FrameReader, VideoDecoder};

fn tool(name: &str) -> PathBuf {
    let dir = std::env::var("TC_FFMPEG_DIR").unwrap_or_else(|_| "C:/ffmpeg-4.4-full_build/bin".into());
    Path::new(&dir).join(name)
}

fn output(name: &str, args: &[&str]) -> Vec<u8> {
    let out = Command::new(tool(name)).args(args).stderr(Stdio::null()).output().unwrap();
    out.stdout
}

/// The `key=value|...` lines of ffprobe's compact output.
fn compact(text: &[u8]) -> Vec<HashMap<String, String>> {
    String::from_utf8_lossy(text)
        .lines()
        .map(|line| {
            line.split('|').filter_map(|pair| pair.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect()
        })
        .collect()
}

struct FfStream {
    index: usize,
    kind: String,
    codec: String,
    /// Seconds per tick, as a fraction.
    time_base: (i64, i64),
}

struct FfPacket {
    pts: Option<i64>,
    dts: Option<i64>,
    size: usize,
    key: bool,
}

fn probe(path: &Path) -> (Vec<FfStream>, HashMap<usize, Vec<FfPacket>>) {
    let file = path.to_str().unwrap();
    let streams: Vec<FfStream> = compact(&output(
        "ffprobe",
        &["-v", "error", "-show_entries", "stream=index,codec_type,codec_name,time_base", "-of", "compact=p=0", file],
    ))
    .into_iter()
    .filter_map(|s| {
        let (num, den) = s.get("time_base")?.split_once('/')?;
        Some(FfStream {
            index: s.get("index")?.parse().ok()?,
            kind: s.get("codec_type")?.clone(),
            codec: s.get("codec_name")?.clone(),
            time_base: (num.parse().ok()?, den.parse().ok()?),
        })
    })
    .fold(Vec::new(), |mut all: Vec<FfStream>, s| {
        // Program sections list the streams again.
        if !all.iter().any(|a| a.index == s.index) {
            all.push(s);
        }
        all
    });
    let mut packets: HashMap<usize, Vec<FfPacket>> = HashMap::new();
    let lines = compact(&output(
        "ffprobe",
        &["-v", "error", "-show_entries", "packet=stream_index,pts,dts,size,flags", "-of", "compact=p=0", file],
    ));
    for p in lines {
        let Some(index) = p.get("stream_index").and_then(|v| v.parse::<usize>().ok()) else { continue };
        let Some(stream) = streams.iter().find(|s| s.index == index) else { continue };
        let (num, den) = stream.time_base;
        let time = |key: &str| {
            let ticks: i64 = p.get(key)?.parse().ok()?;
            Some((ticks as i128 * num as i128 * HNS_PER_SEC as i128 / den as i128) as i64)
        };
        packets.entry(index).or_default().push(FfPacket {
            pts: time("pts"),
            dts: time("dts"),
            size: p.get("size").and_then(|v| v.parse().ok()).unwrap_or(0),
            key: p.get("flags").is_some_and(|f| f.contains('K')),
        });
    }
    (streams, packets)
}

struct Read {
    tracks: Vec<Track>,
    packets: Vec<Packet>,
    /// Packet index and tracks version wherever the version changed.
    versions: Vec<(usize, u32)>,
}

fn read(path: &Path) -> Result<Read, String> {
    let file = std::io::BufReader::new(std::fs::File::open(path).map_err(|e| e.to_string())?);
    let mut demuxer = Demuxer::new(file).map_err(|e| e.to_string())?;
    let mut packets = Vec::new();
    let mut versions = vec![(0, demuxer.tracks_version())];
    while let Some(p) = demuxer.read().map_err(|e| e.to_string())? {
        if demuxer.tracks_version() != versions.last().unwrap().1 {
            versions.push((packets.len(), demuxer.tracks_version()));
        }
        packets.push(p);
    }
    Ok(Read { tracks: demuxer.tracks().to_vec(), packets, versions })
}

fn is_video(t: &Track) -> bool {
    matches!(t.kind, TrackKind::Video { .. })
}

/// Compares one track's packets with FFmpeg's; the problems found.
/// `loose_size`: FFmpeg keeps ADTS headers; `dts`: the container has decoding times.
fn compare_packets(name: &str, ours: &[&Packet], theirs: &[FfPacket], stream: &FfStream, (loose_size, dts): (bool, bool)) -> Vec<String> {
    let mut problems = Vec::new();
    if ours.len() != theirs.len() {
        problems.push(format!("{name}: {} packets, FFmpeg {}", ours.len(), theirs.len()));
    }
    let (num, den) = stream.time_base;
    let tolerance = (num as i128 * HNS_PER_SEC as i128 / den as i128) as i64 + 1;
    let (our_first, their_first) = (ours.first().map(|p| p.pts), theirs.iter().find_map(|p| p.pts));
    let (our_dts, their_dts) = (ours.first().map(|p| p.dts), theirs.iter().find_map(|p| p.dts));
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        // An ADTS header or a CRC is part of FFmpeg's packet, not ours.
        let size_ok = a.data.len() == b.size || loose_size && matches!(b.size.checked_sub(a.data.len()), Some(7 | 9));
        if !size_ok {
            problems.push(format!("{name}: packet {i} is {} bytes, FFmpeg {}", a.data.len(), b.size));
            break;
        }
        if a.keyframe != b.key && stream.kind == "video" {
            problems.push(format!("{name}: packet {i} keyframe {}, FFmpeg {}", a.keyframe, b.key));
            break;
        }
        if let (Some(t), Some(f0), Some(o0)) = (b.pts, their_first, our_first)
            && ((a.pts - o0) - (t - f0)).abs() > tolerance
        {
            problems.push(format!("{name}: packet {i} at {} ms, FFmpeg {} ms", (a.pts - o0) / 10_000, (t - f0) / 10_000));
            break;
        }
        if let (Some(t), Some(f0), Some(o0)) = (b.dts, their_dts, our_dts)
            && dts
            && ((a.dts - o0) - (t - f0)).abs() > tolerance
        {
            problems.push(format!("{name}: packet {i} decodes at {} ms, FFmpeg {} ms", (a.dts - o0) / 10_000, (t - f0) / 10_000));
            break;
        }
    }
    problems
}

/// Approximate luma of BGRA pixels.
fn luma(bgra: &[u8]) -> Vec<u8> {
    bgra.as_chunks::<4>().0.iter().map(|p| ((19 * p[0] as u32 + 183 * p[1] as u32 + 54 * p[2] as u32) >> 8) as u8).collect()
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let mse = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum::<f64>() / a.len().max(1) as f64;
    if mse == 0.0 { 99.0 } else { 10.0 * (255.0 * 255.0 / mse).log10() }
}

fn compare_video(path: &Path, track: &Track, packets: &[&Packet]) -> Vec<String> {
    let mut problems = Vec::new();
    let TrackKind::Video { codec, width, height } = track.kind else { return problems };
    let (w, h) = (160u32, ((160 * height.max(1) / width.max(1)).max(2) & !1).min(320));
    let device = crate::d3d11va::tests::device();
    let mut decoder = match VideoDecoder::new(&device, codec) {
        Ok(d) => d,
        Err(e) => return vec![format!("video: no decoder: {e}")],
    };
    if !track.config.is_empty()
        && let Err(e) = decoder.configure(&track.config)
    {
        return vec![format!("video: configure: {e}")];
    }
    let mut reader = FrameReader::new();
    let mut ours: Vec<(i64, Vec<u8>, (u32, u32))> = Vec::new();
    let mut take = |decoder: &mut VideoDecoder, ours: &mut Vec<(i64, Vec<u8>, (u32, u32))>| {
        while let Some(f) = decoder.receive() {
            match reader.bgra(&f, w, h) {
                Ok(pixels) => ours.push((f.time, luma(pixels), (f.width, f.height))),
                Err(e) => eprintln!("  read back: {e}"),
            }
        }
    };
    for p in packets {
        if let Err(e) = decoder.decode(&p.data, p.pts) {
            problems.push(format!("video: decode error at {} ms: {e}", p.pts / 10_000));
            break;
        }
        take(&mut decoder, &mut ours);
    }
    let _ = decoder.flush();
    take(&mut decoder, &mut ours);

    let size = format!("scale={w}:{h}:flags=area");
    let raw = output(
        "ffmpeg",
        &["-v", "error", "-i", path.to_str().unwrap(), "-map", "0:v:0", "-vsync", "0", "-vf", &size, "-pix_fmt", "bgra", "-f", "rawvideo", "-"],
    );
    let theirs: Vec<Vec<u8>> = raw.chunks_exact((w * h * 4) as usize).map(luma).collect();

    // Pictures in FFmpeg's order: the stream's own times need not rise
    // where two streams were joined.
    let times: Vec<i64> = String::from_utf8_lossy(&output(
        "ffprobe",
        &["-v", "error", "-select_streams", "v:0", "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", path.to_str().unwrap()],
    ))
    .lines()
    .filter_map(|l| l.trim().trim_end_matches(',').parse::<f64>().ok())
    .map(|t| (t * HNS_PER_SEC as f64).round() as i64)
    .collect();
    if let (Some(o0), Some(t0)) = (ours.first().map(|o| o.0), times.first())
        && let Some(i) = ours.iter().zip(&times).position(|(o, t)| ((o.0 - o0) - (t - t0)).abs() > 5_000)
    {
        problems.push(format!(
            "video: picture {i} comes out at {} ms, FFmpeg's at {} ms",
            (ours[i].0 - o0) / 10_000,
            (times[i] - t0) / 10_000
        ));
    }
    if ours.len() != theirs.len() {
        problems.push(format!("video: {} frames, FFmpeg {}", ours.len(), theirs.len()));
    }
    let scores: Vec<f64> = ours.iter().zip(&theirs).map(|(a, b)| psnr(&a.1, b)).collect();
    let median_of = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied().unwrap_or(0.0)
    };
    let median = median_of(scores.clone());
    let worst = scores.iter().copied().fold(f64::INFINITY, f64::min);
    // Each picture size is scaled its own way, so each has its own median.
    let medians: HashMap<(u32, u32), f64> = ours
        .iter()
        .map(|o| o.2)
        .collect::<std::collections::HashSet<_>>()
        .into_iter()
        .map(|size| (size, median_of(scores.iter().zip(&ours).filter(|(_, o)| o.2 == size).map(|(s, _)| *s).collect())))
        .collect();
    for (size, m) in medians.iter().filter(|(_, m)| (**m - median).abs() > 3.0) {
        eprintln!("  video: {}x{} pictures at {m:.1} dB", size.0, size.1);
    }
    // A constant conversion offset keeps every frame near the median; a
    // broken or misplaced frame falls well below it.
    let bad: Vec<usize> =
        scores.iter().enumerate().filter(|(i, s)| **s < 30.0 && **s < medians[&ours[*i].2] - 6.0).map(|(i, _)| i).collect();
    // A capture cut off mid-picture leaves its last frame to concealment.
    let cut = bad == [ours.len().saturating_sub(1)] && ours.len() == theirs.len();
    if cut {
        eprintln!("  video: only the last frame differs ({:.1} dB): cut off", scores[bad[0]]);
    }
    if let Some(&first) = bad.first().filter(|_| !cut) {
        let near = |shift: isize| {
            let j = first as isize + shift;
            (j >= 0).then(|| theirs.get(j as usize)).flatten().map_or(0.0, |t| psnr(&ours[first].1, t))
        };
        let shifted = if near(1) > scores[first] + 6.0 {
            " (matches FFmpeg's next frame: one dropped before)"
        } else if near(-1) > scores[first] + 6.0 {
            " (matches FFmpeg's previous frame: one repeated)"
        } else {
            ""
        };
        problems.push(format!(
            "video: {} frames differ, first {first} at {:.1} dB{shifted}",
            bad.len(),
            scores[first]
        ));
    }
    eprintln!("  video: {} frames, FFmpeg {}; PSNR median {median:.1} dB, worst {worst:.1}", ours.len(), theirs.len());
    problems
}

fn mono(stereo: &[f32]) -> Vec<f32> {
    stereo.as_chunks::<2>().0.iter().map(|s| (s[0] + s[1]) / 2.0).collect()
}

/// The shift of `b` against `a` near `at`, in samples, that lines them up best.
fn lag(a: &[f32], b: &[f32], at: usize, reach: isize) -> Option<isize> {
    let window = 4800;
    let x = a.get(at..at + window)?;
    if x.iter().map(|v| v * v).sum::<f32>() < 1e-3 {
        return None;
    }
    let tie = x.iter().map(|v| v * v).sum::<f32>().sqrt() * 1e-4;
    let mut best = (f32::MIN, 0isize);
    for shift in -reach..=reach {
        let from = at as isize + shift;
        if from < 0 {
            continue;
        }
        let Some(y) = b.get(from as usize..from as usize + window) else { continue };
        let energy: f32 = y.iter().map(|v| v * v).sum();
        let score = x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>() / energy.sqrt().max(1e-6);
        // Of equal matches, the nearest.
        if score > best.0 + tie || (score > best.0 - tie && shift.abs() < best.1.abs()) {
            best = (score, shift);
        }
    }
    Some(best.1)
}

fn compare_audio(path: &Path, track: &Track, packets: &[&Packet], index: usize) -> Vec<String> {
    let mut problems = Vec::new();
    // Channels as they are: mixing up differs between the two by design.
    let channels = match track.kind {
        TrackKind::Audio { channels, .. } => channels.clamp(1, 2),
        _ => 2,
    };
    let mut decoder = match AudioDecoder::for_track(track, Some((48_000, channels))) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("  audio {index}: not compared: {e}");
            return Vec::new();
        }
    };
    let mut ours = Vec::new();
    let mut first = None;
    for p in packets {
        if let Err(e) = decoder.decode(&p.data, p.pts) {
            problems.push(format!("audio {index}: decode error at {} ms: {e}", p.pts / 10_000));
            break;
        }
        while let Some(f) = decoder.receive() {
            first.get_or_insert(f.time);
            ours.extend_from_slice(&f.samples);
        }
    }
    let _ = decoder.flush();
    while let Some(f) = decoder.receive() {
        ours.extend_from_slice(&f.samples);
    }
    let map = format!("0:a:{index}");
    let raw = output(
        "ffmpeg",
        &["-v", "error", "-i", path.to_str().unwrap(), "-map", &map, "-ac", &channels.to_string(), "-ar", "48000", "-f", "f32le", "-"],
    );
    let theirs: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
    let (a, b) = if channels == 2 { (mono(&theirs), mono(&ours)) } else { (theirs, ours) };
    // Where there is sound, near the start and near the end.
    let probe_at = |from: usize, step: isize| {
        let mut at = from as isize;
        while at >= 0 && (at as usize) + 4800 < a.len() {
            if let Some(l) = lag(&a, &b, at as usize, 4800) {
                return Some(l);
            }
            at += step * 4800;
        }
        None
    };
    let start = probe_at(4800, 1);
    let end = probe_at(a.len().saturating_sub(4800 * 3), -1);
    let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len().max(1) as f32).sqrt();
    let diff = start.map(|s| {
        let pairs: Vec<f32> = a
            .iter()
            .enumerate()
            .filter_map(|(i, x)| b.get((i as isize + s).max(0) as usize).map(|y| x - y))
            .collect();
        rms(&pairs) / rms(&a).max(1e-6)
    });
    // Samples that differ beyond a shift at the start.
    let missing = a.len() as i64 - b.len() as i64 + start.unwrap_or(0) as i64;
    eprintln!(
        "  audio {index}: {} samples, FFmpeg {}; offset {:?} at the start, {:?} at the end (samples); difference {:.4}",
        b.len(),
        a.len(),
        start,
        end,
        diff.unwrap_or(f32::NAN)
    );
    if missing.abs() > 64 {
        problems.push(format!("audio {index}: {} samples, FFmpeg {} (offset {:?})", b.len(), a.len(), start));
    }
    if let (Some(s), Some(e)) = (start, end)
        && (e - s).abs() > 48
    {
        problems.push(format!("audio {index}: drifts {} samples over the file", e - s));
    }
    if diff.is_some_and(|d| d > 0.05) {
        problems.push(format!("audio {index}: differs by {:.3} of its level", diff.unwrap()));
    }
    problems
}

fn check_seek(path: &Path, whole: &Read) -> Vec<String> {
    let Some(video) = whole.tracks.iter().find(|t| is_video(t)) else { return Vec::new() };
    let keys: Vec<i64> = whole.packets.iter().filter(|p| p.track == video.id && p.keyframe).map(|p| p.pts).collect();
    let end = whole.packets.iter().filter(|p| p.track == video.id).map(|p| p.pts).max().unwrap_or(0);
    let Ok(file) = std::fs::File::open(path) else { return Vec::new() };
    let mut demuxer = match Demuxer::open(std::io::BufReader::new(file)) {
        Ok(d) => d,
        Err(e) => return vec![format!("seek: open: {e}")],
    };
    let mut problems = Vec::new();
    for tenth in [7, 2, 9, 0, 5] {
        let target = keys.first().copied().unwrap_or(0) + tenth * (end - keys.first().copied().unwrap_or(0)) / 10;
        let expected = keys.iter().copied().filter(|&k| k <= target).max().unwrap_or(keys[0]);
        match demuxer.seek(target) {
            Ok(at) if at == expected => {
                let next = std::iter::from_fn(|| demuxer.read().ok().flatten()).find(|p| p.track == video.id);
                if next.as_ref().is_none_or(|p| !p.keyframe || p.pts != at) {
                    problems.push(format!("seek to {} ms: the next picture isn't the keyframe", target / 10_000));
                }
            }
            Ok(at) => problems.push(format!("seek to {} ms landed at {}, keyframe {}", target / 10_000, at / 10_000, expected / 10_000)),
            Err(crate::Error::Unsupported(why)) => {
                eprintln!("  seek: {why}");
                break;
            }
            Err(e) => problems.push(format!("seek to {} ms: {e}", target / 10_000)),
        }
        if tenth == 5 && problems.is_empty() {
            eprintln!("  seek: 5 seeks land on the keyframe before");
        }
    }
    problems
}

fn compare_file(path: &Path) -> Vec<String> {
    let whole = match read(path) {
        Ok(r) => r,
        Err(e) => return vec![format!("read: {e}")],
    };
    let (streams, ff) = probe(path);
    let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let loose_size = matches!(extension.as_str(), "ts" | "aac" | "m2ts" | "mts");
    eprintln!(
        "{}: {} tracks, {} packets, tracks changed at {:?}",
        path.file_name().unwrap().to_string_lossy(),
        whole.tracks.len(),
        whole.packets.len(),
        &whole.versions[1..]
    );
    let mut problems = Vec::new();
    for kind in ["video", "audio"] {
        let ours: Vec<&Track> =
            whole.tracks.iter().filter(|t| if kind == "video" { is_video(t) } else { matches!(t.kind, TrackKind::Audio { .. }) }).collect();
        let theirs: Vec<&FfStream> = streams.iter().filter(|s| s.kind == kind).collect();
        if ours.len() != theirs.len() {
            problems.push(format!("{} {kind} tracks, FFmpeg {}", ours.len(), theirs.len()));
        }
        for (n, (track, stream)) in ours.iter().zip(&theirs).enumerate() {
            let packets: Vec<&Packet> = whole.packets.iter().filter(|p| p.track == track.id).collect();
            let name = format!("{kind} {n}");
            let ff_packets = ff.get(&stream.index).map(Vec::as_slice).unwrap_or_default();
            // Elsewhere FFmpeg makes decoding times up when the stream has none.
            let dts = matches!(extension.as_str(), "mp4" | "mov" | "m4v" | "m4a" | "flv");
            let found = compare_packets(&name, &packets, ff_packets, stream, (loose_size && kind == "audio", dts));
            eprintln!("  {name} ({}): {} packets, FFmpeg {}", stream.codec, packets.len(), ff_packets.len());
            problems.extend(found);
            if kind == "video" && n == 0 {
                problems.extend(compare_video(path, track, &packets));
            } else if kind == "audio" {
                problems.extend(compare_audio(path, track, &packets, n));
            }
        }
    }
    if matches!(extension.as_str(), "mp4" | "mov" | "m4v" | "avi" | "flv") {
        problems.extend(check_seek(path, &whole));
    }
    for p in &problems {
        eprintln!("  !! {p}");
    }
    problems
}

/// Every file in TC_COMPARE_DIR against FFmpeg's reading and decoding.
#[test]
#[ignore = "needs TC_COMPARE_DIR and FFmpeg"]
fn matches_ffmpeg() {
    let dir = PathBuf::from(std::env::var("TC_COMPARE_DIR").unwrap());
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).filter(|p| p.is_file()).collect();
    names.sort();
    let mut failed = Vec::new();
    for path in names {
        if !compare_file(&path).is_empty() {
            failed.push(path.file_name().unwrap().to_string_lossy().into_owned());
        }
    }
    assert!(failed.is_empty(), "differ from FFmpeg: {failed:?}");
}
