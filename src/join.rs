//! Joins files one after another without encoding again: fragmented MP4
//! files cut from one recording, such as the segment files of a replay
//! buffer, and any files whose tracks match, such as clips of one camera.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::clock::{rescale, HNS_PER_SEC};
use crate::codec::AudioCodec;
use crate::demux::{self, Media};
use crate::demuxer::{open_demuxer, Demuxer, Packet, Track, TrackKind};
use crate::error::{Error, Result};
use crate::output::{Container, FileSink};
use crate::packet_recorder::PacketRecorder;
use crate::VideoCodec;

/// What has to match between the files: each track's id and format.
fn shape(init: &[u8]) -> Option<Vec<(u32, String)>> {
    let tracks = demux::tracks(init)?;
    Some(
        tracks
            .iter()
            .map(|t| {
                let format = match &t.media {
                    Media::Video { fourcc, .. } => String::from_utf8_lossy(fourcc).into_owned(),
                    Media::Audio { codec, .. } => format!("{codec:?}"),
                    Media::Subtitle { codec, .. } => format!("{codec:?}"),
                };
                (t.id, format)
            })
            .collect(),
    )
}

/// Writes `sources`, fragmented MP4 files with the same tracks, one after
/// another to `target` as `container`, without encoding again. Each file goes
/// on where the one before it ended, so files whose times all start at zero,
/// such as segments cut with reset times, join up. The first file's track
/// settings are kept. Files cut short before their first fragment are skipped.
/// Returns the length written.
pub fn join(sources: &[impl AsRef<Path>], target: impl AsRef<Path>, container: Container) -> Result<Duration> {
    join_fragments(sources, target.as_ref(), container, None)
}

/// [`join`], with the file's tags replaced by `metadata` if given.
pub(crate) fn join_fragments(
    sources: &[impl AsRef<Path>],
    target: &Path,
    container: Container,
    metadata: Option<&[(String, String)]>,
) -> Result<Duration> {
    let mut sink: Option<(FileSink, Vec<(u32, String)>)> = None;
    let mut start = None;
    let mut next = 0i64;
    for source in sources {
        let mut file = File::open(source.as_ref())?;
        let Ok(scanned) = demux::scan(&mut file) else { continue };
        let Some(first) = scanned.fragments.iter().map(|f| f.fragment.start).min() else { continue };
        let tracks = shape(&scanned.init).ok_or_else(|| Error::Unsupported("tracks this crate can't read".into()))?;
        match &sink {
            None => {
                let init = match metadata {
                    Some(tags) => crate::metadata::with_tags(&scanned.init, tags),
                    None => scanned.init.clone(),
                };
                sink = Some((FileSink::create(target, &init, container)?, tracks));
            }
            Some((_, kept)) if *kept != tracks => {
                return Err(Error::Unsupported(format!("{} has other tracks than the files before it", source.as_ref().display())));
            }
            Some(_) => {}
        }
        let (out, _) = sink.as_mut().unwrap();
        let shift = next - first;
        start.get_or_insert(first + shift);
        for found in scanned.fragments {
            let mut fragment = found.fragment;
            for &(at, timescale, _) in &fragment.times {
                let time = u64::from_be_bytes(fragment.data[at..at + 8].try_into().unwrap()) as i64;
                let time = (time + rescale(shift, timescale)).max(0) as u64;
                fragment.data[at..at + 8].copy_from_slice(&time.to_be_bytes());
            }
            fragment.start += shift;
            fragment.end += shift;
            next = next.max(fragment.end);
            file.seek(SeekFrom::Start(found.mdat_at))?;
            out.fragment_from(&fragment, &mut (&mut file).take(found.mdat_len))?;
        }
    }
    let Some((out, _)) = sink else {
        return Err(Error::Unsupported("nothing to join".into()));
    };
    out.finish()?;
    Ok(Duration::from_nanos((next - start.unwrap_or(next)).max(0) as u64 * 100))
}

/// Whether every file is a fragmented MP4 with the same tracks, which
/// [`join`] takes as they are.
pub(crate) fn all_fragmented(sources: &[impl AsRef<Path>]) -> bool {
    let mut first = None;
    for source in sources {
        let Ok(mut file) = File::open(source.as_ref()) else { return false };
        let Ok(scanned) = demux::scan(&mut file) else { return false };
        if scanned.fragments.is_empty() {
            return false;
        }
        let Some(tracks) = shape(&scanned.init) else { return false };
        if *first.get_or_insert_with(|| tracks.clone()) != tracks {
            return false;
        }
    }
    first.is_some()
}

type FileDemuxer = Demuxer<BufReader<File>>;

/// A file's video track and its audio tracks.
pub(crate) struct Parts {
    pub video: Track,
    pub audio: Vec<Track>,
}

/// The video track and the audio tracks whose format is known.
pub(crate) fn parts(demuxer: &FileDemuxer) -> Option<Parts> {
    let tracks = demuxer.tracks();
    let video = tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. }))?.clone();
    let known = |t: &&Track| matches!(t.kind, TrackKind::Audio { sample_rate, .. } if sample_rate > 0);
    let audio = tracks.iter().filter(known).cloned().collect();
    Some(Parts { video, audio })
}

/// Whether a video track's packets hold length-prefixed NAL units, as in
/// MP4 and Matroska, rather than Annex B, as in MPEG-TS.
fn prefixed(video: &Track) -> bool {
    let nal = matches!(video.kind, TrackKind::Video { codec: VideoCodec::H264 | VideoCodec::Hevc, .. });
    nal && !video.config.is_empty()
}

/// The parameter sets of H.264 and HEVC: from the decoder configuration, or
/// as in MPEG-TS from the first keyframe. They have to match.
fn parameter_sets(path: &Path, video: &Track) -> Result<Vec<Vec<u8>>> {
    let TrackKind::Video { codec: codec @ (VideoCodec::H264 | VideoCodec::Hevc), .. } = video.kind else {
        return Ok(Vec::new());
    };
    let set = |nal: &[u8]| match codec {
        VideoCodec::H264 => matches!(nal.first().map(|b| b & 0x1f), Some(7 | 8)),
        _ => matches!(nal.first().map(|b| (b >> 1) & 0x3f), Some(32..=34)),
    };
    if prefixed(video) {
        return Ok(crate::demuxer::config_units(codec, &video.config).into_iter().filter(|nal| set(nal)).collect());
    }
    let mut demuxer = open_demuxer(path)?;
    while let Some(packet) = demuxer.read()? {
        if packet.track == video.id && packet.keyframe {
            return Ok(crate::bitstream::nal_units(&packet.data).filter(|nal| set(nal)).map(<[u8]>::to_vec).collect());
        }
    }
    Ok(Vec::new())
}

/// A video packet in the framing of the first file: length-prefixed or
/// Annex B.
fn reframe(data: Vec<u8>, from_prefixed: bool, to_prefixed: bool) -> Vec<u8> {
    match (from_prefixed, to_prefixed) {
        (false, true) => {
            let mut out = Vec::with_capacity(data.len() + 16);
            for nal in crate::bitstream::nal_units(&data) {
                out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                out.extend_from_slice(nal);
            }
            out
        }
        (true, false) => {
            let mut out = Vec::with_capacity(data.len() + 16);
            let mut rest = &data[..];
            while rest.len() > 4 {
                let size = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
                let Some(nal) = rest.get(4..4 + size) else { break };
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(nal);
                rest = &rest[4 + size..];
            }
            out
        }
        _ => data,
    }
}

/// Whether packets of `b` can follow those of `a` in one track.
fn same_track(a: &Track, b: &Track) -> bool {
    if a.kind != b.kind {
        return false;
    }
    match a.kind {
        // Compared by their parameter sets.
        TrackKind::Video { codec: VideoCodec::H264 | VideoCodec::Hevc, .. } => true,
        // Their frames carry their settings: the layer has to match.
        TrackKind::Audio { codec: AudioCodec::Mp3, .. } => a.mpeg_audio_layer() == b.mpeg_audio_layer(),
        TrackKind::Audio { codec: AudioCodec::Ac3 | AudioCodec::Eac3 | AudioCodec::Dts, .. } => true,
        // The object type, rate and channels, and whether SBR is signalled; not
        // how the config was written out.
        TrackKind::Audio { codec: AudioCodec::Aac | AudioCodec::HeAac | AudioCodec::HeAacV2, .. } => {
            let sbr = |t: &Track| crate::aac::sbr_config(&t.config);
            a.config.get(..2) == b.config.get(..2) && sbr(a) == sbr(b)
        }
        _ => a.config == b.config,
    }
}

/// Why the files can't be joined without encoding, or `None` if they can:
/// each needs the first one's video format and settings and as many audio
/// tracks, in the same formats.
pub(crate) fn copy_mismatch(sources: &[impl AsRef<Path>]) -> Result<Option<String>> {
    let mut first: Option<(Parts, Vec<Vec<u8>>)> = None;
    for source in sources {
        let path = source.as_ref();
        let demuxer = open_demuxer(path)?;
        let name = path.display();
        let Some(parts) = parts(&demuxer) else { return Ok(Some(format!("{name} has no video"))) };
        let sets = parameter_sets(path, &parts.video)?;
        let Some((kept, kept_sets)) = &first else {
            first = Some((parts, sets));
            continue;
        };
        if !same_track(&kept.video, &parts.video) || *kept_sets != sets {
            return Ok(Some(format!("the video of {name} differs from the first file's")));
        }
        if kept.audio.len() != parts.audio.len() {
            let (theirs, first) = (parts.audio.len(), kept.audio.len());
            return Ok(Some(format!("{name} has {theirs} audio tracks, the first file {first}")));
        }
        if kept.audio.iter().zip(&parts.audio).any(|(a, b)| !same_track(a, b)) {
            return Ok(Some(format!("the audio of {name} differs from the first file's")));
        }
    }
    Ok(None)
}

/// The video's frame rate rounded, for the file's time scale: from the usual
/// gap between its first pictures.
pub(crate) fn frame_rate(demuxer: &mut FileDemuxer, video: u32) -> Option<u32> {
    let mut times = Vec::new();
    while times.len() < 120 {
        match demuxer.read() {
            Ok(Some(p)) if p.track == video => times.push(p.pts),
            Ok(Some(_)) => {}
            _ => break,
        }
    }
    times.sort_unstable();
    let mut gaps: Vec<i64> = times.windows(2).map(|w| w[1] - w[0]).filter(|&g| g > 0).collect();
    gaps.sort_unstable();
    let gap = *gaps.get(gaps.len() / 2)?;
    Some(((HNS_PER_SEC as f64 / gap as f64).round() as u32).clamp(1, 240))
}

/// Writes `sources` one after another to `target` without encoding, each
/// going on where the one before ended. [`copy_mismatch`] has to pass.
/// `progress` gets the share done and stops the join by returning false.
pub(crate) fn copy_join(
    sources: &[PathBuf],
    target: &Path,
    container: Container,
    metadata: &[(String, String)],
    mut progress: impl FnMut(f64) -> bool,
) -> Result<Duration> {
    let first = sources.first().ok_or_else(|| Error::Unsupported("nothing to join".into()))?;
    let mut demuxer = open_demuxer(first)?;
    let no_video = || Error::Unsupported("the first file has no video".into());
    let Parts { video, audio } = parts(&demuxer).ok_or_else(no_video)?;
    let fps = frame_rate(&mut demuxer, video.id).unwrap_or(60);
    let mut builder = PacketRecorder::builder(&video, audio.clone()).file(target).container(container).fps(fps);
    for (key, value) in metadata {
        builder = builder.metadata(key, value);
    }
    let mut recorder = builder.start()?;
    if sources.len() > 1 {
        for track in &audio {
            recorder.set_audio_end(track.id, None);
        }
    }
    let frame = HNS_PER_SEC / fps as i64;
    // On the first file's clock: where the video and each audio track end,
    // and the last decoding time written.
    let mut video_end = i64::MIN;
    let mut audio_end = vec![i64::MIN; audio.len()];
    let mut last_dts = i64::MIN;
    let mut start = None;
    let mut silence: Vec<Option<Option<Vec<u8>>>> = vec![None; audio.len()];
    let length_of = |s: &PathBuf| open_demuxer(s).ok().and_then(|d| d.duration()).unwrap_or(0).max(1);
    let lengths: Vec<i64> = sources.iter().map(length_of).collect();
    let total = lengths.iter().sum::<i64>() as f64;
    let mut done = 0i64;
    for (index, source) in sources.iter().enumerate() {
        let mut demuxer = open_demuxer(source)?;
        let parts = parts(&demuxer).ok_or_else(|| Error::Unsupported(format!("{} has no video", source.display())))?;
        let decode_times = decode_times(source, parts.video.id)?;
        // Sound from the first packet that plays past the keyframe, but in
        // the first file, where the recorder hides what comes before it.
        let from = match index {
            0 => vec![None; audio.len()],
            _ => first_sound(source, &parts)?,
        };
        // Only the last file's padding at the end is hidden.
        let last = index + 1 == sources.len();
        let mut pictures = 0;
        let mut held: Vec<Packet> = Vec::new();
        let mut shift = None;
        let mut key = 0;
        while let Some(mut packet) = demuxer.read()? {
            let track = if packet.track == parts.video.id {
                if let Some(times) = &decode_times {
                    packet.dts = times.get(pictures).copied().unwrap_or(packet.pts).min(packet.pts);
                }
                pictures += 1;
                None
            } else if let Some(k) = parts.audio.iter().position(|t| t.id == packet.track) {
                if from[k].is_some_and(|from| packet.pts < from) {
                    continue;
                }
                Some(k)
            } else {
                continue;
            };
            if shift.is_none() {
                // Held until the first keyframe: it sets where the file goes.
                if track.is_some() || !packet.keyframe {
                    if track.is_some() {
                        held.push(packet);
                    }
                    continue;
                }
                key = packet.pts;
                let s = if index == 0 {
                    0
                } else {
                    // After the pictures before; the sound goes on from where the
                    // first track's ended, each packet after the last, so the
                    // file goes where its first sound packet lands, or whole
                    // frames of silence later.
                    let after = (video_end - packet.pts).max(last_dts + 1 - packet.dts);
                    match (from.first().copied().flatten(), audio.first()) {
                        (Some(first), Some(track)) if audio_end[0] > i64::MIN => {
                            let frame = frame_length(track).max(1);
                            let at = audio_end[0] - first;
                            at + ((after - at).max(0) + frame - 1) / frame * frame
                        }
                        _ => {
                            let end = audio_end.iter().copied().chain([video_end]).max().unwrap_or(video_end);
                            (end - packet.pts).max(after)
                        }
                    }
                };
                shift = Some(s);
                start.get_or_insert(packet.pts + s);
                // Sound before the keyframe: all of it in the first file, the
                // recorder trims it; in the others what plays on past it.
                let before = std::mem::take(&mut held);
                let mut earlier = Vec::new();
                for sound in before {
                    let k = parts.audio.iter().position(|t| t.id == sound.track).unwrap();
                    if index == 0 || from[k].is_some_and(|from| sound.pts >= from) {
                        earlier.push(sound);
                    }
                }
                for mut sound in earlier {
                    let k = parts.audio.iter().position(|t| t.id == sound.track).unwrap();
                    place(&mut sound, s, audio[k].id);
                    fill(&mut recorder, &audio[k], &mut audio_end[k], &sound, &mut silence[k])?;
                    audio_end[k] = audio_end[k].max(sound.pts + length(&sound, &audio[k]));
                    recorder.write(&sound)?;
                }
            }
            let s = shift.unwrap();
            match track {
                None => {
                    place(&mut packet, s, video.id);
                    packet.data = reframe(packet.data, prefixed(&parts.video), prefixed(&video));
                    video_end = video_end.max(packet.pts + frame);
                    last_dts = last_dts.max(packet.dts);
                }
                Some(k) => {
                    // Where the sound ends, which some files say only near it.
                    let end = demuxer.tracks().iter().find(|t| t.id == parts.audio[k].id).and_then(|t| t.audio_end);
                    // Padding alone, before another file: the next goes on sooner.
                    if !last && end.is_some_and(|end| packet.pts >= end - HNS_PER_SEC / 1000) {
                        continue;
                    }
                    recorder.set_audio_end(audio[k].id, end.filter(|_| last).map(|end| end + s));
                    place(&mut packet, s, audio[k].id);
                    fill(&mut recorder, &audio[k], &mut audio_end[k], &packet, &mut silence[k])?;
                    audio_end[k] = audio_end[k].max(packet.pts + length(&packet, &audio[k]));
                }
            }
            recorder.write(&packet)?;
            let at = done + (packet.pts - s - key).max(0);
            if !progress((at as f64 / total).min(1.0)) {
                drop(recorder);
                let _ = std::fs::remove_file(target);
                return Err(Error::Stopped("the join (cancelled)"));
            }
        }
        done += lengths[index];
    }
    recorder.finish()?;
    progress(1.0);
    let end = audio_end.iter().copied().chain([video_end]).max().unwrap_or(0);
    Ok(Duration::from_nanos((end - start.unwrap_or(end)).max(0) as u64 * 100))
}

/// Fills a gap in audio track `track` from `end` to where `next` starts
/// with silent packets: the file's sound goes on from where the last packet
/// ended, so a gap would put what follows early. `silence` holds the track's
/// silent packet once made; without one (a codec this crate can't encode)
/// the gap stays.
fn fill(
    recorder: &mut PacketRecorder,
    track: &Track,
    end: &mut i64,
    next: &Packet,
    silence: &mut Option<Option<Vec<u8>>>,
) -> Result<()> {
    let TrackKind::Audio { codec, sample_rate, channels } = track.kind else { return Ok(()) };
    let until = next.pts;
    let mut packet =
        Packet { track: track.id, data: Vec::new(), pts: 0, dts: 0, duration: 0, keyframe: true, discontinuity: false };
    let frame = frame_length(track);
    if *end == i64::MIN || until - *end < frame / 2 || frame <= 0 {
        return Ok(());
    }
    let sbr = crate::aac::sbr_config(&track.config);
    let silent = silence.get_or_insert_with(|| match codec {
        AudioCodec::Aac if !sbr => crate::export::silent_packet(codec, sample_rate, channels as u32).ok(),
        #[cfg(feature = "opus")]
        AudioCodec::Opus => crate::export::silent_packet(codec, 48_000, channels as u32).ok(),
        AudioCodec::Mp3 => silent_mpeg_frame(&next.data),
        _ => None,
    });
    let Some(data) = silent else { return Ok(()) };
    let count = (until - *end + frame / 2) / frame;
    for _ in 0..count {
        (packet.data, packet.pts, packet.dts, packet.duration) = (data.clone(), *end, *end, frame);
        recorder.write(&packet)?;
        *end += frame;
    }
    Ok(())
}

/// A frame of MPEG audio with the settings of `frame` that decodes to
/// silence: the header without a checksum, then zeros, which allocate no
/// bits (Layers I and II) or give every granule no data (Layer III).
fn silent_mpeg_frame(frame: &[u8]) -> Option<Vec<u8>> {
    let mut header: [u8; 4] = frame.get(..4)?.try_into().ok()?;
    header[1] |= 0x01;
    header[2] &= !0x02;
    let size = crate::mpeg_audio::Header::parse(&header).ok()?.frame_len();
    let mut silent = vec![0; size.max(4)];
    silent[..4].copy_from_slice(&header);
    Some(silent)
}

/// Per audio track of `path` but the first file, the time of the first
/// packet that plays past the first keyframe: those before it are left out,
/// as a join can't hide them. Rounding of the times aside, a packet that
/// ends at the keyframe plays nothing past it.
fn first_sound(path: &Path, parts: &Parts) -> Result<Vec<Option<i64>>> {
    let mut demuxer = open_demuxer(path)?;
    let mut key = None;
    let mut sound: Vec<Vec<(i64, i64)>> = vec![Vec::new(); parts.audio.len()];
    let mut read = 0;
    while let Some(packet) = demuxer.read()? {
        read += 1;
        if packet.track == parts.video.id && packet.keyframe {
            key.get_or_insert(packet.pts);
        } else if let Some(k) = parts.audio.iter().position(|t| t.id == packet.track) {
            sound[k].push((packet.pts, packet.pts + length(&packet, &parts.audio[k])));
        }
        // Enough read when every track has sound a second past the keyframe.
        let past = |s: &Vec<(i64, i64)>| key.is_some_and(|key| s.iter().any(|&(pts, _)| pts > key + HNS_PER_SEC));
        if read > 4096 || (key.is_some() && sound.iter().all(past)) {
            break;
        }
    }
    let Some(key) = key else { return Ok(vec![None; parts.audio.len()]) };
    let slack = HNS_PER_SEC / 1000;
    Ok(sound.iter().map(|s| s.iter().filter(|&&(_, end)| end > key + slack).map(|&(pts, _)| pts).min()).collect())
}

/// Decoding times for video whose file keeps none, such as Matroska, where
/// its pictures come out of order: the pictures' times in order, moved back
/// as little as keeps each before its picture. `None` for files with them.
fn decode_times(path: &Path, video: u32) -> Result<Option<Vec<i64>>> {
    let mut demuxer = open_demuxer(path)?;
    let mut shown = Vec::new();
    let mut given = false;
    while let Some(packet) = demuxer.read()? {
        if packet.track == video {
            given |= packet.dts != packet.pts;
            shown.push(packet.pts);
        }
    }
    if given || shown.windows(2).all(|w| w[0] < w[1]) {
        return Ok(None);
    }
    let mut sorted = shown.clone();
    sorted.sort_unstable();
    let delay = sorted.iter().zip(&shown).map(|(s, p)| s - p).max().unwrap_or(0).max(0);
    Ok(Some(sorted.into_iter().map(|t| t - delay).collect()))
}

/// Moves a packet by `shift` onto track `id`.
fn place(packet: &mut Packet, shift: i64, id: u32) {
    packet.pts += shift;
    packet.dts += shift;
    packet.track = id;
    packet.discontinuity = false;
}

/// How long an audio packet plays: as it says, else as many frames of its
/// codec as it holds, as in MPEG-TS.
fn length(packet: &Packet, track: &Track) -> i64 {
    if packet.duration > 0 {
        return packet.duration;
    }
    let frames = match track.kind {
        TrackKind::Audio { codec, .. }
            if matches!(codec, AudioCodec::Mp3 | AudioCodec::Ac3 | AudioCodec::Eac3 | AudioCodec::Dts) =>
        {
            crate::packet_recorder::split(codec, &packet.data).len().max(1) as i64
        }
        _ => 1,
    };
    frames * frame_length(track)
}

/// How long a usual frame of an audio track plays.
fn frame_length(track: &Track) -> i64 {
    let TrackKind::Audio { codec, sample_rate, .. } = track.kind else { return 0 };
    let samples = match codec {
        AudioCodec::Mp3 if track.mpeg_audio_layer() == Some(1) => 384,
        AudioCodec::Mp3 if sample_rate < 32_000 => 576,
        AudioCodec::Mp3 => 1152,
        AudioCodec::Ac3 | AudioCodec::Eac3 => 1536,
        AudioCodec::Dts => 512,
        AudioCodec::Opus => return 200_000,
        _ => 1024,
    };
    samples * HNS_PER_SEC / sample_rate.max(1) as i64
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A fresh directory for a test's files.
    pub(crate) fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("telecine-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Copies the test file `name` into `target` as `container`, tagged with `title`.
    pub(crate) fn remux(name: &str, target: &Path, container: Container, title: &str) {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/demuxer/testdata").join(name);
        let mut demuxer = open_demuxer(&source).unwrap();
        let Parts { video, audio } = parts(&demuxer).unwrap();
        let builder = PacketRecorder::builder(&video, audio).file(target).container(container).fps(25);
        let mut recorder = builder.metadata("title", title).start().unwrap();
        while let Some(packet) = demuxer.read().unwrap() {
            recorder.write(&packet).unwrap();
        }
        recorder.finish().unwrap();
    }

    /// Video packets, keyframes, decoding times, audio packets and the
    /// span of the pictures' times of `path`.
    pub(crate) fn contents(path: &Path) -> (usize, usize, Vec<i64>, usize, i64) {
        let mut demuxer = open_demuxer(path).unwrap();
        let Parts { video, audio } = parts(&demuxer).unwrap();
        let (mut pictures, mut keys, mut decoded, mut sound, mut shown) = (0, 0, Vec::new(), 0, Vec::new());
        while let Some(packet) = demuxer.read().unwrap() {
            if packet.track == video.id {
                pictures += 1;
                keys += packet.keyframe as usize;
                decoded.push(packet.dts);
                shown.push(packet.pts);
            } else if audio.iter().any(|t| t.id == packet.track) {
                sound += 1;
            }
        }
        let span = shown.iter().max().unwrap() - shown.iter().min().unwrap();
        (pictures, keys, decoded, sound, span)
    }

    #[test]
    fn joins_matching_files_without_encoding() {
        let dir = scratch("join");
        let sources = [dir.join("a.mp4"), dir.join("b.mkv"), dir.join("c.ts")];
        remux("h264_aac.flv", &sources[0], Container::Mp4, "first");
        remux("h264_aac.flv", &sources[1], Container::Mkv, "second");
        remux("h264_aac.flv", &sources[2], Container::Ts, "third");
        let (pictures, keys, _, sound, _) = contents(&sources[0]);
        assert_eq!(copy_mismatch(&sources).unwrap(), None);
        let targets = [("all.mp4", Container::Mp4), ("all.mkv", Container::Mkv), ("all.ts", Container::Ts)];
            for (name, container) in targets {
            let target = dir.join(name);
            let tags = [("title".to_string(), "joined".to_string())];
            let length = copy_join(&sources, &target, container, &tags, |_| true).unwrap();
            let (p, k, decoded, s, span) = contents(&target);
            assert_eq!((p, k), (3 * pictures, 3 * keys), "{name}");
            // Matroska keeps no decoding times.
            let ordered = container == Container::Mkv || decoded.windows(2).all(|w| w[0] < w[1]);
            assert!(ordered, "{name}: decoding times go back");
            // Three files of 50 pictures at 25 fps, one after another.
            assert!((span - 149 * HNS_PER_SEC / 25).abs() < HNS_PER_SEC / 10, "{name}: {span}");
            assert!((length.as_secs_f64() - 6.0).abs() < 0.15, "{name}: {length:?}");
            assert!(s + 6 >= 3 * sound, "{name}: {s} audio packets");
            if container != Container::Ts {
                assert_eq!(open_demuxer(&target).unwrap().metadata(), &tags[..], "{name}");
            }
        }
        // Another codec can't be copied in.
        let other = dir.join("d.mp4");
        remux("hevc_flac_opus.flv", &other, Container::Mkv, "");
        assert!(copy_mismatch(&[sources[0].clone(), other]).unwrap().is_some());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Where each flash and each beep of `path` starts: every 23 pictures
    /// the 14th flashes, and a beep starts with it after 0.1 s of silence.
    fn flashes_and_beeps(path: &Path) -> (Vec<i64>, Vec<i64>) {
        let mut demuxer = open_demuxer(path).unwrap();
        let video = parts(&demuxer).unwrap().video.id;
        let mut shown = Vec::new();
        while let Some(packet) = demuxer.read().unwrap() {
            if packet.track == video {
                shown.push(packet.pts);
            }
        }
        shown.sort_unstable();
        let flashes = shown.iter().skip(13).step_by(23).copied().collect();
        let (sound, first) = crate::test_signals::decode_file(path);
        let (mut beeps, mut loud) = (Vec::new(), None);
        for (i, _) in sound.iter().enumerate().filter(|(_, s)| s.abs() > 0.2) {
            if loud.is_none_or(|l| i - l >= 4_800) {
                beeps.push(first + i as i64 * HNS_PER_SEC / 48_000);
            }
            loud = Some(i);
        }
        (flashes, beeps)
    }

    /// The sound of each file stays with its picture where files meet: clips
    /// with a beep on a flash, MP3 in MP4 (an edit hides its priming and
    /// padding) and AAC in MPEG-TS (its priming read after the keyframe),
    /// three times over into each container.
    #[test]
    fn joins_keep_sound_with_picture() {
        let dir = scratch("join-sync");
        let ts = dir.join("flash_aac.ts");
        remux("flash_aac.mp4", &ts, Container::Ts, "");
        let mp3 = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/demuxer/testdata/flash_mp3.mp4");
        for source in [mp3, ts] {
            let sources = vec![source.clone(); 3];
            let targets = [("all.mp4", Container::Mp4), ("all.mkv", Container::Mkv), ("all.ts", Container::Ts)];
            for (name, container) in targets {
                let target = dir.join(name);
                copy_join(&sources, &target, container, &[], |_| true).unwrap();
                let (flashes, beeps) = flashes_and_beeps(&target);
                assert_eq!((flashes.len(), beeps.len()), (3, 3), "{} {name}", source.display());
                // Against the first file's; Matroska keeps milliseconds.
                let lag: Vec<i64> = beeps.iter().zip(&flashes).map(|(b, f)| b - f).collect();
                let late = lag.iter().map(|l| (l - lag[0]).abs()).max().unwrap();
                assert!(late <= 10_000, "{} {name}: {lag:?}", source.display());
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Joins the `*.mp4` segments in `TC_JOIN_DIR` (name order) into `joined.mp4` and
    /// `joined.mkv` there.
    #[test]
    #[ignore = "needs TC_JOIN_DIR with segment files"]
    fn joins_segments() {
        let dir = std::path::PathBuf::from(std::env::var("TC_JOIN_DIR").unwrap());
        let mut segments: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("seg"))
            .collect();
        segments.sort();
        for (name, container) in [("joined.mp4", Container::Mp4), ("joined.mkv", Container::Mkv)] {
            let length = join(&segments, dir.join(name), container).unwrap();
            eprintln!("{name}: {} segments, {:.3}s", segments.len(), length.as_secs_f64());
        }
    }
}
