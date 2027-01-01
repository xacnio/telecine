//! Probing, thumbnails, animations and waveforms over the
//! [`Demuxer`](crate::Demuxer), the video decoders and the audio decoder;
//! Windows falls back to Media Foundation for what these don't read.

use std::ops::Range;
use std::path::Path;
use std::time::Duration;

use super::{container_of, fragmented_duration, rate_of, track_names, AudioInfo, Columns, MediaInfo, Ticks, VideoInfo};
use crate::clock::HNS_PER_SEC;
use crate::codec::{AudioCodec, VideoCodec};
use crate::error::{Error, Result};
use crate::image::Picture;
use crate::video_reader::{first_shown, open_demuxer, shown_size, VideoReader};
use crate::{AudioDecoder, DecodedFrame, Decoder, Demuxer, FrameReader, Track, TrackKind};

/// Video packets whose times give the frame rate.
const RATE_PACKETS: usize = 240;

/// Reads what `path` holds without decoding it.
pub fn probe(path: impl AsRef<Path>) -> Result<MediaInfo> {
    let path = path.as_ref();
    let mut demuxer = open_demuxer(path)?;
    let tracks = demuxer.tracks().to_vec();
    let size = std::fs::metadata(path).map_err(Error::Io)?.len();
    let container = container_of(path);
    let names = track_names(path);
    let video = tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. }));

    // The first video packets' times give the frame rate; a file without a
    // stated length is read to its end.
    let mut duration = demuxer.duration().unwrap_or(0).max(0);
    if let Some(fragmented) = fragmented_duration(path) {
        duration = duration.max(fragmented);
    }
    let mut times = Vec::new();
    let (mut first, mut last) = (i64::MAX, i64::MIN);
    while duration == 0 || (video.is_some() && times.len() < RATE_PACKETS) {
        let Some(packet) = demuxer.read()? else { break };
        if video.is_some_and(|v| v.id == packet.track) && times.len() < RATE_PACKETS {
            times.push(packet.pts);
        }
        first = first.min(packet.pts);
        last = last.max(packet.pts + packet.duration.max(0));
    }
    if duration == 0 && last > first {
        duration = last - first;
    }
    // The first packets tell MPEG audio's layer and MPEG-1 from MPEG-2.
    let tracks = demuxer.tracks().to_vec();
    let video = tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. }));

    let mut info = MediaInfo {
        duration: Duration::from_nanos(duration as u64 * 100),
        bitrate: if duration > 0 { (size as u128 * 8 * HNS_PER_SEC as u128 / duration as u128) as u64 } else { 0 },
        container,
        ..Default::default()
    };
    if let Some(&Track { kind: TrackKind::Video { codec, width, height }, .. }) = video {
        let fps = rate_of(times).unwrap_or(0.0);
        let name = if video.is_some_and(|v| v.is_mpeg1_video() == Some(true)) { "mpeg1video" } else { video_name(codec) };
        info.video = Some(VideoInfo { codec: name.into(), width, height, fps, bitrate: 0 });
    }
    for (index, track) in tracks.iter().filter(|t| matches!(t.kind, TrackKind::Audio { .. })).enumerate() {
        let TrackKind::Audio { codec, sample_rate, mut channels } = track.kind else { continue };
        // MP4's sample entry says 2 for any AAC; the AudioSpecificConfig has the real count.
        if codec == AudioCodec::Aac
            && let Ok(decoder) = crate::aac::AacDecoder::new(&track.config)
        {
            channels = decoder.format().1;
        }
        let name = match track.mpeg_audio_layer() {
            Some(1) => "mp1",
            Some(2) => "mp2",
            _ => audio_name(codec),
        };
        info.audio.push(AudioInfo {
            codec: name.into(),
            channels: channels as u32,
            sample_rate,
            bitrate: 0,
            name: names.get(index).cloned().flatten(),
        });
    }
    Ok(info)
}

fn video_name(codec: VideoCodec) -> &'static str {
    match codec {
        VideoCodec::H264 => "h264",
        VideoCodec::Hevc => "hevc",
        VideoCodec::Av1 => "av1",
        VideoCodec::Vp9 => "vp9",
        VideoCodec::Vp8 => "vp8",
        VideoCodec::Mpeg2 => "mpeg2video",
        VideoCodec::ProRes => "prores",
        VideoCodec::Mjpeg => "mjpeg",
    }
}

fn audio_name(codec: AudioCodec) -> &'static str {
    match codec {
        AudioCodec::Aac | AudioCodec::HeAac | AudioCodec::HeAacV2 => "aac",
        AudioCodec::Opus => "opus",
        AudioCodec::Mp3 => "mp3",
        AudioCodec::Flac => "flac",
        AudioCodec::Pcm => "pcm",
        AudioCodec::Alac => "alac",
        AudioCodec::Vorbis => "vorbis",
        AudioCodec::Ac3 => "ac3",
        AudioCodec::Eac3 => "eac3",
        AudioCodec::Dts => "dts",
    }
}

/// How long the file plays as its container says, `stated` or from its
/// fragments, 100 ns.
fn stated_length(path: &Path, stated: Option<i64>) -> Option<i64> {
    let stated = stated.unwrap_or(0).max(fragmented_duration(path).unwrap_or(0));
    (stated > 0).then_some(stated)
}

/// Saves the frame shown at `at` (the first frame if `at` is past the end) as
/// a `width` pixels wide picture, keeping the aspect ratio. The format follows
/// `out`'s extension: `.jpg`, `.png` or `.bmp`.
/// The GPU's decoder decodes it, or the CPU's where the GPU has none.
#[cfg(not(windows))]
pub fn thumbnail(path: impl AsRef<Path>, at: Duration, width: u32, out: impl AsRef<Path>) -> Result<()> {
    thumbnail_with(path.as_ref(), at, width, Decoder::Auto)?.save(out.as_ref())
}

pub(crate) fn thumbnail_with(path: &Path, at: Duration, width: u32, decoder: Decoder) -> Result<Picture> {
    let mut reader = VideoReader::open(path, decoder)?;
    let duration = stated_length(path, reader.duration()).unwrap_or(i64::MAX);
    let target = (at.as_nanos() / 100) as i64;
    let target = if target >= duration { 0 } else { target };
    if target > 0 {
        reader.seek(target)?;
    }
    // Decode from the keyframe up to the frame on screen at `target`.
    let mut shown: Option<DecodedFrame> = None;
    while let Some(frame) = reader.read()? {
        let late = frame.time > target + HNS_PER_SEC / 1000;
        if late && shown.is_some() {
            break;
        }
        shown = Some(frame);
        if late {
            break;
        }
    }
    let frame = shown.ok_or(Error::Unsupported("the video has no frames".into()))?;
    let (source_width, source_height) = shown_size(&frame);
    let width = width.max(2);
    let height = ((width as u64 * source_height as u64 + source_width as u64 / 2) / source_width.max(1) as u64).max(2) as u32;
    let pixels = FrameReader::new().bgra(&frame, width, height)?.to_vec();
    Ok(Picture { width, height, pixels })
}

/// Tiles `columns` x `rows` frames from evenly through the video into one
/// picture at most `width` pixels wide, in reading order, and saves it to `out`
/// (`.jpg`, `.png` or `.bmp`): a contact sheet, or the sprites of a seek bar's
/// previews.
#[cfg(not(windows))]
pub fn thumbnail_sheet(path: impl AsRef<Path>, columns: u32, rows: u32, width: u32, out: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let duration = length(path)?;
    let thumbnail = |at, tile| thumbnail_with(path, at, tile, Decoder::Auto);
    super::sheet(duration, (columns, rows), width, out.as_ref(), thumbnail)
}

/// How long `path` plays, 100 ns: as its container says, else as probed.
pub(super) fn length(path: &Path) -> Result<i64> {
    Ok(match stated_length(path, open_demuxer(path)?.duration()) {
        Some(duration) => duration,
        None => (probe(path)?.duration.as_nanos() / 100) as i64,
    })
}

/// Saves `range` of the video (all of it without one) as a looping animated
/// GIF `width` pixels wide at `fps` frames a second (at most 50), with no
/// sound. One palette serves every frame, dithered in a fixed pattern so
/// still parts stay still; each frame keeps only what changed. When `out`
/// ends in `.webp` it is an animated WebP instead, lossy at quality 90,
/// each frame also keeping only what changed. Frames are held in memory
/// until they are encoded, so keep it short: past 1 GB of frames it fails.
pub fn animation(path: impl AsRef<Path>, range: Option<Range<Duration>>, width: u32, fps: u32, out: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let fps = fps.clamp(1, 50);
    let mut reader = VideoReader::open(path, Decoder::Auto)?;
    let duration = stated_length(path, reader.duration()).unwrap_or(i64::MAX);
    let (start, end) = match &range {
        Some(range) => ((range.start.as_nanos() / 100) as i64, ((range.end.as_nanos() / 100) as i64).min(duration)),
        None => (0, duration),
    };
    if end <= start {
        return Err(Error::Unsupported("an empty range".into()));
    }
    if start > 0 {
        reader.seek(start)?;
    }
    let width = width.clamp(2, u16::MAX as u32) & !1;
    let mut converter = FrameReader::new();
    // The size and the frame on screen at each tick of the output's clock,
    // from the first frame.
    let mut ticks: Option<((u32, u32), Ticks)> = None;
    // Only the last frame before the start shows; the others aren't converted.
    let mut before: Option<DecodedFrame> = None;
    'frames: while let Some(frame) = reader.read()? {
        if frame.time + HNS_PER_SEC / 1000 < start {
            before = Some(frame);
            continue;
        }
        for frame in before.take().into_iter().chain([frame]) {
            let ((w, h), ticks) = ticks.get_or_insert_with(|| {
                let (source_width, source_height) = shown_size(&frame);
                let height = (((width as u64 * source_height as u64 + source_width as u64 / 2) / source_width.max(1) as u64)
                    .max(2) as u32)
                    .min(u16::MAX as u32)
                    & !1;
                ((width, height), Ticks::new((start, end), fps, width as usize * height as usize * 4))
            });
            let bgra = converter.bgra(&frame, *w, *h)?.to_vec();
            if !ticks.push(frame.time, bgra)? {
                break 'frames;
            }
        }
    }
    let Some((size, ticks)) = ticks else { return Err(Error::Unsupported("the range has no frames".into())) };
    super::save_animation(ticks.finish()?, size, fps, out.as_ref())
}

/// Draws the first audio track (or `range` of it) as white bars on a
/// transparent `width` x `height` PNG, one column per slice of time, on a cube
/// root scale so quiet parts stay visible.
pub fn waveform(
    path: impl AsRef<Path>,
    range: Option<Range<Duration>>,
    width: u32,
    height: u32,
    out: impl AsRef<Path>,
) -> Result<()> {
    let path = path.as_ref();
    let demuxer = open_demuxer(path)?;
    let track = demuxer
        .tracks()
        .iter()
        .find(|t| matches!(t.kind, TrackKind::Audio { .. }))
        .ok_or(Error::Unsupported("the file has no audio".into()))?
        .clone();
    let origin = origin_of(path, &demuxer, &track)?;
    let (start, end) = match &range {
        Some(range) => ((range.start.as_nanos() / 100) as i64, (range.end.as_nanos() / 100) as i64),
        None => (0, (probe(path)?.duration.as_nanos() / 100) as i64),
    };
    if end <= start || width == 0 {
        return Err(Error::Unsupported("an empty range".into()));
    }
    let columns = Columns { start, end, width };
    super::draw_waveform(columns, height, out.as_ref(), |slice| levels(path, &track, origin, &columns, slice))
}

/// Where a file's time starts on its packets' clock: the first frame shown,
/// or for sound alone where the sound starts.
pub(crate) fn origin_of<R: std::io::Read>(path: &Path, demuxer: &Demuxer<R>, audio: &Track) -> Result<i64> {
    if let Some(video) = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Video { .. })) {
        return first_shown(path, video.id);
    }
    if let Some(start) = audio.audio_start {
        return Ok(start);
    }
    let mut demuxer = open_demuxer(path)?;
    while let Some(packet) = demuxer.read()? {
        if packet.track == audio.id {
            return Ok(packet.pts);
        }
    }
    Ok(0)
}

/// The summed mean channel level and the sample count of each of `columns`.
fn levels(path: &Path, track: &Track, origin: i64, map: &Columns, columns: Range<u32>) -> Result<Vec<(f64, u64)>> {
    let mut demuxer = open_demuxer(path)?;
    let mut decoder = AudioDecoder::for_track(track, None)?;
    let (rate, channels) = decoder.output_format();
    let channels = channels.max(1) as usize;
    let from = map.time_of(columns.start);
    if from > 0 {
        match demuxer.seek(from + origin) {
            Ok(_) => decoder.reset(),
            Err(Error::Unsupported(_)) => demuxer = open_demuxer(path)?,
            Err(err) => return Err(err),
        }
    }
    let to_samples = |t: i64| (t as i128 * rate as i128 / HNS_PER_SEC as i128) as i64;
    let (first, total) = (to_samples(map.start), to_samples(map.end) - to_samples(map.start));
    let total = total.max(1);
    let (lo, hi) = (to_samples(from) - first, to_samples(map.time_of(columns.end)) - first);
    let mut out = vec![(0f64, 0u64); columns.len()];
    let mut add = |time: i64, samples: &[f32]| -> bool {
        let at = to_samples(time - origin) - first;
        if at >= hi {
            return false;
        }
        for (n, frame) in samples.chunks_exact(channels).enumerate() {
            let index = at + n as i64;
            if index < lo {
                continue;
            }
            if index >= hi {
                break;
            }
            let column = (index as i128 * map.width as i128 / total as i128) as usize;
            let Some(slot) = out.get_mut(column.wrapping_sub(columns.start as usize)) else { continue };
            let level: f32 = frame.iter().map(|s| s.abs()).sum();
            slot.0 += (level / channels as f32).min(1.0) as f64;
            slot.1 += 1;
        }
        true
    };
    'packets: loop {
        let packet = demuxer.read()?;
        match &packet {
            Some(packet) if packet.track == track.id => {
                decoder.set_audio_end(demuxer.tracks().iter().find(|t| t.id == track.id).and_then(|t| t.audio_end));
                decoder.decode(&packet.data, packet.pts)?
            }
            Some(_) => continue,
            None => decoder.flush()?,
        }
        while let Some(frame) = decoder.receive() {
            if !add(frame.time, &frame.samples) {
                break 'packets;
            }
        }
        if packet.is_none() {
            break;
        }
    }
    Ok(out)
}
