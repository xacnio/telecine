//! Probing, thumbnails, animations and waveforms on Windows: the crate's
//! own demuxer and decoders, as on macOS and Linux, then Media Foundation
//! for files they don't read, such as ASF, or codecs they don't
//! decode.

use std::ops::Range;
use std::path::Path;
use std::time::Duration;

use windows::Win32::Media::MediaFoundation::*;
use windows::core::GUID;

use super::{
    container_of, fragmented_duration, portable, rate_of, track_names, AudioInfo, Columns, MediaInfo, Ticks, VideoInfo,
};
use crate::clock::HNS_PER_SEC;
use crate::error::{Error, Result};
use crate::image::Picture;
use crate::mf;
use crate::nvdec::{Decoder, NvdecReader};
use crate::reader::{self, Reader, StreamDesc, StreamKind};

/// The crate's own reading, or Media Foundation's where that fails.
fn either<T>(own: impl FnOnce() -> Result<T>, media: impl FnOnce() -> Result<T>) -> Result<T> {
    own().or_else(|first| media().map_err(|second| both(&first, &second)))
}

/// Why neither the crate nor Media Foundation read a file.
fn both(own: &Error, media: &Error) -> Error {
    Error::Unsupported(format!("{}; Media Foundation: {}", reason(own), reason(media)))
}

fn reason(err: &Error) -> String {
    match err {
        Error::Unsupported(why) => why.clone(),
        err => err.to_string(),
    }
}

/// Reads what `path` holds without decoding it.
pub fn probe(path: impl AsRef<Path>) -> Result<MediaInfo> {
    let path = path.as_ref();
    match portable::probe(path) {
        Ok(info) if info.video.is_some() => Ok(info),
        // Video the demuxer has no codec for, as in AVI or ASF.
        Ok(info) => Ok(media_probe(path).ok().filter(|media| media.video.is_some()).unwrap_or(info)),
        Err(first) => media_probe(path).map_err(|second| both(&first, &second)),
    }
}

/// [`probe`] through Media Foundation.
fn media_probe(path: &Path) -> Result<MediaInfo> {
    mf::com_any();
    let reader = Reader::open(path)?;
    let mut duration = length(path, &reader).unwrap_or(0).max(0);
    // Media Foundation misreads fragmented MP4 without an `mehd`.
    if let Some(fragmented) = fragmented_duration(path) {
        duration = duration.max(fragmented);
    }
    let size = std::fs::metadata(path).map_err(Error::Io)?.len();
    let container = container_of(path);
    let names = track_names(path);
    let streams = reader.streams();
    let mut info = MediaInfo {
        duration: Duration::from_nanos(duration as u64 * 100),
        bitrate: if duration > 0 { (size as u128 * 8 * HNS_PER_SEC as u128 / duration as u128) as u64 } else { 0 },
        ..Default::default()
    };
    let mut audio_index = 0;
    for stream in &streams {
        match stream.kind {
            StreamKind::Video { width, height, fps } if info.video.is_none() => {
                let (width, height) = reader.display_size(stream.index).unwrap_or((width, height));
                // Matroska files often carry no frame rate, or a wrong one.
                let fps = match fps {
                    (num, den) if den > 0 && num > 0 && container != "matroska" && container != "webm" => {
                        num as f64 / den as f64
                    }
                    _ => frame_rate(&reader, stream.index).unwrap_or(0.0),
                };
                // A rate above the whole file's comes from a misread duration.
                let bitrate = Some(stream.bitrate as u64).filter(|&b| b <= info.bitrate).unwrap_or(0);
                info.video = Some(VideoInfo { codec: codec_name(&stream.subtype), width, height, fps, bitrate });
            }
            StreamKind::Audio { channels, sample_rate } => {
                info.audio.push(AudioInfo {
                    codec: codec_name(&stream.subtype),
                    channels,
                    sample_rate,
                    bitrate: stream.bitrate as u64,
                    name: names.get(audio_index).cloned().flatten().or_else(|| reader.stream_name(stream.index)),
                });
                audio_index += 1;
            }
            _ => {}
        }
    }
    info.container = container;
    Ok(info)
}

/// Saves the frame shown at `at` (the first frame if `at` is past the end) as
/// a `width` pixels wide picture, keeping the aspect ratio. The format follows
/// `out`'s extension: `.jpg`, `.png` or `.bmp`.
/// The GPU's decoder decodes it, or the CPU's where the GPU has none.
pub fn thumbnail(path: impl AsRef<Path>, at: Duration, width: u32, out: impl AsRef<Path>) -> Result<()> {
    thumbnail_with(path.as_ref(), at, width, Decoder::Auto)?.save(out.as_ref())
}

pub(crate) fn thumbnail_with(path: &Path, at: Duration, width: u32, decoder: Decoder) -> Result<Picture> {
    match decoder {
        Decoder::Auto => {
            let own = || portable::thumbnail_with(path, at, width, decoder);
            either(own, || media_thumbnail_with(path, at, width, decoder))
        }
        Decoder::D3d11va | Decoder::Cpu => portable::thumbnail_with(path, at, width, decoder),
        Decoder::MediaFoundation | Decoder::Nvdec => media_thumbnail_with(path, at, width, decoder),
    }
}

/// A thumbnail read by Media Foundation, and decoded by it or a GPU
/// decoder where it has none.
fn media_thumbnail_with(path: &Path, at: Duration, width: u32, decoder: Decoder) -> Result<Picture> {
    mf::com_any();
    let reader = Reader::open(path)?;
    let stream = video_stream(&reader)?;
    let (source_width, source_height) = match stream.kind {
        StreamKind::Video { width, height, .. } => shown_size(path, &reader, stream.index, (width, height)),
        _ => unreachable!(),
    };
    let width = width.max(2);
    let height = ((width as u64 * source_height as u64 + source_width as u64 / 2) / source_width.max(1) as u64).max(2) as u32;
    let duration = length(path, &reader).unwrap_or(i64::MAX);
    let target = (at.as_nanos() / 100) as i64;
    let target = if target >= duration { 0 } else { target };
    let late = first_shown(path);
    let media = || media_thumbnail(reader, stream.index, (width, height), target, late);
    let gpu_decoder = |kind| gpu_thumbnail(path, (width, height), target, late, kind);
    match decoder {
        Decoder::MediaFoundation => media(),
        Decoder::Nvdec | Decoder::D3d11va | Decoder::Cpu => gpu_decoder(decoder),
        Decoder::Auto => media().or_else(|first| {
            gpu_decoder(Decoder::Auto)
                .map_err(|second| Error::Unsupported(format!("no decoder for the video: {first}; {second}")))
        }),
    }
}

/// The size a video stream shows at: its picture without the encoder's
/// padding, wider or narrower for pixels that aren't square.
fn shown_size(path: &Path, reader: &Reader, stream: u32, stored: (u32, u32)) -> (u32, u32) {
    let (width, height) = reader.display_size(stream).unwrap_or(stored);
    match reader.pixel_aspect(stream).or_else(|| sps_aspect(path)) {
        Some((num, den)) => (((width as u64 * num as u64 + den as u64 / 2) / den as u64).max(2) as u32, height),
        None => (width, height),
    }
}

/// The width and height of the pixels of `path`'s video, when they aren't square.
pub(crate) fn pixel_aspect(path: &Path) -> Option<(u32, u32)> {
    let reader = Reader::open(path).ok()?;
    reader.pixel_aspect(video_stream(&reader).ok()?.index).or_else(|| sps_aspect(path))
}

/// H.264's pixel shape from its SPS, where Media Foundation reads none, as
/// from Matroska.
fn sps_aspect(path: &Path) -> Option<(u32, u32)> {
    use crate::{TrackKind, VideoCodec};
    let mut demuxer = crate::demuxer::open_demuxer(path).ok()?;
    let h264 = |t: &&crate::Track| matches!(t.kind, TrackKind::Video { codec: VideoCodec::H264, .. });
    let track = demuxer.tracks().iter().find(h264)?.clone();
    let mut units = crate::demuxer::config_units(VideoCodec::H264, &track.config);
    if units.is_empty() {
        // MPEG-TS keeps it in the stream.
        let first = std::iter::from_fn(|| demuxer.read().ok().flatten()).take(64).find(|p| p.track == track.id)?;
        units = crate::bitstream::nal_units(&first.data).map(<[u8]>::to_vec).collect();
    }
    let sps = units.iter().filter(|n| crate::h264::nal_type(n) == crate::h264::SPS).find_map(|n| crate::h264::sps(n))?;
    let (num, den) = sps.1.sample_aspect;
    (num > 0 && den > 0 && num != den).then_some((num, den))
}

/// The time Media Foundation gives the first frame shown, 100 ns: the
/// earliest of the first video samples, which come in decoding order. Frame
/// times count from it, as on macOS and Linux; Media Foundation applies no
/// MP4 edit list or Matroska codec delay, and starts MPEG-TS times at its
/// first clock reference.
pub(crate) fn first_shown(path: &Path) -> i64 {
    let first = || -> Result<i64> {
        let reader = Reader::open(path)?;
        let stream = video_stream(&reader)?.index;
        reader.select(&[stream])?;
        let mut first: Option<i64> = None;
        for _ in 0..32 {
            let Some(sample) = reader.read(stream)? else { break };
            // Some splitters give samples without a time, such as MPEG-2 video's.
            if unsafe { sample.sample.GetSampleTime() }.is_ok() {
                first = Some(first.map_or(sample.time, |f| f.min(sample.time)));
            }
        }
        Ok(first.unwrap_or(0))
    };
    first().unwrap_or(0)
}

/// How long `path` plays, 100 ns. Media Foundation's length of an MPEG
/// transport or program stream runs between clock references, so the
/// crate's demuxer measures those.
fn length(path: &Path, reader: &Reader) -> Option<i64> {
    if matches!(container_of(path).as_str(), "mpegts" | "mpeg") {
        let file = std::fs::File::open(path).ok()?;
        if let Some(duration) = crate::Demuxer::open(std::io::BufReader::new(file)).ok().and_then(|d| d.duration()) {
            return Some(duration);
        }
    }
    reader.duration()
}

fn media_thumbnail(reader: Reader, stream: u32, (width, height): (u32, u32), target: i64, late: i64) -> Result<Picture> {
    reader.select(&[stream])?;
    reader.video_as_bgra(stream, width, height)?;
    if target > 0 {
        seek_before(&reader, stream, target + late)?;
    }
    // Decode from the keyframe up to the frame on screen at `target`.
    let mut shown = None;
    while let Some(frame) = reader.read(stream)? {
        let late = frame.time - late > target + HNS_PER_SEC / 1000;
        if late && shown.is_some() {
            break;
        }
        shown = Some(frame);
        if late {
            break;
        }
    }
    let frame = shown.ok_or(Error::Unsupported("the video has no frames".into()))?;
    let mut pixels = reader::bytes(&frame.sample)?;
    let stride = pixels.len() / height as usize;
    if stride != width as usize * 4 {
        pixels = pixels.chunks(stride).flat_map(|row| row[..width as usize * 4].to_vec()).collect();
    }
    // The decoder leaves the fourth byte undefined.
    for pixel in pixels.chunks_mut(4) {
        pixel[3] = 255;
    }
    Ok(Picture { width, height, pixels })
}

/// Seeks so that reading `stream` on comes to the frame shown at `target`.
/// Media Foundation lands loosely in MPEG program and transport streams,
/// sometimes past the point asked for, and refuses points past the length
/// it reckons, which can be short: it steps back until it lands before.
fn seek_before(reader: &Reader, stream: u32, target: i64) -> Result<()> {
    let limit = reader.duration().unwrap_or(i64::MAX);
    let mut at = target.min(limit - HNS_PER_SEC / 10).max(0);
    loop {
        reader.seek(at)?;
        if at == 0 {
            return Ok(());
        }
        let first = loop {
            match reader.read(stream)? {
                Some(frame) if unsafe { frame.sample.GetSampleTime() }.is_ok() => break Some(frame.time),
                Some(_) => {}
                None => break None,
            }
        };
        if first.is_some_and(|first| first <= target) {
            return reader.seek(at);
        }
        at = (at - HNS_PER_SEC).max(0);
    }
}

/// The frame on screen at `target`, decoded and scaled by the GPU or CPU
/// decoders.
fn gpu_thumbnail(path: &Path, size: (u32, u32), target: i64, origin: i64, kind: Decoder) -> Result<Picture> {
    let mut reader = NvdecReader::open(path, None, size, kind)?;
    if target > 0 {
        reader.seek(target + origin)?;
    }
    let mut shown = None;
    while let Some(frame) = reader.read()? {
        let late = frame.time - origin > target + HNS_PER_SEC / 1000;
        if late && shown.is_some() {
            break;
        }
        shown = Some(Picture { width: frame.width, height: frame.height, pixels: frame.bgra() });
        if late {
            break;
        }
    }
    shown.ok_or(Error::Unsupported("the video has no frames".into()))
}

/// Tiles `columns` x `rows` frames from evenly through the video into one
/// picture at most `width` pixels wide, in reading order, and saves it to `out`
/// (`.jpg`, `.png` or `.bmp`): a contact sheet, or the sprites of a seek bar's
/// previews.
pub fn thumbnail_sheet(path: impl AsRef<Path>, columns: u32, rows: u32, width: u32, out: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let duration = either(
        || portable::length(path),
        || {
            mf::com_any();
            Ok(length(path, &Reader::open(path)?).unwrap_or(0).max(0))
        },
    )?;
    super::sheet(duration, (columns, rows), width, out.as_ref(), |at, tile| thumbnail_with(path, at, tile, Decoder::Auto))
}

/// Saves `range` of the video (all of it without one) as a looping animated
/// GIF `width` pixels wide at `fps` frames a second (at most 50), with no
/// sound. One palette serves every frame, dithered in a fixed pattern so
/// still parts stay still; each frame keeps only what changed. When `out`
/// ends in `.webp` it is an animated WebP instead, lossy at quality 90,
/// each frame also keeping only what changed. Frames are held in memory
/// until they are encoded, so keep it short: past 1 GB of frames it fails.
pub fn animation(path: impl AsRef<Path>, range: Option<Range<Duration>>, width: u32, fps: u32, out: impl AsRef<Path>) -> Result<()> {
    let (path, out) = (path.as_ref(), out.as_ref());
    either(
        || portable::animation(path, range.clone(), width, fps, out),
        || media_animation(path, range.clone(), width, fps, out),
    )
}

/// [`animation`] through Media Foundation, and a GPU decoder where it has none.
fn media_animation(path: &Path, range: Option<Range<Duration>>, width: u32, fps: u32, out: &Path) -> Result<()> {
    mf::com_any();
    let fps = fps.clamp(1, 50);
    let reader = Reader::open(path)?;
    let stream = video_stream(&reader)?;
    let (source_width, source_height) = match stream.kind {
        StreamKind::Video { width, height, .. } => shown_size(path, &reader, stream.index, (width, height)),
        _ => unreachable!(),
    };
    let width = width.clamp(2, u16::MAX as u32) & !1;
    let height = (((width as u64 * source_height as u64 + source_width as u64 / 2) / source_width.max(1) as u64).max(2) as u32)
        .min(u16::MAX as u32)
        & !1;
    let duration = length(path, &reader).unwrap_or(i64::MAX);
    let (start, end) = match &range {
        Some(range) => ((range.start.as_nanos() / 100) as i64, ((range.end.as_nanos() / 100) as i64).min(duration)),
        None => (0, duration),
    };
    if end <= start {
        return Err(Error::Unsupported("an empty range".into()));
    }
    // The frame on screen at each tick of the output's clock.
    let mut ticks = Ticks::new((start, end), fps, width as usize * height as usize * 4);
    let mut each = |time: i64, bgra: Vec<u8>| ticks.push(time, bgra);
    let late = first_shown(path);
    let media = |each: &mut dyn FnMut(i64, Vec<u8>) -> Result<bool>| -> Result<()> {
        reader.select(&[stream.index])?;
        reader.video_as_bgra(stream.index, width, height)?;
        if start > 0 {
            seek_before(&reader, stream.index, start + late)?;
        }
        while let Some(frame) = reader.read(stream.index)? {
            let mut pixels = reader::bytes(&frame.sample)?;
            let stride = pixels.len() / height as usize;
            if stride != width as usize * 4 {
                pixels = pixels.chunks(stride).flat_map(|row| row[..width as usize * 4].to_vec()).collect();
            }
            if !each(frame.time - late, pixels)? {
                break;
            }
        }
        Ok(())
    };
    let gpu = |each: &mut dyn FnMut(i64, Vec<u8>) -> Result<bool>| -> Result<()> {
        let mut reader = NvdecReader::open(path, None, (width, height), Decoder::Auto)?;
        if start > 0 {
            reader.seek(start + late)?;
        }
        while let Some(frame) = reader.read()? {
            if !each(frame.time - late, frame.bgra())? {
                break;
            }
        }
        Ok(())
    };
    let decoded = std::cell::Cell::new(false);
    let mut counting = |time: i64, bgra: Vec<u8>| {
        decoded.set(true);
        each(time, bgra)
    };
    if let Err(first) = media(&mut counting) {
        if decoded.get() {
            return Err(first);
        }
        gpu(&mut counting).map_err(|second| Error::Unsupported(format!("no decoder for the video: {first}; {second}")))?;
    }
    let frames = ticks.finish()?;
    super::save_animation(frames, (width, height), fps, out)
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
    let (path, out) = (path.as_ref(), out.as_ref());
    either(
        || portable::waveform(path, range.clone(), width, height, out),
        || media_waveform(path, range.clone(), width, height, out),
    )
}

/// [`waveform`] through Media Foundation.
fn media_waveform(path: &Path, range: Option<Range<Duration>>, width: u32, height: u32, out: &Path) -> Result<()> {
    mf::com_any();
    let (stream, duration) = {
        let reader = Reader::open(path)?;
        let stream = reader
            .streams()
            .into_iter()
            .find(|s| matches!(s.kind, StreamKind::Audio { .. }))
            .ok_or(Error::Unsupported("the file has no audio".into()))?;
        (stream.index, length(path, &reader).unwrap_or(0))
    };
    let (start, end) = match &range {
        Some(range) => ((range.start.as_nanos() / 100) as i64, (range.end.as_nanos() / 100) as i64),
        None => (0, duration),
    };
    if end <= start || width == 0 {
        return Err(Error::Unsupported("an empty range".into()));
    }
    let columns = Columns { start, end, width };
    super::draw_waveform(columns, height, out, |slice| {
        mf::com_any();
        levels(path, stream, &columns, slice)
    })
}

/// The summed mean channel level and the sample count of each of `columns`.
fn levels(path: &Path, stream: u32, map: &Columns, columns: Range<u32>) -> Result<Vec<(f64, u64)>> {
    let reader = Reader::open(path)?;
    reader.select(&[stream])?;
    let (channels, rate) = reader.audio_as_float(stream)?;
    let channels = channels.max(1) as usize;
    let from = map.time_of(columns.start);
    if from > 0 {
        reader.seek(from)?;
    }
    let to_samples = |t: i64| (t as i128 * rate as i128 / HNS_PER_SEC as i128) as i64;
    let (first, total) = (to_samples(map.start), to_samples(map.end) - to_samples(map.start));
    let total = total.max(1);
    let (lo, hi) = (to_samples(from) - first, to_samples(map.time_of(columns.end)) - first);
    let mut out = vec![(0f64, 0u64); columns.len()];
    while let Some(decoded) = reader.read(stream)? {
        let at = to_samples(decoded.time) - first;
        if at >= hi {
            break;
        }
        reader::with_data(&decoded.sample, |data| {
            for (n, frame) in data.chunks_exact(4 * channels).enumerate() {
                let index = at + n as i64;
                if index < lo {
                    continue;
                }
                if index >= hi {
                    break;
                }
                let column = (index as i128 * map.width as i128 / total as i128) as usize;
                let Some(slot) = out.get_mut(column.wrapping_sub(columns.start as usize)) else { continue };
                let level: f32 =
                    frame.as_chunks::<4>().0.iter().map(|&s| f32::from_le_bytes(s).abs()).sum();
                slot.0 += (level / channels as f32).min(1.0) as f64;
                slot.1 += 1;
            }
        })?;
    }
    Ok(out)
}

fn video_stream(reader: &Reader) -> Result<StreamDesc> {
    reader
        .streams()
        .into_iter()
        .find(|s| matches!(s.kind, StreamKind::Video { .. }))
        .ok_or(Error::Unsupported("the file has no video".into()))
}

/// Frame rate from the first compressed frames' times.
fn frame_rate(reader: &Reader, stream: u32) -> Option<f64> {
    reader.select(&[stream]).ok()?;
    let mut times = Vec::new();
    while times.len() < 240 {
        match reader.read(stream) {
            Ok(Some(frame)) => times.push(frame.time),
            _ => break,
        }
    }
    rate_of(times)
}

fn codec_name(subtype: &GUID) -> String {
    let known = [
        (MFVideoFormat_H264, "h264"),
        (MFVideoFormat_HEVC, "hevc"),
        (MFVideoFormat_AV1, "av1"),
        (MFVideoFormat_VP80, "vp8"),
        (MFVideoFormat_VP90, "vp9"),
        (MFVideoFormat_MPEG2, "mpeg2video"),
        (MFVideoFormat_MPG1, "mpeg1video"),
        (MFVideoFormat_MJPG, "mjpeg"),
        (MFAudioFormat_AAC, "aac"),
        (MFAudioFormat_Opus, "opus"),
        (MFAudioFormat_MP3, "mp3"),
        // Layers 1 and 2.
        (MFAudioFormat_MPEG, "mp2"),
        (MFAudioFormat_FLAC, "flac"),
        // FLAC from MP4.
        (GUID::from_u128(0x664c6143_767a_494d_b478_f29d25dc9037), "flac"),
        (MFAudioFormat_PCM, "pcm"),
        (MFAudioFormat_Float, "pcm"),
    ];
    if let Some((_, name)) = known.iter().find(|(guid, _)| guid == subtype) {
        return name.to_string();
    }
    if crate::nvdec::codec_of(subtype) == Some(crate::VideoCodec::ProRes) {
        return "prores".to_string();
    }
    // Most subtypes are a fourcc in the first field.
    let bytes = subtype.data1.to_le_bytes();
    if bytes.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        String::from_utf8_lossy(&bytes).trim().to_ascii_lowercase()
    } else {
        format!("{:#x}", subtype.data1)
    }
}
