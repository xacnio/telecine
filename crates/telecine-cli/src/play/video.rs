//! The picture: decoded and handed to the window's painter, each frame when
//! the clock reaches it.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use telecine::{Cue, SubtitleDecoder, SubtitlePiece, Track, TrackKind};

use super::{Packets, Painter, Shared, Subtitle};
use crate::{Result, HNS};

/// A picture this late is skipped, unless nothing was drawn for a while.
const LATE: i64 = HNS / 20;

pub fn run<P: Painter>(mut demuxer: Packets, track: Track, shared: &Shared, target: P::Target) -> Result<()> {
    let TrackKind::Video { codec, .. } = track.kind else { return Err("not a video track".into()) };
    let mut presenter = P::new(target, shared.client_size())?;
    let mut decoder = presenter.decoder(codec)?;
    let mut config = track.config.clone();
    if !config.is_empty() {
        decoder.configure(&config)?;
    }
    let mut version = demuxer.tracks_version();
    let mut generation = 0;
    // Pictures before 0 are only there to decode from, as in a cut that
    // starts between keyframes.
    let mut skip_before = Some(0);
    let (mut flushed, mut ended) = (false, false);
    let mut drawn = Instant::now();
    // The first picture after the start or a seek is drawn even when late.
    let mut first = true;
    let mut last_time: Option<i64> = None;
    // Cues read from the chosen subtitle track, and which track that was;
    // or its pictures and their decoder.
    let mut cues: Vec<Cue> = Vec::new();
    let mut cue_track = None;
    let mut pictures: Vec<Shown> = Vec::new();
    let mut picture_decoder: Option<SubtitleDecoder> = None;
    let paused = || shared.paused.load(Ordering::SeqCst);
    let moved = |generation: u64| shared.generation.load(Ordering::SeqCst) != generation;

    'play: loop {
        if shared.quit.load(Ordering::SeqCst) {
            return Ok(());
        }
        if moved(generation) {
            generation = shared.generation.load(Ordering::SeqCst);
            let target = shared.target.load(Ordering::SeqCst);
            demuxer.seek(target)?;
            decoder.reset();
            skip_before = Some(target);
            (flushed, ended, first, last_time) = (false, false, true, None);
            cues.clear();
            pictures.clear();
            picture_decoder = None;
        }
        let frame = loop {
            if let Some(frame) = decoder.receive() {
                break Some(frame);
            }
            if ended {
                break None;
            }
            if shared.quit.load(Ordering::SeqCst) || moved(generation) {
                continue 'play;
            }
            match demuxer.read(shared)? {
                Some(packet) if packet.track == track.id => {
                    if demuxer.tracks_version() != version {
                        version = demuxer.tracks_version();
                        let now = demuxer.track(track.id).map(|t| t.config);
                        if let Some(now) = now.filter(|c| !c.is_empty() && *c != config) {
                            decoder.configure(&now)?;
                            config = now;
                        }
                    }
                    // A damaged picture is left out; the next keyframe recovers.
                    let _ = decoder.decode(&packet.data, packet.pts);
                }
                Some(packet) => {
                    let chosen = shared.subtitle_track();
                    if chosen.map(|c| c.0) != cue_track {
                        cue_track = chosen.map(|c| c.0);
                        cues.clear();
                        pictures.clear();
                        picture_decoder = None;
                    }
                    if let Some((id, codec)) = chosen
                        && packet.track == id
                    {
                        if codec.is_picture() {
                            if picture_decoder.is_none() {
                                let config = demuxer.track(id).map(|t| t.config).unwrap_or_default();
                                picture_decoder = SubtitleDecoder::new(codec, &config).ok();
                            }
                            // A broken packet shows nothing.
                            if let Some(Ok(Some(image))) = picture_decoder.as_mut().map(|d| d.decode(&packet.data, packet.pts)) {
                                if pictures.len() > 64 {
                                    pictures.drain(..32);
                                }
                                let size = (image.width, image.height);
                                pictures.push(Shown { start: image.start, end: image.end, size, piece: image.flatten() });
                            }
                        } else {
                            keep_cue(&mut cues, &packet, codec);
                        }
                    }
                }
                None if !flushed => {
                    decoder.flush()?;
                    flushed = true;
                }
                None => ended = true,
            }
        };
        let Some(frame) = frame else {
            shared.video_done.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(20));
            continue;
        };
        if let Some(target) = skip_before {
            if frame.time < target - HNS / 100 {
                continue;
            }
            skip_before = None;
        }
        if let Some(last) = last_time.replace(frame.time)
            && (1..HNS).contains(&(frame.time - last))
        {
            shared.frame_length.store(frame.time - last, Ordering::SeqCst);
        }
        let text = shared.subtitle_at(frame.time, &cues);
        let subtitle = match (&text, picture_at(&pictures, frame.time)) {
            (Some(text), _) => Some(Subtitle::Text(text)),
            (None, Some(shown)) => shown.piece.as_ref().map(|piece| Subtitle::Picture { piece, size: shown.size }),
            _ => None,
        };
        let mut shown = false;
        let late = loop {
            if shared.quit.load(Ordering::SeqCst) || moved(generation) {
                continue 'play;
            }
            if shared.resized.swap(false, Ordering::SeqCst) {
                presenter.resize(shared.client_size())?;
                if paused() {
                    presenter.draw(&frame, subtitle)?;
                }
            }
            let now = match shared.clock.now() {
                Some(now) => now,
                None if !shared.has_audio || shared.audio_done.load(Ordering::SeqCst) => {
                    shared.clock.set(frame.time, !paused());
                    frame.time
                }
                // The sound sets the clock once it plays.
                None => {
                    if first && !shown {
                        presenter.draw(&frame, subtitle)?;
                        shared.video_ready.store(generation + 1, Ordering::SeqCst);
                        shown = true;
                    }
                    std::thread::sleep(Duration::from_millis(2));
                    continue;
                }
            };
            // Paused, or the sound waits for this picture before it starts
            // the clock: show it now.
            if first && !shown && (paused() || !shared.clock.running()) {
                presenter.draw(&frame, subtitle)?;
                shared.video_ready.store(generation + 1, Ordering::SeqCst);
                shown = true;
            }
            // One step while paused: this picture, or the next when it's up.
            if paused() && shared.step.load(Ordering::SeqCst) {
                if shown {
                    break None;
                }
                shared.step.store(false, Ordering::SeqCst);
                shared.clock.set(frame.time, false);
                break Some(0);
            }
            let ahead = frame.time - now;
            if ahead <= HNS / 500 {
                break Some(-ahead);
            }
            std::thread::sleep(Duration::from_nanos(ahead.min(HNS / 100) as u64 * 100));
        };
        let Some(late) = late else {
            first = false;
            continue;
        };
        if late > LATE && !first && drawn.elapsed() < Duration::from_millis(100) {
            shared.skipped.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        presenter.draw(&frame, subtitle)?;
        shared.video_ready.store(generation + 1, Ordering::SeqCst);
        shared.drawn.fetch_add(1, Ordering::Relaxed);
        shared.offset.fetch_add(late.abs(), Ordering::Relaxed);
        if !first {
            shared.worst_late.fetch_max(late, Ordering::Relaxed);
        }
        drawn = Instant::now();
        first = false;
    }
}

/// A picture subtitle and when it shows.
struct Shown {
    start: i64,
    end: Option<i64>,
    size: (u32, u32),
    piece: Option<SubtitlePiece>,
}

/// The picture subtitle showing at `time`: the last started, until it ends.
fn picture_at(pictures: &[Shown], time: i64) -> Option<&Shown> {
    pictures.iter().rev().find(|s| s.start <= time).filter(|s| s.end.is_none_or(|end| time < end))
}

/// Draws `piece`, made for a video of `size`, over `canvas`, a picture of
/// `width` x `height` BGRA, scaled with it.
#[cfg(target_os = "linux")]
pub fn blend(canvas: &mut [u8], width: usize, height: usize, piece: &SubtitlePiece, size: (u32, u32)) {
    let (x, y, w, h) = Subtitle::place(piece, size, (0.0, 0.0, width as f64, height as f64));
    let (pw, ph) = (piece.picture.width as usize, piece.picture.height as usize);
    if w < 1.0 || h < 1.0 || pw == 0 || ph == 0 {
        return;
    }
    let (left, top) = (x.round().max(0.0) as usize, y.round().max(0.0) as usize);
    let (right, bottom) = (((x + w).round() as usize).min(width), ((y + h).round() as usize).min(height));
    for row in top..bottom {
        let sy = (((row as f64 + 0.5 - y) / h * ph as f64) as usize).min(ph - 1);
        let line = &mut canvas[row * width * 4..][..width * 4];
        for col in left..right {
            let sx = (((col as f64 + 0.5 - x) / w * pw as f64) as usize).min(pw - 1);
            let src = &piece.picture.pixels[(sy * pw + sx) * 4..][..4];
            let a = src[3] as u32;
            if a == 0 {
                continue;
            }
            let dst = &mut line[col * 4..col * 4 + 3];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = ((s as u32 * a + *d as u32 * (255 - a) + 127) / 255) as u8;
            }
        }
    }
}

/// Keeps a subtitle packet's text as a cue.
fn keep_cue(cues: &mut Vec<Cue>, packet: &telecine::Packet, codec: telecine::SubtitleCodec) {
    let text = telecine::subtitle_text(codec, &packet.data);
    // A cue with no length lasts until the next.
    if let Some(last) = cues.last_mut()
        && last.end == i64::MAX
    {
        last.end = packet.pts;
    }
    if cues.len() > 256 {
        cues.drain(..128);
    }
    if !text.is_empty() {
        let end = if packet.duration > 0 { packet.pts + packet.duration } else { i64::MAX };
        cues.push(Cue { start: packet.pts, end, text });
    }
}

/// The largest rectangle of the picture's shape centred in the window, as
/// x, y, width and height.
pub fn fit(in_w: u32, in_h: u32, out_w: u32, out_h: u32) -> (u32, u32, u32, u32) {
    let (in_w, in_h, out_w, out_h) = (in_w.max(1) as u64, in_h.max(1) as u64, out_w as u64, out_h as u64);
    let (w, h) = if in_w * out_h > out_w * in_h { (out_w, in_h * out_w / in_w) } else { (in_w * out_h / in_h, out_h) };
    let (x, y) = ((out_w - w) / 2, (out_h - h) / 2);
    (x as u32, y as u32, w as u32, h as u32)
}

/// The width a picture shows at, with its pixel aspect ratio.
pub fn shown_width(width: u32, sample_aspect: (u32, u32)) -> u32 {
    let (sar_w, sar_h) = (sample_aspect.0.max(1), sample_aspect.1.max(1));
    (width as u64 * sar_w as u64 / sar_h as u64).max(2) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_the_window() {
        assert_eq!(fit(1920, 1080, 1280, 720), (0, 0, 1280, 720));
        assert_eq!(fit(1000, 1000, 1600, 800), (400, 0, 800, 800));
        assert_eq!(shown_width(720, (16, 11)), 1047);
    }

    fn piece(x: u32, y: u32, colour: [u8; 4]) -> SubtitlePiece {
        SubtitlePiece { x, y, picture: telecine::Picture { width: 2, height: 2, pixels: colour.repeat(4) } }
    }

    #[test]
    fn picks_the_picture_subtitle_showing() {
        let shown = |start, end, piece| Shown { start, end, size: (100, 100), piece };
        let pictures = [shown(10, None, Some(piece(0, 0, [0; 4]))), shown(20, Some(30), Some(piece(1, 1, [0; 4]))), shown(40, None, None)];
        assert!(picture_at(&pictures, 5).is_none());
        assert_eq!(picture_at(&pictures, 15).unwrap().start, 10);
        assert_eq!(picture_at(&pictures, 25).unwrap().start, 20);
        assert!(picture_at(&pictures, 35).is_none());
        assert!(picture_at(&pictures, 45).unwrap().piece.is_none());
    }

    #[test]
    fn places_picture_subtitles() {
        // A 2x2 piece at (10, 20) of a 100x50 video on a picture 200x100 at (5, 7).
        let p = piece(10, 20, [0; 4]);
        assert_eq!(Subtitle::place(&p, (100, 50), (5.0, 7.0, 200.0, 100.0)), (25.0, 47.0, 4.0, 4.0));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn blends_picture_subtitles() {
        let mut canvas = vec![100u8; 8 * 4 * 4];
        // Half see-through red at (2, 1) of a 4x2 video, drawn twice as big.
        blend(&mut canvas, 8, 4, &piece(2, 1, [0, 0, 255, 128]), (4, 2));
        let px = |x: usize, y: usize| &canvas[(y * 8 + x) * 4..][..3];
        assert_eq!(px(0, 0), [100, 100, 100]);
        assert_eq!(px(4, 2), [50, 50, 178]);
        assert_eq!(px(7, 3), [50, 50, 178]);
        assert_eq!(px(3, 2), [100, 100, 100]);
    }
}
