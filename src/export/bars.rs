//! Finding black bars around a video's picture, as letterboxing or
//! pillarboxing leave them.

use std::ops::Range;
use std::path::Path;
use std::time::Duration;

use crate::error::{Error, Result};
use crate::video_reader::VideoReader;
use crate::{Decoder, FrameReader};

/// Frames looked at across the range.
const SAMPLES: u32 = 16;

/// A pixel with a channel above this is picture, not bar.
const DARK: u8 = 32;

/// Finds the part of `source`'s picture inside black bars, looking at
/// frames spread over `range` (all of it by default): `(x, y, width,
/// height)` in the coded pixels, on even numbers, as
/// [`Export::crop`](crate::Export::crop) takes it. A picture without bars,
/// or one black all through, comes back whole.
///
/// ```no_run
/// let (x, y, width, height) = telecine::detect_crop("film.mkv", None)?;
/// telecine::Export::new("film.mkv", "cropped.mp4").crop(x, y, width, height).run(|_| true)?;
/// # Ok::<(), telecine::Error>(())
/// ```
pub fn detect_crop(source: impl AsRef<Path>, range: Option<Range<Duration>>) -> Result<(u32, u32, u32, u32)> {
    let source = source.as_ref();
    let mut video = VideoReader::open(source, Decoder::Auto).or_else(|_| VideoReader::open(source, Decoder::Cpu))?;
    let hns = |d: Duration| (d.as_nanos() / 100) as i64;
    let length = match video.duration() {
        Some(length) => length,
        None => hns(crate::media::probe(source)?.duration),
    };
    let (start, end) = match range {
        Some(range) => (hns(range.start).min(length), hns(range.end).min(length)),
        None => (0, length),
    };
    let mut readback = FrameReader::new();
    let mut size = None;
    // The union of the picture's edges over the frames: left, top, right, bottom.
    let mut found: Option<(u32, u32, u32, u32)> = None;
    for i in 0..SAMPLES {
        let at = start + (end - start).max(0) * (2 * i as i64 + 1) / (2 * SAMPLES as i64);
        if at > 0 {
            video.seek(at)?;
        }
        let mut frame = None;
        while let Some(next) = video.read()? {
            let (time, late) = (next.time, next.time >= at);
            frame = Some(next);
            if late || time >= end {
                break;
            }
        }
        let Some(frame) = frame else { continue };
        let (width, height) = (frame.width, frame.height);
        size.get_or_insert((width, height));
        if size != Some((width, height)) {
            continue;
        }
        let bgra = readback.bgra(&frame, width, height)?;
        if let Some((l, t, r, b)) = edges(bgra, (width as usize, height as usize)) {
            found = Some(match found {
                Some((fl, ft, fr, fb)) => (fl.min(l), ft.min(t), fr.max(r), fb.max(b)),
                None => (l, t, r, b),
            });
        }
    }
    let (width, height) = size.ok_or(Error::Unsupported("the range has no frames".into()))?;
    let Some((left, top, right, bottom)) = found else { return Ok((0, 0, width & !1, height & !1)) };
    // Inward to even numbers.
    let (x, y) = (left.next_multiple_of(2), top.next_multiple_of(2));
    let (right, bottom) = (right & !1, bottom & !1);
    if right < x + 2 || bottom < y + 2 {
        return Ok((0, 0, width & !1, height & !1));
    }
    Ok((x, y, right - x, bottom - y))
}

/// The picture's edges in a BGRA frame, past the black around it: left,
/// top, right and bottom, the last two past the end. None when it is black
/// all through.
fn edges(bgra: &[u8], (width, height): (usize, usize)) -> Option<(u32, u32, u32, u32)> {
    let lit = |p: &[u8; 4]| p[0].max(p[1]).max(p[2]) > DARK;
    let pixels = bgra.as_chunks::<4>().0;
    let mut rows = vec![0u32; height];
    let mut columns = vec![0u32; width];
    for (y, row) in pixels.chunks_exact(width).take(height).enumerate() {
        for (x, p) in row.iter().enumerate() {
            if lit(p) {
                rows[y] += 1;
                columns[x] += 1;
            }
        }
    }
    // A line is picture when more than one in fifty of its pixels, and at
    // least four, are lit, so noise in the bars doesn't count.
    let span = |counts: &[u32], across: usize| {
        let picture = |c: &u32| *c as usize * 50 > across && *c >= 4;
        let first = counts.iter().position(picture)?;
        let last = counts.iter().rposition(picture)?;
        Some((first as u32, last as u32 + 1))
    };
    let (top, bottom) = span(&rows, width)?;
    let (left, right) = span(&columns, height)?;
    Some((left, top, right, bottom))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_picture_inside_bars() {
        let (w, h) = (40usize, 30usize);
        let mut bgra = vec![0u8; w * h * 4];
        for y in 5..25 {
            for x in 3..37 {
                bgra[(y * w + x) * 4..][..4].copy_from_slice(&[90, 120, 60, 255]);
            }
        }
        // Noise in a bar doesn't count.
        bgra[(w + 20) * 4] = 200;
        assert_eq!(edges(&bgra, (w, h)), Some((3, 5, 37, 25)));
        assert_eq!(edges(&vec![0u8; w * h * 4], (w, h)), None);
    }
}
