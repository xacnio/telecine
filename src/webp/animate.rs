//! Animated WebP files (RFC 9649 section 2.7): each frame keeps only the
//! rectangle that changed, laid over the one before with alpha blending
//! when that is exact, or replacing it.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::animation::Animation;
use crate::error::{Error, Result};

/// A frame to write: its rectangle on the canvas, pixels and time.
struct Part {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    /// Blended over the canvas rather than replacing it.
    blend: bool,
    bgra: Vec<u8>,
    millis: u64,
}

/// Side of the squares a lossy frame redraws whole.
const BLOCK: usize = 8;

/// How far a lossy frame may drift from what is shown before a pixel counts
/// as changed, in steps of each channel.
fn tolerance(quality: u8) -> u8 {
    1 + (100 - quality.min(100)) / 8
}

/// An animation as an animated WebP, each frame lossy at `quality` or
/// lossless at 100. A single frame makes a still picture.
pub(crate) fn encode(animation: &Animation, quality: u8) -> Result<Vec<u8>> {
    let (w, h) = (animation.width as usize, animation.height as usize);
    if w == 0 || h == 0 || w > super::MAX_SIDE as usize || h > super::MAX_SIDE as usize {
        return Err(Error::Unsupported(format!("WebP pictures are 1 to {} pixels a side", super::MAX_SIDE)));
    }
    if animation.frames.is_empty() {
        return Err(Error::Unsupported("an animation without frames".into()));
    }
    if let Some(frame) = animation.frames.iter().find(|f| f.pixels.len() != w * h * 4) {
        return Err(Error::Unsupported(format!("a frame of {} bytes in a {w}x{h} animation", frame.pixels.len())));
    }
    if animation.frames.len() == 1 {
        let pixels = &animation.frames[0].pixels;
        return match quality {
            100.. => super::lossless(w as u32, h as u32, pixels),
            _ => super::lossy(w as u32, h as u32, pixels, quality),
        };
    }
    let parts = changes(animation, quality);
    let encoded = encode_parts(&parts, quality)?;

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF\0\0\0\0WEBP");
    let alpha = parts.iter().any(|p| p.bgra.as_chunks::<4>().0.iter().any(|px| px[3] != 255));
    let mut header = [0u8; 10];
    header[0] = 0x02 | if alpha { 0x10 } else { 0 };
    header[4..7].copy_from_slice(&(w as u32 - 1).to_le_bytes()[..3]);
    header[7..10].copy_from_slice(&(h as u32 - 1).to_le_bytes()[..3]);
    chunk(&mut out, b"VP8X", &header);
    // A see-through background, and the loop count.
    let mut anim = [0u8; 6];
    anim[4..].copy_from_slice(&animation.loops.to_le_bytes());
    chunk(&mut out, b"ANIM", &anim);
    for (part, data) in parts.iter().zip(&encoded) {
        let mut body = Vec::with_capacity(16 + data.len());
        for v in [part.x / 2, part.y / 2, part.width - 1, part.height - 1, part.millis.min(0xff_ffff) as usize] {
            body.extend_from_slice(&(v as u32).to_le_bytes()[..3]);
        }
        body.push(if part.blend { 0 } else { 0x02 });
        body.extend_from_slice(data);
        chunk(&mut out, b"ANMF", &body);
    }
    let size = u32::try_from(out.len() - 8).map_err(|_| Error::Unsupported("an animation too large for a WebP file".into()))?;
    out[4..8].copy_from_slice(&size.to_le_bytes());
    Ok(out)
}

fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(tag);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        out.push(0);
    }
}

/// The part of each frame that changed from what is shown. Frames that
/// change nothing make the one before them last longer.
fn changes(animation: &Animation, quality: u8) -> Vec<Part> {
    let (w, h) = (animation.width as usize, animation.height as usize);
    let tolerance = if quality >= 100 { 0 } else { tolerance(quality) };
    // What each pixel of the canvas shows, as the source it was drawn from.
    let mut shown = vec![0u8; w * h * 4];
    let mut changed = vec![false; w * h];
    let mut parts: Vec<Part> = Vec::new();
    // Times in microseconds, rounded to milliseconds so the total stays on time.
    let (mut elapsed, mut written) = (0u128, 0u64);
    for frame in &animation.frames {
        elapsed += frame.duration.as_micros();
        let until = ((elapsed + 500) / 1000) as u64;
        let millis = until - written;
        written = until;
        let src = &frame.pixels;
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (a, b) = (&src[i * 4..i * 4 + 4], &shown[i * 4..i * 4 + 4]);
                let same = (a[3] == 0 && b[3] == 0) || (a[3] == b[3] && (0..3).all(|c| a[c].abs_diff(b[c]) <= tolerance));
                changed[i] = !same;
                if !same {
                    (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
                }
            }
        }
        if x1 <= x0 {
            if let Some(last) = parts.last_mut() {
                last.millis += millis;
                continue;
            }
            (x0, y0, x1, y1) = (0, 0, 1, 1);
        }
        // Offsets are even.
        let (x0, y0) = (x0 & !1, y0 & !1);
        // Lossy frames redraw whole blocks: lone pixels among see-through
        // ones code badly.
        if tolerance > 0 {
            for by in (y0..y1).step_by(BLOCK) {
                for bx in (x0..x1).step_by(BLOCK) {
                    let (ex, ey) = ((bx + BLOCK).min(x1), (by + BLOCK).min(y1));
                    if (by..ey).any(|y| changed[y * w + bx..y * w + ex].contains(&true)) {
                        for y in by..ey {
                            changed[y * w + bx..y * w + ex].fill(true);
                        }
                    }
                }
            }
        }
        // Only opaque pixels come out of blending exactly as they are.
        let blend = (y0..y1).all(|y| (x0..x1).all(|x| !changed[y * w + x] || src[(y * w + x) * 4 + 3] == 255));
        let mut bgra = Vec::with_capacity((x1 - x0) * (y1 - y0) * 4);
        for y in y0..y1 {
            for x in x0..x1 {
                let i = y * w + x;
                let px = &src[i * 4..i * 4 + 4];
                if blend && !changed[i] {
                    bgra.extend_from_slice(&[0; 4]);
                    continue;
                }
                let px = if px[3] == 0 { [0; 4] } else { [px[0], px[1], px[2], px[3]] };
                bgra.extend_from_slice(&px);
                shown[i * 4..i * 4 + 4].copy_from_slice(&px);
            }
        }
        parts.push(Part { x: x0, y: y0, width: x1 - x0, height: y1 - y0, blend, bgra, millis });
    }
    parts
}

/// Each part's chunks, encoded side by side on the machine's cores.
fn encode_parts(parts: &[Part], quality: u8) -> Result<Vec<Vec<u8>>> {
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(parts.len()).max(1);
    let mut results: Vec<Option<Result<Vec<u8>>>> = (0..parts.len()).map(|_| None).collect();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(part) = parts.get(i) else { break };
                        done.push((i, encode_part(part, quality)));
                    }
                    done
                })
            })
            .collect();
        for worker in workers {
            for (i, result) in worker.join().unwrap_or_default() {
                results[i] = Some(result);
            }
        }
    });
    results.into_iter().map(|r| r.unwrap_or(Err(Error::Stopped("a WebP encoding thread")))).collect()
}

/// A frame's chunks: VP8L, or ALPH and VP8. A lossy frame of few colours
/// is tried lossless too, and the smaller kept.
fn encode_part(part: &Part, quality: u8) -> Result<Vec<u8>> {
    let (w, h) = (part.width as u32, part.height as u32);
    let lossless = || -> Result<Vec<u8>> {
        let mut out = Vec::new();
        chunk(&mut out, b"VP8L", &super::vp8l_bitstream(w, h, &part.bgra)?);
        Ok(out)
    };
    if quality >= 100 {
        return lossless();
    }
    let lossy = match super::vp8::lossy_chunks(w, h, &part.bgra, quality) {
        Ok((alpha, frame)) => {
            let mut out = Vec::new();
            if let Some(alpha) = alpha {
                chunk(&mut out, b"ALPH", &alpha);
            }
            chunk(&mut out, b"VP8 ", &frame);
            out
        }
        // Too large for a lossy frame.
        Err(_) => return lossless(),
    };
    let mut colours = std::collections::HashSet::new();
    let few = part.bgra.as_chunks::<4>().0.iter().all(|px| {
        colours.insert(*px);
        colours.len() <= 256
    });
    if few {
        let exact = lossless()?;
        if exact.len() <= lossy.len() {
            return Ok(exact);
        }
    }
    Ok(lossy)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::animation::AnimationFrame as Frame;

    /// A moving square over a gradient, with see-through corners that come and go.
    fn moving(w: usize, h: usize, count: usize, alpha: bool) -> Animation {
        let frames = (0..count)
            .map(|k| {
                let mut pixels = Vec::with_capacity(w * h * 4);
                for y in 0..h {
                    for x in 0..w {
                        let inside = (k * 3..k * 3 + w / 3).contains(&x) && (k..k + h / 2).contains(&y);
                        let corner = alpha && x < 4 && y < 4 && k % 2 == 1;
                        let px = match (inside, corner) {
                            (_, true) => [0, 0, 0, 0],
                            (true, _) => [30, 200, 90, 255],
                            _ => [(x * 255 / w) as u8, (y * 255 / h) as u8, 120, if alpha && y == h - 1 { 128 } else { 255 }],
                        };
                        pixels.extend_from_slice(&px);
                    }
                }
                Frame { pixels, duration: Duration::from_millis(40 + 20 * (k as u64 % 2)) }
            })
            .collect();
        Animation { width: w as u32, height: h as u32, frames, loops: 2 }
    }

    #[test]
    fn lossless_animations_come_back_exactly() {
        for &(w, h, n, alpha) in &[(1, 1, 2, false), (9, 7, 3, true), (64, 40, 8, true), (33, 17, 5, false)] {
            let animation = moving(w, h, n, alpha);
            let file = encode(&animation, 100).unwrap();
            let back = crate::webp::decode(&file, usize::MAX).unwrap();
            assert_eq!((back.width, back.height, back.loops), (w as u32, h as u32, 2));
            // Frames that change nothing join the one before.
            let mut expected: Vec<Frame> = Vec::new();
            for f in &animation.frames {
                match expected.last_mut() {
                    Some(last) if last.pixels == f.pixels => last.duration += f.duration,
                    _ => expected.push(f.clone()),
                }
            }
            assert_eq!(back.frames.len(), expected.len(), "{w}x{h}");
            for (a, b) in expected.iter().zip(&back.frames) {
                assert_eq!(a.duration, b.duration);
                assert_eq!(a.pixels, b.pixels, "{w}x{h}");
            }
        }
    }

    #[test]
    fn lossy_animations_come_back_close() {
        let animation = moving(96, 64, 6, true);
        let file = encode(&animation, 80).unwrap();
        let back
 = crate::webp::decode(&file, usize::MAX).unwrap();
        assert_eq!(back.frames.len(), 6);
        for (a, b) in animation.frames.iter().zip(&back.frames) {
            assert_eq!(a.duration, b.duration);
            let (mut sum, mut n) = (0u64, 0u64);
            for (p, q) in a.pixels.as_chunks::<4>().0.iter().zip(b.pixels.as_chunks::<4>().0) {
                assert_eq!(p[3], q[3]);
                if p[3] > 0 {
                    sum += (0..3).map(|c| p[c].abs_diff(q[c]) as u64).sum::<u64>();
                    n += 3;
                }
            }
            assert!(sum as f64 / (n as f64) < 6.0, "{}", sum as f64 / n as f64);
        }
    }

    #[test]
    fn one_frame_is_a_still_picture() {
        let animation = moving(20, 10, 1, false);
        let file = encode(&animation, 100).unwrap();
        assert_eq!(&file[12..16], b"VP8L");
        let back = crate::webp::decode(&file, usize::MAX).unwrap();
        assert_eq!(back.frames[0].pixels, animation.frames[0].pixels);
    }
}
