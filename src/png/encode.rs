//! Writing PNG files: 8-bit RGB, or RGBA when a pixel is see-through, each
//! row's filter chosen by the smallest sum of its residuals; animations as
//! APNG, each frame the rectangle that changed.

use super::{chunk, SIGNATURE};
use crate::animation::Animation;
use crate::error::{Error, Result};

/// Deflate level: greedy matching with short chains, close to zlib's
/// default in size on pictures at a fraction of its time.
const LEVEL: u8 = 3;
/// Largest IDAT chunk written.
const IDAT: usize = 1 << 20;

/// A PNG file of `width` x `height` BGRA pixels.
pub(crate) fn encode(width: u32, height: u32, bgra: &[u8]) -> Result<Vec<u8>> {
    check(width, height, bgra)?;
    let alpha = bgra.as_chunks::<4>().0.iter().any(|p| p[3] != 255);
    let mut out = start(width, height, alpha);
    // sRGB: the pixels are sRGB's, shown as they are.
    chunk(&mut out, b"sRGB", &[0]);
    image(&mut out, b"IDAT", None, bgra, width as usize, alpha);
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

fn check(width: u32, height: u32, bgra: &[u8]) -> Result<()> {
    if width == 0 || height == 0 || width > i32::MAX as u32 || height > i32::MAX as u32 {
        return Err(Error::Unsupported(format!("a {width}x{height} PNG picture")));
    }
    if bgra.len() as u64 != width as u64 * height as u64 * 4 {
        return Err(Error::Unsupported(format!("{} bytes of pixels for a {width}x{height} picture", bgra.len())));
    }
    Ok(())
}

/// The signature and the header.
fn start(width: u32, height: u32, alpha: bool) -> Vec<u8> {
    let mut out = SIGNATURE.to_vec();
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[8, if alpha { 6 } else { 2 }, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &header);
    out
}

/// The pixels filtered, deflated and written as `tag` chunks; fdAT chunks
/// start with their sequence number, counted on in `sequence`.
fn image(out: &mut Vec<u8>, tag: &[u8; 4], mut sequence: Option<&mut u32>, bgra: &[u8], width: usize, alpha: bool) {
    let channels = if alpha { 4 } else { 3 };
    let stride = width * channels;
    let rows = bgra.len() / 4 / width;
    let mut filtered = Vec::with_capacity(rows * (stride + 1));
    let (mut prev, mut cur) = (vec![0u8; stride], vec![0u8; stride]);
    let mut tries: [Vec<u8>; 5] = std::array::from_fn(|_| vec![0u8; stride]);
    for src in bgra.chunks_exact(width * 4) {
        if alpha {
            for (d, s) in cur.as_chunks_mut::<4>().0.iter_mut().zip(src.as_chunks::<4>().0) {
                *d = [s[2], s[1], s[0], s[3]];
            }
        } else {
            for (d, s) in cur.as_chunks_mut::<3>().0.iter_mut().zip(src.as_chunks::<4>().0) {
                *d = [s[2], s[1], s[0]];
            }
        }
        let best = choose(&cur, &prev, channels, &mut tries);
        filtered.push(best as u8);
        filtered.extend_from_slice(&tries[best]);
        std::mem::swap(&mut prev, &mut cur);
    }
    let data = crate::zlib::compress(&filtered, LEVEL);
    for part in data.chunks(IDAT) {
        match sequence.as_deref_mut() {
            Some(n) => {
                let mut body = n.to_be_bytes().to_vec();
                body.extend_from_slice(part);
                *n += 1;
                chunk(out, tag, &body);
            }
            None => chunk(out, tag, part),
        }
    }
}

/// Fills `tries` with the row under each filter and gives the one whose
/// residuals, as signed bytes, add up smallest.
fn choose(row: &[u8], up: &[u8], step: usize, tries: &mut [Vec<u8>; 5]) -> usize {
    let [none, sub, upper, average, paeth] = tries;
    none.copy_from_slice(row);
    let cost = |v: u8| (v as i8).unsigned_abs() as u32;
    let mut sums = [0u32; 5];
    // The first pixel has nothing to its left.
    let first = step.min(row.len());
    for i in 0..first {
        let (x, b) = (row[i], up[i]);
        sub[i] = x;
        upper[i] = x.wrapping_sub(b);
        average[i] = x.wrapping_sub(b / 2);
        paeth[i] = x.wrapping_sub(b);
        sums[1] += cost(sub[i]);
        sums[2] += cost(upper[i]);
        sums[3] += cost(average[i]);
        sums[4] += cost(paeth[i]);
    }
    let n = row.len() - first;
    let (x, a, b, c) = (&row[first..], &row[..n], &up[first..], &up[..n]);
    let (sub, upper, average, paeth) = (&mut sub[first..], &mut upper[first..], &mut average[first..], &mut paeth[first..]);
    for i in 0..n {
        let s = x[i].wrapping_sub(a[i]);
        let u = x[i].wrapping_sub(b[i]);
        let v = x[i].wrapping_sub(((a[i] as u16 + b[i] as u16) / 2) as u8);
        let p = x[i].wrapping_sub(predict(a[i], b[i], c[i]));
        (sub[i], upper[i], average[i], paeth[i]) = (s, u, v, p);
        sums[1] += cost(s);
        sums[2] += cost(u);
        sums[3] += cost(v);
        sums[4] += cost(p);
    }
    sums[0] = row.iter().map(|&v| cost(v)).sum();
    (0..5).min_by_key(|&k| sums[k]).unwrap_or(0)
}

#[inline(always)]
fn predict(a: u8, b: u8, c: u8) -> u8 {
    let (ia, ib, ic) = (a as i16, b as i16, c as i16);
    let (pa, pb, pc) = ((ib - ic).abs(), (ia - ic).abs(), (ia + ib - 2 * ic).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// An animation as an APNG file, or a plain PNG file when it has one frame.
/// Each frame after the first keeps only the rectangle that changed, and
/// frames that change nothing make the one before them last longer.
pub(crate) fn encode_animation(animation: &Animation) -> Result<Vec<u8>> {
    let (width, height) = (animation.width, animation.height);
    let first = animation.frames.first().ok_or_else(|| Error::Unsupported("an empty animation".into()))?;
    if animation.frames.len() == 1 {
        return encode(width, height, &first.pixels);
    }
    check(width, height, &first.pixels)?;
    let alpha = animation.frames.iter().any(|f| f.pixels.as_chunks::<4>().0.iter().any(|p| p[3] != 255));
    let (w, h) = (width as usize, height as usize);
    // Rectangles that changed: x, y, width and height, how long each shows,
    // and its frame.
    let mut parts: Vec<(Rect, std::time::Duration, usize)> = Vec::new();
    for (n, frame) in animation.frames.iter().enumerate() {
        let rect = match parts.last() {
            None => Some((0, 0, w, h)),
            Some(_) => changed(&animation.frames[n - 1].pixels, &frame.pixels, w, h),
        };
        match (rect, parts.last_mut()) {
            (None, Some(last)) => last.1 += frame.duration,
            (rect, _) => parts.push((rect.unwrap_or((0, 0, w, h)), frame.duration, n)),
        }
    }
    let mut out = start(width, height, alpha);
    let mut control = Vec::with_capacity(8);
    control.extend_from_slice(&(parts.len() as u32).to_be_bytes());
    control.extend_from_slice(&(animation.loops as u32).to_be_bytes());
    chunk(&mut out, b"acTL", &control);
    chunk(&mut out, b"sRGB", &[0]);
    let mut sequence = 0u32;
    for (k, &((x, y, pw, ph), duration, n)) in parts.iter().enumerate() {
        let (num, den) = match duration.as_millis() {
            ms @ 0..=65535 => (ms as u16, 1000u16),
            ms => ((ms / 10).min(65535) as u16, 100),
        };
        let mut fc = Vec::with_capacity(26);
        for v in [sequence, pw as u32, ph as u32, x as u32, y as u32] {
            fc.extend_from_slice(&v.to_be_bytes());
        }
        fc.extend_from_slice(&num.to_be_bytes());
        fc.extend_from_slice(&den.to_be_bytes());
        // Dispose: none; blend: source.
        fc.extend_from_slice(&[0, 0]);
        chunk(&mut out, b"fcTL", &fc);
        sequence += 1;
        let pixels = &animation.frames[n].pixels;
        if k == 0 {
            image(&mut out, b"IDAT", None, pixels, w, alpha);
        } else {
            let part: Vec<u8> = (y..y + ph).flat_map(|row| pixels[(row * w + x) * 4..(row * w + x + pw) * 4].iter().copied()).collect();
            image(&mut out, b"fdAT", Some(&mut sequence), &part, pw, alpha);
        }
    }
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// x, y, width and height.
type Rect = (usize, usize, usize, usize);

/// The smallest rectangle holding every pixel that differs, if any does.
fn changed(before: &[u8], after: &[u8], w: usize, h: usize) -> Option<Rect> {
    let row = |y: usize| before[y * w * 4..(y + 1) * w * 4] != after[y * w * 4..(y + 1) * w * 4];
    let top = (0..h).find(|&y| row(y))?;
    let bottom = (top..h).rev().find(|&y| row(y)).unwrap_or(top);
    let column = |x: usize| (top..=bottom).any(|y| before[(y * w + x) * 4..][..4] != after[(y * w + x) * 4..][..4]);
    let left = (0..w).find(|&x| column(x)).unwrap_or(0);
    let right = (left..w).rev().find(|&x| column(x)).unwrap_or(left);
    Some((left, top, right - left + 1, bottom - top + 1))
}
