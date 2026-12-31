//! GIF decoding (GIF87a and GIF89a): LZW, global and local colour tables,
//! interlacing, see-through colours, disposal, delays and the NETSCAPE2.0
//! loop count. Frames come out whole, each laid over what came before.

use std::time::Duration;

use crate::animation::{Animation, AnimationFrame as Frame};
use crate::error::{Error, Result};

/// Largest canvas taken, in pixels.
const MAX_PIXELS: usize = 1 << 28;

fn broken(why: &str) -> Error {
    Error::Unsupported(format!("a broken GIF file: {why}"))
}

/// Reads through a GIF's bytes; running out ends the file.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn byte(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes([self.byte()?, self.byte()?]))
    }

    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let b = self.data.get(self.pos..self.pos + n)?;
        self.pos += n;
        Some(b)
    }

    /// A colour table of `2 << bits` entries.
    fn table(&mut self, bits: u8) -> Option<Vec<[u8; 3]>> {
        let n = 2usize << bits;
        Some(self.bytes(n * 3)?.as_chunks::<3>().0.to_vec())
    }

    /// Data sub-blocks up to their terminator, joined. Whether the
    /// terminator was there.
    fn blocks(&mut self, out: &mut Vec<u8>) -> bool {
        loop {
            let Some(n) = self.byte() else { return false };
            if n == 0 {
                return true;
            }
            match self.bytes(n as usize) {
                Some(b) => out.extend_from_slice(b),
                None => {
                    out.extend_from_slice(&self.data[self.pos.min(self.data.len())..]);
                    self.pos = self.data.len();
                    return false;
                }
            }
        }
    }
}

/// The graphic control extension's settings for the next image.
#[derive(Clone, Copy, Default)]
struct Control {
    disposal: u8,
    delay: u16,
    transparent: Option<u8>,
}

/// Decodes up to `max_frames` frames of a GIF.
pub(crate) fn decode(data: &[u8], max_frames: usize) -> Result<Animation> {
    let mut r = Reader { data, pos: 0 };
    let header = r.bytes(6).ok_or_else(|| broken("too short"))?;
    if !header.starts_with(b"GIF8") || header[5] != b'a' {
        return Err(Error::Unsupported("not a GIF file".into()));
    }
    let short = || broken("too short");
    let mut width = r.u16().ok_or_else(short)? as usize;
    let mut height = r.u16().ok_or_else(short)? as usize;
    let flags = r.byte().ok_or_else(short)?;
    let _background = r.byte().ok_or_else(short)?;
    let _aspect = r.byte().ok_or_else(short)?;
    let global = if flags & 0x80 != 0 { r.table(flags & 7).ok_or_else(short)? } else { Vec::new() };

    let mut frames: Vec<Frame> = Vec::new();
    let mut canvas: Vec<u8> = Vec::new();
    let mut loops = 1u16;
    let mut control = Control::default();
    // What the frame before asks to be done once it has been shown.
    let mut dispose: Option<(u8, [usize; 4], Option<Vec<u8>>)> = None;
    let mut codes = Vec::new();
    let mut indices = Vec::new();
    while frames.len() < max_frames {
        let Some(block) = r.byte() else { break };
        match block {
            0x21 => {
                let Some(label) = r.byte() else { break };
                let mut body = Vec::new();
                let whole = r.blocks(&mut body);
                match label {
                    0xF9 if body.len() >= 4 => {
                        control = Control {
                            disposal: (body[0] >> 2) & 7,
                            delay: u16::from_le_bytes([body[1], body[2]]),
                            transparent: (body[0] & 1 == 1).then_some(body[3]),
                        };
                    }
                    0xFF if body.len() >= 14 && (&body[..11] == b"NETSCAPE2.0" || &body[..11] == b"ANIMEXTS1.0") && body[11] == 1 => {
                        // Repeats after the first showing, 0 for ever.
                        loops = match u16::from_le_bytes([body[12], body[13]]) {
                            0 => 0,
                            n => n.saturating_add(1),
                        };
                    }
                    _ => {}
                }
                if !whole {
                    break;
                }
            }
            0x2C => {
                let Some(head) = r.bytes(9) else { break };
                let left = u16::from_le_bytes([head[0], head[1]]) as usize;
                let top = u16::from_le_bytes([head[2], head[3]]) as usize;
                let (w, h) = (u16::from_le_bytes([head[4], head[5]]) as usize, u16::from_le_bytes([head[6], head[7]]) as usize);
                let flags = head[8];
                let local = if flags & 0x80 != 0 {
                    match r.table(flags & 7) {
                        Some(t) => Some(t),
                        None => break,
                    }
                } else {
                    None
                };
                let Some(min_size) = r.byte() else { break };
                codes.clear();
                let whole = r.blocks(&mut codes);
                if canvas.is_empty() {
                    // A screen of no size takes the first image's.
                    if width == 0 || height == 0 {
                        (width, height) = (left + w, top + h);
                    }
                    if width == 0 || height == 0 {
                        return Err(broken("an empty picture"));
                    }
                    if width * height > MAX_PIXELS {
                        return Err(Error::Unsupported("a GIF too large to decode".into()));
                    }
                    canvas = vec![0u8; width * height * 4];
                }
                indices.clear();
                // A stream cut short leaves the rest of the image undrawn.
                let _ = lzw(&codes, min_size, w * h, &mut indices);
                if let Some((disposal, [x0, y0, x1, y1], saved)) = dispose.take() {
                    match (disposal, saved) {
                        (2, _) => {
                            for y in y0..y1 {
                                canvas[(y * width + x0) * 4..(y * width + x1) * 4].fill(0);
                            }
                        }
                        (3, Some(saved)) => canvas = saved,
                        _ => {}
                    }
                }
                let saved = (control.disposal == 3).then(|| canvas.clone());
                let palette = local.as_ref().unwrap_or(&global);
                let rows: Vec<usize> = if flags & 0x40 != 0 {
                    [(0, 8), (4, 8), (2, 4), (1, 2)].iter().flat_map(|&(start, step)| (start..h).step_by(step)).collect()
                } else {
                    (0..h).collect()
                };
                for (n, &row) in rows.iter().enumerate() {
                    let y = top + row;
                    if y >= height {
                        continue;
                    }
                    let line = indices.get(n * w..((n + 1) * w).min(indices.len())).unwrap_or_default();
                    for (k, &index) in line.iter().enumerate() {
                        let x = left + k;
                        if x >= width || control.transparent == Some(index) {
                            continue;
                        }
                        if let Some(c) = palette.get(index as usize) {
                            canvas[(y * width + x) * 4..][..4].copy_from_slice(&[c[2], c[1], c[0], 255]);
                        }
                    }
                }
                let rect = [left.min(width), top.min(height), (left + w).min(width), (top + h).min(height)];
                dispose = Some((control.disposal, rect, saved));
                if !crate::animation::fits(frames.len() + 1, canvas.len()) {
                    return Err(Error::Unsupported("an animation too long to hold in memory".into()));
                }

                frames.push(Frame { pixels: canvas.clone(), duration: Duration::from_millis(control.delay as u64 * 10) });
                control = Control::default();
                if !whole {
                    break;
                }
            }
            // The trailer, or anything else: the end.
            _ => break,
        }
    }
    if frames.is_empty() {
        return Err(broken("no image"));
    }
    Ok(Animation { width: width as u32, height: height as u32, frames, loops })
}

/// Decodes LZW `codes` of `min_size` bit symbols into `out`, at most `n` of
/// them. An error leaves what was decoded before it.
pub(super) fn lzw(codes: &[u8], min_size: u8, n: usize, out: &mut Vec<u8>) -> std::result::Result<(), &'static str> {
    if !(1..=8).contains(&min_size) {
        return Err("bad code size");
    }
    let min_size = min_size as u32;
    let clear = 1u16 << min_size;
    let end = clear + 1;
    // Each code's previous code, first and last symbols, and length.
    let mut prefix = [0u16; 4096];
    let mut firsts = [0u8; 4096];
    let mut suffix = [0u8; 4096];
    let mut length = [0u16; 4096];
    for c in 0..clear {
        firsts[c as usize] = c as u8;
        suffix[c as usize] = c as u8;
        length[c as usize] = 1;
    }
    let mut next = end + 1;
    let mut size = min_size + 1;
    let mut previous: Option<u16> = None;
    let (mut acc, mut bits, mut pos) = (0u32, 0u32, 0usize);
    let mut string = [0u8; 4096];
    out.reserve(n);
    while out.len() < n {
        while bits < size {
            let Some(&b) = codes.get(pos) else { return Err("the image data ends early") };
            acc |= (b as u32) << bits;
            bits += 8;
            pos += 1;
        }
        let code = (acc & ((1 << size) - 1)) as u16;
        acc >>= size;
        bits -= size;
        if code == clear {
            next = end + 1;
            size = min_size + 1;
            previous = None;
            continue;
        }
        if code == end {
            break;
        }
        let Some(prev) = previous else {
            if code >= clear {
                return Err("a code before its entry");
            }
            out.push(code as u8);
            previous = Some(code);
            continue;
        };
        // The new entry: the previous string and the first symbol of this one.
        let known = code < next;
        if !known && code != next {
            return Err("a code before its entry");
        }
        let first = firsts[if known { code } else { prev } as usize];
        if next < 4096 {
            prefix[next as usize] = prev;
            firsts[next as usize] = firsts[prev as usize];

            suffix[next as usize] = first;
            length[next as usize] = length[prev as usize] + 1;
            next += 1;
            if next == 1 << size && size < 12 {
                size += 1;
            }
        }
        let len = length[code as usize] as usize;
        let mut c = code;
        for slot in string[..len].iter_mut().rev() {
            *slot = suffix[c as usize];
            c = prefix[c as usize];
        }
        let take = len.min(n - out.len());
        out.extend_from_slice(&string[..take]);
        previous = Some(code);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broken_files_fail_without_panicking() {
        let frames = (0..4)
            .map(|k| Frame {
                pixels: (0..30 * 20).flat_map(|i: usize| [(i * 3 + k) as u8, (i % 7 * 30) as u8, 9, if i.is_multiple_of(11) { 0 } else { 255 }]).collect(),
                duration: Duration::from_millis(40),
            })
            .collect();
        let file = super::super::encode(&Animation { width: 30, height: 20, frames, loops: 0 }).unwrap();
        for cut in 0..file.len() {
            let _ = decode(&file[..cut], usize::MAX);
        }
        let mut state = 0x9e37_79b9u32;
        for round in 0..3000 {
            let mut data = file.clone();
            for _ in 0..1 + round % 6 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let at = (state >> 8) as usize % data.len();
                data[at] ^= (state >> 24) as u8 | 1;
            }
            let _ = decode(&data, usize::MAX);
        }
        for len in 0..80 {
            let mut data: Vec<u8> = b"GIF89a".to_vec();
            data.extend((0..len).map(|i| (i * 53 + len) as u8));
            let _ = decode(&data, usize::MAX);
        }
    }

    #[test]
    fn interlaced_rows_and_disposal() {
        // A 2-colour 1x9 interlaced image, then a frame that restores the background.
        let mut file = b"GIF89a".to_vec();
        file.extend_from_slice(&[1, 0, 9, 0, 0x80, 0, 0]);
        file.extend_from_slice(&[0, 0, 0, 255, 255, 255]);
        file.extend_from_slice(&[0x21, 0xF9, 4, 2 << 2, 7, 0, 0, 0]);
        file.extend_from_slice(&[0x2C, 0, 0, 0, 0, 1, 0, 9, 0, 0x40]);
        // Rows in interlaced order 0, 8, 4, 2, 6, 1, 3, 5, 7: white for the first pass.
        let rows = [1u8, 1, 0, 0, 0, 0, 0, 0, 0];
        let mut lzw = super::super::Lzw::new();
        let codes = lzw.encode(&rows, 2);
        file.push(2);
        file.push(codes.len() as u8);
        file.extend_from_slice(&codes);
        file.push(0);
        file.extend_from_slice(&[0x2C, 0, 0, 4, 0, 1, 0, 1, 0, 0]);
        let codes = lzw.encode(&[1], 2);
        file.push(2);
        file.push(codes.len() as u8);
        file.extend_from_slice(&codes);
        file.extend_from_slice(&[0, 0x3B]);
        let gif = decode(&file, usize::MAX).unwrap();
        assert_eq!((gif.width, gif.height, gif.loops, gif.frames.len()), (1, 9, 1, 2));
        let white = |f: &Frame| (0..9).filter(|&y| f.pixels[y * 4] == 255).collect::<Vec<_>>();
        assert_eq!(white(&gif.frames[0]), [0, 8]);
        assert_eq!(gif.frames[0].duration, Duration::from_millis(70));
        // The first frame is cleared to see-through, then row 4 drawn.
        assert_eq!(white(&gif.frames[1]), [4]);
        assert_eq!(gif.frames[1].pixels[3], 0);
    }
}
