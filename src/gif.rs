//! Animated GIF: one palette for the whole animation, ordered dithering,
//! which keeps still parts still, and only the changed part of each frame.
//! Animations of few enough colours keep them exactly. The decoder is in
//! [`decode`].

use std::collections::HashMap;
use std::io::Write;

use crate::animation::Animation;
use crate::error::{Error, Result};

mod decode;

pub(crate) use decode::decode;

/// The palette slot left free for "unchanged" in frames after the first.
const CLEAR: u8 = 255;

/// Colours for a set of frames, by median cut over all their pixels, or
/// exactly the colours an animation has.
pub(crate) struct Palette {
    colours: Vec<[u8; 3]>,
    /// Nearest colour for each 6-bit-per-channel colour, filled as needed.
    nearest: Vec<u8>,
    /// The index of each colour, when the palette holds every colour drawn.
    exact: Option<HashMap<[u8; 3], u8>>,
}

/// 8x8 Bayer matrix, 0 to 63.
const BAYER: [[u8; 8]; 8] = [
    [0, 32, 8, 40, 2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44, 4, 36, 14, 46, 6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [3, 35, 11, 43, 1, 33, 9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47, 7, 39, 13, 45, 5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
];

/// A histogram of 5-bit-per-channel colours.
pub(crate) struct Histogram(Vec<u32>);

impl Histogram {
    pub fn new() -> Self {
        Self(vec![0; 1 << 15])
    }

    /// Counts BGRA pixels, leaving out the see-through ones.
    pub fn add(&mut self, bgra: &[u8]) {
        for px in bgra.as_chunks::<4>().0.iter().filter(|px| px[3] >= 128) {
            let key = (px[2] as usize >> 3) << 10 | (px[1] as usize >> 3) << 5 | px[0] as usize >> 3;
            self.0[key] = self.0[key].saturating_add(1);
        }
    }

    /// Up to 255 colours (the last slot stays free).
    pub fn palette(&self) -> Palette {
        // Each bin as (r, g, b, count), in 5-bit steps.
        let bins: Vec<([u8; 3], u64)> = self
            .0
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n > 0)
            .map(|(key, &n)| ([(key >> 10) as u8, (key >> 5 & 31) as u8, (key & 31) as u8], n as u64))
            .collect();
        let mut boxes: Vec<Vec<([u8; 3], u64)>> = if bins.is_empty() { Vec::new() } else { vec![bins] };
        while boxes.len() < CLEAR as usize {
            // The box with the most pixels times its widest side.
            let score = |b: &Vec<([u8; 3], u64)>| {
                let (_, range) = widest(b);
                b.iter().map(|(_, n)| n).sum::<u64>() * range as u64
            };
            let Some((at, _)) = boxes.iter().enumerate().filter(|(_, b)| b.len() > 1).max_by_key(|(_, b)| score(b)) else {
                break;
            };
            let mut b = boxes.swap_remove(at);
            let (axis, _) = widest(&b);
            b.sort_unstable_by_key(|(c, _)| c[axis]);
            let total: u64 = b.iter().map(|(_, n)| n).sum();
            let mut seen = 0;
            let mut cut = 1;
            for (i, (_, n)) in b.iter().enumerate() {
                seen += n;
                if seen * 2 >= total {
                    cut = (i + 1).clamp(1, b.len() - 1);
                    break;
                }
            }
            let rest = b.split_off(cut);
            boxes.push(b);
            boxes.push(rest);
        }
        let colours = boxes
            .iter()
            .map(|b| {
                let total: u64 = b.iter().map(|(_, n)| n).sum::<u64>().max(1);
                let mean = |i: usize| {
                    let sum: u64 = b.iter().map(|(c, n)| (c[i] as u64 * 8 + 4) * n).sum();
                    (sum / total).min(255) as u8
                };
                [mean(0), mean(1), mean(2)]
            })
            .collect();
        Palette { colours, nearest: vec![u8::MAX; 1 << 18], exact: None }
    }
}

/// The channel with the widest spread in a box, and that spread.
fn widest(b: &[([u8; 3], u64)]) -> (usize, u8) {
    (0..3)
        .map(|i| {
            let lo = b.iter().map(|(c, _)| c[i]).min().unwrap_or(0);
            let hi = b.iter().map(|(c, _)| c[i]).max().unwrap_or(0);
            (i, hi - lo)
        })
        .max_by_key(|&(_, range)| range)
        .unwrap_or((0, 0))
}

impl Palette {
    /// Every colour the frames draw, when they draw at most 255 (one slot
    /// stays free for see-through).
    pub fn exact<'a>(frames: impl IntoIterator<Item = &'a [u8]>) -> Option<Palette> {
        let mut index = HashMap::new();
        let mut colours = Vec::new();
        for frame in frames {
            for px in frame.as_chunks::<4>().0.iter().filter(|px| px[3] >= 128) {
                let c = [px[2], px[1], px[0]];
                if let std::collections::hash_map::Entry::Vacant(slot) = index.entry(c) {
                    if colours.len() == CLEAR as usize {
                        return None;
                    }
                    slot.insert(colours.len() as u8);
                    colours.push(c);
                }
            }
        }
        Some(Palette { colours, nearest: Vec::new(), exact: Some(index) })
    }

    /// Bits of the colour table: room for every colour and the free slot.
    fn bits(&self) -> u8 {
        match self.exact {
            Some(_) => (usize::BITS - self.colours.len().leading_zeros()).clamp(1, 8) as u8,
            None => 8,
        }
    }

    /// The slot that draws nothing.
    fn clear(&self) -> u8 {
        match self.exact {
            Some(_) => self.colours.len() as u8,
            None => CLEAR,
        }
    }

    /// The entries of the colour table, unused ones black.
    pub fn table(&self) -> Vec<[u8; 3]> {
        let mut table = vec![[0; 3]; 1 << self.bits()];
        table[..self.colours.len()].copy_from_slice(&self.colours);
        table
    }

    fn index(&mut self, r: u8, g: u8, b: u8) -> u8 {
        if let Some(exact) = &self.exact {
            return exact.get(&[r, g, b]).copied().unwrap_or(0);
        }
        let key = (r as usize >> 2) << 12 | (g as usize >> 2) << 6 | b as usize >> 2;
        if self.nearest[key] == u8::MAX {
            let (r, g, b) = ((r | 2) as i32, (g | 2) as i32, (b | 2) as i32);
            let distance = |c: &[u8; 3]| {
                let (dr, dg, db) = (c[0] as i32 - r, c[1] as i32 - g, c[2] as i32 - b);
                // Green counts most, blue least, roughly as the eye does.
                3 * dr * dr + 4 * dg * dg + 2 * db * db
            };
            self.nearest[key] =
                self.colours.iter().enumerate().min_by_key(|(_, c)| distance(c)).map_or(0, |(i, _)| i as u8);
        }
        self.nearest[key]
    }
}

/// Writes the frames of an animation.
pub(crate) struct GifWriter<W: Write> {
    out: W,
    width: u16,
    height: u16,
    palette: Palette,
    /// The slot that draws nothing.
    clear: u8,
    /// The source colour each pixel was last drawn from, the index drawn,
    /// and whether anything is drawn there.
    shown: Vec<[u8; 3]>,
    indices: Vec<u8>,
    drawn: Vec<bool>,
    first: bool,
    /// The frame waiting for its delay, which grows while frames don't change.
    pending: Option<Pending>,
    lzw: Lzw,
}

struct Pending {
    rect: Rect,
    part: Vec<u8>,
    delay: u32,
    /// Cleared to see-through once shown, so the next frame can show see-through pixels.
    restore: bool,
}

#[derive(Clone, Copy)]
struct Rect {
    x: u16,
    y: u16,
    width: u16,
    height: u16,
}

impl<W: Write> GifWriter<W> {
    /// Writes the header of a `width` x `height` animation that loops.
    pub fn new(out: W, width: u16, height: u16, palette: Palette) -> std::io::Result<Self> {
        Self::with_loops(out, width, height, palette, Some(0))
    }

    /// Writes the header of an animation that repeats `repeats` times after
    /// the first, for ever at 0, or plays once without a count.
    pub fn with_loops(mut out: W, width: u16, height: u16, palette: Palette, repeats: Option<u16>) -> std::io::Result<Self> {
        out.write_all(b"GIF89a")?;
        out.write_all(&width.to_le_bytes())?;
        out.write_all(&height.to_le_bytes())?;
        // A global table, 8 bits of colour resolution.
        let bits = palette.bits();
        out.write_all(&[0xF0 | (bits - 1), 0, 0])?;
        for c in palette.table() {
            out.write_all(&c)?;
        }
        if let Some(repeats) = repeats {
            out.write_all(&[0x21, 0xFF, 11])?;
            out.write_all(b"NETSCAPE2.0")?;
            out.write_all(&[3, 1])?;
            out.write_all(&repeats.to_le_bytes())?;
            out.write_all(&[0])?;
        }
        let pixels = width as usize * height as usize;
        Ok(Self {
            out,
            width,
            height,
            clear: palette.clear(),
            palette,
            shown: vec![[0; 3]; pixels],
            indices: vec![0; pixels],
            drawn: vec![false; pixels],
            first: true,
            pending: None,
            lzw: Lzw::new(),
        })
    }

    /// Adds a BGRA frame shown for `centiseconds`. Pixels less than half
    /// opaque are see-through.
    pub fn frame(&mut self, bgra: &[u8], centiseconds: u32) -> std::io::Result<()> {
        let (w, h) = (self.width as usize, self.height as usize);
        let exact = self.palette.exact.is_some();
        let px = |i: usize| -> &[u8] { &bgra[i * 4..i * 4 + 4] };
        // Pixels that turn see-through need what is drawn under them cleared:
        // the frame before is cleared over a rectangle that covers them.
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if self.drawn[i] && px(i)[3] < 128 {
                    (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
                }
            }
        }
        if x1 > x0
            && let Some(pending) = &mut self.pending
        {
            let old = pending.rect;
            let rect = Rect {
                x: (old.x as usize).min(x0) as u16,
                y: (old.y as usize).min(y0) as u16,
                width: ((old.x + old.width) as usize).max(x1) as u16 - (old.x as usize).min(x0) as u16,
                height: ((old.y + old.height) as usize).max(y1) as u16 - (old.y as usize).min(y0) as u16,
            };
            let mut part = vec![self.clear; rect.width as usize * rect.height as usize];
            for row in 0..old.height as usize {
                let at = (old.y - rect.y) as usize + row;
                let from = row * old.width as usize;
                let to = at * rect.width as usize + (old.x - rect.x) as usize;
                part[to..to + old.width as usize].copy_from_slice(&pending.part[from..from + old.width as usize]);
            }
            for y in rect.y as usize..(rect.y + rect.height) as usize {
                self.drawn[y * w + rect.x as usize..y * w + (rect.x + rect.width) as usize].fill(false);
            }
            *pending = Pending { rect, part, delay: pending.delay, restore: true };
        }
        let mut out = vec![self.clear; w * h];
        let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let p = px(i);
                if p[3] < 128 {
                    continue;
                }
                let source = [p[2], p[1], p[0]];
                let index = if exact {
                    if self.drawn[i] && source == self.shown[i] {
                        continue;
                    }
                    self.palette.index(source[0], source[1], source[2])
                } else {
                    // Close enough to what is shown: leave it, so noise doesn't flicker.
                    if self.drawn[i] && source.iter().zip(&self.shown[i]).all(|(&a, &b)| a.abs_diff(b) <= 4) {
                        continue;
                    }
                    let threshold = BAYER[y & 7][x & 7] as i32 - 32;
                    let dither = |c: u8| (c as i32 + threshold * 3 / 8).clamp(0, 255) as u8;
                    let index = self.palette.index(dither(source[0]), dither(source[1]), dither(source[2]));
                    if self.drawn[i] && index == self.indices[i] {
                        continue;
                    }
                    index
                };
                self.shown[i] = source;
                self.indices[i] = index;
                self.drawn[i] = true;
                out[i] = index;
                (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x + 1), y1.max(y + 1));
            }
        }
        if self.first {
            (x0, y0, x1, y1) = (0, 0, w, h);
        }
        if x1 <= x0 {
            match &mut self.pending {
                // Nothing changed: the previous frame stays longer.
                Some(pending) if !pending.restore => {
                    pending.delay += centiseconds;
                    return Ok(());
                }
                // A frame that only clears: one see-through pixel.
                _ => (x0, y0, x1, y1) = (0, 0, 1, 1),
            }
        }
        let rect = Rect { x: x0 as u16, y: y0 as u16, width: (x1 - x0) as u16, height: (y1 - y0) as u16 };
        let mut part = Vec::with_capacity(rect.width as usize * rect.height as usize);
        for row in out[y0 * w..y1 * w].chunks_exact(w) {
            part.extend_from_slice(&row[x0..x1]);
        }
        self.flush()?;
        self.pending = Some(Pending { rect, part, delay: centiseconds, restore: false });
        self.first = false;
        Ok(())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        let Some(Pending { rect, part, delay, restore }) = self.pending.take() else { return Ok(()) };
        let transparent = !(rect.x == 0 && rect.y == 0 && rect.width == self.width && rect.height == self.height)
            || part.contains(&self.clear);
        // Graphic control: keep the frame under the next one or clear it,
        // its delay, the see-through slot.
        let delay = delay.min(u16::MAX as u32) as u16;
        let disposal = if restore { 2 } else { 1 };
        self.out.write_all(&[0x21, 0xF9, 4, disposal << 2 | transparent as u8])?;
        self.out.write_all(&delay.to_le_bytes())?;
        self.out.write_all(&[self.clear, 0])?;
        self.out.write_all(&[0x2C])?;
        for v in [rect.x, rect.y, rect.width, rect.height] {
            self.out.write_all(&v.to_le_bytes())?;
        }
        let code_size = self.palette.bits().max(2);
        self.out.write_all(&[0, code_size])?;
        let data = self.lzw.encode(&part, code_size as u32);
        for block in data.chunks(255) {
            self.out.write_all(&[block.len() as u8])?;
            self.out.write_all(block)?;
        }
        self.out.write_all(&[0])
    }

    /// Writes the last frame and the trailer.
    pub fn finish(mut self) -> std::io::Result<W> {
        self.flush()?;
        self.out.write_all(&[0x3B])?;
        self.out.flush()?;
        Ok(self.out)
    }
}

/// An animation as a GIF: its exact colours when it has at most 255,
/// otherwise 255 by median cut, dithered. Pixels less than half opaque are
/// see-through. Times are kept to the hundredth of a second, frames that
/// don't change make the one before them last longer.
pub(crate) fn encode(animation: &Animation) -> Result<Vec<u8>> {
    let (width, height) = (animation.width, animation.height);
    if width == 0 || height == 0 || width > u16::MAX as u32 || height > u16::MAX as u32 {
        return Err(Error::Unsupported("GIF animations are 1 to 65535 pixels a side".into()));
    }
    let palette = match Palette::exact(animation.frames.iter().map(|f| &f.pixels[..])) {
        Some(palette) => palette,
        None => {
            let mut histogram = Histogram::new();
            for frame in &animation.frames {
                histogram.add(&frame.pixels);
            }
            histogram.palette()
        }
    };
    // GIF counts repeats after the first showing.
    let repeats = match animation.loops {
        0 => Some(0),
        1 => None,
        n => Some(n - 1),
    };
    let mut gif = GifWriter::with_loops(Vec::new(), width as u16, height as u16, palette, repeats).map_err(Error::Io)?;
    // Hundredths of a second, rounded so the total stays on time.
    let (mut elapsed, mut written) = (0u128, 0u128);
    for frame in &animation.frames {
        elapsed += frame.duration.as_millis();
        let until = (elapsed + 5) / 10;
        gif.frame(&frame.pixels, (until - written).min(u32::MAX as u128) as u32).map_err(Error::Io)?;
        written = until;
    }
    gif.finish().map_err(Error::Io)
}

/// GIF's LZW, as Go's `compress/lzw` writes it.
struct Lzw {
    /// Code for (prefix code, byte), valid while its generation is current.
    table: Vec<(u16, u16)>,
    generation: u16,
}

impl Lzw {
    fn new() -> Self {
        Self { table: vec![(0, 0); 4096 * 256], generation: 0 }
    }

    fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.table.fill((0, 0));
            self.generation = 1;
        }
    }

    /// Codes for symbols of `code_size` bits, 2 to 8.
    fn encode(&mut self, data: &[u8], code_size: u32) -> Vec<u8> {
        let clear_code: u32 = 1 << code_size;
        let end: u32 = clear_code + 1;
        const MAX: u32 = 4095;
        let mut out = Vec::new();
        let (mut bits, mut count) = (0u32, 0u32);
        let mut width = code_size + 1;
        let mut put = |code: u32, width: u32, out: &mut Vec<u8>| {
            bits |= code << count;
            count += width;
            while count >= 8 {
                out.push(bits as u8);
                bits >>= 8;
                count -= 8;
            }
        };
        self.reset();
        put(clear_code, width, &mut out);
        let (mut hi, mut overflow) = (end, 1 << width);
        let Some((&first, rest)) = data.split_first() else {
            put(end, width, &mut out);
            if count > 0 {
                out.push(bits as u8);
            }
            return out;
        };
        let mut code = first as u32;
        for &byte in rest {
            let key = (code as usize) << 8 | byte as usize;
            let (value, generation) = self.table[key];
            if generation == self.generation {
                code = value as u32;
                continue;
            }
            put(code, width, &mut out);
            code = byte as u32;
            hi += 1;
            if hi == overflow {
                width += 1;
                overflow <<= 1;
            }
            if hi == MAX {
                put(clear_code, width, &mut out);
                width = code_size + 1;
                hi = end;
                overflow = 1 << width;
                self.reset();
                continue;
            }
            self.table[key] = (hi as u16, self.generation);
        }
        put(code, width, &mut out);
        hi += 1;
        if hi == overflow {
            width += 1;
        }
        if hi == MAX {
            put(clear_code, width, &mut out);
            width = code_size + 1;
        }
        put(end, width, &mut out);
        if count > 0 {
            out.push(bits as u8);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::animation::AnimationFrame as Frame;

    #[test]
    fn lzw_round_trips() {
        let mut lzw = Lzw::new();
        let mut state = 1u32;
        // Noise to fill the table past 4096 codes, then runs.
        let mut data: Vec<u8> = (0..200_000)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
                (state >> 16) as u8
            })
            .collect();
        data.extend(std::iter::repeat_n(7u8, 50_000));
        data.extend((0..50_000).map(|i| (i % 5) as u8));
        let decode = |codes: &[u8], size: u8, n: usize| {
            let mut out = Vec::new();
            decode::lzw(codes, size, n, &mut out).unwrap();
            out
        };
        assert_eq!(decode(&lzw.encode(&data, 8), 8, data.len()), data);
        assert_eq!(decode(&lzw.encode(&[1], 8), 8, 1), vec![1]);
        assert_eq!(decode(&lzw.encode(&[], 8), 8, 0), Vec::<u8>::new());
        for size in 2..8u8 {
            let small: Vec<u8> = data.iter().map(|&b| b & ((1 << size) - 1)).collect();
            assert_eq!(decode(&lzw.encode(&small, size as u32), size, small.len()), small, "{size} bits");
        }
    }

    #[test]
    fn palette_keeps_distinct_colours() {
        let mut histogram = Histogram::new();
        let colours = [[255u8, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255], [0, 0, 0]];
        let bgra: Vec<u8> = colours.iter().flat_map(|c| [c[2], c[1], c[0], 255]).collect();
        histogram.add(&bgra);
        let mut palette = histogram.palette();
        for c in colours {
            let i = palette.index(c[0], c[1], c[2]) as usize;
            let got = palette.colours[i];
            assert!(got.iter().zip(c).all(|(&a, b)| a.abs_diff(b) <= 8), "{c:?} -> {got:?}");
        }
    }

    #[test]
    fn unchanged_frames_only_lengthen_the_last() {
        let (w, h) = (16u16, 8u16);
        let frame: Vec<u8> = (0..w as usize * h as usize).flat_map(|i| [(i * 7) as u8, (i * 3) as u8, i as u8, 255]).collect();
        let mut histogram = Histogram::new();
        histogram.add(&frame);
        let mut gif = GifWriter::new(Vec::new(), w, h, histogram.palette()).unwrap();
        gif.frame(&frame, 5).unwrap();
        gif.frame(&frame, 5).unwrap();
        let bytes = gif.finish().unwrap();
        // One image, shown for 10 centiseconds.
        let control = bytes.windows(3).position(|w| w == [0x21, 0xF9, 4]).unwrap();
        assert_eq!(u16::from_le_bytes([bytes[control + 4], bytes[control + 5]]), 10);
        assert_eq!(bytes.windows(3).filter(|w| *w == [0x21, 0xF9, 4]).count(), 1);
        assert_eq!(*bytes.last().unwrap(), 0x3B);
    }

    /// Frames of a few colours, with see-through parts that come and go.
    fn sprites(w: usize, h: usize, count: usize) -> Animation {
        let colours = [[0u8, 0, 0, 0], [20, 40, 200, 255], [250, 250, 250, 255], [0, 128, 0, 255], [90, 10, 60, 255]];
        let frames = (0..count)
            .map(|k| {
                let mut pixels = Vec::with_capacity(w * h * 4);
                for y in 0..h {
                    for x in 0..w {
                        let inside = (x + k * 3) % w < w / 2 && y > k % h;
                        let c = if inside { colours[1 + (x / 4 + y / 3 + k) % 4] } else { colours[(x * y + k) % 7 / 6] };
                        pixels.extend_from_slice(&c);
                    }
                }
                Frame { pixels, duration: Duration::from_millis(30 + 10 * (k as u64 % 3)) }
            })
            .collect();
        Animation { width: w as u32, height: h as u32, frames, loops: 3 }
    }

    #[test]
    fn exact_animations_come_back_exactly() {
        for &(w, h, n) in &[(1, 1, 1), (7, 5, 4), (40, 23, 12)] {
            let animation = sprites(w, h, n);
            let bytes = encode(&animation).unwrap();
            let back = decode(&bytes, usize::MAX).unwrap();
            assert_eq!((back.width, back.height, back.loops), (w as u32, h as u32, 3));
            assert_eq!(back.frames.len(), animation.frames.len(), "{w}x{h}");
            for (a, b) in animation.frames.iter().zip(&back.frames) {
                assert_eq!(a.duration, b.duration);
                assert_eq!(a.pixels, b.pixels, "{w}x{h}");
            }
        }
    }

    #[test]
    fn many_colours_come_back_close() {
        let (w, h) = (48usize, 32usize);
        let frames = (0..3)
            .map(|k| Frame {
                pixels: (0..w * h).flat_map(|i| [(i * 5 + k * 40) as u8, (i / w * 8) as u8, (i % w * 5) as u8, 255]).collect(),
                duration: Duration::from_millis(100),
            })
            .collect();
        let animation = Animation { width: w as u32, height: h as u32, frames, loops: 0 };
        let back = decode(&encode(&animation).unwrap(), usize::MAX).unwrap();
        assert_eq!(back.loops, 0);
        for (a, b) in animation.frames.iter().zip(&back.frames) {
            let mean: f64 = a.pixels.iter().zip(&b.pixels).map(|(&x, &y)| x.abs_diff(y) as f64).sum::<f64>() / a.pixels.len() as f64;
            assert!(mean < 12.0, "{mean}");
        }
    }
}
