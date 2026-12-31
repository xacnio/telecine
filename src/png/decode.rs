//! Reading PNG files: chunks checked by their CRC, the image data inflated,
//! unfiltered and brought to BGRA, and APNG frames laid over each other.

use std::time::Duration;

use super::is_png;
use crate::animation::{Animation, AnimationFrame};
use crate::error::{Error, Result};
use crate::image::{Decoded, MAX_PIXELS};

fn broken(why: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("a broken PNG file: {why}"))
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// Adam7's passes: first column and row, and the steps between them.
const PASSES: [(usize, usize, usize, usize); 7] = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];

#[derive(Clone, Copy)]
struct Header {
    width: u32,
    height: u32,
    depth: u8,
    colour: u8,
    interlaced: bool,
}

impl Header {
    fn parse(body: &[u8]) -> Result<Self> {
        if body.len() != 13 {
            return Err(broken("the header is the wrong size"));
        }
        let header = Header {
            width: be32(body),
            height: be32(&body[4..]),
            depth: body[8],
            colour: body[9],
            interlaced: body[12] == 1,
        };
        let depths: &[u8] = match header.colour {
            0 => &[1, 2, 4, 8, 16],
            3 => &[1, 2, 4, 8],
            2 | 4 | 6 => &[8, 16],
            _ => return Err(broken("an unknown colour type")),
        };
        if !depths.contains(&header.depth) || body[10] != 0 || body[11] != 0 || body[12] > 1 {
            return Err(broken("an unknown bit depth, compression, filter or interlace method"));
        }
        header.check(header.width, header.height)?;
        Ok(header)
    }

    fn check(self, width: u32, height: u32) -> Result<()> {
        if width == 0 || height == 0 || width > i32::MAX as u32 || height > i32::MAX as u32 {
            return Err(broken("a picture of no size"));
        }
        if width as u64 * height as u64 > MAX_PIXELS {
            return Err(Error::Unsupported(format!("a {width}x{height} PNG picture, larger than this crate takes")));
        }
        Ok(())
    }

    fn channels(self) -> usize {
        match self.colour {
            2 => 3,
            4 => 2,
            6 => 4,
            _ => 1,
        }
    }

    /// Bytes a row of `width` pixels takes, its filter byte left out.
    fn stride(self, width: usize) -> usize {
        (width * self.depth as usize * self.channels()).div_ceil(8)
    }

    /// Bytes from one pixel to the next for filtering, at least 1.
    fn step(self) -> usize {
        (self.depth as usize * self.channels() / 8).max(1)
    }

    /// The inflated size of a `width` x `height` picture.
    fn raw_size(self, width: usize, height: usize) -> usize {
        if !self.interlaced {
            return height * (1 + self.stride(width));
        }
        PASSES
            .iter()
            .map(|&(x0, y0, dx, dy)| {
                let (w, h) = (width.saturating_sub(x0).div_ceil(dx), height.saturating_sub(y0).div_ceil(dy));
                if w == 0 || h == 0 { 0 } else { h * (1 + self.stride(w)) }
            })
            .sum()
    }
}

/// An APNG frame's control chunk and its data.
struct Control<'a> {
    width: u32,
    height: u32,
    x: u32,
    y: u32,
    delay: Duration,
    dispose: u8,
    blend: u8,
    /// Whether the frame is the IDAT picture.
    first: bool,
    data: Vec<&'a [u8]>,
}

/// What the chunks say.
struct Png<'a> {
    header: Header,
    /// RGBA, alpha from tRNS.
    palette: Vec<[u8; 4]>,
    /// The see-through grey or RGB value.
    key: Option<[u16; 3]>,
    idat: Vec<&'a [u8]>,
    /// The compressed profile.
    iccp: Option<&'a [u8]>,
    srgb: bool,
    gamma: Option<f64>,
    chromaticities: Option<[f64; 8]>,
    exif: Option<&'a [u8]>,
    /// APNG's play count, when it has an acTL chunk.
    plays: Option<u32>,
    frames: Vec<Control<'a>>,
}

/// The chunks up to IEND or where the file is cut off. An ancillary chunk
/// with a bad CRC is dropped; critical ones are kept, as Windows' codec
/// does, and the data's own checks catch what is broken.
fn chunks(data: &[u8]) -> Result<Vec<([u8; 4], &[u8])>> {
    let mut out = Vec::new();
    let mut at = 8;
    while let Some(head) = data.get(at..at + 8) {
        let len = be32(head) as usize;
        if len > i32::MAX as usize {
            return Err(broken("a chunk longer than allowed"));
        }
        let tag = [head[4], head[5], head[6], head[7]];
        let (Some(body), Some(crc)) = (data.get(at + 8..at + 8 + len), data.get(at + 8 + len..at + 12 + len)) else { break };
        at += 12 + len;
        if tag[0] & 0x20 != 0 && crate::zlib::crc32(crate::zlib::crc32(0, &tag), body) != be32(crc) {
            continue;
        }
        out.push((tag, body));
        if &tag == b"IEND" {
            break;
        }
    }
    Ok(out)
}

fn parse(data: &[u8]) -> Result<Png<'_>> {
    if !is_png(data) {
        return Err(broken("no PNG signature"));
    }
    let chunks = chunks(data)?;
    let Some((b"IHDR", body)) = chunks.first().map(|(t, b)| (t, *b)) else { return Err(broken("no header first")) };
    let header = Header::parse(body)?;
    let mut png = Png {
        header,
        palette: Vec::new(),
        key: None,
        idat: Vec::new(),
        iccp: None,
        srgb: false,
        gamma: None,
        chromaticities: None,
        exif: None,
        plays: None,
        frames: Vec::new(),
    };
    let mut transparency = None;
    for &(tag, body) in &chunks[1..] {
        match &tag {
            b"PLTE" => {
                if body.is_empty() || body.len() % 3 != 0 || body.len() > 3 * 256 {
                    if header.colour == 3 {
                        return Err(broken("a palette of the wrong size"));
                    }
                    continue;
                }
                png.palette = body.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2], 255]).collect();
            }
            b"tRNS" => transparency = Some(body),
            b"IDAT" => {
                if png.idat.is_empty()
                    && let [first] = png.frames.as_mut_slice()
                {
                    first.first = true;
                }
                png.idat.push(body);
            }
            b"acTL" if png.idat.is_empty() && body.len() == 8 => png.plays = Some(be32(&body[4..])),
            b"fcTL" if body.len() == 26 => {
                let (num, den) = (u16::from_be_bytes([body[20], body[21]]), u16::from_be_bytes([body[22], body[23]]));
                let den = if den == 0 { 100 } else { den };
                png.frames.push(Control {
                    width: be32(&body[4..]),
                    height: be32(&body[8..]),
                    x: be32(&body[12..]),
                    y: be32(&body[16..]),
                    delay: Duration::from_nanos(num as u64 * 1_000_000_000 / den as u64),
                    dispose: body[24],
                    blend: body[25],
                    first: false,
                    data: Vec::new(),
                });
            }
            b"fdAT" if body.len() > 4 => {
                if let Some(frame) = png.frames.last_mut() {
                    frame.data.push(&body[4..]);
                }
            }
            b"iCCP" if png.iccp.is_none() => {
                // A name of 1 to 79 bytes, its zero, the method, then the profile.
                if let Some(end) = body.iter().take(80).position(|&b| b == 0)
                    && body.get(end + 1) == Some(&0)
                {
                    png.iccp = Some(&body[end + 2..]);
                }
            }
            b"sRGB" => png.srgb = true,
            b"gAMA" if body.len() == 4 && be32(body) > 0 => png.gamma = Some(be32(body) as f64 / 100_000.0),
            b"cHRM" if body.len() == 32 => {
                png.chromaticities = Some(std::array::from_fn(|i| be32(&body[4 * i..]) as f64 / 100_000.0));
            }
            b"eXIf" => png.exif = Some(body),
            _ => {}
        }
    }
    if header.colour == 3 && png.palette.is_empty() {
        return Err(broken("no palette"));
    }
    if let Some(t) = transparency {
        match header.colour {
            3 => {
                for (entry, &a) in png.palette.iter_mut().zip(t) {
                    entry[3] = a;
                }
            }
            0 if t.len() >= 2 => png.key = Some([u16::from_be_bytes([t[0], t[1]]); 3]),
            2 if t.len() >= 6 => {
                png.key = Some(std::array::from_fn(|i| u16::from_be_bytes([t[2 * i], t[2 * i + 1]])));
            }
            _ => {}
        }
    }
    if png.idat.is_empty() {
        return Err(broken("no image data"));
    }
    Ok(png)
}

/// 16 bits to 8: the high byte, as Windows' codec and libpng's strip take it.
#[inline(always)]
fn down(hi: u8, _lo: u8) -> u8 {
    hi
}

#[inline(always)]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (ia, ib, ic) = (a as i16, b as i16, c as i16);
    let pa = (ib - ic).abs();
    let pb = (ia - ic).abs();
    let pc = (ia + ib - 2 * ic).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Undoes the filters of `rows` rows of `stride` bytes, each after its
/// filter byte.
fn unfilter(raw: &mut [u8], rows: usize, stride: usize, step: usize) -> Result<()> {
    let zeros = vec![0u8; stride];
    for y in 0..rows {
        let (done, rest) = raw.split_at_mut(y * (stride + 1));
        let (filter, row) = rest[..stride + 1].split_first_mut().ok_or_else(|| broken("no rows"))?;
        let up = if y == 0 { &zeros[..] } else { &done[done.len() - stride..] };
        match *filter {
            0 => {}
            1 => {
                for i in step..stride {
                    row[i] = row[i].wrapping_add(row[i - step]);
                }
            }
            2 => {
                for (v, &u) in row.iter_mut().zip(up) {
                    *v = v.wrapping_add(u);
                }
            }
            3 => {
                for i in 0..step.min(stride) {
                    row[i] = row[i].wrapping_add(up[i] / 2);
                }
                for i in step..stride {
                    row[i] = row[i].wrapping_add(((row[i - step] as u16 + up[i] as u16) / 2) as u8);
                }
            }
            4 => {
                for i in 0..step.min(stride) {
                    row[i] = row[i].wrapping_add(up[i]);
                }
                for i in step..stride {
                    row[i] = row[i].wrapping_add(paeth(row[i - step], up[i], up[i - step]));
                }
            }
            other => return Err(broken(format!("an unknown filter {other}"))),
        }
    }
    Ok(())
}

impl Png<'_> {
    /// One unfiltered row of `width` pixels as BGRA.
    fn row(&self, src: &[u8], width: usize, out: &mut [u8]) {
        let h = self.header;
        let out = &mut out.as_chunks_mut::<4>().0[..width];
        let alpha = |v: [u16; 3]| if self.key == Some(v) { 0 } else { 255 };
        match (h.colour, h.depth) {
            (6, 8) => {
                for (o, s) in out.iter_mut().zip(src.as_chunks::<4>().0) {
                    *o = [s[2], s[1], s[0], s[3]];
                }
            }
            (6, _) => {
                for (o, s) in out.iter_mut().zip(src.as_chunks::<8>().0) {
                    *o = [down(s[4], s[5]), down(s[2], s[3]), down(s[0], s[1]), down(s[6], s[7])];
                }
            }
            (2, 8) => {
                for (o, s) in out.iter_mut().zip(src.as_chunks::<3>().0) {
                    let a = if self.key.is_some() { alpha([s[0] as u16, s[1] as u16, s[2] as u16]) } else { 255 };
                    *o = [s[2], s[1], s[0], a];
                }
            }
            (2, _) => {
                for (o, s) in out.iter_mut().zip(src.as_chunks::<6>().0) {
                    let v = [u16::from_be_bytes([s[0], s[1]]), u16::from_be_bytes([s[2], s[3]]), u16::from_be_bytes([s[4], s[5]])];
                    *o = [down(s[4], s[5]), down(s[2], s[3]), down(s[0], s[1]), alpha(v)];
                }
            }
            (4, 8) => {
                for (o, s) in out.iter_mut().zip(src.as_chunks::<2>().0) {
                    *o = [s[0], s[0], s[0], s[1]];
                }
            }
            (4, _) => {
                for (o, s) in out.iter_mut().zip(src.as_chunks::<4>().0) {
                    let g = down(s[0], s[1]);
                    *o = [g, g, g, down(s[2], s[3])];
                }
            }
            (0, 16) => {
                for (o, s) in out.iter_mut().zip(src.as_chunks::<2>().0) {
                    let g = down(s[0], s[1]);
                    *o = [g, g, g, alpha([u16::from_be_bytes(*s); 3])];
                }
            }
            (0, depth) => {
                let scale = 255 / ((1u16 << depth) - 1) as u8;
                for (x, o) in out.iter_mut().enumerate() {
                    let v = sample(src, x, depth);
                    let g = v * scale;
                    // Below 8 bits the see-through grey is black, as Windows' codec has it.
                    *o = if alpha([v as u16; 3]) == 0 && depth < 8 { [0; 4] } else { [g, g, g, alpha([v as u16; 3])] };
                }
            }
            (_, depth) => {
                for (x, o) in out.iter_mut().enumerate() {
                    let [r, g, b, a] = self.palette.get(sample(src, x, depth) as usize).copied().unwrap_or([0, 0, 0, 255]);
                    *o = [b, g, r, a];
                }
            }
        }
    }

    /// A `width` x `height` picture from inflated, filtered data.
    fn picture(&self, raw: &mut [u8], width: usize, height: usize) -> Result<Vec<u8>> {
        let h = self.header;
        let mut out = vec![0u8; width * height * 4];
        if !h.interlaced {
            let stride = h.stride(width);
            unfilter(raw, height, stride, h.step())?;
            for (src, dst) in raw.chunks_exact(stride + 1).zip(out.chunks_exact_mut(width * 4)) {
                self.row(&src[1..], width, dst);
            }
            return Ok(out);
        }
        let mut at = 0;
        let mut row = vec![0u8; width * 4];
        for (x0, y0, dx, dy) in PASSES {
            let (w, rows) = (width.saturating_sub(x0).div_ceil(dx), height.saturating_sub(y0).div_ceil(dy));
            if w == 0 || rows == 0 {
                continue;
            }
            let stride = h.stride(w);
            let pass = &mut raw[at..at + rows * (stride + 1)];
            at += pass.len();
            unfilter(pass, rows, stride, h.step())?;
            for (py, src) in pass.chunks_exact(stride + 1).enumerate() {
                self.row(&src[1..], w, &mut row);
                let line = &mut out[(y0 + py * dy) * width * 4..][..width * 4];
                for (px, p) in row.as_chunks::<4>().0[..w].iter().enumerate() {
                    line[(x0 + px * dx) * 4..][..4].copy_from_slice(p);
                }
            }
        }
        Ok(out)
    }

    /// Inflates and decodes a `width` x `height` picture from its data chunks.
    fn decode_parts(&self, parts: &[&[u8]], width: u32, height: u32) -> Result<Vec<u8>> {
        let (width, height) = (width as usize, height as usize);
        let mut raw = crate::zlib::decompress_filling(&parts.concat(), self.header.raw_size(width, height))
            .map_err(|err| broken(format!("the image data: {err}")))?;
        self.picture(&mut raw, width, height)
    }
}

/// Sample `x` of a row packed at `depth` bits, high bits first.
#[inline(always)]
fn sample(src: &[u8], x: usize, depth: u8) -> u8 {
    match depth {
        8 => src[x],
        _ => {
            let bit = x * depth as usize;
            (src[bit / 8] >> (8 - depth as usize - bit % 8)) & ((1u8 << depth) - 1)
        }
    }
}

/// Whether gAMA and cHRM describe sRGB, near enough to leave the colours alone.
fn near_srgb(gamma: f64, chromaticities: Option<[f64; 8]>) -> bool {
    const SRGB: [f64; 8] = [0.3127, 0.3290, 0.64, 0.33, 0.30, 0.60, 0.15, 0.06];
    (gamma - 1.0 / 2.2).abs() < 0.001 && chromaticities.is_none_or(|c| c.iter().zip(SRGB).all(|(a, b)| (a - b).abs() < 0.002))
}

/// A PNG file's picture: the IDAT one, which is an APNG's first frame or
/// the picture shown where animations don't play. ICC profiles come back
/// to be converted; gAMA and cHRM, without one or sRGB, are applied here.
pub(crate) fn decode(data: &[u8]) -> Result<Decoded> {
    let png = parse(data)?;
    let h = png.header;
    let mut pixels = png.decode_parts(&png.idat, h.width, h.height)?;
    let icc = png.iccp.and_then(|profile| crate::zlib::decompress(profile, 1 << 24).ok());
    if icc.is_none()
        && !png.srgb
        && let Some(gamma) = png.gamma
        && !near_srgb(gamma, png.chromaticities)
        && let Some(profile) = crate::icc::Profile::from_chromaticities(gamma, png.chromaticities)
    {
        profile.convert(&mut pixels);
    }
    let orientation = png.exif.map_or(1, crate::tiff::exif_orientation);
    Ok(Decoded { width: h.width, height: h.height, pixels, icc, orientation })
}

/// Up to `max_frames` frames of an APNG file as they are shown, or a still
/// PNG file as one frame. Colours are left as they are stored.
pub(crate) fn decode_animation(data: &[u8], max_frames: usize) -> Result<Animation> {
    let png = parse(data)?;
    let h = png.header;
    let (cw, ch) = (h.width as usize, h.height as usize);
    let Some(plays) = png.plays.filter(|_| !png.frames.is_empty()) else {
        let pixels = png.decode_parts(&png.idat, h.width, h.height)?;
        return Ok(Animation { width: h.width, height: h.height, frames: vec![AnimationFrame { pixels, duration: Duration::ZERO }], loops: 0 });
    };
    let count = png.frames.len().min(max_frames.max(1));
    if !crate::animation::fits(count, cw * ch * 4) {
        return Err(Error::Unsupported(format!("an animation of {count} {cw}x{ch} frames, more than is held in memory")));
    }
    let mut canvas = Vec::new();
    let mut frames = Vec::with_capacity(count);
    for (n, frame) in png.frames.iter().take(count).enumerate() {
        let (w, fh, x, y) = (frame.width as usize, frame.height as usize, frame.x as usize, frame.y as usize);
        h.check(frame.width, frame.height)?;
        if x + w > cw || y + fh > ch || (n == 0 && (x, y, w, fh) != (0, 0, cw, ch)) {
            return Err(broken("a frame outside the picture"));
        }
        let parts = if frame.first { &png.idat } else { &frame.data };
        if parts.is_empty() {
            return Err(broken("a frame with no data"));
        }
        let pixels = png.decode_parts(parts, frame.width, frame.height)?;
        if n == 0 {
            canvas = vec![0u8; cw * ch * 4];
        }
        // What a frame disposed of as before it puts back.
        let saved: Vec<u8> = if frame.dispose == 2 && n > 0 {
            (y..y + fh).flat_map(|row| canvas[(row * cw + x) * 4..(row * cw + x + w) * 4].to_vec()).collect()
        } else {
            Vec::new()
        };
        for row in 0..fh {
            let to = &mut canvas[((y + row) * cw + x) * 4..][..w * 4];
            let from = &pixels[row * w * 4..][..w * 4];
            if frame.blend == 1 {
                for (d, s) in to.as_chunks_mut::<4>().0.iter_mut().zip(from.as_chunks::<4>().0) {
                    *d = crate::webp::over(*s, *d);
                }
            } else {
                to.copy_from_slice(from);
            }
        }
        frames.push(AnimationFrame { pixels: canvas.clone(), duration: frame.delay });
        match frame.dispose {
            1 => {
                for row in y..y + fh {
                    canvas[(row * cw + x) * 4..(row * cw + x + w) * 4].fill(0);
                }
            }
            // The first frame has nothing before it: it goes back to clear.
            2 if n == 0 => canvas.fill(0),
            2 => {
                for (row, part) in (y..y + fh).zip(saved.chunks_exact(w * 4)) {
                    canvas[(row * cw + x) * 4..(row * cw + x + w) * 4].copy_from_slice(part);
                }
            }
            _ => {}
        }
    }
    Ok(Animation { width: h.width, height: h.height, frames, loops: plays.min(u16::MAX as u32) as u16 })
}
