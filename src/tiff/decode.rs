//! Reading the first image of a TIFF file into BGRA pixels.

use std::borrow::Cow;

use super::{lzw, tag, Entry, Tiff};
use crate::error::{Error, Result};
use crate::image::{Decoded, MAX_PIXELS};

fn broken(why: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("a broken TIFF file: {why}"))
}

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("TIFF pictures with {what}"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Colour {
    WhiteIsZero,
    BlackIsZero,
    Rgb,
    Palette,
    Cmyk,
}

/// How the pixels are compressed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Compression {
    None,
    Lzw,
    Deflate,
    PackBits,
}

impl Compression {
    /// The most bytes one compressed byte can turn into.
    fn ratio(self) -> u64 {
        match self {
            Self::None => 1,
            Self::PackBits => 64,
            Self::Deflate => 1032,
            Self::Lzw => 2048,
        }
    }
}

/// The first image of a TIFF file, its ICC profile and orientation.
pub(crate) fn decode(data: &[u8]) -> Result<Decoded> {
    if matches!(data.get(..4), Some(b"II+\0" | b"MM\0+")) {
        return Err(unsupported("the BigTIFF layout"));
    }
    let file = Tiff::new(data).ok_or_else(|| broken("no TIFF header"))?;
    let entries = file.first().ok_or_else(|| broken("the first directory is cut off"))?;
    let find = |t| file.find(&entries, t);
    let get = |t| find(t).and_then(|e| file.value(e));

    let width = get(tag::WIDTH).ok_or_else(|| broken("no width"))? as usize;
    let height = get(tag::HEIGHT).ok_or_else(|| broken("no height"))? as usize;
    if width == 0 || height == 0 {
        return Err(broken("an empty picture"));
    }
    if width as u64 * height as u64 > MAX_PIXELS {
        return Err(Error::Unsupported(format!("a {width}x{height} TIFF picture; at most {MAX_PIXELS} pixels are read")));
    }
    let spp = get(tag::SAMPLES).unwrap_or(1) as usize;
    if !(1..=16).contains(&spp) {
        return Err(broken(format!("{spp} samples a pixel")));
    }
    let bits = find(tag::BITS).and_then(|e| file.values(e)).unwrap_or_else(|| vec![1]);
    let bps = *bits.first().ok_or_else(|| broken("no bits per sample"))? as usize;
    if bits.iter().any(|&b| b as usize != bps) {
        return Err(unsupported("samples of different sizes"));
    }
    if find(tag::SAMPLE_FORMAT).and_then(|e| file.values(e)).is_some_and(|f| f.iter().any(|&f| f != 1)) {
        return Err(unsupported("floating point or signed samples"));
    }
    let compression = match get(tag::COMPRESSION).unwrap_or(1) {
        1 => Compression::None,
        5 => Compression::Lzw,
        8 | 32946 => Compression::Deflate,
        32773 => Compression::PackBits,
        6 | 7 => return Err(unsupported("JPEG compression")),
        2..=4 => return Err(unsupported("fax compression")),
        other => return Err(unsupported(&format!("compression {other}"))),
    };
    let colour = match get(tag::PHOTOMETRIC) {
        Some(0) => Colour::WhiteIsZero,
        Some(1) => Colour::BlackIsZero,
        Some(2) => Colour::Rgb,
        Some(3) => Colour::Palette,
        Some(5) if get(tag::INK_SET).unwrap_or(1) == 1 => Colour::Cmyk,
        Some(6) => return Err(unsupported("YCbCr colours")),
        Some(other) => return Err(unsupported(&format!("photometric interpretation {other}"))),
        None if spp >= 3 => Colour::Rgb,
        None => Colour::BlackIsZero,
    };
    let colours = match colour {
        Colour::Rgb => 3,
        Colour::Cmyk => 4,
        _ => 1,
    };
    if spp < colours {
        return Err(broken("fewer samples than colours"));
    }
    let depth_ok = match colour {
        Colour::Rgb | Colour::Cmyk => matches!(bps, 8 | 16),
        Colour::Palette => matches!(bps, 1 | 2 | 4 | 8),
        _ => matches!(bps, 1 | 2 | 4 | 8 | 16),
    };
    if !depth_ok {
        return Err(unsupported(&format!("{bps} bits a sample")));
    }
    // The first extra sample is alpha: 1 premultiplied, 2 not, and as
    // Windows takes it, 0 (unspecified) not either.
    let extra = find(tag::EXTRA_SAMPLES).and_then(|e| file.value(e));
    let alpha = match extra {
        Some(kind @ 0..=2) if spp > colours && colour != Colour::Palette => Some(kind == 1),
        _ => None,
    };
    let planar = get(tag::PLANAR).unwrap_or(1) == 2 && spp > 1;
    let predictor = get(tag::PREDICTOR).unwrap_or(1);
    match predictor {
        1 => {}
        2 if matches!(bps, 8 | 16) => {}
        _ => return Err(unsupported(&format!("predictor {predictor} at {bps} bits"))),
    }
    let reversed = get(tag::FILL_ORDER) == Some(2);

    // Strips are tiles as wide as the picture.
    let tiled = find(tag::TILE_WIDTH).is_some();
    let (cw, ch, offsets, counts) = if tiled {
        let cw = get(tag::TILE_WIDTH).unwrap_or(0) as usize;
        let ch = get(tag::TILE_LENGTH).ok_or_else(|| broken("no tile length"))? as usize;
        (cw, ch, find(tag::TILE_OFFSETS), find(tag::TILE_BYTES))
    } else {
        let rows = (get(tag::ROWS_PER_STRIP).unwrap_or(u32::MAX) as usize).min(height);
        (width, rows, find(tag::STRIP_OFFSETS), find(tag::STRIP_BYTES))
    };
    if cw == 0 || ch == 0 {
        return Err(broken("empty tiles"));
    }
    if cw as u64 * ch as u64 > MAX_PIXELS {
        return Err(broken("tiles larger than the largest picture"));
    }
    let (across, down) = (width.div_ceil(cw), height.div_ceil(ch));
    let planes = if planar { spp } else { 1 };
    let per_chunk = if planar { 1 } else { spp };
    let row_bytes = (cw * per_chunk * bps).div_ceil(8);
    let chunks = across * down * planes;
    let offsets = offsets.ok_or_else(|| broken("no strip offsets"))?;
    if offsets.count < chunks {
        return Err(broken("fewer strips than the picture needs"));
    }
    let chunk_rows = |cy: usize| if tiled { ch } else { ch.min(height - cy * ch) };
    let counts: Vec<usize> = match counts {
        Some(e) if e.count >= chunks => (0..chunks).map(|i| file.get(e, i).unwrap_or(0) as usize).collect(),
        Some(_) => return Err(broken("fewer strip lengths than strips")),
        // Only uncompressed strips can do without their lengths.
        None if compression == Compression::None => (0..chunks).map(|i| chunk_rows(i / across % down) * row_bytes).collect(),
        None => return Err(broken("no strip lengths")),
    };
    let mut ranges = Vec::with_capacity(chunks);
    let mut held = 0u64;
    for (i, &count) in counts.iter().enumerate() {
        let at = file.get(offsets, i).unwrap_or(0) as usize;
        let end = at.checked_add(count).filter(|&end| end <= data.len()).ok_or_else(|| broken("a strip lies past the end of the file"))?;
        ranges.push(at..end);
        held += count as u64;
    }
    let needed = (row_bytes * ch) as u64 * chunks as u64;
    if needed > held.saturating_mul(compression.ratio()) + 4096 * chunks as u64 {
        return Err(broken("the strips hold less than the picture needs"));
    }

    let mut samples = vec![0u8; width * height * spp];
    for (index, range) in ranges.into_iter().enumerate() {
        let (plane, tile) = (index / (across * down), index % (across * down));
        let (x0, y0) = (tile % across * cw, tile / across * ch);
        let rows = chunk_rows(tile / across);
        let expected = rows * row_bytes;
        let raw: Cow<[u8]> = if reversed {
            Cow::Owned(data[range].iter().map(|b| b.reverse_bits()).collect())
        } else {
            Cow::Borrowed(&data[range])
        };
        let mut buf = match compression {
            Compression::None => raw[..expected.min(raw.len())].to_vec(),
            Compression::Lzw => lzw::decode(&raw, expected).map_err(broken)?,
            Compression::PackBits => lzw::unpack_bits(&raw, expected),
            Compression::Deflate => crate::zlib::decompress(&raw, expected)?,
        };
        // Strips that come up short are filled with zeros.
        buf.resize(expected, 0);
        if predictor == 2 {
            undo_predictor(&mut buf, row_bytes, per_chunk, bps, file.big);
        }
        let place = Place { width, spp, x0, y0, n: cw.min(width - x0), rows: rows.min(height - y0), plane, per_chunk, row_bytes, grey: colours == 1 };
        place.put(&buf, bps, file.big, &mut samples);
    }

    let palette = match colour {
        Colour::Palette => Some(palette(&file, find(tag::COLORMAP), bps)?),
        _ => None,
    };
    let mut pixels = vec![0u8; width * height * 4];
    let max = ((1u32 << bps.min(8)) - 1) as u8;
    for (px, s) in pixels.as_chunks_mut::<4>().0.iter_mut().zip(samples.chunks_exact(spp)) {
        let grey = |v: u8| if max == 255 { v } else { (v as u32 * 255 / max as u32) as u8 };
        let [r, g, b] = match colour {
            Colour::BlackIsZero => [grey(s[0]); 3],
            Colour::WhiteIsZero => [255 - grey(s[0]); 3],
            Colour::Rgb => [s[0], s[1], s[2]],
            Colour::Palette => palette.as_ref().and_then(|p| p.get(s[0] as usize).copied()).unwrap_or([0; 3]),
            Colour::Cmyk => {
                let k = 255 - s[3] as u32;
                [s[0], s[1], s[2]].map(|c| ((255 - c as u32) * k / 255) as u8)
            }
        };
        let a = if alpha.is_some() { s[colours] } else { 255 };
        *px = [b, g, r, a];
        if alpha == Some(true) && a < 255 {
            // Through a reciprocal in 16.16 fixed point, as Windows does it.
            let scale = if a == 0 { 0 } else { 0xff_0000 / a as u32 };
            for c in &mut px[..3] {
                *c = ((*c as u32 * scale) >> 16).min(255) as u8;
            }
        }
    }
    let orientation = match get(tag::ORIENTATION) {
        Some(o @ 1..=8) => o as u16,
        _ => 1,
    };
    let icc = find(tag::ICC).filter(|e| matches!(e.kind, 1 | 7)).map(|e| file.bytes(e).to_vec());
    Ok(Decoded { width: width as u32, height: height as u32, pixels, icc, orientation })
}

/// The colour map as RGB, one entry for each index.
fn palette(file: &Tiff, entry: Option<Entry>, bps: usize) -> Result<Vec<[u8; 3]>> {
    let entry = entry.ok_or_else(|| broken("a palette picture without its colour map"))?;
    let n = 1 << bps;
    if entry.count < 3 * n {
        return Err(broken("a short colour map"));
    }
    let eight = |v: u32| (v * 255 / 65535) as u8;
    Ok((0..n)
        .map(|i| [0, n, 2 * n].map(|plane| eight(file.get(entry, plane + i).unwrap_or(0))))
        .collect())
}

/// Adds each sample to the one before it in its row, as the horizontal
/// predictor took it out.
fn undo_predictor(buf: &mut [u8], row_bytes: usize, spp: usize, bps: usize, big: bool) {
    for row in buf.chunks_exact_mut(row_bytes) {
        if bps == 8 {
            for i in spp..row.len() {
                row[i] = row[i].wrapping_add(row[i - spp]);
            }
        } else {
            let read = |r: &[u8], i: usize| if big { u16::from_be_bytes([r[2 * i], r[2 * i + 1]]) } else { u16::from_le_bytes([r[2 * i], r[2 * i + 1]]) };
            for i in spp..row.len() / 2 {
                let v = read(row, i).wrapping_add(read(row, i - spp));
                let b = if big { v.to_be_bytes() } else { v.to_le_bytes() };
                row[2 * i..2 * i + 2].copy_from_slice(&b);
            }
        }
    }
}

/// Where a strip or tile's samples go in the picture's samples.
struct Place {
    width: usize,
    spp: usize,
    x0: usize,
    y0: usize,
    /// Columns and rows of it inside the picture.
    n: usize,
    rows: usize,
    plane: usize,
    per_chunk: usize,
    row_bytes: usize,
    grey: bool,
}

impl Place {
    /// Copies the samples of `buf`, 16 bit ones brought to 8 and those under
    /// 8 bits as they are.
    fn put(&self, buf: &[u8], bps: usize, big: bool, samples: &mut [u8]) {
        let count = self.n * self.per_chunk;
        for r in 0..self.rows {
            let src = &buf[r * self.row_bytes..(r + 1) * self.row_bytes];
            let at = ((self.y0 + r) * self.width + self.x0) * self.spp;
            let dst = &mut samples[at..at + self.n * self.spp];
            if bps == 8 && self.per_chunk == self.spp {
                dst.copy_from_slice(&src[..count]);
                continue;
            }
            let value = |i: usize| -> u8 {
                match bps {
                    8 => src[i],
                    16 => {
                        let v = if big { u16::from_be_bytes([src[2 * i], src[2 * i + 1]]) } else { u16::from_le_bytes([src[2 * i], src[2 * i + 1]]) };
                        // Colours by their high byte and grey rounded, as Windows takes them.
                        if self.grey { ((v as u32 * 255 + 32767) / 65535) as u8 } else { (v >> 8) as u8 }
                    }
                    _ => {
                        let bit = i * bps;
                        (src[bit / 8] >> (8 - bps - bit % 8)) & ((1 << bps) - 1) as u8
                    }
                }
            };
            for x in 0..self.n {
                for s in 0..self.per_chunk {
                    dst[x * self.spp + self.plane + s] = value(x * self.per_chunk + s);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::encode;
    use super::*;

    /// A tag's values: SHORTs, LONGs or bytes.
    enum V {
        S(Vec<u16>),
        L(Vec<u32>),
        B(Vec<u8>),
    }

    /// A TIFF file of these tags and strips (or tiles, by `tiled`), either byte order.
    fn build(big: bool, mut tags: Vec<(u16, V)>, strips: &[Vec<u8>], tiled: bool) -> Vec<u8> {
        let p16 = |v: u16| if big { v.to_be_bytes() } else { v.to_le_bytes() };
        let p32 = |v: u32| if big { v.to_be_bytes() } else { v.to_le_bytes() };
        let mut out = if big { b"MM\0*".to_vec() } else { b"II*\0".to_vec() };
        out.extend_from_slice(&[0; 4]);
        let mut offsets = Vec::new();
        for s in strips {
            offsets.push(out.len() as u32);
            out.extend_from_slice(s);
        }
        let (o, c) = if tiled { (tag::TILE_OFFSETS, tag::TILE_BYTES) } else { (tag::STRIP_OFFSETS, tag::STRIP_BYTES) };
        tags.push((o, V::L(offsets)));
        tags.push((c, V::L(strips.iter().map(|s| s.len() as u32).collect())));
        tags.sort_by_key(|t| t.0);
        if out.len() % 2 == 1 {
            out.push(0);
        }
        let ifd = out.len();
        out[4..8].copy_from_slice(&p32(ifd as u32));
        let mut tail_at = ifd + 2 + tags.len() * 12 + 4;
        let mut tail = Vec::new();
        out.extend_from_slice(&p16(tags.len() as u16));
        for (t, v) in &tags {
            let (kind, count, bytes): (u16, usize, Vec<u8>) = match v {
                V::S(v) => (3, v.len(), v.iter().flat_map(|&x| p16(x)).collect()),
                V::L(v) => (4, v.len(), v.iter().flat_map(|&x| p32(x)).collect()),
                V::B(v) => (7, v.len(), v.clone()),
            };
            out.extend_from_slice(&p16(*t));
            out.extend_from_slice(&p16(kind));
            out.extend_from_slice(&p32(count as u32));
            if bytes.len() <= 4 {
                let mut b = bytes.clone();
                b.resize(4, 0);
                out.extend_from_slice(&b);
            } else {
                out.extend_from_slice(&p32(tail_at as u32));
                tail_at += bytes.len().next_multiple_of(2);
                tail.extend_from_slice(&bytes);
                if bytes.len() % 2 == 1 {
                    tail.push(0);
                }
            }
        }
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&tail);
        out
    }

    fn base(w: u32, h: u32, bits: Vec<u16>, photometric: u16, compression: u16) -> Vec<(u16, V)> {
        let spp = bits.len() as u16;
        vec![
            (tag::WIDTH, V::L(vec![w])),
            (tag::HEIGHT, V::L(vec![h])),
            (tag::BITS, V::S(bits)),
            (tag::COMPRESSION, V::S(vec![compression])),
            (tag::PHOTOMETRIC, V::S(vec![photometric])),
            (tag::SAMPLES, V::S(vec![spp])),
        ]
    }

    fn pattern(w: u32, h: u32, alpha: bool) -> Vec<u8> {
        (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                [(x * 9) as u8, (y * 5 + x) as u8, (x ^ y) as u8, if alpha { (x * 31 + y * 7) as u8 } else { 255 }]
            })
            .collect()
    }

    #[test]
    fn round_trips_exactly() {
        for (w, h) in [(1, 1), (3, 2), (37, 23), (300, 250)] {
            for alpha in [false, true] {
                let px = pattern(w, h, alpha);
                let back = decode(&encode(w, h, &px, alpha).unwrap()).unwrap();
                assert_eq!((back.width, back.height), (w, h));
                assert!(back.pixels == px, "{w}x{h} alpha {alpha}");
            }
        }
        assert!(encode(2, 2, &[0; 15], false).is_err());
    }

    #[test]
    fn sixteen_bits_big_endian_with_predictor() {
        // Two pixels of one row, differenced: (0x1234, 0xff00, 0x00ff), (0x2234, 0x0100, 0x80ff).
        let samples: [u16; 6] = [0x1234, 0xff00, 0x00ff, 0x1000, 0x0200, 0x8000];
        let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_be_bytes()).collect();
        let mut tags = base(2, 1, vec![16; 3], 2, 1);
        tags.push((tag::PREDICTOR, V::S(vec![2])));
        let d = decode(&build(true, tags, &[raw], false)).unwrap();
        assert_eq!(d.pixels, [0x00, 0xff, 0x12, 255, 0x80, 0x01, 0x22, 255]);
    }

    #[test]
    fn palettes_and_greys() {
        // 4-bit palette: indices 0..5 in a 3x2 picture, rows padded to bytes.
        let mut map = vec![0u16; 48];
        for i in 0..16 {
            map[i] = (i as u16) * 0x1111;
            map[16 + i] = 0xffff - i as u16 * 0x1111;
            map[32 + i] = 0x8080;
        }
        let mut tags = base(3, 2, vec![4], 3, 1);
        tags.push((tag::COLORMAP, V::S(map)));
        let d = decode(&build(false, tags, &[vec![0x01, 0x20, 0x34, 0x50]], false)).unwrap();
        let reds: Vec<u8> = d.pixels.chunks(4).map(|p| p[2]).collect();
        assert_eq!(reds, [0x00, 0x11, 0x22, 0x33, 0x44, 0x55]);
        assert_eq!(&d.pixels[..4], &[0x80, 0xff, 0x00, 255]);

        // 2-bit grey, black is zero, 5 pixels.
        let d = decode(&build(false, base(5, 1, vec![2], 1, 1), &[vec![0b00_01_10_11, 0b1100_0000]], false)).unwrap();
        assert_eq!(d.pixels.chunks(4).map(|p| p[0]).collect::<Vec<_>>(), [0, 85, 170, 255, 255]);
        // 1-bit, white is zero, bits in reverse fill order.
        let mut tags = base(4, 1, vec![1], 0, 1);
        tags.push((tag::FILL_ORDER, V::S(vec![2])));
        let d = decode(&build(false, tags, &[vec![0b0000_0101u8]], false)).unwrap();
        assert_eq!(d.pixels.chunks(4).map(|p| p[0]).collect::<Vec<_>>(), [0, 255, 0, 255]);
        // 16-bit grey rounds.
        let d = decode(&build(false, base(1, 1, vec![16], 1, 1), &[vec![0x80, 0x80]], false)).unwrap();
        assert_eq!(d.pixels, [128, 128, 128, 255]);
    }

    #[test]
    fn tiles_planes_and_compressions() {
        let (w, h) = (20u32, 18u32);
        let px = pattern(w, h, false);
        let rgb = |x: u32, y: u32| {
            let p = &px[((y * w + x) * 4) as usize..];
            [p[2], p[1], p[0]]
        };
        // 16x16 tiles, PackBits written as literal runs.
        let packbits = |raw: &[u8]| raw.chunks(128).flat_map(|c| [vec![c.len() as u8 - 1], c.to_vec()].concat()).collect::<Vec<u8>>();
        let mut tiles = Vec::new();
        for ty in 0..2 {
            for tx in 0..2 {
                let mut raw = Vec::new();
                for y in 0..16 {
                    for x in 0..16 {
                        let (x, y) = (tx * 16 + x, ty * 16 + y);
                        raw.extend_from_slice(&if x < w && y < h { rgb(x, y) } else { [7; 3] });
                    }
                }
                tiles.push(packbits(&raw));
            }
        }
        let mut tags = base(w, h, vec![8; 3], 2, 32773);
        tags.push((tag::TILE_WIDTH, V::S(vec![16])));
        tags.push((tag::TILE_LENGTH, V::S(vec![16])));
        assert_eq!(decode(&build(false, tags, &tiles, true)).unwrap().pixels, px);

        // Separate planes in LZW strips of 7 rows.
        let mut strips = Vec::new();
        for plane in 0..3 {
            for s in 0..3 {
                let raw: Vec<u8> = (s * 7..(s * 7 + 7).min(h)).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| rgb(x, y)[plane]).collect();
                strips.push(lzw::encode(&raw));
            }
        }
        let mut tags = base(w, h, vec![8; 3], 2, 5);
        tags.push((tag::PLANAR, V::S(vec![2])));
        tags.push((tag::ROWS_PER_STRIP, V::S(vec![7])));
        assert_eq!(decode(&build(true, tags, &strips, false)).unwrap().pixels, px);

        // Deflate, one strip.
        let raw: Vec<u8> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).flat_map(|(x, y)| rgb(x, y)).collect();
        let d = decode(&build(false, base(w, h, vec![8; 3], 2, 8), &[crate::zlib::compress(&raw, 6)], false)).unwrap();
        assert_eq!(d.pixels, px);
    }

    #[test]
    fn alpha_cmyk_orientation_and_profile() {
        // Premultiplied alpha comes back straight; unspecified alpha is taken as it is.
        let mut tags = base(2, 1, vec![8; 4], 2, 1);
        tags.push((tag::EXTRA_SAMPLES, V::S(vec![1])));
        let d = decode(&build(false, tags, &[vec![50, 100, 25, 100, 9, 9, 9, 0]], false)).unwrap();
        assert_eq!(d.pixels, [63, 254, 127, 100, 0, 0, 0, 0]);
        let mut tags = base(1, 1, vec![8; 4], 2, 1);
        tags.push((tag::EXTRA_SAMPLES, V::S(vec![0])));
        assert_eq!(decode(&build(false, tags, &[vec![1, 2, 3, 4]], false)).unwrap().pixels, [3, 2, 1, 4]);
        // CMYK, plainly.
        let d = decode(&build(false, base(1, 1, vec![8; 4], 5, 1), &[vec![0, 255, 51, 51]], false)).unwrap();
        assert_eq!(d.pixels, [163, 0, 204, 255]);
        let mut tags = base(1, 1, vec![8], 1, 1);
        tags.push((tag::ORIENTATION, V::S(vec![6])));
        tags.push((tag::ICC, V::B(b"not really a profile".to_vec())));
        let d = decode(&build(false, tags, &[vec![9]], false)).unwrap();
        assert_eq!((d.orientation, d.icc.as_deref()), (6, Some(&b"not really a profile"[..])));
    }

    #[test]
    fn refuses_what_it_cant_read() {
        let unsupported = |tags: Vec<(u16, V)>| match decode(&build(false, tags, &[vec![0; 16]], false)) {
            Err(Error::Unsupported(why)) => why,
            other => panic!("{:?}", other.map(|d| d.width)),
        };
        assert!(unsupported(base(1, 1, vec![8; 3], 2, 7)).contains("JPEG"));
        assert!(unsupported(base(1, 1, vec![8; 3], 6, 1)).contains("YCbCr"));
        let mut tags = base(1, 1, vec![32], 1, 1);
        tags.push((tag::SAMPLE_FORMAT, V::S(vec![3])));
        assert!(unsupported(tags).contains("floating"));
        assert!(decode(b"II+\0\x08\0\0\0").is_err());
        // Sizes past the limit fail before anything is allocated.
        assert!(unsupported(base(1 << 20, 1 << 20, vec![8; 3], 2, 1)).contains("pixels"));
        let mut tags = base(4, 4, vec![8; 3], 2, 5);
        tags.push((tag::TILE_WIDTH, V::L(vec![1 << 30])));
        tags.push((tag::TILE_LENGTH, V::L(vec![1 << 30])));
        assert!(decode(&build(false, tags, &[vec![0x80]], true)).is_err());
        // An uncompressed strip shorter than the picture.
        assert!(decode(&build(false, base(64, 64, vec![8; 3], 2, 1), &[vec![1; 100]], false)).is_err());
        // A strip past the end of the file.
        let mut file = build(false, base(4, 1, vec![8], 1, 1), &[vec![1, 2, 3, 4]], false);
        assert!(decode(&file).is_ok());
        let entry = file.windows(8).position(|w| w == [0x17, 0x01, 4, 0, 1, 0, 0, 0]).unwrap();
        file[entry + 8] = 200;
        assert!(decode(&file).is_err());
    }

    #[test]
    fn broken_files_fail_without_panicking() {
        let px = pattern(23, 17, true);
        let good = encode(23, 17, &px, true).unwrap();
        for cut in 0..good.len() {
            let _ = decode(&good[..cut]);
        }
        let mut s = 7u32;
        for _ in 0..3000 {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let mut bad = good.clone();
            let at = s as usize % bad.len();
            bad[at] ^= 1 << (s >> 24 & 7);
            if s & 0x100 != 0 {
                bad[(s >> 9) as usize % good.len()] = (s >> 3) as u8;
            }
            let _ = decode(&bad);
        }
    }
}
