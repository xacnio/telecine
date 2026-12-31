//! BMP files and the bitmaps inside ICO files, as Microsoft documents
//! BITMAPCOREHEADER, BITMAPINFOHEADER and BITMAPV4HEADER/V5HEADER: 1 to
//! 32 bits a pixel, palettes, bit fields, RLE8 and RLE4. Written as 24-bit
//! pictures.

use crate::error::{Error, Result};
use crate::image::{Decoded, MAX_PIXELS};

fn broken(why: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("a broken BMP file: {why}"))
}

/// Whether `data` starts like a BMP file.
pub(crate) fn is_bmp(data: &[u8]) -> bool {
    data.len() >= 18 && data.starts_with(b"BM")
}

fn u16_at(data: &[u8], at: usize) -> Option<u16> {
    data.get(at..at + 2).map(|b| u16::from_le_bytes([b[0], b[1]]))
}

fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    data.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// A BMP file.
pub(crate) fn decode(data: &[u8]) -> Result<Decoded> {
    if !is_bmp(data) {
        return Err(broken("no BMP header"));
    }
    let pixels_at = u32_at(data, 10).ok_or_else(|| broken("cut off"))? as usize;
    dib(&data[14..], pixels_at.checked_sub(14), false)
}

/// A bitmap without the file header, as an ICO file holds it. In an ICO
/// file it is twice as tall as the picture, for the AND mask after it.
pub(crate) fn decode_dib(dib_data: &[u8], ico: bool) -> Result<Decoded> {
    dib(dib_data, None, ico)
}

/// One colour channel of a bit field: its mask's shift and the largest value.
#[derive(Clone, Copy)]
struct Field {
    shift: u32,
    max: u32,
}

impl Field {
    fn new(mask: u32) -> Self {
        if mask == 0 {
            return Self { shift: 0, max: 0 };
        }
        let shift = mask.trailing_zeros();
        Self { shift, max: mask >> shift }
    }

    /// The channel of `px` brought to 8 bits: shorter ones by repeating
    /// their bits, longer ones by their high bits, as Windows does it.
    #[inline]
    fn get(self, px: u32) -> u8 {
        let v = (px >> self.shift) & self.max;
        let bits = 32 - self.max.leading_zeros();
        match bits {
            0 => 0,
            8 => v as u8,
            9.. => (v >> (bits - 8)) as u8,
            _ => {
                let mut r = v << (8 - bits);
                let mut have = bits;
                while have < 8 {
                    r |= r >> have;
                    have *= 2;
                }
                r as u8
            }
        }
    }
}

fn dib(data: &[u8], pixels_at: Option<usize>, ico: bool) -> Result<Decoded> {
    let size = u32_at(data, 0).ok_or_else(|| broken("cut off"))? as usize;
    let core = size == 12;
    if !core && !(16..=124).contains(&size) || data.len() < size {
        return Err(broken("an unknown header"));
    }
    let (width, height, bpp, compression) = if core {
        let w = u16_at(data, 4).unwrap_or(0) as i64;
        let h = u16_at(data, 6).unwrap_or(0) as i16 as i64;
        (w, h, u16_at(data, 10).unwrap_or(0), 0)
    } else {
        let w = u32_at(data, 4).unwrap_or(0) as i32 as i64;
        let h = u32_at(data, 8).unwrap_or(0) as i32 as i64;
        (w, h, u16_at(data, 14).unwrap_or(0), u32_at(data, 16).filter(|_| size >= 20).unwrap_or(0))
    };
    let top_down = height < 0;
    let mut height = height.unsigned_abs();
    if ico {
        height /= 2;
    }
    if width <= 0 || height == 0 {
        return Err(broken("an empty picture"));
    }
    let (w, h) = (width as usize, height as usize);
    if w as u64 * h as u64 > MAX_PIXELS {
        return Err(Error::Unsupported(format!("a {w}x{h} BMP picture; at most {MAX_PIXELS} pixels are read")));
    }
    // OS/2's 64-byte header numbers its own compressions 3 and 4.
    if size == 64 && matches!(compression, 3 | 4) {
        return Err(Error::Unsupported("OS/2 BMP pictures with Huffman or RLE24 compression".into()));
    }
    match (compression, bpp) {
        (0, 1 | 4 | 8 | 16 | 24 | 32) | (1, 8) | (2, 4) | (3 | 6, 16 | 32) => {}
        (4 | 5, _) => return Err(Error::Unsupported("BMP files holding JPEG or PNG".into())),
        _ => return Err(broken(format!("{bpp} bits a pixel with compression {compression}"))),
    }

    // Bit fields: in the header from V2 on, else after it.
    let mut after = size;
    let masks = if matches!(compression, 3 | 6) {
        let at = if size >= 52 { 40 } else { size };
        let n = if size >= 56 || compression == 6 { 4 } else { 3 };
        if size < 52 {
            after += 4 * n;
        }
        let m: Vec<u32> = (0..n).map(|i| u32_at(data, at + 4 * i).ok_or_else(|| broken("cut off bit fields"))).collect::<Result<_>>()?;
        // Windows takes an alpha mask from V4 and V5 headers only.
        let alpha = if size >= 108 || compression == 6 { m.get(3).copied().unwrap_or(0) } else { 0 };
        [m[0], m[1], m[2], alpha]
    } else if bpp == 16 {
        [0x7c00, 0x03e0, 0x001f, 0]
    } else if ico {
        // Icons keep alpha in the fourth byte.
        [0xff_0000, 0xff00, 0xff, 0xff00_0000]
    } else {
        [0xff_0000, 0xff00, 0xff, 0]
    };

    // The palette, as many entries as the header says and the file holds.
    let mut palette = Vec::new();
    if bpp <= 8 {
        let entry = if core { 3 } else { 4 };
        let used = if core { 0 } else { u32_at(data, 32).filter(|_| size >= 36).unwrap_or(0) as usize };
        let count = if used == 0 || used > 1 << bpp { 1 << bpp } else { used };
        let end = pixels_at.unwrap_or(usize::MAX).min(data.len());
        for i in 0..count {
            let at = after + i * entry;
            if at + 3 > end {
                break;
            }
            palette.push([data[at], data[at + 1], data[at + 2]]);
        }
        after += count * entry;
    }
    let start = pixels_at.unwrap_or(after);
    let src = data.get(start..).ok_or_else(|| broken("the pixels lie past the end"))?;
    let stride = (w * bpp as usize).div_ceil(32) * 4;
    // Nothing is allocated for more pixels than the data can describe: a
    // row of stored pixels each, or at most a 255 x 255 jump for four RLE bytes.
    let runs = matches!(compression, 1 | 2);
    if runs && w as u64 * h as u64 > (src.len() as u64 + 4) * 65025 / 4 {
        return Err(broken("too little data for the picture"));
    }
    if !runs && src.len() < stride * (h - 1) + (w * bpp as usize).div_ceil(8) {
        return Err(broken("the pixels are cut off"));
    }

    let mut pixels = vec![0u8; w * h * 4];
    // Rows are stored bottom up unless the height is negative.
    let row_of = |y: usize| if top_down { y } else { h - 1 - y };
    let colour = |i: u8| palette.get(i as usize).map_or([0, 0, 0, 255], |&[b, g, r]| [b, g, r, 255]);
    match compression {
        1 | 2 => {
            // What the runs skip stays black, as Windows leaves it.
            for px in pixels.as_chunks_mut::<4>().0 {
                px[3] = 255;
            }
            rle(src, bpp == 4, w, h, &mut |x, y, i| {
            let at = (row_of(y) * w + x) * 4;
            pixels[at..at + 4].copy_from_slice(&colour(i));
        })?
        }
        _ => {
            let fields = masks.map(Field::new);
            for y in 0..h {
                let line = &src[y * stride..];
                let out = &mut pixels[row_of(y) * w * 4..][..w * 4];
                let out = out.as_chunks_mut::<4>().0;
                match bpp {
                    1 | 4 | 8 => {
                        let bits = bpp as usize;
                        for (x, px) in out.iter_mut().enumerate() {
                            let bit = x * bits;
                            *px = colour((line[bit / 8] >> (8 - bits - bit % 8)) & ((1 << bits) - 1) as u8);
                        }
                    }
                    24 if compression == 0 => {
                        for (px, s) in out.iter_mut().zip(line.as_chunks::<3>().0) {
                            *px = [s[0], s[1], s[2], 255];
                        }
                    }
                    _ => {
                        let bytes = bpp as usize / 8;
                        // Windows reads no alpha from 16-bit pixels.
                        let alpha = if bpp == 16 { Field::new(0) } else { fields[3] };
                        for (x, px) in out.iter_mut().enumerate() {
                            let s = &line[x * bytes..];
                            let v = if bytes == 2 { u16::from_le_bytes([s[0], s[1]]) as u32 } else { u32::from_le_bytes([s[0], s[1], s[2], s[3]]) };
                            let a = if alpha.max == 0 { 255 } else { alpha.get(v) };
                            *px = [fields[2].get(v), fields[1].get(v), fields[0].get(v), a];
                        }
                    }
                }
            }
            if ico {
                let mask = src.get(stride * h..).unwrap_or_default();
                apply_and_mask(&mut pixels, mask, w, h, bpp == 32);
            }
        }
    }
    // A V5 header may carry its ICC profile, at an offset from the header.
    let mut icc = None;
    if size >= 124 && u32_at(data, 56) == Some(0x4d42_4544) {
        let (at, len) = (u32_at(data, 112).unwrap_or(0) as usize, u32_at(data, 116).unwrap_or(0) as usize);
        icc = data.get(at..at.saturating_add(len)).filter(|p| !p.is_empty()).map(<[u8]>::to_vec);
    }
    Ok(Decoded { width: w as u32, height: h as u32, pixels, icc, orientation: 1 })
}

/// An ICO bitmap's AND mask as transparency, unless its 32-bit colours
/// have an alpha channel of their own.
fn apply_and_mask(pixels: &mut [u8], mask: &[u8], w: usize, h: usize, has_alpha: bool) {
    let px = pixels.as_chunks_mut::<4>().0;
    if has_alpha && px.iter().any(|p| p[3] != 0) {
        return;
    }
    let stride = w.div_ceil(32) * 4;
    for y in 0..h {
        let line = mask.get(y * stride..(y + 1) * stride);
        for x in 0..w {
            let clear = line.is_some_and(|l| l[x / 8] >> (7 - x % 8) & 1 == 1);
            let p = &mut px[(h - 1 - y) * w + x];
            p[3] = if clear { 0 } else { 255 };
            if clear {
                *p = [0; 4];
            }
        }
    }
}

/// Runs of RLE8 or RLE4 data, bottom row first; `put` gets each pixel's
/// column, row from the bottom and palette index. Pixels the data skips
/// are left alone.
fn rle(src: &[u8], four: bool, w: usize, h: usize, put: &mut dyn FnMut(usize, usize, u8)) -> Result<()> {
    let (mut x, mut y, mut i) = (0usize, 0usize, 0usize);
    let mut set = |x: usize, y: usize, v: u8| {
        if x < w && y < h {
            put(x, y, v);
        }
    };
    while i + 1 < src.len() && y < h {
        let (n, v) = (src[i] as usize, src[i + 1]);
        i += 2;
        if n > 0 {
            for k in 0..n {
                let index = if four { if k % 2 == 0 { v >> 4 } else { v & 15 } } else { v };
                set(x + k, y, index);
            }
            x += n;
            continue;
        }
        match v {
            0 => (x, y) = (0, y + 1),
            1 => return Ok(()),
            2 => {
                let d = src.get(i..i + 2).ok_or_else(|| broken("a cut off RLE delta"))?;
                x += d[0] as usize;
                y += d[1] as usize;
                i += 2;
            }
            n => {
                let n = n as usize;
                let bytes = if four { n.div_ceil(2) } else { n };
                let run = src.get(i..i + bytes).ok_or_else(|| broken("a cut off RLE run"))?;
                for k in 0..n {
                    let index = if four { if k % 2 == 0 { run[k / 2] >> 4 } else { run[k / 2] & 15 } } else { run[k] };
                    set(x + k, y, index);
                }
                x += n;
                i += bytes.next_multiple_of(2);
            }
        }
    }
    Ok(())
}

/// A 24-bit BMP file of BGRA pixels, alpha dropped, bottom row first.
pub(crate) fn encode(width: u32, height: u32, bgra: &[u8]) -> Result<Vec<u8>> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || bgra.len() != w * h * 4 || w > i32::MAX as usize || h > i32::MAX as usize {
        return Err(Error::Unsupported(format!("a {width}x{height} BMP picture of {} bytes", bgra.len())));
    }
    let stride = (w * 3).next_multiple_of(4);
    let file = 54 + stride * h;
    if file > u32::MAX as usize {
        return Err(Error::Unsupported("BMP files larger than 4 GB".into()));
    }
    let mut out = Vec::with_capacity(file);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(file as u32).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(h as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    // No image size or resolution, as Windows writes them.
    out.extend_from_slice(&[0; 20]);
    for row in bgra.chunks_exact(w * 4).rev() {
        for px in row.as_chunks::<4>().0 {
            out.extend_from_slice(&px[..3]);
        }
        out.resize(out.len() + stride - w * 3, 0);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bitmap: a header of `size` bytes with `masks` after a 40-byte one
    /// or in a longer one, the palette and the pixels.
    #[allow(clippy::too_many_arguments)]
    fn dib(size: u32, w: i32, h: i32, bpp: u16, compression: u32, masks: &[u32], palette: &[[u8; 4]], pixels: &[u8]) -> Vec<u8> {
        let mut d = Vec::new();
        for v in [size, w as u32, h as u32] {
            d.extend_from_slice(&v.to_le_bytes());
        }
        d.extend_from_slice(&1u16.to_le_bytes());
        d.extend_from_slice(&bpp.to_le_bytes());
        for v in [compression, pixels.len() as u32, 0, 0, palette.len() as u32, 0] {
            d.extend_from_slice(&v.to_le_bytes());
        }
        let mut m: Vec<u8> = masks.iter().flat_map(|m| m.to_le_bytes()).collect();
        if size > 40 {
            m.resize(size as usize - 40, 0);
        }
        d.extend_from_slice(&m);
        for p in palette {
            d.extend_from_slice(p);
        }
        d.extend_from_slice(pixels);
        d
    }

    /// A BMP file around a bitmap whose last `pixels` bytes are its pixels.
    fn file(dib: &[u8], pixels: usize) -> Vec<u8> {
        let mut f = b"BM".to_vec();
        f.extend_from_slice(&((14 + dib.len()) as u32).to_le_bytes());
        f.extend_from_slice(&[0; 4]);
        f.extend_from_slice(&((14 + dib.len() - pixels) as u32).to_le_bytes());
        f.extend_from_slice(dib);
        f
    }

    fn palette() -> Vec<[u8; 4]> {
        (0..16).map(|i| [i * 16, 255 - i * 16, 7 * i, 0]).collect()
    }

    fn bgr(p: [u8; 4]) -> [u8; 4] {
        [p[0], p[1], p[2], 255]
    }

    #[test]
    fn round_trips_24_bit() {
        for (w, h) in [(1u32, 1u32), (3, 2), (37, 23), (128, 64)] {
            let px: Vec<u8> = (0..w * h).flat_map(|i| [(i * 3) as u8, (i / 7) as u8, (i ^ 0x55) as u8, 255]).collect();
            let data = encode(w, h, &px).unwrap();
            assert_eq!(data.len(), 54 + (w as usize * 3).next_multiple_of(4) * h as usize);
            let back = decode(&data).unwrap();
            assert_eq!((back.width, back.height), (w, h));
            assert!(back.pixels == px);
        }
        assert!(encode(2, 2, &[0; 3]).is_err());
    }

    #[test]
    fn palettes_and_bit_fields() {
        let pal = palette();
        // 4 bits, 3x2, bottom row first, rows padded to four bytes.
        let pixels = [0x12, 0x30, 0, 0, 0x45, 0x60, 0, 0];
        let d = decode(&file(&dib(40, 3, 2, 4, 0, &[], &pal, &pixels), 8)).unwrap();
        let want: Vec<u8> = [4, 5, 6, 1, 2, 3].iter().flat_map(|&i| bgr(pal[i])).collect();
        assert_eq!(d.pixels, want);
        // 1 bit.
        let d = decode(&file(&dib(40, 3, 1, 1, 0, &[], &pal[..2], &[0b1010_0000, 0, 0, 0]), 4)).unwrap();
        assert_eq!(d.pixels, [bgr(pal[1]), bgr(pal[0]), bgr(pal[1])].concat());
        // 16-bit 565 bit fields: bits repeated up to 8.
        let px = [31u16 << 11 | 1 << 5 | 1, 1 << 11 | 63 << 5 | 16];
        let raw: Vec<u8> = px.iter().flat_map(|v| v.to_le_bytes()).collect();
        let d = decode(&file(&dib(40, 2, 1, 16, 3, &[0xf800, 0x07e0, 0x001f], &[], &raw), 4)).unwrap();
        assert_eq!(d.pixels, [8, 4, 255, 255, 132, 255, 8, 255]);
        // 16-bit default 555; no alpha from 16-bit pixels even with a mask.
        let d = decode(&file(&dib(124, 1, 1, 16, 3, &[0x7c00, 0x03e0, 0x001f, 0x8000], &[], &[0x1f, 0x00, 0, 0]), 4)).unwrap();
        assert_eq!(d.pixels, [255, 0, 0, 255]);
        let d = decode(&file(&dib(40, 1, 1, 16, 0, &[], &[], &[0x00, 0x7c, 0, 0]), 4)).unwrap();
        assert_eq!(d.pixels, [0, 0, 255, 255]);
        // 32 bits: alpha from a V4 or V5 mask, not from plain pixels.
        let raw = [1, 2, 3, 77];
        assert_eq!(decode(&file(&dib(40, 1, 1, 32, 0, &[], &[], &raw), 4)).unwrap().pixels, [1, 2, 3, 255]);
        let masks = [0xff_0000, 0xff00, 0xff, 0xff00_0000];
        assert_eq!(decode(&file(&dib(108, 1, 1, 32, 3, &masks, &[], &raw), 4)).unwrap().pixels, [1, 2, 3, 77]);
        assert_eq!(decode(&file(&dib(56, 1, 1, 32, 3, &masks, &[], &raw), 4)).unwrap().pixels, [1, 2, 3, 255]);
    }

    #[test]
    fn rle_runs_deltas_and_top_down() {
        let pal = palette();
        // RLE8 on 5x3: a run, a delta, end of line, an absolute run, end.
        let rle8 = [3, 1, 0, 2, 1, 1, 2, 5, 0, 0, 0, 3, 9, 10, 11, 0, 0, 1];
        let d = decode(&file(&dib(40, 5, 3, 8, 1, &[], &pal, &rle8), rle8.len())).unwrap();
        let black = [0, 0, 0, 255];
        let row = |y: usize| d.pixels[(2 - y) * 20..(3 - y) * 20].to_vec();
        assert_eq!(row(0), [bgr(pal[1]), bgr(pal[1]), bgr(pal[1]), black, black].concat());
        assert_eq!(row(1), [black, black, black, black, bgr(pal[5])].concat());
        assert_eq!(row(2), [bgr(pal[9]), bgr(pal[10]), bgr(pal[11]), black, black].concat());
        // RLE4: nibbles alternate; an absolute run of three is padded to two bytes.
        let rle4 = [3, 0x12, 0, 0, 0, 3, 0x9a, 0xb0, 0, 1];
        let d = decode(&file(&dib(40, 3, 2, 4, 2, &[], &pal, &rle4), rle4.len())).unwrap();
        assert_eq!(d.pixels[12..], [bgr(pal[1]), bgr(pal[2]), bgr(pal[1])].concat());
        assert_eq!(d.pixels[..12], [bgr(pal[9]), bgr(pal[10]), bgr(pal[11])].concat());
        // Top-down 24-bit.
        let raw = [1, 2, 3, 0, 4, 5, 6, 0];
        let d = decode(&file(&dib(40, 1, -2, 24, 0, &[], &[], &raw), 8)).unwrap();
        assert_eq!(d.pixels, [1, 2, 3, 255, 4, 5, 6, 255]);
    }

    #[test]
    fn os2_headers_icons_and_profiles() {
        // OS/2 1.x: a 12-byte header and three-byte palette entries.
        let mut core = 12u32.to_le_bytes().to_vec();
        for v in [2u16, 1, 1, 8] {
            core.extend_from_slice(&v.to_le_bytes());
        }
        core.extend((0..256).flat_map(|i| [i as u8, 0, 255 - i as u8]));
        core.extend_from_slice(&[7, 200, 0, 0]);
        assert_eq!(decode(&file(&core, 4)).unwrap().pixels, [7, 0, 248, 255, 200, 0, 55, 255]);

        // An icon bitmap: 24 bits twice as tall, then an AND mask.
        let mut xor = Vec::new();
        for y in 0..2u8 {
            xor.extend_from_slice(&[10, 20, y, 11, 21, y, 0, 0]);
        }
        let and = [0b0100_0000, 0, 0, 0, 0b1000_0000, 0, 0, 0];
        let d = decode_dib(&dib(40, 2, 4, 24, 0, &[], &[], &[xor.clone(), and.to_vec()].concat()), true).unwrap();
        assert_eq!((d.width, d.height), (2, 2));
        assert_eq!(d.pixels, [0, 0, 0, 0, 11, 21, 1, 255, 10, 20, 0, 255, 0, 0, 0, 0]);
        // 32-bit icons with alpha of their own ignore the mask.
        let px32 = [1, 2, 3, 128, 4, 5, 6, 0];
        let d = decode_dib(&dib(40, 2, 2, 32, 0, &[], &[], &[px32.to_vec(), vec![0xc0, 0, 0, 0]].concat()), true).unwrap();
        assert_eq!(d.pixels, px32);

        // A V5 header with its profile embedded after the pixels.
        let mut v5 = dib(124, 1, 1, 24, 0, &[], &[], &[9, 8, 7, 0]);
        v5[56..60].copy_from_slice(&0x4d42_4544u32.to_le_bytes());
        let at = v5.len() as u32;
        v5[112..116].copy_from_slice(&at.to_le_bytes());
        v5[116..120].copy_from_slice(&5u32.to_le_bytes());
        v5.extend_from_slice(b"prof!");
        let mut f = file(&v5, 9);
        f[10..14].copy_from_slice(&(14u32 + 124).to_le_bytes());
        let d = decode(&f).unwrap();
        assert_eq!((d.pixels.as_slice(), d.icc.as_deref()), (&[9u8, 8, 7, 255][..], Some(&b"prof!"[..])));
    }

    #[test]
    fn broken_files_fail_without_panicking() {
        assert!(decode(b"BM").is_err());
        assert!(decode(&file(&dib(40, 1 << 20, 1 << 20, 24, 0, &[], &[], &[]), 0)).is_err());
        assert!(decode(&file(&dib(40, 0, 5, 24, 0, &[], &[], &[]), 0)).is_err());
        assert!(decode(&file(&dib(40, 4, 4, 24, 0, &[], &[], &[0; 20]), 20)).is_err());
        assert!(decode(&file(&dib(40, 4, 4, 24, 4, &[], &[], &[0; 64]), 64)).is_err());
        let pal = palette();
        let rle8 = [3, 1, 0, 2, 1, 1, 2, 5, 0, 0, 0, 3, 9, 10, 11, 0, 0, 1];
        let samples = [
            encode(7, 5, &[90; 140]).unwrap(),
            file(&dib(40, 5, 3, 8, 1, &[], &pal, &rle8), rle8.len()),
            file(&dib(124, 3, 2, 32, 3, &[0xff_0000, 0xff00, 0xff, 0xff00_0000], &[], &[7; 24]), 24),
            file(&dib(40, 9, 3, 4, 0, &[], &pal, &[0x35; 24]), 24),
        ];
        let mut s = 99u32;
        for good in &samples {
            for cut in 0..good.len() {
                let _ = decode(&good[..cut]);
                let _ = decode_dib(good.get(14..cut).unwrap_or_default(), true);
            }
            for _ in 0..2000 {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                let mut bad = good.clone();
                bad[s as usize % good.len()] ^= 1 << (s >> 24 & 7);
                bad[(s >> 7) as usize % good.len()] = (s >> 16) as u8;
                let _ = decode(&bad);
            }
        }
    }
}
