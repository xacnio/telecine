//! PNG files (W3C PNG, third edition): every colour type and bit depth,
//! Adam7 interlacing, transparency chunks, colour chunks and Exif, and APNG
//! animations. Reading in `decode`, writing in `encode`.

mod decode;
mod encode;

pub(crate) use decode::{decode, decode_animation};
pub(crate) use encode::{encode, encode_animation};

/// The eight bytes every PNG file starts with.
const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1a, b'\n'];

/// Whether `data` starts like a PNG file.
pub(crate) fn is_png(data: &[u8]) -> bool {
    data.starts_with(&SIGNATURE)
}

/// Adds a chunk: length, type, data and CRC.
fn chunk(out: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(body);
    let crc = crate::zlib::crc32(crate::zlib::crc32(0, tag), body);
    out.extend_from_slice(&crc.to_be_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Decoded;

    /// Bytes from a small xorshift generator.
    fn noise(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as u8
            })
            .collect()
    }

    fn channels(colour: u8) -> usize {
        [1, 0, 3, 1, 2, 0, 4][colour as usize]
    }

    /// A PNG file of samples from `sample(x, y, channel)`, its rows filtered
    /// in turn by each filter, with `extra` chunks before the data.
    fn make(w: usize, h: usize, depth: u8, colour: u8, interlaced: bool, sample: impl Fn(usize, usize, usize) -> u16, extra: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let ch = channels(colour);
        let bits = depth as usize * ch;
        let step = (bits / 8).max(1);
        let passes: Vec<(usize, usize, usize, usize)> =
            if interlaced { vec![(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)] } else { vec![(0, 0, 1, 1)] };
        let mut raw = Vec::new();
        let mut row_count = 0;
        for (x0, y0, dx, dy) in passes {
            let (pw, ph) = (w.saturating_sub(x0).div_ceil(dx), h.saturating_sub(y0).div_ceil(dy));
            if pw == 0 || ph == 0 {
                continue;
            }
            let stride = (pw * bits).div_ceil(8);
            let mut prev = vec![0u8; stride];
            for py in 0..ph {
                let mut row = vec![0u8; stride];
                for px in 0..pw {
                    for c in 0..ch {
                        let v = sample(x0 + px * dx, y0 + py * dy, c);
                        let bit = (px * ch + c) * depth as usize;
                        match depth {
                            16 => row[bit / 8..bit / 8 + 2].copy_from_slice(&v.to_be_bytes()),
                            8 => row[bit / 8] = v as u8,
                            d => row[bit / 8] |= (v as u8) << (8 - d as usize - bit % 8),
                        }
                    }
                }
                let filter = row_count % 5;
                row_count += 1;
                raw.push(filter as u8);
                for i in 0..stride {
                    let a = if i >= step { row[i - step] } else { 0 };
                    let (b, c) = (prev[i], if i >= step { prev[i - step] } else { 0 });
                    let p = match filter {
                        0 => 0,
                        1 => a,
                        2 => b,
                        3 => ((a as u16 + b as u16) / 2) as u8,
                        _ => {
                            let (pa, pb, pc) = ((b as i16 - c as i16).abs(), (a as i16 - c as i16).abs(), (a as i16 + b as i16 - 2 * c as i16).abs());
                            if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c }
                        }
                    };
                    raw.push(row[i].wrapping_sub(p));
                }
                prev = row;
            }
        }
        let mut out = SIGNATURE.to_vec();
        let mut header = (w as u32).to_be_bytes().to_vec();
        header.extend_from_slice(&(h as u32).to_be_bytes());
        header.extend_from_slice(&[depth, colour, 0, 0, interlaced as u8]);
        chunk(&mut out, b"IHDR", &header);
        for (tag, body) in extra {
            chunk(&mut out, tag, body);
        }
        // Split across IDAT chunks, as writers do.
        let data = crate::zlib::compress(&raw, 6);
        for part in data.chunks(7) {
            chunk(&mut out, b"IDAT", part);
        }
        chunk(&mut out, b"IEND", &[]);
        out
    }

    fn pixel(d: &Decoded, x: usize, y: usize) -> [u8; 4] {
        let i = (y * d.width as usize + x) * 4;
        [d.pixels[i], d.pixels[i + 1], d.pixels[i + 2], d.pixels[i + 3]]
    }

    fn to8(v: u16, depth: u8) -> u8 {
        match depth {
            16 => (v >> 8) as u8,
            d => (v as u32 * 255 / ((1 << d) - 1)) as u8,
        }
    }

    #[test]
    fn every_colour_type_depth_and_interlace() {
        let (w, h) = (19, 11);
        for (colour, depths) in [(0u8, &[1u8, 2, 4, 8, 16][..]), (2, &[8, 16]), (3, &[1, 2, 4, 8]), (4, &[8, 16]), (6, &[8, 16])] {
            for &depth in depths {
                for interlaced in [false, true] {
                    let max = ((1u32 << depth) - 1) as usize;
                    let sample = |x: usize, y: usize, c: usize| ((x * 7 + y * 13 + c * 29 + x * y) % (max + 1)) as u16;
                    let palette: Vec<u8> = (0..=max.min(255)).flat_map(|i| [i as u8, 255 - i as u8, (i * 3) as u8]).collect();
                    let extra = if colour == 3 { vec![(b"PLTE", palette.clone())] } else { vec![] };
                    let file = make(w, h, depth, colour, interlaced, sample, &extra);
                    let d = decode(&file).unwrap_or_else(|e| panic!("colour {colour} depth {depth}: {e}"));
                    assert_eq!((d.width, d.height), (w as u32, h as u32));
                    for y in 0..h {
                        for x in 0..w {
                            let v = |c| to8(sample(x, y, c), depth);
                            let want = match colour {
                                0 => [v(0), v(0), v(0), 255],
                                2 => [v(2), v(1), v(0), 255],
                                3 => {
                                    let i = sample(x, y, 0) as usize * 3;
                                    [palette[i + 2], palette[i + 1], palette[i], 255]
                                }
                                4 => [v(0), v(0), v(0), v(1)],
                                _ => [v(2), v(1), v(0), v(3)],
                            };
                            assert_eq!(pixel(&d, x, y), want, "colour {colour} depth {depth} interlaced {interlaced} at {x},{y}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn transparency_chunks() {
        // A grey key at 16 bits matches all 16 bits.
        let file = make(4, 1, 16, 0, false, |x, _, _| [0x1234, 0x1235, 0x1234, 0][x], &[(b"tRNS", vec![0x12, 0x34])]);
        let alphas: Vec<u8> = decode(&file).unwrap().pixels.iter().skip(3).step_by(4).copied().collect();
        assert_eq!(alphas, [0, 255, 0, 255]);
        let file = make(3, 1, 8, 2, true, |x, _, c| (x * 10 + c) as u16, &[(b"tRNS", vec![0, 10, 0, 11, 0, 12])]);
        let alphas: Vec<u8> = decode(&file).unwrap().pixels.iter().skip(3).step_by(4).copied().collect();
        assert_eq!(alphas, [255, 0, 255]);
        // Palette alpha for the first entries; indices past the palette are black.
        let file = make(4, 1, 2, 3, false, |x, _, _| x as u16, &[(b"PLTE", vec![10, 20, 30, 40, 50, 60, 70, 80, 90]), (b"tRNS", vec![0, 128])]);
        let d = decode(&file).unwrap();
        assert_eq!(d.pixels, [30, 20, 10, 0, 60, 50, 40, 128, 90, 80, 70, 255, 0, 0, 0, 255]);
    }

    #[test]
    fn round_trips_exactly() {
        for (w, h, alpha) in [(1, 1, false), (1, 1, true), (13, 7, false), (13, 7, true), (300, 200, false), (64, 300, true)] {
            let mut pixels = noise(w * h * 4, (w * h) as u32);
            for (i, p) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                // Smooth parts and noisy parts.
                if (i / w) % 3 != 0 {
                    *p = [(i % w) as u8, (i / w) as u8, ((i % w) ^ (i / w)) as u8, p[3]];
                }
                if !alpha {
                    p[3] = 255;
                }
            }
            let file = encode(w as u32, h as u32, &pixels).unwrap();
            let d = decode(&file).unwrap();
            assert_eq!((d.width, d.height, d.orientation), (w as u32, h as u32, 1));
            assert_eq!(d.pixels, pixels, "{w}x{h}");
            // Opaque pictures are written without alpha.
            assert_eq!(file[25], if alpha { 6 } else { 2 });
        }
        // A gradient filters well.
        let gradient: Vec<u8> = (0..512 * 512).flat_map(|i| [(i % 512 / 2) as u8, (i / 512 / 2) as u8, 128, 255]).collect();
        assert!(encode(512, 512, &gradient).unwrap().len() < 20_000);
        assert!(encode(0, 1, &[]).is_err() && encode(2, 2, &[0; 15]).is_err());
    }

    #[test]
    fn colour_chunks() {
        let grey = |_: usize, _: usize, _: usize| 128u16;
        // Stored gamma 1.0: linear light 128/255 is about 188 in sRGB.
        let file = make(2, 2, 8, 2, false, grey, &[(b"gAMA", 100_000u32.to_be_bytes().to_vec())]);
        assert!(decode(&file).unwrap().pixels[..3].iter().all(|&v| (v as i32 - 188).abs() <= 1));
        // sRGB's own gamma, or an sRGB chunk, leave the pixels alone.
        for extra in [vec![(b"gAMA", 45455u32.to_be_bytes().to_vec())], vec![(b"sRGB", vec![0]), (b"gAMA", 100_000u32.to_be_bytes().to_vec())]] {
            assert_eq!(decode(&make(2, 2, 8, 2, false, grey, &extra)).unwrap().pixels[..4], [128, 128, 128, 255]);
        }
        // An ICC profile comes back to be converted.
        let profile = crate::icc::build(b"RGB ", Some(crate::icc::tests::adobe_rgb()), &crate::icc::tests::gamma_curve(2.2));
        let mut body = b"Adobe\0\0".to_vec();
        body.extend_from_slice(&crate::zlib::compress(&profile, 9));
        let d = decode(&make(2, 2, 8, 2, false, grey, &[(b"iCCP", body)])).unwrap();
        assert_eq!(d.icc.as_deref(), Some(&profile[..]));
        assert_eq!(d.pixels[..4], [128, 128, 128, 255]);
        // Exif's orientation.
        let exif = [b"MM\0*\0\0\0\x08\0\x01".as_slice(), &[0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0], &[0, 0, 0, 0]].concat();
        assert_eq!(decode(&make(2, 2, 8, 2, false, grey, &[(b"eXIf", exif)])).unwrap().orientation, 6);
    }

    /// An APNG of a 4x2 canvas: the IDAT frame red; then green over the left
    /// half, disposed of to the frame before; then half-transparent blue
    /// over the right half, blended, disposed of to clear.
    fn apng() -> Vec<u8> {
        let mut out = SIGNATURE.to_vec();
        chunk(&mut out, b"IHDR", &[0, 0, 0, 4, 0, 0, 0, 2, 8, 6, 0, 0, 0]);
        chunk(&mut out, b"acTL", &[0, 0, 0, 4, 0, 0, 0, 3]);
        let control = |seq: u32, w: u32, x: u32, ms: u16, dispose: u8, blend: u8| {
            let mut c = Vec::new();
            for v in [seq, w, 2, x, 0] {
                c.extend_from_slice(&v.to_be_bytes());
            }
            c.extend_from_slice(&ms.to_be_bytes());
            c.extend_from_slice(&1000u16.to_be_bytes());
            c.extend_from_slice(&[dispose, blend]);
            c
        };
        let rows = |w: usize, px: [u8; 4]| crate::zlib::compress(&(0..2).flat_map(|_| std::iter::once(0).chain(px.repeat(w))).collect::<Vec<u8>>(), 6);
        chunk(&mut out, b"fcTL", &control(0, 4, 0, 100, 0, 0));
        chunk(&mut out, b"IDAT", &rows(4, [255, 0, 0, 255]));
        chunk(&mut out, b"fcTL", &control(1, 2, 0, 50, 2, 0));
        chunk(&mut out, b"fdAT", &[&2u32.to_be_bytes()[..], &rows(2, [0, 255, 0, 255])].concat());
        chunk(&mut out, b"fcTL", &control(3, 2, 2, 0, 1, 1));
        chunk(&mut out, b"fdAT", &[&4u32.to_be_bytes()[..], &rows(2, [0, 0, 255, 128])].concat());
        chunk(&mut out, b"fcTL", &control(5, 4, 0, 30, 0, 1));
        chunk(&mut out, b"fdAT", &[&6u32.to_be_bytes()[..], &rows(4, [0, 0, 0, 0])].concat());
        chunk(&mut out, b"IEND", &[]);
        out
    }

    #[test]
    fn apng_frames_blend_and_dispose() {
        let file = apng();
        let a = decode_animation(&file, usize::MAX).unwrap();
        assert_eq!((a.width, a.height, a.loops, a.frames.len()), (4, 2, 3, 4));
        let red = [0, 0, 255, 255];
        let row = |f: usize| a.frames[f].pixels[..16].to_vec();
        assert_eq!(row(0), red.repeat(4));
        assert_eq!(row(1), [[0, 255, 0, 255], [0, 255, 0, 255], red, red].concat());
        // Back to red under the green, then blue half over red.
        assert_eq!(row(2), [red, red, [128, 0, 127, 255], [128, 0, 127, 255]].concat());
        // The blue frame cleared its half; the last frame is see-through over it.
        assert_eq!(row(3), [red, red, [0; 4], [0; 4]].concat());
        let times: Vec<u128> = a.frames.iter().map(|f| f.duration.as_millis()).collect();
        assert_eq!(times, [100, 50, 0, 30]);
        // As a still picture, the IDAT frame.
        assert_eq!(decode(&file).unwrap().pixels, red.repeat(8));
        assert_eq!(decode_animation(&file, 2).unwrap().frames.len(), 2);
    }

    #[test]
    fn broken_files_fail_without_panicking() {
        let pixels: Vec<u8> = noise(37 * 23 * 4, 9);
        let file = encode(37, 23, &pixels).unwrap();
        for cut in 0..file.len() {
            let _ = decode(&file[..cut]);
        }
        // Up to the IDAT's end it is all there; the IEND left out does no harm.
        assert!(decode(&file[..file.len() - 12]).is_ok());
        assert!(decode(&file[..file.len() - 20]).is_err());
        let flips = noise(6000, 4);
        for k in 0..3000 {
            let mut bad = file.clone();
            let at = (flips[2 * k] as usize * 256 + flips[2 * k + 1] as usize) % bad.len();
            bad[at] ^= 1 << (k % 8);
            let _ = decode(&bad);
            let _ = decode_animation(&bad, usize::MAX);
        }
        // A damaged data chunk fails its Adler-32, its CRC aside.
        let mut bad = file.clone();
        bad[60] ^= 1;
        assert!(decode(&bad).is_err());
        // A damaged ancillary chunk is left out.
        let mut bad = file.clone();
        bad[41] ^= 1;
        assert_eq!(decode(&bad).unwrap().pixels, pixels);
        let anim = apng();
        for cut in 0..anim.len() {
            let _ = decode_animation(&anim[..cut], usize::MAX);
        }
        // A huge size with no data fails before taking memory for it.
        let huge = make(1, 1, 8, 6, false, |_, _, _| 0, &[]);
        let mut header = huge[..33].to_vec();
        header[16..24].copy_from_slice(&[0, 0, 0x40, 0, 0, 0, 0x40, 0]);
        let crc = crate::zlib::crc32(0, &header[12..29]);
        header[29..33].copy_from_slice(&crc.to_be_bytes());
        let file = [&header[..], &huge[33..]].concat();
        assert!(decode(&file).is_err());
        header[16..24].copy_from_slice(&[0, 0, 0x40, 0, 0, 1, 0, 0]);
        let crc = crate::zlib::crc32(0, &header[12..29]);
        header[29..33].copy_from_slice(&crc.to_be_bytes());
        assert!(decode(&[&header[..], &huge[33..]].concat()).is_err());
    }
}
