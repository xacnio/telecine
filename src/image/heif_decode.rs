//! HEIF pictures, AVIF and HEIC, decoded by [`VideoDecoder`]: the GPU's
//! decoder, or the CPU's.

use super::Picture;
use crate::bitstream::Signal;
use crate::error::{Error, Result};
use crate::heif::{Coded, Planes, Tile};
use crate::video_decode::{DecodedFrame, VideoDecoder};
use crate::VideoCodec;

/// The primary picture of a HEIF file, turned and in sRGB.
pub(super) fn open(file: &[u8]) -> Result<Picture> {
    let primary = crate::heif::read(file).ok_or(Error::Unsupported("not a HEIF picture this reader takes".into()))?;
    let kind = if primary.codec == VideoCodec::Av1 { "AVIF" } else { "HEIC" };
    crate::heif::picture(&primary, &mut |coded| decode(primary.codec, coded)).map_err(|err| match err {
        Error::Unsupported(why) => Error::Unsupported(format!("{kind} picture: {why}")),
        err => err,
    })
}

/// Every tile of `coded` through one decoder.
fn decode(codec: VideoCodec, coded: &Coded) -> Result<Planes> {
    let mut decoder = VideoDecoder::new(codec)?;
    decoder.configure(&coded.config)?;
    let mut tiles: Vec<Option<Tile>> = (0..coded.tiles.len()).map(|_| None).collect();
    let mut signal = None;
    // A single picture may be odd-sized: its own size says how much to take.
    let want = |frame: &DecodedFrame| match (coded.grid, coded.size) {
        ((1, 1), (w, h)) if w > 0 && h > 0 => (w.max(frame.width).next_multiple_of(2), h.max(frame.height).next_multiple_of(2)),
        _ => (frame.width, frame.height),
    };
    let mut take = |decoder: &mut VideoDecoder| {
        while let Some(frame) = decoder.receive() {
            signal.get_or_insert(Signal {
                sample_aspect: (1, 1),
                full_range: frame.full_range,
                primaries: frame.primaries,
                transfer: frame.transfer,
                matrix: frame.matrix,
            });
            if let Some(slot) = usize::try_from(frame.time).ok().and_then(|n| tiles.get_mut(n)) {
                *slot = Some(tile(&frame, want(&frame)));
            }
        }
    };
    for (n, data) in coded.tiles.iter().enumerate() {
        decoder.decode(data, n as i64)?;
        take(&mut decoder);
    }
    decoder.flush()?;
    take(&mut decoder);
    coded.stitch(tiles, signal.unwrap_or_default())
}

/// A frame's picture as a tile of `want`, even: what the planes hold past
/// the even size shown is taken too, and the last column and row repeat
/// past the planes.
fn tile(frame: &DecodedFrame, (want_w, want_h): (u32, u32)) -> Tile {
    let (w, h) = (want_w as usize, want_h as usize);
    let (x, y, stride) = (frame.x as usize, frame.y as usize, frame.stride());
    let bytes = if frame.bit_depth > 8 { 2 } else { 1 };
    let (luma, chroma) = (frame.luma(), frame.chroma());
    let rows = luma.len().checked_div(stride).unwrap_or(0);
    let chroma_rows = chroma.len().checked_div(stride).unwrap_or(0);
    // What the planes hold from the picture's corner, at least its shown size.
    let across = (stride / bytes).saturating_sub(x).min(w).max(frame.width as usize).max(1);
    let down = rows.saturating_sub(y).min(h).max(frame.height as usize).max(1);
    let sample = |plane: &[u8], at: usize| match bytes {
        1 => (plane[at] as u16) << 8,
        _ => u16::from_le_bytes([plane[at], plane[at + 1]]),
    };
    let mut out_luma = Vec::with_capacity(w * h);
    for row in 0..h {
        let line = (y + row.min(down - 1)) * stride;
        out_luma.extend((0..w).map(|column| sample(luma, line + (x + column.min(across - 1)) * bytes)));
    }
    let (pairs, chroma_down) = (across.div_ceil(2), down.div_ceil(2).min(chroma_rows.saturating_sub(y / 2)).max(1));
    let mut out_chroma = Vec::with_capacity(w * h / 2);
    for row in 0..h / 2 {
        let line = (y / 2 + row.min(chroma_down - 1)) * stride;
        for pair in 0..w / 2 {
            let at = line + ((x & !1) + 2 * pair.min(pairs - 1)) * bytes;
            out_chroma.extend([sample(chroma, at), sample(chroma, at + bytes)]);
        }
    }
    Tile { width: want_w, height: want_h, luma: out_luma, chroma: out_chroma }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    fn testdata(name: &str) -> Vec<u8> {
        std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/image/testdata").join(name)).unwrap()
    }

    /// Whether some decoder takes `codec` here; tests without one say so and pass.
    fn decodes(codec: VideoCodec) -> bool {
        let found = VideoDecoder::new(codec);
        if let Err(err) = &found {
            eprintln!("skipped, no {codec:?} decoder: {err}");
        }
        found.is_ok()
    }

    /// The picture the test files were made from: red grows to the right,
    /// green down, alpha towards the bottom right.
    fn pattern(w: u32, h: u32) -> Picture {
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = x * 255 / (w - 1).max(1);
                let g = y * 255 / (h - 1).max(1);
                let a = (x + y) * 255 / (w + h - 2).max(1);
                pixels.extend_from_slice(&[(255 - (r + g) / 2) as u8, g as u8, r as u8, a as u8]);
            }
        }
        Picture { width: w, height: h, pixels }
    }

    /// Peak signal to noise of the colours, or of alpha alone, in dB.
    fn psnr(got: &Picture, expected: &Picture, alpha: bool) -> f64 {
        assert_eq!((got.width, got.height), (expected.width, expected.height));
        let pairs = got.pixels.iter().zip(&expected.pixels).enumerate().filter(|(i, _)| (i % 4 == 3) == alpha);
        let (sum, count) = pairs.fold((0f64, 0usize), |(s, n), (_, (a, b))| (s + (*a as f64 - *b as f64).powi(2), n + 1));
        10. * (255f64.powi(2) / (sum / count as f64).max(1e-9)).log10()
    }

    fn opaque(mut p: Picture) -> Picture {
        p.pixels.iter_mut().skip(3).step_by(4).for_each(|a| *a = 255);
        p
    }

    fn check(name: &str, expected: &Picture, alpha: bool) -> Picture {
        let got = open(&testdata(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let colour = psnr(&got, &opaque(expected.clone()), false);
        eprintln!("{name}: {}x{}, colours {colour:.1} dB", got.width, got.height);
        assert!(colour > 38., "{name}: {colour:.1} dB");
        if alpha {
            let a = psnr(&got, expected, true);
            eprintln!("{name}: alpha {a:.1} dB");
            assert!(a > 38., "{name}: alpha {a:.1} dB");
        } else {
            assert!(got.opaque(), "{name}");
        }
        got
    }

    /// AVIF: an odd size, 10-bit full range, alpha as the reference tool
    /// writes it, and a grid cut and turned.
    #[test]
    fn opens_avif() {
        if !decodes(VideoCodec::Av1) {
            return;
        }
        check("odd.avif", &pattern(191, 127), false);
        check("ten.avif", &pattern(192, 128), false);
        check("alpha.avif", &pattern(192, 128), true);
        // A quarter turn anticlockwise.
        check("grid.avif", &pattern(256, 256).cropped(0, 0, 250, 240).rotated(3), false);
        // PQ comes out tone mapped: darker than the SDR picture, still in order.
        let pq = open(&testdata("pq.avif")).unwrap();
        assert_eq!((pq.width, pq.height), (192, 128));
        let at = |x: u32, y: u32| &pq.pixels[((y * pq.width + x) * 4) as usize..][..3];
        assert!(at(191, 0)[2] > at(0, 0)[2] && at(0, 127)[1] > at(0, 0)[1], "{:?} {:?} {:?}", at(0, 0), at(191, 0), at(0, 127));
    }

    /// HEIC: mirrored, 10-bit cut by a clean aperture, alpha turned half
    /// way, a grid turned, and an ICC profile.
    #[test]
    fn opens_heic() {
        if !decodes(VideoCodec::Hevc) {
            return;
        }
        let plain = check("plain.heic", &pattern(192, 128).mirrored(), false);
        check("ten.heic", &pattern(192, 128).cropped(8, 8, 160, 100), false);
        check("alpha.heic", &pattern(192, 128).rotated(2), true);
        check("grid.heic", &pattern(256, 256).rotated(1), false);
        let mut expected = plain.mirrored();
        let file = testdata("icc.heic");
        let icc = crate::heif::read(&file).unwrap().icc.unwrap();
        crate::icc::to_srgb(&icc, &mut expected.pixels);
        assert_eq!(open(&file).unwrap(), expected);
    }

    /// What the CPU encoders save opens again, transparency included, at
    /// an odd size.
    #[test]
    #[cfg(any(feature = "svt-av1", feature = "x265"))]
    fn saves_and_opens() {
        let codecs = [
            #[cfg(feature = "svt-av1")]
            (VideoCodec::Av1, super::super::Format::Avif),
            #[cfg(feature = "x265")]
            (VideoCodec::Hevc, super::super::Format::Heif),
        ];
        for (codec, format) in codecs {
            saves_and_opens_as(codec, format);
        }
    }

    /// The same through a VA-API encoder: without the CPU encoders built,
    /// nothing else saves these.
    #[test]
    #[cfg(all(target_os = "linux", not(any(feature = "svt-av1", feature = "x265"))))]
    #[ignore = "needs a VA-API GPU"]
    fn saves_and_opens_through_the_gpu() {
        saves_and_opens_as(VideoCodec::Av1, super::super::Format::Avif);
        saves_and_opens_as(VideoCodec::Hevc, super::super::Format::Heif);
    }

    fn saves_and_opens_as(codec: VideoCodec, format: super::super::Format) {
        if !decodes(codec) {
            return;
        }
        let picture = pattern(301, 157);
        let file = super::super::native::encode(&picture, format, 90).unwrap();
        let got = open(&file).unwrap();
        let (colour, alpha) = (psnr(&got, &opaque(picture.clone()), false), psnr(&got, &picture, true));
        eprintln!("{codec:?}: {} bytes, colours {colour:.1} dB, alpha {alpha:.1} dB", file.len());
        assert!(colour > 38. && alpha > 38., "{codec:?}");
    }
}
