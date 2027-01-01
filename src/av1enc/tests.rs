use super::*;
use crate::av1dec::{Av1Decoder, Pic};

/// A test picture: gradients, edges at several angles, texture and flat
/// areas, as luma and chroma planes.
fn picture(w: usize, h: usize, seed: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut s = seed | 1;
    let mut noise = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % 21) as i32 - 10
    };
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let mut y = vec![0u8; w * h];
    for j in 0..h {
        for i in 0..w {
            let (x, yy) = (i as f32, j as f32);
            let mut v = 40.0 + 120.0 * x / w as f32 + 60.0 * (yy / 17.0).sin();
            if (x - w as f32 / 2.0).hypot(yy - h as f32 / 2.0) < w.min(h) as f32 / 4.0 {
                v = 200.0 - 0.3 * yy;
            }
            if ((x * 0.8 + yy * 0.6) / 9.0) as i32 % 3 == 0 && i < w / 3 {
                v -= 70.0;
            }
            let texture = if j > h * 2 / 3 { noise() * 2 } else { 0 };
            y[j * w + i] = (v as i32 + texture).clamp(0, 255) as u8;
        }
    }
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    for j in 0..ch {
        for i in 0..cw {
            u[j * cw + i] = (128.0 + 50.0 * (i as f32 / 11.0).cos() - 30.0 * j as f32 / ch as f32) as u8;
            v[j * cw + i] = (100 + (i * 3 + j * 2) % 60) as u8;
        }
    }
    (y, u, v)
}

fn source<'a>(w: usize, h: usize, y: &'a [u8], u: &'a [u8], v: &'a [u8], mono: bool) -> Source<'a> {
    Source {
        width: w,
        height: h,
        luma: y,
        luma_stride: w,
        chroma: [u, v],
        chroma_stride: w.div_ceil(2),
        mono,
        colour: Some((1, 13, 1)),
        full_range: false,
    }
}

/// Decodes a still with the crate's decoder.
fn decode(still: &Still) -> Pic {
    let mut data = still.sequence.clone();
    data.extend_from_slice(&still.frame);
    let mut decoder = Av1Decoder::new();
    decoder.decode(&data, 0).expect("the decoder takes it");
    decoder.shown.pop().expect("a picture")
}

/// Whether the decoder shows what the encoder reconstructed, and the PSNR
/// of luma against the source.
fn check(w: usize, h: usize, mono: bool, qindex: u8, threads: usize) -> f64 {
    let (y, u, v) = picture(w, h, (w * 31 + h) as u64);
    let still = encode_with(&source(w, h, &y, &u, &v, mono), qindex, threads);
    let Pic::B8(pic) = decode(&still) else { panic!("8-bit") };
    assert_eq!((pic.width, pic.height, pic.mono), (w, h, mono));
    for p in 0..if mono { 1 } else { 3 } {
        let (pw, ph) = if p == 0 { (w, h) } else { (w.div_ceil(2), h.div_ceil(2)) };
        for row in 0..ph {
            let a = &pic.planes[p].data[row * pic.planes[p].stride..][..pw];
            let b = &still.rec[p].row(row)[..pw];
            assert_eq!(a, b, "{w}x{h} q{qindex}: plane {p} row {row}");
        }
    }
    let sse: f64 = (0..h)
        .flat_map(|r| (0..w).map(move |c| (r, c)))
        .map(|(r, c)| (pic.planes[0].data[r * pic.planes[0].stride + c] as f64 - y[r * w + c] as f64).powi(2))
        .sum();
    10.0 * (255.0f64 * 255.0 / (sse / (w * h) as f64).max(1e-9)).log10()
}

/// The decoder makes exactly what the encoder reconstructed, at several
/// sizes (odd ones and ones of many tiles), quantizers and monochrome.
#[test]
fn decoder_matches_reconstruction() {
    for (w, h, mono, q, threads) in [
        (64, 64, false, 60, 1),
        (193, 131, false, 20, 1),
        (193, 131, false, 160, 1),
        (8, 8, false, 100, 1),
        (1, 1, false, 100, 1),
        (77, 250, true, 80, 1),
        (640, 480, false, 90, 16),
    ] {
        let psnr = check(w, h, mono, q, threads);
        assert!(psnr > 25.0, "{w}x{h} q{q}: {psnr:.2} dB");
    }
}


/// An AVIF file with transparency reads back with both pictures.
#[test]
fn avif_with_alpha() {
    let (w, h) = (131u32, 70u32);
    let mut pixels = Vec::new();
    for j in 0..h {
        for i in 0..w {
            pixels.extend_from_slice(&[(i * 2) as u8, (j * 3) as u8, ((i ^ j) * 5) as u8, (i + j).min(255) as u8]);
        }
    }
    let file = avif(&Picture { width: w, height: h, pixels: pixels.clone() }, 80).unwrap();
    let primary = crate::heif::read(&file).expect("a HEIF file");
    assert_eq!(primary.codec, VideoCodec::Av1);
    assert_eq!(primary.color.size, (w, h));
    let alpha = primary.alpha.expect("an alpha picture");
    let mut decoder = Av1Decoder::new();
    decoder.decode(&alpha.tiles[0], 0).expect("the decoder takes it");
    let Some(Pic::B8(pic)) = decoder.shown.pop() else { panic!("8-bit") };
    assert!(pic.mono);
    let mut worst = 0;
    for j in 0..h as usize {
        for i in 0..w as usize {
            let want = pixels[(j * w as usize + i) * 4 + 3] as i32;
            worst = worst.max((pic.planes[0].data[j * pic.planes[0].stride + i] as i32 - want).abs());
        }
    }
    assert!(worst <= 8, "alpha off by {worst}");
}
