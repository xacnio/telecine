use super::encode::{write, Layout, Part};
use super::*;

/// Gradients, a few hard edges and some noise, as BGRA.
fn pattern(w: usize, h: usize, seed: u32) -> Vec<u8> {
    let mut x = seed.wrapping_mul(2_654_435_761) | 1;
    let mut noise = move || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        (x % 17) as i32 - 8
    };
    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for i in 0..w {
            let edge = if (i / 9 + y / 7) % 3 == 0 { 60 } else { 0 };
            let r = (i * 255 / w.max(2)) as i32 + edge + noise();
            let g = (y * 255 / h.max(2)) as i32 - edge + noise();
            let b = ((i + y) * 128 / (w + h)) as i32 + 64 + noise();
            out.extend_from_slice(&[b.clamp(0, 255) as u8, g.clamp(0, 255) as u8, r.clamp(0, 255) as u8, 255]);
        }
    }
    out
}

/// Peak signal to noise ratio over the colour channels, in dB.
fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut sum, mut n) = (0f64, 0usize);
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for c in 0..3 {
            let d = pa[c] as f64 - pb[c] as f64;
            sum += d * d;
            n += 1;
        }
    }
    if sum == 0.0 { 99.0 } else { 10.0 * (255.0 * 255.0 / (sum / n as f64)).log10() }
}

fn max_diff(a: &[u8], b: &[u8]) -> u8 {
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0)
}

/// The sampling factors byte of each component in the frame header.
fn sampling(file: &[u8]) -> Vec<u8> {
    let at = file.windows(2).position(|m| m == [0xff, 0xc0]).unwrap() + 2;
    let n = file[at + 7] as usize;
    (0..n).map(|k| file[at + 8 + 3 * k + 1]).collect()
}

/// `segment` inserted right after the start of image.
fn with_segment(file: &[u8], marker: u8, body: &[u8]) -> Vec<u8> {
    let mut out = file[..2].to_vec();
    out.extend_from_slice(&[0xff, marker]);
    out.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
    out.extend_from_slice(body);
    out.extend_from_slice(&file[2..]);
    out
}

#[test]
fn round_trips_within_bounds() {
    for &(w, h) in &[(1, 1), (7, 5), (8, 8), (16, 16), (17, 33), (64, 48), (101, 77)] {
        let src = pattern(w, h, (w * h) as u32);
        for (quality, floor) in [(10, 19.0), (50, 21.0), (75, 22.5), (89, 23.5), (90, 31.0), (100, 48.0)] {
            let file = encode(w as u32, h as u32, &src, quality).unwrap();
            assert!(is_jpeg(&file));
            let d = decode(&file).unwrap();
            assert_eq!((d.width, d.height), (w as u32, h as u32));
            assert!(d.pixels.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
            let p = psnr(&src, &d.pixels);
            assert!(p >= floor, "{w}x{h} at quality {quality}: {p:.1} dB");
            assert_eq!((d.icc, d.orientation), (None, 1));
        }
    }
}

#[test]
fn colour_is_halved_below_quality_90() {
    let src = pattern(40, 30, 1);
    assert_eq!(sampling(&encode(40, 30, &src, 89).unwrap()), [0x22, 0x11, 0x11]);
    assert_eq!(sampling(&encode(40, 30, &src, 90).unwrap()), [0x11, 0x11, 0x11]);
    // Flat colours come back exactly.
    let flat: Vec<u8> = [30u8, 140, 220, 255].repeat(33 * 17);
    let d = decode(&encode(33, 17, &flat, 95).unwrap()).unwrap();
    assert!(max_diff(&flat, &d.pixels) <= 1);
}

#[test]
fn bad_sizes_fail() {
    assert!(encode(0, 4, &[], 90).is_err());
    assert!(encode(70000, 1, &vec![0; 70000 * 4], 90).is_err());
    assert!(encode(2, 2, &[0; 15], 90).is_err());
}

/// Grey, RGB, CMYK and YCCK files and odd samplings, written through the
/// encoder's general layout, read back.
fn planes(w: usize, h: usize, seed: u32) -> [Vec<u8>; 3] {
    let src = pattern(w, h, seed);
    [2, 1, 0].map(|c| src.as_chunks::<4>().0.iter().map(|p| p[c]).collect())
}

/// A plane downsampled by `fx` x `fy` by taking the top-left sample.
fn sub(plane: &[u8], w: usize, h: usize, fx: usize, fy: usize) -> (usize, usize, Vec<u8>) {
    let (sw, sh) = (w.div_ceil(fx), h.div_ceil(fy));
    let mut out = Vec::with_capacity(sw * sh);
    for y in 0..sh {
        for x in 0..sw {
            out.push(plane[y * fy * w + x * fx]);
        }
    }
    (sw, sh, out)
}

fn ycc(rgb: &[Vec<u8>; 3]) -> [Vec<u8>; 3] {
    let n = rgb[0].len();
    let mut bgra = Vec::with_capacity(n * 4);
    for i in 0..n {
        bgra.extend_from_slice(&[rgb[2][i], rgb[1][i], rgb[0][i], 255]);
    }
    // The encoder's own conversion, read off a 4:4:4 file's planes.
    let (mut y, mut cb, mut cr) = (Vec::new(), Vec::new(), Vec::new());
    for px in bgra.as_chunks::<4>().0 {
        let (r, g, b) = (px[2] as i32, px[1] as i32, px[0] as i32);
        y.push(((19595 * r + 38470 * g + 7471 * b + 32768) >> 16) as u8);
        cb.push(((-11059 * r - 21709 * g + 32768 * b + (128 << 16) + 32767) >> 16) as u8);
        cr.push(((32768 * r - 27439 * g - 5329 * b + (128 << 16) + 32767) >> 16) as u8);
    }
    [y, cb, cr]
}

fn layout(w: usize, h: usize, parts: Vec<Part>, adobe: Option<u8>, restart: usize) -> Vec<u8> {
    write(&Layout { width: w, height: h, parts, quality: 95, restart, adobe })
}

fn part(id: u8, h: usize, v: usize, table: usize, (width, height, samples): (usize, usize, Vec<u8>)) -> Part {
    Part { id, h, v, table, width, height, samples }
}

fn rgb_of(d: &crate::image::Decoded) -> [Vec<u8>; 3] {
    [2, 1, 0].map(|c| d.pixels.as_chunks::<4>().0.iter().map(|p| p[c]).collect())
}

fn plane_psnr(a: &[u8], b: &[u8]) -> f64 {
    let sum: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum();
    if sum == 0.0 { 99.0 } else { 10.0 * (255.0f64.powi(2) / (sum / a.len() as f64)).log10() }
}

#[test]
fn grey_rgb_cmyk_and_ycck() {
    let (w, h) = (37, 29);
    let rgb = planes(w, h, 5);
    // Grey.
    let file = layout(w, h, vec![part(1, 1, 1, 0, (w, h, rgb[1].clone()))], None, 0);
    let d = decode(&file).unwrap();
    let out = rgb_of(&d);
    assert!(out[0] == out[1] && out[1] == out[2]);
    assert!(plane_psnr(&out[1], &rgb[1]) > 40.0);
    // Grey with odd sampling factors, which a single component ignores.
    let file = layout(w, h, vec![part(1, 2, 3, 0, (w, h, rgb[1].clone()))], None, 0);
    assert!(plane_psnr(&rgb_of(&decode(&file).unwrap())[1], &rgb[1]) > 40.0);

    // RGB, by the Adobe marker and by component ids.
    let parts = |ids: [u8; 3]| (0..3).map(|c| part(ids[c], 1, 1, 0, (w, h, rgb[c].clone()))).collect();
    for (ids, adobe) in [([1, 2, 3], Some(0)), (*b"RGB", None)] {
        let mut file = layout(w, h, parts(ids), adobe, 0);
        if adobe.is_none() {
            // Without the JFIF marker, which would say YCbCr.
            assert_eq!(file[2..4], [0xff, 0xe0]);
            file.drain(2..20);
        }
        let out = rgb_of(&decode(&file).unwrap());
        for c in 0..3 {
            assert!(plane_psnr(&out[c], &rgb[c]) > 40.0, "{ids:?} channel {c}");
        }
    }

    // Adobe's inverted CMYK: no black gives the colours as they are, and a
    // fixed black darkens them.
    for k in [255u8, 200] {
        let mut cmyk: Vec<Part> = (0..3).map(|c| part(c as u8 + 1, 1, 1, 0, (w, h, rgb[c].clone()))).collect();
        cmyk.push(part(4, 1, 1, 0, (w, h, vec![k; w * h])));
        let d = decode(&layout(w, h, cmyk, Some(0), 0)).unwrap();
        assert_eq!(d.icc, None);
        let out = rgb_of(&d);
        for c in 0..3 {
            let want: Vec<u8> = rgb[c].iter().map(|&v| sample::times(v, k)).collect();
            assert!(plane_psnr(&out[c], &want) > 38.0, "black {k} channel {c}");
        }
    }

    // YCCK: the YCC part holds the inks.
    let inks = rgb.clone().map(|p| p.iter().map(|&v| !v).collect::<Vec<u8>>());
    let [y, cb, cr] = ycc(&inks);
    let parts = vec![
        part(1, 1, 1, 0, (w, h, y)),
        part(2, 1, 1, 1, (w, h, cb)),
        part(3, 1, 1, 1, (w, h, cr)),
        part(4, 1, 1, 0, (w, h, vec![255; w * h])),
    ];
    let d = decode(&layout(w, h, parts, Some(2), 0)).unwrap();
    let out = rgb_of(&d);
    for c in 0..3 {
        assert!(plane_psnr(&out[c], &rgb[c]) > 32.0, "YCCK channel {c}: {:.1}", plane_psnr(&out[c], &rgb[c]));
    }
}

#[test]
fn every_sampling() {
    let (w, h) = (45, 31);
    let rgb = planes(w, h, 9);
    let [y, cb, cr] = ycc(&rgb);
    // Luma's factors, then each chroma component's.
    type Factors = (usize, usize);
    let cases: [(Factors, Factors, Factors); 7] = [
        ((1, 1), (1, 1), (1, 1)),
        ((2, 1), (1, 1), (1, 1)),
        ((1, 2), (1, 1), (1, 1)),
        ((2, 2), (1, 1), (1, 1)),
        ((4, 1), (1, 1), (1, 1)),
        ((4, 2), (1, 1), (1, 1)),
        ((2, 2), (2, 1), (1, 2)),
    ];
    for ((yh, yv), (bh, bv), (rh, rv)) in cases {
        let (hmax, vmax) = (yh.max(bh).max(rh), yv.max(bv).max(rv));
        let parts = vec![
            part(1, yh, yv, 0, sub(&y, w, h, hmax / yh, vmax / yv)),
            part(2, bh, bv, 1, sub(&cb, w, h, hmax / bh, vmax / bv)),
            part(3, rh, rv, 1, sub(&cr, w, h, hmax / rh, vmax / rv)),
        ];
        let file = layout(w, h, parts, None, 0);
        let d = decode(&file).unwrap();
        assert_eq!((d.width, d.height), (w as u32, h as u32));
        let out = rgb_of(&d);
        // Green rests mostly on luma.
        let p = plane_psnr(&out[1], &rgb[1]);
        assert!(p > 23.0, "{yh}x{yv} {bh}x{bv} {rh}x{rv}: {p:.1} dB");
        // The same layout with restart markers decodes to the same pixels.
        let parts = vec![
            part(1, yh, yv, 0, sub(&y, w, h, hmax / yh, vmax / yv)),
            part(2, bh, bv, 1, sub(&cb, w, h, hmax / bh, vmax / bv)),
            part(3, rh, rv, 1, sub(&cr, w, h, hmax / rh, vmax / rv)),
        ];
        for restart in [1, 3] {
            let again = decode(&layout(w, h, parts_clone(&parts), None, restart)).unwrap();
            assert_eq!(again.pixels, d.pixels, "restart {restart}");
        }
    }
}

fn parts_clone(parts: &[Part]) -> Vec<Part> {
    parts.iter().map(|p| Part { samples: p.samples.clone(), ..*p }).collect()
}

#[test]
fn restart_markers_change_nothing() {
    let (w, h) = (70, 50);
    let [y, cb, cr] = ycc(&planes(w, h, 3));
    // One component, whose intervals count blocks, and 4:2:0, whose count MCUs.
    let grey = |restart| layout(w, h, vec![part(1, 1, 1, 0, (w, h, y.clone()))], None, restart);
    let halved = |restart| {
        let parts = vec![
            part(1, 2, 2, 0, (w, h, y.clone())),
            part(2, 1, 1, 1, sub(&cb, w, h, 2, 2)),
            part(3, 1, 1, 1, sub(&cr, w, h, 2, 2)),
        ];
        layout(w, h, parts, None, restart)
    };
    for make in [&grey as &dyn Fn(usize) -> Vec<u8>, &halved] {
        let plain = decode(&make(0)).unwrap();
        for restart in [1, 2, 7, 15] {
            let file = make(restart);
            assert!(file.windows(2).any(|m| m == [0xff, 0xd0]));
            assert_eq!(decode(&file).unwrap().pixels, plain.pixels, "restart {restart}");
        }
    }
}

#[test]
fn icc_chunks_come_together() {
    let file = encode(20, 10, &pattern(20, 10, 2), 80).unwrap();
    let profile: Vec<u8> = (0..1000u32).map(|i| (i * 7 % 251) as u8).collect();
    let chunk = |seq: u8, count: u8, part: &[u8]| {
        let mut body = b"ICC_PROFILE\0".to_vec();
        body.extend_from_slice(&[seq, count]);
        body.extend_from_slice(part);
        body
    };
    // Out of order.
    let mut f = with_segment(&file, 0xe2, &chunk(1, 3, &profile[..300]));
    f = with_segment(&f, 0xe2, &chunk(3, 3, &profile[700..]));
    f = with_segment(&f, 0xe2, &chunk(2, 3, &profile[300..700]));
    assert_eq!(decode(&f).unwrap().icc.as_deref(), Some(&profile[..]));
    // One missing.
    let mut f = with_segment(&file, 0xe2, &chunk(1, 3, &profile[..300]));
    f = with_segment(&f, 0xe2, &chunk(3, 3, &profile[700..]));
    assert_eq!(decode(&f).unwrap().icc, None);
}

#[test]
fn exif_orientation_is_read() {
    let file = encode(12, 8, &pattern(12, 8, 4), 80).unwrap();
    for (le, orientation) in [(true, 6u16), (false, 8)] {
        let mut tiff = Vec::new();
        let u16b = |v: u16| if le { v.to_le_bytes() } else { v.to_be_bytes() };
        let u32b = |v: u32| if le { v.to_le_bytes() } else { v.to_be_bytes() };
        tiff.extend_from_slice(if le { b"II" } else { b"MM" });
        tiff.extend_from_slice(&u16b(42));
        tiff.extend_from_slice(&u32b(8));
        tiff.extend_from_slice(&u16b(1));
        tiff.extend_from_slice(&u16b(0x112));
        tiff.extend_from_slice(&u16b(3));
        tiff.extend_from_slice(&u32b(1));
        tiff.extend_from_slice(&u16b(orientation));
        tiff.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
        let mut body = b"Exif\0\0".to_vec();
        body.extend_from_slice(&tiff);
        let d = decode(&with_segment(&file, 0xe1, &body)).unwrap();
        assert_eq!(d.orientation, orientation);
    }
}

#[test]
fn cut_and_damaged_files_never_panic() {
    let src = pattern(40, 24, 6);
    for quality in [60, 95] {
        let file = encode(40, 24, &src, quality).unwrap();
        let sos = file.windows(2).position(|m| m == [0xff, 0xda]).unwrap();
        for len in 0..file.len() {
            let result = decode(&file[..len]);
            // Cut inside the scan: the part read so far, the rest grey.
            if len > sos + 14 {
                let d = result.unwrap();
                assert_eq!((d.width, d.height), (40, 24));
            }
        }
        let mut x = 0x1234_5678u32 ^ quality as u32;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        for _ in 0..3000 {
            let mut f = file.clone();
            for _ in 0..1 + next() % 4 {
                let at = next() as usize % f.len();
                f[at] = next() as u8;
            }
            let _ = decode(&f);
        }
    }
    let progressive = PROGRESSIVE_RESTARTS.to_vec();
    for len in 0..progressive.len() {
        let _ = decode(&progressive[..len]);
    }
    let mut x = 99u32;
    for _ in 0..3000 {
        let mut f = progressive.clone();
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let at = (x >> 8) as usize % f.len();
        f[at] ^= 1 << (x >> 29);
        let _ = decode(&f);
    }
}

#[test]
fn huge_sizes_fail_fast() {
    let mut file = encode(8, 8, &pattern(8, 8, 1), 80).unwrap();
    let sof = file.windows(2).position(|m| m == [0xff, 0xc0]).unwrap();
    // 65535 x 65535 is over the limit; 16000 x 16000 has far too little data.
    for size in [65535u16, 16000] {
        file[sof + 5..sof + 7].copy_from_slice(&size.to_be_bytes());
        file[sof + 7..sof + 9].copy_from_slice(&size.to_be_bytes());
        let start = std::time::Instant::now();
        assert!(decode(&file).is_err());
        assert!(start.elapsed().as_millis() < 100);
    }
}

#[test]
fn other_kinds_are_unsupported() {
    let file = encode(8, 8, &pattern(8, 8, 1), 80).unwrap();
    let sof = file.windows(2).position(|m| m == [0xff, 0xc0]).unwrap();
    for marker in [0xc3u8, 0xc9, 0xca, 0xc5] {
        let mut f = file.clone();
        f[sof + 1] = marker;
        assert!(matches!(decode(&f), Err(crate::Error::Unsupported(_))));
    }
    let mut f = file.clone();
    f[sof + 4] = 12;
    assert!(decode(&f).is_err());
    assert!(decode(b"\xff\xd8\xff\xd9").is_err());
    assert!(decode(b"").is_err());
    assert!(!is_jpeg(b"\xff\xd8"));
}

fn fnv(pixels: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for px in pixels.as_chunks::<4>().0 {
        for &c in [px[2], px[1], px[0]].iter() {
            h = (h ^ c as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

#[test]
fn files_of_other_encoders_decode_exactly() {
    for (file, rgb) in [
        (&PROGRESSIVE[..], PROGRESSIVE_RGB),
        (&PROGRESSIVE_RESTARTS[..], PROGRESSIVE_RESTARTS_RGB),
        (&ADOBE_YCCK[..], ADOBE_YCCK_RGB),
    ] {
        let d = decode(file).unwrap();
        assert_eq!((d.width, d.height), (24, 16));
        assert_eq!(fnv(&d.pixels), rgb);
    }
}

// Made by libjpeg-turbo's cjpeg and by ImageMagick from a 24 x 16 crop of a
// plasma fractal.
/// 4:2:0 progressive, with successive approximation: 24 x 16 pixels.
const PROGRESSIVE: [u8; 655] = [
    255, 216, 255, 224, 0, 16, 74, 70, 73, 70, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 255, 219, 0, 67,
    0, 3, 2, 2, 3, 2, 2, 3, 3, 3, 3, 4, 3, 3, 4, 5, 8, 5, 5, 4, 4, 5, 10, 7,
    7, 6, 8, 12, 10, 12, 12, 11, 10, 11, 11, 13, 14, 18, 16, 13, 14, 17, 14, 11, 11, 16, 22, 16,
    17, 19, 20, 21, 21, 21, 12, 15, 23, 24, 22, 20, 24, 18, 20, 21, 20, 255, 219, 0, 67, 1, 3, 4,
    4, 5, 4, 5, 9, 5, 5, 9, 20, 13, 11, 13, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20,
    20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 255, 194, 0, 17, 8, 0, 16, 0, 24, 3,
    1, 34, 0, 2, 17, 1, 3, 17, 1, 255, 196, 0, 25, 0, 0, 2, 3, 1, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 2, 3, 4, 5, 7, 255, 196, 0, 22, 1, 1, 1, 1, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 1, 4, 255, 218, 0, 12, 3, 1, 0, 2, 16, 3, 16, 0,
    0, 1, 239, 13, 155, 50, 4, 90, 16, 197, 127, 255, 196, 0, 24, 16, 0, 3, 1, 1, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 17, 2, 18, 255, 218, 0, 8, 1, 1, 0, 1, 5, 2, 68,
    232, 144, 91, 166, 118, 167, 112, 255, 196, 0, 24, 17, 0, 3, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 1, 2, 19, 49, 255, 218, 0, 8, 1, 3, 1, 1, 63, 1, 134, 175, 166, 82, 127,
    255, 196, 0, 27, 17, 0, 2, 1, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2,
    3, 4, 17, 33, 81, 255, 218, 0, 8, 1, 2, 1, 1, 63, 1, 149, 12, 173, 14, 223, 168, 255, 196, 0,
    24, 16, 1, 0, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 16, 33, 81, 255,
    218, 0, 8, 1, 1, 0, 6, 63, 2, 107, 176, 196, 87, 255, 196, 0, 28, 16, 0, 2, 2, 3, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 17, 0, 33, 49, 97, 145, 81, 129, 255, 218, 0, 8, 1,
    1, 0, 1, 63, 33, 43, 65, 253, 128, 55, 167, 81, 217, 116, 152, 128, 222, 225, 217, 57, 46, 67, 30, 79,
    255, 218, 0, 12, 3, 1, 0, 2, 0, 3, 0, 0, 0, 16, 8, 207, 255, 196, 0, 22, 17, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 17, 0, 255, 218, 0, 8, 1, 3, 1, 1,
    63, 16, 10, 100, 86, 59, 255, 196, 0, 22, 17, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 1, 0, 81, 255, 218, 0, 8, 1, 2, 1, 1, 63, 16, 54, 160, 237, 127, 255, 196, 0, 30,
    16, 1, 1, 0, 2, 2, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 17, 0, 33, 49, 65, 81,
    113, 161, 193, 240, 255, 218, 0, 8, 1, 1, 0, 1, 63, 16, 80, 69, 27, 82, 95, 219, 194, 218, 59, 139,
    235, 45, 115, 200, 78, 154, 195, 108, 86, 168, 118, 248, 243, 206, 29, 202, 146, 26, 47, 92, 187, 195, 105, 24,
    143, 38, 122, 222, 179, 255, 217,
];
/// FNV-1a of its RGB pixels as libjpeg-turbo's djpeg decodes them.
const PROGRESSIVE_RGB: u64 = 0xa72e10c2305c06d0;

/// 4:2:2 progressive with a restart marker after every MCU: 24 x 16 pixels.
const PROGRESSIVE_RESTARTS: [u8; 683] = [
    255, 216, 255, 224, 0, 16, 74, 70, 73, 70, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 255, 219, 0, 67,
    0, 6, 4, 5, 6, 5, 4, 6, 6, 5, 6, 7, 7, 6, 8, 10, 16, 10, 10, 9, 9, 10, 20, 14,
    15, 12, 16, 23, 20, 24, 24, 23, 20, 22, 22, 26, 29, 37, 31, 26, 27, 35, 28, 22, 22, 32, 44, 32,
    35, 38, 39, 41, 42, 41, 25, 31, 45, 48, 45, 40, 48, 37, 40, 41, 40, 255, 219, 0, 67, 1, 7, 7,
    7, 10, 8, 10, 19, 10, 10, 19, 40, 26, 22, 26, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
    40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40,
    40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 255, 194, 0, 17, 8, 0, 16, 0, 24, 3,
    1, 33, 0, 2, 17, 1, 3, 17, 1, 255, 196, 0, 24, 0, 0, 3, 1, 1, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 1, 6, 2, 3, 255, 196, 0, 22, 1, 1, 1, 1, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 3, 4, 2, 255, 221, 0, 4, 0, 2, 255, 218, 0, 12, 3, 1, 0,
    2, 16, 3, 16, 0, 0, 1, 188, 123, 153, 3, 143, 255, 208, 180, 221, 114, 116, 5, 63, 255, 196, 0, 24,
    16, 1, 1, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 16, 17, 49, 255, 221,
    0, 4, 0, 3, 255, 218, 0, 8, 1, 1, 0, 1, 5, 2, 119, 31, 255, 208, 149, 43, 111, 255, 196, 0,
    24, 17, 1, 1, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 17, 1, 2, 18, 255,
    221, 0, 4, 0, 2, 255, 218, 0, 8, 1, 3, 1, 1, 63, 1, 149, 195, 255, 208, 211, 42, 255, 196, 0,
    23, 17, 0, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 17, 18, 255, 218,
    0, 8, 1, 2, 1, 1, 63, 1, 101, 134, 41, 255, 208, 148, 193, 255, 196, 0, 22, 16, 1, 1, 1, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 0, 33, 255, 221, 0, 4, 0, 3, 255, 218, 0,
    8, 1, 1, 0, 6, 63, 2, 180, 255, 208, 127, 255, 196, 0, 26, 16, 0, 2, 3, 1, 1, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 17, 33, 49, 16, 97, 255, 218, 0, 8, 1, 1, 0, 1, 63,
    33, 94, 112, 136, 203, 71, 255, 208, 147, 5, 194, 43, 135, 255, 221, 0, 4, 0, 2, 255, 218, 0, 12, 3,
    1, 0, 2, 0, 3, 0, 0, 0, 16, 2, 255, 208, 16, 255, 196, 0, 24, 17, 0, 3, 1, 1, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 17, 65, 49, 255, 218, 0, 8, 1, 3, 1, 1, 63,
    16, 132, 20, 113, 159, 255, 208, 208, 107, 135, 255, 196, 0, 24, 17, 1, 1, 1, 1, 1, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 1, 0, 17, 33, 49, 255, 218, 0, 8, 1, 2, 1, 1, 63, 16, 193, 62,
    229, 255, 208, 72, 156, 114, 255, 196, 0, 27, 16, 0, 2, 3, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 1, 17, 0, 33, 65, 49, 81, 113, 255, 221, 0, 4, 0, 3, 255, 218, 0, 8, 1, 1, 0,
    1, 63, 16, 43, 76, 53, 152, 0, 2, 214, 157, 71, 98, 158, 153, 63, 255, 208, 180, 5, 131, 116, 118, 16,
    43, 233, 46, 96, 98, 38, 18, 91, 63, 255, 217,
];
/// FNV-1a of its RGB pixels as libjpeg-turbo's djpeg decodes them.
const PROGRESSIVE_RESTARTS_RGB: u64 = 0x994fbf8961ad0100;

/// YCCK with Adobe's inverted black, as ImageMagick writes CMYK: 24 x 16 pixels.
const ADOBE_YCCK: [u8; 660] = [
    255, 216, 255, 238, 0, 14, 65, 100, 111, 98, 101, 0, 100, 0, 0, 0, 0, 2, 255, 219, 0, 67, 0, 3,
    2, 2, 2, 2, 2, 3, 2, 2, 2, 3, 3, 3, 3, 4, 6, 4, 4, 4, 4, 4, 8, 6, 6, 5,
    6, 9, 8, 10, 10, 9, 8, 9, 9, 10, 12, 15, 12, 10, 11, 14, 11, 9, 9, 13, 17, 13, 14, 15,
    16, 16, 17, 16, 10, 12, 18, 19, 18, 16, 19, 15, 16, 16, 16, 255, 219, 0, 67, 1, 3, 3, 3, 4,
    3, 4, 8, 4, 4, 8, 16, 11, 9, 11, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 255, 192, 0, 20, 8, 0, 16, 0, 24, 4, 1, 17,
    0, 2, 17, 1, 3, 17, 1, 4, 17, 0, 255, 196, 0, 24, 0, 1, 0, 3, 1, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 4, 3, 6, 9, 5, 255, 196, 0, 39, 16, 0, 2, 1, 2, 5, 4, 2,
    3, 1, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 17, 33, 0, 4, 18, 49, 65, 5, 19, 81, 113, 6,
    193, 20, 97, 161, 129, 255, 196, 0, 25, 1, 0, 2, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 2, 5, 3, 4, 6, 7, 255, 196, 0, 42, 17, 0, 1, 2, 4, 2, 9, 5, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 1, 0, 2, 3, 4, 17, 240, 18, 49, 5, 19, 33, 81, 97, 113, 129, 177, 209, 34,
    65, 161, 193, 241, 255, 218, 0, 14, 4, 1, 0, 2, 17, 3, 17, 4, 0, 0, 63, 0, 205, 249, 58, 60,
    241, 1, 217, 1, 193, 91, 176, 96, 194, 164, 243, 207, 242, 248, 76, 39, 170, 55, 109, 227, 127, 43, 96, 224,
    246, 176, 56, 15, 177, 121, 173, 34, 29, 43, 51, 9, 85, 202, 130, 192, 13, 122, 203, 213, 106, 105, 254, 215,
    126, 6, 2, 211, 46, 90, 102, 88, 213, 133, 24, 161, 13, 184, 191, 55, 62, 48, 206, 86, 38, 178, 152, 179,
    239, 99, 162, 24, 51, 122, 182, 130, 6, 123, 60, 216, 69, 6, 22, 145, 214, 109, 90, 212, 26, 223, 99, 90,
    87, 123, 88, 31, 215, 188, 38, 62, 171, 37, 52, 208, 48, 0, 212, 121, 190, 47, 153, 183, 192, 117, 73, 36,
    3, 225, 49, 102, 144, 46, 109, 40, 41, 69, 44, 121, 233, 225, 215, 218, 9, 44, 91, 208, 48, 169, 91, 126,
    237, 206, 212, 175, 156, 92, 127, 29, 30, 78, 232, 34, 54, 7, 75, 9, 18, 182, 189, 234, 71, 161, 65, 247,
    142, 127, 140, 129, 135, 62, 87, 221, 73, 26, 3, 135, 172, 109, 6, 247, 117, 79, 203, 207, 22, 102, 86, 108,
    178, 211, 184, 72, 117, 113, 168, 115, 115, 95, 96, 90, 248, 143, 170, 252, 126, 12, 228, 153, 131, 44, 81, 198,
    228, 25, 29, 200, 186, 242, 106, 64, 251, 173, 240, 82, 243, 142, 132, 27, 67, 95, 101, 159, 139, 8, 68, 101,
    90, 64, 60, 82, 179, 61, 55, 35, 159, 87, 238, 194, 35, 145, 148, 180, 132, 198, 5, 15, 154, 242, 47, 231,
    108, 85, 179, 63, 26, 151, 45, 221, 99, 41, 163, 81, 85, 220, 16, 141, 205, 65, 219, 216, 190, 29, 51, 72,
    235, 0, 111, 239, 84, 16, 224, 197, 204, 30, 98, 235, 85, 198, 204, 116, 153, 114, 15, 46, 137, 171, 25, 1,
    1, 96, 66, 176, 222, 199, 235, 251, 108, 127, 255, 217,
];
/// FNV-1a of its RGB pixels as libjpeg-turbo's djpeg decodes them.
const ADOBE_YCCK_RGB: u64 = 0xf8ba887ef520a141;

