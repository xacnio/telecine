use super::*;

impl Vp9Encoder {
    /// The last reconstructed frame, cropped, as NV12.
    fn recon_nv12(&self) -> Vec<u8> {
        let [y, u, v] = &self.pool[self.slots.expect("a frame")[0]].pic.planes;
        let (cw, ch) = (self.width.div_ceil(2), self.height.div_ceil(2));
        let mut out = Vec::with_capacity(self.width * self.height + cw * ch * 2);
        for r in 0..self.height {
            let at = y.at(0, r as isize);
            out.extend_from_slice(&y.data[at..at + self.width]);
        }
        for r in 0..ch {
            let (au, av) = (u.at(0, r as isize), v.at(0, r as isize));
            for x in 0..cw {
                out.extend_from_slice(&[u.data[au + x], v.data[av + x]]);
            }
        }
        out
    }
}

/// Frame `t` of a test clip as NV12: a textured background drifting right,
/// a box moving over it and a patch of noise.
fn picture(width: usize, height: usize, t: usize) -> Vec<u8> {
    let noise = |x: usize, y: usize| ((x * 7919 + y * 104_729 + t * 31).wrapping_mul(2_654_435_761) >> 13) as u8;
    let (bx, by) = (t * 5 % width.max(1), t * 3 % height.max(1));
    let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
    let mut out = vec![0u8; width * height + cw * ch * 2];
    for y in 0..height {
        for x in 0..width {
            let sx = x + t * 2;
            let mut value = ((sx * 3 + y * 2) % 200 + ((sx / 16 + y / 16) % 2) * 40) as u8;
            if (bx..bx + 48).contains(&x) && (by..by + 32).contains(&y) {
                value = 230 - ((x - bx) * 4) as u8;
            }
            if x < width / 4 && y > height / 2 {
                value = value / 2 + noise(x, y) / 4;
            }
            out[y * width + x] = value;
        }
    }
    for y in 0..ch {
        for x in 0..cw {
            let at = width * height + y * cw * 2 + x * 2;
            out[at] = (128 + (x + t) % 64) as u8;
            out[at + 1] = (100 + (y * 2) % 80) as u8;
        }
    }
    out
}

fn settings(width: u32, height: u32, rate: RateControl, threads: usize) -> Settings {
    Settings { width, height, fps: 30.0, keyint: 4, rate: (rate, 1000), speed: Speed::Fast, threads }
}

/// Encodes `count` frames of the test clip; the recon of each comes too.
fn encode(s: Settings, count: usize) -> Vec<(Frame, Vec<u8>)> {
    let (w, h) = (s.width as usize, s.height as usize);
    let mut encoder = Vp9Encoder::new(s).unwrap();
    let mut out = Vec::with_capacity(count);
    for t in 0..count {
        let nv12 = picture(w, h, t);
        let (y, uv) = nv12.split_at(w * h);
        if let Some(frame) = encoder.encode(y, w, uv, w.div_ceil(2) * 2, false) {
            out.push((frame, encoder.recon_nv12()));
        }
    }
    while let Some(frame) = encoder.flush() {
        out.push((frame, encoder.recon_nv12()));
    }
    out
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let se: u64 = a.iter().zip(b).map(|(&a, &b)| (a as i64 - b as i64).pow(2) as u64).sum();
    10.0 * (255.0f64 * 255.0 * a.len() as f64 / se.max(1) as f64).log10()
}

#[test]
fn headers_read_back() {
    let (w, h) = (200, 120);
    let frames = encode(settings(w, h, RateControl::Cbr { kbps: 400 }, 2), 6);
    let mut parser = crate::vp9::Parser::default();
    for (i, (frame, _)) in frames.iter().enumerate() {
        assert_eq!(crate::vp9::frames(&frame.data).len(), 1);
        let header = parser.parse(&frame.data).unwrap();
        assert_eq!(header.key, i % 4 == 0);
        assert_eq!(frame.key, header.key);
        assert_eq!((header.profile, header.bit_depth, header.subsampling), (0, 8, (true, true)));
        assert_eq!((header.color_space, header.full_range), (2, false));
        assert_eq!((header.width, header.height), (w, h));
        assert!(header.show && header.show_existing.is_none());
        assert!(header.parallel && !header.error_resilient && header.refresh_context);
        assert_eq!(header.refresh, if header.key { 0xff } else { 1 });
        assert!(header.base_q > 0 && header.filter_level > 0);
        if header.key {
            assert_eq!(crate::vp9::keyframe_size(&frame.data), Some((w, h)));
        }
    }
}

/// The same input gives the same bytes, whatever the threads do; the hash
/// pins the output, so a change to it is seen.
#[test]
fn output_is_deterministic() {
    // Wide enough for two tile columns.
    let run = || encode(settings(528, 96, RateControl::ConstantQp(120), 4), 5);
    let (a, b) = (run(), run());
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for ((fa, ra), (fb, rb)) in a.iter().zip(&b) {
        assert_eq!(fa.data, fb.data);
        assert_eq!(ra, rb);
        for &byte in &fa.data {
            hash = (hash ^ byte as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    assert_eq!(hash, 0xbb34_cfa4_d1bc_2441, "{hash:#018x}");
}

/// Finer quantizers give larger frames and closer pictures.
#[test]
fn quantizer_trades_size_for_quality() {
    let (w, h) = (176, 144);
    let mut last = (0usize, 0.0f64);
    for q in [200, 120, 40] {
        let frames = encode(settings(w, h, RateControl::ConstantQp(q), 1), 3);
        let bytes: usize = frames.iter().map(|(f, _)| f.data.len()).sum();
        let (w, h) = (w as usize, h as usize);
        let quality = frames
            .iter()
            .enumerate()
            .map(|(t, (_, recon))| psnr(&picture(w, h, t)[..w * h], &recon[..w * h]))
            .fold(f64::MAX, f64::min);
        assert!(bytes > last.0 && quality > last.1, "q {q}: {bytes} bytes, {quality:.2} dB");
        last = (bytes, quality);
    }
    assert!(last.1 > 40.0, "{:.2} dB", last.1);
}

/// This crate's VP9 decoder gives back the encoder's own reconstruction,
/// hidden alternate reference frames and golden frames included.
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
#[test]
fn decodes_to_the_reconstruction() {
    let good = |s: Settings| Settings { speed: Speed::Good, keyint: 30, ..s };
    for (s, count) in [
        (settings(528, 96, RateControl::Cbr { kbps: 600 }, 2), 9),
        (settings(200, 120, RateControl::ConstantQp(40), 2), 9),
        (good(settings(200, 120, RateControl::Cbr { kbps: 400 }, 3)), 40),
        (good(settings(70, 46, RateControl::ConstantQp(90), 2)), 24),
    ] {
        let (w, h) = (s.width, s.height);
        let frames = encode(s, count);
        assert_eq!(frames.len(), count);
        let mut decoder = crate::vp9dec::Vp9Decoder::new();
        for (i, (frame, recon)) in frames.iter().enumerate() {
            decoder.decode(&frame.data, i as i64).unwrap();
            let f = decoder.receive().unwrap();
            assert_eq!((f.width, f.height, f.stride()), (w, h, w as usize));
            assert!(f.luma() == &recon[..(w * h) as usize], "frame {i}");
            assert!(f.chroma() == &recon[(w * h) as usize..], "frame {i}");
        }
    }
}

/// Lossless frames come back exactly as they went in, through the decoder too.
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
#[test]
fn lossless_keeps_every_sample() {
    let (w, h) = (200, 120);
    for speed in [Speed::Fast, Speed::Good] {
        let frames = encode(Settings { speed, ..settings(w, h, RateControl::Lossless, 2) }, 6);
        let mut decoder = crate::vp9dec::Vp9Decoder::new();
        for (i, (frame, recon)) in frames.iter().enumerate() {
            assert!(*recon == picture(w as usize, h as usize, i), "frame {i}");
            decoder.decode(&frame.data, i as i64).unwrap();
            let f = decoder.receive().unwrap();
            assert!(f.luma() == &recon[..(w * h) as usize] && f.chroma() == &recon[(w * h) as usize..]);
        }
    }
}

/// Decodes a clip on the GPU and compares every frame with the encoder's
/// own reconstruction.
#[cfg(windows)]
#[test]
#[ignore = "needs a GPU that decodes VP9"]
fn gpu_decodes_the_reconstruction() {
    let (w, h) = (640, 360);
    let frames = encode(
        Settings { keyint: 30, ..settings(w, h, RateControl::Cbr { kbps: 800 }, 0) },
        60,
    );
    let mut decoder = crate::d3d11va::D3d11va::new(None, crate::VideoCodec::Vp9, (0, 0)).unwrap();
    let mut decoded = Vec::new();
    for (i, (frame, _)) in frames.iter().enumerate() {
        decoder.send(&frame.data, i as i64, false).unwrap();
        while let Some(f) = decoder.receive() {
            assert_eq!((f.width, f.height), (w, h));
            decoded.push(f.data.to_vec());
        }
    }
    decoder.send(&[], 0, true).unwrap();
    while let Some(f) = decoder.receive() {
        decoded.push(f.data.to_vec());
    }
    assert_eq!(decoded.len(), frames.len());
    let differing = frames.iter().zip(&decoded).filter(|((_, recon), data)| recon != *data).count();
    assert_eq!(differing, 0);
}
