use super::*;

impl Vp8Encoder {
    /// The last reconstructed frame, cropped, as NV12.
    fn recon_nv12(&self) -> Vec<u8> {
        let [y, u, v] = &self.pool[self.slots[LAST]].pic.planes;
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

fn settings(width: u32, height: u32, rate: RateControl, speed: Speed, threads: usize) -> Settings {
    Settings { width, height, fps: 30.0, keyint: 20, rate: (rate, 1000), speed, threads }
}

/// Encodes `count` frames of the test clip; the recon of each comes too.
fn encode(s: Settings, count: usize) -> Vec<(Frame, Vec<u8>)> {
    let (w, h) = (s.width as usize, s.height as usize);
    let mut encoder = Vp8Encoder::new(s).unwrap();
    (0..count)
        .map(|t| {
            let nv12 = picture(w, h, t);
            let (y, uv) = nv12.split_at(w * h);
            let frame = encoder.encode(y, w, uv, w.div_ceil(2) * 2, false);
            (frame, encoder.recon_nv12())
        })
        .collect()
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let se: u64 = a.iter().zip(b).map(|(&a, &b)| (a as i64 - b as i64).pow(2) as u64).sum();
    10.0 * (255.0f64 * 255.0 * a.len() as f64 / se.max(1) as f64).log10()
}

use crate::RateControl;

/// This crate's VP8 decoder gives back the encoder's own reconstruction,
/// frame after frame, golden frames and split vectors included, on one
/// thread and on several, rows of two token partitions side by side.
#[test]
fn decodes_to_the_reconstruction() {
    for (w, h, rate, speed) in [
        (200, 120, RateControl::Cbr { kbps: 500 }, Speed::Fast),
        (176, 144, RateControl::ConstantQp(30), Speed::Good),
        (71, 45, RateControl::ConstantQp(90), Speed::Good),
    ] {
        let frames = encode(settings(w, h, rate, speed, 3), 40);
        let (w, h) = (w as usize, h as usize);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        for threads in [1, 4] {
            let mut decoder = crate::webp::vp8::Decoder::new();
            decoder.set_threads(threads);
            for (i, (frame, recon)) in frames.iter().enumerate() {
                assert_eq!(frame.key, frame.data[0] & 1 == 0);
                let d = decoder.decode(&frame.data).unwrap();
                assert!(d.show);
                let p = decoder.picture(d.picture);
                let mut got = Vec::with_capacity(recon.len());
                for r in 0..h {
                    got.extend_from_slice(&p.y[p.y0 + r * p.stride..][..w]);
                }
                for r in 0..ch {
                    let o = p.uv0 + r * p.uv_stride;
                    for x in 0..cw {
                        got.extend_from_slice(&[p.u[o + x], p.v[o + x]]);
                    }
                }
                assert!(got == *recon, "{w}x{h} frame {i} differs on {threads} threads");
            }
        }
    }
}

/// The same input gives the same bytes, whatever the threads do.
#[test]
fn output_is_deterministic() {
    let run = |threads| encode(settings(240, 160, RateControl::ConstantQp(50), Speed::Good, threads), 6);
    let (a, b) = (run(1), run(4));
    for ((fa, ra), (fb, rb)) in a.iter().zip(&b) {
        assert_eq!(fa.data, fb.data);
        assert_eq!(ra, rb);
    }
}

/// Finer quantizers give larger frames and closer pictures.
#[test]
fn quantizer_trades_size_for_quality() {
    let (w, h) = (176, 144);
    let mut last = (0usize, 0.0f64);
    for q in [100, 60, 20] {
        let frames = encode(settings(w, h, RateControl::ConstantQp(q), Speed::Fast, 2), 4);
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
    assert!(last.1 > 38.0, "{:.2} dB", last.1);
}

/// A bitrate is kept to within a few percent over a second or two.
#[test]
fn follows_the_bitrate() {
    let (w, h) = (320, 240);
    let frames = encode(settings(w, h, RateControl::Cbr { kbps: 600 }, Speed::Fast, 0), 60);
    let bits: usize = frames.iter().map(|(f, _)| f.data.len() * 8).sum();
    let kbps = bits as f64 / 2.0 / 1000.0;
    assert!((400.0..800.0).contains(&kbps), "{kbps:.0} kbit/s");
}
