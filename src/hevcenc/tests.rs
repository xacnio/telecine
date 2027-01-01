use super::*;
use crate::hevcdec::HevcDecoder;

/// A picture with flat areas, gradients, edges at many angles, fine lines
/// and noise, as NV12.
pub(super) fn scene(w: usize, h: usize, seed: u32) -> Vec<u8> {
    let mut state = seed.wrapping_mul(2_654_435_761).max(1);
    let mut noise = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state % 17) as i32 - 8
    };
    let mut out = vec![0u8; w * h * 3 / 2];
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f64 / w as f64, y as f64 / h as f64);
            let mut v = 40.0 + 150.0 * fx * (1.0 - fy);
            let (dx, dy) = (fx - 0.6, fy - 0.4);
            if dx * dx + dy * dy < 0.05 {
                v = 200.0 + 30.0 * (x as f64 * 0.7).sin();
            }
            if (x / 3 + y / 5) % 9 == 0 && fx < 0.3 {
                v = 235.0;
            }
            if fy > 0.7 {
                v = 90.0 + noise() as f64 * 3.0;
            }
            out[y * w + x] = (v as i32 + noise() / 4).clamp(16, 235) as u8;
        }
    }
    for y in 0..h / 2 {
        for x in 0..w / 2 {
            let at = w * h + y * w + 2 * x;
            out[at] = (128 + (x as i32 - y as i32) / 3).clamp(16, 240) as u8;
            out[at + 1] = (128 + ((x * 7 + y * 3) % 40) as i32 - 20).clamp(16, 240) as u8;
        }
    }
    out
}

fn decode(stream: &[u8]) -> Vec<u8> {
    let mut d = HevcDecoder::new().unwrap();
    d.decode(stream, 0).unwrap();
    d.flush().unwrap();
    let frame = d.receive().expect("a picture");
    frame.data
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let se: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum();
    10.0 * (255.0f64.powi(2) * a.len() as f64 / se.max(1e-9)).log10()
}

#[test]
fn the_decoder_reconstructs_what_the_encoder_did() {
    for (w, h, qp, threads) in [(64, 64, 30, 1), (200, 136, 22, 3), (130, 74, 40, 2), (256, 256, 12, 4)] {
        let src = scene(w, h, w as u32);
        let encoded = encode(&src, (w as u32, h as u32), qp, threads).unwrap();
        let decoded = decode(&encoded.stream);
        assert!(decoded == encoded.output, "{w}x{h} at QP {qp}");
        let quality = psnr(&src[..w * h], &decoded[..w * h]);
        assert!(quality > 50.0 - qp as f64, "{w}x{h} at QP {qp}: {quality:.1} dB");
    }
}

#[test]
fn threads_change_nothing() {
    let src = scene(192, 128, 5);
    let one = encode(&src, (192, 128), 27, 1).unwrap();
    let four = encode(&src, (192, 128), 27, 4).unwrap();
    assert!(one.stream == four.stream);
}

#[test]
fn sharp_strokes_decode_as_coded() {
    // One-pixel strokes on a flat ground, where 4x4 blocks skip the transform.
    let (w, h) = (96, 64);
    let mut src = vec![128u8; w * h * 3 / 2];
    for y in 0..h {
        for x in 0..w {
            let stroke = (x * 7 + y * 3) % 11 < 2 || (y % 9 == 4 && x % 13 < 8);
            src[y * w + x] = if stroke { 20 } else { 230 };
        }
    }
    for qp in [22, 37] {
        let encoded = encode(&src, (w as u32, h as u32), qp, 1).unwrap();
        assert!(decode(&encoded.stream) == encoded.output, "QP {qp}");
    }
}
