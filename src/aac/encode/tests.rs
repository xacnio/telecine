use super::*;
use crate::aac::AacDecoder;
use crate::test_signals::{channel, lag, snr, stereo};

/// Encodes `pcm` and decodes it again with this crate's decoder.
fn round_trip(pcm: &[f32], rate: u32, channels: u32, bitrate: u32) -> (Vec<f32>, usize, usize) {
    let mut encoder = AacEncoder::new(rate, channels, bitrate).unwrap();
    let mut frames = Vec::new();
    for chunk in pcm.chunks(997 * channels as usize) {
        encoder.encode(chunk, &mut frames);
    }
    encoder.flush(&mut frames);
    let bytes: usize = frames.iter().map(Vec::len).sum();
    let mut decoder = AacDecoder::new(&encoder.config()).unwrap();
    assert_eq!(decoder.format(), (rate, channels as u16));
    let mut decoded = Vec::new();
    for frame in &frames {
        decoded.extend(decoder.decode(frame).unwrap());
    }
    (decoded, frames.len(), bytes)
}

#[test]
fn encodes_what_the_decoder_plays_back() {
    let rate = 48_000;
    let seconds = 2.0;
    for (kind, bitrate, least) in [
        ("tone", 128_000, 30.0),
        ("sweep", 128_000, 18.0),
        ("music", 128_000, 20.0),
        ("noise", 128_000, 3.0),
        ("transients", 128_000, 6.0),
        ("music", 192_000, 24.0),
        ("noise", 192_000, 4.5),
        ("sweep", 64_000, 12.0),
    ] {
        let pcm = stereo(kind, rate, seconds);
        let (decoded, frames, bytes) = round_trip(&pcm, rate, 2, bitrate);
        let samples = pcm.len() / 2;
        assert_eq!(frames, (samples + DELAY as usize).div_ceil(FRAME), "{kind}");
        if kind != "tone" && kind != "music" {
            assert_eq!(lag(&pcm, &decoded, 2, 2048), DELAY as usize, "{kind}");
        }
        let quality = snr(&pcm, &decoded, DELAY as usize, 2);
        let kbps = bytes as f64 * 8.0 / seconds / 1000.0;
        assert!(quality > least, "{kind} at {bitrate}: {quality:.1} dB");
        // Easy signals take less; none more, the reservoir's swing allowed for.
        assert!(kbps < bitrate as f64 / 1000.0 * 1.08, "{kind}: {kbps} kbit/s");
    }
}

#[test]
fn other_rates_and_mono() {
    for (rate, channels, bitrate) in [(44_100, 1, 96_000), (32_000, 2, 96_000), (22_050, 1, 32_000), (16_000, 2, 48_000), (8_000, 1, 24_000)] {
        let pcm = stereo("music", rate, 1.0);
        let pcm = if channels == 1 { channel(&pcm, 0, 2) } else { pcm };
        let (decoded, _, _) = round_trip(&pcm, rate, channels, bitrate);
        let quality = snr(&pcm, &decoded, DELAY as usize, channels as usize);
        assert!(quality > 12.0, "{rate} Hz, {channels} channels: {quality:.1} dB");
    }
}

#[test]
fn short_blocks_follow_attacks() {
    let rate = 48_000;
    let mut pcm = vec![0f32; rate as usize * 2];
    // Silence, then a loud click at 0.5 s.
    for i in 24_000..24_400 {
        pcm[i * 2] = ((i as f32) * 0.7).sin() * 0.9;
        pcm[i * 2 + 1] = pcm[i * 2];
    }
    let mut encoder = AacEncoder::new(rate, 2, 128_000).unwrap();
    let mut sequences = Vec::new();
    let mut frames = Vec::new();
    for chunk in pcm.chunks(2048) {
        encoder.encode(chunk, &mut frames);
        while sequences.len() < frames.len() {
            sequences.push(encoder.sequence);
        }
    }
    assert!(sequences.contains(&EIGHT_SHORT), "{sequences:?}");
    let start = sequences.iter().position(|&s| s == LONG_START).unwrap();
    assert_eq!(sequences[start + 1], EIGHT_SHORT);
    let (decoded, _, _) = round_trip(&pcm, rate, 2, 128_000);
    // No pre-echo of note before the click: the quiet part stays quiet.
    let before: f32 = decoded[2 * 1024..2 * (1024 + 22_000)].iter().map(|v| v.abs()).fold(0.0, f32::max);
    assert!(before < 0.01, "{before}");
}

#[test]
fn refuses_what_it_cannot_encode() {
    assert!(AacEncoder::new(96_000, 2, 128_000).is_err());
    assert!(AacEncoder::new(44_000, 2, 128_000).is_err());
    assert!(AacEncoder::new(48_000, 0, 128_000).is_err());
    assert!(AacEncoder::new(48_000, 3, 128_000).is_err());
    assert!(AacEncoder::new(48_000, 2, 0).is_err());
    // Rates past what a frame holds come down.
    assert!(AacEncoder::new(8_000, 2, 320_000).unwrap().bitrate() < 100_000);
}

#[test]
fn silence_is_small() {
    let pcm = vec![0f32; 96_000];
    let (decoded, frames, bytes) = round_trip(&pcm, 48_000, 2, 128_000);
    assert!(decoded.iter().all(|&v| v == 0.0));
    assert!(bytes / frames < 16, "{bytes} bytes");
}
