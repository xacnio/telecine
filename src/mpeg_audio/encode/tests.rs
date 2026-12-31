use super::*;
use crate::mpeg_audio::synth::Synth;
use crate::mpeg_audio::tables::tables;
use crate::mpeg_audio::MpegAudioDecoder;
use crate::test_signals::{channel, lag, snr, stereo};

/// Encodes `pcm` and decodes it again with this crate's decoder.
fn round_trip(pcm: &[f32], rate: u32, channels: u32, bitrate: u32) -> (Vec<f32>, usize, usize) {
    let mut encoder = Mp3Encoder::new(rate, channels, bitrate).unwrap();
    let mut frames = Vec::new();
    for chunk in pcm.chunks(997 * channels as usize) {
        encoder.encode(chunk, &mut frames);
    }
    encoder.flush(&mut frames);
    let bytes: usize = frames.iter().map(Vec::len).sum();
    let mut decoder = MpegAudioDecoder::new();
    let mut decoded = Vec::new();
    for frame in &frames {
        decoded.extend(decoder.decode(frame).unwrap());
    }
    assert_eq!(decoder.format(), Some((rate, channels as u16)));
    (decoded, frames.len(), bytes)
}

#[test]
fn the_polyphase_filters_rebuild_the_signal() {
    let input: Vec<f32> = (0..4096).map(|n| ((n as f32 * 0.013).sin() + (n as f32 * 0.31).sin()) * 0.4).collect();
    let mut analysis = Polyphase::new();
    let mut synth = Synth::new();
    let mut output = vec![0f32; input.len()];
    for (chunk, out) in input.chunks(32).zip(output.chunks_mut(32)) {
        let mut sub = [0f32; 32];
        analysis.run(chunk, &mut sub);
        synth.process(tables(), &sub, out, 1);
    }
    let delay = 481;
    assert!(snr(&input[..input.len() - delay], &output, delay, 1) > 70.0);
}

#[test]
fn encodes_what_the_decoder_plays_back() {
    let rate = 48_000;
    let seconds = 2.0;
    for (kind, bitrate, least) in [
        ("tone", 192_000, 30.0),
        ("sweep", 192_000, 18.0),
        ("music", 192_000, 20.0),
        ("noise", 192_000, 3.0),
        ("transients", 192_000, 6.0),
        ("music", 128_000, 16.0),
        ("sweep", 64_000, 10.0),
    ] {
        let pcm = stereo(kind, rate, seconds);
        let (decoded, frames, bytes) = round_trip(&pcm, rate, 2, bitrate);
        let samples = pcm.len() / 2;
        assert_eq!(frames, (samples + DELAY as usize).div_ceil(1152), "{kind}");
        if kind != "tone" && kind != "music" {
            assert_eq!(lag(&pcm, &decoded, 2, 2048), DELAY as usize, "{kind}");
        }
        let quality = snr(&pcm, &decoded, DELAY as usize, 2);
        let kbps = bytes as f64 * 8.0 / (frames * 1152) as f64 * rate as f64 / 1000.0;
        assert!(quality > least, "{kind} at {bitrate}: {quality:.1} dB");
        // Constant bit rate.
        assert!((kbps - bitrate as f64 / 1000.0).abs() < 0.5, "{kind}: {kbps} kbit/s");
    }
}

#[test]
fn other_rates_and_mono() {
    for (rate, channels, bitrate) in
        [(44_100, 1, 96_000), (32_000, 2, 128_000), (24_000, 2, 64_000), (22_050, 1, 32_000), (16_000, 2, 48_000), (11_025, 1, 24_000), (8_000, 1, 16_000)]
    {
        let pcm = stereo("music", rate, 1.0);
        let pcm = if channels == 1 { channel(&pcm, 0, 2) } else { pcm };
        let (decoded, frames, _) = round_trip(&pcm, rate, channels, bitrate);
        let per_frame = if rate >= 32_000 { 1152 } else { 576 };
        assert_eq!(frames, (pcm.len() / channels as usize + DELAY as usize).div_ceil(per_frame), "{rate} Hz");
        let quality = snr(&pcm, &decoded, DELAY as usize, channels as usize);
        assert!(quality > 10.0, "{rate} Hz, {channels} channels: {quality:.1} dB");
    }
}

#[test]
fn refuses_what_it_cannot_encode() {
    assert!(Mp3Encoder::new(96_000, 2, 128_000).is_err());
    assert!(Mp3Encoder::new(44_100, 3, 128_000).is_err());
    assert!(Mp3Encoder::new(44_100, 0, 128_000).is_err());
    assert!(Mp3Encoder::new(44_100, 2, 1_000).is_err());
    // Rates past the table are lowered to what it has.
    assert_eq!(Mp3Encoder::new(48_000, 2, 500_000).unwrap().bitrate(), 320_000);
    assert_eq!(Mp3Encoder::new(48_000, 2, 200_000).unwrap().bitrate(), 192_000);
    assert_eq!(Mp3Encoder::new(22_050, 2, 320_000).unwrap().bitrate(), 160_000);
}
