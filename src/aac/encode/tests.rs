use super::*;
use crate::aac::AacDecoder;
use crate::test_signals::{channel, lag, snr, stereo};
use crate::codec::AudioCodec;
use std::f64::consts::TAU;

/// Encodes `pcm` and decodes it again with this crate's decoder.
fn round_trip(pcm: &[f32], rate: u32, channels: u32, bitrate: u32) -> (Vec<f32>, usize, usize) {
    let (decoded, frames, bytes, _) = round_trip_with(AacEncoder::new(rate, channels, bitrate).unwrap(), pcm);
    (decoded, frames, bytes)
}

/// [`round_trip`] with a set up encoder; the decoder comes back too.
fn round_trip_with(mut encoder: AacEncoder, pcm: &[f32]) -> (Vec<f32>, usize, usize, AacDecoder) {
    let (rate, channels) = (encoder.sample_rate, encoder.channels as u32);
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
    (decoded, frames.len(), bytes, decoder)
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

#[test]
fn shapes_noise_under_uneven_sound_only() {
    let rate = 48_000;
    let pcm = stereo("mix", rate, 2.0);
    let (shaped, _, _, decoder) = round_trip_with(AacEncoder::new(rate, 2, 128_000).unwrap(), &pcm);
    assert!(decoder.stats.tns_long > 0);
    let mut plain = AacEncoder::new(rate, 2, 128_000).unwrap();
    plain.tns = false;
    let (unshaped, _, _, _) = round_trip_with(plain, &pcm);
    let (with, without) = (snr(&pcm, &shaped, DELAY as usize, 2), snr(&pcm, &unshaped, DELAY as usize, 2));
    assert!(with >= without, "{with:.1} dB with, {without:.1} dB without");
    // A held tone is as loud all through a frame.
    let (_, _, _, decoder) = round_trip_with(AacEncoder::new(rate, 2, 128_000).unwrap(), &stereo("tone", rate, 1.0));
    assert_eq!(decoder.stats.tns_long + decoder.stats.tns_short, 0);
}

#[test]
fn noise_bands_keep_their_level() {
    let rate = 48_000;
    let pcm = stereo("noise", rate, 2.0);
    let encoder = AacEncoder::new(rate, 2, 32_000).unwrap();
    let (from, to) = (encoder.noise_from.unwrap(), cutoff_hz(16_000));
    let (decoded, _, _, decoder) = round_trip_with(encoder, &pcm);
    assert!(decoder.stats.codebooks[13] > 100, "{}", decoder.stats.codebooks[13]);
    // Energy of the lines between where noise starts and the cutoff, over
    // long transforms of the left channel.
    let level = |pcm: &[f32], skip: usize| {
        let left: Vec<f32> = channel(pcm, 0, 2)[skip..].to_vec();
        let mut mdct = Mdct::new(1024);
        let half = &windows().long[0];
        let window: Vec<f32> = half.iter().chain(half.iter().rev()).copied().collect();
        let mut out = vec![0f32; 1024];
        let (lo, hi) = ((from / 24_000.0 * 1024.0) as usize, (to / 24_000.0 * 1024.0) as usize);
        let mut sum = 0f64;
        for block in left.windows(2048).step_by(1024).take(80) {
            mdct.run(block, &window, &mut out);
            sum += out[lo..hi].iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
        }
        10.0 * sum.log10()
    };
    let difference = level(&decoded, DELAY as usize) - level(&pcm, 0);
    assert!(difference.abs() < 1.0, "{difference:.2} dB");
    // Past 48 kbit/s a channel codes its noise.
    let (_, _, _, decoder) = round_trip_with(AacEncoder::new(rate, 2, 128_000).unwrap(), &pcm);
    assert_eq!(decoder.stats.codebooks[13], 0);
}

/// HE-AAC frames of `pcm`.
fn he_encode(pcm: &[f32], rate: u32, channels: u32, bitrate: u32, ps: bool) -> (Vec<Vec<u8>>, AacEncoder) {
    let mut encoder = AacEncoder::new_he(rate, channels, bitrate, ps).unwrap();
    let mut frames = Vec::new();
    for chunk in pcm.chunks(997 * channels as usize) {
        encoder.encode(chunk, &mut frames);
    }
    encoder.flush(&mut frames);
    (frames, encoder)
}

/// HE-AAC round trip through this crate's decoder: the decoded output, always stereo (a mono SBR
/// stream may turn on parametric stereo in any frame), and the bitrate.
fn he_round_trip(pcm: &[f32], rate: u32, channels: u32, bitrate: u32, ps: bool) -> (Vec<f32>, f64) {
    let (frames, encoder) = he_encode(pcm, rate, channels, bitrate, ps);
    let mut decoder = AacDecoder::new(&encoder.config()).unwrap();
    assert_eq!(decoder.format(), (rate, 2));
    let mut decoded = Vec::new();
    for frame in &frames {
        decoded.extend(decoder.decode(frame).unwrap());
    }
    let seconds = pcm.len() as f64 / channels as f64 / rate as f64;
    let kbps = frames.iter().map(Vec::len).sum::<usize>() as f64 * 8.0 / seconds / 1000.0;
    (decoded, kbps)
}

/// Mean power spectrum of one channel, 2048-point Hann windows, half overlapped.
fn spectrum(x: &[f32]) -> Vec<f64> {
    let fft = crate::aac::filterbank::Fft::new(2048);
    let window: Vec<f32> = (0..2048).map(|n| (std::f32::consts::PI * (n as f32 + 0.5) / 2048.0).sin().powi(2)).collect();
    let mut sum = vec![0f64; 1024];
    let mut count = 0;
    for block in x.windows(2048).step_by(1024) {
        let mut re: Vec<f32> = block.iter().zip(&window).map(|(a, b)| a * b).collect();
        let mut im = vec![0f32; 2048];
        fft.run(&mut re, &mut im);
        for k in 0..1024 {
            sum[k] += (re[k] as f64).powi(2) + (im[k] as f64).powi(2);
        }
        count += 1;
    }
    sum.iter().map(|v| v / count.max(1) as f64).collect()
}

/// Power in `lo..hi` Hz of a spectrum, dB.
fn band_db(spec: &[f64], rate: u32, lo: f64, hi: f64) -> f64 {
    let bin = rate as f64 / 2048.0;
    let (a, b) = ((lo / bin) as usize, ((hi / bin) as usize).min(spec.len()));
    10.0 * spec[a..b].iter().sum::<f64>().max(1e-20).log10()
}

/// Decoded level minus original per 1.5 kHz band below `top` Hz, channel `c`, dB; the decoded
/// stream `delay` samples late.
fn band_errors(pcm: &[f32], decoded: &[f32], format: (u32, usize), c: usize, delay: usize, top: f64) -> Vec<f64> {
    let (rate, channels) = format;
    let a = spectrum(&channel(pcm, c, channels));
    let b = spectrum(&channel(decoded, c, 2)[delay..]);
    (0..(top / 1500.0) as usize)
        .map(|i| {
            let lo = i as f64 * 1500.0;
            band_db(&b, rate, lo, lo + 1500.0) - band_db(&a, rate, lo, lo + 1500.0)
        })
        .collect()
}

/// Root mean square difference of two spectra in dB, over the bins of `lo..hi` Hz.
fn spectral_distance(a: &[f64], b: &[f64], rate: u32, lo: f64, hi: f64) -> f64 {
    let bin = rate as f64 / 2048.0;
    let range = (lo / bin) as usize..(hi / bin) as usize;
    let count = range.len() as f64;
    let sum: f64 = range.map(|k| (10.0 * (a[k].max(1e-12) / b[k].max(1e-12)).log10()).powi(2)).sum();
    (sum / count).sqrt()
}

fn assert_within(errors: &[f64], limit: f64, what: &str) {
    let text: Vec<String> = errors.iter().map(|e| format!("{e:.1}")).collect();
    assert!(errors.iter().all(|e| e.abs() < limit), "{what}: {}", text.join(" "));
}

#[test]
fn he_aac_keeps_band_levels() {
    for (rate, kbps, top) in [(48_000, 32, 13_500.0), (44_100, 32, 12_000.0), (32_000, 24, 12_000.0)] {
        let pcm = stereo("noise", rate, 2.0);
        let (decoded, got) = he_round_trip(&pcm, rate, 2, kbps * 1000, false);
        assert!((got - kbps as f64).abs() < kbps as f64 * 0.1, "{rate} Hz: {got:.1} kbit/s");
        // The core's delay and the SBR filter banks', to the sample.
        let delay = lag(&pcm, &decoded, 2, HE_DELAY as usize + 64);
        assert!(delay.abs_diff(HE_DELAY as usize) <= 4, "{rate} Hz: delay {delay}");
        for c in 0..2 {
            assert_within(&band_errors(&pcm, &decoded, (rate, 2), c, delay, top), 2.0, &format!("{rate} Hz, channel {c}"));
        }
    }
}

#[test]
fn he_aac_adds_nothing_above_tonal_sound() {
    // A tone and a harmonic note: nothing above 6 kHz to replicate.
    for kind in ["tone", "music"] {
        let pcm: Vec<f32> = channel(&stereo(kind, 48_000, 2.0), 0, 2).iter().flat_map(|&s| [s, s]).collect();
        let (decoded, _) = he_round_trip(&pcm, 48_000, 2, 32_000, false);
        let b = spectrum(&channel(&decoded, 0, 2)[HE_DELAY as usize..]);
        let high = band_db(&b, 48_000, 7000.0, 24_000.0) - band_db(&b, 48_000, 0.0, 24_000.0);
        assert!(high < -50.0, "{kind}: {high:.1} dB above 7 kHz");
    }
}

#[test]
fn he_aac_replicates_high_tones() {
    let rate = 48_000;
    for tone in [7_000.0, 7_500.0, 9_500.0, 12_000.0] {
        let pcm: Vec<f32> = (0..rate as usize * 2)
            .flat_map(|i| {
                let t = i as f64 / rate as f64;
                let s = ((t * tone * TAU).sin() * 0.3 + (t * 500.0 * TAU).sin() * 0.3) as f32;
                [s, s]
            })
            .collect();
        let (decoded, _) = he_round_trip(&pcm, rate, 2, 32_000, false);
        let a = spectrum(&channel(&pcm, 0, 2));
        let b = spectrum(&channel(&decoded, 0, 2)[HE_DELAY as usize..]);
        let level = |s: &[f64]| band_db(s, rate, tone - 2000.0, tone + 2000.0);
        let error = level(&b) - level(&a);
        // The added sinusoid sits in the middle of its band, so a window around the tone.
        assert!(error.abs() < 3.5, "{tone} Hz: {error:.1} dB");
        // Nothing else stands out: no aliases or mirrored copies of the tone.
        let bin = rate as f64 / 2048.0;
        let others = (1000.0 / bin) as usize..1024;
        let strongest = others
            .filter(|&k| ((k as f64 * bin) - tone).abs() > 2000.0)
            .map(|k| 10.0 * b[k].log10())
            .fold(f64::MIN, f64::max);
        let peak = level(&b);
        assert!(peak - strongest > 50.0, "{tone} Hz: tone {peak:.1} dB, strongest other {strongest:.1} dB");
    }
}

/// Energy of 9 to 13.5 kHz per 64-sample slot, through the encoder's QMF analysis.
fn high_envelope(x: &[f32]) -> Vec<f64> {
    let mut a = crate::aac::sbr::qmf::Analysis64::new();
    let mut out = [[0f32; 2]; 64];
    x.as_chunks::<64>()
        .0
        .iter()
        .map(|chunk| {
            let buf: Vec<f32> = chunk.iter().map(|v| v * 32768.0).collect();
            a.run(&buf, &mut out);
            out[24..36].iter().map(|v| (v[0] as f64).powi(2) + (v[1] as f64).powi(2)).sum::<f64>()
        })
        .collect()
}

#[test]
fn he_aac_follows_transients() {
    let rate = 48_000;
    let pcm = stereo("transients", rate, 2.0);
    let (decoded, _) = he_round_trip(&pcm, rate, 2, 32_000, false);
    let a = high_envelope(&channel(&pcm, 0, 2));
    let b = high_envelope(&channel(&decoded, 0, 2)[HE_DELAY as usize..]);
    let db = |v: &[f64], r: std::ops::Range<usize>| 10.0 * v[r].iter().sum::<f64>().max(1.0).log10();
    // A click every 0.25 s, 187.5 slots.
    for n in 1..8 {
        let onset = (n as f64 * 0.25 * rate as f64 / 64.0) as usize;
        let attack = db(&b, onset..onset + 8) - db(&a, onset..onset + 8);
        assert!(attack.abs() < 3.0, "click {n}: {attack:.1} dB");
        // What comes before the click stays well below it.
        let before = db(&b, onset - 8..onset - 2) - db(&a, onset..onset + 8);
        assert!(before < -15.0, "click {n}: {before:.1} dB before");
    }
}

#[test]
fn he_aac_v2_keeps_the_stereo_image() {
    let rate = 48_000;
    // Noise, louder left, and a tone on the right.
    let noise = stereo("noise", rate, 2.0);
    let pcm: Vec<f32> = noise
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(i, s)| {
            let tone = ((i as f64 / rate as f64 * 3000.0 * TAU).sin() * 0.2) as f32;
            [s[0], s[1] * 0.3 + tone]
        })
        .collect();
    let (decoded, kbps) = he_round_trip(&pcm, rate, 2, 24_000, true);
    assert!((kbps - 24.0).abs() < 2.4, "{kbps:.1} kbit/s");
    for c in 0..2 {
        assert_within(&band_errors(&pcm, &decoded, (rate, 2), c, HE_DELAY as usize, 12_000.0), 2.0, &format!("channel {c}"));
    }
}

#[test]
fn he_aac_mono() {
    let rate = 48_000;
    let pcm = channel(&stereo("noise", rate, 2.0), 0, 2);
    let (decoded, kbps) = he_round_trip(&pcm, rate, 1, 24_000, false);
    assert!((kbps - 24.0).abs() < 2.4, "{kbps:.1} kbit/s");
    assert_within(&band_errors(&pcm, &decoded, (rate, 1), 0, HE_DELAY as usize, 13_500.0), 2.0, "mono");
}

#[test]
fn he_aac_signals_sbr() {
    let pcm = stereo("noise", 48_000, 0.5);
    for ps in [false, true] {
        let (frames, encoder) = he_encode(&pcm, 48_000, 2, 32_000, ps);
        let config = crate::aac::config::AudioConfig::parse(&encoder.config()).unwrap();
        assert_eq!((config.sample_rate, config.extension_rate, config.channel_config), (24_000, Some(48_000), 2 - ps as u8));
        assert!(config.sbr_present && config.ps_present == ps);
        // ADTS states the core alone, as AAC-LC at 24 kHz.
        let header = crate::ts::adts_header(&encoder.config()).unwrap();
        assert_eq!((header[2] >> 6, (header[2] >> 2) & 0xf), (1, 6));
        // Read back from ADTS, the track has the output rate and the explicit config.
        let mut file = Vec::new();
        for f in &frames {
            file.extend_from_slice(&crate::ts::adts(&header, f.len()));
            file.extend_from_slice(f);
        }
        let demuxer = crate::demuxer::Demuxer::open(std::io::Cursor::new(file)).unwrap();
        let track = &demuxer.tracks()[0];
        assert_eq!(track.kind, crate::demuxer::TrackKind::Audio { codec: AudioCodec::Aac, sample_rate: 48_000, channels: 2 });
        assert!(crate::aac::sbr_config(&track.config));
        if !ps {
            assert_eq!(track.config, encoder.config());
        }
    }
}

/// HE-AAC frames of `pcm` as an ADTS file, decoded by the ffmpeg binary at `TC_FFMPEG`; the file
/// goes to `TC_HEAAC_DIR` or the temporary folder.
fn ffmpeg_round_trip(pcm: &[f32], rate: u32, channels: u32, bitrate: u32, ps: bool, name: &str) -> (Vec<f32>, String) {
    let ffmpeg = std::env::var("TC_FFMPEG").expect("TC_FFMPEG names the ffmpeg binary");
    let dir = std::env::var("TC_HEAAC_DIR").map(std::path::PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    let (frames, encoder) = he_encode(pcm, rate, channels, bitrate, ps);
    let header = crate::ts::adts_header(&encoder.config()).unwrap();
    let mut file = Vec::new();
    for f in &frames {
        file.extend_from_slice(&crate::ts::adts(&header, f.len()));
        file.extend_from_slice(f);
    }
    let path = dir.join(format!("{name}.aac"));
    std::fs::write(&path, file).unwrap();
    let out = std::process::Command::new(&ffmpeg)
        .args(["-v", "error", "-i"])
        .arg(&path)
        .args(["-f", "f32le", "-"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let decoded = out.stdout.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
    let probe = std::process::Command::new(ffmpeg.replace("ffmpeg", "ffprobe"))
        .args(["-v", "error", "-show_entries", "stream=profile,sample_rate,channels", "-of", "compact=p=0:nk=1"])
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    (decoded, String::from_utf8_lossy(&probe.stdout).trim().to_string())
}

/// Another decoder plays the streams back the same: `TC_FFMPEG` names an ffmpeg binary, with
/// ffprobe next to it.
#[test]
#[ignore]
fn he_aac_plays_in_another_decoder() {
    let rate = 48_000;
    for (kind, channels, kbps, ps, profile) in [
        ("noise", 2, 32, false, "HE-AAC|48000|2"),
        ("sweep", 2, 32, false, "HE-AAC|48000|2"),
        ("transients", 2, 32, false, "HE-AAC|48000|2"),
        ("mix", 2, 48, false, "HE-AAC|48000|2"),
        ("noise", 2, 24, true, "HE-AACv2|48000|2"),
        ("mix", 2, 24, true, "HE-AACv2|48000|2"),
        // A mono SBR stream may carry parametric stereo in any frame: it plays as stereo.
        ("noise", 1, 24, false, "HE-AACv2|48000|2"),
    ] {
        let mut pcm = stereo(kind, rate, 4.0);
        if channels == 1 {
            pcm = channel(&pcm, 0, 2);
        }
        let (theirs, probed) = ffmpeg_round_trip(&pcm, rate, channels, kbps * 1000, ps, kind);
        assert_eq!(probed, profile);
        let (ours, _) = he_round_trip(&pcm, rate, channels, kbps * 1000, ps);
        let both: Vec<f32> = if channels == 1 { pcm.iter().flat_map(|&s| [s, s]).collect() } else { pcm.clone() };
        let delay = lag(&both, &theirs, 2, HE_DELAY as usize + 64);
        assert!(delay.abs_diff(HE_DELAY as usize) <= 4, "{kind}: delay {delay}");
        for c in 0..channels as usize {
            let original = spectrum(&channel(&pcm, c, channels as usize));
            let [theirs, ours] = [&theirs, &ours].map(|d| spectrum(&channel(d, c, 2)[delay..]));
            // The two decoders agree, and both stay near the original up to the SBR range's top.
            let apart = spectral_distance(&theirs, &ours, rate, 100.0, 14_000.0);
            let off = spectral_distance(&theirs, &original, rate, 100.0, 14_000.0);
            let bands: Vec<String> = (0..9)
                .map(|i| {
                    let lo = i as f64 * 1500.0;
                    format!("{:.1}", band_db(&theirs, rate, lo, lo + 1500.0) - band_db(&original, rate, lo, lo + 1500.0))
                })
                .collect();
            let name = if ps { " PS" } else { "" };
            println!("{kind} {kbps} kbit/s{name}, channel {c}: decoders {apart:.2} dB apart, {off:.2} dB from the original");
            println!("  per 1.5 kHz band, dB: {}", bands.join(" "));
            assert!(apart < 1.0, "{kind}: decoders {apart:.2} dB apart");
        }
    }
}
