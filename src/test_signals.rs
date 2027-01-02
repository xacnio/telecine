//! Signals and measures for the audio encoders' tests.

use std::f64::consts::TAU;

/// Interleaved stereo in -1..1, `seconds` long at `rate`.
pub(crate) fn stereo(kind: &str, rate: u32, seconds: f64) -> Vec<f32> {
    let n = (rate as f64 * seconds) as usize;
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut noise = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let mut out = Vec::with_capacity(n * 2);
    let mut phase = 0f64;
    for i in 0..n {
        let t = i as f64 / rate as f64;
        let (l, r) = match kind {
            "tone" => {
                let s = (t * 1000.0 * TAU).sin() * 0.5;
                (s, s * 0.7)
            }
            "sweep" => {
                // 50 Hz to 16 kHz, logarithmic.
                let f = 50.0 * (320f64).powf(t / seconds);
                phase += f / rate as f64 * TAU;
                (phase.sin() * 0.5, (phase * 1.0001).cos() * 0.4)
            }
            "noise" => (noise() * 0.3, noise() * 0.3),
            "transients" => {
                // Clicks of decaying noise four times a second over a quiet chord.
                let since = t % 0.25;
                let burst = (-since * 60.0).exp() * 0.8;
                let chord = ((t * 220.0 * TAU).sin() + (t * 277.2 * TAU).sin() + (t * 329.6 * TAU).sin()) * 0.05;
                let n = noise() * burst;
                (chord + n, chord - n * 0.5)
            }
            "mix" => {
                // A chord that changes every half second with decaying
                // notes, a kick each beat and hi-hat noise between.
                let chords = [[261.6, 329.6, 392.0], [220.0, 261.6, 329.6], [174.6, 220.0, 261.6], [196.0, 246.9, 293.7]];
                let chord = &chords[(t / 0.5) as usize % 4];
                let since = t % 0.5;
                let note: f64 = chord
                    .iter()
                    .map(|&f| {
                        (1..6).map(|h| (t * f * h as f64 * TAU).sin() / (h * h) as f64).sum::<f64>() * (-since * 3.0).exp()
                    })
                    .sum::<f64>()
                    * 0.15;
                let beat = t % 0.25;
                let kick = (TAU * (50.0 * beat + 80.0 * (1.0 - (-beat * 30.0).exp()) / 30.0)).sin() * (-beat * 12.0).exp() * 0.4;
                let off = (t + 0.125) % 0.25;
                let hat = noise() * (-off * 80.0).exp() * 0.12;
                (note + kick + hat, note * 0.8 + kick + hat * 0.6)
            }
            _ => {
                // Harmonics with vibrato, like a held instrument note, panned.
                let vibrato = (t * 5.0 * TAU).sin() * 0.003;
                let mut s = 0.0;
                for h in 1..12 {
                    s += (t * 330.0 * h as f64 * (1.0 + vibrato) * TAU).sin() * 0.3 / h as f64;
                }
                (s * 0.8, s * 0.5 + noise() * 0.01)
            }
        };
        out.push(l as f32);
        out.push(r as f32);
    }
    out
}

/// One channel of interleaved stereo.
pub(crate) fn channel(pcm: &[f32], c: usize, channels: usize) -> Vec<f32> {
    pcm.iter().skip(c).step_by(channels).copied().collect()
}

/// Signal to noise ratio of `decoded`, `delay` samples late, over the
/// reference's length (interleaved, the same channels), dB.
pub(crate) fn snr(reference: &[f32], decoded: &[f32], delay: usize, channels: usize) -> f64 {
    let mut signal = 0f64;
    let mut noise = 0f64;
    for (i, &r) in reference.iter().enumerate() {
        let d = decoded.get(i + delay * channels).copied().unwrap_or(0.0);
        signal += (r as f64).powi(2);
        noise += (r as f64 - d as f64).powi(2);
    }
    10.0 * (signal / noise.max(1e-20)).log10()
}

/// The lag, up to `max`, at which `decoded`'s first channel matches the
/// reference's best.
pub(crate) fn lag(reference: &[f32], decoded: &[f32], channels: usize, max: usize) -> usize {
    let r = channel(reference, 0, channels);
    let d = channel(decoded, 0, channels);
    let span = r.len().min(d.len().saturating_sub(max)).min(48_000);
    (0..=max)
        .max_by(|&a, &b| {
            let score = |lag: usize| (0..span).map(|i| r[i] as f64 * d[i + lag] as f64).sum::<f64>();
            score(a).total_cmp(&score(b))
        })
        .unwrap()
}

/// The first audio track of `path` as its decoder gives it, gaps left out,
/// with the time of the first sample.
pub(crate) fn decode_file(path: &std::path::Path) -> (Vec<f32>, i64) {
    let file = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let mut demuxer = crate::Demuxer::open(file).unwrap();
    let audio = |t: &&crate::Track| matches!(t.kind, crate::TrackKind::Audio { .. });
    let track = demuxer.tracks().iter().find(audio).unwrap().clone();
    let mut decoder = crate::AudioDecoder::for_track(&track, None).unwrap();
    let (mut samples, mut first) = (Vec::new(), None);
    let mut take = |decoder: &mut crate::AudioDecoder| {
        while let Some(frame) = decoder.receive() {
            first.get_or_insert(frame.time);
            samples.extend_from_slice(&frame.samples);
        }
    };
    while let Some(packet) = demuxer.read().unwrap() {
        if packet.track == track.id {
            decoder.set_audio_end(demuxer.tracks().iter().find(|t| t.id == track.id).and_then(|t| t.audio_end));
            decoder.decode(&packet.data, packet.pts).unwrap();
            take(&mut decoder);
        }
    }
    decoder.flush().unwrap();
    take(&mut decoder);
    (samples, first.unwrap())
}

/// How many samples late mono `decoded` is, within `max` either way, against
/// a sine of `hz` at `amplitude` that plays for `length` samples from 0.
pub(crate) fn sine_shift(decoded: &[f32], rate: u32, (hz, amplitude, length): (f64, f64, i64), max: i64) -> i64 {
    let sine = |i: i64| match (0..length).contains(&i) {
        true => (i as f64 * hz / rate as f64 * TAU).sin() * amplitude,
        false => 0.0,
    };
    let error = |shift: i64| {
        decoded.iter().enumerate().map(|(i, &d)| (d as f64 - sine(i as i64 - shift)).powi(2)).sum::<f64>()
    };
    (-max..=max).min_by(|&a, &b| error(a).total_cmp(&error(b))).unwrap()
}
