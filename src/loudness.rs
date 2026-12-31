//! Loudness as EBU R128 and ITU-R BS.1770 measure it, and a peak limiter
//! for raising quiet audio to a target without clipping.

use std::collections::VecDeque;

/// Measures integrated loudness (LUFS) and the sample peak of audio.
///
/// ```
/// let mut meter = telecine::LoudnessMeter::new(48_000, 2);
/// let tone: Vec<f32> = (0..96_000 * 2)
///     .map(|i| 0.0708 * (std::f32::consts::TAU * 1000.0 * (i / 2) as f32 / 48_000.0).sin())
///     .collect();
/// meter.push(&tone);
/// let lufs = meter.integrated().unwrap();
/// assert!((lufs + 23.0).abs() < 0.1);
/// ```
#[derive(Clone, Debug)]
pub struct LoudnessMeter {
    channels: usize,
    /// Samples a 100 ms piece has, per channel.
    piece_len: usize,
    filters: Vec<[Biquad; 2]>,
    /// The piece being summed, per channel.
    sums: Vec<f64>,
    filled: usize,
    /// Mean squares of the last three whole pieces, summed over channels.
    recent: VecDeque<f64>,
    /// Mean square of each 400 ms block, overlapping by 300 ms.
    blocks: Vec<f64>,
    peak: f32,
}

impl LoudnessMeter {
    /// A meter for interleaved audio of `channels` at `sample_rate`. Every
    /// channel counts the same, as front left, right and centre do.
    pub fn new(sample_rate: u32, channels: u32) -> Self {
        let channels = channels.max(1) as usize;
        let rate = sample_rate.max(1) as f64;
        Self {
            channels,
            piece_len: (sample_rate as usize / 10).max(1),
            filters: vec![k_weighting(rate); channels],
            sums: vec![0.0; channels],
            filled: 0,
            recent: VecDeque::with_capacity(4),
            blocks: Vec::new(),
            peak: 0.0,
        }
    }

    /// Adds interleaved samples, full scale at ±1.
    pub fn push(&mut self, samples: &[f32]) {
        for frame in samples.chunks_exact(self.channels) {
            for ((sample, filters), sum) in frame.iter().zip(&mut self.filters).zip(&mut self.sums) {
                self.peak = self.peak.max(sample.abs());
                let [shelf, high_pass] = filters;
                let y = high_pass.run(shelf.run(*sample as f64));
                *sum += y * y;
            }
            self.filled += 1;
            if self.filled == self.piece_len {
                let piece = self.sums.iter().sum::<f64>() / self.piece_len as f64;
                self.sums.fill(0.0);
                self.filled = 0;
                if self.recent.len() == 3 {
                    self.blocks.push((self.recent.iter().sum::<f64>() + piece) / 4.0);
                    self.recent.pop_front();
                }
                self.recent.push_back(piece);
            }
        }
    }

    /// Integrated loudness in LUFS, gated as BS.1770-4 says; `None` for
    /// less than 400 ms or silence.
    pub fn integrated(&self) -> Option<f64> {
        let loudness = |power: f64| -0.691 + 10.0 * power.log10();
        let mean = |gate: f64| {
            let above: Vec<f64> = self.blocks.iter().copied().filter(|&p| p > 0.0 && loudness(p) > gate).collect();
            (!above.is_empty()).then(|| above.iter().sum::<f64>() / above.len() as f64)
        };
        let relative = loudness(mean(-70.0)?) - 10.0;
        mean(relative.max(-70.0)).map(loudness)
    }

    /// The largest sample seen, full scale at 1.
    pub fn peak(&self) -> f32 {
        self.peak
    }
}

#[derive(Clone, Copy, Debug)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}

impl Biquad {
    fn run(&mut self, x: f64) -> f64 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// The two filters of BS.1770's K weighting, for any sample rate.
fn k_weighting(rate: f64) -> [Biquad; 2] {
    use std::f64::consts::PI;
    // A high shelf for the head's effect.
    let (f0, gain, q) = (1681.974450955533, 3.999843853973347, 0.7071752369554196);
    let k = (PI * f0 / rate).tan();
    let vh = 10f64.powf(gain / 20.0);
    let vb = vh.powf(0.4996667741545416);
    let a0 = 1.0 + k / q + k * k;
    let shelf = Biquad {
        b: [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
        a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
        z: [0.0; 2],
    };
    // A high pass.
    let (f0, q) = (38.13547087602444, 0.5003270373238773);
    let k = (PI * f0 / rate).tan();
    let a0 = 1.0 + k / q + k * k;
    let high_pass = Biquad { b: [1.0, -2.0, 1.0], a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0], z: [0.0; 2] };
    [shelf, high_pass]
}

/// Applies a gain and keeps peaks under a ceiling, looking ahead so a peak
/// is turned down before it comes rather than clipped. Output runs behind
/// input by the look-ahead.
pub(crate) struct Limiter {
    channels: usize,
    gain: f32,
    ceiling: f32,
    look: usize,
    release: f32,
    /// Samples waiting for their gain, already scaled by `gain`.
    delayed: VecDeque<f32>,
    /// Frames waiting.
    waiting: usize,
    /// (frame, gain it allows), rising, for the smallest gain ahead.
    lowest: VecDeque<(usize, f32)>,
    /// That smallest gain after release, for the last `look + 1` frames.
    window: VecDeque<f32>,
    window_sum: f64,
    held: f32,
    /// Frames taken in, padding at the end included, and frames let out.
    index: usize,
    emitted: usize,
}

impl Limiter {
    /// `gain` and `ceiling` as factors, for interleaved `channels` at `rate`.
    pub fn new(rate: u32, channels: u32, gain: f32, ceiling: f32) -> Self {
        Self {
            channels: channels.max(1) as usize,
            gain,
            ceiling,
            // 5 ms.
            look: (rate as usize / 200).max(1),
            // Back to full gain over about 100 ms.
            release: (-1.0 / (rate as f32 * 0.1)).exp(),
            delayed: VecDeque::new(),
            waiting: 0,
            lowest: VecDeque::new(),
            window: VecDeque::new(),
            window_sum: 0.0,
            held: 1.0,
            index: 0,
            emitted: 0,
        }
    }

    /// Takes interleaved samples and appends what is ready to `out`.
    pub fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) {
        for frame in samples.chunks_exact(self.channels) {
            let mut peak = 0f32;
            for &s in frame {
                let s = s * self.gain;
                peak = peak.max(s.abs());
                self.delayed.push_back(s);
            }
            self.waiting += 1;
            self.admit(if peak > self.ceiling { self.ceiling / peak } else { 1.0 });
            if self.waiting > self.look {
                self.emit(out);
            }
        }
    }

    /// Lets the last frames out.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        while self.waiting > 0 {
            while self.index <= self.emitted + self.look {
                self.admit(1.0);
            }
            self.emit(out);
        }
    }

    fn admit(&mut self, allowed: f32) {
        while self.lowest.back().is_some_and(|&(_, g)| g >= allowed) {
            self.lowest.pop_back();
        }
        self.lowest.push_back((self.index, allowed));
        self.index += 1;
    }

    /// The oldest waiting frame. Each frame's gain is the mean, over it and
    /// the `look` frames before it, of the smallest gain allowed from that
    /// frame to `look` past it: never more than the frame itself allows.
    fn emit(&mut self, out: &mut Vec<f32>) {
        let frame = self.emitted;
        self.emitted += 1;
        while self.lowest.front().is_some_and(|&(i, _)| i < frame) {
            self.lowest.pop_front();
        }
        let lowest = self.lowest.front().map_or(1.0, |&(_, g)| g);
        self.held = lowest.min(1.0 - (1.0 - self.held) * self.release);
        if self.window.is_empty() {
            self.window.extend(std::iter::repeat_n(self.held, self.look));
            self.window_sum = self.held as f64 * self.look as f64;
        }
        self.window.push_back(self.held);
        self.window_sum += self.held as f64;
        if self.window.len() > self.look + 1 {
            self.window_sum -= self.window.pop_front().unwrap_or(1.0) as f64;
        }
        let gain = (self.window_sum / (self.look + 1) as f64) as f32;
        self.waiting -= 1;
        for _ in 0..self.channels {
            if let Some(s) = self.delayed.pop_front() {
                out.push(s * gain);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(amplitude: f32, hz: f32, seconds: f32, channels: usize) -> Vec<f32> {
        let frames = (48_000.0 * seconds) as usize;
        (0..frames * channels)
            .map(|i| amplitude * (std::f32::consts::TAU * hz * (i / channels) as f32 / 48_000.0).sin())
            .collect()
    }

    #[test]
    fn measures_the_reference_tone() {
        // EBU Tech 3341 case 1: a 1 kHz sine at -23 dBFS on both channels is -23 LUFS.
        let mut meter = LoudnessMeter::new(48_000, 2);
        meter.push(&tone(10f32.powf(-23.0 / 20.0), 1000.0, 20.0, 2));
        assert!((meter.integrated().unwrap() + 23.0).abs() < 0.1, "{:?}", meter.integrated());
        // Case 2: -33 dBFS is -33 LUFS.
        let mut meter = LoudnessMeter::new(48_000, 2);
        meter.push(&tone(10f32.powf(-33.0 / 20.0), 1000.0, 20.0, 2));
        assert!((meter.integrated().unwrap() + 33.0).abs() < 0.1);
    }

    #[test]
    fn gates_out_silence() {
        let mut meter = LoudnessMeter::new(48_000, 2);
        let mut audio = tone(10f32.powf(-23.0 / 20.0), 1000.0, 10.0, 2);
        audio.extend(vec![0.0; 48_000 * 2 * 20]);
        meter.push(&audio);
        assert!((meter.integrated().unwrap() + 23.0).abs() < 0.1);
        assert!(LoudnessMeter::new(48_000, 2).integrated().is_none());
    }

    #[test]
    fn limits_peaks_without_moving_audio() {
        let mut input = tone(0.1, 440.0, 1.0, 2);
        // A loud burst in the middle.
        for s in &mut input[48_000..48_000 + 2_000] {
            *s *= 9.0;
        }
        let mut limiter = Limiter::new(48_000, 2, 4.0, 0.8);
        let mut out = Vec::new();
        for chunk in input.chunks(1000) {
            limiter.push(chunk, &mut out);
        }
        limiter.finish(&mut out);
        assert_eq!(out.len(), input.len());
        let peak = out.iter().fold(0f32, |m, s| m.max(s.abs()));
        assert!(peak <= 0.8 + 1e-4, "peak {peak}");
        // Away from the burst the gain is the full 4x, in the same place.
        for i in (0..20_000).step_by(997) {
            assert!((out[i] - input[i] * 4.0).abs() < 1e-4, "{i}: {} {}", out[i], input[i] * 4.0);
        }
    }
}
