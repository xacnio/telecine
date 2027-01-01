//! Playing sound faster or slower at the same pitch, by waveform similarity
//! overlap-add (WSOLA, Verhelst and Roelands, 1993): the output is made of
//! overlapping windowed pieces of the input, taken `speed` times as far
//! apart as they are laid down, each moved a little from its nominal place
//! to where it best continues the piece before it.

/// Length of a piece in milliseconds; the output hop is half of it.
const PIECE_MS: u32 = 30;
/// Furthest a piece moves from its nominal place, in milliseconds.
const TOLERANCE_MS: u32 = 10;
/// The coarse search's step between offsets and between samples compared.
const COARSE: usize = 4;

pub(super) struct Stretch {
    channels: usize,
    speed: f64,
    size: usize,
    hop: usize,
    tolerance: usize,
    /// Hann window of `size`; its two halves add up to one.
    window: Vec<f32>,
    /// Interleaved input still needed, and the same as mono for matching.
    input: Vec<f32>,
    mono: Vec<f32>,
    /// Input frame that `input` starts at.
    start: usize,
    /// Input frames taken, and pieces laid down.
    taken: usize,
    pieces: usize,
    /// Where the last piece started in the input.
    last: usize,
    /// The last piece's second half, windowed, to add to the next one's first.
    tail: Vec<f32>,
    /// Output frames made.
    made: usize,
}

impl Stretch {
    /// For interleaved `channels` at `rate`, played `speed` times as fast.
    pub fn new(rate: u32, channels: u16, speed: f64) -> Self {
        let size = ((rate * PIECE_MS / 1000) as usize).max(16) & !1;
        let hop = size / 2;
        let hann = |i: usize| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / size as f64).cos();
        let window = (0..size).map(|i| hann(i) as f32).collect();
        Self {
            channels: channels.max(1) as usize,
            speed,
            size,
            hop,
            tolerance: (rate * TOLERANCE_MS / 1000) as usize,
            window,
            input: Vec::new(),
            mono: Vec::new(),
            start: 0,
            taken: 0,
            pieces: 0,
            last: 0,
            tail: Vec::new(),
            made: 0,
        }
    }

    /// Where piece `k` would start without moving it.
    fn nominal(&self, k: usize) -> usize {
        (k as f64 * self.hop as f64 * self.speed).round() as usize
    }

    /// Takes interleaved input and adds what can be made of it to `out`.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.take(input);
        self.run(usize::MAX, out);
    }

    /// The rest of the output: as many frames in all as the input's divided
    /// by the speed.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        let total = (self.taken as f64 / self.speed).ceil() as usize;
        let padding = vec![0.0; self.hop * self.channels];
        while self.made < total {
            let before = self.made;
            self.run(total, out);
            if self.made == before {
                // Silence after the end, so the last pieces can be made.
                self.append(&padding);
            }
        }
    }

    fn take(&mut self, input: &[f32]) {
        self.append(input);
        self.taken += input.len() / self.channels;
    }

    fn append(&mut self, input: &[f32]) {
        let c = self.channels;
        self.input.extend_from_slice(&input[..input.len() / c * c]);
        self.mono.extend(input.chunks_exact(c).map(|f| f.iter().sum::<f32>() / c as f32));
    }

    /// Lays down pieces while the input reaches, up to `until` output frames.
    fn run(&mut self, until: usize, out: &mut Vec<f32>) {
        let c = self.channels;
        while self.made < until {
            let k = self.pieces;
            let nominal = self.nominal(k);
            // The next piece's search too, so the output never runs past the
            // input's length divided by the speed.
            let needed = self.nominal(k + 1) + self.tolerance + self.size;
            if self.start + self.mono.len() < needed {
                break;
            }
            let at = if k == 0 { 0 } else { self.best(nominal) };
            let first = (at - self.start) * c;
            let piece = &self.input[first..first + self.size * c];
            let count = self.hop.min(until - self.made);
            if k == 0 {
                // Nothing to overlap: the first half as it is.
                out.extend_from_slice(&piece[..count * c]);
            } else {
                for i in 0..count {
                    let w = self.window[i];
                    for ch in 0..c {
                        out.push(self.tail[i * c + ch] + w * piece[i * c + ch]);
                    }
                }
            }
            self.tail.clear();
            for i in self.hop..self.size {
                let w = self.window[i];
                self.tail.extend(piece[i * c..(i + 1) * c].iter().map(|s| s * w));
            }
            self.made += count;
            self.pieces += 1;
            self.last = at;
            // What the next piece's search and its match need.
            let keep = (self.nominal(k + 1).saturating_sub(self.tolerance)).min(at + self.hop);
            let drop = keep.saturating_sub(self.start).min(self.mono.len());
            self.input.drain(..drop * c);
            self.mono.drain(..drop);
            self.start += drop;
        }
    }

    /// The start near `nominal` whose first half best matches what followed
    /// the last piece in the input.
    fn best(&self, nominal: usize) -> usize {
        let follow = self.last + self.hop - self.start;
        let template = &self.mono[follow..follow + self.hop];
        let low = nominal.saturating_sub(self.tolerance).max(self.start);
        let high = nominal + self.tolerance;
        let score = |at: usize, step: usize| {
            let candidate = &self.mono[at - self.start..at - self.start + self.hop];
            let (mut dot, mut energy) = (0f32, 1e-9f32);
            for (t, x) in template.iter().zip(candidate).step_by(step) {
                dot += t * x;
                energy += x * x;
            }
            dot / energy.sqrt()
        };
        let mut best = (f32::MIN, low);
        for at in (low..=high).step_by(COARSE) {
            let s = score(at, COARSE);
            if s > best.0 {
                best = (s, at);
            }
        }
        let around = best.1;
        let mut best = (f32::MIN, around);
        for at in around.saturating_sub(COARSE - 1).max(low)..=(around + COARSE - 1).min(high) {
            let s = score(at, 1);
            if s > best.0 {
                best = (s, at);
            }
        }
        best.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, hz: f64, frames: usize) -> Vec<f32> {
        (0..frames).map(|n| (0.5 * (std::f64::consts::TAU * hz * n as f64 / rate as f64).sin()) as f32).collect()
    }

    fn stretch(input: &[f32], channels: u16, speed: f64, chunk: usize) -> Vec<f32> {
        let mut s = Stretch::new(48_000, channels, speed);
        let mut out = Vec::new();
        for part in input.chunks(chunk * channels as usize) {
            s.process(part, &mut out);
        }
        s.finish(&mut out);
        out
    }

    /// Frequency by counting rising zero crossings.
    fn frequency(samples: &[f32], rate: u32) -> f64 {
        let crossings = samples.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
        crossings as f64 * rate as f64 / samples.len() as f64
    }

    #[test]
    fn keeps_the_pitch_and_changes_the_length() {
        let input = tone(48_000, 440.0, 96_000);
        for speed in [0.25, 0.5, 0.8, 1.5, 2.0, 4.0] {
            let out = stretch(&input, 1, speed, 1000);
            assert_eq!(out.len(), (96_000.0 / speed).ceil() as usize, "{speed}");
            let middle = &out[out.len() / 10..out.len() * 9 / 10];
            let hz = frequency(middle, 48_000);
            assert!((hz - 440.0).abs() < 4.0, "{speed}: {hz} Hz");
            // Pieces that fit make a steady level: no dips where they meet.
            for block in middle.as_chunks::<480>().0 {
                let rms = (block.iter().map(|s| s * s).sum::<f32>() / 480.0).sqrt();
                assert!((rms - 0.3536).abs() < 0.03, "{speed}: rms {rms}");
            }
        }
    }

    #[test]
    fn chunks_do_not_matter() {
        let input = tone(48_000, 310.0, 30_000);
        assert_eq!(stretch(&input, 1, 1.7, 30_000), stretch(&input, 1, 1.7, 113));
    }

    #[test]
    fn channels_keep_their_own_sound() {
        let (left, right) = (tone(48_000, 300.0, 48_000), tone(48_000, 900.0, 48_000));
        let both: Vec<f32> = left.iter().zip(&right).flat_map(|(l, r)| [*l, *r]).collect();
        let out = stretch(&both, 2, 0.5, 700);
        assert_eq!(out.len(), 2 * 96_000);
        let pick = |ch: usize| out.iter().skip(ch).step_by(2).copied().collect::<Vec<f32>>();
        let (l, r) = (pick(0), pick(1));
        assert!((frequency(&l[9_600..86_400], 48_000) - 300.0).abs() < 4.0);
        assert!((frequency(&r[9_600..86_400], 48_000) - 900.0).abs() < 6.0);
    }

    #[test]
    fn starts_with_the_input_as_it_is() {
        let input = tone(48_000, 250.0, 20_000);
        let out = stretch(&input, 1, 2.0, 20_000);
        assert_eq!(&out[..720], &input[..720]);
    }
}
