//! Sample rate conversion with a windowed sinc filter, between any two rates.
//!
//! Output sample `k` is the input at `k * from / to`, so the output lines up
//! with the input: no delay to take out afterwards.

/// Zero crossings on each side of the filter, at the lower of the two rates.
const ZEROS: usize = 32;
/// Passband as a share of the lower rate's Nyquist frequency.
const ROLLOFF: f64 = 0.94;
/// Kaiser window shape: about 90 dB down in the stopband.
const BETA: f64 = 9.0;
/// Most filter phases kept; ratios that need more interpolate between them.
const MAX_PHASES: u64 = 1024;

pub(crate) struct Resampler {
    from: u32,
    channels: usize,
    up: u64,
    down: u64,
    /// Input samples on each side of the filter.
    half: usize,
    phases: u64,
    /// `phases + 1` rows of `2 * half` weights; row `r` is the filter at
    /// `r / phases` of the way from one input sample to the next.
    table: Vec<f32>,
    /// Interleaved input still needed, `half - 1` zeros ahead of the stream.
    held: Vec<f32>,
    /// Index of `held`'s first frame, counted from the first of those zeros.
    start: u64,
    /// Input and output frames so far.
    taken: u64,
    made: u64,
}

impl Resampler {
    pub fn new(from: u32, to: u32, channels: u16) -> Self {
        let g = gcd(from.max(1) as u64, to.max(1) as u64);
        let (up, down) = (to.max(1) as u64 / g, from.max(1) as u64 / g);
        let ratio = (up as f64 / down as f64).min(1.0);
        let cut = ratio * ROLLOFF;
        let half = (ZEROS as f64 / ratio).ceil() as usize;
        let phases = up.min(MAX_PHASES);
        let mut table = Vec::with_capacity((phases as usize + 1) * 2 * half);
        for row in 0..=phases {
            let frac = row as f64 / phases as f64;
            let at = table.len();
            for j in 0..2 * half {
                let x = frac + half as f64 - 1.0 - j as f64;
                table.push((cut * sinc(cut * x) * kaiser(x / half as f64)) as f32);
            }
            // Unity gain at DC for every phase.
            let sum: f32 = table[at..].iter().sum();
            table[at..].iter_mut().for_each(|w| *w /= sum);
        }
        let channels = channels.max(1) as usize;
        Self {
            from,
            channels,
            up,
            down,
            half,
            phases,
            table,
            held: vec![0.0; (half - 1) * channels],
            start: 0,
            taken: 0,
            made: 0,
        }
    }

    /// Where the next output sits against the next input, in input samples:
    /// zero or less, as outputs wait for the input after them.
    pub fn lead(&self) -> f64 {
        self.made as f64 * self.down as f64 / self.up as f64 - self.taken as f64
    }

    /// The input rate.
    pub fn from(&self) -> u32 {
        self.from
    }

    /// Takes interleaved input and adds what can be made of it to `out`.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.held.extend_from_slice(input);
        self.taken += (input.len() / self.channels) as u64;
        self.run(u64::MAX, out);
    }

    /// The rest of the output, then ready for a new stream.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        let total = (self.taken as u128 * self.up as u128).div_ceil(self.down as u128) as u64;
        self.held.resize(self.held.len() + (self.half + 1) * self.channels, 0.0);
        self.run(total, out);
        self.reset();
    }

    /// Forgets the stream so far.
    pub fn reset(&mut self) {
        self.held.clear();
        self.held.resize((self.half - 1) * self.channels, 0.0);
        (self.start, self.taken, self.made) = (0, 0, 0);
    }

    fn run(&mut self, until: u64, out: &mut Vec<f32>) {
        let (c, taps) = (self.channels, 2 * self.half);
        let frames = self.start + (self.held.len() / c) as u64;
        while self.made < until {
            let position = self.made as u128 * self.down as u128;
            let first = (position / self.up as u128) as u64;
            if first + taps as u64 > frames {
                break;
            }
            // Between two rows of the table.
            let scaled = (position % self.up as u128) as u64 * self.phases;
            let row = (scaled / self.up) as usize;
            let alpha = (scaled % self.up) as f32 / self.up as f32;
            let w0 = &self.table[row * taps..(row + 1) * taps];
            let w1 = &self.table[(row + 1) * taps..(row + 2) * taps];
            let at = (first - self.start) as usize * c;
            let window = &self.held[at..at + taps * c];
            for channel in 0..c {
                let mut sum = 0.0f32;
                for (j, (a, b)) in w0.iter().zip(w1).enumerate() {
                    sum += window[j * c + channel] * (a + alpha * (b - a));
                }
                out.push(sum);
            }
            self.made += 1;
        }
        let next = (self.made as u128 * self.down as u128 / self.up as u128) as u64;
        let drop = next.saturating_sub(self.start).min((self.held.len() / c) as u64);
        self.held.drain(..drop as usize * c);
        self.start += drop;
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        let p = std::f64::consts::PI * x;
        p.sin() / p
    }
}

/// The Kaiser window at `x` from -1 to 1.
fn kaiser(x: f64) -> f64 {
    if x.abs() >= 1.0 {
        return 0.0;
    }
    bessel_i0(BETA * (1.0 - x * x).sqrt()) / bessel_i0(BETA)
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > sum * 1e-12 {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        k += 1.0;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, hz: f64, frames: usize) -> Vec<f32> {
        (0..frames).map(|n| (0.5 * (2.0 * std::f64::consts::PI * hz * n as f64 / rate as f64).sin()) as f32).collect()
    }

    fn convert(from: u32, to: u32, input: &[f32], chunk: usize) -> Vec<f32> {
        let mut r = Resampler::new(from, to, 1);
        let mut out = Vec::new();
        for part in input.chunks(chunk) {
            r.process(part, &mut out);
        }
        r.finish(&mut out);
        out
    }

    #[test]
    fn keeps_a_tone_and_its_timing() {
        for (from, to) in [(44_100, 48_000), (48_000, 44_100), (48_000, 16_000), (22_050, 48_000), (48_000, 47_999)] {
            let input = tone(from, 1000.0, from as usize);
            let out = convert(from, to, &input, 1000);
            assert_eq!(out.len(), (input.len() as u64 * to as u64).div_ceil(from as u64) as usize, "{from} to {to}");
            let ideal = tone(to, 1000.0, out.len());
            // Away from the ends, where the stream starts and stops at once.
            let edge = to as usize / 50;
            let worst = out[edge..out.len() - edge].iter().zip(&ideal[edge..]).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst < 5e-4, "{from} to {to}: off by {worst}");
        }
    }

    #[test]
    fn chunks_do_not_matter() {
        let input = tone(44_100, 440.0, 20_000);
        assert_eq!(convert(44_100, 48_000, &input, 20_000), convert(44_100, 48_000, &input, 37));
    }

    #[test]
    fn leaves_out_what_the_lower_rate_cannot_hold() {
        // 10 kHz is above 16 kHz's Nyquist frequency.
        let out = convert(48_000, 16_000, &tone(48_000, 10_000.0, 48_000), 4800);
        let peak = out[800..out.len() - 800].iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(peak < 5e-4, "{peak}");
    }

    #[test]
    fn interleaved_channels_stay_apart() {
        let (left, right) = (tone(48_000, 500.0, 4800), tone(48_000, 1500.0, 4800));
        let both: Vec<f32> = left.iter().zip(&right).flat_map(|(l, r)| [*l, *r]).collect();
        let mut r = Resampler::new(48_000, 44_100, 2);
        let mut out = Vec::new();
        r.process(&both, &mut out);
        r.finish(&mut out);
        let one = convert(48_000, 44_100, &right, 4800);
        let got: Vec<f32> = out.iter().skip(1).step_by(2).copied().collect();
        assert_eq!(got, one);
    }
}
