//! Noise suppression for speech, with RNNoise, on 48 kHz audio.

use std::collections::VecDeque;

use nnnoiseless::DenoiseState;

const FRAME: usize = DenoiseState::FRAME_SIZE;

/// Takes the noise out of interleaved 16-bit audio, channel by channel.
/// Gives back as many samples as it gets, [`LATENCY`] frames late.
pub(crate) struct Denoiser {
    states: Vec<Box<DenoiseState<'static>>>,
    channels: usize,
    /// Input still short of a whole frame, at 16-bit scale.
    pending: Vec<f32>,
    ready: VecDeque<f32>,
    input: Vec<f32>,
    output: Vec<f32>,
}

/// Frames the output runs behind the input: the frame held back, and
/// RNNoise's own delay.
pub(crate) const LATENCY: usize = FRAME + FRAME;

impl Denoiser {
    pub fn new(channels: usize) -> Self {
        let channels = channels.max(1);
        Self {
            states: (0..channels).map(|_| DenoiseState::new()).collect(),
            channels,
            pending: Vec::new(),
            // The frame held back, as silence at the start.
            ready: VecDeque::from(vec![0.0; FRAME * channels]),
            input: vec![0.0; FRAME],
            output: vec![0.0; FRAME],
        }
    }

    /// Replaces `pcm` with the same number of denoised samples.
    pub fn process(&mut self, pcm: &mut [i16]) {
        self.pending.extend(pcm.iter().map(|&s| s as f32));
        self.run();
        for s in pcm.iter_mut() {
            *s = self.ready.pop_front().unwrap_or(0.0).round().clamp(-32768.0, 32767.0) as i16;
        }
    }

    /// The same for samples in -1..1.
    #[cfg_attr(windows, allow(dead_code))]
    pub fn process_f32(&mut self, pcm: &mut [f32]) {
        self.pending.extend(pcm.iter().map(|&s| s * 32768.0));
        self.run();
        for s in pcm.iter_mut() {
            *s = self.ready.pop_front().unwrap_or(0.0) / 32768.0;
        }
    }

    /// Denoises the whole frames pending.
    fn run(&mut self) {
        let block = FRAME * self.channels;
        let whole = self.pending.len() / block * block;
        for start in (0..whole).step_by(block) {
            let frames = &mut self.pending[start..start + block];
            for (c, state) in self.states.iter_mut().enumerate() {
                for (i, s) in self.input.iter_mut().enumerate() {
                    *s = frames[i * self.channels + c];
                }
                state.process_frame(&mut self.output, &self.input);
                for (i, s) in self.output.iter().enumerate() {
                    frames[i * self.channels + c] = s.clamp(-32768.0, 32767.0);
                }
            }
        }
        self.ready.extend(self.pending.drain(..whole));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A voice-like signal: a 150 Hz buzz with harmonics, swelling and
    /// fading like syllables, over steady hiss.
    fn speech_and_hiss(frames: usize, hiss: f32) -> (Vec<f32>, Vec<f32>) {
        let mut state = 1u32;
        let mut voice = Vec::with_capacity(frames);
        let mut noisy = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = i as f32 / 48_000.0;
            let envelope = (std::f32::consts::PI * 3.0 * t).sin().max(0.0).powi(2);
            let v: f32 = (1..8).map(|h| (std::f32::consts::TAU * 150.0 * h as f32 * t).sin() / h as f32).sum::<f32>() * 6000.0 * envelope;
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let n = ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0 * hiss;
            voice.push(v);
            noisy.push(v + n);
        }
        (voice, noisy)
    }

    #[test]
    fn keeps_the_voice_and_lowers_the_hiss() {
        let frames = 48_000 * 4;
        let (voice, noisy) = speech_and_hiss(frames, 1500.0);
        // Stereo, both channels the same, in odd-sized pieces.
        let mut pcm: Vec<i16> = noisy.iter().flat_map(|&s| [s as i16, s as i16]).collect();
        let mut denoiser = Denoiser::new(2);
        for piece in pcm.chunks_mut(2 * 731) {
            denoiser.process(piece);
        }
        let out: Vec<f32> = pcm.iter().step_by(2).map(|&s| s as f32).collect();
        // Line the output up with the voice, LATENCY frames on.
        let error = |delay: usize| -> f32 {
            let n = frames - 4800;
            (0..n).map(|i| (out[i + delay] - voice[i]).powi(2)).sum::<f32>() / n as f32
        };
        let best = (0..2 * LATENCY).min_by(|&a, &b| error(a).total_cmp(&error(b))).unwrap();
        // Its filters shift the phase a little.
        assert!(best.abs_diff(LATENCY) <= 4, "delay {best}");
        // Hiss between syllables: the input's level there, and the output's.
        let quiet = |s: &[f32], from: usize| (s[from..from + 2400].iter().map(|v| v * v).sum::<f32>() / 2400.0).sqrt();
        let gap = 48_000 * 2 / 3 - 1200;
        let (before, after) = (quiet(&noisy, gap), quiet(&out, gap + LATENCY));
        assert!(after < before / 4.0, "hiss {before} -> {after}");
    }
}
