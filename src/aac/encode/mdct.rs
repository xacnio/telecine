//! Forward MDCT: the window, a fold to a DCT-IV, and the DCT-IV through an
//! FFT of a quarter of the window's length.

use std::f64::consts::PI;

use crate::aac::filterbank::Fft;

pub(crate) struct Mdct {
    /// Coefficients out, `m`; samples in, `2m`.
    m: usize,
    fft: Fft,
    twiddle: Vec<(f32, f32)>,
    fold: Vec<f32>,
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Mdct {
    pub fn new(m: usize) -> Self {
        let twiddle = (0..m / 2)
            .map(|k| {
                let a = -PI * (k as f64 + 0.125) / m as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .collect();
        Self { m, fft: Fft::new(m / 2), twiddle, fold: vec![0.0; m], re: vec![0.0; m / 2], im: vec![0.0; m / 2] }
    }

    /// `out[k] = sum_n window[n] x[n] cos(pi/m (n + 1/2 + m/2)(k + 1/2))`
    /// for `2m` samples `x`, the pairing of the decoder's IMDCT.
    pub fn run(&mut self, x: &[f32], window: &[f32], out: &mut [f32]) {
        let m = self.m;
        let h = m / 2;
        let w = |n: usize| x[n] * window[n];
        // The four quarters (a, b, c, d) fold to (-c reversed - d, a - b reversed).
        for n in 0..h {
            self.fold[n] = -w(3 * h - 1 - n) - w(3 * h + n);
            self.fold[h + n] = w(n) - w(m - 1 - n);
        }
        // DCT-IV of the fold.
        for k in 0..h {
            let (a, b) = (self.fold[2 * k], self.fold[m - 1 - 2 * k]);
            let (c, s) = self.twiddle[k];
            self.re[k] = a * c - b * s;
            self.im[k] = a * s + b * c;
        }
        self.fft.run(&mut self.re, &mut self.im);
        for p in 0..h {
            let (c, s) = self.twiddle[p];
            let (r, i) = (self.re[p], self.im[p]);
            out[2 * p] = r * c - i * s;
            out[m - 1 - 2 * p] = -(r * s + i * c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aac::filterbank::{windows, ChannelState, Filterbank};
    use crate::aac::ics::IcsInfo;

    #[test]
    fn matches_the_direct_formula() {
        for m in [128usize, 1024] {
            let x: Vec<f32> = (0..2 * m).map(|n| ((n * 7919 % 1000) as f32 - 500.0) * 3.0).collect();
            let window = vec![1f32; 2 * m];
            let mut out = vec![0f32; m];
            Mdct::new(m).run(&x, &window, &mut out);
            let mut peak = 0f64;
            let mut err = 0f64;
            for (k, &o) in out.iter().enumerate() {
                let r: f64 = (0..2 * m)
                    .map(|n| x[n] as f64 * (PI / m as f64 * (n as f64 + 0.5 + m as f64 / 2.0) * (k as f64 + 0.5)).cos())
                    .sum();
                peak = peak.max(r.abs());
                err = err.max((r - o as f64).abs());
            }
            assert!(err < peak * 1e-5, "m {m}: {err} of {peak}");
        }
    }

    #[test]
    fn the_decoder_rebuilds_the_signal() {
        // Long sine windows: frame k covers samples (k - 1) * 1024 .. (k + 1) * 1024.
        let input: Vec<f32> = (0..8192).map(|n| (n as f32 * 0.013).sin() * 12_000.0).collect();
        let half = &windows().long[0];
        let window: Vec<f32> = half.iter().chain(half.iter().rev()).copied().collect();
        let mut mdct = Mdct::new(1024);
        let mut fb = Filterbank::new();
        let mut state = ChannelState::new();
        let info = IcsInfo { num_groups: 1, group_len: [1, 0, 0, 0, 0, 0, 0, 0], ..IcsInfo::default() };
        let mut padded = vec![0f32; 1024];
        padded.extend_from_slice(&input);
        let mut out = Vec::new();
        for k in 0..7 {
            let mut spec = [0f32; 1024];
            mdct.run(&padded[k * 1024..k * 1024 + 2048], &window, &mut spec);
            for s in &mut spec {
                *s *= super::super::MDCT_SCALE;
            }
            let mut pcm = vec![0f32; 1024];
            fb.synthesize(&info, &spec, &mut state, &mut pcm, 1);
            out.extend(pcm);
        }
        // One frame late.
        for n in 1024..7 * 1024 {
            assert!((out[n] * 32768.0 - input[n - 1024]).abs() < 0.5, "{n}");
        }
    }
}
