//! Complex QMF banks of SBR: 32-band analysis and 64- or 32-band synthesis, after ETSI ES 201 980
//! V1.2.2 (DRM), 5.6.2.1 and 5.6.2.2.

use std::f64::consts::PI;

use super::Cplx;
use super::tables::QMF_WINDOW;
use crate::aac::filterbank::Fft;

/// Analysis of 32 time samples into 32 complex subband samples per call.
pub(crate) struct Analysis {
    /// Input history, newest sample first.
    x: [f32; 320],
    fft: Fft,
    pre: [Cplx; 64],
    post: [Cplx; 32],
    re: [f32; 64],
    im: [f32; 64],
}

impl Analysis {
    pub fn new() -> Self {
        let pre = std::array::from_fn(|n| {
            let a = PI * n as f64 / 64.0;
            [a.cos() as f32, a.sin() as f32]
        });
        let post = std::array::from_fn(|k| {
            let a = -PI * (k as f64 + 0.5) / 128.0;
            [(2.0 * a.cos()) as f32, (2.0 * a.sin()) as f32]
        });
        Self { x: [0.0; 320], fft: Fft::new(64), pre, post, re: [0.0; 64], im: [0.0; 64] }
    }

    /// `X(k) = 2 sum_n u(n) exp(i pi/64 (k + 1/2)(2n - 1/2))`, as a 64-point inverse DFT of
    /// `u(n) exp(i pi n / 64)` (computed as a conjugated forward transform).
    pub fn run(&mut self, input: &[f32], out: &mut [Cplx; 32]) {
        self.x.copy_within(0..288, 32);
        for (d, &s) in self.x[..32].iter_mut().zip(input[..32].iter().rev()) {
            *d = s;
        }
        for n in 0..64 {
            let mut u = 0.0;
            for j in 0..5 {
                u += self.x[n + 64 * j] * QMF_WINDOW[2 * (n + 64 * j)];
            }
            self.re[n] = u * self.pre[n][0];
            self.im[n] = -u * self.pre[n][1];
        }
        self.fft.run(&mut self.re, &mut self.im);
        for (k, o) in out.iter_mut().enumerate() {
            let (a, b) = (self.re[k], -self.im[k]);
            let [c, s] = self.post[k];
            *o = [a * c - b * s, a * s + b * c];
        }
    }
}

/// Analysis of 64 time samples into 64 complex subband samples per call, the encoder's bank at the
/// SBR rate: `X(k) = sum_n u(n) exp(i pi/128 (k + 1/2)(2n - 1))` over the windowed and folded
/// 640-sample history, with `u(n) = sum_j x(n + 128 j) c(n + 128 j)`. With the 64-band synthesis
/// it reconstructs, and its low 32 bands match the 32-band analysis of the signal at half the rate.
pub(crate) struct Analysis64 {
    /// Input history, newest sample first.
    x: [f32; 640],
    fft: Fft,
    pre: [Cplx; 128],
    post: [Cplx; 64],
    re: [f32; 128],
    im: [f32; 128],
}

impl Analysis64 {
    pub fn new() -> Self {
        let pre = std::array::from_fn(|n| {
            let a = PI * n as f64 / 128.0;
            [a.cos() as f32, a.sin() as f32]
        });
        let post = std::array::from_fn(|k| {
            let a = -PI * (k as f64 + 0.5) / 128.0;
            [a.cos() as f32, a.sin() as f32]
        });
        Self { x: [0.0; 640], fft: Fft::new(128), pre, post, re: [0.0; 128], im: [0.0; 128] }
    }

    pub fn run(&mut self, input: &[f32], out: &mut [Cplx; 64]) {
        self.x.copy_within(0..576, 64);
        for (d, &s) in self.x[..64].iter_mut().zip(input[..64].iter().rev()) {
            *d = s;
        }
        for n in 0..128 {
            let mut u = 0.0;
            for j in 0..5 {
                u += self.x[n + 128 * j] * QMF_WINDOW[n + 128 * j];
            }
            // Conjugated, for an inverse transform through the forward FFT.
            self.re[n] = u * self.pre[n][0];
            self.im[n] = -u * self.pre[n][1];
        }
        self.fft.run(&mut self.re, &mut self.im);
        for (k, o) in out.iter_mut().enumerate() {
            let (a, b) = (self.re[k], -self.im[k]);
            let [c, s] = self.post[k];
            *o = [a * c - b * s, a * s + b * c];
        }
    }
}

/// DCT-IV of 64 values, `out[n] = sum_k x[k] cos(pi/64 (k + 1/2)(n + 1/2))`, through a 32-point FFT.
struct Dct4 {
    fft: Fft,
    /// `exp(-i pi (k + 1/8) / 64)`, used before and after the FFT.
    twiddle: [Cplx; 32],
    re: [f32; 32],
    im: [f32; 32],
}

impl Dct4 {
    fn new() -> Self {
        let twiddle = std::array::from_fn(|k| {
            let a = -PI * (k as f64 + 0.125) / 64.0;
            [a.cos() as f32, a.sin() as f32]
        });
        Self { fft: Fft::new(32), twiddle, re: [0.0; 32], im: [0.0; 32] }
    }

    fn run(&mut self, x: &[f32; 64], out: &mut [f32; 64]) {
        // Even inputs and reversed odd inputs packed into complex values.
        for k in 0..32 {
            let (a, b) = (x[2 * k], x[63 - 2 * k]);
            let [c, s] = self.twiddle[k];
            self.re[k] = a * c - b * s;
            self.im[k] = a * s + b * c;
        }
        self.fft.run(&mut self.re, &mut self.im);
        for p in 0..32 {
            let [c, s] = self.twiddle[p];
            let (r, i) = (self.re[p], self.im[p]);
            out[2 * p] = r * c - i * s;
            out[63 - 2 * p] = -(r * s + i * c);
        }
    }
}

/// Synthesis of `B` complex subband samples (64, or 32 for the downsampled mode) into `B` time
/// samples per call.
pub(crate) struct Synthesis {
    bands: usize,
    /// History `v`, newest first: `20 B` values from `pos` in a buffer twice that long, so that a
    /// new slot rarely needs a copy.
    v: Vec<f32>,
    pos: usize,
    window: Vec<f32>,
    /// The 64-band bank goes through two DCT-IVs.
    dct: Option<Box<Dct4>>,
    /// The 32-band bank goes through a 64-point FFT.
    fft: Fft,
    pre: Vec<Cplx>,
    post: Vec<Cplx>,
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Synthesis {
    pub fn new(bands: usize) -> Self {
        let b = bands as f64;
        let pre = (0..bands)
            .map(|k| {
                let a = -255.0 * PI * (k as f64 + 0.5) / 128.0;
                [(a.cos() / 64.0) as f32, (a.sin() / 64.0) as f32]
            })
            .collect();
        let post = (0..2 * bands)
            .map(|n| {
                let a = PI * n as f64 / (2.0 * b);
                [a.cos() as f32, a.sin() as f32]
            })
            .collect();
        let step = 64 / bands;
        let window = (0..10 * bands).map(|n| QMF_WINDOW[n * step]).collect();
        Self {
            bands,
            v: vec![0.0; 40 * bands],
            pos: 20 * bands,
            window,
            dct: (bands == 64).then(|| Box::new(Dct4::new())),
            fft: Fft::new(2 * bands),
            pre,
            post,
            re: vec![0.0; 2 * bands],
            im: vec![0.0; 2 * bands],
        }
    }

    /// `v(n) = Re{(1/64) sum_k X(k) exp(i pi/(2B) (k + 1/2)(2n - 255 B/64))}` for `n < 2B`, then
    /// the windowed sum over the `v` history. `x` needs `B` entries.
    ///
    /// For `B = 64`, with `X = a + ib`, `C` the DCT-IV of `a` and `S(n) = (-1)^n` times the DCT-IV
    /// of `b` reversed: `v(n) = (S(n) - C(n)) / 64` and `v(127 - n) = (S(n) + C(n)) / 64` for
    /// `n < 64`. For `B = 32` a `2B`-point inverse DFT gives the even output samples of the 64-band
    /// bank fed with the same 32 bands, which keeps the downsampled path close to perfect
    /// reconstruction.
    pub fn run(&mut self, x: &[Cplx], out: &mut [f32]) {
        let b = self.bands;
        let len = 20 * b;
        if self.pos < 2 * b {
            self.v.copy_within(self.pos..self.pos + len - 2 * b, len + 2 * b);
            self.pos = len + 2 * b;
        }
        self.pos -= 2 * b;
        let v = &mut self.v[self.pos..self.pos + len];
        if let Some(d) = &mut self.dct {
            let mut a = [0f32; 64];
            let mut br = [0f32; 64];
            for k in 0..64 {
                a[k] = x[k][0];
                br[63 - k] = x[k][1];
            }
            let (mut c, mut s) = ([0f32; 64], [0f32; 64]);
            d.run(&a, &mut c);
            d.run(&br, &mut s);
            for n in 0..64 {
                let sn = if n & 1 == 1 { -s[n] } else { s[n] };
                v[n] = (sn - c[n]) * (1.0 / 64.0);
                v[127 - n] = (sn + c[n]) * (1.0 / 64.0);
            }
        } else {
            for k in 0..b {
                let [xr, xi] = x[k];
                let [c, s] = self.pre[k];
                // Conjugated input for an inverse transform through the forward FFT.
                self.re[k] = xr * c - xi * s;
                self.im[k] = -(xr * s + xi * c);
            }
            self.re[b..].fill(0.0);
            self.im[b..].fill(0.0);
            self.fft.run(&mut self.re, &mut self.im);
            for n in 0..2 * b {
                let (a, bi) = (self.re[n], -self.im[n]);
                let [c, s] = self.post[n];
                v[n] = a * c - bi * s;
            }
        }
        for (k, o) in out[..b].iter_mut().enumerate() {
            let mut acc = 0.0;
            for j in 0..5 {
                acc += v[4 * b * j + k] * self.window[2 * b * j + k];
                acc += v[4 * b * j + 3 * b + k] * self.window[2 * b * j + b + k];
            }
            *o = acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct_analysis(x: &[f32; 320]) -> Vec<(f64, f64)> {
        let u: Vec<f64> = (0..64)
            .map(|n| (0..5).map(|j| x[n + 64 * j] as f64 * QMF_WINDOW[2 * (n + 64 * j)] as f64).sum())
            .collect();
        (0..32)
            .map(|k| {
                let mut s = (0.0, 0.0);
                for (n, &un) in u.iter().enumerate() {
                    let a = PI / 64.0 * (k as f64 + 0.5) * (2.0 * n as f64 - 0.5);
                    s.0 += 2.0 * un * a.cos();
                    s.1 += 2.0 * un * a.sin();
                }
                s
            })
            .collect()
    }

    #[test]
    fn analysis_matches_direct_formula() {
        let mut a = Analysis::new();
        let mut seed = 7u32;
        let mut out = [[0.0; 2]; 32];
        for _ in 0..12 {
            let input: Vec<f32> = (0..32)
                .map(|_| {
                    seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
                })
                .collect();
            a.run(&input, &mut out);
            let want = direct_analysis(&a.x);
            for (o, w) in out.iter().zip(&want) {
                assert!((o[0] as f64 - w.0).abs() < 1e-4 && (o[1] as f64 - w.1).abs() < 1e-4);
            }
        }
    }

    /// The 32-band analysis followed by the 64-band synthesis upsamples by two: a slow sine must
    /// come back with the same amplitude, delayed.
    #[test]
    fn analysis_and_synthesis_reconstruct() {
        for bands in [64, 32] {
            let mut a = Analysis::new();
            let mut s = Synthesis::new(bands);
            let ratio = bands / 32;
            let f = 0.2;
            let mut out = vec![0.0f32; 64 * 40 * ratio / 2];
            let mut sub = [[0.0; 2]; 32];
            let mut x = vec![[0.0f32; 2]; bands];
            for slot in 0..40 {
                let input: Vec<f32> = (0..32).map(|n| ((slot * 32 + n) as f32 * f).sin()).collect();
                a.run(&input, &mut sub);
                x[..32].copy_from_slice(&sub);
                s.run(&x, &mut out[slot * bands..]);
            }
            // After the bank delay the output follows the input at the output rate.
            let tail = &out[out.len() - 200..];
            let peak = tail.iter().fold(0f32, |m, &v| m.max(v.abs()));
            assert!((peak - 1.0).abs() < 0.01, "bands {bands}: peak {peak}");
            // Find the delay and check the shape.
            let n0 = out.len() - 200;
            let best = (0..800)
                .map(|d| {
                    let err: f32 = (0..200)
                        .map(|i| {
                            let t = (n0 + i) as f32 - d as f32;
                            (out[n0 + i] - (t * f / ratio as f32).sin()).powi(2)
                        })
                        .sum();
                    (err, d)
                })
                .fold((f32::MAX, 0), |a, b| if b.0 < a.0 { b } else { a });
            assert!(best.0 / 200.0 < 1e-4, "bands {bands}: error {} at delay {}", best.0 / 200.0, best.1);
        }
    }
}

#[cfg(test)]
mod synthesis_tests {
    use super::*;

    /// The 32-band analysis and synthesis pair rebuilds white noise.
    #[test]
    fn downsampled_bank_reconstructs_noise() {
        let mut a = Analysis::new();
        let mut s = Synthesis::new(32);
        let mut seed = 1u32;
        let input: Vec<f32> = (0..32 * 120)
            .map(|_| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect();
        let mut out = vec![0f32; input.len()];
        let mut sub = [[0.0; 2]; 32];
        for (i, o) in input.as_chunks::<32>().0.iter().zip(out.as_chunks_mut::<32>().0.iter_mut()) {
            a.run(i, &mut sub);
            s.run(&sub, o);
        }
        let best = (0..640)
            .map(|d| {
                let (mut sig, mut err) = (0f64, 0f64);
                for i in 700..input.len() - 640 {
                    let (o, v) = (out[i + d] as f64, input[i] as f64);
                    sig += v * v;
                    err += (o - v) * (o - v);
                }
                10.0 * (sig / err).log10()
            })
            .fold(f64::MIN, f64::max);
        assert!(best > 50.0, "SNR {best}");
    }

    #[test]
    fn synthesis_matches_direct_formula() {
        for bands in [64usize, 32] {
            let mut s = Synthesis::new(bands);
            let mut v = vec![0f64; 20 * bands];
            let mut seed = 3u32;
            let mut rnd = || {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            };
            let mut worst = 0f64;
            for _ in 0..30 {
                let x: Vec<Cplx> = (0..bands).map(|_| [rnd(), rnd()]).collect();
                let mut out = vec![0f32; bands];
                s.run(&x, &mut out);
                let b = bands as f64;
                v.copy_within(0..18 * bands, 2 * bands);
                for (n, vn) in v.iter_mut().enumerate().take(2 * bands) {
                    let mut acc = 0.0;
                    for (k, xk) in x.iter().enumerate() {
                        let a = PI / (2.0 * b) * (k as f64 + 0.5) * (2.0 * n as f64 - 255.0 * b / 64.0);
                        acc += (xk[0] as f64 * a.cos() - xk[1] as f64 * a.sin()) / 64.0;
                    }
                    *vn = acc;
                }
                let step = 64 / bands;
                for k in 0..bands {
                    let mut acc = 0.0;
                    for j in 0..5 {
                        acc += v[4 * bands * j + k] * QMF_WINDOW[(2 * bands * j + k) * step] as f64;
                        acc += v[4 * bands * j + 3 * bands + k] * QMF_WINDOW[(2 * bands * j + bands + k) * step] as f64;
                    }
                    worst = worst.max((acc - out[k] as f64).abs());
                }
            }
            assert!(worst < 1e-5, "bands {bands}: worst {worst:e}");
        }
    }

    fn noise(len: usize) -> Vec<f32> {
        let mut seed = 1u32;
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect()
    }

    /// The encoder's 64-band analysis and the 64-band synthesis rebuild white noise, 577 samples late.
    #[test]
    fn analysis64_reconstructs_noise() {
        let input = noise(64 * 150);
        let mut a = Analysis64::new();
        let mut s = Synthesis::new(64);
        let mut out = vec![0f32; input.len()];
        let mut sub = [[0.0; 2]; 64];
        for (i, o) in input.chunks(64).zip(out.chunks_mut(64)) {
            a.run(i, &mut sub);
            s.run(&sub, o);
        }
        let (mut sig, mut err) = (0f64, 0f64);
        for i in 1000..input.len() - 577 {
            let (o, v) = (out[i + 577] as f64, input[i] as f64);
            sig += v * v;
            err += (o - v) * (o - v);
        }
        let snr = 10.0 * (sig / err).log10();
        assert!(snr > 50.0, "SNR {snr}");
    }

    /// Its low 32 bands through the 32-band synthesis are the signal at half the rate: the 32-band
    /// analysis of that gives them back, 9 slots later, at the same level.
    #[test]
    fn analysis64_low_bands_match_half_rate() {
        let input = noise(64 * 200);
        let (mut a64, mut s32, mut a32) = (Analysis64::new(), Synthesis::new(32), Analysis::new());
        let (mut high, mut low) = (Vec::new(), Vec::new());
        for chunk in input.chunks(64) {
            let mut sub = [[0f32; 2]; 64];
            a64.run(chunk, &mut sub);
            let mut core = [0f32; 32];
            s32.run(&sub[..32], &mut core);
            let mut back = [[0f32; 2]; 32];
            a32.run(&core, &mut back);
            high.push(sub);
            low.push(back);
        }
        for k in [0usize, 5, 17, 29] {
            let (mut cross, mut ea, mut eb) = ([0f64; 2], 0f64, 0f64);
            for t in 20..180 {
                let (a, b) = (high[t][k], low[t + 9][k]);
                cross[0] += (a[0] * b[0] + a[1] * b[1]) as f64;
                cross[1] += (a[1] * b[0] - a[0] * b[1]) as f64;
                ea += (a[0] * a[0] + a[1] * a[1]) as f64;
                eb += (b[0] * b[0] + b[1] * b[1]) as f64;
            }
            let similar = cross[0].hypot(cross[1]) / (ea * eb).sqrt();
            assert!(similar > 0.99, "band {k}: {similar}");
            assert!((eb / ea - 1.0).abs() < 0.02, "band {k}: gain {}", eb / ea);
        }
    }
}
