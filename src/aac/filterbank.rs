//! Inverse MDCT, windowing and overlap-add.

use std::f64::consts::PI;
use std::sync::OnceLock;

use crate::aac::ics::{EIGHT_SHORT, IcsInfo, LONG_START, LONG_STOP};

/// Output scale: the standard's IMDCT yields 16-bit sample values; samples here are in -1..1.
const OUTPUT_SCALE: f64 = 1.0 / 32768.0;

/// Rising window halves: `[shape][n]`, shape 0 sine, 1 KBD.
pub(crate) struct Windows {
    pub long: [Vec<f32>; 2],
    pub short: [Vec<f32>; 2],
}

pub(crate) fn windows() -> &'static Windows {
    static W: OnceLock<Windows> = OnceLock::new();
    W.get_or_init(|| Windows {
        long: [sine_window(1024), kbd_window(1024, 4.0)],
        short: [sine_window(128), kbd_window(128, 6.0)],
    })
}

/// Rising half of a sine window of total length `2 * half`.
pub(crate) fn sine_window(half: usize) -> Vec<f32> {
    let n = 2.0 * half as f64;
    (0..half).map(|i| (PI / n * (i as f64 + 0.5)).sin() as f32).collect()
}

/// Rising half of a Kaiser-Bessel derived window of total length `2 * half`.
pub(crate) fn kbd_window(half: usize, alpha: f64) -> Vec<f32> {
    let quarter = half as f64 / 2.0;
    let kernel: Vec<f64> = (0..=half)
        .map(|i| {
            let x = (i as f64 - quarter) / quarter;
            bessel_i0(PI * alpha * (1.0 - x * x).max(0.0).sqrt())
        })
        .collect();
    let total: f64 = kernel.iter().sum();
    let mut acc = 0.0;
    kernel[..half]
        .iter()
        .map(|k| {
            acc += k;
            (acc / total).sqrt() as f32
        })
        .collect()
}

/// Zeroth order modified Bessel function of the first kind, by its power series.
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..200 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// Radix-2 complex FFT, forward direction.
pub(crate) struct Fft {
    n: usize,
    bitrev: Vec<u16>,
    twiddle: Vec<(f32, f32)>,
}

impl Fft {
    pub fn new(n: usize) -> Self {
        let bits = n.trailing_zeros();
        let bitrev = (0..n).map(|i| ((i as u32).reverse_bits() >> (32 - bits)) as u16).collect();
        let twiddle = (0..n / 2)
            .map(|k| {
                let a = -2.0 * PI * k as f64 / n as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .collect();
        Self { n, bitrev, twiddle }
    }

    pub fn run(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.n;
        for (i, &j) in self.bitrev.iter().enumerate() {
            let j = j as usize;
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            for start in (0..n).step_by(len) {
                for j in 0..half {
                    let (wr, wi) = self.twiddle[j * step];
                    let (a, b) = (start + j, start + j + half);
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len *= 2;
        }
    }
}

/// IMDCT of `m` coefficients to `2m` samples through a DCT-IV computed with an `m/2`-point FFT.
pub(crate) struct Imdct {
    m: usize,
    fft: Fft,
    /// `exp(-i pi (k + 1/8) / m)`, used before and after the FFT.
    twiddle: Vec<(f32, f32)>,
    scale: f32,
    re: Vec<f32>,
    im: Vec<f32>,
    dct: Vec<f32>,
}

impl Imdct {
    pub fn new(m: usize) -> Self {
        // 2/N with N = 2m, the standard's IMDCT scale.
        Self::scaled(m, OUTPUT_SCALE / m as f64)
    }

    /// With `scale` in place of the AAC output scale.
    pub fn scaled(m: usize, scale: f64) -> Self {
        let twiddle = (0..m / 2)
            .map(|k| {
                let a = -PI * (k as f64 + 0.125) / m as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .collect();
        Self {
            m,
            fft: Fft::new(m / 2),
            twiddle,
            scale: scale as f32,
            re: vec![0.0; m / 2],
            im: vec![0.0; m / 2],
            dct: vec![0.0; m],
        }
    }

    /// `out[n] = scale * sum_k x[k] cos(2pi/N (n + n0)(k + 1/2))`, N = 2m, n0 = (m + 1) / 2.
    pub fn run(&mut self, x: &[f32], out: &mut [f32]) {
        let m = self.m;
        let half = m / 2;
        // DCT-IV: pack even and reversed odd inputs into complex values.
        for k in 0..half {
            let (a, b) = (x[2 * k] * self.scale, x[m - 1 - 2 * k] * self.scale);
            let (c, s) = self.twiddle[k];
            self.re[k] = a * c - b * s;
            self.im[k] = a * s + b * c;
        }
        self.fft.run(&mut self.re, &mut self.im);
        for p in 0..half {
            let (c, s) = self.twiddle[p];
            let (r, i) = (self.re[p], self.im[p]);
            self.dct[2 * p] = r * c - i * s;
            self.dct[m - 1 - 2 * p] = -(r * s + i * c);
        }
        // Unfold the DCT-IV into the 2m IMDCT outputs.
        let q = m / 2;
        for n in 0..q {
            out[n] = self.dct[q + n];
            out[3 * q + n] = -self.dct[n];
        }
        for n in q..3 * q {
            out[n] = -self.dct[3 * q - 1 - n];
        }
    }
}

/// Overlap state of one output channel.
pub(crate) struct ChannelState {
    pub overlap: [f32; 1024],
    pub prev_shape: u8,
}

impl ChannelState {
    pub fn new() -> Self {
        Self { overlap: [0.0; 1024], prev_shape: 0 }
    }
}

pub(crate) struct Filterbank {
    long: Imdct,
    short: Imdct,
    buf: Vec<f32>,
    tmp: Vec<f32>,
}

impl Filterbank {
    pub fn new() -> Self {
        Self { long: Imdct::new(1024), short: Imdct::new(128), buf: vec![0.0; 2048], tmp: vec![0.0; 256] }
    }

    /// Turns one frame of spectrum into 1024 samples, written to `out[n * stride]`.
    pub fn synthesize(&mut self, info: &IcsInfo, spec: &[f32; 1024], st: &mut ChannelState, out: &mut [f32], stride: usize) {
        let w = windows();
        let shape = info.window_shape as usize & 1;
        let prev = st.prev_shape as usize & 1;
        let buf = &mut self.buf[..];
        if info.window_sequence == EIGHT_SHORT {
            buf.fill(0.0);
            let cur = &w.short[shape];
            for k in 0..8 {
                self.short.run(&spec[k * 128..k * 128 + 128], &mut self.tmp);
                let rise = if k == 0 { &w.short[prev] } else { cur };
                let seg = &mut buf[448 + 128 * k..448 + 128 * k + 256];
                for n in 0..128 {
                    seg[n] += self.tmp[n] * rise[n];
                    seg[128 + n] += self.tmp[128 + n] * cur[127 - n];
                }
            }
        } else {
            self.long.run(spec, buf);
            let (first, second) = buf.split_at_mut(1024);
            if info.window_sequence == LONG_STOP {
                let rise = &w.short[prev];
                first[..448].fill(0.0);
                for (v, r) in first[448..576].iter_mut().zip(rise) {
                    *v *= r;
                }
            } else {
                for (v, r) in first.iter_mut().zip(&w.long[prev]) {
                    *v *= r;
                }
            }
            if info.window_sequence == LONG_START {
                let fall = &w.short[shape];
                for (v, r) in second[448..576].iter_mut().zip(fall.iter().rev()) {
                    *v *= r;
                }
                second[576..].fill(0.0);
            } else {
                for (v, r) in second.iter_mut().zip(w.long[shape].iter().rev()) {
                    *v *= r;
                }
            }
        }
        for (n, (o, b)) in st.overlap.iter().zip(&buf[..1024]).enumerate() {
            out[n * stride] = o + b;
        }
        st.overlap.copy_from_slice(&buf[1024..]);
        st.prev_shape = info.window_shape;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct_imdct(x: &[f32]) -> Vec<f64> {
        let m = x.len();
        let n = 2 * m;
        let n0 = (m as f64 + 1.0) / 2.0;
        (0..n)
            .map(|i| {
                let s: f64 = x
                    .iter()
                    .enumerate()
                    .map(|(k, &v)| v as f64 * (2.0 * PI / n as f64 * (i as f64 + n0) * (k as f64 + 0.5)).cos())
                    .sum();
                s * 2.0 / n as f64 * OUTPUT_SCALE
            })
            .collect()
    }

    #[test]
    fn imdct_matches_direct_formula() {
        for m in [128usize, 1024] {
            let x: Vec<f32> = (0..m).map(|k| (((k * 7919) % 1000) as f32 - 500.0) * 3.0).collect();
            let mut out = vec![0.0; 2 * m];
            Imdct::new(m).run(&x, &mut out);
            let reference = direct_imdct(&x);
            let peak = reference.iter().fold(0f64, |a, &b| a.max(b.abs()));
            let err = out.iter().zip(&reference).fold(0f64, |a, (&o, &r)| a.max((o as f64 - r).abs()));
            assert!(err < peak * 1e-5, "m {m}: error {err}, peak {peak}");
        }
    }

    #[test]
    fn windows_satisfy_princen_bradley() {
        let w = windows();
        for half in [&w.long[0], &w.long[1], &w.short[0], &w.short[1]] {
            let n = half.len();
            for i in 0..n {
                let (a, b) = (half[i] as f64, half[n - 1 - i] as f64);
                assert!((a * a + b * b - 1.0).abs() < 1e-6);
            }
            assert!(half.windows(2).all(|p| p[1] >= p[0]));
        }
        assert!((w.long[0][0] as f64 - (PI / 2048.0 * 0.5).sin()).abs() < 1e-9);
        // KBD with alpha 4 starts far lower than the sine window.
        assert!(w.long[1][0] < 1e-3 && w.short[1][0] < 1e-2);
    }

    #[test]
    fn long_frames_reconstruct_through_overlap() {
        // A constant spectrum decoded twice: the steady state output is finite and repeats.
        let mut fb = Filterbank::new();
        let mut st = ChannelState::new();
        let info = IcsInfo { num_groups: 1, group_len: [1, 0, 0, 0, 0, 0, 0, 0], ..IcsInfo::default() };
        let mut spec = [0f32; 1024];
        spec[10] = 1000.0;
        let mut a = vec![0.0; 1024];
        let mut b = vec![0.0; 1024];
        fb.synthesize(&info, &spec, &mut st, &mut a, 1);
        fb.synthesize(&info, &spec, &mut st, &mut b, 1);
        fb.synthesize(&info, &spec, &mut st, &mut a, 1);
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-6));
    }
}
