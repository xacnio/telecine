//! Polyphase synthesis filterbank: 32 subband samples in, 32 PCM samples out.

use super::tables::Tables;

/// Per-channel synthesis state: the last 16 matrixed vectors.
#[derive(Clone)]
pub(crate) struct Synth {
    v: [[f32; 64]; 16],
    /// Slot holding the newest vector; older ones follow cyclically.
    pos: usize,
}

impl Synth {
    pub(crate) fn new() -> Self {
        Self { v: [[0.0; 64]; 16], pos: 0 }
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new();
    }

    /// Runs one step and writes 32 samples to `out[0]`, `out[stride]`, ...
    pub(crate) fn process(&mut self, t: &Tables, input: &[f32; 32], out: &mut [f32], stride: usize) {
        // V[i] = sum_k cos((16 + i)(2k + 1) pi / 64) S[k] follows from the
        // DCT-II C[m] = sum_k cos(m (2k + 1) pi / 64) S[k] through
        // C[32] = 0, C[64 - m] = -C[m] and C[64 + m] = -C[m].
        let mut c = *input;
        let mut scratch = [0f32; 32];
        dct_ii(&mut c, &mut scratch, &t.dct_factors);

        self.pos = (self.pos + 15) & 15;
        let v = &mut self.v[self.pos];
        v[..16].copy_from_slice(&c[16..32]);
        v[16] = 0.0;
        for i in 17..=48 {
            v[i] = -c[48 - i];
        }
        for i in 49..64 {
            v[i] = -c[i - 48];
        }

        // S[j] = sum_i U[j + 32 i] D[j + 32 i], where U interleaves the
        // first and last halves of successively older V vectors.
        let d = &t.synth_window;
        let mut acc = [0f32; 32];
        for m in 0..8 {
            let a = &self.v[(self.pos + 2 * m) & 15];
            let b = &self.v[(self.pos + 2 * m + 1) & 15];
            let da = &d[64 * m..64 * m + 32];
            let db = &d[64 * m + 32..64 * m + 64];
            for j in 0..32 {
                acc[j] += a[j] * da[j] + b[32 + j] * db[j];
            }
        }
        for (j, s) in acc.iter().enumerate() {
            if let Some(o) = out.get_mut(j * stride) {
                *o = *s;
            }
        }
    }
}

/// In-place DCT-II, X[m] = sum_k x[k] cos(pi m (2k + 1) / (2n)), for n a
/// power of two up to 32. Splits into a DCT-II of the sums and a DCT-IV of
/// the differences; the DCT-IV is done as a scaled DCT-II whose neighbouring
/// outputs are added.
pub(crate) fn dct_ii(x: &mut [f32], scratch: &mut [f32], factors: &[f32; 31]) {
    let n = x.len();
    if n == 1 {
        return;
    }
    let h = n / 2;
    let f = &factors[32 - n..32 - n + h];
    {
        let (a, b) = scratch[..n].split_at_mut(h);
        for k in 0..h {
            let lo = x[k];
            let hi = x[n - 1 - k];
            a[k] = lo + hi;
            b[k] = (lo - hi) * f[k];
        }
        let (xa, xb) = x.split_at_mut(h);
        dct_ii(a, xa, factors);
        dct_ii(b, xb, factors);
    }
    for r in 0..h {
        x[2 * r] = scratch[r];
        let next = if r + 1 < h { scratch[h + r + 1] } else { 0.0 };
        x[2 * r + 1] = scratch[h + r] + next;
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)] // index loops mirror the formulas
mod tests {
    use super::super::tables::tables;
    use super::*;
    use std::f64::consts::PI;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    #[test]
    fn dct_matches_direct_formula() {
        let t = tables();
        let mut rng = Lcg(1);
        let x: Vec<f32> = (0..32).map(|_| rng.next() as f32).collect();
        let mut y = [0f32; 32];
        y.copy_from_slice(&x);
        let mut s = [0f32; 32];
        dct_ii(&mut y, &mut s, &t.dct_factors);
        for m in 0..32 {
            let r: f64 = (0..32).map(|k| x[k] as f64 * (PI * (m * (2 * k + 1)) as f64 / 64.0).cos()).sum();
            assert!((r - y[m] as f64).abs() < 1e-5, "m={m}: {r} vs {}", y[m]);
        }
    }

    /// The standard's synthesis procedure written out literally.
    struct Direct {
        v: Vec<f64>,
    }
    impl Direct {
        fn step(&mut self, s: &[f64; 32], d: &[f32; 512]) -> [f64; 32] {
            for i in (64..1024).rev() {
                self.v[i] = self.v[i - 64];
            }
            for i in 0..64 {
                self.v[i] = (0..32).map(|k| ((16 + i) as f64 * (2 * k + 1) as f64 * PI / 64.0).cos() * s[k]).sum();
            }
            let mut u = [0f64; 512];
            for i in 0..8 {
                for j in 0..32 {
                    u[i * 64 + j] = self.v[i * 128 + j];
                    u[i * 64 + 32 + j] = self.v[i * 128 + 96 + j];
                }
            }
            let w: Vec<f64> = (0..512).map(|i| u[i] * d[i] as f64).collect();
            let mut out = [0f64; 32];
            for j in 0..32 {
                out[j] = (0..16).map(|i| w[j + 32 * i]).sum();
            }
            out
        }
    }

    #[test]
    fn synthesis_matches_direct_formula() {
        let t = tables();
        let mut rng = Lcg(7);
        let mut fast = Synth::new();
        let mut direct = Direct { v: vec![0.0; 1024] };
        let mut max_err = 0f64;
        for _ in 0..40 {
            let s64: [f64; 32] = std::array::from_fn(|_| rng.next() * 0.5);
            let s32: [f32; 32] = std::array::from_fn(|i| s64[i] as f32);
            let mut out = [0f32; 32];
            fast.process(t, &s32, &mut out, 1);
            let r = direct.step(&s64, &t.synth_window);
            for j in 0..32 {
                max_err = max_err.max((out[j] as f64 - r[j]).abs());
            }
        }
        assert!(max_err < 2e-6, "max error {max_err}");
    }
}
