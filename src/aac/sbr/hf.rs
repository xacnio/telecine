//! Envelope decoding, high frequency generation and adjustment, after ETSI ES 201 980 V1.2.2
//! (DRM), 5.6.2.5 to 5.6.2.7.

use super::freq::FreqTables;
use super::syntax::{ChannelFrame, FrameData, Header, MAX_ENV};
use super::tables::{H_SMOOTH, LIMITER_GAINS, NOISE_TABLE};
use super::{Cplx, HF_ADJ, SbrChannel};

/// Added to energy estimates so that silence gives finite gains.
const EPS: f32 = 1.0;
/// Added to the limiter band sums.
const EPS0: f32 = 1e-12;
/// Largest gain boost, in the energy domain (+4 dB).
const MAX_BOOST: f32 = 2.511_886_4;
/// Largest limiter gain, in the energy domain.
const MAX_GAIN: f32 = 1e10;

/// Per channel state carried between frames.
pub(super) struct State {
    /// Last envelope per QMF band from `kx`, as quantized levels.
    prev_env: [i32; 64],
    prev_noise: [i32; 5],
    prev_invf: [u8; 5],
    prev_bw: [f32; 5],
    /// The previous frame's transient envelope was one past its last.
    prev_transient_end: bool,
    /// Sinusoids present in the previous frame's last envelope.
    prev_harmonic: [bool; 64],
    /// Gains and noise levels of the last four slots, newest first.
    gain_hist: [[f32; 64]; 4],
    noise_hist: [[f32; 64]; 4],
    fill_hist: bool,
    noise_index: usize,
    sine_index: usize,
}

impl State {
    pub fn new() -> Self {
        Self {
            prev_env: [0; 64],
            prev_noise: [0; 5],
            prev_invf: [0; 5],
            prev_bw: [0.0; 5],
            prev_transient_end: false,
            prev_harmonic: [false; 64],
            gain_hist: [[0.0; 64]; 4],
            noise_hist: [[0.0; 64]; 4],
            fill_hist: true,
            noise_index: 0,
            sine_index: 0,
        }
    }

    /// Undoes the delta coding of envelopes and noise floors. `delta` is 2 for the balance
    /// channel of a coupled pair.
    fn decode_levels(&mut self, f: &ChannelFrame, ft: &FreqTables, delta: i32) -> Levels {
        let mut lv = Levels { env: [[0; 64]; MAX_ENV], noise: [[0; 5]; 2] };
        let kx = ft.kx;
        for l in 0..f.num_env {
            let table = if f.freq_res[l] { &ft.high } else { &ft.low };
            let row = &mut lv.env[l];
            for k in 0..table.len() - 1 {
                let v = delta * f.env[l][k];
                row[k] = if f.df_env[l] {
                    self.prev_env[table[k] - kx] + v
                } else if k == 0 {
                    v
                } else {
                    row[k - 1] + v
                };
            }
            for k in 0..table.len() - 1 {
                self.prev_env[table[k] - kx..table[k + 1] - kx].fill(row[k]);
            }
        }
        let n_q = ft.noise.len() - 1;
        for q in 0..f.num_noise {
            let row = &mut lv.noise[q];
            for k in 0..n_q {
                let v = delta * f.noise[q][k];
                row[k] = if f.df_noise[q] {
                    self.prev_noise[k] + v
                } else if k == 0 {
                    v
                } else {
                    row[k - 1] + v
                };
            }
            self.prev_noise = *row;
        }
        lv
    }

    /// Chirp factors per noise band from the inverse filtering levels.
    fn chirp(&mut self, invf: &[u8]) -> [f32; 5] {
        let mut bw = [0f32; 5];
        for (i, &mode) in invf.iter().enumerate() {
            let target = match (mode, self.prev_invf[i]) {
                (0, 1) => 0.6,
                (0, _) => 0.0,
                (1, 0) => 0.6,
                (1, _) => 0.75,
                (2, _) => 0.9,
                _ => 0.98,
            };
            let prev = self.prev_bw[i];
            let mut b = if target < prev { 0.75 * target + 0.25 * prev } else { 0.90625 * target + 0.09375 * prev };
            if b < 0.015625 {
                b = 0.0;
            }
            bw[i] = b;
            self.prev_bw[i] = b;
            self.prev_invf[i] = mode;
        }
        bw
    }
}

struct Levels {
    env: [[i32; 64]; MAX_ENV],
    noise: [[i32; 5]; 2],
}

/// Dequantized envelope energies and noise floor ratios, per band of the channel's tables.
struct Dequant {
    env: [[f32; 64]; MAX_ENV],
    noise: [[f32; 5]; 2],
}

fn pow2(x: f32) -> f32 {
    x.clamp(-60.0, 70.0).exp2()
}

fn dequantize(lv: &[Levels; 2], f: &[ChannelFrame; 2], ft: &FreqTables, coupled: bool) -> [Dequant; 2] {
    let n_q = ft.noise.len() - 1;
    let mut out = [(); 2].map(|_| Dequant { env: [[0.0; 64]; MAX_ENV], noise: [[0.0; 5]; 2] });
    let f0 = &f[0];
    let bands = |l: usize| if f0.freq_res[l] { ft.high.len() - 1 } else { ft.low.len() - 1 };
    if coupled {
        let a = if f0.amp_res { 1.0 } else { 2.0 };
        let pan = if f0.amp_res { 12.0 } else { 24.0 };
        let [d0, d1] = &mut out;
        for l in 0..f0.num_env {
            for k in 0..bands(l) {
                let (e0, e1) = (lv[0].env[l][k] as f32, lv[1].env[l][k] as f32);
                let total = 64.0 * pow2(e0 / a + 1.0);
                d0.env[l][k] = total / (1.0 + pow2((pan - e1) / a));
                d1.env[l][k] = total / (1.0 + pow2((e1 - pan) / a));
            }
        }
        for q in 0..f0.num_noise {
            for k in 0..n_q {
                let (q0, q1) = (lv[0].noise[q][k] as f32, lv[1].noise[q][k] as f32);
                let total = pow2(7.0 - q0);
                d0.noise[q][k] = total / (1.0 + pow2(12.0 - q1));
                d1.noise[q][k] = total / (1.0 + pow2(q1 - 12.0));
            }
        }
    } else {
        for c in 0..2 {
            let fc = &f[c];
            let a = if fc.amp_res { 1.0 } else { 2.0 };
            for l in 0..fc.num_env {
                let n = if fc.freq_res[l] { ft.high.len() - 1 } else { ft.low.len() - 1 };
                for k in 0..n {
                    out[c].env[l][k] = 64.0 * pow2(lv[c].env[l][k] as f32 / a);
                }
            }
            for q in 0..fc.num_noise {
                for k in 0..n_q {
                    out[c].noise[q][k] = pow2(6.0 - lv[c].noise[q][k] as f32);
                }
            }
        }
    }
    out
}

/// Decodes one frame of SBR data and writes the adjusted high band of each channel to its `y`.
pub(super) fn process_element(ch: &mut [SbrChannel], d: &FrameData, ft: &FreqTables, h: &Header, reset: bool) {
    // A reset restarts the gain and noise smoothing and the noise index (DRM 5.6.2.7.5); the
    // rest of the state carries over.
    if reset {
        for c in ch.iter_mut() {
            c.hf.fill_hist = true;
            c.hf.noise_index = 0;
        }
    }
    let mut lv = [(); 2].map(|_| Levels { env: [[0; 64]; MAX_ENV], noise: [[0; 5]; 2] });
    for (i, c) in ch.iter_mut().enumerate() {
        let delta = if d.coupling && i == 1 { 2 } else { 1 };
        lv[i] = c.hf.decode_levels(&d.ch[i], ft, delta);
    }
    let dq = dequantize(&lv, &d.ch, ft, d.coupling);
    for (i, c) in ch.iter_mut().enumerate() {
        generate(c, &d.ch[i], ft);
        adjust(c, &d.ch[i], ft, h, &dq[i]);
    }
}

#[inline]
fn mul(a: Cplx, b: Cplx) -> Cplx {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// Linear prediction coefficients of one low band from its covariance over the whole buffer.
fn predict(x: &[[Cplx; 32]], p: usize) -> (Cplx, Cplx) {
    // phi(i, j) = sum_n x(n - i + 2) conj(x(n - j + 2)), n = 0..38
    let mut r01 = [0f64; 2];
    let mut r02 = [0f64; 2];
    let mut r12 = [0f64; 2];
    let (mut r11, mut r22) = (0f64, 0f64);
    for n in 0..38 {
        let [a, ai] = x[n + 2][p].map(f64::from);
        let [b, bi] = x[n + 1][p].map(f64::from);
        let [c, ci] = x[n][p].map(f64::from);
        r01[0] += a * b + ai * bi;
        r01[1] += ai * b - a * bi;
        r02[0] += a * c + ai * ci;
        r02[1] += ai * c - a * ci;
        r12[0] += b * c + bi * ci;
        r12[1] += bi * c - b * ci;
        r11 += b * b + bi * bi;
        r22 += c * c + ci * ci;
    }
    let det = r22 * r11 - (r12[0] * r12[0] + r12[1] * r12[1]) / (1.0 + 1e-6);
    let mut a1 = [0f64; 2];
    if det != 0.0 {
        // (phi01 phi12 - phi02 phi11) / det
        a1[0] = (r01[0] * r12[0] - r01[1] * r12[1] - r02[0] * r11) / det;
        a1[1] = (r01[0] * r12[1] + r01[1] * r12[0] - r02[1] * r11) / det;
    }
    let mut a0 = [0f64; 2];
    if r11 != 0.0 {
        // -(phi01 + a1 conj(phi12)) / phi11
        a0[0] = -(r01[0] + a1[0] * r12[0] + a1[1] * r12[1]) / r11;
        a0[1] = -(r01[1] + a1[1] * r12[0] - a1[0] * r12[1]) / r11;
    }
    let mag = |v: [f64; 2]| v[0] * v[0] + v[1] * v[1];
    if mag(a0) >= 16.0 || mag(a1) >= 16.0 {
        return ([0.0; 2], [0.0; 2]);
    }
    (a0.map(|v| v as f32), a1.map(|v| v as f32))
}

fn noise_band(ft: &FreqTables, k: usize) -> usize {
    let n = ft.noise.len() - 1;
    (0..n).find(|&g| k < ft.noise[g + 1]).unwrap_or(n - 1)
}

/// Copies the low band up through the patches, with the chirped prediction as inverse filter.
fn generate(c: &mut SbrChannel, f: &ChannelFrame, ft: &FreqTables) {
    let bw = c.hf.chirp(&f.invf[..ft.noise.len() - 1]);
    let (start, end) = (2 * f.t_e[0] + HF_ADJ, 2 * f.t_e[f.num_env] + HF_ADJ);
    let mut coef: [Option<(Cplx, Cplx)>; 32] = [None; 32];
    let mut k = ft.kx;
    for &(src, count) in &ft.patches {
        for p in src..src + count {
            let b = bw[noise_band(ft, k)];
            let (a0, a1) = *coef[p].get_or_insert_with(|| predict(&c.x_low[..], p));
            let a0 = [a0[0] * b, a0[1] * b];
            let a1 = [a1[0] * b * b, a1[1] * b * b];
            for i in start..end {
                let x0 = c.x_low[i][p];
                let x1 = mul(a0, c.x_low[i - 1][p]);
                let x2 = mul(a1, c.x_low[i - 2][p]);
                c.y[i][k] = [x0[0] + x1[0] + x2[0], x0[1] + x1[1] + x2[1]];
            }
            k += 1;
        }
    }
    for row in &mut c.y[start..end] {
        row[k..].fill([0.0; 2]);
    }
}

/// Scales the generated high band to the transmitted envelopes and adds noise and sinusoids.
fn adjust(c: &mut SbrChannel, f: &ChannelFrame, ft: &FreqTables, h: &Header, dq: &Dequant) {
    let (kx, m_len) = (ft.kx, ft.m);
    let st = &mut c.hf;
    let le = f.num_env;
    let la = f.l_a;
    let la_prev = if st.prev_transient_end { 0 } else { -1 };

    // Sinusoid positions: the middle QMF band of each flagged high resolution band.
    let mut s_index = [[false; 64]; MAX_ENV];
    for i in 0..ft.high.len() - 1 {
        if f.add_harmonic[i] {
            let m = (ft.high[i] + ft.high[i + 1]) / 2 - kx;
            for (l, row) in s_index[..le].iter_mut().enumerate() {
                if l as i32 >= la || st.prev_harmonic[m] {
                    row[m] = true;
                }
            }
        }
    }

    let lim_gain = LIMITER_GAINS[h.limiter_gains as usize];
    let lim_gain = lim_gain * lim_gain;
    let n_q = ft.noise.len() - 1;
    let mut e_orig = [0f32; 64];
    let mut q_orig = [0f32; 64];
    let mut s_band = [false; 64];
    let mut e_curr = [0f32; 64];
    let mut g = [0f32; 64];
    let mut qm = [0f32; 64];
    let mut sm = [0f32; 64];
    for l in 0..le {
        let table = if f.freq_res[l] { &ft.high } else { &ft.low };
        let (start, end) = (2 * f.t_e[l] + HF_ADJ, 2 * f.t_e[l + 1] + HF_ADJ);
        let q_env = usize::from(f.num_noise == 2 && f.t_e[l] >= f.t_q[1]);
        let transient = l as i32 == la || l as i32 == la_prev;
        let s_row = &s_index[l];

        for b in 0..table.len() - 1 {
            let (lo, hi) = (table[b] - kx, table[b + 1] - kx);
            let any = s_row[lo..hi].iter().any(|&s| s);
            e_orig[lo..hi].fill(dq.env[l][b]);
            s_band[lo..hi].fill(any);
        }
        for b in 0..n_q {
            q_orig[ft.noise[b] - kx..ft.noise[b + 1] - kx].fill(dq.noise[q_env][b]);
        }
        let slots = (end - start) as f32;
        if h.interpol_freq {
            for (m, e) in e_curr[..m_len].iter_mut().enumerate() {
                let k = m + kx;
                let sum: f32 = c.y[start..end].iter().map(|r| r[k][0] * r[k][0] + r[k][1] * r[k][1]).sum();
                *e = sum / slots;
            }
        } else {
            for b in 0..table.len() - 1 {
                let (lo, hi) = (table[b], table[b + 1]);
                let mut sum = 0f32;
                for r in &c.y[start..end] {
                    sum += r[lo..hi].iter().map(|v| v[0] * v[0] + v[1] * v[1]).sum::<f32>();
                }
                e_curr[lo - kx..hi - kx].fill(sum / (slots * (hi - lo) as f32));
            }
        }

        // Gains in the energy domain.
        for m in 0..m_len {
            let (eo, qo, ec) = (e_orig[m], q_orig[m], e_curr[m]);
            qm[m] = eo * qo / (1.0 + qo);
            sm[m] = if s_row[m] { eo / (1.0 + qo) } else { 0.0 };
            g[m] = if !s_band[m] {
                let noise = if transient { 0.0 } else { qo };
                eo / ((EPS + ec) * (1.0 + noise))
            } else {
                eo / (EPS + ec) * qo / (1.0 + qo)
            };
        }
        for w in ft.limiter.windows(2) {
            let (lo, hi) = (w[0] - kx, w[1] - kx);
            let sum_eo: f32 = e_orig[lo..hi].iter().sum();
            let sum_ec: f32 = e_curr[lo..hi].iter().sum();
            let g_max = (lim_gain * (EPS0 + sum_eo) / (EPS0 + sum_ec)).min(MAX_GAIN);
            let mut denom = EPS0;
            for m in lo..hi {
                if g[m] > g_max {
                    qm[m] *= g_max / g[m];
                    g[m] = g_max;
                }
                denom += e_curr[m] * g[m] + sm[m];
                if !s_row[m] && !transient {
                    denom += qm[m];
                }
            }
            let boost = ((EPS0 + sum_eo) / denom).min(MAX_BOOST);
            for m in lo..hi {
                g[m] = (g[m] * boost).sqrt();
                qm[m] = (qm[m] * boost).sqrt();
                sm[m] = (sm[m] * boost).sqrt();
            }
        }

        if st.fill_hist {
            for j in 0..4 {
                st.gain_hist[j][..m_len].copy_from_slice(&g[..m_len]);
                st.noise_hist[j][..m_len].copy_from_slice(&qm[..m_len]);
            }
            st.fill_hist = false;
        }
        let smooth = !h.smoothing_mode && !transient;
        for i in start..end {
            let (sin_re, sin_im) = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][st.sine_index];
            st.sine_index = (st.sine_index + 1) & 3;
            let row = &mut c.y[i];
            for m in 0..m_len {
                let (gf, qf) = if smooth {
                    let mut gf = H_SMOOTH[0] * g[m];
                    let mut qf = H_SMOOTH[0] * qm[m];
                    for j in 0..4 {
                        gf += H_SMOOTH[j + 1] * st.gain_hist[j][m];
                        qf += H_SMOOTH[j + 1] * st.noise_hist[j][m];
                    }
                    (gf, qf)
                } else {
                    (g[m], qm[m])
                };
                st.noise_index = (st.noise_index + 1) & 511;
                let k = m + kx;
                let [xr, xi] = row[k];
                let mut out = [xr * gf, xi * gf];
                if s_row[m] {
                    let sign = if k & 1 == 1 { -1.0 } else { 1.0 };
                    out[0] += sm[m] * sin_re;
                    out[1] += sm[m] * sin_im * sign;
                } else if !transient {
                    out[0] += qf * NOISE_TABLE[2 * st.noise_index];
                    out[1] += qf * NOISE_TABLE[2 * st.noise_index + 1];
                }
                row[k] = out;
            }
            st.gain_hist.copy_within(0..3, 1);
            st.noise_hist.copy_within(0..3, 1);
            st.gain_hist[0][..m_len].copy_from_slice(&g[..m_len]);
            st.noise_hist[0][..m_len].copy_from_slice(&qm[..m_len]);
        }
    }
    st.prev_harmonic = if le > 0 { s_index[le - 1] } else { [false; 64] };
    st.prev_transient_end = la == le as i32;
}
