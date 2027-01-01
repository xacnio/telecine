//! Parametric stereo encoder for HE-AAC v2 (baseline, 10 parameter bands of inter-channel
//! intensity difference and coherence, no phase parameters), after the PS description of
//! 3GPP TS 26.401 and Breebaart et al., "Parametric coding of stereo audio" (2005). The two
//! channels are mixed to one in the QMF domain with an energy preserving gain per band; the
//! parameters describe each frame's last slot, where the decoder's interpolation reaches them.

use super::sbr::{Bits, LAG, code, total};
use crate::aac::sbr::Cplx;
use crate::aac::sbr::tables as t;

/// Parameter bands.
const PAR: usize = 10;
/// QMF slots per frame.
const SLOTS: i64 = 32;
/// The parameters of a frame are measured over its second half and the first half of the next.
const WINDOW: (i64, i64) = (16, 48);
/// Frames between PS headers.
const HEADER_PERIOD: u64 = 8;
/// Smoothing of the downmix gains per slot.
const SMOOTH: f64 = 0.3;
/// Largest downmix gain, for channels that cancel.
const MAX_GAIN: f64 = 2.0;
/// Change of the right channel's downmix weight per slot.
const SIGN_STEP: f64 = 0.25;

/// Parameter band of each QMF band. In the 10-band configuration band `i` covers stereo bands
/// `2i` and `2i + 1` of the 20-band grid: QMF band 0 holds bands 0 and 1, QMF bands 1 and 2 bands 2
/// and 3, and the rest follow the grid's table.
fn par_band(k: usize) -> usize {
    match k {
        0 => 0,
        1 => 2,
        2 => 3,
        _ => t::QMF_TO_PAR_20[k - 3] as usize / 2,
    }
}

pub(crate) struct PsEncoder {
    /// Per slot and parameter band: left energy, right energy, real cross product.
    stats: Vec<[[f64; 3]; PAR]>,
    /// Analysis slot of `stats[0]`.
    base: i64,
    /// Smoothed energies per parameter band for the downmix: left, right, cross product.
    power: [[f64; 3]; PAR],
    /// Weight of the right channel in the downmix per parameter band, 1 to -1.
    sign: [f64; PAR],
    prev_iid: [i32; PAR],
    prev_icc: [i32; PAR],
    frames: u64,
}

impl PsEncoder {
    pub fn new() -> Self {
        Self {
            stats: Vec::new(),
            base: 0,
            power: [[0.0; 3]; PAR],
            sign: [1.0; PAR],
            prev_iid: [0; PAR],
            prev_icc: [0; PAR],
            frames: 0,
        }
    }

    /// Mixes one slot of the two channels to one and keeps what the parameters need. A band
    /// whose channels run in opposite phase takes their difference rather than the sum, which
    /// would cancel; the decoder makes the opposite phase from the coherence alone.
    pub fn downmix(&mut self, l: &[Cplx; 64], r: &[Cplx; 64]) -> [Cplx; 64] {
        let mut stats = [[0f64; 3]; PAR];
        let mut now = [[0f64; 3]; PAR];
        for k in 0..64 {
            let (a, b) = (l[k].map(f64::from), r[k].map(f64::from));
            let el = a[0] * a[0] + a[1] * a[1];
            let er = b[0] * b[0] + b[1] * b[1];
            let cross = a[0] * b[0] + a[1] * b[1];
            let bands: &[usize] = if k == 0 { &[0, 1] } else { &[par_band(k)] };
            for &p in bands {
                stats[p][0] += el;
                stats[p][1] += er;
                stats[p][2] += cross;
            }
            let p = par_band(k);
            now[p][0] += el;
            now[p][1] += er;
            now[p][2] += cross;
        }
        self.stats.push(stats);
        let mut gain = [0f32; PAR];
        for p in 0..PAR {
            let [pl, pr, pc] = &mut self.power[p];
            *pl += SMOOTH * (now[p][0] - *pl);
            *pr += SMOOTH * (now[p][1] - *pr);
            *pc += SMOOTH * (now[p][2] - *pc);
            // Turn to the difference past a clear opposite phase, back past none, gradually.
            let coherence = *pc / (*pl * *pr).sqrt().max(1e-9);
            let target = if coherence < -0.3 { -1.0 } else if coherence > 0.0 { 1.0 } else { self.sign[p].signum() };
            self.sign[p] += (target - self.sign[p]).clamp(-SIGN_STEP, SIGN_STEP);
            let w = self.sign[p];
            let mid = 0.25 * (*pl + w * w * *pr + 2.0 * w * *pc);
            gain[p] = if mid > 1e-3 { ((*pl + *pr) / (2.0 * mid)).sqrt().min(MAX_GAIN) } else { 1.0 } as f32;
        }
        let mut out = [[0f32; 2]; 64];
        for k in 0..64 {
            let p = par_band(k);
            let (g, w) = (0.5 * gain[p], self.sign[p] as f32);
            out[k] = [g * (l[k][0] + w * r[k][0]), g * (l[k][1] + w * r[k][1])];
        }
        out
    }

    /// Writes the next frame's `ps_data`.
    pub fn frame(&mut self, out: &mut Bits, sbr_header: bool) {
        let header = sbr_header || self.frames.is_multiple_of(HEADER_PERIOD);
        let start = SLOTS * self.frames as i64 - LAG as i64;
        let at = |slot: i64| ((slot - self.base).max(0) as usize).min(self.stats.len());
        let mut sums = [[0f64; 3]; PAR];
        for s in &self.stats[at(start + WINDOW.0)..at(start + WINDOW.1)] {
            for (a, b) in sums.iter_mut().zip(s) {
                for i in 0..3 {
                    a[i] += b[i];
                }
            }
        }
        let mut iid = [0i32; PAR];
        let mut icc = [0i32; PAR];
        for (p, [el, er, cross]) in sums.into_iter().enumerate() {
            if el + er < 1e3 {
                continue;
            }
            let db = 10.0 * ((el + 1e-3) / (er + 1e-3)).log10();
            iid[p] = nearest(&t::IID_COARSE, db as f32) as i32 - 7;
            let rho = if el > 0.0 && er > 0.0 { cross / (el * er).sqrt() } else { 1.0 };
            icc[p] = nearest(&t::ICC_RHO, rho as f32) as i32;
        }

        out.push((header as u32, 1));
        if header {
            // IID and ICC on, 10 bands each, coarse IID, mixing procedure A; no extension.
            out.extend([(1, 1), (0, 3), (1, 1), (0, 3), (0, 1)]);
        }
        // Fixed borders, one parameter set.
        out.push((0, 1));
        out.push((1, 2));
        code_set(out, &iid, &self.prev_iid, &t::PS_IID_DF, &t::PS_IID_DT, header);
        code_set(out, &icc, &self.prev_icc, &t::PS_ICC_DF, &t::PS_ICC_DT, header);
        (self.prev_iid, self.prev_icc) = (iid, icc);

        self.frames += 1;
        // Keep the slots from the next frame's window on.
        let keep = SLOTS * self.frames as i64 - LAG as i64 + WINDOW.0;
        let drop = ((keep - self.base).max(0) as usize).min(self.stats.len());
        self.stats.drain(..drop);
        self.base += drop as i64;
    }
}

fn nearest(values: &[f32], v: f32) -> usize {
    (0..values.len()).min_by(|&a, &b| (values[a] - v).abs().total_cmp(&(values[b] - v).abs())).unwrap_or(0)
}

/// One parameter set, frequency or time differential, whichever is shorter; a header frame
/// starts fresh.
fn code_set(out: &mut Bits, set: &[i32; PAR], prev: &[i32; PAR], df: &[(u32, u8)], dt: &[(u32, u8)], fresh: bool) {
    let mut freq = Bits::new();
    let mut last = 0;
    for &v in set {
        freq.push(code(df, v - last));
        last = v;
    }
    let time: Bits = set.iter().zip(prev).map(|(&v, &p)| code(dt, v - p)).collect();
    if !fresh && total(&time) < total(&freq) {
        out.push((1, 1));
        out.extend(time);
    } else {
        out.push((0, 1));
        out.extend(freq);
    }
}
