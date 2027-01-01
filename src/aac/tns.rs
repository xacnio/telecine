//! Temporal noise shaping: filter data and the all-pole synthesis filter over the spectrum.

use std::f32::consts::FRAC_PI_2;

use crate::aac::DecodeError;
use crate::aac::bits::BitReader;
use crate::aac::ics::IcsInfo;
use crate::aac::tables::tns_max_bands;

/// Highest filter order used in the LC profile.
const MAX_ORDER_LONG: usize = 12;
const MAX_ORDER_SHORT: usize = 7;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct TnsFilter {
    /// Number of bands covered, counted down from the top of the previous filter.
    pub length: usize,
    pub order: usize,
    /// Filters run from high to low frequencies when set.
    pub backward: bool,
    /// Predictor coefficients a[1..=order].
    pub lpc: [f32; MAX_ORDER_LONG],
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Tns {
    pub present: bool,
    pub n_filt: [usize; 8],
    pub filters: [[TnsFilter; 3]; 8],
}

impl Tns {
    pub fn parse(&mut self, br: &mut BitReader, info: &IcsInfo) -> Result<(), DecodeError> {
        let short = info.is_short();
        let (filt_bits, len_bits, order_bits, max_order) =
            if short { (1, 4, 3, MAX_ORDER_SHORT) } else { (2, 6, 5, MAX_ORDER_LONG) };
        self.present = true;
        for w in 0..if short { 8 } else { 1 } {
            let n_filt = br.read(filt_bits)? as usize;
            self.n_filt[w] = n_filt;
            if n_filt == 0 {
                continue;
            }
            let coef_res_bits = br.read(1)? + 3;
            for f in &mut self.filters[w][..n_filt] {
                f.length = br.read(len_bits)? as usize;
                let order = br.read(order_bits)? as usize;
                f.order = order.min(max_order);
                if order == 0 {
                    continue;
                }
                f.backward = br.read_bit()?;
                let compress = br.read(1)?;
                let bits = coef_res_bits - compress;
                let mut refl = [0f32; MAX_ORDER_LONG];
                for i in 0..order {
                    let raw = br.read(bits)? as i32;
                    // Sign extension, then inverse quantization to a reflection coefficient.
                    let v = if raw >= 1 << (bits - 1) { raw - (1 << bits) } else { raw };
                    let half = (1 << (coef_res_bits - 1)) as f32;
                    let step = if v >= 0 { (half - 0.5) / FRAC_PI_2 } else { (half + 0.5) / FRAC_PI_2 };
                    if let Some(r) = refl[..f.order].get_mut(i) {
                        *r = (v as f32 / step).sin();
                    }
                }
                f.lpc = reflection_to_lpc(&refl[..f.order]);
            }
        }
        Ok(())
    }
}

/// Converts reflection coefficients to direct form predictor coefficients (step-up recursion).
pub(crate) fn reflection_to_lpc(refl: &[f32]) -> [f32; MAX_ORDER_LONG] {
    let mut a = [0f32; MAX_ORDER_LONG + 1];
    a[0] = 1.0;
    for (m, &k) in refl.iter().enumerate() {
        let m = m + 1;
        let prev = a;
        for i in 1..m {
            a[i] = prev[i] + k * prev[m - i];
        }
        a[m] = k;
    }
    let mut out = [0f32; MAX_ORDER_LONG];
    out.copy_from_slice(&a[1..]);
    out
}

/// Applies the TNS filters of one channel to its spectrum.
pub(crate) fn apply(tns: &Tns, info: &IcsInfo, rate_index: usize, spec: &mut [f32; 1024]) {
    if !tns.present {
        return;
    }
    let short = info.is_short();
    let swb = info.swb(rate_index);
    let num_swb = swb.len() - 1;
    let limit = tns_max_bands(rate_index, short).min(info.max_sfb);
    for w in 0..if short { 8 } else { 1 } {
        let window = &mut spec[w * 128..if short { w * 128 + 128 } else { 1024 }];
        let mut bottom = num_swb;
        for f in &tns.filters[w][..tns.n_filt[w]] {
            let top = bottom;
            bottom = top.saturating_sub(f.length);
            if f.order == 0 {
                continue;
            }
            let start = swb[bottom.min(limit)] as usize;
            let end = swb[top.min(limit)] as usize;
            if end > start {
                filter(&mut window[start..end], &f.lpc[..f.order], f.backward);
            }
        }
    }
}

/// All-pole filter `y[n] = x[n] - sum a[i] y[n - i]`, run upwards or downwards.
fn filter(x: &mut [f32], lpc: &[f32], backward: bool) {
    let mut hist = [0f32; MAX_ORDER_LONG];
    let order = lpc.len();
    let mut step = |v: &mut f32| {
        let mut y = *v;
        for (a, h) in lpc.iter().zip(&hist[..order]) {
            y -= a * h;
        }
        hist.copy_within(0..order - 1, 1);
        hist[0] = y;
        *v = y;
    };
    if backward {
        x.iter_mut().rev().for_each(&mut step);
    } else {
        x.iter_mut().for_each(&mut step);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_inverts_the_analysis_filter() {
        let lpc = reflection_to_lpc(&[0.5, -0.3, 0.2]);
        let order = 3;
        let x: Vec<f32> = (0..64).map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.1).collect();
        // Analysis (FIR) filter as an encoder would run it.
        let mut e = x.clone();
        for n in 0..x.len() {
            for i in 1..=order {
                if n >= i {
                    e[n] += lpc[i - 1] * x[n - i];
                }
            }
        }
        filter(&mut e, &lpc[..order], false);
        for (a, b) in e.iter().zip(&x) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn step_up_matches_hand_computation() {
        // a1 = k1 + k1 k2, a2 = k2 for order two.
        let a = reflection_to_lpc(&[0.5, 0.25]);
        assert!((a[0] - 0.625).abs() < 1e-7 && (a[1] - 0.25).abs() < 1e-7);
    }
}
