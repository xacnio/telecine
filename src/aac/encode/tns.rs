//! Temporal noise shaping for the encoder: a linear predictor over each
//! window's spectrum, its reflection coefficients quantized as the decoder
//! reads them, and the prediction error sent in place of the spectrum. The
//! decoder's inverse filter then shapes the quantization noise in time like
//! the signal, which keeps it under attacks inside long blocks.

use std::f32::consts::FRAC_PI_2;

use crate::aac::tables::tns_max_bands;
use crate::aac::tns::reflection_to_lpc;
use crate::bit_writer::BitWriter;

const ORDER_LONG: usize = 12;
const ORDER_SHORT: usize = 7;
/// Prediction gain from which filtering pays.
const MIN_GAIN: f32 = 1.4;
/// Lowest frequency filtered, long and short windows.
const START_HZ: (f32, f32) = (1400.0, 2800.0);
/// A part this much louder than the mean makes a window's sound uneven.
const UNEVEN: f32 = 4.0;

struct Filter {
    /// Bands, counted down from the top of the one above.
    length: usize,
    /// Quantized reflection coefficients; none for a band range left alone.
    coefs: Vec<i32>,
}

/// One channel's `tns_data`.
pub(super) struct TnsCode {
    short: bool,
    /// Filters per window, none where the window is left alone.
    windows: Vec<Vec<Filter>>,
}

impl TnsCode {
    pub fn none(short: bool) -> Self {
        Self { short, windows: Vec::new() }
    }

    pub fn present(&self) -> bool {
        self.windows.iter().any(|w| !w.is_empty())
    }

    /// Bits of `tns_data`, the presence flag not counted.
    pub fn bits(&self) -> u32 {
        if !self.present() {
            return 0;
        }
        let (filt_bits, len_bits, order_bits) = if self.short { (1, 4, 3) } else { (2, 6, 5) };
        self.windows
            .iter()
            .map(|filters| {
                let mut bits = filt_bits;
                if !filters.is_empty() {
                    bits += 1;
                    for f in filters {
                        bits += len_bits + order_bits;
                        if !f.coefs.is_empty() {
                            bits += 2 + f.coefs.len() as u32 * (4 - compressible(&f.coefs) as u32);
                        }
                    }
                }
                bits
            })
            .sum()
    }

    pub fn write(&self, w: &mut BitWriter) {
        let (filt_bits, len_bits, order_bits) = if self.short { (1, 4, 3) } else { (2, 6, 5) };
        for filters in &self.windows {
            w.put(filters.len() as u32, filt_bits);
            if filters.is_empty() {
                continue;
            }
            // 4-bit coefficients.
            w.put(1, 1);
            for f in filters {
                w.put(f.length as u32, len_bits);
                w.put(f.coefs.len() as u32, order_bits);
                if f.coefs.is_empty() {
                    continue;
                }
                let compress = compressible(&f.coefs);
                // Upwards, as the top of the range the decoder filters
                // depends on max_sfb.
                w.put(0, 1);
                w.bit(compress);
                let bits = 4 - compress as u32;
                for &c in &f.coefs {
                    w.put(c as u32 & ((1 << bits) - 1), bits);
                }
            }
        }
    }
}

/// Whether the coefficients fit in 3 bits.
fn compressible(coefs: &[i32]) -> bool {
    coefs.iter().all(|c| (-4..=3).contains(c))
}

/// Whether the level of `samples` swings over their `parts`: steady sound
/// gains nothing from shaping, however well its spectrum predicts.
pub(super) fn uneven(samples: &[f32], parts: usize) -> bool {
    let size = samples.len() / parts;
    let energies: Vec<f32> = samples.chunks_exact(size).map(|part| part.windows(2).map(|p| (p[1] - p[0]).powi(2)).sum::<f32>() + 1e-3).collect();
    let mean = energies.iter().sum::<f32>() / energies.len() as f32;
    energies.iter().fold(0f32, |m, &e| m.max(e)) > UNEVEN * mean
}

/// Filters the windows of `spec` whose sound is `uneven` where prediction
/// pays. `keep` is the lines kept per window.
pub(super) fn analyze(spec: &mut [f32; 1024], uneven: &[bool], short: bool, swb: &[u16], rate_index: usize, sample_rate: u32, keep: usize) -> TnsCode {
    let (windows, size, max_order) = if short { (8, 128, ORDER_SHORT) } else { (1, 1024, ORDER_LONG) };
    let bands = swb.len() - 1;
    let limit = tns_max_bands(rate_index, short).min(bands);
    let start_hz = if short { START_HZ.1 } else { START_HZ.0 };
    let start_line = (start_hz / (sample_rate as f32 / 2.0) * size as f32) as usize;
    let start = swb.iter().position(|&e| e as usize >= start_line).unwrap_or(bands).min(bands);
    // A long window stops at the last kept band, with a first filter of
    // order 0 over the bands above. A short one has room for one filter,
    // which the decoder stops at its limit.
    let top = if short { limit } else { swb.iter().position(|&e| e as usize >= keep).unwrap_or(bands).min(limit) };
    let mut code = TnsCode { short, windows: Vec::with_capacity(windows) };
    let mut any = false;
    for w in 0..windows {
        let (lo, hi) = (swb[start.min(top)] as usize, swb[top] as usize);
        let window = &mut spec[w * size..w * size + size];
        let filters = match (uneven[w] && hi > lo + 4 * max_order).then(|| predict(window, swb, start, top, max_order)).flatten() {
            Some(coefs) => {
                any = true;
                let lpc = reflection_to_lpc(&coefs.iter().map(|&c| dequantize(c)).collect::<Vec<_>>());
                let lpc = &lpc[..coefs.len()];
                filter(&mut window[lo..hi], lpc);
                let mut filters = Vec::new();
                if top < bands && !short {
                    filters.push(Filter { length: bands - top, coefs: Vec::new() });
                }
                filters.push(Filter { length: if short { bands } else { top } - start, coefs });
                filters
            }
            None => Vec::new(),
        };
        code.windows.push(filters);
    }
    if !any {
        code.windows.clear();
    }
    code
}

/// Quantized reflection coefficients of the predictor over bands
/// `start..top`, trailing zeros cut; `None` where the prediction gain is
/// too small.
fn predict(window: &[f32], swb: &[u16], start: usize, top: usize, max_order: usize) -> Option<Vec<i32>> {
    // Each band weighted by its own level, so the loud low bands don't
    // decide alone.
    let mut weighted = Vec::with_capacity(swb[top] as usize - swb[start] as usize);
    for b in start..top {
        let lines = &window[swb[b] as usize..swb[b + 1] as usize];
        let energy: f32 = lines.iter().map(|v| v * v).sum::<f32>() / lines.len() as f32;
        let weight = (energy + 1e-3).sqrt().recip();
        weighted.extend(lines.iter().map(|v| v * weight));
    }
    let mut r = [0f32; ORDER_LONG + 1];
    for (lag, r) in r.iter_mut().enumerate().take(max_order + 1) {
        let sum: f64 = weighted.iter().zip(&weighted[lag..]).map(|(a, b)| *a as f64 * *b as f64).sum();
        // A lag window smooths the envelope the filter follows.
        *r = (sum * (-0.5 * (0.08 * lag as f64).powi(2)).exp()) as f32;
    }
    if r[0] <= 1e-6 * weighted.len() as f32 {
        return None;
    }
    r[0] *= 1.0001;
    let (refl, error) = levinson(&r[..=max_order]);
    let gain = r[0] / error.max(1e-9);
    if gain < MIN_GAIN {
        return None;
    }
    let mut coefs: Vec<i32> = refl.iter().map(|&k| quantize(k)).collect();
    while coefs.last() == Some(&0) {
        coefs.pop();
    }
    (!coefs.is_empty()).then_some(coefs)
}

/// Reflection coefficients and the remaining error of the predictor for
/// autocorrelation `r`, by the Levinson-Durbin recursion.
fn levinson(r: &[f32]) -> (Vec<f32>, f32) {
    let order = r.len() - 1;
    let mut a = [0f32; ORDER_LONG + 1];
    a[0] = 1.0;
    let mut error = r[0];
    let mut refl = Vec::with_capacity(order);
    for m in 1..=order {
        let acc: f32 = (0..m).map(|i| a[i] * r[m - i]).sum();
        let k = (-acc / error).clamp(-0.999, 0.999);
        let prev = a;
        for i in 1..m {
            a[i] = prev[i] + k * prev[m - i];
        }
        a[m] = k;
        error *= 1.0 - k * k;
        refl.push(k);
    }
    (refl, error)
}

/// A reflection coefficient to the 4-bit index the decoder reads.
fn quantize(k: f32) -> i32 {
    let step = if k >= 0.0 { 7.5 } else { 8.5 } / FRAC_PI_2;
    ((k.asin() * step).round() as i32).clamp(-8, 7)
}

/// The decoder's inverse of [`quantize`].
fn dequantize(index: i32) -> f32 {
    let step = if index >= 0 { 7.5 } else { 8.5 } / FRAC_PI_2;
    (index as f32 / step).sin()
}

/// The prediction error filter `e[n] = x[n] + sum a[i] x[n - i]`, upwards.
fn filter(x: &mut [f32], lpc: &[f32]) {
    let mut hist = [0f32; ORDER_LONG];
    let order = lpc.len();
    for v in x {
        let input = *v;
        *v += lpc.iter().zip(&hist[..order]).map(|(a, h)| a * h).sum::<f32>();
        hist.copy_within(0..order - 1, 1);
        hist[0] = input;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aac::bits::BitReader;
    use crate::aac::ics::{IcsInfo, EIGHT_SHORT};
    use crate::aac::tables::{swb_long, swb_short};
    use crate::aac::tns::{apply, Tns};

    #[test]
    fn the_decoder_undoes_the_filter() {
        // Attacks inside the windows: their spectra swing. Long at 48 kHz,
        // short at 22.05 kHz, where the filtered bands end before the last.
        for (short, rate_index, rate) in [(false, 3, 48_000), (true, 7, 22_050)] {
            let swb = if short { swb_short(rate_index) } else { swb_long(rate_index) };
            let size = if short { 128 } else { 1024 };
            let mut spec = [0f32; 1024];
            let mut seed = 7u32;
            for (k, v) in spec.iter_mut().enumerate() {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
                let line = (k % size) as f32 * 1024.0 / size as f32;
                *v = ((line * 0.37).cos() * 1000.0 + noise * 50.0) * (1.0 - line / 1400.0);
            }
            let original = spec;
            let uneven = [true; 8];
            let code = analyze(&mut spec, &uneven[..if short { 8 } else { 1 }], short, swb, rate_index, rate, size * 7 / 10);
            assert!(code.present());
            let mut w = BitWriter::new();
            code.write(&mut w);
            assert_eq!(w.len() as u32, code.bits());
            let bytes = w.finish();
            let info = IcsInfo {
                window_sequence: if short { EIGHT_SHORT } else { 0 },
                max_sfb: swb.len() - 1,
                ..Default::default()
            };
            let mut tns = Tns::default();
            tns.parse(&mut BitReader::new(&bytes), &info).unwrap();
            apply(&tns, &info, rate_index, &mut spec);
            let worst = spec.iter().zip(&original).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(worst < 0.05, "short {short}: {worst}");
        }
    }
}
