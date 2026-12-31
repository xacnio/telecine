//! The masking model the AAC and MP3 encoders share: per scale factor band,
//! the energy spread over the neighbouring bands on the Bark scale, how
//! tonal the band is, the noise that hides under it (less under a tone than
//! under noise), and never below the threshold in quiet.
//!
//! The formulas are the textbook ones: Zwicker's Bark scale, Terhardt's
//! threshold in quiet, spectral flatness for tonality, and the spreading
//! function of ISO/IEC 11172-3 psychoacoustic model 2.

/// Level a full-scale sine plays at, dB SPL.
const FULL_SCALE_SPL: f32 = 96.0;
/// The threshold in quiet is taken this much lower, for loud playback.
const ATH_MARGIN: f32 = 6.0;
/// Highest threshold in quiet used, dB SPL: above it the curve would drop
/// everything up high.
const ATH_CEILING: f32 = 60.0;
/// Signal to mask ratio wanted under noise and under a tone, dB.
const SMR_NOISE: f32 = 6.0;
const SMR_TONE: f32 = 24.0;
/// Spreading below this is left out, dB.
const SPREAD_FLOOR: f32 = -60.0;

pub(crate) fn bark(hz: f32) -> f32 {
    13.0 * (0.00076 * hz).atan() + 3.5 * (hz / 7500.0).powi(2).atan()
}

/// How much of a masker at Bark `z` reaches Bark `z + dz`, dB: about
/// 10 dB per Bark upwards and 25 downwards.
pub(crate) fn spreading_db(dz: f32) -> f32 {
    let x = dz + 0.474;
    15.811_389 + 7.5 * x - 17.5 * (1.0 + x * x).sqrt()
}

/// Terhardt's threshold in quiet, dB SPL.
pub(crate) fn ath_db(hz: f32) -> f32 {
    let f = (hz / 1000.0).max(0.02);
    3.64 * f.powf(-0.8) - 6.5 * (-0.6 * (f - 3.3).powi(2)).exp() + 1e-3 * f.powi(4)
}

/// Masking for one band layout.
pub(crate) struct Psy {
    edges: Vec<usize>,
    /// Energy of the threshold in quiet per band.
    ath: Vec<f32>,
    /// `spread[masker][maskee]`: the share of a band's energy that masks
    /// another, as a factor.
    spread: Vec<Vec<f32>>,
    /// Scratch for the tonality per band.
    tonal: std::cell::RefCell<Vec<f32>>,
}

impl Psy {
    /// `edges` are band boundaries in lines, the last one included; a line
    /// is `line_hz` wide; a full-scale sine has energy `full_scale` here.
    pub fn new(edges: &[usize], line_hz: f32, full_scale: f32) -> Self {
        let bands = edges.len() - 1;
        let center = |b: usize| (edges[b] + edges[b + 1]) as f32 * 0.5 * line_hz;
        let ath = (0..bands)
            .map(|b| {
                let quiet = (edges[b]..edges[b + 1])
                    .map(|line| ath_db((line as f32 + 0.5) * line_hz))
                    .fold(f32::MAX, f32::min)
                    .min(ATH_CEILING);
                full_scale * 10f32.powf((quiet - ATH_MARGIN - FULL_SCALE_SPL) / 10.0)
            })
            .collect();
        let z: Vec<f32> = (0..bands).map(|b| bark(center(b))).collect();
        let mut spread: Vec<Vec<f32>> = (0..bands)
            .map(|m| {
                (0..bands)
                    .map(|b| {
                        let db = spreading_db(z[b] - z[m]);
                        if db < SPREAD_FLOOR { 0.0 } else { 10f32.powf(db / 10.0) }
                    })
                    .collect()
            })
            .collect();
        // Normalized per maskee, so that a flat spectrum masks each band by
        // its own energy however narrow the bands are.
        for b in 0..bands {
            let sum: f32 = (0..bands).map(|m| spread[m][b]).sum();
            for row in &mut spread {
                row[b] /= sum;
            }
        }
        Self { edges: edges.to_vec(), ath, spread, tonal: std::cell::RefCell::new(vec![0.0; bands]) }
    }

    pub fn bands(&self) -> usize {
        self.edges.len() - 1
    }

    /// Energy of the threshold in quiet per band.
    pub fn quiet(&self) -> &[f32] {
        &self.ath
    }

    /// Energy and allowed noise energy of each band of `spec`.
    pub fn analyze(&self, spec: &[f32], energy: &mut [f32], thr: &mut [f32]) {
        let bands = self.bands();
        let mut tonal = self.tonal.borrow_mut();
        for b in 0..bands {
            let (start, end) = (self.edges[b], self.edges[b + 1]);
            let e: f32 = spec[start..end].iter().map(|v| v * v).sum();
            energy[b] = e;
            tonal[b] = 0.0;
            if e <= 0.0 {
                continue;
            }
            // Spectral flatness of the power, each line with half of its
            // neighbours, as the MDCT spreads a tone over two or three lines;
            // over at least 16 lines, as narrow bands look flat.
            let wide = 16usize.saturating_sub(end - start) / 2;
            let (lo, hi) = (start.saturating_sub(wide), (end + wide).min(spec.len()));
            let mut log_sum = 0f32;
            let mut sum = 0f32;
            for k in lo..hi {
                let p = spec[k] * spec[k];
                let left = if k > 0 { spec[k - 1] * spec[k - 1] } else { 0.0 };
                let right = spec.get(k + 1).map_or(0.0, |v| v * v);
                let q = p + 0.5 * (left + right) + 1e-9;
                log_sum += q.ln();
                sum += q;
            }
            let n = (hi - lo) as f32;
            let flatness_db = 10.0 * (log_sum / n - (sum / n).ln()) / std::f32::consts::LN_10;
            tonal[b] = ((-flatness_db - 2.0) / 10.0).clamp(0.0, 1.0);
        }
        for b in 0..bands {
            // The masking energy, and the tonality of what masks, weighted by it.
            let mut masking = 0f32;
            let mut tone = 0f32;
            for m in 0..bands {
                let share = energy[m] * self.spread[m][b];
                masking += share;
                tone += share * tonal[m];
            }
            if masking <= 0.0 {
                thr[b] = self.ath[b];
                continue;
            }
            let smr = SMR_NOISE + (SMR_TONE - SMR_NOISE) * tone / masking;
            thr[b] = (masking * 10f32.powf(-smr / 10.0)).max(self.ath[b]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_and_curves() {
        assert!((bark(1000.0) - 8.5).abs() < 0.2);
        assert!(bark(20_000.0) > 24.0 && bark(20_000.0) < 25.0);
        // Most sensitive around 3 to 4 kHz, deaf at the ends.
        assert!(ath_db(3500.0) < 0.0);
        assert!(ath_db(50.0) > 30.0 && ath_db(18_000.0) > 60.0);
        assert!(spreading_db(0.0).abs() < 0.01);
        assert!((spreading_db(3.0) + 21.3).abs() < 0.5 && spreading_db(-3.0) < -45.0);
    }

    #[test]
    fn tones_mask_less_than_noise() {
        let edges: Vec<usize> = (0..=32).map(|b| b * 16).collect();
        let psy = Psy::new(&edges, 40.0, 1e12);
        let mut tone = vec![0f32; 512];
        tone[200] = 1e4;
        tone[201] = 5e3;
        let mut seed = 1u32;
        let noise: Vec<f32> = (0..512)
            .map(|k| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if (192..208).contains(&k) { (seed >> 8) as f32 / (1 << 24) as f32 * 7e3 - 3.5e3 } else { 0.0 }
            })
            .collect();
        let (mut e, mut t) = (vec![0f32; 32], vec![0f32; 32]);
        psy.analyze(&tone, &mut e, &mut t);
        let tone_ratio = e[12] / t[12];
        // The masker spreads to its neighbours, more upwards.
        assert!(t[13] > t[14] && t[11] > psy.ath[11] && t[14] > t[10]);
        psy.analyze(&noise, &mut e, &mut t);
        let noise_ratio = e[12] / t[12];
        assert!(tone_ratio > noise_ratio * 10.0, "{tone_ratio} {noise_ratio}");
    }
}
