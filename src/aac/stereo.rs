//! Perceptual noise substitution, mid/side and intensity stereo.

use crate::aac::ics::{ChannelStream, INTENSITY_HCB, INTENSITY_HCB2, MAX_BANDS, NOISE_HCB};

/// Per-band M/S flags of a channel pair, `[group][band]`.
pub(crate) type MsMask = [[bool; MAX_BANDS]; 8];

/// Deterministic noise source for PNS.
pub(crate) struct NoiseGen(u32);

impl NoiseGen {
    pub const SEED: u32 = 0x6d2b_79f5;

    pub fn new() -> Self {
        Self(Self::SEED)
    }

    #[inline]
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 as i32 as f32
    }
}

/// Fills the noise bands of `cs`. With `partner`, a band whose M/S flag is set and which is noise
/// in both channels reuses the partner's noise shape, as the standard requires.
pub(crate) fn fill_noise(
    cs: &mut ChannelStream,
    rate_index: usize,
    rng: &mut NoiseGen,
    partner: Option<(&ChannelStream, &MsMask)>,
) {
    let info = cs.info;
    info.for_each_band(info.swb(rate_index), |g, sfb, start, end| {
        if cs.band_type[g][sfb] != NOISE_HCB {
            return;
        }
        let band = &mut cs.spec[start..end];
        let target = 2f32.powf(0.25 * cs.sf[g][sfb] as f32);
        if let Some((p, ms)) = partner
            && ms[g][sfb]
            && p.band_type[g][sfb] == NOISE_HCB
        {
            let scale = 2f32.powf(0.25 * (cs.sf[g][sfb] - p.sf[g][sfb]) as f32);
            for (d, s) in band.iter_mut().zip(&p.spec[start..end]) {
                *d = s * scale;
            }
            return;
        }
        let mut energy = 0f64;
        for v in band.iter_mut() {
            *v = rng.next();
            energy += (*v as f64) * (*v as f64);
        }
        if energy > 0.0 {
            let scale = target / energy.sqrt() as f32;
            band.iter_mut().for_each(|v| *v *= scale);
        }
    });
}

/// Mid/side to left/right, skipping noise and intensity bands.
pub(crate) fn apply_ms(l: &mut ChannelStream, r: &mut ChannelStream, ms: &MsMask, rate_index: usize) {
    let info = l.info;
    info.for_each_band(info.swb(rate_index), |g, sfb, start, end| {
        if !ms[g][sfb] || l.band_type[g][sfb] >= NOISE_HCB || r.band_type[g][sfb] >= NOISE_HCB {
            return;
        }
        for (a, b) in l.spec[start..end].iter_mut().zip(&mut r.spec[start..end]) {
            let (m, s) = (*a, *b);
            *a = m + s;
            *b = m - s;
        }
    });
}

/// Rebuilds the right channel's intensity bands from the left channel.
pub(crate) fn apply_intensity(l: &ChannelStream, r: &mut ChannelStream, ms: &MsMask, rate_index: usize) {
    let info = r.info;
    info.for_each_band(info.swb(rate_index), |g, sfb, start, end| {
        let cb = r.band_type[g][sfb];
        if cb != INTENSITY_HCB && cb != INTENSITY_HCB2 {
            return;
        }
        // In phase for codebook 15, out of phase for 14; a set M/S flag inverts it.
        let mut scale = 0.5f32.powf(0.25 * r.sf[g][sfb] as f32);
        if (cb == INTENSITY_HCB2) != ms[g][sfb] {
            scale = -scale;
        }
        for (d, s) in r.spec[start..end].iter_mut().zip(&l.spec[start..end]) {
            *d = s * scale;
        }
    });
}
