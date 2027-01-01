//! Perceptual noise substitution: high bands that sound like noise are sent
//! as their energy alone, and the decoder fills them with noise of it.

use super::quantize::Layout;

/// Smallest flatness of the line magnitudes, geometric over arithmetic
/// mean, of a band sent as noise; Gaussian noise comes to about 0.66.
const MIN_FLATNESS: f32 = 0.6;

/// Lowest frequency sent as noise at `bitrate` bits per second per
/// channel; none past 48 kbit/s, where coding the noise costs little.
pub(super) fn start_hz(bitrate: u32) -> Option<f32> {
    const STARTS: [(u32, f32); 4] = [(16_000, 4000.0), (24_000, 5000.0), (32_000, 6000.0), (48_000, 8000.0)];
    STARTS.iter().find(|&&(top, _)| bitrate <= top).map(|&(_, hz)| hz)
}

/// Per band of a long window, the noise energy of the bands sent as noise:
/// twice the log2 of their energy. `thr` is the allowed noise per band;
/// bands from `start_line` up are looked at. A band must have sounded like
/// noise in the frame before too (`noisy`, updated here): a fast sweep
/// looks like noise for a frame.
pub(super) fn choose(layout: &Layout, spec: &[f32; 1024], thr: &[f32], start_line: usize, noisy: &mut Vec<bool>) -> Vec<Option<i32>> {
    let bands = layout.bands();
    let mut noise = vec![None; layout.groups.len() * bands];
    noisy.resize(bands, false);
    let mut last: Option<i32> = None;
    for (g, (&first, &len)) in layout.group_starts().iter().zip(&layout.groups).enumerate() {
        for b in 0..bands {
            if (layout.swb[b] as usize) < start_line {
                continue;
            }
            let (mut energy, mut allowed, mut logs, mut sum, mut lines) = (0f32, 0f32, 0f32, 0f32, 0usize);
            for w in first..first + len {
                let (lo, hi) = layout.lines(w, b);
                for &v in &spec[lo..hi] {
                    energy += v * v;
                    logs += (v.abs() + 1e-3).ln();
                    sum += v.abs();
                }
                allowed += thr[w * bands + b];
                lines += hi - lo;
            }
            let flat = lines >= 8 && (logs / lines as f32).exp() > MIN_FLATNESS * (sum / lines as f32);
            let before = std::mem::replace(&mut noisy[b], flat);
            // Bands under their allowed noise are left out anyway; few
            // lines say little about their flatness.
            if !flat || !before || energy <= allowed || energy < len as f32 {
                continue;
            }
            // The first is sent against the global gain, 0..=255, in 9 bits.
            let mut value = ((2.0 * (energy / len as f32).log2()).round() as i32).clamp(0, 165);
            // Neighbours in coding order differ by at most 60.
            if let Some(last) = last {
                value = value.clamp(last - 60, last + 60);
            }
            noise[g * bands + b] = Some(value);
            last = Some(value);
        }
    }
    noise
}
