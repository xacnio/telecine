//! SBR frequency band tables, patches and limiter bands, after ETSI ES 201 980 V1.2.2 (DRM):
//! 5.6.2.3 with figures 15 and 16 (start and stop bands, master and derived tables), 5.6.2.6
//! with figure 17 (patches) and 5.6.2.6.1 (limiter bands). The start offsets per rate are in
//! `tables.rs`.

use super::syntax::Header;
use super::tables::START_OFFSETS;
use crate::aac::DecodeError;

const INVALID: DecodeError = DecodeError::Invalid("SBR frequency tables");

/// Rounds half up, as the standard's NINT.
fn nint(x: f64) -> i32 {
    (x + 0.5).floor() as i32
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FreqTables {
    pub k0: usize,
    /// First QMF band of the high band.
    pub kx: usize,
    /// Number of high band QMF bands.
    pub m: usize,
    pub high: Vec<usize>,
    pub low: Vec<usize>,
    pub noise: Vec<usize>,
    pub limiter: Vec<usize>,
    /// `(source start, number of bands)` per patch, in target order from `kx`.
    pub patches: Vec<(usize, usize)>,
}

impl FreqTables {
    /// `rate` is the SBR sampling rate, twice the core rate.
    pub fn new(h: &Header, rate: u32) -> Result<Self, DecodeError> {
        let fs = rate as f64;
        let min_band = |hz_low: f64, hz_mid: f64, hz_high: f64| {
            let hz = if rate < 32000 {
                hz_low
            } else if rate < 64000 {
                hz_mid
            } else {
                hz_high
            };
            nint(hz * 128.0 / fs)
        };
        let row = match rate {
            0..=21999 => 0,
            22000..=23999 => 1,
            24000..=31999 => 2,
            32000..=44099 => 3,
            44100..=64000 => 4,
            _ => 5,
        };
        let k0 = min_band(3000.0, 4000.0, 5000.0) + START_OFFSETS[row][h.start_freq as usize] as i32;
        let stop_min = min_band(6000.0, 8000.0, 10000.0);
        let k2 = match h.stop_freq {
            14 => 2 * k0,
            15 => 3 * k0,
            s => {
                let edge = |i: i32| nint(stop_min as f64 * (64.0 / stop_min as f64).powf(i as f64 / 13.0));
                let mut dk: Vec<i32> = (0..13).map(|i| edge(i + 1) - edge(i)).collect();
                dk.sort_unstable();
                stop_min + dk[..s as usize].iter().sum::<i32>()
            }
        }
        .min(64);
        if k0 < 1 || k2 <= k0 {
            return Err(INVALID);
        }
        let (k0, k2) = (k0 as usize, k2 as usize);
        let master = master_table(h, k0, k2)?;
        let n_master = master.len() - 1;
        let xover = h.xover_band as usize;
        if xover >= n_master {
            return Err(INVALID);
        }
        let high = master[xover..].to_vec();
        let n_high = high.len() - 1;
        let n_low = n_high.div_ceil(2);
        let low: Vec<usize> =
            (0..=n_low).map(|i| if i == 0 { high[0] } else { high[2 * i - (n_high & 1)] }).collect();
        let kx = high[0];
        let m = high[n_high] - kx;
        if kx > 32 || kx + m > 64 || m == 0 {
            return Err(INVALID);
        }
        let n_q = if h.noise_bands == 0 {
            1
        } else {
            nint(h.noise_bands as f64 * (k2 as f64 / kx as f64).log2()).max(1) as usize
        };
        if n_q > 5 {
            return Err(INVALID);
        }
        let mut noise = vec![low[0]];
        let mut ik = 0;
        for k in 1..=n_q {
            ik += (n_low - ik) / (n_q + 1 - k);
            noise.push(low[ik]);
        }
        let patches = patches(&master, k0, kx, m, rate)?;
        let limiter = limiter_table(h.limiter_bands, &low, kx, &patches);
        Ok(Self { k0, kx, m, high, low, noise, limiter, patches })
    }
}

/// Master frequency band table `f_master`, `N_master + 1` entries.
fn master_table(h: &Header, k0: usize, k2: usize) -> Result<Vec<usize>, DecodeError> {
    let mut deltas: Vec<i32>;
    if h.freq_scale == 0 {
        let (dk, bands) =
            if h.alter_scale { (2, 2 * nint((k2 - k0) as f64 / 4.0)) } else { (1, 2 * ((k2 - k0) as i32 / 2)) };
        if bands <= 0 {
            return Err(INVALID);
        }
        deltas = vec![dk; bands as usize];
        let mut diff = k2 as i32 - (k0 as i32 + bands * dk);
        // Spread the difference over the first or last bands.
        let (mut k, step) = if diff < 0 { (0i32, 1i32) } else { (bands - 1, -1) };
        while diff != 0 {
            let Some(d) = deltas.get_mut(k as usize) else { return Err(INVALID) };
            *d -= step;
            k += step;
            diff += step;
        }
    } else {
        let bands = [12.0, 10.0, 8.0][h.freq_scale as usize - 1];
        let warp = if h.alter_scale { 1.3 } else { 1.0 };
        let two_regions = k2 as f64 / k0 as f64 > 2.2449;
        let k1 = if two_regions { 2 * k0 } else { k2 };
        let region = |a: usize, b: usize, warp: f64| -> Result<Vec<i32>, DecodeError> {
            let n = 2 * nint(bands * (b as f64 / a as f64).ln() / (2.0 * 2f64.ln() * warp));
            if n <= 0 {
                return Err(INVALID);
            }
            let edge = |i: i32| nint(a as f64 * (b as f64 / a as f64).powf(i as f64 / n as f64));
            let mut d: Vec<i32> = (0..n).map(|i| edge(i + 1) - edge(i)).collect();
            d.sort_unstable();
            Ok(d)
        };
        deltas = region(k0, k1, 1.0)?;
        if two_regions {
            let mut d1 = region(k1, k2, warp)?;
            let max0 = *deltas.iter().max().unwrap_or(&0);
            if d1[0] < max0 {
                let change = max0 - d1[0];
                let last = d1.len() - 1;
                d1[0] += change;
                d1[last] -= change;
                d1.sort_unstable();
            }
            deltas.extend(d1);
        }
    }
    let mut table = vec![k0];
    for d in deltas {
        if d <= 0 {
            return Err(INVALID);
        }
        table.push(table[table.len() - 1] + d as usize);
    }
    Ok(table)
}

/// Patch construction for the high frequency generator.
fn patches(master: &[usize], k0: usize, kx: usize, m: usize, rate: u32) -> Result<Vec<(usize, usize)>, DecodeError> {
    let n_master = master.len() - 1;
    let goal = nint(2.048e6 / rate as f64) as usize;
    let mut k = if goal < kx + m { master.iter().position(|&f| f >= goal).unwrap_or(n_master) } else { n_master };
    let (mut msb, mut usb) = (k0, kx);
    let mut out: Vec<(usize, usize)> = Vec::new();
    for _ in 0..64 {
        let mut j = k + 1;
        let mut sb;
        let mut odd;
        loop {
            j = j.checked_sub(1).ok_or(INVALID)?;
            sb = master[j];
            odd = (sb + k0 - 2) % 2;
            if sb + odd <= k0 - 1 + msb {
                break;
            }
        }
        let count = sb.saturating_sub(usb);
        if count > 0 {
            let start = (k0 - odd).checked_sub(count).ok_or(INVALID)?;
            out.push((start, count));
            usb = sb;
            msb = sb;
        } else {
            msb = kx;
        }
        if master[k] - sb < 3 {
            k = n_master;
        }
        if sb == kx + m {
            if out.len() > 1 && out[out.len() - 1].1 < 3 {
                out.pop();
            }
            // The standard asks for at most five patches, but conformance streams use six.
            if out.is_empty() || out.len() > 6 || out.iter().any(|&(s, c)| s + c > 32) {
                return Err(INVALID);
            }
            return Ok(out);
        }
    }
    Err(INVALID)
}

/// Limiter band borders in QMF bands.
fn limiter_table(limiter_bands: u8, low: &[usize], kx: usize, patches: &[(usize, usize)]) -> Vec<usize> {
    let n_low = low.len() - 1;
    if limiter_bands == 0 {
        return vec![low[0], low[n_low]];
    }
    let per_octave = [1.2, 2.0, 3.0][limiter_bands as usize - 1];
    let mut borders = vec![kx];
    for &(_, count) in patches {
        borders.push(borders[borders.len() - 1] + count);
    }
    let mut table: Vec<usize> = low.iter().copied().chain(borders[1..borders.len() - 1].iter().copied()).collect();
    table.sort_unstable();
    let mut k = 1;
    while k < table.len() {
        let octaves = (table[k] as f64 / table[k - 1] as f64).log2();
        if octaves * per_octave < 0.49 {
            if table[k] == table[k - 1] || !borders.contains(&table[k]) {
                table.remove(k);
                continue;
            } else if !borders.contains(&table[k - 1]) {
                table.remove(k - 1);
                continue;
            }
        }
        k += 1;
    }
    table
}

