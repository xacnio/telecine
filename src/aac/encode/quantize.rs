//! Scale factors from the masking thresholds, quantization, codebook and
//! section choice, and the bits of one channel's stream.

use crate::aac::huffman_tables as t;
use crate::bit_writer::BitWriter;

use super::tns::TnsCode;

/// Spectral codebooks by number, 1 to 11.
const BOOKS: [&[(u32, u8)]; 11] = [
    &t::SPECTRUM1,
    &t::SPECTRUM2,
    &t::SPECTRUM3,
    &t::SPECTRUM4,
    &t::SPECTRUM5,
    &t::SPECTRUM6,
    &t::SPECTRUM7,
    &t::SPECTRUM8,
    &t::SPECTRUM9,
    &t::SPECTRUM10,
    &t::SPECTRUM11,
];

/// Largest absolute value each codebook codes; 11 escapes past 15.
const LARGEST: [i32; 12] = [0, 1, 1, 2, 2, 4, 4, 7, 7, 12, 12, 8191];
/// Pairs of codebooks for the same largest value, tried together.
const PAIRS: [(u8, u8); 6] = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 11)];

/// Codebook of bands sent as noise.
pub(super) const NOISE: u8 = 13;

/// Largest quantized value.
pub(super) const MAX_QUANT: i32 = 8191;
/// The AAC rounding offset of the 3/4 power quantizer.
const ROUND: f32 = 0.4054;

/// How the 1024 values of a frame split into windows, groups and bands.
#[derive(Clone)]
pub(super) struct Layout {
    pub short: bool,
    /// Band offsets within a window.
    pub swb: &'static [u16],
    /// Windows per group.
    pub groups: Vec<usize>,
}

impl Layout {
    pub fn bands(&self) -> usize {
        self.swb.len() - 1
    }

    /// The first window of each group.
    pub fn group_starts(&self) -> Vec<usize> {
        let mut at = 0;
        self.groups
            .iter()
            .map(|&len| {
                let start = at;
                at += len;
                start
            })
            .collect()
    }

    /// `(start, end)` of band `b` in window `w`, in the 1024 values.
    pub fn lines(&self, w: usize, b: usize) -> (usize, usize) {
        (w * 128 + self.swb[b] as usize, w * 128 + self.swb[b + 1] as usize)
    }
}

/// What one channel's quantization starts from, per group and band
/// (index `group * bands + band`).
pub(super) struct Target {
    /// Scale factor that puts the noise at the masking threshold.
    pub sf: Vec<f32>,
    /// From this offset up the band may be left out: its energy is within
    /// the allowed noise.
    pub zero_from: Vec<f32>,
    /// Smallest scale factor that keeps values within the codebooks.
    pub sf_min: Vec<i32>,
    /// Scale factor that puts the noise at the threshold in quiet: finer
    /// helps no one.
    pub sf_quiet: Vec<f32>,
}

impl Target {
    /// From the spectrum and per window and band the allowed noise energy
    /// (`thr[w * bands + b]`) and the threshold in quiet (`quiet[b]`).
    pub fn new(layout: &Layout, spec: &[f32; 1024], thr: &[f32], quiet: &[f32]) -> Self {
        let bands = layout.bands();
        let n = layout.groups.len() * bands;
        let mut target = Self {
            sf: vec![0.0; n],
            zero_from: vec![f32::NEG_INFINITY; n],
            sf_min: vec![0; n],
            sf_quiet: vec![0.0; n],
        };
        for (g, (&start, &len)) in layout.group_starts().iter().zip(&layout.groups).enumerate() {
            for b in 0..bands {
                let i = g * bands + b;
                let mut sf = f32::INFINITY;
                let mut sf_quiet = f32::INFINITY;
                let mut zero_from = f32::NEG_INFINITY;
                let mut peak = 0f32;
                for w in start..start + len {
                    let (lo, hi) = layout.lines(w, b);
                    let lines = &spec[lo..hi];
                    let energy: f32 = lines.iter().map(|v| v * v).sum();
                    if energy <= 0.0 {
                        continue;
                    }
                    let thr = thr[w * bands + b].max(1e-9);
                    let quiet = quiet[b].max(1e-9);
                    // Noise of the quantizer, per line not rounded to zero:
                    // 4/27 step^1.5 sqrt|x|, with step 2^((sf - 100) / 4).
                    let form: f32 = lines.iter().map(|v| v.abs().sqrt()).sum();
                    let scale = |noise: f32| 100.0 + 8.0 / 3.0 * (noise * 27.0 / (4.0 * form)).log2();
                    sf = sf.min(scale(thr));
                    sf_quiet = sf_quiet.min(scale(quiet));
                    // Noise grows by 2^(0.375 o) for an offset of o; below
                    // the threshold in quiet the band is left out.
                    if energy > quiet {
                        zero_from = zero_from.max((energy / thr).log2() / 0.375);
                    }
                    peak = lines.iter().fold(peak, |p, v| p.max(v.abs()));
                }
                if peak > 0.0 {
                    target.sf[i] = sf;
                    target.sf_quiet[i] = sf_quiet;
                    target.zero_from[i] = zero_from;
                    let limit = (MAX_QUANT as f32 - ROUND).powf(4.0 / 3.0);
                    target.sf_min[i] = (100.0 + 4.0 * (peak / limit).log2()).ceil().clamp(0.0, 255.0) as i32;
                }
            }
        }
        target
    }
}

/// A channel quantized with one offset.
pub(super) struct Coded {
    pub quant: [i32; 1024],
    /// Per group and band: the scale factor, or the noise energy, and 0
    /// for a band without values, 1 for one with, [`NOISE`] for noise.
    pub sf: Vec<i32>,
    pub book: Vec<u8>,
    /// Bands from 0 that hold values, by group.
    pub used: usize,
}

/// Quantizes with every scale factor `offset` above its target; bands with
/// a `noise` energy are sent as noise.
pub(super) fn quantize(layout: &Layout, spec: &[f32; 1024], target: &Target, offset: i32, noise: &[Option<i32>]) -> Coded {
    let bands = layout.bands();
    let n = target.sf.len();
    let mut coded = Coded { quant: [0; 1024], sf: vec![0; n], book: vec![0; n], used: 0 };
    let mut live: Vec<bool> = (0..n).map(|i| (offset as f32) < target.zero_from[i] && noise[i].is_none()).collect();
    for i in 0..n {
        if live[i] {
            let sf = (target.sf[i] + offset as f32).max(target.sf_quiet[i]);
            coded.sf[i] = (sf.round() as i32).clamp(target.sf_min[i], 255);
        }
    }
    let starts = layout.group_starts();
    // Bands that quantize to nothing leave the chain of scale factors,
    // whose steps are then limited again.
    loop {
        limit_steps(&mut coded.sf, &live);
        let mut changed = false;
        for i in 0..n {
            if !live[i] {
                continue;
            }
            let (g, b) = (i / bands, i % bands);
            let step = 2f32.powf(-(coded.sf[i] - 100) as f32 / 4.0);
            let mut any = false;
            for w in starts[g]..starts[g] + layout.groups[g] {
                let (lo, hi) = layout.lines(w, b);
                for k in lo..hi {
                    let v = spec[k];
                    let q = ((v.abs() * step).powf(0.75) + ROUND) as i32;
                    let q = q.min(MAX_QUANT);
                    coded.quant[k] = if v < 0.0 { -q } else { q };
                    any |= q != 0;
                }
            }
            if !any {
                live[i] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for i in 0..n {
        coded.book[i] = live[i] as u8;
        if !live[i] {
            coded.sf[i] = 0;
        }
        if let Some(energy) = noise[i] {
            coded.book[i] = NOISE;
            coded.sf[i] = energy;
        }
    }
    coded.used = (0..n).filter(|&i| coded.book[i] != 0).map(|i| i % bands + 1).max().unwrap_or(0);
    coded
}

/// Raises scale factors until neighbours in coding order differ by at most 60.
fn limit_steps(sf: &mut [i32], live: &[bool]) {
    let order: Vec<usize> = (0..sf.len()).filter(|&i| live[i]).collect();
    loop {
        let mut changed = false;
        for pair in order.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if sf[b] < sf[a] - 60 {
                sf[b] = sf[a] - 60;
                changed = true;
            }
        }
        for pair in order.windows(2).rev() {
            let (a, b) = (pair[0], pair[1]);
            if sf[a] < sf[b] - 60 {
                sf[a] = sf[b] - 60;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Bits of the values of one window's band with codebook `book`.
fn band_bits(q: &[i32], book: u8) -> u32 {
    let table = BOOKS[book as usize - 1];
    let mut bits = 0;
    match book {
        1 | 2 => {
            for c in q.as_chunks::<4>().0.iter() {
                bits += table[((c[0] + 1) * 27 + (c[1] + 1) * 9 + (c[2] + 1) * 3 + c[3] + 1) as usize].1 as u32;
            }
        }
        3 | 4 => {
            for c in q.as_chunks::<4>().0.iter() {
                let a = [c[0].abs(), c[1].abs(), c[2].abs(), c[3].abs()];
                bits += table[(a[0] * 27 + a[1] * 9 + a[2] * 3 + a[3]) as usize].1 as u32;
                bits += a.iter().filter(|&&v| v != 0).count() as u32;
            }
        }
        5 | 6 => {
            for c in q.as_chunks::<2>().0.iter() {
                bits += table[((c[0] + 4) * 9 + c[1] + 4) as usize].1 as u32;
            }
        }
        7..=10 => {
            let m = if book <= 8 { 8 } else { 13 };
            for c in q.as_chunks::<2>().0.iter() {
                let (a, b) = (c[0].abs(), c[1].abs());
                bits += table[(a * m + b) as usize].1 as u32 + (a != 0) as u32 + (b != 0) as u32;
            }
        }
        _ => {
            for c in q.as_chunks::<2>().0.iter() {
                let (a, b) = (c[0].abs(), c[1].abs());
                bits += table[(a.min(16) * 17 + b.min(16)) as usize].1 as u32 + (a != 0) as u32 + (b != 0) as u32;
                for v in [a, b] {
                    if v >= 16 {
                        bits += 2 * (31 - (v as u32).leading_zeros() - 4) + 5;
                    }
                }
            }
        }
    }
    bits
}

fn write_band(w: &mut BitWriter, q: &[i32], book: u8) {
    let table = BOOKS[book as usize - 1];
    let code = |w: &mut BitWriter, index: i32| {
        let (c, l) = table[index as usize];
        w.put(c, l as u32);
    };
    let signs = |w: &mut BitWriter, values: &[i32]| {
        for &v in values {
            if v != 0 {
                w.bit(v < 0);
            }
        }
    };
    match book {
        1 | 2 => {
            for c in q.as_chunks::<4>().0.iter() {
                code(w, (c[0] + 1) * 27 + (c[1] + 1) * 9 + (c[2] + 1) * 3 + c[3] + 1);
            }
        }
        3 | 4 => {
            for c in q.as_chunks::<4>().0.iter() {
                code(w, c[0].abs() * 27 + c[1].abs() * 9 + c[2].abs() * 3 + c[3].abs());
                signs(w, c);
            }
        }
        5 | 6 => {
            for c in q.as_chunks::<2>().0.iter() {
                code(w, (c[0] + 4) * 9 + c[1] + 4);
            }
        }
        7..=10 => {
            let m = if book <= 8 { 8 } else { 13 };
            for c in q.as_chunks::<2>().0.iter() {
                code(w, c[0].abs() * m + c[1].abs());
                signs(w, c);
            }
        }
        _ => {
            for c in q.as_chunks::<2>().0.iter() {
                let (a, b) = (c[0].abs(), c[1].abs());
                code(w, a.min(16) * 17 + b.min(16));
                signs(w, c);
                for v in [a, b] {
                    if v >= 16 {
                        // N ones, a zero, then N + 4 bits of the value past 2^(N + 4).
                        let n = 31 - (v as u32).leading_zeros() - 4;
                        w.put((1 << n) - 1, n);
                        w.bit(false);
                        w.put(v as u32 - (1 << (n + 4)), n + 4);
                    }
                }
            }
        }
    }
}

/// Codebooks per band and the bits of sections, scale factors and values.
pub(super) struct Plan {
    pub books: Vec<u8>,
    pub bits: u32,
}

/// Picks codebooks and sections for bands `0..max_sfb` of each group.
pub(super) fn plan(layout: &Layout, coded: &Coded, max_sfb: usize) -> Plan {
    let bands = layout.bands();
    let starts = layout.group_starts();
    let (len_bits, escape) = if layout.short { (3u32, 7usize) } else { (5, 31) };
    let header = |len: usize| 4 + len_bits * (1 + (len / escape) as u32);
    let mut books = vec![0u8; coded.book.len()];
    let mut bits = 0u32;
    for g in 0..layout.groups.len() {
        // Cost of each band with each codebook, u32::MAX where it can't.
        let mut cost = vec![[u32::MAX; 14]; max_sfb];
        for (b, cost) in cost.iter_mut().enumerate() {
            let i = g * bands + b;
            if coded.book[i] == NOISE {
                cost[NOISE as usize] = 0;
                continue;
            }
            let windows = starts[g]..starts[g] + layout.groups[g];
            if coded.book[i] == 0 {
                cost[0] = 0;
            }
            let mut largest = 0;
            for w in windows.clone() {
                let (lo, hi) = layout.lines(w, b);
                largest = coded.quant[lo..hi].iter().fold(largest, |m, v| m.max(v.abs()));
            }
            let fit = PAIRS.iter().position(|&(a, _)| LARGEST[a as usize] >= largest).unwrap();
            // A band without values still pays a scale factor of one bit.
            let extra = (coded.book[i] == 0) as u32;
            for &(a, z) in &PAIRS[fit..(fit + 2).min(PAIRS.len())] {
                for book in [a, z] {
                    let mut sum = extra;
                    for w in windows.clone() {
                        let (lo, hi) = layout.lines(w, b);
                        sum += band_bits(&coded.quant[lo..hi], book);
                    }
                    cost[book as usize] = sum;
                }
            }
        }
        // Cheapest split of the bands into sections.
        let mut best = vec![(u32::MAX, 0usize, 0u8); max_sfb + 1];
        best[0] = (0, 0, 0);
        for end in 1..=max_sfb {
            for book in 0..14 {
                let mut sum = 0u32;
                for (start, cost) in cost[..end].iter().enumerate().rev() {
                    let c = cost[book];
                    if c == u32::MAX {
                        break;
                    }
                    sum += c;
                    let total = best[start].0.saturating_add(sum + header(end - start));
                    if total < best[end].0 {
                        best[end] = (total, start, book as u8);
                    }
                }
            }
        }
        bits += best[max_sfb].0;
        let mut end = max_sfb;
        while end > 0 {
            let (_, start, book) = best[end];
            books[g * bands + start..g * bands + end].fill(book);
            end = start;
        }
    }
    // Scale factors: one bit for each band coded without values; the rest
    // as differences. Noise energies are a chain of their own, the first
    // in 9 bits.
    let mut last = None;
    let mut last_noise = None;
    for g in 0..layout.groups.len() {
        for b in 0..max_sfb {
            let i = g * bands + b;
            if coded.book[i] == NOISE {
                bits += last_noise.map_or(9, |l| t::SCALEFACTOR[(coded.sf[i] - l + 60) as usize].1 as u32);
                last_noise = Some(coded.sf[i]);
            } else if books[i] != 0 && coded.book[i] != 0 {
                let previous = last.unwrap_or(coded.sf[i]);
                bits += t::SCALEFACTOR[(coded.sf[i] - previous + 60) as usize].1 as u32;
                last = Some(coded.sf[i]);
            }
        }
    }
    Plan { books, bits }
}

/// The global gain: the first coded scale factor.
fn global_gain(coded: &Coded, plan: &Plan) -> i32 {
    (0..plan.books.len()).find(|&i| plan.books[i] != 0 && coded.book[i] == 1).map_or(100, |i| coded.sf[i])
}

/// Writes `individual_channel_stream` after `ics_info`: global gain, then
/// sections, scale factors, TNS and the values. `info` is written in
/// between when the channel has its own.
pub(super) fn write_channel(
    w: &mut BitWriter,
    layout: &Layout,
    coded: &Coded,
    plan: &Plan,
    tns: &TnsCode,
    max_sfb: usize,
    info: Option<&dyn Fn(&mut BitWriter)>,
) {
    let bands = layout.bands();
    let gain = global_gain(coded, plan);
    w.put(gain as u32, 8);
    if let Some(info) = info {
        info(w);
    }
    let (len_bits, escape) = if layout.short { (3u32, 7usize) } else { (5, 31) };
    for g in 0..layout.groups.len() {
        let mut b = 0;
        while b < max_sfb {
            let book = plan.books[g * bands + b];
            let mut end = b + 1;
            while end < max_sfb && plan.books[g * bands + end] == book {
                end += 1;
            }
            w.put(book as u32, 4);
            let mut len = end - b;
            while len >= escape {
                w.put(escape as u32, len_bits);
                len -= escape;
            }
            w.put(len as u32, len_bits);
            b = end;
        }
    }
    let mut last = gain;
    // The decoder starts the noise chain at the global gain less 90.
    let mut last_noise = None;
    for g in 0..layout.groups.len() {
        for b in 0..max_sfb {
            let i = g * bands + b;
            if plan.books[i] == 0 {
                continue;
            }
            if plan.books[i] == NOISE {
                let energy = coded.sf[i];
                match last_noise {
                    None => w.put((energy - (gain - 90) + 256) as u32, 9),
                    Some(l) => {
                        let (code, len) = t::SCALEFACTOR[(energy - l + 60) as usize];
                        w.put(code, len as u32);
                    }
                }
                last_noise = Some(energy);
                continue;
            }
            let sf = if coded.book[i] != 0 { coded.sf[i] } else { last };
            let (code, len) = t::SCALEFACTOR[(sf - last + 60) as usize];
            w.put(code, len as u32);
            last = sf;
        }
    }
    // No pulses, then TNS, no gain control.
    w.put(0, 1);
    w.bit(tns.present());
    tns.write(w);
    w.put(0, 1);
    let starts = layout.group_starts();
    for g in 0..layout.groups.len() {
        for b in 0..max_sfb {
            let book = plan.books[g * bands + b];
            if book == 0 || book > 11 {
                continue;
            }
            for win in starts[g]..starts[g] + layout.groups[g] {
                let (lo, hi) = layout.lines(win, b);
                write_band(w, &coded.quant[lo..hi], book);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aac::bits::BitReader;
    use crate::aac::huffman::decode_band;

    #[test]
    fn every_codebook_writes_what_the_decoder_reads() {
        let mut seed = 5u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for book in 1..=11u8 {
            let largest = LARGEST[book as usize];
            let unsigned = matches!(book, 3 | 4 | 7..=11);
            for _ in 0..200 {
                let q: Vec<i32> = (0..16)
                    .map(|_| {
                        let span = if book == 11 && next() % 4 == 0 { 3000 } else { largest.min(20) };
                        let v = (next() % (span as u32 + 1)) as i32;
                        let v = v.min(largest);
                        if (unsigned || book <= 2 || book == 5 || book == 6) && next() % 2 == 0 { -v } else { v }
                    })
                    .collect();
                let mut w = BitWriter::new();
                write_band(&mut w, &q, book);
                assert_eq!(w.len() as u32, band_bits(&q, book), "book {book}");
                let bytes = w.finish();
                let mut back = vec![0i32; 16];
                decode_band(&mut BitReader::new(&bytes), book as usize, &mut back).unwrap();
                assert_eq!(back, q, "book {book}");
            }
        }
    }
}
