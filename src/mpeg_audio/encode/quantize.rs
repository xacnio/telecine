//! Scale factors, quantization and Huffman coding of one granule of one
//! channel, and the bits of its side information and main data.

use crate::bit_writer::BitWriter;
use crate::mpeg_audio::huffman::{CODE_TABLES, QUAD_A_CODES, QUAD_A_LENS, TABLE_SELECT};
use crate::mpeg_audio::tables::{NR_OF_SFB, PRETAB, SFB_LONG, SFB_SHORT, SLEN};

use super::filterbank::SHORT;

/// Largest quantized value: 15 and 13 bits past it.
const MAX_QUANT: i32 = 15 + 8191;
/// The rounding offset of the 3/4 power quantizer.
const ROUND: f32 = 0.4054;
/// A Huffman table that can't code a band.
const NO: u32 = 1 << 24;

/// A run of lines with one scale factor, in coded order.
#[derive(Clone, Copy)]
pub(super) struct Band {
    pub start: usize,
    pub end: usize,
    pub sfb: usize,
    /// Window of a short band, 0 for long ones.
    pub win: usize,
}

/// The bands of a granule in coded order (no mixed blocks).
pub(super) fn bands(short: bool, sr_index: usize) -> Vec<Band> {
    if short {
        let ss = &SFB_SHORT[sr_index];
        (0..13)
            .flat_map(|sfb| {
                let width = (ss[sfb + 1] - ss[sfb]) as usize;
                let base = 3 * ss[sfb] as usize;
                (0..3).map(move |win| Band { start: base + win * width, end: base + (win + 1) * width, sfb, win })
            })
            .collect()
    } else {
        let sl = &SFB_LONG[sr_index];
        (0..22).map(|sfb| Band { start: sl[sfb] as usize, end: sl[sfb + 1] as usize, sfb, win: 0 }).collect()
    }
}

/// Largest scale factor of a band: 4 bits low, 3 up high, none in the top
/// band.
fn max_sf(band: &Band, short: bool) -> i32 {
    let (split, top) = if short { (6, 12) } else { (11, 21) };
    if band.sfb >= top {
        0
    } else if band.sfb < split {
        15
    } else {
        7
    }
}

/// What a channel's quantization starts from, per band. Exponents are in
/// the decoder's quarter steps: a line is |q|^(4/3) 2^(exp / 4).
pub(super) struct Target {
    /// Exponent that puts the noise at the masking threshold.
    exp: Vec<f32>,
    /// Exponent that puts it at the threshold in quiet: finer helps no one.
    quiet: Vec<f32>,
    /// From this offset up the band is left out.
    zero_from: Vec<f32>,
    /// Smallest exponent that keeps values codable.
    exp_min: Vec<i32>,
}

impl Target {
    /// From the lines, the allowed noise energy and the threshold in quiet
    /// of each band.
    pub fn new(bands: &[Band], spec: &[f32; 576], thr: &[f32], quiet: &[f32]) -> Self {
        let n = bands.len();
        let mut target = Self { exp: vec![0.0; n], quiet: vec![0.0; n], zero_from: vec![f32::NEG_INFINITY; n], exp_min: vec![0; n] };
        for (i, band) in bands.iter().enumerate() {
            let lines = &spec[band.start..band.end];
            let energy: f32 = lines.iter().map(|v| v * v).sum();
            let peak = lines.iter().fold(0f32, |p, v| p.max(v.abs()));
            if energy <= 0.0 || peak <= 0.0 {
                continue;
            }
            // Noise per line not rounded to zero: 4/27 step^1.5 sqrt|x|,
            // with step 2^(exp / 4).
            let form: f32 = lines.iter().map(|v| v.abs().sqrt()).sum();
            let exp = |noise: f32| 8.0 / 3.0 * (noise.max(1e-30) * 27.0 / (4.0 * form)).log2();
            target.exp[i] = exp(thr[i]);
            target.quiet[i] = exp(quiet[i]);
            if energy > quiet[i] {
                target.zero_from[i] = (energy / thr[i].max(1e-30)).log2() / 0.375;
            }
            let limit = (MAX_QUANT as f32 - ROUND).powf(4.0 / 3.0);
            target.exp_min[i] = (4.0 * (peak / limit).log2()).ceil() as i32;
        }
        target
    }
}

/// How the values of a granule are Huffman coded.
#[derive(Clone, Copy, Default)]
pub(super) struct Huffman {
    big_values: usize,
    table_select: [u32; 3],
    region0_count: u32,
    region1_count: u32,
    count1_b: bool,
    /// End of the count1 quadruples.
    count1_end: usize,
    bits: u32,
}

/// One granule of one channel, quantized.
pub(super) struct Coded {
    ix: [i32; 576],
    global_gain: i32,
    scalefac_scale: bool,
    preflag: bool,
    subblock_gain: [i32; 3],
    /// Per band in coded order.
    sf: Vec<i32>,
    compress: u32,
    slen: [u32; 4],
    part2: u32,
    huffman: Huffman,
}

impl Coded {
    /// part2_3_length.
    pub fn bits(&self) -> u32 {
        self.part2 + self.huffman.bits
    }

    /// A granule of nothing but zeros.
    pub fn silent(bands: usize) -> Self {
        Self {
            ix: [0; 576],
            global_gain: 0,
            scalefac_scale: false,
            preflag: false,
            subblock_gain: [0; 3],
            sf: vec![0; bands],
            compress: 0,
            slen: [0; 4],
            part2: 0,
            huffman: Huffman::default(),
        }
    }
}

/// Quantizes with every exponent `offset` quarter steps above its target.
pub(super) fn quantize(bands: &[Band], spec: &[f32; 576], target: &Target, offset: i32, block_type: u8, lsf: bool, sr_index: usize) -> Coded {
    let short = block_type == SHORT;
    let n = bands.len();
    let live: Vec<bool> = (0..n).map(|i| (offset as f32) < target.zero_from[i]).collect();
    let want: Vec<i32> =
        (0..n).map(|i| ((target.exp[i] + offset as f32).max(target.quiet[i]).round() as i32).max(target.exp_min[i])).collect();
    let Some(base) = (0..n).filter(|&i| live[i]).map(|i| want[i]).max() else {
        return Coded::silent(n);
    };
    let global_gain = (base + 210).clamp(0, 255);
    let top = global_gain - 210;
    let mut subblock_gain = [0i32; 3];
    if short {
        for (w, gain) in subblock_gain.iter_mut().enumerate() {
            if let Some(finest) = (0..n).filter(|&i| live[i] && bands[i].win == w).map(|i| want[i]).max() {
                *gain = ((top - finest) / 8).clamp(0, 7);
            }
        }
    }

    // Scale factors with each step and pre-emphasis: the one that comes
    // closest, coarser counting more than finer.
    let options: &[(i32, bool)] = if short || lsf { &[(2, false), (4, false)] } else { &[(2, false), (2, true), (4, false), (4, true)] };
    let mut best: Option<(i32, i32, bool, Vec<i32>)> = None;
    for &(shift, pre) in options {
        let mut cost = 0;
        let sf: Vec<i32> = (0..n)
            .map(|i| {
                if !live[i] {
                    return 0;
                }
                let b = &bands[i];
                let emphasis = if pre { PRETAB[b.sfb] as i32 } else { 0 };
                let need = top - 8 * subblock_gain[b.win] - want[i];
                let sf = ((need + shift - 1).div_euclid(shift) - emphasis).clamp(0, max_sf(b, short));
                let exp = top - 8 * subblock_gain[b.win] - shift * (sf + emphasis);
                cost += if exp > want[i] { 4 * (exp - want[i]) } else { want[i] - exp };
                sf
            })
            .collect();
        if best.as_ref().is_none_or(|b| cost < b.0) {
            best = Some((cost, shift, pre, sf));
        }
    }
    let (_, shift, preflag, mut sf) = best.unwrap();

    let mut ix = [0i32; 576];
    for (i, b) in bands.iter().enumerate() {
        if !live[i] {
            continue;
        }
        let emphasis = if preflag { PRETAB[b.sfb] as i32 } else { 0 };
        let exp = top - 8 * subblock_gain[b.win] - shift * (sf[i] + emphasis);
        let step = 2f32.powf(-exp as f32 / 4.0);
        let mut any = false;
        for k in b.start..b.end {
            let v = spec[k];
            let q = (((v.abs() * step).powf(0.75) + ROUND) as i32).min(MAX_QUANT);
            ix[k] = if v < 0.0 { -q } else { q };
            any |= q != 0;
        }
        if !any {
            sf[i] = 0;
        }
    }

    let (compress, slen, part2) = scale_factor_bits(bands, &sf, short, lsf);
    let huffman = plan_huffman(&ix, block_type, sr_index);
    Coded { ix, global_gain, scalefac_scale: shift == 4, preflag, subblock_gain, sf, compress, slen, part2, huffman }
}

fn bits_for(v: i32) -> u32 {
    32 - (v.max(0) as u32).leading_zeros()
}

/// scalefac_compress, the lengths of its groups and the bits of the scale
/// factors.
fn scale_factor_bits(bands: &[Band], sf: &[i32], short: bool, lsf: bool) -> (u32, [u32; 4], u32) {
    let largest = |range: std::ops::Range<usize>| bands.iter().zip(sf).filter(|(b, _)| range.contains(&b.sfb)).map(|(_, &s)| s).max().unwrap_or(0);
    if lsf {
        // Partition table 0: four groups of bands.
        let groups: [std::ops::Range<usize>; 4] = if short { [0..3, 3..6, 6..9, 9..12] } else { [0..6, 6..11, 11..16, 16..21] };
        let slen = groups.map(|g| bits_for(largest(g)));
        let compress = ((slen[0] * 5 + slen[1]) << 4) | (slen[2] << 2) | slen[3];
        let counts = NR_OF_SFB[0][short as usize];
        let part2 = (0..4).map(|g| counts[g] as u32 * slen[g]).sum();
        (compress, slen, part2)
    } else {
        let (split, top) = if short { (6, 12) } else { (11, 21) };
        let (need1, need2) = (bits_for(largest(0..split)), bits_for(largest(split..top)));
        let (n1, n2) = if short { (18, 18) } else { (11, 10) };
        let compress = (0..16)
            .filter(|&c| SLEN[0][c] as u32 >= need1 && SLEN[1][c] as u32 >= need2)
            .min_by_key(|&c| n1 * SLEN[0][c] as u32 + n2 * SLEN[1][c] as u32)
            .unwrap();
        let slen = [SLEN[0][compress] as u32, SLEN[1][compress] as u32, 0, 0];
        (compress as u32, slen, n1 * slen[0] + n2 * slen[1])
    }
}

/// Largest absolute value a table_select codes.
fn capacity(ts: usize) -> i32 {
    match TABLE_SELECT[ts] {
        None => if ts == 0 { 0 } else { -1 },
        Some((table, 0)) => CODE_TABLES[table as usize].0 as i32 - 1,
        Some((_, linbits)) => 15 + (1 << linbits) - 1,
    }
}

fn pair_bits(ts: usize, a: i32, b: i32) -> u32 {
    let (table, linbits) = TABLE_SELECT[ts].unwrap();
    let (size, _, lens) = CODE_TABLES[table as usize];
    let (x, y) = (a.abs(), b.abs());
    let mut bits = (x != 0) as u32 + (y != 0) as u32;
    let (cx, cy) = if linbits > 0 {
        bits += linbits as u32 * ((x >= 15) as u32 + (y >= 15) as u32);
        (x.min(15), y.min(15))
    } else {
        (x, y)
    };
    bits + lens[cx as usize * size + cy as usize] as u32
}

fn write_pair(w: &mut BitWriter, ts: usize, a: i32, b: i32) {
    let (table, linbits) = TABLE_SELECT[ts].unwrap();
    let (size, codes, lens) = CODE_TABLES[table as usize];
    let (x, y) = (a.abs(), b.abs());
    let (cx, cy) = if linbits > 0 { (x.min(15), y.min(15)) } else { (x, y) };
    let index = cx as usize * size + cy as usize;
    w.put(codes[index] as u32, lens[index] as u32);
    for (v, c) in [(a, x), (b, y)] {
        if linbits > 0 && c >= 15 {
            w.put((c - 15) as u32, linbits as u32);
        }
        if c != 0 {
            w.bit(v < 0);
        }
    }
}

/// Bits of `ix[lo..hi]` with each table_select, `NO` where it can't.
fn costs(ix: &[i32], lo: usize, hi: usize) -> [u32; 32] {
    let largest = ix[lo..hi].iter().fold(0, |m, v| m.max(v.abs()));
    std::array::from_fn(|ts| {
        if ts == 0 {
            return if largest == 0 { 0 } else { NO };
        }
        if capacity(ts) < largest.max(1) {
            return NO;
        }
        ix[lo..hi].as_chunks::<2>().0.iter().map(|p| pair_bits(ts, p[0], p[1])).sum()
    })
}

/// The cheapest table_select of some per-table costs.
fn cheapest(cost: &[u32; 32]) -> (u32, u32) {
    let ts = (0..32).min_by_key(|&ts| cost[ts]).unwrap();
    (ts as u32, cost[ts])
}

/// Splits the values into big values, quadruples and zeros, and picks the
/// regions and tables.
fn plan_huffman(ix: &[i32; 576], block_type: u8, sr_index: usize) -> Huffman {
    let mut end = 576;
    while end >= 2 && ix[end - 1] == 0 && ix[end - 2] == 0 {
        end -= 2;
    }
    let count1_end = end;
    while end >= 4 && ix[end - 4..end].iter().all(|v| v.abs() <= 1) {
        end -= 4;
    }
    let big_end = end;
    let mut h = Huffman { big_values: big_end / 2, count1_end, ..Default::default() };

    let quads = ix[big_end..count1_end].as_chunks::<4>().0.iter().map(|q| (q[0].abs() * 8 + q[1].abs() * 4 + q[2].abs() * 2 + q[3].abs()) as usize);
    let (mut a, mut b) = (0u32, 0u32);
    for q in quads {
        let signs = q.count_ones();
        a += QUAD_A_LENS[q] as u32 + signs;
        b += 4 + signs;
    }
    h.count1_b = b < a;
    h.bits = a.min(b);

    let sl = &SFB_LONG[sr_index];
    if block_type != 0 {
        // Two regions, the first one fixed.
        let split = if block_type == SHORT { 3 * SFB_SHORT[sr_index][3] as usize } else { sl[8] as usize }.min(big_end);
        let (t0, c0) = cheapest(&costs(ix, 0, split));
        let (t1, c1) = cheapest(&costs(ix, split, big_end));
        h.table_select = [t0, t1, 0];
        h.bits += c0 + c1;
        return h;
    }
    // Three regions on band edges: every split tried, from per band costs.
    let band: Vec<[u32; 32]> = (0..22).map(|b| costs(ix, (sl[b] as usize).min(big_end), (sl[b + 1] as usize).min(big_end))).collect();
    let mut prefix = vec![[0u32; 32]; 23];
    for b in 0..22 {
        for ts in 0..32 {
            prefix[b + 1][ts] = prefix[b][ts] + band[b][ts];
        }
    }
    let region = |from: usize, to: usize| -> (u32, u32) {
        // A table that fails in a band costs at least `NO` here.
        cheapest(&std::array::from_fn(|ts| prefix[to][ts] - prefix[from][ts]))
    };
    let mut best = (u32::MAX, [0u32; 3], 0, 0);
    for r0 in 0..16usize {
        for r1 in 0..8usize {
            let b1 = (r0 + 1).min(22);
            let b2 = (r0 + r1 + 2).min(22);
            let (t0, c0) = region(0, b1);
            let (t1, c1) = region(b1, b2);
            let (t2, c2) = region(b2, 22);
            let total = c0 + c1 + c2;
            if total < best.0 {
                best = (total, [t0, t1, t2], r0 as u32, r1 as u32);
            }
        }
    }
    h.table_select = best.1;
    h.region0_count = best.2;
    h.region1_count = best.3;
    h.bits += best.0;
    h
}

/// The side information of one granule of one channel.
pub(super) fn write_side(w: &mut BitWriter, coded: &Coded, block_type: u8, lsf: bool) {
    let h = &coded.huffman;
    w.put(coded.bits(), 12);
    w.put(h.big_values as u32, 9);
    w.put(coded.global_gain as u32, 8);
    w.put(coded.compress, if lsf { 9 } else { 4 });
    if block_type != 0 {
        w.put(1, 1);
        w.put(block_type as u32, 2);
        // Not mixed.
        w.put(0, 1);
        w.put(h.table_select[0], 5);
        w.put(h.table_select[1], 5);
        for &gain in &coded.subblock_gain {
            w.put(gain as u32, 3);
        }
    } else {
        w.put(0, 1);
        for &ts in &h.table_select {
            w.put(ts, 5);
        }
        w.put(h.region0_count, 4);
        w.put(h.region1_count, 3);
    }
    if !lsf {
        w.bit(coded.preflag);
    }
    w.bit(coded.scalefac_scale);
    w.bit(h.count1_b);
}

/// The scale factors and values of one granule of one channel.
pub(super) fn write_main(w: &mut BitWriter, coded: &Coded, bands: &[Band], block_type: u8, lsf: bool, sr_index: usize) {
    let start = w.len();
    let short = block_type == SHORT;
    // Scale factors in coded order; the top band has none.
    let top = if short { 12 } else { 21 };
    for (b, &sf) in bands.iter().zip(&coded.sf) {
        if b.sfb >= top {
            continue;
        }
        let bits = if lsf {
            let group = if short { b.sfb / 3 } else { [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3][b.sfb] };
            coded.slen[group]
        } else if b.sfb < if short { 6 } else { 11 } {
            coded.slen[0]
        } else {
            coded.slen[1]
        };
        w.put(sf as u32, bits);
    }
    debug_assert_eq!(w.len() - start, coded.part2 as usize);

    let h = &coded.huffman;
    let ix = &coded.ix;
    let big_end = h.big_values * 2;
    let sl = &SFB_LONG[sr_index];
    let edges = if block_type == 0 {
        [sl[(h.region0_count as usize + 1).min(22)] as usize, sl[((h.region0_count + h.region1_count) as usize + 2).min(22)] as usize]
    } else {
        let split = if short { 3 * SFB_SHORT[sr_index][3] as usize } else { sl[8] as usize };
        [split, 576]
    };
    let mut i = 0;
    for (r, end) in [edges[0].min(big_end), edges[1].min(big_end), big_end].into_iter().enumerate() {
        let ts = h.table_select[r] as usize;
        while i < end {
            if ts != 0 {
                write_pair(w, ts, ix[i], ix[i + 1]);
            }
            i += 2;
        }
    }
    for q in ix[big_end..h.count1_end].as_chunks::<4>().0.iter() {
        let index = (q[0].abs() * 8 + q[1].abs() * 4 + q[2].abs() * 2 + q[3].abs()) as usize;
        if h.count1_b {
            w.put(15 - index as u32, 4);
        } else {
            w.put(QUAD_A_CODES[index] as u32, QUAD_A_LENS[index] as u32);
        }
        for &v in q {
            if v != 0 {
                w.bit(v < 0);
            }
        }
    }
    debug_assert_eq!(w.len() - start, coded.bits() as usize, "counted bits");
}
