//! Entropy coding for the encoder: hybrid integer tokens, context
//! clustering, ANS distributions and the ANS stream.
//!
//! The distribution format and the ANS state layout follow libjxl,
//! Copyright (c) the JPEG XL Project Authors, BSD-3-Clause.

use super::bits::Writer;
use super::entropy::{ans_slots, HybridUint, LOG_COUNT_CODE};

/// One value to code in a context.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Token {
    pub(crate) ctx: u32,
    pub(crate) value: u32,
}

impl Token {
    #[inline]
    pub(crate) fn new(ctx: usize, value: u32) -> Self {
        Token { ctx: ctx as u32, value }
    }
}

const RANGE: u32 = 1 << 12;

/// Hybrid integer settings tried for a code.
const CONFIGS: [(u32, u32, u32); 6] = [(4, 2, 0), (4, 1, 0), (4, 1, 1), (5, 2, 0), (2, 0, 0), (0, 0, 0)];

fn log2(v: f64) -> f64 {
    v.log2()
}

/// Bits to code `h` with its own distribution, without the header.
fn entropy(h: &[u64]) -> f64 {
    let n: u64 = h.iter().sum();
    if n == 0 {
        return 0.0;
    }
    let nf = n as f64;
    h.iter().filter(|&&c| c > 0).map(|&c| c as f64 * log2(nf / c as f64)).sum()
}

/// A rough header cost for a distribution.
fn header_guess(h: &[u64]) -> f64 {
    let used = h.iter().filter(|&&c| c > 0).count();
    if used <= 2 { 20.0 } else { 16.0 + 5.0 * h.iter().rposition(|&c| c > 0).unwrap_or(0) as f64 + 3.0 * used as f64 }
}

fn cost(h: &[u64]) -> f64 {
    entropy(h) + header_guess(h)
}

fn add(a: &mut Vec<u64>, b: &[u64]) {
    if a.len() < b.len() {
        a.resize(b.len(), 0);
    }
    for (x, &y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

/// Groups the contexts into at most `max` clusters, returning the cluster
/// of each context.
fn cluster(hists: &[Vec<u64>], max: usize) -> Vec<u8> {
    let totals: Vec<u64> = hists.iter().map(|h| h.iter().sum()).collect();
    let used: Vec<usize> = (0..hists.len()).filter(|&i| totals[i] > 0).collect();
    let mut map = vec![0u8; hists.len()];
    if used.len() <= 1 {
        return map;
    }
    // Seeds: the largest histogram, then the one coded worst by the seeds
    // so far.
    let cross = |h: &[u64], c: &[u64]| -> f64 {
        let n: u64 = c.iter().sum();
        let k = c.len().max(h.len()) as f64;
        let mut bits = 0.0;
        for (i, &v) in h.iter().enumerate() {
            if v > 0 {
                let p = (c.get(i).copied().unwrap_or(0) as f64 + 0.5) / (n as f64 + 0.5 * k);
                bits -= v as f64 * log2(p);
            }
        }
        bits
    };
    let first = *used.iter().max_by_key(|&&i| totals[i]).unwrap();
    let mut seeds = vec![first];
    let mut best: Vec<f64> = used.iter().map(|&i| cross(&hists[i], &hists[first]) - entropy(&hists[i])).collect();
    while seeds.len() < max.min(used.len()) {
        let (k, &gain) = best.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        if gain < 48.0 {
            break;
        }
        let s = used[k];
        seeds.push(s);
        for (j, &i) in used.iter().enumerate() {
            best[j] = best[j].min(cross(&hists[i], &hists[s]) - entropy(&hists[i]));
        }
    }
    let mut groups: Vec<Vec<u64>> = seeds.iter().map(|&s| hists[s].clone()).collect();
    let mut owner = vec![0usize; hists.len()];
    for &i in &used {
        let g = (0..seeds.len())
            .min_by(|&a, &b| cross(&hists[i], &hists[seeds[a]]).total_cmp(&cross(&hists[i], &hists[seeds[b]])))
            .unwrap();
        owner[i] = g;
    }
    for g in groups.iter_mut() {
        g.iter_mut().for_each(|v| *v = 0);
    }
    for &i in &used {
        add(&mut groups[owner[i]], &hists[i]);
    }
    // Merge pairs while that saves bits.
    let mut alive: Vec<bool> = groups.iter().map(|g| g.iter().any(|&v| v > 0)).collect();
    loop {
        let ids: Vec<usize> = (0..groups.len()).filter(|&i| alive[i]).collect();
        let mut pick = None;
        let mut gain_best = 0.0;
        for (a, &i) in ids.iter().enumerate() {
            for &j in &ids[a + 1..] {
                let mut m = groups[i].clone();
                add(&mut m, &groups[j]);
                let gain = cost(&groups[i]) + cost(&groups[j]) - cost(&m);
                if gain > gain_best {
                    gain_best = gain;
                    pick = Some((i, j));
                }
            }
        }
        let Some((i, j)) = pick else { break };
        let gj = std::mem::take(&mut groups[j]);
        add(&mut groups[i], &gj);
        alive[j] = false;
        for o in owner.iter_mut() {
            if *o == j {
                *o = i;
            }
        }
    }
    // Number the clusters in order of first use.
    let mut number = vec![usize::MAX; groups.len()];
    let mut next = 0;
    for i in 0..hists.len() {
        let g = if totals[i] > 0 { owner[i] } else { owner[used[0]] };
        if number[g] == usize::MAX {
            number[g] = next;
            next += 1;
        }
        map[i] = number[g] as u8;
    }
    map
}

/// A distribution over 4096 and how it is written.
#[derive(Clone)]
struct Dist {
    counts: Vec<i32>,
    shape: Shape,
}

#[derive(Clone, Copy)]
enum Shape {
    One(u32),
    Two(u32, u32),
    General(u32),
}

fn var_u8_bits(n: u32) -> u32 {
    if n == 0 { 1 } else { 4 + (31 - n.leading_zeros()) }
}

fn write_var_u8(w: &mut Writer, n: u32) {
    if n == 0 {
        w.bit(false);
    } else {
        let b = 31 - n.leading_zeros();
        w.bit(true);
        w.put(b as u64, 3);
        w.put((n - (1 << b)) as u64, b);
    }
}

/// Code and length for each log count + 1.
fn log_count_codes() -> [(u32, u32); 14] {
    let mut out = [(0u32, 0u32); 14];
    for v in 0..14u8 {
        let i = LOG_COUNT_CODE.iter().position(|e| e[1] == v).unwrap();
        let bits = LOG_COUNT_CODE[i][0] as u32;
        out[v as usize] = ((i as u32) & ((1 << bits) - 1), bits);
    }
    out
}

fn floor_log2(v: u32) -> u32 {
    31 - v.leading_zeros()
}

/// Counts summing to 4096, each used symbol at least 1.
fn normalize(h: &[u64]) -> Vec<i32> {
    let n: u64 = h.iter().sum();
    let mut f: Vec<i32> = h
        .iter()
        .map(|&c| if c == 0 { 0 } else { ((c as u128 * RANGE as u128 / n as u128) as i32).max(1) })
        .collect();
    let mut sum: i32 = f.iter().sum();
    while sum != RANGE as i32 {
        let top = (0..f.len()).max_by_key(|&i| f[i]).unwrap();
        if sum < RANGE as i32 {
            f[top] += RANGE as i32 - sum;
            sum = RANGE as i32;
        } else {
            let cut = (sum - RANGE as i32).min(f[top] - 1);
            if cut == 0 {
                // Take one from every count above one.
                for v in f.iter_mut().filter(|v| **v > 1) {
                    if sum == RANGE as i32 {
                        break;
                    }
                    *v -= 1;
                    sum -= 1;
                }
                continue;
            }
            f[top] -= cut;
            sum -= cut;
        }
    }
    f
}

/// Rounds counts to what `shift` can write, the largest absorbing the rest.
fn quantize(f: &[i32], shift: u32) -> (Vec<i32>, usize) {
    let mut q = vec![0i32; f.len()];
    let mut omit = 0;
    let mut omit_log = -1i32;
    for (i, &v) in f.iter().enumerate() {
        if v == 0 {
            continue;
        }
        let l = floor_log2(v as u32);
        if l as i32 > omit_log {
            omit_log = l as i32;
            omit = i;
        }
        let b = (shift as i32 - ((12 - l as i32) >> 1)).clamp(0, l as i32) as u32;
        q[i] = (v >> (l - b)) << (l - b);
    }
    let rest: i32 = q.iter().enumerate().filter(|&(i, _)| i != omit).map(|(_, &v)| v).sum();
    q[omit] = RANGE as i32 - rest;
    (q, omit)
}

fn general_header_bits(f: &[i32], shift: u32, codes: &[(u32, u32); 14], omit: usize) -> u32 {
    let log = floor_log2(shift + 1);
    let mut bits = 2 + log + (log < 3) as u32 + log + var_u8_bits(f.len() as u32 - 3);
    for (i, &v) in f.iter().enumerate() {
        if v == 0 {
            bits += codes[0].1;
            continue;
        }
        let l = floor_log2(v as u32);
        bits += codes[l as usize + 1].1;
        if i != omit && l > 0 && shift > 0 {
            bits += (shift as i32 - ((12 - l as i32) >> 1)).clamp(0, l as i32) as u32;
        }
    }
    bits
}

impl Dist {
    fn build(h: &[u64], codes: &[(u32, u32); 14]) -> Self {
        let used: Vec<usize> = (0..h.len()).filter(|&i| h[i] > 0).collect();
        match used.len() {
            0 => return Dist { counts: vec![RANGE as i32], shape: Shape::One(0) },
            1 => {
                let mut counts = vec![0; used[0] + 1];
                counts[used[0]] = RANGE as i32;
                return Dist { counts, shape: Shape::One(used[0] as u32) };
            }
            2 => {
                let f = normalize(h);
                let (a, b) = (used[0], used[1]);
                let mut counts = vec![0; b + 1];
                counts[a] = f[a];
                counts[b] = f[b];
                return Dist { counts, shape: Shape::Two(a as u32, b as u32) };
            }
            _ => {}
        }
        let len = used.last().unwrap() + 1;
        let f = normalize(&h[..len]);
        let mut best: Option<(f64, Vec<i32>, u32)> = None;
        for shift in 0..=13 {
            let (q, omit) = quantize(&f, shift);
            if q[omit] <= 0 {
                continue;
            }
            let mut bits = general_header_bits(&f, shift, codes, omit) as f64;
            for (i, &c) in h[..len].iter().enumerate() {
                if c > 0 {
                    bits += c as f64 * (12.0 - log2(q[i] as f64));
                }
            }
            if best.as_ref().is_none_or(|b| bits < b.0) {
                best = Some((bits, q, shift));
            }
        }
        let (_, counts, shift) = best.unwrap();
        Dist { counts, shape: Shape::General(shift) }
    }

    fn write(&self, w: &mut Writer, codes: &[(u32, u32); 14]) {
        match self.shape {
            Shape::One(s) => {
                w.bit(true);
                w.bit(false);
                write_var_u8(w, s);
            }
            Shape::Two(a, b) => {
                w.bit(true);
                w.bit(true);
                write_var_u8(w, a);
                write_var_u8(w, b);
                w.put(self.counts[a as usize] as u64, 12);
            }
            Shape::General(shift) => {
                w.bit(false);
                w.bit(false);
                let log = floor_log2(shift + 1);
                for _ in 0..log {
                    w.bit(true);
                }
                if log < 3 {
                    w.bit(false);
                }
                w.put((shift + 1 - (1 << log)) as u64, log);
                let f = &self.counts;
                write_var_u8(w, f.len() as u32 - 3);
                // The written log counts come from the rounded counts, which
                // keep each count's leading bit; the omitted one is the
                // first of the largest.
                let mut omit = 0;
                let mut omit_log = -1i32;
                let mut logs = Vec::with_capacity(f.len());
                for (i, &v) in f.iter().enumerate() {
                    let l = if v == 0 { -1 } else { floor_log2(v as u32) as i32 };
                    logs.push(l);
                    if l > omit_log {
                        omit_log = l;
                        omit = i;
                    }
                }
                // The omitted count may have grown past its first log; write
                // the log it would have had so it stays the largest.
                for &l in &logs {
                    let (c, n) = codes[(l + 1) as usize];
                    w.put(c as u64, n);
                }
                for (i, &v) in f.iter().enumerate() {
                    let l = logs[i];
                    if i == omit || l <= 0 || shift == 0 {
                        continue;
                    }
                    let b = (shift as i32 - ((12 - l) >> 1)).clamp(0, l) as u32;
                    let m = ((v as u32) - (1 << l)) >> (l as u32 - b);
                    w.put(m as u64, b);
                }
            }
        }
    }
}

/// An entropy code built for a set of tokens.
pub(crate) struct EncCode {
    num_ctx: usize,
    map: Vec<u8>,
    config: HybridUint,
    log_alpha: u32,
    dists: Vec<Dist>,
    /// Per cluster: for each symbol, the ANS slot of each offset.
    slots: Vec<Vec<Vec<u16>>>,
}

fn tokenize(c: &HybridUint, v: u32) -> (u32, u32, u32) {
    c.encode(v)
}

impl EncCode {
    /// Builds a code for `num_ctx` contexts from the tokens it will code.
    pub(crate) fn build(num_ctx: usize, tokens: &[Token], max_clusters: usize) -> Self {
        Self::build_parts(num_ctx, &[tokens], max_clusters)
    }

    /// Builds a code for tokens split in parts, each a stream of its own.
    pub(crate) fn build_parts(num_ctx: usize, parts: &[&[Token]], max_clusters: usize) -> Self {
        let tokens = || parts.iter().flat_map(|p| p.iter());
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let max_clusters = max_clusters.clamp(1, 256);
        // Pick the hybrid integer setting with the fewest estimated bits.
        let mut best: Option<(f64, HybridUint)> = None;
        let sample_step = (total / 200_000).max(1);
        for &(se, msb, lsb) in &CONFIGS {
            let cfg = HybridUint { split_exponent: se, msb_in_token: msb, lsb_in_token: lsb };
            let mut hists = vec![vec![0u64; 0]; num_ctx];
            let mut raw = 0u64;
            for t in tokens().step_by(sample_step) {
                let (tok, _, n) = tokenize(&cfg, t.value);
                let h = &mut hists[t.ctx as usize];
                if h.len() <= tok as usize {
                    h.resize(tok as usize + 1, 0);
                }
                h[tok as usize] += 1;
                raw += n as u64;
            }
            let bits: f64 = hists.iter().map(|h| cost(h)).sum::<f64>() + raw as f64;
            if best.as_ref().is_none_or(|b| bits < b.0) {
                best = Some((bits, cfg));
            }
        }
        let config = best.map_or(HybridUint { split_exponent: 4, msb_in_token: 2, lsb_in_token: 0 }, |b| b.1);
        let mut hists = vec![Vec::<u64>::new(); num_ctx];
        let mut max_tok = 0;
        for t in tokens() {
            let (tok, _, _) = tokenize(&config, t.value);
            max_tok = max_tok.max(tok);
            let h = &mut hists[t.ctx as usize];
            if h.len() <= tok as usize {
                h.resize(tok as usize + 1, 0);
            }
            h[tok as usize] += 1;
        }
        let log_alpha = (32 - max_tok.leading_zeros()).clamp(5, 8);
        let map = cluster(&hists, max_clusters);
        let n = map.iter().map(|&c| c as usize + 1).max().unwrap_or(1);
        let mut merged = vec![Vec::<u64>::new(); n];
        for (i, h) in hists.iter().enumerate() {
            add(&mut merged[map[i] as usize], h);
        }
        let codes = log_count_codes();
        let dists: Vec<Dist> = merged.iter().map(|h| Dist::build(h, &codes)).collect();
        let slots = dists
            .iter()
            .map(|d| {
                let s = ans_slots(&d.counts, log_alpha).expect("a valid distribution");
                let mut per: Vec<Vec<u16>> = d.counts.iter().map(|&c| vec![0u16; c.max(0) as usize]).collect();
                for (slot, &(sym, off)) in s.iter().enumerate() {
                    if let Some(v) = per.get_mut(sym as usize).and_then(|p| p.get_mut(off as usize)) {
                        *v = slot as u16;
                    }
                }
                per
            })
            .collect();
        EncCode { num_ctx, map, config, log_alpha, dists, slots }
    }

    /// Writes the code: no LZ77, the context map, ANS and the distributions.
    pub(crate) fn write(&self, w: &mut Writer) {
        w.bit(false);
        write_context_map(w, &self.map, self.num_ctx);
        w.bit(false);
        w.put((self.log_alpha - 5) as u64, 2);
        let n = self.dists.len();
        let codes = log_count_codes();
        for _ in 0..n {
            write_config(w, &self.config, self.log_alpha);
        }
        for d in &self.dists {
            d.write(w, &codes);
        }
    }

    /// Writes `tokens` as one ANS stream: the final state, then for each
    /// token the renormalisation bits and the raw bits.
    pub(crate) fn write_tokens(&self, w: &mut Writer, tokens: &[Token]) {
        let mut state: u32 = 0x130000;
        let mut chunks: Vec<(u32, bool)> = vec![(0, false); tokens.len()];
        for (i, t) in tokens.iter().enumerate().rev() {
            let (tok, _, _) = tokenize(&self.config, t.value);
            let c = self.map[t.ctx as usize] as usize;
            let f = self.dists[c].counts[tok as usize] as u32;
            debug_assert!(f > 0);
            if (state >> (32 - 12)) >= f {
                chunks[i] = (state & 0xffff, true);
                state >>= 16;
            }
            let slot = self.slots[c][tok as usize][(state % f) as usize] as u32;
            state = ((state / f) << 12) + slot;
        }
        w.put(state as u64, 32);
        for (i, t) in tokens.iter().enumerate() {
            if chunks[i].1 {
                w.put(chunks[i].0 as u64, 16);
            }
            let (_, bits, n) = tokenize(&self.config, t.value);
            if n > 0 {
                w.put(bits as u64, n);
            }
        }
    }

    /// Estimated bits of `tokens` under this code.
    #[allow(dead_code)]
    pub(crate) fn estimate(&self, tokens: &[Token]) -> f64 {
        tokens
            .iter()
            .map(|t| {
                let (tok, _, n) = tokenize(&self.config, t.value);
                let c = self.map[t.ctx as usize] as usize;
                let f = self.dists[c].counts.get(tok as usize).copied().unwrap_or(1).max(1);
                12.0 - (f as f64).log2() + n as f64
            })
            .sum()
    }
}

fn write_config(w: &mut Writer, c: &HybridUint, log_alpha: u32) {
    let bits = |x: u32| 32 - x.leading_zeros();
    w.put(c.split_exponent as u64, bits(log_alpha));
    if c.split_exponent != log_alpha {
        w.put(c.msb_in_token as u64, bits(c.split_exponent));
        w.put(c.lsb_in_token as u64, bits(c.split_exponent - c.msb_in_token));
    }
}

/// Writes a context map, plainly when the clusters are few, else coded.
fn write_context_map(w: &mut Writer, map: &[u8], num: usize) {
    if num <= 1 {
        return;
    }
    let n = map.iter().map(|&c| c as u32 + 1).max().unwrap_or(1);
    let bits = 32 - (n - 1).leading_zeros();
    let simple_bits = 3 + bits as u64 * num as u64;
    let coded = |mtf: bool| -> Writer {
        let mut vals: Vec<u8> = map.to_vec();
        if mtf {
            let mut order: Vec<u8> = (0..=255).collect();
            for v in vals.iter_mut() {
                let i = order.iter().position(|&o| o == *v).unwrap();
                order.remove(i);
                order.insert(0, *v);
                *v = i as u8;
            }
        }
        let tokens: Vec<Token> = vals.iter().map(|&v| Token::new(0, v as u32)).collect();
        let code = EncCode::build(1, &tokens, 1);
        let mut cw = Writer::new();
        cw.bit(false);
        cw.bit(mtf);
        code.write(&mut cw);
        code.write_tokens(&mut cw, &tokens);
        cw
    };
    let mut best: Option<Writer> = None;
    if bits <= 3 {
        let mut sw = Writer::new();
        sw.bit(true);
        sw.put(bits as u64, 2);
        for &c in map {
            sw.put(c as u64, bits);
        }
        debug_assert_eq!(sw.bits_written(), simple_bits);
        best = Some(sw);
    }
    for mtf in [false, true] {
        let c = coded(mtf);
        if best.as_ref().is_none_or(|b| c.bits_written() < b.bits_written()) {
            best = Some(c);
        }
    }
    w.append(&best.unwrap());
}

#[cfg(test)]
mod tests {
    use super::super::bits::Bits;
    use super::super::entropy::{Code, Reader};
    use super::*;

    fn round_trip(num_ctx: usize, tokens: &[Token]) {
        let code = EncCode::build(num_ctx, tokens, 16);
        let mut w = Writer::new();
        code.write(&mut w);
        code.write_tokens(&mut w, tokens);
        let bytes = w.finish();
        let mut br = Bits::new(&bytes);
        let dec = Code::read(&mut br, num_ctx).unwrap();
        let mut r = Reader::new(&dec, &mut br);
        for t in tokens {
            assert_eq!(r.read(&mut br, t.ctx as usize), t.value);
        }
        r.finish().unwrap();
        br.check().unwrap();
    }

    #[test]
    fn ans_round_trips() {
        let mut seed = 1u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        round_trip(1, &[Token::new(0, 5)]);
        round_trip(3, &[]);
        let two: Vec<Token> = (0..500).map(|i| Token::new(0, (i % 3 == 0) as u32 * 7)).collect();
        round_trip(1, &two);
        for num_ctx in [1usize, 4, 40, 300] {
            let tokens: Vec<Token> = (0..20000)
                .map(|_| {
                    let ctx = rnd() as usize % num_ctx;
                    let mag = rnd() % (1 + (ctx as u32 % 9) * 3);
                    let v = if rnd() % 50 == 0 { rnd() } else { mag * mag };
                    Token::new(ctx, v)
                })
                .collect();
            round_trip(num_ctx, &tokens);
        }
    }
}
