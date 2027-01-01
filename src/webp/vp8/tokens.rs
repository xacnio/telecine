//! DCT token coding (RFC 6386 section 13): the token tree, its contexts, bit costs
//! and probability updates.

use crate::webp::vp8::bool_coder::BoolEncoder;
use crate::webp::vp8::tables::{COEFF_UPDATE_PROBS, DEFAULT_COEFF_PROBS};

pub type CoeffProbs = [[[[u8; 11]; 3]; 8]; 4];
/// Which probabilities a frame header updates.
pub type CoeffFlags = [[[[bool; 11]; 3]; 8]; 4];

/// Block types, the first index of the probability table.
pub const TYPE_Y_AFTER_Y2: usize = 0;
pub const TYPE_Y2: usize = 1;
pub const TYPE_UV: usize = 2;
pub const TYPE_Y_WITH_DC: usize = 3;

/// Band of each scan position.
pub const BANDS: [usize; 16] = [0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7];

/// Extra-bit probabilities of the six size categories, and their smallest values.
pub const CAT_PROBS: [&[u8]; 6] = [
    &[159],
    &[165, 145],
    &[173, 148, 140],
    &[176, 155, 140, 135],
    &[180, 157, 141, 134, 130],
    &[254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129],
];
pub const CAT_BASE: [u32; 6] = [5, 7, 11, 19, 35, 67];

/// Largest magnitude a token can carry.
pub const MAX_LEVEL: u32 = 67 + 2047;

/// Receives the bits of token coding.
pub trait TokenSink {
    /// A tree decision with probability `coeff_probs[t][b][c][node]`.
    fn tree(&mut self, t: usize, b: usize, c: usize, node: usize, bit: bool);
    /// A bit with a fixed probability.
    fn fixed(&mut self, bit: bool, prob: u8);
}

/// Codes one block. `levels` holds the levels in scan order up to the last nonzero one
/// (empty when there is none); coding starts at scan position `first`.
#[inline]
pub fn put_block<S: TokenSink>(s: &mut S, t: usize, ctx: usize, levels: &[i16], first: usize) {
    let n = levels.len();
    let mut c = ctx;
    let mut i = first;
    let mut after_zero = false;
    while i < n {
        let b = BANDS[i];
        if !after_zero {
            s.tree(t, b, c, 0, true);
        }
        let level = levels[i];
        let v = level.unsigned_abs() as u32;
        if v == 0 {
            s.tree(t, b, c, 1, false);
            after_zero = true;
            c = 0;
            i += 1;
            continue;
        }
        s.tree(t, b, c, 1, true);
        put_magnitude(s, t, b, c, v);
        s.fixed(level < 0, 128);
        c = if v == 1 { 1 } else { 2 };
        after_zero = false;
        i += 1;
    }
    if i < 16 {
        s.tree(t, BANDS[i], c, 0, false);
    }
}

#[inline]
fn put_magnitude<S: TokenSink>(s: &mut S, t: usize, b: usize, c: usize, v: u32) {
    if v == 1 {
        s.tree(t, b, c, 2, false);
        return;
    }
    s.tree(t, b, c, 2, true);
    if v <= 4 {
        s.tree(t, b, c, 3, false);
        if v == 2 {
            s.tree(t, b, c, 4, false);
        } else {
            s.tree(t, b, c, 4, true);
            s.tree(t, b, c, 5, v == 4);
        }
        return;
    }
    s.tree(t, b, c, 3, true);
    let cat = if v <= 10 {
        s.tree(t, b, c, 6, false);
        if v <= 6 {
            s.tree(t, b, c, 7, false);
            0
        } else {
            s.tree(t, b, c, 7, true);
            1
        }
    } else {
        s.tree(t, b, c, 6, true);
        if v <= 34 {
            s.tree(t, b, c, 8, false);
            if v <= 18 {
                s.tree(t, b, c, 9, false);
                2
            } else {
                s.tree(t, b, c, 9, true);
                3
            }
        } else {
            s.tree(t, b, c, 8, true);
            if v <= 66 {
                s.tree(t, b, c, 10, false);
                4
            } else {
                s.tree(t, b, c, 10, true);
                5
            }
        }
    };
    let extra = v - CAT_BASE[cat];
    let probs = CAT_PROBS[cat];
    for (k, &p) in probs.iter().enumerate() {
        s.fixed((extra >> (probs.len() - 1 - k)) & 1 == 1, p);
    }
}

/// Writes tokens with a set of probabilities.
pub struct TokenWriter<'a> {
    pub enc: &'a mut BoolEncoder,
    pub probs: &'a CoeffProbs,
}

impl TokenSink for TokenWriter<'_> {
    #[inline]
    fn tree(&mut self, t: usize, b: usize, c: usize, node: usize, bit: bool) {
        self.enc.put(bit, self.probs[t][b][c][node]);
    }
    #[inline]
    fn fixed(&mut self, bit: bool, prob: u8) {
        self.enc.put(bit, prob);
    }
}

/// Zeros and ones seen at each tree decision.
pub type BranchCounts = [[[[[u32; 2]; 11]; 3]; 8]; 4];

/// Counts tree decisions, for choosing probabilities.
pub struct TokenCounter {
    pub counts: Box<BranchCounts>,
}

impl TokenCounter {
    pub fn new() -> Self {
        Self { counts: Box::new([[[[[0; 2]; 11]; 3]; 8]; 4]) }
    }
}

impl TokenSink for TokenCounter {
    #[inline]
    fn tree(&mut self, t: usize, b: usize, c: usize, node: usize, bit: bool) {
        self.counts[t][b][c][node][bit as usize] += 1;
    }
    #[inline]
    fn fixed(&mut self, _bit: bool, _prob: u8) {}
}

/// Cost of coding a zero with probability `p`, in 1/256 bit, for every `p`.
pub fn bit_costs() -> [u16; 257] {
    let mut t = [0u16; 257];
    t[0] = 255 * 16;
    for (p, v) in t.iter_mut().enumerate().skip(1) {
        *v = (-(p as f64 / 256.0).log2() * 256.0).round() as u16;
    }
    t
}

/// Cost of a bit coded with probability `p` of zero.
#[inline]
pub fn cost(costs: &[u16; 257], p: u8, bit: bool) -> u32 {
    if bit { costs[256 - p as usize] as u32 } else { costs[p as usize] as u32 }
}

/// Number of tabulated magnitudes; larger ones add their extra bits on the fly.
const TAB: usize = 68;

/// Token costs for rate estimates.
pub struct TokenCosts {
    /// End of block.
    eob: [[[u32; 3]; 8]; 4],
    /// The "not end of block" branch, skipped right after a zero.
    more: [[[u32; 3]; 8]; 4],
    /// Magnitude 0..TAB-1 including the sign; for TAB-1 without the extra bits.
    value: Box<[[[[u32; TAB]; 3]; 8]; 4]>,
    cat6_bits: [[u32; 2]; 11],
}

impl TokenCosts {
    pub fn new(probs: &CoeffProbs, costs: &[u16; 257]) -> Self {
        let mut eob = [[[0; 3]; 8]; 4];
        let mut more = [[[0; 3]; 8]; 4];
        let mut value = Box::new([[[[0; TAB]; 3]; 8]; 4]);
        for t in 0..4 {
            for b in 0..8 {
                for c in 0..3 {
                    let p = &probs[t][b][c];
                    eob[t][b][c] = cost(costs, p[0], false);
                    more[t][b][c] = cost(costs, p[0], true);
                    for v in 0..TAB as u32 {
                        let mut sink = CostSink { costs, p, total: 0, skip_extra: v == TAB as u32 - 1 };
                        if v == 0 {
                            sink.total = cost(costs, p[1], false);
                        } else {
                            sink.total = cost(costs, p[1], true) + 256;
                            put_magnitude(&mut sink, t, b, c, v);
                        }
                        value[t][b][c][v as usize] = sink.total;
                    }
                }
            }
        }
        let mut cat6_bits = [[0; 2]; 11];
        for (k, &p) in CAT_PROBS[5].iter().enumerate() {
            cat6_bits[k] = [cost(costs, p, false), cost(costs, p, true)];
        }
        Self { eob, more, value, cat6_bits }
    }

    /// End of block at band `b`.
    #[inline]
    pub fn eob(&self, t: usize, b: usize, c: usize) -> u32 {
        self.eob[t][b][c]
    }

    /// The branch saying a token follows, at band `b`.
    #[inline]
    pub fn more(&self, t: usize, b: usize, c: usize) -> u32 {
        self.more[t][b][c]
    }

    /// A token of magnitude `v` (zero included) with its sign and extra bits.
    #[inline]
    pub fn magnitude(&self, t: usize, b: usize, c: usize, v: u32) -> u32 {
        if (v as usize) < TAB - 1 {
            return self.value[t][b][c][v as usize];
        }
        let extra = v - CAT_BASE[5];
        let mut total = self.value[t][b][c][TAB - 1];
        for k in 0..11 {
            total += self.cat6_bits[k][((extra >> (10 - k)) & 1) as usize];
        }
        total
    }

    /// Bits of one block, in 1/256 bit. `levels` as for `put_block`.
    #[inline]
    pub fn block(&self, t: usize, ctx: usize, levels: &[i16], first: usize) -> u32 {
        let n = levels.len();
        if n <= first {
            return self.eob[t][BANDS[first]][ctx];
        }
        let mut c = ctx;
        let mut total = 0;
        let mut after_zero = false;
        for (i, &level) in levels.iter().enumerate().skip(first) {
            let b = BANDS[i];
            if !after_zero {
                total += self.more[t][b][c];
            }
            let v = level.unsigned_abs() as u32;
            total += self.magnitude(t, b, c, v);
            after_zero = v == 0;
            c = if v > 1 { 2 } else { v as usize };
        }
        if n < 16 {
            total += self.eob[t][BANDS[n]][c];
        }
        total
    }
}

struct CostSink<'a> {
    costs: &'a [u16; 257],
    p: &'a [u8; 11],
    total: u32,
    skip_extra: bool,
}

impl TokenSink for CostSink<'_> {
    fn tree(&mut self, _t: usize, _b: usize, _c: usize, node: usize, bit: bool) {
        self.total += cost(self.costs, self.p[node], bit);
    }
    fn fixed(&mut self, bit: bool, prob: u8) {
        if !self.skip_extra {
            self.total += cost(self.costs, prob, bit);
        }
    }
}

/// Picks the probabilities to send: those whose update pays for itself.
/// Returns the probabilities in effect and which of them are sent.
pub fn choose_probs(counter: &TokenCounter, costs: &[u16; 257]) -> (Box<CoeffProbs>, Box<CoeffFlags>) {
    choose_probs_from(counter, costs, &DEFAULT_COEFF_PROBS)
}

/// As `choose_probs`, against the probabilities `current` in effect.
pub fn choose_probs_from(
    counter: &TokenCounter,
    costs: &[u16; 257],
    current: &CoeffProbs,
) -> (Box<CoeffProbs>, Box<CoeffFlags>) {
    let mut probs = Box::new(*current);
    let mut sent = Box::new([[[[false; 11]; 3]; 8]; 4]);
    for t in 0..4 {
        for b in 0..8 {
            for c in 0..3 {
                for n in 0..11 {
                    let [n0, n1] = counter.counts[t][b][c][n];
                    let total = n0 as u64 + n1 as u64;
                    if total == 0 {
                        continue;
                    }
                    let old = current[t][b][c][n];
                    let new = ((n0 as u64 * 256 + total / 2) / total).clamp(1, 255) as u8;
                    if new == old {
                        continue;
                    }
                    let upd = COEFF_UPDATE_PROBS[t][b][c][n];
                    let bits = |p: u8| n0 as u64 * cost(costs, p, false) as u64 + n1 as u64 * cost(costs, p, true) as u64;
                    let keep = bits(old) + cost(costs, upd, false) as u64;
                    let change = bits(new) + cost(costs, upd, true) as u64 + 8 * 256;
                    if change < keep {
                        probs[t][b][c][n] = new;
                        sent[t][b][c][n] = true;
                    }
                }
            }
        }
    }
    (probs, sent)
}

/// Writes the probability update section of the frame header.
pub fn put_prob_updates(enc: &mut BoolEncoder, probs: &CoeffProbs, sent: &CoeffFlags) {
    for t in 0..4 {
        for b in 0..8 {
            for c in 0..3 {
                for n in 0..11 {
                    let s = sent[t][b][c][n];
                    enc.put(s, COEFF_UPDATE_PROBS[t][b][c][n]);
                    if s {
                        enc.put_literal(probs[t][b][c][n] as u32, 8);
                    }
                }
            }
        }
    }
}
