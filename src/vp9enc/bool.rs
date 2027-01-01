//! The boolean (arithmetic) coder, bit costs and the probability deltas of
//! the compressed header.

use std::sync::OnceLock;

use super::tables::INV_MAP_TABLE;

/// Where coded bools go: the real coder, or counts for the next pass.
pub(super) trait Sink {
    /// One bool with a fixed probability (of a zero, out of 256).
    fn put(&mut self, bit: bool, prob: u8);
    /// One bool with the probability `probs[idx]` of the frame context.
    fn put_ctx(&mut self, bit: bool, probs: &[u8], idx: usize);

    fn literal(&mut self, value: u32, bits: u32) {
        for i in (0..bits).rev() {
            self.put((value >> i) & 1 != 0, 128);
        }
    }
}

/// The boolean encoder of the bitstream.
pub(super) struct BoolWriter {
    low: u32,
    range: u32,
    count: i32,
    pub out: Vec<u8>,
}

impl BoolWriter {
    pub fn new() -> Self {
        let mut w = Self { low: 0, range: 255, count: -24, out: Vec::new() };
        // The marker bit the decoder reads first.
        w.put(false, 128);
        w
    }

    /// Pads and returns the bytes.
    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..32 {
            self.put(false, 128);
        }
        // The last byte must not look like a superframe index marker.
        if self.out.last().is_some_and(|b| b & 0xe0 == 0xc0) {
            self.out.push(0);
        }
        self.out
    }
}

impl Sink for BoolWriter {
    #[inline]
    fn put(&mut self, bit: bool, prob: u8) {
        let split = 1 + (((self.range - 1) * prob as u32) >> 8);
        let mut range = split;
        let mut low = self.low;
        if bit {
            low += split;
            range = self.range - split;
        }
        let mut shift = range.leading_zeros() as i32 - 24;
        range <<= shift;
        let mut count = self.count + shift;
        if count >= 0 {
            let offset = shift - count;
            if (low << (offset - 1)) & 0x8000_0000 != 0 {
                // Carry into the bytes already written.
                let mut x = self.out.len();
                while x > 0 && self.out[x - 1] == 0xff {
                    self.out[x - 1] = 0;
                    x -= 1;
                }
                self.out[x - 1] += 1;
            }
            self.out.push((low >> (24 - offset)) as u8);
            low <<= offset;
            shift = count;
            low &= 0xff_ffff;
            count -= 8;
        }
        self.low = low << shift;
        self.count = count;
        self.range = range;
    }

    #[inline]
    fn put_ctx(&mut self, bit: bool, probs: &[u8], idx: usize) {
        self.put(bit, probs[idx]);
    }
}

/// Counts of each context-coded bool, by its index in the frame context.
pub(super) struct Counter {
    pub counts: Vec<[u32; 2]>,
}

impl Counter {
    pub fn new(len: usize) -> Self {
        Self { counts: vec![[0; 2]; len] }
    }
}

impl Sink for Counter {
    #[inline]
    fn put(&mut self, _: bool, _: u8) {}

    #[inline]
    fn put_ctx(&mut self, bit: bool, _: &[u8], idx: usize) {
        self.counts[idx][bit as usize] += 1;
    }
}

/// Sums the cost of what would be coded, in 1/512 bit.
#[derive(Default)]
pub(super) struct CostSink(pub u32);

impl Sink for CostSink {
    #[inline]
    fn put(&mut self, bit: bool, prob: u8) {
        self.0 += cost(bit, prob);
    }

    #[inline]
    fn put_ctx(&mut self, bit: bool, probs: &[u8], idx: usize) {
        self.0 += cost(bit, probs[idx]);
    }
}

/// Bit costs in 1/512 bit: of a zero with the probability `p`, of a one
/// with `256 - p`.
pub(super) fn cost_table() -> &'static [u16; 256] {
    static TABLE: OnceLock<[u16; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u16; 256];
        for (p, c) in t.iter_mut().enumerate().skip(1) {
            *c = (-(p as f64 / 256.0).log2() * 512.0).round() as u16;
        }
        t[0] = t[1];
        t
    })
}

#[inline]
pub(super) fn cost(bit: bool, prob: u8) -> u32 {
    let t = cost_table();
    // Unused slots of the frame context hold zeros.
    let prob = prob.max(1) as usize;
    if bit { t[256 - prob] as u32 } else { t[prob] as u32 }
}

/// Cost in 1/512 bit of coding `counts` with `prob`.
pub(super) fn branch_cost(counts: [u32; 2], prob: u8) -> u64 {
    counts[0] as u64 * cost(false, prob) as u64 + counts[1] as u64 * cost(true, prob) as u64
}

/// The probability of a zero that fits the counts best.
pub(super) fn binary_prob(counts: [u32; 2]) -> u8 {
    let total = counts[0] as u64 + counts[1] as u64;
    if total == 0 {
        return 128;
    }
    ((counts[0] as u64 * 256 + total / 2) / total).clamp(1, 255) as u8
}

fn inv_recenter_nonneg(v: i32, m: i32) -> i32 {
    if v > 2 * m {
        v
    } else if v & 1 != 0 {
        m - ((v + 1) >> 1)
    } else {
        m + (v >> 1)
    }
}

/// The decoder's `inv_remap_prob`.
fn inv_remap_prob(delta: usize, prob: u8) -> u8 {
    let v = INV_MAP_TABLE[delta] as i32;
    let m = prob as i32 - 1;
    if (m << 1) <= 255 {
        (1 + inv_recenter_nonneg(v, m)) as u8
    } else {
        (255 - inv_recenter_nonneg(v, 255 - 1 - m)) as u8
    }
}

/// The delta that turns `old` into `new`, by inverting the decoder's mapping.
fn delta_table() -> &'static [[u8; 256]; 256] {
    static TABLE: OnceLock<Box<[[u8; 256]; 256]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = Box::new([[0u8; 256]; 256]);
        for (old, row) in t.iter_mut().enumerate().skip(1) {
            for delta in 0..255 {
                let new = inv_remap_prob(delta, old as u8);
                row[new as usize] = delta as u8;
            }
        }
        t
    })
}

/// Bits the delta from `old` to `new` takes.
pub(super) fn delta_bits(old: u8, new: u8) -> u32 {
    match delta_table()[old as usize][new as usize] {
        0..16 => 5,
        16..32 => 6,
        32..64 => 8,
        d if d < 64 + 65 => 10,
        _ => 11,
    }
}

/// Writes the delta from `old` to `new` (`update_prob` already written).
pub(super) fn write_delta(w: &mut impl Sink, old: u8, new: u8) {
    let d = delta_table()[old as usize][new as usize] as u32;
    if d < 16 {
        w.literal(0, 1);
        w.literal(d, 4);
    } else if d < 32 {
        w.literal(2, 2);
        w.literal(d - 16, 4);
    } else if d < 64 {
        w.literal(6, 3);
        w.literal(d - 32, 5);
    } else {
        w.literal(7, 3);
        let v = d - 64;
        if v < 65 {
            w.literal(v, 7);
        } else {
            w.literal(65 + ((v - 65) >> 1), 7);
            w.literal((v - 65) & 1, 1);
        }
    }
}

/// The probability of the update flags in the compressed header.
pub(super) const UPDATE_PROB: u8 = 252;

/// The best new probability for `counts` now coded with `old`, if updating
/// saves bits.
pub(super) fn best_update(counts: [u32; 2], old: u8) -> Option<u8> {
    let old_cost = branch_cost(counts, old) as i64;
    let flag = (cost(true, UPDATE_PROB) - cost(false, UPDATE_PROB)) as i64;
    if old_cost <= flag + 5 * 512 {
        return None;
    }
    let target = binary_prob(counts);
    let step: i32 = if target > old { -1 } else { 1 };
    let (mut best, mut best_saving) = (old, 0i64);
    let mut p = target as i32;
    while p != old as i32 {
        let saving = old_cost - branch_cost(counts, p as u8) as i64 - delta_bits(old, p as u8) as i64 * 512 - flag;
        if saving > best_saving {
            best_saving = saving;
            best = p as u8;
        }
        p += step;
    }
    (best != old).then_some(best)
}

/// The best 7-bit motion vector probability update, if it saves bits.
pub(super) fn best_mv_update(counts: [u32; 2], old: u8) -> Option<u8> {
    let new = binary_prob(counts) | 1;
    let flag = (cost(true, UPDATE_PROB) - cost(false, UPDATE_PROB)) as i64;
    let saving = branch_cost(counts, old) as i64 - branch_cost(counts, new) as i64 - 7 * 512 - flag;
    (saving > 0 && new != old).then_some(new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_delta_maps_back() {
        for old in 1..=255u8 {
            for new in (1..=255u8).filter(|&n| n != old) {
                let d = delta_table()[old as usize][new as usize] as usize;
                assert_eq!(inv_remap_prob(d, old), new, "{old} -> {new}");
            }
        }
    }
}
