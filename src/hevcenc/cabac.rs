//! CABAC encoding (9.3.5, informative in the standard) and the bit counts
//! rate-distortion decisions are made with.

use std::sync::LazyLock;

use crate::hevcdec::cabac::Contexts;
use crate::hevcdec::tables::{RANGE_LPS, TRANS_LPS};

/// One bit in the units of [`Counter::bits`].
pub(super) const ONE: u32 = 1 << 15;

/// Where syntax elements go: the arithmetic coder, or a bit counter.
pub(super) trait Sink {
    /// A context-coded bin.
    fn bin(&mut self, ctx: usize, bin: u32);
    /// `n` bypass bins of `value`, most significant first.
    fn bypass(&mut self, value: u32, n: u32);
    /// A bin of end_of_slice_segment_flag or end_of_subset_one_bit.
    fn terminate(&mut self, bin: u32);
}

fn next_state(s: u8, bin: u32) -> u8 {
    let (state, mps) = (s >> 1, (s & 1) as u32);
    if bin == mps {
        ((state + (state < 62) as u8) << 1) | mps as u8
    } else {
        (TRANS_LPS[state as usize] << 1) | (mps as u8 ^ (state == 0) as u8)
    }
}

/// Bits of a bin by pStateIdx * 2 + valMps and its value, from the
/// probability each state stands for: pLPS = 0.5 * a^state with
/// a = (0.01875 / 0.5)^(1 / 63).
static COST: LazyLock<[[u32; 2]; 128]> = LazyLock::new(|| {
    let a = (0.01875f64 / 0.5).powf(1.0 / 63.0);
    let mut t = [[0u32; 2]; 128];
    for (s, c) in t.iter_mut().enumerate() {
        let (state, mps) = (s >> 1, s & 1);
        let lps = 0.5 * a.powi(state as i32);
        let bits = |p: f64| (-p.log2() * ONE as f64).round() as u32;
        c[mps] = bits(1.0 - lps);
        c[1 - mps] = bits(lps);
    }
    t
});

/// Counts what syntax would cost with the contexts as they adapt.
#[derive(Clone)]
pub(super) struct Counter {
    pub ctx: Contexts,
    /// In 1/32768 bits.
    pub bits: u64,
    cost: &'static [[u32; 2]; 128],
}

impl Counter {
    pub fn new(ctx: Contexts) -> Self {
        Self { ctx, bits: 0, cost: &COST }
    }

    /// What a bin would cost now, contexts left as they are.
    #[inline]
    pub fn cost(&self, ctx: usize, bin: u32) -> u32 {
        self.cost[self.ctx[ctx] as usize][bin as usize]
    }
}

impl Sink for Counter {
    #[inline]
    fn bin(&mut self, ctx: usize, bin: u32) {
        let s = self.ctx[ctx];
        self.bits += self.cost[s as usize][bin as usize] as u64;
        self.ctx[ctx] = next_state(s, bin);
    }

    #[inline]
    fn bypass(&mut self, _value: u32, n: u32) {
        self.bits += (n * ONE) as u64;
    }

    fn terminate(&mut self, _bin: u32) {}
}

/// The arithmetic coder, writing one substream at a time.
pub(super) struct Writer {
    pub ctx: Contexts,
    low: u32,
    range: u32,
    outstanding: u32,
    first: bool,
    out: Vec<u8>,
    acc: u64,
    count: u32,
}

impl Writer {
    pub fn new(ctx: Contexts) -> Self {
        Self { ctx, low: 0, range: 510, outstanding: 0, first: true, out: Vec::new(), acc: 0, count: 0 }
    }

    #[inline]
    fn write(&mut self, bit: u32, n: u32) {
        // `n` copies of `bit`.
        let mut n = n;
        while n > 0 {
            let step = n.min(32);
            self.acc = (self.acc << step) | if bit == 1 { (1u64 << step) - 1 } else { 0 };
            self.count += step;
            n -= step;
            while self.count >= 8 {
                self.count -= 8;
                self.out.push((self.acc >> self.count) as u8);
            }
        }
    }

    #[inline]
    fn put(&mut self, bit: u32) {
        if self.first {
            self.first = false;
        } else {
            self.write(bit, 1);
        }
        if self.outstanding > 0 {
            self.write(1 - bit, self.outstanding);
            self.outstanding = 0;
        }
    }

    #[inline]
    fn renorm(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put(1);
            } else {
                self.low -= 256;
                self.outstanding += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    /// Codes a terminating bin of 1, flushes and pads to the byte: the end
    /// of a substream. Returns its bytes and starts the next one.
    pub fn finish(&mut self) -> Vec<u8> {
        self.range -= 2;
        self.low += self.range;
        self.range = 2;
        self.renorm();
        self.put((self.low >> 9) & 1);
        // The last bit written is the stop or alignment bit.
        self.write((self.low >> 8) & 1, 1);
        self.write(1, 1);
        if self.count > 0 {
            let pad = 8 - self.count;
            self.write(0, pad);
        }
        self.low = 0;
        self.range = 510;
        self.outstanding = 0;
        self.first = true;
        std::mem::take(&mut self.out)
    }
}

impl Sink for Writer {
    #[inline]
    fn bin(&mut self, ctx: usize, bin: u32) {
        let s = self.ctx[ctx];
        let (state, mps) = ((s >> 1) as usize, (s & 1) as u32);
        let lps = RANGE_LPS[state][((self.range >> 6) & 3) as usize] as u32;
        self.range -= lps;
        if bin != mps {
            self.low += self.range;
            self.range = lps;
        }
        self.ctx[ctx] = next_state(s, bin);
        self.renorm();
    }

    fn bypass(&mut self, value: u32, n: u32) {
        for i in (0..n).rev() {
            self.low <<= 1;
            if (value >> i) & 1 == 1 {
                self.low += self.range;
            }
            if self.low >= 1024 {
                self.put(1);
                self.low -= 1024;
            } else if self.low < 512 {
                self.put(0);
            } else {
                self.low -= 512;
                self.outstanding += 1;
            }
        }
    }

    fn terminate(&mut self, bin: u32) {
        debug_assert_eq!(bin, 0, "a terminating 1 goes through finish");
        self.range -= 2;
        self.renorm();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hevcdec::cabac::contexts;

    #[test]
    fn costs_fall_as_the_state_grows() {
        assert_eq!(COST[0][0], ONE);
        assert!(COST[125][1] < COST[2 * 30 + 1][1] && COST[124][1] > 5 * ONE);
    }

    #[test]
    fn matches_the_state_transitions() {
        let mut w = Writer::new(contexts(0, 30));
        let mut c = Counter::new(contexts(0, 30));
        for i in 0..2000u32 {
            let bin = (i * 7 % 5 == 0) as u32;
            w.bin(i as usize % 7, bin);
            c.bin(i as usize % 7, bin);
        }
        assert_eq!(w.ctx, c.ctx);
        assert!(!w.finish().is_empty());
    }
}
