//! The symbol encoder: the arithmetic coder of tile data, the inverse of
//! the symbol decoder of the specification (section 8.2) with the same CDF
//! adaptation, and what counts the bits symbols would take.

/// Where the tile syntax goes: coded, counted, or only adapting the CDFs.
pub(super) trait Writer {
    /// Symbol `s` of the N-ary `cdf` (N values then the counter).
    fn symbol(&mut self, s: usize, cdf: &mut [u16]);
    /// A bit of even probability, `read_bool( )`.
    fn bool(&mut self, bit: bool);
    /// The `L(n)` descriptor, most significant bit first.
    fn literal(&mut self, n: u32, v: u32) {
        for i in (0..n).rev() {
            self.bool(v >> i & 1 == 1);
        }
    }
}

/// The adaptation of the symbol decoding process.
#[inline]
fn adapt(s: usize, cdf: &mut [u16]) {
    let n = cdf.len() - 1;
    let count = cdf[n];
    if n == 2 {
        let rate = 4 + u32::from(count > 15) + u32::from(count > 31);
        if s == 1 {
            cdf[0] -= cdf[0] >> rate;
        } else {
            cdf[0] += (32768 - cdf[0]) >> rate;
        }
    } else {
        let rate = 3 + u32::from(count > 15) + u32::from(count > 31) + if n > 3 { 2 } else { 1 };
        for (i, p) in cdf[..n - 1].iter_mut().enumerate() {
            if i < s {
                *p -= *p >> rate;
            } else {
                *p += (32768 - *p) >> rate;
            }
        }
    }
    cdf[n] = count + u16::from(count < 32);
}

/// Codes tile data. The interval's low end is kept as the bits written so
/// far and a window of the bits below them; `bits` counts the window.
pub(super) struct Encoder {
    out: Vec<u8>,
    low: u64,
    rng: u32,
    bits: u32,
}

impl Encoder {
    pub fn new() -> Self {
        Self { out: Vec::new(), low: 0, rng: 1 << 15, bits: 15 }
    }

    /// Codes the part of the interval `[rng - prev, rng - cur)` above its low end.
    #[inline]
    fn code(&mut self, prev: u32, cur: u32) {
        self.low += u64::from(self.rng - prev);
        self.carry();
        let rng = prev - cur;
        let d = rng.leading_zeros() - 16;
        self.rng = rng << d;
        self.low <<= d;
        self.bits += d;
        while self.bits >= 24 {
            self.bits -= 8;
            self.out.push((self.low >> self.bits) as u8);
            self.low &= (1 << self.bits) - 1;
        }
    }

    /// Moves a carry out of the window into the bytes written.
    #[inline]
    fn carry(&mut self) {
        if self.low >> self.bits != 0 {
            self.low &= (1 << self.bits) - 1;
            for b in self.out.iter_mut().rev() {
                *b = b.wrapping_add(1);
                if *b != 0 {
                    break;
                }
            }
        }
    }

    /// The tile data: enough bits to pick a value in the final interval,
    /// then the trailing one bit `exit_symbol( )` looks for, and zeros.
    pub fn finish(mut self) -> Vec<u8> {
        // The first value at or above the low end whose bits below the
        // trailing one are all zero.
        let half = 1u64 << 14;
        let k = if self.low <= half { 0 } else { (self.low - half).div_ceil(1 << 15) };
        self.low = k * (1 << 15) + half;
        self.carry();
        // The window's bits down to the trailing one.
        let mut n = self.bits - 14;
        let mut v = self.low >> 14;
        while n >= 8 {
            n -= 8;
            self.out.push((v >> n) as u8);
            v &= (1 << n) - 1;
        }
        if n > 0 {
            self.out.push((v << (8 - n)) as u8);
        }
        self.out
    }
}

impl Writer for Encoder {
    #[inline]
    fn symbol(&mut self, s: usize, cdf: &mut [u16]) {
        let n = cdf.len() - 1;
        let r = self.rng >> 8;
        let bound = |i: usize| ((r * ((32768 - u32::from(cdf[i])) >> 6)) >> 1) + 4 * (n - i - 1) as u32;
        let prev = if s == 0 { self.rng } else { bound(s - 1) };
        let cur = if s + 1 == n { 0 } else { bound(s) };
        self.code(prev, cur);
        adapt(s, cdf);
    }

    #[inline]
    fn bool(&mut self, bit: bool) {
        let v = ((self.rng >> 8) << 7) + 4;
        if bit { self.code(v, 0) } else { self.code(self.rng, v) }
    }
}

/// Bits in 1/256ths for each probability in steps of 1/2048.
static COST: std::sync::LazyLock<[u16; 2049]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|i| {
        let p = i.max(1) as f64 / 2048.0;
        (-p.log2() * 256.0).round().min(65535.0) as u16
    })
});

/// The cost of a probability out of 32768, in 1/256 bits.
#[inline]
pub(super) fn cost_of(p: u32) -> u32 {
    COST[(p as usize + 8) >> 4] as u32
}

/// Counts the bits symbols take with CDFs that don't adapt.
#[derive(Default)]
pub(super) struct Counter {
    /// In 1/256 bits.
    pub bits: u32,
}

impl Writer for Counter {
    #[inline]
    fn symbol(&mut self, s: usize, cdf: &mut [u16]) {
        let hi = u32::from(cdf[s]);
        let lo = if s == 0 { 0 } else { u32::from(cdf[s - 1]) };
        self.bits += cost_of(hi - lo);
    }

    #[inline]
    fn bool(&mut self, _bit: bool) {
        self.bits += 256;
    }

    fn literal(&mut self, n: u32, _v: u32) {
        self.bits += 256 * n;
    }
}

/// Only adapts the CDFs, as coding the symbols would.
pub(super) struct Adapter;

impl Writer for Adapter {
    #[inline]
    fn symbol(&mut self, s: usize, cdf: &mut [u16]) {
        adapt(s, cdf);
    }

    #[inline]
    fn bool(&mut self, _bit: bool) {}

    fn literal(&mut self, _n: u32, _v: u32) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::av1dec::msac::Msac;

    /// Random symbols of every alphabet size, bools and literals come back
    /// through the decoder, with the same adaptation, and the data ends as
    /// `exit_symbol( )` wants.
    #[test]
    fn decoder_reads_it_back() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..200 {
            let count = 1 + (next() % 3000) as usize;
            let mut cdfs: Vec<Vec<u16>> = (2..=16)
                .map(|n| {
                    let mut c: Vec<u16> = (1..=n).map(|i| (i * 32768 / n) as u16).collect();
                    c.push(0);
                    c
                })
                .collect();
            let mut dec_cdfs = cdfs.clone();
            let mut ops = Vec::new();
            let mut enc = Encoder::new();
            for _ in 0..count {
                let kind = (next() % 18) as usize;
                if kind < 15 {
                    let n = kind + 2;
                    // Skewed symbols so the CDFs move.
                    let s = ((next() % (n as u64 * n as u64)) as f64).sqrt() as usize % n;
                    let s = if round % 2 == 0 { s } else { n - 1 - s };
                    enc.symbol(s, &mut cdfs[kind]);
                    ops.push((kind, s as u32));
                } else if kind == 15 {
                    let b = next() & 1;
                    enc.bool(b == 1);
                    ops.push((15, b as u32));
                } else {
                    let v = (next() & 0xfff) as u32;
                    enc.literal(12, v);
                    ops.push((16, v));
                }
            }
            let data = enc.finish();
            let mut ms = Msac::new(&data, false);
            for &(kind, v) in &ops {
                let got = match kind {
                    15 => ms.bool() as u32,
                    16 => ms.literal(12),
                    _ => ms.symbol(&mut dec_cdfs[kind]) as u32,
                };
                assert_eq!(got, v, "round {round}");
            }
            assert!(ms.exit_symbol(), "round {round}: padding");
            assert_eq!(cdfs, dec_cdfs);
        }
    }
}
