//! The symbol decoder (specification section 8.2): the arithmetic decoder
//! that reads the tile data, with the adaptation of the CDFs.
//!
//! The decoder keeps `SymbolValue` in the top 16 bits of a 64-bit window
//! and the next bits of the tile, inverted, below it, so that renormalizing
//! is a shift and the bytes are read several at a time.

#![allow(dead_code)]

/// `EC_PROB_SHIFT`.
const EC_PROB_SHIFT: u32 = 6;
/// `EC_MIN_PROB`.
const EC_MIN_PROB: u32 = 4;

/// The symbol decoder over the data of one tile.
pub(crate) struct Msac<'a> {
    data: &'a [u8],
    /// Next byte of `data` to load.
    pos: usize,
    /// Zero bytes loaded past the end of `data`.
    pad: usize,
    /// `SymbolValue` in bits 63..48, then `cnt` more bits of the tile,
    /// inverted.
    dif: u64,
    /// `SymbolRange`.
    rng: u32,
    /// Valid bits of `dif` below bit 48.
    cnt: i32,
    /// `disable_cdf_update` is 0.
    update: bool,
}

impl<'a> Msac<'a> {
    /// `init_symbol( sz )` over the `sz` bytes of a tile. Reads past the end
    /// of `data` give zero bits.
    pub fn new(data: &'a [u8], disable_cdf_update: bool) -> Msac<'a> {
        let mut s = Msac { data, pos: 0, pad: 0, dif: 0, rng: 1 << 15, cnt: -15, update: !disable_cdf_update };
        s.refill();
        s
    }

    /// Fills the window below `SymbolValue` with whole bytes.
    #[inline]
    fn refill(&mut self) {
        // The next byte goes to bits c + 7..c.
        let mut c = 40 - self.cnt;
        if let Some(b) = self.data.get(self.pos..self.pos + 8) {
            let v = !u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            let n = (c >> 3) + 1;
            self.dif |= (v >> (64 - 8 * n)) << (c & 7);
            self.pos += n as usize;
            self.cnt += 8 * n;
        } else {
            while c >= 0 {
                let b = match self.data.get(self.pos) {
                    Some(&b) => {
                        self.pos += 1;
                        b
                    }
                    None => {
                        self.pad += 1;
                        0
                    }
                };
                self.dif |= u64::from(!b) << c;
                self.cnt += 8;
                c -= 8;
            }
        }
    }

    /// Makes the range 15 bits again, shifting new bits into the value.
    #[inline(always)]
    fn renorm(&mut self, rng: u32) {
        let d = rng.leading_zeros() - 16;
        self.rng = rng << d;
        self.dif <<= d;
        self.cnt -= d as i32;
        if self.cnt < 16 {
            self.refill();
        }
    }

    /// `read_symbol( cdf )`: `cdf` holds N cumulative values (the last one
    /// 32768) then the adaptation counter, so N is `cdf.len() - 1`. The CDF
    /// adapts unless `disable_cdf_update` is 1.
    #[inline]
    pub fn symbol(&mut self, cdf: &mut [u16]) -> usize {
        let n = cdf.len() - 1;
        let c = (self.dif >> 48) as u32;
        let r = self.rng >> 8;
        if n == 2 {
            let v = ((r * ((32768 - u32::from(cdf[0])) >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
            let bit = c < v;
            if bit {
                self.renorm(v);
            } else {
                self.dif -= u64::from(v) << 48;
                self.renorm(self.rng - v);
            }
            if self.update {
                let count = cdf[2];
                let rate = 4 + u32::from(count > 15) + u32::from(count > 31);
                if bit {
                    cdf[0] -= cdf[0] >> rate;
                } else {
                    cdf[0] += (32768 - cdf[0]) >> rate;
                }
                cdf[2] = count + u16::from(count < 32);
            }
            return bit as usize;
        }
        let mut sym = 0;
        let mut prev = self.rng;
        let mut cur = 0;
        while sym + 1 < n {
            let f = (32768 - u32::from(cdf[sym])) >> EC_PROB_SHIFT;
            let v = ((r * f) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB * (n - sym - 1) as u32;
            if c >= v {
                cur = v;
                break;
            }
            prev = v;
            sym += 1;
        }
        self.dif -= u64::from(cur) << 48;
        self.renorm(prev - cur);
        if self.update {
            let count = cdf[n];
            let rate = 3 + u32::from(count > 15) + u32::from(count > 31) + if n > 3 { 2 } else { 1 };
            for (i, p) in cdf[..n - 1].iter_mut().enumerate() {
                if i < sym {
                    *p -= *p >> rate;
                } else {
                    *p += (32768 - *p) >> rate;
                }
            }
            cdf[n] = count + u16::from(count < 32);
        }
        sym
    }

    /// `read_bool( )`: a bit of even probability.
    #[inline]
    pub fn bool(&mut self) -> bool {
        let v = ((self.rng >> 8) << 7) + EC_MIN_PROB;
        let c = (self.dif >> 48) as u32;
        let bit = c < v;
        if bit {
            self.renorm(v);
        } else {
            self.dif -= u64::from(v) << 48;
            self.renorm(self.rng - v);
        }
        bit
    }

    /// `read_literal( n )`, the `L(n)` descriptor: n bits, the most
    /// significant first (n <= 32).
    #[inline]
    pub fn literal(&mut self, n: u32) -> u32 {
        let mut x = 0u32;
        for _ in 0..n {
            x = (x << 1) | u32::from(self.bool());
        }
        x
    }

    /// The `NS(n)` descriptor in tile data: a value in 0..n (0 when n is 0).
    pub fn ns(&mut self, n: u32) -> u32 {
        if n <= 1 {
            return 0;
        }
        let w = 32 - n.leading_zeros();
        let m = (1u32 << w) - n;
        let v = self.literal(w - 1);
        if v < m {
            return v;
        }
        let extra = self.literal(1);
        (v << 1) - m + extra
    }

    /// Bits the decoding process has read so far, counted from the start of
    /// the tile and including the zero bits past its end.
    fn bits_read(&self) -> i64 {
        8 * (self.pos + self.pad) as i64 - i64::from(self.cnt)
    }

    /// `SymbolMaxBits`: bits of the tile not read yet (negative once the
    /// padding is being read).
    pub fn symbol_max_bits(&self) -> i64 {
        8 * self.data.len() as i64 - self.bits_read()
    }

    /// The checks of `exit_symbol( )`: whether the tile ends as a conforming
    /// bitstream ends it (`SymbolMaxBits` >= -14, a 1 bit at the trailing
    /// bit position and zero bits after it). Decoding does not depend on it.
    pub fn exit_symbol(&self) -> bool {
        if self.symbol_max_bits() < -14 {
            return false;
        }
        let trailing = self.bits_read() - 15;
        let end = 8 * self.data.len() as i64;
        if trailing < 0 || trailing >= end {
            return false;
        }
        let bit = |p: i64| (self.data[(p >> 3) as usize] >> (7 - (p & 7))) & 1;
        bit(trailing) == 1 && (trailing + 1..end).all(|p| bit(p) == 0)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::needless_range_loop)]

    use super::*;

    /// The specification's decoder, one bit at a time.
    struct Spec<'a> {
        data: &'a [u8],
        bitpos: usize,
        value: u32,
        range: u32,
        max_bits: i64,
        update: bool,
    }

    impl<'a> Spec<'a> {
        fn f(&mut self, n: u32) -> u32 {
            let mut x = 0;
            for _ in 0..n {
                let byte = self.data.get(self.bitpos >> 3).copied().unwrap_or(0);
                x = 2 * x + u32::from((byte >> (7 - (self.bitpos & 7))) & 1);
                self.bitpos += 1;
            }
            x
        }

        fn new(data: &'a [u8], disable: bool) -> Self {
            let sz = data.len() as i64;
            let mut s = Spec { data, bitpos: 0, value: 0, range: 1 << 15, max_bits: 8 * sz - 15, update: !disable };
            let num_bits = (sz * 8).min(15) as u32;
            let buf = s.f(num_bits);
            let padded = buf << (15 - num_bits);
            s.value = ((1 << 15) - 1) ^ padded;
            s
        }

        fn symbol(&mut self, cdf: &mut [u16]) -> usize {
            let n = cdf.len() - 1;
            let mut cur = self.range;
            let mut symbol: i32 = -1;
            let mut prev;
            loop {
                symbol += 1;
                prev = cur;
                let f = (1 << 15) - u32::from(cdf[symbol as usize]);
                cur = ((self.range >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
                cur += EC_MIN_PROB * (n as u32 - symbol as u32 - 1);
                if self.value >= cur {
                    break;
                }
            }
            self.range = prev - cur;
            self.value -= cur;
            let bits = 15 - (31 - self.range.leading_zeros());
            self.range <<= bits;
            let num_bits = (bits as i64).min(self.max_bits.max(0)) as u32;
            let new_data = self.f(num_bits);
            let padded = new_data << (bits - num_bits);
            self.value = padded ^ (((self.value + 1) << bits) - 1);
            self.max_bits -= i64::from(bits);
            let symbol = symbol as usize;
            if self.update {
                let c = cdf[n];
                let rate = 3 + u32::from(c > 15) + u32::from(c > 31) + (31 - (n as u32).leading_zeros()).min(2);
                let mut tmp = 0u32;
                for i in 0..n - 1 {
                    if i == symbol {
                        tmp = 1 << 15;
                    }
                    let v = u32::from(cdf[i]);
                    cdf[i] = if tmp < v { v - ((v - tmp) >> rate) } else { v + ((tmp - v) >> rate) } as u16;
                }
                cdf[n] += u16::from(cdf[n] < 32);
            }
            symbol
        }

        fn bool(&mut self) -> bool {
            let mut cdf = [1 << 14, 1 << 15, 0];
            self.symbol(&mut cdf) == 1
        }
    }

    /// A small xorshift generator.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn random_cdf(rng: &mut Rng, n: usize) -> Vec<u16> {
        let mut v: Vec<u16> = (0..n - 1).map(|_| rng.below(32769) as u16).collect();
        v.sort();
        v.push(32768);
        v.push(rng.below(33) as u16);
        v
    }

    #[test]
    fn matches_spec_decoder() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for round in 0..300 {
            let len = rng.below(if round % 3 == 0 { 4 } else { 200 }) as usize;
            let data: Vec<u8> = (0..len)
                .map(|_| if round % 5 == 0 { 0xFF } else if round % 7 == 0 { 0 } else { rng.next() as u8 })
                .collect();
            let disable = round % 4 == 3;
            let mut fast = Msac::new(&data, disable);
            let mut spec = Spec::new(&data, disable);
            let mut cdfs: Vec<Vec<u16>> = (2..=16).map(|n| random_cdf(&mut rng, n)).collect();
            let mut cdfs2 = cdfs.clone();
            for _ in 0..600 {
                match rng.below(4) {
                    0 => assert_eq!(fast.bool(), spec.bool()),
                    1 => {
                        let n = rng.below(20) as u32;
                        let mut x = 0;
                        for _ in 0..n {
                            x = (x << 1) | u32::from(spec.bool());
                        }
                        assert_eq!(fast.literal(n), x);
                    }
                    _ => {
                        let k = rng.below(cdfs.len() as u64) as usize;
                        assert_eq!(fast.symbol(&mut cdfs[k]), spec.symbol(&mut cdfs2[k]));
                        assert_eq!(cdfs[k], cdfs2[k]);
                    }
                }
                assert_eq!(fast.symbol_max_bits(), spec.max_bits);
                assert_eq!((fast.dif >> 48) as u32, spec.value);
                assert_eq!(fast.rng, spec.range);
            }
        }
    }

    #[test]
    fn literal_of_zero_data() {
        // With zero data the value is all ones below the range: every
        // bool is 0 while the range is at least 2^15.
        let data = [0u8; 16];
        let mut d = Msac::new(&data, false);
        assert_eq!(d.literal(16), 0);
        let mut e = Msac::new(&[], false);
        assert_eq!(e.literal(32), 0);
        assert_eq!(e.ns(5), 0);
    }

    #[test]
    fn adaptation_formula() {
        // One symbol 1 out of 3 from a fresh CDF: rate = 3 + 0 + 0 + 1 = 4.
        let data = [0x55u8; 8];
        let mut d = Msac::new(&data, false);
        let mut cdf = [10000u16, 20000, 32768, 0];
        let s = d.symbol(&mut cdf);
        let mut want = [10000u16, 20000, 32768, 1];
        for (i, p) in want[..2].iter_mut().enumerate() {
            if i < s {
                *p -= *p >> 4;
            } else {
                *p += (32768 - *p) >> 4;
            }
        }
        assert_eq!(cdf, want);
        let mut d = Msac::new(&data, true);
        let mut cdf = [10000u16, 20000, 32768, 0];
        d.symbol(&mut cdf);
        assert_eq!(cdf, [10000, 20000, 32768, 0]);
    }

    /// An encoder written from the decoder's arithmetic: it keeps the lower
    /// end of the interval of the (inverted) code value as a bit string.
    struct Enc {
        /// Bits of the inverted code value; bit 0 is the implicit leading 0.
        low: Vec<u8>,
        /// Position of the 16-bit window in `low`.
        at: usize,
        rng: u32,
    }

    impl Enc {
        fn new() -> Self {
            Enc { low: vec![0; 16], at: 0, rng: 1 << 15 }
        }

        fn add(&mut self, v: u32) {
            let mut carry = v;
            let mut i = self.at + 15;
            loop {
                let s = u32::from(self.low[i]) + (carry & 1);
                self.low[i] = (s & 1) as u8;
                carry = (carry >> 1) + (s >> 1);
                if carry == 0 {
                    break;
                }
                i -= 1;
            }
        }

        fn encode(&mut self, cdf: &[u16], sym: usize) {
            let n = cdf.len() - 1;
            let bound = |s: usize, rng: u32| {
                if s == usize::MAX {
                    return rng;
                }
                let f = (32768 - u32::from(cdf[s])) >> EC_PROB_SHIFT;
                (((rng >> 8) * f) >> 1) + EC_MIN_PROB * (n - s - 1) as u32
            };
            let cur = bound(sym, self.rng);
            let prev = bound(sym.wrapping_sub(1), self.rng);
            self.add(cur);
            let r = prev - cur;
            let d = r.leading_zeros() - 16;
            self.rng = r << d;
            self.at += d as usize;
            self.low.resize(self.at + 16, 0);
        }

        fn finish(mut self) -> Vec<u8> {
            self.add(1 << 14);
            let bits = &self.low[1..];
            let mut out = vec![0u8; bits.len().div_ceil(8)];
            for (i, &b) in bits.iter().enumerate() {
                out[i >> 3] |= (1 - b) << (7 - (i & 7));
            }
            out
        }
    }

    #[test]
    fn round_trip() {
        let mut rng = Rng(77);
        for _ in 0..50 {
            let mut cdfs: Vec<Vec<u16>> = (2..=16).map(|n| random_cdf(&mut rng, n)).collect();
            let start = cdfs.clone();
            let mut enc = Enc::new();
            let mut syms = Vec::new();
            for _ in 0..300 {
                let k = rng.below(cdfs.len() as u64) as usize;
                let n = cdfs[k].len() - 1;
                // Only symbols the CDF gives room to.
                let s = loop {
                    let s = rng.below(n as u64) as usize;
                    let lo = if s == 0 { 0 } else { cdfs[k][s - 1] };
                    if cdfs[k][s] > lo || s == n - 1 {
                        break s;
                    }
                };
                enc.encode(&cdfs[k], s);
                // Adapt as the decoder does.
                let c = &mut cdfs[k];
                let cnt = c[n];
                let rate = 3 + u32::from(cnt > 15) + u32::from(cnt > 31) + (31 - (n as u32).leading_zeros()).min(2);
                for i in 0..n - 1 {
                    if i < s {
                        c[i] -= c[i] >> rate;
                    } else {
                        c[i] += (32768 - c[i]) >> rate;
                    }
                }
                c[n] += u16::from(cnt < 32);
                syms.push((k, s));
            }
            let data = enc.finish();
            let mut dec = Msac::new(&data, false);
            let mut cdfs = start;
            for &(k, s) in &syms {
                assert_eq!(dec.symbol(&mut cdfs[k]), s);
            }
        }
    }

    #[test]
    fn ns_values() {
        // NS(5): w = 3, m = 3; v = L(2) < 3 gives v, else (v << 1) - 3 + L(1).
        let mut rng = Rng(5);
        for _ in 0..50 {
            let data: Vec<u8> = (0..16).map(|_| rng.next() as u8).collect();
            let mut a = Msac::new(&data, false);
            let mut b = Msac::new(&data, false);
            let v = b.literal(2);
            let want = if v < 3 { v } else { (v << 1) - 3 + b.literal(1) };
            assert_eq!(a.ns(5), want);
            assert!(want < 5);
        }
    }

    #[test]
    fn exit_checks_padding() {
        // Nothing decoded: the trailing one bit is the first bit.
        assert!(Msac::new(&[0x80], false).exit_symbol());
        assert!(Msac::new(&[0x80, 0], false).exit_symbol());
        assert!(!Msac::new(&[0x40], false).exit_symbol());
        assert!(!Msac::new(&[0x80, 1], false).exit_symbol());
        assert!(!Msac::new(&[], false).exit_symbol());
    }
}
