//! Bit reading and writing, least significant bit first, and the field
//! encodings of the headers: U32 selectors, U64, F16 and enums.

use super::{bad, Res};

/// Reads bits from a byte slice. Reading past the end gives zero bits and
/// marks the reader as overrun; callers check with [`Bits::check`] at the
/// end of each section rather than after every read.
#[derive(Clone)]
pub(crate) struct Bits<'a> {
    data: &'a [u8],
    /// Next byte to load into `buf`.
    next: usize,
    buf: u64,
    /// Valid bits in `buf`.
    avail: u32,
    /// Bits handed out so far, past the end included.
    used: u64,
}

impl<'a> Bits<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Bits { data, next: 0, buf: 0, avail: 0, used: 0 }
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.avail > 56 {
            return;
        }
        if let Some(chunk) = self.data.get(self.next..self.next + 8) {
            let word = u64::from_le_bytes(chunk.try_into().unwrap());
            self.buf |= word << self.avail;
            let bytes = (63 - self.avail) >> 3;
            self.next += bytes as usize;
            self.avail += bytes * 8;
        } else {
            while self.avail <= 56 {
                let Some(&b) = self.data.get(self.next) else {
                    return;
                };
                self.buf |= (b as u64) << self.avail;
                self.next += 1;
                self.avail += 8;
            }
        }
    }

    /// The next `n` bits (at most 32) without taking them.
    #[inline(always)]
    pub(crate) fn peek(&mut self, n: u32) -> u32 {
        self.refill();
        (self.buf & ((1u64 << n) - 1)) as u32
    }

    #[inline(always)]
    pub(crate) fn skip(&mut self, n: u32) {
        self.used += n as u64;
        if n <= self.avail {
            self.buf >>= n;
            self.avail -= n;
        } else {
            self.buf = 0;
            self.avail = 0;
        }
    }

    /// `n` bits, at most 32.
    #[inline(always)]
    pub(crate) fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek(n);
        self.skip(n);
        v
    }

    #[inline(always)]
    pub(crate) fn bit(&mut self) -> bool {
        self.read(1) != 0
    }

    /// Bits taken so far.
    pub(crate) fn position(&self) -> u64 {
        self.used
    }

    /// Whether more bits were read than the data holds.
    pub(crate) fn overrun(&self) -> bool {
        self.used > self.data.len() as u64 * 8
    }

    pub(crate) fn check(&self) -> Res<()> {
        if self.overrun() { Err(bad("the data ends early")) } else { Ok(()) }
    }

    /// Skips to the next byte boundary.
    pub(crate) fn align(&mut self) {
        let pad = ((8 - (self.used & 7)) & 7) as u32;
        self.read(pad);
    }

    /// Skips `n` bits, which may be many.
    pub(crate) fn skip_long(&mut self, mut n: u64) {
        let buffered = n.min(self.avail as u64) as u32;
        self.skip(buffered);
        n -= buffered as u64;
        if n == 0 {
            return;
        }
        // The buffer is empty: jump over whole bytes.
        let bytes = n / 8;
        self.next = self.next.saturating_add(bytes as usize).min(self.data.len());
        self.used += bytes * 8;
        self.read((n % 8) as u32);
    }

    /// One of four distributions, chosen by two bits.
    #[inline]
    pub(crate) fn u32(&mut self, d: [U; 4]) -> u32 {
        match d[self.read(2) as usize] {
            U::Val(v) => v,
            U::Bits(n, off) => self.read(n).wrapping_add(off),
        }
    }

    pub(crate) fn u64(&mut self) -> u64 {
        match self.read(2) {
            0 => 0,
            1 => 1 + self.read(4) as u64,
            2 => 17 + self.read(8) as u64,
            _ => {
                let mut value = self.read(12) as u64;
                let mut shift = 12;
                while self.bit() {
                    if shift == 60 {
                        value |= (self.read(4) as u64) << shift;
                        break;
                    }
                    value |= (self.read(8) as u64) << shift;
                    shift += 8;
                }
                value
            }
        }
    }

    pub(crate) fn f16(&mut self) -> Res<f32> {
        let v = self.read(16);
        let sign = if v & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = (v >> 10) & 0x1f;
        let mant = (v & 0x3ff) as f32;
        if exp == 0x1f {
            return Err(bad("a float that is not finite"));
        }
        Ok(sign
            * if exp == 0 {
                mant / 1024.0 / 16384.0
            } else {
                (1.0 + mant / 1024.0) * 2f32.powi(exp as i32 - 15)
            })
    }

    pub(crate) fn enumeration(&mut self) -> u32 {
        self.u32([U::Val(0), U::Val(1), U::Bits(4, 2), U::Bits(6, 18)])
    }

    /// Extensions: a bit field, then the length of each one present,
    /// all skipped.
    pub(crate) fn extensions(&mut self) -> Res<()> {
        let bits = self.u64();
        let mut total = 0u64;
        for i in 0..64 {
            if bits >> i & 1 != 0 {
                total = total.saturating_add(self.u64());
            }
        }
        if total > (self.data.len() as u64) * 8 {
            return Err(bad("extensions longer than the file"));
        }
        self.skip_long(total);
        Ok(())
    }
}

/// One of the four choices of a U32 field.
#[derive(Clone, Copy)]
pub(crate) enum U {
    Val(u32),
    /// `n` bits plus an offset.
    Bits(u32, u32),
}

/// Zig-zag mapping of unsigned to signed.
#[inline(always)]
pub(crate) fn unpack_signed(v: u32) -> i32 {
    ((v >> 1) as i32) ^ -((v & 1) as i32)
}

#[inline(always)]
pub(crate) fn pack_signed(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

/// Writes bits least significant first.
#[derive(Default, Clone)]
pub(crate) struct Writer {
    pub(crate) bytes: Vec<u8>,
    buf: u64,
    count: u32,
}

impl Writer {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Writes the low `n` bits of `v`, `n` at most 56.
    #[inline]
    pub(crate) fn put(&mut self, v: u64, n: u32) {
        debug_assert!(n <= 56 && v < (1u64 << n));
        if n == 0 {
            return;
        }
        self.buf |= v << self.count;
        self.count += n;
        while self.count >= 8 {
            self.bytes.push(self.buf as u8);
            self.buf >>= 8;
            self.count -= 8;
        }
    }

    pub(crate) fn bit(&mut self, b: bool) {
        self.put(b as u64, 1);
    }

    pub(crate) fn bits_written(&self) -> u64 {
        self.bytes.len() as u64 * 8 + self.count as u64
    }

    /// Pads with zeros to a byte boundary.
    pub(crate) fn align(&mut self) {
        let pad = (8 - self.count % 8) % 8;
        self.put(0, pad);
    }

    /// The bytes, padded to a whole byte.
    pub(crate) fn finish(mut self) -> Vec<u8> {
        self.align();
        self.bytes
    }

    pub(crate) fn append_bytes(&mut self, data: &[u8]) {
        if self.count == 0 {
            self.bytes.extend_from_slice(data);
        } else {
            for &b in data {
                self.put(b as u64, 8);
            }
        }
    }

    /// Appends the bits of `other`, not padded.
    pub(crate) fn append(&mut self, other: &Writer) {
        self.append_bytes(&other.bytes);
        self.put(other.buf & ((1 << other.count) - 1), other.count);
    }

    /// Writes `v` with the U32 distributions `d`, picking the first that fits.
    pub(crate) fn u32(&mut self, v: u32, d: [U; 4]) {
        for (i, choice) in d.iter().enumerate() {
            match *choice {
                U::Val(c) if c == v => {
                    self.put(i as u64, 2);
                    return;
                }
                U::Bits(n, off) if v >= off && ((v - off) as u64) < (1u64 << n) => {
                    self.put(i as u64, 2);
                    self.put((v - off) as u64, n);
                    return;
                }
                _ => {}
            }
        }
        unreachable!("no U32 distribution holds {v}");
    }

    pub(crate) fn u64(&mut self, v: u64) {
        if v == 0 {
            self.put(0, 2);
        } else if v <= 16 {
            self.put(1, 2);
            self.put(v - 1, 4);
        } else if v <= 272 {
            self.put(2, 2);
            self.put(v - 17, 8);
        } else {
            self.put(3, 2);
            self.put(v & 0xfff, 12);
            let mut rest = v >> 12;
            let mut shift = 12;
            while rest != 0 {
                self.bit(true);
                if shift == 60 {
                    self.put(rest & 0xf, 4);
                    return;
                }
                self.put(rest & 0xff, 8);
                rest >>= 8;
                shift += 8;
            }
            self.bit(false);
        }
    }

    pub(crate) fn enumeration(&mut self, v: u32) {
        self.u32(v, [U::Val(0), U::Val(1), U::Bits(4, 2), U::Bits(6, 18)]);
    }

    /// A half float; `v` must fit one.
    pub(crate) fn f16(&mut self, v: f32) {
        let bits = v.to_bits();
        let sign = (bits >> 16) & 0x8000;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x3ff;
        let h = if v == 0.0 {
            sign
        } else if exp <= 0 {
            // Subnormal.
            let m = ((v.abs() * 16384.0 * 1024.0).round() as u32).min(0x3ff);
            sign | m
        } else {
            sign | ((exp.min(30) as u32) << 10) | mant
        };
        self.put(h as u64, 16);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_round_trip() {
        let mut w = Writer::new();
        let d = [U::Val(0), U::Bits(4, 1), U::Bits(8, 17), U::Bits(30, 273)];
        for v in [0u32, 1, 16, 17, 272, 273, 1 << 29] {
            w.u32(v, d);
        }
        for v in [0u64, 1, 16, 17, 272, 273, 1 << 40, u64::MAX] {
            w.u64(v);
        }
        for v in [0.0f32, 1.0, -2.5, 0.145, 65504.0] {
            w.f16(v);
        }
        let bytes = w.finish();
        let mut r = Bits::new(&bytes);
        for v in [0u32, 1, 16, 17, 272, 273, 1 << 29] {
            assert_eq!(r.u32(d), v);
        }
        for v in [0u64, 1, 16, 17, 272, 273, 1 << 40, u64::MAX] {
            assert_eq!(r.u64(), v);
        }
        for v in [0.0f32, 1.0, -2.5, 0.145, 65504.0] {
            assert!((r.f16().unwrap() - v).abs() <= v.abs() / 1000.0);
        }
        r.check().unwrap();
        r.read(32);
        assert!(r.check().is_err());
    }
}
