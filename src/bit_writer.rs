//! MSB-first bit writer for the audio encoders.

#[derive(Default)]
pub(crate) struct BitWriter {
    data: Vec<u8>,
    acc: u64,
    count: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// The low `bits` bits of `value`, at most 32.
    #[inline]
    pub fn put(&mut self, value: u32, bits: u32) {
        debug_assert!(bits <= 32);
        if bits == 0 {
            return;
        }
        self.acc = self.acc << bits | (value as u64 & ((1u64 << bits) - 1));
        self.count += bits;
        while self.count >= 8 {
            self.count -= 8;
            self.data.push((self.acc >> self.count) as u8);
        }
    }

    #[inline]
    pub fn bit(&mut self, on: bool) {
        self.put(on as u32, 1);
    }

    /// `value` in two's complement, `bits` wide.
    #[inline]
    pub fn signed(&mut self, value: i64, bits: u32) {
        if bits > 32 {
            self.put((value >> 32) as u32, bits - 32);
            self.put(value as u32, 32);
        } else {
            self.put(value as u32, bits);
        }
    }

    /// `n` zero bits.
    pub fn zeros(&mut self, mut n: u64) {
        while n > 0 {
            let step = n.min(32) as u32;
            self.put(0, step);
            n -= step as u64;
        }
    }

    /// Bits written so far.
    pub fn len(&self) -> usize {
        self.data.len() * 8 + self.count as usize
    }

    /// Zero bits up to the next byte.
    pub fn align(&mut self) {
        if self.count > 0 {
            self.put(0, 8 - self.count);
        }
    }

    /// The bytes, padded with zero bits to a whole byte.
    pub fn finish(mut self) -> Vec<u8> {
        self.align();
        self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_msb_first() {
        let mut w = BitWriter::new();
        w.put(0b101, 3);
        w.put(0x1ff, 9);
        w.signed(-2, 4);
        w.put(0xdead_beef, 32);
        assert_eq!(w.len(), 48);
        assert_eq!(w.finish(), [0b1011_1111, 0b1111_1110, 0xde, 0xad, 0xbe, 0xef]);
        let mut w = BitWriter::new();
        w.signed(-1, 40);
        w.bit(false);
        assert_eq!(w.finish(), [0xff, 0xff, 0xff, 0xff, 0xff, 0]);
    }
}
