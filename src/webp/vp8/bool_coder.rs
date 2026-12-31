//! Boolean entropy coder (RFC 6386 section 7).

/// Writes bits with 8-bit probabilities, where `prob / 256` is the chance of a zero.
pub struct BoolEncoder {
    out: Vec<u8>,
    /// Start of the coding interval. Bits at and above `pending + 8` are already in `out`.
    low: u32,
    /// Width of the interval, kept in 128..=255 between calls.
    range: u32,
    /// Number of bits of `low` below the next byte to emit.
    pending: u32,
}

impl BoolEncoder {
    pub fn with_capacity(capacity: usize) -> Self {
        Self { out: Vec::with_capacity(capacity), low: 0, range: 255, pending: 0 }
    }

    #[inline]
    pub fn put(&mut self, bit: bool, prob: u8) {
        let split = 1 + (((self.range - 1) * prob as u32) >> 8);
        if bit {
            self.low += split;
            self.range -= split;
        } else {
            self.range = split;
        }
        let top = self.pending + 8;
        if self.low >> top != 0 {
            self.carry();
            self.low &= (1 << top) - 1;
        }
        let shift = self.range.leading_zeros() - 24;
        self.range <<= shift;
        self.low <<= shift;
        self.pending += shift;
        if self.pending >= 8 {
            self.pending -= 8;
            let top = self.pending + 8;
            self.out.push((self.low >> top) as u8);
            self.low &= (1 << top) - 1;
        }
    }

    /// Adds one to the bytes already written.
    fn carry(&mut self) {
        for byte in self.out.iter_mut().rev() {
            if *byte == 0xff {
                *byte = 0;
            } else {
                *byte += 1;
                return;
            }
        }
    }

    /// Writes the low `bits` bits of `value`, most significant first, at even odds.
    pub fn put_literal(&mut self, value: u32, bits: u32) {
        for i in (0..bits).rev() {
            self.put((value >> i) & 1 == 1, 128);
        }
    }

    /// Bytes written so far, not counting what `finish` adds.
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.out.len()
    }

    /// Ends the stream. A reader that sees zeros past the end decodes every bit put.
    pub fn finish(mut self) -> Vec<u8> {
        let p = self.pending;
        self.out.push((self.low >> p) as u8);
        if p > 0 {
            self.out.push((self.low << (8 - p)) as u8);
        }
        self.out
    }
}

/// Reads what `BoolEncoder` writes. Bytes past the end read as zero.
pub struct BoolDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    value: u32,
    range: u32,
    /// Bits of `value` below the 8-bit window; negative when the window is not yet full.
    bits: i32,
}

impl<'a> BoolDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, value: 0, range: 255, bits: -8 }
    }

    pub fn read(&mut self, prob: u8) -> bool {
        while self.bits < 0 {
            let byte = self.data.get(self.pos).copied().unwrap_or(0);
            self.pos += 1;
            self.value = (self.value << 8) | byte as u32;
            self.bits += 8;
        }
        let split = 1 + (((self.range - 1) * prob as u32) >> 8);
        let big = split << self.bits;
        let bit = if self.value >= big {
            self.value -= big;
            self.range -= split;
            true
        } else {
            self.range = split;
            false
        };
        let shift = self.range.leading_zeros() - 24;
        self.range <<= shift;
        self.bits -= shift as i32;
        bit
    }

    pub fn literal(&mut self, bits: u32) -> u32 {
        let mut v = 0;
        for _ in 0..bits {
            v = (v << 1) | self.read(128) as u32;
        }
        v
    }

    /// Bytes consumed, including any zeros read past the end.
    #[cfg(test)]
    pub fn consumed(&self) -> usize {
        self.pos
    }

    /// Zero bytes read past the end of the data.
    pub fn overrun(&self) -> usize {
        self.pos.saturating_sub(self.data.len())
    }
}
