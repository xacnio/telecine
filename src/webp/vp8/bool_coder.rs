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
    /// Next byte to load, counting zeros loaded past the end.
    pos: usize,
    /// The coding window in the top byte, the bits loaded after it below.
    value: u64,
    /// Bits loaded below the window; negative when a load is due.
    count: i32,
    range: u32,
}

impl<'a> BoolDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, value: 0, range: 255, count: -8 }
    }

    /// Loads whole bytes below the window.
    #[cold]
    fn fill(&mut self) {
        // The next byte's lowest bit goes at `shift`.
        let shift = 48 - self.count;
        if let Some(bytes) = self.data.get(self.pos..self.pos + 8) {
            let n = (shift / 8 + 1) as usize;
            let word = u64::from_be_bytes(bytes.try_into().unwrap_or([0; 8]));
            let low = shift - 8 * (n as i32 - 1);
            self.value |= (word >> (64 - 8 * n)) << low;
            self.pos += n;
            self.count += 8 * n as i32;
            return;
        }
        let mut shift = shift;
        while shift >= 0 {
            let byte = self.data.get(self.pos).copied().unwrap_or(0);
            self.pos += 1;
            self.value |= (byte as u64) << shift;
            self.count += 8;
            shift -= 8;
        }
    }

    #[inline(always)]
    pub fn read(&mut self, prob: u8) -> bool {
        if self.count < 0 {
            self.fill();
        }
        let split = 1 + (((self.range - 1) * prob as u32) >> 8);
        let big = (split as u64) << 56;
        let bit = self.value >= big;
        if bit {
            self.value -= big;
            self.range -= split;
        } else {
            self.range = split;
        }
        let shift = self.range.leading_zeros() - 24;
        self.range <<= shift;
        self.value <<= shift;
        self.count -= shift as i32;
        bit
    }

    pub fn literal(&mut self, bits: u32) -> u32 {
        let mut v = 0;
        for _ in 0..bits {
            v = (v << 1) | self.read(128) as u32;
        }
        v
    }

    /// Where decoding stands, for a GPU to go on from: bits read so far,
    /// the range, and the top byte of the window.
    pub fn context(&mut self) -> (usize, u8, u8) {
        if self.count < 0 {
            self.fill();
        }
        let bits = (self.pos * 8).saturating_sub(self.count as usize + 8);
        (bits, self.range as u8, (self.value >> 56) as u8)
    }

    /// Bytes consumed, including any zeros read past the end.
    pub fn consumed(&self) -> usize {
        self.pos - (self.count.max(0) / 8) as usize
    }

    /// Zero bytes read past the end of the data.
    pub fn overrun(&self) -> usize {
        self.consumed().saturating_sub(self.data.len())
    }
}
