//! The boolean decoder, reading 64 bits of the stream at a time.

pub(super) struct BoolReader<'a> {
    data: &'a [u8],
    pos: usize,
    /// Bits not yet used, from the top; `bits` of them are real.
    value: u64,
    bits: i32,
    range: u32,
    /// The data ran out: `bits` was raised by `PAD` zeros.
    padded: bool,
}

/// Zero bits that stand for the data after its end.
const PAD: i32 = 1 << 20;

impl<'a> BoolReader<'a> {
    /// Starts on `data`; `None` if it is empty or its marker bit is set.
    pub fn new(data: &'a [u8]) -> Option<Self> {
        if data.is_empty() {
            return None;
        }
        let mut r = Self { data, pos: 0, value: 0, bits: 0, range: 255, padded: false };
        r.fill();
        (!r.read(128)).then_some(r)
    }

    #[inline(never)]
    fn fill(&mut self) {
        let room = (64 - self.bits) / 8;
        if let Some(chunk) = self.data.get(self.pos..self.pos + 8) {
            let chunk = u64::from_be_bytes(chunk.try_into().unwrap());
            self.value |= chunk >> self.bits;
            self.pos += room as usize;
            self.bits += room * 8;
            return;
        }
        for _ in 0..room {
            match self.data.get(self.pos) {
                Some(&byte) => {
                    self.value |= (byte as u64) << (56 - self.bits);
                    self.pos += 1;
                    self.bits += 8;
                }
                None => {
                    self.padded = true;
                    self.bits += PAD;
                    return;
                }
            }
        }
    }

    /// A reader with nothing to read, until a tile gives it data.
    pub fn empty() -> Self {
        Self { data: &[], pos: 0, value: 0, bits: PAD, range: 255, padded: true }
    }

    /// One bool that is zero with probability `prob` / 256.
    #[inline(always)]
    pub fn read(&mut self, prob: u8) -> bool {
        let split = 1 + (((self.range - 1) * prob as u32) >> 8);
        if self.bits < 8 {
            self.fill();
        }
        let big = (split as u64) << 56;
        let bit = self.value >= big;
        if bit {
            self.range -= split;
            self.value -= big;
        } else {
            self.range = split;
        }
        let shift = self.range.leading_zeros() - 24;
        self.range <<= shift;
        self.value <<= shift;
        self.bits -= shift as i32;
        bit
    }

    #[inline]
    pub fn bit(&mut self) -> bool {
        self.read(128)
    }

    pub fn literal(&mut self, n: u32) -> u32 {
        (0..n).fold(0, |v, _| v << 1 | self.bit() as u32)
    }

    /// A value coded with `tree` (leaves as negated values) and `probs`
    /// indexed by node.
    #[inline]
    pub fn tree(&mut self, tree: &[i8], probs: &[u8]) -> u8 {
        let mut n = 0i8;
        loop {
            n = tree[n as usize + self.read(probs[n as usize >> 1]) as usize];
            if n <= 0 {
                return (-n) as u8;
            }
        }
    }

    /// Whether clearly more bits were read than the data holds.
    pub fn overrun(&self) -> bool {
        self.padded && self.bits < PAD - 64
    }
}
