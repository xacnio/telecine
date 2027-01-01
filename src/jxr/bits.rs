//! Bit reading and writing, most significant bit first.

/// Reads bits from a slice; past its end it reads zeros.
#[derive(Clone)]
pub(super) struct Reader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8], byte: usize) -> Self {
        Reader { data, bit: byte.saturating_mul(8) }
    }

    /// The next `n` bits, 0 to 32, without using them.
    #[inline]
    pub fn peek(&self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let at = self.bit >> 3;
        let mut word = [0u8; 8];
        if at + 8 <= self.data.len() {
            word.copy_from_slice(&self.data[at..at + 8]);
        } else if at < self.data.len() {
            word[..self.data.len() - at].copy_from_slice(&self.data[at..]);
        }
        let v = u64::from_be_bytes(word) << (self.bit & 7);
        (v >> (64 - n)) as u32
    }

    #[inline]
    pub fn skip(&mut self, n: u32) {
        self.bit += n as usize;
    }

    #[inline]
    pub fn get(&mut self, n: u32) -> u32 {
        let v = self.peek(n);
        self.bit += n as usize;
        v
    }

    #[inline]
    pub fn bit(&mut self) -> u32 {
        self.get(1)
    }

    /// A sign read as 0 or -1.
    #[inline]
    pub fn sign(&mut self) -> i32 {
        -(self.get(1) as i32)
    }

    /// `n` bits of magnitude, then a sign bit only when it isn't zero.
    #[inline]
    pub fn get_signed(&mut self, n: u32) -> i32 {
        let raw = self.peek(n + 1) as i32;
        let v = ((raw >> 1) ^ -(raw & 1)) + (raw & 1);
        self.skip(n + (v != 0) as u32);
        v
    }

    pub fn align(&mut self) {
        self.bit = self.bit.next_multiple_of(8);
    }

    pub fn byte_pos(&self) -> usize {
        self.bit.div_ceil(8)
    }

    /// Whether reading went past the end of the data.
    pub fn overrun(&self) -> bool {
        self.bit > self.data.len() * 8 + 64
    }
}

/// Writes bits into a growing buffer.
#[derive(Default)]
pub(super) struct Writer {
    pub data: Vec<u8>,
    acc: u64,
    count: u32,
}

impl Writer {
    /// Puts the low `n` bits of `v`, 0 to 32.
    #[inline]
    pub fn put(&mut self, v: u32, n: u32) {
        if n == 0 {
            return;
        }
        let v = v as u64 & ((1u64 << n) - 1);
        self.acc = (self.acc << n) | v;
        self.count += n;
        while self.count >= 8 {
            self.count -= 8;
            self.data.push((self.acc >> self.count) as u8);
        }
    }

    pub fn align(&mut self) {
        let pad = (8 - self.count % 8) % 8;
        self.put(0, pad);
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.align();
        self.data
    }
}
