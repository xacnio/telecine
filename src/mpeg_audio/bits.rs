//! MSB-first bit reader. Reads past the end return zero bits.

pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Position in bits from the start.
    #[inline]
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    #[inline]
    pub(crate) fn set_pos(&mut self, pos: usize) {
        self.pos = pos;
    }

    #[inline]
    pub(crate) fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n);
    }

    /// The next 32 bits, MSB first, without consuming them.
    #[inline]
    pub(crate) fn peek32(&self) -> u32 {
        let byte = self.pos >> 3;
        let shift = (self.pos & 7) as u32;
        let v = match self.data.get(byte..byte.saturating_add(8)) {
            Some(&[a, b, c, d, e, f, g, h]) => u64::from_be_bytes([a, b, c, d, e, f, g, h]),
            _ => {
                let mut v = 0u64;
                for i in 0..8 {
                    let b = byte.checked_add(i).and_then(|j| self.data.get(j)).copied().unwrap_or(0);
                    v = (v << 8) | b as u64;
                }
                v
            }
        };
        ((v << shift) >> 32) as u32
    }

    /// Reads `n` bits, `n` at most 32.
    #[inline]
    pub(crate) fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek32() >> (32 - n);
        self.skip(n as usize);
        v
    }

    #[inline]
    pub(crate) fn bit(&mut self) -> bool {
        self.read(1) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_across_bytes_and_past_end() {
        let data = [0b1010_1100u8, 0b0101_0011, 0xff];
        let mut br = BitReader::new(&data);
        assert_eq!(br.read(3), 0b101);
        assert_eq!(br.read(7), 0b0110001);
        assert_eq!(br.read(6), 0b010011);
        assert_eq!(br.read(8), 0xff);
        assert_eq!(br.read(12), 0);
        assert_eq!(br.pos(), 36);
    }
}
