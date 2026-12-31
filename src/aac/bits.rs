//! MSB-first bit reader over a byte slice.

use crate::aac::DecodeError;

pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    /// Bit position where the readable part ends.
    end: usize,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, end: data.len() * 8 }
    }

    pub fn bits_left(&self) -> usize {
        self.end.saturating_sub(self.pos)
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// A reader over the next `bits` bits; byte alignment stays relative to the whole slice.
    pub fn sub_reader(&self, bits: usize) -> Self {
        Self { data: self.data, pos: self.pos, end: self.pos + bits.min(self.bits_left()) }
    }

    /// Returns the next `n` bits (`n <= 32`) without consuming them. Bits past the end read as zero.
    #[inline]
    pub fn peek(&self, n: u32) -> u32 {
        debug_assert!(n <= 32);
        if n == 0 {
            return 0;
        }
        let byte = self.pos >> 3;
        let word = match self.data.get(byte..byte + 8) {
            Some(s) => u64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]),
            None => {
                let mut buf = [0u8; 8];
                if let Some(rest) = self.data.get(byte..) {
                    buf[..rest.len()].copy_from_slice(rest);
                }
                u64::from_be_bytes(buf)
            }
        };
        ((word << (self.pos & 7)) >> (64 - n)) as u32
    }

    #[inline]
    pub fn skip(&mut self, n: usize) -> Result<(), DecodeError> {
        if n > self.bits_left() {
            self.pos = self.end;
            return Err(DecodeError::Invalid("unexpected end of data"));
        }
        self.pos += n;
        Ok(())
    }

    #[inline]
    pub fn read(&mut self, n: u32) -> Result<u32, DecodeError> {
        let v = self.peek(n);
        self.skip(n as usize)?;
        Ok(v)
    }

    #[inline]
    pub fn read_bit(&mut self) -> Result<bool, DecodeError> {
        Ok(self.read(1)? != 0)
    }

    /// Moves to the next byte boundary, counted from the start of the slice.
    pub fn byte_align(&mut self) {
        self.pos = ((self.pos + 7) & !7).min(self.end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_across_bytes() {
        let data = [0b1010_1100, 0b0101_0011, 0xff];
        let mut br = BitReader::new(&data);
        assert_eq!(br.read(3).unwrap(), 0b101);
        assert_eq!(br.read(7).unwrap(), 0b0110001);
        assert_eq!(br.peek(4), 0b0100);
        br.byte_align();
        assert_eq!(br.read(8).unwrap(), 0xff);
        assert_eq!(br.peek(16), 0);
        assert!(br.read(1).is_err());
    }
}
