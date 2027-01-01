//! Reading MPEG video bits, most significant first. Past the end of the
//! data every bit reads as zero, which no slice takes for a macroblock.

pub(super) struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// The next 57 or more bits at the top of a word.
    #[inline(always)]
    fn window(&self) -> u64 {
        let byte = self.pos >> 3;
        let word = match self.data.get(byte..byte + 8) {
            Some(b) => u64::from_be_bytes(b.try_into().unwrap()),
            None => {
                let mut b = [0u8; 8];
                let rest = self.data.get(byte..).unwrap_or_default();
                b[..rest.len()].copy_from_slice(rest);
                u64::from_be_bytes(b)
            }
        };
        word << (self.pos & 7)
    }

    /// The next `n` bits, 1 to 32, without taking them.
    #[inline(always)]
    pub fn peek(&self, n: u32) -> u32 {
        (self.window() >> (64 - n)) as u32
    }

    #[inline(always)]
    pub fn skip(&mut self, n: u32) {
        self.pos += n as usize;
    }

    /// Takes `n` bits, 0 to 32.
    #[inline(always)]
    pub fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek(n);
        self.pos += n as usize;
        v
    }

    #[inline(always)]
    pub fn bit(&mut self) -> bool {
        self.read(1) == 1
    }

    /// Bits not read yet; below zero once reading went past the end.
    pub fn left(&self) -> isize {
        (self.data.len() * 8) as isize - self.pos as isize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_across_bytes_and_past_the_end() {
        let mut b = Bits::new(&[0b1011_0011, 0xff, 0x01]);
        assert_eq!(b.read(3), 0b101);
        assert_eq!(b.peek(8), 0b1001_1111);
        assert_eq!(b.read(13), 0b1_0011_1111_1111);
        assert_eq!(b.read(8), 1);
        assert_eq!(b.read(32), 0);
        assert!(b.left() < 0);
    }
}
