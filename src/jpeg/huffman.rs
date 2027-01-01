//! Huffman coding of the entropy-coded data (T.81 annex C, F.1.2 and
//! F.2.2): reading through a lookahead table, and writing with code
//! lengths fitted to each picture's own symbols.

use crate::error::Result;

use super::broken;

/// Bits looked up at once.
const LOOKAHEAD: u32 = 9;

/// The entropy-coded data, read most significant bit first. Stuffed zero
/// bytes are dropped; a marker, or the end of the data, reads as zeros.
pub(super) struct Bits<'a> {
    data: &'a [u8],
    pub pos: usize,
    acc: u64,
    count: u32,
    /// Zero bytes fed in place of a marker or the end of the data.
    padded: u32,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos, acc: 0, count: 0, padded: 0 }
    }

    fn fill(&mut self) {
        while self.count <= 56 {
            let byte = match self.data.get(self.pos) {
                Some(&0xff) => match self.data.get(self.pos + 1) {
                    Some(0) => {
                        self.pos += 2;
                        0xff
                    }
                    // Fill bytes before a marker.
                    Some(0xff) => {
                        self.pos += 1;
                        continue;
                    }
                    _ => {
                        self.padded = self.padded.saturating_add(1);
                        0
                    }
                },
                Some(&b) => {
                    self.pos += 1;
                    b
                }
                None => {
                    self.padded = self.padded.saturating_add(1);
                    0
                }
            };
            self.acc |= (byte as u64) << (56 - self.count);
            self.count += 8;
        }
    }

    /// The next `n` bits, 1 to 16, left in place.
    #[inline]
    pub fn peek(&mut self, n: u32) -> u32 {
        if self.count < n {
            self.fill();
        }
        (self.acc >> (64 - n)) as u32
    }

    #[inline]
    pub fn skip(&mut self, n: u32) {
        self.acc <<= n;
        self.count -= n;
    }

    /// The next `n` bits, 0 to 16.
    #[inline]
    pub fn get(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek(n);
        self.skip(n);
        v
    }

    /// `n` bits as a signed value (T.81 F.2.2.1, EXTEND).
    #[inline]
    pub fn extended(&mut self, n: u32) -> i32 {
        extend(self.get(n), n)
    }

    /// Whether bits past the data were taken: the scan is cut short.
    pub fn overrun(&self) -> bool {
        self.padded as u64 * 8 > self.count as u64
    }

    /// Drops what is left of the current interval and steps over the
    /// restart marker that ends it, or up to the next marker of any kind.
    pub fn restart(&mut self) {
        self.acc = 0;
        self.count = 0;
        self.padded = 0;
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xff {
                match self.data[self.pos + 1] {
                    0xd0..=0xd7 => {
                        self.pos += 2;
                        return;
                    }
                    0 | 0xff => {}
                    _ => return,
                }
            }
            self.pos += 1;
        }
    }
}

/// T.81 F.2.2.1: the low `n` bits of `v` as a value of category `n`.
#[inline]
pub(super) fn extend(v: u32, n: u32) -> i32 {
    if n == 0 {
        0
    } else if v < 1 << (n - 1) {
        v as i32 - (1 << n) + 1
    } else {
        v as i32
    }
}

/// A Huffman table for reading.
pub(super) struct Table {
    /// Length << 8 | symbol for codes of up to `LOOKAHEAD` bits, 0 for longer ones.
    fast: [u16; 1 << LOOKAHEAD],
    /// For AC tables, codes whose extra bits fit the lookahead too:
    /// value << 16 | run << 8 | bits taken, or 0.
    ac: [i32; 1 << LOOKAHEAD],
    /// The largest code of each length, -1 for none.
    maxcode: [i32; 17],
    /// Added to a code of each length gives its index in `values`.
    offset: [i32; 17],
    values: Vec<u8>,
}

impl Table {
    /// The table of `counts` codes of each length 1 to 16, for `values` in order.
    pub fn new(counts: &[u8; 16], values: &[u8]) -> Result<Table> {
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        if total == 0 || total > 256 || total > values.len() {
            return Err(broken("a bad Huffman table"));
        }
        let mut table = Table {
            fast: [0; 1 << LOOKAHEAD],
            ac: [0; 1 << LOOKAHEAD],
            maxcode: [-1; 17],
            offset: [0; 17],
            values: values[..total].to_vec(),
        };
        let (mut code, mut k) = (0u32, 0usize);
        for len in 1..=16u32 {
            let n = counts[len as usize - 1] as usize;
            if n > 0 {
                table.offset[len as usize] = k as i32 - code as i32;
                for _ in 0..n {
                    if code >= 1 << len {
                        return Err(broken("a bad Huffman table"));
                    }
                    if len <= LOOKAHEAD {
                        let shift = LOOKAHEAD - len;
                        let entry = (len << 8) as u16 | table.values[k] as u16;
                        for slot in &mut table.fast[(code << shift) as usize..((code + 1) << shift) as usize] {
                            *slot = entry;
                        }
                    }
                    code += 1;
                    k += 1;
                }
                table.maxcode[len as usize] = code as i32 - 1;
            }
            code <<= 1;
        }
        for (p, &entry) in table.fast.iter().enumerate() {
            let len = (entry >> 8) as u32;
            let (run, size) = ((entry >> 4) & 15, (entry & 15) as u32);
            if len > 0 && size > 0 && len + size <= LOOKAHEAD {
                let extra = (p as u32 >> (LOOKAHEAD - len - size)) & ((1 << size) - 1);
                table.ac[p] = extend(extra, size) << 16 | (run as i32) << 8 | (len + size) as i32;
            }
        }
        Ok(table)
    }

    /// The next symbol, or `None` for a code the table doesn't have.
    #[inline]
    pub fn decode(&self, bits: &mut Bits) -> Option<u8> {
        let p = bits.peek(16);
        let entry = self.fast[(p >> (16 - LOOKAHEAD)) as usize];
        if entry != 0 {
            bits.skip((entry >> 8) as u32);
            return Some(entry as u8);
        }
        for len in LOOKAHEAD + 1..=16 {
            let code = (p >> (16 - len)) as i32;
            if code <= self.maxcode[len as usize] {
                bits.skip(len);
                return self.values.get((code + self.offset[len as usize]) as usize).copied();
            }
        }
        None
    }

    /// For AC tables: run and value of a short code with its extra bits, taken
    /// from the stream, or `None` when the symbol has to be read on its own.
    #[inline]
    pub fn fast_ac(&self, bits: &mut Bits) -> Option<(usize, i32)> {
        let entry = self.ac[bits.peek(LOOKAHEAD) as usize];
        if entry == 0 {
            return None;
        }
        bits.skip((entry & 0xff) as u32);
        Some(((entry >> 8 & 0xff) as usize, entry >> 16))
    }
}

/// The tables of T.81 annex K.3 (tables K.3 to K.6): luminance DC,
/// chrominance DC, luminance AC, chrominance AC, as code counts of each
/// length and the symbols in order.
const STANDARD: [([u8; 16], &[u8]); 4] = [
    ([0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
    ([0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
    ([0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d], &[
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71,
        0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72,
        0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37,
        0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
        0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83,
        0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3,
        0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
        0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
        0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
    ]),
    ([0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77], &[
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22,
        0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1,
        0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36,
        0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
        0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
        0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a,
        0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba,
        0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
        0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa,
    ]),
];

/// The annex K tables for reading, in the order of [`STANDARD`].
pub(super) fn standard_tables() -> Result<[Table; 4]> {
    let [a, b, c, d] = STANDARD.map(|(counts, values)| Table::new(&counts, values));
    Ok([a?, b?, c?, d?])
}

/// Writes entropy-coded data: most significant bit first, a zero after each
/// 0xff unless the bits are raw, to be put into the stream later.
pub(super) struct Writer {
    pub out: Vec<u8>,
    acc: u64,
    count: u32,
    raw: bool,
}

impl Writer {
    pub fn new(out: Vec<u8>) -> Self {
        Self { out, acc: 0, count: 0, raw: false }
    }

    pub fn raw(capacity: usize) -> Self {
        Self { out: Vec::with_capacity(capacity), acc: 0, count: 0, raw: true }
    }

    /// Raw bits, whole bytes and then the bits of the last one, as written
    /// with `put`, written again.
    pub fn append(&mut self, (bytes, last, n): &(Vec<u8>, u32, u32)) {
        let (words, rest) = bytes.as_chunks::<4>();
        for word in words {
            self.put(u32::from_be_bytes(*word), 32);
        }
        for &b in rest {
            self.put(b as u32, 8);
        }
        self.put(*last, *n);
    }

    /// The raw bits: whole bytes, then the last few bits and their count.
    pub fn finish_raw(mut self) -> (Vec<u8>, u32, u32) {
        while self.count >= 8 {
            self.count -= 8;
            self.out.push((self.acc >> self.count) as u8);
        }
        let last = (self.acc & ((1 << self.count) - 1)) as u32;
        (self.out, last, self.count)
    }

    /// The low `n` bits of `bits`, up to 32.
    #[inline]
    pub fn put(&mut self, bits: u32, n: u32) {
        self.acc = self.acc << n | (bits as u64 & ((1u64 << n) - 1));
        self.count += n;
        if self.count >= 32 {
            self.count -= 32;
            let word = (self.acc >> self.count) as u32;
            // Four bytes at once unless one of them is 0xff.
            if self.raw || (!word).wrapping_sub(0x0101_0101) & word & 0x8080_8080 == 0 {
                self.out.extend_from_slice(&word.to_be_bytes());
            } else {
                for byte in word.to_be_bytes() {
                    self.byte(byte);
                }
            }
        }
    }

    fn byte(&mut self, byte: u8) {
        self.out.push(byte);
        if byte == 0xff {
            self.out.push(0);
        }
    }

    /// Writes what is held, the last byte padded with ones.
    pub fn align(&mut self) {
        let pad = (8 - self.count % 8) % 8;
        self.acc = self.acc << pad | ((1 << pad) - 1);
        self.count += pad;
        while self.count >= 8 {
            self.count -= 8;
            self.byte((self.acc >> self.count) as u8);
        }
    }

    /// A symbol's code and its extra bits.
    #[inline]
    pub fn code(&mut self, table: &Code, symbol: u8, bits: u32, n: u32) {
        let s = symbol as usize;
        self.put((table.code[s] as u32) << n | bits, table.size[s] as u32 + n);
    }
}

/// A Huffman table for writing: its definition, as a DHT segment holds it,
/// and each symbol's code and length.
pub(super) struct Code {
    pub counts: [u8; 16],
    pub values: Vec<u8>,
    pub code: [u16; 256],
    pub size: [u8; 256],
}

impl Code {
    /// The table best for symbols seen `counts` times: code lengths of at
    /// most 16 bits, none of them all ones (T.81 K.2).
    pub fn fitted(counts: &[u32; 256]) -> Code {
        // One more symbol, seen once, takes the longest code, which is then
        // left out so that no code is all ones.
        let mut weights = [0u32; 257];
        weights[..256].copy_from_slice(counts);
        weights[256] = 1;
        let mut lengths = crate::webp::limited_lengths(&weights, 16);
        let longest = *lengths.iter().max().unwrap_or(&0);
        if lengths[256] < longest
            && let Some(s) = (0..256).find(|&s| lengths[s] == longest)
        {
            lengths.swap(s, 256);
        }
        let mut symbols: Vec<usize> = (0..256).filter(|&s| lengths[s] > 0).collect();
        symbols.sort_by_key(|&s| (lengths[s], s));
        let mut table = Code { counts: [0; 16], values: Vec::with_capacity(symbols.len()), code: [0; 256], size: [0; 256] };
        for &s in &symbols {
            table.counts[lengths[s] as usize - 1] += 1;
            table.values.push(s as u8);
        }
        table.assign();
        table
    }

    /// The codes of a table given by its counts and values (T.81 C.2).
    fn assign(&mut self) {
        let mut code = 0u32;
        let mut k = 0;
        for len in 1..=16 {
            for _ in 0..self.counts[len - 1] {
                let s = self.values[k] as usize;
                self.code[s] = code as u16;
                self.size[s] = len as u8;
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_codes_read_back() {
        let mut counts = [0u32; 256];
        for (s, c) in counts.iter_mut().enumerate() {
            *c = if s % 3 == 0 { (s as u32 * 7919) % 1000 + 1 } else { 0 };
        }
        counts[0x00] = 100_000;
        let code = Code::fitted(&counts);
        assert!(code.counts.iter().map(|&c| c as usize).sum::<usize>() == code.values.len());
        // No code is all ones.
        for s in 0..256 {
            if code.size[s] > 0 {
                assert_ne!(code.code[s] as u32, (1 << code.size[s]) - 1, "symbol {s}");
                assert!(code.size[s] <= 16);
            }
        }
        let table = Table::new(&code.counts, &code.values).unwrap();
        let mut w = Writer::new(Vec::new());
        let symbols: Vec<u8> = code.values.iter().copied().cycle().take(5000).collect();
        for &s in &symbols {
            w.code(&code, s, 0, 0);
        }
        w.align();
        let data = w.out;
        let mut bits = Bits::new(&data, 0);
        for &s in &symbols {
            assert_eq!(table.decode(&mut bits), Some(s));
        }
        assert!(!bits.overrun());
    }

    #[test]
    fn very_skewed_counts_stay_within_16_bits() {
        let mut counts = [0u32; 256];
        for (s, c) in counts.iter_mut().enumerate() {
            *c = 1 << (s % 31);
        }
        let code = Code::fitted(&counts);
        assert_eq!(code.values.len(), 256);
        assert!(code.size.iter().all(|&l| (1..=16).contains(&l)));
        assert!(Table::new(&code.counts, &code.values).is_ok());
    }

    #[test]
    fn stuffed_bytes_and_markers() {
        // 0xff 0x00 is a 0xff byte; a marker reads as zeros.
        let data = [0xff, 0x00, 0xa5, 0xff, 0xd9];
        let mut bits = Bits::new(&data, 0);
        assert_eq!(bits.get(8), 0xff);
        assert_eq!(bits.get(8), 0xa5);
        assert!(!bits.overrun());
        assert_eq!(bits.get(8), 0);
        assert!(bits.overrun());
        assert_eq!(bits.pos, 3);
    }

    #[test]
    fn bad_tables_fail() {
        // Three codes of one bit.
        let mut counts = [0u8; 16];
        counts[0] = 3;
        assert!(Table::new(&counts, &[1, 2, 3]).is_err());
        assert!(Table::new(&[0; 16], &[]).is_err());
        counts[0] = 1;
        assert!(Table::new(&counts, &[]).is_err());
    }

    #[test]
    fn extends_signs() {
        assert_eq!(extend(0, 1), -1);
        assert_eq!(extend(1, 1), 1);
        assert_eq!(extend(0b010, 3), -5);
        assert_eq!(extend(0b110, 3), 6);
        assert_eq!(extend(0, 0), 0);
    }
}
