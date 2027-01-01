//! Bit reading for slice data: a reader over the RBSP and the
//! variable-length code tables of CAVLC.

use std::sync::OnceLock;

use super::tables;

/// Zero bytes after the RBSP, so reads past its end need no checks.
pub(super) const PADDING: usize = 8;

/// Reads bits most significant first. The data ends in [`PADDING`] zero
/// bytes; reading past the end gives zeros and [`overrun`](Self::overrun).
pub(super) struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    /// Bits before the padding.
    end: usize,
    /// Where the RBSP stop bit is.
    stop: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8], pos: usize) -> Self {
        debug_assert!(data.len() >= PADDING);
        let body = &data[..data.len() - PADDING];
        let stop = body.iter().rposition(|&b| b != 0).map_or(0, |last| last * 8 + 7 - body[last].trailing_zeros() as usize);
        Self { data, pos, end: body.len() * 8, stop }
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn overrun(&self) -> bool {
        self.pos > self.end
    }

    /// The next 32 bits without reading them.
    #[inline(always)]
    pub fn peek(&self) -> u32 {
        let at = (self.pos >> 3).min(self.data.len() - PADDING);
        let word = u64::from_be_bytes(self.data[at..at + 8].try_into().unwrap());
        let shift = if self.pos >> 3 > at { 64 } else { self.pos & 7 };
        if shift >= 64 { 0 } else { ((word << shift) >> 32) as u32 }
    }

    #[inline(always)]
    pub fn skip(&mut self, n: u32) {
        self.pos += n as usize;
    }

    #[inline(always)]
    pub fn bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek() >> (32 - n);
        self.pos += n as usize;
        v
    }

    #[inline(always)]
    pub fn bit(&mut self) -> u32 {
        self.bits(1)
    }

    /// Exp-Golomb unsigned; codes longer than 32 bits read as `u32::MAX`.
    #[inline(always)]
    pub fn ue(&mut self) -> u32 {
        let p = self.peek();
        let zeros = p.leading_zeros();
        if zeros < 16 {
            self.pos += (2 * zeros + 1) as usize;
            return (p >> (31 - 2 * zeros)) - 1;
        }
        self.skip(zeros);
        if zeros > 31 {
            self.pos = self.end + 1;
            return u32::MAX;
        }
        self.bits(zeros + 1).wrapping_sub(1)
    }

    #[inline(always)]
    pub fn se(&mut self) -> i32 {
        let k = self.ue() as i64;
        (if k & 1 == 1 { (k + 1) / 2 } else { -(k / 2) }) as i32
    }

    /// Whether slice data goes on: bits remain before the RBSP stop bit.
    pub fn more_rbsp_data(&self) -> bool {
        self.pos < self.stop
    }
}

/// A prefix code: a table read by the first [`FIRST`] bits, with second
/// level tables for longer codes. Entries pack a symbol, a length and
/// whether they point at a second level.
pub(super) struct Vlc {
    entries: Vec<u32>,
}

const FIRST: u32 = 8;
const SUB: u32 = 1 << 31;

impl Vlc {
    /// A table from `(code, symbol)`, codes as strings of 0 and 1.
    fn new<'s>(codes: impl Iterator<Item = (&'s str, u16)> + Clone) -> Self {
        let parsed: Vec<(u32, u32, u16)> = codes.map(|(c, s)| (u32::from_str_radix(c, 2).unwrap(), c.len() as u32, s)).collect();
        let mut entries = vec![0u32; 1 << FIRST];
        for &(code, len, sym) in parsed.iter().filter(|c| c.1 <= FIRST) {
            let base = (code << (FIRST - len)) as usize;
            for e in &mut entries[base..base + (1 << (FIRST - len))] {
                *e = sym as u32 | len << 16;
            }
        }
        for prefix in 0..1u32 << FIRST {
            let long: Vec<&(u32, u32, u16)> = parsed.iter().filter(|c| c.1 > FIRST && c.0 >> (c.1 - FIRST) == prefix).collect();
            let Some(depth) = long.iter().map(|c| c.1 - FIRST).max() else {
                continue;
            };
            let offset = entries.len() as u32;
            entries[prefix as usize] = SUB | offset | depth << 16;
            entries.resize(entries.len() + (1 << depth), 0);
            for &&(code, len, sym) in &long {
                let rest = code & ((1 << (len - FIRST)) - 1);
                let base = (offset + (rest << (depth - (len - FIRST)))) as usize;
                for e in &mut entries[base..base + (1 << (depth - (len - FIRST)))] {
                    *e = sym as u32 | len << 16;
                }
            }
        }
        Self { entries }
    }

    /// The next symbol, or `None` for bits that start no code.
    #[inline(always)]
    pub fn read(&self, r: &mut Reader) -> Option<u16> {
        let p = r.peek();
        let mut e = self.entries[(p >> (32 - FIRST)) as usize];
        if e & SUB != 0 {
            let depth = (e >> 16) & 0xff;
            let at = (e & 0xffff) + ((p << FIRST) >> (32 - depth));
            e = self.entries[at as usize];
        }
        let len = (e >> 16) & 0xff;
        if len == 0 {
            return None;
        }
        r.skip(len);
        Some(e as u16)
    }
}

/// The CAVLC tables: coeff_token by nC class (symbols TotalCoeff * 4 +
/// TrailingOnes), total_zeros by tzVlcIndex, and run_before by zerosLeft.
pub(super) struct Tables {
    pub coeff_token: [Vlc; 6],
    pub total_zeros: Vec<Vlc>,
    pub total_zeros_dc: Vec<Vlc>,
    pub total_zeros_dc422: Vec<Vlc>,
    pub run_before: Vec<Vlc>,
}

pub(super) fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let token = |t: &[(u8, u8, &'static str)]| Vlc::new(t.iter().map(|&(total, ones, code)| (code, (total as u16) << 2 | ones as u16)));
        let indexed = |t: &[&'static str]| Vlc::new(t.iter().enumerate().map(|(i, &c)| (c, i as u16)));
        Tables {
            coeff_token: [
                token(&tables::NC0),
                token(&tables::NC2),
                token(&tables::NC4),
                token(&tables::NC8),
                token(&tables::DC420),
                token(&tables::DC422),
            ],
            total_zeros: tables::TOTAL_ZEROS.iter().map(|t| indexed(t)).collect(),
            total_zeros_dc: tables::TOTAL_ZEROS_DC.iter().map(|t| indexed(t)).collect(),
            total_zeros_dc422: tables::TOTAL_ZEROS_DC422.iter().map(|t| indexed(t)).collect(),
            run_before: tables::RUN_BEFORE.iter().map(|t| indexed(t)).collect(),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn padded(bytes: &[u8]) -> Vec<u8> {
        let mut v = bytes.to_vec();
        v.extend_from_slice(&[0; PADDING]);
        v
    }

    #[test]
    fn reads_exp_golomb_and_bits() {
        // 1, 010, 011, 00100, then 0xA in 4 bits, then 0001000 (ue 7).
        let data = padded(&[0b1010_0110, 0b0100_1010, 0b0001_0000]);
        let mut r = Reader::new(&data, 0);
        assert_eq!((r.ue(), r.ue(), r.se(), r.ue()), (0, 1, -1, 3));
        assert_eq!(r.bits(4), 0xA);
        assert_eq!(r.ue(), 7);
        assert!(!r.overrun());
    }

    #[test]
    fn decodes_every_code_of_every_table() {
        let t = tables();
        let check = |vlc: &Vlc, code: &str, sym: u16| {
            let mut bytes = [0u8; 4];
            for (i, c) in code.bytes().enumerate() {
                bytes[i / 8] |= (c - b'0') << (7 - i % 8);
            }
            let data = padded(&bytes);
            let mut r = Reader::new(&data, 0);
            assert_eq!(vlc.read(&mut r), Some(sym), "{code}");
            assert_eq!(r.position(), code.len());
        };
        for (vlc, table) in t.coeff_token.iter().zip([&tables::NC0[..], &tables::NC2, &tables::NC4, &tables::NC8, &tables::DC420, &tables::DC422]) {
            for &(total, ones, code) in table {
                check(vlc, code, (total as u16) << 2 | ones as u16);
            }
        }
        let zeros = t.total_zeros.iter().zip(tables::TOTAL_ZEROS).chain(t.total_zeros_dc.iter().zip(tables::TOTAL_ZEROS_DC));
        let zeros = zeros.chain(t.total_zeros_dc422.iter().zip(tables::TOTAL_ZEROS_DC422));
        for (vlc, table) in zeros.chain(t.run_before.iter().zip(tables::RUN_BEFORE)) {
            for (i, code) in table.iter().enumerate() {
                check(vlc, code, i as u16);
            }
        }
    }
}
