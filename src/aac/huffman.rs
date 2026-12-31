//! Table-driven Huffman decoding for the scale factor and spectral codebooks.

use std::sync::OnceLock;

use crate::aac::DecodeError;
use crate::aac::bits::BitReader;
use crate::aac::huffman_tables as t;

const SUBTABLE: u32 = 1 << 31;
const ROOT_BITS: u32 = 9;

/// Two-level lookup table. A root entry is either a leaf, `(len << 16) | symbol`, or a link to a
/// subtable, `SUBTABLE | (sub_bits << 24) | offset`. Zero marks a bit pattern with no codeword.
pub(crate) struct Vlc {
    table: Vec<u32>,
}

impl Vlc {
    pub fn new(codes: &[(u32, u8)]) -> Self {
        let root = ROOT_BITS;
        let mut table = vec![0u32; 1 << root];
        for (sym, &(code, len)) in codes.iter().enumerate() {
            let len = len as u32;
            if len <= root {
                let base = (code << (root - len)) as usize;
                table[base..base + (1 << (root - len))].fill((len << 16) | sym as u32);
            }
        }
        for prefix in 0..(1u32 << root) {
            let long = || {
                let matches = move |&(c, l): &(u32, u8)| l as u32 > root && c >> (l as u32 - root) == prefix;
                codes.iter().enumerate().filter(move |(_, e)| matches(e))
            };
            let Some(max_len) = long().map(|(_, &(_, l))| l as u32).max() else { continue };
            let sub_bits = max_len - root;
            let offset = table.len();
            table.resize(offset + (1 << sub_bits), 0);
            table[prefix as usize] = SUBTABLE | (sub_bits << 24) | offset as u32;
            for (sym, &(code, len)) in long() {
                let len = len as u32;
                let rest = code & ((1 << (len - root)) - 1);
                let fill = max_len - len;
                let base = offset + (rest << fill) as usize;
                table[base..base + (1 << fill)].fill((len << 16) | sym as u32);
            }
        }
        Self { table }
    }

    #[inline]
    pub fn decode(&self, br: &mut BitReader) -> Result<u32, DecodeError> {
        let mut e = self.table[br.peek(ROOT_BITS) as usize];
        if e & SUBTABLE != 0 {
            let sub_bits = (e >> 24) & 0x7f;
            let offset = (e & 0xff_ffff) as usize;
            let idx = br.peek(ROOT_BITS + sub_bits) & ((1 << sub_bits) - 1);
            e = self.table[offset + idx as usize];
        }
        let len = e >> 16;
        if len == 0 {
            return Err(DecodeError::Invalid("invalid Huffman codeword"));
        }
        br.skip(len as usize)?;
        Ok(e & 0xffff)
    }
}

pub(crate) struct Codebooks {
    pub scalefactor: Vlc,
    pub spectrum: [Vlc; 11],
}

pub(crate) fn codebooks() -> &'static Codebooks {
    static BOOKS: OnceLock<Codebooks> = OnceLock::new();
    BOOKS.get_or_init(|| Codebooks {
        scalefactor: Vlc::new(&t::SCALEFACTOR),
        spectrum: [
            Vlc::new(&t::SPECTRUM1),
            Vlc::new(&t::SPECTRUM2),
            Vlc::new(&t::SPECTRUM3),
            Vlc::new(&t::SPECTRUM4),
            Vlc::new(&t::SPECTRUM5),
            Vlc::new(&t::SPECTRUM6),
            Vlc::new(&t::SPECTRUM7),
            Vlc::new(&t::SPECTRUM8),
            Vlc::new(&t::SPECTRUM9),
            Vlc::new(&t::SPECTRUM10),
            Vlc::new(&t::SPECTRUM11),
        ],
    })
}

/// Reads a sign bit for each nonzero value; a set bit means negative.
#[inline]
fn read_signs(br: &mut BitReader, vals: &mut [i32]) -> Result<(), DecodeError> {
    for v in vals.iter_mut() {
        if *v != 0 && br.read_bit()? {
            *v = -*v;
        }
    }
    Ok(())
}

/// Escape sequence of codebook 11: N one bits, a zero, then an (N + 4)-bit word.
#[inline]
fn read_escape(br: &mut BitReader) -> Result<i32, DecodeError> {
    let mut n = 0;
    while br.read_bit()? {
        n += 1;
        if n > 8 {
            return Err(DecodeError::Invalid("escape sequence too long"));
        }
    }
    Ok((1 << (n + 4)) + br.read(n + 4)? as i32)
}

/// Decodes the quantized values of one band of one window with spectral codebook `cb` (1..=11).
/// `out.len()` is a multiple of four.
pub(crate) fn decode_band(br: &mut BitReader, cb: usize, out: &mut [i32]) -> Result<(), DecodeError> {
    let vlc = &codebooks().spectrum[cb - 1];
    match cb {
        1 | 2 => {
            for q in out.as_chunks_mut::<4>().0 {
                let s = vlc.decode(br)? as i32;
                *q = [s / 27 - 1, s / 9 % 3 - 1, s / 3 % 3 - 1, s % 3 - 1];
            }
        }
        3 | 4 => {
            for q in out.as_chunks_mut::<4>().0 {
                let s = vlc.decode(br)? as i32;
                *q = [s / 27, s / 9 % 3, s / 3 % 3, s % 3];
                read_signs(br, q)?;
            }
        }
        5 | 6 => {
            for q in out.as_chunks_mut::<2>().0 {
                let s = vlc.decode(br)? as i32;
                *q = [s / 9 - 4, s % 9 - 4];
            }
        }
        7..=10 => {
            let m = if cb <= 8 { 8 } else { 13 };
            for q in out.as_chunks_mut::<2>().0 {
                let s = vlc.decode(br)? as i32;
                *q = [s / m, s % m];
                read_signs(br, q)?;
            }
        }
        _ => {
            for q in out.as_chunks_mut::<2>().0 {
                let s = vlc.decode(br)? as i32;
                *q = [s / 17, s % 17];
                // Both sign bits come before the escape words.
                let neg = [q[0] != 0 && br.read_bit()?, q[1] != 0 && br.read_bit()?];
                for (v, n) in q.iter_mut().zip(neg) {
                    if *v == 16 {
                        *v = read_escape(br)?;
                    }
                    if n {
                        *v = -*v;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_books() -> Vec<(&'static str, &'static [(u32, u8)])> {
        vec![
            ("sf", &t::SCALEFACTOR[..]),
            ("1", &t::SPECTRUM1[..]),
            ("2", &t::SPECTRUM2[..]),
            ("3", &t::SPECTRUM3[..]),
            ("4", &t::SPECTRUM4[..]),
            ("5", &t::SPECTRUM5[..]),
            ("6", &t::SPECTRUM6[..]),
            ("7", &t::SPECTRUM7[..]),
            ("8", &t::SPECTRUM8[..]),
            ("9", &t::SPECTRUM9[..]),
            ("10", &t::SPECTRUM10[..]),
            ("11", &t::SPECTRUM11[..]),
        ]
    }

    #[test]
    fn codebooks_are_complete_prefix_codes() {
        for (name, book) in all_books() {
            // Kraft sum of a complete prefix code is exactly one.
            let kraft: f64 = book.iter().map(|&(_, l)| 0.5f64.powi(l as i32)).sum();
            assert!((kraft - 1.0).abs() < 1e-12, "book {name}: kraft {kraft}");
            for (i, &(ci, li)) in book.iter().enumerate() {
                assert!(ci < (1 << li), "book {name}: code {i} wider than its length");
                for &(cj, lj) in &book[i + 1..] {
                    let l = li.min(lj);
                    assert_ne!(ci >> (li - l), cj >> (lj - l), "book {name}: prefix clash");
                }
            }
        }
        assert_eq!(t::SCALEFACTOR.len(), 121);
        assert_eq!(t::SCALEFACTOR[60], (0, 1));
        assert_eq!([t::SPECTRUM1.len(), t::SPECTRUM5.len(), t::SPECTRUM7.len()], [81, 81, 64]);
        assert_eq!([t::SPECTRUM9.len(), t::SPECTRUM11.len()], [169, 289]);
    }

    #[test]
    fn every_codeword_round_trips() {
        for (name, book) in all_books() {
            let vlc = Vlc::new(book);
            for (sym, &(code, len)) in book.iter().enumerate() {
                // Codeword followed by a marker so the length is checked too.
                let bits = ((code as u64) << 1 | 1) << (63 - len as u32);
                let bytes = bits.to_be_bytes();
                let mut br = BitReader::new(&bytes);
                assert_eq!(vlc.decode(&mut br).unwrap(), sym as u32, "book {name}");
                assert!(br.read_bit().unwrap(), "book {name}: wrong length for {sym}");
            }
        }
    }

    #[test]
    fn escape_values() {
        // Codebook 11 pair (16, 0), sign bit 0, escape "0" + 4 bits 0101 -> 16 + 5 = 21.
        let (code, len) = t::SPECTRUM11[16 * 17];
        let mut bits: u64 = code as u64;
        let mut n = len as u32;
        for (v, w) in [(0u64, 1u32), (0, 1), (0b0101, 4)] {
            bits = (bits << w) | v;
            n += w;
        }
        let bytes = (bits << (64 - n)).to_be_bytes();
        let mut q = [0i32; 2];
        decode_band(&mut BitReader::new(&bytes), 11, &mut q).unwrap();
        assert_eq!(q, [21, 0]);
    }
}
