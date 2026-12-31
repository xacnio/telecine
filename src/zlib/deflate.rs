//! Deflating, RFC 1951: matches found through chains of places with the
//! same four bytes, lazily from level 4, in blocks of dynamic, fixed or no
//! codes, whichever is smallest.

use super::inflate::{DIST_EXTRA, LENGTH_EXTRA, ORDER};
use crate::webp::{limited_lengths, Bits, Code};

const WINDOW: usize = 1 << 15;
const HASH_BITS: u32 = 15;
const MIN_MATCH: usize = 3;
/// Bytes the hash covers: three-byte matches are seldom worth their codes,
/// and leaving them out keeps the chains short.
const HASHED: usize = 4;
const MAX_MATCH: usize = 258;
/// Matches of the shortest length farther than this cost more than literals.
const TOO_FAR: usize = 4096;
/// Symbols in a block before it is written.
const BLOCK: usize = 1 << 15;
const NONE: u32 = u32::MAX;
/// A token with this bit is a match: length less 3 in bits 16 to 23,
/// distance less 1 below; without it, a literal byte.
const MATCH: u32 = 1 << 31;

/// Candidates looked at, a long enough match, and how short a match must
/// be to wait for a longer one at the next byte.
struct Level {
    chain: usize,
    nice: usize,
    lazy: usize,
}

const LEVELS: [Level; 9] = [
    Level { chain: 4, nice: 16, lazy: 0 },
    Level { chain: 8, nice: 32, lazy: 0 },
    Level { chain: 16, nice: 64, lazy: 0 },
    Level { chain: 16, nice: 128, lazy: 8 },
    Level { chain: 32, nice: 128, lazy: 16 },
    Level { chain: 64, nice: MAX_MATCH, lazy: 16 },
    Level { chain: 128, nice: MAX_MATCH, lazy: 32 },
    Level { chain: 256, nice: MAX_MATCH, lazy: 128 },
    Level { chain: 1024, nice: MAX_MATCH, lazy: MAX_MATCH },
];

/// `data` as a raw deflate stream at `level` from 0 (stored) to 9 (smallest).
pub(crate) fn deflate(data: &[u8], level: u8) -> Vec<u8> {
    let mut w = Bits::default();
    if level == 0 || data.is_empty() {
        stored(&mut w, data, true);
        return w.finish();
    }
    let level = &LEVELS[level.min(9) as usize - 1];
    let mut m = Matcher { data, head: vec![NONE; 1 << HASH_BITS], prev: vec![NONE; WINDOW], chain: level.chain, nice: level.nice };
    let mut tokens = Vec::with_capacity(BLOCK + 2);
    let mut start = 0;
    let mut i = 0;
    let mut waiting = None;
    while i < data.len() {
        if tokens.len() >= BLOCK && waiting.is_none() {
            block(&mut w, &tokens, &data[start..i], false);
            tokens.clear();
            start = i;
        }
        let (length, distance) = match waiting.take() {
            Some(found) => found,
            None => {
                let found = m.find(i);
                m.insert(i);
                found
            }
        };
        if length < MIN_MATCH {
            tokens.push(data[i] as u32);
            i += 1;
            continue;
        }
        let mut inserted = i + 1;
        if length < level.lazy && i + 1 < data.len() {
            let next = m.find(i + 1);
            m.insert(i + 1);
            if next.0 > length {
                tokens.push(data[i] as u32);
                i += 1;
                waiting = Some(next);
                continue;
            }
            inserted = i + 2;
        }
        tokens.push(MATCH | ((length - MIN_MATCH) as u32) << 16 | (distance - 1) as u32);
        for k in inserted..i + length {
            m.insert(k);
        }
        i += length;
    }
    block(&mut w, &tokens, &data[start..], true);
    w.finish()
}

struct Matcher<'a> {
    data: &'a [u8],
    /// The latest place of each hash.
    head: Vec<u32>,
    /// The place before, with the same hash, of each place in the window.
    prev: Vec<u32>,
    chain: usize,
    nice: usize,
}

impl Matcher<'_> {
    #[inline(always)]
    fn hash(&self, i: usize) -> usize {
        let d = self.data;
        let v = u32::from_le_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]]);
        (v.wrapping_mul(0x9e37_79b1) >> (32 - HASH_BITS)) as usize
    }

    #[inline(always)]
    fn insert(&mut self, i: usize) {
        if i + HASHED <= self.data.len() {
            let h = self.hash(i);
            self.prev[i & (WINDOW - 1)] = self.head[h];
            self.head[h] = i as u32;
        }
    }

    /// The longest match for `i` among earlier places: length and distance.
    fn find(&self, i: usize) -> (usize, usize) {
        let data = self.data;
        if i + HASHED > data.len() {
            return (0, 0);
        }
        let max = (data.len() - i).min(MAX_MATCH);
        let mut best = (MIN_MATCH - 1, 0);
        let mut candidate = self.head[self.hash(i)];
        let mut tries = self.chain;
        while candidate != NONE && tries > 0 {
            let c = candidate as usize;
            let distance = i - c;
            if distance > WINDOW {
                break;
            }
            if data[c + best.0] == data[i + best.0] {
                let length = match_length(data, c, i, max);
                if length > best.0 {
                    best = (length, distance);
                    if length >= self.nice || length == max {
                        break;
                    }
                }
            }
            candidate = self.prev[c & (WINDOW - 1)];
            tries -= 1;
        }
        if best.0 < MIN_MATCH || (best.0 == MIN_MATCH && best.1 > TOO_FAR) {
            return (0, 0);
        }
        best
    }
}

/// How many bytes from `a` and `b` are the same, at most `max`.
#[inline(always)]
fn match_length(data: &[u8], a: usize, b: usize, max: usize) -> usize {
    let mut n = 0;
    while n + 8 <= max {
        let x = u64::from_le_bytes(data[a + n..a + n + 8].try_into().unwrap_or_default())
            ^ u64::from_le_bytes(data[b + n..b + n + 8].try_into().unwrap_or_default());
        if x != 0 {
            return n + (x.trailing_zeros() / 8) as usize;
        }
        n += 8;
    }
    while n < max && data[a + n] == data[b + n] {
        n += 1;
    }
    n
}

/// A match length's symbol less 257, its extra bits and their count.
fn length_symbol(length: usize) -> (usize, u32, u32) {
    let l = length - MIN_MATCH;
    if length == MAX_MATCH {
        return (28, 0, 0);
    }
    if l < 8 {
        return (l, 0, 0);
    }
    let high = usize::BITS - 1 - l.leading_zeros();
    (4 * (high as usize - 1) + (l >> (high - 2) & 3), (l & ((1 << (high - 2)) - 1)) as u32, high - 2)
}

/// A distance's symbol, its extra bits and their count.
fn distance_symbol(distance: usize) -> (usize, u32, u32) {
    let d = distance - 1;
    if d < 4 {
        return (d, 0, 0);
    }
    let high = usize::BITS - 1 - d.leading_zeros();
    (2 * high as usize + (d >> (high - 1) & 1), (d & ((1 << (high - 1)) - 1)) as u32, high - 1)
}

/// `raw` as stored blocks.
fn stored(w: &mut Bits, raw: &[u8], last: bool) {
    let mut parts = raw.chunks(0xffff).peekable();
    if raw.is_empty() {
        w.put(last as u32, 1);
        w.put(0, 2);
        w.align();
        w.put(0, 16);
        w.put(0xffff, 16);
    }
    while let Some(part) = parts.next() {
        w.put((last && parts.peek().is_none()) as u32, 1);
        w.put(0, 2);
        w.align();
        w.put(part.len() as u32, 16);
        w.put(!(part.len() as u32) & 0xffff, 16);
        for &b in part {
            w.put(b as u32, 8);
        }
    }
}

/// Code lengths in runs: a symbol from 0 to 18, its extra bits and their count.
fn runs(lengths: &[u8]) -> Vec<(u8, u32, u32)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < lengths.len() {
        let l = lengths[i];
        let n = lengths[i..].iter().take_while(|&&x| x == l).count();
        let mut left = n;
        if l == 0 {
            while left >= 11 {
                let k = left.min(138);
                out.push((18, (k - 11) as u32, 7));
                left -= k;
            }
            if left >= 3 {
                out.push((17, (left - 3) as u32, 3));
                left = 0;
            }
        } else {
            out.push((l, 0, 0));
            left -= 1;
            while left >= 3 {
                let k = left.min(6);
                out.push((16, (k - 3) as u32, 2));
                left -= k;
            }
        }
        out.extend(std::iter::repeat_n((l, 0, 0), left));
        i += n;
    }
    out
}

/// Writes `tokens` as one block, which covers `raw`.
fn block(w: &mut Bits, tokens: &[u32], raw: &[u8], last: bool) {
    let mut lit = [0u32; 286];
    let mut dist = [0u32; 30];
    for &t in tokens {
        if t & MATCH == 0 {
            lit[t as usize] += 1;
        } else {
            lit[257 + length_symbol((t >> 16 & 0xff) as usize + MIN_MATCH).0] += 1;
            dist[distance_symbol((t & 0xffff) as usize + 1).0] += 1;
        }
    }
    lit[256] = 1;
    let extra: u64 = (0..29).map(|s| lit[257 + s] as u64 * LENGTH_EXTRA[s] as u64).sum::<u64>()
        + (0..30).map(|s| dist[s] as u64 * DIST_EXTRA[s] as u64).sum::<u64>();
    let cost = |lit_len: &[u8], dist_len: &[u8]| -> u64 {
        extra
            + lit.iter().zip(lit_len).map(|(&c, &l)| c as u64 * l as u64).sum::<u64>()
            + dist.iter().zip(dist_len).map(|(&c, &l)| c as u64 * l as u64).sum::<u64>()
    };

    let lit_len = limited_lengths(&lit, 15);
    let dist_len = limited_lengths(&dist, 15);
    let literals = lit_len.iter().rposition(|&l| l > 0).map_or(257, |p| (p + 1).max(257));
    let distances = dist_len.iter().rposition(|&l| l > 0).map_or(1, |p| p + 1);
    let all: Vec<u8> = lit_len[..literals].iter().chain(&dist_len[..distances]).copied().collect();
    let runs = runs(&all);
    let mut run_counts = [0u32; 19];
    for &(s, _, _) in &runs {
        run_counts[s as usize] += 1;
    }
    let run_len = limited_lengths(&run_counts, 7);
    let order = ORDER.iter().rposition(|&s| run_len[s] > 0).map_or(4, |p| (p + 1).max(4));
    let header = 14 + 3 * order as u64 + runs.iter().map(|&(s, _, bits)| (run_len[s as usize] as u32 + bits) as u64).sum::<u64>();
    let dynamic = header + cost(&lit_len, &dist_len);

    let mut fixed_lit = vec![8u8; 288];
    fixed_lit[144..256].fill(9);
    fixed_lit[256..280].fill(7);
    let fixed = cost(&fixed_lit, &[5; 30]);
    let plain = (raw.len() as u64 + 5 * raw.len().div_ceil(0xffff).max(1) as u64) * 8 + 7;

    if plain <= dynamic.min(fixed) + 3 {
        stored(w, raw, last);
        return;
    }
    w.put(last as u32, 1);
    let (lit_code, dist_code) = if fixed <= dynamic {
        w.put(1, 2);
        (Code::new(fixed_lit), Code::new(vec![5; 30]))
    } else {
        w.put(2, 2);
        w.put(literals as u32 - 257, 5);
        w.put(distances as u32 - 1, 5);
        w.put(order as u32 - 4, 4);
        for &s in &ORDER[..order] {
            w.put(run_len[s] as u32, 3);
        }
        let run_code = Code::new(run_len);
        for (s, bits, count) in runs {
            run_code.put(w, s as usize);
            w.put(bits, count);
        }
        (Code::new(lit_len), Code::new(dist_len))
    };
    for &t in tokens {
        if t & MATCH == 0 {
            lit_code.put(w, t as usize);
            continue;
        }
        let (s, bits, count) = length_symbol((t >> 16 & 0xff) as usize + MIN_MATCH);
        lit_code.put(w, 257 + s);
        w.put(bits, count);
        let (s, bits, count) = distance_symbol((t & 0xffff) as usize + 1);
        dist_code.put(w, s);
        w.put(bits, count);
    }
    lit_code.put(w, 256);
}

#[cfg(test)]
mod tests {
    use super::super::inflate::{DIST_BASE, LENGTH_BASE};
    use super::*;

    #[test]
    fn symbols_of_lengths_and_distances() {
        for length in MIN_MATCH..=MAX_MATCH {
            let (s, bits, count) = length_symbol(length);
            assert_eq!(LENGTH_EXTRA[s] as u32, count, "{length}");
            assert_eq!(LENGTH_BASE[s] as usize + bits as usize, length);
        }
        for distance in 1..=WINDOW {
            let (s, bits, count) = distance_symbol(distance);
            assert_eq!(DIST_EXTRA[s] as u32, count, "{distance}");
            assert_eq!(DIST_BASE[s] as usize + bits as usize, distance);
        }
    }

    #[test]
    fn runs_cover_the_lengths() {
        let lengths: Vec<u8> = [vec![0; 200], vec![5; 9], vec![0; 4], vec![3; 2], vec![0; 12], vec![7]].concat();
        let mut back = Vec::new();
        for (s, bits, _) in runs(&lengths) {
            match s {
                16 => back.extend(std::iter::repeat_n(*back.last().unwrap(), 3 + bits as usize)),
                17 => back.extend(std::iter::repeat_n(0, 3 + bits as usize)),
                18 => back.extend(std::iter::repeat_n(0, 11 + bits as usize)),
                l => back.push(l),
            }
        }
        assert_eq!(back, lengths);
    }
}
