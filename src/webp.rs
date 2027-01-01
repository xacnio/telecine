//! WebP files. Lossless (VP8L): the green channel taken out of red and blue,
//! each pixel predicted from its neighbours, backward references and prefix
//! codes, or with 256 colours or fewer, indices into a colour table. Lossy: one VP8 key frame, in `vp8`. Decoding of both and of
//! animations in `decode`, `vp8l` and `vp8`; animations written in
//! `animate`.

mod animate;
mod decode;
pub(crate) mod vp8;
mod vp8l;

pub(crate) use animate::encode as encode_animation;
pub(crate) use decode::{decode, icc_profile, is_webp, over};

use crate::error::{Error, Result};

/// A lossy WebP file of `width` x `height` BGRA pixels at `quality` from 1
/// to 100, transparency in an alpha chunk.
pub(crate) fn lossy(width: u32, height: u32, bgra: &[u8], quality: u8) -> Result<Vec<u8>> {
    vp8::lossy(width, height, bgra, quality).map_err(|err| Error::Unsupported(format!("WebP: {err}")))
}

/// Longest side WebP takes.
pub(crate) const MAX_SIDE: u32 = 16384;
/// Predictor blocks are `1 << BLOCK_BITS` pixels a side.
const BLOCK_BITS: u32 = 4;
/// Prefix codes of the green channel and lengths, red, blue, alpha and distances.
const ALPHABETS: [usize; 5] = [256 + 24, 256, 256, 256, 40];
const MIN_MATCH: usize = 3;
/// Farthest a copy reaches back: forty distance prefixes, less the 120
/// short codes.
const MAX_DISTANCE: usize = (1 << 20) - 120;
const MAX_MATCH: usize = 4096;
/// Candidates looked at for each backward reference.
const CHAIN: usize = 48;
/// Order the code length code's own lengths are written in.
const LENGTH_ORDER: [usize; 19] = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// A WebP file of BGRA pixels, top row first.
pub(crate) fn lossless(width: u32, height: u32, bgra: &[u8]) -> Result<Vec<u8>> {
    let data = vp8l_bitstream(width, height, bgra)?;
    let mut out = Vec::with_capacity(data.len() + 21);
    let padded = data.len() + (data.len() & 1);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((4 + 8 + padded) as u32).to_le_bytes());
    out.extend_from_slice(b"WEBPVP8L");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    if data.len() & 1 == 1 {
        out.push(0);
    }
    Ok(out)
}

/// The payload of a VP8L chunk of BGRA pixels.
pub(crate) fn vp8l_bitstream(width: u32, height: u32, bgra: &[u8]) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || width > MAX_SIDE || height > MAX_SIDE {
        return Err(Error::Unsupported(format!("WebP pictures are 1 to {MAX_SIDE} pixels a side")));
    }
    let argb: Vec<u32> =
        bgra.as_chunks::<4>().0.iter().map(|p| u32::from_be_bytes([p[3], p[2], p[1], p[0]])).collect();
    let (width, height) = (width as usize, height as usize);
    let full = predicted(&argb, width, height);
    // Few colours: indices into a table, kept when smaller.
    Ok(match colours(&argb) {
        Some(table) => {
            let indexed = indexed(&argb, width, height, &table);
            if indexed.len() < full.len() { indexed } else { full }
        }
        None => full,
    })
}

/// The header: signature, size and whether any pixel is see-through.
fn header(argb: &[u32], width: usize, height: usize) -> Bits {
    let mut w = Bits::default();
    w.put(0x2f, 8);
    w.put(width as u32 - 1, 14);
    w.put(height as u32 - 1, 14);
    w.put(argb.iter().any(|p| p >> 24 != 0xff) as u32, 1);
    w.put(0, 3);
    w
}

/// Green taken out of red and blue, then each pixel predicted.
fn predicted(argb: &[u32], width: usize, height: usize) -> Vec<u8> {
    let mut w = header(argb, width, height);
    // Subtract green.
    w.put(1, 1);
    w.put(2, 2);
    let argb: Vec<u32> = argb
        .iter()
        .map(|&p| {
            let g = (p >> 8) & 0xff;
            let r = ((p >> 16).wrapping_sub(g)) & 0xff;
            let b = p.wrapping_sub(g) & 0xff;
            (p & 0xff00_ff00) | r << 16 | b
        })
        .collect();

    // Predictor, its modes as a picture of their own.
    let (modes, mw) = choose_modes(&argb, width, height);
    w.put(1, 1);
    w.put(0, 2);
    w.put(BLOCK_BITS - 2, 3);
    let mode_pixels: Vec<u32> = modes.iter().map(|&m| 0xff00_0000 | (m as u32) << 8).collect();
    entropy_image(&mut w, &literals(&mode_pixels), false);
    let residuals = predict(&argb, width, height, &modes, mw);
    w.put(0, 1);

    // The image: no colour cache, one group of prefix codes.
    entropy_image(&mut w, &backward_references(&residuals, width), true);
    w.finish()
}

/// The distinct colours, sorted, when there are 256 or fewer.
fn colours(argb: &[u32]) -> Option<Vec<u32>> {
    let mut seen = std::collections::HashSet::new();
    for &p in argb {
        if seen.insert(p) && seen.len() > 256 {
            return None;
        }
    }
    let mut table: Vec<u32> = seen.into_iter().collect();
    table.sort_unstable();
    Some(table)
}

/// Each pixel as its index in `table`; up to eight indices share a pixel
/// when the table is small.
fn indexed(argb: &[u32], width: usize, height: usize, table: &[u32]) -> Vec<u8> {
    let mut w = header(argb, width, height);
    w.put(1, 1);
    w.put(3, 2);
    w.put(table.len() as u32 - 1, 8);
    // The table, each entry less the one before.
    let deltas: Vec<u32> = table.iter().enumerate().map(|(i, &c)| if i == 0 { c } else { minus(c, table[i - 1]) }).collect();
    entropy_image(&mut w, &literals(&deltas), false);
    w.put(0, 1);

    let width_bits = match table.len() {
        0..=2 => 3,
        3..=4 => 2,
        5..=16 => 1,
        _ => 0,
    };
    let bits = 8 >> width_bits;
    let per = 1 << width_bits;
    let pw = width.div_ceil(per);
    let mut packed = vec![0xff00_0000u32; pw * height];
    for (y, row) in argb.chunks_exact(width).enumerate() {
        for (x, p) in row.iter().enumerate() {
            let index = table.binary_search(p).unwrap_or(0) as u32;
            packed[y * pw + x / per] |= index << (8 + (x % per) as u32 * bits);
        }
    }
    entropy_image(&mut w, &backward_references(&packed, pw), true);
    w.finish()
}

/// Bits, first ones in the low bits of each byte.
#[derive(Default)]
pub(crate) struct Bits {
    out: Vec<u8>,
    acc: u64,
    used: u32,
}

impl Bits {
    pub(crate) fn put(&mut self, value: u32, count: u32) {
        debug_assert!(count <= 32 && (count == 32 || value >> count == 0));
        self.acc |= (value as u64) << self.used;
        self.used += count;
        while self.used >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.used -= 8;
        }
    }

    /// Zeros up to the next byte.
    pub(crate) fn align(&mut self) {
        self.put(0, (8 - self.used) % 8);
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        if self.used > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

/// A pixel as it is, or a copy of `length` pixels from `distance` back,
/// `distance` already as its distance code.
#[derive(Clone, Copy)]
enum Token {
    Pixel(u32),
    Copy { length: u32, code: u32 },
}

fn literals(pixels: &[u32]) -> Vec<Token> {
    pixels.iter().map(|&p| Token::Pixel(p)).collect()
}

fn average(a: u32, b: u32) -> u32 {
    (((a ^ b) & 0xfefe_fefe) >> 1) + (a & b)
}

fn channels(p: u32) -> [i32; 4] {
    [(p >> 24) as i32, (p >> 16 & 0xff) as i32, (p >> 8 & 0xff) as i32, (p & 0xff) as i32]
}

fn pack(c: [i32; 4]) -> u32 {
    (c[0] as u32) << 24 | (c[1] as u32) << 16 | (c[2] as u32) << 8 | c[3] as u32
}

fn select(l: u32, t: u32, tl: u32) -> u32 {
    let (l4, t4, tl4) = (channels(l), channels(t), channels(tl));
    let (mut to_l, mut to_t) = (0, 0);
    for i in 0..4 {
        let estimate = l4[i] + t4[i] - tl4[i];
        to_l += (estimate - l4[i]).abs();
        to_t += (estimate - t4[i]).abs();
    }
    if to_l < to_t { l } else { t }
}

fn clamp_add_subtract_full(a: u32, b: u32, c: u32) -> u32 {
    let (a, b, c) = (channels(a), channels(b), channels(c));
    pack(std::array::from_fn(|i| (a[i] + b[i] - c[i]).clamp(0, 255)))
}

fn clamp_add_subtract_half(a: u32, b: u32) -> u32 {
    let (a, b) = (channels(a), channels(b));
    pack(std::array::from_fn(|i| (a[i] + (a[i] - b[i]) / 2).clamp(0, 255)))
}

/// What predictor `mode` makes of the pixel at `i`, not on the top row or
/// left column. The right column's top right is the row's first pixel.
fn prediction(px: &[u32], i: usize, w: usize, mode: u8) -> u32 {
    let (l, t, tl, tr) = (px[i - 1], px[i - w], px[i - w - 1], px[i - w + 1]);
    match mode {
        0 => 0xff00_0000,
        1 => l,
        2 => t,
        3 => tr,
        4 => tl,
        5 => average(average(l, tr), t),
        6 => average(l, tl),
        7 => average(l, t),
        8 => average(tl, t),
        9 => average(t, tr),
        10 => average(average(l, tl), average(t, tr)),
        11 => select(l, t, tl),
        12 => clamp_add_subtract_full(l, t, tl),
        _ => clamp_add_subtract_half(average(l, t), tl),
    }
}

/// Each channel of `a - b`.
fn minus(a: u32, b: u32) -> u32 {
    let mut out = 0;
    for shift in [0, 8, 16, 24] {
        out |= (((a >> shift) as u8).wrapping_sub((b >> shift) as u8) as u32) << shift;
    }
    out
}

/// How costly a residual looks: the size of its channels as signed bytes.
fn cost(r: u32) -> u32 {
    r.to_le_bytes().iter().map(|&c| (c as i8).unsigned_abs() as u32).sum()
}

/// The predictor mode of each block, and the blocks across.
fn choose_modes(px: &[u32], w: usize, h: usize) -> (Vec<u8>, usize) {
    let size = 1usize << BLOCK_BITS;
    let (mw, mh) = (w.div_ceil(size), h.div_ceil(size));
    let mut modes = vec![0u8; mw * mh];
    for by in 0..mh {
        for bx in 0..mw {
            let mut costs = [0u32; 14];
            for y in (by * size).max(1)..((by + 1) * size).min(h) {
                for x in (bx * size).max(1)..((bx + 1) * size).min(w) {
                    let i = y * w + x;
                    for (mode, c) in costs.iter_mut().enumerate() {
                        *c += cost(minus(px[i], prediction(px, i, w, mode as u8)));
                    }
                }
            }
            modes[by * mw + bx] = (0..14).min_by_key(|&m| costs[m]).unwrap_or(0) as u8;
        }
    }
    (modes, mw)
}

fn predict(px: &[u32], w: usize, h: usize, modes: &[u8], mw: usize) -> Vec<u32> {
    let mut out = vec![0u32; px.len()];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let guess = match (x, y) {
                (0, 0) => 0xff00_0000,
                (_, 0) => px[i - 1],
                (0, _) => px[i - w],
                _ => prediction(px, i, w, modes[(y >> BLOCK_BITS) * mw + (x >> BLOCK_BITS)]),
            };
            out[i] = minus(px[i], guess);
        }
    }
    out
}

/// Pixels with runs and repeats turned into copies, found through chains of
/// earlier places that start with the same two pixels.
fn backward_references(px: &[u32], width: usize) -> Vec<Token> {
    const HASH_BITS: u32 = 16;
    let hash = |i: usize| {
        let mixed = (px[i] as u64).wrapping_mul(0x9E37_79B1) ^ (px[i + 1] as u64).rotate_left(17).wrapping_mul(0x85EB_CA6B);
        (mixed >> 7) as usize & ((1 << HASH_BITS) - 1)
    };
    let mut head = vec![usize::MAX; 1 << HASH_BITS];
    let mut prev = vec![usize::MAX; px.len()];
    let mut tokens = Vec::with_capacity(px.len() / 2);
    let insert = |i: usize, head: &mut Vec<usize>, prev: &mut Vec<usize>| {
        if i + 1 < px.len() {
            let h = hash(i);
            prev[i] = head[h];
            head[h] = i;
        }
    };
    let mut i = 0;
    while i < px.len() {
        let limit = (px.len() - i).min(MAX_MATCH);
        let mut best = (0usize, 0usize);
        if limit >= MIN_MATCH {
            let run = |from: usize| (0..limit).take_while(|&k| px[from + k] == px[i + k]).count();
            // The pixel to the left and the one above first: their codes are short.
            for distance in [1, width] {
                if distance <= i {
                    let length = run(i - distance);
                    if length > best.0 {
                        best = (length, distance);
                    }
                }
            }
            let mut candidate = head[hash(i)];
            let mut tries = 0;
            while candidate != usize::MAX && i - candidate <= MAX_DISTANCE && tries < CHAIN && best.0 < limit {
                let length = run(candidate);
                if length > best.0 + 1 {
                    best = (length, i - candidate);
                }
                candidate = prev[candidate];
                tries += 1;
            }
        }
        if best.0 >= MIN_MATCH {
            let (length, distance) = best;
            let code = match distance {
                1 => 2,
                d if d == width => 1,
                d => d as u32 + 120,
            };
            tokens.push(Token::Copy { length: length as u32, code });
            for k in i..i + length {
                insert(k, &mut head, &mut prev);
            }
            i += length;
        } else {
            tokens.push(Token::Pixel(px[i]));
            insert(i, &mut head, &mut prev);
            i += 1;
        }
    }
    tokens
}

/// A length or distance code as a prefix symbol, its extra bits and their count.
fn prefix(value: u32) -> (u32, u32, u32) {
    let d = value - 1;
    if d < 4 {
        return (d, 0, 0);
    }
    let high = 31 - d.leading_zeros();
    let second = (d >> (high - 1)) & 1;
    let extra = high - 1;
    (2 * high + second, d & ((1 << extra) - 1), extra)
}

/// The colour cache bit, then for the main image the meta prefix bit, then
/// the five prefix codes and the tokens.
fn entropy_image(w: &mut Bits, tokens: &[Token], main: bool) {
    w.put(0, 1);
    if main {
        w.put(0, 1);
    }
    let mut counts: [Vec<u32>; 5] = ALPHABETS.map(|n| vec![0u32; n]);
    for token in tokens {
        match *token {
            Token::Pixel(p) => {
                counts[0][(p >> 8 & 0xff) as usize] += 1;
                counts[1][(p >> 16 & 0xff) as usize] += 1;
                counts[2][(p & 0xff) as usize] += 1;
                counts[3][(p >> 24) as usize] += 1;
            }
            Token::Copy { length, code } => {
                counts[0][256 + prefix(length).0 as usize] += 1;
                counts[4][prefix(code).0 as usize] += 1;
            }
        }
    }
    let codes: Vec<Code> = counts.iter().map(|c| Code::write(w, c)).collect();
    for token in tokens {
        match *token {
            Token::Pixel(p) => {
                codes[0].put(w, (p >> 8 & 0xff) as usize);
                codes[1].put(w, (p >> 16 & 0xff) as usize);
                codes[2].put(w, (p & 0xff) as usize);
                codes[3].put(w, (p >> 24) as usize);
            }
            Token::Copy { length, code } => {
                let (symbol, extra, bits) = prefix(length);
                codes[0].put(w, 256 + symbol as usize);
                w.put(extra, bits);
                let (symbol, extra, bits) = prefix(code);
                codes[4].put(w, symbol as usize);
                w.put(extra, bits);
            }
        }
    }
}

/// A canonical prefix code: each symbol's length and its bits, reversed for
/// writing low bit first.
pub(crate) struct Code {
    lengths: Vec<u8>,
    bits: Vec<u16>,
}

impl Code {
    pub(crate) fn new(lengths: Vec<u8>) -> Self {
        let mut count = [0u16; 16];
        for &l in &lengths {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut next = [0u16; 16];
        let mut code = 0u16;
        for len in 1..16 {
            code = (code + count[len - 1]) << 1;
            next[len] = code;
        }
        let bits = lengths
            .iter()
            .map(|&l| {
                if l == 0 {
                    return 0;
                }
                let c = next[l as usize];
                next[l as usize] += 1;
                c.reverse_bits() >> (16 - l)
            })
            .collect();
        Self { lengths, bits }
    }

    pub(crate) fn put(&self, w: &mut Bits, symbol: usize) {
        w.put(self.bits[symbol] as u32, self.lengths[symbol] as u32);
    }

    /// Writes the code for `counts` and gives it back.
    fn write(w: &mut Bits, counts: &[u32]) -> Code {
        let used: Vec<usize> = (0..counts.len()).filter(|&s| counts[s] > 0).collect();
        // A simple code: one or two symbols below 256, the one alone in no bits.
        if used.len() <= 2 && used.iter().all(|&s| s < 256) {
            let symbols = if used.is_empty() { vec![0] } else { used };
            w.put(1, 1);
            w.put(symbols.len() as u32 - 1, 1);
            let wide = symbols[0] > 1;
            w.put(wide as u32, 1);
            w.put(symbols[0] as u32, if wide { 8 } else { 1 });
            if symbols.len() == 2 {
                w.put(symbols[1] as u32, 8);
            }
            let mut lengths = vec![0u8; counts.len()];
            if symbols.len() == 2 {
                lengths[symbols[0]] = 1;
                lengths[symbols[1]] = 1;
            }
            return Code::new(lengths);
        }
        let lengths = limited_lengths(counts, 15);
        w.put(0, 1);
        // The lengths, zeros and repeats in runs.
        let mut runs: Vec<(u8, u32, u32)> = Vec::new();
        let mut i = 0;
        while i < lengths.len() {
            let l = lengths[i];
            let n = lengths[i..].iter().take_while(|&&x| x == l).count();
            let mut left = n;
            if l == 0 {
                while left > 0 {
                    match left {
                        11.. => {
                            let k = left.min(138);
                            runs.push((18, (k - 11) as u32, 7));
                            left -= k;
                        }
                        3.. => {
                            runs.push((17, (left - 3) as u32, 3));
                            left = 0;
                        }
                        _ => {
                            runs.push((0, 0, 0));
                            left -= 1;
                        }
                    }
                }
            } else {
                runs.push((l, 0, 0));
                left -= 1;
                while left > 0 {
                    if left >= 3 {
                        let k = left.min(6);
                        runs.push((16, (k - 3) as u32, 2));
                        left -= k;
                    } else {
                        runs.push((l, 0, 0));
                        left -= 1;
                    }
                }
            }
            i += n;
        }
        let mut length_counts = [0u32; 19];
        for &(symbol, _, _) in &runs {
            length_counts[symbol as usize] += 1;
        }
        let length_code = Code::new(limited_lengths(&length_counts, 7));
        let last = LENGTH_ORDER.iter().rposition(|&s| length_code.lengths[s] > 0).unwrap_or(0).max(3);
        w.put(last as u32 + 1 - 4, 4);
        for &s in &LENGTH_ORDER[..=last] {
            w.put(length_code.lengths[s] as u32, 3);
        }
        // Lengths for the whole alphabet.
        w.put(0, 1);
        for (symbol, extra, bits) in runs {
            length_code.put(w, symbol as usize);
            w.put(extra, bits);
        }
        Code::new(lengths)
    }
}

/// Prefix code lengths of at most `limit` bits; at least two symbols get
/// one, so every symbol takes a bit or more.
pub(crate) fn limited_lengths(counts: &[u32], limit: u8) -> Vec<u8> {
    let mut used: Vec<usize> = (0..counts.len()).filter(|&s| counts[s] > 0).collect();
    let mut lengths = vec![0u8; counts.len()];
    if used.len() < 2 {
        let other = (0..counts.len()).find(|s| !used.contains(s)).unwrap_or(0);
        used.push(other);
        used.sort_unstable();
        for &s in &used {
            lengths[s] = 1;
        }
        return lengths;
    }
    let mut floor = 1u64;
    loop {
        // Huffman's tree over the weights, raised to `floor` until it is shallow enough.
        let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, usize)>> =
            used.iter().enumerate().map(|(n, &s)| std::cmp::Reverse(((counts[s].max(1) as u64).max(floor), n))).collect();
        let mut parent = vec![usize::MAX; used.len() * 2];
        let mut next = used.len();
        while heap.len() > 1 {
            let std::cmp::Reverse((a, x)) = heap.pop().unwrap();
            let std::cmp::Reverse((b, y)) = heap.pop().unwrap();
            parent[x] = next;
            parent[y] = next;
            heap.push(std::cmp::Reverse((a + b, next)));
            next += 1;
        }
        let depth = |mut n: usize| {
            let mut d = 0u8;
            while parent[n] != usize::MAX {
                n = parent[n];
                d += 1;
            }
            d
        };
        let depths: Vec<u8> = (0..used.len()).map(depth).collect();
        if depths.iter().all(|&d| d <= limit) {
            for (&s, &d) in used.iter().zip(&depths) {
                lengths[s] = d;
            }
            return lengths;
        }
        floor *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_codes_of_values() {
        assert_eq!(prefix(1), (0, 0, 0));
        assert_eq!(prefix(4), (3, 0, 0));
        // 5 and 6: prefix 4, one extra bit.
        assert_eq!(prefix(5), (4, 0, 1));
        assert_eq!(prefix(6), (4, 1, 1));
        assert_eq!(prefix(7), (5, 0, 1));
        assert_eq!(prefix(4096), (23, 1023, 10));
        // The decoder's side, for every value up to a large one.
        for value in 1..100_000u32 {
            let (symbol, extra, bits) = prefix(value);
            let decoded = if symbol < 4 { symbol + 1 } else { ((2 + (symbol & 1)) << ((symbol - 2) >> 1)) + extra + 1 };
            assert_eq!((decoded, bits), (value, if symbol < 4 { 0 } else { (symbol - 2) >> 1 }));
        }
    }

    #[test]
    fn lengths_stay_within_the_limit_and_complete() {
        // Fibonacci counts make the deepest unlimited tree.
        let mut counts = vec![1u32, 1];
        while counts.len() < 30 {
            counts.push(counts[counts.len() - 1] + counts[counts.len() - 2]);
        }
        let lengths = limited_lengths(&counts, 15);
        assert!(lengths.iter().all(|&l| (1..=15).contains(&l)));
        let kraft: f64 = lengths.iter().map(|&l| 0.5f64.powi(l as i32)).sum();
        assert!((kraft - 1.0).abs() < 1e-9);
        assert_eq!(limited_lengths(&[0, 5, 0], 15), [1, 1, 0]);
    }

    #[test]
    fn canonical_codes() {
        // Lengths 2, 1, 3, 3: B = 0, A = 10, C = 110, D = 111, written reversed.
        let code = Code::new(vec![2, 1, 3, 3]);
        assert_eq!(code.bits, [0b01, 0b0, 0b011, 0b111]);
    }

    #[test]
    fn predictor_round_trips() {
        let (w, h) = (37, 21);
        let px: Vec<u32> = (0..w * h).map(|i| (i as u32).wrapping_mul(2_654_435_761) | 0x8000_0000).collect();
        let (modes, mw) = choose_modes(&px, w, h);
        let res = predict(&px, w, h, &modes, mw);
        // The decoder's side.
        let mut out = vec![0u32; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let guess = match (x, y) {
                    (0, 0) => 0xff00_0000,
                    (_, 0) => out[i - 1],
                    (0, _) => out[i - w],
                    _ => prediction(&out, i, w, modes[(y >> BLOCK_BITS) * mw + (x >> BLOCK_BITS)]),
                };
                let mut p = 0;
                for shift in [0, 8, 16, 24] {
                    p |= (((res[i] >> shift) as u8).wrapping_add((guess >> shift) as u8) as u32) << shift;
                }
                out[i] = p;
            }
        }
        assert_eq!(out, px);
    }
}
