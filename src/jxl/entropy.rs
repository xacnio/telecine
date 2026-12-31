//! Entropy decoding: hybrid integers coded with ANS or prefix codes, context
//! clustering and LZ77.
//!
//! The histogram encoding, the alias table and the LZ77 distance table follow
//! libjxl, Copyright (c) the JPEG XL Project Authors, BSD-3-Clause.

use super::bits::{Bits, U};
use super::{bad, Res};

/// How a token becomes an integer: tokens below `split` are the value,
/// others carry the top bits and some low bits, the rest read raw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HybridUint {
    pub(crate) split_exponent: u32,
    pub(crate) msb_in_token: u32,
    pub(crate) lsb_in_token: u32,
}

fn ceil_log2_plus1(x: u32) -> u32 {
    // Bits to hold values 0..=x.
    32 - x.leading_zeros()
}

impl HybridUint {
    fn read(br: &mut Bits, log_alpha: u32) -> Res<Self> {
        let split_exponent = br.read(ceil_log2_plus1(log_alpha));
        let (mut msb, mut lsb) = (0, 0);
        if split_exponent != log_alpha {
            msb = br.read(ceil_log2_plus1(split_exponent));
            if msb > split_exponent {
                return Err(bad("a hybrid integer setting out of range"));
            }
            lsb = br.read(ceil_log2_plus1(split_exponent - msb));
        }
        if msb + lsb > split_exponent || split_exponent > 30 {
            return Err(bad("a hybrid integer setting out of range"));
        }
        Ok(HybridUint { split_exponent, msb_in_token: msb, lsb_in_token: lsb })
    }

    #[inline(always)]
    pub(crate) fn decode(&self, token: u32, br: &mut Bits) -> u32 {
        let split = 1u32 << self.split_exponent;
        if token < split {
            return token;
        }
        let (msb, lsb) = (self.msb_in_token, self.lsb_in_token);
        let nbits = (self.split_exponent - (msb + lsb) + ((token - split) >> (msb + lsb))) & 31;
        let low = token & ((1 << lsb) - 1);
        let top = (token >> lsb) & ((1 << msb) - 1) | (1 << msb);
        let rest = br.read(nbits);
        (((top as u64) << nbits | rest as u64) << lsb | low as u64) as u32
    }

    /// The token and raw bits for `value`: (token, bits, count).
    pub(crate) fn encode(&self, value: u32) -> (u32, u32, u32) {
        let split = 1u32 << self.split_exponent;
        if value < split {
            return (value, 0, 0);
        }
        let (msb, lsb) = (self.msb_in_token, self.lsb_in_token);
        let n = 31 - value.leading_zeros();
        let m = value - (1 << n);
        let token = split
            + ((n - self.split_exponent) << (msb + lsb))
            + ((m >> (n - msb)) << lsb)
            + (m & ((1 << lsb) - 1));
        let nbits = n - msb - lsb;
        let bits = (value >> lsb) & ((1 << nbits) - 1);
        (token, bits, nbits)
    }
}

#[derive(Clone, Debug)]
struct Lz77 {
    min_symbol: u32,
    min_length: u32,
    length: HybridUint,
}

/// One entry of an ANS alias table.
#[derive(Clone, Copy, Default)]
struct Alias {
    cutoff: u16,
    right: u16,
    freq0: u16,
    offset1: u16,
    freq1: u16,
}

/// A canonical prefix code as a lookup table: entries hold the symbol and
/// length, or point to a second level table.
#[derive(Clone)]
struct Prefix {
    root_bits: u32,
    table: Vec<u32>,
}

const SUB: u32 = 32;

impl Prefix {
    fn single(symbol: u32) -> Self {
        Prefix { root_bits: 0, table: vec![symbol << 6] }
    }

    /// From code lengths, which must make a complete code (or one symbol).
    fn from_lengths(lengths: &[u8]) -> Res<Self> {
        let used: Vec<usize> = (0..lengths.len()).filter(|&s| lengths[s] != 0).collect();
        if used.len() == 1 {
            return Ok(Self::single(used[0] as u32));
        }
        let mut count = [0u32; 16];
        let mut kraft = 0u32;
        for &s in &used {
            count[lengths[s] as usize] += 1;
            kraft += 1 << (15 - lengths[s]);
        }
        if kraft != 1 << 15 {
            return Err(bad("an incomplete prefix code"));
        }
        let max_len = (1..16).rev().find(|&l| count[l] != 0).unwrap_or(1) as u32;
        let mut next = [0u32; 16];
        let mut code = 0u32;
        for len in 1..16 {
            code = (code + count[len - 1]) << 1;
            next[len] = code;
        }
        next[0] = 0;
        let root_bits = max_len.min(10);
        let mut table = vec![0u32; 1 << root_bits];
        // Codes reversed, as the stream gives their first bit first.
        let mut long = Vec::new();
        for &s in &used {
            let len = lengths[s] as u32;
            let c = next[len as usize];
            next[len as usize] += 1;
            let rev = c.reverse_bits() >> (32 - len);
            if len <= root_bits {
                let mut i = rev;
                while i < 1 << root_bits {
                    table[i as usize] = (s as u32) << 6 | len;
                    i += 1 << len;
                }
            } else {
                long.push((rev, len, s as u32));
            }
        }
        if !long.is_empty() {
            let mask = (1 << root_bits) - 1;
            let mut sub_bits = vec![0u32; 1 << root_bits];
            for &(rev, len, _) in &long {
                let r = (rev & mask) as usize;
                sub_bits[r] = sub_bits[r].max(len - root_bits);
            }
            let mut offset = vec![0u32; 1 << root_bits];
            for r in 0..1usize << root_bits {
                if sub_bits[r] > 0 {
                    offset[r] = table.len() as u32;
                    table[r] = offset[r] << 6 | SUB | sub_bits[r];
                    table.resize(table.len() + (1 << sub_bits[r]), 0);
                }
            }
            for &(rev, len, s) in &long {
                let r = (rev & mask) as usize;
                let low = len - root_bits;
                let mut i = rev >> root_bits;
                while i < 1 << sub_bits[r] {
                    table[(offset[r] + i) as usize] = s << 6 | len;
                    i += 1 << low;
                }
            }
        }
        Ok(Prefix { root_bits, table })
    }

    #[inline(always)]
    fn read(&self, br: &mut Bits) -> u32 {
        let v = br.peek(15);
        let e = self.table[(v & ((1 << self.root_bits) - 1)) as usize];
        if e & SUB == 0 {
            br.skip(e & 31);
            return e >> 6;
        }
        let sub = (v >> self.root_bits) & ((1 << (e & 31)) - 1);
        let e2 = self.table[((e >> 6) + sub) as usize];
        br.skip(e2 & 31);
        e2 >> 6
    }

    /// Reads a prefix code over `alphabet` symbols (Brotli's format).
    fn parse(br: &mut Bits, alphabet: usize) -> Res<Self> {
        if alphabet <= 1 {
            return Ok(Self::single(0));
        }
        let hskip = br.read(2);
        if hskip == 1 {
            return Self::parse_simple(br, alphabet);
        }
        const ORDER: [usize; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        // Fixed code for the code length code lengths, by four peeked bits.
        const HUFF: [(u32, u8); 16] = [
            (2, 0), (2, 4), (2, 3), (3, 2), (2, 0), (2, 4), (2, 3), (4, 1),
            (2, 0), (2, 4), (2, 3), (3, 2), (2, 0), (2, 4), (2, 3), (4, 5),
        ];
        let mut cl_lengths = [0u8; 18];
        let mut space = 32i32;
        let mut num_codes = 0;
        for &idx in ORDER.iter().skip(hskip as usize) {
            if space <= 0 {
                break;
            }
            let (bits, v) = HUFF[br.peek(4) as usize];
            br.skip(bits);
            cl_lengths[idx] = v;
            if v != 0 {
                space -= 32 >> v;
                num_codes += 1;
            }
        }
        if !(num_codes == 1 || space == 0) {
            return Err(bad("a broken prefix code"));
        }
        let cl_code = Self::from_lengths(&cl_lengths)?;
        let mut lengths = vec![0u8; alphabet];
        let mut symbol = 0usize;
        let mut prev_len = 8u8;
        let mut repeat = 0usize;
        let mut repeat_len = 0u8;
        let mut space = 32768i32;
        while symbol < alphabet && space > 0 {
            let len = cl_code.read(br) as u8;
            if len < 16 {
                repeat = 0;
                lengths[symbol] = len;
                symbol += 1;
                if len != 0 {
                    prev_len = len;
                    space -= 32768 >> len;
                }
            } else {
                let extra = (len - 14) as u32;
                let new_len = if len == 16 { prev_len } else { 0 };
                if repeat_len != new_len {
                    repeat = 0;
                    repeat_len = new_len;
                }
                let old = repeat;
                if repeat > 0 {
                    repeat = (repeat - 2) << extra;
                }
                repeat += br.read(extra) as usize + 3;
                let delta = repeat - old;
                if symbol + delta > alphabet {
                    return Err(bad("a broken prefix code"));
                }
                lengths[symbol..symbol + delta].fill(repeat_len);
                symbol += delta;
                if repeat_len != 0 {
                    space -= (delta as i32) << (15 - repeat_len);
                }
            }
            if br.overrun() {
                return Err(bad("the data ends early"));
            }
        }
        if space != 0 {
            return Err(bad("a broken prefix code"));
        }
        Self::from_lengths(&lengths)
    }

    fn parse_simple(br: &mut Bits, alphabet: usize) -> Res<Self> {
        let max_bits = 32 - (alphabet as u32 - 1).leading_zeros();
        let n = br.read(2) as usize + 1;
        let mut syms = [0u32; 4];
        for s in syms.iter_mut().take(n) {
            *s = br.read(max_bits);
            if *s as usize >= alphabet {
                return Err(bad("a prefix code symbol out of range"));
            }
        }
        for i in 0..n {
            for j in i + 1..n {
                if syms[i] == syms[j] {
                    return Err(bad("a prefix code with a repeated symbol"));
                }
            }
        }
        let mut lengths = vec![0u8; alphabet];
        match n {
            1 => return Ok(Self::single(syms[0])),
            2 => {
                lengths[syms[0] as usize] = 1;
                lengths[syms[1] as usize] = 1;
            }
            3 => {
                lengths[syms[0] as usize] = 1;
                lengths[syms[1] as usize] = 2;
                lengths[syms[2] as usize] = 2;
            }
            _ => {
                if br.bit() {
                    lengths[syms[0] as usize] = 1;
                    lengths[syms[1] as usize] = 2;
                    lengths[syms[2] as usize] = 3;
                    lengths[syms[3] as usize] = 3;
                } else {
                    for s in syms {
                        lengths[s as usize] = 2;
                    }
                }
            }
        }
        Self::from_lengths(&lengths)
    }
}

#[derive(Clone)]
enum Codes {
    Prefix(Vec<Prefix>),
    /// Alias tables, `1 << log_alpha` entries each.
    Ans { tables: Vec<Alias>, log_alpha: u32 },
}

/// The distributions of an entropy coded stream: context map, integer
/// settings and the codes themselves.
#[derive(Clone)]
pub(crate) struct Code {
    lz77: Option<Lz77>,
    /// Cluster of each context; with LZ77 the last is for distances.
    pub(crate) clusters: Vec<u8>,
    configs: Vec<HybridUint>,
    codes: Codes,
    /// The one symbol a cluster always gives, if so.
    single: Vec<Option<u32>>,
}

/// Code for the log counts of an ANS distribution, by seven peeked bits:
/// (bits, log count + 1).
pub(crate) const LOG_COUNT_CODE: [[u8; 2]; 128] = {
    let base: [[u8; 2]; 16] = [
        [3, 10], [7, 12], [3, 7], [4, 3], [3, 6], [3, 8], [3, 9], [4, 5],
        [3, 10], [4, 4], [3, 7], [4, 1], [3, 6], [3, 8], [3, 9], [4, 2],
    ];
    let mut t = [[0u8; 2]; 128];
    let mut i = 0;
    while i < 128 {
        t[i] = base[i % 16];
        i += 1;
    }
    // Rows where the code is longer than four bits.
    t[1] = [7, 12];
    t[17] = [5, 0];
    t[33] = [6, 11];
    t[49] = [5, 0];
    t[65] = [7, 13];
    t[81] = [5, 0];
    t[97] = [6, 11];
    t[113] = [5, 0];
    t
};

/// Reads the counts of an ANS distribution over 4096.
fn ans_counts(br: &mut Bits) -> Res<Vec<i32>> {
    const RANGE: i32 = 1 << 12;
    fn var_u8(br: &mut Bits) -> u32 {
        if br.bit() {
            let n = br.read(3);
            (1 << n) + br.read(n)
        } else {
            0
        }
    }
    if br.bit() {
        let n = br.read(1) as usize + 1;
        let mut syms = [0usize; 2];
        for s in syms.iter_mut().take(n) {
            *s = var_u8(br) as usize;
        }
        let max = syms[..n].iter().copied().max().unwrap_or(0);
        let mut counts = vec![0; max + 1];
        if n == 1 {
            counts[syms[0]] = RANGE;
        } else {
            if syms[0] == syms[1] {
                return Err(bad("a broken ANS distribution"));
            }
            counts[syms[0]] = br.read(12) as i32;
            counts[syms[1]] = RANGE - counts[syms[0]];
        }
        return Ok(counts);
    }
    if br.bit() {
        let size = var_u8(br) as i32 + 1;
        let mut counts = vec![RANGE / size; size as usize];
        for c in counts.iter_mut().take((RANGE % size) as usize) {
            *c += 1;
        }
        return Ok(counts);
    }
    let mut log = 0;
    while log < 3 && br.bit() {
        log += 1;
    }
    let shift = (br.read(log) | (1 << log)) as i32 - 1;
    if shift > 13 {
        return Err(bad("a broken ANS distribution"));
    }
    let length = var_u8(br) as usize + 3;
    let mut logcounts = vec![0i32; length];
    let mut same = vec![0usize; length];
    let (mut omit_log, mut omit_pos) = (-1, None);
    let mut i = 0;
    while i < length {
        let [bits, v] = LOG_COUNT_CODE[br.peek(7) as usize];
        br.skip(bits as u32);
        logcounts[i] = v as i32 - 1;
        if logcounts[i] == 12 {
            let rle = var_u8(br) as usize;
            same[i] = rle + 5;
            i += rle + 4;
            continue;
        }
        if logcounts[i] > omit_log {
            omit_log = logcounts[i];
            omit_pos = Some(i);
        }
        i += 1;
    }
    let Some(omit_pos) = omit_pos else { return Err(bad("a broken ANS distribution")) };
    if omit_pos + 1 < length && logcounts[omit_pos + 1] == 12 {
        return Err(bad("a broken ANS distribution"));
    }
    let mut counts = vec![0i32; length];
    let (mut prev, mut numsame, mut total) = (0, 0, 0i32);
    for i in 0..length {
        if same[i] != 0 {
            numsame = same[i] - 1;
            prev = if i > 0 { counts[i - 1] } else { 0 };
        }
        if numsame > 0 {
            counts[i] = prev;
            numsame -= 1;
        } else {
            let code = logcounts[i];
            if i == omit_pos || code < 0 {
                continue;
            } else if shift == 0 || code == 0 {
                counts[i] = 1 << code;
            } else {
                let bitcount = (shift - ((12 - code) >> 1)).clamp(0, code);
                counts[i] = (1 << code) + ((br.read(bitcount as u32) as i32) << (code - bitcount));
            }
        }
        total += counts[i];
    }
    counts[omit_pos] = RANGE - total;
    if counts[omit_pos] <= 0 {
        return Err(bad("a broken ANS distribution"));
    }
    Ok(counts)
}

/// The alias table of `counts`.
fn alias_table(mut dist: Vec<i32>, log_alpha: u32, out: &mut Vec<Alias>) -> Res<()> {
    let range = 1u32 << 12;
    let size = 1usize << log_alpha;
    while dist.last() == Some(&0) {
        dist.pop();
    }
    if dist.is_empty() {
        dist.push(range as i32);
    }
    if dist.len() > size {
        return Err(bad("an ANS alphabet too large"));
    }
    let entry = range >> log_alpha;
    let base = out.len();
    out.resize(base + size, Alias::default());
    let a = &mut out[base..];
    if dist.iter().map(|&v| v as i64).sum::<i64>() != range as i64 {
        return Err(bad("a broken ANS distribution"));
    }
    if let Some(single) = dist.iter().position(|&v| v == range as i32) {
        for (i, e) in a.iter_mut().enumerate() {
            *e = Alias {
                cutoff: 0,
                right: single as u16,
                freq0: 0,
                offset1: (entry as usize * i) as u16,
                freq1: range as u16,
            };
        }
        return Ok(());
    }
    let mut cutoffs = vec![0u32; size];
    let (mut under, mut over) = (Vec::new(), Vec::new());
    for (i, &d) in dist.iter().enumerate() {
        if d < 0 {
            return Err(bad("a broken ANS distribution"));
        }
        cutoffs[i] = d as u32;
        if cutoffs[i] > entry {
            over.push(i);
        } else if cutoffs[i] < entry {
            under.push(i);
        }
    }
    for i in dist.len()..size {
        under.push(i);
    }
    while let Some(o) = over.pop() {
        let Some(u) = under.pop() else { return Err(bad("a broken ANS distribution")) };
        let by = entry - cutoffs[u];
        cutoffs[o] -= by;
        a[u].right = o as u16;
        a[u].offset1 = cutoffs[o] as u16;
        if cutoffs[o] < entry {
            under.push(o);
        } else if cutoffs[o] > entry {
            over.push(o);
        }
    }
    for i in 0..size {
        if cutoffs[i] == entry {
            a[i].right = i as u16;
            a[i].offset1 = 0;
            a[i].cutoff = 0;
        } else {
            a[i].offset1 = a[i].offset1.wrapping_sub(cutoffs[i] as u16);
            a[i].cutoff = cutoffs[i] as u16;
        }
        let f0 = dist.get(i).copied().unwrap_or(0) as u16;
        let f1 = dist.get(a[i].right as usize).copied().unwrap_or(0) as u16;
        a[i].freq0 = f0;
        a[i].freq1 = f1;
    }
    Ok(())
}

/// The symbol and offset each of the 4096 ANS slots decodes to, for the
/// encoder.
pub(crate) fn ans_slots(counts: &[i32], log_alpha: u32) -> Res<Vec<(u16, u16)>> {
    let mut table = Vec::new();
    alias_table(counts.to_vec(), log_alpha, &mut table)?;
    let log_entry = 12 - log_alpha;
    Ok((0..1u32 << 12)
        .map(|idx| {
            let e = table[(idx >> log_entry) as usize];
            let pos = idx & ((1 << log_entry) - 1);
            if pos >= e.cutoff as u32 {
                (e.right, (e.offset1 as u32 + pos) as u16)
            } else {
                ((idx >> log_entry) as u16, pos as u16)
            }
        })
        .collect())
}

/// Reads a context map of `num` entries: the cluster of each context.
pub(crate) fn read_context_map(br: &mut Bits, num: usize) -> Res<Vec<u8>> {
    let mut map = vec![0u8; num];
    if num <= 1 {
        return Ok(map);
    }
    if br.bit() {
        let bits = br.read(2);
        for e in map.iter_mut() {
            *e = br.read(bits) as u8;
        }
    } else {
        let mtf = br.bit();
        let code = Code::read_inner(br, 1, num <= 2)?;
        let mut r = Reader::new(&code, br);
        for e in map.iter_mut() {
            let v = r.read(br, 0);
            if v >= 256 {
                return Err(bad("a cluster index out of range"));
            }
            *e = v as u8;
        }
        r.finish()?;
        if mtf {
            let mut order: [u8; 256] = std::array::from_fn(|i| i as u8);
            for e in map.iter_mut() {
                let i = *e as usize;
                let v = order[i];
                order.copy_within(0..i, 1);
                order[0] = v;
                *e = v;
            }
        }
    }
    br.check()?;
    let n = *map.iter().max().unwrap() as usize + 1;
    let mut seen = vec![false; n];
    for &c in &map {
        seen[c as usize] = true;
    }
    if seen.contains(&false) {
        return Err(bad("a context map with unused clusters"));
    }
    Ok(map)
}

impl Code {
    /// Reads the distributions for `num` contexts.
    pub(crate) fn read(br: &mut Bits, num: usize) -> Res<Self> {
        Self::read_inner(br, num, false)
    }

    fn read_inner(br: &mut Bits, num: usize, no_lz77: bool) -> Res<Self> {
        let mut num = num;
        let lz77 = if br.bit() {
            if no_lz77 {
                return Err(bad("LZ77 where it is not allowed"));
            }
            let min_symbol = br.u32([U::Val(224), U::Val(512), U::Val(4096), U::Bits(15, 8)]);
            let min_length = br.u32([U::Val(3), U::Val(4), U::Bits(2, 5), U::Bits(8, 9)]);
            let length = HybridUint::read(br, 8)?;
            num += 1;
            Some(Lz77 { min_symbol, min_length, length })
        } else {
            None
        };
        let clusters = read_context_map(br, num)?;
        let num_clusters = *clusters.iter().max().unwrap_or(&0) as usize + 1;
        let use_prefix = br.bit();
        let log_alpha = if use_prefix { 15 } else { br.read(2) + 5 };
        let configs =
            (0..num_clusters).map(|_| HybridUint::read(br, log_alpha)).collect::<Res<Vec<_>>>()?;
        let mut single = vec![None; num_clusters];
        let codes = if use_prefix {
            let mut sizes = Vec::with_capacity(num_clusters);
            for _ in 0..num_clusters {
                let size = if br.bit() {
                    let n = br.read(4);
                    1 + (1 << n) + br.read(n)
                } else {
                    1
                };
                if size > 1 << 15 {
                    return Err(bad("a prefix code alphabet too large"));
                }
                sizes.push(size as usize);
            }
            let mut codes = Vec::with_capacity(num_clusters);
            for (i, &size) in sizes.iter().enumerate() {
                let p = Prefix::parse(br, size)?;
                if p.root_bits == 0 {
                    single[i] = Some(p.table[0] >> 6);
                }
                codes.push(p);
                br.check()?;
            }
            Codes::Prefix(codes)
        } else {
            let mut tables = Vec::with_capacity(num_clusters << log_alpha);
            for s in single.iter_mut() {
                let counts = ans_counts(br)?;
                if counts.len() > 1 << log_alpha {
                    return Err(bad("an ANS alphabet too large"));
                }
                if let Some(p) = counts.iter().position(|&c| c == 1 << 12) {
                    *s = Some(p as u32);
                }
                alias_table(counts, log_alpha, &mut tables)?;
                br.check()?;
            }
            Codes::Ans { tables, log_alpha }
        };
        br.check()?;
        Ok(Code { lz77, clusters, configs, codes, single })
    }

    /// The value a context always decodes to, when it reads no bits.
    pub(crate) fn single_value(&self, ctx: usize) -> Option<u32> {
        if self.lz77.is_some() {
            return None;
        }
        let c = self.clusters[ctx] as usize;
        let s = self.single[c]?;
        (s < 1 << self.configs[c].split_exponent).then_some(s)
    }
}

/// Distance codes for two-dimensional LZ77 copies, from WebP lossless.
const SPECIAL_DISTANCES: [[i8; 2]; 120] = [
    [0, 1], [1, 0], [1, 1], [-1, 1], [0, 2], [2, 0], [1, 2], [-1, 2], [2, 1], [-2, 1],
    [2, 2], [-2, 2], [0, 3], [3, 0], [1, 3], [-1, 3], [3, 1], [-3, 1], [2, 3], [-2, 3],
    [3, 2], [-3, 2], [0, 4], [4, 0], [1, 4], [-1, 4], [4, 1], [-4, 1], [3, 3], [-3, 3],
    [2, 4], [-2, 4], [4, 2], [-4, 2], [0, 5], [3, 4], [-3, 4], [4, 3], [-4, 3], [5, 0],
    [1, 5], [-1, 5], [5, 1], [-5, 1], [2, 5], [-2, 5], [5, 2], [-5, 2], [4, 4], [-4, 4],
    [3, 5], [-3, 5], [5, 3], [-5, 3], [0, 6], [6, 0], [1, 6], [-1, 6], [6, 1], [-6, 1],
    [2, 6], [-2, 6], [6, 2], [-6, 2], [4, 5], [-4, 5], [5, 4], [-5, 4], [3, 6], [-3, 6],
    [6, 3], [-6, 3], [0, 7], [7, 0], [1, 7], [-1, 7], [5, 5], [-5, 5], [7, 1], [-7, 1],
    [4, 6], [-4, 6], [6, 4], [-6, 4], [2, 7], [-2, 7], [7, 2], [-7, 2], [3, 7], [-3, 7],
    [7, 3], [-7, 3], [5, 6], [-5, 6], [6, 5], [-6, 5], [8, 0], [4, 7], [-4, 7], [7, 4],
    [-7, 4], [8, 1], [8, 2], [6, 6], [-6, 6], [8, 3], [5, 7], [-5, 7], [7, 5], [-7, 5],
    [8, 4], [6, 7], [-6, 7], [7, 6], [-7, 6], [8, 5], [7, 7], [-7, 7], [8, 6], [8, 7],
];

const WINDOW: usize = 1 << 20;

/// Decoding state over a [`Code`]: the ANS state and the LZ77 window.
pub(crate) struct Reader<'c> {
    code: &'c Code,
    state: u32,
    window: Vec<u32>,
    num_to_copy: u32,
    copy_pos: u32,
    num_decoded: u32,
    dist_mult: u32,
}

impl<'c> Reader<'c> {
    /// Starts reading; with ANS this takes the initial state.
    pub(crate) fn new(code: &'c Code, br: &mut Bits) -> Self {
        let state = if matches!(code.codes, Codes::Ans { .. }) { br.read(32) } else { 0 };
        Reader { code, state, window: Vec::new(), num_to_copy: 0, copy_pos: 0, num_decoded: 0, dist_mult: 0 }
    }

    pub(crate) fn code(&self) -> &'c Code {
        self.code
    }

    /// Sets the row width for two-dimensional LZ77 distances.
    pub(crate) fn set_dist_multiplier(&mut self, m: u32) {
        self.dist_mult = m;
    }

    #[inline(always)]
    fn symbol(&mut self, br: &mut Bits, cluster: usize) -> u32 {
        match &self.code.codes {
            Codes::Prefix(p) => p[cluster].read(br),
            Codes::Ans { tables, log_alpha } => {
                let log_entry = 12 - log_alpha;
                let idx = self.state & 0xfff;
                let e = tables[(cluster << log_alpha) + (idx >> log_entry) as usize];
                let pos = idx & ((1 << log_entry) - 1);
                let (sym, offset, freq) = if pos >= e.cutoff as u32 {
                    (e.right as u32, e.offset1 as u32 + pos, e.freq1 as u32)
                } else {
                    (idx >> log_entry, pos, e.freq0 as u32)
                };
                let mut s = freq * (self.state >> 12) + offset;
                if s < 1 << 16 {
                    s = (s << 16) | br.read(16);
                }
                self.state = s;
                sym
            }
        }
    }

    /// The next integer in context `ctx`.
    #[inline(always)]
    pub(crate) fn read(&mut self, br: &mut Bits, ctx: usize) -> u32 {
        let cluster = self.code.clusters[ctx] as usize;
        self.read_clustered(br, cluster)
    }

    #[inline(always)]
    pub(crate) fn read_clustered(&mut self, br: &mut Bits, cluster: usize) -> u32 {
        if self.code.lz77.is_none() {
            let token = self.symbol(br, cluster);
            return self.code.configs[cluster].decode(token, br);
        }
        self.read_lz77(br, cluster)
    }

    #[inline(never)]
    fn read_lz77(&mut self, br: &mut Bits, cluster: usize) -> u32 {
        let lz = self.code.lz77.as_ref().unwrap();
        let value = if self.num_to_copy > 0 {
            self.num_to_copy -= 1;
            let v = self.window.get(self.copy_pos as usize & (WINDOW - 1)).copied().unwrap_or(0);
            self.copy_pos = self.copy_pos.wrapping_add(1);
            v
        } else {
            let token = self.symbol(br, cluster);
            if token >= lz.min_symbol {
                let len = lz.length.decode(token - lz.min_symbol, br);
                let Some(n) = len.checked_add(lz.min_length) else {
                    br.skip_long(u64::MAX / 2);
                    return 0;
                };
                let dc = *self.code.clusters.last().unwrap() as usize;
                let dtoken = self.symbol(br, dc);
                let d = self.code.configs[dc].decode(dtoken, br);
                let mut dist = if self.dist_mult == 0 {
                    d as u64 + 1
                } else if d < 120 {
                    let [x, y] = SPECIAL_DISTANCES[d as usize];
                    (x as i64 + self.dist_mult as i64 * y as i64).max(1) as u64
                } else {
                    d as u64 - 119
                };
                dist = dist.min(self.num_decoded as u64).min(WINDOW as u64);
                self.copy_pos = self.num_decoded - dist as u32;
                self.num_to_copy = n - 1;
                let v = self.window.get(self.copy_pos as usize & (WINDOW - 1)).copied().unwrap_or(0);
                self.copy_pos = self.copy_pos.wrapping_add(1);
                v
            } else {
                self.code.configs[cluster].decode(token, br)
            }
        };
        let at = self.num_decoded as usize & (WINDOW - 1);
        if at < self.window.len() {
            self.window[at] = value;
        } else {
            self.window.push(value);
        }
        self.num_decoded = self.num_decoded.wrapping_add(1);
        value
    }

    /// Checks the final ANS state.
    pub(crate) fn finish(&self) -> Res<()> {
        if matches!(self.code.codes, Codes::Ans { .. }) && self.state != 0x130000 {
            return Err(bad("the ANS stream ends in the wrong state"));
        }
        Ok(())
    }
}

/// Reads a permutation of `size` entries, the first `skip` fixed, as a
/// Lehmer code.
pub(crate) fn read_permutation(br: &mut Bits, r: &mut Reader, size: u32, skip: u32) -> Res<Vec<u32>> {
    // The context is the ceiling of log2(x + 1).
    let ctx = |x: u32| (ceil_log2_plus1(x) as usize).min(7);
    let end = r.read(br, ctx(size));
    if end > size - skip {
        return Err(bad("a broken permutation"));
    }
    let mut lehmer = Vec::with_capacity(end as usize);
    let mut prev = 0u32;
    for i in 0..end {
        let v = r.read(br, ctx(prev));
        if v >= size - skip - i {
            return Err(bad("a broken permutation"));
        }
        lehmer.push(v);
        prev = v;
        if i & 1023 == 0 {
            br.check()?;
        }
    }
    br.check()?;
    // Picks the k-th unused entry with a Fenwick tree over the free slots.
    let n = (size - skip) as usize;
    let mut tree = vec![0u32; n + 1];
    for i in 1..=n {
        tree[i] += 1;
        let j = i + (i & i.wrapping_neg());
        if j <= n {
            tree[j] += tree[i];
        }
    }
    let top = if n == 0 { 0 } else { 1usize << (usize::BITS - 1 - n.leading_zeros()) };
    let mut out: Vec<u32> = (0..skip).collect();
    out.reserve(n);
    let mut used = vec![false; n];
    for v in lehmer {
        let (mut pos, mut k, mut step) = (0usize, v, top);
        while step > 0 {
            if pos + step <= n && tree[pos + step] <= k {
                pos += step;
                k -= tree[pos];
            }
            step >>= 1;
        }
        // pos is the 0-based index of the chosen entry.
        used[pos] = true;
        out.push(skip + pos as u32);
        let mut i = pos + 1;
        while i <= n {
            tree[i] -= 1;
            i += i & i.wrapping_neg();
        }
    }
    out.extend((0..n).filter(|&i| !used[i]).map(|i| skip + i as u32));
    Ok(out)
}
