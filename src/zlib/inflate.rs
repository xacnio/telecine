//! Inflating deflate data, RFC 1951 section 3.2: stored, fixed and dynamic
//! blocks.

use std::sync::OnceLock;

pub(super) const LENGTH_BASE: [u16; 29] =
    [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
pub(super) const LENGTH_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
pub(super) const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289,
    16385, 24577,
];
pub(super) const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
/// Order the code length code's lengths come in.
pub(super) const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

const CUT: &str = "the stream is cut off";
/// The output reached its limit before the stream ended.
pub(crate) const TOO_LONG: &str = "more data than expected";

/// A second-level table follows: bits 16 up give its offset, the low byte its bits.
const LINK: u32 = 1 << 15;

/// A lookup table for a prefix code. Entries: symbol in bits 16 up, code
/// length in the low byte; 0 for a code no symbol has.
struct Table {
    entries: Vec<u32>,
    root: u32,
}

impl Table {
    fn new(lengths: &[u8], root: u32) -> Result<Self, &'static str> {
        let mut count = [0u32; 16];
        for &l in lengths {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let mut left = 1i32;
        for &c in &count[1..] {
            left = left * 2 - c as i32;
            if left < 0 {
                return Err("an oversubscribed prefix code");
            }
        }
        let mut next = [0u32; 16];
        let mut code = 0;
        for len in 1..16 {
            code = (code + count[len - 1]) << 1;
            next[len] = code;
        }
        let size = 1usize << root;
        let mask = size as u32 - 1;
        let mut codes = Vec::with_capacity(lengths.len());
        let mut deepest = vec![0u32; size];
        for (symbol, &l) in lengths.iter().enumerate() {
            if l == 0 {
                continue;
            }
            let l = l as u32;
            let c = next[l as usize];
            next[l as usize] += 1;
            // The stream gives a code's first bit lowest.
            let rev = c.reverse_bits() >> (32 - l);
            codes.push((symbol as u32, l, rev));
            if l > root {
                let d = &mut deepest[(rev & mask) as usize];
                *d = (*d).max(l - root);
            }
        }
        let mut entries = vec![0u32; size];
        for (low, &bits) in deepest.iter().enumerate() {
            if bits > 0 {
                entries[low] = (entries.len() as u32) << 16 | LINK | bits;
                entries.resize(entries.len() + (1 << bits), 0);
            }
        }
        for &(symbol, l, rev) in &codes {
            if l <= root {
                for k in (rev as usize..size).step_by(1 << l) {
                    entries[k] = symbol << 16 | l;
                }
            } else {
                let link = entries[(rev & mask) as usize];
                let (offset, bits) = ((link >> 16) as usize, link & 0xff);
                for k in ((rev >> root) as usize..1 << bits).step_by(1 << (l - root)) {
                    entries[offset + k] = symbol << 16 | l;
                }
            }
        }
        Ok(Self { entries, root })
    }

    /// The entry for the code at the bottom of `bits`.
    #[inline(always)]
    fn find(&self, bits: u64) -> u32 {
        let e = self.entries[bits as usize & ((1 << self.root) - 1)];
        if e & LINK == 0 {
            return e;
        }
        let sub = (bits >> self.root) as usize & ((1 << (e & 0xff)) - 1);
        self.entries[(e >> 16) as usize + sub]
    }
}

/// Bits, first ones lowest, from a byte slice; zeros past its end.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    n: u32,
}

impl Reader<'_> {
    /// At least 56 bits in the buffer.
    #[inline(always)]
    fn refill(&mut self) {
        if let Some(word) = self.data.get(self.pos..self.pos + 8) {
            self.buf |= u64::from_le_bytes(word.try_into().unwrap_or_default()) << self.n;
            self.pos += (63 - self.n as usize) >> 3;
            self.n |= 56;
        } else {
            while self.n <= 56 {
                self.buf |= (self.data.get(self.pos).copied().unwrap_or(0) as u64) << self.n;
                self.pos += 1;
                self.n += 8;
            }
        }
    }

    #[inline(always)]
    fn take(&mut self, count: u32) -> u32 {
        let v = (self.buf & ((1u64 << count) - 1)) as u32;
        self.buf >>= count;
        self.n -= count;
        v
    }

    /// Bytes read, a part-read one included.
    fn used(&self) -> usize {
        self.pos - (self.n as usize >> 3)
    }

    /// Whether reading has gone well past the end, into the zeros.
    #[inline(always)]
    fn overrun(&self) -> bool {
        self.pos > self.data.len() + 16
    }
}

/// The data of a raw deflate stream, at most `limit` bytes, and how many
/// bytes of `data` the stream took.
pub(crate) fn inflate(data: &[u8], limit: usize) -> Result<(Vec<u8>, usize), &'static str> {
    // Deflate packs at most 1032 to 1; more room than that is never needed.
    let mut out = Vec::with_capacity(limit.min(data.len().saturating_mul(8)).min(1 << 26));
    let used = inflate_into(data, &mut out, limit)?;
    Ok((out, used))
}

/// [`inflate`] adding to `out`. When the limit stops it, `out` is filled
/// to exactly `limit` bytes and the error is [`TOO_LONG`].
pub(crate) fn inflate_into(data: &[u8], out: &mut Vec<u8>, limit: usize) -> Result<usize, &'static str> {
    let mut r = Reader { data, pos: 0, buf: 0, n: 0 };
    loop {
        r.refill();
        let header = r.take(3);
        match header >> 1 {
            0 => stored(&mut r, out, limit)?,
            1 => {
                let (lit, dist) = fixed();
                codes(&mut r, out, limit, lit, dist)?;
            }
            2 => {
                let (lit, dist) = dynamic(&mut r)?;
                codes(&mut r, out, limit, &lit, &dist)?;
            }
            _ => return Err("a reserved block type"),
        }
        if r.used() > data.len() {
            return Err(CUT);
        }
        if header & 1 == 1 {
            return Ok(r.used());
        }
    }
}

fn stored(r: &mut Reader, out: &mut Vec<u8>, limit: usize) -> Result<(), &'static str> {
    r.take(r.n & 7);
    let at = r.used();
    (r.buf, r.n) = (0, 0);
    let head = r.data.get(at..at + 4).ok_or(CUT)?;
    let len = u16::from_le_bytes([head[0], head[1]]);
    if len != !u16::from_le_bytes([head[2], head[3]]) {
        return Err("a stored block's length doesn't match its check");
    }
    let body = r.data.get(at + 4..at + 4 + len as usize).ok_or(CUT)?;
    if out.len() + body.len() > limit {
        let room = limit - out.len();
        out.extend_from_slice(&body[..room]);
        return Err(TOO_LONG);
    }
    out.extend_from_slice(body);
    r.pos = at + 4 + len as usize;
    Ok(())
}

/// The fixed codes of block type 1.
fn fixed() -> (&'static Table, &'static Table) {
    static FIXED: OnceLock<(Table, Table)> = OnceLock::new();
    let (lit, dist) = FIXED.get_or_init(|| {
        let mut lengths = [8u8; 288];
        lengths[144..256].fill(9);
        lengths[256..280].fill(7);
        let lit = Table::new(&lengths, 9).expect("the fixed code is complete");
        (lit, Table::new(&[5; 30], 5).expect("the fixed code fits"))
    });
    (lit, dist)
}

/// The codes of a dynamic block, from its header.
fn dynamic(r: &mut Reader) -> Result<(Table, Table), &'static str> {
    r.refill();
    let literals = r.take(5) as usize + 257;
    let distances = r.take(5) as usize + 1;
    let count = r.take(4) as usize + 4;
    if literals > 286 || distances > 30 {
        return Err("too many codes");
    }
    let mut code_lengths = [0u8; 19];
    for &i in &ORDER[..count] {
        r.refill();
        code_lengths[i] = r.take(3) as u8;
    }
    let code = Table::new(&code_lengths, 7)?;
    let total = literals + distances;
    let mut lengths = [0u8; 286 + 30];
    let mut i = 0;
    while i < total {
        r.refill();
        if r.overrun() {
            return Err(CUT);
        }
        let e = code.find(r.buf);
        if e & 0xff == 0 {
            return Err("an invalid code length code");
        }
        r.take(e & 0xff);
        let (value, run) = match e >> 16 {
            symbol @ 0..=15 => (symbol as u8, 1),
            16 => (*lengths[..i].last().ok_or("a repeat with nothing before it")?, 3 + r.take(2) as usize),
            17 => (0, 3 + r.take(3) as usize),
            _ => (0, 11 + r.take(7) as usize),
        };
        if i + run > total {
            return Err("code lengths run past the end");
        }
        lengths[i..i + run].fill(value);
        i += run;
    }
    if lengths[256] == 0 {
        return Err("no end of block code");
    }
    Ok((Table::new(&lengths[..literals], 10)?, Table::new(&lengths[literals..total], 8)?))
}

/// The symbols of a block, up to its end code.
fn codes(r: &mut Reader, out: &mut Vec<u8>, limit: usize, lit: &Table, dist: &Table) -> Result<(), &'static str> {
    loop {
        r.refill();
        if r.overrun() {
            return Err(CUT);
        }
        let e = lit.find(r.buf);
        let l = e & 0xff;
        if l == 0 {
            return Err("an invalid code");
        }
        r.take(l);
        let symbol = (e >> 16) as usize;
        if symbol < 256 {
            if out.len() >= limit {
                return Err(TOO_LONG);
            }
            out.push(symbol as u8);
            continue;
        }
        if symbol == 256 {
            return Ok(());
        }
        let s = symbol - 257;
        if s >= 29 {
            return Err("an invalid length code");
        }
        // At most 15 + 5 + 15 + 13 bits since the refill.
        let length = LENGTH_BASE[s] as usize + r.take(LENGTH_EXTRA[s] as u32) as usize;
        let e = dist.find(r.buf);
        if e & 0xff == 0 {
            return Err("an invalid distance code");
        }
        r.take(e & 0xff);
        let d = (e >> 16) as usize;
        if d >= 30 {
            return Err("an invalid distance code");
        }
        let distance = DIST_BASE[d] as usize + r.take(DIST_EXTRA[d] as u32) as usize;
        if distance > out.len() {
            return Err("a distance before the start");
        }
        let mut length = length;
        let full = out.len() + length > limit;
        if full {
            length = limit - out.len();
        }
        let mut from = out.len() - distance;
        if distance == 1 {
            let byte = out[from];
            out.resize(out.len() + length, byte);
        } else if distance >= length {
            out.extend_from_within(from..from + length);
        } else {
            // Overlapping: the copy repeats itself, `distance` bytes a step.
            let mut left = length;
            while left > 0 {
                let n = left.min(distance);
                out.extend_from_within(from..from + n);
                from += n;
                left -= n;
            }
        }
        if full {
            return Err(TOO_LONG);
        }
    }
}
