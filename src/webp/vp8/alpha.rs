//! The alpha chunk payload (RFC 9649 section 2.7.1.2).
//!
//! The plane is run through one of the format's spatial filters, then stored either raw
//! or as a minimal lossless image stream (RFC 9649 section 3): no transforms, no color
//! cache, one prefix code group, LZ77 backward references.

/// The alpha plane of BGRA pixels, or `None` when every pixel is opaque.
pub fn extract(bgra: &[u8]) -> Option<Vec<u8>> {
    let px = bgra.as_chunks::<4>().0;
    if px.iter().all(|p| p[3] == 255) {
        return None;
    }
    Some(px.iter().map(|p| p[3]).collect())
}

const FILTER_NONE: u8 = 0;

/// Prediction of pixel `i` for a filter; the format's rules for the first row and column.
#[inline]
fn predict(a: &[u8], w: usize, i: usize, filter: u8) -> u8 {
    let (x, y) = (i % w, i / w);
    match (filter, x, y) {
        (0, _, _) | (_, 0, 0) => 0,
        (_, 0, _) => a[i - w],
        (_, _, 0) => a[i - 1],
        (1, _, _) => a[i - 1],
        (2, _, _) => a[i - w],
        _ => (a[i - 1] as i32 + a[i - w] as i32 - a[i - w - 1] as i32).clamp(0, 255) as u8,
    }
}

fn filtered(a: &[u8], w: usize, filter: u8) -> Vec<u8> {
    (0..a.len()).map(|i| a[i].wrapping_sub(predict(a, w, i, filter))).collect()
}

/// Zeroth-order entropy of a byte sequence, in bits.
fn entropy(data: &[u8]) -> f64 {
    let mut hist = [0u32; 256];
    for &v in data {
        hist[v as usize] += 1;
    }
    let n = data.len() as f64;
    hist.iter().filter(|&&c| c > 0).map(|&c| -(c as f64) * (c as f64 / n).log2()).sum()
}

/// An ALPH chunk payload for a `w` x `h` alpha plane, never larger than the raw form.
pub fn encode(alpha: &[u8], w: usize, h: usize) -> Vec<u8> {
    debug_assert_eq!(alpha.len(), w * h);
    // Pick the filter whose residual looks cheapest.
    let (filter, data) = (0..4u8)
        .map(|f| (f, if f == FILTER_NONE { alpha.to_vec() } else { filtered(alpha, w, f) }))
        .min_by(|a, b| entropy(&a.1).total_cmp(&entropy(&b.1)))
        .expect("four filters");
    let stream = lossless_stream(&data, w);
    if stream.len() < alpha.len() {
        let mut out = Vec::with_capacity(stream.len() + 1);
        out.push((filter << 2) | 1);
        out.extend_from_slice(&stream);
        out
    } else {
        let mut out = Vec::with_capacity(alpha.len() + 1);
        out.push(0);
        out.extend_from_slice(alpha);
        out
    }
}

/// Writes bits least significant first.
struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    fn new(capacity: usize) -> Self {
        Self { out: Vec::with_capacity(capacity), acc: 0, n: 0 }
    }

    #[inline]
    fn put(&mut self, value: u32, bits: u32) {
        debug_assert!(bits <= 32 && (bits == 32 || value >> bits == 0));
        self.acc |= (value as u64) << self.n;
        self.n += bits;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.out.push(self.acc as u8);
        }
        self.out
    }
}

/// Prefix code lengths for symbol counts, no longer than `max_len`.
/// Unused symbols get 0. A lone used symbol gets length 1.
fn code_lengths(counts: &[u32], max_len: u8) -> Vec<u8> {
    let mut lengths = vec![0u8; counts.len()];
    let used: Vec<usize> = (0..counts.len()).filter(|&s| counts[s] > 0).collect();
    match used.len() {
        0 => return lengths,
        1 => {
            lengths[used[0]] = 1;
            return lengths;
        }
        _ => {}
    }
    let mut weights: Vec<u64> = used.iter().map(|&s| counts[s] as u64).collect();
    loop {
        // Huffman's construction with two queues: sorted leaves, then merged nodes in order.
        let mut order: Vec<usize> = (0..used.len()).collect();
        order.sort_by_key(|&i| (weights[i], i));
        let n = used.len();
        let mut weight: Vec<u64> = order.iter().map(|&i| weights[i]).collect();
        let mut parent = vec![usize::MAX; 2 * n - 1];
        let (mut leaf, mut node) = (0, n);
        let take = |weight: &Vec<u64>, leaf: &mut usize, node: &mut usize, end: usize| {
            if *leaf < n && (*node >= end || weight[*leaf] <= weight[*node]) {
                *leaf += 1;
                *leaf - 1
            } else {
                *node += 1;
                *node - 1
            }
        };
        for _ in 0..n - 1 {
            let end = weight.len();
            let a = take(&weight, &mut leaf, &mut node, end);
            let b = take(&weight, &mut leaf, &mut node, end);
            parent[a] = end;
            parent[b] = end;
            weight.push(weight[a] + weight[b]);
        }
        let mut depth = vec![0u8; 2 * n - 1];
        for i in (0..2 * n - 2).rev() {
            depth[i] = depth[parent[i]] + 1;
        }
        if depth[..n].iter().all(|&d| d <= max_len) {
            for (k, &i) in order.iter().enumerate() {
                lengths[used[i]] = depth[k];
            }
            return lengths;
        }
        // Too deep: flatten the counts and try again.
        for w in weights.iter_mut() {
            *w = w.div_ceil(2);
        }
    }
}

/// Canonical codes for code lengths, bit-reversed for least-significant-first output.
fn canonical_codes(lengths: &[u8]) -> Vec<u16> {
    let mut count = [0u16; 16];
    for &l in lengths {
        count[l as usize] += 1;
    }
    count[0] = 0;
    let mut next = [0u16; 16];
    let mut code = 0u16;
    for len in 1..16 {
        code = (code + count[len - 1]) << 1;
        next[len] = code;
    }
    lengths
        .iter()
        .map(|&l| {
            if l == 0 {
                return 0;
            }
            let c = next[l as usize];
            next[l as usize] += 1;
            c.reverse_bits() >> (16 - l)
        })
        .collect()
}

/// A prefix code ready for writing symbols.
struct Code {
    lengths: Vec<u8>,
    codes: Vec<u16>,
    /// Only one symbol: it takes no bits.
    trivial: bool,
}

impl Code {
    #[inline]
    fn put(&self, bw: &mut BitWriter, sym: usize) {
        if !self.trivial {
            bw.put(self.codes[sym] as u32, self.lengths[sym] as u32);
        }
    }
}

const CODE_LENGTH_ORDER: [usize; 19] = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Builds a prefix code for `counts` and writes its description.
fn write_code(bw: &mut BitWriter, counts: &[u32]) -> Code {
    let lengths = code_lengths(counts, 15);
    let used: Vec<usize> = (0..lengths.len()).filter(|&s| lengths[s] > 0).collect();
    if used.len() <= 2 && used.iter().all(|&s| s < 256) {
        // Simple code: one or two symbols below 256.
        bw.put(1, 1);
        let s0 = used.first().copied().unwrap_or(0);
        bw.put((used.len().max(1) - 1) as u32, 1);
        if s0 < 2 {
            bw.put(0, 1);
            bw.put(s0 as u32, 1);
        } else {
            bw.put(1, 1);
            bw.put(s0 as u32, 8);
        }
        if used.len() == 2 {
            bw.put(used[1] as u32, 8);
        }
        let codes = canonical_codes(&lengths);
        return Code { lengths, codes, trivial: used.len() < 2 };
    }

    // Normal code: run-length coded lengths, themselves prefix coded.
    let mut tokens: Vec<(u8, u8, u8)> = Vec::new(); // symbol, extra bits, extra value
    let mut i = 0;
    while i < lengths.len() {
        let v = lengths[i];
        let mut run = lengths[i..].iter().take_while(|&&l| l == v).count();
        i += run;
        if v == 0 {
            while run >= 11 {
                let r = run.min(138);
                tokens.push((18, 7, (r - 11) as u8));
                run -= r;
            }
            if run >= 3 {
                tokens.push((17, 3, (run - 3) as u8));
                run = 0;
            }
            tokens.extend(std::iter::repeat_n((0, 0, 0), run));
        } else {
            tokens.push((v, 0, 0));
            run -= 1;
            while run >= 3 {
                let r = run.min(6);
                tokens.push((16, 2, (r - 3) as u8));
                run -= r;
            }
            tokens.extend(std::iter::repeat_n((v, 0, 0), run));
        }
    }
    let mut cl_counts = [0u32; 19];
    for &(s, _, _) in &tokens {
        cl_counts[s as usize] += 1;
    }
    // Keep at least two symbols so every token takes a bit.
    if cl_counts.iter().filter(|&&c| c > 0).count() < 2 {
        let spare = if cl_counts[0] == 0 { 0 } else { 1 };
        cl_counts[spare] = 1;
    }
    let cl_lengths = code_lengths(&cl_counts, 7);
    let cl_codes = canonical_codes(&cl_lengths);
    let n = CODE_LENGTH_ORDER.iter().rposition(|&s| cl_lengths[s] > 0).map_or(0, |p| p + 1).max(4);
    bw.put(0, 1);
    bw.put((n - 4) as u32, 4);
    for &s in &CODE_LENGTH_ORDER[..n] {
        bw.put(cl_lengths[s] as u32, 3);
    }
    bw.put(0, 1); // lengths for the whole alphabet follow
    for &(s, eb, ev) in &tokens {
        bw.put(cl_codes[s as usize] as u32, cl_lengths[s as usize] as u32);
        if eb > 0 {
            bw.put(ev as u32, eb as u32);
        }
    }
    let codes = canonical_codes(&lengths);
    Code { lengths, codes, trivial: used.len() < 2 }
}

/// Prefix symbol, extra bit count and extra bits for a length or distance code value.
#[inline]
fn prefix_of(v: u32) -> (usize, u32, u32) {
    if v <= 4 {
        return (v as usize - 1, 0, 0);
    }
    let d = v - 1;
    let h = 31 - d.leading_zeros();
    let second = (d >> (h - 1)) & 1;
    (2 * h as usize + second as usize, h - 1, d & ((1 << (h - 1)) - 1))
}

/// Neighbourhood offsets (x, y) for distance codes 1 to 120.
pub(crate) const NEIGHBOURS: [(i8, i8); 120] = [
    (0, 1), (1, 0), (1, 1), (-1, 1), (0, 2), (2, 0), (1, 2), (-1, 2), (2, 1), (-2, 1), (2, 2), (-2, 2),
    (0, 3), (3, 0), (1, 3), (-1, 3), (3, 1), (-3, 1), (2, 3), (-2, 3), (3, 2), (-3, 2), (0, 4), (4, 0),
    (1, 4), (-1, 4), (4, 1), (-4, 1), (3, 3), (-3, 3), (2, 4), (-2, 4), (4, 2), (-4, 2), (0, 5), (3, 4),
    (-3, 4), (4, 3), (-4, 3), (5, 0), (1, 5), (-1, 5), (5, 1), (-5, 1), (2, 5), (-2, 5), (5, 2), (-5, 2),
    (4, 4), (-4, 4), (3, 5), (-3, 5), (5, 3), (-5, 3), (0, 6), (6, 0), (1, 6), (-1, 6), (6, 1), (-6, 1),
    (2, 6), (-2, 6), (6, 2), (-6, 2), (4, 5), (-4, 5), (5, 4), (-5, 4), (3, 6), (-3, 6), (6, 3), (-6, 3),
    (0, 7), (7, 0), (1, 7), (-1, 7), (5, 5), (-5, 5), (7, 1), (-7, 1), (4, 6), (-4, 6), (6, 4), (-6, 4),
    (2, 7), (-2, 7), (7, 2), (-7, 2), (3, 7), (-3, 7), (7, 3), (-7, 3), (5, 6), (-5, 6), (6, 5), (-6, 5),
    (8, 0), (4, 7), (-4, 7), (7, 4), (-7, 4), (8, 1), (8, 2), (6, 6), (-6, 6), (8, 3), (5, 7), (-5, 7),
    (7, 5), (-7, 5), (8, 4), (6, 7), (-6, 7), (7, 6), (-7, 6), (8, 5), (7, 7), (-7, 7), (8, 6), (8, 7),
];

const MAX_COPY: usize = 4096;
/// Largest distance code value the format can carry.
const MAX_DIST_CODE: usize = 1 << 20;
const HASH_BITS: u32 = 16;
const CHAIN: usize = 24;

enum Token {
    Literal(u8),
    Copy { len: u32, code: u32 },
}

/// The image stream of a single-channel picture `w` pixels wide, values in green.
fn lossless_stream(data: &[u8], w: usize) -> Vec<u8> {
    let n = data.len();
    // Distance to distance code, for the close neighbourhood.
    let mut near: Vec<(usize, u32)> = NEIGHBOURS
        .iter()
        .enumerate()
        .filter_map(|(k, &(x, y))| {
            let d = x as isize + y as isize * w as isize;
            (d >= 1).then_some((d as usize, k as u32 + 1))
        })
        .collect();
    near.sort();
    near.dedup_by_key(|e| e.0);
    let dist_code = |d: usize| -> u32 {
        match near.binary_search_by_key(&d, |e| e.0) {
            Ok(k) => near[k].1,
            Err(_) => (d + 120) as u32,
        }
    };
    let max_dist = MAX_DIST_CODE - 120;

    let hash = |i: usize| -> usize {
        let v = data[i] as u32 | (data[i + 1] as u32) << 8 | (data[i + 2] as u32) << 16;
        (v.wrapping_mul(0x1e35_a7bd) >> (32 - HASH_BITS)) as usize
    };
    let mut head = vec![u32::MAX; 1 << HASH_BITS];
    let mut prev = vec![u32::MAX; n];
    let insert = |i: usize, head: &mut Vec<u32>, prev: &mut Vec<u32>| {
        if i + 3 <= n {
            let h = hash(i);
            prev[i] = head[h];
            head[h] = i as u32;
        }
    };
    let match_len = |a: usize, b: usize| -> usize {
        let limit = (n - b).min(MAX_COPY);
        data[a..a + limit].iter().zip(&data[b..b + limit]).take_while(|(x, y)| x == y).count()
    };

    let mut tokens = Vec::new();
    let mut i = 0;
    while i < n {
        let mut best = (0usize, 0usize, u32::MAX); // length, distance, code
        let consider = |d: usize, best: &mut (usize, usize, u32)| {
            if d == 0 || d > i || d > max_dist {
                return;
            }
            let len = match_len(i - d, i);
            let code = dist_code(d);
            if len > best.0 || (len == best.0 && code < best.2) {
                *best = (len, d, code);
            }
        };
        consider(1, &mut best);
        consider(w, &mut best);
        if i + 3 <= n && best.0 < MAX_COPY {
            let mut cand = head[hash(i)];
            let mut steps = 0;
            while cand != u32::MAX && steps < CHAIN {
                consider(i - cand as usize, &mut best);
                cand = prev[cand as usize];
                steps += 1;
            }
        }
        if best.0 >= 3 {
            for k in i..i + best.0 {
                insert(k, &mut head, &mut prev);
            }
            tokens.push(Token::Copy { len: best.0 as u32, code: best.2 });
            i += best.0;
        } else {
            insert(i, &mut head, &mut prev);
            tokens.push(Token::Literal(data[i]));
            i += 1;
        }
    }

    let mut green = vec![0u32; 256 + 24];
    let mut dist = vec![0u32; 40];
    for t in &tokens {
        match *t {
            Token::Literal(v) => green[v as usize] += 1,
            Token::Copy { len, code } => {
                green[256 + prefix_of(len).0] += 1;
                dist[prefix_of(code).0] += 1;
            }
        }
    }
    let mut bw = BitWriter::new(n / 4 + 64);
    bw.put(0, 1); // no transforms
    bw.put(0, 1); // no color cache
    bw.put(0, 1); // one prefix code group
    let g = write_code(&mut bw, &green);
    // Red, blue and alpha are always zero.
    let mut zero = vec![0u32; 256];
    zero[0] = 1;
    for _ in 0..3 {
        write_code(&mut bw, &zero);
    }
    let dcode = write_code(&mut bw, &dist);
    for t in &tokens {
        match *t {
            Token::Literal(v) => g.put(&mut bw, v as usize),
            Token::Copy { len, code } => {
                let (sym, eb, ev) = prefix_of(len);
                g.put(&mut bw, 256 + sym);
                bw.put(ev, eb);
                let (sym, eb, ev) = prefix_of(code);
                dcode.put(&mut bw, sym);
                bw.put(ev, eb);
            }
        }
    }
    bw.finish()
}
