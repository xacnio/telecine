//! Vorbis I decoding, after the Xiph.Org Vorbis I specification: Huffman
//! codebooks with vector lookup, floors 0 and 1, residues 0 to 2, channel
//! coupling and a windowed inverse MDCT whose halves overlap.

use std::f64::consts::PI;

use crate::aac::filterbank::Imdct;

/// A broken or unsupported packet.
#[derive(Debug)]
pub(crate) struct Broken;

/// The three headers in Xiph lacing, as Matroska keeps them.
pub(crate) fn split_config(config: &[u8]) -> Option<[&[u8]; 3]> {
    if config.first() != Some(&2) {
        return None;
    }
    let mut at = 1;
    let mut sizes = [0usize; 2];
    for size in &mut sizes {
        loop {
            let v = *config.get(at)?;
            at += 1;
            *size += v as usize;
            if v < 255 {
                break;
            }
        }
    }
    let (first, rest) = config.get(at..)?.split_at_checked(sizes[0])?;
    let (second, third) = rest.split_at_checked(sizes[1])?;
    Some([first, second, third])
}

/// The headers in Xiph lacing.
pub(crate) fn join_config(headers: [&[u8]; 3]) -> Vec<u8> {
    let mut out = vec![2];
    for header in &headers[..2] {
        out.extend(std::iter::repeat_n(255, header.len() / 255));
        out.push((header.len() % 255) as u8);
    }
    for header in headers {
        out.extend_from_slice(header);
    }
    out
}

/// Reads bits, low first; past the end it reads zeros.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn peek(&self, n: u32) -> u32 {
        let byte = self.at / 8;
        let mut window = 0u64;
        for i in 0..5 {
            window |= (self.data.get(byte + i).copied().unwrap_or(0) as u64) << (8 * i);
        }
        ((window >> (self.at % 8)) & ((1u64 << n) - 1)) as u32
    }

    fn read(&mut self, n: u32) -> u32 {
        let v = self.peek(n);
        self.at += n as usize;
        v
    }

    fn flag(&mut self) -> bool {
        self.read(1) == 1
    }

    /// Whether a read went past the end.
    fn over(&self) -> bool {
        self.at > self.data.len() * 8
    }
}

fn ilog(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// The specification's 32-bit float: 21-bit mantissa, 10-bit exponent.
fn unpack_float(x: u32) -> f32 {
    let v = (x & 0x1f_ffff) as f64 * 2f64.powi(((x >> 21) & 0x3ff) as i32 - 788);
    (if x & 0x8000_0000 != 0 { -v } else { v }) as f32
}

/// The greatest `r` with `r^dims <= entries`.
fn lookup1_values(entries: u32, dims: u32) -> u32 {
    let power = |r: u64| (0..dims).try_fold(1u64, |a, _| a.checked_mul(r).filter(|&v| v <= entries as u64));
    let mut r = (entries as f64).powf(1.0 / dims as f64) as u64;
    while power(r + 1).is_some() {
        r += 1;
    }
    while r > 0 && power(r).is_none() {
        r -= 1;
    }
    r as u32
}

/// Bits the first lookup of a codeword takes.
const TABLE_BITS: u32 = 10;
/// Marks a table slot whose codes are longer: the rest is their first index in `long`.
const LONGER: u32 = 1 << 31;

struct Codebook {
    dims: usize,
    /// By the next bits: entry << 6 | length, `LONGER | index`, or 0.
    table: Vec<u32>,
    table_bits: u32,
    /// Codes longer than the table, by their first bits: reversed code, length, entry.
    long: Vec<(u32, u8, u32)>,
    /// `dims` values per entry, when it has a lookup.
    values: Vec<f32>,
}

/// Each used entry's codeword, most significant bit first: the lowest free
/// code of its length, in entry order.
fn codewords(lengths: &[u8]) -> Option<Vec<u32>> {
    // Free subtrees: code and depth.
    let mut free: Vec<(u64, u8)> = vec![(0, 0)];
    let mut codes = vec![0u32; lengths.len()];
    for (code, &length) in codes.iter_mut().zip(lengths) {
        if length == 0 {
            continue;
        }
        let (i, &(node, depth)) =
            free.iter().enumerate().filter(|(_, (_, d))| *d <= length).min_by_key(|(_, (c, d))| c << (length - d))?;
        free.swap_remove(i);
        // The code is the leftmost leaf below; the right sibling at each level stays free.
        for d in depth + 1..=length {
            free.push(((node << (d - depth)) | 1, d));
        }
        *code = (node << (length - depth)) as u32;
    }
    Some(codes)
}

impl Codebook {
    fn parse(b: &mut Bits) -> Option<Self> {
        if b.read(24) != 0x56_4342 {
            return None;
        }
        let dims = b.read(16) as usize;
        let entries = b.read(24) as usize;
        if dims == 0 || entries == 0 || entries > b.data.len() * 8 {
            return None;
        }
        let mut lengths = vec![0u8; entries];
        if !b.flag() {
            let sparse = b.flag();
            for length in &mut lengths {
                if !sparse || b.flag() {
                    *length = b.read(5) as u8 + 1;
                }
            }
        } else {
            let mut length = b.read(5) + 1;
            let mut at = 0;
            while at < entries {
                let count = b.read(ilog((entries - at) as u32)) as usize;
                if at + count > entries || length > 32 || b.over() {
                    return None;
                }
                lengths[at..at + count].fill(length as u8);
                at += count;
                length += 1;
            }
        }
        let lookup = b.read(4);
        let values = match lookup {
            0 => Vec::new(),
            1 | 2 => {
                let min = unpack_float(b.read(32));
                let delta = unpack_float(b.read(32));
                let bits = b.read(4) + 1;
                let sequence = b.flag();
                let count =
                    if lookup == 1 { lookup1_values(entries as u32, dims as u32) as usize } else { entries.checked_mul(dims)? };
                if count as u64 * bits as u64 > (b.data.len() * 8) as u64 || entries * dims > 1 << 24 {
                    return None;
                }
                let multiplicands: Vec<u32> = (0..count).map(|_| b.read(bits)).collect();
                let mut values = vec![0f32; entries * dims];
                for (entry, vector) in values.chunks_exact_mut(dims).enumerate() {
                    let mut last = 0f32;
                    let mut divisor = 1usize;
                    for (i, v) in vector.iter_mut().enumerate() {
                        let m = if lookup == 1 { (entry / divisor) % count } else { entry * dims + i };
                        *v = multiplicands[m] as f32 * delta + min + last;
                        if sequence {
                            last = *v;
                        }
                        divisor = divisor.saturating_mul(count);
                    }
                }
                values
            }
            _ => return None,
        };
        if b.over() {
            return None;
        }
        let codes = codewords(&lengths)?;
        let table_bits = lengths.iter().copied().max().unwrap_or(0).min(TABLE_BITS as u8) as u32;
        let mut table = vec![0u32; 1 << table_bits];
        let mut long = Vec::new();
        for (entry, (&code, &length)) in codes.iter().zip(&lengths).enumerate() {
            if length == 0 {
                continue;
            }
            let reversed = code.reverse_bits() >> (32 - length as u32);
            if length as u32 <= table_bits {
                for slot in table.iter_mut().skip(reversed as usize).step_by(1 << length) {
                    *slot = (entry as u32) << 6 | length as u32;
                }
            } else {
                long.push((reversed, length, entry as u32));
            }
        }
        let mask = (1u32 << table_bits) - 1;
        long.sort_by_key(|&(code, length, _)| (code & mask, length));
        for (i, &(code, ..)) in long.iter().enumerate().rev() {
            table[(code & mask) as usize] = LONGER | i as u32;
        }
        Some(Self { dims, table, table_bits, long, values })
    }

    /// The next entry; `None` past the end or for a code that isn't there.
    fn entry(&self, b: &mut Bits) -> Option<u32> {
        let hit = self.table[b.peek(self.table_bits) as usize];
        if hit & LONGER == 0 {
            if hit == 0 {
                return None;
            }
            b.at += (hit & 63) as usize;
            return (!b.over()).then_some(hit >> 6);
        }
        let bits = b.peek(32);
        let mask = (1u32 << self.table_bits) - 1;
        let first = self.long[(hit & !LONGER) as usize].0 & mask;
        for &(code, length, entry) in self.long[(hit & !LONGER) as usize..].iter().take_while(|l| l.0 & mask == first) {
            let wanted = if length == 32 { u32::MAX } else { (1 << length) - 1 };
            if bits & wanted == code {
                b.at += length as usize;
                return (!b.over()).then_some(entry);
            }
        }
        None
    }

    fn vector(&self, b: &mut Bits) -> Option<&[f32]> {
        let entry = self.entry(b)? as usize;
        self.values.get(entry * self.dims..(entry + 1) * self.dims)
    }
}

/// The floor 1 amplitudes: 140 dB in 256 steps.
fn inverse_db() -> &'static [f32; 256] {
    static TABLE: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|i| 10f64.powf((i as f64 - 255.0) * 140.0 / 256.0 / 20.0) as f32))
}

struct Floor0 {
    order: usize,
    amplitude_bits: u32,
    amplitude_offset: u32,
    bark_size: u32,
    books: Vec<u8>,
    /// The bark of each line, for the short and the long block.
    maps: [Vec<u32>; 2],
}

struct Class {
    dims: usize,
    sub_bits: u32,
    master: usize,
    books: [i16; 8],
}

struct Floor1 {
    partitions: Vec<u8>,
    classes: Vec<Class>,
    multiplier: i32,
    xs: Vec<i32>,
    /// Indices by x.
    sorted: Vec<usize>,
    /// The nearest points before each, below and above it.
    neighbors: Vec<(usize, usize)>,
}

enum Floor {
    Zero(Floor0),
    One(Floor1),
}

fn bark(x: f64) -> f64 {
    13.1 * (0.00074 * x).atan() + 2.24 * (0.000_000_018_5 * x * x).atan() + 0.0001 * x
}

impl Floor {
    fn parse(b: &mut Bits, books: &[Codebook], blocks: [usize; 2]) -> Option<Self> {
        let book = |v: u32| ((v as usize) < books.len()).then_some(v as usize);
        match b.read(16) {
            0 => {
                let order = b.read(8) as usize;
                let rate = b.read(16);
                let bark_size = b.read(16);
                let amplitude_bits = b.read(6);
                let amplitude_offset = b.read(8);
                let count = b.read(4) as usize + 1;
                let list = (0..count).map(|_| book(b.read(8)).map(|v| v as u8)).collect::<Option<Vec<u8>>>()?;
                if order == 0 || rate == 0 || bark_size == 0 {
                    return None;
                }
                let map = |half: usize| -> Vec<u32> {
                    let scale = bark_size as f64 / bark(0.5 * rate as f64);
                    (0..half)
                        .map(|i| ((bark(rate as f64 * i as f64 / (2 * half) as f64) * scale).floor() as u32).min(bark_size - 1))
                        .collect()
                };
                let maps = [map(blocks[0] / 2), map(blocks[1] / 2)];
                Some(Self::Zero(Floor0 { order, amplitude_bits, amplitude_offset, bark_size, books: list, maps }))
            }
            1 => {
                let count = b.read(5) as usize;
                let partitions: Vec<u8> = (0..count).map(|_| b.read(4) as u8).collect();
                let class_count = partitions.iter().max().map_or(0, |&c| c as usize + 1);
                let mut classes = Vec::with_capacity(class_count);
                for _ in 0..class_count {
                    let dims = b.read(3) as usize + 1;
                    let sub_bits = b.read(2);
                    let master = if sub_bits > 0 { book(b.read(8))? } else { 0 };
                    let mut list = [-1i16; 8];
                    for slot in list.iter_mut().take(1 << sub_bits) {
                        let v = b.read(8);
                        if v > 0 {
                            *slot = book(v - 1)? as i16;
                        }
                    }
                    classes.push(Class { dims, sub_bits, master, books: list });
                }
                let multiplier = b.read(2) as i32 + 1;
                let range_bits = b.read(4);
                let mut xs = vec![0, 1 << range_bits];
                for &class in &partitions {
                    for _ in 0..classes[class as usize].dims {
                        xs.push(b.read(range_bits) as i32);
                    }
                }
                let mut sorted: Vec<usize> = (0..xs.len()).collect();
                sorted.sort_by_key(|&i| xs[i]);
                if xs.len() > 65 || sorted.windows(2).any(|w| xs[w[0]] == xs[w[1]]) {
                    return None;
                }
                let neighbors = (0..xs.len())
                    .map(|i| {
                        let low = (0..i).filter(|&j| xs[j] < xs[i]).max_by_key(|&j| xs[j]).unwrap_or(0);
                        let high = (0..i).filter(|&j| xs[j] > xs[i]).min_by_key(|&j| xs[j]).unwrap_or(1);
                        (low, high)
                    })
                    .collect();
                Some(Self::One(Floor1 { partitions, classes, multiplier, xs, sorted, neighbors }))
            }
            _ => None,
        }
    }

    /// Reads the floor of one channel and draws its curve into `out`;
    /// false if the channel is unused.
    fn decode(&self, b: &mut Bits, books: &[Codebook], long: bool, out: &mut [f32]) -> bool {
        match self {
            Self::Zero(f) => f.decode(b, books, long, out),
            Self::One(f) => f.decode(b, books, out),
        }
    }
}

impl Floor0 {
    fn decode(&self, b: &mut Bits, books: &[Codebook], long: bool, out: &mut [f32]) -> bool {
        let amplitude = b.read(self.amplitude_bits);
        if amplitude == 0 || b.over() {
            return false;
        }
        let Some(&book) = self.books.get(b.read(ilog(self.books.len() as u32)) as usize) else { return false };
        let book = &books[book as usize];
        let mut coefficients: Vec<f64> = Vec::with_capacity(self.order + book.dims);
        let mut last = 0f32;
        while coefficients.len() < self.order {
            let Some(vector) = book.vector(b) else { return false };
            coefficients.extend(vector.iter().map(|&v| (v + last) as f64));
            last = coefficients.last().copied().unwrap_or(0.0) as f32;
        }
        let cosines: Vec<f64> = coefficients[..self.order].iter().map(|c| c.cos()).collect();
        let map = &self.maps[long as usize];
        let scale = amplitude as f64 * self.amplitude_offset as f64 / ((1u64 << self.amplitude_bits) - 1) as f64;
        let mut i = 0;
        while i < out.len().min(map.len()) {
            let w = PI * map[i] as f64 / self.bark_size as f64;
            let cw = w.cos();
            let product = |start: usize| cosines.iter().skip(start).step_by(2).map(|&c| 4.0 * (c - cw) * (c - cw)).product::<f64>();
            let (p, q) = if self.order % 2 == 1 {
                ((1.0 - cw * cw) * product(1), 0.25 * product(0))
            } else {
                ((1.0 - cw) / 2.0 * product(1), (1.0 + cw) / 2.0 * product(0))
            };
            let value = (0.115_129_25 * (scale / (p + q).sqrt() - self.amplitude_offset as f64)).exp() as f32;
            let bark = map[i];
            while i < out.len().min(map.len()) && map[i] == bark {
                out[i] = value;
                i += 1;
            }
        }
        true
    }
}

fn render_point(x0: i32, y0: i32, x1: i32, y1: i32, x: i32) -> i32 {
    let dy = y1 - y0;
    let off = dy.abs() * (x - x0) / (x1 - x0);
    if dy < 0 { y0 - off } else { y0 + off }
}

/// Draws the line in dB steps, from `x0` up to but not at `x1`.
fn render_line(x0: i32, y0: i32, x1: i32, y1: i32, out: &mut [f32]) {
    let db = inverse_db();
    let (dy, adx) = (y1 - y0, x1 - x0);
    if adx <= 0 {
        return;
    }
    let base = dy / adx;
    let step = if dy < 0 { base - 1 } else { base + 1 };
    let ady = dy.abs() - base.abs() * adx;
    let end = x1.min(out.len() as i32);
    let mut put = |x: i32, y: i32| {
        if let Some(v) = out.get_mut(x as usize) {
            *v = db[y.clamp(0, 255) as usize];
        }
    };
    let (mut y, mut err) = (y0, 0);
    put(x0, y);
    for x in x0 + 1..end {
        err += ady;
        if err >= adx {
            err -= adx;
            y += step;
        } else {
            y += base;
        }
        put(x, y);
    }
}

impl Floor1 {
    fn decode(&self, b: &mut Bits, books: &[Codebook], out: &mut [f32]) -> bool {
        if !b.flag() {
            return false;
        }
        let range = [256, 128, 86, 64][self.multiplier as usize - 1];
        let bits = ilog(range as u32 - 1);
        let count = self.xs.len();
        let mut ys = [0i32; 65];
        ys[0] = b.read(bits) as i32;
        ys[1] = b.read(bits) as i32;
        let mut at = 2;
        for &class in &self.partitions {
            let c = &self.classes[class as usize];
            let mut word = if c.sub_bits > 0 {
                match books[c.master].entry(b) {
                    Some(v) => v,
                    None => return false,
                }
            } else {
                0
            };
            for y in &mut ys[at..at + c.dims] {
                let book = c.books[(word & ((1 << c.sub_bits) - 1)) as usize];
                word >>= c.sub_bits;
                if book >= 0 {
                    match books[book as usize].entry(b) {
                        Some(v) => *y = v as i32,
                        None => return false,
                    }
                }
            }
            at += c.dims;
        }
        if b.over() {
            return false;
        }
        // Each point from its neighbours' line and its coded offset.
        let mut finals = [0i32; 65];
        let mut drawn = [false; 65];
        (finals[0], finals[1]) = (ys[0], ys[1]);
        (drawn[0], drawn[1]) = (true, true);
        for i in 2..count {
            let (low, high) = self.neighbors[i];
            let predicted = render_point(self.xs[low], finals[low], self.xs[high], finals[high], self.xs[i]);
            let value = ys[i];
            let (high_room, low_room) = (range - predicted, predicted);
            let room = high_room.min(low_room) * 2;
            finals[i] = if value == 0 {
                predicted
            } else {
                drawn[low] = true;
                drawn[high] = true;
                drawn[i] = true;
                if value >= room {
                    if high_room > low_room { value - low_room + predicted } else { predicted - value + high_room - 1 }
                } else if value % 2 == 1 {
                    predicted - (value + 1) / 2
                } else {
                    predicted + value / 2
                }
            };
        }
        let m = self.multiplier;
        let (mut lx, mut ly) = (0, finals[0] * m);
        let (mut hx, mut hy) = (0, 0);
        for &i in &self.sorted[1..] {
            if drawn[i] {
                (hx, hy) = (self.xs[i], finals[i] * m);
                render_line(lx, ly, hx, hy, out);
                (lx, ly) = (hx, hy);
            }
        }
        if (hx as usize) < out.len() {
            render_line(hx, hy, out.len() as i32, hy, out);
        }
        true
    }
}

struct Residue {
    kind: u32,
    begin: usize,
    end: usize,
    partition: usize,
    classes: usize,
    classbook: usize,
    books: Vec<[i16; 8]>,
}

impl Residue {
    fn parse(b: &mut Bits, books: &[Codebook]) -> Option<Self> {
        let kind = b.read(16);
        if kind > 2 {
            return None;
        }
        let begin = b.read(24) as usize;
        let end = b.read(24) as usize;
        let partition = b.read(24) as usize + 1;
        let classes = b.read(6) as usize + 1;
        let classbook = b.read(8) as usize;
        let cascades: Vec<u32> = (0..classes)
            .map(|_| {
                let low = b.read(3);
                let high = if b.flag() { b.read(5) } else { 0 };
                high << 3 | low
            })
            .collect();
        let mut list = vec![[-1i16; 8]; classes];
        for (cascade, slots) in cascades.iter().zip(&mut list) {
            for (pass, slot) in slots.iter_mut().enumerate() {
                if cascade >> pass & 1 == 1 {
                    let book = b.read(8) as usize;
                    if books.get(book)?.values.is_empty() {
                        return None;
                    }
                    *slot = book as i16;
                }
            }
        }
        books.get(classbook)?;
        Some(Self { kind, begin, end, partition, classes, classbook, books: list })
    }

    /// Adds the residue of the channels in `chans` into their vectors of
    /// `half` lines; those marked to skip get none.
    fn decode(&self, b: &mut Bits, books: &[Codebook], half: usize, chans: &[(usize, bool)], spectrum: &mut [Vec<f32>], scratch: &mut Vec<f32>) {
        if self.kind == 2 {
            if chans.iter().all(|c| c.1) {
                return;
            }
            let count = chans.len();
            scratch.clear();
            scratch.resize(half * count, 0.0);
            self.vectors(b, books, &mut [&mut scratch[..]], &[false]);
            for (i, frame) in scratch.chunks_exact(count).enumerate() {
                for (&(c, _), &v) in chans.iter().zip(frame) {
                    spectrum[c][i] = v;
                }
            }
            return;
        }
        let skip: Vec<bool> = chans.iter().map(|c| c.1).collect();
        let mut vectors: Vec<&mut [f32]> =
            spectrum.iter_mut().enumerate().filter(|(c, _)| chans.iter().any(|x| x.0 == *c)).map(|(_, v)| &mut v[..half]).collect();
        self.vectors(b, books, &mut vectors, &skip);
    }

    /// Reads partitions into `vectors` pass by pass; an end of the packet
    /// leaves the rest zero.
    fn vectors(&self, b: &mut Bits, books: &[Codebook], vectors: &mut [&mut [f32]], skip: &[bool]) {
        let size = vectors.first().map_or(0, |v| v.len());
        let (begin, end) = (self.begin.min(size), self.end.min(size));
        let classbook = &books[self.classbook];
        let per_word = classbook.dims;
        let parts = end.saturating_sub(begin) / self.partition;
        if parts == 0 {
            return;
        }
        let stride = parts + per_word;
        let mut classes = vec![0u8; vectors.len() * stride];
        for pass in 0..8 {
            let mut part = 0;
            while part < parts {
                if pass == 0 {
                    for j in (0..vectors.len()).filter(|&j| !skip[j]) {
                        let Some(mut word) = classbook.entry(b) else { return };
                        for i in (0..per_word).rev() {
                            classes[j * stride + part + i] = (word % self.classes as u32) as u8;
                            word /= self.classes as u32;
                        }
                    }
                }
                for _ in 0..per_word {
                    if part >= parts {
                        break;
                    }
                    for j in (0..vectors.len()).filter(|&j| !skip[j]) {
                        let book = self.books[classes[j * stride + part] as usize][pass];
                        if book < 0 {
                            continue;
                        }
                        let book = &books[book as usize];
                        let at = begin + part * self.partition;
                        let v = &mut vectors[j][at..at + self.partition];
                        let read = if self.kind == 0 { interleaved(b, book, v) } else { in_order(b, book, v) };
                        if !read {
                            return;
                        }
                    }
                    part += 1;
                }
            }
        }
    }
}

/// Residue 0: each vector's values go `step` apart.
fn interleaved(b: &mut Bits, book: &Codebook, v: &mut [f32]) -> bool {
    let step = v.len() / book.dims;
    for i in 0..step {
        let Some(values) = book.vector(b) else { return false };
        for (j, &x) in values.iter().enumerate() {
            v[i + j * step] += x;
        }
    }
    true
}

/// Residues 1 and 2: the values in order.
fn in_order(b: &mut Bits, book: &Codebook, v: &mut [f32]) -> bool {
    let mut i = 0;
    while i < v.len() {
        let Some(values) = book.vector(b) else { return false };
        for &x in values {
            if let Some(slot) = v.get_mut(i) {
                *slot += x;
            }
            i += 1;
        }
    }
    true
}

struct Mapping {
    mux: Vec<u8>,
    /// Floor and residue of each submap.
    submaps: Vec<(usize, usize)>,
    /// Magnitude and angle channels.
    coupling: Vec<(usize, usize)>,
}

#[derive(Clone, Copy)]
struct Mode {
    long: bool,
    mapping: usize,
}

/// The stream's headers, parsed.
pub(crate) struct Setup {
    channels: usize,
    blocks: [usize; 2],
    books: Vec<Codebook>,
    floors: Vec<Floor>,
    residues: Vec<Residue>,
    mappings: Vec<Mapping>,
    modes: Vec<Mode>,
}

impl Setup {
    /// From the headers in Xiph lacing.
    pub fn parse(config: &[u8]) -> Option<Self> {
        let [ident, _, setup] = split_config(config)?;
        if ident.len() < 30 || ident[0] != 1 || &ident[1..7] != b"vorbis" || ident[7..11] != [0; 4] || ident[29] & 1 == 0 {
            return None;
        }
        let channels = ident[11] as usize;
        let rate = u32::from_le_bytes(ident[12..16].try_into().unwrap());
        let blocks = [1usize << (ident[28] & 15), 1usize << (ident[28] >> 4)];
        if !(1..=8).contains(&channels) || rate == 0 || blocks[0] < 64 || blocks[1] > 8192 || blocks[0] > blocks[1] {
            return None;
        }
        if setup.len() < 7 || setup[0] != 5 || &setup[1..7] != b"vorbis" {
            return None;
        }
        let b = &mut Bits { data: &setup[7..], at: 0 };
        let books = (0..b.read(8) + 1).map(|_| Codebook::parse(b)).collect::<Option<Vec<_>>>()?;
        // Time domain transforms: placeholders.
        for _ in 0..b.read(6) + 1 {
            if b.read(16) != 0 {
                return None;
            }
        }
        let floors = (0..b.read(6) + 1).map(|_| Floor::parse(b, &books, blocks)).collect::<Option<Vec<_>>>()?;
        let residues = (0..b.read(6) + 1).map(|_| Residue::parse(b, &books)).collect::<Option<Vec<_>>>()?;
        let channel_bits = ilog(channels as u32 - 1);
        let mut mappings = Vec::new();
        for _ in 0..b.read(6) + 1 {
            if b.read(16) != 0 {
                return None;
            }
            let submaps = if b.flag() { b.read(4) as usize + 1 } else { 1 };
            let mut coupling = Vec::new();
            if b.flag() {
                for _ in 0..b.read(8) + 1 {
                    let (m, a) = (b.read(channel_bits) as usize, b.read(channel_bits) as usize);
                    if m == a || m >= channels || a >= channels {
                        return None;
                    }
                    coupling.push((m, a));
                }
            }
            if b.read(2) != 0 {
                return None;
            }
            let mux = if submaps > 1 { (0..channels).map(|_| b.read(4) as u8).collect() } else { vec![0; channels] };
            if mux.iter().any(|&m| m as usize >= submaps) {
                return None;
            }
            let submaps = (0..submaps)
                .map(|_| {
                    b.read(8);
                    let (floor, residue) = (b.read(8) as usize, b.read(8) as usize);
                    (floor < floors.len() && residue < residues.len()).then_some((floor, residue))
                })
                .collect::<Option<Vec<_>>>()?;
            mappings.push(Mapping { mux, submaps, coupling });
        }
        let mut modes = Vec::new();
        for _ in 0..b.read(6) + 1 {
            let long = b.flag();
            let (window, transform, mapping) = (b.read(16), b.read(16), b.read(8) as usize);
            if window != 0 || transform != 0 || mapping >= mappings.len() {
                return None;
            }
            modes.push(Mode { long, mapping });
        }
        if !b.flag() || b.over() {
            return None;
        }
        Some(Self { channels, blocks, books, floors, residues, mappings, modes })
    }

    fn mode(&self, b: &mut Bits) -> Option<Mode> {
        if b.read(1) != 0 {
            return None;
        }
        self.modes.get(b.read(ilog(self.modes.len() as u32 - 1)) as usize).copied()
    }

    /// The block size of an audio packet.
    pub fn block_of(&self, packet: &[u8]) -> Option<usize> {
        let mode = self.mode(&mut Bits { data: packet, at: 0 })?;
        Some(self.blocks[mode.long as usize])
    }
}

/// Where each output channel comes from: Vorbis order to speaker mask order.
fn speaker_order(channels: usize) -> Vec<usize> {
    match channels {
        // L C R.
        3 => vec![0, 2, 1],
        // L C R BL BR.
        5 => vec![0, 2, 1, 3, 4],
        // L C R BL BR LFE.
        6 => vec![0, 2, 1, 5, 3, 4],
        // L C R SL SR BC LFE.
        7 => vec![0, 2, 1, 6, 3, 4, 5],
        // L C R SL SR BL BR LFE.
        8 => vec![0, 2, 1, 7, 5, 6, 3, 4],
        _ => (0..channels).collect(),
    }
}

pub(crate) struct VorbisDecoder {
    setup: Setup,
    imdct: [Imdct; 2],
    /// The rising window half of each block size.
    slopes: [Vec<f32>; 2],
    /// The second half of each channel's last block, windowed.
    overlap: Vec<Vec<f32>>,
    /// The last block's size.
    previous: Option<usize>,
    curves: Vec<Vec<f32>>,
    spectrum: Vec<Vec<f32>>,
    pcm: Vec<f32>,
    scratch: Vec<f32>,
    order: Vec<usize>,
}

impl VorbisDecoder {
    pub fn new(setup: Setup) -> Self {
        let slope = |half: usize| -> Vec<f32> {
            (0..half)
                .map(|i| {
                    let s = ((i as f64 + 0.5) / half as f64 * PI / 2.0).sin();
                    (PI / 2.0 * s * s).sin() as f32
                })
                .collect()
        };
        let [short, long] = setup.blocks;
        let channels = setup.channels;
        Self {
            imdct: [Imdct::scaled(short / 2, 1.0), Imdct::scaled(long / 2, 1.0)],
            slopes: [slope(short / 2), slope(long / 2)],
            overlap: vec![Vec::new(); channels],
            previous: None,
            curves: vec![vec![0.0; long / 2]; channels],
            spectrum: vec![vec![0.0; long / 2]; channels],
            pcm: vec![0.0; long],
            scratch: Vec::new(),
            order: speaker_order(channels),
            setup,
        }
    }

    /// Forgets the last block, for a seek.
    pub fn reset(&mut self) {
        self.previous = None;
    }

    /// One packet to interleaved samples, channels in speaker mask order:
    /// the overlap of the last block and this one, none for the first.
    pub fn decode(&mut self, packet: &[u8]) -> Result<Vec<f32>, Broken> {
        if packet.is_empty() {
            return Ok(Vec::new());
        }
        let s = &self.setup;
        let mut b = Bits { data: packet, at: 0 };
        let mode = s.mode(&mut b).ok_or(Broken)?;
        let [short, _] = s.blocks;
        let n = s.blocks[mode.long as usize];
        let half = n / 2;
        let (prev_long, next_long) = if mode.long { (b.flag(), b.flag()) } else { (false, false) };
        if b.over() {
            return Err(Broken);
        }
        let mapping = &s.mappings[mode.mapping];
        let channels = s.channels;
        let mut used = vec![false; channels];
        for (c, u) in used.iter_mut().enumerate() {
            let floor = &s.floors[mapping.submaps[mapping.mux[c] as usize].0];
            *u = floor.decode(&mut b, &s.books, mode.long, &mut self.curves[c][..half]);
        }
        let mut skip: Vec<bool> = used.iter().map(|u| !u).collect();
        for &(m, a) in &mapping.coupling {
            if !skip[m] || !skip[a] {
                (skip[m], skip[a]) = (false, false);
            }
        }
        for v in &mut self.spectrum {
            v[..half].fill(0.0);
        }
        for (i, &(_, residue)) in mapping.submaps.iter().enumerate() {
            let chans: Vec<(usize, bool)> = (0..channels).filter(|&c| mapping.mux[c] as usize == i).map(|c| (c, skip[c])).collect();
            s.residues[residue].decode(&mut b, &s.books, half, &chans, &mut self.spectrum, &mut self.scratch);
        }
        for &(m, a) in mapping.coupling.iter().rev() {
            for j in 0..half {
                let (mv, av) = (self.spectrum[m][j], self.spectrum[a][j]);
                let (new_m, new_a) = match (mv > 0.0, av > 0.0) {
                    (true, true) => (mv, mv - av),
                    (true, false) => (mv + av, mv),
                    (false, true) => (mv, mv + av),
                    (false, false) => (mv - av, mv),
                };
                (self.spectrum[m][j], self.spectrum[a][j]) = (new_m, new_a);
            }
        }
        let (left_at, left) = if mode.long && !prev_long { (n / 4 - short / 4, 0) } else { (0, mode.long as usize) };
        let (right_at, right) = if mode.long && !next_long { (3 * n / 4 - short / 4, 0) } else { (half, mode.long as usize) };
        let out_len = self.previous.map_or(0, |p| p / 4 + n / 4);
        let mut out = vec![0f32; out_len * channels];
        for c in 0..channels {
            let spectrum = &mut self.spectrum[c][..half];
            if used[c] {
                for (x, f) in spectrum.iter_mut().zip(&self.curves[c]) {
                    *x *= f;
                }
            } else {
                spectrum.fill(0.0);
            }
            let pcm = &mut self.pcm[..n];
            self.imdct[mode.long as usize].run(spectrum, pcm);
            let (rise, fall) = (&self.slopes[left], &self.slopes[right]);
            pcm[..left_at].fill(0.0);
            for (v, w) in pcm[left_at..left_at + rise.len()].iter_mut().zip(rise) {
                *v *= w;
            }
            for (v, w) in pcm[right_at..right_at + fall.len()].iter_mut().zip(fall.iter().rev()) {
                *v *= w;
            }
            pcm[right_at + fall.len()..].fill(0.0);
            if let Some(previous) = self.previous {
                let start = (n / 4) as isize - (previous / 4) as isize;
                let saved = &self.overlap[c];
                let to = self.order.iter().position(|&from| from == c).unwrap_or(c);
                for (j, frame) in out.chunks_exact_mut(channels).enumerate() {
                    let at = start + j as isize;
                    let own = if at >= 0 { pcm[at as usize] } else { 0.0 };
                    frame[to] = own + saved.get(j).copied().unwrap_or(0.0);
                }
            }
            self.overlap[c].clear();
            self.overlap[c].extend_from_slice(&pcm[half..]);
        }
        self.previous = Some(n);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codewords_follow_the_specification() {
        // The specification's example.
        let codes = codewords(&[2, 4, 4, 4, 4, 2, 3, 3]).unwrap();
        assert_eq!(codes, [0b00, 0b0100, 0b0101, 0b0110, 0b0111, 0b10, 0b110, 0b111]);
        assert!(codewords(&[1, 1, 1]).is_none());
        assert_eq!(lookup1_values(8, 3), 2);
        assert_eq!(lookup1_values(26, 3), 2);
        assert_eq!(lookup1_values(27, 3), 3);
    }

    #[test]
    fn decodes_a_sine_from_ogg() {
        let data = include_bytes!("demuxer/testdata/sine.ogg");
        let mut demuxer = crate::Demuxer::open(std::io::Cursor::new(&data[..])).unwrap();
        let track = demuxer.tracks()[0].clone();
        assert!(matches!(track.kind, crate::TrackKind::Audio { codec: crate::AudioCodec::Vorbis, sample_rate: 8000, channels: 1 }));
        let mut decoder = crate::AudioDecoder::for_track(&track, None).unwrap();
        let mut got = Vec::new();
        while let Some(packet) = demuxer.read().unwrap() {
            decoder.decode(&packet.data, packet.pts).unwrap();
            while let Some(frame) = decoder.receive() {
                got.extend(frame.samples);
            }
        }
        decoder.flush().unwrap();
        while let Some(frame) = decoder.receive() {
            got.extend(frame.samples);
        }
        // Half a second of 440 Hz at an eighth of full scale.
        assert_eq!(got.len(), 4000);
        let ideal = |n: usize| (2.0 * PI * 440.0 * n as f64 / 8000.0).sin() / 8.0;
        let (err, sig) = got.iter().enumerate().fold((0f64, 0f64), |(e, s), (n, &x)| (e + (x as f64 - ideal(n)).powi(2), s + ideal(n).powi(2)));
        let snr = 10.0 * (sig / err).log10();
        assert!(snr > 30.0, "{snr:.1} dB");
    }
}
