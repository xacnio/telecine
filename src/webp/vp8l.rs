//! Lossless WebP (VP8L) decoding, RFC 9649 section 3: transforms, color
//! cache, meta prefix codes and backward references.

use crate::webp::vp8::NEIGHBOURS;

/// Bits the first lookup table of a prefix code takes.
const ROOT_BITS: u32 = 8;
const LINK: u32 = 1 << 31;
/// Order the code length code's own lengths come in.
const LENGTH_ORDER: [usize; 19] = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

type Res<T> = Result<T, String>;

/// A VP8L chunk: its width, height and ARGB pixels, top row first.
pub(crate) fn decode(data: &[u8]) -> Res<(usize, usize, Vec<u32>)> {
    let mut br = BitReader::new(data);
    if br.read(8) != 0x2f {
        return Err("not a lossless bitstream".into());
    }
    let width = br.read(14) as usize + 1;
    let height = br.read(14) as usize + 1;
    let _alpha = br.read(1);
    if br.read(3) != 0 {
        return Err("unknown lossless version".into());
    }
    let pixels = image_stream(&mut br, width, height)?;
    Ok((width, height, pixels))
}

/// An image stream with no header, as an alpha chunk holds it.
pub(crate) fn decode_stream(data: &[u8], width: usize, height: usize) -> Res<Vec<u32>> {
    image_stream(&mut BitReader::new(data), width, height)
}

/// Reads bits least significant first. Past the end it reads zeros and
/// remembers that it did.
struct BitReader<'a> {
    data: &'a [u8],
    /// Next byte to load, counting the zeros loaded past the end.
    pos: usize,
    acc: u64,
    count: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, acc: 0, count: 0 }
    }

    #[inline]
    fn fill(&mut self) {
        while self.count <= 56 {
            let byte = self.data.get(self.pos).copied().unwrap_or(0);
            self.acc |= (byte as u64) << self.count;
            self.pos += 1;
            self.count += 8;
        }
    }

    /// The next `n` bits, at most 32, without taking them.
    #[inline]
    fn peek(&mut self, n: u32) -> u32 {
        if self.count < n {
            self.fill();
        }
        (self.acc & ((1u64 << n) - 1)) as u32
    }

    #[inline]
    fn skip(&mut self, n: u32) {
        self.acc >>= n;
        self.count -= n;
    }

    #[inline]
    fn read(&mut self, n: u32) -> u32 {
        let v = self.peek(n);
        self.skip(n);
        v
    }

    /// Whether more bits were taken than the data holds.
    fn past_end(&self) -> bool {
        self.pos * 8 - self.count as usize > self.data.len() * 8
    }
}

/// A canonical prefix code as a two-level lookup table: eight bits first,
/// then a second table for longer codes.
struct Code {
    /// Low 16 bits: symbol, or second table offset. Bits 16 to 23: length,
    /// or second table bits for a link.
    table: Vec<u32>,
}

impl Code {
    fn new(lengths: &[u8]) -> Res<Self> {
        let mut count = [0u32; 16];
        for &l in lengths {
            count[l as usize] += 1;
        }
        count[0] = 0;
        let used: u32 = count.iter().sum();
        if used == 0 {
            return Err("an empty prefix code".into());
        }
        if used == 1 {
            // One symbol, coded in no bits.
            let symbol = lengths.iter().position(|&l| l > 0).unwrap_or(0) as u32;
            return Ok(Self { table: vec![symbol; 1 << ROOT_BITS] });
        }
        let mut left = 1i64;
        for &c in &count[1..] {
            left = left * 2 - c as i64;
            if left < 0 {
                return Err("an oversubscribed prefix code".into());
            }
        }
        if left != 0 {
            return Err("an incomplete prefix code".into());
        }
        let mut next = [0u32; 16];
        let mut code = 0u32;
        for len in 1..16 {
            code = (code + count[len - 1]) << 1;
            next[len] = code;
        }
        // Each symbol's code, reversed: the stream gives the first bit lowest.
        let codes: Vec<(u32, u32, u32)> = lengths
            .iter()
            .enumerate()
            .filter(|&(_, &l)| l > 0)
            .map(|(symbol, &l)| {
                let l = l as u32;
                let c = next[l as usize];
                next[l as usize] += 1;
                (symbol as u32, l, c.reverse_bits() >> (32 - l))
            })
            .collect();
        let root = 1usize << ROOT_BITS;
        let mut table = vec![0u32; root];
        // Second tables: as many bits as the longest code under each root entry.
        let mut deepest = vec![0u32; root];
        for &(_, l, rev) in &codes {
            if l > ROOT_BITS {
                let slot = &mut deepest[(rev & (root as u32 - 1)) as usize];
                *slot = (*slot).max(l - ROOT_BITS);
            }
        }
        for (low, &bits) in deepest.iter().enumerate() {
            if bits > 0 {
                table[low] = LINK | bits << 16 | table.len() as u32;
                table.resize(table.len() + (1 << bits), 0);
            }
        }
        for &(symbol, l, rev) in &codes {
            if l <= ROOT_BITS {
                for k in (rev as usize..root).step_by(1 << l) {
                    table[k] = symbol | l << 16;
                }
            } else {
                let link = table[(rev & (root as u32 - 1)) as usize];
                let (offset, bits) = ((link & 0xffff) as usize, (link >> 16) & 0xff);
                let sub = (rev >> ROOT_BITS) as usize;
                let extra = l - ROOT_BITS;
                for k in (sub..1 << bits).step_by(1 << extra) {
                    table[offset + k] = symbol | extra << 16;
                }
            }
        }
        Ok(Self { table })
    }

    #[inline]
    fn read(&self, br: &mut BitReader) -> u32 {
        let bits = br.peek(15);
        let entry = self.table[(bits & 0xff) as usize];
        if entry & LINK == 0 {
            br.skip(entry >> 16);
            return entry & 0xffff;
        }
        let sub_bits = (entry >> 16) & 0xff;
        let offset = (entry & 0xffff) as usize;
        let entry = self.table[offset + ((bits >> ROOT_BITS) & ((1 << sub_bits) - 1)) as usize];
        br.skip(ROOT_BITS + (entry >> 16));
        entry & 0xffff
    }
}

fn read_code(br: &mut BitReader, alphabet: usize) -> Res<Code> {
    let mut lengths = vec![0u8; alphabet];
    if br.read(1) == 1 {
        // A simple code: one or two symbols.
        let two = br.read(1) == 1;
        let wide = br.read(1) == 1;
        let first = br.read(if wide { 8 } else { 1 }) as usize;
        let second = if two { Some(br.read(8) as usize) } else { None };
        for symbol in [Some(first), second].into_iter().flatten() {
            *lengths.get_mut(symbol).ok_or("a prefix code symbol out of range")? = 1;
        }
        return Code::new(&lengths);
    }
    let count = 4 + br.read(4) as usize;
    let mut length_lengths = [0u8; 19];
    for &s in &LENGTH_ORDER[..count] {
        length_lengths[s] = br.read(3) as u8;
    }
    let length_code = Code::new(&length_lengths)?;
    let mut max_symbol = if br.read(1) == 1 {
        let bits = 2 + 2 * br.read(3);
        let max = 2 + br.read(bits) as usize;
        if max > alphabet {
            return Err("a prefix code longer than its alphabet".into());
        }
        max
    } else {
        alphabet
    };
    let (mut symbol, mut previous) = (0, 8u8);
    while symbol < alphabet {
        if max_symbol == 0 {
            break;
        }
        max_symbol -= 1;
        let len = length_code.read(br);
        if len < 16 {
            lengths[symbol] = len as u8;
            if len != 0 {
                previous = len as u8;
            }
            symbol += 1;
            continue;
        }
        let (repeat, value) = match len {
            16 => (3 + br.read(2) as usize, previous),
            17 => (3 + br.read(3) as usize, 0),
            _ => (11 + br.read(7) as usize, 0),
        };
        if symbol + repeat > alphabet {
            return Err("code lengths past the alphabet".into());
        }
        lengths[symbol..symbol + repeat].fill(value);
        symbol += repeat;
    }
    if br.past_end() {
        return Err("the lossless bitstream ends early".into());
    }
    Code::new(&lengths)
}

/// The five codes of a prefix code group: green, lengths and cache
/// indices; red; blue; alpha; distances.
struct Group([Code; 5]);

fn read_group(br: &mut BitReader, cache_size: usize) -> Res<Group> {
    Ok(Group([
        read_code(br, 256 + 24 + cache_size)?,
        read_code(br, 256)?,
        read_code(br, 256)?,
        read_code(br, 256)?,
        read_code(br, 40)?,
    ]))
}

/// A length or distance from its prefix symbol and extra bits.
#[inline]
fn prefix_value(br: &mut BitReader, symbol: u32) -> usize {
    if symbol < 4 {
        return symbol as usize + 1;
    }
    let extra = (symbol - 2) >> 1;
    let offset = (2 + (symbol & 1)) << extra;
    (offset + br.read(extra)) as usize + 1
}

enum Transform {
    Predictor { bits: u32, data: Vec<u32>, width: usize },
    Color { bits: u32, data: Vec<u32>, width: usize },
    SubtractGreen,
    ColorIndexing { table: Vec<u32>, width_bits: u32, width: usize },
}

/// The transforms, then the main image with them undone.
fn image_stream(br: &mut BitReader, width: usize, height: usize) -> Res<Vec<u32>> {
    let mut transforms = Vec::new();
    let mut seen = [false; 4];
    let mut xsize = width;
    while br.read(1) == 1 {
        let kind = br.read(2) as usize;
        if std::mem::replace(&mut seen[kind], true) {
            return Err("a transform used twice".into());
        }
        match kind {
            0 | 1 => {
                let bits = br.read(3) + 2;
                let (bw, bh) = (xsize.div_ceil(1 << bits), height.div_ceil(1 << bits));
                let data = entropy_image(br, bw, bh, false)?;
                transforms.push(if kind == 0 {
                    Transform::Predictor { bits, data, width: xsize }
                } else {
                    Transform::Color { bits, data, width: xsize }
                });
            }
            2 => transforms.push(Transform::SubtractGreen),
            _ => {
                let size = br.read(8) as usize + 1;
                let mut table = entropy_image(br, size, 1, false)?;
                for i in 1..table.len() {
                    table[i] = add_pixels(table[i], table[i - 1]);
                }
                let width_bits = match size {
                    ..=2 => 3,
                    3..=4 => 2,
                    5..=16 => 1,
                    _ => 0,
                };
                transforms.push(Transform::ColorIndexing { table, width_bits, width: xsize });
                xsize = xsize.div_ceil(1 << width_bits);
            }
        }
    }
    let mut pixels = entropy_image(br, xsize, height, true)?;
    for transform in transforms.iter().rev() {
        match transform {
            Transform::Predictor { bits, data, width } => predict(&mut pixels, *width, height, *bits, data),
            Transform::Color { bits, data, width } => color(&mut pixels, *width, *bits, data),
            Transform::SubtractGreen => {
                for p in &mut pixels {
                    let g = (*p >> 8) & 0xff;
                    *p = (*p & 0xff00_ff00) | ((*p >> 16).wrapping_add(g) & 0xff) << 16 | ((*p).wrapping_add(g) & 0xff);
                }
            }
            Transform::ColorIndexing { table, width_bits, width } => {
                pixels = unpack(&pixels, *width, height, *width_bits, table);
            }
        }
    }
    Ok(pixels)
}

/// An entropy-coded image: the main one may have meta prefix codes.
fn entropy_image(br: &mut BitReader, width: usize, height: usize, main: bool) -> Res<Vec<u32>> {
    let cache_bits = if br.read(1) == 1 {
        let bits = br.read(4);
        if !(1..=11).contains(&bits) {
            return Err("a color cache of a size the format doesn't have".into());
        }
        bits
    } else {
        0
    };
    let cache_size = if cache_bits > 0 { 1usize << cache_bits } else { 0 };
    // The meta prefix image: which group codes each block.
    let mut meta = None;
    let mut groups_count = 1;
    if main && br.read(1) == 1 {
        let bits = br.read(3) + 2;
        let mw = width.div_ceil(1 << bits);
        let image = entropy_image(br, mw, height.div_ceil(1 << bits), false)?;
        let indices: Vec<u32> = image.iter().map(|p| (p >> 8) & 0xffff).collect();
        groups_count = indices.iter().max().map_or(1, |&m| m as usize + 1);
        meta = Some((bits, mw, indices));
    }
    // Groups no block uses are read and dropped.
    let mut slot = vec![u32::MAX; groups_count];
    match &meta {
        Some((_, _, indices)) => {
            for &i in indices {
                slot[i as usize] = 0;
            }
        }
        None => slot[0] = 0,
    }
    let mut groups = Vec::new();
    for s in &mut slot {
        let group = read_group(br, cache_size)?;
        if *s == 0 {
            *s = groups.len() as u32;
            groups.push(group);
        }
    }
    let lookup = |x: usize, y: usize| -> &Group {
        match &meta {
            Some((bits, mw, indices)) => &groups[slot[indices[(y >> bits) * mw + (x >> bits)] as usize] as usize],
            None => &groups[0],
        }
    };

    let total = width * height;
    let mut out: Vec<u32> = Vec::with_capacity(total.min(1 << 24));
    let mut cache = vec![0u32; cache_size];
    let cache_shift = 32 - cache_bits;
    let mut cached = 0;
    let (mut x, mut y) = (0usize, 0usize);
    while out.len() < total {
        let group = lookup(x, y);
        let [green, red, blue, alpha, distance] = &group.0;
        let g = green.read(br);
        let advance = if g < 256 {
            let r = red.read(br);
            let b = blue.read(br);
            let a = alpha.read(br);
            out.push(a << 24 | r << 16 | g << 8 | b);
            1
        } else if g < 280 {
            let length = prefix_value(br, g - 256);
            let symbol = distance.read(br);
            let code = prefix_value(br, symbol);
            let back = if code > 120 {
                code - 120
            } else {
                let (dx, dy) = NEIGHBOURS[code - 1];
                (dx as isize + dy as isize * width as isize).max(1) as usize
            };
            if back > out.len() || out.len() + length > total {
                return Err("a backward reference out of the image".into());
            }
            let from = out.len() - back;
            if back >= length {
                out.extend_from_within(from..from + length);
            } else {
                for k in 0..length {
                    out.push(out[from + k]);
                }
            }
            length
        } else {
            let index = (g - 280) as usize;
            let p = *cache.get(index).ok_or("a color cache index out of range")?;
            out.push(p);
            1
        };
        if cache_size > 0 {
            for &p in &out[cached..] {
                cache[(0x1e35_a7bd_u32.wrapping_mul(p) >> cache_shift) as usize] = p;
            }
            cached = out.len();
        }
        x += advance;
        if x >= width {
            y += x / width;
            x %= width;
            if br.past_end() {
                return Err("the lossless bitstream ends early".into());
            }
        }
    }
    if br.past_end() {
        return Err("the lossless bitstream ends early".into());
    }
    Ok(out)
}

#[inline]
fn add_pixels(a: u32, b: u32) -> u32 {
    let ag = (a & 0xff00_ff00).wrapping_add(b & 0xff00_ff00) & 0xff00_ff00;
    let rb = (a & 0x00ff_00ff).wrapping_add(b & 0x00ff_00ff) & 0x00ff_00ff;
    ag | rb
}

#[inline]
fn average(a: u32, b: u32) -> u32 {
    (((a ^ b) & 0xfefe_fefe) >> 1) + (a & b)
}

#[inline]
fn channel(p: u32, shift: u32) -> i32 {
    (p >> shift & 0xff) as i32
}

#[inline]
fn select(l: u32, t: u32, tl: u32) -> u32 {
    let mut to_l = 0;
    let mut to_t = 0;
    for shift in [0, 8, 16, 24] {
        let estimate = channel(l, shift) + channel(t, shift) - channel(tl, shift);
        to_l += (estimate - channel(l, shift)).abs();
        to_t += (estimate - channel(t, shift)).abs();
    }
    if to_l < to_t { l } else { t }
}

#[inline]
fn clamp_add_subtract_full(a: u32, b: u32, c: u32) -> u32 {
    let mut out = 0;
    for shift in [0, 8, 16, 24] {
        let v = (channel(a, shift) + channel(b, shift) - channel(c, shift)).clamp(0, 255) as u32;
        out |= v << shift;
    }
    out
}

#[inline]
fn clamp_add_subtract_half(a: u32, b: u32) -> u32 {
    let mut out = 0;
    for shift in [0, 8, 16, 24] {
        let (a, b) = (channel(a, shift), channel(b, shift));
        out |= ((a + (a - b) / 2).clamp(0, 255) as u32) << shift;
    }
    out
}

/// Undoes the predictor transform in place.
fn predict(px: &mut [u32], width: usize, height: usize, bits: u32, modes: &[u32]) {
    let bw = width.div_ceil(1 << bits);
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            let guess = match (x, y) {
                (0, 0) => 0xff00_0000,
                (_, 0) => px[i - 1],
                (0, _) => px[i - width],
                _ => {
                    let (l, t, tl, tr) = (px[i - 1], px[i - width], px[i - width - 1], px[i - width + 1]);
                    match (modes[(y >> bits) * bw + (x >> bits)] >> 8) & 0xf {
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
                        13 => clamp_add_subtract_half(average(l, t), tl),
                        _ => 0xff00_0000,
                    }
                }
            };
            px[i] = add_pixels(px[i], guess);
        }
    }
}

#[inline]
fn color_delta(t: u32, c: u32) -> u32 {
    ((t as u8 as i8 as i32 * c as u8 as i8 as i32) >> 5) as u32
}

/// Undoes the color transform in place.
fn color(px: &mut [u32], width: usize, bits: u32, data: &[u32]) {
    let bw = width.div_ceil(1 << bits);
    for (i, p) in px.iter_mut().enumerate() {
        let (x, y) = (i % width, i / width);
        let m = data[(y >> bits) * bw + (x >> bits)];
        let (green_to_red, green_to_blue, red_to_blue) = (m & 0xff, (m >> 8) & 0xff, (m >> 16) & 0xff);
        let green = (*p >> 8) & 0xff;
        let red = ((*p >> 16).wrapping_add(color_delta(green_to_red, green))) & 0xff;
        let blue = (*p).wrapping_add(color_delta(green_to_blue, green)).wrapping_add(color_delta(red_to_blue, red)) & 0xff;
        *p = (*p & 0xff00_ff00) | red << 16 | blue;
    }
}

/// Undoes color indexing: palette indices, several to a pixel, to colors.
fn unpack(packed: &[u32], width: usize, height: usize, width_bits: u32, table: &[u32]) -> Vec<u32> {
    let pw = width.div_ceil(1 << width_bits);
    let per = 1usize << width_bits;
    let bits = 8 >> width_bits;
    let mask = (1u32 << bits) - 1;
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        let row = &packed[y * pw..(y + 1) * pw];
        for x in 0..width {
            let g = (row[x >> width_bits] >> 8) & 0xff;
            let index = (g >> ((x & (per - 1)) as u32 * bits)) & mask;
            out.push(table.get(index as usize).copied().unwrap_or(0));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A test pattern of flat areas, gradients, noise and a few colours.
    fn pattern(w: usize, h: usize, seed: u32, alpha: bool) -> Vec<u8> {
        let mut state = seed | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut px = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                let n = next();
                let (b, g, r) = match (x * 3 / w.max(1), y * 2 / h.max(1)) {
                    (0, 0) => (40, 200, 30),
                    (1, 0) => ((x * 255 / w) as u32, (y * 255 / h) as u32, 99),
                    (2, 0) => (n & 255, n >> 8 & 255, n >> 16 & 255),
                    (0, _) => [(0, 0, 0), (255, 255, 255), (10, 128, 250)][(x / 3 + y / 2) % 3],
                    (1, _) => ((x ^ y) as u32 & 255, 77, 255 - (y as u32 & 255)),
                    _ => (128 + (n & 7), 128 + (n >> 3 & 7), 128),
                };
                let a = if alpha { if (x + y) % 7 == 0 { 0 } else { (x * 255 / w.max(1)) as u32 } } else { 255 };
                px.extend_from_slice(&[b as u8, g as u8, r as u8, a as u8]);
            }
        }
        px
    }

    fn argb_of(bgra: &[u8]) -> Vec<u32> {
        bgra.as_chunks::<4>().0.iter().map(|p| u32::from_be_bytes([p[3], p[2], p[1], p[0]])).collect()
    }

    #[test]
    fn decodes_the_encoder_exactly() {
        for &(w, h) in &[(1, 1), (2, 3), (17, 5), (64, 64), (100, 37), (257, 130)] {
            for alpha in [false, true] {
                let px = pattern(w, h, (w * 31 + h) as u32, alpha);
                let file = crate::webp::lossless(w as u32, h as u32, &px).unwrap();
                let (dw, dh, argb) = decode(&file[20..]).unwrap();
                assert_eq!((dw, dh), (w, h));
                assert_eq!(argb, argb_of(&px), "{w}x{h} alpha {alpha}");
            }
        }
    }

    #[test]
    fn decodes_colour_tables_exactly() {
        for colours in [1usize, 2, 3, 4, 5, 16, 17, 200, 256] {
            for &(w, h) in &[(1, 1), (7, 3), (33, 20)] {
                let px: Vec<u8> = (0..w * h)
                    .flat_map(|i| {
                        let c = ((i * 7 + i / 5) % colours) as u8;
                        [c, c.wrapping_mul(3), 255 - c, if c.is_multiple_of(3) { 0 } else { 255 }]
                    })
                    .collect();
                let want = argb_of(&px);
                let table = super::super::colours(&want).unwrap();
                let (_, _, argb) = decode(&super::super::indexed(&want, w, h, &table)).unwrap();
                assert_eq!(argb, want, "{colours} colours, {w}x{h}");
            }
        }
    }

    #[test]
    fn prefix_codes_decode_their_symbols() {
        // Lengths 2, 1, 3, 3 and a long code past the first table.
        let lengths = [2u8, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15];
        let code = Code::new(&lengths).unwrap();
        let mut next = [0u32; 16];
        let mut count = [0u32; 16];
        for &l in &lengths {
            count[l as usize] += 1;
        }
        let mut c = 0;
        for len in 1..16 {
            c = (c + count[len - 1]) << 1;
            next[len] = c;
        }
        for (symbol, &l) in lengths.iter().enumerate() {
            let bits = next[l as usize].reverse_bits() >> (32 - l as u32);
            next[l as usize] += 1;
            let data = (bits as u64 | 0xa5 << l).to_le_bytes();
            let mut br = BitReader::new(&data);
            assert_eq!(code.read(&mut br), symbol as u32);
            assert_eq!(br.read(8), 0xa5);
        }
        assert!(Code::new(&[1, 1, 1]).is_err());
        assert!(Code::new(&[2, 2, 2]).is_err());
        assert!(Code::new(&[0, 0]).is_err());
    }

    #[test]
    fn transforms_undo() {
        // Color transform: red gains green times a factor, blue gains both.
        let mut px = vec![0xff10_2030u32, 0x8001_02ff];
        let data = vec![0xff00_0000 | 0x20 << 16 | 0xf0 << 8 | 0x7f];
        let before = px.clone();
        color(&mut px, 2, 2, &data);
        for (p, b) in px.iter().zip(&before) {
            let g = (b >> 8) & 0xff;
            let red = (b >> 16).wrapping_add(color_delta(0x7f, g)) & 0xff;
            let blue = b.wrapping_add(color_delta(0xf0, g)).wrapping_add(color_delta(0x20, red)) & 0xff;
            assert_eq!(*p, (b & 0xff00_ff00) | red << 16 | blue);
        }
        // Two bits a pixel: four indices in each green byte.
        let table = [0xff00_0000, 0xffff_0000, 0xff00_ff00, 0xff00_00ff];
        let packed = [0b11_10_01_00 << 8, 0b01 << 8];
        assert_eq!(unpack(&packed, 5, 1, 2, &table), [table[0], table[1], table[2], table[3], table[1]]);
        // Out of the table: transparent black.
        assert_eq!(unpack(&[9 << 8], 1, 1, 0, &table), [0]);
    }

    #[test]
    fn broken_streams_fail_without_panicking() {
        let px = pattern(40, 30, 9, true);
        let file = crate::webp::lossless(40, 30, &px).unwrap();
        let body = &file[20..];
        for cut in 0..body.len() {
            let _ = decode(&body[..cut]);
        }
        let mut state = 0x1234_5678u32;
        for round in 0..2000 {
            let mut data = body.to_vec();
            for _ in 0..1 + round % 8 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let at = (state >> 8) as usize % data.len();
                data[at] ^= (state >> 24) as u8 | 1;
            }
            let _ = decode(&data);
        }
        for len in 0..64 {
            let data: Vec<u8> = (0..len).map(|i| (i * 37 + len) as u8).collect();
            let _ = decode(&data);
            let _ = decode_stream(&data, 7, 3);
        }
    }
}
