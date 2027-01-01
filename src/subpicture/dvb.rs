//! DVB subtitles (ETSI EN 300 743): a page of regions, each a pixel buffer
//! of 2, 4 or 8-bit codes with its colour table, objects of run-length
//! coded lines drawn into them, and a display set ended by its own segment.
//! The track's config holds the composition and ancillary page ids.

use std::collections::HashMap;

use super::{bgra, SubtitleImage, SubtitlePiece};
use crate::error::Result;
use crate::image::Picture;

const PAGE: u8 = 0x10;
const REGION: u8 = 0x11;
const CLUT: u8 = 0x12;
const OBJECT: u8 = 0x13;
const DISPLAY: u8 = 0x14;
const END: u8 = 0x80;

/// Colours for 2, 4 and 8-bit codes, BGRA.
#[derive(Clone)]
struct Clut {
    two: [[u8; 4]; 4],
    four: [[u8; 4]; 16],
    eight: [[u8; 4]; 256],
}

impl Default for Clut {
    /// The tables a stream starts from.
    fn default() -> Self {
        let rgba = |r: u32, g: u32, b: u32, a: u32| [b as u8, g as u8, r as u8, a as u8];
        let bit = |i: usize, n: u32| (i >> n & 1) as u32;
        let two = [[0; 4], rgba(255, 255, 255, 255), rgba(0, 0, 0, 255), rgba(127, 127, 127, 255)];
        let four = std::array::from_fn(|i| {
            let level = if i & 8 == 0 { 255 } else { 127 };
            if i == 0 { [0; 4] } else { rgba(level * bit(i, 0), level * bit(i, 1), level * bit(i, 2), 255) }
        });
        let eight = std::array::from_fn(|i| {
            // Low bits 0..2 give a third or a sixth, bits 4..6 two thirds or a third.
            let mix = |low: u32, high: u32, (small, large): (u32, u32)| small * low + large * high;
            let rgb = |levels: (u32, u32)| (mix(bit(i, 0), bit(i, 4), levels), mix(bit(i, 1), bit(i, 5), levels), mix(bit(i, 2), bit(i, 6), levels));
            match i & 0x88 {
                _ if i == 0 => [0; 4],
                0 if i & 0x70 == 0 => rgba(255 * bit(i, 0), 255 * bit(i, 1), 255 * bit(i, 2), 64),
                0 => {
                    let (r, g, b) = rgb((85, 170));
                    rgba(r, g, b, 255)
                }
                0x08 => {
                    let (r, g, b) = rgb((85, 170));
                    rgba(r, g, b, 128)
                }
                0x80 => {
                    let (r, g, b) = rgb((43, 85));
                    rgba(127 + r, 127 + g, 127 + b, 255)
                }
                _ => {
                    let (r, g, b) = rgb((43, 85));
                    rgba(r, g, b, 255)
                }
            }
        });
        Self { two, four, eight }
    }
}

struct Region {
    width: u32,
    height: u32,
    /// Bits a code: 2, 4 or 8.
    depth: u8,
    clut: u8,
    pixels: Vec<u8>,
    /// Objects drawn in it: id and place.
    objects: Vec<(u16, u32, u32)>,
}

/// Seconds the page shows, and its regions with their places.
struct Page {
    timeout: u8,
    regions: Vec<(u8, u32, u32)>,
}

pub(super) struct Dvb {
    /// Composition and ancillary page, none to take any.
    pages: Option<(u16, u16)>,
    /// Display size and where its window starts.
    display: (u32, u32, u32, u32),
    page: Option<Page>,
    regions: HashMap<u8, Region>,
    cluts: HashMap<u8, Clut>,
}

impl Dvb {
    pub fn new(config: &[u8]) -> Self {
        let pages = config.get(..4).map(|c| (u16::from_be_bytes([c[0], c[1]]), u16::from_be_bytes([c[2], c[3]])));
        Self { pages, display: (720, 576, 0, 0), page: None, regions: HashMap::new(), cluts: HashMap::new() }
    }

    pub fn reset(&mut self) {
        let pages = self.pages;
        *self = Self { pages, ..Self::new(&[]) };
    }

    pub fn decode(&mut self, data: &[u8], pts: i64) -> Result<Option<SubtitleImage>> {
        // A PES starts with a data identifier and a stream id.
        let mut data = if data.starts_with(&[0x20, 0x00]) { &data[2..] } else { data };
        let mut composed = false;
        let mut image = None;
        while let [0x0f, kind, p0, p1, l0, l1, ..] = *data {
            let page = u16::from_be_bytes([p0, p1]);
            let length = u16::from_be_bytes([l0, l1]) as usize;
            let Some(body) = data.get(6..6 + length) else { break };
            data = &data[6 + length..];
            if self.pages.is_some_and(|(composition, ancillary)| page != composition && page != ancillary) {
                continue;
            }
            match kind {
                PAGE => composed |= self.page(body),
                REGION => self.region(body),
                CLUT => self.clut(body),
                OBJECT => self.object(body),
                DISPLAY => self.display(body),
                END if composed => {
                    composed = false;
                    image = Some(self.draw(pts));
                }
                _ => {}
            }
        }
        // Streams that leave out the end segment.
        if composed {
            image = Some(self.draw(pts));
        }
        Ok(image)
    }

    fn page(&mut self, b: &[u8]) -> bool {
        let [timeout, flags, ..] = *b else { return false };
        // A mode change starts over.
        if (flags >> 2) & 3 == 2 {
            self.regions.clear();
            self.cluts.clear();
        }
        let regions = b[2..].as_chunks::<6>().0.iter().map(|r| (r[0], u16::from_be_bytes([r[2], r[3]]) as u32, u16::from_be_bytes([r[4], r[5]]) as u32)).collect();
        self.page = Some(Page { timeout, regions });
        true
    }

    fn region(&mut self, b: &[u8]) {
        let Some(h) = b.get(..10) else { return };
        let id = h[0];
        let fill = h[1] & 0x08 != 0;
        let (width, height) = (u16::from_be_bytes([h[2], h[3]]) as u32, u16::from_be_bytes([h[4], h[5]]) as u32);
        let depth = match (h[6] >> 2) & 7 {
            1 => 2,
            2 => 4,
            _ => 8,
        };
        let background = match depth {
            8 => h[8],
            4 => h[9] >> 4,
            _ => (h[9] >> 2) & 3,
        };
        let region = self.regions.entry(id).or_insert_with(|| Region { width: 0, height: 0, depth, clut: 0, pixels: Vec::new(), objects: Vec::new() });
        let new = (region.width, region.height, region.depth) != (width, height, depth);
        if new {
            *region = Region { width, height, depth, clut: h[7], pixels: vec![background; width as usize * height as usize], objects: Vec::new() };
        } else if fill {
            region.pixels.fill(background);
        }
        region.clut = h[7];
        region.objects.clear();
        let mut at = 10;
        while let Some(o) = b.get(at..at + 6) {
            let kind = o[2] >> 6;
            let x = (u16::from_be_bytes([o[2], o[3]]) & 0xfff) as u32;
            let y = (u16::from_be_bytes([o[4], o[5]]) & 0xfff) as u32;
            region.objects.push((u16::from_be_bytes([o[0], o[1]]), x, y));
            // Character objects carry two colours more.
            at += if kind == 1 || kind == 2 { 8 } else { 6 };
        }
    }

    fn clut(&mut self, b: &[u8]) {
        let Some(&id) = b.first() else { return };
        let clut = self.cluts.entry(id).or_default();
        let mut at = 2;
        while let [entry, flags, ..] = *b.get(at..).unwrap_or_default() {
            let (y, cr, cb, t);
            if flags & 1 != 0 {
                let Some(v) = b.get(at + 2..at + 6) else { break };
                (y, cr, cb, t) = (v[0], v[1], v[2], v[3]);
                at += 6;
            } else {
                let Some(v) = b.get(at + 2..at + 4) else { break };
                let bits = u16::from_be_bytes([v[0], v[1]]);
                y = ((bits >> 10) as u8) << 2;
                cr = (((bits >> 6) & 15) as u8) << 4;
                cb = (((bits >> 2) & 15) as u8) << 4;
                t = ((bits & 3) as u8) << 6;
                at += 4;
            }
            // Y of 0 is see-through; T is transparency.
            let colour = if y == 0 { [0; 4] } else { bgra(y, cb, cr, 255 - t, false) };
            let entry = entry as usize;
            if flags & 0x80 != 0 && entry < 4 {
                clut.two[entry] = colour;
            }
            if flags & 0x40 != 0 && entry < 16 {
                clut.four[entry] = colour;
            }
            if flags & 0x20 != 0 {
                clut.eight[entry] = colour;
            }
        }
    }

    fn object(&mut self, b: &[u8]) {
        let Some(h) = b.get(..7) else { return };
        let id = u16::from_be_bytes([h[0], h[1]]);
        // Pixels only, not characters.
        if (h[2] >> 2) & 3 != 0 {
            return;
        }
        let keep_ones = h[2] & 0x02 != 0;
        let top_len = u16::from_be_bytes([h[3], h[4]]) as usize;
        let bottom_len = u16::from_be_bytes([h[5], h[6]]) as usize;
        let Some(top) = b.get(7..7 + top_len) else { return };
        let bottom = if bottom_len == 0 { top } else { b.get(7 + top_len..7 + top_len + bottom_len).unwrap_or_default() };
        for region in self.regions.values_mut() {
            let places: Vec<(u32, u32)> = region.objects.iter().filter(|o| o.0 == id).map(|o| (o.1, o.2)).collect();
            for (x, y) in places {
                draw_field(region, top, x, y, keep_ones);
                draw_field(region, bottom, x, y + 1, keep_ones);
            }
        }
    }

    fn display(&mut self, b: &[u8]) {
        let Some(h) = b.get(..5) else { return };
        let (width, height) = (u16::from_be_bytes([h[1], h[2]]) as u32 + 1, u16::from_be_bytes([h[3], h[4]]) as u32 + 1);
        let (x, y) = match (h[0] & 0x08 != 0, b.get(5..13)) {
            (true, Some(w)) => (u16::from_be_bytes([w[0], w[1]]) as u32, u16::from_be_bytes([w[4], w[5]]) as u32),
            _ => (0, 0),
        };
        self.display = (width, height, x, y);
    }

    fn draw(&self, pts: i64) -> SubtitleImage {
        let (width, height, left, top) = self.display;
        let (timeout, places) = self.page.as_ref().map_or((0, &[][..]), |p| (p.timeout, &p.regions[..]));
        let default = Clut::default();
        let mut pieces = Vec::new();
        for &(id, x, y) in places {
            let Some(region) = self.regions.get(&id) else { continue };
            if region.width == 0 || region.height == 0 {
                continue;
            }
            let clut = self.cluts.get(&region.clut).unwrap_or(&default);
            let pixels = region
                .pixels
                .iter()
                .flat_map(|&code| match region.depth {
                    2 => clut.two[code as usize & 3],
                    4 => clut.four[code as usize & 15],
                    _ => clut.eight[code as usize],
                })
                .collect();
            pieces.push(SubtitlePiece { x: left + x, y: top + y, picture: Picture { width: region.width, height: region.height, pixels } });
        }
        let end = (timeout > 0).then(|| pts + timeout as i64 * 10_000_000);
        SubtitleImage { start: pts, end, width, height, pieces }
    }
}

/// Reads bits, high first.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn read(&mut self, n: usize) -> u32 {
        let mut v = 0;
        for _ in 0..n {
            let bit = self.data.get(self.at / 8).map_or(0, |b| b >> (7 - self.at % 8) & 1);
            v = v << 1 | bit as u32;
            self.at += 1;
        }
        v
    }

    fn align(&mut self) {
        self.at = self.at.next_multiple_of(8);
    }

    fn done(&self) -> bool {
        self.at >= self.data.len() * 8
    }
}

/// Draws one field of an object's lines into `region` from (x, y), every
/// other row.
fn draw_field(region: &mut Region, data: &[u8], x0: u32, y0: u32, keep_ones: bool) {
    let mut maps = ([0u8, 7, 8, 15], [0u8, 0x77, 0x88, 0xff], std::array::from_fn::<u8, 16, _>(|i| i as u8 * 0x11));
    let (mut x, mut y) = (x0, y0);
    let mut bits = Bits { data, at: 0 };
    while !bits.done() {
        let kind = bits.read(8);
        // Runs of (count, code) in the string's own depth.
        let mut runs = Vec::new();
        let depth = match kind {
            0x10 => {
                two_bit(&mut bits, &mut runs);
                2
            }
            0x11 => {
                four_bit(&mut bits, &mut runs);
                4
            }
            0x12 => {
                eight_bit(&mut bits, &mut runs);
                8
            }
            0x20 => {
                let v = bits.read(16);
                maps.0 = std::array::from_fn(|i| (v >> (12 - 4 * i) & 15) as u8);
                continue;
            }
            0x21 => {
                for m in &mut maps.1 {
                    *m = bits.read(8) as u8;
                }
                continue;
            }
            0x22 => {
                for m in &mut maps.2 {
                    *m = bits.read(4) as u8;
                }
                continue;
            }
            0xf0 => {
                x = x0;
                y += 2;
                continue;
            }
            _ => break,
        };
        bits.align();
        for (count, code) in runs {
            let value = match (depth, region.depth) {
                (2, 4) => maps.0[code as usize],
                (2, 8) => maps.1[code as usize],
                (4, 8) => maps.2[code as usize],
                (from, to) if from > to => code >> (from - to),
                _ => code,
            };
            let end = (x + count).min(region.width);
            if y < region.height && x < end && !(keep_ones && code == 1) {
                let row = (y * region.width) as usize;
                region.pixels[row + x as usize..row + end as usize].fill(value);
            }
            x += count;
        }
    }
}

fn two_bit(bits: &mut Bits, runs: &mut Vec<(u32, u8)>) {
    while !bits.done() {
        let code = bits.read(2) as u8;
        if code != 0 {
            runs.push((1, code));
        } else if bits.read(1) == 1 {
            let count = bits.read(3) + 3;
            runs.push((count, bits.read(2) as u8));
        } else if bits.read(1) == 1 {
            runs.push((1, 0));
        } else {
            match bits.read(2) {
                0 => return,
                1 => runs.push((2, 0)),
                2 => {
                    let count = bits.read(4) + 12;
                    runs.push((count, bits.read(2) as u8));
                }
                _ => {
                    let count = bits.read(8) + 29;
                    runs.push((count, bits.read(2) as u8));
                }
            }
        }
    }
}

fn four_bit(bits: &mut Bits, runs: &mut Vec<(u32, u8)>) {
    while !bits.done() {
        let code = bits.read(4) as u8;
        if code != 0 {
            runs.push((1, code));
        } else if bits.read(1) == 0 {
            match bits.read(3) {
                0 => return,
                n => runs.push((n + 2, 0)),
            }
        } else if bits.read(1) == 0 {
            let count = bits.read(2) + 4;
            runs.push((count, bits.read(4) as u8));
        } else {
            match bits.read(2) {
                0 => runs.push((1, 0)),
                1 => runs.push((2, 0)),
                2 => {
                    let count = bits.read(4) + 9;
                    runs.push((count, bits.read(4) as u8));
                }
                _ => {
                    let count = bits.read(8) + 25;
                    runs.push((count, bits.read(4) as u8));
                }
            }
        }
    }
}

fn eight_bit(bits: &mut Bits, runs: &mut Vec<(u32, u8)>) {
    while !bits.done() {
        let code = bits.read(8) as u8;
        if code != 0 {
            runs.push((1, code));
        } else if bits.read(1) == 0 {
            match bits.read(7) {
                0 => return,
                n => runs.push((n, 0)),
            }
        } else {
            let count = bits.read(7);
            runs.push((count, bits.read(8) as u8));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes bits, high first.
    #[derive(Default)]
    struct Out {
        bytes: Vec<u8>,
        bits: usize,
    }

    impl Out {
        fn put(&mut self, v: u32, n: usize) {
            for i in (0..n).rev() {
                if self.bits.is_multiple_of(8) {
                    self.bytes.push(0);
                }
                *self.bytes.last_mut().unwrap() |= ((v >> i & 1) as u8) << (7 - self.bits % 8);
                self.bits += 1;
            }
        }

        fn align(&mut self) {
            self.bits = self.bits.next_multiple_of(8);
        }
    }

    /// One line as a 4-bit code string, with the longest codes for runs.
    fn four_bit_line(values: &[u8], out: &mut Out) {
        out.put(0x11, 8);
        let mut x = 0;
        while x < values.len() {
            let v = values[x];
            let count = values[x..].iter().take_while(|&&c| c == v).count().min(280);
            match count {
                1 if v != 0 => out.put(v as u32, 4),
                1 => {
                    out.put(0, 4);
                    out.put(0b1100, 4);
                }
                2 if v == 0 => {
                    out.put(0, 4);
                    out.put(0b1101, 4);
                }
                3..=8 if v == 0 => {
                    out.put(0, 4);
                    out.put(0, 1);
                    out.put(count as u32 - 2, 3);
                }
                4..=7 => {
                    out.put(0, 4);
                    out.put(0b10, 2);
                    out.put(count as u32 - 4, 2);
                    out.put(v as u32, 4);
                }
                9..=24 => {
                    out.put(0, 4);
                    out.put(0b1110, 4);
                    out.put(count as u32 - 9, 4);
                    out.put(v as u32, 4);
                }
                25.. => {
                    out.put(0, 4);
                    out.put(0b1111, 4);
                    out.put(count as u32 - 25, 8);
                    out.put(v as u32, 4);
                }
                _ => {
                    // 2, 3 or 8 of a colour: one at a time.
                    for _ in 0..count {
                        out.put(v as u32, 4);
                    }
                }
            }
            x += count;
        }
        out.put(0, 8);
        out.align();
        out.put(0xf0, 8);
    }

    #[test]
    fn default_colours() {
        let clut = Clut::default();
        assert_eq!(clut.two[1], [255, 255, 255, 255]);
        assert_eq!(clut.four[1], [0, 0, 255, 255]);
        assert_eq!(clut.four[9], [0, 0, 127, 255]);
        assert_eq!(clut.eight[0], [0; 4]);
        assert_eq!(clut.eight[7], [255, 255, 255, 64]);
        assert_eq!(clut.eight[0x11], [0, 0, 255, 255]);
    }

    #[test]
    fn reads_a_display_set() {
        let (width, height) = (60usize, 4usize);
        let mut values = vec![0u8; width * height];
        values[width + 2..width + 50].fill(3);
        values[2 * width + 7] = 5;
        values[3 * width..3 * width + 5].fill(9);
        let mut top = Out::default();
        let mut bottom = Out::default();
        for y in 0..height {
            four_bit_line(&values[y * width..][..width], if y % 2 == 0 { &mut top } else { &mut bottom });
        }
        let mut pes = vec![0x20, 0x00];
        let mut segment = |kind: u8, body: &[u8]| {
            pes.extend([0x0f, kind, 0, 1]);
            pes.extend((body.len() as u16).to_be_bytes());
            pes.extend_from_slice(body);
        };
        segment(DISPLAY, &[0, 0x07, 0x7f, 0x04, 0x37]);
        // 5 seconds, mode change; region 0 at (300, 900).
        segment(PAGE, &[5, 0x08, 0, 0, 0x01, 0x2c, 0x03, 0x84]);
        let mut region = vec![0, 0x08, 0, width as u8, 0, height as u8, 0x08, 2, 0, 0];
        region.extend([0, 4, 0, 10, 0, 0]);
        segment(REGION, &region);
        // Entry 3 of the 4-bit table white, 5 see-through half red.
        segment(CLUT, &[2, 0, 3, 0x41, 235, 128, 128, 0, 5, 0x41, 81, 240, 90, 128]);
        let mut object = vec![0, 4, 0];
        object.extend((top.bytes.len() as u16).to_be_bytes());
        object.extend((bottom.bytes.len() as u16).to_be_bytes());
        object.extend(&top.bytes);
        object.extend(&bottom.bytes);
        segment(OBJECT, &object);
        segment(END, &[]);
        pes.push(0xff);

        let mut dvb = Dvb::new(&[0, 1, 0, 1]);
        let image = dvb.decode(&pes, 2_000).unwrap().unwrap();
        assert_eq!((image.width, image.height, image.start, image.end), (1920, 1080, 2_000, Some(2_000 + 50_000_000)));
        let piece = &image.pieces[0];
        assert_eq!((piece.x, piece.y, piece.picture.width, piece.picture.height), (300, 900, width as u32, height as u32));
        let px = |x: usize, y: usize| &piece.picture.pixels[(y * width + x) * 4..][..4];
        assert_eq!(px(0, 0), [0, 0, 0, 0]);
        // The object sits 10 across.
        assert_eq!(px(12, 1), [255, 255, 255, 255]);
        assert_eq!(px(11, 1), [0, 0, 0, 0]);
        let red = px(17, 2);
        assert!(red[2] > 250 && red[1] < 5 && red[3] == 127, "{red:?}");
        // Default colour 9 of the 4-bit table for what the stream left alone.
        assert_eq!(px(10, 3), [0, 0, 127, 255]);
        // Another page is not ours.
        let mut other = Dvb::new(&[0, 2, 0, 2]);
        assert!(other.decode(&pes, 0).unwrap().is_none());
    }
}
