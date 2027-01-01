//! Blu-ray presentation graphics (PGS): segments of palettes, run-length
//! coded objects and compositions that place them, a display set ended by
//! an end segment. Matroska and MPEG-TS carry the segments bare; `.sup`
//! files put a `PG` header with times before each.

use std::collections::HashMap;

use super::{bgra, invalid, SubtitleImage, SubtitlePiece};
use crate::error::Result;
use crate::image::Picture;

const PALETTE: u8 = 0x14;
const OBJECT: u8 = 0x15;
const COMPOSITION: u8 = 0x16;
const WINDOWS: u8 = 0x17;
const END: u8 = 0x80;

/// One object placed by a composition.
struct Placed {
    object: u16,
    x: u32,
    y: u32,
    /// Part of the object shown: x, y, width, height.
    crop: Option<(u32, u32, u32, u32)>,
}

struct Composition {
    width: u32,
    height: u32,
    palette: u8,
    placed: Vec<Placed>,
    start: i64,
}

/// An object as its fragments came: size and run-length data.
#[derive(Default)]
struct Object {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

#[derive(Default)]
pub(super) struct Pgs {
    /// YCbCrA entries by palette.
    palettes: HashMap<u8, [[u8; 4]; 256]>,
    objects: HashMap<u16, Object>,
    composition: Option<Composition>,
}

impl Pgs {
    pub fn decode(&mut self, mut data: &[u8], pts: i64) -> Result<Option<SubtitleImage>> {
        let mut image = None;
        while !data.is_empty() {
            if data.starts_with(b"PG") {
                data = data.get(10..).ok_or_else(|| invalid("PGS header"))?;
                continue;
            }
            let [kind, a, b, ..] = *data else { return Err(invalid("PGS segment")) };
            let length = u16::from_be_bytes([a, b]) as usize;
            let body = data.get(3..3 + length).ok_or_else(|| invalid("PGS segment length"))?;
            data = &data[3 + length..];
            match kind {
                PALETTE => self.palette(body),
                OBJECT => self.object(body),
                COMPOSITION => self.composition(body, pts)?,
                WINDOWS => {}
                END => {
                    if let Some(composition) = self.composition.take() {
                        image = Some(self.draw(composition));
                    }
                }
                _ => {}
            }
        }
        Ok(image)
    }

    fn composition(&mut self, b: &[u8], pts: i64) -> Result<()> {
        if b.len() < 11 {
            return Err(invalid("PGS composition"));
        }
        let be = |at: usize| u16::from_be_bytes([b[at], b[at + 1]]) as u32;
        // An epoch starts over: what came before is gone.
        if b[7] & 0x80 != 0 {
            self.palettes.clear();
            self.objects.clear();
        }
        let mut placed = Vec::new();
        let mut at = 11;
        for _ in 0..b[10] {
            let Some(o) = b.get(at..at + 8) else { break };
            let cropped = o[3] & 0x80 != 0;
            let mut object = Placed {
                object: u16::from_be_bytes([o[0], o[1]]),
                x: u16::from_be_bytes([o[4], o[5]]) as u32,
                y: u16::from_be_bytes([o[6], o[7]]) as u32,
                crop: None,
            };
            at += 8;
            if cropped {
                let Some(c) = b.get(at..at + 8) else { break };
                let v = |i: usize| u16::from_be_bytes([c[i], c[i + 1]]) as u32;
                object.crop = Some((v(0), v(2), v(4), v(6)));
                at += 8;
            }
            placed.push(object);
        }
        self.composition = Some(Composition { width: be(0), height: be(2), palette: b[9], placed, start: pts });
        Ok(())
    }

    fn palette(&mut self, b: &[u8]) {
        let Some(&id) = b.first() else { return };
        let palette = self.palettes.entry(id).or_insert([[16, 128, 128, 0]; 256]);
        for e in b.get(2..).unwrap_or_default().as_chunks::<5>().0 {
            // Entry, Y, Cr, Cb, alpha.
            palette[e[0] as usize] = [e[1], e[3], e[2], e[4]];
        }
    }

    fn object(&mut self, b: &[u8]) {
        if b.len() < 4 {
            return;
        }
        let id = u16::from_be_bytes([b[0], b[1]]);
        if b[3] & 0x80 != 0 {
            // The first fragment: 3 bytes of length, then the size.
            let Some(h) = b.get(4..11) else { return };
            let object = Object {
                width: u16::from_be_bytes([h[3], h[4]]) as u32,
                height: u16::from_be_bytes([h[5], h[6]]) as u32,
                data: b[11..].to_vec(),
            };
            self.objects.insert(id, object);
        } else if let Some(object) = self.objects.get_mut(&id) {
            object.data.extend_from_slice(&b[4..]);
        }
    }

    fn draw(&self, composition: Composition) -> SubtitleImage {
        // HD discs use BT.709, DVD-sized ones BT.601.
        let bt709 = composition.height > 576;
        let palette = self.palettes.get(&composition.palette);
        let colours: Vec<[u8; 4]> = match palette {
            Some(p) => p.iter().map(|e| if e[3] == 0 { [0; 4] } else { bgra(e[0], e[1], e[2], e[3], bt709) }).collect(),
            None => vec![[0; 4]; 256],
        };
        let mut pieces = Vec::new();
        for placed in &composition.placed {
            let Some(object) = self.objects.get(&placed.object) else { continue };
            let indices = run_lengths(&object.data, object.width, object.height);
            let (cx, cy, cw, ch) = placed.crop.unwrap_or((0, 0, object.width, object.height));
            let (cx, cy) = (cx.min(object.width), cy.min(object.height));
            let (cw, ch) = (cw.min(object.width - cx), ch.min(object.height - cy));
            if cw == 0 || ch == 0 {
                continue;
            }
            let mut pixels = Vec::with_capacity(cw as usize * ch as usize * 4);
            for y in cy..cy + ch {
                let row = &indices[(y * object.width + cx) as usize..][..cw as usize];
                pixels.extend(row.iter().flat_map(|&i| colours[i as usize]));
            }
            pieces.push(SubtitlePiece { x: placed.x, y: placed.y, picture: Picture { width: cw, height: ch, pixels } });
        }
        SubtitleImage { start: composition.start, end: None, width: composition.width, height: composition.height, pieces }
    }
}

/// Palette indices of a `width` x `height` object from its run lengths;
/// what the data leaves out stays 0.
fn run_lengths(data: &[u8], width: u32, height: u32) -> Vec<u8> {
    let (width, height) = (width as usize, height as usize);
    let mut out = vec![0u8; width * height];
    let (mut x, mut y, mut at) = (0usize, 0usize, 0usize);
    let mut next = || {
        let v = data.get(at).copied();
        at += 1;
        v
    };
    while y < height {
        let Some(c) = next() else { break };
        let (count, colour) = if c != 0 {
            (1, c)
        } else {
            let Some(f) = next() else { break };
            match f >> 6 {
                _ if f == 0 => {
                    // End of the line.
                    x = 0;
                    y += 1;
                    continue;
                }
                0 => ((f & 0x3f) as usize, 0),
                1 => (((f & 0x3f) as usize) << 8 | next().unwrap_or(0) as usize, 0),
                2 => ((f & 0x3f) as usize, next().unwrap_or(0)),
                _ => {
                    let count = ((f & 0x3f) as usize) << 8 | next().unwrap_or(0) as usize;
                    (count, next().unwrap_or(0))
                }
            }
        };
        let end = (x + count).min(width);
        out[y * width + x..y * width + end].fill(colour);
        x = end;
    }
    out
}

/// Run lengths of `indices`, rows of `width`, as PGS codes them.
#[cfg(test)]
pub(super) fn encode_run_lengths(indices: &[u8], width: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for row in indices.chunks_exact(width) {
        let mut x = 0;
        while x < row.len() {
            let colour = row[x];
            let count = row[x..].iter().take_while(|&&c| c == colour).count().min(0x3fff);
            match (colour, count) {
                (c, 1) if c != 0 => out.push(c),
                (c, 2) if c != 0 => out.extend([c, c]),
                (0, n) if n < 64 => out.extend([0, n as u8]),
                (0, n) => out.extend([0, 0x40 | (n >> 8) as u8, n as u8]),
                (c, n) if n < 64 => out.extend([0, 0x80 | n as u8, c]),
                (c, n) => out.extend([0, 0xc0 | (n >> 8) as u8, n as u8, c]),
            }
            x += count;
        }
        out.extend([0, 0]);
    }
    out
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A display set showing `indices` (`width` wide) at (x, y) on a
    /// 1920x1080 video, palette entry 1 opaque white, 2 half red.
    pub fn display_set(indices: &[u8], width: u16, x: u16, y: u16) -> Vec<u8> {
        let height = (indices.len() / width as usize) as u16;
        let mut out = Vec::new();
        let mut segment = |kind: u8, body: &[u8]| {
            out.push(kind);
            out.extend((body.len() as u16).to_be_bytes());
            out.extend_from_slice(body);
        };
        let mut pcs = vec![0x07, 0x80, 0x04, 0x38, 0x10, 0, 1, 0x80, 0, 0, 1];
        pcs.extend([0, 7, 0, 0]);
        pcs.extend(x.to_be_bytes());
        pcs.extend(y.to_be_bytes());
        segment(COMPOSITION, &pcs);
        segment(PALETTE, &[0, 0, 1, 235, 128, 128, 255, 2, 63, 240, 102, 128, 3, 16, 128, 128, 255]);
        let rle = encode_run_lengths(indices, width as usize);
        // Split over two fragments.
        let half = rle.len() / 2;
        let mut first = vec![0, 7, 0, 0x80];
        first.extend(&((rle.len() + 4) as u32).to_be_bytes()[1..]);
        first.extend(width.to_be_bytes());
        first.extend(height.to_be_bytes());
        first.extend(&rle[..half]);
        segment(OBJECT, &first);
        let mut second = vec![0, 7, 0, 0x40];
        second.extend(&rle[half..]);
        segment(OBJECT, &second);
        segment(END, &[]);
        out
    }

    #[test]
    fn run_lengths_round_trip() {
        let mut indices = vec![0u8; 300 * 3];
        indices[5..9].fill(1);
        indices[9] = 2;
        indices[300..600].fill(3);
        indices[650..651].fill(4);
        let back = run_lengths(&encode_run_lengths(&indices, 300), 300, 3);
        assert_eq!(back, indices);
    }

    #[test]
    fn shows_a_display_set() {
        let mut indices = vec![0u8; 8 * 4];
        indices[8..16].fill(1);
        indices[20] = 2;
        let data = display_set(&indices, 8, 100, 900);
        let mut pgs = Pgs::default();
        let image = pgs.decode(&data, 5_000).unwrap().unwrap();
        assert_eq!((image.start, image.width, image.height), (5_000, 1920, 1080));
        let piece = &image.pieces[0];
        assert_eq!((piece.x, piece.y, piece.picture.width, piece.picture.height), (100, 900, 8, 4));
        let px = |x: usize, y: usize| &piece.picture.pixels[(y * 8 + x) * 4..][..4];
        assert_eq!(px(0, 0), [0, 0, 0, 0]);
        assert_eq!(px(3, 1), [255, 255, 255, 255]);
        let red = px(4, 2);
        assert!(red[2] > 250 && red[1] < 5 && red[3] == 128, "{red:?}");
        // Segments one packet each, as MPEG-TS carries them.
        let mut pgs = Pgs::default();
        let mut at = 0;
        let mut last = None;
        while at < data.len() {
            let length = u16::from_be_bytes([data[at + 1], data[at + 2]]) as usize;
            last = pgs.decode(&data[at..at + 3 + length], 7).unwrap();
            at += 3 + length;
        }
        assert_eq!(last.unwrap().pieces, image.pieces);
        // A composition of nothing clears.
        let clear = [COMPOSITION, 0, 11, 0x07, 0x80, 0x04, 0x38, 0x10, 0, 2, 0, 0, 0, 0, END, 0, 0];
        assert!(pgs.decode(&clear, 9).unwrap().unwrap().pieces.is_empty());
    }
}
