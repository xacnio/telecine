//! DVD subpictures (VobSub): two interlaced fields of 2-bit pixels in
//! nibble run lengths, with commands that pick 4 of the 16 colours of the
//! track's palette, their alpha, the area and when it shows and goes. The
//! track's config is the `.idx` text with the palette and the video size.

use super::{invalid, SubtitleImage, SubtitlePiece};
use crate::error::Result;
use crate::image::Picture;

/// 90 kHz ticks of one unit of a command sequence's delay.
const DELAY_TICKS: i64 = 1024;

pub(super) struct VobSub {
    /// BGRA of the 16 palette entries.
    palette: [[u8; 4]; 16],
    width: u32,
    height: u32,
}

impl VobSub {
    pub fn new(config: &[u8]) -> Self {
        // Grey steps where the track gives no palette.
        let mut palette: [[u8; 4]; 16] = std::array::from_fn(|i| {
            let v = (i * 17) as u8;
            [v, v, v, 255]
        });
        let (mut width, mut height) = (720, 576);
        for line in String::from_utf8_lossy(config).lines() {
            let Some((key, value)) = line.split_once(':') else { continue };
            match key.trim() {
                "size" => {
                    if let Some((w, h)) = value.trim().split_once('x')
                        && let (Ok(w), Ok(h)) = (w.trim().parse(), h.trim().parse())
                    {
                        (width, height) = (w, h);
                    }
                }
                "palette" => {
                    for (entry, hex) in palette.iter_mut().zip(value.split(',')) {
                        if let Ok(rgb) = u32::from_str_radix(hex.trim(), 16) {
                            *entry = [rgb as u8, (rgb >> 8) as u8, (rgb >> 16) as u8, 255];
                        }
                    }
                }
                _ => {}
            }
        }
        Self { palette, width, height }
    }

    pub fn reset(&mut self) {}

    pub fn decode(&mut self, data: &[u8], pts: i64) -> Result<Option<SubtitleImage>> {
        let be = |at: usize| data.get(at..at + 2).map(|b| u16::from_be_bytes([b[0], b[1]]) as usize);
        let (Some(size), Some(control)) = (be(0), be(2)) else { return Err(invalid("VobSub packet")) };
        let data = data.get(..size.max(4)).unwrap_or(data);
        let be = |at: usize| data.get(at..at + 2).map(|b| u16::from_be_bytes([b[0], b[1]]) as usize);
        let (mut start, mut end) = (None, None);
        let (mut colours, mut alphas) = ([0u8; 4], [0u8; 4]);
        let mut area = None;
        let mut fields = None;
        let mut at = control;
        // Command sequences: a delay, where the next one is, commands.
        for _ in 0..64 {
            let (Some(delay), Some(next)) = (be(at), be(at + 2)) else { break };
            let time = delay as i64 * DELAY_TICKS;
            let mut c = at + 4;
            while let Some(&command) = data.get(c) {
                c += 1;
                match command {
                    0x00 | 0x01 => start = Some(time),
                    // The largest delay stands for none.
                    0x02 => end = (delay < 0xffff).then_some(time),
                    0x03 | 0x04 => {
                        let Some(b) = data.get(c..c + 2) else { break };
                        // A nibble for each pixel value, 3 first; kept by value.
                        let values = [b[1] & 15, b[1] >> 4, b[0] & 15, b[0] >> 4];
                        if command == 0x03 { colours = values } else { alphas = values }
                        c += 2;
                    }
                    0x05 => {
                        let Some(b) = data.get(c..c + 6) else { break };
                        let x1 = (b[0] as u32) << 4 | (b[1] >> 4) as u32;
                        let x2 = ((b[1] & 15) as u32) << 8 | b[2] as u32;
                        let y1 = (b[3] as u32) << 4 | (b[4] >> 4) as u32;
                        let y2 = ((b[4] & 15) as u32) << 8 | b[5] as u32;
                        area = Some((x1, y1, x2, y2));
                        c += 6;
                    }
                    0x06 => {
                        let (Some(top), Some(bottom)) = (be(c), be(c + 2)) else { break };
                        fields = Some((top, bottom));
                        c += 4;
                    }
                    // Colour changes by line: skipped by their length.
                    0x07 => c += be(c).unwrap_or(data.len()),
                    _ => break,
                }
            }
            if next == at {
                break;
            }
            at = next;
        }
        let to_hns = |ticks: i64| ticks * 10_000_000 / 90_000;
        let start = pts + to_hns(start.unwrap_or(0));
        let end = end.map(|e| pts + to_hns(e));
        let mut image = SubtitleImage { start, end, width: self.width, height: self.height, pieces: Vec::new() };
        let (Some((x1, y1, x2, y2)), Some((top, bottom))) = (area, fields) else { return Ok(Some(image)) };
        if x2 < x1 || y2 < y1 {
            return Ok(Some(image));
        }
        let (width, height) = (x2 - x1 + 1, y2 - y1 + 1);
        let lut: [[u8; 4]; 4] = std::array::from_fn(|v| {
            let [b, g, r, _] = self.palette[colours[v] as usize];
            [b, g, r, alphas[v] * 17]
        });
        let mut pixels = vec![0u8; width as usize * height as usize * 4];
        let mut readers = [Nibbles::new(data, top), Nibbles::new(data, bottom)];
        for (y, row) in pixels.chunks_exact_mut(width as usize * 4).enumerate() {
            let reader = &mut readers[y & 1];
            let mut x = 0;
            while x < width as usize {
                let mut v = reader.next();
                for limit in [0x4, 0x10, 0x40] {
                    if v >= limit {
                        break;
                    }
                    v = v << 4 | reader.next();
                }
                let (count, value) = ((v >> 2) as usize, (v & 3) as usize);
                // A count of 0 fills the line.
                let end = if count == 0 { width as usize } else { (x + count).min(width as usize) };
                for px in row[x * 4..end * 4].as_chunks_mut::<4>().0 {
                    *px = lut[value];
                }
                x = end;
                if reader.done() {
                    break;
                }
            }
            reader.align();
        }
        image.pieces.push(SubtitlePiece { x: x1, y: y1, picture: Picture { width, height, pixels } });
        Ok(Some(image))
    }
}

/// Reads 4 bits at a time from a byte offset.
struct Nibbles<'a> {
    data: &'a [u8],
    at: usize,
    high: bool,
}

impl<'a> Nibbles<'a> {
    fn new(data: &'a [u8], at: usize) -> Self {
        Self { data, at, high: true }
    }

    fn next(&mut self) -> u32 {
        let Some(&byte) = self.data.get(self.at) else { return 0 };
        if self.high {
            self.high = false;
            (byte >> 4) as u32
        } else {
            self.high = true;
            self.at += 1;
            (byte & 15) as u32
        }
    }

    fn done(&self) -> bool {
        self.at >= self.data.len()
    }

    /// Lines start on a byte.
    fn align(&mut self) {
        if !self.high {
            self.high = true;
            self.at += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nibble run lengths of one line of 2-bit values.
    fn encode_line(values: &[u8], out: &mut Vec<u8>) {
        let mut nibbles = Vec::new();
        let mut x = 0;
        while x < values.len() {
            let v = values[x];
            let count = values[x..].iter().take_while(|&&c| c == v).count().min(255);
            let code = (count as u32) << 2 | v as u32;
            let digits = match count {
                _ if x + count == values.len() && count > 3 => {
                    // To the end of the line.
                    nibbles.extend([0, 0, 0, v]);
                    x += count;
                    continue;
                }
                1..=3 => 1,
                4..=15 => 2,
                16..=63 => 3,
                _ => 4,
            };
            for d in (0..digits).rev() {
                nibbles.push((code >> (4 * d)) as u8 & 15);
            }
            x += count;
        }
        if nibbles.len() % 2 == 1 {
            nibbles.push(0);
        }
        out.extend(nibbles.as_chunks::<2>().0.iter().map(|p| p[0] << 4 | p[1]));
    }

    #[test]
    fn reads_a_subpicture() {
        let (width, height) = (40usize, 4usize);
        let mut values = vec![0u8; width * height];
        values[width + 5..width + 30].fill(1);
        values[2 * width + 3] = 2;
        values[3 * width..4 * width].fill(3);
        let mut packet = vec![0; 4];
        let top = packet.len();
        for y in (0..height).step_by(2) {
            encode_line(&values[y * width..][..width], &mut packet);
        }
        let bottom = packet.len();
        for y in (1..height).step_by(2) {
            encode_line(&values[y * width..][..width], &mut packet);
        }
        let control = packet.len();
        let (x1, y1) = (100u32, 400u32);
        let (x2, y2) = (x1 + width as u32 - 1, y1 + height as u32 - 1);
        packet.extend([0, 0]);
        packet.extend(((control + 24) as u16).to_be_bytes());
        packet.extend([0x01, 0x03, 0x12, 0x30, 0x04, 0xff, 0xf0, 0x05]);
        packet.extend([(x1 >> 4) as u8, ((x1 & 15) << 4) as u8 | (x2 >> 8) as u8, x2 as u8]);
        packet.extend([(y1 >> 4) as u8, ((y1 & 15) << 4) as u8 | (y2 >> 8) as u8, y2 as u8]);
        packet.extend([0x06]);
        packet.extend((top as u16).to_be_bytes());
        packet.extend((bottom as u16).to_be_bytes());
        packet.push(0xff);
        // Goes 2 seconds on.
        let last = packet.len();
        packet.extend((180_000u32.div_ceil(1024) as u16).to_be_bytes());
        packet.extend((last as u16).to_be_bytes());
        packet.extend([0x02, 0xff]);
        let size = packet.len() as u16;
        packet[..2].copy_from_slice(&size.to_be_bytes());
        packet[2..4].copy_from_slice(&(control as u16).to_be_bytes());

        let idx = "size: 720x480\npalette: 000000, ff0000, 00ff00, 0000ff, ffffff, 808080, 000000, 000000, 000000, 000000, 000000, 000000, 000000, 000000, 000000, 000000\n";
        let mut decoder = VobSub::new(idx.as_bytes());
        let image = decoder.decode(&packet, 1_000).unwrap().unwrap();
        assert_eq!((image.start, image.width, image.height), (1_000, 720, 480));
        assert_eq!(image.end, Some(1_000 + 176 * 1024 * 10_000_000 / 90_000));
        let piece = &image.pieces[0];
        assert_eq!((piece.x, piece.y, piece.picture.width, piece.picture.height), (x1, y1, width as u32, height as u32));
        let px = |x: usize, y: usize| &piece.picture.pixels[(y * width + x) * 4..][..4];
        // Values 0..3 take palette entries 0, 3, 2, 1 with alpha 0, 15, 15, 15.
        assert_eq!(px(0, 0)[3], 0);
        assert_eq!(px(5, 1), [255, 0, 0, 255]);
        assert_eq!(px(3, 2), [0, 255, 0, 255]);
        assert_eq!(px(39, 3), [0, 0, 255, 255]);
    }
}
