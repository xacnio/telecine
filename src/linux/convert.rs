//! BGRX screen pictures to NV12 for the CPU encoders, scaled on the way.

use super::capture::Pointer;

/// An NV12 picture: the luma plane, then interleaved chroma at half size.
pub(crate) struct Nv12 {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Nv12 {
    pub fn new(width: u32, height: u32) -> Self {
        let (width, height) = (width as usize, height as usize);
        Self { width, height, data: vec![0; width * height * 3 / 2] }
    }

    pub fn planes(&self) -> (&[u8], &[u8]) {
        self.data.split_at(self.width * self.height)
    }
}

/// BT.709, limited range, in 8-bit fixed point.
#[inline]
fn luma(b: i32, g: i32, r: i32) -> u8 {
    (((47 * r + 157 * g + 16 * b + 128) >> 8) + 16) as u8
}

#[inline]
fn chroma(b: i32, g: i32, r: i32) -> (u8, u8) {
    let u = ((-26 * r - 86 * g + 112 * b + 128) >> 8) + 128;
    let v = ((112 * r - 102 * g - 10 * b + 128) >> 8) + 128;
    (u.clamp(0, 255) as u8, v.clamp(0, 255) as u8)
}

/// Draws the pointer into a BGRX picture whose top left sits at `origin` on
/// the screen.
pub(crate) fn draw_pointer(picture: &mut [u8], (width, height): (usize, usize), origin: (i32, i32), pointer: &Pointer) {
    for row in 0..pointer.height {
        let y = pointer.y + row as i32 - origin.1;
        if y < 0 || y >= height as i32 {
            continue;
        }
        for column in 0..pointer.width {
            let x = pointer.x + column as i32 - origin.0;
            if x < 0 || x >= width as i32 {
                continue;
            }
            let Some(&argb) = pointer.pixels.get(row * pointer.width + column) else { continue };
            let alpha = argb >> 24;
            if alpha == 0 {
                continue;
            }
            let at = (y as usize * width + x as usize) * 4;
            let pixel = &mut picture[at..at + 3];
            // Premultiplied: source plus destination times the rest.
            for (channel, shift) in pixel.iter_mut().zip([0, 8, 16]) {
                let source = (argb >> shift) & 0xff;
                *channel = (source + (*channel as u32 * (255 - alpha) + 127) / 255).min(255) as u8;
            }
        }
    }
}

/// Converts a `source` picture of `size` into `out`, scaling to its size by
/// taking the nearest pixel. Chroma averages each 2×2 block.
pub(crate) fn to_nv12(source: &[u8], (width, height): (usize, usize), out: &mut Nv12) {
    let (out_width, out_height) = (out.width, out.height);
    let columns: Vec<usize> = (0..out_width).map(|x| (x * width / out_width).min(width - 1) * 4).collect();
    let (luma_plane, chroma_plane) = out.data.split_at_mut(out_width * out_height);
    for pair in 0..out_height / 2 {
        let rows = [2 * pair, 2 * pair + 1].map(|y| {
            let line = (y * height / out_height).min(height - 1) * width * 4;
            &source[line..line + width * 4]
        });
        for (k, row) in rows.iter().enumerate() {
            let line = &mut luma_plane[(2 * pair + k) * out_width..][..out_width];
            for (value, &at) in line.iter_mut().zip(&columns) {
                *value = luma(row[at] as i32, row[at + 1] as i32, row[at + 2] as i32);
            }
        }
        let line = &mut chroma_plane[pair * out_width..][..out_width];
        for (block, uv) in line.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let (a, b) = (columns[2 * block], columns[2 * block + 1]);
            let sum = |channel: usize| {
                rows[0][a + channel] as i32 + rows[0][b + channel] as i32 + rows[1][a + channel] as i32 + rows[1][b + channel] as i32
            };
            let (u, v) = chroma((sum(0) + 2) >> 2, (sum(1) + 2) >> 2, (sum(2) + 2) >> 2);
            uv[0] = u;
            uv[1] = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grey_and_white_land_on_the_limited_range() {
        let source = [255u8, 255, 255, 0].repeat(16);
        let mut out = Nv12::new(4, 4);
        to_nv12(&source, (4, 4), &mut out);
        let (y, uv) = out.planes();
        assert!(y.iter().all(|&v| v == 235), "{y:?}");
        assert!(uv.iter().all(|&v| v == 128), "{uv:?}");
        let source = [0u8, 0, 0, 0].repeat(64);
        let mut out = Nv12::new(4, 2);
        to_nv12(&source, (8, 8), &mut out);
        assert!(out.planes().0.iter().all(|&v| v == 16));
    }
}
