//! Components brought up to the picture's size, then their colours turned
//! into BGRA. Halved components are upsampled by triangles: each output
//! sample weighs its nearest input sample 3 to 1 against the next nearest.
// The triangle upsampling and the YCbCr tables follow jdsample.c and
// jdcolor.c of the Independent JPEG Group's software, Copyright (C) 1991-1997
// Thomas G. Lane, IJG license.

/// A component's samples: `width` x `height` of them, `stride` apart, at
/// sampling factors `h` and `v`.
pub(super) struct Plane<'a> {
    pub data: &'a [u8],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
    pub h: usize,
    pub v: usize,
}

impl Plane<'_> {
    fn line(&self, r: usize) -> &[u8] {
        &self.data[r * self.stride..][..self.width]
    }

    /// Room a row needs, upsampled.
    pub fn row_len(&self, hmax: usize, width: usize) -> usize {
        width.max(self.width * hmax.div_ceil(self.h)) + 1
    }

    /// Output row `y` of this component at the picture's sampling `hmax` and
    /// `vmax`, in `out[..width]`; `out` holds `row_len` samples.
    pub fn row(&self, hmax: usize, vmax: usize, y: usize, out: &mut [u8], width: usize) {
        let (hs, vs) = (hmax / self.h, vmax / self.v);
        if hs * self.h != hmax || vs * self.v != vmax || hs > 2 || vs > 2 {
            // Plain replication, for any other ratio.
            let line = self.line((y * self.v / vmax).min(self.height - 1));
            for (x, o) in out[..width].iter_mut().enumerate() {
                *o = line[(x * self.h / hmax).min(self.width - 1)];
            }
            return;
        }
        // The nearer of the rows above and below, and the rounding for it.
        let r = (y / vs).min(self.height - 1);
        let (near, bias) = if y.is_multiple_of(2) { (r.saturating_sub(1), 1) } else { ((r + 1).min(self.height - 1), 2) };
        match (hs, vs) {
            (1, 1) => out[..width].copy_from_slice(&self.line(y)[..width]),
            (2, 1) => h2v1(self.line(y), out),
            (1, 2) => {
                for ((o, &a), &b) in out[..width].iter_mut().zip(self.line(r)).zip(self.line(near)) {
                    *o = ((a as u32 * 3 + b as u32 + bias) >> 2) as u8;
                }
            }
            _ => h2v2(self.line(r), self.line(near), out),
        }
    }
}

fn h2v1(input: &[u8], out: &mut [u8]) {
    let n = input.len();
    if n == 1 {
        out[..2].fill(input[0]);
        return;
    }
    let out = &mut out[..2 * n];
    out[0] = input[0];
    out[1] = ((input[0] as u32 * 3 + input[1] as u32 + 2) >> 2) as u8;
    for (i, w) in input.windows(3).enumerate() {
        let v = w[1] as u32 * 3;
        out[2 * i + 2] = ((v + w[0] as u32 + 1) >> 2) as u8;
        out[2 * i + 3] = ((v + w[2] as u32 + 2) >> 2) as u8;
    }
    out[2 * n - 2] = ((input[n - 1] as u32 * 3 + input[n - 2] as u32 + 1) >> 2) as u8;
    out[2 * n - 1] = input[n - 1];
}

fn h2v2(row: &[u8], near: &[u8], out: &mut [u8]) {
    let n = row.len();
    let sum = |i: usize| row[i] as u32 * 3 + near[i] as u32;
    if n == 1 {
        let s = sum(0) * 4;
        out[0] = ((s + 8) >> 4) as u8;
        out[1] = ((s + 7) >> 4) as u8;
        return;
    }
    let out = &mut out[..2 * n];
    let (mut last, mut this) = (sum(0), sum(0));
    for i in 0..n {
        let next = if i + 1 < n { sum(i + 1) } else { this };
        out[2 * i] = if i == 0 { (this * 4 + 8) >> 4 } else { (this * 3 + last + 8) >> 4 } as u8;
        out[2 * i + 1] = if i + 1 == n { (this * 4 + 7) >> 4 } else { (this * 3 + next + 7) >> 4 } as u8;
        (last, this) = (this, next);
    }
}

/// YCbCr to RGB as JFIF gives it, in 16-bit fixed point.
pub(super) struct Ycc {
    r_cr: [i32; 256],
    g_cb: [i32; 256],
    g_cr: [i32; 256],
    b_cb: [i32; 256],
}

impl Ycc {
    pub fn new() -> Self {
        const HALF: i32 = 1 << 15;
        let mut t = Self { r_cr: [0; 256], g_cb: [0; 256], g_cr: [0; 256], b_cb: [0; 256] };
        for i in 0..256 {
            let x = i as i32 - 128;
            t.r_cr[i] = (91881 * x + HALF) >> 16;
            t.b_cb[i] = (116130 * x + HALF) >> 16;
            t.g_cr[i] = -46802 * x;
            t.g_cb[i] = -22554 * x + HALF;
        }
        t
    }

    #[inline(always)]
    pub fn rgb(&self, y: u8, cb: u8, cr: u8) -> [u8; 3] {
        let y = y as i32;
        let (cb, cr) = (cb as usize, cr as usize);
        [
            (y + self.r_cr[cr]).clamp(0, 255) as u8,
            (y + ((self.g_cb[cb] + self.g_cr[cr]) >> 16)).clamp(0, 255) as u8,
            (y + self.b_cb[cb]).clamp(0, 255) as u8,
        ]
    }
}

/// `a * b / 255`, rounded.
#[inline(always)]
pub(super) fn times(a: u8, b: u8) -> u8 {
    ((a as u32 * b as u32 + 127) / 255) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triangles_keep_flat_areas_and_edges() {
        let mut out = [0u8; 9];
        h2v1(&[10, 10, 10, 10], &mut out);
        assert_eq!(out[..8], [10; 8]);
        h2v1(&[0, 100], &mut out);
        assert_eq!(out[..4], [0, 25, 75, 100]);
        h2v2(&[0, 100], &[0, 100], &mut out);
        assert_eq!(out[..4], [0, 25, 75, 100]);
        h2v1(&[7], &mut out);
        assert_eq!(out[..2], [7, 7]);
    }

    #[test]
    fn rows_of_each_ratio() {
        // 2 x 2 samples upsampled 2 x 2 into a 3 x 3 picture.
        let data = [0u8, 100, 200, 40];
        let p = Plane { data: &data, stride: 2, width: 2, height: 2, h: 1, v: 1 };
        let mut out = vec![0u8; p.row_len(2, 3)];
        p.row(2, 2, 0, &mut out, 3);
        assert_eq!(out[..3], [0, 25, 75]);
        p.row(2, 2, 1, &mut out, 3);
        // 3/4 of row 0, which is 0, and 1/4 of row 1.
        assert_eq!(out[0], 50);
        // Ratios of 3 and 4 repeat samples.
        let mut out = vec![0u8; p.row_len(4, 7)];
        p.row(4, 1, 0, &mut out, 7);
        assert_eq!(out[..7], [0, 0, 0, 0, 100, 100, 100]);
    }

    #[test]
    fn grey_stays_grey() {
        let t = Ycc::new();
        for y in [0u8, 1, 77, 128, 254, 255] {
            assert_eq!(t.rgb(y, 128, 128), [y; 3]);
        }
        assert_eq!(t.rgb(76, 85, 255), [254, 0, 0]);
    }
}
