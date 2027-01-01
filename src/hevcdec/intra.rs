//! Intra sample prediction (8.4.4.2): filtering of the neighbouring
//! samples, planar, DC and the 33 angles.
//!
//! The neighbours are one line, as the substitution process walks them:
//! from the bottom of the left column up to the corner, then the top row
//! left to right. For a block of `n`, `p[2n - 1 - y]` is `p[-1][y]`,
//! `p[2n]` the corner and `p[2n + 1 + x]` is `p[x][-1]`.

use super::tables::{INTRA_ANGLE, INV_ANGLE};

pub(super) const PLANAR: u32 = 0;
pub(super) const DC: u32 = 1;

/// Fills the neighbours that aren't available (8.4.4.2.2): `available`
/// marks them in units of `unit` samples, in the order of `p`.
pub(super) fn substitute(p: &mut [u16], available: &[bool], unit: usize, bit_depth: u32) {
    let Some(first) = available.iter().position(|&a| a) else {
        p.fill(1 << (bit_depth - 1));
        return;
    };
    // The corner sits alone between the left column and the top row.
    let len = p.len();
    let unit_of = |i: usize| {
        let corner = (len - 1) / 2;
        match i.cmp(&corner) {
            std::cmp::Ordering::Less => i / unit,
            std::cmp::Ordering::Equal => corner / unit,
            std::cmp::Ordering::Greater => corner / unit + 1 + (i - corner - 1) / unit,
        }
    };
    let start = (0..len).find(|&i| unit_of(i) == first).unwrap_or(0);
    let value = p[start];
    p[..start].fill(value);
    for i in start + 1..len {
        if !available[unit_of(i)] {
            p[i] = p[i - 1];
        }
    }
}

/// Predicts an `n` x `n` block into `out`, rows `stride` apart, from the
/// neighbours `p` (4n + 1 of them), which it may filter.
#[allow(clippy::too_many_arguments)]
pub(super) fn predict(p: &mut [u16], n: usize, mode: u32, luma: bool, strong: bool, bit_depth: u32, out: &mut [u16], stride: usize) {
    let log2 = n.trailing_zeros();
    let max = (1i32 << bit_depth) - 1;
    if luma && mode != DC && n > 4 {
        let dist = (mode as i32 - 26).abs().min((mode as i32 - 10).abs());
        let threshold = match n {
            8 => 7,
            16 => 1,
            _ => 0,
        };
        if dist > threshold {
            filter(p, n, strong, bit_depth);
        }
    }
    let c = 2 * n;
    let left = |y: isize| p[(c as isize - 1 - y) as usize] as i32;
    let top = |x: isize| p[(c as isize + 1 + x) as usize] as i32;
    match mode {
        PLANAR => {
            let (tr, bl) = (top(n as isize), left(n as isize));
            for y in 0..n {
                let row = &mut out[y * stride..y * stride + n];
                let l = left(y as isize);
                for (x, o) in row.iter_mut().enumerate() {
                    let v = (n as i32 - 1 - x as i32) * l
                        + (x as i32 + 1) * tr
                        + (n as i32 - 1 - y as i32) * top(x as isize)
                        + (y as i32 + 1) * bl
                        + n as i32;
                    *o = (v >> (log2 + 1)) as u16;
                }
            }
        }
        DC => {
            let sum: i32 = (0..n as isize).map(|i| top(i) + left(i)).sum();
            let dc = (sum + n as i32) >> (log2 + 1);
            for y in 0..n {
                out[y * stride..y * stride + n].fill(dc as u16);
            }
            if luma && n < 32 {
                out[0] = ((left(0) + 2 * dc + top(0) + 2) >> 2) as u16;
                for (x, o) in out[..n].iter_mut().enumerate().skip(1) {
                    *o = ((top(x as isize) + 3 * dc + 2) >> 2) as u16;
                }
                for y in 1..n {
                    out[y * stride] = ((left(y as isize) + 3 * dc + 2) >> 2) as u16;
                }
            }
        }
        _ => {
            let angle = INTRA_ANGLE[mode as usize];
            // ref[i] at r[i + n], i from -n to 2n.
            let mut r = [0i32; 3 * 64 + 1];
            let vertical = mode >= 18;
            let main = |i: isize| if vertical { top(i) } else { left(i) };
            let side = |i: isize| if vertical { left(i) } else { top(i) };
            for i in 0..=n {
                r[i + n] = main(i as isize - 1);
            }
            if angle < 0 {
                let last = (n as i32 * angle) >> 5;
                if last < -1 {
                    let inv = INV_ANGLE[mode as usize - 11];
                    for x in last..0 {
                        r[(x + n as i32) as usize] = side(-1 + ((x * inv + 128) >> 8) as isize);
                    }
                }
            } else {
                for i in n + 1..=2 * n {
                    r[i + n] = main(i as isize - 1);
                }
            }
            for j in 0..n {
                let pos = (j as i32 + 1) * angle;
                let (idx, fact) = (pos >> 5, pos & 31);
                for i in 0..n {
                    let at = (i as i32 + idx + 1 + n as i32) as usize;
                    let v = if fact != 0 { ((32 - fact) * r[at] + fact * r[at + 1] + 16) >> 5 } else { r[at] };
                    // Vertical modes fill rows, horizontal ones columns.
                    let (x, y) = if vertical { (i, j) } else { (j, i) };
                    out[y * stride + x] = v as u16;
                }
            }
            if luma && n < 32 {
                if mode == 26 {
                    for y in 0..n {
                        out[y * stride] = (top(0) + ((left(y as isize) - left(-1)) >> 1)).clamp(0, max) as u16;
                    }
                } else if mode == 10 {
                    for (x, o) in out[..n].iter_mut().enumerate() {
                        *o = (left(0) + ((top(x as isize) - top(-1)) >> 1)).clamp(0, max) as u16;
                    }
                }
            }
        }
    }
}

/// The [1 2 1] filter of the neighbours, or the strong bilinear smoothing
/// of 32x32 luma (8.4.4.2.3).
fn filter(p: &mut [u16], n: usize, strong: bool, bit_depth: u32) {
    let c = 2 * n;
    let (corner, bottom, right) = (p[c] as i32, p[0] as i32, p[4 * n] as i32);
    let (mid_left, mid_top) = (p[c - n] as i32, p[c + n] as i32);
    let limit = 1 << (bit_depth - 5);
    if strong && n == 32 && (corner + right - 2 * mid_top).abs() < limit && (corner + bottom - 2 * mid_left).abs() < limit {
        for i in 0..63 {
            // p[-1][i] and p[i][-1].
            p[c - 1 - i] = (((63 - i as i32) * corner + (i as i32 + 1) * bottom + 32) >> 6) as u16;
            p[c + 1 + i] = (((63 - i as i32) * corner + (i as i32 + 1) * right + 32) >> 6) as u16;
        }
        return;
    }
    let mut prev = p[0] as u32;
    for i in 1..4 * n {
        let cur = p[i] as u32;
        p[i] = ((prev + 2 * cur + p[i + 1] as u32 + 2) >> 2) as u16;
        prev = cur;
    }
}
