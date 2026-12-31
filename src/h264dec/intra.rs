//! Intra prediction (8.3): 4x4 and 8x8 luma with their nine directions,
//! 16x16 luma, and chroma.

/// The samples around a block: `top` holds the row above and the one
/// above right (2N samples), `left` the column to the left, top to
/// bottom, `corner` the one above left.
pub(super) struct Edges<const N: usize, const N2: usize> {
    pub top: [u8; N2],
    pub left: [u8; N],
    pub corner: u8,
    pub has_top: bool,
    pub has_left: bool,
    pub has_corner: bool,
}

#[inline(always)]
fn avg2(a: u8, b: u8) -> u8 {
    ((a as u16 + b as u16 + 1) >> 1) as u8
}

#[inline(always)]
fn avg3(a: u8, b: u8, c: u8) -> u8 {
    ((a as u16 + 2 * b as u16 + c as u16 + 2) >> 2) as u8
}

/// The edge as one line: left bottom to top, the corner, then top left to
/// right: `p[-1, y]` is at `N - 1 - y`, `p[-1, -1]` at `N`, `p[x, -1]` at
/// `N + 1 + x`.
fn line<const N: usize, const N2: usize>(e: &Edges<N, N2>) -> [u8; 32] {
    let mut l = [0u8; 32];
    for y in 0..N {
        l[N - 1 - y] = e.left[y];
    }
    l[N] = e.corner;
    l[N + 1..N + 1 + N2].copy_from_slice(&e.top);
    l
}

/// 8.3.1.2 and 8.3.2.2: the 4x4 or 8x8 prediction `mode` into `dst`.
/// The caller has filled unavailable top right samples and, for 8x8,
/// filtered the edges.
pub(super) fn directional<const N: usize, const N2: usize>(mode: u8, e: &Edges<N, N2>, dst: &mut [u8], stride: usize) {
    let l = line(e);
    let n = N as i32;
    // p[x, -1] and p[-1, y], -1 for the corner.
    let t = |x: i32| l[(n + 1 + x) as usize];
    let s = |y: i32| l[(n - 1 - y) as usize];
    let mut put = |x: usize, y: usize, v: u8| dst[y * stride + x] = v;
    match mode {
        0 => {
            for y in 0..N {
                dst[y * stride..y * stride + N].copy_from_slice(&e.top[..N]);
            }
        }
        1 => {
            for y in 0..N {
                dst[y * stride..y * stride + N].fill(e.left[y]);
            }
        }
        2 => {
            let top: u32 = e.top[..N].iter().map(|&v| v as u32).sum();
            let left: u32 = e.left.iter().map(|&v| v as u32).sum();
            let shift = N.trailing_zeros();
            let dc = match (e.has_top, e.has_left) {
                (true, true) => (top + left + N as u32) >> (shift + 1),
                (false, true) => (left + (N as u32 >> 1)) >> shift,
                (true, false) => (top + (N as u32 >> 1)) >> shift,
                (false, false) => 128,
            } as u8;
            for y in 0..N {
                dst[y * stride..y * stride + N].fill(dc);
            }
        }
        3 => {
            for y in 0..n {
                for x in 0..n {
                    let v = if x == n - 1 && y == n - 1 {
                        ((t(2 * n - 2) as u16 + 3 * t(2 * n - 1) as u16 + 2) >> 2) as u8
                    } else {
                        avg3(t(x + y), t(x + y + 1), t(x + y + 2))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        4 => {
            for y in 0..n {
                for x in 0..n {
                    let v = if x > y {
                        avg3(t(x - y - 2), t(x - y - 1), t(x - y))
                    } else if x < y {
                        avg3(s(y - x - 2), s(y - x - 1), s(y - x))
                    } else {
                        avg3(t(0), t(-1), s(0))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        5 => {
            for y in 0..n {
                for x in 0..n {
                    let z = 2 * x - y;
                    let v = if z >= 0 && z & 1 == 0 {
                        avg2(t(x - (y >> 1) - 1), t(x - (y >> 1)))
                    } else if z >= 0 {
                        avg3(t(x - (y >> 1) - 2), t(x - (y >> 1) - 1), t(x - (y >> 1)))
                    } else if z == -1 {
                        avg3(s(0), s(-1), t(0))
                    } else {
                        avg3(s(y - 2 * x - 1), s(y - 2 * x - 2), s(y - 2 * x - 3))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        6 => {
            for y in 0..n {
                for x in 0..n {
                    let z = 2 * y - x;
                    let v = if z >= 0 && z & 1 == 0 {
                        avg2(s(y - (x >> 1) - 1), s(y - (x >> 1)))
                    } else if z >= 0 {
                        avg3(s(y - (x >> 1) - 2), s(y - (x >> 1) - 1), s(y - (x >> 1)))
                    } else if z == -1 {
                        avg3(s(0), s(-1), t(0))
                    } else {
                        avg3(t(x - 2 * y - 1), t(x - 2 * y - 2), t(x - 2 * y - 3))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        7 => {
            for y in 0..n {
                for x in 0..n {
                    let v = if y & 1 == 0 {
                        avg2(t(x + (y >> 1)), t(x + (y >> 1) + 1))
                    } else {
                        avg3(t(x + (y >> 1)), t(x + (y >> 1) + 1), t(x + (y >> 1) + 2))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
        _ => {
            for y in 0..n {
                for x in 0..n {
                    let z = x + 2 * y;
                    let v = if z > 2 * n - 3 {
                        s(n - 1)
                    } else if z == 2 * n - 3 {
                        ((s(n - 2) as u16 + 3 * s(n - 1) as u16 + 2) >> 2) as u8
                    } else if z & 1 == 0 {
                        avg2(s(y + (x >> 1)), s(y + (x >> 1) + 1))
                    } else {
                        avg3(s(y + (x >> 1)), s(y + (x >> 1) + 1), s(y + (x >> 1) + 2))
                    };
                    put(x as usize, y as usize, v);
                }
            }
        }
    }
}

/// 8.3.2.2.1: the reference sample filtering of Intra_8x8.
pub(super) fn filter8(e: &Edges<8, 16>) -> Edges<8, 16> {
    let mut f = Edges { top: e.top, left: e.left, corner: e.corner, has_top: e.has_top, has_left: e.has_left, has_corner: e.has_corner };
    if e.has_top {
        let p = &e.top;
        f.top[0] = if e.has_corner { avg3(e.corner, p[0], p[1]) } else { ((3 * p[0] as u16 + p[1] as u16 + 2) >> 2) as u8 };
        for x in 1..15 {
            f.top[x] = avg3(p[x - 1], p[x], p[x + 1]);
        }
        f.top[15] = ((p[14] as u16 + 3 * p[15] as u16 + 2) >> 2) as u8;
    }
    if e.has_corner {
        f.corner = match (e.has_top, e.has_left) {
            (true, true) => avg3(e.top[0], e.corner, e.left[0]),
            (true, false) => ((3 * e.corner as u16 + e.top[0] as u16 + 2) >> 2) as u8,
            (false, true) => ((3 * e.corner as u16 + e.left[0] as u16 + 2) >> 2) as u8,
            (false, false) => e.corner,
        };
    }
    if e.has_left {
        let p = &e.left;
        f.left[0] = if e.has_corner { avg3(e.corner, p[0], p[1]) } else { ((3 * p[0] as u16 + p[1] as u16 + 2) >> 2) as u8 };
        for y in 1..7 {
            f.left[y] = avg3(p[y - 1], p[y], p[y + 1]);
        }
        f.left[7] = ((p[6] as u16 + 3 * p[7] as u16 + 2) >> 2) as u8;
    }
    f
}

#[inline(always)]
fn clip(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// 8.3.3: Intra_16x16 prediction `mode` of a macroblock.
pub(super) fn luma16(mode: u8, e: &Edges<16, 16>, dst: &mut [u8], stride: usize) {
    match mode {
        0 => {
            for y in 0..16 {
                dst[y * stride..y * stride + 16].copy_from_slice(&e.top);
            }
        }
        1 => {
            for y in 0..16 {
                dst[y * stride..y * stride + 16].fill(e.left[y]);
            }
        }
        2 => {
            let top: u32 = e.top.iter().map(|&v| v as u32).sum();
            let left: u32 = e.left.iter().map(|&v| v as u32).sum();
            let dc = match (e.has_top, e.has_left) {
                (true, true) => (top + left + 16) >> 5,
                (false, true) => (left + 8) >> 4,
                (true, false) => (top + 8) >> 4,
                (false, false) => 128,
            } as u8;
            for y in 0..16 {
                dst[y * stride..y * stride + 16].fill(dc);
            }
        }
        _ => {
            let t = |x: i32| if x < 0 { e.corner } else { e.top[x as usize] } as i32;
            let l = |y: i32| if y < 0 { e.corner } else { e.left[y as usize] } as i32;
            let h: i32 = (0..8).map(|x| (x + 1) * (t(8 + x) - t(6 - x))).sum();
            let v: i32 = (0..8).map(|y| (y + 1) * (l(8 + y) - l(6 - y))).sum();
            let a = 16 * (l(15) + t(15));
            let b = (5 * h + 32) >> 6;
            let c = (5 * v + 32) >> 6;
            for y in 0..16 {
                let row = &mut dst[y * stride..y * stride + 16];
                for (x, p) in row.iter_mut().enumerate() {
                    *p = clip((a + b * (x as i32 - 7) + c * (y as i32 - 7) + 16) >> 5);
                }
            }
        }
    }
}

/// 8.3.4: 4:2:0 chroma prediction `mode` of one 8x8 chroma plane.
pub(super) fn chroma8(mode: u8, e: &Edges<8, 8>, dst: &mut [u8], stride: usize) {
    match mode {
        0 => {
            for by in 0..2 {
                for bx in 0..2 {
                    let top: u32 = e.top[bx * 4..bx * 4 + 4].iter().map(|&v| v as u32).sum();
                    let left: u32 = e.left[by * 4..by * 4 + 4].iter().map(|&v| v as u32).sum();
                    let both = (top + left + 4) >> 3;
                    let (top, left) = ((top + 2) >> 2, (left + 2) >> 2);
                    let dc = if bx == by {
                        match (e.has_top, e.has_left) {
                            (true, true) => both,
                            (false, true) => left,
                            (true, false) => top,
                            (false, false) => 128,
                        }
                    } else if bx == 1 {
                        if e.has_top {
                            top
                        } else if e.has_left {
                            left
                        } else {
                            128
                        }
                    } else if e.has_left {
                        left
                    } else if e.has_top {
                        top
                    } else {
                        128
                    } as u8;
                    for y in 0..4 {
                        let at = (by * 4 + y) * stride + bx * 4;
                        dst[at..at + 4].fill(dc);
                    }
                }
            }
        }
        1 => {
            for y in 0..8 {
                dst[y * stride..y * stride + 8].fill(e.left[y]);
            }
        }
        2 => {
            for y in 0..8 {
                dst[y * stride..y * stride + 8].copy_from_slice(&e.top);
            }
        }
        _ => {
            let t = |x: i32| if x < 0 { e.corner } else { e.top[x as usize] } as i32;
            let l = |y: i32| if y < 0 { e.corner } else { e.left[y as usize] } as i32;
            let h: i32 = (0..4).map(|x| (x + 1) * (t(4 + x) - t(2 - x))).sum();
            let v: i32 = (0..4).map(|y| (y + 1) * (l(4 + y) - l(2 - y))).sum();
            let a = 16 * (l(7) + t(7));
            let b = (34 * h + 32) >> 6;
            let c = (34 * v + 32) >> 6;
            for y in 0..8 {
                let row = &mut dst[y * stride..y * stride + 8];
                for (x, p) in row.iter_mut().enumerate() {
                    *p = clip((a + b * (x as i32 - 3) + c * (y as i32 - 3) + 16) >> 5);
                }
            }
        }
    }
}
