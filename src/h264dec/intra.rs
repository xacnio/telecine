//! Intra prediction (8.3): 4x4 and 8x8 luma with their nine directions,
//! 16x16 luma, and chroma. 4:4:4 chroma is predicted as luma.

use super::picture::Sample;

/// The samples around a block: `top` holds the row above and the one
/// above right (`N2` samples), `left` the column to the left, top to
/// bottom, `corner` the one above left.
pub(super) struct Edges<T, const N: usize, const N2: usize> {
    pub top: [T; N2],
    pub left: [T; N],
    pub corner: T,
    pub has_top: bool,
    pub has_left: bool,
    pub has_corner: bool,
}

#[inline(always)]
fn avg2<T: Sample>(a: T, b: T) -> T {
    T::of((a.int() + b.int() + 1) >> 1)
}

#[inline(always)]
fn avg3<T: Sample>(a: T, b: T, c: T) -> T {
    T::of((a.int() + 2 * b.int() + c.int() + 2) >> 2)
}

/// The edge as one line: left bottom to top, the corner, then top left to
/// right: `p[-1, y]` is at `N - 1 - y`, `p[-1, -1]` at `N`, `p[x, -1]` at
/// `N + 1 + x`.
fn line<T: Sample, const N: usize, const N2: usize>(e: &Edges<T, N, N2>) -> [T; 32] {
    let mut l = [T::default(); 32];
    for y in 0..N {
        l[N - 1 - y] = e.left[y];
    }
    l[N] = e.corner;
    l[N + 1..N + 1 + N2].copy_from_slice(&e.top);
    l
}

/// 8.3.1.2 and 8.3.2.2: the 4x4 or 8x8 prediction `mode` into `dst`.
/// The caller has filled unavailable top right samples and, for 8x8,
/// filtered the edges. `grey` is the DC of a block without neighbours.
pub(super) fn directional<T: Sample, const N: usize, const N2: usize>(mode: u8, e: &Edges<T, N, N2>, dst: &mut [T], stride: usize, grey: i32) {
    let l = line(e);
    let n = N as i32;
    // p[x, -1] and p[-1, y], -1 for the corner.
    let t = |x: i32| l[(n + 1 + x) as usize];
    let s = |y: i32| l[(n - 1 - y) as usize];
    let mut put = |x: usize, y: usize, v: T| dst[y * stride + x] = v;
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
            let top: u32 = e.top[..N].iter().map(|&v| v.int() as u32).sum();
            let left: u32 = e.left.iter().map(|&v| v.int() as u32).sum();
            let shift = N.trailing_zeros();
            let dc = match (e.has_top, e.has_left) {
                (true, true) => (top + left + N as u32) >> (shift + 1),
                (false, true) => (left + (N as u32 >> 1)) >> shift,
                (true, false) => (top + (N as u32 >> 1)) >> shift,
                (false, false) => grey as u32,
            };
            for y in 0..N {
                dst[y * stride..y * stride + N].fill(T::of(dc as i32));
            }
        }
        3 => {
            for y in 0..n {
                for x in 0..n {
                    let v = if x == n - 1 && y == n - 1 {
                        T::of((t(2 * n - 2).int() + 3 * t(2 * n - 1).int() + 2) >> 2)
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
                        T::of((s(n - 2).int() + 3 * s(n - 1).int() + 2) >> 2)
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
pub(super) fn filter8<T: Sample>(e: &Edges<T, 8, 16>) -> Edges<T, 8, 16> {
    let mut f = Edges { top: e.top, left: e.left, corner: e.corner, has_top: e.has_top, has_left: e.has_left, has_corner: e.has_corner };
    let w3 = |a: T, b: T| T::of((3 * a.int() + b.int() + 2) >> 2);
    if e.has_top {
        let p = &e.top;
        f.top[0] = if e.has_corner { avg3(e.corner, p[0], p[1]) } else { w3(p[0], p[1]) };
        for x in 1..15 {
            f.top[x] = avg3(p[x - 1], p[x], p[x + 1]);
        }
        f.top[15] = w3(p[15], p[14]);
    }
    if e.has_corner {
        f.corner = match (e.has_top, e.has_left) {
            (true, true) => avg3(e.top[0], e.corner, e.left[0]),
            (true, false) => w3(e.corner, e.top[0]),
            (false, true) => w3(e.corner, e.left[0]),
            (false, false) => e.corner,
        };
    }
    if e.has_left {
        let p = &e.left;
        f.left[0] = if e.has_corner { avg3(e.corner, p[0], p[1]) } else { w3(p[0], p[1]) };
        for y in 1..7 {
            f.left[y] = avg3(p[y - 1], p[y], p[y + 1]);
        }
        f.left[7] = w3(p[7], p[6]);
    }
    f
}

/// 8.3.3: Intra_16x16 prediction `mode` of a macroblock.
pub(super) fn luma16<T: Sample>(mode: u8, e: &Edges<T, 16, 16>, dst: &mut [T], stride: usize, max: i32) {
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
            let top: u32 = e.top.iter().map(|&v| v.int() as u32).sum();
            let left: u32 = e.left.iter().map(|&v| v.int() as u32).sum();
            let dc = match (e.has_top, e.has_left) {
                (true, true) => (top + left + 16) >> 5,
                (false, true) => (left + 8) >> 4,
                (true, false) => (top + 8) >> 4,
                (false, false) => (max as u32 + 1) >> 1,
            };
            for y in 0..16 {
                dst[y * stride..y * stride + 16].fill(T::of(dc as i32));
            }
        }
        _ => plane::<T, 16, 16>(e, dst, stride, max, 5, 5),
    }
}

/// Plane prediction of a `W` x `H` block: 8.3.3.4, and 8.3.4.4 with the
/// factors for H and V.
fn plane<T: Sample, const H: usize, const W: usize>(e: &Edges<T, H, W>, dst: &mut [T], stride: usize, max: i32, fb: i32, fc: i32) {
    let t = |x: i32| if x < 0 { e.corner } else { e.top[x as usize] }.int();
    let l = |y: i32| if y < 0 { e.corner } else { e.left[y as usize] }.int();
    let (hw, hh) = (W as i32 / 2, H as i32 / 2);
    let h: i32 = (0..hw).map(|x| (x + 1) * (t(hw + x) - t(hw - 2 - x))).sum();
    let v: i32 = (0..hh).map(|y| (y + 1) * (l(hh + y) - l(hh - 2 - y))).sum();
    let a = 16 * (l(H as i32 - 1) + t(W as i32 - 1));
    // 16x16 luma: (5 * H + 32) >> 6; chroma: (34 * H + 32) >> 6 for 8 samples, (5 ...) for 16 (34 - 29).
    let b = (fb * h + 32) >> 6;
    let c = (fc * v + 32) >> 6;
    for y in 0..H {
        let row = &mut dst[y * stride..y * stride + W];
        for (x, p) in row.iter_mut().enumerate() {
            *p = T::clip((a + b * (x as i32 - (hw - 1)) + c * (y as i32 - (hh - 1)) + 16) >> 5, max);
        }
    }
}

/// 8.3.4: chroma prediction `mode` of one `W` x `H` chroma block (8x8 for
/// 4:2:0, 8x16 for 4:2:2).
pub(super) fn chroma<T: Sample, const H: usize, const W: usize>(mode: u8, e: &Edges<T, H, W>, dst: &mut [T], stride: usize, max: i32) {
    match mode {
        0 => {
            let grey = (max + 1) >> 1;
            for by in 0..H / 4 {
                for bx in 0..W / 4 {
                    let top: i32 = e.top[bx * 4..bx * 4 + 4].iter().map(|&v| v.int()).sum();
                    let left: i32 = e.left[by * 4..by * 4 + 4].iter().map(|&v| v.int()).sum();
                    let both = (top + left + 4) >> 3;
                    let (top, left) = ((top + 2) >> 2, (left + 2) >> 2);
                    let dc = if (bx == 0 && by == 0) || (bx > 0 && by > 0) {
                        match (e.has_top, e.has_left) {
                            (true, true) => both,
                            (false, true) => left,
                            (true, false) => top,
                            (false, false) => grey,
                        }
                    } else if by == 0 {
                        if e.has_top {
                            top
                        } else if e.has_left {
                            left
                        } else {
                            grey
                        }
                    } else if e.has_left {
                        left
                    } else if e.has_top {
                        top
                    } else {
                        grey
                    };
                    for y in 0..4 {
                        let at = (by * 4 + y) * stride + bx * 4;
                        dst[at..at + 4].fill(T::of(dc));
                    }
                }
            }
        }
        1 => {
            for y in 0..H {
                dst[y * stride..y * stride + W].fill(e.left[y]);
            }
        }
        2 => {
            for y in 0..H {
                dst[y * stride..y * stride + W].copy_from_slice(&e.top);
            }
        }
        _ => {
            let f = |n: usize| if n == 16 { 5 } else { 34 };
            plane::<T, H, W>(e, dst, stride, max, f(W), f(H))
        }
    }
}
