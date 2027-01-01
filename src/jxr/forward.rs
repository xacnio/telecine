//! The forward lapped transform of the encoder: the overlap pre-filter
//! across block edges, then the 4x4 core transform, at both levels. Like
//! the inverse it runs on two macroblock rows, one macroblock behind:
//! `p0` points at the macroblock of the earlier row, `p1` at the current one.
//! Only one tile and overlap 0 or 1.

use super::decode::{Plane, YUV_420};
use super::transform::{dct2x2dn, dct2x2up, pointers};

macro_rules! at {
    ($base:expr, $off:expr) => {
        ($base as isize + ($off) as isize) as usize
    };
}

fn rotate1(b: &mut [i32], x: usize, y: usize) {
    b[y] -= (b[x] + 1) >> 1;
    b[x] += (b[y] + 1) >> 1;
}

fn rotate2(a: &mut i32, b: &mut i32) {
    *b -= (*a * 3 + 4) >> 3;
    *a += (*b * 3 + 4) >> 3;
}

fn fwd_odd_odd(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    let (mut a, mut bb, mut c, mut d) = (b[pa], -b[pb], -b[pc], b[pd]);
    d += a;
    c -= bb;
    let t1 = d >> 1;
    a -= t1;
    let t2 = c >> 1;
    bb += t2;
    a += (bb * 3 + 4) >> 3;
    bb -= (a * 3 + 3) >> 2;
    a += (bb * 3 + 3) >> 3;
    bb -= t2;
    a += t1;
    c += bb;
    d -= a;
    (b[pa], b[pb], b[pc], b[pd]) = (a, bb, c, d);
}

fn fwd_odd_odd_pre(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    let (mut a, mut bb, mut c, mut d) = (b[pa], b[pb], b[pc], b[pd]);
    d += a;
    c -= bb;
    let t1 = d >> 1;
    a -= t1;
    let t2 = c >> 1;
    bb += t2;
    a += (bb * 3 + 4) >> 3;
    bb -= (a * 3 + 2) >> 2;
    a += (bb * 3 + 6) >> 3;
    bb -= t2;
    a += t1;
    c += bb;
    d -= a;
    (b[pa], b[pb], b[pc], b[pd]) = (a, bb, c, d);
}

fn fwd_odd(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    let (mut a, mut bb, mut c, mut d) = (b[pa], b[pb], b[pc], b[pd]);
    bb -= c;
    a += d;
    c += (bb + 1) >> 1;
    d = ((a + 1) >> 1) - d;
    rotate2(&mut a, &mut bb);
    rotate2(&mut c, &mut d);
    d += bb >> 1;
    c -= (a + 1) >> 1;
    bb -= d;
    a += c;
    (b[pa], b[pb], b[pc], b[pd]) = (a, bb, c, d);
}

fn dct4x4_stage1(b: &mut [i32], p: usize) {
    for i in 0..4 {
        dct2x2dn(b, p + i, p + 4 + i, p + 8 + i, p + 12 + i);
    }
    dct2x2up(b, p, p + 1, p + 2, p + 3);
    fwd_odd_odd(b, p + 15, p + 14, p + 13, p + 12);
    fwd_odd(b, p + 5, p + 4, p + 7, p + 6);
    fwd_odd(b, p + 10, p + 8, p + 11, p + 9);
}

fn dct4x4_stage2(b: &mut [i32], p: usize) {
    for [i, j, k, l] in [[0, 192, 48, 240], [64, 128, 112, 176], [16, 208, 32, 224], [80, 144, 96, 160]] {
        dct2x2dn(b, p + i, p + j, p + k, p + l);
    }
    dct2x2up(b, p, p + 64, p + 16, p + 80);
    fwd_odd_odd(b, p + 160, p + 224, p + 176, p + 240);
    fwd_odd(b, p + 128, p + 192, p + 144, p + 208);
    fwd_odd(b, p + 32, p + 48, p + 96, p + 112);
}

/// The 2x2 transform of 4:2:0 chroma with the scaling of lossy coding.
fn dct2x2dn_enc(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    for p in [pa, pb, pc, pd] {
        b[p] >>= 1;
    }
    dct2x2dn(b, pa, pb, pc, pd);
}

fn hst(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    let (mut a, mut bb, mut d, mut c) = (b[pa], b[pb], b[pc], b[pd]);
    a += c;
    bb -= d;
    c = ((a - bb) >> 1) - c;
    d += bb >> 1;
    bb += c;
    a -= (d * 3 + 4) >> 3;
    (b[pa], b[pb], b[pc], b[pd]) = (a, bb, c, d);
}

fn hst1(b: &mut [i32], pa: usize, pd: usize) {
    let (mut a, mut d) = (b[pa], b[pd]);
    d -= a >> 7;
    d += a >> 10;
    d -= (a * 3) >> 4;
    a -= (d * 3) >> 3;
    d = (a >> 1) - d;
    a -= d;
    (b[pa], b[pd]) = (a, d);
}

fn hst1_edge(a: &mut i32, d: &mut i32) {
    *d = -*d;
    *a -= *d;
    *d += *a >> 1;
    *a -= (*d * 3 + 4) >> 3;
    *d -= *a >> 7;
    *d += *a >> 10;
    *d -= (*a * 3) >> 4;
    *a -= (*d * 3) >> 3;
    *d = (*a >> 1) - *d;
    *a -= *d;
}

/// The 4-point pre-filter along picture edges.
fn pre4(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    let (mut a, mut bb, mut c, mut d) = (b[pa], b[pb], b[pc], b[pd]);
    a += d;
    bb += c;
    d -= (a + 1) >> 1;
    c -= (bb + 1) >> 1;
    d -= (c + 1) >> 1;
    c += (d + 1) >> 1;
    hst1_edge(&mut a, &mut d);
    hst1_edge(&mut bb, &mut c);
    d += (a + 1) >> 1;
    c += (bb + 1) >> 1;
    a -= d;
    bb -= c;
    (b[pa], b[pb], b[pc], b[pd]) = (a, bb, c, d);
}

/// The 4x4 pre-filter over the corner where four blocks meet.
fn pre4x4_split(b: &mut [i32], p0: usize, p1: usize, offset: usize) {
    let p2 = p0 + 72 - offset;
    let p3 = p1 + 64 - offset;
    let (p0, p1) = (p0 + 12, p1 + 4);
    for i in 0..4 {
        hst(b, p0 + i, p2 + i, p1 + i, p3 + i);
    }
    for i in 0..4 {
        hst1(b, p0 + i, p3 + i);
    }
    rotate1(b, p1 + 2, p1 + 3);
    rotate1(b, p1, p1 + 1);
    rotate1(b, p2 + 1, p2 + 3);
    rotate1(b, p2, p2 + 2);
    fwd_odd_odd_pre(b, p3, p3 + 1, p3 + 2, p3 + 3);
    for i in 0..4 {
        dct2x2dn(b, p0 + i, p2 + i, p1 + i, p3 + i);
    }
}

fn pre4x4(b: &mut [i32], p: usize, offset: usize) {
    pre4x4_split(b, p, p + 16, offset);
}

/// Transforms what macroblock (`col`, `row`) of the plane completes.
pub(super) fn forward(p: &mut Plane) {
    let (left, right) = (p.col == 0, p.col == p.mb_w);
    let (top, bottom) = (p.row == 0, p.row == p.mb_h);
    let overlap = p.overlap != 0;
    let scaled = p.scaled;
    let chroma420 = p.cf == YUV_420;
    let planes = if chroma420 { 1 } else { p.channels };
    for i in 0..planes {
        let (p0, p1) = pointers(p, i);
        let b = &mut p.buf[i][..];
        if overlap {
            if top && left {
                pre4(b, p1, p1 + 1, p1 + 2, p1 + 3);
            }
            if top && right {
                pre4(b, at!(p1, -59), at!(p1, -60), at!(p1, -57), at!(p1, -58));
            }
            if bottom && left {
                pre4(b, p0 + 58, p0 + 59, p0 + 56, p0 + 57);
            }
            if bottom && right {
                pre4(b, at!(p0, -1), at!(p0, -2), at!(p0, -3), at!(p0, -4));
            }
            if !right && !bottom {
                let mut j: isize = if left { 0 } else { -64 };
                while j < 192 {
                    if top {
                        pre4(b, at!(p1, j + 5), at!(p1, j + 4), at!(p1, j + 64), at!(p1, j + 65));
                        pre4(b, at!(p1, j + 7), at!(p1, j + 6), at!(p1, j + 66), at!(p1, j + 67));
                    } else {
                        pre4x4_split(b, at!(p0, 48 + j), at!(p1, j), 0);
                    }
                    j += 64;
                }
                if left {
                    if !top {
                        pre4(b, p0 + 58, p0 + 56, p1, p1 + 2);
                        pre4(b, p0 + 59, p0 + 57, p1 + 1, p1 + 3);
                    }
                    for j in [-64isize, -48, -32] {
                        pre4(b, at!(p1, j + 74), at!(p1, j + 72), at!(p1, j + 80), at!(p1, j + 82));
                        pre4(b, at!(p1, j + 75), at!(p1, j + 73), at!(p1, j + 81), at!(p1, j + 83));
                    }
                } else {
                    for j in [-64isize, -48, -32] {
                        pre4x4(b, at!(p1, j), 0);
                    }
                }
                for k in [0, 16, 32, 64, 80, 96, 128, 144, 160] {
                    pre4x4(b, p1 + k, 0);
                }
            }
            if bottom {
                let mut j: isize = if left { 48 } else { -16 };
                while j < if right { -16 } else { 240 } {
                    pre4(b, at!(p0, j + 15), at!(p0, j + 14), at!(p0, j + 74), at!(p0, j + 75));
                    pre4(b, at!(p0, j + 13), at!(p0, j + 12), at!(p0, j + 72), at!(p0, j + 73));
                    j += 64;
                }
            }
            if right && !bottom {
                if !top {
                    pre4(b, at!(p0, -1), at!(p0, -3), at!(p1, -59), at!(p1, -57));
                    pre4(b, at!(p0, -2), at!(p0, -4), at!(p1, -60), at!(p1, -58));
                }
                for j in [-64isize, -48, -32] {
                    pre4(b, at!(p1, j + 15), at!(p1, j + 13), at!(p1, j + 21), at!(p1, j + 23));
                    pre4(b, at!(p1, j + 14), at!(p1, j + 12), at!(p1, j + 20), at!(p1, j + 22));
                }
            }
        }
        if !top {
            let mut j: isize = if left { 48 } else { -16 };
            while j < if right { 48 } else { 240 } {
                dct4x4_stage1(b, at!(p0, j));
                j += 64;
            }
        }
        if !bottom {
            let mut j: isize = if left { 0 } else { -64 };
            while j < if right { 0 } else { 192 } {
                for k in [0, 16, 32] {
                    dct4x4_stage1(b, at!(p1, j + k));
                }
                j += 64;
            }
        }
        if !top && !left {
            let q = at!(p0, -256);
            if scaled && i != 0 {
                for k in (0..256).step_by(16) {
                    b[q + k] >>= 1;
                }
            }
            dct4x4_stage2(b, q);
        }
    }
    if !chroma420 {
        return;
    }
    for i in 1..3 {
        let (p0, p1) = pointers(p, i);
        let b = &mut p.buf[i][..];
        if overlap {
            if top && left {
                pre4(b, p1, p1 + 1, p1 + 2, p1 + 3);
            }
            if top && right {
                pre4(b, at!(p1, -27), at!(p1, -28), at!(p1, -25), at!(p1, -26));
            }
            if bottom && left {
                pre4(b, p0 + 26, p0 + 27, p0 + 24, p0 + 25);
            }
            if bottom && right {
                pre4(b, at!(p0, -1), at!(p0, -2), at!(p0, -3), at!(p0, -4));
            }
            if !right && !bottom {
                let mut j: isize = if left { 0 } else { -32 };
                while j < 32 {
                    if top {
                        pre4(b, at!(p1, j + 5), at!(p1, j + 4), at!(p1, j + 32), at!(p1, j + 33));
                        pre4(b, at!(p1, j + 7), at!(p1, j + 6), at!(p1, j + 34), at!(p1, j + 35));
                    } else {
                        pre4x4_split(b, at!(p0, 16 + j), at!(p1, j), 32);
                    }
                    j += 32;
                }
                if left {
                    if !top {
                        pre4(b, p0 + 26, p0 + 24, p1, p1 + 2);
                        pre4(b, p0 + 27, p0 + 25, p1 + 1, p1 + 3);
                    }
                    pre4(b, p1 + 10, p1 + 8, p1 + 16, p1 + 18);
                    pre4(b, p1 + 11, p1 + 9, p1 + 17, p1 + 19);
                } else {
                    pre4x4(b, at!(p1, -32), 32);
                }
                pre4x4(b, p1, 32);
            }
            if bottom {
                let mut j: isize = if left { 16 } else { -16 };
                while j < if right { -16 } else { 32 } {
                    pre4(b, at!(p0, j + 15), at!(p0, j + 14), at!(p0, j + 42), at!(p0, j + 43));
                    pre4(b, at!(p0, j + 13), at!(p0, j + 12), at!(p0, j + 40), at!(p0, j + 41));
                    j += 32;
                }
            }
            if right && !bottom {
                if !top {
                    pre4(b, at!(p0, -1), at!(p0, -3), at!(p1, -27), at!(p1, -25));
                    pre4(b, at!(p0, -2), at!(p0, -4), at!(p1, -28), at!(p1, -26));
                }
                pre4(b, at!(p1, -17), at!(p1, -19), at!(p1, -11), at!(p1, -9));
                pre4(b, at!(p1, -18), at!(p1, -20), at!(p1, -12), at!(p1, -10));
            }
        }
        if !top {
            let mut j: isize = if left { 16 } else { -16 };
            while j < if right { 16 } else { 48 } {
                dct4x4_stage1(b, at!(p0, j));
                j += 32;
            }
        }
        if !bottom {
            let mut j: isize = if left { 0 } else { -32 };
            while j < if right { 0 } else { 32 } {
                dct4x4_stage1(b, at!(p1, j));
                j += 32;
            }
        }
        if !top && !left {
            let (a, bb, c, d) = (at!(p0, -64), at!(p0, -32), at!(p0, -48), at!(p0, -16));
            if scaled {
                dct2x2dn_enc(b, a, bb, c, d);
            } else {
                dct2x2dn(b, a, bb, c, d);
            }
        }
    }
}
