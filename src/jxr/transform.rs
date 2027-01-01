//! The inverse lapped transform: two levels of 4x4 core transforms, each
//! followed by the overlap filter across block edges. It runs one
//! macroblock behind the entropy decoding, on the rows held by the plane:
//! `p0` points at the macroblock of the earlier row, `p1` at the current one.

use super::decode::{Plane, YUV_420, YUV_422};

/// State of the hard tile edge tracking, kept between macroblocks.
#[derive(Clone, Default)]
pub(super) struct TransformState {
    pub hard: bool,
    mb_y: usize,
    tile_x: usize,
    tile_y: usize,
    vert: bool,
    hori: bool,
    one_left: bool,
    one_right: bool,
    pred_before: [[i32; 2]; 2],
    pred_after: [[i32; 2]; 2],
}

impl TransformState {
    pub fn new(hard: bool) -> Self {
        TransformState { hard, ..Default::default() }
    }
}

macro_rules! at {
    ($base:expr, $off:expr) => {
        ($base as isize + ($off) as isize) as usize
    };
}

fn irotate1(b: &mut [i32], x: usize, y: usize) {
    b[x] = b[x].wrapping_sub(b[y].wrapping_add(1) >> 1);
    b[y] = b[y].wrapping_add(b[x].wrapping_add(1) >> 1);
}

fn irotate2(a: &mut i64, b: &mut i64) {
    *a -= (*b * 3 + 4) >> 3;
    *b += (*a * 3 + 4) >> 3;
}

pub(super) fn dct2x2dn(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    let (mut a, mut bb, cc, mut d) = (b[pa] as i64, b[pb] as i64, b[pc] as i64, b[pd] as i64);
    a += d;
    bb -= cc;
    let t = (a - bb) >> 1;
    let c = t - d;
    d = t - cc;
    a -= d;
    bb += c;
    (b[pa], b[pb], b[pc], b[pd]) = (a as i32, bb as i32, c as i32, d as i32);
}

pub(super) fn dct2x2up(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    let (mut a, mut bb, cc, mut d) = (b[pa] as i64, b[pb] as i64, b[pc] as i64, b[pd] as i64);
    a += d;
    bb -= cc;
    let t = (a - bb + 1) >> 1;
    let c = t - d;
    d = t - cc;
    a -= d;
    bb += c;
    (b[pa], b[pb], b[pc], b[pd]) = (a as i32, bb as i32, c as i32, d as i32);
}

fn dct2x2dn_dec(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    dct2x2dn(b, pa, pb, pc, pd);
    for i in [pa, pb, pc, pd] {
        b[i] = b[i].wrapping_mul(2);
    }
}

fn inv_odd(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    let (mut a, mut bb, mut c, mut d) = (b[pa] as i64, b[pb] as i64, b[pc] as i64, b[pd] as i64);
    bb += d;
    a -= c;
    d -= bb >> 1;
    c += (a + 1) >> 1;
    irotate2(&mut a, &mut bb);
    irotate2(&mut c, &mut d);
    c -= (bb + 1) >> 1;
    d = ((a + 1) >> 1) - d;
    bb += c;
    a -= d;
    (b[pa], b[pb], b[pc], b[pd]) = (a as i32, bb as i32, c as i32, d as i32);
}

fn inv_odd_odd(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    let (mut a, mut bb, mut c, mut d) = (b[pa] as i64, b[pb] as i64, b[pc] as i64, b[pd] as i64);
    d += a;
    c -= bb;
    let t1 = d >> 1;
    a -= t1;
    let t2 = c >> 1;
    bb += t2;
    a -= (bb * 3 + 3) >> 3;
    bb += (a * 3 + 3) >> 2;
    a -= (bb * 3 + 4) >> 3;
    bb -= t2;
    a += t1;
    c += bb;
    d -= a;
    (b[pa], b[pb], b[pc], b[pd]) = (a as i32, (-bb) as i32, (-c) as i32, d as i32);
}

fn inv_odd_odd_post(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    let (mut a, mut bb, mut c, mut d) = (b[pa] as i64, b[pb] as i64, b[pc] as i64, b[pd] as i64);
    d += a;
    c -= bb;
    let t1 = d >> 1;
    a -= t1;
    let t2 = c >> 1;
    bb += t2;
    a -= (bb * 3 + 6) >> 3;
    bb += (a * 3 + 2) >> 2;
    a -= (bb * 3 + 4) >> 3;
    bb -= t2;
    a += t1;
    c += bb;
    d -= a;
    (b[pa], b[pb], b[pc], b[pd]) = (a as i32, bb as i32, c as i32, d as i32);
}

pub(super) fn idct4x4_stage1(b: &mut [i32], p: usize) {
    dct2x2up(b, p, p + 1, p + 2, p + 3);
    inv_odd(b, p + 5, p + 4, p + 7, p + 6);
    inv_odd(b, p + 10, p + 8, p + 11, p + 9);
    inv_odd_odd(b, p + 15, p + 14, p + 13, p + 12);
    for i in 0..4 {
        dct2x2dn(b, p + i, p + 4 + i, p + 8 + i, p + 12 + i);
    }
}

pub(super) fn idct4x4_stage2(b: &mut [i32], p: usize) {
    inv_odd(b, p + 32, p + 48, p + 96, p + 112);
    inv_odd(b, p + 128, p + 192, p + 144, p + 208);
    inv_odd_odd(b, p + 160, p + 224, p + 176, p + 240);
    dct2x2up(b, p, p + 64, p + 16, p + 80);
    dct2x2dn(b, p, p + 192, p + 48, p + 240);
    dct2x2dn(b, p + 64, p + 128, p + 112, p + 176);
    dct2x2dn(b, p + 16, p + 208, p + 32, p + 224);
    dct2x2dn(b, p + 80, p + 144, p + 96, p + 160);
}

fn normalize(b: &mut [i32], p: usize, chroma: bool) {
    if chroma {
        for i in (0..256).step_by(16) {
            b[p + i] = b[p + i].wrapping_mul(2);
        }
    }
}

fn post2(b: &mut [i32], pa: usize, pb: usize) {
    let (mut a, mut bb) = (b[pa] as i64, b[pb] as i64);
    bb += (a + 4) >> 3;
    a += (bb + 2) >> 2;
    bb += (a + 4) >> 3;
    (b[pa], b[pb]) = (a as i32, bb as i32);
}

fn post2_alt(b: &mut [i32], pa: usize, pb: usize) {
    let (mut a, mut bb) = (b[pa] as i64, b[pb] as i64);
    bb += (a + 2) >> 2;
    a += (bb + 1) >> 1;
    a += bb >> 5;
    a += bb >> 9;
    a += bb >> 13;
    bb += (a + 2) >> 2;
    (b[pa], b[pb]) = (a as i32, bb as i32);
}

fn post2x2(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize, alt: bool) {
    let (mut a, mut bb, mut c, mut d) = (b[pa] as i64, b[pb] as i64, b[pc] as i64, b[pd] as i64);
    a += d;
    bb += c;
    d -= (a + 1) >> 1;
    c -= (bb + 1) >> 1;
    bb += (a + 2) >> 2;
    a += (bb + 1) >> 1;
    if alt {
        a += bb >> 5;
        a += bb >> 9;
        a += bb >> 13;
    }
    bb += (a + 2) >> 2;
    d += (a + 1) >> 1;
    c += (bb + 1) >> 1;
    a -= d;
    bb -= c;
    (b[pa], b[pb], b[pc], b[pd]) = (a as i32, bb as i32, c as i32, d as i32);
}

fn post4(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    let (mut a, mut bb, mut c, mut d) = (b[pa] as i64, b[pb] as i64, b[pc] as i64, b[pd] as i64);
    a += d;
    bb += c;
    d -= (a + 1) >> 1;
    c -= (bb + 1) >> 1;
    c -= (d + 1) >> 1;
    d += (c + 1) >> 1;
    d += (a + 1) >> 1;
    c += (bb + 1) >> 1;
    a -= d - ((d * 3 + 16) >> 5);
    bb -= c - ((c * 3 + 16) >> 5);
    d += (a * 3 + 8) >> 4;
    c += (bb * 3 + 8) >> 4;
    a += (d * 3 + 16) >> 5;
    bb += (c * 3 + 16) >> 5;
    (b[pa], b[pb], b[pc], b[pd]) = (a as i32, bb as i32, c as i32, d as i32);
}

fn hst1_edge(a: &mut i64, d: &mut i64) {
    *a += *d;
    *d = (*a >> 1) - *d;
    *a += (*d * 3) >> 3;
    *d += (*a * 3) >> 4;
    *d += *a >> 7;
    *d -= *a >> 10;
    *a += (*d * 3 + 4) >> 3;
    *d -= *a >> 1;
    *a += *d;
    *d = -*d;
}

fn post4_alt(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    let (mut a, mut bb, mut c, mut d) = (b[pa] as i64, b[pb] as i64, b[pc] as i64, b[pd] as i64);
    a += d;
    bb += c;
    d -= (a + 1) >> 1;
    c -= (bb + 1) >> 1;
    hst1_edge(&mut a, &mut d);
    hst1_edge(&mut bb, &mut c);
    c -= (d + 1) >> 1;
    d += (c + 1) >> 1;
    d += (a + 1) >> 1;
    c += (bb + 1) >> 1;
    a -= d;
    bb -= c;
    (b[pa], b[pb], b[pc], b[pd]) = (a as i32, bb as i32, c as i32, d as i32);
}

fn hst1(b: &mut [i32], pa: usize, pd: usize, alt: bool) {
    let (mut a, mut d) = (b[pa] as i64, b[pd] as i64);
    a += d;
    d = (a >> 1) - d;
    a += (d * 3) >> 3;
    d += (a * 3) >> 4;
    if alt {
        d += a >> 7;
        d -= a >> 10;
    }
    (b[pa], b[pd]) = (a as i32, d as i32);
}

fn hst(b: &mut [i32], pa: usize, pb: usize, pc: usize, pd: usize) {
    let (mut a, mut bb, mut c, mut d) = (b[pa] as i64, b[pb] as i64, b[pc] as i64, b[pd] as i64);
    bb -= c;
    a += (d * 3 + 4) >> 3;
    d -= bb >> 1;
    c = ((a - bb) >> 1) - c;
    b[pc] = d as i32;
    b[pd] = c as i32;
    b[pa] = (a - c) as i32;
    b[pb] = (bb + d) as i32;
}

fn clip_dcl(dcl: i64, alt: i64) -> i64 {
    if dcl > 0 {
        if alt > 0 { dcl.min(alt) } else { 0 }
    } else if dcl < 0 {
        if alt < 0 { dcl.max(alt) } else { 0 }
    } else {
        0
    }
}

/// The 4x4 overlap filter on the pixels around a block corner: two rows
/// from `p0`'s blocks and two from `p1`'s.
fn post4x4_stage1_split(b: &mut [i32], p0: usize, p1: usize, offset: isize, hpqp: i32, hp_absent: bool, alt: bool) {
    let p2 = at!(p0, 72 - offset);
    let p3 = at!(p1, 64 - offset);
    let p0 = p0 + 12;
    let p1 = p1 + 4;
    for i in 0..4 {
        dct2x2dn(b, p0 + i, p2 + i, p1 + i, p3 + i);
    }
    inv_odd_odd_post(b, p3, p3 + 1, p3 + 2, p3 + 3);
    irotate1(b, p1 + 2, p1 + 3);
    irotate1(b, p1, p1 + 1);
    irotate1(b, p2 + 1, p2 + 3);
    irotate1(b, p2, p2 + 2);
    for i in 0..4 {
        hst1(b, p0 + i, p3 + i, alt);
    }
    for i in 0..4 {
        hst(b, p0 + i, p2 + i, p1 + i, p3 + i);
    }
    if alt {
        return;
    }
    for i in 0..4 {
        let [v0, v1, v2, v3] = [p0, p1, p2, p3].map(|q| b[q + i] as i64);
        let tmp = (v0 + v1 + v2 + v3) >> 1;
        let mut dcl = (tmp * 595 + 65536) >> 17;
        if (dcl.abs() < hpqp as i64 && hpqp > 20) || hp_absent {
            let alt_dcl = (v0 - v1 - v2 + v3) >> 1;
            dcl = clip_dcl(dcl, alt_dcl) >> 1;
            b[p0 + i] = (v0 - dcl) as i32;
            b[p3 + i] = (v3 - dcl) as i32;
            b[p2 + i] = (v2 + dcl) as i32;
            b[p1 + i] = (v1 + dcl) as i32;
        }
    }
}

fn post4x4_stage1(b: &mut [i32], p: usize, offset: isize, hpqp: i32, hp_absent: bool, alt: bool) {
    post4x4_stage1_split(b, p, p + 16, offset, hpqp, hp_absent, alt);
}

fn post4x4_stage2_split(b: &mut [i32], p0: usize, p1: usize, alt: bool) {
    let a = |o: isize| at!(p0, o);
    let c = |o: isize| at!(p1, o);
    dct2x2dn(b, a(-96), a(96), c(-112), c(80));
    dct2x2dn(b, a(-32), a(32), c(-48), c(16));
    dct2x2dn(b, a(-80), a(112), c(-128), c(64));
    dct2x2dn(b, a(-16), a(48), c(-64), c(0));
    inv_odd_odd_post(b, c(0), c(64), c(16), c(80));
    irotate1(b, a(48), a(32));
    irotate1(b, a(112), a(96));
    irotate1(b, c(-64), c(-128));
    irotate1(b, c(-48), c(-112));
    hst1(b, a(-96), c(80), alt);
    hst1(b, a(-32), c(16), alt);
    hst1(b, a(-80), c(64), alt);
    hst1(b, a(-16), c(0), alt);
    hst(b, a(-96), c(-112), a(96), c(80));
    hst(b, a(-32), c(-48), a(32), c(16));
    hst(b, a(-80), c(-128), a(112), c(64));
    hst(b, a(-16), c(-64), a(48), c(0));
}

/// Transforms what macroblock (`col`, `row`) completes; `col` and `row`
/// run one past the last macroblock.
pub(super) fn inverse(p: &mut Plane) {
    if p.subversion == 0 {
        inverse_original(p);
    } else {
        inverse_altered(p);
    }
}

struct Edges {
    left: bool,
    right: bool,
    top: bool,
    bottom: bool,
}

fn edges(p: &Plane) -> Edges {
    Edges { left: p.col == 0, right: p.col == p.mb_w, top: p.row == 0, bottom: p.row == p.mb_h }
}

pub(super) fn pointers(p: &Plane, ch: usize) -> (usize, usize) {
    let (a0, a1) = p.halves(ch);
    let s = p.stride(ch) * p.col;
    (a0 + s, a1 + s)
}

fn inverse_original(p: &mut Plane) {
    let e = edges(p);
    let (left, right, top, bottom) = (e.left, e.right, e.top, e.bottom);
    let (tb, lr) = (top || bottom, left || right);
    let br = bottom || right;
    let cf = p.cf;
    let overlap = p.overlap;
    let planes = if cf == YUV_420 || cf == YUV_422 { 1 } else { p.channels };
    let hp_absent = p.hp_absent();
    for i in 0..planes {
        let hpqp = if hp_absent { 255 } else { p.hp_qp(i) };
        let (p0, p1) = pointers(p, i);
        let scaled = p.scaled;
        let b = &mut p.buf[i][..];
        if !br {
            idct4x4_stage2(b, p1);
            if scaled {
                normalize(b, p1, i != 0);
            }
        }
        if overlap == 2 {
            if lr && !tb {
                let j: isize = if left { 0 } else { -128 };
                post4(b, at!(p0, j + 32), at!(p0, j + 48), at!(p1, j), at!(p1, j + 16));
                post4(b, at!(p0, j + 96), at!(p0, j + 112), at!(p1, j + 64), at!(p1, j + 80));
            }
            if !lr {
                if tb {
                    let q = if top { p1 } else { p0 + 32 };
                    post4(b, at!(q, -128), at!(q, -64), q, q + 64);
                    post4(b, at!(q, -112), at!(q, -48), q + 16, q + 80);
                } else {
                    post4x4_stage2_split(b, p0, p1, false);
                }
            }
        }
        if !top {
            let mut j: isize = if left { 32 } else { -96 };
            while j < if right { 32 } else { 160 } {
                idct4x4_stage1(b, at!(p0, j));
                idct4x4_stage1(b, at!(p0, j + 16));
                j += 64;
            }
        }
        if !bottom {
            let mut j: isize = if left { 0 } else { -128 };
            while j < if right { 0 } else { 128 } {
                idct4x4_stage1(b, at!(p1, j));
                idct4x4_stage1(b, at!(p1, j + 16));
                j += 64;
            }
        }
        if overlap != 0 {
            if lr {
                let j: isize = if left { 10 } else { -64 + 14 };
                if !top {
                    let q = at!(p0, 16 + j);
                    post4(b, q, at!(q, -2), q + 6, q + 8);
                    post4(b, q + 1, at!(q, -1), q + 7, q + 9);
                    post4(b, q + 16, q + 14, q + 22, q + 24);
                    post4(b, q + 17, q + 15, q + 23, q + 25);
                }
                if !bottom {
                    let q = at!(p1, j);
                    post4(b, q, at!(q, -2), q + 6, q + 8);
                    post4(b, q + 1, at!(q, -1), q + 7, q + 9);
                }
                if !tb {
                    post4(b, at!(p0, 48 + j), at!(p0, 48 + j - 2), at!(p1, j - 10), at!(p1, j - 8));
                    post4(b, at!(p0, 48 + j + 1), at!(p0, 48 + j - 1), at!(p1, j - 9), at!(p1, j - 7));
                }
            }
            let mut j: isize = if left { 0 } else { -192 };
            let end: isize = if right { -64 } else { 64 };
            while j < end {
                if top {
                    let q = at!(p1, j);
                    post4(b, q + 5, q + 4, q + 64, q + 65);
                    post4(b, q + 7, q + 6, q + 66, q + 67);
                    post4x4_stage1(b, at!(p1, j), 0, hpqp, hp_absent, false);
                } else if bottom {
                    post4x4_stage1(b, at!(p0, 16 + j), 0, hpqp, hp_absent, false);
                    post4x4_stage1(b, at!(p0, 32 + j), 0, hpqp, hp_absent, false);
                    let q = at!(p0, 48 + j);
                    post4(b, q + 15, q + 14, q + 74, q + 75);
                    post4(b, q + 13, q + 12, q + 72, q + 73);
                } else {
                    post4x4_stage1(b, at!(p0, 16 + j), 0, hpqp, hp_absent, false);
                    post4x4_stage1(b, at!(p0, 32 + j), 0, hpqp, hp_absent, false);
                    post4x4_stage1_split(b, at!(p0, 48 + j), at!(p1, j), 0, hpqp, hp_absent, false);
                    post4x4_stage1(b, at!(p1, j), 0, hpqp, hp_absent, false);
                }
                j += 64;
            }
        }
    }
    if cf == YUV_420 {
        for i in 0..2 {
            let hpqp = if hp_absent { 255 } else { p.hp_qp(i) };
            let (p0, p1) = pointers(p, 1 + i);
            let scaled = p.scaled;
            let b = &mut p.buf[1 + i][..];
            if !br {
                if scaled {
                    dct2x2dn_dec(b, p1, p1 + 32, p1 + 16, p1 + 48);
                } else {
                    dct2x2dn(b, p1, p1 + 32, p1 + 16, p1 + 48);
                }
            }
            if overlap == 2 {
                if lr && !tb {
                    let j: isize = if left { 0 } else { -32 };
                    post2(b, at!(p0, j + 16), at!(p1, j));
                }
                if !lr {
                    if tb {
                        let q = if top { p1 } else { p0 + 16 };
                        post2(b, at!(q, -32), q);
                    } else {
                        post2x2(b, at!(p0, -16), p0 + 16, at!(p1, -32), p1, false);
                    }
                }
            }
            if !top {
                let mut j: isize = if left { 16 } else { -16 };
                while j < if right { 16 } else { 48 } {
                    idct4x4_stage1(b, at!(p0, j));
                    j += 32;
                }
            }
            if !bottom {
                let mut j: isize = if left { 0 } else { -32 };
                while j < if right { 0 } else { 32 } {
                    idct4x4_stage1(b, at!(p1, j));
                    j += 32;
                }
            }
            if overlap != 0 {
                if !left && !top {
                    let mut j: isize = -48;
                    while j < if right { -16 } else { 16 } {
                        if bottom {
                            let q = at!(p0, j);
                            post4(b, q + 15, q + 14, q + 42, q + 43);
                            post4(b, q + 13, q + 12, q + 40, q + 41);
                        } else {
                            post4x4_stage1_split(b, at!(p0, j), at!(p1, j - 16), 32, hpqp, hp_absent, false);
                        }
                        j += 32;
                    }
                    if right {
                        if !bottom {
                            post4(b, at!(p0, -2), at!(p0, -4), at!(p1, -28), at!(p1, -26));
                            post4(b, at!(p0, -1), at!(p0, -3), at!(p1, -27), at!(p1, -25));
                        }
                        post4(b, at!(p0, -18), at!(p0, -20), at!(p0, -12), at!(p0, -10));
                        post4(b, at!(p0, -17), at!(p0, -19), at!(p0, -11), at!(p0, -9));
                    } else {
                        post4x4_stage1(b, at!(p0, -32), 32, hpqp, hp_absent, false);
                    }
                    post4x4_stage1(b, at!(p0, -64), 32, hpqp, hp_absent, false);
                } else if top {
                    let mut j: isize = if left { 0 } else { -64 };
                    while j < if right { -32 } else { 0 } {
                        let q = at!(p1, j + 4);
                        post4(b, q + 1, q, q + 28, q + 29);
                        post4(b, q + 3, q + 2, q + 30, q + 31);
                        j += 32;
                    }
                } else if left {
                    if !bottom {
                        post4(b, p0 + 26, p0 + 24, p1, p1 + 2);
                        post4(b, p0 + 27, p0 + 25, p1 + 1, p1 + 3);
                    }
                    post4(b, p0 + 10, p0 + 8, p0 + 16, p0 + 18);
                    post4(b, p0 + 11, p0 + 9, p0 + 17, p0 + 19);
                }
            }
        }
    }
    if cf == YUV_422 {
        for i in 0..2 {
            let hpqp = if hp_absent { 255 } else { p.hp_qp(i) };
            let (p0, p1) = pointers(p, 1 + i);
            let scaled = p.scaled;
            let b = &mut p.buf[1 + i][..];
            if !br {
                b[p1] = b[p1].wrapping_sub(b[p1 + 32].wrapping_add(1) >> 1);
                b[p1 + 32] = b[p1 + 32].wrapping_add(b[p1]);
                if scaled {
                    dct2x2dn_dec(b, p1, p1 + 64, p1 + 16, p1 + 80);
                    dct2x2dn_dec(b, p1 + 32, p1 + 96, p1 + 48, p1 + 112);
                } else {
                    dct2x2dn(b, p1, p1 + 64, p1 + 16, p1 + 80);
                    dct2x2dn(b, p1 + 32, p1 + 96, p1 + 48, p1 + 112);
                }
            }
            if overlap == 2 {
                if !bottom {
                    if lr {
                        if !top {
                            let j: isize = if left { 0 } else { -64 };
                            post2(b, at!(p0, 48 + j), at!(p1, j));
                        }
                        let j: isize = if left { 16 } else { -48 };
                        post2(b, at!(p1, j), at!(p1, j + 16));
                    } else {
                        if top {
                            post2(b, at!(p1, -64), p1);
                        } else {
                            post2x2(b, at!(p0, -16), p0 + 48, at!(p1, -64), p1, false);
                        }
                        post2x2(b, at!(p1, -48), p1 + 16, at!(p1, -32), p1 + 32, false);
                    }
                } else if !lr {
                    post2(b, at!(p0, -16), p0 + 48);
                }
            }
            if !top {
                let mut j: isize = if left { 48 } else { -16 };
                while j < if right { 48 } else { 112 } {
                    idct4x4_stage1(b, at!(p0, j));
                    j += 64;
                }
            }
            if !bottom {
                let mut j: isize = if left { 0 } else { -64 };
                while j < if right { 0 } else { 64 } {
                    idct4x4_stage1(b, at!(p1, j));
                    idct4x4_stage1(b, at!(p1, j + 16));
                    idct4x4_stage1(b, at!(p1, j + 32));
                    j += 64;
                }
            }
            if overlap != 0 {
                let (js, je): (isize, isize) = (if left { 0 } else { -128 }, if right { -64 } else { 0 });
                if !top {
                    if lr {
                        let q = at!(p0, if left { 32 + 10 } else { -32 + 14 });
                        post4(b, q, at!(q, -2), q + 6, q + 8);
                        post4(b, q + 1, at!(q, -1), q + 7, q + 9);
                    }
                    let mut j = js;
                    while j < je {
                        post4x4_stage1(b, at!(p0, j + 32), 0, hpqp, hp_absent, false);
                        j += 64;
                    }
                }
                if !bottom {
                    if lr {
                        let mut q = at!(p1, if left { 10 } else { -64 + 14 });
                        for _ in 0..2 {
                            post4(b, q, at!(q, -2), q + 6, q + 8);
                            post4(b, q + 1, at!(q, -1), q + 7, q + 9);
                            q += 16;
                        }
                    }
                    let mut j = js;
                    while j < je {
                        post4x4_stage1(b, at!(p1, j), 0, hpqp, hp_absent, false);
                        post4x4_stage1(b, at!(p1, j + 16), 0, hpqp, hp_absent, false);
                        j += 64;
                    }
                }
                if tb {
                    let q = if top { p1 + 5 } else { p0 + 48 + 13 };
                    let mut j = js;
                    while j < je {
                        post4(b, at!(q, j), at!(q, j - 1), at!(q, j + 59), at!(q, j + 60));
                        post4(b, at!(q, j + 2), at!(q, j + 1), at!(q, j + 61), at!(q, j + 62));
                        j += 64;
                    }
                } else {
                    if lr {
                        let j: isize = if left { 0 } else { -64 + 4 };
                        post4(b, at!(p0, j + 58), at!(p0, j + 56), at!(p1, j), at!(p1, j + 2));
                        post4(b, at!(p0, j + 59), at!(p0, j + 57), at!(p1, j + 1), at!(p1, j + 3));
                    }
                    let mut j = js;
                    while j < je {
                        post4x4_stage1_split(b, at!(p0, j + 48), at!(p1, j), 0, hpqp, hp_absent, false);
                        j += 64;
                    }
                }
            }
        }
    }
}

/// Tracks hard tile edges as macroblocks go by.
fn hard_edges(p: &mut Plane) {
    let (col, row) = (p.col, p.row);
    let nh = p.tile_y.len() - 1;
    let nv = p.tile_x.len() - 1;
    let t = &mut p.transform;
    if t.hard {
        if col == 0 {
            t.vert = false;
            t.tile_y = 0;
        }
        t.one_left = false;
        t.one_right = false;
        if t.tile_y > 0 && t.tile_y <= nh && col.wrapping_sub(1) == p.tile_y[t.tile_y] as usize {
            t.one_right = true;
        }
        if t.tile_y < nh && col == p.tile_y[t.tile_y + 1] as usize {
            t.vert = true;
            t.tile_y += 1;
        } else {
            t.vert = false;
        }
        if t.tile_y < nh && col + 1 == p.tile_y[t.tile_y + 1] as usize {
            t.one_left = true;
        }
        if row == 0 {
            t.hori = false;
            t.tile_x = 0;
        } else if t.mb_y != row && t.tile_x < nv && row == p.tile_x[t.tile_x + 1] as usize {
            t.hori = true;
            t.tile_x += 1;
        } else if t.mb_y != row {
            t.hori = false;
        }
    } else {
        t.vert = false;
        t.hori = false;
        t.one_left = false;
        t.one_right = false;
    }
    t.mb_y = row;
}

fn inverse_altered(p: &mut Plane) {
    hard_edges(p);
    let e = edges(p);
    let (left, right, top, bottom) = (e.left, e.right, e.top, e.bottom);
    let (tb, lr) = (top || bottom, left || right);
    let br = bottom || right;
    let left_adj = p.col == 1;
    let right_adj = p.col + 1 == p.mb_w;
    let t = p.transform.clone();
    let (vtb, htb, one_left, one_right) = (t.vert, t.hori, t.one_left, t.one_right);
    let cf = p.cf;
    let overlap = p.overlap;
    let planes = if cf == YUV_420 || cf == YUV_422 { 1 } else { p.channels };
    for i in 0..planes {
        let (p0, p1) = pointers(p, i);
        let scaled = p.scaled;
        let b = &mut p.buf[i][..];
        if !br {
            idct4x4_stage2(b, p1);
            if scaled {
                normalize(b, p1, i != 0);
            }
        }
        if overlap == 2 {
            if (top || htb) && (left || vtb) {
                post4_alt(b, p1, p1 + 64, p1 + 16, p1 + 80);
            }
            if (top || htb) && (right || vtb) {
                post4_alt(b, at!(p1, -128), at!(p1, -64), at!(p1, -112), at!(p1, -48));
            }
            if (bottom || htb) && (left || vtb) {
                post4_alt(b, p0 + 32, p0 + 96, p0 + 48, p0 + 112);
            }
            if (bottom || htb) && (right || vtb) {
                post4_alt(b, at!(p0, -96), at!(p0, -32), at!(p0, -80), at!(p0, -16));
            }
            if (lr || vtb) && !tb && !htb {
                if left || vtb {
                    post4_alt(b, p0 + 32, p0 + 48, p1, p1 + 16);
                    post4_alt(b, p0 + 96, p0 + 112, p1 + 64, p1 + 80);
                }
                if right || vtb {
                    let j: isize = -128;
                    post4_alt(b, at!(p0, j + 32), at!(p0, j + 48), at!(p1, j), at!(p1, j + 16));
                    post4_alt(b, at!(p0, j + 96), at!(p0, j + 112), at!(p1, j + 64), at!(p1, j + 80));
                }
            }
            if !lr {
                if (tb || htb) && !vtb {
                    if top || htb {
                        let q = p1;
                        post4_alt(b, at!(q, -128), at!(q, -64), q, q + 64);
                        post4_alt(b, at!(q, -112), at!(q, -48), q + 16, q + 80);
                    }
                    if bottom || htb {
                        let q = p0 + 32;
                        post4_alt(b, at!(q, -128), at!(q, -64), q, q + 64);
                        post4_alt(b, at!(q, -112), at!(q, -48), q + 16, q + 80);
                    }
                }
                if !tb && !htb && !vtb {
                    post4x4_stage2_split(b, p0, p1, true);
                }
            }
        }
        if !top {
            let mut j: isize = if left { 32 } else { -96 };
            while j < if right { 32 } else { 160 } {
                idct4x4_stage1(b, at!(p0, j));
                idct4x4_stage1(b, at!(p0, j + 16));
                j += 64;
            }
        }
        if !bottom {
            let mut j: isize = if left { 0 } else { -128 };
            while j < if right { 0 } else { 128 } {
                idct4x4_stage1(b, at!(p1, j));
                idct4x4_stage1(b, at!(p1, j + 16));
                j += 64;
            }
        }
        if overlap != 0 {
            if lr || vtb {
                if (top || htb) && (left || vtb) {
                    post4_alt(b, p1, p1 + 1, p1 + 2, p1 + 3);
                }
                if (top || htb) && (right || vtb) {
                    post4_alt(b, at!(p1, -59), at!(p1, -60), at!(p1, -57), at!(p1, -58));
                }
                if (bottom || htb) && (left || vtb) {
                    post4_alt(b, p0 + 58, p0 + 59, p0 + 56, p0 + 57);
                }
                if (bottom || htb) && (right || vtb) {
                    post4_alt(b, at!(p0, -1), at!(p0, -2), at!(p0, -3), at!(p0, -4));
                }
                let sides: [(bool, isize); 2] = [(left || vtb, 10), (right || vtb, -64 + 14)];
                for (on, j) in sides {
                    if !on {
                        continue;
                    }
                    if !top {
                        let q = at!(p0, 16 + j);
                        post4_alt(b, q, at!(q, -2), q + 6, q + 8);
                        post4_alt(b, q + 1, at!(q, -1), q + 7, q + 9);
                        post4_alt(b, q + 16, q + 14, q + 22, q + 24);
                        post4_alt(b, q + 17, q + 15, q + 23, q + 25);
                    }
                    if !bottom {
                        let q = at!(p1, j);
                        post4_alt(b, q, at!(q, -2), q + 6, q + 8);
                        post4_alt(b, q + 1, at!(q, -1), q + 7, q + 9);
                    }
                    if !tb && !htb {
                        post4_alt(b, at!(p0, 48 + j), at!(p0, 48 + j - 2), at!(p1, j - 10), at!(p1, j - 8));
                        post4_alt(b, at!(p0, 48 + j + 1), at!(p0, 48 + j - 1), at!(p1, j - 9), at!(p1, j - 7));
                    }
                }
            }
            let (js, je): (isize, isize) = (if left { 0 } else { -192 }, if right { -64 } else { 64 });
            if top || htb {
                let mut j = js;
                while j < je {
                    if !vtb || j != -64 {
                        let q = at!(p1, j);
                        post4_alt(b, q + 5, q + 4, q + 64, q + 65);
                        post4_alt(b, q + 7, q + 6, q + 66, q + 67);
                        post4x4_stage1(b, q, 0, 0, false, true);
                    }
                    j += 64;
                }
            }
            if bottom || htb {
                let mut j = js;
                while j < je {
                    if !vtb || j != -64 {
                        post4x4_stage1(b, at!(p0, 16 + j), 0, 0, false, true);
                        post4x4_stage1(b, at!(p0, 32 + j), 0, 0, false, true);
                        let q = at!(p0, 48 + j);
                        post4_alt(b, q + 15, q + 14, q + 74, q + 75);
                        post4_alt(b, q + 13, q + 12, q + 72, q + 73);
                    }
                    j += 64;
                }
            }
            if !top && !bottom && !htb {
                let mut j = js;
                while j < je {
                    if !vtb || j != -64 {
                        post4x4_stage1(b, at!(p0, 16 + j), 0, 0, false, true);
                        post4x4_stage1(b, at!(p0, 32 + j), 0, 0, false, true);
                        post4x4_stage1_split(b, at!(p0, 48 + j), at!(p1, j), 0, 0, false, true);
                        post4x4_stage1(b, at!(p1, j), 0, 0, false, true);
                    }
                    j += 64;
                }
            }
        }
    }
    let left_side = left_adj || one_right;
    let right_side = right_adj || one_left;
    // Columns one macroblock wide get no chroma corner correction, as Windows decodes them.
    let lone = left_side && (right || vtb);
    let lone_picture = lone && p.mb_w == 1;
    if cf == YUV_420 {
        for i in 0..2 {
            let (p0, p1) = pointers(p, 1 + i);
            let scaled = p.scaled;
            let t = &mut p.transform;
            let b = &mut p.buf[1 + i][..];
            if !br {
                if scaled {
                    dct2x2dn_dec(b, p1, p1 + 32, p1 + 16, p1 + 48);
                } else {
                    dct2x2dn(b, p1, p1 + 32, p1 + 16, p1 + 48);
                }
            }
            if overlap == 2 {
                let (th, bh) = (top || htb, bottom || htb);
                if lone_picture {
                    // Windows doubles the left corner of a picture one macroblock wide instead.
                    if th {
                        b[at!(p1, -64)] = b[at!(p1, -64)].wrapping_mul(2);
                    }
                    if bh {
                        b[at!(p0, -64 + 16)] = b[at!(p0, -64 + 16)].wrapping_mul(2);
                    }
                }
                if left_side && th && !lone {
                    let v = b[at!(p1, -64 + 32)];
                    b[at!(p1, -64)] = b[at!(p1, -64)].wrapping_sub(v);
                }
                if right_side && th && !lone {
                    t.pred_before[i][0] = b[p1];
                }
                if (right || vtb) && th && !lone {
                    b[at!(p1, -64 + 32)] = b[at!(p1, -64 + 32)].wrapping_sub(t.pred_before[i][0]);
                }
                if left_side && bh && !lone {
                    let v = b[at!(p0, -64 + 48)];
                    b[at!(p0, -64 + 16)] = b[at!(p0, -64 + 16)].wrapping_sub(v);
                }
                if right_side && bh && !lone {
                    t.pred_before[i][1] = b[p0 + 16];
                }
                if (right || vtb) && bh && !lone {
                    b[at!(p0, -64 + 48)] = b[at!(p0, -64 + 48)].wrapping_sub(t.pred_before[i][1]);
                }
                if (lr || vtb) && !tb && !htb {
                    if left || vtb {
                        post2_alt(b, p0 + 16, p1);
                    }
                    if right || vtb {
                        post2_alt(b, at!(p0, -32 + 16), at!(p1, -32));
                    }
                }
                if !lr {
                    if (tb || htb) && !vtb {
                        if th {
                            post2_alt(b, at!(p1, -32), p1);
                        }
                        if bh {
                            post2_alt(b, at!(p0, 16 - 32), p0 + 16);
                        }
                    } else if !tb && !htb && !vtb {
                        post2x2(b, at!(p0, -16), p0 + 16, at!(p1, -32), p1, true);
                    }
                }
                if left_side && th && !lone {
                    let v = b[at!(p1, -64 + 32)];
                    b[at!(p1, -64)] = b[at!(p1, -64)].wrapping_add(v);
                }
                if right_side && th && !lone {
                    t.pred_after[i][0] = b[p1];
                }
                if (right || vtb) && th && !lone {
                    b[at!(p1, -64 + 32)] = b[at!(p1, -64 + 32)].wrapping_add(t.pred_after[i][0]);
                }
                if left_side && bh && !lone {
                    let v = b[at!(p0, -64 + 48)];
                    b[at!(p0, -64 + 16)] = b[at!(p0, -64 + 16)].wrapping_add(v);
                }
                if right_side && bh && !lone {
                    t.pred_after[i][1] = b[p0 + 16];
                }
                if (right || vtb) && bh && !lone {
                    b[at!(p0, -64 + 48)] = b[at!(p0, -64 + 48)].wrapping_add(t.pred_after[i][1]);
                }
            }
            if !top {
                let mut j: isize = if left { 48 } else if left_side { -48 } else { -16 };
                while j < if right || vtb { 16 } else { 48 } {
                    idct4x4_stage1(b, at!(p0, j));
                    j += 32;
                }
            }
            if !bottom {
                let mut j: isize = if left { 32 } else if left_side { -64 } else { -32 };
                while j < if right || vtb { 0 } else { 32 } {
                    idct4x4_stage1(b, at!(p1, j));
                    j += 32;
                }
            }
            if overlap != 0 {
                let (th, bh) = (top || htb, bottom || htb);
                if th && left_side {
                    post4_alt(b, at!(p1, -64), at!(p1, -63), at!(p1, -62), at!(p1, -61));
                }
                if th && (right || vtb) {
                    post4_alt(b, at!(p1, -27), at!(p1, -28), at!(p1, -25), at!(p1, -26));
                }
                if bh && left_side {
                    post4_alt(b, at!(p0, -64 + 26), at!(p0, -64 + 27), at!(p0, -64 + 24), at!(p0, -64 + 25));
                }
                if bh && (right || vtb) {
                    post4_alt(b, at!(p0, -1), at!(p0, -2), at!(p0, -3), at!(p0, -4));
                }
                if !left && !top {
                    if left_side {
                        if !bottom && !htb {
                            post4_alt(b, at!(p0, -64 + 26), at!(p0, -64 + 24), at!(p1, -64), at!(p1, -62));
                            post4_alt(b, at!(p0, -64 + 27), at!(p0, -64 + 25), at!(p1, -63), at!(p1, -61));
                        }
                        post4_alt(b, at!(p0, -64 + 10), at!(p0, -64 + 8), at!(p0, -64 + 16), at!(p0, -64 + 18));
                        post4_alt(b, at!(p0, -64 + 11), at!(p0, -64 + 9), at!(p0, -64 + 17), at!(p0, -64 + 19));
                    }
                    if bottom || htb {
                        let q = at!(p0, -48);
                        post4_alt(b, q + 15, q + 14, q + 42, q + 43);
                        post4_alt(b, q + 13, q + 12, q + 40, q + 41);
                        if !right && !vtb {
                            let q = at!(p0, -16);
                            post4_alt(b, q + 15, q + 14, q + 42, q + 43);
                            post4_alt(b, q + 13, q + 12, q + 40, q + 41);
                        }
                    } else {
                        post4x4_stage1_split(b, at!(p0, -48), at!(p1, -16 - 48), 32, 0, false, true);
                        if !right && !vtb {
                            post4x4_stage1_split(b, at!(p0, -16), at!(p1, -16 - 16), 32, 0, false, true);
                        }
                    }
                    if right || vtb {
                        if !bottom && !htb {
                            post4_alt(b, at!(p0, -2), at!(p0, -4), at!(p1, -28), at!(p1, -26));
                            post4_alt(b, at!(p0, -1), at!(p0, -3), at!(p1, -27), at!(p1, -25));
                        }
                        post4_alt(b, at!(p0, -18), at!(p0, -20), at!(p0, -12), at!(p0, -10));
                        post4_alt(b, at!(p0, -17), at!(p0, -19), at!(p0, -11), at!(p0, -9));
                    } else {
                        post4x4_stage1(b, at!(p0, -32), 32, 0, false, true);
                    }
                    post4x4_stage1(b, at!(p0, -64), 32, 0, false, true);
                }
                if th {
                    if !left {
                        let q = at!(p1, -64 + 4);
                        post4_alt(b, q + 1, q, q + 28, q + 29);
                        post4_alt(b, q + 3, q + 2, q + 30, q + 31);
                    }
                    if !left && !right && !vtb {
                        let q = at!(p1, -32 + 4);
                        post4_alt(b, q + 1, q, q + 28, q + 29);
                        post4_alt(b, q + 3, q + 2, q + 30, q + 31);
                    }
                }
            }
        }
    }
    if cf == YUV_422 {
        for i in 0..2 {
            let (p0, p1) = pointers(p, 1 + i);
            let scaled = p.scaled;
            let t = &mut p.transform;
            let b = &mut p.buf[1 + i][..];
            if !br {
                b[p1] = b[p1].wrapping_sub(b[p1 + 32].wrapping_add(1) >> 1);
                b[p1 + 32] = b[p1 + 32].wrapping_add(b[p1]);
                if scaled {
                    dct2x2dn_dec(b, p1, p1 + 64, p1 + 16, p1 + 80);
                    dct2x2dn_dec(b, p1 + 32, p1 + 96, p1 + 48, p1 + 112);
                } else {
                    dct2x2dn(b, p1, p1 + 64, p1 + 16, p1 + 80);
                    dct2x2dn(b, p1 + 32, p1 + 96, p1 + 48, p1 + 112);
                }
            }
            if overlap == 2 {
                let (th, bh) = (top || htb, bottom || htb);
                if left_side && th && !lone {
                    let v = b[at!(p1, -128 + 64)];
                    b[at!(p1, -128)] = b[at!(p1, -128)].wrapping_sub(v);
                }
                if right_side && th && !lone {
                    t.pred_before[i][0] = b[p1];
                }
                if (right || vtb) && th && !lone {
                    b[at!(p1, -128 + 64)] = b[at!(p1, -128 + 64)].wrapping_sub(t.pred_before[i][0]);
                }
                if left_side && bh && !lone {
                    let v = b[at!(p0, -128 + 112)];
                    b[at!(p0, -128 + 48)] = b[at!(p0, -128 + 48)].wrapping_sub(v);
                }
                if right_side && bh && !lone {
                    t.pred_before[i][1] = b[p0 + 48];
                }
                if (right || vtb) && bh && !lone {
                    b[at!(p0, -128 + 112)] = b[at!(p0, -128 + 112)].wrapping_sub(t.pred_before[i][1]);
                }
                if !bottom {
                    if lr || vtb {
                        if !top && !htb {
                            if left || vtb {
                                post2_alt(b, p0 + 48, p1);
                            }
                            if right || vtb {
                                post2_alt(b, at!(p0, 48 - 64), at!(p1, -64));
                            }
                        }
                        if left || vtb {
                            post2_alt(b, p1 + 16, p1 + 32);
                        }
                        if right || vtb {
                            post2_alt(b, at!(p1, -48), at!(p1, -32));
                        }
                    }
                    if !lr && !vtb {
                        if top || htb {
                            post2_alt(b, at!(p1, -64), p1);
                        } else {
                            post2x2(b, at!(p0, -16), p0 + 48, at!(p1, -64), p1, true);
                        }
                        post2x2(b, at!(p1, -48), p1 + 16, at!(p1, -32), p1 + 32, true);
                    }
                }
                if bh && !lr && !vtb {
                    post2_alt(b, at!(p0, -16), p0 + 48);
                }
                if left_side && th && !lone {
                    let v = b[at!(p1, -128 + 64)];
                    b[at!(p1, -128)] = b[at!(p1, -128)].wrapping_add(v);
                }
                if right_side && th && !lone {
                    t.pred_after[i][0] = b[p1];
                }
                if (right || vtb) && th && !lone {
                    b[at!(p1, -128 + 64)] = b[at!(p1, -128 + 64)].wrapping_add(t.pred_after[i][0]);
                }
                if left_side && bh && !lone {
                    let v = b[at!(p0, -128 + 112)];
                    b[at!(p0, -128 + 48)] = b[at!(p0, -128 + 48)].wrapping_add(v);
                }
                if right_side && bh && !lone {
                    t.pred_after[i][1] = b[p0 + 48];
                }
                if (right || vtb) && bh && !lone {
                    b[at!(p0, -128 + 112)] = b[at!(p0, -128 + 112)].wrapping_add(t.pred_after[i][1]);
                }
            }
            if !top {
                let mut j: isize = if left { 112 } else if left_side { -80 } else { -16 };
                while j < if right || vtb { 48 } else { 112 } {
                    idct4x4_stage1(b, at!(p0, j));
                    j += 64;
                }
            }
            if !bottom {
                let mut j: isize = if left { 64 } else if left_side { -128 } else { -64 };
                while j < if right || vtb { 0 } else { 64 } {
                    idct4x4_stage1(b, at!(p1, j));
                    idct4x4_stage1(b, at!(p1, j + 16));
                    idct4x4_stage1(b, at!(p1, j + 32));
                    j += 64;
                }
            }
            if overlap != 0 {
                let (th, bh) = (top || htb, bottom || htb);
                if th && left_side {
                    post4_alt(b, at!(p1, -128), at!(p1, -127), at!(p1, -126), at!(p1, -125));
                }
                if th && (right || vtb) {
                    post4_alt(b, at!(p1, -59), at!(p1, -60), at!(p1, -57), at!(p1, -58));
                }
                if bh && left_side {
                    post4_alt(b, at!(p0, -128 + 58), at!(p0, -128 + 59), at!(p0, -128 + 56), at!(p0, -128 + 57));
                }
                if bh && (right || vtb) {
                    post4_alt(b, at!(p0, -1), at!(p0, -2), at!(p0, -3), at!(p0, -4));
                }
                let (js, je): (isize, isize) = (if left { 0 } else { -128 }, if right || vtb { -64 } else { 0 });
                if !top {
                    if left_side {
                        let q = at!(p0, 32 + 10 - 128);
                        post4_alt(b, q, at!(q, -2), q + 6, q + 8);
                        post4_alt(b, q + 1, at!(q, -1), q + 7, q + 9);
                    }
                    if right || vtb {
                        let q = at!(p0, -32 + 14);
                        post4_alt(b, q, at!(q, -2), q + 6, q + 8);
                        post4_alt(b, q + 1, at!(q, -1), q + 7, q + 9);
                    }
                    let mut j = js;
                    while j < je {
                        post4x4_stage1(b, at!(p0, j + 32), 0, 0, false, true);
                        j += 64;
                    }
                }
                if !bottom {
                    for (on, start) in [(left_side, 10 - 128), (right || vtb, -64 + 14)] {
                        if on {
                            let mut q = at!(p1, start);
                            for _ in 0..2 {
                                post4_alt(b, q, at!(q, -2), q + 6, q + 8);
                                post4_alt(b, q + 1, at!(q, -1), q + 7, q + 9);
                                q += 16;
                            }
                        }
                    }
                    let mut j = js;
                    while j < je {
                        post4x4_stage1(b, at!(p1, j), 0, 0, false, true);
                        post4x4_stage1(b, at!(p1, j + 16), 0, 0, false, true);
                        j += 64;
                    }
                }
                if tb || htb {
                    for (on, q) in [(th, p1 + 5), (bh, p0 + 48 + 13)] {
                        if on {
                            let mut j = js;
                            while j < je {
                                post4_alt(b, at!(q, j), at!(q, j - 1), at!(q, j + 59), at!(q, j + 60));
                                post4_alt(b, at!(q, j + 2), at!(q, j + 1), at!(q, j + 61), at!(q, j + 62));
                                j += 64;
                            }
                        }
                    }
                } else {
                    for (on, j) in [(left_side, -128isize), (right || vtb, -64 + 4)] {
                        if on {
                            post4_alt(b, at!(p0, j + 58), at!(p0, j + 56), at!(p1, j), at!(p1, j + 2));
                            post4_alt(b, at!(p0, j + 59), at!(p0, j + 57), at!(p1, j + 1), at!(p1, j + 3));
                        }
                    }
                    let mut j = js;
                    while j < je {
                        post4x4_stage1_split(b, at!(p0, j + 48), at!(p1, j), 0, 0, false, true);
                        j += 64;
                    }
                }
            }
        }
    }
}
