//! The loop filters (RFC 6386 section 15), applied after a whole frame is reconstructed.

use crate::webp::vp8::yuv::Planes;

#[derive(Clone, Copy)]
struct Limits {
    /// Edge limit for macroblock edges and for subblock edges.
    mb_edge: i32,
    sub_edge: i32,
    interior: i32,
    hev: i32,
}

fn limits(level: u8, sharpness: u8) -> Limits {
    let level = level as i32;
    let sharpness = sharpness as i32;
    let mut interior = level;
    if sharpness > 0 {
        interior >>= if sharpness > 4 { 2 } else { 1 };
        interior = interior.min(9 - sharpness);
    }
    let interior = interior.max(1);
    let hev = if level >= 40 {
        2
    } else if level >= 15 {
        1
    } else {
        0
    };
    Limits { mb_edge: (level + 2) * 2 + interior, sub_edge: level * 2 + interior, interior, hev }
}

#[inline]
fn c8(v: i32) -> i32 {
    v.clamp(-128, 127)
}

#[inline]
fn s2u(v: i32) -> u8 {
    (c8(v) + 128) as u8
}

/// Filters across one edge position: `at` is the first pixel past the edge,
/// `step` the distance between pixels across it.
#[inline]
fn filter_px(buf: &mut [u8], at: usize, step: usize, edge_limit: i32, lim: Limits, mb_edge: bool) {
    let px = |k: isize| buf[(at as isize + k * step as isize) as usize];
    let (p3, p2, p1, p0) = (px(-4) as i32, px(-3) as i32, px(-2) as i32, px(-1) as i32);
    let (q0, q1, q2, q3) = (px(0) as i32, px(1) as i32, px(2) as i32, px(3) as i32);
    if (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) > edge_limit {
        return;
    }
    let i = lim.interior;
    if (p3 - p2).abs() > i
        || (p2 - p1).abs() > i
        || (p1 - p0).abs() > i
        || (q3 - q2).abs() > i
        || (q2 - q1).abs() > i
        || (q1 - q0).abs() > i
    {
        return;
    }
    let hev = (p1 - p0).abs() > lim.hev || (q1 - q0).abs() > lim.hev;
    let (sp2, sp1, sp0) = (p2 - 128, p1 - 128, p0 - 128);
    let (sq0, sq1, sq2) = (q0 - 128, q1 - 128, q2 - 128);
    let set = |buf: &mut [u8], k: isize, v: i32| buf[(at as isize + k * step as isize) as usize] = s2u(v);
    if mb_edge && !hev {
        let w = c8(c8(sp1 - sq1) + 3 * (sq0 - sp0));
        let a = c8((27 * w + 63) >> 7);
        set(buf, 0, sq0 - a);
        set(buf, -1, sp0 + a);
        let a = c8((18 * w + 63) >> 7);
        set(buf, 1, sq1 - a);
        set(buf, -2, sp1 + a);
        let a = c8((9 * w + 63) >> 7);
        set(buf, 2, sq2 - a);
        set(buf, -3, sp2 + a);
        return;
    }
    // Common adjustment: outer taps only when the edge has high variance.
    let outer = if hev { c8(sp1 - sq1) } else { 0 };
    let a = c8(outer + 3 * (sq0 - sp0));
    let b = c8(a + 3) >> 3;
    let a = c8(a + 4) >> 3;
    set(buf, 0, sq0 - a);
    set(buf, -1, sp0 + b);
    if !mb_edge && !hev {
        let a = (a + 1) >> 1;
        set(buf, 1, sq1 - a);
        set(buf, -2, sp1 + a);
    }
}

/// The simple filter across one edge position: only the two pixels next to it change.
#[inline]
fn simple_px(buf: &mut [u8], at: usize, step: usize, edge_limit: i32) {
    let (p1, p0, q0, q1) = (buf[at - 2 * step] as i32, buf[at - step] as i32, buf[at] as i32, buf[at + step] as i32);
    if (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) > edge_limit {
        return;
    }
    let a = c8(c8(p1 - q1) + 3 * (q0 - p0));
    let b = c8(a + 3) >> 3;
    let a = c8(a + 4) >> 3;
    buf[at] = s2u(q0 - 128 - a);
    buf[at - step] = s2u(p0 - 128 + b);
}

/// Filters `n` positions along an edge.
#[inline]
#[allow(clippy::too_many_arguments)]
fn edge(buf: &mut [u8], start: usize, step: usize, along: usize, n: usize, limit: i32, lim: Limits, mb_edge: bool) {
    for k in 0..n {
        filter_px(buf, start + k * along, step, limit, lim, mb_edge);
    }
}

/// Applies the normal loop filter at one level to the whole frame. `inner[i]` says whether
/// macroblock `i` gets its inner edges filtered (it has coefficients, or uses subblock
/// prediction).
pub fn loop_filter(planes: &mut Planes, level: u8, sharpness: u8, inner: &[bool]) {
    let levels = vec![level; inner.len()];
    filter_frame(planes, &levels, sharpness, inner, false);
}

/// Applies the normal or the simple loop filter, each macroblock at its own level.
pub fn filter_frame(planes: &mut Planes, levels: &[u8], sharpness: u8, inner: &[bool], simple: bool) {
    let (mbw, mbh) = (planes.mbw, planes.mbh);
    let ys = planes.y_stride();
    let cs = planes.uv_stride();
    for my in 0..mbh {
        for mx in 0..mbw {
            let level = levels[my * mbw + mx];
            if level == 0 {
                continue;
            }
            let lim = limits(level, sharpness);
            let inner_edges = inner[my * mbw + mx];
            if simple {
                let y0 = my * 16 * ys + mx * 16;
                let y = &mut planes.y;
                if mx > 0 {
                    (0..16).for_each(|k| simple_px(y, y0 + k * ys, 1, lim.mb_edge));
                }
                if inner_edges {
                    for x in [4, 8, 12] {
                        (0..16).for_each(|k| simple_px(y, y0 + x + k * ys, 1, lim.sub_edge));
                    }
                }
                if my > 0 {
                    (0..16).for_each(|k| simple_px(y, y0 + k, ys, lim.mb_edge));
                }
                if inner_edges {
                    for r in [4, 8, 12] {
                        (0..16).for_each(|k| simple_px(y, y0 + r * ys + k, ys, lim.sub_edge));
                    }
                }
                continue;
            }

            let y0 = my * 16 * ys + mx * 16;
            let c0 = my * 8 * cs + mx * 8;
            if mx > 0 {
                edge(&mut planes.y, y0, 1, ys, 16, lim.mb_edge, lim, true);
                edge(&mut planes.u, c0, 1, cs, 8, lim.mb_edge, lim, true);
                edge(&mut planes.v, c0, 1, cs, 8, lim.mb_edge, lim, true);
            }
            if inner_edges {
                for x in [4, 8, 12] {
                    edge(&mut planes.y, y0 + x, 1, ys, 16, lim.sub_edge, lim, false);
                }
                edge(&mut planes.u, c0 + 4, 1, cs, 8, lim.sub_edge, lim, false);
                edge(&mut planes.v, c0 + 4, 1, cs, 8, lim.sub_edge, lim, false);
            }
            if my > 0 {
                edge(&mut planes.y, y0, ys, 1, 16, lim.mb_edge, lim, true);
                edge(&mut planes.u, c0, cs, 1, 8, lim.mb_edge, lim, true);
                edge(&mut planes.v, c0, cs, 1, 8, lim.mb_edge, lim, true);
            }
            if inner_edges {
                for y in [4, 8, 12] {
                    edge(&mut planes.y, y0 + y * ys, ys, 1, 16, lim.sub_edge, lim, false);
                }
                edge(&mut planes.u, c0 + 4 * cs, cs, 1, 8, lim.sub_edge, lim, false);
                edge(&mut planes.v, c0 + 4 * cs, cs, 1, 8, lim.sub_edge, lim, false);
            }
        }
    }
}
