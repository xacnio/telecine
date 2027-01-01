//! The loop filters (RFC 6386 section 15).
//!
//! Each edge is filtered as rows of lanes: eight rows p3 to q3 across the
//! edge, one lane per pixel along it. Vertical edges are transposed first.

use crate::webp::vp8::yuv::Planes;

/// Thresholds of one macroblock's edges.
#[derive(Clone, Copy, Default)]
pub struct Limits {
    /// Edge limits of macroblock edges and of subblock edges.
    pub mb_edge: i16,
    pub sub_edge: i16,
    pub interior: i16,
    pub hev: i16,
}

/// The thresholds of a filter level, on a key frame or an inter frame.
pub fn limits(level: u8, sharpness: u8, key: bool) -> Limits {
    let level = level as i16;
    let sharpness = sharpness as i16;
    let mut interior = level;
    if sharpness > 0 {
        interior >>= if sharpness > 4 { 2 } else { 1 };
        interior = interior.min(9 - sharpness);
    }
    let interior = interior.max(1);
    let hev = match (level, key) {
        (40.., true) => 2,
        (40.., false) => 3,
        (20.., false) => 2,
        (15.., _) => 1,
        _ => 0,
    };
    Limits { mb_edge: (level + 2) * 2 + interior, sub_edge: level * 2 + interior, interior, hev }
}

#[inline(always)]
fn c8(v: i16) -> i16 {
    v.clamp(-128, 127)
}

#[inline(always)]
fn u8s(v: i16) -> u8 {
    (c8(v) + 128) as u8
}

/// The normal filter across one edge: rows p3, p2, p1, p0, q0, q1, q2, q3.
#[inline(always)]
fn normal<const N: usize>(px: &mut [[u8; N]], edge: i16, lim: Limits, mb_edge: bool) {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = px else { return };
    for i in 0..N {
        let (vp3, vp2, vp1, vp0) = (p3[i] as i16, p2[i] as i16, p1[i] as i16, p0[i] as i16);
        let (vq0, vq1, vq2, vq3) = (q0[i] as i16, q1[i] as i16, q2[i] as i16, q3[i] as i16);
        let l = lim.interior;
        let mask = ((vp0 - vq0).abs() * 2 + ((vp1 - vq1).abs() >> 1) <= edge)
            & ((vp3 - vp2).abs() <= l)
            & ((vp2 - vp1).abs() <= l)
            & ((vp1 - vp0).abs() <= l)
            & ((vq3 - vq2).abs() <= l)
            & ((vq2 - vq1).abs() <= l)
            & ((vq1 - vq0).abs() <= l);
        let hev = ((vp1 - vp0).abs() > lim.hev) | ((vq1 - vq0).abs() > lim.hev);
        let (sp2, sp1, sp0) = (vp2 - 128, vp1 - 128, vp0 - 128);
        let (sq0, sq1, sq2) = (vq0 - 128, vq1 - 128, vq2 - 128);
        let outer = c8(sp1 - sq1);
        if mb_edge {
            let w = c8(outer + 3 * (sq0 - sp0));
            let (f1, f2) = (c8(w + 4) >> 3, c8(w + 3) >> 3);
            let a0 = c8((27 * w + 63) >> 7);
            let a1 = c8((18 * w + 63) >> 7);
            let a2 = c8((9 * w + 63) >> 7);
            let (n_q0, n_p0) = if hev { (sq0 - f1, sp0 + f2) } else { (sq0 - a0, sp0 + a0) };
            let (n_q1, n_p1) = if hev { (sq1, sp1) } else { (sq1 - a1, sp1 + a1) };
            let (n_q2, n_p2) = if hev { (sq2, sp2) } else { (sq2 - a2, sp2 + a2) };
            let pick = |new: i16, old: u8| if mask { u8s(new) } else { old };
            (q0[i], p0[i]) = (pick(n_q0, q0[i]), pick(n_p0, p0[i]));
            (q1[i], p1[i]) = (pick(n_q1, q1[i]), pick(n_p1, p1[i]));
            (q2[i], p2[i]) = (pick(n_q2, q2[i]), pick(n_p2, p2[i]));
        } else {
            let a = c8(if hev { outer } else { 0 } + 3 * (sq0 - sp0));
            let (f1, f2) = (c8(a + 4) >> 3, c8(a + 3) >> 3);
            let half = (f1 + 1) >> 1;
            let (n_q1, n_p1) = if hev { (sq1, sp1) } else { (sq1 - half, sp1 + half) };
            let pick = |new: i16, old: u8| if mask { u8s(new) } else { old };
            (q0[i], p0[i]) = (pick(sq0 - f1, q0[i]), pick(sp0 + f2, p0[i]));
            (q1[i], p1[i]) = (pick(n_q1, q1[i]), pick(n_p1, p1[i]));
        }
    }
}

/// The simple filter across one edge: only p0 and q0 change.
#[inline(always)]
fn simple<const N: usize>(px: &mut [[u8; N]], edge: i16) {
    let [_, _, p1, p0, q0, q1, _, _] = px else { return };
    for i in 0..N {
        let (vp1, vp0, vq0, vq1) = (p1[i] as i16, p0[i] as i16, q0[i] as i16, q1[i] as i16);
        let mask = (vp0 - vq0).abs() * 2 + ((vp1 - vq1).abs() >> 1) <= edge;
        let a = c8(c8(vp1 - vq1) + 3 * (vq0 - vp0));
        let (f1, f2) = (c8(a + 4) >> 3, c8(a + 3) >> 3);
        let pick = |new: i16, old: u8| if mask { u8s(new) } else { old };
        (q0[i], p0[i]) = (pick(vq0 - 128 - f1, q0[i]), pick(vp0 - 128 + f2, p0[i]));
    }
}

/// Which edges of a macroblock are filtered.
#[derive(Clone, Copy)]
pub struct Edges {
    pub left: bool,
    pub top: bool,
    /// Subblock edges: the macroblock has coefficients or per-subblock prediction.
    pub inner: bool,
}

/// `N` rows of the `C` pixels from four left of `o`, transposed: row `k`
/// holds column `k - 4`, lane `r` pixel row `r`. Without `LEFT`, the
/// columns left of `o` are not read.
#[inline(always)]
fn load_columns<const N: usize, const C: usize, const LEFT: bool>(buf: &[u8], o: usize, stride: usize) -> [[u8; N]; C] {
    let mut rows = [[0u8; C]; N];
    for (r, row) in rows.iter_mut().enumerate() {
        if LEFT {
            *row = buf[o + r * stride - 4..][..C].try_into().unwrap_or([0; C]);
        } else {
            row[4..].copy_from_slice(&buf[o + r * stride..][..C - 4]);
        }
    }
    let mut t = [[0u8; N]; C];
    for c in 0..C {
        for r in 0..N {
            t[c][r] = rows[r][c];
        }
    }
    t
}

#[inline(always)]
fn store_columns<const N: usize, const C: usize, const LEFT: bool>(buf: &mut [u8], o: usize, stride: usize, t: &[[u8; N]; C]) {
    let mut rows = [[0u8; C]; N];
    for c in 0..C {
        for r in 0..N {
            rows[r][c] = t[c][r];
        }
    }
    // The outermost columns never change.
    for (r, row) in rows.iter().enumerate() {
        if LEFT {
            buf[o + r * stride - 3..][..C - 2].copy_from_slice(&row[1..C - 1]);
        } else {
            buf[o + r * stride..][..C - 5].copy_from_slice(&row[4..C - 1]);
        }
    }
}

/// `N` rows of `N` pixels at `o` and up to four rows above them.
#[inline(always)]
fn load_rows<const N: usize, const C: usize>(buf: &[u8], o: usize, stride: usize, top: bool) -> [[u8; N]; C] {
    let mut t = [[0u8; N]; C];
    let first = if top { 0 } else { 4 };
    for (k, row) in t.iter_mut().enumerate().skip(first) {
        *row = buf[o + (k + N - 4) * stride - N * stride..][..N].try_into().unwrap_or([0; N]);
    }
    t
}

#[inline(always)]
fn store_rows<const N: usize, const C: usize>(buf: &mut [u8], o: usize, stride: usize, top: bool, t: &[[u8; N]; C]) {
    let first = if top { 1 } else { 4 };
    for (k, row) in t.iter().enumerate().take(C - 1).skip(first) {
        buf[o + (k + N - 4) * stride - N * stride..][..N].copy_from_slice(row);
    }
}

/// The four pixel rows above a macroblock, when they are kept apart from
/// its planes.
#[derive(Clone, Copy, Default)]
pub struct Above {
    pub y: [[u8; 16]; 4],
    pub u: [[u8; 8]; 4],
    pub v: [[u8; 8]; 4],
}

/// The rows across horizontal edges: from the plane, with the rows above
/// taken from `above` when given.
#[inline(always)]
fn load_rows_with<const N: usize, const C: usize>(
    buf: &[u8],
    o: usize,
    stride: usize,
    top: bool,
    above: Option<&[[u8; N]; 4]>,
) -> [[u8; N]; C] {
    let mut t = load_rows::<N, C>(buf, o, stride, top && above.is_none());
    if let (true, Some(a)) = (top, above) {
        t[..4].copy_from_slice(a);
    }
    t
}

#[inline(always)]
fn store_rows_with<const N: usize, const C: usize>(
    buf: &mut [u8],
    o: usize,
    stride: usize,
    top: bool,
    above: Option<&mut [[u8; N]; 4]>,
    t: &[[u8; N]; C],
) {
    store_rows(buf, o, stride, top && above.is_none(), t);
    if let (true, Some(a)) = (top, above) {
        a[1..].copy_from_slice(&t[1..4]);
    }
}

/// Filters one plane of a macroblock, `N` pixels a side, with the normal filter.
#[inline(always)]
fn normal_plane<const N: usize, const C: usize>(
    buf: &mut [u8],
    o: usize,
    stride: usize,
    above: Option<&mut [[u8; N]; 4]>,
    lim: Limits,
    e: Edges,
) {
    if e.left {
        let mut t = load_columns::<N, C, true>(buf, o, stride);
        normal(&mut t[0..8], lim.mb_edge, lim, true);
        if e.inner {
            for x in (4..N).step_by(4) {
                normal(&mut t[x..x + 8], lim.sub_edge, lim, false);
            }
        }
        store_columns::<N, C, true>(buf, o, stride, &t);
    } else if e.inner {
        let mut t = load_columns::<N, C, false>(buf, o, stride);
        for x in (4..N).step_by(4) {
            normal(&mut t[x..x + 8], lim.sub_edge, lim, false);
        }
        store_columns::<N, C, false>(buf, o, stride, &t);
    }
    if e.top || e.inner {
        let mut t = load_rows_with::<N, C>(buf, o, stride, e.top, above.as_deref());
        if e.top {
            normal(&mut t[0..8], lim.mb_edge, lim, true);
        }
        if e.inner {
            for y in (4..N).step_by(4) {
                normal(&mut t[y..y + 8], lim.sub_edge, lim, false);
            }
        }
        store_rows_with(buf, o, stride, e.top, above, &t);
    }
}

/// Filters a macroblock's luma at `yo` and chroma at `co` with the normal
/// filter. The rows above the top edge come from `above` when given, else
/// from the planes.
#[allow(clippy::too_many_arguments)]
pub fn filter_mb(
    y: &mut [u8],
    ys: usize,
    yo: usize,
    u: &mut [u8],
    v: &mut [u8],
    cs: usize,
    co: usize,
    above: Option<&mut Above>,
    lim: Limits,
    e: Edges,
) {
    let (ay, au, av) = match above {
        Some(a) => (Some(&mut a.y), Some(&mut a.u), Some(&mut a.v)),
        None => (None, None, None),
    };
    normal_plane::<16, 20>(y, yo, ys, ay, lim, e);
    normal_plane::<8, 12>(u, co, cs, au, lim, e);
    normal_plane::<8, 12>(v, co, cs, av, lim, e);
}

/// Filters a macroblock's luma at `yo` with the simple filter, the luma rows
/// of `above` standing for the rows above when given.
pub fn filter_mb_simple(y: &mut [u8], ys: usize, yo: usize, above: Option<&mut Above>, lim: Limits, e: Edges) {
    if e.left {
        let mut t = load_columns::<16, 20, true>(y, yo, ys);
        simple(&mut t[0..8], lim.mb_edge);
        if e.inner {
            for x in [4, 8, 12] {
                simple(&mut t[x..x + 8], lim.sub_edge);
            }
        }
        store_columns::<16, 20, true>(y, yo, ys, &t);
    } else if e.inner {
        let mut t = load_columns::<16, 20, false>(y, yo, ys);
        for x in [4, 8, 12] {
            simple(&mut t[x..x + 8], lim.sub_edge);
        }
        store_columns::<16, 20, false>(y, yo, ys, &t);
    }
    if e.top || e.inner {
        let mut above = above.map(|a| &mut a.y);
        let mut t = load_rows_with::<16, 20>(y, yo, ys, e.top, above.as_deref());
        if e.top {
            simple(&mut t[0..8], lim.mb_edge);
        }
        if e.inner {
            for r in [4, 8, 12] {
                simple(&mut t[r..r + 8], lim.sub_edge);
            }
        }
        store_rows_with(y, yo, ys, e.top, above.take(), &t);
    }
}

/// Applies the normal loop filter at one level to the whole frame. `inner[i]` says whether
/// macroblock `i` gets its inner edges filtered (it has coefficients, or uses subblock
/// prediction).
pub fn loop_filter(planes: &mut Planes, level: u8, sharpness: u8, inner: &[bool]) {
    let levels = vec![level; inner.len()];
    filter_frame(planes, &levels, sharpness, inner, false);
}

/// Applies the normal or the simple loop filter to a key frame, each macroblock at its own level.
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
            let lim = limits(level, sharpness, true);
            let e = Edges { left: mx > 0, top: my > 0, inner: inner[my * mbw + mx] };
            let yo = my * 16 * ys + mx * 16;
            if simple {
                filter_mb_simple(&mut planes.y, ys, yo, None, lim, e);
            } else {
                let co = my * 8 * cs + mx * 8;
                filter_mb(&mut planes.y, ys, yo, &mut planes.u, &mut planes.v, cs, co, None, lim, e);
            }
        }
    }
}

