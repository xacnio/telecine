//! The deblocking filter (8.7) for frame and field pictures, one
//! macroblock row at a time.

use super::picture::{MbInfo, Sample, CONCEALED, FIELD, INTRA, SWITCHING, TRANSFORM_8X8};
use super::tables::{qp_chroma, ALPHA, BETA, TC0};

/// What deblocking needs of a slice.
pub(super) struct SliceFilter {
    pub disable: u32,
    pub alpha_offset: i32,
    pub beta_offset: i32,
    /// chroma_qp_index_offset and second_chroma_qp_index_offset.
    pub chroma_offset: [i32; 2],
    /// Keys of the pictures the references in each list are.
    pub refs: [Vec<u32>; 2],
}

/// Samples of the macroblock row being filtered and of the row above.
pub(super) struct Rows<'a, T> {
    /// Luma, or the colour plane coded apart, then Cb and Cr; chroma only
    /// when ChromaArrayType isn't 0.
    pub planes: [&'a mut [T]; 3],
    /// Where the row's first line is in the luma and the chroma slices.
    pub top: [usize; 2],
    pub stride: [usize; 2],
    /// ChromaArrayType.
    pub chroma: u8,
    /// Chroma subsampling shifts across and down.
    pub shift: (u32, u32),
    /// Bit depth of luma and chroma.
    pub depth: [u8; 2],
    /// A field picture.
    pub field: bool,
}

const NO_REF: u32 = u32::MAX;

/// Picture ids of the references of each 8x8 block of `mb`, per list.
fn ref_ids(mb: &MbInfo, slices: &[SliceFilter]) -> [[u32; 2]; 4] {
    ref_ids_of(mb, None, slices)
}

/// [`ref_ids`] of a macroblock of an MBAFF frame: field macroblocks, of
/// parity `parity`, reference a field of each frame their slice lists.
fn ref_ids_of(mb: &MbInfo, parity: Option<usize>, slices: &[SliceFilter]) -> [[u32; 2]; 4] {
    let s = &slices[mb.slice as usize];
    let mut ids = [[NO_REF; 2]; 4];
    if mb.flags & INTRA != 0 {
        return ids;
    }
    let field = parity.filter(|_| mb.flags & FIELD != 0);
    for (b8, id) in ids.iter_mut().enumerate() {
        for (l, v) in id.iter_mut().enumerate() {
            let r = mb.ref_idx[l][b8];
            if r >= 0 {
                *v = match field {
                    None => s.refs[l].get(r as usize).copied().unwrap_or(NO_REF - 1),
                    Some(f) => s.refs[l].get(r as usize >> 1).map_or(NO_REF - 1, |k| k & !3 | (1 + (f ^ (r as usize & 1)) as u32)),
                };
            }
        }
    }
    ids
}

/// Vectors apart by a luma sample or more: `ylim` quarter samples down,
/// 2 in fields.
#[inline(always)]
fn far(a: [i16; 2], b: [i16; 2], ylim: i32) -> bool {
    (a[0] as i32 - b[0] as i32).abs() >= 4 || (a[1] as i32 - b[1] as i32).abs() >= ylim
}

/// 8.7.2.1 for one edge segment between 4x4 blocks `bp` of `p` and `bq` of
/// `q`; `strong` for a macroblock edge intra macroblocks filter with bS 4.
#[allow(clippy::too_many_arguments)]
fn strength(p: &MbInfo, pids: &[[u32; 2]; 4], bp: usize, q: &MbInfo, qids: &[[u32; 2]; 4], bq: usize, strong: bool, ylim: i32) -> u8 {
    if (p.flags | q.flags) & (INTRA | SWITCHING) != 0 {
        return if strong { 4 } else { 3 };
    }
    let far = |a, b| far(a, b, ylim);
    if (p.nonzero >> bp) & 1 != 0 || (q.nonzero >> bq) & 1 != 0 {
        return 2;
    }
    let b8 = |blk: usize| (blk & 2) >> 1 | (blk & 8) >> 2;
    let (rp, rq) = (pids[b8(bp)], qids[b8(bq)]);
    let (mp, mq) = ([p.mv[0][bp], p.mv[1][bp]], [q.mv[0][bq], q.mv[1][bq]]);
    if rp == rq && mp == mq {
        return 0;
    }
    let count = |r: [u32; 2]| (r[0] != NO_REF) as u32 + (r[1] != NO_REF) as u32;
    if count(rp) != count(rq) {
        return 1;
    }
    if count(rp) == 1 {
        let (lp, lq) = ((rp[0] == NO_REF) as usize, (rq[0] == NO_REF) as usize);
        return (rp[lp] != rq[lq] || far(mp[lp], mq[lq])) as u8;
    }
    let same_set = (rp[0] == rq[0] && rp[1] == rq[1]) || (rp[0] == rq[1] && rp[1] == rq[0]);
    if !same_set {
        return 1;
    }
    if rp[0] != rp[1] {
        if rp[0] == rq[0] {
            (far(mp[0], mq[0]) || far(mp[1], mq[1])) as u8
        } else {
            (far(mp[0], mq[1]) || far(mp[1], mq[0])) as u8
        }
    } else {
        ((far(mp[0], mq[0]) || far(mp[1], mq[1])) && (far(mp[0], mq[1]) || far(mp[1], mq[0]))) as u8
    }
}

/// Thresholds of an edge: alpha, beta and the tC0 of bS 1 to 3, scaled to
/// the bit depth.
#[derive(Clone, Copy)]
struct Limits {
    a: i32,
    b: i32,
    tc0: [i32; 3],
}

/// Filters `count` lines across one edge: sample `i` before the edge of
/// line `k` is at `at + k * along - (i + 1) * across`. `bs[k >> per]` is
/// line `k`'s strength. `chroma` filters as 4:2:0 and 4:2:2 chroma do.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn edge<T: Sample>(buf: &mut [T], at: usize, across: usize, along: usize, count: usize, bs: &[u8; 4], per: u32, l: Limits, chroma: bool, max: i32) {
    let (a, b) = (l.a, l.b);
    for k in 0..count {
        let bs = bs[k >> per];
        if bs == 0 {
            continue;
        }
        let q = at + k * along;
        let p0 = buf[q - across].int();
        let q0 = buf[q].int();
        let p1 = buf[q - 2 * across].int();
        let q1 = buf[q + across].int();
        if (p0 - q0).abs() >= a || (p1 - p0).abs() >= b || (q1 - q0).abs() >= b {
            continue;
        }
        if chroma {
            if bs < 4 {
                let tc = l.tc0[bs as usize - 1] + 1;
                let d = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                buf[q - across] = T::clip(p0 + d, max);
                buf[q] = T::clip(q0 - d, max);
            } else {
                buf[q - across] = T::of((2 * p1 + p0 + q1 + 2) >> 2);
                buf[q] = T::of((2 * q1 + q0 + p1 + 2) >> 2);
            }
            continue;
        }
        let p2 = buf[q - 3 * across].int();
        let q2 = buf[q + 2 * across].int();
        let ap = (p2 - p0).abs() < b;
        let aq = (q2 - q0).abs() < b;
        if bs < 4 {
            let tc0 = l.tc0[bs as usize - 1];
            let tc = tc0 + ap as i32 + aq as i32;
            let d = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
            buf[q - across] = T::clip(p0 + d, max);
            buf[q] = T::clip(q0 - d, max);
            if ap {
                buf[q - 2 * across] = T::of(p1 + ((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-tc0, tc0));
            }
            if aq {
                buf[q + across] = T::of(q1 + ((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-tc0, tc0));
            }
        } else {
            let strong = (p0 - q0).abs() < ((a >> 2) + 2);
            if ap && strong {
                let p3 = buf[q - 4 * across].int();
                buf[q - across] = T::of((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
                buf[q - 2 * across] = T::of((p2 + p1 + p0 + q0 + 2) >> 2);
                buf[q - 3 * across] = T::of((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
            } else {
                buf[q - across] = T::of((2 * p1 + p0 + q1 + 2) >> 2);
            }
            if aq && strong {
                let q3 = buf[q + 3 * across].int();
                buf[q] = T::of((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
                buf[q + across] = T::of((p0 + q0 + q1 + q2 + 2) >> 2);
                buf[q + 2 * across] = T::of((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
            } else {
                buf[q] = T::of((2 * q1 + q0 + p1 + 2) >> 2);
            }
        }
    }
}

/// Thresholds for an edge with average QP `qp` in the slice `s`.
fn thresholds(qp: i32, s: &SliceFilter, depth: u8) -> Limits {
    let a = (qp + s.alpha_offset).clamp(0, 51) as usize;
    let b = (qp + s.beta_offset).clamp(0, 51) as usize;
    let k = depth as u32 - 8;
    Limits { a: (ALPHA[a] as i32) << k, b: (BETA[b] as i32) << k, tc0: TC0[a].map(|t| (t as i32) << k) }
}

/// Deblocks macroblock row `y` of a picture `width` macroblocks wide:
/// `row` holds its macroblocks, `above` the row above when there is one.
pub(super) fn filter_row<T: Sample>(rows: &mut Rows<T>, width: usize, row: &[MbInfo], above: Option<&[MbInfo]>, slices: &[SliceFilter]) {
    let [stride, cstride] = rows.stride;
    let cat = rows.chroma;
    let (sx, sy) = rows.shift;
    let (cw, ch) = (16 >> sx, 16 >> sy);
    let maxes = rows.depth.map(|d| (1 << d) - 1);
    // Field macroblocks filter horizontal macroblock edges more gently and
    // count vertical motion in field lines.
    let (strong_h, ylim) = if rows.field { (3, 2) } else { (4, 4) };
    for x in 0..width {
        let q = &row[x];
        if q.flags & CONCEALED != 0 || q.slice as usize >= slices.len() {
            continue;
        }
        let s = &slices[q.slice as usize];
        if s.disable == 1 {
            continue;
        }
        let left = (x > 0).then(|| &row[x - 1]).filter(|p| p.flags & CONCEALED == 0 && (s.disable != 2 || p.slice == q.slice));
        let top = above.map(|a| &a[x]).filter(|p| p.flags & CONCEALED == 0 && (s.disable != 2 || p.slice == q.slice));
        let t8 = q.flags & TRANSFORM_8X8 != 0;
        // Strengths of the four vertical then four horizontal edges. 4:2:2
        // chroma filters across the luma edges 8x8 transforms skip.
        let mut bs = [[[0u8; 4]; 4]; 2];
        if q.flags & (INTRA | SWITCHING) != 0 {
            let inner = if t8 && cat != 2 { [0, 0, 3, 0] } else { [0, 3, 3, 3] };
            for e in 0..4 {
                bs[0][e] = [inner[e]; 4];
                bs[1][e] = [inner[e]; 4];
            }
            bs[0][0] = [if left.is_some() { 4 } else { 0 }; 4];
            bs[1][0] = [if top.is_some() { strong_h } else { 0 }; 4];
        } else {
            let qids = ref_ids(q, slices);
            let lids = left.map_or([[NO_REF; 2]; 4], |p| ref_ids(p, slices));
            let tids = top.map_or([[NO_REF; 2]; 4], |p| ref_ids(p, slices));
            for e in 0..4 {
                let skipped = e > 0 && t8 && e != 2;
                for k in 0..4 {
                    if !skipped {
                        bs[0][e][k] = match (e, left) {
                            (0, Some(p)) => strength(p, &lids, k * 4 + 3, q, &qids, k * 4, true, ylim),
                            (0, None) => 0,
                            _ => strength(q, &qids, k * 4 + e - 1, q, &qids, k * 4 + e, false, ylim),
                        };
                    }
                    if !skipped || cat == 2 {
                        bs[1][e][k] = match (e, top) {
                            (0, Some(p)) => strength(p, &tids, 12 + k, q, &qids, k, strong_h == 4, ylim),
                            (0, None) => 0,
                            _ => strength(q, &qids, (e - 1) * 4 + k, q, &qids, e * 4 + k, false, ylim),
                        };
                    }
                }
            }
        }
        let qy = q.qp as i32;
        // Luma: vertical edges, then horizontal ones.
        let luma = &mut *rows.planes[0];
        for dir in 0..2 {
            for e in 0..4 {
                if (e & 1 == 1 && t8) || bs[dir][e] == [0; 4] {
                    continue;
                }
                let neighbour = if e > 0 { Some(q) } else if dir == 0 { left } else { top };
                let Some(p) = neighbour else { continue };
                let l = thresholds((p.qp as i32 + qy + 1) >> 1, s, rows.depth[0]);
                if dir == 0 {
                    let at = rows.top[0] * stride + x * 16 + e * 4;
                    edge(luma, at, 1, stride, 16, &bs[0][e], 2, l, false, maxes[0]);
                } else {
                    let at = (rows.top[0] + e * 4) * stride + x * 16;
                    edge(luma, at, stride, 1, 16, &bs[1][e], 2, l, false, maxes[0]);
                }
            }
        }
        if cat == 0 {
            continue;
        }
        // Chroma edges across (vertical) and down (horizontal), in chroma
        // samples, with the luma edge each takes its strength from.
        let filtered = |c: usize| match c {
            0 => true,
            4 => cat != 3 || !t8,
            8 => cat == 3,
            _ => cat == 3 && !t8,
        };
        let filtered_h = |c: usize| match c {
            0 => true,
            4 => cat != 3 || !t8,
            8 => cat != 1,
            _ => cat == 2 || (cat == 3 && !t8),
        };
        for (plane, buf) in rows.planes[1..].iter_mut().enumerate() {
            let buf = &mut **buf;
            let qc = |m: &MbInfo| qp_chroma((m.qp as i32 + s.chroma_offset[plane]).clamp(-6 * (rows.depth[1] as i32 - 8), 51));
            for (dir, bs) in bs.iter().enumerate() {
                let (size, along_size) = if dir == 0 { (cw, ch) } else { (ch, cw) };
                for c in (0..size).step_by(4) {
                    if !(if dir == 0 { filtered(c) } else { filtered_h(c) }) {
                        continue;
                    }
                    let e = (c << if dir == 0 { sx } else { sy }) / 4;
                    if bs[e] == [0; 4] {
                        continue;
                    }
                    let neighbour = if c > 0 { Some(q) } else if dir == 0 { left } else { top };
                    let Some(p) = neighbour else { continue };
                    let l = thresholds((qc(p) + qc(q) + 1) >> 1, s, rows.depth[1]);
                    let per = 2 - if dir == 0 { sy } else { sx };
                    let (at, across, along) = if dir == 0 {
                        (rows.top[1] * cstride + x * cw + c, 1, cstride)
                    } else {
                        ((rows.top[1] + c) * cstride + x * cw, cstride, 1)
                    };
                    if cat == 1 {
                        // The common case, its sizes known.
                        edge(buf, at, across, along, 8, &bs[e], 1, l, true, maxes[1]);
                    } else {
                        edge(buf, at, across, along, along_size, &bs[e], per, l, cat != 3, maxes[1]);
                    }
                }
            }
        }
    }
}

/// Deblocks pair row of an MBAFF frame, macroblock by macroblock in
/// decoding order (8.7): `mbs` holds the top macroblocks of its pairs then
/// the bottom ones, `above` those of the pair row above. `rows.top` is the
/// pair row's first line, at least 8 lines into the slices.
pub(super) fn filter_pairs<T: Sample>(rows: &mut Rows<T>, width: usize, mbs: &[MbInfo], above: Option<&[MbInfo]>, slices: &[SliceFilter]) {
    for x in 0..width {
        for b in 0..2 {
            filter_mbaff_mb(rows, width, mbs, above, slices, x, b);
        }
    }
}

/// One horizontal macroblock edge: the macroblock above, where the first
/// q0 sample is, and the strengths of the four 4-column segments.
struct Top<'a> {
    p: &'a MbInfo,
    /// Line of q0 below the macroblock's first line.
    line: usize,
    /// Lines from one sample to the next across the edge: 1 or 2.
    across: usize,
    bs: [u8; 4],
}

#[allow(clippy::too_many_arguments)]
fn filter_mbaff_mb<T: Sample>(
    rows: &mut Rows<T>,
    w: usize,
    mbs: &[MbInfo],
    above: Option<&[MbInfo]>,
    slices: &[SliceFilter],
    x: usize,
    b: usize,
) {
    let q = &mbs[b * w + x];
    if q.flags & CONCEALED != 0 || q.slice as usize >= slices.len() {
        return;
    }
    let s = &slices[q.slice as usize];
    if s.disable == 1 {
        return;
    }
    let [stride, cstride] = rows.stride;
    let cat = rows.chroma;
    let (sx, sy) = rows.shift;
    let (cw, ch) = (16 >> sx, 16 >> sy);
    let maxes = rows.depth.map(|d| (1 << d) - 1);
    let usable = |p: &MbInfo| p.flags & CONCEALED == 0 && (s.disable != 2 || p.slice == q.slice);
    let field = |m: &MbInfo| m.flags & FIELD != 0;
    let qf = field(q);
    let ylim = if qf { 2 } else { 4 };
    let t8 = q.flags & TRANSFORM_8X8 != 0;
    let intra = |m: &MbInfo| m.flags & (INTRA | SWITCHING) != 0;
    let qids = ref_ids_of(q, Some(b), slices);
    // Lines of the macroblock are `k` picture lines apart.
    let k = 1 + qf as usize;
    let line = rows.top[0] + if qf { b } else { 16 * b };
    let cline = rows.top[1] + if qf { b } else { ch * b };
    let origin = line * stride + x * 16;
    let corigin = cline * cstride + x * cw;

    // Vertical edges, luma line by line: the left edge's macroblock on the
    // other side of each line, and strengths.
    let left = (x > 0).then(|| [&mbs[x - 1], &mbs[w + x - 1]]).filter(|l| usable(l[0]));
    let mut vbs = [[0u8; 16]; 4];
    let mut left_p = [0usize; 16];
    if let Some(l) = left {
        let lf = field(l[0]);
        let lids = [0, 1].map(|i| ref_ids_of(l[i], Some(i), slices));
        for (kk, bs) in vbs[0].iter_mut().enumerate() {
            // The line in the pair, and where the left pair has it.
            let pl = if qf { 2 * kk + b } else { 16 * b + kk };
            let (pm, py) = if lf { (pl % 2, pl / 2) } else { (pl / 16, pl % 16) };
            left_p[kk] = pm;
            let p = l[pm];
            let (bp, bq) = (3 + 4 * (py / 4), 4 * (kk / 4));
            *bs = if lf == qf {
                strength(p, &lids[pm], bp, q, &qids, bq, true, ylim)
            } else if intra(p) || intra(q) {
                4
            } else if (p.nonzero >> bp) & 1 != 0 || (q.nonzero >> bq) & 1 != 0 {
                2
            } else {
                1
            };
        }
    }
    for (e, line) in vbs.iter_mut().enumerate().skip(1) {
        if e & 1 == 1 && t8 {
            continue;
        }
        for kk in (0..16).step_by(4) {
            let bs = if intra(q) { 3 } else { strength(q, &qids, kk + e - 1, q, &qids, kk + e, false, ylim) };
            line[kk..kk + 4].fill(bs);
        }
    }
    // Horizontal macroblock edges: a frame macroblock under a field pair
    // filters its top edge twice, a field each (8.7, c).
    let mut tops: [Option<Top>; 2] = [None, None];
    let pair_above = above.map(|a| [&a[x], &a[w + x]]).filter(|a| usable(a[0]));
    let mixed_bs = |p: &MbInfo, k4: usize| {
        if intra(p) || intra(q) {
            3
        } else if (p.nonzero >> (12 + k4)) & 1 != 0 || (q.nonzero >> k4) & 1 != 0 {
            2
        } else {
            1
        }
    };
    let plain = |p: &MbInfo, pids: &[[u32; 2]; 4], strong: bool| {
        std::array::from_fn(|k4| strength(p, pids, 12 + k4, q, &qids, k4, strong, ylim))
    };
    if !qf && b == 1 {
        let p = &mbs[x];
        let pids = ref_ids_of(p, Some(0), slices);
        tops[0] = Some(Top { p, line: 0, across: 1, bs: plain(p, &pids, true) });
    } else if let Some(a) = pair_above {
        let af = field(a[0]);
        match (qf, af) {
            (false, false) => {
                let pids = ref_ids_of(a[1], Some(1), slices);
                tops[0] = Some(Top { p: a[1], line: 0, across: 1, bs: plain(a[1], &pids, true) });
            }
            (false, true) => {
                for (ye, t) in tops.iter_mut().enumerate() {
                    *t = Some(Top { p: a[ye], line: ye, across: 2, bs: std::array::from_fn(|k4| mixed_bs(a[ye], k4)) });
                }
            }
            (true, true) => {
                let pids = ref_ids_of(a[b], Some(b), slices);
                tops[0] = Some(Top { p: a[b], line: 0, across: 2, bs: plain(a[b], &pids, false) });
            }
            (true, false) => {
                tops[0] = Some(Top { p: a[1], line: 0, across: 2, bs: std::array::from_fn(|k4| mixed_bs(a[1], k4)) });
            }
        }
    }
    let mut hbs = [[0u8; 4]; 4];
    for (e, bs) in hbs.iter_mut().enumerate().skip(1) {
        if e & 1 == 1 && t8 && cat != 2 {
            continue;
        }
        *bs = if intra(q) { [3; 4] } else { std::array::from_fn(|k4| strength(q, &qids, (e - 1) * 4 + k4, q, &qids, e * 4 + k4, false, ylim)) };
    }

    // Luma.
    let qy = q.qp as i32;
    let lim = |p: &MbInfo| thresholds((p.qp as i32 + qy + 1) >> 1, s, rows.depth[0]);
    let luma = &mut *rows.planes[0];
    if let Some(l) = left {
        for (kk, &bs) in vbs[0].iter().enumerate() {
            if bs != 0 {
                edge(luma, origin + kk * k * stride, 1, 0, 1, &[bs; 4], 0, lim(l[left_p[kk]]), false, maxes[0]);
            }
        }
    }
    for (e, bs) in vbs.iter().enumerate().skip(1) {
        if (e & 1 == 1 && t8) || bs.iter().all(|&v| v == 0) {
            continue;
        }
        let bs4 = [bs[0], bs[4], bs[8], bs[12]];
        edge(luma, origin + e * 4, 1, k * stride, 16, &bs4, 2, lim(q), false, maxes[0]);
    }
    for t in tops.iter().flatten() {
        if t.bs != [0; 4] {
            edge(luma, origin + t.line * stride, t.across * stride, 1, 16, &t.bs, 2, lim(t.p), false, maxes[0]);
        }
    }
    for (e, bs) in hbs.iter().enumerate().skip(1) {
        if (e & 1 == 1 && t8) || *bs == [0; 4] {
            continue;
        }
        edge(luma, origin + e * 4 * k * stride, k * stride, 1, 16, bs, 2, lim(q), false, maxes[0]);
    }
    if cat == 0 {
        return;
    }

    // Chroma, with the strengths of the luma lines and columns they sit on.
    let filtered = |c: usize| match c {
        0 => true,
        4 => cat != 3 || !t8,
        8 => cat == 3,
        _ => cat == 3 && !t8,
    };
    let filtered_h = |c: usize| match c {
        0 => true,
        4 => cat != 3 || !t8,
        8 => cat != 1,
        _ => cat == 2 || (cat == 3 && !t8),
    };
    // The luma line of chroma line `yc`, in the same field.
    let luma_line = |yc: usize| if ch == 16 { yc } else if qf { 2 * yc } else { 4 * (yc / 2) + yc % 2 };
    let style = cat != 3;
    for (plane, buf) in rows.planes[1..].iter_mut().enumerate() {
        let buf = &mut **buf;
        let qc = |m: &MbInfo| qp_chroma((m.qp as i32 + s.chroma_offset[plane]).clamp(-6 * (rows.depth[1] as i32 - 8), 51));
        let clim = |p: &MbInfo| thresholds((qc(p) + qc(q) + 1) >> 1, s, rows.depth[1]);
        for c in (0..cw).step_by(4) {
            if !filtered(c) {
                continue;
            }
            let e = (c << sx) / 4;
            for yc in 0..ch {
                let l = luma_line(yc);
                let bs = vbs[e][l];
                if bs == 0 {
                    continue;
                }
                let p = match (c, left) {
                    (0, Some(lp)) => lp[left_p[l]],
                    (0, None) => continue,
                    _ => q,
                };
                edge(buf, corigin + yc * k * cstride + c, 1, 0, 1, &[bs; 4], 0, clim(p), style, maxes[1]);
            }
        }
        let per = 2 - sx;
        for t in tops.iter().flatten() {
            if t.bs != [0; 4] {
                edge(buf, corigin + t.line * cstride, t.across * cstride, 1, cw, &t.bs, per, clim(t.p), style, maxes[1]);
            }
        }
        for c in (4..ch).step_by(4) {
            if !filtered_h(c) {
                continue;
            }
            let e = (c << sy) / 4;
            if hbs[e] == [0; 4] {
                continue;
            }
            edge(buf, corigin + c * k * cstride, k * cstride, 1, cw, &hbs[e], per, clim(q), style, maxes[1]);
        }
    }
}
