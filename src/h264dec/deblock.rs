//! The deblocking filter (8.7) for frame macroblocks, one macroblock row at
//! a time.

use super::picture::{MbInfo, CONCEALED, INTRA, TRANSFORM_8X8};
use super::tables::{qp_chroma, ALPHA, BETA, TC0};

/// What deblocking needs of a slice.
pub(super) struct SliceFilter {
    pub disable: u32,
    pub alpha_offset: i32,
    pub beta_offset: i32,
    /// chroma_qp_index_offset and second_chroma_qp_index_offset.
    pub chroma_offset: [i32; 2],
    /// Picture ids of the references in each list.
    pub refs: [Vec<u32>; 2],
}

/// Samples of the macroblock row being filtered and of the row above.
pub(super) struct Rows<'a> {
    pub luma: &'a mut [u8],
    pub cb: &'a mut [u8],
    pub cr: &'a mut [u8],
    /// Where the row's first line is in each of the slices.
    pub luma_top: usize,
    pub chroma_top: usize,
    pub stride: usize,
    pub chroma: bool,
}

const NO_REF: u32 = u32::MAX;

/// Picture ids of the references of each 8x8 block of `mb`, per list.
fn ref_ids(mb: &MbInfo, slices: &[SliceFilter]) -> [[u32; 2]; 4] {
    let s = &slices[mb.slice as usize];
    let mut ids = [[NO_REF; 2]; 4];
    if mb.flags & INTRA != 0 {
        return ids;
    }
    for (b8, id) in ids.iter_mut().enumerate() {
        for (l, v) in id.iter_mut().enumerate() {
            let r = mb.ref_idx[l][b8];
            if r >= 0 {
                *v = s.refs[l].get(r as usize).copied().unwrap_or(NO_REF - 1);
            }
        }
    }
    ids
}

#[inline(always)]
fn far(a: [i16; 2], b: [i16; 2]) -> bool {
    (a[0] as i32 - b[0] as i32).abs() >= 4 || (a[1] as i32 - b[1] as i32).abs() >= 4
}

/// 8.7.2.1 for one edge segment between 4x4 blocks `bp` of `p` and `bq` of `q`.
fn strength(p: &MbInfo, pids: &[[u32; 2]; 4], bp: usize, q: &MbInfo, qids: &[[u32; 2]; 4], bq: usize, mb_edge: bool) -> u8 {
    if p.flags & INTRA != 0 || q.flags & INTRA != 0 {
        return if mb_edge { 4 } else { 3 };
    }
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

/// Filters `count` lines across one edge: sample `i` before the edge of
/// line `k` is at `at + k * along - (i + 1) * across`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn edge(buf: &mut [u8], at: usize, across: usize, along: usize, count: usize, bs: &[u8; 4], per: usize, a: i32, b: i32, tc0: &[u8; 3], chroma: bool) {
    for k in 0..count {
        let bs = bs[k / per];
        if bs == 0 {
            continue;
        }
        let q = at + k * along;
        let p0 = buf[q - across] as i32;
        let q0 = buf[q] as i32;
        let p1 = buf[q - 2 * across] as i32;
        let q1 = buf[q + across] as i32;
        if (p0 - q0).abs() >= a || (p1 - p0).abs() >= b || (q1 - q0).abs() >= b {
            continue;
        }
        if chroma {
            if bs < 4 {
                let tc = tc0[bs as usize - 1] as i32 + 1;
                let d = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                buf[q - across] = (p0 + d).clamp(0, 255) as u8;
                buf[q] = (q0 - d).clamp(0, 255) as u8;
            } else {
                buf[q - across] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
                buf[q] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
            }
            continue;
        }
        let p2 = buf[q - 3 * across] as i32;
        let q2 = buf[q + 2 * across] as i32;
        let ap = (p2 - p0).abs() < b;
        let aq = (q2 - q0).abs() < b;
        if bs < 4 {
            let tc0 = tc0[bs as usize - 1] as i32;
            let tc = tc0 + ap as i32 + aq as i32;
            let d = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
            buf[q - across] = (p0 + d).clamp(0, 255) as u8;
            buf[q] = (q0 - d).clamp(0, 255) as u8;
            if ap {
                buf[q - 2 * across] = (p1 + ((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1).clamp(-tc0, tc0)) as u8;
            }
            if aq {
                buf[q + across] = (q1 + ((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1).clamp(-tc0, tc0)) as u8;
            }
        } else {
            let strong = (p0 - q0).abs() < ((a >> 2) + 2);
            if ap && strong {
                let p3 = buf[q - 4 * across] as i32;
                buf[q - across] = ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3) as u8;
                buf[q - 2 * across] = ((p2 + p1 + p0 + q0 + 2) >> 2) as u8;
                buf[q - 3 * across] = ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3) as u8;
            } else {
                buf[q - across] = ((2 * p1 + p0 + q1 + 2) >> 2) as u8;
            }
            if aq && strong {
                let q3 = buf[q + 3 * across] as i32;
                buf[q] = ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3) as u8;
                buf[q + across] = ((p0 + q0 + q1 + q2 + 2) >> 2) as u8;
                buf[q + 2 * across] = ((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3) as u8;
            } else {
                buf[q] = ((2 * q1 + q0 + p1 + 2) >> 2) as u8;
            }
        }
    }
}

/// Thresholds for an edge with average QP `qp` in the slice `s`.
fn thresholds(qp: i32, s: &SliceFilter) -> (i32, i32, &'static [u8; 3]) {
    let a = (qp + s.alpha_offset).clamp(0, 51) as usize;
    let b = (qp + s.beta_offset).clamp(0, 51) as usize;
    (ALPHA[a] as i32, BETA[b] as i32, &TC0[a])
}

/// Deblocks macroblock row `y` of a picture `width` macroblocks wide:
/// `row` holds its macroblocks, `above` the row above when there is one.
pub(super) fn filter_row(rows: &mut Rows, width: usize, row: &[MbInfo], above: Option<&[MbInfo]>, slices: &[SliceFilter]) {
    let stride = rows.stride;
    let cstride = stride / 2;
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
        // Strengths of the four vertical then four horizontal edges.
        let mut bs = [[[0u8; 4]; 4]; 2];
        if q.flags & INTRA != 0 {
            let inner = if t8 { [0, 0, 3, 0] } else { [0, 3, 3, 3] };
            for e in 0..4 {
                bs[0][e] = [inner[e]; 4];
                bs[1][e] = [inner[e]; 4];
            }
            bs[0][0] = [if left.is_some() { 4 } else { 0 }; 4];
            bs[1][0] = [if top.is_some() { 4 } else { 0 }; 4];
        } else {
            let qids = ref_ids(q, slices);
            let lids = left.map_or([[NO_REF; 2]; 4], |p| ref_ids(p, slices));
            let tids = top.map_or([[NO_REF; 2]; 4], |p| ref_ids(p, slices));
            for e in 0..4 {
                if e > 0 && t8 && e != 2 {
                    continue;
                }
                for k in 0..4 {
                    bs[0][e][k] = match (e, left) {
                        (0, Some(p)) => strength(p, &lids, k * 4 + 3, q, &qids, k * 4, true),
                        (0, None) => 0,
                        _ => strength(q, &qids, k * 4 + e - 1, q, &qids, k * 4 + e, false),
                    };
                    bs[1][e][k] = match (e, top) {
                        (0, Some(p)) => strength(p, &tids, 12 + k, q, &qids, k, true),
                        (0, None) => 0,
                        _ => strength(q, &qids, (e - 1) * 4 + k, q, &qids, e * 4 + k, false),
                    };
                }
            }
        }
        let qy = q.qp as i32;
        // Luma: vertical edges, then horizontal ones.
        for dir in 0..2 {
            for e in 0..4 {
                if bs[dir][e] == [0; 4] {
                    continue;
                }
                let neighbour = if e > 0 { Some(q) } else if dir == 0 { left } else { top };
                let Some(p) = neighbour else { continue };
                let (a, b, tc0) = thresholds((p.qp as i32 + qy + 1) >> 1, s);
                if dir == 0 {
                    let at = rows.luma_top * stride + x * 16 + e * 4;
                    edge(rows.luma, at, 1, stride, 16, &bs[0][e], 4, a, b, tc0, false);
                } else {
                    let at = (rows.luma_top + e * 4) * stride + x * 16;
                    edge(rows.luma, at, stride, 1, 16, &bs[1][e], 4, a, b, tc0, false);
                }
            }
        }
        if !rows.chroma {
            continue;
        }
        for (plane, buf) in [&mut *rows.cb, &mut *rows.cr].into_iter().enumerate() {
            let qc = |m: &MbInfo| qp_chroma((m.qp as i32 + s.chroma_offset[plane]).clamp(0, 51));
            for dir in 0..2 {
                for e in [0, 2] {
                    if bs[dir][e] == [0; 4] {
                        continue;
                    }
                    let neighbour = if e > 0 { Some(q) } else if dir == 0 { left } else { top };
                    let Some(p) = neighbour else { continue };
                    let (a, b, tc0) = thresholds((qc(p) + qc(q) + 1) >> 1, s);
                    if dir == 0 {
                        let at = rows.chroma_top * cstride + x * 8 + e * 2;
                        edge(buf, at, 1, cstride, 8, &bs[0][e], 2, a, b, tc0, true);
                    } else {
                        let at = (rows.chroma_top + e * 2) * cstride + x * 8;
                        edge(buf, at, cstride, 1, 8, &bs[1][e], 2, a, b, tc0, true);
                    }
                }
            }
        }
    }
}
