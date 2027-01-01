//! The in-loop filters, a CTB row at a time as rows complete: deblocking
//! (8.7.2), then sample adaptive offset (8.7.3) one row behind, then the
//! rows are published for prediction.

use super::slice::{Grid, Layout, PictureJob, NO_FILTER, PALETTE};
use super::tables::{chroma_qp, BETA, TC};

/// Blocks the deblocking filter leaves alone.
const KEEP: u8 = NO_FILTER | PALETTE;

/// How far the filters have come in the picture, in CTB rows.
#[derive(Default)]
pub(super) struct State {
    decoded: usize,
    deblocked: usize,
    done: usize,
    /// Deblocked rows around the CTB row SAO works on, by plane.
    lines: [Vec<u16>; 3],
    /// The last line of the row above before SAO changed it.
    saved: [Vec<u16>; 3],
}

impl State {
    pub fn start(&mut self, job: &PictureJob, l: &Layout) {
        self.decoded = 0;
        self.deblocked = 0;
        self.done = 0;
        let pic = &job.pic;
        for p in 0..3 {
            let (w, ch) = if p == 0 { (pic.width, l.ctb) } else { (pic.cw, l.ctb >> pic.chroma.sy) };
            self.lines[p].resize(w * (ch + 2), 0);
            self.saved[p].resize(w, 0);
        }
    }
}

/// Takes the rows decoded so far, `decoded` from the top, as far as the
/// filters can.
pub(super) fn rows_decoded(job: &PictureJob, l: &Layout, g: &Grid, f: &mut State, decoded: usize) {
    if job.pps.scc.curr_pic_ref {
        // The picture predicts from itself as it was before the filters.
        return;
    }
    f.decoded = decoded.min(l.hc);
    run(job, l, g, f);
}

/// Filters what's left once every CTB is decoded or concealed, and publishes it all.
pub(super) fn finish(job: &PictureJob, l: &Layout, g: &Grid, f: &mut State) {
    f.decoded = l.hc;
    run(job, l, g, f);
    job.pic.publish(job.pic.height);
    #[cfg(test)]
    if let Some(expected) = &job.hash {
        expected.check(&job.pic, job.sps.bit_depth_luma, job.sps.bit_depth_chroma);
    }
}

fn run(job: &PictureJob, l: &Layout, g: &Grid, f: &mut State) {
    // A row is deblocked once the row below it is decoded, as that row
    // predicts from its last line as it was before.
    while f.deblocked + 1 < f.decoded || (f.decoded == l.hc && f.deblocked < l.hc) {
        deblock_row(job, l, g, f.deblocked);
        f.deblocked += 1;
    }
    let all = f.deblocked == l.hc;
    let mut published = false;
    while f.done < l.hc && (f.deblocked > f.done + 1 || all) {
        sao_row(job, l, g, f, f.done);
        f.done += 1;
        published = true;
    }
    if published && f.done < l.hc {
        job.pic.publish(f.done * l.ctb);
    }
}

/// The samples of a plane from line `y0` to `y1`.
#[allow(clippy::mut_from_ref)]
fn plane_rows(job: &PictureJob, p: usize, y0: usize, y1: usize) -> (&mut [u16], usize) {
    let pic = &*job.pic;
    let (buf, stride) = match p {
        0 => (&pic.luma, pic.width),
        1 => (&pic.cb, pic.cw),
        _ => (&pic.cr, pic.cw),
    };
    // SAFETY: Rows not yet published, which only the decoding thread
    // touches, and no other slice of them lives while the filters run.
    (unsafe { buf.write(y0 * stride..y1 * stride) }, stride)
}

/// Deblocks CTB row `r`: its vertical edges, then its horizontal ones,
/// the one on top included.
fn deblock_row(job: &PictureJob, l: &Layout, g: &Grid, r: usize) {
    #[cfg(target_arch = "x86_64")]
    if super::inter::wide() {
        // SAFETY: The CPU has AVX2.
        return unsafe { deblock_row_avx2(job, l, g, r) };
    }
    deblock_row_any(job, l, g, r)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn deblock_row_avx2(job: &PictureJob, l: &Layout, g: &Grid, r: usize) {
    deblock_row_any(job, l, g, r)
}

#[inline(always)]
fn deblock_row_any(job: &PictureJob, l: &Layout, g: &Grid, r: usize) {
    let pic = &*job.pic;
    let (width, height) = (pic.width, pic.height);
    let y_start = r * l.ctb;
    let y_end = ((r + 1) * l.ctb).min(height);
    if y_start >= height || !g.filters.iter().any(|f| f.deblock) {
        return;
    }
    let depth_y = job.sps.bit_depth_luma;
    let depth_c = job.sps.bit_depth_chroma;
    let w4 = g.w4;
    let top = y_start.saturating_sub(4);
    let (luma, stride) = plane_rows(job, 0, top, y_end);
    let params = |x: usize, y: usize, bs: u8, qp: i32| -> (i32, i32, i32) {
        let slice = g.ctb_slice.get(l.ctb_of(x, y)) as usize;
        let f = g.filters.get(slice).copied().unwrap_or_default();
        let beta = BETA[(qp + f.beta_offset).clamp(0, 51) as usize] as i32;
        let tc = TC[(qp + 2 * (bs as i32 - 1) + f.tc_offset).clamp(0, 53) as usize] as i32;
        (beta, tc, f.tc_offset)
    };
    let block = |x: usize, y: usize| g.blocks.get((y >> 2) * w4 + (x >> 2));
    // Vertical edges.
    for y in (y_start..y_end).step_by(4) {
        for x in (8..width).step_by(8) {
            let bs = g.bs_v.get((y >> 2) * w4 + (x >> 2));
            if bs == 0 {
                continue;
            }
            let (p, q) = (block(x - 1, y), block(x, y));
            let qp = (p.qp as i32 + q.qp as i32 + 1) >> 1;
            let (beta, tc, _) = params(x, y, bs, qp);
            let at = (y - top) * stride + x;
            luma_edge(luma, at, 1, stride, beta << (depth_y - 8), tc << (depth_y - 8), p.flags & KEEP != 0, q.flags & KEEP != 0, depth_y);
        }
    }
    // Horizontal edges.
    for y in (y_start..y_end).step_by(8).filter(|&y| y > 0) {
        for x in (0..width).step_by(4) {
            let bs = g.bs_h.get((y >> 2) * w4 + (x >> 2));
            if bs == 0 {
                continue;
            }
            let (p, q) = (block(x, y - 1), block(x, y));
            let qp = (p.qp as i32 + q.qp as i32 + 1) >> 1;
            let (beta, tc, _) = params(x, y, bs, qp);
            let at = (y - top) * stride + x;
            luma_edge(luma, at, stride, 1, beta << (depth_y - 8), tc << (depth_y - 8), p.flags & KEEP != 0, q.flags & KEEP != 0, depth_y);
        }
    }
    // Chroma: edges on the 8x8 chroma grid with bS 2, four lines of the
    // plane for each.
    let c = pic.chroma;
    if !c.planes {
        return;
    }
    let (sx, sy) = (c.sx, c.sy);
    let cat = job.sps.chroma_format;
    let offsets = [job.pps.cb_qp_offset, job.pps.cr_qp_offset];
    let ctop = top >> sy;
    for (k, &offset) in offsets.iter().enumerate() {
        let (plane, cs) = plane_rows(job, 1 + k, ctop, y_end >> sy);
        let tc_of = |x: usize, y: usize, p: i8, q: i8| -> i32 {
            let qpi = ((p as i32 + q as i32 + 1) >> 1) + offset;
            let qpc = if cat == 1 { chroma_qp(qpi) } else { qpi.min(51) };
            let (_, _, tc_offset) = params(x, y, 2, 0);
            TC[(qpc + 2 + tc_offset).clamp(0, 53) as usize] as i32 * (1 << (depth_c - 8))
        };
        for y in (y_start..y_end).step_by(4 << sy) {
            for x in (8 << sx..width).step_by(8 << sx) {
                if g.bs_v.get((y >> 2) * w4 + (x >> 2)) != 2 {
                    continue;
                }
                let (p, q) = (block(x - 1, y), block(x, y));
                let tc = tc_of(x, y, p.qp, q.qp);
                let at = ((y >> sy) - ctop) * cs + (x >> sx);
                chroma_edge(plane, at, 1, cs, tc, p.flags & KEEP != 0, q.flags & KEEP != 0, depth_c);
            }
        }
        for y in (y_start..y_end).step_by(8 << sy).filter(|&y| y > 0) {
            for x in (0..width).step_by(4 << sx) {
                if g.bs_h.get((y >> 2) * w4 + (x >> 2)) != 2 {
                    continue;
                }
                let (p, q) = (block(x, y - 1), block(x, y));
                let tc = tc_of(x, y, p.qp, q.qp);
                let at = ((y >> sy) - ctop) * cs + (x >> sx);
                chroma_edge(plane, at, cs, 1, tc, p.flags & KEEP != 0, q.flags & KEEP != 0, depth_c);
            }
        }
    }
}

/// Filters four lines across a luma edge: `at` is q0 of the first line,
/// `step` goes from p0 to q0, `along` from one line to the next (8.7.2.5.3).
#[allow(clippy::too_many_arguments)]
pub(crate) fn luma_edge(b: &mut [u16], at: usize, step: usize, along: usize, beta: i32, tc: i32, no_p: bool, no_q: bool, depth: u32) {
    let max = (1i32 << depth) - 1;
    let px = |b: &[u16], line: usize, i: usize| b[at + line * along - (i + 1) * step] as i32;
    let qx = |b: &[u16], line: usize, i: usize| b[at + line * along + i * step] as i32;
    let dp = |b: &[u16], k: usize| (px(b, k, 2) - 2 * px(b, k, 1) + px(b, k, 0)).abs();
    let dq = |b: &[u16], k: usize| (qx(b, k, 2) - 2 * qx(b, k, 1) + qx(b, k, 0)).abs();
    let (dp0, dp3, dq0, dq3) = (dp(b, 0), dp(b, 3), dq(b, 0), dq(b, 3));
    let (dpq0, dpq3) = (dp0 + dq0, dp3 + dq3);
    if dpq0 + dpq3 >= beta {
        return;
    }
    let strong_line = |b: &[u16], k: usize, dpq: i32| {
        2 * dpq < (beta >> 2)
            && (px(b, k, 3) - px(b, k, 0)).abs() + (qx(b, k, 0) - qx(b, k, 3)).abs() < (beta >> 3)
            && (px(b, k, 0) - qx(b, k, 0)).abs() < ((5 * tc + 1) >> 1)
    };
    let strong = strong_line(b, 0, dpq0) && strong_line(b, 3, dpq3);
    let side = (beta + (beta >> 1)) >> 3;
    let (ep, eq) = (dp0 + dp3 < side, dq0 + dq3 < side);
    for k in 0..4 {
        let base = at + k * along;
        let p: [i32; 4] = std::array::from_fn(|i| b[base - (i + 1) * step] as i32);
        let q: [i32; 4] = std::array::from_fn(|i| b[base + i * step] as i32);
        if strong {
            let t = 2 * tc;
            if !no_p {
                b[base - step] = ((p[2] + 2 * p[1] + 2 * p[0] + 2 * q[0] + q[1] + 4) >> 3).clamp(p[0] - t, p[0] + t) as u16;
                b[base - 2 * step] = ((p[2] + p[1] + p[0] + q[0] + 2) >> 2).clamp(p[1] - t, p[1] + t) as u16;
                b[base - 3 * step] = ((2 * p[3] + 3 * p[2] + p[1] + p[0] + q[0] + 4) >> 3).clamp(p[2] - t, p[2] + t) as u16;
            }
            if !no_q {
                b[base] = ((p[1] + 2 * p[0] + 2 * q[0] + 2 * q[1] + q[2] + 4) >> 3).clamp(q[0] - t, q[0] + t) as u16;
                b[base + step] = ((p[0] + q[0] + q[1] + q[2] + 2) >> 2).clamp(q[1] - t, q[1] + t) as u16;
                b[base + 2 * step] = ((p[0] + q[0] + q[1] + 3 * q[2] + 2 * q[3] + 4) >> 3).clamp(q[2] - t, q[2] + t) as u16;
            }
        } else {
            let mut delta = (9 * (q[0] - p[0]) - 3 * (q[1] - p[1]) + 8) >> 4;
            if delta.abs() >= tc * 10 {
                continue;
            }
            delta = delta.clamp(-tc, tc);
            if !no_p {
                b[base - step] = (p[0] + delta).clamp(0, max) as u16;
            }
            if !no_q {
                b[base] = (q[0] - delta).clamp(0, max) as u16;
            }
            let half = tc >> 1;
            if ep && !no_p {
                let d = ((((p[2] + p[0] + 1) >> 1) - p[1] + delta) >> 1).clamp(-half, half);
                b[base - 2 * step] = (p[1] + d).clamp(0, max) as u16;
            }
            if eq && !no_q {
                let d = ((((q[2] + q[0] + 1) >> 1) - q[1] - delta) >> 1).clamp(-half, half);
                b[base + step] = (q[1] + d).clamp(0, max) as u16;
            }
        }
    }
}

/// Filters four lines across a chroma edge (8.7.2.5.5).
#[allow(clippy::too_many_arguments)]
pub(crate) fn chroma_edge(b: &mut [u16], at: usize, step: usize, along: usize, tc: i32, no_p: bool, no_q: bool, depth: u32) {
    if tc == 0 {
        return;
    }
    let max = (1i32 << depth) - 1;
    for k in 0..4 {
        let base = at + k * along;
        let (p0, p1) = (b[base - step] as i32, b[base - 2 * step] as i32);
        let (q0, q1) = (b[base] as i32, b[base + step] as i32);
        let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
        if !no_p {
            b[base - step] = (p0 + delta).clamp(0, max) as u16;
        }
        if !no_q {
            b[base] = (q0 - delta).clamp(0, max) as u16;
        }
    }
}

/// Whether SAO at CTB `c` may use samples of CTB `n`.
fn sao_usable(job: &PictureJob, l: &Layout, g: &Grid, c: usize, n: usize) -> bool {
    if c == n {
        return true;
    }
    if l.tile[c] != l.tile[n] && !job.pps.loop_filter_across_tiles {
        return false;
    }
    let (ac, an) = (g.ctb_addr.get(c), g.ctb_addr.get(n));
    if ac == an {
        return true;
    }
    let flag = |rs: usize| g.filters.get(g.ctb_slice.get(rs) as usize).is_some_and(|f| f.across_slices);
    if l.rs_to_ts[n] < l.rs_to_ts[c] { flag(c) } else { flag(n) }
}

/// Sample adaptive offset of CTB row `r`.
fn sao_row(job: &PictureJob, l: &Layout, g: &Grid, f: &mut State, r: usize) {
    #[cfg(target_arch = "x86_64")]
    if super::inter::wide() {
        // SAFETY: The CPU has AVX2.
        return unsafe { sao_row_avx2(job, l, g, f, r) };
    }
    sao_row_any(job, l, g, f, r)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sao_row_avx2(job: &PictureJob, l: &Layout, g: &Grid, f: &mut State, r: usize) {
    sao_row_any(job, l, g, f, r)
}

#[inline(always)]
fn sao_row_any(job: &PictureJob, l: &Layout, g: &Grid, f: &mut State, r: usize) {
    let pic = &*job.pic;
    if !g.filters.iter().any(|f| f.sao_luma || f.sao_chroma) {
        return;
    }
    let w4 = g.w4;
    let planes = if pic.chroma.planes { 3 } else { 1 };
    for p in 0..planes {
        let (subx, suby) = if p == 0 { (0, 0) } else { (pic.chroma.sx as usize, pic.chroma.sy as usize) };
        let (w, h) = (pic.width >> subx, pic.height >> suby);
        let (cw, ch) = (l.ctb >> subx, l.ctb >> suby);
        let y0 = r * ch;
        if y0 >= h {
            continue;
        }
        let rows = ch.min(h - y0);
        let depth = if p == 0 { job.sps.bit_depth_luma } else { job.sps.bit_depth_chroma };
        let max = (1i32 << depth) - 1;
        // Deblocked samples: line 0 is the one above the row.
        let below = (y0 + rows < h) as usize;
        {
            let lines = &mut f.lines[p];
            let (src, _) = plane_rows(job, p, y0, y0 + rows + below);
            lines[w..w + src.len()].copy_from_slice(src);
            if r > 0 {
                lines[..w].copy_from_slice(&f.saved[p]);
            }
            f.saved[p].copy_from_slice(&lines[rows * w..rows * w + w]);
        }
        let lines = &f.lines[p];
        let (out, stride) = plane_rows(job, p, y0, y0 + rows);
        for cx in 0..l.wc {
            let rs = r * l.wc + cx;
            let sao = &g.sao.get(rs);
            let kind = sao.kind[p];
            if kind == 0 {
                continue;
            }
            let x0 = cx * cw;
            let cols = cw.min(w.saturating_sub(x0));
            let offsets = sao.offsets[p];
            let kept = |x: usize, y: usize| {
                g.blocks.get((((y0 + y) << suby) >> 2) * w4 + (((x0 + x) << subx) >> 2)).flags & NO_FILTER != 0
            };
            // Whether any block here is left alone.
            let guarded = (0..rows).step_by(4 >> suby).any(|y| (0..cols).step_by(4 >> subx).any(|x| kept(x, y)));
            let skip = |x: usize, y: usize| guarded && kept(x, y);
            if kind == 1 {
                let band_shift = depth - 5;
                let mut table = [0i32; 32];
                for k in 0..4 {
                    table[(k + sao.band[p] as usize) & 31] = offsets[k] as i32;
                }
                for y in 0..rows {
                    let src = &lines[(y + 1) * w + x0..(y + 1) * w + x0 + cols];
                    let dst = &mut out[y * stride + x0..y * stride + x0 + cols];
                    for (x, (d, &v)) in dst.iter_mut().zip(src).enumerate() {
                        let o = table[(v >> band_shift) as usize];
                        if o != 0 && !skip(x, y) {
                            *d = (v as i32 + o).clamp(0, max) as u16;
                        }
                    }
                }
                continue;
            }
            let (dx, dy): (isize, isize) = match sao.band[p] {
                0 => (1, 0),
                1 => (0, 1),
                2 => (1, 1),
                _ => (-1, 1),
            };
            // Which of the 3x3 CTBs around may be used.
            let mut usable = [[false; 3]; 3];
            for (j, row) in usable.iter_mut().enumerate() {
                for (i, u) in row.iter_mut().enumerate() {
                    let (nx, ny) = (cx as isize + i as isize - 1, r as isize + j as isize - 1);
                    // Outside the picture the bounds decide.
                    let inside = nx >= 0 && ny >= 0 && (nx as usize) < l.wc && (ny as usize) < l.hc;
                    *u = !inside || sao_usable(job, l, g, rs, ny as usize * l.wc + nx as usize);
                }
            }
            let edge_map = [1i32, 2, 0, 3, 4];
            if !guarded && depth <= 14 && usable.iter().flatten().all(|&u| u) {
                // Every neighbour may be used: only the picture's edges stop it.
                let xs = (x0 == 0 && dx != 0) as usize;
                let xe = if x0 + cols == w && dx != 0 { cols - 1 } else { cols };
                let ys = (y0 == 0 && dy != 0) as usize;
                let ye = if y0 + rows == h && dy != 0 { rows - 1 } else { rows };
                let table = [offsets[0], offsets[1], 0, offsets[2], offsets[3]];
                let max = max as i16;
                let n = xe.saturating_sub(xs);
                for y in ys..ye {
                    let mid = (y + 1) * w + x0 + xs;
                    let at = |dy: isize, dx: isize| (mid as isize + dy * w as isize + dx) as usize;
                    let (a, b) = (at(-dy, -dx), at(dy, dx));
                    let row = &mut out[y * stride + x0 + xs..y * stride + x0 + xs + n];
                    let (cur, a, b) = (&lines[mid..mid + n], &lines[a..a + n], &lines[b..b + n]);
                    for (((d, &v), &a), &b) in row.iter_mut().zip(cur).zip(a).zip(b) {
                        let (v, a, b) = (v as i16, a as i16, b as i16);
                        let edge = (v > a) as i16 - ((v < a) as i16) + (v > b) as i16 - ((v < b) as i16);
                        // Without lookups, so that it runs in vectors.
                        let o = (edge == -2) as i16 * table[0]
                            + (edge == -1) as i16 * table[1]
                            + (edge == 1) as i16 * table[3]
                            + (edge == 2) as i16 * table[4];
                        *d = (v + o).clamp(0, max) as u16;
                    }
                }
                continue;
            }
            let sample = |x: isize, y: isize| lines[((y + 1) as usize) * w + x as usize] as i32;
            for y in 0..rows as isize {
                for x in 0..cols as isize {
                    let (ax, ay, bx, by) = (x - dx, y - dy, x + dx, y + dy);
                    let (gx_a, gy_a, gx_b, gy_b) = (x0 as isize + ax, y0 as isize + ay, x0 as isize + bx, y0 as isize + by);
                    if gx_a < 0 || gx_b < 0 || gy_a < 0 || gy_b < 0 || gx_a >= w as isize || gx_b >= w as isize || gy_a >= h as isize || gy_b >= h as isize {
                        continue;
                    }
                    let region = |v: isize, size: usize| if v < 0 { 0 } else if v >= size as isize { 2 } else { 1 };
                    if !usable[region(ay, ch)][region(ax, cw)] || !usable[region(by, ch)][region(bx, cw)] {
                        continue;
                    }
                    if skip(x as usize, y as usize) {
                        continue;
                    }
                    let v = sample(x0 as isize + x, y);
                    let a = sample(gx_a, ay);
                    let b = sample(gx_b, by);
                    let edge = 2 + (v - a).signum() + (v - b).signum();
                    let idx = edge_map[edge as usize];
                    if idx != 0 {
                        let o = offsets[idx as usize - 1] as i32;
                        out[y as usize * stride + x0 + x as usize] = (v + o).clamp(0, max) as u16;
                    }
                }
            }
        }
    }
}
