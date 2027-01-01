//! The loop filter, as the decoder applies it after the last block.

use super::frame::{dims8, Mi, SharedPlane};
use super::write::uv_tx;

/// Filter strength of one level.
#[derive(Clone, Copy)]
struct Strength {
    limit: i32,
    blimit: i32,
    thresh: i32,
}

fn strength(level: u8, sharpness: u8) -> Strength {
    let lvl = level as i32;
    let shift = if sharpness > 4 {
        2
    } else if sharpness > 0 {
        1
    } else {
        0
    };
    let limit = if sharpness > 0 { (lvl >> shift).clamp(1, 9 - sharpness as i32) } else { (lvl >> shift).max(1) };
    Strength { limit, blimit: 2 * (lvl + 2) + limit, thresh: lvl >> 4 }
}

/// Filters the superblock at (`row`, `col`), in 8x8 units. The superblocks
/// before it in raster order, or at least the row above up to the next
/// column, are done.
pub(super) fn filter_sb(
    planes: &[SharedPlane; 3],
    grid: &[Mi],
    (mi_rows, mi_cols): (usize, usize),
    level: u8,
    row: usize,
    col: usize,
) {
    if level == 0 {
        return;
    }
    let s = strength(level, 0);
    for (plane, p) in planes.iter().enumerate() {
        for pass in 0..2 {
            superblock(p, plane, pass, row, col, grid, mi_rows, mi_cols, s);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn superblock(
    p: &SharedPlane,
    plane: usize,
    pass: usize,
    row: usize,
    col: usize,
    grid: &[Mi],
    mi_rows: usize,
    mi_cols: usize,
    s: Strength,
) {
    let ss = (plane > 0) as usize;
    let edge_len = 64 >> ss;
    let stride = p.stride as isize;
    let step = if pass == 0 { 1 } else { stride };
    for edge in 0..16 >> ss {
        for i in (0..edge_len).step_by(4) {
            let (x, y) = if pass == 0 {
                (col * 8 + edge * (4 << ss), row * 8 + (i << ss))
            } else {
                (col * 8 + (i << ss), row * 8 + edge * (4 << ss))
            };
            if x >= 8 * mi_cols || y >= 8 * mi_rows || (pass == 0 && x == 0) || (pass == 1 && y == 0) {
                continue;
            }
            let loop_col = ((x >> 3) >> ss) << ss;
            let loop_row = ((y >> 3) >> ss) << ss;
            let mi = &grid[loop_row * mi_cols + loop_col];
            let tx = if plane > 0 { uv_tx(mi.bsize, mi.tx) } else { mi.tx } as usize;
            // The block's side across the edge, in 8x8 units.
            let (w8, h8) = dims8(mi.bsize);
            let mut n8 = if pass == 0 { w8 } else { h8 };
            if ss == 1 {
                n8 = n8.max(2);
            }
            let block_edge = if pass == 0 { x % (8 * n8) == 0 } else { y % (8 * n8) == 0 };
            let tx_edge = if pass == 1 && ss == 1 && mi_cols & 1 == 1 && edge & 1 == 1 && x + 8 >= mi_cols * 8 {
                false
            } else {
                edge % (1 << tx) == 0
            };
            let is32 = edge % 8 == 0;
            let apply = block_edge || (tx_edge && (!mi.is_inter() || !mi.skip));
            if !apply {
                continue;
            }
            let base = if tx == 0 && is32 { 1 } else { tx.min(2) };
            let size = if (pass == 0 && ss == 1 && base == 2 && x >> 3 == mi_cols - 1)
                || (pass == 1 && ss == 1 && base == 2 && y >> 3 == mi_rows - 1)
            {
                1
            } else {
                base
            };
            let (px, py) = (((col * 8) >> ss) as isize, ((row * 8) >> ss) as isize);
            for k in 0..4 {
                let (sx, sy) = if pass == 0 {
                    (px + edge as isize * 4, py + (i + k) as isize)
                } else {
                    (px + (i + k) as isize, py + edge as isize * 4)
                };
                let at = p.at(sx, sy);
                sample(p, at, step, size, s);
            }
        }
    }
}

#[inline]
fn sample(p: &SharedPlane, at: usize, step: isize, size: usize, s: Strength) {
    let d = &p.cells;
    let px = |k: isize| d.get((at as isize + k * step) as usize) as i32;
    let (q0, q1, q2, q3) = (px(0), px(1), px(2), px(3));
    let (p0, p1, p2, p3) = (px(-1), px(-2), px(-3), px(-4));
    let hev = (p1 - p0).abs() > s.thresh || (q1 - q0).abs() > s.thresh;
    let mask = (p3 - p2).abs() > s.limit
        || (p2 - p1).abs() > s.limit
        || (p1 - p0).abs() > s.limit
        || (q1 - q0).abs() > s.limit
        || (q2 - q1).abs() > s.limit
        || (q3 - q2).abs() > s.limit
        || (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 > s.blimit;
    if mask {
        return;
    }
    let flat = size >= 1
        && (p1 - p0).abs() <= 1
        && (q1 - q0).abs() <= 1
        && (p2 - p0).abs() <= 1
        && (q2 - q0).abs() <= 1
        && (p3 - p0).abs() <= 1
        && (q3 - q0).abs() <= 1;
    if size == 0 || !flat {
        let c = |v: i32| v.clamp(-128, 127);
        let (ps1, ps0, qs0, qs1) = (p1 - 128, p0 - 128, q0 - 128, q1 - 128);
        let mut f = if hev { c(ps1 - qs1) } else { 0 };
        f = c(f + 3 * (qs0 - ps0));
        let f1 = c(f + 4) >> 3;
        let f2 = c(f + 3) >> 3;
        let set = |k: isize, v: i32| d.set((at as isize + k * step) as usize, (v + 128) as u8);
        set(0, c(qs0 - f1));
        set(-1, c(ps0 + f2));
        if !hev {
            let f = (f1 + 1) >> 1;
            set(1, c(qs1 - f));
            set(-2, c(ps1 + f));
        }
        return;
    }
    let flat2 = size >= 2 && (1..=4).all(|k| (px(-4 - k) - p0).abs() <= 1 && (px(3 + k) - q0).abs() <= 1);
    let log2 = if size == 1 || !flat2 { 3 } else { 4 };
    let n = (1isize << (log2 - 1)) - 1;
    let mut out = [0u8; 16];
    for i in -n..n {
        let mut t = px(i);
        for j in -n..=n {
            t += px((i + j).clamp(-(n + 1), n));
        }
        out[(i + n) as usize] = ((t + (1 << (log2 - 1))) >> log2) as u8;
    }
    for i in -n..n {
        d.set((at as isize + i * step) as usize, out[(i + n) as usize]);
    }
}
