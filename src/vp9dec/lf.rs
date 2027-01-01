//! The loop filter, one superblock at a time in raster order, which rows
//! of superblocks may follow each other in a wavefront.

use super::recon::plane_tx;
use super::tables::*;
use super::{Mi, PlanePtr, Shared};
use crate::vp9::{Header, Pixel, Segmentation};

#[derive(Clone, Copy, Default)]
pub(super) struct Strength {
    limit: i32,
    blimit: i32,
    thresh: i32,
}

/// The frame's filter levels by segment, reference and mode type, and the
/// strength of each level.
pub(super) struct Levels {
    lut: [[[u8; 2]; 4]; 8],
    strength: [Strength; 64],
}

impl Levels {
    pub fn new(h: &Header, seg: &Segmentation) -> Self {
        let level = h.filter_level as i32;
        let scale = 1 << (level >> 5);
        let mut lut = [[[0u8; 2]; 4]; 8];
        for (id, lut) in lut.iter_mut().enumerate() {
            let mut lvl = level;
            if seg.enabled && seg.features[id][1] {
                let data = seg.data[id][1] as i32;
                lvl = (if seg.abs_delta { data } else { level + data }).clamp(0, 63);
            }
            if !h.delta_enabled {
                *lut = [[lvl as u8; 2]; 4];
                continue;
            }
            lut[0][0] = (lvl + h.ref_deltas[0] as i32 * scale).clamp(0, 63) as u8;
            for rf in 1..4 {
                for mode in 0..2 {
                    let v = lvl + h.ref_deltas[rf] as i32 * scale + h.mode_deltas[mode] as i32 * scale;
                    lut[rf][mode] = v.clamp(0, 63) as u8;
                }
            }
        }
        let sharpness = h.sharpness as i32;
        let shift = if sharpness > 4 {
            2
        } else if sharpness > 0 {
            1
        } else {
            0
        };
        let strength = std::array::from_fn(|lvl| {
            let lvl = lvl as i32;
            let limit = if sharpness > 0 { (lvl >> shift).clamp(1, 9 - sharpness) } else { (lvl >> shift).max(1) };
            Strength { limit, blimit: 2 * (lvl + 2) + limit, thresh: lvl >> 4 }
        });
        Self { lut, strength }
    }

    fn level(&self, mi: &Mi) -> u8 {
        let mode = matches!(mi.y_mode, 10 | 11 | 13) as usize;
        self.lut[mi.seg as usize & 7][mi.ref_frame[0].max(0) as usize][mode]
    }
}

/// What the filter reads and writes.
pub(super) struct Frame<'a, P> {
    pub planes: &'a [PlanePtr<P>; 3],
    pub grid: &'a Shared<Mi>,
    pub mi_rows: usize,
    pub mi_cols: usize,
    pub ss: (usize, usize),
    pub levels: &'a Levels,
    pub bits: u32,
}

/// Filters the superblock at superblock row `row`, column `col`.
pub(super) fn superblock<P: Pixel>(f: &Frame<P>, row: usize, col: usize) {
    for plane in 0..3 {
        for pass in 0..2 {
            edges(f, plane, pass, row * 8, col * 8);
        }
    }
}

fn edges<P: Pixel>(f: &Frame<P>, plane: usize, pass: usize, row: usize, col: usize) {
    let (sub_x, sub_y) = if plane > 0 { f.ss } else { (0, 0) };
    let edge_len = if pass == 0 { 64 >> sub_y } else { 64 >> sub_x };
    let p = &f.planes[plane];
    let (step, pitch) = if pass == 0 { (1, p.stride()) } else { (p.stride(), 1) };
    for edge in 0..16 >> if pass == 0 { sub_x } else { sub_y } {
        for i in (0..edge_len).step_by(4) {
            let Some(d) = decide(f, plane, pass, row, col, edge, i) else { continue };
            let s = f.levels.strength[d.level];
            for k in 0..4 {
                let (x, y) = if pitch == 1 { (d.x + k, d.y) } else { (d.x, d.y + k) };
                // SAFETY: The superblocks this one reaches into are done and
                // no other thread touches them until it is.
                unsafe { sample(p.at(x, y), step, d.size, s, f.bits) };
            }
        }
    }
}

/// Where and how to filter a run of four samples along an edge.
struct Run {
    x: isize,
    y: isize,
    size: usize,
    level: usize,
}

/// Whether and how to filter the run of four samples `i` along edge `edge`
/// of a superblock, the edges four samples apart.
#[inline(always)]
fn decide<P>(f: &Frame<P>, plane: usize, pass: usize, row: usize, col: usize, edge: usize, i: usize) -> Option<Run> {
    let (sub_x, sub_y) = if plane > 0 { f.ss } else { (0, 0) };
    let sub = if pass == 0 { sub_x } else { sub_y };
    let (x, y) = if pass == 0 {
        (col * 8 + edge * (4 << sub_x), row * 8 + (i << sub_y))
    } else {
        (col * 8 + (i << sub_x), row * 8 + edge * (4 << sub_y))
    };
    if x >= 8 * f.mi_cols || y >= 8 * f.mi_rows || (pass == 0 && x == 0) || (pass == 1 && y == 0) {
        return None;
    }
    let loop_col = ((x >> 3) >> sub_x) << sub_x;
    let loop_row = ((y >> 3) >> sub_y) << sub_y;
    let mi = f.grid.get(loop_row * f.mi_cols + loop_col);
    let tx = plane_tx(&mi, plane, sub_x, sub_y);
    let sb_size = if sub == 0 { mi.bsize } else { mi.bsize.max(BLOCK_16X16) } as usize;
    let block_edge = if pass == 0 {
        x.is_multiple_of(8 * NUM_8X8_WIDE[sb_size] as usize)
    } else {
        y.is_multiple_of(8 * NUM_8X8_HIGH[sb_size] as usize)
    };
    let tx_edge = if pass == 1 && sub_x == 1 && f.mi_cols & 1 == 1 && edge & 1 == 1 && x + 8 >= f.mi_cols * 8 {
        false
    } else {
        edge.is_multiple_of(1 << tx)
    };
    let is32 = edge.is_multiple_of(8);
    if !(block_edge || (tx_edge && (mi.ref_frame[0] <= 0 || !mi.skip))) {
        return None;
    }
    let level = f.levels.level(&mi) as usize;
    if level == 0 {
        return None;
    }
    let base = if tx == 0 && is32 { 1 } else { tx.min(2) };
    let size = if (pass == 0 && sub_x == 1 && base == 2 && x >> 3 == f.mi_cols - 1)
        || (pass == 1 && sub_y == 1 && base == 2 && y >> 3 == f.mi_rows - 1)
    {
        1
    } else {
        base
    };
    Some(Run { x: (x >> sub_x) as isize, y: (y >> sub_y) as isize, size, level })
}

/// Filters across the edge before the sample at `at`, `step` apart.
#[inline(always)]
unsafe fn sample<P: Pixel>(at: *mut P, step: isize, size: usize, s: Strength, bits: u32) {
    let px = |k: isize| unsafe { (*at.offset(k * step)).get() };
    let set = |k: isize, v: i32| unsafe { *at.offset(k * step) = P::new(v) };
    let shift = bits - 8;
    let (q0, q1, q2, q3) = (px(0), px(1), px(2), px(3));
    let (p0, p1, p2, p3) = (px(-1), px(-2), px(-3), px(-4));
    let limit = s.limit << shift;
    let blimit = s.blimit << shift;
    let thresh = s.thresh << shift;
    let mask = (p3 - p2).abs() > limit
        || (p2 - p1).abs() > limit
        || (p1 - p0).abs() > limit
        || (q1 - q0).abs() > limit
        || (q2 - q1).abs() > limit
        || (q3 - q2).abs() > limit
        || (p0 - q0).abs() * 2 + (p1 - q1).abs() / 2 > blimit;
    if mask {
        return;
    }
    let one = 1 << shift;
    let flat = size >= 1
        && (p1 - p0).abs() <= one
        && (q1 - q0).abs() <= one
        && (p2 - p0).abs() <= one
        && (q2 - q0).abs() <= one
        && (p3 - p0).abs() <= one
        && (q3 - q0).abs() <= one;
    if !flat {
        let hev = (p1 - p0).abs() > thresh || (q1 - q0).abs() > thresh;
        let half = 0x80 << shift;
        let lo = -(1 << (bits - 1));
        let hi = (1 << (bits - 1)) - 1;
        let c = |v: i32| v.max(lo).min(hi);
        let (ps1, ps0, qs0, qs1) = (p1 - half, p0 - half, q0 - half, q1 - half);
        let mut filter = if hev { c(ps1 - qs1) } else { 0 };
        filter = c(filter + 3 * (qs0 - ps0));
        let f1 = c(filter + 4) >> 3;
        let f2 = c(filter + 3) >> 3;
        set(0, c(qs0 - f1) + half);
        set(-1, c(ps0 + f2) + half);
        if !hev {
            let f = (f1 + 1) >> 1;
            set(1, c(qs1 - f) + half);
            set(-2, c(ps1 + f) + half);
        }
        return;
    }
    let flat2 = size >= 2 && (1..=4).all(|k| (px(-4 - k) - p0).abs() <= one && (px(3 + k) - q0).abs() <= one);
    if !flat2 {
        set(-3, (3 * p3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3);
        set(-2, (2 * p3 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3);
        set(-1, (p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3);
        set(0, (p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3);
        set(1, (p1 + p0 + q0 + 2 * q1 + q2 + 2 * q3 + 4) >> 3);
        set(2, (p0 + q0 + q1 + 2 * q2 + 3 * q3 + 4) >> 3);
        return;
    }
    // Each output averages the 15 samples around it, the outermost
    // repeated past the ends, and itself once more.
    let v: [i32; 16] = std::array::from_fn(|i| px(i as isize - 8));
    let mut sum = 8 * v[0] + v[1..8].iter().sum::<i32>();
    for i in 1..15 {
        sum += v[(i + 7).min(15)] - v[i.saturating_sub(8)];
        set(i as isize - 8, (sum + v[i] + 8) >> 4);
    }
}
