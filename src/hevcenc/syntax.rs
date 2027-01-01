//! The syntax of a coding tree unit (7.3.8): SAO parameters, the coding
//! quadtree, intra coding units, transform trees and residual coding,
//! written to a [`Sink`].

use std::sync::atomic::{AtomicU8, Ordering};

use super::cabac::Sink;
use crate::hevcdec::intra::{DC, PLANAR};
use crate::hevcdec::tables::*;

/// log2 of the CTB size.
pub(super) const CTB_LOG2: u32 = 6;
/// max_transform_hierarchy_depth_intra.
pub(super) const MAX_TU_DEPTH: u32 = 1;

/// A transform tree node, in pre-order.
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Node {
    pub log2: u8,
    pub split: bool,
    /// cbf_luma (leaves), cbf_cb and cbf_cr. A split 8x8 node carries the
    /// chroma of its four 4x4 luma blocks.
    pub cbf: [bool; 3],
    /// Where each block's levels start in the CU's `coeffs`.
    pub at: [u32; 3],
    /// transform_skip_flag of each 4x4 block.
    pub skip: [bool; 3],
}

/// An intra coding unit and its levels.
#[derive(Clone, Default, Debug)]
pub(super) struct Cu {
    pub x: u32,
    pub y: u32,
    pub log2: u8,
    /// Four prediction blocks, in 8x8 CUs only.
    pub nxn: bool,
    /// Luma modes of the prediction blocks.
    pub luma: [u8; 4],
    /// intra_chroma_pred_mode: 4 follows luma.
    pub chroma_idx: u8,
    pub nodes: Vec<Node>,
    /// Levels of the coded blocks, each in raster order.
    pub coeffs: Vec<i16>,
}

/// IntraPredModeC of intra_chroma_pred_mode `idx` with luma mode `luma` (8.4.3).
pub(super) fn chroma_mode(idx: u8, luma: u8) -> u32 {
    let luma = luma as u32;
    match idx {
        4 => luma,
        n => {
            let m = [PLANAR, 26, 10, DC][n as usize];
            if m == luma { 34 } else { m }
        }
    }
}

/// SAO parameters of one component.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct SaoParams {
    /// 0 off, 1 band offset, 2 edge offset.
    pub kind: u8,
    /// Band position or edge offset class.
    pub class: u8,
    pub offsets: [i8; 4],
}

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Sao {
    pub merge_left: bool,
    pub merge_up: bool,
    /// The parameters in effect, merged or not.
    pub c: [SaoParams; 3],
}

/// A coded CTB.
#[derive(Default)]
pub(super) struct Ctb {
    pub cus: Vec<Cu>,
    pub sao: Sao,
}

/// The luma mode and CU depth of every 4x4 block, as `mode | depth << 6`.
pub(super) struct InfoMap {
    pub w4: usize,
    cells: Vec<AtomicU8>,
}

impl InfoMap {
    pub fn new(width: usize, height: usize) -> Self {
        let (w4, h4) = (width / 4, height / 4);
        Self { w4, cells: (0..w4 * h4).map(|_| AtomicU8::new(0)).collect() }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> u8 {
        self.cells[(y >> 2) * self.w4 + (x >> 2)].load(Ordering::Relaxed)
    }

    pub fn fill(&self, x: usize, y: usize, size: usize, value: u8) {
        for y4 in y >> 2..(y + size) >> 2 {
            for x4 in x >> 2..(x + size) >> 2 {
                self.cells[y4 * self.w4 + x4].store(value, Ordering::Relaxed);
            }
        }
    }

    /// Marks a CU's depth and modes.
    pub fn set_cu(&self, cu: &Cu) {
        let depth = (CTB_LOG2 - cu.log2 as u32) as u8;
        let size = 1usize << cu.log2;
        let (x, y) = (cu.x as usize, cu.y as usize);
        if cu.nxn {
            let h = size / 2;
            for (i, (dx, dy)) in [(0, 0), (h, 0), (0, h), (h, h)].into_iter().enumerate() {
                self.fill(x + dx, y + dy, h, cu.luma[i] | depth << 6);
            }
        } else {
            self.fill(x, y, size, cu.luma[0] | depth << 6);
        }
    }
}

/// The most probable modes of the prediction block at `x`, `y` (8.4.2).
pub(super) fn mpm(map: &InfoMap, x: usize, y: usize) -> [u32; 3] {
    let a = if x > 0 { (map.get(x - 1, y) & 63) as u32 } else { DC };
    // The row above in another CTB counts as DC.
    let b = if y > 0 && (y - 1) >> CTB_LOG2 == y >> CTB_LOG2 { (map.get(x, y - 1) & 63) as u32 } else { DC };
    if a == b {
        if a < 2 { [PLANAR, DC, 26] } else { [a, 2 + ((a + 29) % 32), 2 + ((a - 2 + 1) % 32)] }
    } else {
        let third = if a != PLANAR && b != PLANAR {
            PLANAR
        } else if a != DC && b != DC {
            DC
        } else {
            26
        };
        [a, b, third]
    }
}

/// prev_intra_luma_pred_flag, then mpm_idx or rem_intra_luma_pred_mode.
pub(super) fn luma_mode_bins(list: [u32; 3], mode: u32) -> (bool, u32, u32) {
    if let Some(i) = list.iter().position(|&m| m == mode) {
        return match i {
            0 => (true, 0, 1),
            1 => (true, 0b10, 2),
            _ => (true, 0b11, 2),
        };
    }
    let rem = mode - list.iter().filter(|&&m| m < mode).count() as u32;
    (false, rem, 5)
}

/// scanIdx of an intra block (7.4.9.11).
pub(super) fn scan_idx(log2: u32, chroma: bool, mode: u32) -> usize {
    if log2 == 2 || (log2 == 3 && !chroma) {
        match mode {
            6..=14 => 2,
            22..=30 => 1,
            _ => 0,
        }
    } else {
        0
    }
}

/// Scans of the sub-blocks and of the positions in one.
pub(super) type Scans = (&'static [(u8, u8)], &'static [(u8, u8); 16]);

pub(super) fn scans(log2: u32, scan: usize) -> Scans {
    let sub: &[(u8, u8)] = match log2 {
        2 => &[(0, 0)],
        3 => &SCAN2[scan],
        4 => &SCAN_SUB4,
        _ => &SCAN_SUB8,
    };
    (sub, &SCAN4[scan])
}

/// A position of a block in scan order: its raster index, its sub-block
/// and its place in that.
#[derive(Clone, Copy, Default)]
pub(super) struct ScanPos {
    pub k: u16,
    pub xs: u8,
    pub ys: u8,
    pub xp: u8,
    pub yp: u8,
}

static SCAN_ORDER: std::sync::LazyLock<Vec<Vec<ScanPos>>> = std::sync::LazyLock::new(|| {
    let mut all = Vec::new();
    for log2 in 2..=5u32 {
        for scan in 0..3 {
            let n = 1usize << log2;
            let (sub, pos) = scans(log2, if log2 > 3 { 0 } else { scan });
            let order = sub
                .iter()
                .flat_map(|&(xs, ys)| {
                    pos.iter().map(move |&(xp, yp)| ScanPos {
                        k: ((ys as usize * 4 + yp as usize) * n + xs as usize * 4 + xp as usize) as u16,
                        xs,
                        ys,
                        xp,
                        yp,
                    })
                })
                .collect();
            all.push(order);
        }
    }
    all
});

/// The positions of a block in scan order.
pub(super) fn scan_order(log2: u32, scan: usize) -> &'static [ScanPos] {
    &SCAN_ORDER[(log2 as usize - 2) * 3 + scan]
}

/// ctxInc of sig_coeff_flag, as a context index (9.3.4.2.5). `prev` has
/// bit 0 for a coded sub-block to the right, bit 1 below.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn sig_ctx(log2: u32, chroma: bool, scan: usize, xs: usize, ys: usize, xp: usize, yp: usize, prev: u32) -> usize {
    let (x, y) = (xs * 4 + xp, ys * 4 + yp);
    let ctx = if log2 == 2 {
        SIG_4X4[(y << 2) + x] as usize
    } else if x + y == 0 {
        0
    } else {
        let mut s = match prev {
            0 => match xp + yp {
                0 => 2,
                1 | 2 => 1,
                _ => 0,
            },
            1 => match yp {
                0 => 2,
                1 => 1,
                _ => 0,
            },
            2 => match xp {
                0 => 2,
                1 => 1,
                _ => 0,
            },
            _ => 2,
        };
        if !chroma {
            if xs + ys > 0 {
                s += 3;
            }
            s += if log2 == 3 { if scan == 0 { 9 } else { 15 } } else { 21 };
        } else {
            s += if log2 == 3 { 9 } else { 12 };
        }
        s
    };
    SIG + ctx + if chroma { 27 } else { 0 }
}

/// ctxOffset and ctxShift of the last position prefixes.
pub(super) fn last_ctx(log2: u32, chroma: bool) -> (usize, u32) {
    if chroma { (15, log2 - 2) } else { (3 * (log2 as usize - 2) + ((log2 as usize - 1) >> 2), (log2 + 1) >> 2) }
}

/// The prefix of a last position and its suffix with the suffix's length.
pub(super) fn last_prefix(v: u32) -> (u32, u32, u32) {
    if v < 4 {
        return (v, 0, 0);
    }
    let mut p = 4;
    loop {
        let len = (p >> 1) - 1;
        let base = (1 << len) * (2 + (p & 1));
        if v < base + (1 << len) {
            return (p, v - base, len);
        }
        p += 1;
    }
}

/// Codes a last position's prefixes and suffixes.
pub(super) fn write_last<S: Sink>(s: &mut S, log2: u32, chroma: bool, x: u32, y: u32) {
    let (offset, shift) = last_ctx(log2, chroma);
    let max = 2 * log2 - 1;
    let (px, sx, lx) = last_prefix(x);
    let (py, sy, ly) = last_prefix(y);
    for (base, p) in [(LAST_X, px), (LAST_Y, py)] {
        for i in 0..p {
            s.bin(base + offset + (i >> shift) as usize, 1);
        }
        if p < max {
            s.bin(base + offset + (p >> shift) as usize, 0);
        }
    }
    if px > 3 {
        s.bypass(sx, lx);
    }
    if py > 3 {
        s.bypass(sy, ly);
    }
}

/// coeff_abs_level_remaining (9.3.3.11).
pub(super) fn write_remaining<S: Sink>(s: &mut S, v: u32, rice: u32) {
    if v < 4 << rice {
        let q = v >> rice;
        s.bypass((1 << (q + 1)) - 2, q + 1);
        s.bypass(v & ((1 << rice) - 1), rice);
        return;
    }
    s.bypass(15, 4);
    let k = rice + 1;
    let rest = v - (4 << rice);
    let mut ones = 0;
    while ((1u32 << (ones + 1)) - 1) << k <= rest {
        ones += 1;
    }
    s.bypass((1 << (ones + 1)) - 2, ones + 1);
    s.bypass(rest - (((1 << ones) - 1) << k), ones + k);
}

/// Bits of coeff_abs_level_remaining.
#[inline]
pub(super) fn remaining_bits(v: u32, rice: u32) -> u32 {
    if v < 4 << rice {
        return (v >> rice) + 1 + rice;
    }
    let k = rice + 1;
    let rest = v - (4 << rice);
    let mut ones = 0;
    while ((1u32 << (ones + 1)) - 1) << k <= rest {
        ones += 1;
    }
    4 + 2 * ones + 1 + k
}

/// residual_coding() of levels `c` of a block, in raster order (7.3.8.11);
/// `skip` is the transform_skip_flag of a 4x4 block.
pub(super) fn residual<S: Sink>(s: &mut S, c: &[i16], log2: u32, chroma: bool, scan: usize, hiding: bool, skip: bool) {
    if log2 == 2 {
        s.bin(TRANSFORM_SKIP + chroma as usize, skip as u32);
    }
    let n = 1usize << log2;
    let (sub_scan, pos_scan) = scans(log2, scan);
    let side = n / 4;
    let at = |i: usize, p: usize| {
        let (xs, ys) = sub_scan[i];
        let (xp, yp) = pos_scan[p];
        (ys as usize * 4 + yp as usize) * n + xs as usize * 4 + xp as usize
    };
    let mut last = (0, 0);
    'find: for i in (0..sub_scan.len()).rev() {
        for p in (0..16).rev() {
            if c[at(i, p)] != 0 {
                last = (i, p);
                break 'find;
            }
        }
    }
    let (last_sub, last_pos) = last;
    let (lx, ly) = {
        let k = at(last_sub, last_pos);
        ((k % n) as u32, (k / n) as u32)
    };
    if scan == 2 {
        write_last(s, log2, chroma, ly, lx);
    } else {
        write_last(s, log2, chroma, lx, ly);
    }
    let mut csbf = [[false; 8]; 8];
    let mut greater1_ctx = 1u32;
    for i in (0..=last_sub).rev() {
        let (xs, ys) = (sub_scan[i].0 as usize, sub_scan[i].1 as usize);
        let right = xs + 1 < side && csbf[ys][xs + 1];
        let below = ys + 1 < side && csbf[ys + 1][xs];
        let mut infer_dc = false;
        if i < last_sub && i > 0 {
            let any = (0..16).any(|p| c[at(i, p)] != 0);
            s.bin(CODED_SUB_BLOCK + (right || below) as usize + if chroma { 2 } else { 0 }, any as u32);
            csbf[ys][xs] = any;
            infer_dc = true;
        } else {
            csbf[ys][xs] = true;
        }
        if !csbf[ys][xs] {
            continue;
        }
        let mut sig = [0u8; 16];
        let mut count = 0;
        let mut start = 15isize;
        if i == last_sub {
            sig[0] = last_pos as u8;
            count = 1;
            start = last_pos as isize - 1;
        }
        let prev = right as u32 | (below as u32) << 1;
        for pos in (0..=start).rev() {
            let pos = pos as usize;
            let nonzero = c[at(i, pos)] != 0;
            if pos > 0 || !infer_dc {
                let (xp, yp) = (pos_scan[pos].0 as usize, pos_scan[pos].1 as usize);
                s.bin(sig_ctx(log2, chroma, scan, xs, ys, xp, yp, prev), nonzero as u32);
                if nonzero {
                    sig[count] = pos as u8;
                    count += 1;
                    infer_dc = false;
                }
            } else {
                debug_assert!(nonzero);
                sig[count] = 0;
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let level = |k: usize| c[at(i, sig[k] as usize)] as i32;
        let mut set = if i == 0 || chroma { 0 } else { 2 };
        if greater1_ctx == 0 {
            set += 1;
        }
        greater1_ctx = 1;
        let mut first_g1 = None;
        let gt1_base = GT1 + if chroma { 16 } else { 0 };
        for k in 0..count.min(8) {
            let g = level(k).abs() > 1;
            s.bin(gt1_base + set * 4 + greater1_ctx as usize, g as u32);
            if g {
                greater1_ctx = 0;
                first_g1.get_or_insert(k);
            } else if greater1_ctx > 0 && greater1_ctx < 3 {
                greater1_ctx += 1;
            }
        }
        if let Some(k) = first_g1 {
            s.bin(GT2 + set + if chroma { 4 } else { 0 }, (level(k).abs() > 2) as u32);
        }
        let hidden = hiding && sig[0] as i32 - sig[count - 1] as i32 > 3;
        let sign_count = if hidden { count - 1 } else { count };
        let mut signs = 0;
        for k in 0..sign_count {
            signs = (signs << 1) | (level(k) < 0) as u32;
        }
        s.bypass(signs, sign_count as u32);
        let mut rice = 0;
        for k in 0..count {
            let abs = level(k).unsigned_abs();
            let (base, threshold) = if k < 8 {
                if Some(k) == first_g1 { (abs.min(3), 3) } else { (abs.min(2), 2) }
            } else {
                (1, 1)
            };
            if base == threshold {
                write_remaining(s, abs - base, rice);
                if abs > 3 << rice {
                    rice = (rice + 1).min(4);
                }
            }
        }
    }
}

/// Where a CU's syntax is written from.
pub(super) struct Picture<'a> {
    pub width: usize,
    pub height: usize,
    pub map: &'a InfoMap,
    pub hiding: bool,
}

/// sao() (7.3.8.3).
pub(super) fn write_sao<S: Sink>(s: &mut S, sao: &Sao, rx: usize, ry: usize) {
    if rx > 0 {
        s.bin(SAO_MERGE, sao.merge_left as u32);
    }
    if ry > 0 && !sao.merge_left {
        s.bin(SAO_MERGE, sao.merge_up as u32);
    }
    if sao.merge_left || sao.merge_up {
        return;
    }
    for (ci, p) in sao.c.iter().enumerate() {
        if ci < 2 {
            if p.kind == 0 {
                s.bin(SAO_TYPE, 0);
            } else {
                s.bin(SAO_TYPE, 1);
                s.bypass((p.kind == 2) as u32, 1);
            }
        }
        if p.kind == 0 {
            continue;
        }
        for &o in &p.offsets {
            let abs = o.unsigned_abs() as u32;
            if abs < 7 {
                s.bypass((1 << (abs + 1)) - 2, abs + 1);
            } else {
                s.bypass(127, 7);
            }
        }
        if p.kind == 1 {
            for &o in &p.offsets {
                if o != 0 {
                    s.bypass((o < 0) as u32, 1);
                }
            }
            s.bypass(p.class as u32, 5);
        } else if ci < 2 {
            s.bypass(p.class as u32, 2);
        }
    }
}

/// coding_quadtree() of the CUs of a CTB, or of the part of a CTB at `x`,
/// `y` the CUs `cus` cover, in coding order.
pub(super) fn write_quadtree<S: Sink>(s: &mut S, pic: &Picture, cus: &[Cu], x: usize, y: usize, log2: u32) -> usize {
    let size = 1usize << log2;
    let inside = x + size <= pic.width && y + size <= pic.height;
    let split = if inside && log2 > 3 {
        let split = cus[0].log2 as u32 != log2;
        let depth = (CTB_LOG2 - log2) as u8;
        let mut inc = 0;
        if x > 0 && pic.map.get(x - 1, y) >> 6 > depth {
            inc += 1;
        }
        if y > 0 && pic.map.get(x, y - 1) >> 6 > depth {
            inc += 1;
        }
        s.bin(SPLIT_CU + inc, split as u32);
        split
    } else {
        log2 > 3
    };
    if !split {
        write_cu(s, pic, &cus[0]);
        return 1;
    }
    let half = size / 2;
    let mut used = 0;
    for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
        if x + dx < pic.width && y + dy < pic.height {
            used += write_quadtree(s, pic, &cus[used..], x + dx, y + dy, log2 - 1);
        }
    }
    used
}

/// coding_unit() of an intra CU in an I slice (7.3.8.5).
pub(super) fn write_cu<S: Sink>(s: &mut S, pic: &Picture, cu: &Cu) {
    let (x, y) = (cu.x as usize, cu.y as usize);
    if cu.log2 == 3 {
        s.bin(PART_MODE, !cu.nxn as u32);
    }
    let (parts, pb) = if cu.nxn { (4, 1usize << (cu.log2 - 1)) } else { (1, 1usize << cu.log2) };
    let mut bins = [(false, 0, 0); 4];
    for (i, b) in bins.iter_mut().enumerate().take(parts) {
        let list = mpm(pic.map, x + (i % 2) * pb, y + (i / 2) * pb);
        *b = luma_mode_bins(list, cu.luma[i] as u32);
    }
    for b in &bins[..parts] {
        s.bin(PREV_INTRA, b.0 as u32);
    }
    for b in &bins[..parts] {
        s.bypass(b.1, b.2);
    }
    if cu.chroma_idx == 4 {
        s.bin(INTRA_CHROMA, 0);
    } else {
        s.bin(INTRA_CHROMA, 1);
        s.bypass(cu.chroma_idx as u32, 2);
    }
    let mut nodes = cu.nodes.iter();
    let max_depth = MAX_TU_DEPTH + cu.nxn as u32;
    write_tree(s, pic, cu, &mut nodes, x, y, cu.log2 as u32, 0, 0, &Node::default(), max_depth);
}

/// transform_tree() (7.3.8.8) and transform_unit() (7.3.8.10).
#[allow(clippy::too_many_arguments)]
fn write_tree<'a, S: Sink>(
    s: &mut S,
    pic: &Picture,
    cu: &Cu,
    nodes: &mut impl Iterator<Item = &'a Node>,
    x: usize,
    y: usize,
    log2: u32,
    depth: u32,
    blk: usize,
    parent: &Node,
    max_depth: u32,
) {
    let node = nodes.next().expect("a node for each transform block");
    debug_assert_eq!(node.log2 as u32, log2);
    if log2 <= 5 && log2 > 2 && depth < max_depth && !(cu.nxn && depth == 0) {
        s.bin(SPLIT_TRANSFORM + 5 - log2 as usize, node.split as u32);
    } else {
        debug_assert_eq!(node.split, log2 > 5 || (cu.nxn && depth == 0));
    }
    // Chroma of 4x4 luma blocks is in the 8x8 node above them.
    let chroma_node = if log2 > 2 {
        for k in 1..3 {
            if depth == 0 || parent.cbf[k] {
                s.bin(CBF_CHROMA + depth as usize, node.cbf[k] as u32);
            }
        }
        node
    } else {
        parent
    };
    if node.split {
        let half = 1usize << (log2 - 1);
        for (i, (dx, dy)) in [(0, 0), (half, 0), (0, half), (half, half)].into_iter().enumerate() {
            write_tree(s, pic, cu, nodes, x + dx, y + dy, log2 - 1, depth + 1, i, node, max_depth);
        }
        return;
    }
    s.bin(CBF_LUMA + (depth == 0) as usize, node.cbf[0] as u32);
    let n = 1usize << log2;
    if node.cbf[0] {
        let part = if cu.nxn {
            let half = 1usize << (cu.log2 - 1);
            ((y - cu.y as usize >= half) as usize) * 2 + (x - cu.x as usize >= half) as usize
        } else {
            0
        };
        let mode = cu.luma[part] as u32;
        let at = node.at[0] as usize;
        residual(s, &cu.coeffs[at..at + n * n], log2, false, scan_idx(log2, false, mode), pic.hiding, node.skip[0]);
    }
    let chroma = if log2 > 2 { Some(log2 - 1) } else if blk == 3 { Some(2) } else { None };
    if let Some(log2c) = chroma {
        let mode = chroma_mode(cu.chroma_idx, cu.luma[0]);
        let nc = 1usize << log2c;
        for k in 1..3 {
            if chroma_node.cbf[k] {
                let at = chroma_node.at[k] as usize;
                let c = &cu.coeffs[at..at + nc * nc];
                residual(s, c, log2c, true, scan_idx(log2c, true, mode), pic.hiding, chroma_node.skip[k]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_last_positions() {
        assert_eq!(last_prefix(3), (3, 0, 0));
        assert_eq!(last_prefix(4), (4, 0, 1));
        assert_eq!(last_prefix(5), (4, 1, 1));
        assert_eq!(last_prefix(6), (5, 0, 1));
        assert_eq!(last_prefix(8), (6, 0, 2));
        assert_eq!(last_prefix(31), (9, 7, 3));
    }

    #[test]
    fn codes_modes_outside_the_list_by_rank() {
        assert_eq!(luma_mode_bins([0, 1, 26], 26), (true, 0b11, 2));
        assert_eq!(luma_mode_bins([0, 1, 26], 2), (false, 0, 5));
        assert_eq!(luma_mode_bins([0, 1, 26], 34), (false, 31, 5));
        assert_eq!(chroma_mode(1, 26), 34);
    }
}
