//! The in-loop filters on the reconstruction: deblocking (8.7.2) with the
//! decoder's edge filters, then sample adaptive offset (8.7.3), its
//! parameters chosen here per CTB by rate and distortion.

use super::syntax::{Ctb, Cu, Sao, SaoParams, CTB_LOG2};
use crate::hevcdec::filter::{chroma_edge, luma_edge};
use crate::hevcdec::tables::{chroma_qp, BETA, TC};

/// The three planes of a picture: luma `width` x `height`, chroma half.
pub(super) struct Planes {
    pub width: usize,
    pub height: usize,
    pub p: [Vec<u16>; 3],
}

impl Planes {
    pub fn size(&self, ci: usize) -> (usize, usize) {
        if ci == 0 { (self.width, self.height) } else { (self.width / 2, self.height / 2) }
    }
}

/// Marks the left and top edges of each transform block of a CU.
fn mark(cu: &Cu, w4: usize, vertical: &mut [bool], horizontal: &mut [bool]) {
    fn walk(nodes: &mut std::slice::Iter<super::syntax::Node>, x: usize, y: usize, log2: u32, w4: usize, v: &mut [bool], h: &mut [bool]) {
        let node = nodes.next().expect("a node for each transform block");
        if node.split {
            let half = 1usize << (log2 - 1);
            for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                walk(nodes, x + dx, y + dy, log2 - 1, w4, v, h);
            }
            return;
        }
        let n4 = 1usize << (log2 - 2);
        for i in 0..n4 {
            v[(y / 4 + i) * w4 + x / 4] = true;
            h[(y / 4) * w4 + x / 4 + i] = true;
        }
    }
    walk(&mut cu.nodes.iter(), cu.x as usize, cu.y as usize, cu.log2 as u32, w4, vertical, horizontal);
}

/// Deblocks the picture: every transform and prediction block edge on the
/// 8x8 grid is intra, of boundary strength 2, at one QP.
pub(super) fn deblock(pic: &mut Planes, ctbs: &[Ctb], qp: i32) {
    let (w, h) = (pic.width, pic.height);
    let w4 = w / 4;
    let mut vertical = vec![false; w4 * (h / 4)];
    let mut horizontal = vec![false; w4 * (h / 4)];
    for cu in ctbs.iter().flat_map(|c| &c.cus) {
        mark(cu, w4, &mut vertical, &mut horizontal);
    }
    let beta = BETA[qp.clamp(0, 51) as usize] as i32;
    let tc = TC[(qp + 2).clamp(0, 53) as usize] as i32;
    let luma = &mut pic.p[0];
    for y in (0..h).step_by(4) {
        for x in (8..w).step_by(8) {
            if vertical[(y / 4) * w4 + x / 4] {
                luma_edge(luma, y * w + x, 1, w, beta, tc, false, false, 8);
            }
        }
    }
    for y in (8..h).step_by(8) {
        for x in (0..w).step_by(4) {
            if horizontal[(y / 4) * w4 + x / 4] {
                luma_edge(luma, y * w + x, w, 1, beta, tc, false, false, 8);
            }
        }
    }
    let tc = TC[(chroma_qp(qp) + 2).clamp(0, 53) as usize] as i32;
    let cw = w / 2;
    for plane in &mut pic.p[1..] {
        for y in (0..h).step_by(8) {
            for x in (16..w).step_by(16) {
                if vertical[(y / 4) * w4 + x / 4] {
                    chroma_edge(plane, (y / 2) * cw + x / 2, 1, cw, tc, false, false, 8);
                }
            }
        }
        for y in (16..h).step_by(16) {
            for x in (0..w).step_by(8) {
                if horizontal[(y / 4) * w4 + x / 4] {
                    chroma_edge(plane, (y / 2) * cw + x / 2, cw, 1, tc, false, false, 8);
                }
            }
        }
    }
}

/// Neighbours of the edge offset classes: horizontal, vertical, 135 and 45 degrees.
const DIRECTIONS: [(isize, isize); 4] = [(1, 0), (0, 1), (1, 1), (-1, 1)];
/// edgeIdx by 2 + the sum of the signs, 0 for none.
const EDGE_CATEGORY: [usize; 5] = [1, 2, 0, 3, 4];

/// Counts and sums of the errors (source minus deblocked) of a CTB's
/// samples of one component, by edge category of each class and by band.
#[derive(Clone)]
struct Stats {
    edge: [[(i64, i64); 4]; 4],
    band: [(i64, i64); 32],
}

fn stats(src: &[u16], deb: &[u16], (w, h): (usize, usize), x0: usize, y0: usize, size: usize) -> Stats {
    let mut s = Stats { edge: [[(0, 0); 4]; 4], band: [(0, 0); 32] };
    for y in y0..(y0 + size).min(h) {
        for x in x0..(x0 + size).min(w) {
            let v = deb[y * w + x] as i32;
            let d = (src[y * w + x] as i32 - v) as i64;
            let b = &mut s.band[(v >> 3) as usize];
            b.0 += 1;
            b.1 += d;
            for (class, &(dx, dy)) in DIRECTIONS.iter().enumerate() {
                let (ax, ay, bx, by) = (x as isize - dx, y as isize - dy, x as isize + dx, y as isize + dy);
                if ax < 0 || bx < 0 || ay < 0 || by < 0 || ax >= w as isize || bx >= w as isize || by >= h as isize {
                    continue;
                }
                let a = deb[ay as usize * w + ax as usize] as i32;
                let bv = deb[by as usize * w + bx as usize] as i32;
                let cat = EDGE_CATEGORY[(2 + (v - a).signum() + (v - bv).signum()) as usize];
                if cat > 0 {
                    let e = &mut s.edge[class][cat - 1];
                    e.0 += 1;
                    e.1 += d;
                }
            }
        }
    }
    s
}

/// Change in squared error from offset `o` on `n` samples whose errors sum to `sum`.
fn gain(o: i64, (n, sum): (i64, i64)) -> i64 {
    n * o * o - 2 * o * sum
}

/// The best offset for samples `c` by error and bits: `sign` 1 keeps it
/// positive, -1 negative, 0 lets it take either with a sign bit.
fn best_offset(c: (i64, i64), sign: i64, lambda: f64) -> (i8, f64) {
    let bits = |o: i64| -> f64 {
        let abs = o.abs();
        (if abs < 7 { abs + 1 } else { 7 }) as f64 + (sign == 0 && o != 0) as i64 as f64
    };
    let mut best = (0i8, lambda * bits(0));
    if c.0 == 0 {
        return best;
    }
    let mut o = ((c.1 as f64 / c.0 as f64).round() as i64).clamp(-7, 7);
    if sign * o < 0 {
        o = 0;
    }
    while o != 0 {
        let cost = gain(o, c) as f64 + lambda * bits(o);
        if cost < best.1 {
            best = (o as i8, cost);
        }
        o -= o.signum();
    }
    best
}

/// The change in error of parameters `p` on a CTB with statistics `s`.
fn error_of(p: &SaoParams, s: &Stats) -> i64 {
    match p.kind {
        1 => (0..4).map(|k| gain(p.offsets[k] as i64, s.band[(p.class as usize + k) & 31])).sum(),
        2 => (0..4).map(|k| gain(p.offsets[k] as i64, s.edge[p.class as usize][k])).sum(),
        _ => 0,
    }
}

/// The best band offset: window and offsets, with the cost of offsets
/// and position.
fn best_band(s: &Stats, lambda: f64) -> (SaoParams, f64) {
    let each: Vec<(i8, f64)> = s.band.iter().map(|&c| best_offset(c, 0, lambda)).collect();
    let mut best = (SaoParams::default(), f64::MAX);
    for start in 0..32 {
        let cost: f64 = (0..4).map(|k| each[(start + k) & 31].1).sum::<f64>() + lambda * 5.0;
        if cost < best.1 {
            let offsets = std::array::from_fn(|k| each[(start + k) & 31].0);
            best = (SaoParams { kind: 1, class: start as u8, offsets }, cost);
        }
    }
    best
}

/// Edge offsets of `class`, with their cost.
fn edge(s: &Stats, class: usize, lambda: f64) -> (SaoParams, f64) {
    let mut offsets = [0i8; 4];
    let mut cost = 0.0;
    for (k, o) in offsets.iter_mut().enumerate() {
        let (v, c) = best_offset(s.edge[class][k], if k < 2 { 1 } else { -1 }, lambda);
        *o = v;
        cost += c;
    }
    (SaoParams { kind: 2, class: class as u8, offsets }, cost)
}

/// Chooses each CTB's SAO parameters and applies them to `pic`, whose
/// deblocked samples are the input.
pub(super) fn sao(pic: &mut Planes, src: &[Vec<u16>; 3], ctbs: &mut [Ctb], wc: usize, lambda: f64, weight: f64, threads: usize) {
    let ctb = 1usize << CTB_LOG2;
    let hc = ctbs.len() / wc;
    let deblocked = &*pic;
    let all: Vec<[Stats; 3]> = super::rows(hc, threads, |cy| {
        (0..wc)
            .map(|cx| {
                std::array::from_fn(|ci| {
                    let size = if ci == 0 { ctb } else { ctb / 2 };
                    stats(&src[ci], &deblocked.p[ci], deblocked.size(ci), cx * size, cy * size, size)
                })
            })
            .collect::<Vec<_>>()
    })
    .into_iter()
    .flatten()
    .collect();
    for rs in 0..ctbs.len() {
        let (cx, cy) = (rs % wc, rs / wc);
        let s = &all[rs];
        // Luma in its own units; chroma's errors weighted, its lambda too.
        let lambda_c = lambda / weight;
        let luma = {
            let mut best = (SaoParams::default(), lambda);
            let band = best_band(&s[0], lambda);
            if band.1 + lambda * 2.0 < best.1 {
                best = (band.0, band.1 + lambda * 2.0);
            }
            for class in 0..4 {
                let e = edge(&s[0], class, lambda);
                if e.1 + lambda * 4.0 < best.1 {
                    best = (e.0, e.1 + lambda * 4.0);
                }
            }
            best
        };
        let chroma = {
            let mut best = ([SaoParams::default(); 2], lambda_c);
            let (b1, b2) = (best_band(&s[1], lambda_c), best_band(&s[2], lambda_c));
            if b1.1 + b2.1 + lambda_c * 2.0 < best.1 {
                best = ([b1.0, b2.0], b1.1 + b2.1 + lambda_c * 2.0);
            }
            for class in 0..4 {
                let (e1, e2) = (edge(&s[1], class, lambda_c), edge(&s[2], class, lambda_c));
                if e1.1 + e2.1 + lambda_c * 4.0 < best.1 {
                    best = ([e1.0, e2.0], e1.1 + e2.1 + lambda_c * 4.0);
                }
            }
            (best.0, best.1 * weight)
        };
        let own = Sao { merge_left: false, merge_up: false, c: [luma.0, chroma.0[0], chroma.0[1]] };
        let merge_bits = (cx > 0) as u32 + (cy > 0) as u32;
        let mut best = (own, luma.1 + chroma.1 + lambda * merge_bits as f64);
        let merged = |p: &Sao| -> f64 {
            error_of(&p.c[0], &s[0]) as f64 + weight * (error_of(&p.c[1], &s[1]) + error_of(&p.c[2], &s[2])) as f64
        };
        if cx > 0 {
            let left = ctbs[rs - 1].sao.c;
            let cost = merged(&ctbs[rs - 1].sao) + lambda;
            if cost < best.1 {
                best = (Sao { merge_left: true, merge_up: false, c: left }, cost);
            }
        }
        if cy > 0 {
            let up = ctbs[rs - wc].sao.c;
            let cost = merged(&ctbs[rs - wc].sao) + lambda * (1 + (cx > 0) as u32) as f64;
            if cost < best.1 {
                best = (Sao { merge_left: false, merge_up: true, c: up }, cost);
            }
        }
        ctbs[rs].sao = best.0;
    }
    let ctbs = &*ctbs;
    let deblocked = &*pic;
    let out: Vec<[Vec<u16>; 3]> = super::rows(hc, threads, |cy| std::array::from_fn(|ci| apply(deblocked, ctbs, wc, ci, cy)));
    for (cy, planes) in out.into_iter().enumerate() {
        for (ci, rows) in planes.into_iter().enumerate() {
            let (w, _) = pic.size(ci);
            let size = if ci == 0 { ctb } else { ctb / 2 };
            pic.p[ci][cy * size * w..cy * size * w + rows.len()].copy_from_slice(&rows);
        }
    }
}

/// SAO (8.7.3) of component `ci` of CTB row `cy` on the deblocked
/// samples: that row's lines of the plane.
fn apply(pic: &Planes, ctbs: &[Ctb], wc: usize, ci: usize, cy: usize) -> Vec<u16> {
    let (w, h) = pic.size(ci);
    let size = if ci == 0 { 1usize << CTB_LOG2 } else { 1usize << (CTB_LOG2 - 1) };
    let deb = &pic.p[ci];
    let top = cy * size;
    let mut out = deb[top * w..(top + size).min(h) * w].to_vec();
    {
        for (rs, ctb) in ctbs.iter().enumerate().skip(cy * wc).take(wc) {
            let p = ctb.sao.c[ci];
            if p.kind == 0 {
                continue;
            }
            let (x0, y0) = ((rs % wc) * size, (rs / wc) * size);
            for y in y0..(y0 + size).min(h) {
                for x in x0..(x0 + size).min(w) {
                    let v = deb[y * w + x] as i32;
                    let o = if p.kind == 1 {
                        let k = ((v >> 3) - p.class as i32) & 31;
                        if k < 4 { p.offsets[k as usize] as i32 } else { 0 }
                    } else {
                        let (dx, dy) = DIRECTIONS[p.class as usize];
                        let (ax, ay, bx, by) = (x as isize - dx, y as isize - dy, x as isize + dx, y as isize + dy);
                        if ax < 0 || bx < 0 || ay < 0 || by < 0 || ax >= w as isize || bx >= w as isize || by >= h as isize {
                            0
                        } else {
                            let a = deb[ay as usize * w + ax as usize] as i32;
                            let b = deb[by as usize * w + bx as usize] as i32;
                            match EDGE_CATEGORY[(2 + (v - a).signum() + (v - b).signum()) as usize] {
                                0 => 0,
                                cat => p.offsets[cat - 1] as i32,
                            }
                        }
                    };
                    if o != 0 {
                        out[(y - top) * w + x] = (v + o).clamp(0, 255) as u16;
                    }
                }
            }
        }
    }
    out
}
