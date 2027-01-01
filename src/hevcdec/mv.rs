//! Prediction units (7.3.8.6): merge mode, motion vector prediction with
//! spatial and temporal candidates (8.5.3.2) and motion compensation.

use super::cabac::Cabac;
use super::inter::{self, Plane, Weight};
use super::picture::Motion;
use super::residual::exp_golomb;
use super::slice::{Dec, Part, RefPic};
use super::tables::*;
use crate::hevc;

const COMBINE: [(usize, usize); 12] = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1), (0, 3), (3, 0), (1, 3), (3, 1), (2, 3), (3, 2)];

/// A prediction block within its coding unit.
#[derive(Clone, Copy)]
struct Pb {
    xc: usize,
    yc: usize,
    ncb: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    part_idx: usize,
}

fn scale(mv: [i16; 2], td: i32, tb: i32) -> [i16; 2] {
    let (td, tb) = (td.clamp(-128, 127), tb.clamp(-128, 127));
    if td == 0 {
        return mv;
    }
    let tx = (16384 + (td.abs() >> 1)) / td;
    let factor = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    mv.map(|v| {
        let p = factor * v as i32;
        (p.signum() * ((p.abs() + 127) >> 8)).clamp(-32768, 32767) as i16
    })
}

impl Dec<'_> {
    /// prediction_unit(): parses the motion of a block, stores it and
    /// predicts its samples. Returns merge_flag.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prediction_unit(
        &mut self,
        c: &mut Cabac,
        xc: usize,
        yc: usize,
        ncb: usize,
        (x, y, w, h): (usize, usize, usize, usize),
        part_idx: usize,
        part: Part,
        skip: bool,
    ) -> Result<bool, ()> {
        let pb = Pb { xc, yc, ncb, x, y, w, h, part_idx };
        let merge = skip || c.decision(MERGE_FLAG) == 1;
        let mut m = if merge {
            let mut idx = 0;
            if self.max_merge > 1 && c.decision(MERGE_IDX) == 1 {
                idx = 1;
                while idx < self.max_merge - 1 && c.bypass() == 1 {
                    idx += 1;
                }
            }
            let mut m = self.merge(pb, part, idx);
            for list in 0..2 {
                if m.uses(list) && self.integer_mv(list, m.ref_idx[list]) {
                    m.mv[list] = m.mv[list].map(|v| (v >> 2) << 2);
                }
            }
            m
        } else {
            let dir = if self.h.kind == hevc::B {
                if w + h != 12 && c.decision(INTER_PRED + self.block(xc, yc).depth as usize) == 1 {
                    2
                } else {
                    c.decision(INTER_PRED + 4)
                }
            } else {
                0
            };
            let mut m = Motion::INTRA;
            let mut mvd = [[0i32; 2]; 2];
            let mut flag = [0usize; 2];
            for list in 0..2 {
                if (list == 0 && dir == 1) || (list == 1 && dir == 0) {
                    continue;
                }
                let max = self.h.num_ref_idx_minus1[list] as usize;
                let mut r = 0;
                while r < max {
                    let bin = if r < 2 { c.decision(REF_IDX + r) } else { c.bypass() };
                    if bin == 0 {
                        break;
                    }
                    r += 1;
                }
                m.ref_idx[list] = r as i8;
                if !(list == 1 && self.h.mvd_l1_zero && dir == 2) {
                    mvd[list] = mvd_coding(c);
                }
                flag[list] = c.decision(MVP_FLAG) as usize;
            }
            for list in 0..2 {
                if m.uses(list) {
                    let p = self.amvp(pb, list, m.ref_idx[list] as usize, flag[list]);
                    m.mv[list] = if self.integer_mv(list, m.ref_idx[list]) {
                        [0, 1].map(|k| (((p[k] as i32) >> 2).wrapping_add(mvd[list][k]) << 2) as i16)
                    } else {
                        [0, 1].map(|k| (p[k] as i32).wrapping_add(mvd[list][k]) as i16)
                    };
                }
            }
            m
        };
        if m.uses(0) && m.uses(1) && w + h == 12 {
            m.ref_idx[1] = -1;
            m.mv[1] = [0, 0];
        }
        if m.uses(0) && m.uses(1) && self.two_versions && w == 8 && h == 8 {
            // 8x8 bi-prediction at fractional positions goes with the
            // picture being its own reference (8.5.3.2.1).
            let integer = |mv: [i16; 2]| mv[0] & 3 == 0 && mv[1] & 3 == 0;
            let same_ref = self.ref_poc(0, m.ref_idx[0]).map(|r| r.0) == self.ref_poc(1, m.ref_idx[1]).map(|r| r.0);
            if !integer(m.mv[0]) && !integer(m.mv[1]) && !(m.mv[0] == m.mv[1] && same_ref) {
                m.ref_idx[1] = -1;
                m.mv[1] = [0, 0];
            }
        }
        // Indices past the lists can't be predicted from.
        for list in 0..2 {
            if m.uses(list) && m.ref_idx[list] as usize >= self.slice.lists[list].len() {
                return Err(());
            }
        }
        m.slice = self.index as u16;
        self.set_motion_pb(x, y, w, h, m);
        self.compensate(pb, &m);
        Ok(merge)
    }

    /// Whether vectors to reference `idx` of `list` are in whole samples:
    /// with use_integer_mv_flag, or to the picture itself.
    fn integer_mv(&self, list: usize, idx: i8) -> bool {
        self.h.use_integer_mv || self.slice.lists[list].get(idx as usize).is_some_and(|r| r.pic.id == self.pic.id)
    }

    fn set_motion_pb(&mut self, x: usize, y: usize, w: usize, h: usize, m: Motion) {
        let stride = self.pic.width >> 2;
        for row in (y >> 2)..((y + h) >> 2) {
            let at = row * stride + (x >> 2);
            // SAFETY: This thread writes the picture's motion; nothing else
            // reads it before its rows are published.
            unsafe { self.pic.motion.write(at..at + (w >> 2)) }.fill(m);
        }
    }

    /// Whether the block at `xn`, `yn` can give motion to `pb` (6.4.2).
    fn pb_available(&self, pb: Pb, xn: isize, yn: isize) -> bool {
        let same = xn >= pb.xc as isize && yn >= pb.yc as isize && xn < (pb.xc + pb.ncb) as isize && yn < (pb.yc + pb.ncb) as isize;
        let available = if !same {
            self.available(pb.x, pb.y, xn, yn)
        } else {
            !(pb.w << 1 == pb.ncb
                && pb.h << 1 == pb.ncb
                && pb.part_idx == 1
                && pb.yc + pb.h <= yn as usize
                && pb.xc + pb.w > xn as usize)
        };
        available && self.block(xn as usize, yn as usize).flags & super::slice::INTRA == 0
    }

    fn ref_poc(&self, list: usize, idx: i8) -> Option<(i32, bool)> {
        self.slice.lists[list].get(idx as usize).map(|r| (r.poc, r.long))
    }

    /// The merge candidate `idx` (8.5.3.2.2).
    fn merge(&self, pb: Pb, part: Part, idx: usize) -> Motion {
        let single = self.pps.log2_parallel_merge_level > 2 && pb.ncb == 8;
        let pb = if single { Pb { x: pb.xc, y: pb.yc, w: 8, h: 8, part_idx: 0, ..pb } } else { pb };
        let (x, y, w, h) = (pb.x as isize, pb.y as isize, pb.w as isize, pb.h as isize);
        let level = self.pps.log2_parallel_merge_level;
        let same_region = |xn: isize, yn: isize| (x >> level) == (xn >> level) && (y >> level) == (yn >> level);
        let get = |xn: isize, yn: isize| -> Option<Motion> {
            (!same_region(xn, yn) && self.pb_available(pb, xn, yn)).then(|| self.motion(xn as usize, yn as usize))
        };
        let mut list = [Motion::INTRA; 5];
        let mut count = 0usize;
        let second = pb.part_idx == 1 && !single;
        let a1 = if second && matches!(part, Part::Nx2N | Part::NLx2N | Part::NRx2N) { None } else { get(x - 1, y + h - 1) };
        fn push(m: Motion, list: &mut [Motion; 5], count: &mut usize) {
            if *count < 5 {
                list[*count] = m;
                *count += 1;
            }
        }
        if let Some(m) = a1 {
            push(m, &mut list, &mut count);
        }
        // Each is pruned against its neighbours as found, pruned or not.
        let b1_found = if second && matches!(part, Part::P2NxN | Part::P2NxnU | Part::P2NxnD) { None } else { get(x + w - 1, y - 1) };
        let differs = |m: &Motion, other: Option<Motion>| other.is_none_or(|o| !o.same(m));
        let b1 = b1_found.filter(|m| differs(m, a1));
        if let Some(m) = b1 {
            push(m, &mut list, &mut count);
        }
        let b0 = get(x + w, y - 1).filter(|m| differs(m, b1_found));
        if let Some(m) = b0 {
            push(m, &mut list, &mut count);
        }
        let a0 = get(x - 1, y + h).filter(|m| differs(m, a1));
        if let Some(m) = a0 {
            push(m, &mut list, &mut count);
        }
        if count < 4 {
            let b2 = get(x - 1, y - 1).filter(|m| differs(m, a1) && differs(m, b1_found));
            if let Some(m) = b2 {
                push(m, &mut list, &mut count);
            }
        }
        let b_slice = self.h.kind == hevc::B;
        if count <= idx && self.h.temporal_mvp {
            let l0 = self.temporal(pb, 0, 0);
            let l1 = if b_slice { self.temporal(pb, 1, 0) } else { None };
            if l0.is_some() || l1.is_some() {
                let mut m = Motion::INTRA;
                if let Some(mv) = l0 {
                    m.mv[0] = mv;
                    m.ref_idx[0] = 0;
                }
                if let Some(mv) = l1 {
                    m.mv[1] = mv;
                    m.ref_idx[1] = 0;
                }
                push(m, &mut list, &mut count);
            }
        }
        let max = self.max_merge;
        if count <= idx && b_slice && count > 1 && count < max {
            let original = count;
            for &(i0, i1) in COMBINE.iter().take(original * (original - 1)) {
                if count == max {
                    break;
                }
                let (a, b) = (list[i0], list[i1]);
                if a.uses(0) && b.uses(1) {
                    let differ = self.ref_poc(0, a.ref_idx[0]).map(|r| r.0) != self.ref_poc(1, b.ref_idx[1]).map(|r| r.0)
                        || a.mv[0] != b.mv[1];
                    if differ {
                        let m = Motion { mv: [a.mv[0], b.mv[1]], ref_idx: [a.ref_idx[0], b.ref_idx[1]], slice: 0 };
                        push(m, &mut list, &mut count);
                    }
                }
            }
        }
        if count <= idx {
            let refs = if b_slice {
                (self.h.num_ref_idx_minus1[0].min(self.h.num_ref_idx_minus1[1]) + 1) as usize
            } else {
                self.h.num_ref_idx_minus1[0] as usize + 1
            };
            let mut zero = 0;
            while count <= idx {
                let r = if zero < refs { zero as i8 } else { 0 };
                push(Motion { mv: [[0; 2]; 2], ref_idx: [r, if b_slice { r } else { -1 }], slice: 0 }, &mut list, &mut count);
                zero += 1;
            }
        }
        list[idx.min(4)]
    }

    /// The motion vector predictor `flag` of `list` for reference `ref_idx` (8.5.3.2.6).
    fn amvp(&self, pb: Pb, list: usize, ref_idx: usize, flag: usize) -> [i16; 2] {
        let Some(target) = self.slice.lists[list].get(ref_idx) else {
            return [0, 0];
        };
        let (x, y, w, h) = (pb.x as isize, pb.y as isize, pb.w as isize, pb.h as isize);
        let poc = self.pic.poc;
        let other = 1 - list;
        // A candidate as it is: the same picture in either list.
        let plain = |m: &Motion| -> Option<[i16; 2]> {
            for l in [list, other] {
                if m.uses(l) && self.ref_poc(l, m.ref_idx[l]).is_some_and(|r| r.0 == target.poc) {
                    return Some(m.mv[l]);
                }
            }
            None
        };
        // A candidate scaled to the target's distance.
        let scaled = |m: &Motion| -> Option<[i16; 2]> {
            for l in [list, other] {
                if let Some((rpoc, long)) = m.uses(l).then(|| self.ref_poc(l, m.ref_idx[l])).flatten()
                    && long == target.long
                {
                    let mv = m.mv[l];
                    return Some(if long || target.long { mv } else { scale(mv, poc - rpoc, poc - target.poc) });
                }
            }
            None
        };
        let at = |xn: isize, yn: isize| self.pb_available(pb, xn, yn).then(|| self.motion(xn as usize, yn as usize));
        let a_blocks = [at(x - 1, y + h), at(x - 1, y + h - 1)];
        let is_scaled = a_blocks.iter().any(Option::is_some);
        let mut a = a_blocks.iter().flatten().find_map(plain);
        if a.is_none() {
            a = a_blocks.iter().flatten().find_map(scaled);
        }
        let b_blocks = [at(x + w, y - 1), at(x + w - 1, y - 1), at(x - 1, y - 1)];
        let mut b = b_blocks.iter().flatten().find_map(plain);
        if !is_scaled {
            if b.is_some() && a.is_none() {
                a = b;
            }
            b = b_blocks.iter().flatten().find_map(scaled);
        }
        let mut cands = [[0i16; 2]; 2];
        let mut count = 0;
        if let Some(a) = a {
            cands[count] = a;
            count += 1;
        }
        if let Some(b) = b
            && a != Some(b)
        {
            cands[count] = b;
            count += 1;
        }
        if count < 2
            && flag >= count
            && let Some(col) = self.temporal(pb, list, ref_idx)
        {
            cands[count] = col;
        }
        cands[flag]
    }

    /// The collocated motion vector for `list` and `ref_idx` (8.5.3.2.8).
    fn temporal(&self, pb: Pb, list: usize, ref_idx: usize) -> Option<[i16; 2]> {
        if !self.h.temporal_mvp {
            return None;
        }
        let col_list = if self.h.kind == hevc::B && !self.h.collocated_from_l0 { 1 } else { 0 };
        let col = self.slice.lists[col_list].get(self.h.collocated_ref_idx as usize)?;
        let (xb, yb) = (pb.x + pb.w, pb.y + pb.h);
        if pb.y >> self.l.ctb_log2 == yb >> self.l.ctb_log2 && yb < self.l.height && xb < self.l.width {
            let found = self.col_mv(col, (xb >> 4) << 4, (yb >> 4) << 4, list, ref_idx);
            if found.is_some() {
                return found;
            }
        }
        self.col_mv(col, ((pb.x + pb.w / 2) >> 4) << 4, ((pb.y + pb.h / 2) >> 4) << 4, list, ref_idx)
    }

    fn col_mv(&self, col: &RefPic, x: usize, y: usize, list: usize, ref_idx: usize) -> Option<[i16; 2]> {
        let cp = &*col.pic;
        if cp.width != self.pic.width || cp.height != self.pic.height || cp.id == self.pic.id {
            return None;
        }
        let ctb = self.l.ctb;
        cp.wait((y / ctb + 1) * ctb);
        let m = cp.motion_at(x, y);
        if m.intra() {
            return None;
        }
        let l = if !m.uses(0) {
            1
        } else if !m.uses(1) {
            0
        } else if self.no_backward {
            list
        } else {
            self.h.collocated_from_l0 as usize
        };
        let &(col_ref_poc, col_long) = cp.slices.get(m.slice as usize)?[l].get(m.ref_idx[l] as usize)?;
        let target = self.slice.lists[list].get(ref_idx)?;
        if target.long != col_long {
            return None;
        }
        let (col_diff, cur_diff) = (cp.poc - col_ref_poc, self.pic.poc - target.poc);
        if target.long || col_diff == cur_diff {
            Some(m.mv[l])
        } else {
            Some(scale(m.mv[l], col_diff, cur_diff))
        }
    }

    /// Whether the samples `mv` points at from the block `pb` are decoded
    /// in its slice and tile, as prediction from the picture itself needs
    /// (8.5.3.2.1).
    fn copy_allowed(&self, pb: Pb, mv: [i16; 2]) -> bool {
        let (sx, sy) = (self.sx, self.sy);
        // Chroma at half sample positions reaches a sample further.
        let frac = |k: usize, s: u32| self.cat != 0 && ((mv[k] as i32 * 2) >> s) & 7 != 0;
        let (ox, oy) = (if frac(0, sx) { 2 } else { 0 }, if frac(1, sy) { 2 } else { 0 });
        let (x0, y0) = (pb.x as isize + (mv[0] as isize >> 2) - ox, pb.y as isize + (mv[1] as isize >> 2) - oy);
        let (x1, y1) = (x0 + pb.w as isize - 1 + 2 * ox, y0 + pb.h as isize - 1 + 2 * oy);
        if !self.available(pb.xc, pb.yc, x0, y0) || !self.available(pb.xc, pb.yc, x1, y1) {
            return false;
        }
        let log2 = self.l.ctb_log2;
        let ((cx, cy), (bx, by)) = ((pb.xc >> log2, pb.yc >> log2), (x1 as usize >> log2, y1 as usize >> log2));
        bx as isize - cx as isize <= cy as isize - by as isize
    }

    /// Prediction samples of component `ci` of the block at `px`, `py` in
    /// its plane from the picture itself, before the in-loop filters.
    #[allow(clippy::too_many_arguments)]
    fn copy_block(&mut self, ci: usize, px: usize, py: usize, pw: usize, ph: usize, mv: [i32; 2], out: usize, depth: u32) {
        let pic = self.pic;
        let (buf, stride, height, shift) = match ci {
            0 => (&pic.luma, pic.width, pic.height, 2),
            1 => (&pic.cb, pic.cw, pic.ch, 3),
            _ => (&pic.cr, pic.cw, pic.ch, 3),
        };
        let mask = (1 << shift) - 1;
        let (rx, ry) = (px as isize + (mv[0] as isize >> shift), py as isize + (mv[1] as isize >> shift));
        // Only what the filter taps reach, inside the plane.
        let taps = if ci == 0 { (3, 4) } else { (1, 2) };
        let reach = |at: isize, size: usize, frac: bool, limit: usize| {
            let (before, after) = if frac { taps } else { (0, 0) };
            let lo = (at - before).clamp(0, limit as isize) as usize;
            (lo, ((at + size as isize + after).clamp(0, limit as isize) as usize).max(lo))
        };
        let (wx0, wx1) = reach(rx, pw, mv[0] & mask != 0, stride);
        let (wy0, wy1) = reach(ry, ph, mv[1] & mask != 0, height);
        let (ww, wh) = (wx1 - wx0, wy1 - wy0);
        if ww == 0 || wh == 0 {
            return;
        }
        let window = &mut self.t.copy;
        window.resize(ww * wh, 0);
        for j in 0..wh {
            let at = (wy0 + j) * stride + wx0;
            // SAFETY: Decoded samples of this slice and tile (see `copy_allowed`),
            // which no thread writes any more until the filters run.
            window[j * ww..j * ww + ww].copy_from_slice(unsafe { buf.read(at..at + ww) });
        }
        let plane = Plane { data: &window[..ww * wh], stride: ww, width: ww, height: wh };
        let (x, y) = ((rx - wx0 as isize).max(0) as usize, (ry - wy0 as isize).max(0) as usize);
        let frac = [mv[0] & mask, mv[1] & mask];
        let out = &mut self.t.pred[out][..pw * ph];
        if ci == 0 {
            inter::luma(&plane, x, y, frac.map(|v| v as i16), pw, ph, depth, out, &mut self.t.mc);
        } else {
            inter::chroma(&plane, x, y, frac, pw, ph, depth, out, &mut self.t.mc);
        }
    }

    /// Predicts the samples of a block from its references (8.5.3.3).
    fn compensate(&mut self, pb: Pb, m: &Motion) {
        let (x, y, w, h) = (pb.x, pb.y, pb.w, pb.h);
        let pic = self.pic;
        let same = |r: &RefPic| r.pic.width == pic.width && r.pic.height == pic.height && r.pic.chroma == pic.chroma;
        let mut refs: [Option<RefPic>; 2] =
            [0, 1].map(|l| m.uses(l).then(|| self.slice.lists[l].get(m.ref_idx[l] as usize).cloned()).flatten());
        let own = [0, 1].map(|l| refs[l].as_ref().is_some_and(|r| r.pic.id == pic.id));
        for l in 0..2 {
            if own[l] && !self.copy_allowed(pb, m.mv[l]) {
                refs[l] = None;
            }
        }
        let (sx, sy) = (self.sx, self.sy);
        // The chroma vector in eighths of a chroma sample.
        let mv_c = |mv: [i16; 2]| [(mv[0] as i32 * 2) >> sx, (mv[1] as i32 * 2) >> sy];
        for (l, r) in refs.iter().enumerate() {
            if let Some(r) = r.as_ref().filter(|r| same(r) && !own[l]) {
                let mv = m.mv[l];
                let luma_need = y as i64 + h as i64 + (mv[1] as i64 >> 2) + 4;
                let chroma_need = if self.cat != 0 {
                    ((((y + h) >> sy) as i64 + (mv_c(mv)[1] as i64 >> 3) + 3) << sy) + (1 << sy) - 1
                } else {
                    0
                };
                let need = luma_need.max(chroma_need).clamp(1, pic.height as i64) as usize;
                r.pic.wait(need);
            }
        }
        let planes = if self.cat != 0 { 3 } else { 1 };
        for ci in 0..planes {
            let (sx, sy) = if ci == 0 { (0, 0) } else { (sx, sy) };
            let (px, py, pw, ph) = (x >> sx, y >> sy, w >> sx, h >> sy);
            let depth = if ci == 0 { self.depth_y } else { self.depth_c };
            let mut got = [false; 2];
            for (l, r) in refs.iter().enumerate() {
                let Some(r) = r.as_ref().filter(|r| same(r)) else {
                    continue;
                };
                if own[l] {
                    let mv = if ci == 0 { m.mv[l].map(|v| v as i32) } else { mv_c(m.mv[l]) };
                    self.copy_block(ci, px, py, pw, ph, mv, l, depth);
                    got[l] = true;
                    continue;
                }
                let p = &*r.pic;
                let out = &mut self.t.pred[l][..pw * ph];
                if ci == 0 {
                    let plane = Plane { data: p.luma_rows(), stride: p.width, width: p.width, height: p.height };
                    inter::luma(&plane, px, py, m.mv[l], pw, ph, depth, out, &mut self.t.mc);
                } else {
                    let plane = Plane { data: p.chroma_rows(ci - 1), stride: p.cw, width: p.cw, height: p.ch };
                    inter::chroma(&plane, px, py, mv_c(m.mv[l]), pw, ph, depth, out, &mut self.t.mc);
                }
                got[l] = true;
            }
            let weights: Option<[Weight; 2]> = self.weights.as_ref().map(|ws| {
                [0, 1].map(|l| {
                    ws[l].get(m.ref_idx[l].max(0) as usize).map_or(Weight { w: 1, o: 0, log2: 0 }, |w| w[ci])
                })
            });
            let stride = if ci == 0 { pic.width } else { pic.cw };
            let buf = match ci {
                0 => &pic.luma,
                1 => &pic.cb,
                _ => &pic.cr,
            };
            // SAFETY: The block's rows aren't published and no other slice of them lives.
            let out = unsafe { buf.write(py * stride + px..(py + ph - 1) * stride + px + pw) };
            let (p0, p1) = (got[0].then(|| &self.t.pred[0][..pw * ph]), got[1].then(|| &self.t.pred[1][..pw * ph]));
            inter::store(out, stride, pw, ph, p0, p1, weights, depth);
        }
    }
}

/// mvd_coding() (7.3.8.9).
fn mvd_coding(c: &mut Cabac) -> [i32; 2] {
    let g0 = [c.decision(MVD_GT0) == 1, c.decision(MVD_GT0) == 1];
    let g1 = [g0[0] && c.decision(MVD_GT1) == 1, g0[1] && c.decision(MVD_GT1) == 1];
    let mut out = [0i32; 2];
    for k in 0..2 {
        if g0[k] {
            let abs = if g1[k] { 2 + exp_golomb(c, 1) as i64 } else { 1 };
            let v = if c.bypass() == 1 { -abs } else { abs };
            out[k] = v.clamp(-(1 << 15), (1 << 15) - 1) as i32;
        }
    }
    out
}
