//! Transform trees (7.3.8.8 to 7.3.8.12): residual coding, scaling,
//! intra prediction of transform blocks, reconstruction and the
//! boundary strengths of the deblocking filter (8.7.2.4).

use super::cabac::Cabac;
use super::intra;
use super::picture::Motion;
use super::slice::{CuInfo, Dec, Part, CODED, INTRA};
use super::tables::*;
use super::transform;

impl Dec<'_> {
    /// transform_tree().
    #[allow(clippy::too_many_arguments)]
    pub(super) fn transform_tree(
        &mut self,
        c: &mut Cabac,
        cu: &CuInfo,
        x0: usize,
        y0: usize,
        xb: usize,
        yb: usize,
        log2: u32,
        depth: u32,
        blk: usize,
        parent: [bool; 2],
    ) -> Result<(), ()> {
        let max_tb = self.sps.log2_min_tb + self.sps.log2_diff_max_min_tb;
        let intra_split = cu.intra && cu.part == Part::NxN;
        let split = if log2 <= max_tb && log2 > self.sps.log2_min_tb && depth < cu.max_depth && !(intra_split && depth == 0) {
            c.decision(SPLIT_TRANSFORM + (5 - log2 as usize).min(2)) == 1
        } else {
            let inter_split = self.sps.max_transform_depth_inter == 0 && !cu.intra && cu.part != Part::P2Nx2N && depth == 0;
            log2 > max_tb || (intra_split && depth == 0) || inter_split
        };
        let mut cbf = parent;
        if log2 > 2 {
            for (k, f) in cbf.iter_mut().enumerate() {
                *f = (depth == 0 || parent[k]) && c.decision(CBF_CHROMA + (depth as usize).min(3)) == 1;
            }
        }
        if split && log2 > 2 {
            let half = 1usize << (log2 - 1);
            for (i, (dx, dy)) in [(0, 0), (half, 0), (0, half), (half, half)].into_iter().enumerate() {
                self.transform_tree(c, cu, x0 + dx, y0 + dy, x0, y0, log2 - 1, depth + 1, i, cbf)?;
            }
            return Ok(());
        }
        let luma = if cu.intra || depth != 0 || cbf[0] || cbf[1] { c.decision(CBF_LUMA + (depth == 0) as usize) == 1 } else { true };
        self.transform_unit(c, cu, x0, y0, xb, yb, log2, blk, luma, cbf)
    }

    /// transform_unit() and the reconstruction of its blocks.
    #[allow(clippy::too_many_arguments)]
    fn transform_unit(
        &mut self,
        c: &mut Cabac,
        cu: &CuInfo,
        x0: usize,
        y0: usize,
        xb: usize,
        yb: usize,
        log2: u32,
        blk: usize,
        luma: bool,
        cbf: [bool; 2],
    ) -> Result<(), ()> {
        let size = 1usize << log2;
        let mode = self.block(x0, y0).mode as u32;
        if cu.intra {
            self.predict(x0, y0, log2, 0, mode);
        }
        if luma || cbf[0] || cbf[1] {
            if self.pps.cu_qp_delta && !self.qp_delta_coded {
                let mut abs = 0;
                while abs < 5 && c.decision(QP_DELTA + (abs > 0) as usize) == 1 {
                    abs += 1;
                }
                if abs == 5 {
                    abs += exp_golomb(c, 0);
                }
                let negative = abs > 0 && c.bypass() == 1;
                let range = 26 + 3 * (self.depth_y as i32 - 8);
                let delta = if negative { -(abs as i32) } else { abs as i32 };
                if !(-range - 1..=range).contains(&delta) {
                    return Err(());
                }
                self.qp_delta = delta;
                self.qp_delta_coded = true;
                self.update_qp();
            }
            if luma {
                self.residual(c, x0, y0, log2, 0, cu.intra, mode)?;
            }
        }
        self.tu_edges(cu, x0, y0, size, luma);
        let chroma = if log2 > 2 {
            Some((x0 / 2, y0 / 2, log2 - 1))
        } else if blk == 3 {
            Some((xb / 2, yb / 2, 2))
        } else {
            None
        };
        if let Some((xc, yc, log2c)) = chroma {
            for (k, &coded) in cbf.iter().enumerate() {
                if cu.intra {
                    self.predict(xc, yc, log2c, 1 + k, self.chroma_mode);
                }
                if coded {
                    self.residual(c, xc, yc, log2c, 1 + k, cu.intra, self.chroma_mode)?;
                }
            }
        }
        Ok(())
    }

    /// The plane of component `ci`: samples, stride and height.
    fn plane(&self, ci: usize) -> (&super::picture::Shared<u16>, usize, usize) {
        match ci {
            0 => (&self.pic.luma, self.pic.width, self.pic.height),
            1 => (&self.pic.cb, self.pic.width / 2, self.pic.height / 2),
            _ => (&self.pic.cr, self.pic.width / 2, self.pic.height / 2),
        }
    }

    /// Intra prediction of the `ci` block at `xc`, `yc` in its plane.
    pub(super) fn predict(&mut self, xc: usize, yc: usize, log2: u32, ci: usize, mode: u32) {
        let n = 1usize << log2;
        let scale = if ci == 0 { 1 } else { 2 };
        let (xl, yl) = (xc * scale, yc * scale);
        let unit = 4 / scale;
        let (buf, stride, height) = self.plane(ci);
        let width = stride;
        let depth = if ci == 0 { self.depth_y } else { self.depth_c };
        let constrained = self.pps.constrained_intra_pred;
        let mut p = [0u16; 4 * 32 + 1];
        let p = &mut p[..4 * n + 1];
        let mut avail = [false; 4 * 32 / 2 + 1];
        let units = 4 * n / unit + 1;
        let avail = &mut avail[..units];
        let ok = |this: &Self, x: isize, y: isize| -> bool {
            this.available(xl, yl, x * scale as isize, y * scale as isize)
                && (!constrained || this.block((x * scale as isize) as usize, (y * scale as isize) as usize).flags & INTRA != 0)
        };
        let read = |at: usize| -> u16 {
            // SAFETY: Samples of this picture's unpublished rows; only this
            // thread writes them and no mutable slice lives now.
            unsafe { buf.read(at..at + 1)[0] }
        };
        // Left column, bottom up.
        let left_units = 2 * n / unit;
        for k in 0..left_units {
            let y_top = yc as isize + (2 * n - (k + 1) * unit) as isize;
            if ok(self, xc as isize - 1, y_top) {
                avail[k] = true;
                for j in 0..unit {
                    let y = y_top as usize + unit - 1 - j;
                    if y < height {
                        p[k * unit + j] = read(y * stride + xc - 1);
                    }
                }
            }
        }
        if ok(self, xc as isize - 1, yc as isize - 1) {
            avail[left_units] = true;
            p[2 * n] = read((yc - 1) * stride + xc - 1);
        }
        for k in 0..left_units {
            let x0 = xc + k * unit;
            if ok(self, x0 as isize, yc as isize - 1) {
                avail[left_units + 1 + k] = true;
                for j in 0..unit {
                    if x0 + j < width {
                        p[2 * n + 1 + k * unit + j] = read((yc - 1) * stride + x0 + j);
                    }
                }
            }
        }
        intra::substitute(p, avail, unit, depth);
        let end = (yc + n - 1) * stride + xc + n;
        // SAFETY: The block's rows aren't published and no other slice of them lives.
        let out = unsafe { buf.write(yc * stride + xc..end) };
        intra::predict(p, n, mode, ci == 0, self.sps.strong_intra_smoothing, depth, out, stride);
    }

    /// residual_coding() of a block at `xc`, `yc` in the plane of `ci`, then
    /// its reconstruction on the prediction there.
    #[allow(clippy::too_many_arguments)]
    fn residual(&mut self, c: &mut Cabac, xc: usize, yc: usize, log2: u32, ci: usize, intra: bool, mode: u32) -> Result<(), ()> {
        let n = 1usize << log2;
        let chroma = ci > 0;
        let skip = self.pps.transform_skip && !self.bypass && log2 == 2 && c.decision(TRANSFORM_SKIP + chroma as usize) == 1;
        // last_sig_coeff_x/y_prefix and suffix.
        let (offset, shift) = if chroma { (15, log2 - 2) } else { (3 * (log2 as usize - 2) + ((log2 as usize - 1) >> 2), (log2 + 1) >> 2) };
        let max = (log2 << 1) - 1;
        let mut prefix = [0u32; 2];
        for (k, base) in [LAST_X, LAST_Y].into_iter().enumerate() {
            while prefix[k] < max && c.decision(base + offset + (prefix[k] >> shift) as usize) == 1 {
                prefix[k] += 1;
            }
        }
        let mut last = [0usize; 2];
        for k in 0..2 {
            let p = prefix[k];
            last[k] = if p > 3 {
                let len = (p >> 1) - 1;
                ((1 << len) * (2 + (p & 1)) + c.bypass_bits(len)) as usize
            } else {
                p as usize
            };
        }
        let scan = if intra && (log2 == 2 || (log2 == 3 && !chroma)) {
            match mode {
                6..=14 => 2,
                22..=30 => 1,
                _ => 0,
            }
        } else {
            0
        };
        if scan == 2 {
            last.swap(0, 1);
        }
        let (lx, ly) = (last[0], last[1]);
        if lx >= n || ly >= n {
            return Err(());
        }
        let sub_scan: &[(u8, u8)] = match log2 {
            2 => &[(0, 0)],
            3 => &SCAN2[scan],
            4 => &SCAN_SUB4,
            _ => &SCAN_SUB8,
        };
        let pos_scan = &SCAN4[scan];
        let subs = n / 4;
        let last_sub = sub_scan.iter().position(|&(x, y)| x as usize == lx / 4 && y as usize == ly / 4).ok_or(())?;
        let last_pos = pos_scan.iter().position(|&(x, y)| x as usize == lx % 4 && y as usize == ly % 4).ok_or(())?;

        // Dequantisation (8.6.2, 8.6.3).
        let depth = if chroma { self.depth_c } else { self.depth_y };
        let qp = self.qp_for(ci);
        let bd_shift = depth as i32 + log2 as i32 - 5;
        let lists = self.g.scales.as_ref().filter(|_| self.g.scaling && !(skip && n > 4)).map(|(_, s)| &s.m[log2 as usize - 2][3 * (!intra) as usize + ci]);
        let scale = (LEVEL_SCALE[(qp % 6) as usize] as i64) << (qp / 6);
        let round = 1i64 << (bd_shift - 1);
        let bypass = self.bypass;
        let hiding = self.pps.sign_data_hiding && !bypass;

        let coeffs = &mut self.t.coeffs;
        coeffs[..n * n].fill(0);
        let mut csbf = [[false; 8]; 8];
        let mut greater1_ctx = 1u32;
        let (mut max_x, mut max_y) = (0usize, 0usize);
        for i in (0..=last_sub).rev() {
            let (xs, ys) = (sub_scan[i].0 as usize, sub_scan[i].1 as usize);
            let right = xs + 1 < subs && csbf[ys][xs + 1];
            let below = ys + 1 < subs && csbf[ys + 1][xs];
            let mut infer_dc = false;
            if i < last_sub && i > 0 {
                let inc = (right || below) as usize + if chroma { 2 } else { 0 };
                csbf[ys][xs] = c.decision(CODED_SUB_BLOCK + inc) == 1;
                infer_dc = true;
            } else {
                csbf[ys][xs] = true;
            }
            // Positions of significant coefficients, scan order descending.
            let mut sig = [0u8; 16];
            let mut count = 0;
            let mut start = 15isize;
            if i == last_sub {
                sig[0] = last_pos as u8;
                count = 1;
                start = last_pos as isize - 1;
            }
            if csbf[ys][xs] {
                let prev = right as u32 | (below as u32) << 1;
                for pos in (0..=start).rev() {
                    let pos = pos as usize;
                    let (xp, yp) = (pos_scan[pos].0 as usize, pos_scan[pos].1 as usize);
                    let (x, y) = (xs * 4 + xp, ys * 4 + yp);
                    if pos > 0 || !infer_dc {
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
                        if c.decision(SIG + ctx + if chroma { 27 } else { 0 }) == 1 {
                            sig[count] = pos as u8;
                            count += 1;
                            infer_dc = false;
                        }
                    } else {
                        sig[count] = 0;
                        count += 1;
                    }
                }
            }
            if count == 0 {
                continue;
            }
            // coeff_abs_level_greater1_flag and greater2_flag.
            let mut set = if i == 0 || chroma { 0 } else { 2 };
            if greater1_ctx == 0 {
                set += 1;
            }
            greater1_ctx = 1;
            let mut level = [1i64; 16];
            let mut first_g1 = None;
            let gt1_base = GT1 + if chroma { 16 } else { 0 };
            for (k, lv) in level.iter_mut().enumerate().take(count.min(8)) {
                let g = c.decision(gt1_base + set * 4 + greater1_ctx as usize) == 1;
                if g {
                    *lv = 2;
                    greater1_ctx = 0;
                    first_g1.get_or_insert(k);
                } else if greater1_ctx > 0 && greater1_ctx < 3 {
                    greater1_ctx += 1;
                }
            }
            if let Some(k) = first_g1
                && c.decision(GT2 + set + if chroma { 4 } else { 0 }) == 1
            {
                level[k] = 3;
            }
            let (first_pos, last_pos_sig) = (sig[count - 1] as isize, sig[0] as isize);
            let hidden = hiding && last_pos_sig - first_pos > 3;
            let sign_count = if hidden { count - 1 } else { count };
            let signs = c.bypass_bits(sign_count as u32);
            let mut rice = 0u32;
            let mut sum = 0i64;
            for k in 0..count {
                let base = level[k];
                let threshold = if k < 8 { if Some(k) == first_g1 { 3 } else { 2 } } else { 1 };
                let mut abs = base;
                if base == threshold {
                    let rem = remaining(c, rice);
                    abs = base + rem;
                    if abs > 3 * (1i64 << rice) {
                        rice = (rice + 1).min(4);
                    }
                }
                sum += abs;
                let mut v = abs;
                if k < sign_count {
                    if (signs >> (sign_count - 1 - k)) & 1 == 1 {
                        v = -v;
                    }
                } else if sum & 1 == 1 {
                    v = -v;
                }
                let pos = sig[k] as usize;
                let (x, y) = (xs * 4 + pos_scan[pos].0 as usize, ys * 4 + pos_scan[pos].1 as usize);
                let d = if bypass {
                    v.clamp(-32768, 32767)
                } else {
                    let m = lists.map_or(16, |l| l[y * n + x] as i64);
                    ((v.clamp(-(1 << 24), 1 << 24) * m * scale + round) >> bd_shift).clamp(-32768, 32767)
                };
                coeffs[y * n + x] = d as i32;
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
        let res = &mut self.t.coeffs[..n * n];
        if !bypass {
            if skip {
                transform::skip(res, log2, depth);
            } else {
                let dst = intra && !chroma && n == 4;
                transform::inverse(res, log2, dst, depth, max_x + 1, max_y + 1);
            }
        }
        let (buf, stride, _) = self.plane(ci);
        let max = (1i32 << depth) - 1;
        for y in 0..n {
            let at = (yc + y) * stride + xc;
            // SAFETY: The block's rows aren't published and no other slice of them lives.
            let row = unsafe { buf.write(at..at + n) };
            for (o, &r) in row.iter_mut().zip(&self.t.coeffs[y * n..y * n + n]) {
                *o = (*o as i32 + r).clamp(0, max) as u16;
            }
        }
        Ok(())
    }

    /// Qp′Y, Qp′Cb or Qp′Cr of the current CU (8.6.1).
    fn qp_for(&self, ci: usize) -> i32 {
        let offset_y = 6 * (self.depth_y as i32 - 8);
        if ci == 0 {
            return self.qp_y + offset_y;
        }
        let offset_c = 6 * (self.depth_c as i32 - 8);
        let extra = if ci == 1 { self.pps.cb_qp_offset + self.h.cb_qp_offset } else { self.pps.cr_qp_offset + self.h.cr_qp_offset };
        let qpi = (self.qp_y + extra).clamp(-offset_c, 57);
        chroma_qp(qpi) + offset_c
    }

    /// Whether the deblocking filter may cross the edge left of or above `x`, `y` (8.7.2.3).
    fn edge_allowed(&self, x: usize, y: usize, vertical: bool) -> bool {
        let (xp, yp) = if vertical { (x.wrapping_sub(1), y) } else { (x, y.wrapping_sub(1)) };
        if xp >= self.l.width || yp >= self.l.height {
            return false;
        }
        let (q, p) = (self.l.ctb_of(x, y), self.l.ctb_of(xp, yp));
        if q == p {
            return true;
        }
        if self.l.tile[q] != self.l.tile[p] && !self.pps.loop_filter_across_tiles {
            return false;
        }
        self.g.ctb_addr.get(q) == self.g.ctb_addr.get(p) || self.h.loop_filter_across_slices
    }

    /// Marks a transform block and finds the strengths of its left and top edges.
    fn tu_edges(&mut self, cu: &CuInfo, x0: usize, y0: usize, size: usize, coded: bool) {
        if coded {
            let w4 = self.g.w4;
            for y in (y0 >> 2)..((y0 + size) >> 2) {
                for i in y * w4 + (x0 >> 2)..y * w4 + ((x0 + size) >> 2) {
                    let mut b = self.g.blocks.get(i);
                    b.flags |= CODED;
                    self.g.blocks.set(i, b);
                }
            }
        }
        if self.h.deblocking_disabled {
            return;
        }
        let w4 = self.g.w4;
        if x0.is_multiple_of(8) && (x0 != cu.x0 || self.edge_allowed(x0, y0, true)) {
            for y in (y0..y0 + size).step_by(4) {
                let bs = self.strength(x0, y, true, true);
                let at = (y >> 2) * w4 + (x0 >> 2);
                self.g.bs_v.set(at, self.g.bs_v.get(at).max(bs));
            }
        }
        if y0.is_multiple_of(8) && (y0 != cu.y0 || self.edge_allowed(x0, y0, false)) {
            for x in (x0..x0 + size).step_by(4) {
                let bs = self.strength(x, y0, false, true);
                let at = (y0 >> 2) * w4 + (x >> 2);
                self.g.bs_h.set(at, self.g.bs_h.get(at).max(bs));
            }
        }
    }

    /// The edges of a coding unit without residuals: one transform block.
    pub(super) fn cu_edges(&mut self, x0: usize, y0: usize, size: usize) {
        let cu = CuInfo { x0, y0, intra: false, part: Part::P2Nx2N, max_depth: 0 };
        self.tu_edges(&cu, x0, y0, size, false);
    }

    /// Strengths of the prediction block edges inside an inter coding unit.
    pub(super) fn pu_edges(&mut self, x0: usize, y0: usize, size: usize, part: Part) {
        if self.h.deblocking_disabled {
            return;
        }
        let (half, quarter) = (size / 2, size / 4);
        let vertical = match part {
            Part::Nx2N | Part::NxN => Some(half),
            Part::NLx2N => Some(quarter),
            Part::NRx2N => Some(size - quarter),
            _ => None,
        };
        let horizontal = match part {
            Part::P2NxN | Part::NxN => Some(half),
            Part::P2NxnU => Some(quarter),
            Part::P2NxnD => Some(size - quarter),
            _ => None,
        };
        let w4 = self.g.w4;
        if let Some(d) = vertical.filter(|d| (x0 + d).is_multiple_of(8)) {
            for y in (y0..y0 + size).step_by(4) {
                let bs = self.strength(x0 + d, y, true, false);
                self.g.bs_v.set((y >> 2) * w4 + ((x0 + d) >> 2), bs);
            }
        }
        if let Some(d) = horizontal.filter(|d| (y0 + d).is_multiple_of(8)) {
            for x in (x0..x0 + size).step_by(4) {
                let bs = self.strength(x, y0 + d, false, false);
                self.g.bs_h.set(((y0 + d) >> 2) * w4 + (x >> 2), bs);
            }
        }
    }

    /// bS of the edge left of or above the 4x4 block at `x`, `y`.
    fn strength(&self, x: usize, y: usize, vertical: bool, transform: bool) -> u8 {
        let (xp, yp) = if vertical { (x - 1, y) } else { (x, y - 1) };
        let (p, q) = (self.block(xp, yp).flags, self.block(x, y).flags);
        if (p | q) & INTRA != 0 {
            return 2;
        }
        if transform && (p | q) & CODED != 0 {
            return 1;
        }
        self.motion_strength(self.motion(xp, yp), self.motion(x, y))
    }

    /// The picture a block's reference index points at.
    fn ref_id(&self, m: &Motion, list: usize) -> Option<u32> {
        if !m.uses(list) {
            return None;
        }
        let slice = self.job.slices.get(m.slice as usize)?;
        slice.lists[list].get(m.ref_idx[list] as usize).map(|r| r.pic.id)
    }

    fn motion_strength(&self, p: Motion, q: Motion) -> u8 {
        let far = |a: [i16; 2], b: [i16; 2]| (a[0] as i32 - b[0] as i32).abs() >= 4 || (a[1] as i32 - b[1] as i32).abs() >= 4;
        let (p0, p1) = (self.ref_id(&p, 0), self.ref_id(&p, 1));
        let (q0, q1) = (self.ref_id(&q, 0), self.ref_id(&q, 1));
        let np = p0.is_some() as u32 + p1.is_some() as u32;
        let nq = q0.is_some() as u32 + q1.is_some() as u32;
        if np != nq {
            return 1;
        }
        if np == 1 {
            let (rp, mp) = if p0.is_some() { (p0, p.mv[0]) } else { (p1, p.mv[1]) };
            let (rq, mq) = if q0.is_some() { (q0, q.mv[0]) } else { (q1, q.mv[1]) };
            return (rp != rq || far(mp, mq)) as u8;
        }
        let same_set = (p0 == q0 && p1 == q1) || (p0 == q1 && p1 == q0);
        if !same_set {
            return 1;
        }
        if p0 != p1 {
            if p0 == q0 {
                (far(p.mv[0], q.mv[0]) || far(p.mv[1], q.mv[1])) as u8
            } else {
                (far(p.mv[0], q.mv[1]) || far(p.mv[1], q.mv[0])) as u8
            }
        } else {
            let straight = far(p.mv[0], q.mv[0]) || far(p.mv[1], q.mv[1]);
            let crossed = far(p.mv[0], q.mv[1]) || far(p.mv[1], q.mv[0]);
            (straight && crossed) as u8
        }
    }
}

/// k-th order Exp-Golomb in bypass bins.
pub(super) fn exp_golomb(c: &mut Cabac, mut k: u32) -> u32 {
    let mut value = 0u32;
    while k < 31 && c.bypass() == 1 {
        value = value.saturating_add(1 << k);
        k += 1;
    }
    value.saturating_add(c.bypass_bits(k.min(31)))
}

/// coeff_abs_level_remaining (9.3.3.11).
fn remaining(c: &mut Cabac, rice: u32) -> i64 {
    let mut prefix = 0u32;
    while prefix < 32 && c.bypass() == 1 {
        prefix += 1;
    }
    if prefix <= 3 {
        ((prefix << rice) + c.bypass_bits(rice)) as i64
    } else {
        let len = (prefix - 3 + rice).min(31);
        ((((1i64 << (prefix - 3).min(31)) + 2) << rice) + c.bypass_bits(len) as i64).min(1 << 30)
    }
}
