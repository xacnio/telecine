//! Palette mode of the screen content coding extensions: palette_coding()
//! (7.3.8.13), the reconstruction of its samples (8.4.4.2.7) and the
//! palette predictor.

use super::cabac::Cabac;
use super::residual::exp_golomb;
use super::slice::Dec;
use super::tables::*;
use crate::hevc::{Pps, Sps};

/// Entries a palette predictor holds at most (PaletteMaxPredictorSize).
const MAX_PREDICTOR: usize = 128;
/// Samples of the largest palette coding unit, 32x32.
const MAX_SAMPLES: usize = 32 * 32;

/// PredictorPaletteEntries and PredictorPaletteSize: Y, Cb and Cr.
#[derive(Clone, Copy)]
pub(super) struct Predictor {
    len: usize,
    entries: [[u16; 3]; MAX_PREDICTOR],
}

impl Predictor {
    /// The predictor at the start of a slice, tile or wavefront row (9.3.2.3).
    pub fn initial(sps: &Sps, pps: &Pps) -> Self {
        let list = pps.scc.palette_initializers.as_deref().unwrap_or(&sps.scc.palette_initializers);
        let mut p = Self { len: list.len().min(MAX_PREDICTOR), entries: [[0; 3]; MAX_PREDICTOR] };
        p.entries[..p.len].copy_from_slice(&list[..p.len]);
        p
    }
}

/// The traverse scan of a block of `n` x `n` (6.5.5): rows from the top,
/// left to right on even rows and right to left on odd ones.
fn traverse(n: usize, pos: usize) -> (usize, usize) {
    let (y, x) = (pos / n, pos % n);
    (if y % 2 == 0 { x } else { n - 1 - x }, y)
}

/// A TB binarization with `max` (9.3.3.6), in bypass bins.
fn truncated_binary(c: &mut Cabac, max: u32) -> u32 {
    let n = max + 1;
    let k = u32::BITS - 1 - n.leading_zeros();
    let u = (1 << (k + 1)) - n;
    let v = c.bypass_bits(k);
    if v < u { v } else { ((v << 1) | c.bypass()) - u }
}

impl Dec<'_> {
    /// palette_coding() of the coding unit at `x0`, `y0` and its samples.
    pub(super) fn palette_coding(&mut self, c: &mut Cabac, x0: usize, y0: usize, log2: u32) -> Result<(), ()> {
        let n = 1usize << log2;
        let total = n * n;
        let (max_size, max_predictor) = self.sps.scc.palette.map_or((0, 0), |(s, p)| (s as usize, p as usize));
        let comps = if self.cat == 0 { 1 } else { 3 };
        let depths = [self.depth_y, self.depth_c, self.depth_c];
        let predictor = self.palette;

        // The entries reused from the predictor, then the new ones.
        let mut reuse = [false; MAX_PREDICTOR];
        let mut entries = [[0u16; 3]; 64 + 1];
        let mut size = 0;
        let mut i = 0;
        while i < predictor.len && size < max_size {
            let run = exp_golomb(c, 0) as usize;
            if run == 1 {
                break;
            }
            i += run.saturating_sub(1);
            if i >= predictor.len {
                return Err(());
            }
            reuse[i] = true;
            entries[size] = predictor.entries[i];
            size += 1;
            i += 1;
        }
        if size < max_size {
            let signalled = exp_golomb(c, 0) as usize;
            if size + signalled > max_size {
                return Err(());
            }
            for (ci, &depth) in depths.iter().enumerate().take(comps) {
                for e in &mut entries[size..size + signalled] {
                    e[ci] = c.bypass_bits(depth) as u16;
                }
            }
            size += signalled;
        }
        let escape = size == 0 || c.bypass() == 1;
        let max_index = size + escape as usize - 1;

        // The indices of the runs, in the order they start.
        let mut idc = [0u8; MAX_SAMPLES];
        let mut count = 1;
        let (mut final_above, mut transpose) = (false, false);
        if max_index > 0 {
            let rice = 3 + ((max_index as u32 + 1) >> 3);
            let mut prefix = 0;
            while prefix < 4 && c.bypass() == 1 {
                prefix += 1;
            }
            let minus1 = if prefix < 4 {
                ((prefix as u32) << rice) + c.bypass_bits(rice)
            } else {
                (4u32 << rice).saturating_add(exp_golomb(c, rice + 1))
            } as usize;
            if minus1 >= total {
                return Err(());
            }
            count = minus1 + 1;
            for (k, v) in idc.iter_mut().enumerate().take(count) {
                let max = max_index - (k > 0) as usize;
                if max > 0 {
                    *v = truncated_binary(c, max as u32) as u8;
                }
            }
            final_above = c.decision(COPY_ABOVE) == 1;
            transpose = c.decision(PALETTE_TRANSPOSE) == 1;
        }
        if escape {
            self.delta_qp(c)?;
            if !self.bypass {
                self.chroma_qp_offset(c);
            }
        }

        // PaletteIndexMap and CopyAboveIndicesFlag in scan space, by rows.
        let mut map = [0u8; MAX_SAMPLES];
        let mut above = [false; MAX_SAMPLES];
        let mut remaining = count;
        let mut pos = 0;
        while pos < total {
            let (xs, ys) = traverse(n, pos);
            let prev = (pos > 0).then(|| {
                let (xp, yp) = traverse(n, pos - 1);
                yp * n + xp
            });
            let mut copy = false;
            if max_index > 0 && pos >= n && prev.is_some_and(|p| !above[p]) {
                copy = if remaining > 0 && pos < total - 1 {
                    c.decision(COPY_ABOVE) == 1
                } else {
                    !(pos == total - 1 && remaining > 0)
                };
            }
            let mut index = 0;
            let mut coded = 0;
            if !copy {
                coded = *idc.get(count.checked_sub(remaining).ok_or(())?).ok_or(())? as usize;
                let reference = match prev {
                    None => max_index + 1,
                    Some(p) if !above[p] => map[p] as usize,
                    Some(_) => map[(ys - 1) * n + xs] as usize,
                };
                index = coded + (coded >= reference) as usize;
                if index > max_index {
                    return Err(());
                }
            }
            let mut run = total - pos - 1;
            if max_index > 0 {
                if !copy {
                    remaining = remaining.checked_sub(1).ok_or(())?;
                }
                if remaining > 0 || copy != final_above {
                    let max_run = (total - pos - 1).checked_sub(remaining + final_above as usize).ok_or(())?;
                    run = 0;
                    if max_run > 0 {
                        let most = usize::BITS - max_run.leading_zeros();
                        let mut prefix = 0;
                        while prefix < most {
                            let bin = match (copy, prefix) {
                                (_, 5..) => c.bypass(),
                                (false, 0) => c.decision(PALETTE_RUN + coded.min(3).div_ceil(2)),
                                (false, p) => c.decision(PALETTE_RUN + 3 + (p >= 3) as usize),
                                (true, 0) => c.decision(PALETTE_RUN + 5),
                                (true, p) => c.decision(PALETTE_RUN + 6 + (p >= 3) as usize),
                            };
                            if bin == 0 {
                                break;
                            }
                            prefix += 1;
                        }
                        run = if prefix < 2 {
                            prefix as usize
                        } else {
                            let offset = 1usize << (prefix - 1);
                            let suffix = if max_run != offset {
                                let max = if offset << 1 > max_run { max_run - offset } else { offset - 1 };
                                truncated_binary(c, max as u32) as usize
                            } else {
                                0
                            };
                            offset + suffix
                        };
                    }
                }
            }
            if pos + run >= total {
                return Err(());
            }
            for p in pos..=pos + run {
                let (xr, yr) = traverse(n, p);
                let at = yr * n + xr;
                above[at] = copy;
                map[at] = if copy { map[at.checked_sub(n).ok_or(())?] } else { index as u8 };
            }
            pos += run + 1;
        }

        // Escape values, by component in scan order.
        let mut escapes = [[0u32; MAX_SAMPLES]; 3];
        if escape {
            let cat = self.cat;
            for (ci, values) in escapes.iter_mut().enumerate().take(comps) {
                for p in 0..total {
                    let (xs, ys) = traverse(n, p);
                    let at = ys * n + xs;
                    if map[at] as usize != max_index {
                        continue;
                    }
                    let coded = ci == 0
                        || cat == 3
                        || (cat == 1 && xs % 2 == 0 && ys % 2 == 0)
                        || (cat == 2 && if transpose { ys % 2 == 0 } else { xs % 2 == 0 });
                    if coded {
                        values[at] = if self.bypass { c.bypass_bits(depths[ci]) } else { exp_golomb(c, 3) };
                    }
                }
            }
        }

        // The samples: in a transposed block the map's rows are the
        // picture's columns.
        for ci in 0..comps {
            let (sx, sy) = if ci == 0 { (0, 0) } else { (self.sx, self.sy) };
            let depth = depths[ci];
            let max = (1i64 << depth) - 1;
            let qp = self.qp_for(ci).max(0);
            let scale = LEVEL_SCALE[(qp % 6) as usize] as i64;
            let (buf, stride) = match ci {
                0 => (&self.pic.luma, self.pic.width),
                1 => (&self.pic.cb, self.pic.cw),
                _ => (&self.pic.cr, self.pic.cw),
            };
            let (xc, yc, w, h) = (x0 >> sx, y0 >> sy, n >> sx, n >> sy);
            for y in 0..h {
                let at = (yc + y) * stride + xc;
                // SAFETY: The block's rows aren't published and no other slice of them lives.
                let row = unsafe { buf.write(at..at + w) };
                for (x, out) in row.iter_mut().enumerate() {
                    let (lx, ly) = (x << sx, y << sy);
                    let m = if transpose { lx * n + ly } else { ly * n + lx };
                    let index = map[m] as usize;
                    let v = if escape && index == max_index {
                        let v = escapes[ci][m] as i64;
                        if self.bypass { v } else { (((v * scale) << (qp / 6)) + 32) >> 6 }
                    } else {
                        entries[index][ci] as i64
                    };
                    *out = v.clamp(0, max) as u16;
                }
            }
        }

        // The next predictor: this palette, then the entries it didn't reuse.
        let mut next = Predictor { len: size, entries: [[0; 3]; MAX_PREDICTOR] };
        next.entries[..size].copy_from_slice(&entries[..size]);
        for (j, e) in predictor.entries[..predictor.len].iter().enumerate() {
            if next.len >= max_predictor.min(MAX_PREDICTOR) {
                break;
            }
            if !reuse[j] {
                next.entries[next.len] = *e;
                next.len += 1;
            }
        }
        self.palette = next;
        Ok(())
    }
}
