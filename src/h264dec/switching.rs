//! P macroblocks of SP slices and SI macroblocks (8.6): the prediction is
//! transformed, put together with the levels in the transform domain and
//! quantised with QS, then decoded from those levels alone.

use super::idct;
use super::intra;
use super::picture::*;
use super::slice::*;
use super::tables::{qp_chroma, NORM4};

/// LevelScale2 of 8.6.1 by QS % 6 and position class: quantisation.
const QUANT: [[i32; 3]; 6] = [
    [13107, 5243, 8066],
    [11916, 4660, 7490],
    [10082, 4194, 6554],
    [9362, 3647, 5825],
    [8192, 3355, 5243],
    [7282, 2893, 4559],
];

/// A of 8.6.1 by position class: the forward transform's norms.
const NORMS: [i32; 3] = [16, 25, 20];

/// The class of raster position `pos` of a 4x4 block: both coordinates
/// even, both odd, or mixed.
fn class(pos: usize) -> usize {
    match (pos / 4 % 2, pos % 4 % 2) {
        (0, 0) => 0,
        (1, 1) => 1,
        _ => 2,
    }
}

/// The forward 4x4 core transform of `p`, raster order.
fn forward(p: &[i32; 16]) -> [i32; 16] {
    let one =
        |a: i32, b: i32, c: i32, d: i32| [a + b + c + d, 2 * a + b - c - 2 * d, a - b - c + d, a - 2 * b + 2 * c - d];
    let mut t = [0i32; 16];
    for i in 0..4 {
        t[i * 4..i * 4 + 4].copy_from_slice(&one(p[i * 4], p[i * 4 + 1], p[i * 4 + 2], p[i * 4 + 3]));
    }
    let mut c = [0i32; 16];
    for j in 0..4 {
        for (i, v) in one(t[j], t[4 + j], t[8 + j], t[12 + j]).into_iter().enumerate() {
            c[i * 4 + j] = v;
        }
    }
    c
}

/// `v` quantised by `scale` with `shift` bits, rounded to nearest.
fn quantise(v: i32, scale: i32, shift: u32) -> i32 {
    let q = (v.abs() * scale + (1 << (shift - 1))) >> shift;
    if v < 0 { -q } else { q }
}

/// The 2x2 transform of chroma DC, raster order.
fn hadamard(c: [i32; 4]) -> [i32; 4] {
    [c[0] + c[1] + c[2] + c[3], c[0] - c[1] + c[2] - c[3], c[0] + c[1] - c[2] - c[3], c[0] - c[1] - c[2] + c[3]]
}

/// Levels at QS from the transformed prediction `cp` and the coded
/// levels `c` at position `pos`: added after quantising the prediction
/// when switching, else added unquantised (at QP `qp`) and quantised.
#[inline(always)]
fn level(cp: i32, c: i32, pos: usize, qp: i32, qs: i32, switch: bool) -> i32 {
    let k = class(pos);
    let quant = QUANT[qs as usize % 6][k];
    if switch {
        c + quantise(cp, quant, 15 + qs as u32 / 6)
    } else {
        let cs = cp + (((c * NORM4[qp as usize % 6][k] as i32 * NORMS[k]) << (qp / 6)) >> 6);
        quantise(cs, quant, 15 + qs as u32 / 6)
    }
}

/// The 4x4 block at `dst`, holding the prediction: its samples read as
/// the transformed prediction.
fn transformed<T: Sample>(dst: &[T], stride: usize) -> [i32; 16] {
    forward(&std::array::from_fn(|pos| dst[pos / 4 * stride + pos % 4].int()))
}

/// Decodes levels `l` at QS into the 4x4 block at `dst`, over what it held.
fn put<T: Sample>(dst: &mut [T], stride: usize, l: &[i32; 16], qs: i32, dc: Option<i32>, max: i32) {
    let mut c: [T::Coef; 16] =
        std::array::from_fn(|pos| T::Coef::set((l[pos] * NORM4[qs as usize % 6][class(pos)] as i32) << (qs / 6)));
    if let Some(dc) = dc {
        c[0] = T::Coef::set(dc);
    }
    for i in 0..4 {
        dst[i * stride..i * stride + 4].fill(T::default());
    }
    idct::add4x4(dst, stride, &mut c, max);
}

impl<T: Sample> Decoder<'_, T> {
    /// The macroblock, an inter one of an SP slice or an SI one.
    pub(super) fn switching_mb(&mut self, s: &SliceState<T>) -> Result<()> {
        let Some(w) = s.switching else { return bad() };
        // SI macroblocks decode as switching pictures do.
        let switch = w.switch || self.mb.si;
        let (qp, qs, stride, max) = (self.qp, w.qs, self.stride, self.max[0]);
        // SAFETY: The current row is not published and nothing else borrows it.
        let (rows, x) = unsafe { self.row_mut(0) };
        if self.mb.si {
            for &blk in BLK.iter() {
                let (bx, by) = ((blk % 4) * 4, (blk / 4) * 4);
                let right_ok = !matches!(blk, 5 | 7 | 11 | 13 | 15);
                let e = self.luma_edges::<4, 8>(s, 0, rows, x, bx, by, right_ok);
                let mode = self.cur.intra_modes[blk];
                if !mode_ok(mode, &e) {
                    return bad();
                }
                let at = by * stride + x + bx;
                intra::directional::<T, 4, 8>(mode, &e, &mut rows[at..], stride, (max + 1) >> 1);
                self.luma_block(blk, &mut rows[at..], qp, qs, switch);
            }
            self.intra_chroma_pred(s);
        } else {
            self.inter_pred(s);
            for blk in 0..16 {
                let at = (blk / 4) * 4 * stride + x + (blk % 4) * 4;
                self.luma_block(blk, &mut rows[at..], qp, qs, switch);
            }
        }
        for p in 0..2 {
            self.chroma_blocks(s, p, qs, switch);
        }
        Ok(())
    }

    /// The levels of 4x4 block `blk` of plane `p`, left zeroed.
    fn take_levels(&mut self, p: usize, blk: usize) -> [i32; 16] {
        let res = &mut self.mb.res[p];
        let levels = res.b4[blk].map(|c| c.get());
        res.b4[blk] = Default::default();
        levels
    }

    /// Luma block `blk` (raster) at `dst`, holding its prediction.
    fn luma_block(&mut self, blk: usize, dst: &mut [T], qp: i32, qs: i32, switch: bool) {
        let stride = self.stride;
        let c = self.take_levels(0, blk);
        let cp = transformed(dst, stride);
        let l: [i32; 16] = std::array::from_fn(|pos| level(cp[pos], c[pos], pos, qp, qs, switch));
        put(dst, stride, &l, qs, None, self.max[0]);
    }

    /// Chroma plane `p` (0 Cb, 1 Cr), holding its prediction.
    fn chroma_blocks(&mut self, s: &SliceState<T>, p: usize, qs: i32, switch: bool) {
        let cs = self.cstride;
        let chroma_qp = |q: i32| qp_chroma((q + s.chroma_offset[p]).clamp(0, 51));
        let (qpc, qsc) = (chroma_qp(self.qp), chroma_qp(qs));
        let levels: [[i32; 16]; 4] = std::array::from_fn(|b| self.take_levels(1 + p, b));
        // SAFETY: As in `switching_mb`.
        let (rows, x) = unsafe { self.row_mut(1 + p) };
        let at = |b: usize| (b / 2) * 4 * cs + x + (b % 2) * 4;
        let cp: [[i32; 16]; 4] = std::array::from_fn(|b| transformed(&rows[at(b)..], cs));
        let dcp = hadamard(cp.map(|c| c[0]));
        let quant = QUANT[qsc as usize % 6][0];
        let dc: [i32; 4] = std::array::from_fn(|k| {
            let c = levels[k][0];
            if switch {
                c + quantise(dcp[k], quant, 16 + qsc as u32 / 6)
            } else {
                let sum = dcp[k] + (((c * NORM4[qpc as usize % 6][0] as i32 * 16) << (qpc / 6)) >> 5);
                quantise(sum, quant, 16 + qsc as u32 / 6)
            }
        });
        // 8.5.11.2 at QSC.
        let scale = (16 * NORM4[qsc as usize % 6][0] as i32) << (qsc / 6);
        let dc = hadamard(dc).map(|f| (f * scale) >> 5);
        for b in 0..4 {
            let l: [i32; 16] = std::array::from_fn(|pos| {
                if pos == 0 { 0 } else { level(cp[b][pos], levels[b][pos], pos, qpc, qsc, switch) }
            });
            put(&mut rows[at(b)..], cs, &l, qsc, Some(dc[b]), self.max[1]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat block transforms to its DC alone, 16 times the sample.
    #[test]
    fn transforms_flat_blocks() {
        let c = forward(&[7; 16]);
        assert_eq!(c[0], 112);
        assert!(c[1..].iter().all(|&v| v == 0));
    }

    /// Requantising a flat prediction and decoding it gives it back.
    #[test]
    fn requantises_the_prediction() {
        for qs in [0, 12, 28] {
            let mut block = [100u8; 16];
            let cp = transformed(&block, 4);
            let l: [i32; 16] = std::array::from_fn(|pos| level(cp[pos], 0, pos, 28, qs, true));
            put(&mut block, 4, &l, qs, None, 255);
            assert!(block.iter().all(|&v| v.abs_diff(100) <= 1), "{qs}: {block:?}");
        }
    }
}
