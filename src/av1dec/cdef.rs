//! The CDEF process: the constrained directional enhancement filter of the
//! deblocked frame, per 8x8 block, with the parameters of each 64x64 block.
//!
//! The filter reads the deblocked frame (`CurrFrame`) and writes a separate
//! one (`CdefFrame`). A row of 64x64 blocks ([`cdef_row`]) writes only its own
//! rows of the output and reads the input up to 2 rows (in each plane) above
//! and below them, so all rows can run at once once the whole frame is
//! deblocked.

#![allow(dead_code)]
#![allow(clippy::needless_range_loop)]

use super::common::*;

/// What the CDEF process takes from the frame header and the blocks.
#[derive(Clone, Copy)]
pub(crate) struct CdefParams<'a> {
    /// `CdefDamping`: 3 to 6.
    pub damping: i32,
    /// `cdef_y_pri_strength`, by `cdef_idx`: 0 to 15.
    pub y_pri: [u8; 8],
    /// `cdef_y_sec_strength`, by `cdef_idx`: as coded (0 to 3) or as the
    /// syntax turns them (3 becomes 4); both work.
    pub y_sec: [u8; 8],
    /// `cdef_uv_pri_strength`.
    pub uv_pri: [u8; 8],
    /// `cdef_uv_sec_strength`, as `y_sec`.
    pub uv_sec: [u8; 8],
    /// `cdef_idx` of each 64x64 luma block, -1 for none: `(mi_rows + 15) / 16`
    /// rows of `(mi_cols + 15) / 16`.
    pub cdef_idx: &'a [i8],
    /// The unit of each 4x4 luma block, `mi_rows` rows of `mi_cols`: only
    /// `skip` is read.
    pub blocks: &'a [BlockInfo],
    /// `MiRows` and `MiCols` (both even, as the spec computes them).
    pub mi_rows: usize,
    pub mi_cols: usize,
    pub sub_x: u32,
    pub sub_y: u32,
    /// `NumPlanes`: 1 or 3.
    pub num_planes: usize,
    /// 8, 10 or 12.
    pub bit_depth: u32,
}

impl CdefParams<'_> {
    /// Number of rows of 64x64 blocks, the range of [`cdef_row`]'s `fbr`.
    pub fn fb_rows(&self) -> usize {
        self.mi_rows.div_ceil(16)
    }

    /// Whether the process leaves the frame as it is: then `CdefFrame` may
    /// simply be `CurrFrame`, and no copy is needed.
    pub fn is_identity(&self) -> bool {
        let fb_cols = self.mi_cols.div_ceil(16);
        let n = self.fb_rows() * fb_cols;
        self.cdef_idx.iter().take(n).all(|&i| i < 0 || self.strengths_zero((i & 7) as usize))
    }

    /// Whether no block can be filtered with the first `n` strengths.
    pub fn strengths_off(&self, n: usize) -> bool {
        (0..n.min(8)).all(|i| self.strengths_zero(i))
    }

    fn strengths_zero(&self, i: usize) -> bool {
        let chroma = self.num_planes > 1 && (self.uv_pri[i] | self.uv_sec[i]) != 0;
        (self.y_pri[i] | self.y_sec[i]) == 0 && !chroma
    }
}

/// `Cdef_Uv_Dir`.
const CDEF_UV_DIR: [[[u8; 8]; 2]; 2] =
    [[[0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 2, 2, 3, 4, 6, 0]], [[7, 0, 2, 4, 5, 6, 6, 6], [0, 1, 2, 3, 4, 5, 6, 7]]];

/// `Cdef_Directions`: per direction and tap, the row and column offsets.
const CDEF_DIRECTIONS: [[[i32; 2]; 2]; 8] = [
    [[-1, 1], [-2, 2]],
    [[0, 1], [-1, 2]],
    [[0, 1], [0, 2]],
    [[0, 1], [1, 2]],
    [[1, 1], [2, 2]],
    [[1, 0], [2, 1]],
    [[1, 0], [2, 0]],
    [[1, 0], [2, -1]],
];

/// `Cdef_Pri_Taps`. `Cdef_Sec_Taps` is {2, 1} in both rows.
const CDEF_PRI_TAPS: [[i32; 2]; 2] = [[4, 2], [3, 3]];
const CDEF_SEC_TAPS: [i32; 2] = [2, 1];

/// `Div_Table`.
const DIV_TABLE: [i32; 9] = [0, 840, 420, 280, 210, 168, 140, 120, 105];

/// Samples of a 64x64 block copied with a border of 2, where samples outside
/// the frame (not available to the filter) hold [`UNAVAILABLE`].
const BUF_STRIDE: usize = 64 + 4;
const BUF_LEN: usize = BUF_STRIDE * BUF_STRIDE;

/// Marks a sample the filter ignores. As a signed value it is below every
/// sample (so `max` skips it), as an unsigned one above every sample (so
/// `min` skips it), and its difference to any sample is so large that
/// `constrain` gives 0 for every strength and damping the spec allows.
const UNAVAILABLE: i16 = i16::MIN;

/// The CDEF process for one row of 64x64 blocks: writes the rows
/// `fbr * 64 .. fbr * 64 + 64` (in luma samples, fewer at the bottom; scaled
/// down for chroma) of `out` over the width `mi_cols * 4`, reading `inp`
/// from 2 rows above to 2 rows below them. `inp` and `out` are separate
/// buffers, one per plane, each at least `(mi_cols * 4) >> sub_x` by
/// `(mi_rows * 4) >> sub_y` samples (no subsampling for luma).
pub(crate) fn cdef_row<P: Pixel>(inp: &[RefPlane<P>], out: &[PlaneMut<P>], prm: &CdefParams, fbr: usize) {
    let fb_cols = prm.mi_cols.div_ceil(16);
    let mut bufs = [[0i16; BUF_LEN]; 3];
    for fbc in 0..fb_cols {
        cdef_fb(inp, out, prm, fbr, fbc, &mut bufs);
    }
}

/// The CDEF process over the whole frame, row after row of [`cdef_row`].
pub(crate) fn cdef_frame<P: Pixel>(inp: &[RefPlane<P>], out: &[PlaneMut<P>], prm: &CdefParams) {
    for fbr in 0..prm.fb_rows() {
        cdef_row(inp, out, prm, fbr);
    }
}

/// Subsampling of a plane.
#[inline]
fn plane_sub(prm: &CdefParams, plane: usize) -> (u32, u32) {
    if plane == 0 { (0, 0) } else { (prm.sub_x, prm.sub_y) }
}

/// One 64x64 block: copies it, then filters its 8x8 blocks.
fn cdef_fb<P: Pixel>(
    inp: &[RefPlane<P>],
    out: &[PlaneMut<P>],
    prm: &CdefParams,
    fbr: usize,
    fbc: usize,
    bufs: &mut [[i16; BUF_LEN]; 3],
) {
    let num_planes = prm.num_planes.min(3);
    // The block in each plane: position and size, clipped to the frame.
    let mut rect = [(0usize, 0usize, 0usize, 0usize); 3];
    for p in 0..num_planes {
        let (sx, sy) = plane_sub(prm, p);
        let pw = (prm.mi_cols * 4) >> sx;
        let ph = (prm.mi_rows * 4) >> sy;
        let x0 = (fbc * 64) >> sx;
        let y0 = (fbr * 64) >> sy;
        let w = (64 >> sx).min(pw.saturating_sub(x0));
        let h = (64 >> sy).min(ph.saturating_sub(y0));
        rect[p] = (x0, y0, w, h);
        for y in y0..y0 + h {
            let src = &inp[p].row(x0, y)[..w];
            // SAFETY: Only this block writes these samples of `out`.
            let dst = unsafe { out[p].row_mut(x0, y, w) };
            dst.copy_from_slice(src);
        }
    }

    let fb_cols = prm.mi_cols.div_ceil(16);
    let idx = prm.cdef_idx.get(fbr * fb_cols + fbc).copied().unwrap_or(-1);
    if idx < 0 || prm.strengths_zero((idx & 7) as usize) {
        return;
    }
    let idx = (idx & 7) as usize;
    let coeff_shift = prm.bit_depth - 8;
    let sec_val = |s: u8| if s == 3 { 4 } else { s as i32 };
    let y_pri = (prm.y_pri[idx] as i32) << coeff_shift;
    let y_sec = sec_val(prm.y_sec[idx]) << coeff_shift;
    let uv_pri = (prm.uv_pri[idx] as i32) << coeff_shift;
    let uv_sec = sec_val(prm.uv_sec[idx]) << coeff_shift;
    let chroma = num_planes > 1 && (uv_pri | uv_sec) != 0;
    let need_dir = y_pri != 0 || (num_planes > 1 && uv_pri != 0);
    let damping = prm.damping;

    let mut filled = false;
    let r_end = (fbr * 16 + 16).min(prm.mi_rows);
    let c_end = (fbc * 16 + 16).min(prm.mi_cols);
    for r in (fbr * 16..r_end).step_by(2) {
        for c in (fbc * 16..c_end).step_by(2) {
            if r + 1 >= prm.mi_rows || c + 1 >= prm.mi_cols {
                continue;
            }
            let b = |rr: usize, cc: usize| prm.blocks[rr * prm.mi_cols + cc].skip;
            if b(r, c) && b(r + 1, c) && b(r, c + 1) && b(r + 1, c + 1) {
                continue;
            }
            if !filled {
                let planes = if chroma { num_planes } else { 1 };
                for p in 0..planes {
                    let (sx, sy) = plane_sub(prm, p);
                    let pw = (prm.mi_cols * 4) >> sx;
                    let ph = (prm.mi_rows * 4) >> sy;
                    fill_buf(&inp[p], &mut bufs[p], rect[p], pw, ph);
                }
                filled = true;
            }
            // Position of the 8x8 block in the 64x64 one, in luma samples.
            let bx = (c - fbc * 16) * 4;
            let by = (r - fbr * 16) * 4;
            let (y_dir, var) = if need_dir { cdef_direction(&bufs[0], bx, by, prm.bit_depth) } else { (0, 0) };

            if y_pri != 0 || y_sec != 0 {
                let dir = if y_pri == 0 { 0 } else { y_dir };
                let var_str = if (var >> 6) != 0 { floor_log2((var >> 6) as u32).min(12) as i32 } else { 0 };
                let pri = if var != 0 { (y_pri * (4 + var_str) + 8) >> 4 } else { 0 };
                let f = FilterArgs { pri, sec: y_sec, damping: damping + coeff_shift as i32, dir, coeff_shift };
                let (x0, y0, _, _) = rect[0];
                filter_block(&bufs[0], &out[0], &f, bx, by, 8, 8, x0, y0);
            }
            if chroma {
                let uv_dir = CDEF_UV_DIR[prm.sub_x as usize & 1][prm.sub_y as usize & 1][y_dir] as usize;
                let dir = if uv_pri == 0 { 0 } else { uv_dir };
                let damping = damping + coeff_shift as i32 - 1;
                let f = FilterArgs { pri: uv_pri, sec: uv_sec, damping, dir, coeff_shift };
                let (sx, sy) = (prm.sub_x, prm.sub_y);
                for p in 1..num_planes {
                    let (x0, y0, _, _) = rect[p];
                    filter_block(&bufs[p], &out[p], &f, bx >> sx, by >> sy, 8 >> sx, 8 >> sy, x0, y0);
                }
            }
        }
    }
}

/// Copies the block `rect` of a plane with a border of 2 into `buf`, with
/// [`UNAVAILABLE`] outside the `pw` by `ph` frame.
fn fill_buf<P: Pixel>(
    inp: &RefPlane<P>,
    buf: &mut [i16; BUF_LEN],
    rect: (usize, usize, usize, usize),
    pw: usize,
    ph: usize,
) {
    let (x0, y0, w, h) = rect;
    // Columns of the plane from x0 - 2 to x0 + w + 2, those inside the frame.
    let cx0 = x0.saturating_sub(2);
    let cx1 = (x0 + w + 2).min(pw);
    let left = cx0 + 2 - x0;
    for i in 0..h + 4 {
        let line = &mut buf[i * BUF_STRIDE..i * BUF_STRIDE + w + 4];
        let y = (y0 + i).wrapping_sub(2);
        if y >= ph {
            line.fill(UNAVAILABLE);
            continue;
        }
        let src = &inp.row(cx0, y)[..cx1 - cx0];
        line[..left].fill(UNAVAILABLE);
        for (d, s) in line[left..left + src.len()].iter_mut().zip(src) {
            *d = s.get() as i16;
        }
        line[left + src.len()..].fill(UNAVAILABLE);
    }
}

/// The CDEF direction process on the 8x8 luma block at (bx, by) of the
/// buffer: `yDir` and `var`.
fn cdef_direction(buf: &[i16; BUF_LEN], bx: usize, by: usize, bit_depth: u32) -> (usize, i32) {
    let mut cost = [0i32; 8];
    let mut partial = [[0i32; 15]; 8];
    let shift = bit_depth - 8;
    for i in 0..8 {
        let row = &buf[(by + i + 2) * BUF_STRIDE + bx + 2..][..8];
        for j in 0..8 {
            let x = ((row[j] as i32) >> shift) - 128;
            partial[0][i + j] += x;
            partial[1][i + j / 2] += x;
            partial[2][i] += x;
            partial[3][3 + i - j / 2] += x;
            partial[4][7 + i - j] += x;
            partial[5][3 - i / 2 + j] += x;
            partial[6][j] += x;
            partial[7][i / 2 + j] += x;
        }
    }
    for i in 0..8 {
        cost[2] += partial[2][i] * partial[2][i];
        cost[6] += partial[6][i] * partial[6][i];
    }
    cost[2] *= DIV_TABLE[8];
    cost[6] *= DIV_TABLE[8];
    for i in 0..7 {
        cost[0] += (partial[0][i] * partial[0][i] + partial[0][14 - i] * partial[0][14 - i]) * DIV_TABLE[i + 1];
        cost[4] += (partial[4][i] * partial[4][i] + partial[4][14 - i] * partial[4][14 - i]) * DIV_TABLE[i + 1];
    }
    cost[0] += partial[0][7] * partial[0][7] * DIV_TABLE[8];
    cost[4] += partial[4][7] * partial[4][7] * DIV_TABLE[8];
    for i in (1..8).step_by(2) {
        for j in 0..5 {
            cost[i] += partial[i][3 + j] * partial[i][3 + j];
        }
        cost[i] *= DIV_TABLE[8];
        for j in 0..3 {
            cost[i] += (partial[i][j] * partial[i][j] + partial[i][10 - j] * partial[i][10 - j]) * DIV_TABLE[2 * j + 2];
        }
    }
    let mut best_cost = 0;
    let mut y_dir = 0;
    for i in 0..8 {
        if cost[i] > best_cost {
            best_cost = cost[i];
            y_dir = i;
        }
    }
    (y_dir, (best_cost - cost[(y_dir + 4) & 7]) >> 10)
}

/// Inputs of the CDEF filter process for one block and plane.
struct FilterArgs {
    pri: i32,
    sec: i32,
    damping: i32,
    dir: usize,
    coeff_shift: u32,
}

/// `Max(0, damping - FloorLog2(threshold))`, for a threshold above 0.
#[inline]
fn damping_adj(damping: i32, threshold: i32) -> u32 {
    if threshold <= 0 { 0 } else { (damping - floor_log2(threshold as u32) as i32).max(0) as u32 }
}

/// The CDEF filter process on the `w` by `h` block at (bx, by) of the buffer,
/// whose sample (0, 0) is (x0, y0) of `out`. `w` is 8 or 4.
#[allow(clippy::too_many_arguments)]
fn filter_block<P: Pixel>(
    buf: &[i16; BUF_LEN],
    out: &PlaneMut<P>,
    f: &FilterArgs,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
) {
    if w == 8 {
        filter_rows::<P, 8>(buf, out, f, bx, by, h, x0, y0);
    } else {
        filter_rows::<P, 4>(buf, out, f, bx, by, h, x0, y0);
    }
}

/// [`filter_block`] for a width of `W`, a row at a time.
///
/// Works on 16 bits: a difference to [`UNAVAILABLE`] saturates to -32768
/// (absolute value 32767), for which `constrain` still gives 0 (it does for
/// any absolute difference from 2048 up, as damping is at most 10 and
/// thresholds at most 240), so the result is that of the spec. A threshold
/// of 0 also gives 0 there, as `constrain` does. Sums stay within
/// 2 * 6 * 240 + 4 * 3 * 64.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn filter_rows<P: Pixel, const W: usize>(
    buf: &[i16; BUF_LEN],
    out: &PlaneMut<P>,
    f: &FilterArgs,
    bx: usize,
    by: usize,
    h: usize,
    x0: usize,
    y0: usize,
) {
    let s = BUF_STRIDE as isize;
    let off = |d: usize, k: usize| CDEF_DIRECTIONS[d][k][0] as isize * s + CDEF_DIRECTIONS[d][k][1] as isize;
    let pri_taps = CDEF_PRI_TAPS[((f.pri >> f.coeff_shift) & 1) as usize];
    let pri_adj = damping_adj(f.damping, f.pri);
    let sec_adj = damping_adj(f.damping, f.sec);
    let d1 = (f.dir + 2) & 7;
    let d2 = (f.dir + 6) & 7;
    // Taps: offset from the sample, weight, threshold, damping shift.
    let mut taps = [(0isize, 0i16, 0i16, 0u32); 6];
    for k in 0..2 {
        taps[k * 3] = (off(f.dir, k), pri_taps[k] as i16, f.pri as i16, pri_adj);
        taps[k * 3 + 1] = (off(d1, k), CDEF_SEC_TAPS[k] as i16, f.sec as i16, sec_adj);
        taps[k * 3 + 2] = (off(d2, k), CDEF_SEC_TAPS[k] as i16, f.sec as i16, sec_adj);
    }
    for i in 0..h {
        let base = (by + i + 2) * BUF_STRIDE + bx + 2;
        let x: [i16; W] = buf[base..base + W].try_into().unwrap();
        let mut sum = [0i16; W];
        let mut max = x;
        let mut min = x;
        for &(o, tap, t, adj) in &taps {
            let a = (base as isize + o) as usize;
            let b = (base as isize - o) as usize;
            let pa: [i16; W] = buf[a..a + W].try_into().unwrap();
            let pb: [i16; W] = buf[b..b + W].try_into().unwrap();
            for j in 0..W {
                sum[j] += tap * (constrain16(pa[j], x[j], t, adj) + constrain16(pb[j], x[j], t, adj));
                max[j] = max[j].max(pa[j]).max(pb[j]);
                min[j] = (min[j] as u16).min(pa[j] as u16).min(pb[j] as u16) as i16;
            }
        }
        let mut res = [P::default(); W];
        for j in 0..W {
            let v = x[j] + ((8 + sum[j] - (sum[j] < 0) as i16) >> 4);
            res[j] = P::new(v.max(min[j]).min(max[j]) as i32);
        }
        // SAFETY: Only this block writes these samples of `out`.
        let dst = unsafe { out.row_mut(x0 + bx, y0 + by + i, W) };
        dst.copy_from_slice(&res);
    }
}

/// `constrain(p - x, threshold, damping)` on 16 bits, `adj` the damping
/// shift worked out for the threshold; see [`filter_rows`].
#[inline(always)]
fn constrain16(p: i16, x: i16, threshold: i16, adj: u32) -> i16 {
    let diff = p.saturating_sub(x);
    let ad = diff.saturating_abs();
    let v = (threshold - (ad >> adj)).max(0).min(ad);
    if diff < 0 { -v } else { v }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as u32
        }
        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
    }

    /// The spec's CDEF process over whole planes of i32.
    struct SpecCdef<'a> {
        prm: &'a CdefParams<'a>,
        curr: Vec<Vec<Vec<i32>>>,
    }

    impl SpecCdef<'_> {
        fn run(&self) -> Vec<Vec<Vec<i32>>> {
            let mut cdef = self.curr.clone();
            let p = self.prm;
            let fb_cols = p.mi_cols.div_ceil(16);
            for r in (0..p.mi_rows).step_by(2) {
                for c in (0..p.mi_cols).step_by(2) {
                    let idx = p.cdef_idx[(r >> 4) * fb_cols + (c >> 4)];
                    self.block(&mut cdef, r, c, idx);
                }
            }
            cdef
        }

        fn skips(&self, r: usize, c: usize) -> bool {
            self.prm.blocks[r * self.prm.mi_cols + c].skip
        }

        fn block(&self, cdef: &mut [Vec<Vec<i32>>], r: usize, c: usize, idx: i8) {
            let p = self.prm;
            if idx == -1 {
                return;
            }
            let idx = idx as usize;
            let coeff_shift = p.bit_depth as i32 - 8;
            let skip = self.skips(r, c) && self.skips(r + 1, c) && self.skips(r, c + 1) && self.skips(r + 1, c + 1);
            if skip {
                return;
            }
            let (y_dir, var) = self.direction(r, c);
            let sec = |s: u8| if s == 3 { 4 } else { s as i32 };
            let mut pri_str = (p.y_pri[idx] as i32) << coeff_shift;
            let sec_str = sec(p.y_sec[idx]) << coeff_shift;
            let dir = if pri_str == 0 { 0 } else { y_dir };
            let var_str = if (var >> 6) != 0 { (floor_log2((var >> 6) as u32) as i32).min(12) } else { 0 };
            pri_str = if var != 0 { (pri_str * (4 + var_str) + 8) >> 4 } else { 0 };
            let damping = p.damping + coeff_shift;
            self.filter(cdef, 0, r, c, pri_str, sec_str, damping, dir);
            if p.num_planes == 1 {
                return;
            }
            let pri_str = (p.uv_pri[idx] as i32) << coeff_shift;
            let sec_str = sec(p.uv_sec[idx]) << coeff_shift;
            let dir = if pri_str == 0 { 0 } else { CDEF_UV_DIR[p.sub_x as usize][p.sub_y as usize][y_dir] as usize };
            let damping = p.damping + coeff_shift - 1;
            self.filter(cdef, 1, r, c, pri_str, sec_str, damping, dir);
            self.filter(cdef, 2, r, c, pri_str, sec_str, damping, dir);
        }

        fn direction(&self, r: usize, c: usize) -> (usize, i32) {
            spec_direction(&self.curr[0], r, c, self.prm.bit_depth)
        }

        #[allow(clippy::too_many_arguments)]
        fn filter(
            &self,
            cdef: &mut [Vec<Vec<i32>>],
            plane: usize,
            r: usize,
            c: usize,
            pri: i32,
            sec: i32,
            damping: i32,
            dir: usize,
        ) {
            let p = self.prm;
            let coeff_shift = p.bit_depth as i32 - 8;
            let (sub_x, sub_y) = if plane > 0 { (p.sub_x, p.sub_y) } else { (0, 0) };
            let x0 = ((c * 4) >> sub_x) as i32;
            let y0 = ((r * 4) >> sub_y) as i32;
            let w = 8 >> sub_x;
            let h = 8 >> sub_y;
            let constrain = |diff: i32, threshold: i32, damping: i32| -> i32 {
                if threshold == 0 {
                    return 0;
                }
                let adj = (damping - floor_log2(threshold as u32) as i32).max(0);
                let sign = if diff < 0 { -1 } else { 1 };
                sign * (threshold - (diff.abs() >> adj)).clamp(0, diff.abs())
            };
            let get = |i: i32, j: i32, dir: usize, k: usize, sign: i32| -> Option<i32> {
                let y = y0 + i + sign * CDEF_DIRECTIONS[dir][k][0];
                let x = x0 + j + sign * CDEF_DIRECTIONS[dir][k][1];
                let cr = (y << sub_y) >> 2;
                let cc = (x << sub_x) >> 2;
                if cc >= 0 && cc < p.mi_cols as i32 && cr >= 0 && cr < p.mi_rows as i32 {
                    Some(self.curr[plane][y as usize][x as usize])
                } else {
                    None
                }
            };
            for i in 0..h {
                for j in 0..w {
                    let mut sum = 0;
                    let x = self.curr[plane][(y0 + i) as usize][(x0 + j) as usize];
                    let mut max = x;
                    let mut min = x;
                    for k in 0..2 {
                        for sign in [-1, 1] {
                            if let Some(pv) = get(i, j, dir, k, sign) {
                                let tap = CDEF_PRI_TAPS[((pri >> coeff_shift) & 1) as usize][k];
                                sum += tap * constrain(pv - x, pri, damping);
                                max = max.max(pv);
                                min = min.min(pv);
                            }
                            for dir_off in [-2i32, 2] {
                                if let Some(s) = get(i, j, ((dir as i32 + dir_off) & 7) as usize, k, sign) {
                                    sum += CDEF_SEC_TAPS[k] * constrain(s - x, sec, damping);
                                    max = max.max(s);
                                    min = min.min(s);
                                }
                            }
                        }
                    }
                    cdef[plane][(y0 + i) as usize][(x0 + j) as usize] =
                        (x + ((8 + sum - (sum < 0) as i32) >> 4)).clamp(min, max);
                }
            }
        }
    }

    /// The spec's CDEF direction process.
    fn spec_direction(luma: &[Vec<i32>], r: usize, c: usize, bit_depth: u32) -> (usize, i32) {
        let mut cost = [0i32; 8];
        let mut partial = [[0i32; 15]; 8];
        let x0 = c << 2;
        let y0 = r << 2;
        for i in 0..8 {
            for j in 0..8 {
                let x = (luma[y0 + i][x0 + j] >> (bit_depth - 8)) - 128;
                partial[0][i + j] += x;
                partial[1][i + j / 2] += x;
                partial[2][i] += x;
                partial[3][3 + i - j / 2] += x;
                partial[4][7 + i - j] += x;
                partial[5][3 - i / 2 + j] += x;
                partial[6][j] += x;
                partial[7][i / 2 + j] += x;
            }
        }
        for i in 0..8 {
            cost[2] += partial[2][i] * partial[2][i];
            cost[6] += partial[6][i] * partial[6][i];
        }
        cost[2] *= DIV_TABLE[8];
        cost[6] *= DIV_TABLE[8];
        for i in 0..7 {
            cost[0] += (partial[0][i] * partial[0][i] + partial[0][14 - i] * partial[0][14 - i]) * DIV_TABLE[i + 1];
            cost[4] += (partial[4][i] * partial[4][i] + partial[4][14 - i] * partial[4][14 - i]) * DIV_TABLE[i + 1];
        }
        cost[0] += partial[0][7] * partial[0][7] * DIV_TABLE[8];
        cost[4] += partial[4][7] * partial[4][7] * DIV_TABLE[8];
        let mut i = 1;
        while i < 8 {
            for j in 0..5 {
                cost[i] += partial[i][3 + j] * partial[i][3 + j];
            }
            cost[i] *= DIV_TABLE[8];
            for j in 0..3 {
                let sq = partial[i][j] * partial[i][j] + partial[i][10 - j] * partial[i][10 - j];
                cost[i] += sq * DIV_TABLE[2 * j + 2];
            }
            i += 2;
        }
        let mut best = 0;
        let mut y_dir = 0;
        for i in 0..8 {
            if cost[i] > best {
                best = cost[i];
                y_dir = i;
            }
        }
        (y_dir, (best - cost[(y_dir + 4) & 7]) >> 10)
    }

    /// Random samples: smooth with noise, or extreme values, so that every
    /// direction and the clipping get exercised.
    fn random_plane(rng: &mut Rng, w: usize, h: usize, bit_depth: u32) -> Vec<Vec<i32>> {
        let max = (1 << bit_depth) - 1;
        let kind = rng.below(4);
        let (a, b) = (rng.below(9) as i32 - 4, rng.below(9) as i32 - 4);
        let base = rng.below(max as u32 + 1) as i32;
        (0..h)
            .map(|y| {
                (0..w)
                    .map(|x| match kind {
                        0 => rng.below(max as u32 + 1) as i32,
                        1 => {
                            let ramp = (a * x as i32 + b * y as i32) * (max >> 6);
                            (base + ramp + rng.below(64) as i32 - 32).clamp(0, max)
                        }
                        // Stripes of the extremes: the strongest directions.
                        2 => {
                            let hi = (a * x as i32 + b * y as i32).rem_euclid(2 + (base & 1)) == 0;
                            (if hi { max * 4 / 5 } else { max / 5 }) + rng.below((max as u32 >> 4) + 1) as i32
                        }
                        _ => {
                            if rng.below(4) == 0 {
                                if rng.below(2) == 0 { 0 } else { max }
                            } else {
                                base
                            }
                        }
                    })
                    .collect()
            })
            .collect()
    }

    fn to_plane<P: Pixel>(v: &[Vec<i32>], w: usize, h: usize) -> Plane<P> {
        let mut p = Plane::new(w, h);
        for y in 0..v.len() {
            for x in 0..v[y].len() {
                p.data[y * p.stride + x] = P::new(v[y][x]);
            }
        }
        p
    }

    #[test]
    fn direction_matches_spec() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for bd in [8u32, 10, 12] {
            for _ in 0..3000 {
                let luma = random_plane(&mut rng, 8, 8, bd);
                let mut buf = [0i16; BUF_LEN];
                for i in 0..8 {
                    for j in 0..8 {
                        buf[(i + 2) * BUF_STRIDE + j + 2] = luma[i][j] as i16;
                    }
                }
                assert_eq!(cdef_direction(&buf, 0, 0, bd), spec_direction(&luma, 0, 0, bd));
            }
        }
    }

    fn run_case<P: Pixel>(rng: &mut Rng, mi_rows: usize, mi_cols: usize, sub: (u32, u32), num_planes: usize, bd: u32) {
        let fb_rows = mi_rows.div_ceil(16);
        let fb_cols = mi_cols.div_ceil(16);
        let cdef_idx: Vec<i8> = (0..fb_rows * fb_cols).map(|_| rng.below(9) as i8 - 1).collect();
        let skip_rate = rng.below(4);
        let blocks: Vec<BlockInfo> = (0..mi_rows * mi_cols)
            .map(|_| BlockInfo { skip: rng.below(4) < skip_rate, ..Default::default() })
            .collect();
        let mut arr = [[0u8; 8]; 4];
        for a in arr.iter_mut() {
            for (i, v) in a.iter_mut().enumerate() {
                *v = if i == 0 { 0 } else { rng.below(16) as u8 };
            }
        }
        let [y_pri, mut y_sec, uv_pri, mut uv_sec] = arr;
        for v in y_sec.iter_mut().chain(uv_sec.iter_mut()) {
            *v &= 3;
        }
        let prm = CdefParams {
            damping: 3 + rng.below(4) as i32,
            y_pri,
            y_sec,
            uv_pri,
            uv_sec,
            cdef_idx: &cdef_idx,
            blocks: &blocks,
            mi_rows,
            mi_cols,
            sub_x: sub.0,
            sub_y: sub.1,
            num_planes,
            bit_depth: bd,
        };
        let mut curr = Vec::new();
        let mut inp = Vec::new();
        let mut outp = Vec::new();
        for p in 0..num_planes {
            let (sx, sy) = if p > 0 { sub } else { (0, 0) };
            let (w, h) = ((mi_cols * 4) >> sx, (mi_rows * 4) >> sy);
            let v = random_plane(rng, w, h, bd);
            // Allocated larger, as the decoder does.
            inp.push(to_plane::<P>(&v, w + 5, h + 3));
            outp.push(Plane::<P>::new(w + 5, h + 3));
            curr.push(v);
        }
        let spec = SpecCdef { prm: &prm, curr }.run();
        let refs: Vec<RefPlane<P>> = inp.iter().map(RefPlane::new).collect();
        let views: Vec<PlaneMut<P>> = outp.iter_mut().map(|p| p.view()).collect();
        cdef_frame(&refs, &views, &prm);
        for p in 0..num_planes {
            for (y, row) in spec[p].iter().enumerate() {
                for (x, &v) in row.iter().enumerate() {
                    assert_eq!(outp[p].at(x, y).get(), v, "plane {p} at ({x}, {y}), {mi_rows}x{mi_cols} bd {bd}");
                }
            }
        }
    }

    #[test]
    fn filter_matches_spec() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let sizes = [(2, 2), (4, 6), (16, 16), (18, 34), (34, 18), (32, 48), (40, 20)];
        for (i, &(rows, cols)) in sizes.iter().enumerate() {
            for sub in [(1, 1), (1, 0), (0, 0)] {
                for _ in 0..3 {
                    run_case::<u8>(&mut rng, rows, cols, sub, 3, 8);
                    run_case::<u16>(&mut rng, rows, cols, sub, 3, 10);
                    run_case::<u16>(&mut rng, rows, cols, sub, 3, 12);
                }
            }
            run_case::<u8>(&mut rng, rows, cols, (1, 1), 1, 8);
            run_case::<u16>(&mut rng, rows, cols, (1, 1), 1, 10 + 2 * (i as u32 & 1));
        }
    }

    #[test]
    fn off_and_skip_copy() {
        let (mi_rows, mi_cols) = (20usize, 36usize);
        let mut rng = Rng(77);
        let fb = mi_rows.div_ceil(16) * mi_cols.div_ceil(16);
        for case in 0..2 {
            let cdef_idx = vec![if case == 0 { -1 } else { 1 }; fb];
            let blocks = vec![BlockInfo { skip: case == 1, ..Default::default() }; mi_rows * mi_cols];
            let prm = CdefParams {
                damping: 5,
                y_pri: [15; 8],
                y_sec: [3; 8],
                uv_pri: [15; 8],
                uv_sec: [3; 8],
                cdef_idx: &cdef_idx,
                blocks: &blocks,
                mi_rows,
                mi_cols,
                sub_x: 1,
                sub_y: 1,
                num_planes: 3,
                bit_depth: 8,
            };
            assert_eq!(prm.is_identity(), case == 0);
            let mut inp = Vec::new();
            let mut outp = Vec::new();
            for p in 0..3 {
                let s = if p > 0 { 1 } else { 0 };
                let (w, h) = ((mi_cols * 4) >> s, (mi_rows * 4) >> s);
                inp.push(to_plane::<u8>(&random_plane(&mut rng, w, h, 8), w, h));
                outp.push(Plane::<u8>::new(w, h));
            }
            let refs: Vec<RefPlane<u8>> = inp.iter().map(RefPlane::new).collect();
            let views: Vec<PlaneMut<u8>> = outp.iter_mut().map(|p| p.view()).collect();
            cdef_frame(&refs, &views, &prm);
            for p in 0..3 {
                assert_eq!(inp[p].data, outp[p].data);
            }
        }
    }
}
