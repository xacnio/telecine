//! Intra prediction: the edge arrays, DC, directional, smooth, Paeth and
//! recursive (filter intra) prediction, and chroma from luma.

#![allow(dead_code)]
#![allow(clippy::needless_range_loop)]

use super::common::*;

const ANGLE_STEP: i32 = 3;
const INTRA_FILTER_SCALE_BITS: u32 = 4;

/// `Mode_To_Angle`.
const MODE_TO_ANGLE: [i32; 13] = [0, 90, 180, 45, 135, 113, 157, 203, 67, 0, 0, 0, 0];

/// `Dr_Intra_Derivative`.
const DR_INTRA_DERIVATIVE: [i32; 90] = [
    0, 0, 0, 1023, 0, 0, 547, 0, 0, 372, 0, 0, 0, 0,
    273, 0, 0, 215, 0, 0, 178, 0, 0, 151, 0, 0, 132, 0, 0,
    116, 0, 0, 102, 0, 0, 0, 90, 0, 0, 80, 0, 0, 71, 0, 0,
    64, 0, 0, 57, 0, 0, 51, 0, 0, 45, 0, 0, 0, 40, 0, 0,
    35, 0, 0, 31, 0, 0, 27, 0, 0, 23, 0, 0, 19, 0, 0,
    15, 0, 0, 0, 0, 11, 0, 0, 7, 0, 0, 3, 0, 0,
];

const SM_WEIGHTS_4: [i32; 4] = [255, 149, 85, 64];
const SM_WEIGHTS_8: [i32; 8] = [255, 197, 146, 105, 73, 50, 37, 32];
const SM_WEIGHTS_16: [i32; 16] = [255, 225, 196, 170, 145, 123, 102, 84, 68, 54, 43, 33, 26, 20, 17, 16];
const SM_WEIGHTS_32: [i32; 32] = [
    255, 240, 225, 210, 196, 182, 169, 157, 145, 133, 122, 111, 101, 92, 83, 74,
    66, 59, 52, 45, 39, 34, 29, 25, 21, 17, 14, 12, 10, 9, 8, 8,
];
const SM_WEIGHTS_64: [i32; 64] = [
    255, 248, 240, 233, 225, 218, 210, 203, 196, 189, 182, 176, 169, 163, 156,
    150, 144, 138, 133, 127, 121, 116, 111, 106, 101, 96, 91, 86, 82, 77, 73, 69,
    65, 61, 57, 54, 50, 47, 44, 41, 38, 35, 32, 29, 27, 25, 22, 20, 18, 16, 15,
    13, 12, 10, 9, 8, 7, 6, 6, 5, 5, 4, 4, 4,
];

/// `Sm_Weights_Tx_*` by the log2 of the size (2..6).
fn sm_weights(log2: u32) -> &'static [i32] {
    match log2 {
        2 => &SM_WEIGHTS_4,
        3 => &SM_WEIGHTS_8,
        4 => &SM_WEIGHTS_16,
        5 => &SM_WEIGHTS_32,
        _ => &SM_WEIGHTS_64,
    }
}

/// `Intra_Filter_Taps`.
const INTRA_FILTER_TAPS: [[[i32; 7]; 8]; 5] = [
    [
        [-6, 10, 0, 0, 0, 12, 0],
        [-5, 2, 10, 0, 0, 9, 0],
        [-3, 1, 1, 10, 0, 7, 0],
        [-3, 1, 1, 2, 10, 5, 0],
        [-4, 6, 0, 0, 0, 2, 12],
        [-3, 2, 6, 0, 0, 2, 9],
        [-3, 2, 2, 6, 0, 2, 7],
        [-3, 1, 2, 2, 6, 3, 5],
    ],
    [
        [-10, 16, 0, 0, 0, 10, 0],
        [-6, 0, 16, 0, 0, 6, 0],
        [-4, 0, 0, 16, 0, 4, 0],
        [-2, 0, 0, 0, 16, 2, 0],
        [-10, 16, 0, 0, 0, 0, 10],
        [-6, 0, 16, 0, 0, 0, 6],
        [-4, 0, 0, 16, 0, 0, 4],
        [-2, 0, 0, 0, 16, 0, 2],
    ],
    [
        [-8, 8, 0, 0, 0, 16, 0],
        [-8, 0, 8, 0, 0, 16, 0],
        [-8, 0, 0, 8, 0, 16, 0],
        [-8, 0, 0, 0, 8, 16, 0],
        [-4, 4, 0, 0, 0, 0, 16],
        [-4, 0, 4, 0, 0, 0, 16],
        [-4, 0, 0, 4, 0, 0, 16],
        [-4, 0, 0, 0, 4, 0, 16],
    ],
    [
        [-2, 8, 0, 0, 0, 10, 0],
        [-1, 3, 8, 0, 0, 6, 0],
        [-1, 2, 3, 8, 0, 4, 0],
        [0, 1, 2, 3, 8, 2, 0],
        [-1, 4, 0, 0, 0, 3, 10],
        [-1, 3, 4, 0, 0, 4, 6],
        [-1, 2, 3, 4, 0, 4, 4],
        [-1, 2, 2, 3, 4, 3, 3],
    ],
    [
        [-12, 14, 0, 0, 0, 14, 0],
        [-10, 0, 14, 0, 0, 12, 0],
        [-9, 0, 0, 14, 0, 11, 0],
        [-8, 0, 0, 0, 14, 10, 0],
        [-10, 12, 0, 0, 0, 0, 14],
        [-9, 1, 12, 0, 0, 0, 12],
        [-8, 0, 0, 12, 0, 1, 11],
        [-7, 0, 0, 1, 12, 1, 9],
    ],
];

/// `Intra_Edge_Kernel`.
const INTRA_EDGE_KERNEL: [[i32; 5]; 3] = [[0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];

/// Where index 0 of `AboveRow` / `LeftCol` sits in an edge buffer; the
/// entries before it hold indices -1 and -2.
const OFF: usize = 16;
/// Edge buffer length: up to 2 * 64 entries (index 127 at most) and margins.
const EDGE_LEN: usize = OFF + 2 * 64 + 16;

/// How to predict one transform block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IntraParams {
    /// The intra mode, `DC_PRED`..`PAETH_PRED` (`DC_PRED` for chroma from luma).
    pub mode: u8,
    /// `log2W`, `log2H`: log2 of the block size, 2..6 each.
    pub log2w: u32,
    pub log2h: u32,
    /// `haveLeft`, `haveAbove`, `haveAboveRight`, `haveBelowLeft`.
    pub have_left: bool,
    pub have_above: bool,
    pub have_above_right: bool,
    pub have_below_left: bool,
    /// `maxX`, `maxY`: the last column and row of the plane inside the frame
    /// (`((MiCols * 4) >> subsampling_x) - 1` and the same for rows).
    pub max_x: usize,
    pub max_y: usize,
    /// `AngleDeltaY` or `AngleDeltaUV`, -3..3.
    pub angle_delta: i32,
    /// `Some(filter_intra_mode)` when the luma block uses filter intra.
    pub filter_intra: Option<u8>,
    pub enable_intra_edge_filter: bool,
    /// What the intra filter type process (`get_filter_type`) gives for the
    /// block and plane.
    pub filter_type: bool,
    /// 8, 10 or 12.
    pub bit_depth: u32,
}

#[inline(always)]
fn clip1(v: i32, bd: u32) -> i32 {
    v.clamp(0, (1 << bd) - 1)
}

/// Index of `AboveRow[i]` / `LeftCol[i]` in an edge buffer.
#[inline(always)]
fn ix(i: i32) -> usize {
    (OFF as i32 + i) as usize
}

/// Predicts the `1 << log2w` by `1 << log2h` block at (x, y) of `dst` from
/// the reconstructed samples around it (the intra prediction process).
///
/// The caller guarantees: the block lies inside `dst`'s allocated size,
/// `max_x` / `max_y` lie inside it too and `x <= max_x`, `y <= max_y`, the
/// neighbours are reconstructed, and no other thread touches the block or
/// writes its neighbours meanwhile. Left / above neighbours are read only
/// when `have_left` / `have_above` (and x > 0 / y > 0).
pub(crate) fn predict<P: Pixel>(dst: &PlaneMut<P>, x: usize, y: usize, p: &IntraParams) {
    let log2w = p.log2w.clamp(2, 6);
    let log2h = p.log2h.clamp(2, 6);
    let w = 1usize << log2w;
    let h = 1usize << log2h;
    let bd = p.bit_depth;
    let have_left = p.have_left && x > 0;
    let have_above = p.have_above && y > 0;
    let directional = p.filter_intra.is_none() && (V_PRED..=D67_PRED).contains(&p.mode);

    // Only directional prediction reads past w above and h left.
    let n_above = if directional { w + h } else { w };
    let n_left = if directional { w + h } else { h };

    let mut above = [0i32; EDGE_LEN];
    let mut left = [0i32; EDGE_LEN];

    if !have_above && have_left {
        let v = dst.get(x - 1, y).get();
        above[OFF..OFF + n_above].fill(v);
    } else if !have_above {
        above[OFF..OFF + n_above].fill((1 << (bd - 1)) - 1);
    } else {
        let limit = (p.max_x.min(x + if p.have_above_right { 2 * w } else { w } - 1)).max(x);
        let n = (limit - x + 1).min(n_above);
        // SAFETY: The row above the block is reconstructed and not written
        // meanwhile; the slice is dropped before anything is written.
        let row = unsafe { dst.row(x, y - 1, n) };
        for (d, s) in above[OFF..OFF + n].iter_mut().zip(row) {
            *d = s.get();
        }
        let last = above[OFF + n - 1];
        above[OFF + n..OFF + n_above].fill(last);
    }

    if !have_left && have_above {
        let v = dst.get(x, y - 1).get();
        left[OFF..OFF + n_left].fill(v);
    } else if !have_left {
        left[OFF..OFF + n_left].fill((1 << (bd - 1)) + 1);
    } else {
        let limit = (p.max_y.min(y + if p.have_below_left { 2 * h } else { h } - 1)).max(y);
        let n = (limit - y + 1).min(n_left);
        for i in 0..n {
            left[OFF + i] = dst.get(x - 1, y + i).get();
        }
        let last = left[OFF + n - 1];
        left[OFF + n..OFF + n_left].fill(last);
    }

    let corner = if have_above && have_left {
        dst.get(x - 1, y - 1).get()
    } else if have_above {
        dst.get(x, y - 1).get()
    } else if have_left {
        dst.get(x - 1, y).get()
    } else {
        1 << (bd - 1)
    };
    above[OFF - 1] = corner;
    left[OFF - 1] = corner;

    if let Some(m) = p.filter_intra {
        recursive(dst, x, y, w, h, m.min(4) as usize, &above, &left, bd);
    } else if directional {
        directional_pred(dst, x, y, w, h, p, have_left, have_above, &mut above, &mut left);
    } else {
        match p.mode {
            SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED => {
                smooth(dst, x, y, log2w, log2h, p.mode, &above, &left)
            }
            PAETH_PRED => paeth(dst, x, y, w, h, &above, &left),
            _ => dc(dst, x, y, log2w, log2h, have_left, have_above, &above, &left, bd),
        }
    }
}

/// Fills the block with `v`.
fn fill<P: Pixel>(dst: &PlaneMut<P>, x: usize, y: usize, w: usize, h: usize, v: i32) {
    let v = P::new(v);
    for i in 0..h {
        // SAFETY: The block is this thread's alone; one row slice at a time.
        unsafe { dst.row_mut(x, y + i, w) }.fill(v);
    }
}

/// The DC intra prediction process.
#[allow(clippy::too_many_arguments)]
fn dc<P: Pixel>(
    dst: &PlaneMut<P>, x: usize, y: usize, log2w: u32, log2h: u32, have_left: bool, have_above: bool,
    above: &[i32; EDGE_LEN], left: &[i32; EDGE_LEN], bd: u32,
) {
    let w = 1usize << log2w;
    let h = 1usize << log2h;
    let sum_above = || above[OFF..OFF + w].iter().sum::<i32>();
    let sum_left = || left[OFF..OFF + h].iter().sum::<i32>();
    let v = if have_left && have_above {
        let n = (w + h) as i32;
        (sum_above() + sum_left() + (n >> 1)) / n
    } else if have_left {
        clip1((sum_left() + (h as i32 >> 1)) >> log2h, bd)
    } else if have_above {
        clip1((sum_above() + (w as i32 >> 1)) >> log2w, bd)
    } else {
        1 << (bd - 1)
    };
    fill(dst, x, y, w, h, v);
}

/// The basic intra prediction process (Paeth).
fn paeth<P: Pixel>(
    dst: &PlaneMut<P>, x: usize, y: usize, w: usize, h: usize, above: &[i32; EDGE_LEN], left: &[i32; EDGE_LEN],
) {
    let tl = above[OFF - 1];
    let top = &above[OFF..OFF + w];
    for i in 0..h {
        let l = left[OFF + i];
        // SAFETY: The block is this thread's alone; one row slice at a time.
        let row = unsafe { dst.row_mut(x, y + i, w) };
        for (d, &t) in row.iter_mut().zip(top) {
            let base = t + l - tl;
            let p_left = (base - l).abs();
            let p_top = (base - t).abs();
            let p_top_left = (base - tl).abs();
            let v = if p_left <= p_top && p_left <= p_top_left {
                l
            } else if p_top <= p_top_left {
                t
            } else {
                tl
            };
            *d = P::new(v);
        }
    }
}

/// The smooth intra prediction process (SMOOTH, SMOOTH_V, SMOOTH_H).
#[allow(clippy::too_many_arguments)]
fn smooth<P: Pixel>(
    dst: &PlaneMut<P>, x: usize, y: usize, log2w: u32, log2h: u32, mode: u8, above: &[i32; EDGE_LEN],
    left: &[i32; EDGE_LEN],
) {
    let w = 1usize << log2w;
    let h = 1usize << log2h;
    let wx = sm_weights(log2w);
    let wy = sm_weights(log2h);
    let top = &above[OFF..OFF + w];
    let bottom_left = left[OFF + h - 1];
    let top_right = above[OFF + w - 1];
    for i in 0..h {
        let l = left[OFF + i];
        // SAFETY: The block is this thread's alone; one row slice at a time.
        let row = unsafe { dst.row_mut(x, y + i, w) };
        match mode {
            SMOOTH_PRED => {
                let yw = wy[i];
                let c = (256 - yw) * bottom_left;
                for j in 0..w {
                    let s = yw * top[j] + c + wx[j] * l + (256 - wx[j]) * top_right;
                    row[j] = P::new(round2(s, 9));
                }
            }
            SMOOTH_V_PRED => {
                let yw = wy[i];
                let c = (256 - yw) * bottom_left;
                for j in 0..w {
                    row[j] = P::new(round2(yw * top[j] + c, 8));
                }
            }
            _ => {
                for j in 0..w {
                    row[j] = P::new(round2(wx[j] * l + (256 - wx[j]) * top_right, 8));
                }
            }
        }
    }
}

/// The recursive intra prediction process (filter intra), in strips of two
/// rows.
#[allow(clippy::too_many_arguments)]
fn recursive<P: Pixel>(
    dst: &PlaneMut<P>, x: usize, y: usize, w: usize, h: usize, m: usize, above: &[i32; EDGE_LEN],
    left: &[i32; EDGE_LEN], bd: u32,
) {
    let taps = &INTRA_FILTER_TAPS[m];
    // top[k]: the sample above the strip in column k - 1 (k = 0 is the
    // corner or LeftCol).
    let mut top = [0i32; 65];
    top[..=w].copy_from_slice(&above[OFF - 1..OFF + w]);
    let mut cur = [[0i32; 64]; 2];
    for i2 in 0..h >> 1 {
        for j4 in 0..w >> 2 {
            let c = j4 << 2;
            let mut pv = [0i32; 7];
            pv[..5].copy_from_slice(&top[c..c + 5]);
            if j4 == 0 {
                pv[5] = left[OFF + (i2 << 1)];
                pv[6] = left[OFF + (i2 << 1) + 1];
            } else {
                pv[5] = cur[0][c - 1];
                pv[6] = cur[1][c - 1];
            }
            for k in 0..8 {
                let t = &taps[k];
                let mut pr = 0;
                for i in 0..7 {
                    pr += t[i] * pv[i];
                }
                cur[k >> 2][c + (k & 3)] = clip1(round2_signed(pr, INTRA_FILTER_SCALE_BITS), bd);
            }
        }
        for i1 in 0..2 {
            // SAFETY: The block is this thread's alone; one row slice at a time.
            let row = unsafe { dst.row_mut(x, y + (i2 << 1) + i1, w) };
            for (d, &s) in row.iter_mut().zip(&cur[i1][..w]) {
                *d = P::new(s);
            }
        }
        top[0] = left[OFF + (i2 << 1) + 1];
        top[1..=w].copy_from_slice(&cur[1][..w]);
    }
}

/// The intra edge filter strength selection process.
fn edge_filter_strength(w: usize, h: usize, filter_type: bool, delta: i32) -> usize {
    let d = delta.abs();
    let blk_wh = w + h;
    let mut strength = 0;
    if !filter_type {
        if blk_wh <= 8 {
            if d >= 56 {
                strength = 1;
            }
        } else if blk_wh <= 16 {
            if d >= 40 {
                strength = 1;
            }
        } else if blk_wh <= 24 {
            if d >= 8 {
                strength = 1;
            }
            if d >= 16 {
                strength = 2;
            }
            if d >= 32 {
                strength = 3;
            }
        } else if blk_wh <= 32 {
            strength = 1;
            if d >= 4 {
                strength = 2;
            }
            if d >= 32 {
                strength = 3;
            }
        } else {
            strength = 3;
        }
    } else if blk_wh <= 8 {
        if d >= 40 {
            strength = 1;
        }
        if d >= 64 {
            strength = 2;
        }
    } else if blk_wh <= 16 {
        if d >= 20 {
            strength = 1;
        }
        if d >= 48 {
            strength = 2;
        }
    } else if blk_wh <= 24 {
        if d >= 4 {
            strength = 3;
        }
    } else {
        strength = 3;
    }
    strength
}

/// The intra edge upsample selection process.
fn use_upsample(w: usize, h: usize, filter_type: bool, delta: i32) -> bool {
    let d = delta.abs();
    let blk_wh = w + h;
    if d <= 0 || d >= 40 {
        false
    } else if !filter_type {
        blk_wh <= 16
    } else {
        blk_wh <= 8
    }
}

/// The intra edge filter process on `buf` (`AboveRow` or `LeftCol`), `sz`
/// entries from index -1.
fn edge_filter(buf: &mut [i32; EDGE_LEN], sz: usize, strength: usize) {
    if strength == 0 || sz < 2 {
        return;
    }
    let sz = sz.min(129);
    let mut edge = [0i32; 129];
    edge[..sz].copy_from_slice(&buf[OFF - 1..OFF - 1 + sz]);
    let k = &INTRA_EDGE_KERNEL[strength - 1];
    let last = sz as isize - 1;
    for i in 1..sz {
        let mut s = 0;
        for j in 0..5 {
            let idx = (i as isize - 2 + j as isize).clamp(0, last) as usize;
            s += k[j] * edge[idx];
        }
        buf[OFF + i - 1] = (s + 8) >> 4;
    }
}

/// The intra edge upsample process on `buf`, `num_px` entries from index -1
/// in, entries -2..2 * num_px - 2 out.
fn upsample(buf: &mut [i32; EDGE_LEN], num_px: usize, bd: u32) {
    // The selection allows it only for w + h <= 16.
    let num_px = num_px.min(64);
    let mut dup = [0i32; 64 + 3];
    dup[0] = buf[OFF - 1];
    dup[1..num_px + 2].copy_from_slice(&buf[OFF - 1..OFF + num_px]);
    dup[num_px + 2] = buf[OFF + num_px - 1];
    buf[OFF - 2] = dup[0];
    for i in 0..num_px {
        let s = -dup[i] + 9 * dup[i + 1] + 9 * dup[i + 2] - dup[i + 3];
        buf[OFF + 2 * i - 1] = clip1(round2(s, 4), bd);
        buf[OFF + 2 * i] = dup[i + 2];
    }
}

/// The directional intra prediction process, after the edge arrays are
/// built.
#[allow(clippy::too_many_arguments)]
fn directional_pred<P: Pixel>(
    dst: &PlaneMut<P>, x: usize, y: usize, w: usize, h: usize, p: &IntraParams, have_left: bool,
    have_above: bool, above: &mut [i32; EDGE_LEN], left: &mut [i32; EDGE_LEN],
) {
    let p_angle = MODE_TO_ANGLE[p.mode as usize] + p.angle_delta.clamp(-3, 3) * ANGLE_STEP;
    let mut ua = 0u32;
    let mut ul = 0u32;
    if p.enable_intra_edge_filter {
        if p_angle != 90 && p_angle != 180 {
            if p_angle > 90 && p_angle < 180 && w + h >= 24 {
                let c = round2(left[OFF] * 5 + above[OFF - 1] * 6 + above[OFF] * 5, 4);
                above[OFF - 1] = c;
                left[OFF - 1] = c;
            }
            if have_above {
                let strength = edge_filter_strength(w, h, p.filter_type, p_angle - 90);
                let avail = (p.max_x + 1).saturating_sub(x);
                let num_px = w.min(avail) + if p_angle < 90 { h } else { 0 } + 1;
                edge_filter(above, num_px, strength);
            }
            if have_left {
                let strength = edge_filter_strength(w, h, p.filter_type, p_angle - 180);
                let avail = (p.max_y + 1).saturating_sub(y);
                let num_px = h.min(avail) + if p_angle > 180 { w } else { 0 } + 1;
                edge_filter(left, num_px, strength);
            }
        }
        if use_upsample(w, h, p.filter_type, p_angle - 90) {
            ua = 1;
            upsample(above, w + if p_angle < 90 { h } else { 0 }, p.bit_depth);
        }
        if use_upsample(w, h, p.filter_type, p_angle - 180) {
            ul = 1;
            upsample(left, h + if p_angle > 180 { w } else { 0 }, p.bit_depth);
        }
    }

    let interp = |buf: &[i32; EDGE_LEN], base: i32, shift: i32| -> i32 {
        round2(buf[ix(base)] * (32 - shift) + buf[ix(base + 1)] * shift, 5)
    };

    if p_angle < 90 {
        let dx = DR_INTRA_DERIVATIVE[p_angle as usize];
        let max_base_x = ((w + h - 1) << ua) as i32;
        let edge_v = above[ix(max_base_x)];
        for i in 0..h {
            let idx = (i as i32 + 1) * dx;
            let base0 = idx >> (6 - ua);
            let shift = ((idx << ua) >> 1) & 0x1f;
            // SAFETY: The block is this thread's alone; one row slice at a time.
            let row = unsafe { dst.row_mut(x, y + i, w) };
            for j in 0..w {
                let base = base0 + ((j as i32) << ua);
                let v = if base < max_base_x { interp(above, base, shift) } else { edge_v };
                row[j] = P::new(v);
            }
        }
    } else if p_angle > 90 && p_angle < 180 {
        let dx = DR_INTRA_DERIVATIVE[(180 - p_angle) as usize];
        let dy = DR_INTRA_DERIVATIVE[(p_angle - 90) as usize];
        let min_base = -(1i32 << ua);
        // Per column: the left edge position and fraction, less the row term.
        let mut lbase = [0i32; 64];
        let mut lshift = [0i32; 64];
        for j in 0..w {
            let idx = -((j as i32 + 1) * dy);
            lbase[j] = idx >> (6 - ul);
            lshift[j] = ((idx << ul) >> 1) & 0x1f;
        }
        for i in 0..h {
            let t = (i as i32 + 1) * dx;
            // SAFETY: The block is this thread's alone; one row slice at a time.
            let row = unsafe { dst.row_mut(x, y + i, w) };
            for j in 0..w {
                let idx = ((j as i32) << 6) - t;
                let base = idx >> (6 - ua);
                let v = if base >= min_base {
                    interp(above, base, ((idx << ua) >> 1) & 0x1f)
                } else {
                    // (i << 6) is a whole number of steps at either scale.
                    interp(left, lbase[j] + ((i as i32) << ul), lshift[j])
                };
                row[j] = P::new(v);
            }
        }
    } else if p_angle > 180 {
        let dy = DR_INTRA_DERIVATIVE[(270 - p_angle) as usize];
        let mut cbase = [0i32; 64];
        let mut cshift = [0i32; 64];
        for j in 0..w {
            let idx = (j as i32 + 1) * dy;
            cbase[j] = idx >> (6 - ul);
            cshift[j] = ((idx << ul) >> 1) & 0x1f;
        }
        for i in 0..h {
            let ib = (i as i32) << ul;
            // SAFETY: The block is this thread's alone; one row slice at a time.
            let row = unsafe { dst.row_mut(x, y + i, w) };
            for j in 0..w {
                row[j] = P::new(interp(left, cbase[j] + ib, cshift[j]));
            }
        }
    } else if p_angle == 90 {
        for i in 0..h {
            // SAFETY: The block is this thread's alone; one row slice at a time.
            let row = unsafe { dst.row_mut(x, y + i, w) };
            for (d, &s) in row.iter_mut().zip(&above[OFF..OFF + w]) {
                *d = P::new(s);
            }
        }
    } else {
        for i in 0..h {
            let v = P::new(left[OFF + i]);
            // SAFETY: The block is this thread's alone; one row slice at a time.
            unsafe { dst.row_mut(x, y + i, w) }.fill(v);
        }
    }
}

/// What chroma from luma needs of one chroma transform block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CflParams {
    /// `startX`, `startY`: top left of the chroma transform block.
    pub start_x: usize,
    pub start_y: usize,
    /// `Tx_Width_Log2[ txSz ]`, `Tx_Height_Log2[ txSz ]`: 2..5 (6 allowed).
    pub log2w: u32,
    pub log2h: u32,
    /// `subsampling_x`, `subsampling_y`: 0 or 1.
    pub sub_x: u32,
    pub sub_y: u32,
    /// `MaxLumaW`, `MaxLumaH`: right and bottom end of the last luma
    /// transform block predicted in the block.
    pub max_luma_w: usize,
    pub max_luma_h: usize,
    /// `CflAlphaU` or `CflAlphaV`: -16..16.
    pub alpha: i32,
    pub bit_depth: u32,
}

/// The predict chroma from luma process: adds the scaled luma detail to the
/// DC prediction already in the chroma block.
///
/// The caller guarantees the chroma block and the luma samples read (columns
/// up to `max_luma_w - 1`, rows up to `max_luma_h - 1`) lie inside the
/// planes, `max_luma_w >= 1 << sub_x`, `max_luma_h >= 1 << sub_y`, the luma
/// is reconstructed and no other thread writes it or touches the chroma block
/// meanwhile.
pub(crate) fn cfl<P: Pixel>(chroma: &PlaneMut<P>, luma: &PlaneMut<P>, c: &CflParams) {
    let log2w = c.log2w.clamp(2, 6);
    let log2h = c.log2h.clamp(2, 6);
    let w = 1usize << log2w;
    let h = 1usize << log2h;
    let sub_x = c.sub_x.min(1);
    let sub_y = c.sub_y.min(1);
    let shift = 3 - sub_x - sub_y;
    let max_lx = c.max_luma_w.saturating_sub(1 << sub_x);
    let max_ly = c.max_luma_h.saturating_sub(1 << sub_y);

    let mut lx = [0usize; 64];
    for j in 0..w {
        lx[j] = ((c.start_x + j) << sub_x).min(max_lx);
    }
    let x0 = lx[0];
    let len = lx[w - 1] + sub_x as usize + 1 - x0;

    let mut l = [0i16; 64 * 64];
    let mut sum = 0i32;
    for i in 0..h {
        let ly = ((c.start_y + i) << sub_y).min(max_ly);
        // SAFETY: The luma is reconstructed and not written meanwhile.
        let r0 = unsafe { luma.row(x0, ly, len) };
        let r1 = if sub_y == 1 { unsafe { luma.row(x0, ly + 1, len) } } else { r0 };
        let out = &mut l[i * w..(i + 1) * w];
        for j in 0..w {
            let k = lx[j] - x0;
            let mut t = r0[k].get();
            if sub_x == 1 {
                t += r0[k + 1].get();
            }
            if sub_y == 1 {
                t += r1[k].get();
                if sub_x == 1 {
                    t += r1[k + 1].get();
                }
            }
            let v = t << shift;
            out[j] = v as i16;
            sum += v;
        }
    }
    let avg = round2(sum, log2w + log2h);

    let max = (1 << c.bit_depth) - 1;
    for i in 0..h {
        // SAFETY: The chroma block is this thread's alone; one row slice at a time.
        let row = unsafe { chroma.row_mut(c.start_x, c.start_y + i, w) };
        for (d, &v) in row.iter_mut().zip(&l[i * w..(i + 1) * w]) {
            let scaled = round2_signed(c.alpha * (v as i32 - avg), 6);
            *d = P::new((d.get() + scaled).clamp(0, max));
        }
    }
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
            (self.0 >> 32) as u32
        }
    }

    /// The spec's process, written literally, for comparison.
    fn reference<P: Pixel>(dst: &PlaneMut<P>, x: usize, y: usize, p: &IntraParams) -> Vec<Vec<i32>> {
        let w = 1i32 << p.log2w;
        let h = 1i32 << p.log2h;
        let bd = p.bit_depth;
        let (x, y) = (x as i32, y as i32);
        let cf = |yy: i32, xx: i32| dst.get(xx as usize, yy as usize).get();
        let clip1 = |v: i32| v.clamp(0, (1 << bd) - 1);
        let (max_x, max_y) = (p.max_x as i32, p.max_y as i32);
        const O: i32 = 300;
        let mut above = vec![i32::MIN; 700];
        let mut left = vec![i32::MIN; 700];
        let a = |v: &Vec<i32>, i: i32| {
            let r = v[(i + O) as usize];
            assert!(r != i32::MIN, "unset edge entry {i}");
            r
        };
        for i in 0..w + h {
            above[(i + O) as usize] = if !p.have_above && p.have_left {
                cf(y, x - 1)
            } else if !p.have_above {
                (1 << (bd - 1)) - 1
            } else {
                let lim = max_x.min(x + if p.have_above_right { 2 * w } else { w } - 1);
                cf(y - 1, lim.min(x + i))
            };
            left[(i + O) as usize] = if !p.have_left && p.have_above {
                cf(y - 1, x)
            } else if !p.have_left {
                (1 << (bd - 1)) + 1
            } else {
                let lim = max_y.min(y + if p.have_below_left { 2 * h } else { h } - 1);
                cf(lim.min(y + i), x - 1)
            };
        }
        let corner = if p.have_above && p.have_left {
            cf(y - 1, x - 1)
        } else if p.have_above {
            cf(y - 1, x)
        } else if p.have_left {
            cf(y, x - 1)
        } else {
            1 << (bd - 1)
        };
        above[(O - 1) as usize] = corner;
        left[(O - 1) as usize] = corner;
        let mut pred = vec![vec![0i32; w as usize]; h as usize];
        let mode = p.mode;
        if let Some(fm) = p.filter_intra {
            for i2 in 0..h >> 1 {
                for j4 in 0..w >> 2 {
                    let mut pv = [0i32; 7];
                    for i in 0..7 {
                        pv[i as usize] = if i < 5 {
                            if i2 == 0 {
                                a(&above, (j4 << 2) + i - 1)
                            } else if j4 == 0 && i == 0 {
                                a(&left, (i2 << 1) - 1)
                            } else {
                                pred[((i2 << 1) - 1) as usize][((j4 << 2) + i - 1) as usize]
                            }
                        } else if j4 == 0 {
                            a(&left, (i2 << 1) + i - 5)
                        } else {
                            pred[((i2 << 1) + i - 5) as usize][((j4 << 2) - 1) as usize]
                        };
                    }
                    for i1 in 0..2 {
                        for j1 in 0..4 {
                            let mut pr = 0;
                            for i in 0..7 {
                                pr += INTRA_FILTER_TAPS[fm as usize][((i1 << 2) + j1) as usize][i] * pv[i];
                            }
                            pred[((i2 << 1) + i1) as usize][((j4 << 2) + j1) as usize] =
                                clip1(round2_signed(pr, INTRA_FILTER_SCALE_BITS));
                        }
                    }
                }
            }
        } else if (V_PRED..=D67_PRED).contains(&mode) {
            let p_angle = MODE_TO_ANGLE[mode as usize] + p.angle_delta * ANGLE_STEP;
            let mut ua = 0;
            let mut ul = 0;
            let edge_filter = |buf: &mut Vec<i32>, sz: i32, strength: usize| {
                if strength == 0 {
                    return;
                }
                let edge: Vec<i32> = (0..sz).map(|i| buf[(i - 1 + O) as usize]).collect();
                for i in 1..sz {
                    let mut s = 0;
                    for j in 0..5 {
                        let k = (i - 2 + j).clamp(0, sz - 1);
                        s += INTRA_EDGE_KERNEL[strength - 1][j as usize] * edge[k as usize];
                    }
                    buf[(i - 1 + O) as usize] = (s + 8) >> 4;
                }
            };
            let upsample = |buf: &mut Vec<i32>, num_px: i32| {
                let mut dup = vec![0; (num_px + 3) as usize];
                dup[0] = buf[(O - 1) as usize];
                for i in -1..num_px {
                    dup[(i + 2) as usize] = buf[(i + O) as usize];
                }
                dup[(num_px + 2) as usize] = buf[(num_px - 1 + O) as usize];
                buf[(O - 2) as usize] = dup[0];
                for i in 0..num_px as usize {
                    let s = -dup[i] + 9 * dup[i + 1] + 9 * dup[i + 2] - dup[i + 3];
                    buf[(2 * i as i32 - 1 + O) as usize] = clip1(round2(s, 4));
                    buf[(2 * i as i32 + O) as usize] = dup[i + 2];
                }
            };
            if p.enable_intra_edge_filter {
                if p_angle != 90 && p_angle != 180 {
                    if p_angle > 90 && p_angle < 180 && w + h >= 24 {
                        let s = a(&left, 0) * 5 + a(&above, -1) * 6 + a(&above, 0) * 5;
                        above[(O - 1) as usize] = round2(s, 4);
                        left[(O - 1) as usize] = round2(s, 4);
                    }
                    if p.have_above {
                        let st = edge_filter_strength(w as usize, h as usize, p.filter_type, p_angle - 90);
                        let n = w.min(max_x - x + 1) + if p_angle < 90 { h } else { 0 } + 1;
                        edge_filter(&mut above, n, st);
                    }
                    if p.have_left {
                        let st = edge_filter_strength(w as usize, h as usize, p.filter_type, p_angle - 180);
                        let n = h.min(max_y - y + 1) + if p_angle > 180 { w } else { 0 } + 1;
                        edge_filter(&mut left, n, st);
                    }
                }
                if use_upsample(w as usize, h as usize, p.filter_type, p_angle - 90) {
                    ua = 1;
                    upsample(&mut above, w + if p_angle < 90 { h } else { 0 });
                }
                if use_upsample(w as usize, h as usize, p.filter_type, p_angle - 180) {
                    ul = 1;
                    upsample(&mut left, h + if p_angle > 180 { w } else { 0 });
                }
            }
            let dx = if p_angle < 90 {
                DR_INTRA_DERIVATIVE[p_angle as usize]
            } else if p_angle > 90 && p_angle < 180 {
                DR_INTRA_DERIVATIVE[(180 - p_angle) as usize]
            } else {
                0
            };
            let dy = if p_angle > 90 && p_angle < 180 {
                DR_INTRA_DERIVATIVE[(p_angle - 90) as usize]
            } else if p_angle > 180 {
                DR_INTRA_DERIVATIVE[(270 - p_angle) as usize]
            } else {
                0
            };
            for i in 0..h {
                for j in 0..w {
                    let v = if p_angle < 90 {
                        let idx = (i + 1) * dx;
                        let base = (idx >> (6 - ua)) + (j << ua);
                        let shift = ((idx << ua) >> 1) & 0x1f;
                        let max_base_x = (w + h - 1) << ua;
                        if base < max_base_x {
                            round2(a(&above, base) * (32 - shift) + a(&above, base + 1) * shift, 5)
                        } else {
                            a(&above, max_base_x)
                        }
                    } else if p_angle > 90 && p_angle < 180 {
                        let idx = (j << 6) - (i + 1) * dx;
                        let base = idx >> (6 - ua);
                        if base >= -(1 << ua) {
                            let shift = ((idx << ua) >> 1) & 0x1f;
                            round2(a(&above, base) * (32 - shift) + a(&above, base + 1) * shift, 5)
                        } else {
                            let idx = (i << 6) - (j + 1) * dy;
                            let base = idx >> (6 - ul);
                            let shift = ((idx << ul) >> 1) & 0x1f;
                            round2(a(&left, base) * (32 - shift) + a(&left, base + 1) * shift, 5)
                        }
                    } else if p_angle > 180 {
                        let idx = (j + 1) * dy;
                        let base = (idx >> (6 - ul)) + (i << ul);
                        let shift = ((idx << ul) >> 1) & 0x1f;
                        round2(a(&left, base) * (32 - shift) + a(&left, base + 1) * shift, 5)
                    } else if p_angle == 90 {
                        a(&above, j)
                    } else {
                        a(&left, i)
                    };
                    pred[i as usize][j as usize] = v;
                }
            }
        } else if mode == SMOOTH_PRED || mode == SMOOTH_V_PRED || mode == SMOOTH_H_PRED {
            let wx = sm_weights(p.log2w);
            let wy = sm_weights(p.log2h);
            for i in 0..h {
                for j in 0..w {
                    let (iu, ju) = (i as usize, j as usize);
                    pred[iu][ju] = if mode == SMOOTH_PRED {
                        let s = wy[iu] * a(&above, j) + (256 - wy[iu]) * a(&left, h - 1)
                            + wx[ju] * a(&left, i) + (256 - wx[ju]) * a(&above, w - 1);
                        round2(s, 9)
                    } else if mode == SMOOTH_V_PRED {
                        round2(wy[iu] * a(&above, j) + (256 - wy[iu]) * a(&left, h - 1), 8)
                    } else {
                        round2(wx[ju] * a(&left, i) + (256 - wx[ju]) * a(&above, w - 1), 8)
                    };
                }
            }
        } else if mode == DC_PRED {
            let v = if p.have_left && p.have_above {
                let mut sum = 0;
                for k in 0..h {
                    sum += a(&left, k);
                }
                for k in 0..w {
                    sum += a(&above, k);
                }
                sum += (w + h) >> 1;
                sum / (w + h)
            } else if p.have_left {
                let sum: i32 = (0..h).map(|k| a(&left, k)).sum();
                clip1((sum + (h >> 1)) >> p.log2h)
            } else if p.have_above {
                let sum: i32 = (0..w).map(|k| a(&above, k)).sum();
                clip1((sum + (w >> 1)) >> p.log2w)
            } else {
                1 << (bd - 1)
            };
            for r in pred.iter_mut() {
                r.fill(v);
            }
        } else {
            for i in 0..h {
                for j in 0..w {
                    let base = a(&above, j) + a(&left, i) - a(&above, -1);
                    let pl = (base - a(&left, i)).abs();
                    let pt = (base - a(&above, j)).abs();
                    let ptl = (base - a(&above, -1)).abs();
                    pred[i as usize][j as usize] = if pl <= pt && pl <= ptl {
                        a(&left, i)
                    } else if pt <= ptl {
                        a(&above, j)
                    } else {
                        a(&above, -1)
                    };
                }
            }
        }
        pred
    }

    fn params(mode: u8, log2w: u32, log2h: u32) -> IntraParams {
        IntraParams {
            mode,
            log2w,
            log2h,
            have_left: true,
            have_above: true,
            have_above_right: true,
            have_below_left: true,
            max_x: 1000,
            max_y: 1000,
            angle_delta: 0,
            filter_intra: None,
            enable_intra_edge_filter: false,
            filter_type: false,
            bit_depth: 8,
        }
    }

    fn block<P: Pixel>(pl: &PlaneMut<P>, x: usize, y: usize, w: usize, h: usize) -> Vec<Vec<i32>> {
        (0..h).map(|i| (0..w).map(|j| pl.get(x + j, y + i).get()).collect()).collect()
    }

    /// A plane with `above` in row 0 from column 1, `left` in column 0 from
    /// row 1, `corner` at (0, 0); the block is at (1, 1).
    fn edged(above: &[i32], left: &[i32], corner: i32) -> Plane<u16> {
        let mut pl = Plane::<u16>::new(140, 140);
        pl.data[0] = corner as u16;
        for (i, &v) in above.iter().enumerate() {
            pl.data[1 + i] = v as u16;
        }
        for (i, &v) in left.iter().enumerate() {
            pl.data[(1 + i) * 140] = v as u16;
        }
        pl
    }

    #[test]
    fn dc_above_only() {
        let mut pl = edged(&[10, 20, 30, 41], &[], 0);
        let v = pl.view();
        let mut p = params(DC_PRED, 2, 2);
        p.have_left = false;
        predict(&v, 1, 1, &p);
        // (101 + 2) >> 2 = 25.
        assert!(block(&v, 1, 1, 4, 4).iter().flatten().all(|&s| s == 25));
    }

    #[test]
    fn dc_both_rect() {
        let mut pl = edged(&[10; 8], &[40, 40, 40, 40], 0);
        let v = pl.view();
        predict(&v, 1, 1, &params(DC_PRED, 3, 2));
        // (80 + 160 + 6) / 12 = 20.
        assert!(block(&v, 1, 1, 8, 4).iter().flatten().all(|&s| s == 20));
    }

    #[test]
    fn dc_none() {
        let mut pl = Plane::<u16>::new(16, 16);
        let v = pl.view();
        let mut p = params(DC_PRED, 2, 2);
        p.have_left = false;
        p.have_above = false;
        p.bit_depth = 10;
        predict(&v, 4, 4, &p);
        assert!(block(&v, 4, 4, 4, 4).iter().flatten().all(|&s| s == 512));
    }

    #[test]
    fn v_and_h_copy() {
        let mut pl = edged(&[1, 2, 3, 4, 9, 9, 9, 9], &[5, 6, 7, 8, 9, 9, 9, 9], 0);
        let v = pl.view();
        predict(&v, 1, 1, &params(V_PRED, 2, 2));
        assert!(block(&v, 1, 1, 4, 4).iter().all(|r| r == &[1, 2, 3, 4]));
        let mut pl = edged(&[1, 2, 3, 4, 9, 9, 9, 9], &[5, 6, 7, 8, 9, 9, 9, 9], 0);
        let v = pl.view();
        let mut p = params(H_PRED, 2, 2);
        p.enable_intra_edge_filter = true;
        predict(&v, 1, 1, &p);
        let b = block(&v, 1, 1, 4, 4);
        for (i, r) in b.iter().enumerate() {
            assert!(r.iter().all(|&s| s == 5 + i as i32));
        }
    }

    #[test]
    fn paeth_picks() {
        // Corner 10, above 20, left 30: base = 40, pLeft 10, pTop 20, pTopLeft 30 -> left.
        let mut pl = edged(&[20, 20, 20, 20], &[30, 30, 30, 30], 10);
        let v = pl.view();
        predict(&v, 1, 1, &params(PAETH_PRED, 2, 2));
        assert!(block(&v, 1, 1, 4, 4).iter().flatten().all(|&s| s == 30));
        // Corner 30, above 20, left 30: base = 20, pLeft 10, pTop 0 -> above.
        let mut pl = edged(&[20, 20, 20, 20], &[30, 30, 30, 30], 30);
        let v = pl.view();
        predict(&v, 1, 1, &params(PAETH_PRED, 2, 2));
        assert!(block(&v, 1, 1, 4, 4).iter().flatten().all(|&s| s == 20));
        // Corner 25, above 20, left 30: base = 25, pLeft 5, pTop 5, pTopLeft 0 -> corner.
        let mut pl = edged(&[20, 20, 20, 20], &[30, 30, 30, 30], 25);
        let v = pl.view();
        predict(&v, 1, 1, &params(PAETH_PRED, 2, 2));
        assert!(block(&v, 1, 1, 4, 4).iter().flatten().all(|&s| s == 25));
    }

    #[test]
    fn smooth_weights() {
        // SMOOTH_V with above 0 and bottom-left 256: row i is 256 - w[i].
        let mut pl = edged(&[0, 0, 0, 0], &[9, 9, 9, 256], 0);
        let v = pl.view();
        predict(&v, 1, 1, &params(SMOOTH_V_PRED, 2, 2));
        let b = block(&v, 1, 1, 4, 4);
        for i in 0..4 {
            assert!(b[i].iter().all(|&s| s == 256 - SM_WEIGHTS_4[i]));
        }
        // SMOOTH_H with left 0 and top-right 256: column j is 256 - w[j].
        let mut pl = edged(&[9, 9, 9, 256], &[0, 0, 0, 0], 0);
        let v = pl.view();
        predict(&v, 1, 1, &params(SMOOTH_H_PRED, 2, 2));
        let b = block(&v, 1, 1, 4, 4);
        for r in &b {
            assert_eq!(r, &[1, 107, 171, 192]);
        }
        // SMOOTH on a ramp: row 0, column 0 with above[0] = 0, left[0] = 0,
        // bottom-left 100, top-right 100: (1 * 100 + 1 * 100 + 256) >> 9 = 0.
        let mut pl = edged(&[0, 10, 20, 100], &[0, 10, 20, 100], 0);
        let v = pl.view();
        predict(&v, 1, 1, &params(SMOOTH_PRED, 2, 2));
        let b = block(&v, 1, 1, 4, 4);
        assert_eq!(b[0][0], 0);
        // (255 * 10 + 1 * 100 + 149 * 0 + 107 * 100 + 256) >> 9 = 26.
        assert_eq!(b[0][1], 26);
        assert_eq!(b[3][3], round2(64 * 100 + 192 * 100 + 64 * 100 + 192 * 100, 9));
    }

    #[test]
    fn filter_intra_constant() {
        for m in 0..5 {
            for bd in [8, 10, 12] {
                let c = (1 << bd) - 1;
                let mut pl = edged(&[c; 32], &[c; 32], c);
                let v = pl.view();
                let mut p = params(DC_PRED, 4, 3);
                p.bit_depth = bd;
                p.filter_intra = Some(m);
                predict(&v, 1, 1, &p);
                assert!(block(&v, 1, 1, 16, 8).iter().flatten().all(|&s| s == c), "mode {m} bd {bd}");
            }
        }
    }

    #[test]
    fn edge_filter_and_upsample() {
        let mut buf = [0i32; EDGE_LEN];
        let vals = [0, 16, 32, 48, 64, 80];
        buf[OFF - 1..OFF + 5].copy_from_slice(&vals);
        // Kernel 0 4 8 4 0 on a ramp keeps the inner samples; the last one
        // sees its clamped neighbour.
        edge_filter(&mut buf, 6, 1);
        assert_eq!(&buf[OFF - 1..OFF + 5], &[0, 16, 32, 48, 64, 76]);
        // Upsampling a ramp puts the midpoints between the samples.
        let mut buf = [0i32; EDGE_LEN];
        buf[OFF - 1..OFF + 4].copy_from_slice(&[0, 16, 32, 48, 64]);
        upsample(&mut buf, 4, 8);
        // dup = 0 0 16 32 48 64 64: buf[-1] = round2(0 + 0 + 144 - 32, 4) = 7.
        assert_eq!(&buf[OFF - 2..OFF + 7], &[0, 7, 16, 24, 32, 40, 48, 57, 64]);
    }

    #[test]
    fn cfl_alpha_zero_and_flat() {
        let mut lu = Plane::<u8>::new(32, 32);
        for (i, s) in lu.data.iter_mut().enumerate() {
            *s = (i * 7 % 256) as u8;
        }
        let mut ch = Plane::<u8>::new(16, 16);
        ch.data.fill(77);
        let (lv, cv) = (lu.view(), ch.view());
        let mut c = CflParams {
            start_x: 4,
            start_y: 4,
            log2w: 2,
            log2h: 2,
            sub_x: 1,
            sub_y: 1,
            max_luma_w: 16,
            max_luma_h: 16,
            alpha: 0,
            bit_depth: 8,
        };
        cfl(&cv, &lv, &c);
        assert!(ch.data.iter().all(|&s| s == 77));
        // Flat luma: no detail to add whatever alpha is.
        lu.data.fill(200);
        let (lv, cv) = (lu.view(), ch.view());
        c.alpha = -16;
        cfl(&cv, &lv, &c);
        assert!(ch.data.iter().all(|&s| s == 77));
    }

    /// The spec's chroma from luma, literally.
    fn cfl_reference(chroma: &PlaneMut<u16>, luma: &PlaneMut<u16>, c: &CflParams) -> Vec<Vec<i32>> {
        let w = 1usize << c.log2w;
        let h = 1usize << c.log2h;
        let (sx, sy) = (c.sub_x as usize, c.sub_y as usize);
        let mut l = vec![vec![0i32; w]; h];
        let mut avg = 0;
        for i in 0..h {
            let ly = ((c.start_y + i) << sy).min(c.max_luma_h - (1 << sy));
            for j in 0..w {
                let lx = ((c.start_x + j) << sx).min(c.max_luma_w - (1 << sx));
                let mut t = 0;
                for dy in 0..=sy {
                    for dx in 0..=sx {
                        t += luma.get(lx + dx, ly + dy).get();
                    }
                }
                let v = t << (3 - sx - sy);
                l[i][j] = v;
                avg += v;
            }
        }
        let avg = round2(avg, c.log2w + c.log2h);
        let mut out = vec![vec![0; w]; h];
        for i in 0..h {
            for j in 0..w {
                let dc = chroma.get(c.start_x + j, c.start_y + i).get();
                let s = round2_signed(c.alpha * (l[i][j] - avg), 6);
                out[i][j] = (dc + s).clamp(0, (1 << c.bit_depth) - 1);
            }
        }
        out
    }

    #[test]
    fn cfl_matches_reference() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for &(sx, sy) in &[(1u32, 1u32), (1, 0), (0, 0)] {
            for bd in [8u32, 10, 12] {
                for log2w in 2..=5 {
                    for log2h in 2..=5 {
                        for _ in 0..3 {
                            let mut lu = Plane::<u16>::new(160, 160);
                            let max = (1u32 << bd) - 1;
                            for s in lu.data.iter_mut() {
                                *s = match rng.next() % 4 {
                                    0 => 0,
                                    1 => max as u16,
                                    _ => (rng.next() % (max + 1)) as u16,
                                };
                            }
                            let mut ch = Plane::<u16>::new(80, 80);
                            for s in ch.data.iter_mut() {
                                *s = (rng.next() % (max + 1)) as u16;
                            }
                            let (w, h) = (1usize << log2w, 1usize << log2h);
                            let start_x = 4 * (rng.next() as usize % 4);
                            let start_y = 4 * (rng.next() as usize % 4);
                            // Sometimes cut the luma short, as at a block's edge.
                            let full_w = (start_x + w) << sx;
                            let full_h = (start_y + h) << sy;
                            let max_luma_w = if rng.next().is_multiple_of(2) { full_w } else { full_w - 4 * (1 << sx) };
                            let max_luma_h = if rng.next().is_multiple_of(2) { full_h } else { full_h - 4 * (1 << sy) };
                            let c = CflParams {
                                start_x,
                                start_y,
                                log2w,
                                log2h,
                                sub_x: sx,
                                sub_y: sy,
                                max_luma_w: max_luma_w.max(1 << sx),
                                max_luma_h: max_luma_h.max(1 << sy),
                                alpha: rng.next() as i32 % 17,
                                bit_depth: bd,
                            };
                            let (lv, cv) = (lu.view(), ch.view());
                            let want = cfl_reference(&cv, &lv, &c);
                            cfl(&cv, &lv, &c);
                            assert_eq!(block(&cv, start_x, start_y, w, h), want);
                        }
                    }
                }
            }
        }
    }

    /// Every mode, size, angle delta and neighbour combination against the
    /// literal spec, with random and extreme edges at each bit depth, and at
    /// the right and bottom frame edge.
    #[test]
    fn all_modes_match_reference() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let mut pl = Plane::<u16>::new(200, 200);
        for bd in [8u32, 10, 12] {
            let max = (1i32 << bd) - 1;
            for log2w in 2..=6u32 {
                for log2h in 2..=6u32 {
                    for mode in DC_PRED..=PAETH_PRED {
                        let deltas: &[i32] =
                            if (V_PRED..=D67_PRED).contains(&mode) { &[-3, -2, -1, 0, 1, 2, 3] } else { &[0] };
                        for &delta in deltas {
                            for flags in 0..16u32 {
                                for variant in 0..2 {
                                    let (w, h) = (1usize << log2w, 1usize << log2h);
                                    let x = 4 * (1 + rng.next() as usize % 8);
                                    let y = 4 * (1 + rng.next() as usize % 8);
                                    let mut sample = || match (variant, rng.next() % 3) {
                                        (0, _) | (_, 0) => (rng.next() % (max as u32 + 1)) as u16,
                                        (_, 1) => 0,
                                        _ => max as u16,
                                    };
                                    for j in x - 1..x + 2 * w {
                                        pl.data[(y - 1) * 200 + j] = sample();
                                    }
                                    for i in y..y + 2 * h {
                                        pl.data[i * 200 + x - 1] = sample();
                                    }
                                    let mut p = params(mode, log2w, log2h);
                                    p.bit_depth = bd;
                                    p.angle_delta = delta;
                                    p.have_left = flags & 1 != 0;
                                    p.have_above = flags & 2 != 0;
                                    p.have_above_right = flags & 4 != 0;
                                    p.have_below_left = flags & 8 != 0;
                                    p.enable_intra_edge_filter = !rng.next().is_multiple_of(4);
                                    p.filter_type = rng.next().is_multiple_of(2);
                                    // Frame edge somewhere inside or past the neighbours.
                                    p.max_x = x + rng.next() as usize % (2 * w + 4);
                                    p.max_y = y + rng.next() as usize % (2 * h + 4);
                                    if mode == DC_PRED && log2w <= 5 && log2h <= 5 && rng.next().is_multiple_of(2) {
                                        p.filter_intra = Some((rng.next() % 5) as u8);
                                    }
                                    let v = pl.view();
                                    let want = reference(&v, x, y, &p);
                                    predict(&v, x, y, &p);
                                    assert_eq!(block(&v, x, y, w, h), want, "{w}x{h} at ({x}, {y}) {p:?}");
                                    assert!(want.iter().flatten().all(|&s| (0..=max).contains(&s)));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn u8_planes() {
        let mut pl = Plane::<u8>::new(64, 64);
        for (i, s) in pl.data.iter_mut().enumerate() {
            *s = if i % 3 == 0 { 255 } else { 0 };
        }
        let v = pl.view();
        for mode in DC_PRED..=PAETH_PRED {
            for delta in -3..=3 {
                let mut p = params(mode, 3, 4);
                p.angle_delta = delta;
                p.enable_intra_edge_filter = true;
                p.max_x = 40;
                p.max_y = 40;
                predict(&v, 8, 8, &p);
            }
        }
    }
}
