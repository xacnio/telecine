//! Blending masks of inter prediction (spec 7.11.3.9 to 7.11.3.14): the
//! overlapped motion masks, the wedge, difference and inter-intra masks of
//! compound predictions, and the mask blend.

#![allow(dead_code)]

use std::sync::OnceLock;

use super::common::*;

/// `Wedge_Bits`: block sizes with wedge masks have 4.
pub(crate) const WEDGE_BITS: [u8; BLOCK_SIZES] = [0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 0, 0];

const MASK_MASTER_SIZE: usize = 64;
const WEDGE_TYPES: usize = 16;

const WEDGE_HORIZONTAL: u8 = 0;
const WEDGE_VERTICAL: u8 = 1;
const WEDGE_OBLIQUE27: u8 = 2;
const WEDGE_OBLIQUE63: u8 = 3;
const WEDGE_OBLIQUE117: u8 = 4;
const WEDGE_OBLIQUE153: u8 = 5;

/// `Wedge_Codebook`: direction, x offset and y offset in eighths, by block
/// shape (taller, wider, square) and wedge index.
pub(crate) const WEDGE_CODEBOOK: [[[u8; 3]; WEDGE_TYPES]; 3] = [
    [
        [WEDGE_OBLIQUE27, 4, 4], [WEDGE_OBLIQUE63, 4, 4], [WEDGE_OBLIQUE117, 4, 4], [WEDGE_OBLIQUE153, 4, 4],
        [WEDGE_HORIZONTAL, 4, 2], [WEDGE_HORIZONTAL, 4, 4], [WEDGE_HORIZONTAL, 4, 6], [WEDGE_VERTICAL, 4, 4],
        [WEDGE_OBLIQUE27, 4, 2], [WEDGE_OBLIQUE27, 4, 6], [WEDGE_OBLIQUE153, 4, 2], [WEDGE_OBLIQUE153, 4, 6],
        [WEDGE_OBLIQUE63, 2, 4], [WEDGE_OBLIQUE63, 6, 4], [WEDGE_OBLIQUE117, 2, 4], [WEDGE_OBLIQUE117, 6, 4],
    ],
    [
        [WEDGE_OBLIQUE27, 4, 4], [WEDGE_OBLIQUE63, 4, 4], [WEDGE_OBLIQUE117, 4, 4], [WEDGE_OBLIQUE153, 4, 4],
        [WEDGE_VERTICAL, 2, 4], [WEDGE_VERTICAL, 4, 4], [WEDGE_VERTICAL, 6, 4], [WEDGE_HORIZONTAL, 4, 4],
        [WEDGE_OBLIQUE27, 4, 2], [WEDGE_OBLIQUE27, 4, 6], [WEDGE_OBLIQUE153, 4, 2], [WEDGE_OBLIQUE153, 4, 6],
        [WEDGE_OBLIQUE63, 2, 4], [WEDGE_OBLIQUE63, 6, 4], [WEDGE_OBLIQUE117, 2, 4], [WEDGE_OBLIQUE117, 6, 4],
    ],
    [
        [WEDGE_OBLIQUE27, 4, 4], [WEDGE_OBLIQUE63, 4, 4], [WEDGE_OBLIQUE117, 4, 4], [WEDGE_OBLIQUE153, 4, 4],
        [WEDGE_HORIZONTAL, 4, 2], [WEDGE_HORIZONTAL, 4, 6], [WEDGE_VERTICAL, 2, 4], [WEDGE_VERTICAL, 6, 4],
        [WEDGE_OBLIQUE27, 4, 2], [WEDGE_OBLIQUE27, 4, 6], [WEDGE_OBLIQUE153, 4, 2], [WEDGE_OBLIQUE153, 4, 6],
        [WEDGE_OBLIQUE63, 2, 4], [WEDGE_OBLIQUE63, 6, 4], [WEDGE_OBLIQUE117, 2, 4], [WEDGE_OBLIQUE117, 6, 4],
    ],
];

const WEDGE_MASTER_OBLIQUE_ODD: [u8; MASK_MASTER_SIZE] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 6, 18,
    37, 53, 60, 63, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
    64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
];

const WEDGE_MASTER_OBLIQUE_EVEN: [u8; MASK_MASTER_SIZE] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 4, 11, 27,
    46, 58, 62, 63, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
    64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
];

const WEDGE_MASTER_VERTICAL: [u8; MASK_MASTER_SIZE] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 7, 21,
    43, 57, 62, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
    64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64,
];

/// `Ii_Weights_1d`.
pub(crate) const II_WEIGHTS_1D: [u8; 128] = [
    60, 58, 56, 54, 52, 50, 48, 47, 45, 44, 42, 41, 39, 38, 37, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23,
    22, 22, 21, 20, 19, 19, 18, 18, 17, 16, 16, 15, 15, 14, 14, 13, 13, 12, 12, 12, 11, 11, 10, 10, 10, 9, 9, 9, 8,
    8, 8, 8, 7, 7, 7, 7, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];

const OBMC_MASK_2: [u8; 2] = [45, 64];
const OBMC_MASK_4: [u8; 4] = [39, 50, 59, 64];
const OBMC_MASK_8: [u8; 8] = [36, 42, 48, 53, 57, 61, 64, 64];
const OBMC_MASK_16: [u8; 16] = [34, 37, 40, 43, 46, 49, 52, 54, 56, 58, 60, 61, 64, 64, 64, 64];
const OBMC_MASK_32: [u8; 32] = [
    33, 35, 36, 38, 40, 41, 43, 44, 45, 47, 48, 50, 51, 52, 53, 55, 56, 57, 58, 59, 60, 60, 61, 62, 64, 64, 64, 64,
    64, 64, 64, 64,
];

/// `get_obmc_mask`: the overlapped motion weights for a length.
pub(crate) fn obmc_mask(len: usize) -> &'static [u8] {
    match len {
        2 => &OBMC_MASK_2,
        4 => &OBMC_MASK_4,
        8 => &OBMC_MASK_8,
        16 => &OBMC_MASK_16,
        _ => &OBMC_MASK_32,
    }
}

/// `WedgeMasks`, each block size's masks one after the other.
struct WedgeMasks {
    data: Vec<u8>,
    /// Start of a block size's 2 x 16 masks; unused for sizes without.
    offset: [usize; BLOCK_SIZES],
}

fn block_shape(bsize: u8) -> usize {
    let w4 = NUM_4X4_W[bsize as usize];
    let h4 = NUM_4X4_H[bsize as usize];
    if h4 > w4 {
        0
    } else if h4 < w4 {
        1
    } else {
        2
    }
}

/// `initialise_wedge_mask_table`.
fn initialise_wedge_mask_table() -> WedgeMasks {
    const N: usize = MASK_MASTER_SIZE;
    let mut master = vec![[[0u8; N]; N]; 6];
    for j in 0..N {
        let mut shift = (N / 4) as i32;
        for i in (0..N).step_by(2) {
            let o = WEDGE_OBLIQUE63 as usize;
            master[o][i][j] = WEDGE_MASTER_OBLIQUE_EVEN[(j as i32 - shift).clamp(0, N as i32 - 1) as usize];
            shift -= 1;
            master[o][i + 1][j] = WEDGE_MASTER_OBLIQUE_ODD[(j as i32 - shift).clamp(0, N as i32 - 1) as usize];
            master[WEDGE_VERTICAL as usize][i][j] = WEDGE_MASTER_VERTICAL[j];
            master[WEDGE_VERTICAL as usize][i + 1][j] = WEDGE_MASTER_VERTICAL[j];
        }
    }
    for i in 0..N {
        for j in 0..N {
            let msk = master[WEDGE_OBLIQUE63 as usize][i][j];
            master[WEDGE_OBLIQUE27 as usize][j][i] = msk;
            master[WEDGE_OBLIQUE117 as usize][i][N - 1 - j] = 64 - msk;
            master[WEDGE_OBLIQUE153 as usize][N - 1 - j][i] = 64 - msk;
            master[WEDGE_HORIZONTAL as usize][j][i] = master[WEDGE_VERTICAL as usize][i][j];
        }
    }
    let mut data = Vec::new();
    let mut offset = [0; BLOCK_SIZES];
    for bsize in BLOCK_8X8..BLOCK_SIZES as u8 {
        if WEDGE_BITS[bsize as usize] == 0 {
            continue;
        }
        let w = block_w(bsize);
        let h = block_h(bsize);
        let start = data.len();
        offset[bsize as usize] = start;
        data.resize(start + 2 * WEDGE_TYPES * w * h, 0);
        for (wedge, cb) in WEDGE_CODEBOOK[block_shape(bsize)].iter().enumerate() {
            let dir = &master[cb[0] as usize];
            let xoff = N / 2 - ((cb[1] as usize * w) >> 3);
            let yoff = N / 2 - ((cb[2] as usize * h) >> 3);
            let mut sum = 0;
            for i in 0..w {
                sum += dir[yoff][xoff + i] as usize;
            }
            for i in 1..h {
                sum += dir[yoff + i][xoff] as usize;
            }
            let avg = (sum + (w + h - 1) / 2) / (w + h - 1);
            let flip_sign = (avg < 32) as usize;
            let at = |sign: usize| start + (sign * WEDGE_TYPES + wedge) * w * h;
            let (a, b) = (at(flip_sign), at(1 - flip_sign));
            for i in 0..h {
                for j in 0..w {
                    let m = dir[yoff + i][xoff + j];
                    data[a + i * w + j] = m;
                    data[b + i * w + j] = 64 - m;
                }
            }
        }
    }
    WedgeMasks { data, offset }
}

static WEDGE_MASKS: OnceLock<WedgeMasks> = OnceLock::new();

/// `WedgeMasks[bsize][sign][index]`: the block size's samples, rows as wide
/// as the block; `None` for sizes without wedges.
pub(crate) fn wedge_mask(bsize: u8, sign: u8, index: u8) -> Option<&'static [u8]> {
    if bsize as usize >= BLOCK_SIZES || WEDGE_BITS[bsize as usize] == 0 {
        return None;
    }
    let t = WEDGE_MASKS.get_or_init(initialise_wedge_mask_table);
    let n = block_w(bsize) * block_h(bsize);
    let k = ((sign & 1) as usize) * WEDGE_TYPES + (index as usize % WEDGE_TYPES);
    let s = t.offset[bsize as usize] + k * n;
    Some(&t.data[s..s + n])
}

/// The difference weight mask process (7.11.3.12): `mask` (rows `w` apart)
/// from the two predictions (rows `w` apart).
#[allow(clippy::too_many_arguments)]
pub(crate) fn difference_weight_mask(
    p0: &[i32],
    p1: &[i32],
    w: usize,
    h: usize,
    mask_type: u8,
    bit_depth: u32,
    post_round: u32,
    mask: &mut [u8],
) {
    let shift = bit_depth - 8 + post_round;
    let n = w * h;
    for ((m, &a), &b) in mask[..n].iter_mut().zip(&p0[..n]).zip(&p1[..n]) {
        let diff = round2((a - b).abs(), shift);
        let v = (38 + diff / 16).clamp(0, 64) as u8;
        *m = if mask_type != 0 { 64 - v } else { v };
    }
}

/// The intra mode variant mask process (7.11.3.13): `mask` (rows `w` apart)
/// for an inter-intra mode.
pub(crate) fn intra_variant_mask(interintra_mode: u8, w: usize, h: usize, mask: &mut [u8]) {
    let size_scale = 128 / w.max(h);
    for i in 0..h {
        let row = &mut mask[i * w..(i + 1) * w];
        for (j, m) in row.iter_mut().enumerate() {
            *m = match interintra_mode {
                II_V_PRED => II_WEIGHTS_1D[i * size_scale],
                II_H_PRED => II_WEIGHTS_1D[j * size_scale],
                II_SMOOTH_PRED => II_WEIGHTS_1D[i.min(j) * size_scale],
                _ => 32,
            };
        }
    }
}

/// What the mask blend process reads besides the samples.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BlendSetup {
    pub sub_x: u32,
    pub sub_y: u32,
    /// `interintra`.
    pub interintra: bool,
    /// `wedge_interintra`.
    pub wedge_interintra: bool,
    pub post_round: u32,
    pub bit_depth: u32,
}

/// The mask blend process (7.11.3.14) into the `w` x `h` block at (`x`,
/// `y`) of `dst`. `p0` and `p1` have rows `w` apart; `mask` has rows
/// `mask_stride` apart and is of the luma block unless it is the plane's
/// own inter-intra mask. For inter-intra, `dst` holds the intra prediction
/// and `p1` is not read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mask_blend<P: Pixel>(
    bs: &BlendSetup,
    p0: &[i32],
    p1: &[i32],
    mask: &[u8],
    mask_stride: usize,
    dst: PlaneMut<P>,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) {
    let max = (1i32 << bs.bit_depth) - 1;
    let own = (bs.sub_x == 0 && bs.sub_y == 0) || (bs.interintra && !bs.wedge_interintra);
    let mut mrow = [0i32; 128];
    for r in 0..h {
        let mrow = &mut mrow[..w];
        if own {
            for (m, &v) in mrow.iter_mut().zip(&mask[r * mask_stride..r * mask_stride + w]) {
                *m = v as i32;
            }
        } else if bs.sub_x != 0 && bs.sub_y == 0 {
            let s = &mask[r * mask_stride..r * mask_stride + 2 * w];
            for (c, m) in mrow.iter_mut().enumerate() {
                *m = round2(s[2 * c] as i32 + s[2 * c + 1] as i32, 1);
            }
        } else {
            let s0 = &mask[2 * r * mask_stride..2 * r * mask_stride + 2 * w];
            let s1 = &mask[(2 * r + 1) * mask_stride..(2 * r + 1) * mask_stride + 2 * w];
            for (c, m) in mrow.iter_mut().enumerate() {
                *m = round2(s0[2 * c] as i32 + s0[2 * c + 1] as i32 + s1[2 * c] as i32 + s1[2 * c + 1] as i32, 2);
            }
        }
        // SAFETY: The caller's thread owns the block.
        let out = unsafe { dst.row_mut(x, y + r, w) };
        let a = &p0[r * w..(r + 1) * w];
        if bs.interintra {
            for ((o, &m), &p) in out.iter_mut().zip(mrow.iter()).zip(a) {
                let pred0 = round2(p, bs.post_round).clamp(0, max);
                *o = P::new(round2(m * o.get() + (64 - m) * pred0, 6));
            }
        } else {
            let b = &p1[r * w..(r + 1) * w];
            for (((o, &m), &p), &q) in out.iter_mut().zip(mrow.iter()).zip(a).zip(b) {
                *o = P::new(round2(m * p + (64 - m) * q, 6 + bs.post_round).clamp(0, max));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wedge_masks_are_complementary() {
        for bsize in 0..BLOCK_SIZES as u8 {
            if WEDGE_BITS[bsize as usize] == 0 {
                assert!(wedge_mask(bsize, 0, 0).is_none());
                continue;
            }
            for index in 0..16 {
                let a = wedge_mask(bsize, 0, index).unwrap();
                let b = wedge_mask(bsize, 1, index).unwrap();
                assert_eq!(a.len(), block_w(bsize) * block_h(bsize));
                for (x, y) in a.iter().zip(b) {
                    assert_eq!(*x as u32 + *y as u32, 64);
                }
            }
        }
    }

    #[test]
    fn wedge_mask_shapes() {
        // Square 16x16: index 4 is { HORIZONTAL, 4, 2 }, index 6 { VERTICAL, 2, 4 }.
        let w = 16;
        let horiz = wedge_mask(BLOCK_16X16, 0, 4).unwrap();
        for i in 0..16 {
            let row = &horiz[i * w..(i + 1) * w];
            assert!(row.iter().all(|&v| v == row[0]), "horizontal wedge rows are flat");
        }
        let vert = wedge_mask(BLOCK_16X16, 0, 6).unwrap();
        for j in 0..16 {
            assert!((0..16).all(|i| vert[i * w + j] == vert[j]), "vertical wedge columns are flat");
        }
        // The sign 0 mask of each wedge has an average of at least 32 along
        // its top row and left column.
        for index in 0..16 {
            let m = wedge_mask(BLOCK_32X32, 0, index).unwrap();
            let top: u32 = m[..32].iter().map(|&v| v as u32).sum();
            let left: u32 = (1..32).map(|i| m[i * 32] as u32).sum();
            let sum = top + left;
            assert!((sum + 31) / 63 >= 32, "index {index}");
        }
        // Oblique 63 at the centre of 8x8: a diagonal edge, low on the left.
        let m = wedge_mask(BLOCK_8X8, 0, 1).unwrap();
        let left = m[3 * 8];
        let right = m[3 * 8 + 7];
        assert!(left.abs_diff(right) > 40);
    }

    #[test]
    fn intra_masks() {
        let mut m = vec![0u8; 16 * 16];
        intra_variant_mask(II_V_PRED, 16, 16, &mut m);
        assert_eq!(m[0], 60);
        assert_eq!(m[15 * 16], II_WEIGHTS_1D[15 * 8]);
        intra_variant_mask(II_DC_PRED, 16, 16, &mut m);
        assert!(m.iter().all(|&v| v == 32));
    }

    #[test]
    fn blend_with_full_mask_is_first_input() {
        for bd in [8u32, 10] {
            for (sx, sy) in [(0, 0), (1, 0), (1, 1)] {
                let (w, h) = (8, 8);
                let p0: Vec<i32> = (0..64).map(|i| (i * 37 % 200) << 4).collect();
                let p1: Vec<i32> = (0..64).map(|i| (i * 11 % 250) << 4).collect();
                let mask = vec![64u8; 128 * 128];
                let mut plane = Plane::<u16>::new(16, 16);
                let bs = BlendSetup {
                    sub_x: sx,
                    sub_y: sy,
                    interintra: false,
                    wedge_interintra: false,
                    post_round: 4,
                    bit_depth: bd,
                };
                mask_blend(&bs, &p0, &p1, &mask, 16, plane.view(), 4, 4, w, h);
                for r in 0..h {
                    for c in 0..w {
                        assert_eq!(plane.at(4 + c, 4 + r) as i32, round2(p0[r * w + c], 4));
                    }
                }
            }
        }
    }
}
