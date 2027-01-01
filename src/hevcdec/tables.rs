//! Tables of ITU-T H.265: context initialisation, scans, transforms,
//! intra angles, interpolation filters and the deblocking thresholds.

/// Context indices of each syntax element in one array.
pub(crate) const SAO_MERGE: usize = 0;
pub(crate) const SAO_TYPE: usize = 1;
pub(crate) const SPLIT_CU: usize = 2;
pub(crate) const BYPASS: usize = 5;
pub(crate) const CU_SKIP: usize = 6;
pub(crate) const PRED_MODE: usize = 9;
pub(crate) const PART_MODE: usize = 10;
pub(crate) const PREV_INTRA: usize = 14;
pub(crate) const INTRA_CHROMA: usize = 15;
pub(crate) const RQT_ROOT: usize = 16;
pub(crate) const MERGE_FLAG: usize = 17;
pub(crate) const MERGE_IDX: usize = 18;
pub(crate) const INTER_PRED: usize = 19;
pub(crate) const REF_IDX: usize = 24;
pub(crate) const MVP_FLAG: usize = 26;
pub(crate) const SPLIT_TRANSFORM: usize = 27;
pub(crate) const CBF_LUMA: usize = 30;
pub(crate) const CBF_CHROMA: usize = 32;
pub(crate) const MVD_GT0: usize = 36;
pub(crate) const MVD_GT1: usize = 37;
pub(crate) const QP_DELTA: usize = 38;
pub(crate) const TRANSFORM_SKIP: usize = 40;
pub(crate) const LAST_X: usize = 42;
pub(crate) const LAST_Y: usize = 60;
pub(crate) const CODED_SUB_BLOCK: usize = 78;
pub(crate) const SIG: usize = 82;
pub(crate) const GT1: usize = 124;
pub(crate) const GT2: usize = 148;
/// sig_coeff_flag of transform skip and bypass blocks with
/// transform_skip_context_enabled_flag: luma, chroma.
pub(crate) const SIG_SKIP: usize = 154;
pub(crate) const CHROMA_QP_OFFSET: usize = 156;
pub(crate) const CHROMA_QP_OFFSET_IDX: usize = 157;
pub(crate) const RES_SCALE: usize = 158;
pub(crate) const RES_SCALE_SIGN: usize = 166;
pub(crate) const RDPCM: usize = 168;
pub(crate) const RDPCM_DIR: usize = 170;
/// cbf_cb and cbf_cr at transform depth 4, in 4:4:4.
pub(crate) const CBF_CHROMA_4: usize = 172;
/// Screen content coding: palette_mode_flag, tu_residual_act_flag,
/// palette_run_prefix, copy_above_palette_indices_flag (with
/// copy_above_indices_for_final_run_flag) and palette_transpose_flag.
pub(crate) const PALETTE_MODE: usize = 173;
pub(crate) const RESIDUAL_ACT: usize = 174;
pub(crate) const PALETTE_RUN: usize = 175;
pub(crate) const COPY_ABOVE: usize = 183;
pub(crate) const PALETTE_TRANSPOSE: usize = 184;
/// StatCoeff of persistent_rice_adaptation_enabled_flag, kept with the
/// contexts as they are stored and synchronised the same way.
pub(crate) const STAT_COEFF: usize = 185;
pub(crate) const CONTEXTS: usize = 189;

const LAST_0: [u8; 18] = [110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63];
const LAST_1: [u8; 18] = [125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108];
const LAST_2: [u8; 18] = [125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93];

const SIG_0: [u8; 42] = [
    111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107, 125, 141, 179, 153, 125, 107, 125, 141, 179, 153,
    125, 140, 139, 182, 182, 152, 136, 152, 136, 153, 136, 139, 111, 136, 139, 111,
];
const SIG_1: [u8; 42] = [
    155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153,
    154, 170, 153, 123, 123, 107, 121, 107, 121, 167, 151, 183, 140, 151, 183, 140,
];
const SIG_2: [u8; 42] = [
    170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153,
    154, 170, 153, 138, 138, 122, 121, 122, 121, 167, 151, 183, 140, 151, 183, 140,
];

const GT1_0: [u8; 24] = [140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, 139, 107, 122, 152, 140, 179, 166, 182, 140, 227, 122, 197];
const GT1_1: [u8; 24] = [154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 137, 169, 194, 166, 167, 154, 167, 137, 182];
const GT1_2: [u8; 24] = [154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 122, 169, 208, 166, 167, 154, 152, 167, 182];

/// initValue of every context for initType 0, 1 and 2 (Tables 9-5 to 9-37);
/// elements an initType never codes hold 154.
pub(crate) const INIT: [[u8; CONTEXTS]; 3] = {
    let mut t = [[154u8; CONTEXTS]; 3];
    let head: [[u8; 42]; 3] = [
        [
            153, 200, 139, 141, 157, 154, 154, 154, 154, 154, 184, 154, 154, 154, 184, 63, 154, 154, 154, 154, 154, 154, 154, 154, 154,
            154, 154, 153, 138, 138, 111, 141, 94, 138, 182, 154, 154, 154, 154, 154, 139, 139,
        ],
        [
            153, 185, 107, 139, 126, 154, 197, 185, 201, 149, 154, 139, 154, 154, 154, 152, 79, 110, 122, 95, 79, 63, 31, 31, 153, 153,
            168, 124, 138, 94, 153, 111, 149, 107, 167, 154, 140, 198, 154, 154, 139, 139,
        ],
        [
            153, 160, 107, 139, 126, 154, 197, 185, 201, 134, 154, 139, 154, 154, 183, 152, 79, 154, 137, 95, 79, 63, 31, 31, 153, 153,
            168, 224, 167, 122, 153, 111, 149, 92, 167, 154, 169, 198, 154, 154, 139, 139,
        ],
    ];
    let csbf = [[91u8, 171, 134, 141], [121, 140, 61, 154], [121, 140, 61, 154]];
    let gt2 = [[138u8, 153, 136, 167, 152, 152], [107, 167, 91, 122, 107, 167], [107, 167, 91, 107, 107, 167]];
    let last = [LAST_0, LAST_1, LAST_2];
    let sig = [SIG_0, SIG_1, SIG_2];
    let gt1 = [GT1_0, GT1_1, GT1_2];
    let mut k = 0;
    while k < 3 {
        let mut i = 0;
        while i < 42 {
            t[k][i] = head[k][i];
            t[k][SIG + i] = sig[k][i];
            i += 1;
        }
        i = 0;
        while i < 18 {
            t[k][LAST_X + i] = last[k][i];
            t[k][LAST_Y + i] = last[k][i];
            i += 1;
        }
        i = 0;
        while i < 24 {
            t[k][GT1 + i] = gt1[k][i];
            i += 1;
        }
        i = 0;
        while i < 6 {
            t[k][GT2 + i] = gt2[k][i];
            i += 1;
        }
        i = 0;
        while i < 4 {
            t[k][CODED_SUB_BLOCK + i] = csbf[k][i];
            i += 1;
        }
        t[k][SIG_SKIP] = if k == 0 { 141 } else { 140 };
        t[k][SIG_SKIP + 1] = if k == 0 { 111 } else { 140 };
        i = 0;
        while i < 4 {
            t[k][RDPCM + i] = 139;
            i += 1;
        }
        k += 1;
    }
    t
};

/// `rangeTabLps` by pStateIdx and qRangeIdx.
pub(crate) const RANGE_LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205], [116, 142, 169, 195], [111, 135, 160, 185],
    [105, 128, 152, 175], [100, 122, 144, 166], [95, 116, 137, 158], [90, 110, 130, 150], [85, 104, 123, 142], [81, 99, 117, 135],
    [77, 94, 111, 128], [73, 89, 105, 122], [69, 85, 100, 116], [66, 80, 95, 110], [62, 76, 90, 104], [59, 72, 86, 99],
    [56, 69, 81, 94], [53, 65, 77, 89], [51, 62, 73, 85], [48, 59, 69, 80], [46, 56, 66, 76], [43, 53, 63, 72],
    [41, 50, 59, 69], [39, 48, 56, 65], [37, 45, 54, 62], [35, 43, 51, 59], [33, 41, 48, 56], [32, 39, 46, 53],
    [30, 37, 43, 50], [29, 35, 41, 48], [27, 33, 39, 45], [26, 31, 37, 43], [24, 30, 35, 41], [23, 28, 33, 39],
    [22, 27, 32, 37], [21, 26, 30, 35], [20, 24, 29, 33], [19, 23, 27, 31], [18, 22, 26, 30], [17, 21, 25, 28],
    [16, 20, 23, 27], [15, 19, 22, 25], [14, 18, 21, 24], [14, 17, 20, 23], [13, 16, 19, 22], [12, 15, 18, 21],
    [12, 14, 17, 20], [11, 14, 16, 19], [11, 13, 15, 18], [10, 12, 15, 17], [10, 12, 14, 16], [9, 11, 13, 15],
    [9, 11, 12, 14], [8, 10, 12, 14], [8, 9, 11, 13], [7, 9, 11, 12], [7, 9, 10, 12], [7, 8, 10, 11],
    [6, 8, 9, 11], [6, 7, 9, 10], [6, 7, 8, 9], [2, 2, 2, 2],
];

/// `transIdxLps`; after an MPS the state goes up by one, to 62 at most.
pub(crate) const TRANS_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24, 24, 25, 26, 26,
    27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// Up-right diagonal scan of a `size` x `size` block (6.5.3), as (x, y).
const fn diagonal<const N: usize>(size: usize) -> [(u8, u8); N] {
    let mut out = [(0u8, 0u8); N];
    let (mut i, mut x, mut y) = (0usize, 0isize, 0isize);
    while i < N {
        while y >= 0 {
            if (x as usize) < size && (y as usize) < size {
                out[i] = (x as u8, y as u8);
                i += 1;
            }
            y -= 1;
            x += 1;
        }
        y = x;
        x = 0;
    }
    out
}

const fn horizontal<const N: usize>(size: usize) -> [(u8, u8); N] {
    let mut out = [(0u8, 0u8); N];
    let mut i = 0;
    while i < N {
        out[i] = ((i % size) as u8, (i / size) as u8);
        i += 1;
    }
    out
}

const fn vertical<const N: usize>(size: usize) -> [(u8, u8); N] {
    let mut out = [(0u8, 0u8); N];
    let mut i = 0;
    while i < N {
        out[i] = ((i / size) as u8, (i % size) as u8);
        i += 1;
    }
    out
}

/// Positions in a 4x4 sub-block by scanIdx: diagonal, horizontal, vertical.
pub(crate) const SCAN4: [[(u8, u8); 16]; 3] = [diagonal(4), horizontal(4), vertical(4)];
/// Sub-blocks of an 8x8 block by scanIdx.
pub(crate) const SCAN2: [[(u8, u8); 4]; 3] = [diagonal(2), horizontal(2), vertical(2)];
/// Sub-blocks of 16x16 and 32x32 blocks, always diagonal.
pub(crate) const SCAN_SUB4: [(u8, u8); 16] = diagonal(4);
pub(crate) const SCAN_SUB8: [(u8, u8); 64] = diagonal(8);
/// Diagonal scan of a whole 8x8 block, for scaling lists.
pub(crate) const DIAG8: [(u8, u8); 64] = diagonal(8);

/// `ctxIdxMap` of sig_coeff_flag in 4x4 blocks.
pub(crate) const SIG_4X4: [u8; 16] = [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8];

/// `intraPredAngle` by mode 2 to 34.
pub(crate) const INTRA_ANGLE: [i32; 35] = [
    0, 0, 32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21,
    26, 32,
];
/// `invAngle` by mode 11 to 25.
pub(crate) const INV_ANGLE: [i32; 15] = [-4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482, -630, -910, -1638, -4096];

/// Luma interpolation filters by fractional position.
pub(crate) const LUMA_FILTER: [[i32; 8]; 4] =
    [[0, 0, 0, 64, 0, 0, 0, 0], [-1, 4, -10, 58, 17, -5, 1, 0], [-1, 4, -11, 40, 40, -11, 4, -1], [0, 1, -5, 17, 58, -10, 4, -1]];
/// Chroma interpolation filters by eighth position.
pub(crate) const CHROMA_FILTER: [[i32; 4]; 8] = [
    [0, 64, 0, 0],
    [-2, 58, 10, -2],
    [-4, 54, 16, -2],
    [-6, 46, 28, -4],
    [-4, 36, 36, -4],
    [-4, 28, 46, -6],
    [-2, 16, 54, -4],
    [-2, 10, 58, -2],
];

/// Magnitudes of the transform's entries by angle in 64ths of pi.
const DCT_MAGNITUDE: [i32; 33] = [
    64, 90, 90, 90, 89, 88, 87, 85, 83, 82, 80, 78, 75, 73, 70, 67, 64, 61, 57, 54, 50, 46, 43, 38, 36, 31, 25, 22, 18, 13, 9, 4, 0,
];

/// The 32-point transform matrix, rows by frequency (8.6.4.2); smaller
/// transforms take every (32 / N)th row.
pub(crate) const DCT: [[i8; 32]; 32] = {
    let mut m = [[0i8; 32]; 32];
    let mut k = 0;
    while k < 32 {
        let mut n = 0;
        while n < 32 {
            m[k][n] = if k == 0 {
                64
            } else {
                let mut a = ((2 * n + 1) * k) % 128;
                if a > 64 {
                    a = 128 - a;
                }
                if a > 32 { -DCT_MAGNITUDE[64 - a] as i8 } else { DCT_MAGNITUDE[a] as i8 }
            };
            n += 1;
        }
        k += 1;
    }
    m
};

/// The 4x4 sine transform for intra luma.
pub(crate) const DST: [[i32; 4]; 4] = [[29, 55, 74, 84], [74, 74, 0, -74], [84, -29, -74, 55], [55, -84, 74, -29]];

/// IntraPredModeC in 4:2:2 by the mode derived as in 4:2:0 (Table 8-3).
pub(crate) const MODE_422: [u8; 35] = [
    0, 1, 2, 2, 2, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18, 19, 20, 21, 22, 23, 23, 24, 24, 25, 25, 26, 27, 27, 28, 28,
    29, 29, 30, 31,
];

/// `levelScale`.
pub(crate) const LEVEL_SCALE: [i32; 6] = [40, 45, 51, 57, 64, 72];

/// QpC by qPi for 4:2:0 (Table 8-10).
pub(crate) fn chroma_qp(qpi: i32) -> i32 {
    const T: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];
    match qpi {
        ..30 => qpi,
        30..=43 => T[(qpi - 30) as usize],
        _ => qpi - 6,
    }
}

/// β′ by Q.
pub(crate) const BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36,
    38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
];
/// tC′ by Q.
pub(crate) const TC: [u8; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8,
    9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_the_transform_rows_of_the_standard() {
        assert_eq!(DCT[1][..16], [90, 90, 88, 85, 82, 78, 73, 67, 61, 54, 46, 38, 31, 22, 13, 4]);
        assert_eq!(DCT[2][..16], [90, 87, 80, 70, 57, 43, 25, 9, -9, -25, -43, -57, -70, -80, -87, -90]);
        assert_eq!(DCT[8][..4], [83, 36, -36, -83]);
        assert_eq!(DCT[4][..8], [89, 75, 50, 18, -18, -50, -75, -89]);
        assert_eq!(DCT[31][..4], [4, -13, 22, -31]);
    }

    #[test]
    fn scans_diagonally() {
        assert_eq!(SCAN4[0][..6], [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0)]);
        assert_eq!(SCAN4[0][15], (3, 3));
        assert_eq!(SCAN2[1], [(0, 0), (1, 0), (0, 1), (1, 1)]);
    }
}
