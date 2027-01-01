//! Mode coding trees and the fixed key frame mode probabilities (RFC 6386 sections 8 and 11).
//!
//! A tree is a list of pairs; entry `i` or `i + 1` is taken on a 0 or 1 bit, read with
//! probability `probs[i / 2]`. Positive entries index the next pair, others are leaves `-mode`.

use crate::webp::vp8::predict::*;

pub const KF_YMODE_TREE: [i8; 8] =
    [-(B_PRED as i8), 2, 4, 6, -(DC_PRED as i8), -(V_PRED as i8), -(H_PRED as i8), -(TM_PRED as i8)];
pub const KF_YMODE_PROBS: [u8; 4] = [145, 156, 163, 128];

pub const UV_MODE_TREE: [i8; 6] = [-(DC_PRED as i8), 2, -(V_PRED as i8), 4, -(H_PRED as i8), -(TM_PRED as i8)];
pub const KF_UV_MODE_PROBS: [u8; 3] = [142, 114, 183];

pub const BMODE_TREE: [i8; 18] = [
    -(B_DC_PRED as i8),
    2,
    -(B_TM_PRED as i8),
    4,
    -(B_VE_PRED as i8),
    6,
    8,
    12,
    -(B_HE_PRED as i8),
    10,
    -(B_RD_PRED as i8),
    -(B_VR_PRED as i8),
    -(B_LD_PRED as i8),
    14,
    -(B_VL_PRED as i8),
    16,
    -(B_HD_PRED as i8),
    -(B_HU_PRED as i8),
];

/// The decisions leading to `leaf`: (probability index, bit) pairs and their count.
pub fn tree_path(tree: &[i8], leaf: u8) -> ([(usize, bool); 10], usize) {
    fn walk(tree: &[i8], node: usize, leaf: u8, path: &mut [(usize, bool); 10], depth: usize) -> Option<usize> {
        for bit in 0..2 {
            let next = tree[node + bit];
            path[depth] = (node >> 1, bit == 1);
            if next <= 0 {
                if (-next) as u8 == leaf {
                    return Some(depth + 1);
                }
            } else if let Some(n) = walk(tree, next as usize, leaf, path, depth + 1) {
                return Some(n);
            }
        }
        None
    }
    let mut path = [(0, false); 10];
    let n = walk(tree, 0, leaf, &mut path, 0).expect("leaf in tree");
    (path, n)
}

/// Reads a tree-coded value.
pub fn read_tree(d: &mut crate::webp::vp8::bool_coder::BoolDecoder, tree: &[i8], probs: &[u8]) -> u8 {
    let mut i = 0usize;
    loop {
        let next = tree[i + d.read(probs[i >> 1]) as usize];
        if next <= 0 {
            return (-next) as u8;
        }
        i = next as usize;
    }
}

/// Modes of inter frames: the intra ones above, then the motion vector modes.
pub const NEARESTMV: u8 = 5;
pub const NEARMV: u8 = 6;
pub const ZEROMV: u8 = 7;
pub const NEWMV: u8 = 8;
pub const SPLITMV: u8 = 9;

pub const YMODE_TREE: [i8; 8] =
    [-(DC_PRED as i8), 2, 4, 6, -(V_PRED as i8), -(H_PRED as i8), -(TM_PRED as i8), -(B_PRED as i8)];
pub const YMODE_PROBS: [u8; 4] = [112, 86, 140, 37];
pub const UV_MODE_PROBS: [u8; 3] = [162, 101, 204];
/// Subblock modes of inter frames, without contexts.
pub const BMODE_PROBS: [u8; 9] = [120, 90, 79, 133, 87, 85, 80, 111, 151];

pub const MV_REF_TREE: [i8; 8] = [-(ZEROMV as i8), 2, -(NEARESTMV as i8), 4, -(NEARMV as i8), 6, -(NEWMV as i8), -(SPLITMV as i8)];
/// Probabilities of `MV_REF_TREE` by how often the neighbours use each vector.
pub const MODE_CONTEXTS: [[u8; 4]; 6] =
    [[7, 1, 1, 143], [14, 18, 14, 107], [135, 64, 57, 68], [60, 56, 128, 65], [159, 134, 128, 34], [234, 188, 128, 28]];

/// Split partitionings: 16x8, 8x16, quarters and 4x4.
pub const SPLIT_TREE: [i8; 6] = [-3, 2, -2, 4, 0, -1];
pub const SPLIT_PROBS: [u8; 3] = [110, 111, 150];
/// The partition of each subblock, by partitioning.
pub const SPLITS: [[u8; 16]; 4] = [
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1],
    [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
];
pub const SPLIT_COUNTS: [usize; 4] = [2, 2, 4, 16];

/// A subblock vector: the left one, the above one, zero or a new one.
pub const SUB_LEFT: u8 = 0;
pub const SUB_ABOVE: u8 = 1;
pub const SUB_ZERO: u8 = 2;
pub const SUB_NEW: u8 = 3;
pub const SUB_MV_TREE: [i8; 6] = [-(SUB_LEFT as i8), 2, -(SUB_ABOVE as i8), 4, -(SUB_ZERO as i8), -(SUB_NEW as i8)];
/// By context: normal, left zero, above zero, both the same, both zero.
pub const SUB_MV_PROBS: [[u8; 3]; 5] = [[147, 136, 18], [106, 145, 1], [179, 121, 1], [223, 1, 34], [208, 1, 1]];

/// Short vector magnitudes, 0 to 7.
pub const SMALL_MV_TREE: [i8; 14] = [2, 8, 4, 6, 0, -1, -2, -3, 10, 12, -4, -5, -6, -7];

/// Motion vector probabilities, rows then columns: short or long, sign,
/// the short tree, then the long bits.
pub const MV_PROBS: [[u8; 19]; 2] = [
    [162, 128, 225, 146, 172, 147, 214, 39, 156, 128, 129, 132, 75, 145, 178, 206, 239, 254, 254],
    [164, 128, 204, 170, 119, 235, 140, 230, 228, 128, 130, 130, 74, 148, 180, 203, 236, 254, 254],
];
pub const MV_UPDATE_PROBS: [[u8; 19]; 2] = [
    [237, 246, 253, 253, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 250, 250, 252, 254, 254],
    [231, 243, 245, 253, 254, 254, 254, 254, 254, 254, 254, 254, 254, 254, 251, 251, 254, 254, 254],
];
