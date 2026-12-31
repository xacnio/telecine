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
