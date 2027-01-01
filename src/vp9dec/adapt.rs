//! Backward adaptation: probabilities moved toward what the frame decoded.
//! Counts are kept per node of each tree, as zeros and ones of the bool
//! read with each probability, which sums the same as counting values.

use std::ops::Range;

use crate::vp9::probs::{self, Probs};

pub(super) type Counts = Vec<[u32; 2]>;

pub(super) fn counts() -> Counts {
    vec![[0; 2]; probs::LEN]
}

fn merge(pre: u8, ct: [u32; 2], sat: u32, factor: u32) -> u8 {
    let den = ct[0] + ct[1];
    if den == 0 {
        return pre;
    }
    let prob = ((ct[0] as u64 * 256 + (den >> 1) as u64) / den as u64).clamp(1, 255) as u32;
    let f = factor * den.min(sat) / sat;
    ((pre as u32 * (256 - f) + prob * f + 128) >> 8) as u8
}

/// What else decides which probabilities adapt.
pub(super) struct Frame {
    pub intra: bool,
    pub last_key: bool,
    pub switchable: bool,
    pub tx_select: bool,
    pub allow_hp: bool,
}

/// Adapts `fc` from `pre`, the probabilities the frame started from.
pub(super) fn adapt(fc: &mut Probs, pre: &Probs, counts: &Counts, f: &Frame) {
    let mut run = |range: Range<usize>, sat: u32, factor: u32| {
        for i in range {
            fc.0[i] = merge(pre.0[i], counts[i], sat, factor);
        }
    };
    let factor = if !f.intra && f.last_key { 128 } else { 112 };
    run(probs::COEF..probs::SKIP, 24, factor);
    if f.intra {
        return;
    }
    run(probs::SKIP..probs::INTERP, 20, 128);
    run(probs::IS_INTER..probs::MV_CLASS0_HP, 20, 128);
    if f.switchable {
        run(probs::INTERP..probs::IS_INTER, 20, 128);
    }
    if f.tx_select {
        run(probs::TX8..probs::COEF, 20, 128);
    }
    if f.allow_hp {
        run(probs::MV_CLASS0_HP..probs::LEN, 20, 128);
    }
}
