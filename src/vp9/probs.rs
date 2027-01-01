//! The frame context: every adaptive probability in one flat array, so a
//! probability is named by its index and counted by it.

use super::tables::*;

pub(crate) const TX8: usize = 0;
pub(crate) const TX16: usize = TX8 + 2;
pub(crate) const TX32: usize = TX16 + 4;
pub(crate) const COEF: usize = TX32 + 6;
pub(crate) const SKIP: usize = COEF + 1728;
pub(crate) const INTER_MODE: usize = SKIP + 3;
pub(crate) const INTERP: usize = INTER_MODE + 21;
pub(crate) const IS_INTER: usize = INTERP + 8;
pub(crate) const COMP_MODE: usize = IS_INTER + 4;
pub(crate) const SINGLE_REF: usize = COMP_MODE + 5;
pub(crate) const COMP_REF: usize = SINGLE_REF + 10;
pub(crate) const Y_MODE: usize = COMP_REF + 5;
pub(crate) const UV_MODE: usize = Y_MODE + 36;
pub(crate) const PARTITION: usize = UV_MODE + 90;
pub(crate) const MV_JOINT: usize = PARTITION + 48;
pub(crate) const MV_SIGN: usize = MV_JOINT + 3;
pub(crate) const MV_CLASS: usize = MV_SIGN + 2;
pub(crate) const MV_CLASS0_BIT: usize = MV_CLASS + 20;
pub(crate) const MV_BITS: usize = MV_CLASS0_BIT + 2;
pub(crate) const MV_CLASS0_FR: usize = MV_BITS + 20;
pub(crate) const MV_FR: usize = MV_CLASS0_FR + 12;
pub(crate) const MV_CLASS0_HP: usize = MV_FR + 6;
pub(crate) const MV_HP: usize = MV_CLASS0_HP + 2;
pub(crate) const LEN: usize = MV_HP + 2;

/// Index of a coefficient probability: transform size, plane type (luma 0),
/// reference (inter 1), band, context and node.
#[inline]
pub(crate) fn coef(tx: usize, uv: usize, inter: usize, band: usize, ctx: usize) -> usize {
    COEF + ((((tx * 2 + uv) * 2 + inter) * 6 + band) * 6 + ctx) * 3
}

/// Start of the transform size probabilities for blocks whose largest
/// transform is `max_tx`, in context `ctx`.
#[inline]
pub(crate) fn tx(max_tx: usize, ctx: usize) -> usize {
    match max_tx {
        1 => TX8 + ctx,
        2 => TX16 + ctx * 2,
        _ => TX32 + ctx * 3,
    }
}

#[derive(Clone)]
pub(crate) struct Probs(pub [u8; LEN]);

impl Default for Probs {
    fn default() -> Self {
        let mut p = [0u8; LEN];
        let mut put = |at: usize, v: &[u8]| p[at..at + v.len()].copy_from_slice(v);
        put(TX8, DEFAULT_TX8_PROBS.as_flattened());
        put(TX16, DEFAULT_TX16_PROBS.as_flattened());
        put(TX32, DEFAULT_TX32_PROBS.as_flattened());
        put(COEF, DEFAULT_COEF_PROBS.as_flattened().as_flattened().as_flattened().as_flattened().as_flattened());
        put(SKIP, &DEFAULT_SKIP_PROBS);
        put(INTER_MODE, DEFAULT_INTER_MODE_PROBS.as_flattened());
        put(INTERP, DEFAULT_INTERP_FILTER_PROBS.as_flattened());
        put(IS_INTER, &DEFAULT_IS_INTER_PROBS);
        put(COMP_MODE, &DEFAULT_COMP_MODE_PROBS);
        put(SINGLE_REF, DEFAULT_SINGLE_REF_PROBS.as_flattened());
        put(COMP_REF, &DEFAULT_COMP_REF_PROBS);
        put(Y_MODE, DEFAULT_Y_MODE_PROBS.as_flattened());
        put(UV_MODE, DEFAULT_UV_MODE_PROBS.as_flattened());
        put(PARTITION, DEFAULT_PARTITION_PROBS.as_flattened());
        put(MV_JOINT, &DEFAULT_MV_JOINT_PROBS);
        put(MV_SIGN, &DEFAULT_MV_SIGN_PROBS);
        put(MV_CLASS, DEFAULT_MV_CLASS_PROBS.as_flattened());
        put(MV_CLASS0_BIT, &DEFAULT_MV_CLASS0_BIT_PROBS);
        put(MV_BITS, DEFAULT_MV_BITS_PROBS.as_flattened());
        put(MV_CLASS0_FR, DEFAULT_MV_CLASS0_FR_PROBS.as_flattened().as_flattened());
        put(MV_FR, DEFAULT_MV_FR_PROBS.as_flattened());
        put(MV_CLASS0_HP, &DEFAULT_MV_CLASS0_HP_PROBS);
        put(MV_HP, &DEFAULT_MV_HP_PROBS);
        Self(p)
    }
}
