//! The compressed header: the transform and reference modes and the
//! probability updates of a frame.

use super::bool::BoolReader;
use crate::vp9::probs::{self, Probs};
use crate::vp9::tables::INV_MAP_TABLE;
use crate::vp9::Header;

pub(super) const TX_MODE_SELECT: u8 = 4;
pub(super) const SINGLE_REFERENCE: u8 = 0;
pub(super) const COMPOUND_REFERENCE: u8 = 1;
pub(super) const REFERENCE_MODE_SELECT: u8 = 2;

/// What the compressed header sets besides probabilities.
#[derive(Clone, Copy, Default)]
pub(super) struct Modes {
    pub tx_mode: u8,
    pub reference_mode: u8,
    pub comp_fixed_ref: i8,
    pub comp_var_ref: [i8; 2],
}

fn inv_recenter_nonneg(v: i32, m: i32) -> i32 {
    if v > 2 * m {
        v
    } else if v & 1 != 0 {
        m - ((v + 1) >> 1)
    } else {
        m + (v >> 1)
    }
}

fn decode_term_subexp(r: &mut BoolReader) -> i32 {
    if !r.bit() {
        return r.literal(4) as i32;
    }
    if !r.bit() {
        return r.literal(4) as i32 + 16;
    }
    if !r.bit() {
        return r.literal(5) as i32 + 32;
    }
    let v = r.literal(7) as i32;
    if v < 65 {
        return v + 64;
    }
    (v << 1) - 1 + r.bit() as i32
}

fn diff_update(r: &mut BoolReader, p: &mut u8) {
    if r.read(252) {
        let delta = decode_term_subexp(r) as usize;
        let v = INV_MAP_TABLE[delta.min(INV_MAP_TABLE.len() - 1)] as i32;
        let m = *p as i32 - 1;
        let out = if (m << 1) <= 255 { 1 + inv_recenter_nonneg(v, m) } else { 255 - inv_recenter_nonneg(v, 254 - m) };
        *p = out.clamp(1, 255) as u8;
    }
}

fn update_mv(r: &mut BoolReader, p: &mut u8) {
    if r.read(252) {
        *p = (r.literal(7) << 1 | 1) as u8;
    }
}

/// Reads the compressed header into `fc`; `None` if it is cut short.
pub(super) fn read(data: &[u8], h: &Header, lossless: bool, fc: &mut Probs) -> Option<Modes> {
    let mut r = BoolReader::new(data)?;
    let p = &mut fc.0;
    let mut m = Modes { tx_mode: if lossless { 0 } else { r.literal(2) as u8 }, ..Modes::default() };
    if m.tx_mode == 3 {
        m.tx_mode += r.bit() as u8;
    }
    if m.tx_mode == TX_MODE_SELECT {
        for i in probs::TX8..probs::COEF {
            diff_update(&mut r, &mut p[i]);
        }
    }
    let max_tx = [0, 1, 2, 3, 3][m.tx_mode as usize];
    for tx in 0..=max_tx {
        if r.bit() {
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..6 {
                        for l in 0..if k == 0 { 3 } else { 6 } {
                            let at = probs::coef(tx, i, j, k, l);
                            for q in &mut p[at..at + 3] {
                                diff_update(&mut r, q);
                            }
                        }
                    }
                }
            }
        }
    }
    for i in probs::SKIP..probs::SKIP + 3 {
        diff_update(&mut r, &mut p[i]);
    }
    if !(h.key || h.intra_only) {
        for i in probs::INTER_MODE..probs::INTER_MODE + 21 {
            diff_update(&mut r, &mut p[i]);
        }
        if h.interp_filter == 4 {
            for i in probs::INTERP..probs::INTERP + 8 {
                diff_update(&mut r, &mut p[i]);
            }
        }
        for i in probs::IS_INTER..probs::IS_INTER + 4 {
            diff_update(&mut r, &mut p[i]);
        }
        let bias = |f: i8| h.sign_bias[(f - 1) as usize];
        if bias(2) != bias(1) || bias(3) != bias(1) {
            m.reference_mode = if !r.bit() {
                SINGLE_REFERENCE
            } else if !r.bit() {
                COMPOUND_REFERENCE
            } else {
                REFERENCE_MODE_SELECT
            };
        }
        (m.comp_fixed_ref, m.comp_var_ref) = if bias(1) == bias(2) {
            (3, [1, 2])
        } else if bias(1) == bias(3) {
            (2, [1, 3])
        } else {
            (1, [2, 3])
        };
        if m.reference_mode == REFERENCE_MODE_SELECT {
            for i in probs::COMP_MODE..probs::COMP_MODE + 5 {
                diff_update(&mut r, &mut p[i]);
            }
        }
        if m.reference_mode != COMPOUND_REFERENCE {
            for i in probs::SINGLE_REF..probs::SINGLE_REF + 10 {
                diff_update(&mut r, &mut p[i]);
            }
        }
        if m.reference_mode != SINGLE_REFERENCE {
            for i in probs::COMP_REF..probs::COMP_REF + 5 {
                diff_update(&mut r, &mut p[i]);
            }
        }
        for i in probs::Y_MODE..probs::Y_MODE + 36 {
            diff_update(&mut r, &mut p[i]);
        }
        for i in probs::PARTITION..probs::PARTITION + 48 {
            diff_update(&mut r, &mut p[i]);
        }
        for i in probs::MV_JOINT..probs::MV_JOINT + 3 {
            update_mv(&mut r, &mut p[i]);
        }
        for i in 0..2 {
            update_mv(&mut r, &mut p[probs::MV_SIGN + i]);
            for j in 0..10 {
                update_mv(&mut r, &mut p[probs::MV_CLASS + i * 10 + j]);
            }
            update_mv(&mut r, &mut p[probs::MV_CLASS0_BIT + i]);
            for j in 0..10 {
                update_mv(&mut r, &mut p[probs::MV_BITS + i * 10 + j]);
            }
        }
        for i in 0..2 {
            for j in 0..6 {
                update_mv(&mut r, &mut p[probs::MV_CLASS0_FR + i * 6 + j]);
            }
            for j in 0..3 {
                update_mv(&mut r, &mut p[probs::MV_FR + i * 3 + j]);
            }
        }
        if h.high_precision_mv {
            for i in 0..2 {
                update_mv(&mut r, &mut p[probs::MV_CLASS0_HP + i]);
                update_mv(&mut r, &mut p[probs::MV_HP + i]);
            }
        }
    }
    (!r.overrun()).then_some(m)
}
