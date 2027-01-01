//! The uncompressed and compressed frame headers.

use crate::bit_writer::BitWriter;

use super::bool::{
    best_mv_update, best_update, branch_cost, cost, delta_bits, write_delta, BoolWriter, Sink, UPDATE_PROB,
};
use super::probs::{self, Probs};

/// What the uncompressed header says about a frame.
pub(super) struct Header {
    pub key: bool,
    pub show: bool,
    pub width: u32,
    pub height: u32,
    /// Slots the frame is stored in.
    pub refresh: u8,
    /// Slots of LAST, GOLDEN and ALTREF.
    pub refs: [u8; 3],
    pub qindex: u8,
    pub filter_level: u8,
    pub tile_cols_log2: usize,
    pub sb_cols: usize,
}

/// Bounds of `tile_cols_log2` for `sb_cols` superblock columns.
pub(super) fn tile_log2_bounds(sb_cols: usize) -> (usize, usize) {
    let mut min = 0;
    while (64 << min) < sb_cols {
        min += 1;
    }
    let mut max = 1;
    while (sb_cols >> max) >= 4 {
        max += 1;
    }
    (min, max - 1)
}

pub(super) fn uncompressed(h: &Header, compressed_len: usize) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.put(2, 2); // frame marker
    w.put(0, 2); // profile 0
    w.bit(false); // show_existing_frame
    w.bit(!h.key); // frame_type
    w.bit(h.show); // show_frame
    w.bit(false); // error_resilient_mode
    if h.key {
        w.put(0x49_83_42, 24);
        w.put(2, 3); // BT.709
        w.bit(false); // studio range
        w.put(h.width - 1, 16);
        w.put(h.height - 1, 16);
        w.bit(false); // render size as the frame's
    } else {
        if !h.show {
            w.bit(false); // intra_only
        }
        w.put(0, 2); // reset_frame_context
        w.put(h.refresh as u32, 8);
        for &slot in &h.refs {
            w.put(slot as u32, 3);
            w.bit(false); // sign bias
        }
        w.bit(true); // size from LAST
        w.bit(false); // render size as the frame's
        w.bit(false); // allow_high_precision_mv
        w.bit(false); // is_filter_switchable
        w.put(1, 2); // EIGHTTAP
    }
    w.bit(true); // refresh_frame_context
    w.bit(true); // frame_parallel_decoding_mode
    w.put(0, 2); // frame_context_idx
    w.put(h.filter_level as u32, 6);
    w.put(0, 3); // sharpness
    w.bit(false); // loop_filter_delta_enabled
    w.put(h.qindex as u32, 8);
    w.bit(false); // delta_q_y_dc
    w.bit(false); // delta_q_uv_dc
    w.bit(false); // delta_q_uv_ac
    w.bit(false); // segmentation_enabled
    let (min, max) = tile_log2_bounds(h.sb_cols);
    for _ in min..h.tile_cols_log2 {
        w.bit(true);
    }
    if h.tile_cols_log2 < max {
        w.bit(false);
    }
    w.bit(false); // tile_rows_log2
    w.put(compressed_len as u32, 16);
    w.finish()
}

/// Writes the compressed header: probability updates that pay for
/// themselves given `counts`. Returns it and the probabilities after it.
pub(super) fn compressed(key: bool, lossless: bool, counts: &[[u32; 2]], old: &Probs) -> (Vec<u8>, Probs) {
    let mut w = BoolWriter::new();
    let mut new = old.clone();
    if !lossless {
        // TX_MODE_SELECT.
        w.literal(3, 2);
        w.literal(1, 1);
    }
    let mut diff = |w: &mut BoolWriter, range: std::ops::Range<usize>| {
        for i in range {
            match best_update(counts[i], new.0[i]) {
                Some(p) => {
                    w.put(true, UPDATE_PROB);
                    write_delta(w, new.0[i], p);
                    new.0[i] = p;
                }
                None => w.put(false, UPDATE_PROB),
            }
        }
    };
    if !lossless {
        diff(&mut w, probs::TX8..probs::COEF);
    }
    for tx in 0..if lossless { 1 } else { 4 } {
        let mut saving = 0i64;
        let mut ids = Vec::with_capacity(432);
        for plane in 0..2 {
            for inter in 0..2 {
                for band in 0..6 {
                    for ctx in 0..if band == 0 { 3 } else { 6 } {
                        let at = probs::coef(tx, plane, inter, band, ctx);
                        for i in at..at + 3 {
                            ids.push(i);
                            let old_cost = branch_cost(counts[i], old.0[i]) as i64;
                            saving -= cost(false, UPDATE_PROB) as i64;
                            if let Some(p) = best_update(counts[i], old.0[i]) {
                                let with = branch_cost(counts[i], p) as i64
                                    + delta_bits(old.0[i], p) as i64 * 512
                                    + cost(true, UPDATE_PROB) as i64
                                    - cost(false, UPDATE_PROB) as i64;
                                saving += (old_cost - with).max(0);
                            }
                        }
                    }
                }
            }
        }
        if saving > 512 {
            w.literal(1, 1);
            for i in ids {
                diff(&mut w, i..i + 1);
            }
        } else {
            w.literal(0, 1);
        }
    }
    diff(&mut w, probs::SKIP..probs::SKIP + 3);
    if !key {
        diff(&mut w, probs::INTER_MODE..probs::INTER_MODE + 21);
        diff(&mut w, probs::IS_INTER..probs::IS_INTER + 4);
        diff(&mut w, probs::SINGLE_REF..probs::SINGLE_REF + 10);
        diff(&mut w, probs::Y_MODE..probs::Y_MODE + 36);
        diff(&mut w, probs::PARTITION..probs::PARTITION + 48);
        let mut mv = |w: &mut BoolWriter, range: std::ops::Range<usize>| {
            for i in range {
                match best_mv_update(counts[i], new.0[i]) {
                    Some(p) => {
                        w.put(true, UPDATE_PROB);
                        w.literal(p as u32 >> 1, 7);
                        new.0[i] = p;
                    }
                    None => w.put(false, UPDATE_PROB),
                }
            }
        };
        mv(&mut w, probs::MV_JOINT..probs::MV_JOINT + 3);
        for comp in 0..2 {
            mv(&mut w, probs::MV_SIGN + comp..probs::MV_SIGN + comp + 1);
            mv(&mut w, probs::MV_CLASS + comp * 10..probs::MV_CLASS + comp * 10 + 10);
            mv(&mut w, probs::MV_CLASS0_BIT + comp..probs::MV_CLASS0_BIT + comp + 1);
            mv(&mut w, probs::MV_BITS + comp * 10..probs::MV_BITS + comp * 10 + 10);
        }
        for comp in 0..2 {
            mv(&mut w, probs::MV_CLASS0_FR + comp * 6..probs::MV_CLASS0_FR + comp * 6 + 6);
            mv(&mut w, probs::MV_FR + comp * 3..probs::MV_FR + comp * 3 + 3);
        }
    }
    (w.finish(), new)
}
