//! Lookups of the decoding process that the encoder doesn't share.

use std::sync::OnceLock;

use crate::vp9::tables::*;

pub(super) const BLOCK_8X8: u8 = 3;
pub(super) const BLOCK_16X16: u8 = 6;
pub(super) const BLOCK_64X64: u8 = 12;
pub(super) const BLOCK_INVALID: u8 = 13;

pub(super) const B_WIDTH_LOG2: [u8; 13] = [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4];
pub(super) const B_HEIGHT_LOG2: [u8; 13] = [0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4];
pub(super) const NUM_4X4_WIDE: [u8; 13] = [1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8, 16, 16];
pub(super) const NUM_4X4_HIGH: [u8; 13] = [1, 2, 1, 2, 4, 2, 4, 8, 4, 8, 16, 8, 16];
pub(super) const MI_WIDTH_LOG2: [u8; 13] = [0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3];
pub(super) const NUM_8X8_WIDE: [u8; 13] = [1, 1, 1, 1, 1, 2, 2, 2, 4, 4, 4, 8, 8];
pub(super) const NUM_8X8_HIGH: [u8; 13] = [1, 1, 1, 1, 2, 1, 2, 4, 2, 4, 8, 4, 8];
pub(super) const SIZE_GROUP: [u8; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3];
pub(super) const MAX_TX_SIZE: [u8; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3];
pub(super) const TX_MODE_TO_BIGGEST: [u8; 5] = [0, 1, 2, 3, 3];

/// The block size a partition gives, by partition and size.
pub(super) const SUBSIZE: [[u8; 13]; 4] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    [13, 13, 13, 2, 13, 13, 5, 13, 13, 8, 13, 13, 11],
    [13, 13, 13, 1, 13, 13, 4, 13, 13, 7, 13, 13, 10],
    [13, 13, 13, 0, 13, 13, 3, 13, 13, 6, 13, 13, 9],
];

/// A block's size in a plane subsampled by x and y.
pub(super) const SS_SIZE: [[[u8; 2]; 2]; 13] = [
    [[0, 13], [13, 13]],
    [[1, 0], [13, 13]],
    [[2, 13], [0, 13]],
    [[3, 2], [1, 0]],
    [[4, 3], [13, 1]],
    [[5, 13], [3, 2]],
    [[6, 5], [4, 3]],
    [[7, 6], [13, 4]],
    [[8, 13], [6, 5]],
    [[9, 8], [7, 6]],
    [[10, 9], [13, 7]],
    [[11, 13], [9, 8]],
    [[12, 11], [10, 9]],
];

pub(super) const MODE_2_COUNTER: [u8; 14] = [9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 3, 1];
pub(super) const COUNTER_TO_CONTEXT: [u8; 19] = [2, 3, 4, 1, 3, 9, 0, 9, 9, 5, 5, 9, 5, 9, 9, 9, 9, 9, 6];
pub(super) const IDX_N_COLUMN_TO_SUBBLOCK: [[usize; 2]; 4] = [[1, 2], [1, 3], [3, 2], [3, 3]];

/// The transform type of each intra mode, for luma up to 16x16.
pub(super) const MODE_2_TXFM: [u8; 10] = [0, 1, 2, 0, 3, 1, 2, 2, 1, 3];

pub(super) const ENERGY_CLASS: [u8; 11] = [0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 5];

/// Extra bits of the token categories: their probabilities, most
/// significant first, and the smallest value.
pub(super) const CAT_PROBS: [&[u8]; 6] = [
    &[159],
    &[165, 145],
    &[173, 148, 140],
    &[176, 155, 140, 135],
    &[180, 157, 141, 134, 130],
    &[254, 254, 254, 252, 249, 243, 230, 196, 177, 153, 140, 133, 130, 129],
];
pub(super) const CAT_BASE: [i32; 6] = [5, 7, 11, 19, 35, 67];

/// A scan order and, for each position after the first, the two positions
/// whose tokens give its context.
pub(super) struct Scan {
    pub order: &'static [u16],
    pub neighbours: Vec<[u16; 2]>,
}

fn scan(order: &'static [u16], n: usize, kind: u8) -> Scan {
    let neighbours = order
        .iter()
        .map(|&pos| {
            let (i, j) = (pos as usize / n, pos as usize % n);
            let above = (i.max(1) - 1) * n + j;
            let left = i * n + j.max(1) - 1;
            let pair = if i > 0 && j > 0 {
                match kind {
                    1 => [left, left],
                    2 => [above, above],
                    _ => [above, left],
                }
            } else if i > 0 {
                [above, above]
            } else {
                [left, left]
            };
            pair.map(|p| p as u16)
        })
        .collect();
    Scan { order, neighbours }
}

/// The scan of a transform size and type: default, then row (ADST on the
/// columns), then column (ADST on the rows).
pub(super) fn scans(tx: usize, tx_type: u8) -> &'static Scan {
    static SCANS: OnceLock<Vec<Scan>> = OnceLock::new();
    let all = SCANS.get_or_init(|| {
        vec![
            scan(&DEFAULT_SCAN_4X4, 4, 0),
            scan(&ROW_SCAN_4X4, 4, 1),
            scan(&COL_SCAN_4X4, 4, 2),
            scan(&DEFAULT_SCAN_8X8, 8, 0),
            scan(&ROW_SCAN_8X8, 8, 1),
            scan(&COL_SCAN_8X8, 8, 2),
            scan(&DEFAULT_SCAN_16X16, 16, 0),
            scan(&ROW_SCAN_16X16, 16, 1),
            scan(&COL_SCAN_16X16, 16, 2),
            scan(&DEFAULT_SCAN_32X32, 32, 0),
        ]
    });
    let kind = match tx_type {
        1 => 1,
        2 => 2,
        _ => 0,
    };
    &all[if tx == 3 { 9 } else { tx * 3 + kind }]
}
