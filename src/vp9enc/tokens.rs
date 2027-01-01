//! Coefficient tokens: the token tree, contexts, scans and bit costs.

use std::sync::OnceLock;

use super::bool::{cost, Sink};
use super::probs::{self, Probs};
use super::tables::*;

pub(super) const ZERO_TOKEN: usize = 0;

/// Energy class of each token, the context of the ones after it.
const ENERGY_CLASS: [u8; 11] = [0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 5];
/// First value of each token.
const BASE: [u32; 11] = [0, 1, 2, 3, 4, 5, 7, 11, 19, 35, 67];
const CAT_PROBS: [&[u8]; 6] = [
    &[159],
    &[165, 145],
    &[173, 148, 140],
    &[176, 155, 140, 135],
    &[180, 157, 141, 134, 130],
    &[254, 254, 254, 252, 249, 243, 230, 196, 177, 153, 140, 133, 130, 129],
];
/// The largest coefficient level a token can carry.
pub(super) const MAX_LEVEL: u32 = 67 + (1 << 14) - 1;

/// (node, bit) path of each token through the token tree.
const PATHS: [&[(u8, bool)]; 11] = [
    &[(0, false)],
    &[(0, true), (1, false)],
    &[(0, true), (1, true), (2, false), (3, false)],
    &[(0, true), (1, true), (2, false), (3, true), (4, false)],
    &[(0, true), (1, true), (2, false), (3, true), (4, true)],
    &[(0, true), (1, true), (2, true), (5, false), (6, false)],
    &[(0, true), (1, true), (2, true), (5, false), (6, true)],
    &[(0, true), (1, true), (2, true), (5, true), (7, false), (8, false)],
    &[(0, true), (1, true), (2, true), (5, true), (7, false), (8, true)],
    &[(0, true), (1, true), (2, true), (5, true), (7, true), (9, false)],
    &[(0, true), (1, true), (2, true), (5, true), (7, true), (9, true)],
];

#[inline]
pub(super) fn token(level: u32) -> usize {
    match level {
        0..=4 => level as usize,
        5..=6 => 5,
        7..=10 => 6,
        11..=18 => 7,
        19..=34 => 8,
        35..=66 => 9,
        _ => 10,
    }
}

/// Scan order, band of each scan position, and the two earlier positions
/// whose tokens give each position's context.
pub(super) struct Scan {
    pub order: &'static [u16],
    pub bands: &'static [u8],
    pub neighbours: Vec<[u16; 2]>,
}

/// Scans by transform size and kind (default, column, row).
pub(super) fn scan(tx: usize, tx_type: u8) -> &'static Scan {
    static SCANS: OnceLock<Vec<Scan>> = OnceLock::new();
    let scans = SCANS.get_or_init(|| {
        let orders: [[&'static [u16]; 3]; 4] = [
            [&DEFAULT_SCAN_4X4, &COL_SCAN_4X4, &ROW_SCAN_4X4],
            [&DEFAULT_SCAN_8X8, &COL_SCAN_8X8, &ROW_SCAN_8X8],
            [&DEFAULT_SCAN_16X16, &COL_SCAN_16X16, &ROW_SCAN_16X16],
            [&DEFAULT_SCAN_32X32, &DEFAULT_SCAN_32X32, &DEFAULT_SCAN_32X32],
        ];
        let mut out = Vec::new();
        for (tx, kinds) in orders.iter().enumerate() {
            let n = 4usize << tx;
            for (kind, order) in kinds.iter().enumerate() {
                let kind = if tx == 3 { 0 } else { kind };
                let neighbours = order
                    .iter()
                    .enumerate()
                    .map(|(c, &pos)| {
                        let (pos, i, j) = (pos as usize, pos as usize / n, pos as usize % n);
                        let (above, left) = (pos.wrapping_sub(n) as u16, pos.wrapping_sub(1) as u16);
                        if c == 0 {
                            [0, 0]
                        } else if i > 0 && j > 0 {
                            match kind {
                                1 => [above, above],
                                2 => [left, left],
                                _ => [above, left],
                            }
                        } else if i > 0 {
                            [above, above]
                        } else {
                            [left, left]
                        }
                    })
                    .collect();
                let bands: &'static [u8] = if tx == 0 { &COEFBAND_4X4 } else { &COEFBAND_8X8PLUS[..n * n] };
                out.push(Scan { order, bands, neighbours });
            }
        }
        out
    });
    // DCT_ADST (2) scans by column, ADST_DCT (1) by row.
    let kind = match tx_type {
        2 => 1,
        1 => 2,
        _ => 0,
    };
    &scans[tx * 3 + if tx == 3 { 0 } else { kind }]
}

/// Context of the first coefficient from the above and left flags.
#[inline]
pub(super) fn first_ctx(above: &[u8], left: &[u8]) -> usize {
    above.iter().any(|&v| v != 0) as usize + left.iter().any(|&v| v != 0) as usize
}

/// Codes the tokens of one transform block: `levels` in scan order, `eob`
/// of them. Returns whether anything was coded before the end.
pub(super) fn write(s: &mut impl Sink, p: &Probs, at: usize, scan: &Scan, levels: &[i16], ctx0: usize) -> bool {
    let n2 = scan.order.len();
    let eob = levels.len();
    let mut cache = [0u8; 1024];
    let mut check_eob = true;
    for c in 0..=eob.min(n2 - 1) {
        let ctx = if c == 0 {
            ctx0
        } else {
            let nb = scan.neighbours[c];
            (1 + cache[nb[0] as usize] as usize + cache[nb[1] as usize] as usize) >> 1
        };
        let idx = at + (scan.bands[c] as usize * 6 + ctx) * 3;
        if c == eob {
            s.put_ctx(false, &p.0, idx);
            break;
        }
        if check_eob {
            s.put_ctx(true, &p.0, idx);
        }
        let v = levels[c];
        let level = v.unsigned_abs() as u32;
        let tok = token(level);
        for &(node, bit) in PATHS[tok] {
            match node {
                0 => s.put_ctx(bit, &p.0, idx + 1),
                1 => s.put_ctx(bit, &p.0, idx + 2),
                _ => s.put(bit, PARETO[p.0[idx + 2] as usize - 1][node as usize - 2]),
            }
        }
        if tok >= 5 {
            let probs = CAT_PROBS[tok - 5];
            let extra = level - BASE[tok];
            for (e, &prob) in probs.iter().enumerate() {
                s.put((extra >> (probs.len() - 1 - e)) & 1 != 0, prob);
            }
        }
        if tok != ZERO_TOKEN {
            s.put(v < 0, 128);
        }
        cache[scan.order[c] as usize] = ENERGY_CLASS[tok];
        check_eob = tok != ZERO_TOKEN;
    }
    eob > 0
}

/// Token costs of one frame's probabilities, in 1/512 bit.
pub(super) struct Costs {
    /// More coefficients: no, yes.
    more: Vec<[u16; 2]>,
    /// Each token, without its extra bits and sign.
    tok: Vec<[u16; 11]>,
}

impl Costs {
    pub fn new(p: &Probs) -> Self {
        let mut more = Vec::with_capacity(576);
        let mut tok = Vec::with_capacity(576);
        for i in 0..576 {
            let idx = probs::COEF + i * 3;
            let pr = &p.0[idx..idx + 3];
            more.push([cost(false, pr[0]) as u16, cost(true, pr[0]) as u16]);
            let mut t = [0u16; 11];
            for (k, path) in PATHS.iter().enumerate() {
                let mut c = 0;
                for &(node, bit) in path.iter() {
                    let prob = match node {
                        0 => pr[1],
                        1 => pr[2],
                        _ => PARETO[pr[2].max(1) as usize - 1][node as usize - 2],
                    };
                    c += cost(bit, prob);
                }
                t[k] = c.min(u16::MAX as u32) as u16;
            }
            tok.push(t);
        }
        Self { more, tok }
    }

    /// Cost of the tokens of one block, as `write` would code them.
    pub fn block(&self, tx: usize, uv: usize, inter: usize, scan: &Scan, levels: &[i16], ctx0: usize) -> u32 {
        let base = ((tx * 2 + uv) * 2 + inter) * 36;
        let n2 = scan.order.len();
        let eob = levels.len();
        let mut cache = [0u8; 1024];
        let mut check_eob = true;
        let mut total = 0u32;
        for c in 0..=eob.min(n2 - 1) {
            let ctx = if c == 0 {
                ctx0
            } else {
                let nb = scan.neighbours[c];
                (1 + cache[nb[0] as usize] as usize + cache[nb[1] as usize] as usize) >> 1
            };
            let i = base + scan.bands[c] as usize * 6 + ctx;
            if c == eob {
                total += self.more[i][0] as u32;
                break;
            }
            if check_eob {
                total += self.more[i][1] as u32;
            }
            let level = levels[c].unsigned_abs() as u32;
            let tok = token(level);
            total += self.tok[i][tok] as u32;
            if tok != ZERO_TOKEN {
                total += 512;
                if tok >= 5 {
                    total += extra_cost(tok, level);
                }
            }
            cache[scan.order[c] as usize] = ENERGY_CLASS[tok];
            check_eob = tok != ZERO_TOKEN;
        }
        total
    }
}

fn extra_cost(tok: usize, level: u32) -> u32 {
    let probs = CAT_PROBS[tok - 5];
    let extra = level - BASE[tok];
    probs.iter().enumerate().map(|(e, &p)| cost((extra >> (probs.len() - 1 - e)) & 1 != 0, p)).sum()
}
