//! Constant tables from ISO/IEC 11172-3 and 13818-3, and the derived float
//! tables built once at first use.

use std::f64::consts::PI;
use std::sync::OnceLock;

use super::huffman::HuffmanTables;

/// Sample rates by index: MPEG-1 (0..3), MPEG-2 (3..6), MPEG-2.5 (6..9).
pub(crate) const SAMPLE_RATES: [u32; 9] = [44100, 48000, 32000, 22050, 24000, 16000, 11025, 12000, 8000];

/// Bit rates in kbit/s, by [low sampling frequency][layer - 1][index].
pub(crate) const BITRATES: [[[u16; 15]; 3]; 2] = [
    [
        [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448],
        [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
        [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
    ],
    [
        [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    ],
];

/// Layer III long block scale factor band boundaries, by sample rate index.
pub(crate) const SFB_LONG: [[u16; 23]; 9] = [
    [0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 52, 62, 74, 90, 110, 134, 162, 196, 238, 288, 342, 418, 576],
    [0, 4, 8, 12, 16, 20, 24, 30, 36, 42, 50, 60, 72, 88, 106, 128, 156, 190, 230, 276, 330, 384, 576],
    [0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 54, 66, 82, 102, 126, 156, 194, 240, 296, 364, 448, 550, 576],
    [0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464, 522, 576],
    [0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 114, 136, 162, 194, 232, 278, 332, 394, 464, 540, 576],
    [0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464, 522, 576],
    [0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464, 522, 576],
    [0, 6, 12, 18, 24, 30, 36, 44, 54, 66, 80, 96, 116, 140, 168, 200, 238, 284, 336, 396, 464, 522, 576],
    [0, 12, 24, 36, 48, 60, 72, 88, 108, 132, 160, 192, 232, 280, 336, 400, 476, 566, 568, 570, 572, 574, 576],
];

/// Layer III short block scale factor band boundaries (per window).
pub(crate) const SFB_SHORT: [[u16; 14]; 9] = [
    [0, 4, 8, 12, 16, 22, 30, 40, 52, 66, 84, 106, 136, 192],
    [0, 4, 8, 12, 16, 22, 28, 38, 50, 64, 80, 100, 126, 192],
    [0, 4, 8, 12, 16, 22, 30, 42, 58, 78, 104, 138, 180, 192],
    [0, 4, 8, 12, 18, 24, 32, 42, 56, 74, 100, 132, 174, 192],
    [0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 136, 180, 192],
    [0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 134, 174, 192],
    [0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 134, 174, 192],
    [0, 4, 8, 12, 18, 26, 36, 48, 62, 80, 104, 134, 174, 192],
    [0, 8, 16, 24, 36, 52, 72, 96, 124, 160, 162, 164, 166, 192],
];

/// Layer III pre-emphasis added to long block scale factors when preflag is set.
pub(crate) const PRETAB: [u8; 22] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 2, 0];

/// MPEG-1 Layer III scale factor lengths (slen1, slen2) by scalefac_compress.
pub(crate) const SLEN: [[u8; 16]; 2] = [
    [0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
    [0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3],
];

/// MPEG-2 Layer III number of scale factors per slen group, by
/// [partition table][long, short, mixed]. Short and mixed counts are in
/// (band, window) pairs; mixed counts start with the long bands.
pub(crate) const NR_OF_SFB: [[[u8; 4]; 3]; 6] = [
    [[6, 5, 5, 5], [9, 9, 9, 9], [6, 9, 9, 9]],
    [[6, 5, 7, 3], [9, 9, 12, 6], [6, 9, 12, 6]],
    [[11, 10, 0, 0], [18, 18, 0, 0], [15, 18, 0, 0]],
    [[7, 7, 7, 0], [12, 12, 12, 0], [6, 15, 12, 0]],
    [[6, 6, 6, 3], [12, 9, 9, 6], [6, 12, 9, 6]],
    [[8, 8, 5, 0], [15, 12, 9, 0], [6, 18, 9, 0]],
];

/// First half of the synthesis window D[0..=256], in units of 2^-16.
/// D[512 - i] is -D[i], except at multiples of 64 where it equals D[i].
const SYNTH_WINDOW_HALF: [i32; 257] = [
    0, -1, -1, -1, -1, -1, -1, -2, -2, -2, -2, -3, -3, -4, -4, -5, //
    -5, -6, -7, -7, -8, -9, -10, -11, -13, -14, -16, -17, -19, -21, -24, -26, //
    -29, -31, -35, -38, -41, -45, -49, -53, -58, -63, -68, -73, -79, -85, -91, -97, //
    -104, -111, -117, -125, -132, -139, -147, -154, -161, -169, -176, -183, -190, -196, -202, -208, //
    213, 218, 222, 225, 227, 228, 228, 227, 224, 221, 215, 208, 200, 189, 177, 163, //
    146, 127, 106, 83, 57, 29, -2, -36, -72, -111, -153, -197, -244, -294, -347, -401, //
    -459, -519, -581, -645, -711, -779, -848, -919, -991, -1064, -1137, -1210, -1283, -1356, -1428, -1498, //
    -1567, -1634, -1698, -1759, -1817, -1870, -1919, -1962, -2001, -2032, -2057, -2075, -2085, -2087, -2080, -2063, //
    2037, 2000, 1952, 1893, 1822, 1739, 1644, 1535, 1414, 1280, 1131, 970, 794, 605, 402, 185, //
    -45, -288, -545, -814, -1095, -1388, -1692, -2006, -2330, -2663, -3004, -3351, -3705, -4063, -4425, -4788, //
    -5153, -5517, -5879, -6237, -6589, -6935, -7271, -7597, -7910, -8209, -8491, -8755, -8998, -9219, -9416, -9585, //
    -9727, -9838, -9916, -9959, -9966, -9935, -9863, -9750, -9592, -9389, -9139, -8840, -8492, -8092, -7640, -7134, //
    6574, 5959, 5288, 4561, 3776, 2935, 2037, 1082, 70, -998, -2122, -3300, -4533, -5818, -7154, -8540, //
    -9975, -11455, -12980, -14548, -16155, -17799, -19478, -21189, -22929, -24694, -26482, -28289, -30112, -31947,
    -33791, -35640, //
    -37489, -39336, -41176, -43006, -44821, -46617, -48390, -50137, -51853, -53534, -55178, -56778, -58333, -59838,
    -61289, -62684, //
    -64019, -65290, -66494, -67629, -68692, -69679, -70590, -71420, -72169, -72835, -73415, -73908, -74313, -74630,
    -74856, -74992, //
    75038,
];

/// Layer II quantization classes: (number of levels, bits per code, grouped).
/// Grouped classes code three samples in one word.
pub(crate) const QUANT_CLASSES: [(u32, u8, bool); 17] = [
    (3, 5, true),
    (5, 7, true),
    (7, 3, false),
    (9, 10, true),
    (15, 4, false),
    (31, 5, false),
    (63, 6, false),
    (127, 7, false),
    (255, 8, false),
    (511, 9, false),
    (1023, 10, false),
    (2047, 11, false),
    (4095, 12, false),
    (8191, 13, false),
    (16383, 14, false),
    (32767, 15, false),
    (65535, 16, false),
];

// Quantization class for allocation codes 1.. of one subband; the length
// of the list is 2^nbal - 1.
const A4_LOW: &[u8] = &[0, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
const A4_MID: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16];
const A3: &[u8] = &[0, 1, 2, 3, 4, 5, 16];
const A2: &[u8] = &[0, 1, 16];
const C4: &[u8] = &[0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
const C3: &[u8] = &[0, 1, 3, 4, 5, 6, 7];
const L4: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];
const L3: &[u8] = &[0, 1, 3, 4, 5, 6, 7];
const L2: &[u8] = &[0, 1, 3];

/// Layer II allocation tables: one class list per subband, up to sblimit.
pub(crate) const ALLOC_A: [&[u8]; 27] = [
    A4_LOW, A4_LOW, A4_LOW, A4_MID, A4_MID, A4_MID, A4_MID, A4_MID, A4_MID, A4_MID, A4_MID, A3, A3, A3, A3, A3, A3, A3,
    A3, A3, A3, A3, A3, A2, A2, A2, A2,
];
pub(crate) const ALLOC_B: [&[u8]; 30] = [
    A4_LOW, A4_LOW, A4_LOW, A4_MID, A4_MID, A4_MID, A4_MID, A4_MID, A4_MID, A4_MID, A4_MID, A3, A3, A3, A3, A3, A3, A3,
    A3, A3, A3, A3, A3, A2, A2, A2, A2, A2, A2, A2,
];
pub(crate) const ALLOC_C: [&[u8]; 8] = [C4, C4, C3, C3, C3, C3, C3, C3];
pub(crate) const ALLOC_D: [&[u8]; 12] = [C4, C4, C3, C3, C3, C3, C3, C3, C3, C3, C3, C3];
pub(crate) const ALLOC_LSF: [&[u8]; 30] = [
    L4, L4, L4, L4, L3, L3, L3, L3, L3, L3, L3, L2, L2, L2, L2, L2, L2, L2, L2, L2, L2, L2, L2, L2, L2, L2, L2, L2, L2,
    L2,
];

/// Float tables derived from the constants above.
pub(crate) struct Tables {
    /// Synthesis window D[0..512].
    pub(crate) synth_window: [f32; 512],
    /// 1 / (2 cos(pi (2k + 1) / (2n))) for the DCT stages n = 32, 16, 8, 4, 2,
    /// stored at offset 32 - n.
    pub(crate) dct_factors: [f32; 31],
    /// |i|^(4/3) for Layer III requantization.
    pub(crate) pow43: Vec<f32>,
    /// cos(pi / n * (m + 1/2) * (k + 1/2)) for the 18 and 6 point DCT-IV.
    pub(crate) cos18: [[f32; 18]; 18],
    pub(crate) cos6: [[f32; 6]; 6],
    /// Long block windows by block type (index 2 unused).
    pub(crate) long_windows: [[f32; 36]; 4],
    pub(crate) short_window: [f32; 12],
    pub(crate) alias_cs: [f32; 8],
    pub(crate) alias_ca: [f32; 8],
    /// Layer I and II scale factors, 2^(1 - i/3).
    pub(crate) l12_scale: [f32; 64],
    pub(crate) huffman: HuffmanTables,
}

pub(crate) const POW43_LEN: usize = 8207;

impl Tables {
    fn new() -> Self {
        let mut synth_window = [0f32; 512];
        for i in 0..=256 {
            let v = SYNTH_WINDOW_HALF[i] as f64 / 65536.0;
            synth_window[i] = v as f32;
            if i > 0 && i < 256 {
                synth_window[512 - i] = if i % 64 == 0 { v as f32 } else { -v as f32 };
            }
        }

        let mut dct_factors = [0f32; 31];
        let mut n = 32;
        while n >= 2 {
            for k in 0..n / 2 {
                let c = (PI * (2 * k + 1) as f64 / (2 * n) as f64).cos();
                dct_factors[32 - n + k] = (0.5 / c) as f32;
            }
            n /= 2;
        }

        let pow43 = (0..POW43_LEN).map(|i| (i as f64).powf(4.0 / 3.0) as f32).collect();

        let mut cos18 = [[0f32; 18]; 18];
        for (m, row) in cos18.iter_mut().enumerate() {
            for (k, c) in row.iter_mut().enumerate() {
                *c = (PI / 18.0 * (m as f64 + 0.5) * (k as f64 + 0.5)).cos() as f32;
            }
        }
        let mut cos6 = [[0f32; 6]; 6];
        for (m, row) in cos6.iter_mut().enumerate() {
            for (k, c) in row.iter_mut().enumerate() {
                *c = (PI / 6.0 * (m as f64 + 0.5) * (k as f64 + 0.5)).cos() as f32;
            }
        }

        let sin36 = |i: usize| (PI / 36.0 * (i as f64 + 0.5)).sin() as f32;
        let sin12 = |i: usize| (PI / 12.0 * (i as f64 + 0.5)).sin() as f32;
        let mut long_windows = [[0f32; 36]; 4];
        for i in 0..36 {
            long_windows[0][i] = sin36(i);
            long_windows[1][i] = match i {
                0..18 => sin36(i),
                18..24 => 1.0,
                24..30 => sin12(i - 18),
                _ => 0.0,
            };
            long_windows[3][i] = match i {
                0..6 => 0.0,
                6..12 => sin12(i - 6),
                12..18 => 1.0,
                _ => sin36(i),
            };
        }
        long_windows[2] = long_windows[0];
        let mut short_window = [0f32; 12];
        for (i, w) in short_window.iter_mut().enumerate() {
            *w = sin12(i);
        }

        const ALIAS_C: [f64; 8] = [-0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037];
        let mut alias_cs = [0f32; 8];
        let mut alias_ca = [0f32; 8];
        for i in 0..8 {
            let d = (1.0 + ALIAS_C[i] * ALIAS_C[i]).sqrt();
            alias_cs[i] = (1.0 / d) as f32;
            alias_ca[i] = (ALIAS_C[i] / d) as f32;
        }

        let mut l12_scale = [0f32; 64];
        for (i, s) in l12_scale.iter_mut().enumerate() {
            *s = 2f64.powf(1.0 - i as f64 / 3.0) as f32;
        }

        Self {
            synth_window,
            dct_factors,
            pow43,
            cos18,
            cos6,
            long_windows,
            short_window,
            alias_cs,
            alias_ca,
            l12_scale,
            huffman: HuffmanTables::new(),
        }
    }
}

/// The shared tables, built on first use.
pub(crate) fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(Tables::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_tables_are_monotonic() {
        for t in SFB_LONG.iter() {
            assert!(t.windows(2).all(|w| w[0] < w[1]));
            assert_eq!(t[22], 576);
        }
        for t in SFB_SHORT.iter() {
            assert!(t.windows(2).all(|w| w[0] < w[1]));
            assert_eq!(t[13], 192);
        }
    }

    #[test]
    fn nr_of_sfb_sums() {
        for t in NR_OF_SFB.iter() {
            let s: Vec<u32> = t.iter().map(|g| g.iter().map(|&x| x as u32).sum()).collect();
            assert_eq!(s, [21, 36, 33]);
        }
    }

    #[test]
    fn synthesis_window_is_smooth() {
        // Undo the sign flip of every other 64-sample block and check that
        // no single value sticks out of its neighbours by more than rounding
        // to 2^-16 explains.
        let w = &tables().synth_window;
        let h: Vec<f64> = (0..512).map(|i| if (i / 64) % 2 == 1 { -w[i] as f64 } else { w[i] as f64 }).collect();
        for i in 2..510 {
            let d2 = h[i - 1] - 2.0 * h[i] + h[i + 1];
            let d2n = h[i] - 2.0 * h[i + 1] + h[i + 2];
            let d2p = h[i - 2] - 2.0 * h[i - 1] + h[i];
            assert!((d2 - (d2n + d2p) / 2.0).abs() < 4.5 / 65536.0, "window kink at {i}");
        }
    }

    #[test]
    fn allocation_lists_match_nbal() {
        for list in ALLOC_A.iter().chain(ALLOC_B.iter()).chain(ALLOC_C.iter()).chain(ALLOC_D.iter()) {
            assert!([3usize, 7, 15].contains(&list.len()));
        }
        for list in ALLOC_LSF.iter() {
            assert!([3usize, 7, 15].contains(&list.len()));
        }
    }
}
