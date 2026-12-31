//! Lookups over the sampling rate, scale factor band and TNS tables.

pub(crate) use crate::aac::tables_gen::SAMPLE_RATES;
use crate::aac::tables_gen::*;

/// Table index (0..=11) whose band layout an arbitrary sampling rate uses.
pub(crate) fn rate_index(rate: u32) -> usize {
    RATE_LIMITS.iter().position(|&l| rate >= l).unwrap_or(11)
}

/// Band offsets for long windows: `num_swb + 1` entries ending at 1024.
pub(crate) fn swb_long(index: usize) -> &'static [u16] {
    match index {
        0 | 1 => &SWB_LONG_96,
        2 => &SWB_LONG_64,
        3 | 4 => &SWB_LONG_48,
        5 => &SWB_LONG_32,
        6 | 7 => &SWB_LONG_24,
        8..=10 => &SWB_LONG_16,
        _ => &SWB_LONG_8,
    }
}

/// Band offsets for one short window: `num_swb + 1` entries ending at 128.
pub(crate) fn swb_short(index: usize) -> &'static [u16] {
    match index {
        0..=2 => &SWB_SHORT_96,
        3..=5 => &SWB_SHORT_48,
        6 | 7 => &SWB_SHORT_24,
        8..=10 => &SWB_SHORT_16,
        _ => &SWB_SHORT_8,
    }
}

/// Highest band TNS may reach in the LC profile, long and short windows.
pub(crate) fn tns_max_bands(index: usize, short: bool) -> usize {
    // 3GPP TS 26.411 code, tns_max_bands_tbl in aac_rom.c (Main/LC columns); the TS 26.410
    // code has the same values from 48 kHz down.
    const LONG: [u8; 12] = [31, 31, 34, 40, 42, 51, 46, 46, 42, 42, 42, 39];
    const SHORT: [u8; 12] = [9, 9, 10, 14, 14, 14, 14, 14, 14, 14, 14, 14];
    let i = index.min(11);
    if short { SHORT[i] as usize } else { LONG[i] as usize }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_tables_are_consistent() {
        let long_bands = [41, 41, 47, 49, 49, 51, 47, 47, 43, 43, 43, 40, 40];
        let short_bands = [12, 12, 12, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15];
        for i in 0..13 {
            for (t, end, bands) in [(swb_long(i), 1024, long_bands[i]), (swb_short(i), 128, short_bands[i])] {
                assert_eq!(t.len() - 1, bands, "index {i}");
                assert_eq!(t[0], 0);
                assert_eq!(*t.last().unwrap(), end);
                assert!(t.windows(2).all(|w| w[1] > w[0] && (w[1] - w[0]) % 4 == 0));
            }
            assert!(tns_max_bands(i, false) < swb_long(i).len());
            assert!(tns_max_bands(i, true) < swb_short(i).len());
        }
        assert_eq!(rate_index(48000), 3);
        assert_eq!(rate_index(44100), 4);
        assert_eq!(rate_index(7350), 11);
        assert_eq!(rate_index(100000), 0);
    }
}
