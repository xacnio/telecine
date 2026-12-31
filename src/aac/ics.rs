//! Individual channel stream: window info, section data, scale factors, pulses, TNS data,
//! spectral data and inverse quantization.

use std::sync::OnceLock;

use crate::aac::DecodeError;
use crate::aac::bits::BitReader;
use crate::aac::huffman::{codebooks, decode_band};
use crate::aac::tables::{swb_long, swb_short};
use crate::aac::tns::Tns;

// Window sequences; 0 is a single long window.
pub(crate) const LONG_START: u8 = 1;
pub(crate) const EIGHT_SHORT: u8 = 2;
pub(crate) const LONG_STOP: u8 = 3;

pub(crate) const ZERO_HCB: u8 = 0;
pub(crate) const NOISE_HCB: u8 = 13;
pub(crate) const INTENSITY_HCB2: u8 = 14;
pub(crate) const INTENSITY_HCB: u8 = 15;

/// Upper bound of bands per window over all layouts (51) rounded up.
pub(crate) const MAX_BANDS: usize = 64;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IcsInfo {
    pub window_sequence: u8,
    /// 0 sine, 1 KBD.
    pub window_shape: u8,
    pub max_sfb: usize,
    pub num_groups: usize,
    pub group_len: [usize; 8],
}

impl IcsInfo {
    pub fn parse(br: &mut BitReader, rate_index: usize) -> Result<Self, DecodeError> {
        if br.read_bit()? {
            return Err(DecodeError::Invalid("reserved bit set in ics_info"));
        }
        let mut info = Self { window_sequence: br.read(2)? as u8, window_shape: br.read(1)? as u8, ..Self::default() };
        if info.is_short() {
            info.max_sfb = br.read(4)? as usize;
            let grouping = br.read(7)?;
            info.num_groups = 1;
            info.group_len[0] = 1;
            for i in 0..7 {
                if grouping & (1 << (6 - i)) != 0 {
                    info.group_len[info.num_groups - 1] += 1;
                } else {
                    info.group_len[info.num_groups] = 1;
                    info.num_groups += 1;
                }
            }
        } else {
            info.max_sfb = br.read(6)? as usize;
            info.num_groups = 1;
            info.group_len[0] = 1;
            if br.read_bit()? {
                return Err(DecodeError::Unsupported("prediction (not allowed in AAC-LC)"));
            }
        }
        if info.max_sfb > info.swb(rate_index).len() - 1 {
            return Err(DecodeError::Invalid("max_sfb exceeds the number of bands"));
        }
        Ok(info)
    }

    pub fn is_short(&self) -> bool {
        self.window_sequence == EIGHT_SHORT
    }

    /// Band offsets within one window.
    pub fn swb(&self, rate_index: usize) -> &'static [u16] {
        if self.is_short() { swb_short(rate_index) } else { swb_long(rate_index) }
    }

    /// Calls `f(group, band, start, end)` for every window and transmitted band, with
    /// `start..end` indexing the 1024-value spectrum (short windows at multiples of 128).
    #[inline]
    pub fn for_each_band(&self, swb: &[u16], mut f: impl FnMut(usize, usize, usize, usize)) {
        let mut win = 0;
        for g in 0..self.num_groups {
            for _ in 0..self.group_len[g] {
                let base = win * 128;
                for sfb in 0..self.max_sfb {
                    f(g, sfb, base + swb[sfb] as usize, base + swb[sfb + 1] as usize);
                }
                win += 1;
            }
        }
    }
}

/// Parsed and dequantized data of one channel for the current frame.
pub(crate) struct ChannelStream {
    pub info: IcsInfo,
    pub band_type: [[u8; MAX_BANDS]; 8],
    /// Scale factor, intensity position or noise energy, depending on the band type.
    pub sf: [[i32; MAX_BANDS]; 8],
    pub pulse_present: bool,
    pub tns: Tns,
    pub quant: [i32; 1024],
    /// Spectrum in window order: one long window, or eight short ones of 128 values each.
    pub spec: [f32; 1024],
}

impl ChannelStream {
    pub fn new() -> Self {
        Self {
            info: IcsInfo::default(),
            band_type: [[0; MAX_BANDS]; 8],
            sf: [[0; MAX_BANDS]; 8],
            pulse_present: false,
            tns: Tns::default(),
            quant: [0; 1024],
            spec: [0.0; 1024],
        }
    }

    /// Parses `individual_channel_stream`. `shared` is the common window info of a pair.
    pub fn parse(&mut self, br: &mut BitReader, shared: Option<&IcsInfo>, rate_index: usize) -> Result<(), DecodeError> {
        let global_gain = br.read(8)? as i32;
        self.info = match shared {
            Some(info) => *info,
            None => IcsInfo::parse(br, rate_index)?,
        };
        let swb = self.info.swb(rate_index);
        self.parse_sections(br)?;
        self.parse_scalefactors(br, global_gain)?;
        self.pulse_present = br.read_bit()?;
        let mut pulses = [(0usize, 0i32); 4];
        let mut num_pulses = 0;
        let mut pulse_pos = 0;
        if self.pulse_present {
            if self.info.is_short() {
                return Err(DecodeError::Invalid("pulse data in short windows"));
            }
            num_pulses = br.read(2)? as usize + 1;
            let start = br.read(6)? as usize;
            pulse_pos = *swb.get(start).ok_or(DecodeError::Invalid("pulse start band out of range"))? as usize;
            for p in pulses.iter_mut().take(num_pulses) {
                *p = (br.read(5)? as usize, br.read(4)? as i32);
            }
        }
        if br.read_bit()? {
            self.tns.parse(br, &self.info)?;
        } else {
            self.tns.present = false;
        }
        if br.read_bit()? {
            return Err(DecodeError::Unsupported("gain control (SSR profile)"));
        }
        self.parse_spectrum(br, swb)?;
        for &(offset, amp) in &pulses[..num_pulses] {
            pulse_pos += offset;
            let q = self.quant.get_mut(pulse_pos).ok_or(DecodeError::Invalid("pulse position out of range"))?;
            *q += if *q > 0 { amp } else { -amp };
        }
        Ok(())
    }

    fn parse_sections(&mut self, br: &mut BitReader) -> Result<(), DecodeError> {
        let (len_bits, esc) = if self.info.is_short() { (3, 7) } else { (5, 31) };
        let max_sfb = self.info.max_sfb;
        for g in 0..self.info.num_groups {
            let mut k = 0;
            while k < max_sfb {
                let cb = br.read(4)? as u8;
                if cb == 12 {
                    return Err(DecodeError::Invalid("reserved codebook 12"));
                }
                let mut len = 0;
                loop {
                    let inc = br.read(len_bits)? as usize;
                    len += inc;
                    if inc != esc {
                        break;
                    }
                }
                if k + len > max_sfb {
                    return Err(DecodeError::Invalid("section runs past max_sfb"));
                }
                self.band_type[g][k..k + len].fill(cb);
                k += len;
            }
            self.band_type[g][max_sfb..].fill(ZERO_HCB);
        }
        Ok(())
    }

    fn parse_scalefactors(&mut self, br: &mut BitReader, global_gain: i32) -> Result<(), DecodeError> {
        let vlc = &codebooks().scalefactor;
        let mut sf = global_gain;
        let mut is_pos = 0;
        let mut noise = global_gain - 90;
        let mut first_noise = true;
        for g in 0..self.info.num_groups {
            for sfb in 0..self.info.max_sfb {
                self.sf[g][sfb] = match self.band_type[g][sfb] {
                    ZERO_HCB => 0,
                    INTENSITY_HCB | INTENSITY_HCB2 => {
                        is_pos += vlc.decode(br)? as i32 - 60;
                        is_pos
                    }
                    NOISE_HCB => {
                        if first_noise {
                            first_noise = false;
                            noise += br.read(9)? as i32 - 256;
                        } else {
                            noise += vlc.decode(br)? as i32 - 60;
                        }
                        noise
                    }
                    _ => {
                        sf += vlc.decode(br)? as i32 - 60;
                        if !(0..=255).contains(&sf) {
                            return Err(DecodeError::Invalid("scale factor out of range"));
                        }
                        sf
                    }
                };
            }
        }
        Ok(())
    }

    fn parse_spectrum(&mut self, br: &mut BitReader, swb: &[u16]) -> Result<(), DecodeError> {
        self.quant.fill(0);
        let mut win = 0;
        for g in 0..self.info.num_groups {
            let len = self.info.group_len[g];
            // Within a group the values of one band are sent for each window in turn.
            for sfb in 0..self.info.max_sfb {
                let cb = self.band_type[g][sfb] as usize;
                if cb == 0 || cb > 11 {
                    continue;
                }
                let (start, end) = (swb[sfb] as usize, swb[sfb + 1] as usize);
                for w in win..win + len {
                    decode_band(br, cb, &mut self.quant[w * 128 + start..w * 128 + end])?;
                }
            }
            win += len;
        }
        Ok(())
    }

    /// Inverse quantization and scaling. Noise and intensity bands are left at zero.
    pub fn dequantize(&mut self, rate_index: usize) {
        let pow43 = pow43_table();
        let gains = gain_table();
        let info = self.info;
        self.spec.fill(0.0);
        info.for_each_band(info.swb(rate_index), |g, sfb, start, end| {
            let cb = self.band_type[g][sfb];
            if cb == ZERO_HCB || cb > 11 {
                return;
            }
            let gain = gains[self.sf[g][sfb] as usize & 255];
            for (s, &q) in self.spec[start..end].iter_mut().zip(&self.quant[start..end]) {
                let v = pow43[(q.unsigned_abs() as usize).min(POW43_LEN - 1)] * gain;
                *s = if q < 0 { -v } else { v };
            }
        });
    }
}

/// Largest escape value plus four maximal pulses.
const POW43_LEN: usize = 8192 + 64;

fn pow43_table() -> &'static [f32; POW43_LEN] {
    static T: OnceLock<Box<[f32; POW43_LEN]>> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = Box::new([0f32; POW43_LEN]);
        for (i, v) in t.iter_mut().enumerate() {
            *v = (i as f64).powf(4.0 / 3.0) as f32;
        }
        t
    })
}

/// `2^((sf - 100) / 4)` for scale factors 0..=255.
fn gain_table() -> &'static [f32; 256] {
    static T: OnceLock<[f32; 256]> = OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| 2f64.powf((i as f64 - 100.0) / 4.0) as f32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aac::huffman_tables::SPECTRUM1;

    #[derive(Default)]
    struct Bits(Vec<bool>);

    impl Bits {
        fn put(&mut self, v: u32, n: u32) -> &mut Self {
            self.0.extend((0..n).rev().map(|i| v >> i & 1 == 1));
            self
        }
        fn bytes(&self) -> Vec<u8> {
            self.0.chunks(8).map(|c| c.iter().enumerate().fold(0u8, |a, (i, &b)| a | (b as u8) << (7 - i))).collect()
        }
    }

    #[test]
    fn pulses_adjust_quantized_values() {
        let mut b = Bits::default();
        b.put(100, 8); // global gain
        b.put(0, 1).put(0, 2).put(0, 1).put(1, 6).put(0, 1); // long window, max_sfb 1
        b.put(1, 4).put(1, 5); // one section, codebook 1
        b.put(0, 1); // scale factor delta 0
        b.put(1, 1).put(1, 2).put(0, 6); // two pulses from band 0
        b.put(2, 5).put(3, 4).put(1, 5).put(5, 4); // +3 at 2, +5 at 3
        b.put(0, 1).put(0, 1); // no TNS, no gain control
        let (code, len) = SPECTRUM1[43]; // (0, 0, 1, 0)
        b.put(code, len as u32);
        let bytes = b.bytes();
        let mut cs = ChannelStream::new();
        cs.parse(&mut BitReader::new(&bytes), None, 4).unwrap();
        assert_eq!(cs.quant[..5], [0, 0, 4, -5, 0]);
        cs.dequantize(4);
        assert!((cs.spec[2] - 4f32.powf(4.0 / 3.0)).abs() < 1e-5);
        assert!((cs.spec[3] + 5f32.powf(4.0 / 3.0)).abs() < 1e-5);
    }

    #[test]
    fn window_grouping() {
        let mut b = Bits::default();
        b.put(0, 1).put(2, 2).put(1, 1).put(3, 4).put(0b1011001, 7);
        let info = IcsInfo::parse(&mut BitReader::new(&b.bytes()), 4).unwrap();
        // Bits set mean "same group as the previous window": windows 0-1, 2-4, 5, 6-7.
        assert_eq!(info.num_groups, 4);
        assert_eq!(info.group_len[..4], [2, 3, 1, 2]);
        assert_eq!((info.max_sfb, info.window_shape), (3, 1));
    }
}
