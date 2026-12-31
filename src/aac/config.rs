//! AudioSpecificConfig, program config element and the mapping of elements to output channels.

use crate::aac::DecodeError;
use crate::aac::bits::BitReader;
use crate::aac::tables::{SAMPLE_RATES, rate_index};

/// Audio object types this crate knows by number.
pub(crate) const AOT_AAC_LC: u32 = 2;
pub(crate) const AOT_SBR: u32 = 5;
pub(crate) const AOT_PS: u32 = 29;

/// Parsed AudioSpecificConfig.
#[derive(Debug, Clone)]
pub(crate) struct AudioConfig {
    pub sample_rate: u32,
    /// Index into the band layout tables.
    pub rate_index: usize,
    pub channel_config: u8,
    pub pce: Option<ProgramConfig>,
    /// SBR announced by the backward compatible sync extension at the end of the config.
    pub sbr_present: bool,
    pub ps_present: bool,
    /// The config states whether PS is present (sync extension), so `ps_present` is final.
    pub ps_signalled: bool,
    /// Output rate of the SBR tool when signalled.
    pub extension_rate: Option<u32>,
}

fn read_object_type(br: &mut BitReader) -> Result<u32, DecodeError> {
    let t = br.read(5)?;
    Ok(if t == 31 { 32 + br.read(6)? } else { t })
}

fn read_sample_rate(br: &mut BitReader) -> Result<u32, DecodeError> {
    match br.read(4)? {
        15 => match br.read(24)? {
            0 => Err(DecodeError::Invalid("zero sampling rate")),
            r => Ok(r),
        },
        i if (i as usize) < SAMPLE_RATES.len() => Ok(SAMPLE_RATES[i as usize]),
        _ => Err(DecodeError::Invalid("reserved sampling rate index")),
    }
}

impl AudioConfig {
    pub fn parse(data: &[u8]) -> Result<Self, DecodeError> {
        let mut br = BitReader::new(data);
        let mut object_type = read_object_type(&mut br)?;
        let sample_rate = read_sample_rate(&mut br)?;
        let channel_config = br.read(4)? as u8;
        let mut explicit_extension = false;
        let explicit_ps = object_type == AOT_PS;
        let mut extension_rate = None;
        if object_type == AOT_SBR || object_type == AOT_PS {
            explicit_extension = true;
            extension_rate = Some(read_sample_rate(&mut br)?);
            object_type = read_object_type(&mut br)?;
            if object_type == 22 {
                br.read(4)?;
            }
        }
        let mut cfg = Self {
            sample_rate,
            rate_index: rate_index(sample_rate),
            channel_config,
            pce: None,
            sbr_present: explicit_extension,
            ps_present: explicit_ps,
            ps_signalled: explicit_ps,
            extension_rate,
        };
        if object_type != AOT_AAC_LC {
            return Err(DecodeError::Unsupported("audio object type other than AAC-LC"));
        }

        // GASpecificConfig
        if br.read_bit()? {
            return Err(DecodeError::Unsupported("960-sample frames"));
        }
        if br.read_bit()? {
            br.read(14)?; // core coder delay
        }
        let extension_flag = br.read_bit()?;
        if channel_config == 0 {
            cfg.pce = Some(ProgramConfig::parse(&mut br)?);
        }
        if extension_flag {
            br.read(1)?;
        }

        // Backward compatible SBR/PS signalling. It is optional, so a short or odd tail is ignored.
        if !explicit_extension && br.bits_left() >= 16 && br.peek(11) == 0x2b7 {
            let _ = cfg.parse_sync_extension(&mut br);
        }
        Ok(cfg)
    }

    fn parse_sync_extension(&mut self, br: &mut BitReader) -> Result<(), DecodeError> {
        br.read(11)?;
        if read_object_type(br)? == AOT_SBR {
            self.sbr_present = br.read_bit()?;
            if self.sbr_present {
                self.extension_rate = Some(read_sample_rate(br)?);
                if br.bits_left() >= 12 && br.read(11)? == 0x548 {
                    self.ps_present = br.read_bit()?;
                    self.ps_signalled = true;
                }
            }
        }
        Ok(())
    }
}

/// Program config element. Only the element lists matter for decoding.
#[derive(Debug, Clone, Default)]
pub(crate) struct ProgramConfig {
    /// `(is_cpe, tag)` per element.
    pub front: Vec<(bool, u8)>,
    pub side: Vec<(bool, u8)>,
    pub back: Vec<(bool, u8)>,
    pub lfe: Vec<u8>,
}

impl ProgramConfig {
    /// Parses a PCE. Byte alignment is relative to the start of the reader's slice.
    pub fn parse(br: &mut BitReader) -> Result<Self, DecodeError> {
        br.read(4)?; // element_instance_tag
        br.read(2)?; // object_type
        br.read(4)?; // sampling_frequency_index
        let nf = br.read(4)?;
        let ns = br.read(4)?;
        let nb = br.read(4)?;
        let nl = br.read(2)?;
        let na = br.read(3)?;
        let nc = br.read(4)?;
        if br.read_bit()? {
            br.read(4)?; // mono mixdown element
        }
        if br.read_bit()? {
            br.read(4)?; // stereo mixdown element
        }
        if br.read_bit()? {
            br.read(3)?; // matrix mixdown index and pseudo surround
        }
        let list = |n: u32, br: &mut BitReader| -> Result<Vec<(bool, u8)>, DecodeError> {
            (0..n).map(|_| Ok((br.read_bit()?, br.read(4)? as u8))).collect()
        };
        let front = list(nf, br)?;
        let side = list(ns, br)?;
        let back = list(nb, br)?;
        let lfe = (0..nl).map(|_| Ok(br.read(4)? as u8)).collect::<Result<Vec<_>, DecodeError>>()?;
        br.skip(4 * na as usize)?; // associated data elements
        br.skip(5 * nc as usize)?; // coupling channel elements
        br.byte_align();
        let comment = br.read(8)?;
        br.skip(8 * comment as usize)?;
        Ok(Self { front, side, back, lfe })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ElementKind {
    Sce,
    Cpe,
    Lfe,
}

/// One expected element and the output channels it fills (`outs[1]` only for pairs).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Slot {
    pub kind: ElementKind,
    pub outs: [usize; 2],
}

/// Expected elements of a frame in bitstream order, mapped to output channels.
#[derive(Debug, Clone)]
pub(crate) struct Layout {
    pub slots: Vec<Slot>,
    pub channels: usize,
}

// Speaker positions, numbered in the usual channel mask bit order.
const FL: u8 = 0;
const FR: u8 = 1;
const FC: u8 = 2;
const LFE: u8 = 3;
const BL: u8 = 4;
const BR: u8 = 5;
const FLC: u8 = 6;
const FRC: u8 = 7;
const BC: u8 = 8;
const SL: u8 = 9;
const SR: u8 = 10;

impl Layout {
    pub fn new(cfg: &AudioConfig) -> Result<Self, DecodeError> {
        use ElementKind::*;
        // Elements in the order the standard defines for each configuration, as speaker positions.
        let elems: Vec<(ElementKind, [u8; 2])> = match (cfg.channel_config, &cfg.pce) {
            (0, Some(pce)) => Self::from_pce(pce)?,
            (1, _) => vec![(Sce, [FC; 2])],
            (2, _) => vec![(Cpe, [FL, FR])],
            (3, _) => vec![(Sce, [FC; 2]), (Cpe, [FL, FR])],
            (4, _) => vec![(Sce, [FC; 2]), (Cpe, [FL, FR]), (Sce, [BC; 2])],
            (5, _) => vec![(Sce, [FC; 2]), (Cpe, [FL, FR]), (Cpe, [BL, BR])],
            (6, _) => vec![(Sce, [FC; 2]), (Cpe, [FL, FR]), (Cpe, [BL, BR]), (Lfe, [LFE; 2])],
            // Side surrounds come first in the stream, the back pair after them.
            // Configuration 12 (7.1 with rear surrounds) has the same elements.
            (7 | 12, _) => vec![(Sce, [FC; 2]), (Cpe, [FL, FR]), (Cpe, [SL, SR]), (Cpe, [BL, BR]), (Lfe, [LFE; 2])],
            // 6.1: C, L R, Ls Rs, Cs, LFE.
            (11, _) => vec![(Sce, [FC; 2]), (Cpe, [FL, FR]), (Cpe, [SL, SR]), (Sce, [BC; 2]), (Lfe, [LFE; 2])],
            _ => return Err(DecodeError::Unsupported("channel configuration")),
        };
        // Output order follows the speaker positions.
        let mut used: Vec<u8> = elems.iter().flat_map(|(_, p)| *p).collect();
        used.sort_unstable();
        used.dedup();
        let rank = |p: u8| used.iter().position(|&u| u == p).unwrap_or(0);
        let slots = elems.iter().map(|&(kind, [a, b])| Slot { kind, outs: [rank(a), rank(b)] }).collect();
        Ok(Self { slots, channels: used.len() })
    }

    fn from_pce(pce: &ProgramConfig) -> Result<Vec<(ElementKind, [u8; 2])>, DecodeError> {
        use ElementKind::*;
        let unsupported = DecodeError::Unsupported("program config channel layout");
        let mut elems = Vec::new();
        let mut front = &pce.front[..];
        if let Some(&(false, _)) = front.first() {
            elems.push((Sce, [FC; 2]));
            front = &front[1..];
        }
        match front {
            [] => {}
            [(true, _)] => elems.push((Cpe, [FL, FR])),
            // Pairs are listed from the centre outwards.
            [(true, _), (true, _)] => elems.extend([(Cpe, [FLC, FRC]), (Cpe, [FL, FR])]),
            _ => return Err(unsupported),
        }
        match &pce.side[..] {
            [] => {}
            [(true, _)] => elems.push((Cpe, [SL, SR])),
            _ => return Err(unsupported),
        }
        match &pce.back[..] {
            [] => {}
            [(true, _)] => elems.push((Cpe, [BL, BR])),
            [(false, _)] => elems.push((Sce, [BC; 2])),
            [(true, _), (false, _)] => elems.extend([(Cpe, [BL, BR]), (Sce, [BC; 2])]),
            _ => return Err(unsupported),
        }
        match pce.lfe.len() {
            0 => {}
            1 => elems.push((Lfe, [LFE; 2])),
            _ => return Err(unsupported),
        }
        if elems.is_empty() {
            return Err(DecodeError::Invalid("program config without channels"));
        }
        Ok(elems)
    }

    /// Claims the first unfilled slot of `kind`, recording it in `filled`. Returns its index too.
    pub fn take(&self, kind: ElementKind, filled: &mut u64) -> Result<(usize, Slot), DecodeError> {
        for (i, s) in self.slots.iter().enumerate() {
            if s.kind == kind && *filled & (1 << i) == 0 {
                *filled |= 1 << i;
                return Ok((i, *s));
            }
        }
        Err(DecodeError::Invalid("element does not fit the channel configuration"))
    }

    pub fn is_complete(&self, filled: u64) -> bool {
        filled.count_ones() as usize == self.slots.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(asc: &[u8]) -> Layout {
        Layout::new(&AudioConfig::parse(asc).unwrap()).unwrap()
    }

    #[test]
    fn parses_basic_config() {
        // LC, 44.1 kHz, stereo
        let cfg = AudioConfig::parse(&[0x12, 0x10]).unwrap();
        assert_eq!((cfg.sample_rate, cfg.channel_config), (44100, 2));
        // LC, 48 kHz, 5.1 with the SBR sync extension saying no SBR.
        let cfg = AudioConfig::parse(&[0x11, 0xb0, 0x56, 0xe5, 0x00]).unwrap();
        assert_eq!((cfg.sample_rate, cfg.channel_config, cfg.sbr_present), (48000, 6, false));
        // HE-AAC, 22.05 kHz core, stereo, 44.1 kHz SBR output.
        let cfg = AudioConfig::parse(&[0x2b, 0x92, 0x08, 0x00]).unwrap();
        assert!(cfg.sbr_present);
        assert_eq!((cfg.sample_rate, cfg.extension_rate), (22050, Some(44100)));
    }

    #[test]
    fn maps_channels_to_speaker_order() {
        let outs = |l: &Layout| l.slots.iter().map(|s| s.outs).collect::<Vec<_>>();
        // config 6: C, L R, Ls Rs, LFE -> FL FR FC LFE BL BR
        let l = layout(&[0x11, 0xb0]);
        assert_eq!(l.channels, 6);
        assert_eq!(outs(&l), vec![[2, 2], [0, 1], [4, 5], [3, 3]]);
        // config 7: C, L R, Ls Rs, Lb Rb, LFE -> FL FR FC LFE BL BR SL SR
        let l = layout(&[0x11, 0xb8]);
        assert_eq!(l.channels, 8);
        assert_eq!(outs(&l), vec![[2, 2], [0, 1], [6, 7], [4, 5], [3, 3]]);
        // config 11: C, L R, Ls Rs, Cs, LFE -> FL FR FC LFE BC SL SR
        let l = layout(&[0x11, 0x80 | 11 << 3]);
        assert_eq!(l.channels, 7);
        assert_eq!(outs(&l), vec![[2, 2], [0, 1], [5, 6], [4, 4], [3, 3]]);
        // config 4: C, L R, Cs -> FL FR FC BC
        assert_eq!(outs(&layout(&[0x11, 0xa0])), vec![[2, 2], [0, 1], [3, 3]]);
    }

    #[test]
    fn parses_program_config() {
        // LC 48 kHz, config 0, PCE with one front CPE, no comment.
        let mut bits = String::from("00010" /*aot*/);
        bits += "0011"; // 48 kHz
        bits += "0000"; // channel config 0
        bits += "000"; // frame length, core coder, extension
        bits += "0000" /*tag*/;
        bits += "01" /*profile*/;
        bits += "0011";
        bits += "0001" /*front*/;
        bits += "0000";
        bits += "0000";
        bits += "00";
        bits += "000";
        bits += "0000";
        bits += "000";
        bits += "10000"; // front element: CPE, tag 0
        while bits.len() % 8 != 0 {
            bits.push('0');
        }
        bits += "00000000"; // comment length
        let bytes: Vec<u8> =
            bits.as_bytes().chunks(8).map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 2).unwrap()).collect();
        let l = layout(&bytes);
        assert_eq!(l.channels, 2);
        assert_eq!(l.slots[0].kind, ElementKind::Cpe);
    }
}
