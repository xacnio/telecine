//! AAC-LC decoder with SBR and parametric stereo (ISO/IEC 14496-3 general audio: AAC-LC, HE-AAC
//! and HE-AAC v2).
//!
//! The decoder takes the AudioSpecificConfig of a stream and then one raw access unit at a time,
//! and returns interleaved `f32` samples, 1024 per channel (2048 with SBR), ordered by speaker
//! position (FL FR FC LFE BL BR FLC FRC BC SL SR, the usual channel mask order).
//!
//! Per frame the work runs in this order:
//! 1. parse the syntax elements of `raw_data_block` (`decode`), each SCE, CPE or LFE into the
//!    `ics::ChannelStream` of its output channels;
//! 2. inverse quantization, noise substitution, M/S and intensity stereo per element;
//! 3. TNS and the filterbank per output channel;
//! 4. with SBR, the `sbr` tool per element on the core output. Its data arrives in the FIL
//!    element that follows the SCE or CPE it extends. Parametric stereo rides inside the SBR data
//!    of a mono stream and turns its one channel into two.
//!
//! Parametric stereo is the baseline tool: 20 stereo bands with IID and ICC. Phase parameters
//! (IPD/OPD) are read and ignored. Frames that need 34 stereo bands or mixing procedure B glide
//! to the mono signal on both channels and back; no PS content makes `decode` fail.

mod bits;
mod config;
pub(crate) mod encode;
pub(crate) mod filterbank;
mod huffman;
mod huffman_tables;
mod ics;
pub(crate) mod sbr;
mod stereo;
mod tables;
mod tables_gen;
mod tns;

#[cfg(test)]
mod compare_tests;

use std::fmt;

use bits::BitReader;
use config::{AudioConfig, ElementKind, Layout, ProgramConfig};
use filterbank::{ChannelState, Filterbank};
use ics::{ChannelStream, IcsInfo};
use sbr::SbrElement;
use stereo::{MsMask, NoiseGen};

/// Error from [`AacDecoder::new`] or [`AacDecoder::decode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    /// The stream uses a feature this decoder does not implement.
    Unsupported(&'static str),
    /// The data is malformed or ends early.
    Invalid(&'static str),
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(what) => write!(f, "unsupported AAC feature: {what}"),
            Self::Invalid(what) => write!(f, "invalid AAC data: {what}"),
        }
    }
}

impl std::error::Error for DecodeError {}

const ID_SCE: u32 = 0;
const ID_CPE: u32 = 1;
const ID_CCE: u32 = 2;
const ID_LFE: u32 = 3;
const ID_DSE: u32 = 4;
const ID_PCE: u32 = 5;
const ID_FIL: u32 = 6;

const EXT_SBR_DATA: u32 = 13;
const EXT_SBR_DATA_CRC: u32 = 14;

/// Samples per channel in one frame.
const FRAME_LEN: usize = 1024;

struct Channel {
    stream: ChannelStream,
    state: ChannelState,
}

/// Whether the stream uses SBR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SbrMode {
    Off,
    /// Not signalled: decided by the first frame that decodes.
    Undecided,
    /// `downsampled` keeps the output at the core rate.
    On { downsampled: bool },
}

/// Whether an AudioSpecificConfig states SBR at twice the core rate: frames then hold 2048
/// samples at the output rate.
pub(crate) fn sbr_config(config: &[u8]) -> bool {
    AudioConfig::parse(config).is_ok_and(|c| c.sbr_present && c.extension_rate != Some(c.sample_rate))
}

/// The two-byte AAC-LC AudioSpecificConfig of a config's core, as an ADTS header states it.
pub(crate) fn core_config(config: &[u8]) -> Option<[u8; 2]> {
    let c = AudioConfig::parse(config).ok()?;
    let index = tables::SAMPLE_RATES.iter().position(|&r| r == c.sample_rate)? as u8;
    Some([(2 << 3) | (index >> 1), ((index & 1) << 7) | (c.channel_config << 3)])
}

/// ADTS does not signal SBR: whether `frame`, the first of a stream with AAC-LC config `config`,
/// carries it. If so, the config that states it (object type 5 and the output rate), the output
/// rate and the channels the decoder makes.
pub(crate) fn implicit_sbr(config: &[u8], frame: &[u8]) -> Option<(Vec<u8>, u32, u16)> {
    let mut decoder = AacDecoder::new(config).ok()?;
    decoder.decode(frame).ok()?;
    if decoder.sbr_mode != (SbrMode::On { downsampled: false }) {
        return None;
    }
    let (rate, channels) = decoder.format();
    let [core, output] = [decoder.config.sample_rate, rate].map(|r| tables::SAMPLE_RATES.iter().position(|&s| s == r));
    let mut w = crate::bit_writer::BitWriter::new();
    w.put(5, 5);
    w.put(core? as u32, 4);
    w.put(decoder.config.channel_config as u32, 4);
    w.put(output? as u32, 4);
    w.put(2, 5);
    // GASpecificConfig: no frame length flag, core coder dependence or extension.
    w.put(0, 3);
    Some((w.finish(), rate, channels))
}

/// AAC-LC, HE-AAC and HE-AAC v2 decoder for one stream.
///
/// Output channel order:
/// - 1 channel: C; 2: L R; 3: FL FR FC; 4: FL FR FC BC; 5: FL FR FC BL BR;
/// - 6 (5.1): FL FR FC LFE BL BR, the surround pair as BL BR;
/// - 8 (7.1, configuration 7 or 12): FL FR FC LFE BL BR SL SR, with the first surround pair (Ls Rs)
///   as SL SR and the back pair (Lb Rb) as BL BR;
/// - 7 (6.1, configuration 11): FL FR FC LFE BC SL SR.
///
/// With a program config element, front pairs map to FL FR (and FLC FRC for an inner pair),
/// side pairs to SL SR, back pairs to BL BR, a back single channel to BC, and channels come out in
/// that speaker order. Other PCE layouts are refused.
///
/// A mono stream with SBR decodes to L R (see [`format`](Self::format)).
///
/// The first frame's output holds the usual decoder delay: frame N's output is the overlap-add of
/// frames N-1 and N, and SBR adds its QMF bank delay on top. Samples are nominally in -1..1 and
/// are not clipped.
pub struct AacDecoder {
    config: AudioConfig,
    layout: Layout,
    channels: Vec<Box<Channel>>,
    filterbank: Filterbank,
    noise: NoiseGen,
    sbr_mode: SbrMode,
    /// SBR state per layout slot, while SBR is on or undecided.
    sbr: Vec<SbrElement>,
    /// Output is stereo through parametric stereo (mono streams only); `None` until decided.
    ps: Option<bool>,
    /// The output format was fixed by the first decoded frame (or by the config).
    decided: bool,
    #[cfg(test)]
    stats: compare_tests::Stats,
}

impl AacDecoder {
    /// From an AudioSpecificConfig, as MP4's esds or Matroska's CodecPrivate holds it.
    pub fn new(config: &[u8]) -> Result<Self, DecodeError> {
        let config = AudioConfig::parse(config)?;
        let layout = Layout::new(&config)?;
        let channels = (0..layout.channels)
            .map(|_| Box::new(Channel { stream: ChannelStream::new(), state: ChannelState::new() }))
            .collect();
        let mono = layout.slots.len() == 1 && layout.slots[0].kind == ElementKind::Sce;
        let sbr_mode = if config.sbr_present {
            let core = config.sample_rate;
            match config.extension_rate {
                Some(r) if r == core => SbrMode::On { downsampled: true },
                Some(r) if r == 2 * core => SbrMode::On { downsampled: false },
                Some(_) => return Err(DecodeError::Unsupported("SBR rate other than one or two times the core rate")),
                None => SbrMode::On { downsampled: false },
            }
        } else {
            SbrMode::Undecided
        };
        let ps = if !mono {
            Some(false)
        } else if config.ps_present {
            Some(true)
        } else if config.ps_signalled {
            Some(false)
        } else if config.sbr_present {
            // PS can start in any frame, so a mono SBR stream is decoded to stereo from the start.
            Some(true)
        } else {
            None
        };
        let mut d = Self {
            config,
            layout,
            channels,
            filterbank: Filterbank::new(),
            noise: NoiseGen::new(),
            sbr_mode,
            sbr: Vec::new(),
            ps,
            decided: false,
            #[cfg(test)]
            stats: Default::default(),
        };
        d.decided = matches!(d.sbr_mode, SbrMode::On { .. }) && d.ps.is_some();
        d.sbr = d.new_sbr_elements();
        Ok(d)
    }

    fn new_sbr_elements(&self) -> Vec<SbrElement> {
        let downsampled = match self.sbr_mode {
            SbrMode::Off => return Vec::new(),
            SbrMode::Undecided => self.config.sample_rate > 24000,
            SbrMode::On { downsampled } => downsampled,
        };
        let ps = self.ps != Some(false);
        let pair = |s: &config::Slot| s.kind == ElementKind::Cpe;
        self.layout.slots.iter().map(|s| SbrElement::new(pair(s), self.config.sample_rate, downsampled, ps)).collect()
    }

    /// Fixes SBR and PS after the first frame that decoded, for streams that do not signal them.
    fn decide_format(&mut self) {
        if self.sbr_mode == SbrMode::Undecided {
            self.sbr_mode = if self.sbr.iter().any(|e| e.seen_data) {
                SbrMode::On { downsampled: self.config.sample_rate > 24000 }
            } else {
                self.sbr.clear();
                SbrMode::Off
            };
        }
        if self.ps.is_none() {
            self.ps = Some(matches!(self.sbr_mode, SbrMode::On { .. }));
        }
        self.decided = true;
    }

    /// Decodes one raw access unit (no ADTS header). Returns interleaved f32 samples in -1..1:
    /// 1024 per channel, or 2048 with SBR (1024 for downsampled SBR).
    pub fn decode(&mut self, frame: &[u8]) -> Result<Vec<f32>, DecodeError> {
        let rate_index = self.config.rate_index;
        let mut br = BitReader::new(frame);
        let mut filled = 0u64;
        let mut last = None;
        loop {
            match br.read(3)? {
                id @ (ID_SCE | ID_LFE) => {
                    br.read(4)?; // element_instance_tag
                    let kind = if id == ID_SCE { ElementKind::Sce } else { ElementKind::Lfe };
                    let (index, slot) = self.layout.take(kind, &mut filled)?;
                    last = Some(index);
                    let cs = &mut self.channels[slot.outs[0]].stream;
                    cs.parse(&mut br, None, rate_index)?;
                    cs.dequantize(rate_index);
                    stereo::fill_noise(cs, rate_index, &mut self.noise, None);
                    #[cfg(test)]
                    self.stats.record_channel(cs);
                }
                ID_CPE => {
                    br.read(4)?;
                    let (index, slot) = self.layout.take(ElementKind::Cpe, &mut filled)?;
                    last = Some(index);
                    self.decode_pair(&mut br, slot.outs)?;
                }
                ID_CCE => return Err(DecodeError::Unsupported("coupling channel element")),
                ID_DSE => skip_data_stream(&mut br)?,
                ID_PCE => {
                    // In-band program config: the layout from the AudioSpecificConfig stays.
                    ProgramConfig::parse(&mut br)?;
                }
                ID_FIL => self.fill(&mut br, last)?,
                _ => break,
            }
        }
        if !self.layout.is_complete(filled) {
            return Err(DecodeError::Invalid("frame is missing channel elements"));
        }

        if !self.decided {
            self.decide_format();
        }

        let n = self.channels.len();
        if self.sbr.is_empty() {
            let mut out = vec![0f32; FRAME_LEN * n];
            for (c, ch) in self.channels.iter_mut().enumerate() {
                let cs = &mut ch.stream;
                tns::apply(&cs.tns, &cs.info, rate_index, &mut cs.spec);
                self.filterbank.synthesize(&cs.info, &cs.spec, &mut ch.state, &mut out[c..], n);
            }
            return Ok(out);
        }

        let mut core = vec![vec![0f32; FRAME_LEN]; n];
        for (ch, buf) in self.channels.iter_mut().zip(&mut core) {
            let cs = &mut ch.stream;
            tns::apply(&cs.tns, &cs.info, rate_index, &mut cs.spec);
            self.filterbank.synthesize(&cs.info, &cs.spec, &mut ch.state, buf, 1);
        }
        let len = self.sbr[0].frame_len();
        let n_out = self.format().1 as usize;
        let mut out = vec![0f32; len * n_out];
        let mut bufs = [vec![0f32; len], vec![0f32; len]];
        for (slot, el) in self.layout.slots.iter().zip(&mut self.sbr) {
            let (inputs, targets): (Vec<&[f32]>, &[usize]) = match slot.kind {
                ElementKind::Cpe => (vec![&core[slot.outs[0]], &core[slot.outs[1]]], &slot.outs),
                _ if n_out == 2 && n == 1 => (vec![&core[0]], &[0, 1]),
                _ => (vec![&core[slot.outs[0]]], &slot.outs[..1]),
            };
            el.process(&inputs, &mut bufs[..targets.len()])?;
            for (buf, &t) in bufs.iter().zip(targets) {
                for (o, &s) in out[t..].iter_mut().step_by(n_out).zip(buf) {
                    *o = s;
                }
            }
        }
        Ok(out)
    }

    /// Reads a fill element; SBR data is handed to the element it follows.
    fn fill(&mut self, br: &mut BitReader, last: Option<usize>) -> Result<(), DecodeError> {
        let mut count = br.read(4)? as usize;
        if count == 15 {
            count = 14 + br.read(8)? as usize;
        }
        let bits = 8 * count;
        if bits >= 4 && br.bits_left() >= bits {
            let mut sub = br.sub_reader(bits);
            let kind = sub.read(4)?;
            if let (EXT_SBR_DATA | EXT_SBR_DATA_CRC, Some(el)) = (kind, last.and_then(|i| self.sbr.get_mut(i))) {
                el.parse(&mut sub, kind == EXT_SBR_DATA_CRC)?;
            }
        }
        br.skip(bits)
    }

    fn decode_pair(&mut self, br: &mut BitReader, outs: [usize; 2]) -> Result<(), DecodeError> {
        let rate_index = self.config.rate_index;
        let common_window = br.read_bit()?;
        let mut ms: MsMask = [[false; ics::MAX_BANDS]; 8];
        let mut shared = None;
        if common_window {
            let info = IcsInfo::parse(br, rate_index)?;
            match br.read(2)? {
                0 => {}
                1 => {
                    for row in &mut ms[..info.num_groups] {
                        for flag in &mut row[..info.max_sfb] {
                            *flag = br.read_bit()?;
                        }
                    }
                }
                2 => ms.iter_mut().for_each(|row| row.fill(true)),
                _ => return Err(DecodeError::Invalid("reserved M/S mode")),
            }
            shared = Some(info);
        }
        let (l, r) = pair_mut(&mut self.channels, outs);
        let (l, r) = (&mut l.stream, &mut r.stream);
        l.parse(br, shared.as_ref(), rate_index)?;
        r.parse(br, shared.as_ref(), rate_index)?;
        l.dequantize(rate_index);
        r.dequantize(rate_index);
        stereo::fill_noise(l, rate_index, &mut self.noise, None);
        if common_window {
            stereo::fill_noise(r, rate_index, &mut self.noise, Some((l, &ms)));
            stereo::apply_ms(l, r, &ms, rate_index);
            stereo::apply_intensity(l, r, &ms, rate_index);
        } else {
            stereo::fill_noise(r, rate_index, &mut self.noise, None);
        }
        #[cfg(test)]
        self.stats.record_pair(l, r, &ms, common_window);
        Ok(())
    }

    /// Sampling rate and channel count of the output.
    ///
    /// With explicit signalling (object type 5 or 29, or the SBR sync extension in the config)
    /// this is final right after [`new`](Self::new): the SBR output rate. A mono stream with SBR
    /// decodes to stereo, because parametric stereo can start in any frame; until it does, both
    /// channels carry the mono signal. Only a config that states PS is absent keeps such a stream
    /// mono. A stream that does not signal SBR (implicit signalling) starts as plain AAC-LC; the
    /// first frame that decodes then settles it, so the rate can double and a mono stream can
    /// become stereo after that first [`decode`](Self::decode). Implicit SBR on a core above
    /// 24 kHz keeps the core rate (downsampled SBR).
    pub fn format(&self) -> (u32 /*rate*/, u16 /*channels*/) {
        let rate = match self.sbr_mode {
            SbrMode::On { downsampled: false } => 2 * self.config.sample_rate,
            _ => self.config.sample_rate,
        };
        let channels = if self.ps == Some(true) { 2 } else { self.layout.channels };
        (rate, channels as u16)
    }

    /// Forgets the overlap, SBR and PS state, for a seek.
    pub fn reset(&mut self) {
        for ch in &mut self.channels {
            ch.state = ChannelState::new();
        }
        self.noise = NoiseGen::new();
        self.sbr.iter_mut().for_each(SbrElement::reset);
    }
}

fn pair_mut(v: &mut [Box<Channel>], [a, b]: [usize; 2]) -> (&mut Channel, &mut Channel) {
    if a < b {
        let (x, y) = v.split_at_mut(b);
        (&mut x[a], &mut y[0])
    } else {
        let (x, y) = v.split_at_mut(a);
        (&mut y[0], &mut x[b])
    }
}

fn skip_data_stream(br: &mut BitReader) -> Result<(), DecodeError> {
    br.read(4)?; // element_instance_tag
    let align = br.read_bit()?;
    let mut count = br.read(8)? as usize;
    if count == 255 {
        count += br.read(8)? as usize;
    }
    if align {
        br.byte_align();
    }
    br.skip(8 * count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_unsupported_configs() {
        assert!(matches!(AacDecoder::new(&[0x0a, 0x10]), Err(DecodeError::Unsupported(_)))); // Main
        assert!(AacDecoder::new(&[]).is_err());
        let d = AacDecoder::new(&[0x11, 0x90]).unwrap();
        assert_eq!(d.format(), (48000, 2));
        // SBR at a rate that is neither the core rate nor twice it.
        assert!(matches!(AacDecoder::new(&[0x2b, 0x91, 0x88, 0x00]), Err(DecodeError::Unsupported(_))));
        // Explicit SBR: 22.05 kHz mono core, 44.1 kHz output; with PS, stereo.
        assert_eq!(AacDecoder::new(&[0x2b, 0x8a, 0x08, 0x00]).unwrap().format(), (44100, 2));
        assert_eq!(AacDecoder::new(&[0xeb, 0x8a, 0x08, 0x00]).unwrap().format(), (44100, 2));
        // Implicit signalling starts as plain AAC-LC.
        assert_eq!(AacDecoder::new(&[0x13, 0x88]).unwrap().format(), (22050, 1));
    }

    #[test]
    fn silent_frames_decode_to_silence() {
        // CPE without common window, two empty channels (max_sfb 0), then END.
        let mut bits = String::from("001" /*CPE*/);
        bits += "0000"; // tag
        bits += "0"; // common_window
        for _ in 0..2 {
            bits += "01100100"; // global gain
            bits += "0" /*reserved*/;
            bits += "00" /*only long*/;
            bits += "0" /*sine*/;
            bits += "000000" /*max_sfb*/;
            bits += "0" /*no prediction*/;
            bits += "000"; // pulse, tns, gain control
        }
        bits += "111";
        while bits.len() % 8 != 0 {
            bits.push('0');
        }
        let frame: Vec<u8> =
            bits.as_bytes().chunks(8).map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 2).unwrap()).collect();
        let mut d = AacDecoder::new(&[0x11, 0x90]).unwrap();
        let out = d.decode(&frame).unwrap();
        assert_eq!(out.len(), 2048);
        assert!(out.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn random_payloads_do_not_panic() {
        let mut seed = 0x1234_5678u32;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        // LC, then explicit SBR, explicit PS, the SBR sync extension and implicit mono.
        let configs: [&[u8]; 8] = [
            &[0x11, 0x88],
            &[0x11, 0x90],
            &[0x11, 0xb0],
            &[0x13, 0x08],
            &[0x2b, 0x8a, 0x08, 0x00],
            &[0xeb, 0x8a, 0x08, 0x00],
            &[0x13, 0x88, 0x56, 0xe5, 0xa0],
            &[0x13, 0x88],
        ];
        let mut decoded = 0;
        for i in 0..40_000 {
            let mut d = AacDecoder::new(configs[i % configs.len()]).unwrap();
            let len = (next() % 700) as usize;
            let mut frame: Vec<u8> = (0..len).map(|_| next() as u8).collect();
            // Steer some frames to a channel element so the deeper parsers run.
            if let Some(b) = frame.first_mut() {
                *b = match i % 4 {
                    0 => (*b & 0x1f) | (ID_SCE as u8) << 5,
                    1 => (*b & 0x1f) | (ID_CPE as u8) << 5,
                    _ => *b,
                };
            }
            for _ in 0..2 {
                if d.decode(&frame).is_ok() {
                    decoded += 1;
                }
            }
            // Random configurations too.
            let cfg: Vec<u8> = (0..(next() % 12)).map(|_| next() as u8).collect();
            if let Ok(mut d) = AacDecoder::new(&cfg) {
                let _ = d.decode(&frame);
            }
        }
        // Not a requirement, but shows how far random data gets.
        eprintln!("random frames that decoded: {decoded}");
    }
}
