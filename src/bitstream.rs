//! Encoder output to MP4 samples: H.264/HEVC Annex B start codes become length
//! prefixes, AV1 loses its temporal delimiters. Also builds the decoder
//! configuration records (`avcC`, `hvcC`, `av1C`).

use crate::VideoCodec;

/// NAL units of an Annex B stream, without their start codes.
pub(crate) fn nal_units(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut rest = match find_start(data, 0) {
        Some((_, payload)) => &data[payload..],
        None => &[][..],
    };
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let (nal, next) = match find_start(rest, 0) {
            Some((code, payload)) => (&rest[..code], &rest[payload..]),
            None => (rest, &[][..]),
        };
        rest = next;
        // A 4-byte start code leaves its leading zero on the previous unit.
        let end = nal.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        Some(&nal[..end])
    })
    .filter(|nal| !nal.is_empty())
}

/// `(start code offset, payload offset)` of the next `00 00 01`.
pub(crate) fn find_start(data: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    while i + 3 <= data.len() {
        if data[i + 2] > 1 {
            i += 3;
        } else if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            return Some((i, i + 3));
        } else {
            i += 1;
        }
    }
    None
}

#[derive(Default, Clone)]
pub(crate) struct ParameterSets {
    pub vps: Vec<u8>,
    pub sps: Vec<u8>,
    pub pps: Vec<u8>,
    /// AV1 sequence header OBU, header and size included.
    pub av1_seq: Vec<u8>,
    /// The real frame size, written into AV1 sequence headers.
    pub av1_size: Option<(u32, u32)>,
}

enum Kind {
    Vps,
    Sps,
    Pps,
    Delimiter,
    Other,
}

fn kind(codec: VideoCodec, nal: &[u8]) -> Kind {
    match codec {
        VideoCodec::H264 => match nal[0] & 0x1f {
            7 => Kind::Sps,
            8 => Kind::Pps,
            9 => Kind::Delimiter,
            _ => Kind::Other,
        },
        VideoCodec::Hevc => match (nal[0] >> 1) & 0x3f {
            32 => Kind::Vps,
            33 => Kind::Sps,
            34 => Kind::Pps,
            35 => Kind::Delimiter,
            _ => Kind::Other,
        },
        VideoCodec::Av1
        | VideoCodec::Vp9
        | VideoCodec::Vp8
        | VideoCodec::Mpeg2
        | VideoCodec::ProRes
        | VideoCodec::Mjpeg => Kind::Other,
    }
}

/// Rewrites one encoded frame as an MP4 sample into `out`. Parameter sets go
/// to `sets` instead, since they live in the sample description.
pub(crate) fn to_sample(codec: VideoCodec, data: &[u8], sets: &mut ParameterSets, out: &mut Vec<u8>) {
    out.clear();
    out.reserve(data.len());
    if codec == VideoCodec::Av1 {
        return av1_sample(data, sets, out);
    }
    // VP8, VP9, MPEG-2, ProRes and Motion JPEG frames are their own samples.
    if matches!(codec, VideoCodec::Vp9 | VideoCodec::Vp8 | VideoCodec::Mpeg2 | VideoCodec::ProRes | VideoCodec::Mjpeg) {
        return out.extend_from_slice(data);
    }
    for nal in nal_units(data) {
        match kind(codec, nal) {
            Kind::Vps => replace(&mut sets.vps, nal),
            Kind::Sps => replace(&mut sets.sps, nal),
            Kind::Pps => replace(&mut sets.pps, nal),
            Kind::Delimiter => {}
            Kind::Other => {
                out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                out.extend_from_slice(nal);
            }
        }
    }
}

fn replace(slot: &mut Vec<u8>, nal: &[u8]) {
    slot.clear();
    slot.extend_from_slice(nal);
}

/// The NAL payload with emulation prevention bytes removed.
pub(crate) fn rbsp(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(nal.len());
    let mut zeros = 0;
    for &b in nal {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

pub(crate) struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bits<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(crate) fn bit(&mut self) -> Option<u32> {
        let byte = *self.data.get(self.pos / 8)?;
        let bit = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Some(bit as u32)
    }

    pub(crate) fn bits(&mut self, n: u32) -> Option<u64> {
        let mut value = 0u64;
        for _ in 0..n {
            value = (value << 1) | self.bit()? as u64;
        }
        Some(value)
    }

    pub(crate) fn skip(&mut self, n: usize) {
        self.pos += n;
    }

    /// Bits read so far.
    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    /// Exp-Golomb signed.
    pub(crate) fn se(&mut self) -> Option<i32> {
        let code = self.ue()? as i64;
        Some(if code & 1 == 1 { (code + 1) / 2 } else { -code / 2 } as i32)
    }

    /// Exp-Golomb unsigned.
    pub(crate) fn ue(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 31 {
                return None;
            }
        }
        Some(((1u64 << zeros) - 1 + self.bits(zeros)?) as u32)
    }

    /// `ue`, refused past `max`, the most the syntax element allows.
    pub(crate) fn ue_max(&mut self, max: u32) -> Option<u32> {
        self.ue().filter(|&v| v <= max)
    }
}

/// What the start of an H.264 or HEVC VUI says about the picture, with
/// colours as ITU-T H.273 numbers them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Signal {
    pub sample_aspect: (u32, u32),
    pub full_range: bool,
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
}

impl Default for Signal {
    fn default() -> Self {
        Self { sample_aspect: (1, 1), full_range: false, primaries: 2, transfer: 2, matrix: 2 }
    }
}

/// Reads the aspect ratio, overscan and video signal parts that open an
/// H.264 and an HEVC VUI.
pub(crate) fn signal(b: &mut Bits) -> Option<Signal> {
    const RATIOS: [(u32, u32); 17] = [
        (0, 0), (1, 1), (12, 11), (10, 11), (16, 11), (40, 33), (24, 11), (20, 11), (32, 11), (80, 33), (18, 11), (15, 11),
        (64, 33), (160, 99), (4, 3), (3, 2), (2, 1),
    ];
    let mut signal = Signal::default();
    if b.bit()? == 1 {
        let idc = b.bits(8)? as usize;
        signal.sample_aspect = if idc == 255 {
            (b.bits(16)? as u32, b.bits(16)? as u32)
        } else {
            RATIOS.get(idc).copied().unwrap_or((1, 1))
        };
        if signal.sample_aspect.0 == 0 || signal.sample_aspect.1 == 0 {
            signal.sample_aspect = (1, 1);
        }
    }
    if b.bit()? == 1 {
        b.skip(1);
    }
    if b.bit()? == 1 {
        b.skip(3);
        signal.full_range = b.bit()? == 1;
        if b.bit()? == 1 {
            signal.primaries = b.bits(8)? as u8;
            signal.transfer = b.bits(8)? as u8;
            signal.matrix = b.bits(8)? as u8;
        }
    }
    Some(signal)
}

/// `avcC` box payload.
pub(crate) fn avcc(sets: &ParameterSets) -> Option<Vec<u8>> {
    let (sps, pps) = (&sets.sps, &sets.pps);
    if sps.len() < 4 || pps.is_empty() {
        return None;
    }
    let (profile, compat, level) = (sps[1], sps[2], sps[3]);
    let mut out = vec![1, profile, compat, level, 0xff, 0xe1];
    out.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    out.extend_from_slice(sps);
    out.push(1);
    out.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    out.extend_from_slice(pps);
    // High profiles carry chroma format and bit depth too.
    if matches!(profile, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
        let data = rbsp(&sps[1..]);
        let mut bits = Bits::new(&data);
        bits.skip(24);
        bits.ue()?;
        let chroma = bits.ue()?;
        if chroma == 3 {
            bits.skip(1);
        }
        let (luma, chroma_depth) = (bits.ue()?, bits.ue()?);
        out.extend_from_slice(&[0xfc | chroma as u8, 0xf8 | luma as u8, 0xf8 | chroma_depth as u8, 0]);
    }
    Some(out)
}

/// `hvcC` box payload.
pub(crate) fn hvcc(sets: &ParameterSets) -> Option<Vec<u8>> {
    let (vps, sps, pps) = (&sets.vps, &sets.sps, &sets.pps);
    if vps.is_empty() || sps.len() < 3 || pps.is_empty() {
        return None;
    }
    let data = rbsp(&sps[2..]);
    let mut bits = Bits::new(&data);
    bits.skip(4);
    let max_sub_layers = bits.bits(3)? as u32;
    let temporal_nesting = bits.bit()?;
    // profile_tier_level: 2+1+5 bits, 32 compatibility flags, 48 constraint flags, level.
    let ptl_start = bits.pos / 8;
    let profile_byte = bits.bits(8)? as u8;
    let compat = bits.bits(32)? as u32;
    let constraint = bits.bits(48)?;
    let level = bits.bits(8)? as u8;
    debug_assert_eq!(ptl_start, 1);
    let mut profile_present = [false; 8];
    let mut level_present = [false; 8];
    for i in 0..max_sub_layers as usize {
        profile_present[i] = bits.bit()? == 1;
        level_present[i] = bits.bit()? == 1;
    }
    if max_sub_layers > 0 {
        bits.skip(2 * (8 - max_sub_layers as usize));
    }
    for i in 0..max_sub_layers as usize {
        if profile_present[i] {
            bits.skip(88);
        }
        if level_present[i] {
            bits.skip(8);
        }
    }
    bits.ue()?;
    let chroma = bits.ue()?;
    if chroma == 3 {
        bits.skip(1);
    }
    bits.ue()?;
    bits.ue()?;
    if bits.bit()? == 1 {
        for _ in 0..4 {
            bits.ue()?;
        }
    }
    let (luma, chroma_depth) = (bits.ue()?, bits.ue()?);

    let mut out = vec![1, profile_byte];
    out.extend_from_slice(&compat.to_be_bytes());
    out.extend_from_slice(&constraint.to_be_bytes()[2..]);
    out.push(level);
    out.extend_from_slice(&[0xf0, 0x00, 0xfc, 0xfc | chroma as u8, 0xf8 | luma as u8, 0xf8 | chroma_depth as u8, 0, 0]);
    out.push(((max_sub_layers as u8 + 1) << 3) | ((temporal_nesting as u8) << 2) | 3);
    out.push(3);
    for (nal_type, nal) in [(32u8, vps), (33, sps), (34, pps)] {
        out.push(0x80 | nal_type);
        out.extend_from_slice(&1u16.to_be_bytes());
        out.extend_from_slice(&(nal.len() as u16).to_be_bytes());
        out.extend_from_slice(nal);
    }
    Some(out)
}

const OBU_SEQUENCE_HEADER: u8 = 1;
const OBU_TEMPORAL_DELIMITER: u8 = 2;
const OBU_PADDING: u8 = 15;

/// One OBU: its type, header bytes (without the size field) and payload.
struct Obu<'a> {
    kind: u8,
    header: &'a [u8],
    payload: &'a [u8],
}

fn leb128(data: &[u8]) -> Option<(u64, usize)> {
    let mut value = 0u64;
    for (i, &byte) in data.iter().take(8).enumerate() {
        value |= ((byte & 0x7f) as u64) << (i * 7);
        if byte & 0x80 == 0 {
            return Some((value, i + 1));
        }
    }
    None
}

fn push_leb128(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// OBUs of a low-overhead AV1 stream.
fn obus(mut data: &[u8]) -> impl Iterator<Item = Obu<'_>> {
    std::iter::from_fn(move || {
        let first = *data.first()?;
        let header_len = if first & 0x04 != 0 { 2 } else { 1 };
        let header = data.get(..header_len)?;
        let (size, size_len) = if first & 0x02 != 0 {
            leb128(&data[header_len..])?
        } else {
            ((data.len() - header_len) as u64, 0)
        };
        let start = header_len + size_len;
        let payload = data.get(start..start + size as usize)?;
        data = &data[start + size as usize..];
        Some(Obu { kind: (first >> 3) & 0x0f, header, payload })
    })
}

/// Writes an OBU with its size field set.
fn push_obu(out: &mut Vec<u8>, obu: &Obu) {
    out.push(obu.header[0] | 0x02);
    out.extend_from_slice(&obu.header[1..]);
    push_leb128(out, obu.payload.len() as u64);
    out.extend_from_slice(obu.payload);
}

/// Drops temporal delimiters and padding, which MP4 samples leave out.
fn av1_sample(data: &[u8], sets: &mut ParameterSets, out: &mut Vec<u8>) {
    for obu in obus(data) {
        match obu.kind {
            OBU_TEMPORAL_DELIMITER | OBU_PADDING => {}
            kind => {
                let start = out.len();
                if kind == OBU_SEQUENCE_HEADER {
                    // Some encoders announce an aligned maximum size (1920x1088 for
                    // 1904x1042) and override it in every frame; tools read the maximum.
                    let mut payload = obu.payload.to_vec();
                    if let Some((width, height)) = sets.av1_size {
                        set_max_size(&mut payload, width, height);
                    }
                    push_obu(out, &Obu { payload: &payload, ..obu });
                    replace(&mut sets.av1_seq, &out[start..]);
                } else {
                    push_obu(out, &obu);
                }
            }
        }
    }
}

/// What `av1C` repeats from the sequence header.
#[derive(Debug, PartialEq, Eq)]
struct SequenceHeader {
    profile: u8,
    level: u8,
    tier: u8,
    high_bitdepth: bool,
    twelve_bit: bool,
    monochrome: bool,
    subsampling: (bool, bool),
    chroma_position: u8,
    /// Bit offset and widths of `max_frame_width_minus_1` and `max_frame_height_minus_1`.
    max_size: (usize, u32, u32),
    signal: Signal,
}

/// Rewrites the maximum frame size in place when it fits the field widths.
fn set_max_size(payload: &mut [u8], width: u32, height: u32) {
    let Some(h) = sequence_header(payload) else { return };
    let (at, width_bits, height_bits) = h.max_size;
    let (w, h) = (width.saturating_sub(1) as u64, height.saturating_sub(1) as u64);
    if w >> width_bits != 0 || h >> height_bits != 0 {
        return;
    }
    let mut write = |pos: usize, bits: u32, value: u64| {
        for i in 0..bits as usize {
            let bit = (value >> (bits as usize - 1 - i)) & 1;
            let (byte, shift) = ((pos + i) / 8, 7 - (pos + i) % 8);
            payload[byte] = (payload[byte] & !(1 << shift)) | ((bit as u8) << shift);
        }
    };
    write(at, width_bits, w);
    write(at + width_bits as usize, height_bits, h);
}

fn sequence_header(payload: &[u8]) -> Option<SequenceHeader> {
    let mut b = Bits::new(payload);
    let profile = b.bits(3)? as u8;
    let _still_picture = b.bit()?;
    let reduced = b.bit()? == 1;
    let (level, tier);
    if reduced {
        level = b.bits(5)? as u8;
        tier = 0;
    } else {
        let mut decoder_model = false;
        let mut delay_len = 0;
        if b.bit()? == 1 {
            // timing_info
            b.skip(64);
            if b.bit()? == 1 {
                uvlc(&mut b)?;
            }
            decoder_model = b.bit()? == 1;
            if decoder_model {
                delay_len = b.bits(5)? as u32 + 1;
                b.skip(32 + 5 + 5);
            }
        }
        let initial_delay = b.bit()? == 1;
        let points = b.bits(5)? + 1;
        let (mut first_level, mut first_tier) = (0, 0);
        for i in 0..points {
            b.skip(12);
            let level = b.bits(5)? as u8;
            let tier = if level > 7 { b.bit()? as u8 } else { 0 };
            if decoder_model && b.bit()? == 1 {
                b.skip(2 * delay_len as usize + 1);
            }
            if initial_delay && b.bit()? == 1 {
                b.skip(4);
            }
            if i == 0 {
                (first_level, first_tier) = (level, tier);
            }
        }
        (level, tier) = (first_level, first_tier);
    }
    let width_bits = b.bits(4)? as u32 + 1;
    let height_bits = b.bits(4)? as u32 + 1;
    let max_size = (b.pos, width_bits, height_bits);
    b.skip((width_bits + height_bits) as usize);
    // The field must be inside the payload to be rewritten.
    if b.pos > payload.len() * 8 {
        return None;
    }
    if !reduced && b.bit()? == 1 {
        b.skip(4 + 3);
    }
    // 128x128 superblocks, filter intra, intra edge filter.
    b.skip(3);
    if !reduced {
        // interintra, masked compound, warped motion, dual filter.
        b.skip(4);
        let order_hint = b.bit()? == 1;
        if order_hint {
            b.skip(2);
        }
        let force_screen_content = if b.bit()? == 1 { 2 } else { b.bit()? };
        if force_screen_content > 0 && b.bit()? == 0 {
            b.skip(1);
        }
        if order_hint {
            b.skip(3);
        }
    }
    // superres, cdef, restoration.
    b.skip(3);
    let high_bitdepth = b.bit()? == 1;
    let twelve_bit = profile == 2 && high_bitdepth && b.bit()? == 1;
    let monochrome = profile != 1 && b.bit()? == 1;
    let (mut primaries, mut transfer, mut matrix) = (2, 2, 2);
    if b.bit()? == 1 {
        primaries = b.bits(8)?;
        transfer = b.bits(8)?;
        matrix = b.bits(8)?;
    }
    let (mut subsampling, mut chroma_position) = ((true, true), 0);
    let full_range;
    if monochrome {
        full_range = b.bit()? == 1;
    } else if primaries == 1 && transfer == 13 && matrix == 0 {
        full_range = true;
        subsampling = (false, false);
    } else {
        full_range = b.bit()? == 1;
        subsampling = match profile {
            0 => (true, true),
            1 => (false, false),
            _ if twelve_bit => {
                let x = b.bit()? == 1;
                (x, x && b.bit()? == 1)
            }
            _ => (true, false),
        };
        if subsampling == (true, true) {
            chroma_position = b.bits(2)? as u8;
        }
    }
    Some(SequenceHeader {
        profile,
        level,
        tier,
        high_bitdepth,
        twelve_bit,
        monochrome,
        subsampling,
        chroma_position,
        max_size,
        signal: Signal { sample_aspect: (1, 1), full_range, primaries: primaries as u8, transfer: transfer as u8, matrix: matrix as u8 },
    })
}

/// The colours the first AV1 sequence header in `data` gives.
#[cfg(any(windows, target_os = "linux"))]
pub(crate) fn av1_signal(data: &[u8]) -> Option<Signal> {
    obus(data).find(|o| o.kind == 1).and_then(|o| sequence_header(o.payload)).map(|h| h.signal)
}

/// Whether an AV1 temporal unit holds a key frame, where decoding can start.
#[cfg(target_os = "linux")]
pub(crate) fn av1_key(data: &[u8]) -> bool {
    const FRAME_HEADER: u8 = 3;
    const FRAME: u8 = 6;
    // A reduced still picture header leaves out the frame type: every frame is a key frame.
    let mut still = false;
    obus(data).any(|o| match o.kind {
        OBU_SEQUENCE_HEADER => {
            still = o.payload.first().is_some_and(|b| b & 0x08 != 0);
            false
        }
        // show_existing_frame 0, frame_type KEY_FRAME.
        FRAME_HEADER | FRAME => still || o.payload.first().is_some_and(|b| b & 0xe0 == 0),
        _ => false,
    })
}

/// The bit depth, colours and largest frame size the first AV1 sequence
/// header in `data` gives.
pub(crate) fn av1_format(data: &[u8]) -> Option<(u8, Signal, (u32, u32))> {
    let obu = obus(data).find(|o| o.kind == OBU_SEQUENCE_HEADER)?;
    let h = sequence_header(obu.payload)?;
    let (at, width_bits, height_bits) = h.max_size;
    let mut b = Bits::new(obu.payload);
    b.skip(at);
    let size = (b.bits(width_bits)? as u32 + 1, b.bits(height_bits)? as u32 + 1);
    let depth = if h.twelve_bit { 12 } else if h.high_bitdepth { 10 } else { 8 };
    Some((depth, h.signal, size))
}

fn uvlc(b: &mut Bits) -> Option<u64> {
    let mut zeros = 0;
    while b.bit()? == 0 {
        zeros += 1;
        if zeros >= 32 {
            return Some(u32::MAX as u64);
        }
    }
    Some(b.bits(zeros)? + (1 << zeros) - 1)
}

/// `vpcC` box payload, version and flags included, for 8-bit 4:2:0 VP8, or
/// VP9 profile 0, in BT.709 limited range.
pub(crate) fn vpcc(width: u32, height: u32, fps: u32) -> Vec<u8> {
    // Levels by their largest picture and luma samples per second.
    const LEVELS: [(u8, u64, u64); 14] = [
        (10, 36_864, 829_440),
        (11, 73_728, 2_764_800),
        (20, 122_880, 4_608_000),
        (21, 245_760, 9_216_000),
        (30, 552_960, 20_736_000),
        (31, 983_040, 36_864_000),
        (40, 2_228_224, 83_558_400),
        (41, 2_228_224, 160_432_128),
        (50, 8_912_896, 311_951_360),
        (51, 8_912_896, 588_251_136),
        (52, 8_912_896, 1_176_502_272),
        (60, 35_651_584, 1_176_502_272),
        (61, 35_651_584, 2_353_004_544),
        (62, 35_651_584, 4_706_009_088),
    ];
    let size = width as u64 * height as u64;
    let rate = size * fps.max(1) as u64;
    let level = LEVELS.iter().find(|l| size <= l.1 && rate <= l.2).map_or(62, |l| l.0);
    // Bit depth 8, 4:2:0 with chroma between the luma rows, limited range;
    // BT.709 primaries, transfer and matrix; no initialization data.
    vec![1, 0, 0, 0, 0, level, 8 << 4, 1, 1, 1, 0, 0]
}

/// The profile and bit depth a VP8 or VP9 keyframe's header gives.
pub(crate) fn vp_format(codec: VideoCodec, frame: &[u8]) -> Option<(u8, u8)> {
    let first = *frame.first()?;
    if codec == VideoCodec::Vp8 {
        // The frame tag: a keyframe bit of 0, then the version.
        return (first & 1 == 0).then_some((first >> 1 & 7, 8));
    }
    let bit = |at: usize| frame.get(at / 8).map(|b| b >> (7 - at % 8) & 1);
    if first >> 6 != 2 {
        return None;
    }
    let profile = (first >> 5 & 1) | (first >> 4 & 1) << 1;
    let at = 4 + (profile == 3) as usize;
    // Shown as is, or not a keyframe: no colour settings follow.
    if bit(at)? == 1 || bit(at + 1)? == 1 {
        return None;
    }
    // Past the show and error resilient flags and the sync code.
    let depth = match profile {
        0 | 1 => 8,
        _ if bit(at + 4 + 24)? == 1 => 12,
        _ => 10,
    };
    Some((profile, depth))
}

/// `av1C` box payload.
pub(crate) fn av1c(sets: &ParameterSets) -> Option<Vec<u8>> {
    let obu = obus(&sets.av1_seq).next()?;
    let h = sequence_header(obu.payload)?;
    let flags = (h.tier << 7)
        | ((h.high_bitdepth as u8) << 6)
        | ((h.twelve_bit as u8) << 5)
        | ((h.monochrome as u8) << 4)
        | ((h.subsampling.0 as u8) << 3)
        | ((h.subsampling.1 as u8) << 2)
        | h.chroma_position;
    let mut out = vec![0x81, (h.profile << 5) | h.level, flags, 0];
    out.extend_from_slice(&sets.av1_seq);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sequence header from a hardware AV1 encoder: 8-bit 4:2:0, level 4.1, max 1920x1088.
    const AV1_SEQ: [u8; 17] =
        [0x0a, 0x0f, 0x00, 0x00, 0x00, 0x4e, 0xab, 0xbf, 0xc3, 0xfe, 0x00, 0x10, 0xcc, 0x80, 0x80, 0x80, 0x82];

    fn max_size(payload: &[u8]) -> (u64, u64) {
        let (at, wb, hb) = sequence_header(payload).unwrap().max_size;
        let mut bits = Bits::new(payload);
        bits.skip(at);
        (bits.bits(wb).unwrap() + 1, bits.bits(hb).unwrap() + 1)
    }

    #[test]
    fn parses_an_av1_sequence_header() {
        let h = sequence_header(&AV1_SEQ[2..]).unwrap();
        assert_eq!((h.profile, h.level, h.high_bitdepth, h.monochrome), (0, 9, false, false));
        assert_eq!(h.subsampling, (true, true));
        assert_eq!(max_size(&AV1_SEQ[2..]), (1920, 1088));
    }

    #[test]
    fn av1_samples_drop_delimiters_and_carry_the_real_size() {
        let mut data = vec![0x12, 0x00];
        data.extend_from_slice(&AV1_SEQ);
        // A frame OBU without a size field.
        data.extend_from_slice(&[0x30, 0xab, 0xcd]);
        let mut sets = ParameterSets { av1_size: Some((1904, 1042)), ..Default::default() };
        let mut out = Vec::new();
        to_sample(VideoCodec::Av1, &data, &mut sets, &mut out);
        assert_eq!(out.len(), AV1_SEQ.len() + 4);
        assert_eq!(&out[AV1_SEQ.len()..], [0x32, 0x02, 0xab, 0xcd]);
        assert_eq!(sets.av1_seq, out[..AV1_SEQ.len()]);
        assert_eq!(max_size(&sets.av1_seq[2..]), (1904, 1042));
        let config = av1c(&sets).unwrap();
        assert_eq!(config[..3], [0x81, 0x09, 0x8c]);
        assert_eq!(config[4..], sets.av1_seq);
    }

    #[test]
    fn leb128_round_trips() {
        for value in [0u64, 1, 127, 128, 300, 1 << 20] {
            let mut out = Vec::new();
            push_leb128(&mut out, value);
            assert_eq!(leb128(&out), Some((value, out.len())));
        }
    }

    #[test]
    fn splits_three_and_four_byte_start_codes() {
        let data = [0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 0, 0, 0, 1, 0x65, 4, 5];
        let units: Vec<&[u8]> = nal_units(&data).collect();
        assert_eq!(units, vec![&[0x67, 1, 2][..], &[0x68, 3][..], &[0x65, 4, 5][..]]);
    }

    #[test]
    fn moves_parameter_sets_out_of_the_sample() {
        let data = [0, 0, 0, 1, 0x09, 0xf0, 0, 0, 0, 1, 0x67, 0x64, 0, 0x2a, 0, 0, 1, 0x68, 0xee, 0, 0, 1, 0x65, 0x88];
        let (mut sets, mut out) = (ParameterSets::default(), Vec::new());
        to_sample(VideoCodec::H264, &data, &mut sets, &mut out);
        assert_eq!(sets.sps, [0x67, 0x64, 0, 0x2a]);
        assert_eq!(sets.pps, [0x68, 0xee]);
        assert_eq!(out, [0, 0, 0, 2, 0x65, 0x88]);
    }

    #[test]
    fn removes_emulation_prevention() {
        assert_eq!(rbsp(&[0, 0, 3, 1, 0, 0, 3, 0]), [0, 0, 1, 0, 0, 0]);
    }

    #[test]
    fn reads_exp_golomb() {
        // 1, 010, 011, 00100 -> 0, 1, 2, 3
        let data = [0b1010_0110, 0b0100_0000];
        let mut bits = Bits::new(&data);
        assert_eq!((bits.ue(), bits.ue(), bits.ue(), bits.ue()), (Some(0), Some(1), Some(2), Some(3)));
    }
}
