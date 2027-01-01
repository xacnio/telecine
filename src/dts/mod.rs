//! DTS Coherent Acoustics core decoding after ETSI TS 102 114: the frame
//! and audio headers, Huffman, block and plain coded subband samples with
//! their transients and scale factors, joint intensity and sum/difference
//! coding, the 32-band interpolation filter banks, the LFE channel and the
//! 6.1 channel extension (XCh). Streams in 14-bit words or little endian
//! order are packed first. The annex's vector tables for ADPCM prediction
//! and high frequency subbands aren't published, so a frame that uses
//! either is refused rather than decoded wrong. Of DTS-HD only the
//! core is decoded; the 96 kHz, XBR, XXCH, lossless and LBR extensions are
//! left out, and so is dynamic range compression.

// Index loops follow the syntax of the specification.
#![allow(clippy::needless_range_loop)]

use std::borrow::Cow;
use std::f64::consts::PI;
use std::sync::OnceLock;

use crate::ac3::{output, Place};

mod tables;
use tables::*;

/// A frame that doesn't parse.
#[derive(Debug)]
pub(crate) struct Broken;

/// Why a frame isn't decoded.
#[derive(Debug)]
pub(crate) enum Fault {
    Broken,
    /// The frame uses this tool, whose tables annex D.10 leaves out.
    Unpublished(&'static str),
}

impl From<Broken> for Fault {
    fn from(_: Broken) -> Self {
        Self::Broken
    }
}

const SYNC: u32 = 0x7ffe_8001;
/// The extension substream of DTS-HD.
const SYNC_HD: u32 = 0x6458_2025;
const SYNC_XCH: u32 = 0x5a5a_5a5a;

/// Core sample rates by `SFREQ`.
const RATES: [u32; 16] = [0, 8000, 16000, 32000, 0, 0, 11025, 22050, 44100, 0, 0, 12000, 24000, 48000, 0, 0];

/// Primary channels by `AMODE`, up to five.
const CHANNELS: [usize; 10] = [1, 2, 2, 2, 2, 3, 3, 4, 4, 5];

/// How a stream stores its bits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Packing {
    /// 16-bit words, big endian: the form decoded.
    Big,
    Little,
    /// 14 bits in each 16-bit word, big endian.
    Big14,
    Little14,
}

impl Packing {
    /// The packing whose sync word starts `data`.
    pub fn of(data: &[u8]) -> Option<Self> {
        match data.get(..6)? {
            [0x7f, 0xfe, 0x80, 0x01, ..] => Some(Self::Big),
            [0xfe, 0x7f, 0x01, 0x80, ..] => Some(Self::Little),
            [0x1f, 0xff, 0xe8, 0x00, 0x07, b] if b & 0xf0 == 0xf0 => Some(Self::Big14),
            [0xff, 0x1f, 0x00, 0xe8, b, 0x07] if b & 0xf0 == 0xf0 => Some(Self::Little14),
            _ => None,
        }
    }

    /// `data` as 16-bit big endian words; 14-bit words are packed tight.
    pub fn pack(self, data: &[u8]) -> Cow<'_, [u8]> {
        let word = |i: usize| match self {
            Self::Big | Self::Big14 => u16::from_be_bytes([data[2 * i], data[2 * i + 1]]),
            Self::Little | Self::Little14 => u16::from_le_bytes([data[2 * i], data[2 * i + 1]]),
        };
        let words = data.len() / 2;
        match self {
            Self::Big => Cow::Borrowed(data),
            Self::Little => Cow::Owned((0..words).flat_map(|i| word(i).to_be_bytes()).collect()),
            Self::Big14 | Self::Little14 => {
                let mut out = Vec::with_capacity(words * 14 / 8 + 1);
                let (mut acc, mut bits) = (0u32, 0);
                for i in 0..words {
                    acc = acc << 14 | (word(i) & 0x3fff) as u32;
                    bits += 14;
                    while bits >= 8 {
                        bits -= 8;
                        out.push((acc >> bits) as u8);
                    }
                }
                Cow::Owned(out)
            }
        }
    }

    /// Bytes stored for `packed` bytes of the stream.
    pub fn stored(self, packed: usize) -> usize {
        match self {
            Self::Big | Self::Little => packed,
            Self::Big14 | Self::Little14 => (8 * packed).div_ceil(14) * 2,
        }
    }
}

/// What a core frame header tells.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Header {
    /// Bytes of the frame, core and extensions, packed.
    pub size: usize,
    /// Blocks of 32 samples.
    pub blocks: usize,
    pub rate: u32,
    pub amode: u8,
    /// 0 without an LFE channel, else 1 for 128 times and 2 for 64 times
    /// interpolation.
    pub lff: u8,
    /// The extension in the core frame, if any: 0 XCh, 2 X96, 6 XXCH.
    pub extension: Option<u8>,
}

impl Header {
    /// The header of the core frame `data` starts, packed.
    pub fn parse(data: &[u8]) -> Option<Self> {
        let mut r = Bits::new(data.get(..16)?);
        if r.get(32) != SYNC {
            return None;
        }
        r.skip(1 + 5 + 1);
        let blocks = r.get(7) as usize + 1;
        let size = r.get(14) as usize + 1;
        let amode = r.get(6) as u8;
        let rate = RATES[r.get(4) as usize];
        r.skip(5 + 1 + 1 + 1 + 1 + 1);
        let id = r.get(3) as u8;
        let ext = r.flag();
        r.skip(1);
        let lff = r.get(2) as u8;
        if blocks < 6 || size < 96 || amode > 9 || rate == 0 || lff == 3 {
            return None;
        }
        Some(Self { size, blocks, rate, amode, lff, extension: ext.then_some(id) })
    }

    /// Where the decoded channels play: the primary ones, the LFE, then
    /// the centre surround of XCh.
    fn places(&self, xch: bool) -> Vec<Place> {
        use Place::*;
        let mut places = match self.amode {
            0 => vec![C],
            1..=4 => vec![L, R],
            5 => vec![C, L, R],
            6 => vec![L, R, S],
            7 => vec![C, L, R, S],
            8 => vec![L, R, Ls, Rs],
            _ => vec![C, L, R, Ls, Rs],
        };
        if self.lff > 0 {
            places.push(Lfe);
        }
        if xch {
            places.push(Cs);
        }
        places
    }
}

/// Bytes of the DTS-HD extension substream `data` starts, if it starts one.
pub(crate) fn hd_size(data: &[u8]) -> Option<usize> {
    let mut r = Bits::new(data.get(..12)?);
    if r.get(32) != SYNC_HD {
        return None;
    }
    r.skip(8 + 2);
    let wide = r.flag();
    let (header, size) = if wide { (12, 20) } else { (8, 16) };
    r.skip(header);
    Some(r.get(size) as usize + 1)
}

/// What the first asset of a DTS-HD extension substream holds (ETSI TS
/// 102 114 clause 7.5).
#[derive(Default)]
struct Substream {
    /// Bytes of the substream.
    size: usize,
    /// Of the asset: the highest rate, bits, speaker mask and whether it
    /// has an embedded stereo downmix, where its static fields tell.
    rate: u32,
    bits: u32,
    speakers: u16,
    channels: u32,
    stereo: bool,
    /// Its coding components as `nuCoreExtensionMask` has them.
    components: u32,
    assets: u32,
    /// Samples a frame, at `clock` Hz.
    duration: u32,
    clock: u32,
}

/// Components of the extension substream: core, XBR, XXCH, X96, LBR, XLL.
const HD_CORE: u32 = 0x010;
const HD_XBR: u32 = 0x020;
const HD_XXCH: u32 = 0x040;
const HD_X96: u32 = 0x080;
const HD_LBR: u32 = 0x100;
const HD_XLL: u32 = 0x200;

/// Channels of a speaker mask: its pairs count twice.
fn speakers_in(mask: u32) -> u32 {
    (0..16).filter(|bit| mask >> bit & 1 != 0).map(|bit| if 0xae66 >> bit & 1 != 0 { 2 } else { 1 }).sum()
}

/// The header and first asset descriptor of the extension substream `data` starts.
fn substream(data: &[u8]) -> Option<Substream> {
    let mut r = Bits::new(data);
    if r.get(32) != SYNC_HD {
        return None;
    }
    r.skip(8);
    let index = r.get(2) + 1;
    let wide = r.flag();
    let (header_bits, size_bits) = if wide { (12, 20) } else { (8, 16) };
    r.skip(header_bits);
    let mut out = Substream { size: r.get(size_bits) as usize + 1, assets: 1, ..Default::default() };
    let fixed = r.flag();
    let mut mix_outputs = Vec::new();
    if fixed {
        out.clock = [32_000, 44_100, 48_000, 0][r.get(2) as usize];
        out.duration = 512 * (r.get(3) + 1);
        if r.flag() {
            r.skip(36);
        }
        let presentations = r.get(3) + 1;
        out.assets = r.get(3) + 1;
        let masks: Vec<u32> = (0..presentations).map(|_| r.get(index)).collect();
        for mask in masks {
            for ss in 0..index {
                if mask >> ss & 1 != 0 {
                    r.skip(8);
                }
            }
        }
        if r.flag() {
            r.skip(2);
            let bits = (r.get(2) + 1) << 2;
            for _ in 0..r.get(2) + 1 {
                mix_outputs.push(speakers_in(r.get(bits)));
            }
        }
    }
    r.skip(out.assets as usize * size_bits as usize);
    // The first asset's descriptor.
    r.skip(9 + 3);
    let (mut stereo, mut six) = (false, false);
    if fixed {
        if r.flag() {
            r.skip(4);
        }
        if r.flag() {
            r.skip(24);
        }
        if r.flag() {
            let bytes = r.get(10) as usize + 1;
            r.skip(8 * bytes);
        }
        out.bits = r.get(5) + 1;
        const RATES_HD: [u32; 16] = [
            8000, 16000, 32000, 64000, 128_000, 22050, 44100, 88200, 176_400, 352_800, 12000, 24000, 48000, 96000,
            192_000, 384_000,
        ];
        out.rate = RATES_HD[r.get(4) as usize];
        out.channels = r.get(8) + 1;
        let channels = out.channels;
        if r.flag() {
            stereo = channels > 2 && r.flag();
            six = channels > 6 && r.flag();
            let mut mask_bits = 0;
            if r.flag() {
                mask_bits = (r.get(2) + 1) << 2;
                out.speakers = r.get(mask_bits) as u16;
            }
            let sets = r.get(3);
            if sets > 0 && mask_bits == 0 {
                return None;
            }
            let layouts: Vec<u32> = (0..sets).map(|_| r.get(mask_bits)).collect();
            for layout in layouts {
                let decoded = r.get(5) + 1;
                for _ in 0..speakers_in(layout) {
                    let map = r.get(decoded);
                    r.skip(5 * map.count_ones() as usize);
                }
            }
        } else {
            r.skip(3);
        }
    }
    out.stereo = stereo;
    let drc = r.flag();
    if drc {
        r.skip(8);
    }
    if r.flag() {
        r.skip(5);
    }
    if drc && stereo {
        r.skip(8);
    }
    if !mix_outputs.is_empty() && r.flag() {
        r.skip(1 + 6);
        if r.get(2) < 3 {
            r.skip(3);
        } else {
            r.skip(8);
        }
        let per_channel = r.flag();
        for &n in &mix_outputs {
            r.skip(6 * if per_channel { n as usize } else { 1 });
        }
        let mut decoded = vec![out.channels];
        if six {
            decoded.push(6);
        }
        if stereo {
            decoded.push(2);
        }
        for &n in &mix_outputs {
            for &channels in &decoded {
                for _ in 0..channels {
                    let map = r.get(n);
                    r.skip(6 * map.count_ones() as usize);
                }
            }
        }
    }
    out.components = match r.get(2) {
        0 => r.get(12),
        1 => HD_XLL,
        2 => HD_LBR,
        _ => 0,
    };
    Some(out)
}

/// The body of the MP4 `ddts` box for the DTS stream `data` starts: a core
/// frame and the extension substream after it, or an extension substream
/// alone (ETSI TS 102 114 annex E).
pub(crate) fn specific(data: &[u8]) -> Option<Vec<u8>> {
    let core = Header::parse(data);
    let (hd_at, pcmr) = match &core {
        Some(h) => {
            let mut r = Bits::new(data);
            r.skip(38);
            let protected = r.flag();
            r.skip(88 - 39 + if protected { 16 } else { 0 } + 7);
            (h.size, r.get(3))
        }
        None => (0, 0),
    };
    let hd = data.get(hd_at..).and_then(substream);
    if core.is_none() && hd.is_none() {
        return None;
    }
    // The extension in the core frame: XCh, X96 or XXCh.
    let in_core = core.and_then(|h| h.extension).filter(|id| matches!(id, 0 | 2 | 6));
    let parts = hd.as_ref().map_or(0, |s| s.components & 0x3f0);
    let construction = match (core.is_some(), in_core, parts) {
        (true, None, 0) => 1,
        (true, Some(0), 0) => 2,
        (true, Some(6), 0) => 3,
        (true, Some(2), 0) => 4,
        (true, None, HD_XXCH) => 5,
        (true, None, HD_XBR) => 6,
        (true, Some(0), HD_XBR) => 7,
        (true, Some(6), HD_XBR) => 8,
        (true, None, 0x060) => 9,
        (true, None, HD_X96) => 10,
        (true, Some(0), HD_X96) => 11,
        (true, Some(6), HD_X96) => 12,
        (true, None, 0x0c0) => 13,
        (true, None, HD_XLL) => 14,
        (true, Some(0), HD_XLL) => 15,
        (true, Some(2), HD_XLL) => 16,
        (false, _, HD_XLL) => 17,
        (false, _, HD_LBR) => 18,
        (false, _, HD_CORE) => 19,
        (false, _, 0x050) => 20,
        (false, _, 0x210) => 21,
        _ => 0,
    };
    let hd_rate = hd.as_ref().map_or(0, |s| s.rate);
    let core_rate = core.map_or(0, |h| h.rate * if in_core == Some(2) || parts & HD_X96 != 0 { 2 } else { 1 });
    let rate = hd_rate.max(core_rate);
    // Seconds a frame lasts, as samples at `rate`.
    let samples = match (&core, &hd) {
        (Some(h), _) => (32 * h.blocks) as u64 * rate as u64 / h.rate as u64,
        (None, Some(s)) if s.clock > 0 => s.duration as u64 * rate as u64 / s.clock as u64,
        _ => return None,
    };
    let bytes = hd_at + hd.as_ref().map_or(0, |s| s.size);
    let bitrate = (bytes as u64 * 8 * rate as u64 / samples.max(1)) as u32;
    let bits = match hd.as_ref().map(|s| s.bits).filter(|&b| b > 0) {
        Some(bits) => bits,
        None if pcmr >= 5 => 24,
        None if pcmr >= 2 => 20,
        None => 16,
    };
    let layout = match hd.as_ref().map(|s| s.speakers).filter(|&m| m != 0) {
        Some(mask) => mask,
        None => core.map_or(0, |h| {
            const BY_AMODE: [u16; 10] = [0x1, 0x2, 0x2, 0x2, 0x2, 0x3, 0x12, 0x13, 0x6, 0x7];
            let xch = in_core == Some(0);
            BY_AMODE[h.amode as usize] | if h.lff > 0 { 0x8 } else { 0 } | if xch { 0x10 } else { 0 }
        }),
    };
    let mut w = crate::bit_writer::BitWriter::new();
    w.put(rate, 32);
    w.put(bitrate, 32);
    w.put(bitrate, 32);
    w.put(if bits > 16 { 24 } else { 16 }, 8);
    w.put(((samples / 512).max(1).ilog2()).min(3), 2);
    w.put(construction, 5);
    w.bit(core.is_some_and(|h| h.lff > 0));
    w.put(core.map_or(31, |h| if matches!(h.amode, 1 | 3) { 31 } else { h.amode as u32 }), 6);
    w.put(core.map_or(0, |h| h.size.min(16383) as u32), 14);
    w.bit(hd.as_ref().is_some_and(|s| s.stereo));
    w.put(0, 3);
    w.put(layout as u32, 16);
    w.bit(hd.as_ref().is_some_and(|s| s.assets > 1));
    w.put(0, 1 + 1 + 5);
    Some(w.finish())
}

/// Rate and channels of the stream `data` starts: the core's, with the
/// centre surround of XCh.
pub(crate) fn stream_format(data: &[u8]) -> Option<(u32, u16)> {
    let packing = Packing::of(data)?;
    let data = packing.pack(data);
    let h = Header::parse(&data)?;
    let frame = data.get(..h.size).unwrap_or(&data);
    let xch = h.extension == Some(0) && find_xch(frame, 0).is_some();
    Some((h.rate, output(&h.places(xch)).len() as u16))
}

/// MSB-first bits; reads past the end give zeros.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    /// Up to 32 bits.
    fn get(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let i = self.at / 8;
        let word = (0..8).fold(0u64, |w, k| w << 8 | *self.data.get(i + k).unwrap_or(&0) as u64);
        let value = (word << (self.at % 8)) >> (64 - n);
        self.at += n as usize;
        value as u32
    }

    fn signed(&mut self, n: u32) -> i32 {
        ((self.get(n) << (32 - n)) as i32) >> (32 - n)
    }

    fn flag(&mut self) -> bool {
        self.get(1) != 0
    }

    fn skip(&mut self, n: usize) {
        self.at += n;
    }

    fn over(&self) -> bool {
        self.at > self.data.len() * 8
    }
}

/// A Huffman code as a binary tree: children by bit, a leaf as `!symbol`
/// and 0 for a code that isn't there.
struct Code(Vec<[i32; 2]>);

impl Code {
    fn new(codes: &[(u16, u8)]) -> Self {
        let mut nodes = vec![[0i32; 2]];
        for (symbol, &(code, len)) in codes.iter().enumerate() {
            let mut node = 0;
            for k in (0..len).rev() {
                let bit = (code >> k & 1) as usize;
                if k == 0 {
                    nodes[node][bit] = !(symbol as i32);
                } else {
                    if nodes[node][bit] <= 0 {
                        nodes.push([0; 2]);
                        nodes[node][bit] = nodes.len() as i32 - 1;
                    }
                    node = nodes[node][bit] as usize;
                }
            }
        }
        Self(nodes)
    }

    /// The index of the next code's symbol.
    fn read(&self, r: &mut Bits) -> Result<usize, Broken> {
        let mut node = 0;
        loop {
            match self.0[node][r.get(1) as usize] {
                0 => return Err(Broken),
                next if next < 0 => return Ok(!next as usize),
                next => node = next as usize,
            }
        }
    }

    /// The next code as a signed level: 0, 1, -1, 2, -2 and on.
    fn level(&self, r: &mut Bits) -> Result<i32, Broken> {
        let i = self.read(r)? as i32;
        Ok(if i & 1 == 1 { (i + 1) / 2 } else { -i / 2 })
    }
}

struct Codes {
    abits: Vec<Code>,
    tmode: Vec<Code>,
    scales: Vec<Code>,
    /// Subband sample codes by `ABITS - 1`, then `SEL`.
    samples: Vec<Vec<Code>>,
}

fn codes() -> &'static Codes {
    static CODES: OnceLock<Codes> = OnceLock::new();
    CODES.get_or_init(|| {
        fn all<const N: usize>(tables: &[[(u16, u8); N]]) -> Vec<Code> {
            tables.iter().map(|t| Code::new(t)).collect()
        }
        Codes {
            abits: all(&ABITS),
            tmode: all(&TMODE),
            scales: all(&SCALES),
            samples: vec![
                all(&Q3),
                all(&Q5),
                all(&Q7),
                all(&Q9),
                all(&Q13),
                all(&Q17),
                all(&Q25),
                all(&Q33),
                all(&Q65),
                all(&Q129),
            ],
        }
    })
}

/// Levels of the block coded quantizers by `ABITS - 1`, and the bits of
/// a block of four.
const BLOCK: [(i32, u32); 7] = [(3, 7), (5, 10), (7, 12), (9, 13), (13, 15), (17, 17), (25, 19)];

/// Scale factor adjustments by `ADJ`.
const ADJ: [f32; 4] = [1.0, 1.125, 1.25, 1.4375];

/// At most the five primary channels, or the one of XCh.
const SET: usize = 5;

/// The audio coding header of a channel set: the core's primary channels
/// or the channel of XCh.
struct Set {
    channels: usize,
    subs: [usize; SET],
    vq: [usize; SET],
    /// The source channel of joint intensity plus 1, counting the core's
    /// channels first, and its active subbands.
    join: [usize; SET],
    source_subs: [usize; SET],
    thuff: [usize; SET],
    shuff: [usize; SET],
    bhuff: [usize; SET],
    sel: [[usize; 10]; SET],
    adj: [[f32; 10]; SET],
}

/// Reads a subframe's LFE samples.
type ReadLfe<'a> = dyn FnMut(&mut Bits) -> Result<(), Broken> + 'a;

/// A subframe's side information of one channel.
struct Side {
    /// ADPCM coefficients of the predicted subbands.
    predictor: [Option<[f32; 4]>; 32],
    abits: [usize; 32],
    tmode: [usize; 32],
    scales: [[f32; 2]; 32],
    join: [f32; 32],
}

impl Set {
    /// The header; `before` holds the active subbands of the channels
    /// decoded before this set's.
    fn parse(r: &mut Bits, crc: bool, before: &[usize]) -> Result<Self, Broken> {
        let channels = r.get(3) as usize + 1;
        if channels > SET {
            return Err(Broken);
        }
        let mut s = Set {
            channels,
            subs: [0; SET],
            vq: [0; SET],
            join: [0; SET],
            source_subs: [0; SET],
            thuff: [0; SET],
            shuff: [0; SET],
            bhuff: [0; SET],
            sel: [[0; 10]; SET],
            adj: [[1.0; 10]; SET],
        };
        let n = channels;
        (0..n).for_each(|ch| s.subs[ch] = r.get(5) as usize + 2);
        (0..n).for_each(|ch| s.vq[ch] = r.get(5) as usize + 1);
        (0..n).for_each(|ch| s.join[ch] = r.get(3) as usize);
        (0..n).for_each(|ch| s.thuff[ch] = r.get(2) as usize);
        (0..n).for_each(|ch| s.shuff[ch] = r.get(3) as usize);
        (0..n).for_each(|ch| s.bhuff[ch] = r.get(3) as usize);
        for q in 0..10 {
            let bits = match q {
                0 => 1,
                1..=4 => 2,
                _ => 3,
            };
            (0..n).for_each(|ch| s.sel[ch][q] = r.get(bits) as usize);
        }
        for q in 0..10 {
            for ch in 0..n {
                if s.sel[ch][q] < Self::books(q) - 1 {
                    s.adj[ch][q] = ADJ[r.get(2) as usize];
                }
            }
        }
        if crc {
            r.skip(16);
        }
        for ch in 0..n {
            if s.join[ch] > 0 {
                let source = s.join[ch] - 1;
                s.source_subs[ch] = match source.checked_sub(before.len()) {
                    None => before[source],
                    Some(k) if k < ch => s.subs[k],
                    Some(_) => return Err(Broken),
                };
            }
            if s.subs[ch] > 32 || s.vq[ch] > 32 || s.shuff[ch] == 7 || s.bhuff[ch] == 7 {
                return Err(Broken);
            }
        }
        Ok(s)
    }

    /// Code books of quantizer `ABITS - 1`, the last not Huffman.
    fn books(q: usize) -> usize {
        match q {
            0 => 2,
            1..=4 => 4,
            _ => 8,
        }
    }

    /// One scale factor index: a difference under a Huffman code, else
    /// plain.
    fn scale_index(r: &mut Bits, book: usize, sum: &mut i32) -> Result<(), Broken> {
        match book {
            0..=4 => *sum += codes().scales[book].level(r)?,
            5 => *sum = r.get(6) as i32,
            _ => *sum = r.get(7) as i32,
        }
        Ok(())
    }

    /// Refuses vector coded subbands while their table is missing.
    fn vectors(&self) -> Result<(), Fault> {
        if HF_VQ.is_empty() && (0..self.channels).any(|ch| self.vq[ch] < self.subs[ch]) {
            return Err(Fault::Unpublished("high frequency vector coding"));
        }
        Ok(())
    }

    /// Side information from `PMODE` to the joint scale factors.
    fn side(&self, r: &mut Bits, ssc: usize) -> Result<Vec<Side>, Fault> {
        let n = self.channels;
        let mut sides: Vec<Side> = (0..n)
            .map(|_| Side {
                predictor: [None; 32],
                abits: [0; 32],
                tmode: [0; 32],
                scales: [[0.0; 2]; 32],
                join: [0.0; 32],
            })
            .collect();
        let mut pmode = [[false; 32]; SET];
        for ch in 0..n {
            for b in 0..self.subs[ch] {
                pmode[ch][b] = r.flag();
            }
        }
        if ADPCM.is_empty() && pmode.iter().flatten().any(|&p| p) {
            return Err(Fault::Unpublished("ADPCM prediction"));
        }
        for ch in 0..n {
            for b in 0..self.subs[ch] {
                if pmode[ch][b] {
                    let index = r.get(12) as usize;
                    sides[ch].predictor[b] = ADPCM.get(index).map(|c| c.map(|c| c as f32 / 8192.0));
                }
            }
        }
        for ch in 0..n {
            for b in 0..self.vq[ch] {
                sides[ch].abits[b] = match self.bhuff[ch] {
                    0..=4 => codes().abits[self.bhuff[ch]].read(r)? + 1,
                    5 => r.get(4) as usize,
                    _ => r.get(5) as usize,
                };
                if sides[ch].abits[b] > 26 {
                    return Err(Fault::Broken);
                }
            }
        }
        if ssc > 1 {
            for ch in 0..n {
                for b in 0..self.vq[ch] {
                    if sides[ch].abits[b] > 0 {
                        sides[ch].tmode[b] = codes().tmode[self.thuff[ch]].read(r)?;
                    }
                }
            }
        }
        for ch in 0..n {
            let book = self.shuff[ch];
            let table: &[u32] = if book == 6 { &SCALE_7 } else { &SCALE_6 };
            let scale = |i: i32| table.get(i as usize).copied().filter(|&s| s > 0).map(|s| s as f32).ok_or(Broken);
            let side = &mut sides[ch];
            let mut sum = 0;
            for b in 0..self.vq[ch] {
                if side.abits[b] > 0 {
                    Self::scale_index(r, book, &mut sum)?;
                    side.scales[b][0] = scale(sum)?;
                    if side.tmode[b] > 0 {
                        Self::scale_index(r, book, &mut sum)?;
                        side.scales[b][1] = scale(sum)?;
                    }
                }
            }
            for b in self.vq[ch]..self.subs[ch] {
                Self::scale_index(r, book, &mut sum)?;
                side.scales[b][0] = scale(sum)?;
            }
        }
        let mut join_books = [0; SET];
        for ch in 0..n {
            if self.join[ch] > 0 {
                join_books[ch] = r.get(3) as usize;
            }
        }
        for ch in 0..n {
            if self.join[ch] > 0 {
                for b in self.subs[ch]..self.source_subs[ch] {
                    let index = match join_books[ch] {
                        book @ 0..=4 => codes().scales[book].level(r)?,
                        5 => r.signed(6),
                        6 => r.signed(7),
                        _ => return Err(Fault::Broken),
                    } + 64;
                    sides[ch].join[b] = *JOINT.get(index as usize).ok_or(Broken)?;
                }
            }
        }
        Ok(sides)
    }

    /// Eight samples of subband `b` in one subsubframe, as quantizer levels.
    fn levels(&self, r: &mut Bits, ch: usize, abits: usize, out: &mut [i32; 8]) -> Result<(), Broken> {
        let q = abits - 1;
        let sel = if q < 10 { self.sel[ch][q] } else { 0 };
        if q < 10 && sel < Self::books(q) - 1 {
            let code = &codes().samples[q][sel];
            for v in out.iter_mut() {
                *v = code.level(r)?;
            }
        } else if q < 7 {
            let (levels, bits) = BLOCK[q];
            for half in 0..2 {
                let mut code = r.get(bits) as i32;
                for k in 0..4 {
                    out[4 * half + k] = code % levels - (levels - 1) / 2;
                    code /= levels;
                }
                if code != 0 {
                    return Err(Broken);
                }
            }
        } else {
            let bits = abits as u32 - 3;
            for v in out.iter_mut() {
                *v = r.signed(bits);
            }
        }
        Ok(())
    }

    /// A subframe's audio data after the side information: the vector
    /// coded subbands, the LFE samples through `lfe`, then the subsubframes
    /// into `out[first + ch][t][band]` from `t`.
    #[allow(clippy::too_many_arguments)]
    fn data(
        &self,
        r: &mut Bits,
        sides: &[Side],
        ssc: usize,
        aspf: bool,
        lossless: bool,
        lfe: Option<&mut ReadLfe>,
        out: &mut [Vec<[f32; 32]>],
        history: &mut [[[f32; 4]; 32]],
        first: usize,
        t: usize,
    ) -> Result<(), Broken> {
        for ch in 0..self.channels {
            for b in self.vq[ch]..self.subs[ch] {
                let index = r.get(10) as usize;
                if let Some(vector) = HF_VQ.get(index) {
                    let scale = sides[ch].scales[b][0] / 16.0;
                    for m in 0..8 * ssc {
                        out[first + ch][t + m][b] = vector[m] as f32 * scale;
                    }
                }
            }
        }
        if let Some(lfe) = lfe {
            lfe(r)?;
        }
        let steps: &[u32; 27] = if lossless { &STEP_LOSSLESS } else { &STEP_LOSSY };
        let mut levels = [0; 8];
        for sss in 0..ssc {
            for ch in 0..self.channels {
                let side = &sides[ch];
                for b in 0..self.vq[ch] {
                    let abits = side.abits[b];
                    let mut step = 0.0;
                    if abits > 0 {
                        self.levels(r, ch, abits, &mut levels)?;
                        let transient = if side.tmode[b] == 0 { ssc } else { side.tmode[b] };
                        let scale = side.scales[b][usize::from(sss >= transient)];
                        let adj = if abits <= 10 { self.adj[ch][abits - 1] } else { 1.0 };
                        step = steps[abits] as f32 / (1 << 22) as f32 * scale * adj;
                    }
                    // The residual, plus the prediction from the last four samples.
                    let h = &mut history[first + ch][b];
                    for m in 0..8 {
                        let mut x = levels[m] as f32 * step;
                        if let Some(c) = side.predictor[b] {
                            x += c[0] * h[0] + c[1] * h[1] + c[2] * h[2] + c[3] * h[3];
                        }
                        *h = [x, h[0], h[1], h[2]];
                        out[first + ch][t + 8 * sss + m][b] = x;
                    }
                }
            }
            if (sss == ssc - 1 || aspf) && r.get(16) != 0xffff {
                return Err(Broken);
            }
        }
        // Joint intensity: subbands copied from the source channel.
        for ch in 0..self.channels {
            if self.join[ch] > 0 {
                let source = self.join[ch] - 1;
                for i in t..t + 8 * ssc {
                    for b in self.subs[ch]..self.source_subs[ch] {
                        out[first + ch][i][b] = sides[ch].join[b] * out[source][i][b];
                    }
                }
            }
        }
        Ok(())
    }
}

/// Quantization step sizes times 2^22 by `ABITS`, D.2.1 and D.2.2.
const STEP_LOSSY: [u32; 27] = [
    0, 6710886, 4194304, 3355443, 2474639, 2097152, 1761608, 1426063, 796918, 461373, 251658, 146801, 79692, 46137,
    27263, 16777, 10486, 5872, 3355, 1887, 1258, 713, 336, 168, 84, 42, 21,
];
const STEP_LOSSLESS: [u32; 27] = [
    0, 4194304, 2097152, 1384120, 1048576, 696254, 524288, 348127, 262144, 131072, 65431, 33026, 16450, 8208, 4100,
    2049, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1,
];

/// The cosine modulation of the interpolation filter bank.
struct Modulation {
    a: [[f32; 16]; 16],
    b: [[f32; 16]; 16],
    sum: [f32; 16],
    diff: [f32; 16],
}

fn modulation() -> &'static Modulation {
    static MODULATION: OnceLock<Modulation> = OnceLock::new();
    MODULATION.get_or_init(|| {
        let mut m = Modulation { a: [[0.0; 16]; 16], b: [[0.0; 16]; 16], sum: [0.0; 16], diff: [0.0; 16] };
        for k in 0..16 {
            for i in 0..16 {
                m.a[k][i] = ((2 * i + 1) as f64 * (2 * k + 1) as f64 * PI / 64.0).cos() as f32;
                m.b[k][i] = (i as f64 * (2 * k + 1) as f64 * PI / 32.0).cos() as f32;
            }
            let angle = (2 * k + 1) as f64 * PI / 128.0;
            m.sum[k] = (0.25 / (2.0 * angle.cos())) as f32;
            m.diff[k] = (-0.25 / (2.0 * angle.sin())) as f32;
        }
        m
    })
}

/// One channel's 32-band interpolation state.
struct Synthesis {
    x: [f32; 512],
    z: [f32; 64],
}

impl Synthesis {
    fn new() -> Self {
        Self { x: [0.0; 512], z: [0.0; 64] }
    }

    /// 32 samples from one sample of each subband.
    fn run(&mut self, input: &[f32; 32], filter: &[f32; 512], out: &mut [f32]) {
        let m = modulation();
        let mut a = [0.0f32; 16];
        let mut b = [0.0f32; 16];
        for k in 0..16 {
            for i in 0..16 {
                a[k] += (input[2 * i] + input[2 * i + 1]) * m.a[k][i];
                let odd = if i > 0 { input[2 * i - 1] } else { 0.0 };
                b[k] += (input[2 * i] + odd) * m.b[k][i];
            }
        }
        self.x.copy_within(0..480, 32);
        for k in 0..16 {
            self.x[k] = m.sum[k] * (a[k] + b[k]);
            self.x[31 - k] = m.diff[k] * (a[k] - b[k]);
        }
        for i in 0..32 {
            let k = 31 - i;
            for j in (0..512).step_by(64) {
                self.z[i] += filter[i + j] * (self.x[i + j] - self.x[j + k]);
                self.z[32 + i] += filter[32 + i + j] * (-self.x[i + j] - self.x[j + k]);
            }
        }
        out[..32].copy_from_slice(&self.z[..32]);
        self.z.copy_within(32..64, 0);
        self.z[32..].fill(0.0);
    }
}

/// The LFE channel's decimated samples, the last ones kept as history.
struct Lfe {
    history: [f32; 8],
}

impl Lfe {
    /// Interpolates `decimated` by `factor` into `out`.
    fn run(&mut self, decimated: &[f32], factor: usize, out: &mut [f32]) {
        let filter: &[f32; 512] = if factor == 128 { &LFE_128 } else { &LFE_64 };
        let taps = 512 / factor;
        for (n, &sample) in decimated.iter().enumerate() {
            self.history.copy_within(0..7, 1);
            self.history[0] = sample;
            for k in 0..factor {
                out[n * factor + k] = (0..taps).map(|j| self.history[j] * filter[k + j * factor]).sum();
            }
        }
    }
}

/// Where the XCh sync sits in `frame`: 32-bit aligned from `from`, as far
/// from the frame's end as its size tells.
fn find_xch(frame: &[u8], from: usize) -> Option<usize> {
    (from.div_ceil(4) * 4..frame.len().saturating_sub(6)).step_by(4).find(|&at| {
        let mut r = Bits::new(&frame[at..]);
        r.get(32) == SYNC_XCH && {
            let size = r.get(10) as usize;
            let left = frame.len() - at;
            left == size + 1 || left == size
        }
    })
}

pub(crate) struct DtsDecoder {
    synthesis: Vec<Synthesis>,
    /// The last four samples of each subband, for prediction.
    history: Vec<[[f32; 4]; 32]>,
    lfe: Lfe,
    format: Option<(u32, u16)>,
}

impl DtsDecoder {
    pub fn new() -> Self {
        Self { synthesis: Vec::new(), history: Vec::new(), lfe: Lfe { history: [0.0; 8] }, format: None }
    }

    /// Rate and channels of the last frame decoded.
    pub fn format(&self) -> Option<(u32, u16)> {
        self.format
    }

    /// Forgets the filter banks' history, for a seek.
    pub fn reset(&mut self) {
        self.synthesis.clear();
        self.history.clear();
        self.lfe.history = [0.0; 8];
    }

    /// The frames in `data` to interleaved samples in speaker mask order. A
    /// DTS-HD extension substream after a core frame is passed over, a
    /// broken frame comes out as silence and one that needs a missing table
    /// fails the whole call.
    pub fn decode(&mut self, data: &[u8]) -> Result<Vec<f32>, Fault> {
        let packing = Packing::of(data).ok_or(Fault::Broken)?;
        let data = packing.pack(data);
        let mut out = Vec::new();
        let mut at = 0;
        let mut any = false;
        while let Some(h) = data.get(at..).and_then(Header::parse) {
            let Some(frame) = data.get(at..at + h.size) else { break };
            any = true;
            at += h.size;
            match self.frame(frame, &h) {
                Ok((pcm, places)) => {
                    let layout = output(&places);
                    self.format = Some((h.rate, layout.len() as u16));
                    let samples = 32 * h.blocks;
                    for n in 0..samples {
                        out.extend(layout.iter().map(|slot| {
                            slot.iter().map(|&(ch, gain)| pcm[ch][n] * gain).sum::<f32>().clamp(-1.0, 1.0)
                        }));
                    }
                }
                Err(Fault::Unpublished(tool)) => {
                    self.reset();
                    return Err(Fault::Unpublished(tool));
                }
                Err(Fault::Broken) => {
                    let channels = self.format.map_or(output(&h.places(false)).len(), |f| f.1 as usize);
                    out.resize(out.len() + 32 * h.blocks * channels, 0.0);
                    self.reset();
                }
            }
            if let Some(size) = data.get(at..).and_then(hd_size) {
                at += size;
            }
        }
        if any { Ok(out) } else { Err(Fault::Broken) }
    }

    /// One core frame to samples by channel in the order of `places`.
    fn frame(&mut self, frame: &[u8], h: &Header) -> Result<(Vec<Vec<f32>>, Vec<Place>), Fault> {
        let mut r = Bits::new(frame);
        r.skip(32 + 1 + 5);
        let crc = r.flag();
        r.skip(7 + 14 + 6 + 4);
        let rate = r.get(5);
        r.skip(1);
        let dynf = r.flag();
        r.skip(1 + 1 + 1 + 3 + 1);
        let aspf = r.flag();
        r.skip(2);
        // Without the flag the history of the last frame isn't used.
        if !r.flag() {
            self.history.clear();
        }
        if crc {
            r.skip(16);
        }
        let perfect = r.flag();
        let version = r.get(4);
        r.skip(2 + 3);
        let sumf = r.flag();
        let sums = r.flag();
        r.skip(4);
        if version > 7 {
            return Err(Fault::Broken);
        }
        let subframes = r.get(4) as usize + 1;
        let set = Set::parse(&mut r, crc, &[])?;
        set.vectors()?;
        let primary = CHANNELS[h.amode as usize];
        if set.channels != primary {
            return Err(Fault::Broken);
        }
        let lossless = rate == 0x1f;
        let blocks = h.blocks;
        let mut sub = vec![vec![[0.0f32; 32]; blocks]; primary + 1];
        self.history.resize(primary + 1, [[0.0; 4]; 32]);
        let mut lfe = Vec::new();
        let lfe_count = 2 * h.lff as usize;
        let mut sscs = Vec::with_capacity(subframes);
        let mut t = 0;
        for _ in 0..subframes {
            let ssc = r.get(2) as usize + 1;
            if r.get(3) != 0 || t + 8 * ssc > blocks {
                // Partial subsubframes end only termination frames.
                return Err(Fault::Broken);
            }
            let sides = set.side(&mut r, ssc)?;
            if dynf {
                r.skip(8);
            }
            if crc {
                r.skip(16);
            }
            let mut read_lfe = |r: &mut Bits| -> Result<(), Broken> {
                let start = lfe.len();
                for _ in 0..lfe_count * ssc {
                    lfe.push(r.signed(8) as f32);
                }
                let scale = *SCALE_7.get(r.get(8) as usize).filter(|&&s| s > 0).ok_or(Broken)? as f32 * 0.035;
                lfe[start..].iter_mut().for_each(|v| *v *= scale);
                Ok(())
            };
            let lfe_reader: Option<&mut ReadLfe> =
                if h.lff > 0 { Some(&mut read_lfe) } else { None };
            set.data(&mut r, &sides, ssc, aspf, lossless, lfe_reader, &mut sub, &mut self.history, 0, t)?;
            sscs.push(ssc);
            t += 8 * ssc;
        }
        if t != blocks || r.over() {
            return Err(Fault::Broken);
        }
        let mut xch = false;
        if h.extension == Some(0)
            && let Some(at) = find_xch(frame, r.at.div_ceil(8))
        {
            let mut x = Bits::new(&frame[at..]);
            x.skip(32 + 10 + 4);
            let ext = Set::parse(&mut x, crc, &set.subs[..primary])?;
            ext.vectors()?;
            if ext.channels != 1 {
                return Err(Fault::Broken);
            }
            let mut t = 0;
            for &ssc in &sscs {
                let sides = ext.side(&mut x, ssc)?;
                if crc {
                    x.skip(16);
                }
                ext.data(&mut x, &sides, ssc, aspf, lossless, None, &mut sub, &mut self.history, primary, t)?;
                t += 8 * ssc;
            }
            if x.over() {
                return Err(Fault::Broken);
            }
            xch = true;
        }
        // Sum and difference coded pairs.
        let front = match h.amode {
            2..=4 | 6 | 8 => Some(0),
            5 | 7 | 9 => Some(1),
            _ => None,
        };
        let surround = match h.amode {
            8 => Some(2),
            9 => Some(3),
            _ => None,
        };
        for (flag, first) in [(sumf || h.amode == 3, front), (sums, surround)] {
            if let (true, Some(l)) = (flag, first) {
                for t in 0..blocks {
                    for b in 0..32 {
                        let (x, y) = (sub[l][t][b], sub[l + 1][t][b]);
                        sub[l][t][b] = x + y;
                        sub[l + 1][t][b] = x - y;
                    }
                }
            }
        }
        let filter = if perfect { &QMF_PERFECT } else { &QMF_LOSSY };
        let coded = primary + usize::from(xch);
        while self.synthesis.len() < coded {
            self.synthesis.push(Synthesis::new());
        }
        // Full scale is 2^23; the filter bank as the annex gives it leaves out 2^7 * sqrt(2).
        let scale = std::f32::consts::SQRT_2 / 65536.0;
        let mut pcm: Vec<Vec<f32>> = Vec::new();
        for ch in 0..coded {
            let mut samples = vec![0.0f32; 32 * blocks];
            let synthesis = &mut self.synthesis[ch];
            for t in 0..blocks {
                synthesis.run(&sub[ch][t], filter, &mut samples[32 * t..]);
            }
            samples.iter_mut().for_each(|s| *s *= scale);
            pcm.push(samples);
        }
        if xch && surround.is_some() {
            // The surrounds carry the centre surround at -3 dB, for 5.1.
            let (cs, ls) = (pcm.pop().unwrap_or_default(), primary - 2);
            for ch in ls..ls + 2 {
                for (s, c) in pcm[ch].iter_mut().zip(&cs) {
                    *s -= std::f32::consts::FRAC_1_SQRT_2 * c;
                }
            }
            pcm.push(cs);
        }
        if h.lff > 0 {
            let factor = if h.lff == 1 { 128 } else { 64 };
            let mut samples = vec![0.0f32; 32 * blocks];
            self.lfe.run(&lfe, factor, &mut samples);
            samples.iter_mut().for_each(|s| *s /= (1 << 23) as f32);
            pcm.insert(primary, samples);
        }
        Ok((pcm, h.places(xch)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_file(data: &[u8]) -> (crate::TrackKind, (u32, u16), Vec<f32>) {
        let mut demuxer = crate::Demuxer::open(std::io::Cursor::new(data)).unwrap();
        let track = demuxer.tracks()[0].clone();
        let mut decoder = crate::AudioDecoder::for_track(&track, None).unwrap();
        let mut got = Vec::new();
        while let Some(packet) = demuxer.read().unwrap() {
            decoder.decode(&packet.data, packet.pts).unwrap();
            while let Some(frame) = decoder.receive() {
                got.extend(frame.samples);
            }
        }
        decoder.flush().unwrap();
        while let Some(frame) = decoder.receive() {
            got.extend(frame.samples);
        }
        (track.kind, decoder.output_format(), got)
    }

    /// How much of the channel's energy is at `freq`.
    fn purity(samples: &[f32], channels: usize, channel: usize, freq: f64) -> f64 {
        let x: Vec<f64> = samples.iter().skip(channel).step_by(channels).map(|&v| v as f64).collect();
        let x = &x[1024..10_000];
        let (mut re, mut im, mut energy) = (0.0, 0.0, 0.0);
        for (n, &v) in x.iter().enumerate() {
            let w = 2.0 * PI * freq * n as f64 / 48_000.0;
            (re, im, energy) = (re + v * w.cos(), im + v * w.sin(), energy + v * v);
        }
        2.0 * (re * re + im * im) / (x.len() as f64 * energy)
    }

    const SINE: &[u8] = include_bytes!("testdata/sine.dts");

    #[test]
    fn decodes_each_channel_of_a_5_1_file() {
        let (kind, format, got) = decode_file(SINE);
        assert_eq!(kind, crate::TrackKind::Audio { codec: crate::AudioCodec::Dts, sample_rate: 48_000, channels: 6 });
        assert_eq!(format, (48_000, 6));
        assert!(got.len() >= 12_000 * 6);
        // A tone of its own in each, in speaker mask order.
        for (channel, freq) in [300.0, 500.0, 700.0, 60.0, 900.0, 1100.0].into_iter().enumerate() {
            let p = purity(&got, 6, channel, freq);
            assert!(p > 0.98, "channel {channel}: {p}");
        }
    }

    #[test]
    fn describes_a_core_stream_for_mp4() {
        let h = Header::parse(SINE).unwrap();
        let body = specific(SINE).unwrap();
        assert_eq!(body.len(), 20);
        assert_eq!(u32::from_be_bytes(body[..4].try_into().unwrap()), 48_000);
        let bitrate = (h.size * 8 * 48_000 / (32 * h.blocks)) as u32;
        assert_eq!(u32::from_be_bytes(body[4..8].try_into().unwrap()), bitrate);
        // 512 samples a frame, core only, an LFE, 3/2 channels, the core's size.
        assert_eq!(body[13], 0b0000_0011);
        assert_eq!(body[14] >> 2, 9);
        assert_eq!(((body[14] as usize & 3) << 12) | (body[15] as usize) << 4 | body[16] as usize >> 4, h.size);
        // C, L/R, Ls/Rs and the LFE.
        assert_eq!(u16::from_be_bytes([body[17], body[18]]), 0x000f);
    }

    /// The frames of `stream` in 14-bit little endian words, each word's top
    /// bits copying bit 13.
    fn to_14_bit(stream: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut at = 0;
        while let Some(h) = stream.get(at..).and_then(Header::parse) {
            let mut r = Bits::new(&stream[at..at + h.size]);
            for _ in 0..(8 * h.size).div_ceil(14) {
                let word = ((r.get(14) << 18) as i32 >> 18) as i16;
                out.extend(word.to_le_bytes());
            }
            at += h.size;
        }
        out
    }

    #[test]
    fn reads_14_bit_frames_from_a_wav_file() {
        let frames = to_14_bit(SINE);
        let mut wav = b"RIFF".to_vec();
        wav.extend((36 + frames.len() as u32).to_le_bytes());
        wav.extend(b"WAVEfmt ");
        // PCM, stereo, 48 kHz, 16-bit: what a player that doesn't know DTS sees.
        for field in [16u32, 0x0002_0001, 48_000, 192_000, 0x0010_0004] {
            wav.extend(field.to_le_bytes());
        }
        wav.extend(b"data");
        wav.extend((frames.len() as u32).to_le_bytes());
        wav.extend(&frames);
        let (kind, format, got) = decode_file(&wav);
        assert!(matches!(kind, crate::TrackKind::Audio { codec: crate::AudioCodec::Dts, channels: 6, .. }));
        assert_eq!(format, (48_000, 6));
        assert_eq!(got, decode_file(SINE).2);
    }

    /// The first frame of the test file with `change` made to its bits at
    /// the audio coding header and at the first subframe's `PMODE`.
    fn changed_frame(change: impl Fn(&mut [u8], usize, usize)) -> Vec<u8> {
        let h = Header::parse(SINE).unwrap();
        let mut frame = SINE[..h.size].to_vec();
        // The frame header without its CRC, then `SUBFS`.
        let coding = 108;
        assert_eq!(frame[4] & 0x02, 0);
        let mut r = Bits::new(&frame);
        r.skip(coding);
        Set::parse(&mut r, false, &[]).unwrap();
        // `SSC` and `PSC` come before the first `PMODE`.
        let pmode = r.at + 5;
        change(&mut frame, coding, pmode);
        frame
    }

    #[test]
    fn refuses_frames_that_need_unpublished_tables() {
        assert!(DtsDecoder::new().decode(&changed_frame(|_, _, _| ())).is_ok());
        // Prediction in the first subband of the first channel.
        let predicted = changed_frame(|f, _, at| f[at / 8] |= 0x80 >> (at % 8));
        let got = DtsDecoder::new().decode(&predicted);
        assert!(matches!(got, Err(Fault::Unpublished("ADPCM prediction"))), "{got:?}");
        // Vector coding from the second subband of the first channel on,
        // its `VQSUB` after `PCHS` and the five channels' `SUBS`.
        let vectors = changed_frame(|f, coding, _| {
            for at in coding + 3 + 5 * 5..coding + 3 + 5 * 6 {
                f[at / 8] &= !(0x80 >> (at % 8));
            }
        });
        let got = DtsDecoder::new().decode(&vectors);
        assert!(matches!(got, Err(Fault::Unpublished("high frequency vector coding"))), "{got:?}");
        // Through the audio decoder the stream fails as unsupported.
        let mut stream = predicted;
        stream.extend(&SINE[stream.len()..]);
        let mut demuxer = crate::Demuxer::open(std::io::Cursor::new(stream)).unwrap();
        let track = demuxer.tracks()[0].clone();
        let mut decoder = crate::AudioDecoder::for_track(&track, None).unwrap();
        let packet = demuxer.read().unwrap().unwrap();
        let got = decoder.decode(&packet.data, packet.pts);
        assert!(matches!(&got, Err(crate::Error::Unsupported(m)) if m.contains("ADPCM")), "{got:?}");
    }

    #[test]
    fn huffman_codes_are_complete() {
        let kraft = |codes: &[(u16, u8)]| codes.iter().map(|&(_, len)| 0.5f64.powi(len as i32)).sum::<f64>();
        let tables: Vec<&[(u16, u8)]> = ABITS
            .iter()
            .map(|t| &t[..])
            .chain(TMODE.iter().map(|t| &t[..]))
            .chain(SCALES.iter().map(|t| &t[..]))
            .chain(Q3.iter().map(|t| &t[..]))
            .chain(Q5.iter().map(|t| &t[..]))
            .chain(Q7.iter().map(|t| &t[..]))
            .chain(Q9.iter().map(|t| &t[..]))
            .chain(Q13.iter().map(|t| &t[..]))
            .chain(Q17.iter().map(|t| &t[..]))
            .chain(Q25.iter().map(|t| &t[..]))
            .chain(Q33.iter().map(|t| &t[..]))
            .chain(Q65.iter().map(|t| &t[..]))
            .chain(Q129.iter().map(|t| &t[..]))
            .collect();
        for (i, codes) in tables.iter().enumerate() {
            assert_eq!(kraft(codes), 1.0, "table {i}");
            // Every code reads back as its own symbol.
            let code = Code::new(codes);
            for (symbol, &(bits, len)) in codes.iter().enumerate() {
                let data = ((bits as u32) << (32 - len)).to_be_bytes();
                assert_eq!(code.read(&mut Bits::new(&data)).unwrap(), symbol, "table {i}");
            }
        }
    }

    #[test]
    fn block_codes_hold_four_levels() {
        // Annex C's example: 64 in the 3-level code is 0, -1, 0, 1.
        let set = Set {
            channels: 1,
            subs: [32; SET],
            vq: [32; SET],
            join: [0; SET],
            source_subs: [0; SET],
            thuff: [0; SET],
            shuff: [0; SET],
            bhuff: [0; SET],
            sel: [[1, 3, 3, 3, 3, 7, 7, 7, 7, 7]; SET],
            adj: [[1.0; 10]; SET],
        };
        let mut got = [0; 8];
        // Two 7-bit codes of 64.
        set.levels(&mut Bits::new(&[0x81, 0x00]), 0, 1, &mut got).unwrap();
        assert_eq!(got, [0, -1, 0, 1, 0, -1, 0, 1]);
    }
}
