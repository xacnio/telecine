//! AC-3 and E-AC-3 decoding after ETSI TS 102 366: grouped differential
//! exponents, the parametric bit allocation, mantissas with dither for the
//! bins that get no bits, channel coupling, rematrixing and the
//! block-switched inverse transform with its Kaiser-Bessel derived window;
//! for E-AC-3 also spectral extension, the adaptive hybrid transform with
//! its vector and gain adaptive quantization, and dependent substreams
//! that carry the channels of 6.1 and 7.1, and enhanced coupling by its
//! amplitudes, the process of the current edition, whose angle and chaos
//! fields are reserved and skipped. The reduced sample rates are not
//! decoded; transient pre-noise processing is left out.

// Index loops follow the syntax and the pseudo code of the specification.
#![allow(clippy::needless_range_loop)]

use std::f64::consts::PI;

use crate::aac::filterbank::{kbd_window, Fft};

mod vq;

/// A broken or unsupported frame.
#[derive(Debug)]
pub(crate) struct Broken;

/// Index of the low frequency effects channel.
const LFE: usize = 5;
/// Index of the coupling channel.
const CPL: usize = 6;

/// Kilobits per second by `frmsizecod / 2`.
const KBPS: [u32; 19] = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640];

/// Full bandwidth channels by `acmod`.
const CHANNELS: [usize; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

/// What a sync frame's header tells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Header {
    pub rate: u32,
    /// Bytes in the sync frame.
    pub size: usize,
    /// Audio blocks of 256 samples.
    pub blocks: usize,
    pub acmod: u8,
    pub lfe: bool,
    pub eac3: bool,
    /// E-AC-3 stream type: 0 independent, 1 dependent, 2 converted from AC-3.
    pub kind: u8,
    pub substream: u8,
}

impl Header {
    pub fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < 6 || data[0] != 0x0b || data[1] != 0x77 {
            return None;
        }
        let bsid = data[5] >> 3;
        let mut r = Reader::new(data);
        r.skip(16);
        if bsid > 10 {
            if bsid > 16 {
                return None;
            }
            let kind = r.get(2) as u8;
            let substream = r.get(3) as u8;
            let size = (r.get(11) as usize + 1) * 2;
            let fscod = r.get(2) as usize;
            let blocks = [1, 2, 3, 6][r.get(2) as usize];
            let acmod = r.get(3) as u8;
            let lfe = r.flag();
            if fscod == 3 || kind == 3 {
                return None;
            }
            let rate = [48_000, 44_100, 32_000][fscod];
            return Some(Self { rate, size, blocks, acmod, lfe, eac3: true, kind, substream });
        }
        r.skip(16);
        let fscod = r.get(2) as usize;
        let code = r.get(6) as usize;
        if fscod == 3 || code >= 38 || bsid > 8 {
            return None;
        }
        let rate = [48_000, 44_100, 32_000][fscod];
        let words = 96_000 * KBPS[code / 2] / rate + if fscod == 1 { code as u32 & 1 } else { 0 };
        r.skip(8);
        let acmod = r.get(3) as u8;
        r.skip(mix_bits(acmod));
        let lfe = r.flag();
        Some(Self { rate, size: words as usize * 2, blocks: 6, acmod, lfe, eac3: false, kind: 0, substream: 0 })
    }
}

/// Rate and output channels of the stream starting at `data`: its first
/// independent frame and the dependent frames after it.
pub(crate) fn stream_format(data: &[u8]) -> Option<(u32, u16)> {
    let first = Header::parse(data)?;
    let mut places = places(first.acmod, first.lfe);
    let mut at = first.size;
    while let Some(h) = data.get(at..).and_then(Header::parse) {
        if h.kind != 1 {
            break;
        }
        let map = data.get(at..at + h.size).and_then(|frame| {
            let mut r = Reader::new(frame);
            Frame::read(&mut r, &h).ok().map(|f| f.chanmap)
        });
        if let Some(extra) = map.map(|m| dependent_places(&h, m)) {
            places.extend(extra);
        }
        at += h.size;
    }
    Some((first.rate, output(&places).len() as u16))
}

/// Rate and output channels from the body of an MP4 `dac3` box, or of a
/// `dec3` box for E-AC-3: its first programme with the rear and centre
/// surrounds its dependent substreams add.
pub(crate) fn specific_format(eac3: bool, body: &[u8]) -> Option<(u32, u16)> {
    let mut r = Reader::new(body);
    let (fscod, acmod, lfe, extra) = if eac3 {
        r.skip(13 + 3);
        let fscod = r.get(2) as usize;
        r.skip(5 + 1 + 1 + 3);
        let (acmod, lfe) = (r.get(3) as u8, r.flag());
        r.skip(3);
        let extra = if r.get(4) > 0 { r.get(9) } else { 0 };
        (fscod, acmod, lfe, extra)
    } else {
        let fscod = r.get(2) as usize;
        r.skip(5 + 3);
        (fscod, r.get(3) as u8, r.flag(), 0)
    };
    if r.over() || fscod == 3 {
        return None;
    }
    let mut places = places(acmod, lfe);
    if extra & 2 != 0 {
        places.extend([Place::Lrs, Place::Rrs]);
    }
    if extra & 4 != 0 {
        places.push(Place::Cs);
    }
    Some(([48_000, 44_100, 32_000][fscod], output(&places).len() as u16))
}

/// The body of the MP4 `dac3` box for the AC-3 stream starting at `data`,
/// or of the `dec3` box for E-AC-3 (ETSI TS 102 366 annex F): the
/// independent substreams of the programme `data` starts, each with the
/// channels its dependent substreams add.
pub(crate) fn specific(data: &[u8]) -> Option<Vec<u8>> {
    let first = Header::parse(data)?;
    let fscod = match first.rate {
        48_000 => 0,
        44_100 => 1,
        _ => 2,
    };
    let mut w = crate::bit_writer::BitWriter::new();
    // An AC-3 frame with E-AC-3 dependent frames after it makes E-AC-3.
    let next = data.get(first.size..).and_then(Header::parse);
    if !first.eac3 && !next.is_some_and(|h| h.eac3 && h.kind == 1) {
        w.put(fscod, 2);
        // bsid and bsmod, then the bit rate code, frmsizecod's upper bits.
        w.put(data[5] as u32, 8);
        w.put(first.acmod as u32, 3);
        w.bit(first.lfe);
        w.put((data[4] & 0x3f) as u32 >> 1, 5);
        w.put(0, 5);
        return Some(w.finish());
    }
    // fscod, bsid, bsmod, acmod, lfeon, dependent substreams and their chan_loc.
    let mut substreams: Vec<(u32, u8, u8, u8, bool, u32, u32)> = Vec::new();
    let mut bytes = 0;
    while let Some(h) = data.get(bytes..).and_then(Header::parse) {
        let Some(frame) = data.get(bytes..bytes + h.size) else { break };
        let info = Frame::read(&mut Reader::new(frame), &h).ok();
        if h.kind != 1 {
            if h.substream as usize != substreams.len() || substreams.len() == 8 {
                break;
            }
            let bsmod = if h.eac3 { info.map_or(0, |f| f.bsmod) } else { frame[5] & 7 };
            substreams.push((fscod, frame[5] >> 3, bsmod, h.acmod, h.lfe, 0, 0));
        } else {
            let Some(last) = substreams.last_mut() else { break };
            last.5 += 1;
            // Channel map locations 5 to 12 and 14 (LFE2) are chan_loc's bits 0 to 8.
            let map = info.and_then(|f| f.chanmap).unwrap_or(0);
            for (bit, location) in [5, 6, 7, 8, 9, 10, 11, 12, 14].into_iter().enumerate() {
                if map & 0x8000 >> location != 0 {
                    last.6 |= 1 << bit;
                }
            }
        }
        bytes += h.size;
    }
    let seconds = (256 * first.blocks) as u64;
    w.put((bytes as u64 * 8 * first.rate as u64 / seconds / 1000) as u32, 13);
    w.put(substreams.len() as u32 - 1, 3);
    for (fscod, bsid, bsmod, acmod, lfe, dependent, chan_loc) in substreams {
        w.put(fscod, 2);
        w.put(bsid as u32, 5);
        w.put(0, 1 + 1);
        w.put(bsmod as u32, 3);
        w.put(acmod as u32, 3);
        w.bit(lfe);
        w.put(0, 3);
        w.put(dependent, 4);
        if dependent > 0 {
            w.put(chan_loc, 9);
        } else {
            w.put(0, 1);
        }
    }
    Some(w.finish())
}

/// Bits of the centre, surround and Dolby Surround mix fields for `acmod`.
fn mix_bits(acmod: u8) -> usize {
    let mut bits = 0;
    if acmod & 1 != 0 && acmod != 1 {
        bits += 2;
    }
    if acmod & 4 != 0 {
        bits += 2;
    }
    if acmod == 2 {
        bits += 2;
    }
    bits
}

/// Where a decoded channel plays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    L,
    C,
    R,
    /// The lone surround of 2/1 and 3/1.
    S,
    Ls,
    Rs,
    Lfe,
    Lrs,
    Rrs,
    Cs,
    /// Places no output layout here has.
    Other,
}

/// The coded channels of `acmod`, then the LFE.
fn places(acmod: u8, lfe: bool) -> Vec<Place> {
    use Place::*;
    let mut places = match acmod {
        0 | 2 => vec![L, R],
        1 => vec![C],
        3 => vec![L, C, R],
        4 => vec![L, R, S],
        5 => vec![L, C, R, S],
        6 => vec![L, R, Ls, Rs],
        _ => vec![L, C, R, Ls, Rs],
    };
    if lfe {
        places.push(Lfe);
    }
    places
}

/// A dependent substream's channels: from its channel map, or its
/// `acmod` and LFE.
fn dependent_places(h: &Header, chanmap: Option<u16>) -> Vec<Place> {
    use Place::*;
    let Some(map) = chanmap else { return places(h.acmod, h.lfe) };
    const MAP: [&[Place]; 16] = [
        &[L],
        &[C],
        &[R],
        &[Ls],
        &[Rs],
        &[Other, Other],
        &[Lrs, Rrs],
        &[Cs],
        &[Other],
        &[Other, Other],
        &[Other, Other],
        &[Other, Other],
        &[Other],
        &[Other, Other],
        &[Other],
        &[Lfe],
    ];
    (0..16).filter(|bit| map & (0x8000 >> bit) != 0).flat_map(|bit| MAP[bit].iter().copied()).collect()
}

/// Where each output channel comes from: indices into `places` and
/// weights. Outputs are in speaker mask order in the layout their count
/// implies: rear surrounds make 7.1 with the surrounds at the sides, a
/// centre surround makes 6.1, and an LFE makes at least 5.1. A lone
/// surround goes to both back speakers at -3 dB.
pub(crate) fn output(places: &[Place]) -> Vec<Vec<(usize, f32)>> {
    use Place::*;
    const FL: u8 = 0;
    const FR: u8 = 1;
    const FC: u8 = 2;
    const LF: u8 = 3;
    const BL: u8 = 4;
    const BR: u8 = 5;
    const BC: u8 = 8;
    const SL: u8 = 9;
    const SR: u8 = 10;
    let has = |p: Place| places.contains(&p);
    let wide = has(Lrs) || has(Rrs);
    let six_one = !wide && has(Cs);
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let route = |p: Place| -> Vec<(u8, f32)> {
        match p {
            L => vec![(FL, 1.0)],
            R => vec![(FR, 1.0)],
            C => vec![(FC, 1.0)],
            Lfe => vec![(LF, 1.0)],
            Ls => vec![(if wide { SL } else { BL }, 1.0)],
            Rs => vec![(if wide { SR } else { BR }, 1.0)],
            Lrs => vec![(BL, 1.0)],
            Rrs => vec![(BR, 1.0)],
            S | Cs if six_one => vec![(BC, 1.0)],
            S | Cs => vec![(BL, half), (BR, half)],
            Other => Vec::new(),
        }
    };
    let slots: &[u8] = if wide {
        &[FL, FR, FC, LF, BL, BR, SL, SR]
    } else if six_one {
        &[FL, FR, FC, LF, BL, BR, BC]
    } else {
        let surround = places.iter().any(|p| matches!(p, S | Ls | Rs));
        match (has(Lfe), has(C), surround, has(L) || has(R)) {
            (true, ..) => &[FL, FR, FC, LF, BL, BR],
            (_, true, true, _) => &[FL, FR, FC, BL, BR],
            (_, false, true, _) => &[FL, FR, BL, BR],
            (_, true, false, false) => &[FC],
            (_, true, false, true) => &[FL, FR, FC],
            _ => &[FL, FR],
        }
    };
    slots
        .iter()
        .map(|&slot| {
            places
                .iter()
                .enumerate()
                .flat_map(|(i, &p)| route(p).into_iter().filter(move |&(s, _)| s == slot).map(move |(_, gain)| (i, gain)))
                .collect()
        })
        .collect()
}

/// E-AC-3 frame exponent strategies by block (Table E.1.9): 0 reuse, 1
/// D15, 2 D25, 3 D45.
const FRAME_STRATEGY: [[u8; 6]; 32] = [
    [1, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 3],
    [1, 0, 0, 0, 2, 0],
    [1, 0, 0, 0, 3, 3],
    [2, 0, 0, 2, 0, 0],
    [2, 0, 0, 2, 0, 3],
    [2, 0, 0, 3, 2, 0],
    [2, 0, 0, 3, 3, 3],
    [2, 0, 1, 0, 0, 0],
    [2, 0, 2, 0, 0, 3],
    [2, 0, 2, 0, 2, 0],
    [2, 0, 2, 0, 3, 3],
    [2, 0, 3, 2, 0, 0],
    [2, 0, 3, 2, 0, 3],
    [2, 0, 3, 3, 2, 0],
    [2, 0, 3, 3, 3, 3],
    [3, 1, 0, 0, 0, 0],
    [3, 1, 0, 0, 0, 3],
    [3, 2, 0, 0, 2, 0],
    [3, 2, 0, 0, 3, 3],
    [3, 2, 0, 2, 0, 0],
    [3, 2, 0, 2, 0, 3],
    [3, 2, 0, 3, 2, 0],
    [3, 2, 0, 3, 3, 3],
    [3, 3, 1, 0, 0, 0],
    [3, 3, 2, 0, 0, 3],
    [3, 3, 2, 0, 2, 0],
    [3, 3, 2, 0, 3, 3],
    [3, 3, 3, 2, 0, 0],
    [3, 3, 3, 2, 0, 3],
    [3, 3, 3, 3, 2, 0],
    [3, 3, 3, 3, 3, 3],
];

/// Default coupling and spectral extension band structures (Tables E.1.12
/// and E.1.10), by sub-band.
const DEFAULT_CPL_BANDS: [bool; 18] = {
    let mut b = [false; 18];
    b[8] = true;
    b[10] = true;
    b[11] = true;
    b[13] = true;
    b[14] = true;
    b[15] = true;
    b[16] = true;
    b[17] = true;
    b
};
/// Default enhanced coupling band structure (Table E.1.13), by sub-band.
const DEFAULT_ECPL_BANDS: [bool; 22] = {
    let mut b = [false; 22];
    let mut sub = 9;
    while sub < 22 {
        b[sub] = !matches!(sub, 10 | 12 | 14 | 18);
        sub += 1;
    }
    b
};

/// First bin of each enhanced coupling sub-band (Table E.2.9).
const ECPL_START: [usize; 23] = [
    13, 19, 25, 31, 37, 49, 61, 73, 85, 97, 109, 121, 133, 145, 157, 169, 181, 193, 205, 217, 229, 241, 253,
];

/// An enhanced coupling amplitude, `ecplampmanttab / 32 >> ecplampexptab`
/// (Table E.2.10); 31 is silence.
fn ecpl_amplitude(code: u32) -> f32 {
    const MANT: [u8; 5] = [0x20, 0x1b, 0x17, 0x13, 0x10];
    match code {
        31.. => 0.0,
        0..5 => MANT[code as usize] as f32 / 32.0,
        _ => MANT[((code - 5) % 4 + 1) as usize] as f32 / 32.0 / (1 << ((code - 5) / 4 + 1)) as f32,
    }
}

const DEFAULT_SPX_BANDS: [bool; 18] = {
    let mut b = [false; 18];
    b[8] = true;
    b[10] = true;
    b[12] = true;
    b[14] = true;
    b[16] = true;
    b
};

/// Frame-wide settings: AC-3's fixed ones, or what an E-AC-3 frame's bit
/// stream information and audio frame set.
struct Frame {
    eac3: bool,
    acmod: u8,
    lfe: bool,
    nf: usize,
    fscod: usize,
    blocks: usize,
    kind: u8,
    chanmap: Option<u16>,
    /// Service type, from the informational metadata.
    bsmod: u8,
    block_switch: bool,
    dither_flags: bool,
    allocation: bool,
    fast_gains: bool,
    delta: bool,
    skip_fields: bool,
    /// SNR offset strategy and the frame's coarse and fine offsets.
    snr: (u8, i32, i32),
    cpl_exists: [bool; 6],
    cpl_in_use: [bool; 6],
    /// Exponent strategy of each block and channel.
    strategy: [[u8; 7]; 6],
    aht: [bool; 7],
    attenuation: [Option<u8>; 5],
}

impl Frame {
    /// The bit stream information, and the audio frame of E-AC-3, up to the
    /// first audio block.
    fn read(r: &mut Reader, h: &Header) -> Result<Self, Broken> {
        let mut f = Self {
            eac3: h.eac3,
            acmod: h.acmod,
            lfe: h.lfe,
            nf: CHANNELS[h.acmod as usize],
            fscod: 0,
            blocks: h.blocks,
            kind: h.kind,
            chanmap: None,
            bsmod: 0,
            block_switch: true,
            dither_flags: true,
            allocation: true,
            fast_gains: true,
            delta: true,
            skip_fields: true,
            snr: (0, 0, 0),
            cpl_exists: [false; 6],
            cpl_in_use: [false; 6],
            strategy: [[0; 7]; 6],
            aht: [false; 7],
            attenuation: [None; 5],
        };
        if !h.eac3 {
            f.fscod = bsi(r, h.acmod);
            return Ok(f);
        }
        let (acmod, lfe, nf, blocks) = (h.acmod, h.lfe, f.nf, h.blocks);
        r.skip(16 + 2 + 3);
        let words = r.get(11) as usize + 1;
        f.fscod = r.get(2) as usize;
        let numblkscod = r.get(2);
        r.skip(3 + 1 + 5);
        for _ in 0..if acmod == 0 { 2 } else { 1 } {
            r.skip(5);
            if r.flag() {
                r.skip(8);
            }
        }
        if h.kind == 1 && r.flag() {
            f.chanmap = Some(r.get(16) as u16);
        }
        if r.flag() {
            if acmod > 2 {
                r.skip(2);
            }
            if acmod & 1 != 0 && acmod > 2 {
                r.skip(6);
            }
            if acmod & 4 != 0 {
                r.skip(6);
            }
            if lfe && r.flag() {
                r.skip(5);
            }
            if h.kind == 0 {
                if r.flag() {
                    r.skip(6);
                }
                if acmod == 0 && r.flag() {
                    r.skip(6);
                }
                if r.flag() {
                    r.skip(6);
                }
                match r.get(2) {
                    1 => r.skip(5),
                    2 => r.skip(12),
                    3 => {
                        let len = r.get(5) as usize;
                        r.skip(8 * (len + 2));
                    }
                    _ => {}
                }
                if acmod < 2 {
                    if r.flag() {
                        r.skip(14);
                    }
                    if acmod == 0 && r.flag() {
                        r.skip(14);
                    }
                }
                if r.flag() {
                    if numblkscod == 0 {
                        r.skip(5);
                    } else {
                        for _ in 0..blocks {
                            if r.flag() {
                                r.skip(5);
                            }
                        }
                    }
                }
            }
        }
        if r.flag() {
            f.bsmod = r.get(3) as u8;
            r.skip(1 + 1);
            if acmod == 2 {
                r.skip(4);
            }
            if acmod >= 6 {
                r.skip(2);
            }
            if r.flag() {
                r.skip(8);
            }
            if acmod == 0 && r.flag() {
                r.skip(8);
            }
            r.skip(1);
        }
        if h.kind == 0 && numblkscod != 3 {
            r.skip(1);
        }
        if h.kind == 2 && (numblkscod == 3 || r.flag()) {
            r.skip(6);
        }
        if r.flag() {
            let len = r.get(6) as usize;
            r.skip((len + 1) * 8);
        }
        // The audio frame.
        let (frame_strategies, aht) = if numblkscod == 3 { (!r.flag(), r.flag()) } else { (false, false) };
        let snr_strategy = r.get(2) as u8;
        let transient = r.flag();
        f.block_switch = r.flag();
        f.dither_flags = r.flag();
        f.allocation = r.flag();
        f.fast_gains = r.flag();
        f.delta = r.flag();
        f.skip_fields = r.flag();
        let attenuation = r.flag();
        f.cpl_exists[0] = true;
        if acmod > 1 {
            f.cpl_in_use[0] = r.flag();
            for blk in 1..blocks {
                f.cpl_exists[blk] = r.flag();
                f.cpl_in_use[blk] = if f.cpl_exists[blk] { r.flag() } else { f.cpl_in_use[blk - 1] };
            }
        }
        if frame_strategies {
            if acmod > 1 && f.cpl_in_use.iter().any(|&u| u) {
                let code = r.get(5) as usize;
                for blk in 0..6 {
                    f.strategy[blk][CPL] = FRAME_STRATEGY[code][blk];
                }
            }
            for ch in 0..nf {
                let code = r.get(5) as usize;
                for blk in 0..6 {
                    f.strategy[blk][ch] = FRAME_STRATEGY[code][blk];
                }
            }
        } else {
            for blk in 0..blocks {
                if f.cpl_in_use[blk] {
                    f.strategy[blk][CPL] = r.get(2) as u8;
                }
                for ch in 0..nf {
                    f.strategy[blk][ch] = r.get(2) as u8;
                }
            }
        }
        if lfe {
            for blk in 0..blocks {
                f.strategy[blk][LFE] = r.get(1) as u8;
            }
        }
        if h.kind == 0 && (numblkscod == 3 || r.flag()) {
            r.skip(5 * nf);
        }
        if aht {
            let sets = |ch: usize| (0..6).filter(|&blk| f.strategy[blk][ch] != 0).count();
            let cpl_sets = (0..6).filter(|&blk| f.cpl_exists[blk] || f.strategy[blk][CPL] != 0).count();
            f.aht[CPL] = f.cpl_in_use.iter().all(|&u| u) && cpl_sets == 1 && r.flag();
            for ch in 0..nf {
                f.aht[ch] = sets(ch) == 1 && r.flag();
            }
            f.aht[LFE] = lfe && sets(LFE) == 1 && r.flag();
        }
        f.snr = (snr_strategy, 0, 0);
        if snr_strategy == 0 {
            f.snr.1 = r.get(6) as i32;
            f.snr.2 = r.get(4) as i32;
        }
        if transient {
            for _ in 0..nf {
                if r.flag() {
                    r.skip(10 + 8);
                }
            }
        }
        if attenuation {
            for ch in 0..nf {
                f.attenuation[ch] = r.flag().then(|| r.get(5) as u8);
            }
        }
        if blocks > 1 && r.flag() {
            let bits = (usize::BITS - (words - 1).leading_zeros()) as usize;
            r.skip((blocks - 1) * (4 + bits));
        }
        Ok(f)
    }
}

/// MSB-first bits; reads past the end give zeros and mark the reader.
struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    /// Up to 24 bits.
    fn get(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let i = self.at / 8;
        let byte = |k: usize| *self.data.get(i + k).unwrap_or(&0) as u32;
        let word = byte(0) << 24 | byte(1) << 16 | byte(2) << 8 | byte(3);
        let value = (word << (self.at % 8)) >> (32 - n);
        self.at += n as usize;
        value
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

/// CRC-16 with the polynomial x^16 + x^15 + x^2 + 1, MSB first.
fn crc16(data: &[u8]) -> u16 {
    static TABLE: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        std::array::from_fn(|i| {
            let mut c = (i as u16) << 8;
            for _ in 0..8 {
                c = if c & 0x8000 != 0 { c << 1 ^ 0x8005 } else { c << 1 };
            }
            c
        })
    });
    data.iter().fold(0u16, |crc, &b| crc << 8 ^ table[(crc >> 8) as usize ^ b as usize])
}

/// Band of each bin for the bit allocation.
const BAND_START: [usize; 51] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 34, 37, 40, 43, 46,
    49, 55, 61, 67, 73, 79, 85, 97, 109, 121, 133, 157, 181, 205, 229, 253,
];

fn band_of(bin: usize) -> usize {
    BAND_START.partition_point(|&start| start <= bin) - 1
}

const SLOW_DECAY: [i32; 4] = [0x0f, 0x11, 0x13, 0x15];
const FAST_DECAY: [i32; 4] = [0x3f, 0x53, 0x67, 0x7b];
const SLOW_GAIN: [i32; 4] = [0x540, 0x4d8, 0x478, 0x410];
const DB_PER_BIT: [i32; 4] = [0x000, 0x700, 0x900, 0xb00];
const FLOOR: [i32; 8] = [0x2f0, 0x2b0, 0x270, 0x230, 0x1f0, 0x170, 0x0f0, -0x800];
const FAST_GAIN: [i32; 8] = [0x080, 0x100, 0x180, 0x200, 0x280, 0x300, 0x380, 0x400];

/// Log-addition table; zero past its end.
const LOG_ADD: [u8; 210] = [
    64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 52, 51, 50, 49, 48, 47, 47, 46, 45, 44, 44, 43, 42, 41, 41, 40, 39, 38, 38, 37,
    36, 36, 35, 35, 34, 33, 33, 32, 32, 31, 30, 30, 29, 29, 28, 28, 27, 27, 26, 26, 25, 25, 24, 24, 23, 23, 22, 22, 21, 21, 21, 20, 20,
    19, 19, 19, 18, 18, 18, 17, 17, 17, 16, 16, 16, 15, 15, 15, 14, 14, 14, 13, 13, 13, 13, 12, 12, 12, 12, 11, 11, 11, 11, 10, 10, 10,
    10, 10, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];

/// Hearing threshold by sample rate code and band.
const HEARING: [[i32; 50]; 3] = [
    [
        0x4d0, 0x4d0, 0x440, 0x400, 0x3e0, 0x3c0, 0x3b0, 0x3b0, 0x3a0, 0x3a0, 0x3a0, 0x3a0, 0x3a0, 0x390, 0x390, 0x390, 0x380, 0x380,
        0x370, 0x370, 0x360, 0x360, 0x350, 0x350, 0x340, 0x340, 0x330, 0x320, 0x310, 0x300, 0x2f0, 0x2f0, 0x2f0, 0x2f0, 0x300, 0x310,
        0x340, 0x390, 0x3e0, 0x420, 0x460, 0x490, 0x4a0, 0x460, 0x440, 0x440, 0x520, 0x800, 0x840, 0x840,
    ],
    [
        0x4f0, 0x4f0, 0x460, 0x410, 0x3e0, 0x3d0, 0x3c0, 0x3b0, 0x3b0, 0x3a0, 0x3a0, 0x3a0, 0x3a0, 0x3a0, 0x390, 0x390, 0x390, 0x380,
        0x380, 0x380, 0x370, 0x370, 0x360, 0x360, 0x350, 0x350, 0x340, 0x340, 0x320, 0x310, 0x300, 0x2f0, 0x2f0, 0x2f0, 0x2f0, 0x300,
        0x320, 0x350, 0x390, 0x3e0, 0x420, 0x450, 0x4a0, 0x490, 0x460, 0x440, 0x480, 0x630, 0x840, 0x840,
    ],
    [
        0x580, 0x580, 0x4b0, 0x450, 0x420, 0x3f0, 0x3e0, 0x3d0, 0x3c0, 0x3b0, 0x3b0, 0x3b0, 0x3a0, 0x3a0, 0x3a0, 0x3a0, 0x3a0, 0x3a0,
        0x3a0, 0x3a0, 0x390, 0x390, 0x390, 0x390, 0x380, 0x380, 0x380, 0x370, 0x360, 0x350, 0x340, 0x330, 0x320, 0x310, 0x300, 0x2f0,
        0x2f0, 0x2f0, 0x300, 0x310, 0x330, 0x350, 0x3c0, 0x410, 0x470, 0x4a0, 0x460, 0x440, 0x450, 0x4e0,
    ],
];

const BAP: [u8; 64] = [
    0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12,
    12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
];

/// Mantissa bits of the asymmetric quantizers by bap.
const MANTISSA_BITS: [u32; 16] = [0, 0, 0, 3, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16];

fn log_add(a: i32, b: i32) -> i32 {
    let c = a - b;
    let add = LOG_ADD.get((c.unsigned_abs() >> 1) as usize).copied().unwrap_or(0) as i32;
    if c >= 0 { a + add } else { b + add }
}

fn low_comp(a: i32, b0: i32, b1: i32, band: usize) -> i32 {
    if band < 20 {
        if b0 + 256 == b1 {
            if band < 7 { 384 } else { 320 }
        } else if b0 > b1 {
            (a - 64).max(0)
        } else {
            a
        }
    } else {
        (a - 128).max(0)
    }
}

/// The parameters of the bit allocation shared by the channels.
#[derive(Clone, Copy, Default)]
struct Allocation {
    slow_decay: i32,
    fast_decay: i32,
    slow_gain: i32,
    db_per_bit: i32,
    floor: i32,
    coarse: i32,
}

/// One delta bit allocation segment: band offset, length and code.
type Delta = (u8, u8, u8);

#[derive(Clone)]
struct Channel {
    exp: [u8; 256],
    bap: [u8; 256],
    coef: [f32; 256],
    /// Bins with coefficients: from 0, or the coupling start for the coupling channel.
    start: usize,
    end: usize,
    strategy: u8,
    short: bool,
    dither: bool,
    fine: i32,
    fast_gain: i32,
    /// Delta bit allocation mode (reuse, new, none) and its segments.
    delta: Vec<Delta>,
    coupled: bool,
    /// Coupling coordinate of each coupling sub-band.
    coords: [f32; 18],
    /// Amplitude of each enhanced coupling sub-band.
    ecpl_amps: [f32; 22],
    in_spx: bool,
    /// Spectral extension coordinate, and noise and signal blend of each band.
    spx_coords: [f32; 17],
    blend: [(f32, f32); 17],
    /// Notch attenuation code at the spectral extension borders.
    atten: Option<u8>,
    /// Adaptive hybrid transform: the six blocks' mantissas of each bin.
    aht: bool,
    pre: Vec<[f32; 6]>,
}

impl Default for Channel {
    fn default() -> Self {
        Self {
            exp: [0; 256],
            bap: [0; 256],
            coef: [0.0; 256],
            start: 0,
            end: 0,
            strategy: 0,
            short: false,
            dither: false,
            fine: 0,
            fast_gain: 0,
            delta: Vec::new(),
            coupled: false,
            coords: [0.0; 18],
            ecpl_amps: [0.0; 22],
            in_spx: false,
            spx_coords: [0.0; 17],
            blend: [(0.0, 0.0); 17],
            atten: None,
            aht: false,
            pre: Vec::new(),
        }
    }
}

impl Channel {
    /// Bit allocation pointers for the bins from the exponents, after the
    /// parametric model; `table` maps the masked level to a pointer.
    fn allocate(&mut self, a: &Allocation, fscod: usize, leak: Option<(i32, i32)>, table: &[u8; 64]) {
        let (start, end) = (self.start, self.end);
        if start >= end {
            return;
        }
        let fast_gain = FAST_GAIN[self.fast_gain as usize];
        let snr = (((a.coarse - 15) << 4) + self.fine) << 2;
        let mut psd = [0i32; 256];
        for bin in start..end {
            psd[bin] = 3072 - ((self.exp[bin] as i32) << 7);
        }
        let first = band_of(start);
        let last = band_of(end - 1) + 1;
        let mut band_psd = [0i32; 50];
        for band in first..last {
            let (lo, hi) = (BAND_START[band].max(start), BAND_START[band + 1].min(end));
            band_psd[band] = psd[lo + 1..hi].iter().fold(psd[lo], |acc, &p| log_add(acc, p));
        }
        let mut excite = [0i32; 50];
        let (mut fast, mut slow);
        let begin = if first == 0 {
            // A channel's last band has no next band to compare with: the
            // LFE's, and that of a channel in enhanced coupling that ends
            // below band 22.
            let mut low = low_comp(0, band_psd[0], band_psd[1], 0);
            excite[0] = band_psd[0] - fast_gain - low;
            low = low_comp(low, band_psd[1], band_psd[2], 1);
            excite[1] = band_psd[1] - fast_gain - low;
            let mut next = 7;
            (fast, slow) = (0, 0);
            for band in 2..7 {
                let cut = band + 1 >= last;
                if !cut {
                    low = low_comp(low, band_psd[band], band_psd[band + 1], band);
                }
                fast = band_psd[band] - fast_gain;
                slow = band_psd[band] - a.slow_gain;
                excite[band] = fast - low;
                if !cut && band_psd[band] <= band_psd[band + 1] {
                    next = band + 1;
                    break;
                }
            }
            for band in next..last.min(22) {
                if band + 1 < last {
                    low = low_comp(low, band_psd[band], band_psd[band + 1], band);
                }
                fast = (fast - a.fast_decay).max(band_psd[band] - fast_gain);
                slow = (slow - a.slow_decay).max(band_psd[band] - a.slow_gain);
                excite[band] = (fast - low).max(slow);
            }
            22
        } else {
            (fast, slow) = leak.unwrap_or((0, 0));
            first
        };
        for band in begin..last {
            fast = (fast - a.fast_decay).max(band_psd[band] - fast_gain);
            slow = (slow - a.slow_decay).max(band_psd[band] - a.slow_gain);
            excite[band] = fast.max(slow);
        }
        let mut mask = [0i32; 50];
        for band in first..last {
            if band_psd[band] < a.db_per_bit {
                excite[band] += (a.db_per_bit - band_psd[band]) >> 2;
            }
            mask[band] = excite[band].max(HEARING[fscod][band]);
        }
        let mut band = 0;
        for &(offset, length, code) in &self.delta {
            band += offset as usize;
            let delta = if code >= 4 { (code as i32 - 3) << 7 } else { (code as i32 - 4) << 7 };
            for _ in 0..length {
                if let Some(m) = mask.get_mut(band) {
                    *m += delta;
                }
                band += 1;
            }
        }
        for band in first..last {
            let m = ((mask[band] - snr - a.floor).max(0) & 0x1fe0) + a.floor;
            for bin in BAND_START[band].max(start)..BAND_START[band + 1].min(end) {
                self.bap[bin] = table[((psd[bin] - m) >> 5).clamp(0, 63) as usize];
            }
        }
    }
}

/// Coupling parameters kept from block to block.
#[derive(Clone, Copy, Default)]
struct Coupling {
    on: bool,
    /// First and past-the-last coupling sub-band.
    begin: usize,
    end: usize,
    /// Whether each sub-band joins the band below it.
    joined: [bool; 18],
    phase_on: bool,
    /// Phase flag of each sub-band.
    phase: [bool; 18],
    leak: (i32, i32),
    /// Enhanced coupling; `begin` and `end` then count its sub-bands, and its
    /// begin frequency code sets the rematrixing bands.
    enhanced: bool,
    ecpl_code: u32,
    ecpl_joined: [bool; 22],
}

impl Coupling {
    /// The bands: their first sub-band and sub-band count.
    fn bands(&self) -> Vec<(usize, usize)> {
        let joined: &[bool] = if self.enhanced { &self.ecpl_joined } else { &self.joined };
        let mut bands: Vec<(usize, usize)> = Vec::new();
        for sub in self.begin..self.end {
            match bands.last_mut() {
                Some(band) if joined[sub] => band.1 += 1,
                _ => bands.push((sub, 1)),
            }
        }
        bands
    }

    /// First bin of a sub-band.
    fn bin(&self, sub: usize) -> usize {
        if self.enhanced { ECPL_START[sub] } else { 37 + 12 * sub }
    }
}

/// Spectral extension parameters kept from block to block.
#[derive(Clone, Copy, Default)]
struct Spx {
    on: bool,
    /// First sub-band copied from, first and past-the-last extended sub-band.
    copy: usize,
    begin: usize,
    end: usize,
    joined: [bool; 18],
}

impl Spx {
    /// Bins in each band.
    fn bands(&self) -> Vec<usize> {
        let mut bands = vec![12];
        for sub in self.begin + 1..self.end {
            match bands.last_mut() {
                Some(size) if self.joined[sub] => *size += 12,
                _ => bands.push(12),
            }
        }
        bands
    }
}

/// Bit allocation pointers of the adaptive hybrid transform.
const HEBAP: [u8; 64] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15,
    15, 15, 15, 16, 16, 16, 16, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19,
];

/// Index bits of the vector quantizers by `hebap - 1`.
const VQ_BITS: [u32; 7] = [2, 3, 4, 5, 7, 8, 9];

/// Mantissa bits of the scalar quantizers by `hebap - 8`.
const HE_BITS: [u32; 12] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16];

/// Remapping constants of Table E.2.6 in 1.15 fixed point, by `hebap - 8`:
/// `a` for gain 1, then `a` and `b` of negative values for gains 2 and 4.
const GAQ_A1: [i16; 12] = [0x1249, 0x0889, 0x0421, 0x0208, 0x0102, 0x0081, 0x0040, 0x0020, 0x0010, 0x0008, 0x0002, 0x0000];
const GAQ_A2: [u16; 9] = [0xd555, 0xc925, 0xc444, 0xc211, 0xc104, 0xc081, 0xc040, 0xc020, 0xc010];
const GAQ_B2: [u16; 9] = [0xeaab, 0xd249, 0xc889, 0xc421, 0xc208, 0xc102, 0xc081, 0xc040, 0xc020];
const GAQ_A4: [u16; 9] = [0xedb7, 0xe666, 0xe319, 0xe186, 0xe0c2, 0xe060, 0xe030, 0xe018, 0xe00c];
const GAQ_B4: [u16; 9] = [0xfb6e, 0xeccd, 0xe632, 0xe30c, 0xe183, 0xe0c1, 0xe060, 0xe030, 0xe018];

fn fixed(v: u16) -> f32 {
    v as i16 as f32 / 32768.0
}

/// The six blocks of one bin from its transform over them.
fn idct6(x: [f32; 6]) -> [f32; 6] {
    static TABLE: std::sync::OnceLock<[[f32; 6]; 6]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        std::array::from_fn(|m| {
            std::array::from_fn(|j| if j == 0 { 1.0 } else { (2f64.sqrt() * (PI * (2 * m + 1) as f64 * j as f64 / 12.0).cos()) as f32 })
        })
    });
    std::array::from_fn(|m| (0..6).map(|j| table[m][j] * x[j]).sum())
}

/// Uniform noise in [-1, 1).
fn rand(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*seed as i32) as f32 / 2_147_483_648.0
}

/// One mantissa of the gain adaptive quantizer for `hebap` at log gain
/// `gain`.
fn gaq_mantissa(r: &mut Reader, hebap: usize, gain: u32) -> f32 {
    let bits = HE_BITS[hebap - 8];
    if gain == 0 {
        let x = r.signed(bits) as f32 / (1u32 << (bits - 1)) as f32;
        return x + x * GAQ_A1[hebap - 8] as f32 / 32768.0;
    }
    let small = bits - gain;
    let code = r.signed(small);
    if code != -(1 << (small - 1)) {
        return code as f32 / (1u32 << (bits - 1)) as f32;
    }
    let large = bits - 2 + gain;
    let x = r.signed(large) as f32 / (1u32 << (large - 1)) as f32;
    let i = hebap - 8;
    let (a, b) = if gain == 1 {
        (fixed(GAQ_A2[i]), if x >= 0.0 { 0.5 } else { fixed(GAQ_B2[i]) })
    } else {
        (fixed(GAQ_A4[i]), if x >= 0.0 { 0.25 } else { fixed(GAQ_B4[i]) })
    };
    x + a * x + b
}

/// Mantissas of the grouped quantizers waiting to be taken.
#[derive(Default)]
struct Groups {
    three: ([f32; 3], usize),
    five: ([f32; 3], usize),
    eleven: ([f32; 2], usize),
}

impl Groups {
    fn take(&mut self, r: &mut Reader, bap: u8) -> f32 {
        match bap {
            1 => {
                if self.three.1 == 0 {
                    let g = r.get(5);
                    self.three = ([g / 9, g % 9 / 3, g % 3].map(|m| (m as f32 - 1.0) * 2.0 / 3.0), 3);
                }
                self.three.1 -= 1;
                self.three.0[2 - self.three.1]
            }
            2 => {
                if self.five.1 == 0 {
                    let g = r.get(7);
                    self.five = ([g / 25, g % 25 / 5, g % 5].map(|m| (m as f32 - 2.0) * 2.0 / 5.0), 3);
                }
                self.five.1 -= 1;
                self.five.0[2 - self.five.1]
            }
            3 => (r.get(3) as f32 - 3.0) * 2.0 / 7.0,
            4 => {
                if self.eleven.1 == 0 {
                    let g = r.get(7);
                    self.eleven = ([g / 11, g % 11].map(|m| (m as f32 - 5.0) * 2.0 / 11.0), 2);
                }
                self.eleven.1 -= 1;
                self.eleven.0[1 - self.eleven.1]
            }
            5 => (r.get(4) as f32 - 7.0) * 2.0 / 15.0,
            _ => {
                let bits = MANTISSA_BITS[bap as usize];
                r.signed(bits) as f32 / (1u32 << (bits - 1)) as f32
            }
        }
    }
}

/// `2^-e` for every exponent.
fn scale(exp: u8) -> f32 {
    f32::from_bits((127 - exp as u32) << 23)
}

/// The inverse transform of TS 102 366 clause 6.9.4, with the window and
/// the overlap of the last block.
struct Transform {
    window: Vec<f32>,
    /// `-cos` and `-sin` of the long and the short pre- and post-twiddles.
    long: Vec<(f32, f32)>,
    short: Vec<(f32, f32)>,
    fft: [Fft; 2],
    re: [[f32; 128]; 2],
    im: [[f32; 128]; 2],
    x: [f32; 512],
}

impl Transform {
    fn new() -> Self {
        let twiddles = |count: usize, div: f64| -> Vec<(f32, f32)> {
            (0..count)
                .map(|k| {
                    let a = 2.0 * PI * (8 * k + 1) as f64 / div;
                    (-a.cos() as f32, -a.sin() as f32)
                })
                .collect()
        };
        Self {
            window: kbd_window(256, 5.0),
            long: twiddles(128, 4096.0),
            short: twiddles(64, 2048.0),
            fft: [Fft::new(128), Fft::new(64)],
            re: [[0.0; 128]; 2],
            im: [[0.0; 128]; 2],
            x: [0.0; 512],
        }
    }

    /// Inverse FFT of the first `n` values of `which`, unscaled.
    fn ifft(&mut self, which: usize, n: usize) {
        let (re, im) = (&mut self.re[which][..n], &mut self.im[which][..n]);
        im.iter_mut().for_each(|v| *v = -*v);
        self.fft[if n == 128 { 0 } else { 1 }].run(re, im);
        im.iter_mut().for_each(|v| *v = -*v);
    }

    /// 256 coefficients to 256 output samples.
    fn run(&mut self, coef: &[f32; 256], short: bool, delay: &mut [f32; 256], out: &mut [f32; 256]) {
        let (twiddles, n) = if short { (&self.short, 64) } else { (&self.long, 128) };
        for k in 0..n {
            let (c, s) = twiddles[k];
            for t in 0..if short { 2 } else { 1 } {
                let (a, b) = if short { (coef[254 - 4 * k + t], coef[4 * k + t]) } else { (coef[255 - 2 * k], coef[2 * k]) };
                self.re[t][k] = a * c - b * s;
                self.im[t][k] = b * c + a * s;
            }
        }
        for t in 0..if short { 2 } else { 1 } {
            self.ifft(t, n);
            let twiddles = if short { &self.short } else { &self.long };
            for (k, &(c, s)) in twiddles.iter().enumerate() {
                let (zr, zi) = (self.re[t][k], self.im[t][k]);
                (self.re[t][k], self.im[t][k]) = (zr * c - zi * s, zi * c + zr * s);
            }
        }
        let w = &self.window;
        let x = &mut self.x;
        let ([yr1, yr2], [yi1, yi2]) = (&self.re, &self.im);
        for n in 0..64 {
            if short {
                x[2 * n] = -yi1[n] * w[2 * n];
                x[2 * n + 1] = yr1[63 - n] * w[2 * n + 1];
                x[128 + 2 * n] = -yr1[n] * w[128 + 2 * n];
                x[129 + 2 * n] = yi1[63 - n] * w[129 + 2 * n];
                x[256 + 2 * n] = -yr2[n] * w[255 - 2 * n];
                x[257 + 2 * n] = yi2[63 - n] * w[254 - 2 * n];
                x[384 + 2 * n] = yi2[n] * w[127 - 2 * n];
                x[385 + 2 * n] = -yr2[63 - n] * w[126 - 2 * n];
            } else {
                let (yr, yi) = (yr1, yi1);
                x[2 * n] = -yi[64 + n] * w[2 * n];
                x[2 * n + 1] = yr[63 - n] * w[2 * n + 1];
                x[128 + 2 * n] = -yr[n] * w[128 + 2 * n];
                x[129 + 2 * n] = yi[127 - n] * w[129 + 2 * n];
                x[256 + 2 * n] = -yr[64 + n] * w[255 - 2 * n];
                x[257 + 2 * n] = yi[63 - n] * w[254 - 2 * n];
                x[384 + 2 * n] = yi[n] * w[127 - 2 * n];
                x[385 + 2 * n] = -yr[127 - n] * w[126 - 2 * n];
            }
        }
        for n in 0..256 {
            out[n] = 2.0 * (x[n] + delay[n]);
            delay[n] = x[256 + n];
        }
    }
}

/// Decoded blocks of one frame: 256 samples of each channel, the LFE at
/// [`LFE`].
type Blocks = Vec<[[f32; 256]; 6]>;

/// The state of one substream.
struct Stream {
    ch: [Channel; 7],
    coupling: Coupling,
    spx: Spx,
    allocation: Allocation,
    remat: [bool; 4],
    delay: [[f32; 256]; 6],
    seed: u32,
    first_cpl: [bool; 5],
    first_spx: [bool; 5],
    first_leak: bool,
}

impl Stream {
    fn new() -> Self {
        Self {
            ch: Default::default(),
            coupling: Coupling::default(),
            spx: Spx::default(),
            allocation: Allocation::default(),
            remat: [false; 4],
            delay: [[0.0; 256]; 6],
            seed: 1,
            first_cpl: [true; 5],
            first_spx: [true; 5],
            first_leak: true,
        }
    }

    fn dither(&mut self) -> f32 {
        rand(&mut self.seed) * 0.707
    }

    /// Decodes a sync frame; gives its blocks and its channel map.
    fn frame(&mut self, transform: &mut Transform, data: &[u8], h: &Header) -> Result<(Blocks, Option<u16>), Broken> {
        let mut r = Reader::new(data);
        let f = Frame::read(&mut r, h)?;
        self.start(&f);
        let mut pcm = vec![[[0f32; 256]; 6]; f.blocks];
        for (blk, out) in pcm.iter_mut().enumerate() {
            self.block(&mut r, &f, blk)?;
            for ch in (0..f.nf).chain(f.lfe.then_some(LFE)) {
                let c = &self.ch[ch];
                transform.run(&c.coef, c.short && ch != LFE, &mut self.delay[ch], &mut out[ch]);
            }
        }
        if r.over() { Err(Broken) } else { Ok((pcm, f.chanmap)) }
    }

    /// The frame-wide state before the first block.
    fn start(&mut self, f: &Frame) {
        if f.eac3 {
            self.first_cpl = [true; 5];
            self.first_spx = [true; 5];
            self.first_leak = true;
            self.coupling.joined = DEFAULT_CPL_BANDS;
            self.coupling.ecpl_joined = DEFAULT_ECPL_BANDS;
            self.spx.joined = DEFAULT_SPX_BANDS;
        }
        for ch in 0..7 {
            let c = &mut self.ch[ch];
            c.aht = f.aht[ch];
            c.atten = f.attenuation.get(ch).copied().flatten();
        }
    }

    /// Reads one audio block and leaves its coefficients in the channels.
    fn block(&mut self, r: &mut Reader, f: &Frame, blk: usize) -> Result<(), Broken> {
        let (nf, acmod, lfe, e) = (f.nf, f.acmod, f.lfe, f.eac3);
        let first = blk == 0;
        for ch in 0..nf {
            self.ch[ch].short = f.block_switch && r.flag();
        }
        for ch in 0..nf {
            self.ch[ch].dither = !f.dither_flags || r.flag();
        }
        // Dynamic range words: the full range is kept.
        for _ in 0..if acmod == 0 { 2 } else { 1 } {
            if r.flag() {
                r.skip(8);
            }
        }
        if e {
            self.spx_strategy(r, nf, acmod, first)?;
        }
        let cpl_strategy = if e { f.cpl_exists[blk] } else { r.flag() };
        if cpl_strategy {
            let cpl = &mut self.coupling;
            cpl.on = if e { f.cpl_in_use[blk] } else { r.flag() };
            if cpl.on {
                cpl.enhanced = e && r.flag();
                for ch in 0..nf {
                    self.ch[ch].coupled = (e && acmod == 2) || r.flag();
                }
                if cpl.enhanced {
                    cpl.phase_on = false;
                    let code = r.get(4);
                    let begin = match code {
                        0..3 => code * 2,
                        3..13 => code + 2,
                        _ => code * 2 - 10,
                    } as usize;
                    // With spectral extension the coupled range ends where it begins.
                    let end = if self.spx.on { self.spx.begin + 3 } else { r.get(4) as usize + 7 };
                    if end <= begin || end > 22 {
                        return Err(Broken);
                    }
                    (cpl.begin, cpl.end, cpl.ecpl_code) = (begin, end, code);
                    if r.flag() {
                        for sub in (begin + 1).max(9)..end {
                            cpl.ecpl_joined[sub] = r.flag();
                        }
                    }
                } else {
                    cpl.phase_on = acmod == 2 && r.flag();
                    let begin = r.get(4) as usize;
                    let end = if e && self.spx.on { self.spx.begin - 1 } else { r.get(4) as usize + 3 };
                    if end <= begin {
                        return Err(Broken);
                    }
                    (cpl.begin, cpl.end) = (begin, end);
                    if !e || r.flag() {
                        for sub in begin + 1..end {
                            cpl.joined[sub] = r.flag();
                        }
                    }
                }
                let (start, end) = (cpl.bin(cpl.begin), cpl.bin(cpl.end));
                let c = &mut self.ch[CPL];
                (c.start, c.end) = (start, end);
            } else {
                for ch in 0..nf {
                    self.ch[ch].coupled = false;
                    self.first_cpl[ch] = true;
                }
                self.first_leak = true;
                cpl.phase_on = false;
                cpl.enhanced = false;
            }
        } else if first && !e {
            return Err(Broken);
        }
        let cpl = self.coupling;
        if cpl.on && cpl.enhanced {
            // Angle interpolation, angles and chaos, and transient flags are
            // reserved fields now, with the widths of the 2008 edition; the
            // 2017 edition's 9 * (bands - 1) doesn't parse real streams.
            let bands = cpl.bands();
            r.skip(1);
            let mut first_in = true;
            for ch in 0..nf {
                if !self.ch[ch].coupled {
                    self.first_cpl[ch] = true;
                    continue;
                }
                let forced = std::mem::take(&mut self.first_cpl[ch]);
                let amplitudes = forced || r.flag();
                let reserved = !first_in && (forced || r.flag());
                if amplitudes {
                    let c = &mut self.ch[ch];
                    for &(sub, count) in &bands {
                        c.ecpl_amps[sub..sub + count].fill(ecpl_amplitude(r.get(5)));
                    }
                }
                if reserved {
                    r.skip(9 * bands.len());
                }
                if !first_in {
                    r.skip(1);
                }
                first_in = false;
            }
        } else if cpl.on {
            let bands = cpl.bands();
            let mut any = false;
            for ch in 0..nf {
                if !self.ch[ch].coupled {
                    self.first_cpl[ch] = true;
                    continue;
                }
                let forced = e && std::mem::take(&mut self.first_cpl[ch]);
                if !forced && !r.flag() {
                    continue;
                }
                any = true;
                let c = &mut self.ch[ch];
                let master = 3 * r.get(2) as i32;
                for &(sub, count) in &bands {
                    let exp = r.get(4) as i32;
                    let mant = r.get(4) as f32;
                    let value = if exp == 15 { mant / 16.0 } else { (mant + 16.0) / 32.0 };
                    let value = value * (-(exp + master) as f32).exp2();
                    c.coords[sub..sub + count].fill(value);
                }
            }
            if acmod == 2 && any {
                for &(sub, count) in &bands {
                    let flag = cpl.phase_on && r.flag();
                    self.coupling.phase[sub..sub + count].fill(flag);
                }
            }
        }
        if acmod == 2 {
            if (e && first) || r.flag() {
                let bands = if cpl.on && cpl.enhanced {
                    match cpl.ecpl_code {
                        0..3 => cpl.ecpl_code as usize,
                        3 | 4 => 3,
                        _ => 4,
                    }
                } else if cpl.on {
                    match cpl.begin {
                        0 => 2,
                        1 | 2 => 3,
                        _ => 4,
                    }
                } else if self.spx.on && self.spx.begin < 4 {
                    3
                } else {
                    4
                };
                self.remat = [false; 4];
                for flag in &mut self.remat[..bands] {
                    *flag = r.flag();
                }
            } else if first {
                return Err(Broken);
            }
        }
        // Exponent strategies and bandwidths.
        if e {
            let all = (0..nf).chain(lfe.then_some(LFE)).chain(cpl.on.then_some(CPL));
            for ch in all {
                self.ch[ch].strategy = f.strategy[blk][ch];
            }
        } else {
            if cpl.on {
                self.ch[CPL].strategy = r.get(2) as u8;
            }
            for ch in 0..nf {
                self.ch[ch].strategy = r.get(2) as u8;
            }
            if lfe {
                self.ch[LFE].strategy = r.get(1) as u8;
            }
        }
        if lfe {
            self.ch[LFE].end = 7;
        }
        let spx = self.spx;
        for ch in 0..nf {
            let c = &mut self.ch[ch];
            if c.coupled {
                c.end = cpl.bin(cpl.begin);
            } else if spx.on && c.in_spx {
                c.end = 25 + 12 * spx.begin;
            } else if c.strategy != 0 {
                let code = r.get(6) as usize;
                if code > 60 {
                    return Err(Broken);
                }
                c.end = 37 + 3 * (code + 12);
            }
        }
        // Exponents.
        let strategies = (0..nf).chain(lfe.then_some(LFE)).chain(cpl.on.then_some(CPL));
        for ch in strategies {
            if self.ch[ch].strategy == 0 && first {
                return Err(Broken);
            }
        }
        if cpl.on && self.ch[CPL].strategy != 0 {
            let c = &mut self.ch[CPL];
            let size = 1 << (c.strategy - 1);
            let abs = (r.get(4) << 1) as u8;
            let groups = (c.end - c.start) / (3 * size);
            exponents(r, groups, abs, size, &mut c.exp[c.start..])?;
        }
        for ch in 0..nf {
            let c = &mut self.ch[ch];
            if c.strategy != 0 {
                let size = 1 << (c.strategy - 1);
                let groups = (c.end - 1 + 3 * size - 3) / (3 * size);
                c.exp[0] = r.get(4) as u8;
                let abs = c.exp[0];
                exponents(r, groups, abs, size, &mut c.exp[1..])?;
                r.skip(2);
            }
        }
        if lfe && self.ch[LFE].strategy != 0 {
            let c = &mut self.ch[LFE];
            c.exp[0] = r.get(4) as u8;
            let abs = c.exp[0];
            exponents(r, 2, abs, 1, &mut c.exp[1..])?;
        }
        // Bit allocation parameters.
        let a = &mut self.allocation;
        if e && !f.allocation {
            (a.slow_decay, a.fast_decay, a.slow_gain) = (SLOW_DECAY[2], FAST_DECAY[1], SLOW_GAIN[1]);
            (a.db_per_bit, a.floor) = (DB_PER_BIT[2], FLOOR[7]);
        } else if r.flag() {
            a.slow_decay = SLOW_DECAY[r.get(2) as usize];
            a.fast_decay = FAST_DECAY[r.get(2) as usize];
            a.slow_gain = SLOW_GAIN[r.get(2) as usize];
            a.db_per_bit = DB_PER_BIT[r.get(2) as usize];
            a.floor = FLOOR[r.get(3) as usize];
        } else if first {
            return Err(Broken);
        }
        let all: Vec<usize> = cpl.on.then_some(CPL).into_iter().chain(0..nf).chain(lfe.then_some(LFE)).collect();
        if e {
            match f.snr.0 {
                0 => {
                    a.coarse = f.snr.1;
                    for &ch in &all {
                        self.ch[ch].fine = f.snr.2;
                    }
                }
                strategy => {
                    if first || r.flag() {
                        a.coarse = r.get(6) as i32;
                        let fine = if strategy == 1 { Some(r.get(4) as i32) } else { None };
                        for &ch in &all {
                            self.ch[ch].fine = fine.unwrap_or_else(|| r.get(4) as i32);
                        }
                    }
                }
            }
            let gains = f.fast_gains && r.flag();
            for &ch in &all {
                self.ch[ch].fast_gain = if gains { r.get(3) as i32 } else { 4 };
            }
            if f.kind == 0 && r.flag() {
                r.skip(10);
            }
        } else if r.flag() {
            a.coarse = r.get(6) as i32;
            for &ch in &all {
                self.ch[ch].fine = r.get(4) as i32;
                self.ch[ch].fast_gain = r.get(3) as i32;
            }
        } else if first {
            return Err(Broken);
        }
        if cpl.on {
            let forced = e && std::mem::take(&mut self.first_leak);
            if forced || r.flag() {
                let fast = r.get(3) as i32;
                let slow = r.get(3) as i32;
                self.coupling.leak = ((fast << 8) + 768, (slow << 8) + 768);
            } else if first {
                return Err(Broken);
            }
        }
        // Delta bit allocation.
        let delta_channels: Vec<usize> = cpl.on.then_some(CPL).into_iter().chain(0..nf).collect();
        if (!e || f.delta) && r.flag() {
            let mut modes = [0u8; 7];
            for &ch in &delta_channels {
                modes[ch] = r.get(2) as u8;
            }
            for &ch in &delta_channels {
                match modes[ch] {
                    1 => {
                        let segments = r.get(3) + 1;
                        self.ch[ch].delta = (0..segments).map(|_| (r.get(5) as u8, r.get(4) as u8, r.get(3) as u8)).collect();
                    }
                    2 => self.ch[ch].delta.clear(),
                    3 => return Err(Broken),
                    _ => {}
                }
            }
        } else if first {
            for &ch in &delta_channels {
                self.ch[ch].delta.clear();
            }
        }
        if (!e || f.skip_fields) && r.flag() {
            let len = r.get(9) as usize;
            r.skip(len * 8);
        }
        // Bit allocation; the hybrid transform's once a frame.
        let silent = self.allocation.coarse == 0 && all.iter().all(|&ch| self.ch[ch].fine == 0);
        for &ch in &all {
            let c = &mut self.ch[ch];
            if c.aht && !first {
                continue;
            }
            if silent {
                c.bap.fill(0);
            } else {
                let leak = (ch == CPL).then_some(self.coupling.leak);
                c.allocate(&self.allocation, f.fscod, leak, if c.aht { &HEBAP } else { &BAP });
            }
        }
        // Mantissas.
        let mut groups = Groups::default();
        let mut got_coupling = false;
        let order = (0..nf).flat_map(|ch| {
            let cpl_here = cpl.on && self.ch[ch].coupled && !std::mem::replace(&mut got_coupling, true);
            std::iter::once(ch).chain(cpl_here.then_some(CPL))
        });
        let order: Vec<usize> = order.chain(lfe.then_some(LFE)).collect();
        for ch in order {
            let dither = ch < 5 && self.ch[ch].dither;
            if !self.ch[ch].aht {
                self.mantissas(r, ch, &mut groups, dither);
                continue;
            }
            if first {
                self.aht_mantissas(r, ch, dither);
            }
            let c = &mut self.ch[ch];
            for bin in c.start..c.end {
                c.coef[bin] = c.pre[bin][blk] * scale(c.exp[bin]);
            }
            let end = c.end;
            c.coef[end..].fill(0.0);
        }
        if cpl.on {
            self.decouple(nf, acmod == 2);
        }
        if acmod == 2 {
            let limit = self.ch[0].end.min(self.ch[1].end);
            const EDGES: [usize; 5] = [13, 25, 37, 61, 253];
            for band in 0..4 {
                if !self.remat[band] {
                    continue;
                }
                for bin in EDGES[band]..EDGES[band + 1].min(limit) {
                    let (l, r) = (self.ch[0].coef[bin], self.ch[1].coef[bin]);
                    self.ch[0].coef[bin] = l + r;
                    self.ch[1].coef[bin] = l - r;
                }
            }
        }
        if spx.on {
            for ch in 0..nf {
                if self.ch[ch].in_spx {
                    self.extend(ch);
                }
            }
        }
        if r.over() { Err(Broken) } else { Ok(()) }
    }

    /// The spectral extension strategy and coordinates of a block.
    fn spx_strategy(&mut self, r: &mut Reader, nf: usize, acmod: u8, first: bool) -> Result<(), Broken> {
        if first || r.flag() {
            self.spx.on = r.flag();
            if self.spx.on {
                for ch in 0..nf {
                    self.ch[ch].in_spx = acmod == 1 || r.flag();
                }
                let copy = r.get(2) as usize;
                let (begin, end) = (r.get(3) as usize, r.get(3) as usize);
                let begin = if begin < 6 { begin + 2 } else { begin * 2 - 3 };
                let end = if end < 3 { end + 5 } else { end * 2 + 3 };
                if begin >= end || copy >= begin {
                    return Err(Broken);
                }
                (self.spx.copy, self.spx.begin, self.spx.end) = (copy, begin, end);
                if r.flag() {
                    for sub in begin + 1..end {
                        self.spx.joined[sub] = r.flag();
                    }
                }
            } else {
                for ch in 0..nf {
                    self.ch[ch].in_spx = false;
                    self.first_spx[ch] = true;
                }
            }
        }
        if !self.spx.on {
            return Ok(());
        }
        let bands = self.spx.bands();
        let top = (25 + 12 * self.spx.end) as f32;
        for ch in 0..nf {
            if !self.ch[ch].in_spx {
                self.first_spx[ch] = true;
                continue;
            }
            if !std::mem::take(&mut self.first_spx[ch]) && !r.flag() {
                continue;
            }
            let c = &mut self.ch[ch];
            let blend = r.get(5) as f32 / 32.0;
            let master = 3 * r.get(2) as i32;
            let mut bin = 25 + 12 * self.spx.begin;
            for (band, &size) in bands.iter().enumerate() {
                let exp = r.get(4) as i32;
                let mant = r.get(2) as f32;
                let value = if exp == 15 { mant / 4.0 } else { (mant + 4.0) / 8.0 };
                c.spx_coords[band] = value * (-(exp + master) as f32).exp2();
                let ratio = ((bin as f32 + 0.5 * size as f32) / top - blend).clamp(0.0, 1.0);
                c.blend[band] = (ratio.sqrt(), (1.0 - ratio).sqrt());
                bin += size;
            }
        }
        Ok(())
    }

    fn mantissas(&mut self, r: &mut Reader, ch: usize, groups: &mut Groups, dither: bool) {
        let (start, end) = (self.ch[ch].start, self.ch[ch].end);
        for bin in start..end {
            let bap = self.ch[ch].bap[bin];
            let m = match bap {
                0 if dither => self.dither(),
                0 => 0.0,
                _ => groups.take(r, bap),
            };
            let c = &mut self.ch[ch];
            c.coef[bin] = m * scale(c.exp[bin]);
        }
        self.ch[ch].coef[end..].fill(0.0);
    }

    /// The hybrid transform mantissas of all six blocks, read with the
    /// first.
    fn aht_mantissas(&mut self, r: &mut Reader, ch: usize, dither: bool) {
        let (start, end) = (self.ch[ch].start, self.ch[ch].end);
        let mode = r.get(2);
        let end_bap = if mode < 2 { 12 } else { 17 };
        let mut gains = [0u8; 256];
        let active: Vec<usize> = (start..end).filter(|&bin| mode != 0 && (8..end_bap).contains(&self.ch[ch].bap[bin])).collect();
        match mode {
            1 | 2 => {
                for &bin in &active {
                    gains[bin] = if r.flag() { mode as u8 } else { 0 };
                }
            }
            3 => {
                for triplet in active.chunks(3) {
                    let g = r.get(5);
                    for (&bin, gain) in triplet.iter().zip([g / 9, g % 9 / 3, g % 3]) {
                        gains[bin] = gain.min(2) as u8;
                    }
                }
            }
            _ => {}
        }
        let mut pre = vec![[0f32; 6]; 256];
        for bin in start..end {
            let hebap = self.ch[ch].bap[bin] as usize;
            let x: [f32; 6] = match hebap {
                // Dither goes after the transform, at the level of the other blocks.
                0 if dither => {
                    pre[bin] = std::array::from_fn(|_| self.dither());
                    continue;
                }
                0 => [0.0; 6],
                1..=7 => vq::VQ[hebap - 1][r.get(VQ_BITS[hebap - 1]) as usize].map(|v| v as f32 / 32768.0),
                _ => std::array::from_fn(|_| gaq_mantissa(r, hebap, gains[bin] as u32)),
            };
            pre[bin] = idct6(x);
        }
        self.ch[ch].pre = pre;
    }

    /// The coupled channels' bins from the coupling channel.
    fn decouple(&mut self, nf: usize, stereo: bool) {
        let cpl = self.coupling;
        for ch in 0..nf {
            if !self.ch[ch].coupled {
                continue;
            }
            for sub in cpl.begin..cpl.end {
                let mut co = if cpl.enhanced { self.ch[ch].ecpl_amps[sub] } else { self.ch[ch].coords[sub] * 8.0 };
                if stereo && ch == 1 && cpl.phase_on && cpl.phase[sub] {
                    co = -co;
                }
                for bin in cpl.bin(sub)..cpl.bin(sub + 1) {
                    let value = if self.ch[CPL].bap[bin] == 0 {
                        if self.ch[ch].dither { self.dither() * scale(self.ch[CPL].exp[bin]) } else { 0.0 }
                    } else {
                        self.ch[CPL].coef[bin]
                    };
                    self.ch[ch].coef[bin] = value * co;
                }
            }
            let end = cpl.bin(cpl.end);
            self.ch[ch].coef[end..].fill(0.0);
        }
    }

    /// Synthesizes a channel's bins above the spectral extension begin
    /// frequency from its lower bins and noise.
    fn extend(&mut self, ch: usize) {
        let spx = self.spx;
        let bands = spx.bands();
        let c = &mut self.ch[ch];
        let (copy_start, copy_end) = (25 + 12 * spx.copy, 25 + 12 * spx.begin);
        let mut wrapped = [false; 17];
        let (mut copy, mut insert) = (copy_start, copy_end);
        for (band, &size) in bands.iter().enumerate() {
            if copy + size > copy_end {
                copy = copy_start;
                wrapped[band] = true;
            }
            for _ in 0..size {
                if copy == copy_end {
                    copy = copy_start;
                }
                c.coef[insert] = c.coef[copy];
                insert += 1;
                copy += 1;
            }
        }
        let mut rms = [0f32; 17];
        let mut bin = copy_end;
        for (band, &size) in bands.iter().enumerate() {
            rms[band] = (c.coef[bin..bin + size].iter().map(|v| v * v).sum::<f32>() / size as f32).sqrt();
            bin += size;
        }
        if let Some(code) = c.atten {
            let t: [f32; 3] = std::array::from_fn(|j| (-((code as f32 + 1.0) * (j as f32 + 1.0)) / 15.0).exp2());
            let notch = [t[0], t[1], t[2], t[1], t[0]];
            let mut at = copy_end;
            for (band, &size) in bands.iter().enumerate() {
                if band == 0 || wrapped[band] {
                    for (k, &gain) in notch.iter().enumerate() {
                        c.coef[at - 2 + k] *= gain;
                    }
                }
                at += size;
            }
        }
        let mut bin = copy_end;
        for (band, &size) in bands.iter().enumerate() {
            let (noise, signal) = c.blend[band];
            let noise = rms[band] * noise * 3f32.sqrt();
            let scale = c.spx_coords[band] * 32.0;
            for v in &mut c.coef[bin..bin + size] {
                *v = (*v * signal + rand(&mut self.seed) * noise) * scale;
            }
            bin += size;
        }
    }
}

pub(crate) struct Ac3Decoder {
    /// The independent substream, then the dependent ones by their id.
    streams: Vec<Stream>,
    transform: Transform,
    /// Every place decoded so far; the output layout follows them.
    places: Vec<Place>,
    format: Option<(u32, u16)>,
}

impl Ac3Decoder {
    pub fn new() -> Self {
        Self { streams: Vec::new(), transform: Transform::new(), places: Vec::new(), format: None }
    }

    /// Rate and channels of the last frame decoded.
    pub fn format(&self) -> Option<(u32, u16)> {
        self.format
    }

    /// Forgets the overlap, for a seek.
    pub fn reset(&mut self) {
        for s in &mut self.streams {
            s.delay = [[0.0; 256]; 6];
        }
    }

    /// The sync frames in `data` to interleaved samples in speaker mask
    /// order. Each independent frame of the first programme is decoded with
    /// the dependent frames after it; other programmes are skipped, and a
    /// broken frame comes out as silence.
    pub fn decode(&mut self, data: &[u8]) -> Result<Vec<f32>, Broken> {
        let mut frames = Vec::new();
        let mut at = 0;
        while let Some(header) = data.get(at..).and_then(Header::parse) {
            // A cut frame ends the packet.
            let Some(frame) = data.get(at..at + header.size) else { break };
            frames.push((header, frame));
            at += header.size;
        }
        if frames.is_empty() {
            return Err(Broken);
        }
        let mut out = Vec::new();
        let mut i = 0;
        while i < frames.len() {
            let mut j = i + 1;
            while j < frames.len() && frames[j].0.kind == 1 {
                j += 1;
            }
            if frames[i].0.kind != 1 && frames[i].0.substream == 0 {
                self.group(&frames[i..j], &mut out);
            }
            i = j;
        }
        Ok(out)
    }

    fn group(&mut self, frames: &[(Header, &[u8])], out: &mut Vec<f32>) {
        let first = frames[0].0;
        let mut decoded = Vec::new();
        // Each place's decoded frame and channel; later substreams replace
        // earlier ones.
        let mut sources: Vec<(Place, usize, usize)> = Vec::new();
        let mut ok = true;
        for (k, &(h, frame)) in frames.iter().enumerate() {
            let index = if k == 0 { 0 } else { 1 + h.substream as usize };
            while self.streams.len() <= index {
                self.streams.push(Stream::new());
            }
            if crc16(&frame[2..]) != 0 || h.blocks != first.blocks {
                ok = false;
                break;
            }
            let Ok((pcm, chanmap)) = self.streams[index].frame(&mut self.transform, frame, &h) else {
                ok = false;
                break;
            };
            let places = if k == 0 { places(h.acmod, h.lfe) } else { dependent_places(&h, chanmap) };
            let coded = (0..CHANNELS[h.acmod as usize]).chain(h.lfe.then_some(LFE));
            for (place, ch) in places.into_iter().zip(coded) {
                if place == Place::Other {
                    continue;
                }
                sources.retain(|s| s.0 != place);
                sources.push((place, decoded.len(), ch));
            }
            decoded.push(pcm);
        }
        if ok {
            for s in &sources {
                if !self.places.contains(&s.0) {
                    self.places.push(s.0);
                }
            }
        } else if self.places.is_empty() {
            self.places = places(first.acmod, first.lfe);
        }
        let layout = output(&self.places);
        self.format = Some((first.rate, layout.len() as u16));
        let samples = 256 * first.blocks;
        if !ok {
            out.resize(out.len() + samples * layout.len(), 0.0);
            self.reset();
            return;
        }
        let from: Vec<Option<(usize, usize)>> =
            self.places.iter().map(|p| sources.iter().find(|s| s.0 == *p).map(|s| (s.1, s.2))).collect();
        for blk in 0..first.blocks {
            for n in 0..256 {
                out.extend(layout.iter().map(|slot| {
                    let sum: f32 = slot.iter().filter_map(|&(i, gain)| from[i].map(|(k, ch)| decoded[k][blk][ch][n] * gain)).sum();
                    sum.clamp(-1.0, 1.0)
                }));
            }
        }
    }
}

/// Skips the AC-3 sync info and bit stream information up to the first
/// audio block; gives the sample rate code.
fn bsi(r: &mut Reader, acmod: u8) -> usize {
    r.skip(16 + 16);
    let fscod = r.get(2) as usize;
    r.skip(6 + 5 + 3 + 3 + mix_bits(acmod) + 1);
    for _ in 0..if acmod == 0 { 2 } else { 1 } {
        r.skip(5);
        if r.flag() {
            r.skip(8);
        }
        if r.flag() {
            r.skip(8);
        }
        if r.flag() {
            r.skip(7);
        }
    }
    r.skip(2);
    for _ in 0..2 {
        if r.flag() {
            r.skip(14);
        }
    }
    if r.flag() {
        let len = r.get(6) as usize;
        r.skip((len + 1) * 8);
    }
    fscod
}

/// `groups` grouped differential exponents after the absolute one, each
/// repeated `size` times.
fn exponents(r: &mut Reader, groups: usize, abs: u8, size: usize, out: &mut [u8]) -> Result<(), Broken> {
    let mut prev = abs as i32;
    let mut at = 0;
    for _ in 0..groups {
        let g = r.get(7);
        if g >= 125 {
            return Err(Broken);
        }
        for m in [g / 25, g % 25 / 5, g % 5] {
            prev += m as i32 - 2;
            if !(0..=24).contains(&prev) {
                return Err(Broken);
            }
            out.get_mut(at..at + size).ok_or(Broken)?.fill(prev as u8);
            at += size;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The forward transform of TS 102 366 clause 7.2.3.2 on a windowed block.
    fn forward(x: &[f64], alpha: f64) -> Vec<f64> {
        let n = x.len() as f64;
        (0..x.len() / 2)
            .map(|k| {
                let k = k as f64;
                -2.0 / n
                    * x.iter()
                        .enumerate()
                        .map(|(i, &v)| {
                            let i = i as f64;
                            v * (2.0 * PI / (4.0 * n) * (2.0 * i + 1.0) * (2.0 * k + 1.0) + PI / 4.0 * (2.0 * k + 1.0) * (1.0 + alpha)).cos()
                        })
                        .sum::<f64>()
            })
            .collect()
    }

    #[test]
    fn transform_reconstructs_long_and_short_blocks() {
        let mut t = Transform::new();
        let w: Vec<f64> = t.window.iter().map(|&v| v as f64).collect();
        let window = |i: usize| if i < 256 { w[i] } else { w[511 - i] };
        let signal: Vec<f64> = (0..256 * 7).map(|i| ((i * 7919 % 1000) as f64 / 1000.0 - 0.5) * 0.5).collect();
        let pattern = [false, true, true, false, true, false];
        let mut delay = [0f32; 256];
        let mut out = [0f32; 256];
        let mut got = Vec::new();
        for (b, &short) in pattern.iter().enumerate() {
            let block: Vec<f64> = (0..512).map(|i| signal[b * 256 + i] * window(i)).collect();
            let coef: Vec<f64> = if short {
                let (a, c) = (forward(&block[..256], -1.0), forward(&block[256..], 1.0));
                (0..256).map(|k| if k % 2 == 0 { a[k / 2] } else { c[k / 2] }).collect()
            } else {
                forward(&block, 0.0)
            };
            let coef: [f32; 256] = std::array::from_fn(|k| coef[k] as f32);
            t.run(&coef, short, &mut delay, &mut out);
            got.extend_from_slice(&out);
        }
        // Each block's output finishes the samples the last block started.
        for (i, &v) in got.iter().enumerate().skip(256) {
            assert!((v as f64 - signal[i]).abs() < 1e-4, "sample {i}: {v} vs {}", signal[i]);
        }
    }

    #[test]
    fn window_is_the_standard_table() {
        let w = kbd_window(256, 5.0);
        for (i, expected) in [(0, 0.00014), (1, 0.00024), (100, 0.44030), (200, 0.99558), (255, 1.0)] {
            assert!((w[i] - expected).abs() < 6e-6, "{i}: {}", w[i]);
        }
    }

    #[test]
    fn channels_follow_the_layouts() {
        assert_eq!(output(&places(7, true)).len(), 6);
        assert_eq!(output(&places(2, false)), vec![vec![(0, 1.0)], vec![(1, 1.0)]]);
        // L C R to FL FR FC.
        assert_eq!(output(&places(3, false)).iter().map(|s| s[0].0).collect::<Vec<_>>(), [0, 2, 1]);
        // L R S: the surround to both backs.
        let quad = output(&places(4, false));
        assert_eq!((quad[2][0].0, quad[3][0].0), (2, 2));
        assert_eq!(output(&places(1, false)).len(), 1);
        // Rear surrounds make 7.1 with the surrounds at the sides.
        let mut wide = places(7, true);
        wide.extend([Place::Lrs, Place::Rrs]);
        let wide = output(&wide);
        assert_eq!(wide.len(), 8);
        assert_eq!((wide[4][0].0, wide[6][0].0), (6, 3));
        // A centre surround makes 6.1.
        let mut back = places(7, true);
        back.push(Place::Cs);
        let back = output(&back);
        assert_eq!(back.len(), 7);
        assert_eq!((back[4][0].0, back[6][0].0), (3, 6));
    }

    /// A file's one track and its audio, decoded.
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
    fn purity(samples: &[f32], channels: usize, channel: usize, freq: f64, rate: f64) -> f64 {
        let x: Vec<f64> = samples.iter().skip(channel).step_by(channels).map(|&v| v as f64).collect();
        // Past the encoder delay, before the tone ends.
        let x = &x[1024..10_000];
        let (mut re, mut im, mut energy) = (0.0, 0.0, 0.0);
        for (n, &v) in x.iter().enumerate() {
            let w = 2.0 * PI * freq * n as f64 / rate;
            (re, im, energy) = (re + v * w.cos(), im + v * w.sin(), energy + v * v);
        }
        2.0 * (re * re + im * im) / (x.len() as f64 * energy)
    }

    #[test]
    fn decodes_each_channel_of_a_5_1_file() {
        let (kind, format, got) = decode_file(include_bytes!("../demuxer/testdata/sine.ac3"));
        assert!(matches!(kind, crate::TrackKind::Audio { codec: crate::AudioCodec::Ac3, sample_rate: 48_000, channels: 6 }));
        assert_eq!(format, (48_000, 6));
        assert!(got.len() >= 12_000 * 6);
        // A tone of its own in each, in speaker mask order.
        for (channel, freq) in [300.0, 500.0, 700.0, 60.0, 900.0, 1100.0].into_iter().enumerate() {
            let p = purity(&got, 6, channel, freq, 48_000.0);
            assert!(p > 0.98, "channel {channel}: {p}");
        }
    }

    #[test]
    fn decodes_a_bare_e_ac3_file() {
        let (kind, format, got) = decode_file(include_bytes!("../demuxer/testdata/sine.eac3"));
        assert!(matches!(kind, crate::TrackKind::Audio { codec: crate::AudioCodec::Eac3, sample_rate: 44_100, channels: 2 }));
        assert_eq!(format, (44_100, 2));
        for (channel, freq) in [440.0, 660.0].into_iter().enumerate() {
            let p = purity(&got, 2, channel, freq, 44_100.0);
            assert!(p > 0.98, "channel {channel}: {p}");
        }
    }

    #[test]
    fn describes_streams_for_mp4() {
        // As another muxer writes them for these files.
        let ac3 = specific(include_bytes!("../demuxer/testdata/sine.ac3")).unwrap();
        assert_eq!(ac3, [0x10, 0x3d, 0x40]);
        assert_eq!(specific_format(false, &ac3), Some((48_000, 6)));
        let eac3 = include_bytes!("../demuxer/testdata/sine.eac3");
        let body = specific(&eac3[..Header::parse(eac3).unwrap().size]).unwrap();
        assert_eq!(body[2..], [0x60, 0x04, 0x00]);
        assert_eq!(specific_format(true, &body), Some((44_100, 2)));
    }

    #[test]
    fn enhanced_coupling_amplitudes_and_bands() {
        // Table E.2.10: 1.5 dB steps from 0 dB, 31 is silence.
        assert_eq!(ecpl_amplitude(0), 1.0);
        assert_eq!(ecpl_amplitude(4), 0.5);
        assert_eq!(ecpl_amplitude(5), 27.0 / 64.0);
        assert_eq!(ecpl_amplitude(30), 23.0 / 32.0 / 128.0);
        assert_eq!(ecpl_amplitude(31), 0.0);
        for code in 1..31 {
            let db = 20.0 * (ecpl_amplitude(code) / ecpl_amplitude(code - 1)).log10();
            assert!((-1.9..-1.1).contains(&db), "{code}: {db}");
        }
        // The default structure over all 22 sub-bands makes 13 bands.
        let mut cpl = Coupling { enhanced: true, begin: 0, end: 22, ecpl_joined: DEFAULT_ECPL_BANDS, ..Default::default() };
        assert_eq!(cpl.bands().len(), 13);
        assert_eq!((cpl.bin(0), cpl.bin(4), cpl.bin(22)), (13, 37, 253));
        // Each coupled channel is the coupling channel times its amplitude.
        (cpl.begin, cpl.end, cpl.on) = (2, 9, true);
        let mut s = Stream::new();
        s.coupling = cpl;
        s.ch[CPL].coef = [1.0; 256];
        s.ch[CPL].bap = [1; 256];
        for ch in 0..2 {
            s.ch[ch].coupled = true;
            s.ch[ch].coef = [3.0; 256];
            for sub in 0..22 {
                s.ch[ch].ecpl_amps[sub] = ecpl_amplitude((sub + ch) as u32);
            }
        }
        s.decouple(2, true);
        for ch in 0..2 {
            let c = &s.ch[ch].coef;
            assert_eq!(c[24], 3.0);
            assert_eq!((c[25], c[30], c[31]), (ecpl_amplitude(2 + ch as u32), ecpl_amplitude(2 + ch as u32), ecpl_amplitude(3 + ch as u32)));
            assert_eq!(c[96], ecpl_amplitude(8 + ch as u32));
            assert_eq!(c[97], 0.0);
        }
    }

    #[test]
    fn hybrid_transform_of_a_constant() {
        let x = idct6([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(x.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn dependent_channels_follow_the_map() {
        let h = Header { rate: 48_000, size: 0, blocks: 6, acmod: 2, lfe: false, eac3: true, kind: 1, substream: 0 };
        assert_eq!(dependent_places(&h, Some(0x0200)), [Place::Lrs, Place::Rrs]);
        assert_eq!(dependent_places(&h, None), [Place::L, Place::R]);
    }
}
