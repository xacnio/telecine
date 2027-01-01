//! The parts of the VideoToolbox decoder that make no system calls: access
//! units cut into pictures with the parameter sets and picture order they
//! need, samples with length prefixes, `vpcC` and `av1C` for the format
//! description, and the queue that puts decoded pictures in display order.

use std::collections::VecDeque;

use crate::bitstream::{self, nal_units, rbsp, ParameterSets, Signal};
use crate::error::{Error, Result};
use crate::{h264, hevc, vp9, VideoCodec};

/// NAL units of `data`: Annex B when `length_size` is 0, else each after a
/// big-endian length of that many bytes.
pub(crate) fn units(data: &[u8], length_size: usize) -> Vec<&[u8]> {
    if length_size == 0 {
        return nal_units(data).collect();
    }
    let mut out = Vec::new();
    let mut rest = data;
    while rest.len() > length_size {
        let size = rest[..length_size].iter().fold(0usize, |n, &b| (n << 8) | b as usize);
        let Some(nal) = rest.get(length_size..length_size + size) else {
            break;
        };
        if !nal.is_empty() {
            out.push(nal);
        }
        rest = &rest[length_size + size..];
    }
    out
}

/// Appends `nal` after a 4-byte length, as the samples carry it.
pub(crate) fn push_prefixed(out: &mut Vec<u8>, nal: &[u8]) {
    out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
    out.extend_from_slice(nal);
}

/// The length size and NAL units of an `avcC` or `hvcC` record.
pub(crate) fn record_units(codec: VideoCodec, record: &[u8]) -> Result<(usize, Vec<&[u8]>)> {
    let bad = || Error::Unsupported("bad decoder configuration record".into());
    let mut units = Vec::new();
    let mut read = |at: &mut usize| -> Result<()> {
        let size = u16::from_be_bytes(record.get(*at..*at + 2).ok_or_else(bad)?.try_into().unwrap()) as usize;
        units.push(record.get(*at + 2..*at + 2 + size).ok_or_else(bad)?);
        *at += 2 + size;
        Ok(())
    };
    let length_size = match codec {
        VideoCodec::H264 => {
            let header = record.get(..6).ok_or_else(bad)?;
            let mut at = 5;
            for round in 0..2 {
                let count = *record.get(at).ok_or_else(bad)? as usize & if round == 0 { 0x1f } else { 0xff };
                at += 1;
                for _ in 0..count {
                    read(&mut at)?;
                }
            }
            (header[4] & 3) as usize + 1
        }
        VideoCodec::Hevc => {
            let length_size = (*record.get(21).ok_or_else(bad)? & 3) as usize + 1;
            let arrays = *record.get(22).ok_or_else(bad)? as usize;
            let mut at = 23;
            for _ in 0..arrays {
                let count = u16::from_be_bytes(record.get(at + 1..at + 3).ok_or_else(bad)?.try_into().unwrap()) as usize;
                at += 3;
                for _ in 0..count {
                    read(&mut at)?;
                }
            }
            length_size
        }
        VideoCodec::Vp9
        | VideoCodec::Av1
        | VideoCodec::Vp8
        | VideoCodec::Mpeg2
        | VideoCodec::ProRes
        | VideoCodec::Mjpeg => return Err(bad()),
    };
    if length_size == 3 {
        return Err(bad());
    }
    Ok((length_size, units))
}

/// HDR10 metadata from SEI messages, as the payloads of ITU-T H.265 D.2.28
/// and D.2.35 hold it: big-endian, as the format description takes it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Hdr {
    pub mastering: Option<[u8; 24]>,
    pub light: Option<[u8; 4]>,
}

/// A payload type or size: runs of 0xff, then the last byte.
fn sei_number(data: &[u8], at: &mut usize) -> Option<usize> {
    let mut value = 0;
    loop {
        let byte = *data.get(*at)?;
        *at += 1;
        value += byte as usize;
        if byte != 0xff {
            return Some(value);
        }
    }
}

/// Reads mastering display and content light level messages from an SEI
/// NAL unit whose header is `header` bytes.
pub(crate) fn hdr_sei(nal: &[u8], header: usize, hdr: &mut Hdr) {
    let Some(body) = nal.get(header..) else {
        return;
    };
    let data = rbsp(body);
    let mut at = 0;
    // The last byte holds the stop bit.
    while at + 1 < data.len() {
        let (Some(kind), Some(size)) = (sei_number(&data, &mut at), sei_number(&data, &mut at)) else {
            return;
        };
        let Some(payload) = data.get(at..at + size) else {
            return;
        };
        match kind {
            137 if size >= 24 => hdr.mastering = payload[..24].try_into().ok(),
            144 if size >= 4 => hdr.light = payload[..4].try_into().ok(),
            _ => {}
        }
        at += size;
    }
}

/// How a picture is shown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shown {
    /// The coded size.
    pub coded: (u32, u32),
    /// Visible area in the coded picture: x, y, width, height. A width or
    /// height of 0 takes the decoded buffer's.
    pub area: (u32, u32, u32, u32),
    pub signal: Signal,
    /// 8, or 10 for anything deeper.
    pub bit_depth: u8,
}

/// The visible area as `(x, y, width, height)` in a decoded buffer of
/// `buffer` size: where the coded picture has it when the buffer holds the
/// whole coded picture, at the corner when the buffer is cropped already.
/// Sizes come out even.
pub(crate) fn place(shown: &Shown, buffer: (u32, u32)) -> (u32, u32, u32, u32) {
    let (x, y, mut width, mut height) = shown.area;
    if width == 0 || height == 0 {
        (width, height) = buffer;
    }
    let whole = buffer.0 >= x + width && buffer.1 >= y + height && buffer != (width, height);
    let (x, y) = if whole { (x, y) } else { (0, 0) };
    let width = width.min(buffer.0.saturating_sub(x)) & !1;
    let height = height.min(buffer.1.saturating_sub(y)) & !1;
    (x, y, width, height)
}

/// The visible area of a coded picture after its cropping (left, right,
/// top, bottom), with even edges and sizes.
fn crop_area(width: u32, height: u32, crop: [u32; 4]) -> (u32, u32, u32, u32) {
    let [left, right, top, bottom] = crop;
    let visible_width = width.saturating_sub(left + right).max(2) & !1;
    let visible_height = height.saturating_sub(top + bottom).max(2) & !1;
    (left & !1, top & !1, visible_width, visible_height)
}

/// One H.264 or HEVC picture, ready for the decoder.
#[derive(Debug)]
pub(crate) struct Picture {
    /// Decoding can start here.
    pub key: bool,
    /// Every picture before it in decoding order is shown before it.
    pub restart: bool,
    /// Picture order count, for display order.
    pub poc: i32,
    /// Pictures that may wait for later ones before they are shown.
    pub reorder: u32,
    /// Shown at all.
    pub output: bool,
    pub time: i64,
    pub shown: Shown,
    /// The parameter sets its format description needs: the VPS, the SPS,
    /// then every PPS of that SPS.
    pub sets: Vec<Vec<u8>>,
    pub hdr: Hdr,
    /// Its slices, each after a 4-byte length.
    pub data: Vec<u8>,
}

/// H.264 or HEVC access units cut into pictures.
pub(crate) enum Nals {
    Avc(Box<Avc>),
    Hevc(Box<Hevc>),
}

impl Nals {
    pub fn new(codec: VideoCodec) -> Self {
        match codec {
            VideoCodec::Hevc => Self::Hevc(Box::default()),
            _ => Self::Avc(Box::default()),
        }
    }

    /// Takes one NAL unit; pictures it completes go to `out`.
    pub fn nal(&mut self, nal: &[u8], time: i64, out: &mut Vec<Picture>) -> Result<()> {
        if nal.is_empty() {
            return Ok(());
        }
        match self {
            Self::Avc(s) => s.nal(nal, time, out),
            Self::Hevc(s) => s.nal(nal, time, out),
        }
    }

    /// Keeps the pictures a start at a keyframe other than IDR would leave
    /// out, whose references are missing: for their order alone.
    pub fn keep_leading(mut self) -> Self {
        match &mut self {
            Self::Avc(s) => s.keep_leading = true,
            Self::Hevc(s) => s.keep_leading = true,
        }
        self
    }

    /// Ends the picture being collected.
    pub fn finish(&mut self, out: &mut Vec<Picture>) {
        let pending = match self {
            Self::Avc(s) => s.pending.take(),
            Self::Hevc(s) => s.pending.take(),
        };
        out.extend(pending.filter(|p| !p.data.is_empty()));
    }

    /// Forgets the picture being collected and waits for a keyframe.
    /// Parameter sets stay.
    pub fn reset(&mut self) {
        match self {
            Self::Avc(s) => {
                s.pending = None;
                s.fresh = true;
                s.skip_before = None;
            }
            Self::Hevc(s) => {
                s.pending = None;
                s.fresh = true;
                s.skip_rasl = false;
            }
        }
    }
}

/// H.264: parameter sets and picture order counts (8.2.1).
pub(crate) struct Avc {
    sps: Vec<Option<(Vec<u8>, h264::Sps)>>,
    pps: Vec<Option<(Vec<u8>, h264::Pps)>>,
    pending: Option<Picture>,
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    prev_frame_num: u32,
    prev_frame_num_offset: i32,
    /// No picture since the start, a reset or an end of sequence.
    fresh: bool,
    /// Started at an I frame that isn't IDR: frames shown before it are left
    /// out until the next IDR, their references are missing.
    skip_before: Option<i32>,
    keep_leading: bool,
}

impl Default for Avc {
    fn default() -> Self {
        Self {
            sps: vec![None; 32],
            pps: vec![None; 256],
            pending: None,
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            prev_frame_num: 0,
            prev_frame_num_offset: 0,
            fresh: true,
            skip_before: None,
            keep_leading: false,
        }
    }
}

impl Avc {
    fn nal(&mut self, nal: &[u8], time: i64, out: &mut Vec<Picture>) -> Result<()> {
        match h264::nal_type(nal) {
            h264::SPS => {
                if let Some((id, sps)) = h264::sps(nal)
                    && let Some(slot) = self.sps.get_mut(id as usize)
                {
                    *slot = Some((nal.to_vec(), sps));
                }
            }
            h264::PPS => {
                if let Some((id, pps)) = h264::pps(nal)
                    && let Some(slot) = self.pps.get_mut(id as usize)
                {
                    *slot = Some((nal.to_vec(), pps));
                }
            }
            h264::END_OF_SEQUENCE => {
                out.extend(self.pending.take().filter(|p| !p.data.is_empty()));
                self.fresh = true;
            }
            kind if h264::is_slice(kind) => {
                let Some((first_mb, _, _)) = h264::slice_start(nal) else {
                    return Ok(());
                };
                if first_mb == 0 {
                    out.extend(self.pending.take().filter(|p| !p.data.is_empty()));
                    self.start(nal, time)?;
                }
                if let Some(pending) = &mut self.pending {
                    push_prefixed(&mut pending.data, nal);
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Sets up the picture `nal` starts, or leaves it out.
    fn start(&mut self, nal: &[u8], time: i64) -> Result<()> {
        let idr = h264::nal_type(nal) == h264::IDR;
        let reference = h264::ref_idc(nal) != 0;
        let Some((_, slice_type, pps_id)) = h264::slice_start(nal) else {
            return Ok(());
        };
        let Some((_, pps)) = self.pps.get(pps_id as usize).and_then(Option::as_ref) else {
            return Ok(());
        };
        let Some((_, sps)) = self.sps.get(pps.sps as usize).and_then(Option::as_ref) else {
            return Ok(());
        };
        let (sps, pps) = (sps.clone(), pps.clone());
        let intra = slice_type == h264::I || slice_type == h264::SI;
        if self.fresh && !idr && !intra {
            // Waits for a frame decoding can start from.
            return Ok(());
        }
        let Some(header) = h264::slice(nal, &sps, &pps) else {
            return Ok(());
        };
        if header.field {
            return Err(Error::Unsupported("VideoToolbox decoding here takes no interlaced field pictures".into()));
        }
        if idr {
            self.skip_before = None;
        } else if self.fresh {
            // Picture order continues from this frame.
            self.prev_poc_msb = 0;
            self.prev_poc_lsb = header.poc_lsb as i32;
            self.prev_frame_num = header.frame_num;
            self.prev_frame_num_offset = 0;
        }
        let fresh = std::mem::replace(&mut self.fresh, false);
        let (mut top, mut bottom, poc_msb, frame_num_offset) = self.order(&sps, &header, idr, reference);
        let poc = top.min(bottom);
        if fresh && !idr && !self.keep_leading {
            self.skip_before = Some(poc);
        }
        if self.skip_before.is_some_and(|first| poc < first) {
            return Ok(());
        }
        // Memory management operation 5 starts the order counts over.
        let reset = reference && header.mmco.as_ref().is_some_and(|ops| ops.iter().any(|op| op.op == 5));
        if reset {
            top -= poc;
            bottom -= poc;
        }
        if reference {
            (self.prev_poc_msb, self.prev_poc_lsb) = if reset { (0, top) } else { (poc_msb, header.poc_lsb as i32) };
        }
        (self.prev_frame_num, self.prev_frame_num_offset) = if reset { (0, 0) } else { (header.frame_num, frame_num_offset) };

        let mut sets = vec![self.sps[pps.sps as usize].as_ref().map(|s| s.0.clone()).unwrap_or_default()];
        sets.extend(self.pps.iter().flatten().filter(|p| p.1.sps == pps.sps).map(|p| p.0.clone()));
        self.pending = Some(Picture {
            key: idr || intra,
            restart: idr || reset || fresh,
            poc: top.min(bottom),
            reorder: sps.reorder(),
            output: true,
            time,
            shown: Shown {
                coded: (sps.width(), sps.height()),
                area: crop_area(sps.width(), sps.height(), sps.crop),
                signal: Signal {
                    sample_aspect: sps.sample_aspect,
                    full_range: sps.full_range,
                    primaries: sps.primaries,
                    transfer: sps.transfer,
                    matrix: sps.matrix,
                },
                bit_depth: if sps.bit_depth_luma > 8 { 10 } else { 8 },
            },
            sets,
            hdr: Hdr::default(),
            data: Vec::new(),
        });
        Ok(())
    }

    /// Top and bottom order counts (8.2.1), with the values the next frame
    /// counts from: the order count's high part and the frame number offset.
    fn order(&self, sps: &h264::Sps, header: &h264::Slice, idr: bool, reference: bool) -> (i32, i32, i32, i32) {
        let max_frame_num = 1i32 << sps.log2_max_frame_num;
        let frame_num = header.frame_num as i32;
        let frame_num_offset = if idr {
            0
        } else if self.prev_frame_num as i32 > frame_num {
            self.prev_frame_num_offset + max_frame_num
        } else {
            self.prev_frame_num_offset
        };
        match sps.poc_type {
            0 => {
                let max_lsb = 1i32 << sps.log2_max_poc_lsb;
                let (prev_msb, prev_lsb) = if idr { (0, 0) } else { (self.prev_poc_msb, self.prev_poc_lsb) };
                let lsb = header.poc_lsb as i32;
                let msb = if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
                    prev_msb + max_lsb
                } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
                    prev_msb - max_lsb
                } else {
                    prev_msb
                };
                let top = msb + lsb;
                (top, top + header.delta_poc_bottom, msb, frame_num_offset)
            }
            1 => {
                let cycle = &sps.offsets_for_ref_frame;
                let mut abs = if cycle.is_empty() { 0 } else { frame_num_offset + frame_num };
                if !reference && abs > 0 {
                    abs -= 1;
                }
                let mut expected = 0;
                if abs > 0 {
                    let len = cycle.len() as i32;
                    let (count, within) = ((abs - 1) / len, (abs - 1) % len);
                    let delta: i32 = cycle.iter().sum();
                    expected = count * delta + cycle[..=within as usize].iter().sum::<i32>();
                }
                if !reference {
                    expected += sps.offset_for_non_ref_pic;
                }
                let top = expected + header.delta_poc[0];
                (top, top + sps.offset_for_top_to_bottom_field + header.delta_poc[1], 0, frame_num_offset)
            }
            _ => {
                let poc = if idr {
                    0
                } else if reference {
                    2 * (frame_num_offset + frame_num)
                } else {
                    2 * (frame_num_offset + frame_num) - 1
                };
                (poc, poc, 0, frame_num_offset)
            }
        }
    }
}

const HEVC_VPS: u8 = 32;
const HEVC_PREFIX_SEI: u8 = 39;

/// HEVC: parameter sets, picture order counts (8.3.1) and HDR metadata.
pub(crate) struct Hevc {
    vps: Vec<Option<Vec<u8>>>,
    sps: Vec<Option<(Vec<u8>, hevc::Sps)>>,
    pps: Vec<Option<(Vec<u8>, hevc::Pps)>>,
    pending: Option<Picture>,
    prev_tid0_poc: i32,
    /// No picture since the start, a reset or an end of sequence.
    fresh: bool,
    skip_rasl: bool,
    keep_leading: bool,
    hdr: Hdr,
}

impl Default for Hevc {
    fn default() -> Self {
        Self {
            vps: vec![None; 16],
            sps: vec![None; 16],
            pps: vec![None; 64],
            pending: None,
            prev_tid0_poc: 0,
            fresh: true,
            skip_rasl: false,
            keep_leading: false,
            hdr: Hdr::default(),
        }
    }
}

impl Hevc {
    fn nal(&mut self, nal: &[u8], time: i64, out: &mut Vec<Picture>) -> Result<()> {
        match hevc::nal_type(nal) {
            HEVC_VPS => {
                if let Some(slot) = nal.get(2).and_then(|b| self.vps.get_mut((b >> 4) as usize)) {
                    *slot = Some(nal.to_vec());
                }
            }
            hevc::SPS => {
                if let Some((id, sps)) = hevc::sps(nal)
                    && let Some(slot) = self.sps.get_mut(id as usize)
                {
                    *slot = Some((nal.to_vec(), sps));
                }
            }
            hevc::PPS => {
                if let Some((id, pps)) = hevc::pps(nal)
                    && let Some(slot) = self.pps.get_mut(id as usize)
                {
                    *slot = Some((nal.to_vec(), pps));
                }
            }
            HEVC_PREFIX_SEI => hdr_sei(nal, 2, &mut self.hdr),
            hevc::EOS => {
                out.extend(self.pending.take().filter(|p| !p.data.is_empty()));
                self.fresh = true;
            }
            kind if hevc::is_vcl(kind) => {
                let Some((first, _)) = hevc::slice_start(nal) else {
                    return Ok(());
                };
                if first {
                    out.extend(self.pending.take().filter(|p| !p.data.is_empty()));
                    self.start(nal, time);
                }
                if let Some(pending) = &mut self.pending {
                    push_prefixed(&mut pending.data, nal);
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Sets up the picture `nal` starts, or leaves it out.
    fn start(&mut self, nal: &[u8], time: i64) {
        let kind = hevc::nal_type(nal);
        let Some((_, pps_id)) = hevc::slice_start(nal) else {
            return;
        };
        let Some((_, pps)) = self.pps.get(pps_id as usize).and_then(Option::as_ref) else {
            return;
        };
        let Some((sps_nal, sps)) = self.sps.get(pps.sps as usize).and_then(Option::as_ref) else {
            return;
        };
        let irap = hevc::is_irap(kind);
        if self.fresh && !irap {
            // Waits for a picture decoding can start from.
            return;
        }
        let no_rasl_output = irap && (self.fresh || kind < hevc::CRA);
        if irap {
            self.skip_rasl = no_rasl_output;
        }
        if hevc::is_rasl(kind) && self.skip_rasl && !self.keep_leading {
            return;
        }
        let Some(header) = hevc::slice(nal, sps, pps, None) else {
            return;
        };
        let max_lsb = 1i32 << sps.log2_max_poc_lsb;
        let lsb = header.poc_lsb as i32;
        let msb = if no_rasl_output {
            0
        } else {
            let prev_lsb = self.prev_tid0_poc & (max_lsb - 1);
            let prev_msb = self.prev_tid0_poc - prev_lsb;
            if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
                prev_msb + max_lsb
            } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
                prev_msb - max_lsb
            } else {
                prev_msb
            }
        };
        let poc = msb + lsb;
        if hevc::temporal_id(nal) == 0 && hevc::counts_for_poc(kind) {
            self.prev_tid0_poc = poc;
        }

        // The VPS the SPS names in its first four bits.
        let vps = sps_nal.get(2).and_then(|b| self.vps.get((b >> 4) as usize)).and_then(Clone::clone);
        let mut sets: Vec<Vec<u8>> = vps.into_iter().collect();
        sets.push(sps_nal.clone());
        sets.extend(self.pps.iter().flatten().filter(|p| p.1.sps == pps.sps).map(|p| p.0.clone()));
        let picture = Picture {
            key: irap,
            restart: no_rasl_output,
            poc,
            reorder: sps.max_num_reorder,
            output: header.output,
            time,
            shown: Shown {
                coded: (sps.width, sps.height),
                area: crop_area(sps.width, sps.height, sps.crop),
                signal: sps.signal,
                bit_depth: if sps.bit_depth_luma > 8 { 10 } else { 8 },
            },
            sets,
            hdr: self.hdr,
            data: Vec::new(),
        };
        self.fresh = false;
        self.pending = Some(picture);
    }
}

/// Pictures in display order: each waits until more than its stream's
/// reorder depth wait behind it, then the one first in order goes.
pub(crate) struct Reorder<T> {
    waiting: Vec<(i32, u64, T)>,
    ready: VecDeque<T>,
    count: u64,
}

impl<T> Default for Reorder<T> {
    fn default() -> Self {
        Self { waiting: Vec::new(), ready: VecDeque::new(), count: 0 }
    }
}

impl<T> Reorder<T> {
    /// Adds a decoded picture with order count `poc`.
    pub fn push(&mut self, poc: i32, depth: u32, item: T) {
        self.count += 1;
        self.waiting.push((poc, self.count, item));
        while self.waiting.len() > depth as usize {
            self.bump();
        }
    }

    /// Makes the waiting picture first in order ready; false if none waits.
    fn bump(&mut self) -> bool {
        let Some(first) = self.waiting.iter().enumerate().min_by_key(|(_, w)| (w.0, w.1)).map(|(i, _)| i) else {
            return false;
        };
        self.ready.push_back(self.waiting.remove(first).2);
        true
    }

    /// Makes every waiting picture ready, in order.
    pub fn drain(&mut self) {
        while self.bump() {}
    }

    pub fn clear(&mut self) {
        self.waiting.clear();
        self.ready.clear();
    }

    pub fn pop(&mut self) -> Option<T> {
        self.ready.pop_front()
    }
}

/// What a decoder needs to know of a VP9 or AV1 stream's format.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Format {
    pub size: (u32, u32),
    /// `vpcC` or `av1C`, as the format description's extension atom.
    pub atom: Vec<u8>,
    pub bit_depth: u8,
    pub signal: Signal,
}

/// `vpcC` (version 1) payload of the VP codec ISO media file format binding.
pub(crate) fn vpcc(profile: u8, level: u8, bit_depth: u8, chroma: u8, full_range: bool, colours: (u8, u8, u8)) -> Vec<u8> {
    let packed = (bit_depth << 4) | ((chroma & 7) << 1) | full_range as u8;
    vec![1, 0, 0, 0, profile, level, packed, colours.0, colours.1, colours.2, 0, 0]
}

/// The lowest VP9 level whose largest picture holds `width` x `height`.
pub(crate) fn vp9_level(width: u32, height: u32) -> u8 {
    const LEVELS: [(u32, u8); 8] =
        [(36864, 10), (73728, 11), (122880, 20), (245760, 21), (552960, 30), (983040, 31), (2228224, 41), (8912896, 51)];
    let samples = width * height;
    LEVELS.iter().find(|(max, _)| samples <= *max).map_or(61, |l| l.1)
}

/// H.273 matrix numbers for VP9 colour spaces.
fn vp9_matrix(color_space: u8) -> u8 {
    match color_space {
        1 | 3 => 6,
        2 => 1,
        4 => 7,
        5 => 9,
        7 => 0,
        _ => 2,
    }
}

/// VP9 packets: keyframes found, and the format they give.
#[derive(Default)]
pub(crate) struct Vp9 {
    parser: vp9::Parser,
    /// Colours from a `vpcC` record: primaries, transfer, matrix.
    colours: Option<(u8, u8, u8)>,
}

impl Vp9 {
    /// Takes the colours of a `vpcC` record; a record that isn't one is
    /// ignored, as VP9 needs none.
    pub fn configure(&mut self, record: &[u8]) {
        if record.len() >= 10 && record[0] == 1 {
            self.colours = Some((record[7], record[8], record[9]));
        }
    }

    /// Whether `data` holds a keyframe, and the format the keyframe gives.
    pub fn packet(&mut self, data: &[u8]) -> Option<Format> {
        let mut format = None;
        for frame in vp9::frames(data) {
            let Some(h) = self.parser.parse(frame) else {
                continue;
            };
            if !h.key {
                continue;
            }
            let (primaries, transfer, mut matrix) = self.colours.unwrap_or((2, 2, 2));
            if matrix == 2 {
                matrix = vp9_matrix(h.color_space);
            }
            let chroma = match h.subsampling {
                (true, true) => 0,
                (true, false) => 2,
                _ => 3,
            };
            let atom =
                vpcc(h.profile, vp9_level(h.width, h.height), h.bit_depth, chroma, h.full_range, (primaries, transfer, matrix));
            let signal = Signal { sample_aspect: (1, 1), full_range: h.full_range, primaries, transfer, matrix };
            let bit_depth = if h.bit_depth > 8 { 10 } else { 8 };
            format = Some(Format { size: (h.width, h.height), atom, bit_depth, signal });
        }
        format
    }

    pub fn reset(&mut self) {
        self.parser = vp9::Parser::default();
    }
}

/// AV1 temporal units: samples as MP4 holds them, keyframes found, and the
/// format the sequence header gives.
#[derive(Default)]
pub(crate) struct Av1 {
    record: Option<Vec<u8>>,
    sets: ParameterSets,
}

impl Av1 {
    /// Takes an `av1C` record.
    pub fn configure(&mut self, record: &[u8]) -> Result<()> {
        if record.len() < 4 || record[0] != 0x81 {
            return Err(Error::Unsupported("bad decoder configuration record".into()));
        }
        self.record = Some(record.to_vec());
        Ok(())
    }

    /// Rewrites a temporal unit as a sample into `out`: no temporal
    /// delimiters, sizes on every OBU. True when it holds a keyframe.
    pub fn sample(&mut self, data: &[u8], out: &mut Vec<u8>) -> bool {
        bitstream::to_sample(VideoCodec::Av1, data, &mut self.sets, out);
        av1_key(out)
    }

    /// The format from the stream's last sequence header, else the record's.
    pub fn format(&self) -> Option<Format> {
        let (atom, obus) = if self.sets.av1_seq.is_empty() {
            let record = self.record.as_ref()?;
            (record.clone(), &record[4..])
        } else {
            (bitstream::av1c(&self.sets)?, &self.sets.av1_seq[..])
        };
        let (bit_depth, signal, size) = bitstream::av1_format(obus)?;
        Some(Format { size, atom, bit_depth: if bit_depth > 8 { 10 } else { 8 }, signal })
    }
}

/// Whether the first frame of an AV1 sample, OBUs with sizes, is a keyframe
/// (5.9.2: `show_existing_frame`, then `frame_type`, 0 for a key frame).
pub(crate) fn av1_key(mut data: &[u8]) -> bool {
    while let Some(&first) = data.first() {
        let header = if first & 0x04 != 0 { 2 } else { 1 };
        let (mut size, mut length) = (0usize, 0);
        if first & 0x02 != 0 {
            loop {
                let Some(&byte) = data.get(header + length) else {
                    return false;
                };
                size |= ((byte & 0x7f) as usize) << (7 * length);
                length += 1;
                if byte & 0x80 == 0 || length == 8 {
                    break;
                }
            }
        } else {
            size = data.len().saturating_sub(header);
        }
        let start = header + length;
        let Some(payload) = data.get(start..start + size) else {
            return false;
        };
        // Frame header and frame OBUs.
        if matches!((first >> 3) & 0x0f, 3 | 6) {
            return payload.first().is_some_and(|b| b & 0x80 == 0 && (b >> 5) & 3 == 0);
        }
        data = &data[start + size..];
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h264_write::{nal, BitWriter};

    fn annex_b(units: &[Vec<u8>]) -> Vec<u8> {
        units.iter().flat_map(|u| [&[0, 0, 0, 1][..], u].concat()).collect()
    }

    #[test]
    fn converts_between_start_codes_and_lengths() {
        let nals = vec![vec![0x67, 1, 2, 0, 0, 3, 1], vec![0x68, 3], vec![0x65; 300]];
        let mut stream = annex_b(&nals);
        // Three-byte start codes too.
        stream.extend_from_slice(&[0, 0, 1, 0x41, 9]);
        let found = units(&stream, 0);
        assert_eq!(found.len(), 4);
        let mut prefixed = Vec::new();
        for unit in &found {
            push_prefixed(&mut prefixed, unit);
        }
        assert_eq!(&prefixed[..4], &[0, 0, 0, 7]);
        assert_eq!(units(&prefixed, 4), found);
        // Two-byte lengths, and a cut-off unit left out.
        let mut short = vec![0, 2, 0x68, 3, 0, 9, 1];
        assert_eq!(units(&short, 2), vec![&[0x68, 3][..]]);
        short.truncate(4);
        assert_eq!(units(&short, 2).len(), 1);
    }

    #[test]
    fn reads_configuration_records() {
        let (sps, pps) = (vec![0x67, 0x4d, 0, 0x1e, 0xab], vec![0x68, 0xce]);
        let mut avcc = vec![1, 0x4d, 0, 0x1e, 0xff, 0xe1];
        avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        avcc.extend_from_slice(&sps);
        avcc.push(1);
        avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
        avcc.extend_from_slice(&pps);
        let (length_size, found) = record_units(VideoCodec::H264, &avcc).unwrap();
        assert_eq!(length_size, 4);
        assert_eq!(found, vec![&sps[..], &pps[..]]);
        assert!(record_units(VideoCodec::H264, &avcc[..avcc.len() - 1]).is_err());

        let mut hvcc = vec![0u8; 23];
        hvcc[0] = 1;
        hvcc[21] = 0xfd;
        hvcc[22] = 2;
        for (kind, unit) in [(32u8, vec![0x40, 1, 0x0c]), (33, vec![0x42, 1, 1])] {
            hvcc.extend_from_slice(&[0x80 | kind, 0, 1]);
            hvcc.extend_from_slice(&(unit.len() as u16).to_be_bytes());
            hvcc.extend_from_slice(&unit);
        }
        let (length_size, found) = record_units(VideoCodec::Hevc, &hvcc).unwrap();
        assert_eq!(length_size, 2);
        assert_eq!(found.len(), 2);
        assert_eq!(found[1], &[0x42, 1, 1]);
    }

    /// A Main profile SPS, POC type 0 with 8-bit LSBs, that reorders one frame.
    fn avc_sps() -> Vec<u8> {
        let mut b = BitWriter::default();
        b.bits(8, 77);
        b.bits(8, 0);
        b.bits(8, 30);
        b.ue(0);
        b.ue(4); // log2_max_frame_num 8
        b.ue(0);
        b.ue(4); // log2_max_poc_lsb 8
        b.ue(2);
        b.flag(false);
        b.ue(19); // 320 wide
        b.ue(14); // 240 high
        b.flag(true);
        b.flag(true);
        b.flag(true); // cropped to 320x236
        for value in [0, 0, 0, 2] {
            b.ue(value);
        }
        b.flag(true); // VUI
        b.flag(false);
        b.flag(false);
        b.flag(true);
        b.bits(3, 5);
        b.flag(true); // full range
        b.flag(true);
        b.bits(24, 0x01_01_01);
        b.flag(false);
        b.flag(false); // timing
        b.flag(false);
        b.flag(false);
        b.flag(false);
        b.flag(true); // bitstream restriction
        b.flag(true);
        for value in [0, 0, 16, 16, 1, 2] {
            b.ue(value);
        }
        nal(0x67, &b.trailing())[4..].to_vec()
    }

    fn avc_pps() -> Vec<u8> {
        let mut b = BitWriter::default();
        b.ue(0);
        b.ue(0);
        b.flag(false);
        b.flag(false);
        b.ue(0);
        b.ue(0);
        b.ue(0);
        b.flag(false);
        b.bits(2, 0);
        b.se(0);
        b.se(0);
        b.se(0);
        b.flag(true);
        b.flag(false);
        b.flag(false);
        nal(0x68, &b.trailing())[4..].to_vec()
    }

    /// A slice header: `K` an IDR I slice, `I` another I slice, `P` a
    /// referenced P slice, `B` an unreferenced B slice.
    fn avc_slice(kind: char, frame_num: u32, poc_lsb: u32) -> Vec<u8> {
        let (idr, reference) = (kind == 'K', kind != 'B');
        let mut b = BitWriter::default();
        b.ue(0);
        b.ue(match kind {
            'P' => 5,
            'B' => 6,
            _ => 7,
        });
        b.ue(0);
        b.bits(8, frame_num);
        if idr {
            b.ue(0);
        }
        b.bits(8, poc_lsb);
        if kind == 'B' {
            b.flag(true); // direct spatial
        }
        if kind == 'P' || kind == 'B' {
            b.flag(false); // no override
            b.flag(false); // no list modification
            if kind == 'B' {
                b.flag(false);
            }
        }
        if reference {
            b.flag(false);
            if idr {
                b.flag(false);
            }
        }
        b.se(0); // QP delta
        b.ue(1); // no deblocking
        let header = match kind {
            'K' => 0x65,
            'B' => 0x01,
            _ => 0x41,
        };
        nal(header, &b.trailing())[4..].to_vec()
    }

    #[test]
    fn orders_h264_pictures() {
        let (sps, pps) = (avc_sps(), avc_pps());
        // Decoding order I0 P4 B2 P8 B6, then after an end of sequence I0 again.
        let access_units = [
            vec![sps.clone(), pps.clone(), avc_slice('K', 0, 0)],
            vec![avc_slice('P', 1, 4)],
            vec![avc_slice('B', 2, 2)],
            vec![avc_slice('P', 2, 8)],
            vec![avc_slice('B', 3, 6)],
            vec![vec![0x0a]],
            vec![avc_slice('K', 0, 0)],
        ];
        let mut stream = Nals::new(VideoCodec::H264);
        let mut pictures = Vec::new();
        for (time, unit) in access_units.iter().enumerate() {
            for nal in units(&annex_b(unit), 0) {
                stream.nal(nal, time as i64, &mut pictures).unwrap();
            }
            stream.finish(&mut pictures);
        }
        let pocs: Vec<i32> = pictures.iter().map(|p| p.poc).collect();
        assert_eq!(pocs, [0, 4, 2, 8, 6, 0]);
        assert_eq!(pictures.iter().map(|p| p.key).collect::<Vec<_>>(), [true, false, false, false, false, true]);
        assert!(pictures[0].restart && !pictures[1].restart && pictures[5].restart);
        let first = &pictures[0];
        assert_eq!(first.sets, vec![sps, pps]);
        assert_eq!(first.reorder, 1);
        assert_eq!(first.shown.coded, (320, 240));
        assert_eq!(first.shown.area, (0, 0, 320, 236));
        assert!(first.shown.signal.full_range);
        assert_eq!(first.shown.signal.matrix, 1);
        assert_eq!(units(&first.data, 4).len(), 1);

        let mut queue = Reorder::default();
        let mut shown = Vec::new();
        for p in pictures {
            if p.restart {
                queue.drain();
            }
            queue.push(p.poc, p.reorder, p.time);
            while let Some(time) = queue.pop() {
                shown.push(time);
            }
        }
        queue.drain();
        shown.extend(std::iter::from_fn(|| queue.pop()));
        assert_eq!(shown, [0, 2, 1, 4, 3, 6]);
    }

    #[test]
    fn starts_h264_at_an_i_frame_and_drops_what_it_needs_before() {
        let (sps, pps) = (avc_sps(), avc_pps());
        let mut stream = Nals::new(VideoCodec::H264);
        let mut pictures = Vec::new();
        // A P frame before any keyframe, an I frame that isn't IDR, a B frame
        // shown before it (its references are missing), and one after it.
        let access_units = [vec![sps, pps, avc_slice('P', 3, 10)], vec![avc_slice('I', 4, 20)], vec![avc_slice('B', 5, 18)], vec![
            avc_slice('B', 5, 22),
        ]];
        for unit in access_units {
            for nal in units(&annex_b(&unit), 0) {
                stream.nal(nal, 0, &mut pictures).unwrap();
            }
            stream.finish(&mut pictures);
        }
        assert_eq!(pictures.iter().map(|p| (p.poc, p.key, p.restart)).collect::<Vec<_>>(), [(20, true, true), (22, false, false)]);
        stream.reset();
        pictures.clear();
        stream.nal(&avc_slice('B', 6, 30), 0, &mut pictures).unwrap();
        stream.finish(&mut pictures);
        assert!(pictures.is_empty());
    }

    fn hevc_nal(kind: u8, b: BitWriter) -> Vec<u8> {
        let mut unit = nal(kind << 1, &b.trailing())[4..].to_vec();
        unit.insert(1, 1);
        unit
    }

    fn hevc_sps() -> Vec<u8> {
        let mut b = BitWriter::default();
        b.bits(4, 0);
        b.bits(3, 0);
        b.flag(true);
        b.bits(8, 1); // Main
        b.bits(32, 0x6000_0000);
        b.bits(24, 0);
        b.bits(24, 0);
        b.bits(8, 93);
        b.ue(0);
        b.ue(1);
        b.ue(64);
        b.ue(64);
        b.flag(false);
        b.ue(2); // 10-bit luma
        b.ue(2);
        b.ue(4); // log2_max_poc_lsb 8
        b.flag(true);
        b.ue(3);
        b.ue(1); // reorders one
        b.ue(0);
        b.ue(0);
        b.ue(1);
        b.ue(0);
        b.ue(1);
        b.ue(0);
        b.ue(0);
        for _ in 0..4 {
            b.flag(false);
        }
        b.ue(0);
        for _ in 0..3 {
            b.flag(false);
        }
        b.flag(false); // no VUI
        hevc_nal(33, b)
    }

    fn hevc_pps() -> Vec<u8> {
        let mut b = BitWriter::default();
        b.ue(0);
        b.ue(0);
        b.flag(false);
        b.flag(false);
        b.bits(3, 0);
        b.flag(false);
        b.flag(false);
        b.ue(0);
        b.ue(0);
        b.se(0);
        b.flag(false);
        b.flag(false);
        b.flag(false);
        b.se(0);
        b.se(0);
        for _ in 0..10 {
            b.flag(false);
        }
        b.ue(0);
        b.flag(false);
        b.flag(false);
        hevc_nal(34, b)
    }

    fn hevc_slice(kind: u8, poc_lsb: u32) -> Vec<u8> {
        let mut b = BitWriter::default();
        b.flag(true);
        if hevc::is_irap(kind) {
            b.flag(false);
        }
        b.ue(0);
        b.ue(if hevc::is_irap(kind) { 2 } else { 1 });
        if !hevc::is_idr(kind) {
            b.bits(8, poc_lsb);
            b.flag(false);
            b.ue(0);
            b.ue(0);
        }
        if !hevc::is_irap(kind) {
            b.flag(false); // no override
            b.ue(0); // merge candidates
        }
        b.se(0); // QP delta
        hevc_nal(kind, b)
    }

    #[test]
    fn orders_hevc_pictures() {
        let vps = vec![0x40, 1, 0x0c, 1, 0xff];
        let (sps, pps) = (hevc_sps(), hevc_pps());
        // Mastering display then content light level, in one prefix SEI.
        let mut sei = vec![0x4e, 1, 137, 24];
        sei.extend(1..=24u8);
        sei.extend_from_slice(&[144, 4, 0x03, 0xe8, 0x01, 0x90, 0x80]);
        // A CRA first, its RASL left out, then pictures out of order.
        let access_units = [
            vec![vps.clone(), sps.clone(), pps.clone(), sei, hevc_slice(hevc::CRA, 8)],
            vec![hevc_slice(8, 6)],
            vec![hevc_slice(1, 16)],
            vec![hevc_slice(0, 12)],
            vec![hevc_slice(hevc::IDR_W_RADL, 0)],
        ];
        let mut stream = Nals::new(VideoCodec::Hevc);
        let mut pictures = Vec::new();
        for (time, unit) in access_units.iter().enumerate() {
            for nal in units(&annex_b(unit), 0) {
                stream.nal(nal, time as i64, &mut pictures).unwrap();
            }
            stream.finish(&mut pictures);
        }
        assert_eq!(pictures.iter().map(|p| (p.poc, p.time)).collect::<Vec<_>>(), [(8, 0), (16, 2), (12, 3), (0, 4)]);
        assert_eq!(pictures.iter().map(|p| p.restart).collect::<Vec<_>>(), [true, false, false, true]);
        let first = &pictures[0];
        assert!(first.key);
        assert_eq!(first.sets, vec![vps, sps, pps]);
        assert_eq!((first.reorder, first.shown.bit_depth, first.shown.coded), (1, 10, (64, 64)));
        assert_eq!(first.hdr.mastering.unwrap()[23], 24);
        assert_eq!(first.hdr.light, Some([0x03, 0xe8, 0x01, 0x90]));
    }

    #[test]
    fn reorders_by_picture_order() {
        let mut queue = Reorder::default();
        let mut out = Vec::new();
        for (poc, name) in [(0, 'a'), (6, 'd'), (2, 'b'), (4, 'c'), (8, 'e')] {
            queue.push(poc, 2, name);
            out.extend(std::iter::from_fn(|| queue.pop()));
        }
        assert_eq!(out, ['a', 'b', 'c']);
        queue.drain();
        out.extend(std::iter::from_fn(|| queue.pop()));
        assert_eq!(out, ['a', 'b', 'c', 'd', 'e']);
        // Equal counts keep their decoding order; depth 0 passes straight through.
        queue.push(1, 0, 'x');
        queue.push(1, 0, 'y');
        assert_eq!((queue.pop(), queue.pop(), queue.pop()), (Some('x'), Some('y'), None));
        queue.push(5, 4, 'z');
        queue.clear();
        queue.drain();
        assert_eq!(queue.pop(), None);
    }

    #[test]
    fn places_the_visible_area() {
        let shown = Shown { coded: (1920, 1088), area: (0, 0, 1920, 1080), signal: Signal::default(), bit_depth: 8 };
        assert_eq!(place(&shown, (1920, 1080)), (0, 0, 1920, 1080));
        assert_eq!(place(&shown, (1920, 1088)), (0, 0, 1920, 1080));
        let offset = Shown { area: (8, 4, 1900, 1070), ..shown };
        assert_eq!(place(&offset, (1920, 1088)), (8, 4, 1900, 1070));
        assert_eq!(place(&offset, (1900, 1070)), (0, 0, 1900, 1070));
        let open = Shown { area: (0, 0, 0, 0), ..shown };
        assert_eq!(place(&open, (1279, 719)), (0, 0, 1278, 718));
        assert_eq!(crop_area(320, 240, [0, 0, 0, 4]), (0, 0, 320, 236));
    }

    #[test]
    fn builds_vpcc() {
        assert_eq!(vpcc(2, 31, 10, 0, false, (9, 16, 9)), [1, 0, 0, 0, 2, 31, 0xa0, 9, 16, 9, 0, 0]);
        assert_eq!(vpcc(0, 10, 8, 1, true, (1, 1, 1))[6], 0x83);
        assert_eq!((vp9_level(256, 144), vp9_level(320, 240), vp9_level(1280, 720), vp9_level(1920, 1080), vp9_level(7680, 4320)), (10, 20, 31, 41, 61));
    }

    #[test]
    fn reads_vp9_keyframes() {
        // A profile 0 keyframe header, 352x288, BT.709.
        let mut b = BitWriter::default();
        b.bits(2, 2);
        b.bits(2, 0);
        b.flag(false); // not shown again
        b.flag(false); // key
        b.flag(true); // shown
        b.flag(false);
        b.bits(24, 0x49_8342);
        b.bits(3, 2); // BT.709
        b.flag(false);
        b.bits(16, 351);
        b.bits(16, 287);
        b.flag(false);
        b.flag(false);
        b.flag(false);
        b.bits(2, 0);
        b.bits(6, 10);
        b.bits(3, 0);
        b.flag(false);
        b.bits(8, 60);
        b.bits(3, 0);
        b.flag(false);
        b.flag(false); // one tile row
        b.bits(16, 8);
        let frame = [b.trailing(), vec![0; 16]].concat();
        let mut vp9 = Vp9::default();
        vp9.configure(&[1, 0, 0, 0, 0, 10, 0x80, 1, 1, 1, 0, 0]);
        let format = vp9.packet(&frame).unwrap();
        assert_eq!((format.size, format.bit_depth, format.signal.matrix), ((352, 288), 8, 1));
        assert_eq!(format.atom, vpcc(0, 20, 8, 0, false, (1, 1, 1)));
        assert!(vp9.packet(&[0x86, 0, 0]).is_none());
    }

    /// A sequence header OBU from a hardware AV1 encoder: 8-bit 4:2:0, max 1920x1088.
    const AV1_SEQ: [u8; 17] =
        [0x0a, 0x0f, 0x00, 0x00, 0x00, 0x4e, 0xab, 0xbf, 0xc3, 0xfe, 0x00, 0x10, 0xcc, 0x80, 0x80, 0x80, 0x82];

    #[test]
    fn reads_av1_temporal_units() {
        // Temporal delimiter, sequence header, then a key frame OBU without a size.
        let mut unit = vec![0x12, 0x00];
        unit.extend_from_slice(&AV1_SEQ);
        unit.extend_from_slice(&[0x30, 0x10, 0xab]);
        let mut av1 = Av1::default();
        assert!(av1.format().is_none());
        let mut sample = Vec::new();
        assert!(av1.sample(&unit, &mut sample));
        assert_eq!(&sample[AV1_SEQ.len()..], [0x32, 0x02, 0x10, 0xab]);
        let format = av1.format().unwrap();
        assert_eq!((format.size, format.bit_depth), ((1920, 1088), 8));
        assert_eq!(&format.atom[..4], [0x81, 0x09, 0x8c, 0]);
        assert_eq!(&format.atom[4..], AV1_SEQ);
        // An inter frame, and a frame shown again.
        assert!(!av1.sample(&[0x12, 0x00, 0x32, 0x01, 0x30], &mut sample));
        assert!(!av1_key(&[0x32, 0x01, 0x80]));
        // From a record alone.
        let mut record = vec![0x81, 0x09, 0x8c, 0];
        record.extend_from_slice(&AV1_SEQ);
        let mut av1 = Av1::default();
        av1.configure(&record).unwrap();
        assert_eq!(av1.format().unwrap().atom, record);
        assert!(av1.configure(&[1, 2]).is_err());
    }

    #[test]
    fn reads_hdr_sei() {
        let mut hdr = Hdr::default();
        // A message of another type with an 0xff-extended size, then content light level.
        let mut sei = vec![0x06, 5, 0xff, 1];
        sei.extend(std::iter::repeat_n(7u8, 256));
        sei.extend_from_slice(&[144, 4, 0x01, 0x2c, 0x03, 0x20, 0x80]);
        hdr_sei(&sei, 1, &mut hdr);
        assert_eq!(hdr, Hdr { mastering: None, light: Some([0x01, 0x2c, 0x03, 0x20]) });
        // Cut short: nothing read, nothing lost.
        hdr_sei(&[0x4e, 1, 137, 24, 1, 2], 2, &mut hdr);
        assert_eq!(hdr.mastering, None);
    }
}
