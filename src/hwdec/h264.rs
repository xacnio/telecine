//! H.264 for hardware decoders: picture order counts, reference marking,
//! the decoded picture buffer, reference lists and output order. Frames
//! only; field pictures are refused, MBAFF frames decode.

use super::{Accel, Layout, Shown};
use crate::bitstream::Signal;
use crate::error::{Error, Result};
use crate::h264::{self, Mmco, Pps, Slice, Sps};
use crate::VideoCodec;

#[derive(Clone, Copy, PartialEq)]
enum Reference {
    None,
    Short,
    Long(u32),
}

/// A frame in the decoded picture buffer.
struct Frame {
    slot: usize,
    frame_num: u32,
    top: i32,
    bottom: i32,
    reference: Reference,
    output: bool,
    time: i64,
}

impl Frame {
    fn poc(&self) -> i32 {
        self.top.min(self.bottom)
    }
}

/// A reference frame a picture decodes from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RefFrame {
    pub slot: usize,
    pub top: i32,
    pub bottom: i32,
    /// `frame_num`, or `LongTermFrameIdx` for a long-term reference.
    pub frame_num: u32,
    pub long_term: bool,
}

impl RefFrame {
    fn poc(&self) -> i32 {
        self.top.min(self.bottom)
    }
}

/// One slice of a picture.
#[derive(Clone, Debug)]
pub(crate) struct SliceUnit {
    /// Where the NAL unit starts in [`Picture::data`], after its start code.
    pub at: usize,
    pub len: usize,
    /// The whole header, for accelerators with long slices.
    pub header: Option<Slice>,
    /// `RefPicList0` and `RefPicList1` as places in [`Picture::refs`],
    /// `None` where the stream names a picture that isn't there.
    pub lists: [Vec<Option<usize>>; 2],
}

/// A picture ready for the GPU.
#[derive(Clone)]
pub(crate) struct Picture {
    pub sps: Sps,
    pub pps: Pps,
    /// The first slice's header.
    pub header: Slice,
    pub slot: usize,
    /// `nal_ref_idc` isn't 0.
    pub reference: bool,
    pub top: i32,
    pub bottom: i32,
    /// The references before this picture's marking: short-term ones
    /// newest first, then long-term ones.
    pub refs: Vec<RefFrame>,
    /// Slice NAL units, each after a three-byte start code.
    pub data: Vec<u8>,
    pub slices: Vec<SliceUnit>,
    /// Every slice is I or SI.
    pub intra: bool,
}

impl Picture {
    pub fn nal(&self, slice: &SliceUnit) -> &[u8] {
        &self.data[slice.at..slice.at + slice.len]
    }

    fn push(&mut self, nal: &[u8], long: bool) {
        let header = if long {
            match h264::slice(nal, &self.sps, &self.pps) {
                Some(header) => Some(header),
                // A slice the hardware can't be told about is left out.
                None => return,
            }
        } else {
            None
        };
        if let Some((_, kind, _)) = h264::slice_start(nal) {
            self.intra &= kind == h264::I || kind == h264::SI;
        }
        let lists = header.as_ref().map(|h| ref_lists(self, h)).unwrap_or_default();
        self.data.extend_from_slice(&[0, 0, 1]);
        self.slices.push(SliceUnit { at: self.data.len(), len: nal.len(), header, lists });
        self.data.extend_from_slice(nal);
    }
}

/// A picture whose slices are being collected.
struct Pending {
    frame: Frame,
    reorder: u32,
    picture: Picture,
}

pub(crate) struct State {
    sps: Vec<Option<Sps>>,
    pps: Vec<Option<Pps>>,
    /// Each PPS as sent: 4:4:4 sequences read more scaling lists from it.
    pps_nals: Vec<Vec<u8>>,
    /// PPS ids last sent with slice groups (FMO), which aren't decoded.
    fmo: Vec<bool>,
    dpb: Vec<Frame>,
    pending: Option<Pending>,
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    prev_frame_num: u32,
    prev_frame_num_offset: i32,
    /// `frame_num` of the last reference frame, for gaps.
    prev_ref_frame_num: u32,
    max_long_term: Option<u32>,
    /// No picture decoded since the start, a reset or an end of sequence.
    fresh: bool,
    /// Started at an I frame that isn't IDR: frames shown before it are left
    /// out until the next IDR, their references are missing.
    skip_before: Option<i32>,
    dpb_frames: usize,
    shown: Shown,
    spare: (Vec<u8>, Vec<SliceUnit>),
}

impl Default for State {
    fn default() -> Self {
        Self {
            sps: vec![None; 32],
            pps: vec![None; 256],
            pps_nals: vec![Vec::new(); 256],
            fmo: vec![false; 256],
            dpb: Vec::new(),
            pending: None,
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            prev_frame_num: 0,
            prev_frame_num_offset: 0,
            prev_ref_frame_num: 0,
            max_long_term: None,
            fresh: true,
            skip_before: None,
            dpb_frames: 16,
            shown: Shown::default(),
            spare: Default::default(),
        }
    }
}

impl State {
    pub fn reset(&mut self) {
        self.pending = None;
        self.dpb.clear();
        self.fresh = true;
        self.skip_before = None;
    }

    pub fn nal<A: Accel>(&mut self, accel: &mut A, nal: &[u8], time: i64) -> Result<()> {
        match h264::nal_type(nal) {
            h264::SPS => {
                if let Some((id, sps)) = h264::sps(nal)
                    && let Some(slot) = self.sps.get_mut(id as usize)
                {
                    *slot = Some(sps);
                }
            }
            h264::PPS => {
                if let Some((id, pps)) = h264::pps(nal).or_else(|| h264::pps_for(nal, 3))
                    && let Some(slot) = self.pps.get_mut(id as usize)
                {
                    *slot = Some(pps);
                    self.fmo[id as usize] = false;
                    self.pps_nals[id as usize] = nal.to_vec();
                } else if let Some(id) = h264::fmo_pps(nal)
                    && let Some(slot) = self.pps.get_mut(id as usize)
                {
                    *slot = None;
                    self.fmo[id as usize] = true;
                }
            }
            h264::END_OF_SEQUENCE => {
                self.finish(accel)?;
                self.fresh = true;
            }
            kind if h264::is_slice(kind) => {
                let Some((first_mb, _, pps_id)) = h264::slice_start(nal) else {
                    return Ok(());
                };
                // Colour planes coded apart each start from macroblock 0.
                let sps = self.pps.get(pps_id as usize).and_then(|p| p.as_ref()).and_then(|p| self.sps.get(p.sps as usize)?.as_ref());
                let later_plane = sps.is_some_and(|s| s.separate_planes) && h264::colour_plane(nal).is_some_and(|c| c > 0);
                if first_mb == 0 && !later_plane {
                    self.finish(accel)?;
                    self.start(accel, nal, time)?;
                }
                if let Some(pending) = &mut self.pending {
                    pending.picture.push(nal, A::LONG_SLICES);
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Ends the stream: every waiting frame is shown.
    pub fn flush<A: Accel>(&mut self, accel: &mut A) -> Result<()> {
        self.finish(accel)?;
        while self.bump(accel) {}
        self.dpb.clear();
        Ok(())
    }

    /// Sets up the frame `nal` starts, or leaves it out.
    fn start<A: Accel>(&mut self, accel: &mut A, nal: &[u8], time: i64) -> Result<()> {
        let idr = h264::nal_type(nal) == h264::IDR;
        let reference = h264::ref_idc(nal) != 0;
        let Some((_, slice_type, pps_id)) = h264::slice_start(nal) else {
            return Ok(());
        };
        if self.fmo.get(pps_id as usize) == Some(&true) {
            return Err(Error::Unsupported("H.264 slice groups (FMO) aren't decoded".into()));
        }
        let Some(pps) = self.pps.get(pps_id as usize).and_then(Clone::clone) else {
            return Ok(());
        };
        let Some(sps) = self.sps.get(pps.sps as usize).and_then(Clone::clone) else {
            return Ok(());
        };
        let pps = if sps.chroma_format == 3 {
            h264::pps_for(&self.pps_nals[pps_id as usize], 3).map_or(pps, |p| p.1)
        } else {
            pps
        };
        let intra = slice_type == h264::I || slice_type == h264::SI;
        if self.fresh && !idr && !intra {
            // Waits for a frame decoding can start from.
            return Ok(());
        }
        let chroma = sps.chroma_format == 1 || (A::MONOCHROME && sps.chroma_format == 0);
        if !A::HIGH && (!chroma || sps.bit_depth_luma != 8 || sps.bit_depth_chroma != 8) {
            return Err(Error::Unsupported("only 8-bit 4:2:0 H.264 is decoded here".into()));
        }
        let bit_depth = if A::HIGH { sps.bit_depth_luma.max(sps.bit_depth_chroma) as u8 } else { 8 };
        let Some(header) = h264::slice(nal, &sps, &pps) else {
            return Ok(());
        };
        if header.field {
            return Err(Error::Unsupported("interlaced H.264 field pictures aren't decoded here".into()));
        }
        let dpb_frames = sps.dpb_frames() as usize;
        let layout = Layout {
            codec: VideoCodec::H264,
            bit_depth,
            width: sps.width(),
            height: sps.height(),
            count: (dpb_frames + 4).clamp(6, 24),
        };
        if idr || !accel.fits(&layout) {
            // Shows what came before and starts over.
            while self.bump(accel) {}
            self.dpb.clear();
            self.max_long_term = None;
        }
        if idr {
            self.skip_before = None;
        } else if self.fresh {
            // Picture order continues from this frame.
            self.prev_poc_msb = 0;
            self.prev_poc_lsb = header.poc_lsb as i32;
            self.prev_frame_num = header.frame_num;
            self.prev_frame_num_offset = 0;
            self.prev_ref_frame_num = header.frame_num;
        }
        let fresh = std::mem::replace(&mut self.fresh, false);
        accel.prepare(layout)?;
        self.dpb_frames = dpb_frames;
        let [left, right, top, bottom] = sps.crop;
        let width = sps.width().saturating_sub(left + right).max(2) & !1;
        let height = sps.height().saturating_sub(top + bottom).max(2) & !1;
        self.shown = Shown {
            area: (left & !1, top & !1, width, height),
            signal: Signal {
                sample_aspect: sps.sample_aspect,
                full_range: sps.full_range,
                primaries: sps.primaries,
                transfer: sps.transfer,
                matrix: sps.matrix,
            },
            bit_depth,
        };

        let max_frame_num = 1u32 << sps.log2_max_frame_num;
        let num = header.frame_num;
        if A::GAPS && !idr && !fresh && num != self.prev_ref_frame_num && num != (self.prev_ref_frame_num + 1) % max_frame_num {
            self.fill_gap(&sps, num);
        }
        let (top, bottom, poc_msb, frame_num_offset) = self.order(&sps, &header, idr, reference);
        let poc = top.min(bottom);
        if fresh && !idr {
            self.skip_before = Some(poc);
        }
        if self.skip_before.is_some_and(|first| poc < first) {
            return Ok(());
        }

        self.dpb.retain(|p| p.reference != Reference::None || p.output);
        let slot = accel.free_slot(&|slot| self.dpb.iter().any(|p| p.slot == slot))?;

        // Short-term references, newest first, then long-term ones, as
        // they are before this frame's marking.
        let mut refs: Vec<RefFrame> = self
            .dpb
            .iter()
            .rev()
            .filter(|p| p.reference == Reference::Short)
            .map(|p| RefFrame { slot: p.slot, top: p.top, bottom: p.bottom, frame_num: p.frame_num, long_term: false })
            .collect();
        refs.extend(self.dpb.iter().filter_map(|p| match p.reference {
            Reference::Long(idx) => Some(RefFrame { slot: p.slot, top: p.top, bottom: p.bottom, frame_num: idx, long_term: true }),
            _ => None,
        }));
        refs.truncate(16);

        // Marking applies once the frame is decoded; the references above
        // are those it decodes from.
        let mut frame = Frame { slot, frame_num: header.frame_num, top, bottom, reference: Reference::None, output: true, time };
        let mut reset = false;
        if reference {
            reset = self.mark(&sps, &header, idr, &mut frame);
            if reset {
                // Everything before shows first; order counts start over.
                while self.bump(accel) {}
                let base = frame.poc();
                frame.top -= base;
                frame.bottom -= base;
                frame.frame_num = 0;
            }
        }
        self.dpb.retain(|p| p.reference != Reference::None || p.output);

        if reference {
            (self.prev_poc_msb, self.prev_poc_lsb) = if reset { (0, frame.top) } else { (poc_msb, header.poc_lsb as i32) };
            self.prev_ref_frame_num = if reset { 0 } else { header.frame_num };
        }
        (self.prev_frame_num, self.prev_frame_num_offset) = if reset { (0, 0) } else { (header.frame_num, frame_num_offset) };

        let (mut data, mut slices) = std::mem::take(&mut self.spare);
        data.clear();
        slices.clear();
        let reorder = sps.reorder();
        let picture = Picture { sps, pps, header, slot, reference, top, bottom, refs, data, slices, intra: true };
        self.pending = Some(Pending { frame, reorder, picture });
        Ok(())
    }

    /// 8.2.5.2: the frames a gap in `frame_num` before `frame_num` leaves
    /// out become short-term references that were never decoded.
    fn fill_gap(&mut self, sps: &Sps, frame_num: u32) {
        let max = 1u32 << sps.log2_max_frame_num;
        let mut num = (self.prev_ref_frame_num + 1) % max;
        while num != frame_num {
            let offset = if self.prev_frame_num > num { self.prev_frame_num_offset + max as i32 } else { self.prev_frame_num_offset };
            (self.prev_frame_num, self.prev_frame_num_offset) = (num, offset);
            let poc = if sps.poc_type == 0 { self.prev_poc_msb + self.prev_poc_lsb } else { 2 * (offset + num as i32) };
            let current = num as i32;
            self.slide(sps, |p: &Frame| {
                let n = p.frame_num as i32;
                if n > current { n - max as i32 } else { n }
            });
            self.dpb.retain(|p| p.reference != Reference::None || p.output);
            self.dpb.push(Frame { slot: usize::MAX, frame_num: num, top: poc, bottom: poc, reference: Reference::Short, output: false, time: 0 });
            num = (num + 1) % max;
        }
        self.prev_ref_frame_num = (frame_num + max - 1) % max;
    }

    /// Top and bottom order counts (8.2.1), with the values the next frame
    /// counts from: the order count's high part and the frame number offset.
    fn order(&self, sps: &Sps, header: &Slice, idr: bool, reference: bool) -> (i32, i32, i32, i32) {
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

    /// Reference marking for a decoded reference frame (8.2.5). True when it
    /// resets the buffer (memory management operation 5).
    fn mark(&mut self, sps: &Sps, header: &Slice, idr: bool, frame: &mut Frame) -> bool {
        if idr {
            for p in &mut self.dpb {
                p.reference = Reference::None;
            }
            if header.long_term_reference {
                frame.reference = Reference::Long(0);
                self.max_long_term = Some(0);
            } else {
                frame.reference = Reference::Short;
                self.max_long_term = None;
            }
            return false;
        }
        frame.reference = Reference::Short;
        let max_frame_num = 1i32 << sps.log2_max_frame_num;
        let current = header.frame_num as i32;
        let pic_num = |p: &Frame| {
            let n = p.frame_num as i32;
            if n > current { n - max_frame_num } else { n }
        };
        let mut reset = false;
        match &header.mmco {
            Some(ops) => {
                for &Mmco { op, pic_num_diff, long_term } in ops {
                    let target = current - (pic_num_diff as i32 + 1);
                    match op {
                        1 => {
                            for p in self.dpb.iter_mut().filter(|p| p.reference == Reference::Short && pic_num(p) == target) {
                                p.reference = Reference::None;
                            }
                        }
                        2 => {
                            for p in self.dpb.iter_mut().filter(|p| p.reference == Reference::Long(long_term)) {
                                p.reference = Reference::None;
                            }
                        }
                        3 => {
                            let index = self.dpb.iter().position(|p| p.reference == Reference::Short && pic_num(p) == target);
                            for (i, p) in self.dpb.iter_mut().enumerate() {
                                if p.reference == Reference::Long(long_term) && Some(i) != index {
                                    p.reference = Reference::None;
                                }
                            }
                            if let Some(i) = index {
                                self.dpb[i].reference = Reference::Long(long_term);
                            }
                        }
                        4 => {
                            self.max_long_term = long_term.checked_sub(1);
                            for p in &mut self.dpb {
                                if let Reference::Long(idx) = p.reference
                                    && self.max_long_term.is_none_or(|max| idx > max)
                                {
                                    p.reference = Reference::None;
                                }
                            }
                        }
                        5 => {
                            for p in &mut self.dpb {
                                p.reference = Reference::None;
                            }
                            self.max_long_term = None;
                            reset = true;
                        }
                        6 => {
                            for p in self.dpb.iter_mut().filter(|p| p.reference == Reference::Long(long_term)) {
                                p.reference = Reference::None;
                            }
                            frame.reference = Reference::Long(long_term);
                        }
                        _ => {}
                    }
                }
            }
            None => self.slide(sps, pic_num),
        }
        // A stream that keeps too many references loses its oldest.
        let references = self.dpb.iter().filter(|p| p.reference != Reference::None).count();
        if references >= sps.max_num_ref_frames.max(1) as usize {
            self.slide(sps, pic_num);
        }
        reset
    }

    /// The sliding window: with the buffer full of references, the oldest
    /// short-term one goes.
    fn slide(&mut self, sps: &Sps, pic_num: impl Fn(&Frame) -> i32) {
        let references = self.dpb.iter().filter(|p| p.reference != Reference::None).count();
        if references < sps.max_num_ref_frames.max(1) as usize {
            return;
        }
        if let Some(oldest) = self.dpb.iter_mut().filter(|p| p.reference == Reference::Short).min_by_key(|p| pic_num(p)) {
            oldest.reference = Reference::None;
        }
    }

    /// Sends the collected frame to the GPU.
    pub fn finish<A: Accel>(&mut self, accel: &mut A) -> Result<()> {
        let Some(pending) = self.pending.take() else {
            return Ok(());
        };
        let result = if pending.picture.slices.is_empty() { Ok(()) } else { accel.h264(&pending.picture) };
        let Picture { data, slices, .. } = pending.picture;
        self.spare = (data, slices);
        result?;
        // A full buffer shows frames early; the new one may go first.
        self.dpb.push(pending.frame);
        while self.dpb.len() > self.dpb_frames || self.dpb.iter().filter(|p| p.output).count() > pending.reorder as usize {
            if !self.bump(accel) {
                break;
            }
        }
        Ok(())
    }

    /// Shows the waiting frame first in display order; false if none waits.
    fn bump<A: Accel>(&mut self, accel: &mut A) -> bool {
        let Some(i) = self.dpb.iter().enumerate().filter(|(_, p)| p.output).min_by_key(|(_, p)| p.poc()).map(|(i, _)| i) else {
            return false;
        };
        let (slot, time) = (self.dpb[i].slot, self.dpb[i].time);
        self.dpb[i].output = false;
        if self.dpb[i].reference == Reference::None {
            self.dpb.remove(i);
        }
        accel.output(slot, time, self.shown);
        true
    }
}

/// `RefPicList0` and `RefPicList1` of a frame's slice (8.2.4), as places in
/// `picture.refs`.
pub(crate) fn ref_lists(picture: &Picture, header: &Slice) -> [Vec<Option<usize>>; 2] {
    let kind = header.kind;
    if kind == h264::I || kind == h264::SI {
        return Default::default();
    }
    let refs = &picture.refs;
    let max_frame_num = 1i32 << picture.sps.log2_max_frame_num;
    let current = header.frame_num as i32;
    let pic_num = |r: &RefFrame| {
        let n = r.frame_num as i32;
        if n > current { n - max_frame_num } else { n }
    };
    let short: Vec<usize> = (0..refs.len()).filter(|&i| !refs[i].long_term).collect();
    let mut long: Vec<usize> = (0..refs.len()).filter(|&i| refs[i].long_term).collect();
    long.sort_by_key(|&i| refs[i].frame_num);
    let mut lists: [Vec<usize>; 2] = Default::default();
    if kind == h264::B {
        let poc = picture.top.min(picture.bottom);
        let mut before: Vec<usize> = short.iter().copied().filter(|&i| refs[i].poc() < poc).collect();
        let mut after: Vec<usize> = short.iter().copied().filter(|&i| refs[i].poc() > poc).collect();
        before.sort_by_key(|&i| std::cmp::Reverse(refs[i].poc()));
        after.sort_by_key(|&i| refs[i].poc());
        lists[0] = before.iter().chain(&after).chain(&long).copied().collect();
        lists[1] = after.iter().chain(&before).chain(&long).copied().collect();
        if lists[1].len() > 1 && lists[0] == lists[1] {
            lists[1].swap(0, 1);
        }
    } else {
        let mut by_num = short.clone();
        by_num.sort_by_key(|&i| std::cmp::Reverse(pic_num(&refs[i])));
        lists[0] = by_num.into_iter().chain(long.iter().copied()).collect();
    }
    let count = if kind == h264::B { 2 } else { 1 };
    let mut out: [Vec<Option<usize>>; 2] = Default::default();
    for x in 0..count {
        let active = header.num_ref_idx_minus1[x] as usize + 1;
        // One spare entry while modifications shift the list.
        let mut list: Vec<Option<usize>> = lists[x].iter().take(active).map(|&i| Some(i)).collect();
        list.resize(active + 1, None);
        let mut pred = current;
        for (at, &(idc, value)) in header.modifications[x].iter().enumerate().take(active) {
            let target = match idc {
                0 | 1 => {
                    let delta = value as i32 + 1;
                    let mut no_wrap = if idc == 0 { pred - delta } else { pred + delta };
                    if no_wrap < 0 {
                        no_wrap += max_frame_num;
                    } else if no_wrap >= max_frame_num {
                        no_wrap -= max_frame_num;
                    }
                    pred = no_wrap;
                    let num = if no_wrap > current { no_wrap - max_frame_num } else { no_wrap };
                    short.iter().copied().find(|&i| pic_num(&refs[i]) == num)
                }
                2 => long.iter().copied().find(|&i| refs[i].frame_num == value),
                _ => continue,
            };
            list.insert(at, target);
            list.pop();
            if target.is_some() {
                let mut next = at + 1;
                for c in at + 1..list.len() {
                    if list[c] != target {
                        list[next] = list[c];
                        next += 1;
                    }
                }
                list[next..].fill(None);
            }
        }
        list.truncate(active);
        out[x] = list;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hwdec::tests::{units, Recorder};

    const A: &[u8] = include_bytes!("testdata/a.264");

    /// A picture with `a.264`'s parameter sets, whose frame numbers wrap at 16.
    fn picture(refs: Vec<RefFrame>, frame_num: u32, poc: i32) -> Picture {
        let nals = units(A);
        let sps = nals.iter().find_map(|n| h264::sps(n).filter(|_| h264::nal_type(n) == h264::SPS)).unwrap().1;
        let pps = nals.iter().find_map(|n| h264::pps(n).filter(|_| h264::nal_type(n) == h264::PPS)).unwrap().1;
        assert_eq!(sps.log2_max_frame_num, 4);
        Picture {
            sps,
            pps,
            header: Slice { frame_num, ..Default::default() },
            slot: 0,
            reference: true,
            top: poc,
            bottom: poc,
            refs,
            data: Vec::new(),
            slices: Vec::new(),
            intra: false,
        }
    }

    fn short(slot: usize, frame_num: u32, poc: i32) -> RefFrame {
        RefFrame { slot, top: poc, bottom: poc, frame_num, long_term: false }
    }

    /// P lists go by descending picture number, wrapped; B lists by order
    /// count around the current picture; long-term references come last.
    #[test]
    fn builds_initial_lists() {
        // frame_num wraps at 16: 14 and 15 are older than 0 and 1.
        let refs = vec![short(0, 1, 30), short(1, 0, 28), short(2, 15, 26), short(3, 14, 24)];
        let mut p = picture(refs, 2, 32);
        p.refs.push(RefFrame { slot: 4, top: 2, bottom: 2, frame_num: 0, long_term: true });
        let header = Slice { kind: h264::P, frame_num: 2, num_ref_idx_minus1: [4, 0], ..Default::default() };
        let [l0, l1] = ref_lists(&p, &header);
        assert_eq!(l0, [Some(0), Some(1), Some(2), Some(3), Some(4)]);
        assert!(l1.is_empty());

        // A B frame at 27 between 26 and 28.
        let header = Slice { kind: h264::B, frame_num: 2, num_ref_idx_minus1: [1, 2], ..Default::default() };
        p.top = 27;
        p.bottom = 27;
        let [l0, l1] = ref_lists(&p, &header);
        assert_eq!(l0, [Some(2), Some(3)]);
        assert_eq!(l1, [Some(1), Some(0), Some(2)]);

        // With one reference both lists match; the second entry swaps with
        // the first only when there are two.
        let p = picture(vec![short(0, 1, 30), short(1, 0, 28)], 2, 40);
        let header = Slice { kind: h264::B, frame_num: 2, num_ref_idx_minus1: [1, 1], ..Default::default() };
        let [l0, l1] = ref_lists(&p, &header);
        assert_eq!(l0, [Some(0), Some(1)]);
        assert_eq!(l1, [Some(1), Some(0)]);
    }

    /// The modifications of slice 5 of `a.264` (x264's weightp copies the
    /// reference): picture numbers 1, 1, 2 and 0 from frame_num 3.
    #[test]
    fn modifies_lists() {
        let refs = vec![short(0, 2, 8), short(1, 1, 16), short(2, 0, 0)];
        let p = picture(refs, 3, 32);
        let header = Slice {
            kind: h264::P,
            frame_num: 3,
            num_ref_idx_minus1: [3, 0],
            modifications: [vec![(0, 1), (0, 15), (1, 0), (0, 1)], vec![]],
            ..Default::default()
        };
        let [l0, _] = ref_lists(&p, &header);
        assert_eq!(l0, [Some(1), Some(1), Some(0), Some(2)]);
    }

    /// Decodes a stream with access unit delimiters; each unit's time is
    /// its place in decoding order.
    fn decode(stream: &[u8]) -> Recorder {
        let mut accel = Recorder::default();
        let mut state = State::default();
        let mut unit = -1;
        for nal in units(stream) {
            if h264::nal_type(nal) == 9 {
                unit += 1;
            }
            state.nal(&mut accel, nal, unit).unwrap();
        }
        state.flush(&mut accel).unwrap();
        accel
    }

    /// `a.264`, x264 with B-pyramid, weighted prediction and marking
    /// operations, against what `trace_headers` reads from it.
    #[test]
    fn follows_a_b_pyramid() {
        let accel = decode(A);
        let pictures = &accel.h264;
        assert_eq!(pictures.len(), 12);
        // Slice data starts where trace_headers' slice header ends.
        let ends: Vec<u32> = pictures.iter().map(|p| p.slices[0].header.as_ref().unwrap().header_bits).collect();
        assert_eq!(ends, [40, 44, 45, 46, 46, 87, 58, 46, 46, 89, 58, 46]);
        let lsbs: Vec<u32> = pictures.iter().map(|p| p.header.poc_lsb).collect();
        assert_eq!(lsbs, [0, 8, 4, 2, 6, 16, 12, 10, 14, 22, 18, 20]);
        let order: Vec<i32> = pictures.iter().map(|p| p.top).collect();
        assert_eq!(order, [0, 8, 4, 2, 6, 16, 12, 10, 14, 22, 18, 20]);

        // Frame 3, a B frame at 2 with one reference before it and two after.
        let p = &pictures[3];
        let slice = &p.slices[0];
        let header = slice.header.as_ref().unwrap();
        assert_eq!((header.kind, header.num_ref_idx_minus1, header.qp_delta), (h264::B, [0, 1], 11));
        let pocs = |list: &[Option<usize>]| list.iter().map(|i| p.refs[i.unwrap()].top).collect::<Vec<_>>();
        assert_eq!(pocs(&slice.lists[0]), [0]);
        assert_eq!(pocs(&slice.lists[1]), [4, 8]);

        // Frame 5, the P frame with its list modified and weights.
        let p = &pictures[5];
        let header = p.slices[0].header.as_ref().unwrap();
        let weights = header.weights.as_ref().unwrap();
        assert_eq!(weights.luma[0], [None, Some((1, -1)), None, None]);
        assert_eq!(header.num_ref_idx_minus1[0], 3);
        // frame_num 3: picture numbers 1, 1, 2, 0 are POC 8, 8, 4, 0.
        let pocs: Vec<i32> = p.slices[0].lists[0].iter().map(|i| p.refs[i.unwrap()].top).collect();
        assert_eq!(pocs, [8, 8, 4, 0]);

        // Frame 6 drops two references by marking; frame 7 sees what's left.
        let header = pictures[6].slices[0].header.as_ref().unwrap();
        assert_eq!(header.mmco.as_ref().unwrap().len(), 2);
        let refs: Vec<i32> = pictures[7].refs.iter().map(|r| r.top).collect();
        assert_eq!(refs, [12, 16, 8]);

        // Every picture comes out once, by order count.
        let times: Vec<i64> = accel.shown.iter().map(|s| s.1).collect();
        assert_eq!(times, [0, 3, 2, 4, 1, 7, 6, 8, 5, 10, 11, 9]);
    }

    /// `b.264`, two CAVLC slices a frame with deblocking offsets.
    #[test]
    fn reads_every_slice() {
        let accel = decode(include_bytes!("testdata/b.264"));
        let p = &accel.h264[0];
        assert_eq!(p.slices.len(), 2);
        let headers: Vec<&Slice> = accel.h264.iter().flat_map(|p| p.slices.iter().map(|s| s.header.as_ref().unwrap())).collect();
        let fields: Vec<(u32, u32, i32, u32)> = headers.iter().take(6).map(|h| (h.first_mb, h.kind, h.qp_delta, h.header_bits)).collect();
        assert_eq!(fields, [(0, 2, 5, 45), (24, 2, -13, 55), (0, 0, 6, 48), (24, 0, -13, 58), (0, 1, 11, 48), (24, 1, -9, 56)]);
        assert!(headers.iter().all(|h| (h.disable_deblocking_filter_idc, h.alpha_offset_div2, h.beta_offset_div2) == (0, -1, 2)));
        // Each slice's bytes follow a start code.
        for s in &p.slices {
            assert_eq!(&p.data[s.at - 3..s.at], &[0, 0, 1]);
            assert_eq!(p.nal(s)[0] & 0x1f, 5);
        }
    }
}
