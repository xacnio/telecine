//! H.264 for hardware decoders: picture order counts, reference marking,
//! the decoded picture buffer, reference lists and output order. Field
//! pictures only for accelerators that take them ([`Accel::FIELDS`]).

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

/// A frame in the decoded picture buffer, or the fields of one decoded so far.
struct Frame {
    slot: usize,
    frame_num: u32,
    top: i32,
    bottom: i32,
    /// Fields decoded: 1 the top one, 2 the bottom one.
    fields: u8,
    /// Coded as two fields or as an MBAFF frame.
    interlaced: bool,
    /// Marking of the top and of the bottom field.
    marks: [Reference; 2],
    output: bool,
    time: i64,
}

impl Frame {
    fn poc(&self) -> i32 {
        match self.fields {
            1 => self.top,
            2 => self.bottom,
            _ => self.top.min(self.bottom),
        }
    }

    /// The marking of the frame as a whole: both fields, marked alike.
    fn reference(&self) -> Reference {
        if self.fields == 3 && self.marks[0] == self.marks[1] { self.marks[0] } else { Reference::None }
    }

    /// Some field is a reference.
    fn referenced(&self) -> bool {
        self.marks != [Reference::None; 2]
    }

    fn unmark(&mut self) {
        self.marks = [Reference::None; 2];
    }

    /// Fields marked `mark`, as [`Frame::fields`] bits.
    fn marked(&self, mark: impl Fn(Reference) -> bool) -> u8 {
        (0..2).filter(|&f| self.fields & (1 << f) != 0 && mark(self.marks[f])).fold(0, |m, f| m | 1 << f)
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
    /// Fields that are references of this kind: 1 the top one, 2 the
    /// bottom one; always both for a frame.
    pub fields: u8,
}

impl RefFrame {
    fn poc(&self) -> i32 {
        match self.fields {
            1 => self.top,
            2 => self.bottom,
            _ => self.top.min(self.bottom),
        }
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
    /// `None` where the stream names a picture that isn't there. A field
    /// picture's lists take fields: twice the place, plus 1 for the bottom
    /// field.
    pub lists: [Vec<Option<usize>>; 2],
    /// Data partitions B and C of a partition A, as [`at`](Self::at) and
    /// [`len`](Self::len) give the slice.
    pub parts: [Option<(usize, usize)>; 2],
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
    /// The second field of the frame in `slot`, whose first field came
    /// before.
    pub second: bool,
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
        self.slices.push(SliceUnit { at: self.data.len(), len: nal.len(), header, lists, parts: [None; 2] });
        self.data.extend_from_slice(nal);
    }

    /// Partition B or C to the partition A it goes with.
    fn attach(&mut self, nal: &[u8]) {
        let Some(p) = h264::partition(nal, &self.sps, &self.pps) else { return };
        let k = (h264::nal_type(nal) - h264::PARTITION_B) as usize;
        let found = self.slices.iter().rposition(|s| {
            s.header.as_ref().is_some_and(|h| {
                (h.slice_id, h.colour_plane, h.redundant_pic_cnt) == (p.slice_id, p.colour_plane, p.redundant_pic_cnt)
            }) && h264::nal_type(&self.data[s.at..]) == h264::PARTITION_A
        });
        if let Some(i) = found
            && self.slices[i].parts[k].is_none()
        {
            self.data.extend_from_slice(&[0, 0, 1]);
            self.slices[i].parts[k] = Some((self.data.len(), nal.len()));
            self.data.extend_from_slice(nal);
        }
    }
}

/// What tells a primary coded picture from the next (7.4.1.2.4).
#[derive(Clone, PartialEq)]
struct PictureId {
    pps: u32,
    frame_num: u32,
    field: bool,
    bottom: bool,
    reference: bool,
    idr: Option<u32>,
    poc: (u32, i32, [i32; 2]),
}

impl PictureId {
    fn of(nal: &[u8], pps: u32, h: &Slice) -> Self {
        Self {
            pps,
            frame_num: h.frame_num,
            field: h.field,
            bottom: h.bottom,
            reference: h264::ref_idc(nal) != 0,
            idr: (h264::nal_type(nal) == h264::IDR).then_some(h.idr_pic_id),
            poc: (h.poc_lsb, h.delta_poc_bottom, h.delta_poc),
        }
    }
}

/// A picture whose slices are being collected.
struct Pending {
    frame: Frame,
    reorder: u32,
    picture: Picture,
}

/// A first field whose frame waits for the other field.
#[derive(Clone, Copy)]
struct Open {
    slot: usize,
    bottom: bool,
    frame_num: u32,
}

pub(crate) struct State {
    sps: Vec<Option<Sps>>,
    pps: Vec<Option<Pps>>,
    /// Each PPS as sent: 4:4:4 sequences read more scaling lists from it.
    pps_nals: Vec<Vec<u8>>,
    /// PPS ids last sent with slice groups (FMO).
    fmo: Vec<bool>,
    /// With [`Accel::EXTENDED`]: the picture the last slice belonged to,
    /// and the first macroblocks (with colour planes) of its slices.
    current: Option<(PictureId, Vec<(u32, u32)>)>,
    dpb: Vec<Frame>,
    pending: Option<Pending>,
    open: Option<Open>,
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
            current: None,
            dpb: Vec::new(),
            pending: None,
            open: None,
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
        self.open = None;
        self.current = None;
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
                if let Some((id, pps)) = h264::pps_for(nal, 1).or_else(|| h264::pps_for(nal, 3))
                    && let Some(slot) = self.pps.get_mut(id as usize)
                {
                    self.fmo[id as usize] = pps.slice_groups.is_some();
                    *slot = Some(pps);
                    self.pps_nals[id as usize] = nal.to_vec();
                }
            }
            h264::END_OF_SEQUENCE => {
                self.finish(accel)?;
                self.open = None;
                self.current = None;
                self.fresh = true;
            }
            kind if A::EXTENDED && (h264::is_slice(kind) || kind == h264::PARTITION_A) => self.slice(accel, nal, time)?,
            h264::PARTITION_B | h264::PARTITION_C if A::EXTENDED => {
                if let Some(pending) = &mut self.pending {
                    pending.picture.attach(nal);
                }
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

    /// A slice or partition A with [`Accel::EXTENDED`]: a new picture starts
    /// at a slice whose header tells a new primary picture, or that starts
    /// where one of the picture's slices did. Redundant slices join the
    /// picture before them.
    fn slice<A: Accel>(&mut self, accel: &mut A, nal: &[u8], time: i64) -> Result<()> {
        let Some((_, _, pps_id)) = h264::slice_start(nal) else {
            return Ok(());
        };
        let Some(pps) = self.pps.get(pps_id as usize).and_then(|p| p.as_ref()) else {
            return Ok(());
        };
        let Some(sps) = self.sps.get(pps.sps as usize).and_then(|s| s.as_ref()) else {
            return Ok(());
        };
        let Some(header) = h264::slice(nal, sps, pps) else {
            return Ok(());
        };
        let id = PictureId::of(nal, pps_id, &header);
        let first = (header.colour_plane, header.first_mb);
        let new = header.redundant_pic_cnt == 0
            && self.current.as_ref().is_none_or(|(current, firsts)| *current != id || firsts.contains(&first));
        if new {
            self.current = Some((id, Vec::new()));
            self.finish(accel)?;
            self.start(accel, nal, time)?;
        }
        if let Some((_, firsts)) = &mut self.current
            && header.redundant_pic_cnt == 0
        {
            firsts.push(first);
        }
        if let Some(pending) = &mut self.pending {
            pending.picture.push(nal, A::LONG_SLICES);
        }
        Ok(())
    }

    /// Ends the stream: every waiting frame is shown.
    pub fn flush<A: Accel>(&mut self, accel: &mut A) -> Result<()> {
        self.finish(accel)?;
        self.open = None;
        self.current = None;
        while self.bump(accel) {}
        self.dpb.clear();
        Ok(())
    }

    /// Sets up the picture `nal` starts, or leaves it out.
    fn start<A: Accel>(&mut self, accel: &mut A, nal: &[u8], time: i64) -> Result<()> {
        let idr = h264::nal_type(nal) == h264::IDR;
        let reference = h264::ref_idc(nal) != 0;
        // A field waiting for its pair gets it now or never.
        let open = self.open.take();
        let Some((_, slice_type, pps_id)) = h264::slice_start(nal) else {
            return Ok(());
        };
        if !A::EXTENDED && self.fmo.get(pps_id as usize) == Some(&true) {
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
        let field = header.field;
        if field && !A::FIELDS {
            return Err(Error::Unsupported("interlaced H.264 field pictures aren't decoded here".into()));
        }
        // The other field of the frame the last picture started.
        let pair = open.filter(|o| field && !idr && o.frame_num == header.frame_num && o.bottom != header.bottom);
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
            ..Shown::default()
        };

        let max_frame_num = 1u32 << sps.log2_max_frame_num;
        let num = header.frame_num;
        if A::GAPS && !idr && !fresh && num != self.prev_ref_frame_num && num != (self.prev_ref_frame_num + 1) % max_frame_num {
            self.fill_gap(&sps, num);
        }
        let (top, bottom, poc_msb, frame_num_offset) = self.order(&sps, &header, idr, reference);
        let poc = if !field {
            top.min(bottom)
        } else if header.bottom {
            bottom
        } else {
            top
        };
        if fresh && !idr {
            self.skip_before = Some(poc);
        }
        if self.skip_before.is_some_and(|first| poc < first) {
            return Ok(());
        }

        self.dpb.retain(|p| p.referenced() || p.output);
        // The first field's frame takes the second field too.
        let first = pair.and_then(|o| self.dpb.iter().position(|p| p.slot == o.slot)).map(|i| self.dpb.remove(i));
        let second = first.is_some();
        let slot = match &first {
            Some(f) => f.slot,
            None => accel.free_slot(&|slot| self.dpb.iter().any(|p| p.slot == slot))?,
        };

        // The references before this picture's marking: short-term ones
        // newest first, then long-term ones. A field sees single fields, and
        // the first field of its own frame.
        let mut refs = Vec::new();
        let kinds: [fn(Reference) -> bool; 2] = [|m| m == Reference::Short, |m| matches!(m, Reference::Long(_))];
        for (long_term, kind) in [false, true].into_iter().zip(kinds) {
            let entries = first.iter().chain(self.dpb.iter().rev());
            refs.extend(entries.filter_map(|p| {
                let fields = if field { p.marked(kind) } else if kind(p.reference()) { 3 } else { 0 };
                let frame_num = match p.marks[fields.trailing_zeros().min(1) as usize] {
                    Reference::Long(idx) => idx,
                    _ => p.frame_num,
                };
                (fields != 0).then_some(RefFrame { slot: p.slot, top: p.top, bottom: p.bottom, frame_num, long_term, fields })
            }));
        }
        refs.truncate(if field { 33 } else { 16 });

        // Marking applies once the picture is decoded; the references above
        // are those it decodes from.
        let mut frame = first.unwrap_or(Frame {
            slot,
            frame_num: header.frame_num,
            top,
            bottom,
            fields: 0,
            interlaced: field || sps.mbaff,
            marks: [Reference::None; 2],
            output: true,
            time,
        });
        if !field {
            frame.fields = 3;
        } else if header.bottom {
            frame.fields |= 2;
            frame.bottom = bottom;
        } else {
            frame.fields |= 1;
            frame.top = top;
        }
        let mut reset = false;
        if reference {
            reset = self.mark(&sps, &header, idr, &mut frame, second);
            if reset {
                // Everything before shows first; order counts start over.
                while self.bump(accel) {}
                if !field {
                    let base = frame.poc();
                    frame.top -= base;
                    frame.bottom -= base;
                } else if header.bottom {
                    frame.bottom = 0;
                } else {
                    frame.top = 0;
                }
                frame.frame_num = 0;
            }
        }
        self.dpb.retain(|p| p.referenced() || p.output);

        if reference {
            (self.prev_poc_msb, self.prev_poc_lsb) = if reset {
                (0, if field { 0 } else { frame.top })
            } else {
                (poc_msb, header.poc_lsb as i32)
            };
            self.prev_ref_frame_num = if reset { 0 } else { header.frame_num };
        }
        (self.prev_frame_num, self.prev_frame_num_offset) = if reset { (0, 0) } else { (header.frame_num, frame_num_offset) };

        let (mut data, mut slices) = std::mem::take(&mut self.spare);
        data.clear();
        slices.clear();
        let reorder = sps.reorder();
        let (top, bottom) = (frame.top, frame.bottom);
        let picture = Picture { sps, pps, header, slot, reference, top, bottom, refs, data, slices, intra: true, second };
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
            self.slide(sps, 0, |n| if n as i32 > current { n as i32 - max as i32 } else { n as i32 });
            self.dpb.retain(|p| p.referenced() || p.output);
            let marks = [Reference::Short; 2];
            self.dpb.push(Frame { slot: usize::MAX, frame_num: num, top: poc, bottom: poc, fields: 3, interlaced: false, marks, output: false, time: 0 });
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
                // A bottom field's count is its own.
                if header.field { (top, top, msb, frame_num_offset) } else { (top, top + header.delta_poc_bottom, msb, frame_num_offset) }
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
                let bottom = if header.field {
                    expected + sps.offset_for_top_to_bottom_field + header.delta_poc[0]
                } else {
                    top + sps.offset_for_top_to_bottom_field + header.delta_poc[1]
                };
                (top, bottom, 0, frame_num_offset)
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

    /// Reference marking for a decoded reference picture (8.2.5), `frame`
    /// the current one, with its first field for a `second` field. True when
    /// it resets the buffer (memory management operation 5).
    fn mark(&mut self, sps: &Sps, header: &Slice, idr: bool, frame: &mut Frame, second: bool) -> bool {
        use Reference::{Long, None as Unused, Short};
        let field = header.field;
        let parity = header.bottom as usize;
        // The fields this picture is.
        let own: &[usize] = if !field { &[0, 1] } else if header.bottom { &[1] } else { &[0] };
        if idr {
            for p in &mut self.dpb {
                p.unmark();
            }
            let mark = if header.long_term_reference { Long(0) } else { Short };
            self.max_long_term = header.long_term_reference.then_some(0);
            for &f in own {
                frame.marks[f] = mark;
            }
            return false;
        }
        let max_frame_num = 1i32 << sps.log2_max_frame_num;
        let current = header.frame_num as i32;
        let wrap = move |n: u32| if n as i32 > current { n as i32 - max_frame_num } else { n as i32 };
        // PicNum and LongTermPicNum of field `f`, or of a frame (8.2.4.1).
        let pic_num = |n: u32, f: usize| if field { 2 * wrap(n) + (f == parity) as i32 } else { wrap(n) };
        let long_num = |idx: u32, f: usize| if field { 2 * idx as i32 + (f == parity) as i32 } else { idx as i32 };
        let curr_pic_num = if field { 2 * current + 1 } else { current };
        // Frames take both fields, a field picture one at a time.
        let fields: &[usize] = if field { &[0, 1] } else { &[0] };
        let mut reset = false;
        let mut long_current = false;
        match &header.mmco {
            Some(ops) => {
                for &Mmco { op, pic_num_diff, long_term } in ops {
                    let target = curr_pic_num - (pic_num_diff as i32 + 1);
                    let count = self.dpb.len();
                    // The picture `target` names: a place in the buffer,
                    // `count` for the current frame, and a field.
                    let named = self.dpb.iter().chain(std::iter::once(&*frame)).enumerate().find_map(|(i, p)| {
                        let f = fields.iter().copied().find(|&f| {
                            let short = if field { p.fields & (1 << f) != 0 && p.marks[f] == Short } else { p.reference() == Short };
                            short && pic_num(p.frame_num, f) == target
                        })?;
                        Some((i, f))
                    });
                    let mut all: Vec<&mut Frame> = self.dpb.iter_mut().chain(std::iter::once(&mut *frame)).collect();
                    match op {
                        1 => {
                            if let Some((i, f)) = named {
                                if field { all[i].marks[f] = Unused } else { all[i].unmark() }
                            }
                        }
                        2 => {
                            for p in all.iter_mut() {
                                if !field {
                                    if p.reference() == Long(long_term) {
                                        p.unmark();
                                    }
                                    continue;
                                }
                                for (f, mark) in p.marks.iter_mut().enumerate() {
                                    if let Long(idx) = *mark
                                        && long_num(idx, f) == long_term as i32
                                    {
                                        *mark = Unused;
                                    }
                                }
                            }
                        }
                        3 | 6 => {
                            // The index leaves any other frame that has it.
                            let keep = if op == 3 { named.map(|n| n.0) } else { Some(count) };
                            for (i, p) in all.iter_mut().enumerate() {
                                for mark in &mut p.marks {
                                    if *mark == Long(long_term) && Some(i) != keep {
                                        *mark = Unused;
                                    }
                                }
                            }
                            match (op, named) {
                                (3, Some((i, f))) => {
                                    for f in if field { vec![f] } else { vec![0, 1] } {
                                        all[i].marks[f] = Long(long_term);
                                    }
                                }
                                (6, _) => {
                                    for &f in own {
                                        all[count].marks[f] = Long(long_term);
                                    }
                                    long_current = true;
                                }
                                _ => {}
                            }
                        }
                        4 => {
                            self.max_long_term = long_term.checked_sub(1);
                            for p in all.iter_mut() {
                                for mark in &mut p.marks {
                                    if let Long(idx) = *mark
                                        && self.max_long_term.is_none_or(|max| idx > max)
                                    {
                                        *mark = Unused;
                                    }
                                }
                            }
                        }
                        5 => {
                            for p in all.iter_mut() {
                                p.unmark();
                            }
                            self.max_long_term = None;
                            reset = true;
                        }
                        _ => {}
                    }
                }
            }
            // The second field of a short-term pair just joins it.
            None if second && frame.marks[1 - parity] == Short => {}
            None => self.slide(sps, frame.referenced() as usize, wrap),
        }
        if !long_current {
            for &f in own {
                frame.marks[f] = Short;
            }
        }
        // A stream that keeps too many references loses its oldest.
        let references = self.dpb.iter().filter(|p| p.referenced()).count();
        if !second && references >= sps.max_num_ref_frames.max(1) as usize {
            self.slide(sps, 0, wrap);
        }
        reset
    }

    /// The sliding window: with the buffer full of references, the oldest
    /// short-term frame goes. `extra` counts references outside the buffer.
    fn slide(&mut self, sps: &Sps, extra: usize, wrap: impl Fn(u32) -> i32) {
        let references = self.dpb.iter().filter(|p| p.referenced()).count() + extra;
        if references < sps.max_num_ref_frames.max(1) as usize {
            return;
        }
        let short = self.dpb.iter_mut().filter(|p| p.marks.contains(&Reference::Short));
        if let Some(oldest) = short.min_by_key(|p| wrap(p.frame_num)) {
            oldest.unmark();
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
        let header = &pending.picture.header;
        if header.field && !pending.picture.second {
            self.open = Some(Open { slot: pending.frame.slot, bottom: header.bottom, frame_num: header.frame_num });
        }
        // A full buffer shows frames early; the new one may go first. A
        // frame waiting for its second field isn't one to reorder yet.
        self.dpb.push(pending.frame);
        let open = self.open.map(|o| o.slot);
        let waiting = |dpb: &[Frame]| dpb.iter().filter(|p| p.output && Some(p.slot) != open).count();
        while self.dpb.len() > self.dpb_frames || waiting(&self.dpb) > pending.reorder as usize {
            if !self.bump(accel) {
                break;
            }
        }
        Ok(())
    }

    /// Shows the waiting frame first in display order; false if none waits.
    fn bump<A: Accel>(&mut self, accel: &mut A) -> bool {
        // A frame waiting for its second field stays.
        let open = self.open.map(|o| o.slot);
        let waiting = self.dpb.iter().enumerate().filter(|(_, p)| p.output && Some(p.slot) != open);
        let Some(i) = waiting.min_by_key(|(_, p)| p.poc()).map(|(i, _)| i) else {
            return false;
        };
        let f = &self.dpb[i];
        let (slot, time) = (f.slot, f.time);
        // A lone field counts as the first one.
        let shown = Shown { interlaced: f.interlaced, top_field_first: f.fields & 2 == 0 || f.fields == 3 && f.top <= f.bottom, fields: f.fields, ..self.shown };
        self.dpb[i].output = false;
        if !self.dpb[i].referenced() {
            self.dpb.remove(i);
        }
        accel.output(slot, time, shown);
        true
    }
}

/// `RefPicList0` and `RefPicList1` of a slice (8.2.4), as places in
/// `picture.refs`, or for a field picture as fields (see
/// [`SliceUnit::lists`]).
pub(crate) fn ref_lists(picture: &Picture, header: &Slice) -> [Vec<Option<usize>>; 2] {
    let kind = header.kind;
    if kind == h264::I || kind == h264::SI {
        return Default::default();
    }
    let refs = &picture.refs;
    let field = header.field;
    let parity = header.bottom as usize;
    let max_frame_num = 1i32 << picture.sps.log2_max_frame_num;
    let current = header.frame_num as i32;
    let wrap = |r: &RefFrame| {
        let n = r.frame_num as i32;
        if n > current { n - max_frame_num } else { n }
    };
    let short: Vec<usize> = (0..refs.len()).filter(|&i| !refs[i].long_term).collect();
    let mut long: Vec<usize> = (0..refs.len()).filter(|&i| refs[i].long_term).collect();
    long.sort_by_key(|&i| refs[i].frame_num);
    // Frames in list order, then fields from them by 8.2.4.2.5.
    let mut lists: [Vec<usize>; 2] = Default::default();
    let mut ordered: [Vec<usize>; 2] = Default::default();
    if kind == h264::B {
        let poc = if !field {
            picture.top.min(picture.bottom)
        } else if header.bottom {
            picture.bottom
        } else {
            picture.top
        };
        let mut before: Vec<usize> = short.iter().copied().filter(|&i| refs[i].poc() <= poc).collect();
        let mut after: Vec<usize> = short.iter().copied().filter(|&i| refs[i].poc() > poc).collect();
        before.sort_by_key(|&i| std::cmp::Reverse(refs[i].poc()));
        after.sort_by_key(|&i| refs[i].poc());
        ordered[0] = before.iter().chain(&after).copied().collect();
        ordered[1] = after.iter().chain(&before).copied().collect();
    } else {
        ordered[0] = short.clone();
        ordered[0].sort_by_key(|&i| std::cmp::Reverse(wrap(&refs[i])));
    }
    let count = if kind == h264::B { 2 } else { 1 };
    for x in 0..count {
        lists[x] = if field {
            let mut list = alternate(refs, &ordered[x], parity);
            list.extend(alternate(refs, &long, parity));
            list
        } else {
            ordered[x].iter().chain(&long).copied().collect()
        };
    }
    if lists[1].len() > 1 && lists[0] == lists[1] {
        lists[1].swap(0, 1);
    }

    // Picture numbers (8.2.4.1) of what the lists hold.
    let (curr_pic_num, max_pic_num) = if field { (2 * current + 1, 2 * max_frame_num) } else { (current, max_frame_num) };
    let same = |at: usize| (at & 1 == parity) as i32;
    let pic_num = |at: usize| if field { 2 * wrap(&refs[at >> 1]) + same(at) } else { wrap(&refs[at]) };
    let long_num = |at: usize| if field { 2 * refs[at >> 1].frame_num as i32 + same(at) } else { refs[at].frame_num as i32 };
    let all = |long_term: bool| -> Vec<usize> {
        let of = |i: usize| refs[i].long_term == long_term;
        if field {
            (0..2 * refs.len()).filter(|&at| of(at >> 1) && refs[at >> 1].fields & (1 << (at & 1)) != 0).collect()
        } else {
            (0..refs.len()).filter(|&i| of(i)).collect()
        }
    };
    let (shorts, longs) = (all(false), all(true));
    let mut out: [Vec<Option<usize>>; 2] = Default::default();
    for x in 0..count {
        let active = header.num_ref_idx_minus1[x] as usize + 1;
        // One spare entry while modifications shift the list.
        let mut list: Vec<Option<usize>> = lists[x].iter().take(active).map(|&i| Some(i)).collect();
        list.resize(active + 1, None);
        let mut pred = curr_pic_num;
        for (at, &(idc, value)) in header.modifications[x].iter().enumerate().take(active) {
            let target = match idc {
                0 | 1 => {
                    let delta = value as i32 + 1;
                    let mut no_wrap = if idc == 0 { pred - delta } else { pred + delta };
                    if no_wrap < 0 {
                        no_wrap += max_pic_num;
                    } else if no_wrap >= max_pic_num {
                        no_wrap -= max_pic_num;
                    }
                    pred = no_wrap;
                    let num = if no_wrap > curr_pic_num { no_wrap - max_pic_num } else { no_wrap };
                    shorts.iter().copied().find(|&i| pic_num(i) == num)
                }
                2 => longs.iter().copied().find(|&i| long_num(i) == value as i32),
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

/// Fields from frames in list order, parities taking turns from `parity`;
/// where one parity runs out, the rest of the other follow (8.2.4.2.5).
fn alternate(refs: &[RefFrame], frames: &[usize], parity: usize) -> Vec<usize> {
    let has = |i: usize, f: usize| refs[i].fields & (1 << f) != 0;
    let mut next = [0; 2];
    let mut out = Vec::new();
    let mut f = parity;
    loop {
        match frames[next[f]..].iter().position(|&i| has(i, f)) {
            Some(k) => {
                let i = frames[next[f] + k];
                out.push(2 * i + f);
                next[f] += k + 1;
                f ^= 1;
            }
            None => {
                let g = f ^ 1;
                out.extend(frames[next[g]..].iter().filter(|&&i| has(i, g)).map(|&i| 2 * i + g));
                return out;
            }
        }
    }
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
            second: false,
        }
    }

    fn short(slot: usize, frame_num: u32, poc: i32) -> RefFrame {
        RefFrame { slot, top: poc, bottom: poc, frame_num, long_term: false, fields: 3 }
    }

    /// P lists go by descending picture number, wrapped; B lists by order
    /// count around the current picture; long-term references come last.
    #[test]
    fn builds_initial_lists() {
        // frame_num wraps at 16: 14 and 15 are older than 0 and 1.
        let refs = vec![short(0, 1, 30), short(1, 0, 28), short(2, 15, 26), short(3, 14, 24)];
        let mut p = picture(refs, 2, 32);
        p.refs.push(RefFrame { slot: 4, top: 2, bottom: 2, frame_num: 0, long_term: true, fields: 3 });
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

    /// Field lists take fields of the same parity first, then turns; a
    /// frame short of one field gives its place to the next that has it.
    #[test]
    fn builds_field_lists() {
        let mut refs = vec![short(0, 1, 30), short(1, 0, 28)];
        refs[1].fields = 1;
        let mut p = picture(refs, 2, 32);
        let mut header = Slice { kind: h264::P, frame_num: 2, field: true, num_ref_idx_minus1: [3, 0], ..Default::default() };
        assert_eq!(ref_lists(&p, &header)[0], [Some(0), Some(1), Some(2), None]);
        header.bottom = true;
        assert_eq!(ref_lists(&p, &header)[0], [Some(1), Some(0), Some(2), None]);
        // From picture number 5, 2 is frame_num 1's bottom field: the
        // opposite parity of a top field.
        header.bottom = false;
        header.modifications[0] = vec![(0, 2)];
        assert_eq!(ref_lists(&p, &header)[0], [Some(1), Some(0), Some(2), None]);
        p.refs[1].fields = 3;
        header.modifications[0].clear();
        assert_eq!(ref_lists(&p, &header)[0], [Some(0), Some(1), Some(2), Some(3)]);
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
