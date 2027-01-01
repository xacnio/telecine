//! HEVC for hardware decoders: picture order, reference picture sets, the
//! decoded picture buffer, reference lists and output order.

use super::{Accel, Layout, Shown};
use crate::error::{Error, Result};
use crate::hevc::{self, ListEntry, Pps, Slice, Sps};
use crate::VideoCodec;

/// A picture in the decoded picture buffer.
struct Frame {
    slot: usize,
    poc: i32,
    long_term: bool,
    reference: bool,
    output: bool,
    time: i64,
}

/// A reference picture in the buffer when a picture decodes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RefPic {
    pub slot: usize,
    pub poc: i32,
    pub long_term: bool,
}

/// One slice segment of a picture.
#[derive(Clone, Debug)]
pub(crate) struct SliceUnit {
    /// Where the NAL unit starts in [`Picture::data`], after its start code.
    pub at: usize,
    pub len: usize,
    /// The whole header, for accelerators with long slices.
    pub header: Option<Slice>,
    /// `RefPicList0` and `RefPicList1` as places in [`Picture::refs`].
    pub lists: [Vec<Option<usize>>; 2],
}

/// A picture ready for the GPU.
#[derive(Clone)]
pub(crate) struct Picture {
    pub sps: Sps,
    pub pps: Pps,
    /// The first slice segment's header.
    pub header: Slice,
    pub nal_type: u8,
    pub slot: usize,
    pub poc: i32,
    /// Every reference picture in the buffer, at most 15.
    pub refs: Vec<RefPic>,
    /// `RefPicSetStCurrBefore`, `RefPicSetStCurrAfter` and `RefPicSetLtCurr`
    /// as places in `refs`, `None` for pictures the stream lacks.
    pub before: Vec<Option<usize>>,
    pub after: Vec<Option<usize>>,
    pub long: Vec<Option<usize>>,
    /// Slice segment NAL units, each after a three-byte start code.
    pub data: Vec<u8>,
    pub slices: Vec<SliceUnit>,
    /// Every slice is I, as far as the headers were read.
    pub intra: bool,
}

impl Picture {
    pub fn nal(&self, slice: &SliceUnit) -> &[u8] {
        &self.data[slice.at..slice.at + slice.len]
    }

    fn push(&mut self, nal: &[u8], long: bool) {
        let header = if long {
            let previous = self.slices.last().and_then(|s| s.header.as_ref());
            match hevc::slice(nal, &self.sps, &self.pps, previous) {
                Some(header) => Some(header),
                // A segment the hardware can't be told about is left out.
                None => return,
            }
        } else {
            None
        };
        let lists = header.as_ref().map(|h| ref_lists(self, h)).unwrap_or_default();
        if let Some(h) = &header {
            self.intra &= h.kind == hevc::I;
        }
        self.data.extend_from_slice(&[0, 0, 1]);
        self.slices.push(SliceUnit { at: self.data.len(), len: nal.len(), header, lists });
        self.data.extend_from_slice(nal);
    }
}

/// A picture whose slices are being collected.
struct Pending {
    output: bool,
    time: i64,
    reorder: u32,
    picture: Picture,
}

pub(crate) struct State {
    sps: Vec<Option<Sps>>,
    pps: Vec<Option<Pps>>,
    dpb: Vec<Frame>,
    pending: Option<Pending>,
    prev_tid0_poc: i32,
    /// No picture decoded since the start, a reset or an end of sequence.
    fresh: bool,
    skip_rasl: bool,
    shown: Shown,
    spare: (Vec<u8>, Vec<SliceUnit>),
}

impl Default for State {
    fn default() -> Self {
        Self {
            sps: vec![None; 16],
            pps: vec![None; 64],
            dpb: Vec::new(),
            pending: None,
            prev_tid0_poc: 0,
            fresh: true,
            skip_rasl: false,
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
        self.skip_rasl = false;
    }

    pub fn nal<A: Accel>(&mut self, accel: &mut A, nal: &[u8], time: i64) -> Result<()> {
        match hevc::nal_type(nal) {
            hevc::SPS => {
                if let Some((id, sps)) = hevc::sps(nal)
                    && let Some(slot) = self.sps.get_mut(id as usize)
                {
                    *slot = Some(sps);
                }
            }
            hevc::PPS => {
                if let Some((id, pps)) = hevc::pps(nal)
                    && let Some(slot) = self.pps.get_mut(id as usize)
                {
                    *slot = Some(pps);
                }
            }
            hevc::EOS => {
                self.finish(accel)?;
                self.fresh = true;
            }
            kind if hevc::is_vcl(kind) => {
                let Some((first, _)) = hevc::slice_start(nal) else {
                    return Ok(());
                };
                if first {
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

    /// Ends the stream: every waiting picture is shown.
    pub fn flush<A: Accel>(&mut self, accel: &mut A) -> Result<()> {
        self.finish(accel)?;
        while self.bump(accel) {}
        self.dpb.clear();
        Ok(())
    }

    /// Sets up the picture `nal` starts, or leaves it out.
    fn start<A: Accel>(&mut self, accel: &mut A, nal: &[u8], time: i64) -> Result<()> {
        let kind = hevc::nal_type(nal);
        let Some((_, pps_id)) = hevc::slice_start(nal) else {
            return Ok(());
        };
        let Some(pps) = self.pps.get(pps_id as usize).and_then(Clone::clone) else {
            return Ok(());
        };
        let Some(sps) = self.sps.get(pps.sps as usize).and_then(Clone::clone) else {
            return Ok(());
        };
        let irap = hevc::is_irap(kind);
        if self.fresh && !irap {
            // Waits for a picture decoding can start from.
            return Ok(());
        }
        let no_rasl_output = irap && (self.fresh || kind < hevc::CRA);
        if irap {
            self.skip_rasl = no_rasl_output;
        }
        if hevc::is_rasl(kind) && self.skip_rasl {
            return Ok(());
        }
        let rext = sps.range_extension || pps.range_extension || sps.scc.any() || pps.scc.any();
        let bit_depth = match (sps.chroma_format, sps.bit_depth_luma, sps.bit_depth_chroma) {
            _ if A::HIGH => sps.bit_depth_luma.max(sps.bit_depth_chroma) as u8,
            (1, 8, 8) if !rext => 8,
            (1, 10, 10) if !rext => 10,
            _ => return Err(Error::Unsupported("GPU decoding takes 8-bit and 10-bit 4:2:0 HEVC only".into())),
        };
        let Some(header) = hevc::slice(nal, &sps, &pps, None) else {
            return Ok(());
        };
        let layout = Layout {
            codec: VideoCodec::Hevc,
            bit_depth,
            width: sps.width,
            height: sps.height,
            count: (sps.max_dec_pic_buffering as usize + 4).clamp(6, 24),
        };
        if no_rasl_output || !accel.fits(&layout) {
            // Shows what came before and starts over; after a CRA, or an IRAP
            // with no_output_of_prior_pics_flag, what waits is dropped (C.5.2.2).
            let drop = no_rasl_output && (kind == hevc::CRA || nal.get(2).is_some_and(|b| b & 0x40 != 0));
            while !drop && self.bump(accel) {}
            self.dpb.clear();
        }
        self.fresh = false;
        accel.prepare(layout)?;
        let [left, right, top, bottom] = sps.crop;
        let width = sps.width.saturating_sub(left + right).max(2) & !1;
        let height = sps.height.saturating_sub(top + bottom).max(2) & !1;
        self.shown = Shown { area: (left & !1, top & !1, width, height), signal: sps.signal, bit_depth, ..Shown::default() };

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

        let (before, after, long) = self.mark_references(poc, max_lsb, &header, hevc::is_idr(kind));
        self.dpb.retain(|p| p.reference || p.output);
        // TwoVersionsOfCurrDecPicFlag: the picture takes a second place while it decodes.
        let two_versions = pps.scc.curr_pic_ref
            && (sps.sao || !pps.deblocking_disabled || pps.deblocking_override);
        while self.dpb.iter().filter(|p| p.output).count() > sps.max_num_reorder as usize
            || self.dpb.len() + two_versions as usize >= sps.max_dec_pic_buffering as usize
        {
            if !self.bump(accel) {
                break;
            }
        }
        let slot = accel.free_slot(&|slot| self.dpb.iter().any(|p| p.slot == slot))?;

        let refs: Vec<RefPic> =
            self.dpb.iter().filter(|p| p.reference).take(15).map(|p| RefPic { slot: p.slot, poc: p.poc, long_term: p.long_term }).collect();
        let index_of = |poc: i32, long_term: bool| refs.iter().position(|p| p.poc == poc && p.long_term == long_term);
        let before = before.iter().map(|&poc| index_of(poc, false)).collect();
        let after = after.iter().map(|&poc| index_of(poc, false)).collect();
        let long = long.iter().map(|&poc| index_of(poc, true)).collect();

        let (mut data, mut slices) = std::mem::take(&mut self.spare);
        data.clear();
        slices.clear();
        let output = header.output;
        let reorder = sps.max_num_reorder;
        let picture = Picture { sps, pps, header, nal_type: kind, slot, poc, refs, before, after, long, data, slices, intra: true };
        self.pending = Some(Pending { output, time, reorder, picture });
        Ok(())
    }

    /// Marks references by the picture's sets (8.3.2); returns the order
    /// counts of `RefPicSetStCurrBefore`, `RefPicSetStCurrAfter` and
    /// `RefPicSetLtCurr`.
    fn mark_references(&mut self, poc: i32, max_lsb: i32, header: &Slice, idr: bool) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
        if idr {
            for p in &mut self.dpb {
                p.reference = false;
            }
            return Default::default();
        }
        let base = poc - (poc & (max_lsb - 1));
        let mut keep = vec![false; self.dpb.len()];
        let mut long_curr = Vec::new();
        for &(value, msb, used) in &header.long_term {
            let target = if msb { base + value as i32 } else { value as i32 };
            let found = self.dpb.iter().position(|p| {
                p.reference && if msb { p.poc == target } else { p.poc & (max_lsb - 1) == target }
            });
            if let Some(i) = found {
                keep[i] = true;
                self.dpb[i].long_term = true;
                if used {
                    long_curr.push(self.dpb[i].poc);
                }
            }
        }
        let mut short = |deltas: &[(i32, bool)]| {
            let mut used = Vec::new();
            for &(delta, current) in deltas {
                let target = poc + delta;
                if let Some(i) = self.dpb.iter().position(|p| p.reference && !p.long_term && p.poc == target) {
                    keep[i] = true;
                }
                if current {
                    used.push(target);
                }
            }
            used
        };
        let before = short(&header.short_term.before);
        let after = short(&header.short_term.after);
        for (p, keep) in self.dpb.iter_mut().zip(keep) {
            p.reference = keep;
        }
        (before, after, long_curr)
    }

    /// Sends the collected picture to the GPU.
    pub fn finish<A: Accel>(&mut self, accel: &mut A) -> Result<()> {
        let Some(pending) = self.pending.take() else {
            return Ok(());
        };
        let result = if pending.picture.slices.is_empty() { Ok(()) } else { accel.hevc(&pending.picture) };
        let Picture { data, slices, slot, poc, .. } = pending.picture;
        self.spare = (data, slices);
        result?;
        self.dpb.push(Frame { slot, poc, long_term: false, reference: true, output: pending.output, time: pending.time });
        while self.dpb.iter().filter(|p| p.output).count() > pending.reorder as usize {
            if !self.bump(accel) {
                break;
            }
        }
        Ok(())
    }

    /// Shows the waiting picture first in display order; false if none waits.
    fn bump<A: Accel>(&mut self, accel: &mut A) -> bool {
        let Some(i) = self.dpb.iter().enumerate().filter(|(_, p)| p.output).min_by_key(|(_, p)| p.poc).map(|(i, _)| i) else {
            return false;
        };
        let (slot, time) = (self.dpb[i].slot, self.dpb[i].time);
        self.dpb[i].output = false;
        if !self.dpb[i].reference {
            self.dpb.remove(i);
        }
        accel.output(slot, time, self.shown);
        true
    }
}

/// The list place of the picture being decoded, a reference of its own with
/// screen content coding.
pub(crate) const CURRENT: usize = usize::MAX;

/// `RefPicList0` and `RefPicList1` of a slice (8.3.4), as places in
/// `picture.refs` or [`CURRENT`].
pub(crate) fn ref_lists(picture: &Picture, header: &Slice) -> [Vec<Option<usize>>; 2] {
    let counts = [picture.before.len(), picture.after.len(), picture.long.len()];
    [0, 1].map(|x| {
        let list = header.ref_list(x, counts);
        list.into_iter()
            .map(|e| match e? {
                ListEntry::Before(i) => picture.before.get(i).copied().flatten(),
                ListEntry::After(i) => picture.after.get(i).copied().flatten(),
                ListEntry::Long(i) => picture.long.get(i).copied().flatten(),
                ListEntry::Current => Some(CURRENT),
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hwdec::tests::{units, Recorder};

    const C: &[u8] = include_bytes!("testdata/c.265");

    fn decode(stream: &[u8]) -> Recorder {
        let mut accel = Recorder::default();
        let mut state = State::default();
        let mut unit = -1;
        for nal in units(stream) {
            if hevc::nal_type(nal) == 35 {
                unit += 1;
            }
            state.nal(&mut accel, nal, unit).unwrap();
        }
        state.flush(&mut accel).unwrap();
        accel
    }

    #[test]
    fn lists_cycle_through_the_sets() {
        let accel = decode(C);
        let mut p = accel.hevc[1].clone();
        p.before = vec![Some(0), Some(1)];
        p.after = vec![Some(2)];
        p.long = vec![];
        let mut header = Slice { kind: hevc::B, num_ref_idx_minus1: [3, 1], ..Default::default() };
        let [l0, l1] = ref_lists(&p, &header);
        assert_eq!(l0, [Some(0), Some(1), Some(2), Some(0)]);
        assert_eq!(l1, [Some(2), Some(0)]);
        header.list_entries[1] = Some(vec![2, 2]);
        assert_eq!(ref_lists(&p, &header)[1], [Some(1), Some(1)]);
    }
}
