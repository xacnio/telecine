//! VP9 for hardware decoders: the eight reference slots and which frames
//! are shown. The GPU reads the compressed header and keeps the
//! probability contexts.

use super::{Accel, Layout, Shown};
use crate::bitstream::Signal;
use crate::error::{Error, Result};
use crate::vp9::{self, Header, Parser};
use crate::VideoCodec;

/// A decoded frame a reference slot points at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reference {
    pub slot: usize,
    pub width: u32,
    pub height: u32,
}

/// The frame decoded last, for whether its motion vectors carry over.
#[derive(Clone, Copy)]
struct Last {
    width: u32,
    height: u32,
    shown: bool,
    intra_only: bool,
}

/// A frame ready for the GPU.
#[derive(Clone)]
pub(crate) struct Picture {
    pub header: Header,
    pub slot: usize,
    /// The reference slots before this frame refreshes them.
    pub refs: [Option<Reference>; 8],
    /// The previous frame's motion vectors may be used
    /// (`UsePrevFrameMvs`).
    pub prev_mvs: bool,
    /// The whole frame: uncompressed header, compressed header and tiles.
    pub data: Vec<u8>,
}

#[derive(Default)]
pub(crate) struct State {
    parser: Parser,
    refs: [Option<Reference>; 8],
    last: Option<Last>,
    spare: Vec<u8>,
}

/// H.273 matrix numbers for VP9 colour spaces.
fn matrix(color_space: u8) -> u8 {
    match color_space {
        1 | 3 => 6,
        2 => 1,
        4 => 7,
        5 => 9,
        7 => 0,
        _ => 2,
    }
}

fn shown(width: u32, height: u32, header: &Header) -> Shown {
    let matrix = matrix(header.color_space);
    Shown {
        area: (0, 0, width.next_multiple_of(2), height.next_multiple_of(2)),
        signal: Signal { full_range: header.full_range, matrix, ..Signal::default() },
        bit_depth: header.bit_depth,
        ..Shown::default()
    }
}

impl State {
    pub fn reset(&mut self) {
        self.refs = [None; 8];
        self.last = None;
    }

    /// Decodes a packet: one frame, or the frames of a superframe.
    pub fn decode<A: Accel>(&mut self, accel: &mut A, data: &[u8], time: i64) -> Result<()> {
        for frame in vp9::frames(data) {
            self.frame(accel, frame, time)?;
        }
        Ok(())
    }

    fn frame<A: Accel>(&mut self, accel: &mut A, data: &[u8], time: i64) -> Result<()> {
        let Some(h) = self.parser.parse(data) else {
            return Ok(());
        };
        if let Some(index) = h.show_existing {
            if let Some(r) = self.refs[index as usize & 7] {
                accel.output(r.slot, time, shown(r.width, r.height, &h));
                if let Some(last) = &mut self.last {
                    last.shown = true;
                }
            }
            return Ok(());
        }
        if !matches!((h.profile, h.bit_depth), (0, 8) | (2, 10)) || h.subsampling != (true, true) {
            return Err(Error::Unsupported("GPU decoding takes only VP9 profiles 0 and 2 (4:2:0)".into()));
        }
        if !h.key && (h.intra_only || h.refs.iter().any(|&i| self.refs[i as usize].is_none())) {
            // Waits for a keyframe.
            return Ok(());
        }
        let layout = Layout { codec: VideoCodec::Vp9, bit_depth: h.bit_depth, width: h.width, height: h.height, count: 14 };
        if !accel.fits(&layout) {
            if !h.key {
                return Err(Error::Unsupported("VP9 frames that change size between keyframes".into()));
            }
            self.refs = [None; 8];
            self.last = None;
        }
        accel.prepare(layout)?;
        let refs = self.refs;
        let slot = accel.free_slot(&|slot| refs.iter().flatten().any(|r| r.slot == slot))?;
        let prev_mvs = !h.error_resilient
            && self.last.is_some_and(|l| l.width == h.width && l.height == h.height && l.shown && !l.intra_only);

        let mut frame = std::mem::take(&mut self.spare);
        frame.clear();
        frame.extend_from_slice(data);
        let picture = Picture { header: h, slot, refs, prev_mvs, data: frame };
        let result = accel.vp9(&picture);
        self.spare = picture.data;
        result?;

        for (i, r) in self.refs.iter_mut().enumerate() {
            if h.refresh >> i & 1 == 1 {
                *r = Some(Reference { slot, width: h.width, height: h.height });
            }
        }
        self.last = Some(Last { width: h.width, height: h.height, shown: h.show, intra_only: h.intra_only });
        if h.show {
            accel.output(slot, time, shown(h.width, h.height, &h));
        }
        Ok(())
    }
}
