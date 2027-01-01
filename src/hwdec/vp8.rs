//! VP8 for hardware decoders: the frame header with the probabilities
//! frames carry, and the last, golden and altref frames.

use super::{Accel, Layout, Shown};
use crate::bitstream::Signal;
use crate::error::{Error, Result};
use crate::webp::vp8::{read_header, Carried, FrameHeader};
use crate::VideoCodec;

/// A frame ready for the GPU.
#[derive(Clone)]
pub(crate) struct Picture {
    pub header: FrameHeader,
    /// The size the last key frame gave.
    pub width: u32,
    pub height: u32,
    pub slot: usize,
    /// The last, golden and altref frames before this one.
    pub refs: [Option<usize>; 3],
    /// The first partition's decoder where the macroblocks start: bits
    /// read, its range and the top byte of its window.
    pub macroblocks: (usize, u8, u8),
    /// The whole frame, from its frame tag on.
    pub data: Vec<u8>,
}

#[derive(Default)]
pub(crate) struct State {
    carried: Carried,
    refs: [Option<usize>; 3],
    /// The size the last key frame gave.
    size: (u32, u32),
    spare: Vec<u8>,
}

/// Surfaces: three references, the frame being decoded and room for output.
const SURFACES: usize = 8;

impl State {
    pub fn reset(&mut self) {
        self.refs = [None; 3];
    }

    /// Decodes one frame. Frames before the first key frame are dropped.
    pub fn decode<A: Accel>(&mut self, accel: &mut A, data: &[u8], time: i64) -> Result<()> {
        let Some(&tag) = data.first() else { return Ok(()) };
        let key = tag & 1 == 0;
        if !key && self.refs[0].is_none() {
            return Ok(());
        }
        let read = read_header(&mut self.carried, data);
        let (header, mut d, _, saved) = read.map_err(|why| Error::Unsupported(format!("VP8 frame doesn't decode: {why}")))?;
        if key {
            self.size = (header.width as u32, header.height as u32);
        }
        let (width, height) = self.size;
        let layout = Layout { codec: VideoCodec::Vp8, bit_depth: 8, width, height, count: SURFACES };
        if !accel.fits(&layout) {
            self.refs = [None; 3];
        }
        accel.prepare(layout)?;
        let refs = self.refs;
        let slot = accel.free_slot(&|slot| refs.contains(&Some(slot)))?;
        let mut frame = std::mem::take(&mut self.spare);
        frame.clear();
        frame.extend_from_slice(data);
        let picture = Picture { header, width, height, slot, refs, macroblocks: d.context(), data: frame };
        let result = accel.vp8(&picture);
        let Picture { header: h, data, .. } = picture;
        self.spare = data;
        if let Some(saved) = saved {
            self.carried.probs = saved;
        }
        result?;

        const LAST: usize = 0;
        const GOLDEN: usize = 1;
        const ALTREF: usize = 2;
        if h.key {
            self.refs = [Some(slot); 3];
        } else {
            let old = self.refs;
            match h.copy_alt {
                1 => self.refs[ALTREF] = old[LAST],
                2 => self.refs[ALTREF] = old[GOLDEN],
                _ => {}
            }
            match h.copy_golden {
                1 => self.refs[GOLDEN] = old[LAST],
                2 => self.refs[GOLDEN] = self.refs[ALTREF],
                _ => {}
            }
            for (i, refresh) in [h.refresh_last, h.refresh_golden, h.refresh_alt].into_iter().enumerate() {
                if refresh {
                    self.refs[i] = Some(slot);
                }
            }
        }
        if h.show {
            // BT.601, limited range, as the CPU decoder says.
            let signal = Signal { matrix: 6, primaries: 6, transfer: 6, ..Signal::default() };
            let area = (0, 0, width.next_multiple_of(2), height.next_multiple_of(2));
            accel.output(slot, time, Shown { area, signal, ..Shown::default() });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::Recorder;
    use super::*;

    /// The test clip's frames go to the GPU with the references the CPU
    /// decoder keeps, and all but its hidden frame show.
    #[test]
    fn keeps_the_references() {
        let packets = crate::webp::vp8::tests::ivf(crate::vp8dec::tests::CLIP);
        let mut accel = Recorder::default();
        let mut state = State::default();
        for (time, packet) in packets.iter().enumerate() {
            state.decode(&mut accel, packet, time as i64).unwrap();
        }
        assert_eq!(accel.vp8.len(), packets.len());
        assert_eq!(accel.shown.len(), packets.len() - 1);
        assert!(accel.shows.iter().all(|s| s.area == (0, 0, 72, 46) && s.signal.matrix == 6));
        let first = &accel.vp8[0];
        assert!(first.header.key && first.refs == [None; 3] && (first.width, first.height) == (71, 45));
        for p in &accel.vp8 {
            // The macroblocks start inside the first partition, past its header.
            let (bits, range, _) = p.macroblocks;
            assert!(bits > 8 && bits <= p.header.first_size * 8 && range >= 128, "{bits} {range}");
            // A frame never decodes into a picture it predicts from.
            assert!(!p.refs.contains(&Some(p.slot)));
            assert!(p.header.key || p.refs.iter().all(Option::is_some));
        }
        // Frames before a key frame wait, after a reset too.
        state.reset();
        let before = accel.vp8.len();
        state.decode(&mut accel, packets[1], 0).unwrap();
        assert_eq!(accel.vp8.len(), before);
    }
}
