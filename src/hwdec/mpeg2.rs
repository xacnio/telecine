//! MPEG-1 and MPEG-2 video for hardware decoders: the headers, the two
//! reference frames, field pairs and the display order, as the CPU decoder
//! in `mpeg2` keeps them. Slices go to the GPU whole.

use super::{Accel, Layout, Shown};
use crate::bitstream::find_start;
use crate::error::{Error, Result};
use crate::mpeg2::{self, Header, Sequence, SliceHead, B, D, FRAME, I, P, TOP};
use crate::VideoCodec;

/// A slice of a picture, in [`Picture::data`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Slice {
    /// Where its start code is, and its bytes from there.
    pub offset: usize,
    pub size: usize,
    pub head: SliceHead,
    /// Macroblocks from its first up to where the next slice starts,
    /// skipped ones included.
    pub macroblocks: usize,
}

/// A picture ready for the GPU: a frame, or one field of it.
#[derive(Clone)]
pub(crate) struct Picture {
    pub sequence: Sequence,
    pub header: Header,
    /// Intra and non-intra matrices for luma, then for chroma, in natural
    /// order.
    pub quant: [[u8; 64]; 4],
    pub slot: usize,
    /// The frames forward and backward predictions read.
    pub forward: Option<usize>,
    pub backward: Option<usize>,
    /// The second field of a frame, whose first field is in `slot`.
    pub second_field: bool,
    /// Macroblocks across and down the frame.
    pub mb_width: usize,
    pub mb_height: usize,
    /// The picture's slices, each with its start code, in the order they came.
    pub data: Vec<u8>,
    pub slices: Vec<Slice>,
}

/// A frame being decoded, its first field done when it is two field
/// pictures.
struct Current {
    slot: usize,
    kind: u8,
    /// Parity of the first field of a field pair, `None` for frame pictures.
    first_field: Option<usize>,
    fields: [bool; 2],
    header: Header,
}

/// A slice's start code, and where it starts and ends in the data.
type Unit = (u8, usize, usize);

/// What takes each picture: its header, slices and the data they are in.
type PictureFn<'a> = dyn FnMut(&mut State, Header, &[Unit], &[u8]) -> Result<()> + 'a;

/// A decoded frame on its way out.
struct Out {
    slot: usize,
    time: Option<i64>,
    duration: i64,
    shown: Shown,
}

pub(crate) struct State {
    sequence: Option<Sequence>,
    /// A sequence header and extensions read but not in use yet.
    next_sequence: Option<Sequence>,
    quant: [[u8; 64]; 4],
    /// What the last extension belongs to: the sequence or the picture.
    in_picture: bool,
    closed_gop: bool,
    broken_link: bool,
    /// Reference frames since the last group of pictures header.
    anchors_in_gop: u32,
    /// The older and the newer reference frame.
    prev: Option<usize>,
    last: Option<usize>,
    current: Option<Current>,
    /// The newest reference frame, shown when the next one is decoded.
    held: Option<Out>,
    /// When the last frame out showed and for how long.
    last_out: Option<(i64, i64)>,
    /// A sequence of another size or format came since the last picture.
    changed: bool,
    spare: Vec<u8>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            sequence: None,
            next_sequence: None,
            quant: [mpeg2::DEFAULT_INTRA, [16; 64], mpeg2::DEFAULT_INTRA, [16; 64]],
            in_picture: false,
            closed_gop: false,
            broken_link: false,
            anchors_in_gop: 0,
            prev: None,
            last: None,
            current: None,
            held: None,
            last_out: None,
            changed: false,
            spare: Vec::new(),
        }
    }
}

/// Surfaces: two references, the frame being decoded and room for output.
const SURFACES: usize = 10;

impl State {
    pub fn reset(&mut self) {
        self.current = None;
        self.held = None;
        self.prev = None;
        self.last = None;
        self.last_out = None;
        self.anchors_in_gop = 0;
    }

    /// Takes the sequence header and extensions a container keeps apart.
    pub fn configure(&mut self, record: &[u8]) {
        self.units(record, None, &mut |_, _, _, _| Ok(())).ok();
    }

    /// Decodes the pictures in `data`: a coded frame, or any run of whole
    /// start code units. The first picture that starts in it takes `time`.
    pub fn decode<A: Accel>(&mut self, accel: &mut A, data: &[u8], time: i64) -> Result<()> {
        self.units(data, Some(time), &mut |state, header, slices, data| state.picture(accel, header, slices, data))
    }

    /// Ends the stream: every frame still held comes out.
    pub fn flush<A: Accel>(&mut self, accel: &mut A) -> Result<()> {
        self.end_frames(accel);
        Ok(())
    }

    /// Reads the units of `data`, handing each picture with its slices to `picture`.
    fn units(
        &mut self,
        data: &[u8],
        time: Option<i64>,
        picture: &mut PictureFn,
    ) -> Result<()> {
        let mut time = time;
        let mut pending: Option<(Header, Vec<Unit>)> = None;
        let mut at = find_start(data, 0);
        while let Some((start, body)) = at {
            let next = find_start(data, body + 1);
            let end = next.map_or(data.len(), |(n, _)| n);
            let Some(&code) = data.get(body) else { break };
            let unit = &data[body + 1..end.max(body + 1)];
            match code {
                0x01..=0xaf => {
                    if let Some((_, slices)) = &mut pending {
                        slices.push((code, start, end));
                    }
                }
                0x00 => {
                    if let Some((header, slices)) = pending.take() {
                        picture(self, header, &slices, data)?;
                    }
                    self.commit_sequence();
                    self.in_picture = true;
                    pending = Header::parse(unit).map(|mut h| {
                        h.time = time.take();
                        (h, Vec::new())
                    });
                }
                mpeg2::SEQUENCE => {
                    if let Some((header, slices)) = pending.take() {
                        picture(self, header, &slices, data)?;
                    }
                    self.in_picture = false;
                    self.next_sequence = Sequence::parse(unit, &mut self.quant);
                }
                mpeg2::EXTENSION => {
                    let header = pending.as_mut().map(|p| &mut p.0);
                    let (next, current) = (&mut self.next_sequence, self.sequence.as_ref());
                    mpeg2::extension(unit, self.in_picture, next, current, &mut self.quant, header);
                }
                mpeg2::GROUP => {
                    self.commit_sequence();
                    self.in_picture = false;
                    (self.closed_gop, self.broken_link) = mpeg2::group(unit);
                    self.anchors_in_gop = 0;
                }
                mpeg2::SEQUENCE_END => {
                    if let Some((header, slices)) = pending.take() {
                        picture(self, header, &slices, data)?;
                    }
                }
                _ => {}
            }
            at = next;
        }
        if let Some((header, slices)) = pending.take() {
            picture(self, header, &slices, data)?;
        }
        Ok(())
    }

    /// Puts a newly read sequence header in use; a new size or format ends
    /// the frames of the old one when the next picture comes.
    fn commit_sequence(&mut self) {
        let Some(next) = self.next_sequence.take() else { return };
        let layout = |s: &Sequence| (s.mb_size(), s.chroma_format, s.width, s.height);
        self.changed |= self.sequence.as_ref().is_some_and(|old| layout(old) != layout(&next));
        self.sequence = Some(next);
    }

    /// Finishes a lone first field and shows the reference frame held.
    fn end_frames<A: Accel>(&mut self, accel: &mut A) {
        if let Some(current) = self.current.take() {
            self.finish(accel, current);
        }
        if let Some(held) = self.held.take() {
            self.emit(accel, held);
        }
    }

    /// Decodes one picture from its slices in `data`.
    fn picture<A: Accel>(&mut self, accel: &mut A, header: Header, units: &[Unit], data: &[u8]) -> Result<()> {
        let Some(seq) = self.sequence.clone() else { return Ok(()) };
        if !seq.mpeg1 && !header.extended || !(TOP..=FRAME).contains(&header.structure) {
            return Ok(());
        }
        if seq.chroma_format != 1 {
            return Err(Error::Unsupported("GPU decoding takes only 4:2:0 MPEG-2".into()));
        }
        if header.kind == D {
            return Err(Error::Unsupported("GPU decoding has no MPEG-1 D-pictures".into()));
        }
        let (mb_width, mb_height) = seq.mb_size();
        let layout = Layout {
            codec: VideoCodec::Mpeg2,
            bit_depth: 8,
            width: mb_width as u32 * 16,
            height: mb_height as u32 * 16,
            count: SURFACES,
        };
        if std::mem::take(&mut self.changed) || !accel.fits(&layout) {
            // Frames of the sequence before go out first.
            self.end_frames(accel);
            self.prev = None;
            self.last = None;
        }
        accel.prepare(layout)?;

        let parity = (header.structure != FRAME).then(|| (header.structure - 1) as usize);
        // A second field pairs with a first field of the other parity.
        let second = match (&self.current, parity) {
            (Some(c), Some(p)) => c.first_field.is_some_and(|f| f != p) && !c.fields[p],
            _ => false,
        };
        if !second {
            if let Some(current) = self.current.take() {
                self.finish(accel, current);
            }
            let kind = header.kind;
            // B-pictures before the second reference frame of a group may predict from the group before.
            let leading = kind == B && self.anchors_in_gop <= 1;
            let missing = match kind {
                P => self.last.is_none(),
                B => self.last.is_none() || self.prev.is_none() && !(leading && self.closed_gop),
                _ => false,
            };
            if missing || leading && self.broken_link {
                return Ok(());
            }
            let (prev, last, held) = (self.prev, self.last, self.held.as_ref().map(|h| h.slot));
            let slot = accel.free_slot(&|slot| [prev, last, held].contains(&Some(slot)))?;
            self.current = Some(Current { slot, kind, first_field: parity, fields: [false; 2], header: header.clone() });
        }
        let current = self.current.as_ref().unwrap();
        let slot = current.slot;
        let (forward, backward) = match header.kind {
            // The second field of a reference frame also predicts from the first.
            P => (Some(self.last.unwrap_or(slot)), None),
            B => {
                let back = self.last.unwrap_or(slot);
                (Some(self.prev.unwrap_or(back)), Some(back))
            }
            _ => (None, None),
        };

        let mut picture_data = std::mem::take(&mut self.spare);
        picture_data.clear();
        let rows = if parity.is_some() { mb_height / 2 } else { mb_height };
        let total = mb_width * rows;
        let mut slices: Vec<(usize, Slice)> = Vec::with_capacity(units.len());
        for &(code, from, to) in units {
            let body = from + 4;
            let head = data.get(body..to).and_then(|d| mpeg2::slice_head(seq.mpeg1, seq.height > 2800, code, d));
            let Some(head) = head else {
                continue;
            };
            let address = head.row * mb_width + head.column;
            if head.row >= rows || address >= total {
                continue;
            }
            let offset = picture_data.len();
            picture_data.extend_from_slice(&data[from..to]);
            slices.push((address, Slice { offset, size: to - from, head, macroblocks: 0 }));
        }
        // Each slice runs up to where the next one starts; a second slice
        // at the same place is left out.
        let mut order: Vec<usize> = (0..slices.len()).collect();
        order.sort_by_key(|&i| slices[i].0);
        let mut keep = vec![false; slices.len()];
        for (k, &i) in order.iter().enumerate() {
            if k > 0 && slices[order[k - 1]].0 == slices[i].0 {
                continue;
            }
            let next = order[k + 1..].iter().map(|&j| slices[j].0).find(|&a| a > slices[i].0).unwrap_or(total);
            slices[i].1.macroblocks = next - slices[i].0;
            keep[i] = true;
        }
        let slices: Vec<Slice> = slices.into_iter().zip(keep).filter(|(_, k)| *k).map(|((_, s), _)| s).collect();

        let picture = Picture {
            sequence: seq,
            header: header.clone(),
            quant: self.quant,
            slot,
            forward,
            backward,
            second_field: second,
            mb_width,
            mb_height,
            data: picture_data,
            slices,
        };
        let result = if picture.slices.is_empty() { Ok(()) } else { accel.mpeg2(&picture) };
        self.spare = picture.data;
        if let Err(err) = result {
            self.current = None;
            return Err(err);
        }

        let current = self.current.as_mut().unwrap();
        if let Some(p) = parity {
            current.fields[p] = true;
        } else {
            current.fields = [true; 2];
        }
        current.header.repeat_first_field |= header.repeat_first_field && parity.is_none();
        if current.fields == [true; 2] {
            let current = self.current.take().unwrap();
            self.finish(accel, current);
        }
        Ok(())
    }

    /// Files a decoded frame: a reference frame waits for the next one, the
    /// rest come out now.
    fn finish<A: Accel>(&mut self, accel: &mut A, current: Current) {
        let Some(seq) = &self.sequence else { return };
        let h = &current.header;
        let interlaced = !seq.mpeg1 && !seq.progressive && !h.progressive_frame;
        let top_field_first = match current.first_field {
            Some(p) => p == 0,
            None => h.top_field_first || seq.progressive,
        };
        // How long it shows, in frames.
        let rff = h.repeat_first_field && current.first_field.is_none();
        let frames = match (seq.progressive, rff, h.top_field_first) {
            (_, false, _) => 1.,
            (true, true, false) => 2.,
            (true, true, true) => 3.,
            (false, true, _) => 1.5,
        };
        let (mb_width, mb_height) = seq.mb_size();
        let even = |v: u32, coded: usize| v.next_multiple_of(2).min(coded as u32 * 16);
        let shown = Shown {
            area: (0, 0, even(seq.width, mb_width), even(seq.height, mb_height)),
            signal: seq.signal(),
            bit_depth: 8,
            interlaced: interlaced || current.fields != [true; 2],
            top_field_first,
            fields: current.fields[0] as u8 | (current.fields[1] as u8) << 1,
        };
        let duration = (seq.frame_period() * frames).round() as i64;
        let out = Out { slot: current.slot, time: h.time, duration, shown };
        if current.kind == I || current.kind == P {
            self.anchors_in_gop += 1;
            self.prev = self.last.replace(current.slot);
            if let Some(held) = self.held.take() {
                self.emit(accel, held);
            }
            self.held = Some(out);
        } else {
            self.emit(accel, out);
        }
    }

    /// Puts a frame out, timed after the one before when it came without a time.
    fn emit<A: Accel>(&mut self, accel: &mut A, out: Out) {
        let time = out.time.unwrap_or_else(|| self.last_out.map_or(0, |(time, duration)| time + duration));
        self.last_out = Some((time, out.duration));
        accel.output(out.slot, time, out.shown);
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::Recorder;
    use super::*;

    /// The test clip's interlaced frames go to the GPU with their slices
    /// covering every macroblock and the references the CPU decoder uses,
    /// and come out in display order at its times; its 4:2:2 sequence is
    /// turned down.
    #[test]
    fn orders_frames_and_covers_pictures() {
        let clip = crate::mpeg2dec::tests::CLIP;
        let second = (4..clip.len() - 4).find(|&i| clip[i..i + 4] == [0, 0, 1, mpeg2::SEQUENCE]).unwrap();
        let mut accel = Recorder::default();
        let mut state = State::default();
        state.decode(&mut accel, &clip[..second], 0).unwrap();
        state.flush(&mut accel).unwrap();
        let times: Vec<i64> = accel.shown.iter().map(|s| s.1).collect();
        assert_eq!(times, (0..8).map(|i| i * 400_000).collect::<Vec<_>>());
        let woven = |s: &Shown| s.interlaced && s.top_field_first && s.fields == 3 && s.area == (0, 0, 64, 48);
        assert!(accel.shows.iter().all(woven));
        for p in &accel.mpeg2 {
            let rows = if p.header.structure == FRAME { p.mb_height } else { p.mb_height / 2 };
            assert_eq!(p.slices.iter().map(|s| s.macroblocks).sum::<usize>(), p.mb_width * rows);
            let refs = match p.header.kind {
                I => (false, false),
                P => (true, false),
                _ => (true, true),
            };
            assert_eq!((p.forward.is_some(), p.backward.is_some()), refs);
            assert!(p.second_field || p.forward != Some(p.slot) && p.backward != Some(p.slot));
        }
        assert!(matches!(state.decode(&mut accel, &clip[second..], 0), Err(Error::Unsupported(_))));
    }
}
