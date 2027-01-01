//! Cuts an MPEG-1 or MPEG-2 video elementary stream, given in pieces of any
//! size, into coded frames with their times: for the containers that carry
//! it as a byte stream, and for samples that may split pictures.
//!
//! A frame runs from the headers before its picture to the start of the
//! next frame; the two field pictures of a frame stay together. A time
//! given with a piece belongs to the first picture that starts in it, as
//! ISO/IEC 13818-1 says. Frames without one are timed from the frames
//! shown before them, so a reference frame and the B-frames after it
//! (which show before it) wait for the next reference frame.

use std::collections::VecDeque;

use super::bits::Bits;
use super::slice::{B, FRAME, I};
use super::{Sequence, EXTENSION, GROUP, SEQUENCE, SEQUENCE_END};
use crate::bitstream::find_start;

/// A coded frame, in decoding order.
#[derive(Debug)]
pub(crate) struct CodedFrame {
    pub data: Vec<u8>,
    /// 100 ns units, like every time here.
    pub pts: i64,
    pub dts: i64,
    pub duration: i64,
    /// An I-frame: decoding can start at it.
    pub key: bool,
}

/// A frame cut but not timed yet.
struct Pending {
    data: Vec<u8>,
    kind: u8,
    pts: Option<i64>,
    dts: Option<i64>,
    duration: i64,
}

pub(crate) struct Packetizer {
    buf: Vec<u8>,
    /// Stream offset of `buf[0]`.
    base: u64,
    /// Where the search for the next start code goes on.
    scan: u64,
    /// The last start code found, whose unit may not be whole yet.
    unit: Option<u64>,
    /// Times given with pieces: where each piece started, and its times.
    times: VecDeque<(u64, i64, Option<i64>)>,
    /// Where the frame being cut starts, once a header began it.
    frame: Option<u64>,
    /// The frame being cut: its first picture's kind and times, and
    /// whether a slice came after its last picture.
    kind: u8,
    pts: Option<i64>,
    dts: Option<i64>,
    sliced: bool,
    /// The last picture was a first field: the next one pairs with it.
    first_field: bool,
    /// The picture being cut is a second field.
    second_field: bool,
    repeat: bool,
    top_first: bool,
    sequence: Option<Sequence>,
    /// Frames cut, waiting for their times.
    group: Vec<Pending>,
    /// When the next frame shows, when it wasn't given.
    clock: Option<i64>,
    /// The last reference frame's presentation time.
    anchor: Option<i64>,
    ready: VecDeque<CodedFrame>,
}

impl Packetizer {
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            base: 0,
            scan: 0,
            unit: None,
            times: VecDeque::new(),
            frame: None,
            kind: 0,
            pts: None,
            dts: None,
            sliced: false,
            first_field: false,
            second_field: false,
            repeat: false,
            top_first: false,
            sequence: None,
            group: Vec::new(),
            clock: None,
            anchor: None,
            ready: VecDeque::new(),
        }
    }

    /// The last sequence header and its extension: size, rate and format.
    pub fn sequence(&self) -> Option<&Sequence> {
        self.sequence.as_ref()
    }

    /// Adds the next piece of the stream; `pts` and `dts` go with the first
    /// picture that starts in it.
    pub fn push(&mut self, data: &[u8], pts: Option<i64>, dts: Option<i64>) {
        let at = self.base + self.buf.len() as u64;
        if let Some(pts) = pts {
            self.times.push_back((at, pts, dts));
        }
        self.buf.extend_from_slice(data);
        self.cut(false);
    }

    /// Ends the stream: the last frame and every one waiting come out.
    pub fn finish(&mut self) {
        self.cut(true);
        if let Some(start) = self.frame.take() {
            self.end_frame(start, self.base + self.buf.len() as u64);
        }
        self.flush_group();
        self.base += self.buf.len() as u64;
        self.buf.clear();
        self.scan = self.base;
        self.times.clear();
    }

    /// Forgets everything, for a seek: the next piece starts a new stream.
    pub fn reset(&mut self) {
        let sequence = self.sequence.take();
        *self = Self::new();
        self.sequence = sequence;
    }

    pub fn next(&mut self) -> Option<CodedFrame> {
        self.ready.pop_front()
    }

    /// Finds the start codes in what came so far, and handles each unit
    /// that is whole: all of them at the end.
    fn cut(&mut self, end: bool) {
        loop {
            let from = (self.scan - self.base) as usize;
            let found = find_start(&self.buf, from).filter(|&(_, body)| body < self.buf.len());
            let Some((start, _)) = found else {
                if end && let Some(unit) = self.unit.take() {
                    let stop = self.base + self.buf.len() as u64;
                    self.unit_done(unit, stop);
                }
                // A start code may straddle the pieces.
                self.scan = (self.base + self.buf.len() as u64).saturating_sub(3).max(self.scan);
                break;
            };
            let start = self.base + start as u64;
            if let Some(unit) = self.unit.replace(start) {
                self.unit_done(unit, start);
            }
            self.scan = start + 3;
        }
        // Drop what no frame holds any more.
        let keep = self.frame.or(self.unit).unwrap_or(self.scan).min(self.scan);
        let drop = (keep - self.base) as usize;
        if drop > 0 {
            self.buf.drain(..drop);
            self.base = keep;
        }
    }

    /// Handles the whole unit from `start` to `stop`.
    fn unit_done(&mut self, start: u64, stop: u64) {
        let (at, to) = ((start - self.base) as usize, (stop - self.base) as usize);
        let Some(&code) = self.buf[at..to].get(3) else { return };
        // What the headers need; slices stay where they are.
        let body = if matches!(code, 0x00 | SEQUENCE | EXTENSION) { self.buf[at + 4..to].to_vec() } else { Vec::new() };
        let body = &body[..];
        let header = matches!(code, 0x00 | SEQUENCE | GROUP);
        // A header after the slices of the frame's last picture starts the
        // next frame, but for the second field of a pair.
        let pairs = code == 0x00 && self.first_field;
        if header && self.sliced && !pairs && let Some(frame) = self.frame.take() {
            self.end_frame(frame, start);
        }
        if header && self.frame.is_none() {
            self.frame = Some(start);
            self.kind = 0;
            self.pts = None;
            self.dts = None;
            self.sliced = false;
            self.repeat = false;
        }
        match code {
            0x00 if self.frame.is_some() => {
                let mut b = Bits::new(body);
                b.skip(10);
                let kind = b.read(3) as u8;
                let times = self.time_at(start);
                self.second_field = pairs;
                self.first_field = false;
                if self.kind == 0 {
                    self.kind = kind;
                    (self.pts, self.dts) = times.map_or((None, None), |(p, d)| (Some(p), d));
                }
                self.sliced = false;
            }
            SEQUENCE => {
                let mut quant = [[0; 64]; 4];
                if let Some(s) = Sequence::parse(body, &mut quant) {
                    self.sequence = Some(s);
                }
            }
            EXTENSION => {
                let mut b = Bits::new(body);
                match b.read(4) {
                    1 => {
                        if let Some(s) = &mut self.sequence {
                            s.extend(&mut b);
                        }
                    }
                    8 => {
                        b.skip(16 + 2);
                        let structure = b.read(2) as u8;
                        self.top_first = b.bit();
                        b.skip(5);
                        self.repeat |= b.bit();
                        self.first_field = structure != FRAME && !self.second_field;
                    }
                    _ => {}
                }
            }
            0x01..=0xaf => self.sliced |= self.frame.is_some() && self.kind != 0,
            SEQUENCE_END if self.sliced => {
                if let Some(frame) = self.frame.take() {
                    self.end_frame(frame, stop);
                }
            }
            _ => {}
        }
    }

    /// The times given for the piece the picture at `at` starts in, when
    /// none went to a picture before.
    fn time_at(&mut self, at: u64) -> Option<(i64, Option<i64>)> {
        let mut found = None;
        while self.times.front().is_some_and(|t| t.0 <= at) {
            found = self.times.pop_front();
        }
        found.map(|(_, pts, dts)| (pts, dts))
    }

    /// Files the frame from `start` to `stop`.
    fn end_frame(&mut self, start: u64, stop: u64) {
        let (from, to) = ((start - self.base) as usize, (stop - self.base) as usize);
        if self.kind == 0 || to <= from {
            return;
        }
        let period = self.sequence.as_ref().map_or(400_000., |s| s.frame_period());
        let progressive = self.sequence.as_ref().is_none_or(|s| s.progressive);
        let frames = match (self.repeat, progressive, self.top_first) {
            (false, _, _) => 1.,
            (true, false, _) => 1.5,
            (true, true, false) => 2.,
            (true, true, true) => 3.,
        };
        let pending = Pending {
            data: self.buf[from..to].to_vec(),
            kind: self.kind,
            pts: self.pts,
            dts: self.dts,
            duration: (period * frames).round() as i64,
        };
        if pending.kind != B {
            self.flush_group();
        }
        self.group.push(pending);
        self.first_field = false;
    }

    /// Times the reference frame waiting and the B-frames after it, which
    /// show before it.
    fn flush_group(&mut self) {
        if self.group.is_empty() {
            return;
        }
        let mut group = std::mem::take(&mut self.group);
        let anchor = group[0].kind != B;
        let shown = if anchor { 1 } else { 0 };
        // The B-frames show first, in the order they come; times missing
        // follow from the first one given, or else the frames before.
        let (reference, later) = group.split_at_mut(shown);
        let mut order: Vec<&mut Pending> = later.iter_mut().chain(reference).collect();
        match order.iter().position(|p| p.pts.is_some()) {
            Some(known) => {
                for i in (0..known).rev() {
                    order[i].pts = Some(order[i + 1].pts.unwrap() - order[i].duration);
                }
            }
            None => order[0].pts = Some(self.clock.unwrap_or(0)),
        }
        for i in 1..order.len() {
            if order[i].pts.is_none() {
                order[i].pts = Some(order[i - 1].pts.unwrap() + order[i - 1].duration);
            }
        }
        let last = &order[order.len() - 1];
        self.clock = last.pts.map(|t| t + last.duration);
        let first = group.len().min(shown);
        let b_start = group.get(first).and_then(|p| p.pts);
        for (i, p) in group.into_iter().enumerate() {
            let pts = p.pts.unwrap_or(0);
            // A reference frame decodes before the B-frames after it and
            // after the reference frame before shows.
            let dts = p.dts.unwrap_or(if i == 0 && anchor {
                self.anchor.unwrap_or(b_start.unwrap_or(pts) - p.duration)
            } else {
                pts
            });
            if i == 0 && anchor {
                self.anchor = Some(pts);
            }
            self.ready.push_back(CodedFrame { data: p.data, pts, dts, duration: p.duration, key: p.kind == I });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame of `kind` and `temporal_reference` with one slice, and a
    /// sequence header and group before an I-frame.
    fn frame(kind: u8, reference: u16) -> Vec<u8> {
        let mut out = Vec::new();
        if kind == I {
            // 64x48, 4:3, 25 frames a second.
            out.extend_from_slice(&[0, 0, 1, SEQUENCE, 0x04, 0x00, 0x30, 0x23, 0xff, 0xff, 0xe0, 0x00]);
            out.extend_from_slice(&[0, 0, 1, GROUP, 0, 8, 0, 0]);
        }
        let header = (reference as u32) << 22 | (kind as u32) << 19;
        out.extend_from_slice(&[0, 0, 1, 0]);
        out.extend_from_slice(&header.to_be_bytes());
        out.extend_from_slice(&[0, 0, 1, 1, 0x12, 0x34]);
        out
    }

    fn cut(pieces: &[(&[u8], Option<i64>)]) -> Vec<CodedFrame> {
        let mut p = Packetizer::new();
        let mut out = Vec::new();
        for &(data, pts) in pieces {
            p.push(data, pts, None);
            out.extend(std::iter::from_fn(|| p.next()));
        }
        p.finish();
        out.extend(std::iter::from_fn(|| p.next()));
        out
    }

    #[test]
    fn cuts_frames_from_pieces_of_any_size() {
        let stream: Vec<Vec<u8>> =
            [(I, 2), (B, 0), (B, 1), (super::super::P, 5), (B, 3), (B, 4)].iter().map(|&(k, r)| frame(k, r)).collect();
        let whole = stream.concat();
        for size in [1, 2, 3, 5, 7, 1000] {
            let pieces: Vec<(&[u8], Option<i64>)> = whole.chunks(size).map(|c| (c, None)).collect();
            let frames = cut(&pieces);
            assert_eq!(frames.iter().map(|f| f.data.clone()).collect::<Vec<_>>(), stream, "pieces of {size}");
            let pts: Vec<i64> = frames.iter().map(|f| f.pts / 400_000).collect();
            assert_eq!(pts, [2, 0, 1, 5, 3, 4]);
            assert!(frames.iter().all(|f| f.dts <= f.pts));
            assert!(frames.windows(2).all(|w| w[0].dts < w[1].dts));
            assert_eq!(frames.iter().map(|f| f.key).collect::<Vec<_>>(), [true, false, false, false, false, false]);
        }
    }

    #[test]
    fn times_go_to_the_first_picture_starting_in_a_piece() {
        let (a, b, c) = (frame(I, 0), frame(super::super::P, 1), frame(super::super::P, 2));
        // The second piece holds the end of the first frame and the start of the second.
        let (a1, a2) = a.split_at(a.len() - 2);
        let second: Vec<u8> = [a2, &b[..]].concat();
        let frames = cut(&[(a1, Some(1000)), (&second, Some(2000)), (&c, None)]);
        assert_eq!(frames.len(), 3);
        assert_eq!(frames[0].pts, 1000);
        assert_eq!(frames[1].pts, 2000);
        assert_eq!(frames[2].pts, 2000 + 400_000);
    }
}
