//! The side of the H.264 and HEVC CPU decoders that reads the stream:
//! configuration records, length prefixes or start codes, the colours the
//! parameter sets give, the wait for a keyframe and, for libraries that
//! give pictures in decoding order, display order.

use std::collections::VecDeque;

use super::{Backend, DecodedFrame};
use crate::bitstream::{nal_units, Signal};
use crate::error::{Error, Result};
use crate::{h264, hevc, VideoCodec};

/// A library that decodes access units given as NAL units.
pub(super) trait NalDecoder: Send {
    /// Whether pictures come out in decoding order, for [`Units`] to put
    /// in display order by their times.
    const DECODING_ORDER: bool;
    /// Decodes one access unit; `time` comes back with its picture.
    fn decode(&mut self, nals: &[&[u8]], time: i64) -> Result<()>;
    /// Ends the stream: every picture held comes out.
    fn flush(&mut self) -> Result<()>;
    /// Forgets every picture.
    fn reset(&mut self);
    /// The next picture in display order.
    fn receive(&mut self) -> Option<DecodedFrame>;
}

/// The length prefix size and the parameter sets of an `avcC` or `hvcC`.
pub(super) fn parameter_sets(codec: VideoCodec, record: &[u8]) -> Result<(usize, Vec<&[u8]>)> {
    let bad = || Error::Unsupported("bad decoder configuration record".into());
    let mut units = Vec::new();
    let length_size;
    match codec {
        VideoCodec::H264 => {
            let header = record.get(..6).ok_or_else(bad)?;
            length_size = (header[4] & 3) as usize + 1;
            let mut at = 5;
            for round in 0..2 {
                let count = *record.get(at).ok_or_else(bad)? as usize & if round == 0 { 0x1f } else { 0xff };
                at += 1;
                for _ in 0..count {
                    let size = u16::from_be_bytes(record.get(at..at + 2).ok_or_else(bad)?.try_into().unwrap()) as usize;
                    units.push(record.get(at + 2..at + 2 + size).ok_or_else(bad)?);
                    at += 2 + size;
                }
            }
        }
        _ => {
            length_size = (*record.get(21).ok_or_else(bad)? & 3) as usize + 1;
            let arrays = *record.get(22).ok_or_else(bad)? as usize;
            let mut at = 23;
            for _ in 0..arrays {
                let count = u16::from_be_bytes(record.get(at + 1..at + 3).ok_or_else(bad)?.try_into().unwrap()) as usize;
                at += 3;
                for _ in 0..count {
                    let size = u16::from_be_bytes(record.get(at..at + 2).ok_or_else(bad)?.try_into().unwrap()) as usize;
                    units.push(record.get(at + 2..at + 2 + size).ok_or_else(bad)?);
                    at += 2 + size;
                }
            }
        }
    }
    if length_size == 3 {
        return Err(bad());
    }
    Ok((length_size, units))
}

/// Feeds a [`NalDecoder`] access units as [`VideoDecoder`](super::VideoDecoder)
/// takes them.
pub(super) struct Units<D> {
    codec: VideoCodec,
    decoder: D,
    /// Bytes of the length before each NAL unit, 0 for start codes.
    length_size: usize,
    /// Parameter sets to go before the next unit decoded.
    sets: Vec<Vec<u8>>,
    /// Every parameter set seen, for starting again after a reset.
    known: Vec<Vec<u8>>,
    /// Waiting for a keyframe, after the start or a reset.
    waiting: bool,
    /// The time of the keyframe decoding started at: pictures shown before
    /// it reference what was never decoded.
    start: Option<i64>,
    signal: Signal,
    /// Pictures that may still have earlier ones coming, and how many may wait.
    pending: Vec<DecodedFrame>,
    reorder: usize,
    ready: VecDeque<DecodedFrame>,
}

impl<D: NalDecoder> Units<D> {
    pub fn new(codec: VideoCodec, decoder: D) -> Self {
        Self {
            codec,
            decoder,
            length_size: 0,
            sets: Vec::new(),
            known: Vec::new(),
            waiting: true,
            start: None,
            signal: Signal::default(),
            pending: Vec::new(),
            reorder: 0,
            ready: VecDeque::new(),
        }
    }

    fn is_set(&self, nal: &[u8]) -> bool {
        match self.codec {
            VideoCodec::H264 => matches!(h264::nal_type(nal), h264::SPS | h264::PPS),
            _ => (32..=34).contains(&hevc::nal_type(nal)),
        }
    }

    /// Whether decoding can start at this unit: an IDR or I slice, an IRAP picture.
    fn is_key(&self, nal: &[u8]) -> bool {
        match self.codec {
            VideoCodec::H264 => match h264::nal_type(nal) {
                h264::IDR => true,
                h264::SLICE => h264::slice_start(nal).is_some_and(|(first, kind, _)| first == 0 && matches!(kind, h264::I | h264::SI)),
                _ => false,
            },
            _ => hevc::is_irap(hevc::nal_type(nal)),
        }
    }

    /// Keeps a parameter set, and takes the colours and reordering depth
    /// a sequence parameter set gives.
    fn note(&mut self, nal: &[u8]) {
        if self.is_set(nal) && !self.known.iter().any(|known| known == nal) {
            if self.known.len() >= 32 {
                self.known.remove(0);
            }
            self.known.push(nal.to_vec());
        }
        match self.codec {
            VideoCodec::H264 if h264::nal_type(nal) == h264::SPS => {
                if let Some((_, sps)) = h264::sps(nal) {
                    self.reorder = sps.reorder() as usize;
                    self.signal = Signal {
                        sample_aspect: sps.sample_aspect,
                        full_range: sps.full_range,
                        primaries: sps.primaries,
                        transfer: sps.transfer,
                        matrix: sps.matrix,
                    };
                }
            }
            VideoCodec::Hevc if hevc::nal_type(nal) == hevc::SPS => {
                if let Some((_, sps)) = hevc::sps(nal) {
                    self.reorder = sps.max_num_reorder as usize;
                    self.signal = sps.signal;
                }
            }
            _ => {}
        }
    }

    /// Moves what the library gave into display order: a picture is ready
    /// once more than the reordering depth wait behind it, or with `all`.
    fn order(&mut self, all: bool) {
        while let Some(frame) = self.decoder.receive() {
            if self.start.is_some_and(|start| frame.time < start) {
                continue;
            }
            if D::DECODING_ORDER {
                self.pending.push(frame);
            } else {
                self.ready.push_back(frame);
            }
        }
        while !self.pending.is_empty() && (all || self.pending.len() > self.reorder) {
            let first = (0..self.pending.len()).min_by_key(|&i| self.pending[i].time).unwrap_or(0);
            self.ready.push_back(self.pending.remove(first));
        }
    }

    fn split<'a>(&self, data: &'a [u8]) -> Vec<&'a [u8]> {
        if self.length_size == 0 {
            return nal_units(data).collect();
        }
        let mut nals = Vec::new();
        let mut rest = data;
        while rest.len() > self.length_size {
            let size = rest[..self.length_size].iter().fold(0usize, |n, &b| (n << 8) | b as usize);
            let Some(nal) = rest.get(self.length_size..self.length_size + size) else {
                break;
            };
            if !nal.is_empty() {
                nals.push(nal);
            }
            rest = &rest[self.length_size + size..];
        }
        nals
    }
}

impl<D: NalDecoder> Backend for Units<D> {
    fn configure(&mut self, record: &[u8]) -> Result<()> {
        let (length_size, sets) = parameter_sets(self.codec, record)?;
        for set in &sets {
            self.note(set);
        }
        self.sets.extend(sets.iter().map(|s| s.to_vec()));
        self.length_size = length_size;
        Ok(())
    }

    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        let mut nals = self.split(data);
        // A parameter set sent again unchanged, as streams do before each
        // keyframe, would make libde265 drop the pictures that lead it.
        let repeated: Vec<bool> = nals.iter().map(|nal| self.is_set(nal) && self.known.iter().any(|known| known == nal)).collect();
        for nal in &nals {
            self.note(nal);
        }
        if !self.waiting {
            let mut repeated = repeated.into_iter();
            nals.retain(|_| !repeated.next().unwrap_or(false));
        }
        if self.waiting {
            if !nals.iter().any(|nal| self.is_key(nal)) {
                // Parameter sets still count once a keyframe comes.
                let sets: Vec<Vec<u8>> = nals.iter().filter(|nal| self.is_set(nal)).map(|nal| nal.to_vec()).collect();
                self.sets.extend(sets);
                let excess = self.sets.len().saturating_sub(64);
                self.sets.drain(..excess);
                return Ok(());
            }
            self.waiting = false;
            self.start = Some(time);
        }
        let sets = std::mem::take(&mut self.sets);
        let all: Vec<&[u8]> = sets.iter().map(Vec::as_slice).chain(nals).collect();
        let result = self.decoder.decode(&all, time);
        self.order(false);
        result
    }

    fn flush(&mut self) -> Result<()> {
        let result = self.decoder.flush();
        self.order(true);
        result
    }

    fn reset(&mut self) {
        self.decoder.reset();
        self.waiting = true;
        self.start = None;
        self.pending.clear();
        self.ready.clear();
        // A new decoder may need what only the record had.
        self.sets = self.known.clone();
    }

    fn receive(&mut self) -> Option<DecodedFrame> {
        let mut frame = self.ready.pop_front()?;
        let s = self.signal;
        (frame.sample_aspect, frame.full_range, frame.primaries, frame.transfer, frame.matrix) =
            (s.sample_aspect, s.full_range, s.primaries, s.transfer, s.matrix);
        Some(frame)
    }
}
