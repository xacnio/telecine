//! ProRes frames in, P010 pictures out: chroma averaged down to 4:2:0,
//! interlaced frames deinterlaced unless asked not to.

use std::collections::VecDeque;

use super::{Header, Planes};
use crate::deinterlace::deinterlace;
use crate::error::Result;
use crate::video_decode::{Backend, DecodedFrame};

/// A ProRes decoder: each frame stands alone, so pictures come out as they
/// go in.
pub(crate) struct ProResDecoder {
    planes: Planes,
    /// Slices decoded at once.
    pub(super) threads: usize,
    deinterlace: bool,
    /// The last interlaced frame as decoded, woven, to tell moving areas
    /// from still ones in the next.
    prev: Option<Vec<u16>>,
    ready: VecDeque<DecodedFrame>,
}

impl ProResDecoder {
    pub fn new() -> Self {
        Self {
            planes: Planes::default(),
            threads: crate::pool::width(),
            deinterlace: true,
            prev: None,
            ready: VecDeque::new(),
        }
    }

    /// Decodes a frame as MOV or Matroska holds it.
    pub fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let header = super::decode(data, &mut self.planes, self.threads)?;
        let (w, h) = (header.width as usize, header.height as usize);
        let (ew, eh) = (w.next_multiple_of(2), h.next_multiple_of(2));
        let woven = to_420(&self.planes, &header, ew, eh);
        let interlaced = header.interlace != 0;
        let top_field_first = header.interlace == 1;
        let samples = if interlaced && self.deinterlace {
            let prev = self.prev.take().filter(|p| p.len() == woven.len());
            let (luma, chroma) = woven.split_at(ew * eh);
            let (prev_luma, prev_chroma) = match &prev {
                Some(p) => (Some(&p[..ew * eh]), Some(&p[ew * eh..])),
                None => (None, None),
            };
            let mut out = vec![0; woven.len()];
            let (out_luma, out_chroma) = out.split_at_mut(ew * eh);
            deinterlace::<u16>(luma, prev_luma, ew, eh, 1, top_field_first, out_luma);
            deinterlace::<u16>(chroma, prev_chroma, ew, eh / 2, 2, top_field_first, out_chroma);
            self.prev = Some(woven);
            out
        } else {
            self.prev = None;
            woven
        };
        let data = p010(&samples);
        let shown = |n: usize| if n > 1 { n & !1 } else { n } as u32;
        let mut frame = DecodedFrame::from_planes(data, ew * 2, eh, shown(w), shown(h), 10, time);
        let s = header.signal;
        (frame.sample_aspect, frame.full_range, frame.matrix, frame.primaries, frame.transfer) =
            (s.sample_aspect, s.full_range, s.matrix, s.primaries, s.transfer);
        frame.interlaced = interlaced && !self.deinterlace;
        frame.top_field_first = top_field_first;
        self.ready.push_back(frame);
        Ok(())
    }

    /// Whether interlaced frames come out deinterlaced (the default), or
    /// as their two fields woven together.
    pub fn set_deinterlace(&mut self, on: bool) {
        self.deinterlace = on;
        self.prev = None;
    }

    pub fn reset(&mut self) {
        self.ready.clear();
        self.prev = None;
    }

    pub fn receive(&mut self) -> Option<DecodedFrame> {
        self.ready.pop_front()
    }
}

/// Rows a task takes in turn.
const BAND: usize = 32;

/// The frame's `width` x `height` top-left samples as 10-bit 4:2:0 with the
/// value in the top bits: luma rows, then rows of Cb and Cr interleaved. Chroma lines are averaged in
/// pairs, of the same field when the frame is interlaced, and 4:4:4
/// columns in pairs too.
fn to_420(p: &Planes, h: &Header, width: usize, height: usize) -> Vec<u16> {
    let mut out = vec![0; width * height * 3 / 2];
    let (luma, chroma) = out.split_at_mut(width * height);
    let tasks: Vec<Box<dyn FnOnce() + Send + '_>> = luma
        .chunks_mut(width * BAND)
        .enumerate()
        .map(|(i, rows)| Box::new(move || luma_rows(p, h, i * BAND, width, rows)) as Box<dyn FnOnce() + Send + '_>)
        .chain(chroma.chunks_mut(width * BAND).enumerate().map(|(i, rows)| {
            Box::new(move || chroma_rows(p, h, i * BAND, width, height, rows)) as Box<dyn FnOnce() + Send + '_>
        }))
        .collect();
    crate::pool::run_all(tasks);
    out
}

/// Luma rows from `first` on into `out`.
fn luma_rows(p: &Planes, h: &Header, first: usize, width: usize, out: &mut [u16]) {
    let stride = p.strides[0];
    for (r, out) in out.chunks_exact_mut(width).enumerate() {
        let row = &p.planes[0][(first + r) * stride..][..width];
        if h.full_chroma {
            // 12 bits to 10, kept to the video levels.
            out.iter_mut().zip(row).for_each(|(o, &v)| *o = ((v + 2) >> 2).min(1019) << 6);
        } else {
            out.iter_mut().zip(row).for_each(|(o, &v)| *o = v << 6);
        }
    }
}

/// 4:2:0 chroma rows from `first` on into `out`, of a frame `height` high.
fn chroma_rows(p: &Planes, h: &Header, first: usize, width: usize, height: usize, out: &mut [u16]) {
    let stride = p.strides[1];
    let [_, cb, cr] = &p.planes;
    let (cb, cr) = (cb.as_slice(), cr.as_slice());
    fn line(plane: &[u16], stride: usize, r: usize) -> &[u16] {
        &plane[r * stride..(r + 1) * stride]
    }
    for (r, out) in out.chunks_exact_mut(width).enumerate() {
        let r = first + r;
        let (a, b) = if h.interlace != 0 {
            let a = (r & 1) + (r >> 1) * 4;
            (a, if a + 2 < height { a + 2 } else { a })
        } else {
            (2 * r, 2 * r + 1)
        };
        let (ua, ub) = (line(cb, stride, a), line(cb, stride, b));
        let (va, vb) = (line(cr, stride, a), line(cr, stride, b));
        let pairs = out.as_chunks_mut::<2>().0.iter_mut().enumerate();
        if h.full_chroma {
            let sum = |t: &[u16], u: &[u16], i: usize| {
                u32::from(t[2 * i]) + u32::from(t[2 * i + 1]) + u32::from(u[2 * i]) + u32::from(u[2 * i + 1])
            };
            for (i, o) in pairs {
                *o = [sum(ua, ub, i), sum(va, vb, i)].map(|s| (((s + 8) >> 4).min(1019) as u16) << 6);
            }
        } else {
            for (i, o) in pairs {
                *o = [(ua[i] + ub[i] + 1) >> 1 << 6, (va[i] + vb[i] + 1) >> 1 << 6];
            }
        }
    }
}

/// Samples as P010 bytes, rounded to 10 bits: deinterlacing can leave the
/// low bits set.
fn p010(samples: &[u16]) -> Vec<u8> {
    let mut out = vec![0u8; samples.len() * 2];
    let band = 1 << 16;
    let tasks: Vec<Box<dyn FnOnce() + Send + '_>> = out
        .chunks_mut(band * 2)
        .zip(samples.chunks(band))
        .map(|(o, s)| {
            let pack = move || {
                let words = o.as_chunks_mut::<2>().0.iter_mut().zip(s);
                words.for_each(|(o, &v)| *o = (v.saturating_add(32) & 0xffc0).to_le_bytes())
            };
            Box::new(pack) as Box<dyn FnOnce() + Send + '_>
        })
        .collect();
    crate::pool::run_all(tasks);
    out
}

impl Backend for ProResDecoder {
    fn configure(&mut self, _record: &[u8]) -> Result<()> {
        Ok(())
    }

    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        ProResDecoder::decode(self, data, time)
    }

    fn flush(&mut self) -> Result<()> {
        Ok(())
    }

    fn reset(&mut self) {
        ProResDecoder::reset(self)
    }

    fn receive(&mut self) -> Option<DecodedFrame> {
        ProResDecoder::receive(self)
    }

    fn set_deinterlace(&mut self, on: bool) {
        ProResDecoder::set_deinterlace(self, on)
    }
}
