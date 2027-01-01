//! Motion JPEG: a JPEG picture a frame, or two, one a field each, as AVI,
//! MOV and Matroska hold them, decoded by the crate's JPEG decoder. Frames
//! that leave out their Huffman tables use those of T.81 annex K. QuickTime's
//! format B, whose fields have a header in place of markers, is made into
//! plain JPEG first. Pictures come out as NV12: 4:2:2 and 4:4:4 chroma
//! averaged down to 4:2:0, fields woven, then deinterlaced unless asked not to.

#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::collections::VecDeque;

use crate::deinterlace::deinterlace;
use crate::error::{Error, Result};
use crate::jpeg::{Colours, Components};
use crate::video_decode::{Backend, DecodedFrame};

/// The decoder configuration of a track whose two-field frames store the
/// top field first, as the container says it.
pub(crate) const TOP_FIRST: &[u8] = &[1];
/// Of a track whose two-field frames store the bottom field first, which is
/// also taken when the container doesn't say.
pub(crate) const BOTTOM_FIRST: &[u8] = &[2];

/// The decoder configuration for a field order given as QuickTime's `fiel`
/// detail or Matroska's `FieldOrder`: 1 and 9 store the top field first,
/// 6 and 14 the bottom one (the first of each in time, too).
pub(crate) fn field_order(detail: u64) -> Vec<u8> {
    match detail {
        1 | 9 => TOP_FIRST.to_vec(),
        6 | 14 => BOTTOM_FIRST.to_vec(),
        _ => Vec::new(),
    }
}

/// Whether an AVI or VFW four-character code names Motion JPEG.
pub(crate) fn is_avi_code(code: &[u8]) -> bool {
    const CODES: [&[u8; 4]; 10] =
        [b"MJPG", b"AVRN", b"AVDJ", b"DMB1", b"JPGL", b"IJPG", b"SLMJ", b"MJPA", b"MJPB", b"JPEG"];
    CODES.iter().any(|c| c.eq_ignore_ascii_case(code))
}

/// Whether a MOV or MP4 sample entry's code names Motion JPEG: plain JPEG
/// pictures, QuickTime's formats A and B, or Avid's and Matrox's.
pub(crate) fn is_mov_code(code: &[u8]) -> bool {
    matches!(code, b"jpeg" | b"mjpa" | b"mjpb" | b"AVDJ" | b"AVRn" | b"dmb1")
}

/// A Motion JPEG decoder: each frame stands alone, so pictures come out as
/// they go in.
pub(crate) struct MjpegDecoder {
    deinterlace: bool,
    /// Two-field frames store the top field first.
    top_first: bool,
    /// The last two-field frame as woven, to tell moving areas from still
    /// ones in the next.
    prev: Option<Vec<u8>>,
    ready: VecDeque<DecodedFrame>,
}

impl MjpegDecoder {
    pub fn new() -> Self {
        Self { deinterlace: true, top_first: false, prev: None, ready: VecDeque::new() }
    }

    /// Takes the field order from the track's configuration.
    pub fn configure(&mut self, record: &[u8]) {
        self.top_first = record == TOP_FIRST;
    }

    /// Decodes a frame as a container holds it.
    pub fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let (first, second) = pictures(data)?;
        let (w, h) = (first.width, first.height);
        let ew = w.next_multiple_of(2);
        let one = to_420(&first)?;
        // A second picture of the same size is the other field.
        let second = second.filter(|s| (s.width, s.height) == (w, h)).map(|s| to_420(&s)).transpose()?;
        let interlaced = second.is_some();
        let (data, eh) = if let Some(second) = &second {
            let woven = weave(&one, second, ew, h, self.top_first);
            let eh = 2 * h;
            if self.deinterlace {
                let prev = self.prev.take().filter(|p| p.len() == woven.len());
                let mut out = vec![0; woven.len()];
                let (luma, chroma) = woven.split_at(ew * eh);
                let (prev_luma, prev_chroma) = match &prev {
                    Some(p) => (Some(&p[..ew * eh]), Some(&p[ew * eh..])),
                    None => (None, None),
                };
                let (out_luma, out_chroma) = out.split_at_mut(ew * eh);
                deinterlace::<u8>(luma, prev_luma, ew, eh, 1, self.top_first, out_luma);
                deinterlace::<u8>(chroma, prev_chroma, ew, eh / 2, 2, self.top_first, out_chroma);
                self.prev = Some(woven);
                (out, eh)
            } else {
                (woven, eh)
            }
        } else {
            self.prev = None;
            let eh = h.next_multiple_of(2);
            let mut data = one.luma;
            if eh > h {
                data.extend_from_within((h - 1) * ew..h * ew);
            }
            data.extend_from_slice(&one.chroma);
            (data, eh)
        };
        let shown = |n: usize| if n > 1 { n & !1 } else { n } as u32;
        let rows = if interlaced { 2 * h } else { h };
        let mut frame = DecodedFrame::from_planes(data, ew, eh, shown(w), shown(rows), 8, time);
        // JFIF's full-range BT.601 YCbCr.
        (frame.full_range, frame.matrix) = (true, 6);
        frame.interlaced = interlaced && !self.deinterlace;
        frame.top_field_first = interlaced && self.top_first;
        self.ready.push_back(frame);
        Ok(())
    }

    /// Whether two-field frames come out deinterlaced (the default), or as
    /// their two fields woven together.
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

/// The frame's pictures: the first, and a second field after it if there
/// is one.
fn pictures(data: &[u8]) -> Result<(Components, Option<Components>)> {
    if is_format_b(data) {
        let next = be32(data, 16).filter(|&n| n > 0 && n < data.len());
        let first = crate::jpeg::components(&from_format_b(data)?)?;
        let second = next.and_then(|n| from_format_b(&data[n..]).ok()).and_then(|j| crate::jpeg::components(&j).ok());
        return Ok((first, second));
    }
    let start = find_start(data).ok_or_else(|| Error::Unsupported("a Motion JPEG frame without a picture".into()))?;
    let first = crate::jpeg::components(&data[start..])?;
    let rest = data.get(start + first.end..).unwrap_or_default();
    let second = find_start(rest).and_then(|at| crate::jpeg::components(&rest[at..]).ok());
    Ok((first, second))
}

/// Where the first start of image marker is.
fn find_start(data: &[u8]) -> Option<usize> {
    data.windows(3).position(|w| w == [0xff, 0xd8, 0xff])
}

fn be32(data: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?) as usize)
}

/// Whether a frame is a field of QuickTime's Motion JPEG format B: a header
/// tagged `mjpg` in place of the start of image marker.
fn is_format_b(data: &[u8]) -> bool {
    data.get(4..8) == Some(b"mjpg") && !data.starts_with(&[0xff, 0xd8])
}

/// A field of format B as a JPEG picture: its segments with their markers
/// back in front, and the entropy-coded data with a zero after each 0xff.
fn from_format_b(field: &[u8]) -> Result<Vec<u8>> {
    let bad = || Error::Unsupported("a broken Motion JPEG format B field".into());
    let offset = |i: usize| be32(field, 8 + 4 * i).ok_or_else(bad);
    let (size, quant, huffman) = (offset(0)?, offset(3)?, offset(4)?);
    let (frame, scan, start) = (offset(5)?, offset(6)?, offset(7)?);
    let mut out = vec![0xff, 0xd8];
    for (marker, at) in [(0xdb, quant), (0xc4, huffman), (0xc0, frame), (0xda, scan)] {
        if at == 0 {
            continue;
        }
        let len = field.get(at..at + 2).map(|b| u16::from_be_bytes([b[0], b[1]]) as usize).ok_or_else(bad)?;
        out.extend_from_slice(&[0xff, marker]);
        out.extend_from_slice(field.get(at..at + len).ok_or_else(bad)?);
    }
    let end = if size > start { size.min(field.len()) } else { field.len() };
    for &b in field.get(start..end).ok_or_else(bad)? {
        out.push(b);
        if b == 0xff {
            out.push(0);
        }
    }
    out.extend_from_slice(&[0xff, 0xd9]);
    Ok(out)
}

/// A picture as 8-bit 4:2:0 of an even width: its rows of luma, and half as
/// many, rounded up, of Cb and Cr interleaved.
struct Yuv {
    luma: Vec<u8>,
    chroma: Vec<u8>,
}

/// Rows a task takes in turn.
const BAND: usize = 16;

/// The picture's components as [`Yuv`]: each chroma sample the average of
/// the samples the component has over its two by two luma samples.
fn to_420(c: &Components) -> Result<Yuv> {
    let (w, h) = (c.width, c.height);
    let ew = w.next_multiple_of(2);
    let ch = h.div_ceil(2);
    let grey = match c.colours {
        Colours::Grey => true,
        Colours::Ycc => false,
        _ => return Err(Error::Unsupported("Motion JPEG frames of RGB or CMYK pictures".into())),
    };
    let mut luma = vec![0u8; ew * h];
    let mut chroma = vec![128u8; ew * ch];
    let y = &c.planes[0];
    // Of each chroma pair's two luma columns, each component's columns.
    let columns = |p: &crate::jpeg::Samples| -> Vec<(usize, usize)> {
        (0..ew / 2).map(|x| ((2 * x) * p.h / c.hmax, (2 * x + 1).min(w - 1) * p.h / c.hmax)).collect()
    };
    let (cols_b, cols_r) = if grey { Default::default() } else { (columns(&c.planes[1]), columns(&c.planes[2])) };
    let mut tasks: Vec<Box<dyn FnOnce() + Send + '_>> = luma
        .chunks_mut(ew * BAND)
        .enumerate()
        .map(|(i, rows)| {
            Box::new(move || {
                for (r, out) in rows.chunks_exact_mut(ew).enumerate() {
                    let line = &y.data[(i * BAND + r) * y.stride..][..w];
                    out[..w].copy_from_slice(line);
                    out[w..].fill(line[w - 1]);
                }
            }) as Box<dyn FnOnce() + Send + '_>
        })
        .collect();
    if !grey {
        let (cb, cr) = (&c.planes[1], &c.planes[2]);
        let vmax = c.vmax;
        let halved = |p: &crate::jpeg::Samples| 2 * p.h == c.hmax && 2 * p.v == vmax;
        let direct = halved(cb) && halved(cr);
        tasks.extend(chroma.chunks_mut(ew * BAND).enumerate().map(|(i, rows)| {
            let (cols_b, cols_r) = (&cols_b, &cols_r);
            Box::new(move || {
                for (r, out) in rows.chunks_exact_mut(ew).enumerate() {
                    let cy = i * BAND + r;
                    let pairs = out.as_chunks_mut::<2>().0;
                    if direct {
                        let (lb, lr) = (&cb.data[cy * cb.stride..], &cr.data[cy * cr.stride..]);
                        for (x, o) in pairs.iter_mut().enumerate() {
                            *o = [lb[x], lr[x]];
                        }
                        continue;
                    }
                    let (y0, y1) = (2 * cy, (2 * cy + 1).min(h - 1));
                    fn line(p: &crate::jpeg::Samples, y: usize, vmax: usize) -> &[u8] {
                        &p.data[y * p.v / vmax * p.stride..]
                    }
                    let (b0, b1) = (line(cb, y0, vmax), line(cb, y1, vmax));
                    let (r0, r1) = (line(cr, y0, vmax), line(cr, y1, vmax));
                    let avg = |a: &[u8], b: &[u8], (x0, x1): (usize, usize)| {
                        ((a[x0] as u32 + a[x1] as u32 + b[x0] as u32 + b[x1] as u32 + 2) >> 2) as u8
                    };
                    for (x, o) in pairs.iter_mut().enumerate() {
                        *o = [avg(b0, b1, cols_b[x]), avg(r0, r1, cols_r[x])];
                    }
                }
            }) as Box<dyn FnOnce() + Send + '_>
        }));
    }
    crate::pool::run_all(tasks);
    Ok(Yuv { luma, chroma })
}

/// Two fields `h` rows high as one NV12 frame twice as high, `first` on
/// the top lines if `top_first`, else on the bottom ones.
fn weave(first: &Yuv, second: &Yuv, ew: usize, h: usize, top_first: bool) -> Vec<u8> {
    let (top, bottom) = if top_first { (first, second) } else { (second, first) };
    let ch = h.div_ceil(2);
    let mut out = Vec::with_capacity(ew * 3 * h);
    for y in 0..h {
        out.extend_from_slice(&top.luma[y * ew..][..ew]);
        out.extend_from_slice(&bottom.luma[y * ew..][..ew]);
    }
    // Chroma rows alternate between the fields too.
    for r in 0..h {
        let field = if r % 2 == 0 { top } else { bottom };
        out.extend_from_slice(&field.chroma[(r / 2).min(ch - 1) * ew..][..ew]);
    }
    out
}

impl Backend for MjpegDecoder {
    fn configure(&mut self, record: &[u8]) -> Result<()> {
        MjpegDecoder::configure(self, record);
        Ok(())
    }

    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        MjpegDecoder::decode(self, data, time)
    }

    fn flush(&mut self) -> Result<()> {
        Ok(())
    }

    fn reset(&mut self) {
        MjpegDecoder::reset(self)
    }

    fn receive(&mut self) -> Option<DecodedFrame> {
        MjpegDecoder::receive(self)
    }

    fn set_deinterlace(&mut self, on: bool) {
        MjpegDecoder::set_deinterlace(self, on)
    }
}

/// A frame as plain JPEG pictures: format B's fields made into JPEG, for
/// containers whose Motion JPEG has markers. Other frames stay as they are.
pub(crate) fn plain(data: &[u8]) -> Cow<'_, [u8]> {
    if !is_format_b(data) {
        return Cow::Borrowed(data);
    }
    let mut out = from_format_b(data).unwrap_or_default();
    if let Some(next) = be32(data, 16).filter(|&n| n > 0 && n < data.len()) {
        out.extend(from_format_b(&data[next..]).unwrap_or_default());
    }
    Cow::Owned(out)
}
