//! MPEG-1 and MPEG-2 video decoding on the CPU, frames out as packed NV12
//! like the H.264 decoder's: 4:2:2 chroma halved down, and interlaced
//! frames deinterlaced unless asked not to.

use std::collections::VecDeque;

use crate::deinterlace::{deinterlace, fill_field};
use crate::error::Result;
use crate::h264dec::Frame;
use crate::mpeg2::{Decoded, Decoder};

/// An MPEG-1 or MPEG-2 video decoder: coded frames in, frames out in
/// display order.
pub(crate) struct Mpeg2Decoder {
    decoder: Decoder,
    deinterlace: bool,
    /// The last interlaced frame as it was decoded, woven, to tell moving
    /// areas from still ones in the next.
    prev: Option<Frame>,
    ready: VecDeque<Frame>,
}

impl Mpeg2Decoder {
    pub fn new() -> Result<Self> {
        Ok(Self { decoder: Decoder::new(), deinterlace: true, prev: None, ready: VecDeque::new() })
    }

    /// Whether interlaced frames come out deinterlaced (the default), or
    /// as their two fields woven together.
    pub fn set_deinterlace(&mut self, on: bool) {
        self.deinterlace = on;
        self.prev = None;
    }

    /// Takes the sequence header and extensions a container stores apart
    /// from the frames.
    pub fn configure(&mut self, record: &[u8]) -> Result<()> {
        self.decoder.decode(record, None);
        Ok(())
    }

    /// Decodes one coded frame, or a run of whole start code units; `time`
    /// goes with the first picture in it.
    pub fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        self.decoder.decode(data, Some(time));
        self.drain();
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        self.decoder.flush();
        self.drain();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.decoder.reset();
        self.ready.clear();
        self.prev = None;
    }

    pub fn receive(&mut self) -> Option<Frame> {
        self.ready.pop_front()
    }

    fn drain(&mut self) {
        while let Some(d) = self.decoder.receive() {
            let woven = nv12(&d);
            let frame = if !d.interlaced || !self.deinterlace {
                self.prev = None;
                woven
            } else if d.fields != [true; 2] {
                self.prev = None;
                lone_field(woven, d.fields[1])
            } else {
                let prev = self.prev.take().filter(|p| (p.width, p.height) == (woven.width, woven.height));
                let out = progressive(&woven, prev.as_ref(), d.top_field_first);
                self.prev = Some(woven);
                out
            };
            self.ready.push_back(frame);
        }
    }
}

/// The visible picture as packed NV12, its sides rounded up to even from
/// the whole macroblocks decoded. 4:2:2 chroma lines are averaged in pairs,
/// of the same field when the frame is interlaced.
fn nv12(d: &Decoded) -> Frame {
    let buf = &d.buf;
    let (w, h) = ((d.width as usize).next_multiple_of(2), (d.height as usize).next_multiple_of(2));
    let (w, h) = (w.min(buf.width), h.min(buf.height));
    let mut data = Vec::with_capacity(w * h * 3 / 2);
    let luma = buf.plane(0);
    for row in luma.chunks_exact(buf.width).take(h) {
        data.extend_from_slice(&row[..w]);
    }
    let (cb, cr) = (buf.plane(1), buf.plane(2));
    let stride = buf.chroma_width;
    let half = w / 2;
    let line = |r: usize| (&cb[r * stride..][..half], &cr[r * stride..][..half]);
    for r in 0..h / 2 {
        if d.chroma_format == 1 {
            let (u, v) = line(r);
            data.extend(u.iter().zip(v).flat_map(|(&u, &v)| [u, v]));
        } else {
            // Lines 2r and 2r + 1, or in a field the two of its own around there.
            let a = if d.interlaced { (r & 1) + (r >> 1) * 4 } else { 2 * r };
            let b = if d.interlaced { a + 2 } else { a + 1 };
            let ((ua, va), (ub, vb)) = (line(a), line(b.min(buf.chroma_height - 1)));
            let mean = |x: u8, y: u8| ((x as u16 + y as u16 + 1) >> 1) as u8;
            for i in 0..half {
                data.push(mean(ua[i], ub[i]));
                data.push(mean(va[i], vb[i]));
            }
        }
    }
    Frame {
        data,
        stride: w,
        rows: h,
        width: w as u32,
        height: h as u32,
        time: d.time,
        signal: d.signal,
        bit_depth: 8,
        interlaced: d.interlaced,
        top_field_first: d.top_field_first,
    }
}

/// One progressive frame from the two fields woven in `cur`.
fn progressive(cur: &Frame, prev: Option<&Frame>, top_field_first: bool) -> Frame {
    let (w, h) = (cur.stride, cur.rows);
    let mut data = vec![0; cur.data.len()];
    let (luma, chroma) = data.split_at_mut(w * h);
    let prev_luma = prev.map(|p| &p.data[..w * h]);
    let prev_chroma = prev.map(|p| &p.data[w * h..]);
    deinterlace(&cur.data[..w * h], prev_luma, w, h, 1, top_field_first, luma);
    deinterlace(&cur.data[w * h..], prev_chroma, w, h / 2, 2, top_field_first, chroma);
    Frame {
        data,
        stride: w,
        rows: h,
        width: cur.width,
        height: cur.height,
        time: cur.time,
        signal: cur.signal,
        bit_depth: 8,
        interlaced: false,
        top_field_first: cur.top_field_first,
    }
}

/// A frame of which one field alone was decoded, the other rebuilt from it.
fn lone_field(mut f: Frame, bottom: bool) -> Frame {
    let (w, h) = (f.stride, f.rows);
    let (luma, chroma) = f.data.split_at_mut(w * h);
    fill_field(luma, w, h, 1, bottom);
    fill_field(chroma, w, h / 2, 2, bottom);
    f.interlaced = false;
    f
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// 64x48 MPEG-2: eight interlaced 4:2:0 frames with B-frames, then a
    /// new sequence of eight progressive 4:2:2 ones.
    pub(crate) const CLIP: &[u8] = include_bytes!("mpeg2/testdata/clip.m2v");

    fn frames(decoder: &mut Mpeg2Decoder, data: &[u8]) -> Vec<Frame> {
        decoder.decode(data, 0).unwrap();
        decoder.flush().unwrap();
        std::iter::from_fn(|| decoder.receive()).collect()
    }

    /// FNV-1a of every frame's samples.
    fn checksum(frames: &[Frame]) -> u64 {
        frames.iter().flat_map(|f| &f.data).fold(0xcbf29ce484222325, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
    }

    #[test]
    fn decodes_to_nv12() {
        let mut decoder = Mpeg2Decoder::new().unwrap();
        let got = frames(&mut decoder, CLIP);
        assert_eq!(got.len(), 16);
        for (i, f) in got.iter().enumerate() {
            assert_eq!((f.width, f.height, f.stride, f.rows), (64, 48, 64, 48));
            assert_eq!(f.data.len(), 64 * 48 * 3 / 2);
            assert!(!f.interlaced);
            // 25 frames a second from the first picture's time on.
            assert_eq!(f.time, i as i64 * 400_000);
        }
        assert_eq!(checksum(&got), 0xf39da06fc3202c0e);
        // After a reset frames wait for an I-picture, and then come again the same.
        decoder.reset();
        let again = frames(&mut decoder, CLIP);
        assert_eq!(checksum(&again), checksum(&got));
    }

    #[test]
    fn keeps_fields_woven_when_asked() {
        let mut decoder = Mpeg2Decoder::new().unwrap();
        let shown = frames(&mut decoder, CLIP);
        decoder.reset();
        decoder.set_deinterlace(false);
        let woven = frames(&mut decoder, CLIP);
        assert!(woven[..8].iter().all(|f| f.interlaced && f.top_field_first));
        assert!(woven[8..].iter().all(|f| !f.interlaced));
        // Deinterlacing changes the interlaced frames only.
        assert!(woven[..8].iter().zip(&shown).any(|(a, b)| a.data != b.data));
        assert!(woven[8..].iter().zip(&shown[8..]).all(|(a, b)| a.data == b.data));
    }

    /// Reads the video of every file in MPEG2_FILES that has `<file>.yuv`
    /// (I420 from another decoder) and `<file>.pts` (the frames' times in
    /// seconds) next to it, and compares.
    #[test]
    #[ignore = "needs MPEG2_FILES"]
    fn matches_reference_in_containers() {
        let dir = std::path::PathBuf::from(std::env::var("MPEG2_FILES").expect("MPEG2_FILES"));
        let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
        names.sort();
        for path in names {
            let with = |ext: &str| std::path::PathBuf::from(format!("{}.{ext}", path.display()));
            let (Ok(reference), Ok(times)) = (std::fs::read(with("yuv")), std::fs::read_to_string(with("pts"))) else {
                continue;
            };
            let mut demuxer = crate::demuxer::Demuxer::open(std::fs::File::open(&path).unwrap()).unwrap();
            let track = demuxer.tracks().iter().find(|t| matches!(t.kind, crate::TrackKind::Video { .. })).unwrap().clone();
            let crate::TrackKind::Video { codec, width, height } = track.kind else { unreachable!() };
            assert_eq!(codec, crate::VideoCodec::Mpeg2);
            let mut decoder = Mpeg2Decoder::new().unwrap();
            decoder.set_deinterlace(false);
            if !track.config.is_empty() {
                decoder.configure(&track.config).unwrap();
            }
            let mut got = Vec::new();
            let mut packets = 0;
            while let Some(packet) = demuxer.read().unwrap() {
                if packet.track == track.id {
                    packets += 1;
                    decoder.decode(&packet.data, packet.pts).unwrap();
                    got.extend(std::iter::from_fn(|| decoder.receive()));
                }
            }
            decoder.flush().unwrap();
            got.extend(std::iter::from_fn(|| decoder.receive()));
            let (w, h) = (width as usize, height as usize);
            let size = w * h * 3 / 2;
            let want: Vec<Option<i64>> =
                times.lines().map(|l| l.trim().parse::<f64>().ok().map(|s| (s * 1e7).round() as i64)).collect();
            let (mut low, mut late) = (f64::INFINITY, 0i64);
            for (i, f) in got.iter().enumerate() {
                let Some(r) = reference.get(i * size..(i + 1) * size) else { break };
                let mut i420 = Vec::with_capacity(size);
                for row in 0..h {
                    i420.extend_from_slice(&f.data[row * f.stride..][..w]);
                }
                for plane in 0..2 {
                    for row in 0..h / 2 {
                        i420.extend(f.data[(f.rows + row) * f.stride..][..w].iter().skip(plane).step_by(2));
                    }
                }
                let mse = i420.iter().zip(r).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>() / size as f64;
                let psnr = 10. * (255. * 255. / mse.max(1e-9)).log10();
                low = low.min(psnr);
                if let Some(Some(t)) = want.get(i) {
                    late = late.max((f.time - t).abs());
                }
            }
            println!(
                "{}: {packets} packets, {} frames ({} expected), {w}x{h}, PSNR min {low:.2} dB, times off by {late} at most",
                path.file_name().unwrap().to_string_lossy(),
                got.len(),
                reference.len() / size,
            );
        }
    }
}
