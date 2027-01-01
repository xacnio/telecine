//! VP8 decoding on the CPU, frames out as packed NV12 like the H.264
//! decoder's.

use std::collections::VecDeque;

use crate::bitstream::Signal;
use crate::error::{Error, Result};
use crate::h264dec::Frame;
use crate::webp::vp8::{Decoder, Picture};

/// A VP8 decoder: one frame a packet, shown in the order they come.
pub(crate) struct Vp8Decoder {
    decoder: Decoder,
    ready: VecDeque<Frame>,
    /// A key frame came since the start or the last reset.
    keyed: bool,
}

impl Vp8Decoder {
    pub fn new() -> Result<Self> {
        Ok(Self { decoder: Decoder::new(), ready: VecDeque::new(), keyed: false })
    }

    /// Decodes one frame. Frames before the first key frame are dropped.
    pub fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let key = data[0] & 1 == 0;
        if !key && !self.keyed {
            return Ok(());
        }
        let decoded = match self.decoder.decode(data) {
            Ok(decoded) => decoded,
            Err(why) => {
                self.reset();
                return Err(Error::Unsupported(format!("VP8 frame doesn't decode: {why}")));
            }
        };
        self.keyed = true;
        if decoded.show {
            let (w, h) = (decoded.width, decoded.height);
            self.ready.push_back(nv12(self.decoder.picture(decoded.picture), w, h, time));
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        Ok(())
    }

    pub fn reset(&mut self) {
        self.decoder.reset();
        self.ready.clear();
        self.keyed = false;
    }

    pub fn receive(&mut self) -> Option<Frame> {
        self.ready.pop_front()
    }
}

/// The visible picture as packed NV12, its sides rounded up to even from
/// the whole macroblocks decoded.
fn nv12(p: &Picture, width: usize, height: usize, time: i64) -> Frame {
    let (w, h) = (width.next_multiple_of(2), height.next_multiple_of(2));
    let mut data = Vec::with_capacity(w * h * 3 / 2);
    for row in 0..h {
        data.extend_from_slice(&p.y[p.y0 + row * p.stride..][..w]);
    }
    for row in 0..h / 2 {
        let o = p.uv0 + row * p.uv_stride;
        for (&u, &v) in p.u[o..o + w / 2].iter().zip(&p.v[o..o + w / 2]) {
            data.push(u);
            data.push(v);
        }
    }
    // BT.601, limited range.
    let signal = Signal { matrix: 6, primaries: 6, transfer: 6, ..Signal::default() };
    let (width, height) = (w as u32, h as u32);
    Frame { data, stride: w, rows: h, width, height, time, signal, bit_depth: 8, interlaced: false, top_field_first: false }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::webp::vp8::tests::ivf;
    use crate::VideoCodec;

    pub(crate) const CLIP: &[u8] = include_bytes!("webp/vp8/testdata/clip.ivf");

    fn frames(decoder: &mut Vp8Decoder, packets: &[&[u8]]) -> Vec<Frame> {
        let mut out = Vec::new();
        for (i, packet) in packets.iter().enumerate() {
            decoder.decode(packet, i as i64).unwrap();
            out.extend(std::iter::from_fn(|| decoder.receive()));
        }
        out
    }

    #[test]
    fn decodes_to_nv12() {
        let packets = ivf(CLIP);
        let mut decoder = Vp8Decoder::new().unwrap();
        let got = frames(&mut decoder, &packets);
        // The hidden frame shows nothing.
        assert_eq!(got.len(), packets.len() - 1);
        for f in &got {
            assert_eq!((f.width, f.height, f.stride, f.rows), (72, 46, 72, 46));
            assert_eq!(f.data.len(), 72 * 46 * 3 / 2);
            assert_eq!(f.signal.matrix, 6);
        }
        assert_eq!(got[1].time, 2);
        // After a reset frames wait for a key frame, and then come again the same.
        decoder.reset();
        assert!(frames(&mut decoder, &packets[2..]).is_empty());
        let again = frames(&mut decoder, &packets);
        assert!(again.iter().zip(&got).all(|(a, b)| a.data == b.data));
    }

    /// Decodes the VP8 track of `VP8_WEBM` and compares it with
    /// `VP8_WEBM.yuv`, raw I420 from another decoder.
    #[test]
    #[ignore]
    fn matches_reference_in_webm() {
        let path = std::env::var("VP8_WEBM").expect("VP8_WEBM");
        let reference = std::fs::read(format!("{path}.yuv")).unwrap();
        let mut demuxer = crate::demuxer::Demuxer::open(std::fs::File::open(&path).unwrap()).unwrap();
        let track = demuxer.tracks().iter().find(|t| matches!(t.kind, crate::TrackKind::Video { .. })).unwrap().clone();
        let crate::TrackKind::Video { codec, width, height } = track.kind else { unreachable!() };
        assert_eq!(codec, VideoCodec::Vp8);
        let (w, h) = (width as usize, height as usize);
        let size = w * h + 2 * w.div_ceil(2) * h.div_ceil(2);
        let mut decoder = Vp8Decoder::new().unwrap();
        let mut n = 0;
        let mut check = |f: Frame| {
            let mut i420 = Vec::with_capacity(size);
            for row in 0..h {
                i420.extend_from_slice(&f.data[row * f.stride..][..w]);
            }
            for plane in 0..2 {
                for row in 0..h.div_ceil(2) {
                    let chroma = &f.data[(f.rows + row) * f.stride..][..w.div_ceil(2) * 2];
                    i420.extend(chroma.iter().skip(plane).step_by(2));
                }
            }
            assert!(reference[n * size..][..size] == i420[..], "frame {n} differs");
            n += 1;
        };
        while let Some(packet) = demuxer.read().unwrap() {
            if packet.track == track.id {
                decoder.decode(&packet.data, packet.pts).unwrap();
                while let Some(f) = decoder.receive() {
                    check(f);
                }
            }
        }
        assert_eq!(n * size, reference.len());
        eprintln!("{n} frames of {w}x{h} match");
    }

    #[test]
    fn turns_down_broken_frames() {
        let mut decoder = Vp8Decoder::new().unwrap();
        let mut key = ivf(CLIP)[0].to_vec();
        key[3] = 0;
        assert!(matches!(decoder.decode(&key, 0), Err(Error::Unsupported(_))));
        assert!(decoder.receive().is_none());
    }
}
