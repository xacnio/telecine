//! What the hardware video decoders share. This side reads parameter sets
//! and headers, keeps the reference pictures and orders the output; an
//! accelerator (DXVA on Windows, VA-API on Linux) turns each picture into
//! its own parameter buffers and decodes it on the GPU.

pub(crate) mod av1;
pub(crate) mod h264;
pub(crate) mod hevc;
pub(crate) mod mpeg2;
pub(crate) mod vp8;
pub(crate) mod vp9;

use crate::bitstream::{nal_units, Signal};
use crate::error::{Error, Result};
use crate::VideoCodec;

/// How a stream's pictures are shown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shown {
    /// Visible area in the surface: x, y, width, height.
    pub area: (u32, u32, u32, u32),
    pub signal: Signal,
    pub bit_depth: u8,
    /// Two fields woven into a frame, not a progressive frame.
    pub interlaced: bool,
    pub top_field_first: bool,
    /// Fields decoded: 1 the top one, 2 the bottom one, 3 both.
    pub fields: u8,
}

impl Default for Shown {
    fn default() -> Self {
        Self { area: (0, 0, 0, 0), signal: Signal::default(), bit_depth: 8, interlaced: false, top_field_first: false, fields: 3 }
    }
}

/// What a decoder for one picture size needs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Layout {
    pub codec: VideoCodec,
    /// 8, or 10; up to 14 for H.264 and 16 for HEVC on the CPU.
    pub bit_depth: u8,
    /// Coded size.
    pub width: u32,
    pub height: u32,
    /// Surfaces: references, the picture being decoded and room for output.
    pub count: usize,
}

/// The GPU side of a decoder.
pub(crate) trait Accel {
    /// Whether slices need their whole headers and reference lists, as
    /// VA-API's long slice format does. DXVA reads slice headers itself.
    const LONG_SLICES: bool;

    /// Whether it takes monochrome (4:0:0) H.264 as well as 4:2:0.
    const MONOCHROME: bool = false;

    /// Whether it takes H.264 and HEVC of every bit depth and chroma
    /// format, HEVC's range extension tools too, not only 8-bit 4:2:0.
    const HIGH: bool = false;

    /// Whether gaps in H.264 `frame_num` become reference frames that were
    /// never decoded (8.2.5.2), in slot `usize::MAX`.
    const GAPS: bool = false;

    /// Whether H.264 field pictures decode: a frame's two fields come as
    /// two pictures in one slot, the second with [`h264::Picture::second`].
    const FIELDS: bool = false;

    /// Whether it takes H.264 slice groups (FMO), slices of a picture in
    /// any order, redundant slices, data partitions and SP and SI slices.
    /// Slices of a picture come as they are: a redundant one after its
    /// primary picture's, partitions B and C with [`h264::SliceUnit::parts`].
    const EXTENDED: bool = false;

    /// Whether the decoder and surfaces for `layout` are made.
    fn fits(&self, layout: &Layout) -> bool;

    /// Makes the decoder and surfaces for `layout` unless they fit already.
    fn prepare(&mut self, layout: Layout) -> Result<()>;

    /// A surface that neither the codec (`held`) nor the output still uses.
    fn free_slot(&self, held: &dyn Fn(usize) -> bool) -> Result<usize>;

    /// Queues the picture in `slot` for output, in display order.
    fn output(&mut self, slot: usize, time: i64, shown: Shown);

    fn h264(&mut self, picture: &h264::Picture) -> Result<()>;

    fn hevc(&mut self, picture: &hevc::Picture) -> Result<()>;

    fn vp9(&mut self, picture: &vp9::Picture) -> Result<()>;

    fn av1(&mut self, _picture: &av1::Picture) -> Result<()> {
        Err(Error::Unsupported("no GPU decoding for AV1 here".into()))
    }

    fn mpeg2(&mut self, _picture: &mpeg2::Picture) -> Result<()> {
        Err(Error::Unsupported("no GPU decoding for MPEG-2 here".into()))
    }

    fn vp8(&mut self, _picture: &vp8::Picture) -> Result<()> {
        Err(Error::Unsupported("no GPU decoding for VP8 here".into()))
    }
}

/// A codec's state, with how its access units are framed.
pub(crate) struct Decoder {
    codec: Codec,
    /// Bytes of the length before each NAL unit, 0 for start codes.
    length_size: usize,
}

enum Codec {
    H264(Box<h264::State>),
    Hevc(Box<hevc::State>),
    Vp9(Box<vp9::State>),
    Av1(Box<av1::State>),
    Mpeg2(Box<mpeg2::State>),
    Vp8(Box<vp8::State>),
}

impl Decoder {
    pub fn new(codec: VideoCodec) -> Result<Self> {
        let codec = match codec {
            VideoCodec::H264 => Codec::H264(Default::default()),
            VideoCodec::Hevc => Codec::Hevc(Default::default()),
            VideoCodec::Vp9 => Codec::Vp9(Default::default()),
            VideoCodec::Av1 => Codec::Av1(Default::default()),
            VideoCodec::Vp8 => Codec::Vp8(Default::default()),
            VideoCodec::Mpeg2 => Codec::Mpeg2(Default::default()),
            VideoCodec::ProRes => return Err(Error::Unsupported("ProRes isn't decoded through this front end".into())),
            VideoCodec::Mjpeg => {
                return Err(Error::Unsupported("Motion JPEG isn't decoded through this front end".into()));
            }
        };
        Ok(Self { codec, length_size: 0 })
    }

    /// Takes an `avcC` or `hvcC` record: its parameter sets, and from then
    /// on length prefixes instead of start codes; an `av1C` record's
    /// sequence header; or the MPEG-2 sequence header a container keeps
    /// apart. VP8's and VP9's records are ignored.
    pub fn configure<A: Accel>(&mut self, accel: &mut A, record: &[u8]) -> Result<()> {
        let bad = || Error::Unsupported("bad decoder configuration record".into());
        let mut units = Vec::new();
        let length_size;
        match &mut self.codec {
            Codec::Vp9(_) | Codec::Vp8(_) => return Ok(()),
            Codec::Av1(s) => return s.configure(record),
            Codec::Mpeg2(s) => {
                s.configure(record);
                return Ok(());
            }
            Codec::H264(_) => {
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
            Codec::Hevc(_) => {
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
        for unit in units {
            self.nal(accel, unit, 0)?;
        }
        self.length_size = length_size;
        Ok(())
    }

    /// Decodes one access unit, one VP8 or VP9 frame as WebM holds it, one
    /// AV1 temporal unit, or whole MPEG-1 or MPEG-2 pictures.
    pub fn decode<A: Accel>(&mut self, accel: &mut A, data: &[u8], time: i64) -> Result<()> {
        match &mut self.codec {
            Codec::Vp9(s) => return s.decode(accel, data, time),
            Codec::Av1(s) => return s.decode(accel, data, time),
            Codec::Mpeg2(s) => return s.decode(accel, data, time),
            Codec::Vp8(s) => return s.decode(accel, data, time),
            _ => {}
        }
        if self.length_size == 0 {
            for nal in nal_units(data) {
                self.nal(accel, nal, time)?;
            }
        } else {
            let mut rest = data;
            while rest.len() > self.length_size {
                let size = rest[..self.length_size].iter().fold(0usize, |n, &b| (n << 8) | b as usize);
                let Some(nal) = rest.get(self.length_size..self.length_size + size) else {
                    break;
                };
                self.nal(accel, nal, time)?;
                rest = &rest[self.length_size + size..];
            }
        }
        match &mut self.codec {
            Codec::H264(s) => s.finish(accel),
            Codec::Hevc(s) => s.finish(accel),
            Codec::Vp9(_) | Codec::Av1(_) | Codec::Mpeg2(_) | Codec::Vp8(_) => Ok(()),
        }
    }

    /// Ends the stream: every picture still held goes to the output.
    pub fn flush<A: Accel>(&mut self, accel: &mut A) -> Result<()> {
        match &mut self.codec {
            Codec::H264(s) => s.flush(accel),
            Codec::Hevc(s) => s.flush(accel),
            Codec::Mpeg2(s) => s.flush(accel),
            Codec::Vp9(_) | Codec::Av1(_) | Codec::Vp8(_) => Ok(()),
        }
    }

    /// Forgets every picture; parameter sets and framing stay.
    pub fn reset(&mut self) {
        match &mut self.codec {
            Codec::H264(s) => s.reset(),
            Codec::Hevc(s) => s.reset(),
            Codec::Vp9(s) => s.reset(),
            Codec::Av1(s) => s.reset(),
            Codec::Mpeg2(s) => s.reset(),
            Codec::Vp8(s) => s.reset(),
        }
    }

    fn nal<A: Accel>(&mut self, accel: &mut A, nal: &[u8], time: i64) -> Result<()> {
        if nal.len() < 2 {
            return Ok(());
        }
        match &mut self.codec {
            Codec::H264(s) => s.nal(accel, nal, time),
            Codec::Hevc(s) => s.nal(accel, nal, time),
            Codec::Vp9(_) | Codec::Av1(_) | Codec::Mpeg2(_) | Codec::Vp8(_) => Ok(()),
        }
    }
}

/// The error for a stream that holds every surface.
pub(crate) fn no_free_slot() -> crate::Error {
    crate::Error::Unsupported("no free picture buffer: take decoded frames with receive".into())
}

/// Emulation prevention bytes in a NAL unit before its RBSP byte
/// `rbsp_bytes`.
pub(crate) fn emulation_bytes(nal: &[u8], rbsp_bytes: usize) -> usize {
    let (mut zeros, mut taken, mut skipped) = (0, 0, 0);
    for &b in nal {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            skipped += 1;
            continue;
        }
        if taken >= rbsp_bytes {
            break;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        taken += 1;
    }
    skipped
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// An accelerator that only records what it's given.
    #[derive(Default)]
    pub(crate) struct Recorder {
        pub layout: Option<Layout>,
        pub slots: usize,
        /// Surfaces given out and not shown and dropped yet are the codec's.
        pub shown: Vec<(usize, i64)>,
        pub h264: Vec<h264::Picture>,
        pub hevc: Vec<hevc::Picture>,
        pub vp9: Vec<vp9::Picture>,
        pub mpeg2: Vec<mpeg2::Picture>,
        pub vp8: Vec<vp8::Picture>,
        /// How each picture shown is.
        pub shows: Vec<Shown>,
    }

    impl Accel for Recorder {
        const LONG_SLICES: bool = true;
        const FIELDS: bool = true;

        fn fits(&self, layout: &Layout) -> bool {
            self.layout == Some(*layout)
        }

        fn prepare(&mut self, layout: Layout) -> Result<()> {
            self.slots = layout.count;
            self.layout = Some(layout);
            Ok(())
        }

        fn free_slot(&self, held: &dyn Fn(usize) -> bool) -> Result<usize> {
            (0..self.slots).find(|&slot| !held(slot)).ok_or_else(no_free_slot)
        }

        fn output(&mut self, slot: usize, time: i64, shown: Shown) {
            self.shown.push((slot, time));
            self.shows.push(shown);
        }

        fn h264(&mut self, picture: &h264::Picture) -> Result<()> {
            self.h264.push(picture.clone());
            Ok(())
        }

        fn hevc(&mut self, picture: &hevc::Picture) -> Result<()> {
            self.hevc.push(picture.clone());
            Ok(())
        }

        fn vp9(&mut self, picture: &vp9::Picture) -> Result<()> {
            self.vp9.push(picture.clone());
            Ok(())
        }

        fn mpeg2(&mut self, picture: &mpeg2::Picture) -> Result<()> {
            self.mpeg2.push(picture.clone());
            Ok(())
        }

        fn vp8(&mut self, picture: &vp8::Picture) -> Result<()> {
            self.vp8.push(picture.clone());
            Ok(())
        }
    }

    /// The NAL units of an Annex B stream.
    pub(crate) fn units(data: &[u8]) -> Vec<&[u8]> {
        nal_units(data).collect()
    }

    #[test]
    fn counts_emulation_bytes() {
        let nal = [0x41, 0, 0, 3, 1, 0, 0, 3, 0, 7];
        // RBSP 41 00 00 01 00 00 00 07: a prevention byte right before
        // the data counts.
        assert_eq!(emulation_bytes(&nal, 2), 0);
        assert_eq!(emulation_bytes(&nal, 3), 1);
        assert_eq!(emulation_bytes(&nal, 5), 1);
        assert_eq!(emulation_bytes(&nal, 6), 2);
        assert_eq!(emulation_bytes(&nal, 8), 2);
    }
}
