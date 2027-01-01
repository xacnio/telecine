//! Video decoding on Linux and macOS with the shape Windows has: the
//! system's GPU decoder first, then the CPU: this crate's own H.264, VP8,
//! VP9, AV1, MPEG-2 and ProRes decoders, and decoders from system libraries
//! loaded at run time. Pictures come back in memory, NV12 or P010. Windows uses the
//! CPU side only, behind its own `VideoDecoder`.

mod cpu;
mod de265;
#[cfg(windows)]
mod mft;
mod nal;
#[cfg(target_os = "linux")]
mod nvdec;

use std::borrow::Cow;

use crate::error::{Error, Result};
use crate::frame::tone_map;
#[cfg(not(windows))]
use crate::frame::{nv12_to_bgra, scale_nv12_into};
use crate::VideoCodec;

/// Which decoder a [`VideoDecoder`] uses.
#[cfg(not(windows))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Decoder {
    /// The GPU's decoder, or the CPU's where the GPU has none for the
    /// stream or turns it down on its first pictures. On Linux NVDEC comes
    /// first, then VA-API, then the CPU.
    #[default]
    Auto,
    /// NVDEC on NVIDIA GPUs only, through the driver's libcuda and
    /// libnvcuvid.
    #[cfg(target_os = "linux")]
    Nvdec,
    /// VA-API on the GPU only.
    #[cfg(target_os = "linux")]
    VaApi,
    /// The CPU only: this crate's own decoders for H.264, HEVC, VP8, VP9,
    /// AV1, MPEG-2 and ProRes, and the system's libde265 for the HEVC
    /// streams the own decoder doesn't take, loaded when first needed. On
    /// macOS it is looked for by name and in the package managers' folders
    /// (`/opt/homebrew/lib`, `/usr/local/lib`, `/opt/local/lib`).
    Cpu,
    /// VideoToolbox only.
    #[cfg(target_os = "macos")]
    VideoToolbox,
}

#[cfg(not(windows))]
impl Decoder {
    /// What [`Auto`](Self::Auto) tries in turn: the GPU's decoders, then
    /// the CPU's.
    #[cfg(target_os = "linux")]
    const ORDER: &[Self] = &[Self::Nvdec, Self::VaApi, Self::Cpu];
    #[cfg(target_os = "macos")]
    const ORDER: &[Self] = &[Self::VideoToolbox, Self::Cpu];

    /// This decoder's for `codec`.
    fn open(self, codec: VideoCodec) -> Result<Box<dyn Backend>> {
        match self {
            #[cfg(target_os = "linux")]
            Self::Nvdec => nvdec::new(codec),
            #[cfg(target_os = "linux")]
            Self::VaApi => gpu(codec),
            #[cfg(target_os = "macos")]
            Self::VideoToolbox => gpu(codec),
            _ => cpu(codec),
        }
    }

    /// Why this decoder failed: the CPU's reasons name their libraries,
    /// the GPU's get the decoder's name.
    fn failed(self, err: &Error) -> String {
        let name = match self {
            #[cfg(target_os = "linux")]
            Self::Nvdec => "NVDEC",
            #[cfg(target_os = "linux")]
            Self::VaApi => GPU_NAME,
            #[cfg(target_os = "macos")]
            Self::VideoToolbox => GPU_NAME,
            _ => return reason(err),
        };
        format!("{name}: {}", reason(err))
    }
}

/// One decoder behind a [`VideoDecoder`]: its calls mean what the
/// decoder's do.
pub(crate) trait Backend: Send {
    fn configure(&mut self, record: &[u8]) -> Result<()>;
    fn decode(&mut self, data: &[u8], time: i64) -> Result<()>;
    fn flush(&mut self) -> Result<()>;
    fn reset(&mut self);
    fn receive(&mut self) -> Option<DecodedFrame>;
    /// Whether interlaced pictures come out deinterlaced; only the CPU's
    /// H.264, MPEG-2 and ProRes decoders do it.
    fn set_deinterlace(&mut self, _on: bool) {}
}

#[cfg(target_os = "linux")]
const GPU_NAME: &str = "VA-API";
#[cfg(target_os = "macos")]
const GPU_NAME: &str = "VideoToolbox";

/// The GPU's decoder for `codec`.
#[cfg(target_os = "linux")]
fn gpu(codec: VideoCodec) -> Result<Box<dyn Backend>> {
    Ok(Box::new(crate::linux::va::decode::VaDecoder::new(codec)?))
}

#[cfg(target_os = "linux")]
impl Backend for crate::linux::va::decode::VaDecoder {
    fn configure(&mut self, record: &[u8]) -> Result<()> {
        crate::linux::va::decode::VaDecoder::configure(self, record)
    }
    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        crate::linux::va::decode::VaDecoder::decode(self, data, time)
    }
    fn flush(&mut self) -> Result<()> {
        crate::linux::va::decode::VaDecoder::flush(self)
    }
    fn reset(&mut self) {
        crate::linux::va::decode::VaDecoder::reset(self)
    }
    fn receive(&mut self) -> Option<DecodedFrame> {
        let mut f = crate::linux::va::decode::VaDecoder::receive(self)?;
        // The planes are the whole aligned surface; x and y place the picture in it.
        let rows = f.luma.len().checked_div(f.stride).unwrap_or(0);
        let mut data = std::mem::take(&mut f.luma);
        data.append(&mut f.chroma);
        let mut frame = DecodedFrame::from_planes(data, f.stride, rows, f.width, f.height, f.bit_depth, f.time);
        (frame.x, frame.y) = (f.x, f.y);
        frame.sample_aspect = f.sample_aspect;
        frame.full_range = f.full_range;
        frame.matrix = f.matrix;
        frame.primaries = f.primaries;
        frame.transfer = f.transfer;
        Some(frame)
    }
}

#[cfg(target_os = "macos")]
fn gpu(codec: VideoCodec) -> Result<Box<dyn Backend>> {
    Ok(Box::new(crate::macos::vt_decode::VtDecoder::new(codec)?))
}

#[cfg(target_os = "macos")]
impl Backend for crate::macos::vt_decode::VtDecoder {
    fn configure(&mut self, record: &[u8]) -> Result<()> {
        crate::macos::vt_decode::VtDecoder::configure(self, record)
    }
    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        crate::macos::vt_decode::VtDecoder::decode(self, data, time)
    }
    fn flush(&mut self) -> Result<()> {
        crate::macos::vt_decode::VtDecoder::flush(self)
    }
    fn reset(&mut self) {
        crate::macos::vt_decode::VtDecoder::reset(self)
    }
    fn receive(&mut self) -> Option<DecodedFrame> {
        let mut f = crate::macos::vt_decode::VtDecoder::receive(self)?;
        // The planes hold the visible picture only, packed.
        let rows = f.luma.len().checked_div(f.stride).unwrap_or(0);
        let mut data = std::mem::take(&mut f.luma);
        data.append(&mut f.chroma);
        let mut frame = DecodedFrame::from_planes(data, f.stride, rows, f.width, f.height, f.bit_depth, f.time);
        frame.sample_aspect = f.sample_aspect;
        frame.full_range = f.full_range;
        frame.matrix = f.matrix;
        frame.primaries = f.primaries;
        frame.transfer = f.transfer;
        Some(frame)
    }
}

/// The CPU's decoder for `codec`: every system's CPU decoders start here.
pub(crate) fn cpu(codec: VideoCodec) -> Result<Box<dyn Backend>> {
    Ok(match codec {
        VideoCodec::H264 => Box::new(crate::h264dec::H264Decoder::new()?),
        VideoCodec::Hevc => Box::new(crate::hevcdec::WithFallback::new(move || {
            library(codec, || Ok(Box::new(nal::Units::new(codec, de265::De265::new()?))))
        })?),
        VideoCodec::Vp9 => Box::new(crate::vp9dec::Vp9Decoder::new()),
        VideoCodec::Av1 => Box::new(crate::av1dec::Av1Decoder::new()),
        VideoCodec::Vp8 => Box::new(crate::vp8dec::Vp8Decoder::new()?),
        VideoCodec::Mpeg2 => Box::new(crate::mpeg2dec::Mpeg2Decoder::new()?),
        VideoCodec::ProRes => Box::new(crate::prores::ProResDecoder::new()),
    })
}

/// A decoder from a system library; on Windows, where none is found, the
/// system's own decoder in software.
#[cfg_attr(not(windows), allow(unused_variables))]
fn library(codec: VideoCodec, open: impl FnOnce() -> Result<Box<dyn Backend>>) -> Result<Box<dyn Backend>> {
    #[cfg(windows)]
    return open().or_else(|first| {
        mft::new(codec).map_err(|second| Error::Unsupported(format!("{}; {}", reason(&first), reason(&second))))
    });
    #[cfg(not(windows))]
    open()
}

impl Backend for crate::h264dec::H264Decoder {
    fn configure(&mut self, record: &[u8]) -> Result<()> {
        crate::h264dec::H264Decoder::configure(self, record)
    }
    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        crate::h264dec::H264Decoder::decode(self, data, time)
    }
    fn flush(&mut self) -> Result<()> {
        crate::h264dec::H264Decoder::flush(self)
    }
    fn reset(&mut self) {
        crate::h264dec::H264Decoder::reset(self)
    }
    fn receive(&mut self) -> Option<DecodedFrame> {
        crate::h264dec::H264Decoder::receive(self).map(packed)
    }
    fn set_deinterlace(&mut self, on: bool) {
        crate::h264dec::H264Decoder::set_deinterlace(self, on)
    }
}

impl Backend for crate::vp8dec::Vp8Decoder {
    fn configure(&mut self, _record: &[u8]) -> Result<()> {
        Ok(())
    }
    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        crate::vp8dec::Vp8Decoder::decode(self, data, time)
    }
    fn flush(&mut self) -> Result<()> {
        crate::vp8dec::Vp8Decoder::flush(self)
    }
    fn reset(&mut self) {
        crate::vp8dec::Vp8Decoder::reset(self)
    }
    fn receive(&mut self) -> Option<DecodedFrame> {
        crate::vp8dec::Vp8Decoder::receive(self).map(packed)
    }
}

impl Backend for crate::mpeg2dec::Mpeg2Decoder {
    fn configure(&mut self, record: &[u8]) -> Result<()> {
        crate::mpeg2dec::Mpeg2Decoder::configure(self, record)
    }
    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        crate::mpeg2dec::Mpeg2Decoder::decode(self, data, time)
    }
    fn flush(&mut self) -> Result<()> {
        crate::mpeg2dec::Mpeg2Decoder::flush(self)
    }
    fn reset(&mut self) {
        crate::mpeg2dec::Mpeg2Decoder::reset(self)
    }
    fn receive(&mut self) -> Option<DecodedFrame> {
        crate::mpeg2dec::Mpeg2Decoder::receive(self).map(packed)
    }
    fn set_deinterlace(&mut self, on: bool) {
        crate::mpeg2dec::Mpeg2Decoder::set_deinterlace(self, on)
    }
}

/// A picture of the CPU decoders, whose planes hold the visible picture only, packed.
fn packed(f: crate::h264dec::Frame) -> DecodedFrame {
    let mut frame = DecodedFrame::from_planes(f.data, f.stride, f.rows, f.width, f.height, f.bit_depth, f.time);
    frame.sample_aspect = f.signal.sample_aspect;
    frame.full_range = f.signal.full_range;
    frame.matrix = f.signal.matrix;
    frame.primaries = f.signal.primaries;
    frame.transfer = f.signal.transfer;
    frame.interlaced = f.interlaced;
    frame.top_field_first = f.top_field_first;
    frame
}

/// The reason inside an error, without its kind.
fn reason(err: &Error) -> String {
    match err {
        Error::Unsupported(why) => why.clone(),
        err => err.to_string(),
    }
}

/// Units at most kept while the GPU decoder is on trial.
#[cfg(not(windows))]
const TRIAL_UNITS: usize = 32;

/// What the GPU decoder was given while it has shown nothing, for the CPU
/// decoder to start again from if it fails: units, and `None` for a flush.
#[cfg(not(windows))]
#[derive(Default)]
struct Trial {
    units: Vec<Option<(Vec<u8>, i64)>>,
}

/// Video decoding with the system's GPU decoder, NVDEC or VA-API on Linux
/// and VideoToolbox on macOS, or on the CPU: H.264, HEVC (Main and Main 10),
/// VP9 and AV1, 4:2:0, and VP8, MPEG-1/MPEG-2 and ProRes on the CPU.
/// Interlaced H.264, MPEG-2 and ProRes the CPU decodes come out deinterlaced
/// unless [`set_deinterlace`](Self::set_deinterlace) says otherwise.
///
/// Feed it access units, or VP8, VP9 and AV1 frames as their containers hold
/// them, with [`decode`](Self::decode), then take the pictures that are
/// ready, in display order, with [`receive`](Self::receive) until it
/// returns `None`. Pictures come back in memory: NV12, P010 for more than
/// 8 bits.
///
/// ```no_run
/// # fn run(units: Vec<(Vec<u8>, i64)>) -> telecine::Result<()> {
/// let mut decoder = telecine::VideoDecoder::new(telecine::VideoCodec::H264)?;
/// for (unit, time) in units {
///     decoder.decode(&unit, time)?;
///     while let Some(frame) = decoder.receive() {
///         // Show `frame.luma()` and `frame.chroma()`.
///     }
/// }
/// decoder.flush()?;
/// while let Some(frame) = decoder.receive() {}
/// # Ok(()) }
/// ```
#[cfg(not(windows))]
pub struct VideoDecoder {
    codec: VideoCodec,
    backend: Box<dyn Backend>,
    active: Decoder,
    record: Vec<u8>,
    /// While a GPU decoder under [`Decoder::Auto`] has shown nothing.
    trial: Option<Trial>,
    /// What takes over, in turn, if it fails then.
    next: &'static [Decoder],
    deinterlace: bool,
}

/// A decoded picture in memory: NV12, or P010 when `bit_depth` is above 8.
pub struct DecodedFrame {
    /// Left edge of the visible picture in the planes.
    pub x: u32,
    /// Top edge of the visible picture in the planes.
    pub y: u32,
    /// Visible width, even.
    pub width: u32,
    /// Visible height, even.
    pub height: u32,
    /// The time given with the access unit the picture came in.
    pub time: i64,
    /// Pixel aspect ratio as width:height, `(1, 1)` for square pixels.
    pub sample_aspect: (u32, u32),
    /// Full-range (0-255) samples rather than limited range (16-235).
    pub full_range: bool,
    /// Colour matrix as ITU-T H.273 numbers it: 1 BT.709, 5 and 6 BT.601,
    /// 9 BT.2020, 2 when the stream doesn't say.
    pub matrix: u8,
    /// Colour primaries, H.273 numbers: 1 BT.709, 9 BT.2020, 2 unsaid.
    pub primaries: u8,
    /// Transfer characteristics, H.273 numbers: 1 BT.709, 16 PQ (HDR10),
    /// 18 HLG, 2 unsaid.
    pub transfer: u8,
    /// Bits per sample: 8, or 10.
    pub bit_depth: u8,
    /// The picture is two fields from different times woven together, as
    /// coded: deinterlacing was turned off.
    pub interlaced: bool,
    /// Of an interlaced picture: the top field is the earlier one.
    pub top_field_first: bool,
    data: Vec<u8>,
    stride: usize,
    /// Rows of the luma plane.
    rows: usize,
}

impl DecodedFrame {
    /// A picture in `data`: `rows` rows of luma, then half as many of
    /// chroma, each `stride` bytes. The colours start unsaid.
    pub(crate) fn from_planes(data: Vec<u8>, stride: usize, rows: usize, width: u32, height: u32, bit_depth: u8, time: i64) -> Self {
        let signal = crate::bitstream::Signal::default();
        Self {
            x: 0,
            y: 0,
            width,
            height,
            time,
            sample_aspect: signal.sample_aspect,
            full_range: signal.full_range,
            matrix: signal.matrix,
            primaries: signal.primaries,
            transfer: signal.transfer,
            bit_depth,
            interlaced: false,
            top_field_first: false,
            data,
            stride,
            rows,
        }
    }

    /// Whether the picture is HDR: PQ or HLG.
    pub fn is_hdr(&self) -> bool {
        matches!(self.transfer, 16 | 18)
    }

    /// Bytes from one row to the next, in both planes.
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// The luma plane: rows of [`stride`](Self::stride) bytes, one byte a
    /// sample, or for P010 two, little-endian, the value in the top bits.
    pub fn luma(&self) -> &[u8] {
        &self.data[..self.stride * self.rows]
    }

    /// The chroma plane: half as many rows as the luma, each U and V
    /// interleaved, a sample for every two pixels across.
    pub fn chroma(&self) -> &[u8] {
        &self.data[self.stride * self.rows..]
    }
}

#[cfg(not(windows))]
impl VideoDecoder {
    /// A decoder for `codec`: the GPU's, or the CPU's where the GPU has none.
    pub fn new(codec: VideoCodec) -> Result<Self> {
        Self::with_decoder(codec, Decoder::Auto)
    }

    /// A decoder for `codec` of the kind `decoder` asks for.
    pub fn with_decoder(codec: VideoCodec, decoder: Decoder) -> Result<Self> {
        let new = |backend, active, next: &'static [Decoder]| {
            let trial = (!next.is_empty()).then(Trial::default);
            Self { codec, backend, active, record: Vec::new(), trial, next, deinterlace: true }
        };
        if decoder != Decoder::Auto {
            return Ok(new(decoder.open(codec)?, decoder, &[]));
        }
        let mut reasons = Vec::new();
        for (i, &kind) in Decoder::ORDER.iter().enumerate() {
            match kind.open(codec) {
                Ok(backend) => return Ok(new(backend, kind, &Decoder::ORDER[i + 1..])),
                Err(err) => reasons.push(kind.failed(&err)),
            }
        }
        // The CPU's reason first.
        reasons.rotate_right(1);
        Err(Error::Unsupported(reasons.join("; ")))
    }

    /// The decoder in use: one of the GPU's or the CPU's.
    pub fn decoder(&self) -> Decoder {
        self.active
    }

    /// Whether interlaced H.264, MPEG-2 and ProRes pictures come out
    /// deinterlaced, one picture a frame (the default), or as their two
    /// fields woven together, marked [`interlaced`](DecodedFrame::interlaced).
    pub fn set_deinterlace(&mut self, on: bool) {
        self.deinterlace = on;
        self.backend.set_deinterlace(on);
    }

    /// Takes the decoder configuration record from the container (`avcC`,
    /// `hvcC` or `av1C`): its parameter sets, and for H.264 and HEVC from
    /// then on access units come with length prefixes instead of start
    /// codes. For MPEG-2 the record is the sequence header the container
    /// keeps apart. VP8, VP9 and ProRes need none; their records are ignored.
    pub fn configure(&mut self, record: &[u8]) -> Result<()> {
        self.record = record.to_vec();
        match self.backend.configure(record) {
            Err(err) if self.trial.is_some() => self.fall_back(err),
            result => result,
        }
    }

    /// Decodes one access unit: Annex B, or length-prefixed after
    /// [`configure`](Self::configure). `time` comes back with its picture.
    /// Decoding starts at a keyframe, after a [`reset`](Self::reset) too.
    pub fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        if let Some(trial) = &mut self.trial {
            trial.units.push(Some((data.to_vec(), time)));
            if trial.units.len() > TRIAL_UNITS {
                self.trial = None;
            }
        }
        match self.backend.decode(data, time) {
            Err(err) if self.trial.is_some() => self.fall_back(err),
            result => result,
        }
    }

    /// Ends the stream: every picture still held becomes ready.
    pub fn flush(&mut self) -> Result<()> {
        if let Some(trial) = &mut self.trial {
            trial.units.push(None);
        }
        match self.backend.flush() {
            Err(err) if self.trial.is_some() => self.fall_back(err),
            result => result,
        }
    }

    /// Forgets every picture, for a seek or a switch to another stream.
    /// Parameter sets and the configuration stay; decoding starts again at
    /// the next keyframe.
    pub fn reset(&mut self) {
        self.backend.reset();
        if let Some(trial) = &mut self.trial {
            trial.units.clear();
        }
    }

    /// The next picture in display order, if one is ready.
    pub fn receive(&mut self) -> Option<DecodedFrame> {
        let frame = self.backend.receive();
        if frame.is_some() {
            self.trial = None;
        }
        frame
    }

    /// A GPU decoder turned the stream down before its first picture: the
    /// next decoder takes over from where it started, the CPU's last.
    fn fall_back(&mut self, first: Error) -> Result<()> {
        let trial = self.trial.take().unwrap_or_default();
        let mut reasons = vec![self.active.failed(&first)];
        while let Some((&kind, rest)) = self.next.split_first() {
            self.next = rest;
            let mut backend = match kind.open(self.codec) {
                Ok(backend) => backend,
                Err(err) => {
                    reasons.push(kind.failed(&err));
                    continue;
                }
            };
            backend.set_deinterlace(self.deinterlace);
            let replayed = (|| {
                if !self.record.is_empty() {
                    backend.configure(&self.record)?;
                }
                for unit in &trial.units {
                    match unit {
                        Some((data, time)) => backend.decode(data, *time)?,
                        None => backend.flush()?,
                    }
                }
                Ok(())
            })();
            match replayed {
                Err(err) if !rest.is_empty() => reasons.push(kind.failed(&err)),
                // The last takes over whatever happens.
                result => {
                    self.backend = backend;
                    self.active = kind;
                    if !rest.is_empty() {
                        self.trial = Some(trial);
                    }
                    return result;
                }
            }
        }
        Err(Error::Unsupported(reasons.join("; ")))
    }
}

/// Turns decoded pictures into BGRA bytes, scaled, for showing and
/// thumbnails.
#[cfg(not(windows))]
#[derive(Default)]
pub struct FrameReader {
    bgra: Vec<u8>,
    scaled: Vec<u8>,
}

#[cfg(not(windows))]
impl FrameReader {
    /// A reader with nothing allocated yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// The frame's visible picture as BGRA rows of `width` x `height`
    /// pixels, its own size where either is 0, scaled by averaging. Alpha
    /// is 255. HDR comes out tone mapped to SDR.
    pub fn bgra(&mut self, frame: &DecodedFrame, width: u32, height: u32) -> Result<&[u8]> {
        if frame.width == 0 || frame.height == 0 {
            return Err(Error::Unsupported("the frame is empty".into()));
        }
        let (w, h) = if width == 0 || height == 0 { (frame.width, frame.height) } else { (width, height) };
        let nv12 = nv12(frame);
        // Scaled to even sizes, then cut to the odd ones.
        let (even_w, even_h) = (w.next_multiple_of(2), h.next_multiple_of(2));
        let scaled = if (even_w, even_h) == (frame.width, frame.height) {
            &*nv12
        } else {
            scale_nv12_into(&nv12, (frame.width, frame.height), (even_w, even_h), &mut self.scaled);
            self.scaled.as_slice()
        };
        // Tone mapping leaves BT.709 behind it.
        let (matrix, full_range) = if frame.is_hdr() { (1, false) } else { (frame.matrix, frame.full_range) };
        nv12_to_bgra(scaled, even_w as usize, (w as usize, h as usize), matrix, full_range, &mut self.bgra);
        Ok(&self.bgra)
    }
}

/// A frame's visible area as tight 8-bit NV12; HDR is tone mapped to BT.709.
pub(crate) fn nv12(frame: &DecodedFrame) -> Cow<'_, [u8]> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let (x, y, stride) = (frame.x as usize, frame.y as usize, frame.stride);
    let (luma, chroma) = (frame.luma(), frame.chroma());
    if frame.bit_depth <= 8 {
        if (x, y, stride, frame.rows) == (0, 0, w, h) {
            return Cow::Borrowed(&frame.data);
        }
        let mut out = Vec::with_capacity(w * h * 3 / 2);
        for row in 0..h {
            out.extend_from_slice(&luma[(y + row) * stride + x..][..w]);
        }
        for row in 0..h / 2 {
            out.extend_from_slice(&chroma[(y / 2 + row) * stride + (x & !1)..][..w]);
        }
        return Cow::Owned(out);
    }
    let mut wide: Vec<u16> = Vec::with_capacity(w * h * 3 / 2);
    let samples = |row: &[u8]| row[..w * 2].as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect::<Vec<_>>();
    for row in 0..h {
        wide.extend(samples(&luma[(y + row) * stride + x * 2..]));
    }
    for row in 0..h / 2 {
        wide.extend(samples(&chroma[(y / 2 + row) * stride + (x & !1) * 2..]));
    }
    Cow::Owned(if frame.is_hdr() {
        tone_map(&wide, w, h, frame.transfer == 18, frame.full_range)
    } else {
        // P010 keeps its 10 bits at the top of each 16.
        wide.iter().map(|v| (v >> 8) as u8).collect()
    })
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::{Demuxer, TrackKind};

    /// Every picture of the video in `path`, through the CPU decoder, as
    /// (time, frame), with `each` called on the decoder before each unit.
    fn decode_file(path: &std::path::Path, each: impl FnMut(usize, &mut VideoDecoder)) -> Vec<DecodedFrame> {
        decode_with(path, Decoder::Cpu, each)
    }

    /// As [`decode_file`], through `kind`.
    fn decode_with(path: &std::path::Path, kind: Decoder, mut each: impl FnMut(usize, &mut VideoDecoder)) -> Vec<DecodedFrame> {
        let file = std::fs::File::open(path).unwrap();
        let mut demuxer = Demuxer::new(std::io::BufReader::new(file)).unwrap();
        let track = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).unwrap().clone();
        let TrackKind::Video { codec, .. } = track.kind else { unreachable!() };
        let mut decoder = VideoDecoder::with_decoder(codec, kind).unwrap();
        if !track.config.is_empty() {
            decoder.configure(&track.config).unwrap();
        }
        let mut frames = Vec::new();
        let mut index = 0;
        while let Some(packet) = demuxer.read().unwrap() {
            if packet.track != track.id {
                continue;
            }
            each(index, &mut decoder);
            index += 1;
            decoder.decode(&packet.data, packet.pts).unwrap();
            while let Some(frame) = decoder.receive() {
                frames.push(frame);
            }
        }
        decoder.flush().unwrap();
        while let Some(frame) = decoder.receive() {
            frames.push(frame);
        }
        frames
    }

    fn dir() -> std::path::PathBuf {
        std::path::PathBuf::from(std::env::var("TC_LINDEC_DIR").unwrap())
    }

    #[test]
    fn decodes_vp8_on_the_cpu() {
        let packets = crate::webp::vp8::tests::ivf(crate::vp8dec::tests::CLIP);
        let mut decoder = VideoDecoder::new(VideoCodec::Vp8).unwrap();
        assert_eq!(decoder.decoder(), Decoder::Cpu);
        let mut frames = Vec::new();
        for (i, packet) in packets.iter().enumerate() {
            decoder.decode(packet, i as i64).unwrap();
            frames.extend(std::iter::from_fn(|| decoder.receive()));
        }
        decoder.flush().unwrap();
        frames.extend(std::iter::from_fn(|| decoder.receive()));
        assert_eq!(frames.len(), packets.len() - 1);
        assert_eq!((frames[0].width, frames[0].height, frames[0].matrix), (72, 46, 6));
    }

    /// Decodes the streams in TC_LINDEC_DIR and compares every picture with
    /// the NV12 or P010 next to each, from a reference decoder.
    #[test]
    #[ignore = "needs the codec libraries and TC_LINDEC_DIR"]
    fn matches_reference() {
        let files = [
            ("h264base.mp4", "h264base.nv12", true),
            ("h264.mp4", "h264.nv12", true),
            ("h264.ts", "h264.nv12", true),
            ("hevc8.mp4", "hevc8.nv12", true),
            ("hevc8.ts", "hevc8.nv12", true),
            ("hevc10.mp4", "hevc10.p010", true),
            ("hevcpq.mp4", "hevcpq.p010", true),
            ("vp9.webm", "vp9.nv12", true),
            ("vp9_10.webm", "vp9_10.p010", true),
            ("av1.mp4", "av1.nv12", true),
            ("av1_10.webm", "av1_10.p010", true),
        ];
        for (name, reference, exact) in files {
            let reference = std::fs::read(dir().join(reference)).unwrap();
            let frames = decode_file(&dir().join(name), |_, _| {});
            let first = &frames[0];
            let size = first.luma().len() + first.chroma().len();
            let (mut differing, mut worst, mut total) = (0, 0, 0u64);
            for (frame, expected) in frames.iter().zip(reference.chunks_exact(size)) {
                let got = frame.luma().iter().chain(frame.chroma());
                let diffs = got.zip(expected).map(|(a, b)| a.abs_diff(*b));
                let (most, sum) = diffs.fold((0, 0u64), |(m, s), d| (m.max(d), s + d as u64));
                differing += (most > 0) as usize;
                worst = worst.max(most);
                total += sum;
            }
            let mean = total as f64 / (frames.len() * size) as f64;
            eprintln!(
                "{name}: {}x{} {}-bit, {} of {} frames, {differing} differ (worst byte by {worst}, mean {mean:.4}), matrix {} transfer {}",
                first.width,
                first.height,
                first.bit_depth,
                frames.len(),
                reference.len() / size,
                first.matrix,
                first.transfer
            );
            assert_eq!(frames.len(), reference.len() / size, "{name}");
            assert!(frames.windows(2).all(|w| w[1].time > w[0].time), "{name}: times out of order");
            if exact {
                assert_eq!(differing, 0, "{name}");
            } else {
                assert!(mean < 0.5, "{name}");
            }
        }
    }

    /// Colours come from the stream: AV1's sequence header, the H.264 and
    /// HEVC VUI.
    #[test]
    #[ignore = "needs the codec libraries and TC_LINDEC_DIR"]
    fn reads_colours() {
        for (name, full_range, matrix, primaries, transfer) in [("av1full.mp4", true, 1, 1, 1), ("hevcpq.mp4", false, 9, 9, 16), ("h264full.mp4", true, 6, 6, 6)] {
            let frame = &decode_file(&dir().join(name), |_, _| {})[0];
            let got = (frame.full_range, frame.matrix, frame.primaries, frame.transfer);
            eprintln!("{name}: {got:?}");
            assert_eq!(got, (full_range, matrix, primaries, transfer), "{name}");
        }
    }

    /// A reset drops what's held and starts again at the next keyframe:
    /// the pictures are the whole decode's up to the reset, then from a
    /// later keyframe on.
    #[test]
    #[ignore = "needs the codec libraries and TC_LINDEC_DIR"]
    fn resets_to_a_keyframe() {
        for name in ["h264.mp4", "h264.ts", "hevc8.mp4", "vp9.webm", "av1.mp4"] {
            let times = |frames: Vec<DecodedFrame>| frames.iter().map(|f| f.time).collect::<Vec<_>>();
            let all = times(decode_file(&dir().join(name), |_, _| {}));
            let at = 20;
            let seeked = times(decode_file(&dir().join(name), |i, decoder| {
                if i == at {
                    decoder.reset();
                }
            }));
            let kept = seeked.iter().zip(&all).take_while(|(a, b)| a == b).count();
            let rest = seeked.len() - kept;
            eprintln!("{name}: {} frames, {} with a reset at unit {at}: {kept} before it, {rest} after", all.len(), seeked.len());
            assert!(seeked.len() < all.len() && rest > 0);
            assert_eq!(seeked[kept..], all[all.len() - rest..]);
        }
    }

    /// BGRA at the picture's size, against `h264.bgra` from a reference
    /// converter that takes the nearest chroma sample too, and scaled; a PQ
    /// picture comes out tone mapped near another converter's SDR,
    /// `hevcpq.sdr.nv12`.
    #[test]
    #[ignore = "needs the codec libraries and TC_LINDEC_DIR"]
    fn reads_bgra() {
        let frames = decode_file(&dir().join("h264.mp4"), |_, _| {});
        let mut reader = FrameReader::new();
        let full = reader.bgra(&frames[0], 0, 0).unwrap().to_vec();
        assert_eq!(full.len(), 640 * 360 * 4);
        let reference = std::fs::read(dir().join("h264.bgra")).unwrap();
        let worst = full.iter().zip(&reference).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        let mean = full.iter().zip(&reference).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / full.len() as f64;
        eprintln!("bgra against the reference: worst {worst}, mean {mean:.3}");
        assert!(worst <= 3);
        let small = reader.bgra(&frames[0], 161, 91).unwrap();
        assert_eq!(small.len(), 161 * 91 * 4);
        assert!(small.chunks(4).all(|p| p[3] == 255));
        let big = reader.bgra(&frames[0], 1281, 721).unwrap();
        assert_eq!(big.len(), 1281 * 721 * 4);

        let frames = decode_file(&dir().join("hevcpq.mp4"), |_, _| {});
        let frame = &frames[0];
        assert!(frame.is_hdr() && frame.bit_depth == 10);
        let (w, h) = (frame.width as usize, frame.height as usize);
        let mapped = nv12(frame);
        let reference = std::fs::read(dir().join("hevcpq.sdr.nv12")).unwrap();
        let mean = mapped.iter().zip(&reference[..w * h * 3 / 2]).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / mapped.len() as f64;
        eprintln!("PQ tone mapped against the reference: mean difference {mean:.2}");
        assert!(mean < 20.0);
        let bgra = reader.bgra(frame, 320, 180).unwrap();
        assert_eq!(bgra.len(), 320 * 180 * 4);
    }

    /// A GPU decoder that turns the stream down on its third unit.
    struct Refusing(usize);

    impl Backend for Refusing {
        fn configure(&mut self, _: &[u8]) -> Result<()> {
            Ok(())
        }
        fn decode(&mut self, _: &[u8], _: i64) -> Result<()> {
            self.0 += 1;
            if self.0 == 3 { Err(Error::Unsupported("refused".into())) } else { Ok(()) }
        }
        fn flush(&mut self) -> Result<()> {
            Ok(())
        }
        fn reset(&mut self) {}
        fn receive(&mut self) -> Option<DecodedFrame> {
            None
        }
    }

    /// When the GPU decoder fails before its first picture, the CPU's
    /// starts from the beginning and nothing is lost.
    #[test]
    #[ignore = "needs the codec libraries and TC_LINDEC_DIR"]
    fn falls_back_to_the_cpu() {
        let times = |frames: Vec<DecodedFrame>| frames.iter().map(|f| f.time).collect::<Vec<_>>();
        let all = times(decode_file(&dir().join("h264.mp4"), |_, _| {}));
        let fell_back = times(decode_file(&dir().join("h264.mp4"), |i, decoder| {
            if i == 0 {
                decoder.backend = Box::new(Refusing(0));
                decoder.active = Decoder::VaApi;
                decoder.trial = Some(Trial::default());
                decoder.next = &[Decoder::Cpu];
            }
        }));
        assert_eq!(fell_back, all);
    }

    /// Without NVIDIA's driver NVDEC turns down with `Unsupported`, and
    /// `Auto` goes on to the next decoder.
    #[test]
    fn nvdec_turns_down_without_the_driver() {
        // SAFETY: Loads the driver library only to see whether it is there.
        if unsafe { libloading::Library::new("libcuda.so.1") }.is_ok() {
            return;
        }
        let Err(Error::Unsupported(why)) = VideoDecoder::with_decoder(VideoCodec::H264, Decoder::Nvdec) else {
            panic!("NVDEC without the driver");
        };
        assert!(why.contains("libcuda"), "{why}");
        match VideoDecoder::new(VideoCodec::Hevc) {
            Ok(decoder) => assert_ne!(decoder.decoder(), Decoder::Nvdec),
            Err(Error::Unsupported(why)) => assert!(why.contains("NVDEC: no NVIDIA driver") && why.contains("VA-API: "), "{why}"),
            Err(err) => panic!("{err}"),
        }
    }

    // TC_LINDEC_DIR=<dir> cargo test --lib --no-default-features --features opus nvdec -- --ignored --nocapture
    /// NVDEC decodes the streams in TC_LINDEC_DIR exactly as the reference
    /// decoder whose NV12 or P010 is next to each: H.264 with B-frames,
    /// HEVC 8 and 10-bit, VP9 and AV1, 8 and 10-bit.
    #[test]
    #[ignore = "needs an NVIDIA GPU and TC_LINDEC_DIR"]
    fn nvdec_matches_reference() {
        let files = [
            ("h264base.mp4", "h264base.nv12"),
            ("h264.mp4", "h264.nv12"),
            ("h264.ts", "h264.nv12"),
            ("hevc8.mp4", "hevc8.nv12"),
            ("hevc8.ts", "hevc8.nv12"),
            ("hevc10.mp4", "hevc10.p010"),
            ("hevcpq.mp4", "hevcpq.p010"),
            ("vp9.webm", "vp9.nv12"),
            ("vp9_10.webm", "vp9_10.p010"),
            ("av1.mp4", "av1.nv12"),
            ("av1_10.webm", "av1_10.p010"),
        ];
        for (name, reference) in files {
            let reference = std::fs::read(dir().join(reference)).unwrap();
            let mut active = Decoder::Auto;
            let frames = decode_with(&dir().join(name), Decoder::Nvdec, |_, decoder| active = decoder.decoder());
            assert_eq!(active, Decoder::Nvdec);
            let first = &frames[0];
            let size = first.luma().len() + first.chroma().len();
            let differing = frames.iter().zip(reference.chunks_exact(size)).filter(|(f, r)| [f.luma(), f.chroma()].concat() != *r).count();
            eprintln!(
                "{name}: {}x{} {}-bit, {} of {} frames, {differing} differ, matrix {} transfer {}",
                first.width,
                first.height,
                first.bit_depth,
                frames.len(),
                reference.len() / size,
                first.matrix,
                first.transfer
            );
            assert_eq!(frames.len(), reference.len() / size, "{name}");
            assert!(frames.windows(2).all(|w| w[1].time > w[0].time), "{name}: times out of order");
            assert_eq!(differing, 0, "{name}");
        }
    }

    /// NVDEC's colours, resets, and a stream that changes size: TC_LINDEC_DIR's
    /// `sizes.ts` is `h264.ts` then 1280x720 H.264 whose frames are `big.nv12`.
    #[test]
    #[ignore = "needs an NVIDIA GPU and TC_LINDEC_DIR"]
    fn nvdec_follows_the_stream() {
        for (name, full_range, matrix, primaries, transfer) in [("av1full.mp4", true, 1, 1, 1), ("hevcpq.mp4", false, 9, 9, 16), ("h264full.mp4", true, 6, 6, 6)] {
            let frame = &decode_with(&dir().join(name), Decoder::Nvdec, |_, _| {})[0];
            let got = (frame.full_range, frame.matrix, frame.primaries, frame.transfer);
            assert_eq!(got, (full_range, matrix, primaries, transfer), "{name}");
        }
        for name in ["h264.mp4", "h264.ts", "hevc8.mp4", "vp9.webm", "av1.mp4"] {
            let times = |frames: Vec<DecodedFrame>| frames.iter().map(|f| f.time).collect::<Vec<_>>();
            let all = times(decode_with(&dir().join(name), Decoder::Nvdec, |_, _| {}));
            let seeked = times(decode_with(&dir().join(name), Decoder::Nvdec, |i, decoder| {
                if i == 20 {
                    decoder.reset();
                }
            }));
            let kept = seeked.iter().zip(&all).take_while(|(a, b)| a == b).count();
            let rest = seeked.len() - kept;
            eprintln!("{name}: {} frames, {} with a reset: {kept} before it, {rest} after", all.len(), seeked.len());
            assert!(seeked.len() < all.len() && rest > 0, "{name}");
            assert_eq!(seeked[kept..], all[all.len() - rest..], "{name}");
        }
        let frames = decode_with(&dir().join("sizes.ts"), Decoder::Nvdec, |_, _| {});
        let reference = [std::fs::read(dir().join("h264.nv12")).unwrap(), std::fs::read(dir().join("big.nv12")).unwrap()];
        let small = reference[0].as_chunks::<{ 640 * 360 * 3 / 2 }>().0.iter().map(|f| f.as_slice());
        let expected: Vec<&[u8]> = small.chain(reference[1].as_chunks::<{ 1280 * 720 * 3 / 2 }>().0.iter().map(|f| f.as_slice())).collect();
        let differing = frames.iter().zip(&expected).filter(|(f, r)| [f.luma(), f.chroma()].concat() != **r).count();
        eprintln!("sizes.ts: {} of {} frames, {differing} differ", frames.len(), expected.len());
        assert_eq!((frames.len(), differing), (expected.len(), 0));
    }

    /// Decodes TC_LINDEC_DIR's `live1080.ts`, 1080p60 H.264, and turns each
    /// picture into BGRA at 1280x720, as a player does.
    #[test]
    #[ignore = "needs the codec libraries and TC_LINDEC_DIR"]
    fn decodes_1080p60_in_real_time() {
        let mut reader = FrameReader::new();
        let mut bytes = 0;
        let mut convert = std::time::Duration::ZERO;
        let started = std::time::Instant::now();
        let frames = decode_file(&dir().join("live1080.ts"), |_, _| {});
        let decoded = started.elapsed();
        for frame in &frames {
            let at = std::time::Instant::now();
            bytes += reader.bgra(frame, 1280, 720).unwrap().len();
            convert += at.elapsed();
        }
        let fps = |d: std::time::Duration| frames.len() as f64 / d.as_secs_f64();
        eprintln!(
            "{} frames: decoding {:.0} fps, BGRA at 1280x720 {:.0} fps, both {:.0} fps",
            frames.len(),
            fps(decoded),
            fps(convert),
            fps(decoded + convert)
        );
        assert_eq!(bytes, frames.len() * 1280 * 720 * 4);
        assert!(fps(decoded + convert) > 60.0);
    }
}
