//! HEVC, VP9 and AV1 on the CPU with the decoders Windows has, Media
//! Foundation transforms: those built in and those the Store's video
//! extensions add. Given no D3D device, they decode in software into memory.

use std::collections::VecDeque;
use std::mem::ManuallyDrop;

use windows::core::GUID;
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::CoTaskMemFree;

use super::nal::{NalDecoder, Units};
use super::{Backend, DecodedFrame};
use crate::bitstream::Signal;
use crate::error::{Context, Error, Result};
use crate::{av1, hevc, vp9, VideoCodec};

/// A software decoder of the system's for `codec`.
pub(super) fn new(codec: VideoCodec) -> Result<Box<dyn Backend>> {
    Ok(match codec {
        VideoCodec::Hevc => Box::new(Units::new(codec, Mft::new(codec)?)),
        _ => Box::new(Mft::new(codec)?),
    })
}

/// The input subtype for `codec` and what adds a decoder for it.
fn subtype(codec: VideoCodec) -> Result<(GUID, &'static str)> {
    match codec {
        VideoCodec::Hevc => Ok((MFVideoFormat_HEVC, "the HEVC Video Extensions")),
        VideoCodec::Vp9 => Ok((MFVideoFormat_VP90, "the VP9 Video Extensions")),
        VideoCodec::Av1 => Ok((MFVideoFormat_AV1, "the AV1 Video Extension")),
        _ => Err(Error::Unsupported(format!("no software decoder of the system's is used for {codec:?}"))),
    }
}

/// The system's software decoders for `subtype`, best first.
pub(crate) fn decoders(subtype: GUID) -> Vec<IMFActivate> {
    let input = MFT_REGISTER_TYPE_INFO { guidMajorType: MFMediaType_Video, guidSubtype: subtype };
    let flags = MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_LOCALMFT | MFT_ENUM_FLAG_SORTANDFILTER;
    let (mut list, mut count) = (std::ptr::null_mut(), 0u32);
    // SAFETY: The list is the system's, its entries taken before it is freed.
    unsafe {
        if MFTEnumEx(MFT_CATEGORY_VIDEO_DECODER, flags, Some(&input), None, &mut list, &mut count).is_err() || list.is_null() {
            return Vec::new();
        }
        let found = std::slice::from_raw_parts_mut(list, count as usize).iter_mut().filter_map(Option::take).collect();
        CoTaskMemFree(Some(list.cast_const().cast()));
        found
    }
}

/// What a keyframe says about the pictures that follow it.
#[derive(Clone, Copy, PartialEq)]
struct Format {
    width: u32,
    height: u32,
    depth: u8,
    signal: Signal,
}

/// The decoder's output type, as set.
struct Output {
    /// P010 rather than NV12.
    wide: bool,
    /// Rows of luma in its buffers.
    rows: u32,
    /// The visible area: left, top, width and height.
    area: (u32, u32, u32, u32),
    /// Bytes from one row to the next, when the type says.
    stride: Option<usize>,
    /// The decoder hands out its own samples.
    provides: bool,
    /// Bytes a sample of ours needs.
    size: u32,
}

/// One system decoder. Made at the first keyframe, when the size is known.
pub(super) struct Mft {
    codec: VideoCodec,
    subtype: GUID,
    missing: &'static str,
    transform: Option<(IMFActivate, IMFTransform)>,
    output: Option<Output>,
    /// Waiting for a keyframe, after the start or a reset.
    waiting: bool,
    format: Option<Format>,
    /// AV1's sequence header OBU as last seen, for a keyframe without one.
    sequence: Option<(av1::Sequence, Vec<u8>)>,
    ready: VecDeque<DecodedFrame>,
}

// SAFETY: The transform is free-threaded and only used through `&mut self`.
unsafe impl Send for Mft {}

impl Mft {
    fn new(codec: VideoCodec) -> Result<Self> {
        let (subtype, adds) = subtype(codec)?;
        crate::mf::startup()?;
        crate::mf::com_any();
        let missing = match codec {
            VideoCodec::Hevc => "Windows has no HEVC decoder",
            VideoCodec::Vp9 => "Windows has no VP9 decoder",
            _ => "Windows has no AV1 decoder",
        };
        if decoders(subtype).is_empty() {
            return Err(Error::Unsupported(format!("{missing} ({adds} add one)")));
        }
        Ok(Self {
            codec,
            subtype,
            missing,
            transform: None,
            output: None,
            waiting: true,
            format: None,
            sequence: None,
            ready: VecDeque::new(),
        })
    }

    /// Makes the decoder for `format` unless the one there takes it.
    fn open(&mut self, format: Format) -> Result<()> {
        let same = |f: Format| (f.width, f.height, f.depth) == (format.width, format.height, format.depth);
        if self.transform.is_some() && self.format.is_some_and(same) {
            self.format = Some(format);
            return Ok(());
        }
        self.close();
        self.format = Some(format);
        crate::mf::com_any();
        let mut reasons = Vec::new();
        for activate in decoders(self.subtype) {
            // SAFETY: Object creation and type setup on a new transform.
            let made = unsafe {
                (|| -> windows::core::Result<IMFTransform> {
                    let transform: IMFTransform = activate.ActivateObject()?;
                    let input = MFCreateMediaType()?;
                    input.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
                    input.SetGUID(&MF_MT_SUBTYPE, &self.subtype)?;
                    input.SetUINT64(&MF_MT_FRAME_SIZE, (format.width as u64) << 32 | format.height as u64)?;
                    input.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)?;
                    transform.SetInputType(0, &input, 0)?;
                    Ok(transform)
                })()
            };
            match made {
                Ok(transform) => {
                    self.transform = Some((activate, transform));
                    // Some decoders offer an output type only once they have data.
                    let _ = self.set_output();
                    let (_, transform) = self.transform.as_ref().unwrap_or_else(|| unreachable!());
                    // SAFETY: Plain messages to a live transform.
                    unsafe {
                        let _ = transform.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
                        let _ = transform.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
                    }
                    return Ok(());
                }
                Err(err) => {
                    // SAFETY: Releases what the activation made.
                    let _ = unsafe { activate.ShutdownObject() };
                    reasons.push(err.message());
                }
            }
        }
        let why = if reasons.is_empty() { self.missing.to_string() } else { reasons.join("; ") };
        Err(Error::Unsupported(format!("the system's {:?} decoder didn't start: {why}", self.codec)))
    }

    fn close(&mut self) {
        if let Some((activate, _)) = self.transform.take() {
            // SAFETY: The transform is done with.
            let _ = unsafe { activate.ShutdownObject() };
        }
        self.output = None;
    }

    /// Sets NV12 output, or P010 for more than 8 bits, and notes its layout.
    fn set_output(&mut self) -> Result<()> {
        let (_, transform) = self.transform.as_ref().ok_or(Error::Unsupported("no decoder".into()))?;
        let wide = self.format.is_some_and(|f| f.depth > 8);
        // SAFETY: Type queries on a live transform.
        unsafe {
            let mut chosen = None;
            let mut index = 0;
            while let Ok(kind) = transform.GetOutputAvailableType(0, index) {
                index += 1;
                let subtype = kind.GetGUID(&MF_MT_SUBTYPE).unwrap_or_default();
                let fits = |want: bool| subtype == if want { MFVideoFormat_P010 } else { MFVideoFormat_NV12 };
                if fits(wide) {
                    chosen = Some(kind);
                    break;
                }
                if chosen.is_none() && fits(!wide) {
                    chosen = Some(kind);
                }
            }
            let kind = chosen.ok_or(Error::Unsupported("the system's decoder offers neither NV12 nor P010".into()))?;
            transform.SetOutputType(0, &kind, 0).context("Setting the video decoder's output")?;
            let kind = transform.GetOutputCurrentType(0).unwrap_or(kind);
            let size = kind.GetUINT64(&MF_MT_FRAME_SIZE).unwrap_or(0);
            let (width, height) = ((size >> 32) as u32, size as u32);
            let mut area = MFVideoArea::default();
            let visible = [MF_MT_MINIMUM_DISPLAY_APERTURE, MF_MT_GEOMETRIC_APERTURE].iter().any(|key| {
                let blob = std::slice::from_raw_parts_mut((&raw mut area).cast::<u8>(), size_of::<MFVideoArea>());
                kind.GetBlob(key, blob, None).is_ok() && area.Area.cx > 0 && area.Area.cy > 0
            });
            let area = if visible {
                let (x, y) = (area.OffsetX.value.max(0) as u32, area.OffsetY.value.max(0) as u32);
                (x, y, (area.Area.cx as u32).min(width.saturating_sub(x)), (area.Area.cy as u32).min(height.saturating_sub(y)))
            } else {
                (0, 0, width, height)
            };
            let stride =
                kind.GetUINT32(&MF_MT_DEFAULT_STRIDE).ok().map(|s| (s as i32).unsigned_abs() as usize).filter(|&s| s > 0);
            let info = transform.GetOutputStreamInfo(0)?;
            self.output = Some(Output {
                wide: kind.GetGUID(&MF_MT_SUBTYPE).unwrap_or_default() == MFVideoFormat_P010,
                rows: height,
                area,
                stride,
                provides: info.dwFlags
                    & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0) as u32
                    != 0,
                size: info.cbSize.max(width * height * 3),
            });
        }
        Ok(())
    }

    /// Hands one unit over, taking out what is ready when the decoder is full.
    fn input(&mut self, data: &[u8], time: i64) -> Result<()> {
        let Some((_, transform)) = &self.transform else { return Ok(()) };
        // SAFETY: A new sample whose buffer is written within its length.
        let sample = unsafe {
            let buffer = MFCreateMemoryBuffer(data.len() as u32)?;
            let mut at = std::ptr::null_mut();
            buffer.Lock(&mut at, None, None)?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), at, data.len());
            buffer.Unlock()?;
            buffer.SetCurrentLength(data.len() as u32)?;
            let sample = MFCreateSample()?;
            sample.AddBuffer(&buffer)?;
            sample.SetSampleTime(time)?;
            sample
        };
        let transform = transform.clone();
        for _ in 0..1000 {
            // SAFETY: A live transform and sample.
            match unsafe { transform.ProcessInput(0, &sample, 0) } {
                Ok(()) => return self.pull(),
                Err(err) if err.code() == MF_E_NOTACCEPTING => self.pull()?,
                Err(err) => return Err(Error::Windows { context: "Decoding video", source: err }),
            }
        }
        Err(Error::Unsupported("the system's video decoder takes no more input".into()))
    }

    /// Takes every picture the decoder has ready.
    fn pull(&mut self) -> Result<()> {
        let Some((_, transform)) = &self.transform else { return Ok(()) };
        let transform = transform.clone();
        let mut changes = 0;
        loop {
            if self.output.is_none() {
                self.set_output()?;
            }
            let Some(output) = &self.output else { unreachable!() };
            // SAFETY: The output buffer array lives through the call; what it
            // holds is taken back out afterwards.
            let (result, sample) = unsafe {
                let own = if output.provides {
                    None
                } else {
                    let sample = MFCreateSample()?;
                    sample.AddBuffer(&MFCreateMemoryBuffer(output.size)?)?;
                    Some(sample)
                };
                let mut buffers = [MFT_OUTPUT_DATA_BUFFER {
                    dwStreamID: 0,
                    pSample: ManuallyDrop::new(own),
                    dwStatus: 0,
                    pEvents: ManuallyDrop::new(None),
                }];
                let mut status = 0;
                let result = transform.ProcessOutput(0, &mut buffers, &mut status);
                let sample = ManuallyDrop::take(&mut buffers[0].pSample);
                ManuallyDrop::drop(&mut buffers[0].pEvents);
                (result, sample)
            };
            match result {
                Ok(()) => {
                    if let Some(sample) = sample
                        && let Some(frame) = self.frame(&sample)?
                    {
                        self.ready.push_back(frame);
                    }
                }
                Err(err) if err.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(()),
                Err(err)
                    if (err.code() == MF_E_TRANSFORM_STREAM_CHANGE || err.code() == MF_E_TRANSFORM_TYPE_NOT_SET)
                        && changes < 4 =>
                {
                    changes += 1;
                    self.output = None;
                }
                Err(err) => return Err(Error::Windows { context: "Decoding video", source: err }),
            }
        }
    }

    /// A decoded sample as a picture.
    fn frame(&self, sample: &IMFSample) -> Result<Option<DecodedFrame>> {
        let Some(output) = &self.output else { return Ok(None) };
        let bytes = if output.wide { 2 } else { 1 };
        let (x, y, width, height) = output.area;
        let format = self.format.unwrap_or(Format { width, height, depth: 8, signal: Signal::default() });
        // SAFETY: Buffers are read within the lengths they report, then unlocked.
        unsafe {
            let time = sample.GetSampleTime().unwrap_or(0);
            let buffer = sample.ConvertToContiguousBuffer()?;
            let rows = output.rows as usize;
            let data = if let Ok(planes) = windows::core::Interface::cast::<IMF2DBuffer2>(&buffer) {
                let (mut first, mut pitch, mut start, mut length) = (std::ptr::null_mut(), 0, std::ptr::null_mut(), 0);
                planes.Lock2DSize(MF2DBuffer_LockFlags_Read, &mut first, &mut pitch, &mut start, &mut length)?;
                let pitch = pitch.max(0) as usize;
                let end = start.add(length as usize);
                let total = pitch * (rows + rows / 2);
                let copied = (pitch > 0 && first.add(total) <= end).then(|| std::slice::from_raw_parts(first, total).to_vec());
                planes.Unlock2D()?;
                copied.map(|data| (data, pitch))
            } else {
                let (mut at, mut length) = (std::ptr::null_mut(), 0);
                buffer.Lock(&mut at, None, Some(&mut length))?;
                let all = std::slice::from_raw_parts(at, length as usize);
                let pitch = output.stride.unwrap_or(((x + width) as usize * bytes).next_multiple_of(2));
                let total = pitch * (rows + rows / 2);
                let copied = all.get(..total).map(|data| (data.to_vec(), pitch));
                buffer.Unlock()?;
                copied
            };
            let Some((data, pitch)) = data else {
                return Err(Error::Unsupported("the system's video decoder gave a short picture".into()));
            };
            let depth = if output.wide { format.depth.max(10) } else { 8 };
            let mut frame = DecodedFrame::from_planes(data, pitch, rows, width & !1, height & !1, depth, time);
            (frame.x, frame.y) = (x, y);
            let s = format.signal;
            (frame.sample_aspect, frame.full_range, frame.matrix, frame.primaries, frame.transfer) =
                (s.sample_aspect, s.full_range, s.matrix, s.primaries, s.transfer);
            Ok(Some(frame))
        }
    }

    /// A VP9 keyframe's format.
    fn vp9_key(data: &[u8]) -> Option<Format> {
        let header = vp9::frames(data).into_iter().find_map(|frame| vp9::Parser::default().parse(frame).filter(|h| h.key))?;
        let matrix = super::vpx::matrix(header.color_space as i32);
        let signal = Signal { full_range: header.full_range, matrix, ..Signal::default() };
        Some(Format { width: header.width, height: header.height, depth: header.bit_depth.max(8), signal })
    }

    /// Notes AV1 sequence headers; with a keyframe, its format.
    fn av1_key(&mut self, data: &[u8]) -> Option<Format> {
        let mut key = false;
        let mut at = 0;
        for obu in av1::obus(data) {
            let end = obu.payload.as_ptr() as usize + obu.payload.len() - data.as_ptr() as usize;
            match obu.kind {
                av1::OBU_SEQUENCE_HEADER => {
                    if let Some(sequence) = av1::Sequence::parse(obu.payload) {
                        self.sequence = Some((sequence, data[at..end].to_vec()));
                    }
                }
                av1::OBU_FRAME | av1::OBU_FRAME_HEADER => {
                    let reduced = self.sequence.as_ref().is_some_and(|(s, _)| s.reduced);
                    let first = obu.payload.first().copied().unwrap_or(0xff);
                    // No shown existing frame, and a frame type of 0.
                    key |= reduced || first & 0xe0 == 0;
                }
                _ => {}
            }
            at = end;
        }
        let (sequence, _) = self.sequence.as_ref().filter(|_| key)?;
        let depth = sequence.bit_depth.max(8);
        Some(Format { width: sequence.max_width, height: sequence.max_height, depth, signal: sequence.signal })
    }
}

impl Backend for Mft {
    fn configure(&mut self, record: &[u8]) -> Result<()> {
        if self.codec == VideoCodec::Av1 {
            // The `av1C` record's OBUs follow its first four bytes.
            self.av1_key(record.get(4..).unwrap_or_default());
        }
        Ok(())
    }

    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        let key = match self.codec {
            VideoCodec::Vp9 => Self::vp9_key(data),
            _ => self.av1_key(data),
        };
        let Some(format) = key.or(if self.waiting { None } else { self.format }) else { return Ok(()) };
        self.waiting = false;
        self.open(format)?;
        // A keyframe without the sequence header gets the last one.
        let has_sequence = self.codec == VideoCodec::Av1 && av1::obus(data).any(|obu| obu.kind == av1::OBU_SEQUENCE_HEADER);
        match &self.sequence {
            Some((_, header)) if key.is_some() && !has_sequence && self.codec == VideoCodec::Av1 => {
                let mut unit = Vec::with_capacity(header.len() + data.len());
                // The temporal delimiter stays first.
                let split = av1::obus(data)
                    .next()
                    .filter(|obu| obu.kind == av1::OBU_TEMPORAL_DELIMITER)
                    .map_or(0, |obu| obu.payload.as_ptr() as usize + obu.payload.len() - data.as_ptr() as usize);
                unit.extend_from_slice(&data[..split]);
                unit.extend_from_slice(header);
                unit.extend_from_slice(&data[split..]);
                self.input(&unit, time)
            }
            _ => self.input(data, time),
        }
    }

    fn flush(&mut self) -> Result<()> {
        let Some((_, transform)) = &self.transform else { return Ok(()) };
        // SAFETY: Plain messages to a live transform.
        unsafe {
            let _ = transform.ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0);
            let _ = transform.ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0);
        }
        let result = self.pull();
        if let Some((_, transform)) = &self.transform {
            // SAFETY: As above.
            let _ = unsafe { transform.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0) };
        }
        result
    }

    fn reset(&mut self) {
        if let Some((_, transform)) = &self.transform {
            // SAFETY: Plain messages to a live transform.
            unsafe {
                let _ = transform.ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0);
                let _ = transform.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
            }
        }
        self.waiting = true;
        self.ready.clear();
    }

    fn receive(&mut self) -> Option<DecodedFrame> {
        self.ready.pop_front()
    }
}

impl NalDecoder for Mft {
    const DECODING_ORDER: bool = false;

    fn decode(&mut self, nals: &[&[u8]], time: i64) -> Result<()> {
        for nal in nals.iter().filter(|nal| hevc::nal_type(nal) == hevc::SPS) {
            if let Some((_, sps)) = hevc::sps(nal) {
                let [left, right, top, bottom] = sps.crop;
                let format = Format {
                    width: sps.width - left - right,
                    height: sps.height - top - bottom,
                    depth: sps.bit_depth_luma as u8,
                    signal: sps.signal,
                };
                self.open(format)?;
            }
        }
        if self.transform.is_none() {
            return Ok(());
        }
        let mut unit = Vec::with_capacity(nals.iter().map(|nal| nal.len() + 4).sum());
        for nal in nals {
            unit.extend_from_slice(&[0, 0, 0, 1]);
            unit.extend_from_slice(nal);
        }
        self.input(&unit, time)
    }

    fn flush(&mut self) -> Result<()> {
        Backend::flush(self)
    }

    fn reset(&mut self) {
        Backend::reset(self);
    }

    fn receive(&mut self) -> Option<DecodedFrame> {
        self.ready.pop_front()
    }
}

impl Drop for Mft {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lists the software decoders the system has for HEVC, VP9 and AV1.
    #[test]
    #[ignore = "lists what this machine has"]
    fn lists_decoders() {
        crate::mf::startup().unwrap();
        crate::mf::com_any();
        for codec in [VideoCodec::Hevc, VideoCodec::Vp9, VideoCodec::Av1] {
            let (subtype, _) = subtype(codec).unwrap();
            for activate in decoders(subtype) {
                // SAFETY: A string the activation object allocates, freed after.
                let name = unsafe {
                    let (mut text, mut length) = (windows::core::PWSTR::null(), 0);
                    activate.GetAllocatedString(&MFT_FRIENDLY_NAME_Attribute, &mut text, &mut length).ok();
                    let name = if text.is_null() { String::new() } else { text.to_string().unwrap_or_default() };
                    CoTaskMemFree(Some(text.0.cast_const().cast()));
                    name
                };
                eprintln!("{codec:?}: {name}");
            }
        }
    }
}
