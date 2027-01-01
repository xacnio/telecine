//! Video decoding through VA-API: H.264 (up to High, 8-bit 4:2:0,
//! progressive), HEVC (Main and Main 10), VP8, VP9 (profiles 0 and 2) and
//! MPEG-2 (4:2:0, interlaced too). The codecs in `hwdec` parse headers, keep
//! the reference pictures and order the output; this side fills VA-API's
//! buffers and reads the pictures back. Interlaced pictures are
//! deinterlaced on the CPU, as the CPU decoders do it.

use std::collections::VecDeque;
use std::ffi::{c_int, c_void};

use super::super::va_ffi::*;
use super::{bytes_of, libraries, params, Display};
use crate::bitstream::Signal;
use crate::deinterlace::{lone_field, progressive};
use crate::error::{Error, Result};
use crate::h264dec::Frame;
use crate::hwdec::{self, Accel, Shown};
use crate::VideoCodec;

/// A decoded picture, copied off the GPU.
pub(crate) struct VaFrame {
    /// Visible width and height, and where that area starts in the planes.
    pub width: u32,
    pub height: u32,
    pub x: u32,
    pub y: u32,
    /// Bytes from one row to the next, in both planes.
    pub stride: usize,
    /// NV12, or P010 when `bit_depth` is 10: the luma plane, then the
    /// interleaved chroma plane of half the rows.
    pub luma: Vec<u8>,
    pub chroma: Vec<u8>,
    pub bit_depth: u8,
    /// The time given with the access unit the picture came in.
    pub time: i64,
    /// Pixel aspect ratio as width:height.
    pub sample_aspect: (u32, u32),
    pub full_range: bool,
    /// Colour description as ITU-T H.273 numbers it.
    pub matrix: u8,
    pub primaries: u8,
    pub transfer: u8,
    /// Two fields from different times woven together.
    pub interlaced: bool,
    pub top_field_first: bool,
    /// The fields decoded: 1 top, 2 bottom, 3 both.
    pub fields: u8,
    /// The surface the picture was decoded to, valid until the next
    /// [`VaDecoder::receive`]; `VA_INVALID_ID` once its surfaces are gone.
    pub surface: u32,
}

/// A picture waiting to be taken: on its surface, or already read when
/// its surfaces had to go.
enum Ready {
    Surface { slot: usize, generation: u64, time: i64, shown: Shown },
    Read(VaFrame),
}

/// Profiles to try for each codec and bit depth, most capable first.
fn profiles(codec: VideoCodec, bit_depth: u8) -> &'static [c_int] {
    match (codec, bit_depth) {
        (VideoCodec::H264, 8) => &[VA_PROFILE_H264_HIGH, VA_PROFILE_H264_MAIN, VA_PROFILE_H264_CONSTRAINED_BASELINE],
        (VideoCodec::Hevc, 8) => &[VA_PROFILE_HEVC_MAIN],
        (VideoCodec::Hevc, 10) => &[VA_PROFILE_HEVC_MAIN10],
        (VideoCodec::Vp9, 8) => &[VA_PROFILE_VP9_PROFILE0],
        (VideoCodec::Vp9, 10) => &[VA_PROFILE_VP9_PROFILE2],
        (VideoCodec::Vp8, 8) => &[VA_PROFILE_VP8_VERSION0_3],
        (VideoCodec::Mpeg2, 8) => &[VA_PROFILE_MPEG2_MAIN, VA_PROFILE_MPEG2_SIMPLE],
        _ => &[],
    }
}

fn name(codec: VideoCodec) -> &'static str {
    match codec {
        VideoCodec::H264 => "H.264",
        VideoCodec::Hevc => "HEVC",
        VideoCodec::Vp9 => "VP9",
        VideoCodec::Av1 => "AV1",
        VideoCodec::Vp8 => "VP8",
        VideoCodec::Mpeg2 => "MPEG-2",
        VideoCodec::ProRes => "ProRes",
        VideoCodec::Mjpeg => "Motion JPEG",
    }
}

/// The device side: config, context and surfaces for one layout, and the
/// pictures waiting for output.
struct Va {
    codec: VideoCodec,
    config: VAConfigID,
    context: VAContextID,
    surfaces: Vec<VASurfaceID>,
    layout: Option<hwdec::Layout>,
    /// Counts surface sets, so output never points into a set that's gone.
    generation: u64,
    ready: VecDeque<Ready>,
    held: Option<(u64, usize)>,
    /// `vaDeriveImage` failed once: read through an image of our own.
    no_derive: bool,
    image: Option<VAImage>,
    // Dropped last: what's above lives on it.
    va: Display,
}

impl Va {
    fn surface(&self, slot: usize) -> VASurfaceID {
        self.surfaces.get(slot).copied().unwrap_or(VA_INVALID_ID)
    }

    /// Ends the context, surfaces and config, reading back any picture
    /// still waiting on them first.
    fn release(&mut self) {
        for i in 0..self.ready.len() {
            if let Ready::Surface { slot, generation, time, shown } = self.ready[i]
                && generation == self.generation
                && let Ok(frame) = self.read(slot, time, shown)
            {
                self.ready[i] = Ready::Read(VaFrame { surface: VA_INVALID_ID, ..frame });
            }
        }
        self.ready.retain(|r| matches!(r, Ready::Read(_)));
        self.held = None;
        let (api, display) = (&self.va.api, self.va.raw);
        // SAFETY: Objects made on this display, each ended once.
        unsafe {
            if let Some(image) = self.image.take() {
                (api.destroy_image)(display, image.image_id);
            }
            if self.context != VA_INVALID_ID {
                (api.destroy_context)(display, self.context);
            }
            if !self.surfaces.is_empty() {
                (api.destroy_surfaces)(display, self.surfaces.as_mut_ptr(), self.surfaces.len() as c_int);
            }
            if self.config != VA_INVALID_ID {
                (api.destroy_config)(display, self.config);
            }
        }
        self.context = VA_INVALID_ID;
        self.config = VA_INVALID_ID;
        self.surfaces.clear();
        self.layout = None;
    }

    /// Decodes into `slot` from the picture's buffers: parameters, then
    /// slice parameters and slice data in turn.
    fn submit(&self, slot: usize, parameters: &[(c_int, &[u8])], slices: &[(&[u8], &[u8])]) -> Result<()> {
        let va = &self.va;
        let mut buffers = Vec::with_capacity(parameters.len() + 2 * slices.len());
        let result = (|| {
            for &(kind, data) in parameters {
                buffers.push(va.buffer(self.context, kind, data, "Passing the decoder a picture")?);
            }
            for &(params, data) in slices {
                buffers.push(va.buffer(self.context, VA_SLICE_PARAMETER_BUFFER, params, "Passing the decoder a slice")?);
                buffers.push(va.buffer(self.context, VA_SLICE_DATA_BUFFER, data, "Passing the decoder a slice")?);
            }
            let (api, display, context) = (&va.api, va.raw, self.context);
            // SAFETY: A live context, one of its surfaces and buffers made
            // for it.
            unsafe {
                va.check((api.begin)(display, context, self.surface(slot)), "Starting a picture")?;
                let rendered = (api.render)(display, context, buffers.as_mut_ptr(), buffers.len() as c_int);
                let ended = (api.end)(display, context);
                va.check(rendered, "Passing the decoder a picture")?;
                va.check(ended, "Decoding a picture")
            }
        })();
        for buffer in buffers {
            // SAFETY: Buffers made above, each destroyed once.
            unsafe { (va.api.destroy_buffer)(va.raw, buffer) };
        }
        result
    }

    /// Waits for the picture in `slot` and copies it off the GPU.
    fn read(&mut self, slot: usize, time: i64, shown: Shown) -> Result<VaFrame> {
        let layout = self.layout.ok_or_else(|| Error::Unsupported("no decoder set up".into()))?;
        let surface = self.surface(slot);
        let (width, height) = (align(layout.width) as usize, align(layout.height) as usize);
        let bytes = if layout.bit_depth > 8 { 2 } else { 1 };
        let fourcc = if layout.bit_depth > 8 { VA_FOURCC_P010 } else { VA_FOURCC_NV12 };
        let stride = width * bytes;
        let (api, display) = (&self.va.api, self.va.raw);
        let check = |status, context| self.va.check(status, context);
        // SAFETY: A live display and surface; the image's buffer is mapped
        // for the copy and its pitches and offsets bound each row.
        unsafe {
            check((api.sync)(display, surface), "Waiting for the decoder")?;
            let mut derived = None;
            if !self.no_derive {
                let mut image = zeroed::<VAImage>();
                if (api.derive_image)(display, surface, &mut image) == VA_STATUS_SUCCESS {
                    if image.format.fourcc == fourcc {
                        derived = Some(image);
                    } else {
                        (api.destroy_image)(display, image.image_id);
                    }
                }
                self.no_derive = derived.is_none();
            }
            let image = match derived {
                Some(image) => image,
                None => {
                    if self.image.is_none() {
                        let bits = if bytes == 2 { 24 } else { 12 };
                        let mut format = VAImageFormat { fourcc, byte_order: 1, bits_per_pixel: bits, ..zeroed() };
                        let mut image = zeroed::<VAImage>();
                        check(
                            (api.create_image)(display, &mut format, width as c_int, height as c_int, &mut image),
                            "Making an image to read pictures into",
                        )?;
                        self.image = Some(image);
                    }
                    let image = self.image.unwrap();
                    check(
                        (api.get_image)(display, surface, 0, 0, width as u32, height as u32, image.image_id),
                        "Reading a decoded picture",
                    )?;
                    image
                }
            };
            let mut data: *mut c_void = std::ptr::null_mut();
            let mapped = (api.map)(display, image.buf, &mut data);
            let mut luma = vec![0u8; stride * height];
            let mut chroma = vec![0u8; stride * height / 2];
            if mapped == VA_STATUS_SUCCESS {
                let base = data.cast::<u8>().cast_const();
                let rows = height.min(image.height as usize);
                let row_bytes = stride.min(image.pitches[0] as usize).min(image.pitches[1] as usize);
                for (plane, out, rows) in [(0, &mut luma, rows), (1, &mut chroma, rows / 2)] {
                    for row in 0..rows {
                        let from = base.add(image.offsets[plane] as usize + row * image.pitches[plane] as usize);
                        std::ptr::copy_nonoverlapping(from, out.as_mut_ptr().add(row * stride), row_bytes);
                    }
                }
                (api.unmap)(display, image.buf);
            }
            if derived.is_some() {
                (api.destroy_image)(display, image.image_id);
            }
            check(mapped, "Reading a decoded picture")?;
            let (x, y, w, h) = shown.area;
            Ok(VaFrame {
                width: w,
                height: h,
                x,
                y,
                stride,
                luma,
                chroma,
                bit_depth: shown.bit_depth,
                time,
                sample_aspect: shown.signal.sample_aspect,
                full_range: shown.signal.full_range,
                matrix: shown.signal.matrix,
                primaries: shown.signal.primaries,
                transfer: shown.signal.transfer,
                interlaced: shown.interlaced,
                top_field_first: shown.top_field_first,
                fields: shown.fields,
                surface,
            })
        }
    }
}

/// Surfaces are made in whole macroblocks.
fn align(size: u32) -> u32 {
    size.div_ceil(16) * 16
}

impl Accel for Va {
    const LONG_SLICES: bool = true;

    fn fits(&self, layout: &hwdec::Layout) -> bool {
        self.layout == Some(*layout)
    }

    fn prepare(&mut self, layout: hwdec::Layout) -> Result<()> {
        if self.fits(&layout) {
            return Ok(());
        }
        self.release();
        let va = &self.va;
        let format = if layout.bit_depth > 8 { VA_RT_FORMAT_YUV420_10 } else { VA_RT_FORMAT_YUV420 };
        let profile = profiles(layout.codec, layout.bit_depth)
            .iter()
            .copied()
            .find(|&p| va.entrypoints(p).contains(&VA_ENTRYPOINT_VLD))
            .ok_or_else(|| {
                Error::Unsupported(format!(
                    "the GPU's VA-API driver doesn't decode {}-bit {}",
                    layout.bit_depth,
                    name(layout.codec)
                ))
            })?;
        let (api, display) = (&va.api, va.raw);
        let (width, height) = (align(layout.width), align(layout.height));
        let mut config = VA_INVALID_ID;
        let mut context = VA_INVALID_ID;
        let mut surfaces = vec![VA_INVALID_ID; layout.count];
        // SAFETY: Calls on a live display with lists of the sizes given.
        let made = unsafe {
            (|| {
                let mut attribute = VAConfigAttrib { type_: VA_CONFIG_ATTRIB_RT_FORMAT, value: 0 };
                va.check(
                    (api.get_attributes)(display, profile, VA_ENTRYPOINT_VLD, &mut attribute, 1),
                    "Reading the decoder's abilities",
                )?;
                if attribute.value == VA_ATTRIB_NOT_SUPPORTED || attribute.value & format == 0 {
                    return Err(Error::Unsupported("the VA-API decoder has no surfaces of this format".into()));
                }
                let mut attribute = VAConfigAttrib { type_: VA_CONFIG_ATTRIB_RT_FORMAT, value: format };
                va.check(
                    (api.create_config)(display, profile, VA_ENTRYPOINT_VLD, &mut attribute, 1, &mut config),
                    "Setting up the VA-API decoder",
                )?;
                va.check(
                    (api.create_surfaces)(
                        display,
                        format,
                        width,
                        height,
                        surfaces.as_mut_ptr(),
                        surfaces.len() as u32,
                        std::ptr::null_mut(),
                        0,
                    ),
                    "Making the decoder's pictures",
                )?;
                va.check(
                    (api.create_context)(
                        display,
                        config,
                        width as c_int,
                        height as c_int,
                        VA_PROGRESSIVE,
                        surfaces.as_mut_ptr(),
                        surfaces.len() as c_int,
                        &mut context,
                    ),
                    "Starting the VA-API decoder",
                )
            })()
        };
        if surfaces.first() == Some(&VA_INVALID_ID) {
            surfaces.clear();
        }
        (self.config, self.context, self.surfaces) = (config, context, surfaces);
        if let Err(err) = made {
            self.release();
            return Err(err);
        }
        self.layout = Some(layout);
        self.generation += 1;
        Ok(())
    }

    fn free_slot(&self, held: &dyn Fn(usize) -> bool) -> Result<usize> {
        let busy = |slot| {
            self.held == Some((self.generation, slot))
                || self.ready.iter().any(|r| matches!(*r, Ready::Surface { slot: s, generation, .. } if s == slot && generation == self.generation))
        };
        (0..self.surfaces.len()).find(|&slot| !held(slot) && !busy(slot)).ok_or_else(hwdec::no_free_slot)
    }

    fn output(&mut self, slot: usize, time: i64, shown: Shown) {
        self.ready.push_back(Ready::Surface { slot, generation: self.generation, time, shown });
    }

    fn h264(&mut self, picture: &hwdec::h264::Picture) -> Result<()> {
        let b = params::h264(picture, &|slot| self.surface(slot));
        let slices: Vec<(&[u8], &[u8])> =
            b.slices.iter().map(|s| (bytes_of(&s.params), &picture.data[s.data.clone()])).collect();
        let parameters = [(VA_PICTURE_PARAMETER_BUFFER, bytes_of(&b.picture)), (VA_IQ_MATRIX_BUFFER, bytes_of(&b.matrix))];
        self.submit(picture.slot, &parameters, &slices)
    }

    fn hevc(&mut self, picture: &hwdec::hevc::Picture) -> Result<()> {
        let b = params::hevc(picture, &|slot| self.surface(slot));
        let slices: Vec<(&[u8], &[u8])> =
            b.slices.iter().map(|s| (bytes_of(&s.params), &picture.data[s.data.clone()])).collect();
        let mut parameters = vec![(VA_PICTURE_PARAMETER_BUFFER, bytes_of(&b.picture))];
        if let Some(matrix) = &b.matrix {
            parameters.push((VA_IQ_MATRIX_BUFFER, bytes_of(matrix)));
        }
        self.submit(picture.slot, &parameters, &slices)
    }

    fn vp9(&mut self, picture: &hwdec::vp9::Picture) -> Result<()> {
        let b = params::vp9(picture, &|slot| self.surface(slot));
        let parameters = [(VA_PICTURE_PARAMETER_BUFFER, bytes_of(&b.picture))];
        self.submit(picture.slot, &parameters, &[(bytes_of(&b.slice), &picture.data)])
    }

    fn mpeg2(&mut self, picture: &hwdec::mpeg2::Picture) -> Result<()> {
        // MPEG-1 differs in its vectors and dequantization, which VA-API has no flags for.
        if picture.sequence.mpeg1 {
            return Err(Error::Unsupported("VA-API doesn't decode MPEG-1".into()));
        }
        let b = params::mpeg2(picture, &|slot| self.surface(slot));
        let slices: Vec<(&[u8], &[u8])> =
            b.slices.iter().map(|s| (bytes_of(&s.params), &picture.data[s.data.clone()])).collect();
        let parameters =
            [(VA_PICTURE_PARAMETER_BUFFER, bytes_of(&b.picture)), (VA_IQ_MATRIX_BUFFER, bytes_of(&b.matrix))];
        self.submit(picture.slot, &parameters, &slices)
    }

    fn vp8(&mut self, picture: &hwdec::vp8::Picture) -> Result<()> {
        let b = params::vp8(picture, &|slot| self.surface(slot));
        let parameters = [
            (VA_PICTURE_PARAMETER_BUFFER, bytes_of(&b.picture)),
            (VA_IQ_MATRIX_BUFFER, bytes_of(&b.matrix)),
            (VA_PROBABILITY_BUFFER, bytes_of(&b.probs)),
        ];
        self.submit(picture.slot, &parameters, &[(bytes_of(&b.slice), &picture.data)])
    }
}

impl Drop for Va {
    fn drop(&mut self) {
        self.ready.clear();
        self.release();
    }
}

/// A video decoder on the first GPU whose VA-API driver decodes the codec.
///
/// Feed it access units (or VP8 and VP9 frames as WebM holds them) with
/// [`decode`](Self::decode) and take the pictures in display order with
/// [`receive`](Self::receive) until it returns `None`.
pub(crate) struct VaDecoder {
    accel: Va,
    codec: hwdec::Decoder,
    deinterlace: bool,
    /// The last interlaced frame as it was decoded, woven, to tell moving
    /// areas from still ones in the next.
    prev: Option<Frame>,
}

// SAFETY: The display and its objects are used by one thread at a time.
unsafe impl Send for VaDecoder {}

impl VaDecoder {
    /// A decoder for `codec`, or `Error::Unsupported` when no render node's
    /// driver decodes it.
    pub fn new(codec: VideoCodec) -> Result<Self> {
        let state = hwdec::Decoder::new(codec)?;
        let libraries = libraries().map_err(|err| Error::Unsupported(err.to_string()))?;
        let accel = Display::first(&libraries, |va| {
            let found = [8, 10]
                .iter()
                .flat_map(|&depth| profiles(codec, depth))
                .any(|&p| va.entrypoints(p).contains(&VA_ENTRYPOINT_VLD));
            if !found {
                return Err(Error::Unsupported(format!("the GPU's VA-API driver doesn't decode {}", name(codec))));
            }
            Ok(Va {
                codec,
                config: VA_INVALID_ID,
                context: VA_INVALID_ID,
                surfaces: Vec::new(),
                layout: None,
                generation: 0,
                ready: VecDeque::new(),
                held: None,
                no_derive: false,
                image: None,
                va,
            })
        })?;
        Ok(Self { accel, codec: state, deinterlace: true, prev: None })
    }

    /// What it runs on, such as "VA-API H.264 decoder (Intel iHD driver ...)".
    pub fn name(&self) -> String {
        format!("VA-API {} decoder ({})", name(self.accel.codec), self.accel.va.vendor())
    }

    /// Takes the decoder configuration record from the container (`avcC`
    /// or `hvcC`): its parameter sets, and from then on access units come
    /// with length prefixes instead of start codes; for MPEG-2 the record
    /// is the sequence header the container keeps apart. VP8's and VP9's
    /// are ignored.
    pub fn configure(&mut self, record: &[u8]) -> Result<()> {
        self.codec.configure(&mut self.accel, record)
    }

    /// Decodes one access unit: Annex B, or length-prefixed after
    /// [`configure`](Self::configure). `time` comes back with its picture.
    pub fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        self.codec.decode(&mut self.accel, data, time)
    }

    /// Ends the stream: every picture still held becomes ready.
    pub fn flush(&mut self) -> Result<()> {
        self.codec.flush(&mut self.accel)
    }

    /// Forgets every picture, for a seek. Parameter sets and the
    /// configuration stay; decoding starts again at the next keyframe.
    pub fn reset(&mut self) {
        self.accel.ready.clear();
        self.accel.held = None;
        self.codec.reset();
        self.prev = None;
    }

    /// Whether interlaced pictures come out deinterlaced (the default), or
    /// as their two fields woven together.
    pub fn set_deinterlace(&mut self, on: bool) {
        self.deinterlace = on;
        self.prev = None;
    }

    /// The next picture in display order, if one is ready.
    pub fn receive(&mut self) -> Option<VaFrame> {
        let frame = self.next()?;
        if !frame.interlaced || frame.bit_depth > 8 {
            self.prev = None;
            return Some(frame);
        }
        Some(if self.deinterlace { self.weave(frame) } else { frame })
    }

    /// One progressive frame from an interlaced one, the whole surface
    /// deinterlaced, with the other field rebuilt where only one came.
    fn weave(&mut self, f: VaFrame) -> VaFrame {
        let rows = f.luma.len().checked_div(f.stride).unwrap_or(0);
        let mut data = f.luma;
        data.extend_from_slice(&f.chroma);
        let signal = Signal {
            sample_aspect: f.sample_aspect,
            full_range: f.full_range,
            matrix: f.matrix,
            primaries: f.primaries,
            transfer: f.transfer,
        };
        let woven = Frame {
            data,
            stride: f.stride,
            rows,
            width: f.stride as u32,
            height: rows as u32,
            time: f.time,
            signal,
            bit_depth: 8,
            interlaced: true,
            top_field_first: f.top_field_first,
        };
        let mut out = if f.fields != 3 {
            self.prev = None;
            lone_field(woven, f.fields & 2 != 0)
        } else {
            let prev = self.prev.take().filter(|p| (p.stride, p.rows) == (woven.stride, woven.rows));
            let out = progressive(&woven, prev.as_ref());
            self.prev = Some(woven);
            out
        };
        let chroma = out.data.split_off(f.stride * rows);
        VaFrame { luma: out.data, chroma, interlaced: false, surface: VA_INVALID_ID, ..f }
    }

    /// The next picture as decoded.
    fn next(&mut self) -> Option<VaFrame> {
        let accel = &mut self.accel;
        accel.held = None;
        while let Some(ready) = accel.ready.pop_front() {
            match ready {
                Ready::Read(frame) => return Some(frame),
                Ready::Surface { slot, generation, time, shown } => {
                    if generation != accel.generation {
                        continue;
                    }
                    accel.held = Some((generation, slot));
                    // A picture that can't be read is skipped.
                    if let Ok(frame) = accel.read(slot, time, shown) {
                        return Some(frame);
                    }
                }
            }
        }
        accel.held = None;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FNV-1a over the visible rows of every frame, luma then chroma.
    fn checksum(frames: &[VaFrame]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for f in frames {
            let bytes = if f.bit_depth > 8 { 2 } else { 1 };
            let (x, width) = (f.x as usize * bytes, f.width as usize * bytes);
            let luma = (0..f.height as usize).map(|row| &f.luma[(f.y as usize + row) * f.stride + x..][..width]);
            let chroma = (0..f.height as usize / 2).map(|row| &f.chroma[(f.y as usize / 2 + row) * f.stride + x..][..width]);
            for &b in luma.chain(chroma).flatten() {
                hash = (hash ^ b as u64).wrapping_mul(0x100_0000_01b3);
            }
        }
        hash
    }

    /// Splits Annex B data before each picture's first slice and the
    /// parameter sets ahead of it.
    fn access_units(codec: VideoCodec, data: &[u8]) -> Vec<Vec<u8>> {
        let mut units: Vec<Vec<u8>> = vec![Vec::new()];
        let mut has_slice = false;
        for nal in crate::bitstream::nal_units(data) {
            let (slice, first) = match codec {
                VideoCodec::H264 => (matches!(nal[0] & 0x1f, 1 | 5), nal.get(1).is_some_and(|b| b & 0x80 != 0)),
                _ => (nal[0] >> 1 & 0x3f < 32, nal.get(2).is_some_and(|b| b & 0x80 != 0)),
            };
            if has_slice && (!slice || first) {
                units.push(Vec::new());
                has_slice = false;
            }
            has_slice |= slice;
            let unit = units.last_mut().unwrap();
            unit.extend_from_slice(&[0, 0, 1]);
            unit.extend_from_slice(nal);
        }
        units
    }

    /// The frames of an IVF file.
    fn ivf(data: &[u8]) -> Vec<Vec<u8>> {
        let mut frames = Vec::new();
        let mut at = 32;
        while at + 12 <= data.len() {
            let size = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
            frames.push(data[at + 12..at + 12 + size].to_vec());
            at += 12 + size;
        }
        frames
    }

    /// An `avcC` record with the stream's parameter sets, and its access
    /// units with 4-byte lengths in place of start codes.
    fn avcc(data: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
        let nals: Vec<&[u8]> = crate::bitstream::nal_units(data).collect();
        let sps = nals.iter().find(|n| n[0] & 0x1f == 7).unwrap();
        let pps = nals.iter().find(|n| n[0] & 0x1f == 8).unwrap();
        let mut record = vec![1, sps[1], sps[2], sps[3], 0xff, 0xe1];
        record.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        record.extend_from_slice(sps);
        record.push(1);
        record.extend_from_slice(&(pps.len() as u16).to_be_bytes());
        record.extend_from_slice(pps);
        let units = access_units(VideoCodec::H264, data)
            .iter()
            .map(|unit| {
                let mut out = Vec::new();
                for nal in crate::bitstream::nal_units(unit).filter(|n| !matches!(n[0] & 0x1f, 7 | 8)) {
                    out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                    out.extend_from_slice(nal);
                }
                out
            })
            .collect();
        (record, units)
    }

    /// The test streams decode to what `ffmpeg -f rawvideo` gives, through
    /// size changes, `avcC` framing and a reset.
    /// Run with `cargo test --lib va::decode -- --ignored` on a GPU whose
    /// VA-API driver decodes all three codecs. Mesa's d3d12 driver under WSL
    /// needs `LD_PRELOAD=/usr/lib/wsl/lib/libd3d12core.so`: unloaded, that
    /// library leaves a thread destructor behind that crashes at thread exit.
    #[test]
    #[ignore = "needs a VA-API GPU"]
    fn matches_reference() {
        const A: &[u8] = include_bytes!("../../hwdec/testdata/a.264");
        const F: &[u8] = include_bytes!("../../hwdec/testdata/f.264");
        let (record, f_avcc) = avcc(F);
        let h264 = |data| access_units(VideoCodec::H264, data);
        let hevc = |data| access_units(VideoCodec::Hevc, data);
        // 256x144 but for a.264 and b.264: some GPUs take no smaller HEVC
        // or VP9. f.264 and g.265 have scaling lists. The size change goes
        // from a.264 to f.264. One frame of k.ivf has a fixed filter.
        // Name, codec, configuration record, units, frames and checksum.
        type Case<'a> = (&'a str, VideoCodec, Option<&'a [u8]>, Vec<Vec<u8>>, usize, u64);
        let cases: [Case; 11] = [
            ("a.264", VideoCodec::H264, None, h264(A), 12, 0xb28efe247e3857cd),
            ("b.264", VideoCodec::H264, None, h264(include_bytes!("../../hwdec/testdata/b.264")), 12, 0xafc87e3b822e29d1),
            ("f.264", VideoCodec::H264, None, h264(F), 12, 0x0ae3e3a340d8435a),
            ("f.264 in avcC", VideoCodec::H264, Some(&record), f_avcc, 12, 0x0ae3e3a340d8435a),
            ("a.264 then f.264", VideoCodec::H264, None, [h264(A), h264(F)].concat(), 24, 0xc94acb5cd00c7ad2),
            ("g.265", VideoCodec::Hevc, None, hevc(include_bytes!("../../hwdec/testdata/g.265")), 12, 0x4f04e5509a6a697e),
            ("h.265", VideoCodec::Hevc, None, hevc(include_bytes!("../../hwdec/testdata/h.265")), 12, 0x2e8a1b99d177af14),
            ("i.ivf", VideoCodec::Vp9, None, ivf(include_bytes!("../../hwdec/testdata/i.ivf")), 12, 0x0926e3fb6fc0c063),
            ("j.ivf", VideoCodec::Vp9, None, ivf(include_bytes!("../../hwdec/testdata/j.ivf")), 12, 0x7ae8bef0bf56f126),
            ("k.ivf", VideoCodec::Vp9, None, ivf(include_bytes!("../../hwdec/testdata/k.ivf")), 12, 0x1dc9dff7ea530631),
            // Half of f.264 thrown away, then all of a.264.
            ("reset", VideoCodec::H264, None, [h264(F)[..6].to_vec(), vec![Vec::new()], h264(A)].concat(), 12, 0xb28efe247e3857cd),
        ];
        let mut failed = Vec::new();
        for (name, codec, record, units, count, expected) in cases {
            let mut decoder = VaDecoder::new(codec).unwrap();
            if let Some(record) = record {
                decoder.configure(record).unwrap();
            }
            let mut frames = Vec::new();
            for (time, unit) in units.iter().enumerate() {
                if unit.is_empty() {
                    decoder.reset();
                    frames.clear();
                    continue;
                }
                decoder.decode(unit, time as i64).unwrap_or_else(|err| panic!("{name} unit {time}: {err}"));
                frames.extend(std::iter::from_fn(|| decoder.receive()));
            }
            decoder.flush().unwrap();
            frames.extend(std::iter::from_fn(|| decoder.receive()));
            if (frames.len(), checksum(&frames)) != (count, expected) {
                failed.push((name, frames.len(), format!("{:x}", checksum(&frames))));
            }
        }
        assert!(failed.is_empty(), "streams, frames and checksums that differ: {failed:?}");
    }

    #[test]
    fn needs_a_render_node() {
        if std::path::Path::new("/dev/dri").exists() {
            return;
        }
        assert!(matches!(VaDecoder::new(VideoCodec::H264), Err(Error::Unsupported(_))));
    }
}
