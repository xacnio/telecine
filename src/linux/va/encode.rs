//! Encoding on the GPU through VA-API, with libva loaded at run time: H.264
//! here, HEVC and AV1 in their own modules. Every frame is a keyframe or a
//! P frame that refers to the one before; the headers are ours, handed to
//! the driver as packed headers when it takes them.

use std::ffi::{c_int, c_void};

use super::super::va_ffi::*;
use super::encode_av1::VaAv1;
use super::encode_hevc::VaHevc;
use super::{bytes_of, Display};
use crate::codec::{RateControl, VideoCodec};
use crate::error::{Error, Result};
use crate::h264_write::{self, Profile, Stream};
use crate::mux::Packet;

/// A VA-API encoder of any codec it has.
pub(crate) enum VaVideo {
    H264(VaH264),
    Hevc(VaHevc),
    Av1(VaAv1),
}

impl VaVideo {
    /// Opens the first render node that encodes `codec` with this rate
    /// control, 10-bit when `ten_bit` (HEVC Main 10 or AV1 10-bit; the
    /// frames still come as NV12).
    pub fn open(
        codec: VideoCodec,
        width: u32,
        height: u32,
        fps: u32,
        keyint: u32,
        rate: (RateControl, u32),
        ten_bit: bool,
    ) -> Result<Self> {
        match codec {
            VideoCodec::H264 if !ten_bit => VaH264::open(width, height, fps, keyint, rate).map(Self::H264),
            VideoCodec::Hevc => VaHevc::open(width, height, fps, keyint, rate, ten_bit).map(Self::Hevc),
            VideoCodec::Av1 => VaAv1::open(width, height, fps, keyint, rate, ten_bit).map(Self::Av1),
            _ => Err(Error::Unsupported(format!("VA-API encoding of {codec:?}"))),
        }
    }

    /// What it runs on, such as "VA-API HEVC (Intel iHD driver ...)".
    pub fn name(&self) -> &str {
        match self {
            Self::H264(e) => e.name(),
            Self::Hevc(e) => &e.s.name,
            Self::Av1(e) => &e.s.name,
        }
    }

    /// Encodes one NV12 frame and adds it to `out`.
    ///
    /// # Safety
    /// `y` and `uv` point to the frame's planes, readable for the call.
    pub unsafe fn encode(
        &mut self,
        y: *const u8,
        y_stride: usize,
        uv: *const u8,
        uv_stride: usize,
        pts: i64,
        out: &mut Vec<Packet>,
    ) -> Result<()> {
        // SAFETY: The caller's promise.
        unsafe {
            match self {
                Self::H264(e) => e.encode(y, y_stride, uv, uv_stride, pts, out),
                Self::Hevc(e) => e.encode(y, y_stride, uv, uv_stride, pts, out),
                Self::Av1(e) => e.encode(y, y_stride, uv, uv_stride, pts, out),
            }
        }
    }
}

/// How the bitrate is held.
#[derive(Clone, Copy)]
pub(super) enum Rc {
    Cbr { bps: u32 },
    Vbr { bps: u32, max_bps: u32 },
    Cqp { qp: u8 },
}

impl Rc {
    /// `max_qp` is the top of the codec's quantizer scale: 51, or 255 for
    /// AV1's `base_q_idx`.
    pub fn new(rate: RateControl, max_qp: u32) -> Result<Self> {
        let qp = |q: u32| q.clamp(1, max_qp) as u8;
        Ok(match rate {
            RateControl::Cbr { kbps } => Self::Cbr { bps: kbps.saturating_mul(1000) },
            RateControl::Vbr { kbps, max_kbps } => {
                Self::Vbr { bps: kbps.saturating_mul(1000), max_bps: max_kbps.max(kbps).saturating_mul(1000) }
            }
            // Quality 100 the finest.
            RateControl::Quality(q) => Self::Cqp { qp: qp(max_qp * (100 - q.min(100) as u32) / 100) },
            RateControl::TargetQuality { cq, .. } => Self::Cqp { qp: qp(cq as u32) },
            RateControl::ConstantQp(q) => Self::Cqp { qp: qp(q as u32) },
            RateControl::Lossless => return Err(Error::Unsupported("lossless encoding on VA-API".into())),
        })
    }

    pub fn mode(self) -> u32 {
        match self {
            Self::Cbr { .. } => VA_RC_CBR,
            Self::Vbr { .. } => VA_RC_VBR,
            Self::Cqp { .. } => VA_RC_CQP,
        }
    }

    /// The average rate, 0 for a constant quantizer.
    pub fn bps(self) -> u32 {
        match self {
            Self::Cbr { bps } | Self::Vbr { bps, .. } => bps,
            Self::Cqp { .. } => 0,
        }
    }

    /// The peak rate, for the level.
    pub fn peak_kbps(self) -> u32 {
        match self {
            Self::Cbr { bps } | Self::Vbr { max_bps: bps, .. } => bps / 1000,
            Self::Cqp { .. } => 0,
        }
    }
}

/// How frames reach the input surface.
enum Upload {
    /// Mapped in place.
    Derive,
    /// Through an image of our own and `vaPutImage`.
    Put(VAImage),
}

/// What every VA-API encoder holds: the config and context, the input
/// surface and the two reconstructed ones that take turns, the coded
/// buffer.
pub(super) struct Session {
    pub config: VAConfigID,
    pub context: VAContextID,
    /// The frame to encode, then the reconstructed frames.
    pub surfaces: [VASurfaceID; 3],
    pub coded: VABufferID,
    upload: Option<Upload>,
    /// The picture's size, then the surfaces'.
    pub size: (u32, u32),
    pub surface_size: (u32, u32),
    pub ten_bit: bool,
    pub name: String,
    // Dropped last: what's above lives on it.
    pub va: Display,
}

// SAFETY: The display and its objects are used by one thread at a time.
unsafe impl Send for Session {}

impl Session {
    pub fn new(va: Display, size: (u32, u32), ten_bit: bool) -> Self {
        Self {
            config: VA_INVALID_ID,
            context: VA_INVALID_ID,
            surfaces: [VA_INVALID_ID; 3],
            coded: VA_INVALID_ID,
            upload: None,
            size,
            surface_size: size,
            ten_bit,
            name: String::new(),
            va,
        }
    }

    pub fn check(&self, status: VAStatus, context: &'static str) -> Result<()> {
        self.va.check(status, context)
    }

    /// The first of `profiles` the driver encodes, and its entry point.
    pub fn find(&self, profiles: &[c_int]) -> Option<(c_int, c_int)> {
        profiles.iter().find_map(|&profile| {
            let found = self.va.entrypoints(profile);
            [VA_ENTRYPOINT_ENC_SLICE, VA_ENTRYPOINT_ENC_SLICE_LP]
                .into_iter()
                .find(|e| found.contains(e))
                .map(|e| (profile, e))
        })
    }

    /// The driver's values of `types`, `VA_ATTRIB_NOT_SUPPORTED` where it has none.
    pub fn attributes<const N: usize>(
        &self,
        (profile, entry): (c_int, c_int),
        types: [c_int; N],
    ) -> Result<[u32; N]> {
        let mut attributes = types.map(|type_| VAConfigAttrib { type_, value: 0 });
        // SAFETY: A live display and a list of N attributes.
        let status =
            unsafe { (self.va.api.get_attributes)(self.va.raw, profile, entry, attributes.as_mut_ptr(), N as c_int) };
        self.check(status, "Reading the encoder's abilities")?;
        Ok(attributes.map(|a| a.value))
    }

    /// Checks the 4:2:0 format and the rate control, and returns the
    /// packed headers of `wanted` the driver takes.
    pub fn abilities(&self, formats: u32, modes: u32, packed: u32, rc: Rc, wanted: u32) -> Result<u32> {
        let format = self.rt_format();
        if formats == VA_ATTRIB_NOT_SUPPORTED || formats & format == 0 {
            let depth = if self.ten_bit { "10-bit" } else { "8-bit" };
            return Err(Error::Unsupported(format!("the VA-API encoder takes no {depth} 4:2:0 frames")));
        }
        if modes == VA_ATTRIB_NOT_SUPPORTED || modes & rc.mode() == 0 {
            return Err(Error::Unsupported("the VA-API encoder lacks this rate control".into()));
        }
        Ok(if packed == VA_ATTRIB_NOT_SUPPORTED { 0 } else { packed & wanted })
    }

    fn rt_format(&self) -> u32 {
        if self.ten_bit { VA_RT_FORMAT_YUV420_10 } else { VA_RT_FORMAT_YUV420 }
    }

    /// Makes the config, surfaces of `surface_size`, context and coded buffer.
    pub fn create(
        &mut self,
        (profile, entry): (c_int, c_int),
        rc: Rc,
        packed: u32,
        surface_size: (u32, u32),
    ) -> Result<()> {
        let (api, display) = (&self.va.api, self.va.raw);
        let mut config = vec![
            VAConfigAttrib { type_: VA_CONFIG_ATTRIB_RT_FORMAT, value: self.rt_format() },
            VAConfigAttrib { type_: VA_CONFIG_ATTRIB_RATE_CONTROL, value: rc.mode() },
        ];
        if packed != 0 {
            config.push(VAConfigAttrib { type_: VA_CONFIG_ATTRIB_ENC_PACKED_HEADERS, value: packed });
        }
        self.surface_size = surface_size;
        let (width, height) = surface_size;
        // SAFETY: Calls on a live display with lists of the lengths given.
        unsafe {
            self.va.check(
                (api.create_config)(
                    display,
                    profile,
                    entry,
                    config.as_mut_ptr(),
                    config.len() as c_int,
                    &mut self.config,
                ),
                "Setting up the VA-API encoder",
            )?;
            self.va.check(
                (api.create_surfaces)(
                    display,
                    self.rt_format(),
                    width,
                    height,
                    self.surfaces.as_mut_ptr(),
                    3,
                    std::ptr::null_mut(),
                    0,
                ),
                "Making the encoder's frames",
            )?;
            self.va.check(
                (api.create_context)(
                    display,
                    self.config,
                    width as c_int,
                    height as c_int,
                    VA_PROGRESSIVE,
                    self.surfaces.as_mut_ptr(),
                    3,
                    &mut self.context,
                ),
                "Starting the VA-API encoder",
            )?;
            // Room for an uncompressed frame and then some.
            let size = (width * height * 3).max(1 << 20);
            self.va.check(
                (api.create_buffer)(display, self.context, VA_ENC_CODED_BUFFER, size, 1, std::ptr::null_mut(), &mut self.coded),
                "Making the encoder's output buffer",
            )?;
        }
        Ok(())
    }

    /// Names the encoder after the codec and the driver.
    pub fn set_name(&mut self, codec: &str, entry: c_int) {
        let low_power = if entry == VA_ENTRYPOINT_ENC_SLICE_LP { ", low power" } else { "" };
        let depth = if self.ten_bit { " 10-bit" } else { "" };
        self.name = format!("VA-API {codec}{depth} ({}{low_power})", self.va.vendor());
    }

    /// Copies an NV12 frame into the input surface, repeating its last
    /// column and row over the rest, widened to P010 for 10-bit.
    ///
    /// # Safety
    /// The planes are `height` and `height / 2` rows of at least `width` bytes.
    pub unsafe fn upload(&mut self, y: *const u8, y_stride: usize, uv: *const u8, uv_stride: usize) -> Result<()> {
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        let (surface_w, surface_h) = (self.surface_size.0 as usize, self.surface_size.1 as usize);
        let fourcc = if self.ten_bit { VA_FOURCC_P010 } else { VA_FOURCC_NV12 };
        let (api, display) = (&self.va.api, self.va.raw);
        // SAFETY: A live display and surface; the image's buffer is mapped
        // for the copy and its pitches bound each row.
        unsafe {
            if self.upload.is_none() {
                let mut image = zeroed::<VAImage>();
                let derived = (api.derive_image)(display, self.surfaces[0], &mut image) == VA_STATUS_SUCCESS;
                self.upload = Some(if derived && image.format.fourcc == fourcc {
                    (api.destroy_image)(display, image.image_id);
                    Upload::Derive
                } else {
                    if derived {
                        (api.destroy_image)(display, image.image_id);
                    }
                    let bits_per_pixel = if self.ten_bit { 24 } else { 12 };
                    let mut format = VAImageFormat { fourcc, byte_order: 1, bits_per_pixel, ..zeroed() };
                    let mut image = zeroed::<VAImage>();
                    self.check(
                        (api.create_image)(display, &mut format, surface_w as c_int, surface_h as c_int, &mut image),
                        "Making an upload image",
                    )?;
                    Upload::Put(image)
                });
            }
            let image = match &self.upload {
                Some(Upload::Put(image)) => *image,
                _ => {
                    let mut image = zeroed::<VAImage>();
                    self.check((api.derive_image)(display, self.surfaces[0], &mut image), "Mapping the encoder's frame")?;
                    image
                }
            };
            let (image_w, image_h) = (surface_w.min(image.width as usize), surface_h.min(image.height as usize));
            let mut data: *mut c_void = std::ptr::null_mut();
            let mapped = (api.map)(display, image.buf, &mut data);
            if mapped == VA_STATUS_SUCCESS {
                let base = data.cast::<u8>();
                let rows = [(y, y_stride, height, image_h), (uv, uv_stride, height / 2, image_h / 2)];
                for (plane, (from, stride, rows, image_rows)) in rows.into_iter().enumerate() {
                    let pitch = image.pitches[plane] as usize;
                    let start = base.add(image.offsets[plane] as usize);
                    for row in 0..image_rows {
                        let source = std::slice::from_raw_parts(from.add(row.min(rows - 1) * stride), width);
                        let to = start.add(row * pitch);
                        if self.ten_bit {
                            let to = std::slice::from_raw_parts_mut(to.cast::<[u8; 2]>(), image_w);
                            widen(source, plane == 1, to);
                        } else {
                            let to = std::slice::from_raw_parts_mut(to, image_w);
                            pad(source, plane == 1, to);
                        }
                    }
                }
                (api.unmap)(display, image.buf);
            }
            let put = match &self.upload {
                Some(Upload::Put(_)) => {
                    let (w, h) = (image_w as u32, image_h as u32);
                    (api.put_image)(display, self.surfaces[0], image.image_id, 0, 0, w, h, 0, 0, w, h)
                }
                _ => {
                    (api.destroy_image)(display, image.image_id);
                    VA_STATUS_SUCCESS
                }
            };
            self.check(mapped, "Mapping the encoder's frame")?;
            self.check(put, "Uploading the frame")
        }
    }

    /// A parameter buffer holding `data`.
    pub fn buffer(&self, kind: c_int, data: &[u8]) -> Result<VABufferID> {
        self.va.buffer(self.context, kind, data, "Passing the encoder its settings")
    }

    pub fn parameter<T: Copy>(&self, kind: c_int, value: &T) -> Result<VABufferID> {
        self.buffer(kind, bytes_of(value))
    }

    /// A packed header: its parameters, then its bits.
    pub fn packed(
        &self,
        buffers: &mut Vec<VABufferID>,
        kind: u32,
        data: &[u8],
        bits: u32,
        emulation: bool,
    ) -> Result<()> {
        let header = VAEncPackedHeaderParameterBuffer {
            type_: kind,
            bit_length: bits,
            has_emulation_bytes: emulation as u8,
            ..Default::default()
        };
        buffers.push(self.parameter(VA_ENC_PACKED_HEADER_PARAMETER_BUFFER, &header)?);
        buffers.push(self.buffer(VA_ENC_PACKED_HEADER_DATA_BUFFER, data)?);
        Ok(())
    }

    /// The frame rate, rate control and buffer settings a sequence starts with.
    pub fn rate(&self, buffers: &mut Vec<VABufferID>, rc: Rc, fps: u32, buffer_ms: u32) -> Result<()> {
        let frame_rate = VAEncMiscParameterFrameRate { framerate: fps, ..Default::default() };
        buffers.push(self.buffer(VA_ENC_MISC_PARAMETER_BUFFER, &misc(VA_ENC_MISC_FRAME_RATE, &frame_rate))?);
        if let Rc::Cbr { bps } | Rc::Vbr { max_bps: bps, .. } = rc {
            let target = match rc {
                Rc::Vbr { bps: average, max_bps } => (average as u64 * 100 / max_bps.max(1) as u64) as u32,
                _ => 100,
            };
            let window = if buffer_ms > 0 { buffer_ms } else { 1000 };
            let control = VAEncMiscParameterRateControl {
                bits_per_second: bps,
                target_percentage: target,
                window_size: window,
                ..Default::default()
            };
            buffers.push(self.buffer(VA_ENC_MISC_PARAMETER_BUFFER, &misc(VA_ENC_MISC_RATE_CONTROL, &control))?);
            let size = (bps as u64 * window as u64 / 1000).min(u32::MAX as u64) as u32;
            let hrd = VAEncMiscParameterHRD {
                buffer_size: size,
                initial_buffer_fullness: size / 4 * 3,
                ..Default::default()
            };
            buffers.push(self.buffer(VA_ENC_MISC_PARAMETER_BUFFER, &misc(VA_ENC_MISC_HRD, &hrd))?);
        }
        Ok(())
    }

    /// Encodes the input surface with the buffers `build` makes, which are
    /// destroyed after, and returns the coded frame.
    pub fn frame(&self, build: impl FnOnce(&mut Vec<VABufferID>) -> Result<()>) -> Result<Vec<u8>> {
        let mut buffers = Vec::new();
        let result = build(&mut buffers).and_then(|()| {
            let (api, display, context) = (&self.va.api, self.va.raw, self.context);
            // SAFETY: A live context, its input surface and buffers made for it.
            unsafe {
                self.check((api.begin)(display, context, self.surfaces[0]), "Starting a frame")?;
                let rendered = (api.render)(display, context, buffers.as_mut_ptr(), buffers.len() as c_int);
                let ended = (api.end)(display, context);
                self.check(rendered, "Passing a frame to the encoder")?;
                self.check(ended, "Encoding a frame")?;
                self.check((api.sync)(display, self.surfaces[0]), "Waiting for the encoder")?;
            }
            self.read_coded()
        });
        for buffer in buffers {
            // SAFETY: Buffers made above, each destroyed once.
            unsafe { (self.va.api.destroy_buffer)(self.va.raw, buffer) };
        }
        result
    }

    fn read_coded(&self) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        let mut segment: *mut c_void = std::ptr::null_mut();
        // SAFETY: The coded buffer maps to a list of segments libva owns
        // until unmapped.
        unsafe {
            self.check((self.va.api.map)(self.va.raw, self.coded, &mut segment), "Reading the encoded frame")?;
            let mut at = segment.cast::<VACodedBufferSegment>();
            while !at.is_null() {
                let part = &*at;
                if !part.buf.is_null() {
                    data.extend_from_slice(std::slice::from_raw_parts(part.buf.cast::<u8>(), part.size as usize));
                }
                at = part.next.cast();
            }
            (self.va.api.unmap)(self.va.raw, self.coded);
        }
        Ok(data)
    }
}

/// A row copied into a wider one, its last pixel (or chroma pair) repeated.
fn pad(from: &[u8], chroma: bool, to: &mut [u8]) {
    let n = from.len().min(to.len());
    to[..n].copy_from_slice(&from[..n]);
    let unit = if chroma { 2 } else { 1 };
    for i in n..to.len() {
        to[i] = to[i - unit];
    }
}

/// An 8-bit row as P010: 10-bit values in the top bits of 16, little-endian.
fn widen(from: &[u8], chroma: bool, to: &mut [[u8; 2]]) {
    let n = from.len().min(to.len());
    for (to, &v) in to.iter_mut().zip(&from[..n]) {
        *to = [0, v];
    }
    let unit = if chroma { 2 } else { 1 };
    for i in n..to.len() {
        to[i] = to[i - unit];
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let (api, display) = (&self.va.api, self.va.raw);
        // SAFETY: Everything was made on this display; each is ended once.
        unsafe {
            if let Some(Upload::Put(image)) = &self.upload {
                (api.destroy_image)(display, image.image_id);
            }
            if self.coded != VA_INVALID_ID {
                (api.destroy_buffer)(display, self.coded);
            }
            if self.context != VA_INVALID_ID {
                (api.destroy_context)(display, self.context);
            }
            if self.surfaces[0] != VA_INVALID_ID {
                (api.destroy_surfaces)(display, self.surfaces.as_mut_ptr(), 3);
            }
            if self.config != VA_INVALID_ID {
                (api.destroy_config)(display, self.config);
            }
        }
    }
}

/// An H.264 encoder on a VA-API device.
pub(crate) struct VaH264 {
    s: Session,
    stream: Stream,
    keyint: u32,
    rc: Rc,
    buffer_ms: u32,
    packed: bool,
    /// Frames since the last IDR.
    index: u32,
    idrs: u16,
    /// Which reconstructed surface this frame writes, 1 or 2.
    current: usize,
}

/// Profiles from the most capable.
const PROFILES: [(c_int, Profile); 3] = [
    (VA_PROFILE_H264_HIGH, Profile::High),
    (VA_PROFILE_H264_MAIN, Profile::Main),
    (VA_PROFILE_H264_CONSTRAINED_BASELINE, Profile::ConstrainedBaseline),
];

impl VaH264 {
    /// Opens the first render node that encodes H.264 with this rate control.
    pub fn open(width: u32, height: u32, fps: u32, keyint: u32, (rate, buffer_ms): (RateControl, u32)) -> Result<Self> {
        let rc = Rc::new(rate, 51)?;
        Display::first(&super::libraries()?, |va| {
            let stream = Stream { profile: Profile::High, level: 0, width, height, fps: fps.max(1), init_qp: 26 };
            let mut this = Self {
                s: Session::new(va, (width, height), false),
                stream,
                keyint: keyint.max(1),
                rc,
                buffer_ms,
                packed: false,
                index: 0,
                idrs: 0,
                current: 1,
            };
            this.configure()?;
            Ok(this)
        })
    }

    /// What it runs on, such as "VA-API H.264 (Intel iHD driver ...)".
    pub fn name(&self) -> &str {
        &self.s.name
    }

    /// Picks a profile and entry point, then makes the config, surfaces,
    /// context and coded buffer.
    fn configure(&mut self) -> Result<()> {
        let profiles = PROFILES.map(|p| p.0);
        let unsupported = || Error::Unsupported("the GPU's VA-API driver doesn't encode H.264".into());
        let (va_profile, entry) = self.s.find(&profiles).ok_or_else(unsupported)?;
        let profile = PROFILES.iter().find(|p| p.0 == va_profile).unwrap().1;
        let [formats, modes, packed] = self.s.attributes(
            (va_profile, entry),
            [VA_CONFIG_ATTRIB_RT_FORMAT, VA_CONFIG_ATTRIB_RATE_CONTROL, VA_CONFIG_ATTRIB_ENC_PACKED_HEADERS],
        )?;
        let wanted = VA_ENC_PACKED_HEADER_SEQUENCE | VA_ENC_PACKED_HEADER_PICTURE;
        let packed = self.s.abilities(formats, modes, packed, self.rc, wanted)?;
        self.packed = packed == wanted;
        let size = (self.stream.width_in_mbs() * 16, self.stream.height_in_mbs() * 16);
        self.s.create((va_profile, entry), self.rc, if self.packed { wanted } else { 0 }, size)?;

        let (width, height, fps) = (self.stream.width, self.stream.height, self.stream.fps);
        let level = h264_write::level(width, height, fps, self.rc.peak_kbps(), profile == Profile::High);
        self.stream.profile = profile;
        self.stream.level = level;
        if let Rc::Cqp { qp } = self.rc {
            self.stream.init_qp = qp as i32;
        }
        self.s.set_name("H.264", entry);
        Ok(())
    }

    /// The buffers an IDR frame starts with: the sequence, rate control and
    /// the packed SPS and PPS.
    fn sequence(&self, buffers: &mut Vec<VABufferID>) -> Result<()> {
        let s = &self.stream;
        let (width_in_mbs, height_in_mbs) = (s.width_in_mbs(), s.height_in_mbs());
        let mut seq = zeroed::<VAEncSequenceParameterBufferH264>();
        seq.level_idc = s.level;
        seq.intra_period = self.keyint;
        seq.intra_idr_period = self.keyint;
        seq.ip_period = 1;
        seq.bits_per_second = self.rc.bps();
        seq.max_num_ref_frames = 1;
        seq.picture_width_in_mbs = width_in_mbs as u16;
        seq.picture_height_in_mbs = height_in_mbs as u16;
        // 4:2:0, frames only, direct 8x8 inference, frame_num and POC wraps,
        // POC type 0.
        seq.seq_fields = 1
            | 1 << 2
            | 1 << 5
            | (h264_write::LOG2_MAX_FRAME_NUM - 4) << 6
            | (h264_write::LOG2_MAX_POC_LSB - 4) << 12;
        let (right, bottom) = (width_in_mbs * 16 - s.width, height_in_mbs * 16 - s.height);
        if right > 0 || bottom > 0 {
            seq.frame_cropping_flag = 1;
            seq.frame_crop_right_offset = right / 2;
            seq.frame_crop_bottom_offset = bottom / 2;
        }
        seq.vui_parameters_present_flag = 1;
        // Timing, bitstream restriction, 15-bit motion vectors both ways,
        // fixed rate, vectors over the picture's edges.
        seq.vui_fields = 1 << 1 | 1 << 2 | 15 << 3 | 15 << 8 | 1 << 13 | 1 << 15;
        seq.num_units_in_tick = 1;
        seq.time_scale = s.fps * 2;
        buffers.push(self.s.parameter(VA_ENC_SEQUENCE_PARAMETER_BUFFER, &seq)?);
        self.s.rate(buffers, self.rc, s.fps, self.buffer_ms)?;
        if self.packed {
            for (kind, nal) in [(VA_ENC_PACKED_HEADER_TYPE_SEQUENCE, s.sps()), (VA_ENC_PACKED_HEADER_TYPE_PICTURE, s.pps())] {
                self.s.packed(buffers, kind, &nal, nal.len() as u32 * 8, true)?;
            }
        }
        Ok(())
    }

    /// Encodes one NV12 frame and adds it to `out`.
    ///
    /// # Safety
    /// `y` and `uv` point to the frame's planes, readable for the call.
    pub unsafe fn encode(&mut self, y: *const u8, y_stride: usize, uv: *const u8, uv_stride: usize, pts: i64, out: &mut Vec<Packet>) -> Result<()> {
        // SAFETY: The caller's promise.
        unsafe { self.s.upload(y, y_stride, uv, uv_stride)? };
        let idr = self.index.is_multiple_of(self.keyint);
        if idr {
            self.index = 0;
            self.idrs = self.idrs.wrapping_add(1);
        }
        let frame_num = self.index % (1 << h264_write::LOG2_MAX_FRAME_NUM);
        let poc = 2 * self.index as i32;
        let picture = |surface: VASurfaceID, frame_num: u32, poc: i32, flags: u32| VAPictureH264 {
            picture_id: surface,
            frame_idx: frame_num,
            flags,
            TopFieldOrderCnt: poc,
            BottomFieldOrderCnt: poc,
            va_reserved: [0; VA_PADDING_LOW],
        };
        let reference = (!idr).then(|| {
            let previous = self.index - 1;
            picture(
                self.s.surfaces[3 - self.current],
                previous % (1 << h264_write::LOG2_MAX_FRAME_NUM),
                2 * previous as i32,
                VA_PICTURE_H264_SHORT_TERM_REFERENCE,
            )
        });

        let mut data = self.s.frame(|buffers| {
            if idr {
                self.sequence(buffers)?;
            }
            let profile = self.stream.profile;
            let mut pic = zeroed::<VAEncPictureParameterBufferH264>();
            pic.CurrPic = picture(self.s.surfaces[self.current], frame_num, poc, 0);
            pic.ReferenceFrames = [VAPictureH264::INVALID; 16];
            if let Some(reference) = reference {
                pic.ReferenceFrames[0] = reference;
            }
            pic.coded_buf = self.s.coded;
            pic.frame_num = frame_num as u16;
            pic.pic_init_qp = self.stream.init_qp as u8;
            // IDR, a reference, CABAC, 8x8 transforms, deblocking control.
            pic.pic_fields = idr as u32
                | 1 << 1
                | (profile.cabac() as u32) << 3
                | ((profile == Profile::High) as u32) << 8
                | 1 << 9;
            buffers.push(self.s.parameter(VA_ENC_PICTURE_PARAMETER_BUFFER, &pic)?);

            let mut slice = zeroed::<VAEncSliceParameterBufferH264>();
            slice.num_macroblocks = self.stream.width_in_mbs() * self.stream.height_in_mbs();
            slice.macroblock_info = VA_INVALID_ID;
            slice.slice_type = if idr { 2 } else { 0 };
            slice.idr_pic_id = self.idrs;
            slice.pic_order_cnt_lsb = (poc as u32 % (1 << h264_write::LOG2_MAX_POC_LSB)) as u16;
            slice.RefPicList0 = [VAPictureH264::INVALID; 32];
            slice.RefPicList1 = [VAPictureH264::INVALID; 32];
            if let Some(reference) = reference {
                slice.RefPicList0[0] = reference;
            }
            buffers.push(self.s.parameter(VA_ENC_SLICE_PARAMETER_BUFFER, &slice)?);
            Ok(())
        })?;
        // Our SPS and PPS in front of an IDR when the driver wrote none.
        if idr && !crate::bitstream::nal_units(&data).any(|nal| nal.first().is_some_and(|h| h & 0x1f == 7)) {
            data = [self.stream.sps(), self.stream.pps(), data].concat();
        }
        out.push(Packet { pts, dts: pts, key: idr, data });
        self.index += 1;
        self.current = 3 - self.current;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Decoder, VideoDecoder};

    /// NV12 frames of a picture that moves: gradients, and a square
    /// sliding across them.
    fn frames(width: usize, height: usize, count: usize) -> Vec<Vec<u8>> {
        (0..count)
            .map(|n| {
                let mut frame = vec![0u8; width * height * 3 / 2];
                let (luma, chroma) = frame.split_at_mut(width * height);
                for y in 0..height {
                    for x in 0..width {
                        let inside = (x + 400 - 3 * n) % 400 < 60 && (y + 2 * n) % height < 60;
                        let ramp = (16 + (x + y + n) * 200 / (width + height)) as u8;
                        luma[y * width + x] = if inside { 230 } else { ramp };
                    }
                }
                for y in 0..height / 2 {
                    for x in 0..width / 2 {
                        chroma[y * width + 2 * x] = (128 + x * 60 / width) as u8;
                        chroma[y * width + 2 * x + 1] = (100 + (y + n) * 80 / height) as u8;
                    }
                }
                frame
            })
            .collect()
    }

    fn psnr(a: &[u8], b: &[u8]) -> f64 {
        let error: f64 = a.iter().zip(b).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>() / a.len() as f64;
        10.0 * (255.0 * 255.0 / error.max(1e-9)).log10()
    }

    /// Encodes with each codec, depth and rate control the GPU has, and
    /// decodes on the CPU: every frame comes back, keyframes where asked,
    /// close to the source, CBR near its rate.
    /// Run with `cargo test --lib va::encode -- --ignored` on a GPU with
    /// VA-API encoders. Mesa's d3d12 driver under WSL needs the setup
    /// `va::decode`'s test describes; its HEVC encoder (Mesa 25.0) fails
    /// the second P frame in a row for any client, so HEVC passes there
    /// only with a key frame every other frame.
    #[test]
    #[ignore = "needs a VA-API GPU"]
    fn encodes_what_decodes() {
        let (width, height, fps, count, keyint) = (350, 198, 30, 45, 15);
        let source = frames(width, height, count);
        let cqp = (RateControl::ConstantQp(24), 0);
        let cbr = (RateControl::Cbr { kbps: 400 }, 0);
        let av1_cqp = (RateControl::ConstantQp(80), 0);
        let cases = [
            (VideoCodec::H264, false, cqp),
            (VideoCodec::Hevc, false, cqp),
            (VideoCodec::Hevc, false, cbr),
            (VideoCodec::Hevc, true, cqp),
            (VideoCodec::Av1, false, av1_cqp),
            (VideoCodec::Av1, false, cbr),
            (VideoCodec::Av1, true, av1_cqp),
        ];
        let mut report = Vec::new();
        for (codec, ten_bit, rate) in cases {
            let case = format!("{codec:?}{} {:?}", if ten_bit { " 10-bit" } else { "" }, rate.0);
            let mut encoder = match VaVideo::open(codec, width as u32, height as u32, fps, keyint, rate, ten_bit) {
                Ok(encoder) => encoder,
                Err(err) => {
                    report.push(format!("{case}: skipped, {err}"));
                    continue;
                }
            };
            let mut packets = Vec::new();
            for (n, frame) in source.iter().enumerate() {
                let (y, uv) = frame.split_at(width * height);
                // SAFETY: Both planes of a whole frame, `width` bytes a row.
                unsafe { encoder.encode(y.as_ptr(), width, uv.as_ptr(), width, n as i64, &mut packets) }
                    .unwrap_or_else(|err| panic!("{case}, frame {n}: {err}"));
            }
            assert_eq!(packets.len(), count, "{case}");
            let keys: Vec<usize> = packets.iter().enumerate().filter(|(_, p)| p.key).map(|(n, _)| n).collect();
            assert_eq!(keys, (0..count).step_by(keyint as usize).collect::<Vec<_>>(), "{case}");
            let mut decoder = VideoDecoder::with_decoder(codec, Decoder::Cpu).unwrap();
            let mut decoded = Vec::new();
            for packet in &packets {
                decoder
                    .decode(&packet.data, packet.pts)
                    .unwrap_or_else(|err| panic!("{case}, decoding {}: {err}", packet.pts));
                decoded.extend(std::iter::from_fn(|| decoder.receive()));
            }
            decoder.flush().unwrap();
            decoded.extend(std::iter::from_fn(|| decoder.receive()));
            assert_eq!(decoded.len(), count, "{case}");
            let mut worst = f64::MAX;
            for (frame, expected) in decoded.iter().zip(&source) {
                let depth = if ten_bit { 10 } else { 8 };
                assert_eq!((frame.width, frame.height, frame.bit_depth), (width as u32, height as u32, depth));
                let (luma, stride) = (frame.luma(), frame.stride());
                let bytes = if ten_bit { 2 } else { 1 };
                let got: Vec<u8> = (0..height)
                    .flat_map(|y| (0..width).map(move |x| (y, x)))
                    .map(|(y, x)| {
                        let at = (frame.y as usize + y) * stride + (frame.x as usize + x) * bytes;
                        if ten_bit { luma[at + 1] } else { luma[at] }
                    })
                    .collect();
                worst = worst.min(psnr(&got, &expected[..width * height]));
            }
            let bytes = packets.iter().map(|p| p.data.len()).sum::<usize>();
            let kbps = bytes as f64 * 8.0 * fps as f64 / count as f64 / 1000.0;
            report.push(format!("{case}: {} ({kbps:.0} kbit/s, worst luma PSNR {worst:.1} dB)", encoder.name()));
            assert!(worst > 30.0, "{case}: worst PSNR {worst:.1}");
            if let RateControl::Cbr { kbps: target } = rate.0 {
                assert!((kbps - target as f64).abs() < target as f64 * 0.35, "{case}: {kbps:.0} kbit/s");
            }
        }
        eprintln!("{}", report.join("\n"));
    }

    #[test]
    fn pads_and_widens_rows() {
        let mut to = [0u8; 6];
        pad(&[1, 2, 3, 4], true, &mut to);
        assert_eq!(to, [1, 2, 3, 4, 3, 4]);
        pad(&[7, 8], false, &mut to);
        assert_eq!(to, [7, 8, 8, 8, 8, 8]);
        let mut wide = [[0u8; 2]; 3];
        widen(&[1, 255], false, &mut wide);
        assert_eq!(wide, [[0, 1], [0, 255], [0, 255]]);
    }

    #[test]
    fn maps_rates_to_quantizers() {
        assert!(matches!(Rc::new(RateControl::Quality(100), 51), Ok(Rc::Cqp { qp: 1 })));
        assert!(matches!(Rc::new(RateControl::Quality(50), 255), Ok(Rc::Cqp { qp: 127 })));
        assert!(matches!(Rc::new(RateControl::ConstantQp(80), 51), Ok(Rc::Cqp { qp: 51 })));
        assert!(matches!(
            Rc::new(RateControl::Vbr { kbps: 4000, max_kbps: 2000 }, 51),
            Ok(Rc::Vbr { bps: 4_000_000, max_bps: 4_000_000 })
        ));
        assert!(Rc::new(RateControl::Lossless, 255).is_err());
    }
}
