//! H.264 on the GPU through VA-API, with libva loaded at run time. Every
//! frame is an IDR or a P frame that refers to the one before; the SPS and
//! PPS are ours, handed to the driver as packed headers when it takes them.

use std::ffi::{c_int, c_void};

use super::super::va_ffi::*;
use super::{bytes_of, libraries, Display};
use crate::codec::RateControl;
use crate::error::{Error, Result};
use crate::h264_write::{self, Profile, Stream};
use crate::mux::Packet;

/// How the bitrate is held.
#[derive(Clone, Copy)]
enum Rc {
    Cbr { bps: u32 },
    Vbr { bps: u32, max_bps: u32 },
    Cqp { qp: u8 },
}

impl Rc {
    fn new(rate: RateControl) -> Result<Self> {
        // The 0-51 scale of H.264, with quality 100 the finest.
        let qp = |q: u32| q.clamp(1, 51) as u8;
        Ok(match rate {
            RateControl::Cbr { kbps } => Self::Cbr { bps: kbps.saturating_mul(1000) },
            RateControl::Vbr { kbps, max_kbps } => {
                Self::Vbr { bps: kbps.saturating_mul(1000), max_bps: max_kbps.max(kbps).saturating_mul(1000) }
            }
            RateControl::Quality(q) => Self::Cqp { qp: qp(51 * (100 - q.min(100) as u32) / 100) },
            RateControl::TargetQuality { cq, .. } => Self::Cqp { qp: qp(cq as u32) },
            RateControl::ConstantQp(q) => Self::Cqp { qp: qp(q as u32) },
            RateControl::Lossless => return Err(Error::Unsupported("lossless H.264 on VA-API".into())),
        })
    }

    fn mode(self) -> u32 {
        match self {
            Self::Cbr { .. } => VA_RC_CBR,
            Self::Vbr { .. } => VA_RC_VBR,
            Self::Cqp { .. } => VA_RC_CQP,
        }
    }

    /// The peak rate, for the level.
    fn peak_kbps(self) -> u32 {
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

/// An H.264 encoder on a VA-API device.
pub(crate) struct VaH264 {
    config: VAConfigID,
    context: VAContextID,
    /// The frame to encode, then the two reconstructed frames: the current
    /// one and the reference, taking turns.
    surfaces: [VASurfaceID; 3],
    coded: VABufferID,
    upload: Option<Upload>,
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
    name: String,
    // Dropped last: what's above lives on it.
    va: Display,
}

// SAFETY: The display and its objects are used by one thread at a time.
unsafe impl Send for VaH264 {}

/// Profiles from the most capable, and the entry points to try for each.
const PROFILES: [(c_int, Profile); 3] = [
    (VA_PROFILE_H264_HIGH, Profile::High),
    (VA_PROFILE_H264_MAIN, Profile::Main),
    (VA_PROFILE_H264_CONSTRAINED_BASELINE, Profile::ConstrainedBaseline),
];

impl VaH264 {
    /// Opens the first render node that encodes H.264 with this rate control.
    pub fn open(width: u32, height: u32, fps: u32, keyint: u32, (rate, buffer_ms): (RateControl, u32)) -> Result<Self> {
        let rc = Rc::new(rate)?;
        Display::first(&libraries()?, |va| {
            let stream = Stream { profile: Profile::High, level: 0, width, height, fps: fps.max(1), init_qp: 26 };
            Self::on_device(va, stream, keyint.max(1), rc, buffer_ms)
        })
    }

    /// What it runs on, such as "VA-API H.264 (Intel iHD driver ...)".
    pub fn name(&self) -> &str {
        &self.name
    }

    fn on_device(va: Display, stream: Stream, keyint: u32, rc: Rc, buffer_ms: u32) -> Result<Self> {
        // From here Drop ends what was made.
        let mut this = Self {
            config: VA_INVALID_ID,
            context: VA_INVALID_ID,
            surfaces: [VA_INVALID_ID; 3],
            coded: VA_INVALID_ID,
            upload: None,
            stream,
            keyint,
            rc,
            buffer_ms,
            packed: false,
            index: 0,
            idrs: 0,
            current: 1,
            name: String::new(),
            va,
        };
        this.configure()?;
        Ok(this)
    }

    fn check(&self, status: VAStatus, context: &'static str) -> Result<()> {
        self.va.check(status, context)
    }

    /// Picks a profile and entry point, then makes the config, surfaces,
    /// context and coded buffer.
    fn configure(&mut self) -> Result<()> {
        let (va, api, display) = (&self.va, &self.va.api, self.va.raw);
        // SAFETY: Calls on a live display with buffers of the sizes given.
        unsafe {
            let mut entrypoints = vec![0 as c_int; (api.max_entrypoints)(display).max(1) as usize];
            let mut chosen = None;
            'profiles: for (va_profile, profile) in PROFILES {
                let mut count = 0;
                if (api.entrypoints)(display, va_profile, entrypoints.as_mut_ptr(), &mut count) != VA_STATUS_SUCCESS {
                    continue;
                }
                let found = &entrypoints[..count.clamp(0, entrypoints.len() as c_int) as usize];
                for entry in [VA_ENTRYPOINT_ENC_SLICE, VA_ENTRYPOINT_ENC_SLICE_LP] {
                    if found.contains(&entry) {
                        chosen = Some((va_profile, profile, entry));
                        break 'profiles;
                    }
                }
            }
            let (va_profile, profile, entry) =
                chosen.ok_or_else(|| Error::Unsupported("the GPU's VA-API driver doesn't encode H.264".into()))?;

            let mut attributes = [VA_CONFIG_ATTRIB_RT_FORMAT, VA_CONFIG_ATTRIB_RATE_CONTROL, VA_CONFIG_ATTRIB_ENC_PACKED_HEADERS]
                .map(|type_| VAConfigAttrib { type_, value: 0 });
            va.check((api.get_attributes)(display, va_profile, entry, attributes.as_mut_ptr(), 3), "Reading the encoder's abilities")?;
            let [formats, modes, packed] = attributes.map(|a| a.value);
            if formats == VA_ATTRIB_NOT_SUPPORTED || formats & VA_RT_FORMAT_YUV420 == 0 {
                return Err(Error::Unsupported("the VA-API encoder takes no 4:2:0 frames".into()));
            }
            if modes == VA_ATTRIB_NOT_SUPPORTED || modes & self.rc.mode() == 0 {
                return Err(Error::Unsupported("the VA-API encoder lacks this rate control".into()));
            }
            let wanted = VA_ENC_PACKED_HEADER_SEQUENCE | VA_ENC_PACKED_HEADER_PICTURE;
            self.packed = packed != VA_ATTRIB_NOT_SUPPORTED && packed & wanted == wanted;
            let mut config = vec![
                VAConfigAttrib { type_: VA_CONFIG_ATTRIB_RT_FORMAT, value: VA_RT_FORMAT_YUV420 },
                VAConfigAttrib { type_: VA_CONFIG_ATTRIB_RATE_CONTROL, value: self.rc.mode() },
            ];
            if self.packed {
                config.push(VAConfigAttrib { type_: VA_CONFIG_ATTRIB_ENC_PACKED_HEADERS, value: wanted });
            }
            va.check(
                (api.create_config)(display, va_profile, entry, config.as_mut_ptr(), config.len() as c_int, &mut self.config),
                "Setting up the VA-API encoder",
            )?;

            let (width, height) = (self.stream.width_in_mbs() * 16, self.stream.height_in_mbs() * 16);
            va.check(
                (api.create_surfaces)(display, VA_RT_FORMAT_YUV420, width, height, self.surfaces.as_mut_ptr(), 3, std::ptr::null_mut(), 0),
                "Making the encoder's frames",
            )?;
            va.check(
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
            va.check(
                (api.create_buffer)(display, self.context, VA_ENC_CODED_BUFFER, size, 1, std::ptr::null_mut(), &mut self.coded),
                "Making the encoder's output buffer",
            )?;

            let level = h264_write::level(self.stream.width, self.stream.height, self.stream.fps, self.rc.peak_kbps(), profile == Profile::High);
            self.stream.profile = profile;
            self.stream.level = level;
            if let Rc::Cqp { qp } = self.rc {
                self.stream.init_qp = qp as i32;
            }
            let vendor = va.vendor();
            let low_power = if entry == VA_ENTRYPOINT_ENC_SLICE_LP { ", low power" } else { "" };
            self.name = format!("VA-API H.264 ({vendor}{low_power})");
        }
        Ok(())
    }

    /// Copies an NV12 frame into the input surface.
    ///
    /// # Safety
    /// The planes are `height` and `height / 2` rows of at least `width` bytes.
    unsafe fn upload(&mut self, y: *const u8, y_stride: usize, uv: *const u8, uv_stride: usize) -> Result<()> {
        let (width, height) = (self.stream.width as usize, self.stream.height as usize);
        let (api, display) = (&self.va.api, self.va.raw);
        // SAFETY: A live display and surface; the image's buffer is mapped
        // for the copy and its pitches bound each row.
        unsafe {
            if self.upload.is_none() {
                let mut image = zeroed::<VAImage>();
                let derived = (api.derive_image)(display, self.surfaces[0], &mut image) == VA_STATUS_SUCCESS;
                self.upload = Some(if derived && image.format.fourcc == VA_FOURCC_NV12 {
                    (api.destroy_image)(display, image.image_id);
                    Upload::Derive
                } else {
                    if derived {
                        (api.destroy_image)(display, image.image_id);
                    }
                    let mut format = VAImageFormat { fourcc: VA_FOURCC_NV12, byte_order: 1, bits_per_pixel: 12, ..zeroed() };
                    let mut image = zeroed::<VAImage>();
                    self.check(
                        (api.create_image)(display, &mut format, width as c_int, height as c_int, &mut image),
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
            let mut data: *mut c_void = std::ptr::null_mut();
            let mapped = (api.map)(display, image.buf, &mut data);
            if mapped == VA_STATUS_SUCCESS {
                let base = data.cast::<u8>();
                for row in 0..height {
                    let to = base.add(image.offsets[0] as usize + row * image.pitches[0] as usize);
                    std::ptr::copy_nonoverlapping(y.add(row * y_stride), to, width);
                }
                for row in 0..height / 2 {
                    let to = base.add(image.offsets[1] as usize + row * image.pitches[1] as usize);
                    std::ptr::copy_nonoverlapping(uv.add(row * uv_stride), to, width);
                }
                (api.unmap)(display, image.buf);
            }
            let put = match &self.upload {
                Some(Upload::Put(_)) => {
                    let (w, h) = (width as u32, height as u32);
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
    fn buffer(&self, kind: c_int, data: &[u8]) -> Result<VABufferID> {
        self.va.buffer(self.context, kind, data, "Passing the encoder its settings")
    }

    fn parameter<T: Copy>(&self, kind: c_int, value: &T) -> Result<VABufferID> {
        self.buffer(kind, bytes_of(value))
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
        seq.bits_per_second = match self.rc {
            Rc::Cbr { bps } | Rc::Vbr { bps, .. } => bps,
            Rc::Cqp { .. } => 0,
        };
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
        buffers.push(self.parameter(VA_ENC_SEQUENCE_PARAMETER_BUFFER, &seq)?);

        let frame_rate = VAEncMiscParameterFrameRate { framerate: s.fps, ..Default::default() };
        buffers.push(self.buffer(VA_ENC_MISC_PARAMETER_BUFFER, &misc(VA_ENC_MISC_FRAME_RATE, &frame_rate))?);
        if let Rc::Cbr { bps } | Rc::Vbr { max_bps: bps, .. } = self.rc {
            let target = match self.rc {
                Rc::Vbr { bps: average, max_bps } => (average as u64 * 100 / max_bps.max(1) as u64) as u32,
                _ => 100,
            };
            let window = if self.buffer_ms > 0 { self.buffer_ms } else { 1000 };
            let control = VAEncMiscParameterRateControl {
                bits_per_second: bps,
                target_percentage: target,
                window_size: window,
                ..Default::default()
            };
            buffers.push(self.buffer(VA_ENC_MISC_PARAMETER_BUFFER, &misc(VA_ENC_MISC_RATE_CONTROL, &control))?);
            let size = (bps as u64 * window as u64 / 1000).min(u32::MAX as u64) as u32;
            let hrd = VAEncMiscParameterHRD { buffer_size: size, initial_buffer_fullness: size / 4 * 3, ..Default::default() };
            buffers.push(self.buffer(VA_ENC_MISC_PARAMETER_BUFFER, &misc(VA_ENC_MISC_HRD, &hrd))?);
        }
        if self.packed {
            for (kind, nal) in [(VA_ENC_PACKED_HEADER_TYPE_SEQUENCE, s.sps()), (VA_ENC_PACKED_HEADER_TYPE_PICTURE, s.pps())] {
                let header = VAEncPackedHeaderParameterBuffer {
                    type_: kind,
                    bit_length: nal.len() as u32 * 8,
                    has_emulation_bytes: 1,
                    ..Default::default()
                };
                buffers.push(self.parameter(VA_ENC_PACKED_HEADER_PARAMETER_BUFFER, &header)?);
                buffers.push(self.buffer(VA_ENC_PACKED_HEADER_DATA_BUFFER, &nal)?);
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
        unsafe { self.upload(y, y_stride, uv, uv_stride)? };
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
                self.surfaces[3 - self.current],
                previous % (1 << h264_write::LOG2_MAX_FRAME_NUM),
                2 * previous as i32,
                VA_PICTURE_H264_SHORT_TERM_REFERENCE,
            )
        });

        let mut buffers = Vec::new();
        let result = (|| {
            if idr {
                self.sequence(&mut buffers)?;
            }
            let profile = self.stream.profile;
            let mut pic = zeroed::<VAEncPictureParameterBufferH264>();
            pic.CurrPic = picture(self.surfaces[self.current], frame_num, poc, 0);
            pic.ReferenceFrames = [VAPictureH264::INVALID; 16];
            if let Some(reference) = reference {
                pic.ReferenceFrames[0] = reference;
            }
            pic.coded_buf = self.coded;
            pic.frame_num = frame_num as u16;
            pic.pic_init_qp = self.stream.init_qp as u8;
            // IDR, a reference, CABAC, 8x8 transforms, deblocking control.
            pic.pic_fields = idr as u32
                | 1 << 1
                | (profile.cabac() as u32) << 3
                | ((profile == Profile::High) as u32) << 8
                | 1 << 9;
            buffers.push(self.parameter(VA_ENC_PICTURE_PARAMETER_BUFFER, &pic)?);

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
            buffers.push(self.parameter(VA_ENC_SLICE_PARAMETER_BUFFER, &slice)?);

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
            self.read_coded(idr)
        })();
        for buffer in buffers {
            // SAFETY: Buffers made above, each destroyed once.
            unsafe { (self.va.api.destroy_buffer)(self.va.raw, buffer) };
        }
        let data = result?;
        out.push(Packet { pts, dts: pts, key: idr, data });
        self.index += 1;
        self.current = 3 - self.current;
        Ok(())
    }

    /// The coded frame, with our SPS and PPS in front of an IDR when the
    /// driver wrote none.
    fn read_coded(&self, idr: bool) -> Result<Vec<u8>> {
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
        if idr && !crate::bitstream::nal_units(&data).any(|nal| nal.first().is_some_and(|h| h & 0x1f == 7)) {
            let mut with = self.stream.sps();
            with.extend(self.stream.pps());
            with.extend(data);
            data = with;
        }
        Ok(data)
    }
}

impl Drop for VaH264 {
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
