//! Video decoding with VideoToolbox: H.264, HEVC (Main and Main 10), VP9
//! where the system has its decoder (macOS 11 and later), AV1 where the
//! hardware decodes it, progressive MPEG-2 and progressive ProRes. This side cuts access units into pictures, keeps the
//! format description in step with the parameter sets and puts the decoded
//! pictures in display order; VideoToolbox decodes.

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use super::ffi::{self, check, Cf, CFTypeRef, CmTime, OSStatus};
use crate::bitstream::Signal;
use crate::error::{Error, Result};
use crate::vt_stream::{self, Av1, Format, Hdr, Nals, Picture, Reorder, Shown, Vp9};
use crate::VideoCodec;

/// A decoded picture: NV12, or P010 when `bit_depth` is 10, in a
/// `CVPixelBuffer` and, unless turned off, copied out as plain planes.
pub(crate) struct VtFrame {
    /// Visible width, even.
    pub width: u32,
    /// Visible height, even.
    pub height: u32,
    /// Left edge of the visible picture in `pixel_buffer`; the planes start at it.
    pub x: u32,
    /// Top edge of the visible picture in `pixel_buffer`.
    pub y: u32,
    /// Bytes from one row of `luma` or `chroma` to the next.
    pub stride: usize,
    /// The visible luma rows, `height` of them.
    pub luma: Vec<u8>,
    /// The visible interleaved Cb Cr rows, `height / 2` of them.
    pub chroma: Vec<u8>,
    /// Bits per sample: 8, or 10 with each sample in the top bits of 16.
    pub bit_depth: u8,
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
    /// The `CVPixelBufferRef` the picture was decoded into, IOSurface-backed
    /// and Metal-compatible. The frame holds a reference, released on drop;
    /// retain it to keep it longer.
    pub pixel_buffer: *mut c_void,
}

// SAFETY: A CVPixelBuffer can be retained, released, locked and read from
// any thread; the frame owns its reference.
unsafe impl Send for VtFrame {}

impl VtFrame {
    /// Whether the picture is HDR: PQ or HLG.
    pub fn is_hdr(&self) -> bool {
        matches!(self.transfer, 16 | 18)
    }

    /// Copies the visible picture out of the pixel buffer into `luma` and
    /// `chroma`, unless they hold it already.
    pub fn read_planes(&mut self) -> Result<()> {
        if !self.luma.is_empty() || self.pixel_buffer.is_null() {
            return Ok(());
        }
        let buffer = self.pixel_buffer.cast_const();
        let bytes = if self.bit_depth > 8 { 2 } else { 1 };
        let (row, left) = (self.width as usize * bytes, self.x as usize * bytes);
        let (height, top) = (self.height as usize, self.y as usize);
        let (mut luma, mut chroma) = (Vec::new(), Vec::new());
        // SAFETY: A live pixel buffer; rows are read within the plane sizes
        // it reports, while its base address is locked.
        unsafe {
            check(ffi::CVPixelBufferLockBaseAddress(buffer, ffi::kCVPixelBufferLock_ReadOnly), "Reading a decoded frame")?;
            let copied = (|| -> Result<()> {
                if ffi::CVPixelBufferGetPlaneCount(buffer) < 2 {
                    return Err(Error::Unsupported("the decoded frame isn't in two planes".into()));
                }
                // Interleaved chroma pairs take as many bytes a row as luma.
                for (plane, rows, first, out) in [(0, height, top, &mut luma), (1, height / 2, top / 2, &mut chroma)] {
                    let base = ffi::CVPixelBufferGetBaseAddressOfPlane(buffer, plane).cast::<u8>().cast_const();
                    let pitch = ffi::CVPixelBufferGetBytesPerRowOfPlane(buffer, plane);
                    if base.is_null() || pitch < left + row || ffi::CVPixelBufferGetHeightOfPlane(buffer, plane) < first + rows {
                        return Err(Error::Unsupported("the decoded frame is smaller than it says".into()));
                    }
                    out.reserve_exact(row * rows);
                    for r in first..first + rows {
                        out.extend_from_slice(std::slice::from_raw_parts(base.add(r * pitch + left), row));
                    }
                }
                Ok(())
            })();
            ffi::CVPixelBufferUnlockBaseAddress(buffer, ffi::kCVPixelBufferLock_ReadOnly);
            copied?;
        }
        (self.luma, self.chroma, self.stride) = (luma, chroma, row);
        Ok(())
    }
}

impl Drop for VtFrame {
    fn drop(&mut self) {
        if !self.pixel_buffer.is_null() {
            // SAFETY: The frame's own reference.
            unsafe { ffi::CFRelease(self.pixel_buffer.cast_const()) }
        }
    }
}

/// What the output callback hands back for one frame.
struct Output {
    id: usize,
    status: OSStatus,
    image: Option<Cf>,
}

/// Where the session's output callback puts decoded frames.
#[derive(Default)]
struct Sink {
    outputs: Mutex<Vec<Output>>,
}

impl Sink {
    fn take(&self) -> Vec<Output> {
        std::mem::take(&mut *self.outputs.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

unsafe extern "C" fn output(
    refcon: *mut c_void,
    frame: *mut c_void,
    status: OSStatus,
    flags: u32,
    image: CFTypeRef,
    _pts: CmTime,
    _duration: CmTime,
) {
    // SAFETY: The refcon is the decoder's sink, alive while any session is.
    let sink = unsafe { &*(refcon as *const Sink) };
    let image = if status == 0 && flags & ffi::kVTDecodeInfo_FrameDropped == 0 { Cf::retained(image) } else { None };
    sink.outputs.lock().unwrap_or_else(|e| e.into_inner()).push(Output { id: frame as usize, status, image });
}

/// What a format description is made from. Two pictures with equal keys
/// decode with the same description.
#[derive(Clone, PartialEq)]
struct FormatKey {
    /// Parameter sets for H.264 and HEVC, the `vpcC` or `av1C` atom for VP9 and AV1.
    sets: Vec<Vec<u8>>,
    size: (u32, u32),
    bit_depth: u8,
    full_range: bool,
}

/// A decompression session and the format description samples go with.
struct Session {
    session: Cf,
    description: Cf,
    key: FormatKey,
    pixel_format: u32,
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: Invalidating stops the callbacks before the session goes.
        unsafe { ffi::VTDecompressionSessionInvalidate(self.session.0) }
    }
}

/// The pixel format asked of the decoder: NV12 or P010, limited or full range.
fn pixel_format(bit_depth: u8, full_range: bool) -> u32 {
    match (bit_depth > 8, full_range) {
        (false, false) => ffi::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
        (false, true) => ffi::kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        (true, false) => ffi::kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
        (true, true) => ffi::kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
    }
}

/// A format description for `key`; HEVC carries `hdr` in it.
fn describe(codec: VideoCodec, key: &FormatKey, hdr: &Hdr) -> Result<Cf> {
    let mut description: CFTypeRef = std::ptr::null();
    let pointers: Vec<*const u8> = key.sets.iter().map(|s| s.as_ptr()).collect();
    let sizes: Vec<usize> = key.sets.iter().map(Vec::len).collect();
    // SAFETY: The sets outlive the calls, which copy them; the keys are
    // constants of CoreMedia.
    let status = unsafe {
        match codec {
            VideoCodec::H264 => ffi::CMVideoFormatDescriptionCreateFromH264ParameterSets(
                std::ptr::null(),
                pointers.len(),
                pointers.as_ptr(),
                sizes.as_ptr(),
                4,
                &mut description,
            ),
            VideoCodec::Hevc => {
                let mastering = hdr.mastering.map(|m| Cf::data(&m));
                let light = hdr.light.map(|l| Cf::data(&l));
                let mut pairs = Vec::new();
                if let Some(m) = &mastering {
                    pairs.push((ffi::kCMFormatDescriptionExtension_MasteringDisplayColorVolume, m.0));
                }
                if let Some(l) = &light {
                    pairs.push((ffi::kCMFormatDescriptionExtension_ContentLightLevelInfo, l.0));
                }
                let extensions = (!pairs.is_empty()).then(|| Cf::dictionary(&pairs));
                ffi::CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                    std::ptr::null(),
                    pointers.len(),
                    pointers.as_ptr(),
                    sizes.as_ptr(),
                    4,
                    extensions.as_ref().map_or(std::ptr::null(), |e| e.0),
                    &mut description,
                )
            }
            VideoCodec::Vp8 => return Err(Error::Unsupported("VideoToolbox isn't used for VP8 here".into())),
            VideoCodec::Mjpeg => return Err(Error::Unsupported("VideoToolbox isn't used for Motion JPEG here".into())),
            // The profile's code names the codec; frames need nothing else.
            VideoCodec::ProRes => ffi::CMVideoFormatDescriptionCreate(
                std::ptr::null(),
                u32::from_be_bytes(key.sets.first().and_then(|c| c.first_chunk().copied()).unwrap_or(*b"apcn")),
                key.size.0 as i32,
                key.size.1 as i32,
                std::ptr::null(),
                &mut description,
            ),
            // The sequence headers come with the samples.
            VideoCodec::Mpeg2 => ffi::CMVideoFormatDescriptionCreate(
                std::ptr::null(),
                ffi::kCMVideoCodecType_MPEG2Video,
                key.size.0 as i32,
                key.size.1 as i32,
                std::ptr::null(),
                &mut description,
            ),
            VideoCodec::Vp9 | VideoCodec::Av1 => {
                let (codec_type, name) = if codec == VideoCodec::Vp9 {
                    (ffi::kCMVideoCodecType_VP9, c"vpcC")
                } else {
                    (ffi::kCMVideoCodecType_AV1, c"av1C")
                };
                let atom = Cf::data(key.sets.first().map_or(&[][..], |s| s));
                let name = Cf::string(name);
                let atoms = Cf::dictionary(&[(name.0, atom.0)]);
                let extensions = Cf::dictionary(&[(ffi::kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms, atoms.0)]);
                ffi::CMVideoFormatDescriptionCreate(
                    std::ptr::null(),
                    codec_type,
                    key.size.0 as i32,
                    key.size.1 as i32,
                    extensions.0,
                    &mut description,
                )
            }
        }
    };
    check(status, "Describing the video format")?;
    Cf::owned(description).ok_or(Error::Unsupported("no video format description".into()))
}

impl Session {
    fn new(description: Cf, key: FormatKey, sink: &Sink) -> Result<Self> {
        let pixel_format = pixel_format(key.bit_depth, key.full_range);
        let format = Cf::i32(pixel_format as i32);
        let surface = Cf::dictionary(&[]);
        // SAFETY: Constants of VideoToolbox and CoreVideo.
        let (specification, attributes) = unsafe {
            (
                Cf::dictionary(&[(ffi::kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder, ffi::boolean(true))]),
                Cf::dictionary(&[
                    (ffi::kCVPixelBufferPixelFormatTypeKey, format.0),
                    (ffi::kCVPixelBufferIOSurfacePropertiesKey, surface.0),
                    (ffi::kCVPixelBufferMetalCompatibilityKey, ffi::boolean(true)),
                ]),
            )
        };
        let callback = ffi::VTDecompressionOutputCallbackRecord {
            callback: Some(output),
            refcon: (sink as *const Sink).cast_mut().cast(),
        };
        let mut session: CFTypeRef = std::ptr::null();
        // SAFETY: The dictionaries and callback record outlive the call; the
        // sink outlives the session, which is invalidated before it goes.
        let status = unsafe {
            ffi::VTDecompressionSessionCreate(
                std::ptr::null(),
                description.0,
                specification.0,
                attributes.0,
                &callback,
                &mut session,
            )
        };
        match status {
            0 => {}
            ffi::kVTCouldNotFindVideoDecoderErr | ffi::kVTVideoDecoderUnsupportedDataFormatErr => {
                return Err(Error::Unsupported(format!("VideoToolbox can't decode this stream here (status {status})")));
            }
            _ => check(status, "Opening the video decoder")?,
        }
        let session = Cf::owned(session).ok_or(Error::Unsupported("VideoToolbox returned no session".into()))?;
        // Live playback: frames as soon as they can be. Not every decoder takes it.
        // SAFETY: A live session and a constant of VideoToolbox.
        let _ = unsafe { ffi::VTSessionSetProperty(session.0, ffi::kVTDecompressionPropertyKey_RealTime, ffi::boolean(true)) };
        Ok(Self { session, description, key, pixel_format })
    }
}

/// Statuses after which a session decodes nothing more, such as after the
/// Mac slept or the GPU went away.
fn dead(status: OSStatus) -> bool {
    matches!(status, ffi::kVTInvalidSessionErr | ffi::kVTVideoDecoderMalfunctionErr | ffi::kVTVideoDecoderRemovedErr)
}

/// Registers the system's VP9 decoder, then tries a session with it.
fn vp9_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        // macOS 11 and later; looked up so older systems still load the library.
        // SAFETY: A lookup of a symbol whose C type is `void (CMVideoCodecType)`.
        unsafe {
            let symbol = ffi::dlsym(ffi::RTLD_DEFAULT, c"VTRegisterSupplementalVideoDecoderIfAvailable".as_ptr());
            if symbol.is_null() {
                return false;
            }
            let register: unsafe extern "C" fn(u32) = std::mem::transmute(symbol);
            register(ffi::kCMVideoCodecType_VP9);
        }
        let key = FormatKey {
            sets: vec![vt_stream::vpcc(0, 31, 8, 0, false, (1, 1, 1))],
            size: (1280, 720),
            bit_depth: 8,
            full_range: false,
        };
        let sink = Sink::default();
        let session = describe(VideoCodec::Vp9, &key, &Hdr::default()).and_then(|d| Session::new(d, key, &sink));
        let available = session.is_ok();
        drop(session);
        available
    })
}

enum Stream {
    Nals(Nals),
    Vp9(Vp9),
    Av1(Av1),
    Mpeg2(Box<Mpeg2>),
    /// ProRes of the profile whose code the configuration gives.
    ProRes([u8; 4]),
}

/// MPEG-2 cut into frames, one sample each.
struct Mpeg2 {
    frames: crate::mpeg2::Packetizer,
    /// Decoded frames waiting for the next, which may show before them.
    waiting: Vec<VtFrame>,
    /// Reference frames decoded since the last key frame: B-frames need two.
    anchors: u8,
}

/// One picture ready for the session.
struct Unit<'a> {
    key: bool,
    format: FormatKey,
    hdr: Hdr,
    data: &'a [u8],
}

/// Video decoding through VideoToolbox, mirroring the D3D11 decoder: feed
/// access units (or VP9 frames, or AV1 temporal units) with
/// [`decode`](Self::decode), take pictures in display order with
/// [`receive`](Self::receive) until it returns `None`.
///
/// Frames are decoded synchronously, each before `decode` returns, so a
/// picture is ready as soon as display order allows.
pub(crate) struct VtDecoder {
    codec: VideoCodec,
    stream: Stream,
    session: Option<Session>,
    sink: Box<Sink>,
    queue: Reorder<VtFrame>,
    /// Bytes of the length before each NAL unit, 0 for start codes.
    length_size: usize,
    /// Copies each picture's planes as it is decoded.
    copy: bool,
    next_id: usize,
    /// Nothing decodes until a keyframe: after a reset, or a session that died.
    need_key: bool,
    /// A sample being built, kept for its allocation.
    scratch: Vec<u8>,
    /// How VP9 and AV1 pictures are shown, from the last format seen.
    whole: Shown,
}

// Both go to other threads: the decoder with its session, used one call at
// a time through `&mut self`, and each frame with its pixel buffer.
const _: () = {
    const fn send<T: Send>() {}
    send::<VtDecoder>();
    send::<VtFrame>();
};

impl VtDecoder {
    /// A decoder for `codec`; `Unsupported` where VideoToolbox can't decode it here.
    pub fn new(codec: VideoCodec) -> Result<Self> {
        let stream = match codec {
            VideoCodec::H264 | VideoCodec::Hevc => Stream::Nals(Nals::new(codec)),
            VideoCodec::Vp9 => {
                if !vp9_available() {
                    return Err(Error::Unsupported("this Mac has no VP9 decoder (macOS 11 or later)".into()));
                }
                Stream::Vp9(Vp9::default())
            }
            VideoCodec::Av1 => {
                // SAFETY: A plain query.
                if unsafe { ffi::VTIsHardwareDecodeSupported(ffi::kCMVideoCodecType_AV1) } == 0 {
                    return Err(Error::Unsupported("this Mac has no AV1 decoder".into()));
                }
                Stream::Av1(Av1::default())
            }
            VideoCodec::Mpeg2 => {
                let frames = crate::mpeg2::Packetizer::new();
                Stream::Mpeg2(Box::new(Mpeg2 { frames, waiting: Vec::new(), anchors: 0 }))
            }
            VideoCodec::Vp8 => return Err(Error::Unsupported("VideoToolbox isn't used for VP8 here".into())),
            VideoCodec::ProRes => Stream::ProRes(*b"apcn"),
            VideoCodec::Mjpeg => return Err(Error::Unsupported("VideoToolbox isn't used for Motion JPEG here".into())),
        };
        Ok(Self {
            codec,
            stream,
            session: None,
            sink: Box::default(),
            queue: Reorder::default(),
            length_size: 0,
            copy: true,
            next_id: 0,
            need_key: true,
            scratch: Vec::new(),
            whole: Shown { coded: (0, 0), area: (0, 0, 0, 0), signal: Signal::default(), bit_depth: 8 },
        })
    }

    /// Whether frames come with their planes copied out (the default), or
    /// only with the pixel buffer, for callers that draw it as it is.
    pub fn copy_planes(&mut self, copy: bool) {
        self.copy = copy;
    }

    /// Takes the decoder configuration record from the container: `avcC`
    /// or `hvcC`, whose parameter sets it keeps and after which access units
    /// come with length prefixes instead of start codes; `vpcC`, whose
    /// colours it keeps; `av1C`; MPEG-2's sequence header the container
    /// keeps apart; or ProRes's four-character code.
    pub fn configure(&mut self, record: &[u8]) -> Result<()> {
        match &mut self.stream {
            Stream::Nals(nals) => {
                let (length_size, units) = vt_stream::record_units(self.codec, record)?;
                let mut pictures = Vec::new();
                for unit in units {
                    nals.nal(unit, 0, &mut pictures)?;
                }
                self.length_size = length_size;
            }
            Stream::Vp9(vp9) => vp9.configure(record),
            Stream::Av1(av1) => av1.configure(record)?,
            Stream::Mpeg2(mpeg2) => mpeg2.frames.push(record, None, None),
            Stream::ProRes(code) => {
                if let Some(given) = record.first_chunk().filter(|c| crate::prores::is_prores(*c)) {
                    *code = *given;
                }
            }
        }
        Ok(())
    }

    /// Decodes one access unit: Annex B, or length-prefixed after
    /// [`configure`](Self::configure). `time` comes back with its picture.
    /// New parameter sets in the stream take effect at the next keyframe.
    pub fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        match &mut self.stream {
            Stream::Nals(nals) => {
                let mut pictures = Vec::new();
                let mut parsed = Ok(());
                for nal in vt_stream::units(data, self.length_size) {
                    parsed = nals.nal(nal, time, &mut pictures);
                    if parsed.is_err() {
                        break;
                    }
                }
                nals.finish(&mut pictures);
                for picture in pictures {
                    self.picture(picture)?;
                }
                parsed
            }
            Stream::Vp9(vp9) => {
                if data.is_empty() {
                    return Ok(());
                }
                let unit = match vp9.packet(data) {
                    Some(format) => self.unit(format, true, data),
                    None => self.same_format(data),
                };
                match unit {
                    Some(unit) => {
                        let whole = self.whole;
                        self.submit(unit, Some((0, 0)), time, &whole)
                    }
                    None => Ok(()),
                }
            }
            Stream::Av1(av1) => {
                let mut sample = std::mem::take(&mut self.scratch);
                let key = av1.sample(data, &mut sample);
                let unit = av1.format().filter(|_| !sample.is_empty()).and_then(|format| self.unit(format, key, &sample));
                let result = match unit {
                    Some(unit) => {
                        let whole = self.whole;
                        self.submit(unit, Some((0, 0)), time, &whole)
                    }
                    None => Ok(()),
                };
                self.scratch = sample;
                result
            }
            Stream::Mpeg2(mpeg2) => {
                mpeg2.frames.push(data, Some(time), None);
                self.mpeg2_frames()
            }
            Stream::ProRes(code) => {
                let code = *code;
                self.prores(code, data, time)
            }
        }
    }

    /// Decodes a ProRes frame. Only progressive frames go to VideoToolbox:
    /// its interlaced pictures wouldn't come deinterlaced as the CPU's do.
    /// Every profile comes out as 10-bit 4:2:0, as on the CPU, alpha left out.
    fn prores(&mut self, code: [u8; 4], data: &[u8], time: i64) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let (header, _) = crate::prores::header(data)?;
        if header.interlace != 0 {
            return Err(Error::Unsupported("VideoToolbox is used for progressive ProRes only here".into()));
        }
        let size = (header.width, header.height);
        let shown = Shown { coded: size, area: (0, 0, size.0, size.1), signal: header.signal, bit_depth: 10 };
        let format = FormatKey { sets: vec![code.to_vec()], size, bit_depth: 10, full_range: false };
        // The frame with its size and `icpf` in front, which Matroska leaves out.
        let mut sample = std::mem::take(&mut self.scratch);
        sample.clear();
        if data.get(4..8) != Some(b"icpf") {
            sample.extend_from_slice(&(data.len() as u32 + 8).to_be_bytes());
            sample.extend_from_slice(b"icpf");
        }
        sample.extend_from_slice(data);
        let unit = Unit { key: true, format, hdr: Hdr::default(), data: &sample };
        let result = self.submit(unit, Some((0, 0)), time, &shown);
        self.scratch = sample;
        result
    }

    /// Decodes the MPEG-2 frames cut so far. Only progressive 4:2:0
    /// sequences go to VideoToolbox: its interlaced pictures wouldn't come
    /// deinterlaced as the CPU's do.
    fn mpeg2_frames(&mut self) -> Result<()> {
        let Stream::Mpeg2(mpeg2) = &mut self.stream else { return Ok(()) };
        let sequence = mpeg2.frames.sequence().cloned();
        let frames: Vec<_> = std::iter::from_fn(|| mpeg2.frames.next()).collect();
        let Some(sequence) = sequence else { return Ok(()) };
        if sequence.mpeg1 || sequence.chroma_format != 1 || !sequence.progressive {
            return Err(Error::Unsupported("VideoToolbox is used for progressive 4:2:0 MPEG-2 only here".into()));
        }
        let size = (sequence.width, sequence.height);
        let shown = Shown { coded: size, area: (0, 0, size.0, size.1), signal: sequence.signal(), bit_depth: 8 };
        for frame in frames {
            let Stream::Mpeg2(mpeg2) = &mut self.stream else { break };
            if frame.key && self.need_key {
                // After a closed group's first frame, B-frames need no other.
                mpeg2.anchors = mpeg2_closed(&frame.data) as u8;
            }
            let b = mpeg2_kind(&frame.data) == Some(crate::mpeg2::B);
            if b && mpeg2.anchors < 2 {
                continue;
            }
            let format = FormatKey { sets: Vec::new(), size, bit_depth: 8, full_range: false };
            let unit = Unit { key: frame.key, format, hdr: Hdr::default(), data: &frame.data };
            if !self.prepare(&unit)? {
                continue;
            }
            let images = self.decode_sample(&frame.data)?;
            let decoded: Vec<_> =
                images.into_iter().map(|image| self.frame(image, &shown, frame.pts)).collect::<Result<_>>()?;
            let Stream::Mpeg2(mpeg2) = &mut self.stream else { break };
            if !b {
                mpeg2.anchors = mpeg2.anchors.saturating_add(1);
            }
            mpeg2.waiting.extend(decoded);
            // A reference frame shows after the B-frames that follow it.
            while mpeg2.waiting.len() > 1 {
                self.queue.push(0, 0, take_first(&mut mpeg2.waiting));
            }
        }
        Ok(())
    }

    /// A VP9 or AV1 unit in `format`; `None` while a keyframe is awaited.
    fn unit<'a>(&mut self, format: Format, key: bool, data: &'a [u8]) -> Option<Unit<'a>> {
        if self.need_key && !key {
            return None;
        }
        // All of the decoded buffer is shown.
        self.whole = Shown { coded: format.size, area: (0, 0, 0, 0), signal: format.signal, bit_depth: format.bit_depth };
        let format = FormatKey { sets: vec![format.atom], size: format.size, bit_depth: format.bit_depth, full_range: format.signal.full_range };
        Some(Unit { key, format, hdr: Hdr::default(), data })
    }

    /// A VP9 inter frame, in the format of the session that decodes it.
    fn same_format<'a>(&self, data: &'a [u8]) -> Option<Unit<'a>> {
        let session = self.session.as_ref().filter(|_| !self.need_key)?;
        Some(Unit { key: false, format: session.key.clone(), hdr: Hdr::default(), data })
    }

    /// Ends the stream: every picture still held becomes ready.
    pub fn flush(&mut self) -> Result<()> {
        let mut result = Ok(());
        if let Stream::Nals(nals) = &mut self.stream {
            let mut pictures = Vec::new();
            nals.finish(&mut pictures);
            for picture in pictures {
                result = result.and(self.picture(picture));
            }
        }
        if let Stream::Mpeg2(mpeg2) = &mut self.stream {
            mpeg2.frames.finish();
            result = self.mpeg2_frames();
        }
        if let Stream::Mpeg2(mpeg2) = &mut self.stream {
            while !mpeg2.waiting.is_empty() {
                self.queue.push(0, 0, take_first(&mut mpeg2.waiting));
            }
        }
        self.queue.drain();
        result
    }

    /// Forgets every picture, for a seek or a switch to another stream.
    /// Parameter sets and the configuration stay; decoding starts again at
    /// the next keyframe.
    pub fn reset(&mut self) {
        self.queue.clear();
        self.sink.take();
        match &mut self.stream {
            Stream::Nals(nals) => nals.reset(),
            Stream::Vp9(vp9) => vp9.reset(),
            Stream::Av1(_) | Stream::ProRes(_) => {}
            Stream::Mpeg2(mpeg2) => {
                mpeg2.frames.reset();
                mpeg2.waiting.clear();
            }
        }
        self.need_key = true;
    }

    /// The next picture in display order, if one is ready.
    pub fn receive(&mut self) -> Option<VtFrame> {
        self.queue.pop()
    }

    fn picture(&mut self, picture: Picture) -> Result<()> {
        if picture.restart {
            self.queue.drain();
        }
        if self.need_key && !picture.key {
            return Ok(());
        }
        let format = FormatKey {
            sets: picture.sets,
            size: picture.shown.coded,
            bit_depth: picture.shown.bit_depth,
            full_range: picture.shown.signal.full_range,
        };
        let unit = Unit { key: picture.key, format, hdr: picture.hdr, data: &picture.data };
        // A picture decoded for reference only is never shown.
        let place = picture.output.then_some((picture.poc, picture.reorder));
        self.submit(unit, place, picture.time, &picture.shown)
    }

    /// Decodes one unit and queues what comes out at `place`: its order
    /// count and its stream's reorder depth.
    fn submit(&mut self, unit: Unit, place: Option<(i32, u32)>, time: i64, shown: &Shown) -> Result<()> {
        if !self.prepare(&unit)? {
            return Ok(());
        }
        let images = self.decode_sample(unit.data)?;
        if let Some((poc, reorder)) = place {
            for image in images {
                let frame = self.frame(image, shown, time)?;
                self.queue.push(poc, reorder, frame);
            }
        }
        Ok(())
    }

    /// Makes the session and format description `unit` decodes with; false
    /// when it can't decode until a keyframe.
    fn prepare(&mut self, unit: &Unit) -> Result<bool> {
        if self.session.as_ref().is_some_and(|s| s.key == unit.format) {
            self.need_key &= !unit.key;
            return Ok(!self.need_key);
        }
        if self.session.is_none() && !unit.key {
            return Ok(false);
        }
        let description = describe(self.codec, &unit.format, &unit.hdr)?;
        // A session that takes the new description keeps going without a gap.
        if let Some(session) = &mut self.session
            && session.pixel_format == pixel_format(unit.format.bit_depth, unit.format.full_range)
            // SAFETY: A live session and description.
            && unsafe { ffi::VTDecompressionSessionCanAcceptFormatDescription(session.session.0, description.0) } != 0
        {
            session.description = description;
            session.key = unit.format.clone();
            self.need_key &= !unit.key;
            return Ok(!self.need_key);
        }
        if !unit.key {
            return Ok(false);
        }
        self.session = None;
        self.session = Some(Session::new(description, unit.format.clone(), &self.sink)?);
        self.need_key = false;
        Ok(true)
    }

    /// Decodes one sample with the session, waiting for it; its pictures.
    fn decode_sample(&mut self, data: &[u8]) -> Result<Vec<Cf>> {
        let session = self.session.as_ref().ok_or(Error::Unsupported("no video decoder session".into()))?;
        let sample = sample_buffer(data, &session.description)?;
        self.next_id = self.next_id.wrapping_add(1);
        let id = self.next_id;
        let mut info = 0u32;
        // Neither asynchronous nor temporal processing: the callback has run
        // when the call returns.
        // SAFETY: A live session and sample buffer; the refcon is a number.
        let status =
            unsafe { ffi::VTDecompressionSessionDecodeFrame(session.session.0, sample.0, 0, id as *mut c_void, &mut info) };
        let mut failed = (status != 0).then_some(status);
        let mut images = Vec::new();
        for output in self.sink.take() {
            if output.id != id {
                continue;
            }
            if output.status != 0 {
                failed.get_or_insert(output.status);
            }
            images.extend(output.image);
        }
        if let Some(status) = failed {
            if dead(status) {
                // A new session at the next keyframe.
                self.session = None;
                self.need_key = true;
                if let Stream::Nals(nals) = &mut self.stream {
                    nals.reset();
                }
            }
            check(status, "Decoding video")?;
        }
        Ok(images)
    }

    /// A frame of a decoded image.
    fn frame(&self, image: Cf, shown: &Shown, time: i64) -> Result<VtFrame> {
        let buffer = image.0;
        // SAFETY: A live pixel buffer from the decoder.
        let (width, height, format) = unsafe {
            (
                ffi::CVPixelBufferGetWidth(buffer) as u32,
                ffi::CVPixelBufferGetHeight(buffer) as u32,
                ffi::CVPixelBufferGetPixelFormatType(buffer),
            )
        };
        let (x, y, width, height) = vt_stream::place(shown, (width, height));
        let deep = matches!(
            format,
            ffi::kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange | ffi::kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
        );
        let bit_depth = if deep { 10 } else { 8 };
        // The frame takes the reference.
        let pixel_buffer = buffer.cast_mut();
        std::mem::forget(image);
        let signal = shown.signal;
        let mut frame = VtFrame {
            width,
            height,
            x,
            y,
            stride: width as usize * if deep { 2 } else { 1 },
            luma: Vec::new(),
            chroma: Vec::new(),
            bit_depth,
            time,
            sample_aspect: signal.sample_aspect,
            full_range: signal.full_range,
            matrix: signal.matrix,
            primaries: signal.primaries,
            transfer: signal.transfer,
            pixel_buffer,
        };
        if self.copy {
            frame.read_planes()?;
        }
        Ok(frame)
    }
}

/// The frame first in time.
fn take_first(frames: &mut Vec<VtFrame>) -> VtFrame {
    let first = frames.iter().enumerate().min_by_key(|(_, f)| f.time).map_or(0, |(i, _)| i);
    frames.remove(first)
}

/// Whether the group of pictures `data` starts is closed.
fn mpeg2_closed(data: &[u8]) -> bool {
    let at = data.windows(4).position(|w| w == [0, 0, 1, crate::mpeg2::GROUP]);
    at.is_some_and(|at| crate::mpeg2::group(&data[at + 4..]).0)
}

/// The coding type of the first MPEG-2 picture in `data`.
fn mpeg2_kind(data: &[u8]) -> Option<u8> {
    let at = data.windows(4).position(|w| w == [0, 0, 1, 0])?;
    // After the 10-bit temporal reference.
    data.get(at + 5).map(|b| b >> 3 & 7)
}

impl Drop for VtDecoder {
    fn drop(&mut self) {
        // The session goes before the sink its callback writes to.
        self.session = None;
    }
}

/// A sample buffer holding a copy of `data`.
fn sample_buffer(data: &[u8], description: &Cf) -> Result<Cf> {
    let mut block: CFTypeRef = std::ptr::null();
    // SAFETY: CoreMedia allocates the block; `data` is copied into it within its length.
    unsafe {
        check(
            ffi::CMBlockBufferCreateWithMemoryBlock(
                std::ptr::null(),
                std::ptr::null_mut(),
                data.len(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                data.len(),
                ffi::kCMBlockBufferAssureMemoryNowFlag,
                &mut block,
            ),
            "Allocating a sample",
        )?;
        let block = Cf::owned(block).ok_or(Error::Unsupported("no sample block".into()))?;
        check(ffi::CMBlockBufferReplaceDataBytes(data.as_ptr().cast(), block.0, 0, data.len()), "Filling a sample")?;
        let mut sample: CFTypeRef = std::ptr::null();
        let size = data.len();
        check(
            ffi::CMSampleBufferCreate(
                std::ptr::null(),
                block.0,
                1,
                std::ptr::null(),
                std::ptr::null_mut(),
                description.0,
                1,
                0,
                std::ptr::null(),
                1,
                &size,
                &mut sample,
            ),
            "Making a sample",
        )?;
        Cf::owned(sample).ok_or(Error::Unsupported("no sample buffer".into()))
    }
}

// Run on a Mac: cargo test --lib --no-default-features macos::vt_decode -- --ignored --test-threads=1
#[cfg(test)]
mod tests {
    use std::sync::mpsc::sync_channel;

    use super::*;
    use crate::bitstream::{self, ParameterSets};
    use crate::codec::RateControl;
    use crate::macos::video::{annex_b, VideoEncoder, VideoSettings};
    use crate::mux::MuxMsg;

    const WIDTH: u32 = 320;
    // Not a whole number of macroblocks or coding tree blocks: the stream is cropped.
    const HEIGHT: u32 = 180;
    const FRAMES: usize = 48;
    const FRAME: i64 = 333_333;

    /// Luma of frame `i`, far from its neighbours'.
    fn level(i: usize) -> u32 {
        40 + (i as u32 * 37) % 160
    }

    /// Frame `i`: its level with a checkerboard 16 brighter on half of it,
    /// grey chroma; NV12 or P010.
    fn picture(i: usize, ten_bit: bool) -> Cf {
        let format = if ten_bit {
            ffi::kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
        } else {
            ffi::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        };
        let surface = Cf::dictionary(&[]);
        // SAFETY: A new pixel buffer, written within the plane sizes it reports while locked.
        unsafe {
            let attributes = Cf::dictionary(&[(ffi::kCVPixelBufferIOSurfacePropertiesKey, surface.0)]);
            let mut buffer: CFTypeRef = std::ptr::null();
            let status = ffi::CVPixelBufferCreate(std::ptr::null(), WIDTH as usize, HEIGHT as usize, format, attributes.0, &mut buffer);
            assert_eq!(status, 0);
            assert_eq!(ffi::CVPixelBufferLockBaseAddress(buffer, 0), 0);
            let bytes = if ten_bit { 2 } else { 1 };
            for plane in 0..2 {
                let base = ffi::CVPixelBufferGetBaseAddressOfPlane(buffer, plane).cast::<u8>();
                let pitch = ffi::CVPixelBufferGetBytesPerRowOfPlane(buffer, plane);
                for y in 0..ffi::CVPixelBufferGetHeightOfPlane(buffer, plane) {
                    let row = std::slice::from_raw_parts_mut(base.add(y * pitch), WIDTH as usize * bytes);
                    for x in 0..WIDTH as usize {
                        let value = if plane == 1 { 128 } else { level(i) + if (x / 8 + y / 8) % 2 == 1 { 16 } else { 0 } };
                        if ten_bit {
                            row[x * 2..x * 2 + 2].copy_from_slice(&((value << 2 << 6) as u16).to_le_bytes());
                        } else {
                            row[x] = value as u8;
                        }
                    }
                }
            }
            ffi::CVPixelBufferUnlockBaseAddress(buffer, 0);
            Cf(buffer)
        }
    }

    /// Encodes the frames with the recorder's encoder: Annex B access units
    /// and their times, no B-frames.
    fn encode_plain(codec: VideoCodec) -> Vec<(Vec<u8>, i64)> {
        let (sender, receiver) = sync_channel(FRAMES * 2);
        let settings =
            VideoSettings { codec, width: WIDTH, height: HEIGHT, fps: 30, rate: RateControl::Vbr { kbps: 2000, max_kbps: 4000 }, keyframe_secs: 1, nv12: false };
        let encoder = VideoEncoder::new(&settings, sender).unwrap();
        for i in 0..FRAMES {
            encoder.encode(&picture(i, false), i as i64 * FRAME, i == 0).unwrap();
        }
        encoder.finish().unwrap();
        receiver
            .try_iter()
            .filter_map(|message| match message {
                MuxMsg::Video(packet) => Some((packet.data, packet.pts)),
                _ => None,
            })
            .collect()
    }

    struct Collected {
        codec: VideoCodec,
        packets: Mutex<Vec<(Vec<u8>, i64)>>,
    }

    unsafe extern "C" fn collect(refcon: *mut c_void, _frame: *mut c_void, status: OSStatus, _flags: u32, sample: CFTypeRef) {
        // SAFETY: The refcon is the collection, alive while the session is; the sample is live.
        let collected = unsafe { &*(refcon as *const Collected) };
        if status == 0 && !sample.is_null()
            && let Some(packet) = unsafe { annex_b(collected.codec, sample) }
        {
            collected.packets.lock().unwrap().push((packet.data, packet.pts));
        }
    }

    /// Encodes the frames with B-frames, in decoding order; `None` where
    /// this Mac has no such encoder.
    fn encode_reordered(codec: VideoCodec, ten_bit: bool) -> Option<Vec<(Vec<u8>, i64)>> {
        let collected = Collected { codec, packets: Mutex::new(Vec::new()) };
        let codec_type = if codec == VideoCodec::Hevc { ffi::kCMVideoCodecType_HEVC } else { ffi::kCMVideoCodecType_H264 };
        // SAFETY: Session calls on a live session; the collection outlives it.
        unsafe {
            let specification = Cf::dictionary(&[(
                ffi::kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder,
                ffi::boolean(true),
            )]);
            let mut session: CFTypeRef = std::ptr::null();
            let status = ffi::VTCompressionSessionCreate(
                std::ptr::null(),
                WIDTH as i32,
                HEIGHT as i32,
                codec_type,
                specification.0,
                std::ptr::null(),
                std::ptr::null(),
                Some(collect),
                (&raw const collected).cast_mut().cast(),
                &mut session,
            );
            if status != 0 {
                return None;
            }
            let session = Cf(session);
            let profile = match (codec, ten_bit) {
                (VideoCodec::Hevc, true) => ffi::kVTProfileLevel_HEVC_Main10_AutoLevel,
                (VideoCodec::Hevc, false) => ffi::kVTProfileLevel_HEVC_Main_AutoLevel,
                _ => ffi::kVTProfileLevel_H264_High_AutoLevel,
            };
            let rate = Cf::i32(2_000_000);
            let ok = ffi::VTSessionSetProperty(session.0, ffi::kVTCompressionPropertyKey_ProfileLevel, profile) == 0
                && ffi::VTSessionSetProperty(session.0, ffi::kVTCompressionPropertyKey_AllowFrameReordering, ffi::boolean(true)) == 0
                && ffi::VTSessionSetProperty(session.0, ffi::kVTCompressionPropertyKey_AverageBitRate, rate.0) == 0
                && ffi::VTCompressionSessionPrepareToEncodeFrames(session.0) == 0;
            for i in 0..FRAMES {
                if !ok {
                    break;
                }
                let image = picture(i, ten_bit);
                let mut flags = 0;
                let pts = CmTime::from_hns(i as i64 * FRAME);
                let status = ffi::VTCompressionSessionEncodeFrame(
                    session.0,
                    image.0,
                    pts,
                    CmTime::INVALID,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    &mut flags,
                );
                assert_eq!(status, 0);
            }
            ffi::VTCompressionSessionCompleteFrames(session.0, CmTime::INVALID);
            ffi::VTCompressionSessionInvalidate(session.0);
            if !ok {
                return None;
            }
        }
        Some(collected.packets.into_inner().unwrap())
    }

    /// What came out: time, visible size, bit depth and mean luma on the
    /// 8-bit scale.
    type Seen = Vec<(i64, (u32, u32), u8, f64)>;

    fn take(decoder: &mut VtDecoder, out: &mut Seen) {
        while let Some(frame) = decoder.receive() {
            assert_eq!(frame.luma.len(), frame.stride * frame.height as usize);
            assert_eq!(frame.chroma.len(), frame.stride * frame.height as usize / 2);
            let mean = if frame.bit_depth > 8 {
                let samples = frame.luma.as_chunks::<2>().0;
                samples.iter().map(|s| (u16::from_le_bytes(*s) >> 8) as f64).sum::<f64>() / samples.len() as f64
            } else {
                frame.luma.iter().map(|&v| v as f64).sum::<f64>() / frame.luma.len() as f64
            };
            out.push((frame.time, (frame.width, frame.height), frame.bit_depth, mean));
        }
    }

    /// Decodes the packets as Annex B, or with a record after rewriting
    /// them as MP4 samples.
    fn decode(codec: VideoCodec, packets: &[(Vec<u8>, i64)], with_record: bool) -> Seen {
        let mut decoder = VtDecoder::new(codec).unwrap();
        let mut samples = Vec::new();
        if with_record {
            let mut sets = ParameterSets::default();
            for (data, time) in packets {
                let mut sample = Vec::new();
                bitstream::to_sample(codec, data, &mut sets, &mut sample);
                samples.push((sample, *time));
            }
            let record = if codec == VideoCodec::Hevc { bitstream::hvcc(&sets) } else { bitstream::avcc(&sets) };
            decoder.configure(&record.unwrap()).unwrap();
        }
        let mut out = Vec::new();
        for (data, time) in if with_record { &samples } else { packets } {
            decoder.decode(data, *time).unwrap();
            take(&mut decoder, &mut out);
        }
        decoder.flush().unwrap();
        take(&mut decoder, &mut out);
        out
    }

    /// Every frame, in display order, at its size and with its own picture.
    fn check(shown: &Seen, ten_bit: bool) {
        let times: Vec<i64> = shown.iter().map(|s| s.0).collect();
        assert_eq!(times, (0..FRAMES as i64).map(|i| i * FRAME).collect::<Vec<_>>());
        for &(time, size, depth, mean) in shown {
            assert_eq!(size, (WIDTH, HEIGHT));
            assert_eq!(depth, if ten_bit { 10 } else { 8 });
            let expected = level((time / FRAME) as usize) as f64 + 8.;
            assert!((mean - expected).abs() < 10., "frame at {time}: luma {mean:.1}, made with {expected}");
        }
    }

    #[test]
    #[ignore = "needs a Mac"]
    fn decodes_its_own_h264_and_hevc() {
        for codec in [VideoCodec::H264, VideoCodec::Hevc] {
            let packets = encode_plain(codec);
            assert_eq!(packets.len(), FRAMES);
            check(&decode(codec, &packets, false), false);
            check(&decode(codec, &packets, true), false);

            // A reset drops what's held and waits for the next keyframe, one second in.
            let mut decoder = VtDecoder::new(codec).unwrap();
            let mut out = Vec::new();
            for (i, (data, time)) in packets.iter().enumerate() {
                if i == 10 {
                    decoder.reset();
                }
                decoder.decode(data, *time).unwrap();
                take(&mut decoder, &mut out);
            }
            decoder.flush().unwrap();
            take(&mut decoder, &mut out);
            let key = |data: &[u8]| {
                bitstream::nal_units(data).any(|n| match codec {
                    VideoCodec::Hevc => (16..=23).contains(&((n[0] >> 1) & 0x3f)),
                    _ => n[0] & 0x1f == 5,
                })
            };
            let next_key = packets.iter().skip(10).position(|p| key(&p.0)).map_or(FRAMES, |i| i + 10) as i64;
            let resumed: Vec<i64> = out.iter().map(|s| s.0 / FRAME).filter(|&i| i >= 10).collect();
            assert_eq!(resumed, (next_key..FRAMES as i64).collect::<Vec<_>>());

            // Without copies the pixel buffer still reads.
            let mut decoder = VtDecoder::new(codec).unwrap();
            decoder.copy_planes(false);
            decoder.decode(&packets[0].0, 0).unwrap();
            decoder.flush().unwrap();
            let mut frame = decoder.receive().unwrap();
            assert!(frame.luma.is_empty() && !frame.pixel_buffer.is_null());
            frame.read_planes().unwrap();
            assert_eq!(frame.luma.len(), (WIDTH * HEIGHT) as usize);
            eprintln!("{codec:?}: {} frames, matrix {} range {}", packets.len(), frame.matrix, frame.full_range);
        }
    }

    #[test]
    #[ignore = "needs a Mac"]
    fn puts_b_frames_in_display_order() {
        for codec in [VideoCodec::H264, VideoCodec::Hevc] {
            let Some(packets) = encode_reordered(codec, false) else {
                eprintln!("{codec:?}: no encoder with B-frames here");
                continue;
            };
            assert_eq!(packets.len(), FRAMES);
            let reordered = packets.windows(2).any(|w| w[1].1 < w[0].1);
            eprintln!("{codec:?}: B-frames {reordered}");
            check(&decode(codec, &packets, false), false);
            check(&decode(codec, &packets, true), false);
        }
    }

    #[test]
    #[ignore = "needs a Mac"]
    fn decodes_ten_bit_hevc() {
        let Some(packets) = encode_reordered(VideoCodec::Hevc, true) else {
            eprintln!("no 10-bit HEVC encoder here");
            return;
        };
        check(&decode(VideoCodec::Hevc, &packets, false), true);
    }

    /// Progressive ProRes of every profile comes out as the CPU decodes it,
    /// give or take a few levels of 10 bits; interlaced ProRes is turned down.
    #[test]
    #[ignore = "needs a Mac"]
    fn decodes_prores_as_the_cpu_does() {
        let files: [&[u8]; 5] = [
            include_bytes!("../prores/testdata/hq.mov"),
            include_bytes!("../prores/testdata/proxy.mov"),
            include_bytes!("../prores/testdata/4444.mov"),
            include_bytes!("../prores/testdata/xq.mov"),
            include_bytes!("../prores/testdata/interlaced.mkv"),
        ];
        for (i, data) in files.iter().enumerate() {
            let mut demuxer = crate::Demuxer::open(std::io::Cursor::new(data.to_vec())).unwrap();
            let video = |t: &&crate::Track| matches!(t.kind, crate::TrackKind::Video { .. });
            let track = demuxer.tracks().iter().find(video).unwrap().clone();
            let (mut vt, mut cpu) = (VtDecoder::new(VideoCodec::ProRes).unwrap(), crate::prores::ProResDecoder::new());
            vt.configure(&track.config).unwrap();
            while let Some(packet) = demuxer.read().unwrap() {
                if packet.track != track.id {
                    continue;
                }
                if i == 4 {
                    assert!(vt.decode(&packet.data, packet.pts).is_err());
                    break;
                }
                vt.decode(&packet.data, packet.pts).unwrap();
                cpu.decode(&packet.data, packet.pts).unwrap();
                let (a, b) = (vt.receive().unwrap(), cpu.receive().unwrap());
                assert_eq!((a.width, a.height, a.bit_depth), (b.width, b.height, 10), "file {i}");
                let row = a.width as usize * 2;
                let rows = |plane: &[u8], stride: usize, n: usize| -> Vec<u16> {
                    let lines = plane.chunks_exact(stride).take(n);
                    let words = lines.flat_map(|r| r[..row].as_chunks::<2>().0.iter());
                    words.map(|w| u16::from_le_bytes(*w) >> 6).collect()
                };
                let h = a.height as usize;
                let got = [rows(&a.luma, a.stride, h), rows(&a.chroma, a.stride, h / 2)].concat();
                let want = [rows(b.luma(), b.stride(), h), rows(b.chroma(), b.stride(), h / 2)].concat();
                let worst = got.iter().zip(&want).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
                eprintln!("file {i}: {worst} apart at most");
                assert!(worst <= 8, "file {i}: {worst}");
            }
        }
    }

    #[test]
    #[ignore = "needs a Mac"]
    fn says_what_it_cannot_decode() {
        for codec in [VideoCodec::Vp9, VideoCodec::Av1] {
            match VtDecoder::new(codec) {
                Ok(_) => eprintln!("{codec:?}: available"),
                Err(Error::Unsupported(why)) => eprintln!("{codec:?}: {why}"),
                Err(other) => panic!("{codec:?}: {other}"),
            }
        }
    }
}
