//! H.264 and HEVC on the Mac's media engine, through VideoToolbox, and VP8
//! and VP9 on the CPU.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::Mutex;

use super::ffi::{self, check, Cf, CmTime, CFTypeRef, OSStatus};
use crate::codec::{RateControl, VideoCodec};
use crate::error::{Error, Result};
use crate::mux::{Packet, MuxMsg};

/// Where the encoder's callback sends its packets.
struct Sink {
    codec: VideoCodec,
    mux: SyncSender<MuxMsg>,
    dropped: AtomicU64,
    failed: Mutex<Option<OSStatus>>,
}

/// A VideoToolbox session.
pub(crate) struct Vt {
    session: Cf,
    sink: *mut Sink,
    name: &'static str,
}

// SAFETY: A compression session takes frames from any thread; the sink is
// shared only with its callback.
unsafe impl Send for Vt {}

/// The video encoder of a recording or an export.
pub(crate) enum VideoEncoder {
    Vt(Vt),
    Cpu(Cpu),
}

impl VideoEncoder {
    /// VideoToolbox for H.264 and HEVC, the CPU for VP8 and VP9.
    pub fn new(settings: &VideoSettings, mux: SyncSender<MuxMsg>) -> Result<Self> {
        match settings.codec {
            VideoCodec::Vp8 | VideoCodec::Vp9 => Ok(Self::Cpu(Cpu::new(settings, mux)?)),
            _ => Ok(Self::Vt(Vt::new(settings, mux)?)),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Vt(e) => e.name(),
            Self::Cpu(e) => e.name,
        }
    }

    /// Frames the encoder dropped.
    pub fn dropped(&self) -> u64 {
        match self {
            Self::Vt(e) => e.dropped(),
            Self::Cpu(e) => e.dropped.load(Ordering::Relaxed),
        }
    }

    /// Encodes a captured `CVPixelBuffer` at `pts` (100 ns).
    pub fn encode(&self, image: &Cf, pts: i64, keyframe: bool) -> Result<()> {
        match self {
            Self::Vt(e) => e.encode(image, pts, keyframe),
            Self::Cpu(e) => e.encode(image, pts, keyframe),
        }
    }

    /// Encodes an NV12 frame at `pts` (100 ns): luma rows then chroma rows,
    /// `stride` bytes apart, of the encoder's size.
    pub fn encode_nv12(&self, nv12: &[u8], stride: usize, size: (u32, u32), pts: i64) -> Result<()> {
        match self {
            Self::Vt(e) => e.encode_nv12(nv12, stride, size, pts),
            Self::Cpu(e) => {
                let rows = size.1 as usize + (size.1 as usize).div_ceil(2);
                if stride < size.0 as usize || nv12.len() < stride * rows {
                    return Err(Error::Unsupported("an NV12 frame smaller than its size".into()));
                }
                e.send(Frame { nv12: nv12.to_vec(), stride, pts, key: false }, false)
            }
        }
    }

    /// Waits for every frame to come out and ends the video track.
    pub fn finish(self) -> Result<()> {
        match self {
            Self::Vt(e) => e.finish(),
            Self::Cpu(e) => e.finish(),
        }
    }
}

/// A frame for the CPU encoder.
struct Frame {
    nv12: Vec<u8>,
    stride: usize,
    pts: i64,
    key: bool,
}

/// VP8 or VP9 on the CPU: frames are copied out of their buffers and encoded
/// on a thread of their own, which sends the packets on.
pub(crate) struct Cpu {
    name: &'static str,
    queue: Option<std::sync::mpsc::SyncSender<Frame>>,
    thread: Option<std::thread::JoinHandle<Result<()>>>,
    dropped: AtomicU64,
    size: (usize, usize),
}

impl Cpu {
    fn new(s: &VideoSettings, mux: SyncSender<MuxMsg>) -> Result<Self> {
        use crate::soft::{Library, Preset, SoftCodec};
        let preset = if s.nv12 { Preset::Medium } else { Preset::Veryfast };
        let keyint = s.keyint.max(1);
        let library = if s.codec == VideoCodec::Vp8 { Library::Vp8 } else { Library::Vp9 };
        let mut codec = SoftCodec::new(library, s.width, s.height, s.fps, keyint, preset, (s.rate, 0))?;
        let (width, height) = (s.width as usize, s.height as usize);
        let (queue, frames) = std::sync::mpsc::sync_channel::<Frame>(3);
        let thread = std::thread::Builder::new()
            .name(format!("telecine {}", library.name()))
            .spawn(move || {
                let mut packets = Vec::new();
                let result = (|| {
                    for f in frames {
                        let (y, uv) = f.nv12.split_at(f.stride * height);
                        if f.key {
                            codec.request_key();
                        }
                        // SAFETY: Both planes are borrowed for the call.
                        unsafe { codec.encode(y.as_ptr(), f.stride, uv.as_ptr(), f.stride, f.pts, &mut packets) }?;
                        for packet in packets.drain(..) {
                            mux.send(MuxMsg::Video(packet)).map_err(|_| Error::Stopped("the file writer"))?;
                        }
                    }
                    // The frames the lookahead still holds.
                    while let Some(packet) = codec.drain()? {
                        mux.send(MuxMsg::Video(packet)).map_err(|_| Error::Stopped("the file writer"))?;
                    }
                    Ok(())
                })();
                let _ = mux.send(MuxMsg::VideoEnd);
                result
            })
            .map_err(Error::Io)?;
        let name = library.name();
        Ok(Self { name, queue: Some(queue), thread: Some(thread), dropped: AtomicU64::new(0), size: (width, height) })
    }

    /// Copies a captured NV12 buffer out and queues it, or drops it while
    /// the encoder is behind.
    fn encode(&self, image: &Cf, pts: i64, key: bool) -> Result<()> {
        // SAFETY: The buffer is locked for reading while its planes are read,
        // each within the rows and bytes per row it reports.
        let frame = unsafe {
            let buffer = image.0;
            if ffi::CVPixelBufferGetPlaneCount(buffer) != 2 || ffi::CVPixelBufferLockBaseAddress(buffer, 1) != 0 {
                return Err(Error::Unsupported("a captured frame that isn't NV12".into()));
            }
            let (width, height) = self.size;
            let stride = width.next_multiple_of(2);
            let rows = height.next_multiple_of(2);
            let mut nv12 = vec![0u8; stride * rows * 3 / 2];
            let (luma, chroma) = nv12.split_at_mut(stride * height);
            for (plane, out, count) in [(0, luma, height), (1, chroma, rows / 2)] {
                let base = ffi::CVPixelBufferGetBaseAddressOfPlane(buffer, plane).cast::<u8>();
                let pitch = ffi::CVPixelBufferGetBytesPerRowOfPlane(buffer, plane);
                if base.is_null() {
                    continue;
                }
                for row in 0..count.min(ffi::CVPixelBufferGetHeightOfPlane(buffer, plane)) {
                    let to = out[row * stride..].as_mut_ptr();
                    std::ptr::copy_nonoverlapping(base.add(row * pitch), to, stride.min(pitch));
                }
            }
            ffi::CVPixelBufferUnlockBaseAddress(buffer, 1);
            Frame { nv12, stride, pts, key }
        };
        self.send(frame, true)
    }

    fn send(&self, frame: Frame, may_drop: bool) -> Result<()> {
        let queue = self.queue.as_ref().ok_or(Error::Stopped("the encoder"))?;
        if !may_drop {
            return queue.send(frame).map_err(|_| Error::Stopped("the encoder"));
        }
        match queue.try_send(frame) {
            Ok(()) => Ok(()),
            Err(std::sync::mpsc::TrySendError::Full(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(std::sync::mpsc::TrySendError::Disconnected(_)) => Err(Error::Stopped("the encoder")),
        }
    }

    fn finish(mut self) -> Result<()> {
        self.queue = None;
        match self.thread.take() {
            Some(thread) => thread.join().map_err(|_| Error::Stopped("the encoder"))?,
            None => Ok(()),
        }
    }
}

impl Drop for Cpu {
    fn drop(&mut self) {
        self.queue = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub(crate) struct VideoSettings {
    pub codec: VideoCodec,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub rate: RateControl,
    /// Frames from one keyframe to the next.
    pub keyint: u32,
    /// Frames come as NV12 through [`VideoEncoder::encode_nv12`], tagged
    /// BT.709, and the encoder may take its time; else as captured
    /// `CVPixelBuffer`s in real time.
    pub nv12: bool,
}

impl Vt {
    fn new(settings: &VideoSettings, mux: SyncSender<MuxMsg>) -> Result<Self> {
        let (codec_type, name) = match settings.codec {
            VideoCodec::H264 => (ffi::kCMVideoCodecType_H264, "VideoToolbox H.264"),
            VideoCodec::Hevc => (ffi::kCMVideoCodecType_HEVC, "VideoToolbox HEVC"),
            other => return Err(Error::Unsupported(format!("{other:?} isn't encoded on macOS"))),
        };
        // SAFETY: Constants of VideoToolbox.
        let specification = Cf::dictionary(&[(
            unsafe { ffi::kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder },
            ffi::boolean(true),
        )]);
        let sink = Box::into_raw(Box::new(Sink {
            codec: settings.codec,
            mux,
            dropped: AtomicU64::new(0),
            failed: Mutex::new(None),
        }));
        // NV12 buffers of the encoder's size, which its pool hands out.
        let source = settings.nv12.then(|| {
            let format = Cf::i32(ffi::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange as i32);
            let (width, height) = (Cf::i32(settings.width as i32), Cf::i32(settings.height as i32));
            let surface = Cf::dictionary(&[]);
            // SAFETY: Constants of CoreVideo.
            unsafe {
                Cf::dictionary(&[
                    (ffi::kCVPixelBufferPixelFormatTypeKey, format.0),
                    (ffi::kCVPixelBufferWidthKey, width.0),
                    (ffi::kCVPixelBufferHeightKey, height.0),
                    (ffi::kCVPixelBufferIOSurfacePropertiesKey, surface.0),
                ])
            }
        });
        let mut session: CFTypeRef = std::ptr::null();
        // SAFETY: The sink lives until the session is invalidated.
        let status = unsafe {
            ffi::VTCompressionSessionCreate(
                std::ptr::null(),
                settings.width as i32,
                settings.height as i32,
                codec_type,
                specification.0,
                source.as_ref().map_or(std::ptr::null(), |s| s.0),
                std::ptr::null(),
                Some(output),
                sink.cast(),
                &mut session,
            )
        };
        if let Err(err) = check(status, "Opening the video encoder") {
            // SAFETY: No session took the sink.
            drop(unsafe { Box::from_raw(sink) });
            return Err(err);
        }
        let encoder = Self { session: Cf(session), sink, name };
        encoder.configure(settings)?;
        // SAFETY: A live session.
        check(unsafe { ffi::VTCompressionSessionPrepareToEncodeFrames(encoder.session.0) }, "Preparing the video encoder")?;
        Ok(encoder)
    }

    fn set(&self, key: CFTypeRef, value: CFTypeRef) -> OSStatus {
        // SAFETY: A live session; the value is retained by it.
        unsafe { ffi::VTSessionSetProperty(self.session.0, key, value) }
    }

    fn configure(&self, s: &VideoSettings) -> Result<()> {
        // SAFETY: The keys are constants of VideoToolbox.
        unsafe {
            let profile = match s.codec {
                VideoCodec::Hevc => ffi::kVTProfileLevel_HEVC_Main_AutoLevel,
                _ => ffi::kVTProfileLevel_H264_High_AutoLevel,
            };
            check(self.set(ffi::kVTCompressionPropertyKey_RealTime, ffi::boolean(!s.nv12)), "Setting real-time encoding")?;
            if s.nv12 {
                // The frames are BT.709 limited range, as on Windows.
                let _ = self.set(ffi::kVTCompressionPropertyKey_ColorPrimaries, ffi::kCVImageBufferColorPrimaries_ITU_R_709_2);
                let _ = self.set(ffi::kVTCompressionPropertyKey_TransferFunction, ffi::kCVImageBufferTransferFunction_ITU_R_709_2);
                let _ = self.set(ffi::kVTCompressionPropertyKey_YCbCrMatrix, ffi::kCVImageBufferYCbCrMatrix_ITU_R_709_2);
            }
            check(self.set(ffi::kVTCompressionPropertyKey_ProfileLevel, profile), "Setting the profile")?;
            // No B-frames: decode order is presentation order.
            check(
                self.set(ffi::kVTCompressionPropertyKey_AllowFrameReordering, ffi::boolean(false)),
                "Turning off B-frames",
            )?;
            let fps = Cf::i32(s.fps as i32);
            let _ = self.set(ffi::kVTCompressionPropertyKey_ExpectedFrameRate, fps.0);
            // Some encoders, such as the software one on Macs without a media engine,
            // take the interval only in frames.
            let interval = Cf::f64(s.keyint.max(1) as f64 / s.fps.max(1) as f64);
            let frames = Cf::i32(s.keyint.clamp(1, i32::MAX as u32) as i32);
            let by_time = self.set(ffi::kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration, interval.0);
            let by_count = self.set(ffi::kVTCompressionPropertyKey_MaxKeyFrameInterval, frames.0);
            if by_time != 0 {
                check(by_count, "Setting the keyframe interval")?;
            }

            let average = |kbps: u32| {
                let bits = Cf::i32((kbps as u64 * 1000).min(i32::MAX as u64) as i32);
                check(self.set(ffi::kVTCompressionPropertyKey_AverageBitRate, bits.0), "Setting the bitrate")
            };
            // A ceiling in bytes over one second.
            let ceiling = |kbps: u32| {
                let bytes = Cf::i32((kbps as u64 * 1000 / 8).min(i32::MAX as u64) as i32);
                let second = Cf::f64(1.0);
                let limits = Cf::array(&[bytes.0, second.0]);
                check(self.set(ffi::kVTCompressionPropertyKey_DataRateLimits, limits.0), "Setting the bitrate ceiling")
            };
            let quality = |q: f64| {
                let value = Cf::f64(q.clamp(0.0, 1.0));
                check(self.set(ffi::kVTCompressionPropertyKey_Quality, value.0), "Setting the quality")
            };
            // Quantizer scales (0 best, 51 worst) as VideoToolbox's 0-1 quality.
            let from_qp = |qp: u8| 1.0 - qp.min(51) as f64 / 51.0;
            match s.rate {
                RateControl::Cbr { kbps } => {
                    let bits = Cf::i32((kbps as u64 * 1000).min(i32::MAX as u64) as i32);
                    // macOS 13 holds the rate exactly; older ones average it under a ceiling.
                    if self.set(Cf::string(c"ConstantBitRate").0, bits.0) != 0 {
                        average(kbps)?;
                        ceiling(kbps)?;
                    }
                }
                RateControl::Vbr { kbps, max_kbps } => {
                    average(kbps)?;
                    ceiling(max_kbps.max(kbps))?;
                }
                RateControl::Quality(q) => quality(q.clamp(1, 100) as f64 / 100.0)?,
                RateControl::TargetQuality { cq, kbps, max_kbps } => {
                    quality(from_qp(cq))?;
                    average(kbps)?;
                    ceiling(max_kbps.max(kbps))?;
                }
                RateControl::ConstantQp(qp) => quality(from_qp(qp))?,
                RateControl::Lossless => quality(1.0)?,
            }
        }
        Ok(())
    }

    fn name(&self) -> &'static str {
        self.name
    }

    /// Frames the encoder dropped.
    fn dropped(&self) -> u64 {
        // SAFETY: The sink lives as long as the encoder.
        unsafe { &*self.sink }.dropped.load(Ordering::Relaxed)
    }

    /// Encodes a captured `CVPixelBuffer` at `pts` (100 ns).
    fn encode(&self, image: &Cf, pts: i64, keyframe: bool) -> Result<()> {
        // SAFETY: The sink lives as long as the encoder.
        if let Some(status) = *unsafe { &*self.sink }.failed.lock().unwrap() {
            check(status, "Encoding video")?;
        }
        // SAFETY: A constant of VideoToolbox.
        let properties = keyframe
            .then(|| Cf::dictionary(&[(unsafe { ffi::kVTEncodeFrameOptionKey_ForceKeyFrame }, ffi::boolean(true))]));
        let mut flags = 0u32;
        // SAFETY: A live session and pixel buffer; the session retains the buffer.
        let status = unsafe {
            ffi::VTCompressionSessionEncodeFrame(
                self.session.0,
                image.0,
                CmTime::from_hns(pts),
                CmTime::INVALID,
                properties.as_ref().map_or(std::ptr::null(), |p| p.0),
                std::ptr::null_mut(),
                &mut flags,
            )
        };
        check(status, "Encoding video")
    }

    /// Encodes an NV12 frame at `pts` (100 ns): luma rows then chroma rows,
    /// `stride` bytes apart, of the encoder's size. The frame is copied into a
    /// buffer from the encoder's pool, which the encoder holds until it is done.
    fn encode_nv12(&self, nv12: &[u8], stride: usize, (width, height): (u32, u32), pts: i64) -> Result<()> {
        let (width, height) = (width as usize, height as usize);
        if nv12.len() < stride * height * 3 / 2 {
            return Err(Error::Unsupported("an NV12 frame smaller than its size".into()));
        }
        // SAFETY: A live session. The pool can change when the session
        // resets, so it is asked for each frame; it isn't retained.
        let pool = unsafe { ffi::VTCompressionSessionGetPixelBufferPool(self.session.0) };
        let mut buffer: CFTypeRef = std::ptr::null();
        // SAFETY: The pool is live; a buffer comes back retained, or the
        // attributes ask CoreVideo for one alike.
        let status = unsafe {
            if pool.is_null() {
                let surface = Cf::dictionary(&[]);
                let attributes = Cf::dictionary(&[(ffi::kCVPixelBufferIOSurfacePropertiesKey, surface.0)]);
                ffi::CVPixelBufferCreate(
                    std::ptr::null(),
                    width,
                    height,
                    ffi::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                    attributes.0,
                    &mut buffer,
                )
            } else {
                ffi::CVPixelBufferPoolCreatePixelBuffer(std::ptr::null(), pool, &mut buffer)
            }
        };
        check(status, "Getting a frame buffer for the encoder")?;
        let buffer = Cf::owned(buffer).ok_or(Error::Unsupported("the encoder gave no frame buffer".into()))?;
        // SAFETY: The buffer is locked while its planes are written, each
        // within the rows and bytes per row it reports.
        unsafe {
            let format = ffi::CVPixelBufferGetPixelFormatType(buffer.0);
            if ffi::CVPixelBufferGetPlaneCount(buffer.0) != 2
                || !matches!(
                    format,
                    ffi::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange | ffi::kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                )
                || ffi::CVPixelBufferGetWidth(buffer.0) < width
                || ffi::CVPixelBufferGetHeight(buffer.0) < height
            {
                return Err(Error::Unsupported(format!("the encoder's frame buffers are {format:#x}, not NV12 of the size")));
            }
            check(ffi::CVPixelBufferLockBaseAddress(buffer.0, 0), "Locking a frame buffer")?;
            let (luma, chroma) = nv12.split_at(stride * height);
            for (plane, source, rows) in [(0, luma, height), (1, chroma, height / 2)] {
                let base = ffi::CVPixelBufferGetBaseAddressOfPlane(buffer.0, plane).cast::<u8>();
                let pitch = ffi::CVPixelBufferGetBytesPerRowOfPlane(buffer.0, plane);
                let rows = rows.min(ffi::CVPixelBufferGetHeightOfPlane(buffer.0, plane));
                if base.is_null() || pitch < width {
                    continue;
                }
                for row in 0..rows {
                    std::ptr::copy_nonoverlapping(source[row * stride..].as_ptr(), base.add(row * pitch), width);
                }
            }
            ffi::CVPixelBufferUnlockBaseAddress(buffer.0, 0);
        }
        self.encode(&buffer, pts, false)
    }

    /// Waits for every frame to come out and ends the video track.
    fn finish(self) -> Result<()> {
        // SAFETY: A live session; the sink lives as long as the encoder.
        let status = unsafe { ffi::VTCompressionSessionCompleteFrames(self.session.0, CmTime::INVALID) };
        let sink = unsafe { &*self.sink };
        let _ = sink.mux.send(MuxMsg::VideoEnd);
        check(status, "Finishing the video")?;
        if let Some(status) = *sink.failed.lock().unwrap() {
            check(status, "Encoding video")?;
        }
        Ok(())
    }
}

impl Drop for Vt {
    fn drop(&mut self) {
        // SAFETY: Invalidating stops the callbacks, so the sink can go after it.
        unsafe {
            ffi::VTCompressionSessionInvalidate(self.session.0);
            drop(Box::from_raw(self.sink));
        }
    }
}

unsafe extern "C" fn output(refcon: *mut c_void, _frame: *mut c_void, status: OSStatus, flags: u32, sample: CFTypeRef) {
    // SAFETY: The refcon is the sink, alive while the session is.
    let sink = unsafe { &*(refcon as *const Sink) };
    if status != 0 {
        sink.failed.lock().unwrap().get_or_insert(status);
        return;
    }
    if flags & ffi::kVTEncodeInfo_FrameDropped != 0 || sample.is_null() {
        sink.dropped.fetch_add(1, Ordering::Relaxed);
        return;
    }
    // SAFETY: A live sample buffer for the length of the callback.
    if let Some(packet) = unsafe { annex_b(sink.codec, sample) } {
        // A closed writer ends the recording elsewhere.
        let _ = sink.mux.send(MuxMsg::Video(packet));
    }
}

type ParameterSetAt =
    unsafe extern "C" fn(CFTypeRef, usize, *mut *const u8, *mut usize, *mut usize, *mut i32) -> OSStatus;

/// The coded frame as Annex B, with the parameter sets in front of keyframes.
///
/// # Safety
///
/// `sample` must be a live `CMSampleBuffer` from the encoder.
pub(super) unsafe fn annex_b(codec: VideoCodec, sample: CFTypeRef) -> Option<Packet> {
    unsafe {
        let pts = ffi::CMSampleBufferGetPresentationTimeStamp(sample).hns()?;
        let not_sync = ffi::attachment(sample, ffi::kCMSampleAttachmentKey_NotSync);
        let key = not_sync.is_null() || ffi::CFBooleanGetValue(not_sync) == 0;
        let block = ffi::CMSampleBufferGetDataBuffer(sample);
        if block.is_null() {
            return None;
        }
        let length = ffi::CMBlockBufferGetDataLength(block);
        let mut coded = vec![0u8; length];
        if ffi::CMBlockBufferCopyDataBytes(block, 0, length, coded.as_mut_ptr().cast()) != 0 {
            return None;
        }

        let description = ffi::CMSampleBufferGetFormatDescription(sample);
        let set_at: ParameterSetAt = match codec {
            VideoCodec::Hevc => ffi::CMVideoFormatDescriptionGetHEVCParameterSetAtIndex,
            _ => ffi::CMVideoFormatDescriptionGetH264ParameterSetAtIndex,
        };
        let (mut count, mut prefix) = (0usize, 4i32);
        if !description.is_null() {
            set_at(description, 0, std::ptr::null_mut(), std::ptr::null_mut(), &mut count, &mut prefix);
        }
        let prefix = if (1..=4).contains(&prefix) { prefix as usize } else { 4 };

        let mut data = Vec::with_capacity(length + 256);
        if key {
            for index in 0..count {
                let (mut set, mut size) = (std::ptr::null(), 0usize);
                let status = set_at(description, index, &mut set, &mut size, std::ptr::null_mut(), std::ptr::null_mut());
                if status == 0 && !set.is_null() {
                    data.extend_from_slice(&[0, 0, 0, 1]);
                    data.extend_from_slice(std::slice::from_raw_parts(set, size));
                }
            }
        }
        let mut rest = &coded[..];
        while rest.len() > prefix {
            let size = rest[..prefix].iter().fold(0usize, |n, &b| n << 8 | b as usize);
            let Some(unit) = rest.get(prefix..prefix + size) else { break };
            data.extend_from_slice(&[0, 0, 0, 1]);
            data.extend_from_slice(unit);
            rest = &rest[prefix + size..];
        }
        Some(Packet { pts, dts: pts, key, data })
    }
}
