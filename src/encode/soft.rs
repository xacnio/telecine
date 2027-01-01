//! CPU encoders: x264 (H.264) and x265 (HEVC) from their own GPL crates, and
//! the vendored SVT-AV1, reached through small C shims that share one surface;
//! and the crate's own VP8 and VP9 encoders.

#[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
use std::ffi::c_int;
#[cfg(any(feature = "x264", feature = "x265"))]
use std::ffi::CString;

#[cfg(feature = "x264")]
use telecine_x264_sys as x264;
#[cfg(feature = "x265")]
use telecine_x265_sys as x265;

use crate::error::{Error, Result};
use crate::mux::Packet;
use crate::RateControl;

/// Speed presets, fastest first. Slower ones compress better for the same
/// quality and cost more CPU. For SVT-AV1 they map to presets 12 down to 4.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(any(feature = "x264", feature = "x265", feature = "svt-av1")), allow(dead_code))]
pub enum Preset {
    /// x264's `ultrafast`.
    Ultrafast,
    /// x264's `superfast`.
    Superfast,
    #[default]
    /// x264's `veryfast`.
    Veryfast,
    /// x264's `faster`.
    Faster,
    /// x264's `fast`.
    Fast,
    /// x264's `medium`.
    Medium,
    /// x264's `slow`.
    Slow,
}

impl Preset {
    /// The VP8 and VP9 encoders' speed for a tuning preset: 5 and up trade
    /// speed for quality.
    pub(crate) fn vpx(tuning: u8) -> Self {
        if tuning >= 5 { Self::Medium } else { Self::Veryfast }
    }

    #[cfg(any(feature = "x264", feature = "x265"))]
    fn name(self) -> &'static str {
        match self {
            Self::Ultrafast => "ultrafast",
            Self::Superfast => "superfast",
            Self::Veryfast => "veryfast",
            Self::Faster => "faster",
            Self::Fast => "fast",
            Self::Medium => "medium",
            Self::Slow => "slow",
        }
    }

    /// The SVT-AV1 preset of the same speed class.
    #[cfg(feature = "svt-av1")]
    fn svt(self) -> c_int {
        match self {
            Self::Ultrafast => 12,
            Self::Superfast => 11,
            Self::Veryfast => 10,
            Self::Faster => 9,
            Self::Fast => 8,
            Self::Medium => 6,
            Self::Slow => 4,
        }
    }
}

#[cfg(feature = "svt-av1")]
#[repr(C)]
struct SvtConfig {
    width: c_int,
    height: c_int,
    fps: c_int,
    keyint: c_int,
    preset: c_int,
    rc: c_int,
    kbps: c_int,
    max_kbps: c_int,
    crf: f32,
    qp: c_int,
    buffer_ms: c_int,
}

#[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
#[repr(C)]
struct RawPacket {
    data: *const u8,
    size: c_int,
    pts: i64,
    dts: i64,
    key: c_int,
}

#[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
#[repr(C)]
struct Handle {
    _private: [u8; 0],
}

#[cfg(feature = "svt-av1")]
unsafe extern "C" {
    fn tc_svt_open(config: *const SvtConfig) -> *mut Handle;
    fn tc_svt_encode(
        handle: *mut Handle,
        y: *const u8,
        y_stride: c_int,
        uv: *const u8,
        uv_stride: c_int,
        pts: i64,
        packet: *mut RawPacket,
    ) -> c_int;
    fn tc_svt_poll(handle: *mut Handle, packet: *mut RawPacket) -> c_int;
    fn tc_svt_close(handle: *mut Handle);
}

/// Which CPU encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Library {
    #[cfg(feature = "x264")]
    X264,
    #[cfg(feature = "x265")]
    X265,
    #[cfg(feature = "svt-av1")]
    Svt,
    /// The crate's own VP8 encoder.
    Vp8,
    /// The crate's own VP9 encoder.
    Vp9,
}

impl Library {
    pub fn name(self) -> &'static str {
        match self {
            #[cfg(feature = "x264")]
            Self::X264 => "x264",
            #[cfg(feature = "x265")]
            Self::X265 => "x265",
            #[cfg(feature = "svt-av1")]
            Self::Svt => "SVT-AV1",
            Self::Vp8 => "VP8",
            Self::Vp9 => "VP9",
        }
    }

    /// One encode call on `handle`; a null `y` drains a held frame.
    ///
    /// # Safety
    /// `handle` comes from this library's open call; the planes are readable.
    #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
    #[allow(clippy::too_many_arguments)]
    unsafe fn encode(
        self,
        handle: *mut Handle,
        y: *const u8,
        y_stride: c_int,
        uv: *const u8,
        uv_stride: c_int,
        pts: i64,
        packet: &mut RawPacket,
    ) -> c_int {
        // The x264 and x265 shims fill packets laid out like `RawPacket`.
        #[cfg(any(feature = "x264", feature = "x265"))]
        macro_rules! x26x {
            ($lib:ident, $encode:ident) => {{
                let mut raw = $lib::Packet { data: std::ptr::null(), size: 0, pts: 0, dts: 0, key: 0 };
                // SAFETY: Upheld by the caller.
                let result = unsafe { $lib::$encode(handle.cast(), y, y_stride, uv, uv_stride, pts, &mut raw) };
                *packet = RawPacket { data: raw.data, size: raw.size, pts: raw.pts, dts: raw.dts, key: raw.key };
                result
            }};
        }
        match self {
            #[cfg(feature = "x264")]
            Self::X264 => x26x!(x264, tc_x264_encode),
            #[cfg(feature = "x265")]
            Self::X265 => x26x!(x265, tc_x265_encode),
            // SAFETY: Upheld by the caller.
            #[cfg(feature = "svt-av1")]
            Self::Svt => unsafe { tc_svt_encode(handle, y, y_stride, uv, uv_stride, pts, packet) },
            Self::Vp8 | Self::Vp9 => -1,
        }
    }
}

pub(crate) struct SoftCodec {
    inner: Inner,
}

enum Inner {
    #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
    Native(NativeCodec),
    /// `pts`: of the frames the encoder holds, oldest first.
    Own { encoder: Own, height: usize, key: bool, pts: std::collections::VecDeque<i64> },
}

/// The crate's own encoders.
enum Own {
    Vp8(Box<crate::vp8enc::Vp8Encoder>),
    Vp9(Box<crate::vp9enc::Vp9Encoder>),
}

#[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
struct NativeCodec {
    library: Library,
    handle: *mut Handle,
    /// x265 has no delayed-frame count: draining ends at the first empty call.
    drained: bool,
}

// SAFETY: An encoder may move between threads; it is used from one at a time.
#[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
unsafe impl Send for NativeCodec {}

/// Rate control as the shims take it: mode, bitrates, CRF, QP and the CBR buffer.
#[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
struct Rate {
    rc: c_int,
    kbps: c_int,
    max_kbps: c_int,
    crf: f32,
    qp: c_int,
    buffer_ms: c_int,
}

/// A quantizer on the crate's scale (0-51, 0-255 for AV1) moved onto the codec's own.
#[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
fn scale(q: u8, max_q: f32) -> c_int {
    if max_q > 51.0 {
        (q as f32 * max_q / 255.0).round() as c_int
    } else {
        (q as f32).min(max_q) as c_int
    }
}

#[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
impl Rate {
    /// `max_q`: the codec's coarsest quantizer, 51 for H.264/HEVC, 63 for AV1.
    fn new((rate, buffer_ms): (RateControl, u32), max_q: f32) -> Self {
        let (rc, kbps, max_kbps, crf, qp) = match rate {
            RateControl::Cbr { kbps } => (0, kbps, kbps, 0.0, 0),
            RateControl::Vbr { kbps, max_kbps } => (1, kbps, max_kbps, 0.0, 0),
            // Quality 100 is the finest quantizer, 1 the coarsest.
            RateControl::Quality(q) => (2, 0, 0, max_q * (100 - q.min(100)) as f32 / 100.0, 0),
            RateControl::TargetQuality { cq, .. } => (2, 0, 0, scale(cq, max_q) as f32, 0),
            RateControl::ConstantQp(qp) => (3, 0, 0, 0.0, scale(qp, max_q)),
            // QP 0 is lossless in x264; x265 and SVT-AV1 come close.
            RateControl::Lossless => (3, 0, 0, 0.0, 0),
        };
        let buffer_ms = buffer_ms.min(i32::MAX as u32) as c_int;
        Self { rc, kbps: kbps as c_int, max_kbps: max_kbps as c_int, crf, qp, buffer_ms }
    }
}

impl SoftCodec {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        library: Library,
        width: u32,
        height: u32,
        fps: u32,
        keyint: u32,
        preset: Preset,
        rate: (RateControl, u32),
    ) -> Result<Self> {
        if matches!(library, Library::Vp8 | Library::Vp9) {
            let speed = match preset {
                Preset::Ultrafast | Preset::Superfast | Preset::Veryfast | Preset::Faster => crate::vp9enc::Speed::Fast,
                Preset::Fast | Preset::Medium | Preset::Slow => crate::vp9enc::Speed::Good,
            };
            let settings = crate::vp9enc::Settings { width, height, fps: fps as f64, keyint, rate, speed, threads: 0 };
            let encoder = if library == Library::Vp8 {
                Own::Vp8(Box::new(crate::vp8enc::Vp8Encoder::new(settings)?))
            } else {
                Own::Vp9(Box::new(crate::vp9enc::Vp9Encoder::new(settings)?))
            };
            let pts = std::collections::VecDeque::new();
            return Ok(Self { inner: Inner::Own { encoder, height: height as usize, key: false, pts } });
        }
        Self::native(library, (width, height, fps, keyint), preset, rate)
    }

    #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
    fn native(
        library: Library,
        (w, h, fps, keyint): (u32, u32, u32, u32),
        preset: Preset,
        rate: (RateControl, u32),
    ) -> Result<Self> {
        Ok(Self { inner: Inner::Native(NativeCodec::new(library, w, h, fps, keyint, preset, rate)?) })
    }

    #[cfg(not(any(feature = "x264", feature = "x265", feature = "svt-av1")))]
    fn native(library: Library, _: (u32, u32, u32, u32), _: Preset, _: (RateControl, u32)) -> Result<Self> {
        Err(Error::Unsupported(format!("{} isn't built in", library.name())))
    }

    /// Encodes one NV12 frame and adds what came out to `out`.
    ///
    /// # Safety
    /// `y` and `uv` must point to the frame's planes, readable for the call.
    pub unsafe fn encode(
        &mut self,
        y: *const u8,
        y_stride: usize,
        uv: *const u8,
        uv_stride: usize,
        pts: i64,
        out: &mut Vec<Packet>,
    ) -> Result<()> {
        match &mut self.inner {
            // SAFETY: The caller's promise.
            #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
            Inner::Native(codec) => unsafe { codec.encode(y, y_stride, uv, uv_stride, pts, out) },
            Inner::Own { encoder, height, key, pts: held } => {
                // SAFETY: The caller's promise: every row of both planes is readable.
                let (y, uv) = unsafe {
                    (
                        std::slice::from_raw_parts(y, y_stride * *height),
                        std::slice::from_raw_parts(uv, uv_stride * height.div_ceil(2)),
                    )
                };
                let key = std::mem::take(key);
                held.push_back(pts);
                let frame = match encoder {
                    Own::Vp8(e) => Some(e.encode(y, y_stride, uv, uv_stride, key)),
                    Own::Vp9(e) => e.encode(y, y_stride, uv, uv_stride, key),
                };
                // Frames come out in the order they went in.
                if let Some(frame) = frame {
                    let pts = held.pop_front().expect("a frame held");
                    out.push(Packet { pts, dts: pts, key: frame.key, data: frame.data });
                }
                Ok(())
            }
        }
    }

    /// Makes the next frame a keyframe, where the encoder can.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    #[allow(irrefutable_let_patterns)]
    pub fn request_key(&mut self) {
        if let Inner::Own { key, .. } = &mut self.inner {
            *key = true;
        }
    }

    /// The next frame the encoder still holds, after the input ended.
    pub fn drain(&mut self) -> Result<Option<Packet>> {
        match &mut self.inner {
            #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
            Inner::Native(codec) => codec.drain(),
            Inner::Own { encoder: Own::Vp9(e), pts, .. } => Ok(e.flush().map(|frame| {
                let pts = pts.pop_front().expect("a frame held");
                Packet { pts, dts: pts, key: frame.key, data: frame.data }
            })),
            Inner::Own { .. } => Ok(None),
        }
    }
}

#[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
impl NativeCodec {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        library: Library,
        width: u32,
        height: u32,
        fps: u32,
        keyint: u32,
        preset: Preset,
        rate: (RateControl, u32),
    ) -> Result<Self> {
        let size = (width as c_int, height as c_int, fps as c_int, keyint as c_int);
        let handle = match library {
            #[cfg(feature = "svt-av1")]
            Library::Svt => open_svt(size, preset, Rate::new(rate, 63.0)),
            #[cfg(any(feature = "x264", feature = "x265"))]
            other => open_x26x(other, size, preset, Rate::new(rate, 51.0)),
            #[allow(unreachable_patterns)]
            _ => std::ptr::null_mut(),
        };
        if handle.is_null() {
            return Err(Error::Unsupported(format!("{} refused the settings", library.name())));
        }
        Ok(Self { library, handle, drained: false })
    }

    /// Encodes one NV12 frame and adds what came out to `out`.
    ///
    /// # Safety
    /// `y` and `uv` must point to the frame's planes, readable for the call.
    pub unsafe fn encode(
        &mut self,
        y: *const u8,
        y_stride: usize,
        uv: *const u8,
        uv_stride: usize,
        pts: i64,
        out: &mut Vec<Packet>,
    ) -> Result<()> {
        out.extend(self.call(y, y_stride, uv, uv_stride, pts)?);
        #[cfg(feature = "svt-av1")]
        if self.library == Library::Svt {
            // One frame can finish several queued ones.
            loop {
                let mut raw = RawPacket { data: std::ptr::null(), size: 0, pts: 0, dts: 0, key: 0 };
                // SAFETY: The handle is live.
                let result = unsafe { tc_svt_poll(self.handle, &mut raw) };
                match self.packet(result, &raw)? {
                    Some(packet) => out.push(packet),
                    None => break,
                }
            }
        }
        Ok(())
    }

    /// The next frame the encoder still holds, after the input ended.
    pub fn drain(&mut self) -> Result<Option<Packet>> {
        #[cfg(feature = "x264")]
        // SAFETY: The handle is live.
        if self.library == Library::X264 && unsafe { x264::tc_x264_delayed(self.handle.cast()) } == 0 {
            return Ok(None);
        }
        if self.drained {
            return Ok(None);
        }
        let packet = self.call(std::ptr::null(), 0, std::ptr::null(), 0, 0)?;
        self.drained = packet.is_none();
        Ok(packet)
    }

    fn call(&mut self, y: *const u8, y_stride: usize, uv: *const u8, uv_stride: usize, pts: i64) -> Result<Option<Packet>> {
        let mut raw = RawPacket { data: std::ptr::null(), size: 0, pts: 0, dts: 0, key: 0 };
        // SAFETY: The caller vouches for the planes; the handle is live.
        let result = unsafe { self.library.encode(self.handle, y, y_stride as c_int, uv, uv_stride as c_int, pts, &mut raw) };
        self.packet(result, &raw)
    }

    fn packet(&self, result: c_int, raw: &RawPacket) -> Result<Option<Packet>> {
        match result {
            1 => {
                // SAFETY: The shim keeps the payload valid until the next call.
                let data = unsafe { std::slice::from_raw_parts(raw.data, raw.size as usize) }.to_vec();
                Ok(Some(Packet { pts: raw.pts, dts: raw.dts, key: raw.key != 0, data }))
            }
            0 => Ok(None),
            _ => Err(Error::Unsupported(format!("{} failed to encode a frame", self.library.name()))),
        }
    }
}

#[cfg(feature = "svt-av1")]
fn open_svt((width, height, fps, keyint): (c_int, c_int, c_int, c_int), preset: Preset, rate: Rate) -> *mut Handle {
    let config = SvtConfig {
        width,
        height,
        fps,
        keyint,
        preset: preset.svt(),
        rc: rate.rc,
        kbps: rate.kbps,
        max_kbps: rate.max_kbps,
        crf: rate.crf.max(1.0),
        qp: rate.qp.max(1),
        buffer_ms: rate.buffer_ms,
    };
    // SAFETY: The config outlives the call.
    unsafe { tc_svt_open(&config) }
}

#[cfg(any(feature = "x264", feature = "x265"))]
fn open_x26x(
    library: Library,
    (width, height, fps, keyint): (c_int, c_int, c_int, c_int),
    preset: Preset,
    rate: Rate,
) -> *mut Handle {
    let preset = CString::new(preset.name()).unwrap();
    macro_rules! open {
        ($lib:ident, $open:ident) => {{
            let config = $lib::Config {
                width,
                height,
                fps,
                keyint,
                preset: preset.as_ptr(),
                tune: std::ptr::null(),
                rc: rate.rc,
                kbps: rate.kbps,
                max_kbps: rate.max_kbps,
                crf: rate.crf,
                qp: rate.qp,
                buffer_ms: rate.buffer_ms,
            };
            // SAFETY: The config and its strings outlive the call.
            unsafe { $lib::$open(&config) }.cast::<Handle>()
        }};
    }
    match library {
        #[cfg(feature = "x264")]
        Library::X264 => open!(x264, tc_x264_open),
        #[cfg(feature = "x265")]
        Library::X265 => open!(x265, tc_x265_open),
        #[allow(unreachable_patterns)]
        _ => std::ptr::null_mut(),
    }
}

#[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
impl Drop for NativeCodec {
    fn drop(&mut self) {
        // SAFETY: Opened by the matching open call and closed once.
        unsafe {
            match self.library {
                #[cfg(feature = "x264")]
                Library::X264 => x264::tc_x264_close(self.handle.cast()),
                #[cfg(feature = "x265")]
                Library::X265 => x265::tc_x265_close(self.handle.cast()),
                #[cfg(feature = "svt-av1")]
                Library::Svt => tc_svt_close(self.handle),
                Library::Vp8 | Library::Vp9 => {}
            }
        }
    }
}

#[cfg(all(test, any(feature = "x264", feature = "svt-av1")))]
mod tests {
    use super::*;

    /// 40 frames of a moving 128x72 gradient, drained.
    fn encode_gradient(library: Library) -> Vec<Packet> {
        let (width, height) = (128usize, 72usize);
        let rate = (RateControl::Cbr { kbps: 500 }, 0);
        let mut codec = SoftCodec::new(library, width as u32, height as u32, 30, 30, Preset::Ultrafast, rate).unwrap();
        let mut out = Vec::new();
        for frame in 0..40 {
            let y: Vec<u8> = (0..width * height).map(|i| ((i % width + frame * 3) % 220 + 16) as u8).collect();
            let uv = vec![128u8; width * height / 2];
            // SAFETY: The planes live through the call.
            unsafe { codec.encode(y.as_ptr(), width, uv.as_ptr(), width, frame as i64 * 333_333, &mut out) }.unwrap();
        }
        while let Some(packet) = codec.drain().unwrap() {
            out.push(packet);
        }
        out
    }

    #[cfg(feature = "x264")]
    #[test]
    fn x264_encodes_a_gradient() {
        let out = encode_gradient(Library::X264);
        assert_eq!(out.len(), 40);
        assert!(out[0].key);
        assert!(out[0].data.starts_with(&[0, 0, 0, 1]));
        assert!(out.windows(2).all(|w| w[0].dts < w[1].dts));
    }

    #[cfg(feature = "svt-av1")]
    #[test]
    fn svt_encodes_a_gradient() {
        let out = encode_gradient(Library::Svt);
        assert_eq!(out.len(), 40);
        // A temporal delimiter OBU opens each packet.
        assert!(out.iter().all(|p| p.data.starts_with(&[0x12, 0])));
        assert!(out[0].key && out[30].key);
        assert!(out.windows(2).all(|w| w[0].dts < w[1].dts));

        // The crate's decoder gives the gradient back.
        let mut decoder = crate::av1dec::Av1Decoder::new();
        let mut frames = Vec::new();
        for p in &out {
            decoder.decode(&p.data, p.pts).unwrap();
            frames.extend(std::iter::from_fn(|| decoder.receive()));
        }
        assert_eq!(frames.len(), 40);
        for f in &frames {
            let frame = (f.time / 333_333) as usize;
            assert_eq!((f.width, f.height), (128, 72));
            let mut error = 0u64;
            for (i, &v) in f.luma().iter().enumerate() {
                let want = ((i % 128 + frame * 3) % 220 + 16) as i64;
                error += (v as i64 - want).pow(2) as u64;
            }
            let psnr = 10.0 * (255.0f64.powi(2) * (128 * 72) as f64 / error.max(1) as f64).log10();
            assert!(psnr > 30.0, "frame {frame}: {psnr:.1} dB");
        }
    }
}
