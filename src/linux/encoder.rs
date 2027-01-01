//! The video encoders recording and exports share on Linux: H.264, HEVC and
//! AV1 on the GPU through VA-API, or x264, x265, SVT-AV1 or the crate's VP8
//! and VP9 on the CPU.

use super::va::encode::VaVideo;
use crate::codec::{RateControl, VideoCodec};
use crate::error::{Error, Result};
use crate::mux::Packet;
use crate::soft::{Library, SoftCodec};

/// What to encode and how.
pub(crate) struct EncoderSettings {
    pub codec: VideoCodec,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    /// Frames from one keyframe to the next.
    pub keyint: u32,
    /// The rate, and the CBR buffer in milliseconds, 0 for the encoder's own.
    pub rate: (RateControl, u32),
    /// Tries VA-API first, for H.264, HEVC and AV1.
    pub gpu: bool,
    /// The CPU encoders' speed.
    pub preset: crate::soft::Preset,
}

/// The video encoder: VA-API, or one on the CPU.
pub(crate) enum VideoEncoder {
    Va(Box<VaVideo>),
    Soft(SoftCodec),
}

impl VideoEncoder {
    /// VA-API when asked and a GPU encodes the codec, else the CPU's for
    /// the codec. Returns the encoder and its name.
    pub fn open(s: &EncoderSettings) -> Result<(Self, String)> {
        let mut why = None;
        if s.gpu && matches!(s.codec, VideoCodec::H264 | VideoCodec::Hevc | VideoCodec::Av1) {
            match VaVideo::open(s.codec, s.width, s.height, s.fps, s.keyint, s.rate, false) {
                Ok(va) => {
                    let name = va.name().to_string();
                    return Ok((Self::Va(Box::new(va)), name));
                }
                Err(err) => why = Some(err),
            }
        }
        let library = match s.codec {
            #[cfg(feature = "x264")]
            VideoCodec::H264 => Some(Library::X264),
            #[cfg(feature = "x265")]
            VideoCodec::Hevc => Some(Library::X265),
            #[cfg(feature = "svt-av1")]
            VideoCodec::Av1 => Some(Library::Svt),
            VideoCodec::Vp8 => Some(Library::Vp8),
            VideoCodec::Vp9 => Some(Library::Vp9),
            #[allow(unreachable_patterns)]
            _ => None,
        };
        if let Some(library) = library {
            let codec = SoftCodec::new(library, s.width, s.height, s.fps, s.keyint, s.preset, s.rate)?;
            return Ok((Self::Soft(codec), library.name().to_string()));
        }
        let codec = s.codec;
        let feature = match codec {
            VideoCodec::H264 => "x264",
            VideoCodec::Hevc => "x265",
            VideoCodec::Av1 => "svt-av1",
            _ => return Err(Error::Unsupported(format!("no encoder for {codec:?}"))),
        };
        Err(match why {
            Some(Error::Unsupported(why)) => {
                Error::Unsupported(format!("no encoder for {codec:?}: {why}, and the {feature} feature isn't built"))
            }
            Some(err) => err,
            None => Error::Unsupported(format!(
                "no encoder for {codec:?}: VA-API encodes it where the GPU does, else the {feature} feature on the CPU"
            )),
        })
    }

    /// Encodes one NV12 frame at `pts` (100 ns) and adds what came out to `out`.
    ///
    /// # Safety
    /// `y` and `uv` point to the frame's planes, readable for the call.
    pub unsafe fn encode(&mut self, y: *const u8, y_stride: usize, uv: *const u8, uv_stride: usize, pts: i64, out: &mut Vec<Packet>) -> Result<()> {
        // SAFETY: The caller's promise.
        unsafe {
            match self {
                Self::Va(va) => va.encode(y, y_stride, uv, uv_stride, pts, out),
                Self::Soft(codec) => codec.encode(y, y_stride, uv, uv_stride, pts, out),
            }
        }
    }

    /// The next frame still held after the input ended.
    pub fn drain(&mut self) -> Result<Option<Packet>> {
        match self {
            Self::Va(_) => Ok(None),
            Self::Soft(codec) => codec.drain(),
        }
    }
}
