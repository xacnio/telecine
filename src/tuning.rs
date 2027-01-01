//! Which video encoder an export or a Windows recording uses, and its
//! settings beyond the rate.

/// Which video encoder records.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Encoder {
    /// The GPU's encoder. On Windows NVENC directly on NVIDIA, else through
    /// Media Foundation (AMF, Quick Sync); on macOS VideoToolbox (H.264 and
    /// HEVC); on Linux VA-API for H.264. Where it has none for the codec,
    /// macOS and Linux encode on the CPU with the encoder features built in.
    /// VP9 is always encoded on the CPU, by the crate's own encoder.
    #[default]
    Hardware,
    /// x264 on the CPU, H.264 only. Better quality per bit at a CPU cost.
    /// x264 is GPL: a program built with it comes under the GPL.
    #[cfg(feature = "x264")]
    X264(crate::Preset),
    /// x265 on the CPU, HEVC only. Smaller files than x264, several times the CPU.
    /// x265 is GPL: a program built with it comes under the GPL.
    #[cfg(feature = "x265")]
    X265(crate::Preset),
    /// SVT-AV1 on the CPU, AV1 only. The smallest files; needs a fast CPU for 60 fps.
    #[cfg(feature = "svt-av1")]
    SvtAv1(crate::Preset),
}

/// Encoder settings beyond the rate. NVENC uses them all; the other encoders
/// only the CBR buffer, and VP8 and VP9 the preset too: 5 and up encode them
/// slower and better, VP9 with golden and hidden alternate reference frames
/// from 15 frames of lookahead. The default is preset 4 with nothing else
/// turned on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tuning {
    /// Speed against quality, 1 (fastest) to 7 (best), NVENC's P1 to P7.
    pub preset: u8,
    /// Frames the rate control looks ahead to spend bits where they're needed,
    /// 0 for none. The output comes that many frames later.
    pub lookahead: u8,
    /// Spatial adaptive quantization strength, 1 (gentle) to 15, 0 for none:
    /// bits move to flat, dark areas.
    pub spatial_aq: u8,
    /// Temporal adaptive quantization: bits move to what stays on screen.
    pub temporal_aq: bool,
    /// How much a constant bitrate may swing, as milliseconds of that rate.
    /// Smaller keeps a stream steadier. 0 keeps the encoder's
    /// own: two seconds on NVENC, one elsewhere.
    pub cbr_buffer_ms: u32,
}

impl Default for Tuning {
    fn default() -> Self {
        Self { preset: 4, lookahead: 0, spatial_aq: 0, temporal_aq: false, cbr_buffer_ms: 0 }
    }
}
