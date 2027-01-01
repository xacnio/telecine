//! The codecs telecine knows, on every platform.

/// Video codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VideoCodec {
    /// H.264: plays everywhere.
    H264,
    /// HEVC: smaller files than H.264 at the same quality.
    Hevc,
    /// Needs an AV1 encoder: NVIDIA RTX 40 or newer, AMD RX 7000 or newer, Intel Arc.
    Av1,
    /// Royalty-free, for WebM. Encoded on the CPU on every system, 8-bit
    /// 4:2:0, about as small as H.264 at realtime speed.
    Vp9,
    /// Royalty-free, the older WebM codec that plays nearly everywhere.
    /// Encoded on the CPU on every system, 8-bit 4:2:0.
    Vp8,
    /// MPEG-1 and MPEG-2 video: for decoding only, on the GPU where it
    /// decodes it and on the CPU (DVDs, broadcast transport streams, `.mpg`
    /// files). Nothing here encodes it.
    Mpeg2,
    /// ProRes 422 (Proxy, LT, standard, HQ) and 4444 (and XQ): for decoding
    /// only, on the CPU and, progressive, with VideoToolbox, without the
    /// alpha channel. Nothing here encodes it.
    ProRes,
    /// Motion JPEG: a JPEG picture a frame, or one a field, as AVI, MOV and
    /// Matroska hold it. For decoding only, on the CPU. Nothing here encodes
    /// it.
    Mjpeg,
}

/// Audio codecs: of recorded tracks, and of tracks read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum AudioCodec {
    /// AAC-LC: plays everywhere.
    #[default]
    Aac,
    /// HE-AAC: AAC-LC at half the sample rate plus spectral band replication
    /// for the highs, for 32 to 64 kbit/s stereo. Encoding only: tracks read,
    /// and tracks this writes, are `Aac`, whatever the profile.
    HeAac,
    /// HE-AAC v2: HE-AAC of one channel plus parametric stereo, for stereo
    /// at 16 to 40 kbit/s. Encoding only, like `HeAac`.
    HeAacV2,
    /// Smaller than AAC at the same quality.
    Opus,
    /// For players and services that take nothing newer.
    Mp3,
    /// Lossless and several times larger.
    Flac,
    /// Uncompressed, as WAV files hold it: read and decoded only, nothing
    /// encodes it.
    Pcm,
    /// Apple Lossless: read and decoded only.
    Alac,
    /// Vorbis: read and decoded only.
    Vorbis,
    /// AC-3: read and decoded only.
    Ac3,
    /// E-AC-3: read and decoded only.
    Eac3,
    /// DTS: read, and its core decoded when it needs none of the unpublished
    /// tables; not encoded.
    Dts,
}

/// How the encoder spends bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateControl {
    /// Constant bitrate: predictable size, the usual choice for streaming.
    Cbr {
        /// Kilobits per second.
        kbps: u32,
    },
    /// Variable bitrate averaging `kbps`, never above `max_kbps`.
    Vbr {
        /// The average, in kilobits per second.
        kbps: u32,
        /// The ceiling.
        max_kbps: u32,
    },
    /// Constant quality, 1 (smallest) to 100 (best). Size follows the content.
    Quality(u8),
    /// Variable bitrate holding a quality level: lower is better,
    /// on the codec's quantizer scale (0-51, AV1 and VP9 0-255, VP8 0-127). Averages at most `kbps`
    /// and never goes above `max_kbps`.
    TargetQuality {
        /// The quality level.
        cq: u8,
        /// The highest average, in kilobits per second.
        kbps: u32,
        /// The ceiling.
        max_kbps: u32,
    },
    /// The same quantizer for every frame: 0 (best) to 51,
    /// for AV1 and VP9 to 255, for VP8 to 127.
    ConstantQp(u8),
    /// Every pixel kept. Exact on NVIDIA for H.264 and HEVC, with x264 and
    /// for VP9; elsewhere, and for AV1 and VP8, the finest quantizer. Very large files.
    Lossless,
}

impl RateControl {
    /// The bitrate to announce in the stream headers.
    pub(crate) fn nominal_kbps(self) -> u32 {
        match self {
            Self::Cbr { kbps } | Self::Vbr { kbps, .. } | Self::TargetQuality { kbps, .. } => kbps,
            Self::Quality(_) | Self::ConstantQp(_) | Self::Lossless => 0,
        }
    }
}
