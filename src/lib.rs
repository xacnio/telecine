//! Screen and audio capture, encoding and muxing for Windows, macOS and Linux;
//! containers, packets, streaming and repair everywhere.
//!
//! ```no_run
//! # #[cfg(any(windows, target_os = "macos", all(target_os = "linux", feature = "x264")))] {
//! let recorder = telecine::Recorder::builder("out.mp4").fps(60).start()?;
//! std::thread::sleep(std::time::Duration::from_secs(10));
//! let stats = recorder.stop()?;
//! println!("{stats:?}");
//! # }
//! # Ok::<(), telecine::Error>(())
//! ```

#![warn(missing_docs)]
// The bitstream parsers serve the Windows decoders until the other
// platforms have theirs.
#![cfg_attr(not(windows), allow(dead_code))]
// Docs of the shared parts link to the Windows decoders and encoders.
#![cfg_attr(not(windows), allow(rustdoc::broken_intra_doc_links))]

// Everywhere: containers, packets, streaming and repair, and pictures.
// Windows reads and writes most pictures with WIC; the codecs this crate
// has for them serve the other systems, and tests there.
mod aac;
mod animation;
// AV1 headers, for the hardware decoders and the one on the CPU.
mod av1;
// AV1 decoding on the CPU.
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
mod av1dec;
// AV1 still pictures on the CPU, for AVIF.
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
mod av1enc;
mod bit_writer;
mod bitstream;
mod chapters;
#[cfg_attr(windows, allow(dead_code))]
mod bmp;
mod clock;
mod codec;
mod cover;
mod demux;
mod demuxer;
mod error;
mod ac3;
mod dts;
mod alac;
mod flac;
mod frame;
mod gif;
mod heif;
mod hls_out;
mod h264;
// Headers for VA-API, tested everywhere; the HEVC ones serve the own encoder too.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod h264_write;
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
mod hevc_write;
#[cfg(any(target_os = "linux", test))]
mod av1_write;
// libva's structures and the decoder's parameter buffers, checked on
// every platform.
#[cfg(all(test, not(target_os = "linux")))]
mod linux {
    mod va_ffi;
    mod va {
        mod params;
    }
}
mod hevc;
// The codec side of the GPU video decoders and the CPU H.264 decoder.
// Whole slice headers are for VA-API and the CPU decoder.
#[cfg_attr(any(windows, target_os = "macos"), allow(dead_code))]
mod hwdec;
// H.264 on the CPU where the GPU can't decode it.
mod h264dec;
// HEVC on the CPU.
mod hevcdec;
// HEVC still pictures on the CPU, for HEIC files.
mod hevcenc;
// VP8 on the CPU.
mod vp8dec;
// VP8 and VP9 encoding on the CPU.
mod vp8enc;
mod vp9enc;
// MPEG-1 and MPEG-2 video on the CPU.
mod mpeg2;
mod mpeg2dec;
mod deinterlace;
// VP9 decoding on the CPU.
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
mod vp9dec;
// ProRes decoding on the CPU.
mod prores;
// Motion JPEG decoding on the CPU.
mod mjpeg;
#[cfg(feature = "hls")]
mod hls;
#[cfg(feature = "hls")]
mod http;
#[cfg_attr(windows, allow(dead_code))]
mod icc;
#[cfg_attr(windows, allow(dead_code))]
mod ico;
mod image;
mod join;
#[cfg_attr(windows, allow(dead_code))]
mod jpeg;
mod jxl;
mod jxr;
mod loudness;
mod metadata;
mod mkv;
mod mpeg_audio;
mod mux;
mod output;
mod packet_recorder;
mod psy;
mod png;
mod pool;
mod remux;
mod repair;
mod resample;
mod rtmp;
mod segments;
mod side;
mod split;
// Audio encoders of macOS and Linux, built and tested everywhere.
#[cfg_attr(windows, allow(dead_code))]
mod sound_encode;
mod stream;
mod subpicture;
mod subtitle;
mod subtitle_track;
#[cfg(test)]
mod test_signals;
#[cfg(windows)]
mod still;
#[cfg_attr(windows, allow(dead_code))]
mod tiff;
mod ts;
mod tuning;
mod webp;
mod vp9;
mod vorbis;
// What the VideoToolbox decoder does without system calls, tested everywhere;
// the AVI demuxer takes its picture order from it.
#[cfg_attr(windows, allow(dead_code))]
mod vt_stream;
#[cfg_attr(windows, allow(dead_code))]
mod zlib;

// Windows: capture, Media Foundation, D3D11 and the GPU encoders.
#[cfg(windows)]
mod audio;
mod audio_file;
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
mod audio_input;
#[cfg(windows)]
mod capture;
#[cfg(windows)]
mod convert;
#[cfg(windows)]
mod d3d11va;
mod decode_audio;
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
mod denoise;
#[cfg(windows)]
mod encode;
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
pub mod detect;
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
mod export;
#[cfg(windows)]
mod gpu;
#[cfg(windows)]
mod gpu_timer;
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
pub mod media;
#[cfg(windows)]
mod mf;
#[cfg(windows)]
mod nvdec;
#[cfg(windows)]
mod overlay;
#[cfg(windows)]
mod reader;
#[cfg(windows)]
mod recorder;

// macOS: ScreenCaptureKit, VideoToolbox and AudioToolbox.
#[cfg(target_os = "macos")]
mod macos;
// Linux: X11 capture, the CPU encoders and PulseAudio.
#[cfg(target_os = "linux")]
mod linux;
#[cfg(all(any(target_os = "macos", target_os = "linux"), feature = "opus"))]
#[path = "encode/opus.rs"]
mod opus;
#[cfg(any(target_os = "macos", target_os = "linux"))]
#[path = "encode/soft.rs"]
mod soft;
// The recorder macOS and Linux share.
#[cfg(any(target_os = "macos", target_os = "linux"))]
mod session;
// Video decoding on macOS and Linux; on Windows its CPU decoders.
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
mod video_decode;
// A file's video decoded frame by frame, for exports and thumbnails.
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
mod video_reader;

pub use animation::{Animation, AnimationFrame};
pub use chapters::{chapters, parse_chapters, Chapter};
pub use codec::{AudioCodec, RateControl, VideoCodec};
pub use demuxer::{Demuxer, Packet, Track, TrackKind};
pub use error::{Error, Result};
pub use image::Picture;
#[cfg(feature = "hls")]
pub use hls::{Hls, HlsBuilder, Variant};
pub use join::join;
pub use loudness::LoudnessMeter;
pub use output::Container;
pub use packet_recorder::{PacketRecorder, PacketRecorderBuilder};
pub use repair::{repair, Repair};
pub use segments::{clear_replay_segments, save_replay_segments};
pub use split::{Split, SplitPart};
pub use stream::StreamStats;
pub use subpicture::{SubtitleDecoder, SubtitleImage, SubtitlePiece};
pub use subtitle::{parse_subtitles, subtitle_text, Cue, SubtitleCodec};
pub use subtitle_track::SubtitleTrack;

#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
pub use audio_input::{AudioDevice, AudioInput, AudioSource};
#[cfg(windows)]
pub use audio::audio_devices;
#[cfg(target_os = "linux")]
pub use linux::audio_devices;
#[cfg(target_os = "macos")]
pub use macos::audio_devices;
pub use audio_file::{save_audio, save_audio_with_cover, AudioStats};
#[cfg(windows)]
pub use capture::Source;
#[cfg(windows)]
pub use d3d11va::{DecodedFrame, FrameReader, VideoDecoder};
pub use decode_audio::{AudioDecoder, AudioFrame};
#[cfg(windows)]
pub use encode::{hardware_encoders, Encoder, HardwareEncoder, Tuning};
#[cfg(all(windows, any(feature = "x264", feature = "x265", feature = "svt-av1")))]
pub use encode::soft::Preset;
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
pub use detect::{Detect, Detection, SceneChange};
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
pub use export::{
    detect_crop, Corner, Export, ExportStats, FitMode, Flip, Join, JoinMethod, JoinStats, Rotation, Slideshow,
    Watermark,
};
#[cfg(windows)]
pub use gpu::GpuPriority;
#[cfg(windows)]
pub use nvdec::{Decoder, NvdecFrames};
#[cfg(windows)]
pub use recorder::{AudioTrackStats, Info, Recorder, RecorderBuilder, Stats};
#[cfg(target_os = "linux")]
pub use linux::Source;
#[cfg(all(any(target_os = "macos", target_os = "linux"), any(feature = "x264", feature = "x265", feature = "svt-av1")))]
pub use soft::Preset;
#[cfg(target_os = "macos")]
pub use macos::Source;
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub use session::{GpuPriority, Info, Recorder, RecorderBuilder, Stats};
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub use video_decode::{DecodedFrame, Decoder, FrameReader, VideoDecoder};
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub use tuning::{Encoder, Tuning};

// The README's examples compile as doctests.
#[cfg(all(doctest, windows))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
