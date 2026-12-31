//! Raw bindings to a small C surface over x264, built from the vendored
//! source: 8-bit 4:2:0 H.264 encoding from NV12 frames. Most users want
//! telecine's `x264` feature instead, which encodes through this crate.
//!
//! x264 is licensed under the GNU GPL, version 2 or later, and so is this
//! crate: a program that links it has to be distributed under the GPL too.

use std::ffi::{c_char, c_int};

/// Encoder settings for [`tc_x264_open`].
#[repr(C)]
pub struct Config {
    /// Frame width in pixels, even.
    pub width: c_int,
    /// Frame height in pixels, even.
    pub height: c_int,
    /// Frames per second.
    pub fps: c_int,
    /// Frames between keyframes.
    pub keyint: c_int,
    /// x264 preset name, such as `veryfast`.
    pub preset: *const c_char,
    /// x264 tune name, or null.
    pub tune: *const c_char,
    /// Rate control: 0 CBR, 1 VBR, 2 CRF, 3 constant QP.
    pub rc: c_int,
    /// Average bitrate in kbit/s, for CBR and VBR.
    pub kbps: c_int,
    /// Peak bitrate in kbit/s, for VBR.
    pub max_kbps: c_int,
    /// Constant rate factor, for CRF.
    pub crf: f32,
    /// Quantizer, for constant QP.
    pub qp: c_int,
    /// Buffer of a constant bitrate in milliseconds, 0 for one second.
    pub buffer_ms: c_int,
}

/// An encoded frame. Its bytes stay valid until the next call on the encoder.
#[repr(C)]
pub struct Packet {
    /// The Annex B NAL units of the frame.
    pub data: *const u8,
    /// Length of `data` in bytes.
    pub size: c_int,
    /// Presentation time, in the units the frames came with.
    pub pts: i64,
    /// Decoding time, in the same units.
    pub dts: i64,
    /// Non-zero for a keyframe.
    pub key: c_int,
}

/// An open encoder.
#[repr(C)]
pub struct Encoder {
    _private: [u8; 0],
}

unsafe extern "C" {
    /// Opens an encoder, or returns null when x264 refuses the settings.
    pub fn tc_x264_open(config: *const Config) -> *mut Encoder;
    /// Encodes one NV12 frame, or with a null `y` drains a held one.
    /// Returns 1 with a packet, 0 without, -1 on error. Draining ends when [`tc_x264_delayed`] reaches 0.
    pub fn tc_x264_encode(
        encoder: *mut Encoder,
        y: *const u8,
        y_stride: c_int,
        uv: *const u8,
        uv_stride: c_int,
        pts: i64,
        packet: *mut Packet,
    ) -> c_int;
    /// How many frames the encoder still holds; drain until it reaches 0.
    pub fn tc_x264_delayed(encoder: *mut Encoder) -> c_int;
    /// Closes an encoder; null is ignored.
    pub fn tc_x264_close(encoder: *mut Encoder);
}
