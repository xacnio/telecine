//! Recording on macOS: ScreenCaptureKit, VideoToolbox and AudioToolbox.

mod audio;
mod capture;
pub(crate) mod ffi;
mod recorder;
pub(crate) mod sound;
pub(crate) mod video;
pub(crate) mod vt_decode;

pub use audio::audio_devices;
pub use capture::Source;
pub(crate) use recorder::run;
