//! Recording on Linux: X11 or Wayland portal capture, VA-API or CPU encoding,
//! PulseAudio sound. Also video decoding with VA-API.

pub(crate) mod capture;
mod convert;
pub(crate) mod encoder;
mod pipewire;
mod portal;
mod pulse;
mod recorder;
mod sound;
pub(crate) mod va;
mod va_ffi;

pub use capture::Source;
pub use pulse::audio_devices;
pub(crate) use recorder::run;
