//! The vendored libopus encoder.

use std::ffi::{c_int, c_void};

use crate::error::{Error, Result};

const APPLICATION_AUDIO: c_int = 2049;
const SET_BITRATE: c_int = 4002;
const SET_SIGNAL: c_int = 4024;
const GET_LOOKAHEAD: c_int = 4027;
const SIGNAL_MUSIC: c_int = 3002;

unsafe extern "C" {
    fn opus_encoder_create(rate: i32, channels: c_int, application: c_int, error: *mut c_int) -> *mut c_void;
    fn opus_encoder_ctl(encoder: *mut c_void, request: c_int, ...) -> c_int;
    fn opus_encode_float(encoder: *mut c_void, pcm: *const f32, frame: c_int, data: *mut u8, max: i32) -> i32;
    fn opus_encoder_destroy(encoder: *mut c_void);
}

pub(crate) struct OpusEncoder {
    raw: *mut c_void,
    channels: usize,
}

// The encoder has no thread affinity; it is used from one thread at a time.
unsafe impl Send for OpusEncoder {}

impl OpusEncoder {
    pub fn new(sample_rate: u32, channels: u32, bitrate: u32) -> Result<Self> {
        let mut error = 0;
        let raw = unsafe { opus_encoder_create(sample_rate as i32, channels as c_int, APPLICATION_AUDIO, &mut error) };
        if raw.is_null() || error != 0 {
            return Err(Error::Unsupported(format!("Opus can't encode {sample_rate} Hz, {channels} channels ({error})")));
        }
        let encoder = Self { raw, channels: channels as usize };
        unsafe {
            opus_encoder_ctl(raw, SET_BITRATE, bitrate as i32);
            opus_encoder_ctl(raw, SET_SIGNAL, SIGNAL_MUSIC);
        }
        Ok(encoder)
    }

    /// Samples the decoder drops from the start.
    pub fn lookahead(&self) -> u32 {
        let mut samples: i32 = 0;
        unsafe { opus_encoder_ctl(self.raw, GET_LOOKAHEAD, &mut samples as *mut i32) };
        samples.max(0) as u32
    }

    /// Encodes one frame of interleaved samples in -1..1.
    pub fn encode(&mut self, pcm: &[f32]) -> Result<Vec<u8>> {
        let mut out = vec![0u8; 4000];
        let frame = (pcm.len() / self.channels) as c_int;
        let len = unsafe { opus_encode_float(self.raw, pcm.as_ptr(), frame, out.as_mut_ptr(), out.len() as i32) };
        if len < 0 {
            return Err(Error::Unsupported(format!("Opus encoding failed ({len})")));
        }
        out.truncate(len as usize);
        Ok(out)
    }
}

impl Drop for OpusEncoder {
    fn drop(&mut self) {
        unsafe { opus_encoder_destroy(self.raw) };
    }
}
