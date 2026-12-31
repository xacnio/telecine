//! The default output through PulseAudio's simple API, or PipeWire's
//! PulseAudio server, loaded at run time.
//!
//! The simple API can't pause a stream, so a stop drops what the server
//! holds and keeps what wasn't heard of it for the next start; until a start,
//! writes wait here.

use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void};
use std::time::Instant;

use super::super::audio::{DRY, RATE};
use super::super::SoundOut;
use crate::Result;

const SAMPLE_FLOAT32LE: c_int = 5;
const STREAM_PLAYBACK: c_int = 1;
/// 100 ms of frames held at most.
const SIZE: u32 = (RATE / 10) as u32;
/// What the server waits for before it plays, after a start or a stop: 20 ms.
const PREBUF: u32 = (RATE / 50) as u32 * 8;

#[repr(C)]
struct SampleSpec {
    format: c_int,
    rate: u32,
    channels: u8,
}

#[repr(C)]
struct BufferAttr {
    maxlength: u32,
    tlength: u32,
    prebuf: u32,
    minreq: u32,
    fragsize: u32,
}

type New = unsafe extern "C" fn(
    server: *const c_char,
    name: *const c_char,
    direction: c_int,
    device: *const c_char,
    stream: *const c_char,
    spec: *const SampleSpec,
    map: *const c_void,
    attr: *const BufferAttr,
    error: *mut c_int,
) -> *mut c_void;
type Write = unsafe extern "C" fn(stream: *mut c_void, data: *const c_void, bytes: usize, error: *mut c_int) -> c_int;
type Latency = unsafe extern "C" fn(stream: *mut c_void, error: *mut c_int) -> u64;
type Flush = unsafe extern "C" fn(stream: *mut c_void, error: *mut c_int) -> c_int;
type Free = unsafe extern "C" fn(stream: *mut c_void);

pub struct Pulse {
    _library: libloading::Library,
    write: Write,
    latency: Latency,
    flush: Flush,
    free: Free,
    stream: *mut c_void,
    /// Samples waiting for a start.
    pending: VecDeque<f32>,
    /// The last samples given to the server, for a stop to keep.
    history: VecDeque<f32>,
    /// Frames given to the server since it last ran dry, and since when.
    sent: (u64, Instant),
    running: bool,
}

// SAFETY: The stream is used by one thread at a time.
unsafe impl Send for Pulse {}

impl Pulse {
    /// Frames the server holds at least: what it was given less the time
    /// since, as it can't play faster than that.
    fn held(&self) -> u32 {
        let played = self.sent.1.elapsed().as_micros() as u64 * RATE as u64 / 1_000_000;
        self.sent.0.saturating_sub(played) as u32
    }

    /// What the server says it holds, its own latency included. It stops
    /// counting for a while after the stream ran dry, so it may say too much.
    fn said(&self) -> u32 {
        let mut error = 0;
        // SAFETY: An open stream.
        let micros = unsafe { (self.latency)(self.stream, &mut error) };
        if micros == u64::MAX { 0 } else { (micros * RATE as u64 / 1_000_000) as u32 }
    }

    fn send(&mut self, samples: &[f32]) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        let mut error = 0;
        // SAFETY: An open stream and a buffer of the size given.
        if unsafe { (self.write)(self.stream, samples.as_ptr().cast(), samples.len() * 4, &mut error) } < 0 {
            return Err(format!("PulseAudio error {error} playing").into());
        }
        self.history.extend(samples);
        let keep = SIZE as usize * 4;
        if self.history.len() > keep {
            self.history.drain(..self.history.len() - keep);
        }
        if self.held() == 0 {
            self.sent = (0, Instant::now());
        }
        self.sent.0 += (samples.len() / 2) as u64;
        Ok(())
    }

    fn drop_held(&mut self) {
        let mut error = 0;
        // SAFETY: An open stream.
        unsafe { (self.flush)(self.stream, &mut error) };
        self.sent = (0, Instant::now());
    }
}

fn connect(new: New) -> Result<*mut c_void> {
    let spec = SampleSpec { format: SAMPLE_FLOAT32LE, rate: RATE as u32, channels: 2 };
    // Room for twice what is queued: the server takes less than it is asked
    // for at first, and a write past that would wait.
    let attr = BufferAttr { maxlength: u32::MAX, tlength: SIZE * 16, prebuf: PREBUF, minreq: u32::MAX, fragsize: u32::MAX };
    let mut error = 0;
    // SAFETY: Valid pointers, or null where the header allows it.
    let stream = unsafe {
        new(
            std::ptr::null(),
            c"telecine".as_ptr(),
            STREAM_PLAYBACK,
            std::ptr::null(),
            c"playback".as_ptr(),
            &spec,
            std::ptr::null(),
            &attr,
            &mut error,
        )
    };
    if stream.is_null() {
        return Err(format!("PulseAudio error {error} opening the output").into());
    }
    Ok(stream)
}

impl SoundOut for Pulse {
    fn open() -> Result<Self> {
        let missing = |e: libloading::Error| format!("no PulseAudio (libpulse-simple.so.0): {e}");
        // SAFETY: Loading the system's PulseAudio client library and taking
        // functions whose signatures match its header.
        unsafe {
            let library = libloading::Library::new("libpulse-simple.so.0").map_err(missing)?;
            let new = *library.get::<New>(b"pa_simple_new\0").map_err(missing)?;
            let write = *library.get::<Write>(b"pa_simple_write\0").map_err(missing)?;
            let latency = *library.get::<Latency>(b"pa_simple_get_latency\0").map_err(missing)?;
            let flush = *library.get::<Flush>(b"pa_simple_flush\0").map_err(missing)?;
            let free = *library.get::<Free>(b"pa_simple_free\0").map_err(missing)?;
            let stream = connect(new)?;
            Ok(Self {
                _library: library,
                write,
                latency,
                flush,
                free,
                stream,
                pending: VecDeque::new(),
                history: VecDeque::new(),
                sent: (0, Instant::now()),
                running: false,
            })
        }
    }

    fn size(&self) -> u32 {
        SIZE
    }

    /// The least the server holds, so that a figure from it that is too
    /// high never starves it; a write past its buffer waits instead.
    fn queued(&self) -> Result<u32> {
        Ok((self.pending.len() / 2) as u32 + self.held())
    }

    /// What the server says on top, such as its own latency, up to 200 ms.
    fn latency(&self) -> i64 {
        if !self.running {
            return 0;
        }
        let extra = self.said().saturating_sub(self.held()).min(SIZE * 2);
        extra as i64 * crate::HNS / RATE
    }

    /// Its own figure, which may be too high but not too low, has to agree.
    fn dry(&self, queued: u32) -> bool {
        queued < DRY && (self.pending.len() / 2) as u32 + self.said() < DRY
    }

    fn running(&self) -> bool {
        self.running
    }

    fn start(&mut self) -> Result<()> {
        if !self.running {
            self.running = true;
            let pending: Vec<f32> = self.pending.drain(..).collect();
            self.send(&pending)?;
        }
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        if self.running {
            let unheard = self.held() as usize * 2;
            self.drop_held();
            let from = self.history.len().saturating_sub(unheard);
            self.pending = self.history.drain(from..).collect();
            self.history.clear();
            self.running = false;
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.drop_held();
        self.pending.clear();
        self.history.clear();
        self.running = false;
        Ok(())
    }

    fn write(&mut self, samples: impl Iterator<Item = f32>, _frames: u32, gain: f32) -> Result<()> {
        let samples: Vec<f32> = samples.map(|s| s * gain).collect();
        if self.running {
            return self.send(&samples);
        }
        self.pending.extend(samples);
        Ok(())
    }
}

impl Drop for Pulse {
    fn drop(&mut self) {
        // SAFETY: Opened in `open`, freed once.
        unsafe { (self.free)(self.stream) };
    }
}
