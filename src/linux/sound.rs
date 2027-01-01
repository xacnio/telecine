//! Sound from PulseAudio, or PipeWire's PulseAudio server, loaded at run
//! time.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::thread::JoinHandle;

use crate::audio_input::AudioSource;
use crate::clock::{now_hns, HNS_PER_SEC};
use crate::error::{Error, Result};
use crate::session::{AudioChunk, Opened};

const SAMPLE_FLOAT32LE: c_int = 5;
const STREAM_RECORD: c_int = 2;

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
type Read = unsafe extern "C" fn(stream: *mut c_void, data: *mut c_void, bytes: usize, error: *mut c_int) -> c_int;
type Latency = unsafe extern "C" fn(stream: *mut c_void, error: *mut c_int) -> u64;
type Free = unsafe extern "C" fn(stream: *mut c_void);

/// Opens `source` as interleaved stereo at `rate`: devices through
/// PulseAudio's simple API, programs through monitor streams.
pub(crate) fn open_audio(source: &AudioSource, rate: u32, stop: &Arc<AtomicBool>) -> Result<Opened> {
    let device = match source {
        AudioSource::System => Some(c"@DEFAULT_MONITOR@".to_owned()),
        AudioSource::Playback(sink) => Some(name(&format!("{sink}.monitor"))?),
        AudioSource::Microphone(None) => None,
        AudioSource::Microphone(Some(id)) => Some(name(id)?),
        AudioSource::Process(pid) => return super::pulse::programs(*pid, false, rate),
        AudioSource::SystemExcept(pid) => return super::pulse::programs(*pid, true, rate),
    };
    let input = Input::open(device.as_deref(), rate)?;
    let (tx, rx) = std::sync::mpsc::channel();
    let thread = input.spawn(tx, stop.clone())?;
    Ok(Opened { rx, keep: Box::new(thread) })
}

fn name(text: &str) -> Result<std::ffi::CString> {
    std::ffi::CString::new(text).map_err(|_| Error::Unsupported(format!("no sound device \"{text}\"")))
}

/// An open recording stream.
pub(crate) struct Input {
    _library: libloading::Library,
    read: Read,
    latency: Latency,
    free: Free,
    stream: *mut c_void,
    rate: u32,
}

// SAFETY: The stream is read by one thread at a time.
unsafe impl Send for Input {}

impl Input {
    /// Opens `device`, such as `@DEFAULT_MONITOR@` for what the default output
    /// plays, or the default microphone for `None`. Interleaved stereo at `rate`.
    pub fn open(device: Option<&CStr>, rate: u32) -> Result<Self> {
        let missing = |err: &dyn std::fmt::Display| Error::Os { context: "Loading libpulse-simple", message: err.to_string() };
        // SAFETY: Loading the system's PulseAudio client library and taking
        // functions whose signatures match its header.
        unsafe {
            let library = libloading::Library::new("libpulse-simple.so.0").map_err(|e| missing(&e))?;
            let new = *library.get::<New>(b"pa_simple_new\0").map_err(|e| missing(&e))?;
            let read = *library.get::<Read>(b"pa_simple_read\0").map_err(|e| missing(&e))?;
            let latency = *library.get::<Latency>(b"pa_simple_get_latency\0").map_err(|e| missing(&e))?;
            let free = *library.get::<Free>(b"pa_simple_free\0").map_err(|e| missing(&e))?;
            let spec = SampleSpec { format: SAMPLE_FLOAT32LE, rate, channels: 2 };
            // Small fragments: 10 ms reads.
            let fragment = rate / 100 * 8;
            let attr = BufferAttr { maxlength: u32::MAX, tlength: u32::MAX, prebuf: u32::MAX, minreq: u32::MAX, fragsize: fragment };
            let mut error = 0;
            let stream = new(
                std::ptr::null(),
                c"telecine".as_ptr(),
                STREAM_RECORD,
                device.map_or(std::ptr::null(), CStr::as_ptr),
                c"recording".as_ptr(),
                &spec,
                std::ptr::null(),
                &attr,
                &mut error,
            );
            if stream.is_null() {
                return Err(Error::Os { context: "Opening the sound device", message: format!("PulseAudio error {error}") });
            }
            Ok(Self { _library: library, read, latency, free, stream, rate })
        }
    }

    /// Reads 10 ms at a time into `tx` until `stop`, then closes.
    pub fn spawn(self, tx: Sender<AudioChunk>, stop: Arc<AtomicBool>) -> Result<JoinHandle<()>> {
        std::thread::Builder::new()
            .name("telecine sound input".into())
            .spawn(move || {
                // The whole input moves here, not its fields one by one.
                let input = self;
                let frames = (input.rate / 100) as usize;
                let mut pcm = vec![0f32; frames * 2];
                while !stop.load(Ordering::Acquire) {
                    let mut error = 0;
                    // SAFETY: An open stream and a buffer of the size given.
                    let read = unsafe { (input.read)(input.stream, pcm.as_mut_ptr().cast(), pcm.len() * 4, &mut error) };
                    if read < 0 {
                        break;
                    }
                    // SAFETY: An open stream.
                    let latency = unsafe { (input.latency)(input.stream, &mut error) } as i64 * 10;
                    // The last sample was heard `latency` ago; the first a chunk before that.
                    let at = now_hns() - latency - frames as i64 * HNS_PER_SEC / input.rate as i64;
                    if tx.send(AudioChunk { at, pcm: pcm.clone() }).is_err() {
                        break;
                    }
                }
            })
            .map_err(Error::Io)
    }
}

impl Drop for Input {
    fn drop(&mut self) {
        // SAFETY: Opened in `open`, freed once.
        unsafe { (self.free)(self.stream) };
    }
}
