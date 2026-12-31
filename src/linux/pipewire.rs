//! Video frames from a PipeWire stream, with libpipewire loaded at run time.
//! Asks for shared-memory buffers in a 32-bit RGB format and keeps the
//! latest frame as BGRX rows.

use std::ffi::{c_char, c_int, c_void};
use std::os::fd::{IntoRawFd, OwnedFd};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::error::{Error, Result};

#[repr(C)]
struct SpaPod {
    size: u32,
    kind: u32,
}

#[repr(C)]
struct SpaHook {
    link: [*mut c_void; 2],
    callbacks: [*const c_void; 2],
    removed: *const c_void,
    private: *mut c_void,
}

#[repr(C)]
struct SpaChunk {
    offset: u32,
    size: u32,
    stride: i32,
    flags: i32,
}

#[repr(C)]
struct SpaData {
    kind: u32,
    flags: u32,
    fd: i64,
    map_offset: u32,
    max_size: u32,
    data: *mut c_void,
    chunk: *mut SpaChunk,
}

#[repr(C)]
struct SpaBuffer {
    metas: u32,
    datas: u32,
    meta: *mut c_void,
    data: *mut SpaData,
}

#[repr(C)]
struct PwBuffer {
    buffer: *mut SpaBuffer,
}

/// `pw_stream_events`, version 0.
#[repr(C)]
struct StreamEvents {
    version: u32,
    destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    state_changed: Option<unsafe extern "C" fn(*mut c_void, c_int, c_int, *const c_char)>,
    control_info: Option<unsafe extern "C" fn(*mut c_void, u32, *const c_void)>,
    io_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *mut c_void, u32)>,
    param_changed: Option<unsafe extern "C" fn(*mut c_void, u32, *const SpaPod)>,
    add_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut PwBuffer)>,
    remove_buffer: Option<unsafe extern "C" fn(*mut c_void, *mut PwBuffer)>,
    process: Option<unsafe extern "C" fn(*mut c_void)>,
    drained: Option<unsafe extern "C" fn(*mut c_void)>,
}

static EVENTS: StreamEvents = StreamEvents {
    version: 0,
    destroy: None,
    state_changed: Some(state_changed),
    control_info: None,
    io_changed: None,
    param_changed: Some(param_changed),
    add_buffer: None,
    remove_buffer: None,
    process: Some(process),
    drained: None,
};

// Pod types.
const ID: u32 = 3;
const INT: u32 = 4;
const RECTANGLE: u32 = 10;
const FRACTION: u32 = 11;
const OBJECT: u32 = 15;
const CHOICE: u32 = 19;
// Choice kinds.
const RANGE: u32 = 1;
const ENUM: u32 = 3;
const FLAGS: u32 = 4;
// Objects and parameters.
const OBJECT_FORMAT: u32 = 0x40003;
const OBJECT_BUFFERS: u32 = 0x40004;
const PARAM_ENUM_FORMAT: u32 = 3;
const PARAM_FORMAT: u32 = 4;
const PARAM_BUFFERS: u32 = 5;
const FORMAT_MEDIA_TYPE: u32 = 1;
const FORMAT_MEDIA_SUBTYPE: u32 = 2;
const FORMAT_VIDEO_FORMAT: u32 = 0x20001;
const FORMAT_VIDEO_SIZE: u32 = 0x20003;
const FORMAT_VIDEO_FRAMERATE: u32 = 0x20004;
const BUFFERS_DATA_TYPE: u32 = 6;
const MEDIA_VIDEO: u32 = 2;
const SUBTYPE_RAW: u32 = 1;
const DATA_MEM_PTR: u32 = 1;
const DATA_MEM_FD: u32 = 2;
const CHUNK_CORRUPTED: i32 = 1;
// Video formats, by byte order.
const RGBX: u32 = 7;
const BGRX: u32 = 8;
const RGBA: u32 = 11;
const BGRA: u32 = 12;
// Stream settings.
const DIRECTION_INPUT: c_int = 0;
const FLAG_AUTOCONNECT: c_int = 1 << 0;
const FLAG_MAP_BUFFERS: c_int = 1 << 2;
const STATE_ERROR: c_int = -1;

type ThreadLoopNew = unsafe extern "C" fn(*const c_char, *const c_void) -> *mut c_void;
type LoopFn = unsafe extern "C" fn(*mut c_void);
type LoopStart = unsafe extern "C" fn(*mut c_void) -> c_int;
type LoopGet = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type ContextNew = unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> *mut c_void;
type ConnectFd = unsafe extern "C" fn(*mut c_void, c_int, *mut c_void, usize) -> *mut c_void;
type CoreDisconnect = unsafe extern "C" fn(*mut c_void) -> c_int;
type PropertiesNew = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type StreamNew = unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void) -> *mut c_void;
type AddListener = unsafe extern "C" fn(*mut c_void, *mut SpaHook, *const StreamEvents, *mut c_void);
type StreamConnect = unsafe extern "C" fn(*mut c_void, c_int, u32, c_int, *mut *const SpaPod, u32) -> c_int;
type UpdateParams = unsafe extern "C" fn(*mut c_void, *mut *const SpaPod, u32) -> c_int;
type Dequeue = unsafe extern "C" fn(*mut c_void) -> *mut PwBuffer;
type Queue = unsafe extern "C" fn(*mut c_void, *mut PwBuffer) -> c_int;
type StreamFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type Init = unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char);

/// The latest frame, shared with PipeWire's thread.
#[derive(Default)]
struct Frame {
    width: usize,
    height: usize,
    /// The stream sends red first.
    swap: bool,
    /// BGRX rows, `width * 4` bytes each.
    pixels: Vec<u8>,
    frames: u64,
    failed: Option<String>,
}

struct Shared {
    frame: Mutex<Frame>,
    changed: Condvar,
}

/// What the callbacks get as their data.
struct State {
    stream: *mut c_void,
    dequeue: Dequeue,
    queue: Queue,
    update_params: UpdateParams,
    shared: Arc<Shared>,
}

/// A running PipeWire video stream.
pub(crate) struct VideoStream {
    _library: libloading::Library,
    thread_loop: *mut c_void,
    context: *mut c_void,
    core: *mut c_void,
    stream: *mut c_void,
    lock: LoopFn,
    unlock: LoopFn,
    stop: LoopFn,
    destroy_loop: LoopFn,
    destroy_context: LoopFn,
    disconnect_core: CoreDisconnect,
    disconnect_stream: StreamFn,
    destroy_stream: LoopFn,
    _hook: Box<SpaHook>,
    _state: Box<State>,
    shared: Arc<Shared>,
}

// SAFETY: The PipeWire objects are only touched under the thread loop's lock.
unsafe impl Send for VideoStream {}

impl VideoStream {
    /// Connects to `node` over `remote`, the portal's PipeWire connection,
    /// and waits for the format. `size` is the size to ask for first.
    pub fn open(remote: OwnedFd, node: u32, size: Option<(u32, u32)>) -> Result<Self> {
        let missing = |err: &dyn std::fmt::Display| Error::Os { context: "Loading libpipewire", message: err.to_string() };
        let shared = Arc::new(Shared { frame: Mutex::new(Frame::default()), changed: Condvar::new() });
        // SAFETY: Loading the system's PipeWire library and taking functions
        // whose signatures match its headers; each object is used as they say.
        let this = unsafe {
            let library = libloading::Library::new("libpipewire-0.3.so.0").map_err(|e| missing(&e))?;
            macro_rules! get {
                ($name:literal, $ty:ty) => {
                    *library.get::<$ty>(concat!($name, "\0").as_bytes()).map_err(|e| missing(&e))?
                };
            }
            let init = get!("pw_init", Init);
            let loop_new = get!("pw_thread_loop_new", ThreadLoopNew);
            let loop_get = get!("pw_thread_loop_get_loop", LoopGet);
            let loop_start = get!("pw_thread_loop_start", LoopStart);
            let lock = get!("pw_thread_loop_lock", LoopFn);
            let unlock = get!("pw_thread_loop_unlock", LoopFn);
            let stop = get!("pw_thread_loop_stop", LoopFn);
            let destroy_loop = get!("pw_thread_loop_destroy", LoopFn);
            let context_new = get!("pw_context_new", ContextNew);
            let destroy_context = get!("pw_context_destroy", LoopFn);
            let connect_fd = get!("pw_context_connect_fd", ConnectFd);
            let disconnect_core = get!("pw_core_disconnect", CoreDisconnect);
            let properties = get!("pw_properties_new_string", PropertiesNew);
            let stream_new = get!("pw_stream_new", StreamNew);
            let add_listener = get!("pw_stream_add_listener", AddListener);
            let connect = get!("pw_stream_connect", StreamConnect);
            let update_params = get!("pw_stream_update_params", UpdateParams);
            let dequeue = get!("pw_stream_dequeue_buffer", Dequeue);
            let queue = get!("pw_stream_queue_buffer", Queue);
            let disconnect_stream = get!("pw_stream_disconnect", StreamFn);
            let destroy_stream = get!("pw_stream_destroy", LoopFn);

            init(std::ptr::null_mut(), std::ptr::null_mut());
            let failed = |context: &'static str| Error::Os { context, message: std::io::Error::last_os_error().to_string() };
            let thread_loop = loop_new(c"telecine capture".as_ptr(), std::ptr::null());
            if thread_loop.is_null() {
                return Err(failed("Starting PipeWire"));
            }
            let mut this = Self {
                _library: library,
                thread_loop,
                context: std::ptr::null_mut(),
                core: std::ptr::null_mut(),
                stream: std::ptr::null_mut(),
                lock,
                unlock,
                stop,
                destroy_loop,
                destroy_context,
                disconnect_core,
                disconnect_stream,
                destroy_stream,
                _hook: Box::new(std::mem::zeroed()),
                _state: Box::new(State { stream: std::ptr::null_mut(), dequeue, queue, update_params, shared: shared.clone() }),
                shared,
            };
            if loop_start(thread_loop) < 0 {
                return Err(failed("Starting PipeWire"));
            }
            lock(thread_loop);
            let opened = (|| {
                this.context = context_new(loop_get(thread_loop), std::ptr::null_mut(), 0);
                if this.context.is_null() {
                    return Err(failed("Starting PipeWire"));
                }
                // Takes the descriptor, closed with the core.
                this.core = connect_fd(this.context, remote.into_raw_fd(), std::ptr::null_mut(), 0);
                if this.core.is_null() {
                    return Err(failed("Connecting to PipeWire"));
                }
                let props = properties(c"media.type=Video media.category=Capture media.role=Screen".as_ptr());
                this.stream = stream_new(this.core, c"telecine".as_ptr(), props);
                if this.stream.is_null() {
                    return Err(failed("Opening the PipeWire stream"));
                }
                this._state.stream = this.stream;
                let state: *mut State = &mut *this._state;
                add_listener(this.stream, &mut *this._hook, &EVENTS, state.cast());
                let format = enum_format(size.unwrap_or((1920, 1080)));
                let mut params = [format.as_ptr().cast::<SpaPod>()];
                let flags = FLAG_AUTOCONNECT | FLAG_MAP_BUFFERS;
                if connect(this.stream, DIRECTION_INPUT, node, flags, params.as_mut_ptr(), 1) < 0 {
                    return Err(failed("Connecting the PipeWire stream"));
                }
                Ok(())
            })();
            unlock(thread_loop);
            opened?;
            this
        };
        wait_for_picture(&this.shared)?;
        Ok(this)
    }

    /// The stream's size now.
    pub fn size(&self) -> (u32, u32) {
        let frame = self.shared.frame.lock().unwrap();
        (frame.width as u32, frame.height as u32)
    }

    /// Copies the latest frame into `out`, `width` by `height` BGRX, from
    /// `x`, `y` of the stream. What the stream doesn't cover stays as it was.
    pub fn copy(&self, out: &mut [u8], (width, height): (usize, usize), (x, y): (usize, usize)) -> Result<()> {
        let frame = self.shared.frame.lock().unwrap();
        if let Some(why) = &frame.failed {
            return Err(Error::Os { context: "Capturing the screen", message: why.clone() });
        }
        let columns = width.min(frame.width.saturating_sub(x));
        for row in 0..height.min(frame.height.saturating_sub(y)) {
            let from = ((y + row) * frame.width + x) * 4;
            out[row * width * 4..][..columns * 4].copy_from_slice(&frame.pixels[from..from + columns * 4]);
        }
        Ok(())
    }
}

/// Waits for the format and the first frame.
fn wait_for_picture(shared: &Shared) -> Result<()> {
    let until = Instant::now() + Duration::from_secs(5);
    let mut frame = shared.frame.lock().unwrap();
    loop {
        if let Some(why) = &frame.failed {
            return Err(Error::Os { context: "Capturing the screen", message: why.clone() });
        }
        if frame.width > 0 && frame.frames > 0 {
            return Ok(());
        }
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(Error::Unsupported("the screen cast sent no picture".into()));
        }
        frame = shared.changed.wait_timeout(frame, left).unwrap().0;
    }
}

impl Drop for VideoStream {
    fn drop(&mut self) {
        // SAFETY: Each object was made in `open` and is ended once, the
        // stream and core under the lock, the rest after the loop stopped.
        unsafe {
            (self.lock)(self.thread_loop);
            if !self.stream.is_null() {
                (self.disconnect_stream)(self.stream);
                (self.destroy_stream)(self.stream);
            }
            if !self.core.is_null() {
                (self.disconnect_core)(self.core);
            }
            (self.unlock)(self.thread_loop);
            (self.stop)(self.thread_loop);
            if !self.context.is_null() {
                (self.destroy_context)(self.context);
            }
            (self.destroy_loop)(self.thread_loop);
        }
    }
}

unsafe extern "C" fn state_changed(data: *mut c_void, _old: c_int, state: c_int, error: *const c_char) {
    // SAFETY: `data` is the State given with the listener.
    let state_data = unsafe { &*(data as *const State) };
    if state == STATE_ERROR {
        let why = if error.is_null() {
            "the PipeWire stream failed".to_string()
        } else {
            // SAFETY: PipeWire passes a C string.
            unsafe { std::ffi::CStr::from_ptr(error) }.to_string_lossy().into_owned()
        };
        state_data.shared.frame.lock().unwrap().failed = Some(why);
        state_data.shared.changed.notify_all();
    }
}

unsafe extern "C" fn param_changed(data: *mut c_void, id: u32, param: *const SpaPod) {
    if id != PARAM_FORMAT || param.is_null() {
        return;
    }
    // SAFETY: `data` is the State; `param` a pod PipeWire keeps for the call.
    let state = unsafe { &*(data as *const State) };
    let Some((format, width, height)) = (unsafe { parse_format(param) }) else { return };
    {
        let mut frame = state.shared.frame.lock().unwrap();
        frame.width = width as usize;
        frame.height = height as usize;
        frame.swap = matches!(format, RGBX | RGBA);
        frame.pixels = vec![0; width as usize * height as usize * 4];
    }
    let buffers = buffers_param();
    let mut params = [buffers.as_ptr().cast::<SpaPod>()];
    // SAFETY: On PipeWire's thread, with the loop locked, as callbacks are.
    unsafe { (state.update_params)(state.stream, params.as_mut_ptr(), 1) };
    state.shared.changed.notify_all();
}

unsafe extern "C" fn process(data: *mut c_void) {
    // SAFETY: `data` is the State; the buffer is ours until queued back.
    unsafe {
        let state = &*(data as *const State);
        let buffer = (state.dequeue)(state.stream);
        if buffer.is_null() {
            return;
        }
        let spa = (*buffer).buffer;
        if !spa.is_null() && (*spa).datas > 0 {
            let plane = &*(*spa).data;
            let chunk = plane.chunk;
            let usable = !plane.data.is_null()
                && !chunk.is_null()
                && (*chunk).flags & CHUNK_CORRUPTED == 0
                && (*chunk).size > 0;
            if usable {
                let mut frame = state.shared.frame.lock().unwrap();
                let (width, height) = (frame.width, frame.height);
                let stride = match (*chunk).stride {
                    s if s > 0 => s as usize,
                    _ => width * 4,
                };
                let offset = (*chunk).offset as usize % plane.max_size.max(1) as usize;
                let available = (plane.max_size as usize).saturating_sub(offset);
                let rows = height.min(available / stride.max(1));
                let source = std::slice::from_raw_parts((plane.data as *const u8).add(offset), rows * stride);
                let swap = frame.swap;
                for row in 0..rows {
                    let from = &source[row * stride..][..(width * 4).min(stride)];
                    let to = &mut frame.pixels[row * width * 4..][..from.len()];
                    if swap {
                        for (to, from) in to.as_chunks_mut::<4>().0.iter_mut().zip(from.as_chunks::<4>().0) {
                            *to = [from[2], from[1], from[0], 255];
                        }
                    } else {
                        to.copy_from_slice(from);
                    }
                }
                frame.frames += 1;
                drop(frame);
                state.shared.changed.notify_all();
            }
        }
        (state.queue)(state.stream, buffer);
    }
}

/// A pod: its size and type, the body, and padding to 8 bytes.
fn pod(kind: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len().next_multiple_of(8));
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&kind.to_le_bytes());
    out.extend_from_slice(body);
    out.resize(8 + body.len().next_multiple_of(8), 0);
    out
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A choice of `kind` over values of pod type `child`, `size` bytes each.
fn choice(kind: u32, child: u32, size: u32, values: &[u32]) -> Vec<u8> {
    let mut body = words(&[kind, 0, size, child]);
    body.extend(words(values));
    pod(CHOICE, &body)
}

fn object(kind: u32, id: u32, properties: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let mut body = words(&[kind, id]);
    for (key, value) in properties {
        body.extend(words(&[*key, 0]));
        body.extend_from_slice(value);
    }
    pod(OBJECT, &body)
}

/// Raw video in a 32-bit RGB order, at any size and rate.
fn enum_format((width, height): (u32, u32)) -> Vec<u8> {
    object(
        OBJECT_FORMAT,
        PARAM_ENUM_FORMAT,
        &[
            (FORMAT_MEDIA_TYPE, pod(ID, &words(&[MEDIA_VIDEO]))),
            (FORMAT_MEDIA_SUBTYPE, pod(ID, &words(&[SUBTYPE_RAW]))),
            (FORMAT_VIDEO_FORMAT, choice(ENUM, ID, 4, &[BGRX, BGRX, BGRA, RGBX, RGBA])),
            (FORMAT_VIDEO_SIZE, choice(RANGE, RECTANGLE, 8, &[width, height, 1, 1, 16384, 16384])),
            (FORMAT_VIDEO_FRAMERATE, choice(RANGE, FRACTION, 8, &[60, 1, 0, 1, 360, 1])),
        ],
    )
}

/// Buffers in memory we can read, not on the GPU.
fn buffers_param() -> Vec<u8> {
    let types = (1 << DATA_MEM_PTR) | (1 << DATA_MEM_FD);
    object(OBJECT_BUFFERS, PARAM_BUFFERS, &[(BUFFERS_DATA_TYPE, choice(FLAGS, INT, 4, &[types]))])
}

/// The video format and size of a Format object.
///
/// # Safety
/// `param` points to a whole pod.
unsafe fn parse_format(param: *const SpaPod) -> Option<(u32, u32, u32)> {
    // SAFETY: The caller's promise: a header and `size` bytes after it.
    let body = unsafe {
        if (*param).kind != OBJECT {
            return None;
        }
        std::slice::from_raw_parts((param as *const u8).add(8), (*param).size as usize)
    };
    parse_object(body)
}

fn parse_object(body: &[u8]) -> Option<(u32, u32, u32)> {
    let word = |at: usize| body.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let (mut format, mut size) = (None, None);
    let mut at = 8;
    while at + 16 <= body.len() {
        let (key, value_size, value_kind) = (word(at)?, word(at + 8)? as usize, word(at + 12)?);
        // A fixed choice keeps its value first, after its own header.
        let value = if value_kind == CHOICE { at + 16 + 16 } else { at + 16 };
        match key {
            FORMAT_VIDEO_FORMAT => format = word(value),
            FORMAT_VIDEO_SIZE => size = Some((word(value)?, word(value + 4)?)),
            _ => {}
        }
        at += 16 + value_size.next_multiple_of(8);
    }
    let (width, height) = size?;
    let format = format?;
    (matches!(format, BGRX | BGRA | RGBX | RGBA) && width > 0 && height > 0).then_some((format, width, height))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_back_the_format_it_asks_for() {
        let format = enum_format((1280, 720));
        assert_eq!(format.len() % 8, 0);
        assert_eq!(u32::from_le_bytes(format[0..4].try_into().unwrap()) as usize, format.len() - 8);
        assert_eq!(parse_object(&format[8..]), Some((BGRX, 1280, 720)));
        let fixed = object(
            OBJECT_FORMAT,
            PARAM_FORMAT,
            &[
                (FORMAT_MEDIA_TYPE, pod_id(MEDIA_VIDEO)),
                (FORMAT_VIDEO_FORMAT, pod_id(RGBA)),
                (FORMAT_VIDEO_SIZE, pod(RECTANGLE, &words(&[640, 480]))),
            ],
        );
        assert_eq!(parse_object(&fixed[8..]), Some((RGBA, 640, 480)));
    }

    fn pod_id(id: u32) -> Vec<u8> {
        pod(ID, &words(&[id]))
    }
}
