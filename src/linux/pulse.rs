//! PulseAudio's full client API, loaded at run time: the sound devices, and
//! the sound of chosen programs through monitor streams of their playback.
//! PipeWire's PulseAudio server takes the same calls.

use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::audio_input::AudioDevice;
use crate::clock::{now_hns, HNS_PER_SEC};
use crate::error::{Error, Result};
use crate::session::{AudioChunk, Opened};

const SAMPLE_FLOAT32LE: c_int = 5;
const CONTEXT_READY: c_int = 4;
const CONTEXT_FAILED: c_int = 5;
const CONTEXT_TERMINATED: c_int = 6;
const STREAM_READY: c_int = 2;
const OPERATION_RUNNING: c_int = 0;
const STREAM_INTERPOLATE_TIMING: c_int = 2;
const STREAM_AUTO_TIMING_UPDATE: c_int = 8;
const STREAM_DONT_MOVE: c_int = 512;
const STREAM_ADJUST_LATENCY: c_int = 8192;
const SUBSCRIPTION_MASK_SINK_INPUT: c_int = 4;
const EVENT_FACILITY_MASK: c_int = 0x0f;
const EVENT_SINK_INPUT: c_int = 2;
const EVENT_TYPE_MASK: c_int = 0x30;
const EVENT_REMOVE: c_int = 0x20;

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

type Ptr = *mut c_void;
type InfoCb = unsafe extern "C" fn(Ptr, *const u8, c_int, Ptr);
type ServerCb = unsafe extern "C" fn(Ptr, *const u8, Ptr);
type NotifyCb = unsafe extern "C" fn(Ptr, Ptr);
type SubscribeCb = unsafe extern "C" fn(Ptr, c_int, u32, Ptr);
type SuccessCb = unsafe extern "C" fn(Ptr, c_int, Ptr);
type RequestCb = unsafe extern "C" fn(Ptr, usize, Ptr);

macro_rules! api {
    ($($name:ident: $symbol:literal => fn($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        /// The functions taken from libpulse.
        struct Api {
            _library: libloading::Library,
            $($name: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
        }

        impl Api {
            fn load() -> std::result::Result<Self, String> {
                let missing = |err: &dyn std::fmt::Display| err.to_string();
                // SAFETY: Loading the system's PulseAudio client library and
                // taking functions whose signatures match its headers.
                unsafe {
                    let library = libloading::Library::new("libpulse.so.0").map_err(|e| missing(&e))?;
                    $(let $name = *library.get(concat!($symbol, "\0").as_bytes()).map_err(|e| missing(&e))?;)*
                    Ok(Self { _library: library, $($name,)* })
                }
            }
        }
    };
}

api! {
    mainloop_new: "pa_threaded_mainloop_new" => fn() -> Ptr;
    mainloop_api: "pa_threaded_mainloop_get_api" => fn(Ptr) -> Ptr;
    mainloop_start: "pa_threaded_mainloop_start" => fn(Ptr) -> c_int;
    mainloop_stop: "pa_threaded_mainloop_stop" => fn(Ptr);
    mainloop_free: "pa_threaded_mainloop_free" => fn(Ptr);
    lock: "pa_threaded_mainloop_lock" => fn(Ptr);
    unlock: "pa_threaded_mainloop_unlock" => fn(Ptr);
    wait: "pa_threaded_mainloop_wait" => fn(Ptr);
    signal: "pa_threaded_mainloop_signal" => fn(Ptr, c_int);
    context_new: "pa_context_new" => fn(Ptr, *const c_char) -> Ptr;
    context_state_callback: "pa_context_set_state_callback" => fn(Ptr, NotifyCb, Ptr);
    context_connect: "pa_context_connect" => fn(Ptr, *const c_char, c_int, Ptr) -> c_int;
    context_state: "pa_context_get_state" => fn(Ptr) -> c_int;
    context_disconnect: "pa_context_disconnect" => fn(Ptr);
    context_unref: "pa_context_unref" => fn(Ptr);
    server_info: "pa_context_get_server_info" => fn(Ptr, ServerCb, Ptr) -> Ptr;
    sinks: "pa_context_get_sink_info_list" => fn(Ptr, InfoCb, Ptr) -> Ptr;
    sink_by_index: "pa_context_get_sink_info_by_index" => fn(Ptr, u32, InfoCb, Ptr) -> Ptr;
    sources: "pa_context_get_source_info_list" => fn(Ptr, InfoCb, Ptr) -> Ptr;
    sink_inputs: "pa_context_get_sink_input_info_list" => fn(Ptr, InfoCb, Ptr) -> Ptr;
    sink_input: "pa_context_get_sink_input_info" => fn(Ptr, u32, InfoCb, Ptr) -> Ptr;
    subscribe_callback: "pa_context_set_subscribe_callback" => fn(Ptr, SubscribeCb, Ptr);
    subscribe: "pa_context_subscribe" => fn(Ptr, c_int, Option<SuccessCb>, Ptr) -> Ptr;
    operation_state: "pa_operation_get_state" => fn(Ptr) -> c_int;
    operation_unref: "pa_operation_unref" => fn(Ptr);
    stream_new: "pa_stream_new" => fn(Ptr, *const c_char, *const SampleSpec, Ptr) -> Ptr;
    stream_read_callback: "pa_stream_set_read_callback" => fn(Ptr, RequestCb, Ptr);
    stream_monitor: "pa_stream_set_monitor_stream" => fn(Ptr, u32) -> c_int;
    stream_connect_record: "pa_stream_connect_record" => fn(Ptr, *const c_char, *const BufferAttr, c_int) -> c_int;
    stream_peek: "pa_stream_peek" => fn(Ptr, *mut *const c_void, *mut usize) -> c_int;
    stream_drop: "pa_stream_drop" => fn(Ptr) -> c_int;
    stream_latency: "pa_stream_get_latency" => fn(Ptr, *mut u64, *mut c_int) -> c_int;
    stream_state: "pa_stream_get_state" => fn(Ptr) -> c_int;
    stream_disconnect: "pa_stream_disconnect" => fn(Ptr) -> c_int;
    stream_unref: "pa_stream_unref" => fn(Ptr);
    proplist_gets: "pa_proplist_gets" => fn(Ptr, *const c_char) -> *const c_char;
}

static API: std::sync::OnceLock<std::result::Result<Api, String>> = std::sync::OnceLock::new();

/// libpulse, loaded once.
fn api() -> Result<&'static Api> {
    API.get_or_init(Api::load).as_ref().map_err(|e| Error::Os { context: "Loading libpulse", message: e.clone() })
}

/// libpulse in a callback, which only runs once it's loaded.
fn loaded() -> &'static Api {
    match API.get() {
        Some(Ok(api)) => api,
        _ => unreachable!("a PulseAudio callback before the library loaded"),
    }
}

/// A string field of an info struct, at `offset`.
///
/// # Safety
/// `info` points to the struct, whose field at `offset` is a C string or null.
unsafe fn text(info: *const u8, offset: usize) -> Option<String> {
    unsafe {
        let p = *(info.add(offset) as *const *const c_char);
        (!p.is_null()).then(|| CStr::from_ptr(p).to_string_lossy().into_owned())
    }
}

/// # Safety
/// `info` points to the struct, with a `u32` at `offset`.
unsafe fn number(info: *const u8, offset: usize) -> u32 {
    unsafe { *(info.add(offset) as *const u32) }
}

// Field offsets, the same on every 64-bit system.
const SINK_NAME: usize = 0;
const SINK_INDEX: usize = 8;
const SINK_DESCRIPTION: usize = 16;
const SINK_MONITOR: usize = 308;
const SOURCE_MONITOR_OF: usize = 308;
const INPUT_INDEX: usize = 0;
const INPUT_SINK: usize = 24;
const INPUT_PROPLIST: usize = 344;
const SERVER_SINK: usize = 48;
const SERVER_SOURCE: usize = 56;

/// A connected context on a running main loop. Calls happen with the loop
/// locked.
struct Connection {
    api: &'static Api,
    mainloop: Ptr,
    context: Ptr,
}

// SAFETY: The loop's lock guards the context, whichever thread holds it.
unsafe impl Send for Connection {}

unsafe extern "C" fn wake(_: Ptr, mainloop: Ptr) {
    // SAFETY: The user data is the running main loop.
    unsafe { (loaded().signal)(mainloop, 0) };
}

impl Connection {
    fn open() -> Result<Self> {
        let api = api()?;
        let failed = |message: &str| Error::Os { context: "Connecting to PulseAudio", message: message.into() };
        // SAFETY: Each call gets what the one before made; the loop is locked
        // around calls into the context.
        unsafe {
            let mainloop = (api.mainloop_new)();
            if mainloop.is_null() {
                return Err(failed("no main loop"));
            }
            let context = (api.context_new)((api.mainloop_api)(mainloop), c"telecine".as_ptr());
            if context.is_null() {
                (api.mainloop_free)(mainloop);
                return Err(failed("no context"));
            }
            let connection = Self { api, mainloop, context };
            (api.context_state_callback)(context, wake, mainloop);
            if (api.context_connect)(context, std::ptr::null(), 0, std::ptr::null_mut()) < 0 {
                return Err(failed("the server refused"));
            }
            (api.lock)(mainloop);
            if (api.mainloop_start)(mainloop) < 0 {
                (api.unlock)(mainloop);
                return Err(failed("the main loop didn't start"));
            }
            loop {
                match (api.context_state)(context) {
                    CONTEXT_READY => break,
                    CONTEXT_FAILED | CONTEXT_TERMINATED => {
                        (api.unlock)(mainloop);
                        return Err(failed("no server"));
                    }
                    _ => (api.wait)(mainloop),
                }
            }
            (api.unlock)(mainloop);
            Ok(connection)
        }
    }

    /// Runs `f` with the loop locked.
    fn locked<T>(&self, f: impl FnOnce() -> T) -> T {
        // SAFETY: A running loop; locked and unlocked in pairs.
        unsafe { (self.api.lock)(self.mainloop) };
        let out = f();
        // SAFETY: As above.
        unsafe { (self.api.unlock)(self.mainloop) };
        out
    }

    /// Waits, with the loop locked, until `op` is done.
    ///
    /// # Safety
    /// The loop is locked and `op` an operation from this context.
    unsafe fn finish(&self, op: Ptr) {
        if op.is_null() {
            return;
        }
        unsafe {
            while (self.api.operation_state)(op) == OPERATION_RUNNING {
                (self.api.wait)(self.mainloop);
            }
            (self.api.operation_unref)(op);
        }
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        // SAFETY: Made in `open`; the loop stops before the context goes.
        unsafe {
            (self.api.lock)(self.mainloop);
            (self.api.context_disconnect)(self.context);
            (self.api.unlock)(self.mainloop);
            (self.api.mainloop_stop)(self.mainloop);
            (self.api.context_unref)(self.context);
            (self.api.mainloop_free)(self.mainloop);
        }
    }
}

/// What a list query collects, and the loop to wake at its end.
struct Listing<T> {
    mainloop: Ptr,
    items: Vec<T>,
    read: unsafe fn(*const u8) -> T,
}

unsafe extern "C" fn listed<T>(_: Ptr, info: *const u8, eol: c_int, user: Ptr) {
    // SAFETY: The user data is the `Listing` the query was given, alive until
    // it ends.
    unsafe {
        let listing = &mut *(user as *mut Listing<T>);
        if eol == 0 && !info.is_null() {
            listing.items.push((listing.read)(info));
        }
        (loaded().signal)(listing.mainloop, 0);
    }
}

unsafe extern "C" fn served(_: Ptr, info: *const u8, user: Ptr) {
    // SAFETY: As in `listed`.
    unsafe {
        let listing = &mut *(user as *mut Listing<(Option<String>, Option<String>)>);
        if !info.is_null() {
            listing.items.push((text(info, SERVER_SINK), text(info, SERVER_SOURCE)));
        }
        (loaded().signal)(listing.mainloop, 0);
    }
}

impl Connection {
    /// Runs a list query and collects what `read` takes from each entry.
    fn list<T>(&self, read: unsafe fn(*const u8) -> T, query: impl FnOnce(InfoCb, Ptr) -> Ptr) -> Vec<T> {
        let mut listing = Listing { mainloop: self.mainloop, items: Vec::new(), read };
        self.locked(|| {
            let op = query(listed::<T>, (&raw mut listing).cast());
            // SAFETY: Locked, and the op is this context's.
            unsafe { self.finish(op) };
        });
        listing.items
    }
}

/// The sound devices: playback devices by sink name, inputs by source name,
/// leaving out the monitors of playback devices.
pub fn audio_devices() -> Result<Vec<AudioDevice>> {
    let connection = Connection::open()?;
    let (api, context) = (connection.api, connection.context);
    let mut server = Listing { mainloop: connection.mainloop, items: Vec::new(), read: |_| (None::<String>, None::<String>) };
    connection.locked(|| {
        // SAFETY: Locked; `server` outlives the query.
        unsafe { connection.finish((api.server_info)(context, served, (&raw mut server).cast())) };
    });
    let (default_sink, default_source) = server.items.pop().unwrap_or_default();
    // SAFETY: The queries take the loop's context and their callbacks.
    let sinks = connection.list(entry_of, |cb, user| unsafe { (api.sinks)(context, cb, user) });
    let sources = connection.list(entry_of, |cb, user| unsafe { (api.sources)(context, cb, user) });
    let mut out = Vec::new();
    for (id, name, _) in sinks {
        let default = default_sink.as_deref() == Some(id.as_str());
        out.push(AudioDevice { id, name, input: false, default });
    }
    for (id, name, monitor_of) in sources {
        if monitor_of != u32::MAX {
            continue;
        }
        let default = default_source.as_deref() == Some(id.as_str());
        out.push(AudioDevice { id, name, input: true, default });
    }
    Ok(out)
}

/// Name, description, and the sink a source monitors (the same offset holds
/// a sink's monitor source).
///
/// # Safety
/// `info` is a sink or source info.
unsafe fn entry_of(info: *const u8) -> (String, String, u32) {
    unsafe { (text(info, SINK_NAME).unwrap_or_default(), text(info, SINK_DESCRIPTION).unwrap_or_default(), number(info, SOURCE_MONITOR_OF)) }
}

/// Whether process `pid` is `root` or one of its children.
fn descends_from(mut pid: u32, root: u32) -> bool {
    for _ in 0..64 {
        if pid == root {
            return true;
        }
        if pid <= 1 {
            return false;
        }
        // The parent is the field after the name, which is in parentheses.
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat")) else { return false };
        let Some(parent) = stat.rsplit_once(')').and_then(|(_, rest)| rest.split_whitespace().nth(1)?.parse().ok()) else {
            return false;
        };
        pid = parent;
    }
    false
}

/// Sound from many streams summed on one timeline of frames counted from
/// `origin`, handed on once it's old enough that nothing more will come.
struct Sum {
    origin: i64,
    rate: u32,
    /// Frame the buffer starts at.
    head: i64,
    buffer: VecDeque<f32>,
}

impl Sum {
    fn add(&mut self, at: i64, pcm: &[f32]) {
        let mut at = at;
        let mut pcm = pcm;
        if at < self.head {
            let skip = ((self.head - at) as usize * 2).min(pcm.len());
            pcm = &pcm[skip..];
            at = self.head;
        }
        let from = (at - self.head) as usize * 2;
        if self.buffer.len() < from + pcm.len() {
            self.buffer.resize(from + pcm.len(), 0.0);
        }
        for (i, &s) in pcm.iter().enumerate() {
            self.buffer[from + i] += s;
        }
    }

    /// The frames before `until`, as a chunk.
    fn take(&mut self, until: i64) -> Option<AudioChunk> {
        let frames = until - self.head;
        if frames <= 0 {
            return None;
        }
        if self.buffer.len() < frames as usize * 2 {
            self.buffer.resize(frames as usize * 2, 0.0);
        }
        let pcm: Vec<f32> = self.buffer.drain(..frames as usize * 2).collect();
        let at = self.origin + self.head * HNS_PER_SEC / self.rate as i64;
        self.head = until;
        Some(AudioChunk { at, pcm })
    }

    fn frame_at(&self, hns: i64) -> i64 {
        ((hns - self.origin) as i128 * self.rate as i128 / HNS_PER_SEC as i128) as i64
    }
}

/// One program stream's monitor.
struct Watch {
    stream: Ptr,
    /// Frame on the sum's timeline its next sound goes to.
    next: Option<i64>,
    /// How far the stream's own times run from `next`, averaged, in frames.
    drift: f32,
}

/// What the callbacks of a program capture share.
struct Programs {
    context: Ptr,
    rate: u32,
    root: u32,
    exclude: bool,
    watches: HashMap<u32, Box<(Watch, *mut Programs)>>,
    sum: Arc<Mutex<Sum>>,
}

// SAFETY: Touched only with the loop locked.
unsafe impl Send for Programs {}

/// Where a program's stream plays, and which process it belongs to.
///
/// # Safety
/// `info` is a sink input info.
unsafe fn input_of(info: *const u8) -> (u32, u32, Option<u32>) {
    unsafe {
        let proplist = *(info.add(INPUT_PROPLIST) as *const Ptr);
        (number(info, INPUT_INDEX), number(info, INPUT_SINK), pid_of(proplist))
    }
}

/// The process id a stream's properties name.
///
/// # Safety
/// `proplist` is null or a live property list.
unsafe fn pid_of(proplist: Ptr) -> Option<u32> {
    if proplist.is_null() {
        return None;
    }
    // SAFETY: A live list and a C string key.
    let value = unsafe { (loaded().proplist_gets)(proplist, c"application.process.id".as_ptr()) };
    if value.is_null() {
        return None;
    }
    // SAFETY: The list's own string, read at once.
    unsafe { CStr::from_ptr(value) }.to_str().ok()?.parse().ok()
}

impl Programs {
    /// Whether the stream of process `pid` belongs in the capture.
    fn wanted(&self, pid: Option<u32>) -> bool {
        let ours = pid.is_some_and(|pid| descends_from(pid, self.root));
        ours != self.exclude
    }

    /// Starts monitoring program stream `index`, which plays on `sink`.
    ///
    /// # Safety
    /// The loop is locked.
    unsafe fn watch(&mut self, index: u32, monitor_source: u32) {
        if self.watches.get(&index).is_some_and(|w| unsafe { (loaded().stream_state)(w.0.stream) } <= STREAM_READY) {
            return;
        }
        unsafe {
            self.unwatch(index);
            let api = loaded();
            let spec = SampleSpec { format: SAMPLE_FLOAT32LE, rate: self.rate, channels: 2 };
            let stream = (api.stream_new)(self.context, c"program".as_ptr(), &spec, std::ptr::null_mut());
            if stream.is_null() {
                return;
            }
            let mut watch = Box::new((Watch { stream, next: None, drift: 0.0 }, self as *mut Programs));
            (api.stream_read_callback)(stream, readable, (&raw mut *watch).cast());
            (api.stream_monitor)(stream, index);
            let fragment = self.rate / 100 * 8;
            let attr = BufferAttr { maxlength: u32::MAX, tlength: u32::MAX, prebuf: u32::MAX, minreq: u32::MAX, fragsize: fragment };
            let source = CString::new(monitor_source.to_string()).unwrap();
            let flags = STREAM_ADJUST_LATENCY | STREAM_AUTO_TIMING_UPDATE | STREAM_INTERPOLATE_TIMING | STREAM_DONT_MOVE;
            if (api.stream_connect_record)(stream, source.as_ptr(), &attr, flags) < 0 {
                (api.stream_unref)(stream);
                return;
            }
            self.watches.insert(index, watch);
        }
    }

    /// # Safety
    /// The loop is locked.
    unsafe fn unwatch(&mut self, index: u32) {
        if let Some(watch) = self.watches.remove(&index) {
            unsafe {
                let api = loaded();
                (api.stream_disconnect)(watch.0.stream);
                (api.stream_unref)(watch.0.stream);
            }
        }
    }

    /// Looks stream `index` up and monitors it if it's wanted.
    ///
    /// # Safety
    /// The loop is locked; `self` stays at its address while queries run.
    unsafe fn consider(&mut self, index: u32) {
        unsafe {
            let op = (loaded().sink_input)(self.context, index, found_input, (self as *mut Self).cast());
            if !op.is_null() {
                (loaded().operation_unref)(op);
            }
        }
    }
}

unsafe extern "C" fn found_input(_: Ptr, info: *const u8, eol: c_int, user: Ptr) {
    if eol != 0 || info.is_null() {
        return;
    }
    // SAFETY: The user data is the live `Programs`; this runs on the loop.
    unsafe {
        let programs = &mut *(user as *mut Programs);
        let (index, sink, pid) = input_of(info);
        if !programs.wanted(pid) {
            programs.unwatch(index);
            return;
        }
        // The sink's monitor source, looked up next.
        let ask = Box::into_raw(Box::new((user, index)));
        let op = (loaded().sink_by_index)(programs.context, sink, found_sink, ask.cast());
        if op.is_null() {
            drop(Box::from_raw(ask));
        } else {
            (loaded().operation_unref)(op);
        }
    }
}

unsafe extern "C" fn found_sink(_: Ptr, info: *const u8, eol: c_int, user: Ptr) {
    // SAFETY: The user data is the box `found_input` made, freed at the
    // list's end.
    unsafe {
        let ask = user as *mut (Ptr, u32);
        if eol != 0 {
            drop(Box::from_raw(ask));
            return;
        }
        if info.is_null() {
            return;
        }
        let (programs, index) = *ask;
        (*(programs as *mut Programs)).watch(index, number(info, SINK_MONITOR));
    }
}

unsafe extern "C" fn changed(_: Ptr, event: c_int, index: u32, user: Ptr) {
    if event & EVENT_FACILITY_MASK != EVENT_SINK_INPUT {
        return;
    }
    // SAFETY: The user data is the live `Programs`; this runs on the loop.
    unsafe {
        let programs = &mut *(user as *mut Programs);
        if event & EVENT_TYPE_MASK == EVENT_REMOVE {
            programs.unwatch(index);
        } else {
            programs.consider(index);
        }
    }
}

unsafe extern "C" fn readable(stream: Ptr, _: usize, user: Ptr) {
    // SAFETY: The user data is the watch's box, alive while the stream is.
    unsafe {
        let (watch, programs) = &mut *(user as *mut (Watch, *mut Programs));
        let programs = &**programs;
        let api = loaded();
        loop {
            let (mut data, mut bytes) = (std::ptr::null(), 0usize);
            if (api.stream_peek)(stream, &mut data, &mut bytes) < 0 || bytes == 0 {
                return;
            }
            if !data.is_null() {
                let pcm = std::slice::from_raw_parts(data as *const f32, bytes / 4 / 2 * 2);
                let frames = (pcm.len() / 2) as i64;
                let (mut latency, mut negative) = (0u64, 0);
                let lag = if (api.stream_latency)(stream, &mut latency, &mut negative) == 0 && negative == 0 { latency as i64 * 10 } else { 0 };
                let mut sum = programs.sum.lock().unwrap();
                // The last frame was heard `lag` ago.
                let heard = sum.frame_at(now_hns() - lag) - frames;
                // Carry on from the last read. A jump past 20 ms, as while the
                // server settles its latency, starts over where the stream
                // says it is; slow drift, averaged, is eased back a frame a
                // read once past 5 ms.
                let rate = programs.rate as i64;
                let at = match watch.next {
                    Some(next) if next >= sum.head && (heard - next).abs() <= rate / 50 => {
                        watch.drift = watch.drift * 0.99 + (heard - next) as f32 * 0.01;
                        if watch.drift.abs() > rate as f32 / 200.0 {
                            let step = watch.drift.signum();
                            watch.drift -= step;
                            next + step as i64
                        } else {
                            next
                        }
                    }
                    _ => {
                        watch.drift = 0.0;
                        heard.max(sum.head)
                    }
                };
                sum.add(at, pcm);
                watch.next = Some(at + frames);
            }
            (api.stream_drop)(stream);
        }
    }
}

/// The sound of process `root` and its children, or with `exclude` of every
/// other program, as interleaved stereo at `rate`.
pub(crate) fn programs(root: u32, exclude: bool, rate: u32) -> Result<Opened> {
    let connection = Connection::open()?;
    let sum = Arc::new(Mutex::new(Sum { origin: now_hns(), rate, head: 0, buffer: VecDeque::new() }));
    let mut programs = Box::new(Programs {
        context: connection.context,
        rate,
        root,
        exclude,
        watches: HashMap::new(),
        sum: sum.clone(),
    });
    let user: Ptr = (&raw mut *programs).cast();
    let api = connection.api;
    // SAFETY: A read that takes the sink input's index, as `found_input` does.
    let found = connection.list(|info| unsafe { number(info, INPUT_INDEX) }, |cb, data| unsafe { (api.sink_inputs)(connection.context, cb, data) });
    connection.locked(|| {
        // SAFETY: Locked; `programs` lives as long as the connection.
        unsafe {
            (api.subscribe_callback)(connection.context, changed, user);
            let op = (api.subscribe)(connection.context, SUBSCRIPTION_MASK_SINK_INPUT, None, std::ptr::null_mut());
            if !op.is_null() {
                (api.operation_unref)(op);
            }
            for index in found {
                programs.consider(index);
            }
        }
    });

    let (tx, rx) = mpsc::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let emitter = {
        let stop = stop.clone();
        std::thread::Builder::new()
            .name("telecine program sound".into())
            .spawn(move || emit(&sum, &tx, &stop))
            .map_err(Error::Io)?
    };
    let keep = Capture { connection: Some(connection), programs: Some(programs), stop, emitter: Some(emitter) };
    Ok(Opened { rx, keep: Box::new(keep) })
}

/// Hands the sum on every 10 ms, 250 ms behind, so late reads still land.
fn emit(sum: &Mutex<Sum>, tx: &Sender<AudioChunk>, stop: &AtomicBool) {
    while !stop.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(10));
        let chunk = {
            let mut sum = sum.lock().unwrap();
            let until = sum.frame_at(now_hns()) - sum.rate as i64 / 4;
            sum.take(until)
        };
        if let Some(chunk) = chunk
            && tx.send(chunk).is_err()
        {
            return;
        }
    }
}

/// A running program capture; ends when dropped.
struct Capture {
    connection: Option<Connection>,
    programs: Option<Box<Programs>>,
    stop: Arc<AtomicBool>,
    emitter: Option<std::thread::JoinHandle<()>>,
}

// SAFETY: The streams are touched only with the loop locked.
unsafe impl Send for Capture {}

impl Drop for Capture {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(emitter) = self.emitter.take() {
            let _ = emitter.join();
        }
        if let (Some(connection), Some(programs)) = (&self.connection, &mut self.programs) {
            connection.locked(|| {
                let indexes: Vec<u32> = programs.watches.keys().copied().collect();
                for index in indexes {
                    // SAFETY: Locked.
                    unsafe { programs.unwatch(index) };
                }
            });
        }
        // The context goes before what its callbacks point to.
        self.connection = None;
        self.programs = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_streams_on_one_timeline() {
        let mut sum = Sum { origin: 0, rate: 100, head: 0, buffer: VecDeque::new() };
        sum.add(2, &[1.0, 1.0, 1.0, 1.0]);
        sum.add(3, &[0.5, 0.5, 0.5, 0.5]);
        let chunk = sum.take(5).unwrap();
        assert_eq!(chunk.pcm, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.5, 1.5, 0.5, 0.5]);
        assert_eq!(chunk.at, 0);
        // Late sound for frames already handed on is dropped.
        sum.add(4, &[9.0, 9.0, 2.0, 2.0]);
        let chunk = sum.take(6).unwrap();
        assert_eq!(chunk.pcm, [2.0, 2.0]);
        assert_eq!(chunk.at, 5 * HNS_PER_SEC / 100);
    }

    /// Two programs play different tones; capturing one, then everything
    /// but it, hears only the right one.
    #[test]
    #[ignore = "needs a PulseAudio server and paplay"]
    fn hears_only_the_chosen_program() {
        let rate = 48_000u32;
        let dir = std::env::temp_dir();
        let tone = |hz: f32| {
            let path = dir.join(format!("telecine-tone-{hz}-{}.wav", std::process::id()));
            let frames = rate as usize * 12;
            let mut data = Vec::with_capacity(44 + frames * 4);
            data.extend_from_slice(b"RIFF");
            data.extend_from_slice(&(36 + frames as u32 * 4).to_le_bytes());
            data.extend_from_slice(b"WAVEfmt ");
            data.extend_from_slice(&16u32.to_le_bytes());
            data.extend_from_slice(&[1, 0, 2, 0]);
            data.extend_from_slice(&rate.to_le_bytes());
            data.extend_from_slice(&(rate * 4).to_le_bytes());
            data.extend_from_slice(&[4, 0, 16, 0]);
            data.extend_from_slice(b"data");
            data.extend_from_slice(&(frames as u32 * 4).to_le_bytes());
            for i in 0..frames {
                let s = ((i as f32 / rate as f32 * hz * std::f32::consts::TAU).sin() * 12000.0) as i16;
                data.extend_from_slice(&s.to_le_bytes());
                data.extend_from_slice(&s.to_le_bytes());
            }
            std::fs::write(&path, data).unwrap();
            path
        };
        let (low, high) = (tone(440.0), tone(1000.0));
        let mut a = std::process::Command::new("paplay").arg(&low).spawn().unwrap();
        let mut b = std::process::Command::new("paplay").arg(&high).spawn().unwrap();
        std::thread::sleep(Duration::from_millis(500));
        let power = |pcm: &[f32], hz: f32| {
            let left: Vec<f32> = pcm.iter().step_by(2).copied().collect();
            let k = 2.0 * (std::f32::consts::TAU * hz / rate as f32).cos();
            let (mut s1, mut s2) = (0f32, 0f32);
            for &x in &left {
                let s0 = x + k * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            (s1 * s1 + s2 * s2 - k * s1 * s2) / left.len().max(1) as f32
        };
        let listen = |root: u32, exclude: bool| {
            let opened = programs(root, exclude, rate).unwrap();
            let mut pcm = Vec::new();
            // The test server's null output starts monitors late and then
            // settles their latency: the last second of four counts.
            let until = std::time::Instant::now() + Duration::from_secs(4);
            while std::time::Instant::now() < until {
                if let Ok(chunk) = opened.rx.recv_timeout(Duration::from_millis(100)) {
                    pcm.extend(chunk.pcm);
                }
            }
            drop(opened);
            let pcm = &pcm[pcm.len().saturating_sub(rate as usize * 2)..];
            let (p440, p1000) = (power(pcm, 440.0), power(pcm, 1000.0));
            eprintln!("root {root} exclude {exclude}: {} frames, 440 Hz {p440:.1}, 1000 Hz {p1000:.1}", pcm.len() / 2);
            (p440, p1000)
        };
        let only_a = listen(a.id(), false);
        let but_a = listen(a.id(), true);
        let devices = audio_devices().unwrap();
        eprintln!("{devices:?}");
        let _ = (a.kill(), b.kill(), a.wait(), b.wait());
        let _ = (std::fs::remove_file(&low), std::fs::remove_file(&high));
        assert!(only_a.0 > 100.0 * only_a.1.max(1e-3), "{only_a:?}");
        assert!(but_a.1 > 100.0 * but_a.0.max(1e-3), "{but_a:?}");
        assert!(devices.iter().any(|d| !d.input));
    }

    #[test]
    fn finds_its_own_process_tree() {
        let me = std::process::id();
        assert!(descends_from(me, me));
        assert!(!descends_from(me, u32::MAX - 1));
    }
}
