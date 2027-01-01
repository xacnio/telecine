//! AV1 on the CPU with the system's libdav1d, loaded at run time. Bound
//! from its public headers (`dav1d/dav1d.h`, `dav1d/data.h`,
//! `dav1d/picture.h`, `dav1d/headers.h`).

use std::collections::VecDeque;
use std::ffi::{c_int, c_void};

use super::cpu::{open, symbols, threads, Planar, Plane};
use super::{Backend, DecodedFrame};
use crate::bitstream::Signal;
use crate::error::{Error, Result};

#[cfg(target_os = "linux")]
const SEVEN: &[&str] = &["libdav1d.so.7"];
#[cfg(target_os = "linux")]
const SIX: &[&str] = &["libdav1d.so.6"];
#[cfg(target_os = "linux")]
const MISSING: &str = "AV1 needs VA-API or libdav1d (package libdav1d7 or libdav1d6)";
#[cfg(target_os = "macos")]
const SEVEN: &[&str] = &["libdav1d.7.dylib"];
#[cfg(target_os = "macos")]
const SIX: &[&str] = &["libdav1d.6.dylib"];
#[cfg(target_os = "macos")]
const MISSING: &str = "AV1 needs VideoToolbox or libdav1d installed";
/// Windows builds carry no version in their names: the library says it.
#[cfg(windows)]
const NAMES: &[&str] = &["dav1d.dll", "libdav1d.dll", "libdav1d-7.dll", "libdav1d-6.dll"];
#[cfg(windows)]
const MISSING: &str = "AV1 needs dav1d.dll";

/// `DAV1D_ERR(EAGAIN)`: errno values differ between systems.
#[cfg(any(target_os = "linux", windows))]
const AGAIN: c_int = -11;
#[cfg(target_os = "macos")]
const AGAIN: c_int = -35;
const LAYOUT_I400: c_int = 0;
const LAYOUT_I420: c_int = 1;

/// `Dav1dDataProps`.
#[repr(C)]
struct DataProps {
    timestamp: i64,
    duration: i64,
    offset: i64,
    size: usize,
    user_data: [*const c_void; 2],
}

/// `Dav1dData`.
#[repr(C)]
struct Data {
    data: *const u8,
    sz: usize,
    reference: *mut c_void,
    m: DataProps,
}

/// The start of `Dav1dPicture`, the part read here; the library owns the rest.
#[repr(C)]
struct Picture {
    seq_hdr: *const SequenceHeader,
    frame_hdr: *const c_void,
    data: [*const u8; 3],
    stride: [isize; 2],
    w: c_int,
    h: c_int,
    layout: c_int,
    bpc: c_int,
    m: DataProps,
}

/// The start of `Dav1dSequenceHeader`. `color_range` follows: an `int`
/// at byte 36 up to libdav1d.so.6, a `uint8_t` at 33 from .so.7.
#[repr(C)]
struct SequenceHeader {
    profile: c_int,
    max_width: c_int,
    max_height: c_int,
    layout: c_int,
    pri: c_int,
    trc: c_int,
    mtrx: c_int,
    chr: c_int,
}

const _: () = assert!(size_of::<Data>() == 72 && std::mem::offset_of!(Picture, m) == 72);

/// Room for `Dav1dPicture` and `Dav1dSettings`, which grow between versions.
type Room = [u64; 128];

struct Functions {
    default_settings: unsafe extern "C" fn(*mut Room),
    open: unsafe extern "C" fn(*mut *mut c_void, *const Room) -> c_int,
    send_data: unsafe extern "C" fn(*mut c_void, *mut Data) -> c_int,
    get_picture: unsafe extern "C" fn(*mut c_void, *mut Room) -> c_int,
    close: unsafe extern "C" fn(*mut *mut c_void),
    flush: unsafe extern "C" fn(*mut c_void),
    data_create: unsafe extern "C" fn(*mut Data, usize) -> *mut u8,
    data_unref: unsafe extern "C" fn(*mut Data),
    picture_unref: unsafe extern "C" fn(*mut Room),
}

fn functions(library: &libloading::Library) -> Option<Functions> {
    // SAFETY: The signatures match the dav1d headers.
    unsafe {
        Some(symbols!(library, Functions {
            default_settings: "dav1d_default_settings",
            open: "dav1d_open",
            send_data: "dav1d_send_data",
            get_picture: "dav1d_get_picture",
            close: "dav1d_close",
            flush: "dav1d_flush",
            data_create: "dav1d_data_create",
            data_unref: "dav1d_data_unref",
            picture_unref: "dav1d_picture_unref",
        }))
    }
}

pub(super) struct Dav1d {
    functions: Functions,
    _library: libloading::Library,
    /// libdav1d.so.7 or later, whose sequence header has narrower fields.
    seven: bool,
    context: *mut c_void,
    /// The `av1C` record's OBUs, sent before the next packet.
    prefix: Vec<u8>,
    /// After the start or a reset, until a picture comes: errors from
    /// frames that need missing references are passed over.
    waiting: bool,
    ready: VecDeque<DecodedFrame>,
    picture: Box<Room>,
}

// SAFETY: The context is only used through `&mut self`.
unsafe impl Send for Dav1d {}

impl Dav1d {
    pub fn new() -> Result<Self> {
        let missing = || Error::Unsupported(MISSING.into());
        #[cfg(not(windows))]
        let (library, seven) = match open(SEVEN) {
            Some(library) => (library, true),
            None => (open(SIX).ok_or_else(missing)?, false),
        };
        #[cfg(windows)]
        let (library, seven) = {
            let library = open(NAMES).ok_or_else(missing)?;
            // `dav1d_version_api` came with API version 7.
            // SAFETY: The signature matches `dav1d.h`.
            let version = unsafe { library.get::<unsafe extern "C" fn() -> u32>(b"dav1d_version_api\0") };
            let api = version.map_or(0, |version| unsafe { version() });
            (library, api >> 16 >= 7)
        };
        let functions = functions(&library).ok_or_else(missing)?;
        let mut settings: Box<Room> = Box::new([0; 128]);
        let mut context = std::ptr::null_mut();
        // SAFETY: The settings have more room than the library writes;
        // `n_threads` is their first field.
        unsafe {
            (functions.default_settings)(&mut *settings);
            settings.as_mut_ptr().cast::<c_int>().write(threads() as c_int);
            if (functions.open)(&mut context, &*settings) < 0 || context.is_null() {
                return Err(Error::Unsupported("libdav1d didn't start".into()));
            }
        }
        Ok(Self {
            functions,
            _library: library,
            seven,
            context,
            prefix: Vec::new(),
            waiting: true,
            ready: VecDeque::new(),
            picture: Box::new([0; 128]),
        })
    }

    /// Keeps the pictures that are ready; with `all`, also those still decoding.
    fn collect(&mut self, all: bool) -> Result<()> {
        // A first call after new data only takes what is done; the next waits for the rest.
        for _ in 0..1 + all as usize {
            loop {
                *self.picture = [0; 128];
                // SAFETY: The picture has more room than the library writes.
                let code = unsafe { (self.functions.get_picture)(self.context, &mut *self.picture) };
                if code == AGAIN {
                    break;
                }
                if code < 0 {
                    if self.waiting {
                        break;
                    }
                    return Err(Error::Unsupported(format!("libdav1d couldn't decode ({code})")));
                }
                self.waiting = false;
                // SAFETY: A picture the library filled, released after its planes are copied.
                let result = unsafe { self.take() };
                // SAFETY: As above.
                unsafe { (self.functions.picture_unref)(&mut *self.picture) };
                self.ready.push_back(result?);
            }
        }
        Ok(())
    }

    /// The picture last given, packed.
    ///
    /// # Safety
    ///
    /// The library filled `self.picture`.
    unsafe fn take(&self) -> Result<DecodedFrame> {
        // SAFETY: The caller vouches for the picture; its header lives as long.
        unsafe {
            let picture = &*self.picture.as_ptr().cast::<Picture>();
            if !matches!(picture.layout, LAYOUT_I400 | LAYOUT_I420) {
                return Err(Error::Unsupported("AV1 other than 4:2:0 doesn't decode here".into()));
            }
            let signal = match picture.seq_hdr.as_ref() {
                Some(h) => Signal {
                    sample_aspect: (1, 1),
                    full_range: if self.seven {
                        picture.seq_hdr.cast::<u8>().add(33).read() != 0
                    } else {
                        picture.seq_hdr.cast::<u8>().add(36).cast::<c_int>().read() != 0
                    },
                    primaries: h.pri as u8,
                    transfer: h.trc as u8,
                    matrix: h.mtrx as u8,
                },
                None => Signal::default(),
            };
            let chroma = Plane { data: picture.data[1], stride: picture.stride[1] };
            let planar = Planar {
                luma: Plane { data: picture.data[0], stride: picture.stride[0] },
                chroma: (picture.layout == LAYOUT_I420).then_some((chroma, Plane { data: picture.data[2], stride: picture.stride[1] })),
                width: picture.w.max(0) as u32,
                height: picture.h.max(0) as u32,
                depth: picture.bpc as u8,
            };
            Ok(planar.pack(picture.m.timestamp, signal))
        }
    }
}

impl Backend for Dav1d {
    fn configure(&mut self, record: &[u8]) -> Result<()> {
        self.prefix = record.get(4..).unwrap_or_default().to_vec();
        Ok(())
    }

    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        let size = self.prefix.len() + data.len();
        if size == 0 {
            return Ok(());
        }
        // SAFETY: `Data` is plain data, zero being its empty state.
        let mut input: Data = unsafe { std::mem::zeroed() };
        // SAFETY: The library allocates `size` bytes, filled here before sending.
        unsafe {
            let buffer = (self.functions.data_create)(&mut input, size);
            if buffer.is_null() {
                return Err(Error::Unsupported("libdav1d has no memory".into()));
            }
            let buffer = std::slice::from_raw_parts_mut(buffer, size);
            buffer[..self.prefix.len()].copy_from_slice(&self.prefix);
            buffer[self.prefix.len()..].copy_from_slice(data);
        }
        self.prefix.clear();
        input.m.timestamp = time;
        loop {
            // SAFETY: The data is the library's own; it takes what it decodes.
            let code = unsafe { (self.functions.send_data)(self.context, &mut input) };
            if code < 0 && code != AGAIN {
                // SAFETY: Drops what wasn't taken.
                unsafe { (self.functions.data_unref)(&mut input) };
                if self.waiting {
                    return Ok(());
                }
                return Err(Error::Unsupported(format!("libdav1d couldn't decode ({code})")));
            }
            let result = self.collect(false);
            if result.is_err() || input.sz == 0 {
                // SAFETY: As above.
                unsafe { (self.functions.data_unref)(&mut input) };
                return result;
            }
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.collect(true)
    }

    fn reset(&mut self) {
        // SAFETY: A live context.
        unsafe { (self.functions.flush)(self.context) };
        self.waiting = true;
        self.ready.clear();
    }

    fn receive(&mut self) -> Option<DecodedFrame> {
        self.ready.pop_front()
    }
}

impl Drop for Dav1d {
    fn drop(&mut self) {
        // SAFETY: The context is ours and closed once.
        unsafe { (self.functions.close)(&mut self.context) };
    }
}
