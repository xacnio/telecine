//! HEVC on the CPU with the system's libde265, loaded at run time. Bound
//! from its public header (`libde265/de265.h`).

use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void};

use super::cpu::{open, symbols, threads, Planar, Plane};
use super::nal::NalDecoder;
use super::DecodedFrame;
use crate::bitstream::Signal;
use crate::error::{Error, Result};

#[cfg(target_os = "linux")]
const NAMES: &[&str] = &["libde265.so.0"];
#[cfg(target_os = "macos")]
const NAMES: &[&str] = &["libde265.0.dylib", "libde265.dylib"];
#[cfg(target_os = "linux")]
const MISSING: &str = "HEVC needs VA-API or libde265 (package libde265-0)";
#[cfg(target_os = "macos")]
const MISSING: &str = "HEVC needs VideoToolbox or libde265 installed";
#[cfg(windows)]
const NAMES: &[&str] = &["libde265.dll", "libde265-0.dll", "de265.dll"];
#[cfg(windows)]
const MISSING: &str = "HEVC needs libde265.dll";

const OK: c_int = 0;
const IMAGE_BUFFER_FULL: c_int = 9;
const WAITING_FOR_INPUT_DATA: c_int = 13;
const PARAM_BOOL_SEI_CHECK_HASH: c_int = 0;
const CHROMA_MONO: c_int = 0;
const CHROMA_420: c_int = 1;

type Context = c_void;
type Image = c_void;

struct Functions {
    new_decoder: unsafe extern "C" fn() -> *mut Context,
    start_worker_threads: unsafe extern "C" fn(*mut Context, c_int) -> c_int,
    free_decoder: unsafe extern "C" fn(*mut Context) -> c_int,
    push_nal: unsafe extern "C" fn(*mut Context, *const c_void, c_int, i64, *mut c_void) -> c_int,
    push_end_of_frame: unsafe extern "C" fn(*mut Context),
    flush_data: unsafe extern "C" fn(*mut Context) -> c_int,
    decode: unsafe extern "C" fn(*mut Context, *mut c_int) -> c_int,
    reset: unsafe extern "C" fn(*mut Context),
    peek_next_picture: unsafe extern "C" fn(*mut Context) -> *const Image,
    release_next_picture: unsafe extern "C" fn(*mut Context),
    get_image_width: unsafe extern "C" fn(*const Image, c_int) -> c_int,
    get_image_height: unsafe extern "C" fn(*const Image, c_int) -> c_int,
    get_chroma_format: unsafe extern "C" fn(*const Image) -> c_int,
    get_bits_per_pixel: unsafe extern "C" fn(*const Image, c_int) -> c_int,
    get_image_plane: unsafe extern "C" fn(*const Image, c_int, *mut c_int) -> *const u8,
    get_image_pts: unsafe extern "C" fn(*const Image) -> i64,
    set_parameter_bool: unsafe extern "C" fn(*mut Context, c_int, c_int),
    get_error_text: unsafe extern "C" fn(c_int) -> *const c_char,
}

fn functions(library: &libloading::Library) -> Option<Functions> {
    // SAFETY: The signatures match `de265.h`.
    unsafe {
        Some(symbols!(library, Functions {
            new_decoder: "de265_new_decoder",
            start_worker_threads: "de265_start_worker_threads",
            free_decoder: "de265_free_decoder",
            push_nal: "de265_push_NAL",
            push_end_of_frame: "de265_push_end_of_frame",
            flush_data: "de265_flush_data",
            decode: "de265_decode",
            reset: "de265_reset",
            peek_next_picture: "de265_peek_next_picture",
            release_next_picture: "de265_release_next_picture",
            get_image_width: "de265_get_image_width",
            get_image_height: "de265_get_image_height",
            get_chroma_format: "de265_get_chroma_format",
            get_bits_per_pixel: "de265_get_bits_per_pixel",
            get_image_plane: "de265_get_image_plane",
            get_image_pts: "de265_get_image_PTS",
            set_parameter_bool: "de265_set_parameter_bool",
            get_error_text: "de265_get_error_text",
        }))
    }
}

pub(super) struct De265 {
    functions: Functions,
    _library: libloading::Library,
    context: *mut Context,
    ready: VecDeque<DecodedFrame>,
}

// SAFETY: The context is only used through `&mut self`.
unsafe impl Send for De265 {}

impl De265 {
    pub fn new() -> Result<Self> {
        let missing = || Error::Unsupported(MISSING.into());
        let library = open(NAMES).ok_or_else(missing)?;
        let functions = functions(&library).ok_or_else(missing)?;
        // SAFETY: A new context, set up before any data.
        let context = unsafe {
            let context = (functions.new_decoder)();
            if context.is_null() {
                return Err(Error::Unsupported("libde265 made no decoder".into()));
            }
            (functions.set_parameter_bool)(context, PARAM_BOOL_SEI_CHECK_HASH, 0);
            // Without threads it still decodes, only slower.
            let _ = (functions.start_worker_threads)(context, threads() as c_int);
            context
        };
        Ok(Self { functions, _library: library, context, ready: VecDeque::new() })
    }

    fn error(&self, code: c_int) -> Error {
        // SAFETY: The library returns a static string for any code.
        let text = unsafe { std::ffi::CStr::from_ptr((self.functions.get_error_text)(code)) };
        Error::Unsupported(format!("libde265: {}", text.to_string_lossy()))
    }

    /// Decodes what was pushed and keeps the pictures that come out.
    fn run(&mut self) -> Result<()> {
        loop {
            let mut more = 0;
            // SAFETY: A live context.
            let code = unsafe { (self.functions.decode)(self.context, &mut more) };
            self.collect()?;
            match code {
                OK if more != 0 => {}
                OK | WAITING_FOR_INPUT_DATA => return Ok(()),
                IMAGE_BUFFER_FULL => {}
                code => return Err(self.error(code)),
            }
        }
    }

    fn collect(&mut self) -> Result<()> {
        let f = &self.functions;
        loop {
            // SAFETY: The image stays the library's until it is released,
            // after its planes are copied.
            unsafe {
                let image = (f.peek_next_picture)(self.context);
                if image.is_null() {
                    return Ok(());
                }
                let format = (f.get_chroma_format)(image);
                let depth = (f.get_bits_per_pixel)(image, 0);
                if !matches!(format, CHROMA_MONO | CHROMA_420) || !(8..=16).contains(&depth) {
                    (f.release_next_picture)(self.context);
                    return Err(Error::Unsupported("HEVC other than 4:2:0 doesn't decode here".into()));
                }
                let plane = |channel| {
                    let mut stride = 0;
                    let data = (f.get_image_plane)(image, channel, &mut stride);
                    Plane { data, stride: stride as isize }
                };
                let picture = Planar {
                    luma: plane(0),
                    chroma: (format == CHROMA_420).then(|| (plane(1), plane(2))),
                    width: (f.get_image_width)(image, 0).max(0) as u32,
                    height: (f.get_image_height)(image, 0).max(0) as u32,
                    depth: depth as u8,
                };
                let frame = picture.pack((f.get_image_pts)(image), Signal::default());
                (f.release_next_picture)(self.context);
                self.ready.push_back(frame);
            }
        }
    }
}

impl NalDecoder for De265 {
    const DECODING_ORDER: bool = true;

    fn decode(&mut self, nals: &[&[u8]], time: i64) -> Result<()> {
        for nal in nals {
            // SAFETY: The library copies the unit.
            let code = unsafe { (self.functions.push_nal)(self.context, nal.as_ptr().cast(), nal.len() as c_int, time, std::ptr::null_mut()) };
            if code != OK {
                return Err(self.error(code));
            }
        }
        // SAFETY: A live context.
        unsafe { (self.functions.push_end_of_frame)(self.context) };
        self.run()
    }

    fn flush(&mut self) -> Result<()> {
        // SAFETY: A live context.
        unsafe { (self.functions.flush_data)(self.context) };
        self.run()
    }

    fn reset(&mut self) {
        // SAFETY: A live context.
        unsafe { (self.functions.reset)(self.context) };
        self.ready.clear();
    }

    fn receive(&mut self) -> Option<DecodedFrame> {
        self.ready.pop_front()
    }
}

impl Drop for De265 {
    fn drop(&mut self) {
        // SAFETY: The context is ours and goes once.
        unsafe { (self.functions.free_decoder)(self.context) };
    }
}
