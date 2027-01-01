//! VP9 on the CPU with the system's libvpx, loaded at run time. Bound from
//! its public headers (`vpx/vpx_decoder.h`, `vpx/vpx_image.h`,
//! `vpx/vp8dx.h`).

use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_long, c_uint, c_void, CStr};

use super::cpu::{open, symbols, threads, Planar, Plane};
use super::{Backend, DecodedFrame};
use crate::bitstream::Signal;
use crate::error::{Error, Result};

#[cfg(target_os = "linux")]
const NAMES: &[&str] = &["libvpx.so.9", "libvpx.so.8", "libvpx.so.7"];
// The decoder's ABI version is checked on opening, so any libvpx can be tried.
#[cfg(target_os = "macos")]
const NAMES: &[&str] = &["libvpx.9.dylib", "libvpx.8.dylib", "libvpx.7.dylib", "libvpx.dylib"];
#[cfg(target_os = "linux")]
const MISSING: &str = "VP9 needs VA-API or libvpx (package libvpx9, libvpx8 or libvpx7)";
#[cfg(target_os = "macos")]
const MISSING: &str = "VP9 needs VideoToolbox or libvpx installed";
#[cfg(windows)]
const NAMES: &[&str] = &["vpx.dll", "libvpx.dll", "libvpx-1.dll", "libvpx-9.dll", "libvpx-8.dll", "libvpx-7.dll"];
#[cfg(windows)]
const MISSING: &str = "VP9 needs vpx.dll";

/// `VPX_DECODER_ABI_VERSION`.
const DECODER_ABI_VERSION: c_int = 12;
const ABI_MISMATCH: c_int = 3;
const VP9D_SET_ROW_MT: c_int = 268;
const IMG_FMT_PLANAR: c_int = 0x100;
const IMG_FMT_HIGHBITDEPTH: c_int = 0x800;
const IMG_FMT_I420: c_int = IMG_FMT_PLANAR | 2;

/// `vpx_codec_dec_cfg_t`.
#[repr(C)]
struct DecoderConfig {
    threads: c_uint,
    w: c_uint,
    h: c_uint,
}

/// `vpx_image_t`.
#[repr(C)]
struct Image {
    fmt: c_int,
    cs: c_int,
    range: c_int,
    w: c_uint,
    h: c_uint,
    bit_depth: c_uint,
    d_w: c_uint,
    d_h: c_uint,
    r_w: c_uint,
    r_h: c_uint,
    x_chroma_shift: c_uint,
    y_chroma_shift: c_uint,
    planes: [*const u8; 4],
    stride: [c_int; 4],
    bps: c_int,
    user_priv: *mut c_void,
    img_data: *mut u8,
    img_data_owner: c_int,
    self_allocd: c_int,
    fb_priv: *mut c_void,
}

const _: () = assert!(size_of::<Image>() == 136);

/// Room for `vpx_codec_ctx_t`, which the library fills.
type Context = [u64; 16];

struct Functions {
    vp9_dx: unsafe extern "C" fn() -> *const c_void,
    dec_init_ver: unsafe extern "C" fn(*mut Context, *const c_void, *const DecoderConfig, c_long, c_int) -> c_int,
    decode: unsafe extern "C" fn(*mut Context, *const u8, c_uint, *mut c_void, c_long) -> c_int,
    get_frame: unsafe extern "C" fn(*mut Context, *mut *const c_void) -> *const Image,
    control: unsafe extern "C" fn(*mut Context, c_int, ...) -> c_int,
    destroy: unsafe extern "C" fn(*mut Context) -> c_int,
    error: unsafe extern "C" fn(*mut Context) -> *const c_char,
}

fn functions(library: &libloading::Library) -> Option<Functions> {
    // SAFETY: The signatures match the libvpx headers.
    unsafe {
        Some(symbols!(library, Functions {
            vp9_dx: "vpx_codec_vp9_dx",
            dec_init_ver: "vpx_codec_dec_init_ver",
            decode: "vpx_codec_decode",
            get_frame: "vpx_codec_get_frame",
            control: "vpx_codec_control_",
            destroy: "vpx_codec_destroy",
            error: "vpx_codec_error",
        }))
    }
}

/// H.273 matrix numbers for VP9 colour spaces.
pub(super) fn matrix(color_space: c_int) -> u8 {
    match color_space {
        1 | 3 => 6,
        2 => 1,
        4 => 7,
        5 => 9,
        7 => 0,
        _ => 2,
    }
}

pub(super) struct Vpx {
    functions: Functions,
    _library: libloading::Library,
    context: Box<Context>,
    open: bool,
    /// Waiting for a keyframe, after the start or a reset.
    waiting: bool,
    ready: VecDeque<DecodedFrame>,
}

// SAFETY: The context is only used through `&mut self`.
unsafe impl Send for Vpx {}

impl Vpx {
    pub fn new() -> Result<Self> {
        let missing = || Error::Unsupported(MISSING.into());
        let library = open(NAMES).ok_or_else(missing)?;
        let functions = functions(&library).ok_or_else(missing)?;
        let mut this =
            Self { functions, _library: library, context: Box::new([0; 16]), open: false, waiting: true, ready: VecDeque::new() };
        this.start()?;
        Ok(this)
    }

    fn start(&mut self) -> Result<()> {
        let config = DecoderConfig { threads: threads() as c_uint, w: 0, h: 0 };
        // SAFETY: The context has room for `vpx_codec_ctx_t`; the interface is the library's.
        unsafe {
            *self.context = [0; 16];
            let code = (self.functions.dec_init_ver)(&mut *self.context, (self.functions.vp9_dx)(), &config, 0, DECODER_ABI_VERSION);
            if code == ABI_MISMATCH {
                return Err(Error::Unsupported("this libvpx's decoder interface is a version telecine doesn't know".into()));
            }
            if code != 0 {
                return Err(self.error("libvpx didn't start"));
            }
            self.open = true;
            // Rows of tiles decode on several threads; older versions decline.
            let _ = (self.functions.control)(&mut *self.context, VP9D_SET_ROW_MT, 1 as c_int);
        }
        Ok(())
    }

    fn stop(&mut self) {
        if std::mem::take(&mut self.open) {
            // SAFETY: An open context, closed once.
            unsafe { (self.functions.destroy)(&mut *self.context) };
        }
    }

    fn error(&mut self, what: &str) -> Error {
        // SAFETY: The library returns a static string.
        let text = unsafe { CStr::from_ptr((self.functions.error)(&mut *self.context)) };
        Error::Unsupported(format!("{what}: {}", text.to_string_lossy()))
    }

    /// Keeps the pictures the last call gave, with `time`.
    fn collect(&mut self, time: i64) -> Result<()> {
        let mut iter = std::ptr::null();
        loop {
            // SAFETY: Images stay valid until the next decode; their planes
            // are copied before then.
            unsafe {
                let image = (self.functions.get_frame)(&mut *self.context, &mut iter);
                let Some(image) = image.as_ref() else {
                    return Ok(());
                };
                if image.fmt & !IMG_FMT_HIGHBITDEPTH != IMG_FMT_I420 {
                    return Err(Error::Unsupported("VP9 other than 4:2:0 doesn't decode here".into()));
                }
                let plane = |i: usize| Plane { data: image.planes[i], stride: image.stride[i] as isize };
                let picture = Planar {
                    luma: plane(0),
                    chroma: Some((plane(1), plane(2))),
                    width: image.d_w,
                    height: image.d_h,
                    depth: if image.fmt & IMG_FMT_HIGHBITDEPTH != 0 { image.bit_depth.max(9) as u8 } else { 8 },
                };
                let signal = Signal { full_range: image.range == 1, matrix: matrix(image.cs), ..Signal::default() };
                self.ready.push_back(picture.pack(time, signal));
            }
        }
    }
}

impl Backend for Vpx {
    fn configure(&mut self, _record: &[u8]) -> Result<()> {
        Ok(())
    }

    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        if self.waiting {
            if crate::vp9::keyframe_size(data).is_none() {
                return Ok(());
            }
            self.waiting = false;
        }
        if !self.open {
            self.start()?;
        }
        // SAFETY: The data outlives the call.
        let code = unsafe { (self.functions.decode)(&mut *self.context, data.as_ptr(), data.len() as c_uint, std::ptr::null_mut(), 0) };
        if code != 0 {
            return Err(self.error("libvpx couldn't decode"));
        }
        self.collect(time)
    }

    fn flush(&mut self) -> Result<()> {
        Ok(())
    }

    fn reset(&mut self) {
        // The library has no reset: a new decoder starts at the next keyframe.
        self.stop();
        self.waiting = true;
        self.ready.clear();
    }

    fn receive(&mut self) -> Option<DecodedFrame> {
        self.ready.pop_front()
    }
}

impl Drop for Vpx {
    fn drop(&mut self) {
        self.stop();
    }
}
