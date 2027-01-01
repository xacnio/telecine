//! Camera raw pictures on Linux with the system's LibRaw, loaded at run
//! time. Bound from its public header (`libraw/libraw.h`).

use std::ffi::{c_char, c_float, c_int, c_uint, c_void};
use std::path::Path;
use std::sync::OnceLock;

use super::{Picture, MAX_PIXELS};
use crate::error::{Error, Result};

/// The thread-safe build first; each major version has its own name.
const NAMES: &[&str] = &[
    "libraw_r.so.24",
    "libraw_r.so.23",
    "libraw_r.so.20",
    "libraw_r.so.19",
    "libraw.so.24",
    "libraw.so.23",
    "libraw.so.20",
    "libraw.so.19",
];

/// `LIBRAW_IMAGE_BITMAP`.
const BITMAP: c_int = 2;

type Data = c_void;

/// The head of `libraw_processed_image_t`; the samples follow.
#[repr(C)]
struct Processed {
    kind: c_int,
    height: u16,
    width: u16,
    colors: u16,
    bits: u16,
    data_size: c_uint,
    data: [u8; 1],
}

struct Functions {
    init: unsafe extern "C" fn(c_uint) -> *mut Data,
    open_buffer: unsafe extern "C" fn(*mut Data, *mut c_void, usize) -> c_int,
    unpack: unsafe extern "C" fn(*mut Data) -> c_int,
    process: unsafe extern "C" fn(*mut Data) -> c_int,
    make_mem_image: unsafe extern "C" fn(*mut Data, *mut c_int) -> *mut Processed,
    clear_mem: unsafe extern "C" fn(*mut Processed),
    close: unsafe extern "C" fn(*mut Data),
    strerror: unsafe extern "C" fn(c_int) -> *const c_char,
    set_output_color: unsafe extern "C" fn(*mut Data, c_int),
    set_output_bps: unsafe extern "C" fn(*mut Data, c_int),
    set_gamma: unsafe extern "C" fn(*mut Data, c_int, c_float),
    set_user_mul: unsafe extern "C" fn(*mut Data, c_int, c_float),
    get_cam_mul: unsafe extern "C" fn(*mut Data, c_int) -> c_float,
}

fn functions(library: &libloading::Library) -> Option<Functions> {
    macro_rules! get {
        ($name:literal) => {
            // SAFETY: The signatures match `libraw.h`.
            *unsafe { library.get(concat!($name, "\0").as_bytes()) }.ok()?
        };
    }
    Some(Functions {
        init: get!("libraw_init"),
        open_buffer: get!("libraw_open_buffer"),
        unpack: get!("libraw_unpack"),
        process: get!("libraw_dcraw_process"),
        make_mem_image: get!("libraw_dcraw_make_mem_image"),
        clear_mem: get!("libraw_dcraw_clear_mem"),
        close: get!("libraw_close"),
        strerror: get!("libraw_strerror"),
        set_output_color: get!("libraw_set_output_color"),
        set_output_bps: get!("libraw_set_output_bps"),
        set_gamma: get!("libraw_set_gamma"),
        set_user_mul: get!("libraw_set_user_mul"),
        get_cam_mul: get!("libraw_get_cam_mul"),
    })
}

/// LibRaw, loaded once and kept: the worker threads it starts outlive each
/// picture.
fn library() -> Option<&'static Functions> {
    static LOADED: OnceLock<Option<(libloading::Library, Functions)>> = OnceLock::new();
    let loaded = LOADED.get_or_init(|| {
        // SAFETY: Loading a system library runs only its own initialisers.
        let library = NAMES.iter().find_map(|name| unsafe { libloading::Library::new(name) }.ok())?;
        let functions = functions(&library)?;
        Some((library, functions))
    });
    loaded.as_ref().map(|(_, functions)| functions)
}

/// A camera raw file, developed to sRGB with the camera's white balance and
/// turned the way the camera was held.
pub(super) fn open(path: &Path) -> Result<Picture> {
    let f = library().ok_or(Error::Unsupported("camera raw pictures need LibRaw (package libraw23 or libraw20)".into()))?;
    let mut file = std::fs::read(path)?;
    // SAFETY: One LibRaw context, used here alone and closed once; the
    // buffer outlives it, and the image is read within its size and freed.
    unsafe {
        let data = (f.init)(0);
        if data.is_null() {
            return Err(Error::Unsupported("LibRaw didn't start".into()));
        }
        let result = develop(f, data, &mut file);
        (f.close)(data);
        result
    }
}

/// # Safety
///
/// `data` is a live LibRaw context that `file` outlives.
unsafe fn develop(f: &Functions, data: *mut Data, file: &mut [u8]) -> Result<Picture> {
    let check = |code: c_int| match code {
        0 => Ok(()),
        // SAFETY: The library returns a static string for any code.
        code => Err(Error::Unsupported(format!("LibRaw: {}", unsafe { std::ffi::CStr::from_ptr((f.strerror)(code)) }.to_string_lossy()))),
    };
    // SAFETY: Upheld by the caller.
    unsafe {
        check((f.open_buffer)(data, file.as_mut_ptr().cast(), file.len()))?;
        // sRGB primaries and curve, 8 bits.
        (f.set_output_color)(data, 1);
        (f.set_output_bps)(data, 8);
        (f.set_gamma)(data, 0, 1. / 2.4);
        (f.set_gamma)(data, 1, 12.92);
        // The camera's own white balance, where it gives one.
        if (f.get_cam_mul)(data, 0) > 0. {
            for i in 0..4 {
                (f.set_user_mul)(data, i, (f.get_cam_mul)(data, i));
            }
        }
        check((f.unpack)(data))?;
        check((f.process)(data))?;
        let mut code = 0;
        let image = (f.make_mem_image)(data, &mut code);
        if image.is_null() {
            check(code)?;
            return Err(Error::Unsupported("LibRaw gave no picture".into()));
        }
        let picture = to_bgra(&*image, image.cast::<u8>().add(std::mem::offset_of!(Processed, data)));
        (f.clear_mem)(image);
        picture
    }
}

/// # Safety
///
/// `samples` holds `image.data_size` bytes.
unsafe fn to_bgra(image: &Processed, samples: *const u8) -> Result<Picture> {
    let (w, h, colors) = (image.width as usize, image.height as usize, image.colors as usize);
    if image.kind != BITMAP || image.bits != 8 || !matches!(colors, 1 | 3) || w == 0 || h == 0 {
        return Err(Error::Unsupported("LibRaw gave a picture of a kind not read here".into()));
    }
    if (w * h) as u64 > MAX_PIXELS || (image.data_size as usize) < w * h * colors {
        return Err(Error::Unsupported(format!("a {w}x{h} picture")));
    }
    // SAFETY: Upheld by the caller.
    let samples = unsafe { std::slice::from_raw_parts(samples, w * h * colors) };
    let mut pixels = Vec::with_capacity(w * h * 4);
    for px in samples.chunks_exact(colors) {
        let (r, g, b) = if colors == 3 { (px[0], px[1], px[2]) } else { (px[0], px[0], px[0]) };
        pixels.extend_from_slice(&[b, g, r, 255]);
    }
    Ok(Picture { width: w as u32, height: h as u32, pixels })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small DNG, red on its left half and blue on its right, held a
    /// quarter turn clockwise: red shows on top.
    #[test]
    fn develops_a_dng() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/image/testdata/raw.dng");
        let picture = match open(&path) {
            Err(Error::Unsupported(why)) if why.contains("need LibRaw") => return eprintln!("skipped: {why}"),
            other => other.unwrap(),
        };
        assert_eq!((picture.width, picture.height), (48, 64));
        let at = |x: u32, y: u32| &picture.pixels[((y * picture.width + x) * 4) as usize..][..3];
        let (top, bottom) = (at(24, 12), at(24, 52));
        eprintln!("top {top:?}, bottom {bottom:?} (BGR)");
        assert!(top[2] > 200 && top[0] < 120 && top[1] < 120, "{top:?}");
        assert!(bottom[0] > 200 && bottom[2] < 120 && bottom[1] < 120, "{bottom:?}");
    }
}
