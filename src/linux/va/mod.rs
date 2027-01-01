//! VA-API, with libva loaded at run time: the H.264, HEVC and AV1 encoders
//! and the video decoder.

pub(crate) mod decode;
pub(crate) mod encode;
mod encode_av1;
mod encode_hevc;
mod params;

use std::ffi::CStr;
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::sync::Arc;

use super::va_ffi::*;
use crate::error::{Error, Result};

/// The libva functions used, from libva.so.2 and libva-drm.so.2.
pub(super) struct Api {
    pub initialize: VaInitialize,
    pub terminate: VaTerminate,
    pub set_info_callback: VaSetInfoCallback,
    pub error_str: VaErrorStr,
    pub vendor: VaQueryVendorString,
    pub max_entrypoints: VaMaxNumEntrypoints,
    pub entrypoints: VaQueryConfigEntrypoints,
    pub get_attributes: VaGetConfigAttributes,
    pub create_config: VaCreateConfig,
    pub destroy_config: VaDestroyConfig,
    pub create_surfaces: VaCreateSurfaces,
    pub destroy_surfaces: VaDestroySurfaces,
    pub create_context: VaCreateContext,
    pub destroy_context: VaDestroyContext,
    pub create_buffer: VaCreateBuffer,
    pub destroy_buffer: VaDestroyBuffer,
    pub map: VaMapBuffer,
    pub unmap: VaUnmapBuffer,
    pub begin: VaBeginPicture,
    pub render: VaRenderPicture,
    pub end: VaEndPicture,
    pub sync: VaSyncSurface,
    pub derive_image: VaDeriveImage,
    pub create_image: VaCreateImage,
    pub put_image: VaPutImage,
    pub get_image: VaGetImage,
    pub destroy_image: VaDestroyImage,
    pub display_drm: VaGetDisplayDrm,
}

/// libva and libva-drm, loaded once and kept while a display uses them.
pub(super) type Libraries = Arc<(libloading::Library, libloading::Library)>;

/// Loads the system's libva.
pub(super) fn libraries() -> Result<Libraries> {
    let missing = |err: libloading::Error| Error::Os { context: "Loading libva", message: err.to_string() };
    // SAFETY: Loading the system's libva.
    unsafe {
        Ok(Arc::new((
            libloading::Library::new("libva.so.2").map_err(missing)?,
            libloading::Library::new("libva-drm.so.2").map_err(missing)?,
        )))
    }
}

impl Api {
    fn load(libraries: &Libraries) -> Result<Self> {
        let missing = |err: libloading::Error| Error::Os { context: "Loading libva", message: err.to_string() };
        let (va, drm) = (&libraries.0, &libraries.1);
        macro_rules! get {
            ($lib:expr, $name:literal) => {
                // SAFETY: libva's functions, whose types match its headers.
                *unsafe { $lib.get(concat!($name, "\0").as_bytes()) }.map_err(missing)?
            };
        }
        Ok(Self {
            initialize: get!(va, "vaInitialize"),
            terminate: get!(va, "vaTerminate"),
            set_info_callback: get!(va, "vaSetInfoCallback"),
            error_str: get!(va, "vaErrorStr"),
            vendor: get!(va, "vaQueryVendorString"),
            max_entrypoints: get!(va, "vaMaxNumEntrypoints"),
            entrypoints: get!(va, "vaQueryConfigEntrypoints"),
            get_attributes: get!(va, "vaGetConfigAttributes"),
            create_config: get!(va, "vaCreateConfig"),
            destroy_config: get!(va, "vaDestroyConfig"),
            create_surfaces: get!(va, "vaCreateSurfaces"),
            destroy_surfaces: get!(va, "vaDestroySurfaces"),
            create_context: get!(va, "vaCreateContext"),
            destroy_context: get!(va, "vaDestroyContext"),
            create_buffer: get!(va, "vaCreateBuffer"),
            destroy_buffer: get!(va, "vaDestroyBuffer"),
            map: get!(va, "vaMapBuffer"),
            unmap: get!(va, "vaUnmapBuffer"),
            begin: get!(va, "vaBeginPicture"),
            render: get!(va, "vaRenderPicture"),
            end: get!(va, "vaEndPicture"),
            sync: get!(va, "vaSyncSurface"),
            derive_image: get!(va, "vaDeriveImage"),
            create_image: get!(va, "vaCreateImage"),
            put_image: get!(va, "vaPutImage"),
            get_image: get!(va, "vaGetImage"),
            destroy_image: get!(va, "vaDestroyImage"),
            display_drm: get!(drm, "vaGetDisplayDRM"),
        })
    }
}

/// A libva display on a render node, ended when dropped.
pub(super) struct Display {
    pub api: Api,
    pub raw: VADisplay,
    _device: File,
    // Dropped last: the functions above live in them.
    _libraries: Libraries,
}

impl Display {
    /// Tries each render node in turn, `open` making what's wanted on its
    /// display, and gives the first that works or the last error.
    pub fn first<T>(libraries: &Libraries, mut open: impl FnMut(Display) -> Result<T>) -> Result<T> {
        let mut last = Error::Unsupported("no GPU render node (/dev/dri/renderD*)".into());
        for node in 128..136 {
            let Ok(device) = OpenOptions::new().read(true).write(true).open(format!("/dev/dri/renderD{node}")) else {
                continue;
            };
            match Self::new(libraries, device).and_then(&mut open) {
                Ok(value) => return Ok(value),
                Err(err) => last = err,
            }
        }
        Err(last)
    }

    fn new(libraries: &Libraries, device: File) -> Result<Self> {
        let api = Api::load(libraries)?;
        // SAFETY: The descriptor is an open render node, kept with the display.
        let raw = unsafe { (api.display_drm)(device.as_raw_fd()) };
        if raw.is_null() {
            return Err(Error::Unsupported("libva has no display for the render node".into()));
        }
        // libva prints which drivers it tries to stderr; a library keeps quiet.
        unsafe extern "C" fn quiet(_: *mut std::ffi::c_void, _: *const std::ffi::c_char) {}
        // SAFETY: A display just made and a callback that does nothing.
        unsafe { (api.set_info_callback)(raw, Some(quiet), std::ptr::null_mut()) };
        let (mut major, mut minor) = (0, 0);
        // SAFETY: A display just made.
        if unsafe { (api.initialize)(raw, &mut major, &mut minor) } != VA_STATUS_SUCCESS {
            // SAFETY: Ends the display made above.
            unsafe { (api.terminate)(raw) };
            return Err(Error::Unsupported("libva didn't start on the render node".into()));
        }
        Ok(Self { api, raw, _device: device, _libraries: libraries.clone() })
    }

    /// An error for a failed call.
    pub fn check(&self, status: VAStatus, context: &'static str) -> Result<()> {
        if status == VA_STATUS_SUCCESS {
            return Ok(());
        }
        // SAFETY: libva returns a static string for any status.
        let message = unsafe { CStr::from_ptr((self.api.error_str)(status)) }.to_string_lossy().into_owned();
        Err(Error::Os { context, message })
    }

    /// The driver's name and version.
    pub fn vendor(&self) -> String {
        // SAFETY: A live display; libva owns the string.
        unsafe {
            let vendor = (self.api.vendor)(self.raw);
            if vendor.is_null() {
                "unknown driver".into()
            } else {
                CStr::from_ptr(vendor).to_string_lossy().into_owned()
            }
        }
    }

    /// The entry points the driver has for `profile`.
    pub fn entrypoints(&self, profile: std::ffi::c_int) -> Vec<std::ffi::c_int> {
        // SAFETY: A live display and a list as long as libva says it may fill.
        unsafe {
            let mut entrypoints = vec![0; (self.api.max_entrypoints)(self.raw).max(1) as usize];
            let mut count = 0;
            if (self.api.entrypoints)(self.raw, profile, entrypoints.as_mut_ptr(), &mut count) != VA_STATUS_SUCCESS {
                return Vec::new();
            }
            entrypoints.truncate(count.clamp(0, entrypoints.len() as _) as usize);
            entrypoints
        }
    }

    /// A buffer holding `data`.
    pub fn buffer(&self, context: VAContextID, kind: std::ffi::c_int, data: &[u8], what: &'static str) -> Result<VABufferID> {
        let mut id = VA_INVALID_ID;
        // SAFETY: libva copies `data.len()` bytes from the pointer.
        let status = unsafe {
            (self.api.create_buffer)(self.raw, context, kind, data.len() as u32, 1, data.as_ptr().cast_mut().cast(), &mut id)
        };
        self.check(status, what)?;
        Ok(id)
    }

    /// A buffer holding a parameter structure.
    pub fn parameter<T: Copy>(&self, context: VAContextID, kind: std::ffi::c_int, value: &T, what: &'static str) -> Result<VABufferID> {
        self.buffer(context, kind, bytes_of(value), what)
    }
}

impl Drop for Display {
    fn drop(&mut self) {
        // SAFETY: Ends the display once; what was made on it is gone.
        unsafe { (self.api.terminate)(self.raw) };
    }
}

/// The bytes of a plain C structure.
pub(super) fn bytes_of<T: Copy>(value: &T) -> &[u8] {
    // SAFETY: libva's structures, made zeroed, padding included.
    unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}
