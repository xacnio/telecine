//! Media Foundation and COM setup.

use std::sync::OnceLock;

use windows::Win32::Media::MediaFoundation::{MFStartup, MFSTARTUP_FULL, MF_VERSION};
use windows::Win32::System::Com::{CoInitializeEx, COINIT_MULTITHREADED};

use crate::error::{Context, Error, Result};

/// Starts Media Foundation once for the process. It stays up until exit.
pub(crate) fn startup() -> Result<()> {
    static STARTED: OnceLock<std::result::Result<(), String>> = OnceLock::new();
    STARTED
        .get_or_init(|| {
            // SAFETY: Called once; Media Foundation is never shut down.
            unsafe { MFStartup(MF_VERSION, MFSTARTUP_FULL) }.map_err(|err| err.to_string())
        })
        .clone()
        .map_err(Error::Unsupported)
}

/// Joins the calling thread to the multithreaded apartment.
pub(crate) fn com_thread() -> Result<()> {
    // SAFETY: Balanced by thread exit; the library's own threads stay in the MTA.
    unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.ok().context("Initializing COM")
}

/// Joins COM for a call from a caller's thread: the MTA, unless the thread is
/// already in an apartment, which is fine too.
pub(crate) fn com_any() {
    // SAFETY: Balanced by thread exit; a thread already in the STA keeps it.
    let _ = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
}

/// Wrapper to move free-threaded COM objects to another thread.
pub(crate) struct Mta<T>(pub T);

// SAFETY: Only used for Media Foundation and WASAPI objects, which are free-threaded
// and live in the MTA.
unsafe impl<T> Send for Mta<T> {}
// SAFETY: As above; the objects synchronize internally.
unsafe impl<T> Sync for Mta<T> {}

impl<T> Mta<T> {
    pub fn into_inner(self) -> T {
        self.0
    }

    pub fn get(&self) -> &T {
        &self.0
    }
}
