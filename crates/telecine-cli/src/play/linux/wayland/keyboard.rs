//! Keys from the compositor's keymap through libxkbcommon, loaded at run
//! time, or a fixed US layout of the player's keys without it.

use std::ffi::{c_char, c_int, c_void};
use std::os::fd::{AsRawFd, OwnedFd};

type ContextNew = unsafe extern "C" fn(flags: c_int) -> *mut c_void;
type KeymapNew =
    unsafe extern "C" fn(context: *mut c_void, text: *const c_char, format: c_int, flags: c_int) -> *mut c_void;
type StateNew = unsafe extern "C" fn(keymap: *mut c_void) -> *mut c_void;
type UpdateMask = unsafe extern "C" fn(state: *mut c_void, u32, u32, u32, u32, u32, u32) -> c_int;
type OneSym = unsafe extern "C" fn(state: *mut c_void, key: u32) -> u32;
type Repeats = unsafe extern "C" fn(keymap: *mut c_void, key: u32) -> c_int;
type Unref = unsafe extern "C" fn(*mut c_void);

const KEYMAP_FORMAT_TEXT_V1: c_int = 1;
/// xkb's keycodes are the kernel's plus 8.
const EVDEV: u32 = 8;

struct Api {
    _library: libloading::Library,
    context_new: ContextNew,
    keymap_new: KeymapNew,
    state_new: StateNew,
    update_mask: UpdateMask,
    one_sym: OneSym,
    repeats: Repeats,
    context_unref: Unref,
    keymap_unref: Unref,
    state_unref: Unref,
}

impl Api {
    fn load() -> Option<Self> {
        // SAFETY: libxkbcommon has no initialisation to run on load, and the
        // types match its headers.
        unsafe {
            let library = libloading::Library::new("libxkbcommon.so.0").ok()?;
            Some(Self {
                context_new: *library.get(b"xkb_context_new\0").ok()?,
                keymap_new: *library.get(b"xkb_keymap_new_from_string\0").ok()?,
                state_new: *library.get(b"xkb_state_new\0").ok()?,
                update_mask: *library.get(b"xkb_state_update_mask\0").ok()?,
                one_sym: *library.get(b"xkb_state_key_get_one_sym\0").ok()?,
                repeats: *library.get(b"xkb_keymap_key_repeats\0").ok()?,
                context_unref: *library.get(b"xkb_context_unref\0").ok()?,
                keymap_unref: *library.get(b"xkb_keymap_unref\0").ok()?,
                state_unref: *library.get(b"xkb_state_unref\0").ok()?,
                _library: library,
            })
        }
    }
}

/// A keymap and its state.
struct Map {
    context: *mut c_void,
    keymap: *mut c_void,
    state: *mut c_void,
}

pub struct Keys {
    api: Option<Api>,
    map: Option<Map>,
    tried: bool,
}

// SAFETY: The keymap is used on the window's thread only.
unsafe impl Send for Keys {}

impl Keys {
    pub fn new() -> Self {
        Self { api: None, map: None, tried: false }
    }

    /// Takes the compositor's keymap, `size` bytes of xkb text in `fd`.
    pub fn keymap(&mut self, fd: OwnedFd, size: u32) {
        if !self.tried {
            self.tried = true;
            self.api = Api::load();
        }
        self.drop_map();
        let Some(api) = &self.api else { return };
        let size = size as usize;
        // SAFETY: A private read-only mapping of the file the compositor sent.
        let map =
            unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ, libc::MAP_PRIVATE, fd.as_raw_fd(), 0) };
        if map == libc::MAP_FAILED || size == 0 {
            return;
        }
        // SAFETY: `size` mapped bytes; the text is copied, then unmapped.
        let mut text = unsafe { std::slice::from_raw_parts(map.cast::<u8>(), size) }.to_vec();
        unsafe { libc::munmap(map, size) };
        if let Some(end) = text.iter().position(|&b| b == 0) {
            text.truncate(end);
        }
        text.push(0);
        // SAFETY: Calls as the library documents them; each object made is
        // checked and freed once, in `drop_map`.
        unsafe {
            let context = (api.context_new)(0);
            if context.is_null() {
                return;
            }
            let keymap = (api.keymap_new)(context, text.as_ptr().cast(), KEYMAP_FORMAT_TEXT_V1, 0);
            let state = if keymap.is_null() { std::ptr::null_mut() } else { (api.state_new)(keymap) };
            if state.is_null() {
                if !keymap.is_null() {
                    (api.keymap_unref)(keymap);
                }
                (api.context_unref)(context);
                return;
            }
            self.map = Some(Map { context, keymap, state });
        }
    }

    pub fn modifiers(&mut self, depressed: u32, latched: u32, locked: u32, group: u32) {
        if let (Some(api), Some(map)) = (&self.api, &self.map) {
            // SAFETY: A live state.
            unsafe { (api.update_mask)(map.state, depressed, latched, locked, 0, 0, group) };
        }
    }

    /// The keysym of a key by its kernel code.
    pub fn keysym(&self, code: u32) -> u32 {
        match (&self.api, &self.map) {
            // SAFETY: A live state.
            (Some(api), Some(map)) => unsafe { (api.one_sym)(map.state, code + EVDEV) },
            _ => builtin(code),
        }
    }

    /// Whether holding the key repeats it.
    pub fn repeats(&self, code: u32) -> bool {
        match (&self.api, &self.map) {
            // SAFETY: A live keymap.
            (Some(api), Some(map)) => unsafe { (api.repeats)(map.keymap, code + EVDEV) != 0 },
            _ => builtin(code) != 0,
        }
    }

    fn drop_map(&mut self) {
        if let (Some(api), Some(map)) = (&self.api, self.map.take()) {
            // SAFETY: Made in `keymap`, freed once.
            unsafe {
                (api.state_unref)(map.state);
                (api.keymap_unref)(map.keymap);
                (api.context_unref)(map.context);
            }
        }
    }
}

impl Drop for Keys {
    fn drop(&mut self) {
        self.drop_map();
    }
}

/// The keysym of the player's keys on a US keyboard, by kernel code.
fn builtin(code: u32) -> u32 {
    match code {
        1 => 0xff1b,
        2..=10 => b'1' as u32 + code - 2,
        11 => b'0' as u32,
        12 => b'-' as u32,
        13 => b'=' as u32,
        14 => 0xff08,
        16 => b'q' as u32,
        26 => b'[' as u32,
        27 => b']' as u32,
        30 => b'a' as u32,
        31 => b's' as u32,
        33 => b'f' as u32,
        38 => b'l' as u32,
        50 => b'm' as u32,
        51 => b',' as u32,
        52 => b'.' as u32,
        57 => b' ' as u32,
        74 => 0xffad,
        78 => 0xffab,
        103 => 0xff52,
        104 => 0xff55,
        105 => 0xff51,
        106 => 0xff53,
        108 => 0xff54,
        109 => 0xff56,
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::super::{Command, Key};
    use super::super::super::key;
    use super::*;
    use crate::HNS;

    #[test]
    fn maps_kernel_codes_without_xkb() {
        let keys = Keys::new();
        let command = |code| key(keys.keysym(code)).and_then(Key::command);
        assert_eq!(command(57), Some(Command::Pause));
        assert_eq!(command(106), Some(Command::Seek(5 * HNS)));
        assert_eq!(command(109), Some(Command::Seek(-60 * HNS)));
        assert_eq!(command(33), Some(Command::Fullscreen));
        assert_eq!(command(16), Some(Command::Quit));
        assert_eq!(command(1), Some(Command::Escape));
        assert_eq!(command(8), Some(Command::Tenth(7)));
        assert_eq!(command(11), Some(Command::Tenth(0)));
        assert_eq!(command(78), Some(Command::Speed(1)));
        assert_eq!(command(14), Some(Command::Speed(0)));
        assert_eq!(command(52), Some(Command::Step(true)));
        assert_eq!(command(42), None);
        assert!(keys.repeats(105) && !keys.repeats(42));
    }
}
