//! The player on Windows: a Win32 window, the picture through the GPU's
//! video processor into a D3D11 swap chain, subtitles with Direct2D and the
//! sound through WASAPI.

use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    GetMonitorInfoW, GetStockObject, InvalidateRect, MonitorFromWindow, BLACK_BRUSH, HBRUSH, MONITORINFO,
    MONITOR_DEFAULTTONEAREST,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    VK_BACK, VK_DOWN, VK_ESCAPE, VK_LEFT, VK_NEXT, VK_PRIOR, VK_RIGHT, VK_SPACE, VK_UP,
};
use windows::Win32::UI::Shell::{DragAcceptFiles, DragFinish, DragQueryFileW, HDROP};
use windows::Win32::UI::WindowsAndMessaging::*;

use super::{Command, Key, Screen, Shared};
use crate::Result;

mod audio;
mod video;

/// What the window plays now.
static SHARED: Mutex<Option<Arc<Shared>>> = Mutex::new(None);

thread_local! {
    /// What the window procedure saw, for the next poll.
    static COMMANDS: RefCell<Vec<Command>> = const { RefCell::new(Vec::new()) };
}

fn shared() -> Option<Arc<Shared>> {
    SHARED.lock().unwrap().clone()
}

fn push(command: Command) {
    COMMANDS.with(|c| c.borrow_mut().push(command));
}

/// The window's style and place before full screen.
static RESTORE: Mutex<Option<(isize, WINDOWPLACEMENT)>> = Mutex::new(None);

pub struct Window {
    hwnd: HWND,
}

impl Screen for Window {
    type Painter = video::Presenter;
    type Sound = audio::Output;

    fn create(picture: (u32, u32), fullscreen: bool) -> Result<Self> {
        // SAFETY: Process-wide setting made before any window exists.
        let _ = unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
        let hwnd = create_window(picture)?;
        // SAFETY: Our own window takes dropped files.
        unsafe { DragAcceptFiles(hwnd, true) };
        if fullscreen {
            toggle_fullscreen(hwnd);
        }
        // SAFETY: A timer on our own window.
        let _ = unsafe { SetTimer(Some(hwnd), 1, 200, None) };
        Ok(Self { hwnd })
    }

    fn attach(&mut self, shared: &Arc<Shared>) {
        *SHARED.lock().unwrap() = Some(shared.clone());
        // SAFETY: A repaint of our own window.
        let _ = unsafe { InvalidateRect(Some(self.hwnd), None, true) };
    }

    fn size(&self) -> (u32, u32) {
        let mut client = RECT::default();
        // SAFETY: A query on our own window.
        let _ = unsafe { GetClientRect(self.hwnd, &mut client) };
        (client.right as u32, client.bottom as u32)
    }

    fn target(&self) -> isize {
        self.hwnd.0 as isize
    }

    fn poll(&mut self, timeout: Duration) -> Vec<Command> {
        let deadline = Instant::now() + timeout;
        loop {
            let mut message = MSG::default();
            // SAFETY: The standard message pump on the thread that made the window.
            unsafe {
                while PeekMessageW(&mut message, None, 0, 0, PM_REMOVE).as_bool() {
                    if message.message == WM_QUIT {
                        push(Command::Quit);
                    }
                    let _ = TranslateMessage(&message);
                    DispatchMessageW(&message);
                }
            }
            let commands = COMMANDS.with(|c| std::mem::take(&mut *c.borrow_mut()));
            let left = deadline.saturating_duration_since(Instant::now());
            if !commands.is_empty() || left.is_zero() {
                return commands;
            }
            // SAFETY: Waits for this thread's messages; no handles.
            let _ = unsafe { MsgWaitForMultipleObjects(None, false, left.as_millis().max(1) as u32, QS_ALLINPUT) };
        }
    }

    fn set_title(&mut self, title: &str) {
        let title: Vec<u16> = title.encode_utf16().chain([0]).collect();
        // SAFETY: A terminated string that outlives the call.
        let _ = unsafe { SetWindowTextW(self.hwnd, PCWSTR(title.as_ptr())) };
    }

    fn toggle_fullscreen(&mut self) {
        toggle_fullscreen(self.hwnd);
    }

    fn fullscreen(&self) -> bool {
        RESTORE.lock().unwrap().is_some()
    }

    fn fit(&mut self, picture: (u32, u32)) {
        fit_window(self.hwnd, picture);
    }

    fn close(&mut self) {
        // SAFETY: Closing our own window.
        let _ = unsafe { DestroyWindow(self.hwnd) };
    }
}

/// Text in the system's ANSI code page.
pub(super) fn ansi(bytes: &[u8]) -> String {
    use windows::Win32::Globalization::{MultiByteToWideChar, CP_ACP, MULTI_BYTE_TO_WIDE_CHAR_FLAGS};
    let mut wide = vec![0u16; bytes.len()];
    // SAFETY: Both buffers are valid; a code page byte makes at most one unit.
    let length = unsafe { MultiByteToWideChar(CP_ACP, MULTI_BYTE_TO_WIDE_CHAR_FLAGS(0), bytes, Some(&mut wide)) };
    String::from_utf16_lossy(&wide[..length.max(0) as usize])
}

fn create_window(picture: (u32, u32)) -> Result<HWND> {
    // SAFETY: Window class registration and creation with valid arguments.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSW {
            style: CS_HREDRAW | CS_VREDRAW | CS_DBLCLKS,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            hbrBackground: HBRUSH(GetStockObject(BLACK_BRUSH).0),
            lpszClassName: w!("telecine-player"),
            ..Default::default()
        };
        RegisterClassW(&class);
        let (w, h) = window_size(picture);
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("telecine-player"),
            PCWSTR::null(),
            WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            w,
            h,
            None,
            None,
            Some(instance.into()),
            None,
        )?;
        let _ = ShowWindow(hwnd, SW_SHOW);
        Ok(hwnd)
    }
}

/// The window's outer size for the picture, made smaller to fit the screen.
fn window_size(picture: (u32, u32)) -> (i32, i32) {
    let mut work = RECT::default();
    // SAFETY: The out pointer is a valid RECT.
    let _ = unsafe {
        SystemParametersInfoW(SPI_GETWORKAREA, 0, Some(&mut work as *mut RECT as _), SYSTEM_PARAMETERS_INFO_UPDATE_FLAGS(0))
    };
    let (max_w, max_h) = (((work.right - work.left) as f64 * 0.85) as u32, ((work.bottom - work.top) as f64 * 0.85) as u32);
    let (mut w, mut h) = if picture.1 == 0 { (640, 120) } else { picture };
    if w > max_w || h > max_h {
        let scale = (max_w as f64 / w as f64).min(max_h as f64 / h as f64);
        (w, h) = ((w as f64 * scale) as u32, (h as f64 * scale) as u32);
    }
    let mut frame = RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 };
    // SAFETY: The RECT is valid.
    let _ = unsafe { AdjustWindowRect(&mut frame, WS_OVERLAPPEDWINDOW, false) };
    (frame.right - frame.left, frame.bottom - frame.top)
}

/// Sizes the window for a new picture where it stands, unless it fills the
/// screen or is maximized.
fn fit_window(hwnd: HWND, picture: (u32, u32)) {
    // SAFETY: Calls on our own window.
    unsafe {
        if RESTORE.lock().unwrap().is_some() || IsZoomed(hwnd).as_bool() {
            return;
        }
        let (w, h) = window_size(picture);
        let _ = SetWindowPos(hwnd, None, 0, 0, w, h, SWP_NOMOVE | SWP_NOZORDER);
    }
}

fn set_title(hwnd: HWND) {
    if let Some(shared) = shared() {
        let title: Vec<u16> = shared.title().encode_utf16().chain([0]).collect();
        // SAFETY: A terminated string that outlives the call.
        let _ = unsafe { SetWindowTextW(hwnd, PCWSTR(title.as_ptr())) };
    }
}

fn toggle_fullscreen(hwnd: HWND) {
    let mut restore = RESTORE.lock().unwrap();
    // SAFETY: Window style and placement calls on our own window.
    unsafe {
        match restore.take() {
            Some((style, placement)) => {
                SetWindowLongPtrW(hwnd, GWL_STYLE, style);
                let _ = SetWindowPlacement(hwnd, &placement);
                let _ = SetWindowPos(hwnd, None, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED);
            }
            None => {
                let mut placement = WINDOWPLACEMENT { length: size_of::<WINDOWPLACEMENT>() as u32, ..Default::default() };
                let _ = GetWindowPlacement(hwnd, &mut placement);
                let style = GetWindowLongPtrW(hwnd, GWL_STYLE);
                let mut info = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
                let _ = GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut info);
                SetWindowLongPtrW(hwnd, GWL_STYLE, style & !(WS_OVERLAPPEDWINDOW.0 as isize) | WS_POPUP.0 as isize);
                let m = info.rcMonitor;
                let _ = SetWindowPos(
                    hwnd,
                    Some(HWND_TOP),
                    m.left,
                    m.top,
                    m.right - m.left,
                    m.bottom - m.top,
                    SWP_FRAMECHANGED | SWP_SHOWWINDOW,
                );
                *restore = Some((style, placement));
            }
        }
    }
}

/// A key by its virtual key code: the letters and digits whatever the
/// keyboard layout.
fn key(code: u16) -> Option<Key> {
    Some(match code {
        k if k == VK_SPACE.0 => Key::Space,
        k if k == VK_LEFT.0 => Key::Left,
        k if k == VK_RIGHT.0 => Key::Right,
        k if k == VK_PRIOR.0 => Key::PageUp,
        k if k == VK_NEXT.0 => Key::PageDown,
        k if k == VK_UP.0 => Key::Up,
        k if k == VK_DOWN.0 => Key::Down,
        k if k == VK_BACK.0 => Key::Backspace,
        k if k == VK_ESCAPE.0 => Key::Escape,
        k @ (0x30..=0x39 | 0x41..=0x5a) => Key::Char(char::from(k as u8)),
        _ => return None,
    })
}

extern "system" fn window_proc(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    let Some(shared) = shared() else {
        // SAFETY: Default handling of a message for our window.
        return unsafe { DefWindowProcW(hwnd, message, wparam, lparam) };
    };
    match message {
        WM_SIZE => {
            let (w, h) = ((lparam.0 & 0xffff) as u32, ((lparam.0 >> 16) & 0xffff) as u32);
            if w > 0 && h > 0 {
                shared.store_size(w, h);
            }
            LRESULT(0)
        }
        WM_ERASEBKGND if shared.has_video() => LRESULT(1),
        WM_KEYDOWN => {
            if let Some(command) = key(wparam.0 as u16).and_then(Key::command) {
                push(command);
            }
            LRESULT(0)
        }
        // Typed characters, whatever the keyboard layout.
        WM_CHAR => {
            if let Some(c @ ('.' | ',' | '[' | '-' | ']' | '+' | '=')) = char::from_u32(wparam.0 as u32)
                && let Some(command) = Key::Char(c).command()
            {
                push(command);
            }
            LRESULT(0)
        }
        WM_DROPFILES => {
            let drop = HDROP(wparam.0 as _);
            let mut name = [0u16; 32768];
            // SAFETY: The drop handle comes with the message and is let go once.
            let length = unsafe {
                let length = DragQueryFileW(drop, 0, Some(&mut name)) as usize;
                DragFinish(drop);
                length
            };
            if length > 0 {
                push(Command::Open(PathBuf::from(String::from_utf16_lossy(&name[..length]))));
            }
            LRESULT(0)
        }
        WM_LBUTTONDBLCLK => {
            push(Command::Fullscreen);
            LRESULT(0)
        }
        WM_MOUSEWHEEL => {
            let delta = ((wparam.0 >> 16) & 0xffff) as u16 as i16;
            push(Command::Volume(if delta > 0 { 5 } else { -5 }));
            LRESULT(0)
        }
        // The title keeps moving while the window is dragged or sized.
        WM_TIMER => {
            set_title(hwnd);
            LRESULT(0)
        }
        WM_DESTROY => {
            shared.quit.store(true, Ordering::SeqCst);
            push(Command::Quit);
            LRESULT(0)
        }
        // SAFETY: Default handling of a message for our window.
        _ => unsafe { DefWindowProcW(hwnd, message, wparam, lparam) },
    }
}
