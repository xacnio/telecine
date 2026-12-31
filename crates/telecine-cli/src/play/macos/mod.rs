//! The player on macOS: an AppKit window whose view hosts a Core Animation
//! layer showing each picture as a CGImage, subtitles in a text layer over
//! it, and the sound through the default output's AudioUnit.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use objc2::rc::{autoreleasepool, Allocated, Retained};
use objc2::runtime::{AnyClass, AnyObject, NSObject};
use objc2::{class, define_class, extern_class, msg_send, MainThreadMarker, MainThreadOnly};
use objc2_core_foundation::{CGFloat, CGPoint, CGRect, CGSize};
use objc2_foundation::NSString;

use super::{Command, Key, Screen, Shared};
use crate::Result;

mod ffi;
mod sound;
mod video;

pub(super) use super::code_page_text as ansi;

/// What the view saw, for the next poll; AppKit calls it on the main thread.
static COMMANDS: Mutex<Vec<Command>> = Mutex::new(Vec::new());

fn push(command: Command) {
    COMMANDS.lock().unwrap().push(command);
}

// NSWindowStyleMask: titled, closable, miniaturizable, resizable.
const STYLE: usize = 1 | 2 | 4 | 8;
const STYLE_FULL_SCREEN: usize = 1 << 14;
const BACKING_BUFFERED: usize = 2;
const COLLECTION_FULL_SCREEN_PRIMARY: usize = 1 << 7;
const ACTIVATION_REGULAR: isize = 0;
const DRAG_COPY: usize = 1;

extern_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "NSResponder"]
    struct NSResponder;
);

extern_class!(
    #[unsafe(super(NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "NSView"]
    struct NSView;
);

define_class!(
    /// The window's content: it takes keys, clicks, the wheel and dropped
    /// files, and hosts the layers the pictures show in.
    #[unsafe(super(NSView, NSResponder, NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "TelecinePlayerView"]
    struct View;

    impl View {
        #[unsafe(method(acceptsFirstResponder))]
        fn accepts_first_responder(&self) -> bool {
            true
        }

        #[unsafe(method(keyDown:))]
        fn key_down(&self, event: &AnyObject) {
            // SAFETY: Plain NSEvent getters on a key event.
            let (code, characters) = unsafe {
                let code: u16 = msg_send![event, keyCode];
                let characters: Option<Retained<NSString>> = msg_send![event, charactersIgnoringModifiers];
                (code, characters)
            };
            let first = characters.and_then(|c| c.to_string().chars().next());
            if let Some(command) = key(code, first).and_then(Key::command) {
                push(command);
            }
        }

        #[unsafe(method(mouseDown:))]
        fn mouse_down(&self, event: &AnyObject) {
            // SAFETY: A getter on a mouse event.
            let clicks: isize = unsafe { msg_send![event, clickCount] };
            if clicks == 2 {
                push(Command::Fullscreen);
            }
        }

        #[unsafe(method(scrollWheel:))]
        fn scroll_wheel(&self, event: &AnyObject) {
            // SAFETY: A getter on a scroll event.
            let delta: CGFloat = unsafe { msg_send![event, scrollingDeltaY] };
            if delta != 0.0 {
                push(Command::Volume(if delta > 0.0 { 5 } else { -5 }));
            }
        }

        #[unsafe(method(draggingEntered:))]
        fn dragging_entered(&self, _sender: &AnyObject) -> usize {
            DRAG_COPY
        }

        #[unsafe(method(performDragOperation:))]
        fn perform_drag_operation(&self, sender: &AnyObject) -> bool {
            // SAFETY: The dragging info AppKit passes in.
            match unsafe { dropped(sender) } {
                Some(path) => {
                    push(Command::Open(path));
                    true
                }
                None => false,
            }
        }
    }
);

/// The first file URL dropped, as a path.
///
/// # Safety
/// `sender` is an `NSDraggingInfo`.
unsafe fn dropped(sender: &AnyObject) -> Option<PathBuf> {
    // SAFETY: NSDraggingInfo, NSPasteboard, NSArray and NSURL calls with the
    // types their headers give.
    unsafe {
        let pasteboard: Option<Retained<AnyObject>> = msg_send![sender, draggingPasteboard];
        let url_class = class!(NSURL) as *const AnyClass as *const AnyObject;
        let classes: Retained<AnyObject> = msg_send![class!(NSArray), arrayWithObject: url_class];
        let none: *const AnyObject = std::ptr::null();
        let urls: Option<Retained<AnyObject>> = msg_send![&*pasteboard?, readObjectsForClasses: &*classes, options: none];
        let url: Option<Retained<AnyObject>> = msg_send![&*urls?, firstObject];
        let url = url?;
        let local: bool = msg_send![&*url, isFileURL];
        if !local {
            return None;
        }
        let path: Option<Retained<NSString>> = msg_send![&*url, path];
        Some(PathBuf::from(path?.to_string()))
    }
}

/// The player's key for a key code, or the character it types.
fn key(code: u16, character: Option<char>) -> Option<Key> {
    Some(match code {
        49 => Key::Space,
        123 => Key::Left,
        124 => Key::Right,
        125 => Key::Down,
        126 => Key::Up,
        116 => Key::PageUp,
        121 => Key::PageDown,
        51 => Key::Backspace,
        53 => Key::Escape,
        _ => Key::Char(character?),
    })
}

pub struct Window {
    app: Retained<AnyObject>,
    window: Retained<AnyObject>,
    view: Retained<View>,
    layers: video::Layers,
    size: (u32, u32),
}

impl Screen for Window {
    type Painter = video::Painter;
    type Sound = sound::Unit;

    fn create(picture: (u32, u32), fullscreen: bool) -> Result<Self> {
        let mtm = MainThreadMarker::new().ok_or("the player's window needs the main thread")?;
        autoreleasepool(|_| {
            // SAFETY: AppKit and Core Animation calls on the main thread with
            // the types their headers give.
            unsafe {
                let app: Retained<AnyObject> = msg_send![class!(NSApplication), sharedApplication];
                let _: bool = msg_send![&*app, setActivationPolicy: ACTIVATION_REGULAR];
                let _: () = msg_send![&*app, finishLaunching];
                let screen: Option<Retained<AnyObject>> = msg_send![class!(NSScreen), mainScreen];
                let (area, scale) = match &screen {
                    Some(screen) => {
                        let area: CGRect = msg_send![&**screen, visibleFrame];
                        let scale: CGFloat = msg_send![&**screen, backingScaleFactor];
                        (area.size, scale)
                    }
                    None => (CGSize::new(1280.0, 800.0), 1.0),
                };
                let content = CGRect::new(CGPoint::new(0.0, 0.0), window_size(picture, area, scale));
                let window: Allocated<AnyObject> = msg_send![class!(NSWindow), alloc];
                let window: Retained<AnyObject> = msg_send![
                    window,
                    initWithContentRect: content,
                    styleMask: STYLE,
                    backing: BACKING_BUFFERED,
                    defer: false
                ];
                let _: () = msg_send![&*window, setReleasedWhenClosed: false];
                let _: () = msg_send![&*window, setCollectionBehavior: COLLECTION_FULL_SCREEN_PRIMARY];
                let black: Retained<AnyObject> = msg_send![class!(NSColor), blackColor];
                let _: () = msg_send![&*window, setBackgroundColor: &*black];
                let view: Retained<View> = msg_send![super(mtm.alloc::<View>().set_ivars(())), initWithFrame: content];
                let layers = video::Layers::new(&view, &window);
                let file_url = NSString::from_str("public.file-url");
                let types: Retained<AnyObject> = msg_send![class!(NSArray), arrayWithObject: &*file_url];
                let _: () = msg_send![&*view, registerForDraggedTypes: &*types];
                let _: () = msg_send![&*window, setContentView: &*view];
                let _: () = msg_send![&*window, center];
                let none: *const AnyObject = std::ptr::null();
                let _: () = msg_send![&*window, makeKeyAndOrderFront: none];
                let _: bool = msg_send![&*window, makeFirstResponder: &*view];
                let _: () = msg_send![&*app, activateIgnoringOtherApps: true];
                let mut this = Self { app, window, view, layers, size: (0, 0) };
                this.size = this.pixels();
                if fullscreen {
                    this.toggle_fullscreen();
                }
                Ok(this)
            }
        })
    }

    fn attach(&mut self, _shared: &Arc<Shared>) {}

    fn size(&self) -> (u32, u32) {
        self.size
    }

    fn target(&self) -> video::Layers {
        self.layers.clone()
    }

    fn poll(&mut self, timeout: Duration) -> Vec<Command> {
        autoreleasepool(|_| {
            // SAFETY: The application's event loop on the main thread.
            unsafe {
                let mode = NSString::from_str("kCFRunLoopDefaultMode");
                let mut until: Retained<AnyObject> = msg_send![class!(NSDate), dateWithTimeIntervalSinceNow: timeout.as_secs_f64()];
                loop {
                    let event: Option<Retained<AnyObject>> = msg_send![
                        &*self.app,
                        nextEventMatchingMask: u64::MAX,
                        untilDate: &*until,
                        inMode: &*mode,
                        dequeue: true
                    ];
                    let Some(event) = event else { break };
                    let _: () = msg_send![&*self.app, sendEvent: &*event];
                    // Whatever else is waiting, without waiting more.
                    until = msg_send![class!(NSDate), distantPast];
                }
                let _: () = msg_send![&*self.app, updateWindows];
            }
        });
        let mut commands = std::mem::take(&mut *COMMANDS.lock().unwrap());
        // SAFETY: A getter on our window.
        let visible: bool = unsafe { msg_send![&*self.window, isVisible] };
        if !visible {
            commands.push(Command::Quit);
        }
        let size = self.pixels();
        if size != self.size && size.0 > 0 && size.1 > 0 {
            self.size = size;
            commands.push(Command::Size(size.0, size.1));
        }
        commands
    }

    fn set_title(&mut self, title: &str) {
        let title = NSString::from_str(title);
        // SAFETY: A setter on our window.
        let _: () = unsafe { msg_send![&*self.window, setTitle: &*title] };
    }

    fn toggle_fullscreen(&mut self) {
        let none: *const AnyObject = std::ptr::null();
        // SAFETY: An action on our window.
        let _: () = unsafe { msg_send![&*self.window, toggleFullScreen: none] };
    }

    fn fullscreen(&self) -> bool {
        // SAFETY: A getter on our window.
        let style: usize = unsafe { msg_send![&*self.window, styleMask] };
        style & STYLE_FULL_SCREEN != 0
    }

    fn fit(&mut self, picture: (u32, u32)) {
        // SAFETY: Getters and a setter on our window and its screen.
        unsafe {
            let zoomed: bool = msg_send![&*self.window, isZoomed];
            if self.fullscreen() || zoomed {
                return;
            }
            let screen: Option<Retained<AnyObject>> = msg_send![&*self.window, screen];
            let Some(screen) = screen else { return };
            let area: CGRect = msg_send![&*screen, visibleFrame];
            let scale: CGFloat = msg_send![&*self.window, backingScaleFactor];
            let _: () = msg_send![&*self.window, setContentSize: window_size(picture, area.size, scale)];
        }
    }

    fn close(&mut self) {
        // SAFETY: Closing our window; it isn't released on close.
        let _: () = unsafe { msg_send![&*self.window, close] };
    }
}

impl Window {
    /// The view's size in pixels.
    fn pixels(&self) -> (u32, u32) {
        // SAFETY: Getters on our view and window.
        let (bounds, scale): (CGRect, CGFloat) =
            unsafe { (msg_send![&*self.view, bounds], msg_send![&*self.window, backingScaleFactor]) };
        ((bounds.size.width * scale).round() as u32, (bounds.size.height * scale).round() as u32)
    }
}

/// The window's content size in points for a picture in pixels, made
/// smaller to fit the screen's free area.
fn window_size(picture: (u32, u32), area: CGSize, scale: CGFloat) -> CGSize {
    let (w, h) = if picture.1 == 0 { (640.0, 120.0) } else { (picture.0 as f64 / scale, picture.1 as f64 / scale) };
    let (max_w, max_h) = (area.width * 0.85, area.height * 0.85);
    let fit = (max_w / w).min(max_h / h).min(1.0);
    CGSize::new((w * fit).round().max(1.0), (h * fit).round().max(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_keys() {
        assert_eq!(key(124, Some('\u{f703}')), Some(Key::Right));
        assert_eq!(key(46, Some('m')).and_then(Key::command), Some(Command::Mute));
        assert_eq!(key(24, Some('+')).and_then(Key::command), Some(Command::Speed(1)));
        assert_eq!(key(0, None), None);
    }

    #[test]
    fn sizes_windows() {
        let size = window_size((3840, 2160), CGSize::new(1600.0, 1000.0), 2.0);
        assert_eq!((size.width, size.height), (1360.0, 765.0));
        let size = window_size((1280, 720), CGSize::new(1920.0, 1055.0), 1.0);
        assert_eq!((size.width, size.height), (1280.0, 720.0));
    }
}
