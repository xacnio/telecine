//! The player on Linux: a Wayland window when the session has one, an X11
//! window otherwise, pictures turned to BGRA on the CPU with subtitles drawn
//! in with FreeType, and the sound through PulseAudio or PipeWire's
//! PulseAudio server.

use std::os::unix::ffi::OsStringExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use telecine::{DecodedFrame, VideoCodec, VideoDecoder};

use super::{Command, Key, Screen, Shared, Subtitle};
use crate::Result;

mod font;
mod sound;
mod text;
mod video;
mod wayland;
mod x11;

pub(super) use super::code_page_text as ansi;

/// A double click is two within this many milliseconds.
const DOUBLE_CLICK: u32 = 400;

pub enum Window {
    Wayland(Box<wayland::Window>),
    X11(Box<x11::Window>),
}

/// What the picture's thread draws in.
pub enum Target {
    Wayland(wayland::Target),
    /// The window's id.
    X11(u32),
}

pub enum Painter {
    Wayland(Box<wayland::Painter>),
    X11(Box<video::Painter>),
}

impl Screen for Window {
    type Painter = Painter;
    type Sound = sound::Pulse;

    /// Wayland when `WAYLAND_DISPLAY` is set and the compositor has what the
    /// window needs, X11 otherwise.
    fn create(picture: (u32, u32), fullscreen: bool) -> Result<Self> {
        let wayland = match std::env::var_os("WAYLAND_DISPLAY").filter(|d| !d.is_empty()) {
            Some(_) => match wayland::Window::create(picture, fullscreen) {
                Ok(window) => return Ok(Self::Wayland(Box::new(window))),
                Err(e) => Some(e),
            },
            None => None,
        };
        x11::Window::create(picture, fullscreen).map(|w| Self::X11(Box::new(w))).map_err(|e| match wayland {
            Some(w) => format!("no Wayland window ({w}) and {e}").into(),
            None => e,
        })
    }

    fn attach(&mut self, shared: &Arc<Shared>) {
        if let Self::Wayland(window) = self {
            window.attach(shared);
        }
    }

    fn size(&self) -> (u32, u32) {
        match self {
            Self::Wayland(window) => window.size(),
            Self::X11(window) => window.size(),
        }
    }

    fn target(&self) -> Target {
        match self {
            Self::Wayland(window) => Target::Wayland(window.target()),
            Self::X11(window) => Target::X11(window.target()),
        }
    }

    fn poll(&mut self, timeout: Duration) -> Vec<Command> {
        match self {
            Self::Wayland(window) => window.poll(timeout),
            Self::X11(window) => window.poll(timeout),
        }
    }

    fn set_title(&mut self, title: &str) {
        match self {
            Self::Wayland(window) => window.set_title(title),
            Self::X11(window) => window.set_title(title),
        }
    }

    fn toggle_fullscreen(&mut self) {
        match self {
            Self::Wayland(window) => window.toggle_fullscreen(),
            Self::X11(window) => window.toggle_fullscreen(),
        }
    }

    fn fullscreen(&self) -> bool {
        match self {
            Self::Wayland(window) => window.fullscreen(),
            Self::X11(window) => window.fullscreen(),
        }
    }

    fn fit(&mut self, picture: (u32, u32)) {
        match self {
            Self::Wayland(window) => window.fit(picture),
            Self::X11(window) => window.fit(picture),
        }
    }

    fn close(&mut self) {
        match self {
            Self::Wayland(window) => window.close(),
            Self::X11(window) => window.close(),
        }
    }
}

impl super::Painter for Painter {
    type Target = Target;

    fn new(target: Target, size: (u32, u32)) -> Result<Self> {
        Ok(match target {
            Target::Wayland(target) => Self::Wayland(Box::new(wayland::Painter::new(target)?)),
            Target::X11(window) => Self::X11(Box::new(<video::Painter as super::Painter>::new(window, size)?)),
        })
    }

    fn decoder(&self, codec: VideoCodec) -> Result<VideoDecoder> {
        Ok(VideoDecoder::new(codec)?)
    }

    fn resize(&mut self, size: (u32, u32)) -> Result<()> {
        match self {
            // It reads the window's size as it draws.
            Self::Wayland(_) => Ok(()),
            Self::X11(painter) => super::Painter::resize(&mut **painter, size),
        }
    }

    fn draw(&mut self, frame: &DecodedFrame, subtitle: Option<Subtitle<'_>>) -> Result<()> {
        match self {
            Self::Wayland(painter) => painter.draw(frame, subtitle),
            Self::X11(painter) => super::Painter::draw(&mut **painter, frame, subtitle),
        }
    }
}
/// The player's key for a keysym.
fn key(keysym: u32) -> Option<Key> {
    Some(match keysym {
        0x20 => Key::Space,
        0xff51 => Key::Left,
        0xff52 => Key::Up,
        0xff53 => Key::Right,
        0xff54 => Key::Down,
        0xff55 => Key::PageUp,
        0xff56 => Key::PageDown,
        0xff08 => Key::Backspace,
        0xff1b => Key::Escape,
        // The keypad's plus and minus.
        0xffab => Key::Char('+'),
        0xffad => Key::Char('-'),
        // Latin-1 keysyms are their characters.
        0x21..=0x7e => Key::Char(keysym as u8 as char),
        _ => return None,
    })
}

/// The window's size for the picture, made smaller to fit the screen.
fn window_size(picture: (u32, u32), screen: (u16, u16)) -> (u32, u32) {
    let (max_w, max_h) = ((screen.0 as f64 * 0.85) as u32, (screen.1 as f64 * 0.85) as u32);
    let (mut w, mut h) = if picture.1 == 0 { (640, 120) } else { picture };
    if w > max_w || h > max_h {
        let scale = (max_w as f64 / w as f64).min(max_h as f64 / h as f64);
        (w, h) = ((w as f64 * scale) as u32, (h as f64 * scale) as u32);
    }
    (w.max(1), h.max(1))
}

/// The first local file in a `text/uri-list`.
fn first_path(list: &[u8]) -> Option<PathBuf> {
    let text = String::from_utf8_lossy(list);
    let line = text.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with('#'))?;
    let rest = line.strip_prefix("file://")?;
    // Past the host, which is empty or this machine's name.
    let path = rest.as_bytes().get(rest.find('/')?..)?;
    let mut bytes = Vec::with_capacity(path.len());
    let mut i = 0;
    while i < path.len() {
        let hex = |b: u8| (b as char).to_digit(16);
        match (path[i], path.get(i + 1).and_then(|&b| hex(b)), path.get(i + 2).and_then(|&b| hex(b))) {
            (b'%', Some(high), Some(low)) => {
                bytes.push((high * 16 + low) as u8);
                i += 3;
            }
            (b, _, _) => {
                bytes.push(b);
                i += 1;
            }
        }
    }
    Some(PathBuf::from(std::ffi::OsString::from_vec(bytes)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_dropped_names() {
        let list = b"# from a file manager\r\nfile:///home/a/My%20Film%20%C3%A7.mkv\r\nfile:///b.mp4\r\n";
        assert_eq!(first_path(list), Some(PathBuf::from("/home/a/My Film ç.mkv")));
        assert_eq!(first_path(b"file://host/x.mp4"), Some(PathBuf::from("/x.mp4")));
        assert_eq!(first_path(b"https://example.com/x.mp4"), None);
    }

    #[test]
    fn maps_keysyms() {
        assert_eq!(key(0xff53), Some(Key::Right));
        assert_eq!(key(b'M' as u32), Some(Key::Char('M')));
        assert_eq!(key(0xffab).and_then(Key::command), Some(Command::Speed(1)));
        assert_eq!(key(0xfe03), None);
    }
}
