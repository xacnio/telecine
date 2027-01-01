//! Screen and window capture: on X11 through shared memory, under Wayland
//! through the desktop portal and PipeWire.

use std::os::fd::AsRawFd;

use x11rb::connection::Connection;
use x11rb::protocol::randr::ConnectionExt as _;
use x11rb::protocol::shm::ConnectionExt as _;
use x11rb::protocol::xfixes::ConnectionExt as _;
use x11rb::protocol::xproto::{ConnectionExt as _, ImageFormat};
use x11rb::rust_connection::RustConnection;

use super::pipewire::VideoStream;
use super::portal::Cast;
use crate::error::{Error, Result};

/// What to record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The primary monitor, or the whole screen when none is marked. In a
    /// Wayland session, the monitor the user picks, as [`Source::PickMonitor`].
    PrimaryMonitor,
    /// A monitor by its place in the RandR monitor list. X11 only.
    Monitor(u32),
    /// A window by its X id: what of it shows on screen. X11 only; under
    /// Wayland it sees XWayland windows.
    Window(u32),
    /// A monitor the user picks in the desktop's screen sharing dialog,
    /// which works under Wayland. See [`RecorderBuilder::portal_token`](crate::RecorderBuilder::portal_token)
    /// to ask once.
    PickMonitor,
    /// A window the user picks in the desktop's screen sharing dialog.
    PickWindow,
}

/// Whether the session is Wayland, where X11 can't see the screen.
fn wayland() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_some() || std::env::var("XDG_SESSION_TYPE").is_ok_and(|t| t == "wayland")
}

/// The screen as recorded: grabbed from X11, or sent by the compositor.
pub(crate) enum Screen {
    X11(Box<XScreen>),
    Cast(Box<CastScreen>),
}

impl Screen {
    /// Opens `source`. `token` from an earlier portal pick skips the dialog.
    pub fn open(source: Source, area: Option<(u32, u32, u32, u32)>, cursor: bool, token: Option<&str>) -> Result<Self> {
        match source {
            Source::PickMonitor => CastScreen::open(false, area, cursor, token).map(|s| Self::Cast(Box::new(s))),
            Source::PickWindow => CastScreen::open(true, area, cursor, token).map(|s| Self::Cast(Box::new(s))),
            Source::PrimaryMonitor if wayland() => CastScreen::open(false, area, cursor, token).map(|s| Self::Cast(Box::new(s))),
            _ => XScreen::open(source, area, cursor).map(|s| Self::X11(Box::new(s))),
        }
    }

    /// Width and height grabbed.
    pub fn size(&self) -> (u32, u32) {
        match self {
            Self::X11(screen) => screen.size(),
            Self::Cast(screen) => screen.size,
        }
    }

    /// The current picture as BGRX rows, four bytes a pixel, and where it
    /// starts on the screen.
    pub fn grab(&mut self) -> Result<(&[u8], (i32, i32))> {
        match self {
            Self::X11(screen) => screen.grab(),
            Self::Cast(screen) => screen.grab(),
        }
    }

    /// The pointer, when it's drawn on top; a cast draws its own.
    pub fn pointer(&self) -> Option<Pointer> {
        match self {
            Self::X11(screen) => screen.pointer(),
            Self::Cast(_) => None,
        }
    }

    /// Moves the area to `x`, `y` of the source, stopping at its edges.
    pub fn move_to(&mut self, x: u32, y: u32) {
        match self {
            Self::X11(screen) => screen.move_to(x, y),
            Self::Cast(screen) => screen.move_to(x, y),
        }
    }

    /// Opens the capture again, keeping the area where it is.
    pub fn restart(&mut self) -> Result<()> {
        match self {
            Self::X11(screen) => {
                let fresh = XScreen::open(screen.source, screen.area(), screen.cursor_asked)?;
                **screen = fresh;
                Ok(())
            }
            Self::Cast(screen) => screen.restart(),
        }
    }

    /// A token that picks the same source again without asking.
    pub fn token(&self) -> Option<String> {
        match self {
            Self::X11(_) => None,
            Self::Cast(screen) => screen.cast.token.clone(),
        }
    }
}

/// A portal screen cast, at the size it had when it started.
pub(crate) struct CastScreen {
    // Dropped first: the stream ends before the cast.
    stream: VideoStream,
    cast: Cast,
    size: (u32, u32),
    origin: (usize, usize),
    /// Whether an area of the source is recorded.
    part: bool,
    picture: Vec<u8>,
}

impl CastScreen {
    fn open(window: bool, area: Option<(u32, u32, u32, u32)>, cursor: bool, token: Option<&str>) -> Result<Self> {
        let cast = Cast::start(window, cursor, token)?;
        let stream = VideoStream::open(cast.pipewire()?, cast.node, cast.size)?;
        let whole = stream.size();
        let (origin, size) = match area {
            Some((x, y, width, height)) => {
                if x + width > whole.0 || y + height > whole.1 {
                    return Err(Error::Unsupported("the area reaches past the source".into()));
                }
                ((x as usize, y as usize), (width, height))
            }
            None => ((0, 0), whole),
        };
        let picture = vec![0; size.0 as usize * size.1 as usize * 4];
        Ok(Self { stream, cast, size, origin, part: area.is_some(), picture })
    }

    fn move_to(&mut self, x: u32, y: u32) {
        let whole = self.stream.size();
        self.origin = (x.min(whole.0.saturating_sub(self.size.0)) as usize, y.min(whole.1.saturating_sub(self.size.1)) as usize);
    }

    fn restart(&mut self) -> Result<()> {
        self.stream = VideoStream::open(self.cast.pipewire()?, self.cast.node, self.cast.size)?;
        if !self.part {
            self.size = self.stream.size();
            self.picture.resize(self.size.0 as usize * self.size.1 as usize * 4, 0);
        }
        self.move_to(self.origin.0 as u32, self.origin.1 as u32);
        Ok(())
    }

    fn grab(&mut self) -> Result<(&[u8], (i32, i32))> {
        let size = (self.size.0 as usize, self.size.1 as usize);
        self.stream.copy(&mut self.picture, size, self.origin)?;
        Ok((&self.picture, (self.origin.0 as i32, self.origin.1 as i32)))
    }
}

fn failed(context: &'static str) -> impl Fn(&dyn std::fmt::Display) -> Error {
    move |err| Error::Os { context, message: err.to_string() }
}

/// The mouse pointer: premultiplied ARGB and where it sits on the screen.
pub(crate) struct Pointer {
    pub x: i32,
    pub y: i32,
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u32>,
}

pub(crate) struct XScreen {
    conn: RustConnection,
    root: u32,
    segment: u32,
    map: *mut u8,
    len: usize,
    /// The region of the root window grabbed, and of the source around it.
    rect: (i16, i16, u16, u16),
    bounds: (i16, i16, u16, u16),
    window: Option<u32>,
    cursor: bool,
    /// What it was opened with.
    source: Source,
    part: bool,
    cursor_asked: bool,
}

// SAFETY: The mapping belongs to the screen and is used by one thread at a time.
unsafe impl Send for XScreen {}

impl XScreen {
    fn open(source: Source, area: Option<(u32, u32, u32, u32)>, cursor: bool) -> Result<Self> {
        let (conn, screen) = x11rb::connect(None).map_err(|e| failed("Connecting to the X server")(&e))?;
        let setup = &conn.setup().roots[screen];
        let (root, depth) = (setup.root, setup.root_depth);
        if depth != 24 && depth != 32 {
            return Err(Error::Unsupported(format!("a {depth}-bit screen; 24 or 32 bits are recorded")));
        }
        let whole = (0i16, 0i16, setup.width_in_pixels, setup.height_in_pixels);
        let monitors = conn
            .randr_get_monitors(root, true)
            .ok()
            .and_then(|c| c.reply().ok())
            .map(|r| r.monitors)
            .unwrap_or_default();
        let (rect, window) = match source {
            Source::PrimaryMonitor => {
                let monitor = monitors.iter().find(|m| m.primary).or(monitors.first());
                (monitor.map_or(whole, |m| (m.x, m.y, m.width, m.height)), None)
            }
            Source::Monitor(index) => {
                let monitor = monitors
                    .get(index as usize)
                    .ok_or_else(|| Error::Unsupported(format!("no monitor {index} to capture")))?;
                ((monitor.x, monitor.y, monitor.width, monitor.height), None)
            }
            Source::PickMonitor | Source::PickWindow => unreachable!("the portal records these"),
            Source::Window(id) => {
                let geometry = conn
                    .get_geometry(id)
                    .map_err(|e| failed("Finding the window")(&e))?
                    .reply()
                    .map_err(|e| failed("Finding the window")(&e))?;
                ((0, 0, geometry.width, geometry.height), Some(id))
            }
        };
        let bounds = rect;
        let rect = match area {
            Some((x, y, width, height)) => {
                let fits = x + width <= rect.2 as u32 && y + height <= rect.3 as u32;
                if !fits {
                    return Err(Error::Unsupported("the area reaches past the source".into()));
                }
                (rect.0 + x as i16, rect.1 + y as i16, width as u16, height as u16)
            }
            None => rect,
        };

        let len = rect.2 as usize * rect.3 as usize * 4;
        let segment = conn.generate_id().map_err(|e| failed("Sharing memory with the X server")(&e))?;
        let reply = conn
            .shm_create_segment(segment, len as u32, false)
            .map_err(|e| failed("Sharing memory with the X server")(&e))?
            .reply()
            .map_err(|e| failed("Sharing memory with the X server")(&e))?;
        // SAFETY: A segment of `len` bytes the server made for us.
        let map = unsafe {
            libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, reply.shm_fd.as_raw_fd(), 0)
        };
        if map == libc::MAP_FAILED {
            return Err(Error::Io(std::io::Error::last_os_error()));
        }
        let cursor_asked = cursor;
        let cursor = cursor
            && conn.xfixes_query_version(4, 0).ok().and_then(|c| c.reply().ok()).is_some_and(|v| v.major_version >= 1);
        Ok(Self {
            conn,
            root,
            segment,
            map: map.cast(),
            len,
            rect,
            bounds,
            window,
            cursor,
            source,
            part: area.is_some(),
            cursor_asked,
        })
    }

    /// The area recorded within the source, when one is.
    fn area(&self) -> Option<(u32, u32, u32, u32)> {
        self.part.then(|| {
            let (x, y) = ((self.rect.0 - self.bounds.0) as u32, (self.rect.1 - self.bounds.1) as u32);
            (x, y, self.rect.2 as u32, self.rect.3 as u32)
        })
    }

    fn move_to(&mut self, x: u32, y: u32) {
        let x = x.min(self.bounds.2.saturating_sub(self.rect.2) as u32);
        let y = y.min(self.bounds.3.saturating_sub(self.rect.3) as u32);
        self.rect.0 = self.bounds.0 + x as i16;
        self.rect.1 = self.bounds.1 + y as i16;
    }

    /// Width and height grabbed.
    pub fn size(&self) -> (u32, u32) {
        (self.rect.2 as u32, self.rect.3 as u32)
    }

    /// The screen's current picture as BGRX rows, four bytes a pixel, and
    /// where it starts on the root window.
    pub fn grab(&mut self) -> Result<(&[u8], (i32, i32))> {
        let (mut x, mut y, width, height) = self.rect;
        if let Some(window) = self.window {
            // The window may have moved.
            let at = self
                .conn
                .translate_coordinates(window, self.root, 0, 0)
                .map_err(|e| failed("Following the window")(&e))?
                .reply()
                .map_err(|e| failed("Following the window")(&e))?;
            x = at.dst_x + self.rect.0;
            y = at.dst_y + self.rect.1;
        }
        self.conn
            .shm_get_image(self.root, x, y, width, height, !0, ImageFormat::Z_PIXMAP.into(), self.segment, 0)
            .map_err(|e| failed("Capturing the screen")(&e))?
            .reply()
            .map_err(|e| failed("Capturing the screen")(&e))?;
        // SAFETY: The server has written the image into the mapping.
        Ok((unsafe { std::slice::from_raw_parts(self.map, self.len) }, (x as i32, y as i32)))
    }

    /// The pointer, when it's drawn.
    pub fn pointer(&self) -> Option<Pointer> {
        if !self.cursor {
            return None;
        }
        let image = self.conn.xfixes_get_cursor_image().ok()?.reply().ok()?;
        Some(Pointer {
            x: image.x as i32 - image.xhot as i32,
            y: image.y as i32 - image.yhot as i32,
            width: image.width as usize,
            height: image.height as usize,
            pixels: image.cursor_image,
        })
    }
}

impl Drop for XScreen {
    fn drop(&mut self) {
        // SAFETY: Mapped in `open`, unmapped once.
        unsafe { libc::munmap(self.map.cast(), self.len) };
        let _ = self.conn.shm_detach(self.segment);
        let _ = self.conn.flush();
    }
}
