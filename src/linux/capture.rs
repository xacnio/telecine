//! Screen and window capture: on X11 through shared memory, a window from its
//! own contents through the Composite extension; under Wayland through the
//! desktop portal and PipeWire.

use std::os::fd::AsRawFd;

use x11rb::connection::{Connection, RequestConnection as _};
use x11rb::protocol::composite::{self, ConnectionExt as _, Redirect};
use x11rb::protocol::randr::ConnectionExt as _;
use x11rb::protocol::shm::ConnectionExt as _;
use x11rb::protocol::xfixes::ConnectionExt as _;
use x11rb::protocol::xproto::{AtomEnum, ConnectionExt as _, ImageFormat, MapState};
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
    /// A window by its X id, as `_NET_CLIENT_LIST` lists it; a window
    /// manager's frame finds the window inside. X11 only; under Wayland it
    /// sees XWayland windows.
    Window(u32),
    /// A monitor the user picks in the desktop's screen sharing dialog,
    /// which works under Wayland. See [`RecorderBuilder::portal_token`](crate::RecorderBuilder::portal_token)
    /// to ask once.
    PickMonitor,
    /// A window the user picks in the desktop's screen sharing dialog.
    PickWindow,
}

/// How a window source is recorded. X11 only: under Wayland the desktop
/// decides.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WindowOptions {
    /// Only the application's own window, without the window manager's frame.
    pub client_area: bool,
    /// With the application's menus and pop-ups over it.
    pub secondary: bool,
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
    pub fn open(
        source: Source,
        area: Option<(u32, u32, u32, u32)>,
        cursor: bool,
        token: Option<&str>,
        window: WindowOptions,
    ) -> Result<Self> {
        match source {
            Source::PickMonitor => CastScreen::open(false, area, cursor, token).map(|s| Self::Cast(Box::new(s))),
            Source::PickWindow => CastScreen::open(true, area, cursor, token).map(|s| Self::Cast(Box::new(s))),
            Source::PrimaryMonitor if wayland() => CastScreen::open(false, area, cursor, token).map(|s| Self::Cast(Box::new(s))),
            _ => XScreen::open(source, area, cursor, window).map(|s| Self::X11(Box::new(s))),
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
                let fresh = XScreen::open(screen.source, screen.area(), screen.cursor_asked, screen.options)?;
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
    screen: (u16, u16),
    segment: u32,
    map: *mut u8,
    len: usize,
    /// The region grabbed and the source around it: on the root window for a
    /// monitor, within the recorded part of a window for a window.
    rect: (i16, i16, u16, u16),
    bounds: (i16, i16, u16, u16),
    window: Option<Tracked>,
    /// A window's grab, at the recorded size.
    picture: Vec<u8>,
    cursor: bool,
    /// What it was opened with.
    source: Source,
    options: WindowOptions,
    part: bool,
    cursor_asked: bool,
}

// SAFETY: The mapping belongs to the screen and is used by one thread at a time.
unsafe impl Send for XScreen {}

fn lost(err: impl std::fmt::Display) -> Error {
    Error::Os { context: "Following the window", message: err.to_string() }
}

/// The overlap of two `(x, y, width, height)` rectangles, if any.
fn overlap(a: (i32, i32, i32, i32), b: (i32, i32, i32, i32)) -> Option<(i32, i32, i32, i32)> {
    let (left, top) = (a.0.max(b.0), a.1.max(b.1));
    let (right, bottom) = ((a.0 + a.2).min(b.0 + b.2), (a.1 + a.3).min(b.1 + b.3));
    (right > left && bottom > top).then_some((left, top, right - left, bottom - top))
}

/// A recorded window, found again on every grab.
struct Tracked {
    /// The application's window and the top-level window around it: the
    /// window manager's frame, or the same window.
    client: u32,
    frame: u32,
    client_area: bool,
    secondary: bool,
    /// Whether the frame's own contents are read, without what covers it.
    composite: bool,
    /// The bits of an X id that name the client that made it, and the
    /// application's.
    owner_mask: u32,
    owner: u32,
    /// Left, right, top and bottom of the shadow drawn around client-side
    /// decorations (`_GTK_FRAME_EXTENTS`).
    shadow: [i32; 4],
}

/// Where a window is: its frame with the border, placed on the root window,
/// and the part recorded within it.
struct Place {
    origin: (i32, i32),
    size: (i32, i32),
    crop: (i32, i32, i32, i32),
}

impl Tracked {
    fn open(conn: &RustConnection, root: u32, id: u32, options: WindowOptions) -> Result<Self> {
        let attributes = conn.get_window_attributes(id).map_err(lost)?.reply().map_err(lost)?;
        if attributes.map_state != MapState::VIEWABLE {
            return Err(Error::Unsupported("the window is minimized or hidden".into()));
        }
        let mut frame = id;
        loop {
            let tree = conn.query_tree(frame).map_err(lost)?.reply().map_err(lost)?;
            if tree.parent == root || tree.parent == 0 {
                break;
            }
            frame = tree.parent;
        }
        let client = if frame == id { managed_inside(conn, id, 3).unwrap_or(id) } else { id };
        let owner_mask = conn.setup().resource_id_mask;
        let shadow = atom(conn, b"_GTK_FRAME_EXTENTS")
            .and_then(|atom| conn.get_property(false, client, atom, AtomEnum::CARDINAL, 0, 4).ok()?.reply().ok())
            .and_then(|reply| {
                let values: Vec<i32> = reply.value32()?.map(|v| v.min(1024) as i32).collect();
                values.try_into().ok()
            })
            .unwrap_or([0; 4]);
        let mut tracked = Self {
            client,
            frame,
            client_area: options.client_area,
            secondary: options.secondary,
            composite: false,
            owner_mask,
            owner: client & !owner_mask,
            shadow,
        };
        tracked.composite = tracked.redirect(conn);
        Ok(tracked)
    }

    /// Keeps the frame's contents off screen where they can be read, and
    /// says whether that works.
    fn redirect(&self, conn: &RustConnection) -> bool {
        let known = conn.extension_information(composite::X11_EXTENSION_NAME).ok().flatten().is_some()
            && conn.composite_query_version(0, 4).ok().and_then(|c| c.reply().ok()).is_some();
        let depth = conn.get_geometry(self.frame).ok().and_then(|c| c.reply().ok()).map(|g| g.depth);
        if !known || !matches!(depth, Some(24 | 32)) {
            return false;
        }
        // A compositing manager may hold it already, which serves as well.
        if let Ok(cookie) = conn.composite_redirect_window(self.frame, Redirect::AUTOMATIC) {
            cookie.ignore_error();
        }
        let Ok(pixmap) = conn.generate_id() else { return false };
        let named = conn.composite_name_window_pixmap(self.frame, pixmap).ok().and_then(|c| c.check().ok()).is_some();
        if named {
            let _ = conn.free_pixmap(pixmap).map(|c| c.ignore_error());
        }
        named
    }

    fn place(&self, conn: &RustConnection, root: u32) -> Result<Place> {
        let geometry = conn.get_geometry(self.frame).map_err(lost)?;
        let at = conn.translate_coordinates(self.frame, root, 0, 0).map_err(lost)?;
        let inner = match self.client_area {
            true => Some((
                conn.get_geometry(self.client).map_err(lost)?,
                conn.translate_coordinates(self.client, self.frame, 0, 0).map_err(lost)?,
            )),
            false => None,
        };
        let geometry = geometry.reply().map_err(lost)?;
        let at = at.reply().map_err(lost)?;
        let border = geometry.border_width as i32;
        let size = (geometry.width as i32 + 2 * border, geometry.height as i32 + 2 * border);
        let crop = match inner {
            Some((client, offset)) => {
                let (client, offset) = (client.reply().map_err(lost)?, offset.reply().map_err(lost)?);
                let [left, right, top, bottom] = self.shadow;
                (
                    offset.dst_x as i32 + border + left,
                    offset.dst_y as i32 + border + top,
                    (client.width as i32 - left - right).max(2),
                    (client.height as i32 - top - bottom).max(2),
                )
            }
            None => (0, 0, size.0, size.1),
        };
        Ok(Place { origin: (at.dst_x as i32 - border, at.dst_y as i32 - border), size, crop })
    }

    /// Where the application's other windows stacked over the frame are on
    /// the root window: its menus, pop-ups and dialogs.
    fn above(&self, conn: &RustConnection, root: u32) -> Result<Vec<(i32, i32, i32, i32)>> {
        let tree = conn.query_tree(root).map_err(lost)?.reply().map_err(lost)?;
        let Some(at) = tree.children.iter().position(|&w| w == self.frame) else { return Ok(Vec::new()) };
        let asked: Vec<_> = tree.children[at + 1..]
            .iter()
            .map(|&w| (w, conn.get_window_attributes(w), conn.get_geometry(w), conn.query_tree(w)))
            .collect();
        let ours = |w: u32| w & !self.owner_mask == self.owner;
        let mut found = Vec::new();
        for (window, attributes, geometry, tree) in asked {
            let (Ok(attributes), Ok(geometry), Ok(tree)) = (attributes, geometry, tree) else { continue };
            let (Ok(attributes), Ok(geometry), Ok(tree)) = (attributes.reply(), geometry.reply(), tree.reply()) else {
                continue;
            };
            // A dialog sits in a frame of the window manager's.
            if attributes.map_state == MapState::VIEWABLE && (ours(window) || tree.children.iter().any(|&c| ours(c))) {
                let border = geometry.border_width as i32;
                let size = (geometry.width as i32 + 2 * border, geometry.height as i32 + 2 * border);
                found.push((geometry.x as i32, geometry.y as i32, size.0, size.1));
            }
        }
        Ok(found)
    }
}

/// An atom that exists already.
fn atom(conn: &RustConnection, name: &[u8]) -> Option<u32> {
    let atom = conn.intern_atom(true, name).ok()?.reply().ok()?.atom;
    (atom != 0).then_some(atom)
}

/// The application's window inside a window manager's frame: the one with
/// `WM_STATE`.
fn managed_inside(conn: &RustConnection, frame: u32, depth: u32) -> Option<u32> {
    let state = atom(conn, b"WM_STATE")?;
    let has_state = |w: u32| {
        conn.get_property(false, w, state, AtomEnum::ANY, 0, 0).ok().and_then(|c| c.reply().ok()).is_some_and(|r| r.type_ != 0)
    };
    if has_state(frame) || depth == 0 {
        return None;
    }
    let children = conn.query_tree(frame).ok()?.reply().ok()?.children;
    children.iter().rev().find(|&&c| has_state(c)).copied().or_else(|| {
        children.iter().rev().find_map(|&c| managed_inside(conn, c, depth - 1))
    })
}

impl XScreen {
    fn open(source: Source, area: Option<(u32, u32, u32, u32)>, cursor: bool, options: WindowOptions) -> Result<Self> {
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
                let tracked = Tracked::open(&conn, root, id, options)?;
                let crop = tracked.place(&conn, root)?.crop;
                let size = (crop.2.clamp(2, u16::MAX as i32) as u16, crop.3.clamp(2, u16::MAX as i32) as u16);
                ((0, 0, size.0, size.1), Some(tracked))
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
        let picture = if window.is_some() { vec![0; len] } else { Vec::new() };
        Ok(Self {
            conn,
            root,
            screen: (whole.2, whole.3),
            segment,
            map: map.cast(),
            len,
            rect,
            bounds,
            window,
            picture,
            cursor,
            source,
            options,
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
        if self.window.is_some() {
            let origin = self.grab_window()?;
            return Ok((&self.picture, origin));
        }
        let (x, y, width, height) = self.rect;
        self.conn
            .shm_get_image(self.root, x, y, width, height, !0, ImageFormat::Z_PIXMAP.into(), self.segment, 0)
            .map_err(|e| failed("Capturing the screen")(&e))?
            .reply()
            .map_err(|e| failed("Capturing the screen")(&e))?;
        // SAFETY: The server has written the image into the mapping.
        Ok((unsafe { std::slice::from_raw_parts(self.map, self.len) }, (x as i32, y as i32)))
    }

    /// Grabs the window into `picture`, black where it reaches past what can
    /// be read, and returns where the picture starts on the root window. A
    /// window that can't be read for now, such as a minimized one, keeps its
    /// last picture.
    fn grab_window(&mut self) -> Result<(i32, i32)> {
        let Some(window) = &self.window else { return Ok((0, 0)) };
        let place = window.place(&self.conn, self.root)?;
        let (width, height) = (self.rect.2 as i32, self.rect.3 as i32);
        // The recorded part, in the frame's coordinates.
        let want = (place.crop.0 + self.rect.0 as i32, place.crop.1 + self.rect.1 as i32, width, height);
        let origin = (place.origin.0 + want.0, place.origin.1 + want.1);
        let screen = (-place.origin.0, -place.origin.1, self.screen.0 as i32, self.screen.1 as i32);
        let readable = if window.composite { (0, 0, place.size.0, place.size.1) } else { screen };
        let got = overlap(want, readable);
        let stride = width as usize * 4;
        let paste = |picture: &mut [u8], pixels: &[u8], (x, y, w, h): (i32, i32, i32, i32)| {
            let (row, skip) = (w as usize * 4, (x - want.0) as usize * 4);
            for line in 0..h as usize {
                let at = ((y - want.1) as usize + line) * stride + skip;
                picture[at..at + row].copy_from_slice(&pixels[line * row..(line + 1) * row]);
            }
        };
        if got != Some(want) {
            self.picture.fill(0);
        }
        if let Some((x, y, w, h)) = got {
            let format = ImageFormat::Z_PIXMAP.into();
            let grabbed = if window.composite {
                let pixmap = self.conn.generate_id().map_err(lost)?;
                self.conn.composite_name_window_pixmap(window.frame, pixmap).map_err(lost)?.ignore_error();
                let cookie = self.conn.shm_get_image(pixmap, x as i16, y as i16, w as u16, h as u16, !0, format, self.segment, 0);
                let grabbed = cookie.map_err(lost)?.reply().is_ok();
                self.conn.free_pixmap(pixmap).map_err(lost)?.ignore_error();
                grabbed
            } else {
                let (x, y) = (place.origin.0 + x, place.origin.1 + y);
                let cookie = self.conn.shm_get_image(self.root, x as i16, y as i16, w as u16, h as u16, !0, format, self.segment, 0);
                cookie.map_err(|e| failed("Capturing the screen")(&e))?.reply().map_err(|e| failed("Capturing the screen")(&e))?;
                true
            };
            if !grabbed {
                return Ok(origin);
            }
            // SAFETY: The server has written the image into the mapping.
            let pixels = unsafe { std::slice::from_raw_parts(self.map, w as usize * h as usize * 4) };
            paste(&mut self.picture, pixels, (x, y, w, h));
        }
        if window.secondary {
            // Over the window, from the screen as shown.
            for (x, y, w, h) in window.above(&self.conn, self.root)? {
                let on_frame = (x - place.origin.0, y - place.origin.1, w, h);
                let Some(part) = overlap(on_frame, want).and_then(|r| overlap(r, screen)) else { continue };
                let (x, y) = (place.origin.0 + part.0, place.origin.1 + part.1);
                let reply = self
                    .conn
                    .get_image(ImageFormat::Z_PIXMAP, self.root, x as i16, y as i16, part.2 as u16, part.3 as u16, !0)
                    .map_err(|e| failed("Capturing the screen")(&e))?
                    .reply();
                if let Ok(image) = reply
                    && image.data.len() >= part.2 as usize * part.3 as usize * 4
                {
                    paste(&mut self.picture, &image.data, part);
                }
            }
        }
        Ok(origin)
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

#[cfg(test)]
pub(crate) mod tests {
    use std::time::Duration;

    use x11rb::protocol::xproto::{CreateWindowAux, WindowClass};

    use super::*;

    /// A connection, once the server is back from a reset after its last
    /// client left.
    pub(crate) fn connect() -> RustConnection {
        for _ in 0..50 {
            if let Ok((conn, _)) = x11rb::connect(None) {
                return conn;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        x11rb::connect(None).unwrap().0
    }

    /// Shows a window of one colour at `rect` on the root window.
    fn show(conn: &RustConnection, (x, y, width, height): (i16, i16, u16, u16), colour: u32, popup: bool) -> u32 {
        let root = conn.setup().roots[0].root;
        let id = conn.generate_id().unwrap();
        let aux = CreateWindowAux::new().background_pixel(colour).override_redirect(popup as u32);
        conn.create_window(0, id, root, x, y, width, height, 0, WindowClass::INPUT_OUTPUT, 0, &aux).unwrap();
        conn.map_window(id).unwrap();
        conn.flush().unwrap();
        // Time for a window manager to frame it.
        std::thread::sleep(Duration::from_millis(700));
        id
    }

    /// The top-level window around `id` and its size with the border.
    fn frame_of(conn: &RustConnection, id: u32) -> (u32, (u32, u32)) {
        let root = conn.setup().roots[0].root;
        let mut frame = id;
        loop {
            let parent = conn.query_tree(frame).unwrap().reply().unwrap().parent;
            if parent == root {
                break;
            }
            frame = parent;
        }
        let g = conn.get_geometry(frame).unwrap().reply().unwrap();
        let border = g.border_width as u32;
        (frame, (g.width as u32 + 2 * border, g.height as u32 + 2 * border))
    }

    /// The colour at `(x, y)` of a grab `width` wide: 0 blue, 1 green, 2 red.
    fn colour(pixels: &[u8], width: u32, (x, y): (i32, i32)) -> usize {
        let at = (y as usize * width as usize + x as usize) * 4;
        (0..3).max_by_key(|&c| pixels[at + c]).unwrap()
    }

    fn open(id: u32, client_area: bool, secondary: bool) -> XScreen {
        XScreen::open(Source::Window(id), None, false, WindowOptions { client_area, secondary }).unwrap()
    }

    /// The client area is the application's window, the whole window its frame.
    #[test]
    #[ignore = "needs an X display"]
    fn records_a_window_with_or_without_its_frame() {
        let conn = connect();
        let id = show(&conn, (100, 100, 320, 240), 0x00ff00, false);
        let (frame, frame_size) = frame_of(&conn, id);
        eprintln!("window {id:#x} in frame {frame:#x} of {frame_size:?}");

        let mut client = open(id, true, false);
        assert_eq!(client.size(), (320, 240));
        let (pixels, _) = client.grab().unwrap();
        assert!(pixels.as_chunks::<4>().0.iter().all(|p| p[..3] == [0, 255, 0]), "all green");

        let mut whole = open(id, false, false);
        assert_eq!(whole.size(), frame_size);
        whole.grab().unwrap();
        // The frame's id finds the window inside.
        assert_eq!(open(frame, true, false).size(), (320, 240));
    }

    /// Pop-ups of the same X client show with secondary windows on, other
    /// clients' windows over it never.
    #[test]
    #[ignore = "needs an X display"]
    fn records_pop_ups_of_the_same_client_only_when_asked() {
        let (conn, other) = (connect(), connect());
        let root = conn.setup().roots[0].root;
        let id = show(&conn, (100, 100, 320, 240), 0x00ff00, false);
        let at = conn.translate_coordinates(id, root, 0, 0).unwrap().reply().unwrap();
        let (x, y) = (at.dst_x, at.dst_y);
        // Another client's blue window over the right half, a red pop-up of ours over the top left.
        show(&other, (x + 160, y, 160, 240), 0x0000ff, true);
        show(&conn, (x + 20, y + 20, 80, 60), 0xff0000, true);
        let (popup, right) = ((60, 50), (240, 120));

        let mut without = open(id, true, false);
        let (pixels, origin) = without.grab().unwrap();
        assert_eq!(origin, (x as i32, y as i32));
        assert_eq!((colour(pixels, 320, popup), colour(pixels, 320, right)), (1, 1));

        let mut with = open(id, true, true);
        let (pixels, _) = with.grab().unwrap();
        assert_eq!((colour(pixels, 320, popup), colour(pixels, 320, right)), (2, 1));
        conn.unmap_window(id).unwrap();
        conn.flush().unwrap();
    }
}
