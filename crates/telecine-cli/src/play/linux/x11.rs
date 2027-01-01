//! The X11 window (XWayland too): keys, the mouse, full screen and files
//! dropped on it through XDND.

use std::os::fd::AsRawFd;
use std::time::{Duration, Instant};

use x11rb::connection::Connection;
use x11rb::protocol::xproto::{
    AtomEnum, ClientMessageEvent, ConfigureWindowAux, ConnectionExt as _, CreateWindowAux, EventMask, KeyButMask, PropMode,
    StackMode, WindowClass,
};
use x11rb::protocol::Event;
use x11rb::rust_connection::RustConnection;
use x11rb::wrapper::ConnectionExt as _;

use super::super::{Command, Key};
use super::{first_path, key, window_size, DOUBLE_CLICK};
use crate::Result;

x11rb::atom_manager! {
    Atoms: AtomsCookie {
        WM_PROTOCOLS,
        WM_DELETE_WINDOW,
        _NET_WM_NAME,
        _NET_WM_STATE,
        _NET_WM_STATE_FULLSCREEN,
        _NET_SUPPORTED,
        UTF8_STRING,
        XdndAware,
        XdndEnter,
        XdndPosition,
        XdndStatus,
        XdndLeave,
        XdndDrop,
        XdndFinished,
        XdndSelection,
        XdndActionCopy,
        XdndTypeList,
        URI_LIST: b"text/uri-list",
        TELECINE_DROP,
    }
}

/// The XDND version spoken.
const XDND_VERSION: u32 = 5;

pub struct Window {
    conn: RustConnection,
    window: u32,
    root: u32,
    screen: (u16, u16),
    atoms: Atoms,
    /// The first keycode, keysyms per keycode, and the keysyms.
    keys: (u8, usize, Vec<u32>),
    size: (u32, u32),
    fullscreen: bool,
    /// The window manager makes windows full screen; without one we do.
    managed: bool,
    /// Where the window was before we made it full screen ourselves.
    restore: Option<(i16, i16, u16, u16)>,
    last_click: Option<u32>,
    /// A drag over the window: its source, and whether it offers file names.
    drag: Option<(u32, bool)>,
    title: String,
}

impl Window {
    pub fn create(picture: (u32, u32), fullscreen: bool) -> Result<Self> {
        let (conn, screen) = x11rb::connect(None).map_err(|e| format!("no X display ({e})"))?;
        let atoms = Atoms::new(&conn)?.reply()?;
        let setup = conn.setup();
        let keys = conn.get_keyboard_mapping(setup.min_keycode, setup.max_keycode - setup.min_keycode + 1)?.reply()?;
        let keys = (setup.min_keycode, keys.keysyms_per_keycode as usize, keys.keysyms);
        let root = &setup.roots[screen];
        let (root, screen, black) = (root.root, (root.width_in_pixels, root.height_in_pixels), root.black_pixel);
        let size = window_size(picture, screen);
        let window = conn.generate_id()?;
        let events = EventMask::KEY_PRESS | EventMask::BUTTON_PRESS | EventMask::STRUCTURE_NOTIFY | EventMask::EXPOSURE;
        let aux = CreateWindowAux::new().background_pixel(black).event_mask(events);
        conn.create_window(
            x11rb::COPY_DEPTH_FROM_PARENT,
            window,
            root,
            0,
            0,
            size.0 as u16,
            size.1 as u16,
            0,
            WindowClass::INPUT_OUTPUT,
            x11rb::COPY_FROM_PARENT,
            &aux,
        )?;
        conn.change_property32(PropMode::REPLACE, window, atoms.WM_PROTOCOLS, AtomEnum::ATOM, &[atoms.WM_DELETE_WINDOW])?;
        conn.change_property32(PropMode::REPLACE, window, atoms.XdndAware, AtomEnum::ATOM, &[XDND_VERSION])?;
        conn.change_property8(PropMode::REPLACE, window, AtomEnum::WM_CLASS, AtomEnum::STRING, b"telecine\0telecine\0")?;
        let supported = conn.get_property(false, root, atoms._NET_SUPPORTED, AtomEnum::ATOM, 0, 4096)?.reply()?;
        let managed = supported.value32().is_some_and(|mut v| v.any(|a| a == atoms._NET_WM_STATE_FULLSCREEN));
        let mut this = Self {
            conn,
            window,
            root,
            screen,
            atoms,
            keys,
            size,
            fullscreen: false,
            managed,
            restore: None,
            last_click: None,
            drag: None,
            title: String::new(),
        };
        if fullscreen && managed {
            // A window not yet shown gets the state as a property.
            this.conn.change_property32(PropMode::REPLACE, window, atoms._NET_WM_STATE, AtomEnum::ATOM, &[atoms._NET_WM_STATE_FULLSCREEN])?;
            this.fullscreen = true;
        }
        this.conn.map_window(window)?;
        if fullscreen && !managed {
            this.toggle_fullscreen();
        }
        this.conn.flush()?;
        Ok(this)
    }

    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    pub fn target(&self) -> u32 {
        self.window
    }

    pub fn poll(&mut self, timeout: Duration) -> Vec<Command> {
        let deadline = Instant::now() + timeout;
        let mut commands = Vec::new();
        loop {
            loop {
                match self.conn.poll_for_event() {
                    Ok(Some(event)) => self.handle(event, &mut commands),
                    Ok(None) => break,
                    // The X server went away.
                    Err(_) => return vec![Command::Quit],
                }
            }
            let _ = self.conn.flush();
            let left = deadline.saturating_duration_since(Instant::now());
            if !commands.is_empty() || left.is_zero() {
                return commands;
            }
            let mut fd = libc::pollfd { fd: self.conn.stream().as_raw_fd(), events: libc::POLLIN, revents: 0 };
            // SAFETY: One valid pollfd for the connection's socket.
            unsafe { libc::poll(&mut fd, 1, left.as_millis().max(1) as i32) };
        }
    }

    pub fn set_title(&mut self, title: &str) {
        if title == self.title {
            return;
        }
        title.clone_into(&mut self.title);
        let latin: Vec<u8> = title.chars().map(|c| if (c as u32) < 0x100 { c as u8 } else { b'?' }).collect();
        let _ = self.conn.change_property8(PropMode::REPLACE, self.window, self.atoms._NET_WM_NAME, self.atoms.UTF8_STRING, title.as_bytes());
        let _ = self.conn.change_property8(PropMode::REPLACE, self.window, AtomEnum::WM_NAME, AtomEnum::STRING, &latin);
        let _ = self.conn.flush();
    }

    pub fn toggle_fullscreen(&mut self) {
        self.fullscreen = !self.fullscreen;
        if self.managed {
            let atoms = &self.atoms;
            // Add or remove, from a normal application.
            let data = [u32::from(self.fullscreen), atoms._NET_WM_STATE_FULLSCREEN, 0, 1, 0];
            let event = ClientMessageEvent::new(32, self.window, atoms._NET_WM_STATE, data);
            let mask = EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY;
            let _ = self.conn.send_event(false, self.root, mask, event);
        } else if self.fullscreen {
            let place = self.conn.get_geometry(self.window).ok().and_then(|c| c.reply().ok());
            let at = self.conn.translate_coordinates(self.window, self.root, 0, 0).ok().and_then(|c| c.reply().ok());
            if let (Some(place), Some(at)) = (place, at) {
                self.restore = Some((at.dst_x, at.dst_y, place.width, place.height));
            }
            let aux = ConfigureWindowAux::new()
                .x(0)
                .y(0)
                .width(self.screen.0 as u32)
                .height(self.screen.1 as u32)
                .stack_mode(StackMode::ABOVE);
            let _ = self.conn.configure_window(self.window, &aux);
        } else if let Some((x, y, w, h)) = self.restore.take() {
            let aux = ConfigureWindowAux::new().x(x as i32).y(y as i32).width(w as u32).height(h as u32);
            let _ = self.conn.configure_window(self.window, &aux);
        }
        let _ = self.conn.flush();
    }

    pub fn fullscreen(&self) -> bool {
        self.fullscreen
    }

    pub fn fit(&mut self, picture: (u32, u32)) {
        if self.fullscreen {
            return;
        }
        let (w, h) = window_size(picture, self.screen);
        let _ = self.conn.configure_window(self.window, &ConfigureWindowAux::new().width(w).height(h));
        let _ = self.conn.flush();
    }

    pub fn close(&mut self) {
        let _ = self.conn.destroy_window(self.window);
        let _ = self.conn.flush();
    }

    fn handle(&mut self, event: Event, commands: &mut Vec<Command>) {
        match event {
            Event::KeyPress(e) => {
                let shift = e.state.contains(KeyButMask::SHIFT);
                if let Some(command) = key(self.keysym(e.detail, shift)).and_then(Key::command) {
                    commands.push(command);
                }
            }
            Event::ButtonPress(e) => match e.detail {
                4 => commands.push(Command::Volume(5)),
                5 => commands.push(Command::Volume(-5)),
                1 => {
                    if self.last_click.take().is_some_and(|t| e.time.wrapping_sub(t) < DOUBLE_CLICK) {
                        commands.push(Command::Fullscreen);
                    } else {
                        self.last_click = Some(e.time);
                    }
                }
                _ => {}
            },
            Event::ConfigureNotify(e) if e.window == self.window => {
                let size = (e.width as u32, e.height as u32);
                if size != self.size && size.0 > 0 && size.1 > 0 {
                    self.size = size;
                    commands.push(Command::Size(size.0, size.1));
                }
            }
            Event::Expose(e) if e.count == 0 => commands.push(Command::Redraw),
            Event::ClientMessage(e) => self.message(&e, commands),
            Event::SelectionNotify(e) if e.requestor == self.window => {
                let Some((source, _)) = self.drag.take() else { return };
                let mut accepted = false;
                if e.property == self.atoms.TELECINE_DROP {
                    let list = self.conn.get_property(true, self.window, e.property, AtomEnum::ANY, 0, 1 << 20).ok().and_then(|c| c.reply().ok());
                    if let Some(path) = list.and_then(|l| first_path(&l.value)) {
                        commands.push(Command::Open(path));
                        accepted = true;
                    }
                }
                self.finish_drop(source, accepted);
            }
            _ => {}
        }
    }

    /// The window manager's and drag and drop's messages.
    fn message(&mut self, e: &ClientMessageEvent, commands: &mut Vec<Command>) {
        let atoms = self.atoms;
        let data = e.data.as_data32();
        if e.type_ == atoms.WM_PROTOCOLS && data[0] == atoms.WM_DELETE_WINDOW {
            commands.push(Command::Quit);
        } else if e.type_ == atoms.XdndEnter {
            let source = data[0];
            let files = if data[1] & 1 != 0 {
                // More than three types: the source lists them.
                self.conn
                    .get_property(false, source, atoms.XdndTypeList, AtomEnum::ATOM, 0, 1024)
                    .ok()
                    .and_then(|c| c.reply().ok())
                    .and_then(|r| r.value32().map(|mut v| v.any(|a| a == atoms.URI_LIST)))
                    .unwrap_or(false)
            } else {
                data[2..5].contains(&atoms.URI_LIST)
            };
            self.drag = Some((source, files));
        } else if e.type_ == atoms.XdndPosition {
            let files = self.drag.is_some_and(|d| d.0 == data[0] && d.1);
            let action = if files { atoms.XdndActionCopy } else { 0 };
            self.send(data[0], atoms.XdndStatus, [self.window, u32::from(files), 0, 0, action]);
        } else if e.type_ == atoms.XdndLeave {
            self.drag = None;
        } else if e.type_ == atoms.XdndDrop {
            match self.drag {
                Some((source, true)) if source == data[0] => {
                    let _ = self.conn.convert_selection(self.window, atoms.XdndSelection, atoms.URI_LIST, atoms.TELECINE_DROP, data[2]);
                }
                _ => {
                    self.drag = None;
                    self.finish_drop(data[0], false);
                }
            }
        }
    }

    fn finish_drop(&self, source: u32, accepted: bool) {
        let action = if accepted { self.atoms.XdndActionCopy } else { 0 };
        self.send(source, self.atoms.XdndFinished, [self.window, u32::from(accepted), action, 0, 0]);
    }

    fn send(&self, to: u32, kind: u32, data: [u32; 5]) {
        let event = ClientMessageEvent::new(32, to, kind, data);
        let _ = self.conn.send_event(false, to, EventMask::NO_EVENT, event);
        let _ = self.conn.flush();
    }

    /// The keysym of a keycode, shifted or not.
    fn keysym(&self, code: u8, shift: bool) -> u32 {
        let (first, per, keysyms) = &self.keys;
        let at = (code.wrapping_sub(*first)) as usize * per;
        let get = |i: usize| if i < *per { keysyms.get(at + i).copied().unwrap_or(0) } else { 0 };
        match get(1) {
            shifted if shift && shifted != 0 => shifted,
            _ => get(0),
        }
    }
}
