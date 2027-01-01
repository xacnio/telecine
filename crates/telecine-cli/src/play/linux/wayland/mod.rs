//! The window under Wayland: an xdg-shell toplevel drawn in with shared
//! memory buffers, which the compositor scales through a viewport where it
//! has one, fractional scales included. It asks for the compositor's
//! decorations; without them it has none, moves by dragging and resizes from
//! its edges. Keys go through the compositor's keymap, and a file dropped on
//! the window opens.

use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::{
    wl_buffer, wl_compositor, wl_data_device, wl_data_device_manager, wl_data_offer, wl_keyboard, wl_output, wl_pointer,
    wl_registry, wl_seat, wl_shm, wl_shm_pool, wl_surface,
};
use wayland_client::backend::WaylandError;
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum};
use wayland_protocols::wp::cursor_shape::v1::client::{wp_cursor_shape_device_v1, wp_cursor_shape_manager_v1};
use wayland_protocols::wp::fractional_scale::v1::client::{wp_fractional_scale_manager_v1, wp_fractional_scale_v1};
use wayland_protocols::wp::viewporter::client::{wp_viewport, wp_viewporter};
use wayland_protocols::xdg::decoration::zv1::client::{zxdg_decoration_manager_v1, zxdg_toplevel_decoration_v1};
use wayland_protocols::xdg::shell::client::{xdg_surface, xdg_toplevel, xdg_wm_base};

use super::super::video::fit;
use super::super::{Command, Key, Shared};
use super::{first_path, key, window_size, DOUBLE_CLICK};
use crate::Result;

mod keyboard;
mod paint;

pub use paint::Painter;

use keyboard::Keys;

/// How long the compositor has to configure a new window.
const CONFIGURE: Duration = Duration::from_secs(5);
/// How far in from the edge a press resizes a window without decorations.
const EDGE: f64 = 8.0;
/// How long a dropped file's name may take to arrive.
const DROP: Duration = Duration::from_secs(2);
const URI_LIST: &str = "text/uri-list";
const BTN_LEFT: u32 = 0x110;

/// What the picture's thread draws with.
pub struct Target {
    conn: Connection,
    shm: wl_shm::WlShm,
    surface: Arc<Surface>,
}

struct Surface {
    surface: wl_surface::WlSurface,
    viewport: Option<wp_viewport::WpViewport>,
    /// Its lock also keeps the requests of one commit together.
    geometry: Mutex<Geometry>,
}

struct Geometry {
    /// In the compositor's units.
    logical: (u32, u32),
    /// In 120ths; whole numbers without a viewport.
    scale: u32,
    closed: bool,
}

pub struct Window {
    queue: EventQueue<State>,
    state: State,
}

#[derive(Default)]
struct Output {
    scale: i32,
    /// The current mode, in pixels.
    mode: (i32, i32),
}

/// What is known of a dragged offer.
#[derive(Default)]
struct Offer {
    files: AtomicBool,
    /// The action the compositor chose.
    action: AtomicU32,
}

struct State {
    conn: Connection,
    shm: wl_shm::WlShm,
    surface: Arc<Surface>,
    xdg_surface: xdg_surface::XdgSurface,
    toplevel: xdg_toplevel::XdgToplevel,
    _decoration: Option<zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1>,
    seat: Option<wl_seat::WlSeat>,
    keyboard: Option<wl_keyboard::WlKeyboard>,
    pointer: Option<wl_pointer::WlPointer>,
    cursor_shapes: Option<wp_cursor_shape_manager_v1::WpCursorShapeManagerV1>,
    cursor: Option<wp_cursor_shape_device_v1::WpCursorShapeDeviceV1>,
    _data_device: Option<wl_data_device::WlDataDevice>,
    drag: Option<wl_data_offer::WlDataOffer>,
    outputs: Vec<(wl_output::WlOutput, Output)>,
    entered: Vec<wl_output::WlOutput>,
    /// From the fractional scale, in 120ths.
    fractional: Option<u32>,
    preferred: Option<i32>,
    /// The size chosen while the window floats, in the compositor's units.
    size: (u32, u32),
    /// The last configure's size; 0 leaves it to us.
    configured: (u32, u32),
    fullscreen: bool,
    /// Maximized or tiled: the compositor sets the size.
    fixed: bool,
    decorated: bool,
    /// A configure to acknowledge.
    serial: Option<u32>,
    /// No picture draws, so the window draws black itself.
    black: bool,
    repaint: bool,
    black_buffer: Option<(wl_buffer::WlBuffer, (u32, u32))>,
    commands: Vec<Command>,
    keys: Keys,
    /// The key repeat's interval (none when zero) and delay.
    repeat: (Duration, Duration),
    /// The key held, and when it repeats.
    held: Option<(u32, Instant)>,
    pointer_at: (f64, f64),
    last_click: Option<u32>,
    /// Wheel steps and smooth scrolling not yet used.
    scroll: (i32, f64),
    title: String,
    /// The first output's size, in the compositor's units.
    screen: (u16, u16),
}

impl Window {
    pub fn create(picture: (u32, u32), fullscreen: bool) -> Result<Self> {
        let conn = Connection::connect_to_env()?;
        let (globals, mut queue) = registry_queue_init::<State>(&conn)?;
        let qh = queue.handle();
        let compositor: wl_compositor::WlCompositor = globals.bind(&qh, 4..=6, ())?;
        let shm: wl_shm::WlShm = globals.bind(&qh, 1..=1, ())?;
        let seat: Option<wl_seat::WlSeat> = globals.bind(&qh, 1..=7, ()).ok();
        let viewporter: Option<wp_viewporter::WpViewporter> = globals.bind(&qh, 1..=1, ()).ok();
        let fractional: Option<wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1> =
            globals.bind(&qh, 1..=1, ()).ok();
        let decorations: Option<zxdg_decoration_manager_v1::ZxdgDecorationManagerV1> = globals.bind(&qh, 1..=1, ()).ok();
        let data: Option<wl_data_device_manager::WlDataDeviceManager> = globals.bind(&qh, 1..=3, ()).ok();
        let cursor_shapes = globals.bind(&qh, 1..=1, ()).ok();
        let wm_base: xdg_wm_base::XdgWmBase = globals.bind(&qh, 1..=5, ())?;
        let outputs = globals.contents().clone_list().into_iter().filter(|g| g.interface == "wl_output");
        let bind = |g: wayland_client::globals::Global| globals.registry().bind(g.name, g.version.min(4), &qh, ());
        let outputs = outputs.map(|g| (bind(g), Output::default())).collect();

        let surface = compositor.create_surface(&qh, ());
        let viewport = viewporter.as_ref().map(|v| v.get_viewport(&surface, &qh, ()));
        if viewport.is_some()
            && let Some(fractional) = &fractional
        {
            fractional.get_fractional_scale(&surface, &qh, ());
        }
        let xdg_surface = wm_base.get_xdg_surface(&surface, &qh, ());
        let toplevel = xdg_surface.get_toplevel(&qh, ());
        toplevel.set_title("telecine".into());
        toplevel.set_app_id("telecine".into());
        let decoration = decorations.as_ref().map(|d| d.get_toplevel_decoration(&toplevel, &qh, ()));
        if let Some(decoration) = &decoration {
            decoration.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
        }
        let data_device = data.as_ref().zip(seat.as_ref()).map(|(data, seat)| data.get_data_device(seat, &qh, ()));
        let geometry = Mutex::new(Geometry { logical: (1, 1), scale: 120, closed: false });
        let mut state = State {
            conn: conn.clone(),
            shm,
            surface: Arc::new(Surface { surface, viewport, geometry }),
            xdg_surface,
            toplevel,
            _decoration: decoration,
            seat,
            keyboard: None,
            pointer: None,
            cursor_shapes,
            cursor: None,
            _data_device: data_device,
            drag: None,
            outputs,
            entered: Vec::new(),
            fractional: None,
            preferred: None,
            size: (1, 1),
            configured: (0, 0),
            fullscreen: false,
            fixed: false,
            decorated: false,
            serial: None,
            black: true,
            repaint: false,
            black_buffer: None,
            commands: Vec::new(),
            keys: Keys::new(),
            repeat: (Duration::from_millis(40), Duration::from_millis(600)),
            held: None,
            pointer_at: (0.0, 0.0),
            last_click: None,
            scroll: (0, 0.0),
            title: String::new(),
            screen: (1920, 1080),
        };
        // The outputs' sizes and the seat's devices.
        queue.roundtrip(&mut state)?;
        if let Some((_, output)) = state.outputs.iter().find(|(_, o)| o.mode.0 > 0 && o.mode.1 > 0) {
            let scale = output.scale.max(1);
            let side = |pixels: i32| (pixels / scale).min(u16::MAX as i32) as u16;
            state.screen = (side(output.mode.0), side(output.mode.1));
        }
        state.size = window_size(picture, state.screen);
        if fullscreen {
            state.toplevel.set_fullscreen(None);
            state.fullscreen = true;
        }
        state.surface.surface.commit();
        let deadline = Instant::now() + CONFIGURE;
        while state.serial.is_none() {
            queue.dispatch_pending(&mut state)?;
            let left = deadline.saturating_duration_since(Instant::now());
            if state.serial.is_some() {
                break;
            }
            if left.is_zero() || state.commands.contains(&Command::Quit) {
                return Err("the compositor didn't show the window".into());
            }
            wait(&queue, left)?;
        }
        state.apply(&qh);
        queue.flush()?;
        Ok(Self { queue, state })
    }

    /// Draws black while no picture does.
    pub fn attach(&mut self, shared: &Arc<Shared>) {
        self.state.black = !shared.has_video();
        self.state.repaint = self.state.black;
        self.state.apply(&self.queue.handle());
        let _ = self.queue.flush();
    }

    pub fn size(&self) -> (u32, u32) {
        let geometry = self.state.surface.geometry.lock().unwrap();
        device(geometry.logical, geometry.scale)
    }

    pub fn target(&self) -> Target {
        Target { conn: self.state.conn.clone(), shm: self.state.shm.clone(), surface: self.state.surface.clone() }
    }

    pub fn poll(&mut self, timeout: Duration) -> Vec<Command> {
        let deadline = Instant::now() + timeout;
        let qh = self.queue.handle();
        loop {
            if let Err(e) = self.queue.dispatch_pending(&mut self.state) {
                eprintln!("telecine: Wayland: {e}");
                return vec![Command::Quit];
            }
            self.state.apply(&qh);
            let now = Instant::now();
            self.state.repeat_keys(now);
            let mut left = deadline.saturating_duration_since(now);
            if !self.state.commands.is_empty() || left.is_zero() {
                let _ = self.queue.flush();
                return std::mem::take(&mut self.state.commands);
            }
            if let Some((_, at)) = self.state.held {
                left = left.min(at.saturating_duration_since(now));
            }
            if let Err(e) = wait(&self.queue, left) {
                eprintln!("telecine: {e}");
                return vec![Command::Quit];
            }
        }
    }

    pub fn set_title(&mut self, title: &str) {
        if title != self.state.title {
            title.clone_into(&mut self.state.title);
            self.state.toplevel.set_title(title.into());
            let _ = self.queue.flush();
        }
    }

    pub fn toggle_fullscreen(&mut self) {
        match self.state.fullscreen {
            true => self.state.toplevel.unset_fullscreen(),
            false => self.state.toplevel.set_fullscreen(None),
        }
        self.state.fullscreen = !self.state.fullscreen;
        let _ = self.queue.flush();
    }

    pub fn fullscreen(&self) -> bool {
        self.state.fullscreen
    }

    pub fn fit(&mut self, picture: (u32, u32)) {
        if self.state.fullscreen || self.state.fixed {
            return;
        }
        self.state.size = window_size(picture, self.state.screen);
        self.state.apply(&self.queue.handle());
        let _ = self.queue.flush();
    }

    pub fn close(&mut self) {
        let surface = &self.state.surface;
        let mut geometry = surface.geometry.lock().unwrap();
        geometry.closed = true;
        surface.surface.attach(None, 0, 0);
        surface.surface.commit();
        drop(geometry);
        let _ = self.queue.flush();
    }
}

impl State {
    fn logical(&self) -> (u32, u32) {
        match self.configured {
            (w, h) if w > 0 && h > 0 => (w, h),
            _ => self.size,
        }
    }

    /// The scale in 120ths: the fractional one with a viewport, else the
    /// whole one the compositor prefers, else that of the outputs the window
    /// is on.
    fn scale(&self) -> u32 {
        if self.surface.viewport.is_some()
            && let Some(scale) = self.fractional
        {
            return scale.clamp(60, 120 * 8);
        }
        let on = |(output, _): &&(wl_output::WlOutput, Output)| self.entered.contains(output);
        let outputs = || self.outputs.iter().filter(on).map(|(_, o)| o.scale).max();
        self.preferred.or_else(outputs).unwrap_or(1).clamp(1, 8) as u32 * 120
    }

    /// Takes a new size or scale, acknowledges a configure, and draws black
    /// when no picture does.
    fn apply(&mut self, qh: &QueueHandle<Self>) {
        let (logical, scale) = (self.logical(), self.scale());
        let surface = self.surface.clone();
        let mut geometry = surface.geometry.lock().unwrap();
        let changed = (geometry.logical, geometry.scale) != (logical, scale);
        if !changed && self.serial.is_none() && !self.repaint {
            return;
        }
        if changed {
            (geometry.logical, geometry.scale) = (logical, scale);
            let (w, h) = device(logical, scale);
            self.commands.push(Command::Size(w, h));
        }
        if geometry.closed {
            return;
        }
        if let Some(serial) = self.serial.take() {
            self.xdg_surface.ack_configure(serial);
        }
        if self.black || self.repaint {
            let size = if surface.viewport.is_some() { (1, 1) } else { buffer_size(logical, scale, (1, 1), false) };
            if self.black_buffer.as_ref().is_none_or(|b| b.1 != size) {
                match memfd(size.0 as usize * size.1 as usize * 4) {
                    Ok(fd) => {
                        if let Some((old, _)) = self.black_buffer.take() {
                            old.destroy();
                        }
                        self.black_buffer = Some((paint::create(&self.shm, qh, &fd, size, ()), size));
                    }
                    Err(e) => eprintln!("telecine: {e}"),
                }
            }
            if let Some((buffer, size)) = &self.black_buffer {
                surface.surface.attach(Some(buffer), 0, 0);
                surface.surface.damage_buffer(0, 0, size.0 as i32, size.1 as i32);
                if surface.viewport.is_none() {
                    surface.surface.set_buffer_scale((scale / 120) as i32);
                }
            }
            self.repaint = false;
        }
        if let Some(viewport) = &surface.viewport {
            viewport.set_destination(logical.0 as i32, logical.1 as i32);
        }
        surface.surface.commit();
    }

    fn press(&mut self, code: u32) {
        if let Some(command) = key(self.keys.keysym(code)).and_then(Key::command) {
            self.commands.push(command);
        }
    }

    /// Presses a held key again when it repeats.
    fn repeat_keys(&mut self, now: Instant) {
        let Some((code, at)) = self.held else { return };
        if now < at {
            return;
        }
        self.press(code);
        // Late wakeups don't make up for the repeats missed.
        self.held = Some((code, (at + self.repeat.0).max(now)));
    }

    /// Volume steps from the wheel, or from smooth scrolling.
    fn scrolled(&mut self) {
        let steps = match self.scroll {
            (0, smooth) => {
                let steps = (smooth / 10.0).trunc();
                self.scroll.1 -= steps * 10.0;
                steps as i32
            }
            (steps, _) => {
                self.scroll = (0, 0.0);
                steps
            }
        };
        if steps != 0 {
            // Down turns it down.
            self.commands.push(Command::Volume(-5 * steps));
        }
    }

    fn dropped(&mut self, conn: &Connection, offer: wl_data_offer::WlDataOffer) {
        let data = offer.data::<Offer>();
        let files = data.is_some_and(|d| d.files.load(Ordering::SeqCst));
        let mut accepted = false;
        if files && let Some(path) = receive(conn, &offer).and_then(|list| first_path(&list)) {
            self.commands.push(Command::Open(path));
            accepted = true;
        }
        if accepted && offer.version() >= 3 && data.is_some_and(|d| d.action.load(Ordering::SeqCst) != 0) {
            offer.finish();
        }
        offer.destroy();
    }
}

/// The window's size in pixels.
fn device(logical: (u32, u32), scale: u32) -> (u32, u32) {
    let side = |l: u32| ((l as u64 * scale as u64 + 60) / 120).max(1) as u32;
    (side(logical.0), side(logical.1))
}

/// The buffer for a window `logical` big at `scale` showing `picture`: the
/// window's pixels, or with a viewport no more than the picture needs, the
/// compositor scaling it up.
fn buffer_size(logical: (u32, u32), scale: u32, picture: (u32, u32), viewport: bool) -> (u32, u32) {
    if !viewport {
        let scale = (scale / 120).max(1);
        return (logical.0.max(1) * scale, logical.1.max(1) * scale);
    }
    let (w, h) = device(logical, scale);
    let (_, _, fitted, _) = fit(picture.0, picture.1, w, h);
    if fitted <= picture.0 {
        return (w, h);
    }
    let shrink = |side: u32| (side as u64 * picture.0 as u64 / fitted as u64).max(1) as u32;
    (shrink(w), shrink(h))
}

/// The edge a press at `at` resizes, in a window of `size`.
fn edge(at: (f64, f64), size: (u32, u32)) -> Option<xdg_toplevel::ResizeEdge> {
    use xdg_toplevel::ResizeEdge as E;
    let (left, top) = (at.0 < EDGE, at.1 < EDGE);
    let (right, bottom) = (at.0 >= size.0 as f64 - EDGE, at.1 >= size.1 as f64 - EDGE);
    Some(match (left, right, top, bottom) {
        (true, _, true, _) => E::TopLeft,
        (_, true, true, _) => E::TopRight,
        (true, _, _, true) => E::BottomLeft,
        (_, true, _, true) => E::BottomRight,
        (true, ..) => E::Left,
        (_, true, ..) => E::Right,
        (_, _, true, _) => E::Top,
        (_, _, _, true) => E::Bottom,
        _ => return None,
    })
}

/// A memory file of `len` bytes, zeroed.
fn memfd(len: usize) -> Result<OwnedFd> {
    // SAFETY: A new file descriptor, owned once made.
    let fd = unsafe { libc::memfd_create(c"telecine".as_ptr(), libc::MFD_CLOEXEC) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    // SAFETY: As above.
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    // SAFETY: A file we own.
    if unsafe { libc::ftruncate(fd.as_raw_fd(), len as libc::off_t) } != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(fd)
}

/// Sends what is queued and waits up to `timeout` for the compositor; what
/// it sends goes to the queues it belongs to.
fn wait<D>(queue: &EventQueue<D>, timeout: Duration) -> Result<()> {
    queue.flush()?;
    // Events waiting already: the caller dispatches them.
    let Some(guard) = queue.prepare_read() else { return Ok(()) };
    let mut fd = libc::pollfd { fd: guard.connection_fd().as_raw_fd(), events: libc::POLLIN, revents: 0 };
    // SAFETY: One valid pollfd.
    unsafe { libc::poll(&mut fd, 1, timeout.as_millis().clamp(1, i32::MAX as u128) as i32) };
    if fd.revents == 0 {
        return Ok(());
    }
    match guard.read() {
        Err(WaylandError::Io(e)) if e.kind() == std::io::ErrorKind::WouldBlock => Ok(()),
        Err(e) => Err(format!("the Wayland connection: {e}").into()),
        Ok(_) => Ok(()),
    }
}

/// The offer's `text/uri-list`, read through a pipe.
fn receive(conn: &Connection, offer: &wl_data_offer::WlDataOffer) -> Option<Vec<u8>> {
    let mut fds = [0; 2];
    // SAFETY: Two new file descriptors, owned once made.
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return None;
    }
    // SAFETY: As above.
    let (read, write) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
    offer.receive(URI_LIST.into(), write.as_fd());
    conn.flush().ok()?;
    drop(write);
    let deadline = Instant::now() + DROP;
    let mut list = Vec::new();
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let mut fd = libc::pollfd { fd: read.as_raw_fd(), events: libc::POLLIN, revents: 0 };
        // SAFETY: One valid pollfd.
        if left.is_zero() || unsafe { libc::poll(&mut fd, 1, left.as_millis().max(1) as i32) } <= 0 {
            return None;
        }
        let mut chunk = [0u8; 4096];
        // SAFETY: Reads into a buffer of its length.
        let n = unsafe { libc::read(read.as_raw_fd(), chunk.as_mut_ptr().cast(), chunk.len()) };
        if n <= 0 || list.len() > 1 << 20 {
            return Some(list);
        }
        list.extend_from_slice(&chunk[..n as usize]);
    }
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for State {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) { }
}

impl Dispatch<wl_output::WlOutput, ()> for State {
    fn event(
        state: &mut Self,
        proxy: &wl_output::WlOutput,
        event: wl_output::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        let Some((_, output)) = state.outputs.iter_mut().find(|(o, _)| o == proxy) else { return };
        match event {
            wl_output::Event::Scale { factor } => output.scale = factor,
            wl_output::Event::Mode { flags: WEnum::Value(flags), width, height, .. }
                if flags.contains(wl_output::Mode::Current) =>
            {
                output.mode = (width, height);
            }
            _ => {}
        }
    }
}

impl Dispatch<wl_surface::WlSurface, ()> for State {
    fn event(
        state: &mut Self,
        _: &wl_surface::WlSurface,
        event: wl_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_surface::Event::Enter { output } => state.entered.push(output),
            wl_surface::Event::Leave { output } => state.entered.retain(|o| *o != output),
            wl_surface::Event::PreferredBufferScale { factor } => state.preferred = Some(factor),
            _ => {}
        }
    }
}

impl Dispatch<wp_fractional_scale_v1::WpFractionalScaleV1, ()> for State {
    fn event(
        state: &mut Self,
        _: &wp_fractional_scale_v1::WpFractionalScaleV1,
        event: wp_fractional_scale_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wp_fractional_scale_v1::Event::PreferredScale { scale } = event {
            state.fractional = Some(scale);
        }
    }
}

impl Dispatch<xdg_wm_base::XdgWmBase, ()> for State {
    fn event(
        _: &mut Self,
        proxy: &xdg_wm_base::XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            proxy.pong(serial);
        }
    }
}

impl Dispatch<xdg_surface::XdgSurface, ()> for State {
    fn event(
        state: &mut Self,
        _: &xdg_surface::XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            state.serial = Some(serial);
        }
    }
}

impl Dispatch<xdg_toplevel::XdgToplevel, ()> for State {
    fn event(
        state: &mut Self,
        _: &xdg_toplevel::XdgToplevel,
        event: xdg_toplevel::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            xdg_toplevel::Event::Configure { width, height, states } => {
                let states: Vec<u32> = states.as_chunks::<4>().0.iter().map(|s| u32::from_ne_bytes(*s)).collect();
                let has = |s: xdg_toplevel::State| states.contains(&(s as u32));
                use xdg_toplevel::State as S;
                state.fullscreen = has(S::Fullscreen);
                let fixed = [S::Maximized, S::TiledLeft, S::TiledRight, S::TiledTop, S::TiledBottom];
                state.fixed = fixed.into_iter().any(has);
                state.configured = (width.max(0) as u32, height.max(0) as u32);
                if !state.fullscreen && !state.fixed && width > 0 && height > 0 {
                    state.size = state.configured;
                }
            }
            xdg_toplevel::Event::Close => state.commands.push(Command::Quit),
            _ => {}
        }
    }
}

impl Dispatch<zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1, ()> for State {
    fn event(
        state: &mut Self,
        _: &zxdg_toplevel_decoration_v1::ZxdgToplevelDecorationV1,
        event: zxdg_toplevel_decoration_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let zxdg_toplevel_decoration_v1::Event::Configure { mode } = event {
            state.decorated = mode == WEnum::Value(zxdg_toplevel_decoration_v1::Mode::ServerSide);
        }
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for State {
    fn event(
        state: &mut Self,
        seat: &wl_seat::WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        let wl_seat::Event::Capabilities { capabilities: WEnum::Value(capabilities) } = event else { return };
        if capabilities.contains(wl_seat::Capability::Keyboard) && state.keyboard.is_none() {
            state.keyboard = Some(seat.get_keyboard(qh, ()));
        }
        if capabilities.contains(wl_seat::Capability::Pointer) && state.pointer.is_none() {
            let pointer = seat.get_pointer(qh, ());
            state.cursor = state.cursor_shapes.as_ref().map(|c| c.get_pointer(&pointer, qh, ()));
            state.pointer = Some(pointer);
        }
    }
}

impl Dispatch<wl_keyboard::WlKeyboard, ()> for State {
    fn event(
        state: &mut Self,
        _: &wl_keyboard::WlKeyboard,
        event: wl_keyboard::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_keyboard::Event::Keymap { format: WEnum::Value(wl_keyboard::KeymapFormat::XkbV1), fd, size } => {
                state.keys.keymap(fd, size);
            }
            wl_keyboard::Event::Key { key: code, state: WEnum::Value(pressed), .. } => {
                if pressed == wl_keyboard::KeyState::Pressed {
                    state.press(code);
                    if !state.repeat.0.is_zero() && state.keys.repeats(code) {
                        state.held = Some((code, Instant::now() + state.repeat.1));
                    }
                } else if state.held.is_some_and(|(held, _)| held == code) {
                    state.held = None;
                }
            }
            wl_keyboard::Event::Modifiers { mods_depressed, mods_latched, mods_locked, group, .. } => {
                state.keys.modifiers(mods_depressed, mods_latched, mods_locked, group);
            }
            wl_keyboard::Event::RepeatInfo { rate, delay } => {
                let interval = if rate > 0 { Duration::from_secs(1) / rate as u32 } else { Duration::ZERO };
                state.repeat = (interval, Duration::from_millis(delay.max(0) as u64));
            }
            wl_keyboard::Event::Leave { .. } => state.held = None,
            _ => {}
        }
    }
}

impl Dispatch<wl_pointer::WlPointer, ()> for State {
    fn event(
        state: &mut Self,
        pointer: &wl_pointer::WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter { serial, surface_x, surface_y, .. } => {
                state.pointer_at = (surface_x, surface_y);
                if let Some(cursor) = &state.cursor {
                    cursor.set_shape(serial, wp_cursor_shape_device_v1::Shape::Default);
                }
            }
            wl_pointer::Event::Motion { surface_x, surface_y, .. } => state.pointer_at = (surface_x, surface_y),
            wl_pointer::Event::Button {
                serial, time, button: BTN_LEFT, state: WEnum::Value(wl_pointer::ButtonState::Pressed)
            } => {
                if state.last_click.take().is_some_and(|t| time.wrapping_sub(t) < DOUBLE_CLICK) {
                    state.commands.push(Command::Fullscreen);
                    return;
                }
                state.last_click = Some(time);
                let Some(seat) = &state.seat else { return };
                if state.fullscreen {
                    return;
                }
                let logical = state.surface.geometry.lock().unwrap().logical;
                match edge(state.pointer_at, logical).filter(|_| !state.decorated && !state.fixed) {
                    Some(edge) => state.toplevel.resize(seat, serial, edge),
                    None => state.toplevel._move(seat, serial),
                }
            }
            wl_pointer::Event::Axis { axis: WEnum::Value(wl_pointer::Axis::VerticalScroll), value, .. } => {
                state.scroll.1 += value;
                // Before version 5 no frame ends it.
                if pointer.version() < 5 {
                    state.scrolled();
                }
            }
            wl_pointer::Event::AxisDiscrete { axis: WEnum::Value(wl_pointer::Axis::VerticalScroll), discrete } => {
                state.scroll.0 += discrete;
            }
            wl_pointer::Event::Frame => state.scrolled(),
            _ => {}
        }
    }
}

impl Dispatch<wl_data_device::WlDataDevice, ()> for State {
    fn event(
        state: &mut Self,
        _: &wl_data_device::WlDataDevice,
        event: wl_data_device::Event,
        _: &(),
        conn: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_data_device::Event::Enter { serial, id: Some(offer), .. } => {
                let files = offer.data::<Offer>().is_some_and(|d| d.files.load(Ordering::SeqCst));
                offer.accept(serial, files.then(|| URI_LIST.into()));
                if files && offer.version() >= 3 {
                    let copy = wl_data_device_manager::DndAction::Copy;
                    offer.set_actions(copy, copy);
                }
                if let Some(old) = state.drag.replace(offer) {
                    old.destroy();
                }
            }
            wl_data_device::Event::Leave => {
                if let Some(offer) = state.drag.take() {
                    offer.destroy();
                }
            }
            wl_data_device::Event::Drop => {
                if let Some(offer) = state.drag.take() {
                    state.dropped(conn, offer);
                }
            }
            // The clipboard isn't used.
            wl_data_device::Event::Selection { id: Some(offer) } => offer.destroy(),
            _ => {}
        }
    }

    wayland_client::event_created_child!(State, wl_data_device::WlDataDevice, [
        wl_data_device::EVT_DATA_OFFER_OPCODE => (wl_data_offer::WlDataOffer, Offer::default()),
    ]);
}

impl Dispatch<wl_data_offer::WlDataOffer, Offer> for State {
    fn event(
        _: &mut Self,
        _: &wl_data_offer::WlDataOffer,
        event: wl_data_offer::Event,
        offer: &Offer,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_data_offer::Event::Offer { mime_type } if mime_type == URI_LIST => {
                offer.files.store(true, Ordering::SeqCst);
            }
            wl_data_offer::Event::Action { dnd_action: WEnum::Value(action) } => {
                offer.action.store(action.bits(), Ordering::SeqCst);
            }
            _ => {}
        }
    }
}

wayland_client::delegate_noop!(State: ignore wl_compositor::WlCompositor);
wayland_client::delegate_noop!(State: ignore wl_shm::WlShm);
wayland_client::delegate_noop!(State: ignore wl_shm_pool::WlShmPool);
wayland_client::delegate_noop!(State: ignore wl_buffer::WlBuffer);
wayland_client::delegate_noop!(State: ignore wl_data_device_manager::WlDataDeviceManager);
wayland_client::delegate_noop!(State: ignore wp_viewporter::WpViewporter);
wayland_client::delegate_noop!(State: ignore wp_viewport::WpViewport);
wayland_client::delegate_noop!(State: ignore wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1);
wayland_client::delegate_noop!(State: ignore zxdg_decoration_manager_v1::ZxdgDecorationManagerV1);
wayland_client::delegate_noop!(State: ignore wp_cursor_shape_manager_v1::WpCursorShapeManagerV1);
wayland_client::delegate_noop!(State: ignore wp_cursor_shape_device_v1::WpCursorShapeDeviceV1);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_buffers() {
        // Twice the scale: the compositor makes a 1080p picture fill 2560x1440.
        assert_eq!(buffer_size((1280, 720), 240, (1920, 1080), true), (1920, 1080));
        // 1.5 times, a small picture: the buffer stays at its size.
        assert_eq!(buffer_size((1280, 720), 180, (640, 360), true), (640, 360));
        // Smaller than the picture: the window's pixels, borders included.
        assert_eq!(buffer_size((1000, 1000), 120, (1920, 1080), true), (1000, 1000));
        // No viewport: whole scales only.
        assert_eq!(buffer_size((800, 600), 240, (1920, 1080), false), (1600, 1200));
        assert_eq!(device((1001, 601), 150), (1251, 751));
    }

    #[test]
    fn finds_edges() {
        use xdg_toplevel::ResizeEdge as E;
        assert_eq!(edge((2.0, 3.0), (640, 360)), Some(E::TopLeft));
        assert_eq!(edge((320.0, 358.0), (640, 360)), Some(E::Bottom));
        assert_eq!(edge((636.0, 180.0), (640, 360)), Some(E::Right));
        assert_eq!(edge((320.0, 180.0), (640, 360)), None);
    }
}
