//! Pictures in the Wayland window: turned to BGRA in shared memory buffers,
//! three at most, subtitles drawn in, and committed from the picture's
//! thread, each after the compositor showed the last.

use std::os::fd::{AsFd, AsRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use telecine::{DecodedFrame, FrameReader};
use wayland_client::protocol::{wl_buffer, wl_callback, wl_shm, wl_shm_pool};
use wayland_client::{Connection, Dispatch, EventQueue, QueueHandle};

use super::super::super::video::{blend, fit, shown_width};
use super::super::super::Subtitle;
use super::super::text::Text;
use super::{buffer_size, wait, Target};
use crate::Result;

/// Buffers kept at most.
const BUFFERS: usize = 3;
/// How long a picture waits for the compositor to show the last one; it
/// stops showing them while the window is hidden.
const PACE: Duration = Duration::from_millis(20);
/// How long a picture waits for a buffer the compositor holds.
const HELD: Duration = Duration::from_millis(50);

pub struct Painter {
    target: Target,
    queue: EventQueue<Events>,
    events: Events,
    buffers: Vec<Buffer>,
    reader: FrameReader,
    text: Text,
    /// The picture with its subtitle, when it doesn't fill the buffer's rows.
    scratch: Vec<u8>,
}

#[derive(Default)]
pub struct Events {
    /// The compositor showed the last picture committed.
    shown: bool,
}

struct Buffer {
    buffer: wl_buffer::WlBuffer,
    map: *mut u8,
    size: (u32, u32),
    /// The compositor reads it.
    busy: Arc<AtomicBool>,
    /// Where the picture went in it, the rest being black.
    placed: Option<(u32, u32, u32, u32)>,
}

// SAFETY: The mapping belongs to the painter and is used on one thread.
unsafe impl Send for Buffer {}

impl Painter {
    pub fn new(target: Target) -> Result<Self> {
        let queue = target.conn.new_event_queue();
        let events = Events { shown: true };
        let (reader, text) = (FrameReader::new(), Text::new());
        Ok(Self { target, queue, events, buffers: Vec::new(), reader, text, scratch: Vec::new() })
    }

    pub fn draw(&mut self, frame: &DecodedFrame, subtitle: Option<Subtitle<'_>>) -> Result<()> {
        self.wait_for(|e, _| e.shown, PACE)?;
        let picture = (shown_width(frame.width, frame.sample_aspect), frame.height);
        let (logical, scale, viewport) = {
            let geometry = self.target.surface.geometry.lock().unwrap();
            (geometry.logical, geometry.scale, self.target.surface.viewport.is_some())
        };
        let size = buffer_size(logical, scale, picture, viewport);
        let Some(index) = self.free(size)? else {
            // Every buffer is still on screen: this picture is dropped.
            return Ok(());
        };
        let (x, y, w, h) = fit(picture.0, picture.1, size.0, size.1);
        if w == 0 || h == 0 {
            return Ok(());
        }
        let pixels = self.reader.bgra(frame, w, h)?;
        let buffer = &mut self.buffers[index];
        let stride = size.0 as usize * 4;
        // SAFETY: A live mapping of the buffer's bytes.
        let data = unsafe { std::slice::from_raw_parts_mut(buffer.map, stride * size.1 as usize) };
        if buffer.placed != Some((x, y, w, h)) {
            data.fill(0);
            buffer.placed = Some((x, y, w, h));
        }
        let (row, len) = (w as usize * 4, (w * h * 4) as usize);
        let at = y as usize * stride + x as usize * 4;
        let canvas: &mut [u8] = match subtitle {
            None => &mut [],
            Some(_) if w == size.0 => &mut data[at..at + len],
            Some(_) => {
                self.scratch.resize(len, 0);
                &mut self.scratch
            }
        };
        if canvas.is_empty() {
            for (dst, src) in data[at..].chunks_mut(stride).zip(pixels[..len].chunks(row)) {
                dst[..row].copy_from_slice(src);
            }
        } else {
            canvas.copy_from_slice(&pixels[..len]);
            match subtitle {
                Some(Subtitle::Text(text)) => self.text.draw(canvas, w as usize, h as usize, text),
                Some(Subtitle::Picture { piece, size }) => blend(canvas, w as usize, h as usize, piece, size),
                None => {}
            }
            if w != size.0 {
                for (dst, src) in data[at..].chunks_mut(stride).zip(self.scratch.chunks(row)) {
                    dst[..row].copy_from_slice(src);
                }
            }
        }
        self.commit(index, scale);
        Ok(())
    }

    /// Puts a buffer on the surface, with the window's size as it is now.
    fn commit(&mut self, index: usize, scale: u32) {
        let surface = &self.target.surface;
        let buffer = &self.buffers[index];
        let geometry = surface.geometry.lock().unwrap();
        if geometry.closed {
            return;
        }
        let qh = self.queue.handle();
        surface.surface.attach(Some(&buffer.buffer), 0, 0);
        surface.surface.damage_buffer(0, 0, buffer.size.0 as i32, buffer.size.1 as i32);
        match &surface.viewport {
            Some(viewport) => viewport.set_destination(geometry.logical.0 as i32, geometry.logical.1 as i32),
            // The buffer was made for this scale.
            None => surface.surface.set_buffer_scale((scale / 120) as i32),
        }
        surface.surface.frame(&qh, ());
        surface.surface.commit();
        buffer.busy.store(true, Ordering::SeqCst);
        self.events.shown = false;
        drop(geometry);
        let _ = self.target.conn.flush();
    }

    /// A buffer of `size` the compositor doesn't hold: one of those kept, or
    /// a new one.
    fn free(&mut self, size: (u32, u32)) -> Result<Option<usize>> {
        for waited in [false, true] {
            // Buffers of another size go once the compositor let them go.
            self.buffers.retain(|b| b.size == size || b.busy.load(Ordering::SeqCst));
            if let Some(i) = self.buffers.iter().position(|b| !b.busy.load(Ordering::SeqCst)) {
                return Ok(Some(i));
            }
            if self.buffers.len() < BUFFERS {
                let qh = self.queue.handle();
                self.buffers.push(Buffer::new(&self.target.shm, &qh, size)?);
                return Ok(Some(self.buffers.len() - 1));
            }
            if !waited {
                self.wait_for(|_, buffers| buffers.iter().any(|b| !b.busy.load(Ordering::SeqCst)), HELD)?;
            }
        }
        Ok(None)
    }

    /// Reads the compositor's answers until `done` or `timeout`.
    fn wait_for(&mut self, done: impl Fn(&Events, &[Buffer]) -> bool, timeout: Duration) -> Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            self.queue.dispatch_pending(&mut self.events).map_err(|e| format!("Wayland: {e}"))?;
            let left = deadline.saturating_duration_since(Instant::now());
            if done(&self.events, &self.buffers) || left.is_zero() {
                return Ok(());
            }
            wait(&self.queue, left)?;
        }
    }
}

impl Buffer {
    fn new(shm: &wl_shm::WlShm, qh: &QueueHandle<Events>, size: (u32, u32)) -> Result<Self> {
        let len = size.0 as usize * size.1 as usize * 4;
        let fd = super::memfd(len)?;
        // SAFETY: A shared mapping of the whole file.
        let map = unsafe {
            libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd.as_raw_fd(), 0)
        };
        if map == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error().into());
        }
        let busy = Arc::new(AtomicBool::new(false));
        let buffer = create(shm, qh, &fd, size, busy.clone());
        Ok(Self { buffer, map: map.cast(), size, busy, placed: None })
    }
}

/// A buffer of `size` XRGB pixels in `fd`.
pub(super) fn create<D, U>(
    shm: &wl_shm::WlShm,
    qh: &QueueHandle<D>,
    fd: &OwnedFd,
    size: (u32, u32),
    data: U,
) -> wl_buffer::WlBuffer
where
    D: Dispatch<wl_shm_pool::WlShmPool, ()> + Dispatch<wl_buffer::WlBuffer, U> + 'static,
    U: Send + Sync + 'static,
{
    let (w, h) = (size.0 as i32, size.1 as i32);
    let pool = shm.create_pool(fd.as_fd(), w * h * 4, qh, ());
    let buffer = pool.create_buffer(0, w, h, w * 4, wl_shm::Format::Xrgb8888, qh, data);
    // The buffer keeps what it needs of the pool.
    pool.destroy();
    buffer
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.buffer.destroy();
        let len = self.size.0 as usize * self.size.1 as usize * 4;
        // SAFETY: Mapped in `new` with this length, unmapped once.
        unsafe { libc::munmap(self.map.cast(), len) };
    }
}

impl Drop for Painter {
    fn drop(&mut self) {
        self.buffers.clear();
        let _ = self.target.conn.flush();
    }
}

impl Dispatch<wl_buffer::WlBuffer, Arc<AtomicBool>> for Events {
    fn event(
        _: &mut Self,
        _: &wl_buffer::WlBuffer,
        event: wl_buffer::Event,
        busy: &Arc<AtomicBool>,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_buffer::Event::Release = event {
            busy.store(false, Ordering::SeqCst);
        }
    }
}

impl Dispatch<wl_callback::WlCallback, ()> for Events {
    fn event(
        state: &mut Self,
        _: &wl_callback::WlCallback,
        event: wl_callback::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let wl_callback::Event::Done { .. } = event {
            state.shown = true;
        }
    }
}

wayland_client::delegate_noop!(Events: ignore wl_shm_pool::WlShmPool);
