//! Pictures in the X11 window: turned to BGRA at the size they show,
//! subtitles drawn in, then put through shared memory, or in the request
//! itself where the server can't share it.

use std::os::fd::AsRawFd;

use telecine::{DecodedFrame, FrameReader, VideoCodec, VideoDecoder};
use x11rb::connection::{Connection, RequestConnection};
use x11rb::protocol::shm::{self, ConnectionExt as _};
use x11rb::protocol::xproto::{ConnectionExt as _, CreateGCAux, ImageFormat, ImageOrder};
use x11rb::rust_connection::RustConnection;
use x11rb::wrapper::ConnectionExt as _;

use super::super::video::{blend, fit, shown_width};
use super::super::Subtitle;
use super::text::Text;
use crate::Result;

pub struct Painter {
    conn: RustConnection,
    window: u32,
    gc: u32,
    depth: u8,
    size: (u32, u32),
    reader: FrameReader,
    canvas: Canvas,
    /// Where the last picture went in the window.
    last: Option<(u32, u32, u32, u32)>,
    text: Text,
}

/// Where a picture is put together before it goes to the server.
enum Canvas {
    /// A segment shared with the server, and its mapping.
    Shared { segment: u32, map: *mut u8, len: usize },
    Plain(Vec<u8>),
}

// SAFETY: The mapping belongs to the painter and is used on one thread.
unsafe impl Send for Canvas {}

impl super::super::Painter for Painter {
    /// The window's id.
    type Target = u32;

    fn new(window: u32, size: (u32, u32)) -> Result<Self> {
        let (conn, _) = x11rb::connect(None)?;
        let depth = conn.get_geometry(window)?.reply()?.depth;
        let setup = conn.setup();
        let bgrx = setup.image_byte_order == ImageOrder::LSB_FIRST
            && setup.pixmap_formats.iter().any(|f| f.depth == depth && f.bits_per_pixel == 32);
        if !bgrx || (depth != 24 && depth != 32) {
            return Err(format!("the X server's {depth}-bit pictures aren't 32-bit BGRX").into());
        }
        let gc = conn.generate_id()?;
        conn.create_gc(gc, window, &CreateGCAux::new().graphics_exposures(0))?;
        let canvas = match share(&conn, 1) {
            Some((segment, map)) => Canvas::Shared { segment, map, len: 1 },
            None => Canvas::Plain(Vec::new()),
        };
        Ok(Self { conn, window, gc, depth, size, reader: FrameReader::new(), canvas, last: None, text: Text::new() })
    }

    fn decoder(&self, codec: VideoCodec) -> Result<VideoDecoder> {
        Ok(VideoDecoder::new(codec)?)
    }

    fn resize(&mut self, size: (u32, u32)) -> Result<()> {
        if size.0 > 0 && size.1 > 0 {
            self.size = size;
        }
        Ok(())
    }

    fn draw(&mut self, frame: &DecodedFrame, subtitle: Option<Subtitle<'_>>) -> Result<()> {
        let (x, y, w, h) = fit(shown_width(frame.width, frame.sample_aspect), frame.height, self.size.0, self.size.1);
        if w == 0 || h == 0 {
            return Ok(());
        }
        let pixels = self.reader.bgra(frame, w, h)?;
        let len = (w * h * 4) as usize;
        let canvas = self.canvas.at_least(&self.conn, len);
        canvas.copy_from_slice(&pixels[..len]);
        match subtitle {
            Some(Subtitle::Text(text)) => self.text.draw(canvas, w as usize, h as usize, text),
            Some(Subtitle::Picture { piece, size }) => blend(canvas, w as usize, h as usize, piece, size),
            None => {}
        }
        if self.last != Some((x, y, w, h)) {
            // The borders around a picture of another size or place.
            self.conn.clear_area(false, self.window, 0, 0, 0, 0)?;
            self.last = Some((x, y, w, h));
        }
        let format = ImageFormat::Z_PIXMAP;
        match &self.canvas {
            Canvas::Shared { segment, .. } => {
                let (w, h) = (w as u16, h as u16);
                self.conn.shm_put_image(self.window, self.gc, w, h, 0, 0, w, h, x as i16, y as i16, self.depth, format.into(), false, *segment, 0)?;
            }
            Canvas::Plain(data) => {
                // In bands that fit a request.
                let row = w as usize * 4;
                let rows = ((self.conn.maximum_request_bytes() - 64) / row).clamp(1, h as usize);
                for (i, band) in data[..len].chunks(rows * row).enumerate() {
                    let at = y as usize + i * rows;
                    self.conn.put_image(format, self.window, self.gc, w as u16, (band.len() / row) as u16, x as i16, at as i16, 0, self.depth, band)?;
                }
            }
        }
        // The server has read the picture once it answers.
        self.conn.sync()?;
        Ok(())
    }
}

impl Canvas {
    /// At least `len` bytes to draw in; a shared segment grows by making a
    /// new one, or turns plain if the server won't make it.
    fn at_least(&mut self, conn: &RustConnection, len: usize) -> &mut [u8] {
        if let Self::Shared { segment, map, len: have } = *self
            && have < len
        {
            unshare(conn, segment, map, have);
            *self = match share(conn, len) {
                Some((segment, map)) => Self::Shared { segment, map, len },
                None => Self::Plain(Vec::new()),
            };
        }
        match self {
            // SAFETY: A live mapping of `len` bytes or more.
            Self::Shared { map, .. } => unsafe { std::slice::from_raw_parts_mut(*map, len) },
            Self::Plain(data) => {
                if data.len() < len {
                    data.resize(len, 0);
                }
                &mut data[..len]
            }
        }
    }
}

/// A segment of `len` bytes made by the server and mapped here, when the
/// server shares memory with us (MIT-SHM 1.2).
fn share(conn: &RustConnection, len: usize) -> Option<(u32, *mut u8)> {
    conn.extension_information(shm::X11_EXTENSION_NAME).ok()??;
    let version = conn.shm_query_version().ok()?.reply().ok()?;
    if (version.major_version, version.minor_version) < (1, 2) {
        return None;
    }
    let segment = conn.generate_id().ok()?;
    let reply = conn.shm_create_segment(segment, len as u32, false).ok()?.reply().ok()?;
    // SAFETY: A segment of `len` bytes the server made for us.
    let map = unsafe {
        libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, reply.shm_fd.as_raw_fd(), 0)
    };
    if map == libc::MAP_FAILED {
        let _ = conn.shm_detach(segment);
        return None;
    }
    Some((segment, map.cast()))
}

fn unshare(conn: &RustConnection, segment: u32, map: *mut u8, len: usize) {
    // SAFETY: Mapped in `share` with this length, unmapped once.
    unsafe { libc::munmap(map.cast(), len) };
    let _ = conn.shm_detach(segment);
}

impl Drop for Painter {
    fn drop(&mut self) {
        if let Canvas::Shared { segment, map, len } = self.canvas {
            unshare(&self.conn, segment, map, len);
        }
        let _ = self.conn.free_gc(self.gc);
        let _ = self.conn.flush();
    }
}
