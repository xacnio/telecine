//! What the CPU decoders share: loading their libraries and turning the
//! planes they give into NV12 or P010.

use super::DecodedFrame;
use crate::bitstream::Signal;

/// Folders tried before the loader's own search, which an empty one
/// stands for. On macOS package managers put libraries where `dlopen`
/// doesn't look by name; on Windows the program's own folder comes first,
/// then the loader's search, `PATH` included.
fn dirs() -> Vec<std::path::PathBuf> {
    #[cfg(target_os = "macos")]
    return ["/opt/homebrew/lib", "/usr/local/lib", "/opt/local/lib", ""].map(Into::into).to_vec();
    #[cfg(windows)]
    return std::env::current_exe()
        .ok()
        .and_then(|exe| Some(exe.parent()?.to_path_buf()))
        .into_iter()
        .chain([Default::default()])
        .collect();
    #[cfg(target_os = "linux")]
    vec![Default::default()]
}

/// The first of `names` the system has.
pub(super) fn open(names: &[&str]) -> Option<libloading::Library> {
    let dirs = dirs();
    let paths = names.iter().flat_map(|name| dirs.iter().map(move |dir| dir.join(name)));
    // SAFETY: Loading a system codec library runs only its own initialisers.
    paths.into_iter().find_map(|path| unsafe { libloading::Library::new(path) }.ok())
}

/// Takes functions from a library by name; `?` on any that is missing.
macro_rules! symbols {
    ($library:expr, $ty:ident { $($field:ident: $name:literal),* $(,)? }) => {
        $ty { $($field: *$library.get(concat!($name, "\0").as_bytes()).ok()?,)* }
    };
}
pub(super) use symbols;

/// Worker threads for a decoder: the machine's cores, up to 16.
pub(super) fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(16)
}

/// One plane of a decoded picture: its top-left visible sample and the
/// bytes from one row to the next.
#[derive(Clone, Copy)]
pub(super) struct Plane {
    pub data: *const u8,
    pub stride: isize,
}

/// A decoded 4:2:0 picture as a library gives it, monochrome when it has
/// no chroma planes.
pub(super) struct Planar {
    pub luma: Plane,
    pub chroma: Option<(Plane, Plane)>,
    /// Visible size.
    pub width: u32,
    pub height: u32,
    /// Bits per sample; samples take two bytes above 8.
    pub depth: u8,
}

impl Planar {
    /// The picture as NV12, or P010 above 8 bits. An odd size shows cut to
    /// an even one; the planes keep the last column and row and repeat them
    /// once, for an even size of their own.
    ///
    /// # Safety
    ///
    /// The planes hold `height` rows (half as many, rounded up, for chroma)
    /// of `width` samples (half as many, rounded up, for chroma) at their
    /// strides.
    pub unsafe fn pack(&self, time: i64, signal: Signal) -> DecodedFrame {
        let (width, height) = (self.width as usize, self.height as usize);
        let shown = |n: usize| if n > 1 { n & !1 } else { n };
        if width == 0 || height == 0 {
            return DecodedFrame::from_planes(Vec::new(), 0, 0, 0, 0, self.depth, time);
        }
        let (w, h) = (width.next_multiple_of(2), height.next_multiple_of(2));
        let wide = self.depth > 8;
        let bytes = if wide { 2 } else { 1 };
        let stride = w * bytes;
        let mut data = vec![0u8; stride * h * 3 / 2];
        let (luma, chroma) = data.split_at_mut(stride * h);
        let shift = 16 - self.depth.clamp(8, 16) as u32;
        // SAFETY: Rows are read within the sizes the caller vouches for.
        unsafe {
            let row = |plane: Plane, y: usize, len: usize| std::slice::from_raw_parts(plane.data.offset(plane.stride * y as isize), len);
            for (y, out) in luma.chunks_exact_mut(stride).enumerate() {
                let source = row(self.luma, y.min(height - 1), width * bytes);
                let (out, pad) = out.split_at_mut(width * bytes);
                if wide {
                    for (out, sample) in out.as_chunks_mut::<2>().0.iter_mut().zip(source.as_chunks::<2>().0) {
                        *out = (u16::from_ne_bytes(*sample) << shift).to_le_bytes();
                    }
                } else {
                    out.copy_from_slice(source);
                }
                pad.copy_from_slice(&out[out.len() - pad.len()..]);
            }
            match self.chroma {
                Some((u, v)) => {
                    for (y, out) in chroma.chunks_exact_mut(stride).enumerate() {
                        let (u, v) = (row(u, y, stride / 2), row(v, y, stride / 2));
                        if wide {
                            let pairs = u.as_chunks::<2>().0.iter().zip(v.as_chunks::<2>().0);
                            for (out, (u, v)) in out.as_chunks_mut::<4>().0.iter_mut().zip(pairs) {
                                let [a, b] = (u16::from_ne_bytes(*u) << shift).to_le_bytes();
                                let [c, d] = (u16::from_ne_bytes(*v) << shift).to_le_bytes();
                                *out = [a, b, c, d];
                            }
                        } else {
                            for (out, (u, v)) in out.as_chunks_mut::<2>().0.iter_mut().zip(u.iter().zip(v)) {
                                *out = [*u, *v];
                            }
                        }
                    }
                }
                None if wide => chroma.as_chunks_mut::<2>().0.iter_mut().for_each(|c| *c = 0x8000u16.to_le_bytes()),
                None => chroma.fill(128),
            }
        }
        let mut frame = DecodedFrame::from_planes(data, stride, h, shown(width) as u32, shown(height) as u32, self.depth, time);
        (frame.sample_aspect, frame.full_range, frame.matrix, frame.primaries, frame.transfer) =
            (signal.sample_aspect, signal.full_range, signal.matrix, signal.primaries, signal.transfer);
        frame
    }
}
