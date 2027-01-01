//! Pictures: loading, saving and changing them. Windows loads and saves
//! them with the Windows Imaging Component, macOS with ImageIO, and every
//! system with this crate's own codecs: PNG, JPEG, BMP, TIFF, ICO, GIF and
//! WebP.

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod heif_decode;
#[cfg(target_os = "macos")]
mod imageio;
#[cfg_attr(windows, allow(dead_code))]
mod native;
#[cfg(target_os = "linux")]
mod raw;
#[cfg(windows)]
mod wic;

use std::path::Path;

use crate::error::{Error, Result};


/// A picture: top-down 32 bit BGRA pixels, `width * 4` bytes a row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The rows, top first.
    pub pixels: Vec<u8>,
}

/// A picture as a codec gives it, before colour conversion and turning.
pub(crate) struct Decoded {
    pub width: u32,
    pub height: u32,
    /// BGRA, not premultiplied, top row first.
    pub pixels: Vec<u8>,
    /// The embedded ICC profile, if any.
    pub icc: Option<Vec<u8>>,
    /// Exif orientation, 1 to 8; 1 when there is none.
    pub orientation: u16,
}

/// The most pixels a picture decoded by this crate may have.
pub(crate) const MAX_PIXELS: u64 = 1 << 28;

/// File formats [`Picture::save`] writes, by extension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Jpeg,
    Png,
    Bmp,
    Tiff,
    Gif,
    Heif,
    Avif,
    JpegXr,
    WebP,
    Jxl,
}

impl Format {
    fn of(path: &Path) -> Result<Self> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        Ok(match ext.as_str() {
            "jpg" | "jpeg" | "jpe" | "jfif" => Self::Jpeg,
            "png" => Self::Png,
            "bmp" => Self::Bmp,
            "tif" | "tiff" => Self::Tiff,
            "gif" => Self::Gif,
            "heic" | "heif" | "hif" => Self::Heif,
            "avif" => Self::Avif,
            "jxr" | "wdp" | "hdp" => Self::JpegXr,
            "webp" => Self::WebP,
            "jxl" => Self::Jxl,
            _ => {
                return Err(Error::Unsupported(format!(
                    "pictures as .{ext}; use .jpg, .png, .webp, .jxl, .avif, .heic, .bmp, .tif, .gif or .jxr"
                )));
            }
        })
    }

    /// Whether the format keeps transparency.
    fn alpha(self) -> bool {
        !matches!(self, Self::Jpeg | Self::Bmp)
    }
}

impl Picture {
    /// Shrunk to at most `max_width` wide, keeping the aspect ratio; each pixel
    /// is the average of the ones it covers.
    pub fn scaled(&self, max_width: u32) -> Picture {
        if self.width <= max_width.max(1) || self.height == 0 {
            return self.clone();
        }
        let width = max_width.max(1);
        let height = ((self.height as u64 * width as u64 / self.width as u64) as u32).max(1);
        self.shrunk(width, height)
    }

    /// Shrunk to at most `max_height` tall, keeping the aspect ratio.
    pub fn scaled_to_height(&self, max_height: u32) -> Picture {
        if self.height <= max_height.max(1) || self.width == 0 {
            return self.clone();
        }
        let height = max_height.max(1);
        let width = ((self.width as u64 * height as u64 / self.height as u64) as u32).max(1);
        self.shrunk(width, height)
    }

    /// Shrunk to `width` x `height`, no larger than it is.
    fn shrunk(&self, width: u32, height: u32) -> Picture {
        let mut pixels = vec![0u8; width as usize * height as usize * 4];
        // Source rows or columns that output index `i` of `out` covers.
        let span = |i: usize, out: u32, src: u32| {
            let from = i * src as usize / out as usize;
            (from, ((i + 1) * src as usize / out as usize).max(from + 1))
        };
        for y in 0..height as usize {
            let (y0, y1) = span(y, height, self.height);
            for x in 0..width as usize {
                let (x0, x1) = span(x, width, self.width);
                let mut sum = [0u32; 4];
                for row in y0..y1 {
                    let line = &self.pixels[row * self.width as usize * 4..];
                    for px in line[x0 * 4..x1 * 4].as_chunks::<4>().0 {
                        for (s, &v) in sum.iter_mut().zip(px) {
                            *s += v as u32;
                        }
                    }
                }
                let count = ((y1 - y0) * (x1 - x0)) as u32;
                let out = &mut pixels[(y * width as usize + x) * 4..][..4];
                for (o, s) in out.iter_mut().zip(sum) {
                    *o = (s / count) as u8;
                }
            }
        }
        Picture { width, height, pixels }
    }

    /// The part `width` x `height` from `x`, `y`, kept within the picture.
    pub fn cropped(&self, x: u32, y: u32, width: u32, height: u32) -> Picture {
        let x = x.min(self.width.saturating_sub(1));
        let y = y.min(self.height.saturating_sub(1));
        let width = width.clamp(1, self.width - x);
        let height = height.clamp(1, self.height - y);
        let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
        for row in y..y + height {
            let at = (row as usize * self.width as usize + x as usize) * 4;
            pixels.extend_from_slice(&self.pixels[at..at + width as usize * 4]);
        }
        Picture { width, height, pixels }
    }

    /// Turned clockwise by `turns` quarter turns.
    pub fn rotated(&self, turns: u32) -> Picture {
        match turns % 4 {
            1 => self.oriented(6),
            2 => self.oriented(3),
            3 => self.oriented(8),
            _ => self.clone(),
        }
    }

    /// Mirrored left to right.
    pub fn mirrored(&self) -> Picture {
        self.oriented(2)
    }

    /// Shown the way an Exif orientation (1 to 8) asks.
    fn oriented(&self, orientation: u16) -> Picture {
        if !(2..=8).contains(&orientation) {
            return self.clone();
        }
        // Each one is a transpose, then flips, of the stored pixels.
        let transpose = orientation >= 5;
        let (flip_x, flip_y) = match orientation {
            2 => (true, false),
            3 => (true, true),
            4 => (false, true),
            5 => (false, false),
            6 => (true, false),
            7 => (true, true),
            _ => (false, true),
        };
        let (w, h) = if transpose { (self.height, self.width) } else { (self.width, self.height) };
        let mut pixels = vec![0u8; self.pixels.len()];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let (tx, ty) = (if flip_x { w as usize - 1 - x } else { x }, if flip_y { h as usize - 1 - y } else { y });
                let (sx, sy) = if transpose { (ty, tx) } else { (tx, ty) };
                let from = (sy * self.width as usize + sx) * 4;
                pixels[(y * w as usize + x) * 4..][..4].copy_from_slice(&self.pixels[from..from + 4]);
            }
        }
        Picture { width: w, height: h, pixels }
    }

    /// Transparency laid over white, for formats without it.
    fn over_white(&self) -> Picture {
        let mut pixels = self.pixels.clone();
        for px in pixels.as_chunks_mut::<4>().0 {
            let a = px[3] as u32;
            if a < 255 {
                for c in &mut px[..3] {
                    *c = ((*c as u32 * a + 255 * (255 - a) + 127) / 255) as u8;
                }
                px[3] = 255;
            }
        }
        Picture { width: self.width, height: self.height, pixels }
    }

    fn opaque(&self) -> bool {
        self.pixels.iter().skip(3).step_by(4).all(|&a| a == 255)
    }

    /// Lossy JPEG XL, or lossless at quality 100.
    fn jxl(&self, quality: u8) -> Result<Vec<u8>> {
        let frame = crate::AnimationFrame { pixels: self.pixels.clone(), duration: std::time::Duration::ZERO };
        let still = crate::Animation { width: self.width, height: self.height, frames: vec![frame], loops: 0 };
        crate::jxl::encode(&still, quality.clamp(1, 100))
    }

    /// Lossy WebP, or lossless at quality 100.
    fn webp(&self, quality: u8) -> Result<Vec<u8>> {
        match quality {
            100.. => crate::webp::lossless(self.width, self.height, &self.pixels),
            _ => crate::webp::lossy(self.width, self.height, &self.pixels, quality),
        }
    }

    /// Saves as lossy WebP, or lossless at quality 100.
    #[cfg(windows)]
    fn save_webp(&self, path: &Path, quality: u8) -> Result<()> {
        std::fs::write(path, self.webp(quality)?).map_err(Error::Io)
    }

    /// A GIF of one frame.
    fn gif(&self) -> Result<Vec<u8>> {
        if self.width > u16::MAX as u32 || self.height > u16::MAX as u32 {
            return Err(Error::Unsupported("GIF pictures are at most 65535 pixels a side".into()));
        }
        let picture = self.over_white();
        let mut histogram = crate::gif::Histogram::new();
        histogram.add(&picture.pixels);
        let mut gif = crate::gif::GifWriter::new(Vec::new(), self.width as u16, self.height as u16, histogram.palette()).map_err(Error::Io)?;
        gif.frame(&picture.pixels, 0).map_err(Error::Io)?;
        gif.finish().map_err(Error::Io)
    }

    /// Saves as a GIF of one frame.
    #[cfg(windows)]
    fn save_gif(&self, path: &Path) -> Result<()> {
        std::fs::write(path, self.gif()?).map_err(Error::Io)
    }
}

impl Picture {
    /// Loads a picture, turned the way its Exif orientation says, with its
    /// colours converted to sRGB from its ICC profile.
    ///
    /// On every system, JPEG XR (.jxr, .wdp, .hdp) is decoded by this crate
    /// in all its grey and RGB pixel formats. High dynamic range ones, such
    /// as the half-float scRGB of Windows HDR screenshots, are tone mapped to
    /// SDR the way HDR video is: their peak, or at most SDR white of 203
    /// nits, becomes white and brighter parts roll off.
    ///
    /// On Windows, any format Windows reads: PNG, JPEG, BMP, GIF (its
    /// first frame), TIFF, ICO, camera raw, and with the extensions
    /// from the Microsoft Store, more. WebP and JPEG XL, lossy, lossless or
    /// animated (their first frame), are decoded by this crate and need no
    /// extension.
    /// HEIC, HEIF and AVIF are decoded by [`VideoDecoder`], with their
    /// transparency: on the GPU where it takes them, else on the CPU. Others
    /// go through the Store extensions.
    ///
    /// On macOS, what ImageIO reads: JPEG, TIFF, BMP, ICO, HEIC, HEIF, AVIF
    /// (macOS 13 and later), camera raw and more. PNG, WebP, GIF and JPEG XL
    /// are decoded by this crate, which keeps their transparency exact. HEIC
    /// and AVIF that ImageIO can't read go through [`VideoDecoder`] as on
    /// Linux.
    ///
    /// On Linux, this crate's own codecs: PNG (its first frame if animated),
    /// JPEG (baseline and progressive), BMP, TIFF, ICO, GIF, WebP and JPEG XL. ICC
    /// profiles made of colorants and curves are converted; others are left
    /// as they are. HEIC, HEIF and AVIF are decoded by [`VideoDecoder`], on
    /// the GPU or the CPU: 8 and 10-bit 4:2:0, grids and
    /// transparency included, HDR tone mapped. Camera raw is developed by the
    /// system's LibRaw, loaded at run time.
    ///
    /// [`VideoDecoder`]: crate::VideoDecoder
    pub fn open(path: &Path) -> Result<Picture> {
        #[cfg(windows)]
        return Self::open_windows(path);
        #[cfg(target_os = "macos")]
        return imageio::open(path);
        #[cfg(not(any(windows, target_os = "macos")))]
        native::open(path)
    }

    /// Saves by the extension of `path`: JPEG, PNG, WebP, JPEG XL, AVIF, HEIC or
    /// HEIF, BMP, TIFF, GIF or JPEG XR, at quality 90 where the format loses
    /// some. JPEG and BMP lay transparency over white; GIF takes 255
    /// colours.
    ///
    /// JPEG XR is written by this crate on every system: 8-bit, lossless at
    /// quality 100, with 4:4:4 colour from 50 and 4:2:0 below.
    ///
    /// On Windows AVIF and HEIC are encoded on the GPU, else AV1 on the CPU
    /// when built with SVT-AV1 and HEVC with this crate's own encoder. On
    /// macOS, JPEG, TIFF and HEIC are written by ImageIO, AVIF too where it
    /// can; where it can't, AVIF goes to SVT-AV1 when built with it and HEIC
    /// to this crate's encoder. On Linux, this crate writes them all: AVIF
    /// and HEIC on a VA-API GPU that encodes them, else AVIF when built with
    /// SVT-AV1 (the `svt-av1` feature) and HEIC with its own encoder. These
    /// take at most 8192 pixels a side. Where none of them takes AVIF, this
    /// crate's own AV1 encoder writes it, on every system and up to 16384
    /// pixels a side.
    pub fn save(&self, path: &Path) -> Result<()> {
        self.save_with_quality(path, 90)
    }

    /// [`save`](Self::save) at a quality from 1 (smallest) to 100 (best),
    /// for JPEG, WebP, JPEG XL, AVIF, HEIC and JPEG XR. JPEG keeps full colour
    /// detail from 90 up; WebP, JPEG XL and JPEG XR are lossless at 100.
    pub fn save_with_quality(&self, path: &Path, quality: u8) -> Result<()> {
        #[cfg(windows)]
        return self.save_windows(path, quality);
        #[cfg(target_os = "macos")]
        return imageio::save(self, path, quality);
        #[cfg(not(any(windows, target_os = "macos")))]
        native::save(self, path, quality)
    }

    /// Fails unless [`save`](Self::save) writes the format `path`'s
    /// extension names.
    pub(crate) fn format_of(path: &Path) -> Result<()> {
        Format::of(path).map(|_| ())
    }

    /// Converts the colours from an ICC profile's to sRGB.
    pub(crate) fn convert_profile(&mut self, icc: &[u8]) -> Result<()> {
        #[cfg(windows)]
        return self.convert_profile_windows(icc);
        #[cfg(not(windows))]
        {
            crate::icc::to_srgb(icc, &mut self.pixels);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbered(width: u32, height: u32) -> Picture {
        let pixels = (0..width * height).flat_map(|i| [i as u8, (i >> 8) as u8, 0, 255]).collect();
        Picture { width, height, pixels }
    }

    fn at(p: &Picture, x: u32, y: u32) -> u32 {
        let i = ((y * p.width + x) * 4) as usize;
        p.pixels[i] as u32 | (p.pixels[i + 1] as u32) << 8
    }

    #[test]
    fn turns_and_mirrors() {
        // 3 x 2:  0 1 2
        //         3 4 5
        let p = numbered(3, 2);
        let cw = p.rotated(1);
        assert_eq!((cw.width, cw.height), (2, 3));
        assert_eq!([at(&cw, 0, 0), at(&cw, 1, 0), at(&cw, 0, 2), at(&cw, 1, 2)], [3, 0, 5, 2]);
        let ccw = p.rotated(3);
        assert_eq!([at(&ccw, 0, 0), at(&ccw, 1, 0), at(&ccw, 0, 2)], [2, 5, 0]);
        assert_eq!(p.rotated(2).rotated(2), p);
        assert_eq!(p.rotated(1).rotated(3), p);
        assert_eq!([at(&p.mirrored(), 0, 0), at(&p.mirrored(), 2, 1)], [2, 3]);
        // Transpose and transverse.
        let t = p.oriented(5);
        assert_eq!([at(&t, 1, 0), at(&t, 0, 2)], [3, 2]);
        let tv = p.oriented(7);
        assert_eq!([at(&tv, 0, 0), at(&tv, 1, 2)], [5, 0]);
    }

    #[test]
    fn crops_within_the_picture() {
        let p = numbered(4, 3);
        let c = p.cropped(1, 1, 2, 5);
        assert_eq!((c.width, c.height), (2, 2));
        assert_eq!([at(&c, 0, 0), at(&c, 1, 1)], [5, 10]);
    }

    #[test]
    fn transparency_goes_over_white() {
        let p = Picture { width: 2, height: 1, pixels: vec![0, 0, 0, 0, 10, 20, 30, 255] };
        assert_eq!(p.over_white().pixels, [255, 255, 255, 255, 10, 20, 30, 255]);
    }
}
