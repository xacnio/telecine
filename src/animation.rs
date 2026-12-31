//! Animations: GIF, WebP, APNG and JPEG XL files read and written in Rust
//! alone, on every platform.

use std::path::Path;
use std::time::Duration;

use crate::error::{Error, Result};

/// An animated picture: frames of one size, each shown for a time. Opens
/// GIF, WebP, APNG and JPEG XL files, a still WebP, PNG or JPEG XL as one
/// frame, and saves as any of them.
///
/// ```no_run
/// let gif = telecine::Animation::open("clip.gif")?;
/// println!("{} frames, {:?}", gif.frames.len(), gif.duration());
/// gif.scaled(320).save_with_quality("clip.webp", 80)?;
/// # Ok::<(), telecine::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Animation {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// The frames in order, each the whole picture as it is shown.
    pub frames: Vec<AnimationFrame>,
    /// How many times it plays, 0 for ever.
    pub loops: u16,
}

/// One frame of an [`Animation`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnimationFrame {
    /// Top-down 32 bit BGRA pixels, `width * 4` bytes a row, not premultiplied.
    pub pixels: Vec<u8>,
    /// How long it stays on screen.
    pub duration: Duration,
}

/// The most bytes of frames held in memory at once.
const MAX_BYTES: u64 = 4 << 30;

/// Whether `frames` frames of `bytes` each stay within what is held in memory.
pub(crate) fn fits(frames: usize, bytes: usize) -> bool {
    (frames as u64).saturating_mul(bytes as u64) <= MAX_BYTES.min(usize::MAX as u64 / 2)
}

/// Formats [`Animation::save`] writes, by extension.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Gif,
    WebP,
    Png,
    Jxl,
}

impl Format {
    fn of(path: &Path) -> Result<Self> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        match ext.as_str() {
            "gif" => Ok(Self::Gif),
            "webp" => Ok(Self::WebP),
            "png" | "apng" => Ok(Self::Png),
            "jxl" => Ok(Self::Jxl),
            _ => Err(Error::Unsupported(format!("animations as .{ext}; use .gif, .webp, .png or .jxl"))),
        }
    }
}

impl Animation {
    /// Loads a GIF (87a or 89a), WebP (lossy, lossless or animated), PNG
    /// (APNG or still) or JPEG XL file, by its first bytes. Each frame comes
    /// out whole, laid over the ones before as the file says; what no frame
    /// covers is see-through.
    pub fn open(path: impl AsRef<Path>) -> Result<Animation> {
        Self::decode(&std::fs::read(path.as_ref())?)
    }

    /// Reads a GIF, WebP, PNG or JPEG XL file from memory, as
    /// [`open`](Self::open) does.
    pub fn decode(data: &[u8]) -> Result<Animation> {
        if crate::webp::is_webp(data) {
            crate::webp::decode(data, usize::MAX)
        } else if data.starts_with(b"GIF8") {
            crate::gif::decode(data, usize::MAX)
        } else if crate::png::is_png(data) {
            crate::png::decode_animation(data, usize::MAX)
        } else if crate::jxl::is_jxl(data) {
            crate::jxl::decode(data, usize::MAX)
        } else {
            Err(Error::Unsupported("an animation that is not GIF, WebP, PNG or JPEG XL".into()))
        }
    }

    /// Saves by the extension of `path`: `.gif`, `.webp`, `.png` for APNG,
    /// or `.jxl`, at quality 90.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        self.save_with_quality(path, 90)
    }

    /// [`save`](Self::save) at a quality from 1 (smallest) to 100 (best),
    /// for WebP and JPEG XL: lossy below 100, lossless at 100. GIF and APNG
    /// ignore it.
    pub fn save_with_quality(&self, path: impl AsRef<Path>, quality: u8) -> Result<()> {
        let path = path.as_ref();
        let data = match Format::of(path)? {
            Format::Gif => self.to_gif()?,
            Format::WebP => self.to_webp(quality)?,
            Format::Png => self.to_png()?,
            Format::Jxl => {
                self.check()?;
                crate::jxl::encode(self, quality.clamp(1, 100))?
            }
        };
        std::fs::write(path, data).map_err(Error::Io)
    }

    /// The animation as a GIF file. Up to 255 colours are kept exactly;
    /// more are brought down to 255 by median cut and dithered in a fixed
    /// pattern. Pixels less than half opaque turn see-through. Times are
    /// rounded to hundredths of a second, keeping the total. Each frame
    /// keeps only what changed, and frames that change nothing make the
    /// one before them last longer.
    pub fn to_gif(&self) -> Result<Vec<u8>> {
        self.check()?;
        crate::gif::encode(self)
    }

    /// The animation as a WebP file: lossy at `quality` from 1 to 99,
    /// lossless at 100, a still picture when it has one frame. Each frame
    /// keeps only the rectangle that changed; lossy frames of few colours
    /// are kept lossless when that is smaller. Frames that change nothing
    /// make the one before them last longer.
    pub fn to_webp(&self, quality: u8) -> Result<Vec<u8>> {
        self.check()?;
        crate::webp::encode_animation(self, quality.clamp(1, 100))
    }

    /// The animation as an APNG file, a plain PNG when it has one frame.
    /// Each frame keeps only the rectangle that changed, and frames that
    /// change nothing make the one before them last longer. Times are kept
    /// to the millisecond.
    pub fn to_png(&self) -> Result<Vec<u8>> {
        self.check()?;
        crate::png::encode_animation(self)
    }

    /// How long it plays once.
    pub fn duration(&self) -> Duration {
        self.frames.iter().map(|f| f.duration).sum()
    }

    fn check(&self) -> Result<()> {
        if self.frames.is_empty() || self.width == 0 || self.height == 0 {
            return Err(Error::Unsupported("an empty animation".into()));
        }
        let bytes = self.width as usize * self.height as usize * 4;
        match self.frames.iter().find(|f| f.pixels.len() != bytes) {
            Some(f) => Err(Error::Unsupported(format!(
                "a frame of {} bytes in a {}x{} animation, which takes {bytes}",
                f.pixels.len(),
                self.width,
                self.height
            ))),
            None => Ok(()),
        }
    }

    /// Shrunk to at most `max_width` wide, keeping the aspect ratio; each
    /// pixel is the average of the ones it covers, weighed by their opacity.
    pub fn scaled(&self, max_width: u32) -> Animation {
        if self.width <= max_width.max(1) || self.height == 0 {
            return self.clone();
        }
        let width = max_width.max(1);
        let height = ((self.height as u64 * width as u64 / self.width as u64) as u32).max(1);
        self.shrunk(width, height)
    }

    /// Shrunk to at most `max_height` tall, keeping the aspect ratio.
    pub fn scaled_to_height(&self, max_height: u32) -> Animation {
        if self.height <= max_height.max(1) || self.width == 0 {
            return self.clone();
        }
        let height = max_height.max(1);
        let width = ((self.width as u64 * height as u64 / self.height as u64) as u32).max(1);
        self.shrunk(width, height)
    }

    fn shrunk(&self, width: u32, height: u32) -> Animation {
        let (sw, sh) = (self.width as usize, self.height as usize);
        let (w, h) = (width as usize, height as usize);
        // Source rows or columns that output index `i` covers.
        let span = |i: usize, out: usize, src: usize| {
            let from = i * src / out;
            (from, ((i + 1) * src / out).max(from + 1))
        };
        let frames = self
            .frames
            .iter()
            .map(|frame| {
                let mut pixels = vec![0u8; w * h * 4];
                for y in 0..h {
                    let (y0, y1) = span(y, h, sh);
                    for x in 0..w {
                        let (x0, x1) = span(x, w, sw);
                        let (mut sum, mut alpha) = ([0u64; 3], 0u64);
                        for row in y0..y1 {
                            for px in frame.pixels[(row * sw + x0) * 4..(row * sw + x1) * 4].as_chunks::<4>().0 {
                                let a = px[3] as u64;
                                for c in 0..3 {
                                    sum[c] += px[c] as u64 * a;
                                }
                                alpha += a;
                            }
                        }
                        let count = ((y1 - y0) * (x1 - x0)) as u64;
                        let out = &mut pixels[(y * w + x) * 4..][..4];
                        for c in 0..3 {
                            out[c] = (sum[c] + alpha / 2).checked_div(alpha).unwrap_or(0) as u8;
                        }
                        out[3] = ((alpha + count / 2) / count) as u8;
                    }
                }
                AnimationFrame { pixels, duration: frame.duration }
            })
            .collect();
        Animation { width, height, frames, loops: self.loops }
    }

    /// The part `width` x `height` from `x`, `y`, kept within the picture.
    pub fn cropped(&self, x: u32, y: u32, width: u32, height: u32) -> Animation {
        let x = x.min(self.width.saturating_sub(1));
        let y = y.min(self.height.saturating_sub(1));
        let width = width.clamp(1, self.width.max(1) - x);
        let height = height.clamp(1, self.height.max(1) - y);
        let frames = self
            .frames
            .iter()
            .map(|frame| {
                let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
                for row in y..y + height {
                    let at = (row as usize * self.width as usize + x as usize) * 4;
                    pixels.extend_from_slice(&frame.pixels[at..at + width as usize * 4]);
                }
                AnimationFrame { pixels, duration: frame.duration }
            })
            .collect();
        Animation { width, height, frames, loops: self.loops }
    }

    /// Turned clockwise by `turns` quarter turns.
    pub fn rotated(&self, turns: u32) -> Animation {
        let turns = turns % 4;
        if turns == 0 {
            return self.clone();
        }
        let (sw, sh) = (self.width as usize, self.height as usize);
        let (w, h) = if turns == 2 { (sw, sh) } else { (sh, sw) };
        let frames = self
            .frames
            .iter()
            .map(|frame| {
                let mut pixels = vec![0u8; frame.pixels.len()];
                for y in 0..h {
                    for x in 0..w {
                        let (sx, sy) = match turns {
                            1 => (y, sh - 1 - x),
                            2 => (sw - 1 - x, sh - 1 - y),
                            _ => (sw - 1 - y, x),
                        };
                        pixels[(y * w + x) * 4..][..4].copy_from_slice(&frame.pixels[(sy * sw + sx) * 4..][..4]);
                    }
                }
                AnimationFrame { pixels, duration: frame.duration }
            })
            .collect();
        Animation { width: w as u32, height: h as u32, frames, loops: self.loops }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames of a few colours, moving, with see-through parts.
    fn sprites() -> Animation {
        let (w, h) = (24usize, 18usize);
        let colours = [[0u8, 0, 0, 0], [200, 20, 20, 255], [20, 200, 20, 255], [240, 240, 240, 255]];
        let frames = (0..6)
            .map(|k| AnimationFrame {
                pixels: (0..w * h)
                    .flat_map(|i| {
                        let (x, y) = (i % w, i / w);
                        colours[if (x + 2 * k) % w < 8 && y > k { 1 + (x + y) % 3 } else { (x * y + k) % 5 / 4 }]
                    })
                    .collect(),
                duration: Duration::from_millis([30, 70, 100][k % 3]),
            })
            .collect();
        Animation { width: w as u32, height: h as u32, frames, loops: 4 }
    }

    #[test]
    fn gif_to_webp_to_gif_keeps_frames_and_times() {
        let original = sprites();
        let gif = Animation::decode(&original.to_gif().unwrap()).unwrap();
        assert_eq!(gif, original);
        let webp = Animation::decode(&gif.to_webp(100).unwrap()).unwrap();
        assert_eq!(webp, original);
        // Lossy WebP of few colours is kept lossless.
        let lossy = Animation::decode(&gif.to_webp(75).unwrap()).unwrap();
        assert_eq!(lossy, original);
        let back = Animation::decode(&webp.to_gif().unwrap()).unwrap();
        assert_eq!(back, original);
        assert_eq!(back.duration(), Duration::from_millis(400));
    }

    #[test]
    fn apng_keeps_frames_times_and_loops() {
        let original = sprites();
        let png = Animation::decode(&original.to_png().unwrap()).unwrap();
        assert_eq!(png, original);
        let back = Animation::decode(&png.to_gif().unwrap()).unwrap();
        assert_eq!(back, original);
        let mut still = original.clone();
        still.frames.truncate(1);
        still.frames[0].duration = Duration::ZERO;
        still.loops = 0;
        let data = still.to_png().unwrap();
        assert_eq!(Animation::decode(&data).unwrap(), still);
        assert!(!data.windows(4).any(|w| w == b"acTL"));
    }

    #[test]
    fn webp_times_round_to_hundredths_in_gif() {
        let mut a = sprites();
        for (f, ms) in a.frames.iter_mut().zip([33, 33, 34, 15, 15, 120]) {
            f.duration = Duration::from_millis(ms);
        }
        let gif = Animation::decode(&a.to_gif().unwrap()).unwrap();
        let times: Vec<u64> = gif.frames.iter().map(|f| f.duration.as_millis() as u64).collect();
        assert_eq!(times, [30, 40, 30, 20, 10, 120]);
        assert_eq!(gif.duration(), a.duration());
    }

    #[test]
    fn resizes_crops_and_turns() {
        let a = sprites();
        let half = a.scaled(12);
        assert_eq!((half.width, half.height, half.frames.len()), (12, 9, 6));
        // An opaque pixel next to a see-through one keeps its colour.
        let pair = Animation {
            width: 2,
            height: 1,
            frames: vec![AnimationFrame { pixels: vec![10, 20, 200, 255, 0, 0, 0, 0], duration: Duration::ZERO }],
            loops: 0,
        };
        assert_eq!(pair.scaled(1).frames[0].pixels, [10, 20, 200, 128]);

        let crop = a.cropped(20, 10, 10, 10);
        assert_eq!((crop.width, crop.height), (4, 8));
        assert_eq!(crop.frames[0].pixels[..4], a.frames[0].pixels[(10 * 24 + 20) * 4..][..4]);
        let turned = a.rotated(1);
        assert_eq!((turned.width, turned.height), (18, 24));
        assert_eq!(turned.rotated(3), a);
        assert_eq!(a.rotated(2).rotated(2), a);
        assert_eq!(turned.frames[0].pixels[..4], a.frames[0].pixels[(17 * 24) * 4..][..4]);
    }

    #[test]
    fn bad_input_fails() {
        assert!(Animation::decode(b"").is_err());
        assert!(Animation::decode(b"RIFF\0\0\0\0WEBP").is_err());
        assert!(Animation::decode(b"GIF89a").is_err());
        let mut a = sprites();
        a.frames[2].pixels.pop();
        assert!(a.to_gif().is_err() && a.to_webp(50).is_err() && a.to_png().is_err());
        assert!(a.save("x.bmp").is_err());
    }
}
