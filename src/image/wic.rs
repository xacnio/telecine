//! Windows: pictures loaded and saved with the Windows Imaging Component,
//! WebP, JPEG XL and JPEG XR through this crate's codecs and HEIF on the GPU
//! first.

use std::path::Path;

use windows::Win32::Foundation::{GENERIC_READ, GENERIC_WRITE, WINCODEC_ERR_COMPONENTNOTFOUND};
use windows::Win32::Graphics::Imaging::*;
use windows::Win32::System::Com::StructuredStorage::{PropVariantClear, IPropertyBag2, PROPBAG2, PROPVARIANT};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
use windows::Win32::System::Variant::{VARENUM, VARIANT, VARIANT_0_0_0, VT_R4, VT_UI1, VT_UI2};
use windows::core::{GUID, HSTRING, PWSTR};

use super::{Format, Picture};
use crate::error::{Context, Error, Result};

impl Picture {
    /// Saves as AVIF or HEIC through the GPU's encoder, AVIF through the
    /// crate's own where the GPU and SVT-AV1 can't.
    fn save_heif(&self, path: &Path, codec: crate::VideoCodec, quality: u8) -> Result<()> {
        let data = match crate::still::heif(self, codec, quality) {
            Err(_) if codec == crate::VideoCodec::Av1 => crate::av1enc::avif(self, quality)?,
            data => data?,
        };
        std::fs::write(path, data).map_err(Error::Io)
    }

    /// [`Picture::open`] on Windows.
    pub(super) fn open_windows(path: &Path) -> Result<Picture> {
        crate::mf::com_any();
        if is_webp(path) {
            let file = std::fs::read(path)?;
            let own = crate::webp::decode(&file, 1).map(|animation| {
                let frame = animation.frames.into_iter().next().map(|f| f.pixels).unwrap_or_default();
                let mut picture = Picture { width: animation.width, height: animation.height, pixels: frame };
                if let Some(icc) = crate::webp::icc_profile(&file) {
                    let _ = picture.convert_profile(icc);
                }
                picture
            });
            // Windows' own codec, if it has one, gets what this one can't read.
            return own.or_else(|err| Self::open_wic(path).map_err(|_| err));
        }
        if is_jxl(path) {
            let file = std::fs::read(path)?;
            let own = crate::jxl::decode(&file, 1).map(|animation| {
                let frame = animation.frames.into_iter().next().map(|f| f.pixels).unwrap_or_default();
                Picture { width: animation.width, height: animation.height, pixels: frame }
            });
            return own.or_else(|err| Self::open_wic(path).map_err(|_| err));
        }
        if is_jxr(path) {
            let file = std::fs::read(path)?;
            let own = crate::jxr::decode(&file).map(|decoded| {
                let mut picture = Picture { width: decoded.width, height: decoded.height, pixels: decoded.pixels };
                if let Some(icc) = &decoded.icc {
                    let _ = picture.convert_profile(icc);
                }
                picture.oriented(decoded.orientation)
            });
            return own.or_else(|err| Self::open_wic(path).map_err(|_| err));
        }
        // HEIF pictures are decoded on the GPU first: that needs no
        // extension and keeps their transparency.
        let mut gpu = None;
        if is_heif(path) {
            let file = std::fs::read(path)?;
            match crate::still::open_heif(&file) {
                Ok(picture) => return Ok(picture),
                Err(err) => gpu = Some(err),
            }
        }
        match Self::open_wic(path) {
            Err(Error::Unsupported(missing)) if gpu.is_some() => {
                Err(Error::Unsupported(format!("{missing}; the GPU couldn't decode it either: {}", gpu.unwrap_or(Error::Unsupported(String::new())))))
            }
            other => other,
        }
    }

    fn open_wic(path: &Path) -> Result<Picture> {
        unsafe {
            let factory: IWICImagingFactory =
                CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).context("Loading WIC")?;
            let decoder = match factory.CreateDecoderFromFilename(
                &HSTRING::from(path.as_os_str()),
                None,
                GENERIC_READ,
                WICDecodeMetadataCacheOnDemand,
            ) {
                Ok(decoder) => decoder,
                Err(err) if err.code() == WINCODEC_ERR_COMPONENTNOTFOUND => return Err(missing(path)),
                Err(err) => return Err(Error::Windows { context: "Opening the picture", source: err }),
            };
            let frame = decoder.GetFrame(0).map_err(|err| match err.code() {
                WINCODEC_ERR_COMPONENTNOTFOUND => missing(path),
                _ => Error::Windows { context: "Reading the picture", source: err },
            })?;
            let converter = factory.CreateFormatConverter()?;
            converter.Initialize(&frame, &GUID_WICPixelFormat32bppBGRA, WICBitmapDitherTypeNone, None, 0.0, WICBitmapPaletteTypeCustom)?;
            let source: IWICBitmapSource = match to_srgb(&factory, &frame, &converter) {
                Some(transform) => transform.into(),
                None => converter.into(),
            };
            let (mut width, mut height) = (0, 0);
            source.GetSize(&mut width, &mut height)?;
            if width == 0 || height == 0 {
                return Err(Error::Unsupported("an empty picture".into()));
            }
            let mut pixels = vec![0u8; width as usize * height as usize * 4];
            source.CopyPixels(std::ptr::null(), width * 4, &mut pixels).context("Reading the picture")?;
            Ok(Picture { width, height, pixels }.oriented(orientation(&frame)))
        }
    }

    /// [`Picture::save_with_quality`] on Windows.
    pub(super) fn save_windows(&self, path: &Path, quality: u8) -> Result<()> {
        let format = Format::of(path)?;
        match format {
            Format::Gif => return self.save_gif(path),
            Format::WebP => return self.save_webp(path, quality),
            Format::Jxl => return std::fs::write(path, self.jxl(quality)?).map_err(Error::Io),
            Format::JpegXr => {
                let data = crate::jxr::encode(self.width, self.height, &self.pixels, quality.clamp(1, 100))?;
                return std::fs::write(path, data).map_err(Error::Io);
            }
            Format::Avif => return self.save_heif(path, crate::VideoCodec::Av1, quality),
            Format::Heif => return self.save_heif(path, crate::VideoCodec::Hevc, quality),
            _ => {}
        }
        let opaque = self.opaque();
        let flattened;
        let picture = if format.alpha() || opaque {
            self
        } else {
            flattened = self.over_white();
            &flattened
        };
        let container = match format {
            Format::Jpeg => GUID_ContainerFormatJpeg,
            Format::Png => GUID_ContainerFormatPng,
            Format::Bmp => GUID_ContainerFormatBmp,
            Format::Tiff => GUID_ContainerFormatTiff,
            Format::Gif | Format::WebP | Format::Jxl | Format::Avif | Format::Heif | Format::JpegXr => unreachable!(),
        };
        crate::mf::com_any();
        let result = unsafe { picture.write(path, &container, quality, opaque || !format.alpha()) };
        if result.is_err() {
            let _ = std::fs::remove_file(path);
        }
        result
    }

    unsafe fn write(&self, path: &Path, container: &GUID, quality: u8, opaque: bool) -> Result<()> {
        unsafe {
            let factory: IWICImagingFactory =
                CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).context("Loading WIC")?;
            let bitmap = factory.CreateBitmapFromMemory(
                self.width,
                self.height,
                &GUID_WICPixelFormat32bppBGRA,
                self.width * 4,
                &self.pixels,
            )?;
            let encoder = match factory.CreateEncoder(container, std::ptr::null()) {
                Ok(encoder) => encoder,
                Err(err) if err.code() == WINCODEC_ERR_COMPONENTNOTFOUND => return Err(missing(path)),
                Err(err) => return Err(Error::Windows { context: "Loading the picture encoder", source: err }),
            };
            let stream = factory.CreateStream()?;
            stream.InitializeFromFilename(&HSTRING::from(path.as_os_str()), GENERIC_WRITE.0).context("Creating the picture")?;
            encoder.Initialize(&stream, WICBitmapEncoderNoCache)?;
            let (mut frame, mut options) = (None, None);
            encoder.CreateNewFrame(&mut frame, &mut options)?;
            let frame = frame.ok_or(Error::Unsupported("no picture frame".into()))?;
            if let Some(options) = &options {
                set_option(options, "ImageQuality", VT_R4, |v| v.fltVal = quality.clamp(1, 100) as f32 / 100.0);
                if quality >= 90 {
                    // 4:4:4, which keeps the edges of text and lines sharp.
                    set_option(options, "JpegYCrCbSubsampling", VT_UI1, |v| v.bVal = 3);
                }
            }
            frame.Initialize(options.as_ref()).context("Setting up the picture encoder")?;
            frame.SetSize(self.width, self.height)?;
            let mut format = if opaque { GUID_WICPixelFormat24bppBGR } else { GUID_WICPixelFormat32bppBGRA };
            frame.SetPixelFormat(&mut format)?;
            if format == GUID_WICPixelFormat32bppBGRA {
                frame.WriteSource(&bitmap, std::ptr::null()).context("Encoding the picture")?;
            } else {
                let converter = factory.CreateFormatConverter()?;
                converter.Initialize(&bitmap, &format, WICBitmapDitherTypeNone, None, 0.0, WICBitmapPaletteTypeCustom)?;
                frame.WriteSource(&converter, std::ptr::null()).context("Encoding the picture")?;
            }
            frame.Commit().context("Encoding the picture")?;
            encoder.Commit().context("Writing the picture")?;
        }
        Ok(())
    }
}

/// Which codec a picture would need, for when Windows has none.
fn missing(path: &Path) -> Error {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    let hint = match ext.as_str() {
        "heic" | "heif" | "hif" => "; install HEIF Image Extensions and HEVC Video Extensions from the Microsoft Store",
        "avif" => "; install HEIF Image Extensions and AV1 Video Extension from the Microsoft Store",
        _ => "",
    };
    Error::Unsupported(format!("Windows has no codec for this .{ext} picture{hint}"))
}

/// Whether the file starts like JPEG XL.
fn is_jxl(path: &Path) -> bool {
    use std::io::Read;
    let mut head = [0u8; 12];
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(_) => return false,
    };
    let read = file.read(&mut head).unwrap_or(0);
    crate::jxl::is_jxl(&head[..read])
}

/// Whether the file starts like JPEG XR.
fn is_jxr(path: &Path) -> bool {
    use std::io::Read;
    let mut head = [0u8; 4];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut head)).is_ok() && crate::jxr::is_jxr(&head)
}

/// Whether the file starts like a WebP file.
fn is_webp(path: &Path) -> bool {
    use std::io::Read;
    let mut head = [0u8; 12];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut head)).is_ok() && crate::webp::is_webp(&head)
}

/// Whether the file starts like a HEIF file: AVIF, HEIC or HEIF.
fn is_heif(path: &Path) -> bool {
    use std::io::Read;
    let mut head = [0u8; 64];
    let Ok(read) = std::fs::File::open(path).and_then(|mut f| f.read(&mut head)) else { return false };
    let head = &head[..read];
    if head.get(4..8) != Some(b"ftyp") {
        return false;
    }
    let size = u32::from_be_bytes(head[..4].try_into().unwrap_or_default()) as usize;
    let brands = head.get(8..size.min(head.len())).unwrap_or_default();
    brands.as_chunks::<4>().0.iter().any(|b| matches!(b, b"heic" | b"heix" | b"heim" | b"heis" | b"mif1" | b"avif" | b"miaf"))
}

impl Picture {
    /// Converts the colours from an ICC profile's to sRGB.
    pub(super) fn convert_profile_windows(&mut self, icc: &[u8]) -> Result<()> {
        // SAFETY: WIC calls on live objects; the bitmap is copied from `pixels`
        // before they are written.
        unsafe {
            let factory: IWICImagingFactory =
                CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).context("Loading WIC")?;
            let profile = factory.CreateColorContext()?;
            profile.InitializeFromMemory(icc).context("Reading the picture's colour profile")?;
            let srgb = factory.CreateColorContext()?;
            srgb.InitializeFromExifColorSpace(1)?;
            let bitmap =
                factory.CreateBitmapFromMemory(self.width, self.height, &GUID_WICPixelFormat32bppBGRA, self.width * 4, &self.pixels)?;
            let transform = factory.CreateColorTransformer()?;
            transform.Initialize(&bitmap, &profile, &srgb, &GUID_WICPixelFormat32bppBGRA).context("Converting the picture's colours")?;
            transform.CopyPixels(std::ptr::null(), self.width * 4, &mut self.pixels).context("Converting the picture's colours")?;
        }
        Ok(())
    }
}

/// The frame's colours converted from its embedded profile to sRGB, when it
/// has one.
unsafe fn to_srgb(factory: &IWICImagingFactory, frame: &IWICBitmapFrameDecode, source: &IWICFormatConverter) -> Option<IWICColorTransform> {
    unsafe {
        let mut count = 0;
        frame.GetColorContexts(&mut [], &mut count).ok()?;
        if count == 0 {
            return None;
        }
        let mut contexts: Vec<Option<IWICColorContext>> = (0..count).map(|_| factory.CreateColorContext().ok()).collect();
        frame.GetColorContexts(&mut contexts, &mut count).ok()?;
        let profile = contexts.into_iter().flatten().find(|c| c.GetType().is_ok_and(|t| t == WICColorContextProfile))?;
        let srgb = factory.CreateColorContext().ok()?;
        srgb.InitializeFromExifColorSpace(1).ok()?;
        let transform = factory.CreateColorTransformer().ok()?;
        transform.Initialize(source, &profile, &srgb, &GUID_WICPixelFormat32bppBGRA).ok()?;
        Some(transform)
    }
}

/// The frame's Exif orientation, 1 when it has none.
unsafe fn orientation(frame: &IWICBitmapFrameDecode) -> u16 {
    unsafe {
        let Ok(reader) = frame.GetMetadataQueryReader() else { return 1 };
        let mut value = PROPVARIANT::default();
        if reader.GetMetadataByName(&HSTRING::from("System.Photo.Orientation"), &mut value).is_err() {
            return 1;
        }
        let inner = &value.Anonymous.Anonymous;
        let orientation = if inner.vt == VT_UI2 { inner.Anonymous.uiVal } else { 1 };
        let _ = PropVariantClear(&mut value);
        orientation
    }
}

/// Sets an encoder option of a plain number type, where the encoder has it.
unsafe fn set_option(options: &IPropertyBag2, name: &str, vt: VARENUM, fill: impl FnOnce(&mut VARIANT_0_0_0)) {
    let mut name: Vec<u16> = name.encode_utf16().chain([0]).collect();
    let bag = PROPBAG2 { pstrName: PWSTR(name.as_mut_ptr()), ..Default::default() };
    let mut value = VARIANT::default();
    // SAFETY: A number variant needs no clearing.
    unsafe {
        let inner = &mut *value.Anonymous.Anonymous;
        inner.vt = vt;
        fill(&mut inner.Anonymous);
        let _ = options.Write(1, &bag, &value);
    }
}

#[cfg(test)]
mod tests {
    use super::super::native;
    use super::*;

    /// Gradients, hard edges and noise; see-through in parts when `alpha`.
    fn pattern(w: u32, h: u32, alpha: bool) -> Picture {
        let mut s = w * 7919 + h;
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                let edge = if (x / 8 + y / 8) % 2 == 0 { 40 } else { 200 };
                let a = if alpha { [255, 0, 128, 7][((x / 5 + y / 3) % 4) as usize] } else { 255 };
                pixels.extend_from_slice(&[(x * 255 / w.max(1)) as u8, edge, (s % 256) as u8, a]);
            }
        }
        Picture { width: w, height: h, pixels }
    }

    fn temp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("telecine-{}-{name}", std::process::id()))
    }

    fn largest_difference(a: &Picture, b: &Picture) -> u8 {
        assert_eq!((a.width, a.height), (b.width, b.height));
        a.pixels.iter().zip(&b.pixels).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0)
    }

    /// Files this crate writes read back alike through Windows' codecs and
    /// this crate's, and so do the files Windows writes.
    #[test]
    fn own_codecs_agree_with_wic() {
        crate::mf::com_any();
        for (w, h) in [(1, 1), (61, 37), (256, 200)] {
            for alpha in [false, true] {
                let p = pattern(w, h, alpha);
                for (ext, format, tolerance) in [("png", Format::Png, 0), ("bmp", Format::Bmp, 0), ("tif", Format::Tiff, 0), ("jpg", Format::Jpeg, 2)] {
                    let path = temp(&format!("{w}x{h}-{alpha}.{ext}"));
                    let data = native::encode(&p, format, 90).unwrap();
                    std::fs::write(&path, &data).unwrap();
                    let wic = Picture::open_wic(&path);
                    let _ = std::fs::remove_file(&path);
                    let own = native::decode(&data).unwrap();
                    let wic = wic.unwrap_or_else(|e| panic!("Windows reading our {ext}: {e}"));
                    assert!(largest_difference(&wic, &own) <= tolerance, "our {ext}, {w}x{h}, alpha {alpha}");
                    if tolerance == 0 {
                        let expected = if format.alpha() { p.clone() } else { p.over_white() };
                        assert_eq!(own, expected, "our {ext}, {w}x{h}, alpha {alpha}");
                    }
                    p.save_windows(&path, 90).unwrap();
                    let data = std::fs::read(&path).unwrap();
                    let wic = Picture::open_wic(&path).unwrap();
                    let _ = std::fs::remove_file(&path);
                    let own = native::decode(&data).unwrap_or_else(|e| panic!("reading Windows' {ext}: {e}"));
                    assert!(largest_difference(&wic, &own) <= tolerance, "Windows' {ext}, {w}x{h}, alpha {alpha}");
                }
            }
        }
    }
}
