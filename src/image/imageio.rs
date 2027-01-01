//! macOS: pictures read and written by ImageIO, drawn through CoreGraphics
//! into sRGB. PNG, WebP and GIF go through this crate's codecs, which keep
//! transparency exact where ImageIO premultiplies it; so do formats ImageIO
//! doesn't write.

#![allow(non_upper_case_globals, non_snake_case)]

use std::ffi::c_void;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use super::{native, Format, Picture, MAX_PIXELS};
use crate::error::{Error, Result};
use crate::macos::ffi::{kCFNumberSInt32Type, CFDictionaryGetValue, CFNumberGetValue, CFTypeRef, Cf};

#[repr(C)]
#[derive(Clone, Copy)]
struct CGRect {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}

/// `CGImageAlphaInfo` and `CGBitmapInfo` values.
const kCGImageAlphaPremultipliedFirst: u32 = 2;
const kCGImageAlphaFirst: u32 = 4;
const kCGImageAlphaNoneSkipFirst: u32 = 6;
const kCGBitmapByteOrder32Little: u32 = 2 << 12;
const kCGRenderingIntentDefault: i32 = 0;
/// TIFF's LZW compression.
const TIFF_LZW: i32 = 5;

#[link(name = "ImageIO", kind = "framework")]
unsafe extern "C" {
    static kCGImagePropertyOrientation: CFTypeRef;
    static kCGImagePropertyTIFFDictionary: CFTypeRef;
    static kCGImagePropertyTIFFCompression: CFTypeRef;
    static kCGImageDestinationLossyCompressionQuality: CFTypeRef;
    fn CGImageSourceCreateWithData(data: CFTypeRef, options: CFTypeRef) -> CFTypeRef;
    fn CGImageSourceGetCount(source: CFTypeRef) -> usize;
    fn CGImageSourceCreateImageAtIndex(source: CFTypeRef, index: usize, options: CFTypeRef) -> CFTypeRef;
    fn CGImageSourceCopyPropertiesAtIndex(source: CFTypeRef, index: usize, options: CFTypeRef) -> CFTypeRef;
    fn CGImageDestinationCreateWithURL(url: CFTypeRef, kind: CFTypeRef, count: usize, options: CFTypeRef) -> CFTypeRef;
    fn CGImageDestinationAddImage(destination: CFTypeRef, image: CFTypeRef, properties: CFTypeRef);
    fn CGImageDestinationFinalize(destination: CFTypeRef) -> bool;
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    static kCGColorSpaceSRGB: CFTypeRef;
    fn CGColorSpaceCreateWithName(name: CFTypeRef) -> CFTypeRef;
    fn CGImageGetWidth(image: CFTypeRef) -> usize;
    fn CGImageGetHeight(image: CFTypeRef) -> usize;
    fn CGBitmapContextCreate(data: *mut c_void, width: usize, height: usize, bits: usize, row: usize, space: CFTypeRef, info: u32) -> CFTypeRef;
    fn CGContextDrawImage(context: CFTypeRef, rect: CGRect, image: CFTypeRef);
    fn CGDataProviderCreateWithCFData(data: CFTypeRef) -> CFTypeRef;
    fn CGImageCreate(
        width: usize,
        height: usize,
        bits_per_component: usize,
        bits_per_pixel: usize,
        row: usize,
        space: CFTypeRef,
        info: u32,
        provider: CFTypeRef,
        decode: *const f64,
        interpolate: bool,
        intent: i32,
    ) -> CFTypeRef;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFDataCreate(allocator: CFTypeRef, bytes: *const u8, length: isize) -> CFTypeRef;
    fn CFURLCreateFromFileSystemRepresentation(allocator: CFTypeRef, path: *const u8, length: isize, directory: u8) -> CFTypeRef;
}

fn failed(context: &'static str) -> Error {
    Error::Os { context, message: "ImageIO returned nothing".into() }
}

pub(super) fn open(path: &Path) -> Result<Picture> {
    let data = std::fs::read(path)?;
    let own = crate::png::is_png(&data) || crate::webp::is_webp(&data) || data.starts_with(b"GIF8");
    if own || crate::jxl::is_jxl(&data) || crate::jxr::is_jxr(&data) {
        return native::decode(&data);
    }
    // What ImageIO can't read may still be a format this crate's codecs
    // take; AVIF before macOS 13 goes to the video decoders.
    decode(&data).or_else(|err| {
        native::decode(&data).map_err(|own| match native::is_heif(&data) {
            true => Error::Unsupported(format!("{}; {}", reason(&err), reason(&own))),
            false => err,
        })
    })
}

/// What an error says, without its kind.
fn reason(err: &Error) -> String {
    match err {
        Error::Unsupported(why) => why.clone(),
        err => err.to_string(),
    }
}

/// A picture through ImageIO: drawn into sRGB, then turned by its orientation.
fn decode(data: &[u8]) -> Result<Picture> {
    // SAFETY: Each call gets live CF objects; the bitmap context draws into
    // `pixels`, which holds `height` rows of `width * 4` bytes and outlives it.
    unsafe {
        let bytes = Cf::owned(CFDataCreate(std::ptr::null(), data.as_ptr(), data.len() as isize)).ok_or(failed("Copying the picture"))?;
        let source = Cf::owned(CGImageSourceCreateWithData(bytes.0, std::ptr::null()))
            .ok_or(Error::Unsupported("a picture macOS doesn't read".into()))?;
        if CGImageSourceGetCount(source.0) == 0 {
            return Err(Error::Unsupported("a picture macOS doesn't read".into()));
        }
        let image = Cf::owned(CGImageSourceCreateImageAtIndex(source.0, 0, std::ptr::null()))
            .ok_or(Error::Unsupported("a picture macOS can't decode".into()))?;
        let (width, height) = (CGImageGetWidth(image.0), CGImageGetHeight(image.0));
        if width == 0 || height == 0 || width as u64 * height as u64 > MAX_PIXELS {
            return Err(Error::Unsupported(format!("a {width}x{height} picture")));
        }
        let mut orientation = 1i32;
        if let Some(properties) = Cf::owned(CGImageSourceCopyPropertiesAtIndex(source.0, 0, std::ptr::null())) {
            let value = CFDictionaryGetValue(properties.0, kCGImagePropertyOrientation);
            if !value.is_null() {
                CFNumberGetValue(value, kCFNumberSInt32Type, (&raw mut orientation).cast());
            }
        }
        let space = Cf::owned(CGColorSpaceCreateWithName(kCGColorSpaceSRGB)).ok_or(failed("Making an sRGB colour space"))?;
        let mut pixels = vec![0u8; width * height * 4];
        let context = Cf::owned(CGBitmapContextCreate(
            pixels.as_mut_ptr().cast(),
            width,
            height,
            8,
            width * 4,
            space.0,
            kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little,
        ))
        .ok_or(failed("Making a bitmap context"))?;
        CGContextDrawImage(context.0, CGRect { x: 0.0, y: 0.0, width: width as f64, height: height as f64 }, image.0);
        drop(context);
        unpremultiply(&mut pixels);
        let picture = Picture { width: width as u32, height: height as u32, pixels };
        Ok(picture.oriented(orientation.clamp(1, 8) as u16))
    }
}

/// Premultiplied BGRA back to plain.
fn unpremultiply(pixels: &mut [u8]) {
    for px in pixels.as_chunks_mut::<4>().0 {
        let a = px[3] as u32;
        if a > 0 && a < 255 {
            for c in &mut px[..3] {
                *c = ((*c as u32 * 255 + a / 2) / a).min(255) as u8;
            }
        }
    }
}

/// Saves JPEG, TIFF, HEIC and AVIF through ImageIO, the rest with this
/// crate's encoders.
pub(super) fn save(picture: &Picture, path: &Path, quality: u8) -> Result<()> {
    let format = Format::of(path)?;
    let kind = match format {
        Format::Jpeg => c"public.jpeg",
        Format::Tiff => c"public.tiff",
        Format::Heif => c"public.heic",
        Format::Avif => c"public.avif",
        _ => return native::save(picture, path, quality),
    };
    let opaque = picture.opaque();
    let flattened;
    let p = if format.alpha() || opaque {
        picture
    } else {
        flattened = picture.over_white();
        &flattened
    };
    let result = write(p, path, kind, format, quality, opaque || !format.alpha());
    if result.is_err() {
        let _ = std::fs::remove_file(path);
    }
    match result {
        // A Mac without the encoder has the CPU's: this crate's for HEIC, SVT-AV1 for AVIF when built in.
        Err(err) if matches!(format, Format::Avif | Format::Heif) => {
            native::save(picture, path, quality).map_err(|own| Error::Unsupported(format!("{}; {}", reason(&err), reason(&own))))
        }
        result => result,
    }
}

fn write(picture: &Picture, path: &Path, kind: &std::ffi::CStr, format: Format, quality: u8, opaque: bool) -> Result<()> {
    let (width, height) = (picture.width as usize, picture.height as usize);
    let alpha = if opaque { kCGImageAlphaNoneSkipFirst } else { kCGImageAlphaFirst };
    // SAFETY: Each call gets live CF objects; CFData copies the pixels.
    unsafe {
        let bytes = Cf::owned(CFDataCreate(std::ptr::null(), picture.pixels.as_ptr(), picture.pixels.len() as isize))
            .ok_or(failed("Copying the picture"))?;
        let provider = Cf::owned(CGDataProviderCreateWithCFData(bytes.0)).ok_or(failed("Making a data provider"))?;
        let space = Cf::owned(CGColorSpaceCreateWithName(kCGColorSpaceSRGB)).ok_or(failed("Making an sRGB colour space"))?;
        let image = Cf::owned(CGImageCreate(
            width,
            height,
            8,
            32,
            width * 4,
            space.0,
            alpha | kCGBitmapByteOrder32Little,
            provider.0,
            std::ptr::null(),
            false,
            kCGRenderingIntentDefault,
        ))
        .ok_or(failed("Making the picture"))?;
        let name = path.as_os_str().as_bytes();
        let url = Cf::owned(CFURLCreateFromFileSystemRepresentation(std::ptr::null(), name.as_ptr(), name.len() as isize, 0))
            .ok_or(failed("Naming the file"))?;
        let kind_name = Cf::string(kind);
        let Some(destination) = Cf::owned(CGImageDestinationCreateWithURL(url.0, kind_name.0, 1, std::ptr::null())) else {
            let what = kind.to_str().unwrap_or("this kind").trim_start_matches("public.");
            return Err(Error::Unsupported(format!("this macOS writes no {what} pictures")));
        };
        let properties = match format {
            Format::Tiff => {
                let lzw = Cf::i32(TIFF_LZW);
                let tiff = Cf::dictionary(&[(kCGImagePropertyTIFFCompression, lzw.0)]);
                Cf::dictionary(&[(kCGImagePropertyTIFFDictionary, tiff.0)])
            }
            _ => {
                let q = Cf::f64(quality.clamp(1, 100) as f64 / 100.0);
                Cf::dictionary(&[(kCGImageDestinationLossyCompressionQuality, q.0)])
            }
        };
        CGImageDestinationAddImage(destination.0, image.0, properties.0);
        if !CGImageDestinationFinalize(destination.0) {
            return Err(Error::Os { context: "Writing the picture", message: "ImageIO couldn't finish the file".into() });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpremultiplies() {
        let mut px = [64, 32, 0, 128, 10, 20, 30, 255, 0, 0, 0, 0];
        unpremultiply(&mut px);
        assert_eq!(px, [128, 64, 0, 128, 10, 20, 30, 255, 0, 0, 0, 0]);
    }
}
