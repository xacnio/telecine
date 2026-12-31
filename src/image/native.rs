//! Pictures through this crate's own codecs, each format known by its first
//! bytes: what Linux opens and saves, and what macOS hands over from ImageIO.

use std::path::Path;

use super::{Decoded, Format, Picture};
use crate::error::{Error, Result};

/// Extensions of camera raw files, which only Windows' and Apple's codecs read.
const RAW: [&str; 16] = ["arw", "cr2", "cr3", "crw", "dng", "erf", "kdc", "mrw", "nef", "nrw", "orf", "pef", "raf", "raw", "rw2", "srw"];

fn extension(path: &Path) -> String {
    path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase()
}

pub(super) fn open(path: &Path) -> Result<Picture> {
    let ext = extension(path);
    if RAW.contains(&ext.as_str()) {
        return Err(Error::Unsupported(format!("camera raw pictures (.{ext}) open only on Windows and macOS")));
    }
    decode(&std::fs::read(path)?)
}

/// Whether the file starts like a HEIF file: AVIF, HEIC or HEIF.
pub(super) fn is_heif(data: &[u8]) -> bool {
    if data.get(4..8) != Some(b"ftyp") {
        return false;
    }
    let size = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
    let brands = data.get(8..size.min(data.len()).min(64)).unwrap_or_default();
    brands.as_chunks::<4>().0.iter().any(|b| matches!(b, b"heic" | b"heix" | b"heim" | b"heis" | b"hevc" | b"mif1" | b"msf1" | b"avif" | b"avis" | b"miaf"))
}

/// A picture from a file's bytes, turned and converted to sRGB.
pub(super) fn decode(data: &[u8]) -> Result<Picture> {
    let decoded = if crate::png::is_png(data) {
        crate::png::decode(data)?
    } else if crate::jpeg::is_jpeg(data) {
        crate::jpeg::decode(data)?
    } else if crate::webp::is_webp(data) {
        let animation = crate::webp::decode(data, 1)?;
        let pixels = animation.frames.into_iter().next().map(|f| f.pixels).unwrap_or_default();
        let icc = crate::webp::icc_profile(data).map(<[u8]>::to_vec);
        Decoded { width: animation.width, height: animation.height, pixels, icc, orientation: 1 }
    } else if data.starts_with(b"GIF8") {
        let animation = crate::gif::decode(data, 1)?;
        let pixels = animation.frames.into_iter().next().map(|f| f.pixels).unwrap_or_default();
        Decoded { width: animation.width, height: animation.height, pixels, icc: None, orientation: 1 }
    } else if crate::bmp::is_bmp(data) {
        crate::bmp::decode(data)?
    } else if crate::tiff::is_tiff(data) {
        crate::tiff::decode(data)?
    } else if crate::ico::is_ico(data) {
        crate::ico::decode(data)?
    } else if is_heif(data) {
        return Err(Error::Unsupported("HEIC, HEIF and AVIF pictures open only on Windows and macOS for now".into()));
    } else if crate::jxl::is_jxl(data) {
        let animation = crate::jxl::decode(data, 1)?;
        let pixels = animation.frames.into_iter().next().map(|f| f.pixels).unwrap_or_default();
        Decoded { width: animation.width, height: animation.height, pixels, icc: None, orientation: 1 }
    } else if data.starts_with(b"II\xbc") {
        return Err(Error::Unsupported("JPEG XR pictures open only on Windows".into()));
    } else {
        return Err(Error::Unsupported("a picture in a format this crate doesn't read".into()));
    };
    let mut pixels = decoded.pixels;
    if let Some(icc) = &decoded.icc {
        crate::icc::to_srgb(icc, &mut pixels);
    }
    Ok(Picture { width: decoded.width, height: decoded.height, pixels }.oriented(decoded.orientation))
}

/// Saves by the extension of `path` with this crate's own encoders.
pub(super) fn save(picture: &Picture, path: &Path, quality: u8) -> Result<()> {
    let format = Format::of(path)?;
    let data = encode(picture, format, quality)?;
    std::fs::write(path, data).map_err(Error::Io)
}

/// The picture in `format`; transparency goes over white where the format
/// has none.
pub(super) fn encode(picture: &Picture, format: Format, quality: u8) -> Result<Vec<u8>> {
    let opaque = picture.opaque();
    let flattened;
    let p = if format.alpha() || opaque {
        picture
    } else {
        flattened = picture.over_white();
        &flattened
    };
    let (w, h, pixels) = (p.width, p.height, &p.pixels[..]);
    match format {
        Format::Png => crate::png::encode(w, h, pixels),
        Format::Jpeg => crate::jpeg::encode(w, h, pixels, quality),
        Format::Bmp => crate::bmp::encode(w, h, pixels),
        Format::Tiff => crate::tiff::encode(w, h, pixels, !opaque),
        Format::Gif => picture.gif(),
        Format::WebP => picture.webp(quality),
        Format::Jxl => picture.jxl(quality),
        Format::Avif => avif(p, quality),
        Format::Heif => Err(Error::Unsupported("HEIC and HEIF pictures save only on Windows and macOS".into())),
        Format::JpegXr => Err(Error::Unsupported("JPEG XR pictures save only on Windows".into())),
    }
}

/// An AVIF file through SVT-AV1 on the CPU.
#[cfg(all(target_os = "linux", feature = "svt-av1"))]
fn avif(picture: &Picture, quality: u8) -> Result<Vec<u8>> {
    use crate::heif::{nv12, quantizer, MAX_SIDE, MIN_SIDE};
    use crate::VideoCodec;
    let (w, h) = (picture.width, picture.height);
    if w > MAX_SIDE || h > MAX_SIDE {
        return Err(Error::Unsupported(format!("AVIF pictures are at most {MAX_SIDE} pixels a side here")));
    }
    let coded = (w.next_multiple_of(2).max(MIN_SIDE), h.next_multiple_of(2).max(MIN_SIDE));
    let qp = quantizer(VideoCodec::Av1, quality);
    let color = svt(&nv12(picture, coded, false), coded, qp)?;
    // Alpha a little finer than colour: edges show its errors.
    let alpha = (!picture.opaque()).then(|| svt(&nv12(picture, coded, true), coded, qp.saturating_sub(qp / 6))).transpose()?;
    Ok(crate::heif::write(VideoCodec::Av1, &color, alpha.as_ref(), (w, h)))
}

/// One NV12 frame through SVT-AV1 at a constant quantizer.
#[cfg(all(target_os = "linux", feature = "svt-av1"))]
fn svt(planes: &[u8], coded: (u32, u32), qp: u8) -> Result<crate::heif::Item> {
    use crate::soft::{Library, Preset, SoftCodec};
    let mut codec = SoftCodec::new(Library::Svt, coded.0, coded.1, 30, 1, Preset::Medium, (crate::RateControl::ConstantQp(qp), 0))?;
    let (luma, chroma) = planes.split_at(coded.0 as usize * coded.1 as usize);
    let mut packets = Vec::new();
    // SAFETY: The planes hold `coded` luma and half as many chroma rows of
    // `coded.0` bytes each, alive through the call.
    unsafe { codec.encode(luma.as_ptr(), coded.0 as usize, chroma.as_ptr(), coded.0 as usize, 0, &mut packets)? };
    while let Some(packet) = codec.drain()? {
        packets.push(packet);
    }
    let packet = packets.into_iter().next().ok_or(Error::Unsupported("SVT-AV1 made no picture".into()))?;
    let mut sets = crate::bitstream::ParameterSets { av1_size: Some(coded), ..Default::default() };
    let mut data = Vec::new();
    crate::bitstream::to_sample(crate::VideoCodec::Av1, &packet.data, &mut sets, &mut data);
    let config = crate::bitstream::av1c(&sets).ok_or(Error::Unsupported("SVT-AV1 gave no sequence header".into()))?;
    Ok(crate::heif::Item { config, data, coded })
}

#[cfg(not(all(target_os = "linux", feature = "svt-av1")))]
fn avif(_picture: &Picture, _quality: u8) -> Result<Vec<u8>> {
    Err(Error::Unsupported("AVIF pictures save on Windows and macOS, and on Linux when built with the svt-av1 feature".into()))
}
