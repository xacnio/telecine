//! Pictures through this crate's own codecs, each format known by its first
//! bytes: what Linux opens and saves, and what macOS hands over from ImageIO.

use std::path::Path;

use super::{Decoded, Format, Picture};
use crate::error::{Error, Result};
use crate::VideoCodec;

/// Extensions of camera raw files, which Windows' and Apple's codecs read,
/// and LibRaw on Linux.
pub(super) const RAW: [&str; 16] = ["arw", "cr2", "cr3", "crw", "dng", "erf", "kdc", "mrw", "nef", "nrw", "orf", "pef", "raf", "raw", "rw2", "srw"];

fn extension(path: &Path) -> String {
    path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase()
}

pub(super) fn open(path: &Path) -> Result<Picture> {
    let ext = extension(path);
    if RAW.contains(&ext.as_str()) {
        return raw(path);
    }
    decode(&std::fs::read(path)?)
}

#[cfg(target_os = "linux")]
fn raw(path: &Path) -> Result<Picture> {
    super::raw::open(path)
}

#[cfg(not(target_os = "linux"))]
fn raw(path: &Path) -> Result<Picture> {
    let ext = extension(path);
    Err(Error::Unsupported(format!("camera raw pictures (.{ext}) open here only through the system's codecs")))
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
        return open_heif(data);
    } else if crate::jxl::is_jxl(data) {
        let animation = crate::jxl::decode(data, 1)?;
        let pixels = animation.frames.into_iter().next().map(|f| f.pixels).unwrap_or_default();
        Decoded { width: animation.width, height: animation.height, pixels, icc: None, orientation: 1 }
    } else if crate::jxr::is_jxr(data) {
        crate::jxr::decode(data)?
    } else {
        return Err(Error::Unsupported("a picture in a format this crate doesn't read".into()));
    };
    let mut pixels = decoded.pixels;
    if let Some(icc) = &decoded.icc {
        crate::icc::to_srgb(icc, &mut pixels);
    }
    Ok(Picture { width: decoded.width, height: decoded.height, pixels }.oriented(decoded.orientation))
}

/// A HEIF picture through the system's video decoders.
#[cfg(not(windows))]
fn open_heif(data: &[u8]) -> Result<Picture> {
    super::heif_decode::open(data)
}

#[cfg(windows)]
fn open_heif(data: &[u8]) -> Result<Picture> {
    crate::still::open_heif(data)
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
        // The crate's own AV1 encoder where no other takes the picture.
        Format::Avif => encode_heif(p, VideoCodec::Av1, quality).or_else(|_| crate::av1enc::avif(p, quality)),
        Format::Heif => encode_heif(p, VideoCodec::Hevc, quality),
        Format::JpegXr => crate::jxr::encode(w, h, pixels, quality.clamp(1, 100)),
    }
}

/// An AVIF or HEIC file through the GPU's encoder on Linux (VA-API), else
/// the CPU's: SVT-AV1, or this crate's HEVC encoder.
#[cfg(not(windows))]
fn encode_heif(picture: &Picture, codec: VideoCodec, quality: u8) -> Result<Vec<u8>> {
    use crate::heif::{nv12, quantizer, MAX_SIDE, MIN_SIDE};
    let (w, h) = (picture.width, picture.height);
    if w > MAX_SIDE || h > MAX_SIDE {
        return Err(Error::Unsupported(format!("AVIF and HEIC pictures are at most {MAX_SIDE} pixels a side here")));
    }
    let coded = (w.next_multiple_of(2).max(MIN_SIDE), h.next_multiple_of(2).max(MIN_SIDE));
    let qp = quantizer(codec, quality);
    // The GPU until it fails, then the CPU.
    let gpu_failed = std::cell::RefCell::new(None::<Error>);
    let item = |alpha: bool, qp: u8| {
        let planes = nv12(picture, coded, alpha);
        #[cfg(target_os = "linux")]
        if gpu_failed.borrow().is_none() {
            match va(codec, &planes, coded, qp) {
                Ok(item) => return Ok(item),
                Err(err) => *gpu_failed.borrow_mut() = Some(err),
            }
        }
        soft(codec, &planes, coded, qp).map_err(|err| match (gpu_failed.borrow().as_ref(), err) {
            (Some(gpu), Error::Unsupported(cpu)) => {
                Error::Unsupported(format!("{cpu}, and the GPU's encoder failed ({gpu})"))
            }
            (_, err) => err,
        })
    };
    let color = item(false, qp)?;
    // Alpha a little finer than colour: edges show its errors.
    let alpha = (!picture.opaque()).then(|| item(true, qp.saturating_sub(qp / 6))).transpose()?;
    Ok(crate::heif::write(codec, &color, alpha.as_ref(), (w, h)))
}

/// One NV12 frame through VA-API at a constant quantizer.
#[cfg(target_os = "linux")]
fn va(codec: VideoCodec, planes: &[u8], coded: (u32, u32), qp: u8) -> Result<crate::heif::Item> {
    let rate = (crate::RateControl::ConstantQp(qp), 0);
    let mut encoder = crate::linux::va::encode::VaVideo::open(codec, coded.0, coded.1, 30, 1, rate, false)?;
    let (luma, chroma) = planes.split_at(coded.0 as usize * coded.1 as usize);
    let mut packets = Vec::new();
    // SAFETY: The planes hold `coded` luma and half as many chroma rows of
    // `coded.0` bytes each, alive through the call.
    unsafe { encoder.encode(luma.as_ptr(), coded.0 as usize, chroma.as_ptr(), coded.0 as usize, 0, &mut packets)? };
    item_of(codec, encoder.name(), packets, coded)
}

/// One NV12 frame through a CPU encoder at a constant quantizer. HEVC
/// takes this crate's own even with x265 built in: its files come out
/// smaller at the same PSNR.
#[cfg(not(windows))]
fn soft(codec: VideoCodec, planes: &[u8], coded: (u32, u32), qp: u8) -> Result<crate::heif::Item> {
    match codec {
        VideoCodec::Hevc => crate::hevcenc::heif_item(planes, coded, qp),
        _ => svt(planes, coded, qp),
    }
}

#[cfg(all(not(windows), feature = "svt-av1"))]
fn svt(planes: &[u8], coded: (u32, u32), qp: u8) -> Result<crate::heif::Item> {
    use crate::soft::{Library, Preset, SoftCodec};
    let (codec, library) = (VideoCodec::Av1, Library::Svt);
    let mut encoder = SoftCodec::new(library, coded.0, coded.1, 30, 1, Preset::Medium, (crate::RateControl::ConstantQp(qp), 0))?;
    let (luma, chroma) = planes.split_at(coded.0 as usize * coded.1 as usize);
    let mut packets = Vec::new();
    // SAFETY: The planes hold `coded` luma and half as many chroma rows of
    // `coded.0` bytes each, alive through the call.
    unsafe { encoder.encode(luma.as_ptr(), coded.0 as usize, chroma.as_ptr(), coded.0 as usize, 0, &mut packets)? };
    while let Some(packet) = encoder.drain()? {
        packets.push(packet);
    }
    item_of(codec, library.name(), packets, coded)
}

#[cfg(all(not(windows), not(feature = "svt-av1")))]
fn svt(_planes: &[u8], _coded: (u32, u32), _qp: u8) -> Result<crate::heif::Item> {
    Err(unbuilt())
}

/// The first picture an encoder gave, as an item with its configuration.
#[cfg(any(target_os = "linux", all(not(windows), feature = "svt-av1")))]
fn item_of(
    codec: VideoCodec,
    name: &str,
    packets: Vec<crate::mux::Packet>,
    coded: (u32, u32),
) -> Result<crate::heif::Item> {
    let packet =
        packets.into_iter().next().ok_or_else(|| Error::Unsupported(format!("{name} made no picture")))?;
    let mut sets = crate::bitstream::ParameterSets { av1_size: Some(coded), ..Default::default() };
    let mut data = Vec::new();
    crate::bitstream::to_sample(codec, &packet.data, &mut sets, &mut data);
    let config = match codec {
        VideoCodec::Av1 => crate::bitstream::av1c(&sets),
        _ => crate::bitstream::hvcc(&sets),
    }
    .ok_or_else(|| Error::Unsupported(format!("{name} gave no parameter sets")))?;
    Ok(crate::heif::Item { config, data, coded })
}

#[cfg(windows)]
fn encode_heif(picture: &Picture, codec: VideoCodec, quality: u8) -> Result<Vec<u8>> {
    crate::still::heif(picture, codec, quality)
}

/// Why AVIF can't be saved: the feature its CPU encoder needs.
#[cfg(all(not(windows), not(feature = "svt-av1")))]
fn unbuilt() -> Error {
    let gpu = if cfg!(target_os = "linux") { " or through a VA-API GPU" } else { "" };
    Error::Unsupported(format!("AVIF pictures save here only when built with the svt-av1 feature{gpu}"))
}
