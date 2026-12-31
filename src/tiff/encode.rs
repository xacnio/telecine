//! Writing a TIFF file: 8-bit RGB or RGBA in LZW strips, each row
//! differenced by the horizontal predictor.

use super::{lzw, tag};
use crate::error::{Error, Result};

/// Bytes of pixels in a strip, about.
const STRIP: usize = 64 * 1024;

/// A TIFF file of `width` x `height` BGRA pixels: RGB, or RGBA with
/// unassociated alpha when `alpha` is true.
pub(crate) fn encode(width: u32, height: u32, bgra: &[u8], alpha: bool) -> Result<Vec<u8>> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || bgra.len() != w * h * 4 {
        return Err(Error::Unsupported(format!("a {width}x{height} TIFF picture of {} bytes", bgra.len())));
    }
    let spp = if alpha { 4 } else { 3 };
    let row = w * spp;
    let rows_per_strip = (STRIP / row).clamp(1, h);
    let mut out = b"II*\0\0\0\0\0".to_vec();
    let mut offsets = Vec::new();
    let mut counts = Vec::new();
    let mut raw = Vec::with_capacity(row * rows_per_strip);
    for strip in bgra.chunks(w * 4 * rows_per_strip) {
        raw.clear();
        for line in strip.chunks_exact(w * 4) {
            let start = raw.len();
            for px in line.as_chunks::<4>().0 {
                raw.extend_from_slice(&[px[2], px[1], px[0], px[3]][..spp]);
            }
            // Horizontal differencing, last sample first.
            let r = &mut raw[start..];
            for i in (spp..r.len()).rev() {
                r[i] = r[i].wrapping_sub(r[i - spp]);
            }
        }
        let packed = lzw::encode(&raw);
        offsets.push(out.len() as u32);
        counts.push(packed.len() as u32);
        out.extend_from_slice(&packed);
        if out.len() & 1 == 1 {
            out.push(0);
        }
    }
    if out.len() > u32::MAX as usize - 4096 - 8 * offsets.len() {
        return Err(Error::Unsupported("TIFF files larger than 4 GB".into()));
    }

    // The directory, then the values that don't fit in their entries.
    let strips = offsets.len() as u32;
    let mut entries: Vec<(u16, u16, u32, Vec<u8>)> = Vec::new();
    let short = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let long = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    entries.push((tag::SUBFILE_TYPE, 4, 1, long(&[0])));
    entries.push((tag::WIDTH, 4, 1, long(&[width])));
    entries.push((tag::HEIGHT, 4, 1, long(&[height])));
    entries.push((tag::BITS, 3, spp as u32, short(&vec![8; spp])));
    entries.push((tag::COMPRESSION, 3, 1, short(&[5])));
    entries.push((tag::PHOTOMETRIC, 3, 1, short(&[2])));
    entries.push((tag::STRIP_OFFSETS, 4, strips, long(&offsets)));
    entries.push((tag::SAMPLES, 3, 1, short(&[spp as u16])));
    entries.push((tag::ROWS_PER_STRIP, 4, 1, long(&[rows_per_strip as u32])));
    entries.push((tag::STRIP_BYTES, 4, strips, long(&counts)));
    entries.push((tag::X_RESOLUTION, 5, 1, long(&[96_000, 1000])));
    entries.push((tag::Y_RESOLUTION, 5, 1, long(&[96_000, 1000])));
    entries.push((tag::PLANAR, 3, 1, short(&[1])));
    entries.push((tag::RESOLUTION_UNIT, 3, 1, short(&[2])));
    entries.push((tag::PREDICTOR, 3, 1, short(&[2])));
    if alpha {
        entries.push((tag::EXTRA_SAMPLES, 3, 1, short(&[2])));
    }
    let ifd = out.len();
    out[4..8].copy_from_slice(&(ifd as u32).to_le_bytes());
    let mut extra = ifd + 2 + entries.len() * 12 + 4;
    let mut tail = Vec::new();
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, kind, count, value) in &entries {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        if value.len() <= 4 {
            let mut v = value.clone();
            v.resize(4, 0);
            out.extend_from_slice(&v);
        } else {
            out.extend_from_slice(&(extra as u32).to_le_bytes());
            tail.extend_from_slice(value);
            extra += value.len();
        }
    }
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&tail);
    Ok(out)
}
