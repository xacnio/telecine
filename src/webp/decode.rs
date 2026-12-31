//! Reading WebP files (RFC 9649 section 2): simple lossy and lossless
//! files, the extended format with its alpha chunk, and animations, whose
//! frames are laid over the canvas by their offsets, blending and disposal.

use std::time::Duration;

use crate::animation::{Animation, AnimationFrame as Frame};
use crate::error::{Error, Result};

/// Largest canvas taken, in pixels.
const MAX_PIXELS: usize = 1 << 28;

fn broken(why: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("a broken WebP file: {why}"))
}

fn u24(b: &[u8]) -> usize {
    b[0] as usize | (b[1] as usize) << 8 | (b[2] as usize) << 16
}

/// The chunks of a RIFF body: tag and payload.
fn chunks(mut data: &[u8]) -> Result<Vec<([u8; 4], &[u8])>> {
    let mut out = Vec::new();
    while data.len() >= 8 {
        let tag = [data[0], data[1], data[2], data[3]];
        let size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        let Some(body) = data.get(8..8 + size) else {
            // Metadata cut off at the end does no harm.
            if matches!(&tag, b"VP8 " | b"VP8L" | b"ALPH" | b"ANMF" | b"VP8X" | b"ANIM") {
                return Err(broken(format!("the {} chunk is cut off", String::from_utf8_lossy(&tag))));
            }
            break;
        };
        out.push((tag, body));
        data = data.get(8 + size + (size & 1)..).unwrap_or_default();
    }
    Ok(out)
}

/// Whether `data` starts like a WebP file.
pub(crate) fn is_webp(data: &[u8]) -> bool {
    data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP"
}

/// The ICC profile of an extended format file, if it has one.
pub(crate) fn icc_profile(data: &[u8]) -> Option<&[u8]> {
    if !is_webp(data) {
        return None;
    }
    let parts = chunks(&data[12..]).ok()?;
    let (tag, header) = parts.first()?;
    if tag != b"VP8X" || header.first()? & 0x20 == 0 {
        return None;
    }
    parts.iter().find(|(tag, _)| tag == b"ICCP").map(|(_, body)| *body)
}

/// A frame's bitstream as BGRA pixels: VP8L, or VP8 with its ALPH chunk.
fn picture(parts: &[([u8; 4], &[u8])]) -> Result<(usize, usize, Vec<u8>)> {
    let alpha = parts.iter().find(|(tag, _)| tag == b"ALPH").map(|(_, body)| *body);
    for (tag, body) in parts {
        match tag {
            b"VP8L" => {
                let (w, h, argb) = super::vp8l::decode(body).map_err(broken)?;
                let bgra = argb.iter().flat_map(|p| [*p as u8, (p >> 8) as u8, (p >> 16) as u8, (p >> 24) as u8]).collect();
                return Ok((w, h, bgra));
            }
            b"VP8 " => return super::vp8::decode(body, alpha).map_err(broken),
            _ => {}
        }
    }
    Err(broken("no picture in it"))
}

/// The size a frame's bitstream says, read from its header alone.
fn picture_size(parts: &[([u8; 4], &[u8])]) -> Option<(usize, usize)> {
    parts.iter().find_map(|(tag, body)| match tag {
        b"VP8L" if body.len() >= 5 && body[0] == 0x2f => {
            let bits = u32::from_le_bytes([body[1], body[2], body[3], body[4]]);
            Some(((bits & 0x3fff) as usize + 1, ((bits >> 14) & 0x3fff) as usize + 1))
        }
        b"VP8 " => super::vp8::frame_size(body),
        _ => None,
    })
}

/// Lays `src` (`w` pixels a row) over `canvas` at `x`, `y`, blending by
/// alpha or replacing, kept within the canvas.
#[allow(clippy::too_many_arguments)]
fn draw(canvas: &mut [u8], cw: usize, ch: usize, src: &[u8], w: usize, h: usize, x: usize, y: usize, blend: bool) {
    for row in 0..h.min(ch.saturating_sub(y)) {
        let n = w.min(cw.saturating_sub(x));
        let from = &src[row * w * 4..(row * w + n) * 4];
        let to = &mut canvas[((y + row) * cw + x) * 4..((y + row) * cw + x + n) * 4];
        if !blend {
            to.copy_from_slice(from);
            continue;
        }
        for (d, s) in to.as_chunks_mut::<4>().0.iter_mut().zip(from.as_chunks::<4>().0) {
            *d = over(*s, *d);
        }
    }
}

/// `src` over `dst`, neither premultiplied.
#[inline]
pub(crate) fn over(src: [u8; 4], dst: [u8; 4]) -> [u8; 4] {
    let (sa, da) = (src[3] as u32, dst[3] as u32);
    if sa == 0 {
        return dst;
    }
    if sa == 255 || da == 0 {
        return src;
    }
    // Alpha in 1/255 squared: the source's, and the destination's left showing.
    let below = da * (255 - sa);
    let total = sa * 255 + below;
    let mut out = [0u8; 4];
    for c in 0..3 {
        out[c] = ((src[c] as u32 * sa * 255 + dst[c] as u32 * below + total / 2) / total) as u8;
    }
    out[3] = ((total + 127) / 255) as u8;
    out
}

/// Decodes up to `max_frames` frames: a still picture is one frame.
pub(crate) fn decode(data: &[u8], max_frames: usize) -> Result<Animation> {
    if !is_webp(data) {
        return Err(Error::Unsupported("not a WebP file".into()));
    }
    let riff = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let body = &data[12..(riff + 8).clamp(12, data.len())];
    let parts = chunks(body)?;
    let Some(&(first, header)) = parts.first() else { return Err(broken("no chunks")) };
    let still = |parts: &[([u8; 4], &[u8])]| -> Result<Animation> {
        let (w, h, pixels) = picture(parts)?;
        Ok(Animation { width: w as u32, height: h as u32, frames: vec![Frame { pixels, duration: Duration::ZERO }], loops: 0 })
    };
    if &first != b"VP8X" {
        return still(&parts);
    }
    if header.len() < 10 {
        return Err(broken("a short VP8X chunk"));
    }
    let animated = header[0] & 0x02 != 0;
    let (width, height) = (u24(&header[4..]) + 1, u24(&header[7..]) + 1);
    if !animated {
        return still(&parts[1..]);
    }
    if width * height > MAX_PIXELS {
        return Err(Error::Unsupported("a WebP canvas too large to decode".into()));
    }
    let loops = parts.iter().find(|(tag, b)| tag == b"ANIM" && b.len() >= 6).map_or(0, |(_, b)| u16::from_le_bytes([b[4], b[5]]));
    let mut canvas = vec![0u8; width * height * 4];
    let mut frames = Vec::new();
    // The rectangle the frame before asks to be cleared once shown.
    let mut clear: Option<[usize; 4]> = None;
    for (_, anmf) in parts.iter().filter(|(tag, _)| tag == b"ANMF") {
        if frames.len() >= max_frames {
            break;
        }
        if anmf.len() < 16 {
            return Err(broken("a short ANMF chunk"));
        }
        let (x, y) = (u24(&anmf[0..]) * 2, u24(&anmf[3..]) * 2);
        let (w, h) = (u24(&anmf[6..]) + 1, u24(&anmf[9..]) + 1);
        let duration = u24(&anmf[12..]);
        let flags = anmf[15];
        let sub = chunks(&anmf[16..])?;
        if picture_size(&sub).is_some_and(|size| size != (w, h)) {
            return Err(broken("a frame of another size than its ANMF chunk says"));
        }
        let (fw, fh, pixels) = picture(&sub)?;
        if (fw, fh) != (w, h) {
            return Err(broken("a frame of another size than its ANMF chunk says"));
        }
        if let Some([cx, cy, cw, ch]) = clear.take() {
            for row in cy..(cy + ch).min(height) {
                let n = cw.min(width.saturating_sub(cx));
                canvas[(row * width + cx) * 4..(row * width + cx + n) * 4].fill(0);
            }
        }
        draw(&mut canvas, width, height, &pixels, w, h, x, y, flags & 0x02 == 0);
        if flags & 0x01 != 0 {
            clear = Some([x.min(width), y.min(height), w, h]);
        }
        if !crate::animation::fits(frames.len() + 1, canvas.len()) {
            return Err(Error::Unsupported("an animation too long to hold in memory".into()));
        }
        frames.push(Frame { pixels: canvas.clone(), duration: Duration::from_millis(duration as u64) });

    }
    if frames.is_empty() {
        return Err(broken("an animation without frames"));
    }
    Ok(Animation { width: width as u32, height: height as u32, frames, loops })
}
