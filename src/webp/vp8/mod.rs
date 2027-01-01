//! VP8: the video decoder, and lossy WebP, one VP8 key frame in a RIFF
//! container with the alpha plane in an ALPH chunk when the picture has
//! transparency. Encoder and decoder.
//!
//! Written from the VP8 data format (RFC 6386) and the WebP container (RFC 9649).

#![forbid(unsafe_code)]

mod alpha;
pub(crate) mod bool_coder;
mod decoder;
pub(crate) mod encoder;
pub(crate) mod filter;
pub(crate) mod inter;
pub(crate) mod predict;
mod rows;
pub(crate) mod tables;
pub(crate) mod tokens;
pub(crate) mod transform;
pub(crate) mod trees;
mod yuv;

#[cfg(test)]
pub(crate) mod tests;

use std::fmt;

pub(crate) use alpha::NEIGHBOURS;
pub(crate) use decoder::{decode_alpha, read_header, Carried, Decoder, FrameHeader, Picture};

/// Largest width or height a VP8 frame can carry.
pub const MAX_SIDE: u32 = 16383;

/// Why a picture could not be encoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodeError {
    /// Width or height is zero or above [`MAX_SIDE`].
    InvalidDimensions { width: u32, height: u32 },
    /// The pixel buffer is not `width * height * 4` bytes long.
    BufferSize { expected: usize, actual: usize },
    /// The frame does not fit the size fields of the format.
    TooLarge,
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid picture size {width}x{height}, sides must be 1 to {MAX_SIDE}")
            }
            Self::BufferSize { expected, actual } => write!(f, "pixel buffer holds {actual} bytes, expected {expected}"),
            Self::TooLarge => write!(f, "encoded frame too large for the format"),
        }
    }
}

impl std::error::Error for EncodeError {}

/// A lossy WebP file of `width` x `height` BGRA pixels, top row first,
/// at `quality` from 1 (smallest) to 100 (best).
pub fn lossy(width: u32, height: u32, bgra: &[u8], quality: u8) -> Result<Vec<u8>, EncodeError> {
    encode_with(width, height, bgra, Quality::Value(quality), encoder::Tuning::default()).map(|(file, _)| file)
}

/// The chunks of a lossy picture: the ALPH payload when it has transparency,
/// and the VP8 frame.
pub fn lossy_chunks(width: u32, height: u32, bgra: &[u8], quality: u8) -> Result<(Option<Vec<u8>>, Vec<u8>), EncodeError> {
    let (alpha, enc) = encode_parts(width, height, bgra, Quality::Value(quality), encoder::Tuning::default())?;
    Ok((alpha, enc.frame))
}

/// A VP8 frame, and the ALPH payload that goes with it if any, as BGRA pixels.
pub fn decode(vp8: &[u8], alpha: Option<&[u8]>) -> Result<(usize, usize, Vec<u8>), String> {
    let frame = decoder::decode_frame(vp8)?;
    let (w, h) = (frame.width, frame.height);
    let alpha = match alpha {
        Some(chunk) => Some(decode_alpha(chunk, w, h)?),
        None => None,
    };
    Ok((w, h, yuv::to_bgra(&frame.planes, w, h, alpha.as_deref())))
}

/// The width and height a VP8 frame header gives.
pub fn frame_size(vp8: &[u8]) -> Option<(usize, usize)> {
    if vp8.len() < 10 || vp8[3..6] != [0x9d, 0x01, 0x2a] {
        return None;
    }
    let w = (u16::from_le_bytes([vp8[6], vp8[7]]) & 0x3fff) as usize;
    let h = (u16::from_le_bytes([vp8[8], vp8[9]]) & 0x3fff) as usize;
    Some((w, h))
}

/// How the quantizer is chosen.
#[derive(Clone, Copy)]
enum Quality {
    Value(u8),
    #[cfg(test)]
    Index(usize),
}

fn encode_with(
    width: u32,
    height: u32,
    bgra: &[u8],
    quality: Quality,
    tuning: encoder::Tuning,
) -> Result<(Vec<u8>, encoder::Encoded), EncodeError> {
    let (alpha, enc) = encode_parts(width, height, bgra, quality, tuning)?;
    let file = container(width, height, &enc.frame, alpha.as_deref())?;
    Ok((file, enc))
}

fn encode_parts(
    width: u32,
    height: u32,
    bgra: &[u8],
    quality: Quality,
    tuning: encoder::Tuning,
) -> Result<(Option<Vec<u8>>, encoder::Encoded), EncodeError> {
    if width == 0 || height == 0 || width > MAX_SIDE || height > MAX_SIDE {
        return Err(EncodeError::InvalidDimensions { width, height });
    }
    let (w, h) = (width as usize, height as usize);
    let expected = w * h * 4;
    if bgra.len() != expected {
        return Err(EncodeError::BufferSize { expected, actual: bgra.len() });
    }
    let alpha = alpha::extract(bgra);
    let mut planes = yuv::from_bgra(w, h, bgra);
    if alpha.is_some() {
        yuv::flatten_transparent(&mut planes, w, h, bgra);
    }
    let qi = match quality {
        Quality::Value(q) => encoder::quality_to_qi(q),
        #[cfg(test)]
        Quality::Index(qi) => qi,
    };
    let enc = encoder::encode(&planes, w, h, qi, tuning)?;
    let alpha = alpha.map(|a| alpha::encode(&a, w, h));
    Ok((alpha, enc))
}

fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(tag);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        out.push(0);
    }
}

/// Wraps a VP8 frame, and an alpha chunk payload if any, in a RIFF WebP file.
fn container(width: u32, height: u32, vp8: &[u8], alpha: Option<&[u8]>) -> Result<Vec<u8>, EncodeError> {
    let extra = alpha.map_or(0, |a| a.len() + 30);
    let total = 12 + 8 + vp8.len() + 1 + extra;
    if total > u32::MAX as usize {
        return Err(EncodeError::TooLarge);
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"RIFF\0\0\0\0WEBP");
    if let Some(a) = alpha {
        let mut x = [0u8; 10];
        x[0] = 0x10; // alpha present
        x[4..7].copy_from_slice(&(width - 1).to_le_bytes()[..3]);
        x[7..10].copy_from_slice(&(height - 1).to_le_bytes()[..3]);
        push_chunk(&mut out, b"VP8X", &x);
        push_chunk(&mut out, b"ALPH", a);
    }
    push_chunk(&mut out, b"VP8 ", vp8);
    let riff_size = (out.len() - 8) as u32;
    out[4..8].copy_from_slice(&riff_size.to_le_bytes());
    Ok(out)
}
