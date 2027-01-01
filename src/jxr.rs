//! JPEG XR pictures (ITU-T T.832), in their TIFF-like container. Decoding
//! covers every bit depth of grey and RGB, with alpha interleaved or in its
//! own plane, tiles, both bitstream orders, all overlap and subsampling
//! modes; high dynamic range pictures are tone mapped to 8-bit sRGB.
//! Encoding writes 8-bit RGB with or without alpha, lossless or lossy.

mod bits;
mod decode;
mod encode;
mod forward;
mod output;
#[cfg(test)]
mod tests;
mod transform;
mod vlc;

use crate::error::{Error, Result};
use crate::image::Decoded;
use decode::{read_headers, Decoder, BD_1, BD_10, BD_16, BD_16F, BD_16S, BD_32, BD_32F, BD_32S, BD_5, BD_565, BD_8, Y_ONLY};
use output::{Output, Raw};

pub(crate) use encode::encode;

type Res<T> = Result<T>;

fn bad(why: &str) -> Error {
    Error::Unsupported(format!("a broken JPEG XR file: {why}"))
}

/// Whether `head` starts like a JPEG XR file.
pub(crate) fn is_jxr(head: &[u8]) -> bool {
    head.starts_with(b"II\xbc")
}

/// What the container says about the picture.
struct Container<'a> {
    image: &'a [u8],
    alpha: Option<&'a [u8]>,
    premultiplied: bool,
    icc: Option<&'a [u8]>,
    orientation: u8,
}

fn u16_at(d: &[u8], at: usize) -> Res<u16> {
    d.get(at..at + 2).map(|b| u16::from_le_bytes([b[0], b[1]])).ok_or_else(|| bad("a cut container"))
}

fn u32_at(d: &[u8], at: usize) -> Res<u32> {
    d.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok_or_else(|| bad("a cut container"))
}

fn slice(d: &[u8], at: u32, len: u32) -> Res<&[u8]> {
    let (at, len) = (at as usize, len as usize);
    d.get(at..at.saturating_add(len)).ok_or_else(|| bad("data outside the file"))
}

/// Pixel formats whose colours are multiplied by alpha.
fn premultiplied(guid: &[u8]) -> bool {
    const PREFIX: [u8; 15] = [0x24, 0xc3, 0xdd, 0x6f, 0x03, 0x4e, 0xfe, 0x4b, 0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9];
    const PRGBA32: [u8; 16] =
        [0x50, 0xa6, 0xc4, 0x3c, 0x27, 0xa5, 0x37, 0x4d, 0xa9, 0x16, 0x31, 0x42, 0xc7, 0xeb, 0xed, 0xba];
    guid == PRGBA32 || (guid.starts_with(&PREFIX) && matches!(guid[15], 0x10 | 0x17 | 0x1a))
}

fn container(data: &[u8]) -> Res<Container<'_>> {
    if !is_jxr(data) {
        return Err(bad("no signature"));
    }
    let ifd = u32_at(data, 4)? as usize;
    let count = u16_at(data, ifd)? as usize;
    let (mut image, mut image_len, mut alpha, mut alpha_len) = (None, None, None, None);
    let mut c = Container { image: &[], alpha: None, premultiplied: false, icc: None, orientation: 0 };
    for i in 0..count {
        let e = ifd + 2 + i * 12;
        let (tag, kind, n) = (u16_at(data, e)?, u16_at(data, e + 2)?, u32_at(data, e + 4)?);
        // Values of up to four bytes sit in the entry itself.
        let size = n.saturating_mul(match kind {
            3 | 8 => 2,
            4 | 9 | 11 => 4,
            5 | 10 | 12 => 8,
            _ => 1,
        });
        let value = if kind == 3 && n == 1 { u16_at(data, e + 8)? as u32 } else { u32_at(data, e + 8)? };
        match tag {
            0xbc01 => c.premultiplied = premultiplied(slice(data, value, 16)?),
            0xbc02 => c.orientation = value as u8 & 7,
            0xbcc0 => image = Some(value),
            0xbcc1 => image_len = Some(value),
            0xbcc2 => alpha = Some(value),
            0xbcc3 => alpha_len = Some(value),
            0x8773 if size > 4 => c.icc = Some(slice(data, value, size)?),
            _ => {}
        }
    }
    let image = image.ok_or_else(|| bad("no image data"))?;
    let len = image_len.unwrap_or(data.len().saturating_sub(image as usize) as u32);
    c.image = slice(data, image, len)?;
    if let (Some(at), Some(len)) = (alpha, alpha_len) {
        c.alpha = Some(slice(data, at, len)?);
    }
    Ok(c)
}

/// Decodes a codestream, written as `ext` (colour format and bit depth)
/// when given, with room for alpha when `alpha`.
fn codestream(data: &[u8], ext: Option<(u8, u8)>, alpha: bool) -> Res<Raw> {
    let (h, plane, _, _) = read_headers(data)?;
    let mut d = Decoder::new(data)?;
    let (ext_cf, depth) = ext.unwrap_or((h.ext_cf, h.bit_depth));
    let alpha = alpha || d.alpha.is_some();
    let mut out = Output::new(&h, &d.main, &plane, ext_cf, depth, alpha)?;
    d.run(|row, p, a| out.row(row, p, a))?;
    Ok(out.raw)
}

/// The samples of a JPEG XR file as its codestream gives them, with alpha
/// from its own plane put in place; and whether colours are premultiplied.
pub(crate) fn decode_raw(data: &[u8]) -> Result<(Raw, bool)> {
    let c = container(data)?;
    let mut raw = codestream(c.image, None, c.alpha.is_some())?;
    if let Some(a) = c.alpha {
        let (h, ..) = read_headers(c.image)?;
        let plane = codestream(a, Some((Y_ONLY, h.bit_depth)), false)?;
        if plane.width != raw.width || plane.height != raw.height || plane.depth != raw.depth {
            return Err(bad("an alpha plane of another size"));
        }
        let n = Raw::bytes(raw.depth);
        let ch = raw.channels();
        for (i, s) in plane.data.chunks_exact(n).enumerate() {
            let at = (i * ch + ch - 1) * n;
            raw.data[at..at + n].copy_from_slice(s);
        }
    }
    Ok((raw, c.premultiplied))
}

/// A JPEG XR file as BGRA; see [`to_bgra`] for high dynamic range.
pub(crate) fn decode(data: &[u8]) -> Result<Decoded> {
    let c = container(data)?;
    let (raw, premultiplied) = decode_raw(data)?;
    // Rotation first, then flips, as the container's tag counts them.
    const EXIF: [u16; 8] = [1, 4, 2, 3, 6, 7, 5, 8];
    Ok(Decoded {
        width: raw.width as u32,
        height: raw.height as u32,
        pixels: to_bgra(&raw, premultiplied),
        icc: c.icc.map(<[u8]>::to_vec),
        orientation: EXIF[c.orientation as usize],
    })
}

/// Whether samples of this depth are linear light (scRGB) rather than
/// sRGB-coded.
fn linear(raw: &Raw) -> bool {
    matches!(raw.depth, BD_16S | BD_16F | BD_32S | BD_32F) || raw.colors == 4
}

fn sample(raw: &Raw, i: usize) -> u32 {
    let n = Raw::bytes(raw.depth);
    let mut b = [0u8; 4];
    b[..n].copy_from_slice(&raw.data[i * n..i * n + n]);
    u32::from_le_bytes(b)
}

fn half(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 0x3ff) as u32);
    let v = match exp {
        0 => man as f32 / 1024. / 16384.,
        31 => {
            if man == 0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => f32::from_bits(((exp + 112) as u32) << 23 | man << 13),
    };
    if sign == 1 { -v } else { v }
}

/// A sample as light, for linear depths.
fn light(raw: &Raw, i: usize) -> f32 {
    let s = sample(raw, i);
    match raw.depth {
        BD_16S => s as u16 as i16 as f32 / 8192.,
        BD_16F => half(s as u16),
        BD_32S => s as i32 as f32 / 16_777_216.,
        BD_32F => f32::from_bits(s),
        _ => s as f32 / 255.,
    }
}

/// The largest value of a sample of an sRGB-coded depth.
fn top(raw: &Raw, c: usize) -> u64 {
    match raw.depth {
        BD_1 => 1,
        BD_8 => 255,
        BD_16 => 65535,
        BD_32 => u32::MAX as u64,
        BD_5 => 31,
        BD_565 if c == 1 => 63,
        BD_565 => 31,
        _ => 1023,
    }
}

/// A sample of an sRGB-coded depth in 8 bits.
fn code(raw: &Raw, i: usize, c: usize) -> u8 {
    let top = top(raw, c);
    ((sample(raw, i) as u64 * 255 + top / 2) / top) as u8
}

/// 8-bit BGRA, not premultiplied. Linear-light pictures (fixed point, half
/// and float, RGBE) hold scRGB, where 1.0 is SDR white: ones within 0 to 1
/// are just sRGB-coded. Brighter ones are scaled so that their peak, or at
/// most SDR white of 203 nits (1.0 being 80), becomes white, and what is
/// brighter still is rolled off by the same shoulder HDR video gets.
pub(crate) fn to_bgra(raw: &Raw, premultiplied: bool) -> Vec<u8> {
    let pixels = raw.width * raw.height;
    let ch = raw.channels();
    let mut out = vec![0u8; pixels * 4];
    let color = |px: usize, c: usize| if raw.colors == 1 { px * ch } else { px * ch + c };
    if !linear(raw) {
        // Packed RGB keeps blue in its low bits, first.
        let packed = matches!(raw.depth, BD_5 | BD_565 | BD_10);
        for (px, o) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let at = px * ch + ch - 1;
            let a = if raw.alpha { code(raw, at, 3) } else { 255 };
            // Opacity at full precision, to take it back out of the colours.
            let alpha = if raw.alpha { sample(raw, at) as f64 / top(raw, 3) as f64 } else { 1. };
            for c in 0..3 {
                let i = color(px, c);
                let v = if premultiplied && alpha < 1. {
                    let v = sample(raw, i) as f64 / top(raw, c) as f64;
                    if alpha > 0. { (v / alpha * 255.).round().min(255.) as u8 } else { 0 }
                } else {
                    code(raw, i, c)
                };
                o[if packed { c } else { 2 - c }] = v;
            }
            o[3] = a;
        }
        return out;
    }
    let mut rgb = vec![0f32; pixels * 3];
    let mut peak = 0f32;
    for px in 0..pixels {
        let a = if raw.alpha { light(raw, px * ch + ch - 1).clamp(0., 1.) } else { 1. };
        let mut v = [0f32; 3];
        if raw.colors == 4 {
            let e = sample(raw, px * 4 + 3) as i32;
            for (c, v) in v.iter_mut().enumerate() {
                *v = if e == 0 { 0. } else { sample(raw, px * 4 + c) as f32 * 2f32.powi(e - 136) };
            }
        } else {
            for (c, v) in v.iter_mut().enumerate() {
                *v = light(raw, color(px, c));
            }
        }
        for v in &mut v {
            if !v.is_finite() {
                *v = if *v > 0. { 65504. } else { 0. };
            }
            if premultiplied {
                *v = if a > 0. { *v / a } else { 0. };
            }
            peak = peak.max(*v);
        }
        rgb[px * 3..px * 3 + 3].copy_from_slice(&v);
        out[px * 4 + 3] = (a * 255.).round() as u8;
    }
    let white = peak.clamp(1., 203. / 80.);
    let shoulder = |x: f32| if x <= 0.7 { x } else { 0.7 + 0.3 * (1. - (-(x - 0.7) / 0.3).exp()) };
    let curve: Vec<f32> = (0..=4096)
        .map(|i| {
            let l = i as f32 / 4096.;
            255. * if l <= 0.003_130_8 { 12.92 * l } else { 1.055 * l.powf(1. / 2.4) - 0.055 }
        })
        .collect();
    let encode = |l: f32| {
        let x = l.clamp(0., 1.) * 4096.;
        let i = (x as usize).min(4095);
        let f = x - i as f32;
        (curve[i] * (1. - f) + curve[i + 1] * f).round() as u8
    };
    for (v, o) in rgb.as_chunks::<3>().0.iter().zip(out.as_chunks_mut::<4>().0) {
        let mut v = [v[0] / white, v[1] / white, v[2] / white];
        if peak > white {
            let m = v[0].max(v[1]).max(v[2]);
            if m > 0.7 {
                let s = shoulder(m) / m;
                v = v.map(|c| c * s);
            }
        }
        o[0] = encode(v[2]);
        o[1] = encode(v[1]);
        o[2] = encode(v[0]);
    }
    out
}
