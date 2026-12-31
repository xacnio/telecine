//! JPEG XL images and animations: the bare codestream or the box container.
//! Decoding covers Modular and VarDCT frames, the restoration filters,
//! patches, splines, noise, blending and reference frames, upsampling and
//! orientation, with output converted to 8-bit sRGB. Encoding writes
//! lossless Modular at quality 100 and lossy VarDCT in XYB below that.

mod bits;
mod blend;
mod color;
mod dct;
mod enc_entropy;
mod enc_modular;
mod enc_vardct;
mod encode;
mod entropy;
mod features;
mod filters;
mod frame;
mod headers;
mod icc;
mod modular;
mod plane;
mod quant;
mod vardct;

use std::time::Duration;

use crate::animation::{Animation, AnimationFrame};
use crate::error::{Error, Result};
use bits::Bits;
use blend::{Mode, Ref};
use color::ToSrgb;
use headers::{Blend, FrameHeader, FrameType, ImageHeader, EC_ALPHA, EC_BLACK, EC_SPOT};
use plane::Plane;

type Res<T> = Result<T>;

fn bad(why: &str) -> Error {
    Error::Unsupported(format!("a broken JPEG XL file: {why}"))
}

const CONTAINER_SIGNATURE: [u8; 12] = [0, 0, 0, 12, b'J', b'X', b'L', b' ', 13, 10, 0x87, 10];

/// Whether `head` starts like a JPEG XL codestream or container.
pub(crate) fn is_jxl(head: &[u8]) -> bool {
    head.starts_with(&[0xff, 0x0a]) || head.starts_with(&CONTAINER_SIGNATURE)
}

/// The codestream inside `data`: `data` itself when it is bare, else the
/// `jxlc` box or the `jxlp` boxes joined in order.
fn codestream(data: &[u8]) -> Res<std::borrow::Cow<'_, [u8]>> {
    use std::borrow::Cow;
    if data.starts_with(&[0xff, 0x0a]) {
        return Ok(Cow::Borrowed(data));
    }
    if !data.starts_with(&CONTAINER_SIGNATURE) {
        return Err(bad("no signature"));
    }
    let mut at = 0usize;
    let mut parts: Vec<&[u8]> = Vec::new();
    let mut whole: Option<&[u8]> = None;
    let mut last_part = false;
    while at < data.len() {
        let rest = &data[at..];
        if rest.len() < 8 {
            return Err(bad("a cut box header"));
        }
        let size = u32::from_be_bytes([rest[0], rest[1], rest[2], rest[3]]) as u64;
        let kind = &rest[4..8];
        let (head, size) = match size {
            0 => (8u64, rest.len() as u64),
            1 => {
                if rest.len() < 16 {
                    return Err(bad("a cut box header"));
                }
                let large = u64::from_be_bytes(rest[8..16].try_into().unwrap());
                (16, large)
            }
            n => (8, n),
        };
        if size < head {
            return Err(bad("a box shorter than its header"));
        }
        // A truncated last box still gives what it holds.
        let end = size.min(rest.len() as u64) as usize;
        let body = &rest[head as usize..end];
        match kind {
            b"jxlc" => {
                if whole.is_some() || !parts.is_empty() {
                    return Err(bad("more than one codestream"));
                }
                whole = Some(body);
            }
            b"jxlp" => {
                if whole.is_some() || last_part {
                    return Err(bad("codestream parts out of place"));
                }
                if body.len() < 4 {
                    return Err(bad("a cut codestream part"));
                }
                let index = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                if index & 0x7fff_ffff != parts.len() as u32 {
                    return Err(bad("codestream parts out of order"));
                }
                last_part = index & 0x8000_0000 != 0;
                parts.push(&body[4..]);
            }
            _ => {}
        }
        at += end;
    }
    if let Some(w) = whole {
        return Ok(Cow::Borrowed(w));
    }
    if parts.is_empty() {
        return Err(bad("no codestream box"));
    }
    if parts.len() == 1 {
        return Ok(Cow::Borrowed(parts[0]));
    }
    Ok(Cow::Owned(parts.concat()))
}

/// Decodes up to `max_frames` frames to 8-bit sRGB BGRA, not premultiplied.
pub(crate) fn decode(data: &[u8], max_frames: usize) -> Result<Animation> {
    let stream = codestream(data)?;
    let data: &[u8] = &stream;
    let mut br = Bits::new(data);
    let img = ImageHeader::read(&mut br)?;
    let out_colour = if img.xyb {
        Output::Srgb
    } else if img.colour.want_icc {
        let icc = icc::unpack(&icc::read(&mut br)?)?;
        if icc::is_cmyk(&icc) {
            Output::Cmyk
        } else {
            match icc::parse(&icc) {
                Some(p) => Output::Convert(ToSrgb::from_icc(&p)),
                None => Output::Srgb,
            }
        }
    } else {
        Output::Convert(ToSrgb::from_colour(&img.colour, img.intensity_target))
    };
    if img.xyb && img.colour.want_icc {
        icc::read(&mut br)?;
    }
    br.check()?;
    br.align();
    let mut at = (br.position() / 8) as usize;
    if let Some(size) = img.preview {
        let (_, toc, start) = frame::read_header(data, at, &img, size)?;
        at = start + toc.total;
    }

    let (w, h) = (img.width as usize, img.height as usize);
    let nec = img.ec.len();
    let alpha = img.ec.iter().position(|e| e.kind == EC_ALPHA);
    let black = img.ec.iter().position(|e| e.kind == EC_BLACK);
    let (ow, oh) = if img.orientation > 4 { (h, w) } else { (w, h) };
    let mut anim = Animation { width: ow as u32, height: oh as u32, frames: Vec::new(), loops: 0 };
    if let Some(a) = &img.animation {
        anim.loops = a.loops.min(u16::MAX as u32) as u16;
    }
    let mut refs: [Ref; 4] = Default::default();
    let mut lf_frames: [Option<[Plane; 3]>; 4] = Default::default();
    // Frame counters that seed the noise, counted before each frame.
    let (mut visible, mut nonvisible) = (0u32, img.preview.is_some() as u32);
    loop {
        if anim.frames.len() >= max_frames {
            break;
        }
        let (fh, toc, start) = match frame::read_header(data, at, &img, (img.width, img.height)) {
            Ok(v) => v,
            // A cut animation still gives the frames before the cut.
            Err(_) if !anim.frames.is_empty() && at >= data.len() => break,
            Err(e) => return Err(e),
        };
        at = start + toc.total;
        if fh.is_normal() && (fh.is_last || fh.duration > 0) {
            visible += 1;
            nonvisible = 0;
        } else {
            nonvisible += 1;
        }
        let ctx = frame::Ctx { img: &img, refs: &refs, lf_frames: &lf_frames, visible, nonvisible };
        let dec = frame::decode(data, fh, &toc, start, &ctx)?;
        let fh = dec.fh;
        let mut planes = dec.planes;
        let is_last = fh.is_last;
        if fh.frame_type == FrameType::Lf {
            if fh.lf_level == 0 || fh.lf_level > 4 {
                return Err(bad("an LF frame without a level"));
            }
            planes.truncate(3);
            lf_frames[fh.lf_level as usize - 1] = Some(planes.try_into().map_err(|_| bad("an LF frame"))?);
            if is_last {
                return Err(bad("an LF frame last"));
            }
            continue;
        }
        let keep = fh.can_reference();
        let slot = fh.save_as_reference as usize;
        if slot > 3 {
            return Err(bad("a reference slot out of range"));
        }
        if keep && fh.save_before_ct {
            refs[slot] = Ref { planes: planes.clone(), pre_ct: true };
        }
        if img.xyb {
            color::xyb_to_linear(&mut planes[..3], &img.opsin, img.intensity_target);
            color::encode_srgb(&mut planes[..3]);
        } else if fh.ycbcr {
            color::ycbcr_to_rgb(&mut planes[..3]);
        }
        let shown = fh.is_normal() && (is_last || (img.animation.is_some() && fh.duration > 0));
        let canvas = if fh.is_normal() { blend_frame(&fh, planes, &refs, &img)? } else { planes };
        if keep && !fh.save_before_ct {
            refs[slot] = Ref { planes: canvas.clone(), pre_ct: false };
        }
        if shown {
            if canvas[0].w != w || canvas[0].h != h {
                return Err(bad("a shown frame not the image size"));
            }
            if !crate::animation::fits(anim.frames.len() + 1, w * h * 4) {
                return Err(Error::Unsupported("a JPEG XL animation too large to hold in memory".into()));
            }
            let pixels = to_bgra(canvas, &out_colour, alpha, black, &img, nec);
            let pixels = orient(&pixels, w, h, img.orientation);
            let duration = match &img.animation {
                Some(a) if a.tps_num > 0 => {
                    let nanos = fh.duration as u128 * a.tps_den as u128 * 1_000_000_000 / a.tps_num as u128;
                    Duration::from_nanos(nanos.min(u64::MAX as u128) as u64)
                }
                _ => Duration::ZERO,
            };
            anim.frames.push(AnimationFrame { pixels, duration });
        }
        if is_last {
            break;
        }
    }
    if anim.frames.is_empty() {
        return Err(bad("no frames"));
    }
    Ok(anim)
}

/// The samples of the first frame of a bare codestream as the frame gives
/// them, before colour conversion and blending. The encoder decodes its own
/// trials with this.
fn decode_frame_planes(data: &[u8]) -> Res<Vec<Plane>> {
    let mut br = Bits::new(data);
    let img = ImageHeader::read(&mut br)?;
    if img.colour.want_icc {
        icc::read(&mut br)?;
    }
    br.check()?;
    br.align();
    let at = (br.position() / 8) as usize;
    let (fh, toc, start) = frame::read_header(data, at, &img, (img.width, img.height))?;
    let refs: [Ref; 4] = Default::default();
    let lf_frames: [Option<[Plane; 3]>; 4] = Default::default();
    let ctx = frame::Ctx { img: &img, refs: &refs, lf_frames: &lf_frames, visible: 1, nonvisible: 0 };
    Ok(frame::decode(data, fh, &toc, start, &ctx)?.planes)
}

/// How decoded colour reaches sRGB.
enum Output {
    Srgb,
    Convert(ToSrgb),
    Cmyk,
}

/// Lays a frame over its references when it needs to, giving image-size
/// planes.
fn blend_frame(fh: &FrameHeader, planes: Vec<Plane>, refs: &[Ref; 4], img: &ImageHeader) -> Res<Vec<Plane>> {
    let (w, h) = (img.width as usize, img.height as usize);
    let (fw, fhh) = (planes[0].w, planes[0].h);
    let replace = fh.blend.mode == Blend::Replace && fh.ec_blend.iter().all(|b| b.mode == Blend::Replace);
    let full = fh.x0 == 0 && fh.y0 == 0 && fw == w && fhh == h;
    if replace && full {
        return Ok(planes);
    }
    let nch = planes.len();
    let bg_of = |slot: u32, c: usize| -> Res<Option<&Plane>> {
        let r = &refs[slot as usize & 3];
        if r.is_empty() {
            return Ok(None);
        }
        if r.size() != (w, h) {
            return Err(bad("a background of the wrong size"));
        }
        if r.pre_ct {
            return Err(bad("an XYB background"));
        }
        Ok(r.planes.get(c))
    };
    let mut out: Vec<Plane> = Vec::with_capacity(nch);
    for c in 0..nch {
        let slot = if c < 3 { fh.blend.source } else { fh.ec_blend[c - 3].source };
        out.push(match bg_of(slot, c)? {
            Some(p) => p.clone(),
            None => Plane::new(w, h),
        });
    }
    // The part of the frame inside the image.
    let x0 = fh.x0.max(0) as usize;
    let y0 = fh.y0.max(0) as usize;
    let fx = (x0 as i64 - fh.x0 as i64) as usize;
    let fy = (y0 as i64 - fh.y0 as i64) as usize;
    if x0 >= w || y0 >= h || fx >= fw || fy >= fhh {
        return Ok(out);
    }
    let n = (w - x0).min(fw - fx);
    let rows = (h - y0).min(fhh - fy);
    let colour = Mode::of_frame(&fh.blend);
    let ec_modes: Vec<Mode> = fh.ec_blend.iter().map(Mode::of_frame).collect();
    let uses_alpha = |m: &Mode| matches!(m.mode, blend::BLEND_ABOVE | blend::WADD_ABOVE) && m.alpha >= img.ec.len();
    if (uses_alpha(&colour) && !img.ec.is_empty()) || ec_modes.iter().any(uses_alpha) {
        return Err(bad("a blend alpha channel out of range"));
    }
    let mut buf = vec![vec![0f32; n]; nch];
    for y in 0..rows {
        {
            let bg: Vec<&[f32]> = out.iter().map(|p| &p.row(y0 + y)[x0..x0 + n]).collect();
            let fg: Vec<&[f32]> = planes.iter().map(|p| &p.row(fy + y)[fx..fx + n]).collect();
            blend::blend_span(&bg, &fg, &mut buf, colour, &ec_modes, &img.ec);
        }
        for (c, b) in buf.iter().enumerate() {
            out[c].row_mut(y0 + y)[x0..x0 + n].copy_from_slice(b);
        }
    }
    Ok(out)
}

/// Turns image-size planes into sRGB BGRA bytes.
fn to_bgra(mut planes: Vec<Plane>, out: &Output, alpha: Option<usize>, black: Option<usize>, img: &ImageHeader, nec: usize) -> Vec<u8> {
    // Spot colours are painted over the colour channels.
    for (i, e) in img.ec.iter().enumerate().filter(|(_, e)| e.kind == EC_SPOT) {
        let (colour, rest) = planes.split_at_mut(3);
        let s = &rest[i];
        for (c, p) in colour.iter_mut().enumerate() {
            for (v, &a) in p.data.iter_mut().zip(&s.data) {
                let mix = e.spot[3] * a;
                *v = mix * e.spot[c] + (1.0 - mix) * *v;
            }
        }
    }
    match out {
        Output::Srgb => {}
        Output::Convert(t) => t.apply(&mut planes[..3]),
        Output::Cmyk => {
            // Without a colour engine: ink values where 1 means none.
            if let Some(k) = black.filter(|&k| k < nec) {
                let (cmy, rest) = planes.split_at_mut(3);
                let k = &rest[k];
                for p in cmy.iter_mut() {
                    p.data.iter_mut().zip(&k.data).for_each(|(v, &k)| *v *= k);
                }
            }
        }
    }
    let n = planes[0].data.len();
    let mut px = vec![0u8; n * 4];
    let a = alpha.filter(|&a| a < nec).map(|a| (&planes[3 + a], img.ec[a].alpha_associated));
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    for (i, o) in px.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (mut r, mut g, mut b) = (planes[0].data[i], planes[1].data[i], planes[2].data[i]);
        let av = a.map_or(1.0, |(p, _)| p.data[i].clamp(0.0, 1.0));
        if let Some((_, true)) = a
            && av > 0.0
        {
            r /= av;
            g /= av;
            b /= av;
        }
        o[0] = q(b);
        o[1] = q(g);
        o[2] = q(r);
        o[3] = q(av);
    }
    px
}

/// Applies the stored orientation to BGRA pixels of `w` by `h`.
fn orient(px: &[u8], w: usize, h: usize, orientation: u32) -> Vec<u8> {
    if orientation <= 1 || orientation > 8 {
        return px.to_vec();
    }
    let (ow, oh) = if orientation > 4 { (h, w) } else { (w, h) };
    let mut out = vec![0u8; px.len()];
    for oy in 0..oh {
        for ox in 0..ow {
            let (sx, sy) = match orientation {
                2 => (w - 1 - ox, oy),
                3 => (w - 1 - ox, h - 1 - oy),
                4 => (ox, h - 1 - oy),
                5 => (oy, ox),
                6 => (oy, h - 1 - ox),
                7 => (w - 1 - oy, h - 1 - ox),
                _ => (w - 1 - oy, ox),
            };
            let s = (sy * w + sx) * 4;
            let d = (oy * ow + ox) * 4;
            out[d..d + 4].copy_from_slice(&px[s..s + 4]);
        }
    }
    out
}

/// Encodes an animation or a still picture (one frame) at `quality` from 1
/// to 100, lossless at 100.
pub(crate) fn encode(anim: &Animation, quality: u8) -> Result<Vec<u8>> {
    encode::encode(anim, quality)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{decode, encode, is_jxl};
    use crate::animation::{Animation, AnimationFrame};

    /// BGRA test picture: smooth gradients, hard edges and some noise.
    fn pattern(w: usize, h: usize, seed: u32, noise: i32, alpha: bool, grey: bool) -> Vec<u8> {
        let mut px = Vec::with_capacity(w * h * 4);
        let mut s = seed.wrapping_mul(2_654_435_761) | 1;
        for y in 0..h {
            for x in 0..w {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                let n = if noise > 0 { (s % (2 * noise as u32 + 1)) as i32 - noise } else { 0 };
                let (fx, fy) = (x as f32, y as f32);
                let r = 128.0 + 90.0 * (fx / 13.0).sin() * (fy / 17.0).cos();
                let g = 255.0 * fx / w as f32;
                let b = if (x / 16 + y / 16) % 2 == 0 { 50.0 } else { 190.0 } + 20.0 * ((fx + fy) / 9.0).sin();
                let c = [b as i32 + n, g as i32 + n, r as i32 + n].map(|v| v.clamp(0, 255) as u8);
                let c = if grey { [c[1]; 3] } else { c };
                let a = if !alpha {
                    255
                } else if y < h / 6 {
                    0
                } else {
                    (255 * x / w.max(1)) as u8
                };
                px.extend_from_slice(&[c[0], c[1], c[2], a]);
            }
        }
        px
    }

    fn still(w: usize, h: usize, px: Vec<u8>) -> Animation {
        Animation {
            width: w as u32,
            height: h as u32,
            frames: vec![AnimationFrame { pixels: px, duration: Duration::ZERO }],
            loops: 0,
        }
    }

    fn psnr(a: &[u8], b: &[u8]) -> f64 {
        let mut se = 0f64;
        let mut n = 0usize;
        for (p, q) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
            for c in 0..3 {
                let d = p[c] as f64 - q[c] as f64;
                se += d * d;
            }
            n += 3;
        }
        if se == 0.0 { 99.0 } else { 10.0 * (255.0 * 255.0 * n as f64 / se).log10() }
    }

    #[test]
    fn lossless_round_trips() {
        for (w, h, alpha, grey) in [(1, 1, false, false), (37, 21, true, false), (300, 270, false, false), (260, 300, true, true)] {
            let px = pattern(w, h, 7, 3, alpha, grey);
            let data = encode(&still(w, h, px.clone()), 100).unwrap();
            assert!(is_jxl(&data));
            let back = decode(&data, usize::MAX).unwrap();
            assert_eq!((back.width as usize, back.height as usize, back.frames.len()), (w, h, 1));
            assert!(back.frames[0].pixels == px, "{w}x{h} alpha {alpha} grey {grey}");
        }
    }

    #[test]
    fn animation_round_trips() {
        let (w, h) = (90, 70);
        let first = pattern(w, h, 1, 2, true, false);
        let mut second = first.clone();
        for y in 20..40 {
            for x in 10..50 {
                second[(y * w + x) * 4..][..4].copy_from_slice(&[9, 200, 30, 255]);
            }
        }
        let frames = [first, second.clone(), second]
            .into_iter()
            .enumerate()
            .map(|(i, pixels)| AnimationFrame { pixels, duration: Duration::from_millis(40 + 30 * i as u64) })
            .collect();
        let anim = Animation { width: w as u32, height: h as u32, frames, loops: 3 };
        let back = decode(&encode(&anim, 100).unwrap(), usize::MAX).unwrap();
        assert_eq!(back.loops, 3);
        assert_eq!(back.frames.len(), 3);
        for (a, b) in anim.frames.iter().zip(&back.frames) {
            assert!(a.pixels == b.pixels);
            assert_eq!(a.duration, b.duration);
        }
        let lossy = decode(&encode(&anim, 85).unwrap(), usize::MAX).unwrap();
        assert_eq!(lossy.frames.len(), 3);
        for (a, b) in anim.frames.iter().zip(&lossy.frames) {
            assert!(psnr(&a.pixels, &b.pixels) > 30.0);
        }
    }

    #[test]
    fn lossy_stays_close() {
        for (w, h, alpha, q, min) in [(160, 120, false, 90, 31.0), (300, 270, true, 90, 31.0), (64, 48, false, 60, 28.0), (9, 5, false, 95, 38.0)] {
            let px = pattern(w, h, 3, 0, alpha, false);
            let data = encode(&still(w, h, px.clone()), q).unwrap();
            let back = decode(&data, usize::MAX).unwrap();
            let out = &back.frames[0].pixels;
            let p = psnr(&px, out);
            assert!(p > min, "{w}x{h} q{q}: psnr {p:.2}");
            // Alpha is always lossless.
            assert!(px.as_chunks::<4>().0.iter().zip(out.as_chunks::<4>().0).all(|(a, b)| a[3] == b[3]));
            // Higher quality, more bytes.
            assert!(encode(&still(w, h, px.clone()), q.saturating_sub(30).max(1)).unwrap().len() < data.len());
        }
    }

    #[test]
    fn broken_data_fails_cleanly() {
        let (w, h) = (300, 270);
        for q in [100, 80] {
            let data = encode(&still(w, h, pattern(w, h, 5, 2, true, false)), q).unwrap();
            let step = (data.len() / 97).max(1);
            for cut in (0..data.len()).step_by(step).chain(data.len() - 3..data.len()) {
                assert!(decode(&data[..cut], usize::MAX).is_err(), "q{q} cut at {cut}");
            }
            let mut s = 0x9e37_79b9u32;
            for _ in 0..300 {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                let mut bad = data.clone();
                let at = s as usize % bad.len();
                bad[at] ^= 1 << (s >> 29);
                let _ = decode(&bad, usize::MAX);
            }
        }
    }
}
