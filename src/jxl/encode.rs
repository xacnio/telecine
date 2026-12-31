//! The encoder's codestream: image and frame headers, the table of
//! contents, and frames of an animation or a still picture.
//!
//! Header layouts and the quality to distance mapping follow libjxl,
//! Copyright (c) the JPEG XL Project Authors, BSD-3-Clause.

use super::bits::{pack_signed, Writer, U};
use super::enc_modular::{self, Layout};
use super::enc_vardct;
use super::modular::Channel;
use crate::animation::Animation;
use crate::error::{Error, Result};

/// Distance from a quality of 1 to 99, as the reference encoder maps it.
pub(crate) fn distance_of(quality: u8) -> f32 {
    let q = quality as f32;
    if q >= 30.0 { 0.1 + (100.0 - q) * 0.09 } else { 53.0 / 3000.0 * q * q - 23.0 / 20.0 * q + 25.0 }
}

/// What all frames share.
pub(crate) struct Info {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) alpha: bool,
    pub(crate) grey: bool,
    pub(crate) xyb: bool,
    pub(crate) animated: bool,
}

fn write_size(w: &mut Writer, width: u32, height: u32) {
    let d = [U::Bits(9, 1), U::Bits(13, 1), U::Bits(18, 1), U::Bits(30, 1)];
    if width.is_multiple_of(8) && height.is_multiple_of(8) && width <= 256 && height <= 256 {
        w.bit(true);
        w.put((height / 8 - 1) as u64, 5);
        w.put(0, 3);
        w.put((width / 8 - 1) as u64, 5);
    } else {
        w.bit(false);
        w.u32(height, d);
        w.put(0, 3);
        w.u32(width, d);
    }
}

fn write_image_header(w: &mut Writer, info: &Info, loops: u32) {
    w.put(0x0aff, 16);
    write_size(w, info.width as u32, info.height as u32);
    w.bit(false);
    w.bit(info.animated);
    if info.animated {
        w.put(0, 3);
        w.bit(false);
        w.bit(false);
        w.bit(true);
        w.u32(1000, [U::Val(100), U::Val(1000), U::Bits(10, 1), U::Bits(30, 1)]);
        w.u32(1, [U::Val(1), U::Val(1001), U::Bits(8, 1), U::Bits(10, 1)]);
        w.u32(loops, [U::Val(0), U::Bits(3, 0), U::Bits(16, 0), U::Bits(32, 0)]);
        w.bit(false);
    }
    // Eight bits a sample, integers.
    w.bit(false);
    w.u32(8, [U::Val(8), U::Val(10), U::Val(12), U::Bits(6, 1)]);
    w.bit(true);
    w.u32(info.alpha as u32, [U::Val(0), U::Val(1), U::Bits(4, 2), U::Bits(12, 1)]);
    if info.alpha {
        w.bit(true);
    }
    w.bit(info.xyb);
    if info.grey && !info.xyb {
        w.bit(false);
        w.bit(false);
        w.enumeration(1);
        w.enumeration(1);
        w.bit(false);
        w.enumeration(13);
        w.enumeration(1);
    } else {
        w.bit(true);
    }
    if info.animated {
        w.bit(true);
    }
    w.u64(0);
    w.bit(true);
    w.align();
}

/// Settings of one frame header.
pub(crate) struct FrameOpts {
    pub(crate) modular: bool,
    pub(crate) rect: (i32, i32, u32, u32),
    pub(crate) partial: bool,
    pub(crate) duration: Option<u32>,
    pub(crate) is_last: bool,
    pub(crate) gab: bool,
    pub(crate) epf_iters: u32,
    pub(crate) x_qm_scale: u32,
    pub(crate) b_qm_scale: u32,
}

fn write_frame_header(w: &mut Writer, info: &Info, f: &FrameOpts) {
    let num_ec = info.alpha as usize;
    w.bit(false);
    w.put(0, 2);
    w.bit(f.modular);
    w.u64(0);
    if !info.xyb {
        w.bit(false);
    }
    let up = [U::Val(1), U::Val(2), U::Val(4), U::Val(8)];
    w.u32(1, up);
    for _ in 0..num_ec {
        w.u32(1, up);
    }
    if f.modular {
        w.put(1, 2);
    }
    if !f.modular && info.xyb {
        w.put(f.x_qm_scale as u64, 3);
        w.put(f.b_qm_scale as u64, 3);
    }
    w.u32(1, [U::Val(1), U::Val(2), U::Val(3), U::Bits(3, 4)]);
    let (x0, y0, fw, fh) = f.rect;
    let custom = x0 != 0 || y0 != 0 || fw as usize != info.width || fh as usize != info.height;
    w.bit(custom);
    if custom {
        let d = [U::Bits(8, 0), U::Bits(11, 256), U::Bits(14, 2304), U::Bits(30, 18688)];
        w.u32(pack_signed(x0), d);
        w.u32(pack_signed(y0), d);
        w.u32(fw, d);
        w.u32(fh, d);
    }
    // Replace, over reference 1 when only part is coded.
    for _ in 0..1 + num_ec {
        w.u32(0, [U::Val(0), U::Val(1), U::Val(2), U::Bits(2, 3)]);
        if f.partial {
            w.put(1, 2);
        }
    }
    let duration = f.duration.unwrap_or(0);
    if let Some(d) = f.duration {
        w.u32(d, [U::Val(0), U::Val(1), U::Bits(8, 0), U::Bits(32, 0)]);
    }
    w.bit(f.is_last);
    let save = if f.is_last { 0 } else { 1 };
    if !f.is_last {
        w.put(save, 2);
    }
    let can_reference = !f.is_last && (duration == 0 || save != 0);
    if can_reference && !f.partial {
        w.bit(false);
    }
    w.u32(0, [U::Val(0), U::Bits(4, 0), U::Bits(5, 16), U::Bits(10, 48)]);
    // Restoration filters.
    if f.gab && f.epf_iters == 2 && !f.modular {
        w.bit(true);
    } else {
        w.bit(false);
        w.bit(f.gab);
        if f.gab {
            w.bit(false);
        }
        w.put(f.epf_iters as u64, 2);
        if f.epf_iters > 0 {
            if !f.modular {
                w.bit(false);
            }
            w.bit(false);
            w.bit(false);
            if f.modular {
                w.f16(1.0);
            }
        }
        w.u64(0);
    }
    w.u64(0);
}

/// The sections of a frame in the order of its table of contents.
#[derive(Clone)]
pub(crate) struct Sections {
    pub(crate) lf_global: Writer,
    pub(crate) lf_groups: Vec<Writer>,
    pub(crate) hf_global: Writer,
    pub(crate) groups: Vec<Writer>,
}

fn write_sections(out: &mut Writer, s: Sections) {
    let single = s.lf_groups.len() == 1 && s.groups.len() == 1;
    let sections: Vec<Vec<u8>> = if single {
        let mut w = s.lf_global;
        w.append(&s.lf_groups[0]);
        w.append(&s.hf_global);
        w.append(&s.groups[0]);
        vec![w.finish()]
    } else {
        let mut v = vec![s.lf_global.finish()];
        v.extend(s.lf_groups.into_iter().map(|w| w.finish()));
        v.push(s.hf_global.finish());
        v.extend(s.groups.into_iter().map(|w| w.finish()));
        v
    };
    out.bit(false);
    out.align();
    for b in &sections {
        out.u32(b.len() as u32, [U::Bits(10, 0), U::Bits(14, 1024), U::Bits(22, 17408), U::Bits(30, 4211712)]);
    }
    out.align();
    for b in &sections {
        out.append_bytes(b);
    }
}

/// A codestream of one VarDCT frame alone, for the encoder to decode a
/// trial of its settings.
pub(crate) fn trial(info: &Info, w: usize, h: usize, e: enc_vardct::Encoded) -> Vec<u8> {
    let info = Info { width: w, height: h, alpha: info.alpha, grey: info.grey, xyb: true, animated: false };
    let opts = FrameOpts {
        modular: false,
        rect: (0, 0, w as u32, h as u32),
        partial: false,
        duration: None,
        is_last: true,
        gab: e.gab,
        epf_iters: e.epf_iters,
        x_qm_scale: e.x_qm_scale,
        b_qm_scale: e.b_qm_scale,
    };
    let mut out = Writer::new();
    write_image_header(&mut out, &info, 0);
    write_frame_header(&mut out, &info, &opts);
    write_sections(&mut out, e.sections);
    out.finish()
}

/// Frame geometry shared by both encodings.
pub(crate) struct Geo {
    pub(crate) groups_x: usize,
    pub(crate) groups_y: usize,
    pub(crate) lf_x: usize,
    pub(crate) lf_y: usize,
}

impl Geo {
    pub(crate) fn new(w: usize, h: usize) -> Self {
        Geo { groups_x: w.div_ceil(256), groups_y: h.div_ceil(256), lf_x: w.div_ceil(2048), lf_y: h.div_ceil(2048) }
    }

    pub(crate) fn num_lf(&self) -> usize {
        self.lf_x * self.lf_y
    }

    pub(crate) fn num_groups(&self) -> usize {
        self.groups_x * self.groups_y
    }
}

/// A lossless frame: colour (or grey) and alpha samples as modular
/// channels.
fn modular_frame(px: &[u8], w: usize, h: usize, info: &Info) -> Sections {
    let geo = Geo::new(w, h);
    let mut chans = Vec::new();
    let order: &[usize] = if info.grey { &[2] } else { &[2, 1, 0] };
    for &c in order {
        let mut ch = Channel::new(w, h, 0, 0);
        ch.data = px.as_chunks::<4>().0.iter().map(|p| p[c] as i32).collect();
        chans.push(ch);
    }
    if info.alpha {
        let mut ch = Channel::new(w, h, 0, 0);
        ch.data = px.as_chunks::<4>().0.iter().map(|p| p[3] as i32).collect();
        chans.push(ch);
    }
    let colour = order.len();
    let stream = enc_modular::prepare(chans, colour);
    let nlf = geo.num_lf();
    let layout =
        Layout { group_dim: 256, groups_x: geo.groups_x, groups_y: geo.groups_y, group_stream: (1 + 3 * nlf + 17) as u32 };
    let fs = enc_modular::write_frame(&stream, &layout);
    let mut lf_global = Writer::new();
    lf_global.bit(true);
    lf_global.bit(true);
    lf_global.append(&fs.tree);
    lf_global.append(&fs.global);
    Sections {
        lf_global,
        lf_groups: (0..nlf).map(|_| Writer::new()).collect(),
        hf_global: Writer::new(),
        groups: fs.groups,
    }
}

/// The smallest rectangle where `cur` differs from `prev`.
fn changed(prev: &[u8], cur: &[u8], w: usize, h: usize) -> Option<(usize, usize, usize, usize)> {
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    for y in 0..h {
        let a = &prev[y * w * 4..(y + 1) * w * 4];
        let b = &cur[y * w * 4..(y + 1) * w * 4];
        if a == b {
            continue;
        }
        let first = (0..w).find(|&x| a[x * 4..x * 4 + 4] != b[x * 4..x * 4 + 4]).unwrap();
        let last = (0..w).rev().find(|&x| a[x * 4..x * 4 + 4] != b[x * 4..x * 4 + 4]).unwrap();
        x0 = x0.min(first);
        x1 = x1.max(last + 1);
        y0 = y0.min(y);
        y1 = y + 1;
    }
    (x1 > x0).then(|| (x0, y0, x1 - x0, y1 - y0))
}

fn crop(px: &[u8], w: usize, r: (usize, usize, usize, usize)) -> Vec<u8> {
    let (x0, y0, cw, ch) = r;
    let mut out = Vec::with_capacity(cw * ch * 4);
    for y in y0..y0 + ch {
        out.extend_from_slice(&px[(y * w + x0) * 4..(y * w + x0 + cw) * 4]);
    }
    out
}

/// Encodes frames of BGRA pixels, not premultiplied.
pub(crate) fn encode(anim: &Animation, quality: u8) -> Result<Vec<u8>> {
    let (w, h) = (anim.width as usize, anim.height as usize);
    if w == 0 || h == 0 || anim.frames.is_empty() {
        return Err(Error::Unsupported("an empty picture".into()));
    }
    if w > 1 << 18 || h > 1 << 18 {
        return Err(Error::Unsupported("a picture too large for JPEG XL".into()));
    }
    let lossless = quality >= 100;
    let alpha = anim.frames.iter().any(|f| f.pixels.as_chunks::<4>().0.iter().any(|p| p[3] != 255));
    let grey = anim.frames.iter().all(|f| f.pixels.as_chunks::<4>().0.iter().all(|p| p[0] == p[1] && p[1] == p[2]));
    let animated = anim.frames.len() > 1;
    let info = Info { width: w, height: h, alpha, grey, xyb: !lossless, animated };
    let distance = if lossless { 0.0 } else { distance_of(quality) };
    let mut out = Writer::new();
    write_image_header(&mut out, &info, anim.loops as u32);
    let mut prev: Option<&[u8]> = None;
    for (i, f) in anim.frames.iter().enumerate() {
        let is_last = i + 1 == anim.frames.len();
        let rect = match prev {
            Some(p) => changed(p, &f.pixels, w, h).unwrap_or((0, 0, 1, 1)),
            None => (0, 0, w, h),
        };
        let partial = prev.is_some() && rect != (0, 0, w, h);
        let px = if rect == (0, 0, w, h) { f.pixels.clone() } else { crop(&f.pixels, w, rect) };
        let duration = animated.then(|| (f.duration.as_millis().min(u32::MAX as u128) as u32).max(1));
        let (rw, rh) = (rect.2, rect.3);
        let (sections, opts) = if lossless {
            let s = modular_frame(&px, rw, rh, &info);
            let o = FrameOpts {
                modular: true,
                rect: (rect.0 as i32, rect.1 as i32, rw as u32, rh as u32),
                partial,
                duration,
                is_last,
                gab: false,
                epf_iters: 0,
                x_qm_scale: 2,
                b_qm_scale: 2,
            };
            (s, o)
        } else {
            let e = enc_vardct::encode_frame(&px, rw, rh, &info, distance);
            let o = FrameOpts {
                modular: false,
                rect: (rect.0 as i32, rect.1 as i32, rw as u32, rh as u32),
                partial,
                duration,
                is_last,
                gab: e.gab,
                epf_iters: e.epf_iters,
                x_qm_scale: e.x_qm_scale,
                b_qm_scale: e.b_qm_scale,
            };
            (e.sections, o)
        };
        write_frame_header(&mut out, &info, &opts);
        write_sections(&mut out, sections);
        prev = Some(&f.pixels);
    }
    Ok(out.finish())
}
