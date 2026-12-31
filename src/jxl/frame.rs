//! One frame: its sections, the modular and VarDCT data, and the stages
//! up to the colour transform (filters, patches, splines, upsampling and
//! noise).
//!
//! Section order, stream ids and stage order follow libjxl, Copyright (c)
//! the JPEG XL Project Authors, BSD-3-Clause.

use std::sync::Mutex;

use super::bits::Bits;
use super::blend::Ref;
use super::features::{add_noise, draw_splines, read_noise, Patches, Splines};
use super::filters::{chroma_upsample, epf, gaborish, upsample, Sigma, INV_SIGMA_NUM};
use super::headers::{FrameHeader, ImageHeader, Toc, FLAG_NOISE, FLAG_PATCHES, FLAG_SKIP_ADAPTIVE_LF_SMOOTHING, FLAG_SPLINES, FLAG_USE_LF_FRAME, MAX_PIXELS};
use super::modular::{read_full, read_stream, Channel, Image, Tree};
use super::plane::{par_for, Plane};
use super::vardct::{self, Coeffs, Geometry, HfGlobal};
use super::{bad, Res};

/// What earlier frames left for this one.
pub(crate) struct Ctx<'a> {
    pub(crate) img: &'a ImageHeader,
    pub(crate) refs: &'a [Ref; 4],
    pub(crate) lf_frames: &'a [Option<[Plane; 3]>; 4],
    pub(crate) visible: u32,
    pub(crate) nonvisible: u32,
}

/// A decoded frame before its colour transform: three colour planes then
/// the extra channels, at the frame's full size.
pub(crate) struct Decoded {
    pub(crate) fh: FrameHeader,
    pub(crate) planes: Vec<Plane>,
}

/// Reads the header and table of contents of the frame at `at` and
/// returns the header and the byte range of its sections.
pub(crate) fn read_header(data: &[u8], at: usize, img: &ImageHeader, size: (u32, u32)) -> Res<(FrameHeader, Toc, usize)> {
    let mut br = Bits::new(&data[at..]);
    let fh = FrameHeader::read(&mut br, img, size)?;
    let toc = Toc::read(&mut br, &fh)?;
    let start = at + (br.position() / 8) as usize;
    if start.checked_add(toc.total).is_none_or(|e| e > data.len()) {
        return Err(bad("the data ends early"));
    }
    Ok((fh, toc, start))
}

struct Global {
    patches: Option<Patches>,
    splines: Option<Splines>,
    noise: Option<[f32; 8]>,
    lf_dequant: [f32; 3],
    vardct: Option<vardct::Global>,
    tree: Option<Tree>,
}

/// Places of the global modular channels, for the groups.
#[derive(Clone)]
struct Layout {
    chans: Vec<(usize, usize, i32, i32)>,
    begin: usize,
    bit_depth: u32,
}

impl Layout {
    /// Decodes the part of the remaining channels inside `rect` (in sample
    /// coordinates) whose shift lies in `shifts`.
    fn group(
        &self,
        br: &mut Bits,
        rect: (usize, usize, usize, usize),
        shifts: (i32, i32),
        stream: u32,
        tree: Option<&Tree>,
    ) -> Res<Vec<(usize, usize, usize, Channel)>> {
        let mut want = Vec::new();
        for (c, &(w, h, hs, vs)) in self.chans.iter().enumerate().skip(self.begin) {
            if hs < 0 || vs < 0 {
                return Err(bad("a channel with a negative shift"));
            }
            let s = hs.min(vs);
            if s < shifts.0 || s > shifts.1 {
                continue;
            }
            let (x0, y0) = (rect.0 >> hs, rect.1 >> vs);
            let rw = if x0 < w { (rect.2 >> hs).min(w - x0) } else { 0 };
            let rh = if y0 < h { (rect.3 >> vs).min(h - y0) } else { 0 };
            if rw == 0 || rh == 0 {
                continue;
            }
            want.push((c, x0, y0, (rw, rh, hs, vs)));
        }
        if want.is_empty() {
            return Ok(Vec::new());
        }
        let sizes: Vec<_> = want.iter().map(|w| w.3).collect();
        let mut img = Image::new(&sizes, self.bit_depth);
        read_full(br, &mut img, stream, tree)?;
        if img.channels.len() != want.len() {
            return Err(bad("a modular group with the wrong channels"));
        }
        let mut out = Vec::with_capacity(want.len());
        for ((c, x0, y0, (w, h, _, _)), mut ch) in want.into_iter().zip(img.channels) {
            if ch.w != w || ch.h != h {
                return Err(bad("a modular group of the wrong size"));
            }
            ch.alloc();
            out.push((c, x0, y0, ch));
        }
        Ok(out)
    }
}

fn paste(img: &mut Image, parts: Vec<(usize, usize, usize, Channel)>) {
    for (c, x0, y0, ch) in parts {
        let dst = &mut img.channels[c];
        dst.alloc();
        for y in 0..ch.h {
            let at = (y0 + y) * dst.w + x0;
            dst.data[at..at + ch.w].copy_from_slice(ch.row(y));
        }
    }
}

/// Decodes the sections of a frame.
pub(crate) fn decode(data: &[u8], fh: FrameHeader, toc: &Toc, start: usize, ctx: &Ctx) -> Res<Decoded> {
    let img = ctx.img;
    let full_w = fh.width.div_ceil(1 << (3 * fh.lf_level)) as usize;
    let full_h = fh.height.div_ceil(1 << (3 * fh.lf_level)) as usize;
    if full_w as u64 * full_h as u64 > MAX_PIXELS {
        return Err(crate::error::Error::Unsupported("a JPEG XL frame too large to decode".into()));
    }
    let w = fh.sample_width() as usize;
    let h = fh.sample_height() as usize;
    let gd = fh.group_dim() as usize;
    let nlf = fh.num_lf_groups() as usize;
    let ng = fh.num_groups() as usize;
    let nec = img.ec.len();
    let single = toc.sections.len() == 1;
    let body = &data[start..];
    let section = |i: usize| section_bits(body, toc, i);
    let mut shared = if single { Some(section(0)) } else { None };
    let use_lf_frame = fh.has(FLAG_USE_LF_FRAME);

    // LF global.
    let mut br0 = if single { None } else { Some(section(0)) };
    let br = shared.as_mut().or(br0.as_mut()).unwrap();
    let geo = Geometry::new(&fh);
    let patches = if fh.has(FLAG_PATCHES) {
        let (pw, ph) = if fh.modular { (w, h) } else { (geo.bw * 8, geo.bh * 8) };
        Some(Patches::read(br, pw, ph, nec, ctx.refs)?)
    } else {
        None
    };
    let splines = if fh.has(FLAG_SPLINES) { Some(Splines::read(br, w * h)?) } else { None };
    let noise = if fh.has(FLAG_NOISE) { Some(read_noise(br)) } else { None };
    let lf_dequant = if br.bit() {
        [1.0 / 4096.0, 1.0 / 512.0, 1.0 / 256.0]
    } else {
        let mut d = [0f32; 3];
        for v in d.iter_mut() {
            *v = br.f16()? / 128.0;
            if v.is_nan() || *v < 1e-8 {
                return Err(bad("an LF quantizer out of range"));
            }
        }
        d
    };
    let vglobal = if fh.modular { None } else { Some(vardct::Global::read(br)?) };
    let ncolour = if fh.modular { fh.colour_channels } else { 0 };
    let tree = if br.bit() {
        let limit = 1024 + w * h * (ncolour + nec) / 16;
        Some(Tree::read(br, limit)?)
    } else {
        None
    };
    br.check()?;
    let g = Global { patches, splines, noise, lf_dequant, vardct: vglobal, tree };

    // Global modular image.
    let mut chans = Vec::new();
    let shifts = fh.chroma_shifts();
    for &shift in &shifts[..ncolour] {
        let (hs, vs) = if fh.ycbcr { shift } else { (0, 0) };
        chans.push((w.div_ceil(1 << hs), h.div_ceil(1 << vs), hs as i32, vs as i32));
    }
    let up_log = fh.upsampling.trailing_zeros() as i32;
    for &ecup in &fh.ec_upsampling {
        let s = ecup.trailing_zeros() as i32 - up_log;
        chans.push((full_w.div_ceil(ecup as usize), full_h.div_ceil(ecup as usize), s, s));
    }
    let mut gimg = Image::new(&chans, img.depth.bits);
    read_stream(br, &mut gimg, 0, g.tree.as_ref(), gd)?;
    br.check()?;
    for c in gimg.channels.iter_mut() {
        c.alloc();
    }
    let begin = gimg
        .channels
        .iter()
        .enumerate()
        .position(|(i, c)| i >= gimg.nb_meta && (c.w > gd || c.h > gd))
        .unwrap_or(gimg.channels.len());
    let layout = Layout {
        chans: gimg.channels.iter().map(|c| (c.w, c.h, c.hshift, c.vshift)).collect(),
        begin,
        bit_depth: img.depth.bits,
    };

    // LF groups.
    let lf_frame = if use_lf_frame && !fh.modular {
        Some(ctx.lf_frames[fh.lf_level as usize].as_ref().ok_or_else(|| bad("a missing LF frame"))?)
    } else {
        None
    };
    let vframe = g.vardct.as_ref().map(|_| vardct::Frame::new(geo, lf_frame));
    let state = Mutex::new((vframe, gimg));
    let tree = g.tree.as_ref();
    let lf_group = |i: usize, br: &mut Bits<'_>| -> Res<()> {
        let lfg = match &g.vardct {
            Some(_) if !use_lf_frame => {
                Some(vardct::read_lf_group(br, &geo, i, 1 + i as u32, tree, img.depth.bits)?)
            }
            _ => None,
        };
        let lfx = fh.lf_groups_x() as usize;
        let rect = ((i % lfx) * gd * 8, (i / lfx) * gd * 8, gd * 8, gd * 8);
        let parts = layout.group(br, rect, (3, 1000), (1 + nlf + i) as u32, tree)?;
        let meta = match &g.vardct {
            Some(_) => Some(vardct::read_meta(br, &geo, i, (1 + 2 * nlf + i) as u32, tree, img.depth.bits)?),
            None => None,
        };
        br.check()?;
        let mut st = state.lock().unwrap();
        let (vf, gimg) = &mut *st;
        if let (Some(vf), Some(vg)) = (vf.as_mut(), g.vardct.as_ref()) {
            if let Some(l) = &lfg {
                vf.put_lf(l, vg, g.lf_dequant);
            }
            if let Some(m) = &meta {
                vf.put_meta(m)?;
            }
        }
        paste(gimg, parts);
        Ok(())
    };
    if single {
        lf_group(0, shared.as_mut().unwrap())?;
    } else {
        par_for(nlf, |i| lf_group(i, &mut section(1 + i)))?;
    }
    let (mut vframe, mut gimg) = state.into_inner().unwrap();
    if let (Some(vf), Some(vg)) = (vframe.as_mut(), g.vardct.as_ref())
        && !use_lf_frame
        && !fh.has(FLAG_SKIP_ADAPTIVE_LF_SMOOTHING)
    {
        vf.smooth_lf(vg, g.lf_dequant);
    }

    // HF global.
    let hf = match &g.vardct {
        Some(vg) => {
            let mut own = if single { None } else { Some(section(1 + nlf)) };
            let br = shared.as_mut().or(own.as_mut()).unwrap();
            let hf = HfGlobal::read(br, &fh, vg.block_ctx.clusters, tree, (1 + 3 * nlf) as u32)?;
            br.check()?;
            Some(hf)
        }
        None => None,
    };

    // Pass groups.
    let colour: Option<Mutex<[Plane; 3]>> = vframe.as_ref().map(|_| {
        Mutex::new(std::array::from_fn(|c| {
            let (hs, vs) = geo.shifts[c];
            Plane::new((geo.bw * 8) >> hs, (geo.bh * 8) >> vs)
        }))
    });
    let gstate = Mutex::new(&mut gimg);
    let passes = fh.passes.num as usize;
    let group = tie(body, |gi: usize, single_br: Option<&mut Bits>| -> Res<()> {
        let mut coeffs = vframe.as_ref().map(|_| Coeffs::new(&geo, gi));
        let gx = gi % fh.groups_x() as usize;
        let gy = gi / fh.groups_x() as usize;
        let rect = (gx * gd, gy * gd, gd, gd);
        let mut parts = Vec::new();
        let mut single_br = single_br;
        for p in 0..passes {
            let mut own;
            let br: &mut Bits<'_> = match single_br.as_deref_mut() {
                Some(b) => b,
                None => {
                    own = section(2 + nlf + p * ng + gi);
                    &mut own
                }
            };
            if let (Some(vf), Some(vg), Some(hf), Some(co)) = (vframe.as_ref(), g.vardct.as_ref(), hf.as_ref(), coeffs.as_mut()) {
                vardct::read_coeffs(br, vf, vg, hf, p, fh.passes.shift[p], gi, co)?;
            }
            let stream = (1 + 3 * nlf + 17 + p * ng + gi) as u32;
            let (lo, hi) = fh.passes.shift_bracket(p as u32);
            parts.extend(layout.group(br, rect, (lo, hi), stream, tree)?);
            br.check()?;
        }
        if let (Some(vf), Some(vg), Some(hf), Some(co), Some(colour)) =
            (vframe.as_ref(), g.vardct.as_ref(), hf.as_ref(), coeffs.as_ref(), colour.as_ref())
        {
            let tile = vardct::reconstruct(vf, vg, hf, &img.opsin, &fh, gi, co);
            let (gx0, gy0, _, _) = geo.group_rect(gi);
            let mut planes = colour.lock().unwrap();
            for c in 0..3 {
                let (hs, vs) = geo.shifts[c];
                let (x0, y0) = ((gx0 * 8) >> hs, (gy0 * 8) >> vs);
                let t = &tile[c];
                for y in 0..t.h {
                    planes[c].row_mut(y0 + y)[x0..x0 + t.w].copy_from_slice(t.row(y));
                }
            }
        }
        if !parts.is_empty() {
            paste(&mut gstate.lock().unwrap(), parts);
        }
        Ok(())
    });
    if single {
        group(0, shared.as_mut())?;
    } else {
        par_for(ng, |gi| group(gi, None))?;
    }
    gimg.undo_transforms()?;

    // Samples as floats.
    let mut planes: Vec<Plane> = Vec::with_capacity(3 + nec);
    let ec_first;
    if let Some(colour) = colour {
        let tiles = colour.into_inner().unwrap();
        for (c, t) in tiles.into_iter().enumerate() {
            let (hs, vs) = geo.shifts[c];
            if hs > 0 || vs > 0 {
                planes.push(chroma_upsample(&t, hs > 0, vs > 0, w, h));
            } else {
                planes.push(t.resized(w, h));
            }
        }
        ec_first = 0;
    } else {
        let chs = &gimg.channels;
        if chs.len() < ncolour + nec {
            return Err(bad("a modular image with too few channels"));
        }
        if img.xyb {
            let y = &chs[0];
            let x = &chs[1];
            let b = &chs[2];
            if [x, y, b].iter().any(|c| c.w != w || c.h != h) {
                return Err(bad("a colour channel of the wrong size"));
            }
            let f = g.lf_dequant;
            planes.push(Plane { w, h, data: x.data.iter().map(|&v| v as f32 * f[0]).collect() });
            planes.push(Plane { w, h, data: y.data.iter().map(|&v| v as f32 * f[1]).collect() });
            planes.push(Plane { w, h, data: b.data.iter().zip(&y.data).map(|(&v, &yv)| (v as f32 + yv as f32) * f[2]).collect() });
        } else {
            let depth = img.depth;
            for c in 0..3 {
                let ch = &chs[c.min(ncolour - 1)];
                let (hs, vs) = if fh.ycbcr { shifts[c] } else { (0, 0) };
                let (cw, chh) = (w.div_ceil(1 << hs), h.div_ceil(1 << vs));
                if ch.w != cw || ch.h != chh {
                    return Err(bad("a colour channel of the wrong size"));
                }
                let p = Plane { w: cw, h: chh, data: ch.data.iter().map(|&v| depth.to_float(v)).collect() };
                planes.push(if hs > 0 || vs > 0 { chroma_upsample(&p, hs > 0, vs > 0, w, h) } else { p });
            }
        }
        ec_first = ncolour;
    }
    for (i, e) in img.ec.iter().enumerate() {
        let ch = &gimg.channels[ec_first + i];
        planes.push(Plane { w: ch.w, h: ch.h, data: ch.data.iter().map(|&v| e.depth.to_float(v)).collect() });
    }
    drop(gimg);

    // Restoration filters.
    if let Some(gab) = &fh.gabor {
        gaborish(&mut planes[..3], gab);
    }
    if let Some(e) = fh.epf.as_ref().filter(|e| e.iters > 0) {
        let sigma = match (&vframe, &g.vardct) {
            (Some(vf), Some(vg)) => {
                let base = e.quant_mul * 65536.0 / (vg.global_scale as f32 * INV_SIGMA_NUM);
                let data = vf
                    .qf
                    .iter()
                    .zip(&vf.sharp)
                    .map(|(&q, &s)| 1.0 / (base / q as f32 * e.sharp_lut[s as usize]).min(-1e-4))
                    .collect();
                Sigma { w: geo.bw, data }
            }
            _ => Sigma::constant(e, w, h),
        };
        epf(&mut planes[..3], e, &sigma);
    }
    drop(vframe);

    // Extra channels to full size unless they go with the colour.
    let up = fh.upsampling as usize;
    let late = up != 1 && fh.ec_upsampling.iter().all(|&u| u as usize == up);
    if !late {
        for (i, &u) in fh.ec_upsampling.iter().enumerate() {
            if u != 1 {
                let p = &planes[3 + i];
                let (tw, th) = (p.w * u as usize, p.h * u as usize);
                planes[3 + i] = upsample_n(p, u as usize, img, tw.min(full_w), th.min(full_h));
            }
        }
    }
    if let Some(p) = &g.patches {
        p.apply(&mut planes, ctx.refs, &img.ec);
    }
    if let Some(s) = &g.splines {
        let cfl = g.vardct.as_ref().map(|v| v.cfl).unwrap_or_default();
        let segs = s.segments(full_w, full_h, cfl.base_x, cfl.base_b)?;
        draw_splines(&mut planes[..3], &segs);
    }
    if up != 1 {
        let n = if late { planes.len() } else { 3 };
        for p in planes.iter_mut().take(n) {
            *p = upsample_n(p, up, img, full_w, full_h);
        }
    }
    if let Some(lut) = &g.noise {
        let cfl = g.vardct.as_ref().map(|v| v.cfl).unwrap_or_default();
        add_noise(&mut planes[..3], lut, gd, up, ctx.visible, ctx.nonvisible, cfl.base_x, cfl.base_b);
    }
    for p in planes.iter_mut() {
        if p.w != full_w || p.h != full_h {
            *p = p.resized(full_w, full_h);
        }
    }
    Ok(Decoded { fh, planes })
}

/// Upsamples by 2, 4 or 8 in steps the weights allow.
fn upsample_n(p: &Plane, n: usize, img: &ImageHeader, w: usize, h: usize) -> Plane {
    match n {
        2 => upsample(p, 2, &img.up2, w, h),
        4 => upsample(p, 4, &img.up4, w, h),
        8 => upsample(p, 8, &img.up8, w, h),
        _ => p.resized(w, h),
    }
}

fn section_bits<'a>(body: &'a [u8], toc: &Toc, i: usize) -> Bits<'a> {
    let (off, len) = toc.sections[i];
    Bits::new(&body[off..off + len])
}

/// Ties the section readers a group closure gets to the frame data.
fn tie<'d, F: Fn(usize, Option<&mut Bits<'d>>) -> Res<()>>(_: &'d [u8], f: F) -> F {
    f
}
