//! Patches, splines and noise.
//!
//! Limits, the spline curve and rendering steps, the noise generator and the
//! noise model follow libjxl, Copyright (c) the JPEG XL Project Authors,
//! BSD-3-Clause.

use super::bits::{unpack_signed, Bits};
use super::blend::{blend_span, Mode, Ref, BLEND_ABOVE, BLEND_BELOW, MUL, WADD_ABOVE, WADD_BELOW};
use super::entropy::{Code, Reader};
use super::headers::ExtraChannel;
use super::plane::{mirror, Plane};
use super::{bad, Res};

pub(crate) struct Patch {
    slot: usize,
    rx: usize,
    ry: usize,
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    /// Colour blending, then one per extra channel.
    modes: Vec<Mode>,
}

pub(crate) struct Patches {
    list: Vec<Patch>,
}

impl Patches {
    /// Reads the patches of a frame of `w` x `h` (padded to blocks).
    pub(crate) fn read(br: &mut Bits, w: usize, h: usize, num_ec: usize, refs: &[Ref; 4]) -> Res<Self> {
        let code = Code::read(br, 10)?;
        let mut r = Reader::new(&code, br);
        let num_ref = r.read(br, 0) as usize;
        let max_ref = 1024 + w * h / 4;
        let max_patches = max_ref * 4;
        if num_ref > max_ref {
            return Err(bad("too many patches"));
        }
        let mut list: Vec<Patch> = Vec::new();
        let mut total = 0usize;
        for _ in 0..num_ref {
            let slot = r.read(br, 1) as usize;
            if slot >= 4 || refs[slot].is_empty() {
                return Err(bad("a patch from a missing frame"));
            }
            if !refs[slot].pre_ct {
                return Err(bad("a patch from a frame saved after its colour transform"));
            }
            let (rw, rh) = refs[slot].size();
            let rx = r.read(br, 3) as usize;
            let ry = r.read(br, 3) as usize;
            let pw = r.read(br, 2) as usize + 1;
            let ph = r.read(br, 2) as usize + 1;
            if pw > rw || ph > rh || rx > rw - pw || ry > rh - ph {
                return Err(bad("a patch outside its frame"));
            }
            let count = r.read(br, 7) as usize;
            if count > max_patches {
                return Err(bad("too many patches"));
            }
            total += count + 1;
            if total > max_patches {
                return Err(bad("too many patches"));
            }
            br.check()?;
            for i in 0..=count {
                let (x, y) = if i == 0 {
                    (r.read(br, 4) as usize, r.read(br, 4) as usize)
                } else {
                    let last = list.last().unwrap();
                    let dx = unpack_signed(r.read(br, 6)) as i64;
                    let dy = unpack_signed(r.read(br, 6)) as i64;
                    let x = last.x as i64 + dx;
                    let y = last.y as i64 + dy;
                    if x < 0 || y < 0 {
                        return Err(bad("a patch at a negative position"));
                    }
                    (x as usize, y as usize)
                };
                if pw > w || ph > h || x > w - pw || y > h - ph {
                    return Err(bad("a patch outside the frame"));
                }
                let mut modes = Vec::with_capacity(num_ec + 1);
                for _ in 0..=num_ec {
                    let mode = r.read(br, 5);
                    if mode >= 8 {
                        return Err(bad("an unknown patch blend mode"));
                    }
                    let mode = mode as u8;
                    let uses_alpha = matches!(mode, BLEND_ABOVE | BLEND_BELOW | WADD_ABOVE | WADD_BELOW);
                    let alpha = if uses_alpha && num_ec > 1 { r.read(br, 8) as usize } else { 0 };
                    if uses_alpha && alpha >= num_ec.max(1) {
                        return Err(bad("a patch alpha channel out of range"));
                    }
                    let clamp = if uses_alpha || mode == MUL { r.read(br, 9) != 0 } else { false };
                    modes.push(Mode { mode, alpha, clamp });
                }
                list.push(Patch { slot, rx, ry, w: pw, h: ph, x, y, modes });
            }
        }
        r.finish()?;
        br.check()?;
        Ok(Patches { list })
    }

    /// Draws the patches onto `planes` (three colour planes, then the
    /// extra channels).
    pub(crate) fn apply(&self, planes: &mut [Plane], refs: &[Ref; 4], ec: &[ExtraChannel]) {
        let nc = planes.len();
        let mut tmp: Vec<Vec<f32>> = Vec::new();
        for p in &self.list {
            let src = &refs[p.slot];
            if src.planes.len() < nc {
                continue;
            }
            let w = p.w.min(planes[0].w.saturating_sub(p.x));
            if w == 0 {
                continue;
            }
            tmp.resize(nc, Vec::new());
            for t in tmp.iter_mut() {
                t.clear();
                t.resize(w, 0.0);
            }
            for dy in 0..p.h {
                let y = p.y + dy;
                if y >= planes[0].h {
                    break;
                }
                {
                    let bg: Vec<&[f32]> = planes.iter().map(|pl| &pl.row(y)[p.x..p.x + w]).collect();
                    let fg: Vec<&[f32]> =
                        src.planes[..nc].iter().map(|pl| &pl.row(p.ry + dy)[p.rx..p.rx + w]).collect();
                    blend_span(&bg, &fg, &mut tmp, p.modes[0], &p.modes[1..], ec);
                }
                for (pl, t) in planes.iter_mut().zip(&tmp) {
                    pl.row_mut(y)[p.x..p.x + w].copy_from_slice(t);
                }
            }
        }
    }
}

struct QSpline {
    start: (i64, i64),
    deltas: Vec<(i64, i64)>,
    colour: [[i32; 32]; 3],
    sigma: [i32; 32],
}

pub(crate) struct Splines {
    adjust: i32,
    list: Vec<QSpline>,
}

const POS_LIMIT: i64 = 1 << 23;

impl Splines {
    pub(crate) fn read(br: &mut Bits, num_pixels: usize) -> Res<Self> {
        let code = Code::read(br, 6)?;
        let mut r = Reader::new(&code, br);
        let num = r.read(br, 2) as usize;
        let max_points = (1usize << 20).min(num_pixels / 2);
        if num + 1 > max_points {
            return Err(bad("too many splines"));
        }
        let num = num + 1;
        let mut starts = Vec::with_capacity(num);
        let (mut lx, mut ly) = (0i64, 0i64);
        for i in 0..num {
            let dx = r.read(br, 1);
            let dy = r.read(br, 1);
            let (x, y) = if i == 0 {
                (dx as i64, dy as i64)
            } else {
                (unpack_signed(dx) as i64 + lx, unpack_signed(dy) as i64 + ly)
            };
            if x.abs() >= POS_LIMIT || y.abs() >= POS_LIMIT {
                return Err(bad("a spline out of range"));
            }
            starts.push((x, y));
            lx = x;
            ly = y;
        }
        let adjust = unpack_signed(r.read(br, 0));
        let mut list = Vec::with_capacity(num);
        let mut total = num;
        for start in starts {
            let n = r.read(br, 3) as usize;
            total += n;
            if n > max_points || total > max_points {
                return Err(bad("too many spline points"));
            }
            let mut deltas = Vec::with_capacity(n);
            for _ in 0..n {
                let dx = unpack_signed(r.read(br, 4)) as i64;
                let dy = unpack_signed(r.read(br, 4)) as i64;
                if dx.abs() >= 1 << 30 || dy.abs() >= 1 << 30 {
                    return Err(bad("a spline out of range"));
                }
                deltas.push((dx, dy));
            }
            br.check()?;
            let mut dct = |br: &mut Bits| -> Res<[i32; 32]> {
                let mut out = [0i32; 32];
                for v in out.iter_mut() {
                    *v = unpack_signed(r.read(br, 5));
                    if *v == i32::MIN {
                        return Err(bad("a spline coefficient out of range"));
                    }
                }
                Ok(out)
            };
            let colour = [dct(br)?, dct(br)?, dct(br)?];
            let sigma = dct(br)?;
            list.push(QSpline { start, deltas, colour, sigma });
        }
        r.finish()?;
        br.check()?;
        Ok(Splines { adjust, list })
    }

    /// The segments to draw on a `w` x `h` frame, with the colour
    /// correlation factors from Y to X and B.
    pub(crate) fn segments(&self, w: usize, h: usize, ytox: f32, ytob: f32) -> Res<Vec<Segment>> {
        let image_size = (w * h) as u64;
        let area_limit = (1024 * image_size + (1u64 << 32)).min(1 << 42);
        let mut area = 0u64;
        let quant = if self.adjust >= 0 { 1.0 + 0.125 * self.adjust as f32 } else { 1.0 / (1.0 - 0.125 * self.adjust as f32) };
        let inv_quant = 1.0 / quant;
        const WEIGHT: [f32; 4] = [0.0042, 0.075, 0.07, 0.3333];
        let mut out = Vec::new();
        for s in &self.list {
            let (mut cx, mut cy) = s.start;
            let mut points = vec![(cx as f32, cy as f32)];
            let (mut ddx, mut ddy) = (0i64, 0i64);
            let mut manhattan = 0u64;
            for &(dx, dy) in &s.deltas {
                ddx += dx;
                ddy += dy;
                if ddx.abs() >= POS_LIMIT || ddy.abs() >= POS_LIMIT {
                    return Err(bad("a spline out of range"));
                }
                manhattan += (ddx.unsigned_abs()) + (ddy.unsigned_abs());
                if manhattan > area_limit {
                    return Err(bad("a spline too long"));
                }
                cx += ddx;
                cy += ddy;
                if cx.abs() >= POS_LIMIT || cy.abs() >= POS_LIMIT {
                    return Err(bad("a spline out of range"));
                }
                points.push((cx as f32, cy as f32));
            }
            let mut colour = [[0f32; 32]; 3];
            for c in 0..3 {
                for i in 0..32 {
                    let f = if i == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
                    colour[c][i] = s.colour[c][i] as f32 * f * WEIGHT[c] * inv_quant;
                }
            }
            for i in 0..32 {
                colour[0][i] += ytox * colour[1][i];
                colour[2][i] += ytob * colour[1][i];
            }
            let mut cmax = [0u64; 3];
            for (m, col) in cmax.iter_mut().zip(&s.colour) {
                for &v in col {
                    *m += (inv_quant * (v as f32).abs()).ceil() as u64;
                }
            }
            cmax[0] += (ytox.abs().ceil() as u64) * cmax[1];
            cmax[2] += (ytob.abs().ceil() as u64) * cmax[1];
            let max_colour = cmax.into_iter().max().unwrap();
            // Ceiling log2 of 1 + max_colour, at least 1.
            let logcolour = ((64 - max_colour.leading_zeros()) as u64).max(1);
            let weight_limit = ((area_limit as f32 / logcolour as f32) / manhattan.max(1) as f32).sqrt().ceil();
            let mut sigma = [0f32; 32];
            let mut width_est = 0u64;
            for i in 0..32 {
                let f = if i == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
                sigma[i] = s.sigma[i] as f32 * f * WEIGHT[3] * inv_quant;
                let wf = (inv_quant * (s.sigma[i] as f32).abs()).ceil();
                let wgt = weight_limit.min(wf.max(1.0)) as u64;
                width_est += wgt * wgt * logcolour;
            }
            area += width_est * manhattan;
            if area > area_limit {
                return Err(bad("splines too large"));
            }
            if points.windows(2).any(|p| p[0] == p[1]) {
                return Err(bad("a spline with repeated points"));
            }
            let curve = catmull_rom(&points);
            let mut along: Vec<((f32, f32), f32)> = Vec::new();
            equally_spaced(&curve, |p, d| along.push((p, d)));
            if along.len() < 2 {
                continue;
            }
            let arc = (along.len() - 2) as f32 + along.last().unwrap().1;
            if arc <= 0.0 {
                continue;
            }
            for (k, &(p, mul)) in along.iter().enumerate() {
                let progress = (k as f32 / arc).min(1.0);
                let t = 31.0 * progress;
                let col = [idct32(&colour[0], t), idct32(&colour[1], t), idct32(&colour[2], t)];
                let sg = idct32(&sigma, t);
                segment(h, p, mul, col, sg, &mut out);
            }
        }
        Ok(out)
    }
}

fn idct32(dct: &[f32; 32], t: f32) -> f32 {
    let mut r = 0f32;
    for (i, &v) in dct.iter().enumerate() {
        let a = std::f32::consts::PI / 32.0 * i as f32 * (t + 0.5);
        r += std::f32::consts::SQRT_2 * v * a.cos();
    }
    r
}

fn catmull_rom(pts: &[(f32, f32)]) -> Vec<(f32, f32)> {
    if pts.len() == 1 {
        return pts.to_vec();
    }
    const N: usize = 16;
    let mut p = Vec::with_capacity(pts.len() + 2);
    let (a, b) = (pts[0], pts[1]);
    p.push((a.0 + (a.0 - b.0), a.1 + (a.1 - b.1)));
    p.extend_from_slice(pts);
    let (y, z) = (pts[pts.len() - 1], pts[pts.len() - 2]);
    p.push((y.0 + (y.0 - z.0), y.1 + (y.1 - z.1)));
    let mut out = Vec::with_capacity((pts.len() - 1) * N + 1);
    for s in 0..p.len() - 3 {
        let q = &p[s..s + 4];
        out.push(q[1]);
        let mut d = [0f32; 3];
        let mut t = [0f32; 4];
        for k in 0..3 {
            d[k] = (q[k + 1].0 - q[k].0).hypot(q[k + 1].1 - q[k].1).sqrt();
            t[k + 1] = t[k] + d[k];
        }
        for i in 1..N {
            let tt = d[0] + (i as f32 / N as f32) * d[1];
            let mut a = [(0f32, 0f32); 3];
            for k in 0..3 {
                let f = (tt - t[k]) / d[k];
                a[k] = (q[k].0 + f * (q[k + 1].0 - q[k].0), q[k].1 + f * (q[k + 1].1 - q[k].1));
            }
            let mut b = [(0f32, 0f32); 2];
            for k in 0..2 {
                let f = (tt - t[k]) / (d[k] + d[k + 1]);
                b[k] = (a[k].0 + f * (a[k + 1].0 - a[k].0), a[k].1 + f * (a[k + 1].1 - a[k].1));
            }
            let f = (tt - t[1]) / d[1];
            out.push((b[0].0 + f * (b[1].0 - b[0].0), b[0].1 + f * (b[1].1 - b[0].1)));
        }
    }
    out.push(p[p.len() - 2]);
    out
}

/// Walks the polyline one pixel at a time, giving each point and its
/// distance from the one before.
fn equally_spaced(pts: &[(f32, f32)], mut f: impl FnMut((f32, f32), f32)) {
    let mut current = pts[0];
    f(current, 1.0);
    let mut next = 0;
    while next < pts.len() {
        let mut prev = current;
        let mut from_prev = 0f32;
        loop {
            if next == pts.len() {
                f(prev, from_prev);
                return;
            }
            let to_next = ((pts[next].0 - prev.0).powi(2) + (pts[next].1 - prev.1).powi(2)).sqrt();
            if from_prev + to_next >= 1.0 {
                let k = (1.0 - from_prev) / to_next;
                current = (prev.0 + k * (pts[next].0 - prev.0), prev.1 + k * (pts[next].1 - prev.1));
                f(current, 1.0);
                break;
            }
            from_prev += to_next;
            prev = pts[next];
            next += 1;
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Segment {
    cx: f32,
    cy: f32,
    colour: [f32; 3],
    inv_sigma: f32,
    sigma_intensity: f32,
    max_dist: f32,
    y0: usize,
    y1: usize,
}

fn segment(h: usize, p: (f32, f32), intensity: f32, colour: [f32; 3], sigma: f32, out: &mut Vec<Segment>) {
    if !(sigma.is_finite() && sigma != 0.0 && (1.0 / sigma).is_finite() && intensity.is_finite()) {
        return;
    }
    let mut max_colour = 0.01f32;
    for c in colour {
        max_colour = max_colour.max((c * intensity).abs());
    }
    let max_dist = (-2.0 * sigma * sigma * (0.1f32.ln() * 3.0 - max_colour.ln())).sqrt();
    let y0 = ((p.1 - max_dist).round() as i64).max(0);
    let y1 = ((p.1 + max_dist).round() as i64 + 1).min(h as i64);
    if y1 <= y0 {
        return;
    }
    out.push(Segment {
        cx: p.0,
        cy: p.1,
        colour,
        inv_sigma: 1.0 / sigma,
        sigma_intensity: 0.25 * sigma * intensity,
        max_dist,
        y0: y0 as usize,
        y1: y1 as usize,
    });
}

fn erf(x: f32) -> f32 {
    let a = x.abs();
    let d = (((a * 7.773_944e-2 + 2.052_600_2e-4) * a + 2.321_202_2e-1) * a + 2.778_208e-1) * a + 1.0;
    let d2 = d * d;
    let inv = 1.0 / d2;
    let r = 1.0 - inv * inv;
    if x <= 0.0 { -r } else { r }
}

/// Adds the segments to the three colour planes.
pub(crate) fn draw_splines(planes: &mut [Plane], segs: &[Segment]) {
    let (w, h) = (planes[0].w, planes[0].h);
    for s in segs {
        let x0 = ((s.cx - s.max_dist).round() as i64).max(0);
        let x1 = ((s.cx + s.max_dist).round() as i64 + 1).min(w as i64);
        if x1 <= x0 {
            continue;
        }
        for y in s.y0..s.y1.min(h) {
            let dy = y as f32 - s.cy;
            for x in x0 as usize..x1 as usize {
                let dx = x as f32 - s.cx;
                let dist = (dx * dx + dy * dy).sqrt();
                let one = erf((dist * 0.5 + 0.353_553_4) * s.inv_sigma) - erf((dist * 0.5 - 0.353_553_4) * s.inv_sigma);
                let v = s.sigma_intensity * one * one;
                for c in 0..3 {
                    let row = planes[c].row_mut(y);
                    row[x] += s.colour[c] * v;
                }
            }
        }
    }
}

/// Noise strength at eight intensity levels.
pub(crate) fn read_noise(br: &mut Bits) -> [f32; 8] {
    std::array::from_fn(|_| br.read(10) as f32 / 1024.0)
}

struct Rng {
    s0: [u64; 8],
    s1: [u64; 8],
}

fn split_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

impl Rng {
    fn new(a: u32, b: u32, c: u32, d: u32) -> Self {
        let mut s0 = [0u64; 8];
        let mut s1 = [0u64; 8];
        s0[0] = split_mix((((a as u64) << 32) + b as u64).wrapping_add(0x9E3779B97F4A7C15));
        s1[0] = split_mix((((c as u64) << 32) + d as u64).wrapping_add(0x9E3779B97F4A7C15));
        for i in 1..8 {
            s0[i] = split_mix(s0[i - 1]);
            s1[i] = split_mix(s1[i - 1]);
        }
        Rng { s0, s1 }
    }

    fn fill(&mut self, out: &mut [u32; 16]) {
        for i in 0..8 {
            let mut s1 = self.s0[i];
            let s0 = self.s1[i];
            let bits = s1.wrapping_add(s0);
            self.s0[i] = s0;
            s1 ^= s1 << 23;
            s1 ^= s0 ^ (s1 >> 18) ^ (s0 >> 5);
            self.s1[i] = s1;
            out[2 * i] = bits as u32;
            out[2 * i + 1] = (bits >> 32) as u32;
        }
    }
}

#[inline]
fn bits_to_float(b: u32) -> f32 {
    f32::from_bits((b >> 9) | 0x3F80_0000)
}

fn random_rect(rng: &mut Rng, p: &mut Plane, x0: usize, y0: usize, w: usize, h: usize) {
    let mut batch = [0u32; 16];
    for y in y0..y0 + h {
        let row = &mut p.row_mut(y)[x0..x0 + w];
        let mut x = 0;
        while x + 16 < w {
            rng.fill(&mut batch);
            for i in 0..16 {
                row[x + i] = bits_to_float(batch[i]);
            }
            x += 16;
        }
        rng.fill(&mut batch);
        for (i, v) in row[x..].iter_mut().enumerate() {
            *v = bits_to_float(batch[i]);
        }
    }
}

/// Adds noise to the colour planes of an upsampled frame of sample
/// groups `group_dim` wide.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_noise(
    planes: &mut [Plane],
    lut: &[f32; 8],
    group_dim: usize,
    upsampling: usize,
    visible: u32,
    nonvisible: u32,
    ytox: f32,
    ytob: f32,
) {
    if lut.iter().all(|&v| v == 0.0) {
        return;
    }
    let (w, h) = (planes[0].w, planes[0].h);
    let mut rnd = [Plane::new(w, h), Plane::new(w, h), Plane::new(w, h)];
    let gup = group_dim * upsampling;
    for gy in 0..h.div_ceil(gup) {
        for gx in 0..w.div_ceil(gup) {
            let gx1 = ((gx + 1) * gup).min(w);
            let gy1 = ((gy + 1) * gup).min(h);
            for iy in 0..upsampling {
                for ix in 0..upsampling {
                    let x0 = gx * gup + ix * group_dim;
                    let y0 = gy * gup + iy * group_dim;
                    if x0 >= gx1 || y0 >= gy1 {
                        continue;
                    }
                    let rw = group_dim.min(gx1 - x0);
                    let rh = group_dim.min(gy1 - y0);
                    let mut rng = Rng::new(visible, nonvisible, x0 as u32, y0 as u32);
                    for p in rnd.iter_mut() {
                        random_rect(&mut rng, p, x0, y0, rw, rh);
                    }
                }
            }
        }
    }
    // Laplacian-like filter of the random planes.
    let conv: Vec<Plane> = rnd
        .iter()
        .map(|p| {
            let mut o = Plane::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    let mut others = 0f32;
                    for dy in -2isize..=2 {
                        let yy = mirror(y as isize + dy, h);
                        for dx in -2isize..=2 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            others += p.data[yy * w + mirror(x as isize + dx, w)];
                        }
                    }
                    o.data[y * w + x] = others * 0.16 + p.data[y * w + x] * -3.84;
                }
            }
            o
        })
        .collect();
    let strength = |v: f32| -> f32 {
        let s = (v * 6.0).max(0.0);
        let (i, f) = if s >= 7.0 { (6usize, 1.0) } else { (s.floor() as usize, s - s.floor()) };
        let i = i.min(6);
        (lut[i] + (lut[i + 1] - lut[i]) * f).clamp(0.0, 1.0)
    };
    const CORR: f32 = 0.992_187_5;
    const NCORR: f32 = 0.007_812_5;
    for i in 0..w * h {
        let vx = planes[0].data[i];
        let vy = planes[1].data[i];
        let sg = strength((vy - vx) * 0.5);
        let sr = strength((vy + vx) * 0.5);
        let nr = conv[0].data[i] * 0.22;
        let ng = conv[1].data[i] * 0.22;
        let nc = conv[2].data[i] * 0.22;
        let red = sr * (NCORR * nr + CORR * nc);
        let green = sg * (NCORR * ng + CORR * nc);
        let rg = red + green;
        planes[0].data[i] += ytox * rg + (red - green);
        planes[1].data[i] += rg;
        planes[2].data[i] += ytob * rg;
    }
}
