//! Restoration filters and resampling: chroma upsampling, Gaborish, the
//! edge-preserving filter and the 2x/4x/8x upsampling.
//!
//! The filter weights and steps follow libjxl, Copyright (c) the JPEG XL
//! Project Authors, BSD-3-Clause.

use super::headers::{Epf, Gabor};
use super::plane::{mirror, par_rows, Plane};

/// A copy of `p` with `b` mirrored samples around it.
fn padded(p: &Plane, b: usize) -> Plane {
    let (w, h) = (p.w + 2 * b, p.h + 2 * b);
    let mut out = Plane::new(w, h);
    for y in 0..h {
        let sy = mirror(y as isize - b as isize, p.h);
        let src = p.row(sy);
        let row = out.row_mut(y);
        row[b..b + p.w].copy_from_slice(src);
        for x in 0..b {
            row[x] = src[mirror(x as isize - b as isize, p.w)];
            row[b + p.w + x] = src[mirror((p.w + x) as isize, p.w)];
        }
    }
    out
}

/// Doubles `p` horizontally and/or vertically to `w` x `h`.
pub(crate) fn chroma_upsample(p: &Plane, hs: bool, vs: bool, w: usize, h: usize) -> Plane {
    let src = p.resized(if hs { w.div_ceil(2) } else { w }, if vs { h.div_ceil(2) } else { h });
    let mut cur = src;
    if hs {
        let mut o = Plane::new(cur.w * 2, cur.h);
        for y in 0..cur.h {
            let r = cur.row(y);
            let n = r.len();
            let out = o.row_mut(y);
            for x in 0..n {
                let c = r[x] * 0.75;
                let l = r[mirror(x as isize - 1, n)];
                let rr = r[mirror(x as isize + 1, n)];
                out[2 * x] = c + 0.25 * l;
                out[2 * x + 1] = c + 0.25 * rr;
            }
        }
        cur = o;
    }
    if vs {
        let mut o = Plane::new(cur.w, cur.h * 2);
        for y in 0..cur.h {
            let t = cur.row(mirror(y as isize - 1, cur.h)).to_vec();
            let b = cur.row(mirror(y as isize + 1, cur.h)).to_vec();
            let m = cur.row(y).to_vec();
            for x in 0..cur.w {
                let c = m[x] * 0.75;
                o.data[2 * y * cur.w + x] = c + 0.25 * t[x];
                o.data[(2 * y + 1) * cur.w + x] = c + 0.25 * b[x];
            }
        }
        cur = o;
    }
    cur.resized(w, h)
}

/// The 3x3 Gaborish smoothing of the three colour planes.
pub(crate) fn gaborish(planes: &mut [Plane], g: &Gabor) {
    for (c, p) in planes.iter_mut().take(3).enumerate() {
        let [w1, w2] = g.weights[c];
        let div = 1.0 + 4.0 * (w1 + w2);
        let (w0, w1, w2) = (1.0 / div, w1 / div, w2 / div);
        let src = padded(p, 1);
        let pw = src.w;
        let w = p.w;
        par_rows(&mut p.data, w, |y0, rows| {
            for (i, row) in rows.chunks_exact_mut(w).enumerate() {
                let y = y0 + i + 1;
                let t = &src.data[(y - 1) * pw..y * pw];
                let m = &src.data[y * pw..(y + 1) * pw];
                let b = &src.data[(y + 1) * pw..(y + 2) * pw];
                for x in 0..w {
                    let s1 = m[x] + m[x + 2] + t[x + 1] + b[x + 1];
                    let s2 = t[x] + t[x + 2] + b[x] + b[x + 2];
                    row[x] = m[x + 1] * w0 + s1 * w1 + s2 * w2;
                }
            }
        });
    }
}

pub(crate) const INV_SIGMA_NUM: f32 = -1.171_572_9;
const MIN_SIGMA: f32 = -3.905_243;

/// Inverse sigma of each 8x8 block (negative), for the edge-preserving
/// filter.
pub(crate) struct Sigma {
    pub(crate) w: usize,
    pub(crate) data: Vec<f32>,
}

impl Sigma {
    pub(crate) fn constant(e: &Epf, w: usize, h: usize) -> Self {
        let v = INV_SIGMA_NUM / e.sigma_for_modular;
        Sigma { w: w.div_ceil(8), data: vec![v; w.div_ceil(8) * h.div_ceil(8)] }
    }
}

const PLUS: [(isize, isize); 5] = [(0, 0), (-1, 0), (0, -1), (1, 0), (0, 1)];
const RING12: [(isize, isize); 12] =
    [(-2, 0), (-1, -1), (-1, 0), (-1, 1), (0, -2), (0, -1), (0, 1), (0, 2), (1, -1), (1, 0), (1, 1), (2, 0)];
const RING4: [(isize, isize); 4] = [(-1, 0), (0, -1), (0, 1), (1, 0)];

/// One pass of the edge-preserving filter: `stage` 0 uses twelve
/// neighbours with plus-shaped distances, 1 four, 2 four with
/// pixel distances.
fn epf_pass(planes: &mut [Plane], e: &Epf, sigma: &Sigma, stage: u32) {
    let (w, h) = (planes[0].w, planes[0].h);
    const B: usize = 3;
    let src: Vec<Plane> = planes[..3].iter().map(|p| padded(p, B)).collect();
    let pw = w + 2 * B;
    let sm = match stage {
        0 => e.pass0_sigma_scale * 1.65,
        1 => 1.65,
        _ => e.pass2_sigma_scale * 1.65,
    };
    let bsm = sm * e.border_sad_mul;
    let ring: &[(isize, isize)] = if stage == 0 { &RING12 } else { &RING4 };
    let scale = e.channel_scale;
    let mut out = vec![0f32; 3 * w * h];
    par_rows(&mut out, 3 * w, |y0, rows| {
        for (i, row) in rows.chunks_exact_mut(3 * w).enumerate() {
            let y = y0 + i;
            let sig_row = &sigma.data[(y / 8) * sigma.w..];
            let border_row = y % 8 == 0 || y % 8 == 7;
            let at = |c: usize, dy: isize, x: usize, dx: isize| -> f32 {
                src[c].data[((y + B) as isize + dy) as usize * pw + ((x + B) as isize + dx) as usize]
            };
            for x in 0..w {
                let s = sig_row[x / 8];
                let centre = [at(0, 0, x, 0), at(1, 0, x, 0), at(2, 0, x, 0)];
                if s < MIN_SIGMA {
                    for c in 0..3 {
                        row[c * w + x] = centre[c];
                    }
                    continue;
                }
                let m = if border_row || x % 8 == 0 || x % 8 == 7 { bsm } else { sm };
                let inv = s * m;
                let mut acc = centre;
                let mut wsum = 1f32;
                for &(dy, dx) in ring {
                    let mut sad = 0f32;
                    for c in 0..3 {
                        let mut d = 0f32;
                        if stage == 2 {
                            d = (at(c, dy, x, dx) - centre[c]).abs();
                        } else {
                            for &(py, px) in &PLUS {
                                d += (at(c, py, x, px) - at(c, dy + py, x, dx + px)).abs();
                            }
                        }
                        sad += d * scale[c];
                    }
                    let wt = (sad * inv + 1.0).max(0.0);
                    wsum += wt;
                    for (c, a) in acc.iter_mut().enumerate() {
                        *a += wt * at(c, dy, x, dx);
                    }
                }
                let r = 1.0 / wsum;
                for c in 0..3 {
                    row[c * w + x] = acc[c] * r;
                }
            }
        }
    });
    for y in 0..h {
        for c in 0..3 {
            planes[c].row_mut(y).copy_from_slice(&out[(y * 3 + c) * w..(y * 3 + c + 1) * w]);
        }
    }
}

pub(crate) fn epf(planes: &mut [Plane], e: &Epf, sigma: &Sigma) {
    if e.iters >= 3 {
        epf_pass(planes, e, sigma, 0);
    }
    if e.iters >= 1 {
        epf_pass(planes, e, sigma, 1);
    }
    if e.iters >= 2 {
        epf_pass(planes, e, sigma, 2);
    }
}

/// Upsamples `p` by `n` (2, 4 or 8) with the 5x5 kernels in `weights`,
/// then crops to `w` x `h`.
pub(crate) fn upsample(p: &Plane, n: usize, weights: &[f32], w: usize, h: usize) -> Plane {
    let half = n / 2;
    let mut kernel = vec![0f32; n * n * 25];
    for ky in 0..half {
        for kx in 0..half {
            let o0 = (ky * n + kx) * 25;
            let o1 = (ky * n + (n - 1 - kx)) * 25;
            let o2 = ((n - 1 - ky) * n + kx) * 25;
            let o3 = ((n - 1 - ky) * n + (n - 1 - kx)) * 25;
            for py in 0..5 {
                for px in 0..5 {
                    let j = 5 * ky + py;
                    let i = 5 * kx + px;
                    let (my, mx) = (i.min(j), i.max(j));
                    let wv = weights[5 * half * my - my * my.saturating_sub(1) / 2 + mx - my];
                    kernel[o0 + py * 5 + px] = wv;
                    kernel[o1 + py * 5 + (4 - px)] = wv;
                    kernel[o2 + (4 - py) * 5 + px] = wv;
                    kernel[o3 + (4 - py) * 5 + (4 - px)] = wv;
                }
            }
        }
    }
    let src = padded(p, 2);
    let sw = src.w;
    let (ow, oh) = (p.w * n, p.h * n);
    let mut out = Plane::new(ow, oh);
    par_rows(&mut out.data, ow * n, |y0, rows| {
        for (i, rows) in rows.chunks_exact_mut(ow * n).enumerate() {
            let y = y0 + i;
            for x in 0..p.w {
                let mut win = [0f32; 25];
                for dy in 0..5 {
                    win[dy * 5..dy * 5 + 5].copy_from_slice(&src.data[(y + dy) * sw + x..(y + dy) * sw + x + 5]);
                }
                let (mut lo, mut hi) = (win[0], win[0]);
                for &v in &win[1..] {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                for oy in 0..n {
                    for ox in 0..n {
                        let k = &kernel[(oy * n + ox) * 25..(oy * n + ox + 1) * 25];
                        let mut acc = 0f32;
                        for t in 0..25 {
                            acc += win[t] * k[t];
                        }
                        rows[oy * ow + x * n + ox] = acc.max(lo).min(hi);
                    }
                }
            }
        }
    });
    if ow == w && oh == h { out } else { out.resized(w, h) }
}
