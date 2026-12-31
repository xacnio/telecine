//! VarDCT encoding: XYB samples, an adaptive quantization field, the choice
//! of transform sizes, quantized coefficients and their tokens.
//!
//! The adaptive quantization map, the transform search costs, the
//! quantization heuristics, the colour correlation and edge filter searches
//! and the Gaborish inverse kernel follow libjxl,
//! Copyright (c) the JPEG XL Project Authors, BSD-3-Clause.

use super::bits::{pack_signed, Writer, U};
use super::color::srgb_to_linear;
use super::dct::{
    self, AFV0, DCT16, DCT16X32, DCT16X8, DCT2, DCT32, DCT32X16, DCT32X64, DCT4, DCT4X8, DCT64, DCT64X32, DCT8, DCT8X16, DCT8X4,
    HORNUSS,
};
use super::enc_entropy::{EncCode, Token};
use super::enc_modular::{self, Layout, Stream};
use super::encode::{self, Geo, Info, Sections};
use super::headers::Opsin;
use super::modular::Channel;
use super::plane::{mirror, par_map, Plane};
use super::quant::Matrices;
use super::vardct::{natural_order, BlockCtx, FREQ_CTX, NZ_CTX};

const AC_QUANT: f32 = 0.765;
const DC_QUANT: f32 = 1.095_924;
const DC_QUANT_POW: f32 = 0.83;
const QUANT_MAX: i32 = 256;
/// Marks a block inside a varblock other than its top-left one.
const COVERED: u8 = 0xff;
/// The 8x8 transforms tried and their cost multipliers.
#[allow(clippy::excessive_precision)]
const SMALL: [(u8, f32); 10] = [
    (DCT8, 0.8),
    (DCT4, 1.08),
    (DCT2, 0.95),
    (DCT4X8, 0.85931637428340035),
    (DCT8X4, 0.85931637428340035),
    (HORNUSS, 1.0427542510634957),
    (AFV0, 0.81779489591359944),
    (AFV0 + 1, 0.81779489591359944),
    (AFV0 + 2, 0.81779489591359944),
    (AFV0 + 3, 0.81779489591359944),
];
/// Contexts of the coefficients of one block context preset.
const HF_CONTEXTS: usize = 495;

pub(crate) struct Encoded {
    pub(crate) sections: Sections,
    pub(crate) gab: bool,
    pub(crate) epf_iters: u32,
    pub(crate) x_qm_scale: u32,
    pub(crate) b_qm_scale: u32,
}

fn initial_quant_dc(d: f32) -> f32 {
    let dd = (0.5 * d).max(d.min(0.3 * (d / 0.3).powf(DC_QUANT_POW)));
    (DC_QUANT / dd).min(50.0)
}

#[inline]
fn ceil_log2(n: usize) -> u32 {
    if n <= 1 { 0 } else { usize::BITS - (n - 1).leading_zeros() }
}

/// Linear sRGB to the cone responses before the cube root: the inverse of
/// the decoder's matrix.
fn opsin_matrix() -> [[f32; 3]; 3] {
    let m = Opsin::default().inverse.map(|r| r.map(|v| v as f64));
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let mut out = [[0f32; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            let (a, b) = ((j + 1) % 3, (j + 2) % 3);
            let (c, d) = ((i + 1) % 3, (i + 2) % 3);
            *v = ((m[a][c] * m[b][d] - m[a][d] * m[b][c]) / det) as f32;
        }
    }
    out
}

/// XYB planes of BGRA pixels, padded to `pw` x `ph` by repeating edges.
fn to_xyb(px: &[u8], w: usize, h: usize, pw: usize, ph: usize) -> [Plane; 3] {
    let m = opsin_matrix();
    let bias = -Opsin::default().bias[0];
    let cb = bias.cbrt();
    let lut: Vec<f32> = (0..256).map(|v| srgb_to_linear(v as f32 / 255.0)).collect();
    let rows = par_map(ph, |y| {
        let sy = y.min(h - 1);
        let mut out = [vec![0f32; pw], vec![0f32; pw], vec![0f32; pw]];
        for x in 0..pw {
            let p = &px[(sy * w + x.min(w - 1)) * 4..][..4];
            let rgb = [lut[p[2] as usize], lut[p[1] as usize], lut[p[0] as usize]];
            let l: [f32; 3] = std::array::from_fn(|i| {
                let mixed = m[i][0] * rgb[0] + m[i][1] * rgb[1] + m[i][2] * rgb[2] + bias;
                mixed.max(0.0).cbrt() - cb
            });
            out[0][x] = 0.5 * (l[0] - l[1]);
            out[1][x] = 0.5 * (l[0] + l[1]);
            out[2][x] = l[2];
        }
        out
    });
    let mut planes: [Plane; 3] = std::array::from_fn(|_| Plane::new(pw, ph));
    for (y, r) in rows.into_iter().enumerate() {
        for c in 0..3 {
            planes[c].row_mut(y).copy_from_slice(&r[c]);
        }
    }
    planes
}

/// Convolution with a symmetric 5x5 kernel: weights of the centre, the
/// axis neighbours at distance 1 and 2, the diagonals at distance 1 and 2
/// and the (2, 1) knight moves. Edges are mirrored.
fn symmetric5(p: &Plane, k: [f32; 6]) -> Plane {
    let (w, h) = (p.w, p.h);
    let xs: Vec<usize> = (-2..w as isize + 2).map(|x| mirror(x, w)).collect();
    let rows = par_map(h, |y| {
        let pad = |dy: isize| -> Vec<f32> {
            let r = p.row(mirror(y as isize + dy, h));
            xs.iter().map(|&x| r[x]).collect()
        };
        let r: [Vec<f32>; 5] = [pad(-2), pad(-1), pad(0), pad(1), pad(2)];
        (0..w)
            .map(|x| {
                let x = x + 2;
                let c = r[2][x];
                let d1 = r[2][x - 1] + r[2][x + 1] + r[1][x] + r[3][x];
                let d2 = r[2][x - 2] + r[2][x + 2] + r[0][x] + r[4][x];
                let g1 = r[1][x - 1] + r[1][x + 1] + r[3][x - 1] + r[3][x + 1];
                let g2 = r[0][x - 2] + r[0][x + 2] + r[4][x - 2] + r[4][x + 2];
                let kn = r[0][x - 1] + r[0][x + 1] + r[4][x - 1] + r[4][x + 1] + r[1][x - 2] + r[1][x + 2] + r[3][x - 2] + r[3][x + 2];
                c * k[0] + d1 * k[1] + d2 * k[2] + g1 * k[3] + g2 * k[4] + kn * k[5]
            })
            .collect::<Vec<f32>>()
    });
    Plane { w, h, data: rows.concat() }
}

/// Normalized kernel weights from five free ones in this order: axis 1,
/// diagonal 1, axis 2, knight, diagonal 2.
fn kernel(k: [f32; 5]) -> [f32; 6] {
    let n = 1.0 / (1.0 + 4.0 * (k[0] + k[1] + k[2] + k[4] + 2.0 * k[3]));
    [n, n * k[0], n * k[2], n * k[1], n * k[4], n * k[3]]
}

/// Sharpens the planes so the decoder's Gaborish smoothing restores them.
fn gaborish_inverse(planes: &mut [Plane; 3]) {
    #[allow(clippy::excessive_precision)]
    let k = kernel([-0.09495815671340026, -0.041031725066768575, 0.013710004822696948, 0.006510206083837737, -0.0014789063378272242]);
    for p in planes.iter_mut() {
        *p = symmetric5(p, k);
    }
}

// ---- Adaptive quantization ----

/// How the derivative of the cube root relates to that of a log-like
/// perceptual gamma at `v`, or the inverse.
fn gamma_ratio(v: f32, invert: bool) -> f32 {
    const SG_MUL: f32 = 226.772_16;
    const SG_MUL2: f32 = 1.0 / 73.377_13;
    const INV_LOG2E: f32 = std::f32::consts::LN_2;
    const SG_RET_MUL: f32 = SG_MUL2 * 18.658_093 * INV_LOG2E;
    const SG_V_OFFSET: f32 = 7.782_599;
    const EPS: f32 = 1e-2;
    let num_mul = SG_RET_MUL * 3.0 * SG_MUL;
    let den_mul = INV_LOG2E * SG_MUL;
    let v = v.max(0.0);
    if v > 1e5 {
        return if invert { num_mul / den_mul / v } else { den_mul / num_mul * v };
    }
    let v2 = v * v;
    let num = num_mul * v2 + EPS;
    let den = den_mul * v * v2 + SG_V_OFFSET * INV_LOG2E + EPS;
    if invert { num / den } else { den / num }
}

#[allow(clippy::excessive_precision)]
fn compute_mask(v: f32) -> f32 {
    const BASE: f32 = -0.7647;
    const MUL4: f32 = 9.4708735624378946;
    const MUL2: f32 = 17.35036561631863;
    const OFFSET2: f32 = 302.59587815579727;
    const MUL3: f32 = 6.7943250517376494;
    const OFFSET3: f32 = 3.7179635626140772;
    const OFFSET4: f32 = 0.25 * OFFSET3;
    const MUL0: f32 = 0.80061762862741759;
    let v1 = (v * MUL0).max(1e-3);
    let v2 = 1.0 / (v1 + OFFSET2);
    let v3 = 1.0 / (v1 * v1 + OFFSET3);
    let v4 = 1.0 / (v1 * v1 + OFFSET4);
    BASE + MUL4 * v4 + MUL2 * v2 + MUL3 * v3
}

#[allow(clippy::excessive_precision)]
fn masking_sqrt(v: f32) -> f32 {
    const LOG_OFFSET: f32 = 27.505837037000106;
    const MUL: f32 = 211.66567973503678;
    0.25 * (v * (MUL * 1e8f32).sqrt() + LOG_OFFSET).sqrt()
}

/// The initial quantization field (per block) and the per-pixel masking
/// used by the transform search, from the XYB image before Gaborish.
#[allow(clippy::excessive_precision)]
fn adaptive_quant(xyb: &[Plane; 3], d: f32, scale: f32) -> (Plane, Plane) {
    let (pw, ph) = (xyb[0].w, xyb[0].h);
    let yp = &xyb[1];
    // The difference of each sample to the mean of its four neighbours,
    // scaled to the perceptual gamma.
    let diff = |x: usize, y: usize| -> f32 {
        let x1 = x.saturating_sub(1);
        let x2 = (x + 1).min(pw - 1);
        let y1 = y.saturating_sub(1);
        let y2 = (y + 1).min(ph - 1);
        let v = yp.data[y * pw + x];
        let base = 0.25 * (yp.data[y2 * pw + x] + yp.data[y1 * pw + x] + yp.data[y * pw + x1] + yp.data[y * pw + x2]);
        gamma_ratio(v + 0.019, false) * (v - base)
    };
    let rows = par_map(ph, |y| (0..pw).map(|x| diff(x, y)).collect::<Vec<f32>>());
    let mut raw1 = Plane::new(pw, ph);
    let (cw, chh) = (pw / 4, ph / 4);
    let mut cells = Plane::new(cw, chh);
    for (y, r) in rows.iter().enumerate() {
        let o = raw1.row_mut(y);
        for (x, &g) in r.iter().enumerate() {
            let val = 1.0 / (g.abs().ln_1p() + 0.01);
            o[x] = if val > 0.0 { val } else { f32::MIN_POSITIVE };
        }
        let c = cells.row_mut(y / 4);
        for (x, &g) in r.iter().enumerate() {
            c[x / 4] += masking_sqrt((g * g).min(0.2)) * 0.25;
        }
    }
    drop(rows);
    let mask1x1 = symmetric5(&raw1, kernel([0.364911248, 0.05, 0.1688888021, 0.221069183, 0.306563504]));
    drop(raw1);

    // Fuzzy erosion: a weighted sum of the four smallest values around each
    // cell, summed over the 2x2 cells of a block.
    let mul = if d < 2.0 { (2.0 - d) * 0.5 } else { 0.0 };
    let base = [0.125f32, 0.1, 0.09, 0.06];
    let add = [0.0f32, -0.1, -0.09, -0.06];
    let mut km: [f32; 4] = std::array::from_fn(|i| base[i] + mul * add[i]);
    let norm: f32 = km.iter().sum();
    for v in km.iter_mut() {
        *v *= 0.299_597_06 / norm;
    }
    let (bw, bh) = (pw / 8, ph / 8);
    let mut aq = Plane::new(bw, bh);
    for fy in 0..chh {
        let rt = cells.row(fy.saturating_sub(1));
        let r = cells.row(fy);
        let rb = cells.row((fy + 1).min(chh - 1));
        for fx in 0..cw {
            let xm = fx.saturating_sub(1);
            let xp = (fx + 1).min(cw - 1);
            let mut v = [rt[xm], rt[fx], rt[xp], r[xm], r[fx], r[xp], rb[xm], rb[fx], rb[xp]];
            v.sort_unstable_by(f32::total_cmp);
            aq.data[(fy / 2) * bw + fx / 2] += km[0] * v[0] + km[1] * v[1] + km[2] * v[2] + km[3] * v[3];
        }
    }

    // Per block modulations.
    let dampen = if d >= 2.0 { (1.0 - (d - 2.0) / 12.0).max(0.0) } else { 1.0 };
    let fmul = scale * dampen;
    let fadd = (1.0 - dampen) * 0.48 * scale;
    let (xp, bp) = (&xyb[0], &xyb[2]);
    let qf = par_map(bh, |by| {
        (0..bw)
            .map(|bx| {
                let mut out = compute_mask(aq.data[by * bw + bx]);
                let (x0, y0) = (bx * 8, by * 8);
                let mut ratio = 0.0;
                let mut hf = 0.0;
                let mut blue = 0.0;
                for dy in 0..8 {
                    let i = (y0 + dy) * pw + x0;
                    let (rx, ry, rb) = (&xp.data[i..i + 8], &yp.data[i..i + 8], &bp.data[i..i + 8]);
                    for dx in 0..8 {
                        let iny = ry[dx] + 0.16;
                        ratio += gamma_ratio(iny - rx[dx], true) + gamma_ratio(iny + rx[dx], true);
                        if dx < 7 {
                            hf += (ry[dx] - ry[dx + 1]).abs().min(0.0206);
                        }
                        if dy < 7 {
                            hf += (ry[dx] - yp.data[i + pw + dx]).abs().min(0.0206);
                        }
                        let eff = ry[dx] + 0.003_199_477 + rx[dx].abs();
                        if rb[dx] > eff {
                            blue += (rb[dx] - eff).min(0.010_474_085);
                        }
                    }
                }
                out += 0.100_561_33 * (ratio * 0.5 / 64.0).log2();
                const LIMIT: f32 = 0.010_474_085;
                if blue >= 32.0 * LIMIT {
                    blue = 64.0 * LIMIT - blue;
                }
                blue = blue.min(15.463_398 * LIMIT) * 0.905_908;
                let v = (out + hf * -0.38 + 0.42).min(out + blue);
                v.exp() * fmul + fadd
            })
            .collect::<Vec<f32>>()
    });
    (Plane { w: bw, h: bh, data: qf.concat() }, mask1x1)
}

// ---- Transforms ----

/// The coefficients of the varblock `kind` at block (`bx`, `by`) for each
/// channel, by rows of the block.
fn coefficients(xyb: &[Plane; 3], kind: u8, bx: usize, by: usize, out: &mut [Vec<f32>; 3]) {
    let (dw, dh) = dct::size(kind);
    let (w, h) = (dw * 8, dh * 8);
    for c in 0..3 {
        let p = &xyb[c];
        let b = &mut out[c];
        b.clear();
        for y in 0..h {
            b.extend_from_slice(&p.row(by * 8 + y)[bx * 8..bx * 8 + w]);
        }
        dct::forward(kind, b);
    }
}

/// Shared state of the transform search and the quantization.
struct Enc<'a> {
    xyb: &'a [Plane; 3],
    mask: &'a Plane,
    /// The quantization field per block, adjusted per varblock later.
    quant: &'a [f32],
    bw: usize,
    bh: usize,
    d: f32,
    m: &'a Matrices,
    info_loss_mul: f32,
    zeros_mul: f32,
    cost_delta: f32,
    /// Y to X and Y to B factors of each 64x64 tile.
    tiles_w: usize,
    ytox: &'a [i32],
    ytob: &'a [i32],
}

impl Enc<'_> {
    fn cmap(&self, bx: usize, by: usize) -> [f32; 3] {
        let t = (by / 8) * self.tiles_w + bx / 8;
        [self.ytox[t] as f32 / 84.0, 0.0, 1.0 + self.ytob[t] as f32 / 84.0]
    }

    /// Estimated cost of coding the area as one varblock `kind`: bits and
    /// a measure of the visible loss.
    fn estimate(&self, kind: u8, bx: usize, by: usize, entropy_mul: f32, co: &mut [Vec<f32>; 3], err: &mut Vec<f32>) -> f32 {
        coefficients(self.xyb, kind, bx, by, co);
        let (dw, dh) = dct::size(kind);
        let (w, h) = (dw * 8, dh * 8);
        let n = w * h;
        let nb = dw * dh;
        let q = |x: usize, y: usize| self.quant[y * self.bw + x];
        let quant = match nb {
            1 => q(bx, by),
            2 if dh == 2 => q(bx, by).max(q(bx, by + 1)),
            2 => q(bx, by).max(q(bx + 1, by)),
            _ => {
                let mut s = 0.0f64;
                for iy in 0..dh {
                    for ix in 0..dw {
                        s += (q(bx + ix, by + iy) as f64).powi(16);
                    }
                }
                (s / nb as f64).powf(1.0 / 16.0) as f32
            }
        };
        let cmap = self.cmap(bx, by);
        let transposed = dct::transposed(kind);
        let param = dct::param(kind);
        let pw = self.mask.w;
        let mut entropy = 0.0f32;
        let mut loss = 0.0f64;
        for c in 0..3 {
            let m = self.m.get(param, c, transposed);
            err.clear();
            let mut ent = 0.0f32;
            let mut nz = 0usize;
            for i in 0..n {
                // The lowest frequencies come from the LF image.
                if i % w < dw && i / w < dh {
                    err.push(0.0);
                    continue;
                }
                let val = (co[c][i] - cmap[c] * co[1][i]) / m[i] * quant;
                let r = val.round();
                err.push(m[i] * (val - r));
                ent += r.abs().sqrt();
                nz += (r != 0.0) as usize;
            }
            dct::inverse(kind, err);
            let off = [12.0f32, 0.0, 4.0][c];
            let mut lc = 0.0f64;
            for y in 0..h {
                let mrow = &self.mask.data[(by * 8 + y) * pw + bx * 8..][..w];
                for (e, &mk) in err[y * w..(y + 1) * w].iter().zip(mrow) {
                    let t = ((mk + off) * e) as f64;
                    let t = t * t;
                    let t = t * t;
                    lc += t * t;
                }
            }
            loss += lc * [8.2f64, 1.0, 1.03][c].powi(8);
            entropy += self.cost_delta * ent;
            let nbits = ceil_log2(nz + 1) + 1;
            entropy += self.zeros_mul * (ceil_log2(nbits as usize + 17) + nbits) as f32;
            if c == 0 && nb >= 2 {
                let wgt = 1.0 + (nb as f32 / 8.0).min(3.0);
                entropy *= wgt;
                loss *= wgt as f64;
            }
        }
        let loss_scalar = (loss / n as f64).powf(1.0 / 8.0) as f32 * n as f32 / quant;
        entropy * entropy_mul + self.info_loss_mul * loss_scalar
    }

    /// Chooses the varblocks of the 64x64 tile (`tx`, `ty`). Returns the
    /// kind of each block of the tile, `COVERED` inside larger ones.
    fn choose_tile(&self, tx: usize, ty: usize) -> [u8; 64] {
        let (x0, y0) = (tx * 8, ty * 8);
        let xs = (self.bw - x0).min(8);
        let ys = (self.bh - y0).min(8);
        let mut kinds = [DCT8; 64];
        let mut ent = [0f32; 64];
        let mut co: [Vec<f32>; 3] = Default::default();
        let mut err = Vec::new();
        let mul8 = 1.0 - 0.4 / (self.d + 1.4);
        // Cost multipliers of the 8x8 transforms, relative to the DCT.
        let small: Vec<(u8, f32)> = SMALL
            .iter()
            .map(|&(k, m)| {
                let mut m = m / 0.8;
                if matches!(k, DCT2 | HORNUSS) && self.d < 5.0 {
                    m -= 0.4 * ((5.0 - self.d) / 5.0).powi(2);
                }
                if !matches!(k, DCT8 | DCT2 | HORNUSS) && self.d > 4.0 {
                    let f = if self.d < 12.0 { 8.0 / (self.d - 4.0) } else { 1.0 };
                    m += 0.5 * f;
                }
                (k, m)
            })
            .collect();
        for iy in 0..ys {
            for ix in 0..xs {
                let mut best = (f32::MAX, DCT8);
                for &(k, m) in &small {
                    let e = self.estimate(k, x0 + ix, y0 + iy, m, &mut co, &mut err);
                    if e < best.0 {
                        best = (e, k);
                    }
                }
                ent[iy * 8 + ix] = best.0 * mul8;
                kinds[iy * 8 + ix] = best.1;
            }
        }
        let set = |kinds: &mut [u8; 64], ent: &mut [f32; 64], kind: u8, cx: usize, cy: usize, e: f32| {
            let (dw, dh) = dct::size(kind);
            for y in cy..cy + dh {
                for x in cx..cx + dw {
                    kinds[y * 8 + x] = COVERED;
                    ent[y * 8 + x] = 0.0;
                }
            }
            kinds[cy * 8 + cx] = kind;
            ent[cy * 8 + cx] = e;
        };
        let levels: [(usize, [u8; 3], f32, f32); 3] = [
            (2, [DCT16X8, DCT8X16, DCT16], 1.21, 1.34),
            (4, [DCT32X16, DCT16X32, DCT32], 1.49, 1.48),
            (8, [DCT64X32, DCT32X64, DCT64], 2.25, 2.25),
        ];
        for (blocks, [jxk, kxj, jxj], mul_split, mul_square) in levels {
            let half = blocks / 2;
            for cy in (0..ys).step_by(blocks) {
                for cx in (0..xs).step_by(blocks) {
                    if cy + blocks > ys || cx + blocks > xs {
                        continue;
                    }
                    let mut quad = [[0f32; 2]; 2];
                    for dy in 0..blocks {
                        for dx in 0..blocks {
                            quad[dy / half][dx / half] += ent[(cy + dy) * 8 + cx + dx];
                        }
                    }
                    let (bx, by) = (x0 + cx, y0 + cy);
                    let mut est = |k: u8, ox: usize, oy: usize, mul: f32| self.estimate(k, bx + ox, by + oy, mul, &mut co, &mut err);
                    let left = est(jxk, 0, 0, mul_split);
                    let right = est(jxk, half, 0, mul_split);
                    let top = est(kxj, 0, 0, mul_split);
                    let bottom = est(kxj, 0, half, mul_split);
                    let square = est(jxj, 0, 0, mul_square);
                    let cost_v = left.min(quad[0][0] + quad[1][0]) + right.min(quad[0][1] + quad[1][1]);
                    let cost_h = top.min(quad[0][0] + quad[0][1]) + bottom.min(quad[1][0] + quad[1][1]);
                    if square < cost_v && square < cost_h {
                        set(&mut kinds, &mut ent, jxj, cx, cy, square);
                    } else if cost_v < cost_h {
                        if left < quad[0][0] + quad[1][0] {
                            set(&mut kinds, &mut ent, jxk, cx, cy, left);
                        }
                        if right < quad[0][1] + quad[1][1] {
                            set(&mut kinds, &mut ent, jxk, cx + half, cy, right);
                        }
                    } else {
                        if top < quad[0][0] + quad[0][1] {
                            set(&mut kinds, &mut ent, kxj, cx, cy, top);
                        }
                        if bottom < quad[1][0] + quad[1][1] {
                            set(&mut kinds, &mut ent, kxj, cx, cy + half, bottom);
                        }
                    }
                }
            }
        }
        kinds
    }
}

// ---- Quantization ----

/// Quantization settings of a frame.
struct Quant<'a> {
    m: &'a Matrices,
    /// Global scale over 65536.
    scale: f32,
    qm_mul: [f32; 3],
    bias: [f32; 3],
    bias_num: f32,
}

impl Quant<'_> {
    /// Adjusts the quantizer of a varblock for one channel and updates the
    /// dead zone thresholds.
    fn adjust(&self, c: usize, kind: u8, co: &[f32], thr: &mut [f32; 4], quant: &mut i32) {
        if dct::is_small(kind) {
            return;
        }
        let (dw, dh) = dct::size(kind);
        let (w, h) = (dw * 8, dh * 8);
        let m = self.m.get(dct::param(kind), c, dct::transposed(kind));
        let qac = self.scale * *quant as f32 * self.qm_mul[c];
        let nb = dw * dh;
        if nb > 1 {
            for t in thr.iter_mut() {
                *t = (*t - (0.003 * nb as f32).clamp(0.0, 0.08)).max(0.54);
            }
        }
        let mut sum_hf_corner = 0.0f32;
        let mut sum_err = 0.0f32;
        let mut sum_vals = 0.0f32;
        let mut nonzeros = [0f32; 4];
        let mut max_err = [0f32; 4];
        for y in 0..h {
            for x in 0..w {
                if x < dw && y < dh {
                    continue;
                }
                let i = y * w + x;
                let hfix = (y >= h / 2) as usize * 2 + (x >= w / 2) as usize;
                let val = co[i] / m[i] * qac;
                let v = if val.abs() < thr[hfix] { 0.0 } else { val.round() };
                let e = (val - v).abs();
                sum_err += e;
                sum_vals += v.abs();
                if c == 1 && v == 0.0 && max_err[hfix] < e {
                    max_err[hfix] = e;
                }
                if v != 0.0 {
                    nonzeros[hfix] += v.abs();
                    let corner = y >= 7 * dh && x >= 7 * dw;
                    let border = y == h - 1 || x == w - 1;
                    let larger = x >= 4 * dw && y >= 4 * dh;
                    if corner || (border && larger) {
                        sum_hf_corner += val.abs();
                    }
                }
            }
        }
        if c == 1 && sum_vals * 8.0 < nb as f32 {
            const LIMIT: f32 = 0.46;
            const MUL: f32 = 0.9999;
            let orig = *quant;
            let mut new = orig;
            if (1..4).any(|i| nonzeros[i] == 0.0 && max_err[i] > LIMIT) {
                new = orig + 1;
            }
            *quant = new;
            let ratio = new as f32 / orig as f32;
            if nonzeros[3] == 0.0 && max_err[3] > LIMIT {
                thr[3] = MUL * max_err[3] * ratio;
            } else if (nonzeros[1] == 0.0 && max_err[1] > LIMIT) || (nonzeros[2] == 0.0 && max_err[2] > LIMIT) {
                thr[1] = MUL * max_err[1].max(max_err[2]) * ratio;
                thr[2] = thr[1];
            } else if nonzeros[0] == 0.0 && max_err[0] > LIMIT {
                thr[0] = MUL * max_err[0] * ratio;
            }
        }
        let all: f32 = nonzeros.iter().sum::<f32>() + 1.0;
        let mul = [70.0f32, 30.0, 60.0][c];
        if mul * sum_hf_corner >= all {
            *quant = (*quant as f32 + mul * sum_hf_corner / all) as i32;
            *quant = (*quant).min(QUANT_MAX - 1);
        }
        if kind == DCT8 && nonzeros.iter().sum::<f32>() < 11.0 {
            *quant = (*quant + 1).min(QUANT_MAX - 1);
        }
        if kind >= DCT16 && !dct::is_small(kind) {
            #[allow(clippy::excessive_precision)]
            const MUL1: [[f32; 3]; 4] = [
                [0.22080615753848404, 0.45797479824262011, 0.29859235095977965],
                [0.70109486510286834, 0.16185281305512639, 0.14387691730035473],
                [0.114985964456218638, 0.44656840441027695, 0.10587658215149048],
                [0.46849665264409396, 0.41239077937781954, 0.088667407767185444],
            ];
            #[allow(clippy::excessive_precision)]
            const MUL2: [[f32; 3]; 4] = [
                [0.27450281941822197, 1.1255766549984996, 0.98950459134128388],
                [0.4652168675598285, 0.40945807983455818, 0.36581899811751367],
                [0.28034972424715715, 0.9182653201929738, 1.5581531543057416],
                [0.26873118114033728, 0.68863712390392484, 1.2082185408666786],
            ];
            const NORM: f32 = 2.294_270_8;
            let (se, sv) = (sum_err * NORM, sum_vals * NORM);
            let ix = match kind {
                DCT32X16 | DCT16X32 => 1,
                DCT16 => 0,
                DCT32 => 2,
                _ => 3,
            };
            let lim = MUL1[ix][c] * (nb * 64) as f32 + MUL2[ix][c] * sv;
            if se > lim {
                let step = ((se / lim) as i32).clamp(0, 2);
                *quant = (*quant + step).min(QUANT_MAX - 1);
            }
        }
        let min_nz = nonzeros.iter().copied().fold(f32::MAX, f32::min);
        let div = nb as i32;
        let activity = if min_nz < 15.0 * div as f32 { (min_nz as i32 + div / 2) / div } else { 15 };
        if c == 1 {
            for t in thr[1..].iter_mut() {
                *t += 0.01 * activity as f32;
            }
        }
        let limit = 4.max(*quant / 2);
        *quant = (*quant - activity).max(limit);
    }

    /// Quantizes one channel of a varblock with dead zone thresholds.
    fn quantize(&self, c: usize, kind: u8, co: &[f32], thr: &[f32; 4], quant: i32, out: &mut [i32]) {
        let (dw, dh) = dct::size(kind);
        let (w, h) = (dw * 8, dh * 8);
        let m = self.m.get(dct::param(kind), c, dct::transposed(kind));
        let qac = self.scale * quant as f32 * self.qm_mul[c];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let hfix = (y >= h / 2) as usize * 2 + (x >= w / 2) as usize;
                let val = co[i] / m[i] * qac;
                out[i] = if val.abs() >= thr[hfix] { val.round() as i32 } else { 0 };
            }
        }
    }

    /// The decoder's value of quantized coefficients.
    fn dequantize(&self, c: usize, kind: u8, q: &[i32], quant: i32, out: &mut [f32]) {
        let m = self.m.get(dct::param(kind), c, dct::transposed(kind));
        let step = 1.0 / (self.scale * quant as f32 * self.qm_mul[c]);
        for i in 0..q.len() {
            let v = q[i];
            let f = v as f32;
            let a = if v == 0 {
                0.0
            } else if v.abs() <= 1 {
                f * self.bias[c]
            } else {
                f - self.bias_num / f
            };
            out[i] = a * m[i] * step;
        }
    }
}

/// The CfL factor (in steps of 1/84) that best predicts `s` from `m`
/// plus `base` times `m`, by Newton steps on a smoothed absolute error.
fn best_multiplier(m: &[f32], s: &[f32], base: f32) -> i32 {
    if m.is_empty() {
        return 0;
    }
    const DIST_MUL: f32 = 1e-9;
    const EPS: f32 = 100.0;
    let num = m.len() as f32;
    // Derivatives of the cost at x, x + EPS and x - EPS.
    let derivs = |x: f32| -> [f32; 3] {
        let xs = [x, x + EPS, x - EPS];
        let mut out = xs.map(|x| 2.0 * DIST_MUL * num * x);
        for (&mv, &sv) in m.iter().zip(s) {
            let a = mv / 84.0;
            let b = base * mv - sv;
            for (o, &x) in out.iter_mut().zip(&xs) {
                let v = a * x + b;
                if v.abs() < 100.0 {
                    let d = 2.0 / 3.0 * a * (v.abs() + 1.0);
                    *o += if v < 0.0 { -d } else { d };
                }
            }
        }
        out
    };
    let mut x = 0f32;
    for _ in 0..20 {
        let [d, dp, dm] = derivs(x);
        let ddf = (dp - dm) / (2.0 * EPS);
        let step = d / (ddf + 0.85);
        x -= step.clamp(-20.0, 20.0);
        if step.abs() < 3e-3 {
            break;
        }
    }
    let x = if x >= 2.6 {
        x - 2.6
    } else if x <= -2.6 {
        x + 2.6
    } else {
        0.0
    };
    x.round().clamp(-128.0, 127.0) as i32
}

/// The CfL factor (in steps of 1/84) with the lowest estimated cost of the
/// quantized residuals `s` - (`base` + x / 84) `m`, in quantization steps:
/// rough bits plus weighted squared error, by a coarse to fine search.
fn search_multiplier(m: &[f32], s: &[f32], base: f32) -> i32 {
    const LAMBDA: f32 = 40.0;
    let cost = |x: i32| -> f32 {
        let k = base + x as f32 / 84.0;
        m.iter()
            .zip(s)
            .map(|(&mv, &sv)| {
                let r = (sv - k * mv).abs();
                if r < 0.6 { LAMBDA * r * r } else { 3.0 + 2.0 * r.round().log2() + LAMBDA * (r - r.round()).powi(2) }
            })
            .sum()
    };
    let mut best = (cost(0), 0);
    for x in (-64..=64).step_by(8) {
        let c = cost(x);
        if c < best.0 {
            best = (c, x);
        }
    }
    let center = best.1;
    for x in (center - 7).max(-128)..=(center + 7).min(127) {
        let c = cost(x);
        if c < best.0 {
            best = (c, x);
        }
    }
    best.1
}

/// Y to X and Y to B factors of each 64x64 tile, from the AC coefficients
/// over their quantization steps. Without a choice of varblocks and
/// quantizers, every block counts as a DCT8 with unit steps.
fn colour_correlation(xyb: &[Plane; 3], bw: usize, bh: usize, m: &Matrices, chosen: Option<Chosen>) -> (usize, Vec<i32>, Vec<i32>) {
    let tw = bw.div_ceil(8);
    let th = bh.div_ceil(8);
    let res = par_map(tw * th, |t| {
        let (tx, ty) = (t % tw, t / tw);
        let mut v: [Vec<f32>; 4] = Default::default();
        let mut co: [Vec<f32>; 3] = Default::default();
        for by in ty * 8..(ty * 8 + 8).min(bh) {
            for bx in tx * 8..(tx * 8 + 8).min(bw) {
                let (kind, qx, qb) = match chosen {
                    Some((kinds, quant, scale, qm)) => {
                        let q = scale * quant[by * bw + bx] as f32;
                        (kinds[by * bw + bx], q * qm[0], q * qm[2])
                    }
                    None => (DCT8, 1.0, 1.0),
                };
                if kind == COVERED {
                    continue;
                }
                coefficients(xyb, kind, bx, by, &mut co);
                let (dw, dh) = dct::size(kind);
                let w = dw * 8;
                let mx = m.get(dct::param(kind), 0, dct::transposed(kind));
                let mb = m.get(dct::param(kind), 2, dct::transposed(kind));
                for i in 0..co[1].len() {
                    if i % w < dw && i / w < dh {
                        continue;
                    }
                    let (qx, qb) = (qx / mx[i], qb / mb[i]);
                    v[0].push(co[1][i] * qx);
                    v[1].push(co[0][i] * qx);
                    v[2].push(co[1][i] * qb);
                    v[3].push(co[2][i] * qb);
                }
            }
        }
        if chosen.is_some() {
            (search_multiplier(&v[0], &v[1], 0.0), search_multiplier(&v[2], &v[3], 1.0))
        } else {
            (best_multiplier(&v[0], &v[1], 0.0), best_multiplier(&v[2], &v[3], 1.0))
        }
    });
    (tw, res.iter().map(|r| r.0).collect(), res.iter().map(|r| r.1).collect())
}

/// Coefficient positions in coding order, per channel.
type Orders = [Vec<(u16, u16)>; 3];

/// Varblock kinds, quantizers, the global scale and the X and B
/// quantization multipliers.
type Chosen<'a> = (&'a [u8], &'a [i32], f32, [f32; 3]);

/// The quantized varblocks of one group.
struct GroupOut {
    /// Top-left block index and kind of each varblock, in coding order.
    blocks: Vec<(usize, u8)>,
    /// Quantized coefficients of each varblock: X, Y and B by rows.
    coeffs: Vec<i32>,
    /// Final quantizer of each varblock by its top-left block.
    quant: Vec<(usize, i32)>,
    /// LF values (X, Y, B) of each block.
    lf: Vec<(usize, [f32; 3])>,
    /// Per coefficient order and channel: how often each position in the
    /// natural order is zero.
    zeros: Vec<[Vec<u32>; 3]>,
}

/// Coefficient orders that may be sent instead of the natural ones.
const CUSTOM_ORDERS: usize = 7;

/// Quantizes the varblocks of group `g`.
fn quantize_group(e: &Enc, qz: &Quant, geo: &Geo, kinds: &[u8], quant0: &[i32], g: usize) -> GroupOut {
    let (gx, gy) = (g % geo.groups_x, g / geo.groups_x);
    let (gx0, gy0) = (gx * 32, gy * 32);
    let gw = (e.bw - gx0).min(32);
    let gh = (e.bh - gy0).min(32);
    let mut out = GroupOut {
        blocks: Vec::new(),
        coeffs: Vec::new(),
        quant: Vec::new(),
        lf: Vec::new(),
        zeros: (0..CUSTOM_ORDERS).map(|_| Default::default()).collect(),
    };
    let mut lfb = vec![0f32; 64];
    let mut co: [Vec<f32>; 3] = Default::default();
    let mut q: [Vec<i32>; 3] = Default::default();
    let mut ydeq = Vec::new();
    for by in 0..gh {
        for bx in 0..gw {
            let (x, y) = (gx0 + bx, gy0 + by);
            let bi = y * e.bw + x;
            let kind = kinds[bi];
            if kind == COVERED {
                continue;
            }
            coefficients(e.xyb, kind, x, y, &mut co);
            let n = co[0].len();
            let (dw, dh) = dct::size(kind);
            let mut lfv = vec![[0f32; 3]; dw * dh];
            for c in 0..3 {
                dct::lf_from_llf(kind, &co[c], &mut lfb[..dw * dh]);
                for (i, v) in lfb[..dw * dh].iter().enumerate() {
                    lfv[i][c] = *v;
                }
            }
            for (i, v) in lfv.into_iter().enumerate() {
                out.lf.push(((y + i / dw) * e.bw + x + i % dw, v));
            }
            // Quantizer and dead zones.
            let orig = quant0[bi];
            let mut quant = 0;
            let mut thr_y = [0.58f32, 0.64, 0.64, 0.64];
            for c in [1, 0, 2] {
                let mut thr = [0.58f32, 0.64, 0.64, 0.64];
                let mut qv = orig;
                qz.adjust(c, kind, &co[c], &mut thr, &mut qv);
                if c == 1 {
                    thr_y = thr;
                }
                quant = quant.max(qv);
            }
            let quant = quant.clamp(1, QUANT_MAX);
            out.quant.push((bi, quant));
            for v in q.iter_mut() {
                v.clear();
                v.resize(n, 0);
            }
            qz.quantize(1, kind, &co[1], &thr_y, quant, &mut q[1]);
            ydeq.clear();
            ydeq.resize(n, 0.0);
            qz.dequantize(1, kind, &q[1], quant, &mut ydeq);
            let cmap = e.cmap(x, y);
            for c in [0, 2] {
                let mut thr = [0.58f32, 0.62, 0.62, 0.62];
                if dw * dh >= 4 {
                    for t in thr.iter_mut() {
                        *t = (*t - 0.00744 * (dw * dh) as f32).max(0.5);
                    }
                }
                for i in 0..n {
                    co[c][i] -= cmap[c] * ydeq[i];
                }
                qz.quantize(c, kind, &co[c], &thr, quant, &mut q[c]);
            }
            let order_id = dct::order(kind);
            if order_id < CUSTOM_ORDERS {
                let nat = natural_order(order_id);
                let transposed = dct::transposed(kind);
                let w = dw * 8;
                for c in 0..3 {
                    let z = &mut out.zeros[order_id][c];
                    z.resize(n, 0);
                    for (k, &(ox, oy)) in nat.iter().enumerate() {
                        let (px, py) = if transposed { (oy as usize, ox as usize) } else { (ox as usize, oy as usize) };
                        z[k] += (q[c][py * w + px] == 0) as u32;
                    }
                }
            }
            out.blocks.push((bi, kind));
            for v in &q {
                out.coeffs.extend_from_slice(v);
            }
        }
    }
    out
}

/// The tokens of a quantized group, as the decoder reads them.
fn tokenize_group(e: &Enc, geo: &Geo, go: &GroupOut, orders: &[Orders], g: usize) -> Vec<Token> {
    let (gx, gy) = (g % geo.groups_x, g / geo.groups_x);
    let (gx0, gy0) = (gx * 32, gy * 32);
    let gw = (e.bw - gx0).min(32);
    let gh = (e.bh - gy0).min(32);
    let block_ctx = BlockCtx::default_map();
    let nbc = block_ctx.clusters;
    let mut nz_grid: [Vec<u32>; 3] = std::array::from_fn(|_| vec![0u32; gw * gh]);
    let mut tokens = Vec::with_capacity(go.coeffs.len() / 4);
    let mut at = 0;
    for &(bi, kind) in &go.blocks {
        let (bx, by) = (bi % e.bw - gx0, bi / e.bw - gy0);
        let (dw, dh) = dct::size(kind);
        let nb = dw * dh;
        let n = nb * 64;
        let log = nb.trailing_zeros();
        let order_id = dct::order(kind);
        let transposed = dct::transposed(kind);
        let w = dw * 8;
        for ci in 0..3 {
            let c = [1, 0, 2][ci];
            let q = &go.coeffs[at + c * n..at + (c + 1) * n];
            let bctx = block_ctx.map[ci * 13 + order_id] as usize;
            let order = &orders[order_id][c];
            let coef = |k: usize| {
                let (ox, oy) = order[k];
                let (px, py) = if transposed { (oy as usize, ox as usize) } else { (ox as usize, oy as usize) };
                q[py * w + px]
            };
            let nz = (nb..n).filter(|&k| coef(k) != 0).count();
            let g = &mut nz_grid[c];
            let pred = match (bx, by) {
                (0, 0) => 32,
                (_, 0) => g[bx - 1],
                (0, _) => g[(by - 1) * gw],
                _ => (g[(by - 1) * gw + bx] + g[by * gw + bx - 1] + 1) >> 1,
            };
            let idx = if pred < 8 { pred } else { 4 + pred / 2 } as usize;
            tokens.push(Token::new(bctx + idx * nbc, nz as u32));
            let val = ((nz + nb - 1) >> log) as u32;
            for yy in 0..dh {
                for xx in 0..dw {
                    g[(by + yy) * gw + bx + xx] = val;
                }
            }
            let cbase = 37 * nbc + bctx * 458;
            let mut left = nz;
            let mut prev = (nz <= nb * 4) as usize;
            let mut k = nb;
            while left > 0 {
                let v = coef(k);
                let cctx = (NZ_CTX[(left - 1) >> log] + FREQ_CTX[(k - nb) >> log]) as usize * 2 + prev;
                tokens.push(Token::new(cbase + cctx, pack_signed(v)));
                if v != 0 {
                    left -= 1;
                }
                prev = (v != 0) as usize;
                k += 1;
            }
        }
        at += 3 * n;
    }
    tokens
}

/// Picks coefficient orders from how often each position is zero: the
/// positions most often nonzero first. Returns the used-orders bits, the
/// orders for the tokens and the permutation tokens.
fn choose_orders(groups: &[GroupOut], small: bool) -> (u32, Vec<Orders>, Vec<Token>) {
    let mut orders: Vec<Orders> =
        (0..13).map(|i| std::array::from_fn(|_| natural_order(i).to_vec())).collect();
    let mut used = 0u32;
    let mut tokens = Vec::new();
    if small {
        return (used, orders, tokens);
    }
    let ctx = |x: usize| ((usize::BITS - x.leading_zeros()) as usize).min(7);
    for (o, slot) in orders.iter_mut().enumerate().take(CUSTOM_ORDERS) {
        let size = dct::ORDER_SIZE[o].0 * dct::ORDER_SIZE[o].1;
        let skip = size / 64;
        let perms: Vec<Vec<usize>> = (0..3)
            .map(|c| {
                let mut z = vec![0u64; size];
                for g in groups {
                    if let Some(v) = g.zeros[o].get(c).filter(|v| !v.is_empty()) {
                        for (a, &b) in z.iter_mut().zip(v) {
                            *a += b as u64;
                        }
                    }
                }
                let mut p: Vec<usize> = (skip..size).collect();
                p.sort_by_key(|&k| (z[k], k));
                (0..skip).chain(p).collect()
            })
            .collect();
        if perms.iter().all(|p| p.iter().enumerate().all(|(i, &k)| i == k)) {
            continue;
        }
        used |= 1 << o;
        let nat = natural_order(o);
        for (c, p) in perms.iter().enumerate() {
            slot[c] = p.iter().map(|&k| nat[k]).collect();
            // Lehmer code of the permutation after the fixed start.
            let n = size - skip;
            let mut tree = vec![0u32; n + 1];
            let add = |tree: &mut Vec<u32>, i: usize, v: i32| {
                let mut i = i + 1;
                while i <= n {
                    tree[i] = (tree[i] as i32 + v) as u32;
                    i += i & i.wrapping_neg();
                }
            };
            for i in 0..n {
                add(&mut tree, i, 1);
            }
            let lehmer: Vec<usize> = p[skip..]
                .iter()
                .map(|&k| {
                    let k = k - skip;
                    let mut i = k;
                    let mut before = 0u32;
                    while i > 0 {
                        before += tree[i];
                        i -= i & i.wrapping_neg();
                    }
                    add(&mut tree, k, -1);
                    before as usize
                })
                .collect();
            let end = lehmer.iter().rposition(|&v| v != 0).map_or(0, |i| i + 1);
            tokens.push(Token::new(ctx(size), end as u32));
            let mut prev = 0;
            for &v in &lehmer[..end] {
                tokens.push(Token::new(ctx(prev), v as u32));
                prev = v;
            }
        }
    }
    (used, orders, tokens)
}

/// A modular stream of whole channels with no transforms.
fn plain_stream(channels: Vec<Channel>) -> Stream {
    Stream { channels, nb_meta: 0, transforms: Vec::new() }
}

pub(crate) fn encode_frame(px: &[u8], w: usize, h: usize, info: &Info, distance: f32) -> Encoded {
    let d = distance.max(0.05);
    let gab = d > 0.5;
    let epf_iters = [0.7, 1.5, 4.0].iter().filter(|&&t| d >= t).count() as u32;
    let x_qm_scale = 3 + [2.5, 5.5, 9.5].iter().filter(|&&t| d > t).count() as u32;
    let b_qm_scale = 2;
    let geo = Geo::new(w, h);
    let (bw, bh) = (w.div_ceil(8), h.div_ceil(8));
    let (pw, ph) = (bw * 8, bh * 8);

    let mut xyb = to_xyb(px, w, h, pw, ph);
    let d_iqf = if gab { d } else { d * 0.62 };
    let (mut qfield, mask) = adaptive_quant(&xyb, d_iqf, AC_QUANT / d_iqf);
    // The samples before Gaborish, to measure trials of the edge filter.
    let orig = (epf_iters > 0).then(|| xyb.clone());
    if gab {
        gaborish_inverse(&mut xyb);
    }

    // Global scale and the LF quantizer.
    let quant_dc = initial_quant_dc(d);
    let mut gs = ((65536.0 * 0.39 / d / 5.0).clamp(1.0, 32768.0)) as i32;
    let scaled_dc = (quant_dc * 4096.0 * 1.6) as i32;
    if gs > scaled_dc {
        gs = scaled_dc.max(1);
    }
    let inv_gs = 65536.0 / gs as f32;
    let quant_lf = ((quant_dc * inv_gs + 0.5).min(65536.0) as i32).max(1);

    let m = Matrices::defaults();
    let (tiles_w, ytox, ytob) = colour_correlation(&xyb, bw, bh, &m, None);
    let ratio = (d + 0.137_317_43) / 1.137_317_4;
    let enc_quant = qfield.data.clone();
    let e = Enc {
        xyb: &xyb,
        mask: &mask,
        quant: &enc_quant,
        bw,
        bh,
        d,
        m: &m,
        info_loss_mul: 1.2 * ratio.powf(0.336_778_07),
        zeros_mul: 9.308_906 * ratio.powf(0.509_909_3),
        cost_delta: 10.833_273 * ratio.powf(0.367_029_4),
        tiles_w,
        ytox: &ytox,
        ytob: &ytob,
    };

    // Transform sizes per 64x64 tile.
    let th = bh.div_ceil(8);
    let tile_kinds = par_map(tiles_w * th, |t| e.choose_tile(t % tiles_w, t / tiles_w));
    let mut kinds = vec![COVERED; bw * bh];
    for (t, tk) in tile_kinds.iter().enumerate() {
        let (x0, y0) = ((t % tiles_w) * 8, (t / tiles_w) * 8);
        for y in 0..(bh - y0).min(8) {
            for x in 0..(bw - x0).min(8) {
                kinds[(y0 + y) * bw + x0 + x] = tk[y * 8 + x];
            }
        }
    }

    // One quantizer per varblock: the maximum of its blocks, mixed with the
    // mean at larger distances.
    let mixer = if d > 1.541_38 { (1.0 - (d - 1.541_38) * 0.563_91).max(0.0) } else { 1.0 };
    let mut quant0 = vec![1i32; bw * bh];
    for by in 0..bh {
        for bx in 0..bw {
            let kind = kinds[by * bw + bx];
            if kind == COVERED {
                continue;
            }
            let (dw, dh) = dct::size(kind);
            let mut max = 0f32;
            let mut mean = 0f32;
            for y in by..by + dh {
                for x in bx..bx + dw {
                    max = max.max(qfield.data[y * bw + x]);
                    mean += qfield.data[y * bw + x];
                }
            }
            mean /= (dw * dh) as f32;
            if dw * dh >= 4 {
                max = max * mixer + (1.0 - mixer) * mean;
            }
            for y in by..by + dh {
                for x in bx..bx + dw {
                    qfield.data[y * bw + x] = max;
                }
            }
            quant0[by * bw + bx] = ((max * inv_gs + 0.5) as i32).clamp(1, QUANT_MAX);
        }
    }

    // The colour correlation again with the varblocks and quantizers known.
    let scale = gs as f32 / 65536.0;
    let qm_mul = [1.25f32.powi(x_qm_scale as i32 - 2), 1.0, 1.25f32.powi(b_qm_scale as i32 - 2)];
    let (_, ytox, ytob) = colour_correlation(&xyb, bw, bh, &m, Some((&kinds, &quant0, scale, qm_mul)));
    let e = Enc { ytox: &ytox, ytob: &ytob, ..e };

    let opsin = Opsin::default();
    let qz = Quant {
        m: &m,
        scale,
        qm_mul,
        bias: opsin.quant_bias,
        bias_num: opsin.quant_bias_numerator,
    };
    let ng = geo.num_groups();
    let groups = par_map(ng, |g| quantize_group(&e, &qz, &geo, &kinds, &quant0, g));
    let (used_orders, orders, order_tokens) = choose_orders(&groups, bw < 5 && bh < 5);
    let tokens = par_map(ng, |g| tokenize_group(&e, &geo, &groups[g], &orders, g));
    let mut quant = vec![1i32; bw * bh];
    let mut lf = vec![[0f32; 3]; bw * bh];
    for go in &groups {
        for &(bi, q) in &go.quant {
            quant[bi] = q;
        }
        for &(bi, v) in &go.lf {
            lf[bi] = v;
        }
    }

    // LF: block means, Y first, then X and B less the part predicted from Y.
    let lf_mul = [1.0 / 4096.0, 1.0 / 512.0, 1.0 / 256.0].map(|v: f32| v * inv_gs / quant_lf as f32);
    let nlf = geo.num_lf();
    let lf_rect = |i: usize| {
        let (x0, y0) = ((i % geo.lf_x) * 256, (i / geo.lf_x) * 256);
        (x0, y0, (bw - x0).min(256), (bh - y0).min(256))
    };
    let lf_parts = par_map(nlf, |i| {
        let (x0, y0, lw, lh) = lf_rect(i);
        let mut chans: Vec<Channel> = (0..3).map(|_| Channel::new(lw, lh, 0, 0)).collect();
        for c in chans.iter_mut() {
            c.data = vec![0; lw * lh];
        }
        for y in 0..lh {
            for x in 0..lw {
                let v = lf[(y0 + y) * bw + x0 + x];
                let qy = (v[1] / lf_mul[1]).round() as i32;
                let yv = qy as f32 * lf_mul[1];
                let qx = (v[0] / lf_mul[0]).round() as i32;
                let qb = ((v[2] - yv) / lf_mul[2]).round() as i32;
                let at = y * lw + x;
                chans[0].data[at] = qy;
                chans[1].data[at] = qx;
                chans[2].data[at] = qb;
            }
        }
        let mut wr = Writer::new();
        wr.put(0, 2);
        enc_modular::write_local(&mut wr, &plain_stream(chans), (1 + i) as u32, 256);
        wr
    });
    // Block metadata after the LF of each LF group.
    let write_lf = |sharpness: &[u8]| par_map(nlf, |i| {
        let (x0, y0, lw, lh) = lf_rect(i);
        let mut wr = lf_parts[i].clone();
        let mut acs = Vec::new();
        let mut qfs = Vec::new();
        let mut sharp = Channel::new(lw, lh, 0, 0);
        sharp.data = vec![0; lw * lh];
        for y in 0..lh {
            for x in 0..lw {
                let bi = (y0 + y) * bw + x0 + x;
                sharp.data[y * lw + x] = sharpness[bi] as i32;
                if kinds[bi] != COVERED {
                    acs.push(kinds[bi] as i32);
                    qfs.push(quant[bi] - 1);
                }
            }
        }
        let count = acs.len();
        wr.put((count - 1) as u64, ceil_log2(lw * lh));
        let (tw, th) = (lw.div_ceil(8), lh.div_ceil(8));
        let mut cx = Channel::new(tw, th, 3, 3);
        let mut cb = Channel::new(tw, th, 3, 3);
        cx.data = vec![0; tw * th];
        cb.data = vec![0; tw * th];
        for ty in 0..th {
            for tx in 0..tw {
                let t = (y0 / 8 + ty) * tiles_w + x0 / 8 + tx;
                cx.data[ty * tw + tx] = ytox[t];
                cb.data[ty * tw + tx] = ytob[t];
            }
        }
        let mut ac = Channel::new(count, 2, 0, 0);
        ac.data = acs;
        ac.data.extend_from_slice(&qfs);
        enc_modular::write_local(&mut wr, &plain_stream(vec![cx, cb, ac, sharp]), (1 + 2 * nlf + i) as u32, 256);
        wr
    });

    // Alpha, coded losslessly.
    let alpha = info.alpha.then(|| {
        let mut ch = Channel::new(w, h, 0, 0);
        ch.data = px.as_chunks::<4>().0.iter().map(|p| p[3] as i32).collect();
        let stream = enc_modular::prepare(vec![ch], 0);
        let layout = Layout { group_dim: 256, groups_x: geo.groups_x, groups_y: geo.groups_y, group_stream: (1 + 3 * nlf + 17) as u32 };
        enc_modular::write_frame(&stream, &layout)
    });

    let mut lf_global = Writer::new();
    lf_global.bit(true);
    lf_global.u32(gs as u32, [U::Bits(11, 1), U::Bits(11, 2049), U::Bits(12, 4097), U::Bits(16, 8193)]);
    lf_global.u32(quant_lf as u32, [U::Val(16), U::Bits(5, 1), U::Bits(8, 1), U::Bits(16, 1)]);
    lf_global.bit(true);
    lf_global.bit(true);
    lf_global.bit(alpha.is_some());
    if let Some(a) = &alpha {
        lf_global.append(&a.tree);
        lf_global.append(&a.global);
    }

    let parts: Vec<&[Token]> = tokens.iter().map(|t| t.as_slice()).collect();
    let code = EncCode::build_parts(HF_CONTEXTS * BlockCtx::default_map().clusters, &parts, 64);
    let mut hf_global = Writer::new();
    hf_global.bit(true);
    hf_global.put(0, ceil_log2(ng));
    hf_global.u32(used_orders, [U::Val(0x5f), U::Val(0x13), U::Val(0), U::Bits(13, 0)]);
    if used_orders != 0 {
        let oc = EncCode::build(8, &order_tokens, 8);
        oc.write(&mut hf_global);
        oc.write_tokens(&mut hf_global, &order_tokens);
    }
    code.write(&mut hf_global);

    let mut alpha_groups = alpha.map(|a| a.groups);
    let pass_groups = par_map(ng, |g| {
        let mut wr = Writer::new();
        code.write_tokens(&mut wr, &tokens[g]);
        wr
    });
    let pass_groups: Vec<Writer> = pass_groups
        .into_iter()
        .enumerate()
        .map(|(g, mut wr)| {
            if let Some(a) = alpha_groups.as_mut() {
                wr.append(&a[g]);
            }
            wr
        })
        .collect();
    let mut enc = Encoded {
        sections: Sections { lf_global, lf_groups: Vec::new(), hf_global, groups: pass_groups },
        gab,
        epf_iters,
        x_qm_scale,
        b_qm_scale,
    };
    let sharp = match orig {
        Some(orig) => edge_sharpness(&enc, &orig, &mask, info, w, h, d, |sharp| write_lf(sharp)),
        None => vec![4; bw * bh],
    };
    enc.sections.lf_groups = write_lf(&sharp);
    enc
}

/// The edge filter strength of each block: the frame is decoded with each
/// candidate everywhere and every block takes the one with the least masked
/// error to the source.
#[allow(clippy::too_many_arguments)]
fn edge_sharpness(
    enc: &Encoded,
    orig: &[Plane; 3],
    mask: &Plane,
    info: &Info,
    w: usize,
    h: usize,
    d: f32,
    write_lf: impl Fn(&[u8]) -> Vec<Writer>,
) -> Vec<u8> {
    let (bw, bh) = (w.div_ceil(8), h.div_ceil(8));
    let steps: &[u8] = if d > 4.5 { &[0, 4] } else { &[0, 2, 7] };
    // No smoothing is favoured, more so at small distances.
    let favour = 0.980_172f32.powf(d.min(5.0)).max(0.859_703_4);
    let mut best = vec![(f32::MAX, 4u8); bw * bh];
    for &s in steps {
        let sections = Sections { lf_groups: write_lf(&vec![s; bw * bh]), ..enc.sections.clone() };
        let Ok(planes) = super::decode_frame_planes(&encode::trial(info, w, h, Encoded { sections, ..*enc })) else {
            return vec![4; bw * bh];
        };
        if planes.len() < 3 || planes[0].w != w || planes[0].h != h {
            return vec![4; bw * bh];
        }
        let errs = par_map(bh, |by| {
            (0..bw)
                .map(|bx| {
                    let mut e = [0f32; 3];
                    for y in by * 8..(by * 8 + 8).min(h) {
                        for x in bx * 8..(bx * 8 + 8).min(w) {
                            let m = mask.data[y * mask.w + x];
                            for c in 0..3 {
                                let diff = orig[c].data[y * orig[c].w + x] - planes[c].data[y * w + x];
                                e[c] += m * m * diff * diff;
                            }
                        }
                    }
                    12.339_445 * e[0] + e[1] + 0.2 * e[2]
                })
                .collect::<Vec<f32>>()
        });
        let mul = if s == 0 { favour } else { 1.0 };
        for (b, e) in best.iter_mut().zip(errs.concat()) {
            if e * mul < b.0 {
                *b = (e * mul, s);
            }
        }
    }
    best.into_iter().map(|b| b.1).collect()
}
