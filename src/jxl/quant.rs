//! Dequantization matrices of the VarDCT transforms: the defaults and the
//! coded ones.
//!
//! Default parameters and the weight formulas follow libjxl, Copyright (c)
//! the JPEG XL Project Authors, BSD-3-Clause, and jxl-oxide, Copyright (c)
//! Wonwoo Choi, MIT/Apache-2.0.

use std::sync::{Arc, OnceLock};

use super::bits::Bits;
use super::dct::MATRIX_SIZE;
use super::modular::{read_full, Image, Tree};
use super::{bad, Res};

#[derive(Clone, Debug)]
enum Params {
    Hornuss([[f32; 3]; 3]),
    Dct2([[f32; 6]; 3]),
    Dct4 { mul: [[f32; 2]; 3], dct: [Vec<f32>; 3] },
    Dct4x8 { mul: [f32; 3], dct: [Vec<f32>; 3] },
    Afv { p: [[f32; 9]; 3], dct: [Vec<f32>; 3], dct4: [Vec<f32>; 3] },
    Dct([Vec<f32>; 3]),
    Raw(f32, [Vec<i32>; 3]),
}

const SEQ_A: [f32; 7] = [-1.025, -0.78, -0.65012, -0.19041574, -0.20819396, -0.421064, -0.32733846];
const SEQ_B: [f32; 7] = [-0.30419582, -0.36330363, -0.3566038, -0.34430745, -0.33699593, -0.30180866, -0.27321684];
const SEQ_C: [f32; 7] = [-1.2, -1.2, -0.8, -0.7, -0.7, -0.4, -0.5];
const DCT4X8_PARAMS: [[f32; 4]; 3] = [
    [2198.0505, -0.96269625, -0.7619425, -0.65511405],
    [764.36554, -0.926302, -0.967523, -0.2784529],
    [527.10754, -1.4594386, -1.4500821, -1.5843723],
];
const DCT4_PARAMS: [[f32; 4]; 3] = [[2200.0, 0.0, 0.0, 0.0], [392.0, 0.0, 0.0, 0.0], [112.0, -0.25, -0.25, -0.5]];

fn seq(a: f32, b: f32, c: f32) -> Params {
    let mk = |first: f32, rest: &[f32; 7]| {
        let mut v = vec![first];
        v.extend_from_slice(rest);
        v
    };
    Params::Dct([mk(a, &SEQ_A), mk(b, &SEQ_B), mk(c, &SEQ_C)])
}

fn dct3(a: &[f32], b: &[f32], c: &[f32]) -> Params {
    Params::Dct([a.to_vec(), b.to_vec(), c.to_vec()])
}

fn default_params(idx: usize) -> Params {
    match idx {
        0 => dct3(&[3150.0, 0.0, -0.4, -0.4, -0.4, -2.0], &[560.0, 0.0, -0.3, -0.3, -0.3, -0.3], &[
            512.0, -2.0, -1.0, 0.0, -1.0, -2.0,
        ]),
        1 => Params::Hornuss([[280.0, 3160.0, 3160.0], [60.0, 864.0, 864.0], [18.0, 200.0, 200.0]]),
        2 => Params::Dct2([
            [3840.0, 2560.0, 1280.0, 640.0, 480.0, 300.0],
            [960.0, 640.0, 320.0, 180.0, 140.0, 120.0],
            [640.0, 320.0, 128.0, 64.0, 32.0, 16.0],
        ]),
        3 => Params::Dct4 { mul: [[1.0; 2]; 3], dct: DCT4_PARAMS.map(|v| v.to_vec()) },
        4 => dct3(
            &[8996.873, -1.3000778, -0.4942453, -0.43909377, -0.6350102, -0.9017726, -1.6162099],
            &[3191.4836, -0.67424583, -0.80745816, -0.4492584, -0.3586544, -0.3132239, -0.37615025],
            &[1157.504, -2.0531423, -1.4, -0.5068713, -0.4270873, -1.4856834, -4.920914],
        ),
        5 => dct3(
            &[15718.408, -1.025, -0.98, -0.9012, -0.4, -0.48819396, -0.421064, -0.27],
            &[7305.7637, -0.8041958, -0.76330364, -0.5566038, -0.49785304, -0.43699592, -0.40180868, -0.27321684],
            &[3803.5317, -3.0607336, -2.041327, -2.023565, -0.54953897, -0.4, -0.4, -0.3],
        ),
        6 => dct3(
            &[7240.7734, -0.7, -0.7, -0.2, -0.2, -0.2, -0.5],
            &[1448.1547, -0.5, -0.5, -0.5, -0.2, -0.2, -0.2],
            &[506.85413, -1.4, -0.2, -0.5, -0.5, -1.5, -3.6],
        ),
        7 => dct3(
            &[16283.249, -1.7812846, -1.6309059, -1.0382179, -0.85, -0.7, -0.9, -1.2360638],
            &[5089.1577, -0.3200494, -0.3536285, -0.3034, -0.61, -0.5, -0.5, -0.6],
            &[3397.7761, -0.32132736, -0.3450762, -0.7034, -0.9, -1.0, -1.0, -1.1754606],
        ),
        8 => dct3(
            &[13844.971, -0.971138, -0.658, -0.42026, -0.22712, -0.2206, -0.226, -0.6],
            &[4798.964, -0.6112531, -0.8377079, -0.7901486, -0.26927274, -0.38272768, -0.22924222, -0.20719099],
            &[1807.2369, -1.2, -1.2, -0.7, -0.7, -0.7, -0.4, -0.5],
        ),
        9 => Params::Dct4x8 { mul: [1.0; 3], dct: DCT4X8_PARAMS.map(|v| v.to_vec()) },
        10 => Params::Afv {
            p: [
                [3072.0, 3072.0, 256.0, 256.0, 256.0, 414.0, 0.0, 0.0, 0.0],
                [1024.0, 1024.0, 50.0, 50.0, 50.0, 58.0, 0.0, 0.0, 0.0],
                [384.0, 384.0, 12.0, 12.0, 12.0, 22.0, -0.25, -0.25, -0.25],
            ],
            dct: DCT4X8_PARAMS.map(|v| v.to_vec()),
            dct4: DCT4_PARAMS.map(|v| v.to_vec()),
        },
        11 => seq(23966.166, 8380.191, 4493.024),
        12 => seq(15358.898, 5597.3604, 2919.9617),
        13 => seq(47932.332, 16760.383, 8986.048),
        14 => seq(30717.797, 11194.721, 5839.9233),
        15 => seq(95864.664, 33520.766, 17972.096),
        _ => seq(61435.594, 24209.441, 12979.847),
    }
}

fn interpolate(pos: f32, max: f32, bands: &[f32]) -> f32 {
    if bands.len() == 1 {
        return bands[0];
    }
    let scaled = pos * (bands.len() - 1) as f32 / max;
    let i = (scaled as usize).min(bands.len() - 2);
    let frac = scaled - i as f32;
    let (a, b) = (bands[i], bands[i + 1]);
    a * (b / a).powf(frac)
}

fn mult(x: f32) -> f32 {
    if x > 0.0 { 1.0 + x } else { 1.0 / (1.0 - x) }
}

fn bands(params: &[f32]) -> Res<Vec<f32>> {
    let mut out = Vec::with_capacity(params.len());
    let mut last = params[0];
    if last.is_nan() || last < 1e-8 {
        return Err(bad("a dequantization band out of range"));
    }
    out.push(last);
    for &v in &params[1..] {
        last *= mult(v);
        if last.is_nan() || last < 1e-8 {
            return Err(bad("a dequantization band out of range"));
        }
        out.push(last);
    }
    Ok(out)
}

fn dct_weights(params: &[f32], w: usize, h: usize) -> Res<Vec<f32>> {
    let b = bands(params)?;
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 / (w - 1) as f32;
            let dy = y as f32 / (h - 1) as f32;
            out.push(interpolate((dx * dx + dy * dy).sqrt(), std::f32::consts::SQRT_2 + 1e-6, &b));
        }
    }
    Ok(out)
}

/// Multipliers (the reciprocal weights) of one matrix for X, Y and B.
fn compute(p: &Params, w: usize, h: usize) -> Res<[Vec<f32>; 3]> {
    let mut out: [Vec<f32>; 3] = Default::default();
    for c in 0..3 {
        let weights = match p {
            Params::Dct(d) => dct_weights(&d[c], w, h)?,
            Params::Hornuss(v) => {
                let v = v[c];
                let mut r = vec![v[0]; 64];
                r[0] = 1.0;
                r[1] = v[1];
                r[8] = v[1];
                r[9] = v[2];
                r
            }
            Params::Dct2(v) => {
                let v = v[c];
                let mut r = vec![0f32; 64];
                r[0] = 1.0;
                for (i, &val) in v.iter().enumerate() {
                    let dim = 1usize << (i / 2);
                    if i % 2 == 0 {
                        for y in 0..dim {
                            for x in dim..dim * 2 {
                                r[y * 8 + x] = val;
                                r[x * 8 + y] = val;
                            }
                        }
                    } else {
                        for y in dim..dim * 2 {
                            for x in dim..dim * 2 {
                                r[y * 8 + x] = val;
                            }
                        }
                    }
                }
                r
            }
            Params::Dct4 { mul, dct } => {
                let m = dct_weights(&dct[c], 4, 4)?;
                let mut r = vec![0f32; 64];
                for y in 0..8 {
                    for x in 0..8 {
                        r[y * 8 + x] = m[(y / 2) * 4 + x / 2];
                    }
                }
                r[1] /= mul[c][0];
                r[8] /= mul[c][0];
                r[9] /= mul[c][1];
                r
            }
            Params::Dct4x8 { mul, dct } => {
                let m = dct_weights(&dct[c], 8, 4)?;
                let mut r = vec![0f32; 64];
                for y in 0..8 {
                    for x in 0..8 {
                        r[y * 8 + x] = m[(y / 2) * 8 + x];
                    }
                }
                r[8] /= mul[c];
                r
            }
            Params::Afv { p, dct, dct4 } => afv_weights(&p[c], &dct[c], &dct4[c])?,
            Params::Raw(den, q) => {
                // Raw tables give the multipliers directly.
                let r: Vec<f32> = q[c].iter().map(|&v| v as f32 * den).collect();
                out[c] = r;
                continue;
            }
        };
        out[c] = weights.into_iter().map(|w| 1.0 / w).collect();
    }
    for m in out.iter().flatten() {
        if !(*m > 0.0 && *m < 1e8) {
            return Err(bad("a dequantization matrix out of range"));
        }
    }
    Ok(out)
}

fn afv_weights(p: &[f32; 9], dct: &[f32], dct4: &[f32]) -> Res<Vec<f32>> {
    const FREQS: [f32; 16] = [
        0.0, 0.0, 0.8517779, 5.3777843, 0.0, 0.0, 4.734748, 5.4492455, 1.659827, 4.0, 7.275749, 10.423227,
        2.6629324, 7.6306577, 8.962389, 12.971662,
    ];
    let lo = FREQS[2];
    let hi = FREQS[15];
    let w48 = dct_weights(dct, 8, 4)?;
    let w44 = dct_weights(dct4, 4, 4)?;
    let mut b = [p[5], 0.0, 0.0, 0.0];
    for i in 1..4 {
        b[i] = b[i - 1] * mult(p[5 + i]);
    }
    let mut r = vec![0f32; 64];
    for y in 0..4 {
        for x in 0..4 {
            r[16 * y + 2 * x] = match (x, y) {
                (0, 0) => 1.0,
                (0, 1) => p[2],
                (1, 0) => p[3],
                (1, 1) => p[4],
                _ => interpolate(FREQS[y * 4 + x] - lo, hi - lo + 1e-6, &b),
            };
        }
    }
    for y in 0..4 {
        for x in 0..8 {
            r[16 * y + 8 + x] = if x == 0 && y == 0 { p[0] } else { w48[y * 8 + x] };
        }
        for x in 0..4 {
            r[16 * y + 2 * x + 1] = if x == 0 && y == 0 { p[1] } else { w44[y * 4 + x] };
        }
    }
    Ok(r)
}

/// The 17 matrices, as multipliers in the wide layout and transposed.
#[derive(Debug)]
pub(crate) struct Matrices {
    m: Vec<[Vec<f32>; 3]>,
    t: Vec<[Vec<f32>; 3]>,
}

impl Matrices {
    fn build(params: Vec<Params>) -> Res<Self> {
        let mut m = Vec::with_capacity(17);
        let mut t = Vec::with_capacity(17);
        for (i, p) in params.iter().enumerate() {
            let (w, h) = MATRIX_SIZE[i];
            let a = compute(p, w, h)?;
            let tr = std::array::from_fn(|c| {
                let mut o = vec![0f32; w * h];
                for y in 0..h {
                    for x in 0..w {
                        o[x * h + y] = a[c][y * w + x];
                    }
                }
                o
            });
            m.push(a);
            t.push(tr);
        }
        Ok(Matrices { m, t })
    }

    pub(crate) fn defaults() -> Arc<Self> {
        static DEFAULT: OnceLock<Arc<Matrices>> = OnceLock::new();
        DEFAULT.get_or_init(|| Arc::new(Matrices::build((0..17).map(default_params).collect()).unwrap())).clone()
    }

    /// Reads the matrices of a frame. Raw tables are modular streams with
    /// ids from `stream`.
    pub(crate) fn read(br: &mut Bits, global: Option<&Tree>, stream: u32) -> Res<Arc<Self>> {
        if br.bit() {
            return Ok(Self::defaults());
        }
        let mut params = Vec::with_capacity(17);
        #[allow(clippy::needless_range_loop)]
        for idx in 0..17 {
            let mode = br.read(3);
            if (1..=5).contains(&mode) && !matches!(idx, 0..=3 | 9 | 10) {
                return Err(bad("a dequantization mode that does not fit its transform"));
            }
            let fixed = |br: &mut Bits, n: usize, scale: f32| -> Res<Vec<[f32; 9]>> {
                let mut out = vec![[0f32; 9]; 3];
                for row in out.iter_mut() {
                    for v in row.iter_mut().take(n) {
                        *v = br.f16()? * scale;
                    }
                }
                Ok(out)
            };
            let dct_params = |br: &mut Bits| -> Res<[Vec<f32>; 3]> {
                let n = br.read(4) as usize + 1;
                let mut out: [Vec<f32>; 3] = Default::default();
                for v in out.iter_mut() {
                    for i in 0..n {
                        let x = br.f16()?;
                        v.push(if i == 0 { x * 64.0 } else { x });
                    }
                }
                Ok(out)
            };
            let p = match mode {
                0 => default_params(idx),
                1 => {
                    let f = fixed(br, 3, 64.0)?;
                    Params::Hornuss(std::array::from_fn(|c| [f[c][0], f[c][1], f[c][2]]))
                }
                2 => {
                    let f = fixed(br, 6, 64.0)?;
                    Params::Dct2(std::array::from_fn(|c| std::array::from_fn(|i| f[c][i])))
                }
                3 => {
                    let f = fixed(br, 2, 1.0)?;
                    Params::Dct4 { mul: std::array::from_fn(|c| [f[c][0], f[c][1]]), dct: dct_params(br)? }
                }
                4 => {
                    let f = fixed(br, 1, 1.0)?;
                    Params::Dct4x8 { mul: std::array::from_fn(|c| f[c][0]), dct: dct_params(br)? }
                }
                5 => {
                    let mut f = fixed(br, 9, 1.0)?;
                    for row in f.iter_mut() {
                        for v in row.iter_mut().take(6) {
                            *v *= 64.0;
                        }
                    }
                    let dct = dct_params(br)?;
                    let dct4 = dct_params(br)?;
                    Params::Afv { p: [f[0], f[1], f[2]], dct, dct4 }
                }
                6 => Params::Dct(dct_params(br)?),
                _ => {
                    let den = br.f16()?;
                    if den.is_nan() || den < 1e-8 {
                        return Err(bad("a dequantization denominator out of range"));
                    }
                    let (w, h) = MATRIX_SIZE[idx];
                    let mut img = Image::new(&[(w, h, 0, 0); 3], 8);
                    read_full(br, &mut img, stream + idx as u32, global)?;
                    let q: [Vec<i32>; 3] = std::array::from_fn(|c| std::mem::take(&mut img.channels[c].data));
                    if q.iter().any(|v| v.len() != w * h) {
                        return Err(bad("a dequantization table of the wrong size"));
                    }
                    Params::Raw(den, q)
                }
            };
            br.check()?;
            params.push(p);
        }
        Ok(Arc::new(Self::build(params)?))
    }

    /// Multipliers of matrix `idx` for channel `c`, by rows of the block as
    /// stored: transposed when the transform codes it so.
    #[inline]
    pub(crate) fn get(&self, idx: usize, c: usize, transposed: bool) -> &[f32] {
        if transposed { &self.t[idx][c] } else { &self.m[idx][c] }
    }
}
