//! Colour conversions: XYB and YCbCr to RGB, transfer functions, and RGB in
//! any primaries or an ICC matrix/curve profile to sRGB.
//!
//! The XYB and YCbCr steps follow libjxl, Copyright (c) the JPEG XL Project
//! Authors, BSD-3-Clause.

use super::headers::{Colour, Opsin, Space, Transfer, D65};
use super::icc::{Curve, Profile};
use super::plane::{par_rows, Plane};

/// XYB to linear sRGB, in place.
pub(crate) fn xyb_to_linear(planes: &mut [Plane], opsin: &Opsin, intensity_target: f32) {
    let scale = 255.0 / intensity_target;
    let m = opsin.inverse.map(|r| r.map(|v| v * scale));
    let bias = opsin.bias;
    let cb = bias.map(|b| b.cbrt());
    let w = planes[0].w;
    let n = planes[0].data.len();
    let (p0, rest) = planes.split_at_mut(1);
    let (p1, p2) = rest.split_at_mut(1);
    let (xs, ys, bs) = (&mut p0[0].data, &mut p1[0].data, &mut p2[0].data);
    let _ = w;
    for i in 0..n {
        let (x, y, b) = (xs[i], ys[i], bs[i]);
        let gr = y + x - cb[0];
        let gg = y - x - cb[1];
        let gb = b - cb[2];
        let mr = gr * gr * gr + bias[0];
        let mg = gg * gg * gg + bias[1];
        let mb = gb * gb * gb + bias[2];
        xs[i] = m[0][0] * mr + m[0][1] * mg + m[0][2] * mb;
        ys[i] = m[1][0] * mr + m[1][1] * mg + m[1][2] * mb;
        bs[i] = m[2][0] * mr + m[2][1] * mg + m[2][2] * mb;
    }
}

/// YCbCr (stored as Cb, Y, Cr) to RGB, in place.
pub(crate) fn ycbcr_to_rgb(planes: &mut [Plane]) {
    let n = planes[0].data.len();
    let (p0, rest) = planes.split_at_mut(1);
    let (p1, p2) = rest.split_at_mut(1);
    let (cbs, ys, crs) = (&mut p0[0].data, &mut p1[0].data, &mut p2[0].data);
    for i in 0..n {
        let y = ys[i] + 128.0 / 255.0;
        let cb = cbs[i];
        let cr = crs[i];
        cbs[i] = y + 1.402 * cr;
        ys[i] = y + (-0.114 * 1.772 / 0.587) * cb + (-0.299 * 1.402 / 0.587) * cr;
        crs[i] = y + 1.772 * cb;
    }
}

#[inline]
pub(crate) fn srgb_to_linear(v: f32) -> f32 {
    let a = v.abs();
    let r = if a <= 0.04045 { a / 12.92 } else { ((a + 0.055) / 1.055).powf(2.4) };
    r.copysign(v)
}

#[inline]
pub(crate) fn linear_to_srgb(v: f32) -> f32 {
    let a = v.abs();
    let r = if a <= 0.0031308 { a * 12.92 } else { 1.055 * a.powf(1.0 / 2.4) - 0.055 };
    r.copysign(v)
}

fn pq_to_linear(v: f32) -> f32 {
    const M1: f64 = 2610.0 / 16384.0;
    const M2: f64 = 2523.0 / 4096.0 * 128.0;
    const C1: f64 = 3424.0 / 4096.0;
    const C2: f64 = 2413.0 / 4096.0 * 32.0;
    const C3: f64 = 2392.0 / 4096.0 * 32.0;
    let e = (v.max(0.0) as f64).powf(1.0 / M2);
    let n = (e - C1).max(0.0) / (C2 - C3 * e);
    n.powf(1.0 / M1) as f32
}

fn hlg_to_linear(v: f32) -> f32 {
    const A: f32 = 0.178_832_77;
    const B: f32 = 0.284_668_92;
    const C: f32 = 0.559_910_7;
    let v = v.max(0.0);
    if v <= 0.5 { v * v / 3.0 } else { (((v - C) / A).exp() + B) / 12.0 }
}

/// Encoded sample to linear light, 1.0 being the reference white.
pub(crate) fn to_linear(t: Transfer, v: f32, intensity_target: f32) -> f32 {
    match t {
        Transfer::Srgb | Transfer::Unknown => srgb_to_linear(v),
        Transfer::Linear => v,
        Transfer::Bt709 => {
            let a = v.abs();
            let r = if a < 0.081 { a / 4.5 } else { ((a + 0.099) / 1.099).powf(1.0 / 0.45) };
            r.copysign(v)
        }
        Transfer::Gamma(g) => v.max(0.0).powf(1.0 / g),
        Transfer::Dci => v.max(0.0).powf(2.6),
        Transfer::Pq => pq_to_linear(v) * 10000.0 / intensity_target.max(1.0),
        Transfer::Hlg => hlg_to_linear(v),
    }
}

type M3 = [[f64; 3]; 3];

fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn inv(m: &M3) -> M3 {
    let d = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let d = if d.abs() < 1e-12 { 1e-12 } else { d };
    let c = |a: usize, b: usize, cc: usize, dd: usize| m[a][b] * m[cc][dd] - m[a][dd] * m[cc][b];
    [
        [c(1, 1, 2, 2) / d, -c(0, 1, 2, 2) / d, c(0, 1, 1, 2) / d],
        [-c(1, 0, 2, 2) / d, c(0, 0, 2, 2) / d, -c(0, 0, 1, 2) / d],
        [c(1, 0, 2, 1) / d, -c(0, 0, 2, 1) / d, c(0, 0, 1, 1) / d],
    ]
}

fn xyz_of(xy: [f32; 2]) -> [f64; 3] {
    let (x, y) = (xy[0] as f64, xy[1] as f64);
    let y = if y.abs() < 1e-9 { 1e-9 } else { y };
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// Linear RGB in the given primaries and white to XYZ.
fn rgb_to_xyz(p: &[[f32; 2]; 3], white: [f32; 2]) -> M3 {
    let cols = [xyz_of(p[0]), xyz_of(p[1]), xyz_of(p[2])];
    let m: M3 = std::array::from_fn(|i| std::array::from_fn(|j| cols[j][i]));
    let s = {
        let w = xyz_of(white);
        let mi = inv(&m);
        [0, 1, 2].map(|i| (0..3).map(|k| mi[i][k] * w[k]).sum::<f64>())
    };
    std::array::from_fn(|i| std::array::from_fn(|j| m[i][j] * s[j]))
}

/// Bradford adaptation from one white to another.
fn adapt(from: [f32; 2], to: [f32; 2]) -> M3 {
    const BR: M3 = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];
    let a = xyz_of(from);
    let b = xyz_of(to);
    let la = [0, 1, 2].map(|i| (0..3).map(|k| BR[i][k] * a[k]).sum::<f64>());
    let lb = [0, 1, 2].map(|i| (0..3).map(|k| BR[i][k] * b[k]).sum::<f64>());
    let d: M3 = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { lb[i] / la[i] } else { 0.0 }));
    mul(&inv(&BR), &mul(&d, &BR))
}

const SRGB_P: [[f32; 2]; 3] = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]];
const D50: [f32; 2] = [0.345_7, 0.358_5];

fn to_m32(m: &M3) -> [[f32; 3]; 3] {
    m.map(|r| r.map(|v| v as f32))
}

/// How samples of a frame turn into sRGB.
pub(crate) enum ToSrgb {
    /// Already sRGB-encoded.
    Identity,
    /// Transfer function then a matrix to linear sRGB (`None` for the
    /// identity matrix).
    Rgb { tf: Transfer, matrix: Option<[[f32; 3]; 3]>, intensity: f32 },
    /// Per-channel curves from a profile then a matrix.
    Icc { curves: Box<[Curve; 3]>, matrix: [[f32; 3]; 3] },
    Grey(Curve),
}

impl ToSrgb {
    pub(crate) fn from_colour(c: &Colour, intensity: f32) -> Self {
        if c.space == Space::Xyb {
            return ToSrgb::Identity;
        }
        let same_space = c.space == Space::Grey
            || (c.primaries.iter().zip(&SRGB_P).all(|(a, b)| (a[0] - b[0]).abs() < 2e-3 && (a[1] - b[1]).abs() < 2e-3)
                && (c.white[0] - D65[0]).abs() < 2e-3
                && (c.white[1] - D65[1]).abs() < 2e-3);
        if same_space && c.transfer == Transfer::Srgb {
            return ToSrgb::Identity;
        }
        let matrix = (!same_space).then(|| {
            let src = rgb_to_xyz(&c.primaries, c.white);
            let dst = rgb_to_xyz(&SRGB_P, D65);
            to_m32(&mul(&inv(&dst), &mul(&adapt(c.white, D65), &src)))
        });
        ToSrgb::Rgb { tf: c.transfer, matrix, intensity }
    }

    pub(crate) fn from_icc(p: &Profile) -> Self {
        match p {
            Profile::Rgb { matrix, curves } => {
                let m: M3 = matrix.map(|r| r.map(|v| v as f64));
                let dst = rgb_to_xyz(&SRGB_P, D65);
                let full = mul(&inv(&dst), &mul(&adapt(D50, D65), &m));
                ToSrgb::Icc { curves: Box::new(curves.clone()), matrix: to_m32(&full) }
            }
            Profile::Grey(c) => ToSrgb::Grey(c.clone()),
        }
    }

    /// Converts three planes to sRGB-encoded values.
    pub(crate) fn apply(&self, planes: &mut [Plane]) {
        if matches!(self, ToSrgb::Identity) {
            return;
        }
        let w = planes[0].w;
        let mut inter = vec![0f32; 3 * planes[0].data.len()];
        for y in 0..planes[0].h {
            for c in 0..3 {
                inter[(y * 3 + c) * w..(y * 3 + c + 1) * w].copy_from_slice(planes[c].row(y));
            }
        }
        par_rows(&mut inter, 3 * w, |_, rows| {
            for row in rows.chunks_exact_mut(3 * w) {
                for x in 0..w {
                    let v = [row[x], row[w + x], row[2 * w + x]];
                    let o = self.pixel(v);
                    row[x] = o[0];
                    row[w + x] = o[1];
                    row[2 * w + x] = o[2];
                }
            }
        });
        for y in 0..planes[0].h {
            for c in 0..3 {
                planes[c].row_mut(y).copy_from_slice(&inter[(y * 3 + c) * w..(y * 3 + c + 1) * w]);
            }
        }
    }

    fn pixel(&self, v: [f32; 3]) -> [f32; 3] {
        let lin = match self {
            ToSrgb::Identity => return v,
            ToSrgb::Rgb { tf, matrix, intensity } => {
                let l = v.map(|s| to_linear(*tf, s, *intensity));
                match matrix {
                    Some(m) => apply3(m, l),
                    None => l,
                }
            }
            ToSrgb::Icc { curves, matrix } => {
                let l = [curves[0].apply(v[0]), curves[1].apply(v[1]), curves[2].apply(v[2])];
                apply3(matrix, l)
            }
            ToSrgb::Grey(c) => {
                let l = c.apply(v[1]);
                [l, l, l]
            }
        };
        lin.map(linear_to_srgb)
    }
}

#[inline]
fn apply3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Linear sRGB to sRGB-encoded, in place.
pub(crate) fn encode_srgb(planes: &mut [Plane]) {
    for p in planes.iter_mut().take(3) {
        let w = p.w;
        par_rows(&mut p.data, w, |_, rows| rows.iter_mut().for_each(|v| *v = linear_to_srgb(*v)));
    }
}
