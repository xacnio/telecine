//! ICC colour profiles (ICC.1:2010, versions 2 and 4): RGB profiles of
//! three colorants and tone curves, and grey profiles of one curve, turned
//! into sRGB through tables. Profiles of lookup tables alone, and other
//! colour spaces, are left as they are.

use std::sync::OnceLock;

/// The PCS white, D50.
const D50: [f64; 3] = [0.9642, 1.0, 0.8249];

/// Entries of the table from linear light to sRGB's 8-bit values.
const ENCODE: usize = 1 << 14;

type Matrix = [[f64; 3]; 3];

/// A way from a profile's colours to sRGB.
pub(crate) struct Profile {
    /// The profile's linear RGB to sRGB's linear RGB.
    matrix: [[f32; 3]; 3],
    /// Linear light of each 8-bit value, per channel, red first.
    curves: [[f32; 256]; 3],
}

/// One channel's tone curve: from a stored value to linear light, both 0 to 1.
enum Curve {
    Gamma(f64),
    Table(Vec<u16>),
    /// ICC's parametric function: its type and g, a, b, c, d, e, f.
    Parametric(u16, [f64; 7]),
}

impl Curve {
    fn at(&self, x: f64) -> f64 {
        let y = match self {
            Self::Gamma(g) => x.powf(*g),
            Self::Table(t) => {
                let pos = x * (t.len() - 1) as f64;
                let i = (pos as usize).min(t.len() - 2);
                let f = pos - i as f64;
                (t[i] as f64 * (1.0 - f) + t[i + 1] as f64 * f) / 65535.0
            }
            Self::Parametric(kind, [g, a, b, c, d, e, f]) => match kind {
                0 => x.powf(*g),
                1 => {
                    if x >= -b / a {
                        (a * x + b).max(0.0).powf(*g)
                    } else {
                        0.0
                    }
                }
                2 => {
                    if x >= -b / a {
                        (a * x + b).max(0.0).powf(*g) + c
                    } else {
                        *c
                    }
                }
                3 => {
                    if x >= *d {
                        (a * x + b).max(0.0).powf(*g)
                    } else {
                        c * x
                    }
                }
                _ => {
                    if x >= *d {
                        (a * x + b).max(0.0).powf(*g) + e
                    } else {
                        c * x + f
                    }
                }
            },
        };
        if y.is_finite() { y.clamp(0.0, 1.0) } else { 0.0 }
    }

    fn sampled(&self) -> [f32; 256] {
        std::array::from_fn(|i| self.at(i as f64 / 255.0) as f32)
    }
}

fn be32(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

fn fixed(data: &[u8], at: usize) -> Option<f64> {
    Some(be32(data, at)? as i32 as f64 / 65536.0)
}

/// sRGB's tone curve, from an 8-bit value to linear light.
fn srgb_linear(v: f64) -> f64 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

/// Linear light to sRGB's 8-bit values, at `ENCODE` steps.
fn encode_table() -> &'static [u8] {
    static TABLE: OnceLock<Vec<u8>> = OnceLock::new();
    TABLE.get_or_init(|| {
        (0..ENCODE)
            .map(|i| {
                let l = i as f64 / (ENCODE - 1) as f64;
                let v = if l <= 0.0031308 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 };
                (v * 255.0).round().clamp(0.0, 255.0) as u8
            })
            .collect()
    })
}

fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn invert(m: &Matrix) -> Option<Matrix> {
    let c = |i: usize, j: usize| {
        let (r0, r1) = ((i + 1) % 3, (i + 2) % 3);
        let (c0, c1) = ((j + 1) % 3, (j + 2) % 3);
        m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
    };
    let det = m[0][0] * c(0, 0) + m[0][1] * c(0, 1) + m[0][2] * c(0, 2);
    if det.abs() < 1e-9 || !det.is_finite() {
        return None;
    }
    // The inverse is the transposed cofactors over the determinant.
    Some(std::array::from_fn(|i| std::array::from_fn(|j| c(j, i) / det)))
}

fn apply(m: &Matrix, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

/// XYZ of a chromaticity at luminance 1.
fn xyz(x: f64, y: f64) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// The Bradford transform from colours seen under `from` white to under `to`.
fn adapt(from: [f64; 3], to: [f64; 3]) -> Option<Matrix> {
    const BRADFORD: Matrix = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];
    let (s, d) = (apply(&BRADFORD, from), apply(&BRADFORD, to));
    let scale: Matrix = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { d[i] / s[i] } else { 0.0 }));
    Some(multiply(&invert(&BRADFORD)?, &multiply(&scale, &BRADFORD)))
}

/// Linear RGB to D50 XYZ for these chromaticities: white, then red, green
/// and blue, each x and y.
fn colorants(c: [f64; 8]) -> Option<Matrix> {
    if c.iter().any(|v| !v.is_finite()) || [c[1], c[3], c[5], c[7]].iter().any(|&y| y <= 0.0) {
        return None;
    }
    let white = xyz(c[0], c[1]);
    let [r, g, b] = [xyz(c[2], c[3]), xyz(c[4], c[5]), xyz(c[6], c[7])];
    let primaries: Matrix = std::array::from_fn(|i| [r[i], g[i], b[i]]);
    // Each primary scaled so that the three add up to white.
    let s = apply(&invert(&primaries)?, white);
    let to_xyz: Matrix = std::array::from_fn(|i| std::array::from_fn(|j| primaries[i][j] * s[j]));
    Some(multiply(&adapt(white, D50)?, &to_xyz))
}

/// sRGB's linear RGB to D50 XYZ.
fn srgb() -> &'static Matrix {
    static SRGB: OnceLock<Matrix> = OnceLock::new();
    SRGB.get_or_init(|| {
        colorants([0.3127, 0.3290, 0.64, 0.33, 0.30, 0.60, 0.15, 0.06]).unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    })
}

impl Profile {
    /// The profile's way to sRGB, when it is made of colorants and curves.
    pub(crate) fn parse(icc: &[u8]) -> Option<Profile> {
        let size = (be32(icc, 0)? as usize).min(icc.len());
        let icc = &icc[..size];
        if icc.get(36..40)? != b"acsp" || icc.get(20..24)? != b"XYZ " {
            return None;
        }
        let space = icc.get(16..20)?;
        let count = be32(icc, 128)? as usize;
        let mut tags = Vec::new();
        for n in 0..count.min(100) {
            let at = 132 + 12 * n;
            let (sig, offset, len) = (icc.get(at..at + 4)?, be32(icc, at + 4)? as usize, be32(icc, at + 8)? as usize);
            tags.push((sig, icc.get(offset..offset.checked_add(len)?)?));
        }
        let tag = |sig: &[u8]| tags.iter().find(|(s, _)| *s == sig).map(|&(_, body)| body);
        if space == b"GRAY" {
            let curve = curve(tag(b"kTRC")?)?.sampled();
            return Some(Profile { matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], curves: [curve; 3] });
        }
        if space != b"RGB " {
            return None;
        }
        let mut to_xyz = [[0.0; 3]; 3];
        for (j, sig) in [b"rXYZ", b"gXYZ", b"bXYZ"].into_iter().enumerate() {
            let body = tag(sig)?;
            if body.get(..4)? != b"XYZ " {
                return None;
            }
            for (i, row) in to_xyz.iter_mut().enumerate() {
                row[j] = fixed(body, 8 + 4 * i)?;
            }
        }
        let curves = [curve(tag(b"rTRC")?)?.sampled(), curve(tag(b"gTRC")?)?.sampled(), curve(tag(b"bTRC")?)?.sampled()];
        Self::new(&to_xyz, curves)
    }

    /// A profile from PNG's gAMA and cHRM: the stored values are linear
    /// light raised to `gamma`; `chromaticities` are white, red, green and
    /// blue, each x and y, sRGB's when not given.
    pub(crate) fn from_chromaticities(gamma: f64, chromaticities: Option<[f64; 8]>) -> Option<Profile> {
        if !(gamma.is_finite() && gamma > 0.01 && gamma < 100.0) {
            return None;
        }
        let to_xyz = match chromaticities {
            Some(c) => colorants(c)?,
            None => *srgb(),
        };
        let curve = Curve::Gamma(1.0 / gamma).sampled();
        Self::new(&to_xyz, [curve; 3])
    }

    fn new(to_xyz: &Matrix, curves: [[f32; 256]; 3]) -> Option<Profile> {
        let m = multiply(&invert(srgb())?, to_xyz);
        if m.iter().flatten().any(|v| !v.is_finite()) {
            return None;
        }
        Some(Profile { matrix: m.map(|row| row.map(|v| v as f32)), curves })
    }

    /// Whether the conversion changes nothing: sRGB itself, or near enough.
    pub(crate) fn is_srgb(&self) -> bool {
        let identity = self.matrix.iter().enumerate().all(|(i, row)| row.iter().enumerate().all(|(j, &v)| (v - (i == j) as u8 as f32).abs() < 0.002));
        let table = encode_table();
        identity && self.curves.iter().all(|c| c.iter().enumerate().all(|(i, &l)| table[index(l)] as usize == i))
    }

    /// Turns BGRA pixels from the profile's colours into sRGB's.
    pub(crate) fn convert(&self, bgra: &mut [u8]) {
        let table = encode_table();
        let m = self.matrix;
        let [cr, cg, cb] = &self.curves;
        for px in bgra.as_chunks_mut::<4>().0 {
            let (r, g, b) = (cr[px[2] as usize], cg[px[1] as usize], cb[px[0] as usize]);
            px[2] = table[index(m[0][0] * r + m[0][1] * g + m[0][2] * b)];
            px[1] = table[index(m[1][0] * r + m[1][1] * g + m[1][2] * b)];
            px[0] = table[index(m[2][0] * r + m[2][1] * g + m[2][2] * b)];
        }
    }
}

#[inline(always)]
fn index(linear: f32) -> usize {
    (linear.clamp(0.0, 1.0) * (ENCODE - 1) as f32 + 0.5) as usize
}

/// A `curv` or `para` tag.
fn curve(body: &[u8]) -> Option<Curve> {
    match body.get(..4)? {
        b"curv" => {
            let n = be32(body, 8)? as usize;
            match n {
                0 => Some(Curve::Gamma(1.0)),
                1 => Some(Curve::Gamma(u16::from_be_bytes([*body.get(12)?, *body.get(13)?]) as f64 / 256.0)),
                _ => {
                    let table = body.get(12..12 + 2 * n)?;
                    Some(Curve::Table(table.as_chunks::<2>().0.iter().map(|b| u16::from_be_bytes(*b)).collect()))
                }
            }
        }
        b"para" => {
            let kind = u16::from_be_bytes([*body.get(8)?, *body.get(9)?]);
            let count = [1, 3, 4, 5, 7].get(kind as usize)?;
            let mut p = [0.0; 7];
            for (i, v) in p.iter_mut().enumerate().take(*count) {
                *v = fixed(body, 12 + 4 * i)?;
            }
            if kind != 0 && p[1] == 0.0 {
                return None;
            }
            Some(Curve::Parametric(kind, p))
        }
        _ => None,
    }
}

/// Converts BGRA pixels from the colours of an ICC profile to sRGB, when
/// the profile is one this module reads; others are left as they are.
pub(crate) fn to_srgb(icc: &[u8], bgra: &mut [u8]) {
    if let Some(profile) = Profile::parse(icc)
        && !profile.is_srgb()
    {
        profile.convert(bgra);
    }
}

/// An ICC profile of colorants and curves, for tests and for sRGB itself.
#[cfg(test)]
pub(crate) fn build(space: &[u8; 4], colorants: Option<Matrix>, curve: &[u8]) -> Vec<u8> {
    let xyz = |v: [f64; 3]| -> Vec<u8> {
        let mut body = b"XYZ \0\0\0\0".to_vec();
        for c in v {
            body.extend_from_slice(&((c * 65536.0).round() as i32).to_be_bytes());
        }
        body
    };
    // A version 2 description, then the copyright, which colour engines want.
    let mut desc = b"desc\0\0\0\0\0\0\0\x05test\0".to_vec();
    desc.extend_from_slice(&[0; 8 + 3 + 67]);
    let mut tags: Vec<(&[u8; 4], Vec<u8>)> = vec![(b"desc", desc), (b"cprt", b"text\0\0\0\0none\0".to_vec()), (b"wtpt", xyz(D50))];
    if let Some(m) = colorants {
        for (j, sig) in [b"rXYZ", b"gXYZ", b"bXYZ"].into_iter().enumerate() {
            let mut body = b"XYZ \0\0\0\0".to_vec();
            for row in &m {
                body.extend_from_slice(&((row[j] * 65536.0).round() as i32).to_be_bytes());
            }
            tags.push((sig, body));
        }
        for sig in [b"rTRC", b"gTRC", b"bTRC"] {
            tags.push((sig, curve.to_vec()));
        }
    } else {
        tags.push((b"kTRC", curve.to_vec()));
    }
    let mut out = vec![0u8; 128];
    out[8..12].copy_from_slice(&[2, 0x10, 0, 0]);
    out[12..16].copy_from_slice(b"mntr");
    out[16..20].copy_from_slice(space);
    out[20..24].copy_from_slice(b"XYZ ");
    out[36..40].copy_from_slice(b"acsp");
    for (i, c) in D50.iter().enumerate() {
        out[68 + 4 * i..72 + 4 * i].copy_from_slice(&((c * 65536.0).round() as i32).to_be_bytes());
    }
    out.extend_from_slice(&(tags.len() as u32).to_be_bytes());
    let mut offset = 128 + 4 + 12 * tags.len();
    let mut bodies = Vec::new();
    for (sig, body) in &tags {
        out.extend_from_slice(*sig);
        out.extend_from_slice(&(offset as u32).to_be_bytes());
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        bodies.extend_from_slice(body);
        bodies.resize(bodies.len().next_multiple_of(4), 0);
        offset = 128 + 4 + 12 * tags.len() + bodies.len();
    }
    out.extend_from_slice(&bodies);
    let size = out.len() as u32;
    out[..4].copy_from_slice(&size.to_be_bytes());
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A `curv` of one gamma.
    pub(crate) fn gamma_curve(g: f64) -> Vec<u8> {
        let mut c = b"curv\0\0\0\0\0\0\0\x01".to_vec();
        c.extend_from_slice(&((g * 256.0).round() as u16).to_be_bytes());
        c
    }

    /// sRGB's curve as a `para` of type 3.
    pub(crate) fn srgb_curve() -> Vec<u8> {
        let mut c = b"para\0\0\0\0\0\x03\0\0".to_vec();
        for v in [2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045] {
            c.extend_from_slice(&((v * 65536.0f64).round() as i32).to_be_bytes());
        }
        c
    }

    /// Adobe RGB (1998)'s colorants.
    pub(crate) fn adobe_rgb() -> Matrix {
        colorants([0.3127, 0.3290, 0.64, 0.33, 0.21, 0.71, 0.15, 0.06]).unwrap()
    }

    #[test]
    fn srgb_is_left_alone() {
        let profile = Profile::parse(&build(b"RGB ", Some(*srgb()), &srgb_curve())).unwrap();
        assert!(profile.is_srgb());
        // The colorants of sRGB's own profile, rounded as profiles store them.
        let stored = [[0.4361, 0.3851, 0.1431], [0.2225, 0.7169, 0.0606], [0.0139, 0.0971, 0.7141]];
        for (row, want) in srgb().iter().zip(stored) {
            for (v, w) in row.iter().zip(want) {
                assert!((v - w).abs() < 0.0003, "{v} {w}");
            }
        }
        assert!(Profile::from_chromaticities(1.0 / 2.2, None).is_some_and(|p| !p.is_srgb()));
    }

    #[test]
    fn wide_gamut_colours_come_into_srgb() {
        let profile = Profile::parse(&build(b"RGB ", Some(adobe_rgb()), &gamma_curve(2.2))).unwrap();
        assert!(!profile.is_srgb());
        // Grey stays grey; Adobe's pure green is outside sRGB and clips.
        let mut px = [128, 128, 128, 255, 0, 255, 0, 255, 0, 0, 128, 7];
        profile.convert(&mut px);
        assert!(px[..3].iter().all(|&v| (v as i32 - 128).abs() <= 2), "{px:?}");
        assert_eq!([px[4], px[5], px[6]], [0, 255, 0]);
        // Adobe's red is sRGB's, 1.4 times as bright: 128 is about 150 in sRGB.
        assert_eq!([px[8], px[9]], [0, 0]);
        assert!((px[10] as i32 - 150).abs() <= 2, "{px:?}");
        assert_eq!(px[11], 7);
    }

    #[test]
    fn grey_and_parametric_curves() {
        let profile = Profile::parse(&build(b"GRAY", None, &gamma_curve(1.0))).unwrap();
        let mut px = [0, 50, 255, 255];
        profile.convert(&mut px);
        // Linear 50/255 is about 122 in sRGB.
        assert_eq!(px[0], 0);
        assert!((px[1] as i32 - 122).abs() <= 1, "{px:?}");
        assert_eq!(px[2], 255);
        let para = curve(&srgb_curve()).unwrap();
        for i in 0..=255 {
            assert!((para.at(i as f64 / 255.0) - srgb_linear(i as f64 / 255.0)).abs() < 1e-4);
        }
    }

    #[test]
    fn broken_profiles_are_refused() {
        let good = build(b"RGB ", Some(adobe_rgb()), &gamma_curve(2.2));
        // The last two bytes are padding.
        for cut in 0..good.len() - 2 {
            let mut bad = good[..cut].to_vec();
            if bad.len() >= 4 {
                bad[..4].copy_from_slice(&(good.len() as u32).to_be_bytes());
            }
            assert!(Profile::parse(&bad).is_none(), "{cut}");
        }
        for i in 0..good.len() {
            let mut bad = good.clone();
            bad[i] ^= 0xa5;
            let _ = Profile::parse(&bad).map(|p| p.convert(&mut [1, 2, 3, 4]));
        }
        assert!(Profile::parse(&build(b"CMYK", None, &gamma_curve(1.0))).is_none());
    }
}
