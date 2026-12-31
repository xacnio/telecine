//! The compressed ICC profile stream, and reading the matrix and curves of
//! simple RGB and grey profiles.
//!
//! The stream layout (contexts, header prediction, tag and data commands)
//! follows jxl-oxide, MIT/Apache-2.0, and libjxl, Copyright (c) the JPEG XL
//! Project Authors, BSD-3-Clause.

use super::bits::Bits;
use super::entropy::{Code, Reader};
use super::{bad, Res};

/// Largest profile taken.
const MAX_SIZE: u64 = 1 << 24;

fn context(idx: usize, b1: u8, b2: u8) -> usize {
    if idx <= 128 {
        return 0;
    }
    let p1 = match b1 {
        b'a'..=b'z' | b'A'..=b'Z' => 0,
        b'0'..=b'9' | b'.' | b',' => 1,
        0..=1 => 2 + b1 as usize,
        2..=15 => 4,
        241..=254 => 5,
        255 => 6,
        _ => 7,
    };
    let p2 = match b2 {
        b'a'..=b'z' | b'A'..=b'Z' => 0,
        b'0'..=b'9' | b'.' | b',' => 1,
        0..=15 => 2,
        241..=255 => 3,
        _ => 4,
    };
    1 + p1 + 8 * p2
}

/// Reads the entropy-coded profile stream from the codestream header.
pub(crate) fn read(br: &mut Bits) -> Res<Vec<u8>> {
    let size = br.u64();
    if size > MAX_SIZE {
        return Err(bad("an ICC profile too large"));
    }
    let code = Code::read(br, 41)?;
    let mut r = Reader::new(&code, br);
    let mut out = Vec::with_capacity(size.min(1 << 16) as usize);
    let (mut b1, mut b2) = (0u8, 0u8);
    for idx in 0..size as usize {
        let v = r.read(br, context(idx, b1, b2));
        if v >= 256 {
            return Err(bad("an ICC byte out of range"));
        }
        out.push(v as u8);
        b2 = b1;
        b1 = v as u8;
        if idx & 4095 == 0 {
            br.check()?;
        }
    }
    br.check()?;
    r.finish()?;
    Ok(out)
}

struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn byte(&mut self) -> Option<u8> {
        let b = *self.data.get(self.at)?;
        self.at += 1;
        Some(b)
    }

    fn varint(&mut self) -> Res<u64> {
        let mut v = 0u64;
        let mut shift = 0;
        while shift < 63 {
            let b = self.byte().ok_or_else(|| bad("a cut ICC stream"))?;
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        Ok(v)
    }
}

fn predict_header(idx: usize, size: u32, header: &[u8]) -> u8 {
    match idx {
        0..=3 => size.to_be_bytes()[idx],
        8 => 4,
        12..=23 => b"mntrRGB XYZ "[idx - 12],
        36..=39 => b"acsp"[idx - 36],
        41 | 42 if header[40] == b'A' => b'P',
        43 if header[40] == b'A' => b'L',
        41 if header[40] == b'M' => b'S',
        42 if header[40] == b'M' => b'F',
        43 if header[40] == b'M' => b'T',
        42 if header[40] == b'S' && header[41] == b'G' => b'I',
        43 if header[40] == b'S' && header[41] == b'G' => b' ',
        42 if header[40] == b'S' && header[41] == b'U' => b'N',
        43 if header[40] == b'S' && header[41] == b'U' => b'W',
        70 => 246,
        71 => 214,
        73 => 1,
        78 => 211,
        79 => 45,
        80..=83 => header[4 + idx - 80],
        _ => 0,
    }
}

fn shuffle2(bytes: &[u8]) -> Vec<u8> {
    let len = bytes.len();
    let mut out = Vec::with_capacity(len);
    let height = len / 2;
    let odd = len % 2;
    for i in 0..height {
        out.push(bytes[i]);
        out.push(bytes[i + height + odd]);
    }
    if odd != 0 {
        out.push(bytes[height]);
    }
    out
}

fn shuffle4(bytes: &[u8]) -> Vec<u8> {
    let len = bytes.len();
    let mut out = Vec::with_capacity(len);
    let step = len / 4;
    let wide = len % 4;
    for i in 0..step {
        let mut base = i;
        for _ in 0..wide {
            out.push(bytes[base]);
            base += step + 1;
        }
        for _ in wide..4 {
            out.push(bytes[base]);
            base += step;
        }
    }
    for i in 1..=wide {
        out.push(bytes[(step + 1) * i - 1]);
    }
    out
}

fn take<'a>(data: &mut &'a [u8], n: usize) -> Res<&'a [u8]> {
    if n > data.len() {
        return Err(bad("a cut ICC stream"));
    }
    let (a, b) = data.split_at(n);
    *data = b;
    Ok(a)
}

/// Rebuilds the profile from the decoded stream.
pub(crate) fn unpack(stream: &[u8]) -> Res<Vec<u8>> {
    const TAGS: [&[u8; 4]; 19] = [
        b"rTRC", b"rXYZ", b"cprt", b"wtpt", b"bkpt", b"rXYZ", b"gXYZ", b"bXYZ", b"kXYZ", b"rTRC", b"gTRC", b"bTRC",
        b"kTRC", b"chad", b"desc", b"chrm", b"dmnd", b"dmdd", b"lumi",
    ];
    const DATA: [&[u8; 4]; 8] = [b"XYZ ", b"desc", b"text", b"mluc", b"para", b"curv", b"sf32", b"gbd "];

    let mut head = Cursor { data: stream, at: 0 };
    let size = head.varint()?;
    let commands_size = head.varint()?;
    if size > MAX_SIZE || head.at as u64 + commands_size > stream.len() as u64 {
        return Err(bad("an ICC stream with wrong sizes"));
    }
    let (commands, data) = stream[head.at..].split_at(commands_size as usize);
    let mut data = data;
    let header_size = size.min(128) as usize;
    let header = take(&mut data, header_size)?;
    let mut cmd = Cursor { data: commands, at: 0 };
    let mut out = Vec::with_capacity(size as usize);
    for (i, &e) in header.iter().enumerate() {
        out.push(predict_header(i, size as u32, header).wrapping_add(e));
    }
    if size <= 128 {
        return Ok(out);
    }

    let v = cmd.varint()?;
    if let Some(num_tags) = v.checked_sub(1) {
        if (size - 128) / 12 < num_tags {
            return Err(bad("too many ICC tags"));
        }
        let num_tags = num_tags as u32;
        out.extend_from_slice(&num_tags.to_be_bytes());
        let mut prev_start = num_tags * 12 + 128;
        let mut prev_size = 0u32;
        loop {
            let Some(command) = cmd.byte() else {
                return Ok(out);
            };
            let code = command & 63;
            let tag: &[u8] = match code {
                0 => break,
                1 => take(&mut data, 4)?,
                2..=20 => TAGS[(code - 2) as usize],
                _ => return Err(bad("an unknown ICC tag code")),
            };
            let start = if command & 64 == 0 {
                prev_start.wrapping_add(prev_size)
            } else {
                cmd.varint()? as u32
            };
            let tsize = if command & 128 != 0 {
                cmd.varint()? as u32
            } else if matches!(tag, b"rXYZ" | b"gXYZ" | b"bXYZ" | b"kXYZ" | b"wtpt" | b"bkpt" | b"lumi") {
                20
            } else {
                prev_size
            };
            if start as u64 + tsize as u64 > size {
                return Err(bad("an ICC tag past the end"));
            }
            prev_start = start;
            prev_size = tsize;
            let mut entry = |t: &[u8], s: u32| {
                out.extend_from_slice(t);
                out.extend_from_slice(&s.to_be_bytes());
                out.extend_from_slice(&tsize.to_be_bytes());
            };
            entry(tag, start);
            if code == 2 {
                entry(b"gTRC", start);
                entry(b"bTRC", start);
            } else if code == 3 {
                entry(b"gXYZ", start.wrapping_add(tsize));
                entry(b"bXYZ", start.wrapping_add(tsize.wrapping_mul(2)));
            }
            if out.len() as u64 > size {
                return Err(bad("an ICC profile longer than given"));
            }
        }
    }

    while let Some(command) = cmd.byte() {
        match command {
            1 => {
                let n = cmd.varint()? as usize;
                out.extend_from_slice(take(&mut data, n)?);
            }
            2 | 3 => {
                let n = cmd.varint()? as usize;
                let bytes = take(&mut data, n)?;
                out.extend_from_slice(&if command == 2 { shuffle2(bytes) } else { shuffle4(bytes) });
            }
            4 => {
                let flags = cmd.byte().ok_or_else(|| bad("a cut ICC stream"))?;
                let width = ((flags & 3) + 1) as usize;
                let order = ((flags >> 2) & 3) as usize;
                if width == 3 || order == 3 {
                    return Err(bad("a broken ICC prediction"));
                }
                let stride = if flags & 16 == 0 {
                    width
                } else {
                    let s = cmd.varint()?;
                    if s < width as u64 || s > size {
                        return Err(bad("a broken ICC stride"));
                    }
                    s as usize
                };
                if stride * 4 >= out.len() {
                    return Err(bad("a broken ICC stride"));
                }
                let n = cmd.varint()? as usize;
                let raw = take(&mut data, n)?;
                let shuffled;
                let bytes = match width {
                    1 => raw,
                    2 => {
                        shuffled = shuffle2(raw);
                        &shuffled[..]
                    }
                    _ => {
                        shuffled = shuffle4(raw);
                        &shuffled[..]
                    }
                };
                for i in (0..n).step_by(width) {
                    let mut prev = [0u32; 3];
                    for (j, p) in prev[..=order].iter_mut().enumerate() {
                        let off = out.len() - stride * (j + 1);
                        let mut b = [0u8; 4];
                        b[4 - width..].copy_from_slice(&out[off..off + width]);
                        *p = u32::from_be_bytes(b);
                    }
                    let p = match order {
                        0 => prev[0],
                        1 => prev[0].wrapping_mul(2).wrapping_sub(prev[1]),
                        _ => prev[0].wrapping_sub(prev[1]).wrapping_mul(3).wrapping_add(prev[2]),
                    };
                    for j in 0..width.min(n - i) {
                        out.push((bytes[i + j] as u32).wrapping_add(p >> (8 * (width - 1 - j))) as u8);
                    }
                }
            }
            10 => {
                out.extend_from_slice(b"XYZ \0\0\0\0");
                out.extend_from_slice(take(&mut data, 12)?);
            }
            16..=23 => {
                out.extend_from_slice(DATA[command as usize - 16]);
                out.extend_from_slice(&[0; 4]);
            }
            _ => return Err(bad("an unknown ICC command")),
        }
        if out.len() as u64 > size {
            return Err(bad("an ICC profile longer than given"));
        }
    }
    if out.len() as u64 != size {
        return Err(bad("an ICC profile of the wrong size"));
    }
    Ok(out)
}

/// A tone curve from a profile.
#[derive(Clone, Debug)]
pub(crate) enum Curve {
    Gamma(f32),
    Table(Vec<f32>),
    /// Parametric: g, a, b, c, d, e, f.
    Param([f32; 7]),
}

impl Curve {
    /// Encoded value to linear.
    pub(crate) fn apply(&self, v: f32) -> f32 {
        match self {
            Curve::Gamma(g) => v.max(0.0).powf(*g),
            Curve::Table(t) => {
                let x = v.clamp(0.0, 1.0) * (t.len() - 1) as f32;
                let i = (x as usize).min(t.len() - 2);
                let f = x - i as f32;
                t[i] + (t[i + 1] - t[i]) * f
            }
            Curve::Param([g, a, b, c, d, e, f]) => {
                let v = v.max(0.0);
                if v >= *d { (a * v + b).max(0.0).powf(*g) + e } else { c * v + f }
            }
        }
    }
}

/// What of a profile is used to convert to sRGB.
#[derive(Clone, Debug)]
pub(crate) enum Profile {
    /// Linear RGB to XYZ (D50) and a curve per channel.
    Rgb { matrix: [[f32; 3]; 3], curves: [Curve; 3] },
    Grey(Curve),
}

fn be32(p: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(p.get(at..at + 4)?.try_into().ok()?))
}

fn s15(p: &[u8], at: usize) -> Option<f32> {
    Some(be32(p, at)? as i32 as f32 / 65536.0)
}

fn tag<'a>(p: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    let n = be32(p, 128)? as usize;
    for i in 0..n.min(1000) {
        let e = 132 + 12 * i;
        if p.get(e..e + 4)? == name {
            let start = be32(p, e + 4)? as usize;
            let len = be32(p, e + 8)? as usize;
            return p.get(start..start.checked_add(len)?);
        }
    }
    None
}

fn read_xyz(p: &[u8], name: &[u8; 4]) -> Option<[f32; 3]> {
    let t = tag(p, name)?;
    if t.get(0..4)? != b"XYZ " {
        return None;
    }
    Some([s15(t, 8)?, s15(t, 12)?, s15(t, 16)?])
}

fn read_curve(p: &[u8], name: &[u8; 4]) -> Option<Curve> {
    let t = tag(p, name)?;
    match t.get(0..4)? {
        b"curv" => {
            let n = be32(t, 8)? as usize;
            match n {
                0 => Some(Curve::Gamma(1.0)),
                1 => Some(Curve::Gamma(u16::from_be_bytes([*t.get(12)?, *t.get(13)?]) as f32 / 256.0)),
                _ => {
                    let raw = t.get(12..12 + 2 * n)?;
                    Some(Curve::Table(
                        raw.as_chunks::<2>().0.iter().map(|&c| u16::from_be_bytes(c) as f32 / 65535.0).collect(),
                    ))
                }
            }
        }
        b"para" => {
            let kind = u16::from_be_bytes([*t.get(8)?, *t.get(9)?]);
            let count = [1, 3, 4, 5, 7].get(kind as usize).copied()?;
            let mut v = [0f32; 7];
            for (i, x) in v.iter_mut().take(count).enumerate() {
                *x = s15(t, 12 + 4 * i)?;
            }
            let [g, a, b, c, d, e, f] = v;
            // Every kind as g, a, b, c, d, e, f of the full form.
            Some(Curve::Param(match kind {
                0 => [g, 1.0, 0.0, 0.0, f32::MIN, 0.0, 0.0],
                1 => [g, a, b, 0.0, -b / a, 0.0, 0.0],
                2 => [g, a, b, 0.0, -b / a, c, c],
                3 => [g, a, b, c, d, 0.0, 0.0],
                _ => [g, a, b, c, d, e, f],
            }))
        }
        _ => None,
    }
}

/// Reads an RGB matrix/curve profile or a grey profile; `None` for anything
/// else.
pub(crate) fn parse(p: &[u8]) -> Option<Profile> {
    if p.len() < 132 {
        return None;
    }
    match p.get(16..20)? {
        b"RGB " => {
            let r = read_xyz(p, b"rXYZ")?;
            let g = read_xyz(p, b"gXYZ")?;
            let b = read_xyz(p, b"bXYZ")?;
            let matrix = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
            let curves = [read_curve(p, b"rTRC")?, read_curve(p, b"gTRC")?, read_curve(p, b"bTRC")?];
            Some(Profile::Rgb { matrix, curves })
        }
        b"GRAY" => Some(Profile::Grey(read_curve(p, b"kTRC")?)),
        _ => None,
    }
}

/// Whether the profile describes CMYK.
pub(crate) fn is_cmyk(p: &[u8]) -> bool {
    p.get(16..20) == Some(b"CMYK")
}
