//! Decoded picture hash SEI messages (D.2.20, D.3.19) and checking pictures
//! against them: MD5, CRC or checksum of each plane.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use super::picture::Picture;
use crate::bitstream::{nal_units, rbsp};

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Digest {
    Md5(Vec<[u8; 16]>),
    Crc(Vec<u16>),
    Checksum(Vec<u32>),
}

/// How the pictures compared.
#[derive(Default)]
pub(super) struct Results {
    pub matched: AtomicUsize,
    pub failed: AtomicUsize,
    /// Pictures without a hash.
    pub unchecked: AtomicUsize,
    pub first_failure: std::sync::Mutex<Option<u32>>,
}

/// The hash a picture should have.
pub(super) struct Expected {
    pub digests: Vec<Digest>,
    pub results: Arc<Results>,
    /// The picture to check when the job decodes only one of its colour
    /// planes, once all of them are final.
    pub whole: Option<Arc<Picture>>,
}

impl Expected {
    pub fn check(&self, pic: &Picture, depth_y: u32, depth_c: u32) {
        let pic = match &self.whole {
            Some(whole) => {
                whole.wait_all();
                whole
            }
            None => pic,
        };
        let Some(want) = self.digests.first() else {
            self.results.unchecked.fetch_add(1, Ordering::Relaxed);
            return;
        };
        let got = digest(pic, depth_y, depth_c, want);
        if &got == want {
            self.results.matched.fetch_add(1, Ordering::Relaxed);
        } else {
            self.results.failed.fetch_add(1, Ordering::Relaxed);
            let mut first = self.results.first_failure.lock().unwrap();
            first.get_or_insert(pic.id);
        }
    }
}

/// The picture hashes of the SEI messages in an access unit.
pub(super) fn find(data: &[u8]) -> Vec<Digest> {
    let mut out = Vec::new();
    for nal in nal_units(data) {
        let kind = (nal[0] >> 1) & 0x3f;
        if kind != 39 && kind != 40 {
            continue;
        }
        let payload = rbsp(&nal[2..]);
        let mut at = 0;
        while at + 2 <= payload.len() && payload[at] != 0x80 {
            let mut kind = 0usize;
            while at < payload.len() && payload[at] == 0xff {
                kind += 255;
                at += 1;
            }
            kind += *payload.get(at).unwrap_or(&0) as usize;
            at += 1;
            let mut size = 0usize;
            while at < payload.len() && payload[at] == 0xff {
                size += 255;
                at += 1;
            }
            size += *payload.get(at).unwrap_or(&0) as usize;
            at += 1;
            let Some(body) = payload.get(at..at + size) else { break };
            if kind == 132 && !body.is_empty() {
                let planes = (body.len() - 1) / match body[0] {
                    0 => 16,
                    1 => 2,
                    _ => 4,
                };
                let planes = planes.min(3);
                let rest = &body[1..];
                out.push(match body[0] {
                    0 => Digest::Md5((0..planes).map(|i| rest[i * 16..i * 16 + 16].try_into().unwrap()).collect()),
                    1 => Digest::Crc((0..planes).map(|i| u16::from_be_bytes([rest[i * 2], rest[i * 2 + 1]])).collect()),
                    _ => Digest::Checksum((0..planes).map(|i| u32::from_be_bytes(rest[i * 4..i * 4 + 4].try_into().unwrap())).collect()),
                });
            }
            at += size;
        }
    }
    out
}

/// The digest of the kind of `want` over the decoded picture.
fn digest(pic: &Picture, depth_y: u32, depth_c: u32, want: &Digest) -> Digest {
    let mut planes: Vec<(&[u16], usize, usize, u32)> = vec![(pic.luma_rows(), pic.width, pic.height, depth_y)];
    let (chroma, cw, ch, [cb, cr]) = pic.shown_chroma();
    if chroma.planes {
        planes.push((cb, cw, ch, depth_c));
        planes.push((cr, cw, ch, depth_c));
    }
    let bytes = |(data, w, h, depth): (&[u16], usize, usize, u32)| -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h * 2);
        for &v in &data[..w * h] {
            out.push(v as u8);
            if depth > 8 {
                out.push((v >> 8) as u8);
            }
        }
        out
    };
    match want {
        Digest::Md5(_) => Digest::Md5(planes.into_iter().map(|p| md5(&bytes(p))).collect()),
        Digest::Crc(_) => Digest::Crc(
            planes
                .into_iter()
                .map(|p| {
                    let data = bytes(p);
                    let mut crc = 0xffffu32;
                    for bit in 0..(data.len() + 2) * 8 {
                        let byte = data.get(bit >> 3).copied().unwrap_or(0);
                        let msb = (crc >> 15) & 1;
                        let v = ((byte >> (7 - (bit & 7))) & 1) as u32;
                        crc = (((crc << 1) + v) & 0xffff) ^ (msb * 0x1021);
                    }
                    crc as u16
                })
                .collect(),
        ),
        Digest::Checksum(_) => Digest::Checksum(
            planes
                .into_iter()
                .map(|(data, w, h, depth)| {
                    let mut sum = 0u32;
                    for y in 0..h {
                        for x in 0..w {
                            let mask = ((x & 0xff) ^ (y & 0xff) ^ (x >> 8) ^ (y >> 8)) as u32;
                            let v = data[y * w + x] as u32;
                            sum = sum.wrapping_add((v & 0xff) ^ mask);
                            if depth > 8 {
                                sum = sum.wrapping_add((v >> 8) ^ mask);
                            }
                        }
                    }
                    sum
                })
                .collect(),
        ),
    }
}

/// MD5 (RFC 1321).
pub(super) fn md5(data: &[u8]) -> [u8; 16] {
    let s: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23,
        4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    let k: Vec<u32> = (0..64).map(|i| ((i as f64 + 1.0).sin().abs() * 4294967296.0) as u32).collect();
    let mut h = [0x67452301u32, 0xefcdab89, 0x98badcfe, 0x10325476];
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&((data.len() as u64).wrapping_mul(8)).to_le_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let m: Vec<u32> = chunk.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
        let [mut a, mut b, mut c, mut d] = h;
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((b & c) | (!b & d), i),
                1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), (7 * i) % 16),
            };
            let f = f.wrapping_add(a).wrapping_add(k[i]).wrapping_add(m[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(f.rotate_left(s[i]));
        }
        h = [h[0].wrapping_add(a), h[1].wrapping_add(b), h[2].wrapping_add(c), h[3].wrapping_add(d)];
    }
    let mut out = [0u8; 16];
    for (o, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(h) {
        o.copy_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn hashes_like_rfc_1321() {
        let hex = |d: [u8; 16]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(hex(super::md5(b"")), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(hex(super::md5(b"The quick brown fox jumps over the lazy dog")), "9e107d9d372bb6826bd81d3542a419d6");
    }
}
