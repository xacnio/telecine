//! zlib streams (RFC 1950) around deflate data (RFC 1951), and the Adler-32
//! and CRC-32 checksums PNG and zlib use. Inflating in `inflate`,
//! deflating in `deflate`.

mod deflate;
mod inflate;

pub(crate) use deflate::deflate;
pub(crate) use inflate::inflate;
use inflate::{inflate_into, TOO_LONG};

use crate::error::{Error, Result};

/// The Adler-32 of `data`, continuing from `adler` (1 to start).
pub(crate) fn adler32(adler: u32, data: &[u8]) -> u32 {
    // The most bytes summed before the sums must be reduced, as zlib has it.
    const RUN: usize = 5552;
    let (mut a, mut b) = (adler & 0xffff, adler >> 16);
    for chunk in data.chunks(RUN) {
        for &byte in chunk {
            a += byte as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    b << 16 | a
}

/// CRC-32 tables for eight bytes at a time.
const CRC: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut i = 0;
    while i < 256 {
        let mut j = 1;
        while j < 8 {
            t[j][i] = (t[j - 1][i] >> 8) ^ t[0][(t[j - 1][i] & 0xff) as usize];
            j += 1;
        }
        i += 1;
    }
    t
};

/// The CRC-32 of `data`, continuing from `crc` (0 to start).
pub(crate) fn crc32(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    let (chunks, rest) = data.as_chunks::<8>();
    for ch in chunks {
        let lo = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) ^ c;
        let hi = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
        c = CRC[7][(lo & 0xff) as usize]
            ^ CRC[6][(lo >> 8 & 0xff) as usize]
            ^ CRC[5][(lo >> 16 & 0xff) as usize]
            ^ CRC[4][(lo >> 24) as usize]
            ^ CRC[3][(hi & 0xff) as usize]
            ^ CRC[2][(hi >> 8 & 0xff) as usize]
            ^ CRC[1][(hi >> 16 & 0xff) as usize]
            ^ CRC[0][(hi >> 24) as usize];
    }
    for &b in rest {
        c = CRC[0][((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

fn broken(why: &str) -> Error {
    Error::Unsupported(format!("broken compressed data: {why}"))
}

/// The deflate data in a zlib stream, after checking its header.
fn body(data: &[u8]) -> Result<&[u8]> {
    let [cmf, flg, ..] = *data else { return Err(broken("no zlib header")) };
    if cmf & 0x0f != 8 || cmf >> 4 > 7 || !(cmf as u16 * 256 + flg as u16).is_multiple_of(31) {
        return Err(broken("not a zlib stream"));
    }
    if flg & 0x20 != 0 {
        return Err(broken("a preset dictionary"));
    }
    Ok(&data[2..])
}

/// The first `size` bytes of a zlib stream: more is left out, less is an error.
pub(crate) fn decompress_filling(data: &[u8], size: usize) -> Result<Vec<u8>> {
    let deflated = body(data)?;
    let mut out = Vec::with_capacity(size.min(deflated.len().saturating_mul(8)).min(1 << 26));
    match inflate_into(deflated, &mut out, size) {
        Ok(_) if out.len() < size => Err(broken("less data than expected")),
        Ok(used) => {
            check(&data[2 + used..], &out)?;
            Ok(out)
        }
        Err(TOO_LONG) => Ok(out),
        Err(why) => Err(broken(why)),
    }
}

/// The data of a zlib stream, at most `limit` bytes of it.
pub(crate) fn decompress(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    let deflated = body(data)?;
    let (out, used) = inflate(deflated, limit).map_err(broken)?;
    check(&data[2 + used..], &out)?;
    Ok(out)
}

/// Checks the Adler-32 after the deflate data, when it is there: a stream
/// cut off after its last block still gives all its data.
fn check(rest: &[u8], out: &[u8]) -> Result<()> {
    match rest.get(..4) {
        Some(sum) if u32::from_be_bytes([sum[0], sum[1], sum[2], sum[3]]) != adler32(1, out) => Err(broken("the checksum doesn't match")),
        _ => Ok(()),
    }
}

/// `data` as a zlib stream at `level` from 0 (stored) to 9 (smallest).
pub(crate) fn compress(data: &[u8], level: u8) -> Vec<u8> {
    let flevel: u16 = match level {
        0..=1 => 0,
        2..=5 => 1,
        6 => 2,
        _ => 3,
    };
    let header = 0x7800 | flevel << 6;
    let header = header + (31 - header % 31) % 31;
    let mut out = header.to_be_bytes().to_vec();
    out.extend_from_slice(&deflate(data, level));
    out.extend_from_slice(&adler32(1, data).to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bytes from a small xorshift generator.
    pub(super) fn noise(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as u8
            })
            .collect()
    }

    /// Text-like data: words from a small set, with runs and repeats.
    pub(super) fn structured(n: usize) -> Vec<u8> {
        let words: [&[u8]; 8] = [b"the ", b"picture ", b"zlib ", b"\0\0\0\0\0\0", b"aaaaaaaaaaaaaaaaaaaa", b"deflate, ", b"0123456789", b"\n"];
        let pick = noise(n, 7);
        let mut out = Vec::with_capacity(n + 32);
        let mut i = 0;
        while out.len() < n {
            out.extend_from_slice(words[(pick[i % n] % 8) as usize]);
            i += 1;
        }
        out.truncate(n);
        out
    }

    #[test]
    fn checksums() {
        assert_eq!(crc32(0, b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(crc32(0, b"1234"), b"56789"), 0xcbf4_3926);
        assert_eq!(crc32(0, b""), 0);
        assert_eq!(adler32(1, b"Wikipedia"), 0x11e6_0398);
        let long = noise(100_000, 3);
        assert_eq!(adler32(adler32(1, &long[..777]), &long[777..]), adler32(1, &long));
        let slow = long.iter().fold(!0u32, |c, &b| {
            let mut c = c ^ b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            c
        });
        assert_eq!(crc32(0, &long), !slow);
    }

    #[test]
    fn round_trips_at_every_level() {
        let inputs = [Vec::new(), vec![7], noise(70_000, 1), structured(200_000), vec![0; 100_000], noise(300, 9).repeat(400)];
        for data in &inputs {
            for level in 0..=9 {
                let packed = compress(data, level);
                assert_eq!(&decompress(&packed, data.len()).unwrap(), data, "level {level}, {} bytes", data.len());
            }
        }
        // Repeats compress; noise doesn't grow much.
        assert!(compress(&structured(200_000), 6).len() < 40_000);
        assert!(compress(&noise(70_000, 1), 6).len() < 70_000 + 100);
    }

    #[test]
    fn stops_at_the_limit_and_on_broken_streams() {
        let data = structured(50_000);
        let packed = compress(&data, 6);
        assert!(decompress(&packed, data.len() - 1).is_err());
        assert_eq!(decompress_filling(&packed, 1000).unwrap(), data[..1000]);
        assert_eq!(decompress_filling(&packed, data.len()).unwrap(), data);
        assert!(decompress_filling(&packed, data.len() + 1).is_err());
        let stored = compress(&data, 0);
        assert_eq!(decompress_filling(&stored, 40_000).unwrap(), data[..40_000]);
        for cut in [0, 1, 2, 3, 10, packed.len() / 2, packed.len() - 5] {
            assert!(decompress(&packed[..cut], data.len()).is_err(), "cut at {cut}");
        }
        let mut bad = packed.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        assert!(decompress(&bad, data.len()).is_err());
        // Flipped bits fail or give something else, never panic.
        let flips = noise(4000, 5);
        for k in 0..2000 {
            let mut bad = packed.clone();
            let at = (flips[2 * k] as usize * 256 + flips[2 * k + 1] as usize) % bad.len();
            bad[at] ^= 1 << (k % 8);
            let _ = decompress(&bad, data.len());
        }
        // Noise as a stream, and a huge limit, end quickly.
        for seed in 1..200 {
            let mut junk = noise(64 + seed as usize, seed);
            junk[0] = 0x78;
            junk[1] = 0x9c;
            let _ = decompress(&junk, usize::MAX);
        }
    }
}
