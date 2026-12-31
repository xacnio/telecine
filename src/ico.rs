//! ICO and CUR files: a directory of pictures, each PNG or a BMP without
//! its file header. The largest one that decodes is taken.

use crate::error::{Error, Result};
use crate::image::Decoded;

fn broken(why: &str) -> Error {
    Error::Unsupported(format!("a broken icon file: {why}"))
}

/// Whether `data` starts like an icon or cursor file.
pub(crate) fn is_ico(data: &[u8]) -> bool {
    data.len() >= 22 && data[..2] == [0, 0] && matches!(data[2..4], [1, 0] | [2, 0]) && data[4..6] != [0, 0] && data[9] == 0
}

/// The largest picture in the icon, falling back on smaller ones when it
/// doesn't decode.
pub(crate) fn decode(data: &[u8]) -> Result<Decoded> {
    if !is_ico(data) {
        return Err(broken("no icon header"));
    }
    let count = u16::from_le_bytes([data[4], data[5]]) as usize;
    // Size, bits a pixel and where the picture is.
    let mut entries: Vec<(u32, u16, &[u8])> = (0..count)
        .filter_map(|i| {
            let e = data.get(6 + 16 * i..6 + 16 * (i + 1))?;
            let side = |b: u8| if b == 0 { 256 } else { b as u32 };
            let bits = u16::from_le_bytes([e[6], e[7]]);
            let size = u32::from_le_bytes([e[8], e[9], e[10], e[11]]) as usize;
            let offset = u32::from_le_bytes([e[12], e[13], e[14], e[15]]) as usize;
            Some((side(e[0]) * side(e[1]), bits, data.get(offset..offset.checked_add(size)?)?))
        })
        .collect();
    entries.sort_by_key(|&(area, bits, _)| std::cmp::Reverse((area, bits)));
    let mut error = broken("no pictures");
    for (_, _, body) in entries {
        let decoded = if crate::png::is_png(body) { crate::png::decode(body) } else { crate::bmp::decode_dib(body, true) };
        match decoded {
            Ok(picture) => return Ok(picture),
            Err(err) => error = err,
        }
    }
    Err(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An icon of these entries, each a size in pixels and its data.
    fn icon(entries: &[(u8, &[u8])]) -> Vec<u8> {
        let mut out = vec![0, 0, 1, 0];
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        let mut offset = 6 + 16 * entries.len();
        for &(side, body) in entries {
            out.extend_from_slice(&[side, side, 0, 0, 1, 0, 32, 0]);
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(&(offset as u32).to_le_bytes());
            offset += body.len();
        }
        for &(_, body) in entries {
            out.extend_from_slice(body);
        }
        out
    }

    fn square(side: u32, colour: [u8; 4]) -> Vec<u8> {
        crate::png::encode(side, side, &colour.repeat((side * side) as usize)).unwrap()
    }

    #[test]
    fn takes_the_largest_picture() {
        let (small, large) = (square(16, [1, 2, 3, 255]), square(48, [9, 8, 7, 128]));
        let file = icon(&[(16, &small), (48, &large)]);
        let picture = decode(&file).unwrap();
        assert_eq!((picture.width, picture.height), (48, 48));
        assert_eq!(picture.pixels[..4], [9, 8, 7, 128]);
        // A broken large one gives way to the next.
        let file = icon(&[(16, &small), (48, &large[..20])]);
        assert_eq!(decode(&file).unwrap().width, 16);
    }

    #[test]
    fn broken_icons_fail() {
        let file = icon(&[(16, &square(16, [1, 2, 3, 255]))]);
        for cut in 0..file.len() {
            assert!(decode(&file[..cut]).is_err());
        }
        assert!(!is_ico(b"\0\0\x01\0\0\0"));
    }
}
