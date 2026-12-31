//! TIFF files (TIFF 6.0): the first image of a file, read from strips or
//! tiles, uncompressed, PackBits, LZW or Deflate; written with LZW. Also
//! the reader of Exif blocks, which are laid out as TIFF. Directories here,
//! pixels in `decode`, writing in `encode`, LZW and PackBits in `lzw`.

mod decode;
mod encode;
mod lzw;

pub(crate) use decode::decode;
pub(crate) use encode::encode;

/// Whether `data` starts like a TIFF file, either byte order.
pub(crate) fn is_tiff(data: &[u8]) -> bool {
    data.starts_with(b"II*\0") || data.starts_with(b"MM\0*")
}

/// The orientation (tag 274) in the first directory of a TIFF-structured
/// block, such as an Exif block; 1 when it has none.
pub(crate) fn exif_orientation(tiff: &[u8]) -> u16 {
    let Some(file) = Tiff::new(tiff) else { return 1 };
    let Some(entries) = file.first() else { return 1 };
    match file.find(&entries, tag::ORIENTATION).and_then(|e| file.value(e)) {
        Some(o @ 1..=8) => o as u16,
        _ => 1,
    }
}

/// Tags read.
mod tag {
    pub const SUBFILE_TYPE: u16 = 254;
    pub const WIDTH: u16 = 256;
    pub const HEIGHT: u16 = 257;
    pub const BITS: u16 = 258;
    pub const COMPRESSION: u16 = 259;
    pub const PHOTOMETRIC: u16 = 262;
    pub const FILL_ORDER: u16 = 266;
    pub const STRIP_OFFSETS: u16 = 273;
    pub const ORIENTATION: u16 = 274;
    pub const SAMPLES: u16 = 277;
    pub const ROWS_PER_STRIP: u16 = 278;
    pub const STRIP_BYTES: u16 = 279;
    pub const X_RESOLUTION: u16 = 282;
    pub const Y_RESOLUTION: u16 = 283;
    pub const PLANAR: u16 = 284;
    pub const RESOLUTION_UNIT: u16 = 296;
    pub const PREDICTOR: u16 = 317;
    pub const COLORMAP: u16 = 320;
    pub const TILE_WIDTH: u16 = 322;
    pub const TILE_LENGTH: u16 = 323;
    pub const TILE_OFFSETS: u16 = 324;
    pub const TILE_BYTES: u16 = 325;
    pub const INK_SET: u16 = 332;
    pub const EXTRA_SAMPLES: u16 = 338;
    pub const SAMPLE_FORMAT: u16 = 339;
    pub const ICC: u16 = 34675;
}

/// A directory entry: its tag, field type, count and where its value lies.
#[derive(Clone, Copy)]
struct Entry {
    tag: u16,
    kind: u16,
    count: usize,
    at: usize,
}

/// Bytes of one value of a field type; 0 for types not known.
fn type_size(kind: u16) -> usize {
    match kind {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 => 8,
        _ => 0,
    }
}

/// A TIFF-structured block and its byte order.
struct Tiff<'a> {
    data: &'a [u8],
    big: bool,
}

impl<'a> Tiff<'a> {
    /// The block, if its header is a classic TIFF one.
    fn new(data: &'a [u8]) -> Option<Self> {
        let big = match data.get(..4)? {
            b"II*\0" => false,
            b"MM\0*" => true,
            _ => return None,
        };
        Some(Self { data, big })
    }

    fn u16(&self, at: usize) -> Option<u16> {
        let b = self.data.get(at..at.checked_add(2)?)?;
        Some(if self.big { u16::from_be_bytes([b[0], b[1]]) } else { u16::from_le_bytes([b[0], b[1]]) })
    }

    fn u32(&self, at: usize) -> Option<u32> {
        let b = self.data.get(at..at.checked_add(4)?)?;
        let b = [b[0], b[1], b[2], b[3]];
        Some(if self.big { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) })
    }

    /// The entries of the first directory.
    fn first(&self) -> Option<Vec<Entry>> {
        let offset = self.u32(4)? as usize;
        let count = self.u16(offset)? as usize;
        let mut entries = Vec::with_capacity(count);
        for i in 0..count {
            let e = offset + 2 + i * 12;
            let (tag, kind, n) = (self.u16(e)?, self.u16(e + 2)?, self.u32(e + 4)? as usize);
            let size = type_size(kind).checked_mul(n)?;
            let at = if size <= 4 { e + 8 } else { self.u32(e + 8)? as usize };
            // Entries whose values lie outside the block are left out.
            if type_size(kind) == 0 || at.checked_add(size).is_none_or(|end| end > self.data.len()) {
                continue;
            }
            entries.push(Entry { tag, kind, count: n, at });
        }
        Some(entries)
    }

    fn find(&self, entries: &[Entry], tag: u16) -> Option<Entry> {
        entries.iter().find(|e| e.tag == tag).copied()
    }

    /// Value `i` of an integer entry.
    fn get(&self, e: Entry, i: usize) -> Option<u32> {
        if i >= e.count {
            return None;
        }
        match e.kind {
            1 | 6 | 7 => self.data.get(e.at + i).map(|&b| b as u32),
            3 | 8 => self.u16(e.at + 2 * i).map(u32::from),
            4 | 9 | 13 => self.u32(e.at + 4 * i),
            _ => None,
        }
    }

    /// The first value of an integer entry.
    fn value(&self, e: Entry) -> Option<u32> {
        self.get(e, 0)
    }

    /// All values of an integer entry.
    fn values(&self, e: Entry) -> Option<Vec<u32>> {
        (0..e.count).map(|i| self.get(e, i)).collect()
    }

    /// The bytes of an entry.
    fn bytes(&self, e: Entry) -> &'a [u8] {
        &self.data[e.at..e.at + e.count * type_size(e.kind)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A TIFF block with one directory of SHORT entries, either byte order.
    pub(super) fn block(big: bool, entries: &[(u16, u16)]) -> Vec<u8> {
        let p16 = |v: u16| if big { v.to_be_bytes() } else { v.to_le_bytes() };
        let p32 = |v: u32| if big { v.to_be_bytes() } else { v.to_le_bytes() };
        let mut out = if big { b"MM\0*".to_vec() } else { b"II*\0".to_vec() };
        out.extend_from_slice(&p32(8));
        out.extend_from_slice(&p16(entries.len() as u16));
        for &(tag, value) in entries {
            out.extend_from_slice(&p16(tag));
            out.extend_from_slice(&p16(3));
            out.extend_from_slice(&p32(1));
            out.extend_from_slice(&p16(value));
            out.extend_from_slice(&[0, 0]);
        }
        out.extend_from_slice(&[0; 4]);
        out
    }

    #[test]
    fn orientation_of_exif_blocks() {
        assert_eq!(exif_orientation(&block(false, &[(271, 5), (274, 6)])), 6);
        assert_eq!(exif_orientation(&block(true, &[(274, 8), (300, 1)])), 8);
        assert_eq!(exif_orientation(&block(true, &[(275, 3)])), 1);
        assert_eq!(exif_orientation(&block(false, &[(274, 9)])), 1);
        assert_eq!(exif_orientation(b"II*\0\xff\xff\xff\xff"), 1);
        assert_eq!(exif_orientation(b""), 1);
        let good = block(false, &[(274, 3)]);
        for cut in 0..good.len() {
            assert!(matches!(exif_orientation(&good[..cut]), 1 | 3));
        }
    }
}
