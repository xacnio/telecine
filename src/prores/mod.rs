//! ProRes decoding on the CPU, after SMPTE RDD 36: every profile, 4:2:2 and
//! 4:4:4, progressive and interlaced. Slices decode in parallel into planes
//! of the full resolution; `decoder` brings them to P010. Alpha is skipped.

#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
mod decoder;
mod idct;
mod slice;
#[cfg(test)]
mod tests;

#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
pub(crate) use decoder::ProResDecoder;

use crate::bitstream::Signal;
use crate::error::{Error, Result};

/// The four-character codes of ProRes in MOV sample entries and in
/// Matroska's CodecPrivate, with their profile names.
pub(crate) const PROFILES: [(&[u8; 4], &str); 6] = [
    (b"apco", "ProRes 422 Proxy"),
    (b"apcs", "ProRes 422 LT"),
    (b"apcn", "ProRes 422"),
    (b"apch", "ProRes 422 HQ"),
    (b"ap4h", "ProRes 4444"),
    (b"ap4x", "ProRes 4444 XQ"),
];

/// Whether `fourcc` is one of ProRes.
pub(crate) fn is_prores(fourcc: &[u8]) -> bool {
    PROFILES.iter().any(|(code, _)| code.as_slice() == fourcc)
}

/// What a frame header says.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Header {
    pub width: u32,
    pub height: u32,
    /// 4:4:4 rather than 4:2:2.
    pub full_chroma: bool,
    /// 0 progressive, 1 top field first, 2 bottom field first.
    pub interlace: u8,
    pub signal: Signal,
    /// 0 none, 1 8-bit, 2 16-bit.
    pub alpha: u8,
    /// Quantization weights in raster order.
    pub luma_weights: [u8; 64],
    pub chroma_weights: [u8; 64],
}

impl Header {
    /// Bits per sample the planes are decoded to: 10 for 4:2:2, 12 for 4:4:4.
    pub fn depth(&self) -> u8 {
        if self.full_chroma { 12 } else { 10 }
    }

    /// Macroblocks across.
    fn width_in_mb(&self) -> usize {
        (self.width as usize).div_ceil(16)
    }

    /// Luma rows of the picture that is the `second` in the frame.
    fn picture_height(&self, second: bool) -> usize {
        let h = self.height as usize;
        match self.interlace {
            0 => h,
            // The top field has the extra line of an odd height.
            mode if (mode == 1) != second => h.div_ceil(2),
            _ => h / 2,
        }
    }

    /// Rows of the planes: whole macroblocks of each picture.
    fn rows(&self) -> usize {
        match self.interlace {
            0 => self.height as usize,
            _ => 2 * self.height.div_ceil(2) as usize,
        }
        .next_multiple_of(if self.interlace == 0 { 16 } else { 32 })
    }
}

/// The frame's bytes from its header on: a frame from MOV starts with its
/// size and `icpf`; Matroska leaves both out.
fn body(data: &[u8]) -> &[u8] {
    if data.get(4..8) == Some(b"icpf") {
        let size = u32::from_be_bytes(data[..4].try_into().unwrap()) as usize;
        &data[8..size.clamp(8, data.len())]
    } else {
        data
    }
}

fn bad(what: &str) -> Error {
    Error::Unsupported(format!("not a ProRes frame this decoder takes: {what}"))
}

/// Reads the frame header; the pictures follow at the returned offset.
pub(crate) fn header(data: &[u8]) -> Result<(Header, usize)> {
    let h = body(data);
    if h.len() < 20 {
        return Err(bad("too short"));
    }
    let size = u16::from_be_bytes([h[0], h[1]]) as usize;
    if size < 20 || size > h.len() {
        return Err(bad("the header size"));
    }
    if h[3] > 1 {
        return Err(Error::Unsupported(format!("ProRes bitstream version {}", h[3])));
    }
    let width = u16::from_be_bytes([h[8], h[9]]) as u32;
    let height = u16::from_be_bytes([h[10], h[11]]) as u32;
    let full_chroma = match h[12] >> 6 {
        2 => false,
        3 => true,
        _ => return Err(bad("the chroma format")),
    };
    let interlace = (h[12] >> 2) & 3;
    if interlace == 3 || width == 0 || height == 0 {
        return Err(bad("the picture layout"));
    }
    // 0 is unsaid in ProRes, 2 elsewhere.
    let colour = |v: u8| if v == 0 { 2 } else { v };
    let sample_aspect = match h[13] >> 4 {
        2 => reduce(4 * height, 3 * width),
        3 => reduce(16 * height, 9 * width),
        _ => (1, 1),
    };
    let signal = Signal {
        sample_aspect,
        full_range: false,
        primaries: colour(h[14]),
        transfer: colour(h[15]),
        matrix: colour(h[16]),
    };
    let alpha = h[17] & 15;
    let mut at = 20;
    let mut weights = |load: bool| -> Result<Option<[u8; 64]>> {
        if !load {
            return Ok(None);
        }
        let table: [u8; 64] = h.get(at..at + 64).ok_or(bad("the quantization matrix"))?.try_into().unwrap();
        at += 64;
        Ok(Some(table))
    };
    let luma_weights = weights(h[19] & 2 != 0)?.unwrap_or([4; 64]);
    let chroma_weights = weights(h[19] & 1 != 0)?.unwrap_or(luma_weights);
    let header = Header { width, height, full_chroma, interlace, signal, alpha, luma_weights, chroma_weights };
    Ok((header, data.len() - h.len() + size))
}

/// `a:b` in lowest terms.
fn reduce(a: u32, b: u32) -> (u32, u32) {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a.checked_div(x).zip(b.checked_div(x)).unwrap_or((1, 1))
}

/// Decoded planes of the whole frame: Y, Cb, Cr, each of whole macroblocks.
#[derive(Default)]
pub(crate) struct Planes {
    pub planes: [Vec<u16>; 3],
    /// Samples from one row to the next: luma, then chroma.
    pub strides: [usize; 2],
    pub rows: usize,
}

impl Planes {
    fn fit(&mut self, h: &Header) {
        let luma = h.width_in_mb() * 16;
        let chroma = if h.full_chroma { luma } else { luma / 2 };
        let rows = h.rows();
        self.strides = [luma, chroma];
        self.rows = rows;
        for (i, plane) in self.planes.iter_mut().enumerate() {
            plane.resize(if i == 0 { luma } else { chroma } * rows, 0);
        }
    }
}

/// One slice to decode: where its bytes are and where it goes.
struct Job {
    /// Its bytes in the frame.
    start: usize,
    len: usize,
    /// Its first macroblock across, and macroblocks in it: 1, 2, 4 or 8.
    mb_x: usize,
    log2_mbs: u32,
    /// Its macroblock row in its picture.
    mb_y: usize,
    /// 0 for a frame, 1 for the top field and 2 for the bottom one.
    field: usize,
}

/// Decodes one frame into `planes`, with up to `threads` at once.
pub(crate) fn decode(data: &[u8], planes: &mut Planes, threads: usize) -> Result<Header> {
    let (header, mut at) = header(data)?;
    let end = data.len();
    planes.fit(&header);
    let mut jobs = Vec::new();
    let pictures = if header.interlace == 0 { 1 } else { 2 };
    for second in 0..pictures {
        let picture = data.get(at..).filter(|p| p.len() >= 8).ok_or(bad("a picture is missing"))?;
        let header_size = (picture[0] >> 3) as usize;
        let size = u32::from_be_bytes(picture[1..5].try_into().unwrap()) as usize;
        if header_size < 8 || size < header_size || size > picture.len() {
            return Err(bad("the picture header"));
        }
        let log2 = ((picture[7] >> 4) & 3) as u32;
        let field = match header.interlace {
            0 => 0,
            // The first picture is the top field in mode 1.
            mode => 1 + usize::from((mode == 1) == (second == 1)),
        };
        let width = header.width_in_mb();
        let height = header.picture_height(second == 1).div_ceil(16);
        let sizes = slice_sizes(width, log2);
        let table = picture.get(header_size..header_size + 2 * sizes.len() * height).ok_or(bad("the slice table"))?;
        let mut offset = at + header_size + table.len();
        let mut entries = table.as_chunks().0.iter().map(|b| u16::from_be_bytes(*b) as usize);
        for mb_y in 0..height {
            let mut mb_x = 0;
            for &log2_mbs in &sizes {
                let len = entries.next().unwrap_or(0);
                if offset + len > (at + size).min(end) {
                    return Err(bad("a slice runs past the picture"));
                }
                jobs.push(Job { start: offset, len, mb_x, log2_mbs, mb_y, field });
                offset += len;
                mb_x += 1 << log2_mbs;
            }
        }
        at += size;
    }
    let target = slice::Target::new(planes, &header);
    let (header_ref, target) = (&header, &target);
    let chunk = jobs.len().div_ceil(threads.max(1) * 4).max(1);
    let tasks: Vec<Box<dyn FnOnce() + Send + '_>> = jobs
        .chunks(chunk)
        .map(|jobs| {
            Box::new(move || {
                let mut scratch = slice::Scratch::default();
                for job in jobs {
                    // SAFETY: Each slice writes only its own macroblocks.
                    let bytes = &data[job.start..job.start + job.len];
                    unsafe { slice::decode(bytes, job, header_ref, target, &mut scratch) };
                }
            }) as Box<dyn FnOnce() + Send + '_>
        })
        .collect();
    if threads > 1 {
        crate::pool::run_all(tasks);
    } else {
        tasks.into_iter().for_each(|task| task());
    }
    Ok(header)
}

/// log2 of the macroblocks of each slice across a row.
fn slice_sizes(width: usize, log2: u32) -> Vec<u32> {
    let mut sizes = Vec::new();
    let (mut left, mut log2) = (width, log2);
    loop {
        while left >= 1 << log2 {
            sizes.push(log2);
            left -= 1 << log2;
        }
        if left == 0 || log2 == 0 {
            return sizes;
        }
        log2 -= 1;
    }
}
