//! One slice: its coefficients read, dequantized and transformed into the
//! planes.

use super::idct::idct;
use super::{Header, Job, Planes};

/// Reading bits most significant first from a copy of a component's data
/// with zero bytes after it, so every load can take eight bytes.
struct Bits<'a> {
    data: &'a [u8],
    /// The next byte to load.
    next: usize,
    /// Bits not taken yet, at the top.
    cache: u64,
    /// How many of them there are.
    bits: u32,
    /// The data's length in bits.
    end: usize,
}

/// Zero bytes kept after the data.
const PAD: usize = 16;

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], len: usize) -> Self {
        let mut bits = Self { data, next: 0, cache: 0, bits: 0, end: len * 8 };
        bits.refill();
        bits
    }

    /// Tops the cache up to 56 bits or more. Past the padding every load
    /// is of zeros, as the bits there are.
    #[inline(always)]
    fn refill(&mut self) {
        let at = self.next.min(self.data.len() - 8);
        let word = u64::from_be_bytes(self.data[at..at + 8].try_into().unwrap());
        self.cache |= word >> self.bits;
        let bytes = (63 - self.bits) >> 3;
        self.next += bytes as usize;
        self.bits += bytes * 8;
    }

    #[inline(always)]
    fn take(&mut self, n: u32) {
        self.cache <<= n;
        self.bits -= n;
    }

    #[inline(always)]
    fn bit(&mut self) -> u32 {
        if self.bits == 0 {
            self.refill();
        }
        let b = (self.cache >> 63) as u32;
        self.take(1);
        b
    }

    /// RDD 36's endOfData(): fewer than 32 bits left, all zero.
    #[inline(always)]
    fn done(&mut self) -> bool {
        let left = self.end as isize - (self.next * 8) as isize + self.bits as isize;
        if left >= 32 {
            return false;
        }
        if self.bits < 32 {
            self.refill();
        }
        left <= 0 || self.cache >> 32 == 0
    }

    /// A symbol of a Golomb-Rice and exponential-Golomb combination code.
    #[inline(always)]
    fn code(&mut self, c: Code) -> u32 {
        if self.bits < 40 {
            self.refill();
        }
        let w = self.cache;
        let q = w.leading_zeros();
        if q < c.rice_q {
            let len = q + 1 + c.k_rice;
            self.take(len);
            let r = if c.k_rice == 0 { 0 } else { ((w << (q + 1)) >> (64 - c.k_rice)) as u32 };
            return (q << c.k_rice) | r;
        }
        let bits = q - c.rice_q + 1 + c.k_exp;
        if q + bits > self.bits {
            self.refill();
            if q + bits > self.bits {
                // No symbol this long: the data is broken, end it.
                (self.next, self.cache, self.bits) = (self.data.len(), 0, 0);
                return 0;
            }
        }
        let v = ((self.cache << q) >> (64 - bits)) as u32;
        self.take(q + bits);
        v - (1 << c.k_exp) + (c.rice_q << c.k_rice)
    }
}

/// A combination code: `rice_q` is lastRiceQ + 1, 0 for a plain
/// exponential-Golomb code.
#[derive(Clone, Copy)]
struct Code {
    rice_q: u32,
    k_rice: u32,
    k_exp: u32,
}

const fn eg(k: u32) -> Code {
    Code { rice_q: 0, k_rice: 0, k_exp: k }
}

const fn combo(last_rice_q: u32, k_rice: u32, k_exp: u32) -> Code {
    Code { rice_q: last_rice_q + 1, k_rice, k_exp }
}

/// Codes of a DC difference by the size of the one before (Table 9).
const DC_CODES: [Code; 4] = [eg(0), eg(1), combo(1, 2, 3), eg(3)];

/// Codes of a run by the run before (Table 10).
const RUN_CODES: [Code; 16] = [
    combo(2, 0, 1),
    combo(2, 0, 1),
    combo(1, 0, 1),
    combo(1, 0, 1),
    eg(0),
    combo(1, 1, 2),
    combo(1, 1, 2),
    combo(1, 1, 2),
    combo(1, 1, 2),
    eg(1),
    eg(1),
    eg(1),
    eg(1),
    eg(1),
    eg(1),
    eg(2),
];

/// Codes of a level less one by the one before (Table 11).
const LEVEL_CODES: [Code; 9] =
    [combo(2, 0, 2), combo(1, 0, 1), combo(2, 0, 1), eg(0), eg(1), eg(1), eg(1), eg(1), eg(2)];

/// The signed number of a symbol (S(n) inverted).
#[inline(always)]
fn signed(s: u32) -> i32 {
    let half = (s >> 1) as i32;
    if s & 1 == 0 { half } else { -half - 1 }
}

/// Raster positions in scan order, of frame and of field pictures
/// (Figures 4 and 5).
fn scans() -> &'static [[u8; 64]; 2] {
    const PROGRESSIVE: [u8; 64] = [
        0, 1, 4, 5, 16, 17, 21, 22, 2, 3, 6, 7, 18, 20, 23, 28, 8, 9, 12, 13, 19, 24, 27, 29, 10, 11, 14, 15, 25, 26, 30,
        31, 32, 33, 37, 38, 45, 46, 53, 54, 34, 36, 39, 44, 47, 52, 55, 60, 35, 40, 43, 48, 51, 56, 59, 61, 41, 42, 49,
        50, 57, 58, 62, 63,
    ];
    const INTERLACED: [u8; 64] = [
        0, 2, 8, 10, 32, 34, 35, 41, 1, 3, 9, 11, 33, 36, 40, 42, 4, 6, 12, 14, 37, 39, 43, 49, 5, 7, 13, 15, 38, 44, 48,
        50, 16, 18, 19, 25, 45, 47, 51, 57, 17, 20, 24, 26, 46, 52, 56, 58, 21, 23, 27, 30, 53, 55, 59, 62, 22, 28, 29,
        31, 54, 60, 61, 63,
    ];
    static SCANS: std::sync::OnceLock<[[u8; 64]; 2]> = std::sync::OnceLock::new();
    SCANS.get_or_init(|| {
        // The figures give the scan index of each raster position.
        [PROGRESSIVE, INTERLACED].map(|figure| {
            let mut order = [0u8; 64];
            for (raster, &index) in figure.iter().enumerate() {
                order[index as usize] = raster as u8;
            }
            order
        })
    })
}

/// Where the slices of a frame write: its planes, shared by the threads.
pub(super) struct Target {
    planes: [*mut u16; 3],
    len: [usize; 3],
    strides: [usize; 2],
    depth: u8,
    scan: &'static [u8; 64],
}

// SAFETY: Slices write disjoint macroblocks of the planes.
unsafe impl Sync for Target {}

impl Target {
    pub fn new(planes: &mut Planes, h: &Header) -> Self {
        let len = planes.planes.each_ref().map(Vec::len);
        let scan = &scans()[usize::from(h.interlace != 0)];
        let pointers = planes.planes.each_mut().map(|p| p.as_mut_ptr());
        Self { planes: pointers, len, strides: planes.strides, depth: h.depth(), scan }
    }
}

/// A thread's buffers for its slices.
pub(super) struct Scratch {
    coeffs: Vec<i32>,
    data: Vec<u8>,
}

impl Default for Scratch {
    fn default() -> Self {
        Self { coeffs: vec![0; 32 * 64], data: Vec::new() }
    }
}

/// Decodes slice `job`, whose bytes are `data`, into `t`'s planes.
///
/// # Safety
///
/// No other thread writes the slice's macroblocks meanwhile.
pub(super) unsafe fn decode(data: &[u8], job: &Job, h: &Header, t: &Target, s: &mut Scratch) {
    let alpha = h.alpha != 0;
    let fixed = if alpha { 8 } else { 6 };
    if data.len() < fixed {
        return;
    }
    let header_size = (data[0] >> 3) as usize;
    let index = data[1] as i32;
    let q = if index <= 128 { index.max(1) } else { 128 + 4 * (index - 128) };
    let y_size = u16::from_be_bytes([data[2], data[3]]) as usize;
    let cb_size = u16::from_be_bytes([data[4], data[5]]) as usize;
    let Some(rest) = data.len().checked_sub(header_size.max(fixed) + y_size + cb_size) else { return };
    let cr_size = if alpha { (u16::from_be_bytes([data[6], data[7]]) as usize).min(rest) } else { rest };
    let mut at = header_size.max(fixed);
    let luma: [i32; 64] = std::array::from_fn(|i| h.luma_weights[i] as i32 * q);
    let chroma: [i32; 64] = std::array::from_fn(|i| h.chroma_weights[i] as i32 * q);
    let chroma_log2 = job.log2_mbs + if h.full_chroma { 2 } else { 1 };
    for (plane, size) in [y_size, cb_size, cr_size].into_iter().enumerate() {
        let part = &data[at..at + size];
        at += size;
        let (weights, log2) = if plane == 0 { (&luma, job.log2_mbs + 2) } else { (&chroma, chroma_log2) };
        let blocks = 1usize << log2;
        s.data.clear();
        s.data.extend_from_slice(part);
        s.data.resize(size + PAD, 0);
        let coeffs = &mut s.coeffs[..blocks * 64];
        coeffs.fill(0);
        coefficients(&mut Bits::new(&s.data, size), log2, weights, t.scan, coeffs);
        let mut samples = [[0u16; 8]; 8];
        for (b, block) in coeffs.as_chunks::<64>().0.iter().enumerate() {
            idct(block, t.depth, &mut samples);
            let (x, y) = place(plane, b, job, h.full_chroma);
            // SAFETY: The block lies in the planes, and in this slice alone.
            unsafe { put(t, plane, x, y, job.field, &samples) };
        }
    }
}

/// The top-left sample of block `b` of the slice in `plane`, in picture
/// coordinates.
fn place(plane: usize, b: usize, job: &Job, full_chroma: bool) -> (usize, usize) {
    let y0 = job.mb_y * 16;
    match (plane, full_chroma) {
        // Y blocks left to right, then the next row; 4:4:4 chroma top to bottom first.
        (0, _) => ((job.mb_x + (b >> 2)) * 16 + (b & 1) * 8, y0 + (b & 2) * 4),
        (_, true) => ((job.mb_x + (b >> 2)) * 16 + (b & 2) * 4, y0 + (b & 1) * 8),
        (_, false) => ((job.mb_x + (b >> 1)) * 8, y0 + (b & 1) * 8),
    }
}

/// Writes a block at picture position `(x, y)`: every row of a frame, or
/// every other one of a field.
unsafe fn put(t: &Target, plane: usize, x: usize, y: usize, field: usize, samples: &[[u16; 8]; 8]) {
    let stride = t.strides[usize::from(plane != 0)];
    let (first, step) = match field {
        0 => (y, 1),
        f => (2 * y + f - 1, 2),
    };
    for (r, row) in samples.iter().enumerate() {
        let at = (first + r * step) * stride + x;
        if at + 8 <= t.len[plane] {
            // SAFETY: In the plane, as checked, and written by this slice only.
            unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), t.planes[plane].add(at), 8) };
        }
    }
}

/// Reads a component's scanned coefficients into `out`, `1 << log2` blocks
/// of 64 in raster order, each times its weight and the scale.
fn coefficients(bits: &mut Bits, log2: u32, weights: &[i32; 64], scan: &[u8; 64], out: &mut [i32]) {
    let blocks = 1usize << log2;
    let mut dc = signed(bits.code(eg(5)));
    out[0] = dc.wrapping_mul(weights[0]);
    let mut previous = 3i32;
    for b in 1..blocks {
        let mut diff = signed(bits.code(DC_CODES[previous.unsigned_abs().min(3) as usize]));
        if previous < 0 {
            diff = -diff;
        }
        dc = dc.wrapping_add(diff);
        previous = diff;
        out[b * 64] = dc.wrapping_mul(weights[0]);
    }
    let total = blocks * 64;
    let (mut n, mut run, mut level) = (blocks, 4u32, 1u32);
    while !bits.done() {
        run = bits.code(RUN_CODES[run.min(15) as usize]);
        n += run as usize;
        if n >= total {
            break;
        }
        level = bits.code(LEVEL_CODES[level.min(8) as usize]);
        let magnitude = level.min(1 << 20) as i32 + 1;
        let value = if bits.bit() == 1 { -magnitude } else { magnitude };
        let raster = scan[n >> log2] as usize;
        out[(n & (blocks - 1)) * 64 + raster] = value.wrapping_mul(weights[raster]);
        n += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Codewords of Table 12's neighbours, the combination codes: a
    /// Golomb-Rice part below (lastRiceQ + 1) << kRice, exponential-Golomb
    /// above.
    #[test]
    fn reads_combination_codes() {
        // combo(1, 0, 1): 0 is "1", 1 is "01", then "00" and exp-Golomb
        // order 1 of n - 2: 2 is "00" "10", 3 "00" "11", 4 "00" "0100".
        let data = [0b1010_0100, 0b0110_0010, 0].iter().chain(&[0; PAD]).copied().collect::<Vec<u8>>();
        let mut b = Bits::new(&data, 3);
        let c = combo(1, 0, 1);
        let got: Vec<u32> = (0..5).map(|_| b.code(c)).collect();
        assert_eq!(got, [0, 1, 2, 3, 4]);
        // Exp-Golomb order 0: "1" 0, "010" 1, "011" 2, "00100" 3.
        let data = [0b1010_0110, 0b0100_0000].iter().chain(&[0; PAD]).copied().collect::<Vec<u8>>();
        let mut b = Bits::new(&data, 2);
        let got: Vec<u32> = (0..4).map(|_| b.code(eg(0))).collect();
        assert_eq!(got, [0, 1, 2, 3]);
        assert_eq!([0, 1, 2, 3, 4].map(signed), [0, -1, 1, -2, 2]);
    }
}
