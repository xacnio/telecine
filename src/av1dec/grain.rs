//! Film grain synthesis: noise from a seeded generator shaped by
//! auto-regressive filters, scaled by the intensity of the picture and
//! added to a shown frame.
//!
//! The noise of a frame comes in stripes of 32 luma rows. Each stripe is
//! made of 32x32 blocks cut from the grain templates at random offsets,
//! blended with the block to the left and the stripe above when the
//! parameters ask for overlap. A stripe only needs the random offsets of
//! itself and of the stripe above, so stripes can be done on threads of
//! their own ([`Grain::apply_strip`]).

#![allow(dead_code)]

use super::common::{Pixel, PlaneMut, RefPlane, round2};
use crate::av1::FilmGrain;

/// `MC_IDENTITY` of `matrix_coefficients`.
const MC_IDENTITY: u8 = 0;

/// Width and height of the luma template (`LumaGrain`); the chroma ones
/// use a part of the same size.
const TPL_W: usize = 82;
const TPL_H: usize = 73;

type Template = [[i16; TPL_W]; TPL_H];

/// Size of the scaling tables: one entry per sample value up to 12 bits.
const LUT_SIZE: usize = 4096;

/// Luma rows in a noise stripe.
const STRIPE_H: usize = 32;

/// `RandomRegister` and the random number process.
struct Rng(u16);

impl Rng {
    /// `get_random_number(bits)`, `bits` from 1 to 16.
    #[inline]
    fn next(&mut self, bits: u32) -> usize {
        let r = self.0;
        let bit = (r ^ (r >> 1) ^ (r >> 3) ^ (r >> 12)) & 1;
        let r = (r >> 1) | (bit << 15);
        self.0 = r;
        ((r as u32 >> (16 - bits)) & ((1 << bits) - 1)) as usize
    }
}

/// What film grain synthesis needs of a frame, made once per shown frame:
/// the grain templates, the scaling tables and the derived parameters.
/// Read only while strips are applied, so threads may share it.
pub(crate) struct Grain {
    bit_depth: u32,
    mono: bool,
    sub_x: bool,
    sub_y: bool,
    /// Visible size of the luma plane.
    width: usize,
    height: usize,
    seed: u16,
    overlap: bool,
    /// Whether noise is added to each plane; a plane without is copied.
    on: [bool; 3],
    /// `chroma_scaling_from_luma`.
    cfl: bool,
    /// Of Cb and Cr: `*_mult - 128`, `*_luma_mult - 128` and
    /// `(*_offset - 256) << (BitDepth - 8)`; index 0 unused.
    mult: [i32; 3],
    luma_mult: [i32; 3],
    offset: [i32; 3],
    /// `ScalingShift`.
    scaling_shift: u32,
    grain_min: i32,
    grain_max: i32,
    /// `minValue`, and `maxLuma` / `maxChroma` by plane.
    min_value: i32,
    max_value: [i32; 3],
    /// `LumaGrain`, `CbGrain`, `CrGrain`.
    tpl: Vec<Template>,
    /// `scale_lut(plane, index)` for every sample value `index`.
    lut: Vec<[u8; LUT_SIZE]>,
}

/// Scratch memory of a thread applying strips; grows to the frame width on
/// first use and is then reused.
#[derive(Default)]
pub(crate) struct GrainScratch {
    /// Random block offsets of the stripe, then of the stripe above.
    offsets: Vec<u8>,
    /// A noise row, then a noise row of the stripe above.
    rows: Vec<i16>,
}

impl Grain {
    /// Prepares film grain of parameters `g` for a `width` x `height`
    /// picture (`w` and `h` of the spec, both at least 1 for anything to be
    /// done) of `bit_depth` 8, 10 or 12 bits. `subsampling` is
    /// (`subsampling_x`, `subsampling_y`), `matrix_coefficients` as the
    /// sequence header codes it. Values of `g` are expected in the ranges
    /// the syntax gives them; counts of points are capped to the arrays.
    pub fn new(
        g: &FilmGrain,
        bit_depth: u32,
        mono: bool,
        subsampling: (bool, bool),
        matrix_coefficients: u8,
        width: usize,
        height: usize,
    ) -> Self {
        let bd = bit_depth.clamp(8, 12);
        let grain_center = 128 << (bd - 8);
        let grain_min = -grain_center;
        let grain_max = (256 << (bd - 8)) - 1 - grain_center;
        let y_count = (g.y_count as usize).min(g.y_points.len());
        let cb_count = (g.cb_count as usize).min(g.cb_points.len());
        let cr_count = (g.cr_count as usize).min(g.cr_points.len());
        let cfl = g.chroma_from_luma && !mono;
        let on = [y_count > 0, !mono && (cb_count > 0 || cfl), !mono && (cr_count > 0 || cfl)].map(|o| o && g.apply);

        let (min_value, max_luma, max_chroma) = if g.clip_to_restricted {
            let max_luma = 235 << (bd - 8);
            let max_chroma = if matrix_coefficients == MC_IDENTITY { max_luma } else { 240 << (bd - 8) };
            (16 << (bd - 8), max_luma, max_chroma)
        } else {
            (0, (256 << (bd - 8)) - 1, (256 << (bd - 8)) - 1)
        };

        let mut s = Self {
            bit_depth: bd,
            mono,
            sub_x: subsampling.0,
            sub_y: subsampling.1,
            width,
            height,
            seed: g.seed,
            overlap: g.overlap,
            on,
            cfl,
            mult: [0, g.cb_mult as i32 - 128, g.cr_mult as i32 - 128],
            luma_mult: [0, g.cb_luma_mult as i32 - 128, g.cr_luma_mult as i32 - 128],
            offset: [0, (g.cb_offset as i32 - 256) * (1 << (bd - 8)), (g.cr_offset as i32 - 256) * (1 << (bd - 8))],
            scaling_shift: (g.scaling_shift_minus8 & 3) as u32 + 8,
            grain_min,
            grain_max,
            min_value,
            max_value: [max_luma, max_chroma, max_chroma],
            tpl: vec![[[0; TPL_W]; TPL_H]; 3],
            lut: vec![[0; LUT_SIZE]; 3],
        };
        s.generate_grain(g, y_count);
        let y_pts = &g.y_points[..y_count];
        for p in 0..3 {
            if !on[p] {
                continue;
            }
            let pts = if p == 0 || cfl {
                y_pts
            } else if p == 1 {
                &g.cb_points[..cb_count]
            } else {
                &g.cr_points[..cr_count]
            };
            let lut = scaling_lut(pts);
            let shift = bd - 8;
            for (index, v) in s.lut[p][..1 << bd].iter_mut().enumerate() {
                let x = index >> shift;
                *v = if shift == 0 || x == 255 {
                    lut[x]
                } else {
                    let rem = (index - (x << shift)) as i32;
                    let (start, end) = (lut[x] as i32, lut[x + 1] as i32);
                    (start + round2((end - start) * rem, shift)) as u8
                };
            }
        }
        s
    }

    /// The generate grain process: the templates of the planes noise is
    /// added to.
    fn generate_grain(&mut self, g: &FilmGrain, y_count: usize) {
        let bd = self.bit_depth;
        let (gmin, gmax) = (self.grain_min, self.grain_max);
        let white_shift = 12 - bd + (g.scale_shift & 3) as u32;
        let ar_shift = (g.ar_shift_minus6 & 3) as u32 + 6;
        let lag = (g.ar_lag & 3) as isize;
        // Taps of the filter: row and column offsets, in the order the
        // coefficients come.
        let mut taps = [(0isize, 0isize); 24];
        let mut n = 0;
        for dr in -lag..=0 {
            for dc in -lag..=lag {
                if dr == 0 && dc == 0 {
                    break;
                }
                taps[n] = (dr, dc);
                n += 1;
            }
        }
        let taps = &taps[..n];

        if y_count > 0 {
            let t = &mut self.tpl[0];
            let mut rng = Rng(self.seed);
            for row in t.iter_mut() {
                for v in row.iter_mut() {
                    *v = round2(GAUSSIAN_SEQUENCE[rng.next(11)] as i32, white_shift) as i16;
                }
            }
            let coef: Vec<i32> = g.ar_y[..n].iter().map(|&c| c as i32 - 128).collect();
            for y in 3..TPL_H {
                for x in 3..TPL_W - 3 {
                    let mut s = 0;
                    for (&(dr, dc), &c) in taps.iter().zip(&coef) {
                        s += t[(y as isize + dr) as usize][(x as isize + dc) as usize] as i32 * c;
                    }
                    t[y][x] = (t[y][x] as i32 + round2(s, ar_shift)).clamp(gmin, gmax) as i16;
                }
            }
        }

        if self.mono {
            return;
        }
        let (sx, sy) = (self.sub_x as usize, self.sub_y as usize);
        let chroma_w = if self.sub_x { 44 } else { 82 };
        let chroma_h = if self.sub_y { 38 } else { 73 };
        let (luma, chroma) = self.tpl.split_at_mut(1);
        let luma = &luma[0];
        for (i, t) in chroma.iter_mut().enumerate() {
            if !self.on[1 + i] {
                continue;
            }
            let (xor, ar) = if i == 0 { (0xb524, &g.ar_cb) } else { (0x49d8, &g.ar_cr) };
            let mut rng = Rng(self.seed ^ xor);
            for row in &mut t[..chroma_h] {
                for v in &mut row[..chroma_w] {
                    *v = round2(GAUSSIAN_SEQUENCE[rng.next(11)] as i32, white_shift) as i16;
                }
            }
            let coef: Vec<i32> = ar[..n].iter().map(|&c| c as i32 - 128).collect();
            let luma_coef = ar[n] as i32 - 128;
            for y in 3..chroma_h {
                for x in 3..chroma_w - 3 {
                    let mut s = 0;
                    for (&(dr, dc), &c) in taps.iter().zip(&coef) {
                        s += t[(y as isize + dr) as usize][(x as isize + dc) as usize] as i32 * c;
                    }
                    if y_count > 0 {
                        let lx = ((x - 3) << sx) + 3;
                        let ly = ((y - 3) << sy) + 3;
                        let mut l = 0;
                        for i in 0..=sy {
                            for j in 0..=sx {
                                l += luma[ly + i][lx + j] as i32;
                            }
                        }
                        s += round2(l, (sx + sy) as u32) * luma_coef;
                    }
                    t[y][x] = (t[y][x] as i32 + round2(s, ar_shift)).clamp(gmin, gmax) as i16;
                }
            }
        }
    }

    /// Number of noise stripes of the picture: the strips to apply.
    pub fn strips(&self) -> usize {
        self.height.div_ceil(STRIPE_H)
    }

    /// Number of 32x32 noise blocks across.
    fn blocks_across(&self) -> usize {
        self.width.div_ceil(2).div_ceil(16)
    }

    /// Random offsets of the blocks of stripe `n` (`rand` of the spec).
    fn stripe_offsets(&self, n: usize, out: &mut [u8]) {
        let seed = self.seed ^ ((((n * 37 + 178) & 255) << 8) as u16) ^ (((n * 173 + 105) & 255) as u16);
        let mut rng = Rng(seed);
        for o in out {
            *o = rng.next(8) as u8;
        }
    }

    /// Row `i` of plane `p` of the noise stripe whose block offsets are
    /// `offsets`, blended across blocks (`noiseStripe[][p][i]`). `out` holds
    /// at least `32 * offsets.len() + 2` samples.
    fn stripe_row(&self, p: usize, offsets: &[u8], i: usize, out: &mut [i16]) {
        let (sx, sy) = if p > 0 { (self.sub_x, self.sub_y) } else { (false, false) };
        let t = &self.tpl[p];
        let bw = 34 >> sx as usize;
        let (gmin, gmax) = (self.grain_min, self.grain_max);
        let blend = |old: i16, new: i16, a: i32, b: i32| {
            round2(old as i32 * a + new as i32 * b, 5).clamp(gmin, gmax) as i16
        };
        for (b, &r) in offsets.iter().enumerate() {
            let (ox, oy) = ((r >> 4) as usize, (r & 15) as usize);
            let px = if sx { 6 + ox } else { 9 + 2 * ox };
            let py = if sy { 6 + oy } else { 9 + 2 * oy };
            let src = &t[py + i][px..px + bw];
            let c0 = if sx { 16 * b } else { 32 * b };
            let d = &mut out[c0..c0 + bw];
            if self.overlap && b > 0 {
                if sx {
                    d[0] = blend(d[0], src[0], 23, 22);
                    d[1..].copy_from_slice(&src[1..]);
                } else {
                    d[0] = blend(d[0], src[0], 27, 17);
                    d[1] = blend(d[1], src[1], 17, 27);
                    d[2..].copy_from_slice(&src[2..]);
                }
            } else {
                d.copy_from_slice(src);
            }
        }
    }

    /// Adds noise to strip `k` (below [`Self::strips`]): reads rows
    /// `32k..32k+32` of the luma plane of `src` and the chroma rows of the
    /// same strip (`16k..16k+16` when subsampled vertically), and writes the
    /// same rows of `dst`, clipped to the visible size. Planes without noise
    /// are copied. Nothing is read from or written to other rows, so
    /// different strips may run at once; chroma of a monochrome picture is
    /// neither read nor written.
    ///
    /// The planes must hold the visible picture (the chroma planes
    /// `(width + sub_x) >> sub_x` by `(height + sub_y) >> sub_y`); if one is
    /// smaller nothing is done. `src` and `dst` must not share samples, and
    /// no other thread may touch the rows written meanwhile.
    pub fn apply_strip<P: Pixel>(
        &self,
        k: usize,
        src: &[RefPlane<P>; 3],
        dst: &[PlaneMut<P>; 3],
        scratch: &mut GrainScratch,
    ) {
        let (w, h) = (self.width, self.height);
        if w == 0 || h == 0 || k >= self.strips() {
            return;
        }
        let planes = if self.mono { 1 } else { 3 };
        let size = |p: usize| {
            if p == 0 {
                (w, h)
            } else {
                ((w + self.sub_x as usize) >> self.sub_x as usize, (h + self.sub_y as usize) >> self.sub_y as usize)
            }
        };
        for p in 0..planes {
            let (pw, ph) = size(p);
            if src[p].width < pw || src[p].height < ph || dst[p].width < pw || dst[p].height < ph {
                debug_assert!(false, "film grain: plane {p} smaller than the picture");
                return;
            }
        }

        let nb = self.blocks_across();
        let row_len = 32 * nb + 2;
        if scratch.offsets.len() < 2 * nb {
            scratch.offsets.resize(2 * nb, 0);
        }
        if scratch.rows.len() < 2 * row_len {
            scratch.rows.resize(2 * row_len, 0);
        }
        let (cur_off, prev_off) = scratch.offsets[..2 * nb].split_at_mut(nb);
        let (cur, prev) = scratch.rows[..2 * row_len].split_at_mut(row_len);
        let above = self.overlap && k > 0;
        self.stripe_offsets(k, cur_off);
        if above {
            self.stripe_offsets(k - 1, prev_off);
        }

        let shift = self.scaling_shift;
        let min = self.min_value;
        for p in 0..planes {
            let (pw, ph) = size(p);
            let (sx, sy) = if p > 0 { (self.sub_x as usize, self.sub_y as usize) } else { (0, 0) };
            let y0 = (STRIPE_H * k) >> sy;
            let y1 = ((STRIPE_H * (k + 1)) >> sy).min(ph);
            for y in y0..y1 {
                let s = &src[p].row(0, y)[..pw];
                // SAFETY: Row y of this strip, which only this call writes,
                // and dst shares no samples with src.
                let d = unsafe { dst[p].row_mut(0, y, pw) };
                if !self.on[p] {
                    d.copy_from_slice(s);
                    continue;
                }
                let i = y - y0;
                self.stripe_row(p, cur_off, i, cur);
                if above && i < 2 >> sy {
                    self.stripe_row(p, prev_off, i + (STRIPE_H >> sy), prev);
                    let (a, b) = if sy == 1 { (23, 22) } else if i == 0 { (27, 17) } else { (17, 27) };
                    for (n, &o) in cur[..pw].iter_mut().zip(&prev[..pw]) {
                        *n = round2(o as i32 * a + *n as i32 * b, 5).clamp(self.grain_min, self.grain_max) as i16;
                    }
                }
                let lut = &self.lut[p];
                let max = self.max_value[p];
                if p == 0 {
                    for ((d, &s), &n) in d.iter_mut().zip(s).zip(&cur[..pw]) {
                        let o = s.get();
                        let noise = round2(lut[o as usize & (LUT_SIZE - 1)] as i32 * n as i32, shift);
                        *d = P::new((o + noise).clamp(min, max));
                    }
                    continue;
                }
                let luma = &src[0].row(0, y << sy)[..w];
                let pix_max = (1 << self.bit_depth) - 1;
                let (mult, luma_mult, offset) = (self.mult[p], self.luma_mult[p], self.offset[p]);
                for (x, ((d, &s), &n)) in d.iter_mut().zip(s).zip(&cur[..pw]).enumerate() {
                    let lx = x << sx;
                    let avg = if sx == 1 {
                        (luma[lx].get() + luma[(lx + 1).min(w - 1)].get() + 1) >> 1
                    } else {
                        luma[lx].get()
                    };
                    let o = s.get();
                    let merged = if self.cfl {
                        avg
                    } else {
                        (((avg * luma_mult + o * mult) >> 6) + offset).clamp(0, pix_max)
                    };
                    let noise = round2(lut[merged as usize & (LUT_SIZE - 1)] as i32 * n as i32, shift);
                    *d = P::new((o + noise).clamp(min, max));
                }
            }
        }
    }
}

/// `ScalingLut` of a plane from its points (x, scaling).
fn scaling_lut(pts: &[[u8; 2]]) -> [u8; 256] {
    let mut lut = [0u8; 256];
    let Some(first) = pts.first() else {
        return lut;
    };
    lut[..first[0] as usize].fill(first[1]);
    for pair in pts.windows(2) {
        let (x0, y0) = (pair[0][0] as i64, pair[0][1] as i64);
        let delta_x = pair[1][0] as i64 - x0;
        let delta_y = pair[1][1] as i64 - y0;
        // Points out of order break conformance; they are skipped.
        if delta_x <= 0 {
            continue;
        }
        let delta = delta_y * ((65536 + (delta_x >> 1)) / delta_x);
        for x in 0..delta_x {
            let v = y0 + ((x * delta + 32768) >> 16);
            lut[(x0 + x) as usize] = v.clamp(0, 255) as u8;
        }
    }
    let last = pts[pts.len() - 1];
    lut[last[0] as usize..].fill(last[1]);
    lut
}

/// Adds film grain of parameters `g` to the `width` x `height` visible
/// picture `src`, writing it to `dst`; `src` (a reference frame) is left
/// as it is. Samples of `dst` outside the visible picture are not written.
/// See [`Grain::new`] and [`Grain::apply_strip`] for what is expected.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply<P: Pixel>(
    g: &FilmGrain,
    bit_depth: u32,
    mono: bool,
    subsampling: (bool, bool),
    matrix_coefficients: u8,
    width: usize,
    height: usize,
    src: [RefPlane<P>; 3],
    dst: [PlaneMut<P>; 3],
) {
    let grain = Grain::new(g, bit_depth, mono, subsampling, matrix_coefficients, width, height);
    let mut scratch = GrainScratch::default();
    for k in 0..grain.strips() {
        grain.apply_strip(k, &src, &dst, &mut scratch);
    }
}

/// `Gaussian_Sequence`.
#[rustfmt::skip]
static GAUSSIAN_SEQUENCE: [i16; 2048] = [
    56, 568, -180, 172, 124, -84, 172, -64, -900, 24, 820, 224, 1248, 996, 272, -8,
    -916, -388, -732, -104, -188, 800, 112, -652, -320, -376, 140, -252, 492, -168, 44, -788,
    588, -584, 500, -228, 12, 680, 272, -476, 972, -100, 652, 368, 432, -196, -720, -192,
    1000, -332, 652, -136, -552, -604, -4, 192, -220, -136, 1000, -52, 372, -96, -624, 124,
    -24, 396, 540, -12, -104, 640, 464, 244, -208, -84, 368, -528, -740, 248, -968, -848,
    608, 376, -60, -292, -40, -156, 252, -292, 248, 224, -280, 400, -244, 244, -60, 76,
    -80, 212, 532, 340, 128, -36, 824, -352, -60, -264, -96, -612, 416, -704, 220, -204,
    640, -160, 1220, -408, 900, 336, 20, -336, -96, -792, 304, 48, -28, -1232, -1172, -448,
    104, -292, -520, 244, 60, -948, 0, -708, 268, 108, 356, -548, 488, -344, -136, 488,
    -196, -224, 656, -236, -1128, 60, 4, 140, 276, -676, -376, 168, -108, 464, 8, 564,
    64, 240, 308, -300, -400, -456, -136, 56, 120, -408, -116, 436, 504, -232, 328, 844,
    -164, -84, 784, -168, 232, -224, 348, -376, 128, 568, 96, -1244, -288, 276, 848, 832,
    -360, 656, 464, -384, -332, -356, 728, -388, 160, -192, 468, 296, 224, 140, -776, -100,
    280, 4, 196, 44, -36, -648, 932, 16, 1428, 28, 528, 808, 772, 20, 268, 88,
    -332, -284, 124, -384, -448, 208, -228, -1044, -328, 660, 380, -148, -300, 588, 240, 540,
    28, 136, -88, -436, 256, 296, -1000, 1400, 0, -48, 1056, -136, 264, -528, -1108, 632,
    -484, -592, -344, 796, 124, -668, -768, 388, 1296, -232, -188, -200, -288, -4, 308, 100,
    -168, 256, -500, 204, -508, 648, -136, 372, -272, -120, -1004, -552, -548, -384, 548, -296,
    428, -108, -8, -912, -324, -224, -88, -112, -220, -100, 996, -796, 548, 360, -216, 180,
    428, -200, -212, 148, 96, 148, 284, 216, -412, -320, 120, -300, -384, -604, -572, -332,
    -8, -180, -176, 696, 116, -88, 628, 76, 44, -516, 240, -208, -40, 100, -592, 344,
    -308, -452, -228, 20, 916, -1752, -136, -340, -804, 140, 40, 512, 340, 248, 184, -492,
    896, -156, 932, -628, 328, -688, -448, -616, -752, -100, 560, -1020, 180, -800, -64, 76,
    576, 1068, 396, 660, 552, -108, -28, 320, -628, 312, -92, -92, -472, 268, 16, 560,
    516, -672, -52, 492, -100, 260, 384, 284, 292, 304, -148, 88, -152, 1012, 1064, -228,
    164, -376, -684, 592, -392, 156, 196, -524, -64, -884, 160, -176, 636, 648, 404, -396,
    -436, 864, 424, -728, 988, -604, 904, -592, 296, -224, 536, -176, -920, 436, -48, 1176,
    -884, 416, -776, -824, -884, 524, -548, -564, -68, -164, -96, 692, 364, -692, -1012, -68,
    260, -480, 876, -1116, 452, -332, -352, 892, -1088, 1220, -676, 12, -292, 244, 496, 372,
    -32, 280, 200, 112, -440, -96, 24, -644, -184, 56, -432, 224, -980, 272, -260, 144,
    -436, 420, 356, 364, -528, 76, 172, -744, -368, 404, -752, -416, 684, -688, 72, 540,
    416, 92, 444, 480, -72, -1416, 164, -1172, -68, 24, 424, 264, 1040, 128, -912, -524,
    -356, 64, 876, -12, 4, -88, 532, 272, -524, 320, 276, -508, 940, 24, -400, -120,
    756, 60, 236, -412, 100, 376, -484, 400, -100, -740, -108, -260, 328, -268, 224, -200,
    -416, 184, -604, -564, -20, 296, 60, 892, -888, 60, 164, 68, -760, 216, -296, 904,
    -336, -28, 404, -356, -568, -208, -1480, -512, 296, 328, -360, -164, -1560, -776, 1156, -428,
    164, -504, -112, 120, -216, -148, -264, 308, 32, 64, -72, 72, 116, 176, -64, -272,
    460, -536, -784, -280, 348, 108, -752, -132, 524, -540, -776, 116, -296, -1196, -288, -560,
    1040, -472, 116, -848, -1116, 116, 636, 696, 284, -176, 1016, 204, -864, -648, -248, 356,
    972, -584, -204, 264, 880, 528, -24, -184, 116, 448, -144, 828, 524, 212, -212, 52,
    12, 200, 268, -488, -404, -880, 824, -672, -40, 908, -248, 500, 716, -576, 492, -576,
    16, 720, -108, 384, 124, 344, 280, 576, -500, 252, 104, -308, 196, -188, -8, 1268,
    296, 1032, -1196, 436, 316, 372, -432, -200, -660, 704, -224, 596, -132, 268, 32, -452,
    884, 104, -1008, 424, -1348, -280, 4, -1168, 368, 476, 696, 300, -8, 24, 180, -592,
    -196, 388, 304, 500, 724, -160, 244, -84, 272, -256, -420, 320, 208, -144, -156, 156,
    364, 452, 28, 540, 316, 220, -644, -248, 464, 72, 360, 32, -388, 496, -680, -48,
    208, -116, -408, 60, -604, -392, 548, -840, 784, -460, 656, -544, -388, -264, 908, -800,
    -628, -612, -568, 572, -220, 164, 288, -16, -308, 308, -112, -636, -760, 280, -668, 432,
    364, 240, -196, 604, 340, 384, 196, 592, -44, -500, 432, -580, -132, 636, -76, 392,
    4, -412, 540, 508, 328, -356, -36, 16, -220, -64, -248, -60, 24, -192, 368, 1040,
    92, -24, -1044, -32, 40, 104, 148, 192, -136, -520, 56, -816, -224, 732, 392, 356,
    212, -80, -424, -1008, -324, 588, -1496, 576, 460, -816, -848, 56, -580, -92, -1372, -112,
    -496, 200, 364, 52, -140, 48, -48, -60, 84, 72, 40, 132, -356, -268, -104, -284,
    -404, 732, -520, 164, -304, -540, 120, 328, -76, -460, 756, 388, 588, 236, -436, -72,
    -176, -404, -316, -148, 716, -604, 404, -72, -88, -888, -68, 944, 88, -220, -344, 960,
    472, 460, -232, 704, 120, 832, -228, 692, -508, 132, -476, 844, -748, -364, -44, 1116,
    -1104, -1056, 76, 428, 552, -692, 60, 356, 96, -384, -188, -612, -576, 736, 508, 892,
    352, -1132, 504, -24, -352, 324, 332, -600, -312, 292, 508, -144, -8, 484, 48, 284,
    -260, -240, 256, -100, -292, -204, -44, 472, -204, 908, -188, -1000, -256, 92, 1164, -392,
    564, 356, 652, -28, -884, 256, 484, -192, 760, -176, 376, -524, -452, -436, 860, -736,
    212, 124, 504, -476, 468, 76, -472, 552, -692, -944, -620, 740, -240, 400, 132, 20,
    192, -196, 264, -668, -1012, -60, 296, -316, -828, 76, -156, 284, -768, -448, -832, 148,
    248, 652, 616, 1236, 288, -328, -400, -124, 588, 220, 520, -696, 1032, 768, -740, -92,
    -272, 296, 448, -464, 412, -200, 392, 440, -200, 264, -152, -260, 320, 1032, 216, 320,
    -8, -64, 156, -1016, 1084, 1172, 536, 484, -432, 132, 372, -52, -256, 84, 116, -352,
    48, 116, 304, -384, 412, 924, -300, 528, 628, 180, 648, 44, -980, -220, 1320, 48,
    332, 748, 524, -268, -720, 540, -276, 564, -344, -208, -196, 436, 896, 88, -392, 132,
    80, -964, -288, 568, 56, -48, -456, 888, 8, 552, -156, -292, 948, 288, 128, -716,
    -292, 1192, -152, 876, 352, -600, -260, -812, -468, -28, -120, -32, -44, 1284, 496, 192,
    464, 312, -76, -516, -380, -456, -1012, -48, 308, -156, 36, 492, -156, -808, 188, 1652,
    68, -120, -116, 316, 160, -140, 352, 808, -416, 592, 316, -480, 56, 528, -204, -568,
    372, -232, 752, -344, 744, -4, 324, -416, -600, 768, 268, -248, -88, -132, -420, -432,
    80, -288, 404, -316, -1216, -588, 520, -108, 92, -320, 368, -480, -216, -92, 1688, -300,
    180, 1020, -176, 820, -68, -228, -260, 436, -904, 20, 40, -508, 440, -736, 312, 332,
    204, 760, -372, 728, 96, -20, -632, -520, -560, 336, 1076, -64, -532, 776, 584, 192,
    396, -728, -520, 276, -188, 80, -52, -612, -252, -48, 648, 212, -688, 228, -52, -260,
    428, -412, -272, -404, 180, 816, -796, 48, 152, 484, -88, -216, 988, 696, 188, -528,
    648, -116, -180, 316, 476, 12, -564, 96, 476, -252, -364, -376, -392, 556, -256, -576,
    260, -352, 120, -16, -136, -260, -492, 72, 556, 660, 580, 616, 772, 436, 424, -32,
    -324, -1268, 416, -324, -80, 920, 160, 228, 724, 32, -516, 64, 384, 68, -128, 136,
    240, 248, -204, -68, 252, -932, -120, -480, -628, -84, 192, 852, -404, -288, -132, 204,
    100, 168, -68, -196, -868, 460, 1080, 380, -80, 244, 0, 484, -888, 64, 184, 352,
    600, 460, 164, 604, -196, 320, -64, 588, -184, 228, 12, 372, 48, -848, -344, 224,
    208, -200, 484, 128, -20, 272, -468, -840, 384, 256, -720, -520, -464, -580, 112, -120,
    644, -356, -208, -608, -528, 704, 560, -424, 392, 828, 40, 84, 200, -152, 0, -144,
    584, 280, -120, 80, -556, -972, -196, -472, 724, 80, 168, -32, 88, 160, -688, 0,
    160, 356, 372, -776, 740, -128, 676, -248, -480, 4, -364, 96, 544, 232, -1032, 956,
    236, 356, 20, -40, 300, 24, -676, -596, 132, 1120, -104, 532, -1096, 568, 648, 444,
    508, 380, 188, -376, -604, 1488, 424, 24, 756, -220, -192, 716, 120, 920, 688, 168,
    44, -460, 568, 284, 1144, 1160, 600, 424, 888, 656, -356, -320, 220, 316, -176, -724,
    -188, -816, -628, -348, -228, -380, 1012, -452, -660, 736, 928, 404, -696, -72, -268, -892,
    128, 184, -344, -780, 360, 336, 400, 344, 428, 548, -112, 136, -228, -216, -820, -516,
    340, 92, -136, 116, -300, 376, -244, 100, -316, -520, -284, -12, 824, 164, -548, -180,
    -128, 116, -924, -828, 268, -368, -580, 620, 192, 160, 0, -1676, 1068, 424, -56, -360,
    468, -156, 720, 288, -528, 556, -364, 548, -148, 504, 316, 152, -648, -620, -684, -24,
    -376, -384, -108, -920, -1032, 768, 180, -264, -508, -1268, -260, -60, 300, -240, 988, 724,
    -376, -576, -212, -736, 556, 192, 1092, -620, -880, 376, -56, -4, -216, -32, 836, 268,
    396, 1332, 864, -600, 100, 56, -412, -92, 356, 180, 884, -468, -436, 292, -388, -804,
    -704, -840, 368, -348, 140, -724, 1536, 940, 372, 112, -372, 436, -480, 1136, 296, -32,
    -228, 132, -48, -220, 868, -1016, -60, -1044, -464, 328, 916, 244, 12, -736, -296, 360,
    468, -376, -108, -92, 788, 368, -56, 544, 400, -672, -420, 728, 16, 320, 44, -284,
    -380, -796, 488, 132, 204, -596, -372, 88, -152, -908, -636, -572, -624, -116, -692, -200,
    -56, 276, -88, 484, -324, 948, 864, 1000, -456, -184, -276, 292, -296, 156, 676, 320,
    160, 908, -84, -1236, -288, -116, 260, -372, -644, 732, -756, -96, 84, 344, -520, 348,
    -688, 240, -84, 216, -1044, -136, -676, -396, -1500, 960, -40, 176, 168, 1516, 420, -504,
    -344, -364, -360, 1216, -940, -380, -212, 252, -660, -708, 484, -444, -152, 928, -120, 1112,
    476, -260, 560, -148, -344, 108, -196, 228, -288, 504, 560, -328, -88, 288, -1008, 460,
    -228, 468, -836, -196, 76, 388, 232, 412, -1168, -716, -644, 756, -172, -356, -504, 116,
    432, 528, 48, 476, -168, -608, 448, 160, -532, -272, 28, -676, -12, 828, 980, 456,
    520, 104, -104, 256, -344, -4, -28, -368, -52, -524, -572, -556, -200, 768, 1124, -208,
    -512, 176, 232, 248, -148, -888, 604, -600, -304, 804, -156, -212, 488, -192, -804, -256,
    368, -360, -916, -328, 228, -240, -448, -472, 856, -556, -364, 572, -12, -156, -368, -340,
    432, 252, -752, -152, 288, 268, -580, -848, -592, 108, -76, 244, 312, -716, 592, -80,
    436, 360, 4, -248, 160, 516, 584, 732, 44, -468, -280, -292, -156, -588, 28, 308,
    912, 24, 124, 156, 180, -252, 944, -924, -772, -520, -428, -624, 300, -212, -1144, 32,
    -724, 800, -1128, -212, -1288, -848, 180, -416, 440, 192, -576, -792, -76, -1080, 80, -532,
    -352, -132, 380, -820, 148, 1112, 128, 164, 456, 700, -924, 144, -668, -384, 648, -832,
    508, 552, -52, -100, -656, 208, -568, 748, -88, 680, 232, 300, 192, -408, -1012, -152,
    -252, -268, 272, -876, -664, -648, -332, -136, 16, 12, 1152, -28, 332, -536, 320, -672,
    -460, -316, 532, -260, 228, -40, 1052, -816, 180, 88, -496, -556, -672, -368, 428, 92,
    356, 404, -408, 252, 196, -176, -556, 792, 268, 32, 372, 40, 96, -332, 328, 120,
    372, -900, -40, 472, -264, -592, 952, 128, 656, 112, 664, -232, 420, 4, -344, -464,
    556, 244, -416, -32, 252, 0, -412, 188, -696, 508, -476, 324, -1096, 656, -312, 560,
    264, -136, 304, 160, -64, -580, 248, 336, -720, 560, -348, -288, -276, -196, -500, 852,
    -544, -236, -1128, -992, -776, 116, 56, 52, 860, 884, 212, -12, 168, 1020, 512, -552,
    924, -148, 716, 188, 164, -340, -520, -184, 880, -152, -680, -208, -1156, -300, -528, -472,
    364, 100, -744, -1056, -32, 540, 280, 144, -676, -32, -232, -280, -224, 96, 568, -76,
    172, 148, 148, 104, 32, -296, -32, 788, -80, 32, -16, 280, 288, 944, 428, -484,
];

#[cfg(test)]
#[allow(clippy::needless_range_loop, clippy::identity_op, clippy::too_many_arguments)]
mod tests {
    use super::super::common::Plane;
    use super::*;

    /// The specification's pseudo-code, literally, on whole arrays.
    struct Spec {
        rr: u32,
        bd: i32,
    }

    impl Spec {
        fn rand(&mut self, bits: u32) -> i32 {
            let r = self.rr;
            let bit = ((r >> 0) ^ (r >> 1) ^ (r >> 3) ^ (r >> 12)) & 1;
            let r = (r >> 1) | (bit << 15);
            self.rr = r;
            ((r >> (16 - bits)) & ((1 << bits) - 1)) as i32
        }
    }

    fn r2(x: i32, n: i32) -> i32 {
        if n == 0 { x } else { (x + (1 << (n - 1))) >> n }
    }

    type Pic = [Vec<Vec<i32>>; 3];

    /// Film grain synthesis of the spec on `out` (OutY, OutU, OutV).
    fn spec_apply(g: &FilmGrain, bd: i32, mono: bool, sub: (bool, bool), mc: u8, w: usize, h: usize, out: &mut Pic) {
        let mut st = Spec { rr: g.seed as u32, bd };
        let gc = 128 << (bd - 8);
        let (gmin, gmax) = (-gc, (256 << (bd - 8)) - 1 - gc);
        let (subx, suby) = (sub.0 as i32, sub.1 as i32);
        let num_planes = if mono { 1 } else { 3 };
        let (ny, ncb, ncr) = (g.y_count as usize, g.cb_count as usize, g.cr_count as usize);
        let cfl = g.chroma_from_luma;
        let lag = g.ar_lag as i32;
        // Generate grain.
        let mut luma = vec![vec![0i32; 82]; 73];
        let shift = 12 - st.bd + g.scale_shift as i32;
        for y in 0..73 {
            for x in 0..82 {
                let v = if ny > 0 { GAUSSIAN_SEQUENCE[st.rand(11) as usize] as i32 } else { 0 };
                luma[y][x] = r2(v, shift);
            }
        }
        let ar_shift = g.ar_shift_minus6 as i32 + 6;
        for y in 3..73 {
            for x in 3..79 {
                let (mut s, mut pos) = (0, 0);
                'rows: for dr in -lag..=0 {
                    for dc in -lag..=lag {
                        if dr == 0 && dc == 0 {
                            break 'rows;
                        }
                        let c = g.ar_y[pos] as i32 - 128;
                        s += luma[(y as i32 + dr) as usize][(x as i32 + dc) as usize] * c;
                        pos += 1;
                    }
                }
                luma[y][x] = (luma[y][x] + r2(s, ar_shift)).clamp(gmin, gmax);
            }
        }
        let cw = if sub.0 { 44 } else { 82 };
        let ch = if sub.1 { 38 } else { 73 };
        let mut cb = vec![vec![0i32; cw]; ch];
        let mut cr = vec![vec![0i32; cw]; ch];
        if !mono {
            st.rr = g.seed as u32 ^ 0xb524;
            for y in 0..ch {
                for x in 0..cw {
                    let v = if ncb > 0 || cfl { GAUSSIAN_SEQUENCE[st.rand(11) as usize] as i32 } else { 0 };
                    cb[y][x] = r2(v, shift);
                }
            }
            st.rr = g.seed as u32 ^ 0x49d8;
            for y in 0..ch {
                for x in 0..cw {
                    let v = if ncr > 0 || cfl { GAUSSIAN_SEQUENCE[st.rand(11) as usize] as i32 } else { 0 };
                    cr[y][x] = r2(v, shift);
                }
            }
            for y in 3..ch {
                for x in 3..cw - 3 {
                    let (mut s0, mut s1, mut pos) = (0, 0, 0);
                    'rows: for dr in -lag..=0 {
                        for dc in -lag..=lag {
                            let c0 = g.ar_cb[pos] as i32 - 128;
                            let c1 = g.ar_cr[pos] as i32 - 128;
                            if dr == 0 && dc == 0 {
                                if ny > 0 {
                                    let mut l = 0;
                                    let lx = ((x - 3) << subx) + 3;
                                    let ly = ((y - 3) << suby) + 3;
                                    for i in 0..=suby as usize {
                                        for j in 0..=subx as usize {
                                            l += luma[ly + i][lx + j];
                                        }
                                    }
                                    let l = r2(l, subx + suby);
                                    s0 += l * c0;
                                    s1 += l * c1;
                                }
                                break 'rows;
                            }
                            let (yy, xx) = ((y as i32 + dr) as usize, (x as i32 + dc) as usize);
                            s0 += cb[yy][xx] * c0;
                            s1 += cr[yy][xx] * c1;
                            pos += 1;
                        }
                    }
                    cb[y][x] = (cb[y][x] + r2(s0, ar_shift)).clamp(gmin, gmax);
                    cr[y][x] = (cr[y][x] + r2(s1, ar_shift)).clamp(gmin, gmax);
                }
            }
        }
        // Scaling lookup.
        let mut sl = [[0i32; 256]; 3];
        for plane in 0..num_planes {
            let pts: &[[u8; 2]] = if plane == 0 || cfl {
                &g.y_points[..ny]
            } else if plane == 1 {
                &g.cb_points[..ncb]
            } else {
                &g.cr_points[..ncr]
            };
            if pts.is_empty() {
                continue;
            }
            let (gx, gy) = (|i: usize| pts[i][0] as i32, |i: usize| pts[i][1] as i32);
            for x in 0..gx(0) {
                sl[plane][x as usize] = gy(0);
            }
            for i in 0..pts.len() - 1 {
                let dy = gy(i + 1) - gy(i);
                let dx = gx(i + 1) - gx(i);
                let delta = dy * ((65536 + (dx >> 1)) / dx);
                for x in 0..dx {
                    sl[plane][(gx(i) + x) as usize] = gy(i) + ((x * delta + 32768) >> 16);
                }
            }
            for x in gx(pts.len() - 1)..256 {
                sl[plane][x as usize] = gy(pts.len() - 1);
            }
        }
        let scale_lut = |plane: usize, index: i32| {
            let shift = bd - 8;
            let x = index >> shift;
            let rem = index - (x << shift);
            if bd == 8 || x == 255 {
                sl[plane][x as usize]
            } else {
                let (start, end) = (sl[plane][x as usize], sl[plane][x as usize + 1]);
                start + r2((end - start) * rem, shift)
            }
        };
        // Noise stripes.
        let sw = w + 80;
        let mut stripes: Vec<[Vec<Vec<i32>>; 3]> = Vec::new();
        let mut luma_num = 0;
        let mut y = 0;
        while y < h.div_ceil(2) {
            st.rr = g.seed as u32;
            st.rr ^= (((luma_num * 37 + 178) & 255) << 8) as u32;
            st.rr ^= ((luma_num * 173 + 105) & 255) as u32;
            let mut ns: [Vec<Vec<i32>>; 3] = std::array::from_fn(|_| vec![vec![0; sw]; 34]);
            let mut x = 0;
            while x < w.div_ceil(2) {
                let rand = st.rand(8) as usize;
                let (ox, oy) = (rand >> 4, rand & 15);
                for plane in 0..num_planes {
                    let psx = if plane > 0 { subx } else { 0 };
                    let psy = if plane > 0 { suby } else { 0 };
                    let pox = if psx != 0 { 6 + ox } else { 9 + ox * 2 };
                    let poy = if psy != 0 { 6 + oy } else { 9 + oy * 2 };
                    for i in 0..(34 >> psy) {
                        for j in 0..(34 >> psx) {
                            let mut g_ = match plane {
                                0 => luma[poy + i][pox + j],
                                1 => cb[poy + i][pox + j],
                                _ => cr[poy + i][pox + j],
                            };
                            if psx == 0 {
                                if j < 2 && g.overlap && x > 0 {
                                    let old = ns[plane][i][x * 2 + j];
                                    g_ = if j == 0 { old * 27 + g_ * 17 } else { old * 17 + g_ * 27 };
                                    g_ = r2(g_, 5).clamp(gmin, gmax);
                                }
                                ns[plane][i][x * 2 + j] = g_;
                            } else {
                                if j == 0 && g.overlap && x > 0 {
                                    let old = ns[plane][i][x + j];
                                    g_ = r2(old * 23 + g_ * 22, 5).clamp(gmin, gmax);
                                }
                                ns[plane][i][x + j] = g_;
                            }
                        }
                    }
                }
                x += 16;
            }
            stripes.push(ns);
            luma_num += 1;
            y += 16;
        }
        // Noise image.
        let mut ni: Pic = std::array::from_fn(|_| vec![vec![0; w]; h]);
        for plane in 0..num_planes {
            let psx = if plane > 0 { subx } else { 0 } as usize;
            let psy = if plane > 0 { suby } else { 0 } as usize;
            for y in 0..(h + psy) >> psy {
                let ln = y >> (5 - psy);
                let i = y - (ln << (5 - psy));
                for x in 0..(w + psx) >> psx {
                    let mut g_ = stripes[ln][plane][i][x];
                    if psy == 0 {
                        if i < 2 && ln > 0 && g.overlap {
                            let old = stripes[ln - 1][plane][i + 32][x];
                            g_ = if i == 0 { old * 27 + g_ * 17 } else { old * 17 + g_ * 27 };
                            g_ = r2(g_, 5).clamp(gmin, gmax);
                        }
                    } else if i < 1 && ln > 0 && g.overlap {
                        let old = stripes[ln - 1][plane][i + 16][x];
                        g_ = r2(old * 23 + g_ * 22, 5).clamp(gmin, gmax);
                    }
                    ni[plane][y][x] = g_;
                }
            }
        }
        // Blend.
        let (min_value, max_luma, max_chroma) = if g.clip_to_restricted {
            let ml = 235 << (bd - 8);
            (16 << (bd - 8), ml, if mc == MC_IDENTITY { ml } else { 240 << (bd - 8) })
        } else {
            (0, (256 << (bd - 8)) - 1, (256 << (bd - 8)) - 1)
        };
        let ss = g.scaling_shift_minus8 as i32 + 8;
        let clip1 = |v: i32| v.clamp(0, (1 << bd) - 1);
        if !mono {
            let (sx, sy) = (subx as usize, suby as usize);
            for y in 0..(h + sy) >> sy {
                for x in 0..(w + sx) >> sx {
                    let (lx, ly) = (x << sx, y << sy);
                    let lnx = (lx + 1).min(w - 1);
                    let avg = if sx == 1 { r2(out[0][ly][lx] + out[0][ly][lnx], 1) } else { out[0][ly][lx] };
                    for plane in 1..3 {
                        let (n, m, lm, off) = if plane == 1 {
                            (ncb, g.cb_mult, g.cb_luma_mult, g.cb_offset)
                        } else {
                            (ncr, g.cr_mult, g.cr_luma_mult, g.cr_offset)
                        };
                        if n > 0 || cfl {
                            let orig = out[plane][y][x];
                            let merged = if cfl {
                                avg
                            } else {
                                let c = avg * (lm as i32 - 128) + orig * (m as i32 - 128);
                                clip1((c >> 6) + ((off as i32 - 256) << (bd - 8)))
                            };
                            let noise = r2(scale_lut(plane, merged) * ni[plane][y][x], ss);
                            out[plane][y][x] = (orig + noise).clamp(min_value, max_chroma);
                        }
                    }
                }
            }
        }
        for y in 0..h {
            for x in 0..w {
                let orig = out[0][y][x];
                let noise = r2(scale_lut(0, orig) * ni[0][y][x], ss);
                if ny > 0 {
                    out[0][y][x] = (orig + noise).clamp(min_value, max_luma);
                }
            }
        }
    }

    /// A pseudo-random generator for test pictures and parameters.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
    }

    /// Increasing points.
    fn points<const N: usize>(rng: &mut Lcg, count: usize) -> [[u8; 2]; N] {
        let mut p = [[0u8; 2]; N];
        let mut x = rng.below(40) as i32;
        for pt in p.iter_mut().take(count) {
            *pt = [x.min(255) as u8, rng.below(256) as u8];
            x += 1 + rng.below(50) as i32;
        }
        p
    }

    fn random_params(rng: &mut Lcg, mono: bool, sub: (bool, bool)) -> FilmGrain {
        let mut g = FilmGrain { apply: true, seed: rng.next() as u16, update: true, ..Default::default() };
        g.y_count = if rng.below(5) == 0 { 0 } else { 1 + rng.below(14) as u8 };
        g.y_points = points(rng, g.y_count as usize);
        // Keep x increasing below 256.
        for i in 1..g.y_count as usize {
            if g.y_points[i][0] <= g.y_points[i - 1][0] {
                g.y_count = i as u8;
                break;
            }
        }
        g.chroma_from_luma = !mono && rng.below(3) == 0;
        if !(mono || g.chroma_from_luma || (sub == (true, true) && g.y_count == 0)) {
            for (pts, count) in [(&mut g.cb_points, &mut g.cb_count), (&mut g.cr_points, &mut g.cr_count)] {
                *count = if rng.below(4) == 0 { 0 } else { 1 + rng.below(10) as u8 };
                *pts = points(rng, *count as usize);
                for i in 1..*count as usize {
                    if pts[i][0] <= pts[i - 1][0] {
                        *count = i as u8;
                        break;
                    }
                }
            }
        }
        g.scaling_shift_minus8 = rng.below(4) as u8;
        g.ar_lag = rng.below(4) as u8;
        // Coefficients near zero keep the filter stable, as encoders do.
        for c in g.ar_y.iter_mut().chain(g.ar_cb.iter_mut()).chain(g.ar_cr.iter_mut()) {
            *c = (128 + rng.below(61) as i32 - 30) as u8;
        }
        if rng.below(8) == 0 {
            g.ar_y[0] = 0;
            g.ar_cb[1] = 255;
        }
        g.ar_shift_minus6 = rng.below(4) as u8;
        g.scale_shift = rng.below(4) as u8;
        g.cb_mult = rng.below(256) as u8;
        g.cb_luma_mult = rng.below(256) as u8;
        g.cb_offset = rng.below(512) as u16;
        g.cr_mult = rng.below(256) as u8;
        g.cr_luma_mult = rng.below(256) as u8;
        g.cr_offset = rng.below(512) as u16;
        g.overlap = rng.below(2) == 0;
        g.clip_to_restricted = rng.below(3) == 0;
        g
    }

    fn plane_size(p: usize, w: usize, h: usize, sub: (bool, bool)) -> (usize, usize) {
        if p == 0 { (w, h) } else { ((w + sub.0 as usize) >> sub.0 as usize, (h + sub.1 as usize) >> sub.1 as usize) }
    }

    /// Runs both on a random picture with planes a little larger than the
    /// visible size; checks the result, that src is unchanged and that
    /// nothing outside the picture is written.
    fn check<P: Pixel>(g: &FilmGrain, bd: u32, mono: bool, sub: (bool, bool), mc: u8, w: usize, h: usize, seed: u64) {
        let mut rng = Lcg(seed);
        let mut src: Vec<Plane<P>> = Vec::new();
        let mut dst: Vec<Plane<P>> = Vec::new();
        let mut pic: Pic = Default::default();
        for p in 0..3 {
            let (pw, ph) = plane_size(p, w, h, sub);
            let mut s = Plane::<P>::new(pw + 5, ph + 3);
            for v in s.data.iter_mut() {
                *v = P::new(rng.below(1 << bd) as i32);
            }
            pic[p] = (0..ph).map(|y| (0..pw).map(|x| s.at(x, y).get()).collect()).collect();
            let mut d = Plane::<P>::new(pw + 5, ph + 3);
            d.data.fill(P::new(7));
            src.push(s);
            dst.push(d);
        }
        let orig: Vec<Vec<P>> = src.iter().map(|s| s.data.clone()).collect();
        {
            let refs = [RefPlane::new(&src[0]), RefPlane::new(&src[1]), RefPlane::new(&src[2])];
            let (d0, rest) = dst.split_at_mut(1);
            let (d1, d2) = rest.split_at_mut(1);
            let views = [d0[0].view(), d1[0].view(), d2[0].view()];
            apply(g, bd, mono, sub, mc, w, h, refs, views);
        }
        spec_apply(g, bd as i32, mono, sub, mc, w, h, &mut pic);
        for p in 0..3 {
            assert_eq!(src[p].data, orig[p], "src changed");
            let (pw, ph) = plane_size(p, w, h, sub);
            for y in 0..dst[p].height {
                for x in 0..dst[p].width {
                    let v = dst[p].at(x, y).get();
                    if x < pw && y < ph && (p == 0 || !mono) {
                        assert_eq!(v, pic[p][y][x], "plane {p} at ({x}, {y}), {w}x{h} {sub:?} bd {bd} {g:?}");
                    } else {
                        assert_eq!(v, 7, "written outside, plane {p} at ({x}, {y})");
                    }
                }
            }
        }
    }

    #[test]
    fn random_number_process() {
        // Worked out by hand from the register's taps (bits 0, 1, 3, 12).
        let mut r = Rng(1);
        let got: Vec<usize> = (0..6).map(|_| r.next(8)).collect();
        assert_eq!(got, [0x80, 0x40, 0x20, 0x10, 0x88, 0x44]);
        assert_eq!(r.0, 0x4400);
        let mut r = Rng(0xffff);
        // Taps all 1: feedback 0.
        assert_eq!(r.next(11), 0x7fff >> 5);
        // Against the literal form, for many seeds and widths.
        for seed in [0u16, 1, 0x1234, 0xb524, 0xffff] {
            let (mut a, mut b) = (Rng(seed), Spec { rr: seed as u32, bd: 8 });
            for n in 0..5000 {
                let bits = [8, 11][n % 2];
                assert_eq!(a.next(bits) as i32, b.rand(bits));
            }
        }
        // A zero register stays zero.
        let mut r = Rng(0);
        assert_eq!((0..10).map(|_| r.next(11)).sum::<usize>(), 0);
    }

    #[test]
    fn gaussian_sequence() {
        assert_eq!(&GAUSSIAN_SEQUENCE[..4], &[56, 568, -180, 172]);
        assert_eq!(&GAUSSIAN_SEQUENCE[2045..], &[944, 428, -484]);
        assert!(GAUSSIAN_SEQUENCE.iter().all(|&v| (-2048..=2047).contains(&v) && v % 4 == 0));
    }

    #[test]
    fn templates_deterministic_and_in_range() {
        let mut rng = Lcg(5);
        for bd in [8, 10, 12] {
            for sub in [(false, false), (true, false), (true, true)] {
                let mut g = random_params(&mut rng, false, sub);
                g.y_count = 2;
                g.y_points[..2].copy_from_slice(&[[0, 100], [255, 100]]);
                g.chroma_from_luma = true;
                let a = Grain::new(&g, bd, false, sub, 1, 64, 64);
                let b = Grain::new(&g, bd, false, sub, 1, 64, 64);
                assert!(a.tpl == b.tpl);
                let lim = 128 << (bd - 8);
                // Rows and columns from 3 are filtered, thus clipped.
                for t in &a.tpl {
                    for row in &t[3..] {
                        assert!(row[3..79].iter().all(|&v| (-lim..lim).contains(&(v as i32))));
                    }
                }
                assert!(a.tpl[0][40].iter().any(|&v| v != 0));
                assert!(a.tpl[1][20].iter().any(|&v| v != 0));
                g.seed ^= 1;
                let c = Grain::new(&g, bd, false, sub, 1, 64, 64);
                assert!(a.tpl != c.tpl);
            }
        }
    }

    #[test]
    fn scaling_lut_by_hand() {
        let pts = [[64, 20], [128, 100]];
        let lut = scaling_lut(&pts);
        assert!(lut[..64].iter().all(|&v| v == 20));
        assert!(lut[128..].iter().all(|&v| v == 100));
        // delta = 80 * ((65536 + 32) / 64) = 81920.
        assert_eq!(lut[64], 20);
        assert_eq!(lut[65], 21);
        assert_eq!(lut[96] as i32, 20 + ((32 * 81920 + 32768) >> 16));
        assert_eq!(lut[96], 60);
        assert_eq!(scaling_lut(&[]), [0; 256]);
        assert_eq!(scaling_lut(&[[0, 9]]), [9; 256]);
        // Out of order points do not panic.
        let _ = scaling_lut(&[[200, 5], [100, 250], [100, 3], [255, 255]]);

        // scale_lut at 10 bits: index 258 is x = 64, rem = 2.
        let mut g = FilmGrain { apply: true, y_count: 2, ..Default::default() };
        g.y_points[..2].copy_from_slice(&pts);
        let gr = Grain::new(&g, 10, true, (false, false), 1, 8, 8);
        assert_eq!(gr.lut[0][258], 21);
        assert_eq!(gr.lut[0][256], 20);
        assert_eq!(gr.lut[0][1023], 100);
    }

    #[test]
    fn scaling_lut_matches_spec_formula() {
        let mut rng = Lcg(11);
        for _ in 0..50 {
            let n = 1 + rng.below(14) as usize;
            let pts: [[u8; 2]; 14] = points(&mut rng, n);
            let n = (1..n).find(|&i| pts[i][0] <= pts[i - 1][0]).unwrap_or(n);
            let lut = scaling_lut(&pts[..n]);
            let mut want = [0i32; 256];
            for x in 0..pts[0][0] as usize {
                want[x] = pts[0][1] as i32;
            }
            for i in 0..n - 1 {
                let dy = pts[i + 1][1] as i32 - pts[i][1] as i32;
                let dx = pts[i + 1][0] as i32 - pts[i][0] as i32;
                let delta = dy * ((65536 + (dx >> 1)) / dx);
                for x in 0..dx {
                    want[(pts[i][0] as i32 + x) as usize] = pts[i][1] as i32 + ((x * delta + 32768) >> 16);
                }
            }
            for x in pts[n - 1][0] as usize..256 {
                want[x] = pts[n - 1][1] as i32;
            }
            assert!(lut.iter().zip(&want).all(|(&a, &b)| a as i32 == b));
            for bd in [8u32, 10, 12] {
                let mut g = FilmGrain { apply: true, y_count: n as u8, ..Default::default() };
                g.y_points = pts;
                let gr = Grain::new(&g, bd, true, (false, false), 1, 8, 8);
                let shift = bd - 8;
                for index in 0..1usize << bd {
                    let x = index >> shift;
                    let rem = (index - (x << shift)) as i32;
                    let v = if bd == 8 || x == 255 {
                        want[x]
                    } else {
                        want[x] + r2((want[x + 1] - want[x]) * rem, shift as i32)
                    };
                    assert_eq!(gr.lut[0][index] as i32, v);
                }
            }
        }
    }

    #[test]
    fn no_points_copies() {
        let mut rng = Lcg(3);
        for sub in [(false, false), (true, false), (true, true)] {
            let mut g = random_params(&mut rng, false, sub);
            g.y_count = 0;
            g.cb_count = 0;
            g.cr_count = 0;
            g.chroma_from_luma = false;
            g.clip_to_restricted = true;
            check::<u8>(&g, 8, false, sub, 1, 37, 29, 1);
            check::<u16>(&g, 10, false, sub, 1, 70, 65, 2);
            // Not applied at all.
            let mut g = random_params(&mut rng, false, sub);
            g.apply = false;
            g.clip_to_restricted = true;
            let gr = Grain::new(&g, 8, false, sub, 1, 16, 16);
            assert_eq!(gr.on, [false; 3]);
        }
    }

    #[test]
    fn matches_spec_random() {
        let mut rng = Lcg(42);
        let sizes = [(1, 1), (2, 3), (33, 31), (64, 64), (65, 97), (31, 130), (100, 33), (130, 66)];
        for n in 0..120 {
            let (w, h) = sizes[n % sizes.len()];
            let sub = [(false, false), (true, false), (true, true), (false, true)][(n / 3) % 4];
            let mono = n % 7 == 0;
            let mc = [0, 1, 2][n % 3];
            let g = random_params(&mut rng, mono, sub);
            match n % 3 {
                0 => check::<u8>(&g, 8, mono, sub, mc, w, h, n as u64),
                1 => check::<u16>(&g, 10, mono, sub, mc, w, h, n as u64),
                _ => check::<u16>(&g, 12, mono, sub, mc, w, h, n as u64),
            }
        }
    }

    #[test]
    fn overlap_and_chroma_from_luma() {
        let mut rng = Lcg(77);
        for overlap in [false, true] {
            for cfl in [false, true] {
                for sub in [(false, false), (true, false), (true, true)] {
                    let mut g = random_params(&mut rng, false, sub);
                    g.y_count = 3;
                    g.y_points[..3].copy_from_slice(&[[0, 40], [128, 200], [255, 90]]);
                    g.overlap = overlap;
                    g.chroma_from_luma = cfl;
                    if cfl {
                        g.cb_count = 0;
                        g.cr_count = 0;
                    } else {
                        g.cb_count = 1;
                        g.cb_points[0] = [50, 120];
                        g.cr_count = 2;
                        g.cr_points[..2].copy_from_slice(&[[10, 30], [200, 250]]);
                    }
                    check::<u8>(&g, 8, false, sub, 1, 97, 100, 9);
                    check::<u16>(&g, 10, false, sub, 1, 97, 100, 10);
                }
            }
        }
    }

    #[test]
    fn clip_ranges() {
        let mut rng = Lcg(8);
        for bd in [8u32, 10, 12] {
            for mc in [0u8, 1] {
                let mut g = random_params(&mut rng, false, (true, true));
                g.y_count = 1;
                g.y_points[0] = [0, 255];
                g.chroma_from_luma = true;
                g.scaling_shift_minus8 = 0;
                g.clip_to_restricted = true;
                let (w, h) = (48, 40);
                let mut src: Vec<Plane<u16>> = (0..3).map(|_| Plane::new(w, h)).collect();
                for (i, s) in src.iter_mut().enumerate() {
                    for (j, v) in s.data.iter_mut().enumerate() {
                        *v = if (i + j) % 2 == 0 { 0 } else { ((1 << bd) - 1) as u16 };
                    }
                }
                let mut dst: Vec<Plane<u16>> = (0..3).map(|_| Plane::new(w, h)).collect();
                let refs = [RefPlane::new(&src[0]), RefPlane::new(&src[1]), RefPlane::new(&src[2])];
                let (d0, rest) = dst.split_at_mut(1);
                let (d1, d2) = rest.split_at_mut(1);
                apply(&g, bd, false, (true, true), mc, w, h, refs, [d0[0].view(), d1[0].view(), d2[0].view()]);
                let s = bd - 8;
                let max_c = if mc == MC_IDENTITY { 235 << s } else { 240 << s };
                assert!(dst[0].data.iter().all(|&v| (16 << s..=235 << s).contains(&(v as i32))));
                for d in &dst[1..] {
                    let vis: Vec<i32> =
                        (0..h / 2).flat_map(|y| (0..w / 2).map(move |x| d.at(x, y) as i32)).collect();
                    assert!(vis.iter().all(|&v| (16 << s..=max_c).contains(&v)));
                    assert!(vis.contains(&max_c));
                }
                check::<u16>(&g, bd, false, (true, true), mc, 33, 17, 4);
            }
        }
    }

    #[test]
    fn strips_are_independent() {
        let mut rng = Lcg(19);
        let sub = (true, true);
        let mut g = random_params(&mut rng, false, sub);
        g.y_count = 2;
        g.y_points[..2].copy_from_slice(&[[0, 80], [255, 160]]);
        g.overlap = true;
        let (w, h) = (90, 100);
        let src: Vec<Plane<u8>> = (0..3)
            .map(|p| {
                let (pw, ph) = plane_size(p, w, h, sub);
                let mut s = Plane::new(pw, ph);
                s.data.iter_mut().for_each(|v| *v = rng.below(256) as u8);
                s
            })
            .collect();
        let run = |order: &[usize]| {
            let mut dst: Vec<Plane<u8>> = src.iter().map(|s| Plane::new(s.width, s.height)).collect();
            let gr = Grain::new(&g, 8, false, sub, 1, w, h);
            let refs = [RefPlane::new(&src[0]), RefPlane::new(&src[1]), RefPlane::new(&src[2])];
            let (d0, rest) = dst.split_at_mut(1);
            let (d1, d2) = rest.split_at_mut(1);
            let views = [d0[0].view(), d1[0].view(), d2[0].view()];
            for &k in order {
                // A fresh scratch per strip, as another thread would have.
                gr.apply_strip(k, &refs, &views, &mut GrainScratch::default());
            }
            dst.iter().map(|d| d.data.clone()).collect::<Vec<_>>()
        };
        assert_eq!(run(&[0, 1, 2, 3]), run(&[3, 1, 0, 2]));
    }
}
