//! The upscaling process (superres): widens each row of a frame from
//! `FrameWidth` to `UpscaledWidth` with an 8-tap filter.
//!
//! Rows are independent: [`upscale_rows`] reads and writes only the rows it
//! is given.

#![allow(dead_code)]

use super::common::*;

const SUPERRES_SCALE_BITS: u32 = 14;
const SUPERRES_SCALE_MASK: i64 = (1 << SUPERRES_SCALE_BITS) - 1;
const SUPERRES_EXTRA_BITS: u32 = 8;
const SUPERRES_FILTER_TAPS: usize = 8;
const SUPERRES_FILTER_OFFSET: i64 = 3;
const FILTER_BITS: u32 = 7;

/// `Upscale_Filter`.
const UPSCALE_FILTER: [[i16; SUPERRES_FILTER_TAPS]; 64] = [
    [0, 0, 0, 128, 0, 0, 0, 0], [0, 0, -1, 128, 2, -1, 0, 0],
    [0, 1, -3, 127, 4, -2, 1, 0], [0, 1, -4, 127, 6, -3, 1, 0],
    [0, 2, -6, 126, 8, -3, 1, 0], [0, 2, -7, 125, 11, -4, 1, 0],
    [-1, 2, -8, 125, 13, -5, 2, 0], [-1, 3, -9, 124, 15, -6, 2, 0],
    [-1, 3, -10, 123, 18, -6, 2, -1], [-1, 3, -11, 122, 20, -7, 3, -1],
    [-1, 4, -12, 121, 22, -8, 3, -1], [-1, 4, -13, 120, 25, -9, 3, -1],
    [-1, 4, -14, 118, 28, -9, 3, -1], [-1, 4, -15, 117, 30, -10, 4, -1],
    [-1, 5, -16, 116, 32, -11, 4, -1], [-1, 5, -16, 114, 35, -12, 4, -1],
    [-1, 5, -17, 112, 38, -12, 4, -1], [-1, 5, -18, 111, 40, -13, 5, -1],
    [-1, 5, -18, 109, 43, -14, 5, -1], [-1, 6, -19, 107, 45, -14, 5, -1],
    [-1, 6, -19, 105, 48, -15, 5, -1], [-1, 6, -19, 103, 51, -16, 5, -1],
    [-1, 6, -20, 101, 53, -16, 6, -1], [-1, 6, -20, 99, 56, -17, 6, -1],
    [-1, 6, -20, 97, 58, -17, 6, -1], [-1, 6, -20, 95, 61, -18, 6, -1],
    [-2, 7, -20, 93, 64, -18, 6, -2], [-2, 7, -20, 91, 66, -19, 6, -1],
    [-2, 7, -20, 88, 69, -19, 6, -1], [-2, 7, -20, 86, 71, -19, 6, -1],
    [-2, 7, -20, 84, 74, -20, 7, -2], [-2, 7, -20, 81, 76, -20, 7, -1],
    [-2, 7, -20, 79, 79, -20, 7, -2], [-1, 7, -20, 76, 81, -20, 7, -2],
    [-2, 7, -20, 74, 84, -20, 7, -2], [-1, 6, -19, 71, 86, -20, 7, -2],
    [-1, 6, -19, 69, 88, -20, 7, -2], [-1, 6, -19, 66, 91, -20, 7, -2],
    [-2, 6, -18, 64, 93, -20, 7, -2], [-1, 6, -18, 61, 95, -20, 6, -1],
    [-1, 6, -17, 58, 97, -20, 6, -1], [-1, 6, -17, 56, 99, -20, 6, -1],
    [-1, 6, -16, 53, 101, -20, 6, -1], [-1, 5, -16, 51, 103, -19, 6, -1],
    [-1, 5, -15, 48, 105, -19, 6, -1], [-1, 5, -14, 45, 107, -19, 6, -1],
    [-1, 5, -14, 43, 109, -18, 5, -1], [-1, 5, -13, 40, 111, -18, 5, -1],
    [-1, 4, -12, 38, 112, -17, 5, -1], [-1, 4, -12, 35, 114, -16, 5, -1],
    [-1, 4, -11, 32, 116, -16, 5, -1], [-1, 4, -10, 30, 117, -15, 4, -1],
    [-1, 3, -9, 28, 118, -14, 4, -1], [-1, 3, -9, 25, 120, -13, 4, -1],
    [-1, 3, -8, 22, 121, -12, 4, -1], [-1, 3, -7, 20, 122, -11, 3, -1],
    [-1, 2, -6, 18, 123, -10, 3, -1], [0, 2, -6, 15, 124, -9, 3, -1],
    [0, 2, -5, 13, 125, -8, 2, -1], [0, 1, -4, 11, 125, -7, 2, 0],
    [0, 1, -3, 8, 126, -6, 2, 0], [0, 1, -3, 6, 127, -4, 1, 0],
    [0, 1, -2, 4, 127, -3, 1, 0], [0, 0, -1, 2, 128, -1, 0, 0],
];

/// The upscaling of one plane: what the spec works out before its loops.
#[derive(Clone, Copy, Debug)]
pub(crate) struct UpscalePlane {
    /// `downscaledPlaneW` and `upscaledPlaneW`.
    pub down_w: usize,
    pub up_w: usize,
    /// `Round2(FrameHeight, subY)`: rows of the plane.
    pub plane_h: usize,
    step_x: i64,
    initial_subpel_x: i64,
    /// `maxX`: the last column read, `(MiCols >> subX) * 4 - 1`.
    max_x: usize,
}

impl UpscalePlane {
    /// For a plane with the given subsampling: `frame_width` is the
    /// (downscaled) `FrameWidth`, `mi_cols` the `MiCols` worked out from it.
    /// The spec requires `upscaled_width > frame_width`; any sizes are
    /// accepted without panicking.
    pub fn new(
        frame_width: usize,
        frame_height: usize,
        upscaled_width: usize,
        mi_cols: usize,
        sub_x: u32,
        sub_y: u32,
    ) -> Self {
        let down_w = (frame_width + ((1 << sub_x) >> 1)) >> sub_x;
        let up_w = (upscaled_width + ((1 << sub_x) >> 1)) >> sub_x;
        let plane_h = (frame_height + ((1 << sub_y) >> 1)) >> sub_y;
        let (d, u) = (down_w as i64, (up_w as i64).max(1));
        let step_x = ((d << SUPERRES_SCALE_BITS) + u / 2) / u;
        let err = u * step_x - (d << SUPERRES_SCALE_BITS);
        let initial_subpel_x = ((-((u - d) << (SUPERRES_SCALE_BITS - 1)) + u / 2) / u
            + (1 << (SUPERRES_EXTRA_BITS - 1))
            - err / 2)
            & SUPERRES_SCALE_MASK;
        let mi_w = mi_cols >> sub_x;
        let max_x = (mi_w * 4).max(1) - 1;
        Self { down_w, up_w, plane_h, step_x, initial_subpel_x, max_x }
    }

    /// Columns of the input a row reads: `0 ..= maxX`.
    pub fn input_width(&self) -> usize {
        self.max_x + 1
    }
}

/// Upscales rows `y0 .. y1` of one plane from `inp` into `out`: reads
/// `input_width()` samples of each input row, writes `up_w` samples of each
/// output row. `inp` and `out` are separate buffers.
pub(crate) fn upscale_rows<P: Pixel>(
    inp: RefPlane<P>,
    out: PlaneMut<P>,
    up: &UpscalePlane,
    bit_depth: u32,
    y0: usize,
    y1: usize,
) {
    if up.up_w == 0 {
        return;
    }
    let max_v = (1i32 << bit_depth) - 1;
    // Each row padded by PAD copies of its ends, so that every tap reads
    // the buffer where the spec clamps its position.
    const PAD: i64 = 4 + SUPERRES_FILTER_OFFSET;
    let last_src = (-(1i64 << SUPERRES_SCALE_BITS) + up.initial_subpel_x + (up.up_w as i64 - 1) * up.step_x)
        >> SUPERRES_SCALE_BITS;
    let len = (up.max_x as i64 + 1).max(last_src + 5) + 2 * PAD;
    let mut line = vec![0i32; len as usize];
    for y in y0..y1 {
        let src = &inp.row(0, y)[..=up.max_x];
        let (l, rest) = line.split_at_mut(PAD as usize);
        l.fill(src[0].get());
        let (mid, r) = rest.split_at_mut(src.len());
        for (d, s) in mid.iter_mut().zip(src) {
            *d = s.get();
        }
        r.fill(src[up.max_x].get());
        // SAFETY: Only this call writes this row of `out`.
        let dst = unsafe { out.row_mut(0, y, up.up_w) };
        let mut src_x = -(1i64 << SUPERRES_SCALE_BITS) + up.initial_subpel_x;
        for d in dst.iter_mut() {
            let px = (src_x >> SUPERRES_SCALE_BITS) + PAD - SUPERRES_FILTER_OFFSET;
            let filter = &UPSCALE_FILTER[((src_x & SUPERRES_SCALE_MASK) >> SUPERRES_EXTRA_BITS) as usize];
            let taps = &line[px as usize..px as usize + SUPERRES_FILTER_TAPS];
            let mut sum = 0;
            for k in 0..SUPERRES_FILTER_TAPS {
                sum += taps[k] * filter[k] as i32;
            }
            *d = P::new(round2(sum, FILTER_BITS).clamp(0, max_v));
            src_x += up.step_x;
        }
    }
}

/// Upscales every row of one plane.
pub(crate) fn upscale_plane<P: Pixel>(inp: RefPlane<P>, out: PlaneMut<P>, up: &UpscalePlane, bit_depth: u32) {
    upscale_rows(inp, out, up, bit_depth, 0, up.plane_h);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The spec's upscaling of one plane, over rows of i32.
    #[allow(clippy::too_many_arguments)]
    fn spec_upscale(
        frame: &[Vec<i32>],
        frame_width: i64,
        frame_height: i64,
        upscaled_width: i64,
        mi_cols: i64,
        sub_x: u32,
        sub_y: u32,
        bit_depth: u32,
    ) -> Vec<Vec<i32>> {
        let r2 = |x: i64, n: u32| if n == 0 { x } else { (x + (1 << (n - 1))) >> n };
        let down = r2(frame_width, sub_x);
        let upw = r2(upscaled_width, sub_x);
        let plane_h = r2(frame_height, sub_y);
        let step_x = ((down << 14) + (upw / 2)) / upw;
        let err = (upw * step_x) - (down << 14);
        let mut init = (-((upw - down) << 13) + upw / 2) / upw + (1 << 7) - err / 2;
        init &= (1 << 14) - 1;
        let mi_w = mi_cols >> sub_x;
        let max_x = mi_w * 4 - 1;
        let mut out = vec![vec![0; upw as usize]; plane_h as usize];
        for y in 0..plane_h as usize {
            for x in 0..upw {
                let src_x = -(1 << 14) + init + x * step_x;
                let px = src_x >> 14;
                let sub = (src_x & ((1 << 14) - 1)) >> 8;
                let mut sum = 0i64;
                for k in 0..8 {
                    let sx = (px + (k - 3)).clamp(0, max_x);
                    sum += frame[y][sx as usize] as i64 * UPSCALE_FILTER[sub as usize][k as usize] as i64;
                }
                out[y][x as usize] = r2(sum, 7).clamp(0, (1 << bit_depth) - 1) as i32;
            }
        }
        out
    }

    fn check<P: Pixel>(upscaled_width: usize, denom: usize, frame_height: usize, sub: (u32, u32), bd: u32, seed: u64) {
        let frame_width = (upscaled_width * 8 + denom / 2) / denom;
        let mi_cols = 2 * ((frame_width + 7) >> 3);
        let up = UpscalePlane::new(frame_width, frame_height, upscaled_width, mi_cols, sub.0, sub.1);
        let in_w = up.input_width();
        let mut s = seed;
        let max = (1u64 << bd) - 1;
        let frame: Vec<Vec<i32>> = (0..up.plane_h)
            .map(|_| {
                (0..in_w)
                    .map(|_| {
                        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let v = (s >> 33) % (max + 1);
                        if (s >> 20) & 7 == 0 { if v & 1 == 0 { 0 } else { max as i32 } } else { v as i32 }
                    })
                    .collect()
            })
            .collect();
        let mut inp = Plane::<P>::new(in_w + 3, up.plane_h + 1);
        for (y, row) in frame.iter().enumerate() {
            for (x, &v) in row.iter().enumerate() {
                inp.data[y * inp.stride + x] = P::new(v);
            }
        }
        let mut out = Plane::<P>::new(up.up_w + 2, up.plane_h + 1);
        upscale_plane(RefPlane::new(&inp), out.view(), &up, bd);
        let want = spec_upscale(
            &frame,
            frame_width as i64,
            frame_height as i64,
            upscaled_width as i64,
            mi_cols as i64,
            sub.0,
            sub.1,
            bd,
        );
        for (y, row) in want.iter().enumerate() {
            for (x, &v) in row.iter().enumerate() {
                assert_eq!(out.at(x, y).get(), v, "({x}, {y}) of {upscaled_width} / {denom}, sub {sub:?}");
            }
        }
    }

    #[test]
    fn matches_spec() {
        let mut seed = 1;
        for &w in &[16usize, 17, 33, 97, 128, 255, 640, 1001] {
            for denom in 9..=16 {
                for sub in [(0, 0), (1, 1), (1, 0)] {
                    seed += 1;
                    check::<u8>(w, denom, 5, sub, 8, seed);
                    check::<u16>(w, denom, 3, sub, 10, seed);
                    check::<u16>(w, denom, 2, sub, 12, seed);
                }
            }
        }
    }

    #[test]
    fn tiny_frames() {
        for w in 1..12 {
            for denom in 9..=16 {
                check::<u8>(w, denom, 1, (1, 1), 8, w as u64);
            }
        }
    }
}
