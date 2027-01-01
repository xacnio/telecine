//! Inter prediction samples (8.4.2.2): quarter-sample luma interpolation
//! with the 6-tap filter, eighth-sample chroma interpolation, and weighted
//! sample prediction (8.4.2.3).

use super::picture::Sample;

/// Largest block: 16x16 luma.
pub(super) const MAX: usize = 16;

/// A reference plane: `data` holds whole rows of `stride` samples, at least
/// those prediction reads; `width` and `height` are the picture's.
#[derive(Clone, Copy)]
pub(super) struct Plane<'a, T> {
    pub data: &'a [T],
    /// A frame whose fields are stored apart: `data` holds the top field's
    /// rows, this the bottom field's.
    pub bottom: Option<&'a [T]>,
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

impl<'a, T: Sample> Plane<'a, T> {
    /// Line `y` of the frame.
    #[inline(always)]
    pub fn line(&self, y: usize) -> &'a [T] {
        let (data, y) = match self.bottom {
            Some(b) if y & 1 == 1 => (b, y >> 1),
            Some(_) => (self.data, y >> 1),
            None => (self.data, y),
        };
        &data[y * self.stride..y * self.stride + self.width]
    }

    /// The `w` x `h` samples from (`x`, `y`) with rows `w` apart, read in
    /// place when inside the picture, else copied to `buf`.
    #[inline(always)]
    fn source<'b>(&'b self, x: i32, y: i32, w: usize, h: usize, buf: &'b mut [T]) -> (&'b [T], usize) {
        if x >= 0 && y >= 0 && x as usize + w <= self.width && y as usize + h <= self.height && self.bottom.is_none() {
            return (&self.data[y as usize * self.stride + x as usize..], self.stride);
        }
        self.fetch(x, y, w, h, buf);
        (buf, w)
    }

    /// The `w` x `h` samples from (`x`, `y`), outside the picture taken from
    /// its nearest edge, into `out` with rows `w` apart.
    fn fetch(&self, x: i32, y: i32, w: usize, h: usize, out: &mut [T]) {
        let (mw, mh) = (self.width as i32 - 1, self.height as i32 - 1);
        for (r, row) in out.chunks_exact_mut(w).take(h).enumerate() {
            let yy = (y + r as i32).clamp(0, mh) as usize;
            let line = match self.bottom {
                Some(b) if yy & 1 == 1 => &b[(yy >> 1) * self.stride..],
                Some(_) => &self.data[(yy >> 1) * self.stride..],
                None => &self.data[yy * self.stride..],
            };
            for (c, v) in row.iter_mut().enumerate() {
                *v = line[(x + c as i32).clamp(0, mw) as usize];
            }
        }
    }
}

#[inline(always)]
fn tap<T: Sample>(a: T, b: T, c: T, d: T, e: T, f: T) -> i32 {
    a.int() - 5 * b.int() + 20 * c.int() + 20 * d.int() - 5 * e.int() + f.int()
}

const SW: usize = MAX + 5;

/// Luma prediction of a `w` x `h` block whose top left sample is at
/// (`x`, `y`) in the picture, moved by `mv` in quarter samples, into `dst`
/// (rows 16 apart). 4:4:4 chroma is predicted the same way.
#[allow(clippy::too_many_arguments)]
pub(super) fn luma<T: Sample>(p: &Plane<T>, x: i32, y: i32, mv: [i16; 2], w: usize, h: usize, dst: &mut [T; 256], max: i32) {
    let (mx, my) = (mv[0] as i32, mv[1] as i32);
    let (ix, iy) = (x + (mx >> 2), y + (my >> 2));
    let (fx, fy) = ((mx & 3) as usize, (my & 3) as usize);
    // The source with 2 samples above and left and 3 below and right.
    let mut buf = [T::default(); SW * SW];
    let (src, sw) = p.source(ix - 2, iy - 2, w + 5, h + 5, &mut buf);
    let at = |r: usize, c: usize| src[r * sw + c];
    // G at (r + 2, c + 2).
    let full = |dst: &mut [T; 256], dr: usize, dc: usize| {
        for r in 0..h {
            let base = (r + 2 + dr) * sw + 2 + dc;
            dst[r * 16..r * 16 + w].copy_from_slice(&src[base..base + w]);
        }
    };
    // Horizontal half samples in the row `dr` below: b, or s for dr = 1.
    let half_h = |out: &mut [T; 256], dr: usize| {
        for r in 0..h {
            let row = &src[(r + 2 + dr) * sw..][..w + 5];
            for c in 0..w {
                out[r * 16 + c] = T::clip((tap(row[c], row[c + 1], row[c + 2], row[c + 3], row[c + 4], row[c + 5]) + 16) >> 5, max);
            }
        }
    };
    // Vertical half samples in the column `dc` right: h, or m for dc = 1.
    let half_v = |out: &mut [T; 256], dc: usize| {
        for r in 0..h {
            for c in 0..w {
                let cc = c + 2 + dc;
                let v = tap(at(r, cc), at(r + 1, cc), at(r + 2, cc), at(r + 3, cc), at(r + 4, cc), at(r + 5, cc));
                out[r * 16 + c] = T::clip((v + 16) >> 5, max);
            }
        }
    };
    // The centre half sample j.
    let centre = |out: &mut [T; 256]| {
        let mut mid = [0i32; SW * MAX];
        for r in 0..h + 5 {
            let row = &src[r * sw..][..w + 5];
            for c in 0..w {
                mid[r * MAX + c] = tap(row[c], row[c + 1], row[c + 2], row[c + 3], row[c + 4], row[c + 5]);
            }
        }
        for r in 0..h {
            for c in 0..w {
                let m = |k: usize| mid[(r + k) * MAX + c];
                let v = m(0) - 5 * m(1) + 20 * m(2) + 20 * m(3) - 5 * m(4) + m(5);
                out[r * 16 + c] = T::clip((v + 512) >> 10, max);
            }
        }
    };
    let average = |dst: &mut [T; 256], other: &[T; 256]| {
        for r in 0..h {
            for c in 0..w {
                let i = r * 16 + c;
                dst[i] = T::of((dst[i].int() + other[i].int() + 1) >> 1);
            }
        }
    };
    let mut tmp = [T::default(); 256];
    match (fx, fy) {
        (0, 0) => full(dst, 0, 0),
        (2, 0) => half_h(dst, 0),
        (0, 2) => half_v(dst, 0),
        (2, 2) => centre(dst),
        (1, 0) | (3, 0) => {
            half_h(dst, 0);
            full(&mut tmp, 0, fx / 2);
            average(dst, &tmp);
        }
        (0, 1) | (0, 3) => {
            half_v(dst, 0);
            full(&mut tmp, fy / 2, 0);
            average(dst, &tmp);
        }
        (2, 1) | (2, 3) => {
            centre(dst);
            half_h(&mut tmp, fy / 2);
            average(dst, &tmp);
        }
        (1, 2) | (3, 2) => {
            centre(dst);
            half_v(&mut tmp, fx / 2);
            average(dst, &tmp);
        }
        _ => {
            // e, g, p, r: a horizontal and a vertical half sample.
            half_h(dst, fy / 2);
            half_v(&mut tmp, fx / 2);
            average(dst, &tmp);
        }
    }
}

/// Chroma prediction of a `w` x `h` block at (`x`, `y`) in the chroma
/// plane, moved by (`fx`, `fy`) eighths past it, into `dst` (rows 16 apart).
#[allow(clippy::too_many_arguments)]
pub(super) fn chroma<T: Sample>(p: &Plane<T>, x: i32, y: i32, fx: u32, fy: u32, w: usize, h: usize, dst: &mut [T; 256]) {
    let mut buf = [T::default(); (MAX / 2 + 1) * (MAX + 1)];
    let (src, sw) = p.source(x, y, w + 1, h + 1, &mut buf);
    if fx == 0 && fy == 0 {
        for (r, d) in dst.as_chunks_mut::<16>().0.iter_mut().take(h).enumerate() {
            d[..w].copy_from_slice(&src[r * sw..][..w]);
        }
        return;
    }
    let (a, b, c, d) = (((8 - fx) * (8 - fy)) as i32, (fx * (8 - fy)) as i32, ((8 - fx) * fy) as i32, (fx * fy) as i32);
    for (r, out) in dst.as_chunks_mut::<16>().0.iter_mut().take(h).enumerate() {
        let (top, bottom) = (&src[r * sw..][..w + 1], &src[(r + 1) * sw..][..w + 1]);
        for ((o, t), u) in out[..w].iter_mut().zip(top.windows(2)).zip(bottom.windows(2)) {
            let v = a * t[0].int() + b * t[1].int() + c * u[0].int() + d * u[1].int();
            *o = T::of((v + 32) >> 6);
        }
    }
}

/// How the predictions of a block from list 0 and list 1 combine.
#[derive(Clone, Copy)]
pub(super) enum Weighting {
    /// Plain prediction, averaged when both lists predict.
    Default,
    /// 8-449 to 8-451: logWD, then weight and offset of each list, the
    /// offsets scaled to the bit depth.
    Explicit { log_wd: u32, w: [i32; 2], o: [i32; 2] },
}

/// Writes the prediction of a `w` x `h` block to `out` (rows `stride`
/// apart) from `p0` and/or `p1` (rows 16 apart).
#[allow(clippy::too_many_arguments)]
pub(super) fn combine<T: Sample>(p0: Option<&[T; 256]>, p1: Option<&[T; 256]>, wt: Weighting, w: usize, h: usize, out: &mut [T], stride: usize, max: i32) {
    match w {
        16 => combine_rows::<T, 16>(p0, p1, wt, h, out, stride, max),
        8 => combine_rows::<T, 8>(p0, p1, wt, h, out, stride, max),
        4 => combine_rows::<T, 4>(p0, p1, wt, h, out, stride, max),
        _ => combine_rows::<T, 2>(p0, p1, wt, h, out, stride, max),
    }
}

#[inline(always)]
fn combine_rows<T: Sample, const W: usize>(p0: Option<&[T; 256]>, p1: Option<&[T; 256]>, wt: Weighting, h: usize, out: &mut [T], stride: usize, max: i32) {
    let rows = out.chunks_mut(stride).take(h).map(|r| <&mut [T; W]>::try_from(&mut r[..W]).unwrap());
    fn src<T, const W: usize>(p: &[T; 256]) -> impl Iterator<Item = &[T; W]> {
        p.as_chunks::<16>().0.iter().map(|r| <&[T; W]>::try_from(&r[..W]).unwrap())
    }
    match (p0, p1, wt) {
        (Some(a), Some(b), Weighting::Default) => {
            for ((o, a), b) in rows.zip(src::<T, W>(a)).zip(src::<T, W>(b)) {
                for i in 0..W {
                    o[i] = T::of((a[i].int() + b[i].int() + 1) >> 1);
                }
            }
        }
        (Some(a), None, Weighting::Default) | (None, Some(a), Weighting::Default) => {
            for (o, a) in rows.zip(src::<T, W>(a)) {
                *o = *a;
            }
        }
        (Some(a), Some(b), Weighting::Explicit { log_wd, w: ws, o }) => {
            let round = 1 << log_wd;
            let offset = (o[0] + o[1] + 1) >> 1;
            for ((out, a), b) in rows.zip(src::<T, W>(a)).zip(src::<T, W>(b)) {
                for i in 0..W {
                    out[i] = T::clip(((a[i].int() * ws[0] + b[i].int() * ws[1] + round) >> (log_wd + 1)) + offset, max);
                }
            }
        }
        (Some(a), None, Weighting::Explicit { log_wd, w: ws, o }) | (None, Some(a), Weighting::Explicit { log_wd, w: ws, o }) => {
            let k = p0.is_none() as usize;
            let (wk, ok) = (ws[k], o[k]);
            // logWD 0 adds no rounding and shifts by nothing.
            let round = (1 << log_wd) >> 1;
            for (out, a) in rows.zip(src::<T, W>(a)) {
                for i in 0..W {
                    out[i] = T::clip(((a[i].int() * wk + round) >> log_wd) + ok, max);
                }
            }
        }
        (None, None, _) => {}
    }
}
