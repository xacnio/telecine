//! Inter prediction samples (8.4.2.2): quarter-sample luma interpolation
//! with the 6-tap filter, eighth-sample chroma interpolation, and weighted
//! sample prediction (8.4.2.3).

/// Largest block: 16x16 luma.
pub(super) const MAX: usize = 16;

/// A reference plane: `data` holds whole rows of `stride` samples, at least
/// those prediction reads; `width` and `height` are the picture's.
#[derive(Clone, Copy)]
pub(super) struct Plane<'a> {
    pub data: &'a [u8],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

impl Plane<'_> {
    /// The `w` x `h` samples from (`x`, `y`) with rows `w` apart, read in
    /// place when inside the picture, else copied to `buf`.
    fn source<'b>(&'b self, x: i32, y: i32, w: usize, h: usize, buf: &'b mut [u8]) -> (&'b [u8], usize) {
        if x >= 0 && y >= 0 && x as usize + w <= self.width && y as usize + h <= self.height {
            return (&self.data[y as usize * self.stride + x as usize..], self.stride);
        }
        self.fetch(x, y, w, h, buf);
        (buf, w)
    }

    /// The `w` x `h` samples from (`x`, `y`), outside the picture taken from
    /// its nearest edge, into `out` with rows `w` apart.
    fn fetch(&self, x: i32, y: i32, w: usize, h: usize, out: &mut [u8]) {
        let (mw, mh) = (self.width as i32 - 1, self.height as i32 - 1);
        for (r, row) in out.chunks_exact_mut(w).take(h).enumerate() {
            let yy = (y + r as i32).clamp(0, mh) as usize * self.stride;
            for (c, v) in row.iter_mut().enumerate() {
                *v = self.data[yy + (x + c as i32).clamp(0, mw) as usize];
            }
        }
    }
}

#[inline(always)]
fn tap(a: u8, b: u8, c: u8, d: u8, e: u8, f: u8) -> i32 {
    a as i32 - 5 * b as i32 + 20 * c as i32 + 20 * d as i32 - 5 * e as i32 + f as i32
}

#[inline(always)]
fn clip(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

const SW: usize = MAX + 5;

/// Luma prediction of a `w` x `h` block whose top left sample is at
/// (`x`, `y`) in the picture, moved by `mv` in quarter samples, into `dst`
/// (rows 16 apart).
pub(super) fn luma(p: &Plane, x: i32, y: i32, mv: [i16; 2], w: usize, h: usize, dst: &mut [u8; 256]) {
    let (mx, my) = (mv[0] as i32, mv[1] as i32);
    let (ix, iy) = (x + (mx >> 2), y + (my >> 2));
    let (fx, fy) = ((mx & 3) as usize, (my & 3) as usize);
    // The source with 2 samples above and left and 3 below and right.
    let mut buf = [0u8; SW * SW];
    let (src, sw) = p.source(ix - 2, iy - 2, w + 5, h + 5, &mut buf);
    let at = |r: usize, c: usize| src[r * sw + c];
    // G at (r + 2, c + 2).
    let full = |dst: &mut [u8; 256], dr: usize, dc: usize| {
        for r in 0..h {
            let base = (r + 2 + dr) * sw + 2 + dc;
            dst[r * 16..r * 16 + w].copy_from_slice(&src[base..base + w]);
        }
    };
    // Horizontal half samples in the row `dr` below: b, or s for dr = 1.
    let half_h = |out: &mut [u8; 256], dr: usize| {
        for r in 0..h {
            let row = &src[(r + 2 + dr) * sw..][..w + 5];
            for c in 0..w {
                out[r * 16 + c] = clip((tap(row[c], row[c + 1], row[c + 2], row[c + 3], row[c + 4], row[c + 5]) + 16) >> 5);
            }
        }
    };
    // Vertical half samples in the column `dc` right: h, or m for dc = 1.
    let half_v = |out: &mut [u8; 256], dc: usize| {
        for r in 0..h {
            for c in 0..w {
                let cc = c + 2 + dc;
                let v = tap(at(r, cc), at(r + 1, cc), at(r + 2, cc), at(r + 3, cc), at(r + 4, cc), at(r + 5, cc));
                out[r * 16 + c] = clip((v + 16) >> 5);
            }
        }
    };
    // The centre half sample j.
    let centre = |out: &mut [u8; 256]| {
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
                out[r * 16 + c] = clip((v + 512) >> 10);
            }
        }
    };
    let average = |dst: &mut [u8; 256], other: &[u8; 256]| {
        for r in 0..h {
            for c in 0..w {
                let i = r * 16 + c;
                dst[i] = ((dst[i] as u16 + other[i] as u16 + 1) >> 1) as u8;
            }
        }
    };
    let mut tmp = [0u8; 256];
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
/// plane, moved by `mv` in eighth samples, into `dst` (rows 16 apart).
pub(super) fn chroma(p: &Plane, x: i32, y: i32, mv: [i16; 2], w: usize, h: usize, dst: &mut [u8; 256]) {
    let (mx, my) = (mv[0] as i32, mv[1] as i32);
    let (ix, iy) = (x + (mx >> 3), y + (my >> 3));
    let (fx, fy) = ((mx & 7) as u32, (my & 7) as u32);
    let mut buf = [0u8; (MAX / 2 + 1) * (MAX / 2 + 1)];
    let (src, sw) = p.source(ix, iy, w + 1, h + 1, &mut buf);
    if fx == 0 && fy == 0 {
        for (r, d) in dst.as_chunks_mut::<16>().0.iter_mut().take(h).enumerate() {
            d[..w].copy_from_slice(&src[r * sw..][..w]);
        }
        return;
    }
    let (a, b, c, d) = (((8 - fx) * (8 - fy)) as u16, (fx * (8 - fy)) as u16, ((8 - fx) * fy) as u16, (fx * fy) as u16);
    for (r, out) in dst.as_chunks_mut::<16>().0.iter_mut().take(h).enumerate() {
        let (top, bottom) = (&src[r * sw..][..w + 1], &src[(r + 1) * sw..][..w + 1]);
        for ((o, t), u) in out[..w].iter_mut().zip(top.windows(2)).zip(bottom.windows(2)) {
            let v = a * t[0] as u16 + b * t[1] as u16 + c * u[0] as u16 + d * u[1] as u16;
            *o = ((v + 32) >> 6) as u8;
        }
    }
}

/// How the predictions of a block from list 0 and list 1 combine.
#[derive(Clone, Copy)]
pub(super) enum Weighting {
    /// Plain prediction, averaged when both lists predict.
    Default,
    /// 8-449 to 8-451: logWD, then weight and offset of each list.
    Explicit { log_wd: u32, w: [i32; 2], o: [i32; 2] },
}

/// Writes the prediction of a `w` x `h` block to `out` (rows `stride`
/// apart) from `p0` and/or `p1` (rows 16 apart).
pub(super) fn combine(p0: Option<&[u8; 256]>, p1: Option<&[u8; 256]>, wt: Weighting, w: usize, h: usize, out: &mut [u8], stride: usize) {
    match w {
        16 => combine_rows::<16>(p0, p1, wt, h, out, stride),
        8 => combine_rows::<8>(p0, p1, wt, h, out, stride),
        4 => combine_rows::<4>(p0, p1, wt, h, out, stride),
        _ => combine_rows::<2>(p0, p1, wt, h, out, stride),
    }
}

#[inline(always)]
fn combine_rows<const W: usize>(p0: Option<&[u8; 256]>, p1: Option<&[u8; 256]>, wt: Weighting, h: usize, out: &mut [u8], stride: usize) {
    let rows = out.chunks_mut(stride).take(h).map(|r| <&mut [u8; W]>::try_from(&mut r[..W]).unwrap());
    fn src<const W: usize>(p: &[u8; 256]) -> impl Iterator<Item = &[u8; W]> {
        p.as_chunks::<16>().0.iter().map(|r| <&[u8; W]>::try_from(&r[..W]).unwrap())
    }
    match (p0, p1, wt) {
        (Some(a), Some(b), Weighting::Default) => {
            for ((o, a), b) in rows.zip(src::<W>(a)).zip(src::<W>(b)) {
                for i in 0..W {
                    o[i] = ((a[i] as u16 + b[i] as u16 + 1) >> 1) as u8;
                }
            }
        }
        (Some(a), None, Weighting::Default) | (None, Some(a), Weighting::Default) => {
            for (o, a) in rows.zip(src::<W>(a)) {
                *o = *a;
            }
        }
        (Some(a), Some(b), Weighting::Explicit { log_wd, w: ws, o }) => {
            let round = 1 << log_wd;
            let offset = (o[0] + o[1] + 1) >> 1;
            for ((out, a), b) in rows.zip(src::<W>(a)).zip(src::<W>(b)) {
                for i in 0..W {
                    out[i] = clip(((a[i] as i32 * ws[0] + b[i] as i32 * ws[1] + round) >> (log_wd + 1)) + offset);
                }
            }
        }
        (Some(a), None, Weighting::Explicit { log_wd, w: ws, o }) | (None, Some(a), Weighting::Explicit { log_wd, w: ws, o }) => {
            let k = p0.is_none() as usize;
            let (wk, ok) = (ws[k], o[k]);
            // logWD 0 adds no rounding and shifts by nothing.
            let round = (1 << log_wd) >> 1;
            for (out, a) in rows.zip(src::<W>(a)) {
                for i in 0..W {
                    out[i] = clip(((a[i] as i32 * wk + round) >> log_wd) + ok);
                }
            }
        }
        (None, None, _) => {}
    }
}
