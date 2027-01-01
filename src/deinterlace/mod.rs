//! Motion-adaptive deinterlacing: still areas keep the woven lines, moving areas get
//! edge-based line averaging (ELA) from the kept field, blended by the amount of motion.

use crate::h264dec::Frame;

mod simd;
use simd::Vector;

/// The byte vectors every CPU of the target has.
#[cfg(target_arch = "x86_64")]
type Base = simd::Sse2;
#[cfg(target_arch = "aarch64")]
type Base = simd::Neon;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
type Base = u8;

/// Frame difference up to which a sample counts as still (noise).
const STILL: u8 = 3;
/// Comb height up to which a sample counts as clean, for a frame with no previous one.
const CLEAN: u8 = 8;
/// Steps from the woven sample to the interpolated one, a power of two.
const RAMP: u8 = 16;
/// How much better than the vertical, and than its mirror, a slant has to match to be used.
const BIAS: u8 = 20;

/// A sample: a byte, or 16 bits with the value in the top bits. The limits above count
/// in steps of the top 8 bits.
pub(crate) trait Px: Copy + Ord + Default + Send + Sync {
    /// `v`, a count of 8-bit steps, in this sample's steps.
    fn steps(v: u8) -> Self;
    /// The sample in 8-bit steps, rounded down.
    fn level(self) -> u16;
    fn abs_diff(self, o: Self) -> Self;
    fn saturating_sub(self, o: Self) -> Self;
    /// Half the sum, rounded up.
    fn mean(self, o: Self) -> Self;
    /// `self` and `o` weighted `ramp - k` to `k`.
    fn blend(self, o: Self, k: u16, ramp: u16) -> Self;
    /// [`LANES`] samples of [`interpolate`] from lines `a` and `b` that start three
    /// samples of the same component left of the first, with vectors `V` for bytes.
    #[inline(always)]
    fn run<V: Vector>(a: &[Self], b: &[Self], step: usize, out: &mut [Self; LANES]) {
        let a: [&[Self; LANES]; 7] = std::array::from_fn(|k| a[k * step..][..LANES].try_into().unwrap());
        let b: [&[Self; LANES]; 7] = std::array::from_fn(|k| b[k * step..][..LANES].try_into().unwrap());
        for (j, o) in out.iter_mut().enumerate() {
            *o = ela(&a.map(|v| v[j]), &b.map(|v| v[j]));
        }
    }
}

impl Px for u8 {
    #[inline(always)]
    fn steps(v: u8) -> Self {
        v
    }
    #[inline(always)]
    fn level(self) -> u16 {
        u16::from(self)
    }
    #[inline(always)]
    fn abs_diff(self, o: Self) -> Self {
        u8::abs_diff(self, o)
    }
    #[inline(always)]
    fn saturating_sub(self, o: Self) -> Self {
        u8::saturating_sub(self, o)
    }
    #[inline(always)]
    fn mean(self, o: Self) -> Self {
        ((u16::from(self) + u16::from(o) + 1) >> 1) as u8
    }
    #[inline(always)]
    fn blend(self, o: Self, k: u16, ramp: u16) -> Self {
        ((u16::from(self) * (ramp - k) + u16::from(o) * k + ramp / 2) / ramp) as u8
    }
    #[inline(always)]
    fn run<V: Vector>(a: &[Self], b: &[Self], step: usize, out: &mut [Self; LANES]) {
        simd::run::<V>(a, b, step, out)
    }
}

impl Px for u16 {
    #[inline(always)]
    fn steps(v: u8) -> Self {
        u16::from(v) << 8
    }
    #[inline(always)]
    fn level(self) -> u16 {
        self >> 8
    }
    #[inline(always)]
    fn abs_diff(self, o: Self) -> Self {
        u16::abs_diff(self, o)
    }
    #[inline(always)]
    fn saturating_sub(self, o: Self) -> Self {
        u16::saturating_sub(self, o)
    }
    #[inline(always)]
    fn mean(self, o: Self) -> Self {
        ((u32::from(self) + u32::from(o) + 1) >> 1) as u16
    }
    #[inline(always)]
    fn blend(self, o: Self, k: u16, ramp: u16) -> Self {
        let (k, ramp) = (u32::from(k), u32::from(ramp));
        ((u32::from(self) * (ramp - k) + u32::from(o) * k + ramp / 2) / ramp) as u16
    }
}

/// One progressive frame from the woven interlaced frame `cur`: the first field in time
/// stays, the other field's lines are kept where the picture is still against `prev` and
/// rebuilt from the kept field where it moves. `step` is 1 for luma, 2 for interleaved UV.
pub(crate) fn deinterlace<S: Px>(cur: &[S], prev: Option<&[S]>, width: usize, height: usize, step: usize, top_field_first: bool, out: &mut [S]) {
    let size = width * height;
    if size == 0 {
        return;
    }
    let (cur, out, prev, step) = (&cur[..size], &mut out[..size], prev.map(|p| &p[..size]), step.max(1));
    let rebuilt = usize::from(top_field_first);
    // Bands of rows in parallel on large pictures.
    let band = 32;
    let tasks: Vec<Box<dyn FnOnce() + Send + '_>> = out
        .chunks_mut(width * band)
        .enumerate()
        .map(|(i, o)| Box::new(move || rows(cur, prev, width, height, step, rebuilt, i * band, o)) as Box<dyn FnOnce() + Send + '_>)
        .collect();
    crate::pool::run_all(tasks);
}

/// [`deinterlace`] of the rows from `first` on, into `out`.
#[allow(clippy::too_many_arguments)]
fn rows<S: Px>(cur: &[S], prev: Option<&[S]>, width: usize, height: usize, step: usize, rebuilt: usize, first: usize, out: &mut [S]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: The CPU has AVX2.
        return unsafe { rows_avx2(cur, prev, width, height, step, rebuilt, first, out) };
    }
    rows_any::<S, Base>(cur, prev, width, height, step, rebuilt, first, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn rows_avx2<S: Px>(cur: &[S], prev: Option<&[S]>, width: usize, height: usize, step: usize, rebuilt: usize, first: usize, out: &mut [S]) {
    rows_any::<S, simd::Avx2>(cur, prev, width, height, step, rebuilt, first, out)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn rows_any<S: Px, V: Vector>(cur: &[S], prev: Option<&[S]>, width: usize, height: usize, step: usize, rebuilt: usize, first: usize, out: &mut [S]) {
    let (mut line, mut moved, mut spread) = (vec![S::default(); width], vec![S::default(); width], vec![S::default(); width]);
    for (y, o) in out.chunks_exact_mut(width).enumerate() {
        let y = first + y;
        let woven = row(cur, width, y);
        let Some((above, below)) = neighbours(y, height).filter(|_| y % 2 == rebuilt) else {
            o.copy_from_slice(woven);
            continue;
        };
        let (a, b) = (row(cur, width, above), row(cur, width, below));
        // All of one length, so the loops below vectorize.
        let (a, b, woven, moved) = (&a[..width], &b[..width], &woven[..width], &mut moved[..width]);
        let floor = match prev {
            Some(prev) => {
                let (pa, pw, pb) = (row(prev, width, above), row(prev, width, y), row(prev, width, below));
                let (pa, pw, pb) = (&pa[..width], &pw[..width], &pb[..width]);
                for (i, m) in moved.iter_mut().enumerate() {
                    *m = a[i].abs_diff(pa[i]).max(woven[i].abs_diff(pw[i])).max(b[i].abs_diff(pb[i]));
                }
                S::steps(STILL)
            }
            None => {
                // How far the woven sample sticks out past both kept neighbours, on the same side.
                for (i, m) in moved.iter_mut().enumerate() {
                    let (w, a, b) = (woven[i], a[i], b[i]);
                    *m = w.saturating_sub(a).min(w.saturating_sub(b)).max(a.saturating_sub(w).min(b.saturating_sub(w)));
                }
                S::steps(CLEAN)
            }
        };
        widen(moved, step, &mut spread);
        // Where nothing moves the rebuilt samples aren't used: the blend keeps the woven ones.
        let moving = |at: usize| spread[at..at + LANES].iter().fold(S::default(), |x, &m| x.max(m)) > floor;
        interpolate::<S, V>(a, b, step, &mut line, moving);
        let ramp = u16::from(RAMP);
        for (((o, &w), &s), &m) in o.iter_mut().zip(woven).zip(&line).zip(&spread) {
            let k = m.saturating_sub(floor).level().min(ramp);
            *o = w.blend(s, k, ramp);
        }
    }
}

/// Rebuilds the lines of the field that is not kept, in place, from the kept field alone:
/// for a field picture that has no partner.
pub(crate) fn fill_field<S: Px>(plane: &mut [S], width: usize, height: usize, step: usize, keep_bottom: bool) {
    let size = width * height;
    if size == 0 {
        return;
    }
    let (plane, step) = (&mut plane[..size], step.max(1));
    let rebuilt: Vec<usize> = (usize::from(!keep_bottom)..height).step_by(2).filter(|&y| neighbours(y, height).is_some()).collect();
    let mut lines = vec![S::default(); rebuilt.len() * width];
    {
        let (plane, band) = (&*plane, 16);
        let tasks: Vec<Box<dyn FnOnce() + Send + '_>> = lines
            .chunks_mut(width * band)
            .zip(rebuilt.chunks(band))
            .map(|(out, ys)| {
                Box::new(move || {
                    for (line, &y) in out.chunks_exact_mut(width).zip(ys) {
                        let Some((above, below)) = neighbours(y, height) else { continue };
                        fill(row(plane, width, above), row(plane, width, below), step, line);
                    }
                }) as Box<dyn FnOnce() + Send + '_>
            })
            .collect();
        crate::pool::run_all(tasks);
    }
    for (line, &y) in lines.chunks_exact(width).zip(&rebuilt) {
        plane[y * width..(y + 1) * width].copy_from_slice(line);
    }
}

/// [`interpolate`] of a whole line, with the same AVX2 choice as [`rows`].
fn fill<S: Px>(a: &[S], b: &[S], step: usize, out: &mut [S]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: The CPU has AVX2.
        return unsafe { fill_avx2(a, b, step, out) };
    }
    interpolate::<S, Base>(a, b, step, out, |_| true)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_avx2<S: Px>(a: &[S], b: &[S], step: usize, out: &mut [S]) {
    interpolate::<S, simd::Avx2>(a, b, step, out, |_| true)
}

fn row<S>(plane: &[S], width: usize, y: usize) -> &[S] {
    &plane[y * width..(y + 1) * width]
}

/// The kept lines around rebuilt line `y`: the inner one twice at the top and bottom, none
/// when the picture has a single line.
fn neighbours(y: usize, height: usize) -> Option<(usize, usize)> {
    let above = y.checked_sub(1).or((y + 1 < height).then_some(y + 1))?;
    Some((above, if y + 1 < height { y + 1 } else { above }))
}

/// Each sample's largest value over itself and its left and right neighbours.
fn widen<S: Px>(src: &[S], step: usize, dst: &mut [S]) {
    dst.copy_from_slice(src);
    let width = src.len();
    if width > step {
        for (d, &s) in dst[step..].iter_mut().zip(&src[..width - step]) {
            *d = (*d).max(s);
        }
        for (d, &s) in dst[..width - step].iter_mut().zip(&src[step..]) {
            *d = (*d).max(s);
        }
    }
}

/// Samples interpolated at once in the middle of a line.
const LANES: usize = 32;

/// The line between `a` and `b`, edge-directed: inside in runs of [`LANES`] samples from
/// shifted slices, near the left and right ends with the samples clamped to the line. A
/// run at `at` for which `wanted(at)` is false is left as it was.
#[inline(always)]
fn interpolate<S: Px, V: Vector>(a: &[S], b: &[S], step: usize, out: &mut [S], wanted: impl Fn(usize) -> bool) {
    let width = out.len();
    let (a, b) = (&a[..width], &b[..width]);
    let margin = 3 * step;
    let inner = width.saturating_sub(2 * margin);
    // The last run overlaps the one before it rather than running past the end.
    let (mut at, end) = (margin, margin + inner);
    while inner >= LANES && at < end {
        let start = at.min(end - LANES);
        if wanted(start) {
            let out: &mut [S; LANES] = (&mut out[start..start + LANES]).try_into().unwrap();
            S::run::<V>(&a[start - margin..], &b[start - margin..], step, out);
        }
        at += LANES;
    }
    let done = if inner >= LANES { margin..end } else { 0..0 };
    for i in (0..done.start).chain(done.end..width) {
        let (component, at) = (i % step, i / step);
        let last = (width - 1 - component) / step;
        let near = |v: &[S]| std::array::from_fn(|k| v[component + (at + k).saturating_sub(3).min(last) * step]);
        out[i] = ela(&near(a), &near(b));
    }
}

/// One sample between the line above, `a`, and below, `b`, each given as the seven samples
/// around it. Tries the vertical and two slants each way over three-sample windows; a slant
/// is used only when it matches clearly better than the vertical and than its mirror, the
/// steeper one only when it also beats the shallower, and the result stays within the
/// range of the six nearest samples so thin lines and noise can't make new extremes.
/// `simd::ela` is the same on byte vectors, the GPU's shader in `d3d11va` the same again.
#[inline(always)]
fn ela<S: Px>(a: &[S; 7], b: &[S; 7]) -> S {
    let mean = |x: S, y: S| x.mean(y);
    // Mismatch of a direction: the three pairs' differences, the middle one counted twice.
    let cost = |x: [S; 3], y: [S; 3]| mean(mean(x[0].abs_diff(y[0]), x[2].abs_diff(y[2])), x[1].abs_diff(y[1]));
    let vertical = cost([a[2], a[3], a[4]], [b[2], b[3], b[4]]);
    let right = cost([a[3], a[4], a[5]], [b[1], b[2], b[3]]);
    let left = cost([a[1], a[2], a[3]], [b[3], b[4], b[5]]);
    let right2 = cost([a[4], a[5], a[6]], [b[0], b[1], b[2]]);
    let left2 = cost([a[0], a[1], a[2]], [b[4], b[5], b[6]]);
    let (to_right, near, mirror) = (right < left, right.min(left), right.max(left));
    let far = if to_right { right2 } else { left2 };
    let near_value = if to_right { mean(a[4], b[2]) } else { mean(a[2], b[4]) };
    let far_value = if to_right { mean(a[5], b[1]) } else { mean(a[1], b[5]) };
    let bias = S::steps(BIAS);
    let slant = if near.saturating_sub(far) >= bias { far_value } else { near_value };
    let value = if (vertical.saturating_sub(near) >= bias) & (mirror.saturating_sub(near) >= bias) { slant } else { mean(a[3], b[3]) };
    let low = a[2].min(a[3]).min(a[4]).min(b[2]).min(b[3]).min(b[4]);
    let high = a[2].max(a[3]).max(a[4]).max(b[2]).max(b[3]).max(b[4]);
    value.max(low).min(high)
}

// Frames of the CPU decoders.

/// One progressive frame from the two fields woven in `cur`, NV12 or P010,
/// `prev` the woven frame before it.
pub(crate) fn progressive(cur: &Frame, prev: Option<&Frame>) -> Frame {
    let (w, h, tff) = (cur.width as usize, cur.rows, cur.top_field_first);
    let data = if cur.bit_depth > 8 {
        let (c, p) = (words(&cur.data), prev.map(|p| words(&p.data)));
        let mut out = vec![0u16; c.len()];
        planes(&c, p.as_deref(), w, h, tff, &mut out);
        out.iter().flat_map(|v| v.to_le_bytes()).collect()
    } else {
        let mut out = vec![0u8; cur.data.len()];
        planes(&cur.data, prev.map(|p| &p.data[..]), w, h, tff, &mut out);
        out
    };
    Frame {
        data,
        stride: cur.stride,
        rows: h,
        width: cur.width,
        height: cur.height,
        time: cur.time,
        signal: cur.signal,
        bit_depth: cur.bit_depth,
        interlaced: false,
        top_field_first: tff,
    }
}

/// A frame of which one field alone was decoded, the other rebuilt from it.
pub(crate) fn lone_field(mut f: Frame, bottom: bool) -> Frame {
    let (w, h) = (f.width as usize, f.rows);
    if f.bit_depth > 8 {
        let mut v = words(&f.data);
        let (luma, chroma) = v.split_at_mut(w * h);
        fill_field(luma, w, h, 1, bottom);
        fill_field(chroma, w, h / 2, 2, bottom);
        f.data = v.iter().flat_map(|v| v.to_le_bytes()).collect();
    } else {
        let (luma, chroma) = f.data.split_at_mut(w * h);
        fill_field(luma, w, h, 1, bottom);
        fill_field(chroma, w, h / 2, 2, bottom);
    }
    f.interlaced = false;
    f
}

/// P010 bytes as samples.
fn words(data: &[u8]) -> Vec<u16> {
    data.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect()
}

/// [`deinterlace`] of an NV12 or P010 picture `w` x `h`.
fn planes<S: Px>(cur: &[S], prev: Option<&[S]>, w: usize, h: usize, tff: bool, out: &mut [S]) {
    let (luma, chroma) = out.split_at_mut(w * h);
    deinterlace(&cur[..w * h], prev.map(|p| &p[..w * h]), w, h, 1, tff, luma);
    deinterlace(&cur[w * h..], prev.map(|p| &p[w * h..]), w, h / 2, 2, tff, chroma);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::Range;

    const LO: f32 = 16.;
    const HI: f32 = 235.;
    const W: usize = 96;
    const H: usize = 48;

    /// A pixel of `scene(x, y, t)`, box-filtered over 4x4 points.
    fn pixel(scene: &impl Fn(f32, f32, f32) -> f32, x: usize, y: usize, t: f32) -> u8 {
        let mut sum = 0.;
        for i in 0..4 {
            for j in 0..4 {
                sum += scene(x as f32 + (i as f32 + 0.5) / 4., y as f32 + (j as f32 + 0.5) / 4., t);
            }
        }
        (sum / 16.).round().clamp(0., 255.) as u8
    }

    /// Frame `n` as interlaced video with one field per time step: the first field at
    /// time 2n, the second at 2n + 1.
    fn woven(scene: &impl Fn(f32, f32, f32) -> f32, w: usize, h: usize, n: usize, tff: bool) -> Vec<u8> {
        (0..h)
            .flat_map(|y| {
                let t = (2 * n + usize::from((y % 2 == 0) != tff)) as f32;
                (0..w).map(move |x| pixel(scene, x, y, t))
            })
            .collect()
    }

    fn progressive(scene: &impl Fn(f32, f32, f32) -> f32, w: usize, h: usize, t: f32) -> Vec<u8> {
        (0..h).flat_map(|y| (0..w).map(move |x| pixel(scene, x, y, t))).collect()
    }

    /// Mean inter-line energy |2p[y] - p[y-1] - p[y+1]|.
    fn comb(p: &[u8], w: usize, rows: Range<usize>, cols: Range<usize>) -> f64 {
        let at = |x: usize, y: usize| f64::from(p[y * w + x]);
        let (mut sum, mut n) = (0., 0.);
        for y in rows {
            for x in cols.clone() {
                sum += (2. * at(x, y) - at(x, y - 1) - at(x, y + 1)).abs();
                n += 1.;
            }
        }
        sum / n
    }

    /// Mean absolute error over the rows of parity `parity`.
    fn error(p: &[u8], reference: &[u8], w: usize, rows: Range<usize>, parity: usize, cols: Range<usize>) -> f64 {
        let (mut sum, mut n) = (0., 0.);
        for y in rows.filter(|y| y % 2 == parity) {
            for x in cols.clone() {
                sum += f64::from(p[y * w + x].abs_diff(reference[y * w + x]));
                n += 1.;
            }
        }
        sum / n
    }

    /// The rebuilt lines as the plain mean of the lines above and below.
    fn vertical_average(p: &[u8], w: usize, h: usize, parity: usize) -> Vec<u8> {
        let mut out = p.to_vec();
        for y in (parity..h).step_by(2) {
            let (a, b) = neighbours(y, h).unwrap();
            for x in 0..w {
                out[y * w + x] = (u16::from(p[a * w + x]) + u16::from(p[b * w + x])).div_ceil(2) as u8;
            }
        }
        out
    }

    fn run(cur: &[u8], prev: Option<&[u8]>, w: usize, h: usize, step: usize, tff: bool) -> Vec<u8> {
        let mut out = vec![0; w * h];
        deinterlace(cur, prev, w, h, step, tff, &mut out);
        out
    }

    fn bar(speed: f32) -> impl Fn(f32, f32, f32) -> f32 {
        move |x, _, t| if (0. ..6.).contains(&(x - 10. - speed * t)) { HI } else { LO }
    }

    fn block(speed: f32) -> impl Fn(f32, f32, f32) -> f32 {
        move |x, y, t| {
            let u = x - 10. - speed * t;
            if (0. ..28.).contains(&u) && (10. ..38.).contains(&y) { 128. + 90. * (1.1 * u).sin() * (0.9 * y).cos() } else { LO }
        }
    }

    /// An edge `run` pixels across per line, moving right.
    fn diagonal(run: f32, speed: f32) -> impl Fn(f32, f32, f32) -> f32 {
        move |x, y, t| if x - run * y > 4. + speed * t { HI } else { LO }
    }

    /// Combing on the moving region: (output, woven input, progressive reference).
    fn combing(scene: &impl Fn(f32, f32, f32) -> f32, tff: bool, with_prev: bool) -> (f64, f64, f64) {
        let prev = woven(scene, W, H, 0, tff);
        let cur = woven(scene, W, H, 1, tff);
        let out = run(&cur, with_prev.then_some(&prev[..]), W, H, 1, tff);
        let reference = progressive(scene, W, H, 2.);
        let measure = |p: &[u8]| comb(p, W, 2..H - 2, 0..W);
        (measure(&out), measure(&cur), measure(&reference))
    }

    #[test]
    fn moving_bar_loses_its_combing() {
        for tff in [true, false] {
            for with_prev in [true, false] {
                for speed in [1., 2.5, 4., 7.] {
                    let (out, woven, reference) = combing(&bar(speed), tff, with_prev);
                    assert!(out <= reference + 0.5 && out < woven / 20., "{tff} {with_prev} {speed}: {out:.2} woven {woven:.2} reference {reference:.2}");
                }
            }
        }
    }

    #[test]
    fn moving_texture_loses_its_combing() {
        for tff in [true, false] {
            for with_prev in [true, false] {
                for speed in [1., 3., 6.] {
                    let (out, woven, reference) = combing(&block(speed), tff, with_prev);
                    assert!(out <= reference * 1.2 + 1. && out < woven / 2., "{tff} {with_prev} {speed}: {out:.2} woven {woven:.2} reference {reference:.2}");
                }
            }
        }
    }

    #[test]
    fn moving_diagonal_loses_its_combing() {
        for tff in [true, false] {
            for run_ in [1., 2.] {
                // A slanted edge has inter-line energy of its own, so also check the error.
                let scene = diagonal(run_, 3.);
                let (out, woven_comb, reference) = combing(&scene, tff, true);
                assert!(out <= reference * 1.2 + 0.5, "tff {tff} run {run_}: {out:.2} woven {woven_comb:.2} reference {reference:.2}");
                let prev = woven(&scene, W, H, 0, tff);
                let cur = woven(&scene, W, H, 1, tff);
                let target = progressive(&scene, W, H, 2.);
                let measure = |p: &[u8]| error(p, &target, W, 2..H - 2, usize::from(tff), 0..W);
                let (out, input) = (measure(&run(&cur, Some(&prev), W, H, 1, tff)), measure(&cur));
                assert!(out < input / 4., "tff {tff} run {run_}: error {out:.2} woven {input:.2}");
            }
        }
    }

    #[test]
    fn edges_beat_vertical_average_on_moving_diagonal() {
        for tff in [true, false] {
            for run_ in [1., 2.] {
                let scene = diagonal(run_, 3.);
                let prev = woven(&scene, W, H, 0, tff);
                let cur = woven(&scene, W, H, 1, tff);
                let out = run(&cur, Some(&prev), W, H, 1, tff);
                let reference = progressive(&scene, W, H, 2.);
                let parity = usize::from(tff);
                let plain = vertical_average(&cur, W, H, parity);
                let ela = error(&out, &reference, W, 4..H - 4, parity, 8..W - 8);
                let average = error(&plain, &reference, W, 4..H - 4, parity, 8..W - 8);
                assert!(ela < average * 0.6, "tff {tff} run {run_}: edge-directed {ela:.2} vertical average {average:.2}");
            }
        }
    }

    /// Fine static detail with one-line stripes on the left, a bar moving on the right.
    fn half_still(x: f32, y: f32, t: f32) -> f32 {
        let (xi, yi) = (x as usize, y as usize);
        if xi < 40 {
            if yi % 2 == 0 { 40. + ((xi * 7 + yi * 3) % 5) as f32 * 30. } else { 220. - (xi % 3) as f32 * 25. }
        } else if (0. ..5.).contains(&(x - 56. - 4. * t)) {
            HI
        } else {
            LO
        }
    }

    #[test]
    fn still_areas_keep_full_detail() {
        for tff in [true, false] {
            let prev = woven(&half_still, W, H, 0, tff);
            let cur = woven(&half_still, W, H, 1, tff);
            let out = run(&cur, Some(&prev), W, H, 1, tff);
            for y in 0..H {
                assert_eq!(out[y * W..y * W + 40], cur[y * W..y * W + 40], "tff {tff} row {y}");
            }
            let moving = comb(&out, W, 2..H - 2, 44..W);
            assert!(moving < comb(&cur, W, 2..H - 2, 44..W) / 20., "tff {tff}: moving part still combed, {moving:.2}");
        }
    }

    /// Two planes of `w` x `h` interleaved sample by sample, as an NV12 chroma plane.
    fn interleave(u: &[u8], v: &[u8]) -> Vec<u8> {
        u.iter().zip(v).flat_map(|(&u, &v)| [u, v]).collect()
    }

    #[test]
    fn interleaved_planes_match_separate_ones() {
        let (u_scene, v_scene) = (block(3.), diagonal(1., 2.));
        for tff in [true, false] {
            for with_prev in [true, false] {
                let (u0, u1) = (woven(&u_scene, W, H, 0, tff), woven(&u_scene, W, H, 1, tff));
                let (v0, v1) = (woven(&v_scene, W, H, 0, tff), woven(&v_scene, W, H, 1, tff));
                let (prev, cur) = (interleave(&u0, &v0), interleave(&u1, &v1));
                let both = run(&cur, with_prev.then_some(&prev[..]), 2 * W, H, 2, tff);
                let u = run(&u1, with_prev.then_some(&u0[..]), W, H, 1, tff);
                let v = run(&v1, with_prev.then_some(&v0[..]), W, H, 1, tff);
                assert!(both == interleave(&u, &v), "tff {tff} prev {with_prev}");
                let mut plane = cur.clone();
                fill_field(&mut plane, 2 * W, H, 2, !tff);
                let (mut u, mut v) = (u1.clone(), v1.clone());
                fill_field(&mut u, W, H, 1, !tff);
                fill_field(&mut v, W, H, 1, !tff);
                assert!(plane == interleave(&u, &v), "fill_field tff {tff}");
            }
        }
    }

    /// A disc and slanted lines at several angles, still.
    fn shapes(x: f32, y: f32, _: f32) -> f32 {
        let disc = (x - 30.).hypot(y - 24.) < 17.;
        let line = |run: f32, at: f32| (x - run * y - at).abs() < 1.2;
        if disc { HI } else if line(1., 40.) || line(2., 20.) || line(-1.5, 120.) || line(0.7, 70.) { 200. } else { LO + y }
    }

    #[test]
    fn fill_field_beats_line_doubling() {
        let original = progressive(&shapes, W, H, 0.);
        for keep_bottom in [false, true] {
            let parity = usize::from(!keep_bottom);
            let mut filled = original.clone();
            fill_field(&mut filled, W, H, 1, keep_bottom);
            let mut doubled = original.clone();
            for y in (parity..H).step_by(2) {
                let (src, _) = neighbours(y, H).unwrap();
                doubled.copy_within(src * W..(src + 1) * W, y * W);
            }
            let average = vertical_average(&original, W, H, parity);
            let measure = |p: &[u8]| error(p, &original, W, 2..H - 2, parity, 4..W - 4);
            let (ela, doubling, plain) = (measure(&filled), measure(&doubled), measure(&average));
            assert!(ela < plain * 0.85 && ela < doubling * 0.6, "{keep_bottom}: edge-directed {ela:.2} average {plain:.2} doubling {doubling:.2}");
            for y in (1 - parity..H).step_by(2) {
                assert_eq!(filled[y * W..(y + 1) * W], original[y * W..(y + 1) * W]);
            }
        }
    }

    #[test]
    fn tiny_sizes() {
        for w in 1..=7 {
            for h in 1..=5 {
                let cur: Vec<u8> = (0..w * h).map(|i| (i * 97 % 251) as u8).collect();
                let prev: Vec<u8> = (0..w * h).map(|i| (i * 31 % 241) as u8).collect();
                for step in [1, 2] {
                    for tff in [true, false] {
                        run(&cur, Some(&prev), w, h, step, tff);
                        run(&cur, None, w, h, step, tff);
                        let mut plane = cur.clone();
                        fill_field(&mut plane, w, h, step, tff);
                    }
                }
            }
        }
        let mut out = [7u8; 1];
        deinterlace(&[200], None, 1, 1, 1, false, &mut out);
        assert_eq!(out, [200]);
        deinterlace::<u8>(&[], None, 0, 4, 1, true, &mut []);
        fill_field::<u16>(&mut [], 3, 0, 2, true);
    }

    /// 16-bit samples, the value in the top bits, come out as bytes do, but
    /// for the odd slant that rounding turns the other way.
    #[test]
    fn wide_samples_match_bytes() {
        let wide = |p: &[u8]| -> Vec<u16> { p.iter().map(|&v| u16::from(v) << 8 | 0x80).collect() };
        let off = |w: &[u16], n: &[u8]| w.iter().zip(n).filter(|&(&w, &n)| (w >> 8).abs_diff(u16::from(n)) > 1).count();
        for tff in [true, false] {
            for scene in [&bar(3.) as &dyn Fn(f32, f32, f32) -> f32, &block(2.), &diagonal(1., 3.), &half_still] {
                let (prev, cur) = (woven(&scene, W, H, 0, tff), woven(&scene, W, H, 1, tff));
                for (step, with_prev) in [(1, true), (1, false), (2, true)] {
                    let narrow = run(&cur, with_prev.then_some(&prev[..]), W, H, step, tff);
                    let (wp, wc) = (wide(&prev), wide(&cur));
                    let mut out = vec![0u16; W * H];
                    deinterlace(&wc, with_prev.then_some(&wp[..]), W, H, step, tff, &mut out);
                    assert!(off(&out, &narrow) <= W * H / 500, "tff {tff} step {step} prev {with_prev}");
                }
                let mut plane = wide(&cur);
                fill_field(&mut plane, W, H, 1, tff);
                let mut bytes = cur.clone();
                fill_field(&mut bytes, W, H, 1, tff);
                assert!(off(&plane, &bytes) <= W * H / 500, "fill_field tff {tff}");
            }
        }
    }

    /// [`deinterlace`] one sample at a time, with every sample clamped to the line.
    fn reference<S: Px>(cur: &[S], prev: Option<&[S]>, width: usize, height: usize, step: usize, tff: bool) -> Vec<S> {
        let mut out = cur[..width * height].to_vec();
        for y in (usize::from(tff)..height).step_by(2) {
            let Some((above, below)) = neighbours(y, height) else { continue };
            for i in 0..width {
                let (line, floor) = (near(cur, width, step, above, below, i), prev.map_or(S::steps(CLEAN), |_| S::steps(STILL)));
                let (component, last) = (i % step, (width - 1 - i % step) / step);
                let mut spread = S::default();
                for at in [(i / step).saturating_sub(1), i / step, (i / step + 1).min(last)] {
                    let x = component + at * step;
                    let (a, w, b) = (cur[above * width + x], cur[y * width + x], cur[below * width + x]);
                    let moved = match prev {
                        Some(p) => a.abs_diff(p[above * width + x]).max(w.abs_diff(p[y * width + x])).max(b.abs_diff(p[below * width + x])),
                        None => w.saturating_sub(a).min(w.saturating_sub(b)).max(a.saturating_sub(w).min(b.saturating_sub(w))),
                    };
                    spread = spread.max(moved);
                }
                let k = spread.saturating_sub(floor).level().min(u16::from(RAMP));
                out[y * width + i] = cur[y * width + i].blend(line, k, u16::from(RAMP));
            }
        }
        out
    }

    /// The edge-directed sample `i` between lines `above` and `below`, samples clamped to the line.
    fn near<S: Px>(plane: &[S], width: usize, step: usize, above: usize, below: usize, i: usize) -> S {
        let (component, at, last) = (i % step, i / step, (width - 1 - i % step) / step);
        let take = |y: usize| std::array::from_fn(|k| plane[y * width + component + (at + k).saturating_sub(3).min(last) * step]);
        ela(&take(above), &take(below))
    }

    fn reference_fill<S: Px>(plane: &[S], width: usize, height: usize, step: usize, keep_bottom: bool) -> Vec<S> {
        let mut out = plane[..width * height].to_vec();
        for y in (usize::from(!keep_bottom)..height).step_by(2) {
            let Some((above, below)) = neighbours(y, height) else { continue };
            for i in 0..width {
                out[y * width + i] = near(plane, width, step, above, below, i);
            }
        }
        out
    }

    /// A noise source that is the same on every run.
    fn noise(seed: u64) -> impl FnMut() -> u64 {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        }
    }

    /// Both woven frames of a picture with flat, textured and noisy parts, some moving.
    fn mixed(w: usize, h: usize, seed: u64) -> (Vec<u8>, Vec<u8>) {
        let mut next = noise(seed);
        let (shift, mut prev, mut cur) = (next() % 9, Vec::with_capacity(w * h), Vec::with_capacity(w * h));
        for y in 0..h {
            for x in 0..w {
                let (region, r) = ((x / 24 + y / 10) % 4, next());
                let texture = |x: usize| ((x * 13 + y * 7 + (x * y) % 17) % 200 + 20) as u8;
                let (p, c) = match region {
                    0 => (texture(x), texture(x)),
                    1 => (texture(x), texture(x + shift as usize + (y % 2) * 3)),
                    2 => (r as u8, (r >> 8) as u8),
                    _ => (100 + (r % 5) as u8, 100 + ((r >> 8) % 5) as u8),
                };
                prev.push(p);
                cur.push(c);
            }
        }
        (prev, cur)
    }

    #[test]
    fn matches_the_plain_algorithm() {
        let wide = |p: &[u8], low: u8| -> Vec<u16> { p.iter().map(|&v| u16::from(v) << 8 | u16::from(low)).collect() };
        for (seed, (w, h)) in [(1, 7), (5, 3), (31, 9), (38, 12), (40, 8), (41, 11), (64, 6), (96, 48), (131, 17), (390, 33)].into_iter().enumerate() {
            let (prev, cur) = mixed(w, h, seed as u64);
            for step in [1, 2] {
                for tff in [true, false] {
                    for with_prev in [true, false] {
                        let p = with_prev.then_some(&prev[..]);
                        assert!(run(&cur, p, w, h, step, tff) == reference(&cur, p, w, h, step, tff), "{w}x{h} step {step} tff {tff} prev {with_prev}");
                        let (wp, wc) = (wide(&prev, (seed as u8).wrapping_mul(37)), wide(&cur, (seed as u8).wrapping_mul(11)));
                        let mut out = vec![0u16; w * h];
                        deinterlace(&wc, with_prev.then_some(&wp[..]), w, h, step, tff, &mut out);
                        assert!(out == reference(&wc, with_prev.then_some(&wp[..]), w, h, step, tff), "16-bit {w}x{h} step {step} tff {tff} prev {with_prev}");
                    }
                    let mut plane = cur.clone();
                    fill_field(&mut plane, w, h, step, tff);
                    assert!(plane == reference_fill(&cur, w, h, step, tff), "fill {w}x{h} step {step} tff {tff}");
                }
            }
        }
    }

    /// Every vector width the CPU runs gives the same lines.
    #[test]
    fn vector_widths_match() {
        for (seed, (w, h)) in [(40, 6), (97, 9), (390, 12)].into_iter().enumerate() {
            let (prev, cur) = mixed(w, h, seed as u64 + 50);
            for step in [1, 2] {
                for p in [Some(&prev[..]), None] {
                    let expected = reference(&cur, p, w, h, step, true);
                    let mut out = vec![0; w * h];
                    rows_any::<u8, u8>(&cur, p, w, h, step, 1, 0, &mut out);
                    assert!(out == expected, "one lane {w}x{h} step {step}");
                    rows_any::<u8, Base>(&cur, p, w, h, step, 1, 0, &mut out);
                    assert!(out == expected, "base vectors {w}x{h} step {step}");
                }
            }
        }
    }

    /// Frames a real decoder wove, deinterlaced as by the plain algorithm.
    #[test]
    fn matches_the_plain_algorithm_on_decoded_frames() {
        let frames = crate::h264dec::tests::decode_all(include_bytes!("../h264dec/testdata/mbaff.264")).unwrap();
        let mut prev: Option<&Frame> = None;
        for f in &frames {
            let (w, h) = (f.width as usize, f.rows);
            assert_eq!(f.stride, w);
            let out = super::progressive(f, prev);
            for (plane, (start, rows, step)) in [(0, h, 1), (w * h, h / 2, 2)].into_iter().enumerate() {
                let size = w * rows;
                let p = prev.map(|p| &p.data[start..start + size]);
                let expected = reference(&f.data[start..start + size], p, w, rows, step, f.top_field_first);
                assert!(out.data[start..start + size] == expected[..], "plane {plane}");
            }
            prev = Some(f);
        }
    }

    // cargo test --release --lib deinterlace::tests::speed_1080 -- --ignored --nocapture
    #[test]
    #[ignore]
    fn speed_1080() {
        let (w, h) = (1920, 1080);
        let frame = |seed: u64| -> (Vec<u8>, Vec<u8>) {
            let (mut prev, mut cur) = mixed(w, h * 3 / 2, seed);
            // Half of it still, as in most video.
            for (i, c) in cur.iter_mut().enumerate() {
                if (i % w + i / w / 3) % 400 < 200 {
                    *c = prev[i];
                }
            }
            prev.truncate(w * h * 3 / 2);
            (prev, cur)
        };
        let (prev, cur) = frame(1);
        let (other, _) = frame(2);
        let mut out = vec![0; w * h * 3 / 2];
        let mut time = |prev: Option<&[u8]>, threads: bool| {
            let rounds = 40;
            let start = std::time::Instant::now();
            for _ in 0..rounds {
                let (luma, chroma) = out.split_at_mut(w * h);
                let cur = std::hint::black_box(&cur[..]);
                if threads {
                    deinterlace(&cur[..w * h], prev.map(|p| &p[..w * h]), w, h, 1, true, luma);
                    deinterlace(&cur[w * h..], prev.map(|p| &p[w * h..]), w, h / 2, 2, true, chroma);
                } else {
                    rows(&cur[..w * h], prev.map(|p| &p[..w * h]), w, h, 1, 1, 0, luma);
                    rows(&cur[w * h..], prev.map(|p| &p[w * h..]), w, h / 2, 2, 1, 0, chroma);
                }
            }
            start.elapsed().as_secs_f64() * 1000. / f64::from(rounds)
        };
        for threads in [false, true] {
            let (half, all, none) = (time(Some(&prev), threads), time(Some(&other), threads), time(None, threads));
            let mut plane = cur.clone();
            let start = std::time::Instant::now();
            for _ in 0..40 {
                fill_field(std::hint::black_box(&mut plane[..w * h]), w, h, 1, false);
                fill_field(std::hint::black_box(&mut plane[w * h..]), w, h / 2, 2, false);
            }
            let fill = start.elapsed().as_secs_f64() * 1000. / 40.;
            let threads = if threads { crate::pool::width() } else { 1 };
            println!(
                "1920x1080 NV12, {threads} threads: half moving {half:.2} ms, all moving {all:.2} ms, \
                 no previous frame {none:.2} ms, one field {fill:.2} ms"
            );
        }
    }
}
