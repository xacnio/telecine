//! The loop filter: its level, picked per frame, and the filter itself over
//! the whole frame on many threads. Also the half-sample planes of the
//! motion search.

use super::search::Mb;
use super::{MODE_DELTAS, REF_DELTAS};
use crate::vp9enc::frame::{Picture, Plane, SharedPlane};
use crate::vp9enc::{wavefront, Speed};
use crate::webp::vp8::filter::{self, Edges, Limits};
use crate::webp::vp8::predict::B_PRED;
use crate::webp::vp8::trees::{NEARESTMV, SPLITMV, ZEROMV};

/// A first guess of the level for an AC quantizer step.
pub(super) fn guess(ac: u32) -> u8 {
    ((ac * 3).div_ceil(9) + 2).min(63) as u8
}

/// The level of one macroblock, the frame's with its deltas.
pub(super) fn mb_level(level: u8, mb: &Mb) -> u8 {
    let r = mb.info.ref_frame as usize;
    let class = match mb.info.ymode {
        B_PRED => 0,
        ZEROMV => 1,
        SPLITMV => 3,
        m if m >= NEARESTMV => 2,
        _ => 1,
    };
    let mut v = level as i32 + REF_DELTAS[r] as i32;
    if r > 0 || class == 0 {
        v += MODE_DELTAS[class] as i32;
    }
    v.clamp(0, 63) as u8
}

/// Filters macroblock (`mx`, `my`) of three planes given as windows: 20x20
/// luma and 12x12 chroma samples from four above and four to the left.
fn filter_window(y: &mut [u8; 400], u: &mut [u8; 144], v: &mut [u8; 144], lim: Limits, e: Edges) {
    filter::filter_mb(y, 20, 4 * 20 + 4, u, v, 12, 4 * 12 + 4, None, lim, e);
}

/// Filters the whole frame at `level`, rows of macroblocks in a wavefront.
pub(super) fn filter(pic: &mut Picture, mbs: &[Mb], (mbw, mbh): (usize, usize), level: u8, key: bool, threads: usize) {
    if level == 0 {
        return;
    }
    let limits: [Limits; 64] = std::array::from_fn(|l| filter::limits(l as u8, 0, key));
    let [py, pu, pv] = &mut pic.planes;
    // SAFETY: A macroblock's filter touches its own samples and four rows
    // above and columns to the left; the wavefront keeps two macroblocks
    // between the rows, so no two threads touch the same samples at once.
    let planes = unsafe { [SharedPlane::new(py), SharedPlane::new(pu), SharedPlane::new(pv)] };
    let planes = &planes;
    wavefront(threads, mbh, 1, |_| mbw, |_| (), |_, my, mx| {
        let mb = &mbs[my * mbw + mx];
        let l = mb_level(level, mb);
        if l == 0 {
            return;
        }
        let e = Edges { left: mx > 0, top: my > 0, inner: mb.inner() };
        let (mut y, mut u, mut v) = ([0u8; 400], [0u8; 144], [0u8; 144]);
        let (x0, y0) = (mx as isize * 16 - 4, my as isize * 16 - 4);
        let (c0, r0) = (mx as isize * 8 - 4, my as isize * 8 - 4);
        for r in 0..20 {
            y[r * 20..r * 20 + 20].copy_from_slice(planes[0].row(x0, y0 + r as isize, 20));
        }
        for r in 0..12 {
            u[r * 12..r * 12 + 12].copy_from_slice(planes[1].row(c0, r0 + r as isize, 12));
            v[r * 12..r * 12 + 12].copy_from_slice(planes[2].row(c0, r0 + r as isize, 12));
        }
        filter_window(&mut y, &mut u, &mut v, limits[l as usize], e);
        for r in 0..20 {
            planes[0].row_mut(x0, y0 + r as isize, 20).copy_from_slice(&y[r * 20..r * 20 + 20]);
        }
        for r in 0..12 {
            planes[1].row_mut(c0, r0 + r as isize, 12).copy_from_slice(&u[r * 12..r * 12 + 12]);
            planes[2].row_mut(c0, r0 + r as isize, 12).copy_from_slice(&v[r * 12..r * 12 + 12]);
        }
    });
}

/// Picks the level that brings a band of rows in the middle of the
/// frame closest to the source, searching around `guess`.
#[allow(clippy::too_many_arguments)]
pub(super) fn pick(
    src: &Picture,
    rec: &Picture,
    mbs: &[Mb],
    (mbw, mbh): (usize, usize),
    guess: u8,
    key: bool,
    speed: Speed,
    threads: usize,
) -> u8 {
    let fast = speed == Speed::Fast;
    let rows = if fast { (mbh / 8).max(2) } else { (mbh / 4).max(2) }.min(mbh);
    let start = (mbh - rows) / 2;
    // The band, and one row above it for the top edges.
    let first = start.saturating_sub(1);
    let (w, lines) = (mbw * 16, (start + rows - first) * 16);
    let band = |p: &Plane, sub: usize| -> Vec<u8> {
        let (w, first, lines) = (w >> sub, (first * 16) >> sub, lines >> sub);
        let mut out = Vec::with_capacity(w * lines);
        for r in 0..lines {
            let at = p.at(0, (first + r) as isize);
            out.extend_from_slice(&p.data[at..at + w]);
        }
        out
    };
    let (ry, ru, rv) = (band(&rec.planes[0], 0), band(&rec.planes[1], 1), band(&rec.planes[2], 1));
    let sy = band(&src.planes[0], 0);
    let skip = (start - first) * 16 * w;
    let err = |level: u8| -> u64 {
        let (mut y, mut u, mut v) = (ry.clone(), ru.clone(), rv.clone());
        if level > 0 {
            for my in start..start + rows {
                for mx in 0..mbw {
                    let mb = &mbs[my * mbw + mx];
                    let l = mb_level(level, mb);
                    if l == 0 {
                        continue;
                    }
                    let lim = filter::limits(l, 0, key);
                    let e = Edges { left: mx > 0, top: my > 0, inner: mb.inner() };
                    let yo = (my - first) * 16 * w + mx * 16;
                    let co = (my - first) * 8 * (w / 2) + mx * 8;
                    filter::filter_mb(&mut y, w, yo, &mut u, &mut v, w / 2, co, None, lim, e);
                }
            }
        }
        y[skip..].iter().zip(&sy[skip..]).map(|(&a, &b)| (a as i32 - b as i32).pow(2) as u64).sum()
    };
    let several = |levels: &[u8]| -> Vec<u64> {
        if threads > 1 {
            std::thread::scope(|s| {
                let handles: Vec<_> = levels.iter().map(|&l| s.spawn(move || err(l))).collect();
                handles.into_iter().map(|h| h.join().expect("filter level thread")).collect()
            })
        } else {
            levels.iter().map(|&l| err(l)).collect()
        }
    };
    let mut best = (guess, several(&[guess])[0]);
    let mut step = if fast { 4 } else { 8 };
    let mut rounds = 0;
    while step > 0 && rounds < 8 {
        rounds += 1;
        let down = best.0.saturating_sub(step);
        let up = (best.0 + step).min(63);
        let cands: Vec<u8> = [down, up].into_iter().filter(|&l| l != best.0).collect();
        let errs = several(&cands);
        let mut moved = false;
        for (&l, &e) in cands.iter().zip(&errs) {
            if e < best.1 {
                best = (l, e);
                moved = true;
            }
        }
        if !moved || fast {
            step /= 2;
        }
    }
    best.0
}

/// The six-tap filter at the half-sample position.
const HALF: [i32; 6] = [3, -16, 77, 77, -16, 3];

/// Fills `out` with the half-sample positions of a luma plane (across,
/// down, both) as the six-tap filter makes them, on `threads` threads.
pub(super) fn half_planes(src: &Plane, out: &mut [Plane; 3], threads: usize) {
    let stride = src.stride;
    let rows = src.height + 2 * src.border;
    let chunk = rows.div_ceil(threads.max(1)) * stride;
    let [h, v, hv] = out;
    std::thread::scope(|s| {
        for (i, part) in h.data.chunks_mut(chunk).enumerate() {
            s.spawn(move || {
                for (k, row) in part.chunks_mut(stride).enumerate() {
                    let at = i * chunk + k * stride;
                    let line = &src.data[at..at + stride];
                    for x in 2..stride - 3 {
                        let t = &line[x - 2..x + 4];
                        let sum: i32 = (0..6).map(|j| HALF[j] * t[j] as i32).sum();
                        row[x] = ((sum + 64) >> 7).clamp(0, 255) as u8;
                    }
                }
            });
        }
    });
    let h = &*h;
    std::thread::scope(|s| {
        for (i, (pv, phv)) in v.data.chunks_mut(chunk).zip(hv.data.chunks_mut(chunk)).enumerate() {
            s.spawn(move || {
                let mut acc = vec![0i32; stride];
                for (k, (rv, rhv)) in pv.chunks_mut(stride).zip(phv.chunks_mut(stride)).enumerate() {
                    let y = i * chunk / stride + k;
                    if y < 2 || y + 3 >= rows {
                        continue;
                    }
                    for (from, to) in [(&src.data, &mut *rv), (&h.data, &mut *rhv)] {
                        acc.fill(64);
                        for (j, &f) in HALF.iter().enumerate() {
                            let line = &from[(y + j - 2) * stride..(y + j - 1) * stride];
                            for (a, &p) in acc.iter_mut().zip(line) {
                                *a += f * p as i32;
                            }
                        }
                        for (t, &a) in to.iter_mut().zip(&acc) {
                            *t = (a >> 7).clamp(0, 255) as u8;
                        }
                    }
                }
            });
        }
    });
}
