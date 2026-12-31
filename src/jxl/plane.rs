//! Float sample planes and the small threading helpers the decoder and
//! encoder share.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use super::Res;

#[derive(Clone, Debug, Default)]
pub(crate) struct Plane {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) data: Vec<f32>,
}

impl Plane {
    pub(crate) fn new(w: usize, h: usize) -> Self {
        Plane { w, h, data: vec![0.0; w * h] }
    }

    #[inline]
    pub(crate) fn row(&self, y: usize) -> &[f32] {
        &self.data[y * self.w..(y + 1) * self.w]
    }

    #[inline]
    pub(crate) fn row_mut(&mut self, y: usize) -> &mut [f32] {
        &mut self.data[y * self.w..(y + 1) * self.w]
    }

    /// A copy of the top-left `w` x `h`, extended by repeating the edges
    /// when larger.
    pub(crate) fn resized(&self, w: usize, h: usize) -> Plane {
        if w == self.w && h == self.h {
            return self.clone();
        }
        let mut out = Plane::new(w, h);
        if self.w == 0 || self.h == 0 {
            return out;
        }
        for y in 0..h {
            let src = self.row(y.min(self.h - 1));
            let dst = out.row_mut(y);
            let n = w.min(self.w);
            dst[..n].copy_from_slice(&src[..n]);
            let last = src[self.w - 1];
            dst[n..].fill(last);
        }
        out
    }
}

/// Reflects `x` into `0..n`, repeating the edge sample.
#[inline]
pub(crate) fn mirror(mut x: isize, n: usize) -> usize {
    let n = n as isize;
    loop {
        if x < 0 {
            x = -x - 1;
        } else if x >= n {
            x = 2 * n - 1 - x;
        } else {
            return x as usize;
        }
    }
}

pub(crate) fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(16)
}

/// Runs `f(0..n)` over a few threads; the first error wins.
pub(crate) fn par_for(n: usize, f: impl Fn(usize) -> Res<()> + Sync) -> Res<()> {
    let workers = threads().min(n);
    if workers <= 1 {
        for i in 0..n {
            f(i)?;
        }
        return Ok(());
    }
    let next = AtomicUsize::new(0);
    let failed = Mutex::new(None);
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    if let Err(e) = f(i) {
                        next.store(n, Ordering::Relaxed);
                        failed.lock().unwrap().get_or_insert(e);
                        break;
                    }
                }
            });
        }
    });
    match failed.into_inner().unwrap() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Fills `out`, `w` samples a row, in bands of rows over a few threads:
/// `f(y0, rows)` gets the first row index and the band.
/// Runs `f` for 0..n on the worker threads and collects the results in
/// order.
pub(crate) fn par_map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let out: Vec<Mutex<Option<T>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let _ = par_for(n, |i| {
        *out[i].lock().unwrap() = Some(f(i));
        Ok(())
    });
    out.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
}

pub(crate) fn par_rows(out: &mut [f32], w: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    if w == 0 || out.is_empty() {
        return;
    }
    let h = out.len() / w;
    let workers = threads();
    let band = if workers <= 1 || h * w < 1 << 15 { h } else { h.div_ceil(workers * 4).max(8) };
    if band >= h {
        f(0, out);
        return;
    }
    let chunks: Vec<(usize, &mut [f32])> =
        out.chunks_mut(band * w).enumerate().map(|(i, c)| (i * band, c)).collect();
    let jobs = Mutex::new(chunks);
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let job = jobs.lock().unwrap().pop();
                    match job {
                        Some((y0, rows)) => f(y0, rows),
                        None => break,
                    }
                }
            });
        }
    });
}
