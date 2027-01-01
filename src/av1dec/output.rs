//! Giving pictures out: film grain, then NV12 or P010.

use std::sync::Arc;

use super::common::*;
use super::{grain, Av1Decoder, Depth, Pic, Picture};
use crate::av1::FilmGrain;
use crate::video_decode::DecodedFrame;

impl Av1Decoder {
    /// The picture as shown: with film grain when the stream asks for it.
    pub(super) fn grained<P: Depth>(&self, pic: &Arc<Picture<P>>, g: &FilmGrain) -> Arc<Picture<P>> {
        if !self.grain || !g.apply || pic.width == 0 || pic.height == 0 {
            return pic.clone();
        }
        let seq = self.parser.sequence.unwrap_or_default();
        let mut out = Picture::<P>::new(pic.width, pic.height, pic.ss, pic.mono, pic.bit_depth, 2);
        let src = std::array::from_fn(|i| RefPlane::new(&pic.planes[i]));
        let dst = out.views();
        let subsampling = (pic.ss.0 == 1, pic.ss.1 == 1);
        let g = grain::Grain::new(g, pic.bit_depth as u32, pic.mono, subsampling, seq.signal.matrix, pic.width, pic.height);
        let strips = g.strips();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = || {
            let mut scratch = grain::GrainScratch::default();
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= strips {
                    break;
                }
                g.apply_strip(k, &src, &dst, &mut scratch);
            }
        };
        let width = crate::pool::width().min(self.threads).min(strips).max(1);
        let work = &work;
        let tasks: Vec<Box<dyn FnOnce() + Send + '_>> =
            (0..width).map(|_| Box::new(work) as Box<dyn FnOnce() + Send>).collect();
        crate::pool::run_all(tasks);
        Arc::new(out)
    }

    /// The picture as NV12, or P010 above 8 bits, chroma brought to 4:2:0.
    pub(super) fn output<P: Depth>(&mut self, pic: &Arc<Picture<P>>, g: &FilmGrain, time: i64) -> (DecodedFrame, Pic) {
        let pic = self.grained(pic, g);
        let seq = self.parser.sequence.unwrap_or_default();
        let mut frame = nv12(&pic, time, self.threads);
        frame.full_range = seq.signal.full_range;
        frame.matrix = seq.signal.matrix;
        frame.primaries = seq.signal.primaries;
        frame.transfer = seq.signal.transfer;
        (frame, P::wrap(pic))
    }
}

fn nv12<P: Pixel>(pic: &Picture<P>, time: i64, threads: usize) -> DecodedFrame {
    let (w, hh) = (pic.width, pic.height);
    let shown = |n: usize| if n > 1 { n & !1 } else { n };
    if w == 0 || hh == 0 {
        return DecodedFrame::from_planes(Vec::new(), 0, 0, 0, 0, pic.bit_depth, time);
    }
    let (ew, eh) = (w.next_multiple_of(2), hh.next_multiple_of(2));
    let bytes = if pic.bit_depth > 8 { 2 } else { 1 };
    let stride = ew * bytes;
    let mut data = vec![0u8; stride * eh * 3 / 2];
    let (luma, chroma) = data.split_at_mut(stride * eh);
    // Bands of 32 luma rows and the 16 chroma rows under them, on threads.
    const ROWS: usize = 32;
    let bands = eh.div_ceil(ROWS);
    type Band<'a> = std::sync::Mutex<Option<(&'a mut [u8], &'a mut [u8])>>;
    let jobs: Vec<Band> = luma
        .chunks_mut(stride * ROWS)
        .zip(chroma.chunks_mut(stride * ROWS / 2))
        .map(|(l, c)| std::sync::Mutex::new(Some((l, c))))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = || {
        loop {
            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if k >= bands {
                break;
            }
            if let Some((l, c)) = jobs[k].lock().unwrap_or_else(|e| e.into_inner()).take() {
                for (i, out) in l.chunks_exact_mut(stride).enumerate() {
                    luma_row(pic, (k * ROWS + i).min(hh - 1), out);
                }
                for (i, out) in c.chunks_exact_mut(stride).enumerate() {
                    chroma_row(pic, k * ROWS / 2 + i, out);
                }
            }
        }
    };
    let width = crate::pool::width().min(threads).min(bands).max(1);
    let work = &work;
    let tasks: Vec<Box<dyn FnOnce() + Send + '_>> =
        (0..width).map(|_| Box::new(work) as Box<dyn FnOnce() + Send>).collect();
    crate::pool::run_all(tasks);
    DecodedFrame::from_planes(data, stride, eh, shown(w) as u32, shown(hh) as u32, pic.bit_depth, time)
}

/// Stores a sample: a byte, or a 16-bit word with the value in its top bits.
#[inline(always)]
fn put<P: Pixel>(pic: &Picture<P>, out: &mut [u8], i: usize, v: i32) {
    if pic.bit_depth > 8 {
        out[i * 2..i * 2 + 2].copy_from_slice(&((v as u16) << (16 - pic.bit_depth as u32)).to_le_bytes());
    } else {
        out[i] = v as u8;
    }
}

/// Row `y` of luma, the last column repeated to an even width.
fn luma_row<P: Pixel>(pic: &Picture<P>, y: usize, out: &mut [u8]) {
    let p = &pic.planes[0];
    let w = pic.width;
    let src = &p.data[y * p.stride..][..w];
    if pic.bit_depth > 8 {
        let shift = 16 - pic.bit_depth as u32;
        for (o, s) in out.as_chunks_mut::<2>().0.iter_mut().zip(src) {
            *o = ((s.get() as u16) << shift).to_le_bytes();
        }
    } else {
        for (o, s) in out.iter_mut().zip(src) {
            *o = s.get() as u8;
        }
    }
    if w & 1 == 1 {
        put(pic, out, w, src[w - 1].get());
    }
}

/// Row `y` of interleaved 4:2:0 chroma: grey for monochrome, other
/// subsamplings averaged down.
fn chroma_row<P: Pixel>(pic: &Picture<P>, y: usize, out: &mut [u8]) {
    let half = out.len() / if pic.bit_depth > 8 { 4 } else { 2 };
    if pic.mono {
        let grey = 1 << (pic.bit_depth - 1);
        for i in 0..2 * half {
            put(pic, out, i, grey);
        }
        return;
    }
    let (cw, ch) = pic.size(1);
    let (sx, sy) = pic.ss;
    let rows = |py: usize| {
        let py = py.min(ch - 1);
        [1, 2].map(|i| &pic.planes[i].data[py * pic.planes[i].stride..][..cw])
    };
    let (a, b) = (rows(y << (1 - sy)), rows((y << (1 - sy)) + 1 - sy));
    for x in 0..half {
        let x0 = (x << (1 - sx)).min(cw - 1);
        let x1 = ((x << (1 - sx)) + 1 - sx).min(cw - 1);
        for i in 0..2 {
            let v = match (sx, sy) {
                (1, 1) => a[i][x0].get(),
                (1, 0) => (a[i][x0].get() + b[i][x0].get() + 1) >> 1,
                _ => (a[i][x0].get() + a[i][x1].get() + b[i][x0].get() + b[i][x1].get() + 2) >> 2,
            };
            put(pic, out, 2 * x + i, v);
        }
    }
}
