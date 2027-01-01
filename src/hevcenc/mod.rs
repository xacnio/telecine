//! An HEVC encoder of still pictures, written from ITU-T H.265: one intra
//! picture of 8-bit 4:2:0 in the Main profile, for HEIC files where the
//! GPU has no encoder.
//!
//! CTBs of 64x64 split down to 8x8 CUs and 4x4 prediction blocks; each CU
//! size, the 35 luma modes (ranked by SATD, the best few coded for real),
//! the chroma mode and transform splits are chosen by rate and distortion,
//! rates counted with the contexts as CABAC adapts them. Levels come from
//! rate-distortion optimised quantisation with sign data hiding; 4x4
//! blocks may skip the transform when that costs less. The
//! deblocking filter and sample adaptive offset, its parameters chosen per
//! CTB, run as the decoder runs them. CTB rows are coded as wavefronts
//! (entropy_coding_sync), one thread a row.

mod cabac;
mod filter;
mod quant;
mod search;
mod syntax;
#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicU16, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use crate::error::{Error, Result};
use crate::h264_write::nal_unit;
use crate::hevc_write::{self, Stream};
use crate::hevcdec::cabac::{contexts, Contexts};
use crate::hevcdec::tables::chroma_qp;
use cabac::{Counter, Writer};
use filter::Planes;
use search::{Frame, Worker};
use syntax::{Ctb, InfoMap, Picture, CTB_LOG2};

/// An encoded picture.
pub(crate) struct Encoded {
    /// Annex B: VPS, SPS, PPS and the slice.
    pub stream: Vec<u8>,
    /// The decoder's output, NV12 of the visible size.
    #[cfg(test)]
    pub output: Vec<u8>,
}

/// Encodes NV12 `planes` of `size` (both even) at quantizer `qp` on up to
/// `threads` threads, 0 for one per core.
pub(crate) fn encode(planes: &[u8], size: (u32, u32), qp: u8, threads: usize) -> Result<Encoded> {
    let (vw, vh) = (size.0 as usize, size.1 as usize);
    if vw == 0 || vh == 0 || vw % 2 == 1 || vh % 2 == 1 || planes.len() < vw * vh * 3 / 2 {
        return Err(Error::Unsupported(format!("no {vw}x{vh} NV12 picture to encode")));
    }
    let qp = qp.min(51) as i32;
    let (width, height) = (vw.next_multiple_of(8), vh.next_multiple_of(8));
    let threads = match threads {
        0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
        n => n,
    };

    // Source planes padded by repeating the last row and column.
    let (luma, chroma) = planes.split_at(vw * vh);
    let mut src = [vec![0u16; width * height], vec![0u16; width * height / 4], vec![0u16; width * height / 4]];
    for y in 0..height {
        for x in 0..width {
            src[0][y * width + x] = luma[y.min(vh - 1) * vw + x.min(vw - 1)] as u16;
        }
    }
    let (cw, ch) = (width / 2, height / 2);
    for y in 0..ch {
        for x in 0..cw {
            let at = y.min(vh / 2 - 1) * vw + 2 * x.min(vw / 2 - 1);
            src[1][y * cw + x] = chroma[at] as u16;
            src[2][y * cw + x] = chroma[at + 1] as u16;
        }
    }

    let qpc = chroma_qp(qp);
    let lambda = 0.57 * 2f64.powf((qp - 12) as f64 / 3.0);
    let frame = Frame {
        width,
        height,
        wc: width.div_ceil(1 << CTB_LOG2),
        src,
        rec: std::array::from_fn(|ci| {
            let n = if ci == 0 { width * height } else { width * height / 4 };
            (0..n).map(|_| AtomicU16::new(0)).collect()
        }),
        map: InfoMap::new(width, height),
        qp,
        qpc,
        lambda,
        weight: 2f64.powf((qp - qpc) as f64 / 3.0),
    };
    let hc = height.div_ceil(1 << CTB_LOG2);
    let mut ctbs = analyse(&frame, hc, threads);

    let Frame { src, rec, map, wc, .. } = frame;
    let mut pic = Planes { width, height, p: rec.map(|plane| plane.into_iter().map(AtomicU16::into_inner).collect()) };
    filter::deblock(&mut pic, &ctbs, qp);
    filter::sao(&mut pic, &src, &mut ctbs, wc, lambda, 2f64.powf((qp - qpc) as f64 / 3.0), threads);
    let picture = Picture { width, height, map: &map, hiding: true };
    let substreams = entropy(&ctbs, &picture, wc, qp, threads);
    let stream = nal_units((vw, vh), qp, &substreams);
    Ok(Encoded {
        stream,
        #[cfg(test)]
        output: nv12(&pic, (vw, vh)),
    })
}

/// The visible part of the planes as NV12.
#[cfg(test)]
fn nv12(pic: &Planes, (vw, vh): (usize, usize)) -> Vec<u8> {
    let mut out = Vec::with_capacity(vw * vh * 3 / 2);
    for y in 0..vh {
        out.extend(pic.p[0][y * pic.width..y * pic.width + vw].iter().map(|&v| v as u8));
    }
    let cw = pic.width / 2;
    for y in 0..vh / 2 {
        for x in 0..vw / 2 {
            out.push(pic.p[1][y * cw + x] as u8);
            out.push(pic.p[2][y * cw + x] as u8);
        }
    }
    out
}

/// How far each CTB row has been coded, for the rows below to wait on.
struct Progress {
    done: Vec<AtomicUsize>,
    lock: Mutex<()>,
    changed: Condvar,
}

impl Progress {
    fn new(rows: usize) -> Self {
        Self { done: (0..rows).map(|_| AtomicUsize::new(0)).collect(), lock: Mutex::new(()), changed: Condvar::new() }
    }

    fn wait(&self, row: usize, count: usize) {
        if self.done[row].load(Ordering::Acquire) >= count {
            return;
        }
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.done[row].load(Ordering::Acquire) < count {
            guard = self.changed.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn set(&self, row: usize, count: usize) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.done[row].store(count, Ordering::Release);
        self.changed.notify_all();
    }
}

/// Lets every row go when a thread panics, so that no other waits on it.
struct Release<'a>(&'a Progress);

impl Drop for Release<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            for row in 0..self.0.done.len() {
                self.0.set(row, usize::MAX);
            }
        }
    }
}

/// Codes the CTBs, rows as wavefronts on `threads`: each CTB waits for the
/// one above and to its right, each row starts from the contexts the row
/// above had after its second CTB.
fn analyse(frame: &Frame, hc: usize, threads: usize) -> Vec<Ctb> {
    let wc = frame.wc;
    let fresh = contexts(0, frame.qp);
    let progress = Progress::new(hc);
    let saved: Vec<Mutex<Option<Contexts>>> = (0..hc).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let mut rows: Vec<(usize, Vec<Ctb>)> = std::thread::scope(|scope| {
        let work = || {
            let _release = Release(&progress);
            let mut out = Vec::new();
            loop {
                let r = next.fetch_add(1, Ordering::Relaxed);
                if r >= hc {
                    return out;
                }
                let mut ctx = fresh;
                if r > 0 && wc > 1 {
                    progress.wait(r - 1, 2);
                    ctx = saved[r - 1].lock().unwrap_or_else(|e| e.into_inner()).unwrap_or(fresh);
                }
                let mut worker = Worker::new(frame, Counter::new(ctx));
                let mut row = Vec::with_capacity(wc);
                for cx in 0..wc {
                    if r > 0 {
                        progress.wait(r - 1, (cx + 2).min(wc));
                    }
                    let cus = worker.ctb(cx, r);
                    row.push(Ctb { cus, ..Default::default() });
                    if cx == 1 {
                        *saved[r].lock().unwrap_or_else(|e| e.into_inner()) = Some(worker.est.ctx);
                    }
                    progress.set(r, cx + 1);
                }
                out.push((r, row));
            }
        };
        let handles: Vec<_> = (0..threads.clamp(1, hc)).map(|_| scope.spawn(work)).collect();
        handles.into_iter().flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    });
    rows.sort_by_key(|r| r.0);
    rows.into_iter().flat_map(|r| r.1).collect()
}

/// `f` of each row from 0 to `count` on up to `threads` threads, which take
/// the rows in order; the results in row order.
pub(super) fn rows<T: Send>(count: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut out: Vec<(usize, T)> = std::thread::scope(|scope| {
        let work = || {
            let mut out = Vec::new();
            loop {
                let r = next.fetch_add(1, Ordering::Relaxed);
                if r >= count {
                    return out;
                }
                out.push((r, f(r)));
            }
        };
        let handles: Vec<_> = (0..threads.clamp(1, count.max(1))).map(|_| scope.spawn(work)).collect();
        handles.into_iter().flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    });
    out.sort_by_key(|r| r.0);
    out.into_iter().map(|r| r.1).collect()
}

/// The substreams of the slice, one a CTB row (7.3.8.1), each row on the
/// contexts of the row above after its second CTB.
fn entropy(ctbs: &[Ctb], picture: &Picture, wc: usize, qp: i32, threads: usize) -> Vec<Vec<u8>> {
    let hc = ctbs.len() / wc;
    let fresh = contexts(0, qp);
    let progress = Progress::new(hc);
    let saved: Vec<Mutex<Contexts>> = (0..hc).map(|_| Mutex::new(fresh)).collect();
    rows(hc, threads, |r| {
        let _release = Release(&progress);
        let mut ctx = fresh;
        if r > 0 && wc > 1 {
            progress.wait(r - 1, 1);
            ctx = *saved[r - 1].lock().unwrap_or_else(|e| e.into_inner());
        }
        let mut w = Writer::new(ctx);
        for cx in 0..wc {
            let ctb = &ctbs[r * wc + cx];
            syntax::write_sao(&mut w, &ctb.sao, cx, r);
            syntax::write_quadtree(&mut w, picture, &ctb.cus, cx << CTB_LOG2, r << CTB_LOG2, CTB_LOG2);
            if cx == 1 {
                *saved[r].lock().unwrap_or_else(|e| e.into_inner()) = w.ctx;
                progress.set(r, 1);
            }
            if cx + 1 < wc || r + 1 < hc {
                // end_of_slice_segment_flag; a row's end takes end_of_subset_one_bit.
                cabac::Sink::terminate(&mut w, 0);
            }
        }
        w.finish()
    })
}

/// VPS, SPS, PPS and the IDR slice of a picture of `size`: the slice header
/// with the substreams' entry points, then the substreams, each escaped on
/// its own (each ends on a nonzero byte).
fn nal_units(size: (usize, usize), qp: i32, substreams: &[Vec<u8>]) -> Vec<u8> {
    let mut s = Stream::new(size.0 as u32, size.1 as u32, 1, false);
    s.level = hevc_write::level(s.coded_width(), s.coded_height(), 1, 0);
    s.init_qp = qp;
    s.log2_ctb = CTB_LOG2;
    s.depth_inter = syntax::MAX_TU_DEPTH;
    s.depth_intra = syntax::MAX_TU_DEPTH;
    s.amp = false;
    s.temporal_mvp = false;
    s.strong_intra_smoothing = true;
    s.sign_data_hiding = true;
    s.transform_skip = true;
    s.entropy_sync = true;
    let escaped: Vec<Vec<u8>> = substreams.iter().map(|data| nal_unit(&[], data).split_off(4)).collect();
    let sizes: Vec<u32> = escaped[..escaped.len() - 1].iter().map(|e| e.len() as u32).collect();
    let mut out = [s.vps(), s.sps(), s.pps(), s.slice_header_with_entry_points(true, 0, 0, &sizes)].concat();
    for e in escaped {
        out.extend_from_slice(&e);
    }
    out
}

/// A HEIF item of NV12 `planes` of `size` at quantizer `qp`.
pub(crate) fn heif_item(planes: &[u8], size: (u32, u32), qp: u8) -> Result<crate::heif::Item> {
    let encoded = encode(planes, size, qp, 0)?;
    let mut sets = crate::bitstream::ParameterSets::default();
    let mut data = Vec::new();
    crate::bitstream::to_sample(crate::VideoCodec::Hevc, &encoded.stream, &mut sets, &mut data);
    let config = crate::bitstream::hvcc(&sets).ok_or(Error::Unsupported("no HEVC parameter sets".into()))?;
    Ok(crate::heif::Item { config, data, coded: size })
}
