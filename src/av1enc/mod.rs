//! AV1 still pictures on the CPU, for AVIF files where no other AV1 encoder
//! is at hand. Written from the AV1 bitstream and decoding process
//! specification: profile 0, 8-bit 4:2:0 or monochrome, a reduced still
//! picture header and one key frame of intra blocks.
//!
//! Each superblock is searched by rate and distortion: partitions (none,
//! horizontal, vertical, split, down to 4x4; from 16x16 up the quarters
//! first, the rest only when they don't split again), the luma and chroma
//! intra modes ranked by SATD with angle deltas, chroma from luma,
//! transform depths and types. Levels are chosen by rate and distortion
//! (each rounded or one less, and the end of block) at the costs of the
//! adapted CDFs. The reconstruction runs through the decoder's own
//! prediction and inverse transforms, then the deblocking filter and CDEF
//! chosen for the frame, so it matches what a decoder makes. Tiles are
//! searched and coded on threads of their own.

#![allow(clippy::needless_range_loop)] // index loops mirror the spec

mod ec;
mod fwd;
mod header;
mod tile;
#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::av1dec::cdef::{cdef_row, CdefParams};
use crate::av1dec::cdf::Cdfs;
use crate::av1dec::common::*;
use crate::av1dec::lf::{filter_frame, LfParams};
use crate::av1dec::tables::{ac_q, dc_q};
use crate::av1dec::Shared;
use crate::codec::VideoCodec;
use crate::error::{Error, Result};
use crate::image::Picture;
use header::{tile_log2, Headers, MAX_TILE_AREA_SB, MAX_TILE_WIDTH_SB};
use tile::{Bounds, Node};

/// Planes of a picture to encode: luma `width` x `height`, chroma half as
/// large rounded up (none when monochrome).
pub(crate) struct Source<'a> {
    pub width: usize,
    pub height: usize,
    pub luma: &'a [u8],
    pub luma_stride: usize,
    /// U and V, or empty for monochrome.
    pub chroma: [&'a [u8]; 2],
    pub chroma_stride: usize,
    pub mono: bool,
    /// Colour primaries, transfer and matrix for the sequence header.
    pub colour: Option<(u8, u8, u8)>,
    pub full_range: bool,
}

/// An encoded picture.
pub(crate) struct Still {
    /// The sequence header OBU.
    pub sequence: Vec<u8>,
    /// The frame OBU.
    pub frame: Vec<u8>,
    /// What a decoder makes of it, for the tests.
    #[cfg(test)]
    pub rec: [Plane<u8>; 3],
}

/// Distortion for a bit, over the square of the quantizer step.
const LAMBDA: f32 = 0.0925;

/// `plane` padded to `w` x `h` by repeating its last row and column.
fn padded(data: &[u8], stride: usize, vw: usize, vh: usize, w: usize, h: usize) -> Plane<u8> {
    let mut p = Plane::new(w, h);
    if vw == 0 || vh == 0 {
        return p;
    }
    for y in 0..h {
        let s = &data[y.min(vh - 1) * stride..][..vw];
        let row = p.row_mut(y);
        row[..vw].copy_from_slice(s);
        let last = s[vw - 1];
        row[vw..].fill(last);
    }
    p
}

fn copy(p: &Plane<u8>) -> Plane<u8> {
    Plane { data: p.data.clone(), stride: p.stride, width: p.width, height: p.height }
}

/// The tile columns and rows, log2: enough for the threads, each tile
/// kept at least 4 superblocks a side where the picture allows.
fn tile_layout(sb_cols: usize, sb_rows: usize, threads: usize) -> (u32, u32) {
    let min_cols = tile_log2(MAX_TILE_WIDTH_SB, sb_cols);
    let max_cols = tile_log2(1, sb_cols.min(64));
    let max_rows = tile_log2(1, sb_rows.min(64));
    let min_tiles = min_cols.max(tile_log2(MAX_TILE_AREA_SB, sb_rows * sb_cols));
    let (mut cols, mut rows) = (min_cols, min_tiles.saturating_sub(min_cols));
    let count = |log2: u32, n: usize| n.div_ceil(n.div_ceil(1 << log2));
    while count(cols, sb_cols) * count(rows, sb_rows) < threads {
        let (tw, th) = (sb_cols >> cols, sb_rows >> rows);
        if tw >= th && tw >= 8 && cols < max_cols {
            cols += 1;
        } else if th >= 8 && rows < max_rows {
            rows += 1;
        } else if tw >= 8 && cols < max_cols {
            cols += 1;
        } else {
            break;
        }
    }
    (cols, rows)
}

/// Starts of the uniformly spaced tiles in 4x4 units, the end last.
fn tile_starts(sbs: usize, log2: u32, mi: usize) -> Vec<usize> {
    let size = (sbs + (1 << log2) - 1) >> log2;
    let mut v: Vec<usize> = (0..sbs).step_by(size).map(|s| s * 16).collect();
    v.push(mi);
    v
}

/// Runs `job` for 0..n on up to `threads` threads.
fn parallel(threads: usize, n: usize, job: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads.min(n).max(1) {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    job(i);
                }
            });
        }
    });
}

/// CDEF over the deblocked frame.
struct Cdef<'a> {
    rec: &'a [Plane<u8>; 3],
    source: &'a [Plane<u8>; 3],
    blocks: &'a [BlockInfo],
    mi_rows: usize,
    mi_cols: usize,
    planes: usize,
    damping_minus3: u8,
    threads: usize,
}

/// Luma primary and secondary strengths (the secondary as coded) tried.
const CDEF_STRENGTHS: [(u8, u8); 16] = [
    (0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (6, 0), (8, 0), (1, 1),
    (2, 1), (3, 1), (4, 1), (6, 1), (2, 2), (4, 2), (6, 2), (8, 2),
];

impl Cdef<'_> {
    /// The filtered frame with each 64x64 block's strength index, and
    /// with `visible` sizes the squared error of each block in luma and
    /// chroma.
    fn run(
        &self,
        cdef_idx: &[i8],
        strengths: &[[u8; 4]],
        visible: Option<[(usize, usize); 2]>,
    ) -> ([Plane<u8>; 3], Vec<[u64; 2]>) {
        let pick = |i: usize| std::array::from_fn(|k| strengths.get(k).map_or(0, |s| s[i]));
        let prm = CdefParams {
            damping: self.damping_minus3 as i32 + 3,
            y_pri: pick(0),
            y_sec: pick(1),
            uv_pri: pick(2),
            uv_sec: pick(3),
            cdef_idx,
            blocks: self.blocks,
            mi_rows: self.mi_rows,
            mi_cols: self.mi_cols,
            sub_x: 1,
            sub_y: 1,
            num_planes: self.planes,
            bit_depth: 8,
        };
        let mut out: [Plane<u8>; 3] = std::array::from_fn(|p| copy(&self.rec[p]));
        let views = {
            let [a, b, c] = &mut out;
            [a.view(), b.view(), c.view()]
        };
        let inp = [0, 1, 2].map(|p| RefPlane::new(&self.rec[p]));
        let sb_cols = self.mi_cols.div_ceil(16);
        let errors: Vec<Mutex<[u64; 2]>> = (0..sb_cols * prm.fb_rows()).map(|_| Mutex::new([0; 2])).collect();
        parallel(self.threads, prm.fb_rows(), |fbr| {
            cdef_row(&inp, &views, &prm, fbr);
            let Some(visible) = visible else { return };
            let mut e = vec![[0u64; 2]; sb_cols];
            for p in 0..self.planes {
                let s = (p > 0) as usize;
                let (vw, vh) = visible[s];
                let n = 64 >> s;
                for y in fbr * n..((fbr + 1) * n).min(vh) {
                    // SAFETY: Rows this job wrote, read by it alone.
                    let a = unsafe { views[p].row(0, y, vw) };
                    for (x, (&q, &r)) in a.iter().zip(&self.source[p].row(y)[..vw]).enumerate() {
                        let d = q as i32 - r as i32;
                        e[x / n][s] += (d * d) as u64;
                    }
                }
            }
            for (i, v) in e.into_iter().enumerate() {
                *errors[fbr * sb_cols + i].lock().unwrap_or_else(|e| e.into_inner()) = v;
            }
        });
        (out, errors.into_iter().map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect())
    }

    /// `cdef_bits`, the strengths and each 64x64 block's index: each
    /// strength tried on the whole frame, then the set that leaves the
    /// least error and bits picked one at a time.
    fn choose(&self, coded: &[bool], lambda_bit: f32, visible: [(usize, usize); 2]) -> (u32, Vec<[u8; 4]>, Vec<u8>) {
        let all: Vec<i8> = coded.iter().map(|&c| if c { 0 } else { -1 }).collect();
        let errors: Vec<Vec<[u64; 2]>> = CDEF_STRENGTHS
            .iter()
            .map(|&(p, s)| self.run(&all, &[[p, s, p, s]], Some(visible)).1)
            .collect();
        let n = CDEF_STRENGTHS.len();
        let blocks: Vec<usize> = (0..coded.len()).filter(|&i| coded[i]).collect();
        let pair = |y: usize, uv: usize, b: usize| errors[y][b][0] + errors[uv][b][1];
        let mut best = (f32::INFINITY, 0u32, Vec::new());
        let mut set: Vec<(usize, usize)> = Vec::new();
        let mut current: Vec<u64> = vec![u64::MAX; coded.len()];
        for bits in 0..=3u32 {
            while set.len() < 1 << bits {
                let mut pick = (u64::MAX, (0, 0));
                for y in 0..n {
                    for uv in 0..n {
                        let total: u64 = blocks.iter().map(|&b| current[b].min(pair(y, uv, b))).sum();
                        if total < pick.0 {
                            pick = (total, (y, uv));
                        }
                    }
                }
                set.push(pick.1);
                for &b in &blocks {
                    current[b] = current[b].min(pair(pick.1.0, pick.1.1, b));
                }
            }
            let total: u64 = blocks.iter().map(|&b| current[b]).sum();
            let cost = total as f32 + lambda_bit * (bits as usize * blocks.len()) as f32;
            if cost < best.0 {
                best = (cost, bits, set.clone());
            }
        }
        let (_, bits, set) = best;
        let index = (0..coded.len())
            .map(|b| {
                if !coded[b] {
                    return 0;
                }
                (0..set.len()).min_by_key(|&k| pair(set[k].0, set[k].1, b)).unwrap_or(0) as u8
            })
            .collect();
        let strengths = set
            .iter()
            .map(|&(y, uv)| [CDEF_STRENGTHS[y].0, CDEF_STRENGTHS[y].1, CDEF_STRENGTHS[uv].0, CDEF_STRENGTHS[uv].1])
            .collect();
        (bits, strengths, index)
    }
}

/// Largest side of the pictures this encoder takes.
pub(crate) const MAX_SIDE: u32 = 16384;

/// An AVIF file of `picture` at `quality` (1 to 100, as JPEG's), its alpha,
/// if it has any, as an auxiliary picture.
pub(crate) fn avif(picture: &Picture, quality: u8) -> Result<Vec<u8>> {
    let (w, h) = (picture.width, picture.height);
    if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
        return Err(Error::Unsupported(format!("AVIF pictures are 1 to {MAX_SIDE} pixels a side here")));
    }
    let qindex = crate::heif::quantizer(VideoCodec::Av1, quality);
    let (ew, eh) = (w.next_multiple_of(2) as usize, h.next_multiple_of(2) as usize);
    let planes = crate::heif::nv12(picture, (ew as u32, eh as u32), false);
    let (luma, uv) = planes.split_at(ew * eh);
    let (u, v): (Vec<u8>, Vec<u8>) = uv.as_chunks::<2>().0.iter().map(|p| (p[0], p[1])).unzip();
    let (w, h) = (w as usize, h as usize);
    let color = Source {
        width: w,
        height: h,
        luma,
        luma_stride: ew,
        chroma: [&u, &v],
        chroma_stride: ew / 2,
        mono: false,
        colour: Some((1, 13, 1)),
        full_range: false,
    };
    let color = item(&encode(&color, qindex), (w, h))?;
    let alpha = if picture.pixels.as_chunks::<4>().0.iter().any(|p| p[3] != 255) {
        let a: Vec<u8> = picture.pixels.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
        let src = Source {
            width: w,
            height: h,
            luma: &a,
            luma_stride: w,
            chroma: [&[], &[]],
            chroma_stride: 0,
            mono: true,
            colour: None,
            full_range: true,
        };
        // Alpha a little finer than colour: edges show its errors.
        Some(item(&encode(&src, qindex - qindex / 6), (w, h))?)
    } else {
        None
    };
    Ok(crate::heif::write(VideoCodec::Av1, &color, alpha.as_ref(), (picture.width, picture.height)))
}

/// A still as a HEIF item.
fn item(still: &Still, (w, h): (usize, usize)) -> Result<crate::heif::Item> {
    let sets = crate::bitstream::ParameterSets { av1_seq: still.sequence.clone(), ..Default::default() };
    let config = crate::bitstream::av1c(&sets).ok_or_else(|| Error::Unsupported("no AV1 sequence header".into()))?;
    let data = [&still.sequence[..], &still.frame].concat();
    Ok(crate::heif::Item { config, data, coded: (w as u32, h as u32) })
}

/// Encodes a picture at quantizer index `qindex` (1 to 255).
pub(crate) fn encode(src: &Source, qindex: u8) -> Still {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(64);
    encode_with(src, qindex, threads)
}

fn encode_with(src: &Source, qindex: u8, threads: usize) -> Still {
    let qindex = qindex.max(1);
    let (w, h) = (src.width, src.height);
    let mi_cols = 2 * w.div_ceil(8);
    let mi_rows = 2 * h.div_ceil(8);
    let (sb_cols, sb_rows) = (mi_cols.div_ceil(16), mi_rows.div_ceil(16));
    let (aw, ah) = (sb_cols * 64, sb_rows * 64);
    let planes = if src.mono { 1 } else { 3 };
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let source: [Plane<u8>; 3] = std::array::from_fn(|p| match p {
        0 => padded(src.luma, src.luma_stride, w, h, aw, ah),
        _ if src.mono => Plane::new(0, 0),
        _ => padded(src.chroma[p - 1], src.chroma_stride, cw, ch, aw / 2, ah / 2),
    });
    let mut rec: [Plane<u8>; 3] = std::array::from_fn(|p| Plane::new(source[p].width, source[p].height));
    let views = {
        let [a, b, c] = &mut rec;
        [a.view(), b.view(), c.view()]
    };
    let mut blocks = vec![BlockInfo::default(); mi_rows * mi_cols];
    let grid = Grid::new(&mut blocks, mi_cols, mi_rows);
    let mut inter_tx = vec![0u8; mi_rows * mi_cols];
    let lf_rows: [usize; 3] = std::array::from_fn(|p| if p == 0 { mi_rows } else { mi_rows.div_ceil(2) });
    let lf_cols: [usize; 3] = std::array::from_fn(|p| if p == 0 { mi_cols } else { mi_cols.div_ceil(2) });
    let mut lf_tx: [Vec<u8>; 3] =
        std::array::from_fn(|p| if p < planes { vec![0u8; lf_rows[p] * lf_cols[p]] } else { Vec::new() });
    let (dcq, acq) = (dc_q(qindex as i32, 0, 8), ac_q(qindex as i32, 0, 8));
    let step = acq as f32 / 8.0;
    let frame = tile::Frame {
        src: [&source[0], &source[1], &source[2]],
        rec: views,
        width: w,
        height: h,
        mi_rows,
        mi_cols,
        planes,
        qindex,
        dc_q: dcq,
        ac_q: acq,
        lambda: LAMBDA * step * step / 256.0,
        grid,
        inter_tx: Shared::new(&mut inter_tx),
        lf_tx: {
            let [a, b, c] = &mut lf_tx;
            [Shared::new(a), Shared::new(b), Shared::new(c)]
        },
        lf_rows,
        lf_cols,
    };

    // The tiles, searched.
    let (cols_log2, rows_log2) = tile_layout(sb_cols, sb_rows, threads);
    let col_starts = tile_starts(sb_cols, cols_log2, mi_cols);
    let row_starts = tile_starts(sb_rows, rows_log2, mi_rows);
    let tile_cols = col_starts.len() - 1;
    let tiles = tile_cols * (row_starts.len() - 1);
    let bounds = |i: usize| Bounds {
        rows: (row_starts[i / tile_cols], row_starts[i / tile_cols + 1]),
        cols: (col_starts[i % tile_cols], col_starts[i % tile_cols + 1]),
    };
    let cdf = Cdfs::new(qindex);
    let searched: Vec<Mutex<Vec<Vec<Node>>>> = (0..tiles).map(|_| Mutex::new(Vec::new())).collect();
    parallel(threads, tiles, |i| {
        let b = bounds(i);
        let mut t = tile::Tile::new(&frame, b, &cdf);
        let mut sbs = Vec::new();
        for r in (b.rows.0..b.rows.1).step_by(16) {
            t.row();
            for c in (b.cols.0..b.cols.1).step_by(16) {
                sbs.push(t.sb(r, c));
            }
        }
        *searched[i].lock().unwrap_or_else(|e| e.into_inner()) = sbs;
    });

    // The deblocking filter: the levels that leave the least error.
    let visible = |p: usize| if p == 0 { (w, h) } else { (cw, ch) };
    let error = |a: &Plane<u8>, p: usize| -> u64 {
        let (vw, vh) = visible(p);
        (0..vh)
            .map(|y| {
                let pairs = a.row(y)[..vw].iter().zip(&source[p].row(y)[..vw]);
                pairs.map(|(&x, &y)| ((x as i32 - y as i32).pow(2)) as u64).sum::<u64>()
            })
            .sum()
    };
    let mut lf = LfParams {
        loop_filter_level: [0; 4],
        mi_rows,
        mi_cols,
        frame_width: w,
        frame_height: h,
        subsampling_x: 1,
        subsampling_y: 1,
        num_planes: planes,
        bit_depth: 8,
        ..Default::default()
    };
    let tx_all = [&lf_tx[0][..], &lf_tx[1][..], &lf_tx[2][..]];
    let guess = (step * 0.45).round().clamp(1.0, 63.0) as i32;
    let levels: Vec<u8> = [0, guess / 2, guess * 3 / 4, guess, guess * 5 / 4, guess * 3 / 2, guess * 2]
        .iter()
        .map(|&l| l.clamp(0, 63) as u8)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let trials: Vec<Mutex<[u64; 3]>> = levels.iter().map(|_| Mutex::new([0; 3])).collect();
    // Each trial filters a copy of the frame: no more at once than fit in about 1 GB.
    let frame_bytes = aw * ah * 3 / 2;
    parallel(threads.min((1 << 30) / frame_bytes).max(1), levels.len(), |i| {
        let l = levels[i];
        let mut planes_copy: [Plane<u8>; 3] = std::array::from_fn(|p| copy(&rec[p]));
        let views: [PlaneMut<u8>; 3] = {
            let [a, b, c] = &mut planes_copy;
            [a.view(), b.view(), c.view()]
        };
        let prm = LfParams { loop_filter_level: [l; 4], ..lf.clone() };
        filter_frame(&prm, &blocks, &tx_all, &views);
        let mut e = [0u64; 3];
        for p in 0..planes {
            e[p] = error(&planes_copy[p], p);
        }
        *trials[i].lock().unwrap_or_else(|e| e.into_inner()) = e;
    });
    let trials: Vec<[u64; 3]> = trials.into_iter().map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect();
    let best =
        |p: usize| (0..levels.len()).min_by_key(|&i| trials[i][p] + if p == 2 { trials[i][1] } else { 0 }).unwrap_or(0);
    let luma = levels[best(0)];
    let chroma = if luma == 0 { 0 } else { levels[best(2)] };
    lf.loop_filter_level = [luma, luma, chroma, chroma];
    filter_frame(&lf, &blocks, &tx_all, &views);

    // CDEF: strengths for each superblock from a few the frame signals.
    let damping_minus3 = (qindex >> 6).min(3);
    let searched: Vec<Vec<Vec<Node>>> =
        searched.into_iter().map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect();
    let coded: Vec<bool> = (0..sb_rows * sb_cols)
        .map(|i| {
            let (r, c) = ((i / sb_cols) * 16, (i % sb_cols) * 16);
            (r..(r + 16).min(mi_rows)).any(|y| (c..(c + 16).min(mi_cols)).any(|x| !frame.grid.get(y, x).skip))
        })
        .collect();
    let cdef = Cdef { rec: &rec, source: &source, blocks: &blocks, mi_rows, mi_cols, planes, damping_minus3, threads };
    let lambda_bit = LAMBDA * step * step;
    let (cdef_bits, strengths, sb_index) = cdef.choose(&coded, lambda_bit, [(w, h), (cw, ch)]);
    let cdef_idx: Vec<i8> = (0..sb_cols * sb_rows).map(|i| if coded[i] { sb_index[i] as i8 } else { -1 }).collect();
    let (final_rec, _) = cdef.run(&cdef_idx, &strengths, None);

    // The tiles, coded.
    let data: Vec<Mutex<Vec<u8>>> = (0..tiles).map(|_| Mutex::new(Vec::new())).collect();
    parallel(threads, tiles, |i| {
        let b = bounds(i);
        let mut replay = tile::Replay::new(&frame, b);
        let mut cdf = cdf.clone();
        let mut enc = ec::Encoder::new();
        let mut sbs = searched[i].iter();
        for r in (b.rows.0..b.rows.1).step_by(16) {
            replay.row();
            for c in (b.cols.0..b.cols.1).step_by(16) {
                replay.cdef = Some((cdef_bits, sb_index[(r / 16) * sb_cols + c / 16]));
                replay.sb(&mut enc, &mut cdf, sbs.next().expect("a superblock"), r, c);
            }
        }
        *data[i].lock().unwrap_or_else(|e| e.into_inner()) = enc.finish();
    });
    let data: Vec<Vec<u8>> = data.into_iter().map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner())).collect();

    let headers = Headers {
        width: w,
        height: h,
        mono: src.mono,
        full_range: src.full_range,
        colour: src.colour,
        qindex,
        filter_level: lf.loop_filter_level,
        sharpness: 0,
        cdef: (damping_minus3, cdef_bits, strengths),
        tile_cols_log2: cols_log2,
        tile_rows_log2: rows_log2,
    };
    #[cfg(not(test))]
    let _ = final_rec;
    Still {
        sequence: headers.sequence(),
        frame: headers.frame(&data),
        #[cfg(test)]
        rec: final_rec,
    }
}
