//! Decoding a picture's slices: the macroblock loop, neighbours, motion
//! vector prediction (8.4.1), reconstruction and the row-by-row
//! deblocking that lets other pictures predict from rows already done.

use std::sync::Arc;

use super::bits::{Reader, PADDING};
use super::cabac::Cabac;
use super::deblock::{self, SliceFilter};
use super::inter::{self, Weighting};
use super::intra::{self, Edges};
use super::picture::*;
use super::tables::{qp_chroma, NORM4, NORM8, ZIGZAG4, ZIGZAG8};
use super::{idct, Error};
use crate::h264::{self, Matrices, Pps, Slice, Sps};

/// A reference picture as a slice sees it.
#[derive(Clone)]
pub(super) struct RefPic {
    pub pic: Arc<Picture>,
    pub id: u32,
    pub poc: i32,
    pub long: bool,
}

/// One slice to decode.
pub(super) struct SliceJob {
    pub header: Slice,
    /// The NAL unit without emulation prevention, [`PADDING`] zeros after it.
    pub data: Vec<u8>,
    pub lists: [Vec<RefPic>; 2],
}

/// One picture to decode.
pub(super) struct PictureJob {
    pub pic: Arc<Picture>,
    pub sps: Arc<Sps>,
    pub pps: Arc<Pps>,
    pub poc: i32,
    pub slices: Vec<SliceJob>,
    pub filters: Vec<SliceFilter>,
    /// What macroblocks no slice covers are copied from.
    pub fallback: Option<Arc<Picture>>,
}

/// Dequantisation factors: LevelScale shifted by qP / 6 for each list,
/// qP and raster position.
pub(super) struct Scales {
    pub s4: [[[i32; 16]; 52]; 6],
    pub s8: [[[i32; 64]; 52]; 2],
}

impl Scales {
    pub fn new(m: &Matrices) -> Box<Self> {
        let mut s = Box::new(Self { s4: [[[0; 16]; 52]; 6], s8: [[[0; 64]; 52]; 2] });
        for list in 0..6 {
            let mut weight = [0i32; 16];
            for (k, &pos) in ZIGZAG4.iter().enumerate() {
                weight[pos as usize] = m.l4[list][k] as i32;
            }
            for qp in 0..52 {
                for pos in 0..16 {
                    let (i, j) = (pos / 4, pos % 4);
                    let class = if i % 2 == 0 && j % 2 == 0 {
                        0
                    } else if i % 2 == 1 && j % 2 == 1 {
                        1
                    } else {
                        2
                    };
                    s.s4[list][qp][pos] = (weight[pos] * NORM4[qp % 6][class] as i32) << (qp / 6);
                }
            }
        }
        for list in 0..2 {
            let mut weight = [0i32; 64];
            for (k, &pos) in ZIGZAG8.iter().enumerate() {
                weight[pos as usize] = m.l8[list][k] as i32;
            }
            for qp in 0..52 {
                for pos in 0..64 {
                    let (i, j) = (pos / 8, pos % 8);
                    let class = if i % 4 == 0 && j % 4 == 0 {
                        0
                    } else if i % 2 == 1 && j % 2 == 1 {
                        1
                    } else if i % 4 == 2 && j % 4 == 2 {
                        2
                    } else if (i % 4 == 0 && j % 2 == 1) || (i % 2 == 1 && j % 4 == 0) {
                        3
                    } else if (i % 4 == 0 && j % 4 == 2) || (i % 4 == 2 && j % 4 == 0) {
                        4
                    } else {
                        5
                    };
                    s.s8[list][qp][pos] = (weight[pos] * NORM8[qp % 6][class] as i32) << (qp / 6);
                }
            }
        }
        s
    }
}

/// Per thread buffers kept from picture to picture.
#[derive(Default)]
pub(super) struct Scratch {
    /// The bottom line of the macroblock row above, before deblocking.
    top: [Vec<u8>; 3],
    /// CABAC mvd magnitudes of the whole picture's macroblocks.
    pub mvd: Vec<[[[u8; 2]; 16]; 2]>,
    scales: Option<(Matrices, Box<Scales>)>,
}

/// The macroblock as parsed.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) enum Kind {
    #[default]
    INxN,
    I16,
    Pcm,
    /// P and B macroblocks with partitions.
    Inter,
    PSkip,
    BSkip,
    BDirect,
}

/// Partition shapes.
pub(super) const P16X16: u8 = 0;
pub(super) const P16X8: u8 = 1;
pub(super) const P8X16: u8 = 2;
pub(super) const P8X8: u8 = 3;

/// Sub-macroblock partitions: 8x8, 8x4, 4x8, 4x4, and direct.
pub(super) const S8X8: u8 = 0;
pub(super) const S8X4: u8 = 1;
pub(super) const S4X8: u8 = 2;
pub(super) const S4X4: u8 = 3;
pub(super) const SDIRECT: u8 = 4;

/// Prediction list flags.
pub(super) const L0: u8 = 1;
pub(super) const L1: u8 = 2;
pub(super) const BI: u8 = 3;

pub(super) struct Mb {
    pub kind: Kind,
    pub shape: u8,
    /// Lists each partition, or each 8x8 of P8X8, predicts from.
    pub preds: [u8; 4],
    pub subs: [u8; 4],
    pub transform8: bool,
    pub i16_mode: u8,
    /// prev_intra_pred_mode_flag as -1, otherwise rem_intra_pred_mode, by
    /// block in decoding order.
    pub intra: [i8; 16],
    pub chroma_mode: u8,
    /// Reference index by partition.
    pub refs: [[i8; 4]; 2],
    /// Motion vector differences by partition and sub-partition (4 * 8x8 + sub).
    pub mvd: [[[i32; 2]; 16]; 2],
    pub cbp: u8,
    /// Dequantised coefficients in raster order: luma 4x4 blocks by raster
    /// index, or 8x8 blocks, and chroma blocks.
    pub luma: [[i16; 16]; 16],
    pub luma8: [[i16; 64]; 4],
    pub chroma: [[[i16; 16]; 4]; 2],
    /// Blocks with coefficients: luma 4x4 by raster index, luma 8x8,
    /// chroma by plane.
    pub coded: u16,
    pub coded8: u8,
    pub coded_c: [u8; 2],
    pub pcm: Option<usize>,
    /// P_8x8ref0.
    pub ref0: bool,
}

impl Default for Mb {
    fn default() -> Self {
        Self {
            kind: Kind::default(),
            shape: 0,
            preds: [0; 4],
            subs: [0; 4],
            transform8: false,
            i16_mode: 0,
            intra: [0; 16],
            chroma_mode: 0,
            refs: [[0; 4]; 2],
            mvd: [[[0; 2]; 16]; 2],
            cbp: 0,
            luma: [[0; 16]; 16],
            luma8: [[0; 64]; 4],
            chroma: [[[0; 16]; 4]; 2],
            coded: 0,
            coded8: 0,
            coded_c: [0; 2],
            pcm: None,
            ref0: false,
        }
    }
}

/// Block of a 4x4 in decoding order (luma4x4BlkIdx) as a raster index.
pub(super) const BLK: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// The 8x8 a raster 4x4 block is in.
#[inline(always)]
pub(super) fn b8(blk: usize) -> usize {
    (blk & 2) >> 1 | (blk & 8) >> 2
}

pub(super) type Result<T> = std::result::Result<T, Error>;

pub(super) fn bad<T>() -> Result<T> {
    Err(Error::Bad)
}

/// Explicit weights (luma, Cb, Cr: weight and offset) by list and
/// reference, with logWD for luma and chroma.
type Explicit = ([Vec<[(i32, i32); 3]>; 2], u32, u32);

/// What a slice's decoding keeps for its whole length.
pub(super) struct SliceState<'a> {
    pub header: &'a Slice,
    pub index: u32,
    pub kind: u32,
    pub lists: &'a [Vec<RefPic>; 2],
    pub cabac: bool,
    pub direct_spatial: bool,
    pub direct_8x8: bool,
    pub constrained_intra: bool,
    pub transform_8x8_mode: bool,
    pub chroma_offset: [i32; 2],
    pub chroma: bool,
    pub explicit: Option<Explicit>,
    /// Implicit bi-prediction weights by reference pair.
    pub implicit: Option<Vec<[i32; 2]>>,
    /// Temporal direct DistScaleFactor by list 0 reference; `None` copies.
    pub dist_scale: Vec<Option<i32>>,
    /// The list 0 index of each picture id direct prediction maps to.
    pub col_map: Vec<(u32, i8)>,
}

/// The picture-wide side of decoding, and the macroblock being decoded.
pub(super) struct Decoder<'a> {
    pub job: &'a PictureJob,
    pub pic: &'a Picture,
    pub width: usize,
    pub height: usize,
    pub stride: usize,
    pub scratch: &'a mut Scratch,
    pub scales: *const Scales,
    /// Rows deblocked and published.
    pub finished: usize,
    // The macroblock being decoded.
    pub addr: usize,
    pub mbx: usize,
    pub mby: usize,
    /// Neighbours A (left), B (above), C (above right), D (above left) in
    /// the slice.
    pub nbs: [Option<usize>; 4],
    pub cur: MbInfo,
    pub mvd_cur: [[[u8; 2]; 16]; 2],
    /// Raster 4x4 blocks of the current macroblock whose motion is known.
    pub done: u16,
    pub mb: Box<Mb>,
    pub qp: i32,
    pub last_dqp: bool,
}

pub(super) const A: usize = 0;
pub(super) const B: usize = 1;
pub(super) const C: usize = 2;
pub(super) const D: usize = 3;

/// Decodes a whole picture; every row ends published, whatever happens.
pub(super) fn decode_picture(job: &PictureJob, scratch: &mut Scratch) {
    let pic = &*job.pic;
    let (width, height) = (pic.width_mbs, pic.height_mbs);
    let stride = width * 16;
    for (t, top) in scratch.top.iter_mut().enumerate() {
        top.resize(if t == 0 { stride } else { stride / 2 }, 0);
    }
    scratch.mvd.resize(width * height, Default::default());
    let matrices = job.pps.matrices(&job.sps);
    let fresh = match &scratch.scales {
        Some((m, _)) => m.l4 != matrices.l4 || m.l8 != matrices.l8,
        None => true,
    };
    if fresh {
        let s = Scales::new(&matrices);
        scratch.scales = Some((matrices, s));
    }
    let scales: *const Scales = &*scratch.scales.as_ref().unwrap().1;
    // SAFETY: The picture is new to this thread and no one reads it yet.
    unsafe {
        for m in pic.mbs.write(0..width * height) {
            m.slice = NONE;
        }
    }
    let mut d = Decoder {
        job,
        pic,
        width,
        height,
        stride,
        scratch,
        scales,
        finished: 0,
        addr: 0,
        mbx: 0,
        mby: 0,
        nbs: [None; 4],
        cur: MbInfo::default(),
        mvd_cur: Default::default(),
        done: 0,
        mb: Box::default(),
        qp: 0,
        last_dqp: false,
    };
    for (index, slice) in job.slices.iter().enumerate() {
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| d.slice(index as u32, slice)));
        if run.is_err() {
            break;
        }
    }
    let rest = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| d.finish_rows(height)));
    if rest.is_err() {
        pic.publish(height);
    }
}

impl<'a> Decoder<'a> {
    pub fn mbinfo(&self, addr: usize) -> &MbInfo {
        // SAFETY: Macroblocks of this picture are only written by this
        // thread, in `store`, never while a reference from here lives.
        unsafe { &self.pic.mbs.read(addr..addr + 1)[0] }
    }

    pub fn nb(&self, n: usize) -> Option<&MbInfo> {
        self.nbs[n].map(|a| self.mbinfo(a))
    }

    pub fn scales(&self) -> &Scales {
        // SAFETY: Points into `scratch`, unchanged while the picture decodes.
        unsafe { &*self.scales }
    }

    fn slice(&mut self, index: u32, job: &'a SliceJob) {
        let h = &job.header;
        let sps = &*self.job.sps;
        let pps = &*self.job.pps;
        let total = self.width * self.height;
        let mut addr = h.first_mb as usize;
        if addr >= total {
            return;
        }
        let Some(state) = self.slice_state(index, job) else {
            return;
        };
        let qp = 26 + pps.init_qp_minus26 + h.qp_delta;
        if !(0..=51).contains(&qp) {
            return;
        }
        self.qp = qp;
        self.last_dqp = false;
        // Coefficients a failed slice left behind.
        *self.mb = Mb::default();
        let start = h.header_bits as usize - 8;
        let data = &job.data[1..];
        let result = if pps.cabac {
            let mut pos = start;
            // cabac_alignment_one_bit
            pos = pos.div_ceil(8);
            let init = if state.kind == h264::I || state.kind == h264::SI { 0 } else { 1 + h.cabac_init_idc as usize };
            let mut c = Cabac::new(&data[..data.len() - PADDING], pos, init, qp);
            loop {
                if let Err(e) = self.start_mb(&state, addr) {
                    break Err(e);
                }
                if let Err(e) = self.cabac_mb(&state, &mut c) {
                    break Err(e);
                }
                if let Err(e) = self.finish_mb(&state) {
                    break Err(e);
                }
                if c.terminate() == 1 {
                    break Ok(());
                }
                addr += 1;
                if addr >= total {
                    break bad();
                }
            }
        } else {
            let mut r = Reader::new(data, start);
            let mut skip_run: Option<u32> = None;
            loop {
                if let Err(e) = self.start_mb(&state, addr) {
                    break Err(e);
                }
                let step = self.cavlc_mb(&state, &mut r, &mut skip_run).and_then(|more| {
                    self.finish_mb(&state)?;
                    Ok(more)
                });
                match step {
                    Ok(false) => break Ok(()),
                    Ok(true) => {}
                    Err(e) => break Err(e),
                }
                if r.overrun() {
                    break bad();
                }
                addr += 1;
                if addr >= total {
                    break if skip_run.is_some_and(|n| n > 0) { bad() } else { Ok(()) };
                }
            }
        };
        let _ = (result, sps);
    }

    fn slice_state(&self, index: u32, job: &'a SliceJob) -> Option<SliceState<'a>> {
        let h = &job.header;
        let sps = &*self.job.sps;
        let pps = &*self.job.pps;
        let kind = h.kind;
        if kind == h264::SP || kind == h264::SI {
            return None;
        }
        let lists = &job.lists;
        let mut s = SliceState {
            header: h,
            index,
            kind,
            lists,
            cabac: pps.cabac,
            direct_spatial: h.direct_spatial_mv_pred,
            direct_8x8: sps.direct_8x8_inference,
            constrained_intra: pps.constrained_intra_pred,
            transform_8x8_mode: pps.transform_8x8,
            chroma_offset: [pps.chroma_qp_index_offset, pps.second_chroma_qp_index_offset],
            chroma: sps.chroma_format != 0,
            explicit: None,
            implicit: None,
            dist_scale: Vec::new(),
            col_map: Vec::new(),
        };
        let lists_used = if kind == h264::B { 2 } else if kind == h264::P { 1 } else { 0 };
        for l in 0..lists_used {
            if lists[l].len() != h.num_ref_idx_minus1[l] as usize + 1 {
                return None;
            }
        }
        if let Some(w) = &h.weights {
            let mut e: [Vec<[(i32, i32); 3]>; 2] = Default::default();
            for l in 0..lists_used {
                for i in 0..lists[l].len() {
                    let luma = w.luma[l].get(i).copied().flatten().unwrap_or((1 << w.luma_log2_denom, 0));
                    let c = w.chroma[l].get(i).copied().flatten().unwrap_or([(1 << w.chroma_log2_denom, 0); 2]);
                    e[l].push([luma, c[0], c[1]]);
                }
            }
            s.explicit = Some((e, w.luma_log2_denom, w.chroma_log2_denom));
        } else if kind == h264::B && pps.weighted_bipred_idc == 2 {
            let mut t = Vec::with_capacity(lists[0].len() * lists[1].len());
            for r0 in &lists[0] {
                for r1 in &lists[1] {
                    t.push(implicit_weights(self.job.poc, r0, r1));
                }
            }
            s.implicit = Some(t);
        }
        if kind == h264::B {
            let p1 = &lists[1][0];
            for r0 in &lists[0] {
                let td = (p1.poc - r0.poc).clamp(-128, 127);
                s.dist_scale.push(if r0.long || td == 0 {
                    None
                } else {
                    let tb = (self.job.poc - r0.poc).clamp(-128, 127);
                    let tx = (16384 + (td / 2).abs()) / td;
                    Some(((tb * tx + 32) >> 6).clamp(-1024, 1023))
                });
            }
            for (i, r0) in lists[0].iter().enumerate().rev() {
                s.col_map.retain(|&(id, _)| id != r0.id);
                s.col_map.push((r0.id, i as i8));
            }
        }
        Some(s)
    }

    /// Sets up the macroblock at `addr`: neighbours, and the rows above
    /// finished.
    fn start_mb(&mut self, s: &SliceState, addr: usize) -> Result<()> {
        let (x, y) = (addr % self.width, addr / self.width);
        self.finish_rows(y);
        if self.mbinfo(addr).slice != NONE {
            return bad();
        }
        self.addr = addr;
        self.mbx = x;
        self.mby = y;
        let w = self.width;
        let avail = |d: &Self, ok: bool, a: usize| (ok && d.mbinfo(a).slice == s.index).then_some(a);
        self.nbs = [
            avail(self, x > 0, addr.wrapping_sub(1)),
            avail(self, y > 0, addr.wrapping_sub(w)),
            avail(self, y > 0 && x + 1 < w, addr.wrapping_sub(w).wrapping_add(1)),
            avail(self, y > 0 && x > 0, addr.wrapping_sub(w + 1)),
        ];
        self.cur = MbInfo { slice: s.index, ..MbInfo::default() };
        self.mvd_cur = Default::default();
        self.done = 0;
        let mb = &mut *self.mb;
        mb.coded = 0;
        mb.coded8 = 0;
        mb.coded_c = [0; 2];
        mb.transform8 = false;
        mb.cbp = 0;
        mb.pcm = None;
        Ok(())
    }

    /// After parsing: motion, reconstruction, and the macroblock's data kept.
    fn finish_mb(&mut self, s: &SliceState) -> Result<()> {
        let kind = self.mb.kind;
        let intra = matches!(kind, Kind::INxN | Kind::I16 | Kind::Pcm);
        if !intra {
            self.motion(s)?;
        }
        self.cur.flags |= match kind {
            Kind::INxN => INTRA | INTRA_NXN,
            Kind::I16 => INTRA | INTRA_16X16,
            Kind::Pcm => INTRA | PCM,
            Kind::PSkip => SKIP,
            Kind::BSkip => SKIP | DIRECT,
            Kind::BDirect => DIRECT,
            Kind::Inter if self.mb.shape == P8X8 => SPLIT,
            Kind::Inter => 0,
        };
        if self.mb.transform8 {
            self.cur.flags |= TRANSFORM_8X8;
        }
        if kind == Kind::Pcm {
            self.cur.qp = 0;
            self.cur.cbp = 0x2f;
            self.cur.cbf = u32::MAX;
            self.cur.totals = [16; 24];
            self.cur.nonzero = 0xffff;
        } else {
            self.cur.qp = self.qp as u8;
            self.cur.cbp = self.mb.cbp;
        }
        if intra {
            self.cur.ref_idx = [[-1; 4]; 2];
        }
        self.reconstruct(s)?;
        let addr = self.addr;
        self.scratch.mvd[addr] = self.mvd_cur;
        // SAFETY: This thread alone writes the picture's macroblocks; no
        // reference into them lives here.
        unsafe { self.pic.mbs.write(addr..addr + 1)[0] = self.cur };
        Ok(())
    }

    /// Finishes every row above `row`: fills in macroblocks no slice
    /// covered, keeps the bottom line for intra prediction, deblocks, and
    /// publishes the rows that are now final.
    pub fn finish_rows(&mut self, row: usize) {
        while self.finished < row {
            let r = self.finished;
            self.conceal_row(r);
            let stride = self.stride;
            let cs = stride / 2;
            // SAFETY: Rows from `r - 1` on are not published yet.
            unsafe {
                let line = (r * 16 + 15) * stride;
                self.scratch.top[0].copy_from_slice(self.pic.luma.read(line..line + stride));
                let cline = (r * 8 + 7) * cs;
                self.scratch.top[1].copy_from_slice(self.pic.cb.read(cline..cline + cs));
                self.scratch.top[2].copy_from_slice(self.pic.cr.read(cline..cline + cs));
            }
            let first = (r * 16).saturating_sub(4);
            let cfirst = (r * 8).saturating_sub(4);
            // SAFETY: As above; nothing else of these rows is borrowed.
            unsafe {
                let w = self.width;
                let row = self.pic.mbs.read(r * w..(r + 1) * w);
                let above = (r > 0).then(|| self.pic.mbs.read((r - 1) * w..r * w));
                let mut rows = deblock::Rows {
                    luma: self.pic.luma.write(first * stride..(r + 1) * 16 * stride),
                    cb: self.pic.cb.write(cfirst * cs..(r + 1) * 8 * cs),
                    cr: self.pic.cr.write(cfirst * cs..(r + 1) * 8 * cs),
                    luma_top: r * 16 - first,
                    chroma_top: r * 8 - cfirst,
                    stride,
                    chroma: self.job.sps.chroma_format != 0,
                };
                deblock::filter_row(&mut rows, w, row, above, &self.job.filters);
            }
            self.finished = r + 1;
            self.pic.publish(if self.finished == self.height { self.height } else { r });
        }
    }

    /// Macroblocks of row `r` no slice decoded: copied from the fallback
    /// picture, or grey.
    fn conceal_row(&mut self, r: usize) {
        let w = self.width;
        let stride = self.stride;
        for x in 0..w {
            let addr = r * w + x;
            if self.mbinfo(addr).slice != NONE {
                continue;
            }
            let fallback = self.job.fallback.as_ref();
            if let Some(f) = fallback {
                f.wait(r + 1);
            }
            // SAFETY: Row `r` is not published; the fallback's row is final.
            unsafe {
                let luma = self.pic.luma.write(r * 16 * stride..(r + 1) * 16 * stride);
                for line in 0..16 {
                    let at = line * stride + x * 16;
                    match fallback {
                        Some(f) => luma[at..at + 16].copy_from_slice(f.luma.read((r * 16 + line) * stride + x * 16..(r * 16 + line) * stride + x * 16 + 16)),
                        None => luma[at..at + 16].fill(128),
                    }
                }
                let cs = stride / 2;
                for (plane, src) in [(&self.pic.cb, fallback.map(|f| &f.cb)), (&self.pic.cr, fallback.map(|f| &f.cr))] {
                    let c = plane.write(r * 8 * cs..(r + 1) * 8 * cs);
                    for line in 0..8 {
                        let at = line * cs + x * 8;
                        match src {
                            Some(s) => c[at..at + 8].copy_from_slice(s.read((r * 8 + line) * cs + x * 8..(r * 8 + line) * cs + x * 8 + 8)),
                            None => c[at..at + 8].fill(128),
                        }
                    }
                }
                self.pic.mbs.write(addr..addr + 1)[0] = MbInfo { slice: NONE - 1, flags: INTRA | CONCEALED, ..MbInfo::default() };
            }
        }
    }

    // ---- Neighbouring blocks ----

    /// The macroblock and raster 4x4 block at 4x4 position (`bx`, `by`)
    /// relative to the current macroblock, `None` when unavailable. `Ok`
    /// means the current macroblock.
    #[inline(always)]
    pub fn locate(&self, bx: i32, by: i32) -> Option<(Option<usize>, usize)> {
        if bx >= 0 && by >= 0 && bx < 4 && by < 4 {
            return Some((None, (bx + 4 * by) as usize));
        }
        let (n, blk) = if by < 0 {
            if bx < 0 {
                (D, 15)
            } else if bx < 4 {
                (B, 12 + bx as usize)
            } else {
                (C, 12)
            }
        } else if bx < 0 {
            (A, 3 + 4 * by as usize)
        } else {
            return None;
        };
        self.nbs[n].map(|a| (Some(a), blk))
    }

    /// Reference index and motion vector of the neighbouring block, for
    /// motion vector prediction; intra macroblocks give (-1, 0).
    #[inline(always)]
    pub fn nb_motion(&self, list: usize, bx: i32, by: i32) -> Option<(i8, [i16; 2])> {
        let (mb, blk) = self.locate(bx, by)?;
        match mb {
            None => {
                if self.done & (1 << blk) == 0 {
                    return None;
                }
                Some((self.cur.ref_idx[list][b8(blk)], self.cur.mv[list][blk]))
            }
            Some(a) => {
                let m = self.mbinfo(a);
                if m.intra() {
                    return Some((-1, [0, 0]));
                }
                Some((m.ref_idx[list][b8(blk)], m.mv[list][blk]))
            }
        }
    }

    /// 8.4.1.3: the motion vector predictor of a partition at 4x4 position
    /// (`x`, `y`), `w` 4x4 blocks wide. `shape` is the macroblock's for
    /// the directional cases of 16x8 and 8x16.
    #[allow(clippy::too_many_arguments)]
    pub fn mvp(&self, list: usize, x: i32, y: i32, w: i32, refi: i8, shape: u8, part: usize) -> [i16; 2] {
        let a = self.nb_motion(list, x - 1, y);
        let b = self.nb_motion(list, x, y - 1);
        let c = self.nb_motion(list, x + w, y - 1).or_else(|| self.nb_motion(list, x - 1, y - 1));
        let none = (-1i8, [0i16; 2]);
        let (ra, rb, rc) = (a.unwrap_or(none), b.unwrap_or(none), c.unwrap_or(none));
        match (shape, part) {
            (P16X8, 0) if rb.0 == refi => return rb.1,
            (P16X8, 1) if ra.0 == refi => return ra.1,
            (P8X16, 0) if ra.0 == refi => return ra.1,
            (P8X16, 1) if rc.0 == refi => return rc.1,
            _ => {}
        }
        let (rb, rc) = if b.is_none() && c.is_none() && a.is_some() { (ra, ra) } else { (rb, rc) };
        let matches = (ra.0 == refi) as u32 + (rb.0 == refi) as u32 + (rc.0 == refi) as u32;
        if matches == 1 {
            return if ra.0 == refi {
                ra.1
            } else if rb.0 == refi {
                rb.1
            } else {
                rc.1
            };
        }
        let median = |a: i16, b: i16, c: i16| a.max(b).min(a.min(b).max(c));
        [median(ra.1[0], rb.1[0], rc.1[0]), median(ra.1[1], rb.1[1], rc.1[1])]
    }

    /// Sets the motion of the 4x4 blocks of a partition and marks them known.
    pub fn set_motion(&mut self, x: usize, y: usize, w: usize, h: usize, refs: [i8; 2], mvs: [[i16; 2]; 2]) {
        for by in y..y + h {
            for bx in x..x + w {
                let blk = bx + 4 * by;
                for l in 0..2 {
                    self.cur.mv[l][blk] = if refs[l] >= 0 { mvs[l] } else { [0, 0] };
                    self.cur.ref_idx[l][b8(blk)] = refs[l];
                }
                self.done |= 1 << blk;
            }
        }
    }

    /// 8.4.1: motion vectors and reference indices of the macroblock.
    fn motion(&mut self, s: &SliceState) -> Result<()> {
        let kind = self.mb.kind;
        match kind {
            Kind::PSkip => {
                let a = self.nb_motion(0, -1, 0);
                let b = self.nb_motion(0, 0, -1);
                let zero = |n: Option<(i8, [i16; 2])>| n.is_none_or(|(r, mv)| r == 0 && mv == [0, 0]);
                let mv = if zero(a) || zero(b) { [0, 0] } else { self.mvp(0, 0, 0, 4, 0, P16X16, 0) };
                self.set_motion(0, 0, 4, 4, [0, -1], [mv, [0, 0]]);
            }
            Kind::BSkip | Kind::BDirect => {
                let spatial = self.spatial_refs(s);
                for q in 0..4 {
                    self.direct(s, q, spatial)?;
                }
            }
            _ => {
                let shape = self.mb.shape;
                let parts: &[(usize, usize, usize, usize)] = match shape {
                    P16X16 => &[(0, 0, 4, 4)],
                    P16X8 => &[(0, 0, 4, 2), (0, 2, 4, 2)],
                    P8X16 => &[(0, 0, 2, 4), (2, 0, 2, 4)],
                    _ => &[(0, 0, 2, 2), (2, 0, 2, 2), (0, 2, 2, 2), (2, 2, 2, 2)],
                };
                let spatial = if shape == P8X8 && self.mb.subs.contains(&SDIRECT) && s.direct_spatial { self.spatial_refs(s) } else { None };
                for (p, &(x, y, w, h)) in parts.iter().enumerate() {
                    if shape == P8X8 {
                        let sub = self.mb.subs[p];
                        if sub == SDIRECT {
                            self.direct(s, p, spatial)?;
                            continue;
                        }
                        let subparts: &[(usize, usize, usize, usize)] = match sub {
                            S8X8 => &[(0, 0, 2, 2)],
                            S8X4 => &[(0, 0, 2, 1), (0, 1, 2, 1)],
                            S4X8 => &[(0, 0, 1, 2), (1, 0, 1, 2)],
                            _ => &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)],
                        };
                        let pred = self.mb.preds[p];
                        let refs = [0, 1].map(|l| if pred & (1 << l) != 0 { self.mb.refs[l][p] } else { -1 });
                        for (k, &(sx, sy, sw, sh)) in subparts.iter().enumerate() {
                            let mut mvs = [[0i16; 2]; 2];
                            for l in 0..2 {
                                if refs[l] >= 0 {
                                    let mvp = self.mvp(l, (x + sx) as i32, (y + sy) as i32, sw as i32, refs[l], P8X8, 0);
                                    mvs[l] = add_mvd(mvp, self.mb.mvd[l][p * 4 + k])?;
                                }
                            }
                            self.set_motion(x + sx, y + sy, sw, sh, refs, mvs);
                        }
                    } else {
                        let pred = self.mb.preds[p];
                        let refs = [0, 1].map(|l| if pred & (1 << l) != 0 { self.mb.refs[l][p] } else { -1 });
                        let mut mvs = [[0i16; 2]; 2];
                        for l in 0..2 {
                            if refs[l] >= 0 {
                                let mvp = self.mvp(l, x as i32, y as i32, w as i32, refs[l], shape, p);
                                mvs[l] = add_mvd(mvp, self.mb.mvd[l][p])?;
                            }
                        }
                        self.set_motion(x, y, w, h, refs, mvs);
                    }
                }
            }
        }
        for l in 0..2 {
            if self.cur.ref_idx[l].iter().any(|&r| r >= 0 && r as usize >= s.lists[l].len()) {
                return bad();
            }
        }
        Ok(())
    }

    /// 8.4.1.2.2: the reference indices and predictors of spatial direct
    /// prediction, for the whole macroblock; `None` in temporal mode.
    fn spatial_refs(&self, s: &SliceState) -> Option<([i8; 2], [[i16; 2]; 2])> {
        if !s.direct_spatial {
            return None;
        }
        let mut refs = [-1i8; 2];
        for (l, r) in refs.iter_mut().enumerate() {
            let a = self.nb_motion(l, -1, 0).map_or(-1, |n| n.0);
            let b = self.nb_motion(l, 0, -1).map_or(-1, |n| n.0);
            let c = self.nb_motion(l, 4, -1).or_else(|| self.nb_motion(l, -1, -1)).map_or(-1, |n| n.0);
            let min_positive = |x: i8, y: i8| if x >= 0 && y >= 0 { x.min(y) } else { x.max(y) };
            *r = min_positive(a, min_positive(b, c));
        }
        if refs == [-1, -1] {
            return Some(([0, 0], [[0, 0]; 2]));
        }
        let mut mvs = [[0i16; 2]; 2];
        for l in 0..2 {
            if refs[l] >= 0 {
                mvs[l] = self.mvp(l, 0, 0, 4, refs[l], P16X16, 0);
            }
        }
        Some((refs, mvs))
    }

    /// Direct prediction of the 8x8 `q`: spatial with `spatial`, else temporal.
    fn direct(&mut self, s: &SliceState, q: usize, spatial: Option<([i8; 2], [[i16; 2]; 2])>) -> Result<()> {
        let col = &s.lists[1].first().ok_or(Error::Bad)?.pic;
        let (qx, qy) = ((q & 1) * 2, (q >> 1) * 2);
        // Spatial prediction looks at the co-located block only to zero
        // vectors that aren't zero already.
        let col_needed = match spatial {
            Some((refs, mvs)) => (0..2).any(|l| refs[l] == 0 && mvs[l] != [0, 0]),
            None => true,
        };
        let col_mb = if col_needed {
            col.wait(self.mby + 1);
            Some(*col.mb(self.addr))
        } else {
            None
        };
        for k in 0..4 {
            let (bx, by) = (qx + (k & 1), qy + (k >> 1));
            let blk = bx + 4 * by;
            let cblk = if s.direct_8x8 { [0, 3, 12, 15][q] } else { blk };
            // mvCol, refIdxCol and the list it came from.
            let colinfo = col_mb.map(|m| {
                if m.intra() {
                    ([0i16, 0], -1i8, 0usize)
                } else if m.ref_idx[0][b8(cblk)] >= 0 {
                    (m.mv[0][cblk], m.ref_idx[0][b8(cblk)], 0)
                } else {
                    (m.mv[1][cblk], m.ref_idx[1][b8(cblk)], 1)
                }
            });
            match spatial {
                Some((refs, mvs)) => {
                    let mut mvs = mvs;
                    if let Some((mv, r, _)) = colinfo
                        && !s.lists[1][0].long
                        && r == 0
                        && (-1..=1).contains(&mv[0])
                        && (-1..=1).contains(&mv[1])
                    {
                        for l in 0..2 {
                            if refs[l] == 0 {
                                mvs[l] = [0, 0];
                            }
                        }
                    }
                    self.set_motion(bx, by, 1, 1, refs, mvs);
                }
                None => {
                    let (mv, r, l) = colinfo.unwrap_or(([0, 0], -1, 0));
                    let r0 = if r < 0 {
                        0
                    } else {
                        let m = col_mb.unwrap();
                        let id = col.slices.get(m.slice as usize).and_then(|t| t[l].get(r as usize)).copied();
                        id.and_then(|id| s.col_map.iter().find(|e| e.0 == id)).map_or(0, |e| e.1)
                    };
                    let (m0, m1) = match s.dist_scale.get(r0 as usize).copied().flatten() {
                        Some(dsf) => {
                            let scale = |v: i16| ((dsf * v as i32 + 128) >> 8) as i16;
                            let m0 = [scale(mv[0]), scale(mv[1])];
                            (m0, [m0[0].wrapping_sub(mv[0]), m0[1].wrapping_sub(mv[1])])
                        }
                        None => (mv, [0, 0]),
                    };
                    self.set_motion(bx, by, 1, 1, [r0, 0], [m0, m1]);
                }
            }
        }
        Ok(())
    }

    // ---- Reconstruction ----

    fn reconstruct(&mut self, s: &SliceState) -> Result<()> {
        let (x, y) = (self.mbx, self.mby);
        let stride = self.stride;
        let cs = stride / 2;
        let kind = self.mb.kind;
        if kind == Kind::Pcm {
            let at = self.mb.pcm.ok_or(Error::Bad)?;
            let job = self.job.slices.get(self.cur.slice as usize).ok_or(Error::Bad)?;
            let data = &job.data[1..];
            let need = if s.chroma { 384 } else { 256 };
            let src = data.get(at..at + need).ok_or(Error::Bad)?;
            // SAFETY: The current row is not published.
            unsafe {
                let luma = self.pic.luma.write(y * 16 * stride..(y + 1) * 16 * stride);
                for r in 0..16 {
                    luma[r * stride + x * 16..r * stride + x * 16 + 16].copy_from_slice(&src[r * 16..r * 16 + 16]);
                }
                for (p, plane) in [&self.pic.cb, &self.pic.cr].into_iter().enumerate() {
                    let c = plane.write(y * 8 * cs..(y + 1) * 8 * cs);
                    for r in 0..8 {
                        let row = &mut c[r * cs + x * 8..r * cs + x * 8 + 8];
                        if s.chroma {
                            row.copy_from_slice(&src[256 + p * 64 + r * 8..256 + p * 64 + r * 8 + 8]);
                        } else {
                            row.fill(128);
                        }
                    }
                }
            }
            return Ok(());
        }
        let intra = matches!(kind, Kind::INxN | Kind::I16);
        if intra {
            self.intra_luma(s)?;
            self.intra_chroma(s);
        } else {
            self.inter_pred(s);
            self.residual_luma();
            self.residual_chroma(s);
        }
        Ok(())
    }

    /// Whether a neighbouring macroblock's samples may be used for intra
    /// prediction.
    fn intra_ok(&self, s: &SliceState, n: usize) -> bool {
        match self.nb(n) {
            Some(m) => !s.constrained_intra || m.intra(),
            None => false,
        }
    }

    /// The edge samples of a luma block at sample (`bx`, `by`) in the
    /// macroblock, `N` wide.
    fn luma_edges<const N: usize, const N2: usize>(&self, s: &SliceState, luma: &[u8], bx: usize, by: usize, right_ok: bool) -> Edges<N, N2> {
        let stride = self.stride;
        let x0 = self.mbx * 16 + bx;
        let has_left = bx > 0 || self.intra_ok(s, A);
        let has_top = by > 0 || self.intra_ok(s, B);
        let has_corner = match (bx > 0, by > 0) {
            (true, true) => true,
            (false, true) => self.intra_ok(s, A),
            (true, false) => self.intra_ok(s, B),
            (false, false) => self.intra_ok(s, D),
        };
        let mut e = Edges { top: [0; N2], left: [0; N], corner: 0, has_top, has_left, has_corner };
        let top_row = |x: usize| if by == 0 { self.scratch.top[0][x] } else { luma[(by - 1) * stride + x] };
        if has_top {
            for (i, t) in e.top[..N].iter_mut().enumerate() {
                *t = top_row(x0 + i);
            }
            let has_right = if by == 0 && bx + N == 16 {
                self.intra_ok(s, C)
            } else {
                right_ok
            };
            for i in N..N2 {
                e.top[i] = if has_right { top_row(x0 + i) } else { e.top[N - 1] };
            }
        }
        if has_left {
            for i in 0..N {
                e.left[i] = luma[(by + i) * stride + x0 - 1];
            }
        }
        if has_corner {
            e.corner = top_row(x0 - 1);
        }
        e
    }

    fn intra_luma(&mut self, s: &SliceState) -> Result<()> {
        let (x, y) = (self.mbx, self.mby);
        let stride = self.stride;
        // SAFETY: The current row is not published and nothing else borrows it.
        let luma = unsafe { self.pic.luma.write(y * 16 * stride..(y + 1) * 16 * stride) };
        match self.mb.kind {
            Kind::I16 => {
                let e = self.luma_edges::<16, 16>(s, luma, 0, 0, false);
                if self.mb.i16_mode == 3 && !(e.has_top && e.has_left && e.has_corner) || matches!(self.mb.i16_mode, 0) && !e.has_top || self.mb.i16_mode == 1 && !e.has_left {
                    return bad();
                }
                intra::luma16(self.mb.i16_mode, &e, &mut luma[x * 16..], stride);
                for blk in 0..16 {
                    let at = (blk / 4) * 4 * stride + x * 16 + (blk % 4) * 4;
                    if self.mb.coded & (1 << blk) != 0 {
                        idct::add4x4(&mut luma[at..], stride, &mut self.mb.luma[blk]);
                    }
                }
            }
            _ if self.mb.transform8 => {
                for q in 0..4 {
                    let (bx, by) = ((q & 1) * 8, (q >> 1) * 8);
                    // The 8x8 above right is decoded unless it is in this
                    // macroblock's right column or below.
                    let right_ok = by == 0 || q == 2;
                    let e = self.luma_edges::<8, 16>(s, luma, bx, by, right_ok && !(q == 3));
                    let mode = self.cur.intra_modes[(by / 4) * 4 + bx / 4];
                    if !mode_ok(mode, &e) {
                        return bad();
                    }
                    let f = intra::filter8(&e);
                    let at = by * stride + x * 16 + bx;
                    intra::directional::<8, 16>(mode, &f, &mut luma[at..], stride);
                    if self.mb.coded8 & (1 << q) != 0 {
                        idct::add8x8(&mut luma[at..], stride, &mut self.mb.luma8[q]);
                    }
                }
            }
            _ => {
                for &blk in BLK.iter() {
                    let (bx, by) = ((blk % 4) * 4, (blk / 4) * 4);
                    // Blocks whose above right neighbour comes later.
                    let right_ok = !matches!(blk, 5 | 7 | 11 | 13 | 15);
                    let e = self.luma_edges::<4, 8>(s, luma, bx, by, right_ok);
                    let mode = self.cur.intra_modes[blk];
                    if !mode_ok(mode, &e) {
                        return bad();
                    }
                    let at = by * stride + x * 16 + bx;
                    intra::directional::<4, 8>(mode, &e, &mut luma[at..], stride);
                    if self.mb.coded & (1 << blk) != 0 {
                        idct::add4x4(&mut luma[at..], stride, &mut self.mb.luma[blk]);
                    }
                }
            }
        }
        Ok(())
    }

    fn intra_chroma(&mut self, s: &SliceState) {
        if !s.chroma {
            self.grey_chroma();
            return;
        }
        let (x, y) = (self.mbx, self.mby);
        let cs = self.stride / 2;
        let has_left = self.intra_ok(s, A);
        let has_top = self.intra_ok(s, B);
        let has_corner = self.intra_ok(s, D);
        for p in 0..2 {
            let plane = if p == 0 { &self.pic.cb } else { &self.pic.cr };
            // SAFETY: As in `intra_luma`.
            let c = unsafe { plane.write(y * 8 * cs..(y + 1) * 8 * cs) };
            let top = &self.scratch.top[1 + p];
            let mut e = Edges { top: [0u8; 8], left: [0u8; 8], corner: 0, has_top, has_left, has_corner };
            if has_top {
                e.top.copy_from_slice(&top[x * 8..x * 8 + 8]);
            }
            if has_left {
                for r in 0..8 {
                    e.left[r] = c[r * cs + x * 8 - 1];
                }
            }
            if has_corner {
                e.corner = top[x * 8 - 1];
            }
            intra::chroma8(self.mb.chroma_mode, &e, &mut c[x * 8..], cs);
            for blk in 0..4 {
                if self.mb.coded_c[p] & (1 << blk) != 0 {
                    let at = (blk / 2) * 4 * cs + x * 8 + (blk % 2) * 4;
                    idct::add4x4(&mut c[at..], cs, &mut self.mb.chroma[p][blk]);
                }
            }
        }
    }

    fn grey_chroma(&mut self) {
        let (x, y) = (self.mbx, self.mby);
        let cs = self.stride / 2;
        for plane in [&self.pic.cb, &self.pic.cr] {
            // SAFETY: As in `intra_luma`.
            let c = unsafe { plane.write(y * 8 * cs..(y + 1) * 8 * cs) };
            for r in 0..8 {
                c[r * cs + x * 8..r * cs + x * 8 + 8].fill(128);
            }
        }
    }

    fn residual_luma(&mut self) {
        let (x, y) = (self.mbx, self.mby);
        let stride = self.stride;
        // SAFETY: As in `intra_luma`.
        let luma = unsafe { self.pic.luma.write(y * 16 * stride..(y + 1) * 16 * stride) };
        if self.mb.transform8 {
            for q in 0..4 {
                if self.mb.coded8 & (1 << q) != 0 {
                    let at = (q >> 1) * 8 * stride + x * 16 + (q & 1) * 8;
                    idct::add8x8(&mut luma[at..], stride, &mut self.mb.luma8[q]);
                }
            }
        } else {
            for blk in 0..16 {
                if self.mb.coded & (1 << blk) != 0 {
                    let at = (blk / 4) * 4 * stride + x * 16 + (blk % 4) * 4;
                    idct::add4x4(&mut luma[at..], stride, &mut self.mb.luma[blk]);
                }
            }
        }
    }

    fn residual_chroma(&mut self, s: &SliceState) {
        if !s.chroma {
            self.grey_chroma();
            return;
        }
        let (x, y) = (self.mbx, self.mby);
        let cs = self.stride / 2;
        for p in 0..2 {
            if self.mb.coded_c[p] == 0 {
                continue;
            }
            let plane = if p == 0 { &self.pic.cb } else { &self.pic.cr };
            // SAFETY: As in `intra_luma`.
            let c = unsafe { plane.write(y * 8 * cs..(y + 1) * 8 * cs) };
            for blk in 0..4 {
                if self.mb.coded_c[p] & (1 << blk) != 0 {
                    let at = (blk / 2) * 4 * cs + x * 8 + (blk % 2) * 4;
                    idct::add4x4(&mut c[at..], cs, &mut self.mb.chroma[p][blk]);
                }
            }
        }
    }

    /// The weighting of a block predicted with references `refs`.
    fn weighting(&self, s: &SliceState, refs: [i8; 2], plane: usize) -> Weighting {
        let (log_wd, w, o) = if let Some((e, luma_log, chroma_log)) = &s.explicit {
            let get = |l: usize| if refs[l] >= 0 { e[l][refs[l] as usize][plane] } else { (1 << if plane == 0 { *luma_log } else { *chroma_log }, 0) };
            let (w0, w1) = (get(0), get(1));
            (if plane == 0 { *luma_log } else { *chroma_log }, [w0.0, w1.0], [w0.1, w1.1])
        } else if let Some(t) = &s.implicit
            && refs[0] >= 0
            && refs[1] >= 0
        {
            (5, t[refs[0] as usize * s.lists[1].len() + refs[1] as usize], [0, 0])
        } else {
            return Weighting::Default;
        };
        // Weights of 1 and no offsets give the plain prediction.
        if w == [1 << log_wd; 2] && o == [0, 0] {
            return Weighting::Default;
        }
        Weighting::Explicit { log_wd, w, o }
    }

    /// Inter prediction of the macroblock from the motion in `cur`, by the
    /// largest blocks sharing motion.
    fn inter_pred(&mut self, s: &SliceState) {
        let mut blocks: [(usize, usize, usize, usize); 16] = [(0, 0, 0, 0); 16];
        let mut n = 0;
        let same = |c: &MbInfo, a: usize, b: usize| {
            c.mv[0][a] == c.mv[0][b] && c.mv[1][a] == c.mv[1][b] && c.ref_idx[0][b8(a)] == c.ref_idx[0][b8(b)] && c.ref_idx[1][b8(a)] == c.ref_idx[1][b8(b)]
        };
        let c = &self.cur;
        if (1..16).all(|b| same(c, 0, b)) {
            blocks[0] = (0, 0, 4, 4);
            n = 1;
        } else {
            for q in 0..4 {
                let (qx, qy) = ((q & 1) * 2, (q >> 1) * 2);
                let first = qx + 4 * qy;
                if [1, 4, 5].iter().all(|&o| same(c, first, first + o)) {
                    blocks[n] = (qx, qy, 2, 2);
                    n += 1;
                } else {
                    for k in 0..4 {
                        blocks[n] = (qx + (k & 1), qy + (k >> 1), 1, 1);
                        n += 1;
                    }
                }
            }
        }
        for &(bx, by, w, h) in &blocks[..n] {
            self.predict_block(s, bx, by, w, h);
        }
    }

    fn predict_block(&mut self, s: &SliceState, bx: usize, by: usize, w4: usize, h4: usize) {
        let blk = bx + 4 * by;
        let refs = [self.cur.ref_idx[0][b8(blk)], self.cur.ref_idx[1][b8(blk)]];
        let mvs = [self.cur.mv[0][blk], self.cur.mv[1][blk]];
        let (x, y) = (self.mbx * 16 + bx * 4, self.mby * 16 + by * 4);
        let (w, h) = (w4 * 4, h4 * 4);
        let mut pred = [[0u8; 256]; 2];
        let mut cpred = [[[0u8; 256]; 2]; 2];
        let (pw, ph) = (self.width * 16, self.height * 16);
        for l in 0..2 {
            if refs[l] < 0 {
                continue;
            }
            let r = &s.lists[l][refs[l] as usize];
            let mv = mvs[l];
            // Rows the 6-tap filter reaches, as macroblock rows.
            let bottom = (y as i32 + (mv[1] as i32 >> 2) + h as i32 + 3).clamp(0, ph as i32 - 1) as usize;
            let bottom_c = ((y / 2) as i32 + (mv[1] as i32 >> 3) + (h / 2) as i32 + 1).clamp(0, ph as i32 / 2 - 1) as usize;
            r.pic.wait((bottom / 16).max(bottom_c / 8) + 1);
            let plane = inter::Plane { data: r.pic.luma_rows(), stride: self.stride, width: pw, height: ph };
            inter::luma(&plane, x as i32, y as i32, mv, w, h, &mut pred[l]);
            if s.chroma {
                for (p, cpred) in cpred.iter_mut().enumerate() {
                    let plane = inter::Plane { data: r.pic.chroma_rows(p), stride: self.stride / 2, width: pw / 2, height: ph / 2 };
                    inter::chroma(&plane, (x / 2) as i32, (y / 2) as i32, mv, w / 2, h / 2, &mut cpred[l]);
                }
            }
        }
        let stride = self.stride;
        fn pick(p: &[[u8; 256]; 2], refs: [i8; 2], l: usize) -> Option<&[u8; 256]> {
            (refs[l] >= 0).then_some(&p[l])
        }
        // SAFETY: As in `intra_luma`.
        unsafe {
            let luma = self.pic.luma.write(self.mby * 16 * stride..(self.mby + 1) * 16 * stride);
            let wt = self.weighting(s, refs, 0);
            inter::combine(pick(&pred, refs, 0), pick(&pred, refs, 1), wt, w, h, &mut luma[by * 4 * stride + x..], stride);
            if s.chroma {
                let cs = stride / 2;
                for (p, cpred) in cpred.iter().enumerate() {
                    let plane = if p == 0 { &self.pic.cb } else { &self.pic.cr };
                    let c = plane.write(self.mby * 8 * cs..(self.mby + 1) * 8 * cs);
                    let wt = self.weighting(s, refs, 1 + p);
                    inter::combine(pick(cpred, refs, 0), pick(cpred, refs, 1), wt, w / 2, h / 2, &mut c[by * 2 * cs + x / 2..], cs);
                }
            }
        }
    }

    // ---- Residual helpers shared by both entropy coders ----

    /// Chroma QP of plane `p` for the current QP.
    pub fn qpc(&self, s: &SliceState, p: usize) -> usize {
        qp_chroma((self.qp + s.chroma_offset[p]).clamp(0, 51)) as usize
    }

    /// Places a 4x4 block's levels, given in scanning order from scan
    /// position `first`, dequantised with list `list`.
    pub fn place4(&mut self, levels: &[i32], first: usize, list: usize, qp: usize, target: Target) {
        let scale = &self.scales().s4[list][qp];
        let mut out = [0i16; 16];
        for (k, &v) in levels.iter().enumerate() {
            if v != 0 {
                let pos = ZIGZAG4[first + k] as usize;
                out[pos] = (v.wrapping_mul(scale[pos]).wrapping_add(8) >> 4) as i16;
            }
        }
        match target {
            Target::Luma(blk) => {
                let dst = &mut self.mb.luma[blk];
                for (d, o) in dst.iter_mut().zip(out).skip(first) {
                    *d = o;
                }
                self.mb.coded |= 1 << blk;
            }
            Target::Chroma(p, blk) => {
                let dst = &mut self.mb.chroma[p][blk];
                for (d, o) in dst.iter_mut().zip(out).skip(first) {
                    *d = o;
                }
                self.mb.coded_c[p] |= 1 << blk;
            }
        }
    }

    /// Places an 8x8 block's levels, in scanning order.
    pub fn place8(&mut self, levels: &[i32; 64], q: usize, list: usize, qp: usize) {
        let scale = &self.scales().s8[list][qp];
        let mut out = [0i16; 64];
        for (k, &v) in levels.iter().enumerate() {
            if v != 0 {
                let pos = ZIGZAG8[k] as usize;
                out[pos] = (v.wrapping_mul(scale[pos]).wrapping_add(32) >> 6) as i16;
            }
        }
        self.mb.luma8[q] = out;
        self.mb.coded8 |= 1 << q;
    }

    /// The Intra_16x16 DC levels in scanning order, transformed into the
    /// blocks.
    pub fn place_luma_dc(&mut self, levels: &[i32; 16]) {
        let mut c = [0i32; 16];
        for (k, &v) in levels.iter().enumerate() {
            c[ZIGZAG4[k] as usize] = v;
        }
        let qp = self.qp as usize;
        let scale = self.scales().s4[0][qp][0];
        idct::luma_dc(&c, scale, &mut self.mb.luma);
        for blk in 0..16 {
            if self.mb.luma[blk][0] != 0 {
                self.mb.coded |= 1 << blk;
            }
        }
    }

    /// The chroma DC levels of plane `p`, transformed into its blocks.
    pub fn place_chroma_dc(&mut self, s: &SliceState, levels: &[i32; 4], p: usize, intra: bool) {
        let qp = self.qpc(s, p);
        let scale = self.scales().s4[if intra { 1 + p } else { 4 + p }][qp][0];
        idct::chroma_dc(levels, scale, &mut self.mb.chroma[p]);
        for blk in 0..4 {
            if self.mb.chroma[p][blk][0] != 0 {
                self.mb.coded_c[p] |= 1 << blk;
            }
        }
    }

    /// The 4x4 dequantisation list for luma or chroma plane `p` (0 luma).
    pub fn list4(&self, plane: usize) -> usize {
        let intra = matches!(self.mb.kind, Kind::INxN | Kind::I16);
        plane + if intra { 0 } else { 3 }
    }

    /// Intra 4x4 and 8x8 prediction modes from the parsed flags (8.3.1.1, 8.3.2.1).
    pub fn intra_modes(&mut self, s: &SliceState) -> Result<()> {
        let t8 = self.mb.transform8;
        let count = if t8 { 4 } else { 16 };
        for i in 0..count {
            let blk = if t8 { [0, 2, 8, 10][i] } else { BLK[i] };
            let (bx, by) = ((blk % 4) as i32, (blk / 4) as i32);
            let mode_of = |d: &Self, x: i32, y: i32| -> Option<u8> {
                let (mb, b) = d.locate(x, y)?;
                match mb {
                    None => Some(d.cur.intra_modes[b]),
                    Some(a) => {
                        let m = d.mbinfo(a);
                        if s.constrained_intra && !m.intra() {
                            return None;
                        }
                        Some(if m.flags & INTRA_NXN != 0 { m.intra_modes[b] } else { 2 })
                    }
                }
            };
            let pred = match (mode_of(self, bx - 1, by), mode_of(self, bx, by - 1)) {
                (Some(a), Some(b)) => a.min(b),
                _ => 2,
            };
            let coded = self.mb.intra[i];
            let mode = if coded < 0 {
                pred
            } else if (coded as u8) < pred {
                coded as u8
            } else {
                coded as u8 + 1
            };
            if mode > 8 {
                return bad();
            }
            if t8 {
                for o in [0, 1, 4, 5] {
                    self.cur.intra_modes[blk + o] = mode;
                }
            } else {
                self.cur.intra_modes[blk] = mode;
            }
        }
        Ok(())
    }
}

/// The syntax elements of inter prediction that the two entropy coders
/// read differently. Positions are the partition's top left 4x4 block.
pub(super) trait Elements {
    fn ref_idx(&mut self, d: &Decoder, list: usize, bx: usize, by: usize, max: u32) -> Result<i8>;
    fn mvd(&mut self, d: &Decoder, list: usize, bx: usize, by: usize) -> Result<[i32; 2]>;
}

/// Partitions of each shape in 4x4 blocks: x, y, width, height.
const PARTS: [&[(usize, usize, usize, usize)]; 4] = [
    &[(0, 0, 4, 4)],
    &[(0, 0, 4, 2), (0, 2, 4, 2)],
    &[(0, 0, 2, 4), (2, 0, 2, 4)],
    &[(0, 0, 2, 2), (2, 0, 2, 2), (0, 2, 2, 2), (2, 2, 2, 2)],
];

/// Sub-macroblock partitions of each sub shape within the 8x8.
const SUB_PARTS: [&[(usize, usize, usize, usize)]; 4] = [
    &[(0, 0, 2, 2)],
    &[(0, 0, 2, 1), (0, 1, 2, 1)],
    &[(0, 0, 1, 2), (1, 0, 1, 2)],
    &[(0, 0, 1, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)],
];

/// Prediction lists of the two partitions of B 16x8 and 8x16 types.
const B_PAIRS: [(u8, u8); 9] = [(L0, L0), (L1, L1), (L0, L1), (L1, L0), (L0, BI), (L1, BI), (BI, L0), (BI, L1), (BI, BI)];

impl Decoder<'_> {
    /// Sets the macroblock up from mb_type `t` (Tables 7-11, 7-13, 7-14).
    pub fn set_type(&mut self, s: &SliceState, t: u32) -> Result<()> {
        let mb = &mut *self.mb;
        mb.ref0 = false;
        let intra = match s.kind {
            h264::P => {
                if t < 5 {
                    mb.kind = Kind::Inter;
                    mb.shape = [P16X16, P16X8, P8X16, P8X8, P8X8][t as usize];
                    mb.preds = [L0; 4];
                    mb.ref0 = t == 4;
                    return Ok(());
                }
                t - 5
            }
            h264::B => {
                if t < 23 {
                    mb.kind = Kind::Inter;
                    match t {
                        0 => mb.kind = Kind::BDirect,
                        1..=3 => {
                            mb.shape = P16X16;
                            mb.preds[0] = t as u8;
                        }
                        4..=21 => {
                            mb.shape = if t.is_multiple_of(2) { P16X8 } else { P8X16 };
                            let (a, b) = B_PAIRS[(t as usize - 4) / 2];
                            mb.preds[0] = a;
                            mb.preds[1] = b;
                        }
                        _ => mb.shape = P8X8,
                    }
                    return Ok(());
                }
                t - 23
            }
            _ => t,
        };
        match intra {
            0 => mb.kind = Kind::INxN,
            1..=24 => {
                mb.kind = Kind::I16;
                mb.i16_mode = ((intra - 1) % 4) as u8;
                mb.cbp = ((((intra - 1) / 4) % 3) << 4) as u8 | if intra >= 13 { 15 } else { 0 };
            }
            25 => mb.kind = Kind::Pcm,
            _ => return bad(),
        }
        Ok(())
    }

    /// Sets 8x8 `q` up from sub_mb_type `t` (Tables 7-17, 7-18).
    pub fn set_sub(&mut self, s: &SliceState, q: usize, t: u32) -> Result<()> {
        let mb = &mut *self.mb;
        let (sub, pred) = if s.kind == h264::P {
            if t > 3 {
                return bad();
            }
            (t as u8, L0)
        } else {
            match t {
                0 => (SDIRECT, 0),
                1..=3 => (S8X8, t as u8),
                4..=9 => (if t.is_multiple_of(2) { S8X4 } else { S4X8 }, [L0, L1, BI][(t as usize - 4) / 2]),
                10..=12 => (S4X4, t as u8 - 9),
                _ => return bad(),
            }
        };
        mb.subs[q] = sub;
        mb.preds[q] = pred;
        Ok(())
    }

    /// ref_idx and mvd of every partition (mb_pred and sub_mb_pred after
    /// the types).
    pub fn inter_syntax<E: Elements>(&mut self, s: &SliceState, e: &mut E) -> Result<()> {
        let shape = self.mb.shape;
        let split = shape == P8X8;
        let parts = PARTS[shape as usize];
        let used = |d: &Self, p: usize, l: usize| d.mb.preds[p] & (1 << l) != 0 && !(split && d.mb.subs[p] == SDIRECT);
        for l in 0..2 {
            let max = s.header.num_ref_idx_minus1[l];
            for (p, &(x, y, w, h)) in parts.iter().enumerate() {
                if !used(self, p, l) {
                    continue;
                }
                let r = if max == 0 || (l == 0 && self.mb.ref0) { 0 } else { e.ref_idx(self, l, x, y, max)? };
                self.mb.refs[l][p] = r;
                if r > 0 {
                    for by in (y..y + h).step_by(2) {
                        for bx in (x..x + w).step_by(2) {
                            self.cur.ref_ctx[l] |= 1 << b8(bx + 4 * by);
                        }
                    }
                }
            }
        }
        for l in 0..2 {
            for (p, &(x, y, w, h)) in parts.iter().enumerate() {
                if !used(self, p, l) {
                    continue;
                }
                let subs: &[(usize, usize, usize, usize)] = if split { SUB_PARTS[self.mb.subs[p] as usize] } else { &[(0, 0, w, h)] };
                for (k, &(sx, sy, sw, sh)) in subs.iter().enumerate() {
                    let (bx, by) = (x + sx, y + sy);
                    let mvd = e.mvd(self, l, bx, by)?;
                    self.mb.mvd[l][if split { p * 4 + k } else { p }] = mvd;
                    let abs = [mvd[0].unsigned_abs().min(64) as u8, mvd[1].unsigned_abs().min(64) as u8];
                    for yy in by..by + sh {
                        for xx in bx..bx + sw {
                            self.mvd_cur[l][xx + 4 * yy] = abs;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub fn apply_qp_delta(&mut self, dqp: i32) {
        self.qp = (self.qp + dqp + 52) % 52;
        self.last_dqp = dqp != 0;
    }

    /// Luma blocks with coefficients, for deblocking.
    pub fn finish_residual(&mut self) {
        let mut nonzero = self.mb.coded;
        if self.mb.transform8 {
            for q in 0..4 {
                if self.mb.coded8 & (1 << q) != 0 {
                    let first = (q & 1) * 2 + (q >> 1) * 8;
                    nonzero |= 0x33 << first;
                }
            }
        }
        self.cur.nonzero = nonzero;
    }
}

/// Where a 4x4 block's coefficients go.
#[derive(Clone, Copy)]
pub(super) enum Target {
    Luma(usize),
    Chroma(usize, usize),
}

fn add_mvd(mvp: [i16; 2], mvd: [i32; 2]) -> Result<[i16; 2]> {
    let x = mvp[0] as i32 + mvd[0];
    let y = mvp[1] as i32 + mvd[1];
    if !(-32768..=32767).contains(&x) || !(-32768..=32767).contains(&y) {
        return bad();
    }
    Ok([x as i16, y as i16])
}

/// Whether a 4x4 or 8x8 prediction mode has the samples it needs.
fn mode_ok<const N: usize, const N2: usize>(mode: u8, e: &Edges<N, N2>) -> bool {
    match mode {
        0 | 3 | 7 => e.has_top,
        1 | 8 => e.has_left,
        2 => true,
        _ => e.has_top && e.has_left && e.has_corner,
    }
}

/// 8.4.2.3.1: implicit weights of a reference pair.
fn implicit_weights(poc: i32, r0: &RefPic, r1: &RefPic) -> [i32; 2] {
    let tb = (poc - r0.poc).clamp(-128, 127);
    let td = (r1.poc - r0.poc).clamp(-128, 127);
    if r0.long || r1.long || td == 0 {
        return [32, 32];
    }
    let tx = (16384 + (td / 2).abs()) / td;
    let dsf = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
    if (dsf >> 2) < -64 || (dsf >> 2) > 128 {
        return [32, 32];
    }
    [64 - (dsf >> 2), dsf >> 2]
}
