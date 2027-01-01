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
use super::tables::{qp_chroma, FIELD4, FIELD8, NORM4, NORM8, ZIGZAG4, ZIGZAG8};
use super::{idct, Error};
use crate::h264::{self, Matrices, Pps, Slice, Sps};

/// A reference picture as a slice sees it.
pub(super) struct RefPic<T> {
    pub pic: Arc<Picture<T>>,
    /// The field taken, `None` for the frame.
    pub field: Option<usize>,
    /// [`Picture::key`] of what is taken.
    pub key: u32,
    pub poc: i32,
    /// Order counts of the top and the bottom field.
    pub pocs: [i32; 2],
    pub long: bool,
}

impl<T> Clone for RefPic<T> {
    fn clone(&self) -> Self {
        Self { pic: self.pic.clone(), field: self.field, key: self.key, poc: self.poc, pocs: self.pocs, long: self.long }
    }
}

/// One slice to decode.
pub(super) struct SliceJob<T> {
    pub header: Slice,
    /// The NAL unit without emulation prevention, [`PADDING`] zeros after it.
    pub data: Vec<u8>,
    pub lists: [Vec<RefPic<T>>; 2],
    /// A data partition A: the residual is in partitions B (intra) and C.
    pub partitioned: bool,
    /// Partitions B and C as `data` holds the NAL unit, with the bit of
    /// their slice data after the header byte; `None` when lost.
    pub parts: [Option<(Vec<u8>, usize)>; 2],
}

/// One picture to decode.
pub(super) struct PictureJob<T> {
    pub pic: Arc<Picture<T>>,
    pub sps: Arc<Sps>,
    pub pps: Arc<Pps>,
    /// The field decoded, `None` for a frame.
    pub field: Option<usize>,
    pub poc: i32,
    /// Order counts of the frame's top and bottom field.
    pub pocs: [i32; 2],
    pub slices: Vec<SliceJob<T>>,
    pub filters: Vec<SliceFilter>,
    /// What macroblocks no slice covers are copied from.
    pub fallback: Option<Arc<Picture<T>>>,
    /// The slice group of each macroblock address, with slice groups.
    pub groups: Option<Vec<u8>>,
    /// Slices may leave rows for later ones: rows are finished only once
    /// all are decoded (slice groups, redundant slices, which come last
    /// and fill in only what the primary ones left out).
    pub deferred: bool,
}

/// Dequantisation factors: LevelScale shifted by qP / 6 for each list,
/// qP and raster position.
pub(super) struct Scales {
    pub s4: [Vec<[i32; 16]>; 6],
    pub s8: [Vec<[i32; 64]>; 6],
}

impl Scales {
    /// Factors for qP below `qps`.
    pub fn new(m: &Matrices, qps: usize) -> Box<Self> {
        let mut s = Box::new(Self { s4: Default::default(), s8: Default::default() });
        for list in 0..6 {
            let mut weight = [0i32; 16];
            for (k, &pos) in ZIGZAG4.iter().enumerate() {
                weight[pos as usize] = m.l4[list][k] as i32;
            }
            s.s4[list] = (0..qps)
                .map(|qp| {
                    std::array::from_fn(|pos| {
                        let (i, j) = (pos / 4, pos % 4);
                        let class = if i % 2 == 0 && j % 2 == 0 {
                            0
                        } else if i % 2 == 1 && j % 2 == 1 {
                            1
                        } else {
                            2
                        };
                        (weight[pos] * NORM4[qp % 6][class] as i32) << (qp / 6)
                    })
                })
                .collect();
        }
        for list in 0..6 {
            let mut weight = [0i32; 64];
            for (k, &pos) in ZIGZAG8.iter().enumerate() {
                weight[pos as usize] = m.l8[list][k] as i32;
            }
            s.s8[list] = (0..qps)
                .map(|qp| {
                    std::array::from_fn(|pos| {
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
                        (weight[pos] * NORM8[qp % 6][class] as i32) << (qp / 6)
                    })
                })
                .collect();
        }
        s
    }
}

/// Per thread buffers kept from picture to picture.
pub(super) struct Scratch<T> {
    /// The bottom line of the macroblock row above, before deblocking.
    top: [Vec<T>; 3],
    /// CABAC mvd magnitudes of the whole picture's macroblocks.
    pub mvd: Vec<[[[u8; 2]; 16]; 2]>,
    scales: Option<(Matrices, usize, Box<Scales>)>,
}

impl<T> Default for Scratch<T> {
    fn default() -> Self {
        Self { top: Default::default(), mvd: Vec::new(), scales: None }
    }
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

/// Dequantised coefficients of one colour plane in raster order: 4x4
/// blocks by raster index (chroma blocks two to a row below 4:4:4), or
/// 8x8 blocks, with the blocks that have any.
pub(super) struct Res<C> {
    pub b4: [[C; 16]; 16],
    pub b8: [[C; 64]; 4],
    pub coded: u16,
    pub coded8: u8,
}

impl<C: Coef> Default for Res<C> {
    fn default() -> Self {
        Self { b4: [[C::default(); 16]; 16], b8: [[C::default(); 64]; 4], coded: 0, coded8: 0 }
    }
}

pub(super) struct Mb<C> {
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
    /// Luma (or the colour plane coded), Cb, Cr.
    pub res: [Res<C>; 3],
    pub pcm: Option<usize>,
    /// P_8x8ref0.
    pub ref0: bool,
    /// TransformBypassModeFlag: levels are the residual.
    pub bypass: bool,
    /// Levels are kept as they are for SP and SI decoding.
    pub raw: bool,
    /// An SI macroblock.
    pub si: bool,
}

impl<C: Coef> Default for Mb<C> {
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
            res: Default::default(),
            pcm: None,
            ref0: false,
            bypass: false,
            raw: false,
            si: false,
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
pub(super) struct SliceState<'a, T> {
    pub header: &'a Slice,
    pub index: u32,
    pub kind: u32,
    pub lists: &'a [Vec<RefPic<T>>; 2],
    pub direct_spatial: bool,
    pub direct_8x8: bool,
    pub constrained_intra: bool,
    pub transform_8x8_mode: bool,
    pub chroma_offset: [i32; 2],
    pub explicit: Option<Explicit>,
    /// Implicit bi-prediction weights by reference pair.
    pub implicit: Option<Vec<[i32; 2]>>,
    /// Temporal direct DistScaleFactor by list 0 reference; `None` copies.
    pub dist_scale: Vec<Option<i32>>,
    /// The list 0 index of each picture id direct prediction maps to.
    pub col_map: Vec<(u32, i8)>,
    /// What field macroblocks of a frame take in place of the above, by
    /// parity; empty unless the frame mixes field and frame macroblocks.
    pub fields: Vec<FieldRefs<T>>,
    /// SP and SI slices, which `kind` calls P and I.
    pub switching: Option<Switching>,
}

/// What SP and SI slices decode with.
#[derive(Clone, Copy)]
pub(super) struct Switching {
    /// An SI slice: mb_type 0 is the SI macroblock.
    pub si: bool,
    /// sp_for_switch_flag.
    pub switch: bool,
    /// QSY.
    pub qs: i32,
}

/// The reference fields of a field macroblock in a frame (8.4.2.1): each
/// frame of a list gives its field of the macroblock's parity, then the
/// other one.
pub(super) struct FieldRefs<T> {
    pub lists: [Vec<RefPic<T>>; 2],
    pub implicit: Option<Vec<[i32; 2]>>,
    pub dist_scale: Vec<Option<i32>>,
}

/// The picture-wide side of decoding, and the macroblock being decoded.
pub(super) struct Decoder<'a, T: Sample> {
    pub job: &'a PictureJob<T>,
    pub pic: &'a Picture<T>,
    pub width: usize,
    pub height: usize,
    /// Samples from one line of the current macroblock to the next, in
    /// luma and in chroma: two picture lines for field macroblocks of a
    /// frame.
    pub stride: usize,
    pub cstride: usize,
    /// Samples a picture line in luma and in chroma.
    pub pst: [usize; 2],
    /// MbaffFrameFlag: macroblocks come in pairs, each pair frame or
    /// field coded.
    pub mbaff: bool,
    /// The top macroblocks of the pairs left, above, above right and
    /// above left, when in the slice (MBAFF).
    pub pairs: [Option<usize>; 4],
    pub scratch: &'a mut Scratch<T>,
    pub scales: *const Scales,
    /// Rows deblocked and published.
    pub finished: usize,
    /// ChromaArrayType.
    pub cat: u8,
    /// Chroma subsampling shifts, and MbWidthC and MbHeightC.
    pub sx: u32,
    pub sy: u32,
    pub cw: usize,
    pub ch: usize,
    /// Largest sample and QpBdOffset of luma and of chroma.
    pub max: [i32; 2],
    pub qp_off: [i32; 2],
    /// The colour plane decoded when they are coded apart, else 0, and
    /// where its macroblocks start.
    pub colour: usize,
    mb_base: usize,
    /// The field decoded, `None` for a frame, and where its macroblock rows
    /// start in the picture's storage.
    pub parity: Option<usize>,
    field_rows: usize,
    /// qpprime_y_zero_transform_bypass_flag.
    pub lossless: bool,
    /// The macroblock is a field macroblock: coefficients come in field
    /// scan order, CABAC takes field contexts.
    pub field: bool,
    // The macroblock being decoded; `addr` is its place in raster order,
    // a pair's top macroblock a row above its bottom one in MBAFF.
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
    pub mb: Box<Mb<T::Coef>>,
    /// QPY, below 0 only above 8 bits.
    pub qp: i32,
    pub last_dqp: bool,
    /// [`PictureJob::groups`].
    groups: Option<&'a [u8]>,
    deferred: bool,
    /// Partitions B and C of a partitioned slice.
    pub parts: Option<Parts<'a>>,
    /// Inter neighbours count no coefficients for CAVLC: an intra
    /// macroblock of a partitioned slice with constrained intra prediction.
    pub nc_intra: bool,
}

/// Readers of partitions B and C, and B's data for I_PCM samples.
pub(super) struct Parts<'a> {
    pub readers: [Option<Reader<'a>>; 2],
    pub intra: &'a [u8],
}

pub(super) const A: usize = 0;
pub(super) const B: usize = 1;
pub(super) const C: usize = 2;
pub(super) const D: usize = 3;

/// Decodes a whole picture; every row ends published, whatever happens.
pub(super) fn decode_picture<T: Sample>(job: &PictureJob<T>, scratch: &mut Scratch<T>) {
    let pic = &*job.pic;
    let width = pic.width_mbs;
    let height = if job.field.is_some() { pic.height_mbs / 2 } else { pic.height_mbs };
    let field_rows = job.field.map_or(0, |f| f * height);
    let format = pic.format;
    let (stride, cstride) = pic.strides();
    for (t, top) in scratch.top.iter_mut().enumerate() {
        top.resize(if t == 0 { stride } else { cstride }, T::default());
    }
    scratch.mvd.resize(width * height, Default::default());
    let qp_off = format.depth.map(|d| 6 * (d as i32 - 8));
    // qP reaches 51 + QpBdOffset, and 3 more for 4:2:2 chroma DC.
    let qps = 55 + qp_off[0].max(qp_off[1]) as usize;
    let matrices = job.pps.matrices(&job.sps);
    let fresh = match &scratch.scales {
        Some((m, n, _)) => m.l4 != matrices.l4 || m.l8 != matrices.l8 || *n != qps,
        None => true,
    };
    if fresh {
        let s = Scales::new(&matrices, qps);
        scratch.scales = Some((matrices, qps, s));
    }
    let scales: *const Scales = &*scratch.scales.as_ref().unwrap().2;
    let mb_base = |colour: usize| (colour * pic.height_mbs + field_rows) * width;
    for colour in 0..format.planes() {
        // SAFETY: The picture, or this field of it, is new to this thread
        // and no one reads it yet.
        for m in unsafe { pic.mbs.write(mb_base(colour)..mb_base(colour) + width * height) } {
            m.slice = NONE;
        }
    }
    let (sx, sy) = format.shift();
    let mut d = Decoder {
        job,
        pic,
        width,
        height,
        stride,
        cstride,
        pst: [stride, cstride],
        mbaff: job.sps.mbaff && job.field.is_none(),
        pairs: [None; 4],
        scratch,
        scales,
        finished: 0,
        cat: format.array_type(),
        sx,
        sy,
        cw: 16 >> sx,
        ch: 16 >> sy,
        max: format.depth.map(|d| (1 << d) - 1),
        qp_off,
        colour: 0,
        mb_base: 0,
        parity: job.field,
        field_rows,
        lossless: job.sps.transform_bypass,
        field: job.field.is_some(),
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
        groups: job.groups.as_deref(),
        deferred: job.deferred,
        parts: None,
        nc_intra: false,
    };
    for colour in 0..format.planes() {
        d.colour = colour;
        d.mb_base = mb_base(colour);
        d.finished = 0;
        for (index, slice) in job.slices.iter().enumerate() {
            if format.separate && slice.header.colour_plane as usize != colour {
                continue;
            }
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| d.slice(index as u32, slice)));
            if run.is_err() {
                break;
            }
        }
        let rest = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if d.mbaff {
                d.finish_pairs(height / 2);
            } else {
                d.finish_rows(height);
            }
        }));
        if rest.is_err() {
            break;
        }
    }
    pic.publish(job.field, height);
}

impl<'a, T: Sample> Decoder<'a, T> {
    pub fn mbinfo(&self, addr: usize) -> &MbInfo {
        let at = self.mb_base + addr;
        // SAFETY: Macroblocks of this picture are only written by this
        // thread, in `store`, never while a reference from here lives.
        unsafe { &self.pic.mbs.read(at..at + 1)[0] }
    }

    pub fn set_mbinfo(&self, addr: usize, m: MbInfo) {
        let at = self.mb_base + addr;
        // SAFETY: This thread alone writes the picture's macroblocks; no
        // reference into them lives here.
        unsafe { self.pic.mbs.write(at..at + 1)[0] = m };
    }

    pub fn nb(&self, n: usize) -> Option<&MbInfo> {
        self.nbs[n].map(|a| self.mbinfo(a))
    }

    pub fn scales(&self) -> &'a Scales {
        // SAFETY: Points into `scratch`, unchanged while the picture decodes.
        unsafe { &*self.scales }
    }

    /// Whether macroblocks code chroma apart from luma: 4:2:0 and 4:2:2.
    #[inline(always)]
    pub fn chroma(&self) -> bool {
        self.cat == 1 || self.cat == 2
    }

    /// Colour planes coded like luma: three for 4:4:4, else one.
    #[inline(always)]
    pub fn luma_planes(&self) -> usize {
        if self.cat == 3 { 3 } else { 1 }
    }

    /// Samples of decoding plane `p`: 0 luma or the colour plane coded
    /// apart, 1 Cb, 2 Cr.
    fn shared(&self, p: usize) -> &'a Shared<T> {
        let pic: &'a Picture<T> = self.pic;
        match if p == 0 { self.colour } else { p } {
            0 => &pic.luma,
            1 => &pic.cb,
            _ => &pic.cr,
        }
    }

    /// Macroblock width and height and the line stride of plane `p`.
    #[inline(always)]
    pub fn geometry(&self, p: usize) -> (usize, usize, usize) {
        if p == 0 { (16, 16, self.pst[0]) } else { (self.cw, self.ch, self.pst[1]) }
    }

    /// Samples from one line of the macroblock to the next in plane `p`.
    #[inline(always)]
    pub fn mb_stride(&self, p: usize) -> usize {
        if p == 0 { self.stride } else { self.cstride }
    }

    /// Lines `first..end` of plane `p` of the picture decoded (of the
    /// field, when fields are stored apart).
    ///
    /// # Safety
    ///
    /// The lines are not published, and no other slice of them lives while
    /// this one does.
    #[allow(clippy::mut_from_ref)]
    unsafe fn lines_mut(&self, p: usize, first: usize, end: usize) -> &'a mut [T] {
        let (_, mh, st) = self.geometry(p);
        let base = self.field_rows * mh;
        // SAFETY: As the caller keeps.
        unsafe { self.shared(p).write((base + first) * st..(base + end) * st) }
    }

    /// The current macroblock row of plane `p` (in MBAFF the pair rows
    /// above and of the macroblock), and where the macroblock's first
    /// sample is in it; its lines are [`mb_stride`](Self::mb_stride) apart.
    ///
    /// # Safety
    ///
    /// No other slice of the rows lives while this one does.
    #[allow(clippy::mut_from_ref)]
    pub(super) unsafe fn row_mut(&self, p: usize) -> (&'a mut [T], usize) {
        let (mw, mh, st) = self.geometry(p);
        if self.mbaff {
            let (pair, b) = (self.mby >> 1, self.mby & 1);
            let first = pair.saturating_sub(1) * 2 * mh;
            let line = pair * 2 * mh + if self.field { b } else { mh * b };
            // SAFETY: The pair rows are not published (see `finish_pairs`);
            // the caller keeps other slices of them away.
            let rows = unsafe { self.lines_mut(p, first, (pair + 1) * 2 * mh) };
            return (rows, (line - first) * st + self.mbx * mw);
        }
        // SAFETY: The current row is not published; the caller keeps other
        // slices of it away.
        let rows = unsafe { self.lines_mut(p, self.mby * mh, (self.mby + 1) * mh) };
        (rows, self.mbx * mw)
    }

    /// Largest sample of plane `p`.
    #[inline(always)]
    fn max_of(&self, p: usize) -> i32 {
        self.max[(p > 0) as usize]
    }

    fn slice(&mut self, index: u32, job: &'a SliceJob<T>) {
        let h = &job.header;
        let pps = &*self.job.pps;
        let total = self.width * self.height;
        // In MBAFF frames slices start at a pair.
        let mut addr = h.first_mb as usize * (1 + self.mbaff as usize);
        if addr >= total {
            return;
        }
        let Some(state) = self.slice_state(index, job) else {
            return;
        };
        let qp = 26 + pps.init_qp_minus26 + h.qp_delta;
        if !(-self.qp_off[0]..=51).contains(&qp) {
            return;
        }
        self.qp = qp;
        self.last_dqp = false;
        // Coefficients a failed slice left behind.
        *self.mb = Mb::default();
        let start = h.header_bits as usize - 8;
        let data = &job.data[1..];
        #[cfg(test)]
        super::tests::record(None);
        self.parts = job.partitioned.then(|| Parts {
            readers: [0, 1].map(|k| job.parts[k].as_ref().map(|(d, at)| Reader::new(&d[1..], *at))),
            intra: job.parts[0].as_ref().map_or(&[][..], |(d, _)| &d[1..]),
        });
        if self.mbaff {
            let _ = if pps.cabac {
                let init = if state.kind == h264::I { 0 } else { 1 + h.cabac_init_idc as usize };
                let mut c = Cabac::new(&data[..data.len() - PADDING], start.div_ceil(8), init, qp);
                self.mbaff_cabac(&state, &mut c, addr)
            } else {
                self.mbaff_cavlc(&state, &mut Reader::new(data, start), addr)
            };
            return;
        }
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
                addr = self.next_mb(addr);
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
                addr = self.next_mb(addr);
                if addr >= total {
                    break if skip_run.is_some_and(|n| n > 0) { bad() } else { Ok(()) };
                }
            }
        };
        let _ = result;
    }

    /// The next macroblock of the slice's slice group.
    #[inline(always)]
    pub fn next_mb(&self, addr: usize) -> usize {
        match self.groups {
            None => addr + 1,
            Some(g) => {
                let own = g[addr];
                (addr + 1..g.len()).find(|&a| g[a] == own).unwrap_or(g.len())
            }
        }
    }

    fn slice_state(&self, index: u32, job: &'a SliceJob<T>) -> Option<SliceState<'a, T>> {
        let h = &job.header;
        let sps = &*self.job.sps;
        let pps = &*self.job.pps;
        let switching = (h.kind == h264::SP || h.kind == h264::SI)
            .then(|| {
                let qs = 26 + pps.init_qs_minus26 + h.qs_delta;
                Switching { si: h.kind == h264::SI, switch: h.sp_for_switch, qs }
            });
        // SP and SI slices are 8-bit 4:2:0 CAVLC (Extended profile).
        if switching.is_some_and(|w| pps.cabac || self.cat != 1 || self.qp_off != [0, 0] || !(0..=51).contains(&w.qs)) {
            return None;
        }
        let kind = match h.kind {
            h264::SP => h264::P,
            h264::SI => h264::I,
            k => k,
        };
        let lists = &job.lists;
        let mut s = SliceState {
            header: h,
            index,
            kind,
            lists,
            direct_spatial: h.direct_spatial_mv_pred,
            direct_8x8: sps.direct_8x8_inference,
            constrained_intra: pps.constrained_intra_pred,
            transform_8x8_mode: pps.transform_8x8,
            chroma_offset: [pps.chroma_qp_index_offset, pps.second_chroma_qp_index_offset],
            explicit: None,
            implicit: None,
            dist_scale: Vec::new(),
            col_map: Vec::new(),
            fields: Vec::new(),
            switching,
        };
        let lists_used = match kind {
            h264::B => 2,
            h264::P => 1,
            _ => 0,
        };
        for l in 0..lists_used {
            if lists[l].len() != h.num_ref_idx_minus1[l] as usize + 1 {
                return None;
            }
        }
        if let Some(w) = &h.weights {
            // Offsets count in 8-bit steps (8-449 to 8-451 with the High
            // profiles' scaling).
            let (ly, lc) = (self.qp_off[0] / 6, self.qp_off[1] / 6);
            let mut e: [Vec<[(i32, i32); 3]>; 2] = Default::default();
            for l in 0..lists_used {
                for i in 0..lists[l].len() {
                    let luma = w.luma[l].get(i).copied().flatten().unwrap_or((1 << w.luma_log2_denom, 0));
                    let c = w.chroma[l].get(i).copied().flatten().unwrap_or([(1 << w.chroma_log2_denom, 0); 2]);
                    e[l].push([(luma.0, luma.1 << ly), (c[0].0, c[0].1 << lc), (c[1].0, c[1].1 << lc)]);
                }
            }
            s.explicit = Some((e, w.luma_log2_denom, w.chroma_log2_denom));
        }
        let implicit = s.explicit.is_none() && kind == h264::B && pps.weighted_bipred_idc == 2;
        // Implicit weights and DistScaleFactors of lists as seen from order
        // count `poc`.
        let weights = |poc: i32, lists: &[Vec<RefPic<T>>; 2]| {
            let mut t = Vec::with_capacity(lists[0].len() * lists[1].len());
            for r0 in &lists[0] {
                for r1 in &lists[1] {
                    t.push(implicit_weights(poc, r0, r1));
                }
            }
            t
        };
        let dist_scale = |poc: i32, lists: &[Vec<RefPic<T>>; 2]| {
            let p1 = &lists[1][0];
            let scale = |r0: &RefPic<T>| {
                let td = (p1.poc - r0.poc).clamp(-128, 127);
                if r0.long || td == 0 {
                    return None;
                }
                let tb = (poc - r0.poc).clamp(-128, 127);
                let tx = (16384 + (td / 2).abs()) / td;
                Some(((tb * tx + 32) >> 6).clamp(-1024, 1023))
            };
            lists[0].iter().map(scale).collect::<Vec<_>>()
        };
        if implicit {
            s.implicit = Some(weights(self.job.poc, lists));
        }
        if kind == h264::B {
            s.dist_scale = dist_scale(self.job.poc, lists);
            for (i, r0) in lists[0].iter().enumerate().rev() {
                s.col_map.retain(|&(key, _)| key != r0.key);
                s.col_map.push((r0.key, i as i8));
            }
        }
        if self.mbaff {
            for (b, &poc) in self.job.pocs.iter().enumerate() {
                let field = |r: &RefPic<T>, f: usize| RefPic {
                    pic: r.pic.clone(),
                    field: Some(f),
                    key: r.pic.key(Some(f)),
                    poc: r.pocs[f],
                    pocs: r.pocs,
                    long: r.long,
                };
                let lists = [0, 1].map(|l| lists[l].iter().flat_map(|r| [field(r, b), field(r, 1 - b)]).collect::<Vec<_>>());
                let implicit = implicit.then(|| weights(poc, &lists));
                let dist_scale = if kind == h264::B { dist_scale(poc, &lists) } else { Vec::new() };
                s.fields.push(FieldRefs { lists, implicit, dist_scale });
            }
        }
        Some(s)
    }

    /// Sets up the macroblock at `addr`: neighbours, and the rows above
    /// finished.
    pub fn start_mb(&mut self, s: &SliceState<T>, addr: usize) -> Result<()> {
        let (x, y) = (addr % self.width, addr / self.width);
        if self.deferred {
            if !self.mbaff {
                self.load_top(x, y);
            }
        } else if self.mbaff {
            self.finish_pairs((y >> 1).saturating_sub(1));
        } else {
            self.finish_rows(y);
        }
        if self.mbinfo(addr).slice != NONE {
            return bad();
        }
        self.addr = addr;
        self.mbx = x;
        self.mby = y;
        let w = self.width;
        let avail = |d: &Self, ok: bool, a: usize| (ok && d.mbinfo(a).slice == s.index).then_some(a);
        if self.mbaff {
            // Neighbours come from set_field once the pair's coding is known.
            let (top, py) = (addr - (y & 1) * w, y >> 1);
            self.pairs = [
                avail(self, x > 0, top.wrapping_sub(1)),
                avail(self, py > 0, top.wrapping_sub(2 * w)),
                avail(self, py > 0 && x + 1 < w, top.wrapping_sub(2 * w).wrapping_add(1)),
                avail(self, py > 0 && x > 0, top.wrapping_sub(2 * w + 1)),
            ];
        } else {
            self.nbs = [
                avail(self, x > 0, addr.wrapping_sub(1)),
                avail(self, y > 0, addr.wrapping_sub(w)),
                avail(self, y > 0 && x + 1 < w, addr.wrapping_sub(w).wrapping_add(1)),
                avail(self, y > 0 && x > 0, addr.wrapping_sub(w + 1)),
            ];
        }
        self.cur = MbInfo { slice: s.index, ..MbInfo::default() };
        self.mvd_cur = Default::default();
        self.done = 0;
        let mb = &mut *self.mb;
        for r in &mut mb.res {
            r.coded = 0;
            r.coded8 = 0;
        }
        mb.transform8 = false;
        mb.cbp = 0;
        mb.pcm = None;
        mb.bypass = false;
        mb.raw = false;
        mb.si = false;
        Ok(())
    }

    /// With rows left unfinished, the line above the macroblock at (`x`,
    /// `y`) as intra prediction takes it from the finished rows.
    fn load_top(&mut self, x: usize, y: usize) {
        if y == 0 {
            return;
        }
        let planes = if self.cat == 0 { 1 } else { 3 };
        for p in 0..planes {
            let (mw, mh, st) = self.geometry(p);
            let (from, to) = ((x * mw).saturating_sub(1), (x * mw + 2 * mw).min(st));
            // SAFETY: Nothing is published or otherwise borrowed while rows
            // are left unfinished.
            let line = unsafe { self.lines_mut(p, y * mh - 1, y * mh) };
            self.scratch.top[p][from..to].copy_from_slice(&line[from..to]);
        }
    }

    /// After parsing: motion, reconstruction, and the macroblock's data kept.
    pub fn finish_mb(&mut self, s: &SliceState<T>) -> Result<()> {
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
        if self.field {
            self.cur.flags |= FIELD;
        }
        if s.switching.is_some() {
            self.cur.flags |= SWITCHING | if self.mb.si { SI_MB } else { 0 };
        }
        if kind == Kind::Pcm {
            self.cur.qp = 0;
            self.cur.cbp = 0x2f;
            self.cur.cbf = u64::MAX;
            self.cur.totals = [16; 48];
            self.cur.nonzero = 0xffff;
        } else {
            self.cur.qp = self.qp as i8;
            self.cur.cbp = self.mb.cbp;
        }
        if intra {
            self.cur.ref_idx = [[-1; 4]; 2];
        }
        self.reconstruct(s)?;
        let addr = self.addr;
        self.scratch.mvd[addr] = self.mvd_cur;
        self.set_mbinfo(addr, self.cur);
        Ok(())
    }

    /// Finishes every row above `row`: fills in macroblocks no slice
    /// covered, keeps the bottom line for intra prediction, deblocks, and
    /// publishes the rows that are now final.
    pub fn finish_rows(&mut self, row: usize) {
        let planes = if self.cat == 0 { 1 } else { 3 };
        while self.finished < row {
            let r = self.finished;
            self.conceal_row(r);
            for p in 0..planes {
                let (_, mh, _) = self.geometry(p);
                // SAFETY: Rows from `r - 1` on are not published yet.
                let src = unsafe { self.lines_mut(p, r * mh + mh - 1, r * mh + mh) };
                self.scratch.top[p].copy_from_slice(src);
            }
            let (stride, cs, ch) = (self.stride, self.cstride, self.ch);
            let first = (r * 16).saturating_sub(4);
            let cfirst = (r * ch).saturating_sub(4);
            let w = self.width;
            let base = self.mb_base;
            // SAFETY: As above; nothing else of these rows is borrowed.
            unsafe {
                let row = self.pic.mbs.read(base + r * w..base + (r + 1) * w);
                let above = (r > 0).then(|| self.pic.mbs.read(base + (r - 1) * w..base + r * w));
                let chroma = |p: usize| if planes == 3 { self.lines_mut(p, cfirst, (r + 1) * ch) } else { Default::default() };
                let mut rows = deblock::Rows {
                    planes: [self.lines_mut(0, first, (r + 1) * 16), chroma(1), chroma(2)],
                    top: [r * 16 - first, r * ch - cfirst],
                    stride: [stride, cs],
                    chroma: self.cat,
                    shift: (self.sx, self.sy),
                    depth: self.pic.format.depth,
                    field: self.field,
                };
                deblock::filter_row(&mut rows, w, row, above, &self.job.filters);
            }
            self.finished = r + 1;
            if !self.pic.format.separate {
                self.pic.publish(self.parity, if self.finished == self.height { self.height } else { r });
            }
        }
    }

    /// [`finish_rows`](Self::finish_rows) for the pair rows of an MBAFF
    /// frame above `pairs`. Intra prediction reads the pair row above the
    /// current one as decoded, so that one is left for later.
    pub fn finish_pairs(&mut self, pairs: usize) {
        let planes = if self.cat == 0 { 1 } else { 3 };
        while self.finished < pairs {
            let r = self.finished;
            self.conceal_row(2 * r);
            self.conceal_row(2 * r + 1);
            let ([stride, cs], ch) = (self.pst, self.ch);
            // Field filtering of a top edge reaches 8 lines up.
            let first = (r * 32).saturating_sub(8);
            let cfirst = (r * 2 * ch).saturating_sub(8);
            let w = self.width;
            let base = self.mb_base;
            // SAFETY: Pair rows from `r - 1` on are not published yet;
            // nothing else of them is borrowed.
            unsafe {
                let mbs = self.pic.mbs.read(base + 2 * r * w..base + (2 * r + 2) * w);
                let above = (r > 0).then(|| self.pic.mbs.read(base + (2 * r - 2) * w..base + 2 * r * w));
                let chroma = |p: usize| if planes == 3 { self.lines_mut(p, cfirst, (r + 1) * 2 * ch) } else { Default::default() };
                let mut rows = deblock::Rows {
                    planes: [self.lines_mut(0, first, (r + 1) * 32), chroma(1), chroma(2)],
                    top: [r * 32 - first, r * 2 * ch - cfirst],
                    stride: [stride, cs],
                    chroma: self.cat,
                    shift: (self.sx, self.sy),
                    depth: self.pic.format.depth,
                    field: false,
                };
                deblock::filter_pairs(&mut rows, w, mbs, above, &self.job.filters);
            }
            self.finished = r + 1;
            if !self.pic.format.separate {
                let done = if 2 * self.finished == self.height { self.height } else { 2 * r };
                self.pic.publish(None, done);
            }
        }
    }

    /// Macroblocks of row `r` no slice decoded: copied from the fallback
    /// picture, or grey.
    fn conceal_row(&mut self, r: usize) {
        let w = self.width;
        let planes = if self.cat == 0 { 1 } else { 3 };
        for x in 0..w {
            let addr = r * w + x;
            if self.mbinfo(addr).slice != NONE {
                continue;
            }
            // A field copies the other field of its frame, or the same
            // field of a picture stored alike.
            let fallback = self.job.fallback.as_ref().filter(|f| f.fields == self.pic.fields);
            let from = match self.parity {
                Some(f) if fallback.is_some_and(|b| std::ptr::eq(&**b, self.pic)) => Some(1 - f),
                f => f,
            };
            if let Some(f) = fallback {
                f.wait(from, (r + 1) * 16 - 1);
            }
            for p in 0..planes {
                let (mw, mh, st) = self.geometry(p);
                let grey = T::of((self.max_of(p) + 1) >> 1);
                let plane = if p == 0 { self.colour } else { p };
                let base = (from.unwrap_or(0) * self.height + r) * mh * st;
                // SAFETY: Row `r` is not published; the fallback's row is final.
                unsafe {
                    let dst = self.lines_mut(p, r * mh, (r + 1) * mh);
                    let src = fallback.map(|f| f.plane(plane).read(base..base + mh * st));
                    for line in 0..mh {
                        let at = line * st + x * mw;
                        match src {
                            Some(s) => dst[at..at + mw].copy_from_slice(&s[at..at + mw]),
                            None => dst[at..at + mw].fill(grey),
                        }
                    }
                }
            }
            self.set_mbinfo(addr, MbInfo { slice: NONE - 1, flags: INTRA | CONCEALED, ..MbInfo::default() });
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
        if self.mbaff {
            return self.locate_mbaff(bx, by);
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

    /// [`locate`](Self::locate) for luma sample (`xn`, `yn`): which sample
    /// of a block matters next to pairs coded the other way.
    #[inline(always)]
    fn locate_sample(&self, xn: i32, yn: i32) -> Option<(Option<usize>, usize)> {
        if self.mbaff && !((0..16).contains(&xn) && (0..16).contains(&yn)) {
            let (pos, xw, ym, _) = self.neighbour(xn, yn, 16, 16)?;
            return Some((Some(pos), xw / 4 + 4 * (ym / 4)));
        }
        self.locate(xn >> 2, yn >> 2)
    }

    /// Reference index and motion vector of the block with luma sample
    /// (`xn`, `yn`), for motion vector prediction; intra macroblocks give
    /// (-1, 0).
    #[inline(always)]
    pub fn nb_motion(&self, list: usize, xn: i32, yn: i32) -> Option<(i8, [i16; 2])> {
        let (mb, blk) = self.locate_sample(xn, yn)?;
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
                let (r, mv) = (m.ref_idx[list][b8(blk)], m.mv[list][blk]);
                // Field and frame neighbours in MBAFF frames (8-217 to 8-220).
                if self.mbaff && r >= 0 {
                    match (self.field, m.flags & FIELD != 0) {
                        (true, false) => return Some((r * 2, [mv[0], mv[1] / 2])),
                        (false, true) => return Some((r >> 1, [mv[0], mv[1].wrapping_mul(2)])),
                        _ => {}
                    }
                }
                Some((r, mv))
            }
        }
    }

    /// The reference lists of the current macroblock: of fields for field
    /// macroblocks of MBAFF frames.
    #[inline(always)]
    pub fn lists<'s>(&self, s: &'s SliceState<T>) -> &'s [Vec<RefPic<T>>; 2] {
        if self.mbaff && self.field { &s.fields[self.mby & 1].lists } else { s.lists }
    }

    /// 8.4.1.3: the motion vector predictor of a partition at 4x4 position
    /// (`x`, `y`), `w` 4x4 blocks wide. `shape` is the macroblock's for
    /// the directional cases of 16x8 and 8x16.
    #[allow(clippy::too_many_arguments)]
    pub fn mvp(&self, list: usize, x: i32, y: i32, w: i32, refi: i8, shape: u8, part: usize) -> [i16; 2] {
        let (x, y) = (4 * x, 4 * y);
        let a = self.nb_motion(list, x - 1, y);
        let b = self.nb_motion(list, x, y - 1);
        let c = self.nb_motion(list, x + 4 * w, y - 1).or_else(|| self.nb_motion(list, x - 1, y - 1));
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
    fn motion(&mut self, s: &SliceState<T>) -> Result<()> {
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
                let parts = PARTS[shape as usize];
                let spatial = if shape == P8X8 && self.mb.subs.contains(&SDIRECT) && s.direct_spatial {
                    self.spatial_refs(s)
                } else {
                    None
                };
                for (p, &(x, y, w, h)) in parts.iter().enumerate() {
                    if shape == P8X8 {
                        let sub = self.mb.subs[p];
                        if sub == SDIRECT {
                            self.direct(s, p, spatial)?;
                            continue;
                        }
                        let pred = self.mb.preds[p];
                        let refs = [0, 1].map(|l| if pred & (1 << l) != 0 { self.mb.refs[l][p] } else { -1 });
                        for (k, &(sx, sy, sw, sh)) in SUB_PARTS[sub as usize].iter().enumerate() {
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
        let lists = self.lists(s);
        for l in 0..2 {
            if self.cur.ref_idx[l].iter().any(|&r| r >= 0 && r as usize >= lists[l].len()) {
                return bad();
            }
        }
        Ok(())
    }

    /// 8.4.1.2.2: the reference indices and predictors of spatial direct
    /// prediction, for the whole macroblock; `None` in temporal mode.
    fn spatial_refs(&self, s: &SliceState<T>) -> Option<([i8; 2], [[i16; 2]; 2])> {
        if !s.direct_spatial {
            return None;
        }
        let mut refs = [-1i8; 2];
        for (l, r) in refs.iter_mut().enumerate() {
            let a = self.nb_motion(l, -1, 0).map_or(-1, |n| n.0);
            let b = self.nb_motion(l, 0, -1).map_or(-1, |n| n.0);
            let c = self.nb_motion(l, 16, -1).or_else(|| self.nb_motion(l, -1, -1)).map_or(-1, |n| n.0);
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
    fn direct(&mut self, s: &SliceState<T>, q: usize, spatial: Option<([i8; 2], [[i16; 2]; 2])>) -> Result<()> {
        let r1 = s.lists[1].first().ok_or(Error::Bad)?;
        let col = &*r1.pic;
        let (qx, qy) = ((q & 1) * 2, (q >> 1) * 2);
        // Spatial prediction looks at the co-located block only to zero
        // vectors that aren't zero already.
        let col_needed = match spatial {
            Some((refs, mvs)) => (0..2).any(|l| refs[l] == 0 && mvs[l] != [0, 0]),
            None => true,
        };
        // The parity of a field macroblock of a frame, and of the field of
        // colPic nearer in order for a frame macroblock.
        let mbaff_field = self.mbaff && self.field;
        let parity = self.parity.unwrap_or(self.mby & 1);
        let nearer = || {
            let poc = self.job.poc;
            if (r1.pocs[0] - poc).abs() < (r1.pocs[1] - poc).abs() { 0 } else { 1 }
        };
        // colPic (8.4.1.2.1): a field of it when its fields are stored apart.
        let col_field = match (col.fields, self.parity) {
            (false, _) => None,
            (true, Some(_)) => r1.field,
            (true, None) => Some(if mbaff_field { parity } else { nearer() }),
        };
        // The row of mbAddrCol where colPic keeps it, and vertMvScale: -1
        // frame to field, 1 field to frame (Table 8-8). In a frame with
        // field macroblock pairs a pair's top macroblock is its top field's.
        let (w, x, y8) = (self.width, self.mbx, qy / 2);
        let field_row = if mbaff_field { self.mby >> 1 } else { self.mby };
        let pair_field = |row: usize| {
            // The whole pair is waited for before its coding is read.
            col.wait(None, (row | 1) * 16 + 15);
            col.mb(self.colour, 0, row * w + x).flags & FIELD != 0
        };
        let (col_row, scale) = match (self.field, col_field) {
            (true, Some(_)) => (field_row, 0),
            (true, None) if self.job.sps.mbaff && pair_field(2 * field_row) => (2 * field_row + parity, 0),
            (true, None) => (2 * field_row + y8, -1),
            (false, Some(_)) => (self.mby / 2, 1),
            (false, None) if self.job.sps.mbaff && pair_field(self.mby & !1) => ((self.mby & !1) + nearer(), 1),
            (false, None) => (self.mby, 0),
        };
        let mby = self.mby;
        let y_m = |y_col: usize| match scale {
            -1 => (2 * y_col) % 16,
            1 => 8 * (mby % 2) + 4 * (y_col / 8),
            _ => y_col,
        };
        let col_mb = if col_needed {
            col.wait(col_field, col_row * 16 + 15);
            Some(*col.mb(self.colour, col_field.unwrap_or(0), col_row * w + x))
        } else {
            None
        };
        for k in 0..4 {
            let (bx, by) = (qx + (k & 1), qy + (k >> 1));
            let (cx, cy) = if s.direct_8x8 { (qx + qx / 2, qy + qy / 2) } else { (bx, by) };
            let cblk = cx + 4 * (y_m(cy * 4) / 4);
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
                        && !r1.long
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
                    let (mut mv, r, l) = colinfo.unwrap_or(([0, 0], -1, 0));
                    let r0 = if r < 0 {
                        0
                    } else {
                        let m = col_mb.unwrap();
                        // A field macroblock of a frame indexes fields of
                        // the frames its slice lists.
                        let col_fields = m.flags & FIELD != 0 && !col.fields;
                        let at = if col_fields { r as usize >> 1 } else { r as usize };
                        let key = col.slice_refs(col_field.unwrap_or(0), m.slice).and_then(|t| t[l].get(at)).copied();
                        let key = key.map(|k| if col_fields { k & !3 | (1 + ((col_row & 1) ^ (r as usize & 1)) as u32) } else { k });
                        let find = |key: u32| s.col_map.iter().find(|e| e.0 == key).map_or(0, |e| e.1);
                        // refPicCol as the current macroblock's list holds it.
                        match (key, scale, self.parity) {
                            (None, ..) => 0,
                            (Some(k), 0, _) if mbaff_field => 2 * find(k & !3) + ((k & 3) as usize != 1 + parity) as i8,
                            (Some(k), _, _) if mbaff_field => 2 * find(k),
                            (Some(k), -1, Some(f)) => find(k & !3 | (1 + f as u32)),
                            (Some(k), 1, _) => find(k & !3),
                            (Some(k), ..) => find(k),
                        }
                    };
                    match scale {
                        -1 => mv[1] /= 2,
                        1 => mv[1] = mv[1].wrapping_mul(2),
                        _ => {}
                    }
                    let dist_scale = if mbaff_field { &s.fields[parity].dist_scale } else { &s.dist_scale };
                    let (m0, m1) = match dist_scale.get(r0 as usize).copied().flatten() {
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

    fn reconstruct(&mut self, s: &SliceState<T>) -> Result<()> {
        let kind = self.mb.kind;
        if kind == Kind::Pcm {
            return self.pcm();
        }
        let intra = matches!(kind, Kind::INxN | Kind::I16);
        if s.switching.is_some() && (self.mb.si || !intra) {
            return self.switching_mb(s);
        }
        if intra {
            for p in 0..self.luma_planes() {
                self.intra_luma(s, p)?;
            }
            if self.chroma() {
                self.intra_chroma(s);
            }
        } else {
            self.inter_pred(s);
            for p in 0..self.luma_planes() {
                self.residual_luma(p);
            }
            if self.chroma() {
                self.residual_chroma(None);
            }
        }
        Ok(())
    }

    /// I_PCM samples, read at the bit depth of each plane.
    fn pcm(&mut self) -> Result<()> {
        let at = self.mb.pcm.ok_or(Error::Bad)?;
        let job = self.job.slices.get(self.cur.slice as usize).ok_or(Error::Bad)?;
        let data = match &self.parts {
            Some(parts) => parts.intra,
            None => &job.data[1..],
        };
        let depth = self.pic.format.depth.map(|d| d as usize);
        let planes = if self.cat == 0 { 1 } else { 3 };
        let need = self.pcm_bytes();
        let src = data.get(at..at + need).ok_or(Error::Bad)?;
        let mut bit = 0usize;
        for p in 0..planes {
            let (mw, mh, _) = self.geometry(p);
            let st = self.mb_stride(p);
            let bits = if p == 0 { depth[0] } else { depth[1] };
            // SAFETY: The current row is not published and nothing else borrows it.
            let (rows, x) = unsafe { self.row_mut(p) };
            for r in 0..mh {
                for (i, v) in rows[r * st + x..r * st + x + mw].iter_mut().enumerate() {
                    *v = if bits == 8 {
                        T::of(src[bit / 8 + i] as i32)
                    } else {
                        T::of(read_bits(src, bit + i * bits, bits) as i32)
                    };
                }
                bit += mw * bits;
            }
        }
        Ok(())
    }

    /// Bytes of I_PCM samples.
    pub fn pcm_bytes(&self) -> usize {
        let d = self.pic.format.depth.map(|d| d as usize);
        (256 * d[0] + if self.cat == 0 { 0 } else { 2 * self.cw * self.ch * d[1] }) / 8
    }

    /// Whether a neighbouring macroblock's samples may be used for intra
    /// prediction.
    pub fn intra_ok(&self, s: &SliceState<T>, n: usize) -> bool {
        match self.nb(n) {
            Some(m) => !s.constrained_intra || self.constrained_ok(m),
            None => false,
        }
    }

    /// Whether constrained intra prediction may use macroblock `m`: an
    /// intra one, SI only for SI macroblocks (8.3.1.2).
    #[inline(always)]
    pub fn constrained_ok(&self, m: &MbInfo) -> bool {
        m.intra() && (m.flags & SI_MB == 0 || self.mb.si)
    }

    /// The edge samples of a block of plane `p` at sample (`bx`, `by`) in
    /// the macroblock, `N` wide, from the macroblock row `rows`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn luma_edges<const N: usize, const N2: usize>(
        &self,
        s: &SliceState<T>,
        p: usize,
        rows: &[T],
        origin: usize,
        bx: usize,
        by: usize,
        right_ok: bool,
    ) -> Edges<T, N, N2> {
        if self.mbaff {
            return self.mbaff_edges(s, p, rows, origin, bx, by, right_ok);
        }
        let stride = self.stride;
        let x0 = origin + bx;
        let has_left = bx > 0 || self.intra_ok(s, A);
        let has_top = by > 0 || self.intra_ok(s, B);
        let has_corner = match (bx > 0, by > 0) {
            (true, true) => true,
            (false, true) => self.intra_ok(s, A),
            (true, false) => self.intra_ok(s, B),
            (false, false) => self.intra_ok(s, D),
        };
        let mut e = Edges { top: [T::default(); N2], left: [T::default(); N], corner: T::default(), has_top, has_left, has_corner };
        let top = &self.scratch.top[p];
        let top_row = |x: usize| if by == 0 { top[x] } else { rows[(by - 1) * stride + x] };
        if has_top {
            for (i, t) in e.top[..N].iter_mut().enumerate() {
                *t = top_row(x0 + i);
            }
            let has_right = if by == 0 && bx + N == 16 { self.intra_ok(s, C) } else { right_ok };
            for i in N..N2 {
                e.top[i] = if has_right { top_row(x0 + i) } else { e.top[N - 1] };
            }
        }
        if has_left {
            for i in 0..N {
                e.left[i] = rows[(by + i) * stride + x0 - 1];
            }
        }
        if has_corner {
            e.corner = top_row(x0 - 1);
        }
        e
    }

    /// Intra prediction and residual of plane `p` coded as luma.
    fn intra_luma(&mut self, s: &SliceState<T>, p: usize) -> Result<()> {
        let stride = self.stride;
        let max = self.max_of(p);
        // SAFETY: The current row is not published and nothing else borrows it.
        let (rows, x) = unsafe { self.row_mut(p) };
        match self.mb.kind {
            Kind::I16 => {
                let e = self.luma_edges::<16, 16>(s, p, rows, x, 0, 0, false);
                let mode = self.mb.i16_mode;
                if mode == 3 && !(e.has_top && e.has_left && e.has_corner) || mode == 0 && !e.has_top || mode == 1 && !e.has_left {
                    return bad();
                }
                intra::luma16(mode, &e, &mut rows[x..], stride, max);
                if self.mb.bypass {
                    self.bypass_mb(p, &mut rows[x..], stride, 16, 16, (mode < 2).then_some(mode), max);
                    return Ok(());
                }
                let res = &mut self.mb.res[p];
                for blk in 0..16 {
                    if res.coded & (1 << blk) != 0 {
                        let at = (blk / 4) * 4 * stride + x + (blk % 4) * 4;
                        idct::add4x4(&mut rows[at..], stride, &mut res.b4[blk], max);
                    }
                }
            }
            _ if self.mb.transform8 => {
                for q in 0..4 {
                    let (bx, by) = ((q & 1) * 8, (q >> 1) * 8);
                    // The 8x8 above right is decoded unless it is in this
                    // macroblock's right column or below.
                    let right_ok = by == 0 || q == 2;
                    let e = self.luma_edges::<8, 16>(s, p, rows, x, bx, by, right_ok && q != 3);
                    let mode = self.cur.intra_modes[(by / 4) * 4 + bx / 4];
                    if !mode_ok(mode, &e) {
                        return bad();
                    }
                    let f = intra::filter8(&e);
                    let at = by * stride + x + bx;
                    intra::directional::<T, 8, 16>(mode, &f, &mut rows[at..], stride, (max + 1) >> 1);
                    self.add8(p, q, &mut rows[at..], stride, mode, max);
                }
            }
            _ => {
                for &blk in BLK.iter() {
                    let (bx, by) = ((blk % 4) * 4, (blk / 4) * 4);
                    // Blocks whose above right neighbour comes later.
                    let right_ok = !matches!(blk, 5 | 7 | 11 | 13 | 15);
                    let e = self.luma_edges::<4, 8>(s, p, rows, x, bx, by, right_ok);
                    let mode = self.cur.intra_modes[blk];
                    if !mode_ok(mode, &e) {
                        return bad();
                    }
                    let at = by * stride + x + bx;
                    intra::directional::<T, 4, 8>(mode, &e, &mut rows[at..], stride, (max + 1) >> 1);
                    self.add4(p, blk, &mut rows[at..], stride, mode, max);
                }
            }
        }
        Ok(())
    }

    /// Adds the residual of 4x4 block `blk` of plane `p`; `mode` is the
    /// intra mode lossless blocks follow, above 1 for none.
    #[inline(always)]
    fn add4(&mut self, p: usize, blk: usize, dst: &mut [T], stride: usize, mode: u8, max: i32) {
        let res = &mut self.mb.res[p];
        if res.coded & (1 << blk) == 0 {
            return;
        }
        if self.mb.bypass {
            let mut r: [i32; 16] = res.b4[blk].map(|c| c.get());
            res.b4[blk] = Default::default();
            idct::bypass(dst, stride, &mut r, 4, 4, (mode < 2).then_some(mode), max);
        } else {
            idct::add4x4(dst, stride, &mut res.b4[blk], max);
        }
    }

    /// [`add4`](Self::add4) for 8x8 block `q`.
    #[inline(always)]
    fn add8(&mut self, p: usize, q: usize, dst: &mut [T], stride: usize, mode: u8, max: i32) {
        let res = &mut self.mb.res[p];
        if res.coded8 & (1 << q) == 0 {
            return;
        }
        if self.mb.bypass {
            let mut r: [i32; 64] = res.b8[q].map(|c| c.get());
            res.b8[q] = [T::Coef::default(); 64];
            idct::bypass(dst, stride, &mut r, 8, 8, (mode < 2).then_some(mode), max);
        } else {
            idct::add8x8(dst, stride, &mut res.b8[q], max);
        }
    }

    /// A lossless residual of plane `p` over a whole `w` x `h` macroblock
    /// of 4x4 blocks, for the modes that predict across it.
    #[allow(clippy::too_many_arguments)]
    fn bypass_mb(&mut self, p: usize, dst: &mut [T], stride: usize, w: usize, h: usize, dpcm: Option<u8>, max: i32) {
        let res = &mut self.mb.res[p];
        let mut r = [0i32; 256];
        let across = w / 4;
        for blk in 0..across * (h / 4) {
            if res.coded & (1 << blk) == 0 {
                continue;
            }
            let (bx, by) = ((blk % across) * 4, (blk / across) * 4);
            for (k, c) in res.b4[blk].iter_mut().enumerate() {
                r[(by + k / 4) * w + bx + k % 4] = c.get();
                *c = T::Coef::default();
            }
        }
        idct::bypass(dst, stride, &mut r[..w * h], w, h, dpcm, max);
    }

    /// Chroma prediction of 4:2:0 and 4:2:2, then the residual.
    fn intra_chroma(&mut self, s: &SliceState<T>) {
        self.intra_chroma_pred(s);
        let mode = self.mb.chroma_mode;
        self.residual_chroma((mode == 1 || mode == 2).then(|| 2 - mode));
    }

    /// Chroma prediction of 4:2:0 and 4:2:2 alone.
    pub fn intra_chroma_pred(&mut self, s: &SliceState<T>) {
        if self.ch == 16 {
            self.intra_chroma_sized::<16>(s);
        } else {
            self.intra_chroma_sized::<8>(s);
        }
    }

    fn intra_chroma_sized<const H: usize>(&mut self, s: &SliceState<T>) {
        if self.mbaff {
            self.intra_chroma_mbaff::<H>(s);
            return;
        }
        let cs = self.cstride;
        let has_left = self.intra_ok(s, A);
        let has_top = self.intra_ok(s, B);
        let has_corner = self.intra_ok(s, D);
        let max = self.max[1];
        for p in 1..3 {
            // SAFETY: As in `intra_luma`.
            let (rows, x) = unsafe { self.row_mut(p) };
            let top = &self.scratch.top[p];
            let mut e = Edges { top: [T::default(); 8], left: [T::default(); H], corner: T::default(), has_top, has_left, has_corner };
            if has_top {
                e.top.copy_from_slice(&top[x..x + 8]);
            }
            if has_left {
                for (r, l) in e.left.iter_mut().enumerate() {
                    *l = rows[r * cs + x - 1];
                }
            }
            if has_corner {
                e.corner = top[x - 1];
            }
            intra::chroma::<T, H, 8>(self.mb.chroma_mode, &e, &mut rows[x..], cs, max);
        }
    }

    /// [`intra_chroma`](Self::intra_chroma) in MBAFF frames, where half
    /// of the left samples may be of an inter macroblock that constrained
    /// intra prediction leaves out.
    fn intra_chroma_mbaff<const H: usize>(&mut self, s: &SliceState<T>) {
        let (cs, max, mode) = (self.cstride, self.max[1], self.mb.chroma_mode);
        for p in 1..3 {
            // SAFETY: As in `intra_luma`.
            let (rows, x) = unsafe { self.row_mut(p) };
            let (top, corner) = self.mbaff_chroma_top(s, p, rows);
            let (left, halves) = self.mbaff_chroma_left::<H>(s, p, rows);
            let mut e = Edges {
                top: top.unwrap_or_default(),
                left,
                corner: corner.unwrap_or_default(),
                has_top: top.is_some(),
                has_left: halves[0] && (halves[1] || mode == 0),
                has_corner: corner.is_some(),
            };
            intra::chroma::<T, H, 8>(mode, &e, &mut rows[x..], cs, max);
            if mode == 0 && halves[0] != halves[1] {
                // DC of the lower blocks goes by their own left samples.
                e.has_left = halves[1];
                let mut lower = [T::default(); 128];
                intra::chroma::<T, H, 8>(mode, &e, &mut lower, 8, max);
                for y in H / 2..H {
                    rows[x + y * cs..x + y * cs + 8].copy_from_slice(&lower[y * 8..y * 8 + 8]);
                }
            }
        }
    }

    fn residual_luma(&mut self, p: usize) {
        let stride = self.stride;
        let max = self.max_of(p);
        let res = &self.mb.res[p];
        if res.coded == 0 && res.coded8 == 0 {
            return;
        }
        // SAFETY: As in `intra_luma`.
        let (rows, x) = unsafe { self.row_mut(p) };
        if self.mb.transform8 {
            for q in 0..4 {
                let at = (q >> 1) * 8 * stride + x + (q & 1) * 8;
                self.add8(p, q, &mut rows[at..], stride, 2, max);
            }
        } else {
            for blk in 0..16 {
                let at = (blk / 4) * 4 * stride + x + (blk % 4) * 4;
                self.add4(p, blk, &mut rows[at..], stride, 2, max);
            }
        }
    }

    /// The residual of 4:2:0 and 4:2:2 chroma; `dpcm` is the direction
    /// lossless intra blocks are summed in.
    fn residual_chroma(&mut self, dpcm: Option<u8>) {
        let cs = self.cstride;
        let (cw, ch) = (self.cw, self.ch);
        let max = self.max[1];
        for p in 1..3 {
            if self.mb.res[p].coded == 0 {
                continue;
            }
            // SAFETY: As in `intra_luma`.
            let (rows, x) = unsafe { self.row_mut(p) };
            if self.mb.bypass {
                self.bypass_mb(p, &mut rows[x..], cs, cw, ch, dpcm, max);
                continue;
            }
            let res = &mut self.mb.res[p];
            for blk in 0..ch / 2 {
                if res.coded & (1 << blk) != 0 {
                    let at = (blk / 2) * 4 * cs + x + (blk % 2) * 4;
                    idct::add4x4(&mut rows[at..], cs, &mut res.b4[blk], max);
                }
            }
        }
    }

    /// The weighting of a block predicted with references `refs`.
    fn weighting(&self, s: &SliceState<T>, refs: [i8; 2], plane: usize) -> Weighting {
        let fields = self.mbaff && self.field;
        let (log_wd, w, o) = if let Some((e, luma_log, chroma_log)) = &s.explicit {
            let log = if plane == 0 { *luma_log } else { *chroma_log };
            // Field macroblocks of a frame weigh both fields of a frame alike.
            let get = |l: usize| if refs[l] >= 0 { e[l][(refs[l] >> fields as u32) as usize][plane] } else { (1 << log, 0) };
            let (w0, w1) = (get(0), get(1));
            (log, [w0.0, w1.0], [w0.1, w1.1])
        } else if let Some(t) = if fields { s.fields[self.mby & 1].implicit.as_ref() } else { s.implicit.as_ref() }
            && refs[0] >= 0
            && refs[1] >= 0
        {
            (5, t[refs[0] as usize * self.lists(s)[1].len() + refs[1] as usize], [0, 0])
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
    pub(super) fn inter_pred(&mut self, s: &SliceState<T>) {
        let mut blocks: [(usize, usize, usize, usize); 16] = [(0, 0, 0, 0); 16];
        let mut n = 0;
        let same = |c: &MbInfo, a: usize, b: usize| {
            c.mv[0][a] == c.mv[0][b]
                && c.mv[1][a] == c.mv[1][b]
                && c.ref_idx[0][b8(a)] == c.ref_idx[0][b8(b)]
                && c.ref_idx[1][b8(a)] == c.ref_idx[1][b8(b)]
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

    fn predict_block(&mut self, s: &SliceState<T>, bx: usize, by: usize, w4: usize, h4: usize) {
        let blk = bx + 4 * by;
        let refs = [self.cur.ref_idx[0][b8(blk)], self.cur.ref_idx[1][b8(blk)]];
        let mvs = [self.cur.mv[0][blk], self.cur.mv[1][blk]];
        // Field macroblocks of a frame predict in field lines.
        let fields = self.mbaff && self.field;
        let (x, y) = (self.mbx * 16 + bx * 4, (self.mby >> fields as u32) * 16 + by * 4);
        let (w, h) = (w4 * 4, h4 * 4);
        let (sx, sy) = (self.sx, self.sy);
        let mut pred = [[T::default(); 256]; 2];
        let mut cpred = [[[T::default(); 256]; 2]; 2];
        let ph = (self.height * 16) >> fields as u32;
        let parity = if fields { Some(self.mby & 1) } else { self.parity };
        let lists = self.lists(s);
        let cat = self.cat;
        for l in 0..2 {
            if refs[l] < 0 {
                continue;
            }
            let r = &lists[l][refs[l] as usize];
            let mv = mvs[l];
            let my = mv[1] as i32;
            // 4:2:0 chroma of a field from the other field sits a quarter
            // line off (Table 8-10).
            let cmy = match (cat, parity, r.field) {
                (1, Some(1), Some(0)) => my + 2,
                (1, Some(0), Some(1)) => my - 2,
                _ => my,
            };
            // The last luma line the 6-tap filter reaches, and chroma's.
            let bottom = (y as i32 + (my >> 2) + h as i32 + 3).clamp(0, ph as i32 - 1) as usize;
            let cbottom = match cat {
                1 => ((y / 2) as i32 + (cmy >> 3) + (h / 2) as i32 + 1).clamp(0, ph as i32 / 2 - 1) as usize * 2 + 1,
                2 => (y as i32 + (my >> 2) + h as i32 + 1).clamp(0, ph as i32 - 1) as usize,
                _ => 0,
            };
            r.pic.wait(r.field, bottom.max(cbottom));
            let plane = |p: usize| r.pic.view(if p == 0 { self.colour } else { p }, r.field);
            inter::luma(&plane(0), x as i32, y as i32, mv, w, h, &mut pred[l], self.max[0]);
            match cat {
                3 => {
                    for (p, cpred) in cpred.iter_mut().enumerate() {
                        inter::luma(&plane(1 + p), x as i32, y as i32, mv, w, h, &mut cpred[l], self.max[1]);
                    }
                }
                1 | 2 => {
                    let mx = mv[0] as i32;
                    let (ix, fx) = ((x / 2) as i32 + (mx >> 3), (mx & 7) as u32);
                    let (iy, fy) = if sy == 1 {
                        ((y / 2) as i32 + (cmy >> 3), (cmy & 7) as u32)
                    } else {
                        (y as i32 + (my >> 2), ((my & 3) << 1) as u32)
                    };
                    for (p, cpred) in cpred.iter_mut().enumerate() {
                        inter::chroma(&plane(1 + p), ix, iy, fx, fy, w / 2, h >> sy, &mut cpred[l]);
                    }
                }
                _ => {}
            }
        }
        fn pick<T>(p: &[[T; 256]; 2], refs: [i8; 2], l: usize) -> Option<&[T; 256]> {
            (refs[l] >= 0).then_some(&p[l])
        }
        let stride = self.stride;
        // SAFETY: As in `intra_luma`.
        let (rows, origin) = unsafe { self.row_mut(0) };
        let wt = self.weighting(s, refs, 0);
        let at = origin + by * 4 * stride + bx * 4;
        inter::combine(pick(&pred, refs, 0), pick(&pred, refs, 1), wt, w, h, &mut rows[at..], stride, self.max[0]);
        if cat != 0 {
            let cs = self.cstride;
            let (cw, ch) = (w >> sx, h >> sy);
            for (p, cpred) in cpred.iter().enumerate() {
                // SAFETY: As in `intra_luma`.
                let (rows, origin) = unsafe { self.row_mut(1 + p) };
                let at = origin + ((by * 4) >> sy) * cs + ((bx * 4) >> sx);
                let wt = self.weighting(s, refs, 1 + p);
                inter::combine(pick(cpred, refs, 0), pick(cpred, refs, 1), wt, cw, ch, &mut rows[at..], cs, self.max[1]);
            }
        }
    }

    // ---- Residual helpers shared by both entropy coders ----

    /// QP'Y, the luma scale index.
    #[inline(always)]
    pub fn qp_luma(&self) -> usize {
        (self.qp + self.qp_off[0]) as usize
    }

    /// QP'C of chroma plane `p` (0 Cb, 1 Cr) for the current QP.
    pub fn qpc(&self, s: &SliceState<T>, p: usize) -> usize {
        let off = self.qp_off[1];
        (qp_chroma((self.qp + s.chroma_offset[p]).clamp(-off, 51)) + off) as usize
    }

    /// The scale index of plane `p` coded as luma.
    pub fn qp_plane(&self, s: &SliceState<T>, p: usize) -> usize {
        if p == 0 { self.qp_luma() } else { self.qpc(s, p - 1) }
    }

    /// Places a 4x4 block's levels, given in scanning order from scan
    /// position `first`, dequantised with list `list`, as block `blk` of
    /// plane `p`.
    #[allow(clippy::too_many_arguments)]
    pub fn place4(&mut self, levels: &[i32], first: usize, list: usize, qp: usize, p: usize, blk: usize) {
        let bypass = self.mb.bypass;
        let scale = &self.scales().s4[list][qp];
        let scan = if self.field { &FIELD4 } else { &ZIGZAG4 };
        let dst = &mut self.mb.res[p].b4[blk];
        for (k, &v) in levels.iter().enumerate() {
            if v != 0 {
                let pos = scan[first + k] as usize;
                dst[pos] = T::Coef::set(if bypass { v } else { v.wrapping_mul(scale[pos]).wrapping_add(8) >> 4 });
            }
        }
        self.mb.res[p].coded |= 1 << blk;
    }

    /// Places an 8x8 block's levels, in scanning order, as block `q` of
    /// plane `p`.
    pub fn place8(&mut self, levels: &[i32; 64], q: usize, list: usize, qp: usize, p: usize) {
        let bypass = self.mb.bypass;
        let scale = &self.scales().s8[list][qp];
        let scan = if self.field { &FIELD8 } else { &ZIGZAG8 };
        let dst = &mut self.mb.res[p].b8[q];
        for (k, &v) in levels.iter().enumerate() {
            if v != 0 {
                let pos = scan[k] as usize;
                dst[pos] = T::Coef::set(if bypass { v } else { v.wrapping_mul(scale[pos]).wrapping_add(32) >> 6 });
            }
        }
        self.mb.res[p].coded8 |= 1 << q;
    }

    /// The Intra_16x16 DC levels of plane `p` in scanning order,
    /// transformed into its blocks.
    pub fn place_luma_dc(&mut self, s: &SliceState<T>, levels: &[i32; 16], p: usize) {
        let mut c = [0i32; 16];
        let scan = if self.field { &FIELD4 } else { &ZIGZAG4 };
        for (k, &v) in levels.iter().enumerate() {
            c[scan[k] as usize] = v;
        }
        let qp = self.qp_plane(s, p);
        let scale = self.scales().s4[self.list4(p)][qp][0];
        let res = &mut self.mb.res[p];
        if self.mb.bypass {
            for (b, &v) in res.b4.iter_mut().zip(&c) {
                b[0] = T::Coef::set(v);
            }
        } else {
            idct::luma_dc(&c, scale, &mut res.b4);
        }
        for blk in 0..16 {
            if res.b4[blk][0] != T::Coef::default() {
                res.coded |= 1 << blk;
            }
        }
    }

    /// The chroma DC levels of plane `p` (0 Cb, 1 Cr), 4 or 8 of them,
    /// transformed into its blocks.
    pub fn place_chroma_dc(&mut self, s: &SliceState<T>, levels: &[i32; 8], p: usize) {
        let qp = self.qpc(s, p);
        let list = self.list4(1 + p);
        let scales = self.scales();
        let (wide, bypass) = (self.ch == 16, self.mb.bypass);
        let res = &mut self.mb.res[1 + p];
        let blocks = &mut res.b4[..];
        if bypass {
            // c as it is: 2x2, or 4x2 from the levels by 8-330.
            let c = if !wide {
                [levels[0], levels[1], levels[2], levels[3], 0, 0, 0, 0]
            } else {
                [levels[0], levels[2], levels[1], levels[5], levels[3], levels[6], levels[4], levels[7]]
            };
            for (b, v) in blocks.iter_mut().zip(c) {
                b[0] = T::Coef::set(v);
            }
        } else if !wide {
            idct::chroma_dc(levels, scales.s4[list][qp][0], blocks);
        } else {
            idct::chroma_dc422(levels, scales.s4[list][qp + 3][0], blocks);
        }
        for blk in 0..4 << wide as usize {
            if res.b4[blk][0] != T::Coef::default() {
                res.coded |= 1 << blk;
            }
        }
    }

    /// The 4x4 dequantisation list for plane `p` (0 luma).
    pub fn list4(&self, p: usize) -> usize {
        let intra = matches!(self.mb.kind, Kind::INxN | Kind::I16);
        // Colour planes coded apart take the lists of their colour.
        let p = if p == 0 { self.colour } else { p };
        p + if intra { 0 } else { 3 }
    }

    /// The 8x8 dequantisation list for plane `p`.
    pub fn list8(&self, p: usize) -> usize {
        let intra = self.mb.kind == Kind::INxN;
        let p = if p == 0 { self.colour } else { p };
        2 * p + !intra as usize
    }

    /// Intra 4x4 and 8x8 prediction modes from the parsed flags (8.3.1.1, 8.3.2.1).
    pub fn intra_modes(&mut self, s: &SliceState<T>) -> Result<()> {
        let t8 = self.mb.transform8;
        let count = if t8 { 4 } else { 16 };
        for i in 0..count {
            let blk = if t8 { [0, 2, 8, 10][i] } else { BLK[i] };
            let (bx, by) = ((blk % 4) as i32, (blk / 4) as i32);
            let mode_of = |d: &Self, left: bool| -> Option<u8> {
                let (mb, b) = if left { d.locate(bx - 1, by)? } else { d.locate(bx, by - 1)? };
                match mb {
                    None => Some(d.cur.intra_modes[b]),
                    Some(a) => {
                        let m = d.mbinfo(a);
                        if s.constrained_intra && !m.intra() {
                            return None;
                        }
                        // An 8x8 block takes the 4x4 block at the right
                        // (left neighbour) or bottom (above) of the
                        // neighbouring 8x8, wherever its edge meets it; the
                        // bottom right for the lower left 8x8 of a frame
                        // macroblock next to a field pair (8-72).
                        let b = match (t8, left) {
                            (true, true) if i == 2 && d.mbaff && !d.field && m.flags & FIELD != 0 => b | 5,
                            (true, true) => b & !4 | 1,
                            (true, false) => b & !1 | 4,
                            _ => b,
                        };
                        Some(if m.flags & INTRA_NXN != 0 { m.intra_modes[b] } else { 2 })
                    }
                }
            };
            let pred = match (mode_of(self, true), mode_of(self, false)) {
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

/// `n` bits at bit `at` of `data`, most significant first.
fn read_bits(data: &[u8], at: usize, n: usize) -> u32 {
    let mut v = 0u32;
    for i in at..at + n {
        v = v << 1 | (data[i / 8] >> (7 - i % 8)) as u32 & 1;
    }
    v
}

/// The syntax elements of inter prediction that the two entropy coders
/// read differently. Positions are the partition's top left 4x4 block.
pub(super) trait Elements<T: Sample> {
    fn ref_idx(&mut self, d: &Decoder<T>, list: usize, bx: usize, by: usize, max: u32) -> Result<i8>;
    fn mvd(&mut self, d: &Decoder<T>, list: usize, bx: usize, by: usize) -> Result<[i32; 2]>;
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

impl<T: Sample> Decoder<'_, T> {
    /// Sets the macroblock up from mb_type `t` (Tables 7-11, 7-13, 7-14).
    pub fn set_type(&mut self, s: &SliceState<T>, t: u32) -> Result<()> {
        let mb = &mut *self.mb;
        mb.ref0 = false;
        let intra = match s.kind {
            h264::P => {
                if t < 5 {
                    mb.kind = Kind::Inter;
                    mb.shape = [P16X16, P16X8, P8X16, P8X8, P8X8][t as usize];
                    mb.preds = [L0; 4];
                    mb.ref0 = t == 4;
                    mb.raw = s.switching.is_some();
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
            _ if s.switching.is_some_and(|w| w.si) => {
                if t == 0 {
                    // SI: predicted like Intra_4x4 (Table 7-12).
                    mb.kind = Kind::INxN;
                    (mb.si, mb.raw) = (true, true);
                    return Ok(());
                }
                t - 1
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
    pub fn set_sub(&mut self, s: &SliceState<T>, q: usize, t: u32) -> Result<()> {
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
    pub fn inter_syntax<E: Elements<T>>(&mut self, s: &SliceState<T>, e: &mut E) -> Result<()> {
        let shape = self.mb.shape;
        let split = shape == P8X8;
        let parts = PARTS[shape as usize];
        let used = |d: &Self, p: usize, l: usize| d.mb.preds[p] & (1 << l) != 0 && !(split && d.mb.subs[p] == SDIRECT);
        for l in 0..2 {
            let max = s.header.num_ref_idx_minus1[l];
            // Field macroblocks of a frame index fields, two a frame.
            let max = if self.mbaff && self.field { 2 * max + 1 } else { max };
            for (p, &(x, y, w, h)) in parts.iter().enumerate() {
                if !used(self, p, l) {
                    continue;
                }
                let r = if max == 0 || (l == 0 && self.mb.ref0) { 0 } else { e.ref_idx(self, l, x, y, max)? };
                self.mb.refs[l][p] = r;
                if r > 0 {
                    for by in (y..y + h).step_by(2) {
                        for bx in (x..x + w).step_by(2) {
                            let b = b8(bx + 4 * by);
                            self.cur.ref_ctx[l] |= 1 << b | ((r > 1) as u8) << (b + 4);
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
                let subs: &[(usize, usize, usize, usize)] =
                    if split { SUB_PARTS[self.mb.subs[p] as usize] } else { &[(0, 0, w, h)] };
                for (k, &(sx, sy, sw, sh)) in subs.iter().enumerate() {
                    let (bx, by) = (x + sx, y + sy);
                    let mvd = e.mvd(self, l, bx, by)?;
                    self.mb.mvd[l][if split { p * 4 + k } else { p }] = mvd;
                    let abs = [mvd[0].unsigned_abs().min(255) as u8, mvd[1].unsigned_abs().min(255) as u8];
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

    /// mb_qp_delta: the new QPY (7-37), and whether the macroblock is
    /// lossless.
    pub fn apply_qp_delta(&mut self, dqp: i32) -> Result<()> {
        let off = self.qp_off[0];
        if dqp < -(26 + off / 2) || dqp > 25 + off / 2 {
            return bad();
        }
        self.qp = (self.qp + dqp + 52 + 2 * off) % (52 + off) - off;
        self.last_dqp = dqp != 0;
        self.mb.bypass = self.lossless && self.qp + off == 0 || self.mb.raw;
        Ok(())
    }

    /// Luma blocks with coefficients, for deblocking.
    pub fn finish_residual(&mut self) {
        let res = &self.mb.res[0];
        let mut nonzero = res.coded;
        if self.mb.transform8 {
            for q in 0..4 {
                if res.coded8 & (1 << q) != 0 {
                    let first = (q & 1) * 2 + (q >> 1) * 8;
                    nonzero |= 0x33 << first;
                }
            }
        }
        self.cur.nonzero = nonzero;
    }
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
pub(super) fn mode_ok<T, const N: usize, const N2: usize>(mode: u8, e: &Edges<T, N, N2>) -> bool {
    match mode {
        0 | 3 | 7 => e.has_top,
        1 | 8 => e.has_left,
        2 => true,
        _ => e.has_top && e.has_left && e.has_corner,
    }
}

/// 8.4.2.3.1: implicit weights of a reference pair.
fn implicit_weights<T>(poc: i32, r0: &RefPic<T>, r1: &RefPic<T>) -> [i32; 2] {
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
