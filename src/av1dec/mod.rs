//! AV1 decoding on the CPU, written from the AV1 bitstream and decoding
//! process specification: profiles 0 to 2, 8 to 12 bits, every chroma
//! format (given out as 4:2:0), all coding tools but large scale tiles,
//! with the film grain the stream asks for. Tiles decode on threads of
//! their own, and the filters after them run by rows on threads.
//!
//! Pictures come out as NV12, or P010 above 8 bits.

#![allow(clippy::needless_range_loop)] // index loops mirror the spec

pub(crate) mod cdf;
mod cdf_tables;
pub(crate) mod cdef;
pub(crate) mod coef;
pub(crate) mod common;
mod frame;
mod grain;
mod inter;
pub(crate) mod intra;
pub(crate) mod itx;
pub(crate) mod lf;
mod lr;
mod mask;
mod mfmv;
pub(crate) mod msac;
mod mvpred;
mod output;
mod recon;
mod superres;
pub(crate) mod tables;
#[cfg(test)]
mod tests;
pub(crate) mod tile;
mod warp;

use std::collections::VecDeque;
use std::sync::Arc;

use crate::av1::{self, FrameHeader, Parser, Sequence, TileData};
use crate::error::{Error, Result};
use crate::video_decode::{Backend, DecodedFrame};
use cdf::Cdfs;
use common::*;
pub(crate) use lr::LrUnit;

/// A frame that doesn't decode: cut short, or not a stream this could be.
#[derive(Debug)]
pub(crate) struct Fail;

/// A slice that threads write at indices only one of them touches.
pub(crate) struct Shared<T> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: Threads read and write distinct elements, or wait for each other.
unsafe impl<T: Send> Send for Shared<T> {}
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T: Copy> Shared<T> {
    pub(crate) fn new(v: &mut [T]) -> Self {
        Self { ptr: v.as_mut_ptr(), len: v.len() }
    }

    #[inline]
    pub fn get(&self, i: usize) -> T {
        assert!(i < self.len);
        // SAFETY: In bounds; no thread writes it meanwhile.
        unsafe { self.ptr.add(i).read() }
    }

    #[inline]
    pub fn set(&self, i: usize, v: T) {
        assert!(i < self.len);
        // SAFETY: In bounds; only this thread touches it meanwhile.
        unsafe { self.ptr.add(i).write(v) }
    }
}

/// A decoded picture: `width` x `height` visible samples of luma.
pub(crate) struct Picture<P> {
    pub planes: [Plane<P>; 3],
    pub width: usize,
    pub height: usize,
    /// Chroma subsampling, 0 or 1 each.
    pub ss: (usize, usize),
    pub mono: bool,
    pub bit_depth: u8,
}

impl<P: Pixel> Picture<P> {
    /// Planes for `width` x `height`, allocated to whole `align` squares.
    fn new(width: usize, height: usize, ss: (usize, usize), mono: bool, bit_depth: u8, align: usize) -> Self {
        let (aw, ah) = (width.next_multiple_of(align), height.next_multiple_of(align));
        let planes = std::array::from_fn(|i| {
            if i == 0 {
                Plane::new(aw, ah)
            } else if mono {
                Plane::new(0, 0)
            } else {
                Plane::new(aw >> ss.0, ah >> ss.1)
            }
        });
        Self { planes, width, height, ss, mono, bit_depth }
    }

    /// Visible size of a plane.
    fn size(&self, plane: usize) -> (usize, usize) {
        if plane == 0 {
            (self.width, self.height)
        } else if self.mono {
            (0, 0)
        } else {
            ((self.width + self.ss.0) >> self.ss.0, (self.height + self.ss.1) >> self.ss.1)
        }
    }

    fn views(&mut self) -> [PlaneMut<P>; 3] {
        let [a, b, c] = &mut self.planes;
        [a.view(), b.view(), c.view()]
    }
}

/// A picture of either sample size.
#[derive(Clone)]
pub(crate) enum Pic {
    B8(Arc<Picture<u8>>),
    B16(Arc<Picture<u16>>),
}

/// Sample types the decoder runs on.
trait Depth: Pixel {
    fn wrap(pic: Arc<Picture<Self>>) -> Pic;
    fn unwrap(pic: &Pic) -> Option<&Arc<Picture<Self>>>;
}

impl Depth for u8 {
    fn wrap(pic: Arc<Picture<Self>>) -> Pic {
        Pic::B8(pic)
    }
    fn unwrap(pic: &Pic) -> Option<&Arc<Picture<Self>>> {
        match pic {
            Pic::B8(p) => Some(p),
            Pic::B16(_) => None,
        }
    }
}

impl Depth for u16 {
    fn wrap(pic: Arc<Picture<Self>>) -> Pic {
        Pic::B16(pic)
    }
    fn unwrap(pic: &Pic) -> Option<&Arc<Picture<Self>>> {
        match pic {
            Pic::B16(p) => Some(p),
            Pic::B8(_) => None,
        }
    }
}

/// What a reference slot keeps besides the header values the parser keeps.
#[derive(Clone)]
struct Slot {
    pic: Pic,
    cdfs: Arc<Cdfs>,
    motion: Arc<mfmv::SavedMotion>,
    /// `SavedSegmentIds`, `MiRows` x `MiCols`.
    segment_ids: Arc<Vec<u8>>,
    mi_rows: usize,
    mi_cols: usize,
}

/// A frame whose tiles are still coming.
struct Pending {
    header: FrameHeader,
    data: Vec<u8>,
    tiles: Vec<TileData>,
}

/// Pictures bigger than this are taken for damage.
const MAX_SAMPLES: usize = 16384 * 16384;

/// Everything the tiles of a frame share.
pub(crate) struct FrameCtx<'a, P: Pixel> {
    pub seq: &'a Sequence,
    pub h: &'a FrameHeader,
    pub mi_rows: usize,
    pub mi_cols: usize,
    pub sb128: bool,
    pub ss_x: usize,
    pub ss_y: usize,
    pub planes: usize,
    pub bit_depth: u32,
    /// `FrameIsIntra`.
    pub intra: bool,
    pub lossless: [bool; 8],
    /// `SegQMLevel[plane][segment]`.
    pub qm_level: [[u8; 8]; 3],
    pub seg_enabled: bool,
    /// `FeatureEnabled` of each segment as bits, and `FeatureData`.
    pub seg_features: [u8; 8],
    pub seg_data: [[i16; 8]; 8],
    pub seg_pre_skip: bool,
    pub last_active_seg: u8,
    /// `PrevSegmentIds`.
    pub prev_seg: &'a [u8],
    /// `OrderHints` of the references, by reference frame.
    pub order_hints: [u32; 8],
    /// Whether each reference frame has another size than this frame.
    pub scaled: [bool; 8],
    /// What inter prediction reads of the frame and its references.
    pub inter: inter::InterFrame<'a, P>,
    /// What motion vector prediction reads of the frame header.
    pub mv: mvpred::MvFrame,
    pub motion_field: Option<&'a mfmv::MotionField>,
    pub grid: Grid,
    /// `InterTxSizes`, `MiRows` x `MiCols`.
    pub inter_tx: Shared<u8>,
    /// `LoopfilterTxSizes` of each plane in its own 4x4 units.
    pub lf_tx: [Shared<u8>; 3],
    pub lf_rows: [usize; 3],
    pub lf_cols: [usize; 3],
    /// `cdef_idx` of each 64x64 block.
    pub cdef_idx: Shared<i8>,
    pub cdef_cols: usize,
    /// Restoration units of each plane.
    pub lr: [Shared<LrUnit>; 3],
    pub lr_rows: [usize; 3],
    pub lr_cols: [usize; 3],
    pub cur: [PlaneMut<P>; 3],
}

impl<P: Pixel> FrameCtx<'_, P> {
    /// `get_relative_dist`.
    pub fn relative(&self, a: u32, b: u32) -> i32 {
        relative(self.seq, a, b)
    }
}

fn relative(seq: &Sequence, a: u32, b: u32) -> i32 {
    let bits = seq.order_hint_bits;
    if bits == 0 {
        return 0;
    }
    let diff = a as i32 - b as i32;
    let m = 1 << (bits - 1);
    (diff & (m - 1)) - (diff & m)
}

/// An AV1 decoder: temporal units in, pictures out in the order they are
/// shown.
pub(crate) struct Av1Decoder {
    parser: Parser,
    slots: [Option<Slot>; 8],
    pending: Option<Pending>,
    ready: VecDeque<DecodedFrame>,
    /// A keyframe came since the start or the last reset.
    keyed: bool,
    /// Whether film grain is added to the pictures given out.
    grain: bool,
    /// Tiles and filters run on this many threads at most.
    threads: usize,
    /// What this temporal unit shows: the last picture, from the highest layer.
    showing: Option<(Pic, av1::FilmGrain)>,
    /// Every picture shown, film grain added, for tests to check.
    #[cfg(test)]
    pub(crate) shown: Vec<Pic>,
}

impl Av1Decoder {
    pub fn new() -> Self {
        Self {
            parser: Parser::default(),
            slots: Default::default(),
            pending: None,
            ready: VecDeque::new(),
            keyed: false,
            grain: true,
            threads: usize::MAX,
            showing: None,
            #[cfg(test)]
            shown: Vec::new(),
        }
    }

    /// Takes the sequence header from an `av1C` record.
    pub fn configure(&mut self, record: &[u8]) -> Result<()> {
        for obu in av1::obus(record.get(4..).unwrap_or_default()) {
            if obu.kind == av1::OBU_SEQUENCE_HEADER
                && let Some(s) = Sequence::parse(obu.payload)
            {
                self.parser.sequence = Some(s);
            }
        }
        Ok(())
    }

    /// Decodes a temporal unit. Frames before the first keyframe are dropped.
    pub fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        self.showing = None;
        let result = self.obus(data);
        if let Some((pic, grain)) = self.showing.take() {
            let (frame, _shown) = match &pic {
                Pic::B8(p) => self.output(p, &grain, time),
                Pic::B16(p) => self.output(p, &grain, time),
            };
            self.ready.push_back(frame);
            #[cfg(test)]
            self.shown.push(_shown);
        }
        if result.is_err() {
            self.reset();
            return Err(Error::Unsupported("AV1 frame doesn't decode".into()));
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        self.parser.reset();
        self.slots = Default::default();
        self.pending = None;
        self.keyed = false;
    }

    pub fn receive(&mut self) -> Option<DecodedFrame> {
        self.ready.pop_front()
    }

    fn obus(&mut self, data: &[u8]) -> Result<(), Fail> {
        for obu in av1::obus(data) {
            // Only operating point 0's layers.
            if obu.extended && !matches!(obu.kind, av1::OBU_SEQUENCE_HEADER | av1::OBU_TEMPORAL_DELIMITER) {
                let idc = self.parser.sequence.map_or(0, |s| s.points[0].0);
                if idc != 0 && (idc >> obu.temporal_id & 1 == 0 || idc >> (obu.spatial_id + 8) & 1 == 0) {
                    continue;
                }
            }
            match obu.kind {
                av1::OBU_SEQUENCE_HEADER => {
                    if let Some(s) = Sequence::parse(obu.payload) {
                        self.parser.sequence = Some(s);
                    }
                }
                av1::OBU_TEMPORAL_DELIMITER => self.pending = None,
                av1::OBU_FRAME_HEADER | av1::OBU_REDUNDANT_FRAME_HEADER | av1::OBU_FRAME => {
                    if self.pending.is_some() {
                        // A copy of the header in force.
                        if obu.kind != av1::OBU_FRAME {
                            continue;
                        }
                        self.pending = None;
                    }
                    if self.parser.sequence.is_none() {
                        continue;
                    }
                    let Some(h) = self.parser.frame_header(obu.payload, obu.temporal_id, obu.spatial_id) else {
                        if self.keyed {
                            return Err(Fail);
                        }
                        continue;
                    };
                    if let Some(index) = h.show_existing {
                        self.show_existing(&h, index as usize)?;
                        continue;
                    }
                    if !self.keyed {
                        if h.frame_type != av1::KEY_FRAME {
                            continue;
                        }
                        self.keyed = true;
                    }
                    self.pending = Some(Pending { header: h, data: Vec::new(), tiles: Vec::new() });
                    if obu.kind == av1::OBU_FRAME {
                        let bytes = self.pending.as_ref().map_or(0, |p| p.header.bytes);
                        self.tile_group(obu.payload.get(bytes..).ok_or(Fail)?)?;
                    }
                }
                av1::OBU_TILE_GROUP => self.tile_group(obu.payload)?,
                _ => {}
            }
        }
        Ok(())
    }

    fn show_existing(&mut self, h: &FrameHeader, index: usize) -> Result<(), Fail> {
        if !self.keyed {
            return Ok(());
        }
        let slot = self.slots[index].clone().ok_or(Fail)?;
        let saved = self.parser.refs[index].ok_or(Fail)?;
        self.showing = Some((slot.pic.clone(), h.grain));
        if saved.frame_type == av1::KEY_FRAME {
            // The reference loading process, then every slot refreshed.
            for s in &mut self.slots {
                *s = Some(slot.clone());
            }
            self.parser.refresh(h, index);
        }
        Ok(())
    }

    fn tile_group(&mut self, payload: &[u8]) -> Result<(), Fail> {
        let Some(pending) = &mut self.pending else { return Ok(()) };
        let first = pending.tiles.len();
        let last = av1::tile_group(&pending.header, payload, &mut pending.tiles).ok_or(Fail)?;
        for tile in &mut pending.tiles[first..] {
            let at = pending.data.len();
            pending.data.extend_from_slice(&payload[tile.offset..tile.offset + tile.size]);
            tile.offset = at;
        }
        if !last {
            return Ok(());
        }
        let Some(pending) = self.pending.take() else { return Ok(()) };
        let seq = self.parser.sequence.ok_or(Fail)?;
        if seq.bit_depth == 8 { self.frame::<u8>(&seq, pending) } else { self.frame::<u16>(&seq, pending) }
    }
}

impl Default for Av1Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for Av1Decoder {
    fn configure(&mut self, record: &[u8]) -> Result<()> {
        Av1Decoder::configure(self, record)
    }

    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        Av1Decoder::decode(self, data, time)
    }

    fn flush(&mut self) -> Result<()> {
        Ok(())
    }

    fn reset(&mut self) {
        Av1Decoder::reset(self)
    }

    fn receive(&mut self) -> Option<DecodedFrame> {
        Av1Decoder::receive(self)
    }
}
