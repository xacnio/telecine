//! Decoded pictures shared between the thread decoding them and the ones
//! predicting from them: samples, per-macroblock data and how many
//! lines are final.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

pub(super) use super::inter::Plane;

/// A buffer one thread writes while others read the parts it is done with.
/// Callers keep reads and writes apart; [`Picture`] tells them where.
pub(super) struct Shared<T> {
    ptr: *mut T,
    len: usize,
    cap: usize,
}

// SAFETY: Access goes through `read` and `write`, whose callers keep the
// ranges of different threads apart.
unsafe impl<T: Send> Send for Shared<T> {}
unsafe impl<T: Send + Sync> Sync for Shared<T> {}

impl<T> Shared<T> {
    pub fn new(v: Vec<T>) -> Self {
        let mut v = std::mem::ManuallyDrop::new(v);
        Self { ptr: v.as_mut_ptr(), len: v.len(), cap: v.capacity() }
    }

    /// # Safety
    ///
    /// No thread writes `range` while the slice lives.
    pub unsafe fn read(&self, range: Range<usize>) -> &[T] {
        assert!(range.start <= range.end && range.end <= self.len);
        // SAFETY: In bounds; the caller keeps writers away.
        unsafe { std::slice::from_raw_parts(self.ptr.add(range.start), range.end - range.start) }
    }

    /// # Safety
    ///
    /// No other slice of `range` lives while this one does.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn write(&self, range: Range<usize>) -> &mut [T] {
        assert!(range.start <= range.end && range.end <= self.len);
        // SAFETY: In bounds; the caller keeps everyone else away.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(range.start), range.end - range.start) }
    }

    pub fn into_vec(self) -> Vec<T> {
        let this = std::mem::ManuallyDrop::new(self);
        // SAFETY: The parts came from a Vec in `new`.
        unsafe { Vec::from_raw_parts(this.ptr, this.len, this.cap) }
    }
}

impl<T> Drop for Shared<T> {
    fn drop(&mut self) {
        // SAFETY: The parts came from a Vec in `new`.
        unsafe { drop(Vec::from_raw_parts(self.ptr, self.len, self.cap)) }
    }
}

/// A sample: `u8` for 8-bit pictures, `u16` for more bits. Decoding is
/// written once over both, the 8-bit side keeping its narrow arithmetic.
pub(super) trait Sample: Copy + Default + PartialEq + Send + Sync + std::fmt::Debug + 'static {
    /// Dequantised coefficients: `i16` is enough for 8 bits.
    type Coef: Coef;
    fn int(self) -> i32;
    /// `v` clipped to 0..=`max`; 8-bit samples clip to 255 whatever `max` says.
    fn clip(v: i32, max: i32) -> Self;
    /// A value known to fit.
    fn of(v: i32) -> Self;
    /// The samples as bytes, when they are bytes.
    fn bytes(s: &[Self]) -> Option<&[u8]>;
    fn wrap(pic: Arc<Picture<Self>>) -> AnyPic;
    fn get(pic: &AnyPic) -> Option<&Arc<Picture<Self>>>;
}

pub(super) trait Coef: Copy + Default + PartialEq + Send + Sync + std::fmt::Debug + 'static {
    fn get(self) -> i32;
    /// `v` as stored: 8-bit streams keep what fits in 16 bits.
    fn set(v: i32) -> Self;
}

impl Coef for i16 {
    #[inline(always)]
    fn get(self) -> i32 {
        self as i32
    }
    #[inline(always)]
    fn set(v: i32) -> Self {
        v as i16
    }
}

impl Coef for i32 {
    #[inline(always)]
    fn get(self) -> i32 {
        self
    }
    #[inline(always)]
    fn set(v: i32) -> Self {
        v
    }
}

impl Sample for u8 {
    type Coef = i16;
    #[inline(always)]
    fn int(self) -> i32 {
        self as i32
    }
    #[inline(always)]
    fn clip(v: i32, _: i32) -> Self {
        v.clamp(0, 255) as u8
    }
    #[inline(always)]
    fn of(v: i32) -> Self {
        v as u8
    }
    #[inline(always)]
    fn bytes(s: &[Self]) -> Option<&[u8]> {
        Some(s)
    }
    fn wrap(pic: Arc<Picture<Self>>) -> AnyPic {
        AnyPic::Narrow(pic)
    }
    fn get(pic: &AnyPic) -> Option<&Arc<Picture<Self>>> {
        match pic {
            AnyPic::Narrow(p) => Some(p),
            AnyPic::Wide(_) => None,
        }
    }
}

impl Sample for u16 {
    type Coef = i32;
    #[inline(always)]
    fn int(self) -> i32 {
        self as i32
    }
    #[inline(always)]
    fn clip(v: i32, max: i32) -> Self {
        v.clamp(0, max) as u16
    }
    #[inline(always)]
    fn of(v: i32) -> Self {
        v as u16
    }
    #[inline(always)]
    fn bytes(_: &[Self]) -> Option<&[u8]> {
        None
    }
    fn wrap(pic: Arc<Picture<Self>>) -> AnyPic {
        AnyPic::Wide(pic)
    }
    fn get(pic: &AnyPic) -> Option<&Arc<Picture<Self>>> {
        match pic {
            AnyPic::Wide(p) => Some(p),
            AnyPic::Narrow(_) => None,
        }
    }
}

/// A picture of either sample size.
#[derive(Clone)]
pub(super) enum AnyPic {
    Narrow(Arc<Picture<u8>>),
    Wide(Arc<Picture<u16>>),
}

impl AnyPic {
    pub fn complete(&self) -> bool {
        match self {
            Self::Narrow(p) => p.complete(),
            Self::Wide(p) => p.complete(),
        }
    }

    pub fn wait_all(&self) {
        match self {
            Self::Narrow(p) => p.wait_all(),
            Self::Wide(p) => p.wait_all(),
        }
    }
}

/// How a picture's samples are laid out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Format {
    /// chroma_format_idc: 0 monochrome, 1 4:2:0, 2 4:2:2, 3 4:4:4.
    pub chroma: u8,
    /// The three colour planes are coded apart, each as monochrome.
    pub separate: bool,
    /// Bit depth of luma and of chroma.
    pub depth: [u8; 2],
}

impl Format {
    /// ChromaArrayType.
    pub fn array_type(&self) -> u8 {
        if self.separate { 0 } else { self.chroma }
    }

    /// Chroma subsampling as shifts across and down. Monochrome pictures
    /// keep grey 4:2:0 planes.
    pub fn shift(&self) -> (u32, u32) {
        match self.chroma {
            0 | 1 => (1, 1),
            2 => (1, 0),
            _ => (0, 0),
        }
    }

    /// Colour planes with macroblock data of their own.
    pub fn planes(&self) -> usize {
        if self.separate { 3 } else { 1 }
    }
}

/// What later decoding needs of a decoded macroblock: its kind and
/// coding, for neighbours and the deblocking filter, and its motion, for
/// direct prediction from a later picture.
#[derive(Clone, Copy)]
pub(super) struct MbInfo {
    /// Index of the slice in its picture; [`NONE`] before it is decoded.
    pub slice: u32,
    pub flags: u16,
    /// Luma coded block pattern in the low 4 bits, chroma's above.
    pub cbp: u8,
    /// QPY, 0 for I_PCM; below 0 only above 8 bits.
    pub qp: i8,
    pub chroma_mode: u8,
    /// For CABAC: a bit for each 8x8 whose coded ref_idx in the list is
    /// above 0, and from bit 4 above 1.
    pub ref_ctx: [u8; 2],
    /// Intra 4x4 or 8x8 prediction modes, 4x4 blocks in raster order.
    pub intra_modes: [u8; 16],
    /// CAVLC TotalCoeff of the 4x4 blocks in raster order: luma, then
    /// Cb and Cr from 16 and 32.
    pub totals: [u8; 48],
    /// CABAC coded_block_flag, bits by [`cbf_dc`] and [`cbf_blk`].
    pub cbf: u64,
    /// Luma 4x4 blocks with coefficients, raster order, for deblocking.
    pub nonzero: u16,
    /// Reference index of each 8x8 in each list, -1 when unused.
    pub ref_idx: [[i8; 4]; 2],
    /// Motion vector of each 4x4 block in raster order, in each list.
    pub mv: [[[i16; 2]; 16]; 2],
}

pub(super) const NONE: u32 = u32::MAX;

/// [`MbInfo::flags`].
pub(super) const INTRA: u16 = 1;
pub(super) const INTRA_NXN: u16 = 2;
pub(super) const INTRA_16X16: u16 = 4;
pub(super) const PCM: u16 = 8;
pub(super) const SKIP: u16 = 16;
/// B_Skip and B_Direct_16x16.
pub(super) const DIRECT: u16 = 32;
pub(super) const TRANSFORM_8X8: u16 = 64;
/// Left out of the stream and filled in: not deblocked.
pub(super) const CONCEALED: u16 = 128;
/// B_8x8 or P_8x8: the sub-macroblock partitions count for mvd context.
pub(super) const SPLIT: u16 = 256;
/// In an SP or SI slice: deblocked as intra macroblocks are.
pub(super) const SWITCHING: u16 = 1024;
/// An SI macroblock.
pub(super) const SI_MB: u16 = 2048;

/// coded_block_flag bit of the DC block of plane `p` (Intra_16x16 DC for
/// luma, and for 4:4:4 chroma, chroma DC otherwise).
#[inline(always)]
pub(super) fn cbf_dc(p: usize) -> u64 {
    1 << (16 + p)
}

/// coded_block_flag bit of 4x4 block `blk` of plane `p`: luma by raster
/// index, chroma AC or 4:4:4 chroma blocks after.
#[inline(always)]
pub(super) fn cbf_blk(p: usize, blk: usize) -> u64 {
    1 << ([0, 19, 35][p] + blk)
}

impl Default for MbInfo {
    fn default() -> Self {
        Self {
            slice: NONE,
            flags: 0,
            cbp: 0,
            qp: 0,
            chroma_mode: 0,
            ref_ctx: [0; 2],
            intra_modes: [2; 16],
            totals: [0; 48],
            cbf: 0,
            nonzero: 0,
            ref_idx: [[-1; 4]; 2],
            mv: [[[0; 2]; 16]; 2],
        }
    }
}

impl MbInfo {
    pub fn intra(&self) -> bool {
        self.flags & INTRA != 0
    }
}

/// Reference pictures of one slice of a picture, by the keys of the
/// pictures they are (see [`Picture::key`]): what direct prediction from
/// this picture maps its reference indices through.
pub(super) type SliceRefs = [Vec<u32>; 2];

/// Field macroblock: [`MbInfo::flags`] of a macroblock of a field picture
/// or of a field pair of an MBAFF frame.
pub(super) const FIELD: u16 = 512;

pub(super) struct Picture<T> {
    /// Unique among pictures, for telling references apart.
    pub id: u32,
    pub width_mbs: usize,
    /// Of the frame.
    pub height_mbs: usize,
    pub format: Format,
    /// Coded as two field pictures: each field's lines, and macroblocks,
    /// are stored apart, the top field's first.
    pub fields: bool,
    pub luma: Shared<T>,
    pub cb: Shared<T>,
    pub cr: Shared<T>,
    /// Macroblocks in raster order, one picture's worth for each colour
    /// plane coded apart.
    pub mbs: Shared<MbInfo>,
    /// Slices of the frame, or of each field.
    pub slices: [OnceLock<Vec<SliceRefs>>; 2],
    /// Luma lines final in each field.
    lines: [AtomicUsize; 2],
    lock: Mutex<()>,
    changed: Condvar,
}

impl<T: Sample> Picture<T> {
    pub fn new(id: u32, width_mbs: usize, height_mbs: usize, format: Format, fields: bool, buffers: Option<Buffers<T>>) -> Self {
        let b = buffers.unwrap_or_else(|| Buffers::new(width_mbs, height_mbs, format));
        Self {
            id,
            width_mbs,
            height_mbs,
            format,
            fields,
            luma: Shared::new(b.luma),
            cb: Shared::new(b.cb),
            cr: Shared::new(b.cr),
            mbs: Shared::new(b.mbs),
            slices: Default::default(),
            lines: Default::default(),
            lock: Mutex::new(()),
            changed: Condvar::new(),
        }
    }

    /// What tells the frame (`field` None) or one of its fields apart from
    /// every other reference picture.
    pub fn key(&self, field: Option<usize>) -> u32 {
        self.id << 2 | field.map_or(0, |f| 1 + f as u32)
    }

    /// Luma samples a row, and chroma's.
    pub fn strides(&self) -> (usize, usize) {
        (self.width_mbs * 16, (self.width_mbs * 16) >> self.format.shift().0)
    }

    /// Chroma lines of a macroblock.
    pub fn chroma_mb_height(&self) -> usize {
        16 >> self.format.shift().1
    }

    /// Luma lines of a field.
    fn field_lines(&self) -> usize {
        self.height_mbs * 8
    }

    /// Luma lines final in field `f`.
    fn lines(&self, f: usize) -> usize {
        self.lines[f].load(Ordering::Acquire)
    }

    pub fn complete(&self) -> bool {
        self.lines(0).min(self.lines(1)) >= self.field_lines()
    }

    /// Marks the first `rows` macroblock rows of the frame (`field` None)
    /// or of field `field` final.
    pub fn publish(&self, field: Option<usize>, rows: usize) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        match field {
            None => {
                for l in &self.lines {
                    l.store(rows * 8, Ordering::Release);
                }
            }
            Some(f) => self.lines[f].store(rows * 16, Ordering::Release),
        }
        self.changed.notify_all();
    }

    /// Waits until luma line `line` of the frame (`field` None) or of field
    /// `field`, and the lines above it, are final.
    pub fn wait(&self, field: Option<usize>, line: usize) {
        let (need, fields) = match field {
            None => (line / 2 + 1, 0..2),
            Some(f) => (line + 1, f..f + 1),
        };
        let need = need.min(self.field_lines());
        let ready = || fields.clone().all(|f| self.lines(f) >= need);
        if ready() {
            return;
        }
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while !ready() {
            guard = self.changed.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub fn wait_all(&self) {
        self.wait(None, self.height_mbs * 16 - 1);
    }

    /// Plane `p`: 0 luma, 1 Cb, 2 Cr.
    pub fn plane(&self, p: usize) -> &Shared<T> {
        match p {
            0 => &self.luma,
            1 => &self.cb,
            _ => &self.cr,
        }
    }

    /// Lines of a macroblock and the line stride of plane `p`.
    fn plane_geometry(&self, p: usize) -> (usize, usize) {
        if p == 0 { (16, self.strides().0) } else { (self.chroma_mb_height(), self.strides().1) }
    }

    /// The final lines of plane `p` of field `f` when fields are stored
    /// apart, else of the frame, from its first line.
    fn final_lines(&self, p: usize, f: usize) -> &[T] {
        let (mh, stride) = self.plane_geometry(p);
        let shift = mh.trailing_zeros();
        let (start, lines) = if self.fields {
            (f * self.height_mbs * mh / 2 * stride, (self.lines(f) << shift) >> 4)
        } else {
            (0, ((2 * self.lines(0).min(self.lines(1))) << shift) >> 4)
        };
        // SAFETY: Lines already published are no longer written.
        unsafe { self.plane(p).read(start..start + lines * stride) }
    }

    /// Plane `p` of the frame (`field` None) or of field `field`, for
    /// prediction: its final lines.
    pub fn view(&self, p: usize, field: Option<usize>) -> Plane<'_, T> {
        let (mh, stride) = self.plane_geometry(p);
        let (width, height) = (stride, self.height_mbs * mh);
        match (self.fields, field) {
            (false, None) => Plane { data: self.final_lines(p, 0), bottom: None, stride, width, height },
            (false, Some(f)) => {
                let data = self.final_lines(p, 0);
                Plane { data: data.get(f * stride..).unwrap_or_default(), bottom: None, stride: 2 * stride, width, height: height / 2 }
            }
            (true, Some(f)) => Plane { data: self.final_lines(p, f), bottom: None, stride, width, height: height / 2 },
            (true, None) => Plane { data: self.final_lines(p, 0), bottom: Some(self.final_lines(p, 1)), stride, width, height },
        }
    }

    /// Data of the macroblock at `addr` of colour plane `colour` (of field
    /// `f`'s macroblocks when fields are stored apart), once its row is
    /// final.
    pub fn mb(&self, colour: usize, f: usize, addr: usize) -> &MbInfo {
        let size = self.width_mbs * self.height_mbs;
        let at = colour * size + if self.fields { f * size / 2 } else { 0 } + addr;
        // SAFETY: Published rows are no longer written.
        unsafe { &self.mbs.read(at..at + 1)[0] }
    }

    /// References of slice `slice` of the frame, or of field `f` when
    /// fields are stored apart.
    pub fn slice_refs(&self, f: usize, slice: u32) -> Option<&SliceRefs> {
        self.slices[if self.fields { f } else { 0 }].get()?.get(slice as usize)
    }

    /// The buffers back, for the next picture, once nothing else holds it.
    pub fn into_buffers(self) -> Buffers<T> {
        Buffers {
            luma: self.luma.into_vec(),
            cb: self.cb.into_vec(),
            cr: self.cr.into_vec(),
            mbs: self.mbs.into_vec(),
            format: self.format,
        }
    }
}

/// A picture's allocations, kept for reuse.
pub(super) struct Buffers<T> {
    pub luma: Vec<T>,
    pub cb: Vec<T>,
    pub cr: Vec<T>,
    pub mbs: Vec<MbInfo>,
    pub format: Format,
}

impl<T: Sample> Buffers<T> {
    fn new(width_mbs: usize, height_mbs: usize, format: Format) -> Self {
        let samples = width_mbs * height_mbs * 256;
        let (sx, sy) = format.shift();
        let grey = T::of(1 << (format.depth[1] - 1));
        Self {
            luma: vec![T::default(); samples],
            cb: vec![grey; samples >> (sx + sy)],
            cr: vec![grey; samples >> (sx + sy)],
            mbs: vec![MbInfo::default(); width_mbs * height_mbs * format.planes()],
            format,
        }
    }

    pub fn fits(&self, width_mbs: usize, height_mbs: usize, format: Format) -> bool {
        self.luma.len() == width_mbs * height_mbs * 256 && self.format == format
    }
}
