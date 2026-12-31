//! Decoded pictures shared between the thread decoding them and the ones
//! predicting from them: samples, per-macroblock data and how many
//! macroblock rows are final.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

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

    pub fn len(&self) -> usize {
        self.len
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
    pub qp: u8,
    pub chroma_mode: u8,
    /// For CABAC: a bit for each 8x8 whose coded ref_idx in the list is
    /// above 0.
    pub ref_ctx: [u8; 2],
    /// Intra 4x4 or 8x8 prediction modes, 4x4 blocks in raster order.
    pub intra_modes: [u8; 16],
    /// CAVLC TotalCoeff of each luma 4x4 block in raster order, then of the
    /// chroma AC blocks of Cb and Cr.
    pub totals: [u8; 24],
    /// CABAC coded_block_flag: luma 4x4 blocks in raster order, luma DC,
    /// Cb and Cr DC, then Cb and Cr AC blocks.
    pub cbf: u32,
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

/// CBF bits.
pub(super) const CBF_LUMA_DC: u32 = 1 << 16;
pub(super) const CBF_CHROMA_DC: u32 = 1 << 17;
pub(super) const CBF_CHROMA_AC: u32 = 1 << 19;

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
            totals: [0; 24],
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

/// Reference pictures of one slice of a picture, by the ids of the
/// pictures they are: what direct prediction from this picture maps its
/// reference indices through.
pub(super) type SliceRefs = [Vec<u32>; 2];

pub(super) struct Picture {
    /// Unique among pictures, for telling references apart.
    pub id: u32,
    pub width_mbs: usize,
    pub height_mbs: usize,
    pub luma: Shared<u8>,
    pub cb: Shared<u8>,
    pub cr: Shared<u8>,
    pub mbs: Shared<MbInfo>,
    pub slices: Vec<SliceRefs>,
    rows: AtomicUsize,
    lock: Mutex<()>,
    changed: Condvar,
}

impl Picture {
    pub fn new(id: u32, width_mbs: usize, height_mbs: usize, buffers: Option<Buffers>, slices: Vec<SliceRefs>) -> Self {
        let samples = width_mbs * height_mbs * 256;
        let b = buffers.unwrap_or_else(|| Buffers {
            luma: vec![0; samples],
            cb: vec![128; samples / 4],
            cr: vec![128; samples / 4],
            mbs: vec![MbInfo::default(); width_mbs * height_mbs],
        });
        Self {
            id,
            width_mbs,
            height_mbs,
            luma: Shared::new(b.luma),
            cb: Shared::new(b.cb),
            cr: Shared::new(b.cr),
            mbs: Shared::new(b.mbs),
            slices,
            rows: AtomicUsize::new(0),
            lock: Mutex::new(()),
            changed: Condvar::new(),
        }
    }

    /// Macroblock rows that are final.
    pub fn rows(&self) -> usize {
        self.rows.load(Ordering::Acquire)
    }

    pub fn complete(&self) -> bool {
        self.rows() >= self.height_mbs
    }

    /// Marks `rows` macroblock rows final.
    pub fn publish(&self, rows: usize) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.rows.store(rows, Ordering::Release);
        self.changed.notify_all();
    }

    /// Waits until `rows` macroblock rows (at most all) are final.
    pub fn wait(&self, rows: usize) {
        let rows = rows.min(self.height_mbs);
        if self.rows() >= rows {
            return;
        }
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.rows() < rows {
            guard = self.changed.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The final luma rows as one slice, for prediction.
    pub fn luma_rows(&self) -> &[u8] {
        let lines = (self.rows() * 16).min(self.height_mbs * 16);
        // SAFETY: Rows already published are no longer written.
        unsafe { self.luma.read(0..lines * self.width_mbs * 16) }
    }

    pub fn chroma_rows(&self, plane: usize) -> &[u8] {
        let lines = (self.rows() * 8).min(self.height_mbs * 8);
        let p = if plane == 0 { &self.cb } else { &self.cr };
        // SAFETY: As for `luma_rows`.
        unsafe { p.read(0..lines * self.width_mbs * 8) }
    }

    /// Data of the macroblock at `addr`, once its row is final.
    pub fn mb(&self, addr: usize) -> &MbInfo {
        debug_assert!(addr / self.width_mbs < self.rows());
        // SAFETY: Published rows are no longer written.
        unsafe { &self.mbs.read(addr..addr + 1)[0] }
    }

    /// The buffers back, for the next picture, once nothing else holds it.
    pub fn into_buffers(self) -> Buffers {
        Buffers { luma: self.luma.into_vec(), cb: self.cb.into_vec(), cr: self.cr.into_vec(), mbs: self.mbs.into_vec() }
    }
}

/// A picture's allocations, kept for reuse.
pub(super) struct Buffers {
    pub luma: Vec<u8>,
    pub cb: Vec<u8>,
    pub cr: Vec<u8>,
    pub mbs: Vec<MbInfo>,
}

impl Buffers {
    pub fn fits(&self, width_mbs: usize, height_mbs: usize) -> bool {
        self.mbs.len() == width_mbs * height_mbs
    }
}
