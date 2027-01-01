//! Decoded pictures shared between the thread decoding them and the ones
//! predicting from them: samples, motion and how many rows are final.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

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

/// Motion of a 4x4 block: vectors and reference indices of both lists,
/// -1 for a list it doesn't use; an intra block uses neither.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Motion {
    pub mv: [[i16; 2]; 2],
    pub ref_idx: [i8; 2],
    /// The slice segment, in its picture, whose lists the indices are in.
    pub slice: u16,
}

impl Motion {
    pub const INTRA: Self = Self { mv: [[0; 2]; 2], ref_idx: [-1; 2], slice: 0 };

    pub fn uses(&self, list: usize) -> bool {
        self.ref_idx[list] >= 0
    }

    pub fn intra(&self) -> bool {
        self.ref_idx[0] < 0 && self.ref_idx[1] < 0
    }

    /// Same vectors and indices, as merge candidates compare them.
    pub fn same(&self, o: &Motion) -> bool {
        self.ref_idx == o.ref_idx
            && (!self.uses(0) || self.mv[0] == o.mv[0])
            && (!self.uses(1) || self.mv[1] == o.mv[1])
    }
}

/// Reference pictures of one slice segment of a picture, by list: order
/// count and whether it was a long-term reference. What temporal motion
/// prediction from this picture maps its reference indices through.
pub(super) type SliceRefs = [Vec<(i32, bool)>; 2];

/// Chroma format: log2 of SubWidthC and SubHeightC; none in monochrome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Chroma {
    pub sx: u32,
    pub sy: u32,
    pub planes: bool,
}

impl Chroma {
    pub fn new(chroma_format: u32) -> Self {
        match chroma_format {
            0 => Self { sx: 1, sy: 1, planes: false },
            1 => Self { sx: 1, sy: 1, planes: true },
            2 => Self { sx: 1, sy: 0, planes: true },
            _ => Self { sx: 0, sy: 0, planes: true },
        }
    }

    /// Size of a chroma plane of a picture of `width` x `height`.
    pub fn size(&self, width: usize, height: usize) -> (usize, usize) {
        if self.planes { (width >> self.sx, height >> self.sy) } else { (0, 0) }
    }
}

pub(super) struct Picture {
    /// Unique among pictures, for telling references apart.
    pub id: u32,
    pub poc: i32,
    /// Coded size in luma samples.
    pub width: usize,
    pub height: usize,
    pub chroma: Chroma,
    /// Size of each chroma plane, 0 in monochrome.
    pub cw: usize,
    pub ch: usize,
    pub luma: Shared<u16>,
    pub cb: Shared<u16>,
    pub cr: Shared<u16>,
    /// 4x4 blocks in raster order.
    pub motion: Shared<Motion>,
    pub slices: Vec<SliceRefs>,
    /// With separate colour planes, the Cb and Cr planes, each decoded as
    /// a monochrome picture of its own; this one is the Y plane.
    pub colour: Option<[Arc<Picture>; 2]>,
    /// Luma rows that are final.
    rows: AtomicUsize,
    lock: Mutex<()>,
    changed: Condvar,
}

impl Picture {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: u32,
        poc: i32,
        width: usize,
        height: usize,
        chroma: Chroma,
        buffers: Option<Buffers>,
        slices: Vec<SliceRefs>,
    ) -> Self {
        let b = buffers.unwrap_or_else(|| Buffers::new(width, height, chroma));
        let (cw, ch) = chroma.size(width, height);
        Self {
            id,
            poc,
            width,
            height,
            chroma,
            cw,
            ch,
            luma: Shared::new(b.luma),
            cb: Shared::new(b.cb),
            cr: Shared::new(b.cr),
            motion: Shared::new(b.motion),
            slices,
            colour: None,
            rows: AtomicUsize::new(0),
            lock: Mutex::new(()),
            changed: Condvar::new(),
        }
    }

    /// Luma rows that are final.
    pub fn rows(&self) -> usize {
        self.rows.load(Ordering::Acquire)
    }

    pub fn complete(&self) -> bool {
        self.rows() >= self.height
    }

    /// Whether the picture and its colour planes are all final.
    pub fn done(&self) -> bool {
        self.complete() && self.colour.iter().flatten().all(|c| c.complete())
    }

    /// Waits for the whole picture and its colour planes.
    pub fn wait_all(&self) {
        self.wait(self.height);
        for c in self.colour.iter().flatten() {
            c.wait(c.height);
        }
    }

    /// Plane `k` of a picture with separate colour planes, the picture
    /// itself otherwise.
    pub fn plane(this: &Arc<Self>, k: usize) -> Arc<Self> {
        match (&this.colour, k) {
            (Some(c), 1 | 2) => c[k - 1].clone(),
            _ => this.clone(),
        }
    }

    /// The chroma planes as shown: format, size, and the final rows of Cb
    /// and Cr.
    pub fn shown_chroma(&self) -> (Chroma, usize, usize, [&[u16]; 2]) {
        match &self.colour {
            Some([cb, cr]) => (Chroma::new(3), self.width, self.height, [cb.luma_rows(), cr.luma_rows()]),
            None => (self.chroma, self.cw, self.ch, [self.chroma_rows(0), self.chroma_rows(1)]),
        }
    }

    /// Marks `rows` luma rows final.
    pub fn publish(&self, rows: usize) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.rows.store(rows.min(self.height), Ordering::Release);
        self.changed.notify_all();
    }

    /// Waits until `rows` luma rows (at most all) are final.
    pub fn wait(&self, rows: usize) {
        let rows = rows.min(self.height);
        if self.rows() >= rows {
            return;
        }
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while self.rows() < rows {
            guard = self.changed.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The final luma rows, for prediction.
    pub fn luma_rows(&self) -> &[u16] {
        // SAFETY: Rows already published are no longer written.
        unsafe { self.luma.read(0..self.rows() * self.width) }
    }

    pub fn chroma_rows(&self, plane: usize) -> &[u16] {
        let p = if plane == 0 { &self.cb } else { &self.cr };
        // SAFETY: As for `luma_rows`.
        unsafe { p.read(0..((self.rows() >> self.chroma.sy) * self.cw).min(p.len())) }
    }

    /// Motion of the 4x4 block at luma `x`, `y`, once its rows are final.
    pub fn motion_at(&self, x: usize, y: usize) -> Motion {
        debug_assert!(y < self.rows());
        let at = (y >> 2) * (self.width >> 2) + (x >> 2);
        // SAFETY: Published rows are no longer written.
        unsafe { self.motion.read(at..at + 1)[0] }
    }

    /// The buffers back, for the next picture, once nothing else holds it.
    pub fn into_buffers(self) -> Buffers {
        Buffers {
            luma: self.luma.into_vec(),
            cb: self.cb.into_vec(),
            cr: self.cr.into_vec(),
            motion: self.motion.into_vec(),
        }
    }
}

/// A picture's allocations, kept for reuse.
pub(super) struct Buffers {
    pub luma: Vec<u16>,
    pub cb: Vec<u16>,
    pub cr: Vec<u16>,
    pub motion: Vec<Motion>,
}

impl Buffers {
    fn new(width: usize, height: usize, chroma: Chroma) -> Self {
        let (cw, ch) = chroma.size(width, height);
        Self {
            luma: vec![0; width * height],
            cb: vec![0; cw * ch],
            cr: vec![0; cw * ch],
            motion: vec![Motion::INTRA; (width / 4) * (height / 4)],
        }
    }

    pub fn fits(&self, width: usize, height: usize, chroma: Chroma) -> bool {
        let (cw, ch) = chroma.size(width, height);
        self.luma.len() == width * height && self.motion.len() == (width / 4) * (height / 4) && self.cb.len() == cw * ch
    }
}
