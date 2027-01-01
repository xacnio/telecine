//! Pictures, the mode info grid and the constants they use.

/// Block sizes used here, as the bitstream numbers them: 8x8, then up to
/// 64x64 with the two halves of each square in between.
pub(super) const BLOCK_8X8: u8 = 3;

/// Intra modes, then the inter modes.
pub(super) use crate::vp9::intra::{
    D117_PRED, D135_PRED, D153_PRED, D207_PRED, D45_PRED, D63_PRED, DC_PRED, H_PRED, TM_PRED, V_PRED,
};
pub(super) const NEARESTMV: u8 = 10;
pub(super) const NEARMV: u8 = 11;
pub(super) const ZEROMV: u8 = 12;
pub(super) const NEWMV: u8 = 13;

/// Reference frames.
pub(super) const INTRA_FRAME: i8 = 0;
pub(super) const LAST_FRAME: i8 = 1;
pub(super) const GOLDEN_FRAME: i8 = 2;
pub(super) const ALTREF_FRAME: i8 = 3;

/// The transform type each intra mode uses for 4x4 to 16x16 luma.
pub(super) const MODE_TX_TYPE: [u8; 10] = [0, 1, 2, 0, 3, 1, 2, 2, 1, 3];

/// The shorter side of a block size in 8x8 units, log2.
#[inline]
pub(super) fn bsl(bsize: u8) -> usize {
    ((bsize - BLOCK_8X8) / 3) as usize
}

/// Width and height of a block size in 8x8 units.
#[inline]
pub(super) fn dims8(bsize: u8) -> (usize, usize) {
    let s = 1 << bsl(bsize);
    match (bsize - BLOCK_8X8) % 3 {
        0 => (s, s),
        1 => (s, s * 2),
        _ => (s * 2, s),
    }
}

/// The square block size of `1 << bsl` 8x8 units.
#[inline]
pub(super) fn square(bsl: usize) -> u8 {
    BLOCK_8X8 + 3 * bsl as u8
}

/// A motion vector in 1/8 sample units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Mv {
    pub row: i16,
    pub col: i16,
}

impl Mv {
    pub const ZERO: Mv = Mv { row: 0, col: 0 };

    pub fn new(row: i32, col: i32) -> Self {
        Self { row: row as i16, col: col as i16 }
    }
}

/// Mode info of one 8x8 unit: the block covering it.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Mi {
    pub bsize: u8,
    pub skip: bool,
    pub tx: u8,
    pub y_mode: u8,
    pub uv_mode: u8,
    /// INTRA_FRAME, or the reference.
    pub ref_frame: i8,
    pub mv: Mv,
}

impl Mi {
    pub fn is_inter(&self) -> bool {
        self.ref_frame > INTRA_FRAME
    }
}

/// Read access to a mode info grid.
pub(super) trait Grid {
    fn mi(&self, i: usize) -> Mi;
}

impl Grid for [Mi] {
    #[inline]
    fn mi(&self, i: usize) -> Mi {
        self[i]
    }
}

impl Grid for Cells<Mi> {
    #[inline]
    fn mi(&self, i: usize) -> Mi {
        self.get(i)
    }
}

/// One plane of 8-bit samples with a border around it.
#[derive(Clone)]
pub(crate) struct Plane {
    pub data: Vec<u8>,
    pub stride: usize,
    pub border: usize,
    pub width: usize,
    pub height: usize,
}

impl Plane {
    pub fn new(width: usize, height: usize, border: usize) -> Self {
        let stride = (width + 2 * border + 31) & !31;
        Self { data: vec![0; stride * (height + 2 * border)], stride, border, width, height }
    }

    /// Offset of sample (x, y); negative coordinates reach into the border.
    #[inline]
    pub fn at(&self, x: isize, y: isize) -> usize {
        ((y + self.border as isize) as usize) * self.stride + (x + self.border as isize) as usize
    }

    /// Repeats the samples of the `width` x `height` corner into the rest of
    /// the plane and its border.
    pub fn extend(&mut self, width: usize, height: usize) {
        let (b, stride) = (self.border, self.stride);
        let right = self.width + b - width;
        for y in 0..height {
            let row = (y + b) * stride;
            let (l, r) = (self.data[row + b], self.data[row + b + width - 1]);
            self.data[row..row + b].fill(l);
            self.data[row + b + width..row + b + width + right].fill(r);
        }
        let first = b * stride;
        let last = (b + height - 1) * stride;
        for y in 0..b {
            self.data.copy_within(first..first + stride, y * stride);
        }
        for y in b + height..self.height + 2 * b {
            self.data.copy_within(last..last + stride, y * stride);
        }
    }
}

/// A picture as three planes, 4:2:0.
#[derive(Clone)]
pub(crate) struct Picture {
    pub planes: [Plane; 3],
}

impl Picture {
    pub fn new(width: usize, height: usize, border: usize) -> Self {
        let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
        Self {
            planes: [Plane::new(width, height, border), Plane::new(cw, ch, border / 2), Plane::new(cw, ch, border / 2)],
        }
    }
}

/// Elements the threads of one frame share, each writing only the ones of
/// its own blocks and reading the ones other threads have finished.
pub(crate) struct Cells<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> Clone for Cells<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Cells<T> {}

// SAFETY: Access is split between threads as `Cells::new` requires.
unsafe impl<T: Send> Send for Cells<T> {}
// SAFETY: As above.
unsafe impl<T: Send> Sync for Cells<T> {}

impl<T: Copy> Cells<T> {
    /// # Safety
    /// While the cells are in use, `v` is not touched otherwise, and no
    /// element is written by one thread while another reads or writes it.
    pub unsafe fn new(v: &mut [T]) -> Self {
        Self { ptr: v.as_mut_ptr(), len: v.len() }
    }

    #[inline]
    pub fn get(&self, i: usize) -> T {
        assert!(i < self.len);
        // SAFETY: In bounds; no other thread writes it now (see `new`).
        unsafe { self.ptr.add(i).read() }
    }

    #[inline]
    pub fn set(&self, i: usize, v: T) {
        assert!(i < self.len);
        // SAFETY: In bounds; only this thread touches it now (see `new`).
        unsafe { self.ptr.add(i).write(v) }
    }

    /// `len` elements from `i`, which no other thread writes while borrowed.
    #[inline]
    pub fn slice(&self, i: usize, len: usize) -> &[T] {
        assert!(i + len <= self.len);
        // SAFETY: In bounds; see `new`.
        unsafe { std::slice::from_raw_parts(self.ptr.add(i), len) }
    }

    /// `len` elements from `i`, which only this thread touches while borrowed.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub fn slice_mut(&self, i: usize, len: usize) -> &mut [T] {
        assert!(i + len <= self.len);
        // SAFETY: In bounds; see `new`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(i), len) }
    }
}

/// A plane of a picture the threads share.
#[derive(Clone, Copy)]
pub(crate) struct SharedPlane {
    pub cells: Cells<u8>,
    pub stride: usize,
    pub border: usize,
}

impl SharedPlane {
    /// # Safety
    /// As `Cells::new`, for the plane's samples.
    pub unsafe fn new(p: &mut Plane) -> Self {
        // SAFETY: Passed on to the caller.
        Self { cells: unsafe { Cells::new(&mut p.data) }, stride: p.stride, border: p.border }
    }

    #[inline]
    pub fn at(&self, x: isize, y: isize) -> usize {
        ((y + self.border as isize) as usize) * self.stride + (x + self.border as isize) as usize
    }

    #[inline]
    pub fn row(&self, x: isize, y: isize, len: usize) -> &[u8] {
        self.cells.slice(self.at(x, y), len)
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub fn row_mut(&self, x: isize, y: isize, len: usize) -> &mut [u8] {
        self.cells.slice_mut(self.at(x, y), len)
    }
}
