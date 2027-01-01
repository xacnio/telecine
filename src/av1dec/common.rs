//! What the parts of the decoder share: constants as the specification
//! numbers them, block and transform sizes, motion vectors, the planes of
//! a picture and what is kept of each 4x4 block.

#![allow(dead_code)]

pub(crate) use crate::vp9::Pixel;

// Block sizes.
pub(crate) const BLOCK_4X4: u8 = 0;
pub(crate) const BLOCK_4X8: u8 = 1;
pub(crate) const BLOCK_8X4: u8 = 2;
pub(crate) const BLOCK_8X8: u8 = 3;
pub(crate) const BLOCK_8X16: u8 = 4;
pub(crate) const BLOCK_16X8: u8 = 5;
pub(crate) const BLOCK_16X16: u8 = 6;
pub(crate) const BLOCK_16X32: u8 = 7;
pub(crate) const BLOCK_32X16: u8 = 8;
pub(crate) const BLOCK_32X32: u8 = 9;
pub(crate) const BLOCK_32X64: u8 = 10;
pub(crate) const BLOCK_64X32: u8 = 11;
pub(crate) const BLOCK_64X64: u8 = 12;
pub(crate) const BLOCK_64X128: u8 = 13;
pub(crate) const BLOCK_128X64: u8 = 14;
pub(crate) const BLOCK_128X128: u8 = 15;
pub(crate) const BLOCK_4X16: u8 = 16;
pub(crate) const BLOCK_16X4: u8 = 17;
pub(crate) const BLOCK_8X32: u8 = 18;
pub(crate) const BLOCK_32X8: u8 = 19;
pub(crate) const BLOCK_16X64: u8 = 20;
pub(crate) const BLOCK_64X16: u8 = 21;
pub(crate) const BLOCK_SIZES: usize = 22;
pub(crate) const BLOCK_INVALID: u8 = 22;

/// `Num_4x4_Blocks_Wide` and `_High`.
pub(crate) const NUM_4X4_W: [u8; BLOCK_SIZES] = [1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 1, 4, 2, 8, 4, 16];
pub(crate) const NUM_4X4_H: [u8; BLOCK_SIZES] = [1, 2, 1, 2, 4, 2, 4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 4, 1, 8, 2, 16, 4];
/// `Mi_Width_Log2` and `Mi_Height_Log2`: of the size in 4x4 units.
pub(crate) const MI_W_LOG2: [u8; BLOCK_SIZES] = [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 0, 2, 1, 3, 2, 4];
pub(crate) const MI_H_LOG2: [u8; BLOCK_SIZES] = [0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 5, 4, 5, 2, 0, 3, 1, 4, 2];

/// Width of a block size in samples.
#[inline]
pub(crate) fn block_w(size: u8) -> usize {
    4 << MI_W_LOG2[size as usize]
}

/// Height of a block size in samples.
#[inline]
pub(crate) fn block_h(size: u8) -> usize {
    4 << MI_H_LOG2[size as usize]
}

// Transform sizes.
pub(crate) const TX_4X4: u8 = 0;
pub(crate) const TX_8X8: u8 = 1;
pub(crate) const TX_16X16: u8 = 2;
pub(crate) const TX_32X32: u8 = 3;
pub(crate) const TX_64X64: u8 = 4;
pub(crate) const TX_4X8: u8 = 5;
pub(crate) const TX_8X4: u8 = 6;
pub(crate) const TX_8X16: u8 = 7;
pub(crate) const TX_16X8: u8 = 8;
pub(crate) const TX_16X32: u8 = 9;
pub(crate) const TX_32X16: u8 = 10;
pub(crate) const TX_32X64: u8 = 11;
pub(crate) const TX_64X32: u8 = 12;
pub(crate) const TX_4X16: u8 = 13;
pub(crate) const TX_16X4: u8 = 14;
pub(crate) const TX_8X32: u8 = 15;
pub(crate) const TX_32X8: u8 = 16;
pub(crate) const TX_16X64: u8 = 17;
pub(crate) const TX_64X16: u8 = 18;
pub(crate) const TX_SIZES_ALL: usize = 19;

/// `Tx_Width_Log2` and `Tx_Height_Log2`.
pub(crate) const TX_W_LOG2: [u8; TX_SIZES_ALL] = [2, 3, 4, 5, 6, 2, 3, 3, 4, 4, 5, 5, 6, 2, 4, 3, 5, 4, 6];
pub(crate) const TX_H_LOG2: [u8; TX_SIZES_ALL] = [2, 3, 4, 5, 6, 3, 2, 4, 3, 5, 4, 6, 5, 4, 2, 5, 3, 6, 4];

#[inline]
pub(crate) fn tx_w(tx: u8) -> usize {
    1 << TX_W_LOG2[tx as usize]
}

#[inline]
pub(crate) fn tx_h(tx: u8) -> usize {
    1 << TX_H_LOG2[tx as usize]
}

// Transform types.
pub(crate) const DCT_DCT: u8 = 0;
pub(crate) const ADST_DCT: u8 = 1;
pub(crate) const DCT_ADST: u8 = 2;
pub(crate) const ADST_ADST: u8 = 3;
pub(crate) const FLIPADST_DCT: u8 = 4;
pub(crate) const DCT_FLIPADST: u8 = 5;
pub(crate) const FLIPADST_FLIPADST: u8 = 6;
pub(crate) const ADST_FLIPADST: u8 = 7;
pub(crate) const FLIPADST_ADST: u8 = 8;
pub(crate) const IDTX: u8 = 9;
pub(crate) const V_DCT: u8 = 10;
pub(crate) const H_DCT: u8 = 11;
pub(crate) const V_ADST: u8 = 12;
pub(crate) const H_ADST: u8 = 13;
pub(crate) const V_FLIPADST: u8 = 14;
pub(crate) const H_FLIPADST: u8 = 15;

// Intra modes, then inter modes.
pub(crate) const DC_PRED: u8 = 0;
pub(crate) const V_PRED: u8 = 1;
pub(crate) const H_PRED: u8 = 2;
pub(crate) const D45_PRED: u8 = 3;
pub(crate) const D135_PRED: u8 = 4;
pub(crate) const D113_PRED: u8 = 5;
pub(crate) const D157_PRED: u8 = 6;
pub(crate) const D203_PRED: u8 = 7;
pub(crate) const D67_PRED: u8 = 8;
pub(crate) const SMOOTH_PRED: u8 = 9;
pub(crate) const SMOOTH_V_PRED: u8 = 10;
pub(crate) const SMOOTH_H_PRED: u8 = 11;
pub(crate) const PAETH_PRED: u8 = 12;
pub(crate) const UV_CFL_PRED: u8 = 13;
pub(crate) const NEARESTMV: u8 = 13;
pub(crate) const NEARMV: u8 = 14;
pub(crate) const GLOBALMV: u8 = 15;
pub(crate) const NEWMV: u8 = 16;
pub(crate) const NEAREST_NEARESTMV: u8 = 17;
pub(crate) const NEAR_NEARMV: u8 = 18;
pub(crate) const NEAREST_NEWMV: u8 = 19;
pub(crate) const NEW_NEARESTMV: u8 = 20;
pub(crate) const NEAR_NEWMV: u8 = 21;
pub(crate) const NEW_NEARMV: u8 = 22;
pub(crate) const GLOBAL_GLOBALMV: u8 = 23;
pub(crate) const NEW_NEWMV: u8 = 24;

// Reference frames.
pub(crate) const NONE: i8 = -1;
pub(crate) const INTRA_FRAME: i8 = 0;
pub(crate) const LAST_FRAME: i8 = 1;
pub(crate) const LAST2_FRAME: i8 = 2;
pub(crate) const LAST3_FRAME: i8 = 3;
pub(crate) const GOLDEN_FRAME: i8 = 4;
pub(crate) const BWDREF_FRAME: i8 = 5;
pub(crate) const ALTREF2_FRAME: i8 = 6;
pub(crate) const ALTREF_FRAME: i8 = 7;

// Motion modes.
pub(crate) const SIMPLE: u8 = 0;
pub(crate) const OBMC: u8 = 1;
pub(crate) const LOCALWARP: u8 = 2;

// Compound types.
pub(crate) const COMPOUND_WEDGE: u8 = 0;
pub(crate) const COMPOUND_DIFFWTD: u8 = 1;
pub(crate) const COMPOUND_AVERAGE: u8 = 2;
pub(crate) const COMPOUND_INTRA: u8 = 3;
pub(crate) const COMPOUND_DISTANCE: u8 = 4;

// Inter-intra modes.
pub(crate) const II_DC_PRED: u8 = 0;
pub(crate) const II_V_PRED: u8 = 1;
pub(crate) const II_H_PRED: u8 = 2;
pub(crate) const II_SMOOTH_PRED: u8 = 3;

// Interpolation filters.
pub(crate) const EIGHTTAP: u8 = 0;
pub(crate) const EIGHTTAP_SMOOTH: u8 = 1;
pub(crate) const EIGHTTAP_SHARP: u8 = 2;
pub(crate) const BILINEAR: u8 = 3;
pub(crate) const SWITCHABLE: u8 = 4;

// Global motion types.
pub(crate) const IDENTITY: u8 = 0;
pub(crate) const TRANSLATION: u8 = 1;
pub(crate) const ROTZOOM: u8 = 2;
pub(crate) const AFFINE: u8 = 3;

// Loop restoration types, as `FrameRestorationType` and `LrType` number them.
pub(crate) const RESTORE_NONE: u8 = 0;
pub(crate) const RESTORE_WIENER: u8 = 1;
pub(crate) const RESTORE_SGRPROJ: u8 = 2;
pub(crate) const RESTORE_SWITCHABLE: u8 = 3;

pub(crate) const WARPEDMODEL_PREC_BITS: u32 = 16;

/// A motion vector in eighths of a luma sample: row, then column.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Mv {
    pub row: i16,
    pub col: i16,
}

impl Mv {
    pub const ZERO: Mv = Mv { row: 0, col: 0 };

    #[inline]
    pub fn new(row: i32, col: i32) -> Self {
        Self { row: row as i16, col: col as i16 }
    }
}

/// What is kept of the block covering each 4x4 luma unit of a frame, for
/// the blocks after it and the filters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BlockInfo {
    /// `MiSize`.
    pub size: u8,
    pub skip: bool,
    pub skip_mode: bool,
    pub is_inter: bool,
    /// `YMode`: an intra mode, or an inter mode for inter blocks.
    pub y_mode: u8,
    /// `UVMode`, of intra blocks with chroma.
    pub uv_mode: u8,
    /// `RefFrame[0]` and `[1]`: [`INTRA_FRAME`] and [`NONE`] for intra blocks.
    pub ref_frame: [i8; 2],
    pub mv: [Mv; 2],
    pub segment_id: u8,
    /// `TxSize`: the largest of an inter block's transforms, or the one of
    /// an intra block.
    pub tx_size: u8,
    pub interp_filter: [u8; 2],
    pub comp_group_idx: u8,
    pub compound_idx: u8,
    pub palette_size: [u8; 2],
    /// `DeltaLF`: loop filter deltas of the block, when the frame codes them.
    pub delta_lf: [i8; 4],
}

impl Default for BlockInfo {
    fn default() -> Self {
        Self {
            size: BLOCK_4X4,
            skip: false,
            skip_mode: false,
            is_inter: false,
            y_mode: DC_PRED,
            uv_mode: DC_PRED,
            ref_frame: [INTRA_FRAME, NONE],
            mv: [Mv::ZERO; 2],
            segment_id: 0,
            tx_size: TX_4X4,
            interp_filter: [0; 2],
            comp_group_idx: 0,
            compound_idx: 0,
            palette_size: [0; 2],
            delta_lf: [0; 4],
        }
    }
}

/// A plane of a picture, its rows `stride` samples apart.
pub(crate) struct Plane<P> {
    pub data: Vec<P>,
    pub stride: usize,
    /// Allocated size: at least the size in 4x4 units, whole superblocks.
    pub width: usize,
    pub height: usize,
}

impl<P: Pixel> Plane<P> {
    pub fn new(width: usize, height: usize) -> Self {
        Self { data: vec![P::default(); width * height], stride: width, width, height }
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize) -> P {
        self.data[y * self.stride + x]
    }

    #[inline]
    pub fn row(&self, y: usize) -> &[P] {
        &self.data[y * self.stride..(y + 1) * self.stride]
    }

    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [P] {
        &mut self.data[y * self.stride..(y + 1) * self.stride]
    }

    /// A view that threads share, each writing its own blocks.
    pub fn view(&mut self) -> PlaneMut<P> {
        PlaneMut { ptr: self.data.as_mut_ptr(), stride: self.stride, width: self.width, height: self.height }
    }
}

/// A plane being written by several threads, each in parts no other one
/// touches meanwhile. Accesses are bounds-checked against the allocated
/// size.
pub(crate) struct PlaneMut<P> {
    ptr: *mut P,
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

impl<P> Clone for PlaneMut<P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P> Copy for PlaneMut<P> {}

// SAFETY: Threads write distinct samples, or wait for each other.
unsafe impl<P: Send> Send for PlaneMut<P> {}
unsafe impl<P: Send> Sync for PlaneMut<P> {}

impl<P: Pixel> PlaneMut<P> {
    #[inline]
    pub fn get(&self, x: usize, y: usize) -> P {
        assert!(x < self.width && y < self.height);
        // SAFETY: In bounds; no thread writes it meanwhile.
        unsafe { self.ptr.add(y * self.stride + x).read() }
    }

    #[inline]
    pub fn set(&self, x: usize, y: usize, v: P) {
        assert!(x < self.width && y < self.height);
        // SAFETY: In bounds; only this thread touches it meanwhile.
        unsafe { self.ptr.add(y * self.stride + x).write(v) }
    }

    /// `len` samples from (x, y) to the right.
    ///
    /// # Safety
    ///
    /// No other thread writes them while the slice lives.
    #[inline]
    pub unsafe fn row(&self, x: usize, y: usize, len: usize) -> &[P] {
        assert!(x + len <= self.width && y < self.height);
        unsafe { std::slice::from_raw_parts(self.ptr.add(y * self.stride + x), len) }
    }

    /// `len` samples from (x, y) to the right, to write.
    ///
    /// # Safety
    ///
    /// No other thread reads or writes them while the slice lives, and the
    /// caller holds no other slice of them.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn row_mut(&self, x: usize, y: usize, len: usize) -> &mut [P] {
        assert!(x + len <= self.width && y < self.height);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(y * self.stride + x), len) }
    }
}

#[inline]
pub(crate) fn round2(x: i32, n: u32) -> i32 {
    if n == 0 { x } else { (x + (1 << (n - 1))) >> n }
}

#[inline]
pub(crate) fn round2_signed(x: i32, n: u32) -> i32 {
    if x >= 0 { round2(x, n) } else { -round2(-x, n) }
}

#[inline]
pub(crate) fn round2_64(x: i64, n: u32) -> i64 {
    if n == 0 { x } else { (x + (1 << (n - 1))) >> n }
}

#[inline]
pub(crate) fn round2_signed_64(x: i64, n: u32) -> i64 {
    if x >= 0 { round2_64(x, n) } else { -round2_64(-x, n) }
}

/// `FloorLog2`.
#[inline]
pub(crate) fn floor_log2(x: u32) -> u32 {
    31 - x.leading_zeros()
}

/// `CeilLog2`.
#[inline]
pub(crate) fn ceil_log2(x: u32) -> u32 {
    if x < 2 { 0 } else { floor_log2(x - 1) + 1 }
}

/// A plane of a picture that is only read: a reference, or while a frame
/// decodes, the parts of it already decoded.
pub(crate) struct RefPlane<'a, P> {
    ptr: *const P,
    pub stride: usize,
    /// Allocated size.
    pub width: usize,
    pub height: usize,
    _life: std::marker::PhantomData<&'a P>,
}

impl<P> Clone for RefPlane<'_, P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P> Copy for RefPlane<'_, P> {}

// SAFETY: Only read, and nothing writes what is read meanwhile.
unsafe impl<P: Sync> Send for RefPlane<'_, P> {}
unsafe impl<P: Sync> Sync for RefPlane<'_, P> {}

impl<'a, P: Pixel> RefPlane<'a, P> {
    pub fn new(plane: &'a Plane<P>) -> Self {
        let (ptr, stride, width, height) = (plane.data.as_ptr(), plane.stride, plane.width, plane.height);
        Self { ptr, stride, width, height, _life: Default::default() }
    }

    /// The plane a frame is being decoded into.
    ///
    /// # Safety
    ///
    /// Samples read through it are not written meanwhile.
    pub unsafe fn from_mut(plane: PlaneMut<P>) -> Self {
        Self { ptr: plane.ptr, stride: plane.stride, width: plane.width, height: plane.height, _life: Default::default() }
    }

    #[inline]
    pub fn at(&self, x: usize, y: usize) -> P {
        assert!(x < self.width && y < self.height);
        // SAFETY: In bounds.
        unsafe { self.ptr.add(y * self.stride + x).read() }
    }

    /// Row `y` from column `x`, to the allocated width.
    #[inline]
    pub fn row(&self, x: usize, y: usize) -> &'a [P] {
        assert!(x <= self.width && y < self.height);
        // SAFETY: In bounds, and not written meanwhile.
        unsafe { std::slice::from_raw_parts(self.ptr.add(y * self.stride + x), self.width - x) }
    }
}

/// The [`BlockInfo`] of each 4x4 unit of the frame being decoded, which
/// the tiles write on threads of their own.
pub(crate) struct Grid {
    ptr: *mut BlockInfo,
    /// `MiCols` and `MiRows`.
    pub cols: usize,
    pub rows: usize,
}

impl Clone for Grid {
    fn clone(&self) -> Self {
        *self
    }
}

impl Copy for Grid {}

// SAFETY: Threads write distinct units, and read only those decoded.
unsafe impl Send for Grid {}
unsafe impl Sync for Grid {}

impl Grid {
    /// Over `data`, `rows` rows of `cols`.
    pub fn new(data: &mut [BlockInfo], cols: usize, rows: usize) -> Self {
        assert!(data.len() >= cols * rows);
        Self { ptr: data.as_mut_ptr(), cols, rows }
    }

    #[inline]
    pub fn get(&self, row: usize, col: usize) -> BlockInfo {
        assert!(row < self.rows && col < self.cols);
        // SAFETY: In bounds; no thread writes it meanwhile.
        unsafe { self.ptr.add(row * self.cols + col).read() }
    }

    /// A reference to the unit, for reading a field or two.
    ///
    /// # Safety
    ///
    /// No thread writes the unit while the reference lives.
    #[inline]
    pub unsafe fn at(&self, row: usize, col: usize) -> &BlockInfo {
        assert!(row < self.rows && col < self.cols);
        unsafe { &*self.ptr.add(row * self.cols + col) }
    }

    #[inline]
    pub fn set(&self, row: usize, col: usize, v: BlockInfo) {
        assert!(row < self.rows && col < self.cols);
        // SAFETY: In bounds; only this thread touches it meanwhile.
        unsafe { self.ptr.add(row * self.cols + col).write(v) }
    }
}
