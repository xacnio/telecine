//! The sequence header and the frame of a still picture: a reduced still
//! picture header, one key frame, its tiles uniformly spaced.

/// Writes bits most significant first.
#[derive(Default)]
struct Bits {
    data: Vec<u8>,
    len: usize,
}

impl Bits {
    fn put(&mut self, n: u32, v: u32) {
        for i in (0..n).rev() {
            if self.len.is_multiple_of(8) {
                self.data.push(0);
            }
            if v >> i & 1 == 1 {
                *self.data.last_mut().unwrap() |= 0x80 >> (self.len % 8);
            }
            self.len += 1;
        }
    }

    fn flag(&mut self, on: bool) {
        self.put(1, on as u32);
    }

    /// Zeros to the byte's end.
    fn align(mut self) -> Vec<u8> {
        while !self.len.is_multiple_of(8) {
            self.put(1, 0);
        }
        self.data
    }
}

pub(super) const OBU_SEQUENCE_HEADER: u8 = 1;
pub(super) const OBU_FRAME: u8 = 6;

/// An OBU with its size field.
pub(super) fn obu(kind: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![kind << 3 | 0x02];
    let mut size = payload.len();
    loop {
        let byte = (size & 0x7f) as u8;
        size >>= 7;
        if size == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
    out.extend_from_slice(payload);
    out
}

/// `tile_log2( blkSize, target )`.
pub(super) fn tile_log2(block: usize, target: usize) -> u32 {
    let mut k = 0;
    while block << k < target {
        k += 1;
    }
    k
}

/// Superblocks of 64x64: tiles at most 4096 wide and 4096 * 2304 in area.
pub(super) const MAX_TILE_WIDTH_SB: usize = 4096 >> 6;
pub(super) const MAX_TILE_AREA_SB: usize = (4096 * 2304) >> 12;

/// What the headers say.
pub(super) struct Headers {
    pub width: usize,
    pub height: usize,
    pub mono: bool,
    pub full_range: bool,
    /// Colour primaries, transfer and matrix, when given.
    pub colour: Option<(u8, u8, u8)>,
    pub qindex: u8,
    /// Luma vertical and horizontal edges, U, V.
    pub filter_level: [u8; 4],
    pub sharpness: u8,
    /// CDEF damping less 3, `cdef_bits`, and each strength index's luma and
    /// chroma primary and secondary strengths.
    pub cdef: (u8, u32, Vec<[u8; 4]>),
    pub tile_cols_log2: u32,
    pub tile_rows_log2: u32,
}

impl Headers {
    fn sb(&self) -> (usize, usize) {
        let mi_cols = 2 * self.width.div_ceil(8);
        let mi_rows = 2 * self.height.div_ceil(8);
        (mi_cols.div_ceil(16), mi_rows.div_ceil(16))
    }

    /// `seq_level_idx`: the least level whose picture size limits hold.
    fn level(&self) -> u32 {
        let (w, h) = (self.width, self.height);
        let levels: [(u32, usize, usize, usize); 7] = [
            (0, 147_456, 2048, 1152),
            (1, 278_784, 2816, 1584),
            (4, 665_856, 4352, 2448),
            (5, 1_065_024, 5504, 3096),
            (8, 2_359_296, 6144, 3456),
            (12, 8_912_896, 8192, 4352),
            (16, 35_651_584, 16384, 8704),
        ];
        levels.iter().find(|l| w * h <= l.1 && w <= l.2 && h <= l.3).map_or(31, |l| l.0)
    }

    /// The sequence header OBU.
    pub fn sequence(&self) -> Vec<u8> {
        let mut b = Bits::default();
        b.put(3, 0); // Main profile
        b.flag(true); // still picture
        b.flag(true); // reduced still picture header
        b.put(5, self.level());
        let bits = |v: usize| (usize::BITS - (v - 1).leading_zeros()).max(1);
        let (wb, hb) = (bits(self.width), bits(self.height));
        b.put(4, wb - 1);
        b.put(4, hb - 1);
        b.put(wb, self.width as u32 - 1);
        b.put(hb, self.height as u32 - 1);
        b.flag(false); // 128x128 superblocks
        b.flag(false); // filter intra
        b.flag(true); // intra edge filter
        b.flag(false); // superres
        b.flag(true); // CDEF
        b.flag(false); // loop restoration
        b.flag(false); // high bit depth
        b.flag(self.mono);
        b.flag(self.colour.is_some());
        if let Some((primaries, transfer, matrix)) = self.colour {
            b.put(8, primaries as u32);
            b.put(8, transfer as u32);
            b.put(8, matrix as u32);
        }
        b.flag(self.full_range);
        if !self.mono {
            b.put(2, 0); // chroma sample position unknown
            b.flag(false); // separate UV delta Q
        }
        b.flag(false); // film grain
        b.flag(true); // trailing bit
        obu(OBU_SEQUENCE_HEADER, &b.align())
    }

    /// The frame OBU: the frame header, then the tiles, each but the last
    /// with its size.
    pub fn frame(&self, tiles: &[Vec<u8>]) -> Vec<u8> {
        let mut b = Bits::default();
        b.flag(false); // CDF update
        b.flag(false); // screen content tools
        b.flag(false); // render size differs

        // Tiles.
        let (sb_cols, sb_rows) = self.sb();
        let min_cols = tile_log2(MAX_TILE_WIDTH_SB, sb_cols);
        let max_cols = tile_log2(1, sb_cols.min(64));
        let max_rows = tile_log2(1, sb_rows.min(64));
        let min_tiles = min_cols.max(tile_log2(MAX_TILE_AREA_SB, sb_rows * sb_cols));
        b.flag(true); // uniform spacing
        for i in min_cols..max_cols {
            b.flag(i < self.tile_cols_log2);
            if i >= self.tile_cols_log2 {
                break;
            }
        }
        let min_rows = min_tiles.saturating_sub(self.tile_cols_log2);
        for i in min_rows..max_rows {
            b.flag(i < self.tile_rows_log2);
            if i >= self.tile_rows_log2 {
                break;
            }
        }
        let largest = tiles.iter().map(|t| t.len()).max().unwrap_or(0);
        let size_bytes = ((usize::BITS - largest.leading_zeros()).div_ceil(8) as usize).max(1);
        if self.tile_cols_log2 + self.tile_rows_log2 > 0 {
            b.put(self.tile_cols_log2 + self.tile_rows_log2, 0); // context update tile
            b.put(2, size_bytes as u32 - 1);
        }

        // Quantizer.
        b.put(8, self.qindex as u32);
        b.flag(false); // Y DC delta
        if !self.mono {
            b.flag(false); // U DC delta
            b.flag(false); // U AC delta
        }
        b.flag(false); // quantizer matrices
        b.flag(false); // segmentation
        if self.qindex > 0 {
            b.flag(false); // delta Q
        }

        // Loop filter.
        let [v, h, u, vv] = self.filter_level.map(|l| l.min(63) as u32);
        b.put(6, v);
        b.put(6, h);
        if !self.mono && (v > 0 || h > 0) {
            b.put(6, u);
            b.put(6, vv);
        }
        b.put(3, self.sharpness as u32);
        b.flag(false); // mode and reference deltas

        let (damping, bits, strengths) = &self.cdef;
        b.put(2, *damping as u32);
        b.put(2, *bits);
        for s in &strengths[..1 << bits] {
            b.put(4, s[0] as u32);
            b.put(2, s[1] as u32);
            if !self.mono {
                b.put(4, s[2] as u32);
                b.put(2, s[3] as u32);
            }
        }
        b.flag(true); // TX_MODE_SELECT
        b.flag(super::tile::REDUCED_TX_SET);
        let mut out = b.align();

        // The tile group.
        if tiles.len() > 1 {
            out.push(0); // no tile start and end, then alignment
        }
        for (i, t) in tiles.iter().enumerate() {
            if i + 1 < tiles.len() {
                out.extend_from_slice(&(t.len() as u32 - 1).to_le_bytes()[..size_bytes]);
            }
            out.extend_from_slice(t);
        }
        obu(OBU_FRAME, &out)
    }
}
