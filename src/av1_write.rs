//! AV1 sequence and frame header OBUs, written for encoders that take their
//! headers from the caller, such as VA-API. The frame header tells where the
//! fields a rate control rewrites sit.

use crate::h264_write::BitWriter;

const OBU_SEQUENCE_HEADER: u32 = 1;
const OBU_FRAME_HEADER: u32 = 3;

/// 64x64 superblocks.
const SB_LOG2: u32 = 6;
const MAX_TILE_WIDTH_SB: u32 = 4096 >> SB_LOG2;
const MAX_TILE_AREA_SB: u32 = (4096 * 2304) >> (2 * SB_LOG2);
const MAX_TILE_COLS: u32 = 64;
const MAX_TILE_ROWS: u32 = 64;

/// A profile 0 (Main) stream, 8 or 10-bit 4:2:0, BT.709 limited range, of
/// key frames and inter frames that refer to the frame before.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sequence {
    pub width: u32,
    pub height: u32,
    pub ten_bit: bool,
    /// `seq_level_idx`, 31 for none.
    pub level: u8,
    pub filter_intra: bool,
    pub intra_edge_filter: bool,
    pub cdef: bool,
    /// `TX_MODE_SELECT`, else `TX_MODE_LARGEST`.
    pub tx_select: bool,
    /// 0 to 3, or 4 for switchable.
    pub interpolation_filter: u8,
    /// `tile_size_bytes_minus_1` when there is more than one tile.
    pub tile_size_bytes: u8,
}

/// Uniformly spaced tiles, in superblocks.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Tiles {
    pub cols_log2: u32,
    pub rows_log2: u32,
    pub widths: Vec<u32>,
    pub heights: Vec<u32>,
}

/// One frame's choices.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Frame {
    pub key: bool,
    pub order_hint: u8,
    pub base_q: u8,
    /// Vertical and horizontal luma, U and V.
    pub filter_level: [u8; 4],
    pub cdef_damping_minus3: u8,
    /// Primary strength << 2 | secondary strength, for luma and chroma.
    pub cdef_y: u8,
    pub cdef_uv: u8,
}

/// A frame header OBU and where its parts lie, in bits from its start.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct FrameHeader {
    pub data: Vec<u8>,
    pub qindex: u32,
    pub loop_filter: u32,
    pub cdef: u32,
    pub cdef_bits: u32,
    /// Bits to the trailing bit, that included.
    pub bits: u32,
}

fn tile_log2(block: u32, target: u32) -> u32 {
    let mut k = 0;
    while block << k < target {
        k += 1;
    }
    k
}

/// An OBU with its size field.
fn obu(kind: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![(kind << 3) as u8 | 0x02];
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

impl Sequence {
    /// 4x4 block columns and rows, then superblock columns and rows.
    fn blocks(&self) -> (u32, u32, u32, u32) {
        let mi_cols = 2 * self.width.div_ceil(8);
        let mi_rows = 2 * self.height.div_ceil(8);
        (mi_cols, mi_rows, mi_cols.div_ceil(16), mi_rows.div_ceil(16))
    }

    /// The fewest tiles the picture may have, evenly spaced.
    pub fn tiles(&self) -> Tiles {
        let (.., sb_cols, sb_rows) = self.blocks();
        let min_cols_log2 = tile_log2(MAX_TILE_WIDTH_SB, sb_cols);
        let min_log2 = min_cols_log2.max(tile_log2(MAX_TILE_AREA_SB, sb_rows * sb_cols));
        let cols_log2 = min_cols_log2;
        let rows_log2 = min_log2.saturating_sub(cols_log2);
        let split = |count: u32, log2: u32| {
            let size = (count + (1 << log2) - 1) >> log2;
            (0..count.div_ceil(size)).map(|i| size.min(count - i * size)).collect()
        };
        Tiles { cols_log2, rows_log2, widths: split(sb_cols, cols_log2), heights: split(sb_rows, rows_log2) }
    }

    /// The sequence header OBU.
    pub fn header(&self) -> Vec<u8> {
        let mut b = BitWriter::default();
        b.bits(3, 0); // Main
        b.flag(false); // still picture
        b.flag(false); // reduced header
        b.flag(false); // timing info
        b.flag(false); // initial display delay
        b.bits(5, 0); // one operating point
        b.bits(12, 0);
        b.bits(5, self.level as u32);
        if self.level > 7 {
            b.flag(false); // Main tier
        }
        let bits = |size: u32| (u32::BITS - (size - 1).leading_zeros()).max(1);
        let (width_bits, height_bits) = (bits(self.width), bits(self.height));
        b.bits(4, width_bits - 1);
        b.bits(4, height_bits - 1);
        b.bits(width_bits, self.width - 1);
        b.bits(height_bits, self.height - 1);
        b.flag(false); // frame ids
        b.flag(false); // 128x128 superblocks
        b.flag(self.filter_intra);
        b.flag(self.intra_edge_filter);
        b.flag(false); // inter-intra compound
        b.flag(false); // masked compound
        b.flag(false); // warped motion
        b.flag(false); // dual filter
        b.flag(true); // order hints
        b.flag(false); // distance weighted compound
        b.flag(false); // reference frame motion vectors
        b.flag(false); // screen content tools chosen per frame
        b.flag(false); // and off
        b.bits(3, 7); // 8-bit order hints
        b.flag(false); // superres
        b.flag(self.cdef);
        b.flag(false); // loop restoration
        b.flag(self.ten_bit);
        b.flag(false); // monochrome
        b.flag(true); // colour description
        b.bits(8, 1); // BT.709 primaries
        b.bits(8, 1); // BT.709 transfer
        b.bits(8, 1); // BT.709 matrix
        b.flag(false); // limited range
        b.bits(2, 0); // unknown chroma sample position
        b.flag(false); // separate UV delta Q
        b.flag(false); // film grain
        obu(OBU_SEQUENCE_HEADER, &b.trailing())
    }

    /// The frame header OBU of `frame`, its size field four bytes long for
    /// an encoder to rewrite. An inter frame takes every reference from
    /// slot 0; every frame refreshes all eight slots.
    pub fn frame_header(&self, frame: &Frame) -> FrameHeader {
        let mut b = BitWriter::default();
        b.bits(8, OBU_FRAME_HEADER << 3 | 0x02);
        b.bits(32, 0); // obu_size, set below
        b.flag(false); // show existing frame
        b.bits(2, if frame.key { 0 } else { 1 });
        b.flag(true); // shown
        if !frame.key {
            b.flag(false); // error resilient
        }
        b.flag(false); // disable CDF update
        b.flag(false); // frame size override
        b.bits(8, frame.order_hint as u32);
        if !frame.key {
            b.bits(3, 0); // primary reference: LAST
            b.bits(8, 0xff); // refresh
        }
        if frame.key {
            b.flag(false); // render size
        } else {
            b.flag(false); // short reference signalling
            for _ in 0..7 {
                b.bits(3, 0);
            }
            b.flag(false); // render size
            b.flag(false); // high precision motion vectors
            b.flag(self.interpolation_filter == 4);
            if self.interpolation_filter != 4 {
                b.bits(2, self.interpolation_filter as u32);
            }
            b.flag(false); // motion mode switchable
        }
        b.flag(false); // disable frame end CDF update

        let tiles = self.tiles();
        let (.., sb_cols, sb_rows) = self.blocks();
        b.flag(true); // uniform tile spacing
        if tiles.cols_log2 < tile_log2(1, sb_cols.min(MAX_TILE_COLS)) {
            b.flag(false);
        }
        if tiles.rows_log2 < tile_log2(1, sb_rows.min(MAX_TILE_ROWS)) {
            b.flag(false);
        }
        if tiles.cols_log2 > 0 || tiles.rows_log2 > 0 {
            b.bits(tiles.cols_log2 + tiles.rows_log2, 0); // context_update_tile_id
            b.bits(2, self.tile_size_bytes.clamp(1, 4) as u32 - 1);
        }

        let qindex = b.len() as u32;
        b.bits(8, frame.base_q as u32);
        b.flag(false); // Y DC delta
        b.flag(false); // U DC delta
        b.flag(false); // U AC delta
        b.flag(false); // quantizer matrices
        b.flag(false); // segmentation
        if frame.base_q > 0 {
            b.flag(false); // delta Q
        }

        let loop_filter = b.len() as u32;
        let [vertical, horizontal, u, v] = frame.filter_level.map(|l| l.min(63) as u32);
        b.bits(6, vertical);
        b.bits(6, horizontal);
        if vertical > 0 || horizontal > 0 {
            b.bits(6, u);
            b.bits(6, v);
        }
        b.bits(3, 0); // sharpness
        b.flag(false); // mode and reference deltas

        let cdef = b.len() as u32;
        if self.cdef {
            b.bits(2, frame.cdef_damping_minus3.min(3) as u32);
            b.bits(2, 0); // one strength
            b.bits(6, frame.cdef_y as u32 & 0x3f);
            b.bits(6, frame.cdef_uv as u32 & 0x3f);
        }
        let cdef_bits = b.len() as u32 - cdef;

        b.flag(self.tx_select);
        if !frame.key {
            b.flag(false); // single reference
        }
        b.flag(false); // reduced transform set
        if !frame.key {
            for _ in 0..7 {
                b.flag(false); // no global motion
            }
        }
        let mut data = b.trailing();
        let bits = (data.len() * 8 - data.last().unwrap().trailing_zeros() as usize) as u32;
        let size = data.len() as u32 - 5;
        data[1..5].copy_from_slice(&[
            (size & 0x7f) as u8 | 0x80,
            (size >> 7 & 0x7f) as u8 | 0x80,
            (size >> 14 & 0x7f) as u8 | 0x80,
            (size >> 21) as u8,
        ]);
        FrameHeader { data, qindex, loop_filter, cdef, cdef_bits, bits }
    }
}

/// The lowest `seq_level_idx` that takes `width` x `height` at `fps` and
/// `kbps` in the Main tier, 31 above them all.
pub(crate) fn level(width: u32, height: u32, fps: u32, kbps: u32) -> u8 {
    // seq_level_idx, MaxPicSize, MaxHSize, MaxVSize, MaxDisplayRate and the
    // Main tier's kbit/s (Annex A.3).
    const LEVELS: [(u8, u64, u32, u32, u64, u64); 14] = [
        (0, 147_456, 2048, 1152, 4_423_680, 1_500),
        (1, 278_784, 2816, 1584, 8_363_520, 3_000),
        (4, 665_856, 4352, 2448, 19_975_680, 6_000),
        (5, 1_065_024, 5504, 3096, 31_950_720, 10_000),
        (8, 2_359_296, 6144, 3456, 70_778_880, 12_000),
        (9, 2_359_296, 6144, 3456, 141_557_760, 20_000),
        (12, 8_912_896, 8192, 4352, 267_386_880, 30_000),
        (13, 8_912_896, 8192, 4352, 534_773_760, 40_000),
        (14, 8_912_896, 8192, 4352, 1_069_547_520, 60_000),
        (15, 8_912_896, 8192, 4352, 1_069_547_520, 60_000),
        (16, 35_651_584, 16384, 8704, 1_069_547_520, 60_000),
        (17, 35_651_584, 16384, 8704, 2_139_095_040, 100_000),
        (18, 35_651_584, 16384, 8704, 4_278_190_080, 160_000),
        (19, 35_651_584, 16384, 8704, 4_278_190_080, 160_000),
    ];
    let picture = width as u64 * height as u64;
    LEVELS
        .iter()
        .find(|l| picture <= l.1 && width <= l.2 && height <= l.3 && picture * fps as u64 <= l.4 && kbps as u64 <= l.5)
        .map_or(31, |l| l.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::av1::{obus, Parser, Sequence as Parsed};

    fn sequence(width: u32, height: u32, ten_bit: bool) -> Sequence {
        Sequence {
            width,
            height,
            ten_bit,
            level: level(width, height, 60, 0),
            filter_intra: false,
            intra_edge_filter: true,
            cdef: true,
            tx_select: true,
            interpolation_filter: 0,
            tile_size_bytes: 4,
        }
    }

    fn frame(key: bool) -> Frame {
        Frame {
            key,
            order_hint: if key { 0 } else { 5 },
            base_q: 120,
            filter_level: [15, 14, 7, 8],
            cdef_damping_minus3: 2,
            cdef_y: 4 << 2 | 1,
            cdef_uv: 2 << 2,
        }
    }

    /// Reads one bit field of `data`.
    fn field(data: &[u8], at: u32, bits: u32) -> u32 {
        (at..at + bits).fold(0, |v, i| v << 1 | (data[i as usize / 8] >> (7 - i % 8) & 1) as u32)
    }

    #[test]
    fn headers_read_back() {
        for (width, height, ten_bit) in [(1918, 1080, false), (640, 360, true), (7680, 4320, false)] {
            let s = sequence(width, height, ten_bit);
            let header = s.header();
            let obu = obus(&header).next().unwrap();
            assert_eq!(obu.kind, 1);
            let parsed = Parsed::parse(obu.payload).expect("sequence header");
            assert_eq!((parsed.profile, parsed.max_width, parsed.max_height), (0, width, height));
            assert_eq!(parsed.bit_depth, if ten_bit { 10 } else { 8 });
            let tools = (parsed.order_hint_bits, parsed.cdef, parsed.intra_edge_filter, parsed.mono);
            assert_eq!(tools, (8, true, true, false));
            assert_eq!((parsed.screen_content, parsed.subsampling), (0, (true, true)));
            assert!(!parsed.signal.full_range);

            let mut parser = Parser { sequence: Some(parsed), ..Default::default() };
            for key in [true, false] {
                let f = frame(key);
                let h = s.frame_header(&f);
                let obu = obus(&h.data).next().unwrap();
                assert_eq!((obu.kind, obu.payload.len() + 5), (3, h.data.len()));
                assert_eq!(h.bits as usize, h.data.len() * 8 - h.data.last().unwrap().trailing_zeros() as usize);
                let parsed = parser.frame_header(obu.payload, 0, 0).expect("frame header");
                let frame_type = if key { 0 } else { 1 };
                let expected = (frame_type, true, f.order_hint as u32);
                assert_eq!((parsed.frame_type, parsed.show, parsed.order_hint), expected);
                assert_eq!((parsed.width, parsed.height, parsed.refresh), (width, height, 0xff));
                assert_eq!((parsed.base_q, parsed.filter_level), (120, [15, 14, 7, 8]));
                // The parser keeps the primary strength low and the secondary above.
                assert_eq!((parsed.cdef_damping_minus3, parsed.cdef_bits, parsed.cdef_y[0], parsed.cdef_uv[0]), (2, 0, 1 << 6 | 4, 2));
                assert_eq!((parsed.tx_mode, parsed.reference_select, parsed.reduced_tx_set), (2, false, false));
                assert_eq!(parsed.bytes, obu.payload.len());
                let tiles = s.tiles();
                assert_eq!((parsed.tiles.cols_log2, parsed.tiles.rows_log2), (tiles.cols_log2, tiles.rows_log2));
                let (cols, rows) = (parsed.tiles.cols as usize, parsed.tiles.rows as usize);
                let widths: Vec<u32> = parsed.tiles.widths[..cols].iter().map(|&w| w as u32).collect();
                let heights: Vec<u32> = parsed.tiles.heights[..rows].iter().map(|&h| h as u32).collect();
                assert_eq!((widths, heights), (tiles.widths, tiles.heights));
                if !key {
                    assert_eq!((parsed.primary_ref, parsed.ref_idx), (0, [0; 7]));
                }
                // The offsets point at the fields.
                assert_eq!(field(&h.data, h.qindex, 8), 120);
                assert_eq!(field(&h.data, h.loop_filter, 12), 15 << 6 | 14);
                assert_eq!((field(&h.data, h.cdef, 4), h.cdef_bits), (2 << 2, 16));
                parser.refresh(&parsed, 0);
            }
        }
    }

    #[test]
    fn splits_large_pictures_into_tiles() {
        let expected = Tiles { widths: vec![30], heights: vec![17], ..Default::default() };
        assert_eq!(sequence(1920, 1080, false).tiles(), expected);
        let tiles = sequence(7680, 4320, false).tiles();
        assert_eq!((tiles.cols_log2, tiles.rows_log2), (1, 1));
        assert_eq!((tiles.widths, tiles.heights), (vec![60, 60], vec![34, 34]));
    }

    #[test]
    fn picks_levels() {
        assert_eq!(level(1280, 720, 30, 4_000), 5);
        assert_eq!(level(960, 540, 30, 4_000), 4);
        assert_eq!(level(1920, 1080, 30, 8_000), 8);
        assert_eq!(level(1920, 1080, 60, 15_000), 9);
        assert_eq!(level(3840, 2160, 60, 30_000), 13);
        assert_eq!(level(16384, 16384, 60, 0), 31);
    }
}

