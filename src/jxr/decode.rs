//! The codestream: headers, then macroblocks through entropy decoding,
//! prediction and dequantization into two rows of macroblock buffers per
//! channel, which the inverse transform turns into samples.

use super::bits::Reader;
use super::transform::{self, TransformState};
use super::vlc::Adaptive;
use super::{bad, Res};

pub(super) const Y_ONLY: u8 = 0;
pub(super) const YUV_420: u8 = 1;
pub(super) const YUV_422: u8 = 2;
pub(super) const YUV_444: u8 = 3;
pub(super) const CMYK: u8 = 4;
pub(super) const NCOMPONENT: u8 = 6;
pub(super) const CF_RGB: u8 = 7;
pub(super) const CF_RGBE: u8 = 8;

pub(super) const BD_1: u8 = 0;
pub(super) const BD_8: u8 = 1;
pub(super) const BD_16: u8 = 2;
pub(super) const BD_16S: u8 = 3;
pub(super) const BD_16F: u8 = 4;
pub(super) const BD_32: u8 = 5;
pub(super) const BD_32S: u8 = 6;
pub(super) const BD_32F: u8 = 7;
pub(super) const BD_5: u8 = 8;
pub(super) const BD_10: u8 = 9;
pub(super) const BD_565: u8 = 10;

pub(super) const SB_DC_ONLY: u8 = 3;
pub(super) const SB_NO_HIGHPASS: u8 = 2;
pub(super) const SB_NO_FLEXBITS: u8 = 1;

const SHIFTZERO: i32 = 1;
const QPFRACBITS: i32 = 2;
pub(super) const MAXTOTAL: u32 = 32767;

/// Where each 4x4 block of a 16x16 macroblock starts in its buffer.
pub(super) const BLK_OFFSET: [usize; 16] = [0, 64, 16, 80, 128, 192, 144, 208, 32, 96, 48, 112, 160, 224, 176, 240];
pub(super) const BLK_OFFSET_UV: [usize; 4] = [0, 32, 16, 48];
const BLK_OFFSET_UV_422: [usize; 8] = [0, 64, 16, 80, 32, 96, 48, 112];
/// Transform order of the coefficients of a block, and of the lowpass ones.
pub(super) const DCT_INDEX: [[usize; 16]; 2] = [
    [0, 5, 1, 6, 10, 12, 8, 14, 2, 4, 3, 7, 9, 13, 11, 15],
    [0, 128, 64, 208, 32, 240, 48, 224, 16, 192, 80, 144, 112, 176, 96, 160],
];
const ZIGZAG_LOWPASS: [usize; 16] = [0, 1, 4, 5, 2, 8, 6, 9, 3, 12, 10, 7, 13, 11, 14, 15];
const ZIGZAG_H: [usize; 16] = [0, 1, 4, 5, 2, 8, 6, 9, 3, 12, 10, 7, 13, 11, 14, 15];
const ZIGZAG_V: [usize; 16] = [0, 4, 8, 5, 1, 12, 9, 6, 2, 13, 3, 15, 7, 10, 14, 11];
pub(super) const RUN_BIN: [i32; 15] = [-1, -1, -1, -1, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0];
pub(super) const RUN_FIXED: [u32; 15] = [0, 0, 1, 1, 3, 0, 0, 1, 1, 2, 0, 0, 0, 0, 1];
/// Symbols of each adaptive code: the DC, lowpass and highpass contexts.
const ALPHABET: [usize; 21] = [5, 4, 8, 7, 7, 12, 6, 6, 12, 6, 6, 7, 7, 12, 6, 6, 12, 6, 6, 7, 7];
pub(super) const CTDC: usize = 5;
pub(super) const CONTEXTX: usize = 8;

/// Chroma blocks per macroblock by colour format.
pub(super) fn chroma_blocks(cf: u8) -> usize {
    [0, 4, 8, 16, 16, 16, 16, 0, 0][cf as usize]
}

/// The image header.
#[derive(Clone, Debug, Default)]
pub(super) struct Header {
    pub subversion: u32,
    pub hard_tiles: bool,
    pub frequency: bool,
    pub orientation: u8,
    pub index_table: bool,
    pub overlap: u8,
    pub trim_flexbits: bool,
    pub rb_swapped: bool,
    pub alpha: bool,
    pub ext_cf: u8,
    pub bit_depth: u8,
    pub black_white: bool,
    /// The picture's size, without the margins.
    pub width: u32,
    pub height: u32,
    /// Margins around the picture in the coded area: top, left, bottom, right.
    pub extra: [u32; 4],
    /// First macroblock column of each tile column, and row of each tile row.
    pub tile_x: Vec<u32>,
    pub tile_y: Vec<u32>,
}

/// The header of an image plane: the colour one or the alpha one.
#[derive(Clone, Debug, Default)]
pub(super) struct PlaneHeader {
    pub cf: u8,
    pub scaled: bool,
    pub subband: u8,
    pub channels: usize,
    pub shift: u8,
    pub exp_bias: i8,
    /// Where chroma samples sit, across and down, for 4:2:0 and 4:2:2.
    pub centering: (u8, u8),
    qp_mode: u32,
    qp_dc: [u8; 16],
    qp_lp: [u8; 16],
    qp_hp: [u8; 16],
}

/// Whole-byte reads for the headers.
struct ByteBits<'a> {
    r: Reader<'a>,
}

impl ByteBits<'_> {
    fn get(&mut self, n: u32) -> u32 {
        if n > 16 {
            let hi = self.r.get(n - 16);
            return hi << 16 | self.r.get(16);
        }
        self.r.get(n)
    }
}

fn read_qp_sb(idx: &mut [u8; 16], b: &mut ByteBits, channels: usize) -> u32 {
    let mut mode = 0;
    if channels > 1 {
        mode = b.get(2);
    }
    idx[0] = b.get(8) as u8;
    if mode == 1 {
        idx[1] = b.get(8) as u8;
    } else if mode > 0 {
        for q in idx.iter_mut().take(channels).skip(1) {
            *q = b.get(8) as u8;
        }
    }
    mode
}

fn read_plane_header(b: &mut ByteBits, bit_depth: u8) -> Res<PlaneHeader> {
    let mut p = PlaneHeader { cf: b.get(3) as u8, ..Default::default() };
    if p.cf > NCOMPONENT || p.cf == 5 {
        return Err(bad("an unknown colour format"));
    }
    p.scaled = b.get(1) == 1;
    p.subband = b.get(4) as u8;
    p.channels = match p.cf {
        Y_ONLY => 1,
        YUV_420 | YUV_422 => {
            let c = b.get(8);
            p.centering = ((c >> 4 & 7) as u8, (c & 7) as u8);
            3
        }
        YUV_444 => {
            b.get(8);
            3
        }
        NCOMPONENT => {
            let n = b.get(4) as usize + 1;
            b.get(4);
            n
        }
        _ => 4,
    };
    match bit_depth {
        BD_16 | BD_16S | BD_32 | BD_32S => p.shift = b.get(8) as u8,
        BD_32F => {
            p.shift = b.get(8) as u8;
            p.exp_bias = b.get(8) as u8 as i8;
        }
        _ => {}
    }
    if p.shift > if bit_depth == BD_32F { 23 } else { 31 } {
        return Err(bad("a sample shift beyond the bit depth"));
    }
    let mut mode = 0u32;
    if b.get(1) == 1 {
        mode += read_qp_sb(&mut p.qp_dc, b, p.channels) << 3;
    } else {
        mode += 1;
    }
    if p.subband != SB_DC_ONLY {
        if b.get(1) == 0 {
            mode += 0x200;
            if b.get(1) == 1 {
                mode += read_qp_sb(&mut p.qp_lp, b, p.channels) << 5;
            } else {
                mode += 2;
            }
        } else {
            mode += ((mode & 1) << 1) + ((mode & 0x18) << 2);
        }
        if p.subband != SB_NO_HIGHPASS {
            if b.get(1) == 0 {
                mode += 0x400;
                if b.get(1) == 1 {
                    mode += read_qp_sb(&mut p.qp_hp, b, p.channels) << 7;
                } else {
                    mode += 4;
                }
            } else {
                mode += ((mode & 2) << 1) + ((mode & 0x60) << 2);
            }
        }
    }
    if p.subband == SB_DC_ONLY {
        mode |= 0x200;
    } else if p.subband == SB_NO_HIGHPASS {
        mode |= 0x400;
    }
    if mode & 0x600 == 0 {
        return Err(bad("frame quantizers not given"));
    }
    p.qp_mode = mode;
    b.r.align();
    Ok(p)
}

/// Reads the image header and the plane headers; returns them and where
/// the index table starts.
pub(super) fn read_headers(data: &[u8]) -> Res<(Header, PlaneHeader, Option<PlaneHeader>, usize)> {
    if !data.starts_with(b"WMPHOTO\0") {
        return Err(bad("no codestream signature"));
    }
    let mut b = ByteBits { r: Reader::new(data, 8) };
    let mut h = Header::default();
    if b.get(4) != 1 {
        return Err(bad("an unknown codec version"));
    }
    h.subversion = b.get(4);
    if !matches!(h.subversion, 0 | 1 | 9) {
        return Err(bad("an unknown codec subversion"));
    }
    h.hard_tiles = h.subversion == 9;
    let tiling = b.get(1) == 1;
    h.frequency = b.get(1) == 1;
    h.orientation = b.get(3) as u8;
    h.index_table = b.get(1) == 1;
    h.overlap = b.get(2) as u8;
    if h.overlap == 3 {
        return Err(bad("an unknown overlap mode"));
    }
    let short = b.get(1) == 1;
    b.get(1);
    let windowing = b.get(1) == 1;
    h.trim_flexbits = b.get(1) == 1;
    let stretch = b.get(1) == 1;
    h.rb_swapped = b.get(1) == 1;
    b.get(1);
    h.alpha = b.get(1) == 1;
    h.ext_cf = b.get(4) as u8;
    h.bit_depth = b.get(4) as u8;
    if h.bit_depth == 15 {
        h.bit_depth = BD_1;
        h.black_white = true;
    }
    let size_bits = if short { 16 } else { 32 };
    let mut width = b.get(size_bits) as u64 + 1;
    let mut height = b.get(size_bits) as u64 + 1;
    let (mut nv, mut nh) = (1, 1);
    if tiling {
        nv = b.get(12) as usize + 1;
        nh = b.get(12) as usize + 1;
    }
    if !h.index_table && (h.frequency || nv + nh > 2) {
        return Err(bad("tiles without an index table"));
    }
    let tile_bits = if short { 8 } else { 16 };
    h.tile_x = vec![0];
    for i in 1..nv {
        let w = b.get(tile_bits);
        h.tile_x.push(h.tile_x[i - 1] + w);
    }
    h.tile_y = vec![0];
    for i in 1..nh {
        let w = b.get(tile_bits);
        h.tile_y.push(h.tile_y[i - 1] + w);
    }
    if stretch {
        for _ in 0..nv * nh {
            b.get(8);
        }
    }
    let mut extra = [0u64; 4];
    if windowing {
        for e in &mut extra {
            *e = b.get(6) as u64;
        }
    } else {
        if width & 15 != 0 {
            extra[3] = 16 - (width & 15);
        }
        if height & 15 != 0 {
            extra[2] = 16 - (height & 15);
        }
    }
    if ((width + extra[1] + extra[3]) & 15) + ((height + extra[0] + extra[2]) & 15) != 0 {
        if (width & 15) + (height & 15) + extra[1] + extra[0] != 0 || width <= extra[3] || height <= extra[2] {
            return Err(bad("a size that doesn't fit its macroblocks"));
        }
        width -= extra[3];
        height -= extra[2];
    }
    if width * height > crate::image::MAX_PIXELS || width > 1 << 20 || height > 1 << 20 {
        return Err(bad("a picture too large"));
    }
    h.width = width as u32;
    h.height = height as u32;
    h.extra = extra.map(|e| e as u32);
    let (mbw, mbh) = h.mb_size();
    if h.tile_x.windows(2).any(|w| w[1] <= w[0]) || h.tile_x.last().is_some_and(|&x| x >= mbw)
        || h.tile_y.windows(2).any(|w| w[1] <= w[0]) || h.tile_y.last().is_some_and(|&y| y >= mbh)
    {
        return Err(bad("tiles outside the picture"));
    }
    b.r.align();
    let plane = read_plane_header(&mut b, h.bit_depth)?;
    let alpha = if h.alpha { Some(read_plane_header(&mut b, h.bit_depth)?) } else { None };
    Ok((h, plane, alpha, b.r.byte_pos()))
}

impl Header {
    /// The coded size in macroblocks.
    pub fn mb_size(&self) -> (u32, u32) {
        let w = self.width + self.extra[1] + self.extra[3];
        let h = self.height + self.extra[0] + self.extra[2];
        (w.div_ceil(16), h.div_ceil(16))
    }
}

fn vl_word(r: &mut Reader) -> usize {
    let s = r.get(8) as usize;
    if s >= 0xfd {
        0
    } else if s < 0xfb {
        s << 8 | r.get(8) as usize
    } else {
        let mut v = 0usize;
        if s == 0xfc {
            let hi = (r.get(16) as u64) << 16 | r.get(16) as u64;
            v = (hi << 32) as usize;
        }
        v | (r.get(16) as usize) << 16 | r.get(16) as usize
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Quant {
    pub(super) index: u8,
    pub(super) qp: i32,
}

fn remap_qp(q: &mut Quant, shift: i32, scaled: bool) {
    if q.index == 0 {
        q.qp = 1;
        return;
    }
    let idx = q.index as i32;
    let (man, exp) = if !scaled {
        let ci = -QPFRACBITS;
        if idx < 32 {
            ((idx + 3) >> 2, ci + 2)
        } else if idx < 48 {
            ((16 + (idx & 15) + 1) >> 1, (idx >> 4) - 1 + 1 + ci)
        } else {
            (16 + (idx & 15), (idx >> 4) - 1 + ci)
        }
    } else if idx < 16 {
        (idx, shift)
    } else {
        (16 + (idx & 15), (idx >> 4) - 1 + shift)
    };
    q.qp = man << exp;
}

/// Fills in channels after the first as the channel mode says, then turns
/// indices into step sizes.
fn format_quant(q: &mut [Quant], mode: u32, shifted_uv: bool, scaled: bool) {
    for ch in 0..q.len() {
        if ch > 0 {
            if mode == 0 {
                q[ch] = q[0];
            } else if mode == 1 {
                q[ch] = q[1];
            }
        }
        let shift = if ch > 0 && shifted_uv { SHIFTZERO - 1 } else { SHIFTZERO };
        remap_qp(&mut q[ch], shift, scaled);
    }
}

fn read_quant(q: &mut [Quant], r: &mut Reader) -> u32 {
    let mut mode = 0;
    if q.len() > 1 {
        mode = r.get(2);
    }
    q[0].index = r.get(8) as u8;
    if mode == 1 {
        q[1].index = r.get(8) as u8;
    } else if mode > 0 {
        for x in q.iter_mut().skip(1) {
            x.index = r.get(8) as u8;
        }
    }
    mode
}

fn dquant_bits(n: usize) -> u32 {
    match n {
        0..2 => 0,
        2..4 => 1,
        4..6 => 2,
        6..10 => 3,
        _ => 4,
    }
}

/// Quantizers of a tile column: DC per channel, then up to 16 sets each
/// for lowpass and highpass.
#[derive(Clone, Default)]
pub(super) struct Tile {
    pub(super) dc: Vec<Quant>,
    pub(super) lp: Vec<Vec<Quant>>,
    pub(super) hp: Vec<Vec<Quant>>,
    bits_lp: u32,
    bits_hp: u32,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Scan {
    pub(super) total: u32,
    pub(super) scan: usize,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Model {
    state: [i32; 2],
    pub(super) bits: [i32; 2],
    /// 0 DC, 1 lowpass, 2 highpass.
    band: usize,
}

#[derive(Clone, Copy, Default)]
pub(super) struct CbpModel {
    count0: [i32; 2],
    count1: [i32; 2],
    pub(super) state: [i32; 2],
}

/// Adaptive state of one tile column.
#[derive(Clone)]
pub(super) struct Context {
    io_dc: usize,
    io_lp: usize,
    io_ac: usize,
    io_fl: usize,
    pub(super) cbpcy: Adaptive,
    pub(super) cbpcy1: Adaptive,
    pub(super) ah: Vec<Adaptive>,
    pub(super) scan_lp: [Scan; 16],
    pub(super) scan_h: [Scan; 16],
    pub(super) scan_v: [Scan; 16],
    pub(super) model_ac: Model,
    pub(super) model_lp: Model,
    pub(super) model_dc: Model,
    pub(super) cbp_zero: i32,
    pub(super) cbp_max: i32,
    pub(super) cbp_model: CbpModel,
    trim: i32,
}

impl Context {
    fn new(cf: u8) -> Self {
        let cbp = if matches!(cf, Y_ONLY | NCOMPONENT | CMYK) { 5 } else { 9 };
        let mut c = Context {
            io_dc: 0,
            io_lp: 0,
            io_ac: 0,
            io_fl: 0,
            cbpcy: Adaptive::new(cbp),
            cbpcy1: Adaptive::new(5),
            ah: ALPHABET.iter().map(|&n| Adaptive::new(n)).collect(),
            scan_lp: [Scan::default(); 16],
            scan_h: [Scan::default(); 16],
            scan_v: [Scan::default(); 16],
            model_ac: Model::default(),
            model_lp: Model::default(),
            model_dc: Model::default(),
            cbp_zero: 0,
            cbp_max: 0,
            cbp_model: CbpModel::default(),
            trim: 0,
        };
        c.reset();
        c
    }

    fn reset(&mut self) {
        self.cbpcy.initialized = false;
        self.cbpcy1.initialized = false;
        for a in &mut self.ah {
            a.initialized = false;
        }
        self.adapt_lowpass();
        self.adapt_highpass();
        for i in 0..16 {
            self.scan_lp[i].scan = ZIGZAG_LOWPASS[i];
            self.scan_h[i].scan = DCT_INDEX[0][ZIGZAG_H[i]];
            self.scan_v[i].scan = DCT_INDEX[0][ZIGZAG_V[i]];
        }
        self.model_ac = Model { band: 2, ..Default::default() };
        self.model_lp = Model { band: 1, bits: [4, 4], ..Default::default() };
        self.model_dc = Model { band: 0, bits: [8, 8], ..Default::default() };
        self.cbp_max = 1;
        self.cbp_zero = 1;
        self.cbp_model = CbpModel { count0: [-4, -4], count1: [4, 4], state: [0, 0] };
    }

    pub(super) fn adapt_lowpass(&mut self) {
        for a in &mut self.ah[..CONTEXTX + CTDC] {
            a.adapt();
        }
    }

    pub(super) fn adapt_highpass(&mut self) {
        self.cbpcy.adapt();
        self.cbpcy1.adapt();
        for a in &mut self.ah[CONTEXTX + CTDC..] {
            a.adapt();
        }
    }
}

pub(super) fn update_model(cf: u8, channels: usize, lm: &mut [i32; 2], m: &mut Model) {
    const W0: [i32; 3] = [240, 12, 1];
    const W1: [[i32; 16]; 3] = [
        [0, 240, 120, 80, 60, 48, 40, 34, 30, 27, 24, 22, 20, 18, 17, 16],
        [0, 12, 6, 4, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1],
        [0, 16, 8, 5, 4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1],
    ];
    const W2: [i32; 6] = [120, 37, 2, 120, 18, 1];
    lm[0] *= W0[m.band];
    if cf == YUV_420 {
        lm[1] *= W2[m.band];
    } else if cf == YUV_422 {
        lm[1] *= W2[3 + m.band];
    } else {
        lm[1] *= W1[m.band][channels - 1];
        if m.band == 2 {
            lm[1] >>= 4;
        }
    }
    for j in 0..2 {
        let mut ms = m.state[j];
        let mut delta = (lm[j] - 70) >> 2;
        if delta <= -8 {
            delta += 4;
            delta = delta.max(-16);
            ms += delta;
            if ms < -8 {
                if m.bits[j] == 0 {
                    ms = -8;
                } else {
                    ms = 0;
                    m.bits[j] -= 1;
                }
            }
        } else if delta >= 8 {
            delta -= 4;
            delta = delta.min(15);
            ms += delta;
            if ms > 8 {
                if m.bits[j] >= 15 {
                    m.bits[j] = 15;
                    ms = 8;
                } else {
                    ms = 0;
                    m.bits[j] += 1;
                }
            }
        }
        m.state[j] = ms;
        if cf == Y_ONLY {
            break;
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Pred {
    pub(super) qp_index: i32,
    pub(super) cbp: i32,
    pub(super) dc: i32,
    pub(super) ad: [i32; 6],
}

#[derive(Clone, Default)]
pub(super) struct MbInfo {
    pub(super) block_dc: [[i32; 16]; 16],
    pub(super) orientation: i32,
    pub(super) cbp: [i32; 16],
    pub(super) diff_cbp: [i32; 16],
    pub(super) qi_lp: usize,
    pub(super) qi_hp: usize,
}

/// One image plane being decoded: the colour channels or alpha.
pub(super) struct Plane {
    pub cf: u8,
    pub channels: usize,
    pub scaled: bool,
    subband: u8,
    qp_mode: u32,
    qp_dc: [u8; 16],
    qp_lp: [u8; 16],
    qp_hp: [u8; 16],
    pub overlap: u8,
    pub mb_w: usize,
    pub mb_h: usize,
    frequency: bool,
    pub tile_x: Vec<u32>,
    pub tile_y: Vec<u32>,
    pub(super) tiles: Vec<Tile>,
    pub(super) ctx: Vec<Context>,
    pub(super) pred: Vec<Vec<Pred>>,
    pub(super) pred_prev: Vec<Vec<Pred>>,
    /// Two macroblock rows per channel; `a0` is the half of the earlier row.
    pub buf: Vec<Vec<i32>>,
    pub a0: usize,
    pub(super) mb: MbInfo,
    pub col: usize,
    pub row: usize,
    tile_col: usize,
    tile_row: usize,
    pub(super) ctx_left: bool,
    pub(super) ctx_top: bool,
    pub(super) reset_totals: bool,
    pub(super) reset_ctx: bool,
    pub transform: TransformState,
    pub subversion: u32,
    secondary: bool,
    trim_flag: bool,
}

impl Plane {
    pub(super) fn new(h: &Header, p: &PlaneHeader, secondary: bool) -> Res<Plane> {
        let (mbw, mbh) = h.mb_size();
        let (mb_w, mb_h) = (mbw as usize, mbh as usize);
        let mut cf = p.cf;
        let mut channels = p.channels;
        if secondary {
            cf = Y_ONLY;
            channels = 1;
        }
        if p.subband == 4 {
            return Err(bad("a plane that can't be decoded alone"));
        }
        let buf = (0..channels).map(|ch| vec![0i32; Self::stride_of(cf, ch) * mb_w * 2]).collect();
        let tiles = vec![Tile::default(); h.tile_x.len()];
        let mut plane = Plane {
            cf,
            channels,
            scaled: p.scaled,
            subband: p.subband,
            qp_mode: p.qp_mode,
            qp_dc: p.qp_dc,
            qp_lp: p.qp_lp,
            qp_hp: p.qp_hp,
            overlap: h.overlap,
            mb_w,
            mb_h,
            frequency: h.frequency,
            tile_x: h.tile_x.clone(),
            tile_y: h.tile_y.clone(),
            tiles,
            ctx: (0..h.tile_x.len()).map(|_| Context::new(cf)).collect(),
            pred: vec![vec![Pred::default(); mb_w]; channels],
            pred_prev: vec![vec![Pred::default(); mb_w]; channels],
            buf,
            a0: 0,
            mb: MbInfo::default(),
            col: 0,
            row: 0,
            tile_col: 0,
            tile_row: 0,
            ctx_left: false,
            ctx_top: false,
            reset_totals: false,
            reset_ctx: false,
            transform: TransformState::new(h.hard_tiles),
            subversion: h.subversion,
            secondary,
            trim_flag: h.trim_flexbits,
        };
        plane.init_quant();
        Ok(plane)
    }

    /// Buffer entries per macroblock of channel `ch`.
    pub fn stride_of(cf: u8, ch: usize) -> usize {
        if ch == 0 { 256 } else { chroma_blocks(cf) * 16 }
    }

    pub fn stride(&self, ch: usize) -> usize {
        Self::stride_of(self.cf, ch)
    }

    /// Start of the earlier and the current row halves of channel `ch`.
    pub fn halves(&self, ch: usize) -> (usize, usize) {
        let len = self.stride(ch) * self.mb_w;
        if self.a0 == 0 { (0, len) } else { (len, 0) }
    }

    fn init_quant(&mut self) {
        let n = self.channels;
        let scaled = self.scaled;
        let mut dc = vec![Quant::default(); n];
        let mut lp = vec![Quant::default(); n];
        let mut hp = vec![Quant::default(); n];
        if self.qp_mode & 1 == 0 {
            for (i, q) in dc.iter_mut().enumerate() {
                q.index = self.qp_dc[i];
            }
            format_quant(&mut dc, (self.qp_mode >> 3) & 3, true, scaled);
        }
        if self.subband != SB_DC_ONLY && self.qp_mode & 2 == 0 {
            if self.qp_mode & 0x200 == 0 {
                lp = dc.clone();
            } else {
                for (i, q) in lp.iter_mut().enumerate() {
                    q.index = self.qp_lp[i];
                }
                format_quant(&mut lp, (self.qp_mode >> 5) & 3, true, scaled);
            }
        }
        if self.subband != SB_DC_ONLY && self.subband != SB_NO_HIGHPASS && self.qp_mode & 4 == 0 {
            if self.qp_mode & 0x400 == 0 {
                hp = lp.clone();
            } else {
                for (i, q) in hp.iter_mut().enumerate() {
                    q.index = self.qp_hp[i];
                }
                format_quant(&mut hp, (self.qp_mode >> 7) & 3, false, scaled);
            }
        }
        for t in &mut self.tiles {
            t.dc = dc.clone();
            t.lp = vec![lp.clone()];
            t.hp = vec![hp.clone()];
            t.bits_lp = 0;
            t.bits_hp = 0;
        }
    }

    fn read_tile_dc(&mut self, r: &mut Reader) {
        if self.qp_mode & 1 != 0 {
            let scaled = self.scaled;
            let t = &mut self.tiles[self.tile_col];
            let mode = read_quant(&mut t.dc, r);
            format_quant(&mut t.dc, mode, true, scaled);
        }
    }

    fn read_tile_lp(&mut self, r: &mut Reader) {
        if self.subband != SB_DC_ONLY && self.qp_mode & 2 != 0 {
            let scaled = self.scaled;
            let n = self.channels;
            let t = &mut self.tiles[self.tile_col];
            t.bits_lp = 0;
            if r.get(1) == 1 {
                t.lp = vec![t.dc.clone()];
            } else {
                let count = r.get(4) as usize + 1;
                t.bits_lp = dquant_bits(count);
                t.lp = vec![vec![Quant::default(); n]; count];
                for q in &mut t.lp {
                    let mode = read_quant(q, r);
                    format_quant(q, mode, true, scaled);
                }
            }
        }
    }

    fn read_tile_hp(&mut self, r: &mut Reader) {
        if self.subband != SB_DC_ONLY && self.subband != SB_NO_HIGHPASS && self.qp_mode & 4 != 0 {
            let scaled = self.scaled;
            let n = self.channels;
            let t = &mut self.tiles[self.tile_col];
            t.bits_hp = 0;
            if r.get(1) == 1 {
                t.hp = t.lp.clone();
            } else {
                let count = r.get(4) as usize + 1;
                t.bits_hp = dquant_bits(count);
                t.hp = vec![vec![Quant::default(); n]; count];
                for q in &mut t.hp {
                    let mode = read_quant(q, r);
                    format_quant(q, mode, false, scaled);
                }
            }
        }
    }

    pub(super) fn tile_pos(&mut self, x: usize, y: usize) {
        let nv = self.tile_x.len();
        let nh = self.tile_y.len();
        if x == 0 {
            self.tile_col = 0;
        } else if self.tile_col + 1 < nv && x == self.tile_x[self.tile_col + 1] as usize {
            self.tile_col += 1;
        }
        if y == 0 {
            self.tile_row = 0;
        } else if self.tile_row + 1 < nh && y == self.tile_y[self.tile_row + 1] as usize {
            self.tile_row += 1;
        }
        let tx = self.tile_x[self.tile_col] as usize;
        self.ctx_left = x == tx;
        self.ctx_top = y == self.tile_y[self.tile_row] as usize;
        self.reset_totals = (x - tx) & 15 == 0;
        self.reset_ctx = self.reset_totals;
        if self.tile_col + 1 == nv {
            if x + 1 == self.mb_w {
                self.reset_ctx = true;
            }
        } else if x + 1 == self.tile_x[self.tile_col + 1] as usize {
            self.reset_ctx = true;
        }
    }

    /// No highpass band: the overlap filter then evens out the DC.
    pub fn hp_absent(&self) -> bool {
        self.subband == SB_NO_HIGHPASS || self.subband == SB_DC_ONLY
    }

    /// Highpass step of channel `ch` for the current macroblock.
    pub fn hp_qp(&self, ch: usize) -> i32 {
        self.tiles[self.tile_col].hp[self.mb.qi_hp][ch].qp
    }

    fn band_count(&self) -> usize {
        match self.subband {
            SB_DC_ONLY => 1,
            SB_NO_HIGHPASS => 2,
            SB_NO_FLEXBITS => 3,
            _ => 4,
        }
    }
}

/// The whole codestream being decoded.
pub(super) struct Decoder<'a> {
    pub header: Header,
    pub main: Plane,
    pub alpha: Option<Plane>,
    readers: Vec<Reader<'a>>,
    index: Vec<usize>,
    data_start: usize,
    data: &'a [u8],
}

impl<'a> Decoder<'a> {
    pub fn new(data: &'a [u8]) -> Res<Self> {
        let (header, plane, alpha, at) = read_headers(data)?;
        let main = Plane::new(&header, &plane, false)?;
        let alpha = alpha.map(|a| Plane::new(&header, &a, true)).transpose()?;
        let bands = main.band_count();
        let tiles_v = header.tile_x.len();
        let ios = if !header.index_table {
            0
        } else if !header.frequency {
            tiles_v
        } else {
            tiles_v * bands
        };
        let mut r = Reader::new(data, at);
        let mut index = Vec::new();
        if ios > 0 {
            if r.get(16) != 1 {
                return Err(bad("a broken index table"));
            }
            for _ in 0..ios * header.tile_y.len() {
                index.push(vl_word(&mut r));
            }
        }
        let skip = vl_word(&mut r);
        r.align();
        let data_start = r.byte_pos().saturating_add(skip);
        let mut d = Decoder { header, main, alpha, readers: Vec::new(), index, data_start, data };
        d.readers = vec![Reader::new(data, data_start); ios.max(1)];
        d.set_io(ios, bands);
        Ok(d)
    }

    fn set_io(&mut self, ios: usize, bands: usize) {
        let frequency = self.header.frequency;
        for plane in std::iter::once(&mut self.main).chain(self.alpha.as_mut()) {
            for (i, c) in plane.ctx.iter_mut().enumerate() {
                if ios == 0 {
                    (c.io_dc, c.io_lp, c.io_ac, c.io_fl) = (0, 0, 0, 0);
                } else if !frequency {
                    (c.io_dc, c.io_lp, c.io_ac, c.io_fl) = (i, i, i, i);
                } else {
                    c.io_dc = i * bands;
                    c.io_lp = i * bands + 1.min(bands - 1);
                    c.io_ac = i * bands + 2.min(bands - 1);
                    c.io_fl = i * bands + 3.min(bands - 1);
                }
            }
        }
    }

    /// Decodes every macroblock row, handing each finished one to `out` as
    /// (row, main plane, alpha plane).
    pub fn run(&mut self, mut out: impl FnMut(usize, &Plane, Option<&Plane>) -> Res<()>) -> Res<()> {
        let (mb_w, mb_h) = (self.main.mb_w, self.main.mb_h);
        for row in 0..=mb_h {
            for plane in std::iter::once(&mut self.main).chain(self.alpha.as_mut()) {
                plane.row = row;
                for ch in 0..plane.channels {
                    let (_, a1) = plane.halves(ch);
                    let len = plane.stride(ch) * mb_w;
                    plane.buf[ch][a1..a1 + len].fill(0);
                }
            }
            for col in 0..=mb_w {
                self.macroblock(col, row)?;
            }
            if row > 0 {
                out(row - 1, &self.main, self.alpha.as_ref())?;
            }
            for plane in std::iter::once(&mut self.main).chain(self.alpha.as_mut()) {
                std::mem::swap(&mut plane.pred, &mut plane.pred_prev);
                plane.a0 ^= 1;
            }
            if self.readers.iter().any(|r| r.overrun()) {
                return Err(bad("data cut short"));
            }
        }
        Ok(())
    }

    fn macroblock(&mut self, col: usize, row: usize) -> Res<()> {
        let inside = row < self.main.mb_h && col < self.main.mb_w;
        for second in [false, true] {
            if second && self.alpha.is_none() {
                break;
            }
            {
                let plane = if second { self.alpha.as_mut().unwrap() } else { &mut self.main };
                plane.col = col;
                plane.row = row;
            }
            if inside {
                let mut plane =
                    if second { self.alpha.take().unwrap() } else { std::mem::replace(&mut self.main, placeholder()) };
                let result = self.decode_mb(&mut plane, col, row);
                if second {
                    self.alpha = Some(plane);
                } else {
                    self.main = plane;
                }
                result?;
            }
            let plane = if second { self.alpha.as_mut().unwrap() } else { &mut self.main };
            transform::inverse(plane);
        }
        Ok(())
    }

    fn read_packets(&mut self, plane: &mut Plane) -> Res<()> {
        let bands = plane.band_count();
        let nv = plane.tile_x.len();
        if plane.col == 0 && plane.row == plane.tile_y[plane.tile_row] as usize {
            if plane.secondary {
                for c in &mut plane.ctx {
                    c.reset();
                }
            } else {
                let ios = self.index.len() / plane.tile_y.len().max(1);
                for k in 0..ios {
                    let at = self.index[ios * plane.tile_row + k].saturating_add(self.data_start);
                    self.readers[k] = Reader::new(self.data, at);
                }
                if ios == 0 && plane.tile_row == 0 {
                    self.readers[0] = Reader::new(self.data, self.data_start);
                }
                for k in 0..nv {
                    let trim = plane.trim_flag;
                    if !self.header.frequency {
                        let r = &mut self.readers[if ios == 0 { 0 } else { k }];
                        packet_header(r)?;
                        plane.ctx[k].trim = if trim { r.get(4) as i32 } else { 0 };
                    } else {
                        for band in 0..bands.min(3) {
                            packet_header(&mut self.readers[k * bands + band])?;
                        }
                        if bands > 3 {
                            let r = &mut self.readers[k * bands + 3];
                            let _ = packet_header(r);
                            plane.ctx[k].trim = if trim { r.get(4) as i32 } else { 0 };
                        }
                    }
                    plane.ctx[k].reset();
                }
            }
        }
        if plane.ctx_left && plane.ctx_top && !plane.secondary {
            let c = &plane.ctx[plane.tile_col];
            let (dc, lp, ac) = (c.io_dc, c.io_lp, c.io_ac);
            plane.read_tile_dc(&mut self.readers[dc]);
            if let Some(a) = self.alpha.as_mut() {
                a.tile_col = plane.tile_col;
                a.read_tile_dc(&mut self.readers[dc]);
            }
            if bands > 1 {
                plane.read_tile_lp(&mut self.readers[lp]);
                if let Some(a) = self.alpha.as_mut() {
                    a.read_tile_lp(&mut self.readers[lp]);
                }
            }
            if bands > 2 {
                plane.read_tile_hp(&mut self.readers[ac]);
                if let Some(a) = self.alpha.as_mut() {
                    a.read_tile_hp(&mut self.readers[ac]);
                }
            }
        }
        Ok(())
    }

    fn decode_mb(&mut self, p: &mut Plane, col: usize, row: usize) -> Res<()> {
        p.tile_pos(col, row);
        self.read_packets(p)?;
        let c = p.tile_col;
        let mut ctx = std::mem::replace(&mut p.ctx[c], Context::placeholder());
        let result = (|| {
            let io = ctx.io_dc;
            decode_dc(p, &mut ctx, &mut self.readers[io])?;
            if p.subband != SB_DC_ONLY {
                let io = ctx.io_lp;
                decode_lp(p, &mut ctx, &mut self.readers[io]);
            }
            pred_dcac(p);
            dequantize(p);
            if p.subband == 0 || p.subband == SB_NO_FLEXBITS {
                decode_hp(p, &mut ctx, &mut self.readers)?;
                pred_ac(p);
            }
            update_pred(p);
            Ok(())
        })();
        p.ctx[c] = ctx;
        result
    }
}

fn placeholder() -> Plane {
    Plane {
        cf: 0,
        channels: 0,
        scaled: false,
        subband: 0,
        qp_mode: 0,
        qp_dc: [0; 16],
        qp_lp: [0; 16],
        qp_hp: [0; 16],
        overlap: 0,
        mb_w: 0,
        mb_h: 0,
        frequency: false,
        tile_x: Vec::new(),
        tile_y: Vec::new(),
        tiles: Vec::new(),
        ctx: Vec::new(),
        pred: Vec::new(),
        pred_prev: Vec::new(),
        buf: Vec::new(),
        a0: 0,
        mb: MbInfo::default(),
        col: 0,
        row: 0,
        tile_col: 0,
        tile_row: 0,
        ctx_left: false,
        ctx_top: false,
        reset_totals: false,
        reset_ctx: false,
        transform: TransformState::default(),
        subversion: 0,
        secondary: false,
        trim_flag: false,
    }
}

fn packet_header(r: &mut Reader) -> Res<()> {
    if r.get(8) != 0 || r.get(8) != 0 || r.get(8) != 1 {
        return Err(bad("a missing packet start"));
    }
    r.get(8);
    Ok(())
}

fn qp_index(r: &mut Reader, bits: u32) -> usize {
    if r.get(1) == 0 {
        return 0;
    }
    r.get(bits) as usize + 1
}

fn abs_level(a: &mut Adaptive, r: &mut Reader) -> i32 {
    const REMAP: [i32; 6] = [2, 3, 4, 6, 10, 14];
    const FIXED: [u32; 6] = [0, 0, 1, 2, 2, 2];
    let index = a.decode(r);
    a.count(index);
    if index < 2 {
        index as i32 + 2
    } else if index < 6 {
        REMAP[index] + r.get(FIXED[index]) as i32
    } else {
        let mut fixed = r.get(4) + 4;
        if fixed == 19 {
            fixed += r.get(2);
            if fixed == 22 {
                fixed += r.get(3);
            }
        }
        let fixed = fixed.min(30);
        2 + (1 << fixed) + r.get(fixed) as i32
    }
}

fn significant_run(max_run: i32, a: &Adaptive, r: &mut Reader) -> i32 {
    const REMAP: [i32; 15] = [1, 2, 3, 5, 7, 1, 2, 3, 5, 7, 1, 2, 3, 4, 5];
    if max_run < 5 {
        if max_run == 1 || r.bit() == 1 {
            return 1;
        }
        if max_run == 2 || r.bit() == 1 {
            return 2;
        }
        if max_run == 3 || r.bit() == 1 {
            return 3;
        }
        return 4;
    }
    let bin = RUN_BIN[max_run.clamp(0, 14) as usize];
    let index = (a.decode(r) as i32 + bin * 5).clamp(0, 14) as usize;
    REMAP[index] + r.get(RUN_FIXED[index]) as i32
}

fn decode_index(loc: i32, a: &mut Adaptive, r: &mut Reader) -> usize {
    if loc < 15 {
        let index = a.decode(r);
        a.count_both(index);
        index
    } else if loc == 15 {
        if r.bit() == 0 {
            0
        } else if r.bit() == 0 {
            2
        } else {
            1 + 2 * r.bit() as usize
        }
    } else {
        r.bit() as usize
    }
}

/// A run-length coded lowpass block: pairs of (run, level) in `coef`.
fn decode_block(
    chroma: bool,
    coef: &mut [i32; 32],
    ah: &mut [Adaptive],
    offset: usize,
    r: &mut Reader,
    mut loc: i32,
) -> usize {
    let first = offset + chroma as usize * 3;
    let index = ah[first].decode(r);
    ah[first].count_both(index);
    let sr = index & 1;
    let mut srn = index >> 2;
    let mut cont = sr & srn;
    let sign = r.sign();
    coef[1] = if index & 2 != 0 { (abs_level(&mut ah[6 + offset + cont], r) ^ sign) - sign } else { 1 | sign };
    coef[0] = 0;
    if sr == 0 {
        coef[0] = significant_run(15 - loc, &ah[0], r);
    }
    loc += coef[0] + 1;
    let mut n = 1;
    while srn != 0 {
        if n >= 16 {
            break;
        }
        let sr = srn & 1;
        coef[n * 2] = 0;
        if sr == 0 {
            coef[n * 2] = significant_run(15 - loc, &ah[0], r);
        }
        loc += coef[n * 2] + 1;
        let index = decode_index(loc, &mut ah[first + cont + 1], r);
        srn = index >> 1;
        cont &= srn;
        let sign = r.sign();
        coef[n * 2 + 1] = if index & 1 != 0 { (abs_level(&mut ah[6 + offset + cont], r) ^ sign) - sign } else { 1 | sign };
        n += 1;
    }
    n
}

/// A highpass block straight into its coefficients, through the adaptive
/// scan order.
fn decode_block_hp(
    chroma: bool,
    ah: &mut [Adaptive],
    r: &mut Reader,
    qp: i32,
    coef: &mut [i32],
    scan: &mut [Scan; 16],
) -> usize {
    let offset = CTDC + CONTEXTX;
    let first = offset + chroma as usize * 3;
    let mut loc: i32 = 1;
    let index = ah[first].decode(r);
    ah[first].count_both(index);
    let sr = index & 1;
    let mut srn = index >> 2;
    let mut cont = sr & srn;
    let sign = r.sign();
    let mut level = (qp ^ sign) - sign;
    if index & 2 != 0 {
        level = level.wrapping_mul(abs_level(&mut ah[6 + offset + cont], r));
    }
    if sr == 0 {
        loc += significant_run(15 - loc, &ah[0], r);
    }
    loc &= 15;
    let mut put = |loc: usize, level: i32, scan: &mut [Scan; 16]| {
        coef[scan[loc].scan] = level;
        scan[loc].total += 1;
        if loc > 0 && scan[loc].total > scan[loc - 1].total {
            scan.swap(loc, loc - 1);
        }
    };
    put(loc as usize, level, scan);
    loc = (loc + 1) & 15;
    let mut n = 1;
    while srn != 0 {
        let sr = srn & 1;
        if sr == 0 {
            loc += significant_run(15 - loc, &ah[0], r);
            if loc >= 16 {
                return 16;
            }
        }
        let index = decode_index(loc + 1, &mut ah[first + cont + 1], r);
        srn = index >> 1;
        cont &= srn;
        let sign = r.sign();
        let mut level = (qp ^ sign) - sign;
        if index & 1 != 0 {
            level = level.wrapping_mul(abs_level(&mut ah[6 + offset + cont], r));
        }
        put(loc as usize, level, scan);
        loc = (loc + 1) & 15;
        n += 1;
    }
    n
}

#[allow(clippy::too_many_arguments)]
fn decode_block_adaptive(
    no_skip: bool,
    chroma: bool,
    ah: &mut [Adaptive],
    readers: &mut [Reader],
    io: usize,
    io_fl: usize,
    coef: &mut [i32],
    scan: &mut [Scan; 16],
    model_bits: i32,
    trim: i32,
    qp: i32,
    skip_flex: bool,
) -> usize {
    let mut flex = model_bits - trim;
    if flex < 0 || skip_flex {
        flex = 0;
    }
    let mut n = 0;
    if no_skip {
        n = decode_block_hp(chroma, ah, &mut readers[io], qp.wrapping_shl(model_bits as u32), coef, scan);
    }
    if flex > 0 {
        let r = &mut readers[io_fl];
        let flex = flex as u32;
        let step = if qp + trim == 1 { 1 } else { qp.wrapping_shl(trim as u32) };
        for &k in &DCT_INDEX[0][1..] {
            let v = coef[k];
            if v < 0 {
                coef[k] = v.wrapping_sub(step.wrapping_mul(r.get(flex) as i32));
            } else if v > 0 {
                coef[k] = v.wrapping_add(step.wrapping_mul(r.get(flex) as i32));
            } else {
                coef[k] = step.wrapping_mul(r.get_signed(flex));
            }
        }
    }
    n
}

fn decode_dc(p: &mut Plane, ctx: &mut Context, r: &mut Reader) -> Res<()> {
    let cf = p.cf;
    let channels = p.channels;
    let tile = &p.tiles[p.tile_col];
    for d in p.mb.block_dc.iter_mut().take(channels) {
        *d = [0; 16];
    }
    p.mb.qi_lp = 0;
    p.mb.qi_hp = 0;
    if !p.frequency && p.subband != SB_DC_ONLY {
        if tile.bits_lp > 0 {
            p.mb.qi_lp = qp_index(r, tile.bits_lp);
        }
        if p.subband != SB_NO_HIGHPASS && tile.bits_hp > 0 {
            p.mb.qi_hp = qp_index(r, tile.bits_hp);
        }
    }
    if tile.bits_hp == 0 && tile.hp.len() > 1 {
        p.mb.qi_hp = p.mb.qi_lp;
    }
    if p.mb.qi_lp >= tile.lp.len() || p.mb.qi_hp >= tile.hp.len() {
        return Err(bad("a quantizer index out of range"));
    }
    let mut lm = [0i32; 2];
    let mut model_bits = ctx.model_dc.bits[0];
    if cf == Y_ONLY || cf == CMYK || cf == NCOMPONENT {
        let mut at = 0;
        for dc in p.mb.block_dc.iter_mut().take(channels) {
            let mut q = 0;
            if r.bit() == 1 {
                q = abs_level(&mut ctx.ah[3], r) - 1;
                lm[at] += 1;
            }
            if model_bits > 0 {
                q = (q << model_bits) | r.get(model_bits as u32) as i32;
            }
            if q != 0 && r.bit() == 1 {
                q = -q;
            }
            dc[0] = q;
            at = 1;
            model_bits = ctx.model_dc.bits[1];
        }
    } else {
        let index = ctx.ah[2].decode(r);
        let mut y = (index >> 2) as i32;
        let mut u = ((index >> 1) & 1) as i32;
        let mut v = (index & 1) as i32;
        if y != 0 {
            y = abs_level(&mut ctx.ah[3], r) - 1;
            lm[0] += 1;
        }
        if model_bits > 0 {
            y = (y << model_bits) | r.get(model_bits as u32) as i32;
        }
        if y != 0 && r.bit() == 1 {
            y = -y;
        }
        p.mb.block_dc[0][0] = y;
        model_bits = ctx.model_dc.bits[1];
        for (q, ch) in [(&mut u, 1), (&mut v, 2)] {
            if *q != 0 {
                *q = abs_level(&mut ctx.ah[4], r) - 1;
                lm[1] += 1;
            }
            if model_bits > 0 {
                *q = (*q << model_bits) | r.get(model_bits as u32) as i32;
            }
            if *q != 0 && r.bit() == 1 {
                *q = -*q;
            }
            p.mb.block_dc[ch][0] = *q;
        }
    }
    update_model(cf, channels, &mut lm, &mut ctx.model_dc);
    if p.subband == SB_DC_ONLY && p.reset_ctx {
        for a in &mut ctx.ah[2..5] {
            a.adapt();
        }
    }
    Ok(())
}

fn get_bits(r: &mut Reader, n: i32) -> i32 {
    r.get(n as u32) as i32
}

fn decode_lp(p: &mut Plane, ctx: &mut Context, r: &mut Reader) {
    let cf = p.cf;
    let channels = p.channels;
    let full_planes = if cf == YUV_420 || cf == YUV_422 { 2 } else { channels };
    let tile = &p.tiles[p.tile_col];
    if p.frequency && tile.bits_lp > 0 {
        p.mb.qi_lp = qp_index(r, tile.bits_lp);
    }
    if p.reset_totals {
        ctx.scan_lp[0].total = MAXTOTAL;
        for (k, s) in ctx.scan_lp.iter_mut().enumerate().skip(1) {
            s.total = 32 - 2 * (k as u32 - 1);
        }
    }
    let mut cbp: usize = 0;
    if cf == YUV_420 || cf == YUV_422 || cf == YUV_444 {
        let (mut cm, mut cz) = (ctx.cbp_max, ctx.cbp_zero);
        let max = full_planes * 4 - 5;
        if cz <= 0 || cm < 0 {
            cbp = 0;
            if r.bit() == 1 {
                cbp = 1;
                let k = r.get(full_planes as u32 - 1) as usize;
                if k != 0 {
                    cbp = k * 2 + r.get(1) as usize;
                }
            }
            if cm < cz {
                cbp = max - cbp;
            }
        } else {
            cbp = r.get(full_planes as u32) as usize;
        }
        cm += 1 - 4 * (cbp == max) as i32;
        cz += 1 - 4 * (cbp == 0) as i32;
        ctx.cbp_max = cm.clamp(-8, 7);
        ctx.cbp_zero = cz.clamp(-8, 7);
    } else {
        for ch in 0..channels {
            cbp |= (r.get(1) as usize) << ch;
        }
    }
    let mut model_bits = ctx.model_lp.bits[0];
    let mut lm = [0i32; 2];
    let mut at = 0;
    let mut coef = [0i32; 32];
    for ch in 0..full_planes {
        if cbp & 1 != 0 {
            let loc = 1 + 9 * (cf == YUV_420 && ch == 1) as i32 + (cf == YUV_422 && ch == 1) as i32;
            let n = decode_block(ch > 0, &mut coef, &mut ctx.ah, CTDC, r, loc);
            lm[at] += n as i32;
            if (cf == YUV_420 || cf == YUV_422) && ch > 0 {
                const REMAP: [usize; 7] = [4, 1, 2, 3, 5, 6, 7];
                let remap = &REMAP[(cf == YUV_420) as usize..];
                let count = if cf == YUV_420 { 6 } else { 14 };
                let mut temp = [0i32; 16];
                let mut index = 0usize;
                for k in 0..n {
                    index = index.wrapping_add(coef[k * 2] as usize);
                    temp[index & 15] = coef[k * 2 + 1];
                    index = index.wrapping_add(1);
                }
                for k in 0..count {
                    p.mb.block_dc[(k & 1) + 1][remap[k >> 1]] = temp[k];
                }
            } else {
                let mut index = 1usize;
                for k in 0..n {
                    index = index.wrapping_add(coef[k * 2] as usize);
                    if index >= 16 {
                        break;
                    }
                    let s = &mut ctx.scan_lp;
                    p.mb.block_dc[ch][s[index].scan] = coef[k * 2 + 1];
                    s[index].total += 1;
                    if s[index].total > s[index - 1].total {
                        s.swap(index, index - 1);
                    }
                    index += 1;
                }
            }
        }
        if model_bits > 0 {
            if (cf == YUV_420 || cf == YUV_422) && ch > 0 {
                for k in 1..(if cf == YUV_420 { 4 } else { 8 }) {
                    for block in &mut p.mb.block_dc[1..3] {
                        let v = &mut block[k];
                        if *v > 0 {
                            *v = (*v << model_bits) + get_bits(r, model_bits);
                        } else if *v < 0 {
                            *v = (*v << model_bits) - get_bits(r, model_bits);
                        } else {
                            *v = get_bits(r, model_bits);
                            if *v != 0 && r.bit() == 1 {
                                *v = -*v;
                            }
                        }
                    }
                }
            } else {
                for v in &mut p.mb.block_dc[ch][1..16] {
                    if *v > 0 {
                        *v = (*v << model_bits) + get_bits(r, model_bits);
                    } else if *v < 0 {
                        *v = (*v << model_bits) - get_bits(r, model_bits);
                    } else {
                        *v = r.get_signed(model_bits as u32);
                    }
                }
            }
        }
        at = 1;
        model_bits = ctx.model_lp.bits[1];
        cbp >>= 1;
    }
    update_model(cf, channels, &mut lm, &mut ctx.model_lp);
    if p.reset_ctx {
        ctx.adapt_lowpass();
    }
}

pub(super) fn dc_pred_mode(p: &Plane) -> (i32, i32) {
    let x = p.col;
    let dc_mode = if p.ctx_left && p.ctx_top {
        3
    } else if p.ctx_left {
        1
    } else if p.ctx_top {
        0
    } else {
        let dc = |row: &[Pred], x: usize| row[x].dc as i64;
        let (il, it, itl) = (dc(&p.pred[0], x - 1), dc(&p.pred_prev[0], x), dc(&p.pred_prev[0], x - 1));
        let (h, v);
        if p.cf == Y_ONLY || p.cf == NCOMPONENT {
            h = (itl - il).abs();
            v = (itl - it).abs();
        } else {
            let scale = if p.cf == YUV_420 { 8 } else if p.cf == YUV_422 { 4 } else { 2 };
            let (tu, lu, tlu) = (dc(&p.pred_prev[1], x), dc(&p.pred[1], x - 1), dc(&p.pred_prev[1], x - 1));
            let (tv, lv, tlv) = (dc(&p.pred_prev[2], x), dc(&p.pred[2], x - 1), dc(&p.pred_prev[2], x - 1));
            h = (itl - il).abs() * scale + (tlu - lu).abs() + (tlv - lv).abs();
            v = (itl - it).abs() * scale + (tlu - tu).abs() + (tlv - tv).abs();
        }
        if h * 4 < v { 1 } else if v * 4 < h { 0 } else { 2 }
    };
    let mut ad_mode = 2;
    if dc_mode == 1 && p.mb.qi_lp as i32 == p.pred_prev[0][x].qp_index {
        ad_mode = 1;
    }
    if dc_mode == 0 && p.mb.qi_lp as i32 == p.pred[0][x - 1].qp_index {
        ad_mode = 0;
    }
    (dc_mode, ad_mode)
}

pub(super) fn ac_pred_mode(mb: &MbInfo, cf: u8) -> i32 {
    let abs = |v: i32| (v as i64).abs();
    let c = &mb.block_dc[0];
    let mut h = abs(c[1]) + abs(c[2]) + abs(c[3]);
    let mut v = abs(c[4]) + abs(c[8]) + abs(c[12]);
    if cf != Y_ONLY && cf != NCOMPONENT {
        let (u, w) = (&mb.block_dc[1], &mb.block_dc[2]);
        h += abs(u[1]) + abs(w[1]);
        if cf == YUV_420 {
            v += abs(u[2]) + abs(w[2]);
        } else if cf == YUV_422 {
            v += abs(u[2]) + abs(w[2]) + abs(u[6]) + abs(w[6]);
            h += abs(u[5]) + abs(w[5]);
        } else {
            v += abs(u[4]) + abs(w[4]);
        }
    }
    if h * 4 < v { 1 } else if v * 4 < h { 0 } else { 2 }
}

fn pred_dcac(p: &mut Plane) {
    let cf = p.cf;
    let planes = if cf == YUV_420 || cf == YUV_422 { 1 } else { p.channels };
    let x = p.col;
    let (dc_mode, ad_mode) = dc_pred_mode(p);
    let mean = |a: i32, b: i32, round: i64| ((a as i64 + b as i64 + round) >> 1) as i32;
    for ch in 0..planes {
        let org = &mut p.mb.block_dc[ch];
        match dc_mode {
            1 => org[0] = org[0].wrapping_add(p.pred_prev[ch][x].dc),
            0 => org[0] = org[0].wrapping_add(p.pred[ch][x - 1].dc),
            2 => org[0] = org[0].wrapping_add(mean(p.pred[ch][x - 1].dc, p.pred_prev[ch][x].dc, 0)),
            _ => {}
        }
        if ad_mode == 1 {
            let r = p.pred_prev[ch][x].ad;
            org[4] = org[4].wrapping_add(r[3]);
            org[8] = org[8].wrapping_add(r[4]);
            org[12] = org[12].wrapping_add(r[5]);
        } else if ad_mode == 0 {
            let r = p.pred[ch][x - 1].ad;
            org[1] = org[1].wrapping_add(r[0]);
            org[2] = org[2].wrapping_add(r[1]);
            org[3] = org[3].wrapping_add(r[2]);
        }
    }
    if cf == YUV_420 || cf == YUV_422 {
        for ch in 1..3 {
            let org = &mut p.mb.block_dc[ch];
            match dc_mode {
                1 => org[0] = org[0].wrapping_add(p.pred_prev[ch][x].dc),
                0 => org[0] = org[0].wrapping_add(p.pred[ch][x - 1].dc),
                2 => org[0] = org[0].wrapping_add(mean(p.pred[ch][x - 1].dc, p.pred_prev[ch][x].dc, 1)),
                _ => {}
            }
            if cf == YUV_420 {
                if ad_mode == 1 {
                    org[2] = org[2].wrapping_add(p.pred_prev[ch][x].ad[1]);
                } else if ad_mode == 0 {
                    org[1] = org[1].wrapping_add(p.pred[ch][x - 1].ad[0]);
                }
            } else if ad_mode == 1 {
                org[4] = org[4].wrapping_add(p.pred_prev[ch][x].ad[4]);
                org[2] = org[2].wrapping_add(p.pred_prev[ch][x].ad[3]);
                org[6] = org[6].wrapping_add(org[2]);
            } else if ad_mode == 0 {
                org[4] = org[4].wrapping_add(p.pred[ch][x - 1].ad[4]);
                org[1] = org[1].wrapping_add(p.pred[ch][x - 1].ad[0]);
                org[5] = org[5].wrapping_add(p.pred[ch][x - 1].ad[2]);
            } else if dc_mode == 1 {
                org[6] = org[6].wrapping_add(org[2]);
            }
        }
    }
    p.mb.orientation = 2 - ac_pred_mode(&p.mb, cf);
}

fn dequantize(p: &mut Plane) {
    let cf = p.cf;
    let tile = &p.tiles[p.tile_col];
    for ch in 0..p.channels {
        let (_, cur) = p.halves(ch);
        let base = cur + p.col * p.stride(ch);
        let buf = &mut p.buf[ch];
        let dc = &p.mb.block_dc[ch];
        buf[base] = dc[0].wrapping_mul(tile.dc[ch].qp);
        if p.subband != SB_DC_ONLY {
            let qp = tile.lp[p.mb.qi_lp][ch].qp;
            if ch == 0 || (cf != YUV_422 && cf != YUV_420) {
                for i in 1..16 {
                    buf[base + DCT_INDEX[1][i]] = dc[i].wrapping_mul(qp);
                }
            } else if cf == YUV_422 {
                for (i, o) in [64, 16, 80, 32, 96, 48, 112].into_iter().enumerate() {
                    buf[base + o] = dc[i + 1].wrapping_mul(qp);
                }
            } else {
                for (i, o) in [32, 16, 48].into_iter().enumerate() {
                    buf[base + o] = dc[i + 1].wrapping_mul(qp);
                }
            }
        }
    }
}

pub(super) fn num_ones(i: i32) -> i32 {
    (i & 0xffff).count_ones() as i32
}

fn saturate(x: &mut i32) {
    if (*x + 16) as u32 >= 32 {
        *x = if *x < 0 { -16 } else { 15 };
    }
}

pub(super) fn cbp_state(m: &mut CbpModel, c: usize, n: i32) {
    m.count0[c] += n - 3;
    saturate(&mut m.count0[c]);
    m.count1[c] += 16 - n - 3;
    saturate(&mut m.count1[c]);
    m.state[c] = if m.count0[c] < 0 {
        if m.count0[c] < m.count1[c] { 1 } else { 2 }
    } else if m.count1[c] < 0 {
        2
    } else {
        0
    };
}

fn pred_cbp_c(p: &Plane, mut cbp: i32, c: usize, m: &mut CbpModel) -> i32 {
    let c1 = (c > 0) as usize;
    let x = p.col;
    if m.state[c1] == 0 {
        if p.ctx_left {
            if p.ctx_top {
                cbp ^= 1;
            } else {
                cbp ^= (p.pred_prev[c][x].cbp >> 10) & 1;
            }
        } else {
            cbp ^= (p.pred[c][x - 1].cbp >> 5) & 1;
        }
        cbp ^= 0x02 & (cbp << 1);
        cbp ^= 0x10 & (cbp << 3);
        cbp ^= 0x20 & (cbp << 1);
        cbp ^= (cbp & 0x33) << 2;
        cbp ^= (cbp & 0xcc) << 6;
        cbp ^= (cbp & 0x3300) << 2;
    } else if m.state[c1] == 2 {
        cbp ^= 0xffff;
    }
    cbp_state(m, c1, num_ones(cbp));
    cbp
}

fn pred_cbp_420(p: &Plane, mut cbp: i32, c: usize, m: &mut CbpModel) -> i32 {
    let x = p.col;
    if m.state[1] == 0 {
        if p.ctx_left {
            if p.ctx_top {
                cbp ^= 1;
            } else {
                cbp ^= (p.pred_prev[c][x].cbp >> 2) & 1;
            }
        } else {
            cbp ^= (p.pred[c][x - 1].cbp >> 1) & 1;
        }
        cbp ^= 0x02 & (cbp << 1);
        cbp ^= (cbp & 0x3) << 2;
    } else if m.state[1] == 2 {
        cbp ^= 0xf;
    }
    cbp_state(m, 1, num_ones(cbp) * 4);
    cbp
}

fn pred_cbp_422(p: &Plane, mut cbp: i32, c: usize, m: &mut CbpModel) -> i32 {
    let x = p.col;
    if m.state[1] == 0 {
        if p.ctx_left {
            if p.ctx_top {
                cbp ^= 1;
            } else {
                cbp ^= (p.pred_prev[c][x].cbp >> 6) & 1;
            }
        } else {
            cbp ^= (p.pred[c][x - 1].cbp >> 1) & 1;
        }
        cbp ^= (cbp & 0x1) << 1;
        cbp ^= (cbp & 0x3) << 2;
        cbp ^= (cbp & 0xc) << 2;
        cbp ^= (cbp & 0x30) << 2;
    } else if m.state[1] == 2 {
        cbp ^= 0xff;
    }
    cbp_state(m, 1, num_ones(cbp) * 2);
    cbp
}

fn decode_cbp(p: &mut Plane, ctx: &mut Context, r: &mut Reader) {
    let cf = p.cf;
    let channels = if cf == NCOMPONENT || cf == CMYK { p.channels } else { 1 };
    let four = |code: usize, r: &mut Reader| -> i32 {
        match code {
            0 => 1 << r.get(2),
            1 => {
                let c = r.get(2);
                if c == 0 {
                    3
                } else if c == 1 {
                    5
                } else {
                    const TAB: [i32; 4] = [6, 9, 10, 12];
                    TAB[(c * 2 + r.get(1) - 4) as usize]
                }
            }
            2 => 0xf ^ (1 << r.get(2)),
            _ => 0xf,
        }
    };
    for i in 0..channels {
        let (mut cy, mut cu, mut cv) = (0i32, 0i32, 0i32);
        let sym = ctx.cbpcy1.decode(r);
        ctx.cbpcy1.count(sym);
        let mut num = match sym {
            2 => {
                let c = r.get(2);
                if c == 0 {
                    3
                } else if c == 1 {
                    5
                } else {
                    const TAB: [i32; 4] = [6, 9, 10, 12];
                    TAB[(c * 2 + r.get(1) - 4) as usize]
                }
            }
            1 => 1 << r.get(2),
            3 => 0xf ^ (1 << r.get(2)),
            4 => 0xf,
            _ => 0,
        };
        if sym == 0 {
            num = 0;
        }
        for block in 0..4u32 {
            if num & (1 << block) == 0 {
                continue;
            }
            const FLC0: [u32; 6] = [0, 2, 1, 2, 2, 0];
            const OFF0: [usize; 6] = [0, 4, 2, 8, 12, 1];
            const OUT0: [i32; 16] = [0, 15, 3, 12, 1, 2, 4, 8, 5, 6, 9, 10, 7, 11, 13, 14];
            let s = ctx.cbpcy.decode(r);
            ctx.cbpcy.count(s);
            let mut val = s + 1;
            let mut bcbp = 0i32;
            if val >= 6 {
                bcbp = if r.bit() == 1 {
                    0x10
                } else if r.bit() == 1 {
                    0x20
                } else {
                    0x30
                };
                if val == 9 {
                    if r.bit() == 1 {
                    } else if r.bit() == 1 {
                        val = 10;
                    } else {
                        val = 11;
                    }
                }
                val -= 6;
            }
            let val = val.min(5);
            let mut code = OFF0[val];
            if FLC0[val] > 0 {
                code += r.get(FLC0[val]) as usize;
            }
            bcbp += OUT0[code & 15];
            match cf {
                YUV_444 => {
                    cy |= (bcbp & 0xf) << (block * 4);
                    for k in 0..2 {
                        if (bcbp >> (k + 4)) & 1 != 0 {
                            let c = ctx.ah[1].decode(r);
                            let code = four(c, r);
                            if k == 0 {
                                cu |= code << (block * 4);
                            } else {
                                cv |= code << (block * 4);
                            }
                        }
                    }
                }
                YUV_420 => {
                    cy |= (bcbp & 0xf) << (block * 4);
                    cu |= ((bcbp >> 4) & 1) << block;
                    cv |= ((bcbp >> 5) & 1) << block;
                }
                YUV_422 => {
                    cy |= (bcbp & 0xf) << (block * 4);
                    const SHIFT: [i32; 4] = [0, 1, 4, 5];
                    for k in 0..2 {
                        if (bcbp >> (k + 4)) & 1 != 0 {
                            let mut code = 5;
                            if r.bit() == 1 {
                                code = 1;
                            } else if r.bit() == 1 {
                                code = 4;
                            }
                            code <<= SHIFT[block as usize];
                            if k == 0 {
                                cu |= code;
                            } else {
                                cv |= code;
                            }
                        }
                    }
                }
                _ => cy |= bcbp << (block * 4),
            }
        }
        p.mb.diff_cbp[i] = cy;
        if cf == YUV_420 || cf == YUV_444 || cf == YUV_422 {
            p.mb.diff_cbp[1] = cu;
            p.mb.diff_cbp[2] = cv;
        }
    }
}

fn pred_cbp(p: &mut Plane, ctx: &mut Context) {
    let cf = p.cf;
    let planes = if cf == YUV_420 || cf == YUV_422 { 1 } else { p.channels };
    let x = p.col;
    let mut m = ctx.cbp_model;
    for i in 0..planes {
        let c = pred_cbp_c(p, p.mb.diff_cbp[i], i, &mut m);
        p.mb.cbp[i] = c;
        p.pred[i][x].cbp = c;
    }
    if cf == YUV_422 || cf == YUV_420 {
        for i in 1..3 {
            let diff = p.mb.diff_cbp[i];
            let c = if cf == YUV_422 { pred_cbp_422(p, diff, i, &mut m) } else { pred_cbp_420(p, diff, i, &mut m) };
            p.mb.cbp[i] = c;
            p.pred[i][x].cbp = c;
        }
    }
    ctx.cbp_model = m;
}

fn decode_hp(p: &mut Plane, ctx: &mut Context, readers: &mut [Reader]) -> Res<()> {
    if p.reset_totals {
        ctx.scan_h[0].total = MAXTOTAL;
        ctx.scan_v[0].total = MAXTOTAL;
        for k in 1..16 {
            let w = 32 - 2 * (k as u32 - 1);
            ctx.scan_h[k].total = w;
            ctx.scan_v[k].total = w;
        }
    }
    let tile = &p.tiles[p.tile_col];
    if p.frequency && tile.bits_hp > 0 {
        p.mb.qi_hp = qp_index(&mut readers[ctx.io_ac], tile.bits_hp);
        if p.mb.qi_hp >= tile.hp.len() {
            return Err(bad("a quantizer index out of range"));
        }
    } else if tile.bits_hp == 0 && tile.hp.len() > 1 {
        p.mb.qi_hp = p.mb.qi_lp;
    }
    decode_cbp(p, ctx, &mut readers[ctx.io_ac]);
    pred_cbp(p, ctx);
    decode_coeffs(p, ctx, readers)?;
    if p.reset_ctx {
        ctx.adapt_highpass();
    }
    Ok(())
}

fn decode_coeffs(p: &mut Plane, ctx: &mut Context, readers: &mut [Reader]) -> Res<()> {
    let cf = p.cf;
    let channels = p.channels;
    let planes = if cf == YUV_420 || cf == YUV_422 { 1 } else { channels };
    let mut model_bits = ctx.model_ac.bits[0];
    let mut lm = [0i32; 2];
    let mut at = 0;
    let vertical = p.mb.orientation == 1;
    let mut chroma = false;
    let (cu, cv) = (p.mb.cbp[1], p.mb.cbp[2]);
    let mut cy = p.mb.cbp[0];
    let mut blocks = 4;
    if cf == YUV_420 {
        blocks = 6;
        cy += (cu << 16) + (cv << 20);
    } else if cf == YUV_422 {
        blocks = 8;
        cy += (cu << 16) + (cv << 24);
    }
    let skip_flex = p.subband == SB_NO_FLEXBITS;
    let trim = ctx.trim;
    let tile = &p.tiles[p.tile_col];
    let qi = p.mb.qi_hp;
    for i in 0..planes {
        let mut index = 0usize;
        for block in 0..blocks {
            let qch = if planes > 1 {
                i
            } else if block > 3 {
                if cf == YUV_420 { block - 3 } else { block / 2 - 1 }
            } else {
                0
            };
            let qp = tile.hp[qi][qch].qp;
            for sub in 0..4 {
                let (ch, off) = if block >= 4 {
                    if cf == YUV_420 {
                        (block - 3, BLK_OFFSET_UV[sub])
                    } else {
                        (1 + (1 & (block >> 1)), (block & 1) * 32 + BLK_OFFSET_UV_422[sub])
                    }
                } else {
                    (i, BLK_OFFSET[index & 15])
                };
                let (_, cur) = p.halves(ch);
                let base = cur + p.col * p.stride(ch) + off;
                let coef = &mut p.buf[ch][base..base + 16];
                let scan = if vertical { &mut ctx.scan_v } else { &mut ctx.scan_h };
                let n = decode_block_adaptive(
                    cy & 1 != 0,
                    chroma,
                    &mut ctx.ah,
                    readers,
                    ctx.io_ac,
                    ctx.io_fl,
                    coef,
                    scan,
                    model_bits,
                    trim,
                    qp,
                    skip_flex,
                );
                if n > 16 {
                    return Err(bad("too many coefficients"));
                }
                lm[at] += n as i32;
                index += 1;
                cy >>= 1;
            }
            if block == 3 {
                model_bits = ctx.model_ac.bits[1];
                at = 1;
                chroma = true;
            }
        }
        cy = p.mb.cbp[(i + 1) & 15];
    }
    update_model(cf, channels, &mut lm, &mut ctx.model_ac);
    Ok(())
}

fn pred_ac(p: &mut Plane) {
    let cf = p.cf;
    let planes = if cf == YUV_420 || cf == YUV_422 { 1 } else { p.channels };
    let mode = 2 - p.mb.orientation;
    let add = |buf: &mut [i32], org: usize, rf: usize, idx: [usize; 3]| {
        for k in idx {
            buf[org + k] = buf[org + k].wrapping_add(buf[rf + k]);
        }
    };
    for ch in 0..planes {
        let (_, cur) = p.halves(ch);
        let base = cur + p.col * p.stride(ch);
        let buf = &mut p.buf[ch];
        if mode == 1 {
            for b in [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15] {
                let org = base + 16 * b;
                add(buf, org, org - 16, [2, 10, 9]);
            }
        } else if mode == 0 {
            for j in (64..256).step_by(16) {
                add(buf, base + j, base + j - 64, [1, 5, 6]);
            }
        }
    }
    if cf == YUV_420 {
        for ch in 1..3 {
            let (_, cur) = p.halves(ch);
            let base = cur + p.col * p.stride(ch);
            let buf = &mut p.buf[ch];
            if mode == 1 {
                for j in [1, 3] {
                    let org = base + 16 * j;
                    add(buf, org, org - 16, [2, 10, 9]);
                }
            } else if mode == 0 {
                for j in [2, 3] {
                    let org = base + 16 * j;
                    add(buf, org, org - 32, [1, 5, 6]);
                }
            }
        }
    } else if cf == YUV_422 {
        for ch in 1..3 {
            let (_, cur) = p.halves(ch);
            let base = cur + p.col * p.stride(ch);
            let buf = &mut p.buf[ch];
            if mode == 1 {
                for &o in &BLK_OFFSET_UV_422[2..8] {
                    let org = base + o;
                    add(buf, org, org - 16, [10, 2, 9]);
                }
            } else if mode == 0 {
                for j in [1, 3, 5, 7] {
                    let org = base + BLK_OFFSET_UV_422[j];
                    add(buf, org, org - 64, [1, 5, 6]);
                }
            }
        }
    }
}

pub(super) fn update_pred(p: &mut Plane) {
    let cf = p.cf;
    let planes = if cf == YUV_420 || cf == YUV_422 { 1 } else { p.channels };
    let x = p.col;
    let qi = p.mb.qi_lp as i32;
    for ch in 0..planes {
        let d = &p.mb.block_dc[ch];
        let pr = &mut p.pred[ch][x];
        pr.dc = d[0];
        pr.qp_index = qi;
        pr.ad = [d[1], d[2], d[3], d[4], d[8], d[12]];
    }
    if cf == YUV_420 || cf == YUV_422 {
        for ch in 1..3 {
            let d = &p.mb.block_dc[ch];
            let pr = &mut p.pred[ch][x];
            pr.dc = d[0];
            pr.qp_index = qi;
            pr.ad[0] = d[1];
            pr.ad[1] = d[2];
            if cf == YUV_422 {
                pr.ad[2] = d[5];
                pr.ad[3] = d[6];
                pr.ad[4] = d[4];
            }
        }
    }
}

impl Context {
    fn placeholder() -> Self {
        Context {
            io_dc: 0,
            io_lp: 0,
            io_ac: 0,
            io_fl: 0,
            cbpcy: Adaptive::new(5),
            cbpcy1: Adaptive::new(5),
            ah: Vec::new(),
            scan_lp: [Scan::default(); 16],
            scan_h: [Scan::default(); 16],
            scan_v: [Scan::default(); 16],
            model_ac: Model::default(),
            model_lp: Model::default(),
            model_dc: Model::default(),
            cbp_zero: 0,
            cbp_max: 0,
            cbp_model: CbpModel::default(),
            trim: 0,
        }
    }
}
