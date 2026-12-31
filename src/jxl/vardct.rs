//! VarDCT frames: the quantizer and block contexts, LF coefficients, the
//! per-block metadata, HF coefficients and the reconstruction of samples.
//!
//! Context tables, coefficient orders and the dequantization steps follow
//! libjxl, Copyright (c) the JPEG XL Project Authors, BSD-3-Clause, and
//! jxl-oxide, Copyright (c) Wonwoo Choi, MIT/Apache-2.0.

use std::sync::{Arc, OnceLock};

use super::bits::{unpack_signed, Bits, U};
use super::dct::{self, ORDER_SIZE};
use super::entropy::{read_context_map, read_permutation, Code, Reader};
use super::headers::{FrameHeader, Opsin};
use super::modular::{read_full, Image, Tree};
use super::plane::Plane;
use super::quant::Matrices;
use super::{bad, Res};

pub(crate) const QUANT_MAX: i32 = 256;
const UNSET: u8 = 0xfe;
const COVERED: u8 = 0xff;

const DEFAULT_CTX_MAP: [u8; 39] = [
    0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6, 7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14, 7, 8, 9, 9, 10, 11, 12,
    13, 14, 14, 14, 14, 14,
];

#[derive(Clone, Debug)]
pub(crate) struct BlockCtx {
    pub(crate) qf_thr: Vec<i32>,
    pub(crate) lf_thr: [Vec<i32>; 3],
    pub(crate) map: Vec<u8>,
    pub(crate) clusters: usize,
}

impl BlockCtx {
    pub(crate) fn default_map() -> Self {
        BlockCtx { qf_thr: Vec::new(), lf_thr: Default::default(), map: DEFAULT_CTX_MAP.to_vec(), clusters: 15 }
    }

    fn read(br: &mut Bits) -> Res<Self> {
        if br.bit() {
            return Ok(Self::default_map());
        }
        let mut lf_thr: [Vec<i32>; 3] = Default::default();
        let mut size = 1;
        for t in lf_thr.iter_mut() {
            let n = br.read(4);
            size *= n as usize + 1;
            for _ in 0..n {
                let v = br.u32([U::Bits(4, 0), U::Bits(8, 16), U::Bits(16, 272), U::Bits(32, 65808)]);
                t.push(unpack_signed(v));
            }
        }
        let n = br.read(4);
        size *= n as usize + 1;
        let mut qf_thr = Vec::new();
        for _ in 0..n {
            qf_thr.push(1 + br.u32([U::Bits(2, 0), U::Bits(3, 4), U::Bits(5, 12), U::Bits(8, 44)]) as i32);
        }
        br.check()?;
        if size > 64 {
            return Err(bad("too many block contexts"));
        }
        let map = read_context_map(br, size * 39)?;
        let clusters = *map.iter().max().unwrap() as usize + 1;
        if clusters > 16 {
            return Err(bad("too many block context clusters"));
        }
        Ok(BlockCtx { qf_thr, lf_thr, map, clusters })
    }
}

/// Chroma from luma for the LF image and the base factors.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cfl {
    pub(crate) colour_factor: f32,
    pub(crate) base_x: f32,
    pub(crate) base_b: f32,
    pub(crate) ytox_lf: i32,
    pub(crate) ytob_lf: i32,
}

impl Default for Cfl {
    fn default() -> Self {
        Cfl { colour_factor: 84.0, base_x: 0.0, base_b: 1.0, ytox_lf: 0, ytob_lf: 0 }
    }
}

impl Cfl {
    fn read(br: &mut Bits) -> Res<Self> {
        if br.bit() {
            return Ok(Cfl::default());
        }
        let colour_factor = br.u32([U::Val(84), U::Val(256), U::Bits(8, 2), U::Bits(16, 258)]) as f32;
        let base_x = br.f16()?;
        let base_b = br.f16()?;
        if base_x.abs() > 4.0 || base_b.abs() > 4.0 {
            return Err(bad("a colour correlation out of range"));
        }
        let ytox_lf = br.read(8) as i32 - 128;
        let ytob_lf = br.read(8) as i32 - 128;
        Ok(Cfl { colour_factor, base_x, base_b, ytox_lf, ytob_lf })
    }

    #[inline]
    pub(crate) fn kx(&self, v: i32) -> f32 {
        self.base_x + v as f32 / self.colour_factor
    }

    #[inline]
    pub(crate) fn kb(&self, v: i32) -> f32 {
        self.base_b + v as f32 / self.colour_factor
    }
}

/// The VarDCT part of the LF global section.
#[derive(Clone, Debug)]
pub(crate) struct Global {
    pub(crate) global_scale: u32,
    pub(crate) quant_lf: u32,
    pub(crate) block_ctx: BlockCtx,
    pub(crate) cfl: Cfl,
}

impl Global {
    pub(crate) fn read(br: &mut Bits) -> Res<Self> {
        let global_scale = br.u32([U::Bits(11, 1), U::Bits(11, 2049), U::Bits(12, 4097), U::Bits(16, 8193)]);
        let quant_lf = br.u32([U::Val(16), U::Bits(5, 1), U::Bits(8, 1), U::Bits(16, 1)]);
        let block_ctx = BlockCtx::read(br)?;
        let cfl = Cfl::read(br)?;
        br.check()?;
        Ok(Global { global_scale, quant_lf, block_ctx, cfl })
    }

    /// LF step of each channel (X, Y, B).
    pub(crate) fn lf_mul(&self, lf_dequant: [f32; 3]) -> [f32; 3] {
        let inv = 65536.0 / self.global_scale as f32 / self.quant_lf as f32;
        lf_dequant.map(|d| inv * d)
    }
}

/// Size of a frame in 8x8 blocks, rounded for chroma subsampling.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Geometry {
    pub(crate) bw: usize,
    pub(crate) bh: usize,
    pub(crate) shifts: [(u32, u32); 3],
    pub(crate) group_blocks: usize,
    pub(crate) groups_x: usize,
    pub(crate) lf_groups_x: usize,
}

impl Geometry {
    pub(crate) fn new(f: &FrameHeader) -> Self {
        let shifts = f.chroma_shifts();
        let mhs = shifts.iter().map(|s| s.0).max().unwrap();
        let mvs = shifts.iter().map(|s| s.1).max().unwrap();
        let w = f.sample_width() as usize;
        let h = f.sample_height() as usize;
        let bw = w.div_ceil(8 << mhs) << mhs;
        let bh = h.div_ceil(8 << mvs) << mvs;
        let gd = f.group_dim() as usize;
        Geometry {
            bw,
            bh,
            shifts,
            group_blocks: gd / 8,
            groups_x: w.div_ceil(gd),
            lf_groups_x: bw.div_ceil(gd),
        }
    }

    pub(crate) fn subsampled(&self) -> bool {
        self.shifts.iter().any(|&s| s != (0, 0))
    }

    /// Block rectangle of LF group `i`.
    pub(crate) fn lf_rect(&self, i: usize) -> (usize, usize, usize, usize) {
        let gd = self.group_blocks * 8;
        let (x0, y0) = ((i % self.lf_groups_x) * gd, (i / self.lf_groups_x) * gd);
        (x0, y0, gd.min(self.bw - x0), gd.min(self.bh - y0))
    }

    /// Block rectangle of group `i`.
    pub(crate) fn group_rect(&self, i: usize) -> (usize, usize, usize, usize) {
        let gb = self.group_blocks;
        let (x0, y0) = ((i % self.groups_x) * gb, (i / self.groups_x) * gb);
        (x0, y0, gb.min(self.bw - x0), gb.min(self.bh - y0))
    }
}

/// Quantized LF values of one LF group, X, Y, B.
pub(crate) struct LfGroup {
    rect: (usize, usize, usize, usize),
    q: [Vec<i32>; 3],
    dims: [(usize, usize); 3],
    extra_precision: u32,
}

pub(crate) fn read_lf_group(
    br: &mut Bits,
    geo: &Geometry,
    idx: usize,
    stream: u32,
    tree: Option<&Tree>,
    bit_depth: u32,
) -> Res<LfGroup> {
    let rect = geo.lf_rect(idx);
    let extra_precision = br.read(2);
    let dims: [(usize, usize); 3] = std::array::from_fn(|c| {
        let (hs, vs) = geo.shifts[c];
        (rect.2 >> hs, rect.3 >> vs)
    });
    // Coded as Y, X, B.
    let sizes = [1, 0, 2].map(|c| (dims[c].0, dims[c].1, 0, 0));
    let mut img = Image::new(&sizes, bit_depth);
    read_full(br, &mut img, stream, tree)?;
    if img.channels.len() != 3 {
        return Err(bad("LF coefficients with the wrong channels"));
    }
    let mut ch = img.channels.into_iter().map(|c| c.data);
    let y = ch.next().unwrap();
    let x = ch.next().unwrap();
    let b = ch.next().unwrap();
    for (c, v) in [&x, &y, &b].into_iter().enumerate() {
        if v.len() != dims[c].0 * dims[c].1 {
            return Err(bad("LF coefficients of the wrong size"));
        }
    }
    Ok(LfGroup { rect, q: [x, y, b], dims, extra_precision })
}

/// The LF image of a frame, its quantized values and the block metadata.
pub(crate) struct Frame {
    pub(crate) geo: Geometry,
    /// X, Y and B means of each block.
    pub(crate) lf: [Plane; 3],
    /// Quantized LF values, for the block contexts.
    pub(crate) lfq: Option<[(usize, Vec<i32>); 3]>,
    /// Transform of each block: a kind where a varblock starts.
    pub(crate) kind: Vec<u8>,
    /// Quantization multiplier of the varblock covering each block.
    pub(crate) qf: Vec<i32>,
    pub(crate) sharp: Vec<u8>,
    /// Colour correlation per 64x64 tile.
    pub(crate) tiles_w: usize,
    pub(crate) ytox: Vec<i32>,
    pub(crate) ytob: Vec<i32>,
}

impl Frame {
    pub(crate) fn new(geo: Geometry, lf_frame: Option<&[Plane; 3]>) -> Self {
        let lf = match lf_frame {
            Some(p) => std::array::from_fn(|c| {
                let (hs, vs) = geo.shifts[c];
                p[c].resized(geo.bw >> hs, geo.bh >> vs)
            }),
            None => std::array::from_fn(|c| {
                let (hs, vs) = geo.shifts[c];
                Plane::new(geo.bw >> hs, geo.bh >> vs)
            }),
        };
        let lfq = lf_frame.is_none().then(|| {
            std::array::from_fn(|c| {
                let (hs, vs) = geo.shifts[c];
                let w = geo.bw >> hs;
                (w, vec![0; w * (geo.bh >> vs)])
            })
        });
        let n = geo.bw * geo.bh;
        let tiles_w = geo.bw.div_ceil(8);
        let tiles = tiles_w * geo.bh.div_ceil(8);
        Frame {
            geo,
            lf,
            lfq,
            kind: vec![UNSET; n],
            qf: vec![1; n],
            sharp: vec![0; n],
            tiles_w,
            ytox: vec![0; tiles],
            ytob: vec![0; tiles],
        }
    }

    /// Dequantizes an LF group into the LF image.
    pub(crate) fn put_lf(&mut self, g: &LfGroup, global: &Global, lf_dequant: [f32; 3]) {
        let muls = global.lf_mul(lf_dequant);
        let scale = 1.0 / (1u32 << g.extra_precision) as f32;
        let (x0, y0, _, _) = g.rect;
        for c in 0..3 {
            let (hs, vs) = self.geo.shifts[c];
            let (w, h) = g.dims[c];
            let fac = muls[c] * scale;
            let plane = &mut self.lf[c];
            for y in 0..h {
                let src = &g.q[c][y * w..(y + 1) * w];
                let row = &mut plane.row_mut((y0 >> vs) + y)[x0 >> hs..(x0 >> hs) + w];
                for (o, &q) in row.iter_mut().zip(src) {
                    *o = q as f32 * fac;
                }
            }
            if let Some(lfq) = &mut self.lfq {
                let (stride, data) = &mut lfq[c];
                for y in 0..h {
                    let at = ((y0 >> vs) + y) * *stride + (x0 >> hs);
                    data[at..at + w].copy_from_slice(&g.q[c][y * w..(y + 1) * w]);
                }
            }
        }
        if !self.geo.subsampled() {
            let kx = global.cfl.kx(global.cfl.ytox_lf);
            let kb = global.cfl.kb(global.cfl.ytob_lf);
            let (w, h) = g.dims[1];
            for y in 0..h {
                for x in 0..w {
                    let i = (y0 + y) * self.lf[1].w + x0 + x;
                    let yv = self.lf[1].data[i];
                    self.lf[0].data[i] += kx * yv;
                    self.lf[2].data[i] += kb * yv;
                }
            }
        }
    }

    /// Smooths the LF image where neighbouring blocks are close.
    pub(crate) fn smooth_lf(&mut self, global: &Global, lf_dequant: [f32; 3]) {
        const SELF: f32 = 0.052262735;
        const SIDE: f32 = 0.2034514;
        const DIAG: f32 = 0.03348292;
        let muls = global.lf_mul(lf_dequant);
        let dims: [(usize, usize); 3] = std::array::from_fn(|c| (self.lf[c].w, self.lf[c].h));
        if dims.iter().any(|&(w, h)| w <= 2 || h <= 2) {
            return;
        }
        // Weighted averages over the original values.
        let wa: [Plane; 3] = std::array::from_fn(|c| {
            let p = &self.lf[c];
            let mut out = Plane::new(p.w, p.h);
            for y in 1..p.h - 1 {
                let (u, m, d) = (p.row(y - 1), p.row(y), p.row(y + 1));
                let o = out.row_mut(y);
                for x in 1..p.w - 1 {
                    let side = u[x] + m[x - 1] + m[x + 1] + d[x];
                    let diag = u[x - 1] + u[x + 1] + d[x - 1] + d[x + 1];
                    o[x] = m[x] * SELF + side * SIDE + diag * DIAG;
                }
            }
            out
        });
        let orig: [Plane; 3] = self.lf.clone();
        let shifts = self.geo.shifts;
        let (fw, fh) = (self.geo.bw, self.geo.bh);
        for y in 0..fh {
            let cy = shifts.map(|s| y >> s.1);
            if (0..3).any(|c| cy[c] == 0 || cy[c] >= dims[c].1 - 1) {
                continue;
            }
            for x in 0..fw {
                let cx = shifts.map(|s| x >> s.0);
                if (0..3).any(|c| cx[c] == 0 || cx[c] >= dims[c].0 - 1) {
                    continue;
                }
                let mut gap = 0.5f32;
                for c in 0..3 {
                    let i = cy[c] * dims[c].0 + cx[c];
                    gap = gap.max((wa[c].data[i] - orig[c].data[i]).abs() / muls[c]);
                }
                let scale = (3.0 - 4.0 * gap).max(0.0);
                for c in 0..3 {
                    let (hs, vs) = shifts[c];
                    if (cx[c] << hs) != x || (cy[c] << vs) != y {
                        continue;
                    }
                    let i = cy[c] * dims[c].0 + cx[c];
                    let s = orig[c].data[i];
                    self.lf[c].data[i] = (wa[c].data[i] - s) * scale + s;
                }
            }
        }
    }
}

/// Block metadata of one LF group as coded.
pub(crate) struct Meta {
    rect: (usize, usize, usize, usize),
    ytox: Vec<i32>,
    ytob: Vec<i32>,
    tiles: (usize, usize),
    acs: Vec<i32>,
    qf: Vec<i32>,
    sharp: Vec<i32>,
}

pub(crate) fn read_meta(br: &mut Bits, geo: &Geometry, idx: usize, stream: u32, tree: Option<&Tree>, bit_depth: u32) -> Res<Meta> {
    let rect = geo.lf_rect(idx);
    let n = rect.2 * rect.3;
    let bits = usize::BITS - (n - 1).leading_zeros();
    let count = br.read(bits) as usize + 1;
    let tiles = (rect.2.div_ceil(8), rect.3.div_ceil(8));
    let sizes = [(tiles.0, tiles.1, 3, 3), (tiles.0, tiles.1, 3, 3), (count, 2, 0, 0), (rect.2, rect.3, 0, 0)];
    let mut img = Image::new(&sizes, bit_depth);
    read_full(br, &mut img, stream, tree)?;
    if img.channels.len() != 4 {
        return Err(bad("block metadata with the wrong channels"));
    }
    let mut ch = img.channels.into_iter();
    let ytox = ch.next().unwrap();
    let ytob = ch.next().unwrap();
    let acs = ch.next().unwrap();
    let sharp = ch.next().unwrap();
    if ytox.data.len() != tiles.0 * tiles.1
        || ytob.data.len() != ytox.data.len()
        || acs.data.len() != count * 2
        || sharp.data.len() != n
    {
        return Err(bad("block metadata of the wrong size"));
    }
    let qf = acs.data[count..].to_vec();
    let mut kinds = acs.data;
    kinds.truncate(count);
    Ok(Meta { rect, ytox: ytox.data, ytob: ytob.data, tiles, acs: kinds, qf, sharp: sharp.data })
}

impl Frame {
    /// Places the varblocks of an LF group.
    pub(crate) fn put_meta(&mut self, m: &Meta) -> Res<()> {
        let (x0, y0, w, h) = m.rect;
        let bw = self.geo.bw;
        for ty in 0..m.tiles.1 {
            for tx in 0..m.tiles.0 {
                let i = ((y0 / 8) + ty) * self.tiles_w + (x0 / 8) + tx;
                self.ytox[i] = m.ytox[ty * m.tiles.0 + tx].clamp(-128, 127);
                self.ytob[i] = m.ytob[ty * m.tiles.0 + tx].clamp(-128, 127);
            }
        }
        let gb = self.geo.group_blocks.min(32);
        let sub = self.geo.subsampled();
        let mut next = 0usize;
        for y in y0..y0 + h {
            for x in x0..x0 + w {
                let s = m.sharp[(y - y0) * w + x - x0];
                if !(0..8).contains(&s) {
                    return Err(bad("an edge filter sharpness out of range"));
                }
                self.sharp[y * bw + x] = s as u8;
                if self.kind[y * bw + x] != UNSET {
                    continue;
                }
                let kind = *m.acs.get(next).ok_or_else(|| bad("too few varblocks"))?;
                if !(0..dct::NUM_KINDS as i32).contains(&kind) {
                    return Err(bad("an unknown transform"));
                }
                let kind = kind as u8;
                let qf = 1 + m.qf[next].clamp(0, QUANT_MAX - 1);
                next += 1;
                let (dw, dh) = dct::size(kind);
                if sub && (dw > 1 || dh > 1) {
                    return Err(bad("a large transform with chroma subsampling"));
                }
                if x + dw > (x / gb + 1) * gb || y + dh > (y / gb + 1) * gb || x + dw > x0 + w || y + dh > y0 + h {
                    return Err(bad("a varblock across a group edge"));
                }
                for dy in 0..dh {
                    for dx in 0..dw {
                        let i = (y + dy) * bw + x + dx;
                        if self.kind[i] != UNSET {
                            return Err(bad("overlapping varblocks"));
                        }
                        self.kind[i] = if dx == 0 && dy == 0 { kind } else { COVERED };
                        self.qf[i] = qf;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Coefficient orders and the code of one pass.
/// Coefficient positions of one order for each channel, when not natural.
type ChannelOrders = [Option<Vec<(u16, u16)>>; 3];

pub(crate) struct Pass {
    /// Per order and channel: positions (x, y) in the wide layout.
    orders: Vec<ChannelOrders>,
    code: Code,
}

pub(crate) struct HfGlobal {
    pub(crate) matrices: Arc<Matrices>,
    pub(crate) presets: u32,
    pub(crate) passes: Vec<Pass>,
}

pub(crate) fn natural_order(i: usize) -> &'static [(u16, u16)] {
    static ORDERS: OnceLock<Vec<Vec<(u16, u16)>>> = OnceLock::new();
    let all = ORDERS.get_or_init(|| {
        ORDER_SIZE
            .iter()
            .map(|&(bw, bh)| {
                let mut out = Vec::with_capacity(bw * bh);
                let (lbw, lbh) = (bw / 8, bh / 8);
                let ys = bw / bh;
                for i in 0..lbw * lbh {
                    out.push(((i % lbw) as u16, (i / lbw) as u16));
                }
                for dist in 1..2 * bw {
                    let margin = dist.saturating_sub(bw);
                    for ord in margin..dist - margin {
                        let (x, y) = if dist % 2 == 1 { (ord, dist - 1 - ord) } else { (dist - 1 - ord, ord) };
                        if (x < lbw && y < lbw) || y % ys != 0 {
                            continue;
                        }
                        out.push((x as u16, (y / ys) as u16));
                    }
                }
                out
            })
            .collect()
    });
    &all[i]
}

impl HfGlobal {
    pub(crate) fn read(
        br: &mut Bits,
        f: &FrameHeader,
        clusters: usize,
        tree: Option<&Tree>,
        matrix_stream: u32,
    ) -> Res<Self> {
        let matrices = Matrices::read(br, tree, matrix_stream)?;
        let ng = f.num_groups();
        let bits = 32 - (ng - 1).leading_zeros();
        let presets = 1 + br.read(bits);
        br.check()?;
        let mut passes = Vec::new();
        for _ in 0..f.passes.num {
            passes.push(Pass::read(br, 495 * presets as usize * clusters)?);
        }
        Ok(HfGlobal { matrices, presets, passes })
    }
}

impl Pass {
    fn read(br: &mut Bits, contexts: usize) -> Res<Self> {
        let mut used = br.u32([U::Val(0x5f), U::Val(0x13), U::Val(0), U::Bits(13, 0)]);
        let mut orders: Vec<ChannelOrders> = (0..13).map(|_| [None, None, None]).collect();
        if used != 0 {
            let code = Code::read(br, 8)?;
            let mut r = Reader::new(&code, br);
            for (i, o) in orders.iter_mut().enumerate() {
                if used & 1 != 0 {
                    let (w, h) = ORDER_SIZE[i];
                    let size = (w * h) as u32;
                    let nat = natural_order(i);
                    for slot in o.iter_mut() {
                        let perm = read_permutation(br, &mut r, size, size / 64)?;
                        *slot = Some(perm.iter().map(|&p| nat[p as usize]).collect());
                    }
                }
                used >>= 1;
            }
            r.finish()?;
        }
        Ok(Pass { orders, code: Code::read(br, contexts)? })
    }

    fn order(&self, i: usize, c: usize) -> &[(u16, u16)] {
        self.orders[i][c].as_deref().unwrap_or_else(|| natural_order(i))
    }
}

#[rustfmt::skip]
pub(crate) const FREQ_CTX: [u16; 63] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21,
    22, 22, 23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26, 26, 26, 27, 27, 27, 27, 28, 28, 28, 28,
    29, 29, 29, 29, 30, 30, 30, 30,
];
#[rustfmt::skip]
pub(crate) const NZ_CTX: [u16; 63] = [
    0, 31, 62, 62, 93, 93, 93, 93, 123, 123, 123, 123, 152, 152, 152, 152, 152, 152, 152, 152, 180, 180,
    180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206,
    206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206,
    206,
];

/// HF coefficients of one group, summed over the passes.
pub(crate) struct Coeffs {
    pub(crate) data: [Vec<i32>; 3],
    pub(crate) stride: [usize; 3],
}

impl Coeffs {
    pub(crate) fn new(geo: &Geometry, group: usize) -> Self {
        let (_, _, gw, gh) = geo.group_rect(group);
        let dims = geo.shifts.map(|(hs, vs)| ((gw >> hs) * 8, (gh >> vs) * 8));
        Coeffs { data: dims.map(|(w, h)| vec![0; w * h]), stride: dims.map(|d| d.0) }
    }
}

#[inline]
fn ceil_log2(n: u32) -> u32 {
    if n <= 1 { 0 } else { 32 - (n - 1).leading_zeros() }
}

/// Reads the coefficients of one pass of a group and adds them, shifted
/// left by `shift`, to `co`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_coeffs(
    br: &mut Bits,
    fr: &Frame,
    global: &Global,
    hf: &HfGlobal,
    pass: usize,
    shift: u32,
    group: usize,
    co: &mut Coeffs,
) -> Res<()> {
    let geo = &fr.geo;
    let (gx0, gy0, gw, gh) = geo.group_rect(group);
    let hfp = br.read(ceil_log2(hf.presets));
    if hfp >= hf.presets {
        return Err(bad("an HF preset out of range"));
    }
    let bc = &global.block_ctx;
    let nbc = bc.clusters;
    let base = 495 * nbc * hfp as usize;
    let p = &hf.passes[pass];
    let mut r = Reader::new(&p.code, br);
    let lf_mul: usize = bc.lf_thr.iter().map(|t| t.len() + 1).product();
    let qf_mul = bc.qf_thr.len() + 1;
    let shifts = geo.shifts;
    let nzw = shifts.map(|(hs, _)| gw >> hs);
    let mut nzg: [Vec<u32>; 3] = std::array::from_fn(|c| vec![0; nzw[c] * (gh >> shifts[c].1)]);
    for by in 0..gh {
        for bx in 0..gw {
            let (x, y) = (gx0 + bx, gy0 + by);
            let bi = y * geo.bw + x;
            let kind = fr.kind[bi];
            if kind == COVERED {
                continue;
            }
            if kind == UNSET {
                return Err(bad("a block without metadata"));
            }
            let qf = fr.qf[bi];
            let mut lf_idx = 0;
            if let Some(lfq) = &fr.lfq {
                for c in [0, 2, 1] {
                    let t = &bc.lf_thr[c];
                    lf_idx *= t.len() + 1;
                    let (stride, data) = &lfq[c];
                    let q = data[(y >> shifts[c].1) * stride + (x >> shifts[c].0)];
                    lf_idx += t.iter().filter(|&&v| q > v).count();
                }
            }
            let hf_idx = bc.qf_thr.iter().filter(|&&t| qf > t).count();
            let (dw, dh) = dct::size(kind);
            let nb = dw * dh;
            let log = nb.trailing_zeros();
            let order_id = dct::order(kind);
            let transposed = dct::transposed(kind);
            for ci in 0..3 {
                let c = [1, 0, 2][ci];
                let (hs, vs) = shifts[c];
                let (sx, sy) = (bx >> hs, by >> vs);
                if (sx << hs) != bx || (sy << vs) != by {
                    continue;
                }
                let block_ctx = bc.map[((ci * 13 + order_id) * qf_mul + hf_idx) * lf_mul + lf_idx] as usize;
                let w = nzw[c];
                let g = &mut nzg[c];
                let pred = match (sx, sy) {
                    (0, 0) => 32,
                    (_, 0) => g[sx - 1],
                    (0, _) => g[(sy - 1) * w],
                    _ => (g[(sy - 1) * w + sx] + g[sy * w + sx - 1] + 1) >> 1,
                };
                let idx = if pred < 8 { pred } else { 4 + pred / 2 } as usize;
                let mut nz = r.read(br, base + block_ctx + idx * nbc) as usize;
                if nz > 63 << log {
                    return Err(bad("too many nonzero coefficients"));
                }
                let val = ((nz + nb - 1) >> log) as u32;
                for dy in 0..dh {
                    for dx in 0..dw {
                        g[(sy + dy) * w + sx + dx] = val;
                    }
                }
                if nz == 0 {
                    continue;
                }
                let stride = co.stride[c];
                let out = &mut co.data[c];
                let at = sy * 8 * stride + sx * 8;
                let cbase = base + 37 * nbc + block_ctx * 458;
                let mut prev = (nz <= nb * 4) as usize;
                let order = p.order(order_id, c);
                for (k, &(ox, oy)) in order[nb..].iter().enumerate() {
                    let cctx = (NZ_CTX[(nz - 1) >> log] + FREQ_CTX[k >> log]) as usize * 2 + prev;
                    let u = r.read(br, cbase + cctx);
                    if u == 0 {
                        prev = 0;
                        continue;
                    }
                    let v = unpack_signed(u) << shift;
                    let (px, py) = if transposed { (oy as usize, ox as usize) } else { (ox as usize, oy as usize) };
                    let o = &mut out[at + py * stride + px];
                    *o = o.wrapping_add(v);
                    prev = 1;
                    nz -= 1;
                    if nz == 0 {
                        break;
                    }
                }
                if nz != 0 {
                    return Err(bad("nonzero coefficients left over"));
                }
            }
        }
        br.check()?;
    }
    r.finish()
}

/// Reconstructs the samples of one group: X, Y and B tiles of the group's
/// size in pixels (shifted for subsampled chroma).
pub(crate) fn reconstruct(
    fr: &Frame,
    global: &Global,
    hf: &HfGlobal,
    opsin: &Opsin,
    f: &FrameHeader,
    group: usize,
    co: &Coeffs,
) -> [Plane; 3] {
    let geo = &fr.geo;
    let (gx0, gy0, gw, gh) = geo.group_rect(group);
    let shifts = geo.shifts;
    let mut out: [Plane; 3] = std::array::from_fn(|c| Plane::new(co.stride[c], co.data[c].len() / co.stride[c].max(1)));
    let qm = [0.8f32.powi(f.x_qm_scale as i32 - 2), 1.0, 0.8f32.powi(f.b_qm_scale as i32 - 2)];
    let sub = geo.subsampled();
    let mut buf: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::new());
    let mut lfb = vec![0f32; 1024];
    for by in 0..gh {
        for bx in 0..gw {
            let (x, y) = (gx0 + bx, gy0 + by);
            let kind = fr.kind[y * geo.bw + x];
            if kind >= dct::NUM_KINDS {
                continue;
            }
            let (dw, dh) = dct::size(kind);
            let (w, h) = (dw * 8, dh * 8);
            let mul = 65536.0 / (global.global_scale as f32 * fr.qf[y * geo.bw + x] as f32);
            let transposed = dct::transposed(kind);
            let param = dct::param(kind);
            for c in [1, 0, 2] {
                let (hs, vs) = shifts[c];
                let (sx, sy) = (bx >> hs, by >> vs);
                if (sx << hs) != bx || (sy << vs) != by {
                    continue;
                }
                let b = &mut buf[c];
                b.clear();
                b.resize(w * h, 0.0);
                let m = hf.matrices.get(param, c, transposed);
                let stride = co.stride[c];
                let src = &co.data[c];
                let qbias = opsin.quant_bias[c];
                let num = opsin.quant_bias_numerator;
                let scale = mul * qm[c];
                for yy in 0..h {
                    let row = &src[(sy * 8 + yy) * stride + sx * 8..][..w];
                    let mrow = &m[yy * w..(yy + 1) * w];
                    let brow = &mut b[yy * w..(yy + 1) * w];
                    for ((o, &q), &mm) in brow.iter_mut().zip(row).zip(mrow) {
                        if q == 0 {
                            continue;
                        }
                        let qf = q as f32;
                        let v = if q.abs() <= 1 { qf * qbias } else { qf - num / qf };
                        *o = v * mm * scale;
                    }
                }
            }
            if !sub {
                cfl_block(fr, &global.cfl, &mut buf, w, h, x * 8, y * 8);
            }
            for c in 0..3 {
                let (hs, vs) = shifts[c];
                let (sx, sy) = (bx >> hs, by >> vs);
                if (sx << hs) != bx || (sy << vs) != by {
                    continue;
                }
                let lf = &fr.lf[c];
                let (lx, ly) = (x >> hs, y >> vs);
                lfb.clear();
                for yy in 0..dh {
                    lfb.extend_from_slice(&lf.row(ly + yy)[lx..lx + dw]);
                }
                let b = &mut buf[c];
                dct::llf_from_lf(kind, &mut lfb, b);
                dct::inverse(kind, b);
                let o = &mut out[c];
                for yy in 0..h {
                    o.row_mut(sy * 8 + yy)[sx * 8..sx * 8 + w].copy_from_slice(&b[yy * w..(yy + 1) * w]);
                }
            }
        }
    }
    out
}

/// Adds the luma-predicted part of X and B to a block's coefficients.
fn cfl_block(fr: &Frame, cfl: &Cfl, buf: &mut [Vec<f32>; 3], w: usize, h: usize, px0: usize, py0: usize) {
    let [bx, by, bb] = buf;
    for yy in 0..h {
        let ty = (py0 + yy) / 64;
        let mut xx = 0;
        while xx < w {
            let tx = (px0 + xx) / 64;
            let end = ((tx + 1) * 64 - px0).min(w);
            let t = ty * fr.tiles_w + tx;
            let kx = cfl.kx(fr.ytox[t]);
            let kb = cfl.kb(fr.ytob[t]);
            let r = yy * w;
            for i in r + xx..r + end {
                let yv = by[i];
                bx[i] += kx * yv;
                bb[i] += kb * yv;
            }
            xx = end;
        }
    }
}
