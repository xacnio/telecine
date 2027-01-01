//! Decoding a picture's slice segments (7.3.8, 8.4 to 8.6): the coding
//! tree, tiles and wavefront substreams, prediction, residuals and
//! reconstruction, with the in-loop filters following row by row.

use std::sync::Arc;

use super::cabac::{self, Cabac, Contexts};
use super::filter;
use super::inter::{self, Weight};
use super::intra;
use super::picture::{Motion, Picture};
use super::tables::*;
use crate::hevc::{self, Pps, Slice, Sps};

/// Zero bytes after the slice data.
pub(super) const PADDING: usize = 16;

/// A reference picture as a slice sees it.
#[derive(Clone)]
pub(super) struct RefPic {
    pub pic: Arc<Picture>,
    pub poc: i32,
    pub long: bool,
}

/// One slice segment to decode.
pub(super) struct SliceJob {
    pub header: Slice,
    /// The NAL unit without emulation prevention, [`PADDING`] zeros after it.
    pub data: Vec<u8>,
    /// Where `slice_segment_data()` starts in `data`.
    pub start: usize,
    pub lists: [Vec<RefPic>; 2],
}

/// One picture to decode.
pub(super) struct PictureJob {
    pub pic: Arc<Picture>,
    pub sps: Arc<Sps>,
    pub pps: Arc<Pps>,
    pub slices: Vec<SliceJob>,
    /// What parts no slice covers are copied from.
    pub fallback: Option<Arc<Picture>>,
    #[cfg(test)]
    pub hash: Option<super::hash::Expected>,
}

/// [`Block::flags`].
pub(super) const INTRA: u8 = 1;
pub(super) const SKIP: u8 = 2;
/// Left alone by the in-loop filters: PCM with its filter off, or lossless.
pub(super) const NO_FILTER: u8 = 4;
pub(super) const PCM: u8 = 8;
/// In a luma transform block with coefficients.
pub(super) const CODED: u8 = 16;

/// What later blocks and the filters need of a decoded 4x4 luma block.
#[derive(Clone, Copy, Default)]
pub(super) struct Block {
    pub flags: u8,
    pub depth: u8,
    pub mode: u8,
    pub qp: i8,
}

/// Sample adaptive offsets of one CTB for each component.
#[derive(Clone, Copy, Default)]
pub(super) struct Sao {
    /// 0 off, 1 band, 2 edge.
    pub kind: [u8; 3],
    /// Band position or edge class.
    pub band: [u8; 3],
    pub offsets: [[i16; 4]; 3],
}

/// Geometry of a picture with its tiles (6.5).
pub(super) struct Layout {
    pub width: usize,
    pub height: usize,
    pub ctb_log2: u32,
    pub ctb: usize,
    /// Size in CTBs.
    pub wc: usize,
    pub hc: usize,
    pub min_tb_log2: u32,
    pub rs_to_ts: Vec<u32>,
    pub ts_to_rs: Vec<u32>,
    /// Tile of each CTB in raster order.
    pub tile: Vec<u16>,
    /// First CTB column of the tile of each CTB column.
    pub tile_x0: Vec<u16>,
    /// `MinTbAddrZs` of the CTB-aligned picture, rows of `wtb`.
    pub zs: Vec<u32>,
    pub wtb: usize,
}

impl Layout {
    pub fn new(sps: &Sps, pps: &Pps) -> Self {
        let ctb_log2 = sps.log2_min_cb + sps.log2_diff_max_min_cb;
        let ctb = 1usize << ctb_log2;
        let (width, height) = (sps.width as usize, sps.height as usize);
        let (wc, hc) = (width.div_ceil(ctb), height.div_ceil(ctb));
        let bounds = |count: usize, tiles: usize, coded: &[u32]| -> Vec<usize> {
            let mut b = vec![0];
            for i in 0..tiles {
                let size = if pps.uniform_spacing || !pps.tiles {
                    (i + 1) * count / tiles - i * count / tiles
                } else if i + 1 < tiles {
                    coded.get(i).copied().unwrap_or(1) as usize
                } else {
                    count.saturating_sub(b[i])
                };
                b.push((b[i] + size).min(count));
            }
            *b.last_mut().unwrap() = count;
            b
        };
        let (columns, rows) = if pps.tiles {
            ((pps.tile_columns_minus1 as usize + 1).min(wc), (pps.tile_rows_minus1 as usize + 1).min(hc))
        } else {
            (1, 1)
        };
        let col_bd = bounds(wc, columns, &pps.column_widths);
        let row_bd = bounds(hc, rows, &pps.row_heights);
        let tile_of = |bd: &[usize], v: usize| bd.iter().rposition(|&b| b <= v).unwrap_or(0).min(bd.len() - 2);
        let mut rs_to_ts = vec![0u32; wc * hc];
        let mut tile = vec![0u16; wc * hc];
        for rs in 0..wc * hc {
            let (tx, ty) = (rs % wc, rs / wc);
            let (ti, tj) = (tile_of(&col_bd, tx), tile_of(&row_bd, ty));
            let mut v = 0;
            for i in 0..ti {
                v += (row_bd[tj + 1] - row_bd[tj]) * (col_bd[i + 1] - col_bd[i]);
            }
            for j in 0..tj {
                v += wc * (row_bd[j + 1] - row_bd[j]);
            }
            v += (ty - row_bd[tj]) * (col_bd[ti + 1] - col_bd[ti]) + tx - col_bd[ti];
            rs_to_ts[rs] = v as u32;
            tile[rs] = (tj * columns + ti) as u16;
        }
        let mut ts_to_rs = vec![0u32; wc * hc];
        for (rs, &ts) in rs_to_ts.iter().enumerate() {
            ts_to_rs[ts as usize] = rs as u32;
        }
        let tile_x0 = (0..wc).map(|x| col_bd[tile_of(&col_bd, x)] as u16).collect();
        let min_tb_log2 = sps.log2_min_tb.min(ctb_log2);
        let shift = ctb_log2 - min_tb_log2;
        let (wtb, htb) = (wc << shift, hc << shift);
        let mut zs = vec![0u32; wtb * htb];
        for y in 0..htb {
            for x in 0..wtb {
                let rs = (y >> shift) * wc + (x >> shift);
                let mut v = rs_to_ts[rs] << (2 * shift);
                for i in 0..shift {
                    let m = 1usize << i;
                    v += (if m & x != 0 { m * m } else { 0 } + if m & y != 0 { 2 * m * m } else { 0 }) as u32;
                }
                zs[y * wtb + x] = v;
            }
        }
        Self { width, height, ctb_log2, ctb, wc, hc, min_tb_log2, rs_to_ts, ts_to_rs, tile, tile_x0, zs, wtb }
    }

    #[inline(always)]
    pub fn zs_at(&self, x: usize, y: usize) -> u32 {
        self.zs[(y >> self.min_tb_log2) * self.wtb + (x >> self.min_tb_log2)]
    }

    #[inline(always)]
    pub fn ctb_of(&self, x: usize, y: usize) -> usize {
        (y >> self.ctb_log2) * self.wc + (x >> self.ctb_log2)
    }
}

/// What the filters need of each slice segment.
#[derive(Clone, Copy, Default)]
pub(super) struct SliceFilter {
    pub deblock: bool,
    pub beta_offset: i32,
    pub tc_offset: i32,
    pub across_slices: bool,
    pub sao_luma: bool,
    pub sao_chroma: bool,
}

/// Per thread buffers kept from picture to picture.
#[derive(Default)]
pub(super) struct Scratch {
    layout: Option<(Arc<Sps>, Arc<Pps>, Arc<Layout>)>,
    /// 4x4 blocks of the CTB-aligned picture, rows of `w4`.
    pub blocks: Vec<Block>,
    pub w4: usize,
    /// Boundary strength of the left and the top edge of each 4x4 block.
    pub bs_v: Vec<u8>,
    pub bs_h: Vec<u8>,
    /// Slice segment index of each CTB, `u16::MAX` before it is decoded.
    pub ctb_slice: Vec<u16>,
    /// SliceAddrRs of each CTB, -1 before it is decoded.
    pub ctb_addr: Vec<i32>,
    pub sao: Vec<Sao>,
    pub filters: Vec<SliceFilter>,
    /// CTBs left to decode in each CTB row.
    row_left: Vec<u32>,
    wpp: Option<Contexts>,
    dependent: Option<(Contexts, i32)>,
    pub scales: Option<(hevc::ScalingLists, Box<Scales>)>,
    /// Whether the picture uses scaling lists.
    pub scaling: bool,
    pub mc: inter::Buffers,
    pub pred: [Vec<i16>; 2],
    pub coeffs: Vec<i32>,
    pub filter: filter::State,
}

/// Scaling factors m[x][y] by size, for the six matrices (8.6.4.2).
pub(super) struct Scales {
    pub m: [[Vec<u8>; 6]; 4],
}

impl Scales {
    fn new(l: &hevc::ScalingLists) -> Box<Self> {
        let mut m: [[Vec<u8>; 6]; 4] = Default::default();
        for (size, lists) in m.iter_mut().enumerate() {
            let n = 4usize << size;
            for (matrix, out) in lists.iter_mut().enumerate() {
                // 32x32 chroma matrices take the 16x16 ones' place in 4:2:0.
                let coded = if size == 3 { matrix - matrix % 3 } else { matrix };
                *out = vec![0; n * n];
                let list = &l.lists[size][coded];
                if size == 0 {
                    for (i, &(x, y)) in SCAN4[0].iter().enumerate() {
                        out[y as usize * 4 + x as usize] = list[i];
                    }
                    continue;
                }
                let up = n / 8;
                for (i, &(x, y)) in DIAG8.iter().enumerate() {
                    for j in 0..up {
                        for k in 0..up {
                            out[(y as usize * up + j) * n + x as usize * up + k] = list[i];
                        }
                    }
                }
                if size >= 2 {
                    out[0] = l.dc[size - 2][coded];
                }
            }
        }
        Box::new(Self { m })
    }
}

fn bad<T>() -> Result<T, ()> {
    Err(())
}

/// Decodes a picture, publishing rows as they become final.
pub(super) fn decode_picture(job: &PictureJob, s: &mut Scratch) {
    let layout = match &s.layout {
        Some((sps, pps, l)) if Arc::ptr_eq(sps, &job.sps) && Arc::ptr_eq(pps, &job.pps) => l.clone(),
        _ => {
            let l = Arc::new(Layout::new(&job.sps, &job.pps));
            s.layout = Some((job.sps.clone(), job.pps.clone(), l.clone()));
            l
        }
    };
    let pic = &*job.pic;
    let l = &*layout;
    let w4 = (l.wc * l.ctb) / 4;
    let h4 = (l.hc * l.ctb) / 4;
    s.w4 = w4;
    s.blocks.clear();
    s.blocks.resize(w4 * h4, Block::default());
    s.bs_v.clear();
    s.bs_v.resize(w4 * h4, 0);
    s.bs_h.clear();
    s.bs_h.resize(w4 * h4, 0);
    let ctbs = l.wc * l.hc;
    s.ctb_slice.clear();
    s.ctb_slice.resize(ctbs, u16::MAX);
    s.ctb_addr.clear();
    s.ctb_addr.resize(ctbs, -1);
    s.sao.clear();
    s.sao.resize(ctbs, Sao::default());
    s.row_left.clear();
    s.row_left.resize(l.hc, l.wc as u32);
    s.wpp = None;
    s.dependent = None;
    s.filters.clear();
    if s.coeffs.len() < 32 * 32 {
        s.coeffs = vec![0; 32 * 32];
    }
    for p in &mut s.pred {
        if p.len() < 64 * 64 {
            *p = vec![0; 64 * 64];
        }
    }
    let scaling = job.sps.scaling.as_ref().map(|s| job.pps.scaling.as_ref().unwrap_or(s));
    s.scaling = scaling.is_some();
    if let Some(lists) = scaling {
        let fresh = match &s.scales {
            Some((old, _)) => old.lists != lists.lists || old.dc != lists.dc,
            None => true,
        };
        if fresh {
            s.scales = Some((lists.clone(), Scales::new(lists)));
        }
    }
    // SAFETY: Nothing reads a picture's motion before its rows are published.
    unsafe { pic.motion.write(0..pic.motion.len()) }.fill(Motion::INTRA);
    s.filter.start(job, l);

    let mut previous_addr = -1;
    for (index, slice) in job.slices.iter().enumerate() {
        let h = &slice.header;
        let addr = if h.dependent && previous_addr >= 0 { previous_addr } else { h.address as i32 };
        previous_addr = addr;
        s.filters.push(SliceFilter {
            deblock: !h.deblocking_disabled,
            beta_offset: h.beta_offset_div2 * 2,
            tc_offset: h.tc_offset_div2 * 2,
            across_slices: h.loop_filter_across_slices,
            sao_luma: h.sao_luma,
            sao_chroma: h.sao_chroma,
        });
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut d = Dec::new(job, l, s, index, addr);
            let _ = d.slice();
        }));
        if run.is_err() {
            break;
        }
    }
    let rest = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        conceal(job, l, s);
        filter::finish(job, l, s);
    }));
    if rest.is_err() {
        pic.publish(pic.height);
    }
}

/// Fills the CTBs no slice decoded from the fallback picture, or grey.
fn conceal(job: &PictureJob, l: &Layout, s: &mut Scratch) {
    let pic = &*job.pic;
    let depth = job.sps.bit_depth_luma;
    let depth_c = job.sps.bit_depth_chroma;
    let fallback = job.fallback.as_ref().filter(|f| f.width == pic.width && f.height == pic.height);
    if let Some(f) = fallback {
        f.wait(f.height);
    }
    for rs in 0..l.wc * l.hc {
        if s.ctb_slice[rs] != u16::MAX {
            continue;
        }
        let (x0, y0) = ((rs % l.wc) * l.ctb, (rs / l.wc) * l.ctb);
        let (x1, y1) = ((x0 + l.ctb).min(pic.width), (y0 + l.ctb).min(pic.height));
        for (plane, scale, grey) in [(0, 1, 1u16 << (depth - 1)), (1, 2, 1 << (depth_c - 1)), (2, 2, 1 << (depth_c - 1))] {
            let (buf, source) = match plane {
                0 => (&pic.luma, fallback.map(|f| &f.luma)),
                1 => (&pic.cb, fallback.map(|f| &f.cb)),
                _ => (&pic.cr, fallback.map(|f| &f.cr)),
            };
            let stride = pic.width / scale;
            for y in y0 / scale..y1 / scale {
                let range = y * stride + x0 / scale..y * stride + x1 / scale;
                // SAFETY: These rows aren't published yet; the fallback's are final.
                let row = unsafe { buf.write(range.clone()) };
                match source {
                    Some(src) => row.copy_from_slice(unsafe { src.read(range) }),
                    None => row.fill(grey),
                }
            }
        }
        for y in (y0..y1).step_by(4) {
            for x in (x0..x1).step_by(4) {
                s.blocks[(y / 4) * s.w4 + x / 4] = Block { flags: INTRA | NO_FILTER, depth: 0, mode: 1, qp: 26 };
            }
        }
        s.ctb_slice[rs] = u16::MAX - 1;
        s.ctb_addr[rs] = -2;
    }
}

/// Decoding state of one slice segment.
pub(super) struct Dec<'a> {
    pub job: &'a PictureJob,
    pub slice: &'a SliceJob,
    pub h: &'a Slice,
    pub sps: &'a Sps,
    pub pps: &'a Pps,
    pub l: &'a Layout,
    pub pic: &'a Picture,
    pub s: &'a mut Scratch,
    pub index: usize,
    /// SliceAddrRs.
    pub addr: i32,
    pub slice_qp: i32,
    pub init_type: usize,
    pub depth_y: u32,
    pub depth_c: u32,
    /// QpY of the current CU, the QG's prediction and the last CU's.
    pub qp_y: i32,
    qp_pred: i32,
    pub last_qp: i32,
    first_qg: bool,
    pub qp_delta_coded: bool,
    pub qp_delta: i32,
    pub log2_qg: u32,
    pub max_merge: usize,
    /// The CTB being decoded: raster address and top-left sample.
    pub ctb_rs: usize,
    pub ctb_x: usize,
    pub ctb_y: usize,
    /// Explicit weights by list and reference: luma, Cb, Cr.
    pub weights: Option<[Vec<[Weight; 3]>; 2]>,
    /// Whether no reference comes after the picture (NoBackwardPredFlag).
    pub no_backward: bool,
    /// IntraPredModeC of the current CU.
    pub chroma_mode: u32,
    pub bypass: bool,
}

impl<'a> Dec<'a> {
    fn new(job: &'a PictureJob, l: &'a Layout, s: &'a mut Scratch, index: usize, addr: i32) -> Self {
        let slice = &job.slices[index];
        let h = &slice.header;
        let (sps, pps) = (&*job.sps, &*job.pps);
        let depth_y = sps.bit_depth_luma;
        let depth_c = sps.bit_depth_chroma;
        let slice_qp = 26 + pps.init_qp_minus26 + h.qp_delta;
        let init_type = match h.kind {
            hevc::I => 0,
            hevc::P => 1 + h.cabac_init as usize,
            _ => 2 - h.cabac_init as usize,
        };
        let weights = h.weights.as_ref().map(|w| {
            let chroma_log2 = (w.luma_log2_denom as i32 + w.delta_chroma_log2_denom).clamp(0, 7) as u32;
            let (sy, sc) = (depth_y - 8, depth_c - 8);
            [0, 1].map(|list| {
                (0..slice.lists[list].len())
                    .map(|i| {
                        let (dw, off) = w.luma.get(list).and_then(|v| v.get(i)).copied().unwrap_or((0, 0));
                        let luma = Weight { w: (1 << w.luma_log2_denom) + dw, o: off << sy, log2: w.luma_log2_denom };
                        let chroma = w.chroma.get(list).and_then(|v| v.get(i)).copied().unwrap_or([(0, 0); 2]);
                        let [cb, cr] = chroma.map(|(dw, doff)| {
                            let weight = (1 << chroma_log2) + dw;
                            let o = (128 + doff - ((128 * weight) >> chroma_log2)).clamp(-128, 127);
                            Weight { w: weight, o: o << sc, log2: chroma_log2 }
                        });
                        [luma, cb, cr]
                    })
                    .collect()
            })
        });
        let poc = job.pic.poc;
        let no_backward = slice.lists.iter().flatten().all(|r| r.poc <= poc);
        let log2_qg = (l.ctb_log2).saturating_sub(pps.diff_cu_qp_delta_depth);
        Self {
            job,
            slice,
            h,
            sps,
            pps,
            l,
            pic: &job.pic,
            s,
            index,
            addr,
            slice_qp,
            init_type,
            depth_y,
            depth_c,
            qp_y: slice_qp,
            qp_pred: slice_qp,
            last_qp: slice_qp,
            first_qg: true,
            qp_delta_coded: false,
            qp_delta: 0,
            bypass: false,
            log2_qg,
            max_merge: 5usize.saturating_sub(h.five_minus_max_num_merge_cand as usize).max(1),
            ctb_rs: 0,
            ctb_x: 0,
            ctb_y: 0,
            weights,
            no_backward,
            chroma_mode: 0,
        }
    }

    #[inline(always)]
    pub fn block(&self, x: usize, y: usize) -> &Block {
        &self.s.blocks[(y >> 2) * self.s.w4 + (x >> 2)]
    }

    /// Whether the luma sample at `xn`, `yn` is decoded and in the slice
    /// and tile of the block at `xc`, `yc` (6.4.1).
    #[inline(always)]
    pub fn available(&self, xc: usize, yc: usize, xn: isize, yn: isize) -> bool {
        if xn < 0 || yn < 0 || xn as usize >= self.l.width || yn as usize >= self.l.height {
            return false;
        }
        let (xn, yn) = (xn as usize, yn as usize);
        if self.l.zs_at(xn, yn) > self.l.zs_at(xc, yc) {
            return false;
        }
        let ctb = self.l.ctb_of(xn, yn);
        self.s.ctb_addr[ctb] == self.addr && self.l.tile[ctb] == self.l.tile[self.ctb_rs]
    }

    /// Motion of the 4x4 block at luma `x`, `y` of this picture.
    #[inline(always)]
    pub fn motion(&self, x: usize, y: usize) -> Motion {
        let at = (y >> 2) * (self.pic.width >> 2) + (x >> 2);
        // SAFETY: This thread writes the picture's motion; nothing else
        // reads it before its rows are published.
        unsafe { self.pic.motion.read(at..at + 1)[0] }
    }

    fn set_blocks(&mut self, x0: usize, y0: usize, size: usize, f: impl Fn(&mut Block)) {
        let w4 = self.s.w4;
        for y in (y0 >> 2)..((y0 + size) >> 2) {
            for b in &mut self.s.blocks[y * w4 + (x0 >> 2)..y * w4 + ((x0 + size) >> 2)] {
                f(b);
            }
        }
    }

    /// The slice segment's CTUs (7.3.8.1).
    fn slice(&mut self) -> Result<(), ()> {
        let l = self.l;
        let total = l.wc * l.hc;
        let first_rs = self.h.address as usize;
        if first_rs >= total || !(-(6 * (self.depth_y as i32 - 8))..=51).contains(&self.slice_qp) {
            return bad();
        }
        let data = &self.slice.data[..];
        let mut ts = l.rs_to_ts[first_rs] as usize;
        let fresh = cabac::contexts(self.init_type, self.slice_qp);
        let mut c = Cabac::new(data, self.slice.start, fresh);
        let mut first = true;
        if self.h.dependent
            && let Some((_, qp)) = self.s.dependent
        {
            self.last_qp = qp;
            self.first_qg = false;
        }
        loop {
            let rs = l.ts_to_rs[ts] as usize;
            let (cx, cy) = (rs % l.wc, rs / l.wc);
            let new_tile = ts == 0 || l.tile[rs] != l.tile[l.ts_to_rs[ts - 1] as usize];
            let row_start = self.pps.entropy_sync && cx == l.tile_x0[cx] as usize;
            self.ctb_rs = rs;
            (self.ctb_x, self.ctb_y) = (cx << l.ctb_log2, cy << l.ctb_log2);
            if !first && (new_tile || row_start) {
                c.start(c.aligned_position());
            }
            if first || new_tile || row_start {
                // The CTB above and to the right, for wavefronts.
                let up = || cx + 1 < l.wc && self.available(self.ctb_x, self.ctb_y, (self.ctb_x + l.ctb) as isize, self.ctb_y as isize - 1);
                c.ctx = if new_tile {
                    fresh
                } else if row_start {
                    match &self.s.wpp {
                        Some(ctx) if up() => *ctx,
                        _ => fresh,
                    }
                } else if self.h.dependent {
                    self.s.dependent.map_or(fresh, |d| d.0)
                } else {
                    fresh
                };
                if new_tile || row_start || (first && !self.h.dependent) {
                    self.first_qg = true;
                }
            }
            first = false;
            self.s.ctb_addr[rs] = self.addr;
            self.s.ctb_slice[rs] = self.index as u16;
            self.sao_syntax(&mut c, cx, cy)?;
            self.quadtree(&mut c, self.ctb_x, self.ctb_y, l.ctb_log2, 0)?;
            let end = c.terminate() == 1;
            if self.pps.entropy_sync && cx == l.tile_x0[cx] as usize + 1 {
                self.s.wpp = Some(c.ctx);
            }
            if c.overrun() {
                return bad();
            }
            self.ctb_done(cy);
            ts += 1;
            if end {
                if self.pps.dependent_slices {
                    self.s.dependent = Some((c.ctx, self.last_qp));
                }
                return Ok(());
            }
            if ts >= total {
                return bad();
            }
            let next = l.ts_to_rs[ts] as usize;
            let nx = next % l.wc;
            let subset = (self.pps.tiles && l.tile[next] != l.tile[rs]) || (self.pps.entropy_sync && nx == l.tile_x0[nx] as usize);
            if subset && c.terminate() != 1 {
                return bad();
            }
        }
    }

    /// One CTB decoded; the filters take the rows that are complete.
    fn ctb_done(&mut self, row: usize) {
        self.s.row_left[row] = self.s.row_left[row].saturating_sub(1);
        if self.s.row_left[row] == 0 {
            filter::rows_decoded(self.job, self.l, self.s);
        }
    }

    pub fn row_complete(s: &Scratch, row: usize) -> bool {
        s.row_left[row] == 0
    }

    /// sao() (7.3.8.3).
    fn sao_syntax(&mut self, c: &mut Cabac, cx: usize, cy: usize) -> Result<(), ()> {
        if !self.h.sao_luma && !self.h.sao_chroma {
            return Ok(());
        }
        let l = self.l;
        let rs = cy * l.wc + cx;
        if cx > 0 {
            let left = rs - 1;
            if self.s.ctb_addr[left] == self.addr && l.tile[left] == l.tile[rs] && c.decision(SAO_MERGE) == 1 {
                self.s.sao[rs] = self.s.sao[left];
                return Ok(());
            }
        }
        if cy > 0 {
            let up = rs - l.wc;
            if self.s.ctb_addr[up] == self.addr && l.tile[up] == l.tile[rs] && c.decision(SAO_MERGE) == 1 {
                self.s.sao[rs] = self.s.sao[up];
                return Ok(());
            }
        }
        let mut sao = Sao::default();
        for ci in 0..3 {
            if (ci == 0 && !self.h.sao_luma) || (ci > 0 && !self.h.sao_chroma) {
                continue;
            }
            if ci == 2 {
                sao.kind[2] = sao.kind[1];
                sao.band[2] = sao.band[1];
            } else if c.decision(SAO_TYPE) == 0 {
                sao.kind[ci] = 0;
            } else {
                sao.kind[ci] = if c.bypass() == 0 { 1 } else { 2 };
            }
            if sao.kind[ci] == 0 {
                continue;
            }
            let depth = if ci == 0 { self.depth_y } else { self.depth_c };
            let max = (1 << (depth.min(10) - 5)) - 1;
            let mut abs = [0i16; 4];
            for a in &mut abs {
                let mut v = 0;
                while v < max && c.bypass() == 1 {
                    v += 1;
                }
                *a = v;
            }
            let scale = depth - depth.min(10);
            if sao.kind[ci] == 1 {
                for (i, a) in abs.iter().enumerate() {
                    let negative = *a != 0 && c.bypass() == 1;
                    sao.offsets[ci][i] = if negative { -*a } else { *a } << scale;
                }
                sao.band[ci] = c.bypass_bits(5) as u8;
            } else {
                sao.offsets[ci] = [abs[0] << scale, abs[1] << scale, -(abs[2] << scale), -(abs[3] << scale)];
                if ci == 0 {
                    sao.band[0] = c.bypass_bits(2) as u8;
                }
                if ci == 1 {
                    sao.band[1] = c.bypass_bits(2) as u8;
                }
            }
        }
        self.s.sao[rs] = sao;
        Ok(())
    }

    /// coding_quadtree() (7.3.8.4).
    fn quadtree(&mut self, c: &mut Cabac, x0: usize, y0: usize, log2: u32, depth: u32) -> Result<(), ()> {
        let size = 1usize << log2;
        let split = if x0 + size <= self.l.width && y0 + size <= self.l.height && log2 > self.sps.log2_min_cb {
            let mut inc = 0;
            if self.available(x0, y0, x0 as isize - 1, y0 as isize) && self.block(x0 - 1, y0).depth as u32 > depth {
                inc += 1;
            }
            if self.available(x0, y0, x0 as isize, y0 as isize - 1) && self.block(x0, y0 - 1).depth as u32 > depth {
                inc += 1;
            }
            c.decision(SPLIT_CU + inc) == 1
        } else {
            log2 > self.sps.log2_min_cb
        };
        if log2 >= self.log2_qg {
            self.qp_delta_coded = false;
            self.qp_delta = 0;
            self.start_qg(x0, y0);
        }
        if split {
            let half = size / 2;
            for (dx, dy) in [(0, 0), (half, 0), (0, half), (half, half)] {
                let (x1, y1) = (x0 + dx, y0 + dy);
                if x1 < self.l.width && y1 < self.l.height {
                    self.quadtree(c, x1, y1, log2 - 1, depth + 1)?;
                }
            }
            Ok(())
        } else {
            self.coding_unit(c, x0, y0, log2, depth)
        }
    }

    /// qPY_PRED of the quantization group at `x`, `y` (8.6.1).
    fn start_qg(&mut self, x: usize, y: usize) {
        if self.first_qg {
            self.last_qp = self.slice_qp;
            self.first_qg = false;
        }
        let prev = self.last_qp;
        let a = if x > self.ctb_x { self.block(x - 1, y).qp as i32 } else { prev };
        let b = if y > self.ctb_y { self.block(x, y - 1).qp as i32 } else { prev };
        self.qp_pred = (a + b + 1) >> 1;
        self.qp_y = self.qp_pred;
    }

    pub fn update_qp(&mut self) {
        let offset = 6 * (self.depth_y as i32 - 8);
        self.qp_y = ((self.qp_pred + self.qp_delta + 52 + 2 * offset) % (52 + offset)) - offset;
    }

    /// coding_unit() (7.3.8.5).
    fn coding_unit(&mut self, c: &mut Cabac, x0: usize, y0: usize, log2: u32, depth: u32) -> Result<(), ()> {
        let size = 1usize << log2;
        self.bypass = self.pps.transquant_bypass && c.decision(BYPASS) == 1;
        self.update_qp();
        let mut skip = false;
        if self.h.kind != hevc::I {
            let mut inc = 0;
            if self.available(x0, y0, x0 as isize - 1, y0 as isize) && self.block(x0 - 1, y0).flags & SKIP != 0 {
                inc += 1;
            }
            if self.available(x0, y0, x0 as isize, y0 as isize - 1) && self.block(x0, y0 - 1).flags & SKIP != 0 {
                inc += 1;
            }
            skip = c.decision(CU_SKIP + inc) == 1;
        }
        let bypass = self.bypass;
        let base = if bypass { NO_FILTER } else { 0 };
        let mut intra = false;
        let mut part = Part::P2Nx2N;
        if skip {
            self.set_blocks(x0, y0, size, |b| *b = Block { flags: SKIP | base, depth: depth as u8, mode: 1, qp: 0 });
            self.prediction_unit(c, x0, y0, size, (x0, y0, size, size), 0, part, true)?;
            self.pu_edges(x0, y0, size, part);
            self.cu_edges(x0, y0, size);
        } else {
            intra = self.h.kind == hevc::I || c.decision(PRED_MODE) == 1;
            if !intra || log2 == self.sps.log2_min_cb {
                part = self.part_mode(c, intra, log2)?;
            }
            let flags = if intra { INTRA | base } else { base };
            self.set_blocks(x0, y0, size, |b| *b = Block { flags, depth: depth as u8, mode: 1, qp: 0 });
            let mut merge_2nx2n = false;
            if intra {
                let pcm = part == Part::P2Nx2N
                    && self.sps.pcm.is_some_and(|p| {
                        log2 >= p.log2_min_size as u32 && log2 <= (p.log2_min_size + p.log2_diff_size) as u32
                    })
                    && c.terminate() == 1;
                if pcm {
                    self.pcm(c, x0, y0, log2)?;
                    self.cu_edges(x0, y0, size);
                    self.finish_cu(x0, y0, size);
                    return Ok(());
                }
                self.intra_modes(c, x0, y0, size, part == Part::NxN)?;
            } else {
                let half = size / 2;
                let quarter = size / 4;
                let pus: &[(usize, usize, usize, usize)] = match part {
                    Part::P2Nx2N => &[(0, 0, size, size)],
                    Part::P2NxN => &[(0, 0, size, half), (0, half, size, half)],
                    Part::Nx2N => &[(0, 0, half, size), (half, 0, half, size)],
                    Part::P2NxnU => &[(0, 0, size, quarter), (0, quarter, size, size - quarter)],
                    Part::P2NxnD => &[(0, 0, size, size - quarter), (0, size - quarter, size, quarter)],
                    Part::NLx2N => &[(0, 0, quarter, size), (quarter, 0, size - quarter, size)],
                    Part::NRx2N => &[(0, 0, size - quarter, size), (size - quarter, 0, quarter, size)],
                    Part::NxN => &[(0, 0, half, half), (half, 0, half, half), (0, half, half, half), (half, half, half, half)],
                };
                for (i, &(dx, dy, w, h)) in pus.iter().enumerate() {
                    let merge = self.prediction_unit(c, x0, y0, size, (x0 + dx, y0 + dy, w, h), i, part, false)?;
                    if i == 0 {
                        merge_2nx2n = merge && part == Part::P2Nx2N;
                    }
                }
                self.pu_edges(x0, y0, size, part);
            }
            let root = intra || merge_2nx2n || c.decision(RQT_ROOT) == 1;
            if root {
                let max_depth = if intra {
                    self.sps.max_transform_depth_intra + (part == Part::NxN) as u32
                } else {
                    self.sps.max_transform_depth_inter
                };
                let cu = CuInfo { x0, y0, intra, part, max_depth };
                self.transform_tree(c, &cu, x0, y0, x0, y0, log2, 0, 0, [true, true])?;
            } else {
                self.cu_edges(x0, y0, size);
            }
        }
        let _ = intra;
        self.finish_cu(x0, y0, size);
        Ok(())
    }

    fn finish_cu(&mut self, x0: usize, y0: usize, size: usize) {
        let qp = self.qp_y as i8;
        self.set_blocks(x0, y0, size, |b| b.qp = qp);
        self.last_qp = self.qp_y;
    }

    /// part_mode (9.3.3.7).
    fn part_mode(&mut self, c: &mut Cabac, intra: bool, log2: u32) -> Result<Part, ()> {
        if c.decision(PART_MODE) == 1 {
            return Ok(Part::P2Nx2N);
        }
        if intra {
            return Ok(Part::NxN);
        }
        let min = log2 == self.sps.log2_min_cb;
        let horizontal = c.decision(PART_MODE + 1) == 1;
        if min {
            if horizontal {
                return Ok(Part::P2NxN);
            }
            if log2 == 3 {
                return Ok(Part::Nx2N);
            }
            return Ok(if c.decision(PART_MODE + 2) == 1 { Part::Nx2N } else { Part::NxN });
        }
        if !self.sps.amp {
            return Ok(if horizontal { Part::P2NxN } else { Part::Nx2N });
        }
        let symmetric = c.decision(PART_MODE + 3) == 1;
        Ok(match (horizontal, symmetric) {
            (true, true) => Part::P2NxN,
            (false, true) => Part::Nx2N,
            (true, false) => {
                if c.bypass() == 0 {
                    Part::P2NxnU
                } else {
                    Part::P2NxnD
                }
            }
            (false, false) => {
                if c.bypass() == 0 {
                    Part::NLx2N
                } else {
                    Part::NRx2N
                }
            }
        })
    }

    /// pcm_sample() and its reconstruction (8.4.4.1).
    fn pcm(&mut self, c: &mut Cabac, x0: usize, y0: usize, log2: u32) -> Result<(), ()> {
        let p = self.sps.pcm.unwrap_or_default();
        let size = 1usize << log2;
        let data = &self.slice.data;
        let mut bit = c.aligned_position() * 8;
        let mut read = |n: u32| -> u16 {
            let mut v = 0u32;
            for _ in 0..n {
                let b = data.get(bit / 8).map_or(0, |byte| (byte >> (7 - bit % 8)) & 1);
                v = (v << 1) | b as u32;
                bit += 1;
            }
            v as u16
        };
        let (dy, dc) = (p.bit_depth_luma as u32, p.bit_depth_chroma as u32);
        let (sy, sc) = (self.depth_y.saturating_sub(dy), self.depth_c.saturating_sub(dc));
        let w = self.pic.width;
        for y in 0..size {
            // SAFETY: Rows of the CTB being decoded aren't published.
            let row = unsafe { self.pic.luma.write((y0 + y) * w + x0..(y0 + y) * w + x0 + size) };
            for v in row {
                *v = read(dy) << sy;
            }
        }
        let cw = w / 2;
        for plane in [&self.pic.cb, &self.pic.cr] {
            for y in 0..size / 2 {
                let at = (y0 / 2 + y) * cw + x0 / 2;
                // SAFETY: As above.
                let row = unsafe { plane.write(at..at + size / 2) };
                for v in row {
                    *v = read(dc) << sc;
                }
            }
        }
        let end = bit.div_ceil(8);
        if end > data.len() {
            return bad();
        }
        c.start(end);
        let extra = if p.loop_filter_disabled { NO_FILTER } else { 0 };
        self.set_blocks(x0, y0, size, |b| b.flags |= PCM | extra);
        Ok(())
    }

    /// The luma prediction modes of the PBs and the chroma mode (8.4.2, 8.4.3).
    fn intra_modes(&mut self, c: &mut Cabac, x0: usize, y0: usize, size: usize, nxn: bool) -> Result<(), ()> {
        let (parts, pb) = if nxn { (4, size / 2) } else { (1, size) };
        let mut prev = [false; 4];
        for p in prev.iter_mut().take(parts) {
            *p = c.decision(PREV_INTRA) == 1;
        }
        let mut first = 0;
        for (i, &flag) in prev.iter().enumerate().take(parts) {
            let (x, y) = (x0 + (i % 2) * pb, y0 + (i / 2) * pb);
            let cand = |this: &Self, xn: isize, yn: isize, above: bool| -> u32 {
                if !this.available(x, y, xn, yn) {
                    return intra::DC;
                }
                let b = this.block(xn as usize, yn as usize);
                if b.flags & INTRA == 0 || b.flags & PCM != 0 || (above && (yn as usize) < this.ctb_y) {
                    return intra::DC;
                }
                b.mode as u32
            };
            let a = cand(self, x as isize - 1, y as isize, false);
            let b = cand(self, x as isize, y as isize - 1, true);
            let mut list = if a == b {
                if a < 2 { [intra::PLANAR, intra::DC, 26] } else { [a, 2 + ((a + 29) % 32), 2 + ((a - 2 + 1) % 32)] }
            } else {
                let third = if a != intra::PLANAR && b != intra::PLANAR {
                    intra::PLANAR
                } else if a != intra::DC && b != intra::DC {
                    intra::DC
                } else {
                    26
                };
                [a, b, third]
            };
            let mode = if flag {
                let idx = if c.bypass() == 0 {
                    0
                } else if c.bypass() == 0 {
                    1
                } else {
                    2
                };
                list[idx]
            } else {
                let mut mode = c.bypass_bits(5);
                list.sort_unstable();
                for m in list {
                    if mode >= m {
                        mode += 1;
                    }
                }
                mode
            };
            if i == 0 {
                first = mode;
            }
            self.set_blocks(x, y, pb, |b| b.mode = mode as u8);
        }
        let chroma = if c.decision(INTRA_CHROMA) == 0 { 4 } else { c.bypass_bits(2) };
        self.chroma_mode = match chroma {
            4 => first,
            n => {
                let m = [intra::PLANAR, 26, 10, intra::DC][n as usize];
                if m == first { 34 } else { m }
            }
        };
        Ok(())
    }
}

/// PartMode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Part {
    P2Nx2N,
    P2NxN,
    Nx2N,
    NxN,
    P2NxnU,
    P2NxnD,
    NLx2N,
    NRx2N,
}

/// The coding unit a transform tree belongs to.
pub(super) struct CuInfo {
    pub x0: usize,
    pub y0: usize,
    pub intra: bool,
    pub part: Part,
    pub max_depth: u32,
}

