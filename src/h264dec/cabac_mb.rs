//! Macroblocks with CABAC entropy coding: binarisations (9.3.2) and
//! context index increments (9.3.3.1).

use super::cabac::Cabac;
use super::picture::*;
use super::slice::*;
use super::tables::{LAST8, SIG8_FIELD, SIG8_FRAME};
use crate::h264;

/// Context offsets by ctxBlockCat (Table 9-34 with ctxBlockCatOffset):
/// coded_block_flag, significant_coeff_flag, last_significant_coeff_flag
/// and coeff_abs_level_minus1, then significant_coeff_flag and
/// last_significant_coeff_flag of field coding.
const CTX: [[usize; 6]; 14] = [
    [85, 105, 166, 227, 277, 338],
    [89, 120, 181, 237, 292, 353],
    [93, 134, 195, 247, 306, 367],
    [97, 149, 210, 257, 321, 382],
    [101, 152, 213, 266, 324, 385],
    [1012, 402, 417, 426, 436, 451],
    [460, 484, 572, 952, 776, 864],
    [464, 499, 587, 962, 791, 879],
    [468, 513, 601, 972, 805, 893],
    [1016, 660, 690, 708, 675, 699],
    [472, 528, 616, 982, 820, 908],
    [476, 543, 631, 992, 835, 923],
    [480, 557, 645, 1002, 849, 937],
    [1020, 718, 748, 766, 733, 757],
];

/// Block categories of luma and of 4:4:4 Cb and Cr: Intra_16x16 DC,
/// Intra_16x16 AC, 4x4 and 8x8.
const CATS: [[usize; 4]; 3] = [[0, 1, 2, 5], [6, 7, 8, 9], [10, 11, 12, 13]];

/// The coefficients of one block in category `cat` with `max` of them,
/// into `levels` (zeroed); coded_block_flag is already read. `field`
/// picks the contexts of field macroblocks, `dc_shift` is log2 NumC8x8
/// for chroma DC.
fn block(c: &mut Cabac, cat: usize, max: usize, levels: &mut [i32], field: bool, dc_shift: u32) -> Result<()> {
    let ctx = &CTX[cat];
    let (sig_base, last_base) = if field { (ctx[4], ctx[5]) } else { (ctx[1], ctx[2]) };
    let wide = max == 64;
    let sig8 = if field { &SIG8_FIELD } else { &SIG8_FRAME };
    let mut pos = [0u8; 64];
    let mut n = 0;
    let mut i = 0;
    let mut ended = false;
    while i + 1 < max {
        let (sig, last) = if wide {
            (sig8[i] as usize, LAST8[i] as usize)
        } else if cat == 3 {
            let k = (i >> dc_shift).min(2);
            (k, k)
        } else {
            (i, i)
        };
        if c.decision(sig_base + sig) == 1 {
            pos[n] = i as u8;
            n += 1;
            if c.decision(last_base + last) == 1 {
                ended = true;
                break;
            }
        }
        i += 1;
    }
    if !ended {
        pos[n] = (max - 1) as u8;
        n += 1;
    }
    let abs = ctx[3];
    let cap = 4 - (cat == 3) as u32;
    let (mut gt1, mut eq1) = (0u32, 0u32);
    for &p in pos[..n].iter().rev() {
        let first = if gt1 != 0 { 0 } else { (1 + eq1).min(4) };
        let v = if c.decision(abs + first as usize) == 0 {
            eq1 += 1;
            1
        } else {
            let ctx = abs + 5 + gt1.min(cap) as usize;
            let mut k = 1u32;
            while k < 14 && c.decision(ctx) == 1 {
                k += 1;
            }
            if k == 14 {
                let mut e = 0;
                while c.bypass() == 1 {
                    k += 1 << e;
                    e += 1;
                    if e > 24 {
                        return bad();
                    }
                }
                while e > 0 {
                    e -= 1;
                    k += c.bypass() << e;
                }
            }
            gt1 += 1;
            k as i32 + 1
        };
        levels[p as usize] = if c.bypass() == 1 { -v } else { v };
    }
    Ok(())
}

struct Arith<'c, 'a>(&'c mut Cabac<'a>);

impl<T: Sample> Elements<T> for Arith<'_, '_> {
    fn ref_idx(&mut self, d: &Decoder<T>, list: usize, bx: usize, by: usize, max: u32) -> Result<i8> {
        let cond = |x: i32, y: i32| -> usize {
            match d.locate(x, y) {
                None => 0,
                Some((None, blk)) => (d.cur.ref_ctx[list] >> b8(blk)) as usize & 1,
                Some((Some(a), blk)) => {
                    let m = d.mbinfo(a);
                    // A frame macroblock counts a field neighbour's index
                    // above 1 (9.3.3.1.1.6); the high bits hold those.
                    let shift = if d.mbaff && !d.field && m.flags & FIELD != 0 { 4 } else { 0 };
                    (m.ref_ctx[list] >> (b8(blk) + shift)) as usize & 1
                }
            }
        };
        let (x, y) = (bx as i32, by as i32);
        let c = &mut *self.0;
        if c.decision(54 + cond(x - 1, y) + 2 * cond(x, y - 1)) == 0 {
            return Ok(0);
        }
        let mut v = 1;
        let mut ctx = 54 + 4;
        while c.decision(ctx) == 1 {
            v += 1;
            ctx = 54 + 5;
            if v > max {
                return bad();
            }
        }
        if v > max {
            return bad();
        }
        Ok(v as i8)
    }

    fn mvd(&mut self, d: &Decoder<T>, list: usize, bx: usize, by: usize) -> Result<[i32; 2]> {
        let abs = |x: i32, y: i32| -> [u32; 2] {
            match d.locate(x, y) {
                None => [0, 0],
                Some((None, blk)) => d.mvd_cur[list][blk].map(u32::from),
                Some((Some(a), blk)) => {
                    let [h, v] = d.scratch.mvd[a][list][blk].map(u32::from);
                    // Vertical differences in the current macroblock's lines.
                    match (d.mbaff, d.field, d.mbinfo(a).flags & FIELD != 0) {
                        (true, false, true) => [h, v * 2],
                        (true, true, false) => [h, v / 2],
                        _ => [h, v],
                    }
                }
            }
        };
        let (x, y) = (bx as i32, by as i32);
        let (a, b) = (abs(x - 1, y), abs(x, y - 1));
        let mut out = [0i32; 2];
        for comp in 0..2 {
            let off = if comp == 0 { 40 } else { 47 };
            let sum = a[comp] + b[comp];
            let inc = if sum < 3 {
                0
            } else if sum <= 32 {
                1
            } else {
                2
            };
            out[comp] = mvd_comp(self.0, off, inc)?;
        }
        Ok(out)
    }
}

/// One mvd component: UEG3, signed, uCoff 9.
fn mvd_comp(c: &mut Cabac, off: usize, inc: usize) -> Result<i32> {
    if c.decision(off + inc) == 0 {
        return Ok(0);
    }
    let mut v = 1u32;
    let mut ctx = 3;
    while v < 9 && c.decision(off + ctx) == 1 {
        v += 1;
        if ctx < 6 {
            ctx += 1;
        }
    }
    if v >= 9 {
        let mut k = 3;
        while c.bypass() == 1 {
            v += 1 << k;
            k += 1;
            if k > 24 {
                return bad();
            }
        }
        while k > 0 {
            k -= 1;
            v += c.bypass() << k;
        }
    }
    Ok(if c.bypass() == 1 { -(v as i32) } else { v as i32 })
}

impl<T: Sample> Decoder<'_, T> {
    fn avail(&self, n: usize, f: impl Fn(&MbInfo) -> bool) -> usize {
        self.nb(n).is_some_and(f) as usize
    }

    /// mb_type of an intra macroblock: prefix in I slices at offset 3,
    /// suffix in P and B slices at 17 and 32.
    fn intra_type(&self, c: &mut Cabac, off: usize) -> u32 {
        let prefix = off == 3;
        let first = if prefix {
            3 + self.avail(A, |m| m.flags & INTRA_NXN == 0) + self.avail(B, |m| m.flags & INTRA_NXN == 0)
        } else {
            off
        };
        if c.decision(first) == 0 {
            return 0;
        }
        if c.terminate() == 1 {
            return 25;
        }
        let (luma, chroma_nz, chroma2, mode1, mode2) = if prefix { (3 + 3, 3 + 4, 3 + 5, 3 + 6, 3 + 7) } else { (off + 1, off + 2, off + 2, off + 3, off + 3) };
        let luma = c.decision(luma);
        let chroma = if c.decision(chroma_nz) == 1 { 1 + c.decision(chroma2) } else { 0 };
        let mode = c.decision(mode1) << 1 | c.decision(mode2);
        1 + mode + 4 * chroma + 12 * luma
    }

    fn mb_type(&self, s: &SliceState<T>, c: &mut Cabac) -> Result<u32> {
        Ok(match s.kind {
            h264::I => self.intra_type(c, 3),
            h264::P => {
                if c.decision(14) == 1 {
                    5 + self.intra_type(c, 17)
                } else if c.decision(15) == 0 {
                    if c.decision(16) == 0 { 0 } else { 3 }
                } else if c.decision(17) == 1 {
                    1
                } else {
                    2
                }
            }
            _ => {
                let inc = self.avail(A, |m| m.flags & DIRECT == 0) + self.avail(B, |m| m.flags & DIRECT == 0);
                if c.decision(27 + inc) == 0 {
                    0
                } else if c.decision(27 + 3) == 0 {
                    1 + c.decision(27 + 5)
                } else {
                    let mut bits = c.decision(27 + 4);
                    for _ in 0..3 {
                        bits = bits << 1 | c.decision(27 + 5);
                    }
                    match bits {
                        0..=7 => bits + 3,
                        13 => 23 + self.intra_type(c, 32),
                        14 => 11,
                        15 => 22,
                        _ => ((bits << 1) | c.decision(27 + 5)) - 4,
                    }
                }
            }
        })
    }

    fn sub_type(s: &SliceState<T>, c: &mut Cabac) -> u32 {
        if s.kind == h264::P {
            if c.decision(21) == 1 {
                0
            } else if c.decision(22) == 0 {
                1
            } else if c.decision(23) == 1 {
                2
            } else {
                3
            }
        } else if c.decision(36) == 0 {
            0
        } else if c.decision(37) == 0 {
            1 + c.decision(39)
        } else if c.decision(38) == 1 {
            if c.decision(39) == 1 {
                11 + c.decision(39)
            } else {
                7 + (c.decision(39) << 1 | c.decision(39))
            }
        } else {
            3 + (c.decision(39) << 1 | c.decision(39))
        }
    }

    pub(super) fn cabac_mb(&mut self, s: &SliceState<T>, c: &mut Cabac) -> Result<()> {
        if s.kind != h264::I && self.cabac_skip(s, c) {
            self.mb.kind = if s.kind == h264::B { Kind::BSkip } else { Kind::PSkip };
            self.last_dqp = false;
            return Ok(());
        }
        self.cabac_layer(s, c)
    }

    /// mb_skip_flag.
    pub(super) fn cabac_skip(&self, s: &SliceState<T>, c: &mut Cabac) -> bool {
        let off = if s.kind == h264::B { 24 } else { 11 };
        let inc = self.avail(A, |m| m.flags & SKIP == 0) + self.avail(B, |m| m.flags & SKIP == 0);
        c.decision(off + inc) == 1
    }

    /// A macroblock not skipped, from mb_type on.
    pub(super) fn cabac_layer(&mut self, s: &SliceState<T>, c: &mut Cabac) -> Result<()> {
        let t = self.mb_type(s, c)?;
        self.set_type(s, t)?;
        let kind = self.mb.kind;
        if kind == Kind::Pcm {
            let pos = c.aligned_position();
            self.mb.pcm = Some(pos);
            c.start(pos + self.pcm_bytes());
            self.last_dqp = false;
            return Ok(());
        }
        let mut small = false;
        if kind == Kind::Inter && self.mb.shape == P8X8 {
            for q in 0..4 {
                let t = Self::sub_type(s, c);
                self.set_sub(s, q, t)?;
                let sub = self.mb.subs[q];
                small |= if sub == SDIRECT { !s.direct_8x8 } else { sub != S8X8 };
            }
            self.inter_syntax(s, &mut Arith(c))?;
        } else if kind == Kind::INxN {
            if s.transform_8x8_mode {
                self.mb.transform8 = self.transform_flag(c) == 1;
            }
            let count = if self.mb.transform8 { 4 } else { 16 };
            for m in self.mb.intra.iter_mut().take(count) {
                *m = if c.decision(68) == 1 {
                    -1
                } else {
                    (c.decision(69) | c.decision(69) << 1 | c.decision(69) << 2) as i8
                };
            }
            self.intra_modes(s)?;
        } else if kind == Kind::Inter {
            self.inter_syntax(s, &mut Arith(c))?;
        }
        if matches!(kind, Kind::INxN | Kind::I16) && self.chroma() {
            let inc = self.avail(A, |m| m.chroma_mode != 0) + self.avail(B, |m| m.chroma_mode != 0);
            let mode = if c.decision(64 + inc) == 0 {
                0
            } else if c.decision(64 + 3) == 0 {
                1
            } else {
                2 + c.decision(64 + 3)
            };
            self.mb.chroma_mode = mode as u8;
            self.cur.chroma_mode = mode as u8;
        }
        if kind != Kind::I16 {
            self.mb.cbp = self.cbp(c);
            if self.mb.cbp & 15 != 0
                && s.transform_8x8_mode
                && kind != Kind::INxN
                && !small
                && (kind != Kind::BDirect || s.direct_8x8)
            {
                self.mb.transform8 = self.transform_flag(c) == 1;
            }
        }
        if self.mb.cbp != 0 || kind == Kind::I16 {
            let dqp = self.qp_delta(c)?;
            self.apply_qp_delta(dqp)?;
            self.residual_cabac(s, c)?;
        } else {
            self.last_dqp = false;
        }
        Ok(())
    }

    fn transform_flag(&self, c: &mut Cabac) -> u32 {
        let inc = self.avail(A, |m| m.flags & TRANSFORM_8X8 != 0) + self.avail(B, |m| m.flags & TRANSFORM_8X8 != 0);
        c.decision(399 + inc)
    }

    fn cbp(&self, c: &mut Cabac) -> u8 {
        let mut luma = 0u8;
        for q in 0..4 {
            let (bx, by) = ((q & 1) * 2, (q >> 1) * 2);
            let cond = |x: i32, y: i32, luma: u8| -> usize {
                match self.locate(x, y) {
                    None => 0,
                    Some((None, blk)) => ((luma >> b8(blk)) & 1 == 0) as usize,
                    Some((Some(a), blk)) => ((self.mbinfo(a).cbp >> b8(blk)) & 1 == 0) as usize,
                }
            };
            let inc = cond(bx - 1, by, luma) + 2 * cond(bx, by - 1, luma);
            luma |= (c.decision(73 + inc) as u8) << q;
        }
        if !self.chroma() {
            return luma;
        }
        let cond = |n: usize, bin: u32| self.avail(n, |m| if bin == 0 { m.cbp >> 4 != 0 } else { m.cbp >> 4 == 2 });
        if c.decision(77 + cond(A, 0) + 2 * cond(B, 0)) == 0 {
            return luma;
        }
        let chroma = 1 + c.decision(77 + 4 + cond(A, 1) + 2 * cond(B, 1)) as u8;
        luma | chroma << 4
    }

    fn qp_delta(&self, c: &mut Cabac) -> Result<i32> {
        if c.decision(60 + self.last_dqp as usize) == 0 {
            return Ok(0);
        }
        let mut k = 1;
        let mut ctx = 60 + 2;
        while c.decision(ctx) == 1 {
            k += 1;
            ctx = 60 + 3;
            if k > 128 {
                return bad();
            }
        }
        Ok(if k & 1 == 1 { (k + 1) / 2 } else { -(k / 2) })
    }

    /// coded_block_flag condition of a neighbouring block whose bit in
    /// [`MbInfo::cbf`] is `bit`: `None` when its macroblock is unavailable.
    fn cbf_cond(&self, nb: Option<(Option<usize>, u64)>) -> usize {
        let intra = matches!(self.mb.kind, Kind::INxN | Kind::I16);
        match nb {
            None => intra as usize,
            Some((None, bit)) => (self.cur.cbf & bit != 0) as usize,
            Some((Some(a), bit)) => (self.mbinfo(a).cbf & bit != 0) as usize,
        }
    }

    fn luma_cbf_inc(&self, p: usize, blk: usize) -> usize {
        let (bx, by) = ((blk % 4) as i32, (blk / 4) as i32);
        let at = |x: i32, y: i32| self.locate(x, y).map(|(mb, b)| (mb, cbf_blk(p, b)));
        self.cbf_cond(at(bx - 1, by)) + 2 * self.cbf_cond(at(bx, by - 1))
    }

    /// 8x8 blocks take their neighbours' 8x8 blocks only.
    fn cbf8_inc(&self, p: usize, q: usize) -> usize {
        let intra = matches!(self.mb.kind, Kind::INxN | Kind::I16);
        let cond = |x: i32, y: i32| match self.locate(x, y) {
            None => intra as usize,
            Some((None, b)) => (self.cur.cbf & cbf_blk(p, b) != 0) as usize,
            Some((Some(a), b)) => {
                let m = self.mbinfo(a);
                if m.flags & PCM != 0 {
                    1
                } else {
                    (m.flags & TRANSFORM_8X8 != 0 && m.cbf & cbf_blk(p, b) != 0) as usize
                }
            }
        };
        let (bx, by) = (((q & 1) * 2) as i32, ((q >> 1) * 2) as i32);
        cond(bx - 1, by) + 2 * cond(bx, by - 1)
    }

    fn mb_cbf_inc(&self, bit: u64) -> usize {
        let at = |n: usize| self.nbs[n].map(|a| (Some(a), bit));
        self.cbf_cond(at(A)) + 2 * self.cbf_cond(at(B))
    }

    /// Chroma AC blocks sit two to a row, `ch / 4` rows.
    fn chroma_cbf_inc(&self, p: usize, blk: usize) -> usize {
        let at = |left: bool| self.chroma_nb(blk, left).map(|(mb, b)| (mb, cbf_blk(1 + p, b)));
        self.cbf_cond(at(true)) + 2 * self.cbf_cond(at(false))
    }

    /// Luma, or a 4:4:4 chroma plane `p` coded like it.
    fn residual_plane_cabac(&mut self, s: &SliceState<T>, c: &mut Cabac, p: usize) -> Result<()> {
        let cats = CATS[p];
        let qp = self.qp_plane(s, p);
        let i16 = self.mb.kind == Kind::I16;
        let field = self.field;
        if i16 && c.decision(CTX[cats[0]][0] + self.mb_cbf_inc(cbf_dc(p))) == 1 {
            let mut dc = [0i32; 16];
            block(c, cats[0], 16, &mut dc, field, 0)?;
            self.place_luma_dc(s, &dc, p);
            self.cur.cbf |= cbf_dc(p);
        }
        let list = self.list4(p);
        let cbp = self.mb.cbp;
        for q in 0..4 {
            if cbp & (1 << q) == 0 {
                continue;
            }
            if self.mb.transform8 {
                // Only 4:4:4 codes the flag of 8x8 blocks.
                if self.cat != 3 || c.decision(CTX[cats[3]][0] + self.cbf8_inc(p, q)) == 1 {
                    let mut levels = [0i32; 64];
                    block(c, cats[3], 64, &mut levels, field, 0)?;
                    let list8 = self.list8(p);
                    self.place8(&levels, q, list8, qp, p);
                    self.cur.cbf |= 0x33 * cbf_blk(p, (q & 1) * 2 + (q >> 1) * 8);
                }
                continue;
            }
            for k in 0..4 {
                let blk = BLK[q * 4 + k];
                let cat = if i16 { cats[1] } else { cats[2] };
                if c.decision(CTX[cat][0] + self.luma_cbf_inc(p, blk)) == 0 {
                    continue;
                }
                let mut l = [0i32; 16];
                if i16 {
                    block(c, cat, 15, &mut l[..15], field, 0)?;
                    self.place4(&l[..15], 1, list, qp, p, blk);
                } else {
                    block(c, cat, 16, &mut l, field, 0)?;
                    self.place4(&l, 0, list, qp, p, blk);
                }
                self.cur.cbf |= cbf_blk(p, blk);
            }
        }
        Ok(())
    }

    fn residual_cabac(&mut self, s: &SliceState<T>, c: &mut Cabac) -> Result<()> {
        for p in 0..self.luma_planes() {
            self.residual_plane_cabac(s, c, p)?;
        }
        let cbp = self.mb.cbp;
        let field = self.field;
        if self.chroma() && cbp >> 4 != 0 {
            // 4 DC levels and 4 blocks a plane for 4:2:0, 8 for 4:2:2.
            let n = self.ch / 2;
            let dc_shift = (n == 8) as u32;
            for p in 0..2 {
                let bit = cbf_dc(1 + p);
                if c.decision(CTX[3][0] + self.mb_cbf_inc(bit)) == 1 {
                    let mut dc = [0i32; 8];
                    block(c, 3, n, &mut dc[..n], field, dc_shift)?;
                    self.place_chroma_dc(s, &dc, p);
                    self.cur.cbf |= bit;
                }
            }
            if cbp >> 4 == 2 {
                for p in 0..2 {
                    let qpc = self.qpc(s, p);
                    let list = self.list4(1 + p);
                    for blk in 0..n {
                        if c.decision(CTX[4][0] + self.chroma_cbf_inc(p, blk)) == 0 {
                            continue;
                        }
                        let mut l = [0i32; 15];
                        block(c, 4, 15, &mut l, field, 0)?;
                        self.place4(&l, 1, list, qpc, 1 + p, blk);
                        self.cur.cbf |= cbf_blk(1 + p, blk);
                    }
                }
            }
        }
        self.finish_residual();
        Ok(())
    }
}
