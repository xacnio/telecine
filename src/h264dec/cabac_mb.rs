//! Macroblocks with CABAC entropy coding: binarisations (9.3.2) and
//! context index increments (9.3.3.1).

use super::cabac::Cabac;
use super::picture::*;
use super::slice::*;
use super::tables::{LAST8, SIG8_FRAME};
use crate::h264;

/// Bit of a chroma AC block's coded_block_flag in [`MbInfo::cbf`].
fn ac_bit(p: usize, blk: usize) -> u32 {
    CBF_CHROMA_AC << (p * 4 + blk)
}

/// Context offsets of coded_block_flag, significant_coeff_flag,
/// last_significant_coeff_flag and coeff_abs_level_minus1 by block
/// category, frame coding.
const CBF: [usize; 5] = [85, 89, 93, 97, 101];
const SIG: [usize; 6] = [105, 120, 134, 149, 152, 402];
const LAST: [usize; 6] = [166, 181, 195, 210, 213, 417];
const ABS: [usize; 6] = [227, 237, 247, 257, 266, 426];

/// The coefficients of one block in category `cat` with `max` of them,
/// into `levels` (zeroed); coded_block_flag is already read.
fn block(c: &mut Cabac, cat: usize, max: usize, levels: &mut [i32]) -> Result<()> {
    let mut pos = [0u8; 64];
    let mut n = 0;
    let mut i = 0;
    let mut ended = false;
    while i + 1 < max {
        let (sig, last) = match cat {
            3 => (i.min(2), i.min(2)),
            5 => (SIG8_FRAME[i] as usize, LAST8[i] as usize),
            _ => (i, i),
        };
        if c.decision(SIG[cat] + sig) == 1 {
            pos[n] = i as u8;
            n += 1;
            if c.decision(LAST[cat] + last) == 1 {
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
    let abs = ABS[cat];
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

impl Elements for Arith<'_, '_> {
    fn ref_idx(&mut self, d: &Decoder, list: usize, bx: usize, by: usize, max: u32) -> Result<i8> {
        let cond = |x: i32, y: i32| -> usize {
            match d.locate(x, y) {
                None => 0,
                Some((None, blk)) => (d.cur.ref_ctx[list] >> b8(blk)) as usize & 1,
                Some((Some(a), blk)) => (d.mbinfo(a).ref_ctx[list] >> b8(blk)) as usize & 1,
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

    fn mvd(&mut self, d: &Decoder, list: usize, bx: usize, by: usize) -> Result<[i32; 2]> {
        let abs = |x: i32, y: i32| -> [u32; 2] {
            match d.locate(x, y) {
                None => [0, 0],
                Some((None, blk)) => d.mvd_cur[list][blk].map(u32::from),
                Some((Some(a), blk)) => d.scratch.mvd[a][list][blk].map(u32::from),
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

impl Decoder<'_> {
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

    fn mb_type(&self, s: &SliceState, c: &mut Cabac) -> Result<u32> {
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

    fn sub_type(s: &SliceState, c: &mut Cabac) -> u32 {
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

    pub(super) fn cabac_mb(&mut self, s: &SliceState, c: &mut Cabac) -> Result<()> {
        if s.kind != h264::I {
            let off = if s.kind == h264::B { 24 } else { 11 };
            let inc = self.avail(A, |m| m.flags & SKIP == 0) + self.avail(B, |m| m.flags & SKIP == 0);
            if c.decision(off + inc) == 1 {
                self.mb.kind = if s.kind == h264::B { Kind::BSkip } else { Kind::PSkip };
                self.last_dqp = false;
                return Ok(());
            }
        }
        let t = self.mb_type(s, c)?;
        self.set_type(s, t)?;
        let kind = self.mb.kind;
        if kind == Kind::Pcm {
            let pos = c.aligned_position();
            self.mb.pcm = Some(pos);
            c.start(pos + if s.chroma { 384 } else { 256 });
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
        if matches!(kind, Kind::INxN | Kind::I16) && s.chroma {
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
            self.mb.cbp = self.cbp(s, c);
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
            self.apply_qp_delta(dqp);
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

    fn cbp(&self, s: &SliceState, c: &mut Cabac) -> u8 {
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
        if !s.chroma {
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
            if k > 52 {
                return bad();
            }
        }
        Ok(if k & 1 == 1 { (k + 1) / 2 } else { -(k / 2) })
    }

    /// coded_block_flag condition of a neighbouring block whose bit in
    /// [`MbInfo::cbf`] is `bit`: `None` when its macroblock is unavailable.
    fn cbf_cond(&self, nb: Option<(Option<usize>, u32)>) -> usize {
        let intra = matches!(self.mb.kind, Kind::INxN | Kind::I16);
        match nb {
            None => intra as usize,
            Some((None, bit)) => (self.cur.cbf & bit != 0) as usize,
            Some((Some(a), bit)) => (self.mbinfo(a).cbf & bit != 0) as usize,
        }
    }

    fn luma_cbf_inc(&self, blk: usize) -> usize {
        let (bx, by) = ((blk % 4) as i32, (blk / 4) as i32);
        let at = |x: i32, y: i32| self.locate(x, y).map(|(mb, b)| (mb, 1u32 << b));
        self.cbf_cond(at(bx - 1, by)) + 2 * self.cbf_cond(at(bx, by - 1))
    }

    fn mb_cbf_inc(&self, bit: u32) -> usize {
        let at = |n: usize| self.nbs[n].map(|a| (Some(a), bit));
        self.cbf_cond(at(A)) + 2 * self.cbf_cond(at(B))
    }

    fn chroma_cbf_inc(&self, p: usize, blk: usize) -> usize {
        let (cx, cy) = (blk % 2, blk / 2);
        let a = if cx > 0 { Some((None, ac_bit(p, blk - 1))) } else { self.nbs[A].map(|m| (Some(m), ac_bit(p, blk + 1))) };
        let b = if cy > 0 { Some((None, ac_bit(p, blk - 2))) } else { self.nbs[B].map(|m| (Some(m), ac_bit(p, blk + 2))) };
        self.cbf_cond(a) + 2 * self.cbf_cond(b)
    }

    fn residual_cabac(&mut self, s: &SliceState, c: &mut Cabac) -> Result<()> {
        let qp = self.qp as usize;
        let i16 = self.mb.kind == Kind::I16;
        if i16 && c.decision(CBF[0] + self.mb_cbf_inc(CBF_LUMA_DC)) == 1 {
            let mut dc = [0i32; 16];
            block(c, 0, 16, &mut dc)?;
            self.place_luma_dc(&dc);
            self.cur.cbf |= CBF_LUMA_DC;
        }
        let list = self.list4(0);
        let cbp = self.mb.cbp;
        for q in 0..4 {
            if cbp & (1 << q) == 0 {
                continue;
            }
            if self.mb.transform8 {
                let mut levels = [0i32; 64];
                block(c, 5, 64, &mut levels)?;
                let list8 = if self.mb.kind == Kind::INxN { 0 } else { 1 };
                self.place8(&levels, q, list8, qp);
                self.cur.cbf |= 0x33 << ((q & 1) * 2 + (q >> 1) * 8);
                continue;
            }
            for k in 0..4 {
                let blk = BLK[q * 4 + k];
                let cat = if i16 { 1 } else { 2 };
                if c.decision(CBF[cat] + self.luma_cbf_inc(blk)) == 0 {
                    continue;
                }
                let mut l = [0i32; 16];
                if i16 {
                    block(c, 1, 15, &mut l[..15])?;
                    self.place4(&l[..15], 1, list, qp, Target::Luma(blk));
                } else {
                    block(c, 2, 16, &mut l)?;
                    self.place4(&l, 0, list, qp, Target::Luma(blk));
                }
                self.cur.cbf |= 1 << blk;
            }
        }
        if s.chroma && cbp >> 4 != 0 {
            let intra = matches!(self.mb.kind, Kind::INxN | Kind::I16);
            for p in 0..2 {
                let bit = CBF_CHROMA_DC << p;
                if c.decision(CBF[3] + self.mb_cbf_inc(bit)) == 1 {
                    let mut dc = [0i32; 4];
                    block(c, 3, 4, &mut dc)?;
                    self.place_chroma_dc(s, &dc, p, intra);
                    self.cur.cbf |= bit;
                }
            }
            if cbp >> 4 == 2 {
                for p in 0..2 {
                    let qpc = self.qpc(s, p);
                    let list = self.list4(1 + p);
                    for blk in 0..4 {
                        if c.decision(CBF[4] + self.chroma_cbf_inc(p, blk)) == 0 {
                            continue;
                        }
                        let mut l = [0i32; 15];
                        block(c, 4, 15, &mut l)?;
                        self.place4(&l, 1, list, qpc, Target::Chroma(p, blk));
                        self.cur.cbf |= ac_bit(p, blk);
                    }
                }
            }
        }
        self.finish_residual();
        Ok(())
    }
}
