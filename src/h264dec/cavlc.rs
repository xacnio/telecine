//! Macroblocks with CAVLC entropy coding (7.3.5, 9.2).

use super::bits::{tables, Reader};
use super::picture::Sample;
use super::slice::*;
use super::tables::{CBP_INTER, CBP_INTER_MONO, CBP_INTRA, CBP_INTRA_MONO};
use super::Error;
use crate::h264;

/// 9.2: one residual block of at most `max` coefficients into `levels`
/// (zeroed), with `nc` the predicted coefficient count, -1 for 4:2:0
/// chroma DC and -2 for 4:2:2. Returns TotalCoeff.
fn block(r: &mut Reader, nc: i32, max: usize, levels: &mut [i32]) -> Result<u8> {
    let t = tables();
    let table = match nc {
        -2 => 5,
        -1 => 4,
        0..=1 => 0,
        2..=3 => 1,
        4..=7 => 2,
        _ => 3,
    };
    let sym = t.coeff_token[table].read(r).ok_or(Error::Bad)?;
    let (total, ones) = ((sym >> 2) as usize, (sym & 3) as usize);
    if total == 0 {
        return Ok(0);
    }
    if total > max {
        return bad();
    }
    let mut level = [0i32; 16];
    let mut suffix_length = if total > 10 && ones < 3 { 1 } else { 0 };
    for (i, l) in level.iter_mut().enumerate().take(total) {
        if i < ones {
            *l = 1 - 2 * r.bit() as i32;
            continue;
        }
        let prefix = r.peek().leading_zeros();
        if prefix > 25 {
            return bad();
        }
        r.skip(prefix + 1);
        let mut code = (prefix.min(15) << suffix_length) as i32;
        let size = if prefix == 14 && suffix_length == 0 {
            4
        } else if prefix >= 15 {
            prefix - 3
        } else {
            suffix_length
        };
        if size > 0 {
            code += r.bits(size) as i32;
        }
        if prefix >= 15 && suffix_length == 0 {
            code += 15;
        }
        if prefix >= 16 {
            code += (1 << (prefix - 3)) - 4096;
        }
        if i == ones && ones < 3 {
            code += 2;
        }
        *l = if code & 1 == 0 { (code + 2) >> 1 } else { (-code - 1) >> 1 };
        if suffix_length == 0 {
            suffix_length = 1;
        }
        if l.abs() > (3 << (suffix_length - 1)) && suffix_length < 6 {
            suffix_length += 1;
        }
    }
    let mut zeros = if total < max {
        let tz = match nc {
            -1 => &t.total_zeros_dc,
            -2 => &t.total_zeros_dc422,
            _ => &t.total_zeros,
        };
        tz[total - 1].read(r).ok_or(Error::Bad)? as usize
    } else {
        0
    };
    if total + zeros > max {
        return bad();
    }
    // Coefficients from the last one back.
    let mut pos = total + zeros;
    for (i, &l) in level.iter().enumerate().take(total) {
        pos -= 1;
        levels[pos] = l;
        if i + 1 < total && zeros > 0 {
            let run = t.run_before[zeros.min(7) - 1].read(r).ok_or(Error::Bad)? as usize;
            if run > zeros {
                return bad();
            }
            zeros -= run;
            pos -= run;
        }
    }
    Ok(total as u8)
}

struct Vlc<'r, 'a>(&'r mut Reader<'a>);

impl<T: Sample> Elements<T> for Vlc<'_, '_> {
    fn ref_idx(&mut self, _: &Decoder<T>, _: usize, _: usize, _: usize, max: u32) -> Result<i8> {
        let v = if max == 1 { 1 - self.0.bit() } else { self.0.ue() };
        if v > max {
            return bad();
        }
        Ok(v as i8)
    }

    fn mvd(&mut self, _: &Decoder<T>, _: usize, _: usize, _: usize) -> Result<[i32; 2]> {
        Ok([self.0.se(), self.0.se()])
    }
}

impl<T: Sample> Decoder<'_, T> {
    /// The predicted coefficient count of 4x4 block `blk` (raster) of
    /// plane `p` coded like luma.
    fn nc(&self, p: usize, blk: usize) -> i32 {
        let (bx, by) = ((blk % 4) as i32, (blk / 4) as i32);
        let count = |x: i32, y: i32| -> Option<i32> {
            let (mb, b) = self.locate(x, y)?;
            Some(match mb {
                None => self.cur.totals[16 * p + b] as i32,
                Some(a) => self.total_of(a, 16 * p + b),
            })
        };
        average(count(bx - 1, by), count(bx, by - 1))
    }

    /// The predicted coefficient count of 4:2:0 or 4:2:2 chroma AC block
    /// `blk` of plane `p` (0 Cb, 1 Cr); blocks sit two to a row.
    fn nc_chroma(&self, p: usize, blk: usize) -> i32 {
        let total = |left: bool| {
            let (mb, b) = self.chroma_nb(blk, left)?;
            let at = 16 * (1 + p) + b;
            Some(match mb {
                None => self.cur.totals[at] as i32,
                Some(a) => self.total_of(a, at),
            })
        };
        average(total(true), total(false))
    }

    /// TotalCoeff of block `at` of macroblock `a` as nC counts it.
    #[inline(always)]
    fn total_of(&self, a: usize, at: usize) -> i32 {
        let m = self.mbinfo(a);
        if self.nc_intra && !m.intra() { 0 } else { m.totals[at] as i32 }
    }

    /// One macroblock, or one skipped by a run. Returns whether the slice
    /// goes on.
    pub(super) fn cavlc_mb(&mut self, s: &SliceState<T>, r: &mut Reader, skip_run: &mut Option<u32>) -> Result<bool> {
        if self.cavlc_skipped(s, r, skip_run)? {
            self.mb.kind = if s.kind == h264::B { Kind::BSkip } else { Kind::PSkip };
            self.last_dqp = false;
            return Ok(skip_run.is_some_and(|n| n > 0) || r.more_rbsp_data());
        }
        self.cavlc_layer(s, r)
    }

    /// Whether a run of skipped macroblocks covers this one, reading
    /// mb_skip_run when one is due.
    pub(super) fn cavlc_skipped(&self, s: &SliceState<T>, r: &mut Reader, skip_run: &mut Option<u32>) -> Result<bool> {
        if s.kind == h264::I {
            return Ok(false);
        }
        let run = match *skip_run {
            Some(n) => n,
            None => {
                let n = r.ue();
                if n as usize > self.width * self.height {
                    return bad();
                }
                n
            }
        };
        if run > 0 {
            *skip_run = Some(run - 1);
            return Ok(true);
        }
        *skip_run = None;
        Ok(false)
    }

    /// A macroblock not skipped, from mb_type on. Returns whether the
    /// slice goes on.
    pub(super) fn cavlc_layer(&mut self, s: &SliceState<T>, r: &mut Reader) -> Result<bool> {
        let t = r.ue();
        self.set_type(s, t)?;
        let kind = self.mb.kind;
        if kind == Kind::Pcm {
            let len = self.pcm_bytes() * 8;
            let skip = |r: &mut Reader| {
                let pos = r.position().div_ceil(8);
                r.skip((pos * 8 + len - r.position()) as u32);
                pos
            };
            // Samples of a partitioned slice are in partition B.
            let pos = match &mut self.parts {
                Some(parts) => skip(parts.readers[0].as_mut().ok_or(Error::Bad)?),
                None => skip(r),
            };
            self.mb.pcm = Some(pos);
            self.last_dqp = false;
            return Ok(r.more_rbsp_data());
        }
        let mut small = false;
        if kind == Kind::Inter && self.mb.shape == P8X8 {
            for q in 0..4 {
                let t = r.ue();
                self.set_sub(s, q, t)?;
                let sub = self.mb.subs[q];
                small |= if sub == SDIRECT { !s.direct_8x8 } else { sub != S8X8 };
            }
            self.inter_syntax(s, &mut Vlc(r))?;
        } else if kind == Kind::INxN {
            if s.transform_8x8_mode {
                self.mb.transform8 = r.bit() == 1;
            }
            let count = if self.mb.transform8 { 4 } else { 16 };
            for m in self.mb.intra.iter_mut().take(count) {
                *m = if r.bit() == 1 { -1 } else { r.bits(3) as i8 };
            }
            self.intra_modes(s)?;
        } else if kind == Kind::Inter {
            self.inter_syntax(s, &mut Vlc(r))?;
        }
        if matches!(kind, Kind::INxN | Kind::I16) && self.chroma() {
            let mode = r.ue();
            if mode > 3 {
                return bad();
            }
            self.mb.chroma_mode = mode as u8;
            self.cur.chroma_mode = mode as u8;
        }
        if kind != Kind::I16 {
            let code = r.ue() as usize;
            let intra = kind == Kind::INxN;
            self.mb.cbp = *match (self.chroma(), intra) {
                (true, true) => CBP_INTRA.get(code),
                (true, false) => CBP_INTER.get(code),
                (false, true) => CBP_INTRA_MONO.get(code),
                (false, false) => CBP_INTER_MONO.get(code),
            }
            .ok_or(Error::Bad)?;
            if self.mb.cbp & 15 != 0
                && s.transform_8x8_mode
                && !intra
                && !small
                && (kind != Kind::BDirect || s.direct_8x8)
            {
                self.mb.transform8 = r.bit() == 1;
            }
        }
        if self.mb.cbp != 0 || kind == Kind::I16 {
            let dqp = r.se();
            self.apply_qp_delta(dqp)?;
            if self.parts.is_some() {
                self.partitioned_residual(s)?;
            } else {
                #[cfg(test)]
                let from = r.position();
                self.residual(s, r)?;
                #[cfg(test)]
                super::tests::record(Some((from, r.position(), matches!(kind, Kind::INxN | Kind::I16))));
            }
        } else {
            self.last_dqp = false;
        }
        Ok(r.more_rbsp_data())
    }

    /// The residual from partition B for intra macroblocks, C for inter
    /// ones; none when that partition is lost.
    fn partitioned_residual(&mut self, s: &SliceState<T>) -> Result<()> {
        let intra = matches!(self.mb.kind, Kind::INxN | Kind::I16);
        let k = !intra as usize;
        self.nc_intra = intra && s.constrained_intra;
        let reader = self.parts.as_mut().and_then(|p| p.readers[k].take());
        let Some(mut r) = reader else {
            self.finish_residual();
            self.nc_intra = false;
            return Ok(());
        };
        let out = self.residual(s, &mut r);
        self.nc_intra = false;
        if let Some(p) = self.parts.as_mut() {
            p.readers[k] = Some(r);
        }
        out
    }

    fn residual(&mut self, s: &SliceState<T>, r: &mut Reader) -> Result<()> {
        for p in 0..self.luma_planes() {
            self.residual_plane(s, r, p)?;
        }
        let cbp = self.mb.cbp;
        if self.chroma() && cbp >> 4 != 0 {
            // 4 DC levels and 4 blocks a plane for 4:2:0, 8 for 4:2:2.
            let n = self.ch / 2;
            let nc = if n == 8 { -2 } else { -1 };
            for p in 0..2 {
                let mut dc = [0i32; 8];
                block(r, nc, n, &mut dc[..n])?;
                if dc != [0; 8] {
                    self.place_chroma_dc(s, &dc, p);
                }
            }
            if cbp >> 4 == 2 {
                for p in 0..2 {
                    let qpc = self.qpc(s, p);
                    let list = self.list4(1 + p);
                    for blk in 0..n {
                        let nc = self.nc_chroma(p, blk);
                        let mut levels = [0i32; 15];
                        let total = block(r, nc, 15, &mut levels)?;
                        if total > 0 {
                            self.place4(&levels, 1, list, qpc, 1 + p, blk);
                        }
                        self.cur.totals[16 * (1 + p) + blk] = total;
                    }
                }
            }
        }
        self.finish_residual();
        Ok(())
    }

    /// Luma, or a 4:4:4 chroma plane `p` coded like it.
    fn residual_plane(&mut self, s: &SliceState<T>, r: &mut Reader, p: usize) -> Result<()> {
        let qp = self.qp_plane(s, p);
        let mut levels = [0i32; 16];
        let i16 = self.mb.kind == Kind::I16;
        if i16 {
            let nc = self.nc(p, 0);
            block(r, nc, 16, &mut levels)?;
            self.place_luma_dc(s, &levels, p);
        }
        let list = self.list4(p);
        let cbp = self.mb.cbp;
        for q in 0..4 {
            if cbp & (1 << q) == 0 {
                continue;
            }
            let mut wide = [0i32; 64];
            for k in 0..4 {
                let blk = BLK[q * 4 + k];
                let nc = self.nc(p, blk);
                levels = [0; 16];
                let total = if i16 {
                    let n = block(r, nc, 15, &mut levels[..15])?;
                    if n > 0 {
                        self.place4(&levels[..15], 1, list, qp, p, blk);
                    }
                    n
                } else {
                    let n = block(r, nc, 16, &mut levels)?;
                    if n > 0 {
                        if self.mb.transform8 {
                            for (i, &l) in levels.iter().enumerate() {
                                wide[4 * i + k] = l;
                            }
                        } else {
                            self.place4(&levels, 0, list, qp, p, blk);
                        }
                    }
                    n
                };
                self.cur.totals[16 * p + blk] = total;
            }
            if self.mb.transform8 && wide.iter().any(|&l| l != 0) {
                let list8 = self.list8(p);
                self.place8(&wide, q, list8, qp, p);
            }
        }
        Ok(())
    }
}

/// nC from the counts of the blocks left and above, when available.
fn average(a: Option<i32>, b: Option<i32>) -> i32 {
    match (a, b) {
        (Some(a), Some(b)) => (a + b + 1) >> 1,
        (Some(n), None) | (None, Some(n)) => n,
        (None, None) => 0,
    }
}
