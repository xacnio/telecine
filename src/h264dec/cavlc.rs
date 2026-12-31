//! Macroblocks with CAVLC entropy coding (7.3.5, 9.2).

use super::bits::{tables, Reader};
use super::slice::*;
use super::tables::{CBP_INTER, CBP_INTER_MONO, CBP_INTRA, CBP_INTRA_MONO};
use super::Error;
use crate::h264;

/// 9.2: one residual block of at most `max` coefficients into `levels`
/// (zeroed), with `nc` the predicted coefficient count, -1 for chroma DC.
/// Returns TotalCoeff.
fn block(r: &mut Reader, nc: i32, max: usize, levels: &mut [i32]) -> Result<u8> {
    let t = tables();
    let table = match nc {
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
        let tz = if max == 4 { &t.total_zeros_dc } else { &t.total_zeros };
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

impl Elements for Vlc<'_, '_> {
    fn ref_idx(&mut self, _: &Decoder, _: usize, _: usize, _: usize, max: u32) -> Result<i8> {
        let v = if max == 1 { 1 - self.0.bit() } else { self.0.ue() };
        if v > max {
            return bad();
        }
        Ok(v as i8)
    }

    fn mvd(&mut self, _: &Decoder, _: usize, _: usize, _: usize) -> Result<[i32; 2]> {
        Ok([self.0.se(), self.0.se()])
    }
}

impl Decoder<'_> {
    /// The predicted coefficient count of luma block `blk` (raster), or of
    /// chroma block `blk` of plane `p` when `p` is set.
    fn nc(&self, blk: usize, plane: Option<usize>) -> i32 {
        let (bx, by) = match plane {
            None => ((blk % 4) as i32, (blk / 4) as i32),
            Some(_) => ((blk % 2) as i32, (blk / 2) as i32),
        };
        let count = |x: i32, y: i32| -> Option<i32> {
            let (mb, b) = match plane {
                None => self.locate(x, y)?,
                Some(p) => {
                    let (mb, b) = if x < 0 {
                        (Some(self.nbs[A]?), 1 + 2 * y as usize)
                    } else if y < 0 {
                        (Some(self.nbs[B]?), 2 + x as usize)
                    } else {
                        (None, (x + 2 * y) as usize)
                    };
                    (mb, 16 + p * 4 + b)
                }
            };
            Some(match mb {
                None => self.cur.totals[b] as i32,
                Some(a) => self.mbinfo(a).totals[b] as i32,
            })
        };
        match (count(bx - 1, by), count(bx, by - 1)) {
            (Some(a), Some(b)) => (a + b + 1) >> 1,
            (Some(n), None) | (None, Some(n)) => n,
            (None, None) => 0,
        }
    }

    /// One macroblock, or one skipped by a run. Returns whether the slice
    /// goes on.
    pub(super) fn cavlc_mb(&mut self, s: &SliceState, r: &mut Reader, skip_run: &mut Option<u32>) -> Result<bool> {
        if s.kind != h264::I {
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
                self.mb.kind = if s.kind == h264::B { Kind::BSkip } else { Kind::PSkip };
                self.last_dqp = false;
                return Ok(run > 1 || r.more_rbsp_data());
            }
            *skip_run = None;
        }
        let t = r.ue();
        self.set_type(s, t)?;
        let kind = self.mb.kind;
        if kind == Kind::Pcm {
            let pos = r.position().div_ceil(8);
            self.mb.pcm = Some(pos);
            let len = if s.chroma { 384 } else { 256 };
            r.skip((pos * 8 + len * 8 - r.position()) as u32);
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
        if matches!(kind, Kind::INxN | Kind::I16) && s.chroma {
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
            self.mb.cbp = *match (s.chroma, intra) {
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
            if !(-26..=25).contains(&dqp) {
                return bad();
            }
            self.apply_qp_delta(dqp);
            self.residual(s, r)?;
        } else {
            self.last_dqp = false;
        }
        Ok(r.more_rbsp_data())
    }

    fn residual(&mut self, s: &SliceState, r: &mut Reader) -> Result<()> {
        let qp = self.qp as usize;
        let mut levels = [0i32; 16];
        let i16 = self.mb.kind == Kind::I16;
        if i16 {
            let nc = self.nc(0, None);
            block(r, nc, 16, &mut levels)?;
            self.place_luma_dc(&levels);
        }
        let list = self.list4(0);
        let cbp = self.mb.cbp;
        for q in 0..4 {
            if cbp & (1 << q) == 0 {
                continue;
            }
            let mut wide = [0i32; 64];
            for k in 0..4 {
                let blk = BLK[q * 4 + k];
                let nc = self.nc(blk, None);
                levels = [0; 16];
                let total = if i16 {
                    let n = block(r, nc, 15, &mut levels[..15])?;
                    if n > 0 {
                        self.place4(&levels[..15], 1, list, qp, Target::Luma(blk));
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
                            self.place4(&levels, 0, list, qp, Target::Luma(blk));
                        }
                    }
                    n
                };
                self.cur.totals[blk] = total;
            }
            if self.mb.transform8 && wide.iter().any(|&l| l != 0) {
                let list8 = if self.mb.kind == Kind::INxN { 0 } else { 1 };
                self.place8(&wide, q, list8, qp);
            }
        }
        if s.chroma && cbp >> 4 != 0 {
            for p in 0..2 {
                let mut dc = [0i32; 4];
                block(r, -1, 4, &mut dc)?;
                let intra = matches!(self.mb.kind, Kind::INxN | Kind::I16);
                if dc != [0; 4] {
                    self.place_chroma_dc(s, &dc, p, intra);
                }
            }
            if cbp >> 4 == 2 {
                for p in 0..2 {
                    let qpc = self.qpc(s, p);
                    let list = self.list4(1 + p);
                    for blk in 0..4 {
                        let nc = self.nc(blk, Some(p));
                        levels = [0; 16];
                        let n = block(r, nc, 15, &mut levels[..15])?;
                        if n > 0 {
                            self.place4(&levels[..15], 1, list, qpc, Target::Chroma(p, blk));
                        }
                        self.cur.totals[16 + p * 4 + blk] = n;
                    }
                }
            }
        }
        self.finish_residual();
        Ok(())
    }
}
