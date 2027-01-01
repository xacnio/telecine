//! Frames that code each macroblock pair as two frame or two field
//! macroblocks (MBAFF): pair order, mb_field_decoding_flag, and where
//! neighbouring samples and blocks are (6.4.12.2).

use super::bits::Reader;
use super::cabac::Cabac;
use super::intra::Edges;
use super::picture::*;
use super::slice::*;
use crate::h264;

impl<T: Sample> Decoder<'_, T> {
    /// The raster place of macroblock `addr` in MBAFF order: a pair's top
    /// macroblock in the row above its bottom one.
    fn raster(&self, addr: usize) -> usize {
        let (pair, w) = (addr / 2, self.width);
        (pair / w * 2 + addr % 2) * w + pair % w
    }

    /// Codes the current macroblock as a field or a frame macroblock, and
    /// finds its neighbours A and B (6.4.11.1) for that.
    pub(super) fn set_field(&mut self, field: bool) {
        self.field = field;
        let k = 1 + field as usize;
        self.stride = k * self.pst[0];
        self.cstride = k * self.pst[1];
        self.nbs = [self.neighbour(-1, 0, 16, 16).map(|n| n.0), self.neighbour(0, -1, 16, 16).map(|n| n.0), None, None];
    }

    /// mb_field_decoding_flag of a pair that doesn't code it (7.4.4): the
    /// left pair's, else the above pair's, else frame.
    fn inferred_field(&self) -> bool {
        self.pairs[A].or(self.pairs[B]).is_some_and(|t| self.mbinfo(t).flags & FIELD != 0)
    }

    /// ctxIdxInc of mb_field_decoding_flag: field pairs left and above.
    fn field_inc(&self) -> usize {
        [A, B].iter().filter(|&&n| self.pairs[n].is_some_and(|t| self.mbinfo(t).flags & FIELD != 0)).count()
    }

    /// 6.4.12.2: the macroblock holding sample (`xn`, `yn`) of a plane with
    /// `maxw` x `maxh` macroblocks, relative to the current macroblock and
    /// outside it, when available: its raster place, the sample's place in
    /// it, and its line relative to the current pair's first line.
    pub(super) fn neighbour(&self, xn: i32, yn: i32, maxw: i32, maxh: i32) -> Option<(usize, usize, usize, i32)> {
        let w = self.width;
        let b = (self.mby & 1) as i32;
        let own = self.addr - b as usize * w;
        // The neighbour sits where the sample is in the frame.
        let line = if self.field { b + 2 * yn } else { maxh * b + yn };
        let top = match (xn < 0, xn >= maxw, line < 0) {
            (false, false, false) => own,
            (true, _, false) => self.pairs[A]?,
            (false, false, true) => self.pairs[B]?,
            (false, true, true) => self.pairs[C]?,
            (true, _, true) => self.pairs[D]?,
            (false, true, false) => return None,
        };
        let field = if top == own { self.field } else { self.mbinfo(top).flags & FIELD != 0 };
        let l = line.rem_euclid(2 * maxh);
        let (mb, ym) = if field { (l & 1, l >> 1) } else { (l / maxh, l % maxh) };
        Some((top + mb as usize * w, xn.rem_euclid(maxw) as usize, ym as usize, line))
    }

    /// [`locate`](Self::locate) in MBAFF frames.
    pub(super) fn locate_mbaff(&self, bx: i32, by: i32) -> Option<(Option<usize>, usize)> {
        let xn = if bx < 0 { -1 } else { bx * 4 };
        let yn = if by < 0 { -1 } else { by * 4 };
        let (pos, xw, ym, _) = self.neighbour(xn, yn, 16, 16)?;
        Some((Some(pos), xw / 4 + 4 * (ym / 4)))
    }

    /// The 4:2:0 or 4:2:2 chroma AC block left of (`left`) or above block
    /// `blk` of the current macroblock, with its macroblock, `None` for
    /// this one.
    pub(super) fn chroma_nb(&self, blk: usize, left: bool) -> Option<(Option<usize>, usize)> {
        let (cx, cy) = (blk % 2, blk / 2);
        if left && cx > 0 {
            return Some((None, blk - 1));
        }
        if !left && cy > 0 {
            return Some((None, blk - 2));
        }
        if !self.mbaff {
            let last_row = 2 * (self.ch / 4 - 1);
            return if left { self.nbs[A].map(|m| (Some(m), blk + 1)) } else { self.nbs[B].map(|m| (Some(m), blk + last_row)) };
        }
        let (xn, yn) = if left { (-1, cy as i32 * 4) } else { (cx as i32 * 4, -1) };
        let (pos, xw, ym, _) = self.neighbour(xn, yn, self.cw as i32, self.ch as i32)?;
        Some((Some(pos), xw / 4 + 2 * (ym / 4)))
    }

    /// The slice's macroblocks from `addr` on, with CABAC.
    pub(super) fn mbaff_cabac(&mut self, s: &SliceState<T>, c: &mut Cabac, mut addr: usize) -> Result<()> {
        let total = self.width * self.height;
        let skip_kind = if s.kind == h264::B { Kind::BSkip } else { Kind::PSkip };
        // mb_skip_flag of the bottom macroblock when read with the top one.
        let mut bottom_skip = None;
        let mut field = false;
        loop {
            let pos = self.raster(addr);
            self.start_mb(s, pos)?;
            if addr & 1 == 0 {
                bottom_skip = None;
                let inferred = self.inferred_field();
                self.set_field(inferred);
                let sk = s.kind != h264::I && self.cabac_skip(s, c);
                if sk {
                    // A skipped top macroblock takes the pair's coding from
                    // the bottom one: that one's flags come first.
                    self.set_mbinfo(pos, MbInfo { slice: s.index, flags: SKIP | if inferred { FIELD } else { 0 }, ..MbInfo::default() });
                    self.addr += self.width;
                    self.mby += 1;
                    self.set_field(inferred);
                    let skip = self.cabac_skip(s, c);
                    field = if skip { inferred } else { c.decision(70 + self.field_inc()) == 1 };
                    bottom_skip = Some(skip);
                    self.addr -= self.width;
                    self.mby -= 1;
                    self.set_field(field);
                    self.mb.kind = skip_kind;
                    self.last_dqp = false;
                } else {
                    field = c.decision(70 + self.field_inc()) == 1;
                    self.set_field(field);
                    self.cabac_layer(s, c)?;
                }
            } else {
                self.set_field(field);
                let skip = match bottom_skip {
                    Some(k) => k,
                    None => s.kind != h264::I && self.cabac_skip(s, c),
                };
                if skip {
                    self.mb.kind = skip_kind;
                    self.last_dqp = false;
                } else {
                    self.cabac_layer(s, c)?;
                }
            }
            self.finish_mb(s)?;
            if addr & 1 == 1 && c.terminate() == 1 {
                return Ok(());
            }
            addr = self.next_mb(addr);
            if addr >= total {
                return bad();
            }
        }
    }

    /// The slice's macroblocks from `addr` on, with CAVLC.
    pub(super) fn mbaff_cavlc(&mut self, s: &SliceState<T>, r: &mut Reader, mut addr: usize) -> Result<()> {
        let total = self.width * self.height;
        let mut skip_run: Option<u32> = None;
        let (mut field, mut top_skipped) = (false, false);
        loop {
            let pos = self.raster(addr);
            self.start_mb(s, pos)?;
            let top = addr & 1 == 0;
            let more = if self.cavlc_skipped(s, r, &mut skip_run)? {
                if top {
                    // The bottom macroblock's flag follows the run when the
                    // run ends here.
                    field = if skip_run == Some(0) && r.more_rbsp_data() { r.peek() >> 31 == 1 } else { self.inferred_field() };
                    top_skipped = true;
                }
                self.set_field(field);
                self.mb.kind = if s.kind == h264::B { Kind::BSkip } else { Kind::PSkip };
                self.last_dqp = false;
                skip_run.is_some_and(|n| n > 0) || r.more_rbsp_data()
            } else {
                if top || top_skipped {
                    field = r.bit() == 1;
                }
                if top {
                    top_skipped = false;
                }
                self.set_field(field);
                self.cavlc_layer(s, r)?
            };
            self.finish_mb(s)?;
            if !more {
                return Ok(());
            }
            if r.overrun() {
                return bad();
            }
            addr = self.next_mb(addr);
            if addr >= total {
                return if skip_run.is_some_and(|n| n > 0) { bad() } else { Ok(()) };
            }
        }
    }

    /// Sample (`xn`, `yn`) of plane `p` next to the current macroblock,
    /// when intra prediction may use it; `rows` as
    /// [`row_mut`](Self::row_mut) gives it.
    fn intra_sample(&self, s: &SliceState<T>, p: usize, rows: &[T], xn: i32, yn: i32) -> Option<T> {
        let (mw, mh, st) = self.geometry(p);
        let (pos, _, _, line) = self.neighbour(xn, yn, mw as i32, mh as i32)?;
        if s.constrained_intra && !self.constrained_ok(self.mbinfo(pos)) {
            return None;
        }
        let pair = self.mby >> 1;
        let y = ((pair - pair.saturating_sub(1)) * 2 * mh) as i32 + line;
        let x = (self.mbx * mw) as i32 + xn;
        Some(rows[y as usize * st + x as usize])
    }

    /// [`luma_edges`](Self::luma_edges) in MBAFF frames, the macroblock at
    /// `origin` in `rows`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mbaff_edges<const N: usize, const N2: usize>(
        &self,
        s: &SliceState<T>,
        p: usize,
        rows: &[T],
        origin: usize,
        bx: usize,
        by: usize,
        right_ok: bool,
    ) -> Edges<T, N, N2> {
        let st = self.mb_stride(p);
        let inside = |x: usize, y: usize| rows[origin + y * st + x];
        let outside = |x: usize, y: i32| self.intra_sample(s, p, rows, x as i32, y);
        let mut e = Edges { top: [T::default(); N2], left: [T::default(); N], corner: T::default(), has_top: false, has_left: false, has_corner: false };
        let (x0, y0) = (bx as i32, by as i32);
        // Above, and above right.
        let above = |i: usize| -> Option<T> { if by > 0 { Some(inside(bx + i, by - 1)) } else { outside(bx + i, -1) } };
        e.has_top = (0..N).all(|i| above(i).map(|v| e.top[i] = v).is_some());
        if e.has_top {
            let right = N2 > N && right_ok && (by > 0 || (N..N2).all(|i| above(i).is_some()));
            for i in N..N2 {
                e.top[i] = if right { above(i).unwrap_or(e.top[N - 1]) } else { e.top[N - 1] };
            }
        }
        // Left.
        let left = |i: usize| -> Option<T> {
            if bx > 0 { Some(inside(bx - 1, by + i)) } else { self.intra_sample(s, p, rows, -1, y0 + i as i32) }
        };
        let mut col = [T::default(); N];
        e.has_left = (0..N).all(|i| left(i).map(|v| col[i] = v).is_some());
        e.left = col;
        let corner = if bx > 0 && by > 0 { Some(inside(bx - 1, by - 1)) } else { self.intra_sample(s, p, rows, x0 - 1, y0 - 1) };
        if let Some(c) = corner {
            e.corner = c;
            e.has_corner = true;
        }
        e
    }

    /// Left samples of 4:2:0 or 4:2:2 chroma plane `p` for intra
    /// prediction, with whether each half of them may be used.
    pub(super) fn mbaff_chroma_left<const H: usize>(&self, s: &SliceState<T>, p: usize, rows: &[T]) -> ([T; H], [bool; 2]) {
        let mut left = [T::default(); H];
        let mut ok = [true; 2];
        for (y, l) in left.iter_mut().enumerate() {
            match self.intra_sample(s, p, rows, -1, y as i32) {
                Some(v) => *l = v,
                None => ok[y * 2 / H] = false,
            }
        }
        (left, ok)
    }

    /// Above samples of 4:2:0 or 4:2:2 chroma, and the one above left.
    pub(super) fn mbaff_chroma_top(&self, s: &SliceState<T>, p: usize, rows: &[T]) -> (Option<[T; 8]>, Option<T>) {
        let mut top = [T::default(); 8];
        let ok = (0..8).all(|x| self.intra_sample(s, p, rows, x as i32, -1).map(|v| top[x] = v).is_some());
        (ok.then_some(top), self.intra_sample(s, p, rows, -1, -1))
    }
}
