//! Decoding a frame: its tiles on threads, then the loop filter, CDEF,
//! superres and loop restoration by rows, then the reference update.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use super::cdef::{CdefParams, cdef_row};
use super::inter::{InterFrame, OrderHints, RefFrame, is_scaled};
use super::lf::{LfParams, filter_row_pass};
use super::lr::{LrParams, LrPlane, LrScratch, count_units_in_frame, lr_stripe};
use super::mfmv::{MotionField, OrderInfo, SavedMotion, save_motion};
use super::mvpred::MvFrame;
use super::superres::{UpscalePlane, upscale_rows};
use super::tile::Tile;
use super::*;

/// Runs `job(state, i)` for every `i` below `n` on up to `threads` threads,
/// each with a `state` of its own.
fn parallel<S>(threads: usize, n: usize, init: impl Fn() -> S + Sync, job: impl Fn(&mut S, usize) + Sync) {
    if n == 0 {
        return;
    }
    let next = AtomicUsize::new(0);
    let work = || {
        let mut state = init();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            job(&mut state, i);
        }
    };
    let width = crate::pool::width().min(threads).min(n).max(1);
    let work = &work;
    let tasks: Vec<Box<dyn FnOnce() + Send + '_>> =
        (0..width).map(|_| Box::new(work) as Box<dyn FnOnce() + Send>).collect();
    crate::pool::run_all(tasks);
}

/// How far the filters of a band have come.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Stage {
    Waiting,
    Deblocked,
    /// CDEF and superres done.
    Filtered,
}

/// What the threads of a frame wait on: superblock rows decoded by every
/// tile column, and the stage of each band. A failure releases every wait.
struct Progress {
    state: Mutex<(Vec<usize>, Vec<Stage>, bool)>,
    changed: Condvar,
    tile_cols: usize,
}

impl Progress {
    fn new(sb_rows: usize, bands: usize, tile_cols: usize) -> Self {
        let state = Mutex::new((vec![0; sb_rows], vec![Stage::Waiting; bands], false));
        Self { state, changed: Condvar::new(), tile_cols }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, (Vec<usize>, Vec<Stage>, bool)> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn update(&self, f: impl FnOnce(&mut (Vec<usize>, Vec<Stage>, bool))) {
        f(&mut self.lock());
        self.changed.notify_all();
    }

    /// Waits for `done`; false if decoding failed meanwhile.
    fn until(&self, done: impl Fn(&(Vec<usize>, Vec<Stage>, bool)) -> bool) -> bool {
        let mut s = self.lock();
        while !s.2 && !done(&s) {
            s = self.changed.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        !s.2
    }

    /// A tile column has decoded superblock row `row`.
    fn row_done(&self, row: usize) {
        self.update(|s| {
            if let Some(n) = s.0.get_mut(row) {
                *n += 1;
            }
        });
    }

    /// Waits for superblock rows up to `row` of every tile column (tile
    /// rows decode at the same time, so a row says nothing of those above).
    fn decoded(&self, row: usize) -> bool {
        self.until(|s| s.0.iter().take(row + 1).all(|&n| n >= self.tile_cols))
    }

    fn set(&self, band: usize, stage: Stage) {
        self.update(|s| s.1[band] = stage);
    }

    fn wait(&self, band: usize, stage: Stage) -> bool {
        self.until(|s| s.1[band] >= stage)
    }

    fn failed(&self) -> bool {
        self.lock().2
    }
}

/// Marks the frame failed when dropped: a tile that stops early.
struct Guard<'a>(&'a Progress);

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.update(|s| s.2 = true);
    }
}

/// Views of a picture's planes to read.
fn refs<P: Pixel>(pic: &Picture<P>) -> [RefPlane<'_, P>; 3] {
    std::array::from_fn(|i| RefPlane::new(&pic.planes[i]))
}

impl Av1Decoder {
    /// Decodes the frame whose tiles have all come, and updates the
    /// references.
    pub(super) fn frame<P: Depth>(&mut self, seq: &Sequence, pending: Pending) -> Result<(), Fail> {
        let Pending { header, data, tiles } = pending;
        let h = &header;
        let mono = seq.mono;
        let planes = if mono { 1 } else { 3 };
        let ss = if mono { (1, 1) } else { (seq.subsampling.0 as usize, seq.subsampling.1 as usize) };
        let bit_depth = seq.bit_depth as u32;
        let (width, height, upscaled_width) = (h.width as usize, h.height as usize, h.upscaled_width as usize);
        if width == 0 || height == 0 || upscaled_width.max(width) * height > MAX_SAMPLES {
            return Err(Fail);
        }
        let mi_cols = 2 * width.div_ceil(8);
        let mi_rows = 2 * height.div_ceil(8);
        let sb128 = seq.sb128;
        let sb_px = if sb128 { 128 } else { 64 };
        let intra = h.intra();

        // The references, by reference frame.
        let mut ref_pics: [Option<Arc<Picture<P>>>; 8] = Default::default();
        let mut ref_slots: [Option<&Slot>; 8] = [None; 8];
        let mut order_hints = [0u32; 8];
        let mut scaled = [false; 8];
        let mut sign_bias = [false; 8];
        let mut sizes = [(0u32, 0u32); 8];
        if !intra {
            for i in 0..7 {
                let idx = h.ref_idx[i] as usize;
                let slot = self.slots[idx].as_ref().ok_or(Fail)?;
                let saved = self.parser.refs[idx].ok_or(Fail)?;
                let pic = P::unwrap(&slot.pic).ok_or(Fail)?;
                if pic.ss != ss || pic.mono != mono {
                    return Err(Fail);
                }
                let r = LAST_FRAME as usize + i;
                ref_pics[r] = Some(pic.clone());
                ref_slots[r] = Some(slot);
                order_hints[r] = saved.order_hint;
                sizes[r] = (saved.upscaled_width, saved.height);
                scaled[r] = is_scaled(h.width, h.height, saved.upscaled_width, saved.height);
                sign_bias[r] = seq.order_hint_bits > 0 && relative(seq, saved.order_hint, h.order_hint) > 0;
            }
        }

        // What is inherited from the primary reference frame.
        let primary = (h.primary_ref != av1::PRIMARY_REF_NONE)
            .then(|| ref_slots[LAST_FRAME as usize + h.primary_ref as usize])
            .flatten();
        if h.primary_ref != av1::PRIMARY_REF_NONE && primary.is_none() {
            return Err(Fail);
        }
        let mut frame_cdfs = Cdfs::new(h.base_q);
        if let Some(p) = primary {
            frame_cdfs.load_cdfs(&p.cdfs);
        }
        let seg = &h.segmentation;
        let mut prev_seg = vec![0u8; mi_rows * mi_cols];
        if let Some(p) = primary
            && seg.enabled
            && p.mi_rows == mi_rows
            && p.mi_cols == mi_cols
            && p.segment_ids.len() == prev_seg.len()
        {
            prev_seg.copy_from_slice(&p.segment_ids);
        }

        // Segmentation and quantizer values of each segment.
        let mut seg_pre_skip = false;
        let mut last_active_seg = 0;
        if seg.enabled {
            for i in 0..8 {
                for j in 0..8 {
                    if seg.features[i] >> j & 1 == 1 {
                        last_active_seg = i as u8;
                        if j >= tile::SEG_LVL_REF_FRAME {
                            seg_pre_skip = true;
                        }
                    }
                }
            }
        }
        let mut lossless = [false; 8];
        let mut qm_level = [[15u8; 8]; 3];
        for s in 0..8 {
            let mut q = h.base_q as i32;
            if seg.enabled && seg.features[s] & 1 == 1 {
                q = (q + seg.data[s][0] as i32).clamp(0, 255);
            }
            lossless[s] = q == 0 && h.delta_q == [0; 5];
            if !lossless[s]
                && let Some(qm) = h.qm
            {
                for p in 0..3 {
                    qm_level[p][s] = qm[p];
                }
            }
        }

        // The motion field of the references.
        let motion_field = if h.use_ref_frame_mvs {
            let order = OrderInfo {
                enable_order_hint: seq.order_hint_bits > 0,
                order_hint_bits: seq.order_hint_bits,
                order_hint: h.order_hint,
                order_hints,
            };
            let saved: [Option<&SavedMotion>; 7] =
                std::array::from_fn(|i| ref_slots[LAST_FRAME as usize + i].map(|s| &*s.motion));
            let mut mf = MotionField::default();
            mf.estimate(mi_rows, mi_cols, &order, &saved);
            Some(mf)
        } else {
            None
        };

        // The picture and what the tiles fill in.
        let mut pic = Picture::<P>::new(width, height, ss, mono, bit_depth as u8, sb_px);
        let cur = pic.views();
        let mut blocks = vec![BlockInfo::default(); mi_rows * mi_cols];
        let grid = Grid::new(&mut blocks, mi_cols, mi_rows);
        let mut inter_tx = vec![0u8; mi_rows * mi_cols];
        let lf_rows: [usize; 3] = std::array::from_fn(|p| if p == 0 { mi_rows } else { (mi_rows + ss.1) >> ss.1 });
        let lf_cols: [usize; 3] = std::array::from_fn(|p| if p == 0 { mi_cols } else { (mi_cols + ss.0) >> ss.0 });
        let mut lf_tx: [Vec<u8>; 3] =
            std::array::from_fn(|p| if p < planes { vec![0u8; lf_rows[p] * lf_cols[p]] } else { Vec::new() });
        let cdef_cols = mi_cols.div_ceil(16);
        let mut cdef_idx = vec![-1i8; cdef_cols * mi_rows.div_ceil(16)];
        let mut lr_rows = [0; 3];
        let mut lr_cols = [0; 3];
        for p in 0..planes {
            if h.lr_type[p] != RESTORE_NONE {
                let (sx, sy) = if p > 0 { ss } else { (0, 0) };
                let unit = 1usize << h.lr_log2_size[p];
                lr_rows[p] = count_units_in_frame(unit, (height + sy) >> sy);
                lr_cols[p] = count_units_in_frame(unit, (upscaled_width + sx) >> sx);
            }
        }
        let mut lr_units: [Vec<LrUnit>; 3] = std::array::from_fn(|p| vec![LrUnit::default(); lr_rows[p] * lr_cols[p]]);

        let inter = InterFrame {
            refs: std::array::from_fn(|r| {
                ref_pics[r].as_ref().map(|p| RefFrame {
                    planes: refs(p),
                    upscaled_width: sizes[r].0,
                    frame_height: sizes[r].1,
                })
            }),
            // SAFETY: Intra block copy reads only what is decoded, and
            // nothing filters the frame until its tiles are done.
            cur: h.intrabc.then(|| cur.map(|p| unsafe { RefPlane::from_mut(p) })),
            grid,
            frame_width: h.width,
            frame_height: h.height,
            upscaled_width: h.upscaled_width,
            mi_rows: mi_rows as u32,
            mi_cols: mi_cols as u32,
            subsampling_x: ss.0 as u32,
            subsampling_y: ss.1 as u32,
            bit_depth,
            force_integer_mv: h.integer_mv,
            gm_type: h.gm_type,
            gm_params: h.gm,
            order_hints: OrderHints {
                hints: order_hints,
                order_hint: h.order_hint,
                bits: seq.order_hint_bits,
                enable: seq.order_hint_bits > 0,
            },
        };
        let ctx = FrameCtx {
            seq,
            h,
            mi_rows,
            mi_cols,
            sb128,
            ss_x: ss.0,
            ss_y: ss.1,
            planes,
            bit_depth,
            intra,
            lossless,
            qm_level,
            seg_enabled: seg.enabled,
            seg_features: seg.features,
            seg_data: seg.data,
            seg_pre_skip,
            last_active_seg,
            prev_seg: &prev_seg,
            order_hints,
            scaled,
            inter,
            mv: MvFrame {
                use_ref_frame_mvs: h.use_ref_frame_mvs,
                allow_high_precision_mv: h.high_precision_mv,
                force_integer_mv: h.integer_mv,
                gm_type: h.gm_type,
                gm_params: h.gm,
                ref_frame_sign_bias: sign_bias,
            },
            motion_field: motion_field.as_ref(),
            grid,
            inter_tx: Shared::new(&mut inter_tx),
            lf_tx: {
                let [a, b, c] = &mut lf_tx;
                [Shared::new(a), Shared::new(b), Shared::new(c)]
            },
            lf_rows,
            lf_cols,
            cdef_idx: Shared::new(&mut cdef_idx),
            cdef_cols,
            lr: {
                let [a, b, c] = &mut lr_units;
                [Shared::new(a), Shared::new(b), Shared::new(c)]
            },
            lr_rows,
            lr_cols,
            cur,
        };

        // The tiles, and the filters by bands of 64 luma rows behind them.
        let t = &h.tiles;
        let sb4 = sb_px / 4;
        let starts = |sizes: &[u16], n: u32| -> Vec<usize> {
            let mut v = vec![0usize];
            for &s in &sizes[..n as usize] {
                let last = *v.last().unwrap_or(&0);
                v.push(last + s as usize * sb4);
            }
            v
        };
        let col_starts = starts(&t.widths, t.cols);
        let row_starts = starts(&t.heights, t.rows);
        let covers = |v: &[usize], n: usize| v.last().is_some_and(|&e| e >= n && e < n + sb4);
        if tiles.len() != (t.rows * t.cols) as usize || !covers(&col_starts, mi_cols) || !covers(&row_starts, mi_rows) {
            return Err(Fail);
        }
        let lf = LfParams {
            loop_filter_level: h.filter_level,
            loop_filter_sharpness: h.sharpness,
            loop_filter_delta_enabled: h.delta_enabled,
            loop_filter_ref_deltas: h.ref_deltas,
            loop_filter_mode_deltas: h.mode_deltas,
            delta_lf_multi: h.delta_lf_multi,
            segmentation_enabled: seg.enabled,
            alt_lf_enabled: std::array::from_fn(|s| std::array::from_fn(|i| seg.features[s] >> (1 + i) & 1 == 1)),
            alt_lf_data: std::array::from_fn(|s| std::array::from_fn(|i| seg.data[s][1 + i])),
            mi_rows,
            mi_cols,
            frame_width: width,
            frame_height: height,
            subsampling_x: ss.0,
            subsampling_y: ss.1,
            num_planes: planes,
            bit_depth,
        };
        // SAFETY: Tiles have finished the rows a band's filters touch
        // before the band starts, and write no other rows of these.
        let (blocks_all, tx_all, cdef_all) = unsafe {
            (
                std::slice::from_raw_parts(blocks.as_ptr(), blocks.len()),
                [0, 1, 2].map(|p| std::slice::from_raw_parts(lf_tx[p].as_ptr(), lf_tx[p].len())),
                std::slice::from_raw_parts(cdef_idx.as_ptr(), cdef_idx.len()),
            )
        };
        let cdef = CdefParams {
            damping: h.cdef_damping_minus3 as i32 + 3,
            y_pri: h.cdef_y.map(|v| v & 15),
            y_sec: h.cdef_y.map(|v| v >> 6),
            uv_pri: h.cdef_uv.map(|v| v & 15),
            uv_sec: h.cdef_uv.map(|v| v >> 6),
            cdef_idx: cdef_all,
            blocks: blocks_all,
            mi_rows,
            mi_cols,
            sub_x: ss.0 as u32,
            sub_y: ss.1 as u32,
            num_planes: planes,
            bit_depth,
        };
        let cdef_on = !h.coded_lossless && !h.intrabc && seq.cdef && !cdef.strengths_off(1 << h.cdef_bits);
        let superres = upscaled_width != width;
        let uses_lr = h.lr_type[..planes].iter().any(|&t| t != RESTORE_NONE);
        let bd8 = bit_depth as u8;
        let mut cdef_out = cdef_on.then(|| Picture::<P>::new(width, height, ss, mono, bd8, sb_px));
        let mut up_cdef = superres.then(|| Picture::<P>::new(upscaled_width, height, ss, mono, bd8, 64));
        let mut up_curr =
            (superres && uses_lr && cdef_on).then(|| Picture::<P>::new(upscaled_width, height, ss, mono, bd8, 64));
        let mut lr_out = uses_lr.then(|| Picture::<P>::new(upscaled_width, height, ss, mono, bd8, 64));
        // SAFETY: Every stage reads rows the stages before it have finished.
        let read = |v: [PlaneMut<P>; 3]| v.map(|p| unsafe { RefPlane::from_mut(p) });
        let deblocked = read(cur);
        let cdef_views = cdef_out.as_mut().map(Picture::views);
        let filtered = cdef_views.unwrap_or(cur);
        let up_cdef_views = up_cdef.as_mut().map(Picture::views);
        let up_curr_views = up_curr.as_mut().map(Picture::views);
        let lr_views = lr_out.as_mut().map(Picture::views);
        let lr_in = read(up_cdef_views.unwrap_or(filtered));
        let lr_curr = read(up_curr_views.or(if superres { up_cdef_views } else { None }).unwrap_or(cur));
        let ups: [UpscalePlane; 3] = std::array::from_fn(|p| {
            let (sx, sy) = if p > 0 { ss } else { (0, 0) };
            UpscalePlane::new(width, height, upscaled_width, mi_cols, sx as u32, sy as u32)
        });
        let prm = LrParams {
            frame_height: height,
            upscaled_width,
            sub_x: ss.0 as u32,
            sub_y: ss.1 as u32,
            num_planes: planes,
            bit_depth,
            planes: std::array::from_fn(|p| LrPlane {
                frame_type: h.lr_type[p],
                unit_size: 1 << h.lr_log2_size[p],
                units: &lr_units[p],
            }),
        };
        let bands = mi_rows.div_ceil(16);
        let band_jobs = if lf.active() || cdef_on || superres || uses_lr { bands } else { 0 };
        let progress = Progress::new(mi_rows.div_ceil(sb4), bands, t.cols as usize);
        let saved_cdfs: Mutex<Option<Box<Cdfs>>> = Mutex::new(None);
        let context_id = t.context_id as usize;
        let update = !h.disable_frame_end_update_cdf;

        // What follows the loop filter in band `b`: CDEF, superres, and the
        // loop restoration of the stripe that ends in it.
        let after_lf = |b: usize, scratch: &mut Option<LrScratch>| {
            if let Some(out) = &cdef_views {
                cdef_row(&deblocked, out, &cdef, b);
            }
            if let Some(up) = &up_cdef_views {
                for p in 0..planes {
                    let sy = if p > 0 { ss.1 } else { 0 };
                    let (y0, y1) = ((64 * b) >> sy, ((64 * (b + 1)) >> sy).min(ups[p].plane_h));
                    upscale_rows(read(filtered)[p], up[p], &ups[p], bit_depth, y0, y1);
                    if let Some(curr) = &up_curr_views {
                        upscale_rows(deblocked[p], curr[p], &ups[p], bit_depth, y0, y1);
                    }
                }
            }
            progress.set(b, Stage::Filtered);
            if let Some(out) = &lr_views {
                if b > 0 && !progress.wait(b - 1, Stage::Filtered) {
                    return;
                }
                let scratch = scratch.get_or_insert_with(LrScratch::new);
                let last = if b + 1 == bands { prm.stripes() } else { b + 1 };
                for stripe in b..last {
                    for p in 0..planes {
                        lr_stripe(lr_in[p], lr_curr[p], out[p], &prm, p, stripe, scratch);
                    }
                }
            }
        };
        parallel(self.threads, tiles.len() + band_jobs, || None, |scratch, i| {
            if i >= tiles.len() {
                // A band: the loop filter once the superblocks below it are
                // decoded, then the rest of the band above it.
                let k = i - tiles.len();
                let below = ((k + 1).min(bands - 1) * 16) / sb4;
                if !progress.decoded(below) {
                    return;
                }
                filter_row_pass(&lf, blocks_all, &tx_all, &cur, k, 0);
                if k > 0 && !progress.wait(k - 1, Stage::Deblocked) {
                    return;
                }
                filter_row_pass(&lf, blocks_all, &tx_all, &cur, k, 1);
                progress.set(k, Stage::Deblocked);
                if k > 0 {
                    after_lf(k - 1, scratch);
                }
                if k + 1 == bands {
                    after_lf(k, scratch);
                }
                return;
            }
            let guard = Guard(&progress);
            let td = &tiles[i];
            let (r, c) = (td.row as usize, td.col as usize);
            if r >= t.rows as usize || c >= t.cols as usize || progress.failed() {
                return;
            }
            let Some(bytes) = data.get(td.offset..td.offset + td.size) else { return };
            let mut cdf = frame_cdfs.clone();
            cdf.init_symbol(&frame_cdfs);
            let rows = (row_starts[r], row_starts[r + 1].min(mi_rows));
            let cols = (col_starts[c], col_starts[c + 1].min(mi_cols));
            let mut tile = Tile::new(&ctx, bytes, cdf, rows, cols);
            if tile.decode(|row| progress.row_done(row / sb4)).is_err() {
                return;
            }
            if update && r * t.cols as usize + c == context_id {
                *saved_cdfs.lock().unwrap_or_else(|e| e.into_inner()) = Some(tile.cdf);
            }
            std::mem::forget(guard);
        });
        if progress.failed() {
            return Err(Fail);
        }
        if update {
            let saved = saved_cdfs.into_inner().unwrap_or_else(|e| e.into_inner()).ok_or(Fail)?;
            frame_cdfs.frame_end_update_cdf(&saved);
        }
        let mut result = lr_out.or(up_cdef).or(cdef_out).unwrap_or(pic);
        result.width = upscaled_width;
        result.height = height;

        // The reference update.
        let order = OrderInfo {
            enable_order_hint: seq.order_hint_bits > 0,
            order_hint_bits: seq.order_hint_bits,
            order_hint: h.order_hint,
            order_hints,
        };
        let motion = Arc::new(save_motion(&grid, &order, intra));
        let segment_ids = if seg.enabled && !seg.update_map {
            prev_seg
        } else {
            blocks.iter().map(|b| b.segment_id).collect()
        };
        let slot = Slot {
            pic: P::wrap(Arc::new(result)),
            cdfs: Arc::from(frame_cdfs),
            motion,
            segment_ids: Arc::new(segment_ids),
            mi_rows,
            mi_cols,
        };
        if h.show {
            self.showing = Some((slot.pic.clone(), h.grain));
        }
        for i in 0..8 {
            if h.refresh >> i & 1 == 1 {
                self.slots[i] = Some(slot.clone());
            }
        }
        self.parser.refresh(h, 0);
        Ok(())
    }
}
