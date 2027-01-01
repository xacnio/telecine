//! Writes a frame: the frame header and modes (the first partition), then
//! the token partitions, with the probability updates that pay for
//! themselves.

use super::search::{sub_mv_ctx, Mb};
use super::{Coded, Probs, Refresh, MODE_DELTAS, REF_DELTAS};
use crate::webp::vp8::bool_coder::BoolEncoder;
use crate::webp::vp8::inter::{self, Bounds, MbInfo, Mv};
use crate::webp::vp8::predict::*;
use crate::webp::vp8::tables::KF_BMODE_PROBS;
use crate::webp::vp8::tokens::*;
use crate::webp::vp8::trees::*;

/// Facts of the frame being written.
pub(super) struct FrameInfo {
    pub key: bool,
    pub width: usize,
    pub height: usize,
    pub mbw: usize,
    pub mbh: usize,
    pub qi: usize,
    pub level: u8,
    pub parts_log2: u32,
    pub refresh: Refresh,
}

fn put_tree(e: &mut BoolEncoder, tree: &[i8], probs: &[u8], leaf: u8) {
    let (path, n) = tree_path(tree, leaf);
    for &(i, bit) in &path[..n] {
        e.put(bit, probs[i]);
    }
}

/// Calls `f(probability index, bit)` for each decision coding vector
/// component `v` (quarter samples).
fn mv_component(v: i32, mut f: impl FnMut(usize, bool)) {
    let x = v.unsigned_abs();
    if x < 8 {
        f(0, false);
        let (path, n) = tree_path(&SMALL_MV_TREE, x as u8);
        for &(i, bit) in &path[..n] {
            f(2 + i, bit);
        }
    } else {
        f(0, true);
        for i in (0..3).chain((4..10).rev()) {
            f(9 + i, (x >> i) & 1 == 1);
        }
        if x & 0xfff0 != 0 {
            f(9 + 3, (x >> 3) & 1 == 1);
        }
    }
    if x != 0 {
        f(1, v < 0);
    }
}

/// Calls `f(component, value)` for the difference of `mv` from `best`.
fn mv_diff(mv: Mv, best: Mv, mut f: impl FnMut(usize, i32)) {
    f(0, (mv.y - best.y) / 2);
    f(1, (mv.x - best.x) / 2);
}

/// The vectors a macroblock codes against its best one: one for NEWMV,
/// those of the new subblock vectors for SPLITMV.
fn coded_mvs(mb: &Mb, above: &MbInfo, left: &MbInfo, best: Mv, mut f: impl FnMut(Mv, Mv)) {
    match mb.info.ymode {
        NEWMV => f(mb.info.mv, best),
        SPLITMV => {
            let part = &SPLITS[mb.split as usize];
            for j in 0..SPLIT_COUNTS[mb.split as usize] {
                let k = part.iter().position(|&p| p as usize == j).unwrap_or(0);
                let (l, a) = sub_neighbours(mb, above, left, k);
                if sub_mode(mb.mvs[k], l, a) == SUB_NEW {
                    f(mb.mvs[k], best);
                }
            }
        }
        _ => {}
    }
}

fn sub_neighbours(mb: &Mb, above: &MbInfo, left: &MbInfo, k: usize) -> (Mv, Mv) {
    let l = if k & 3 == 0 { left.right[k >> 2] } else { mb.mvs[k - 1] };
    let a = if k < 4 { above.bottom[k] } else { mb.mvs[k - 4] };
    (l, a)
}

fn sub_mode(mv: Mv, l: Mv, a: Mv) -> u8 {
    if mv == l {
        SUB_LEFT
    } else if mv == a {
        SUB_ABOVE
    } else if mv.is_zero() {
        SUB_ZERO
    } else {
        SUB_NEW
    }
}

/// Neighbours of macroblock (`mx`, `my`) for vector prediction.
fn neighbours(mbs: &[Mb], mbw: usize, mx: usize, my: usize) -> (MbInfo, MbInfo, MbInfo) {
    let at = |x: usize, y: usize| mbs[y * mbw + x].info;
    let above = if my > 0 { at(mx, my - 1) } else { MbInfo::default() };
    let left = if mx > 0 { at(mx - 1, my) } else { MbInfo::default() };
    let above_left = if my > 0 && mx > 0 { at(mx - 1, my - 1) } else { MbInfo::default() };
    (above, left, above_left)
}

/// The best vector of an inter macroblock and the probabilities of its mode.
fn predict_mv(mbs: &[Mb], f: &FrameInfo, mx: usize, my: usize) -> (MbInfo, MbInfo, [Mv; 3], [u8; 4]) {
    let mb = &mbs[my * f.mbw + mx];
    let (above, left, above_left) = neighbours(mbs, f.mbw, mx, my);
    let (near, cnt) = inter::near_mvs(&above, &left, &above_left, mb.info.ref_frame, &[false; 4]);
    let bounds = Bounds::new(mx, my, f.mbw, f.mbh);
    let near = near.map(|m| bounds.clamp(m));
    (above, left, near, std::array::from_fn(|k| MODE_CONTEXTS[cnt[k]][k]))
}

/// Feeds one macroblock's tokens to `sink`; `top` and `left` are the
/// contexts around it, updated.
fn emit_mb<S: TokenSink>(sink: &mut S, mb: &Mb, levels: &[i16], top: &mut [u8; 9], left: &mut [u8; 9]) {
    let has_y2 = mb.has_y2();
    if mb.skip() {
        top[..8].fill(0);
        left[..8].fill(0);
        if has_y2 {
            top[8] = 0;
            left[8] = 0;
        }
        return;
    }
    let mut off = [0usize; 25];
    let mut at = mb.start as usize;
    for (slot, o) in off.iter_mut().enumerate() {
        *o = at;
        at += mb.counts[slot] as usize;
    }
    let lv = |slot: usize| &levels[off[slot]..off[slot] + mb.counts[slot] as usize];
    let first = if has_y2 {
        put_block(sink, TYPE_Y2, (top[8] + left[8]) as usize, lv(24), 0);
        let nz = (mb.counts[24] > 0) as u8;
        (top[8], left[8]) = (nz, nz);
        1
    } else {
        0
    };
    let ty = if has_y2 { TYPE_Y_AFTER_Y2 } else { TYPE_Y_WITH_DC };
    for b in 0..16 {
        let (bx, by) = (b & 3, b >> 2);
        put_block(sink, ty, (top[bx] + left[by]) as usize, lv(b), first);
        let nz = (mb.counts[b] > 0) as u8;
        (top[bx], left[by]) = (nz, nz);
    }
    for k in 0..2 {
        for b in 0..4 {
            let (bx, by) = (b & 1, b >> 1);
            let (ti, li) = (4 + 2 * k + bx, 4 + 2 * k + by);
            let slot = 16 + 4 * k + b;
            put_block(sink, TYPE_UV, (top[ti] + left[li]) as usize, lv(slot), 0);
            let nz = (mb.counts[slot] > 0) as u8;
            (top[ti], left[li]) = (nz, nz);
        }
    }
}

/// Feeds the tokens of the rows of partition `part` to `sink`.
fn emit_partition<S: TokenSink>(sink: &mut S, f: &FrameInfo, mbs: &[Mb], rows: &[Vec<i16>], part: usize) {
    let parts = 1 << f.parts_log2;
    for my in (part..f.mbh).step_by(parts) {
        let mut left = [0u8; 9];
        for mx in 0..f.mbw {
            let mut top = if my > 0 { mbs[(my - 1) * f.mbw + mx].nz_bottom } else { [0; 9] };
            emit_mb(sink, &mbs[my * f.mbw + mx], &rows[my], &mut top, &mut left);
        }
    }
}

/// The probability of a zero that fits `n0` zeros and `n1` ones.
fn prob(n0: u32, n1: u32) -> u8 {
    let total = n0 as u64 + n1 as u64;
    if total == 0 {
        return 128;
    }
    ((n0 as u64 * 256 + total / 2) / total).clamp(1, 255) as u8
}

fn branch_bits(bits: &[u16; 257], [n0, n1]: [u32; 2], p: u8) -> u64 {
    n0 as u64 * cost(bits, p, false) as u64 + n1 as u64 * cost(bits, p, true) as u64
}

/// New probabilities of a tree from the leaves' counts, when sending them
/// (eight bits each) saves bits.
fn tree_update(bits: &[u16; 257], tree: &[i8], old: &[u8], counts: &[u32]) -> Option<Vec<u8>> {
    let mut branches = vec![[0u32; 2]; old.len()];
    for (leaf, &n) in counts.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let (path, len) = tree_path(tree, leaf as u8);
        for &(i, bit) in &path[..len] {
            branches[i][bit as usize] += n;
        }
    }
    let new: Vec<u8> = branches.iter().map(|&[a, b]| prob(a, b)).collect();
    let before: u64 = branches.iter().zip(old).map(|(&c, &p)| branch_bits(bits, c, p)).sum();
    let after: u64 = branches.iter().zip(&new).map(|(&c, &p)| branch_bits(bits, c, p)).sum();
    (after + old.len() as u64 * 8 * 256 < before).then_some(new)
}

/// Writes the frame; `base` holds the probabilities in effect before it.
pub(super) fn frame(f: &FrameInfo, mbs: &[Mb], rows: &[Vec<i16>], base: super::Probs) -> Coded {
    let bits = bit_costs();
    let parts = 1usize << f.parts_log2;
    let n = mbs.len() as u32;
    // Coefficient probabilities from the tokens, partitions counted on threads.
    let counts = std::thread::scope(|s| {
        let handles: Vec<_> = (0..parts)
            .map(|p| {
                s.spawn(move || {
                    let mut counter = TokenCounter::new();
                    emit_partition(&mut counter, f, mbs, rows, p);
                    counter
                })
            })
            .collect();
        let mut total = TokenCounter::new();
        for h in handles {
            let c = h.join().expect("token counting thread");
            for (t, c) in total.counts.as_flattened_mut().as_flattened_mut().as_flattened_mut().iter_mut().zip(
                c.counts.as_flattened().as_flattened().as_flattened(),
            ) {
                t[0] += c[0];
                t[1] += c[1];
            }
        }
        total
    });
    let (coeff, sent) = choose_probs_from(&counts, &bits, &base.coeff);
    let mut probs = Probs { coeff: *coeff, ..base };

    // Frame-level probabilities of the modes.
    let skipped = mbs.iter().filter(|m| m.skip()).count() as u32;
    let skip_prob = prob(n - skipped, skipped);
    let intra = mbs.iter().filter(|m| m.info.ref_frame == 0).count() as u32;
    let last = mbs.iter().filter(|m| m.info.ref_frame == 1).count() as u32;
    let golden = mbs.iter().filter(|m| m.info.ref_frame == 2).count() as u32;
    let p_intra = prob(intra, n - intra);
    let p_last = prob(last, n - intra - last);
    let p_golden = prob(golden, n - intra - last - golden);
    let mut y_update = None;
    let mut uv_update = None;
    if !f.key {
        let mut ycount = [0u32; 5];
        let mut uvcount = [0u32; 4];
        for m in mbs.iter().filter(|m| m.info.ref_frame == 0) {
            ycount[m.info.ymode as usize] += 1;
            uvcount[m.uv_mode as usize] += 1;
        }
        y_update = tree_update(&bits, &YMODE_TREE, &base.ymode, &ycount);
        uv_update = tree_update(&bits, &UV_MODE_TREE, &base.uvmode, &uvcount);
        if let Some(p) = &y_update {
            probs.ymode.copy_from_slice(p);
        }
        if let Some(p) = &uv_update {
            probs.uvmode.copy_from_slice(p);
        }
    }
    // Vector probabilities from the vectors coded.
    let mut mv_sent = [[false; 19]; 2];
    if !f.key {
        let mut branches = [[[0u32; 2]; 19]; 2];
        for my in 0..f.mbh {
            for mx in 0..f.mbw {
                let mb = &mbs[my * f.mbw + mx];
                if mb.info.ref_frame == 0 || !matches!(mb.info.ymode, NEWMV | SPLITMV) {
                    continue;
                }
                let (above, left, near, _) = predict_mv(mbs, f, mx, my);
                coded_mvs(mb, &above, &left, near[0], |mv, best| {
                    mv_diff(mv, best, |comp, v| mv_component(v, |i, bit| branches[comp][i][bit as usize] += 1));
                });
            }
        }
        for comp in 0..2 {
            for i in 0..19 {
                let c = branches[comp][i];
                let new = (prob(c[0], c[1]) >> 1) << 1;
                let new = new.max(1);
                let old = base.mv[comp][i];
                let upd = MV_UPDATE_PROBS[comp][i];
                let flag = cost(&bits, upd, true) as i64 - cost(&bits, upd, false) as i64;
                let saving = branch_bits(&bits, c, old) as i64 - branch_bits(&bits, c, new) as i64 - 7 * 256 - flag;
                if new != old && saving > 0 {
                    probs.mv[comp][i] = new;
                    mv_sent[comp][i] = true;
                }
            }
        }
    }

    // The first partition: the frame header and the modes.
    let mut e = BoolEncoder::with_capacity(mbs.len() * 4 + 1024);
    if f.key {
        e.put_literal(0, 1); // color space
        e.put_literal(0, 1); // clamping required
    }
    e.put_literal(0, 1); // no segmentation
    e.put_literal(0, 1); // normal loop filter
    e.put_literal(f.level as u32, 6);
    e.put_literal(0, 3); // sharpness
    e.put_literal(1, 1); // filter level deltas
    e.put_literal(f.key as u32, 1); // sent again on key frames, which reset them
    if f.key {
        for &d in REF_DELTAS.iter().chain(&MODE_DELTAS) {
            e.put_literal(1, 1);
            e.put_literal(d.unsigned_abs() as u32, 6);
            e.put_literal((d < 0) as u32, 1);
        }
    }
    e.put_literal(f.parts_log2, 2);
    e.put_literal(f.qi as u32, 7);
    e.put_literal(0, 5); // no quantizer deltas
    if f.key {
        e.put_literal(1, 1); // the probabilities stay
    } else {
        e.put_literal(f.refresh.golden as u32, 1);
        e.put_literal(0, 1); // altref not refreshed
        if !f.refresh.golden {
            e.put_literal(0, 2);
        }
        // The old golden frame, when it's replaced, becomes the altref.
        e.put_literal(if f.refresh.golden && f.refresh.golden_to_alt { 2 } else { 0 }, 2);
        e.put_literal(0, 1); // golden sign bias
        e.put_literal(0, 1); // altref sign bias
        e.put_literal(1, 1); // the probabilities stay
        e.put_literal(1, 1); // refresh last
    }
    put_prob_updates(&mut e, &probs.coeff, &sent);
    e.put_literal(1, 1); // skip flags
    e.put_literal(skip_prob as u32, 8);
    if !f.key {
        e.put_literal(p_intra as u32, 8);
        e.put_literal(p_last as u32, 8);
        e.put_literal(p_golden as u32, 8);
        for update in [&y_update, &uv_update] {
            e.put_literal(update.is_some() as u32, 1);
            for &p in update.iter().flat_map(|p| p.iter()) {
                e.put_literal(p as u32, 8);
            }
        }
        for comp in 0..2 {
            for i in 0..19 {
                e.put(mv_sent[comp][i], MV_UPDATE_PROBS[comp][i]);
                if mv_sent[comp][i] {
                    e.put_literal(probs.mv[comp][i] as u32 >> 1, 7);
                }
            }
        }
    }
    for my in 0..f.mbh {
        for mx in 0..f.mbw {
            let mb = &mbs[my * f.mbw + mx];
            e.put(mb.skip(), skip_prob);
            if f.key {
                put_tree(&mut e, &KF_YMODE_TREE, &KF_YMODE_PROBS, mb.info.ymode);
                if mb.info.ymode == B_PRED {
                    let above = if my > 0 { mbs[(my - 1) * f.mbw + mx].info.bottom_modes } else { [B_DC_PRED; 4] };
                    let left = if mx > 0 { mbs[my * f.mbw + mx - 1].info.right_modes } else { [B_DC_PRED; 4] };
                    for b in 0..16 {
                        let a = if b < 4 { above[b] } else { mb.bmodes[b - 4] };
                        let l = if b & 3 == 0 { left[b >> 2] } else { mb.bmodes[b - 1] };
                        put_tree(&mut e, &BMODE_TREE, &KF_BMODE_PROBS[a as usize][l as usize], mb.bmodes[b]);
                    }
                }
                put_tree(&mut e, &UV_MODE_TREE, &KF_UV_MODE_PROBS, mb.uv_mode);
                continue;
            }
            e.put(mb.info.ref_frame > 0, p_intra);
            if mb.info.ref_frame == 0 {
                put_tree(&mut e, &YMODE_TREE, &probs.ymode, mb.info.ymode);
                if mb.info.ymode == B_PRED {
                    for &m in &mb.bmodes {
                        put_tree(&mut e, &BMODE_TREE, &BMODE_PROBS, m);
                    }
                }
                put_tree(&mut e, &UV_MODE_TREE, &probs.uvmode, mb.uv_mode);
                continue;
            }
            e.put(mb.info.ref_frame > 1, p_last);
            if mb.info.ref_frame > 1 {
                e.put(mb.info.ref_frame > 2, p_golden);
            }
            let (above, left, near, mode_probs) = predict_mv(mbs, f, mx, my);
            put_tree(&mut e, &MV_REF_TREE, &mode_probs, mb.info.ymode);
            debug_assert!(mb.info.ymode != NEARESTMV || mb.info.mv == near[1]);
            debug_assert!(mb.info.ymode != NEARMV || mb.info.mv == near[2]);
            let put_mv = |e: &mut BoolEncoder, mv: Mv, best: Mv| {
                mv_diff(mv, best, |comp, v| mv_component(v, |i, bit| e.put(bit, probs.mv[comp][i])));
            };
            match mb.info.ymode {
                NEWMV => put_mv(&mut e, mb.info.mv, near[0]),
                SPLITMV => {
                    put_tree(&mut e, &SPLIT_TREE, &SPLIT_PROBS, mb.split);
                    let part = &SPLITS[mb.split as usize];
                    for j in 0..SPLIT_COUNTS[mb.split as usize] {
                        let k = part.iter().position(|&p| p as usize == j).unwrap_or(0);
                        let (l, a) = sub_neighbours(mb, &above, &left, k);
                        let sub = sub_mode(mb.mvs[k], l, a);
                        put_tree(&mut e, &SUB_MV_TREE, &SUB_MV_PROBS[sub_mv_ctx(l, a)], sub);
                        if sub == SUB_NEW {
                            put_mv(&mut e, mb.mvs[k], near[0]);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let first = finish(e);

    // The token partitions, a thread each.
    let tokens: Vec<Vec<u8>> = std::thread::scope(|s| {
        let probs = &probs.coeff;
        let handles: Vec<_> = (0..parts)
            .map(|p| {
                s.spawn(move || {
                    let mut enc = BoolEncoder::with_capacity(1 << 16);
                    emit_partition(&mut TokenWriter { enc: &mut enc, probs }, f, mbs, rows, p);
                    finish(enc)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("token partition thread")).collect()
    });

    let mut out = Vec::with_capacity(10 + first.len() + tokens.iter().map(|t| t.len() + 3).sum::<usize>());
    let tag = (!f.key as u32) | (1 << 4) | ((first.len() as u32) << 5);
    out.extend_from_slice(&tag.to_le_bytes()[..3]);
    if f.key {
        out.extend_from_slice(&[0x9d, 0x01, 0x2a]);
        out.extend_from_slice(&(f.width as u16).to_le_bytes());
        out.extend_from_slice(&(f.height as u16).to_le_bytes());
    }
    out.extend_from_slice(&first);
    for t in &tokens[..parts - 1] {
        out.extend_from_slice(&(t.len() as u32).to_le_bytes()[..3]);
    }
    for t in &tokens {
        out.extend_from_slice(t);
    }
    let sent = if f.key { [63, 128, 128, skip_prob] } else { [p_intra, p_last, p_golden, skip_prob] };
    Coded { data: out, probs, sent, level: f.level }
}

/// Ends a partition as other encoders do, with 32 zeros after the data.
fn finish(mut e: BoolEncoder) -> Vec<u8> {
    for _ in 0..32 {
        e.put(false, 128);
    }
    e.finish()
}
