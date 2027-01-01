//! Forward transforms, rate-distortion optimised quantisation with sign
//! data hiding, and the decoder's scaling and inverse transforms for the
//! reconstruction.

use super::cabac::{Counter, ONE};
use super::syntax::{last_ctx, last_prefix, remaining_bits, scan_order, sig_ctx};
use crate::hevcdec::tables::*;

/// Quantiser scales by QP % 6, about 2^20 / levelScale.
const QUANT: [i64; 6] = [26214, 23302, 20560, 18396, 16384, 14564];

/// What quantising a block needs to know.
#[derive(Clone, Copy)]
pub(super) struct Quant {
    pub qp: i32,
    pub log2: u32,
    pub chroma: bool,
    pub scan: usize,
    /// Lambda over the weight of this component's distortion.
    pub lambda: f64,
    pub hiding: bool,
}

/// The forward transform of residuals `r` of an `n` x `n` block into `c`,
/// scaled as the standard's inverse expects (about 2^(15 - 8 - log2)).
pub(super) fn forward(r: &[i32], c: &mut [i32], log2: u32, dst: bool) {
    let n = 1usize << log2;
    let mut t = [0i32; 32 * 32];
    // Columns, then rows: shifts of log2 + bitDepth - 9 and log2 + 6.
    for x in 0..n {
        line(&r[x..], n, &mut t[x..], n, n, log2 - 1, dst);
    }
    for k in 0..n {
        line(&t[k * n..], 1, &mut c[k * n..], 1, n, log2 + 6, dst);
    }
}

/// One dimension of the forward transform, `n` inputs `si` apart to `n`
/// outputs `so` apart. The cosine rows being even or odd, each takes the
/// sums or the differences of mirrored inputs.
fn line(input: &[i32], si: usize, out: &mut [i32], so: usize, n: usize, shift: u32, dst: bool) {
    let round = 1i32 << (shift - 1);
    if dst {
        for k in 0..4 {
            let sum: i32 = (0..4).map(|i| DST[k][i] * input[i * si]).sum();
            out[k * so] = (sum + round) >> shift;
        }
        return;
    }
    let half = n / 2;
    let step = 32 / n;
    let mut even = [0i32; 16];
    let mut odd = [0i32; 16];
    for i in 0..half {
        let (a, b) = (input[i * si], input[(n - 1 - i) * si]);
        even[i] = a + b;
        odd[i] = a - b;
    }
    for k in 0..n {
        let row = &DCT[k * step][..half];
        let src = if k % 2 == 0 { &even } else { &odd };
        let sum: i32 = row.iter().zip(&src[..half]).map(|(&m, &v)| m as i32 * v).sum();
        out[k * so] = (sum + round) >> shift;
    }
}

/// Transform skip's stand-in for [`forward`]: residuals `r` of a 4x4
/// block scaled as the decoder scales them back (8.6.4.2).
pub(super) fn skip_forward(r: &[i32], c: &mut [i32]) {
    for (c, &r) in c[..16].iter_mut().zip(&r[..16]) {
        *c = r << 5;
    }
}

/// Scaling (8.6.2, 8.6.3) and the inverse transform of `levels` into
/// residuals, as the decoder does them; `skip` for transform skip.
pub(super) fn reconstruct(levels: &[i16], res: &mut [i32], log2: u32, qp: i32, dst: bool, skip: bool) {
    let n = 1usize << log2;
    let scale = (LEVEL_SCALE[(qp % 6) as usize] as i64) << (qp / 6);
    let shift = 8 + log2 as i64 - 5;
    let round = 1i64 << (shift - 1);
    let (mut cols, mut rows) = (0, 0);
    for (i, (r, &l)) in res[..n * n].iter_mut().zip(levels).enumerate() {
        *r = if l == 0 {
            0
        } else {
            cols = cols.max(i % n + 1);
            rows = rows.max(i / n + 1);
            ((l as i64 * 16 * scale + round) >> shift).clamp(-32768, 32767) as i32
        };
    }
    if cols == 0 {
        return;
    }
    if skip {
        // tsShift of 5 + log2, then bdShift of 20 - bitDepth.
        for r in &mut res[..n * n] {
            *r = ((*r << (5 + log2)) + (1 << 11)) >> 12;
        }
        return;
    }
    crate::hevcdec::transform::inverse(res, log2, dst, 12, (-32768, 32767), cols, rows);
}

/// Bits of coding the last position at `x`, `y` (in the coded order).
fn last_bits(est: &Counter, log2: u32, chroma: bool, x: u32, y: u32) -> u32 {
    let (offset, shift) = last_ctx(log2, chroma);
    let max = 2 * log2 - 1;
    let mut bits = 0;
    for (base, v) in [(LAST_X, x), (LAST_Y, y)] {
        let (p, _, len) = last_prefix(v);
        for i in 0..p {
            bits += est.cost(base + offset + (i >> shift) as usize, 1);
        }
        if p < max {
            bits += est.cost(base + offset + (p >> shift) as usize, 0);
        }
        bits += len * ONE;
    }
    bits
}

/// Quantises transform coefficients `c` into `levels`, choosing each level,
/// which sub-blocks to code and the last position by rate and distortion
/// at the contexts of `est`; then hides signs. Returns whether any level
/// is left.
pub(super) fn quantise(c: &[i32], levels: &mut [i16], q: &Quant, est: &Counter) -> bool {
    WORK.with_borrow_mut(|w| quantise_with(w, c, levels, q, est))
}

/// Per-position arrays of [`quantise`], kept between calls.
#[derive(Default)]
struct Work {
    scaled: Vec<i64>,
    top: Vec<u32>,
    chosen: Vec<u32>,
    coded: Vec<f64>,
    zero: Vec<f64>,
    sig0: Vec<f64>,
    sig1: Vec<f64>,
    prefix: Vec<f64>,
}

thread_local! {
    static WORK: std::cell::RefCell<Work> = std::cell::RefCell::default();
}

fn quantise_with(w: &mut Work, c: &[i32], levels: &mut [i16], q: &Quant, est: &Counter) -> bool {
    // Every entry read is written first.
    fn reset<T: Copy + Default>(v: &mut Vec<T>, n: usize) -> &mut [T] {
        if v.len() < n {
            v.resize(n, T::default());
        }
        &mut v[..n]
    }
    let log2 = q.log2;
    let n = 1usize << log2;
    let qp = q.qp;
    let tshift = 15 - 8 - log2 as i32;
    let qbits = 14 + qp / 6 + tshift;
    let scale = QUANT[(qp % 6) as usize];
    // Squared error of coefficient units in sample units.
    let err_scale = 1.0 / ((scale * scale) as f64 * (1u64 << (2 * tshift)) as f64);
    let lambda = q.lambda / ONE as f64;
    let order = scan_order(log2, q.scan);
    let side = n / 4;
    let total = order.len();
    levels[..n * n].fill(0);

    // Level candidates: rounded and one below.
    let scaled = reset(&mut w.scaled, total);
    let top = reset(&mut w.top, total);
    let mut last_candidate = None;
    for s in 0..total {
        let v = c[order[s].k as usize].unsigned_abs() as i64 * scale;
        scaled[s] = v;
        let rounded = ((v + (1 << (qbits - 1))) >> qbits) as u32;
        top[s] = rounded.min(32767);
        if rounded > 0 {
            last_candidate = Some(s);
        }
    }
    let Some(last_candidate) = last_candidate else { return false };
    let dist = |s: usize, l: u32| {
        let e = (scaled[s] - ((l as i64) << qbits)) as f64;
        e * e * err_scale
    };

    // Per position, coding order: the chosen level, its cost and the
    // parts the last position search takes off.
    let chosen = reset(&mut w.chosen, total);
    let cost_coded = reset(&mut w.coded, total);
    let cost_zero = reset(&mut w.zero, total);
    let cost_sig0 = reset(&mut w.sig0, total);
    let cost_sig1 = reset(&mut w.sig1, total);
    let mut csbf = [[false; 8]; 8];
    let mut greater1_ctx = 1u32;
    let last_sub = last_candidate / 16;
    let cbf_ctx_gt1 = GT1 + if q.chroma { 16 } else { 0 };
    let gt2_base = GT2 + if q.chroma { 4 } else { 0 };
    // Per sub-block: cost of coding it against leaving it out.
    let mut sub_zero_cost = [0f64; 64];
    let mut sub_flag = [(0f64, 0f64); 64];
    for i in (0..=last_sub).rev() {
        let (xs, ys) = (order[i * 16].xs as usize, order[i * 16].ys as usize);
        let right = xs + 1 < side && csbf[ys][xs + 1];
        let below = ys + 1 < side && csbf[ys + 1][xs];
        let prev = right as u32 | (below as u32) << 1;
        let mut set = if i == 0 || q.chroma { 0 } else { 2 };
        if greater1_ctx == 0 {
            set += 1;
        }
        let mut c1 = 1u32;
        let mut gt1_count = 0;
        let mut first_g1 = true;
        let mut rice = 0u32;
        let mut coded_any = false;
        let mut zero_cost = 0.0;
        let mut coded_cost = 0.0;
        let first = if i == last_sub { last_candidate % 16 } else { 15 };
        for p in (0..=first).rev() {
            let s = i * 16 + p;
            let (xp, yp) = (order[s].xp as usize, order[s].yp as usize);
            let d0 = dist(s, 0);
            cost_zero[s] = d0;
            zero_cost += d0;
            let sig = sig_ctx(log2, q.chroma, q.scan, xs, ys, xp, yp, prev);
            let is_last = s == last_candidate;
            cost_sig0[s] = if is_last { 0.0 } else { est.cost(sig, 0) as f64 * lambda };
            cost_sig1[s] = if is_last { 0.0 } else { est.cost(sig, 1) as f64 * lambda };
            let t = top[s];
            if t == 0 {
                chosen[s] = 0;
                cost_coded[s] = d0 + cost_sig0[s];
                coded_cost += cost_coded[s];
                continue;
            }
            // Bits of a nonzero level `l` here.
            let level_bits = |l: u32| -> u32 {
                let mut bits = ONE; // sign
                if gt1_count < 8 {
                    let ctx = cbf_ctx_gt1 + set * 4 + c1.min(3) as usize;
                    bits += est.cost(ctx, (l > 1) as u32);
                    if l > 1 {
                        if first_g1 {
                            bits += est.cost(gt2_base + set, (l > 2) as u32);
                            if l > 2 {
                                bits += remaining_bits(l - 3, rice) * ONE;
                            }
                        } else {
                            bits += remaining_bits(l - 2, rice) * ONE;
                        }
                    }
                } else {
                    bits += remaining_bits(l - 1, rice) * ONE;
                }
                bits
            };
            let mut best = (d0 + cost_sig0[s], 0u32);
            if is_last {
                best.0 = f64::MAX;
            }
            let low = if t > 2 { t - 1 } else { 1 };
            for l in low..=t {
                let cost = dist(s, l) + cost_sig1[s] + level_bits(l) as f64 * lambda;
                if cost < best.0 {
                    best = (cost, l);
                }
            }
            let l = best.1;
            chosen[s] = l;
            cost_coded[s] = best.0;
            coded_cost += best.0;
            if l > 0 {
                coded_any = true;
                if gt1_count < 8 {
                    gt1_count += 1;
                    if l > 1 {
                        c1 = 0;
                        if first_g1 {
                            first_g1 = false;
                            if l > 3 << rice {
                                rice = (rice + 1).min(4);
                            }
                        } else if l > 3 << rice {
                            rice = (rice + 1).min(4);
                        }
                    } else if c1 > 0 && c1 < 3 {
                        c1 += 1;
                    }
                } else if l > 3 << rice {
                    rice = (rice + 1).min(4);
                }
            }
        }
        sub_zero_cost[i] = zero_cost;
        if i < last_sub && i > 0 {
            let ctx = CODED_SUB_BLOCK + (right || below) as usize + if q.chroma { 2 } else { 0 };
            sub_flag[i] = (est.cost(ctx, 0) as f64 * lambda, est.cost(ctx, 1) as f64 * lambda);
            // A sub-block cheaper left out is dropped.
            if !coded_any || zero_cost + sub_flag[i].0 < coded_cost + sub_flag[i].1 {
                for p in 0..16 {
                    chosen[i * 16 + p] = 0;
                    cost_coded[i * 16 + p] = cost_zero[i * 16 + p];
                }
                coded_any = false;
            }
        }
        csbf[ys][xs] = coded_any || i == 0 || i == last_sub;
        if coded_any {
            greater1_ctx = c1;
        }
    }

    // The last position: the best place to stop, or nothing at all.
    let mut best_cost = 0.0;
    for &z in &cost_zero[..=last_candidate] {
        best_cost += z;
    }
    let mut best_last = None;
    let mut before = 0.0; // cost of the positions up to s, as coded
    let mut after_zero: f64 = cost_zero[..=last_candidate].iter().sum();
    let prefix = reset(&mut w.prefix, last_candidate + 1);
    for s in 0..=last_candidate {
        prefix[s] = before;
        before += cost_coded[s];
        let i = s / 16;
        if i < last_sub && i > 0 && (s % 16 == 15) {
            before += if chosen[i * 16..i * 16 + 16].iter().any(|&l| l > 0) { sub_flag[i].1 } else { sub_flag[i].0 };
        }
    }
    for s in 0..=last_candidate {
        after_zero -= cost_zero[s];
        if chosen[s] == 0 {
            continue;
        }
        let k = order[s].k as usize;
        let (x, y) = ((k % n) as u32, (k / n) as u32);
        let (x, y) = if q.scan == 2 { (y, x) } else { (x, y) };
        // Ending here: the sig flag here isn't coded, later ones are zero.
        let cost = prefix[s] + cost_coded[s] - cost_sig1[s] + after_zero + last_bits(est, log2, q.chroma, x, y) as f64 * lambda;
        if cost < best_cost {
            best_cost = cost;
            best_last = Some(s);
        }
    }
    let Some(last) = best_last else { return false };
    let _ = sub_zero_cost;
    for s in 0..=last {
        let l = chosen[s];
        if l > 0 {
            let k = order[s].k as usize;
            levels[k] = if c[k] < 0 { -(l as i16) } else { l as i16 };
        }
    }
    if q.hiding {
        hide_signs(c, levels, q, scaled, qbits, last);
    }
    true
}

/// Sign data hiding (7.4.9.11): in each sub-block whose first and last
/// levels are more than three positions apart, the sum of the levels is
/// made even for a positive first level and odd for a negative one, by the
/// cheapest change of one level by one.
fn hide_signs(c: &[i32], levels: &mut [i16], q: &Quant, scaled: &[i64], qbits: i32, last: usize) {
    let order = scan_order(q.log2, q.scan);
    let index = |i: usize, p: usize| order[i * 16 + p].k as usize;
    let unit = 1i64 << qbits;
    for i in 0..=last / 16 {
        let mut first = None;
        let mut end = None;
        let mut sum = 0u32;
        for p in 0..16 {
            let l = levels[index(i, p)];
            if l != 0 {
                first.get_or_insert(p);
                end = Some(p);
                sum += l.unsigned_abs() as u32;
            }
        }
        let (Some(first), Some(end)) = (first, end) else { continue };
        if end - first <= 3 {
            continue;
        }
        let negative = levels[index(i, first)] < 0;
        if (sum & 1 == 1) == negative {
            continue;
        }
        // Change in squared error, in units of the scaled coefficient, for
        // each position moving up or down by one.
        let mut best = (i64::MAX, 0usize, 0i32);
        for p in 0..16 {
            let s = i * 16 + p;
            let k = index(i, p);
            let l = levels[k].unsigned_abs() as i64;
            let err = |l: i64| {
                let e = scaled[s] - l * unit;
                e.saturating_mul(e) / unit.max(1)
            };
            let now = err(l);
            if l > 0 {
                if l < 32767 {
                    let up = err(l + 1) - now;
                    if up < best.0 {
                        best = (up, p, 1);
                    }
                }
                // Down, unless it moves the first or last level.
                if l > 1 || (p != first && p != end) {
                    let down = err(l - 1) - now;
                    if down < best.0 {
                        best = (down, p, -1);
                    }
                }
            } else if p > first && p < end {
                // A new level between them, charged a little for its bits.
                let up = err(1) - now + unit / 4;
                if up < best.0 {
                    best = (up, p, 1);
                }
            }
        }
        let (_, p, delta) = best;
        let k = index(i, p);
        let l = levels[k].unsigned_abs() as i32 + delta;
        let negative = if levels[k] != 0 { levels[k] < 0 } else { c[k] < 0 };
        levels[k] = if negative { -(l as i16) } else { l as i16 };
    }
}

/// Sum of absolute Hadamard-transformed differences, in 8x8 blocks, or
/// 4x4 ones for a 4x4 block.
pub(super) fn satd(diff: &[i32], n: usize) -> u64 {
    if n == 4 {
        return satd4(diff, 4) as u64;
    }
    let mut total = 0u64;
    for by in (0..n).step_by(8) {
        for bx in (0..n).step_by(8) {
            total += satd8(&diff[by * n + bx..], n) as u64;
        }
    }
    total
}

fn satd4(d: &[i32], stride: usize) -> u32 {
    let mut m = [[0i32; 4]; 4];
    for y in 0..4 {
        let r = &d[y * stride..y * stride + 4];
        let (a, b) = (r[0] + r[1], r[0] - r[1]);
        let (c, e) = (r[2] + r[3], r[2] - r[3]);
        m[y] = [a + c, b + e, a - c, b - e];
    }
    let mut sum = 0u32;
    for x in 0..4 {
        let (a, b) = (m[0][x] + m[1][x], m[0][x] - m[1][x]);
        let (c, e) = (m[2][x] + m[3][x], m[2][x] - m[3][x]);
        sum += ((a + c).abs() + (b + e).abs() + (a - c).abs() + (b - e).abs()) as u32;
    }
    sum.div_ceil(2)
}

fn satd8(d: &[i32], stride: usize) -> u32 {
    let h8 = |v: [i32; 8]| {
        let a = [v[0] + v[4], v[1] + v[5], v[2] + v[6], v[3] + v[7], v[0] - v[4], v[1] - v[5], v[2] - v[6], v[3] - v[7]];
        let b = [a[0] + a[2], a[1] + a[3], a[0] - a[2], a[1] - a[3], a[4] + a[6], a[5] + a[7], a[4] - a[6], a[5] - a[7]];
        [b[0] + b[1], b[0] - b[1], b[2] + b[3], b[2] - b[3], b[4] + b[5], b[4] - b[5], b[6] + b[7], b[6] - b[7]]
    };
    let m: [[i32; 8]; 8] = std::array::from_fn(|y| h8(std::array::from_fn(|x| d[y * stride + x])));
    let sum: u32 = (0..8).map(|x| h8(std::array::from_fn(|y| m[y][x])).iter().map(|v| v.unsigned_abs()).sum::<u32>()).sum();
    (sum + 2) / 4
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hevcenc::syntax::scans;
    use crate::hevcdec::cabac::contexts;

    #[test]
    fn the_inverse_undoes_the_forward_transform() {
        for log2 in 2..=5u32 {
            let n = 1usize << log2;
            let r: Vec<i32> = (0..n * n).map(|i| ((i * 37 + i / n * 11) % 61) as i32 - 30).collect();
            let mut c = vec![0i32; n * n];
            forward(&r, &mut c, log2, log2 == 2);
            // At QP 4 a level step is one residual step.
            let qbits = 14 + 7 - log2;
            let levels: Vec<i16> =
                c.iter().map(|&v| (v.signum() as i64 * ((v.abs() as i64 * QUANT[4] + (1 << (qbits - 1))) >> qbits)) as i16).collect();
            let mut back = vec![0i32; n * n];
            reconstruct(&levels, &mut back, log2, 4, log2 == 2, false);
            let error: i32 = r.iter().zip(&back).map(|(a, b)| (a - b).abs()).sum();
            assert!(error as usize <= n * n / 2, "{n}: {error}");
        }
    }

    #[test]
    fn hides_signs_in_the_parity() {
        let n = 8;
        let r: Vec<i32> = (0..n * n).map(|i| ((i * 53 + 7) % 97) as i32 - 48).collect();
        let mut c = vec![0i32; n * n];
        forward(&r, &mut c, 3, false);
        let mut levels = vec![0i16; n * n];
        let q = Quant { qp: 10, log2: 3, chroma: false, scan: 0, lambda: 2.0, hiding: true };
        assert!(quantise(&c, &mut levels, &q, &Counter::new(contexts(0, 10))));
        let (sub, pos) = scans(3, 0);
        for &(xs, ys) in sub {
            let at: Vec<i16> = pos.iter().map(|&(x, y)| levels[(ys as usize * 4 + y as usize) * n + xs as usize * 4 + x as usize]).collect();
            let (Some(first), Some(last)) = (at.iter().position(|&l| l != 0), at.iter().rposition(|&l| l != 0)) else { continue };
            if last - first > 3 {
                let sum: i32 = at.iter().map(|l| l.abs() as i32).sum();
                assert_eq!(sum & 1 == 1, at[first] < 0);
            }
        }
    }
}
