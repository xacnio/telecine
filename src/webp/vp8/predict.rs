//! Intra prediction (RFC 6386 section 12).
//!
//! Edges outside the frame read as 127 above (including the corner) and 129 to the left.

pub const DC_PRED: u8 = 0;
pub const V_PRED: u8 = 1;
pub const H_PRED: u8 = 2;
pub const TM_PRED: u8 = 3;
pub const B_PRED: u8 = 4;

pub const B_DC_PRED: u8 = 0;
pub const B_TM_PRED: u8 = 1;
pub const B_VE_PRED: u8 = 2;
pub const B_HE_PRED: u8 = 3;
pub const B_LD_PRED: u8 = 4;
pub const B_RD_PRED: u8 = 5;
pub const B_VR_PRED: u8 = 6;
pub const B_VL_PRED: u8 = 7;
pub const B_HD_PRED: u8 = 8;
pub const B_HU_PRED: u8 = 9;

/// The subblock mode a whole-block luma mode stands for in subblock mode contexts.
pub fn implied_bmode(ymode: u8) -> u8 {
    match ymode {
        V_PRED => B_VE_PRED,
        H_PRED => B_HE_PRED,
        TM_PRED => B_TM_PRED,
        _ => B_DC_PRED,
    }
}

/// Predicts an `n` x `n` block (16 for luma, 8 for chroma) into `out`.
/// `has_above` and `has_left` say whether those edges lie inside the frame; only DC cares.
#[allow(clippy::too_many_arguments)]
pub fn predict_block(
    mode: u8,
    n: usize,
    above: &[u8],
    left: &[u8],
    top_left: u8,
    has_above: bool,
    has_left: bool,
    out: &mut [u8],
) {
    match mode {
        DC_PRED => {
            let shift = n.trailing_zeros();
            let sum = |e: &[u8]| e[..n].iter().map(|&v| v as u32).sum::<u32>();
            let v = match (has_above, has_left) {
                (true, true) => (sum(above) + sum(left) + n as u32) >> (shift + 1),
                (true, false) => (sum(above) + (n as u32 >> 1)) >> shift,
                (false, true) => (sum(left) + (n as u32 >> 1)) >> shift,
                (false, false) => 128,
            };
            out[..n * n].fill(v as u8);
        }
        V_PRED => {
            for r in 0..n {
                out[r * n..r * n + n].copy_from_slice(&above[..n]);
            }
        }
        H_PRED => {
            for r in 0..n {
                out[r * n..r * n + n].fill(left[r]);
            }
        }
        _ => {
            for r in 0..n {
                let base = left[r] as i32 - top_left as i32;
                for c in 0..n {
                    out[r * n + c] = (base + above[c] as i32).clamp(0, 255) as u8;
                }
            }
        }
    }
}

#[inline]
fn avg2(x: u8, y: u8) -> u8 {
    ((x as u32 + y as u32 + 1) >> 1) as u8
}

#[inline]
fn avg3(x: u8, y: u8, z: u8) -> u8 {
    ((x as u32 + 2 * y as u32 + z as u32 + 2) >> 2) as u8
}

/// Predicts a 4x4 luma subblock. `a` holds the 4 pixels above and the 4 above-right,
/// `l` the 4 to the left, `p` the one above-left.
pub fn predict_sub(mode: u8, a: &[u8; 8], l: &[u8; 4], p: u8, out: &mut [u8; 16]) {
    // Edge from bottom-left, up through the corner, to the right.
    let e = [l[3], l[2], l[1], l[0], p, a[0], a[1], a[2], a[3]];
    let mut set = |r: usize, c: usize, v: u8| out[4 * r + c] = v;
    match mode {
        B_DC_PRED => {
            let s: u32 = a[..4].iter().chain(l.iter()).map(|&v| v as u32).sum();
            out.fill(((s + 4) >> 3) as u8);
        }
        B_TM_PRED => {
            for (r, &lr) in l.iter().enumerate() {
                for (c, &ac) in a[..4].iter().enumerate() {
                    set(r, c, (lr as i32 + ac as i32 - p as i32).clamp(0, 255) as u8);
                }
            }
        }
        B_VE_PRED => {
            let row = [avg3(p, a[0], a[1]), avg3(a[0], a[1], a[2]), avg3(a[1], a[2], a[3]), avg3(a[2], a[3], a[4])];
            for r in 0..4 {
                out[4 * r..4 * r + 4].copy_from_slice(&row);
            }
        }
        B_HE_PRED => {
            let col = [avg3(p, l[0], l[1]), avg3(l[0], l[1], l[2]), avg3(l[1], l[2], l[3]), avg3(l[2], l[3], l[3])];
            for r in 0..4 {
                out[4 * r..4 * r + 4].fill(col[r]);
            }
        }
        B_LD_PRED => {
            for r in 0..4 {
                for c in 0..4 {
                    let i = r + c;
                    let v = if i == 6 { avg3(a[6], a[7], a[7]) } else { avg3(a[i], a[i + 1], a[i + 2]) };
                    set(r, c, v);
                }
            }
        }
        B_RD_PRED => {
            for r in 0..4 {
                for c in 0..4 {
                    let i = 3 + c - r;
                    set(r, c, avg3(e[i], e[i + 1], e[i + 2]));
                }
            }
        }
        B_VR_PRED => {
            set(3, 0, avg3(e[1], e[2], e[3]));
            set(2, 0, avg3(e[2], e[3], e[4]));
            let v = avg3(e[3], e[4], e[5]);
            set(3, 1, v);
            set(1, 0, v);
            let v = avg2(e[4], e[5]);
            set(2, 1, v);
            set(0, 0, v);
            let v = avg3(e[4], e[5], e[6]);
            set(3, 2, v);
            set(1, 1, v);
            let v = avg2(e[5], e[6]);
            set(2, 2, v);
            set(0, 1, v);
            let v = avg3(e[5], e[6], e[7]);
            set(3, 3, v);
            set(1, 2, v);
            let v = avg2(e[6], e[7]);
            set(2, 3, v);
            set(0, 2, v);
            set(1, 3, avg3(e[6], e[7], e[8]));
            set(0, 3, avg2(e[7], e[8]));
        }
        B_VL_PRED => {
            set(0, 0, avg2(a[0], a[1]));
            set(1, 0, avg3(a[0], a[1], a[2]));
            let v = avg2(a[1], a[2]);
            set(2, 0, v);
            set(0, 1, v);
            let v = avg3(a[1], a[2], a[3]);
            set(1, 1, v);
            set(3, 0, v);
            let v = avg2(a[2], a[3]);
            set(0, 2, v);
            set(2, 1, v);
            let v = avg3(a[2], a[3], a[4]);
            set(3, 1, v);
            set(1, 2, v);
            let v = avg2(a[3], a[4]);
            set(2, 2, v);
            set(0, 3, v);
            let v = avg3(a[3], a[4], a[5]);
            set(3, 2, v);
            set(1, 3, v);
            set(2, 3, avg3(a[4], a[5], a[6]));
            set(3, 3, avg3(a[5], a[6], a[7]));
        }
        B_HD_PRED => {
            set(3, 0, avg2(e[0], e[1]));
            set(3, 1, avg3(e[0], e[1], e[2]));
            let v = avg2(e[1], e[2]);
            set(2, 0, v);
            set(3, 2, v);
            let v = avg3(e[1], e[2], e[3]);
            set(2, 1, v);
            set(3, 3, v);
            let v = avg2(e[2], e[3]);
            set(2, 2, v);
            set(1, 0, v);
            let v = avg3(e[2], e[3], e[4]);
            set(2, 3, v);
            set(1, 1, v);
            let v = avg2(e[3], e[4]);
            set(1, 2, v);
            set(0, 0, v);
            let v = avg3(e[3], e[4], e[5]);
            set(1, 3, v);
            set(0, 1, v);
            set(0, 2, avg3(e[4], e[5], e[6]));
            set(0, 3, avg3(e[5], e[6], e[7]));
        }
        _ => {
            // B_HU_PRED
            set(0, 0, avg2(l[0], l[1]));
            set(0, 1, avg3(l[0], l[1], l[2]));
            let v = avg2(l[1], l[2]);
            set(0, 2, v);
            set(1, 0, v);
            let v = avg3(l[1], l[2], l[3]);
            set(0, 3, v);
            set(1, 1, v);
            let v = avg2(l[2], l[3]);
            set(1, 2, v);
            set(2, 0, v);
            let v = avg3(l[2], l[3], l[3]);
            set(1, 3, v);
            set(2, 1, v);
            for (r, c) in [(2, 2), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3)] {
                set(r, c, l[3]);
            }
        }
    }
}
