//! Intra prediction of the bitstream specification, for any sample depth.
#![allow(clippy::needless_range_loop)] // index loops mirror the spec

use super::Pixel;

pub(crate) const DC_PRED: u8 = 0;
pub(crate) const V_PRED: u8 = 1;
pub(crate) const H_PRED: u8 = 2;
pub(crate) const D45_PRED: u8 = 3;
pub(crate) const D135_PRED: u8 = 4;
pub(crate) const D117_PRED: u8 = 5;
pub(crate) const D153_PRED: u8 = 6;
pub(crate) const D207_PRED: u8 = 7;
pub(crate) const D63_PRED: u8 = 8;
pub(crate) const TM_PRED: u8 = 9;

#[inline]
fn avg2<P: Pixel>(a: P, b: P) -> P {
    P::new((a.get() + b.get() + 1) >> 1)
}

#[inline]
fn avg3<P: Pixel>(a: P, b: P, c: P) -> P {
    P::new((a.get() + 2 * b.get() + c.get() + 2) >> 2)
}

/// Predicts an `n`x`n` block into `dst`. `above[0]` is the corner sample,
/// `above[1..]` the row above (`2 * n` samples), `left` the column to the
/// left; `bits` is the sample depth.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict<P: Pixel>(
    mode: u8,
    n: usize,
    above: &[P],
    left: &[P],
    have_left: bool,
    have_above: bool,
    bits: u32,
    dst: &mut [P],
    stride: usize,
) {
    let corner = above[0];
    let a = |j: isize| above[(j + 1) as usize];
    let above = &above[1..];
    let mut put = |i: usize, j: usize, v: P| dst[i * stride + j] = v;
    match mode {
        V_PRED => {
            for i in 0..n {
                dst[i * stride..i * stride + n].copy_from_slice(&above[..n]);
            }
        }
        H_PRED => {
            for i in 0..n {
                dst[i * stride..i * stride + n].fill(left[i]);
            }
        }
        D207_PRED => {
            let mut p = [[P::default(); 32]; 32];
            for j in 0..n {
                p[n - 1][j] = left[n - 1];
            }
            for i in 0..n - 1 {
                p[i][0] = avg2(left[i], left[i + 1]);
            }
            for i in 0..n.saturating_sub(2) {
                p[i][1] = avg3(left[i], left[i + 1], left[i + 2]);
            }
            p[n - 2][1] = P::new((left[n - 2].get() + 3 * left[n - 1].get() + 2) >> 2);
            for j in 2..n {
                for i in (0..n - 1).rev() {
                    p[i][j] = p[i + 1][j - 2];
                }
            }
            for i in 0..n {
                dst[i * stride..i * stride + n].copy_from_slice(&p[i][..n]);
            }
        }
        D45_PRED => {
            for i in 0..n {
                for j in 0..n {
                    let k = i + j;
                    let v = if k + 2 < 2 * n { avg3(above[k], above[k + 1], above[k + 2]) } else { above[2 * n - 1] };
                    put(i, j, v);
                }
            }
        }
        D63_PRED => {
            for i in 0..n {
                for j in 0..n {
                    let k = i / 2 + j;
                    let v = if i & 1 != 0 {
                        avg3(above[k], above[k + 1], above[k + 2])
                    } else {
                        avg2(above[k], above[k + 1])
                    };
                    put(i, j, v);
                }
            }
        }
        D117_PRED | D135_PRED | D153_PRED => {
            let mut p = [[P::default(); 32]; 32];
            match mode {
                D117_PRED => {
                    for j in 0..n {
                        p[0][j] = avg2(a(j as isize - 1), a(j as isize));
                    }
                    p[1][0] = avg3(left[0], corner, above[0]);
                    for j in 1..n {
                        p[1][j] = avg3(a(j as isize - 2), a(j as isize - 1), a(j as isize));
                    }
                    p[2][0] = avg3(corner, left[0], left[1]);
                    for i in 3..n {
                        p[i][0] = avg3(left[i - 3], left[i - 2], left[i - 1]);
                    }
                    for i in 2..n {
                        for j in 1..n {
                            p[i][j] = p[i - 2][j - 1];
                        }
                    }
                }
                D135_PRED => {
                    p[0][0] = avg3(left[0], corner, above[0]);
                    for j in 1..n {
                        p[0][j] = avg3(a(j as isize - 2), a(j as isize - 1), a(j as isize));
                    }
                    p[1][0] = avg3(corner, left[0], left[1]);
                    for i in 2..n {
                        p[i][0] = avg3(left[i - 2], left[i - 1], left[i]);
                    }
                    for i in 1..n {
                        for j in 1..n {
                            p[i][j] = p[i - 1][j - 1];
                        }
                    }
                }
                _ => {
                    p[0][0] = avg2(left[0], corner);
                    for i in 1..n {
                        p[i][0] = avg2(left[i - 1], left[i]);
                    }
                    p[0][1] = avg3(left[0], corner, above[0]);
                    p[1][1] = avg3(corner, left[0], left[1]);
                    for i in 2..n {
                        p[i][1] = avg3(left[i - 2], left[i - 1], left[i]);
                    }
                    for j in 2..n {
                        p[0][j] = avg3(a(j as isize - 3), a(j as isize - 2), a(j as isize - 1));
                    }
                    for i in 1..n {
                        for j in 2..n {
                            p[i][j] = p[i - 1][j - 2];
                        }
                    }
                }
            }
            for i in 0..n {
                dst[i * stride..i * stride + n].copy_from_slice(&p[i][..n]);
            }
        }
        TM_PRED => {
            let max = (1 << bits) - 1;
            for i in 0..n {
                let base = left[i].get() - corner.get();
                for j in 0..n {
                    put(i, j, P::new((above[j].get() + base).clamp(0, max)));
                }
            }
        }
        _ => {
            let log2 = n.trailing_zeros();
            let sum = |s: &[P]| s[..n].iter().map(|v| v.get()).sum::<i32>();
            let v = match (have_left, have_above) {
                (true, true) => (sum(left) + sum(above) + n as i32) >> (log2 + 1),
                (true, false) => (sum(left) + (n as i32 >> 1)) >> log2,
                (false, true) => (sum(above) + (n as i32 >> 1)) >> log2,
                (false, false) => 1 << (bits - 1),
            };
            for i in 0..n {
                dst[i * stride..i * stride + n].fill(P::new(v));
            }
        }
    }
}
