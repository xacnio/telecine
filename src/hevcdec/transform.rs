//! Inverse transforms (8.6.4): the 4 to 32 point integer cosine
//! transforms, the 4x4 sine transform and transform skip.

use super::tables::{DCT, DST};

/// Turns the scaled coefficients of an `n` x `n` block, rows of `n`, into
/// residuals in place: the first stage clipped to `clip`, the second
/// shifted down by `shift`. Only the first `cols` columns and `rows` rows
/// may hold coefficients.
pub(super) fn inverse(c: &mut [i32], log2: u32, dst: bool, shift: u32, clip: (i32, i32), cols: usize, rows: usize) {
    #[cfg(target_arch = "x86_64")]
    if super::inter::wide() {
        // SAFETY: The CPU has AVX2.
        return unsafe { inverse_avx2(c, log2, dst, shift, clip, cols, rows) };
    }
    inverse_any(c, log2, dst, shift, clip, cols, rows)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn inverse_avx2(c: &mut [i32], log2: u32, dst: bool, shift: u32, clip: (i32, i32), cols: usize, rows: usize) {
    inverse_any(c, log2, dst, shift, clip, cols, rows)
}

#[inline(always)]
fn inverse_any(c: &mut [i32], log2: u32, dst: bool, shift: u32, (lo, hi): (i32, i32), cols: usize, rows: usize) {
    let n = 1usize << log2;
    let round = 1i32 << (shift - 1);
    if cols == 1 && rows == 1 && !dst {
        // Only the DC: every residual is the same.
        let g = ((64 * c[0] + 64) >> 7).clamp(lo, hi);
        let r = (64 * g + round) >> shift;
        c[..n * n].fill(r);
        return;
    }
    let half = n / 2;
    let step = 32 / n;
    let mut g = [0i32; 32 * 32];
    let clip = |v: i32| ((v + 64) >> 7).clamp(lo, hi);
    // Both passes add a coefficient times a row at a time, so that they run
    // in vectors; the matrix being symmetric by halves, the even and odd
    // rows make both ends at once.
    if dst {
        for y in 0..4 {
            let mut acc = [0i32; 4];
            for k in 0..rows {
                for (a, &v) in acc[..cols].iter_mut().zip(&c[k * 4..k * 4 + cols]) {
                    *a += DST[k][y] * v;
                }
            }
            for (o, &a) in g[y * 4..y * 4 + cols].iter_mut().zip(&acc) {
                *o = clip(a);
            }
        }
        for y in 0..4 {
            let mut acc = [0i32; 4];
            for k in 0..cols {
                let v = g[y * 4 + k];
                for (a, &b) in acc.iter_mut().zip(&DST[k]) {
                    *a += v * b;
                }
            }
            for (o, &a) in c[y * 4..y * 4 + 4].iter_mut().zip(&acc) {
                *o = (a + round) >> shift;
            }
        }
        return;
    }
    // Columns: the rows of residuals from the rows of coefficients.
    for y in 0..half {
        let (mut e, mut o) = ([0i32; 32], [0i32; 32]);
        for k in 0..rows {
            let b = DCT[k * step][y] as i32;
            let acc = if k % 2 == 0 { &mut e } else { &mut o };
            for (a, &v) in acc[..cols].iter_mut().zip(&c[k * n..k * n + cols]) {
                *a += b * v;
            }
        }
        for x in 0..cols {
            g[y * n + x] = clip(e[x] + o[x]);
            g[(n - 1 - y) * n + x] = clip(e[x] - o[x]);
        }
    }
    // Rows.
    for y in 0..n {
        let (mut e, mut o) = ([0i32; 16], [0i32; 16]);
        for k in 0..cols {
            let v = g[y * n + k];
            if v == 0 {
                continue;
            }
            let acc = if k % 2 == 0 { &mut e } else { &mut o };
            for (a, &b) in acc[..half].iter_mut().zip(&DCT[k * step][..half]) {
                *a += v * b as i32;
            }
        }
        let out = &mut c[y * n..y * n + n];
        for x in 0..half {
            out[x] = (e[x] + o[x] + round) >> shift;
            out[n - 1 - x] = (e[x] - o[x] + round) >> shift;
        }
    }
}

/// [`inverse`] in 64-bit arithmetic, for the wider coefficients of
/// extended precision processing.
pub(super) fn inverse_wide(c: &mut [i32], log2: u32, dst: bool, shift: u32, (lo, hi): (i32, i32)) {
    let n = 1usize << log2;
    let step = 32 / n;
    let m = |k: usize, i: usize| if dst { DST[k][i] as i64 } else { DCT[k * step][i] as i64 };
    let mut g = vec![0i64; n * n];
    for x in 0..n {
        for y in 0..n {
            let sum: i64 = (0..n).map(|k| m(k, y) * c[k * n + x] as i64).sum();
            g[y * n + x] = ((sum + 64) >> 7).clamp(lo as i64, hi as i64);
        }
    }
    let round = 1i64 << (shift - 1);
    for y in 0..n {
        for x in 0..n {
            let sum: i64 = (0..n).map(|k| m(k, x) * g[y * n + k]).sum();
            c[y * n + x] = ((sum + round) >> shift) as i32;
        }
    }
}

/// Transform skip: coefficients scaled up by tsShift and back down to residuals.
pub(super) fn skip(c: &mut [i32], log2: u32, shift: u32) {
    let n = 1usize << log2;
    let round = 1i64 << (shift - 1);
    for v in &mut c[..n * n] {
        *v = ((((*v as i64) << (5 + log2)) + round) >> shift) as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dc_coefficient_gives_a_flat_block() {
        for log2 in 2..=5 {
            let n = 1 << log2;
            let mut full = vec![0i32; n * n];
            full[0] = 256;
            let mut fast = full.clone();
            // The general path with the whole block counted.
            inverse(&mut full, log2, false, 12, (-32768, 32767), n, n);
            inverse(&mut fast, log2, false, 12, (-32768, 32767), 1, 1);
            assert_eq!(full, fast, "{n}");
            assert!(full.iter().all(|&v| v == full[0]));
        }
    }

    #[test]
    fn matches_the_matrix_product() {
        let mut seed = 7u32;
        for log2 in 2..=5u32 {
            let n = 1usize << log2;
            for _ in 0..20 {
                let mut c = vec![0i32; n * n];
                for v in &mut c {
                    seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    *v = ((seed >> 16) % 512) as i32 - 256;
                }
                let mut fast = c.clone();
                let mut wide = c.clone();
                inverse(&mut fast, log2, false, 12, (-32768, 32767), n, n);
                inverse_wide(&mut wide, log2, false, 12, (-32768, 32767));
                assert_eq!(fast, wide);
                // Rows of the standard's matrix, columns first.
                let step = 32 / n;
                let mut g = vec![0i32; n * n];
                for x in 0..n {
                    for y in 0..n {
                        let sum: i32 = (0..n).map(|k| DCT[k * step][y] as i32 * c[k * n + x]).sum();
                        g[y * n + x] = ((sum + 64) >> 7).clamp(-32768, 32767);
                    }
                }
                for y in 0..n {
                    for x in 0..n {
                        let sum: i32 = (0..n).map(|k| DCT[k * step][x] as i32 * g[y * n + k]).sum();
                        assert_eq!(fast[y * n + x], (sum + 2048) >> 12, "{n}");
                    }
                }
            }
        }
    }
}
