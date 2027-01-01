//! The edge-directed interpolation of byte samples, many at once: SSE2 or AVX2 on x86-64,
//! Neon on Arm, one at a time elsewhere. The same selects as [`super::ela`], so the same
//! results.

use super::{BIAS, LANES};

/// Byte lanes and the few operations the interpolation needs. A lane mask is all ones
/// or all zeros.
pub(crate) trait Vector: Copy {
    /// Lanes.
    const N: usize;
    /// # Safety
    /// `p` points at `N` readable bytes.
    unsafe fn load(p: *const u8) -> Self;
    /// # Safety
    /// `p` points at `N` writable bytes.
    unsafe fn store(self, p: *mut u8);
    fn splat(v: u8) -> Self;
    /// Half the sum, rounded up.
    fn avg(self, o: Self) -> Self;
    fn subs(self, o: Self) -> Self;
    fn min(self, o: Self) -> Self;
    fn max(self, o: Self) -> Self;
    fn absd(self, o: Self) -> Self;
    /// The mask of lanes where `self >= o`.
    fn ge(self, o: Self) -> Self;
    /// `x` where `self` is set, else `y`.
    fn select(self, x: Self, y: Self) -> Self;
}

/// One lane: the fallback.
impl Vector for u8 {
    const N: usize = 1;
    #[inline(always)]
    unsafe fn load(p: *const u8) -> Self {
        unsafe { *p }
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut u8) {
        unsafe { *p = self }
    }
    #[inline(always)]
    fn splat(v: u8) -> Self {
        v
    }
    #[inline(always)]
    fn avg(self, o: Self) -> Self {
        ((u16::from(self) + u16::from(o) + 1) >> 1) as u8
    }
    #[inline(always)]
    fn subs(self, o: Self) -> Self {
        self.saturating_sub(o)
    }
    #[inline(always)]
    fn min(self, o: Self) -> Self {
        Ord::min(self, o)
    }
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        Ord::max(self, o)
    }
    #[inline(always)]
    fn absd(self, o: Self) -> Self {
        self.abs_diff(o)
    }
    #[inline(always)]
    fn ge(self, o: Self) -> Self {
        if self >= o { 0xff } else { 0 }
    }
    #[inline(always)]
    fn select(self, x: Self, y: Self) -> Self {
        if self != 0 { x } else { y }
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) use x86::{Avx2, Sse2};

// The intrinsics are called from functions without the target features, so
// each is inlined into the function that has them.
// SAFETY (each block): SSE2 and Neon every CPU of the target has, AVX2 is used
// only where the CPU has it; the pointers are the callers'.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Vector;
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub(in super::super) struct Sse2(__m128i);

    impl Vector for Sse2 {
        const N: usize = 16;
        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            Self(unsafe { _mm_loadu_si128(p.cast()) })
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut u8) {
            unsafe { _mm_storeu_si128(p.cast(), self.0) }
        }
        #[inline(always)]
        fn splat(v: u8) -> Self {
            Self(unsafe { _mm_set1_epi8(v as i8) })
        }
        #[inline(always)]
        fn avg(self, o: Self) -> Self {
            Self(unsafe { _mm_avg_epu8(self.0, o.0) })
        }
        #[inline(always)]
        fn subs(self, o: Self) -> Self {
            Self(unsafe { _mm_subs_epu8(self.0, o.0) })
        }
        #[inline(always)]
        fn min(self, o: Self) -> Self {
            Self(unsafe { _mm_min_epu8(self.0, o.0) })
        }
        #[inline(always)]
        fn max(self, o: Self) -> Self {
            Self(unsafe { _mm_max_epu8(self.0, o.0) })
        }
        #[inline(always)]
        fn absd(self, o: Self) -> Self {
            Self(unsafe { _mm_or_si128(_mm_subs_epu8(self.0, o.0), _mm_subs_epu8(o.0, self.0)) })
        }
        #[inline(always)]
        fn ge(self, o: Self) -> Self {
            Self(unsafe { _mm_cmpeq_epi8(_mm_max_epu8(self.0, o.0), self.0) })
        }
        #[inline(always)]
        fn select(self, x: Self, y: Self) -> Self {
            Self(unsafe { _mm_or_si128(_mm_and_si128(self.0, x.0), _mm_andnot_si128(self.0, y.0)) })
        }
    }

    /// Only for functions with AVX2 enabled.
    #[derive(Clone, Copy)]
    pub(in super::super) struct Avx2(__m256i);

    impl Vector for Avx2 {
        const N: usize = 32;
        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            Self(unsafe { _mm256_loadu_si256(p.cast()) })
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut u8) {
            unsafe { _mm256_storeu_si256(p.cast(), self.0) }
        }
        #[inline(always)]
        fn splat(v: u8) -> Self {
            Self(unsafe { _mm256_set1_epi8(v as i8) })
        }
        #[inline(always)]
        fn avg(self, o: Self) -> Self {
            Self(unsafe { _mm256_avg_epu8(self.0, o.0) })
        }
        #[inline(always)]
        fn subs(self, o: Self) -> Self {
            Self(unsafe { _mm256_subs_epu8(self.0, o.0) })
        }
        #[inline(always)]
        fn min(self, o: Self) -> Self {
            Self(unsafe { _mm256_min_epu8(self.0, o.0) })
        }
        #[inline(always)]
        fn max(self, o: Self) -> Self {
            Self(unsafe { _mm256_max_epu8(self.0, o.0) })
        }
        #[inline(always)]
        fn absd(self, o: Self) -> Self {
            Self(unsafe { _mm256_or_si256(_mm256_subs_epu8(self.0, o.0), _mm256_subs_epu8(o.0, self.0)) })
        }
        #[inline(always)]
        fn ge(self, o: Self) -> Self {
            Self(unsafe { _mm256_cmpeq_epi8(_mm256_max_epu8(self.0, o.0), self.0) })
        }
        #[inline(always)]
        fn select(self, x: Self, y: Self) -> Self {
            Self(unsafe { _mm256_blendv_epi8(y.0, x.0, self.0) })
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) use arm::Neon;

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::Vector;
    use std::arch::aarch64::*;

    #[derive(Clone, Copy)]
    pub(in super::super) struct Neon(uint8x16_t);

    impl Vector for Neon {
        const N: usize = 16;
        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self {
            Self(unsafe { vld1q_u8(p) })
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut u8) {
            unsafe { vst1q_u8(p, self.0) }
        }
        #[inline(always)]
        fn splat(v: u8) -> Self {
            Self(unsafe { vdupq_n_u8(v) })
        }
        #[inline(always)]
        fn avg(self, o: Self) -> Self {
            Self(unsafe { vrhaddq_u8(self.0, o.0) })
        }
        #[inline(always)]
        fn subs(self, o: Self) -> Self {
            Self(unsafe { vqsubq_u8(self.0, o.0) })
        }
        #[inline(always)]
        fn min(self, o: Self) -> Self {
            Self(unsafe { vminq_u8(self.0, o.0) })
        }
        #[inline(always)]
        fn max(self, o: Self) -> Self {
            Self(unsafe { vmaxq_u8(self.0, o.0) })
        }
        #[inline(always)]
        fn absd(self, o: Self) -> Self {
            Self(unsafe { vabdq_u8(self.0, o.0) })
        }
        #[inline(always)]
        fn ge(self, o: Self) -> Self {
            Self(unsafe { vcgeq_u8(self.0, o.0) })
        }
        #[inline(always)]
        fn select(self, x: Self, y: Self) -> Self {
            Self(unsafe { vbslq_u8(self.0, x.0, y.0) })
        }
    }
}

/// [`LANES`] interpolated samples into `out`, from the lines `a` and `b` starting three
/// samples of the same component left of the first.
#[inline(always)]
pub(super) fn run<V: Vector>(a: &[u8], b: &[u8], step: usize, out: &mut [u8; LANES]) {
    let (a, b) = (&a[..6 * step + LANES], &b[..6 * step + LANES]);
    for j in (0..LANES).step_by(V::N) {
        // SAFETY: k * step + j + N is at most the length of `a` and `b`, j + N of `out`.
        let a: [V; 7] = std::array::from_fn(|k| unsafe { V::load(a.as_ptr().add(k * step + j)) });
        let b: [V; 7] = std::array::from_fn(|k| unsafe { V::load(b.as_ptr().add(k * step + j)) });
        // SAFETY: As above.
        unsafe { ela(&a, &b).store(out.as_mut_ptr().add(j)) };
    }
}

/// [`super::ela`] on vectors.
#[inline(always)]
fn ela<V: Vector>(a: &[V; 7], b: &[V; 7]) -> V {
    let cost = |x: [V; 3], y: [V; 3]| x[0].absd(y[0]).avg(x[2].absd(y[2])).avg(x[1].absd(y[1]));
    let vertical = cost([a[2], a[3], a[4]], [b[2], b[3], b[4]]);
    let right = cost([a[3], a[4], a[5]], [b[1], b[2], b[3]]);
    let left = cost([a[1], a[2], a[3]], [b[3], b[4], b[5]]);
    let right2 = cost([a[4], a[5], a[6]], [b[0], b[1], b[2]]);
    let left2 = cost([a[0], a[1], a[2]], [b[4], b[5], b[6]]);
    // Set where the slant goes left.
    let to_left = right.ge(left);
    let (near, mirror) = (right.min(left), right.max(left));
    let far = to_left.select(left2, right2);
    let near_value = to_left.select(a[2].avg(b[4]), a[4].avg(b[2]));
    let far_value = to_left.select(a[1].avg(b[5]), a[5].avg(b[1]));
    let bias = V::splat(BIAS);
    let slant = near.subs(far).ge(bias).select(far_value, near_value);
    let clear = vertical.subs(near).min(mirror.subs(near)).ge(bias);
    let value = clear.select(slant, a[3].avg(b[3]));
    let low = a[2].min(a[3]).min(a[4]).min(b[2]).min(b[3]).min(b[4]);
    let high = a[2].max(a[3]).max(a[4]).max(b[2]).max(b[3]).max(b[4]);
    value.max(low).min(high)
}
