//! The CABAC arithmetic decoding engine (9.3.4.3) and context
//! initialisation (9.3.2.2).
//!
//! `value` holds ivlOffset with `bits` more stream bits below it, so
//! renormalising only moves `bits` and the stream is read 32 bits at a time.

use super::tables::{CONTEXTS, INIT, RANGE_LPS, STAT_COEFF, TRANS_LPS};

/// pStateIdx * 2 + valMps of each context.
pub(crate) type Contexts = [u8; CONTEXTS];

/// Contexts for `init_type` 0 to 2 and SliceQpY.
pub(crate) fn contexts(init_type: usize, slice_qp: i32) -> Contexts {
    let mut ctx = [0u8; CONTEXTS];
    let qp = slice_qp.clamp(0, 51);
    for (c, &value) in ctx.iter_mut().zip(&INIT[init_type.min(2)]) {
        let (slope, offset) = ((value >> 4) as i32, (value & 15) as i32);
        let (m, n) = (slope * 5 - 45, (offset << 3) - 16);
        let pre = (((m * qp) >> 4) + n).clamp(1, 126);
        *c = if pre <= 63 { ((63 - pre) << 1) as u8 } else { (((pre - 64) << 1) | 1) as u8 };
    }
    ctx[STAT_COEFF..].fill(0);
    ctx
}

const fn trans_mps() -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = if i < 62 { i as u8 + 1 } else { i as u8 };
        i += 1;
    }
    t
}
const TRANS_MPS: [u8; 64] = trans_mps();

pub(super) struct Cabac<'a> {
    data: &'a [u8],
    /// Next byte to load.
    pos: usize,
    value: u64,
    bits: u32,
    range: u32,
    pub ctx: Contexts,
}

impl<'a> Cabac<'a> {
    /// An engine reading `data` from byte `pos` with contexts `ctx`.
    pub fn new(data: &'a [u8], pos: usize, ctx: Contexts) -> Self {
        let mut this = Self { data, pos, value: 0, bits: 0, range: 510, ctx };
        this.start(pos);
        this
    }

    /// Starts the arithmetic decoder at byte `pos`, contexts kept.
    pub fn start(&mut self, pos: usize) {
        self.pos = pos;
        self.value = 0;
        for _ in 0..8 {
            self.value = (self.value << 8) | self.byte() as u64;
        }
        self.bits = 64 - 9;
        self.range = 510;
    }

    #[inline(always)]
    fn byte(&mut self) -> u8 {
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    #[inline(always)]
    fn refill(&mut self) {
        if self.bits < 16 {
            let word = match self.data.get(self.pos..self.pos + 4) {
                Some(w) => u32::from_be_bytes(w.try_into().unwrap()),
                None => {
                    let mut w = 0u32;
                    for i in 0..4 {
                        w |= (self.data.get(self.pos + i).copied().unwrap_or(0) as u32) << (24 - 8 * i);
                    }
                    w
                }
            };
            self.pos += 4;
            self.value = (self.value << 32) | word as u64;
            self.bits += 32;
        }
    }

    /// DecodeDecision for context `i`.
    #[inline(always)]
    pub fn decision(&mut self, i: usize) -> u32 {
        let s = self.ctx[i];
        let state = (s >> 1) as usize;
        let mps = (s & 1) as u32;
        let lps = RANGE_LPS[state][((self.range >> 6) & 3) as usize] as u32;
        let range = self.range - lps;
        let scaled = (range as u64) << self.bits;
        if self.value < scaled {
            self.ctx[i] = (TRANS_MPS[state] << 1) | mps as u8;
            if range >= 256 {
                self.range = range;
                return mps;
            }
            self.range = range << 1;
            self.bits -= 1;
            self.refill();
            mps
        } else {
            self.value -= scaled;
            let next = TRANS_LPS[state];
            let flip = (state == 0) as u8;
            self.ctx[i] = (next << 1) | (mps as u8 ^ flip);
            let shift = lps.leading_zeros() - 23;
            self.range = lps << shift;
            self.bits -= shift;
            self.refill();
            mps ^ 1
        }
    }

    /// DecodeBypass.
    #[inline(always)]
    pub fn bypass(&mut self) -> u32 {
        self.bits -= 1;
        let scaled = (self.range as u64) << self.bits;
        let bin = if self.value >= scaled {
            self.value -= scaled;
            1
        } else {
            0
        };
        self.refill();
        bin
    }

    /// `n` bypass bins, first most significant.
    #[inline(always)]
    pub fn bypass_bits(&mut self, n: u32) -> u32 {
        let mut v = 0;
        for _ in 0..n {
            v = (v << 1) | self.bypass();
        }
        v
    }

    /// The alignment before bypass bins with cabac_bypass_alignment_enabled_flag.
    #[inline(always)]
    pub fn align(&mut self) {
        self.range = 256;
    }

    /// DecodeTerminate.
    pub fn terminate(&mut self) -> u32 {
        self.range -= 2;
        let scaled = (self.range as u64) << self.bits;
        if self.value >= scaled {
            return 1;
        }
        if self.range < 256 {
            self.range <<= 1;
            self.bits -= 1;
            self.refill();
        }
        0
    }

    /// The byte after the bits read so far, rounded up: where PCM samples
    /// and the next substream start after a terminating bin of 1.
    pub fn aligned_position(&self) -> usize {
        let consumed = self.pos * 8 - self.bits as usize;
        consumed.div_ceil(8)
    }

    /// Whether the decoder has read past the end of its data.
    pub fn overrun(&self) -> bool {
        self.pos * 8 - self.bits as usize > self.data.len() * 8 + 64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An encoder after 9.3.5, to check the decoder against.
    struct Encoder {
        low: u32,
        range: u32,
        outstanding: u32,
        first: bool,
        out: Vec<u8>,
        bit: u32,
        ctx: Contexts,
    }

    impl Encoder {
        fn put(&mut self, b: u32) {
            if self.first {
                self.first = false;
            } else {
                self.write(b);
            }
            while self.outstanding > 0 {
                self.write(1 - b);
                self.outstanding -= 1;
            }
        }
        fn write(&mut self, b: u32) {
            if self.bit.is_multiple_of(8) {
                self.out.push(0);
            }
            if b == 1 {
                *self.out.last_mut().unwrap() |= 0x80 >> (self.bit % 8);
            }
            self.bit += 1;
        }
        fn renorm(&mut self) {
            while self.range < 256 {
                if self.low < 256 {
                    self.put(0);
                } else if self.low >= 512 {
                    self.low -= 512;
                    self.put(1);
                } else {
                    self.low -= 256;
                    self.outstanding += 1;
                }
                self.range <<= 1;
                self.low <<= 1;
            }
        }
        fn decision(&mut self, i: usize, bin: u32) {
            let s = self.ctx[i];
            let (state, mps) = ((s >> 1) as usize, (s & 1) as u32);
            let lps = RANGE_LPS[state][((self.range >> 6) & 3) as usize] as u32;
            self.range -= lps;
            if bin != mps {
                self.low += self.range;
                self.range = lps;
                let flip = (state == 0) as u8;
                self.ctx[i] = (TRANS_LPS[state] << 1) | (mps as u8 ^ flip);
            } else {
                self.ctx[i] = (TRANS_MPS[state] << 1) | mps as u8;
            }
            self.renorm();
        }
        fn bypass(&mut self, bin: u32) {
            self.low <<= 1;
            if bin == 1 {
                self.low += self.range;
            }
            if self.low >= 1024 {
                self.put(1);
                self.low -= 1024;
            } else if self.low < 512 {
                self.put(0);
            } else {
                self.low -= 512;
                self.outstanding += 1;
            }
        }
        fn finish(&mut self) {
            self.range -= 2;
            self.low += self.range;
            self.range = 2;
            self.renorm();
            self.put((self.low >> 9) & 1);
            let v = ((self.low >> 7) & 3) | 1;
            self.write(v >> 1);
            self.write(v & 1);
        }
    }

    #[test]
    fn decodes_what_the_encoder_wrote() {
        let mut seed = 12345u32;
        let mut rand = move || {
            seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
            seed >> 16
        };
        let ops: Vec<(u32, usize, u32)> = (0..20000)
            .map(|_| {
                let kind = rand() % 4;
                let ctx = (rand() % 8) as usize;
                let bin = if ctx < 4 { (rand() % 10 == 0) as u32 } else { rand() & 1 };
                (kind, ctx, bin)
            })
            .collect();
        let init = contexts(1, 30);
        let mut e = Encoder { low: 0, range: 510, outstanding: 0, first: true, out: Vec::new(), bit: 0, ctx: init };
        for &(kind, ctx, bin) in &ops {
            if kind == 0 { e.bypass(bin) } else { e.decision(ctx, bin) }
        }
        e.finish();
        // The terminating bin ends on a byte the next substream follows.
        let end = e.out.len();
        e.out.extend_from_slice(&[0xa5, 0x5a]);
        let mut d = Cabac::new(&e.out, 0, init);
        for (n, &(kind, ctx, bin)) in ops.iter().enumerate() {
            let got = if kind == 0 { d.bypass() } else { d.decision(ctx) };
            assert_eq!(got, bin, "bin {n}");
        }
        assert_eq!(d.terminate(), 1);
        assert_eq!(d.aligned_position(), end);
    }
}
