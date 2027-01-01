//! Apple Lossless (ALAC) decoding: per channel element an adaptive Golomb
//! coded residual, a sign-adapting linear predictor run over it, and for a
//! pair the inverse of the encoder's channel mix. The adaptive Golomb
//! decoding and the predictor follow Apple's ALAC source (Apache-2.0).

/// The magic cookie: `ALACSpecificConfig`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AlacConfig {
    pub frame_length: u32,
    pub bit_depth: u8,
    pb: u8,
    mb: u8,
    kb: u8,
    pub channels: u8,
    pub sample_rate: u32,
}

impl AlacConfig {
    /// The 24-byte cookie, alone or inside an `alac` box (after 4 bytes of
    /// version and flags, or after a whole box header).
    pub fn cookie(data: &[u8]) -> Option<&[u8]> {
        let at = match data.len() {
            24 => 0,
            28 => 4,
            _ => data.windows(4).position(|w| w == b"alac").map_or(0, |i| i + 8),
        };
        data.get(at..at + 24)
    }

    pub fn parse(data: &[u8]) -> Option<Self> {
        let c = Self::cookie(data)?;
        let be32 = |i: usize| u32::from_be_bytes([c[i], c[i + 1], c[i + 2], c[i + 3]]);
        let config = Self {
            frame_length: be32(0),
            bit_depth: c[5],
            pb: c[6],
            mb: c[7],
            kb: c[8],
            channels: c[9],
            sample_rate: be32(20),
        };
        let valid = matches!(config.bit_depth, 16 | 20 | 24 | 32)
            && (1..=8).contains(&config.channels)
            && (1..=1 << 16).contains(&config.frame_length);
        valid.then_some(config)
    }
}

const SCE: u32 = 0;
const CPE: u32 = 1;
const LFE: u32 = 3;
const DSE: u32 = 4;
const FIL: u32 = 6;
const END: u32 = 7;

/// A broken or unsupported frame.
#[derive(Debug)]
pub(crate) struct Broken;

pub(crate) struct AlacDecoder {
    config: AlacConfig,
}

impl AlacDecoder {
    pub fn new(config: AlacConfig) -> Self {
        Self { config }
    }

    /// One packet to interleaved samples in -1..1, channels in speaker
    /// mask order.
    pub fn decode(&mut self, data: &[u8]) -> Result<Vec<f32>, Broken> {
        let channels = self.config.channels as usize;
        let mut planes: Vec<Vec<i32>> = Vec::with_capacity(channels);
        let mut bits = Bits { data, at: 0 };
        let mut samples = None;
        loop {
            let tag = bits.read(3);
            match tag {
                SCE | LFE | CPE => {
                    bits.read(4);
                    let pair = tag == CPE;
                    let decoded = self.element(&mut bits, pair)?;
                    let count = decoded[0].len();
                    if *samples.get_or_insert(count) != count {
                        return Err(Broken);
                    }
                    planes.extend(decoded);
                }
                DSE => {
                    bits.read(4);
                    let aligned = bits.read(1) == 1;
                    let mut count = bits.read(8) as usize;
                    if count == 255 {
                        count += bits.read(8) as usize;
                    }
                    if aligned {
                        bits.align();
                    }
                    bits.at += count * 8;
                }
                FIL => {
                    let mut count = bits.read(4) as usize;
                    if count == 15 {
                        count = count + bits.read(8) as usize - 1;
                    }
                    bits.at += count * 8;
                }
                END => break,
                _ => return Err(Broken),
            }
            if planes.len() >= channels || bits.at > data.len() * 8 {
                break;
            }
        }
        if planes.len() < channels {
            return Err(Broken);
        }
        let count = samples.unwrap_or(0);
        let scale = 1.0 / (1u64 << (self.config.bit_depth - 1)) as f32;
        let order = speaker_order(channels);
        let mut out = vec![0f32; count * channels];
        for (i, frame) in out.chunks_exact_mut(channels).enumerate() {
            for (slot, &from) in frame.iter_mut().zip(order) {
                *slot = planes[from][i] as f32 * scale;
            }
        }
        Ok(out)
    }

    /// One single or paired channel element, its tag read.
    fn element(&self, bits: &mut Bits, pair: bool) -> Result<Vec<Vec<i32>>, Broken> {
        let c = &self.config;
        let channels = 1 + pair as usize;
        if bits.read(12) != 0 {
            return Err(Broken);
        }
        let partial = bits.read(1) == 1;
        let shifted = bits.read(2);
        let escaped = bits.read(1) == 1;
        // Uncompressed samples come whole.
        let shifted = if escaped { 0 } else { shifted };
        let count = if partial { bits.read(32) as usize } else { c.frame_length as usize };
        if count == 0 || count > c.frame_length as usize || shifted >= 3 {
            return Err(Broken);
        }
        let depth = c.bit_depth as u32;
        let mut planes = vec![vec![0i32; count]; channels];
        let (mut mix_bits, mut mix_res) = (0u32, 0i32);
        let mut low = Vec::new();
        if !escaped {
            let bits_per = depth - shifted * 8 + pair as u32;
            mix_bits = bits.read(8);
            mix_res = bits.read(8) as i8 as i32;
            let mut heads = Vec::with_capacity(channels);
            for _ in 0..channels {
                let mode = bits.read(4);
                let shift = bits.read(4);
                let factor = bits.read(3);
                let active = bits.read(5) as usize;
                let coefs: Vec<i16> = (0..active).map(|_| bits.read(16) as i16).collect();
                heads.push((mode, shift, factor, coefs));
            }
            let low_bits = bits.at;
            bits.at += (shifted * 8) as usize * channels * count;
            for (plane, (mode, shift, factor, mut coefs)) in planes.iter_mut().zip(heads) {
                let mut residual = vec![0i32; count];
                let params = Params {
                    mb: c.mb as u32,
                    pb: c.pb as u32 * factor / 4,
                    kb: c.kb as u32,
                    wb: (1u32 << c.kb.min(31)) - 1,
                };
                adaptive_golomb(bits, &params, &mut residual, bits_per)?;
                if mode != 0 {
                    let first = residual.clone();
                    predict(&first, &mut residual, &mut [], 31, bits_per, 0);
                }
                let active = coefs.len();
                predict(&residual, plane, &mut coefs, active, bits_per, shift);
            }
            if shifted > 0 {
                let mut low_reader = Bits { data: bits.data, at: low_bits };
                low = (0..count * channels).map(|_| low_reader.read(shifted * 8) as i32).collect();
            }
        } else {
            for i in 0..count {
                for plane in &mut planes {
                    plane[i] = signed(bits.read(depth), depth);
                }
            }
        }
        if bits.at > bits.data.len() * 8 {
            return Err(Broken);
        }
        if pair && mix_res != 0 {
            let (u, v) = planes.split_at_mut(1);
            for (a, b) in u[0].iter_mut().zip(&mut v[0]) {
                let l = a.wrapping_add(*b).wrapping_sub(mix_res.wrapping_mul(*b) >> mix_bits);
                let r = l.wrapping_sub(*b);
                (*a, *b) = (l, r);
            }
        }
        if shifted > 0 {
            for (ch, plane) in planes.iter_mut().enumerate() {
                for (i, v) in plane.iter_mut().enumerate() {
                    *v = (*v << (shifted * 8)) | low[i * channels + ch];
                }
            }
        }
        Ok(planes)
    }
}

/// Where each output channel comes from, in ALAC's element order: mono,
/// stereo, then centre first (C L R, then surrounds, then LFE last).
fn speaker_order(channels: usize) -> &'static [usize] {
    match channels {
        1 => &[0],
        2 => &[0, 1],
        // C L R -> L R C.
        3 => &[1, 2, 0],
        // C L R Cs -> L R C Cs.
        4 => &[1, 2, 0, 3],
        // C L R Ls Rs -> L R C Ls Rs.
        5 => &[1, 2, 0, 3, 4],
        // C L R Ls Rs LFE -> L R C LFE Ls Rs.
        6 => &[1, 2, 0, 5, 3, 4],
        // C L R Ls Rs Cs LFE -> L R C LFE Cs Ls Rs.
        7 => &[1, 2, 0, 6, 5, 3, 4],
        // C Lc Rc L R Ls Rs LFE -> L R C LFE Ls Rs Lc Rc.
        _ => &[3, 4, 0, 7, 5, 6, 1, 2],
    }
}

fn signed(v: u32, bits: u32) -> i32 {
    let shift = 32 - bits;
    ((v << shift) as i32) >> shift
}

/// Reads bits, high first; past the end it reads zeros.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    /// The 32 bits from here.
    fn peek32(&self) -> u32 {
        let byte = self.at / 8;
        let mut window = [0u8; 8];
        for (i, w) in window.iter_mut().enumerate() {
            *w = self.data.get(byte + i).copied().unwrap_or(0);
        }
        (u64::from_be_bytes(window) << (self.at % 8) >> 32) as u32
    }

    fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek32() >> (32 - n);
        self.at += n as usize;
        v
    }

    fn align(&mut self) {
        self.at = self.at.next_multiple_of(8);
    }
}

const QB_SHIFT: u32 = 9;
const QB: u32 = 1 << QB_SHIFT;
const MMUL_SHIFT: u32 = 2;
const MDEN_SHIFT: u32 = QB_SHIFT - MMUL_SHIFT - 1;
const MOFF: u32 = 1 << (MDEN_SHIFT - 2);
const BIT_OFF: u32 = 24;
const MAX_PREFIX: u32 = 9;
const MEAN_CLAMP: u32 = 0xffff;

struct Params {
    mb: u32,
    pb: u32,
    kb: u32,
    wb: u32,
}

/// `floor(log2(x + 3))`.
fn lg3a(x: u32) -> u32 {
    31 - (x + 3).leading_zeros()
}

/// A value: a unary prefix, then `k` bits, or past the longest prefix the
/// value itself in `escape` bits.
fn value(bits: &mut Bits, m: u32, k: u32, escape: u32) -> u32 {
    let window = bits.peek32();
    let prefix = (!window).leading_zeros();
    if prefix >= MAX_PREFIX {
        // A pair at 32 bits has 33; the low 32 count.
        bits.at += MAX_PREFIX as usize + escape.saturating_sub(32) as usize;
        return bits.read(escape.min(32));
    }
    bits.at += prefix as usize + 1;
    if k == 1 {
        return prefix;
    }
    let v = bits.peek32() >> (32 - k);
    let mut result = prefix * m;
    if v >= 2 {
        result += v - 1;
        bits.at += k as usize;
    } else {
        bits.at += k as usize - 1;
    }
    result
}

/// A run of zeros: as [`value`] with 16-bit escapes.
fn run(bits: &mut Bits, m: u32, k: u32) -> u32 {
    let window = bits.peek32();
    let prefix = (!window).leading_zeros();
    if prefix >= MAX_PREFIX {
        bits.at += MAX_PREFIX as usize;
        return bits.read(16);
    }
    bits.at += prefix as usize + 1;
    let v = if k == 0 { 0 } else { bits.peek32() >> (32 - k) };
    bits.at += k as usize;
    let mut result = prefix * m + v;
    if v < 2 {
        result = prefix * m;
        bits.at -= 1;
    } else {
        result -= 1;
    }
    result
}

/// The residual of one channel, `bits_per` bits a value at most.
fn adaptive_golomb(bits: &mut Bits, p: &Params, out: &mut [i32], bits_per: u32) -> Result<(), Broken> {
    let end = bits.data.len() * 8;
    let mut mb = p.mb;
    let mut zero_mode = 0u32;
    let mut c = 0;
    while c < out.len() {
        if bits.at >= end {
            return Err(Broken);
        }
        let k = lg3a(mb >> QB_SHIFT).min(p.kb);
        let m = (1u32 << k) - 1;
        let n = value(bits, m, k, bits_per);
        let coded = n.wrapping_add(zero_mode);
        let magnitude = (coded.wrapping_add(1) >> 1) as i32;
        out[c] = if coded & 1 == 1 { -magnitude } else { magnitude };
        c += 1;
        mb = p.pb.wrapping_mul(coded).wrapping_add(mb).wrapping_sub(p.pb.wrapping_mul(mb) >> QB_SHIFT);
        if n > MEAN_CLAMP {
            mb = MEAN_CLAMP;
        }
        zero_mode = 0;
        if (mb << MMUL_SHIFT) < QB && c < out.len() {
            zero_mode = 1;
            let k = (mb.leading_zeros() + ((mb + MOFF) >> MDEN_SHIFT)).saturating_sub(BIT_OFF);
            let m = ((1u32 << k) - 1) & p.wb;
            let zeros = run(bits, m, k) as usize;
            if c + zeros > out.len() {
                return Err(Broken);
            }
            out[c..c + zeros].fill(0);
            c += zeros;
            if zeros >= 65535 {
                zero_mode = 0;
            }
            mb = 0;
        }
    }
    Ok(())
}

/// Runs the adaptive predictor of `active` taps over the residual `input`
/// into `out`, adapting `coefs` by the sign of each error. 31 taps means a
/// plain running sum.
fn predict(input: &[i32], out: &mut [i32], coefs: &mut [i16], active: usize, bits_per: u32, shift: u32) {
    let n = input.len();
    if n == 0 {
        return;
    }
    let chan_shift = 32u32.saturating_sub(bits_per);
    let wrap = |v: i32| v.wrapping_shl(chan_shift).wrapping_shr(chan_shift);
    out[0] = input[0];
    if active == 0 {
        out[1..].copy_from_slice(&input[1..]);
        return;
    }
    if active == 31 {
        for j in 1..n {
            out[j] = wrap(input[j].wrapping_add(out[j - 1]));
        }
        return;
    }
    let half = if shift == 0 { 0 } else { 1i32 << (shift - 1) };
    for j in 1..=active.min(n - 1) {
        out[j] = wrap(input[j].wrapping_add(out[j - 1]));
    }
    let lim = active + 1;
    for j in lim..n {
        let top = out[j - lim];
        let mut sum = 0i32;
        for k in 0..active {
            sum = sum.wrapping_add((coefs[k] as i32).wrapping_mul(out[j - 1 - k].wrapping_sub(top)));
        }
        let mut del = input[j];
        let mut del0 = del;
        let sign = del.signum();
        del = del.wrapping_add(top).wrapping_add(sum.wrapping_add(half) >> shift);
        out[j] = wrap(del);
        if sign > 0 {
            for k in (0..active).rev() {
                let dd = top.wrapping_sub(out[j - 1 - k]);
                let sgn = dd.signum();
                coefs[k] = coefs[k].wrapping_sub(sgn as i16);
                del0 = del0.wrapping_sub((active - k) as i32 * (sgn.wrapping_mul(dd) >> shift));
                if del0 <= 0 {
                    break;
                }
            }
        } else if sign < 0 {
            for k in (0..active).rev() {
                let dd = top.wrapping_sub(out[j - 1 - k]);
                let sgn = dd.signum();
                coefs[k] = coefs[k].wrapping_add(sgn as i16);
                del0 = del0.wrapping_sub((active - k) as i32 * ((-sgn).wrapping_mul(dd) >> shift));
                if del0 >= 0 {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COOKIE: [u8; 24] = [
        0x00, 0x00, 0x10, 0x00, 0x00, 0x10, 0x28, 0x0a, 0x0e, 0x02, 0x00, 0x00,
        0x00, 0x00, 0x40, 0x04, 0x00, 0x15, 0x88, 0x80, 0x00, 0x00, 0xac, 0x44,
    ];

    /// 200 stereo samples of [`expected`], encoded by another encoder.
    const PACKET: [u8; 389] = [
        0x20, 0x00, 0x10, 0x00, 0x00, 0x01, 0x90, 0x3e, 0x02, 0x11, 0x08, 0x01, 0xd9, 0xff, 0xfe, 0x00,
        0x07, 0xff, 0xe6, 0x11, 0x08, 0x01, 0xda, 0x00, 0x01, 0xff, 0xf9, 0xff, 0xef, 0xff, 0x01, 0xf4,
        0xab, 0x5a, 0xad, 0x6b, 0xb7, 0x63, 0x5a, 0xb1, 0xa9, 0x42, 0x94, 0xe0, 0xe4, 0x4a, 0x95, 0x2a,
        0x24, 0x43, 0x21, 0x42, 0x8d, 0x11, 0xb6, 0x50, 0x65, 0xb7, 0x5f, 0x45, 0x17, 0x13, 0x4d, 0x9a,
        0x96, 0x7c, 0xc9, 0x7c, 0x53, 0x00, 0xf7, 0x14, 0xef, 0x79, 0x3f, 0xe0, 0x7d, 0x76, 0x1e, 0x51,
        0xf6, 0x4f, 0xdf, 0xc2, 0x60, 0x20, 0x05, 0x80, 0xa0, 0xe1, 0xa1, 0xe0, 0xc0, 0xc5, 0xc0, 0x83,
        0x8b, 0x1e, 0x28, 0x33, 0x20, 0x41, 0x45, 0x8b, 0x20, 0xaa, 0x62, 0x0a, 0x49, 0xa6, 0x15, 0x54,
        0x20, 0xc9, 0x4b, 0x19, 0xce, 0x62, 0x9d, 0x6e, 0x57, 0x49, 0x06, 0x9f, 0xf8, 0x1f, 0x26, 0x99,
        0xdf, 0xbf, 0x01, 0xfc, 0x78, 0x0a, 0x09, 0x05, 0x86, 0x05, 0x1a, 0x02, 0x01, 0x84, 0x84, 0x86,
        0x06, 0x34, 0x08, 0x14, 0x38, 0xb1, 0xc2, 0x9b, 0x04, 0x06, 0x59, 0x26, 0x1d, 0x54, 0x41, 0x47,
        0x24, 0xe2, 0xab, 0x88, 0x1a, 0x4e, 0xc7, 0x73, 0x90, 0xa7, 0x4b, 0x95, 0xd2, 0x2f, 0xf8, 0x1f,
        0x3e, 0xfd, 0xe3, 0x3f, 0x7e, 0xfc, 0x7c, 0x58, 0x03, 0x09, 0x0b, 0x0d, 0x0a, 0x06, 0x32, 0x00,
        0x0a, 0x16, 0x12, 0x28, 0x53, 0x20, 0x41, 0xc4, 0x89, 0x18, 0x29, 0xa0, 0x01, 0x92, 0x39, 0x86,
        0x55, 0x10, 0x51, 0xff, 0xe0, 0x3e, 0x74, 0x27, 0xd0, 0x9f, 0x5a, 0xa6, 0x51, 0x4a, 0x98, 0xd2,
        0x21, 0x44, 0xcb, 0x84, 0xeb, 0x6b, 0xb6, 0xce, 0x2a, 0xe9, 0x9a, 0x6a, 0x28, 0xda, 0x3c, 0x70,
        0xc4, 0x5a, 0x79, 0x8a, 0x23, 0x20, 0xe7, 0xe2, 0x03, 0x21, 0x87, 0x1e, 0xf1, 0x19, 0x8c, 0x1f,
        0xfc, 0x0f, 0x9b, 0x3a, 0xe1, 0x9e, 0x83, 0xf4, 0x60, 0x50, 0x38, 0x29, 0x78, 0x10, 0x20, 0x50,
        0x50, 0x28, 0x2a, 0xd0, 0x42, 0x05, 0x0e, 0x0a, 0x0d, 0x68, 0x41, 0x06, 0x18, 0x18, 0x73, 0x04,
        0x30, 0xc4, 0x03, 0x04, 0xe1, 0x94, 0xe6, 0x0c, 0x7b, 0x4c, 0xc6, 0x38, 0x61, 0xbc, 0xca, 0x77,
        0xfc, 0x0f, 0xb7, 0x56, 0xe6, 0xde, 0xb7, 0xee, 0xe0, 0x40, 0x40, 0x60, 0x90, 0x52, 0xf0, 0x20,
        0x60, 0xa0, 0x80, 0xa1, 0x56, 0x82, 0x14, 0x28, 0x60, 0x50, 0x6b, 0x46, 0x28, 0xc2, 0x83, 0x0e,
        0x50, 0xc6, 0x18, 0x70, 0x60, 0xde, 0x85, 0x31, 0x43, 0x1e, 0xb4, 0x31, 0x8c, 0x18, 0x6f, 0x47,
        0xfc, 0x0f, 0xb3, 0x97, 0xf6, 0xef, 0x37, 0xf4, 0x31, 0x68, 0x20, 0x40, 0x30, 0x40, 0x38, 0x19,
        0x68, 0x30, 0x40, 0xa1, 0x00, 0xc1, 0xab, 0x0c, 0x30, 0x50, 0xa0, 0x60, 0x9c, 0x41, 0x46, 0x10,
        0x18, 0x73, 0x08, 0x30, 0xae,
    ];

    fn expected() -> Vec<f32> {
        (0..200i32)
            .flat_map(|i| {
                let l = (i * 37) % 2000 - 1000;
                [l, l.div_euclid(2) + (i % 7) * 3]
            })
            .map(|v| v as f32 / 32768.0)
            .collect()
    }

    #[test]
    fn decodes_a_short_mixed_pair() {
        let config = AlacConfig::parse(&COOKIE).unwrap();
        assert_eq!((config.frame_length, config.bit_depth, config.channels, config.sample_rate), (4096, 16, 2, 44100));
        let mut decoder = AlacDecoder::new(config);
        assert_eq!(decoder.decode(&PACKET).unwrap(), expected());
        assert!(decoder.decode(&PACKET[..100]).is_err());
    }

    #[test]
    fn reads_uncompressed_samples() {
        let mut boxed = vec![0u8; 4];
        boxed.extend(COOKIE);
        let config = AlacConfig::parse(&boxed).unwrap();
        let samples = [(-32768i32, 32767i32), (1, -1), (-300, 12)];
        // A pair: tag, instance, unused, partial, shift, escape, count.
        let mut fields: Vec<(u32, u32)> = vec![(CPE, 3), (0, 4), (0, 12), (1, 1), (0, 2), (1, 1), (3, 32)];
        for (l, r) in samples {
            fields.extend([(l as u32 & 0xffff, 16), (r as u32 & 0xffff, 16)]);
        }
        fields.push((END, 3));
        let (mut acc, mut n, mut data) = (0u64, 0u32, Vec::new());
        for (v, bits) in fields {
            acc = acc << bits | v as u64;
            n += bits;
            while n >= 8 {
                n -= 8;
                data.push((acc >> n) as u8);
            }
        }
        data.push((acc << (8 - n)) as u8);
        let want: Vec<f32> = samples.iter().flat_map(|&(l, r)| [l, r]).map(|v| v as f32 / 32768.0).collect();
        assert_eq!(AlacDecoder::new(config).decode(&data).unwrap(), want);
    }
}
