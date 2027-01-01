//! FLAC encoding (RFC 9639): fixed predictors of order 0 to 4 and LPC up to
//! order 12, Rice-coded residuals in partitions, and the stereo coding that
//! the fixed predictors estimate smallest.

use super::{crc16, frame_header};
use crate::bit_writer::BitWriter;

/// Samples per channel in a frame.
pub(crate) const BLOCK: usize = 4096;
const MAX_LPC: usize = 12;
const MAX_PARTITION_ORDER: u32 = 8;
/// Bits of a quantized LPC coefficient.
const PRECISION: u32 = 15;

/// Encodes interleaved integer samples to FLAC frames of a fixed block size.
pub(crate) struct FlacEncoder {
    rate: u32,
    channels: usize,
    bits: u32,
    block: usize,
    frames: u64,
    samples: u64,
    frame_sizes: (u32, u32),
    md5: Md5,
    /// The analysis window for frames of its length.
    window: Vec<f64>,
}

/// How one channel is coded.
enum Kind {
    Constant,
    Verbatim,
    Fixed(usize),
    Lpc { coefs: Vec<i32>, shift: u32 },
}

/// A channel's coding and what it costs.
struct Plan {
    kind: Kind,
    wasted: u32,
    /// Residual after the warm-up samples, for the predicting kinds.
    residual: Vec<i64>,
    rice: Rice,
    bits: u64,
}

#[derive(Clone, Default)]
struct Rice {
    order: u32,
    params: Vec<u32>,
    wide: bool,
}

impl FlacEncoder {
    /// `bits` per sample: 8, 12, 16, 20 or 24. `block` samples per frame,
    /// 16 to 65535.
    pub fn new(rate: u32, channels: u32, bits: u32, block: usize) -> Result<Self, &'static str> {
        if rate == 0 || rate >= 1 << 20 {
            return Err("FLAC takes rates up to 1048575 Hz");
        }
        if !(1..=8).contains(&channels) {
            return Err("FLAC takes 1 to 8 channels");
        }
        if ![8, 12, 16, 20, 24].contains(&bits) {
            return Err("FLAC encodes 8, 12, 16, 20 or 24-bit samples");
        }
        if !(16..=65535).contains(&block) {
            return Err("FLAC blocks are 16 to 65535 samples");
        }
        Ok(Self {
            rate,
            channels: channels as usize,
            bits,
            block,
            frames: 0,
            samples: 0,
            frame_sizes: (u32::MAX, 0),
            md5: Md5::new(),
            window: Vec::new(),
        })
    }

    pub fn block(&self) -> usize {
        self.block
    }

    /// The STREAMINFO body, with the sizes, length and MD5 of what was
    /// encoded so far; before any frame they read as unknown.
    pub fn streaminfo(&self) -> [u8; 34] {
        let mut out = [0u8; 34];
        out[0..2].copy_from_slice(&(self.block as u16).to_be_bytes());
        out[2..4].copy_from_slice(&(self.block as u16).to_be_bytes());
        let (min, max) = if self.frames == 0 { (0, 0) } else { self.frame_sizes };
        out[4..7].copy_from_slice(&min.min(0xff_ffff).to_be_bytes()[1..]);
        out[7..10].copy_from_slice(&max.min(0xff_ffff).to_be_bytes()[1..]);
        let packed = (self.rate as u64) << 44
            | (self.channels as u64 - 1) << 41
            | (self.bits as u64 - 1) << 36
            | self.samples.min((1 << 36) - 1);
        out[10..18].copy_from_slice(&packed.to_be_bytes());
        if self.samples > 0 {
            out[18..].copy_from_slice(&self.md5.clone().finish());
        }
        out
    }

    /// One frame from interleaved samples: `block` per channel, fewer only
    /// for the last frame.
    pub fn frame(&mut self, samples: &[i32]) -> Vec<u8> {
        let n = (samples.len() / self.channels).min(self.block);
        let samples = &samples[..n * self.channels];
        let bytes = self.bits.div_ceil(8) as usize;
        let mut raw = Vec::with_capacity(samples.len() * bytes);
        for &s in samples {
            raw.extend_from_slice(&s.to_le_bytes()[..bytes]);
        }
        self.md5.update(&raw);

        let mut channels: Vec<Vec<i64>> = vec![Vec::with_capacity(n); self.channels];
        for frame in samples.chunks_exact(self.channels) {
            for (c, &s) in channels.iter_mut().zip(frame) {
                c.push(s as i64);
            }
        }
        if self.window.len() != n {
            self.window = tukey(n);
        }
        let window = &self.window;
        let bits = self.bits;
        let (assignment, plans) = if self.channels == 2 && n > 1 {
            let r = channels.pop().unwrap();
            let l = channels.pop().unwrap();
            let side: Vec<i64> = l.iter().zip(&r).map(|(a, b)| a - b).collect();
            let mid: Vec<i64> = l.iter().zip(&r).map(|(a, b)| (a + b) >> 1).collect();
            // The pairing is picked by the fixed predictors' estimates; only
            // its two channels are planned in full.
            let [el, er, es, em] = [&l, &r, &side, &mid].map(|c| best_fixed(c));
            let costs = [el.1 + er.1, el.1 + es.1, es.1 + er.1, em.1 + es.1];
            let best = (0..4).min_by_key(|&i| costs[i]).unwrap();
            let (assignment, pair) = match best {
                0 => (1, [(l, bits, el.0), (r, bits, er.0)]),
                1 => (8, [(l, bits, el.0), (side, bits + 1, es.0)]),
                2 => (9, [(side, bits + 1, es.0), (r, bits, er.0)]),
                _ => (10, [(mid, bits, em.0), (side, bits + 1, es.0)]),
            };
            (assignment, pair.into_iter().map(|(c, b, fixed)| (plan(&c, b, window, fixed), c, b)).collect::<Vec<_>>())
        } else {
            let assignment = self.channels as u8 - 1;
            let plans = channels.into_iter().map(|c| (plan(&c, bits, window, best_fixed(&c).0), c, bits));
            (assignment, plans.collect())
        };

        let mut w = BitWriter::new();
        for &b in &frame_header(self.frames, n, self.rate, assignment, self.bits) {
            w.put(b as u32, 8);
        }
        for (plan, data, bits) in &plans {
            write_subframe(&mut w, data, plan, *bits);
        }
        let mut out = w.finish();
        let crc = crc16(&out);
        out.extend_from_slice(&crc.to_be_bytes());

        self.frames += 1;
        self.samples += n as u64;
        let size = out.len() as u32;
        self.frame_sizes = (self.frame_sizes.0.min(size), self.frame_sizes.1.max(size));
        out
    }
}

/// The cheapest coding of one channel of `bits`-bit samples, among the
/// fixed predictor of order `fixed_order` and the LPC order the prediction
/// error points to.
fn plan(samples: &[i64], bits: u32, window: &[f64], fixed_order: usize) -> Plan {
    let n = samples.len();
    let verbatim = Plan { kind: Kind::Verbatim, wasted: 0, residual: Vec::new(), rice: Rice::default(), bits: 8 + n as u64 * bits as u64 };
    if n == 0 {
        return verbatim;
    }
    if samples.iter().all(|&s| s == samples[0]) {
        return Plan { kind: Kind::Constant, wasted: 0, residual: Vec::new(), rice: Rice::default(), bits: 8 + bits as u64 };
    }
    // Low bits that are zero in every sample are left out.
    let or = samples.iter().fold(0i64, |a, &s| a | s);
    let wasted = (or.trailing_zeros()).min(bits - 1);
    let shifted: Vec<i64>;
    let (x, bits) = if wasted > 0 {
        shifted = samples.iter().map(|&s| s >> wasted).collect();
        (&shifted[..], bits - wasted)
    } else {
        (samples, bits)
    };
    let header = 8 + if wasted > 0 { wasted as u64 } else { 0 };
    let mut best = Plan { bits: header + n as u64 * bits as u64, wasted, ..verbatim };

    let mut consider = |kind: Kind, order: usize, residual: Vec<i64>, extra: u64| {
        let Some((cost, rice)) = rice(&residual, n, order) else { return };
        let cost = header + order as u64 * bits as u64 + extra + cost;
        if cost < best.bits {
            best = Plan { kind, wasted, residual, rice, bits: cost };
        }
    };

    let order = fixed_order.min(n - 1);
    let residual: Vec<i64> = (order..n).map(|i| fixed(x, i, order)).collect();
    consider(Kind::Fixed(order), order, residual, 0);

    let max_order = MAX_LPC.min(n.saturating_sub(1));
    if max_order > 0 && n >= 32 {
        let (lpcs, errors) = levinson(x, max_order, window);
        // Bits per residual sample follow the log of the error left: half a
        // bit less for each halving of its energy.
        let energy: f64 = window.iter().map(|w| w * w).sum();
        let cost = |order: usize, error: f64| {
            let residual = (n - order) as f64 * 0.5 * (error / energy).max(1.0).log2();
            residual + (order as u32 * (bits + PRECISION)) as f64
        };
        let chosen = (1..=errors.len()).min_by(|&a, &b| cost(a, errors[a - 1]).total_cmp(&cost(b, errors[b - 1])));
        if let Some(order) = chosen
            && let Some((q, shift)) = quantize(&lpcs[order - 1])
        {
            let residual: Vec<i64> = x
                .windows(order + 1)
                .map(|w| {
                    let sum: i64 = w[..order].iter().rev().zip(&q).map(|(&s, &c)| c as i64 * s).sum();
                    w[order] - (sum >> shift)
                })
                .collect();
            let extra = 4 + 5 + order as u64 * PRECISION as u64;
            consider(Kind::Lpc { coefs: q, shift }, order, residual, extra);
        }
    }
    best
}

/// Residual `i` of the fixed predictor of `order`.
fn fixed(x: &[i64], i: usize, order: usize) -> i64 {
    match order {
        0 => x[i],
        1 => x[i] - x[i - 1],
        2 => x[i] - 2 * x[i - 1] + x[i - 2],
        3 => x[i] - 3 * x[i - 1] + 3 * x[i - 2] - x[i - 3],
        _ => x[i] - 4 * x[i - 1] + 6 * x[i - 2] - 4 * x[i - 3] + x[i - 4],
    }
}

/// The fixed predictor order whose residual Rice codes smallest, and its
/// estimated bits. All five orders are measured in one pass.
fn best_fixed(x: &[i64]) -> (usize, u64) {
    let n = x.len();
    if n < 2 {
        return (0, 0);
    }
    let top = 4.min(n - 1);
    let level = partition_order(n, top);
    let size = n >> level;
    let mut sums = vec![[0u64; 5]; 1 << level];
    for (p, part) in sums.iter_mut().enumerate() {
        let span = (p * size).max(top)..(p + 1) * size;
        if top == 4 {
            for w in x[span.start - 4..span.end].windows(5) {
                let &[e, d, c, b, a] = w else { unreachable!() };
                part[0] += zigzag(a);
                part[1] += zigzag(a - b);
                part[2] += zigzag(a - 2 * b + c);
                part[3] += zigzag(a - 3 * b + 3 * c - d);
                part[4] += zigzag(a - 4 * b + 6 * c - 4 * d + e);
            }
        } else {
            for i in span {
                for (order, sum) in part.iter_mut().enumerate().take(top + 1) {
                    *sum += zigzag(fixed(x, i, order));
                }
            }
        }
    }
    let mut counts = vec![size as u64; 1 << level];
    counts[0] -= top as u64;
    (0..=top)
        .map(|order| (order, partitions(sums.iter().map(|s| s[order]).collect(), counts.clone(), level).0))
        .min_by_key(|&(_, cost)| cost)
        .unwrap()
}

/// A Tukey window over `n` samples, a quarter tapered at each end.
fn tukey(n: usize) -> Vec<f64> {
    let taper = n / 4;
    (0..n)
        .map(|i| {
            let edge = i.min(n - 1 - i);
            if edge >= taper || taper == 0 {
                1.0
            } else {
                0.5 - 0.5 * (std::f64::consts::PI * edge as f64 / taper as f64).cos()
            }
        })
        .collect()
}

/// Coefficients of every order up to `max`, and the prediction error left
/// at each, from the autocorrelation of the windowed signal.
fn levinson(x: &[i64], max: usize, window: &[f64]) -> (Vec<Vec<f64>>, Vec<f64>) {
    let w: Vec<f64> = x.iter().zip(window).map(|(&s, &w)| s as f64 * w).collect();
    let r: Vec<f64> = (0..=max).map(|lag| dot(&w[lag..], &w)).collect();
    let mut out = Vec::with_capacity(max);
    let mut errors = Vec::with_capacity(max);
    if r[0] <= 0.0 {
        return (out, errors);
    }
    let mut a = vec![0f64; max];
    let mut prev = vec![0f64; max];
    let mut err = r[0] * (1.0 + 1e-9);
    for i in 0..max {
        let mut k = r[i + 1];
        for j in 0..i {
            k -= a[j] * r[i - j];
        }
        k /= err;
        prev.copy_from_slice(&a);
        a[i] = k;
        for j in 0..i {
            a[j] = prev[j] - k * prev[i - 1 - j];
        }
        err *= 1.0 - k * k;
        out.push(a[..=i].to_vec());
        errors.push(err.max(0.0));
        if err <= 0.0 {
            break;
        }
    }
    (out, errors)
}

/// The dot product of `a` and the start of `b`, in four lanes so it
/// vectorizes.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut lanes = [0f64; 4];
    let (chunks, rest) = a.as_chunks::<4>();
    for (c, d) in chunks.iter().zip(b.as_chunks::<4>().0) {
        for k in 0..4 {
            lanes[k] += c[k] * d[k];
        }
    }
    let tail: f64 = rest.iter().zip(&b[chunks.len() * 4..]).map(|(x, y)| x * y).sum();
    lanes.iter().sum::<f64>() + tail
}

/// Coefficients as `PRECISION`-bit integers and the shift that scales them.
fn quantize(coefs: &[f64]) -> Option<(Vec<i32>, u32)> {
    let peak = coefs.iter().fold(0f64, |a, c| a.max(c.abs()));
    if peak <= 0.0 || !peak.is_finite() {
        return None;
    }
    let limit = (1i64 << (PRECISION - 1)) - 1;
    let log = peak.log2().floor() as i32 + 1;
    let shift = (PRECISION as i32 - 1 - log).clamp(0, 15) as u32;
    let scale = (1u64 << shift) as f64;
    // The rounding error of each coefficient goes into the next.
    let mut carry = 0.0;
    let q = coefs
        .iter()
        .map(|&c| {
            let v = c * scale + carry;
            let r = v.round();
            carry = v - r;
            (r as i64).clamp(-limit - 1, limit) as i32
        })
        .collect();
    Some((q, shift))
}

fn zigzag(r: i64) -> u64 {
    ((r << 1) ^ (r >> 63)) as u64
}

/// The finest partition order for `n` samples after `order` warm-up ones.
fn partition_order(n: usize, order: usize) -> u32 {
    let mut top = 0;
    while top < MAX_PARTITION_ORDER && n.is_multiple_of(1 << (top + 1)) && (n >> (top + 1)) > order {
        top += 1;
    }
    top
}

/// Partition order and parameters for a residual of `n - order` values, and
/// the bits of the residual section, estimated; `None` when a value is out
/// of the 32-bit range FLAC allows.
fn rice(residual: &[i64], n: usize, order: usize) -> Option<(u64, Rice)> {
    let top = partition_order(n, order);
    // Sums of the finest partitions, merged for the coarser orders.
    let size = n >> top;
    let mut sums = vec![0u64; 1 << top];
    let mut counts = vec![size as u64; 1 << top];
    counts[0] -= order as u64;
    let mut at = 0;
    for (p, sum) in sums.iter_mut().enumerate() {
        let count = counts[p] as usize;
        for &r in &residual[at..at + count] {
            if r < i32::MIN as i64 || r > i32::MAX as i64 {
                return None;
            }
            *sum += zigzag(r);
        }
        at += count;
    }
    let (cost, rice) = partitions(sums, counts, top);
    Some((6 + cost, rice))
}

/// The cheapest partition order up to `top` for residuals whose finest
/// partitions sum to `sums`, with its estimated bits.
fn partitions(mut sums: Vec<u64>, mut counts: Vec<u64>, top: u32) -> (u64, Rice) {
    let mut best: Option<(u64, Rice)> = None;
    let mut level = top;
    loop {
        let mut cost = 0u64;
        let mut params = Vec::with_capacity(sums.len());
        for (&sum, &count) in sums.iter().zip(&counts) {
            let (k, bits) = param(sum, count);
            params.push(k);
            cost += bits;
        }
        let wide = params.iter().any(|&k| k > 14);
        cost += params.len() as u64 * if wide { 5 } else { 4 };
        if best.as_ref().is_none_or(|(c, _)| cost < *c) {
            best = Some((cost, Rice { order: level, params, wide }));
        }
        if level == 0 {
            break;
        }
        sums = sums.chunks(2).map(|c| c[0] + c[1]).collect();
        counts = counts.chunks(2).map(|c| c[0] + c[1]).collect();
        level -= 1;
    }
    best.unwrap()
}

/// The Rice parameter for `count` values summing to `sum`, and the bits it
/// takes, estimated.
fn param(sum: u64, count: u64) -> (u32, u64) {
    if count == 0 {
        return (0, 0);
    }
    let mean = sum / count;
    let guess = if mean == 0 { 0 } else { 63 - mean.leading_zeros() };
    let mut best = (0, u64::MAX);
    for k in guess.saturating_sub(1)..=(guess + 1).min(30) {
        let bits = count * (k as u64 + 1) + (sum >> k);
        if bits < best.1 {
            best = (k, bits);
        }
    }
    best
}

fn write_subframe(w: &mut BitWriter, samples: &[i64], plan: &Plan, bits: u32) {
    let kind = match &plan.kind {
        Kind::Constant => 0,
        Kind::Verbatim => 1,
        Kind::Fixed(order) => 8 + *order as u32,
        Kind::Lpc { coefs, .. } => 31 + coefs.len() as u32,
    };
    // A zero bit, then the type.
    w.put(kind, 7);
    if plan.wasted > 0 {
        w.bit(true);
        // Unary: wasted - 1 zeros and a one.
        w.zeros(plan.wasted as u64 - 1);
        w.bit(true);
    } else {
        w.bit(false);
    }
    let bits = bits - plan.wasted;
    let x = |i: usize| samples[i] >> plan.wasted;
    match &plan.kind {
        Kind::Constant => w.signed(samples[0], bits),
        Kind::Verbatim => {
            for i in 0..samples.len() {
                w.signed(x(i), bits);
            }
        }
        Kind::Fixed(order) => {
            for i in 0..*order {
                w.signed(x(i), bits);
            }
            write_residual(w, &plan.residual, samples.len(), *order, &plan.rice);
        }
        Kind::Lpc { coefs, shift } => {
            for i in 0..coefs.len() {
                w.signed(x(i), bits);
            }
            w.put(PRECISION - 1, 4);
            w.put(*shift, 5);
            for &c in coefs {
                w.signed(c as i64, PRECISION);
            }
            write_residual(w, &plan.residual, samples.len(), coefs.len(), &plan.rice);
        }
    }
}

fn write_residual(w: &mut BitWriter, residual: &[i64], n: usize, order: usize, rice: &Rice) {
    w.put(rice.wide as u32, 2);
    w.put(rice.order, 4);
    let size = n >> rice.order;
    let param_bits = if rice.wide { 5 } else { 4 };
    let mut at = 0;
    for (p, &k) in rice.params.iter().enumerate() {
        w.put(k, param_bits);
        let count = size - if p == 0 { order } else { 0 };
        for &r in &residual[at..at + count] {
            let u = zigzag(r);
            w.zeros(u >> k);
            w.bit(true);
            if k > 0 {
                w.put((u & ((1 << k) - 1)) as u32, k);
            }
        }
        at += count;
    }
}

/// MD5 (RFC 1321), for the STREAMINFO signature.
#[derive(Clone)]
pub(crate) struct Md5 {
    state: [u32; 4],
    buffer: Vec<u8>,
    length: u64,
    /// RFC 1321's table T: the sines of 1 to 64.
    table: [u32; 64],
}

impl Md5 {
    pub(crate) fn new() -> Self {
        Self {
            state: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476],
            buffer: Vec::with_capacity(64),
            length: 0,
            table: std::array::from_fn(|i| ((i as f64 + 1.0).sin().abs() * 4_294_967_296.0) as u32),
        }
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.length += data.len() as u64;
        if !self.buffer.is_empty() {
            let take = (64 - self.buffer.len()).min(data.len());
            self.buffer.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.buffer.len() == 64 {
                let block: [u8; 64] = self.buffer[..].try_into().unwrap();
                self.block(&block);
                self.buffer.clear();
            }
        }
        let (blocks, rest) = data.as_chunks::<64>();
        for block in blocks {
            self.block(block);
        }
        self.buffer.extend_from_slice(rest);
    }

    pub(crate) fn finish(mut self) -> [u8; 16] {
        let bits = self.length.wrapping_mul(8);
        let mut tail = vec![0x80u8];
        while (self.buffer.len() + tail.len()) % 64 != 56 {
            tail.push(0);
        }
        tail.extend_from_slice(&bits.to_le_bytes());
        let length = self.length;
        self.update(&tail);
        self.length = length;
        let mut out = [0u8; 16];
        for (o, s) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            o.copy_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn block(&mut self, block: &[u8; 64]) {
        const SHIFTS: [u32; 16] = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];
        let m: [u32; 16] = std::array::from_fn(|i| u32::from_le_bytes(block[i * 4..i * 4 + 4].try_into().unwrap()));
        let t = &self.table;
        let mut s = self.state;
        // Each round in a loop of its own, so the compiler unrolls it.
        let step = |s: &mut [u32; 4], i: usize, f: u32, g: usize| {
            let [a, b, c, d] = *s;
            let sum = a.wrapping_add(f).wrapping_add(t[i]).wrapping_add(m[g]);
            let rotated = sum.rotate_left(SHIFTS[i / 16 * 4 + i % 4]);
            *s = [d, b.wrapping_add(rotated), b, c];
        };
        for i in 0..16 {
            let [_, b, c, d] = s;
            step(&mut s, i, (b & c) | (!b & d), i);
        }
        for i in 16..32 {
            let [_, b, c, d] = s;
            step(&mut s, i, (d & b) | (!d & c), (5 * i + 1) % 16);
        }
        for i in 32..48 {
            let [_, b, c, d] = s;
            step(&mut s, i, b ^ c ^ d, (3 * i + 5) % 16);
        }
        for i in 48..64 {
            let [_, b, c, d] = s;
            step(&mut s, i, c ^ (b | !d), (7 * i) % 16);
        }
        for (state, v) in self.state.iter_mut().zip(s) {
            *state = state.wrapping_add(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flac::{header, Decoder, StreamInfo};

    fn noise(seed: &mut u64) -> i64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 40) as i64 - (1 << 23)
    }

    /// Encodes and decodes `samples`; the decoded integers must be the same.
    fn round_trip(samples: &[i32], channels: u32, bits: u32, block: usize) -> usize {
        let mut encoder = FlacEncoder::new(48_000, channels, bits, block).unwrap();
        let mut size = 0;
        let info = StreamInfo { rate: 48_000, bits, channels: channels as u16, ..Default::default() };
        let mut decoder = Decoder::new(info);
        let mut back = Vec::new();
        for (i, chunk) in samples.chunks(block * channels as usize).enumerate() {
            let frame = encoder.frame(chunk);
            size += frame.len();
            let h = header(&frame).unwrap();
            assert_eq!((h.number, h.block as usize), (i as u64, chunk.len() / channels as usize));
            assert_eq!(crc16(&frame), 0);
            decoder.decode(&frame, &mut back).unwrap();
        }
        let scale = (1i64 << (bits - 1)) as f64;
        let back: Vec<i32> = back.iter().map(|&s| (s as f64 * scale).round() as i32).collect();
        assert_eq!(back.len(), samples.len());
        assert!(back == samples, "{bits}-bit, {channels} channels");
        let info = encoder.streaminfo();
        let parsed = StreamInfo::parse(&info).unwrap();
        assert_eq!((parsed.bits, parsed.channels as u32, parsed.samples), (bits, channels, samples.len() as u64 / channels as u64));
        size
    }

    #[test]
    fn round_trips_exactly() {
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        for &(bits, channels) in &[(16u32, 2u32), (24, 2), (16, 1), (24, 1), (8, 3), (20, 6)] {
            let limit = (1i64 << (bits - 1)) - 1;
            let n = 10_000;
            let mut samples = Vec::with_capacity(n * channels as usize);
            for i in 0..n {
                let t = i as f64 / 48_000.0;
                for c in 0..channels {
                    let tone = (t * (220.0 + 110.0 * c as f64) * std::f64::consts::TAU).sin() * 0.6
                        + (t * 3_000.0 * std::f64::consts::TAU).sin() * 0.2;
                    let hiss = noise(&mut seed) as f64 / (1 << 23) as f64 * 0.01;
                    let v = match i / 2500 {
                        // Silence, a tone with hiss, full-scale noise, hard clipping.
                        0 => 0.0,
                        1 => tone + hiss,
                        2 => noise(&mut seed) as f64 / (1 << 23) as f64,
                        _ => (tone * 4.0).clamp(-1.0, 1.0),
                    };
                    samples.push(((v * limit as f64) as i64).clamp(-limit - 1, limit) as i32);
                }
            }
            round_trip(&samples, channels, bits, 4096);
            round_trip(&samples, channels, bits, 1152);
        }
        // Even samples have a wasted bit; identical channels go mid/side.
        let even: Vec<i32> = (0..20_000).map(|i| ((i as f64 * 0.01).sin() * 10_000.0) as i32 * 2).collect();
        round_trip(&even, 2, 16, 4096);
        // Extremes of both channels, and a lone sample.
        let edges: Vec<i32> = (0..8192).map(|i| if i % 3 == 0 { 32767 } else { -32768 }).collect();
        round_trip(&edges, 2, 16, 4096);
        round_trip(&[5, -5], 2, 16, 4096);
    }

    #[test]
    fn compresses() {
        let tone: Vec<i32> = (0..48_000)
            .flat_map(|i| {
                let s = ((i as f64 * 440.0 * std::f64::consts::TAU / 48_000.0).sin() * 20_000.0) as i32;
                [s, s / 2]
            })
            .collect();
        let size = round_trip(&tone, 2, 16, 4096);
        // A clean tone takes a small part of the PCM size.
        assert!(size < tone.len() * 2 / 4, "{size} bytes");
    }

    #[test]
    fn refuses_bad_formats() {
        assert!(FlacEncoder::new(48_000, 0, 16, 4096).is_err());
        assert!(FlacEncoder::new(48_000, 9, 16, 4096).is_err());
        assert!(FlacEncoder::new(48_000, 2, 17, 4096).is_err());
        assert!(FlacEncoder::new(0, 2, 16, 4096).is_err());
        assert!(FlacEncoder::new(48_000, 2, 16, 8).is_err());
        // Before any frame, the MD5 reads as unknown.
        assert_eq!(FlacEncoder::new(48_000, 2, 16, 4096).unwrap().streaminfo()[18..], [0; 16]);
    }

    #[test]
    fn md5_matches_rfc_1321() {
        let hex = |data: &[u8]| {
            let mut md5 = Md5::new();
            // In uneven pieces, to cross block edges.
            for piece in data.chunks(7) {
                md5.update(piece);
            }
            md5.finish().iter().map(|b| format!("{b:02x}")).collect::<String>()
        };
        assert_eq!(hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(
            hex(b"12345678901234567890123456789012345678901234567890123456789012345678901234567890"),
            "57edf4a22be3c955ac49da2e2107b67a"
        );
    }
}
