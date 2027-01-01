//! Spectral band replication encoder for HE-AAC: the input at the output rate goes through a
//! 64-band complex QMF analysis; its lower 32 bands are synthesized at half the rate for the AAC
//! core, and the bands above the crossover are described per frame by envelopes, noise floors,
//! inverse filtering levels and added sinusoids (ISO/IEC 14496-3, 4.5.2.8 syntax, after the
//! encoder outline of 3GPP TS 26.404). With parametric stereo a stereo input is downmixed in the
//! QMF domain first (`ps`).
//!
//! Time grid: a frame without attacks has one envelope (FIXFIX). An attack in the high band
//! starts a short envelope at its slot, with the one before it ending there; the frame may then
//! run one slot into the next (FIXVAR, VARVAR, and VARFIX for the frame after).

use super::ps::PsEncoder;
use crate::aac::sbr::Cplx;
use crate::aac::sbr::freq::FreqTables;
use crate::aac::sbr::qmf::{Analysis64, Synthesis};
use crate::aac::sbr::syntax::Header;
use crate::aac::sbr::tables as t;
use crate::bit_writer::BitWriter;

/// QMF slots per frame.
const SLOTS: usize = 32;
/// SBR time slots per frame, two QMF slots each.
const TIME_SLOTS: usize = 16;
/// QMF slot `l` of SBR frame `n` plays, in the decoder, the input's analysis slot `32 n + l - LAG`:
/// the decoder's SBR frame lags its core frame by 6 slots, the core adds a frame (32 slots), and
/// the 64-band analysis, the 32-band synthesis for the core and the decoder's 32-band analysis
/// take 9.
pub(crate) const LAG: usize = 47;
/// Slots kept before a frame, for the attack detector and the tonality estimates.
const HISTORY: usize = 16;
/// Slots a frame needs after its start: its own, one more SBR slot it may run into, and the
/// parametric stereo estimation window.
const AHEAD: usize = 48;
/// Frames between SBR headers: a decoder that starts in between plays the core alone until the
/// next one.
const HEADER_PERIOD: u64 = 8;
/// The SBR tool works on samples in 16-bit range, like the decoder.
const SCALE: f32 = 32768.0;
/// A high band SBR slot this much louder than the four before is an attack.
const ATTACK_RATIO: f64 = 6.0;
/// Energy per QMF sample below which nothing counts as an attack or a tone.
const QUIET: f64 = 1e4;
/// Noise floor limits: the ratio of noise to the rest, as sent (`2^(6 - q)`, q 0 to 30).
const NOISE_MAX_Q: i32 = 30;
/// Most noise a band gets relative to the patched signal.
const NOISE_CEIL: f64 = 8.0;
/// Prediction gain, dB, from which a high band QMF band counts as a tone, and the lower one that
/// keeps an added sinusoid going.
const TONE_DB: f64 = 12.0;
const TONE_HOLD_DB: f64 = 9.0;
/// Prediction gain of the patch source, dB, below which it can't carry a tone itself.
const SOURCE_NOISY_DB: f64 = 10.0;

/// Noise floor of a noise band holding an added sinusoid, at most (ratio 2^-3).
const SINE_NOISE_Q: i32 = 9;
/// Power of the decoder's sinusoid over that of a tone of the same summed QMF band energies.
const SINE_GAIN: f64 = 2.2;

/// Chirp factor each inverse filtering level gives in steady state.
const CHIRP: [f64; 4] = [0.0, 0.75, 0.9, 0.98];

pub(super) type Bits = Vec<(u32, u32)>;
/// A Huffman codebook: code and length per value.
type Book = &'static [(u32, u8)];

pub(super) fn put(w: &mut BitWriter, bits: &Bits) {
    for &(v, n) in bits {
        w.put(v, n);
    }
}

pub(super) fn code(book: &[(u32, u8)], v: i32) -> (u32, u32) {
    let (c, n) = book[(v + (book.len() / 2) as i32) as usize];
    (c, n as u32)
}

/// The SBR header this encoder sends and the tables it gives.
fn setup(rate: u32, bitrate_per_channel: u32) -> (Header, FreqTables) {
    // Crossover and top frequency by bitrate, Hz.
    const RATES: [(u32, f64, f64); 8] = [
        (12_000, 4_500.0, 13_000.0),
        (16_000, 5_200.0, 14_000.0),
        (20_000, 6_000.0, 15_000.0),
        (24_000, 6_800.0, 15_500.0),
        (32_000, 8_000.0, 16_000.0),
        (40_000, 9_000.0, 16_500.0),
        (48_000, 10_000.0, 17_000.0),
        (u32::MAX, 11_000.0, 17_500.0),
    ];
    let &(_, start, stop) = RATES.iter().find(|&&(top, _, _)| bitrate_per_channel <= top).unwrap();
    let band = rate as f64 / 128.0;
    // The decoders' limit on the bands SBR covers.
    let max_bands = match rate {
        0..=32_000 => 48,
        32_001..=44_100 => 35,
        _ => 32,
    };
    let mut best: Option<(f64, Header, FreqTables)> = None;
    for start_freq in 0..16u8 {
        for stop_freq in 0..14u8 {
            let h = Header {
                amp_res: true,
                start_freq,
                stop_freq,
                xover_band: 0,
                freq_scale: 2,
                alter_scale: true,
                noise_bands: 2,
                limiter_bands: 2,
                limiter_gains: 2,
                interpol_freq: true,
                smoothing_mode: true,
            };
            let Ok(ft) = FreqTables::new(&h, rate) else { continue };
            let top = ft.kx + ft.m;
            if top - ft.k0 > max_bands || ft.patches.len() > 5 || top as f64 * band > rate as f64 / 2.0 * 0.95 {
                continue;
            }
            let miss = (ft.kx as f64 * band - start).abs() + 0.5 * (top as f64 * band - stop.min(rate as f64 * 0.45)).abs();
            if best.as_ref().is_none_or(|b| miss < b.0) {
                best = Some((miss, h, ft));
            }
        }
    }
    let (_, h, ft) = best.expect("SBR tables for every supported rate");
    (h, ft)
}

/// Energy and the residual energy of an order-2 complex linear prediction of band `k` over the
/// slots given.
fn prediction(slots: &[[Cplx; 64]], k: usize) -> (f64, f64) {
    let x: Vec<(f64, f64)> = slots.iter().map(|s| (s[k][0] as f64, s[k][1] as f64)).collect();
    // phi(i, j) = sum_n x(n - i) conj(x(n - j)), n from 2.
    let phi = |i: usize, j: usize| {
        let (mut re, mut im) = (0f64, 0f64);
        for n in 2..x.len() {
            let (a, b) = (x[n - i], x[n - j]);
            re += a.0 * b.0 + a.1 * b.1;
            im += a.1 * b.0 - a.0 * b.1;
        }
        (re, im)
    };
    let energy = phi(0, 0).0;
    if energy <= 0.0 {
        return (0.0, 0.0);
    }
    let (p11, p22) = (phi(1, 1).0, phi(2, 2).0);
    let (p12, p01, p02) = (phi(1, 2), phi(0, 1), phi(0, 2));
    let p21 = (p12.0, -p12.1);
    let mul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
    // Zero gradient: phi01 + a1 phi11 + a2 phi21 = 0 and phi02 + a1 phi12 + a2 phi22 = 0.
    let det = p11 * p22 - (p12.0 * p12.0 + p12.1 * p12.1);
    let (a1, a2) = if det > 1e-9 * p11 * p22 && det > 0.0 {
        let t1 = mul(p21, p02);
        let a1 = ((t1.0 - p22 * p01.0) / det, (t1.1 - p22 * p01.1) / det);
        let t2 = mul(p12, p01);
        let a2 = ((t2.0 - p11 * p02.0) / det, (t2.1 - p11 * p02.1) / det);
        (a1, a2)
    } else if p11 > 0.0 {
        ((-p01.0 / p11, -p01.1 / p11), (0.0, 0.0))
    } else {
        ((0.0, 0.0), (0.0, 0.0))
    };
    let mut residual = 0f64;
    let mut total = 0f64;
    for n in 2..x.len() {
        let p = mul(a1, x[n - 1]);
        let q = mul(a2, x[n - 2]);
        let e = (x[n].0 + p.0 + q.0, x[n].1 + p.1 + q.1);
        residual += e.0 * e.0 + e.1 * e.1;
        total += x[n].0 * x[n].0 + x[n].1 * x[n].1;
    }
    (total, residual.min(total))
}

/// Prediction gain in dB from summed energies; silence counts as noise.
fn gain_db(energy: f64, residual: f64) -> f64 {
    if energy <= QUIET || residual <= 0.0 {
        if energy <= QUIET { 0.0 } else { 60.0 }
    } else {
        (10.0 * (energy / residual).log10()).min(60.0)
    }
}

/// Noise band holding QMF band `k`.
fn noise_band(ft: &FreqTables, k: usize) -> usize {
    (0..ft.noise.len() - 1).rfind(|&b| ft.noise[b] <= k).unwrap_or(0)
}

/// Prediction gain relative to that of white noise, which the QMF bands' own shape makes 3 dB.
fn tonality(energy: f64, residual: f64) -> f64 {
    (10f64.powf(gain_db(energy, residual) / 10.0) / 2.0).max(1.0)
}

/// The time grid of one frame, SBR slots relative to its start.
#[derive(Clone, Debug)]
struct Grid {
    /// 0 FIXFIX, 1 FIXVAR, 2 VARFIX, 3 VARVAR.
    class: u32,
    borders: Vec<usize>,
    freq_res: Vec<bool>,
    /// Lengths of the envelopes sent from the end, last first.
    rel1: Vec<usize>,
    pointer: usize,
    /// Border of the noise floors' second part, as an envelope index.
    noise_split: Option<usize>,
}

impl Grid {
    fn num_env(&self) -> usize {
        self.borders.len() - 1
    }

    /// A grid starting `start` slots into the frame, with an attack at slot `attack` if any.
    fn new(start: usize, attack: Option<usize>) -> Self {
        let high = |len: usize| len >= 4;
        match attack.filter(|&p| p >= start && p < TIME_SLOTS) {
            None if start == 0 => Self {
                class: 0,
                borders: vec![0, TIME_SLOTS],
                freq_res: vec![true],
                rel1: Vec::new(),
                pointer: 0,
                noise_split: None,
            },
            None => Self {
                class: 2,
                borders: vec![start, TIME_SLOTS],
                freq_res: vec![true],
                rel1: Vec::new(),
                pointer: 0,
                noise_split: None,
            },
            Some(p) => {
                // The envelopes from the attack on have even lengths of 2 to 8; the frame ends at
                // 16 or 17 to make them fit.
                let end = if (TIME_SLOTS - p).is_multiple_of(2) { TIME_SLOTS } else { TIME_SLOTS + 1 };
                let rest = end - p - 2;
                let mut parts = vec![2];
                match rest {
                    0 => {}
                    1..=8 => parts.push(rest),
                    9..=12 => parts.extend([4, rest - 4]),
                    _ => parts.extend([rest - 8, 8]),
                }
                let mut borders = vec![start];
                if p > start {
                    borders.push(p);
                }
                for len in &parts {
                    borders.push(borders[borders.len() - 1] + len);
                }
                let num_env = borders.len() - 1;
                let freq_res = borders.windows(2).map(|w| high(w[1] - w[0])).collect();
                // Sent from the end: every envelope after the first.
                let rel1 = borders.windows(2).skip(1).map(|w| w[1] - w[0]).rev().collect();
                let (pointer, noise_split) =
                    if p > start { (num_env, Some(1)) } else { (0, (num_env > 1).then_some(num_env - 1)) };
                Self { class: if start == 0 { 1 } else { 3 }, borders, freq_res, rel1, pointer, noise_split }
            }
        }
    }

    fn end(&self) -> usize {
        self.borders[self.borders.len() - 1]
    }

    fn write(&self, out: &mut Bits) {
        out.push((self.class, 2));
        let num_env = self.num_env();
        if self.class == 0 {
            out.push((num_env.trailing_zeros(), 2));
            out.push((self.freq_res[0] as u32, 1));
            return;
        }
        let var0 = self.borders[0];
        let var1 = self.end() - TIME_SLOTS;
        if self.class != 1 {
            out.push((var0 as u32, 2));
        }
        if self.class != 2 {
            out.push((var1 as u32, 2));
        }
        // No envelopes sent from the start.
        if self.class != 1 {
            out.push((0, 2));
        }
        if self.class != 2 {
            out.push((self.rel1.len() as u32, 2));
        }
        for &len in &self.rel1 {
            out.push(((len as u32 - 2) / 2, 2));
        }
        let pointer_bits = usize::BITS - num_env.leading_zeros();
        out.push((self.pointer as u32, pointer_bits));
        for l in 0..num_env {
            let idx = if self.class == 1 { num_env - 1 - l } else { l };
            out.push((self.freq_res[idx] as u32, 1));
        }
    }
}

/// What the decoder keeps of one channel between frames, and the encoder's own memory.
struct ChannelState {
    /// Envelope levels per QMF band from `kx`, as the decoder holds them.
    prev_env: [i32; 64],
    prev_noise: [i32; 5],
    /// SBR slots the last frame ran into this one.
    start: usize,
    /// Added sinusoids of the last frame, per high resolution band.
    harmonic: [bool; 64],
    /// Smoothed noise floor per noise band, as log2 of the ratio.
    noise_log: [f64; 5],
}

impl ChannelState {
    fn new() -> Self {
        Self { prev_env: [0; 64], prev_noise: [0; 5], start: 0, harmonic: [false; 64], noise_log: [-10.0; 5] }
    }
}

/// One channel's coded frame, in the pieces the channel pair interleaves.
#[derive(Default)]
struct Coded {
    grid: Bits,
    dtdf: Bits,
    invf: Bits,
    env: Bits,
    noise: Bits,
    sinusoids: Bits,
}

impl Coded {
    fn part(&self, i: usize) -> &Bits {
        [&self.grid, &self.dtdf, &self.invf, &self.env, &self.noise, &self.sinusoids][i]
    }
}

/// SBR encoder of one channel element, with the analysis and the core's synthesis.
pub(crate) struct SbrEncoder {
    rate: u32,
    /// Input channels.
    channels: usize,
    header: Header,
    ft: FreqTables,
    analysis: Vec<Analysis64>,
    /// 32-band synthesis of each core channel.
    synthesis: Vec<Synthesis>,
    /// QMF slots per SBR channel, from `base` on.
    slots: Vec<Vec<[Cplx; 64]>>,
    base: i64,
    /// Slots analysed so far.
    produced: i64,
    /// Interleaved input short of a slot.
    pending: Vec<f32>,
    state: Vec<ChannelState>,
    ps: Option<Box<PsEncoder>>,
    /// Patch source band of each high band QMF band.
    source: [usize; 64],
    frames: u64,
}

impl SbrEncoder {
    /// `rate` is the output rate; `bitrate` the whole stream's. With `ps` a stereo input is coded
    /// as mono with parametric stereo.
    pub fn new(rate: u32, channels: usize, bitrate: u32, ps: bool) -> Self {
        let ps = ps && channels == 2;
        let sbr_channels = if ps { 1 } else { channels };
        let (header, ft) = setup(rate, bitrate / sbr_channels as u32);
        let mut source = [0usize; 64];
        let mut k = ft.kx;
        for &(src, count) in &ft.patches {
            for p in src..src + count {
                source[k] = p;
                k += 1;
            }
        }
        Self {
            rate,
            channels,
            header,
            ft,
            analysis: (0..channels).map(|_| Analysis64::new()).collect(),
            synthesis: (0..sbr_channels).map(|_| Synthesis::new(32)).collect(),
            slots: vec![vec![[[0.0; 2]; 64]; LAG + HISTORY]; sbr_channels],
            base: -((LAG + HISTORY) as i64),
            produced: 0,
            pending: Vec::new(),
            state: (0..sbr_channels).map(|_| ChannelState::new()).collect(),
            ps: ps.then(|| Box::new(PsEncoder::new())),
            source,
            frames: 0,
        }
    }

    /// Channels the core codes.
    pub fn core_channels(&self) -> usize {
        self.slots.len()
    }

    pub fn input_channels(&self) -> usize {
        self.channels
    }

    pub fn has_ps(&self) -> bool {
        self.ps.is_some()
    }

    /// First QMF band SBR makes: the core codes up to `kx * rate / 128` Hz.
    pub fn crossover_hz(&self) -> f32 {
        self.ft.kx as f32 * self.rate as f32 / 128.0
    }

    /// Analyses interleaved input in -1..1 at the output rate and appends the core's input, in
    /// -1..1 at half the rate, interleaved by core channel.
    pub fn feed(&mut self, pcm: &[f32], core: &mut Vec<f32>) {
        self.pending.extend_from_slice(pcm);
        let block = 64 * self.channels;
        let mut used = 0;
        let mut buf = vec![[0f32; 64]; self.channels];
        while self.pending.len() - used >= block {
            for (i, frame) in self.pending[used..used + block].chunks_exact(self.channels).enumerate() {
                for (c, &s) in frame.iter().enumerate() {
                    buf[c][i] = s * SCALE;
                }
            }
            used += block;
            let mut sub: Vec<[Cplx; 64]> = vec![[[0.0; 2]; 64]; self.channels];
            for (c, a) in self.analysis.iter_mut().enumerate() {
                a.run(&buf[c], &mut sub[c]);
            }
            let rows: Vec<[Cplx; 64]> = match &mut self.ps {
                Some(ps) => vec![ps.downmix(&sub[0], &sub[1])],
                None => sub,
            };
            let mut out = vec![[0f32; 32]; rows.len()];
            for ((row, s), o) in rows.iter().zip(&mut self.synthesis).zip(&mut out) {
                s.run(&row[..32], o);
            }
            for i in 0..32 {
                for o in &out {
                    core.push(o[i] / SCALE);
                }
            }
            for (slots, row) in self.slots.iter_mut().zip(rows) {
                slots.push(row);
            }
            self.produced += 1;
        }
        self.pending.drain(..used);
    }

    /// Whether the input holds what the next frame needs.
    pub fn ready(&self) -> bool {
        self.produced >= (SLOTS as u64 * self.frames) as i64 - LAG as i64 + AHEAD as i64
    }

    /// The next frame's `sbr_extension_data`, without the extension type.
    pub fn frame(&mut self) -> Bits {
        debug_assert!(self.ready());
        let header = self.frames.is_multiple_of(HEADER_PERIOD);
        // Frame start in `slots`.
        let start = (SLOTS as i64 * self.frames as i64 - LAG as i64 - self.base) as usize;
        let mut coded = Vec::with_capacity(self.slots.len());
        for c in 0..self.slots.len() {
            coded.push(self.code_channel(c, start, header));
        }
        let mut w = Bits::new();
        w.push((header as u32, 1));
        if header {
            let h = &self.header;
            w.push((h.amp_res as u32, 1));
            w.push((h.start_freq as u32, 4));
            w.push((h.stop_freq as u32, 4));
            w.push((h.xover_band as u32, 3));
            w.push((0, 2));
            // Fields that keep their defaults are left out.
            let extra_1 = (h.freq_scale, h.alter_scale, h.noise_bands) != (2, true, 2);
            let extra_2 = (h.limiter_bands, h.limiter_gains, h.interpol_freq, h.smoothing_mode) != (2, 2, true, true);
            w.push((extra_1 as u32, 1));
            w.push((extra_2 as u32, 1));
            if extra_1 {
                w.extend([(h.freq_scale as u32, 2), (h.alter_scale as u32, 1), (h.noise_bands as u32, 2)]);
            }
            if extra_2 {
                w.extend([(h.limiter_bands as u32, 2), (h.limiter_gains as u32, 2)]);
                w.extend([(h.interpol_freq as u32, 1), (h.smoothing_mode as u32, 1)]);
            }
        }
        // No extra data bits; a pair isn't coupled.
        w.push((0, 1));
        if coded.len() == 2 {
            w.push((0, 1));
        }
        // A pair sends each part for both channels before the next part.
        for part in 0..6 {
            for c in &coded {
                w.extend_from_slice(c.part(part));
            }
        }
        match &mut self.ps {
            Some(ps) => {
                let mut data = Bits::new();
                ps.frame(&mut data, header);
                // Extended data: one parametric stereo extension.
                w.push((1, 1));
                let bits = 2 + total(&data) as usize;
                let bytes = bits.div_ceil(8);
                if bytes >= 15 {
                    w.push((15, 4));
                    w.push((bytes as u32 - 15, 8));
                } else {
                    w.push((bytes as u32, 4));
                }
                w.push((2, 2));
                w.extend(data);
                w.push((0, (bytes * 8 - bits) as u32));
            }
            None => w.push((0, 1)),
        }

        self.frames += 1;
        // Drop what the next frame no longer needs.
        let keep_from = SLOTS as i64 * self.frames as i64 - LAG as i64 - HISTORY as i64;
        let drop = (keep_from - self.base).max(0) as usize;
        for s in &mut self.slots {
            s.drain(..drop);
        }
        self.base += drop as i64;
        w
    }

    fn code_channel(&mut self, c: usize, start: usize, header: bool) -> Coded {
        let ft = &self.ft;
        let (kx, top) = (ft.kx, ft.kx + ft.m);
        let slots = &self.slots[c];
        let st = &mut self.state[c];
        let mut out = Coded::default();

        // Attacks: high band energy per SBR slot against the four slots before.
        let slot_energy = |t: i64| -> f64 {
            let q = (start as i64 + 2 * t) as usize;
            slots[q..q + 2].iter().map(|s| s[kx..top].iter().map(|v| (v[0] * v[0] + v[1] * v[1]) as f64).sum::<f64>()).sum()
        };
        let energies: Vec<f64> = (-4..TIME_SLOTS as i64).map(slot_energy).collect();
        let floor = QUIET * 2.0 * (top - kx) as f64;
        let attack = (st.start..TIME_SLOTS).find(|&t| {
            let e = energies[t + 4];
            let before = energies[t..t + 4].iter().sum::<f64>() / 4.0;
            e > floor && e > ATTACK_RATIO * before
        });
        let grid = Grid::new(st.start, attack);
        st.start = grid.end() - TIME_SLOTS;
        grid.write(&mut out.grid);
        let num_env = grid.num_env();
        let amp_res = if grid.class == 0 && num_env == 1 { false } else { self.header.amp_res };

        // Tonality of the original high band and of the patch source, over the frame and the
        // slots before it.
        let window = &slots[start - HISTORY..start + SLOTS];
        let mut tone = [(0f64, 0f64); 64];
        let mut src = [(0f64, 0f64); 32];
        for (k, v) in tone.iter_mut().enumerate().take(top).skip(kx) {
            *v = prediction(window, k);
        }
        for (p, v) in src.iter_mut().enumerate().take(kx) {
            *v = prediction(window, p);
        }
        // Mean energy per QMF band over the frame.
        let band_energy: Vec<f64> = (0..64)
            .map(|k| {
                let frame = &slots[start..start + 2 * grid.end()];
                frame.iter().map(|s| (s[k][0] * s[k][0] + s[k][1] * s[k][1]) as f64).sum::<f64>() / frame.len() as f64
            })
            .collect();

        // Added sinusoids: a local peak in a high resolution band that is tonal where the patch
        // isn't.
        let n_high = ft.high.len() - 1;
        let mut harmonic = [false; 64];
        let mut tone_band = [0usize; 64];
        for (i, h) in harmonic.iter_mut().enumerate().take(n_high) {
            let (lo, hi) = (ft.high[i], ft.high[i + 1]);
            let Some(k) = (lo..hi).max_by(|&a, &b| band_energy[a].total_cmp(&band_energy[b])) else { continue };
            tone_band[i] = k;
            // Within 3 dB counts, for a tone that sits on the edge of two QMF bands.
            let peak = 2.0 * band_energy[k] >= band_energy[k - 1].max(band_energy.get(k + 1).copied().unwrap_or(0.0));
            // A tone that moves passes through a band in less than a frame: the best of three
            // short windows too.
            let tonal = [0, 8, 16].iter().fold(gain_db(tone[k].0, tone[k].1), |m, &at| {
                let (e, r) = prediction(&slots[start + at..start + at + 16], k);
                m.max(gain_db(e, r))
            });
            let s = self.source[k];
            let source_tonal = gain_db(src[s].0, src[s].1);
            let source_quiet = band_energy[s] * 100.0 < band_energy[k];
            let need = if st.harmonic[i] { TONE_HOLD_DB } else { TONE_DB };
            *h = peak && band_energy[k] > QUIET && tonal >= need && (source_tonal < SOURCE_NOISY_DB || source_quiet);
        }

        // A tone between two bands is added once, in the band where it is stronger; the band that
        // had it keeps it unless the other is clearly stronger, so it doesn't move back and forth.
        for i in 1..n_high {
            if harmonic[i] && harmonic[i - 1] && tone_band[i] <= tone_band[i - 1] + 1 {
                let (lower, upper) = (band_energy[tone_band[i - 1]], band_energy[tone_band[i]]);
                let upper_wins = match (st.harmonic[i - 1], st.harmonic[i]) {
                    (true, false) => upper > 2.0 * lower,
                    (false, true) => 2.0 * upper > lower,
                    _ => upper > lower,
                };
                harmonic[if upper_wins { i - 1 } else { i }] = false;
            }
        }

        // Inverse filtering and noise floor per noise band.
        let n_q = ft.noise.len() - 1;
        let mut invf = [0u8; 5];
        let mut noise = [0i32; 5];
        for b in 0..n_q {
            let (lo, hi) = (ft.noise[b], ft.noise[b + 1]);
            let (mut e, mut r, mut se, mut sr) = (0f64, 0f64, 0f64, 0f64);
            for k in lo..hi {
                // Bands with an added sinusoid have their tone from it.
                let idx = (0..n_high).find(|&i| k >= ft.high[i] && k < ft.high[i + 1]).unwrap_or(0);
                if harmonic[idx] {
                    continue;
                }
                e += tone[k].0;
                r += tone[k].1;
                let s = self.source[k];
                se += src[s].0;
                sr += src[s].1;
            }
            let orig = tonality(e, r);
            let patch = tonality(se, sr);
            // The strongest inverse filtering that leaves the patch at least as tonal as the
            // original; noise makes up the rest.
            let after = |mode: usize| 1.0 + (1.0 - CHIRP[mode]).powi(2) * (patch - 1.0);
            let mode = (0..4).rev().find(|&m| after(m) >= orig).unwrap_or(0);
            invf[b] = mode as u8;
            let (n_o, n_s) = (1.0 / orig, 1.0 / after(mode));
            let q = if n_o >= 0.999 { NOISE_CEIL } else { ((n_o - n_s) / (1.0 - n_o)).clamp(0.0, NOISE_CEIL) };
            let target = q.max(1e-9).log2().max(6.0 - NOISE_MAX_Q as f64);
            st.noise_log[b] = 0.5 * st.noise_log[b] + 0.5 * target;
            noise[b] = ((6.0 - st.noise_log[b]).round() as i32).clamp(0, NOISE_MAX_Q);
        }

        // A noise band with an added sinusoid keeps its noise low: the sinusoid comes out at
        // the envelope's level over one plus the noise ratio, the patch under it at the ratio.
        for i in (0..n_high).filter(|&i| harmonic[i]) {
            let b = noise_band(ft, ft.high[i]);
            noise[b] = noise[b].max(SINE_NOISE_Q);
        }
        // Envelopes. The attack's envelope gets no noise.
        let a = if amp_res { 1.0 } else { 2.0 };
        let transient = if grid.pointer > 0 { num_env + 1 - grid.pointer } else { usize::MAX };
        let mut levels: Vec<Vec<i32>> = Vec::with_capacity(num_env);
        for l in 0..num_env {
            let table = if grid.freq_res[l] { &ft.high } else { &ft.low };
            let (q0, q1) = (start + 2 * grid.borders[l], start + 2 * grid.borders[l + 1]);
            let span = &slots[q0..q1];
            let mean = |k: usize| {
                span.iter().map(|s| (s[k][0] * s[k][0] + s[k][1] * s[k][1]) as f64).sum::<f64>() / span.len() as f64
            };
            let mut row = Vec::with_capacity(table.len() - 1);
            for b in 0..table.len() - 1 {
                let (lo, hi) = (table[b], table[b + 1]);
                let per_band: Vec<f64> = (lo..hi).map(mean).collect();
                let q = (6.0 - noise[noise_band(ft, lo)] as f64).exp2();
                let sine = (0..n_high).find(|&i| harmonic[i] && ft.high[i] < hi && ft.high[i + 1] > lo);
                let e = if let Some(i) = sine {
                    // The tone spreads over its band and the two next to it.
                    let k = tone_band[i];
                    let tone: f64 = (k - 1..(k + 2).min(64)).map(mean).sum();
                    tone / SINE_GAIN * (1.0 + q)
                } else {
                    // Noise the decoder adds comes out at half the energy the patch does: it is
                    // not the analysis of any signal, and the synthesis keeps its real part only.
                    let mean = per_band.iter().sum::<f64>() / per_band.len() as f64;
                    if l == transient { mean } else { mean * (1.0 + q) / (1.0 + 0.5 * q) }
                };
                row.push((a * (e.max(1.0) / 64.0).log2()).round().max(0.0) as i32);
            }
            levels.push(row);
        }

        // Delta coding: frequency or time, whichever is shorter; a header frame starts fresh.
        let (start_bits, fbook, tbook): (u32, Book, Book) =
            if amp_res { (6, &t::F_ENV_3_0, &t::T_ENV_3_0) } else { (7, &t::F_ENV_1_5, &t::T_ENV_1_5) };
        let lim = (fbook.len() / 2) as i32;
        for (l, row) in levels.iter().enumerate() {
            let table = if grid.freq_res[l] { &ft.high } else { &ft.low };
            let prev: Vec<i32> = (0..row.len()).map(|b| st.prev_env[table[b] - kx]).collect();
            let (freq_bits, freq_vals) = delta_freq(row, start_bits, fbook, lim);
            let time = (!(header && l == 0)).then(|| delta_time(row, &prev, tbook, lim));
            let (dt, bits, vals) = match time {
                Some((tb, tv)) if total(&tb) < total(&freq_bits) => (true, tb, tv),
                _ => (false, freq_bits, freq_vals),
            };
            out.dtdf.push((dt as u32, 1));
            out.env.extend(bits);
            for b in 0..vals.len() {
                st.prev_env[table[b] - kx..table[b + 1] - kx].fill(vals[b]);
            }
        }
        let num_noise = if num_env == 1 { 1 } else { 2 };
        debug_assert!(num_noise == 1 || grid.noise_split.is_some());
        for q in 0..num_noise {
            let row = &noise[..n_q];
            let (freq_bits, freq_vals) = delta_freq(row, 5, &t::F_ENV_3_0, 31);
            let time = (!(header && q == 0)).then(|| delta_time(row, &st.prev_noise[..n_q], &t::T_NOISE_3_0, 31));
            let (dt, bits, vals) = match time {
                Some((tb, tv)) if total(&tb) < total(&freq_bits) => (true, tb, tv),
                _ => (false, freq_bits, freq_vals),
            };
            out.dtdf.push((dt as u32, 1));
            out.noise.extend(bits);
            st.prev_noise[..n_q].copy_from_slice(&vals);
        }
        for &m in &invf[..n_q] {
            out.invf.push((m as u32, 2));
        }
        if harmonic[..n_high].iter().any(|&h| h) {
            out.sinusoids.push((1, 1));
            out.sinusoids.extend(harmonic[..n_high].iter().map(|&h| (h as u32, 1)));
        } else {
            out.sinusoids.push((0, 1));
        }
        st.harmonic = harmonic;
        out
    }
}

pub(super) fn total(bits: &Bits) -> u32 {
    bits.iter().map(|b| b.1).sum()
}

/// Frequency differential coding: the first value raw, then differences; returns the bits and
/// the values the decoder gets.
fn delta_freq(row: &[i32], start_bits: u32, book: &[(u32, u8)], lim: i32) -> (Bits, Vec<i32>) {
    let mut bits = Bits::new();
    let mut vals = Vec::with_capacity(row.len());
    let first = row[0].clamp(0, (1 << start_bits) - 1);
    bits.push((first as u32, start_bits));
    vals.push(first);
    for &v in &row[1..] {
        let last = vals[vals.len() - 1];
        let d = (v - last).clamp(-lim, lim);
        bits.push(code(book, d));
        vals.push(last + d);
    }
    (bits, vals)
}

/// Time differential coding against `prev`.
fn delta_time(row: &[i32], prev: &[i32], book: &[(u32, u8)], lim: i32) -> (Bits, Vec<i32>) {
    let mut bits = Bits::new();
    let mut vals = Vec::with_capacity(row.len());
    for (&v, &p) in row.iter().zip(prev) {
        let d = (v - p).clamp(-lim, lim);
        bits.push(code(book, d));
        vals.push(p + d);
    }
    (bits, vals)
}
