//! AAC-LC encoder (ISO/IEC 14496-3): MDCT with long and short blocks
//! switched on transients, masking thresholds per scale factor band, one
//! offset over all bands searched to fit the bits a frame gets from the bit
//! reservoir, per band M/S stereo, and Huffman coding with the decoder's
//! codebooks. The scale factor estimate from the threshold follows 3GPP
//! TS 26.403. Temporal noise shaping where the spectrum predicts well, and
//! noise substitution of noisy high bands at low rates. No intensity stereo.
//!
//! HE-AAC: spectral band replication (`sbr`) codes the upper half of the spectrum and the core
//! runs at half the rate; HE-AAC v2 adds parametric stereo (`ps`) over a mono core.

mod mdct;
mod pns;
mod ps;
mod quantize;
mod sbr;
mod tns;

use crate::aac::filterbank::windows;
use crate::aac::ics::{EIGHT_SHORT, LONG_START, LONG_STOP};
use crate::aac::tables::{swb_long, swb_short, SAMPLE_RATES};
use crate::bit_writer::BitWriter;
use crate::psy::Psy;
use mdct::Mdct;
use quantize::{plan, quantize, write_channel, Coded, Layout, Plan, Target};
use sbr::{Bits, SbrEncoder};
use tns::TnsCode;

/// Samples per channel in a frame.
pub(crate) const FRAME: usize = 1024;
/// Samples the decoded stream starts late by.
pub(crate) const DELAY: u32 = 1024;
/// With SBR, at the output rate: the slots the SBR frames lag the input and the delay of the
/// 64-band analysis and synthesis pair.
const HE_DELAY: u32 = 64 * sbr::LAG as u32 + 577;
/// Audio object types of the AudioSpecificConfig.
const AOT_LC: u32 = 2;
const AOT_SBR: u32 = 5;
const AOT_PS: u32 = 29;
/// The forward transform of ISO/IEC 14496-3 has a factor of 2: with it
/// the decoder's IMDCT rebuilds samples in 16-bit units.
const MDCT_SCALE: f32 = 2.0;
const ONLY_LONG: u8 = 0;
const KBD: u8 = 1;
/// Bits a channel may hold in the decoder's buffer.
const CHANNEL_BITS: f64 = 6144.0;
/// Range of the offset the rate control searches, in scale factor steps.
const OFFSET_MIN: i32 = -30;
const OFFSET_MAX: i32 = 160;
/// A 128-sample block this much louder than the ones before is an attack.
const ATTACK_RATIO: f32 = 10.0;

/// Encodes interleaved PCM to raw AAC-LC frames (no ADTS headers).
pub(crate) struct AacEncoder {
    channels: usize,
    sample_rate: u32,
    rate_index: usize,
    bitrate: u32,
    /// Temporal noise shaping on.
    tns: bool,
    /// Lowest frequency sent as noise, none for no noise substitution.
    noise_from: Option<f32>,
    /// Input per channel, in 16-bit units, from the start of the next
    /// frame's window: one frame of priming zeros at first.
    input: Vec<Vec<f32>>,
    /// Whether each 128-sample block from 448 on in the input holds an
    /// attack.
    attacks: Vec<bool>,
    /// Smoothed energy of the last 128-sample blocks, per channel.
    loudness: Vec<f32>,
    sequence: u8,
    /// Window shape of the last frame, 0 sine, 1 KBD.
    shape: u8,
    prev_thr: Vec<Vec<f32>>,
    /// Long bands that sounded like noise in the last frame, per channel.
    noisy: Vec<Vec<bool>>,
    long: Mdct,
    short: Mdct,
    psy_long: Psy,
    psy_short: Psy,
    /// Lines kept, long and short windows.
    cutoff: (usize, usize),
    mean_bits: f64,
    reservoir: f64,
    max_reservoir: f64,
    fed: u64,
    emitted: u64,
    /// HE-AAC: the SBR encoder in front of this core, and the samples it was given.
    sbr: Option<Box<SbrEncoder>>,
    sbr_fed: u64,
}

impl AacEncoder {
    /// 8 to 48 kHz, mono or stereo, `bitrate` in bits per second; rates
    /// past what a frame holds are lowered.
    pub fn new(sample_rate: u32, channels: u32, bitrate: u32) -> Result<Self, &'static str> {
        let rate_index = SAMPLE_RATES.iter().position(|&r| r == sample_rate).filter(|&i| i >= 3);
        let Some(rate_index) = rate_index else {
            return Err("AAC encodes 8, 11.025, 12, 16, 22.05, 24, 32, 44.1 or 48 kHz");
        };
        if !(1..=2).contains(&channels) {
            return Err("AAC encodes mono or stereo");
        }
        if bitrate < 8000 {
            return Err("AAC needs at least 8 kbit/s");
        }
        let channels = channels as usize;
        let frames_per_sec = sample_rate as f64 / FRAME as f64;
        // A frame may not pass the decoder's buffer.
        let bitrate = (bitrate as f64).min(CHANNEL_BITS * channels as f64 * frames_per_sec * 0.95) as u32;
        let mean_bits = bitrate as f64 / frames_per_sec;
        let full_scale = |m: usize| {
            let mut mdct = Mdct::new(m);
            let half: &[f32] = if m == 1024 { &windows().long[0] } else { &windows().short[0] };
            let window: Vec<f32> = half.iter().chain(half.iter().rev()).copied().collect();
            let sine: Vec<f32> = (0..2 * m).map(|n| (n as f32 * 997.0 / sample_rate as f32 * std::f32::consts::TAU).sin() * 32768.0).collect();
            let mut out = vec![0f32; m];
            mdct.run(&sine, &window, &mut out);
            out.iter().map(|v| (v * MDCT_SCALE).powi(2)).sum::<f32>()
        };
        let long_edges: Vec<usize> = swb_long(rate_index).iter().map(|&e| e as usize).collect();
        let short_edges: Vec<usize> = swb_short(rate_index).iter().map(|&e| e as usize).collect();
        let nyquist = sample_rate as f32 / 2.0;
        let cutoff = cutoff_hz(bitrate / channels as u32).min(nyquist);
        Ok(Self {
            channels,
            sample_rate,
            rate_index,
            bitrate,
            tns: true,
            noise_from: pns::start_hz(bitrate / channels as u32).filter(|&hz| hz < cutoff),
            input: vec![vec![0.0; FRAME]; channels],
            attacks: Vec::new(),
            loudness: vec![0.0; channels],
            sequence: ONLY_LONG,
            shape: KBD,
            prev_thr: vec![Vec::new(); channels],
            noisy: vec![Vec::new(); channels],
            long: Mdct::new(1024),
            short: Mdct::new(128),
            psy_long: Psy::new(&long_edges, nyquist / 1024.0, full_scale(1024)),
            psy_short: Psy::new(&short_edges, nyquist / 128.0, full_scale(128)),
            cutoff: ((cutoff / nyquist * 1024.0) as usize, (cutoff / nyquist * 128.0) as usize),
            mean_bits,
            // Half full, as the rate control keeps it.
            reservoir: (CHANNEL_BITS * channels as f64 - mean_bits).max(0.0) * 0.5,
            max_reservoir: (CHANNEL_BITS * channels as f64 - mean_bits).max(0.0),
            fed: 0,
            emitted: 0,
            sbr: None,
            sbr_fed: 0,
        })
    }

    /// HE-AAC at output rate `sample_rate` (32, 44.1 or 48 kHz): an AAC-LC core at half the rate
    /// with spectral band replication; with `ps` a stereo input is coded as HE-AAC v2, a mono
    /// core with parametric stereo.
    pub fn new_he(sample_rate: u32, channels: u32, bitrate: u32, ps: bool) -> Result<Self, &'static str> {
        if !matches!(sample_rate, 32_000 | 44_100 | 48_000) {
            return Err("HE-AAC encodes 32, 44.1 or 48 kHz");
        }
        if !(1..=2).contains(&channels) {
            return Err("HE-AAC encodes mono or stereo");
        }
        if ps && channels != 2 {
            return Err("HE-AAC v2 encodes stereo");
        }
        let sbr = SbrEncoder::new(sample_rate, channels as usize, bitrate, ps);
        let mut core = Self::new(sample_rate / 2, sbr.core_channels() as u32, bitrate)?;
        // The core codes up to the crossover, SBR the rest.
        let nyquist = sample_rate as f32 / 4.0;
        let cutoff = sbr.crossover_hz().min(nyquist);
        core.cutoff = ((cutoff / nyquist * 1024.0).round() as usize, (cutoff / nyquist * 128.0).round() as usize);
        core.noise_from = core.noise_from.filter(|&hz| hz < cutoff);
        core.sbr = Some(Box::new(sbr));
        Ok(core)
    }

    /// Samples per channel and frame at the output rate.
    pub fn frame_len(&self) -> u32 {
        if self.sbr.is_some() { 2 * FRAME as u32 } else { FRAME as u32 }
    }

    /// Samples the decoded stream starts late by, at the output rate.
    pub fn delay(&self) -> u32 {
        if self.sbr.is_some() { HE_DELAY } else { DELAY }
    }

    /// Bits per second, as lowered to what frames hold.
    pub fn bitrate(&self) -> u32 {
        self.bitrate
    }

    /// The AudioSpecificConfig: AAC-LC, the rate's index, the channels. HE-AAC is signalled
    /// explicitly, as object type 5 (29 with parametric stereo) with the output rate, then the
    /// AAC-LC core.
    pub fn config(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        if let Some(sbr) = &self.sbr {
            w.put(if sbr.has_ps() { AOT_PS } else { AOT_SBR }, 5);
            w.put(self.rate_index as u32, 4);
            w.put(self.channels as u32, 4);
            let output = SAMPLE_RATES.iter().position(|&r| r == 2 * self.sample_rate).unwrap_or(3);
            w.put(output as u32, 4);
        }
        w.put(AOT_LC, 5);
        if self.sbr.is_none() {
            w.put(self.rate_index as u32, 4);
            w.put(self.channels as u32, 4);
        }
        // GASpecificConfig: 1024-sample frames, no core coder delay, no extension.
        w.put(0, 3);
        w.finish()
    }

    /// Encodes interleaved samples in -1..1 and appends finished frames.
    pub fn encode(&mut self, pcm: &[f32], out: &mut Vec<Vec<u8>>) {
        if let Some(sbr) = &mut self.sbr {
            let mut core = Vec::with_capacity(pcm.len() / 2 + 64);
            sbr.feed(pcm, &mut core);
            self.sbr_fed += (pcm.len() / sbr.input_channels()) as u64;
            self.push(&core, out);
        } else {
            self.push(pcm, out);
        }
    }

    fn push(&mut self, pcm: &[f32], out: &mut Vec<Vec<u8>>) {
        for frame in pcm.chunks_exact(self.channels) {
            for (input, &s) in self.input.iter_mut().zip(frame) {
                input.push(s * 32768.0);
            }
        }
        self.fed += (pcm.len() / self.channels) as u64;
        while self.input[0].len() >= 3 * FRAME {
            let ext = self.sbr.as_mut().map(|s| s.frame());
            out.push(self.frame(ext));
        }
    }

    /// Encodes the rest, padded with silence, so the decoded stream holds
    /// every sample after the delay.
    pub fn flush(&mut self, out: &mut Vec<Vec<u8>>) {
        if let Some(sbr) = &self.sbr {
            let needed = (self.sbr_fed + HE_DELAY as u64).div_ceil(2 * FRAME as u64);
            let silence = vec![0f32; 64 * sbr.input_channels()];
            while self.emitted < needed {
                let fed = self.sbr_fed;
                self.encode(&silence, out);
                self.sbr_fed = fed;
            }
            return;
        }
        let needed = (self.fed + DELAY as u64).div_ceil(FRAME as u64);
        while self.emitted < needed {
            for input in &mut self.input {
                input.resize(3 * FRAME, 0.0);
            }
            out.push(self.frame(None));
        }
    }

    /// Finds attacks in the 128-sample blocks up to 2624 of the input,
    /// after a first difference.
    fn find_attacks(&mut self) {
        while self.attacks.len() < 17 {
            let start = 448 + 128 * self.attacks.len();
            let mut found = false;
            for (input, loudness) in self.input.iter().zip(&mut self.loudness) {
                let energy: f32 = (start..start + 128).map(|n| (input[n] - input[n - 1]).powi(2)).sum();
                if energy > ATTACK_RATIO * *loudness && energy > 128.0 * 400.0 {
                    found = true;
                }
                *loudness = 0.7 * *loudness + 0.3 * energy;
            }
            self.attacks.push(found);
        }
    }

    /// One raw data block; `ext` is the SBR payload to add in a fill element.
    fn frame(&mut self, ext: Option<Bits>) -> Vec<u8> {
        // Short windows sit at 448..1600 of the 2048 a frame covers, the
        // next frame's at 1472..2624.
        self.find_attacks();
        let now = self.attacks[..9].iter().any(|&a| a);
        let next = self.attacks[8..17].iter().any(|&a| a);
        self.attacks.drain(..8);
        let short_before = matches!(self.sequence, LONG_START | EIGHT_SHORT);
        self.sequence = match (short_before, now || next) {
            (true, true) => EIGHT_SHORT,
            (true, false) => LONG_STOP,
            (false, _) if next => LONG_START,
            _ => ONLY_LONG,
        };
        let short = self.sequence == EIGHT_SHORT;

        // Transform and mask each channel.
        let bands_long = self.psy_long.bands();
        let bands_short = self.psy_short.bands();
        let mut specs = vec![[0f32; 1024]; self.channels];
        let mut thrs = Vec::with_capacity(self.channels);
        let mut shaping = Vec::with_capacity(self.channels);
        // KBD windows throughout: their stop band is deeper than the sine's.
        let (prev_shape, shape) = (self.shape, KBD);
        self.shape = shape;
        for c in 0..self.channels {
            let input = &self.input[c];
            let spec = &mut specs[c];
            if short {
                let short_half = &windows().short[shape as usize];
                let first: Vec<f32> = windows().short[prev_shape as usize].iter().chain(short_half.iter().rev()).copied().collect();
                let window: Vec<f32> = short_half.iter().chain(short_half.iter().rev()).copied().collect();
                for w in 0..8 {
                    let at = 448 + 128 * w;
                    self.short.run(&input[at..at + 256], if w == 0 { &first } else { &window }, &mut spec[w * 128..w * 128 + 128]);
                    spec[w * 128 + self.cutoff.1..w * 128 + 128].fill(0.0);
                }
            } else {
                let window = long_window(self.sequence, prev_shape, shape);
                self.long.run(&input[..2048], &window, spec);
                spec[self.cutoff.0..].fill(0.0);
            }
            if MDCT_SCALE != 1.0 {
                spec.iter_mut().for_each(|v| *v *= MDCT_SCALE);
            }
            let mut thr;
            if short {
                thr = vec![0f32; 8 * bands_short];
                let mut energy = vec![0f32; bands_short];
                for w in 0..8 {
                    self.psy_short.analyze(&spec[w * 128..w * 128 + 128], &mut energy, &mut thr[w * bands_short..(w + 1) * bands_short]);
                }
                self.prev_thr[c].clear();
            } else {
                thr = vec![0f32; bands_long];
                let mut energy = vec![0f32; bands_long];
                self.psy_long.analyze(spec, &mut energy, &mut thr);
                // Pre-echo: the threshold may not jump far over the last frame's.
                let raw = thr.clone();
                if self.prev_thr[c].len() == bands_long {
                    for (t, &p) in thr.iter_mut().zip(&self.prev_thr[c]) {
                        *t = t.min(2.0 * p.max(1e-3));
                    }
                }
                self.prev_thr[c] = raw;
            }
            shaping.push(if self.tns {
                let (swb, keep) = if short { (swb_short(self.rate_index), self.cutoff.1) } else { (swb_long(self.rate_index), self.cutoff.0) };
                let uneven: Vec<bool> =
                    if short { (0..8).map(|w| tns::uneven(&input[448 + 128 * w..704 + 128 * w], 8)).collect() } else { vec![tns::uneven(&input[..2048], 16)] };
                tns::analyze(spec, &uneven, short, swb, self.rate_index, self.sample_rate, keep)
            } else {
                TnsCode::none(short)
            });
            thrs.push(thr);
        }

        let layout = Layout {
            short,
            swb: if short { swb_short(self.rate_index) } else { swb_long(self.rate_index) },
            groups: if short { group(&specs) } else { vec![1] },
        };
        let bands = layout.bands();
        let groups = layout.groups.len();

        // Noise substitution in long windows only.
        let noise: Vec<Vec<Option<i32>>> = (0..self.channels)
            .map(|c| match self.noise_from {
                Some(hz) if !short => {
                    let line = (hz / (self.sample_rate as f32 / 2.0) * 1024.0) as usize;
                    pns::choose(&layout, &specs[c], &thrs[c], line, &mut self.noisy[c])
                }
                _ => {
                    self.noisy[c].clear();
                    vec![None; groups * bands]
                }
            })
            .collect();

        // M/S per band where it needs fewer bits; noise bands stay apart.
        let mut ms = vec![false; groups * bands];
        if self.channels == 2 {
            let starts = layout.group_starts();
            let (left, right) = specs.split_at_mut(1);
            let (l, r) = (&mut left[0], &mut right[0]);
            let (thr_l, thr_r) = (thrs[0].clone(), thrs[1].clone());
            for g in 0..groups {
                for b in 0..bands {
                    if noise[0][g * bands + b].is_some() || noise[1][g * bands + b].is_some() {
                        continue;
                    }
                    let windows = starts[g]..starts[g] + layout.groups[g];
                    let mut lr = 0f32;
                    let mut mid_side = 0f32;
                    for w in windows.clone() {
                        let (lo, hi) = layout.lines(w, b);
                        let (mut el, mut er, mut em, mut es) = (0f32, 0f32, 0f32, 0f32);
                        for k in lo..hi {
                            el += l[k] * l[k];
                            er += r[k] * r[k];
                            em += (l[k] + r[k]).powi(2) * 0.25;
                            es += (l[k] - r[k]).powi(2) * 0.25;
                        }
                        let (tl, tr) = (thr_l[w * bands + b].max(1e-9), thr_r[w * bands + b].max(1e-9));
                        let tm = tl.min(tr) * 0.5;
                        let pe = |e: f32, t: f32| (e / t).max(1.0).log2();
                        lr += pe(el, tl) + pe(er, tr);
                        mid_side += pe(em, tm) + pe(es, tm);
                    }
                    if mid_side < lr {
                        ms[g * bands + b] = true;
                        for w in windows {
                            let (lo, hi) = layout.lines(w, b);
                            for k in lo..hi {
                                let (a, z) = (l[k], r[k]);
                                l[k] = (a + z) * 0.5;
                                r[k] = (a - z) * 0.5;
                            }
                            let i = w * bands + b;
                            let t = thrs[0][i].min(thrs[1][i]) * 0.5;
                            thrs[0][i] = t;
                            thrs[1][i] = t;
                        }
                    }
                }
            }
        }

        let quiet = if short { self.psy_short.quiet() } else { self.psy_long.quiet() };
        let targets: Vec<Target> = (0..self.channels).map(|c| Target::new(&layout, &specs[c], &thrs[c], quiet)).collect();

        // Bits for this frame from the reservoir: back towards half full,
        // and a good part of it for short blocks.
        let available = (self.mean_bits + self.reservoir).min(CHANNEL_BITS * self.channels as f64);
        let mut want = self.mean_bits + 0.3 * (self.reservoir - 0.5 * self.max_reservoir);
        if short {
            want += 0.25 * self.reservoir;
        }
        // The fill element with the SBR data: its type, the count and the payload in bytes.
        let ext_bytes = ext.as_ref().map_or(0, |e| (4 + sbr::total(e) as usize).div_ceil(8));
        let ext_bits = if ext.is_some() { 3 + 4 + if ext_bytes >= 15 { 8 } else { 0 } + 8 * ext_bytes } else { 0 };
        let target = (want.min(available).max(self.mean_bits * 0.5) - ext_bits as f64).max(0.0).floor() as u32;

        let fixed = 3 + 4 + 3 + if self.channels == 2 { 1 + 2 } else { 0 } + if short { 15 } else { 11 };
        let try_offset = |offset: i32| -> (u32, Vec<Coded>, Vec<Plan>, usize, u8) {
            let coded: Vec<Coded> = (0..self.channels).map(|c| quantize(&layout, &specs[c], &targets[c], offset, &noise[c])).collect();
            let max_sfb = coded.iter().map(|c| c.used).max().unwrap_or(0);
            let plans: Vec<Plan> = coded.iter().map(|c| plan(&layout, c, max_sfb)).collect();
            let mut bits = fixed;
            let mut ms_mode = 0;
            if self.channels == 2 {
                let flags: Vec<bool> = (0..groups).flat_map(|g| (0..max_sfb).map(move |b| (g, b))).map(|(g, b)| ms[g * bands + b]).collect();
                ms_mode = if flags.iter().all(|&f| !f) { 0 } else if flags.iter().all(|&f| f) { 2 } else { 1 };
                if ms_mode == 1 {
                    bits += flags.len() as u32;
                }
            }
            // Global gain, then pulse, TNS and gain control flags.
            bits += plans.iter().zip(&shaping).map(|(p, t)| p.bits + 8 + 3 + t.bits()).sum::<u32>();
            (bits, coded, plans, max_sfb, ms_mode)
        };
        let mut lo = OFFSET_MIN;
        let mut hi = OFFSET_MAX;
        let mut best = try_offset(lo);
        if best.0 > target {
            best = try_offset(hi);
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                let attempt = try_offset(mid);
                if attempt.0 <= target {
                    hi = mid;
                    best = attempt;
                } else {
                    lo = mid;
                }
            }
        }
        let (bits, coded, plans, max_sfb, ms_mode) = best;

        // The bits.
        let mut w = BitWriter::new();
        let sequence = self.sequence;
        let info = |w: &mut BitWriter| {
            w.put(0, 1);
            w.put(sequence as u32, 2);
            w.put(shape as u32, 1);
            if short {
                w.put(max_sfb as u32, 4);
                let mut grouping = 0u32;
                let mut window = 0;
                for &len in &layout.groups {
                    for i in 0..len {
                        if window > 0 {
                            grouping = grouping << 1 | (i > 0) as u32;
                        }
                        window += 1;
                    }
                }
                w.put(grouping, 7);
            } else {
                w.put(max_sfb as u32, 6);
                // No prediction.
                w.put(0, 1);
            }
        };
        if self.channels == 1 {
            w.put(0, 3 + 4);
            write_channel(&mut w, &layout, &coded[0], &plans[0], &shaping[0], max_sfb, Some(&info));
        } else {
            w.put(1, 3);
            w.put(0, 4);
            // Common window.
            w.put(1, 1);
            info(&mut w);
            w.put(ms_mode as u32, 2);
            if ms_mode == 1 {
                for g in 0..groups {
                    for b in 0..max_sfb {
                        w.bit(ms[g * bands + b]);
                    }
                }
            }
            for c in 0..2 {
                write_channel(&mut w, &layout, &coded[c], &plans[c], &shaping[c], max_sfb, None);
            }
        }
        debug_assert_eq!(w.len() as u32 + 3, bits, "counted bits");
        if let Some(ext) = ext {
            // A fill element holds 269 bytes at most.
            debug_assert!(ext_bytes <= 269);
            w.put(6, 3);
            if ext_bytes >= 15 {
                w.put(15, 4);
                w.put(ext_bytes as u32 - 14, 8);
            } else {
                w.put(ext_bytes as u32, 4);
            }
            // EXT_SBR_DATA.
            w.put(13, 4);
            sbr::put(&mut w, &ext);
            w.zeros((8 * ext_bytes - 4 - sbr::total(&ext) as usize) as u64);
        }

        // ID_END. Bits the reservoir can't keep are not spent: easy
        // stretches come out smaller.
        w.put(7, 3);
        let data = w.finish();
        self.reservoir = (self.reservoir + self.mean_bits - (data.len() * 8) as f64).min(self.max_reservoir);

        for input in &mut self.input {
            input.drain(..FRAME);
        }
        self.emitted += 1;
        data
    }
}

/// The window of a long block in `sequence`: it rises with the last
/// frame's shape and falls with this one's.
fn long_window(sequence: u8, prev_shape: u8, shape: u8) -> Vec<f32> {
    let w = windows();
    let mut window = vec![0f32; 2048];
    if sequence == LONG_STOP {
        window[448..576].copy_from_slice(&w.short[prev_shape as usize]);
        window[576..1024].fill(1.0);
    } else {
        window[..1024].copy_from_slice(&w.long[prev_shape as usize]);
    }
    if sequence == LONG_START {
        window[1024..1472].fill(1.0);
        for (v, &x) in window[1472..1600].iter_mut().zip(w.short[shape as usize].iter().rev()) {
            *v = x;
        }
    } else {
        for (v, &x) in window[1024..].iter_mut().zip(w.long[shape as usize].iter().rev()) {
            *v = x;
        }
    }
    window
}

/// Groups of neighbouring short windows of about the same energy.
fn group(specs: &[[f32; 1024]]) -> Vec<usize> {
    let energy: Vec<f32> =
        (0..8).map(|w| specs.iter().map(|s| s[w * 128..w * 128 + 128].iter().map(|v| v * v).sum::<f32>()).sum::<f32>() + 1.0).collect();
    let mut groups = vec![1];
    let mut first = energy[0];
    for &e in &energy[1..] {
        if e > first * 4.0 || e * 4.0 < first {
            groups.push(1);
            first = e;
        } else {
            *groups.last_mut().unwrap() += 1;
        }
    }
    groups
}

/// The highest frequency kept at `bitrate` bits per second per channel.
fn cutoff_hz(bitrate: u32) -> f32 {
    const CUTOFFS: [(u32, f32); 8] = [
        (12_000, 5_000.0),
        (16_000, 6_500.0),
        (24_000, 9_000.0),
        (32_000, 11_500.0),
        (48_000, 14_500.0),
        (64_000, 16_500.0),
        (80_000, 18_000.0),
        (96_000, 19_000.0),
    ];
    CUTOFFS.iter().find(|&&(top, _)| bitrate <= top).map_or(20_000.0, |&(_, hz)| hz)
}

#[cfg(test)]
mod tests;
