//! MPEG-1, MPEG-2 and MPEG-2.5 Layer III encoder (ISO/IEC 11172-3 and
//! 13818-3), constant bit rate: the hybrid filterbank with long and short
//! blocks switched on transients, the masking model the AAC encoder uses,
//! one offset over all bands searched to fit the bits a granule gets from
//! the bit reservoir, mid/side stereo per frame, and Huffman coding with
//! the decoder's tables. No intensity stereo, no scale factor sharing.

mod filterbank;
mod quantize;

use std::collections::VecDeque;

use super::tables::{BITRATES, SAMPLE_RATES, SFB_LONG, SFB_SHORT};
use crate::bit_writer::BitWriter;
use crate::psy::Psy;
use filterbank::{Hybrid, Polyphase, SHORT};
use quantize::{bands, quantize, write_main, write_side, Band, Coded, Target};

/// Samples the decoded stream starts late by.
pub(crate) const DELAY: u32 = 1057;
const GRANULE: usize = 576;
const NORMAL: u8 = 0;
const START: u8 = 1;
const STOP: u8 = 3;
/// Input kept before a granule, and needed after its start, for the
/// attack detection: short windows reach from 640 before a granule to 128
/// into it, the next granule's from 64 before to 704 after.
const HISTORY: usize = 640;
const LOOKAHEAD: usize = 704;
const BLOCK: usize = 192;
/// A block this much louder than the ones before is an attack.
const ATTACK_RATIO: f32 = 10.0;
/// Range of the offset the rate control searches, in quarter steps.
const OFFSET_MIN: i32 = -30;
const OFFSET_MAX: i32 = 160;
/// Largest part2_3_length.
const PART_BITS: u32 = 4095;

/// One granule, transformed and masked.
struct Granule {
    block_type: u8,
    /// Per channel: lines in coded order, allowed noise per band.
    spec: Vec<[f32; 576]>,
    thr: Vec<Vec<f32>>,
}

/// A frame whose main data area may still take later frames' bits.
struct Pending {
    data: Vec<u8>,
    /// Where the main data area starts in `data`, and its address.
    main_at: usize,
    main_start: u64,
}

/// Encodes interleaved PCM to Layer III frames.
pub(crate) struct Mp3Encoder {
    channels: usize,
    sr_index: usize,
    lsf: bool,
    bitrate_index: u32,
    kbps: u32,
    /// Input per channel from `HISTORY` before the next granule.
    input: Vec<Vec<f32>>,
    /// Whether each 192-sample block from `HISTORY` before the next
    /// granule holds an attack.
    attacks: Vec<bool>,
    loudness: Vec<f32>,
    block_type: u8,
    polyphase: Vec<Polyphase>,
    hybrid: Vec<Hybrid>,
    psy_long: Psy,
    psy_short: Psy,
    prev_thr: Vec<Vec<f32>>,
    /// Lines kept, long and short blocks.
    cutoff: (usize, usize),
    padding: u64,
    pending: VecDeque<Pending>,
    /// Address of the next main data byte, and of the next frame's area.
    write_pos: u64,
    next_area: u64,
    fed: u64,
    granules: u64,
}

impl Mp3Encoder {
    /// 8 to 48 kHz, mono or stereo, `bitrate` in bits per second: the
    /// nearest Layer III rate at or below it is used, within 32 to 320
    /// kbit/s (MPEG-1) or 8 to 160 (lower rates).
    pub fn new(sample_rate: u32, channels: u32, bitrate: u32) -> Result<Self, &'static str> {
        let Some(sr_index) = SAMPLE_RATES.iter().position(|&r| r == sample_rate) else {
            return Err("MP3 encodes 8, 11.025, 12, 16, 22.05, 24, 32, 44.1 or 48 kHz");
        };
        if !(1..=2).contains(&channels) {
            return Err("MP3 encodes mono or stereo");
        }
        if bitrate < 8000 {
            return Err("MP3 needs at least 8 kbit/s");
        }
        let lsf = sr_index >= 3;
        let table = &BITRATES[lsf as usize][2];
        let bitrate_index = (1..15).rev().find(|&i| table[i] as u32 * 1000 <= bitrate).unwrap_or(1);
        let kbps = table[bitrate_index] as u32;
        let channels = channels as usize;
        let long_edges: Vec<usize> = SFB_LONG[sr_index].iter().map(|&e| e as usize).collect();
        let short_edges: Vec<usize> = SFB_SHORT[sr_index].iter().map(|&e| e as usize).collect();
        let nyquist = sample_rate as f32 / 2.0;
        let cutoff = cutoff_hz(kbps * 1000 / channels as u32).min(nyquist);
        Ok(Self {
            channels,
            sr_index,
            lsf,
            bitrate_index: bitrate_index as u32,
            kbps,
            input: vec![vec![0.0; HISTORY]; channels],
            attacks: Vec::new(),
            loudness: vec![0.0; channels],
            block_type: NORMAL,
            polyphase: (0..channels).map(|_| Polyphase::new()).collect(),
            hybrid: (0..channels).map(|_| Hybrid::new()).collect(),
            psy_long: Psy::new(&long_edges, nyquist / 576.0, full_scale(sr_index, false)),
            psy_short: Psy::new(&short_edges, nyquist / 192.0, full_scale(sr_index, true)),
            prev_thr: vec![Vec::new(); channels],
            cutoff: ((cutoff / nyquist * 576.0) as usize, (cutoff / nyquist * 192.0) as usize),
            padding: 0,
            pending: VecDeque::new(),
            write_pos: 0,
            next_area: 0,
            fed: 0,
            granules: 0,
        })
    }

    /// Bits per second.
    pub fn bitrate(&self) -> u32 {
        self.kbps * 1000
    }

    /// Samples per channel in a frame.
    pub fn frame_samples(&self) -> usize {
        if self.lsf { GRANULE } else { 2 * GRANULE }
    }

    /// Encodes interleaved samples in -1..1 and appends finished frames.
    pub fn encode(&mut self, pcm: &[f32], out: &mut Vec<Vec<u8>>) {
        for frame in pcm.chunks_exact(self.channels) {
            for (input, &s) in self.input.iter_mut().zip(frame) {
                input.push(s);
            }
        }
        self.fed += (pcm.len() / self.channels) as u64;
        while self.input[0].len() >= HISTORY + LOOKAHEAD + self.frame_samples() - GRANULE {
            self.frame(out);
        }
    }

    /// Encodes the rest, padded with silence, so the decoded stream holds
    /// every sample after the delay, and hands out every frame.
    pub fn flush(&mut self, out: &mut Vec<Vec<u8>>) {
        let needed = (self.fed + DELAY as u64).div_ceil(GRANULE as u64);
        while self.granules < needed {
            let len = HISTORY + LOOKAHEAD + self.frame_samples() - GRANULE;
            for input in &mut self.input {
                if input.len() < len {
                    input.resize(len, 0.0);
                }
            }
            self.frame(out);
        }
        while let Some(p) = self.pending.pop_front() {
            out.push(p.data);
        }
    }

    /// Finds attacks in the blocks up to `LOOKAHEAD` after the next
    /// granule's start, after a first difference.
    fn find_attacks(&mut self) {
        while self.attacks.len() < (HISTORY + LOOKAHEAD) / BLOCK {
            let start = BLOCK * self.attacks.len();
            let mut found = false;
            for (input, loudness) in self.input.iter().zip(&mut self.loudness) {
                let energy: f32 = (start.max(1)..start + BLOCK).map(|n| (input[n] - input[n - 1]).powi(2)).sum();
                if energy > ATTACK_RATIO * *loudness && energy > BLOCK as f32 * 4e-7 {
                    found = true;
                }
                *loudness = 0.7 * *loudness + 0.3 * energy;
            }
            self.attacks.push(found);
        }
    }

    /// Transforms and masks the next granule.
    fn granule(&mut self) -> Granule {
        self.find_attacks();
        let now = self.attacks[..4].iter().any(|&a| a);
        let next = self.attacks[3..7].iter().any(|&a| a);
        self.attacks.drain(..3);
        let short_before = matches!(self.block_type, START | SHORT);
        self.block_type = match (short_before, now || next) {
            (true, true) => SHORT,
            (true, false) => STOP,
            (false, _) if next => START,
            _ => NORMAL,
        };
        let short = self.block_type == SHORT;
        let layout = bands(short, self.sr_index);
        let ss = &SFB_SHORT[self.sr_index];
        let mut spec = vec![[0f32; 576]; self.channels];
        let mut thrs = Vec::with_capacity(self.channels);
        for c in 0..self.channels {
            let mut slots = [[0f32; 32]; 18];
            for (t, slot) in slots.iter_mut().enumerate() {
                let at = HISTORY + 32 * t;
                self.polyphase[c].run(&self.input[c][at..at + 32], slot);
            }
            let lines = &mut spec[c];
            self.hybrid[c].run(&slots, self.block_type, self.sr_index, lines);
            let mut thr;
            if short {
                for b in &layout {
                    let first = ss[b.sfb] as usize;
                    for (j, v) in lines[b.start..b.end].iter_mut().enumerate() {
                        if first + j >= self.cutoff.1 {
                            *v = 0.0;
                        }
                    }
                }
                thr = vec![0f32; layout.len()];
                let mut energy = [0f32; 13];
                let mut band_thr = [0f32; 13];
                for w in 0..3 {
                    let mut window = [0f32; 192];
                    for b in layout.iter().filter(|b| b.win == w) {
                        let first = ss[b.sfb] as usize;
                        window[first..first + b.end - b.start].copy_from_slice(&lines[b.start..b.end]);
                    }
                    self.psy_short.analyze(&window, &mut energy, &mut band_thr);
                    for sfb in 0..13 {
                        thr[sfb * 3 + w] = band_thr[sfb];
                    }
                }
                self.prev_thr[c].clear();
            } else {
                lines[self.cutoff.0..].fill(0.0);
                thr = vec![0f32; 22];
                let mut energy = [0f32; 22];
                self.psy_long.analyze(lines, &mut energy, &mut thr);
                // Pre-echo: the threshold may not jump far over the last granule's.
                let raw = thr.clone();
                if self.prev_thr[c].len() == 22 {
                    for (t, &p) in thr.iter_mut().zip(&self.prev_thr[c]) {
                        *t = t.min(2.0 * p.max(1e-12));
                    }
                }
                self.prev_thr[c] = raw;
            }
            thrs.push(thr);
        }
        for input in &mut self.input {
            input.drain(..GRANULE);
        }
        self.granules += 1;
        Granule { block_type: self.block_type, spec, thr: thrs }
    }

    fn frame(&mut self, out: &mut Vec<Vec<u8>>) {
        let ngr = if self.lsf { 1 } else { 2 };
        let mut granules: Vec<Granule> = (0..ngr).map(|_| self.granule()).collect();
        let layouts: Vec<Vec<Band>> = granules.iter().map(|g| bands(g.block_type == SHORT, self.sr_index)).collect();
        let ms = self.channels == 2 && mid_side_pays(&granules, &layouts);
        if ms {
            for g in &mut granules {
                let (left, right) = g.spec.split_at_mut(1);
                for (l, r) in left[0].iter_mut().zip(right[0].iter_mut()) {
                    let (a, b) = (*l, *r);
                    *l = (a + b) * std::f32::consts::FRAC_1_SQRT_2;
                    *r = (a - b) * std::f32::consts::FRAC_1_SQRT_2;
                }
                for i in 0..g.thr[0].len() {
                    let t = g.thr[0][i].min(g.thr[1][i]);
                    g.thr[0][i] = t;
                    g.thr[1][i] = t;
                }
            }
        }

        // The frame and its share of the reservoir.
        let sample_rate = SAMPLE_RATES[self.sr_index] as u64;
        let numerator = if self.lsf { 72 } else { 144 } * self.kbps as u64 * 1000;
        self.padding += numerator % sample_rate;
        let padding = self.padding >= sample_rate;
        if padding {
            self.padding -= sample_rate;
        }
        let frame_bytes = (numerator / sample_rate) as usize + padding as usize;
        let side_bytes = match (self.lsf, self.channels) {
            (false, 1) => 17,
            (false, _) => 32,
            (true, 1) => 9,
            (true, _) => 17,
        };
        let main_bytes = frame_bytes - 4 - side_bytes;
        let max_back: u64 = if self.lsf { 255 } else { 511 };
        let area = self.next_area;
        self.next_area += main_bytes as u64;
        let pos = self.write_pos.max(area.saturating_sub(max_back));
        let reservoir = ((area - pos) * 8) as f64;
        let mean = (main_bytes * 8) as f64;
        let available = (self.next_area - pos) * 8;
        let mut want = mean + 0.3 * (reservoir - 0.5 * (max_back * 8) as f64);
        if granules.iter().any(|g| g.block_type == SHORT) {
            want += 0.25 * reservoir;
        }
        let target = want.min(available as f64).max(mean * 0.5) as u64;

        let mut coded: Vec<Vec<Coded>> = Vec::with_capacity(ngr);
        let mut used = 0u64;
        for (gr, g) in granules.iter().enumerate() {
            let layout = &layouts[gr];
            let short = g.block_type == SHORT;
            let quiet = if short { self.psy_short.quiet() } else { self.psy_long.quiet() };
            let quiet: Vec<f32> = layout.iter().map(|b| quiet[b.sfb]).collect();
            let targets: Vec<Target> = (0..self.channels).map(|c| Target::new(layout, &g.spec[c], &g.thr[c], &quiet)).collect();
            let budget = (target.saturating_sub(used) / (ngr - gr) as u64).min(available - used);
            let attempt = |offset: i32| -> (Vec<Coded>, bool) {
                let c: Vec<Coded> =
                    (0..self.channels).map(|c| quantize(layout, &g.spec[c], &targets[c], offset, g.block_type, self.lsf, self.sr_index)).collect();
                let fits = c.iter().map(|c| c.bits() as u64).sum::<u64>() <= budget && c.iter().all(|c| c.bits() <= PART_BITS);
                (c, fits)
            };
            let (mut best, fits) = attempt(OFFSET_MIN);
            if !fits {
                let (mut lo, mut hi) = (OFFSET_MIN, OFFSET_MAX);
                let (top, fits) = attempt(hi);
                best = if fits { top } else { (0..self.channels).map(|_| Coded::silent(layout.len())).collect() };
                while hi - lo > 1 {
                    let mid = (lo + hi) / 2;
                    let (c, fits) = attempt(mid);
                    if fits {
                        hi = mid;
                        best = c;
                    } else {
                        lo = mid;
                    }
                }
            }
            used += best.iter().map(|c| c.bits() as u64).sum::<u64>();
            coded.push(best);
        }

        // Main data, then side information and header.
        let mut main = BitWriter::new();
        for (gr, g) in granules.iter().enumerate() {
            for c in &coded[gr] {
                write_main(&mut main, c, &layouts[gr], g.block_type, self.lsf, self.sr_index);
            }
        }
        let main = main.finish();
        let mut side = BitWriter::new();
        side.put((area - pos) as u32, if self.lsf { 8 } else { 9 });
        side.put(0, match (self.lsf, self.channels) {
            (false, 1) => 5,
            (false, _) => 3,
            (true, 1) => 1,
            (true, _) => 2,
        });
        if !self.lsf {
            // No scale factor sharing.
            side.put(0, 4 * self.channels as u32);
        }
        for (gr, g) in granules.iter().enumerate() {
            for c in &coded[gr] {
                write_side(&mut side, c, g.block_type, self.lsf);
            }
        }
        let side = side.finish();
        debug_assert_eq!(side.len(), side_bytes);
        let version = match self.sr_index {
            0..3 => 3,
            3..6 => 2,
            _ => 0,
        };
        let mode = if self.channels == 1 { 3 } else { 1 };
        let header: u32 = 0x7ff << 21
            | version << 19
            | 1 << 17
            | 1 << 16
            | self.bitrate_index << 12
            | (self.sr_index as u32 % 3) << 10
            | (padding as u32) << 9
            | mode << 6
            | (if ms { 2 } else { 0 }) << 4;
        let mut data = Vec::with_capacity(frame_bytes);
        data.extend_from_slice(&header.to_be_bytes());
        data.extend_from_slice(&side);
        data.resize(frame_bytes, 0);
        self.pending.push_back(Pending { data, main_at: 4 + side_bytes, main_start: area });

        // The main data goes where the reservoir points, into earlier
        // frames' areas first.
        let mut at = pos;
        for p in &mut self.pending {
            let len = (p.data.len() - p.main_at) as u64;
            let (start, end) = (p.main_start, p.main_start + len);
            let from = at.max(start);
            let until = end.min(pos + main.len() as u64);
            if from < until {
                let src = &main[(from - pos) as usize..(until - pos) as usize];
                let dst = p.main_at + (from - start) as usize;
                p.data[dst..dst + src.len()].copy_from_slice(src);
                at = until;
            }
        }
        debug_assert_eq!(at, pos + main.len() as u64, "main data fits");
        self.write_pos = pos + main.len() as u64;

        // Frames no later frame can write into are done.
        let settled = self.write_pos.max(self.next_area.saturating_sub(max_back));
        while let Some(p) = self.pending.front() {
            if p.main_start + (p.data.len() - p.main_at) as u64 > settled {
                break;
            }
            out.push(self.pending.pop_front().unwrap().data);
        }
    }
}

/// Whether coding mid and side takes fewer bits than left and right, from
/// the perceptual entropy of each band.
fn mid_side_pays(granules: &[Granule], layouts: &[Vec<Band>]) -> bool {
    let pe = |e: f32, t: f32, lines: usize| lines as f32 * 0.5 * (e / t.max(1e-30)).max(1.0).log2();
    let (mut lr, mut ms) = (0f32, 0f32);
    for (g, layout) in granules.iter().zip(layouts) {
        let (l, r) = (&g.spec[0], &g.spec[1]);
        for (i, b) in layout.iter().enumerate() {
            let (mut el, mut er, mut em, mut es) = (0f32, 0f32, 0f32, 0f32);
            for k in b.start..b.end {
                el += l[k] * l[k];
                er += r[k] * r[k];
                em += (l[k] + r[k]).powi(2) * 0.5;
                es += (l[k] - r[k]).powi(2) * 0.5;
            }
            let (tl, tr) = (g.thr[0][i], g.thr[1][i]);
            let tm = tl.min(tr);
            let lines = b.end - b.start;
            lr += pe(el, tl, lines) + pe(er, tr, lines);
            ms += pe(em, tm, lines) + pe(es, tm, lines);
        }
    }
    ms < lr
}

/// Energy of a full-scale sine in the lines of a granule (per window for
/// short blocks).
fn full_scale(sr_index: usize, short: bool) -> f32 {
    let rate = SAMPLE_RATES[sr_index] as f32;
    let mut polyphase = Polyphase::new();
    let mut hybrid = Hybrid::new();
    let mut lines = [0f32; 576];
    for g in 0..4 {
        let mut slots = [[0f32; 32]; 18];
        for (t, slot) in slots.iter_mut().enumerate() {
            let input: Vec<f32> =
                (0..32).map(|n| ((g * 576 + t * 32 + n) as f32 * 997.0 / rate * std::f32::consts::TAU).sin()).collect();
            polyphase.run(&input, slot);
        }
        hybrid.run(&slots, if short { SHORT } else { NORMAL }, sr_index, &mut lines);
    }
    let energy: f32 = lines.iter().map(|v| v * v).sum();
    if short { energy / 3.0 } else { energy }
}

/// The highest frequency kept at `bitrate` bits per second per channel.
fn cutoff_hz(bitrate: u32) -> f32 {
    const CUTOFFS: [(u32, f32); 7] = [
        (16_000, 5_500.0),
        (24_000, 7_500.0),
        (32_000, 10_000.0),
        (48_000, 13_000.0),
        (64_000, 15_500.0),
        (80_000, 17_000.0),
        (96_000, 18_500.0),
    ];
    CUTOFFS.iter().find(|&&(top, _)| bitrate <= top).map_or(19_500.0, |&(_, hz)| hz)
}

#[cfg(test)]
mod tests;
