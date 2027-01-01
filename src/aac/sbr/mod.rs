//! Spectral band replication, after ETSI ES 201 980 V1.2.2 (DRM), 5.6, and parametric stereo.
//!
//! The crossover handling between frames follows libxaac, Copyright (C) 2018 The Android Open
//! Source Project, Licensed under the Apache License, Version 2.0.
//!
//! Each SCE, CPE or LFE of an SBR stream owns an [`SbrElement`]. The core output of each channel
//! goes through a 32-band QMF analysis; the high band is generated from the low band and shaped by
//! the transmitted envelopes; a 64-band synthesis then gives twice the core rate. For a mono
//! element with parametric stereo the QMF signal is upmixed to two channels before synthesis.
//!
//! Time alignment: an SBR frame lags the core frame by six QMF slots. QMF slot `l` of the current
//! SBR frame is `x_low[l + HF_ADJ]`, and `x_low[HF_GEN..]` holds the analysis of the current core
//! frame. The high band of envelopes that run past the frame end is kept in `y` for the next one.

pub(crate) mod freq;
mod hf;
pub(crate) mod ps;
pub(crate) mod qmf;
pub(crate) mod syntax;
pub(crate) mod tables;
mod tables_gen;

use crate::aac::DecodeError;
use crate::aac::bits::BitReader;
use freq::FreqTables;
use ps::{Ps, PsHeaderState};
use qmf::{Analysis, Synthesis};
use syntax::{FrameData, Header};

pub(crate) type Cplx = [f32; 2];

/// QMF slots per frame.
const SLOTS: usize = 32;
/// Offset of SBR slot 0 in `x_low` and `y`.
const HF_ADJ: usize = 2;
/// Slots of low band history before the current frame.
const HF_GEN: usize = 8;
const BUF: usize = SLOTS + HF_GEN;
/// The SBR tool works on samples in 16-bit range.
const SCALE: f32 = 32768.0;

struct SbrChannel {
    analysis: Analysis,
    synthesis: Synthesis,
    x_low: Box<[[Cplx; 32]; BUF]>,
    /// Adjusted high band, same indexing as `x_low`.
    y: Box<[[Cplx; 64]; BUF]>,
    hf: hf::State,
}

impl SbrChannel {
    fn new(bands: usize) -> Self {
        Self {
            analysis: Analysis::new(),
            synthesis: Synthesis::new(bands),
            x_low: Box::new([[[0.0; 2]; 32]; BUF]),
            y: Box::new([[[0.0; 2]; 64]; BUF]),
            hf: hf::State::new(),
        }
    }

    /// Analyses one frame of core output. Bands from `kx` up stay zero, so a low band history
    /// never holds signal above the crossover in force when it was analysed (libxaac analyses
    /// only the bands below it).
    fn analyze(&mut self, input: &[f32], kx: usize) {
        self.x_low.copy_within(SLOTS.., 0);
        let mut buf = [0f32; 32];
        for (l, chunk) in input.as_chunks::<32>().0.iter().take(SLOTS).enumerate() {
            for (b, &s) in buf.iter_mut().zip(chunk) {
                *b = s * SCALE;
            }
            let row = &mut self.x_low[HF_GEN + l];
            self.analysis.run(&buf, row);
            row[kx.min(32)..].fill([0.0; 2]);
        }
    }

    /// QMF input of output slot `l`: the delayed low band below `kx`, the adjusted high band from
    /// `kx` to `end`, zero above.
    fn slot(&self, l: usize, (kx, end): (usize, usize), out: &mut [Cplx; 64]) {
        let kx = kx.min(32);
        let end = end.clamp(kx, 64);
        out[..kx].copy_from_slice(&self.x_low[l + HF_ADJ][..kx]);
        out[kx..end].copy_from_slice(&self.y[l + HF_ADJ][kx..end]);
        out[end..].fill([0.0; 2]);
    }

    fn synthesize(synthesis: &mut Synthesis, x: &[[Cplx; 64]], out: &mut [f32]) {
        let b = out.len() / SLOTS;
        for (l, o) in out.chunks_exact_mut(b).enumerate() {
            synthesis.run(&x[l], o);
            for s in o.iter_mut() {
                *s *= 1.0 / SCALE;
            }
        }
    }

    /// Moves the high band that runs past this frame to the front of `y`.
    fn end_frame(&mut self) {
        self.y.copy_within(SLOTS.., 0);
        for row in &mut self.y[BUF - SLOTS..] {
            *row = [[0.0; 2]; 64];
        }
    }
}

/// SBR state of one channel element.
pub(crate) struct SbrElement {
    pair: bool,
    /// SBR sampling rate, twice the core rate.
    rate: u32,
    /// Output bands: 64, or 32 when the output stays at the core rate.
    bands: usize,
    header: Option<Header>,
    tables: Option<FreqTables>,
    ch: Vec<SbrChannel>,
    data: Option<FrameData>,
    /// Set when the frequency tables changed and the channel state must start over.
    reset: bool,
    /// SBR range `(kx, kx + M)` of the last frame; the slots before the first envelope border of
    /// a frame still belong to it.
    prev_range: (usize, usize),
    ps_header: Option<PsHeaderState>,
    ps: Option<Box<Ps>>,
    /// Right channel synthesis for parametric stereo.
    ps_synthesis: Option<Synthesis>,
    /// An SBR payload was seen at least once, even one that could not be decoded yet (no header).
    pub seen_data: bool,
    /// PS data was seen at least once.
    pub seen_ps: bool,
}

impl SbrElement {
    /// `pair` for a CPE; `downsampled` keeps the output at the core rate; `ps` allows parametric
    /// stereo (a mono element of a mono stream).
    pub fn new(pair: bool, core_rate: u32, downsampled: bool, ps: bool) -> Self {
        let bands = if downsampled { 32 } else { 64 };
        Self {
            pair,
            rate: 2 * core_rate,
            bands,
            header: None,
            tables: None,
            ch: (0..if pair { 2 } else { 1 }).map(|_| SbrChannel::new(bands)).collect(),
            data: None,
            reset: true,
            prev_range: (32, 32),
            ps_header: ps.then(PsHeaderState::default),
            ps: None,
            ps_synthesis: None,
            seen_data: false,
            seen_ps: false,
        }
    }

    /// Output samples per channel and frame.
    pub fn frame_len(&self) -> usize {
        self.bands * SLOTS
    }

    /// Reads `sbr_extension_data` from a fill element. Malformed SBR data is dropped for the
    /// frame, so the element plays its low band only.
    pub fn parse(&mut self, br: &mut BitReader, crc: bool) -> Result<(), DecodeError> {
        self.seen_data = true;
        match self.parse_inner(br, crc) {
            Err(DecodeError::Invalid(_)) => {
                self.data = None;
                Ok(())
            }
            r => r,
        }
    }

    fn parse_inner(&mut self, br: &mut BitReader, crc: bool) -> Result<(), DecodeError> {
        self.data = None;
        if crc {
            br.read(10)?;
        }
        if br.read_bit()? {
            let h = Header::parse(br)?;
            let same = self.header.is_some_and(|old| old.same_bands(&h)) && self.tables.is_some();
            self.header = Some(h);
            if !same {
                self.tables = None;
                self.tables = Some(FreqTables::new(&h, self.rate)?);
                self.reset = true;
            }
        }
        let (Some(h), Some(ft)) = (&self.header, &self.tables) else { return Ok(()) };
        let d = syntax::parse_data(br, self.pair, h, ft, self.ps_header.as_mut())?;
        if d.ps.is_some() {
            self.seen_ps = true;
        }
        self.data = Some(d);
        Ok(())
    }

    /// Runs SBR on the core output of each channel (`inputs`, 1024 samples each) and writes
    /// `frame_len()` samples to each of `outputs`: one per channel, or two for a PS element.
    pub fn process(&mut self, inputs: &[&[f32]], outputs: &mut [Vec<f32>]) -> Result<(), DecodeError> {
        let kx = self.tables.as_ref().map_or(32, |ft| ft.kx);
        for (c, input) in self.ch.iter_mut().zip(inputs) {
            c.analyze(input, kx);
        }
        let data = self.data.take();
        let range = match (&self.tables, &self.header, &data) {
            (Some(ft), Some(h), Some(d)) => {
                let reset = std::mem::take(&mut self.reset);
                hf::process_element(&mut self.ch, d, ft, h, reset);
                (ft.kx, ft.kx + ft.m)
            }
            (Some(ft), _, _) => (ft.kx, ft.kx + ft.m),
            _ => (32, 32),
        };
        // Output slots before the first envelope border use the range of the previous frame,
        // as in libxaac (ixheaacd_sbr_dec.c).
        let prev = std::mem::replace(&mut self.prev_range, range);
        let start = |c: usize| data.as_ref().map_or(0, |d| 2 * d.ch[c].t_e[0]);
        let range_at = |c: usize, l: usize| if l < start(c) { prev } else { range };

        let mut x = vec![[[0f32; 2]; 64]; SLOTS];
        if outputs.len() == 2 && !self.pair {
            let c = &mut self.ch[0];
            for (l, row) in x.iter_mut().enumerate() {
                c.slot(l, range_at(0, l), row);
            }
            let mut right = x.clone();
            // Until the first PS data both channels carry the mono signal.
            if self.seen_ps {
                let ps = self.ps.get_or_insert_with(|| Box::new(Ps::new()));
                let lookahead = &c.x_low[SLOTS + HF_ADJ..];
                ps.process(data.as_ref().and_then(|d| d.ps.as_ref()), &mut x, lookahead, &mut right);
            }
            let bands = self.bands;
            let rs = self.ps_synthesis.get_or_insert_with(|| Synthesis::new(bands));
            let (lo, ro) = outputs.split_at_mut(1);
            SbrChannel::synthesize(&mut c.synthesis, &x, &mut lo[0]);
            SbrChannel::synthesize(rs, &right, &mut ro[0]);
            c.end_frame();
        } else {
            for (i, (c, out)) in self.ch.iter_mut().zip(outputs.iter_mut()).enumerate() {
                for (l, row) in x.iter_mut().enumerate() {
                    c.slot(l, range_at(i, l), row);
                }
                SbrChannel::synthesize(&mut c.synthesis, &x, out);
                c.end_frame();
            }
        }
        Ok(())
    }

    /// Clears all signal state, keeping the header.
    pub fn reset(&mut self) {
        let bands = self.bands;
        self.ch.iter_mut().for_each(|c| *c = SbrChannel::new(bands));
        self.data = None;
        self.reset = true;
        self.prev_range = (32, 32);
        self.ps = None;
        self.ps_synthesis = None;
    }
}
