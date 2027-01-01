//! Rate control: the quantizer of each frame.

use super::tables::AC_QLOOKUP;
use crate::RateControl;

enum Mode {
    /// The same quantizer for every inter frame, a finer one for key frames.
    Fixed(u8),
    /// A bitrate: `avg` and `max` bits per frame, corrected over `window` frames.
    /// `floor` keeps the quantizer from going finer than a quality level.
    Rate { avg: f64, max: f64, window: f64, floor: u8 },
}

pub(super) struct Rc {
    mode: Mode,
    keyint: f64,
    /// Bits times quantizer step, per frame type: what the content costs.
    key_c: f64,
    inter_c: f64,
    seen_inter: bool,
    /// Bits spent beyond the budget so far.
    debt: f64,
    last_q: u8,
    target: f64,
}

/// The quantizer index whose step is at least `step`.
fn qindex_for(step: f64) -> u8 {
    AC_QLOOKUP.iter().position(|&q| q as f64 >= step).unwrap_or(255).clamp(1, 255) as u8
}

impl Rc {
    pub fn new((rate, buffer_ms): (RateControl, u32), fps: f64, keyint: u32, pixels: f64) -> Self {
        let per_frame = |kbps: u32| kbps as f64 * 1000.0 / fps;
        let window = (buffer_ms.max(500) as f64 / 1000.0 * fps).max(4.0);
        let mode = match rate {
            RateControl::Cbr { kbps } => Mode::Rate { avg: per_frame(kbps), max: f64::MAX, window, floor: 1 },
            RateControl::Vbr { kbps, max_kbps } => Mode::Rate {
                avg: per_frame(kbps),
                max: per_frame(max_kbps.max(kbps)),
                window: window * 4.0,
                floor: 1,
            },
            RateControl::TargetQuality { cq, kbps, max_kbps } => Mode::Rate {
                avg: per_frame(kbps),
                max: per_frame(max_kbps.max(kbps)),
                window: window * 4.0,
                floor: cq.max(1),
            },
            // Quality 100 is the finest quantizer, 1 the coarsest.
            RateControl::Quality(q) => Mode::Fixed((255 * (100 - q.clamp(1, 100) as u32) / 100).max(1) as u8),
            RateControl::ConstantQp(q) => Mode::Fixed(q.max(1)),
            RateControl::Lossless => Mode::Fixed(1),
        };
        Self {
            mode,
            keyint: keyint.max(1) as f64,
            key_c: pixels * 12.0,
            inter_c: pixels * 2.0,
            seen_inter: false,
            debt: 0.0,
            last_q: 0,
            target: 0.0,
        }
    }

    /// Whether the quantizer follows a bitrate.
    pub fn is_rate(&self) -> bool {
        matches!(self.mode, Mode::Rate { .. })
    }

    /// The quantizer index of the next frame.
    pub fn pick(&mut self, key: bool) -> u8 {
        let (avg, max, window, floor) = match self.mode {
            Mode::Fixed(q) => {
                return if key { q - q / 8 } else { q }.max(1);
            }
            Mode::Rate { avg, max, window, floor } => (avg, max, window, floor),
        };
        let target = if key {
            let boost = (self.keyint / 4.0).clamp(2.0, 8.0);
            (avg * boost - self.debt.max(0.0) / 2.0).clamp(avg, (avg * window / 2.0).max(avg))
        } else {
            (avg - self.debt / window).clamp(avg * 0.3, (avg * 3.0).min(max))
        };
        self.target = target;
        let c = if key { self.key_c } else { self.inter_c };
        let mut q = qindex_for(c / target);
        if !key && self.last_q != 0 && self.seen_inter {
            q = q.clamp(self.last_q.saturating_sub(24).max(1), self.last_q.saturating_add(24));
        }
        q.max(floor)
    }

    /// Whether a key frame of `bits` at `q` missed its target enough to be
    /// coded again; updates the model either way.
    pub fn retry(&mut self, q: u8, bits: f64) -> bool {
        if !self.is_rate() {
            return false;
        }
        self.key_c = bits * AC_QLOOKUP[q as usize] as f64;
        bits > self.target * 1.6 || bits < self.target * 0.5
    }

    /// Learns from a frame coded at `q` in `bits`.
    pub fn update(&mut self, key: bool, q: u8, bits: f64) {
        let c = bits * AC_QLOOKUP[q as usize] as f64;
        if key {
            self.key_c = c;
            if !self.seen_inter {
                // A first guess: inter frames cost a fraction of a key frame.
                self.inter_c = c / 6.0;
            }
        } else {
            self.inter_c = if self.seen_inter { self.inter_c * 0.4 + c * 0.6 } else { c };
            self.seen_inter = true;
            self.last_q = q;
        }
        if let Mode::Rate { avg, window, .. } = self.mode {
            // Savings past half the buffer are lost, as in a full buffer.
            self.debt = (self.debt + bits - avg).max(-avg * window / 2.0);
        }
    }
}
