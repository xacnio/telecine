//! The analysis half of the Layer III hybrid filterbank: the polyphase
//! filter of ISO/IEC 11172-3 with the window C = D / 32, then per subband
//! an MDCT over 36 samples (long blocks) or three over 12 (short blocks),
//! and the alias butterflies the decoder undoes.

use std::f64::consts::PI;
use std::sync::OnceLock;

use crate::mpeg_audio::tables::{tables, SFB_SHORT};

pub(super) const SHORT: u8 = 2;
/// The decoder's IMDCT has no scale: the forward transforms carry 2 / M.
const LONG_SCALE: f32 = 2.0 / 18.0;
const SHORT_SCALE: f32 = 2.0 / 6.0;

struct Matrices {
    window: [f32; 512],
    /// cos((2k + 1)(i - 16) pi / 64).
    analysis: [[f32; 64]; 32],
    /// cos(pi / 72 (2i + 19)(2k + 1)) and cos(pi / 24 (2i + 7)(2k + 1)).
    long: [[f32; 36]; 18],
    short: [[f32; 12]; 6],
}

fn matrices() -> &'static Matrices {
    static M: OnceLock<Matrices> = OnceLock::new();
    M.get_or_init(|| {
        let d = &tables().synth_window;
        Matrices {
            window: std::array::from_fn(|i| d[i] / 32.0),
            analysis: std::array::from_fn(|k| std::array::from_fn(|i| ((2 * k + 1) as f64 * (i as f64 - 16.0) * PI / 64.0).cos() as f32)),
            long: std::array::from_fn(|k| std::array::from_fn(|i| (PI / 72.0 * (2 * i + 19) as f64 * (2 * k + 1) as f64).cos() as f32)),
            short: std::array::from_fn(|k| std::array::from_fn(|i| (PI / 24.0 * (2 * i + 7) as f64 * (2 * k + 1) as f64).cos() as f32)),
        }
    })
}

/// The polyphase filter of one channel.
pub(super) struct Polyphase {
    /// The last 512 samples, newest first.
    x: [f32; 512],
}

impl Polyphase {
    pub fn new() -> Self {
        Self { x: [0.0; 512] }
    }

    /// 32 new samples, oldest first, to one sample of each subband.
    pub fn run(&mut self, input: &[f32], out: &mut [f32; 32]) {
        let m = matrices();
        self.x.copy_within(0..480, 32);
        for (i, &v) in input[..32].iter().enumerate() {
            self.x[31 - i] = v;
        }
        let mut y = [0f32; 64];
        for (i, y) in y.iter_mut().enumerate() {
            *y = (0..8).map(|j| m.window[i + 64 * j] * self.x[i + 64 * j]).sum();
        }
        for (k, o) in out.iter_mut().enumerate() {
            *o = m.analysis[k].iter().zip(&y).map(|(a, b)| a * b).sum();
        }
    }
}

/// The MDCT stage of one channel: the last granule's subband samples.
pub(super) struct Hybrid {
    prev: [[f32; 18]; 32],
}

impl Hybrid {
    pub fn new() -> Self {
        Self { prev: [[0.0; 18]; 32] }
    }

    /// Transforms a granule of `slots[time][subband]` to its 576 lines, in
    /// the order they are coded: by band, window and line for short blocks.
    pub fn run(&mut self, slots: &[[f32; 32]; 18], block_type: u8, sr_index: usize, out: &mut [f32; 576]) {
        let m = matrices();
        let t = tables();
        let mut sub = [0f32; 576];
        for sb in 0..32 {
            // Odd subbands are frequency inverted, as the decoder undoes.
            let cur: [f32; 18] = std::array::from_fn(|i| if sb & 1 == 1 && i & 1 == 1 { -slots[i][sb] } else { slots[i][sb] });
            let mut x = [0f32; 36];
            x[..18].copy_from_slice(&self.prev[sb]);
            x[18..].copy_from_slice(&cur);
            self.prev[sb] = cur;
            let lines = &mut sub[sb * 18..sb * 18 + 18];
            if block_type == SHORT {
                for w in 0..3 {
                    let z: [f32; 12] = std::array::from_fn(|i| t.short_window[i] * x[6 + 6 * w + i]);
                    for k in 0..6 {
                        lines[w * 6 + k] = m.short[k].iter().zip(&z).map(|(c, v)| c * v).sum::<f32>() * SHORT_SCALE;
                    }
                }
            } else {
                let window = &t.long_windows[block_type as usize];
                let z: [f32; 36] = std::array::from_fn(|i| window[i] * x[i]);
                for (k, line) in lines.iter_mut().enumerate() {
                    *line = m.long[k].iter().zip(&z).map(|(c, v)| c * v).sum::<f32>() * LONG_SCALE;
                }
            }
        }
        if block_type == SHORT {
            // From subband, window, line to band, window, line.
            let ss = &SFB_SHORT[sr_index];
            for sfb in 0..13 {
                let (lo, hi) = (ss[sfb] as usize, ss[sfb + 1] as usize);
                let width = hi - lo;
                for w in 0..3 {
                    for f in lo..hi {
                        out[3 * lo + w * width + f - lo] = sub[(f / 6) * 18 + w * 6 + f % 6];
                    }
                }
            }
        } else {
            // The inverse of the decoder's butterflies.
            for sb in 0..31 {
                let base = 18 * (sb + 1);
                for i in 0..8 {
                    let (lo, hi) = (sub[base - 1 - i], sub[base + i]);
                    sub[base - 1 - i] = lo * t.alias_cs[i] + hi * t.alias_ca[i];
                    sub[base + i] = hi * t.alias_cs[i] - lo * t.alias_ca[i];
                }
            }
            *out = sub;
        }
    }
}
