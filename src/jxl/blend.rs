//! Blending of patches and frames, and the saved reference frames.
//!
//! The blending formulas follow libjxl, Copyright (c) the JPEG XL Project
//! Authors, BSD-3-Clause.

use super::headers::{Blend, BlendInfo, ExtraChannel, EC_ALPHA};
use super::plane::Plane;

/// A frame kept for later frames: colour planes then extra channels.
#[derive(Clone, Debug, Default)]
pub(crate) struct Ref {
    pub(crate) planes: Vec<Plane>,
    /// Saved before the colour transform (as patches need).
    pub(crate) pre_ct: bool,
}

impl Ref {
    pub(crate) fn is_empty(&self) -> bool {
        self.planes.is_empty() || self.planes[0].w == 0 || self.planes[0].h == 0
    }

    pub(crate) fn size(&self) -> (usize, usize) {
        self.planes.first().map_or((0, 0), |p| (p.w, p.h))
    }
}

pub(crate) const REPLACE: u8 = 1;
pub(crate) const ADD: u8 = 2;
pub(crate) const MUL: u8 = 3;
pub(crate) const BLEND_ABOVE: u8 = 4;
pub(crate) const BLEND_BELOW: u8 = 5;
pub(crate) const WADD_ABOVE: u8 = 6;
pub(crate) const WADD_BELOW: u8 = 7;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Mode {
    pub(crate) mode: u8,
    pub(crate) alpha: usize,
    pub(crate) clamp: bool,
}

impl Mode {
    pub(crate) fn of_frame(b: &BlendInfo) -> Self {
        let mode = match b.mode {
            Blend::Replace => REPLACE,
            Blend::Add => ADD,
            Blend::Mul => MUL,
            Blend::Above => BLEND_ABOVE,
            Blend::MulAdd => WADD_ABOVE,
        };
        Mode { mode, alpha: b.alpha as usize, clamp: b.clamp }
    }
}

#[inline]
fn c01(v: f32, clamp: bool) -> f32 {
    if clamp { v.clamp(0.0, 1.0) } else { v }
}

fn alpha_blend(bg: &[f32], bga: &[f32], fg: &[f32], fga: &[f32], out: &mut [f32], premul: bool, clamp: bool) {
    for i in 0..out.len() {
        let fa = c01(fga[i], clamp);
        out[i] = if premul {
            fg[i] + bg[i] * (1.0 - fa)
        } else {
            let na = 1.0 - (1.0 - fa) * (1.0 - bga[i]);
            let r = if na > 0.0 { 1.0 / na } else { 0.0 };
            (fg[i] * fa + bg[i] * bga[i] * (1.0 - fa)) * r
        };
    }
}

fn alpha_self(bga: &[f32], fga: &[f32], out: &mut [f32], clamp: bool) {
    for i in 0..out.len() {
        let fa = c01(fga[i], clamp);
        out[i] = 1.0 - (1.0 - fa) * (1.0 - bga[i]);
    }
}

fn weighted_add(bg: &[f32], fg: &[f32], fga: &[f32], out: &mut [f32], clamp: bool) {
    for i in 0..out.len() {
        out[i] = bg[i] + fg[i] * c01(fga[i], clamp);
    }
}

/// Blends a span of `fg` over `bg`, channel by channel (three colour
/// channels, then the extra channels), into `out`.
pub(crate) fn blend_span(
    bg: &[&[f32]],
    fg: &[&[f32]],
    out: &mut [Vec<f32>],
    colour: Mode,
    ec_modes: &[Mode],
    ec: &[ExtraChannel],
) {
    let n = out[0].len();
    let has_alpha = ec.iter().any(|e| e.kind == EC_ALPHA);
    for (i, m) in ec_modes.iter().enumerate() {
        let c = 3 + i;
        let a = 3 + m.alpha;
        let (head, tail) = out.split_at_mut(c);
        let o = &mut tail[0];
        let _ = head;
        match m.mode {
            ADD => (0..n).for_each(|x| o[x] = bg[c][x] + fg[c][x]),
            BLEND_ABOVE | BLEND_BELOW => {
                let premul = ec[m.alpha].alpha_associated;
                let (b, f) = if m.mode == BLEND_ABOVE { (bg, fg) } else { (fg, bg) };
                if c == a {
                    alpha_self(b[a], f[a], o, m.clamp);
                } else {
                    alpha_blend(b[c], b[a], f[c], f[a], o, premul, m.clamp);
                }
            }
            WADD_ABOVE | WADD_BELOW => {
                let (b, f) = if m.mode == WADD_ABOVE { (bg, fg) } else { (fg, bg) };
                if c == a {
                    o.copy_from_slice(&b[c][..n]);
                } else {
                    weighted_add(b[c], f[c], f[a], o, m.clamp);
                }
            }
            MUL => (0..n).for_each(|x| o[x] = bg[c][x] * c01(fg[c][x], m.clamp)),
            REPLACE => o.copy_from_slice(&fg[c][..n]),
            _ => o.copy_from_slice(&bg[c][..n]),
        }
    }
    let a = 3 + colour.alpha;
    match colour.mode {
        ADD => {
            for c in 0..3 {
                (0..n).for_each(|x| out[c][x] = bg[c][x] + fg[c][x]);
            }
        }
        WADD_ABOVE | WADD_BELOW if has_alpha => {
            let (b, f) = if colour.mode == WADD_ABOVE { (bg, fg) } else { (fg, bg) };
            for c in 0..3 {
                weighted_add(b[c], f[c], f[a], &mut out[c], colour.clamp);
            }
        }
        WADD_ABOVE | WADD_BELOW => {
            for c in 0..3 {
                (0..n).for_each(|x| out[c][x] = bg[c][x] + fg[c][x]);
            }
        }
        BLEND_ABOVE | BLEND_BELOW if has_alpha => {
            let (b, f) = if colour.mode == BLEND_ABOVE { (bg, fg) } else { (fg, bg) };
            let premul = ec[colour.alpha].alpha_associated;
            for c in 0..3 {
                alpha_blend(b[c], b[a], f[c], f[a], &mut out[c], premul, colour.clamp);
            }
            alpha_self(b[a], f[a], &mut out[a], colour.clamp);
        }
        BLEND_ABOVE | BLEND_BELOW | REPLACE => {
            for c in 0..3 {
                out[c].copy_from_slice(&fg[c][..n]);
            }
        }
        MUL => {
            for c in 0..3 {
                (0..n).for_each(|x| out[c][x] = bg[c][x] * c01(fg[c][x], colour.clamp));
            }
        }
        _ => {
            for c in 0..3 {
                out[c].copy_from_slice(&bg[c][..n]);
            }
        }
    }
}
