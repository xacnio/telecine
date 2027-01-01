//! Where an export's picture goes: the part of the source read and its
//! place in the output, in this order: the crop, square pixels, the mirror
//! and the turn, then the fit into a size (padded or cut) or the height cap.

use super::join::fit;
use super::{output_size, FitMode};

/// The picture of an export laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Layout {
    /// The part of the source read, `(x, y, width, height)`, on even numbers.
    pub crop: (u32, u32, u32, u32),
    /// The output's size.
    pub size: (u32, u32),
    /// Where the picture goes in the output: all of it unless padded.
    pub place: (u32, u32, u32, u32),
}

impl Layout {
    /// Whether bars surround the picture.
    #[cfg_attr(windows, allow(dead_code))]
    pub fn padded(&self) -> bool {
        self.place != (0, 0, self.size.0, self.size.1)
    }
}

/// `crop` inside a picture of `size` on even numbers, all of it without one.
pub(super) fn clamp_crop(crop: Option<(u32, u32, u32, u32)>, (width, height): (u32, u32)) -> (u32, u32, u32, u32) {
    match crop {
        Some((x, y, w, h)) => {
            let (x, y) = (x.min(width.saturating_sub(2)) & !1, y.min(height.saturating_sub(2)) & !1);
            (x, y, w.clamp(2, (width - x).max(2)) & !1, h.clamp(2, (height - y).max(2)) & !1)
        }
        None => (0, 0, width.max(2) & !1, height.max(2) & !1),
    }
}

/// Lays out a `source` picture of `aspect` pixels (width to height), cut to
/// `crop`, turned `turns` quarter turns, fitted into `fit` or capped at
/// `max_height`.
pub(super) fn layout(
    source: (u32, u32),
    aspect: (u32, u32),
    crop: Option<(u32, u32, u32, u32)>,
    turns: u32,
    fit_to: Option<(u32, u32, FitMode)>,
    max_height: Option<u32>,
) -> Layout {
    let (x, y, w, h) = clamp_crop(crop, source);
    let (num, den) = if aspect.0 > 0 && aspect.1 > 0 { aspect } else { (1, 1) };
    // The picture as shown: square pixels, turned.
    let wide = |w: u32| ((w as u64 * num as u64 + den as u64 / 2) / den as u64).max(2) as u32;
    let turned = |(w, h): (u32, u32)| if turns % 2 == 1 { (h, w) } else { (w, h) };
    let shown = turned((wide(w), h));
    let Some((fit_w, fit_h, mode)) = fit_to else {
        let size = output_size(shown.0, shown.1, max_height);
        return Layout { crop: (x, y, w, h), size, place: (0, 0, size.0, size.1) };
    };
    let size = output_size(fit_w.max(2), fit_h.max(2), max_height);
    match mode {
        FitMode::Crop => {
            // The widest centred part of the shown picture of the size's shape.
            let (sw, sh) = (shown.0 as u64, shown.1 as u64);
            let (fw, fh) = (size.0 as u64, size.1 as u64);
            let kept = match sw * fh > fw * sh {
                true => ((sh * fw / fh) as u32, shown.1),
                false => (shown.0, (sw * fh / fw) as u32),
            };
            // Back to the source's pixels.
            let (kept_w, kept_h) = turned(kept);
            let kept_w = ((kept_w as u64 * den as u64 + num as u64 / 2) / num as u64) as u32;
            let (kw, kh) = (kept_w.clamp(2, w) & !1, kept_h.clamp(2, h) & !1);
            let crop = (x + (((w - kw) / 2) & !1), y + (((h - kh) / 2) & !1), kw, kh);
            Layout { crop, size, place: (0, 0, size.0, size.1) }
        }
        _ => Layout { crop: (x, y, w, h), size, place: fit(shown, size) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pads_or_cuts_into_the_size() {
        let pad = layout((1920, 1080), (1, 1), None, 0, Some((1080, 1920, FitMode::Pad)), None);
        assert_eq!(pad, Layout { crop: (0, 0, 1920, 1080), size: (1080, 1920), place: (0, 656, 1080, 608) });
        assert!(pad.padded());
        let cut = layout((1920, 1080), (1, 1), None, 0, Some((1080, 1920, FitMode::Crop)), None);
        assert_eq!(cut, Layout { crop: (656, 0, 606, 1080), size: (1080, 1920), place: (0, 0, 1080, 1920) });
        assert!(!cut.padded());
        // Turned first, the picture is already upright.
        let turned = layout((1920, 1080), (1, 1), None, 1, Some((1080, 1920, FitMode::Crop)), None);
        assert_eq!(turned.crop, (0, 0, 1920, 1080));
        // A crop first, then the height cap on the fitted size.
        let square = Some((0, 0, 1000, 1000));
        let capped = layout((1920, 1080), (1, 1), square, 0, Some((1080, 1920, FitMode::Crop)), Some(960));
        assert_eq!(capped, Layout { crop: (218, 0, 562, 1000), size: (540, 960), place: (0, 0, 540, 960) });
        // Wide pixels count at their shape.
        let anamorphic = layout((720, 576), (16, 11), None, 0, Some((1024, 576, FitMode::Crop)), None);
        assert_eq!(anamorphic.crop, (8, 0, 704, 576));
        let plain = layout((1281, 721), (1, 1), None, 0, None, Some(360));
        assert_eq!(plain, Layout { crop: (0, 0, 1280, 720), size: (640, 360), place: (0, 0, 640, 360) });
    }
}
