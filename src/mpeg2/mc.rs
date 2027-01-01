//! Motion compensated prediction (H.262 7.6.4): blocks read at half-sample
//! positions of a reference frame or field, averaged with what is there
//! for bidirectional and dual prime predictions.

/// A plane of a frame, shared by the slice tasks of a picture: each writes
/// only its own macroblocks, and in a field picture only its field's
/// lines, while any of them may read the other field.
#[derive(Clone, Copy)]
pub(super) struct Plane {
    pub ptr: *mut u8,
    pub stride: usize,
    pub width: usize,
    pub height: usize,
}

// SAFETY: See above; the frames outlive the tasks, which join before a
// picture is done.
unsafe impl Send for Plane {}
unsafe impl Sync for Plane {}

impl Plane {
    /// The lines of field `parity`, or every line.
    pub fn view(self, field: Option<usize>) -> View {
        match field {
            // SAFETY: The second line is inside the plane when there is one.
            Some(p) => View {
                ptr: unsafe { self.ptr.add(p.min(self.height.saturating_sub(1)) * self.stride) },
                pitch: self.stride * 2,
                width: self.width,
                height: self.height / 2,
            },
            None => View { ptr: self.ptr, pitch: self.stride, width: self.width, height: self.height },
        }
    }
}

/// Lines of a plane, `pitch` bytes apart.
#[derive(Clone, Copy)]
pub(super) struct View {
    pub ptr: *mut u8,
    pub pitch: usize,
    pub width: usize,
    pub height: usize,
}

/// Predicts the `w` x `h` block at half-sample position (`x2`, `y2`) of
/// `src` into `out`, rows `pitch` apart; with `avg`, averages it with the
/// prediction already there. Positions outside the plane take its edge.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn predict(src: &View, x2: i32, y2: i32, w: usize, h: usize, out: &mut [u8], pitch: usize, avg: bool) {
    let (ix, iy) = (x2 >> 1, y2 >> 1);
    let (hx, hy) = ((x2 & 1) as usize, (y2 & 1) as usize);
    let (sw, sh) = (w + hx, h + hy);
    let mut edge = [0u8; 17 * 17];
    let inside = ix >= 0 && iy >= 0 && ix as usize + sw <= src.width && iy as usize + sh <= src.height;
    let (base, spitch): (*const u8, usize) = if inside {
        // SAFETY: The block lies inside the plane.
        (unsafe { src.ptr.add(iy as usize * src.pitch + ix as usize) }, src.pitch)
    } else {
        if src.width == 0 || src.height == 0 {
            return;
        }
        for r in 0..sh {
            let y = (iy + r as i32).clamp(0, src.height as i32 - 1) as usize;
            for c in 0..sw {
                let x = (ix + c as i32).clamp(0, src.width as i32 - 1) as usize;
                // SAFETY: Clamped into the plane.
                edge[r * 17 + c] = unsafe { *src.ptr.add(y * src.pitch + x) };
            }
        }
        (edge.as_ptr(), 17)
    };
    // SAFETY: Each row read is `sw` samples of the block's rows, which no
    // task writes while this one predicts from them.
    let row = |r: usize| unsafe { std::slice::from_raw_parts(base.add(r * spitch), sw) };
    for r in 0..h {
        let o = &mut out[r * pitch..r * pitch + w];
        let a = row(r);
        match (hx, hy, avg) {
            (0, 0, false) => o.copy_from_slice(&a[..w]),
            (0, 0, true) => average(o, a.iter().copied()),
            (1, 0, _) => {
                let p = a.iter().zip(&a[1..]).map(|(&x, &y)| ((x as u16 + y as u16 + 1) >> 1) as u8);
                if avg { average(o, p) } else { o.iter_mut().zip(p).for_each(|(o, p)| *o = p) }
            }
            (0, 1, _) => {
                let p = a.iter().zip(row(r + 1)).map(|(&x, &y)| ((x as u16 + y as u16 + 1) >> 1) as u8);
                if avg { average(o, p) } else { o.iter_mut().zip(p).for_each(|(o, p)| *o = p) }
            }
            _ => {
                let b = row(r + 1);
                let p = (0..w).map(|c| ((a[c] as u16 + a[c + 1] as u16 + b[c] as u16 + b[c + 1] as u16 + 2) >> 2) as u8);
                if avg { average(o, p) } else { o.iter_mut().zip(p).for_each(|(o, p)| *o = p) }
            }
        }
    }
}

#[inline(always)]
fn average(o: &mut [u8], p: impl Iterator<Item = u8>) {
    for (o, p) in o.iter_mut().zip(p) {
        *o = ((*o as u16 + p as u16 + 1) >> 1) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_samples_and_edges() {
        let mut data: Vec<u8> = (0..64).map(|i| i as u8 * 2).collect();
        let plane = Plane { ptr: data.as_mut_ptr(), stride: 8, width: 8, height: 8 };
        let mut out = [0u8; 4];
        predict(&plane.view(None), 2, 2, 2, 2, &mut out, 2, false);
        assert_eq!(out, [18, 20, 34, 36]);
        predict(&plane.view(None), 3, 3, 2, 2, &mut out, 2, false);
        assert_eq!(out, [27, 29, 43, 45]);
        // Above and left of the plane: its first sample.
        predict(&plane.view(None), -20, -20, 2, 2, &mut out, 2, false);
        assert_eq!(out, [0, 0, 0, 0]);
        // The bottom field, averaged with what was there.
        out = [0; 4];
        predict(&plane.view(Some(1)), 0, 0, 2, 2, &mut out, 2, true);
        assert_eq!(out, [8, 9, 24, 25]);
    }
}
