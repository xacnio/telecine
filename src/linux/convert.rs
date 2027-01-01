//! The pointer drawn into screen pictures, and their conversion to NV12.

use super::capture::Pointer;
pub(crate) use crate::frame::{to_nv12, Nv12};

/// Draws the pointer into a BGRX picture whose top left sits at `origin` on
/// the screen.
pub(crate) fn draw_pointer(picture: &mut [u8], (width, height): (usize, usize), origin: (i32, i32), pointer: &Pointer) {
    for row in 0..pointer.height {
        let y = pointer.y + row as i32 - origin.1;
        if y < 0 || y >= height as i32 {
            continue;
        }
        for column in 0..pointer.width {
            let x = pointer.x + column as i32 - origin.0;
            if x < 0 || x >= width as i32 {
                continue;
            }
            let Some(&argb) = pointer.pixels.get(row * pointer.width + column) else { continue };
            let alpha = argb >> 24;
            if alpha == 0 {
                continue;
            }
            let at = (y as usize * width + x as usize) * 4;
            let pixel = &mut picture[at..at + 3];
            // Premultiplied: source plus destination times the rest.
            for (channel, shift) in pixel.iter_mut().zip([0, 8, 16]) {
                let source = (argb >> shift) & 0xff;
                *channel = (source + (*channel as u32 * (255 - alpha) + 127) / 255).min(255) as u8;
            }
        }
    }
}
