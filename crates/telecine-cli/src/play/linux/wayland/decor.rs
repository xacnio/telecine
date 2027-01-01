//! The title bar the window draws itself where the compositor draws none:
//! the title, and buttons that minimize, maximize and close.

use super::super::text::Text;

/// The bar's height, in the compositor's units.
pub const HEIGHT: u32 = 30;
/// A button's width.
const BUTTON: u32 = 44;
/// How far in from the bar's top and left a press resizes.
pub const EDGE: f64 = 4.0;

const BACKGROUND: [u8; 3] = [0x2b, 0x2b, 0x2b];
const HOVER: [u8; 3] = [0x48, 0x48, 0x48];
/// BGR: red.
const CLOSE_HOVER: [u8; 3] = [0x1c, 0x2b, 0xc4];
const FOREGROUND: [u8; 3] = [0xe8, 0xe8, 0xe8];

/// A part of the bar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Title,
    Minimize,
    Maximize,
    Close,
}

/// The part at `x` across a bar `width` wide.
pub fn part(x: f64, width: u32) -> Part {
    match ((width as f64 - x) / BUTTON as f64).floor() as i64 {
        0 => Part::Close,
        1 => Part::Maximize,
        2 => Part::Minimize,
        _ => Part::Title,
    }
}

/// Draws the bar into a BGRA canvas `size` pixels big, `scale` pixels to
/// the compositor's unit.
pub fn draw(canvas: &mut [u8], size: (u32, u32), scale: f64, title: &str, hover: Option<Part>, maximized: bool, text: &mut Text) {
    let (w, h) = (size.0 as usize, size.1 as usize);
    fill(canvas, w, (0, 0, w, h), BACKGROUND);
    let button = (BUTTON as f64 * scale).round() as usize;
    let icon = (10.0 * scale).round() as i64;
    let line = scale.round().max(1.0) as i64;
    for (i, part) in [Part::Close, Part::Maximize, Part::Minimize].into_iter().enumerate() {
        let right = w.saturating_sub(i * button);
        let left = right.saturating_sub(button);
        if hover == Some(part) {
            fill(canvas, w, (left, 0, right, h), if part == Part::Close { CLOSE_HOVER } else { HOVER });
        }
        let (cx, cy) = (((left + right) / 2) as i64, (h / 2) as i64);
        let (x0, y0) = (cx - icon / 2, cy - icon / 2);
        match part {
            Part::Close => {
                for d in 0..icon {
                    dot(canvas, (w, h), (x0 + d, y0 + d), line);
                    dot(canvas, (w, h), (x0 + icon - 1 - d, y0 + d), line);
                }
            }
            Part::Maximize if maximized => {
                // Two windows, one behind the other.
                let small = icon * 4 / 5;
                square(canvas, (w, h), (x0 + icon - small, y0), small, line);
                fill(canvas, w, clip((x0, y0 + icon - small, x0 + small, y0 + icon), (w, h)), BACKGROUND);
                if hover == Some(part) {
                    fill(canvas, w, clip((x0, y0 + icon - small, x0 + small, y0 + icon), (w, h)), HOVER);
                }
                square(canvas, (w, h), (x0, y0 + icon - small), small, line);
            }
            Part::Maximize => square(canvas, (w, h), (x0, y0), icon, line),
            _ => {
                for d in 0..icon {
                    dot(canvas, (w, h), (x0 + d, cy), line);
                }
            }
        }
    }
    let left = (12.0 * scale) as i32;
    let right = w.saturating_sub(3 * button) as i32 - left;
    text.label(canvas, w, (left, right), (14.0 * scale).round() as u32, FOREGROUND, title);
}

fn clip((x0, y0, x1, y1): (i64, i64, i64, i64), (w, h): (usize, usize)) -> (usize, usize, usize, usize) {
    let c = |v: i64, max: usize| v.clamp(0, max as i64) as usize;
    (c(x0, w), c(y0, h), c(x1, w), c(y1, h))
}

fn fill(canvas: &mut [u8], w: usize, (x0, y0, x1, y1): (usize, usize, usize, usize), color: [u8; 3]) {
    for y in y0..y1 {
        for px in canvas[(y * w + x0) * 4..(y * w + x1) * 4].as_chunks_mut::<4>().0 {
            *px = [color[0], color[1], color[2], 0xff];
        }
    }
}

/// A square `size` pixels across at `at`.
fn dot(canvas: &mut [u8], (w, h): (usize, usize), at: (i64, i64), size: i64) {
    fill(canvas, w, clip((at.0, at.1, at.0 + size, at.1 + size), (w, h)), FOREGROUND);
}

/// The outline of a square `side` pixels across.
fn square(canvas: &mut [u8], (w, h): (usize, usize), (x, y): (i64, i64), side: i64, line: i64) {
    fill(canvas, w, clip((x, y, x + side, y + line), (w, h)), FOREGROUND);
    fill(canvas, w, clip((x, y + side - line, x + side, y + side), (w, h)), FOREGROUND);
    fill(canvas, w, clip((x, y, x + line, y + side), (w, h)), FOREGROUND);
    fill(canvas, w, clip((x + side - line, y, x + side, y + side), (w, h)), FOREGROUND);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_buttons() {
        assert_eq!(part(639.0, 640), Part::Close);
        assert_eq!(part(640.0 - 50.0, 640), Part::Maximize);
        assert_eq!(part(640.0 - 100.0, 640), Part::Minimize);
        assert_eq!(part(10.0, 640), Part::Title);
    }

    #[test]
    fn draws_the_buttons() {
        let (w, h) = (300, 30);
        let mut canvas = vec![0; w * h * 4];
        draw(&mut canvas, (w as u32, h as u32), 1.0, "", Some(Part::Close), false, &mut Text::new());
        let at = |x: usize, y: usize| canvas[(y * w + x) * 4..][..3].to_vec();
        assert_eq!(at(5, 5), BACKGROUND);
        // The close button red when the pointer is over it, its cross light.
        assert_eq!(at(w - 2, 2), CLOSE_HOVER);
        assert_eq!(at(w - 22, 15), FOREGROUND);
        // The maximize button's square.
        assert_eq!(at(w - BUTTON as usize - 22 - 5, 10), FOREGROUND);
    }
}
