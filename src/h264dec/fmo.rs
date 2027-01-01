//! Slice groups (FMO): the slice group of each macroblock (8.2.2).

use crate::h264::{SliceGroups, Sps};

/// mapUnitToSliceGroupMap (8.2.2.1 to 8.2.2.7) of a picture `width` map
/// units wide and `height` high.
fn map_units(g: &SliceGroups, width: usize, height: usize, cycle: u32) -> Vec<u8> {
    let size = width * height;
    let count = g.count as usize;
    let last = (count - 1) as u8;
    let mut map = vec![0u8; size];
    let dir = g.change_direction as usize;
    // mapUnitsInSliceGroup0, and sizeOfUpperLeftGroup of types 4 and 5.
    let group0 = (cycle as usize * g.change_rate as usize).min(size);
    let upper_left = if dir == 1 { size - group0 } else { group0 };
    match g.map_type {
        0 => {
            let mut i = 0;
            while i < size {
                for (group, &run) in g.run_length_minus1.iter().enumerate() {
                    if i >= size {
                        break;
                    }
                    let run = run as usize + 1;
                    map[i..(i + run).min(size)].fill(group as u8);
                    i += run;
                }
            }
        }
        1 => {
            for (i, m) in map.iter_mut().enumerate() {
                *m = ((i % width + (i / width * count) / 2) % count) as u8;
            }
        }
        2 => {
            map.fill(last);
            for (group, &(top_left, bottom_right)) in g.rects.iter().enumerate().rev() {
                let (y0, x0) = (top_left as usize / width, top_left as usize % width);
                let (y1, x1) = (bottom_right as usize / width, bottom_right as usize % width);
                for y in y0..=y1.min(height.saturating_sub(1)) {
                    for x in x0..=x1.min(width - 1) {
                        map[y * width + x] = group as u8;
                    }
                }
            }
        }
        3 => {
            map.fill(1);
            let (w, h) = (width as i32, height as i32);
            let d = dir as i32;
            let (mut x, mut y) = ((w - d) / 2, (h - d) / 2);
            let (mut left, mut top, mut right, mut bottom) = (x, y, x, y);
            let (mut xdir, mut ydir) = (d - 1, d);
            let mut k = 0;
            while k < group0 {
                let at = (y * w + x) as usize;
                let vacant = map[at] == 1;
                if vacant {
                    map[at] = 0;
                }
                if xdir == -1 && x == left {
                    left = (left - 1).max(0);
                    x = left;
                    xdir = 0;
                    ydir = 2 * d - 1;
                } else if xdir == 1 && x == right {
                    right = (right + 1).min(w - 1);
                    x = right;
                    xdir = 0;
                    ydir = 1 - 2 * d;
                } else if ydir == -1 && y == top {
                    top = (top - 1).max(0);
                    y = top;
                    xdir = 1 - 2 * d;
                    ydir = 0;
                } else if ydir == 1 && y == bottom {
                    bottom = (bottom + 1).min(h - 1);
                    y = bottom;
                    xdir = 2 * d - 1;
                    ydir = 0;
                } else {
                    x += xdir;
                    y += ydir;
                }
                k += vacant as usize;
            }
        }
        4 => {
            for (i, m) in map.iter_mut().enumerate() {
                *m = if i < upper_left { dir } else { 1 - dir } as u8;
            }
        }
        5 => {
            let mut k = 0;
            for x in 0..width {
                for y in 0..height {
                    map[y * width + x] = if k < upper_left { dir } else { 1 - dir } as u8;
                    k += 1;
                }
            }
        }
        _ => {
            for (m, &id) in map.iter_mut().zip(&g.ids) {
                *m = id.min(last);
            }
        }
    }
    map
}

/// MbToSliceGroupMap (8.2.2.8) by macroblock address as the decoder walks
/// them: of the field for a field picture, in pair order for MBAFF frames.
pub(super) fn mb_groups(sps: &Sps, g: &SliceGroups, field: bool, cycle: u32) -> Vec<u8> {
    let width = sps.width_in_mbs as usize;
    let frame_height = sps.height_in_mbs as usize;
    let height = if sps.frame_mbs_only { frame_height } else { frame_height / 2 };
    let units = map_units(g, width, height, cycle);
    if sps.frame_mbs_only || field {
        return units;
    }
    if sps.mbaff {
        return (0..width * frame_height).map(|i| units[i / 2]).collect();
    }
    (0..width * frame_height).map(|i| units[i / (2 * width) * width + i % width]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn groups(map_type: u32, count: u32) -> SliceGroups {
        SliceGroups { count, map_type, change_rate: 1, ..Default::default() }
    }

    /// Dispersed groups form a checkerboard for two groups.
    #[test]
    fn disperses() {
        let map = map_units(&groups(1, 2), 4, 2, 0);
        assert_eq!(map, [0, 1, 0, 1, 1, 0, 1, 0]);
    }

    /// Box-out grows from the centre: left, then up.
    #[test]
    fn boxes_out() {
        let map = map_units(&groups(3, 2), 3, 3, 3);
        assert_eq!(map, [0, 1, 1, 0, 0, 1, 1, 1, 1]);
    }

    /// Wipe fills columns, raster scan fills rows.
    #[test]
    fn wipes_and_scans() {
        assert_eq!(map_units(&groups(5, 2), 3, 2, 3), [0, 0, 1, 0, 1, 1]);
        assert_eq!(map_units(&groups(4, 2), 3, 2, 4), [0, 0, 0, 0, 1, 1]);
        let mut g = groups(4, 2);
        g.change_direction = true;
        assert_eq!(map_units(&g, 3, 2, 4), [1, 1, 0, 0, 0, 0]);
    }
}
