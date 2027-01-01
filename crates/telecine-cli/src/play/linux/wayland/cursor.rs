//! Pointer images from the XCursor theme, for compositors that don't draw
//! the pointer by its name (cursor-shape-v1): the theme `XCURSOR_THEME`
//! names, else `default`, with the themes it inherits, looked for where
//! libXcursor looks.

use std::path::{Path, PathBuf};

/// XCursor's chunk type for an image.
const IMAGE: u32 = 0xfffd_0002;

/// A pointer image: premultiplied BGRA rows and where it points.
#[derive(Debug, PartialEq)]
pub struct Image {
    pub size: (u32, u32),
    pub hotspot: (u32, u32),
    pub pixels: Vec<u8>,
}

/// The pointer size `XCURSOR_SIZE` asks for, in pixels at scale 1.
pub fn size() -> u32 {
    std::env::var("XCURSOR_SIZE").ok().and_then(|s| s.parse().ok()).filter(|&s| s > 0 && s <= 256).unwrap_or(24)
}

/// The image of the first of `names` the theme has, the one nearest `size`
/// pixels.
pub fn load(names: &[&str], size: u32) -> Option<Image> {
    let theme = std::env::var("XCURSOR_THEME").ok().filter(|t| !t.is_empty()).unwrap_or_else(|| "default".into());
    let paths = search_path();
    names.iter().find_map(|name| find(&paths, &theme, name, 0)).and_then(|file| parse(&std::fs::read(file).ok()?, size))
}

/// Where themes are: `XCURSOR_PATH`, else libXcursor's places.
fn search_path() -> Vec<PathBuf> {
    if let Ok(path) = std::env::var("XCURSOR_PATH") {
        return std::env::split_paths(&path).collect();
    }
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let data = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).or_else(|| home.as_ref().map(|h| h.join(".local/share")));
    let mut paths: Vec<PathBuf> = data.map(|d| d.join("icons")).into_iter().collect();
    paths.extend(home.map(|h| h.join(".icons")));
    paths.extend(["/usr/share/icons", "/usr/share/pixmaps", "/usr/X11R6/lib/X11/icons"].map(PathBuf::from));
    paths
}

/// The cursor file `name` of `theme`, or of a theme it inherits.
fn find(paths: &[PathBuf], theme: &str, name: &str, depth: u32) -> Option<PathBuf> {
    if depth > 8 {
        return None;
    }
    let dirs = || paths.iter().map(|p| p.join(theme));
    if let Some(file) = dirs().map(|d| d.join("cursors").join(name)).find(|f| f.is_file()) {
        return Some(file);
    }
    dirs().flat_map(|d| inherits(&d)).find_map(|parent| find(paths, &parent, name, depth + 1))
}

/// The themes an `index.theme` says this one inherits.
fn inherits(dir: &Path) -> Vec<String> {
    let Ok(index) = std::fs::read_to_string(dir.join("index.theme")) else { return Vec::new() };
    let line = index.lines().find_map(|l| l.trim().strip_prefix("Inherits")?.trim_start().strip_prefix('='));
    line.map(|l| l.split([',', ';']).map(str::trim).filter(|t| !t.is_empty()).map(String::from).collect()).unwrap_or_default()
}

/// The image of an XCursor file nearest `size`, its first frame if it moves.
pub fn parse(data: &[u8], size: u32) -> Option<Image> {
    let u32_at = |at: usize| Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?));
    if data.get(..4)? != b"Xcur" {
        return None;
    }
    let (header, count) = (u32_at(4)? as usize, u32_at(12)? as usize);
    // Nominal size and position of each image.
    let images: Vec<(u32, usize)> = (0..count.min(1024))
        .filter_map(|i| {
            let at = header + 12 * i;
            (u32_at(at)? == IMAGE).then_some((u32_at(at + 4)?, u32_at(at + 8)? as usize))
        })
        .collect();
    let best = images.iter().map(|&(nominal, _)| nominal).min_by_key(|&n| n.abs_diff(size))?;
    let &(_, at) = images.iter().find(|&&(nominal, _)| nominal == best)?;
    let (width, height) = (u32_at(at + 16)?, u32_at(at + 20)?);
    let hotspot = (u32_at(at + 24)?.min(width.saturating_sub(1)), u32_at(at + 28)?.min(height.saturating_sub(1)));
    if width == 0 || height == 0 || width > 0x7fff || height > 0x7fff {
        return None;
    }
    let start = at + u32_at(at)? as usize;
    // ARGB words in little endian: BGRA bytes.
    let pixels = data.get(start..start + width as usize * height as usize * 4)?.to_vec();
    Some(Image { size: (width, height), hotspot, pixels })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An XCursor file of square images of these sizes, each pixel its size.
    fn file(sizes: &[u32]) -> Vec<u8> {
        let mut out = b"Xcur".to_vec();
        for v in [16, 0x1_0000, sizes.len() as u32] {
            out.extend(v.to_le_bytes());
        }
        let mut at = 16 + 12 * sizes.len();
        let mut chunks = Vec::new();
        for &s in sizes {
            for v in [IMAGE, s, at as u32] {
                out.extend(v.to_le_bytes());
            }
            for v in [36, IMAGE, s, 1, s, s, s / 2, s / 3, 0] {
                chunks.extend(u32::to_le_bytes(v));
            }
            chunks.extend(std::iter::repeat_n(s as u8, (s * s * 4) as usize));
            at = 16 + 12 * sizes.len() + chunks.len();
        }
        out.extend(chunks);
        out
    }

    #[test]
    fn picks_the_nearest_size() {
        let data = file(&[24, 32, 48]);
        let image = parse(&data, 40).unwrap();
        assert_eq!((image.size, image.hotspot), ((32, 32), (16, 10)));
        assert!(image.pixels.len() == 32 * 32 * 4 && image.pixels.iter().all(|&p| p == 32));
        assert_eq!(parse(&data, 1).unwrap().size, (24, 24));
        assert!(parse(&data[..100], 24).is_none());
        assert!(parse(b"nope", 24).is_none());
    }

    /// Loads the pointers the player uses from the theme installed.
    #[test]
    #[ignore = "needs an XCursor theme installed"]
    fn loads_the_installed_theme() {
        for names in [&["left_ptr", "default"][..], &["top_side", "n-resize"], &["bottom_right_corner", "se-resize"]] {
            let image = load(names, 24).unwrap_or_else(|| panic!("{names:?}"));
            eprintln!("{}: {:?}, hotspot {:?}", names[0], image.size, image.hotspot);
            assert!(image.size.0 >= 16 && image.pixels.iter().skip(3).step_by(4).any(|&a| a == 255));
        }
    }
}
