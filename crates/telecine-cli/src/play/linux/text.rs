//! Subtitles drawn into a picture: white with a black edge, centred at the
//! bottom, as on Windows. Glyphs come from the system's sans-serif font
//! through fontconfig and FreeType, loaded at run time, or from a small
//! built-in font when those are missing.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CStr};

use super::font;

/// A glyph's coverage, placed from the pen on the baseline.
pub struct Glyph {
    pub left: i32,
    /// From the baseline up to the first row.
    pub top: i32,
    pub width: usize,
    pub rows: usize,
    pub advance: i32,
    pub alpha: Vec<u8>,
}

pub struct Text {
    face: Option<Face>,
    size: u32,
    glyphs: HashMap<char, Glyph>,
}

impl Text {
    pub fn new() -> Self {
        Self { face: Face::load().ok(), size: 0, glyphs: HashMap::new() }
    }

    fn resize(&mut self, size: u32) -> (i32, i32) {
        if size != self.size {
            self.glyphs.clear();
            self.size = size;
            if let Some(face) = &mut self.face {
                face.set_size(size);
            }
        }
        match &self.face {
            Some(face) => face.metrics(),
            None => font::metrics(size),
        }
    }

    /// Draws one line of `text` `size` pixels high in `color` (BGR) into a
    /// BGRA canvas: from `left` across, centred in its rows, and cut off
    /// before `right`.
    pub fn label(&mut self, canvas: &mut [u8], width: usize, (left, right): (i32, i32), size: u32, color: [u8; 3], text: &str) {
        let (ascent, line) = self.resize(size);
        let height = canvas.len() / (width * 4).max(1);
        let baseline = (height as i32 - line) / 2 + ascent;
        let mut pen = left;
        for c in text.chars() {
            let glyph = self.glyph(c);
            if pen + glyph.advance > right.min(width as i32) {
                break;
            }
            for gy in 0..glyph.rows {
                let y = baseline - glyph.top + gy as i32;
                if !(0..height as i32).contains(&y) {
                    continue;
                }
                for gx in 0..glyph.width {
                    let x = pen + glyph.left + gx as i32;
                    let alpha = glyph.alpha[gy * glyph.width + gx] as u32;
                    if alpha == 0 || !(0..width as i32).contains(&x) {
                        continue;
                    }
                    let at = (y as usize * width + x as usize) * 4;
                    for (c, &to) in canvas[at..at + 3].iter_mut().zip(&color) {
                        *c = ((*c as u32 * (255 - alpha) + to as u32 * alpha) / 255) as u8;
                    }
                }
            }
            pen += glyph.advance;
        }
    }

    /// Draws `text` over the bottom of a BGRA picture.
    pub fn draw(&mut self, canvas: &mut [u8], width: usize, height: usize, text: &str) {
        let size = (height as f32 * 0.055).clamp(14.0, 96.0).round() as u32;
        let (ascent, line) = self.resize(size);
        let edge = (size as f32 / 16.0).clamp(1.0, 4.0).round() as i32;
        let lines = self.wrap(text, (width as f32 * 0.9) as i32);
        if lines.is_empty() {
            return;
        }
        // The text's rows, with room for the edge on either side.
        let bottom = height as i32 - (height as f32 * 0.05) as i32;
        let top = bottom - lines.len() as i32 * line - edge;
        let rows = (lines.len() as i32 * line + 2 * edge) as usize;
        let mut coverage = vec![0u8; width * rows];
        for (n, words) in lines.iter().enumerate() {
            let mut pen = (width as i32 - self.measure(words)) / 2;
            let baseline = edge + n as i32 * line + ascent;
            for c in words.chars() {
                let glyph = self.glyph(c);
                for gy in 0..glyph.rows {
                    let y = baseline - glyph.top + gy as i32;
                    if !(0..rows as i32).contains(&y) {
                        continue;
                    }
                    for gx in 0..glyph.width {
                        let x = pen + glyph.left + gx as i32;
                        if (0..width as i32).contains(&x) {
                            let at = y as usize * width + x as usize;
                            coverage[at] = coverage[at].max(glyph.alpha[gy * glyph.width + gx]);
                        }
                    }
                }
                pen += glyph.advance;
            }
        }
        // The edge: the text moved by `edge` every way.
        let mut outline = coverage.clone();
        for (dx, dy) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
            let (dx, dy) = (dx * edge, dy * edge);
            for y in 0..rows as i32 {
                let from_y = y - dy;
                if !(0..rows as i32).contains(&from_y) {
                    continue;
                }
                for x in 0..width as i32 {
                    let from_x = x - dx;
                    if (0..width as i32).contains(&from_x) {
                        let at = y as usize * width + x as usize;
                        outline[at] = outline[at].max(coverage[from_y as usize * width + from_x as usize]);
                    }
                }
            }
        }
        for y in 0..rows {
            let canvas_y = top + y as i32;
            if !(0..height as i32).contains(&canvas_y) {
                continue;
            }
            let row = &mut canvas[canvas_y as usize * width * 4..][..width * 4];
            for x in 0..width {
                let (dark, light) = (outline[y * width + x] as u32, coverage[y * width + x] as u32);
                if dark == 0 {
                    continue;
                }
                for c in &mut row[x * 4..x * 4 + 3] {
                    let v = *c as u32 * (255 - dark) / 255;
                    *c = (v + (255 - v) * light / 255) as u8;
                }
            }
        }
    }

    /// Lines that fit `room` across, broken between words.
    fn wrap(&mut self, text: &str, room: i32) -> Vec<String> {
        let mut lines = Vec::new();
        for paragraph in text.lines() {
            let mut line = String::new();
            for word in paragraph.split_whitespace() {
                let longer = if line.is_empty() { word.to_string() } else { format!("{line} {word}") };
                if !line.is_empty() && self.measure(&longer) > room {
                    lines.push(std::mem::replace(&mut line, word.to_string()));
                } else {
                    line = longer;
                }
            }
            if !line.is_empty() {
                lines.push(line);
            }
        }
        lines
    }

    fn measure(&mut self, text: &str) -> i32 {
        text.chars().map(|c| self.glyph(c).advance).sum()
    }

    fn glyph(&mut self, c: char) -> &Glyph {
        let (face, size) = (&mut self.face, self.size);
        self.glyphs.entry(c).or_insert_with(|| match face {
            Some(face) => face.glyph(c).unwrap_or_else(|| font::glyph(c, size)),
            None => font::glyph(c, size),
        })
    }
}

#[repr(C)]
struct Generic {
    data: *mut c_void,
    finalizer: *mut c_void,
}

/// The start of `FT_FaceRec`, as far as its size and glyph slot.
#[repr(C)]
struct FaceRec {
    num_faces: c_long,
    face_index: c_long,
    face_flags: c_long,
    style_flags: c_long,
    num_glyphs: c_long,
    family_name: *mut c_char,
    style_name: *mut c_char,
    num_fixed_sizes: c_int,
    available_sizes: *mut c_void,
    num_charmaps: c_int,
    charmaps: *mut c_void,
    generic: Generic,
    bbox: [c_long; 4],
    units_per_em: u16,
    ascender: i16,
    descender: i16,
    height: i16,
    max_advance_width: i16,
    max_advance_height: i16,
    underline_position: i16,
    underline_thickness: i16,
    glyph: *mut GlyphSlotRec,
    size: *mut SizeRec,
}

/// `FT_Size_Metrics`; lengths in 26.6 fixed point.
#[repr(C)]
struct SizeMetrics {
    x_ppem: u16,
    y_ppem: u16,
    x_scale: c_long,
    y_scale: c_long,
    ascender: c_long,
    descender: c_long,
    height: c_long,
    max_advance: c_long,
}

#[repr(C)]
struct SizeRec {
    face: *mut c_void,
    generic: Generic,
    metrics: SizeMetrics,
}

#[repr(C)]
struct Bitmap {
    rows: c_uint,
    width: c_uint,
    pitch: c_int,
    buffer: *mut u8,
    num_grays: u16,
    pixel_mode: u8,
    palette_mode: u8,
    palette: *mut c_void,
}

/// The start of `FT_GlyphSlotRec`, as far as the bitmap's place.
#[repr(C)]
struct GlyphSlotRec {
    library: *mut c_void,
    face: *mut c_void,
    next: *mut c_void,
    glyph_index: c_uint,
    generic: Generic,
    metrics: [c_long; 8],
    linear_hori_advance: c_long,
    linear_vert_advance: c_long,
    advance: [c_long; 2],
    format: c_int,
    bitmap: Bitmap,
    bitmap_left: c_int,
    bitmap_top: c_int,
}

const LOAD_RENDER: i32 = 1 << 2;
const PIXEL_MODE_MONO: u8 = 1;
const PIXEL_MODE_GRAY: u8 = 2;
const MATCH_PATTERN: c_int = 0;
const RESULT_MATCH: c_int = 0;

type InitFreeType = unsafe extern "C" fn(library: *mut *mut c_void) -> c_int;
type NewFace = unsafe extern "C" fn(library: *mut c_void, path: *const c_char, index: c_long, face: *mut *mut FaceRec) -> c_int;
type SetPixelSizes = unsafe extern "C" fn(face: *mut FaceRec, width: c_uint, height: c_uint) -> c_int;
type LoadChar = unsafe extern "C" fn(face: *mut FaceRec, code: c_ulong, flags: i32) -> c_int;
type DoneFace = unsafe extern "C" fn(face: *mut FaceRec) -> c_int;
type DoneFreeType = unsafe extern "C" fn(library: *mut c_void) -> c_int;

/// The system's sans-serif font through FreeType.
struct Face {
    _freetype: libloading::Library,
    library: *mut c_void,
    face: *mut FaceRec,
    set_pixel_sizes: SetPixelSizes,
    load_char: LoadChar,
    done_face: DoneFace,
    done_freetype: DoneFreeType,
}

// SAFETY: The face is used by the one thread that owns it.
unsafe impl Send for Face {}

impl Face {
    fn load() -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let (path, index) = font_file()?;
        // SAFETY: The system's FreeType with signatures from its header; the
        // face and library live until `drop`.
        unsafe {
            let freetype = libloading::Library::new("libfreetype.so.6")?;
            let init = *freetype.get::<InitFreeType>(b"FT_Init_FreeType\0")?;
            let new_face = *freetype.get::<NewFace>(b"FT_New_Face\0")?;
            let set_pixel_sizes = *freetype.get::<SetPixelSizes>(b"FT_Set_Pixel_Sizes\0")?;
            let load_char = *freetype.get::<LoadChar>(b"FT_Load_Char\0")?;
            let done_face = *freetype.get::<DoneFace>(b"FT_Done_Face\0")?;
            let done_freetype = *freetype.get::<DoneFreeType>(b"FT_Done_FreeType\0")?;
            let mut library = std::ptr::null_mut();
            if init(&mut library) != 0 {
                return Err("FreeType didn't start".into());
            }
            let mut face = std::ptr::null_mut();
            if new_face(library, path.as_ptr(), index, &mut face) != 0 || face.is_null() {
                done_freetype(library);
                return Err(format!("FreeType can't open {path:?}").into());
            }
            Ok(Self { _freetype: freetype, library, face, set_pixel_sizes, load_char, done_face, done_freetype })
        }
    }

    fn set_size(&mut self, size: u32) {
        // SAFETY: A live face.
        unsafe { (self.set_pixel_sizes)(self.face, 0, size) };
    }

    /// Ascent and line height in pixels.
    fn metrics(&self) -> (i32, i32) {
        // SAFETY: A live face with its size set.
        let metrics = unsafe { &(*(*self.face).size).metrics };
        ((metrics.ascender >> 6) as i32, (metrics.height >> 6).max(1) as i32)
    }

    fn glyph(&mut self, c: char) -> Option<Glyph> {
        // SAFETY: A live face; the slot holds the glyph until the next load.
        unsafe {
            if (self.load_char)(self.face, c as c_ulong, LOAD_RENDER) != 0 {
                return None;
            }
            let slot = &*(*self.face).glyph;
            let bitmap = &slot.bitmap;
            let (width, rows) = (bitmap.width as usize, bitmap.rows as usize);
            let mut alpha = vec![0u8; width * rows];
            for y in 0..rows {
                let row = bitmap.buffer.offset(y as isize * bitmap.pitch as isize);
                for x in 0..width {
                    alpha[y * width + x] = match bitmap.pixel_mode {
                        PIXEL_MODE_GRAY => *row.add(x),
                        PIXEL_MODE_MONO => (*row.add(x / 8) >> (7 - x % 8) & 1) * 255,
                        _ => 0,
                    };
                }
            }
            let advance = (slot.advance[0] >> 6) as i32;
            Some(Glyph { left: slot.bitmap_left, top: slot.bitmap_top, width, rows, advance, alpha })
        }
    }
}

impl Drop for Face {
    fn drop(&mut self) {
        // SAFETY: Made in `load`, let go once.
        unsafe {
            (self.done_face)(self.face);
            (self.done_freetype)(self.library);
        }
    }
}

type FcInit = unsafe extern "C" fn() -> c_int;
type FcNameParse = unsafe extern "C" fn(name: *const u8) -> *mut c_void;
type FcConfigSubstitute = unsafe extern "C" fn(config: *mut c_void, pattern: *mut c_void, kind: c_int) -> c_int;
type FcDefaultSubstitute = unsafe extern "C" fn(pattern: *mut c_void);
type FcFontMatch = unsafe extern "C" fn(config: *mut c_void, pattern: *mut c_void, result: *mut c_int) -> *mut c_void;
type FcPatternGetString = unsafe extern "C" fn(pattern: *mut c_void, object: *const c_char, n: c_int, out: *mut *mut u8) -> c_int;
type FcPatternGetInteger = unsafe extern "C" fn(pattern: *mut c_void, object: *const c_char, n: c_int, out: *mut c_int) -> c_int;
type FcPatternDestroy = unsafe extern "C" fn(pattern: *mut c_void);

/// The file and face index fontconfig picks for semibold sans-serif.
fn font_file() -> std::result::Result<(std::ffi::CString, c_long), Box<dyn std::error::Error>> {
    // SAFETY: The system's fontconfig with signatures from its header; each
    // pattern is destroyed once, the file name copied out before that.
    unsafe {
        let fc = libloading::Library::new("libfontconfig.so.1")?;
        let init = *fc.get::<FcInit>(b"FcInit\0")?;
        let parse = *fc.get::<FcNameParse>(b"FcNameParse\0")?;
        let substitute = *fc.get::<FcConfigSubstitute>(b"FcConfigSubstitute\0")?;
        let defaults = *fc.get::<FcDefaultSubstitute>(b"FcDefaultSubstitute\0")?;
        let find = *fc.get::<FcFontMatch>(b"FcFontMatch\0")?;
        let get_string = *fc.get::<FcPatternGetString>(b"FcPatternGetString\0")?;
        let get_integer = *fc.get::<FcPatternGetInteger>(b"FcPatternGetInteger\0")?;
        let destroy = *fc.get::<FcPatternDestroy>(b"FcPatternDestroy\0")?;
        if init() == 0 {
            return Err("fontconfig didn't start".into());
        }
        let pattern = parse(c"sans-serif:semibold".as_ptr().cast());
        if pattern.is_null() {
            return Err("fontconfig can't read the pattern".into());
        }
        substitute(std::ptr::null_mut(), pattern, MATCH_PATTERN);
        defaults(pattern);
        let mut result = 0;
        let found = find(std::ptr::null_mut(), pattern, &mut result);
        destroy(pattern);
        if found.is_null() {
            return Err("fontconfig found no font".into());
        }
        let mut file = std::ptr::null_mut();
        let mut index = 0;
        let named = get_string(found, c"file".as_ptr(), 0, &mut file) == RESULT_MATCH && !file.is_null();
        let path = named.then(|| CStr::from_ptr(file.cast()).to_owned());
        if get_integer(found, c"index".as_ptr(), 0, &mut index) != RESULT_MATCH {
            index = 0;
        }
        destroy(found);
        Ok((path.ok_or("fontconfig gave no file")?, index as c_long))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// White text with black edges at the bottom, the rest left alone, with
    /// FreeType if the system has it and with the built-in font.
    #[test]
    fn draws_subtitles() {
        for face in [Face::load().ok(), None] {
            let (width, height) = (640usize, 360usize);
            let mut canvas = vec![128u8; width * height * 4];
            let mut text = Text { face, size: 0, glyphs: HashMap::new() };
            text.draw(&mut canvas, width, height, "Çok güzel & şık\nsecond line İı");
            let count = |from: usize, to: usize, test: &dyn Fn(&[u8]) -> bool| {
                canvas[from * width * 4..to * width * 4].chunks(4).filter(|p| test(p)).count()
            };
            let white = count(height * 2 / 3, height, &|p| p[..3].iter().all(|&c| c > 240));
            let black = count(height * 2 / 3, height, &|p| p[..3].iter().all(|&c| c < 15));
            assert!(white > 300 && black > 300, "white {white}, black {black}");
            assert_eq!(count(0, height / 2, &|p| p[..3] != [128, 128, 128]), 0);
        }
    }
}
