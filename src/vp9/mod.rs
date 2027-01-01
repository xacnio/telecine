//! VP9 frame headers: the uncompressed header a GPU decoder takes as
//! picture parameters, and superframes split into their frames. The
//! submodules hold what the encoder and the decoder share.

pub(crate) mod intra;
pub(crate) mod probs;
pub(crate) mod tables;
pub(crate) mod txfm;

use crate::bitstream::Bits;

/// Segmentation as the last frame that set it left it.
#[derive(Clone, Copy)]
pub(crate) struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub temporal_update: bool,
    pub abs_delta: bool,
    pub tree_probs: [u8; 7],
    pub pred_probs: [u8; 3],
    /// Quantizer, loop filter, reference and skip, per segment.
    pub features: [[bool; 4]; 8],
    pub data: [[i16; 4]; 8],
}

impl Default for Segmentation {
    fn default() -> Self {
        Self {
            enabled: false,
            update_map: false,
            temporal_update: false,
            abs_delta: false,
            tree_probs: [255; 7],
            pred_probs: [255; 3],
            features: [[false; 4]; 8],
            data: [[0; 4]; 8],
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Header {
    /// A frame decoded before, shown again: the reference slot it's in.
    pub show_existing: Option<u8>,
    pub profile: u8,
    pub key: bool,
    pub show: bool,
    pub error_resilient: bool,
    pub intra_only: bool,
    pub reset_context: u8,
    /// Reference slots this frame goes into, one bit each.
    pub refresh: u8,
    /// Reference slots of the last, golden and altref frames.
    pub refs: [u8; 3],
    pub sign_bias: [bool; 3],
    pub width: u32,
    pub height: u32,
    pub high_precision_mv: bool,
    /// 0 regular, 1 smooth, 2 sharp, 3 bilinear, 4 switchable.
    pub interp_filter: u8,
    pub refresh_context: bool,
    pub parallel: bool,
    /// The frame context to load, 0 after a reset.
    pub context: u8,
    /// The frame context as coded, which a reset may save defaults into.
    pub coded_context: u8,
    pub filter_level: u8,
    pub sharpness: u8,
    pub delta_enabled: bool,
    pub delta_update: bool,
    pub ref_deltas: [i8; 4],
    pub mode_deltas: [i8; 2],
    pub base_q: u8,
    pub y_dc: i8,
    pub uv_dc: i8,
    pub uv_ac: i8,
    pub segmentation: Segmentation,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    /// Bytes of the uncompressed header, then of the compressed one.
    pub header_bytes: u16,
    pub compressed_bytes: u16,
    pub bit_depth: u8,
    pub subsampling: (bool, bool),
    /// 0 unknown, 1 BT.601, 2 BT.709, 3 SMPTE 170, 4 SMPTE 240, 5 BT.2020, 7 RGB.
    pub color_space: u8,
    pub full_range: bool,
}

/// What headers carry over from frame to frame.
pub(crate) struct Parser {
    ref_deltas: [i8; 4],
    mode_deltas: [i8; 2],
    segmentation: Segmentation,
    bit_depth: u8,
    subsampling: (bool, bool),
    color_space: u8,
    full_range: bool,
    ref_sizes: [(u32, u32); 8],
}

impl Default for Parser {
    fn default() -> Self {
        Self {
            ref_deltas: [1, 0, -1, -1],
            mode_deltas: [0; 2],
            segmentation: Segmentation::default(),
            bit_depth: 8,
            subsampling: (true, true),
            color_space: 0,
            full_range: false,
            ref_sizes: [(0, 0); 8],
        }
    }
}

/// A sample: 8 bits in a byte, more in two.
pub(crate) trait Pixel: Copy + Default + PartialEq + Send + Sync + std::fmt::Debug + 'static {
    fn get(self) -> i32;
    /// From a value already in range.
    fn new(v: i32) -> Self;
}

impl Pixel for u8 {
    #[inline(always)]
    fn get(self) -> i32 {
        self as i32
    }
    #[inline(always)]
    fn new(v: i32) -> Self {
        v as u8
    }
}

impl Pixel for u16 {
    #[inline(always)]
    fn get(self) -> i32 {
        self as i32
    }
    #[inline(always)]
    fn new(v: i32) -> Self {
        v as u16
    }
}

/// H.273 matrix numbers for VP9 colour spaces.
pub(crate) fn matrix(color_space: u8) -> u8 {
    match color_space {
        1 | 3 => 6,
        2 => 1,
        4 => 7,
        5 => 9,
        7 => 0,
        _ => 2,
    }
}

/// A sign and magnitude number of `n` bits.
fn signed(b: &mut Bits, n: u32) -> Option<i32> {
    let value = b.bits(n)? as i32;
    Some(if b.bit()? == 1 { -value } else { value })
}

fn delta_q(b: &mut Bits) -> Option<i8> {
    Some(if b.bit()? == 1 { signed(b, 4)? as i8 } else { 0 })
}

fn prob(b: &mut Bits) -> Option<u8> {
    Some(if b.bit()? == 1 { b.bits(8)? as u8 } else { 255 })
}

fn size(b: &mut Bits) -> Option<(u32, u32)> {
    Some((b.bits(16)? as u32 + 1, b.bits(16)? as u32 + 1))
}

/// The render size only hints at display; it's read past.
fn skip_render_size(b: &mut Bits) -> Option<()> {
    if b.bit()? == 1 {
        b.bits(32)?;
    }
    Some(())
}

fn sync_code(b: &mut Bits) -> Option<()> {
    (b.bits(24)? == 0x49_8342).then_some(())
}

impl Parser {
    /// Reads a frame's uncompressed header; `None` if it isn't one.
    pub fn parse(&mut self, data: &[u8]) -> Option<Header> {
        let mut b = Bits::new(data);
        if b.bits(2)? != 2 {
            return None;
        }
        let low = b.bit()?;
        let profile = (b.bit()? << 1 | low) as u8;
        if profile == 3 {
            b.bit()?;
        }
        let mut h = Header {
            profile,
            bit_depth: self.bit_depth,
            subsampling: self.subsampling,
            color_space: self.color_space,
            full_range: self.full_range,
            ..Default::default()
        };
        if b.bit()? == 1 {
            h.show_existing = Some(b.bits(3)? as u8);
            return Some(h);
        }
        h.key = b.bit()? == 0;
        h.show = b.bit()? == 1;
        h.error_resilient = b.bit()? == 1;
        if h.key {
            sync_code(&mut b)?;
            self.color_config(&mut b, profile)?;
            (h.width, h.height) = size(&mut b)?;
            skip_render_size(&mut b)?;
            h.refresh = 0xff;
        } else {
            h.intra_only = !h.show && b.bit()? == 1;
            h.reset_context = if h.error_resilient { 0 } else { b.bits(2)? as u8 };
            if h.intra_only {
                sync_code(&mut b)?;
                if profile > 0 {
                    self.color_config(&mut b, profile)?;
                } else {
                    (self.bit_depth, self.color_space, self.subsampling) = (8, 1, (true, true));
                }
                h.refresh = b.bits(8)? as u8;
                (h.width, h.height) = size(&mut b)?;
                skip_render_size(&mut b)?;
            } else {
                h.refresh = b.bits(8)? as u8;
                for i in 0..3 {
                    h.refs[i] = b.bits(3)? as u8;
                    h.sign_bias[i] = b.bit()? == 1;
                }
                let mut found = None;
                for i in 0..3 {
                    if b.bit()? == 1 {
                        found = Some(self.ref_sizes[h.refs[i] as usize]);
                        break;
                    }
                }
                (h.width, h.height) = match found {
                    Some(size) => size,
                    None => size(&mut b)?,
                };
                skip_render_size(&mut b)?;
                h.high_precision_mv = b.bit()? == 1;
                h.interp_filter = if b.bit()? == 1 { 4 } else { [1, 0, 2, 3][b.bits(2)? as usize] };
            }
        }
        if h.width == 0 || h.height == 0 {
            return None;
        }
        if h.error_resilient {
            h.parallel = true;
        } else {
            h.refresh_context = b.bit()? == 1;
            h.parallel = b.bit()? == 1;
        }
        h.context = b.bits(2)? as u8;
        h.coded_context = h.context;
        if h.key || h.intra_only || h.error_resilient {
            // Nothing carries over from earlier frames.
            self.ref_deltas = [1, 0, -1, -1];
            self.mode_deltas = [0; 2];
            self.segmentation.abs_delta = false;
            self.segmentation.features = [[false; 4]; 8];
            self.segmentation.data = [[0; 4]; 8];
            h.context = 0;
        }

        h.filter_level = b.bits(6)? as u8;
        h.sharpness = b.bits(3)? as u8;
        h.delta_enabled = b.bit()? == 1;
        if h.delta_enabled {
            h.delta_update = b.bit()? == 1;
            if h.delta_update {
                for delta in &mut self.ref_deltas {
                    if b.bit()? == 1 {
                        *delta = signed(&mut b, 6)? as i8;
                    }
                }
                for delta in &mut self.mode_deltas {
                    if b.bit()? == 1 {
                        *delta = signed(&mut b, 6)? as i8;
                    }
                }
            }
        }
        (h.ref_deltas, h.mode_deltas) = (self.ref_deltas, self.mode_deltas);

        h.base_q = b.bits(8)? as u8;
        h.y_dc = delta_q(&mut b)?;
        h.uv_dc = delta_q(&mut b)?;
        h.uv_ac = delta_q(&mut b)?;

        let seg = &mut self.segmentation;
        seg.enabled = b.bit()? == 1;
        seg.update_map = false;
        seg.temporal_update = false;
        if seg.enabled {
            seg.update_map = b.bit()? == 1;
            if seg.update_map {
                for p in &mut seg.tree_probs {
                    *p = prob(&mut b)?;
                }
                seg.temporal_update = b.bit()? == 1;
                for p in &mut seg.pred_probs {
                    *p = if seg.temporal_update { prob(&mut b)? } else { 255 };
                }
            }
            if b.bit()? == 1 {
                seg.abs_delta = b.bit()? == 1;
                for i in 0..8 {
                    for (j, (bits, sign)) in [(8, true), (6, true), (2, false), (0, false)].into_iter().enumerate() {
                        let on = b.bit()? == 1;
                        let mut value = 0;
                        if on {
                            value = b.bits(bits)? as i16;
                            if sign && b.bit()? == 1 {
                                value = -value;
                            }
                        }
                        seg.features[i][j] = on;
                        seg.data[i][j] = value;
                    }
                }
            }
        }
        h.segmentation = *seg;

        let sb64_cols = (h.width.div_ceil(8)).div_ceil(8);
        let mut min_log2 = 0;
        while (64 << min_log2) < sb64_cols {
            min_log2 += 1;
        }
        let mut max_log2 = 1;
        while (sb64_cols >> max_log2) >= 4 {
            max_log2 += 1;
        }
        max_log2 -= 1;
        h.tile_cols_log2 = min_log2;
        while h.tile_cols_log2 < max_log2 && b.bit()? == 1 {
            h.tile_cols_log2 += 1;
        }
        h.tile_rows_log2 = b.bit()? as u8;
        if h.tile_rows_log2 == 1 {
            h.tile_rows_log2 += b.bit()? as u8;
        }
        h.compressed_bytes = b.bits(16)? as u16;
        h.header_bytes = b.position().div_ceil(8) as u16;
        if h.compressed_bytes == 0 || h.header_bytes as usize + h.compressed_bytes as usize > data.len() {
            return None;
        }

        (h.bit_depth, h.subsampling, h.color_space, h.full_range) =
            (self.bit_depth, self.subsampling, self.color_space, self.full_range);
        for (i, size) in self.ref_sizes.iter_mut().enumerate() {
            if h.refresh >> i & 1 == 1 {
                *size = (h.width, h.height);
            }
        }
        Some(h)
    }

    fn color_config(&mut self, b: &mut Bits, profile: u8) -> Option<()> {
        self.bit_depth = if profile >= 2 { if b.bit()? == 1 { 12 } else { 10 } } else { 8 };
        self.color_space = b.bits(3)? as u8;
        if self.color_space != 7 {
            self.full_range = b.bit()? == 1;
            self.subsampling = (true, true);
            if profile == 1 || profile == 3 {
                self.subsampling = (b.bit()? == 1, b.bit()? == 1);
                b.bit()?;
            }
        } else {
            self.full_range = true;
            self.subsampling = (false, false);
            if profile == 1 || profile == 3 {
                b.bit()?;
            }
        }
        Some(())
    }
}

/// The frames of a packet: those a superframe index lists, or the packet
/// as one frame.
pub(crate) fn frames(data: &[u8]) -> Vec<&[u8]> {
    if let Some(&last) = data.last()
        && last & 0xe0 == 0xc0
    {
        let count = (last & 7) as usize + 1;
        let bytes = ((last >> 3) & 3) as usize + 1;
        let index = 2 + bytes * count;
        if data.len() >= index && data[data.len() - index] == last {
            let end = data.len() - index;
            let mut sizes = &data[end + 1..];
            let (mut out, mut at) = (Vec::with_capacity(count), 0);
            for _ in 0..count {
                let size = sizes[..bytes].iter().rev().fold(0usize, |n, &b| n << 8 | b as usize);
                sizes = &sizes[bytes..];
                if at + size > end {
                    break;
                }
                if size > 0 {
                    out.push(&data[at..at + size]);
                }
                at += size;
            }
            return out;
        }
    }
    vec![data]
}

/// The size a keyframe gives, for a demuxer's track.
pub(crate) fn keyframe_size(data: &[u8]) -> Option<(u32, u32)> {
    frames(data).into_iter().find_map(|frame| {
        let header = Parser::default().parse(frame)?;
        header.key.then_some((header.width, header.height))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_superframes() {
        let mut data = vec![1u8; 5];
        data.extend_from_slice(&[2u8; 300]);
        // Two frames, two bytes per size.
        let marker = 0xc0 | (1 << 3) | 1;
        data.extend_from_slice(&[marker, 5, 0, 44, 1, marker]);
        let frames = frames(&data);
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0], &[1u8; 5]);
        assert_eq!(frames[1].len(), 300);
        assert_eq!(super::frames(&[1, 2, 3]).len(), 1);
    }
}
