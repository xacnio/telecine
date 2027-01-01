//! AV1 headers for GPU decoders: the sequence header, the uncompressed
//! frame header with what it inherits from reference frames, and where
//! each tile's data lies. The GPU reads the tiles and keeps the
//! probability contexts and motion fields with its reference pictures.

use crate::bitstream::{Bits, Signal};

pub(crate) const OBU_SEQUENCE_HEADER: u8 = 1;
pub(crate) const OBU_TEMPORAL_DELIMITER: u8 = 2;
pub(crate) const OBU_FRAME_HEADER: u8 = 3;
pub(crate) const OBU_TILE_GROUP: u8 = 4;
pub(crate) const OBU_FRAME: u8 = 6;
pub(crate) const OBU_REDUNDANT_FRAME_HEADER: u8 = 7;

pub(crate) const KEY_FRAME: u8 = 0;
pub(crate) const INTER_FRAME: u8 = 1;
pub(crate) const INTRA_ONLY_FRAME: u8 = 2;
pub(crate) const SWITCH_FRAME: u8 = 3;

/// `primary_ref_frame` when nothing is inherited.
pub(crate) const PRIMARY_REF_NONE: u8 = 7;

/// Global motion types.
pub(crate) const IDENTITY: u8 = 0;
pub(crate) const TRANSLATION: u8 = 1;
pub(crate) const ROTZOOM: u8 = 2;
pub(crate) const AFFINE: u8 = 3;

const WARPEDMODEL_PREC_BITS: u32 = 16;
const DEFAULT_REF_DELTAS: [i8; 8] = [1, 0, 0, 0, -1, 0, -1, -1];
const FEATURE_BITS: [u32; 8] = [8, 6, 6, 6, 6, 3, 0, 0];
const FEATURE_MAX: [i32; 8] = [255, 63, 63, 63, 63, 7, 0, 0];
const FEATURE_SIGNED: [bool; 8] = [true, true, true, true, true, false, false, false];

/// One OBU: its type, the layer its extension names and its payload.
pub(crate) struct Obu<'a> {
    pub kind: u8,
    pub temporal_id: u8,
    pub spatial_id: u8,
    pub extended: bool,
    pub payload: &'a [u8],
}

fn leb128(data: &[u8]) -> Option<(usize, usize)> {
    let mut value = 0u64;
    for (i, &byte) in data.iter().take(8).enumerate() {
        value |= ((byte & 0x7f) as u64) << (i * 7);
        if byte & 0x80 == 0 {
            return Some((usize::try_from(value).ok()?, i + 1));
        }
    }
    None
}

/// The OBUs of a low-overhead stream: a temporal unit, or a sequence of them.
pub(crate) fn obus(mut data: &[u8]) -> impl Iterator<Item = Obu<'_>> {
    std::iter::from_fn(move || {
        let first = *data.first()?;
        let extended = first & 0x04 != 0;
        let header_len = 1 + extended as usize;
        let ext = if extended { *data.get(1)? } else { 0 };
        let (size, size_len) = if first & 0x02 != 0 { leb128(data.get(header_len..)?)? } else { (data.len() - header_len, 0) };
        let start = header_len + size_len;
        let payload = data.get(start..start.checked_add(size)?)?;
        data = &data[start + size..];
        Some(Obu { kind: (first >> 3) & 0x0f, temporal_id: ext >> 5, spatial_id: (ext >> 3) & 3, extended, payload })
    })
}

fn su(b: &mut Bits, n: u32) -> Option<i32> {
    let value = b.bits(n)? as i32;
    let sign = 1 << (n - 1);
    Some(if value & sign != 0 { value - 2 * sign } else { value })
}

/// `ns(n)`: a value below `n` in as few bits as it takes.
fn ns(b: &mut Bits, n: u32) -> Option<u32> {
    if n <= 1 {
        return Some(0);
    }
    let w = 32 - n.leading_zeros();
    let m = (1 << w) - n;
    let v = b.bits(w - 1)? as u32;
    if v < m {
        return Some(v);
    }
    Some((v << 1) - m + b.bit()?)
}

fn uvlc(b: &mut Bits) -> Option<u64> {
    let mut zeros = 0;
    while b.bit()? == 0 {
        zeros += 1;
        if zeros >= 32 {
            return Some(u32::MAX as u64);
        }
    }
    Some(b.bits(zeros)? + (1 << zeros) - 1)
}

fn tile_log2(block: u32, target: u32) -> u32 {
    let mut k = 0;
    while (block << k) < target {
        k += 1;
    }
    k
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Sequence {
    pub profile: u8,
    pub reduced: bool,
    /// Decoder model timing: `equal_picture_interval`, and the lengths of
    /// `buffer_removal_time` and `frame_presentation_time`, 0 without a
    /// decoder model.
    pub equal_picture_interval: bool,
    pub removal_time_bits: u32,
    pub presentation_time_bits: u32,
    /// `operating_point_idc` and `decoder_model_present_for_this_op` of
    /// each operating point.
    pub points: [(u16, bool); 32],
    pub point_count: usize,
    pub width_bits: u32,
    pub height_bits: u32,
    pub max_width: u32,
    pub max_height: u32,
    /// Bits of `delta_frame_id_minus_1` and of frame ids, 0 without ids.
    pub delta_id_bits: u32,
    pub id_bits: u32,
    pub sb128: bool,
    pub filter_intra: bool,
    pub intra_edge_filter: bool,
    pub interintra: bool,
    pub masked_compound: bool,
    pub warped_motion: bool,
    pub dual_filter: bool,
    /// 0 without order hints.
    pub order_hint_bits: u32,
    pub jnt_comp: bool,
    pub ref_frame_mvs: bool,
    /// 0, 1, or 2 for chosen per frame.
    pub screen_content: u8,
    pub integer_mv: u8,
    pub superres: bool,
    pub cdef: bool,
    pub restoration: bool,
    pub bit_depth: u8,
    pub mono: bool,
    pub subsampling: (bool, bool),
    pub separate_uv_delta_q: bool,
    pub film_grain: bool,
    pub signal: Signal,
}

impl Sequence {
    fn planes(&self) -> usize {
        if self.mono { 1 } else { 3 }
    }

    /// `sequence_header_obu`.
    pub fn parse(payload: &[u8]) -> Option<Self> {
        let mut b = Bits::new(payload);
        let mut s = Sequence { profile: b.bits(3)? as u8, ..Default::default() };
        let _still = b.bit()?;
        s.reduced = b.bit()? == 1;
        if s.reduced {
            b.skip(5);
            s.point_count = 1;
        } else {
            let mut decoder_model = false;
            let mut delay_bits = 0;
            if b.bit()? == 1 {
                b.skip(64);
                s.equal_picture_interval = b.bit()? == 1;
                if s.equal_picture_interval {
                    uvlc(&mut b)?;
                }
                decoder_model = b.bit()? == 1;
                if decoder_model {
                    delay_bits = b.bits(5)? as usize + 1;
                    b.skip(32);
                    s.removal_time_bits = b.bits(5)? as u32 + 1;
                    s.presentation_time_bits = b.bits(5)? as u32 + 1;
                }
            }
            let initial_delay = b.bit()? == 1;
            s.point_count = b.bits(5)? as usize + 1;
            for i in 0..s.point_count {
                let idc = b.bits(12)? as u16;
                let level = b.bits(5)?;
                if level > 7 {
                    b.skip(1);
                }
                let mut model = false;
                if decoder_model {
                    model = b.bit()? == 1;
                    if model {
                        b.skip(2 * delay_bits + 1);
                    }
                }
                if initial_delay && b.bit()? == 1 {
                    b.skip(4);
                }
                s.points[i] = (idc, model);
            }
        }
        s.width_bits = b.bits(4)? as u32 + 1;
        s.height_bits = b.bits(4)? as u32 + 1;
        s.max_width = b.bits(s.width_bits)? as u32 + 1;
        s.max_height = b.bits(s.height_bits)? as u32 + 1;
        if !s.reduced && b.bit()? == 1 {
            s.delta_id_bits = b.bits(4)? as u32 + 2;
            s.id_bits = b.bits(3)? as u32 + 1 + s.delta_id_bits + 1;
        }
        s.sb128 = b.bit()? == 1;
        s.filter_intra = b.bit()? == 1;
        s.intra_edge_filter = b.bit()? == 1;
        s.screen_content = 2;
        s.integer_mv = 2;
        if !s.reduced {
            s.interintra = b.bit()? == 1;
            s.masked_compound = b.bit()? == 1;
            s.warped_motion = b.bit()? == 1;
            s.dual_filter = b.bit()? == 1;
            let order_hint = b.bit()? == 1;
            if order_hint {
                s.jnt_comp = b.bit()? == 1;
                s.ref_frame_mvs = b.bit()? == 1;
            }
            s.screen_content = if b.bit()? == 1 { 2 } else { b.bit()? as u8 };
            if s.screen_content > 0 {
                s.integer_mv = if b.bit()? == 1 { 2 } else { b.bit()? as u8 };
            }
            if order_hint {
                s.order_hint_bits = b.bits(3)? as u32 + 1;
            }
        }
        s.superres = b.bit()? == 1;
        s.cdef = b.bit()? == 1;
        s.restoration = b.bit()? == 1;
        // color_config
        let high = b.bit()? == 1;
        s.bit_depth = if s.profile == 2 && high && b.bit()? == 1 { 12 } else if high { 10 } else { 8 };
        s.mono = s.profile != 1 && b.bit()? == 1;
        let (mut primaries, mut transfer, mut matrix) = (2, 2, 2);
        if b.bit()? == 1 {
            primaries = b.bits(8)? as u8;
            transfer = b.bits(8)? as u8;
            matrix = b.bits(8)? as u8;
        }
        let full_range;
        if s.mono {
            full_range = b.bit()? == 1;
            s.subsampling = (true, true);
        } else if (primaries, transfer, matrix) == (1, 13, 0) {
            full_range = true;
            s.subsampling = (false, false);
            s.separate_uv_delta_q = b.bit()? == 1;
        } else {
            full_range = b.bit()? == 1;
            s.subsampling = match s.profile {
                0 => (true, true),
                1 => (false, false),
                _ if s.bit_depth == 12 => {
                    let x = b.bit()? == 1;
                    (x, x && b.bit()? == 1)
                }
                _ => (true, false),
            };
            if s.subsampling == (true, true) {
                b.skip(2);
            }
            s.separate_uv_delta_q = b.bit()? == 1;
        }
        s.film_grain = b.bit()? == 1;
        if b.position() > payload.len() * 8 {
            return None;
        }
        s.signal = Signal { sample_aspect: (1, 1), full_range, primaries, transfer, matrix };
        Some(s)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FilmGrain {
    pub apply: bool,
    pub seed: u16,
    pub update: bool,
    pub y_points: [[u8; 2]; 14],
    pub y_count: u8,
    pub cb_points: [[u8; 2]; 10],
    pub cb_count: u8,
    pub cr_points: [[u8; 2]; 10],
    pub cr_count: u8,
    pub chroma_from_luma: bool,
    pub scaling_shift_minus8: u8,
    pub ar_lag: u8,
    /// The coefficients plus 128, as coded.
    pub ar_y: [u8; 24],
    pub ar_cb: [u8; 25],
    pub ar_cr: [u8; 25],
    pub ar_shift_minus6: u8,
    pub scale_shift: u8,
    pub cb_mult: u8,
    pub cb_luma_mult: u8,
    pub cb_offset: u16,
    pub cr_mult: u8,
    pub cr_luma_mult: u8,
    pub cr_offset: u16,
    pub overlap: bool,
    pub clip_to_restricted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Tiles {
    pub cols: u32,
    pub rows: u32,
    pub cols_log2: u32,
    pub rows_log2: u32,
    /// Sizes in superblocks.
    pub widths: [u16; 64],
    pub heights: [u16; 64],
    pub context_id: u16,
    /// Bytes of each tile size but the last's.
    pub size_bytes: u32,
}

impl Default for Tiles {
    fn default() -> Self {
        Self { cols: 1, rows: 1, cols_log2: 0, rows_log2: 0, widths: [0; 64], heights: [0; 64], context_id: 0, size_bytes: 4 }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub temporal_update: bool,
    pub update_data: bool,
    /// Enabled features of each segment, one bit each.
    pub features: [u8; 8],
    pub data: [[i16; 8]; 8],
}

/// A reference picture as decoding left it: what later frames inherit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Saved {
    /// The surface it was decoded into.
    pub slot: usize,
    pub frame_type: u8,
    pub order_hint: u32,
    pub upscaled_width: u32,
    pub width: u32,
    pub height: u32,
    pub render: (u32, u32),
    pub showable: bool,
    pub gm: [[i32; 6]; 8],
    pub ref_deltas: [i8; 8],
    pub mode_deltas: [i8; 2],
    pub features: [u8; 8],
    pub feature_data: [[i16; 8]; 8],
    pub grain: FilmGrain,
    pub bit_depth: u8,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FrameHeader {
    /// A frame decoded before, shown again: the reference slot it's in.
    pub show_existing: Option<u8>,
    pub frame_type: u8,
    pub show: bool,
    pub showable: bool,
    pub error_resilient: bool,
    pub disable_cdf_update: bool,
    pub screen_content: bool,
    pub integer_mv: bool,
    pub order_hint: u32,
    pub primary_ref: u8,
    pub refresh: u8,
    /// Reference slots of LAST to ALTREF.
    pub ref_idx: [u8; 7],
    pub upscaled_width: u32,
    pub width: u32,
    pub height: u32,
    pub render: (u32, u32),
    /// 8 without superres.
    pub superres_denom: u32,
    pub intrabc: bool,
    pub high_precision_mv: bool,
    /// 0 eighttap, 1 smooth, 2 sharp, 3 bilinear, 4 switchable.
    pub interp_filter: u8,
    pub motion_switchable: bool,
    pub use_ref_frame_mvs: bool,
    pub disable_frame_end_update_cdf: bool,
    pub tiles: Tiles,
    pub base_q: u8,
    /// Y DC, U DC, U AC, V DC, V AC.
    pub delta_q: [i8; 5],
    /// `qm_y`, `qm_u` and `qm_v` with `using_qmatrix`.
    pub qm: Option<[u8; 3]>,
    pub segmentation: Segmentation,
    pub delta_q_present: bool,
    pub delta_q_res: u8,
    pub delta_lf_present: bool,
    pub delta_lf_res: u8,
    pub delta_lf_multi: bool,
    pub coded_lossless: bool,
    pub filter_level: [u8; 4],
    pub sharpness: u8,
    pub delta_enabled: bool,
    pub delta_update: bool,
    pub ref_deltas: [i8; 8],
    pub mode_deltas: [i8; 2],
    pub cdef_damping_minus3: u8,
    pub cdef_bits: u8,
    /// Primary strength in bits 0-5, the coded secondary in 6-7.
    pub cdef_y: [u8; 8],
    pub cdef_uv: [u8; 8],
    /// Restoration types as `FrameRestorationType` numbers them.
    pub lr_type: [u8; 3],
    pub lr_log2_size: [u8; 3],
    /// 0 only 4x4, 1 largest, 2 select.
    pub tx_mode: u8,
    pub reference_select: bool,
    pub skip_mode: bool,
    /// `SkipModeFrame`: the references of skip mode blocks.
    pub skip_mode_frames: [i8; 2],
    pub warped_motion: bool,
    pub reduced_tx_set: bool,
    /// Global motion of LAST to ALTREF at 1 to 7: type, parameters and
    /// whether the warp is invalid.
    pub gm_type: [u8; 8],
    pub gm: [[i32; 6]; 8],
    pub gm_invalid: [bool; 8],
    pub grain: FilmGrain,
    /// Bytes of the header in its OBU, alignment included.
    pub bytes: usize,
}

fn default_gm() -> [[i32; 6]; 8] {
    [[0, 0, 1 << WARPEDMODEL_PREC_BITS, 0, 0, 1 << WARPEDMODEL_PREC_BITS]; 8]
}

impl Default for FrameHeader {
    fn default() -> Self {
        Self {
            show_existing: None,
            frame_type: KEY_FRAME,
            show: true,
            showable: false,
            error_resilient: false,
            disable_cdf_update: false,
            screen_content: false,
            integer_mv: false,
            order_hint: 0,
            primary_ref: PRIMARY_REF_NONE,
            refresh: 0,
            ref_idx: [0; 7],
            upscaled_width: 0,
            width: 0,
            height: 0,
            render: (0, 0),
            superres_denom: 8,
            intrabc: false,
            high_precision_mv: false,
            interp_filter: 0,
            motion_switchable: false,
            use_ref_frame_mvs: false,
            disable_frame_end_update_cdf: true,
            tiles: Tiles::default(),
            base_q: 0,
            delta_q: [0; 5],
            qm: None,
            segmentation: Segmentation::default(),
            delta_q_present: false,
            delta_q_res: 0,
            delta_lf_present: false,
            delta_lf_res: 0,
            delta_lf_multi: false,
            coded_lossless: false,
            filter_level: [0; 4],
            sharpness: 0,
            delta_enabled: false,
            delta_update: false,
            ref_deltas: DEFAULT_REF_DELTAS,
            mode_deltas: [0; 2],
            cdef_damping_minus3: 0,
            cdef_bits: 0,
            cdef_y: [0; 8],
            cdef_uv: [0; 8],
            lr_type: [0; 3],
            lr_log2_size: [8; 3],
            tx_mode: 0,
            reference_select: false,
            skip_mode: false,
            skip_mode_frames: [0; 2],
            warped_motion: false,
            reduced_tx_set: false,
            gm_type: [IDENTITY; 8],
            gm: default_gm(),
            gm_invalid: [false; 8],
            grain: FilmGrain::default(),
            bytes: 0,
        }
    }
}

impl FrameHeader {
    pub fn intra(&self) -> bool {
        matches!(self.frame_type, KEY_FRAME | INTRA_ONLY_FRAME)
    }
}

/// One tile's data in a tile group OBU's payload.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TileData {
    pub offset: usize,
    pub size: usize,
    pub row: u16,
    pub col: u16,
}

/// The sequence header in force and the eight reference slots.
#[derive(Default)]
pub(crate) struct Parser {
    pub sequence: Option<Sequence>,
    pub refs: [Option<Saved>; 8],
}

impl Parser {
    /// Forgets the reference pictures; the sequence header stays.
    pub fn reset(&mut self) {
        self.refs = [None; 8];
    }

    fn relative(&self, a: u32, b: u32) -> i32 {
        let bits = self.sequence.map_or(0, |s| s.order_hint_bits);
        if bits == 0 {
            return 0;
        }
        let diff = a as i32 - b as i32;
        let m = 1 << (bits - 1);
        (diff & (m - 1)) - (diff & m)
    }

    /// `uncompressed_header` of a frame header OBU in layer
    /// (`temporal_id`, `spatial_id`). `None` for a header that can't be
    /// read or that needs reference pictures it doesn't have.
    pub fn frame_header(&self, payload: &[u8], temporal_id: u8, spatial_id: u8) -> Option<FrameHeader> {
        let seq = self.sequence.as_ref()?;
        let mut b = Bits::new(payload);
        let mut h = FrameHeader::default();
        let all = 0xffu8;
        if seq.reduced {
            h.showable = false;
        } else {
            if b.bit()? == 1 {
                let index = b.bits(3)? as u8;
                if seq.removal_time_bits > 0 && !seq.equal_picture_interval {
                    b.skip(seq.presentation_time_bits as usize);
                }
                if seq.id_bits > 0 {
                    b.skip(seq.id_bits as usize);
                }
                let saved = self.refs[index as usize]?;
                h.show_existing = Some(index);
                h.frame_type = saved.frame_type;
                h.refresh = if saved.frame_type == KEY_FRAME { all } else { 0 };
                h.grain = saved.grain;
                h.bytes = b.position().div_ceil(8);
                return Some(h);
            }
            h.frame_type = b.bits(2)? as u8;
            h.show = b.bit()? == 1;
            if h.show && seq.removal_time_bits > 0 && !seq.equal_picture_interval {
                b.skip(seq.presentation_time_bits as usize);
            }
            h.showable = if h.show { h.frame_type != KEY_FRAME } else { b.bit()? == 1 };
            h.error_resilient = if h.frame_type == SWITCH_FRAME || (h.frame_type == KEY_FRAME && h.show) { true } else { b.bit()? == 1 };
        }
        let intra = h.intra();
        // Reference state as this frame sees it: a shown keyframe drops it all.
        let mut refs = self.refs;
        if h.frame_type == KEY_FRAME && h.show {
            refs = [None; 8];
        }
        h.disable_cdf_update = b.bit()? == 1;
        h.screen_content = if seq.screen_content == 2 { b.bit()? == 1 } else { seq.screen_content == 1 };
        h.integer_mv = h.screen_content && if seq.integer_mv == 2 { b.bit()? == 1 } else { seq.integer_mv == 1 };
        if intra {
            h.integer_mv = true;
        }
        if seq.id_bits > 0 {
            b.skip(seq.id_bits as usize);
        }
        let size_override = if h.frame_type == SWITCH_FRAME {
            true
        } else if seq.reduced {
            false
        } else {
            b.bit()? == 1
        };
        h.order_hint = b.bits(seq.order_hint_bits)? as u32;
        h.primary_ref = if intra || h.error_resilient { PRIMARY_REF_NONE } else { b.bits(3)? as u8 };
        if seq.removal_time_bits > 0 && b.bit()? == 1 {
            for &(idc, model) in &seq.points[..seq.point_count] {
                if model {
                    let in_temporal = idc >> temporal_id & 1 == 1;
                    let in_spatial = idc >> (spatial_id + 8) & 1 == 1;
                    if idc == 0 || (in_temporal && in_spatial) {
                        b.skip(seq.removal_time_bits as usize);
                    }
                }
            }
        }
        h.refresh = if h.frame_type == SWITCH_FRAME || (h.frame_type == KEY_FRAME && h.show) { all } else { b.bits(8)? as u8 };
        if (!intra || h.refresh != all) && h.error_resilient && seq.order_hint_bits > 0 {
            for slot in refs.iter_mut() {
                let hint = b.bits(seq.order_hint_bits)? as u32;
                if slot.is_some_and(|s| s.order_hint != hint) {
                    // A picture the encoder means isn't there any more.
                    *slot = None;
                }
            }
        }
        if intra {
            self.frame_size(&mut b, seq, &mut h, size_override)?;
            self.render_size(&mut b, &mut h)?;
            if h.screen_content && h.upscaled_width == h.width {
                h.intrabc = b.bit()? == 1;
            }
        } else {
            let mut short = false;
            if seq.order_hint_bits > 0 {
                short = b.bit()? == 1;
                if short {
                    let last = b.bits(3)? as usize;
                    let gold = b.bits(3)? as usize;
                    h.ref_idx = self.frame_refs(&refs, h.order_hint, last, gold)?;
                }
            }
            for idx in &mut h.ref_idx {
                if !short {
                    *idx = b.bits(3)? as u8;
                }
                if seq.id_bits > 0 {
                    b.skip(seq.delta_id_bits as usize);
                }
            }
            // Every reference must be there.
            for &i in &h.ref_idx {
                refs[i as usize]?;
            }
            if size_override && !h.error_resilient {
                let mut found = false;
                for i in 0..7 {
                    if b.bit()? == 1 {
                        let r = refs[h.ref_idx[i] as usize]?;
                        h.upscaled_width = r.upscaled_width;
                        h.width = r.upscaled_width;
                        h.height = r.height;
                        h.render = r.render;
                        found = true;
                        break;
                    }
                }
                if found {
                    self.superres(&mut b, seq, &mut h)?;
                } else {
                    self.frame_size(&mut b, seq, &mut h, size_override)?;
                    self.render_size(&mut b, &mut h)?;
                }
            } else {
                self.frame_size(&mut b, seq, &mut h, size_override)?;
                self.render_size(&mut b, &mut h)?;
            }
            h.high_precision_mv = !h.integer_mv && b.bit()? == 1;
            h.interp_filter = if b.bit()? == 1 { 4 } else { b.bits(2)? as u8 };
            h.motion_switchable = b.bit()? == 1;
            h.use_ref_frame_mvs = !h.error_resilient && seq.ref_frame_mvs && b.bit()? == 1;
        }
        h.disable_frame_end_update_cdf = seq.reduced || h.disable_cdf_update || b.bit()? == 1;

        // What's inherited: from the primary reference, or the defaults.
        let previous = if h.primary_ref == PRIMARY_REF_NONE { None } else { Some(refs[h.ref_idx[h.primary_ref as usize] as usize]?) };
        let prev_gm = previous.map_or_else(default_gm, |p| p.gm);
        if let Some(p) = previous {
            h.ref_deltas = p.ref_deltas;
            h.mode_deltas = p.mode_deltas;
            h.segmentation.features = p.features;
            h.segmentation.data = p.feature_data;
        }

        self.tile_info(&mut b, seq, &mut h)?;
        // quantization_params
        h.base_q = b.bits(8)? as u8;
        let delta = |b: &mut Bits| -> Option<i8> { Some(if b.bit()? == 1 { su(b, 7)? as i8 } else { 0 }) };
        h.delta_q[0] = delta(&mut b)?;
        if seq.planes() > 1 {
            let diff_uv = seq.separate_uv_delta_q && b.bit()? == 1;
            h.delta_q[1] = delta(&mut b)?;
            h.delta_q[2] = delta(&mut b)?;
            if diff_uv {
                h.delta_q[3] = delta(&mut b)?;
                h.delta_q[4] = delta(&mut b)?;
            } else {
                h.delta_q[3] = h.delta_q[1];
                h.delta_q[4] = h.delta_q[2];
            }
        }
        if b.bit()? == 1 {
            let y = b.bits(4)? as u8;
            let u = b.bits(4)? as u8;
            let v = if seq.separate_uv_delta_q { b.bits(4)? as u8 } else { u };
            h.qm = Some([y, u, v]);
        }
        // segmentation_params
        let seg = &mut h.segmentation;
        seg.enabled = b.bit()? == 1;
        if seg.enabled {
            if h.primary_ref == PRIMARY_REF_NONE {
                (seg.update_map, seg.temporal_update, seg.update_data) = (true, false, true);
            } else {
                seg.update_map = b.bit()? == 1;
                seg.temporal_update = seg.update_map && b.bit()? == 1;
                seg.update_data = b.bit()? == 1;
            }
            if seg.update_data {
                for i in 0..8 {
                    seg.features[i] = 0;
                    for j in 0..8 {
                        let mut value = 0;
                        if b.bit()? == 1 {
                            seg.features[i] |= 1 << j;
                            let limit = FEATURE_MAX[j];
                            value = if FEATURE_SIGNED[j] {
                                su(&mut b, 1 + FEATURE_BITS[j])?.clamp(-limit, limit)
                            } else {
                                (b.bits(FEATURE_BITS[j])? as i32).clamp(0, limit)
                            };
                        }
                        seg.data[i][j] = value as i16;
                    }
                }
            }
        } else {
            seg.features = [0; 8];
            seg.data = [[0; 8]; 8];
        }
        // delta_q_params and delta_lf_params
        if h.base_q > 0 {
            h.delta_q_present = b.bit()? == 1;
        }
        if h.delta_q_present {
            h.delta_q_res = b.bits(2)? as u8;
            if !h.intrabc {
                h.delta_lf_present = b.bit()? == 1;
            }
            if h.delta_lf_present {
                h.delta_lf_res = b.bits(2)? as u8;
                h.delta_lf_multi = b.bit()? == 1;
            }
        }
        h.coded_lossless = (0..8).all(|segment| {
            let seg = &h.segmentation;
            let mut q = h.base_q as i32;
            if seg.enabled && seg.features[segment] & 1 != 0 {
                q = (q + seg.data[segment][0] as i32).clamp(0, 255);
            }
            q == 0 && h.delta_q == [0; 5]
        });
        let all_lossless = h.coded_lossless && h.width == h.upscaled_width;
        // loop_filter_params
        if h.coded_lossless || h.intrabc {
            h.ref_deltas = DEFAULT_REF_DELTAS;
            h.mode_deltas = [0; 2];
        } else {
            h.filter_level[0] = b.bits(6)? as u8;
            h.filter_level[1] = b.bits(6)? as u8;
            if seq.planes() > 1 && (h.filter_level[0] != 0 || h.filter_level[1] != 0) {
                h.filter_level[2] = b.bits(6)? as u8;
                h.filter_level[3] = b.bits(6)? as u8;
            }
            h.sharpness = b.bits(3)? as u8;
            h.delta_enabled = b.bit()? == 1;
            if h.delta_enabled {
                h.delta_update = b.bit()? == 1;
                if h.delta_update {
                    for delta in h.ref_deltas.iter_mut().chain(&mut h.mode_deltas) {
                        if b.bit()? == 1 {
                            *delta = su(&mut b, 7)? as i8;
                        }
                    }
                }
            }
        }
        // cdef_params
        if !(h.coded_lossless || h.intrabc || !seq.cdef) {
            h.cdef_damping_minus3 = b.bits(2)? as u8;
            h.cdef_bits = b.bits(2)? as u8;
            for i in 0..1 << h.cdef_bits {
                h.cdef_y[i] = b.bits(4)? as u8 | (b.bits(2)? as u8) << 6;
                if seq.planes() > 1 {
                    h.cdef_uv[i] = b.bits(4)? as u8 | (b.bits(2)? as u8) << 6;
                }
            }
        }
        // lr_params
        if !(all_lossless || h.intrabc || !seq.restoration) {
            let (mut uses, mut chroma) = (false, false);
            for (i, kind) in h.lr_type.iter_mut().take(seq.planes()).enumerate() {
                // NONE, SWITCHABLE, WIENER, SGRPROJ as coded, to their numbers.
                *kind = [0, 3, 1, 2][b.bits(2)? as usize];
                if *kind != 0 {
                    uses = true;
                    chroma |= i > 0;
                }
            }
            if uses {
                let mut shift = b.bit()? as u8;
                if seq.sb128 {
                    shift += 1;
                } else if shift == 1 {
                    shift += b.bit()? as u8;
                }
                let uv_shift = if seq.subsampling == (true, true) && chroma { b.bit()? as u8 } else { 0 };
                h.lr_log2_size = [6 + shift, 6 + shift - uv_shift, 6 + shift - uv_shift];
            }
        }
        // read_tx_mode
        h.tx_mode = if h.coded_lossless { 0 } else if b.bit()? == 1 { 2 } else { 1 };
        h.reference_select = !intra && b.bit()? == 1;
        // skip_mode_params
        let mut skip_allowed = false;
        if !intra && h.reference_select && seq.order_hint_bits > 0 {
            // The nearest reference before the frame and after it: index and hint.
            let mut forward: Option<(usize, u32)> = None;
            let mut backward: Option<(usize, u32)> = None;
            for (i, &idx) in h.ref_idx.iter().enumerate() {
                let hint = refs[idx as usize]?.order_hint;
                let d = self.relative(hint, h.order_hint);
                if d < 0 {
                    if forward.is_none_or(|(_, f)| self.relative(hint, f) > 0) {
                        forward = Some((i, hint));
                    }
                } else if d > 0 && backward.is_none_or(|(_, b)| self.relative(hint, b) < 0) {
                    backward = Some((i, hint));
                }
            }
            let second = match (forward, backward) {
                (Some(_), Some(b)) => Some(b),
                (Some((_, f)), None) => {
                    let mut second: Option<(usize, u32)> = None;
                    for (i, &idx) in h.ref_idx.iter().enumerate() {
                        let hint = refs[idx as usize]?.order_hint;
                        if self.relative(hint, f) < 0 && second.is_none_or(|(_, s)| self.relative(hint, s) > 0) {
                            second = Some((i, hint));
                        }
                    }
                    second
                }
                _ => None,
            };
            if let (Some((a, _)), Some((b, _))) = (forward, second) {
                skip_allowed = true;
                h.skip_mode_frames = [1 + a.min(b) as i8, 1 + a.max(b) as i8];
            }
        }
        h.skip_mode = skip_allowed && b.bit()? == 1;
        h.warped_motion = !(intra || h.error_resilient || !seq.warped_motion) && b.bit()? == 1;
        h.reduced_tx_set = b.bit()? == 1;
        // global_motion_params
        if !intra {
            for r in 1..8 {
                let kind = if b.bit()? == 0 {
                    IDENTITY
                } else if b.bit()? == 1 {
                    ROTZOOM
                } else if b.bit()? == 1 {
                    TRANSLATION
                } else {
                    AFFINE
                };
                h.gm_type[r] = kind;
                let hp = h.high_precision_mv;
                let gm = &mut h.gm[r];
                let param = |b: &mut Bits, gm: &mut [i32; 6], idx: usize| -> Option<()> {
                    gm[idx] = global_param(b, kind, idx, prev_gm[r][idx], hp)?;
                    Some(())
                };
                if kind >= ROTZOOM {
                    param(&mut b, gm, 2)?;
                    param(&mut b, gm, 3)?;
                    if kind == AFFINE {
                        param(&mut b, gm, 4)?;
                        param(&mut b, gm, 5)?;
                    } else {
                        gm[4] = -gm[3];
                        gm[5] = gm[2];
                    }
                }
                if kind >= TRANSLATION {
                    param(&mut b, gm, 0)?;
                    param(&mut b, gm, 1)?;
                }
                h.gm_invalid[r] = kind > TRANSLATION && !shear_valid(&h.gm[r]);
            }
        }
        // film_grain_params
        if seq.film_grain && (h.show || h.showable) && b.bit()? == 1 {
            let g = &mut h.grain;
            g.apply = true;
            g.seed = b.bits(16)? as u16;
            g.update = h.frame_type != INTER_FRAME || b.bit()? == 1;
            if !g.update {
                let from = b.bits(3)? as usize;
                let seed = g.seed;
                *g = refs[from]?.grain;
                g.seed = seed;
                g.update = false;
            } else {
                g.y_count = b.bits(4)? as u8;
                for p in &mut g.y_points[..(g.y_count as usize).min(14)] {
                    *p = [b.bits(8)? as u8, b.bits(8)? as u8];
                }
                g.chroma_from_luma = !seq.mono && b.bit()? == 1;
                if !(seq.mono || g.chroma_from_luma || (seq.subsampling == (true, true) && g.y_count == 0)) {
                    g.cb_count = b.bits(4)? as u8;
                    for p in &mut g.cb_points[..(g.cb_count as usize).min(10)] {
                        *p = [b.bits(8)? as u8, b.bits(8)? as u8];
                    }
                    g.cr_count = b.bits(4)? as u8;
                    for p in &mut g.cr_points[..(g.cr_count as usize).min(10)] {
                        *p = [b.bits(8)? as u8, b.bits(8)? as u8];
                    }
                }
                if g.y_count > 14 || g.cb_count > 10 || g.cr_count > 10 {
                    return None;
                }
                g.scaling_shift_minus8 = b.bits(2)? as u8;
                g.ar_lag = b.bits(2)? as u8;
                let luma = 2 * g.ar_lag as usize * (g.ar_lag as usize + 1);
                let chroma = luma + (g.y_count > 0) as usize;
                if g.y_count > 0 {
                    for c in &mut g.ar_y[..luma] {
                        *c = b.bits(8)? as u8;
                    }
                }
                if g.chroma_from_luma || g.cb_count > 0 {
                    for c in &mut g.ar_cb[..chroma] {
                        *c = b.bits(8)? as u8;
                    }
                }
                if g.chroma_from_luma || g.cr_count > 0 {
                    for c in &mut g.ar_cr[..chroma] {
                        *c = b.bits(8)? as u8;
                    }
                }
                g.ar_shift_minus6 = b.bits(2)? as u8;
                g.scale_shift = b.bits(2)? as u8;
                if g.cb_count > 0 {
                    g.cb_mult = b.bits(8)? as u8;
                    g.cb_luma_mult = b.bits(8)? as u8;
                    g.cb_offset = b.bits(9)? as u16;
                }
                if g.cr_count > 0 {
                    g.cr_mult = b.bits(8)? as u8;
                    g.cr_luma_mult = b.bits(8)? as u8;
                    g.cr_offset = b.bits(9)? as u16;
                }
                g.overlap = b.bit()? == 1;
                g.clip_to_restricted = b.bit()? == 1;
            }
        }
        if b.position() > payload.len() * 8 {
            return None;
        }
        h.bytes = b.position().div_ceil(8);
        Some(h)
    }

    fn frame_size(&self, b: &mut Bits, seq: &Sequence, h: &mut FrameHeader, size_override: bool) -> Option<()> {
        if size_override {
            h.upscaled_width = b.bits(seq.width_bits)? as u32 + 1;
            h.height = b.bits(seq.height_bits)? as u32 + 1;
        } else {
            h.upscaled_width = seq.max_width;
            h.height = seq.max_height;
        }
        self.superres(b, seq, h)
    }

    fn superres(&self, b: &mut Bits, seq: &Sequence, h: &mut FrameHeader) -> Option<()> {
        h.superres_denom = if seq.superres && b.bit()? == 1 { b.bits(3)? as u32 + 9 } else { 8 };
        h.width = (h.upscaled_width * 8 + h.superres_denom / 2) / h.superres_denom;
        Some(())
    }

    fn render_size(&self, b: &mut Bits, h: &mut FrameHeader) -> Option<()> {
        h.render = if b.bit()? == 1 {
            (b.bits(16)? as u32 + 1, b.bits(16)? as u32 + 1)
        } else {
            (h.upscaled_width, h.height)
        };
        Some(())
    }

    /// `set_frame_refs`: the references from LAST and GOLDEN alone.
    fn frame_refs(&self, refs: &[Option<Saved>; 8], order_hint: u32, last: usize, gold: usize) -> Option<[u8; 7]> {
        let bits = self.sequence?.order_hint_bits;
        let mut idx = [-1i32; 7];
        idx[0] = last as i32;
        idx[3] = gold as i32;
        // Empty slots are never picked.
        let mut used = refs.map(|r| r.is_none());
        if used[last] || used[gold] {
            return None;
        }
        used[last] = true;
        used[gold] = true;
        let current = 1i32 << (bits - 1);
        let shifted = refs.map(|r| r.map_or(0, |r| current + self.relative(r.order_hint, order_hint)));
        if shifted[last] >= current || shifted[gold] >= current {
            return None;
        }
        let pick = |used: &[bool; 8], backward: bool, latest: bool| -> Option<usize> {
            let mut best: Option<(usize, i32)> = None;
            for (i, &hint) in shifted.iter().enumerate() {
                if used[i] || (hint >= current) != backward {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some((_, b)) if latest => hint >= b,
                    Some((_, b)) => hint < b,
                };
                if better {
                    best = Some((i, hint));
                }
            }
            best.map(|(i, _)| i)
        };
        // ALTREF, BWDREF, ALTREF2.
        for (at, latest) in [(6, true), (4, false), (5, false)] {
            if let Some(r) = pick(&used, true, latest) {
                idx[at] = r as i32;
                used[r] = true;
            }
        }
        // LAST2, LAST3, BWDREF, ALTREF2, ALTREF from the forward ones left.
        for at in [1, 2, 4, 5, 6] {
            if idx[at] < 0
                && let Some(r) = pick(&used, false, true)
            {
                idx[at] = r as i32;
                used[r] = true;
            }
        }
        let earliest = (0..8).filter(|&i| refs[i].is_some()).min_by_key(|&i| (shifted[i], i)).unwrap_or(last);
        Some(idx.map(|i| if i < 0 { earliest as u8 } else { i as u8 }))
    }

    fn tile_info(&self, b: &mut Bits, seq: &Sequence, h: &mut FrameHeader) -> Option<()> {
        let mi_cols = 2 * h.width.div_ceil(8);
        let mi_rows = 2 * h.height.div_ceil(8);
        let sb_shift = if seq.sb128 { 5 } else { 4 };
        let sb_cols = (mi_cols + (1 << sb_shift) - 1) >> sb_shift;
        let sb_rows = (mi_rows + (1 << sb_shift) - 1) >> sb_shift;
        let sb_size = sb_shift + 2;
        let max_width_sb = 4096 >> sb_size;
        let mut max_area_sb = (4096 * 2304) >> (2 * sb_size);
        let min_cols_log2 = tile_log2(max_width_sb, sb_cols);
        let max_cols_log2 = tile_log2(1, sb_cols.min(64));
        let max_rows_log2 = tile_log2(1, sb_rows.min(64));
        let min_log2 = min_cols_log2.max(tile_log2(max_area_sb, sb_rows * sb_cols));
        let t = &mut h.tiles;
        if b.bit()? == 1 {
            t.cols_log2 = min_cols_log2;
            while t.cols_log2 < max_cols_log2 && b.bit()? == 1 {
                t.cols_log2 += 1;
            }
            let width_sb = (sb_cols + (1 << t.cols_log2) - 1) >> t.cols_log2;
            t.cols = sb_cols.div_ceil(width_sb);
            for i in 0..t.cols as usize {
                t.widths[i] = width_sb.min(sb_cols - i as u32 * width_sb) as u16;
            }
            t.rows_log2 = min_log2.saturating_sub(t.cols_log2);
            while t.rows_log2 < max_rows_log2 && b.bit()? == 1 {
                t.rows_log2 += 1;
            }
            let height_sb = (sb_rows + (1 << t.rows_log2) - 1) >> t.rows_log2;
            t.rows = sb_rows.div_ceil(height_sb);
            for i in 0..t.rows as usize {
                t.heights[i] = height_sb.min(sb_rows - i as u32 * height_sb) as u16;
            }
        } else {
            let (mut widest, mut start, mut i) = (0, 0, 0);
            while start < sb_cols {
                let size = ns(b, (sb_cols - start).min(max_width_sb))? + 1;
                *t.widths.get_mut(i)? = size as u16;
                widest = widest.max(size);
                start += size;
                i += 1;
            }
            t.cols = i as u32;
            t.cols_log2 = tile_log2(1, t.cols);
            max_area_sb = if min_log2 > 0 { (sb_rows * sb_cols) >> (min_log2 + 1) } else { sb_rows * sb_cols };
            let max_height_sb = (max_area_sb / widest).max(1);
            let (mut start, mut i) = (0, 0);
            while start < sb_rows {
                let size = ns(b, (sb_rows - start).min(max_height_sb))? + 1;
                *t.heights.get_mut(i)? = size as u16;
                start += size;
                i += 1;
            }
            t.rows = i as u32;
            t.rows_log2 = tile_log2(1, t.rows);
        }
        if t.cols > 64 || t.rows > 64 {
            return None;
        }
        if t.cols_log2 > 0 || t.rows_log2 > 0 {
            t.context_id = b.bits(t.rows_log2 + t.cols_log2)? as u16;
            t.size_bytes = b.bits(2)? as u32 + 1;
        }
        Some(())
    }

    /// The reference update process after `h` decoded into `slot`; for a
    /// shown keyframe that was decoded before, from its slot.
    pub fn refresh(&mut self, h: &FrameHeader, slot: usize) {
        let saved = match h.show_existing {
            Some(index) => {
                let Some(saved) = self.refs[index as usize] else { return };
                saved
            }
            None => Saved {
                slot,
                frame_type: h.frame_type,
                order_hint: h.order_hint,
                upscaled_width: h.upscaled_width,
                width: h.width,
                height: h.height,
                render: h.render,
                showable: h.showable,
                gm: h.gm,
                ref_deltas: h.ref_deltas,
                mode_deltas: h.mode_deltas,
                features: h.segmentation.features,
                feature_data: h.segmentation.data,
                grain: h.grain,
                bit_depth: self.sequence.map_or(8, |s| s.bit_depth),
            },
        };
        for (i, r) in self.refs.iter_mut().enumerate() {
            if h.refresh >> i & 1 == 1 {
                *r = Some(saved);
            }
        }
    }
}

/// The tiles of a tile group OBU of the frame `h` heads; `true` when it
/// holds the frame's last tile.
pub(crate) fn tile_group(h: &FrameHeader, payload: &[u8], tiles: &mut Vec<TileData>) -> Option<bool> {
    let t = &h.tiles;
    let count = t.cols * t.rows;
    let mut b = Bits::new(payload);
    let (mut start, mut end) = (0, count - 1);
    if count > 1 && b.bit()? == 1 {
        let bits = t.cols_log2 + t.rows_log2;
        start = b.bits(bits)? as u32;
        end = b.bits(bits)? as u32;
    }
    if end >= count || start > end {
        return None;
    }
    let mut at = b.position().div_ceil(8);
    for n in start..=end {
        let size = if n == end {
            payload.len().checked_sub(at)?
        } else {
            let bytes = t.size_bytes as usize;
            let field = payload.get(at..at + bytes)?;
            at += bytes;
            field.iter().rev().fold(0usize, |v, &byte| v << 8 | byte as usize) + 1
        };
        if at + size > payload.len() {
            return None;
        }
        tiles.push(TileData { offset: at, size, row: (n / t.cols) as u16, col: (n % t.cols) as u16 });
        at += size;
    }
    Some(end == count - 1)
}

fn inverse_recenter(r: i32, v: i32) -> i32 {
    if v > 2 * r {
        v
    } else if v & 1 == 1 {
        r - ((v + 1) >> 1)
    } else {
        r + (v >> 1)
    }
}

fn subexp(b: &mut Bits, count: i32) -> Option<i32> {
    let (mut i, mut mk, k) = (0, 0, 3);
    loop {
        let b2 = if i > 0 { k + i - 1 } else { k };
        let a = 1 << b2;
        if count <= mk + 3 * a {
            return Some(ns(b, (count - mk) as u32)? as i32 + mk);
        }
        if b.bit()? == 0 {
            return Some(b.bits(b2 as u32)? as i32 + mk);
        }
        i += 1;
        mk += a;
    }
}

fn global_param(b: &mut Bits, kind: u8, idx: usize, previous: i32, high_precision_mv: bool) -> Option<i32> {
    let (mut abs_bits, mut prec_bits) = (12, 15);
    if idx < 2 {
        if kind == TRANSLATION {
            abs_bits = 9 - !high_precision_mv as u32;
            prec_bits = 3 - !high_precision_mv as u32;
        } else {
            abs_bits = 12;
            prec_bits = 6;
        }
    }
    let prec_diff = WARPEDMODEL_PREC_BITS - prec_bits;
    let (round, sub) = if idx % 3 == 2 { (1 << WARPEDMODEL_PREC_BITS, 1 << prec_bits) } else { (0, 0) };
    let mx = 1i32 << abs_bits;
    let r = (previous >> prec_diff) - sub;
    // decode_signed_subexp_with_ref(-mx, mx + 1, r)
    let (low, high) = (-mx, mx + 1);
    let (count, r) = (high - low, r - low);
    let v = subexp(b, count)?;
    let x = if (r << 1) <= count { inverse_recenter(r, v) } else { count - 1 - inverse_recenter(count - 1 - r, v) };
    Some(((x + low) << prec_diff) + round)
}

/// `Div_Lut`: 2^14 * 256 / (256 + i), rounded.
fn div_lut(i: i64) -> i64 {
    ((1 << 14) * 256 + (256 + i) / 2) / (256 + i)
}

fn round2_signed(x: i64, n: u32) -> i64 {
    if n == 0 {
        return x;
    }
    if x >= 0 { (x + (1 << (n - 1))) >> n } else { -((-x + (1 << (n - 1))) >> n) }
}

/// Whether a warp's shear parameters are usable (`setupShear`).
fn shear_valid(m: &[i32; 6]) -> bool {
    let clamp = |v: i64| v.clamp(-32768, 32767);
    let one = 1i64 << WARPEDMODEL_PREC_BITS;
    // resolve_divisor
    let d = m[2] as i64;
    if d == 0 {
        return false;
    }
    let n = 63 - d.unsigned_abs().leading_zeros();
    let e = d.abs() - (1 << n);
    let f = if n > 8 { round2_signed(e, n - 8) } else { e << (8 - n) };
    let shift = n + 14;
    let factor = if d < 0 { -div_lut(f) } else { div_lut(f) };
    let alpha0 = clamp(m[2] as i64 - one);
    let beta0 = clamp(m[3] as i64);
    let gamma0 = clamp(round2_signed(((m[4] as i64) << WARPEDMODEL_PREC_BITS) * factor, shift));
    let delta0 = clamp(m[5] as i64 - round2_signed(m[3] as i64 * m[4] as i64 * factor, shift) - one);
    let reduce = |v: i64| round2_signed(v, 6) << 6;
    let (alpha, beta, gamma, delta) = (reduce(alpha0), reduce(beta0), reduce(gamma0), reduce(delta0));
    4 * alpha.abs() + 7 * beta.abs() < one && 4 * gamma.abs() + 4 * delta.abs() < one
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn div_lut_matches_the_table_ends() {
        assert_eq!(div_lut(0), 16384);
        assert_eq!(div_lut(1), 16320);
        assert_eq!(div_lut(2), 16257);
        assert_eq!(div_lut(256), 8192);
    }

    #[test]
    fn reads_ns() {
        // n = 5: w = 3, m = 3; values below 3 take 2 bits, the rest 3.
        let data = [0b01_110_111];
        let mut b = Bits::new(&data);
        assert_eq!(ns(&mut b, 5), Some(1));
        assert_eq!(ns(&mut b, 5), Some(3));
        assert_eq!(ns(&mut b, 5), Some(4));
    }

    #[test]
    fn identity_warp_is_valid() {
        assert!(shear_valid(&[0, 0, 1 << 16, 0, 0, 1 << 16]));
        assert!(!shear_valid(&[0, 0, 1 << 16, 1 << 15, 0, 1 << 16]));
    }
}
