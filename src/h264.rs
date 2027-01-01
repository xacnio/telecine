//! H.264 parameter sets and slice headers, as far as a hardware decoder needs
//! them: sizes, picture order, scaling lists and reference marking.

use crate::bitstream::{rbsp, Bits};

pub(crate) const SLICE: u8 = 1;
/// Slice data partitions A, B and C (Extended profile).
pub(crate) const PARTITION_A: u8 = 2;
pub(crate) const PARTITION_B: u8 = 3;
pub(crate) const PARTITION_C: u8 = 4;
pub(crate) const IDR: u8 = 5;
pub(crate) const SPS: u8 = 7;
pub(crate) const PPS: u8 = 8;
pub(crate) const END_OF_SEQUENCE: u8 = 10;

/// 0, unspecified, for an empty unit.
pub(crate) fn nal_type(nal: &[u8]) -> u8 {
    nal.first().map_or(0, |b| b & 0x1f)
}

pub(crate) fn ref_idc(nal: &[u8]) -> u8 {
    nal.first().map_or(0, |b| (b >> 5) & 3)
}

/// A slice, not a data partition.
pub(crate) fn is_slice(kind: u8) -> bool {
    kind == SLICE || kind == IDR
}

/// Default lists in coded (zigzag) order, Tables 7-3 and 7-4.
const INTRA_4X4: [u8; 16] = [6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42];
const INTER_4X4: [u8; 16] = [10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34];
const INTRA_8X8: [u8; 64] = [
    6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23, 23, 23, 23, 23, 23, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27,
    27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31, 31, 31, 31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
];
const INTER_8X8: [u8; 64] = [
    9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21, 21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 24, 24, 24, 24,
    24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27, 27, 27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
];

/// A scaling list as coded in a parameter set.
#[derive(Clone, Debug)]
pub(crate) enum Coded {
    Absent,
    Default,
    List(Vec<u8>),
}

fn scaling_list(b: &mut Bits, size: usize) -> Option<Coded> {
    if b.bit()? == 0 {
        return Some(Coded::Absent);
    }
    let mut list = vec![0u8; size];
    let (mut last, mut next) = (8i32, 8i32);
    for (j, value) in list.iter_mut().enumerate() {
        if next != 0 {
            next = (last + b.se()? + 256).rem_euclid(256);
            if j == 0 && next == 0 {
                return Some(Coded::Default);
            }
        }
        *value = if next == 0 { last } else { next } as u8;
        last = *value as i32;
    }
    Some(Coded::List(list))
}

/// The six 4x4 and six 8x8 lists in coded order, as DXVA takes them.
#[derive(Clone)]
pub(crate) struct Matrices {
    pub l4: [[u8; 16]; 6],
    pub l8: [[u8; 64]; 6],
}

impl Matrices {
    fn flat() -> Self {
        Self { l4: [[16; 16]; 6], l8: [[16; 64]; 6] }
    }

    /// Fills in absent lists by fall-back rule A (`fallback` None) or rule B.
    fn resolve(coded: &[Coded], fallback: Option<&Matrices>) -> Self {
        let mut m = Self::flat();
        for i in 0..6 {
            let default = if i < 3 { INTRA_4X4 } else { INTER_4X4 };
            m.l4[i] = match coded.get(i).unwrap_or(&Coded::Absent) {
                Coded::List(list) => list[..16].try_into().unwrap(),
                Coded::Default => default,
                Coded::Absent if i == 0 || i == 3 => fallback.map_or(default, |f| f.l4[i]),
                Coded::Absent => m.l4[i - 1],
            };
        }
        for i in 0..6 {
            let default = if i % 2 == 0 { INTRA_8X8 } else { INTER_8X8 };
            m.l8[i] = match coded.get(6 + i).unwrap_or(&Coded::Absent) {
                Coded::List(list) => list[..64].try_into().unwrap(),
                Coded::Default => default,
                Coded::Absent if i < 2 => fallback.map_or(default, |f| f.l8[i]),
                Coded::Absent => m.l8[i - 2],
            };
        }
        m
    }
}

#[derive(Clone)]
pub(crate) struct Sps {
    pub level: u8,
    pub chroma_format: u32,
    pub separate_planes: bool,
    /// qpprime_y_zero_transform_bypass_flag: QP'Y 0 codes lossless.
    pub transform_bypass: bool,
    pub bit_depth_luma: u32,
    pub bit_depth_chroma: u32,
    /// Lists after rule A; `None` when the SPS has none (flat).
    pub scaling: Option<Matrices>,
    pub log2_max_frame_num: u32,
    pub poc_type: u32,
    pub log2_max_poc_lsb: u32,
    pub delta_pic_order_always_zero: bool,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub offsets_for_ref_frame: Vec<i32>,
    pub max_num_ref_frames: u32,
    pub width_in_mbs: u32,
    /// Frame height in macroblocks.
    pub height_in_mbs: u32,
    pub frame_mbs_only: bool,
    pub mbaff: bool,
    pub direct_8x8_inference: bool,
    /// Cropping in luma samples: left, right, top, bottom.
    pub crop: [u32; 4],
    pub sample_aspect: (u32, u32),
    pub full_range: bool,
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    pub max_num_reorder: Option<u32>,
    pub max_dec_frame_buffering: Option<u32>,
}

impl Sps {
    pub fn width(&self) -> u32 {
        self.width_in_mbs * 16
    }

    pub fn height(&self) -> u32 {
        self.height_in_mbs * 16
    }

    /// Frames the decoded picture buffer holds, from the level unless the
    /// stream says.
    pub fn dpb_frames(&self) -> u32 {
        let max_mbs = match self.level {
            0..=10 => 396,
            11 => 900,
            12 | 13 | 20 => 2376,
            21 => 4752,
            22 | 30 => 8100,
            31 => 18000,
            32 => 20480,
            40 | 41 => 32768,
            42 => 34816,
            50 => 110400,
            51 | 52 => 184320,
            _ => 696320,
        };
        let frames = (max_mbs / (self.width_in_mbs * self.height_in_mbs).max(1)).clamp(1, 16);
        self.max_dec_frame_buffering.unwrap_or(frames).max(self.max_num_ref_frames).clamp(1, 16)
    }

    /// Pictures that may wait for later ones before they are shown.
    pub fn reorder(&self) -> u32 {
        match self.max_num_reorder {
            Some(n) => n,
            // Type 2 order is decoding order. Baseline can still reorder
            // P frames through POC, so it gets the full buffer too.
            None if self.poc_type == 2 => 0,
            None => self.dpb_frames(),
        }
    }
}

fn hrd(b: &mut Bits) -> Option<()> {
    let count = b.ue_max(31)? + 1;
    b.skip(8);
    for _ in 0..count {
        b.ue()?;
        b.ue()?;
        b.skip(1);
    }
    b.skip(20);
    Some(())
}

fn vui(b: &mut Bits, sps: &mut Sps) -> Option<()> {
    let signal = crate::bitstream::signal(b)?;
    (sps.sample_aspect, sps.full_range, sps.primaries, sps.transfer, sps.matrix) =
        (signal.sample_aspect, signal.full_range, signal.primaries, signal.transfer, signal.matrix);
    if b.bit()? == 1 {
        b.ue()?;
        b.ue()?;
    }
    if b.bit()? == 1 {
        b.skip(65);
    }
    let nal_hrd = b.bit()? == 1;
    if nal_hrd {
        hrd(b)?;
    }
    let vcl_hrd = b.bit()? == 1;
    if vcl_hrd {
        hrd(b)?;
    }
    if nal_hrd || vcl_hrd {
        b.skip(1);
    }
    b.skip(1);
    if b.bit()? == 1 {
        b.skip(1);
        for _ in 0..4 {
            b.ue()?;
        }
        sps.max_num_reorder = Some(b.ue()?);
        sps.max_dec_frame_buffering = Some(b.ue()?);
    }
    Some(())
}

/// `(id, set)` of an SPS NAL unit.
pub(crate) fn sps(nal: &[u8]) -> Option<(u32, Sps)> {
    let data = rbsp(nal.get(1..)?);
    let b = &mut Bits::new(&data);
    let profile = b.bits(8)? as u8;
    b.skip(8);
    let level = b.bits(8)? as u8;
    let id = b.ue()?;
    let (mut chroma_format, mut separate_planes, mut bit_depth_luma, mut bit_depth_chroma) = (1, false, 8, 8);
    let mut transform_bypass = false;
    let mut scaling = None;
    if matches!(profile, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
        chroma_format = b.ue()?;
        if chroma_format == 3 {
            separate_planes = b.bit()? == 1;
        }
        bit_depth_luma = b.ue_max(6)? + 8;
        bit_depth_chroma = b.ue_max(6)? + 8;
        transform_bypass = b.bit()? == 1;
        if b.bit()? == 1 {
            let count = if chroma_format == 3 { 12 } else { 8 };
            let mut coded = Vec::with_capacity(count);
            for i in 0..count {
                coded.push(scaling_list(b, if i < 6 { 16 } else { 64 })?);
            }
            scaling = Some(Matrices::resolve(&coded, None));
        }
    }
    let log2_max_frame_num = b.ue_max(12)? + 4;
    let poc_type = b.ue()?;
    let (mut log2_max_poc_lsb, mut delta_pic_order_always_zero) = (4, false);
    let (mut offset_for_non_ref_pic, mut offset_for_top_to_bottom_field, mut offsets_for_ref_frame) = (0, 0, Vec::new());
    match poc_type {
        0 => log2_max_poc_lsb = b.ue_max(12)? + 4,
        1 => {
            delta_pic_order_always_zero = b.bit()? == 1;
            offset_for_non_ref_pic = b.se()?;
            offset_for_top_to_bottom_field = b.se()?;
            let count = b.ue()?;
            if count > 255 {
                return None;
            }
            for _ in 0..count {
                offsets_for_ref_frame.push(b.se()?);
            }
        }
        2 => {}
        _ => return None,
    }
    let max_num_ref_frames = b.ue()?;
    b.skip(1);
    // Level 6.2 allows at most 1055 macroblocks a side.
    let width_in_mbs = b.ue_max(1054)? + 1;
    let map_units = b.ue_max(1054)? + 1;
    let frame_mbs_only = b.bit()? == 1;
    let mbaff = !frame_mbs_only && b.bit()? == 1;
    let direct_8x8_inference = b.bit()? == 1;
    let height_in_mbs = map_units * if frame_mbs_only { 1 } else { 2 };
    let mut crop = [0; 4];
    if b.bit()? == 1 {
        let (unit_x, unit_y) = match chroma_format {
            1 => (2, 2),
            2 => (2, 1),
            _ => (1, 1),
        };
        let unit_y = unit_y * if frame_mbs_only { 1 } else { 2 };
        for (i, c) in crop.iter_mut().enumerate() {
            *c = b.ue_max(1 << 14)? * if i < 2 { unit_x } else { unit_y };
        }
    }
    let mut sps = Sps {
        level,
        chroma_format,
        separate_planes,
        transform_bypass,
        bit_depth_luma,
        bit_depth_chroma,
        scaling,
        log2_max_frame_num,
        poc_type,
        log2_max_poc_lsb,
        delta_pic_order_always_zero,
        offset_for_non_ref_pic,
        offset_for_top_to_bottom_field,
        offsets_for_ref_frame,
        max_num_ref_frames,
        width_in_mbs,
        height_in_mbs,
        frame_mbs_only,
        mbaff,
        direct_8x8_inference,
        crop,
        sample_aspect: (1, 1),
        full_range: false,
        primaries: 2,
        transfer: 2,
        matrix: 2,
        max_num_reorder: None,
        max_dec_frame_buffering: None,
    };
    if b.bit()? == 1 {
        // A broken VUI loses only the reorder hint.
        let mut parsed = sps.clone();
        if vui(b, &mut parsed).is_some() {
            sps = parsed;
        }
    }
    Some((id, sps))
}

#[derive(Clone)]
pub(crate) struct Pps {
    pub sps: u32,
    pub cabac: bool,
    pub bottom_field_pic_order_in_frame_present: bool,
    pub num_ref_idx_l0_minus1: u32,
    pub num_ref_idx_l1_minus1: u32,
    pub weighted_pred: bool,
    pub weighted_bipred_idc: u32,
    pub init_qp_minus26: i32,
    pub init_qs_minus26: i32,
    pub chroma_qp_index_offset: i32,
    pub second_chroma_qp_index_offset: i32,
    pub deblocking_filter_control_present: bool,
    pub constrained_intra_pred: bool,
    pub redundant_pic_cnt_present: bool,
    pub transform_8x8: bool,
    /// Lists as coded; empty when the PPS has none.
    pub scaling: Vec<Coded>,
    /// Slice groups (FMO), when there are more than one.
    pub slice_groups: Option<std::sync::Arc<SliceGroups>>,
}

/// How a PPS divides pictures into slice groups.
#[derive(Clone, Debug, Default)]
pub(crate) struct SliceGroups {
    pub count: u32,
    /// slice_group_map_type, 0 to 6.
    pub map_type: u32,
    /// run_length_minus1 of each group (type 0).
    pub run_length_minus1: Vec<u32>,
    /// top_left and bottom_right of each group but the last (type 2).
    pub rects: Vec<(u32, u32)>,
    /// slice_group_change_direction_flag and SliceGroupChangeRate (types 3 to 5).
    pub change_direction: bool,
    pub change_rate: u32,
    /// slice_group_id of each map unit (type 6).
    pub ids: Vec<u8>,
}

impl Pps {
    /// The lists a picture uses, from this PPS over `sps`.
    pub fn matrices(&self, sps: &Sps) -> Matrices {
        // Rule B falls back to the SPS lists, rule A (no SPS lists) to the defaults.
        if self.scaling.is_empty() {
            sps.scaling.clone().unwrap_or_else(Matrices::flat)
        } else {
            Matrices::resolve(&self.scaling, sps.scaling.as_ref())
        }
    }
}

/// Whether bits remain before the RBSP stop bit.
fn more_data(b: &Bits, data: &[u8]) -> bool {
    let Some(last) = data.iter().rposition(|&x| x != 0) else {
        return false;
    };
    let stop = last * 8 + 7 - data[last].trailing_zeros() as usize;
    b.position() < stop
}

/// `(id, set)` of a PPS NAL unit. FMO (slice groups) is refused.
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn pps(nal: &[u8]) -> Option<(u32, Pps)> {
    pps_for(nal, 1).filter(|p| p.1.slice_groups.is_none())
}

fn slice_groups(b: &mut Bits) -> Option<Option<SliceGroups>> {
    let count = b.ue_max(7)? + 1;
    if count == 1 {
        return Some(None);
    }
    let mut g = SliceGroups { count, map_type: b.ue_max(6)?, change_rate: 1, ..Default::default() };
    match g.map_type {
        0 => {
            for _ in 0..count {
                g.run_length_minus1.push(b.ue()?);
            }
        }
        2 => {
            for _ in 1..count {
                g.rects.push((b.ue()?, b.ue()?));
            }
        }
        3..=5 => {
            g.change_direction = b.bit()? == 1;
            g.change_rate = b.ue()?.checked_add(1)?;
        }
        6 => {
            let units = b.ue_max(1 << 22)? + 1;
            let size = 32 - (count - 1).leading_zeros();
            for _ in 0..units {
                g.ids.push(b.bits(size)? as u8);
            }
        }
        _ => {}
    }
    Some(Some(g))
}

/// [`pps`] for a sequence of chroma_format_idc `chroma_format`, which
/// decides how many 8x8 scaling lists the PPS codes; slice groups taken.
pub(crate) fn pps_for(nal: &[u8], chroma_format: u32) -> Option<(u32, Pps)> {
    let data = rbsp(nal.get(1..)?);
    let b = &mut Bits::new(&data);
    let id = b.ue()?;
    let sps = b.ue()?;
    let cabac = b.bit()? == 1;
    let bottom_field_pic_order_in_frame_present = b.bit()? == 1;
    let slice_groups = slice_groups(b)?.map(std::sync::Arc::new);
    let num_ref_idx_l0_minus1 = b.ue()?;
    let num_ref_idx_l1_minus1 = b.ue()?;
    let weighted_pred = b.bit()? == 1;
    let weighted_bipred_idc = b.bits(2)? as u32;
    let init_qp_minus26 = b.se()?;
    let init_qs_minus26 = b.se()?;
    let chroma_qp_index_offset = b.se()?;
    let deblocking_filter_control_present = b.bit()? == 1;
    let constrained_intra_pred = b.bit()? == 1;
    let redundant_pic_cnt_present = b.bit()? == 1;
    let mut pps = Pps {
        sps,
        cabac,
        bottom_field_pic_order_in_frame_present,
        num_ref_idx_l0_minus1,
        num_ref_idx_l1_minus1,
        weighted_pred,
        weighted_bipred_idc,
        init_qp_minus26,
        init_qs_minus26,
        chroma_qp_index_offset,
        second_chroma_qp_index_offset: chroma_qp_index_offset,
        deblocking_filter_control_present,
        constrained_intra_pred,
        redundant_pic_cnt_present,
        transform_8x8: false,
        scaling: Vec::new(),
        slice_groups,
    };
    if more_data(b, &data) {
        pps.transform_8x8 = b.bit()? == 1;
        if b.bit()? == 1 {
            let count = 6 + if !pps.transform_8x8 { 0 } else if chroma_format == 3 { 6 } else { 2 };
            for i in 0..count {
                pps.scaling.push(scaling_list(b, if i < 6 { 16 } else { 64 })?);
            }
        }
        pps.second_chroma_qp_index_offset = b.se()?;
    }
    Some((id, pps))
}

/// The start of a slice header: first macroblock, slice type and PPS id.
pub(crate) fn slice_start(nal: &[u8]) -> Option<(u32, u32, u32)> {
    let data = rbsp(nal.get(1..nal.len().min(16))?);
    let b = &mut Bits::new(&data);
    Some((b.ue()?, b.ue()? % 5, b.ue()?))
}

/// colour_plane_id of a slice whose sequence codes the colour planes apart.
pub(crate) fn colour_plane(nal: &[u8]) -> Option<u32> {
    let data = rbsp(nal.get(1..nal.len().min(16))?);
    let b = &mut Bits::new(&data);
    for _ in 0..3 {
        b.ue()?;
    }
    Some(b.bits(2)? as u32)
}

pub(crate) const P: u32 = 0;
pub(crate) const B: u32 = 1;
pub(crate) const I: u32 = 2;
pub(crate) const SP: u32 = 3;
pub(crate) const SI: u32 = 4;

/// A memory management control operation: kind and its two values.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mmco {
    pub op: u32,
    pub pic_num_diff: u32,
    pub long_term: u32,
}

/// Explicit prediction weights (`pred_weight_table`). Entries the stream
/// leaves out are `None`: weight `1 << denom`, offset 0.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Weights {
    pub luma_log2_denom: u32,
    pub chroma_log2_denom: u32,
    /// Luma weight and offset for each reference of list 0 and list 1.
    pub luma: [Vec<Option<(i32, i32)>>; 2],
    /// Cb and Cr weight and offset for each reference of list 0 and list 1.
    pub chroma: [Vec<Option<ChromaWeight>>; 2],
}

/// Weight and offset of Cb, then of Cr.
pub(crate) type ChromaWeight = [(i32, i32); 2];

/// A slice header.
#[derive(Clone, Debug, Default)]
pub(crate) struct Slice {
    #[cfg_attr(windows, allow(dead_code))]
    pub first_mb: u32,
    /// `slice_type` modulo 5: P, B, I, SP or SI.
    pub kind: u32,
    pub frame_num: u32,
    pub field: bool,
    pub bottom: bool,
    /// colour_plane_id of a sequence whose colour planes are coded apart.
    pub colour_plane: u32,
    pub idr_pic_id: u32,
    pub poc_lsb: u32,
    pub delta_poc_bottom: i32,
    pub delta_poc: [i32; 2],
    /// Above 0 for a redundant coded picture's slices.
    pub redundant_pic_cnt: u32,
    pub direct_spatial_mv_pred: bool,
    /// `num_ref_idx_l0_active_minus1` and `num_ref_idx_l1_active_minus1`,
    /// overridden or from the PPS.
    pub num_ref_idx_minus1: [u32; 2],
    /// Reference list modifications of list 0 and list 1:
    /// `modification_of_pic_nums_idc` and the number that follows it.
    pub modifications: [Vec<(u32, u32)>; 2],
    pub weights: Option<Weights>,
    pub long_term_reference: bool,
    /// Present when adaptive marking is on.
    pub mmco: Option<Vec<Mmco>>,
    pub cabac_init_idc: u32,
    pub qp_delta: i32,
    pub disable_deblocking_filter_idc: u32,
    pub alpha_offset_div2: i32,
    pub beta_offset_div2: i32,
    /// sp_for_switch_flag and slice_qs_delta of SP and SI slices.
    pub sp_for_switch: bool,
    pub qs_delta: i32,
    /// slice_group_change_cycle of slice group map types 3 to 5.
    pub slice_group_change_cycle: u32,
    /// slice_id of a data partition A.
    pub slice_id: u32,
    /// Bits before `slice_data()`, the NAL header byte included, counted
    /// without emulation prevention bytes.
    pub header_bits: u32,
}

/// The header of a data partition B or C.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Partition {
    pub slice_id: u32,
    pub colour_plane: u32,
    pub redundant_pic_cnt: u32,
    /// Bits before `slice_data()`, as [`Slice::header_bits`] counts them.
    pub header_bits: u32,
}

/// Reads the header of a data partition B or C.
pub(crate) fn partition(nal: &[u8], sps: &Sps, pps: &Pps) -> Option<Partition> {
    let data = rbsp(nal.get(1..nal.len().min(16))?);
    let b = &mut Bits::new(&data);
    let slice_id = b.ue()?;
    let colour_plane = if sps.separate_planes { b.bits(2)? as u32 } else { 0 };
    let redundant_pic_cnt = if pps.redundant_pic_cnt_present { b.ue()? } else { 0 };
    if b.position() > data.len() * 8 {
        return None;
    }
    Some(Partition { slice_id, colour_plane, redundant_pic_cnt, header_bits: 8 + b.position() as u32 })
}

fn modifications(b: &mut Bits) -> Option<Vec<(u32, u32)>> {
    let mut ops = Vec::new();
    if b.bit()? == 1 {
        loop {
            match b.ue()? {
                3 => break,
                idc if idc > 5 || ops.len() > 32 => return None,
                idc => ops.push((idc, b.ue()?)),
            }
        }
    }
    Some(ops)
}

fn weights(b: &mut Bits, count: u32, chroma: bool, w: &mut Weights, list: usize) -> Option<()> {
    for _ in 0..count {
        let luma = if b.bit()? == 1 { Some((b.se()?, b.se()?)) } else { None };
        let chroma = if chroma && b.bit()? == 1 { Some([(b.se()?, b.se()?), (b.se()?, b.se()?)]) } else { None };
        w.luma[list].push(luma);
        w.chroma[list].push(chroma);
    }
    Some(())
}

/// Parses a slice header, of a slice or of a data partition A (with its
/// slice_id).
pub(crate) fn slice(nal: &[u8], sps: &Sps, pps: &Pps) -> Option<Slice> {
    let idr = nal_type(nal) == IDR;
    let data = rbsp(nal.get(1..)?);
    let b = &mut Bits::new(&data);
    let mut slice = Slice { first_mb: b.ue()?, kind: b.ue()? % 5, ..Default::default() };
    let kind = slice.kind;
    b.ue()?;
    if sps.separate_planes {
        slice.colour_plane = b.bits(2)? as u32;
    }
    slice.frame_num = b.bits(sps.log2_max_frame_num)? as u32;
    if !sps.frame_mbs_only {
        slice.field = b.bit()? == 1;
        if slice.field {
            slice.bottom = b.bit()? == 1;
        }
    }
    if idr {
        slice.idr_pic_id = b.ue()?;
    }
    if sps.poc_type == 0 {
        slice.poc_lsb = b.bits(sps.log2_max_poc_lsb)? as u32;
        if pps.bottom_field_pic_order_in_frame_present && !slice.field {
            slice.delta_poc_bottom = b.se()?;
        }
    }
    if sps.poc_type == 1 && !sps.delta_pic_order_always_zero {
        slice.delta_poc[0] = b.se()?;
        if pps.bottom_field_pic_order_in_frame_present && !slice.field {
            slice.delta_poc[1] = b.se()?;
        }
    }
    if pps.redundant_pic_cnt_present {
        slice.redundant_pic_cnt = b.ue()?;
    }
    if kind == B {
        slice.direct_spatial_mv_pred = b.bit()? == 1;
    }
    let (mut l0, mut l1) = (pps.num_ref_idx_l0_minus1, pps.num_ref_idx_l1_minus1);
    if kind == P || kind == SP || kind == B {
        if b.bit()? == 1 {
            l0 = b.ue()?;
            if kind == B {
                l1 = b.ue()?;
            }
        }
        if l0 > 31 || l1 > 31 {
            return None;
        }
    }
    slice.num_ref_idx_minus1 = [l0, l1];
    if kind != I && kind != SI {
        slice.modifications[0] = modifications(b)?;
        if kind == B {
            slice.modifications[1] = modifications(b)?;
        }
    }
    if (pps.weighted_pred && (kind == P || kind == SP)) || (pps.weighted_bipred_idc == 1 && kind == B) {
        let chroma = sps.chroma_format != 0 && !sps.separate_planes;
        let mut w = Weights { luma_log2_denom: b.ue_max(7)?, ..Default::default() };
        if chroma {
            w.chroma_log2_denom = b.ue_max(7)?;
        }
        weights(b, l0 + 1, chroma, &mut w, 0)?;
        if kind == B {
            weights(b, l1 + 1, chroma, &mut w, 1)?;
        }
        slice.weights = Some(w);
    }
    if ref_idc(nal) != 0 {
        if idr {
            b.skip(1);
            slice.long_term_reference = b.bit()? == 1;
        } else if b.bit()? == 1 {
            let mut ops = Vec::new();
            loop {
                let op = b.ue()?;
                if op == 0 || ops.len() > 66 {
                    break;
                }
                let mut mmco = Mmco { op, pic_num_diff: 0, long_term: 0 };
                if op == 1 || op == 3 {
                    mmco.pic_num_diff = b.ue()?;
                }
                if op == 2 {
                    mmco.long_term = b.ue()?;
                }
                if op == 3 || op == 6 || op == 4 {
                    mmco.long_term = b.ue()?;
                }
                ops.push(mmco);
            }
            slice.mmco = Some(ops);
        }
    }
    if pps.cabac && kind != I && kind != SI {
        slice.cabac_init_idc = b.ue_max(2)?;
    }
    slice.qp_delta = b.se()?;
    if kind == SP || kind == SI {
        if kind == SP {
            slice.sp_for_switch = b.bit()? == 1;
        }
        slice.qs_delta = b.se()?;
    }
    if pps.deblocking_filter_control_present {
        slice.disable_deblocking_filter_idc = b.ue_max(2)?;
        if slice.disable_deblocking_filter_idc != 1 {
            slice.alpha_offset_div2 = b.se()?;
            slice.beta_offset_div2 = b.se()?;
        }
    }
    if let Some(g) = pps.slice_groups.as_deref()
        && (3..=5).contains(&g.map_type)
    {
        // Ceil(Log2(PicSizeInMapUnits / SliceGroupChangeRate + 1)) bits.
        let units = sps.width_in_mbs as u64 * (sps.height_in_mbs / (2 - sps.frame_mbs_only as u32)) as u64;
        let rate = g.change_rate as u64;
        let size = (0..32).find(|&n| rate << n >= units + rate).unwrap_or(32);
        slice.slice_group_change_cycle = b.bits(size)? as u32;
    }
    if nal_type(nal) == PARTITION_A {
        slice.slice_id = b.ue()?;
    }
    // Past the end means a cut header.
    if b.position() > data.len() * 8 {
        return None;
    }
    slice.header_bits = 8 + b.position() as u32;
    Some(slice)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn falls_back_by_rule_a() {
        let coded = [Coded::List(vec![7; 16]), Coded::Absent, Coded::Absent, Coded::Absent, Coded::Default, Coded::Absent];
        let m = Matrices::resolve(&coded, None);
        assert_eq!(m.l4[1], [7; 16]);
        assert_eq!(m.l4[2], [7; 16]);
        assert_eq!(m.l4[3], INTER_4X4);
        assert_eq!(m.l4[5], INTER_4X4);
        assert_eq!(m.l8[0], INTRA_8X8);
        assert_eq!(m.l8[1], INTER_8X8);
    }
}
