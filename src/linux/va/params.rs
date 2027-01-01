//! VA-API's parameter buffers for the pictures `hwdec` hands over. Slices
//! go in one at a time: a parameter buffer, then a data buffer holding the
//! NAL unit without its start code, or an MPEG-2 slice with its own.

use std::ops::Range;

use super::super::va_ffi::*;
use crate::hwdec::{h264, hevc, mpeg2, vp8, vp9};

/// A slice's parameters and where its data is in the picture's.
pub(super) struct SliceParams<T> {
    pub params: T,
    pub data: Range<usize>,
}

pub(super) struct H264 {
    pub picture: VAPictureParameterBufferH264,
    pub matrix: VAIQMatrixBufferH264,
    pub slices: Vec<SliceParams<VASliceParameterBufferH264>>,
}

/// Coded order to raster order for 4x4 blocks (Table 8-12, frames).
const ZIGZAG_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Coded order to raster order for 8x8 blocks (Table 8-13, frames).
const ZIGZAG_8X8: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47,
    55, 62, 63,
];

fn flag(b: bool, shift: u32) -> u32 {
    (b as u32) << shift
}

/// Everything VA-API needs to decode an H.264 picture. `surface` gives the
/// surface of a slot.
pub(super) fn h264(picture: &h264::Picture, surface: &dyn Fn(usize) -> VASurfaceID) -> Box<H264> {
    let (sps, pps, header) = (&picture.sps, &picture.pps, &picture.header);
    let reference = |r: &h264::RefFrame| VAPictureH264 {
        picture_id: surface(r.slot),
        frame_idx: r.frame_num,
        flags: if r.long_term { VA_PICTURE_H264_LONG_TERM_REFERENCE } else { VA_PICTURE_H264_SHORT_TERM_REFERENCE },
        TopFieldOrderCnt: r.top,
        BottomFieldOrderCnt: r.bottom,
        va_reserved: [0; VA_PADDING_LOW],
    };

    let long_term = header.long_term_reference || header.mmco.iter().flatten().any(|m| m.op == 6);
    let mut p = zeroed::<VAPictureParameterBufferH264>();
    p.CurrPic = VAPictureH264 {
        picture_id: surface(picture.slot),
        frame_idx: header.frame_num,
        flags: match (picture.reference, long_term) {
            (false, _) => 0,
            (true, false) => VA_PICTURE_H264_SHORT_TERM_REFERENCE,
            (true, true) => VA_PICTURE_H264_LONG_TERM_REFERENCE,
        },
        TopFieldOrderCnt: picture.top,
        BottomFieldOrderCnt: picture.bottom,
        va_reserved: [0; VA_PADDING_LOW],
    };
    p.ReferenceFrames = [VAPictureH264::INVALID; 16];
    for (to, r) in p.ReferenceFrames.iter_mut().zip(&picture.refs) {
        *to = reference(r);
    }
    p.picture_width_in_mbs_minus1 = (sps.width_in_mbs - 1) as u16;
    p.picture_height_in_mbs_minus1 = (sps.height_in_mbs - 1) as u16;
    p.bit_depth_luma_minus8 = (sps.bit_depth_luma - 8) as u8;
    p.bit_depth_chroma_minus8 = (sps.bit_depth_chroma - 8) as u8;
    p.num_ref_frames = sps.max_num_ref_frames as u8;
    p.seq_fields = sps.chroma_format
        | flag(sps.frame_mbs_only, 4)
        | flag(sps.mbaff, 5)
        | flag(sps.direct_8x8_inference, 6)
        | flag(sps.level >= 31, 7)
        | (sps.log2_max_frame_num - 4) << 8
        | sps.poc_type << 12
        | (sps.log2_max_poc_lsb - 4) << 14
        | flag(sps.delta_pic_order_always_zero, 18);
    p.pic_init_qp_minus26 = pps.init_qp_minus26 as i8;
    p.pic_init_qs_minus26 = pps.init_qs_minus26 as i8;
    p.chroma_qp_index_offset = pps.chroma_qp_index_offset as i8;
    p.second_chroma_qp_index_offset = pps.second_chroma_qp_index_offset as i8;
    p.pic_fields = flag(pps.cabac, 0)
        | flag(pps.weighted_pred, 1)
        | pps.weighted_bipred_idc << 2
        | flag(pps.transform_8x8, 4)
        | flag(pps.constrained_intra_pred, 6)
        | flag(pps.bottom_field_pic_order_in_frame_present, 7)
        | flag(pps.deblocking_filter_control_present, 8)
        | flag(pps.redundant_pic_cnt_present, 9)
        | flag(picture.reference, 10);
    p.frame_num = header.frame_num as u16;

    // VA-API takes the lists in raster order.
    let m = pps.matrices(sps);
    let mut matrix = zeroed::<VAIQMatrixBufferH264>();
    for (to, from) in matrix.ScalingList4x4.iter_mut().zip(&m.l4) {
        for (i, &v) in from.iter().enumerate() {
            to[ZIGZAG_4X4[i]] = v;
        }
    }
    for (to, from) in matrix.ScalingList8x8.iter_mut().zip(&m.l8) {
        for (i, &v) in from.iter().enumerate() {
            to[ZIGZAG_8X8[i]] = v;
        }
    }

    let slices = picture
        .slices
        .iter()
        .filter_map(|unit| {
            let s = unit.header.as_ref()?;
            let mut v = zeroed::<VASliceParameterBufferH264>();
            v.slice_data_size = unit.len as u32;
            v.slice_data_offset = 0;
            v.slice_data_flag = VA_SLICE_DATA_FLAG_ALL;
            v.slice_data_bit_offset = s.header_bits as u16;
            v.first_mb_in_slice = s.first_mb as u16;
            v.slice_type = s.kind as u8;
            v.direct_spatial_mv_pred_flag = s.direct_spatial_mv_pred as u8;
            let lists = match s.kind {
                crate::h264::B => 2,
                crate::h264::P | crate::h264::SP => 1,
                _ => 0,
            };
            if lists > 0 {
                v.num_ref_idx_l0_active_minus1 = s.num_ref_idx_minus1[0] as u8;
            }
            if lists > 1 {
                v.num_ref_idx_l1_active_minus1 = s.num_ref_idx_minus1[1] as u8;
            }
            v.cabac_init_idc = s.cabac_init_idc as u8;
            v.slice_qp_delta = s.qp_delta as i8;
            v.disable_deblocking_filter_idc = s.disable_deblocking_filter_idc as u8;
            v.slice_alpha_c0_offset_div2 = s.alpha_offset_div2 as i8;
            v.slice_beta_offset_div2 = s.beta_offset_div2 as i8;
            v.RefPicList0 = [VAPictureH264::INVALID; 32];
            v.RefPicList1 = [VAPictureH264::INVALID; 32];
            for (l, to) in [&mut v.RefPicList0, &mut v.RefPicList1].into_iter().enumerate().take(lists) {
                for (to, from) in to.iter_mut().zip(&unit.lists[l]) {
                    if let Some(r) = from.and_then(|i| picture.refs.get(i)) {
                        *to = reference(r);
                    }
                }
            }
            // Every entry has a weight: the default where the stream gives none.
            let none = crate::h264::Weights::default();
            let w = s.weights.as_ref().unwrap_or(&none);
            v.luma_log2_weight_denom = w.luma_log2_denom as u8;
            v.chroma_log2_weight_denom = w.chroma_log2_denom as u8;
            let (luma, chroma) = (1i32 << w.luma_log2_denom, 1i32 << w.chroma_log2_denom);
            for l in if lists > 0 { 0..2 } else { 0..0 } {
                let luma_flag = w.luma[l].iter().any(Option::is_some);
                let chroma_flag = w.chroma[l].iter().any(Option::is_some);
                let (mut lw, mut lo) = ([0i16; 32], [0i16; 32]);
                let (mut cw, mut co) = ([[0i16; 2]; 32], [[0i16; 2]; 32]);
                for i in 0..32 {
                    let (weight, offset) = w.luma[l].get(i).copied().flatten().unwrap_or((luma, 0));
                    (lw[i], lo[i]) = (weight as i16, offset as i16);
                    let c = w.chroma[l].get(i).copied().flatten().unwrap_or([(chroma, 0); 2]);
                    cw[i] = c.map(|(weight, _)| weight as i16);
                    co[i] = c.map(|(_, offset)| offset as i16);
                }
                if l == 0 {
                    v.luma_weight_l0_flag = luma_flag as u8;
                    v.chroma_weight_l0_flag = chroma_flag as u8;
                    (v.luma_weight_l0, v.luma_offset_l0, v.chroma_weight_l0, v.chroma_offset_l0) = (lw, lo, cw, co);
                } else {
                    v.luma_weight_l1_flag = luma_flag as u8;
                    v.chroma_weight_l1_flag = chroma_flag as u8;
                    (v.luma_weight_l1, v.luma_offset_l1, v.chroma_weight_l1, v.chroma_offset_l1) = (lw, lo, cw, co);
                }
            }
            Some(SliceParams { params: v, data: unit.at..unit.at + unit.len })
        })
        .collect();
    Box::new(H264 { picture: p, matrix, slices })
}

pub(super) struct Hevc {
    pub picture: VAPictureParameterBufferHEVC,
    /// Present when the stream has scaling lists.
    pub matrix: Option<VAIQMatrixBufferHEVC>,
    pub slices: Vec<SliceParams<VASliceParameterBufferHEVC>>,
}

/// Tile column widths or row heights in CTBs, minus 1 (6.5.1).
fn tile_sizes<const N: usize>(count_minus1: u32, uniform: bool, coded: &[u32], total: u32) -> [u16; N] {
    let mut out = [0u16; N];
    let count = (count_minus1 + 1).min(N as u32);
    for i in 0..count {
        let size = if uniform {
            (i + 1) * total / count - i * total / count
        } else if i + 1 < count {
            coded.get(i as usize).copied().unwrap_or(1)
        } else {
            total.saturating_sub(coded.iter().take(i as usize).sum::<u32>()).max(1)
        };
        out[i as usize] = size.saturating_sub(1) as u16;
    }
    out
}

/// The raster position of each coefficient of a block in up-right
/// diagonal order (6.5.3).
fn diagonal_scan<const N: usize>(size: usize) -> [usize; N] {
    let mut scan = [0; N];
    let mut i = 0;
    for line in 0..2 * size - 1 {
        for x in 0..=line {
            let y = line - x;
            if x < size && y < size {
                scan[i] = y * size + x;
                i += 1;
            }
        }
    }
    scan
}

/// Everything VA-API needs to decode an HEVC picture.
pub(super) fn hevc(picture: &hevc::Picture, surface: &dyn Fn(usize) -> VASurfaceID) -> Box<Hevc> {
    let (sps, pps, header) = (&picture.sps, &picture.pps, &picture.header);
    let mut p = zeroed::<VAPictureParameterBufferHEVC>();
    p.CurrPic = VAPictureHEVC {
        picture_id: surface(picture.slot),
        pic_order_cnt: picture.poc,
        flags: 0,
        va_reserved: [0; VA_PADDING_LOW],
    };
    p.ReferenceFrames = [VAPictureHEVC::INVALID; 15];
    let in_set = |set: &[Option<usize>], i: usize| set.contains(&Some(i));
    for (i, (to, r)) in p.ReferenceFrames.iter_mut().zip(&picture.refs).enumerate() {
        let flags = if r.long_term { VA_PICTURE_HEVC_LONG_TERM_REFERENCE } else { 0 }
            | if in_set(&picture.before, i) { VA_PICTURE_HEVC_RPS_ST_CURR_BEFORE } else { 0 }
            | if in_set(&picture.after, i) { VA_PICTURE_HEVC_RPS_ST_CURR_AFTER } else { 0 }
            | if in_set(&picture.long, i) { VA_PICTURE_HEVC_RPS_LT_CURR } else { 0 };
        *to = VAPictureHEVC { picture_id: surface(r.slot), pic_order_cnt: r.poc, flags, va_reserved: [0; VA_PADDING_LOW] };
    }
    p.pic_width_in_luma_samples = sps.width as u16;
    p.pic_height_in_luma_samples = sps.height as u16;
    let pcm = sps.pcm.unwrap_or_default();
    p.pic_fields = sps.chroma_format
        | flag(sps.separate_planes, 2)
        | flag(sps.pcm.is_some(), 3)
        | flag(sps.scaling.is_some(), 4)
        | flag(pps.transform_skip, 5)
        | flag(sps.amp, 6)
        | flag(sps.strong_intra_smoothing, 7)
        | flag(pps.sign_data_hiding, 8)
        | flag(pps.constrained_intra_pred, 9)
        | flag(pps.cu_qp_delta, 10)
        | flag(pps.weighted_pred, 11)
        | flag(pps.weighted_bipred, 12)
        | flag(pps.transquant_bypass, 13)
        | flag(pps.tiles, 14)
        | flag(pps.entropy_sync, 15)
        | flag(pps.loop_filter_across_slices, 16)
        | flag(!pps.tiles || pps.loop_filter_across_tiles, 17)
        | flag(pcm.loop_filter_disabled, 18)
        | flag(sps.max_num_reorder == 0, 19);
    p.sps_max_dec_pic_buffering_minus1 = (sps.max_dec_pic_buffering - 1) as u8;
    p.bit_depth_luma_minus8 = (sps.bit_depth_luma - 8) as u8;
    p.bit_depth_chroma_minus8 = (sps.bit_depth_chroma - 8) as u8;
    if sps.pcm.is_some() {
        p.pcm_sample_bit_depth_luma_minus1 = pcm.bit_depth_luma - 1;
        p.pcm_sample_bit_depth_chroma_minus1 = pcm.bit_depth_chroma - 1;
        p.log2_min_pcm_luma_coding_block_size_minus3 = pcm.log2_min_size - 3;
        p.log2_diff_max_min_pcm_luma_coding_block_size = pcm.log2_diff_size;
    }
    p.log2_min_luma_coding_block_size_minus3 = (sps.log2_min_cb - 3) as u8;
    p.log2_diff_max_min_luma_coding_block_size = sps.log2_diff_max_min_cb as u8;
    p.log2_min_transform_block_size_minus2 = (sps.log2_min_tb - 2) as u8;
    p.log2_diff_max_min_transform_block_size = sps.log2_diff_max_min_tb as u8;
    p.max_transform_hierarchy_depth_intra = sps.max_transform_depth_intra as u8;
    p.max_transform_hierarchy_depth_inter = sps.max_transform_depth_inter as u8;
    p.init_qp_minus26 = pps.init_qp_minus26 as i8;
    p.diff_cu_qp_delta_depth = pps.diff_cu_qp_delta_depth as u8;
    p.pps_cb_qp_offset = pps.cb_qp_offset as i8;
    p.pps_cr_qp_offset = pps.cr_qp_offset as i8;
    p.log2_parallel_merge_level_minus2 = (pps.log2_parallel_merge_level - 2) as u8;
    if pps.tiles {
        p.num_tile_columns_minus1 = pps.tile_columns_minus1 as u8;
        p.num_tile_rows_minus1 = pps.tile_rows_minus1 as u8;
        p.column_width_minus1 =
            tile_sizes(pps.tile_columns_minus1, pps.uniform_spacing, &pps.column_widths, sps.width_in_ctbs());
        p.row_height_minus1 = tile_sizes(pps.tile_rows_minus1, pps.uniform_spacing, &pps.row_heights, sps.height_in_ctbs());
    }
    let irap = crate::hevc::is_irap(picture.nal_type);
    p.slice_parsing_fields = flag(pps.lists_modification, 0)
        | flag(sps.long_term_present, 1)
        | flag(sps.temporal_mvp, 2)
        | flag(pps.cabac_init_present, 3)
        | flag(pps.output_flag_present, 4)
        | flag(pps.dependent_slices, 5)
        | flag(pps.slice_chroma_qp_offsets, 6)
        | flag(sps.sao, 7)
        | flag(pps.deblocking_override, 8)
        | flag(pps.deblocking_disabled, 9)
        | flag(pps.slice_header_extension, 10)
        | flag(irap, 11)
        | flag(crate::hevc::is_idr(picture.nal_type), 12)
        | flag(picture.intra, 13);
    p.log2_max_pic_order_cnt_lsb_minus4 = (sps.log2_max_poc_lsb - 4) as u8;
    p.num_short_term_ref_pic_sets = sps.short_term.len() as u8;
    p.num_long_term_ref_pic_sps = sps.long_term.len() as u8;
    p.num_ref_idx_l0_default_active_minus1 = pps.num_ref_idx_l0_minus1 as u8;
    p.num_ref_idx_l1_default_active_minus1 = pps.num_ref_idx_l1_minus1 as u8;
    p.pps_beta_offset_div2 = pps.beta_offset_div2 as i8;
    p.pps_tc_offset_div2 = pps.tc_offset_div2 as i8;
    p.num_extra_slice_header_bits = pps.extra_slice_header_bits as u8;
    p.st_rps_bits = header.short_term_bits;

    // In raster order: the coded lists follow the up-right diagonal scan.
    let matrix = sps.scaling.as_ref().map(|sps_lists| {
        let lists = pps.scaling.as_ref().unwrap_or(sps_lists);
        let (scan4, scan8) = (diagonal_scan::<16>(4), diagonal_scan::<64>(8));
        let raster = |list: &[u8; 64], to: &mut [u8], scan: &[usize]| {
            for (i, &at) in scan.iter().enumerate() {
                to[at] = list[i];
            }
        };
        let mut m = zeroed::<VAIQMatrixBufferHEVC>();
        for i in 0..6 {
            raster(&lists.lists[0][i], &mut m.ScalingList4x4[i], &scan4);
            raster(&lists.lists[1][i], &mut m.ScalingList8x8[i], &scan8);
            raster(&lists.lists[2][i], &mut m.ScalingList16x16[i], &scan8);
            m.ScalingListDC16x16[i] = lists.dc[0][i];
        }
        for i in 0..2 {
            raster(&lists.lists[3][i * 3], &mut m.ScalingList32x32[i], &scan8);
            m.ScalingListDC32x32[i] = lists.dc[1][i * 3];
        }
        m
    });

    let mut slices: Vec<SliceParams<VASliceParameterBufferHEVC>> = picture
        .slices
        .iter()
        .filter_map(|unit| {
            let s = unit.header.as_ref()?;
            let mut v = zeroed::<VASliceParameterBufferHEVC>();
            v.slice_data_size = unit.len as u32;
            v.slice_data_offset = 0;
            v.slice_data_flag = VA_SLICE_DATA_FLAG_ALL;
            v.slice_data_byte_offset = s.header_bytes;
            v.slice_data_num_emu_prevn_bytes = crate::hwdec::emulation_bytes(picture.nal(unit), s.header_bytes as usize) as u16;
            v.slice_segment_address = s.address;
            v.RefPicList = [[0xff; 15]; 2];
            for (to, from) in v.RefPicList.iter_mut().zip(&unit.lists) {
                for (to, from) in to.iter_mut().zip(from) {
                    *to = from.map_or(0xff, |i| i as u8);
                }
            }
            v.LongSliceFlags = flag(s.dependent, 1)
                | s.kind << 2
                | s.colour_plane << 4
                | flag(s.sao_luma, 6)
                | flag(s.sao_chroma, 7)
                | flag(s.mvd_l1_zero, 8)
                | flag(s.cabac_init, 9)
                | flag(s.temporal_mvp, 10)
                | flag(s.deblocking_disabled, 11)
                | flag(s.collocated_from_l0, 12)
                | flag(s.loop_filter_across_slices, 13);
            let lists = match s.kind {
                crate::hevc::B => 2,
                crate::hevc::P => 1,
                _ => 0,
            };
            v.collocated_ref_idx = if s.temporal_mvp && lists > 0 { s.collocated_ref_idx as u8 } else { 0xff };
            if lists > 0 {
                v.num_ref_idx_l0_active_minus1 = s.num_ref_idx_minus1[0] as u8;
            }
            if lists > 1 {
                v.num_ref_idx_l1_active_minus1 = s.num_ref_idx_minus1[1] as u8;
            }
            v.slice_qp_delta = s.qp_delta as i8;
            v.slice_cb_qp_offset = s.cb_qp_offset as i8;
            v.slice_cr_qp_offset = s.cr_qp_offset as i8;
            v.slice_beta_offset_div2 = s.beta_offset_div2 as i8;
            v.slice_tc_offset_div2 = s.tc_offset_div2 as i8;
            if let Some(w) = &s.weights {
                v.luma_log2_weight_denom = w.luma_log2_denom as u8;
                v.delta_chroma_log2_weight_denom = w.delta_chroma_log2_denom as i8;
                let chroma_denom = (w.luma_log2_denom as i32 + w.delta_chroma_log2_denom) as u32;
                // ChromaOffset (7-56), with offsets of 8 bits.
                let chroma_offset = |delta_weight: i32, delta_offset: i32| {
                    let weight = (1 << chroma_denom) + delta_weight;
                    (128 - ((128 * weight) >> chroma_denom) + delta_offset).clamp(-128, 127) as i8
                };
                for l in 0..lists {
                    let (mut lw, mut lo) = ([0i8; 15], [0i8; 15]);
                    let (mut cw, mut co) = ([[0i8; 2]; 15], [[0i8; 2]; 15]);
                    for (i, &(weight, offset)) in w.luma[l].iter().enumerate().take(15) {
                        (lw[i], lo[i]) = (weight as i8, offset as i8);
                    }
                    for (i, c) in w.chroma[l].iter().enumerate().take(15) {
                        cw[i] = c.map(|(weight, _)| weight as i8);
                        co[i] = c.map(|(weight, offset)| chroma_offset(weight, offset));
                    }
                    if l == 0 {
                        (v.delta_luma_weight_l0, v.luma_offset_l0, v.delta_chroma_weight_l0, v.ChromaOffsetL0) = (lw, lo, cw, co);
                    } else {
                        (v.delta_luma_weight_l1, v.luma_offset_l1, v.delta_chroma_weight_l1, v.ChromaOffsetL1) = (lw, lo, cw, co);
                    }
                }
            }
            v.five_minus_max_num_merge_cand = s.five_minus_max_num_merge_cand as u8;
            // No entry point buffer goes with the slice, so none are
            // announced; decoders find the substreams themselves.
            Some(SliceParams { params: v, data: unit.at..unit.at + unit.len })
        })
        .collect();
    if let Some(last) = slices.last_mut() {
        last.params.LongSliceFlags |= 1;
    }
    Box::new(Hevc { picture: p, matrix, slices })
}

pub(super) struct Vp9 {
    pub picture: VADecPictureParameterBufferVP9,
    pub slice: VASliceParameterBufferVP9,
}

/// Everything VA-API needs to decode a VP9 frame; its data is the whole
/// frame.
pub(super) fn vp9(picture: &vp9::Picture, surface: &dyn Fn(usize) -> VASurfaceID) -> Box<Vp9> {
    let h = &picture.header;
    let seg = &h.segmentation;
    let mut p = zeroed::<VADecPictureParameterBufferVP9>();
    p.frame_width = h.width as u16;
    p.frame_height = h.height as u16;
    p.reference_frames = picture.refs.map(|r| r.map_or(VA_INVALID_ID, |r| surface(r.slot)));
    let inter = !h.key && !h.intra_only;
    let lossless = h.base_q == 0 && h.y_dc == 0 && h.uv_dc == 0 && h.uv_ac == 0;
    p.pic_fields = flag(h.subsampling.0, 0)
        | flag(h.subsampling.1, 1)
        | flag(!h.key, 2)
        | flag(h.show, 3)
        | flag(h.error_resilient, 4)
        | flag(h.intra_only, 5)
        | flag(inter && h.high_precision_mv, 6)
        // The parser's numbering, which VA-API takes: 0 regular, 1 smooth.
        | (h.interp_filter as u32) << 7
        | flag(h.parallel, 10)
        | (h.reset_context as u32 & 3) << 11
        | flag(h.refresh_context, 13)
        | (h.context as u32 & 3) << 14
        | flag(seg.enabled, 16)
        | flag(seg.temporal_update, 17)
        | flag(seg.update_map, 18)
        | if inter {
            (h.refs[0] as u32) << 19
                | flag(h.sign_bias[0], 22)
                | (h.refs[1] as u32) << 23
                | flag(h.sign_bias[1], 26)
                | (h.refs[2] as u32) << 27
                | flag(h.sign_bias[2], 30)
        } else {
            0
        }
        | flag(lossless, 31);
    p.filter_level = h.filter_level;
    p.sharpness_level = h.sharpness;
    p.log2_tile_rows = h.tile_rows_log2;
    p.log2_tile_columns = h.tile_cols_log2;
    p.frame_header_length_in_bytes = h.header_bytes as u8;
    p.first_partition_size = h.compressed_bytes;
    p.mb_segment_tree_probs = seg.tree_probs;
    p.segment_pred_probs = seg.pred_probs;
    p.profile = h.profile;
    p.bit_depth = h.bit_depth;

    let mut s = zeroed::<VASliceParameterBufferVP9>();
    s.slice_data_size = picture.data.len() as u32;
    s.slice_data_offset = 0;
    s.slice_data_flag = VA_SLICE_DATA_FLAG_ALL;
    let table = (h.bit_depth.saturating_sub(8) >> 1).min(1) as usize;
    for (i, out) in s.seg_param.iter_mut().enumerate().take(if seg.enabled { 8 } else { 1 }) {
        let active = |feature: usize| seg.enabled && seg.features[i][feature];
        let data = |feature: usize| seg.data[i][feature] as i32;
        out.segment_flags = (active(2) as u16) | ((data(2) as u16 & 3) << 1) | (active(3) as u16) << 3;

        // Quantizers (8.6.1).
        let mut qindex = h.base_q as i32;
        if active(0) {
            qindex = if seg.abs_delta { data(0) } else { qindex + data(0) };
        }
        let qindex = qindex.clamp(0, 255);
        let lookup = |t: &[[u16; 256]; 2], index: i32| t[table][index.clamp(0, 255) as usize] as i16;
        out.luma_dc_quant_scale = lookup(&DC_Q, qindex + h.y_dc as i32);
        out.luma_ac_quant_scale = lookup(&AC_Q, qindex);
        out.chroma_dc_quant_scale = lookup(&DC_Q, qindex + h.uv_dc as i32);
        out.chroma_ac_quant_scale = lookup(&AC_Q, qindex + h.uv_ac as i32);

        // Loop filter levels by reference and mode (8.8.1).
        let mut level = h.filter_level as i32;
        if active(1) {
            level = if seg.abs_delta { data(1) } else { level + data(1) };
        }
        let level = level.clamp(0, 63);
        let shift = level >> 5;
        for (reference, levels) in out.filter_level.iter_mut().enumerate() {
            for (mode, to) in levels.iter_mut().enumerate() {
                let mut l = level;
                if h.delta_enabled {
                    l += (h.ref_deltas[reference] as i32) << shift;
                    if reference > 0 {
                        l += (h.mode_deltas[mode] as i32) << shift;
                    }
                }
                *to = l.clamp(0, 63) as u8;
            }
        }
    }
    Box::new(Vp9 { picture: p, slice: s })
}

pub(super) struct Mpeg2 {
    pub picture: VAPictureParameterBufferMPEG2,
    pub matrix: VAIQMatrixBufferMPEG2,
    pub slices: Vec<SliceParams<VASliceParameterBufferMPEG2>>,
}

/// Everything VA-API needs to decode an MPEG-2 frame or field picture.
pub(super) fn mpeg2(picture: &mpeg2::Picture, surface: &dyn Fn(usize) -> VASurfaceID) -> Box<Mpeg2> {
    let (seq, h) = (&picture.sequence, &picture.header);
    let reference = |slot: Option<usize>| slot.map_or(VA_INVALID_ID, surface);
    let mut p = zeroed::<VAPictureParameterBufferMPEG2>();
    p.horizontal_size = seq.width as u16;
    p.vertical_size = seq.height as u16;
    p.forward_reference_picture = if h.kind == crate::mpeg2::I { VA_INVALID_ID } else { reference(picture.forward) };
    p.backward_reference_picture = if h.kind == crate::mpeg2::B { reference(picture.backward) } else { VA_INVALID_ID };
    p.picture_coding_type = h.kind as i32;
    p.f_code = h.f_code.as_flattened().iter().fold(0, |all, &code| all << 4 | (code & 15) as i32);
    p.picture_coding_extension = h.intra_dc_precision as u32 & 3
        | (h.structure as u32 & 3) << 2
        | flag(h.top_field_first, 4)
        | flag(h.frame_pred_frame_dct, 5)
        | flag(h.concealment, 6)
        | flag(h.q_scale_type, 7)
        | flag(h.intra_vlc, 8)
        | flag(h.alternate_scan, 9)
        | flag(h.repeat_first_field, 10)
        | flag(h.progressive_frame, 11)
        | flag(!picture.second_field, 12);

    let mut m = zeroed::<VAIQMatrixBufferMPEG2>();
    (m.load_intra_quantiser_matrix, m.load_non_intra_quantiser_matrix) = (1, 1);
    (m.load_chroma_intra_quantiser_matrix, m.load_chroma_non_intra_quantiser_matrix) = (1, 1);
    let zigzag = crate::mpeg2::places(false);
    m.matrices = picture.quant.map(|q| zigzag.map(|place| q[place as usize]));

    let slices = picture
        .slices
        .iter()
        .map(|slice| {
            let mut s = zeroed::<VASliceParameterBufferMPEG2>();
            s.slice_data_size = slice.size as u32;
            s.slice_data_flag = VA_SLICE_DATA_FLAG_ALL;
            // Counted from the start code.
            s.macroblock_offset = 32 + slice.head.bits as u32;
            s.slice_horizontal_position = (slice.head.column % picture.mb_width) as u32;
            s.slice_vertical_position = (slice.head.row + slice.head.column / picture.mb_width) as u32;
            s.quantiser_scale_code = slice.head.quantiser as i32;
            s.intra_slice_flag = slice.head.intra as i32;
            SliceParams { params: s, data: slice.offset..slice.offset + slice.size }
        })
        .collect();
    Box::new(Mpeg2 { picture: p, matrix: m, slices })
}

pub(super) struct Vp8 {
    pub picture: VAPictureParameterBufferVP8,
    pub matrix: VAIQMatrixBufferVP8,
    pub probs: VAProbabilityDataBufferVP8,
    pub slice: VASliceParameterBufferVP8,
}

/// Everything VA-API needs to decode a VP8 frame; its data is the whole
/// frame, the first partition starting after the uncompressed header.
pub(super) fn vp8(picture: &vp8::Picture, surface: &dyn Fn(usize) -> VASurfaceID) -> Box<Vp8> {
    let h = &picture.header;
    let seg = &h.segmentation;
    let mut p = zeroed::<VAPictureParameterBufferVP8>();
    p.frame_width = picture.width;
    p.frame_height = picture.height;
    let [last, golden, altref] = picture.refs.map(|r| r.map_or(VA_INVALID_ID, surface));
    (p.last_ref_frame, p.golden_ref_frame, p.alt_ref_frame) = (last, golden, altref);
    p.out_of_loop_frame = VA_INVALID_ID;
    p.pic_fields = flag(!h.key, 0)
        | (h.version as u32 & 7) << 1
        | flag(seg.enabled, 4)
        | flag(seg.update_map, 5)
        | flag(seg.update_data, 6)
        | flag(h.simple_filter, 7)
        | (h.sharpness as u32 & 7) << 8
        | flag(h.deltas, 11)
        | flag(h.deltas_update, 12)
        | flag(h.sign_bias[2], 13)
        | flag(h.sign_bias[3], 14)
        | flag(h.skip_prob.is_some(), 15)
        | flag(h.level == 0, 16);
    p.mb_segment_tree_probs = seg.probs;
    // A segment's value replaces or adjusts the frame's.
    let by_segment = |base: i32, value: i32| match (seg.enabled, seg.absolute) {
        (false, _) => base,
        (true, true) => value,
        (true, false) => base + value,
    };
    p.loop_filter_level = seg.filter.map(|f| by_segment(h.level as i32, f).clamp(0, 63) as u8);
    p.loop_filter_deltas_ref_frame = h.ref_delta.map(|d| d as i8);
    p.loop_filter_deltas_mode = h.mode_delta.map(|d| d as i8);
    p.prob_skip_false = h.skip_prob.unwrap_or(0);
    p.prob_intra = h.prob_intra;
    p.prob_last = h.prob_last;
    p.prob_gf = h.prob_golden;
    p.y_mode_probs = h.probs.ymode;
    p.uv_mode_probs = h.probs.uvmode;
    p.mv_probs = h.probs.mv;
    let (bits, range, value) = picture.macroblocks;
    // Bits of `value` left for the first macroblock's byte.
    p.bool_coder_ctx = VABoolCoderContextVPX { range, value, count: (7 - (bits + 7) % 8) as u8 };

    let mut m = zeroed::<VAIQMatrixBufferVP8>();
    for (i, row) in m.quantization_index.iter_mut().enumerate() {
        let q = by_segment(h.qi, seg.quant[i]);
        row[0] = q.clamp(0, 127) as u16;
        for (to, delta) in row[1..].iter_mut().zip(h.qd) {
            *to = (q + delta).clamp(0, 127) as u16;
        }
    }
    let mut probs = zeroed::<VAProbabilityDataBufferVP8>();
    probs.dct_coeff_probs = h.probs.coeff;

    let mut s = zeroed::<VASliceParameterBufferVP8>();
    s.slice_data_size = picture.data.len() as u32;
    s.slice_data_offset = h.first_at as u32;
    s.slice_data_flag = VA_SLICE_DATA_FLAG_ALL;
    s.macroblock_offset = bits as u32;
    s.num_of_partitions = h.partitions.len() as u8 + 1;
    // The first partition's bytes from the one the decoder is in.
    s.partition_size[0] = h.first_size.saturating_sub(bits.div_ceil(8)) as u32;
    for (to, &(_, size)) in s.partition_size[1..].iter_mut().zip(&h.partitions) {
        *to = size as u32;
    }
    Box::new(Vp8 { picture: p, matrix: m, probs, slice: s })
}

// Dequantization tables, 8-bit then 10-bit, from the VP9 bitstream
// specification (8.6.1).
const DC_Q: [[u16; 256]; 2] = [
    [
        4, 8, 8, 9, 10, 11, 12, 12, 13, 14, 15, 16, 17, 18, 19, 19,
        20, 21, 22, 23, 24, 25, 26, 26, 27, 28, 29, 30, 31, 32, 32, 33,
        34, 35, 36, 37, 38, 38, 39, 40, 41, 42, 43, 43, 44, 45, 46, 47,
        48, 48, 49, 50, 51, 52, 53, 53, 54, 55, 56, 57, 57, 58, 59, 60,
        61, 62, 62, 63, 64, 65, 66, 66, 67, 68, 69, 70, 70, 71, 72, 73,
        74, 74, 75, 76, 77, 78, 78, 79, 80, 81, 81, 82, 83, 84, 85, 85,
        87, 88, 90, 92, 93, 95, 96, 98, 99, 101, 102, 104, 105, 107, 108, 110,
        111, 113, 114, 116, 117, 118, 120, 121, 123, 125, 127, 129, 131, 134, 136, 138,
        140, 142, 144, 146, 148, 150, 152, 154, 156, 158, 161, 164, 166, 169, 172, 174,
        177, 180, 182, 185, 187, 190, 192, 195, 199, 202, 205, 208, 211, 214, 217, 220,
        223, 226, 230, 233, 237, 240, 243, 247, 250, 253, 257, 261, 265, 269, 272, 276,
        280, 284, 288, 292, 296, 300, 304, 309, 313, 317, 322, 326, 330, 335, 340, 344,
        349, 354, 359, 364, 369, 374, 379, 384, 389, 395, 400, 406, 411, 417, 423, 429,
        435, 441, 447, 454, 461, 467, 475, 482, 489, 497, 505, 513, 522, 530, 539, 549,
        559, 569, 579, 590, 602, 614, 626, 640, 654, 668, 684, 700, 717, 736, 755, 775,
        796, 819, 843, 869, 896, 925, 955, 988, 1022, 1058, 1098, 1139, 1184, 1232, 1282, 1336,
    ],
    [
        4, 9, 10, 13, 15, 17, 20, 22, 25, 28, 31, 34, 37, 40, 43, 47,
        50, 53, 57, 60, 64, 68, 71, 75, 78, 82, 86, 90, 93, 97, 101, 105,
        109, 113, 116, 120, 124, 128, 132, 136, 140, 143, 147, 151, 155, 159, 163, 166,
        170, 174, 178, 182, 185, 189, 193, 197, 200, 204, 208, 212, 215, 219, 223, 226,
        230, 233, 237, 241, 244, 248, 251, 255, 259, 262, 266, 269, 273, 276, 280, 283,
        287, 290, 293, 297, 300, 304, 307, 310, 314, 317, 321, 324, 327, 331, 334, 337,
        343, 350, 356, 362, 369, 375, 381, 387, 394, 400, 406, 412, 418, 424, 430, 436,
        442, 448, 454, 460, 466, 472, 478, 484, 490, 499, 507, 516, 525, 533, 542, 550,
        559, 567, 576, 584, 592, 601, 609, 617, 625, 634, 644, 655, 666, 676, 687, 698,
        708, 718, 729, 739, 749, 759, 770, 782, 795, 807, 819, 831, 844, 856, 868, 880,
        891, 906, 920, 933, 947, 961, 975, 988, 1001, 1015, 1030, 1045, 1061, 1076, 1090, 1105,
        1120, 1137, 1153, 1170, 1186, 1202, 1218, 1236, 1253, 1271, 1288, 1306, 1323, 1342, 1361, 1379,
        1398, 1416, 1436, 1456, 1476, 1496, 1516, 1537, 1559, 1580, 1601, 1624, 1647, 1670, 1692, 1717,
        1741, 1766, 1791, 1817, 1844, 1871, 1900, 1929, 1958, 1990, 2021, 2054, 2088, 2123, 2159, 2197,
        2236, 2276, 2319, 2363, 2410, 2458, 2508, 2561, 2616, 2675, 2737, 2802, 2871, 2944, 3020, 3102,
        3188, 3280, 3375, 3478, 3586, 3702, 3823, 3953, 4089, 4236, 4394, 4559, 4737, 4929, 5130, 5347,
    ],
];

const AC_Q: [[u16; 256]; 2] = [
    [
        4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
        23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
        39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54,
        55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70,
        71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86,
        87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102,
        104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126, 128, 130, 132, 134,
        136, 138, 140, 142, 144, 146, 148, 150, 152, 155, 158, 161, 164, 167, 170, 173,
        176, 179, 182, 185, 188, 191, 194, 197, 200, 203, 207, 211, 215, 219, 223, 227,
        231, 235, 239, 243, 247, 251, 255, 260, 265, 270, 275, 280, 285, 290, 295, 300,
        305, 311, 317, 323, 329, 335, 341, 347, 353, 359, 366, 373, 380, 387, 394, 401,
        408, 416, 424, 432, 440, 448, 456, 465, 474, 483, 492, 501, 510, 520, 530, 540,
        550, 560, 571, 582, 593, 604, 615, 627, 639, 651, 663, 676, 689, 702, 715, 729,
        743, 757, 771, 786, 801, 816, 832, 848, 864, 881, 898, 915, 933, 951, 969, 988,
        1007, 1026, 1046, 1066, 1087, 1108, 1129, 1151, 1173, 1196, 1219, 1243, 1267, 1292, 1317, 1343,
        1369, 1396, 1423, 1451, 1479, 1508, 1537, 1567, 1597, 1628, 1660, 1692, 1725, 1759, 1793, 1828,
    ],
    [
        4, 9, 11, 13, 16, 18, 21, 24, 27, 30, 33, 37, 40, 44, 48, 51,
        55, 59, 63, 67, 71, 75, 79, 83, 88, 92, 96, 100, 105, 109, 114, 118,
        122, 127, 131, 136, 140, 145, 149, 154, 158, 163, 168, 172, 177, 181, 186, 190,
        195, 199, 204, 208, 213, 217, 222, 226, 231, 235, 240, 244, 249, 253, 258, 262,
        267, 271, 275, 280, 284, 289, 293, 297, 302, 306, 311, 315, 319, 324, 328, 332,
        337, 341, 345, 349, 354, 358, 362, 367, 371, 375, 379, 384, 388, 392, 396, 401,
        409, 417, 425, 433, 441, 449, 458, 466, 474, 482, 490, 498, 506, 514, 523, 531,
        539, 547, 555, 563, 571, 579, 588, 596, 604, 616, 628, 640, 652, 664, 676, 688,
        700, 713, 725, 737, 749, 761, 773, 785, 797, 809, 825, 841, 857, 873, 889, 905,
        922, 938, 954, 970, 986, 1002, 1018, 1038, 1058, 1078, 1098, 1118, 1138, 1158, 1178, 1198,
        1218, 1242, 1266, 1290, 1314, 1338, 1362, 1386, 1411, 1435, 1463, 1491, 1519, 1547, 1575, 1603,
        1631, 1663, 1695, 1727, 1759, 1791, 1823, 1859, 1895, 1931, 1967, 2003, 2039, 2079, 2119, 2159,
        2199, 2239, 2283, 2327, 2371, 2415, 2459, 2507, 2555, 2603, 2651, 2703, 2755, 2807, 2859, 2915,
        2971, 3027, 3083, 3143, 3203, 3263, 3327, 3391, 3455, 3523, 3591, 3659, 3731, 3803, 3876, 3952,
        4028, 4104, 4184, 4264, 4348, 4432, 4516, 4604, 4692, 4784, 4876, 4972, 5068, 5168, 5268, 5372,
        5476, 5584, 5692, 5804, 5916, 6032, 6148, 6268, 6388, 6512, 6640, 6768, 6900, 7036, 7172, 7312,
    ],
];

/// Checked against `ffmpeg -bsf:v trace_headers` dumps of the test streams.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::hwdec::tests::Recorder;
    use crate::hwdec::Decoder;
    use crate::VideoCodec;

    fn surface(slot: usize) -> VASurfaceID {
        100 + slot as u32
    }

    fn decode(codec: VideoCodec, stream: &[u8]) -> Recorder {
        let mut accel = Recorder::default();
        let mut decoder = Decoder::new(codec).unwrap();
        decoder.decode(&mut accel, stream, 0).unwrap();
        decoder.flush(&mut accel).unwrap();
        accel
    }

    /// Order counts of a list's pictures, checking each matches the
    /// reference frame on the same surface.
    fn h264_pocs(list: &[VAPictureH264], frames: &[VAPictureH264]) -> Vec<i32> {
        list.iter()
            .take_while(|p| p.flags & VA_PICTURE_H264_INVALID == 0)
            .map(|p| {
                let frame = frames.iter().find(|f| f.picture_id == p.picture_id).unwrap();
                assert_eq!((p.flags, p.frame_idx, p.TopFieldOrderCnt), (frame.flags, frame.frame_idx, frame.TopFieldOrderCnt));
                p.TopFieldOrderCnt
            })
            .collect()
    }

    /// Every picture of the MPEG-2 clip's 4:2:0 part: its references by
    /// kind, its flags, matrices in zigzag order and the slices' places.
    #[test]
    fn fills_mpeg2_buffers() {
        let clip = crate::mpeg2dec::tests::CLIP;
        let second = (4..clip.len() - 4).find(|&i| clip[i..i + 4] == [0, 0, 1, crate::mpeg2::SEQUENCE]).unwrap();
        let accel = decode(VideoCodec::Mpeg2, &clip[..second]);
        assert_eq!(accel.mpeg2.len(), 8);
        for picture in &accel.mpeg2 {
            let (h, b) = (&picture.header, mpeg2(picture, &surface));
            let p = &b.picture;
            assert_eq!((p.horizontal_size, p.vertical_size, p.picture_coding_type), (64, 48, h.kind as i32));
            assert_eq!(p.forward_reference_picture != VA_INVALID_ID, h.kind != crate::mpeg2::I);
            assert_eq!(p.backward_reference_picture != VA_INVALID_ID, h.kind == crate::mpeg2::B);
            assert_eq!(p.picture_coding_extension >> 2 & 3, h.structure as u32);
            assert_eq!(p.picture_coding_extension >> 12 & 1, !picture.second_field as u32);
            assert_eq!(p.f_code & 15, h.f_code[1][1] as i32);
            let q = &b.matrix.matrices;
            let natural = &picture.quant;
            assert_eq!((q[0][0], q[0][1], q[0][2], q[1][3]), (natural[0][0], natural[0][1], natural[0][8], natural[1][16]));
            let rows = if h.structure == crate::mpeg2::FRAME { picture.mb_height } else { picture.mb_height / 2 };
            for s in &b.slices {
                let (v, data) = (&s.params, &picture.data[s.data.clone()]);
                assert_eq!(data[..3], [0, 0, 1]);
                assert_eq!(v.slice_vertical_position + 1, data[3] as u32);
                assert!(v.slice_vertical_position < rows as u32);
                assert!(v.slice_horizontal_position < picture.mb_width as u32);
                assert!(v.macroblock_offset > 32 + 5 && (1..32).contains(&v.quantiser_scale_code));
                assert_eq!((v.slice_data_offset, v.slice_data_size as usize), (0, data.len()));
            }
        }
    }

    /// The key frame and an inter frame of the VP8 clip: references,
    /// quantizer indices and partitions.
    #[test]
    fn fills_vp8_buffers() {
        let mut accel = Recorder::default();
        let mut decoder = Decoder::new(VideoCodec::Vp8).unwrap();
        for frame in crate::webp::vp8::tests::ivf(crate::vp8dec::tests::CLIP).into_iter().take(2) {
            decoder.decode(&mut accel, frame, 0).unwrap();
        }
        for (i, picture) in accel.vp8.iter().enumerate() {
            let (h, b) = (&picture.header, vp8(picture, &surface));
            let p = &b.picture;
            assert_eq!((p.frame_width, p.frame_height, p.pic_fields & 1), (71, 45, i as u32));
            let refs = [p.last_ref_frame, p.golden_ref_frame, p.alt_ref_frame];
            assert!(refs.iter().all(|&r| r == if i == 0 { VA_INVALID_ID } else { surface(accel.vp8[0].slot) }));
            assert_eq!(p.loop_filter_level[0], h.level);
            let q = b.matrix.quantization_index[0];
            assert_eq!(q[0] as i32, h.qi);
            assert!(q[1..].iter().zip(h.qd).all(|(&q, d)| q as i32 == (h.qi + d).clamp(0, 127)));
            assert_eq!(b.probs.dct_coeff_probs, h.probs.coeff);
            let (s, (bits, _, _)) = (&b.slice, picture.macroblocks);
            assert_eq!(s.slice_data_offset, if i == 0 { 10 } else { 3 });
            assert_eq!(s.num_of_partitions as usize, h.partitions.len() + 1);
            assert_eq!(s.partition_size[0] as usize + bits.div_ceil(8), h.first_size);
            let parts: u32 = s.partition_size[1..].iter().sum();
            let end = (3 * h.partitions.len()).saturating_sub(3);
            assert_eq!(s.slice_data_offset as usize + h.first_size + end + parts as usize, s.slice_data_size as usize);
            assert_eq!(p.bool_coder_ctx.count as usize, (8 - bits % 8) % 8);
        }
    }

    #[test]
    fn fills_h264_buffers() {
        let accel = decode(VideoCodec::H264, include_bytes!("../../hwdec/testdata/a.264"));
        let picture = &accel.h264[5];
        let b = h264(picture, &surface);
        let p = &b.picture;
        assert_eq!((p.picture_width_in_mbs_minus1, p.picture_height_in_mbs_minus1, p.num_ref_frames), (7, 4, 4));
        // 4:2:0, frames only, direct 8x8 inference, POC LSB of 6 bits.
        assert_eq!(p.seq_fields, 1 | 1 << 4 | 1 << 6 | 2 << 14);
        // CABAC, weighted P, implicit B weights, 8x8 transforms, deblocking
        // control, a reference.
        assert_eq!(p.pic_fields, 1 | 1 << 1 | 2 << 2 | 1 << 4 | 1 << 8 | 1 << 10);
        assert_eq!((p.pic_init_qp_minus26, p.chroma_qp_index_offset, p.second_chroma_qp_index_offset), (-3, -2, -2));
        assert_eq!((p.frame_num, p.CurrPic.frame_idx, p.CurrPic.TopFieldOrderCnt), (3, 3, 16));
        assert_eq!((p.CurrPic.picture_id, p.CurrPic.flags), (surface(picture.slot), VA_PICTURE_H264_SHORT_TERM_REFERENCE));
        let refs = p.ReferenceFrames.iter().take_while(|r| r.flags != VA_PICTURE_H264_INVALID).count();
        assert_eq!(refs, picture.refs.len());
        assert!(b.matrix.ScalingList4x4.iter().all(|l| l == &[16; 16]) && b.matrix.ScalingList8x8.iter().all(|l| l == &[16; 64]));

        let [s] = &b.slices[..] else { panic!() };
        let v = &s.params;
        assert_eq!(&picture.data[s.data.start - 3..][..4], &[0, 0, 1, 0x41]);
        assert_eq!((v.slice_data_offset, v.slice_data_size as usize), (0, s.data.len()));
        assert_eq!((v.slice_data_bit_offset, v.slice_type, v.slice_qp_delta, v.cabac_init_idc), (87, 0, 7, 0));
        assert_eq!((v.num_ref_idx_l0_active_minus1, v.num_ref_idx_l1_active_minus1), (3, 0));
        assert_eq!(h264_pocs(&v.RefPicList0, &p.ReferenceFrames), [8, 8, 4, 0]);
        assert_eq!(h264_pocs(&v.RefPicList1, &p.ReferenceFrames), []);
        assert_eq!((v.luma_log2_weight_denom, v.luma_weight_l0_flag, v.chroma_weight_l0_flag), (0, 1, 0));
        assert_eq!((&v.luma_weight_l0[..5], &v.luma_offset_l0[..5]), (&[1, 1, 1, 1, 1][..], &[0, -1, 0, 0, 0][..]));
        assert_eq!(v.chroma_weight_l0[3], [1, 1]);

        // A B picture: both lists, no explicit weights.
        let b = h264(&accel.h264[3], &surface);
        let v = &b.slices[0].params;
        assert_eq!((v.slice_type, v.slice_data_bit_offset, v.num_ref_idx_l1_active_minus1), (1, 46, 1));
        assert_eq!(h264_pocs(&v.RefPicList0, &b.picture.ReferenceFrames), [0]);
        assert_eq!(h264_pocs(&v.RefPicList1, &b.picture.ReferenceFrames), [4, 8]);
        assert_eq!(v.luma_weight_l0_flag, 0);
    }

    #[test]
    fn fills_h264_slices() {
        let accel = decode(VideoCodec::H264, include_bytes!("../../hwdec/testdata/b.264"));
        let b = h264(&accel.h264[0], &surface);
        let fields: Vec<_> = b
            .slices
            .iter()
            .map(|s| {
                let v = &s.params;
                let deblock = (v.disable_deblocking_filter_idc, v.slice_alpha_c0_offset_div2, v.slice_beta_offset_div2);
                (v.first_mb_in_slice, v.slice_type, v.slice_qp_delta, v.slice_data_bit_offset, deblock)
            })
            .collect();
        assert_eq!(fields, [(0, 2, 5, 45, (0, -1, 2)), (24, 2, -13, 55, (0, -1, 2))]);
        assert_eq!(b.picture.pic_fields & 1, 0);
    }

    #[test]
    fn puts_h264_lists_in_raster_order() {
        let accel = decode(VideoCodec::H264, include_bytes!("../../hwdec/testdata/a.264"));
        let mut picture = accel.h264[0].clone();
        let mut coded: Vec<crate::h264::Coded> = Vec::new();
        for i in 0..8 {
            let size = if i < 6 { 16 } else { 64 };
            coded.push(crate::h264::Coded::List((0..size).map(|v| v as u8 + 1).collect()));
        }
        picture.pps.scaling = coded;
        picture.pps.transform_8x8 = true;
        let m = h264(&picture, &surface).matrix;
        // Coded position 2 is row 1, column 0.
        assert_eq!(&m.ScalingList4x4[0][..5], &[1, 2, 6, 7, 3]);
        assert_eq!(m.ScalingList8x8[1][8], 3);
    }

    fn hevc_pocs(list: &[u8], frames: &[VAPictureHEVC]) -> Vec<i32> {
        list.iter().take_while(|&&i| i != 0xff).map(|&i| frames[i as usize].pic_order_cnt).collect()
    }

    #[test]
    fn fills_hevc_buffers() {
        let accel = decode(VideoCodec::Hevc, include_bytes!("../../hwdec/testdata/c.265"));
        let b = hevc(&accel.hevc[0], &surface);
        assert_eq!((b.picture.pic_width_in_luma_samples, b.picture.pic_height_in_luma_samples), (128, 72));
        // Random access, IDR, intra.
        assert_eq!(b.picture.slice_parsing_fields >> 11, 0b111);
        assert_eq!(b.slices.len(), 2);

        let picture = &accel.hevc[2];
        let b = hevc(picture, &surface);
        let p = &b.picture;
        assert_eq!((p.CurrPic.pic_order_cnt, p.slice_parsing_fields >> 11), (2, 0));
        assert!(b.matrix.is_none());
        let slices: Vec<_> = b
            .slices
            .iter()
            .map(|s| {
                let v = &s.params;
                (v.slice_segment_address, v.slice_data_byte_offset, v.num_entry_point_offsets, v.LongSliceFlags)
            })
            .collect();
        // B (type 0), SAO on both, temporal motion vectors, collocated from
        // list 1; the second segment is the picture's last.
        let flags = 1 << 6 | 1 << 7 | 1 << 10;
        assert_eq!(slices, [(0, 10, 0, flags), (4, 13, 0, flags | 1)]);
        for s in &b.slices {
            let v = &s.params;
            assert_eq!((v.slice_qp_delta, v.five_minus_max_num_merge_cand, v.collocated_ref_idx), (9, 2, 0));
            assert_eq!((v.luma_log2_weight_denom, v.delta_chroma_log2_weight_denom), (7, -1));
            assert_eq!((v.delta_luma_weight_l0[0], v.ChromaOffsetL0[0], v.ChromaOffsetL1[0]), (0, [0, 0], [0, 0]));
            let nal = &picture.data[s.data.clone()];
            assert_eq!(v.slice_data_num_emu_prevn_bytes as usize, crate::hwdec::emulation_bytes(nal, v.slice_data_byte_offset as usize));
            assert_eq!(hevc_pocs(&v.RefPicList[0], &p.ReferenceFrames)[0], 0);
            assert_eq!(hevc_pocs(&v.RefPicList[1], &p.ReferenceFrames)[0], 4);
        }
        let flags_of = |poc: i32| p.ReferenceFrames.iter().find(|r| r.pic_order_cnt == poc && r.flags & 1 == 0).unwrap().flags;
        assert_eq!((flags_of(0), flags_of(4)), (VA_PICTURE_HEVC_RPS_ST_CURR_BEFORE, VA_PICTURE_HEVC_RPS_ST_CURR_AFTER));
    }

    #[test]
    fn fills_hevc10_buffers() {
        let accel = decode(VideoCodec::Hevc, include_bytes!("../../hwdec/testdata/d.265"));
        let b = hevc(&accel.hevc[4], &surface);
        assert_eq!((b.picture.bit_depth_luma_minus8, b.picture.bit_depth_chroma_minus8), (2, 2));
        assert_eq!(b.picture.CurrPic.pic_order_cnt, 6);
        // A clean random access picture: random access, intra, not IDR.
        assert_eq!(b.picture.slice_parsing_fields >> 11, 0b101);
    }

    /// The frames of an IVF file.
    fn ivf(data: &[u8]) -> Vec<&[u8]> {
        let mut frames = Vec::new();
        let mut at = 32;
        while at + 12 <= data.len() {
            let size = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
            frames.push(&data[at + 12..at + 12 + size]);
            at += 12 + size;
        }
        frames
    }

    #[test]
    fn fills_vp9_buffers() {
        let mut accel = Recorder::default();
        let mut decoder = Decoder::new(VideoCodec::Vp9).unwrap();
        for (time, frame) in ivf(include_bytes!("../../hwdec/testdata/e.ivf")).into_iter().enumerate() {
            decoder.decode(&mut accel, frame, time as i64).unwrap();
        }
        assert_eq!(accel.vp9.len(), 6);

        let b = vp9(&accel.vp9[0], &surface);
        let p = &b.picture;
        assert_eq!((p.frame_width, p.frame_height, p.profile, p.bit_depth), (128, 72, 0, 8));
        assert_eq!((p.frame_header_length_in_bytes, p.first_partition_size, p.filter_level), (33, 91, 2));
        // 4:2:0, a shown keyframe, segmentation with a new map.
        assert_eq!(p.pic_fields & 0xf, 0b1011);
        assert_eq!(p.pic_fields >> 16 & 7, 0b101);
        assert_eq!(p.mb_segment_tree_probs, [66, 157, 255, 148, 85, 255, 128]);
        assert_eq!(p.segment_pred_probs, [255; 3]);
        let s = &b.slice;
        assert_eq!(s.slice_data_size as usize, accel.vp9[0].data.len());
        // Quantizer deltas -24, -20, -13, none and +14 on base 33.
        let quant: Vec<_> = s.seg_param[..5].iter().map(|g| (g.luma_dc_quant_scale, g.luma_ac_quant_scale)).collect();
        assert_eq!(quant, [(14, 16), (18, 20), (24, 27), (35, 40), (47, 54)]);
        // Level 2 with reference deltas 1, 0, -1, -1.
        assert_eq!(s.seg_param[3].filter_level, [[3, 3], [2, 2], [1, 1], [1, 1]]);

        let b = vp9(&accel.vp9[1], &surface);
        let p = &b.picture;
        assert_eq!((p.frame_header_length_in_bytes, p.first_partition_size, p.filter_level), (10, 24, 8));
        assert_eq!(p.reference_frames[0], surface(accel.vp9[0].slot));
        assert_eq!(p.reference_frames[1], surface(accel.vp9[0].slot));
        // An inter frame, switchable filters, references 0, 1 and 2.
        assert_eq!(p.pic_fields >> 2 & 1, 1);
        assert_eq!(p.pic_fields >> 7 & 7, 4);
        assert_eq!((p.pic_fields >> 19 & 7, p.pic_fields >> 23 & 7, p.pic_fields >> 27 & 7), (0, 1, 2));
        // The map stays, and so do its probabilities.
        assert_eq!(p.mb_segment_tree_probs, [66, 157, 255, 148, 85, 255, 128]);
        assert_eq!(b.slice.seg_param[0].luma_ac_quant_scale, AC_Q[0][74 - 24] as i16);
        assert_eq!(b.slice.seg_param[0].filter_level, [[9, 9], [8, 8], [7, 7], [7, 7]]);
    }
}
