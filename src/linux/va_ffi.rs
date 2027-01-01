//! The parts of libva's `va.h`, `va_enc_h264.h`, `va_enc_hevc.h`,
//! `va_enc_av1.h`, `va_dec_hevc.h`, `va_dec_vp8.h` and `va_dec_vp9.h` the
//! encoders and the decoders use. Bit fields are packed by hand, first field
//! in the lowest bits. The encoders' structures are the same from libva
//! 2.14 (AV1's first) to 2.22.

#![allow(non_snake_case, dead_code)]

use std::ffi::{c_char, c_int, c_uint, c_void};

pub type VADisplay = *mut c_void;
pub type VAStatus = c_int;
pub type VAGenericID = c_uint;
pub type VAConfigID = VAGenericID;
pub type VAContextID = VAGenericID;
pub type VASurfaceID = VAGenericID;
pub type VABufferID = VAGenericID;
pub type VAImageID = VAGenericID;

pub const VA_STATUS_SUCCESS: VAStatus = 0;
pub const VA_INVALID_ID: u32 = 0xffff_ffff;
pub const VA_PADDING_LOW: usize = 4;
pub const VA_PADDING_MEDIUM: usize = 8;
pub const VA_PADDING_HIGH: usize = 16;

pub const VA_PROFILE_MPEG2_SIMPLE: c_int = 0;
pub const VA_PROFILE_MPEG2_MAIN: c_int = 1;
pub const VA_PROFILE_H264_MAIN: c_int = 6;
pub const VA_PROFILE_H264_HIGH: c_int = 7;
pub const VA_PROFILE_H264_CONSTRAINED_BASELINE: c_int = 13;
pub const VA_PROFILE_VP8_VERSION0_3: c_int = 14;
pub const VA_PROFILE_HEVC_MAIN: c_int = 17;
pub const VA_PROFILE_HEVC_MAIN10: c_int = 18;
pub const VA_PROFILE_VP9_PROFILE0: c_int = 19;
pub const VA_PROFILE_VP9_PROFILE2: c_int = 21;
pub const VA_PROFILE_AV1_PROFILE0: c_int = 32;
pub const VA_ENTRYPOINT_VLD: c_int = 1;
pub const VA_ENTRYPOINT_ENC_SLICE: c_int = 6;
pub const VA_ENTRYPOINT_ENC_SLICE_LP: c_int = 8;

pub const VA_CONFIG_ATTRIB_RT_FORMAT: c_int = 0;
pub const VA_CONFIG_ATTRIB_RATE_CONTROL: c_int = 5;
pub const VA_CONFIG_ATTRIB_ENC_PACKED_HEADERS: c_int = 10;
pub const VA_CONFIG_ATTRIB_ENC_HEVC_FEATURES: c_int = 50;
pub const VA_CONFIG_ATTRIB_ENC_HEVC_BLOCK_SIZES: c_int = 51;
pub const VA_CONFIG_ATTRIB_ENC_AV1: c_int = 52;
pub const VA_CONFIG_ATTRIB_ENC_AV1_EXT1: c_int = 53;
pub const VA_CONFIG_ATTRIB_ENC_AV1_EXT2: c_int = 54;
pub const VA_ATTRIB_NOT_SUPPORTED: u32 = 0x8000_0000;
pub const VA_RT_FORMAT_YUV420: u32 = 1;
pub const VA_RT_FORMAT_YUV420_10: u32 = 0x100;
pub const VA_RC_CBR: u32 = 2;
pub const VA_RC_VBR: u32 = 4;
pub const VA_RC_CQP: u32 = 0x10;
pub const VA_ENC_PACKED_HEADER_SEQUENCE: u32 = 1;
pub const VA_ENC_PACKED_HEADER_PICTURE: u32 = 2;
pub const VA_ENC_PACKED_HEADER_SLICE: u32 = 4;
pub const VA_FEATURE_REQUIRED: u32 = 2;
pub const VA_PROGRESSIVE: c_int = 1;
pub const VA_FOURCC_NV12: u32 = 0x3231_564E;
pub const VA_FOURCC_P010: u32 = 0x3031_3050;

pub const VA_PICTURE_PARAMETER_BUFFER: c_int = 0;
pub const VA_IQ_MATRIX_BUFFER: c_int = 1;
pub const VA_SLICE_PARAMETER_BUFFER: c_int = 4;
pub const VA_SLICE_DATA_BUFFER: c_int = 5;
pub const VA_PROBABILITY_BUFFER: c_int = 13;
pub const VA_SLICE_DATA_FLAG_ALL: u32 = 0;

pub const VA_ENC_CODED_BUFFER: c_int = 21;
pub const VA_ENC_SEQUENCE_PARAMETER_BUFFER: c_int = 22;
pub const VA_ENC_PICTURE_PARAMETER_BUFFER: c_int = 23;
pub const VA_ENC_SLICE_PARAMETER_BUFFER: c_int = 24;
pub const VA_ENC_PACKED_HEADER_PARAMETER_BUFFER: c_int = 25;
pub const VA_ENC_PACKED_HEADER_DATA_BUFFER: c_int = 26;
pub const VA_ENC_MISC_PARAMETER_BUFFER: c_int = 27;
pub const VA_ENC_MISC_FRAME_RATE: u32 = 0;
pub const VA_ENC_MISC_RATE_CONTROL: u32 = 1;
pub const VA_ENC_MISC_HRD: u32 = 5;
pub const VA_ENC_PACKED_HEADER_TYPE_SEQUENCE: u32 = 1;
pub const VA_ENC_PACKED_HEADER_TYPE_PICTURE: u32 = 2;
pub const VA_ENC_PACKED_HEADER_TYPE_SLICE: u32 = 3;

pub const VA_PICTURE_H264_INVALID: u32 = 1;
pub const VA_PICTURE_H264_SHORT_TERM_REFERENCE: u32 = 8;
pub const VA_PICTURE_H264_LONG_TERM_REFERENCE: u32 = 0x10;

pub const VA_PICTURE_HEVC_INVALID: u32 = 1;
pub const VA_PICTURE_HEVC_LONG_TERM_REFERENCE: u32 = 8;
pub const VA_PICTURE_HEVC_RPS_ST_CURR_BEFORE: u32 = 0x10;
pub const VA_PICTURE_HEVC_RPS_ST_CURR_AFTER: u32 = 0x20;
pub const VA_PICTURE_HEVC_RPS_LT_CURR: u32 = 0x40;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VAConfigAttrib {
    pub type_: c_int,
    pub value: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VAImageFormat {
    pub fourcc: u32,
    pub byte_order: u32,
    pub bits_per_pixel: u32,
    pub depth: u32,
    pub red_mask: u32,
    pub green_mask: u32,
    pub blue_mask: u32,
    pub alpha_mask: u32,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VAImage {
    pub image_id: VAImageID,
    pub format: VAImageFormat,
    pub buf: VABufferID,
    pub width: u16,
    pub height: u16,
    pub data_size: u32,
    pub num_planes: u32,
    pub pitches: [u32; 3],
    pub offsets: [u32; 3],
    pub num_palette_entries: i32,
    pub entry_bytes: i32,
    pub component_order: [i8; 4],
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
pub struct VACodedBufferSegment {
    pub size: u32,
    pub bit_offset: u32,
    pub status: u32,
    pub reserved: u32,
    pub buf: *mut c_void,
    pub next: *mut c_void,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAPictureH264 {
    pub picture_id: VASurfaceID,
    pub frame_idx: u32,
    pub flags: u32,
    pub TopFieldOrderCnt: i32,
    pub BottomFieldOrderCnt: i32,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

impl VAPictureH264 {
    pub const INVALID: Self = Self {
        picture_id: VA_INVALID_ID,
        frame_idx: 0,
        flags: VA_PICTURE_H264_INVALID,
        TopFieldOrderCnt: 0,
        BottomFieldOrderCnt: 0,
        va_reserved: [0; VA_PADDING_LOW],
    };
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAEncSequenceParameterBufferH264 {
    pub seq_parameter_set_id: u8,
    pub level_idc: u8,
    pub intra_period: u32,
    pub intra_idr_period: u32,
    pub ip_period: u32,
    pub bits_per_second: u32,
    pub max_num_ref_frames: u32,
    pub picture_width_in_mbs: u16,
    pub picture_height_in_mbs: u16,
    /// chroma_format_idc:2, frame_mbs_only_flag:1, mb_adaptive_frame_field_flag:1,
    /// seq_scaling_matrix_present_flag:1, direct_8x8_inference_flag:1,
    /// log2_max_frame_num_minus4:4, pic_order_cnt_type:2,
    /// log2_max_pic_order_cnt_lsb_minus4:4, delta_pic_order_always_zero_flag:1.
    pub seq_fields: u32,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub num_ref_frames_in_pic_order_cnt_cycle: u8,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub offset_for_ref_frame: [i32; 256],
    pub frame_cropping_flag: u8,
    pub frame_crop_left_offset: u32,
    pub frame_crop_right_offset: u32,
    pub frame_crop_top_offset: u32,
    pub frame_crop_bottom_offset: u32,
    pub vui_parameters_present_flag: u8,
    /// aspect_ratio_info_present_flag:1, timing_info_present_flag:1,
    /// bitstream_restriction_flag:1, log2_max_mv_length_horizontal:5,
    /// log2_max_mv_length_vertical:5, fixed_frame_rate_flag:1,
    /// low_delay_hrd_flag:1, motion_vectors_over_pic_boundaries_flag:1.
    pub vui_fields: u32,
    pub aspect_ratio_idc: u8,
    pub sar_width: u32,
    pub sar_height: u32,
    pub num_units_in_tick: u32,
    pub time_scale: u32,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAEncPictureParameterBufferH264 {
    pub CurrPic: VAPictureH264,
    pub ReferenceFrames: [VAPictureH264; 16],
    pub coded_buf: VABufferID,
    pub pic_parameter_set_id: u8,
    pub seq_parameter_set_id: u8,
    pub last_picture: u8,
    pub frame_num: u16,
    pub pic_init_qp: u8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub chroma_qp_index_offset: i8,
    pub second_chroma_qp_index_offset: i8,
    /// idr_pic_flag:1, reference_pic_flag:2, entropy_coding_mode_flag:1,
    /// weighted_pred_flag:1, weighted_bipred_idc:2, constrained_intra_pred_flag:1,
    /// transform_8x8_mode_flag:1, deblocking_filter_control_present_flag:1,
    /// redundant_pic_cnt_present_flag:1, pic_order_present_flag:1,
    /// pic_scaling_matrix_present_flag:1.
    pub pic_fields: u32,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAEncSliceParameterBufferH264 {
    pub macroblock_address: u32,
    pub num_macroblocks: u32,
    pub macroblock_info: VABufferID,
    pub slice_type: u8,
    pub pic_parameter_set_id: u8,
    pub idr_pic_id: u16,
    pub pic_order_cnt_lsb: u16,
    pub delta_pic_order_cnt_bottom: i32,
    pub delta_pic_order_cnt: [i32; 2],
    pub direct_spatial_mv_pred_flag: u8,
    pub num_ref_idx_active_override_flag: u8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub RefPicList0: [VAPictureH264; 32],
    pub RefPicList1: [VAPictureH264; 32],
    pub luma_log2_weight_denom: u8,
    pub chroma_log2_weight_denom: u8,
    pub luma_weight_l0_flag: u8,
    pub luma_weight_l0: [i16; 32],
    pub luma_offset_l0: [i16; 32],
    pub chroma_weight_l0_flag: u8,
    pub chroma_weight_l0: [[i16; 2]; 32],
    pub chroma_offset_l0: [[i16; 2]; 32],
    pub luma_weight_l1_flag: u8,
    pub luma_weight_l1: [i16; 32],
    pub luma_offset_l1: [i16; 32],
    pub chroma_weight_l1_flag: u8,
    pub chroma_weight_l1: [[i16; 2]; 32],
    pub chroma_offset_l1: [[i16; 2]; 32],
    pub cabac_init_idc: u8,
    pub slice_qp_delta: i8,
    pub disable_deblocking_filter_idc: u8,
    pub slice_alpha_c0_offset_div2: i8,
    pub slice_beta_offset_div2: i8,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAPictureParameterBufferH264 {
    pub CurrPic: VAPictureH264,
    pub ReferenceFrames: [VAPictureH264; 16],
    pub picture_width_in_mbs_minus1: u16,
    pub picture_height_in_mbs_minus1: u16,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub num_ref_frames: u8,
    /// chroma_format_idc:2, residual_colour_transform_flag:1,
    /// gaps_in_frame_num_value_allowed_flag:1, frame_mbs_only_flag:1,
    /// mb_adaptive_frame_field_flag:1, direct_8x8_inference_flag:1,
    /// MinLumaBiPredSize8x8:1, log2_max_frame_num_minus4:4,
    /// pic_order_cnt_type:2, log2_max_pic_order_cnt_lsb_minus4:4,
    /// delta_pic_order_always_zero_flag:1.
    pub seq_fields: u32,
    pub num_slice_groups_minus1: u8,
    pub slice_group_map_type: u8,
    pub slice_group_change_rate_minus1: u16,
    pub pic_init_qp_minus26: i8,
    pub pic_init_qs_minus26: i8,
    pub chroma_qp_index_offset: i8,
    pub second_chroma_qp_index_offset: i8,
    /// entropy_coding_mode_flag:1, weighted_pred_flag:1,
    /// weighted_bipred_idc:2, transform_8x8_mode_flag:1, field_pic_flag:1,
    /// constrained_intra_pred_flag:1, pic_order_present_flag:1,
    /// deblocking_filter_control_present_flag:1,
    /// redundant_pic_cnt_present_flag:1, reference_pic_flag:1.
    pub pic_fields: u32,
    pub frame_num: u16,
    pub va_reserved: [u32; VA_PADDING_MEDIUM],
}

/// Scaling lists in raster order.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAIQMatrixBufferH264 {
    pub ScalingList4x4: [[u8; 16]; 6],
    pub ScalingList8x8: [[u8; 64]; 2],
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VASliceParameterBufferH264 {
    pub slice_data_size: u32,
    pub slice_data_offset: u32,
    pub slice_data_flag: u32,
    /// From the NAL header byte to `slice_data()`, without emulation
    /// prevention bytes.
    pub slice_data_bit_offset: u16,
    pub first_mb_in_slice: u16,
    pub slice_type: u8,
    pub direct_spatial_mv_pred_flag: u8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub cabac_init_idc: u8,
    pub slice_qp_delta: i8,
    pub disable_deblocking_filter_idc: u8,
    pub slice_alpha_c0_offset_div2: i8,
    pub slice_beta_offset_div2: i8,
    pub RefPicList0: [VAPictureH264; 32],
    pub RefPicList1: [VAPictureH264; 32],
    pub luma_log2_weight_denom: u8,
    pub chroma_log2_weight_denom: u8,
    pub luma_weight_l0_flag: u8,
    pub luma_weight_l0: [i16; 32],
    pub luma_offset_l0: [i16; 32],
    pub chroma_weight_l0_flag: u8,
    pub chroma_weight_l0: [[i16; 2]; 32],
    pub chroma_offset_l0: [[i16; 2]; 32],
    pub luma_weight_l1_flag: u8,
    pub luma_weight_l1: [i16; 32],
    pub luma_offset_l1: [i16; 32],
    pub chroma_weight_l1_flag: u8,
    pub chroma_weight_l1: [[i16; 2]; 32],
    pub chroma_offset_l1: [[i16; 2]; 32],
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAPictureHEVC {
    pub picture_id: VASurfaceID,
    pub pic_order_cnt: i32,
    pub flags: u32,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

impl VAPictureHEVC {
    pub const INVALID: Self =
        Self { picture_id: VA_INVALID_ID, pic_order_cnt: 0, flags: VA_PICTURE_HEVC_INVALID, va_reserved: [0; VA_PADDING_LOW] };
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAPictureParameterBufferHEVC {
    pub CurrPic: VAPictureHEVC,
    pub ReferenceFrames: [VAPictureHEVC; 15],
    pub pic_width_in_luma_samples: u16,
    pub pic_height_in_luma_samples: u16,
    /// chroma_format_idc:2, separate_colour_plane_flag:1, pcm_enabled_flag:1,
    /// scaling_list_enabled_flag:1, transform_skip_enabled_flag:1,
    /// amp_enabled_flag:1, strong_intra_smoothing_enabled_flag:1,
    /// sign_data_hiding_enabled_flag:1, constrained_intra_pred_flag:1,
    /// cu_qp_delta_enabled_flag:1, weighted_pred_flag:1,
    /// weighted_bipred_flag:1, transquant_bypass_enabled_flag:1,
    /// tiles_enabled_flag:1, entropy_coding_sync_enabled_flag:1,
    /// pps_loop_filter_across_slices_enabled_flag:1,
    /// loop_filter_across_tiles_enabled_flag:1,
    /// pcm_loop_filter_disabled_flag:1, NoPicReorderingFlag:1, NoBiPredFlag:1.
    pub pic_fields: u32,
    pub sps_max_dec_pic_buffering_minus1: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub pcm_sample_bit_depth_luma_minus1: u8,
    pub pcm_sample_bit_depth_chroma_minus1: u8,
    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub log2_min_transform_block_size_minus2: u8,
    pub log2_diff_max_min_transform_block_size: u8,
    pub log2_min_pcm_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_pcm_luma_coding_block_size: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub init_qp_minus26: i8,
    pub diff_cu_qp_delta_depth: u8,
    pub pps_cb_qp_offset: i8,
    pub pps_cr_qp_offset: i8,
    pub log2_parallel_merge_level_minus2: u8,
    pub num_tile_columns_minus1: u8,
    pub num_tile_rows_minus1: u8,
    pub column_width_minus1: [u16; 19],
    pub row_height_minus1: [u16; 21],
    /// lists_modification_present_flag:1, long_term_ref_pics_present_flag:1,
    /// sps_temporal_mvp_enabled_flag:1, cabac_init_present_flag:1,
    /// output_flag_present_flag:1, dependent_slice_segments_enabled_flag:1,
    /// pps_slice_chroma_qp_offsets_present_flag:1,
    /// sample_adaptive_offset_enabled_flag:1,
    /// deblocking_filter_override_enabled_flag:1,
    /// pps_disable_deblocking_filter_flag:1,
    /// slice_segment_header_extension_present_flag:1, RapPicFlag:1,
    /// IdrPicFlag:1, IntraPicFlag:1.
    pub slice_parsing_fields: u32,
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    pub num_short_term_ref_pic_sets: u8,
    pub num_long_term_ref_pic_sps: u8,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub pps_beta_offset_div2: i8,
    pub pps_tc_offset_div2: i8,
    pub num_extra_slice_header_bits: u8,
    pub st_rps_bits: u32,
    pub va_reserved: [u32; VA_PADDING_MEDIUM],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VASliceParameterBufferHEVC {
    pub slice_data_size: u32,
    pub slice_data_offset: u32,
    pub slice_data_flag: u32,
    /// From the NAL header to `slice_segment_data()`, without emulation
    /// prevention bytes.
    pub slice_data_byte_offset: u32,
    pub slice_segment_address: u32,
    /// Places in `ReferenceFrames`, 0xff for none.
    pub RefPicList: [[u8; 15]; 2],
    /// LastSliceOfPic:1, dependent_slice_segment_flag:1, slice_type:2,
    /// color_plane_id:2, slice_sao_luma_flag:1, slice_sao_chroma_flag:1,
    /// mvd_l1_zero_flag:1, cabac_init_flag:1,
    /// slice_temporal_mvp_enabled_flag:1,
    /// slice_deblocking_filter_disabled_flag:1, collocated_from_l0_flag:1,
    /// slice_loop_filter_across_slices_enabled_flag:1.
    pub LongSliceFlags: u32,
    pub collocated_ref_idx: u8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub slice_qp_delta: i8,
    pub slice_cb_qp_offset: i8,
    pub slice_cr_qp_offset: i8,
    pub slice_beta_offset_div2: i8,
    pub slice_tc_offset_div2: i8,
    pub luma_log2_weight_denom: u8,
    pub delta_chroma_log2_weight_denom: i8,
    pub delta_luma_weight_l0: [i8; 15],
    pub luma_offset_l0: [i8; 15],
    pub delta_chroma_weight_l0: [[i8; 2]; 15],
    pub ChromaOffsetL0: [[i8; 2]; 15],
    pub delta_luma_weight_l1: [i8; 15],
    pub luma_offset_l1: [i8; 15],
    pub delta_chroma_weight_l1: [[i8; 2]; 15],
    pub ChromaOffsetL1: [[i8; 2]; 15],
    pub five_minus_max_num_merge_cand: u8,
    pub num_entry_point_offsets: u16,
    pub entry_offset_to_subset_array: u16,
    pub slice_data_num_emu_prevn_bytes: u16,
    pub va_reserved: [u32; VA_PADDING_LOW - 2],
}

/// Scaling lists in coded (up-right diagonal) order.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAIQMatrixBufferHEVC {
    pub ScalingList4x4: [[u8; 16]; 6],
    pub ScalingList8x8: [[u8; 64]; 6],
    pub ScalingList16x16: [[u8; 64]; 6],
    pub ScalingList32x32: [[u8; 64]; 2],
    pub ScalingListDC16x16: [u8; 6],
    pub ScalingListDC32x32: [u8; 2],
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VADecPictureParameterBufferVP9 {
    pub frame_width: u16,
    pub frame_height: u16,
    pub reference_frames: [VASurfaceID; 8],
    /// subsampling_x:1, subsampling_y:1, frame_type:1, show_frame:1,
    /// error_resilient_mode:1, intra_only:1, allow_high_precision_mv:1,
    /// mcomp_filter_type:3, frame_parallel_decoding_mode:1,
    /// reset_frame_context:2, refresh_frame_context:1, frame_context_idx:2,
    /// segmentation_enabled:1, segmentation_temporal_update:1,
    /// segmentation_update_map:1, last_ref_frame:3,
    /// last_ref_frame_sign_bias:1, golden_ref_frame:3,
    /// golden_ref_frame_sign_bias:1, alt_ref_frame:3,
    /// alt_ref_frame_sign_bias:1, lossless_flag:1.
    pub pic_fields: u32,
    pub filter_level: u8,
    pub sharpness_level: u8,
    pub log2_tile_rows: u8,
    pub log2_tile_columns: u8,
    pub frame_header_length_in_bytes: u8,
    pub first_partition_size: u16,
    pub mb_segment_tree_probs: [u8; 7],
    pub segment_pred_probs: [u8; 3],
    pub profile: u8,
    pub bit_depth: u8,
    pub va_reserved: [u32; VA_PADDING_MEDIUM],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VASegmentParameterVP9 {
    /// segment_reference_enabled:1, segment_reference:2,
    /// segment_reference_skipped:1.
    pub segment_flags: u16,
    /// By reference frame (intra, last, golden, altref), then mode
    /// (zero motion vector or not).
    pub filter_level: [[u8; 2]; 4],
    pub luma_ac_quant_scale: i16,
    pub luma_dc_quant_scale: i16,
    pub chroma_ac_quant_scale: i16,
    pub chroma_dc_quant_scale: i16,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VASliceParameterBufferVP9 {
    pub slice_data_size: u32,
    pub slice_data_offset: u32,
    pub slice_data_flag: u32,
    pub seg_param: [VASegmentParameterVP9; 8],
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAPictureParameterBufferMPEG2 {
    pub horizontal_size: u16,
    pub vertical_size: u16,
    pub forward_reference_picture: VASurfaceID,
    pub backward_reference_picture: VASurfaceID,
    pub picture_coding_type: i32,
    /// Forward horizontal, forward vertical, backward horizontal, backward
    /// vertical, 4 bits each from the top.
    pub f_code: i32,
    /// intra_dc_precision:2, picture_structure:2, top_field_first:1,
    /// frame_pred_frame_dct:1, concealment_motion_vectors:1,
    /// q_scale_type:1, intra_vlc_format:1, alternate_scan:1,
    /// repeat_first_field:1, progressive_frame:1, is_first_field:1.
    pub picture_coding_extension: u32,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAIQMatrixBufferMPEG2 {
    pub load_intra_quantiser_matrix: i32,
    pub load_non_intra_quantiser_matrix: i32,
    pub load_chroma_intra_quantiser_matrix: i32,
    pub load_chroma_non_intra_quantiser_matrix: i32,
    /// Intra and non-intra luma, then chroma, in zigzag order.
    pub matrices: [[u8; 64]; 4],
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VASliceParameterBufferMPEG2 {
    pub slice_data_size: u32,
    pub slice_data_offset: u32,
    pub slice_data_flag: u32,
    pub macroblock_offset: u32,
    pub slice_horizontal_position: u32,
    pub slice_vertical_position: u32,
    pub quantiser_scale_code: i32,
    pub intra_slice_flag: i32,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VABoolCoderContextVPX {
    pub range: u8,
    pub value: u8,
    pub count: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAPictureParameterBufferVP8 {
    pub frame_width: u32,
    pub frame_height: u32,
    pub last_ref_frame: VASurfaceID,
    pub golden_ref_frame: VASurfaceID,
    pub alt_ref_frame: VASurfaceID,
    pub out_of_loop_frame: VASurfaceID,
    /// key_frame:1 (0 for a key frame), version:3, segmentation_enabled:1,
    /// update_mb_segmentation_map:1, update_segment_feature_data:1,
    /// filter_type:1, sharpness_level:3, loop_filter_adj_enable:1,
    /// mode_ref_lf_delta_update:1, sign_bias_golden:1,
    /// sign_bias_alternate:1, mb_no_coeff_skip:1, loop_filter_disable:1.
    pub pic_fields: u32,
    pub mb_segment_tree_probs: [u8; 3],
    pub loop_filter_level: [u8; 4],
    pub loop_filter_deltas_ref_frame: [i8; 4],
    pub loop_filter_deltas_mode: [i8; 4],
    pub prob_skip_false: u8,
    pub prob_intra: u8,
    pub prob_last: u8,
    pub prob_gf: u8,
    pub y_mode_probs: [u8; 4],
    pub uv_mode_probs: [u8; 3],
    pub mv_probs: [[u8; 19]; 2],
    pub bool_coder_ctx: VABoolCoderContextVPX,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VASliceParameterBufferVP8 {
    pub slice_data_size: u32,
    pub slice_data_offset: u32,
    pub slice_data_flag: u32,
    pub macroblock_offset: u32,
    pub num_of_partitions: u8,
    pub partition_size: [u32; 9],
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAProbabilityDataBufferVP8 {
    pub dct_coeff_probs: [[[[u8; 11]; 3]; 8]; 4],
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAIQMatrixBufferVP8 {
    pub quantization_index: [[u16; 6]; 4],
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAEncSequenceParameterBufferHEVC {
    pub general_profile_idc: u8,
    pub general_level_idc: u8,
    pub general_tier_flag: u8,
    pub intra_period: u32,
    pub intra_idr_period: u32,
    pub ip_period: u32,
    pub bits_per_second: u32,
    pub pic_width_in_luma_samples: u16,
    pub pic_height_in_luma_samples: u16,
    /// chroma_format_idc:2, separate_colour_plane_flag:1, bit_depth_luma_minus8:3,
    /// bit_depth_chroma_minus8:3, scaling_list_enabled_flag:1,
    /// strong_intra_smoothing_enabled_flag:1, amp_enabled_flag:1,
    /// sample_adaptive_offset_enabled_flag:1, pcm_enabled_flag:1,
    /// pcm_loop_filter_disabled_flag:1, sps_temporal_mvp_enabled_flag:1,
    /// low_delay_seq:1, hierachical_flag:1.
    pub seq_fields: u32,
    pub log2_min_luma_coding_block_size_minus3: u8,
    pub log2_diff_max_min_luma_coding_block_size: u8,
    pub log2_min_transform_block_size_minus2: u8,
    pub log2_diff_max_min_transform_block_size: u8,
    pub max_transform_hierarchy_depth_inter: u8,
    pub max_transform_hierarchy_depth_intra: u8,
    pub pcm_sample_bit_depth_luma_minus1: u32,
    pub pcm_sample_bit_depth_chroma_minus1: u32,
    pub log2_min_pcm_luma_coding_block_size_minus3: u32,
    pub log2_max_pcm_luma_coding_block_size_minus3: u32,
    pub vui_parameters_present_flag: u8,
    /// aspect_ratio_info_present_flag:1, neutral_chroma_indication_flag:1,
    /// field_seq_flag:1, vui_timing_info_present_flag:1,
    /// bitstream_restriction_flag:1, tiles_fixed_structure_flag:1,
    /// motion_vectors_over_pic_boundaries_flag:1, restricted_ref_pic_lists_flag:1,
    /// log2_max_mv_length_horizontal:5, log2_max_mv_length_vertical:5.
    pub vui_fields: u32,
    pub aspect_ratio_idc: u8,
    pub sar_width: u32,
    pub sar_height: u32,
    pub vui_num_units_in_tick: u32,
    pub vui_time_scale: u32,
    pub min_spatial_segmentation_idc: u16,
    pub max_bytes_per_pic_denom: u8,
    pub max_bits_per_min_cu_denom: u8,
    pub scc_fields: u32,
    pub va_reserved: [u32; VA_PADDING_MEDIUM - 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAEncPictureParameterBufferHEVC {
    pub decoded_curr_pic: VAPictureHEVC,
    pub reference_frames: [VAPictureHEVC; 15],
    pub coded_buf: VABufferID,
    pub collocated_ref_pic_index: u8,
    pub last_picture: u8,
    pub pic_init_qp: u8,
    pub diff_cu_qp_delta_depth: u8,
    pub pps_cb_qp_offset: i8,
    pub pps_cr_qp_offset: i8,
    pub num_tile_columns_minus1: u8,
    pub num_tile_rows_minus1: u8,
    pub column_width_minus1: [u8; 19],
    pub row_height_minus1: [u8; 21],
    pub log2_parallel_merge_level_minus2: u8,
    pub ctu_max_bitsize_allowed: u8,
    pub num_ref_idx_l0_default_active_minus1: u8,
    pub num_ref_idx_l1_default_active_minus1: u8,
    pub slice_pic_parameter_set_id: u8,
    pub nal_unit_type: u8,
    /// idr_pic_flag:1, coding_type:3, reference_pic_flag:1,
    /// dependent_slice_segments_enabled_flag:1, sign_data_hiding_enabled_flag:1,
    /// constrained_intra_pred_flag:1, transform_skip_enabled_flag:1,
    /// cu_qp_delta_enabled_flag:1, weighted_pred_flag:1, weighted_bipred_flag:1,
    /// transquant_bypass_enabled_flag:1, tiles_enabled_flag:1,
    /// entropy_coding_sync_enabled_flag:1, loop_filter_across_tiles_enabled_flag:1,
    /// pps_loop_filter_across_slices_enabled_flag:1, scaling_list_data_present_flag:1, ...
    pub pic_fields: u32,
    pub hierarchical_level_plus1: u8,
    pub va_byte_reserved: u8,
    pub scc_fields: u16,
    pub va_reserved: [u32; VA_PADDING_HIGH - 1],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAEncSliceParameterBufferHEVC {
    pub slice_segment_address: u32,
    pub num_ctu_in_slice: u32,
    pub slice_type: u8,
    pub slice_pic_parameter_set_id: u8,
    pub num_ref_idx_l0_active_minus1: u8,
    pub num_ref_idx_l1_active_minus1: u8,
    pub ref_pic_list0: [VAPictureHEVC; 15],
    pub ref_pic_list1: [VAPictureHEVC; 15],
    pub luma_log2_weight_denom: u8,
    pub delta_chroma_log2_weight_denom: i8,
    pub delta_luma_weight_l0: [i8; 15],
    pub luma_offset_l0: [i8; 15],
    pub delta_chroma_weight_l0: [[i8; 2]; 15],
    pub chroma_offset_l0: [[i8; 2]; 15],
    pub delta_luma_weight_l1: [i8; 15],
    pub luma_offset_l1: [i8; 15],
    pub delta_chroma_weight_l1: [[i8; 2]; 15],
    pub chroma_offset_l1: [[i8; 2]; 15],
    pub max_num_merge_cand: u8,
    pub slice_qp_delta: i8,
    pub slice_cb_qp_offset: i8,
    pub slice_cr_qp_offset: i8,
    pub slice_beta_offset_div2: i8,
    pub slice_tc_offset_div2: i8,
    /// last_slice_of_pic_flag:1, dependent_slice_segment_flag:1, colour_plane_id:2,
    /// slice_temporal_mvp_enabled_flag:1, slice_sao_luma_flag:1,
    /// slice_sao_chroma_flag:1, num_ref_idx_active_override_flag:1,
    /// mvd_l1_zero_flag:1, cabac_init_flag:1, slice_deblocking_filter_disabled_flag:2,
    /// slice_loop_filter_across_slices_enabled_flag:1, collocated_from_l0_flag:1.
    pub slice_fields: u32,
    pub pred_weight_table_bit_offset: u32,
    pub pred_weight_table_bit_length: u32,
    pub va_reserved: [u32; VA_PADDING_MEDIUM - 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAEncSequenceParameterBufferAV1 {
    pub seq_profile: u8,
    pub seq_level_idx: u8,
    pub seq_tier: u8,
    pub hierarchical_flag: u8,
    pub intra_period: u32,
    pub ip_period: u32,
    pub bits_per_second: u32,
    /// still_picture:1, use_128x128_superblock:1, enable_filter_intra:1,
    /// enable_intra_edge_filter:1, enable_interintra_compound:1,
    /// enable_masked_compound:1, enable_warped_motion:1, enable_dual_filter:1,
    /// enable_order_hint:1, enable_jnt_comp:1, enable_ref_frame_mvs:1,
    /// enable_superres:1, enable_cdef:1, enable_restoration:1,
    /// bit_depth_minus8:3, subsampling_x:1, subsampling_y:1, mono_chrome:1.
    pub seq_fields: u32,
    pub order_hint_bits_minus_1: u8,
    pub va_reserved: [u32; VA_PADDING_HIGH],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAEncSegParamAV1 {
    pub seg_flags: u8,
    pub segment_number: u8,
    pub feature_data: [[i16; 8]; 8],
    pub feature_mask: [u8; 8],
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAEncWarpedMotionParamsAV1 {
    pub wmtype: c_int,
    pub wmmat: [i32; 8],
    pub invalid: u8,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAEncPictureParameterBufferAV1 {
    pub frame_width_minus_1: u16,
    pub frame_height_minus_1: u16,
    pub reconstructed_frame: VASurfaceID,
    pub coded_buf: VABufferID,
    pub reference_frames: [VASurfaceID; 8],
    pub ref_frame_idx: [u8; 7],
    pub hierarchical_level_plus1: u8,
    pub primary_ref_frame: u8,
    pub order_hint: u8,
    pub refresh_frame_flags: u8,
    pub reserved8bits1: u8,
    /// search_idx0:3 to search_idx6:3, each 1 + an index into `ref_frame_idx`.
    pub ref_frame_ctrl_l0: u32,
    pub ref_frame_ctrl_l1: u32,
    /// frame_type:2, error_resilient_mode:1, disable_cdf_update:1, use_superres:1,
    /// allow_high_precision_mv:1, use_ref_frame_mvs:1, disable_frame_end_update_cdf:1,
    /// reduced_tx_set:1, enable_frame_obu:1, long_term_reference:1,
    /// disable_frame_recon:1, allow_intrabc:1, palette_mode_enable:1,
    /// allow_screen_content_tools:1, force_integer_mv:1.
    pub picture_flags: u32,
    pub seg_id_block_size: u8,
    pub num_tile_groups_minus1: u8,
    pub temporal_id: u8,
    pub filter_level: [u8; 2],
    pub filter_level_u: u8,
    pub filter_level_v: u8,
    /// sharpness_level:3, mode_ref_delta_enabled:1, mode_ref_delta_update:1.
    pub loop_filter_flags: u8,
    pub superres_scale_denominator: u8,
    pub interpolation_filter: u8,
    pub ref_deltas: [i8; 8],
    pub mode_deltas: [i8; 2],
    pub base_qindex: u8,
    pub y_dc_delta_q: i8,
    pub u_dc_delta_q: i8,
    pub u_ac_delta_q: i8,
    pub v_dc_delta_q: i8,
    pub v_ac_delta_q: i8,
    pub min_base_qindex: u8,
    pub max_base_qindex: u8,
    pub qmatrix_flags: u16,
    pub reserved16bits1: u16,
    /// delta_q_present:1, delta_q_res:2, delta_lf_present:1, delta_lf_res:2,
    /// delta_lf_multi:1, tx_mode:2, reference_mode:2, skip_mode_present:1.
    pub mode_control_flags: u32,
    pub segments: VAEncSegParamAV1,
    pub tile_cols: u8,
    pub tile_rows: u8,
    pub reserved16bits2: u16,
    pub width_in_sbs_minus_1: [u16; 63],
    pub height_in_sbs_minus_1: [u16; 63],
    pub context_update_tile_id: u16,
    pub cdef_damping_minus_3: u8,
    pub cdef_bits: u8,
    pub cdef_y_strengths: [u8; 8],
    pub cdef_uv_strengths: [u8; 8],
    pub loop_restoration_flags: u16,
    pub wm: [VAEncWarpedMotionParamsAV1; 7],
    pub bit_offset_qindex: u32,
    pub bit_offset_segmentation: u32,
    pub bit_offset_loopfilter_params: u32,
    pub bit_offset_cdef_params: u32,
    pub size_in_bits_cdef_params: u32,
    pub byte_offset_frame_hdr_obu_size: u32,
    pub size_in_bits_frame_hdr_obu: u32,
    /// obu_extension_flag:1, obu_has_size_field:1, temporal_id:3, spatial_id:2.
    pub tile_group_obu_hdr_info: u8,
    pub number_skip_frames: u8,
    pub reserved16bits3: u16,
    pub skip_frames_reduced_size: i32,
    pub va_reserved: [u32; VA_PADDING_HIGH],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VAEncTileGroupBufferAV1 {
    pub tg_start: u8,
    pub tg_end: u8,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VAEncMiscParameterRateControl {
    pub bits_per_second: u32,
    pub target_percentage: u32,
    pub window_size: u32,
    pub initial_qp: u32,
    pub min_qp: u32,
    pub basic_unit_size: u32,
    /// reset:1, disable_frame_skip:1, disable_bit_stuffing:1, ...
    pub rc_flags: u32,
    pub ICQ_quality_factor: u32,
    pub max_qp: u32,
    pub quality_factor: u32,
    pub target_frame_size: u32,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VAEncMiscParameterFrameRate {
    /// Frames per second, or denominator << 16 | numerator.
    pub framerate: u32,
    pub framerate_flags: u32,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VAEncMiscParameterHRD {
    pub initial_buffer_fullness: u32,
    pub buffer_size: u32,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VAEncPackedHeaderParameterBuffer {
    pub type_: u32,
    pub bit_length: u32,
    pub has_emulation_bytes: u8,
    pub va_reserved: [u32; VA_PADDING_LOW],
}

/// A zeroed parameter structure.
pub fn zeroed<T: Copy>() -> T {
    // SAFETY: Only used for the plain C structures above, valid all zero.
    unsafe { std::mem::zeroed() }
}

/// `VAEncMiscParameterBuffer` with `value` after its type, as one buffer.
pub fn misc<T: Copy>(kind: u32, value: &T) -> Vec<u8> {
    let mut out = kind.to_ne_bytes().to_vec();
    // SAFETY: Reading the bytes of a plain C structure.
    out.extend_from_slice(unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), std::mem::size_of::<T>()) });
    out
}

pub type VaInitialize = unsafe extern "C" fn(VADisplay, *mut c_int, *mut c_int) -> VAStatus;
pub type VaTerminate = unsafe extern "C" fn(VADisplay) -> VAStatus;
pub type VaMessageCallback = unsafe extern "C" fn(*mut c_void, *const c_char);
pub type VaSetInfoCallback =
    unsafe extern "C" fn(VADisplay, Option<VaMessageCallback>, *mut c_void) -> Option<VaMessageCallback>;
pub type VaErrorStr = unsafe extern "C" fn(VAStatus) -> *const c_char;
pub type VaQueryVendorString = unsafe extern "C" fn(VADisplay) -> *const c_char;
pub type VaMaxNumEntrypoints = unsafe extern "C" fn(VADisplay) -> c_int;
pub type VaQueryConfigEntrypoints = unsafe extern "C" fn(VADisplay, c_int, *mut c_int, *mut c_int) -> VAStatus;
pub type VaGetConfigAttributes = unsafe extern "C" fn(VADisplay, c_int, c_int, *mut VAConfigAttrib, c_int) -> VAStatus;
pub type VaCreateConfig = unsafe extern "C" fn(VADisplay, c_int, c_int, *mut VAConfigAttrib, c_int, *mut VAConfigID) -> VAStatus;
pub type VaDestroyConfig = unsafe extern "C" fn(VADisplay, VAConfigID) -> VAStatus;
pub type VaCreateSurfaces =
    unsafe extern "C" fn(VADisplay, c_uint, c_uint, c_uint, *mut VASurfaceID, c_uint, *mut c_void, c_uint) -> VAStatus;
pub type VaDestroySurfaces = unsafe extern "C" fn(VADisplay, *mut VASurfaceID, c_int) -> VAStatus;
pub type VaCreateContext =
    unsafe extern "C" fn(VADisplay, VAConfigID, c_int, c_int, c_int, *mut VASurfaceID, c_int, *mut VAContextID) -> VAStatus;
pub type VaDestroyContext = unsafe extern "C" fn(VADisplay, VAContextID) -> VAStatus;
pub type VaCreateBuffer =
    unsafe extern "C" fn(VADisplay, VAContextID, c_int, c_uint, c_uint, *mut c_void, *mut VABufferID) -> VAStatus;
pub type VaDestroyBuffer = unsafe extern "C" fn(VADisplay, VABufferID) -> VAStatus;
pub type VaMapBuffer = unsafe extern "C" fn(VADisplay, VABufferID, *mut *mut c_void) -> VAStatus;
pub type VaUnmapBuffer = unsafe extern "C" fn(VADisplay, VABufferID) -> VAStatus;
pub type VaBeginPicture = unsafe extern "C" fn(VADisplay, VAContextID, VASurfaceID) -> VAStatus;
pub type VaRenderPicture = unsafe extern "C" fn(VADisplay, VAContextID, *mut VABufferID, c_int) -> VAStatus;
pub type VaEndPicture = unsafe extern "C" fn(VADisplay, VAContextID) -> VAStatus;
pub type VaSyncSurface = unsafe extern "C" fn(VADisplay, VASurfaceID) -> VAStatus;
pub type VaDeriveImage = unsafe extern "C" fn(VADisplay, VASurfaceID, *mut VAImage) -> VAStatus;
pub type VaCreateImage = unsafe extern "C" fn(VADisplay, *mut VAImageFormat, c_int, c_int, *mut VAImage) -> VAStatus;
pub type VaPutImage = unsafe extern "C" fn(
    VADisplay,
    VASurfaceID,
    VAImageID,
    c_int,
    c_int,
    c_uint,
    c_uint,
    c_int,
    c_int,
    c_uint,
    c_uint,
) -> VAStatus;
pub type VaDestroyImage = unsafe extern "C" fn(VADisplay, VAImageID) -> VAStatus;
pub type VaGetImage = unsafe extern "C" fn(VADisplay, VASurfaceID, c_int, c_int, c_uint, c_uint, VAImageID) -> VAStatus;
pub type VaGetDisplayDrm = unsafe extern "C" fn(c_int) -> VADisplay;

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    /// Sizes and offsets as a C compiler lays out libva's headers on 64-bit
    /// Linux, as a C compiler gave them for the real headers.
    #[test]
    fn lays_out_like_libva() {
        assert_eq!(size_of::<VAConfigAttrib>(), 8);
        assert_eq!(size_of::<VAImageFormat>(), 48);
        assert_eq!(size_of::<VAImage>(), 120);
        assert_eq!(offset_of!(VAImage, buf), 52);
        assert_eq!(offset_of!(VAImage, pitches), 68);
        assert_eq!(offset_of!(VAImage, offsets), 80);
        assert_eq!(size_of::<VACodedBufferSegment>(), 48);
        assert_eq!(offset_of!(VACodedBufferSegment, buf), 16);
        assert_eq!(size_of::<VAPictureH264>(), 36);
        assert_eq!(size_of::<VAEncSequenceParameterBufferH264>(), SEQ);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferH264, seq_fields), 28);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferH264, offset_for_ref_frame), 44);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferH264, frame_crop_left_offset), 1072);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferH264, vui_fields), 1092);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferH264, time_scale), 1112);
        assert_eq!(size_of::<VAEncPictureParameterBufferH264>(), PIC);
        assert_eq!(offset_of!(VAEncPictureParameterBufferH264, coded_buf), 612);
        assert_eq!(offset_of!(VAEncPictureParameterBufferH264, frame_num), 620);
        assert_eq!(offset_of!(VAEncPictureParameterBufferH264, pic_fields), 628);
        assert_eq!(size_of::<VAEncSliceParameterBufferH264>(), SLICE);
        assert_eq!(offset_of!(VAEncSliceParameterBufferH264, RefPicList0), 36);
        assert_eq!(offset_of!(VAEncSliceParameterBufferH264, cabac_init_idc), SLICE_CABAC);
        assert_eq!(size_of::<VAEncMiscParameterRateControl>(), 60);
        assert_eq!(size_of::<VAEncPackedHeaderParameterBuffer>(), 28);
        assert_eq!(size_of::<VAEncSequenceParameterBufferHEVC>(), 116);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferHEVC, pic_width_in_luma_samples), 20);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferHEVC, seq_fields), 24);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferHEVC, pcm_sample_bit_depth_luma_minus1), 36);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferHEVC, vui_fields), 56);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferHEVC, sar_width), 64);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferHEVC, vui_num_units_in_tick), 72);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferHEVC, max_bits_per_min_cu_denom), 83);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferHEVC, scc_fields), 84);
        assert_eq!(size_of::<VAEncPictureParameterBufferHEVC>(), 576);
        assert_eq!(offset_of!(VAEncPictureParameterBufferHEVC, coded_buf), 448);
        assert_eq!(offset_of!(VAEncPictureParameterBufferHEVC, column_width_minus1), 460);
        assert_eq!(offset_of!(VAEncPictureParameterBufferHEVC, row_height_minus1), 479);
        assert_eq!(offset_of!(VAEncPictureParameterBufferHEVC, nal_unit_type), 505);
        assert_eq!(offset_of!(VAEncPictureParameterBufferHEVC, pic_fields), 508);
        assert_eq!(offset_of!(VAEncPictureParameterBufferHEVC, scc_fields), 514);
        assert_eq!(size_of::<VAEncSliceParameterBufferHEVC>(), 1076);
        assert_eq!(offset_of!(VAEncSliceParameterBufferHEVC, ref_pic_list0), 12);
        assert_eq!(offset_of!(VAEncSliceParameterBufferHEVC, ref_pic_list1), 432);
        assert_eq!(offset_of!(VAEncSliceParameterBufferHEVC, delta_luma_weight_l0), 854);
        assert_eq!(offset_of!(VAEncSliceParameterBufferHEVC, chroma_offset_l1), 1004);
        assert_eq!(offset_of!(VAEncSliceParameterBufferHEVC, max_num_merge_cand), 1034);
        assert_eq!(offset_of!(VAEncSliceParameterBufferHEVC, slice_fields), 1040);
        assert_eq!(offset_of!(VAEncSliceParameterBufferHEVC, pred_weight_table_bit_offset), 1044);
        assert_eq!(size_of::<VAEncSequenceParameterBufferAV1>(), 88);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferAV1, seq_fields), 16);
        assert_eq!(offset_of!(VAEncSequenceParameterBufferAV1, order_hint_bits_minus_1), 20);
        assert_eq!(size_of::<VAEncSegParamAV1>(), 156);
        assert_eq!(offset_of!(VAEncSegParamAV1, feature_mask), 130);
        assert_eq!(size_of::<VAEncWarpedMotionParamsAV1>(), 56);
        assert_eq!(offset_of!(VAEncWarpedMotionParamsAV1, invalid), 36);
        assert_eq!(size_of::<VAEncPictureParameterBufferAV1>(), 1032);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, reference_frames), 12);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, ref_frame_idx), 44);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, primary_ref_frame), 52);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, refresh_frame_flags), 54);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, ref_frame_ctrl_l0), 56);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, picture_flags), 64);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, filter_level), 71);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, loop_filter_flags), 75);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, ref_deltas), 78);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, base_qindex), 88);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, qmatrix_flags), 96);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, mode_control_flags), 100);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, segments), 104);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, tile_cols), 260);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, height_in_sbs_minus_1), 390);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, context_update_tile_id), 516);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, cdef_y_strengths), 520);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, loop_restoration_flags), 536);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, wm), 540);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, bit_offset_qindex), 932);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, byte_offset_frame_hdr_obu_size), 952);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, tile_group_obu_hdr_info), 960);
        assert_eq!(offset_of!(VAEncPictureParameterBufferAV1, skip_frames_reduced_size), 964);
        assert_eq!(size_of::<VAEncTileGroupBufferAV1>(), 20);
        assert_eq!(size_of::<VAPictureParameterBufferH264>(), 672);
        assert_eq!(offset_of!(VAPictureParameterBufferH264, ReferenceFrames), 36);
        assert_eq!(offset_of!(VAPictureParameterBufferH264, num_ref_frames), 618);
        assert_eq!(offset_of!(VAPictureParameterBufferH264, seq_fields), 620);
        assert_eq!(offset_of!(VAPictureParameterBufferH264, pic_init_qp_minus26), 628);
        assert_eq!(offset_of!(VAPictureParameterBufferH264, pic_fields), 632);
        assert_eq!(offset_of!(VAPictureParameterBufferH264, frame_num), 636);
        assert_eq!(size_of::<VAIQMatrixBufferH264>(), 240);
        assert_eq!(offset_of!(VAIQMatrixBufferH264, ScalingList8x8), 96);
        assert_eq!(size_of::<VASliceParameterBufferH264>(), 3128);
        assert_eq!(offset_of!(VASliceParameterBufferH264, slice_data_bit_offset), 12);
        assert_eq!(offset_of!(VASliceParameterBufferH264, slice_beta_offset_div2), 24);
        assert_eq!(offset_of!(VASliceParameterBufferH264, RefPicList0), 28);
        assert_eq!(offset_of!(VASliceParameterBufferH264, RefPicList1), 1180);
        assert_eq!(offset_of!(VASliceParameterBufferH264, luma_log2_weight_denom), 2332);
        assert_eq!(offset_of!(VASliceParameterBufferH264, luma_weight_l0), 2336);
        assert_eq!(offset_of!(VASliceParameterBufferH264, chroma_weight_l0_flag), 2464);
        assert_eq!(offset_of!(VASliceParameterBufferH264, chroma_weight_l0), 2466);
        assert_eq!(offset_of!(VASliceParameterBufferH264, luma_weight_l1_flag), 2722);
        assert_eq!(offset_of!(VASliceParameterBufferH264, chroma_weight_l1), 2854);
        assert_eq!(offset_of!(VASliceParameterBufferH264, chroma_offset_l1), 2982);
        assert_eq!(offset_of!(VASliceParameterBufferH264, va_reserved), 3112);
        assert_eq!(size_of::<VAPictureHEVC>(), 28);
        assert_eq!(size_of::<VAPictureParameterBufferHEVC>(), 604);
        assert_eq!(offset_of!(VAPictureParameterBufferHEVC, ReferenceFrames), 28);
        assert_eq!(offset_of!(VAPictureParameterBufferHEVC, pic_fields), 452);
        assert_eq!(offset_of!(VAPictureParameterBufferHEVC, init_qp_minus26), 469);
        assert_eq!(offset_of!(VAPictureParameterBufferHEVC, column_width_minus1), 476);
        assert_eq!(offset_of!(VAPictureParameterBufferHEVC, row_height_minus1), 514);
        assert_eq!(offset_of!(VAPictureParameterBufferHEVC, slice_parsing_fields), 556);
        assert_eq!(offset_of!(VAPictureParameterBufferHEVC, num_extra_slice_header_bits), 567);
        assert_eq!(offset_of!(VAPictureParameterBufferHEVC, st_rps_bits), 568);
        assert_eq!(size_of::<VASliceParameterBufferHEVC>(), 264);
        assert_eq!(offset_of!(VASliceParameterBufferHEVC, slice_data_byte_offset), 12);
        assert_eq!(offset_of!(VASliceParameterBufferHEVC, RefPicList), 20);
        assert_eq!(offset_of!(VASliceParameterBufferHEVC, LongSliceFlags), 52);
        assert_eq!(offset_of!(VASliceParameterBufferHEVC, slice_tc_offset_div2), 63);
        assert_eq!(offset_of!(VASliceParameterBufferHEVC, delta_luma_weight_l0), 66);
        assert_eq!(offset_of!(VASliceParameterBufferHEVC, ChromaOffsetL0), 126);
        assert_eq!(offset_of!(VASliceParameterBufferHEVC, ChromaOffsetL1), 216);
        assert_eq!(offset_of!(VASliceParameterBufferHEVC, five_minus_max_num_merge_cand), 246);
        assert_eq!(offset_of!(VASliceParameterBufferHEVC, num_entry_point_offsets), 248);
        assert_eq!(offset_of!(VASliceParameterBufferHEVC, slice_data_num_emu_prevn_bytes), 252);
        assert_eq!(size_of::<VAIQMatrixBufferHEVC>(), 1016);
        assert_eq!(offset_of!(VAIQMatrixBufferHEVC, ScalingList32x32), 864);
        assert_eq!(offset_of!(VAIQMatrixBufferHEVC, ScalingListDC16x16), 992);
        assert_eq!(size_of::<VADecPictureParameterBufferVP9>(), 92);
        assert_eq!(offset_of!(VADecPictureParameterBufferVP9, reference_frames), 4);
        assert_eq!(offset_of!(VADecPictureParameterBufferVP9, pic_fields), 36);
        assert_eq!(offset_of!(VADecPictureParameterBufferVP9, frame_header_length_in_bytes), 44);
        assert_eq!(offset_of!(VADecPictureParameterBufferVP9, first_partition_size), 46);
        assert_eq!(offset_of!(VADecPictureParameterBufferVP9, segment_pred_probs), 55);
        assert_eq!(offset_of!(VADecPictureParameterBufferVP9, profile), 58);
        assert_eq!(size_of::<VASegmentParameterVP9>(), 36);
        assert_eq!(offset_of!(VASegmentParameterVP9, filter_level), 2);
        assert_eq!(offset_of!(VASegmentParameterVP9, luma_ac_quant_scale), 10);
        assert_eq!(size_of::<VASliceParameterBufferVP9>(), 316);
        assert_eq!(offset_of!(VASliceParameterBufferVP9, seg_param), 12);
        assert_eq!(size_of::<VAPictureParameterBufferMPEG2>(), 40);
        assert_eq!(offset_of!(VAPictureParameterBufferMPEG2, picture_coding_type), 12);
        assert_eq!(offset_of!(VAPictureParameterBufferMPEG2, picture_coding_extension), 20);
        assert_eq!(size_of::<VAIQMatrixBufferMPEG2>(), 288);
        assert_eq!(offset_of!(VAIQMatrixBufferMPEG2, matrices), 16);
        assert_eq!(size_of::<VASliceParameterBufferMPEG2>(), 48);
        assert_eq!(offset_of!(VASliceParameterBufferMPEG2, intra_slice_flag), 28);
        assert_eq!(size_of::<VAPictureParameterBufferVP8>(), 112);
        assert_eq!(offset_of!(VAPictureParameterBufferVP8, pic_fields), 24);
        assert_eq!(offset_of!(VAPictureParameterBufferVP8, loop_filter_level), 31);
        assert_eq!(offset_of!(VAPictureParameterBufferVP8, prob_skip_false), 43);
        assert_eq!(offset_of!(VAPictureParameterBufferVP8, y_mode_probs), 47);
        assert_eq!(offset_of!(VAPictureParameterBufferVP8, mv_probs), 54);
        assert_eq!(offset_of!(VAPictureParameterBufferVP8, bool_coder_ctx), 92);
        assert_eq!(offset_of!(VAPictureParameterBufferVP8, va_reserved), 96);
        assert_eq!(size_of::<VASliceParameterBufferVP8>(), 72);
        assert_eq!(offset_of!(VASliceParameterBufferVP8, num_of_partitions), 16);
        assert_eq!(offset_of!(VASliceParameterBufferVP8, partition_size), 20);
        assert_eq!(size_of::<VAProbabilityDataBufferVP8>(), 1072);
        assert_eq!(size_of::<VAIQMatrixBufferVP8>(), 64);
    }

    const SEQ: usize = 1132;
    const PIC: usize = 648;
    const SLICE: usize = 3140;
    const SLICE_CABAC: usize = 3118;
}
