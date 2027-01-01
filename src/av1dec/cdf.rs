//! The CDF arrays of the tile syntax and what the specification does with
//! them between tiles and frames.
//!
//! Each field is named after the specification's CDF variable, in snake
//! case without the `Tile` prefix and the `Cdf` suffix, and is indexed as
//! the "Cdf selection process" indexes it: `&mut cdfs.y_mode[ctx]` is
//! `TileYModeCdf[ ctx ]`. Each innermost array holds the N cumulative
//! values of the CDF, the last one 32768, then the symbol counter, as
//! [`Msac::symbol`](super::msac::Msac::symbol) takes them.
//!
//! The file is generated from the specification text.

#![allow(dead_code)]

use super::cdf_tables::*;

/// Every CDF array the tile syntax reads.
#[derive(Clone)]
pub(crate) struct Cdfs {
    /// `TileIntraFrameYModeCdf`: reset to the default by `init_symbol`, not saved with the others.
    pub intra_frame_y_mode: [[[u16; 14]; 5]; 5],
    /// `TileYModeCdf`.
    pub y_mode: [[u16; 14]; 4],
    /// `TileUVModeCflNotAllowedCdf`.
    pub uv_mode_cfl_not_allowed: [[u16; 14]; 13],
    /// `TileUVModeCflAllowedCdf`.
    pub uv_mode_cfl_allowed: [[u16; 15]; 13],
    /// `TileAngleDeltaCdf`.
    pub angle_delta: [[u16; 8]; 8],
    /// `TileIntrabcCdf`.
    pub intrabc: [u16; 3],
    /// `TilePartitionW8Cdf`.
    pub partition_w8: [[u16; 5]; 4],
    /// `TilePartitionW16Cdf`.
    pub partition_w16: [[u16; 11]; 4],
    /// `TilePartitionW32Cdf`.
    pub partition_w32: [[u16; 11]; 4],
    /// `TilePartitionW64Cdf`.
    pub partition_w64: [[u16; 11]; 4],
    /// `TilePartitionW128Cdf`.
    pub partition_w128: [[u16; 9]; 4],
    /// `TileTx8x8Cdf`.
    pub tx_8x8: [[u16; 3]; 3],
    /// `TileTx16x16Cdf`.
    pub tx_16x16: [[u16; 4]; 3],
    /// `TileTx32x32Cdf`.
    pub tx_32x32: [[u16; 4]; 3],
    /// `TileTx64x64Cdf`.
    pub tx_64x64: [[u16; 4]; 3],
    /// `TileTxfmSplitCdf`.
    pub txfm_split: [[u16; 3]; 21],
    /// `TileFilterIntraModeCdf`.
    pub filter_intra_mode: [u16; 6],
    /// `TileFilterIntraCdf`.
    pub filter_intra: [[u16; 3]; 22],
    /// `TileSegmentIdCdf`.
    pub segment_id: [[u16; 9]; 3],
    /// `TileSegmentIdPredictedCdf`.
    pub segment_id_predicted: [[u16; 3]; 3],
    /// `TileMvClass0HpCdf`.
    pub mv_class0_hp: [[[u16; 3]; 2]; 2],
    /// `TileMvHpCdf`.
    pub mv_hp: [[[u16; 3]; 2]; 2],
    /// `TileMvSignCdf`.
    pub mv_sign: [[[u16; 3]; 2]; 2],
    /// `TileMvBitCdf`.
    pub mv_bit: [[[[u16; 3]; 10]; 2]; 2],
    /// `TileMvClass0BitCdf`.
    pub mv_class0_bit: [[[u16; 3]; 2]; 2],
    /// `TileNewMvCdf`.
    pub new_mv: [[u16; 3]; 6],
    /// `TileZeroMvCdf`.
    pub zero_mv: [[u16; 3]; 2],
    /// `TileRefMvCdf`.
    pub ref_mv: [[u16; 3]; 6],
    /// `TileDrlModeCdf`.
    pub drl_mode: [[u16; 3]; 3],
    /// `TileIsInterCdf`.
    pub is_inter: [[u16; 3]; 4],
    /// `TileCompModeCdf`.
    pub comp_mode: [[u16; 3]; 5],
    /// `TileSkipModeCdf`.
    pub skip_mode: [[u16; 3]; 3],
    /// `TileSkipCdf`.
    pub skip: [[u16; 3]; 3],
    /// `TileCompRefCdf`.
    pub comp_ref: [[[u16; 3]; 3]; 3],
    /// `TileCompBwdRefCdf`.
    pub comp_bwd_ref: [[[u16; 3]; 2]; 3],
    /// `TileSingleRefCdf`.
    pub single_ref: [[[u16; 3]; 6]; 3],
    /// `TileCompoundModeCdf`.
    pub compound_mode: [[u16; 9]; 8],
    /// `TileInterpFilterCdf`.
    pub interp_filter: [[u16; 4]; 16],
    /// `TileMotionModeCdf`.
    pub motion_mode: [[u16; 4]; 22],
    /// `TileMvJointCdf`.
    pub mv_joint: [[u16; 5]; 2],
    /// `TileMvClassCdf`.
    pub mv_class: [[[u16; 12]; 2]; 2],
    /// `TileMvClass0FrCdf`.
    pub mv_class0_fr: [[[[u16; 5]; 2]; 2]; 2],
    /// `TileMvFrCdf`.
    pub mv_fr: [[[u16; 5]; 2]; 2],
    /// `TilePaletteYSizeCdf`.
    pub palette_y_size: [[u16; 8]; 7],
    /// `TilePaletteUVSizeCdf`.
    pub palette_uv_size: [[u16; 8]; 7],
    /// `TilePaletteSize2YColorCdf`.
    pub palette_size_2_y_color: [[u16; 3]; 5],
    /// `TilePaletteSize3YColorCdf`.
    pub palette_size_3_y_color: [[u16; 4]; 5],
    /// `TilePaletteSize4YColorCdf`.
    pub palette_size_4_y_color: [[u16; 5]; 5],
    /// `TilePaletteSize5YColorCdf`.
    pub palette_size_5_y_color: [[u16; 6]; 5],
    /// `TilePaletteSize6YColorCdf`.
    pub palette_size_6_y_color: [[u16; 7]; 5],
    /// `TilePaletteSize7YColorCdf`.
    pub palette_size_7_y_color: [[u16; 8]; 5],
    /// `TilePaletteSize8YColorCdf`.
    pub palette_size_8_y_color: [[u16; 9]; 5],
    /// `TilePaletteSize2UVColorCdf`.
    pub palette_size_2_uv_color: [[u16; 3]; 5],
    /// `TilePaletteSize3UVColorCdf`.
    pub palette_size_3_uv_color: [[u16; 4]; 5],
    /// `TilePaletteSize4UVColorCdf`.
    pub palette_size_4_uv_color: [[u16; 5]; 5],
    /// `TilePaletteSize5UVColorCdf`.
    pub palette_size_5_uv_color: [[u16; 6]; 5],
    /// `TilePaletteSize6UVColorCdf`.
    pub palette_size_6_uv_color: [[u16; 7]; 5],
    /// `TilePaletteSize7UVColorCdf`.
    pub palette_size_7_uv_color: [[u16; 8]; 5],
    /// `TilePaletteSize8UVColorCdf`.
    pub palette_size_8_uv_color: [[u16; 9]; 5],
    /// `TilePaletteYModeCdf`.
    pub palette_y_mode: [[[u16; 3]; 3]; 7],
    /// `TilePaletteUVModeCdf`.
    pub palette_uv_mode: [[u16; 3]; 2],
    /// `TileDeltaQCdf`.
    pub delta_q: [u16; 5],
    /// `TileDeltaLFCdf`.
    pub delta_lf: [u16; 5],
    /// `TileDeltaLFMultiCdf`.
    pub delta_lf_multi: [[u16; 5]; 4],
    /// `TileIntraTxTypeSet1Cdf`.
    pub intra_tx_type_set1: [[[u16; 8]; 13]; 2],
    /// `TileIntraTxTypeSet2Cdf`.
    pub intra_tx_type_set2: [[[u16; 6]; 13]; 3],
    /// `TileInterTxTypeSet1Cdf`.
    pub inter_tx_type_set1: [[u16; 17]; 2],
    /// `TileInterTxTypeSet2Cdf`.
    pub inter_tx_type_set2: [u16; 13],
    /// `TileInterTxTypeSet3Cdf`.
    pub inter_tx_type_set3: [[u16; 3]; 4],
    /// `TileCompoundIdxCdf`.
    pub compound_idx: [[u16; 3]; 6],
    /// `TileCompGroupIdxCdf`.
    pub comp_group_idx: [[u16; 3]; 6],
    /// `TileCompoundTypeCdf`.
    pub compound_type: [[u16; 3]; 22],
    /// `TileInterIntraCdf`.
    pub inter_intra: [[u16; 3]; 3],
    /// `TileInterIntraModeCdf`.
    pub inter_intra_mode: [[u16; 5]; 3],
    /// `TileWedgeIndexCdf`.
    pub wedge_index: [[u16; 17]; 22],
    /// `TileWedgeInterIntraCdf`.
    pub wedge_inter_intra: [[u16; 3]; 22],
    /// `TileUseObmcCdf`.
    pub use_obmc: [[u16; 3]; 22],
    /// `TileCompRefTypeCdf`.
    pub comp_ref_type: [[u16; 3]; 5],
    /// `TileUniCompRefCdf`.
    pub uni_comp_ref: [[[u16; 3]; 3]; 3],
    /// `TileCflSignCdf`.
    pub cfl_sign: [u16; 9],
    /// `TileCflAlphaCdf`.
    pub cfl_alpha: [[u16; 17]; 6],
    /// `TileUseWienerCdf`.
    pub use_wiener: [u16; 3],
    /// `TileUseSgrprojCdf`.
    pub use_sgrproj: [u16; 3],
    /// `TileRestorationTypeCdf`.
    pub restoration_type: [u16; 4],
    /// `TileTxbSkipCdf`.
    pub txb_skip: [[[u16; 3]; 13]; 5],
    /// `TileEobPt16Cdf`.
    pub eob_pt_16: [[[u16; 6]; 2]; 2],
    /// `TileEobPt32Cdf`.
    pub eob_pt_32: [[[u16; 7]; 2]; 2],
    /// `TileEobPt64Cdf`.
    pub eob_pt_64: [[[u16; 8]; 2]; 2],
    /// `TileEobPt128Cdf`.
    pub eob_pt_128: [[[u16; 9]; 2]; 2],
    /// `TileEobPt256Cdf`.
    pub eob_pt_256: [[[u16; 10]; 2]; 2],
    /// `TileEobPt512Cdf`.
    pub eob_pt_512: [[u16; 11]; 2],
    /// `TileEobPt1024Cdf`.
    pub eob_pt_1024: [[u16; 12]; 2],
    /// `TileEobExtraCdf`.
    pub eob_extra: [[[[u16; 3]; 9]; 2]; 5],
    /// `TileDcSignCdf`.
    pub dc_sign: [[[u16; 3]; 3]; 2],
    /// `TileCoeffBaseEobCdf`.
    pub coeff_base_eob: [[[[u16; 4]; 4]; 2]; 5],
    /// `TileCoeffBaseCdf`.
    pub coeff_base: [[[[u16; 5]; 42]; 2]; 5],
    /// `TileCoeffBrCdf`.
    pub coeff_br: [[[[u16; 5]; 21]; 2]; 5],
}

/// `idx` of `init_coeff_cdfs`: which of the default coefficient CDFs a
/// frame starts from.
#[inline]
pub(crate) fn coeff_cdf_q_ctx(base_q_idx: u8) -> usize {
    match base_q_idx {
        0..=20 => 0,
        21..=60 => 1,
        61..=120 => 2,
        _ => 3,
    }
}

impl Cdfs {
    /// The CDFs of a frame without a primary reference frame:
    /// `init_non_coeff_cdfs( )` then `init_coeff_cdfs( )`.
    pub fn new(base_q_idx: u8) -> Box<Cdfs> {
        let idx = coeff_cdf_q_ctx(base_q_idx);
        Box::new(Cdfs {
            intra_frame_y_mode: DEFAULT_INTRA_FRAME_Y_MODE_CDF,
            y_mode: DEFAULT_Y_MODE_CDF,
            uv_mode_cfl_not_allowed: DEFAULT_UV_MODE_CFL_NOT_ALLOWED_CDF,
            uv_mode_cfl_allowed: DEFAULT_UV_MODE_CFL_ALLOWED_CDF,
            angle_delta: DEFAULT_ANGLE_DELTA_CDF,
            intrabc: DEFAULT_INTRABC_CDF,
            partition_w8: DEFAULT_PARTITION_W8_CDF,
            partition_w16: DEFAULT_PARTITION_W16_CDF,
            partition_w32: DEFAULT_PARTITION_W32_CDF,
            partition_w64: DEFAULT_PARTITION_W64_CDF,
            partition_w128: DEFAULT_PARTITION_W128_CDF,
            tx_8x8: DEFAULT_TX_8X8_CDF,
            tx_16x16: DEFAULT_TX_16X16_CDF,
            tx_32x32: DEFAULT_TX_32X32_CDF,
            tx_64x64: DEFAULT_TX_64X64_CDF,
            txfm_split: DEFAULT_TXFM_SPLIT_CDF,
            filter_intra_mode: DEFAULT_FILTER_INTRA_MODE_CDF,
            filter_intra: DEFAULT_FILTER_INTRA_CDF,
            segment_id: DEFAULT_SEGMENT_ID_CDF,
            segment_id_predicted: DEFAULT_SEGMENT_ID_PREDICTED_CDF,
            mv_class0_hp: [[DEFAULT_MV_CLASS0_HP_CDF; 2]; 2],
            mv_hp: [[DEFAULT_MV_HP_CDF; 2]; 2],
            mv_sign: [[DEFAULT_MV_SIGN_CDF; 2]; 2],
            mv_bit: [[DEFAULT_MV_BIT_CDF; 2]; 2],
            mv_class0_bit: [[DEFAULT_MV_CLASS0_BIT_CDF; 2]; 2],
            new_mv: DEFAULT_NEW_MV_CDF,
            zero_mv: DEFAULT_ZERO_MV_CDF,
            ref_mv: DEFAULT_REF_MV_CDF,
            drl_mode: DEFAULT_DRL_MODE_CDF,
            is_inter: DEFAULT_IS_INTER_CDF,
            comp_mode: DEFAULT_COMP_MODE_CDF,
            skip_mode: DEFAULT_SKIP_MODE_CDF,
            skip: DEFAULT_SKIP_CDF,
            comp_ref: DEFAULT_COMP_REF_CDF,
            comp_bwd_ref: DEFAULT_COMP_BWD_REF_CDF,
            single_ref: DEFAULT_SINGLE_REF_CDF,
            compound_mode: DEFAULT_COMPOUND_MODE_CDF,
            interp_filter: DEFAULT_INTERP_FILTER_CDF,
            motion_mode: DEFAULT_MOTION_MODE_CDF,
            mv_joint: [DEFAULT_MV_JOINT_CDF; 2],
            mv_class: [DEFAULT_MV_CLASS_CDF; 2],
            mv_class0_fr: [DEFAULT_MV_CLASS0_FR_CDF; 2],
            mv_fr: [DEFAULT_MV_FR_CDF; 2],
            palette_y_size: DEFAULT_PALETTE_Y_SIZE_CDF,
            palette_uv_size: DEFAULT_PALETTE_UV_SIZE_CDF,
            palette_size_2_y_color: DEFAULT_PALETTE_SIZE_2_Y_COLOR_CDF,
            palette_size_3_y_color: DEFAULT_PALETTE_SIZE_3_Y_COLOR_CDF,
            palette_size_4_y_color: DEFAULT_PALETTE_SIZE_4_Y_COLOR_CDF,
            palette_size_5_y_color: DEFAULT_PALETTE_SIZE_5_Y_COLOR_CDF,
            palette_size_6_y_color: DEFAULT_PALETTE_SIZE_6_Y_COLOR_CDF,
            palette_size_7_y_color: DEFAULT_PALETTE_SIZE_7_Y_COLOR_CDF,
            palette_size_8_y_color: DEFAULT_PALETTE_SIZE_8_Y_COLOR_CDF,
            palette_size_2_uv_color: DEFAULT_PALETTE_SIZE_2_UV_COLOR_CDF,
            palette_size_3_uv_color: DEFAULT_PALETTE_SIZE_3_UV_COLOR_CDF,
            palette_size_4_uv_color: DEFAULT_PALETTE_SIZE_4_UV_COLOR_CDF,
            palette_size_5_uv_color: DEFAULT_PALETTE_SIZE_5_UV_COLOR_CDF,
            palette_size_6_uv_color: DEFAULT_PALETTE_SIZE_6_UV_COLOR_CDF,
            palette_size_7_uv_color: DEFAULT_PALETTE_SIZE_7_UV_COLOR_CDF,
            palette_size_8_uv_color: DEFAULT_PALETTE_SIZE_8_UV_COLOR_CDF,
            palette_y_mode: DEFAULT_PALETTE_Y_MODE_CDF,
            palette_uv_mode: DEFAULT_PALETTE_UV_MODE_CDF,
            delta_q: DEFAULT_DELTA_Q_CDF,
            delta_lf: DEFAULT_DELTA_LF_CDF,
            delta_lf_multi: [DEFAULT_DELTA_LF_CDF; 4],
            intra_tx_type_set1: DEFAULT_INTRA_TX_TYPE_SET1_CDF,
            intra_tx_type_set2: DEFAULT_INTRA_TX_TYPE_SET2_CDF,
            inter_tx_type_set1: DEFAULT_INTER_TX_TYPE_SET1_CDF,
            inter_tx_type_set2: DEFAULT_INTER_TX_TYPE_SET2_CDF,
            inter_tx_type_set3: DEFAULT_INTER_TX_TYPE_SET3_CDF,
            compound_idx: DEFAULT_COMPOUND_IDX_CDF,
            comp_group_idx: DEFAULT_COMP_GROUP_IDX_CDF,
            compound_type: DEFAULT_COMPOUND_TYPE_CDF,
            inter_intra: DEFAULT_INTER_INTRA_CDF,
            inter_intra_mode: DEFAULT_INTER_INTRA_MODE_CDF,
            wedge_index: DEFAULT_WEDGE_INDEX_CDF,
            wedge_inter_intra: DEFAULT_WEDGE_INTER_INTRA_CDF,
            use_obmc: DEFAULT_USE_OBMC_CDF,
            comp_ref_type: DEFAULT_COMP_REF_TYPE_CDF,
            uni_comp_ref: DEFAULT_UNI_COMP_REF_CDF,
            cfl_sign: DEFAULT_CFL_SIGN_CDF,
            cfl_alpha: DEFAULT_CFL_ALPHA_CDF,
            use_wiener: DEFAULT_USE_WIENER_CDF,
            use_sgrproj: DEFAULT_USE_SGRPROJ_CDF,
            restoration_type: DEFAULT_RESTORATION_TYPE_CDF,
            txb_skip: DEFAULT_TXB_SKIP_CDF[idx],
            eob_pt_16: DEFAULT_EOB_PT_16_CDF[idx],
            eob_pt_32: DEFAULT_EOB_PT_32_CDF[idx],
            eob_pt_64: DEFAULT_EOB_PT_64_CDF[idx],
            eob_pt_128: DEFAULT_EOB_PT_128_CDF[idx],
            eob_pt_256: DEFAULT_EOB_PT_256_CDF[idx],
            eob_pt_512: DEFAULT_EOB_PT_512_CDF[idx],
            eob_pt_1024: DEFAULT_EOB_PT_1024_CDF[idx],
            eob_extra: DEFAULT_EOB_EXTRA_CDF[idx],
            dc_sign: DEFAULT_DC_SIGN_CDF[idx],
            coeff_base_eob: DEFAULT_COEFF_BASE_EOB_CDF[idx],
            coeff_base: DEFAULT_COEFF_BASE_CDF[idx],
            coeff_br: DEFAULT_COEFF_BR_CDF[idx],
        })
    }

    /// `init_non_coeff_cdfs( )`, called from the uncompressed header when
    /// `primary_ref_frame` is `PRIMARY_REF_NONE`: the CDFs not used by the
    /// coefficient syntax take their default values.
    pub fn init_non_coeff_cdfs(&mut self) {
        self.y_mode = DEFAULT_Y_MODE_CDF;
        self.uv_mode_cfl_not_allowed = DEFAULT_UV_MODE_CFL_NOT_ALLOWED_CDF;
        self.uv_mode_cfl_allowed = DEFAULT_UV_MODE_CFL_ALLOWED_CDF;
        self.angle_delta = DEFAULT_ANGLE_DELTA_CDF;
        self.intrabc = DEFAULT_INTRABC_CDF;
        self.partition_w8 = DEFAULT_PARTITION_W8_CDF;
        self.partition_w16 = DEFAULT_PARTITION_W16_CDF;
        self.partition_w32 = DEFAULT_PARTITION_W32_CDF;
        self.partition_w64 = DEFAULT_PARTITION_W64_CDF;
        self.partition_w128 = DEFAULT_PARTITION_W128_CDF;
        self.tx_8x8 = DEFAULT_TX_8X8_CDF;
        self.tx_16x16 = DEFAULT_TX_16X16_CDF;
        self.tx_32x32 = DEFAULT_TX_32X32_CDF;
        self.tx_64x64 = DEFAULT_TX_64X64_CDF;
        self.txfm_split = DEFAULT_TXFM_SPLIT_CDF;
        self.filter_intra_mode = DEFAULT_FILTER_INTRA_MODE_CDF;
        self.filter_intra = DEFAULT_FILTER_INTRA_CDF;
        self.segment_id = DEFAULT_SEGMENT_ID_CDF;
        self.segment_id_predicted = DEFAULT_SEGMENT_ID_PREDICTED_CDF;
        self.mv_class0_hp = [[DEFAULT_MV_CLASS0_HP_CDF; 2]; 2];
        self.mv_hp = [[DEFAULT_MV_HP_CDF; 2]; 2];
        self.mv_sign = [[DEFAULT_MV_SIGN_CDF; 2]; 2];
        self.mv_bit = [[DEFAULT_MV_BIT_CDF; 2]; 2];
        self.mv_class0_bit = [[DEFAULT_MV_CLASS0_BIT_CDF; 2]; 2];
        self.new_mv = DEFAULT_NEW_MV_CDF;
        self.zero_mv = DEFAULT_ZERO_MV_CDF;
        self.ref_mv = DEFAULT_REF_MV_CDF;
        self.drl_mode = DEFAULT_DRL_MODE_CDF;
        self.is_inter = DEFAULT_IS_INTER_CDF;
        self.comp_mode = DEFAULT_COMP_MODE_CDF;
        self.skip_mode = DEFAULT_SKIP_MODE_CDF;
        self.skip = DEFAULT_SKIP_CDF;
        self.comp_ref = DEFAULT_COMP_REF_CDF;
        self.comp_bwd_ref = DEFAULT_COMP_BWD_REF_CDF;
        self.single_ref = DEFAULT_SINGLE_REF_CDF;
        self.compound_mode = DEFAULT_COMPOUND_MODE_CDF;
        self.interp_filter = DEFAULT_INTERP_FILTER_CDF;
        self.motion_mode = DEFAULT_MOTION_MODE_CDF;
        self.mv_joint = [DEFAULT_MV_JOINT_CDF; 2];
        self.mv_class = [DEFAULT_MV_CLASS_CDF; 2];
        self.mv_class0_fr = [DEFAULT_MV_CLASS0_FR_CDF; 2];
        self.mv_fr = [DEFAULT_MV_FR_CDF; 2];
        self.palette_y_size = DEFAULT_PALETTE_Y_SIZE_CDF;
        self.palette_uv_size = DEFAULT_PALETTE_UV_SIZE_CDF;
        self.palette_size_2_y_color = DEFAULT_PALETTE_SIZE_2_Y_COLOR_CDF;
        self.palette_size_3_y_color = DEFAULT_PALETTE_SIZE_3_Y_COLOR_CDF;
        self.palette_size_4_y_color = DEFAULT_PALETTE_SIZE_4_Y_COLOR_CDF;
        self.palette_size_5_y_color = DEFAULT_PALETTE_SIZE_5_Y_COLOR_CDF;
        self.palette_size_6_y_color = DEFAULT_PALETTE_SIZE_6_Y_COLOR_CDF;
        self.palette_size_7_y_color = DEFAULT_PALETTE_SIZE_7_Y_COLOR_CDF;
        self.palette_size_8_y_color = DEFAULT_PALETTE_SIZE_8_Y_COLOR_CDF;
        self.palette_size_2_uv_color = DEFAULT_PALETTE_SIZE_2_UV_COLOR_CDF;
        self.palette_size_3_uv_color = DEFAULT_PALETTE_SIZE_3_UV_COLOR_CDF;
        self.palette_size_4_uv_color = DEFAULT_PALETTE_SIZE_4_UV_COLOR_CDF;
        self.palette_size_5_uv_color = DEFAULT_PALETTE_SIZE_5_UV_COLOR_CDF;
        self.palette_size_6_uv_color = DEFAULT_PALETTE_SIZE_6_UV_COLOR_CDF;
        self.palette_size_7_uv_color = DEFAULT_PALETTE_SIZE_7_UV_COLOR_CDF;
        self.palette_size_8_uv_color = DEFAULT_PALETTE_SIZE_8_UV_COLOR_CDF;
        self.palette_y_mode = DEFAULT_PALETTE_Y_MODE_CDF;
        self.palette_uv_mode = DEFAULT_PALETTE_UV_MODE_CDF;
        self.delta_q = DEFAULT_DELTA_Q_CDF;
        self.delta_lf = DEFAULT_DELTA_LF_CDF;
        self.delta_lf_multi = [DEFAULT_DELTA_LF_CDF; 4];
        self.intra_tx_type_set1 = DEFAULT_INTRA_TX_TYPE_SET1_CDF;
        self.intra_tx_type_set2 = DEFAULT_INTRA_TX_TYPE_SET2_CDF;
        self.inter_tx_type_set1 = DEFAULT_INTER_TX_TYPE_SET1_CDF;
        self.inter_tx_type_set2 = DEFAULT_INTER_TX_TYPE_SET2_CDF;
        self.inter_tx_type_set3 = DEFAULT_INTER_TX_TYPE_SET3_CDF;
        self.compound_idx = DEFAULT_COMPOUND_IDX_CDF;
        self.comp_group_idx = DEFAULT_COMP_GROUP_IDX_CDF;
        self.compound_type = DEFAULT_COMPOUND_TYPE_CDF;
        self.inter_intra = DEFAULT_INTER_INTRA_CDF;
        self.inter_intra_mode = DEFAULT_INTER_INTRA_MODE_CDF;
        self.wedge_index = DEFAULT_WEDGE_INDEX_CDF;
        self.wedge_inter_intra = DEFAULT_WEDGE_INTER_INTRA_CDF;
        self.use_obmc = DEFAULT_USE_OBMC_CDF;
        self.comp_ref_type = DEFAULT_COMP_REF_TYPE_CDF;
        self.uni_comp_ref = DEFAULT_UNI_COMP_REF_CDF;
        self.cfl_sign = DEFAULT_CFL_SIGN_CDF;
        self.cfl_alpha = DEFAULT_CFL_ALPHA_CDF;
        self.use_wiener = DEFAULT_USE_WIENER_CDF;
        self.use_sgrproj = DEFAULT_USE_SGRPROJ_CDF;
        self.restoration_type = DEFAULT_RESTORATION_TYPE_CDF;
    }

    /// `init_coeff_cdfs( )`, called from the uncompressed header when
    /// `primary_ref_frame` is `PRIMARY_REF_NONE`: the coefficient CDFs take
    /// the defaults chosen by `base_q_idx`.
    pub fn init_coeff_cdfs(&mut self, base_q_idx: u8) {
        let idx = coeff_cdf_q_ctx(base_q_idx);
        self.txb_skip = DEFAULT_TXB_SKIP_CDF[idx];
        self.eob_pt_16 = DEFAULT_EOB_PT_16_CDF[idx];
        self.eob_pt_32 = DEFAULT_EOB_PT_32_CDF[idx];
        self.eob_pt_64 = DEFAULT_EOB_PT_64_CDF[idx];
        self.eob_pt_128 = DEFAULT_EOB_PT_128_CDF[idx];
        self.eob_pt_256 = DEFAULT_EOB_PT_256_CDF[idx];
        self.eob_pt_512 = DEFAULT_EOB_PT_512_CDF[idx];
        self.eob_pt_1024 = DEFAULT_EOB_PT_1024_CDF[idx];
        self.eob_extra = DEFAULT_EOB_EXTRA_CDF[idx];
        self.dc_sign = DEFAULT_DC_SIGN_CDF[idx];
        self.coeff_base_eob = DEFAULT_COEFF_BASE_EOB_CDF[idx];
        self.coeff_base = DEFAULT_COEFF_BASE_CDF[idx];
        self.coeff_br = DEFAULT_COEFF_BR_CDF[idx];
    }

    /// Same as [`Cdfs::init_coeff_cdfs`].
    pub fn load_coeff(&mut self, base_q_idx: u8) {
        self.init_coeff_cdfs(base_q_idx);
    }

    /// `load_cdfs( ctx )`, called from the uncompressed header (when
    /// `primary_ref_frame` is not `PRIMARY_REF_NONE`) and by the reference
    /// frame loading process: the CDFs become a copy of those saved in frame
    /// context `ctx` (`saved`), with every symbol counter set to 0.
    pub fn load_cdfs(&mut self, saved: &Cdfs) {
        self.clone_from(saved);
        self.clear_counts();
    }

    /// `save_cdfs( ctx )`, called by the reference frame update process for
    /// each slot refreshed: `ctx` (`slot`) becomes a copy of the CDFs.
    pub fn save_cdfs(&self, slot: &mut Cdfs) {
        slot.clone_from(self);
    }

    /// `init_symbol( sz )` at the start of each tile: the tile's CDFs
    /// (`self`, the `Tile*Cdf` arrays) become a copy of the frame's, and
    /// `TileIntraFrameYModeCdf` a copy of its default.
    pub fn init_symbol(&mut self, frame: &Cdfs) {
        self.clone_from(frame);
        self.intra_frame_y_mode = DEFAULT_INTRA_FRAME_Y_MODE_CDF;
    }

    /// `exit_symbol( )` at the end of each tile: when
    /// `disable_frame_end_update_cdf` is 0 and `TileNum` is
    /// `context_update_tile_id` (the caller checks), the `Saved*Cdf`
    /// arrays (`saved`) become a copy of the tile's CDFs (`self`).
    pub fn exit_symbol(&self, saved: &mut Cdfs) {
        saved.clone_from(self);
    }

    /// `frame_end_update_cdf( )` after the last tile of a frame when
    /// `disable_frame_end_update_cdf` is 0: the frame's CDFs become a copy
    /// of the `Saved*Cdf` arrays.
    pub fn frame_end_update_cdf(&mut self, saved: &Cdfs) {
        self.clone_from(saved);
    }

    /// Sets the symbol counter (the last entry) of every CDF to 0, as
    /// `load_cdfs` does.
    pub fn clear_counts(&mut self) {
        self.for_each_cdf(&mut |c| {
            if let Some(last) = c.last_mut() {
                *last = 0;
            }
        });
    }

    /// Calls `f` on every CDF (values then counter).
    pub fn for_each_cdf(&mut self, f: &mut dyn FnMut(&mut [u16])) {
        for c in self.intra_frame_y_mode.as_flattened_mut() {
            f(c);
        }
        for c in &mut self.y_mode {
            f(c);
        }
        for c in &mut self.uv_mode_cfl_not_allowed {
            f(c);
        }
        for c in &mut self.uv_mode_cfl_allowed {
            f(c);
        }
        for c in &mut self.angle_delta {
            f(c);
        }
        f(&mut self.intrabc);
        for c in &mut self.partition_w8 {
            f(c);
        }
        for c in &mut self.partition_w16 {
            f(c);
        }
        for c in &mut self.partition_w32 {
            f(c);
        }
        for c in &mut self.partition_w64 {
            f(c);
        }
        for c in &mut self.partition_w128 {
            f(c);
        }
        for c in &mut self.tx_8x8 {
            f(c);
        }
        for c in &mut self.tx_16x16 {
            f(c);
        }
        for c in &mut self.tx_32x32 {
            f(c);
        }
        for c in &mut self.tx_64x64 {
            f(c);
        }
        for c in &mut self.txfm_split {
            f(c);
        }
        f(&mut self.filter_intra_mode);
        for c in &mut self.filter_intra {
            f(c);
        }
        for c in &mut self.segment_id {
            f(c);
        }
        for c in &mut self.segment_id_predicted {
            f(c);
        }
        for c in self.mv_class0_hp.as_flattened_mut() {
            f(c);
        }
        for c in self.mv_hp.as_flattened_mut() {
            f(c);
        }
        for c in self.mv_sign.as_flattened_mut() {
            f(c);
        }
        for c in self.mv_bit.as_flattened_mut().as_flattened_mut() {
            f(c);
        }
        for c in self.mv_class0_bit.as_flattened_mut() {
            f(c);
        }
        for c in &mut self.new_mv {
            f(c);
        }
        for c in &mut self.zero_mv {
            f(c);
        }
        for c in &mut self.ref_mv {
            f(c);
        }
        for c in &mut self.drl_mode {
            f(c);
        }
        for c in &mut self.is_inter {
            f(c);
        }
        for c in &mut self.comp_mode {
            f(c);
        }
        for c in &mut self.skip_mode {
            f(c);
        }
        for c in &mut self.skip {
            f(c);
        }
        for c in self.comp_ref.as_flattened_mut() {
            f(c);
        }
        for c in self.comp_bwd_ref.as_flattened_mut() {
            f(c);
        }
        for c in self.single_ref.as_flattened_mut() {
            f(c);
        }
        for c in &mut self.compound_mode {
            f(c);
        }
        for c in &mut self.interp_filter {
            f(c);
        }
        for c in &mut self.motion_mode {
            f(c);
        }
        for c in &mut self.mv_joint {
            f(c);
        }
        for c in self.mv_class.as_flattened_mut() {
            f(c);
        }
        for c in self.mv_class0_fr.as_flattened_mut().as_flattened_mut() {
            f(c);
        }
        for c in self.mv_fr.as_flattened_mut() {
            f(c);
        }
        for c in &mut self.palette_y_size {
            f(c);
        }
        for c in &mut self.palette_uv_size {
            f(c);
        }
        for c in &mut self.palette_size_2_y_color {
            f(c);
        }
        for c in &mut self.palette_size_3_y_color {
            f(c);
        }
        for c in &mut self.palette_size_4_y_color {
            f(c);
        }
        for c in &mut self.palette_size_5_y_color {
            f(c);
        }
        for c in &mut self.palette_size_6_y_color {
            f(c);
        }
        for c in &mut self.palette_size_7_y_color {
            f(c);
        }
        for c in &mut self.palette_size_8_y_color {
            f(c);
        }
        for c in &mut self.palette_size_2_uv_color {
            f(c);
        }
        for c in &mut self.palette_size_3_uv_color {
            f(c);
        }
        for c in &mut self.palette_size_4_uv_color {
            f(c);
        }
        for c in &mut self.palette_size_5_uv_color {
            f(c);
        }
        for c in &mut self.palette_size_6_uv_color {
            f(c);
        }
        for c in &mut self.palette_size_7_uv_color {
            f(c);
        }
        for c in &mut self.palette_size_8_uv_color {
            f(c);
        }
        for c in self.palette_y_mode.as_flattened_mut() {
            f(c);
        }
        for c in &mut self.palette_uv_mode {
            f(c);
        }
        f(&mut self.delta_q);
        f(&mut self.delta_lf);
        for c in &mut self.delta_lf_multi {
            f(c);
        }
        for c in self.intra_tx_type_set1.as_flattened_mut() {
            f(c);
        }
        for c in self.intra_tx_type_set2.as_flattened_mut() {
            f(c);
        }
        for c in &mut self.inter_tx_type_set1 {
            f(c);
        }
        f(&mut self.inter_tx_type_set2);
        for c in &mut self.inter_tx_type_set3 {
            f(c);
        }
        for c in &mut self.compound_idx {
            f(c);
        }
        for c in &mut self.comp_group_idx {
            f(c);
        }
        for c in &mut self.compound_type {
            f(c);
        }
        for c in &mut self.inter_intra {
            f(c);
        }
        for c in &mut self.inter_intra_mode {
            f(c);
        }
        for c in &mut self.wedge_index {
            f(c);
        }
        for c in &mut self.wedge_inter_intra {
            f(c);
        }
        for c in &mut self.use_obmc {
            f(c);
        }
        for c in &mut self.comp_ref_type {
            f(c);
        }
        for c in self.uni_comp_ref.as_flattened_mut() {
            f(c);
        }
        f(&mut self.cfl_sign);
        for c in &mut self.cfl_alpha {
            f(c);
        }
        f(&mut self.use_wiener);
        f(&mut self.use_sgrproj);
        f(&mut self.restoration_type);
        for c in self.txb_skip.as_flattened_mut() {
            f(c);
        }
        for c in self.eob_pt_16.as_flattened_mut() {
            f(c);
        }
        for c in self.eob_pt_32.as_flattened_mut() {
            f(c);
        }
        for c in self.eob_pt_64.as_flattened_mut() {
            f(c);
        }
        for c in self.eob_pt_128.as_flattened_mut() {
            f(c);
        }
        for c in self.eob_pt_256.as_flattened_mut() {
            f(c);
        }
        for c in &mut self.eob_pt_512 {
            f(c);
        }
        for c in &mut self.eob_pt_1024 {
            f(c);
        }
        for c in self.eob_extra.as_flattened_mut().as_flattened_mut() {
            f(c);
        }
        for c in self.dc_sign.as_flattened_mut() {
            f(c);
        }
        for c in self.coeff_base_eob.as_flattened_mut().as_flattened_mut() {
            f(c);
        }
        for c in self.coeff_base.as_flattened_mut().as_flattened_mut() {
            f(c);
        }
        for c in self.coeff_br.as_flattened_mut().as_flattened_mut() {
            f(c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_cdfs() {
        for q in [0u8, 20, 21, 60, 61, 120, 121, 255] {
            let mut c = Cdfs::new(q);
            let mut n = 0;
            c.for_each_cdf(&mut |cdf| {
                let len = cdf.len();
                assert!(len >= 3);
                assert_eq!(cdf[len - 1], 0);
                assert_eq!(cdf[len - 2], 32768);
                assert!(cdf[..len - 1].windows(2).all(|w| w[0] <= w[1]));
                n += 1;
            });
            assert!(n > 1000);
        }
    }

    #[test]
    fn init_matches_new() {
        let a = Cdfs::new(100);
        let mut b = Cdfs::new(0);
        b.y_mode[0][0] = 1;
        b.txb_skip[0][0][0] = 1;
        b.init_non_coeff_cdfs();
        b.init_coeff_cdfs(100);
        let mut va = Vec::new();
        let mut vb = Vec::new();
        a.clone().for_each_cdf(&mut |c| va.extend_from_slice(c));
        b.for_each_cdf(&mut |c| vb.extend_from_slice(c));
        assert_eq!(va, vb);
    }

    #[test]
    fn spot_values() {
        let c = Cdfs::new(0);
        assert_eq!(c.intrabc, [30531, 32768, 0]);
        assert_eq!(c.filter_intra_mode, [8949, 12776, 17211, 29558, 32768, 0]);
        assert_eq!(c.mv_joint[1], [4096, 11264, 19328, 32768, 0]);
        assert_eq!(c.mv_class0_hp[1][1], [160 * 128, 32768, 0]);
        assert_eq!(c.mv_bit[0][1][9], [240 * 128, 32768, 0]);
        assert_eq!(c.delta_lf_multi[3], c.delta_lf);
        assert_eq!(coeff_cdf_q_ctx(20), 0);
        assert_eq!(coeff_cdf_q_ctx(21), 1);
        assert_eq!(coeff_cdf_q_ctx(121), 3);
    }

    #[test]
    fn load_clears_counts() {
        let mut a = Cdfs::new(50);
        a.skip[1][2] = 17;
        a.coeff_br[4][1][20][4] = 32;
        let mut b = Cdfs::new(200);
        b.load_cdfs(&a);
        assert_eq!(b.skip[1][2], 0);
        assert_eq!(b.coeff_br[4][1][20][4], 0);
        assert_eq!(b.coeff_br[4][1][20][..4], a.coeff_br[4][1][20][..4]);
        let mut t = Cdfs::new(0);
        a.intra_frame_y_mode[0][0][0] = 5;
        t.init_symbol(&a);
        assert_eq!(t.intra_frame_y_mode, DEFAULT_INTRA_FRAME_Y_MODE_CDF);
        assert_eq!(t.skip[1][2], 17);
    }
}
