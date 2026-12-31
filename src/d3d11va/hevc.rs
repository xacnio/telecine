//! HEVC on D3D11: the DXVA picture parameters and scaling lists.

use super::{as_bytes, Engine, SliceShort};
use crate::error::Result;
use crate::hevc::{self, Pps, Slice, Sps};
use crate::hwdec::hevc::Picture;

/// `DXVA_PicParams_HEVC`.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct PicParams {
    width_in_min_cbs: u16,
    height_in_min_cbs: u16,
    format_flags: u16,
    current: u8,
    max_dec_pic_buffering_minus1: u8,
    log2_min_cb_minus3: u8,
    log2_diff_max_min_cb: u8,
    log2_min_tb_minus2: u8,
    log2_diff_max_min_tb: u8,
    max_transform_depth_inter: u8,
    max_transform_depth_intra: u8,
    num_short_term_sets: u8,
    num_long_term_sps: u8,
    num_ref_idx_l0_minus1: u8,
    num_ref_idx_l1_minus1: u8,
    init_qp_minus26: i8,
    ref_rps_deltas: u8,
    short_term_bits: u16,
    reserved2: u16,
    tool_flags: u32,
    picture_flags: u32,
    cb_qp_offset: i8,
    cr_qp_offset: i8,
    tile_columns_minus1: u8,
    tile_rows_minus1: u8,
    column_width_minus1: [u16; 19],
    row_height_minus1: [u16; 21],
    diff_cu_qp_delta_depth: u8,
    beta_offset_div2: i8,
    tc_offset_div2: i8,
    log2_parallel_merge_level_minus2: u8,
    poc: i32,
    ref_pics: [u8; 15],
    reserved5: u8,
    ref_pocs: [i32; 15],
    st_curr_before: [u8; 8],
    st_curr_after: [u8; 8],
    lt_curr: [u8; 8],
    reserved6: u16,
    reserved7: u16,
    feedback: u32,
}

/// `DXVA_Qmatrix_HEVC`.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Qmatrix {
    size0: [[u8; 16]; 6],
    size1: [[u8; 64]; 6],
    size2: [[u8; 64]; 6],
    size3: [[u8; 64]; 2],
    dc2: [u8; 6],
    dc3: [u8; 2],
}

const _: () = assert!(size_of::<PicParams>() == 232);
const _: () = assert!(size_of::<Qmatrix>() == 1000);

/// Decodes a picture with its DXVA parameters.
pub(super) fn submit(engine: &mut Engine, picture: &Picture) -> Result<()> {
    let (sps, pps) = (&picture.sps, &picture.pps);
    let mut params = picture_params(sps, pps, &picture.header, picture.nal_type);
    params.current = picture.slot as u8;
    params.poc = picture.poc;
    params.feedback = engine.next_feedback();
    let mut ref_pics = [0xffu8; 15];
    let mut ref_pocs = [0i32; 15];
    for (i, r) in picture.refs.iter().enumerate() {
        ref_pics[i] = r.slot as u8 | ((r.long_term as u8) << 7);
        ref_pocs[i] = r.poc;
    }
    params.ref_pics = ref_pics;
    params.ref_pocs = ref_pocs;
    let fill = |set: &[Option<usize>]| {
        let mut out = [0xffu8; 8];
        for (o, i) in out.iter_mut().zip(set) {
            *o = i.map_or(0xff, |i| i as u8);
        }
        out
    };
    params.st_curr_before = fill(&picture.before);
    params.st_curr_after = fill(&picture.after);
    params.lt_curr = fill(&picture.long);
    let qmatrix = sps.scaling.as_ref().map(|sps_lists| qmatrix(pps.scaling.as_ref().unwrap_or(sps_lists)));
    let mut slices: Vec<SliceShort> = picture
        .slices
        .iter()
        .map(|s| SliceShort { location: s.at as u32 - 3, bytes: s.len as u32 + 3, bad_slice_chopping: 0 })
        .collect();
    engine.submit(picture.slot, as_bytes(&params), qmatrix.as_ref().map(as_bytes), &picture.data, &mut slices)
}

fn picture_params(sps: &Sps, pps: &Pps, header: &Slice, kind: u8) -> PicParams {
    let pcm = sps.pcm.unwrap_or_default();
    let has_pcm = sps.pcm.is_some();
    let flag = |b: bool, shift: u32| (b as u32) << shift;
    let tool_flags = flag(sps.scaling.is_some(), 0)
        | flag(sps.amp, 1)
        | flag(sps.sao, 2)
        | flag(has_pcm, 3)
        | if has_pcm {
            ((pcm.bit_depth_luma as u32 - 1) << 4)
                | ((pcm.bit_depth_chroma as u32 - 1) << 8)
                | ((pcm.log2_min_size as u32 - 3) << 12)
                | ((pcm.log2_diff_size as u32) << 14)
        } else {
            0
        }
        | flag(pcm.loop_filter_disabled, 16)
        | flag(sps.long_term_present, 17)
        | flag(sps.temporal_mvp, 18)
        | flag(sps.strong_intra_smoothing, 19)
        | flag(pps.dependent_slices, 20)
        | flag(pps.output_flag_present, 21)
        | (pps.extra_slice_header_bits << 22)
        | flag(pps.sign_data_hiding, 25)
        | flag(pps.cabac_init_present, 26);
    let irap = hevc::is_irap(kind);
    let picture_flags = flag(pps.constrained_intra_pred, 0)
        | flag(pps.transform_skip, 1)
        | flag(pps.cu_qp_delta, 2)
        | flag(pps.slice_chroma_qp_offsets, 3)
        | flag(pps.weighted_pred, 4)
        | flag(pps.weighted_bipred, 5)
        | flag(pps.transquant_bypass, 6)
        | flag(pps.tiles, 7)
        | flag(pps.entropy_sync, 8)
        | flag(pps.uniform_spacing, 9)
        | flag(pps.tiles && pps.loop_filter_across_tiles, 10)
        | flag(pps.loop_filter_across_slices, 11)
        | flag(pps.deblocking_override, 12)
        | flag(pps.deblocking_disabled, 13)
        | flag(pps.lists_modification, 14)
        | flag(pps.slice_header_extension, 15)
        | flag(irap, 16)
        | flag(hevc::is_idr(kind), 17)
        | flag(irap, 18);
    let mut column_width_minus1 = [0u16; 19];
    let mut row_height_minus1 = [0u16; 21];
    if pps.tiles && !pps.uniform_spacing {
        let fill = |out: &mut [u16], sizes: &[u32], total: u32| {
            let last = total.saturating_sub(sizes.iter().sum::<u32>()).max(1);
            for (o, size) in out.iter_mut().zip(sizes.iter().copied().chain([last])) {
                *o = (size - 1) as u16;
            }
        };
        fill(&mut column_width_minus1, &pps.column_widths, sps.width_in_ctbs());
        fill(&mut row_height_minus1, &pps.row_heights, sps.height_in_ctbs());
    }
    PicParams {
        width_in_min_cbs: (sps.width >> sps.log2_min_cb) as u16,
        height_in_min_cbs: (sps.height >> sps.log2_min_cb) as u16,
        format_flags: (sps.chroma_format
            | (sps.separate_planes as u32) << 2
            | (sps.bit_depth_luma - 8) << 3
            | (sps.bit_depth_chroma - 8) << 6
            | (sps.log2_max_poc_lsb - 4) << 9) as u16,
        current: 0,
        max_dec_pic_buffering_minus1: (sps.max_dec_pic_buffering - 1) as u8,
        log2_min_cb_minus3: (sps.log2_min_cb - 3) as u8,
        log2_diff_max_min_cb: sps.log2_diff_max_min_cb as u8,
        log2_min_tb_minus2: (sps.log2_min_tb - 2) as u8,
        log2_diff_max_min_tb: sps.log2_diff_max_min_tb as u8,
        max_transform_depth_inter: sps.max_transform_depth_inter as u8,
        max_transform_depth_intra: sps.max_transform_depth_intra as u8,
        num_short_term_sets: sps.short_term.len() as u8,
        num_long_term_sps: sps.long_term.len() as u8,
        num_ref_idx_l0_minus1: pps.num_ref_idx_l0_minus1 as u8,
        num_ref_idx_l1_minus1: pps.num_ref_idx_l1_minus1 as u8,
        init_qp_minus26: pps.init_qp_minus26 as i8,
        ref_rps_deltas: header.short_term_ref_deltas as u8,
        short_term_bits: header.short_term_bits as u16,
        reserved2: 0,
        tool_flags,
        picture_flags,
        cb_qp_offset: pps.cb_qp_offset as i8,
        cr_qp_offset: pps.cr_qp_offset as i8,
        tile_columns_minus1: pps.tile_columns_minus1 as u8,
        tile_rows_minus1: pps.tile_rows_minus1 as u8,
        column_width_minus1,
        row_height_minus1,
        diff_cu_qp_delta_depth: pps.diff_cu_qp_delta_depth as u8,
        beta_offset_div2: pps.beta_offset_div2 as i8,
        tc_offset_div2: pps.tc_offset_div2 as i8,
        log2_parallel_merge_level_minus2: (pps.log2_parallel_merge_level - 2) as u8,
        poc: 0,
        ref_pics: [0xff; 15],
        reserved5: 0,
        ref_pocs: [0; 15],
        st_curr_before: [0xff; 8],
        st_curr_after: [0xff; 8],
        lt_curr: [0xff; 8],
        reserved6: 0,
        reserved7: 0,
        feedback: 0,
    }
}

fn qmatrix(lists: &hevc::ScalingLists) -> Qmatrix {
    let mut q = Qmatrix { size0: [[0; 16]; 6], size1: [[0; 64]; 6], size2: [[0; 64]; 6], size3: [[0; 64]; 2], dc2: [0; 6], dc3: [0; 2] };
    for i in 0..6 {
        q.size0[i].copy_from_slice(&lists.lists[0][i][..16]);
        q.size1[i] = lists.lists[1][i];
        q.size2[i] = lists.lists[2][i];
        q.dc2[i] = lists.dc[0][i];
    }
    for i in 0..2 {
        q.size3[i] = lists.lists[3][i * 3];
        q.dc3[i] = lists.dc[1][i * 3];
    }
    q
}
