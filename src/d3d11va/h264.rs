//! H.264 on D3D11: the DXVA picture parameters and scaling lists.

use super::{as_bytes, Engine, SliceShort};
use crate::error::Result;
use crate::hwdec::h264::Picture;

/// `DXVA_PicParams_H264`.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct PicParams {
    width_in_mbs_minus1: u16,
    height_in_mbs_minus1: u16,
    current: u8,
    num_ref_frames: u8,
    bit_fields: u16,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    reserved16: u16,
    feedback: u32,
    ref_frames: [u8; 16],
    current_poc: [i32; 2],
    ref_pocs: [[i32; 2]; 16],
    init_qs_minus26: i8,
    chroma_qp_index_offset: i8,
    second_chroma_qp_index_offset: i8,
    continuation: u8,
    init_qp_minus26: i8,
    num_ref_idx_l0_minus1: u8,
    num_ref_idx_l1_minus1: u8,
    reserved8a: u8,
    frame_nums: [u16; 16],
    used_for_reference: u32,
    non_existing: u16,
    frame_num: u16,
    log2_max_frame_num_minus4: u8,
    poc_type: u8,
    log2_max_poc_lsb_minus4: u8,
    delta_pic_order_always_zero: u8,
    direct_8x8_inference: u8,
    cabac: u8,
    pic_order_present: u8,
    num_slice_groups_minus1: u8,
    slice_group_map_type: u8,
    deblocking_filter_control_present: u8,
    redundant_pic_cnt_present: u8,
    reserved8b: u8,
    slice_group_change_rate_minus1: u16,
    slice_group_map: [u8; 810],
}

/// `DXVA_Qmatrix_H264`: the six 4x4 lists and the two 8x8 luma lists.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Qmatrix {
    l4: [[u8; 16]; 6],
    l8: [[u8; 64]; 2],
}

const _: () = assert!(size_of::<PicParams>() == 1040);
const _: () = assert!(size_of::<Qmatrix>() == 224);

/// `IntraPicFlag` in `wBitFields`.
const INTRA: u16 = 1 << 15;

/// Decodes a picture with its DXVA parameters.
pub(super) fn submit(engine: &mut Engine, picture: &Picture) -> Result<()> {
    let mut params = picture_params(picture);
    params.feedback = engine.next_feedback();
    let m = picture.pps.matrices(&picture.sps);
    let qmatrix = Qmatrix { l4: m.l4, l8: [m.l8[0], m.l8[1]] };
    let mut slices: Vec<SliceShort> = picture
        .slices
        .iter()
        .map(|s| SliceShort { location: s.at as u32 - 3, bytes: s.len as u32 + 3, bad_slice_chopping: 0 })
        .collect();
    engine.submit(picture.slot, as_bytes(&*params), Some(as_bytes(&qmatrix)), &picture.data, &mut slices)
}

fn picture_params(picture: &Picture) -> Box<PicParams> {
    let (sps, pps, header) = (&picture.sps, &picture.pps, &picture.header);
    // SAFETY: The struct is plain integers; all zero is valid.
    let mut p: Box<PicParams> = Box::new(unsafe { std::mem::zeroed() });
    let flag = |b: bool, shift: u32| (b as u16) << shift;
    p.width_in_mbs_minus1 = (sps.width_in_mbs - 1) as u16;
    p.height_in_mbs_minus1 = (sps.height_in_mbs - 1) as u16;
    p.current = picture.slot as u8;
    p.num_ref_frames = sps.max_num_ref_frames as u8;
    p.bit_fields = flag(sps.mbaff && !header.field, 1)
        | (sps.chroma_format as u16) << 4
        | flag(picture.reference, 6)
        | flag(pps.constrained_intra_pred, 7)
        | flag(pps.weighted_pred, 8)
        | (pps.weighted_bipred_idc as u16) << 9
        | flag(true, 11)
        | flag(sps.frame_mbs_only, 12)
        | flag(pps.transform_8x8, 13)
        | flag(sps.level >= 31, 14)
        | if picture.intra { INTRA } else { 0 };
    p.bit_depth_luma_minus8 = (sps.bit_depth_luma - 8) as u8;
    p.bit_depth_chroma_minus8 = (sps.bit_depth_chroma - 8) as u8;
    p.reserved16 = 3;
    p.current_poc = [picture.top, picture.bottom];
    p.init_qs_minus26 = pps.init_qs_minus26 as i8;
    p.chroma_qp_index_offset = pps.chroma_qp_index_offset as i8;
    p.second_chroma_qp_index_offset = pps.second_chroma_qp_index_offset as i8;
    p.continuation = 1;
    p.init_qp_minus26 = pps.init_qp_minus26 as i8;
    p.num_ref_idx_l0_minus1 = pps.num_ref_idx_l0_minus1 as u8;
    p.num_ref_idx_l1_minus1 = pps.num_ref_idx_l1_minus1 as u8;
    p.frame_num = header.frame_num as u16;
    p.log2_max_frame_num_minus4 = (sps.log2_max_frame_num - 4) as u8;
    p.poc_type = sps.poc_type as u8;
    p.log2_max_poc_lsb_minus4 = (sps.log2_max_poc_lsb - 4) as u8;
    p.delta_pic_order_always_zero = sps.delta_pic_order_always_zero as u8;
    p.direct_8x8_inference = sps.direct_8x8_inference as u8;
    p.cabac = pps.cabac as u8;
    p.pic_order_present = pps.bottom_field_pic_order_in_frame_present as u8;
    p.deblocking_filter_control_present = pps.deblocking_filter_control_present as u8;
    p.redundant_pic_cnt_present = pps.redundant_pic_cnt_present as u8;

    let mut ref_frames = [0xffu8; 16];
    let mut ref_pocs = [[0i32; 2]; 16];
    let mut frame_nums = [0u16; 16];
    let mut used = 0u32;
    for (i, r) in picture.refs.iter().enumerate() {
        ref_frames[i] = r.slot as u8 | ((r.long_term as u8) << 7);
        ref_pocs[i] = [r.top, r.bottom];
        frame_nums[i] = r.frame_num as u16;
        used |= 3 << (2 * i);
    }
    p.ref_frames = ref_frames;
    p.ref_pocs = ref_pocs;
    p.frame_nums = frame_nums;
    p.used_for_reference = used;
    p
}
