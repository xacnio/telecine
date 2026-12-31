//! VP9 on D3D11: the DXVA picture parameters. The GPU reads the
//! compressed header and keeps the probability contexts.

use super::{as_bytes, Engine, SliceShort};
use crate::error::Result;
use crate::hwdec::vp9::Picture;
use crate::vp9::Header;

/// `DXVA_segmentation_VP9`.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Segments {
    flags: u8,
    tree_probs: [u8; 7],
    pred_probs: [u8; 3],
    feature_data: [[i16; 4]; 8],
    feature_mask: [u8; 8],
}

/// `DXVA_PicParams_VP9`.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct PicParams {
    current: u8,
    profile: u8,
    flags: u16,
    width: u32,
    height: u32,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    interp_filter: u8,
    reserved8: u8,
    ref_frame_map: [u8; 8],
    ref_frame_width: [u32; 8],
    ref_frame_height: [u32; 8],
    frame_refs: [u8; 3],
    sign_bias: [i8; 4],
    filter_level: i8,
    sharpness: i8,
    control_flags: u8,
    ref_deltas: [i8; 4],
    mode_deltas: [i8; 2],
    base_qindex: i16,
    y_dc_delta_q: i8,
    uv_dc_delta_q: i8,
    uv_ac_delta_q: i8,
    segments: Segments,
    log2_tile_cols: u8,
    log2_tile_rows: u8,
    uncompressed_header_size: u16,
    first_partition_size: u16,
    reserved16: u16,
    reserved32: u32,
    feedback: u32,
}

const _: () = assert!(size_of::<Segments>() == 83);
const _: () = assert!(size_of::<PicParams>() == 208);

/// Decodes a frame with its DXVA parameters.
pub(super) fn submit(engine: &mut Engine, picture: &Picture) -> Result<()> {
    let h = &picture.header;
    let mut params = picture_params(h);
    params.current = picture.slot as u8;
    params.feedback = engine.next_feedback();
    let (mut map, mut widths, mut heights) = ([0xffu8; 8], [0u32; 8], [0u32; 8]);
    for (i, r) in picture.refs.iter().enumerate() {
        if let Some(r) = r {
            (map[i], widths[i], heights[i]) = (r.slot as u8, r.width, r.height);
        }
    }
    params.ref_frame_map = map;
    params.ref_frame_width = widths;
    params.ref_frame_height = heights;
    if !h.key {
        params.frame_refs = h.refs.map(|i| map[i as usize]);
    }
    params.control_flags |= (picture.prev_mvs as u8) << 2;
    let mut slices = [SliceShort { location: 0, bytes: picture.data.len() as u32, bad_slice_chopping: 0 }];
    engine.submit(picture.slot, as_bytes(&params), None, &picture.data, &mut slices)
}

fn picture_params(h: &Header) -> PicParams {
    let flags = !h.key as u16
        | (h.show as u16) << 1
        | (h.error_resilient as u16) << 2
        | (h.subsampling.0 as u16) << 3
        | (h.subsampling.1 as u16) << 4
        | (h.refresh_context as u16) << 6
        | (h.parallel as u16) << 7
        | (h.intra_only as u16) << 8
        | (h.context as u16 & 3) << 9
        | (h.reset_context as u16 & 3) << 11
        | ((!h.key && h.high_precision_mv) as u16) << 13;
    let seg = &h.segmentation;
    let feature_mask = seg.features.map(|on| on.iter().rev().fold(0u8, |mask, &f| mask << 1 | f as u8));
    // Skip has no value.
    let feature_data = seg.data.map(|d| [d[0], d[1], d[2], 0]);
    PicParams {
        current: 0,
        profile: h.profile,
        flags,
        width: h.width,
        height: h.height,
        bit_depth_luma_minus8: h.bit_depth - 8,
        bit_depth_chroma_minus8: h.bit_depth - 8,
        interp_filter: h.interp_filter,
        reserved8: 0,
        ref_frame_map: [0xff; 8],
        ref_frame_width: [0; 8],
        ref_frame_height: [0; 8],
        frame_refs: [0xff; 3],
        sign_bias: [0, h.sign_bias[0] as i8, h.sign_bias[1] as i8, h.sign_bias[2] as i8],
        filter_level: h.filter_level as i8,
        sharpness: h.sharpness as i8,
        control_flags: h.delta_enabled as u8 | (h.delta_update as u8) << 1,
        ref_deltas: h.ref_deltas,
        mode_deltas: h.mode_deltas,
        base_qindex: h.base_q as i16,
        y_dc_delta_q: h.y_dc,
        uv_dc_delta_q: h.uv_dc,
        uv_ac_delta_q: h.uv_ac,
        segments: Segments {
            flags: seg.enabled as u8 | (seg.update_map as u8) << 1 | (seg.temporal_update as u8) << 2 | (seg.abs_delta as u8) << 3,
            tree_probs: seg.tree_probs,
            pred_probs: if seg.temporal_update { seg.pred_probs } else { [255; 3] },
            feature_data,
            feature_mask,
        },
        log2_tile_cols: h.tile_cols_log2,
        log2_tile_rows: h.tile_rows_log2,
        uncompressed_header_size: h.header_bytes,
        first_partition_size: h.compressed_bytes,
        reserved16: 0,
        reserved32: 0,
        feedback: 0,
    }
}
