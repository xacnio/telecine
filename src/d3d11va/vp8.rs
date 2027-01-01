//! VP8 on D3D11: the DXVA picture parameters. The GPU reads the
//! macroblocks from the whole frame; the probabilities in use come from
//! here.

use super::{as_bytes, Engine, SliceShort};
use crate::error::Result;
use crate::hwdec::vp8::Picture;

/// `DXVA_segmentation_VP8`.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Segments {
    flags: u8,
    /// Quantizer, then loop filter level, by segment.
    feature_data: [[i8; 4]; 2],
    tree_probs: [u8; 3],
}

/// `DXVA_PicParams_VP8`.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct PicParams {
    first_part_size: u32,
    width: u32,
    height: u32,
    current: u8,
    frame_tag_flags: u8,
    segments: Segments,
    filter_type: u8,
    filter_level: u8,
    sharpness_level: u8,
    mode_ref_lf_delta_enabled: u8,
    mode_ref_lf_delta_update: u8,
    ref_lf_deltas: [i8; 4],
    mode_lf_deltas: [i8; 4],
    log2_partitions: u8,
    base_qindex: u8,
    y1dc_delta_q: i8,
    y2dc_delta_q: i8,
    y2ac_delta_q: i8,
    uvdc_delta_q: i8,
    uvac_delta_q: i8,
    alt_fb_idx: u8,
    gld_fb_idx: u8,
    lst_fb_idx: u8,
    sign_bias_golden: u8,
    sign_bias_altref: u8,
    refresh_entropy_probs: u8,
    coef_probs: [[[[u8; 11]; 3]; 8]; 4],
    mb_no_coeff_skip: u8,
    prob_skip_false: u8,
    prob_intra: u8,
    prob_last: u8,
    prob_golden: u8,
    intra_16x16_prob: [u8; 4],
    intra_chroma_prob: [u8; 3],
    mv_probs: [[u8; 19]; 2],
    reserved: [u16; 3],
    feedback: u32,
}

const _: () = assert!(size_of::<Segments>() == 12);
const _: () = assert!(size_of::<PicParams>() == 1168);

/// Decodes a frame with its DXVA parameters.
pub(super) fn submit(engine: &mut Engine, picture: &Picture) -> Result<()> {
    let h = &picture.header;
    let seg = &h.segmentation;
    // The slot of a reference, 0x7f (none) where there is none yet.
    let slot = |r: Option<usize>| r.map_or(0x7f, |s| s as u8);
    let [last, golden, altref] = picture.refs;
    let params = PicParams {
        first_part_size: h.first_size as u32,
        width: picture.width,
        height: picture.height,
        current: picture.slot as u8,
        frame_tag_flags: !h.key as u8 | (h.version & 7) << 1 | (h.show as u8) << 4 | (h.no_clamping as u8) << 5,
        segments: Segments {
            flags: seg.enabled as u8
                | (seg.update_map as u8) << 1
                | (seg.update_data as u8) << 2
                | (seg.absolute as u8) << 3,
            feature_data: [seg.quant.map(|q| q as i8), seg.filter.map(|f| f as i8)],
            tree_probs: seg.probs,
        },
        filter_type: h.simple_filter as u8,
        filter_level: h.level,
        sharpness_level: h.sharpness,
        mode_ref_lf_delta_enabled: h.deltas as u8,
        mode_ref_lf_delta_update: h.deltas_update as u8,
        ref_lf_deltas: h.ref_delta.map(|d| d as i8),
        mode_lf_deltas: h.mode_delta.map(|d| d as i8),
        log2_partitions: h.log2_parts,
        base_qindex: h.qi as u8,
        y1dc_delta_q: h.qd[0] as i8,
        y2dc_delta_q: h.qd[1] as i8,
        y2ac_delta_q: h.qd[2] as i8,
        uvdc_delta_q: h.qd[3] as i8,
        uvac_delta_q: h.qd[4] as i8,
        alt_fb_idx: slot(altref),
        gld_fb_idx: slot(golden),
        lst_fb_idx: slot(last),
        sign_bias_golden: h.sign_bias[2] as u8,
        sign_bias_altref: h.sign_bias[3] as u8,
        refresh_entropy_probs: h.refresh_entropy as u8,
        coef_probs: h.probs.coeff,
        mb_no_coeff_skip: h.skip_prob.is_some() as u8,
        prob_skip_false: h.skip_prob.unwrap_or(0),
        prob_intra: h.prob_intra,
        prob_last: h.prob_last,
        prob_golden: h.prob_golden,
        intra_16x16_prob: h.probs.ymode,
        intra_chroma_prob: h.probs.uvmode,
        mv_probs: h.probs.mv,
        reserved: [0; 3],
        feedback: engine.next_feedback(),
    };
    let mut slices = [SliceShort { location: 0, bytes: picture.data.len() as u32, bad_slice_chopping: 0 }];
    engine.submit(picture.slot, as_bytes(&params), None, &picture.data, &mut slices)
}
