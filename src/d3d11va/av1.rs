//! AV1 on D3D11: the DXVA picture parameters and tile list. The GPU keeps
//! the probability contexts, segment maps and motion fields of its
//! references.

use super::{as_bytes, Engine};
use crate::av1::{FrameHeader, Sequence};
use crate::error::Result;
use crate::hwdec::av1::Picture;

/// `DXVA_PicEntry_AV1`.
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
struct PicEntry {
    width: u32,
    height: u32,
    wmmat: [i32; 6],
    /// `wminvalid` in bit 0, `wmtype` in bits 1-2.
    flags: u8,
    index: u8,
    reserved: u16,
}

/// `DXVA_PicParams_AV1`.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct PicParams {
    width: u32,
    height: u32,
    max_width: u32,
    max_height: u32,
    current: u8,
    superres_denom: u8,
    bit_depth: u8,
    profile: u8,
    tile_cols: u8,
    tile_rows: u8,
    context_update_id: u16,
    tile_widths: [u16; 64],
    tile_heights: [u16; 64],
    coding: u32,
    format: u8,
    primary_ref_frame: u8,
    order_hint: u8,
    order_hint_bits: u8,
    frame_refs: [PicEntry; 7],
    ref_frame_map: [u8; 8],
    filter_level: [u8; 2],
    filter_level_u: u8,
    filter_level_v: u8,
    sharpness: u8,
    filter_flags: u8,
    ref_deltas: [i8; 8],
    mode_deltas: [i8; 2],
    delta_lf_res: u8,
    restoration_type: [u8; 3],
    restoration_log2_size: [u16; 3],
    reserved_lf: u16,
    quant_flags: u8,
    base_qindex: u8,
    y_dc_delta_q: i8,
    u_dc_delta_q: i8,
    v_dc_delta_q: i8,
    u_ac_delta_q: i8,
    v_ac_delta_q: i8,
    qm_y: u8,
    qm_u: u8,
    qm_v: u8,
    reserved_q: u16,
    cdef_flags: u8,
    cdef_y: [u8; 8],
    cdef_uv: [u8; 8],
    interp_filter: u8,
    seg_flags: u8,
    reserved_seg: [u8; 3],
    feature_mask: [u8; 8],
    feature_data: [[i16; 8]; 8],
    grain_flags: u16,
    grain_seed: u16,
    scaling_points_y: [[u8; 2]; 14],
    num_y_points: u8,
    scaling_points_cb: [[u8; 2]; 10],
    num_cb_points: u8,
    scaling_points_cr: [[u8; 2]; 10],
    num_cr_points: u8,
    ar_coeffs_y: [u8; 24],
    ar_coeffs_cb: [u8; 25],
    ar_coeffs_cr: [u8; 25],
    cb_mult: u8,
    cb_luma_mult: u8,
    cr_mult: u8,
    cr_luma_mult: u8,
    reserved_grain: u8,
    cb_offset: i16,
    cr_offset: i16,
    reserved32: u32,
    feedback: u32,
}

/// `DXVA_Tile_AV1`.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Tile {
    offset: u32,
    size: u32,
    row: u16,
    column: u16,
    reserved16: u16,
    anchor_frame: u8,
    reserved8: u8,
}

const _: () = assert!(size_of::<PicEntry>() == 36);
const _: () = assert!(size_of::<PicParams>() == 912);
const _: () = assert!(size_of::<Tile>() == 16);

/// Decodes a frame with its DXVA parameters.
pub(super) fn submit(engine: &mut Engine, picture: &Picture) -> Result<()> {
    let mut params = picture_params(&picture.sequence, &picture.header);
    params.current = picture.slot as u8;
    // Left 0: a status report number makes some NVIDIA drivers fail
    // after a few dozen frames.
    params.ref_frame_map = picture.refs.map(|r| r.map_or(0xff, |r| r.slot as u8));
    let h = &picture.header;
    for (i, entry) in params.frame_refs.iter_mut().enumerate() {
        let r = h.ref_idx[i] as usize;
        let at = i + 1;
        *entry = PicEntry {
            wmmat: h.gm[at],
            flags: h.gm_invalid[at] as u8 | (h.gm_type[at] & 3) << 1,
            index: 0xff,
            ..Default::default()
        };
        if let (false, Some(saved)) = (h.intra(), picture.refs[r]) {
            entry.width = saved.upscaled_width;
            entry.height = saved.height;
            entry.index = r as u8;
        }
    }
    let tiles: Vec<u8> = picture
        .tiles
        .iter()
        .flat_map(|t| {
            let tile = Tile {
                offset: t.offset as u32,
                size: t.size as u32,
                row: t.row,
                column: t.col,
                reserved16: 0,
                anchor_frame: 0xff,
                reserved8: 0,
            };
            as_bytes(&tile).to_vec()
        })
        .collect();
    engine.submit_buffers(picture.slot, as_bytes(&params), None, &tiles, &picture.data)
}

fn picture_params(s: &Sequence, h: &FrameHeader) -> PicParams {
    let flag = |on: bool, bit: u32| (on as u32) << bit;
    let coding = flag(s.sb128, 0)
        | flag(s.intra_edge_filter, 1)
        | flag(s.interintra, 2)
        | flag(s.masked_compound, 3)
        | flag(h.warped_motion, 4)
        | flag(s.dual_filter, 5)
        | flag(s.jnt_comp, 6)
        | flag(h.screen_content, 7)
        | flag(h.integer_mv, 8)
        | flag(s.cdef, 9)
        | flag(s.restoration, 10)
        | flag(s.film_grain, 11)
        | flag(h.intrabc, 12)
        | flag(h.high_precision_mv, 13)
        | flag(h.motion_switchable, 14)
        | flag(s.filter_intra, 15)
        | flag(h.disable_frame_end_update_cdf, 16)
        | flag(h.disable_cdf_update, 17)
        | flag(h.reference_select, 18)
        | flag(h.skip_mode, 19)
        | flag(h.reduced_tx_set, 20)
        | flag(h.superres_denom != 8, 21)
        | (h.tx_mode as u32 & 3) << 22
        | flag(h.use_ref_frame_mvs, 24)
        | flag(s.ref_frame_mvs, 25)
        | flag(true, 26);
    let format = (h.frame_type & 3)
        | (h.show as u8) << 2
        | (h.showable as u8) << 3
        | (s.subsampling.0 as u8) << 4
        | (s.subsampling.1 as u8) << 5
        | (s.mono as u8) << 6;
    let g = &h.grain;
    let grain_flags = g.apply as u16
        | (g.scaling_shift_minus8 as u16 & 3) << 1
        | (g.chroma_from_luma as u16) << 3
        | (g.ar_lag as u16 & 3) << 4
        | (g.ar_shift_minus6 as u16 & 3) << 6
        | (g.scale_shift as u16 & 3) << 8
        | (g.overlap as u16) << 10
        | (g.clip_to_restricted as u16) << 11
        | ((s.signal.matrix == 0) as u16) << 12;
    let seg = &h.segmentation;
    let qm = h.qm.unwrap_or([0xff; 3]);
    PicParams {
        width: h.upscaled_width,
        height: h.height,
        max_width: s.max_width,
        max_height: s.max_height,
        current: 0,
        superres_denom: h.superres_denom as u8,
        bit_depth: s.bit_depth,
        profile: s.profile,
        tile_cols: h.tiles.cols as u8,
        tile_rows: h.tiles.rows as u8,
        context_update_id: h.tiles.context_id,
        tile_widths: h.tiles.widths,
        tile_heights: h.tiles.heights,
        coding,
        format,
        primary_ref_frame: h.primary_ref,
        order_hint: h.order_hint as u8,
        order_hint_bits: s.order_hint_bits as u8,
        frame_refs: [PicEntry::default(); 7],
        ref_frame_map: [0xff; 8],
        filter_level: [h.filter_level[0], h.filter_level[1]],
        filter_level_u: h.filter_level[2],
        filter_level_v: h.filter_level[3],
        sharpness: h.sharpness,
        filter_flags: h.delta_enabled as u8
            | (h.delta_update as u8) << 1
            | (h.delta_lf_multi as u8) << 2
            | (h.delta_lf_present as u8) << 3,
        ref_deltas: h.ref_deltas,
        mode_deltas: h.mode_deltas,
        delta_lf_res: h.delta_lf_res,
        restoration_type: h.lr_type,
        restoration_log2_size: h.lr_log2_size.map(u16::from),
        reserved_lf: 0,
        quant_flags: h.delta_q_present as u8 | (h.delta_q_res & 3) << 1,
        base_qindex: h.base_q,
        y_dc_delta_q: h.delta_q[0],
        u_dc_delta_q: h.delta_q[1],
        v_dc_delta_q: h.delta_q[3],
        u_ac_delta_q: h.delta_q[2],
        v_ac_delta_q: h.delta_q[4],
        qm_y: qm[0],
        qm_u: qm[1],
        qm_v: qm[2],
        reserved_q: 0,
        cdef_flags: (h.cdef_damping_minus3 & 3) | (h.cdef_bits & 3) << 2,
        cdef_y: h.cdef_y,
        cdef_uv: h.cdef_uv,
        interp_filter: h.interp_filter,
        seg_flags: seg.enabled as u8 | (seg.update_map as u8) << 1 | (seg.update_data as u8) << 2 | (seg.temporal_update as u8) << 3,
        reserved_seg: [0; 3],
        feature_mask: if seg.enabled { seg.features } else { [0; 8] },
        feature_data: seg.data,
        grain_flags,
        grain_seed: g.seed,
        scaling_points_y: g.y_points,
        num_y_points: g.y_count,
        scaling_points_cb: g.cb_points,
        num_cb_points: g.cb_count,
        scaling_points_cr: g.cr_points,
        num_cr_points: g.cr_count,
        ar_coeffs_y: g.ar_y,
        ar_coeffs_cb: g.ar_cb,
        ar_coeffs_cr: g.ar_cr,
        cb_mult: g.cb_mult,
        cb_luma_mult: g.cb_luma_mult,
        cr_mult: g.cr_mult,
        cr_luma_mult: g.cr_luma_mult,
        reserved_grain: 0,
        cb_offset: g.cb_offset as i16,
        cr_offset: g.cr_offset as i16,
        reserved32: 0,
        feedback: 0,
    }
}
