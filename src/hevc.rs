//! HEVC parameter sets and slice headers, as far as a hardware decoder needs
//! them: picture sizes, coding tools, scaling lists and reference picture sets.

use crate::bitstream::{rbsp, Bits, Signal};

pub(crate) const IDR_W_RADL: u8 = 19;
pub(crate) const IDR_N_LP: u8 = 20;
pub(crate) const CRA: u8 = 21;
const VPS: u8 = 32;
pub(crate) const SPS: u8 = 33;
pub(crate) const PPS: u8 = 34;
pub(crate) const EOS: u8 = 36;

/// 63, unspecified, for an empty unit.
pub(crate) fn nal_type(nal: &[u8]) -> u8 {
    nal.first().map_or(63, |b| (b >> 1) & 0x3f)
}

pub(crate) fn temporal_id(nal: &[u8]) -> u8 {
    nal.get(1).map_or(0, |b| (b & 7).saturating_sub(1))
}

pub(crate) fn is_vcl(kind: u8) -> bool {
    kind < VPS && !(22..32).contains(&kind) && !(10..16).contains(&kind)
}

pub(crate) fn is_irap(kind: u8) -> bool {
    (16..=23).contains(&kind)
}

pub(crate) fn is_idr(kind: u8) -> bool {
    kind == IDR_W_RADL || kind == IDR_N_LP
}

pub(crate) fn is_rasl(kind: u8) -> bool {
    kind == 8 || kind == 9
}

/// RADL, RASL and sub-layer non-reference pictures can't be the previous
/// picture POC derivation counts from.
pub(crate) fn counts_for_poc(kind: u8) -> bool {
    !(6..=9).contains(&kind) && !(kind <= 14 && kind.is_multiple_of(2))
}

const INTRA: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18, 17, 18, 18, 17, 18, 21, 19, 20, 21, 20, 19, 21, 24, 22, 22, 24,
    24, 22, 22, 24, 25, 25, 27, 30, 27, 25, 25, 29, 31, 35, 35, 31, 29, 36, 41, 44, 41, 36, 47, 54, 54, 47, 65, 70, 65, 88, 88, 115,
];
const INTER: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20, 24, 24, 24, 24,
    24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28, 28, 28, 28, 28, 28, 33, 33, 33, 33, 33, 41, 41, 41, 41, 54, 54, 54, 71, 71, 91,
];

/// Scaling lists in their coded (up-right diagonal) order, as DXVA takes
/// them. Size 0 uses the first 16 entries.
#[derive(Clone)]
pub(crate) struct ScalingLists {
    pub lists: [[[u8; 64]; 6]; 4],
    /// DC values of sizes 2 and 3.
    pub dc: [[u8; 6]; 2],
}

impl Default for ScalingLists {
    fn default() -> Self {
        let mut lists = [[[16u8; 64]; 6]; 4];
        for size in &mut lists[1..] {
            for (matrix, list) in size.iter_mut().enumerate() {
                *list = if matrix < 3 { INTRA } else { INTER };
            }
        }
        Self { lists, dc: [[16; 6]; 2] }
    }
}

fn scaling_lists(b: &mut Bits) -> Option<ScalingLists> {
    let mut out = ScalingLists::default();
    for size in 0..4 {
        let step = if size == 3 { 3 } else { 1 };
        let count = 64.min(1 << (4 + (size << 1)));
        for matrix in (0..6usize).step_by(step) {
            if b.bit()? == 0 {
                let delta = b.ue()? as usize * step;
                if delta > 0 {
                    let from = matrix.checked_sub(delta)?;
                    out.lists[size][matrix] = out.lists[size][from];
                    if size > 1 {
                        out.dc[size - 2][matrix] = out.dc[size - 2][from];
                    }
                } else {
                    let default = ScalingLists::default();
                    out.lists[size][matrix] = default.lists[size][matrix];
                    if size > 1 {
                        out.dc[size - 2][matrix] = 16;
                    }
                }
            } else {
                let mut next = 8i32;
                if size > 1 {
                    next = b.se()? + 8;
                    out.dc[size - 2][matrix] = next as u8;
                }
                for value in &mut out.lists[size][matrix][..count] {
                    next = (next + b.se()? + 256).rem_euclid(256);
                    *value = next as u8;
                }
            }
        }
    }
    // Size 3 chroma lists are never coded in 4:2:0; DXVA reads only 0 and 3.
    Some(out)
}

/// A short-term reference picture set: POC deltas before and after the
/// current picture, nearest first, and whether the current picture uses each.
#[derive(Clone, Default, Debug)]
pub(crate) struct ShortTermRps {
    pub before: Vec<(i32, bool)>,
    pub after: Vec<(i32, bool)>,
}

impl ShortTermRps {
    fn len(&self) -> usize {
        self.before.len() + self.after.len()
    }
}

/// Reads `st_ref_pic_set(index)`; `sets` are those read before it, of `count`
/// in the SPS. Returns the set and, when it was predicted, the delta count of
/// the set it came from.
fn short_term_rps(b: &mut Bits, index: usize, count: usize, sets: &[ShortTermRps]) -> Option<(ShortTermRps, u32)> {
    let predicted = index != 0 && b.bit()? == 1;
    if !predicted {
        let negative = b.ue()? as usize;
        let positive = b.ue()? as usize;
        if negative > 16 || positive > 16 {
            return None;
        }
        let mut rps = ShortTermRps::default();
        let mut poc = 0i32;
        for _ in 0..negative {
            poc -= b.ue()? as i32 + 1;
            rps.before.push((poc, b.bit()? == 1));
        }
        poc = 0;
        for _ in 0..positive {
            poc += b.ue()? as i32 + 1;
            rps.after.push((poc, b.bit()? == 1));
        }
        return Some((rps, 0));
    }
    let delta_index = if index == count { b.ue()? as usize + 1 } else { 1 };
    let sign = b.bit()?;
    let magnitude = b.ue()? as i32 + 1;
    let delta = if sign == 1 { -magnitude } else { magnitude };
    let reference = sets.get(index.checked_sub(delta_index)?)?;
    let total = reference.len();
    let (mut used, mut use_delta) = (Vec::with_capacity(total + 1), Vec::with_capacity(total + 1));
    for _ in 0..=total {
        let u = b.bit()? == 1;
        used.push(u);
        use_delta.push(if u { true } else { b.bit()? == 1 });
    }
    let negatives = reference.before.len();
    let mut rps = ShortTermRps::default();
    for (j, &(poc, _)) in reference.after.iter().enumerate().rev() {
        let d = poc + delta;
        if d < 0 && use_delta[negatives + j] {
            rps.before.push((d, used[negatives + j]));
        }
    }
    if delta < 0 && use_delta[total] {
        rps.before.push((delta, used[total]));
    }
    for (j, &(poc, _)) in reference.before.iter().enumerate() {
        let d = poc + delta;
        if d < 0 && use_delta[j] {
            rps.before.push((d, used[j]));
        }
    }
    for (j, &(poc, _)) in reference.before.iter().enumerate().rev() {
        let d = poc + delta;
        if d > 0 && use_delta[j] {
            rps.after.push((d, used[j]));
        }
    }
    if delta > 0 && use_delta[total] {
        rps.after.push((delta, used[total]));
    }
    for (j, &(poc, _)) in reference.after.iter().enumerate() {
        let d = poc + delta;
        if d > 0 && use_delta[negatives + j] {
            rps.after.push((d, used[negatives + j]));
        }
    }
    Some((rps, total as u32))
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Pcm {
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub log2_min_size: u8,
    pub log2_diff_size: u8,
    pub loop_filter_disabled: bool,
}

#[derive(Clone)]
pub(crate) struct Sps {
    pub chroma_format: u32,
    pub separate_planes: bool,
    pub width: u32,
    pub height: u32,
    /// Conformance window in luma samples: left, right, top, bottom.
    pub crop: [u32; 4],
    pub bit_depth_luma: u32,
    pub bit_depth_chroma: u32,
    pub log2_max_poc_lsb: u32,
    pub max_dec_pic_buffering: u32,
    pub max_num_reorder: u32,
    pub log2_min_cb: u32,
    pub log2_diff_max_min_cb: u32,
    pub log2_min_tb: u32,
    pub log2_diff_max_min_tb: u32,
    pub max_transform_depth_inter: u32,
    pub max_transform_depth_intra: u32,
    /// Present when scaling lists are on.
    pub scaling: Option<ScalingLists>,
    pub amp: bool,
    pub sao: bool,
    pub pcm: Option<Pcm>,
    pub short_term: Vec<ShortTermRps>,
    pub long_term_present: bool,
    /// POC LSB and use flag of each long-term picture the SPS lists.
    pub long_term: Vec<(u32, bool)>,
    pub temporal_mvp: bool,
    pub strong_intra_smoothing: bool,
    /// From the VUI, where there is one.
    pub signal: Signal,
    /// A range extension tool is on (`sps_range_extension()`).
    pub range_extension: bool,
    pub rext: SpsRange,
    pub scc: SpsScc,
}

/// What `sps_scc_extension()` codes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SpsScc {
    pub curr_pic_ref: bool,
    /// `palette_max_size` and `PaletteMaxPredictorSize` when palette mode is on.
    pub palette: Option<(u32, u32)>,
    /// Palette predictor initializers, Y, Cb and Cr.
    pub palette_initializers: Vec<[u16; 3]>,
    pub mv_resolution: u32,
    pub intra_boundary_filtering_disabled: bool,
}

impl SpsScc {
    /// A screen content coding tool is on.
    pub fn any(&self) -> bool {
        *self != Self::default()
    }
}

/// `count` palette entries of `comps` components, component by component.
fn palette_entries(b: &mut Bits, count: usize, depths: [u32; 3], comps: usize) -> Option<Vec<[u16; 3]>> {
    let mut entries = vec![[0u16; 3]; count];
    for c in 0..comps {
        for e in &mut entries {
            e[c] = b.bits(depths[c])? as u16;
        }
    }
    Some(entries)
}

/// The flags of `sps_range_extension()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SpsRange {
    pub transform_skip_rotation: bool,
    pub transform_skip_context: bool,
    pub implicit_rdpcm: bool,
    pub explicit_rdpcm: bool,
    pub extended_precision: bool,
    pub intra_smoothing_disabled: bool,
    pub high_precision_offsets: bool,
    pub persistent_rice: bool,
    pub cabac_bypass_alignment: bool,
}

impl Sps {
    pub fn ctb_size(&self) -> u32 {
        1 << (self.log2_min_cb + self.log2_diff_max_min_cb)
    }

    pub fn width_in_ctbs(&self) -> u32 {
        self.width.div_ceil(self.ctb_size())
    }

    pub fn height_in_ctbs(&self) -> u32 {
        self.height.div_ceil(self.ctb_size())
    }
}

fn profile_tier_level(b: &mut Bits, sub_layers: u32) -> Option<()> {
    b.skip(96);
    let mut present = Vec::new();
    for _ in 0..sub_layers {
        present.push((b.bit()?, b.bit()?));
    }
    if sub_layers > 0 {
        b.skip(2 * (8 - sub_layers as usize));
    }
    for (profile, level) in present {
        b.skip(88 * profile as usize + 8 * level as usize);
    }
    Some(())
}

/// The VUI after the video signal type, up to its end (E.2.1).
fn vui_rest(b: &mut Bits, sub_layers: u32) -> Option<()> {
    if b.bit()? == 1 {
        b.ue()?;
        b.ue()?;
    }
    b.skip(3);
    if b.bit()? == 1 {
        for _ in 0..4 {
            b.ue()?;
        }
    }
    if b.bit()? == 1 {
        b.skip(64);
        if b.bit()? == 1 {
            b.ue()?;
        }
        if b.bit()? == 1 {
            hrd(b, sub_layers)?;
        }
    }
    if b.bit()? == 1 {
        b.skip(3);
        for _ in 0..5 {
            b.ue()?;
        }
    }
    Some(())
}

/// Skips `hrd_parameters(1, sub_layers)` (E.2.2).
fn hrd(b: &mut Bits, sub_layers: u32) -> Option<()> {
    let nal = b.bit()? == 1;
    let vcl = b.bit()? == 1;
    let mut sub_pic = false;
    if nal || vcl {
        sub_pic = b.bit()? == 1;
        if sub_pic {
            b.skip(8 + 5 + 1 + 5);
        }
        b.skip(8);
        if sub_pic {
            b.skip(4);
        }
        b.skip(15);
    }
    for _ in 0..=sub_layers {
        let general = b.bit()? == 1;
        let within = general || b.bit()? == 1;
        let low_delay = if within {
            b.ue()?;
            false
        } else {
            b.bit()? == 1
        };
        let count = if low_delay { 1 } else { b.ue_max(31)? + 1 };
        for _ in 0..nal as u32 + vcl as u32 {
            for _ in 0..count {
                b.ue()?;
                b.ue()?;
                if sub_pic {
                    b.ue()?;
                    b.ue()?;
                }
                b.skip(1);
            }
        }
    }
    Some(())
}

/// `(id, set)` of an SPS NAL unit.
pub(crate) fn sps(nal: &[u8]) -> Option<(u32, Sps)> {
    let data = rbsp(nal.get(2..)?);
    let b = &mut Bits::new(&data);
    b.skip(4);
    let sub_layers = b.bits(3)? as u32;
    b.skip(1);
    profile_tier_level(b, sub_layers)?;
    let id = b.ue()?;
    let chroma_format = b.ue()?;
    let separate_planes = chroma_format == 3 && b.bit()? == 1;
    // Level 6.2 allows at most 16888 samples a side.
    let width = b.ue_max(16888)?;
    let height = b.ue_max(16888)?;
    let mut crop = [0; 4];
    if b.bit()? == 1 {
        let (sub_w, sub_h) = match chroma_format {
            1 => (2, 2),
            2 => (2, 1),
            _ => (1, 1),
        };
        for (i, c) in crop.iter_mut().enumerate() {
            *c = b.ue_max(1 << 14)? * if i < 2 { sub_w } else { sub_h };
        }
    }
    let bit_depth_luma = b.ue_max(8)? + 8;
    let bit_depth_chroma = b.ue_max(8)? + 8;
    let log2_max_poc_lsb = b.ue_max(12)? + 4;
    if log2_max_poc_lsb > 16 {
        return None;
    }
    let all_layers = b.bit()? == 1;
    let (mut max_dec_pic_buffering, mut max_num_reorder) = (1, 0);
    for _ in (if all_layers { 0 } else { sub_layers })..=sub_layers {
        max_dec_pic_buffering = b.ue_max(15)? + 1;
        max_num_reorder = b.ue()?;
        b.ue()?;
    }
    let log2_min_cb = b.ue_max(3)? + 3;
    let log2_diff_max_min_cb = b.ue_max(3)?;
    let log2_min_tb = b.ue_max(3)? + 2;
    let log2_diff_max_min_tb = b.ue_max(3)?;
    let max_transform_depth_inter = b.ue()?;
    let max_transform_depth_intra = b.ue()?;
    let scaling = if b.bit()? == 1 {
        Some(if b.bit()? == 1 { scaling_lists(b)? } else { ScalingLists::default() })
    } else {
        None
    };
    let amp = b.bit()? == 1;
    let sao = b.bit()? == 1;
    let pcm = if b.bit()? == 1 {
        Some(Pcm {
            bit_depth_luma: b.bits(4)? as u8 + 1,
            bit_depth_chroma: b.bits(4)? as u8 + 1,
            log2_min_size: b.ue()? as u8 + 3,
            log2_diff_size: b.ue()? as u8,
            loop_filter_disabled: b.bit()? == 1,
        })
    } else {
        None
    };
    let count = b.ue()? as usize;
    if count > 64 {
        return None;
    }
    let mut short_term = Vec::with_capacity(count);
    for i in 0..count {
        let (set, _) = short_term_rps(b, i, count, &short_term)?;
        short_term.push(set);
    }
    let long_term_present = b.bit()? == 1;
    let mut long_term = Vec::new();
    if long_term_present {
        let count = b.ue()?;
        if count > 32 {
            return None;
        }
        for _ in 0..count {
            long_term.push((b.bits(log2_max_poc_lsb)? as u32, b.bit()? == 1));
        }
    }
    let temporal_mvp = b.bit()? == 1;
    let strong_intra_smoothing = b.bit()? == 1;
    // A VUI cut short leaves the defaults.
    let vui = b.bit() == Some(1);
    let signal = if vui { crate::bitstream::signal(b).unwrap_or_default() } else { Signal::default() };
    // Range extension tools, behind the rest of the VUI.
    let (mut rext, mut scc) = (SpsRange::default(), SpsScc::default());
    if (!vui || vui_rest(b, sub_layers).is_some()) && b.bit() == Some(1) {
        let range = b.bit() == Some(1);
        let multilayer = b.bit() == Some(1);
        let three_d = b.bit() == Some(1);
        let screen = b.bit() == Some(1);
        b.skip(4);
        if range {
            let mut flag = || b.bit() == Some(1);
            rext = SpsRange {
                transform_skip_rotation: flag(),
                transform_skip_context: flag(),
                implicit_rdpcm: flag(),
                explicit_rdpcm: flag(),
                extended_precision: flag(),
                intra_smoothing_disabled: flag(),
                high_precision_offsets: flag(),
                persistent_rice: flag(),
                cabac_bypass_alignment: flag(),
            };
        }
        if multilayer {
            b.skip(1);
        }
        if screen && !three_d {
            scc.curr_pic_ref = b.bit()? == 1;
            if b.bit()? == 1 {
                let size = b.ue_max(64)?;
                let predictor = size + b.ue_max(128)?;
                scc.palette = Some((size, predictor));
                if b.bit()? == 1 {
                    let count = b.ue_max(127)? as usize + 1;
                    let comps = if chroma_format == 0 { 1 } else { 3 };
                    let depths = [bit_depth_luma, bit_depth_chroma, bit_depth_chroma];
                    scc.palette_initializers = palette_entries(b, count, depths, comps)?;
                }
            }
            scc.mv_resolution = b.bits(2)? as u32;
            scc.intra_boundary_filtering_disabled = b.bit()? == 1;
        }
    }
    let range_extension = rext != SpsRange::default();
    let sps = Sps {
        chroma_format,
        separate_planes,
        width,
        height,
        crop,
        bit_depth_luma,
        bit_depth_chroma,
        log2_max_poc_lsb,
        max_dec_pic_buffering,
        max_num_reorder,
        log2_min_cb,
        log2_diff_max_min_cb,
        log2_min_tb,
        log2_diff_max_min_tb,
        max_transform_depth_inter,
        max_transform_depth_intra,
        scaling,
        amp,
        sao,
        pcm,
        short_term,
        long_term_present,
        long_term,
        temporal_mvp,
        strong_intra_smoothing,
        signal,
        range_extension,
        rext,
        scc,
    };
    Some((id, sps))
}

#[derive(Clone, Default)]
pub(crate) struct Pps {
    pub sps: u32,
    pub dependent_slices: bool,
    pub output_flag_present: bool,
    pub extra_slice_header_bits: u32,
    pub sign_data_hiding: bool,
    pub cabac_init_present: bool,
    pub num_ref_idx_l0_minus1: u32,
    pub num_ref_idx_l1_minus1: u32,
    pub init_qp_minus26: i32,
    pub constrained_intra_pred: bool,
    pub transform_skip: bool,
    pub cu_qp_delta: bool,
    pub diff_cu_qp_delta_depth: u32,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    pub slice_chroma_qp_offsets: bool,
    pub weighted_pred: bool,
    pub weighted_bipred: bool,
    pub transquant_bypass: bool,
    pub tiles: bool,
    pub entropy_sync: bool,
    pub tile_columns_minus1: u32,
    pub tile_rows_minus1: u32,
    pub uniform_spacing: bool,
    /// Coded tile widths and heights in CTBs, all but the last.
    pub column_widths: Vec<u32>,
    pub row_heights: Vec<u32>,
    pub loop_filter_across_tiles: bool,
    pub loop_filter_across_slices: bool,
    pub deblocking_override: bool,
    pub deblocking_disabled: bool,
    pub beta_offset_div2: i32,
    pub tc_offset_div2: i32,
    pub scaling: Option<ScalingLists>,
    pub lists_modification: bool,
    pub log2_parallel_merge_level: u32,
    pub slice_header_extension: bool,
    /// A range extension tool is on (`pps_range_extension()`).
    pub range_extension: bool,
    pub rext: PpsRange,
    pub scc: PpsScc,
}

/// What `pps_scc_extension()` codes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PpsScc {
    pub curr_pic_ref: bool,
    /// `PpsActQpOffsetY`, `PpsActQpOffsetCb` and `PpsActQpOffsetCr` when the
    /// adaptive colour transform is on.
    pub act: Option<[i32; 3]>,
    pub slice_act_qp_offsets: bool,
    /// Palette predictor initializers when the PPS codes them, maybe none.
    pub palette_initializers: Option<Vec<[u16; 3]>>,
}

impl PpsScc {
    /// A screen content coding tool is on.
    pub fn any(&self) -> bool {
        *self != Self::default()
    }
}

/// What `pps_range_extension()` codes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PpsRange {
    pub log2_max_transform_skip_size: u32,
    pub cross_component: bool,
    /// `diff_cu_chroma_qp_offset_depth` and the Cb and Cr offsets, when on.
    pub chroma_qp_offsets: Option<(u32, Vec<(i32, i32)>)>,
    pub log2_sao_offset_scale_luma: u32,
    pub log2_sao_offset_scale_chroma: u32,
}

/// `(id, set)` of a PPS NAL unit.
pub(crate) fn pps(nal: &[u8]) -> Option<(u32, Pps)> {
    let data = rbsp(nal.get(2..)?);
    let b = &mut Bits::new(&data);
    let id = b.ue()?;
    let mut p = Pps { sps: b.ue()?, ..Default::default() };
    p.dependent_slices = b.bit()? == 1;
    p.output_flag_present = b.bit()? == 1;
    p.extra_slice_header_bits = b.bits(3)? as u32;
    p.sign_data_hiding = b.bit()? == 1;
    p.cabac_init_present = b.bit()? == 1;
    p.num_ref_idx_l0_minus1 = b.ue()?;
    p.num_ref_idx_l1_minus1 = b.ue()?;
    p.init_qp_minus26 = b.se()?;
    p.constrained_intra_pred = b.bit()? == 1;
    p.transform_skip = b.bit()? == 1;
    p.cu_qp_delta = b.bit()? == 1;
    if p.cu_qp_delta {
        p.diff_cu_qp_delta_depth = b.ue()?;
    }
    p.cb_qp_offset = b.se()?;
    p.cr_qp_offset = b.se()?;
    p.slice_chroma_qp_offsets = b.bit()? == 1;
    p.weighted_pred = b.bit()? == 1;
    p.weighted_bipred = b.bit()? == 1;
    p.transquant_bypass = b.bit()? == 1;
    p.tiles = b.bit()? == 1;
    p.entropy_sync = b.bit()? == 1;
    if p.tiles {
        p.tile_columns_minus1 = b.ue()?;
        p.tile_rows_minus1 = b.ue()?;
        if p.tile_columns_minus1 > 18 || p.tile_rows_minus1 > 20 {
            return None;
        }
        p.uniform_spacing = b.bit()? == 1;
        if !p.uniform_spacing {
            for _ in 0..p.tile_columns_minus1 {
                p.column_widths.push(b.ue_max(1023)? + 1);
            }
            for _ in 0..p.tile_rows_minus1 {
                p.row_heights.push(b.ue_max(1023)? + 1);
            }
        }
        p.loop_filter_across_tiles = b.bit()? == 1;
    }
    p.loop_filter_across_slices = b.bit()? == 1;
    if b.bit()? == 1 {
        p.deblocking_override = b.bit()? == 1;
        p.deblocking_disabled = b.bit()? == 1;
        if !p.deblocking_disabled {
            p.beta_offset_div2 = b.se()?;
            p.tc_offset_div2 = b.se()?;
        }
    }
    if b.bit()? == 1 {
        p.scaling = Some(scaling_lists(b)?);
    }
    p.lists_modification = b.bit()? == 1;
    p.log2_parallel_merge_level = b.ue_max(4)? + 2;
    p.slice_header_extension = b.bit()? == 1;
    p.rext.log2_max_transform_skip_size = 2;
    if b.bit() == Some(1) {
        let range = b.bit() == Some(1);
        let multilayer = b.bit() == Some(1);
        let three_d = b.bit() == Some(1);
        let screen = b.bit() == Some(1);
        b.skip(4);
        if range {
            let r = &mut p.rext;
            if p.transform_skip {
                r.log2_max_transform_skip_size = b.ue_max(3)? + 2;
            }
            r.cross_component = b.bit()? == 1;
            if b.bit()? == 1 {
                let depth = b.ue_max(3)?;
                let count = b.ue_max(5)? + 1;
                let list = (0..count).map(|_| Some((b.se()?, b.se()?))).collect::<Option<_>>()?;
                r.chroma_qp_offsets = Some((depth, list));
            }
            r.log2_sao_offset_scale_luma = b.ue_max(6)?;
            r.log2_sao_offset_scale_chroma = b.ue_max(6)?;
        }
        // The multilayer and 3D extensions come first; neither is read.
        if screen && !multilayer && !three_d {
            let c = &mut p.scc;
            c.curr_pic_ref = b.bit()? == 1;
            if b.bit()? == 1 {
                c.slice_act_qp_offsets = b.bit()? == 1;
                let mut offset = |base: i32| b.se().filter(|v| (v - base).abs() <= 12).map(|v| v - base);
                c.act = Some([offset(5)?, offset(5)?, offset(3)?]);
            }
            if b.bit()? == 1 {
                let count = b.ue_max(128)? as usize;
                let mut entries = Vec::new();
                if count > 0 {
                    let mono = b.bit()? == 1;
                    let luma = b.ue_max(8)? + 8;
                    let chroma = if mono { 8 } else { b.ue_max(8)? + 8 };
                    entries = palette_entries(b, count, [luma, chroma, chroma], if mono { 1 } else { 3 })?;
                }
                c.palette_initializers = Some(entries);
            }
        }
    }
    p.range_extension = p.rext != PpsRange { log2_max_transform_skip_size: 2, ..Default::default() };
    Some((id, p))
}

/// The PPS id a slice segment refers to, and whether it starts a picture.
pub(crate) fn slice_start(nal: &[u8]) -> Option<(bool, u32)> {
    let data = rbsp(nal.get(2..nal.len().min(16))?);
    let b = &mut Bits::new(&data);
    let first = b.bit()? == 1;
    if is_irap(nal_type(nal)) {
        b.skip(1);
    }
    Some((first, b.ue()?))
}

pub(crate) const B: u32 = 0;
pub(crate) const P: u32 = 1;
pub(crate) const I: u32 = 2;

/// Explicit prediction weights (`pred_weight_table`), as coded: entries
/// the stream leaves out are 0.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Weights {
    pub luma_log2_denom: u32,
    pub delta_chroma_log2_denom: i32,
    /// `delta_luma_weight` and `luma_offset` for each reference of list 0 and list 1.
    pub luma: [Vec<(i32, i32)>; 2],
    /// `delta_chroma_weight` and `delta_chroma_offset` for Cb and Cr.
    pub chroma: [Vec<[(i32, i32); 2]>; 2],
}

/// A slice segment header. A dependent segment carries the values of the
/// segment it continues.
#[derive(Clone, Debug, Default)]
pub(crate) struct Slice {
    pub dependent: bool,
    pub address: u32,
    /// B, P or I.
    pub kind: u32,
    pub output: bool,
    pub colour_plane: u32,
    pub poc_lsb: u32,
    pub short_term: ShortTermRps,
    /// Bits of a short-term set coded in the slice header, 0 for one from the SPS.
    pub short_term_bits: u32,
    /// Deltas of the set a slice-coded short-term set was predicted from.
    pub short_term_ref_deltas: u32,
    /// Long-term pictures: POC (LSB, or whole relative value when `msb`),
    /// whether the MSB part is given, and whether the picture is used.
    pub long_term: Vec<(i64, bool, bool)>,
    /// `pps_curr_pic_ref_enabled_flag`: the picture is one of its own references.
    pub current_ref: bool,
    pub temporal_mvp: bool,
    pub sao_luma: bool,
    pub sao_chroma: bool,
    /// `num_ref_idx_l0_active_minus1` and `num_ref_idx_l1_active_minus1`,
    /// overridden or from the PPS.
    pub num_ref_idx_minus1: [u32; 2],
    /// `list_entry_l0` and `list_entry_l1` when the lists are modified.
    pub list_entries: [Option<Vec<u32>>; 2],
    pub mvd_l1_zero: bool,
    pub cabac_init: bool,
    pub collocated_from_l0: bool,
    pub collocated_ref_idx: u32,
    pub weights: Option<Weights>,
    pub five_minus_max_num_merge_cand: u32,
    pub use_integer_mv: bool,
    pub qp_delta: i32,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    /// `slice_act_y_qp_offset`, `slice_act_cb_qp_offset` and `slice_act_cr_qp_offset`.
    pub act_qp_offsets: [i32; 3],
    /// `cu_chroma_qp_offset_enabled_flag`.
    pub cu_chroma_qp_offset: bool,
    pub deblocking_disabled: bool,
    pub beta_offset_div2: i32,
    pub tc_offset_div2: i32,
    pub loop_filter_across_slices: bool,
    pub entry_points: Vec<u32>,
    /// Bytes before `slice_segment_data()`, the NAL header included,
    /// counted without emulation prevention bytes.
    pub header_bytes: u32,
}

/// Where an entry of a reference picture list comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ListEntry {
    /// Places in `RefPicSetStCurrBefore`, `RefPicSetStCurrAfter` and `RefPicSetLtCurr`.
    Before(usize),
    After(usize),
    Long(usize),
    /// The picture being decoded.
    Current,
}

impl Slice {
    /// Pictures in `RefPicSetStCurrBefore`, `RefPicSetStCurrAfter` and `RefPicSetLtCurr`.
    pub fn curr_counts(&self) -> [usize; 3] {
        let used = |set: &[(i32, bool)]| set.iter().filter(|r| r.1).count();
        [used(&self.short_term.before), used(&self.short_term.after), self.long_term.iter().filter(|r| r.2).count()]
    }

    /// `NumPicTotalCurr`: the references the picture uses.
    pub fn total_curr(&self) -> u32 {
        self.curr_counts().iter().sum::<usize>() as u32 + self.current_ref as u32
    }

    /// `RefPicList0` or `RefPicList1` (8.3.4) for sets of `counts` pictures;
    /// `None` where a modified list points past the sets.
    pub fn ref_list(&self, x: usize, counts: [usize; 3]) -> Vec<Option<ListEntry>> {
        let [before, after, long] = counts;
        let (before, after) = ((0..before).map(ListEntry::Before), (0..after).map(ListEntry::After));
        let sets: Vec<ListEntry> = if x == 0 { before.chain(after).collect() } else { after.chain(before).collect() };
        let sets: Vec<ListEntry> =
            sets.into_iter().chain((0..long).map(ListEntry::Long)).chain(self.current_ref.then_some(ListEntry::Current)).collect();
        let active = self.num_ref_idx_minus1[x] as usize + 1;
        if self.kind == I || (x == 1 && self.kind != B) || sets.is_empty() {
            return Vec::new();
        }
        let temp: Vec<ListEntry> = sets.iter().copied().cycle().take(active.max(sets.len())).collect();
        let entries = self.list_entries[x].as_ref();
        let mut list: Vec<_> =
            (0..active).map(|i| temp.get(entries.map_or(i, |e| e.get(i).copied().unwrap_or(0) as usize)).copied()).collect();
        if x == 0 && self.current_ref && entries.is_none() && temp.len() > active {
            list[active - 1] = Some(ListEntry::Current);
        }
        list
    }
}

/// Bits of an index below `count`: `Ceil(Log2(count))`.
fn index_bits(count: u32) -> u32 {
    if count > 1 { u32::BITS - (count - 1).leading_zeros() } else { 0 }
}

/// One list of `pred_weight_table()`; entries for the current picture code no flags.
fn weights(b: &mut Bits, current: &[bool], chroma: bool, w: &mut Weights, list: usize) -> Option<()> {
    let luma: Vec<bool> = current.iter().map(|&c| if c { Some(false) } else { b.bit().map(|f| f == 1) }).collect::<Option<_>>()?;
    let mut with_chroma = vec![false; current.len()];
    if chroma {
        for (flag, &c) in with_chroma.iter_mut().zip(current) {
            *flag = !c && b.bit()? == 1;
        }
    }
    for (&l, &c) in luma.iter().zip(&with_chroma) {
        w.luma[list].push(if l { (b.se()?, b.se()?) } else { (0, 0) });
        w.chroma[list].push(if c { [(b.se()?, b.se()?), (b.se()?, b.se()?)] } else { [(0, 0); 2] });
    }
    Some(())
}

/// Parses a slice segment header. A dependent segment takes what it
/// doesn't code from `previous`, the segment before it in the picture.
pub(crate) fn slice(nal: &[u8], sps: &Sps, pps: &Pps, previous: Option<&Slice>) -> Option<Slice> {
    let kind = nal_type(nal);
    let data = rbsp(nal.get(2..)?);
    let b = &mut Bits::new(&data);
    let first = b.bit()? == 1;
    if is_irap(kind) {
        b.skip(1);
    }
    b.ue()?;
    let (mut dependent, mut address) = (false, 0);
    if !first {
        if pps.dependent_slices {
            dependent = b.bit()? == 1;
        }
        let ctbs = sps.width_in_ctbs() * sps.height_in_ctbs();
        address = b.bits(index_bits(ctbs))? as u32;
    }
    let mut slice = if dependent {
        previous?.clone()
    } else {
        let chroma = sps.chroma_format != 0 && !sps.separate_planes;
        let mut slice =
            Slice { output: true, collocated_from_l0: true, current_ref: pps.scc.curr_pic_ref, ..Default::default() };
        b.skip(pps.extra_slice_header_bits as usize);
        slice.kind = b.ue_max(2)?;
        if pps.output_flag_present {
            slice.output = b.bit()? == 1;
        }
        if sps.separate_planes {
            slice.colour_plane = b.bits(2)? as u32;
        }
        if !is_idr(kind) {
            rps(b, sps, &mut slice)?;
            if sps.temporal_mvp {
                slice.temporal_mvp = b.bit()? == 1;
            }
        }
        if sps.sao {
            slice.sao_luma = b.bit()? == 1;
            if chroma {
                slice.sao_chroma = b.bit()? == 1;
            }
        }
        slice.num_ref_idx_minus1 = [pps.num_ref_idx_l0_minus1, pps.num_ref_idx_l1_minus1];
        if slice.kind != I {
            if b.bit()? == 1 {
                slice.num_ref_idx_minus1[0] = b.ue_max(14)?;
                if slice.kind == B {
                    slice.num_ref_idx_minus1[1] = b.ue_max(14)?;
                }
            }
            if slice.num_ref_idx_minus1.iter().any(|&n| n > 14) {
                return None;
            }
            let total = slice.total_curr();
            if pps.lists_modification && total > 1 {
                for list in 0..if slice.kind == B { 2 } else { 1 } {
                    if b.bit()? == 1 {
                        let entries = (0..=slice.num_ref_idx_minus1[list]).map(|_| b.bits(index_bits(total)).map(|e| e as u32));
                        slice.list_entries[list] = Some(entries.collect::<Option<_>>()?);
                    }
                }
            }
            if slice.kind == B {
                slice.mvd_l1_zero = b.bit()? == 1;
            }
            if pps.cabac_init_present {
                slice.cabac_init = b.bit()? == 1;
            }
            if slice.temporal_mvp {
                if slice.kind == B {
                    slice.collocated_from_l0 = b.bit()? == 1;
                }
                let list = if slice.collocated_from_l0 { 0 } else { 1 };
                if slice.num_ref_idx_minus1[list] > 0 {
                    slice.collocated_ref_idx = b.ue_max(14)?;
                }
            }
            if (pps.weighted_pred && slice.kind == P) || (pps.weighted_bipred && slice.kind == B) {
                let mut w = Weights { luma_log2_denom: b.ue_max(7)?, ..Default::default() };
                if chroma {
                    w.delta_chroma_log2_denom = b.se()?;
                }
                for list in 0..if slice.kind == B { 2 } else { 1 } {
                    let refs = slice.ref_list(list, slice.curr_counts());
                    let current: Vec<bool> = (0..=slice.num_ref_idx_minus1[list] as usize)
                        .map(|i| refs.get(i) == Some(&Some(ListEntry::Current)))
                        .collect();
                    weights(b, &current, chroma, &mut w, list)?;
                }
                slice.weights = Some(w);
            }
            slice.five_minus_max_num_merge_cand = b.ue_max(4)?;
            slice.use_integer_mv = match sps.scc.mv_resolution {
                2 => b.bit()? == 1,
                idc => idc != 0,
            };
        }
        slice.qp_delta = b.se()?;
        if pps.slice_chroma_qp_offsets {
            slice.cb_qp_offset = b.se()?;
            slice.cr_qp_offset = b.se()?;
        }
        if pps.scc.slice_act_qp_offsets {
            slice.act_qp_offsets = [b.se()?, b.se()?, b.se()?];
        }
        if pps.rext.chroma_qp_offsets.is_some() {
            slice.cu_chroma_qp_offset = b.bit()? == 1;
        }
        let overridden = pps.deblocking_override && b.bit()? == 1;
        (slice.deblocking_disabled, slice.beta_offset_div2, slice.tc_offset_div2) =
            (pps.deblocking_disabled, pps.beta_offset_div2, pps.tc_offset_div2);
        if overridden {
            slice.deblocking_disabled = b.bit()? == 1;
            if !slice.deblocking_disabled {
                slice.beta_offset_div2 = b.se()?;
                slice.tc_offset_div2 = b.se()?;
            }
        }
        slice.loop_filter_across_slices = pps.loop_filter_across_slices;
        if pps.loop_filter_across_slices && (slice.sao_luma || slice.sao_chroma || !slice.deblocking_disabled) {
            slice.loop_filter_across_slices = b.bit()? == 1;
        }
        slice
    };
    slice.dependent = dependent;
    slice.address = address;
    slice.entry_points.clear();
    if pps.tiles || pps.entropy_sync {
        let count = b.ue_max(sps.width_in_ctbs() * sps.height_in_ctbs())?;
        if count > 0 {
            let bits = b.ue_max(31)? + 1;
            for _ in 0..count {
                slice.entry_points.push(b.bits(bits)? as u32);
            }
        }
    }
    if pps.slice_header_extension {
        let length = b.ue_max(256)?;
        b.skip(8 * length as usize);
    }
    // byte_alignment(): a one, then zeros to the byte's end.
    if b.bit()? != 1 {
        return None;
    }
    let end = b.position().div_ceil(8);
    if end > data.len() {
        return None;
    }
    slice.header_bytes = 2 + end as u32;
    Some(slice)
}

/// The picture order count and reference picture sets of a slice header.
fn rps(b: &mut Bits, sps: &Sps, slice: &mut Slice) -> Option<()> {
    slice.poc_lsb = b.bits(sps.log2_max_poc_lsb)? as u32;
    if b.bit()? == 0 {
        let start = b.position();
        let (set, deltas) = short_term_rps(b, sps.short_term.len(), sps.short_term.len(), &sps.short_term)?;
        slice.short_term_bits = (b.position() - start) as u32;
        slice.short_term_ref_deltas = deltas;
        slice.short_term = set;
    } else {
        let index = b.bits(index_bits(sps.short_term.len() as u32))? as usize;
        slice.short_term = sps.short_term.get(index)?.clone();
    }
    if sps.long_term_present {
        let from_sps = if sps.long_term.is_empty() { 0 } else { b.ue()? };
        let coded = b.ue()?;
        if from_sps + coded > 32 {
            return None;
        }
        let max_lsb = 1i64 << sps.log2_max_poc_lsb;
        let mut cycle = 0i64;
        for i in 0..from_sps + coded {
            let (lsb, used) = if i < from_sps {
                let index = b.bits(index_bits(sps.long_term.len() as u32))? as usize;
                *sps.long_term.get(index)?
            } else {
                (b.bits(sps.log2_max_poc_lsb)? as u32, b.bit()? == 1)
            };
            let msb = b.bit()? == 1;
            if i == 0 || i == from_sps {
                cycle = 0;
            }
            if msb {
                cycle += b.ue()? as i64;
                // Relative to the current picture's POC with its LSB removed.
                slice.long_term.push((lsb as i64 - cycle * max_lsb, true, used));
            } else {
                slice.long_term.push((lsb as i64, false, used));
            }
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_a_short_term_set() {
        // One set with deltas -1 and -3, predicted with deltaRps = -1, all
        // entries used: -2, -4, and the reference picture itself at -1.
        let reference = ShortTermRps { before: vec![(-1, true), (-3, true)], after: vec![] };
        // inter_ref_pic_set_prediction_flag 1, delta_idx_minus1 0, delta_rps_sign 1,
        // abs_delta_rps_minus1 0, used flags 1 1 1.
        let data = [0b1111_1110u8, 0];
        let (rps, deltas) = short_term_rps(&mut Bits::new(&data), 1, 1, &[reference]).unwrap();
        assert_eq!(deltas, 2);
        assert_eq!(rps.before, [(-1, true), (-2, true), (-4, true)]);
        assert!(rps.after.is_empty());
    }
}
