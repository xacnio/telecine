//! HEVC parameter sets and slice headers, written for encoders that take
//! their headers from the caller, such as VA-API.

use crate::h264_write::{nal_unit, BitWriter};

pub(crate) const TRAIL_R: u8 = 1;
pub(crate) const IDR_W_RADL: u8 = 19;
const VPS: u8 = 32;
const SPS: u8 = 33;
const PPS: u8 = 34;

/// log2 of the POC wrap.
pub(crate) const LOG2_MAX_POC_LSB: u32 = 8;

/// A progressive 4:2:0 stream of P frames that each refer to the one before,
/// BT.709 limited range, Main or Main 10.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stream {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub ten_bit: bool,
    /// `general_level_idc`: 30 times the level.
    pub level: u8,
    pub init_qp: i32,
    pub log2_ctb: u32,
    pub log2_min_cb: u32,
    pub log2_min_tb: u32,
    pub log2_max_tb: u32,
    pub depth_inter: u32,
    pub depth_intra: u32,
    pub amp: bool,
    pub sao: bool,
    pub temporal_mvp: bool,
    pub strong_intra_smoothing: bool,
    pub sign_data_hiding: bool,
    pub transform_skip: bool,
    pub cu_qp_delta: bool,
    /// One substream a CTB row, with its entry point in the slice header.
    pub entropy_sync: bool,
}

impl Stream {
    /// A stream with the tools most encoders take: 32x32 CTBs down to 8x8
    /// coding blocks, transforms from 4x4 to 32x32, AMP, SAO and temporal
    /// motion vector prediction.
    pub fn new(width: u32, height: u32, fps: u32, ten_bit: bool) -> Self {
        Self {
            width,
            height,
            fps: fps.max(1),
            ten_bit,
            level: 0,
            init_qp: 26,
            log2_ctb: 5,
            log2_min_cb: 3,
            log2_min_tb: 2,
            log2_max_tb: 5,
            depth_inter: 2,
            depth_intra: 2,
            amp: true,
            sao: true,
            temporal_mvp: true,
            strong_intra_smoothing: false,
            sign_data_hiding: false,
            transform_skip: false,
            cu_qp_delta: false,
            entropy_sync: false,
        }
    }

    pub fn profile_idc(&self) -> u8 {
        if self.ten_bit { 2 } else { 1 }
    }

    /// The coded size: the picture's, on whole minimum coding blocks.
    pub fn coded_width(&self) -> u32 {
        self.width.next_multiple_of(1 << self.log2_min_cb)
    }

    pub fn coded_height(&self) -> u32 {
        self.height.next_multiple_of(1 << self.log2_min_cb)
    }

    /// Coding tree blocks in the picture.
    pub fn ctbs(&self) -> u32 {
        self.coded_width().div_ceil(1 << self.log2_ctb) * self.coded_height().div_ceil(1 << self.log2_ctb)
    }

    fn profile_tier_level(&self, b: &mut BitWriter) {
        b.bits(2, 0); // profile space
        b.flag(false); // Main tier
        b.bits(5, self.profile_idc() as u32);
        // Main streams also conform to Main 10.
        b.bits(32, if self.ten_bit { 1 << 29 } else { 3 << 29 });
        b.flag(true); // progressive
        b.flag(false); // interlaced
        b.flag(false); // non-packed constraint
        b.flag(true); // frames only
        b.bits(32, 0);
        b.bits(12, 0); // 43 reserved bits and general_inbld_flag
        b.bits(8, self.level as u32);
    }

    /// The VPS, id 0, as a NAL unit.
    pub fn vps(&self) -> Vec<u8> {
        let mut b = BitWriter::default();
        b.bits(4, 0);
        b.flag(true); // base layer internal
        b.flag(true); // base layer available
        b.bits(6, 0); // one layer
        b.bits(3, 0); // one sub-layer
        b.flag(true); // temporal id nesting
        b.bits(16, 0xffff);
        self.profile_tier_level(&mut b);
        b.flag(true); // sub-layer ordering info
        b.ue(1); // two pictures held
        b.ue(0); // no reordering
        b.ue(0);
        b.bits(6, 0); // vps_max_layer_id
        b.ue(0); // one layer set
        b.flag(false); // timing
        b.flag(false); // extension
        nal_unit(&[VPS << 1, 1], &b.trailing())
    }

    /// The SPS, id 0, as a NAL unit.
    pub fn sps(&self) -> Vec<u8> {
        let mut b = BitWriter::default();
        b.bits(4, 0);
        b.bits(3, 0);
        b.flag(true); // temporal id nesting
        self.profile_tier_level(&mut b);
        b.ue(0);
        b.ue(1); // 4:2:0
        b.ue(self.coded_width());
        b.ue(self.coded_height());
        let (right, bottom) = (self.coded_width() - self.width, self.coded_height() - self.height);
        b.flag(right > 0 || bottom > 0);
        if right > 0 || bottom > 0 {
            // In chroma samples.
            b.ue(0);
            b.ue(right / 2);
            b.ue(0);
            b.ue(bottom / 2);
        }
        let depth = if self.ten_bit { 2 } else { 0 };
        b.ue(depth);
        b.ue(depth);
        b.ue(LOG2_MAX_POC_LSB - 4);
        b.flag(true); // sub-layer ordering info
        b.ue(1);
        b.ue(0);
        b.ue(0);
        b.ue(self.log2_min_cb - 3);
        b.ue(self.log2_ctb - self.log2_min_cb);
        b.ue(self.log2_min_tb - 2);
        b.ue(self.log2_max_tb - self.log2_min_tb);
        b.ue(self.depth_inter);
        b.ue(self.depth_intra);
        b.flag(false); // scaling lists
        b.flag(self.amp);
        b.flag(self.sao);
        b.flag(false); // PCM
        b.ue(0); // reference sets come in the slice headers
        b.flag(false); // long-term references
        b.flag(self.temporal_mvp);
        b.flag(self.strong_intra_smoothing);
        b.flag(true); // VUI
        b.flag(false); // aspect ratio
        b.flag(false); // overscan
        b.flag(true); // video signal type
        b.bits(3, 5); // unspecified video format
        b.flag(false); // limited range
        b.flag(true); // colour description
        b.bits(8, 1); // BT.709 primaries
        b.bits(8, 1); // BT.709 transfer
        b.bits(8, 1); // BT.709 matrix
        b.flag(false); // chroma location
        b.flag(false); // neutral chroma
        b.flag(false); // field sequence
        b.flag(false); // frame field info
        b.flag(false); // default display window
        b.flag(true); // timing
        b.bits(32, 1);
        b.bits(32, self.fps);
        b.flag(false); // POC proportional to timing
        b.flag(false); // HRD
        b.flag(false); // bitstream restriction
        b.flag(false); // extensions
        nal_unit(&[SPS << 1, 1], &b.trailing())
    }

    /// The PPS, id 0, as a NAL unit.
    pub fn pps(&self) -> Vec<u8> {
        let mut b = BitWriter::default();
        b.ue(0);
        b.ue(0);
        b.flag(false); // dependent slices
        b.flag(false); // output flag
        b.bits(3, 0); // extra slice header bits
        b.flag(self.sign_data_hiding);
        b.flag(false); // cabac_init_present
        b.ue(0); // one L0 reference
        b.ue(0);
        b.se(self.init_qp - 26);
        b.flag(false); // constrained intra
        b.flag(self.transform_skip);
        b.flag(self.cu_qp_delta);
        if self.cu_qp_delta {
            b.ue(0);
        }
        b.se(0);
        b.se(0); // chroma QP offsets
        b.flag(false); // slice chroma QP offsets
        b.flag(false); // weighted prediction
        b.flag(false); // weighted biprediction
        b.flag(false); // transquant bypass
        b.flag(false); // tiles
        b.flag(self.entropy_sync);
        b.flag(false); // loop filter across slices
        b.flag(false); // deblocking control
        b.flag(false); // scaling lists
        b.flag(false); // list modification
        b.ue(0); // parallel merge level
        b.flag(false); // slice header extension
        b.flag(false); // extensions
        nal_unit(&[PPS << 1, 1], &b.trailing())
    }

    /// The header of a picture's one slice, as a NAL unit ending at its
    /// byte alignment: an IDR, or a P slice referring to the picture
    /// before. `poc` counts from the IDR.
    pub fn slice_header(&self, idr: bool, poc: u32, qp_delta: i32) -> Vec<u8> {
        self.slice_header_with_entry_points(idr, poc, qp_delta, &[])
    }

    /// The same with the escaped sizes of the substreams but the last, when
    /// `entropy_sync` is on.
    pub fn slice_header_with_entry_points(&self, idr: bool, poc: u32, qp_delta: i32, sizes: &[u32]) -> Vec<u8> {
        let mut b = BitWriter::default();
        b.flag(true); // first slice segment
        if idr {
            b.flag(false); // no_output_of_prior_pics
        }
        b.ue(0); // PPS id
        b.ue(if idr { 2 } else { 1 }); // I or P
        if !idr {
            b.bits(LOG2_MAX_POC_LSB, poc % (1 << LOG2_MAX_POC_LSB));
            b.flag(false); // its own reference set
            b.ue(1); // one picture before
            b.ue(0); // none after
            b.ue(0); // the one just before
            b.flag(true); // used
            if self.temporal_mvp {
                b.flag(true);
            }
        }
        if self.sao {
            b.flag(true); // luma
            b.flag(true); // chroma
        }
        if !idr {
            b.flag(false); // no reference count override
            b.ue(0); // five merge candidates
        }
        b.se(qp_delta);
        if self.entropy_sync {
            b.ue(sizes.len() as u32);
            if let Some(&largest) = sizes.iter().max() {
                let length = (32 - (largest - 1).leading_zeros()).max(1);
                b.ue(length - 1);
                for &size in sizes {
                    b.bits(length, size - 1);
                }
            }
        }
        let kind = if idr { IDR_W_RADL } else { TRAIL_R };
        // byte_alignment(): the same bits as the trailing bits.
        nal_unit(&[kind << 1, 1], &b.trailing())
    }
}

/// The lowest Main tier `general_level_idc` that takes `width` x `height`
/// at `fps` and `kbps`.
pub(crate) fn level(width: u32, height: u32, fps: u32, kbps: u32) -> u8 {
    // Level, luma samples a picture, luma samples a second, kbit/s (Table A.8).
    const LEVELS: [(u8, u64, u64, u64); 13] = [
        (30, 36_864, 552_960, 128),
        (60, 122_880, 3_686_400, 1_500),
        (63, 245_760, 7_372_800, 3_000),
        (90, 552_960, 16_588_800, 6_000),
        (93, 983_040, 33_177_600, 10_000),
        (120, 2_228_224, 66_846_720, 12_000),
        (123, 2_228_224, 133_693_440, 20_000),
        (150, 8_912_896, 267_386_880, 25_000),
        (153, 8_912_896, 534_773_760, 40_000),
        (156, 8_912_896, 1_069_547_520, 60_000),
        (180, 35_651_584, 1_069_547_520, 60_000),
        (183, 35_651_584, 2_139_095_040, 120_000),
        (186, 35_651_584, 4_278_190_080, 240_000),
    ];
    let picture = width as u64 * height as u64;
    let side = width.max(height) as u64;
    let second = picture * fps as u64;
    LEVELS
        .iter()
        .find(|l| picture <= l.1 && side * side <= l.1 * 8 && second <= l.2 && kbps as u64 <= l.3)
        .map_or(186, |l| l.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hevc;

    fn stream(ten_bit: bool) -> Stream {
        Stream { level: 123, init_qp: 30, ..Stream::new(1918, 1078, 60, ten_bit) }
    }

    #[test]
    fn parameter_sets_read_back() {
        for ten_bit in [false, true] {
            let s = stream(ten_bit);
            let vps = s.vps();
            assert_eq!(&vps[..6], [0, 0, 0, 1, 0x40, 1]);
            // general_profile_idc and general_level_idc.
            let vps = crate::bitstream::rbsp(&vps[6..]);
            assert_eq!((vps[4] & 0x1f, vps[15]), (s.profile_idc(), 123));

            let sps = s.sps();
            let (id, parsed) = hevc::sps(&sps[4..]).expect("SPS");
            assert_eq!(id, 0);
            assert_eq!((parsed.width, parsed.height), (1920, 1080));
            assert_eq!(parsed.crop, [0, 2, 0, 2]);
            assert_eq!(s.ctbs(), 60 * 34);
            let depth = if ten_bit { 10 } else { 8 };
            assert_eq!((parsed.bit_depth_luma, parsed.bit_depth_chroma), (depth, depth));
            assert_eq!((parsed.log2_max_poc_lsb, parsed.max_dec_pic_buffering, parsed.max_num_reorder), (8, 2, 0));
            let blocks = (parsed.log2_min_cb, parsed.ctb_size(), parsed.log2_min_tb, parsed.log2_diff_max_min_tb);
            assert_eq!(blocks, (3, 32, 2, 3));
            assert!(parsed.amp && parsed.sao && parsed.temporal_mvp && parsed.short_term.is_empty());
            assert!(!parsed.signal.full_range);
            assert_eq!((parsed.signal.primaries, parsed.signal.transfer, parsed.signal.matrix), (1, 1, 1));

            let pps = s.pps();
            let (id, pps) = hevc::pps(&pps[4..]).expect("PPS");
            assert_eq!((id, pps.sps, pps.init_qp_minus26), (0, 0, 4));
            assert!(!pps.tiles && !pps.entropy_sync && !pps.loop_filter_across_slices && !pps.cu_qp_delta);

            for (idr, poc, qp_delta) in [(true, 0, 0), (false, 259, -3)] {
                let header = s.slice_header(idr, poc, qp_delta);
                assert_eq!(hevc::nal_type(&header[4..]), if idr { IDR_W_RADL } else { TRAIL_R });
                let slice = hevc::slice(&header[4..], &parsed, &pps, None).expect("slice");
                assert_eq!(slice.kind, if idr { hevc::I } else { hevc::P });
                assert_eq!(slice.qp_delta, qp_delta);
                assert!(slice.sao_luma && slice.sao_chroma);
                assert_eq!(slice.header_bytes as usize, 2 + crate::bitstream::rbsp(&header[6..]).len());
                if !idr {
                    assert_eq!(slice.poc_lsb, 3);
                    assert_eq!(slice.short_term.before, [(-1, true)]);
                    assert!(slice.short_term.after.is_empty() && slice.temporal_mvp);
                    assert_eq!((slice.num_ref_idx_minus1[0], slice.five_minus_max_num_merge_cand), (0, 0));
                }
            }
        }
    }

    #[test]
    fn leaves_sets_out_of_the_slice() {
        // Without SAO and temporal MVP a P slice header is short.
        let s = Stream { sao: false, temporal_mvp: false, ..stream(false) };
        let (_, sps) = hevc::sps(&s.sps()[4..]).unwrap();
        let (_, pps) = hevc::pps(&s.pps()[4..]).unwrap();
        let header = s.slice_header(false, 1, 0);
        let slice = hevc::slice(&header[4..], &sps, &pps, None).unwrap();
        assert!(!slice.sao_luma && !slice.temporal_mvp);
    }

    #[test]
    fn picks_levels() {
        assert_eq!(level(1280, 720, 30, 4_000), 93);
        assert_eq!(level(1920, 1080, 30, 8_000), 120);
        assert_eq!(level(1920, 1080, 60, 15_000), 123);
        assert_eq!(level(3840, 2160, 60, 40_000), 153);
        assert_eq!(level(7680, 4320, 30, 0), 180);
    }
}
