//! H.264 sequence and picture parameter sets, written for encoders that
//! take their headers from the caller, such as VA-API.

/// Writes bits most significant first.
#[derive(Default)]
pub(crate) struct BitWriter {
    data: Vec<u8>,
    bits: u32,
}

impl BitWriter {
    pub fn bits(&mut self, n: u32, value: u32) {
        for i in (0..n).rev() {
            if self.bits.is_multiple_of(8) {
                self.data.push(0);
            }
            if (value >> i) & 1 == 1 {
                *self.data.last_mut().unwrap() |= 0x80 >> (self.bits % 8);
            }
            self.bits += 1;
        }
    }

    pub fn flag(&mut self, on: bool) {
        self.bits(1, on as u32);
    }

    /// Exp-Golomb unsigned.
    pub fn ue(&mut self, value: u32) {
        let code = value as u64 + 1;
        let length = 64 - code.leading_zeros();
        self.bits(length - 1, 0);
        for i in (0..length).rev() {
            self.bits(1, ((code >> i) & 1) as u32);
        }
    }

    /// Exp-Golomb signed.
    pub fn se(&mut self, value: i32) {
        self.ue(if value > 0 { 2 * value as u32 - 1 } else { 2 * value.unsigned_abs() });
    }

    /// Bits written so far.
    pub fn len(&self) -> usize {
        self.bits as usize
    }

    /// The stop bit and zeros to the byte's end.
    pub fn trailing(mut self) -> Vec<u8> {
        self.bits(1, 1);
        self.data
    }
}

/// A NAL unit with a start code and emulation prevention bytes.
pub(crate) fn nal(header: u8, rbsp: &[u8]) -> Vec<u8> {
    nal_unit(&[header], rbsp)
}

/// A NAL unit with a header of any length.
pub(crate) fn nal_unit(header: &[u8], rbsp: &[u8]) -> Vec<u8> {
    let mut out = [&[0, 0, 0, 1], header].concat();
    let mut zeros = 0;
    for &byte in rbsp {
        if zeros >= 2 && byte <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(byte);
        zeros = if byte == 0 { zeros + 1 } else { 0 };
    }
    out
}

/// Which tools the stream may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Profile {
    ConstrainedBaseline,
    Main,
    High,
}

impl Profile {
    pub fn idc(self) -> u8 {
        match self {
            Self::ConstrainedBaseline => 66,
            Self::Main => 77,
            Self::High => 100,
        }
    }

    /// CABAC instead of CAVLC.
    pub fn cabac(self) -> bool {
        self != Self::ConstrainedBaseline
    }
}

/// A progressive 4:2:0 8-bit stream of P frames that each refer to the one
/// before, BT.709 limited range.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stream {
    pub profile: Profile,
    pub level: u8,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub init_qp: i32,
}

/// log2 of the frame_num and POC wrap.
pub(crate) const LOG2_MAX_FRAME_NUM: u32 = 8;
pub(crate) const LOG2_MAX_POC_LSB: u32 = 8;

impl Stream {
    pub fn width_in_mbs(&self) -> u32 {
        self.width.div_ceil(16)
    }

    pub fn height_in_mbs(&self) -> u32 {
        self.height.div_ceil(16)
    }

    /// The SPS, id 0, as a NAL unit.
    pub fn sps(&self) -> Vec<u8> {
        let mut b = BitWriter::default();
        b.bits(8, self.profile.idc() as u32);
        // Constrained baseline sets constraint_set1; the rest set none.
        b.bits(8, if self.profile == Profile::ConstrainedBaseline { 0x40 } else { 0 });
        b.bits(8, self.level as u32);
        b.ue(0);
        if self.profile == Profile::High {
            b.ue(1); // 4:2:0
            b.ue(0);
            b.ue(0);
            b.flag(false); // no transform bypass
            b.flag(false); // no scaling lists
        }
        b.ue(LOG2_MAX_FRAME_NUM - 4);
        b.ue(0); // POC type 0
        b.ue(LOG2_MAX_POC_LSB - 4);
        b.ue(1); // one reference
        b.flag(false); // no frame_num gaps
        b.ue(self.width_in_mbs() - 1);
        b.ue(self.height_in_mbs() - 1);
        b.flag(true); // frames only
        b.flag(true); // direct 8x8 inference
        let (right, bottom) = (self.width_in_mbs() * 16 - self.width, self.height_in_mbs() * 16 - self.height);
        b.flag(right > 0 || bottom > 0);
        if right > 0 || bottom > 0 {
            // In chroma units of two luma samples.
            b.ue(0);
            b.ue(right / 2);
            b.ue(0);
            b.ue(bottom / 2);
        }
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
        b.flag(true); // timing
        b.bits(32, 1);
        b.bits(32, self.fps * 2);
        b.flag(true); // fixed frame rate
        b.flag(false); // NAL HRD
        b.flag(false); // VCL HRD
        b.flag(false); // pic_struct
        b.flag(true); // bitstream restriction
        b.flag(true); // motion vectors over picture edges
        b.ue(2); // max_bytes_per_pic_denom
        b.ue(1); // max_bits_per_mb_denom
        b.ue(15);
        b.ue(15);
        b.ue(0); // no reordering
        b.ue(1); // one frame held
        nal(0x67, &b.trailing())
    }

    /// The PPS, id 0, as a NAL unit.
    pub fn pps(&self) -> Vec<u8> {
        let mut b = BitWriter::default();
        b.ue(0);
        b.ue(0);
        b.flag(self.profile.cabac());
        b.flag(false); // bottom field POC
        b.ue(0); // one slice group
        b.ue(0); // one L0 reference
        b.ue(0);
        b.flag(false); // weighted prediction
        b.bits(2, 0);
        b.se(self.init_qp - 26);
        b.se(0);
        b.se(0); // chroma QP offset
        b.flag(true); // deblocking control
        b.flag(false); // constrained intra
        b.flag(false); // redundant_pic_cnt
        if self.profile == Profile::High {
            b.flag(true); // 8x8 transform
            b.flag(false); // no scaling lists
            b.se(0);
        }
        nal(0x68, &b.trailing())
    }
}

/// The lowest level that takes `width` x `height` at `fps` and `kbps`.
pub(crate) fn level(width: u32, height: u32, fps: u32, kbps: u32, high: bool) -> u8 {
    // Level, macroblocks a second, macroblocks a frame, kbit/s for Main.
    const LEVELS: [(u8, u64, u64, u64); 12] = [
        (30, 40_500, 1_620, 10_000),
        (31, 108_000, 3_600, 14_000),
        (32, 216_000, 5_120, 20_000),
        (40, 245_760, 8_192, 20_000),
        (41, 245_760, 8_192, 50_000),
        (42, 522_240, 8_704, 50_000),
        (50, 589_824, 22_080, 135_000),
        (51, 983_040, 36_864, 240_000),
        (52, 2_073_600, 36_864, 240_000),
        (60, 4_177_920, 139_264, 240_000),
        (61, 8_355_840, 139_264, 480_000),
        (62, 16_711_680, 139_264, 800_000),
    ];
    let frame = width.div_ceil(16) as u64 * height.div_ceil(16) as u64;
    let second = frame * fps as u64;
    // High allows a quarter more.
    let kbps = if high { kbps as u64 * 4 / 5 } else { kbps as u64 };
    LEVELS.iter().find(|l| frame <= l.2 && second <= l.1 && kbps <= l.3).map_or(62, |l| l.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitstream::Bits;

    #[test]
    fn writes_exp_golomb_codes_the_reader_reads() {
        let mut b = BitWriter::default();
        for v in [0, 1, 2, 7, 255, 70_000] {
            b.ue(v);
        }
        for v in [0, 1, -1, 5, -26] {
            b.se(v);
        }
        b.bits(5, 0b10110);
        let data = b.trailing();
        let r = &mut Bits::new(&data);
        for v in [0, 1, 2, 7, 255, 70_000] {
            assert_eq!(r.ue(), Some(v));
        }
        for v in [0, 1, -1, 5, -26] {
            assert_eq!(r.se(), Some(v));
        }
        assert_eq!(r.bits(5), Some(0b10110));
        assert_eq!(r.bit(), Some(1));
    }

    #[test]
    fn escapes_start_codes() {
        assert_eq!(nal(0x67, &[0, 0, 1, 0, 0, 0, 5]), [0, 0, 0, 1, 0x67, 0, 0, 3, 1, 0, 0, 3, 0, 5]);
    }

    #[test]
    fn parameter_sets_read_back() {
        for profile in [Profile::ConstrainedBaseline, Profile::Main, Profile::High] {
            let stream = Stream { profile, level: 42, width: 1918, height: 1080, fps: 60, init_qp: 30 };
            let sps = stream.sps();
            let (id, parsed) = crate::h264::sps(&sps[4..]).expect("SPS");
            assert_eq!(id, 0);
            assert_eq!(sps[5], profile.idc());
            assert_eq!(parsed.level, 42);
            assert_eq!((parsed.width_in_mbs, parsed.height_in_mbs), (120, 68));
            assert_eq!(parsed.crop, [0, 2, 0, 8]);
            assert_eq!((parsed.log2_max_frame_num, parsed.poc_type, parsed.log2_max_poc_lsb), (8, 0, 8));
            assert_eq!(parsed.max_num_ref_frames, 1);
            assert!(parsed.frame_mbs_only && !parsed.full_range);
            assert_eq!((parsed.primaries, parsed.transfer, parsed.matrix), (1, 1, 1));
            assert_eq!((parsed.max_num_reorder, parsed.max_dec_frame_buffering), (Some(0), Some(1)));
            let pps = stream.pps();
            let (id, parsed) = crate::h264::pps(&pps[4..]).expect("PPS");
            assert_eq!((id, parsed.sps), (0, 0));
            assert_eq!(parsed.cabac, profile.cabac());
            assert_eq!(parsed.init_qp_minus26, 4);
            assert_eq!(parsed.transform_8x8, profile == Profile::High);
            assert!(parsed.deblocking_filter_control_present);
        }
    }

    #[test]
    fn picks_levels() {
        assert_eq!(level(1920, 1080, 30, 8_000, true), 40);
        assert_eq!(level(1920, 1080, 60, 20_000, true), 42);
        assert_eq!(level(2560, 1440, 60, 30_000, true), 51);
        assert_eq!(level(3840, 2160, 60, 50_000, true), 52);
    }
}
