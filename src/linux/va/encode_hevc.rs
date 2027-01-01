//! HEVC Main and Main 10 on the GPU through VA-API. The VPS, SPS, PPS and
//! slice headers go to the driver packed where it takes them (some write
//! their own instead); block sizes and tools follow what the driver says
//! it has.

use super::super::va_ffi::*;
use super::encode::{Rc, Session};
use super::{libraries, Display};
use crate::codec::RateControl;
use crate::error::{Error, Result};
use crate::hevc_write::{self, Stream};
use crate::mux::Packet;

/// An HEVC encoder on a VA-API device.
pub(crate) struct VaHevc {
    pub(super) s: Session,
    stream: Stream,
    keyint: u32,
    rc: Rc,
    buffer_ms: u32,
    /// The packed headers the driver takes.
    packed: u32,
    /// Frames since the last IDR.
    index: u32,
    /// Which reconstructed surface this frame writes, 1 or 2.
    current: usize,
}

impl VaHevc {
    /// Opens the first render node that encodes HEVC at this depth with
    /// this rate control.
    pub fn open(
        width: u32,
        height: u32,
        fps: u32,
        keyint: u32,
        (rate, buffer_ms): (RateControl, u32),
        ten_bit: bool,
    ) -> Result<Self> {
        let rc = Rc::new(rate, 51)?;
        Display::first(&libraries()?, |va| {
            let mut this = Self {
                s: Session::new(va, (width, height), ten_bit),
                stream: Stream::new(width, height, fps, ten_bit),
                keyint: keyint.max(1),
                rc,
                buffer_ms,
                packed: 0,
                index: 0,
                current: 1,
            };
            this.configure()?;
            Ok(this)
        })
    }

    fn configure(&mut self) -> Result<()> {
        let profile = if self.s.ten_bit { VA_PROFILE_HEVC_MAIN10 } else { VA_PROFILE_HEVC_MAIN };
        let found = self.s.find(&[profile]).ok_or_else(|| {
            let what = if self.s.ten_bit { "HEVC Main 10" } else { "HEVC" };
            Error::Unsupported(format!("the GPU's VA-API driver doesn't encode {what}"))
        })?;
        let [formats, modes, packed, features, blocks] = self.s.attributes(
            found,
            [
                VA_CONFIG_ATTRIB_RT_FORMAT,
                VA_CONFIG_ATTRIB_RATE_CONTROL,
                VA_CONFIG_ATTRIB_ENC_PACKED_HEADERS,
                VA_CONFIG_ATTRIB_ENC_HEVC_FEATURES,
                VA_CONFIG_ATTRIB_ENC_HEVC_BLOCK_SIZES,
            ],
        )?;
        let wanted = VA_ENC_PACKED_HEADER_SEQUENCE | VA_ENC_PACKED_HEADER_PICTURE | VA_ENC_PACKED_HEADER_SLICE;
        let packed = self.s.abilities(formats, modes, packed, self.rc, wanted)?;
        // Parameter sets without slice headers, or all of them.
        let sets = VA_ENC_PACKED_HEADER_SEQUENCE | VA_ENC_PACKED_HEADER_PICTURE;
        self.packed = if packed & sets == sets { packed } else { 0 };
        tools(&mut self.stream, features, blocks, matches!(self.rc, Rc::Cqp { .. }));

        let s = &mut self.stream;
        s.level = hevc_write::level(s.width, s.height, s.fps, self.rc.peak_kbps());
        if let Rc::Cqp { qp } = self.rc {
            s.init_qp = qp as i32;
        }
        let size = (s.coded_width(), s.coded_height());
        self.s.create(found, self.rc, self.packed, size)?;
        self.s.set_name("HEVC", found.1);
        Ok(())
    }

    fn picture(&self, slot: usize, poc: u32, flags: u32) -> VAPictureHEVC {
        let picture_id = self.s.surfaces[slot];
        VAPictureHEVC { picture_id, pic_order_cnt: poc as i32, flags, va_reserved: [0; VA_PADDING_LOW] }
    }

    /// The buffers an IDR frame starts with: the sequence, rate control and
    /// the packed VPS and SPS.
    fn sequence(&self, buffers: &mut Vec<VABufferID>) -> Result<()> {
        let s = &self.stream;
        let mut seq = zeroed::<VAEncSequenceParameterBufferHEVC>();
        seq.general_profile_idc = s.profile_idc();
        seq.general_level_idc = s.level;
        seq.intra_period = self.keyint;
        seq.intra_idr_period = self.keyint;
        seq.ip_period = 1;
        seq.bits_per_second = self.rc.bps();
        seq.pic_width_in_luma_samples = s.coded_width() as u16;
        seq.pic_height_in_luma_samples = s.coded_height() as u16;
        let depth = if s.ten_bit { 2 } else { 0 };
        // 4:2:0, the bit depths, the tools, low delay.
        seq.seq_fields = 1
            | depth << 3
            | depth << 6
            | (s.strong_intra_smoothing as u32) << 10
            | (s.amp as u32) << 11
            | (s.sao as u32) << 12
            | (s.temporal_mvp as u32) << 15
            | 1 << 16;
        seq.log2_min_luma_coding_block_size_minus3 = (s.log2_min_cb - 3) as u8;
        seq.log2_diff_max_min_luma_coding_block_size = (s.log2_ctb - s.log2_min_cb) as u8;
        seq.log2_min_transform_block_size_minus2 = (s.log2_min_tb - 2) as u8;
        seq.log2_diff_max_min_transform_block_size = (s.log2_max_tb - s.log2_min_tb) as u8;
        seq.max_transform_hierarchy_depth_inter = s.depth_inter as u8;
        seq.max_transform_hierarchy_depth_intra = s.depth_intra as u8;
        seq.vui_parameters_present_flag = 1;
        seq.vui_fields = 1 << 3; // timing
        seq.vui_num_units_in_tick = 1;
        seq.vui_time_scale = s.fps;
        buffers.push(self.s.parameter(VA_ENC_SEQUENCE_PARAMETER_BUFFER, &seq)?);
        self.s.rate(buffers, self.rc, s.fps, self.buffer_ms)?;
        if self.packed != 0 {
            for nal in [s.vps(), s.sps()] {
                self.s.packed(buffers, VA_ENC_PACKED_HEADER_TYPE_SEQUENCE, &nal, nal.len() as u32 * 8, true)?;
            }
            let pps = s.pps();
            self.s.packed(buffers, VA_ENC_PACKED_HEADER_TYPE_PICTURE, &pps, pps.len() as u32 * 8, true)?;
        }
        Ok(())
    }

    /// Encodes one NV12 frame and adds it to `out`.
    ///
    /// # Safety
    /// `y` and `uv` point to the frame's planes, readable for the call.
    pub unsafe fn encode(
        &mut self,
        y: *const u8,
        y_stride: usize,
        uv: *const u8,
        uv_stride: usize,
        pts: i64,
        out: &mut Vec<Packet>,
    ) -> Result<()> {
        // SAFETY: The caller's promise.
        unsafe { self.s.upload(y, y_stride, uv, uv_stride)? };
        let idr = self.index.is_multiple_of(self.keyint);
        if idr {
            self.index = 0;
        }
        let poc = self.index;
        let s = &self.stream;
        let reference = (!idr).then(|| self.picture(3 - self.current, poc - 1, VA_PICTURE_HEVC_RPS_ST_CURR_BEFORE));
        let mut data = self.s.frame(|buffers| {
            if idr {
                self.sequence(buffers)?;
            }
            let mut pic = zeroed::<VAEncPictureParameterBufferHEVC>();
            pic.decoded_curr_pic = self.picture(self.current, poc, 0);
            pic.reference_frames = [VAPictureHEVC::INVALID; 15];
            if let Some(reference) = reference {
                pic.reference_frames[0] = reference;
            }
            pic.coded_buf = self.s.coded;
            pic.collocated_ref_pic_index = if !idr && s.temporal_mvp { 0 } else { 0xff };
            pic.pic_init_qp = s.init_qp as u8;
            pic.nal_unit_type = if idr { hevc_write::IDR_W_RADL } else { hevc_write::TRAIL_R };
            // IDR, I or P, a reference, then the PPS's tools.
            pic.pic_fields = idr as u32
                | (if idr { 1 } else { 2 }) << 1
                | 1 << 4
                | (s.sign_data_hiding as u32) << 6
                | (s.transform_skip as u32) << 8
                | (s.cu_qp_delta as u32) << 9;
            buffers.push(self.s.parameter(VA_ENC_PICTURE_PARAMETER_BUFFER, &pic)?);

            let mut slice = zeroed::<VAEncSliceParameterBufferHEVC>();
            slice.num_ctu_in_slice = s.ctbs();
            slice.slice_type = if idr { 2 } else { 1 };
            slice.ref_pic_list0 = [VAPictureHEVC::INVALID; 15];
            slice.ref_pic_list1 = [VAPictureHEVC::INVALID; 15];
            if let Some(reference) = reference {
                slice.ref_pic_list0[0] = reference;
            }
            slice.max_num_merge_cand = 5;
            // The last slice, temporal MVP, SAO, collocated from L0.
            slice.slice_fields = 1
                | ((!idr && s.temporal_mvp) as u32) << 4
                | (s.sao as u32) << 5
                | (s.sao as u32) << 6
                | 1 << 13;
            buffers.push(self.s.parameter(VA_ENC_SLICE_PARAMETER_BUFFER, &slice)?);
            if self.packed & VA_ENC_PACKED_HEADER_SLICE != 0 {
                let header = s.slice_header(idr, poc, 0);
                self.s.packed(buffers, VA_ENC_PACKED_HEADER_TYPE_SLICE, &header, header.len() as u32 * 8, true)?;
            }
            Ok(())
        })?;
        // Our parameter sets in front of an IDR when the driver wrote none.
        let sps = |nal: &[u8]| crate::hevc::nal_type(nal) == crate::hevc::SPS;
        if idr && !crate::bitstream::nal_units(&data).any(sps) {
            data = [s.vps(), s.sps(), s.pps(), data].concat();
        }
        out.push(Packet { pts, dts: pts, key: idr, data });
        self.index += 1;
        self.current = 3 - self.current;
        Ok(())
    }
}

/// Block sizes and tools from the driver's `VAConfigAttribEncHEVCBlockSizes`
/// and `VAConfigAttribEncHEVCFeatures`, each 2-bit fields; without them the
/// stream's defaults stay. Tools a driver only may use are on when they
/// help and cost nothing to support; required ones are always on.
fn tools(s: &mut Stream, features: u32, blocks: u32, cqp: bool) {
    if blocks != VA_ATTRIB_NOT_SUPPORTED {
        let field = |i: u32| blocks >> (2 * i) & 3;
        s.log2_ctb = field(0) + 3;
        s.log2_min_cb = (field(2) + 3).min(s.log2_ctb);
        s.log2_max_tb = (field(3) + 2).min(s.log2_ctb).min(5);
        s.log2_min_tb = (field(4) + 2).min(s.log2_max_tb).min(s.log2_min_cb - 1);
        let room = s.log2_ctb - s.log2_min_tb;
        s.depth_inter = field(5).min(room);
        s.depth_intra = field(7).min(room);
    }
    if features != VA_ATTRIB_NOT_SUPPORTED {
        let field = |i: u32| features >> (2 * i) & 3;
        let on = |i: u32| field(i) != 0;
        let required = |i: u32| field(i) == VA_FEATURE_REQUIRED;
        s.amp = on(2);
        s.sao = on(3);
        s.temporal_mvp = on(5);
        s.strong_intra_smoothing = required(6);
        s.sign_data_hiding = required(8);
        s.transform_skip = required(10);
        s.cu_qp_delta = required(11) || (!cqp && on(11));
    } else {
        s.cu_qp_delta = !cqp;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_drivers_block_sizes_and_tools() {
        let mut s = Stream::new(1920, 1080, 30, false);
        // 64x64 CTBs, 8x8 coding blocks, 4x4 to 32x32 transforms, depth 2;
        // AMP and SAO, temporal MVP required, no CU QP deltas.
        let blocks = 3 | 3 << 6 | 2 << 10 | 2 << 14;
        let features = 1 << 4 | 1 << 6 | 2 << 10;
        tools(&mut s, features, blocks, false);
        assert_eq!((s.log2_ctb, s.log2_min_cb, s.log2_min_tb, s.log2_max_tb), (6, 3, 2, 5));
        assert_eq!((s.depth_inter, s.depth_intra), (2, 2));
        assert!(s.amp && s.sao && s.temporal_mvp && !s.cu_qp_delta && !s.transform_skip);
        assert_eq!(s.ctbs(), 30 * 17);

        let mut s = Stream::new(1920, 1080, 30, false);
        tools(&mut s, VA_ATTRIB_NOT_SUPPORTED, VA_ATTRIB_NOT_SUPPORTED, true);
        assert_eq!((s.log2_ctb, s.log2_min_cb, s.ctbs()), (5, 3, 60 * 34));
        assert!(!s.cu_qp_delta);
    }
}
