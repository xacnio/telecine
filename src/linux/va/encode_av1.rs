//! AV1 (Main, 8 and 10-bit) on the GPU through VA-API. The sequence and
//! frame header OBUs go to the driver packed; it writes the tile group and,
//! with a rate control, rewrites the quantizer, loop filter and CDEF fields
//! of the frame header where its offsets say. Some drivers write headers of
//! their own instead, which then stand.

use super::super::va_ffi::*;
use super::encode::{Rc, Session};
use super::{libraries, Display};
use crate::av1_write::{self, Frame, Sequence};
use crate::codec::RateControl;
use crate::error::{Error, Result};
use crate::mux::Packet;

const OBU_TEMPORAL_DELIMITER: u8 = 2;
const PRIMARY_REF_NONE: u8 = 7;

/// An AV1 encoder on a VA-API device.
pub(crate) struct VaAv1 {
    pub(super) s: Session,
    seq: Sequence,
    fps: u32,
    keyint: u32,
    rc: Rc,
    buffer_ms: u32,
    packed: bool,
    /// Frames since the last key frame.
    index: u32,
    /// Which reconstructed surface this frame writes, 1 or 2.
    current: usize,
    /// The first sequence header OBU in the output.
    written: Option<Vec<u8>>,
}

impl VaAv1 {
    /// Opens the first render node that encodes AV1 at this depth with this
    /// rate control.
    pub fn open(
        width: u32,
        height: u32,
        fps: u32,
        keyint: u32,
        (rate, buffer_ms): (RateControl, u32),
        ten_bit: bool,
    ) -> Result<Self> {
        let rc = Rc::new(rate, 255)?;
        Display::first(&libraries()?, |va| {
            let seq = Sequence {
                width,
                height,
                ten_bit,
                level: av1_write::level(width, height, fps.max(1), rc.peak_kbps()),
                filter_intra: false,
                intra_edge_filter: false,
                cdef: true,
                tx_select: true,
                interpolation_filter: 0,
                tile_size_bytes: 4,
            };
            let mut this = Self {
                s: Session::new(va, (width, height), ten_bit),
                seq,
                fps: fps.max(1),
                keyint: keyint.max(1),
                rc,
                buffer_ms,
                packed: false,
                index: 0,
                current: 1,
                written: None,
            };
            this.configure()?;
            Ok(this)
        })
    }

    fn configure(&mut self) -> Result<()> {
        let found = self
            .s
            .find(&[VA_PROFILE_AV1_PROFILE0])
            .ok_or_else(|| Error::Unsupported("the GPU's VA-API driver doesn't encode AV1".into()))?;
        let [formats, modes, packed, features, ext1, ext2] = self.s.attributes(
            found,
            [
                VA_CONFIG_ATTRIB_RT_FORMAT,
                VA_CONFIG_ATTRIB_RATE_CONTROL,
                VA_CONFIG_ATTRIB_ENC_PACKED_HEADERS,
                VA_CONFIG_ATTRIB_ENC_AV1,
                VA_CONFIG_ATTRIB_ENC_AV1_EXT1,
                VA_CONFIG_ATTRIB_ENC_AV1_EXT2,
            ],
        )?;
        let wanted = VA_ENC_PACKED_HEADER_SEQUENCE | VA_ENC_PACKED_HEADER_PICTURE;
        self.packed = self.s.abilities(formats, modes, packed, self.rc, wanted)? == wanted;
        tools(&mut self.seq, features, ext1, ext2);
        let size = (self.seq.width.next_multiple_of(2), self.seq.height.next_multiple_of(2));
        self.s.create(found, self.rc, if self.packed { wanted } else { 0 }, size)?;
        self.s.set_name("AV1", found.1);
        Ok(())
    }

    /// This frame's quantizer, loop filter and CDEF: the constant quantizer,
    /// or a middle one for a rate control to change.
    fn frame(&self, key: bool) -> Frame {
        let q = match self.rc {
            Rc::Cqp { qp } => qp,
            _ => 128,
        };
        let level = (q / 8).min(63);
        let strength = (q / 32).min(15);
        Frame {
            key,
            order_hint: self.index as u8,
            base_q: q,
            filter_level: [level, level, level / 2, level / 2],
            cdef_damping_minus3: (q >> 6).min(3),
            cdef_y: strength << 2 | (strength > 0) as u8,
            cdef_uv: (strength / 2) << 2,
        }
    }

    fn sequence(&self, buffers: &mut Vec<VABufferID>) -> Result<()> {
        let s = &self.seq;
        let mut seq = zeroed::<VAEncSequenceParameterBufferAV1>();
        seq.seq_level_idx = s.level;
        seq.intra_period = self.keyint;
        seq.ip_period = 1;
        seq.bits_per_second = self.rc.bps();
        // The tools, order hints, CDEF, the bit depth, 4:2:0.
        seq.seq_fields = (s.filter_intra as u32) << 2
            | (s.intra_edge_filter as u32) << 3
            | 1 << 8
            | (s.cdef as u32) << 12
            | (if s.ten_bit { 2 } else { 0 }) << 14
            | 1 << 17
            | 1 << 18;
        seq.order_hint_bits_minus_1 = 7;
        buffers.push(self.s.parameter(VA_ENC_SEQUENCE_PARAMETER_BUFFER, &seq)?);
        self.s.rate(buffers, self.rc, self.fps, self.buffer_ms)?;
        if self.packed {
            let header = s.header();
            self.s.packed(buffers, VA_ENC_PACKED_HEADER_TYPE_SEQUENCE, &header, header.len() as u32 * 8, false)?;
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
        let key = self.index.is_multiple_of(self.keyint);
        if key {
            self.index = 0;
        }
        let frame = self.frame(key);
        let header = self.seq.frame_header(&frame);
        let tiles = self.seq.tiles();
        let cqp = matches!(self.rc, Rc::Cqp { .. });
        let mut data = self.s.frame(|buffers| {
            if key {
                self.sequence(buffers)?;
            }
            let mut pic = zeroed::<VAEncPictureParameterBufferAV1>();
            pic.frame_width_minus_1 = (self.seq.width - 1) as u16;
            pic.frame_height_minus_1 = (self.seq.height - 1) as u16;
            pic.reconstructed_frame = self.s.surfaces[self.current];
            pic.coded_buf = self.s.coded;
            // Every slot holds the frame before.
            let previous = if key { VA_INVALID_ID } else { self.s.surfaces[3 - self.current] };
            pic.reference_frames = [previous; 8];
            pic.primary_ref_frame = if key { PRIMARY_REF_NONE } else { 0 };
            pic.order_hint = frame.order_hint;
            pic.refresh_frame_flags = 0xff;
            if !key {
                pic.ref_frame_ctrl_l0 = 1; // LAST
            }
            // The frame type, error resilient for a key frame, then the tools.
            pic.picture_flags = (!key) as u32 | (key as u32) << 2;
            pic.filter_level = [frame.filter_level[0], frame.filter_level[1]];
            pic.filter_level_u = frame.filter_level[2];
            pic.filter_level_v = frame.filter_level[3];
            pic.interpolation_filter = self.seq.interpolation_filter;
            pic.ref_deltas = [1, 0, 0, 0, -1, 0, -1, -1];
            pic.base_qindex = frame.base_q;
            pic.min_base_qindex = 1;
            pic.max_base_qindex = 255;
            pic.mode_control_flags = (if self.seq.tx_select { 2 } else { 1 }) << 7;
            pic.tile_cols = tiles.widths.len() as u8;
            pic.tile_rows = tiles.heights.len() as u8;
            for (to, from) in pic.width_in_sbs_minus_1.iter_mut().zip(&tiles.widths) {
                *to = (from - 1) as u16;
            }
            for (to, from) in pic.height_in_sbs_minus_1.iter_mut().zip(&tiles.heights) {
                *to = (from - 1) as u16;
            }
            pic.cdef_damping_minus_3 = frame.cdef_damping_minus3;
            pic.cdef_y_strengths[0] = frame.cdef_y;
            pic.cdef_uv_strengths[0] = frame.cdef_uv;
            for wm in &mut pic.wm {
                wm.wmmat = [0, 0, 1 << 16, 0, 0, 1 << 16, 0, 0];
            }
            // Where a rate control rewrites the header.
            if !cqp {
                pic.bit_offset_qindex = header.qindex;
                pic.bit_offset_loopfilter_params = header.loop_filter;
                pic.bit_offset_cdef_params = header.cdef;
                pic.size_in_bits_cdef_params = header.cdef_bits;
                pic.byte_offset_frame_hdr_obu_size = 1;
                pic.size_in_bits_frame_hdr_obu = header.bits;
            }
            pic.tile_group_obu_hdr_info = 1 << 1; // with a size field
            buffers.push(self.s.parameter(VA_ENC_PICTURE_PARAMETER_BUFFER, &pic)?);
            if self.packed {
                self.s.packed(buffers, VA_ENC_PACKED_HEADER_TYPE_PICTURE, &header.data, header.bits, false)?;
            }
            let group = VAEncTileGroupBufferAV1 {
                tg_start: 0,
                tg_end: (tiles.widths.len() * tiles.heights.len() - 1) as u8,
                va_reserved: [0; VA_PADDING_LOW],
            };
            buffers.push(self.s.parameter(VA_ENC_SLICE_PARAMETER_BUFFER, &group)?);
            Ok(())
        })?;
        data = temporal_unit(data, key.then(|| self.seq.header()), &mut self.written);
        out.push(Packet { pts, dts: pts, key, data });
        self.index += 1;
        self.current = 3 - self.current;
        Ok(())
    }
}

/// The driver's OBUs as a temporal unit, a temporal delimiter first. The
/// first sequence header in the output is the stream's: a driver may write
/// its own once and pass ours through later, so later ones are swapped for
/// it. A key frame without one gets it, or `ours` before any was written.
fn temporal_unit(data: Vec<u8>, ours: Option<Vec<u8>>, written: &mut Option<Vec<u8>>) -> Vec<u8> {
    let base = data.as_ptr() as usize;
    let mut out = Vec::with_capacity(data.len() + 32);
    let mut missing = ours.map(|ours| written.clone().unwrap_or(ours));
    let mut start = 0;
    for obu in crate::av1::obus(&data) {
        let end = obu.payload.as_ptr() as usize - base + obu.payload.len();
        if start == 0 && obu.kind != OBU_TEMPORAL_DELIMITER {
            out.extend([OBU_TEMPORAL_DELIMITER << 3 | 0x02, 0]);
        }
        if obu.kind == crate::av1::OBU_SEQUENCE_HEADER {
            out.extend_from_slice(written.get_or_insert_with(|| data[start..end].to_vec()));
            missing = None;
        } else {
            if obu.kind != OBU_TEMPORAL_DELIMITER {
                out.extend(missing.take().unwrap_or_default());
            }
            out.extend_from_slice(&data[start..end]);
        }
        start = end;
    }
    if start == 0 {
        out.extend([OBU_TEMPORAL_DELIMITER << 3 | 0x02, 0]);
    }
    out.extend(missing.unwrap_or_default());
    out.extend_from_slice(&data[start..]);
    out
}

/// Tools from the driver's `VAConfigAttribEncAV1` (2-bit fields),
/// `VAConfigAttribEncAV1Ext1` (the interpolation filters) and
/// `VAConfigAttribEncAV1Ext2` (tile size bytes, transform modes); without
/// them the sequence's defaults stay.
fn tools(s: &mut Sequence, features: u32, ext1: u32, ext2: u32) {
    if features != VA_ATTRIB_NOT_SUPPORTED {
        let field = |i: u32| features >> (2 * i) & 3;
        s.filter_intra = field(1) == VA_FEATURE_REQUIRED;
        s.intra_edge_filter = field(2) != 0;
    }
    if ext1 != VA_ATTRIB_NOT_SUPPORTED && ext1 & 0x1f != 0 {
        s.interpolation_filter = (ext1 & 0x1f).trailing_zeros() as u8;
    }
    if ext2 != VA_ATTRIB_NOT_SUPPORTED {
        s.tile_size_bytes = (ext2 & 3) as u8 + 1;
        let tx_modes = ext2 >> 4 & 7;
        if tx_modes != 0 {
            s.tx_select = tx_modes & 4 != 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn makes_temporal_units() {
        let ours = vec![0x0a, 1, 0];
        let theirs = [0x0a, 1, 9];
        let frame = vec![0x1a, 1, 7];
        let delimiter = [0x12, 0];
        let mut written = None;
        // A driver that writes no headers: ours goes in on key frames.
        let unit = temporal_unit(frame.clone(), Some(ours.clone()), &mut written);
        assert_eq!(unit, [&delimiter[..], &ours, &frame].concat());
        let unit = temporal_unit([&delimiter[..], &frame].concat(), None, &mut written);
        assert_eq!(unit, [&delimiter[..], &frame].concat());
        assert_eq!(written, None);
        // One that writes its own first and passes ours through later.
        let first = [&delimiter[..], &theirs, &frame].concat();
        assert_eq!(temporal_unit(first.clone(), Some(ours.clone()), &mut written), first);
        let later = [&delimiter[..], &ours, &frame].concat();
        assert_eq!(temporal_unit(later, Some(ours.clone()), &mut written), first);
        assert_eq!(temporal_unit(frame.clone(), Some(ours), &mut written), first);
    }

    #[test]
    fn follows_the_drivers_tools() {
        let mut s = Sequence {
            width: 64,
            height: 64,
            ten_bit: false,
            level: 0,
            filter_intra: false,
            intra_edge_filter: false,
            cdef: true,
            tx_select: true,
            interpolation_filter: 0,
            tile_size_bytes: 4,
        };
        // Intra edge filter; bilinear and switchable filters; 2-byte tile
        // sizes, the largest transforms only.
        tools(&mut s, 1 << 4, 0x18, 1 | 2 << 4);
        assert!(s.intra_edge_filter && !s.filter_intra);
        assert_eq!((s.interpolation_filter, s.tile_size_bytes, s.tx_select), (3, 2, false));
    }
}
