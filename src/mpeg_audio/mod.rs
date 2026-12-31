//! MPEG audio decoder: MPEG-1, MPEG-2 and MPEG-2.5, Layers I, II and III
//! (ISO/IEC 11172-3 and 13818-3).

mod bits;
pub(crate) mod encode;
mod huffman;
mod layer12;
mod layer3;
mod synth;
mod tables;

use std::fmt;

use synth::Synth;
use tables::{BITRATES, SAMPLE_RATES, tables};

/// Error returned by [`MpegAudioDecoder::decode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    /// The packet does not start with a valid frame header.
    InvalidHeader,
    /// The frame uses free format (bit rate index 0), which is not supported.
    FreeFormat,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::InvalidHeader => f.write_str("invalid MPEG audio frame header"),
            DecodeError::FreeFormat => f.write_str("free format MPEG audio is not supported"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// Parsed 4-byte frame header.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Header {
    /// MPEG-2 or MPEG-2.5 (lower sampling frequencies).
    pub(crate) lsf: bool,
    pub(crate) layer: u8,
    pub(crate) crc: bool,
    /// Kbit/s.
    pub(crate) bitrate: u32,
    pub(crate) sample_rate: u32,
    /// Index into the 9-entry sample rate tables.
    pub(crate) sr_index: usize,
    pub(crate) padding: bool,
    /// 0 stereo, 1 joint stereo, 2 dual channel, 3 mono.
    pub(crate) mode: u8,
    pub(crate) mode_ext: u8,
}

impl Header {
    pub(crate) fn parse(b: &[u8]) -> Result<Header, DecodeError> {
        let &[b0, b1, b2, b3, ..] = b else {
            return Err(DecodeError::InvalidHeader);
        };
        let h = u32::from_be_bytes([b0, b1, b2, b3]);
        if h >> 21 != 0x7ff {
            return Err(DecodeError::InvalidHeader);
        }
        let version = (h >> 19) & 3;
        let layer_bits = (h >> 17) & 3;
        let bitrate_index = ((h >> 12) & 15) as usize;
        let sr_bits = ((h >> 10) & 3) as usize;
        if version == 1 || layer_bits == 0 || bitrate_index == 15 || sr_bits == 3 {
            return Err(DecodeError::InvalidHeader);
        }
        if bitrate_index == 0 {
            return Err(DecodeError::FreeFormat);
        }
        let layer = (4 - layer_bits) as u8;
        let lsf = version != 3;
        let sr_index = sr_bits
            + match version {
                3 => 0,
                2 => 3,
                _ => 6,
            };
        Ok(Header {
            lsf,
            layer,
            crc: (h >> 16) & 1 == 0,
            bitrate: BITRATES[lsf as usize][layer as usize - 1][bitrate_index] as u32,
            sample_rate: SAMPLE_RATES[sr_index],
            sr_index,
            padding: (h >> 9) & 1 != 0,
            mode: ((h >> 6) & 3) as u8,
            mode_ext: ((h >> 4) & 3) as u8,
        })
    }

    pub(crate) fn channels(&self) -> usize {
        if self.mode == 3 { 1 } else { 2 }
    }

    /// Frame length in bytes, header included.
    pub(crate) fn frame_len(&self) -> usize {
        let br = self.bitrate as usize * 1000;
        let sr = self.sample_rate as usize;
        let pad = self.padding as usize;
        match self.layer {
            1 => (12 * br / sr + pad) * 4,
            3 if self.lsf => 72 * br / sr + pad,
            _ => 144 * br / sr + pad,
        }
    }

    /// Samples per channel in one frame.
    pub(crate) fn samples(&self) -> usize {
        match self.layer {
            1 => 384,
            3 if self.lsf => 576,
            _ => 1152,
        }
    }
}

/// Decoder for MPEG-1/2/2.5 audio, Layers I, II and III.
///
/// Feed it whole frames in stream order. Output is interleaved `f32` with a
/// nominal range of -1..1; the decoder delay of the synthesis filters is not
/// removed.
pub struct MpegAudioDecoder {
    synth: [Synth; 2],
    layer3: layer3::Layer3,
    format: Option<(u32, u16)>,
}

impl Default for MpegAudioDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl MpegAudioDecoder {
    /// Creates a decoder.
    pub fn new() -> Self {
        let _ = tables();
        Self { synth: [Synth::new(), Synth::new()], layer3: layer3::Layer3::new(), format: None }
    }

    /// Decodes a packet holding one or more whole frames, each with its
    /// 4-byte header (and CRC when present), as a demuxer gives them.
    /// Returns interleaved f32 samples in -1..1; the channel count and rate
    /// of the last frame are in `format()`.
    ///
    /// Each frame gives its full number of samples: damaged content and
    /// Layer III frames whose reservoir data is missing (after a start or a
    /// reset) decode to silence, or to noise when the damage is not
    /// detectable. Bytes after the last frame that do not form a header are
    /// ignored. Errors only come from the first header of the packet.
    pub fn decode(&mut self, packet: &[u8]) -> Result<Vec<f32>, DecodeError> {
        let mut out = Vec::new();
        let mut pos = 0;
        let mut frames = 0;
        while packet.len() - pos >= 4 {
            let header = match Header::parse(&packet[pos..]) {
                Ok(h) => h,
                Err(e) if frames == 0 => return Err(e),
                Err(_) => break,
            };
            let end = (pos + header.frame_len()).min(packet.len());
            let frame = &packet[pos..end];
            let nch = header.channels();
            let start = out.len();
            out.resize(start + header.samples() * nch, 0.0);
            let pcm = &mut out[start..];
            match header.layer {
                1 => layer12::decode_layer1(&header, frame, &mut self.synth, pcm),
                2 => layer12::decode_layer2(&header, frame, &mut self.synth, pcm),
                _ => self.layer3.decode_frame(&header, frame, &mut self.synth, pcm),
            }
            self.format = Some((header.sample_rate, nch as u16));
            frames += 1;
            pos = end;
        }
        if frames == 0 && !packet.is_empty() {
            return Err(DecodeError::InvalidHeader);
        }
        Ok(out)
    }

    /// Sample rate and channel count of the last decoded frame.
    pub fn format(&self) -> Option<(u32, u16)> {
        self.format
    }

    /// Forgets the bit reservoir and the overlap and synthesis state, for a seek.
    pub fn reset(&mut self) {
        for s in &mut self.synth {
            s.reset();
        }
        self.layer3.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_frame_lengths() {
        // MPEG-1 Layer III, 128 kbit/s, 44.1 kHz, no padding.
        let h = Header::parse(&[0xff, 0xfb, 0x90, 0x00]).unwrap();
        assert_eq!((h.layer, h.bitrate, h.sample_rate, h.frame_len()), (3, 128, 44100, 417));
        // MPEG-2 Layer III, 64 kbit/s, 22.05 kHz, padding.
        let h = Header::parse(&[0xff, 0xf3, 0x82, 0x00]).unwrap();
        assert_eq!((h.lsf, h.bitrate, h.sample_rate, h.frame_len(), h.samples()), (true, 64, 22050, 209, 576));
        // MPEG-1 Layer II, 192 kbit/s, 48 kHz.
        let h = Header::parse(&[0xff, 0xfd, 0xa4, 0x00]).unwrap();
        assert_eq!((h.layer, h.bitrate, h.sample_rate, h.frame_len()), (2, 192, 48000, 576));
        // MPEG-1 Layer I, 384 kbit/s, 44.1 kHz.
        let h = Header::parse(&[0xff, 0xff, 0xc0, 0x00]).unwrap();
        assert_eq!((h.layer, h.bitrate, h.frame_len(), h.samples()), (1, 384, 416, 384));
        // MPEG-2.5 Layer III, 8 kHz.
        let h = Header::parse(&[0xff, 0xe3, 0x18, 0xc0]).unwrap();
        assert_eq!((h.sample_rate, h.channels()), (8000, 1));
        assert_eq!(Header::parse(&[0xff, 0xfb, 0x00, 0x00]).unwrap_err(), DecodeError::FreeFormat);
        assert!(Header::parse(&[0xff, 0xfb, 0xf0, 0x00]).is_err());
        assert!(Header::parse(&[0xff, 0xeb, 0x90, 0x00]).is_err());
    }
}
