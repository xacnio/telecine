//! Audio encoders for macOS and Linux: AAC, MP3 and FLAC of this crate,
//! Opus with the vendored libopus. On macOS AAC goes to AudioToolbox first,
//! with this crate's encoder when it fails. Windows uses Media Foundation
//! (`encode::sound`), and this module for HE-AAC.

use crate::aac::encode::{self as aac, AacEncoder};
use crate::clock::HNS_PER_SEC;
use crate::codec::AudioCodec;
#[cfg(all(windows, feature = "opus"))]
use crate::encode::opus::OpusEncoder;
use crate::error::{Error, Result};
use crate::flac::encode::FlacEncoder;
use crate::mpeg_audio::encode::{self as mp3, Mp3Encoder};
use crate::mux::{AudioTrack, Packet};
#[cfg(all(not(windows), feature = "opus"))]
use crate::opus::OpusEncoder;

/// Opus packets are 20 ms.
#[cfg(feature = "opus")]
const OPUS_FRAME: usize = 960;

enum Backend {
    Aac(Box<AacEncoder>),
    #[cfg(target_os = "macos")]
    Toolbox(crate::macos::sound::AacEncoder),
    Mp3(Box<Mp3Encoder>),
    /// Samples wait for a whole block, at `scale` to the sample size.
    Flac { encoder: Box<FlacEncoder>, pcm: Vec<i32>, scale: f32 },
    #[cfg(feature = "opus")]
    Opus { encoder: OpusEncoder, pending: Vec<f32>, lookahead: u32 },
}

/// An encoder for one track, like Windows' `encode::sound::SoundEncoder`.
pub(crate) struct SoundEncoder {
    backend: Backend,
    pub codec: AudioCodec,
    pub sample_rate: u32,
    pub channels: u32,
    /// Bits per second; 0 for FLAC.
    pub bitrate: u32,
    /// Samples per packet.
    pub frame: u32,
    /// Samples the decoded audio starts late by.
    pub delay: u32,
    /// Time of the first input, 100 ns: packets are timed from it.
    start: Option<i64>,
    emitted: u64,
    /// Encoded frames, for the backends that hand out bytes.
    frames: Vec<Vec<u8>>,
}

/// Bits per sample of FLAC unless asked otherwise: the float sound loses nothing.
pub(crate) const FLAC_BITS: u32 = 24;

impl SoundEncoder {
    pub fn new(codec: AudioCodec, sample_rate: u32, channels: u32, bitrate_kbps: u32) -> Result<Self> {
        Self::with_bits(codec, sample_rate, channels, bitrate_kbps, FLAC_BITS)
    }

    /// The same with FLAC samples of `bits`, 16 or 24; other codecs ignore it.
    pub fn with_bits(codec: AudioCodec, sample_rate: u32, channels: u32, bitrate_kbps: u32, bits: u32) -> Result<Self> {
        let unsupported = |why: &str| Error::Unsupported(format!("{codec:?} at {sample_rate} Hz, {channels} channels: {why}"));
        let flac_bits = bits;
        let bits = bitrate_kbps * 1000;
        let (backend, bitrate, frame, delay) = match codec {
            AudioCodec::Aac => {
                #[cfg(target_os = "macos")]
                if let Ok(toolbox) = crate::macos::sound::AacEncoder::new(sample_rate, channels, bitrate_kbps) {
                    let (bitrate, delay) = (toolbox.bitrate, toolbox.delay);
                    return Ok(Self::with(Backend::Toolbox(toolbox), codec, sample_rate, channels, bitrate, aac::FRAME as u32, delay));
                }
                let encoder = AacEncoder::new(sample_rate, channels, bits).map_err(unsupported)?;
                let bitrate = encoder.bitrate();
                (Backend::Aac(Box::new(encoder)), bitrate, aac::FRAME as u32, aac::DELAY)
            }
            // This crate's encoder on every system; the track is AAC all the same.
            AudioCodec::HeAac | AudioCodec::HeAacV2 => {
                let ps = codec == AudioCodec::HeAacV2;
                let encoder = AacEncoder::new_he(sample_rate, channels, bits, ps).map_err(unsupported)?;
                let (bitrate, frame, delay) = (encoder.bitrate(), encoder.frame_len(), encoder.delay());
                let backend = Backend::Aac(Box::new(encoder));
                return Ok(Self::with(backend, AudioCodec::Aac, sample_rate, channels, bitrate, frame, delay));
            }
            AudioCodec::Mp3 => {
                let encoder = Mp3Encoder::new(sample_rate, channels, bits).map_err(unsupported)?;
                let (bitrate, frame) = (encoder.bitrate(), encoder.frame_samples() as u32);
                (Backend::Mp3(Box::new(encoder)), bitrate, frame, mp3::DELAY)
            }
            AudioCodec::Flac => {
                let block = crate::flac::encode::BLOCK;
                let encoder = FlacEncoder::new(sample_rate, channels, flac_bits, block).map_err(unsupported)?;
                let scale = (1u32 << (flac_bits - 1)) as f32;
                (Backend::Flac { encoder: Box::new(encoder), pcm: Vec::new(), scale }, 0, block as u32, 0)
            }
            #[cfg(feature = "opus")]
            AudioCodec::Opus => {
                let encoder = OpusEncoder::new(sample_rate, channels, bits)?;
                let lookahead = encoder.lookahead();
                (Backend::Opus { encoder, pending: Vec::new(), lookahead }, bits, OPUS_FRAME as u32, lookahead)
            }
            #[cfg(not(feature = "opus"))]
            AudioCodec::Opus => return Err(Error::Unsupported("Opus needs the opus feature".into())),
            AudioCodec::Pcm => return Err(Error::Unsupported("nothing encodes PCM".into())),
            AudioCodec::Alac | AudioCodec::Vorbis | AudioCodec::Ac3 | AudioCodec::Eac3 | AudioCodec::Dts => {
                return Err(Error::Unsupported(format!("nothing encodes {codec:?}")));
            }
        };
        Ok(Self::with(backend, codec, sample_rate, channels, bitrate, frame, delay))
    }

    fn with(backend: Backend, codec: AudioCodec, sample_rate: u32, channels: u32, bitrate: u32, frame: u32, delay: u32) -> Self {
        Self { backend, codec, sample_rate, channels, bitrate, frame, delay, start: None, emitted: 0, frames: Vec::new() }
    }

    /// The decoder config: AAC's `AudioSpecificConfig`, Opus's `OpusHead`,
    /// FLAC's `STREAMINFO` body, nothing for MP3.
    pub fn config(&self) -> Vec<u8> {
        match &self.backend {
            Backend::Aac(encoder) => encoder.config().to_vec(),
            #[cfg(target_os = "macos")]
            Backend::Toolbox(encoder) => encoder.track("").config,
            Backend::Mp3(_) => Vec::new(),
            Backend::Flac { encoder, .. } => encoder.streaminfo().to_vec(),
            #[cfg(feature = "opus")]
            Backend::Opus { lookahead, .. } => {
                let mut head = b"OpusHead".to_vec();
                head.extend_from_slice(&[1, self.channels as u8]);
                head.extend_from_slice(&(*lookahead as u16).to_le_bytes());
                head.extend_from_slice(&self.sample_rate.to_le_bytes());
                // Output gain, channel mapping family 0.
                head.extend_from_slice(&[0, 0, 0]);
                head
            }
        }
    }

    /// The track the writer describes.
    pub fn track(&self, name: &str) -> AudioTrack {
        AudioTrack {
            name: name.to_string(),
            codec: self.codec,
            frame: self.frame,
            sample_rate: self.sample_rate,
            channels: self.channels,
            bitrate: self.bitrate,
            config: self.config(),
            delay: self.delay,
        }
    }

    /// Encodes interleaved samples in -1..1 starting at `pts` (100 ns) and
    /// appends finished packets.
    pub fn encode(&mut self, pcm: &[f32], pts: i64, out: &mut Vec<Packet>) -> Result<()> {
        if pcm.is_empty() {
            return Ok(());
        }
        self.start.get_or_insert(pts);
        match &mut self.backend {
            Backend::Aac(encoder) => encoder.encode(pcm, &mut self.frames),
            #[cfg(target_os = "macos")]
            Backend::Toolbox(encoder) => {
                let start = self.start.unwrap_or(0);
                let first = out.len();
                crate::session::SoundEncoder::encode(encoder, pcm, out)?;
                for packet in &mut out[first..] {
                    packet.pts += start;
                    packet.dts += start;
                }
                return Ok(());
            }
            Backend::Mp3(encoder) => encoder.encode(pcm, &mut self.frames),
            // Rounded without dither, as the other paths to integer samples.
            Backend::Flac { pcm: pending, scale, .. } => {
                let scale = *scale;
                pending.extend(pcm.iter().map(|&s| (s * scale).round().clamp(-scale, scale - 1.0) as i32));
            }
            #[cfg(feature = "opus")]
            Backend::Opus { pending, .. } => pending.extend(pcm.iter().map(|&s| s.clamp(-1.0, 1.0))),
        }
        self.run(false, out)
    }

    /// Encodes what's left: the last FLAC block is shorter, the last Opus
    /// frame is padded with silence, AAC and MP3 run until every sample is
    /// out after their delay.
    pub fn drain(&mut self, out: &mut Vec<Packet>) -> Result<()> {
        match &mut self.backend {
            Backend::Aac(encoder) => encoder.flush(&mut self.frames),
            #[cfg(target_os = "macos")]
            Backend::Toolbox(encoder) => {
                let start = self.start.unwrap_or(0);
                let first = out.len();
                crate::session::SoundEncoder::finish(encoder, out)?;
                for packet in &mut out[first..] {
                    packet.pts += start;
                    packet.dts += start;
                }
                return Ok(());
            }
            Backend::Mp3(encoder) => encoder.flush(&mut self.frames),
            _ => {}
        }
        self.run(true, out)
    }

    /// Codes whole blocks of what waits, all of it at the end, and hands
    /// out the frames as packets.
    fn run(&mut self, end: bool, out: &mut Vec<Packet>) -> Result<()> {
        let channels = self.channels as usize;
        match &mut self.backend {
            Backend::Flac { encoder, pcm, .. } => {
                let block = encoder.block() * channels;
                let mut used = 0;
                while pcm.len() - used >= block || (end && used < pcm.len()) {
                    let take = block.min(pcm.len() - used);
                    self.frames.push(encoder.frame(&pcm[used..used + take]));
                    used += take;
                }
                pcm.drain(..used);
            }
            #[cfg(feature = "opus")]
            Backend::Opus { encoder, pending, lookahead } => {
                // At the end, the encoder's lookahead it still holds too.
                let size = OPUS_FRAME * channels;
                if end && self.start.is_some() {
                    let more = *lookahead as usize * channels;
                    pending.resize((pending.len() + more).div_ceil(size) * size, 0.0);
                }
                let mut used = 0;
                while pending.len() - used >= size {
                    self.frames.push(encoder.encode(&pending[used..used + size])?);
                    used += size;
                }
                pending.drain(..used);
            }
            _ => {}
        }
        let start = self.start.unwrap_or(0);
        for data in self.frames.drain(..) {
            let pts = start + (self.emitted as i128 * self.frame as i128 * HNS_PER_SEC as i128 / self.sample_rate as i128) as i64;
            self.emitted += 1;
            out.push(Packet { pts, dts: pts, key: true, data });
        }
        Ok(())
    }
}

/// Recording takes interleaved stereo, timed from 0.
#[cfg(any(target_os = "macos", target_os = "linux"))]
impl crate::session::SoundEncoder for SoundEncoder {
    fn encode(&mut self, pcm: &[f32], out: &mut Vec<Packet>) -> Result<()> {
        Self::encode(self, pcm, 0, out)
    }

    fn finish(&mut self, out: &mut Vec<Packet>) -> Result<()> {
        self.drain(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode_audio::AudioDecoder;
    use crate::demuxer::{Track, TrackKind};
    use crate::test_signals::{snr, stereo};

    #[test]
    fn every_codec_plays_back() {
        let pcm = stereo("music", 48_000, 1.0);
        let mut codecs = vec![AudioCodec::Aac, AudioCodec::Mp3, AudioCodec::Flac];
        if cfg!(feature = "opus") {
            codecs.push(AudioCodec::Opus);
        }
        for codec in codecs {
            let mut encoder = SoundEncoder::new(codec, 48_000, 2, 192).unwrap();
            let mut packets = Vec::new();
            let mut fed = 0i64;
            for chunk in pcm.chunks(1000) {
                encoder.encode(chunk, 5_000_000 + fed * HNS_PER_SEC / 48_000, &mut packets).unwrap();
                fed += chunk.len() as i64 / 2;
            }
            encoder.drain(&mut packets).unwrap();
            assert_eq!(packets[0].pts, 5_000_000, "{codec:?}");
            assert!(packets.windows(2).all(|w| w[1].pts > w[0].pts), "{codec:?}");
            let track = Track {
                id: 0,
                kind: TrackKind::Audio { codec, sample_rate: 48_000, channels: 2 },
                config: encoder.config(),
                language: None,
                audio_start: None,
                audio_end: None,
            };
            let mut decoder = AudioDecoder::for_track(&track, None).unwrap();
            let mut decoded = Vec::new();
            for packet in &packets {
                decoder.decode(&packet.data, packet.pts).unwrap();
                while let Some(frame) = decoder.receive() {
                    decoded.extend_from_slice(&frame.samples);
                }
            }
            decoder.flush().unwrap();
            while let Some(frame) = decoder.receive() {
                decoded.extend_from_slice(&frame.samples);
            }
            // The decoder leaves out Layer III's own 529 and Opus's pre-skip.
            let delay = match codec {
                AudioCodec::Mp3 => encoder.delay as usize - 529,
                AudioCodec::Opus => 0,
                _ => encoder.delay as usize,
            };
            let quality = snr(&pcm, &decoded, delay, 2);
            // FLAC is exact to 24 bits.
            let least = if codec == AudioCodec::Flac { 130.0 } else { 15.0 };
            assert!(quality > least, "{codec:?}: {quality:.1} dB");
        }
    }

    /// FLAC keeps what the float sound holds at 24 bits, rounds it at 16.
    #[test]
    fn flac_at_16_and_24_bits() {
        let pcm = stereo("tone", 48_000, 0.5);
        for (bits, least, most) in [(16, 85.0, 100.0), (24, 135.0, 160.0)] {
            let mut encoder = SoundEncoder::with_bits(AudioCodec::Flac, 48_000, 2, 0, bits).unwrap();
            let mut packets = Vec::new();
            for (i, chunk) in pcm.chunks(960).enumerate() {
                encoder.encode(chunk, i as i64 * 480 * HNS_PER_SEC / 48_000, &mut packets).unwrap();
            }
            encoder.drain(&mut packets).unwrap();
            assert_eq!(crate::flac::StreamInfo::parse(&encoder.config()).unwrap().bits, bits);
            let track = Track {
                id: 0,
                kind: TrackKind::Audio { codec: AudioCodec::Flac, sample_rate: 48_000, channels: 2 },
                config: encoder.config(),
                language: None,
                audio_start: None,
                audio_end: None,
            };
            let mut decoder = AudioDecoder::for_track(&track, None).unwrap();
            let mut decoded = Vec::new();
            for packet in &packets {
                decoder.decode(&packet.data, packet.pts).unwrap();
                while let Some(frame) = decoder.receive() {
                    decoded.extend_from_slice(&frame.samples);
                }
            }
            assert_eq!(decoded.len(), pcm.len());
            let quality = snr(&pcm, &decoded, 0, 2);
            assert!((least..most).contains(&quality), "{bits} bits: {quality:.1} dB");
        }
    }

    #[test]
    fn he_aac_tracks() {
        let pcm = stereo("noise", 48_000, 1.0);
        for codec in [AudioCodec::HeAac, AudioCodec::HeAacV2] {
            let mut encoder = SoundEncoder::new(codec, 48_000, 2, 32).unwrap();
            // The track is AAC at the output rate, 2048 samples a frame.
            let track = encoder.track("");
            assert_eq!((track.codec, track.sample_rate, track.frame, track.delay), (AudioCodec::Aac, 48_000, 2048, 3585));
            assert!(crate::aac::sbr_config(&track.config));
            let mut packets = Vec::new();
            encoder.encode(&pcm, 0, &mut packets).unwrap();
            encoder.drain(&mut packets).unwrap();
            assert!(packets.windows(2).all(|w| (w[1].pts - w[0].pts - 2048 * HNS_PER_SEC / 48_000).abs() <= 1), "{codec:?}");
            // Every input sample is out after the delay.
            assert!(packets.len() * 2048 >= 48_000 + 3585, "{codec:?}: {} packets", packets.len());
        }
        assert!(SoundEncoder::new(AudioCodec::HeAacV2, 48_000, 1, 32).is_err());
        assert!(SoundEncoder::new(AudioCodec::HeAac, 24_000, 2, 32).is_err());
    }

    #[test]
    fn refuses_what_it_cannot_encode() {
        assert!(SoundEncoder::new(AudioCodec::Pcm, 48_000, 2, 192).is_err());
        assert!(SoundEncoder::new(AudioCodec::Mp3, 96_000, 2, 192).is_err());
        // AudioToolbox takes seven channels; the crate's own AAC encoder doesn't.
        if !cfg!(target_os = "macos") {
            assert!(SoundEncoder::new(AudioCodec::Aac, 48_000, 7, 192).is_err());
        }
        assert!(SoundEncoder::new(AudioCodec::Flac, 0, 2, 0).is_err());
    }
}
