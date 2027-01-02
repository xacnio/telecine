//! Audio encoders: AAC and MP3 with the encoders Windows ships, Opus with
//! the vendored libopus, HE-AAC and FLAC with this crate's encoders.

use std::mem::ManuallyDrop;

use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::{CoCreateInstance, CLSCTX_INPROC_SERVER};
use windows::core::GUID;

use crate::clock::HNS_PER_SEC;
#[cfg(feature = "opus")]
use crate::encode::opus::OpusEncoder;
use crate::encode::video::copy_out;
use crate::error::{Context, Error, Result};
use crate::mux::Packet;

pub use crate::codec::AudioCodec;

const MP3_ENCODER: GUID = GUID::from_u128(0x11103421_354c_4cca_a7a3_1aff9a5b6701);

/// Samples decoded MP3 starts late by, at any bitrate.
const MP3_DELAY: u32 = 1201;

/// AAC takes only these rates, in bytes per second.
const AAC_RATES: [u32; 4] = [12_000, 16_000, 20_000, 24_000];

/// Opus packets are 20 ms.
#[cfg(feature = "opus")]
const OPUS_FRAME: u32 = 960;

enum Backend {
    Mf { transform: IMFTransform, out_size: u32, provides: bool },
    #[cfg(feature = "opus")]
    Opus { encoder: OpusEncoder, pending: Vec<f32>, lookahead: u32 },
    /// The encoder of macOS and Linux, for what Windows has none of.
    Own(Box<crate::sound_encode::SoundEncoder>),
}

/// An encoder for one track.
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
    /// Time of the first input, 100 ns; packets are timed from it by count, as
    /// some encoders' own times wander.
    start: Option<i64>,
    emitted: u64,
}

impl SoundEncoder {
    pub fn new(codec: AudioCodec, sample_rate: u32, channels: u32, bitrate_kbps: u32) -> Result<Self> {
        Self::with_bits(codec, sample_rate, channels, bitrate_kbps, crate::sound_encode::FLAC_BITS)
    }

    /// The same with FLAC samples of `bits`, 16 or 24; other codecs ignore it.
    pub fn with_bits(codec: AudioCodec, sample_rate: u32, channels: u32, bitrate_kbps: u32, bits: u32) -> Result<Self> {
        let (clsid, subtype, frame) = match codec {
            AudioCodec::Aac => (AACMFTEncoder, MFAudioFormat_AAC, 1024),
            AudioCodec::HeAac | AudioCodec::HeAacV2 | AudioCodec::Flac => {
                let own =
                    crate::sound_encode::SoundEncoder::with_bits(codec, sample_rate, channels, bitrate_kbps, bits)?;
                return Ok(Self {
                    codec: own.codec,
                    sample_rate,
                    channels,
                    bitrate: own.bitrate,
                    frame: own.frame,
                    delay: own.delay,
                    backend: Backend::Own(Box::new(own)),
                    start: None,
                    emitted: 0,
                });
            }
            AudioCodec::Mp3 => (MP3_ENCODER, MFAudioFormat_MP3, 1152),
            #[cfg(feature = "opus")]
            AudioCodec::Opus => {
                let encoder = OpusEncoder::new(sample_rate, channels, bitrate_kbps * 1000)?;
                let lookahead = encoder.lookahead();
                return Ok(Self {
                    backend: Backend::Opus { encoder, pending: Vec::new(), lookahead },
                    codec,
                    sample_rate,
                    channels,
                    bitrate: bitrate_kbps * 1000,
                    frame: OPUS_FRAME,
                    delay: lookahead,
                    start: None,
                    emitted: 0,
                });
            }
            #[cfg(not(feature = "opus"))]
            AudioCodec::Opus => return Err(Error::Unsupported("Opus needs the opus feature".into())),
            AudioCodec::Pcm => return Err(Error::Unsupported("nothing encodes PCM".into())),
            AudioCodec::Alac | AudioCodec::Vorbis | AudioCodec::Ac3 | AudioCodec::Eac3 | AudioCodec::Dts => {
                return Err(Error::Unsupported(format!("nothing encodes {codec:?}")));
            }
        };
        crate::mf::startup()?;
        crate::mf::com_any();
        unsafe {
            let transform: IMFTransform =
                CoCreateInstance(&clsid, None, CLSCTX_INPROC_SERVER).context("Loading the audio encoder")?;

            let input = MFCreateMediaType()?;
            input.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)?;
            input.SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_PCM)?;
            input.SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, 16)?;
            input.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate)?;
            input.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, channels)?;
            input.SetUINT32(&MF_MT_AUDIO_BLOCK_ALIGNMENT, channels * 2)?;
            input.SetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND, sample_rate * channels * 2)?;
            input.SetUINT32(&MF_MT_ALL_SAMPLES_INDEPENDENT, 1)?;

            let bytes_per_sec = if codec == AudioCodec::Aac {
                *AAC_RATES.iter().min_by_key(|&&rate| (rate as i64 - bitrate_kbps as i64 * 125).abs()).unwrap()
            } else {
                bitrate_kbps * 125
            };
            let output = if codec == AudioCodec::Aac {
                transform.SetInputType(0, &input, 0).context("Setting the audio encoder's input")?;
                let output = MFCreateMediaType()?;
                output.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)?;
                output.SetGUID(&MF_MT_SUBTYPE, &subtype)?;
                output.SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, 16)?;
                output.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate)?;
                output.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, channels)?;
                output.SetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND, bytes_per_sec)?;
                // Raw AAC frames, no ADTS headers.
                output.SetUINT32(&MF_MT_AAC_PAYLOAD_TYPE, 0)?;
                output
            } else {
                // Some encoders offer output types only after the input is set,
                // others want the output first.
                let input_first = transform.SetInputType(0, &input, 0).is_ok();
                let mut best: Option<(i64, IMFMediaType)> = None;
                let mut index = 0;
                while let Ok(kind) = transform.GetOutputAvailableType(0, index) {
                    index += 1;
                    let fits = kind.GetGUID(&MF_MT_SUBTYPE).ok() == Some(subtype)
                        && kind.GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND).ok() == Some(sample_rate)
                        && kind.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS).ok() == Some(channels);
                    if !fits {
                        continue;
                    }
                    let rate = kind.GetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND).unwrap_or(0) as i64;
                    let miss = (rate - bytes_per_sec as i64).abs();
                    if best.as_ref().is_none_or(|(m, _)| miss < *m) {
                        best = Some((miss, kind));
                    }
                }
                let output = best.map(|(_, kind)| kind).ok_or(Error::Unsupported(format!(
                    "the {codec:?} encoder can't make {sample_rate} Hz, {channels} channels"
                )))?;
                if !input_first {
                    transform.SetOutputType(0, &output, 0).context("Setting the audio encoder's output")?;
                    transform.SetInputType(0, &input, 0).context("Setting the audio encoder's input")?;
                }
                output
            };
            if codec == AudioCodec::Aac || transform.GetOutputCurrentType(0).is_err() {
                transform.SetOutputType(0, &output, 0).context("Setting the audio encoder's output")?;
            }
            let bitrate = output.GetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND).unwrap_or(bytes_per_sec) * 8;
            let info = transform.GetOutputStreamInfo(0)?;
            let provides = info.dwFlags & MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 as u32 != 0;
            let _ = transform.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
            let _ = transform.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
            Ok(Self {
                backend: Backend::Mf { transform, out_size: info.cbSize.max(65536), provides },
                codec,
                sample_rate,
                channels,
                bitrate,
                frame,
                // Measured: the AAC encoder hides its delay, the MP3 one doesn't.
                delay: if codec == AudioCodec::Mp3 { MP3_DELAY } else { 0 },
                start: None,
                emitted: 0,
            })
        }
    }

    /// The decoder config: AAC's `AudioSpecificConfig`, Opus's `OpusHead`,
    /// FLAC's `STREAMINFO` body, nothing for MP3.
    pub fn config(&self) -> Vec<u8> {
        #[cfg(feature = "opus")]
        if let Backend::Opus { lookahead, .. } = &self.backend {
            let mut head = b"OpusHead".to_vec();
            head.extend_from_slice(&[1, self.channels as u8]);
            head.extend_from_slice(&(*lookahead as u16).to_le_bytes());
            head.extend_from_slice(&self.sample_rate.to_le_bytes());
            // Output gain, channel mapping family 0.
            head.extend_from_slice(&[0, 0, 0]);
            return head;
        }
        if let Backend::Own(own) = &self.backend {
            return own.config();
        }
        match self.codec {
            AudioCodec::Aac => {
                let index = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350]
                    .iter()
                    .position(|&rate| rate == self.sample_rate)
                    .unwrap_or(3) as u16;
                // AAC-LC is object type 2.
                let value = (2u16 << 11) | (index << 7) | ((self.channels as u16) << 3);
                value.to_be_bytes().to_vec()
            }
            _ => Vec::new(),
        }
    }

    /// Encodes interleaved samples in -1..1 starting at `pts` (100 ns) and
    /// appends finished packets. Media Foundation's encoders get them as
    /// 16-bit PCM.
    pub fn encode(&mut self, pcm: &[f32], pts: i64, out: &mut Vec<Packet>) -> Result<()> {
        if pcm.is_empty() {
            return Ok(());
        }
        self.start.get_or_insert(pts);
        if let Backend::Own(own) = &mut self.backend {
            return own.encode(pcm, pts, out);
        }
        #[cfg(feature = "opus")]
        if let Backend::Opus { encoder, pending, .. } = &mut self.backend {
            pending.extend(pcm.iter().map(|&s| s.clamp(-1.0, 1.0)));
            let size = (OPUS_FRAME * self.channels) as usize;
            let mut used = 0;
            while pending.len() - used >= size {
                let data = encoder.encode(&pending[used..used + size])?;
                used += size;
                let pts = self.start.unwrap_or(0) + self.emitted as i64 * OPUS_FRAME as i64 * HNS_PER_SEC / self.sample_rate as i64;
                self.emitted += 1;
                out.push(Packet { pts, dts: pts, key: true, data });
            }
            pending.drain(..used);
            return Ok(());
        }
        let transform = match &self.backend {
            Backend::Mf { transform, .. } => transform.clone(),
            _ => unreachable!(),
        };
        let bytes = (pcm.len() * 2) as u32;
        unsafe {
            let buffer = MFCreateMemoryBuffer(bytes)?;
            let mut data = std::ptr::null_mut();
            buffer.Lock(&mut data, None, None)?;
            let data = std::slice::from_raw_parts_mut(data, bytes as usize);
            for (to, &s) in data.as_chunks_mut::<2>().0.iter_mut().zip(pcm) {
                *to = ((s * 32768.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes();
            }
            buffer.Unlock()?;
            buffer.SetCurrentLength(bytes)?;
            let sample = MFCreateSample()?;
            sample.AddBuffer(&buffer)?;
            sample.SetSampleTime(pts)?;
            let frames = pcm.len() as i64 / self.channels as i64;
            sample.SetSampleDuration(frames * HNS_PER_SEC / self.sample_rate as i64)?;
            match transform.ProcessInput(0, &sample, 0) {
                Err(err) if err.code() == MF_E_NOTACCEPTING => {
                    self.pull(out)?;
                    transform.ProcessInput(0, &sample, 0).context("Encoding audio")?;
                }
                other => other.context("Encoding audio")?,
            }
        }
        self.pull(out)
    }

    /// Flushes the encoder's last packets.
    pub fn drain(&mut self, out: &mut Vec<Packet>) -> Result<()> {
        match &mut self.backend {
            Backend::Mf { transform, .. } => unsafe {
                let _ = transform.ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0);
                let _ = transform.ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0);
            },
            #[cfg(feature = "opus")]
            Backend::Opus { pending, lookahead, .. } => {
                // The rest and the encoder's lookahead, which it still holds,
                // padded with silence to whole frames.
                let size = (OPUS_FRAME * self.channels) as usize;
                if self.start.is_none() {
                    return Ok(());
                }
                let mut tail = std::mem::take(pending);
                tail.resize((tail.len() + (*lookahead * self.channels) as usize).div_ceil(size) * size, 0.0);
                let pts = self.start.unwrap_or(0) + self.emitted as i64 * OPUS_FRAME as i64 * HNS_PER_SEC / self.sample_rate as i64;
                return self.encode(&tail, pts, out);
            }
            Backend::Own(own) => return own.drain(out),
        }
        self.pull(out)
    }

    fn pull(&mut self, out: &mut Vec<Packet>) -> Result<()> {
        let (transform, out_size, provides) = match &self.backend {
            Backend::Mf { transform, out_size, provides } => (transform.clone(), *out_size, *provides),
            #[cfg(feature = "opus")]
            Backend::Opus { .. } => return Ok(()),
            Backend::Own(_) => return Ok(()),
        };
        loop {
            unsafe {
                let own = if provides {
                    None
                } else {
                    let sample = MFCreateSample()?;
                    sample.AddBuffer(&MFCreateMemoryBuffer(out_size)?)?;
                    Some(sample)
                };
                let mut buffers = [MFT_OUTPUT_DATA_BUFFER {
                    dwStreamID: 0,
                    pSample: ManuallyDrop::new(own),
                    dwStatus: 0,
                    pEvents: ManuallyDrop::new(None),
                }];
                let mut status = 0;
                let result = transform.ProcessOutput(0, &mut buffers, &mut status);
                let sample = ManuallyDrop::take(&mut buffers[0].pSample);
                ManuallyDrop::drop(&mut buffers[0].pEvents);
                match result {
                    Ok(()) => {}
                    Err(err) if err.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(()),
                    Err(err) => return Err(Error::Windows { context: "Reading encoded audio", source: err }),
                }
                let Some(sample) = sample else { continue };
                let data = copy_out(&sample)?;
                // The MP3 encoder's last output holds several frames: a packet each.
                let frames = match self.codec {
                    AudioCodec::Mp3 => crate::packet_recorder::split(self.codec, &data),
                    _ => vec![&data[..]],
                };
                for frame in frames.into_iter().filter(|f| !f.is_empty()) {
                    let start = self.start.unwrap_or(0);
                    let at = self.emitted as i128 * self.frame as i128 * HNS_PER_SEC as i128 / self.sample_rate as i128;
                    let pts = start + at as i64;
                    self.emitted += 1;
                    out.push(Packet { pts, dts: pts, key: true, data: frame.to_vec() });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(seconds: f64) -> Vec<f32> {
        (0..(48_000.0 * seconds) as usize)
            .flat_map(|i| {
                let s = ((i as f64 * 440.0 * std::f64::consts::TAU / 48_000.0).sin() * 0.25) as f32;
                [s, s]
            })
            .collect()
    }

    #[test]
    fn encoders_make_packets() {
        crate::mf::startup().unwrap();
        crate::mf::com_thread().unwrap();
        let mut codecs = vec![AudioCodec::Aac, AudioCodec::HeAac, AudioCodec::HeAacV2, AudioCodec::Mp3, AudioCodec::Flac];
        if cfg!(feature = "opus") {
            codecs.push(AudioCodec::Opus);
        }
        for codec in codecs {
            let mut encoder = SoundEncoder::new(codec, 48_000, 2, 192).unwrap();
            let pcm = tone(1.0);
            let mut packets = Vec::new();
            for (i, chunk) in pcm.chunks(960).enumerate() {
                encoder.encode(chunk, i as i64 * 960 / 2 * HNS_PER_SEC / 48_000, &mut packets).unwrap();
            }
            encoder.drain(&mut packets).unwrap();
            // One second of audio comes out as about one second of packets.
            let covered = packets.len() as u32 * encoder.frame;
            assert!((44_000..=60_000).contains(&covered), "{codec:?}: {covered} samples");
            assert!(packets.windows(2).all(|w| w[1].pts > w[0].pts), "{codec:?}");
            if codec == AudioCodec::Flac {
                assert!(packets.iter().all(|p| p.data[0] == 0xff), "FLAC frames only");
            }
        }
    }
}
