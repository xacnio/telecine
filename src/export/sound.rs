//! The audio encoder of an export: on Windows its AAC and MP3 encoders with
//! the crate's own for the rest, elsewhere the crate's shared sound encoder,
//! AAC, MP3, FLAC and, with the `opus` feature, Opus.

use crate::codec::AudioCodec;
use crate::error::Result;
use crate::mux::{AudioTrack, Packet};
#[cfg(not(windows))]
use crate::session::SoundEncoder as Encode;
#[cfg(windows)]
use crate::encode::sound::SoundEncoder;
#[cfg(not(windows))]
use crate::sound_encode::SoundEncoder;

/// An export's audio encoder for one track. It takes interleaved samples
/// and times its packets from the first one.
pub(super) struct SoundOut {
    encoder: SoundEncoder,
    /// Samples per channel taken so far.
    #[cfg(windows)]
    taken: i64,
}

impl SoundOut {
    /// An encoder for `codec`.
    pub fn new(codec: AudioCodec, sample_rate: u32, channels: u32, kbps: u32) -> Result<Self> {
        Ok(Self {
            encoder: SoundEncoder::new(codec, sample_rate, channels, kbps)?,
            #[cfg(windows)]
            taken: 0,
        })
    }

    /// The track as the file describes it.
    pub fn track(&self, name: &str) -> AudioTrack {
        #[cfg(windows)]
        return crate::recorder::describe(name, &self.encoder);
        #[cfg(not(windows))]
        self.encoder.track(name)
    }

    /// Encodes interleaved samples, adding finished packets to `out`.
    pub fn encode(&mut self, pcm: &[f32], out: &mut Vec<Packet>) -> Result<()> {
        #[cfg(windows)]
        {
            let rate = self.encoder.sample_rate as i128;
            let pts = (self.taken as i128 * crate::clock::HNS_PER_SEC as i128 / rate) as i64;
            self.taken += (pcm.len() / self.encoder.channels.max(1) as usize) as i64;
            self.encoder.encode(pcm, pts, out)
        }
        #[cfg(not(windows))]
        Encode::encode(&mut self.encoder, pcm, out)
    }

    /// Encodes what's held.
    pub fn finish(&mut self, out: &mut Vec<Packet>) -> Result<()> {
        #[cfg(windows)]
        return self.encoder.drain(out);
        #[cfg(not(windows))]
        Encode::finish(&mut self.encoder, out)
    }
}

/// A packet of silence in `codec` for a track of `sample_rate` and
/// `channels`, as the encoder makes it once past its start: for gaps in
/// copied sound, which a file's packets can't leave.
pub(crate) fn silent_packet(codec: AudioCodec, sample_rate: u32, channels: u32) -> Result<Vec<u8>> {
    #[cfg(windows)]
    crate::mf::com_any();
    let mut encoder = SoundOut::new(codec, sample_rate, channels, 64)?;
    let mut packets = Vec::new();
    encoder.encode(&vec![0.0; 8192 * channels as usize], &mut packets)?;
    encoder.finish(&mut packets)?;
    let middle = packets.len() / 2;
    packets.into_iter().nth(middle).map(|p| p.data).ok_or_else(|| crate::Error::Unsupported("no silence".into()))
}
