//! The audio encoder of an export on macOS and Linux: the crate's shared
//! sound encoder, AAC, MP3, FLAC and, with the `opus` feature, Opus.

use crate::codec::AudioCodec;
use crate::error::Result;
use crate::mux::{AudioTrack, Packet};
use crate::session::SoundEncoder as Encode;
use crate::sound_encode::SoundEncoder;

/// An export's audio encoder for one track. It takes interleaved samples
/// and times its packets from the first one.
pub(super) struct SoundOut(SoundEncoder);

impl SoundOut {
    /// An encoder for `codec`.
    pub fn new(codec: AudioCodec, sample_rate: u32, channels: u32, kbps: u32) -> Result<Self> {
        Ok(Self(SoundEncoder::new(codec, sample_rate, channels, kbps)?))
    }

    /// The track as the file describes it.
    pub fn track(&self, name: &str) -> AudioTrack {
        self.0.track(name)
    }

    /// Encodes interleaved samples, adding finished packets to `out`.
    pub fn encode(&mut self, pcm: &[f32], out: &mut Vec<Packet>) -> Result<()> {
        Encode::encode(&mut self.0, pcm, out)
    }

    /// Encodes what's held.
    pub fn finish(&mut self, out: &mut Vec<Packet>) -> Result<()> {
        Encode::finish(&mut self.0, out)
    }
}
