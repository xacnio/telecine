//! The audio encoder of an export: on Windows its AAC and MP3 encoders with
//! the crate's own for the rest, elsewhere the crate's shared sound encoder,
//! AAC, MP3, FLAC and, with the `opus` feature, Opus.

use std::sync::mpsc::SyncSender;

use crate::codec::AudioCodec;
use crate::error::{Error, Result};
use crate::mux::{AudioTrack, MuxMsg, Packet};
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
    taken: i64,
    /// Packets made so far.
    made: u64,
}

impl SoundOut {
    /// An encoder for `codec`.
    pub fn new(codec: AudioCodec, sample_rate: u32, channels: u32, kbps: u32) -> Result<Self> {
        Ok(Self {
            encoder: SoundEncoder::new(codec, sample_rate, channels, kbps)?,
            taken: 0,
            made: 0,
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
        let before = out.len();
        #[cfg(windows)]
        let pts = (self.taken as i128 * crate::clock::HNS_PER_SEC as i128 / self.encoder.sample_rate as i128) as i64;
        self.taken += (pcm.len() / self.encoder.channels.max(1) as usize) as i64;
        #[cfg(windows)]
        self.encoder.encode(pcm, pts, out)?;
        #[cfg(not(windows))]
        Encode::encode(&mut self.encoder, pcm, out)?;
        self.made += (out.len() - before) as u64;
        Ok(())
    }

    /// Encodes what's held.
    pub fn finish(&mut self, out: &mut Vec<Packet>) -> Result<()> {
        let before = out.len();
        #[cfg(windows)]
        self.encoder.drain(out)?;
        #[cfg(not(windows))]
        Encode::finish(&mut self.encoder, out)?;
        self.made += (out.len() - before) as u64;
        Ok(())
    }

    /// Sends the last `packets`, after [`finish`](Self::finish), as audio
    /// track `index`: those that reach past the sound given say how much of
    /// them is padding, which the file hides.
    pub fn send_last(&self, index: usize, packets: &mut Vec<Packet>, mux: &SyncSender<MuxMsg>) -> Result<()> {
        let frame = self.encoder.frame;
        // FLAC's last block is shorter instead.
        let fixed = self.encoder.codec != AudioCodec::Flac && frame > 0;
        let total = self.made * frame as u64;
        let mut padding = total.saturating_sub(self.encoder.delay as u64 + self.taken.max(0) as u64);
        let count = packets.len();
        let mut marks = vec![0; count];
        for mark in marks.iter_mut().rev().take_while(|_| fixed) {
            *mark = padding.min(frame as u64) as u32;
            padding -= *mark as u64;
        }
        for (packet, padding) in packets.drain(..).zip(marks) {
            let message = match padding {
                0 => MuxMsg::Audio(index, packet),
                _ => MuxMsg::AudioSized(index, packet, frame, padding),
            };
            mux.send(message).map_err(|_| Error::Stopped("the file writer"))?;
        }
        Ok(())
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
