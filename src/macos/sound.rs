//! AAC-LC through AudioToolbox's converter.

use std::ffi::c_void;

use super::ffi::{self, check, AudioBuffer, AudioBufferList, AudioStreamBasicDescription, OSStatus};
use crate::clock::HNS_PER_SEC;
use crate::codec::AudioCodec;
use crate::error::Result;
use crate::mux::{AudioTrack, Packet};

/// Samples per channel in one AAC frame.
const FRAME: usize = 1024;
/// The input callback's "nothing more for now".
const WAIT: OSStatus = i32::from_be_bytes(*b"wait");

/// PCM handed to the converter, one frame at a time.
struct Feed {
    pcm: Vec<f32>,
    channels: u32,
    given: bool,
    /// No more input: the converter flushes.
    end: bool,
}

pub(crate) struct AacEncoder {
    converter: *mut c_void,
    feed: Box<Feed>,
    pending: Vec<f32>,
    out: Vec<u8>,
    emitted: u64,
    pub sample_rate: u32,
    pub channels: u32,
    pub bitrate: u32,
    /// Priming samples in front of the first frame.
    pub delay: u32,
}

// SAFETY: The converter is used by one thread at a time.
unsafe impl Send for AacEncoder {}

impl AacEncoder {
    pub fn new(sample_rate: u32, channels: u32, kbps: u32) -> Result<Self> {
        let input = AudioStreamBasicDescription {
            mSampleRate: sample_rate as f64,
            mFormatID: ffi::kAudioFormatLinearPCM,
            mFormatFlags: ffi::kAudioFormatFlagIsFloat | ffi::kAudioFormatFlagIsPacked,
            mBytesPerPacket: 4 * channels,
            mFramesPerPacket: 1,
            mBytesPerFrame: 4 * channels,
            mChannelsPerFrame: channels,
            mBitsPerChannel: 32,
            mReserved: 0,
        };
        let output = AudioStreamBasicDescription {
            mSampleRate: sample_rate as f64,
            mFormatID: ffi::kAudioFormatMPEG4AAC,
            mFramesPerPacket: FRAME as u32,
            mChannelsPerFrame: channels,
            ..Default::default()
        };
        let mut converter = std::ptr::null_mut();
        // SAFETY: Valid descriptions; the converter is disposed on drop.
        check(unsafe { ffi::AudioConverterNew(&input, &output, &mut converter) }, "Opening the AAC encoder")?;
        let mut encoder = Self {
            converter,
            feed: Box::new(Feed { pcm: Vec::new(), channels, given: false, end: false }),
            pending: Vec::new(),
            out: Vec::new(),
            emitted: 0,
            sample_rate,
            channels,
            bitrate: kbps * 1000,
            delay: 2112,
        };
        // SAFETY: Properties of a live converter, with matching sizes.
        unsafe {
            let quality = ffi::kAudioConverterQuality_High;
            ffi::AudioConverterSetProperty(converter, ffi::kAudioConverterCodecQuality, 4, (&raw const quality).cast());
            let bits = encoder.bitrate;
            // Rates the encoder doesn't offer keep its default.
            if ffi::AudioConverterSetProperty(converter, ffi::kAudioConverterEncodeBitRate, 4, (&raw const bits).cast())
                != 0
            {
                encoder.bitrate = 0;
            }
            let (mut size, mut largest) = (4u32, 0u32);
            ffi::AudioConverterGetProperty(
                converter,
                ffi::kAudioConverterPropertyMaximumOutputPacketSize,
                &mut size,
                (&raw mut largest).cast(),
            );
            encoder.out = vec![0; (largest as usize).max(8192)];
            let mut prime = ffi::AudioConverterPrimeInfo::default();
            let mut size = size_of::<ffi::AudioConverterPrimeInfo>() as u32;
            if ffi::AudioConverterGetProperty(converter, ffi::kAudioConverterPrimeInfo, &mut size, (&raw mut prime).cast())
                == 0
            {
                encoder.delay = prime.leadingFrames;
            }
        }
        Ok(encoder)
    }

    /// The track the writer describes.
    pub fn track(&self, name: &str) -> AudioTrack {
        AudioTrack {
            name: name.to_string(),
            codec: AudioCodec::Aac,
            frame: FRAME as u32,
            sample_rate: self.sample_rate,
            channels: self.channels,
            bitrate: self.bitrate,
            config: self.config(),
            delay: self.delay,
        }
    }

    /// AudioSpecificConfig for AAC-LC.
    fn config(&self) -> Vec<u8> {
        const RATES: [u32; 13] = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];
        let index = RATES.iter().position(|&r| r == self.sample_rate).unwrap_or(3) as u8;
        let channels = self.channels as u8;
        vec![(2 << 3) | (index >> 1), ((index & 1) << 7) | (channels << 3)]
    }

}

impl crate::session::SoundEncoder for AacEncoder {
    fn encode(&mut self, pcm: &[f32], out: &mut Vec<Packet>) -> Result<()> {
        self.pending.extend_from_slice(pcm);
        let chunk = FRAME * self.channels as usize;
        while self.pending.len() >= chunk {
            self.feed.pcm.clear();
            self.feed.pcm.extend(self.pending.drain(..chunk));
            self.feed.given = false;
            self.pull(out)?;
        }
        Ok(())
    }

    fn finish(&mut self, out: &mut Vec<Packet>) -> Result<()> {
        if !self.pending.is_empty() {
            self.feed.pcm = std::mem::take(&mut self.pending);
            self.feed.given = false;
            self.pull(out)?;
        }
        self.feed.pcm.clear();
        self.feed.end = true;
        self.pull(out)
    }
}

impl AacEncoder {
    /// Takes packets until the converter wants more input.
    fn pull(&mut self, out: &mut Vec<Packet>) -> Result<()> {
        loop {
            let mut packets = 1u32;
            let mut description = ffi::AudioStreamPacketDescription::default();
            let mut list = AudioBufferList {
                mNumberBuffers: 1,
                mBuffers: [AudioBuffer {
                    mNumberChannels: self.channels,
                    mDataByteSize: self.out.len() as u32,
                    mData: self.out.as_mut_ptr().cast(),
                }],
            };
            // SAFETY: The feed and the output buffer outlive the call.
            let status = unsafe {
                ffi::AudioConverterFillComplexBuffer(
                    self.converter,
                    input,
                    (&raw mut *self.feed).cast(),
                    &mut packets,
                    &mut list,
                    &mut description,
                )
            };
            if packets == 0 {
                return if status == WAIT { Ok(()) } else { check(status, "Encoding AAC") };
            }
            let size = (list.mBuffers[0].mDataByteSize as usize).min(self.out.len());
            let pts = (self.emitted as i128 * FRAME as i128 * HNS_PER_SEC as i128 / self.sample_rate as i128) as i64;
            self.emitted += 1;
            out.push(Packet { pts, dts: pts, key: true, data: self.out[..size].to_vec() });
            if status != 0 && status != WAIT {
                return check(status, "Encoding AAC");
            }
        }
    }
}

impl Drop for AacEncoder {
    fn drop(&mut self) {
        // SAFETY: Made in `new`, disposed once.
        unsafe {
            ffi::AudioConverterDispose(self.converter);
        }
    }
}

unsafe extern "C" fn input(
    _converter: *mut c_void,
    packets: *mut u32,
    data: *mut AudioBufferList<1>,
    descriptions: *mut *mut ffi::AudioStreamPacketDescription,
    user: *mut c_void,
) -> OSStatus {
    // SAFETY: The user pointer is the encoder's feed, alive for the call; the
    // converter hands valid out pointers.
    unsafe {
        let feed = &mut *(user as *mut Feed);
        if !descriptions.is_null() {
            *descriptions = std::ptr::null_mut();
        }
        if feed.given || feed.pcm.is_empty() {
            *packets = 0;
            return if feed.end { 0 } else { WAIT };
        }
        let frames = feed.pcm.len() / feed.channels as usize;
        (*data).mNumberBuffers = 1;
        (*data).mBuffers[0] = AudioBuffer {
            mNumberChannels: feed.channels,
            mDataByteSize: (feed.pcm.len() * 4) as u32,
            mData: feed.pcm.as_mut_ptr().cast(),
        };
        *packets = frames as u32;
        feed.given = true;
        0
    }
}
