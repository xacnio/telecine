//! Audio decoding to f32 PCM, optionally converted to another rate and
//! channel count on the way out. PCM, FLAC, ALAC, Vorbis, AAC (LC, HE-AAC,
//! HE-AAC v2), MPEG audio, AC-3, E-AC-3 and DTS are decoded here, Opus with libopus; on
//! Windows, the AAC this decoder doesn't take goes to the decoder Windows
//! ships.

use std::collections::VecDeque;
#[cfg(windows)]
use std::mem::ManuallyDrop;

#[cfg(windows)]
use windows::core::GUID;
#[cfg(windows)]
use windows::Win32::Media::MediaFoundation::*;
#[cfg(windows)]
use windows::Win32::System::Com::{CoCreateInstance, CLSCTX_INPROC_SERVER};

#[cfg(windows)]
use crate::bitstream::Bits;
use crate::clock::HNS_PER_SEC;
use crate::codec::AudioCodec;
use crate::demuxer::{Track, TrackKind};
#[cfg(windows)]
use crate::encode::video::copy_out;
#[cfg(windows)]
use crate::error::Context;
use crate::error::{Error, Result};
use crate::resample::Resampler;

#[cfg(windows)]
const AAC_DECODER: GUID = GUID::from_u128(0x32d186a7_218f_4c75_8876_dd77273a8999);

/// Decoded audio: interleaved f32 samples.
#[derive(Clone, Debug)]
pub struct AudioFrame {
    /// Samples, channel by channel within each frame, in -1.0..=1.0.
    pub samples: Vec<f32>,
    /// Time of the first sample, in 100 ns units.
    pub time: i64,
    /// Samples per second per channel.
    pub sample_rate: u32,
    /// Channels in each frame.
    pub channels: u16,
}

impl AudioFrame {
    /// Samples per channel.
    pub fn len(&self) -> usize {
        self.samples.len() / self.channels.max(1) as usize
    }

    /// Whether it holds no samples.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

/// One Media Foundation transform with output buffers of our own when it
/// gives none.
#[cfg(windows)]
#[derive(Clone)]
struct Stage {
    transform: IMFTransform,
    out_size: u32,
    provides: bool,
}

#[cfg(windows)]
impl Stage {
    fn new(transform: IMFTransform) -> Result<Self> {
        // SAFETY: Calls on a transform whose types are set.
        unsafe {
            let info = transform.GetOutputStreamInfo(0)?;
            let _ = transform.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0);
            let _ = transform.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
            Ok(Self {
                provides: info.dwFlags & MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 as u32 != 0,
                out_size: info.cbSize.max(1 << 18),
                transform,
            })
        }
    }

    /// Hands `sample` over; false when the transform wants its output taken first.
    fn input(&self, sample: &IMFSample) -> Result<bool> {
        // SAFETY: A live transform and sample.
        match unsafe { self.transform.ProcessInput(0, sample, 0) } {
            Ok(()) => Ok(true),
            Err(err) if err.code() == MF_E_NOTACCEPTING => Ok(false),
            Err(err) => Err(Error::Windows { context: "Decoding audio", source: err }),
        }
    }

    /// The next output, `Ok(None)` when it needs more input, `Err` with
    /// `MF_E_TRANSFORM_STREAM_CHANGE` when its output type has to be set again.
    fn output(&self) -> windows::core::Result<Option<IMFSample>> {
        // SAFETY: The output buffer array lives through the call; what it holds is
        // taken back out afterwards.
        unsafe {
            loop {
                let own = if self.provides {
                    None
                } else {
                    let sample = MFCreateSample()?;
                    sample.AddBuffer(&MFCreateMemoryBuffer(self.out_size)?)?;
                    Some(sample)
                };
                let mut buffers = [MFT_OUTPUT_DATA_BUFFER {
                    dwStreamID: 0,
                    pSample: ManuallyDrop::new(own),
                    dwStatus: 0,
                    pEvents: ManuallyDrop::new(None),
                }];
                let mut status = 0;
                let result = self.transform.ProcessOutput(0, &mut buffers, &mut status);
                let sample = ManuallyDrop::take(&mut buffers[0].pSample);
                ManuallyDrop::drop(&mut buffers[0].pEvents);
                match result {
                    Ok(()) => {}
                    Err(err) if err.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(None),
                    Err(err) => return Err(err),
                }
                match sample {
                    Some(sample) if sample.GetTotalLength().unwrap_or(0) > 0 => return Ok(Some(sample)),
                    _ => continue,
                }
            }
        }
    }

    fn drain(&self) {
        // SAFETY: Plain messages to a live transform.
        unsafe {
            let _ = self.transform.ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0);
            let _ = self.transform.ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0);
        }
    }

    fn flush(&self) {
        // SAFETY: Plain messages to a live transform.
        unsafe {
            let _ = self.transform.ProcessMessage(MFT_MESSAGE_COMMAND_FLUSH, 0);
            let _ = self.transform.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0);
        }
    }
}

/// What the decoder gives.
#[derive(Clone, Copy, PartialEq)]
struct Format {
    rate: u32,
    channels: u16,
    /// `WAVEFORMATEXTENSIBLE` speaker bits.
    mask: u32,
}

impl Format {
    fn new(rate: u32, channels: u16) -> Self {
        Self { rate, channels, mask: channel_mask(channels) }
    }
}

fn channel_mask(channels: u16) -> u32 {
    match channels {
        1 => 0x4,
        2 => 0x3,
        3 => 0x7,
        4 => 0x33,
        5 => 0x37,
        6 => 0x3f,
        7 => 0x13f,
        _ => 0x63f,
    }
}

/// Sets the decoder's output to float, or 16-bit PCM where it has no float;
/// true for float.
#[cfg(windows)]
fn choose_output(transform: &IMFTransform) -> Result<(Format, bool)> {
    // SAFETY: Type queries on a live transform.
    unsafe {
        let mut fallback = None;
        let mut index = 0;
        while let Ok(t) = transform.GetOutputAvailableType(0, index) {
            index += 1;
            let subtype = t.GetGUID(&MF_MT_SUBTYPE).unwrap_or_default();
            let bits = t.GetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE).unwrap_or(0);
            let channels = t.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS).unwrap_or(0) as u16;
            let format = Format {
                rate: t.GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND).unwrap_or(0),
                channels,
                mask: t.GetUINT32(&MF_MT_AUDIO_CHANNEL_MASK).unwrap_or(channel_mask(channels)),
            };
            if subtype == MFAudioFormat_Float && bits == 32 {
                transform.SetOutputType(0, &t, 0).context("Setting the audio decoder's output")?;
                return Ok((format, true));
            }
            if subtype == MFAudioFormat_PCM && bits == 16 && fallback.is_none() {
                fallback = Some((t, format));
            }
        }
        let (t, format) = fallback.ok_or(Error::Unsupported("the audio decoder offers no PCM output".into()))?;
        transform.SetOutputType(0, &t, 0).context("Setting the audio decoder's output")?;
        Ok((format, false))
    }
}

/// Weights from each source channel (columns) to each output channel
/// (rows). Mono spreads to every output. Stereo and mono outputs take the
/// usual downmix: centre and surrounds at -3 dB, LFE left out, not scaled
/// down, so dialogue keeps its level; [`mix`] clamps the rare peak. Other
/// outputs carry the speakers they share with the source.
fn mix_matrix(mask: u32, from: u16, to: u16) -> Vec<Vec<f32>> {
    const FL: u32 = 0x1;
    const FR: u32 = 0x2;
    const FC: u32 = 0x4;
    const BL: u32 = 0x10;
    const BR: u32 = 0x20;
    const FLC: u32 = 0x40;
    const FRC: u32 = 0x80;
    const BC: u32 = 0x100;
    const SL: u32 = 0x200;
    const SR: u32 = 0x400;
    let from = from as usize;
    if from == 1 {
        return vec![vec![1.0]; to as usize];
    }
    let mask = if mask.count_ones() as usize == from { mask } else { channel_mask(from as u16) };
    let mut speakers: Vec<u32> = (0..32).map(|b| 1u32 << b).filter(|b| mask & b != 0).collect();
    speakers.resize(from, 0);
    let h = std::f32::consts::FRAC_1_SQRT_2;
    let left: Vec<f32> = speakers
        .iter()
        .map(|&s| match s {
            FL | FLC => 1.0,
            FC | BC | BL | SL => h,
            _ => 0.0,
        })
        .collect();
    let right: Vec<f32> = speakers
        .iter()
        .map(|&s| match s {
            FR | FRC => 1.0,
            FC | BC | BR | SR => h,
            _ => 0.0,
        })
        .collect();
    match to {
        1 => vec![left.iter().zip(&right).map(|(l, r)| (l + r) / 2.0).collect()],
        2 => vec![left, right],
        _ => {
            let mut out_speakers: Vec<u32> = (0..32).map(|b| 1u32 << b).filter(|b| channel_mask(to) & b != 0).collect();
            out_speakers.resize(to as usize, 0);
            out_speakers
                .iter()
                .map(|&o| speakers.iter().map(|&s| if s == o && s != 0 { 1.0 } else { 0.0 }).collect())
                .collect()
        }
    }
}

/// Interleaved samples from `from` channels to `to`.
fn mix(samples: &[f32], mask: u32, from: u16, to: u16) -> Vec<f32> {
    let matrix = mix_matrix(mask, from, to);
    let mut out = Vec::with_capacity(samples.len() / from as usize * to as usize);
    for frame in samples.chunks_exact(from as usize) {
        for row in &matrix {
            out.push(row.iter().zip(frame).map(|(w, x)| w * x).sum::<f32>().clamp(-1.0, 1.0));
        }
    }
    out
}

/// Sample rate and channels of an AAC `AudioSpecificConfig`.
#[cfg(windows)]
fn specific_config(config: &[u8]) -> Option<(u32, u16)> {
    const RATES: [u32; 13] = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];
    let b = &mut Bits::new(config);
    let object = b.bits(5)?;
    if object == 31 {
        b.bits(6)?;
    }
    let index = b.bits(4)? as usize;
    let rate = if index == 15 { b.bits(24)? as u32 } else { *RATES.get(index)? };
    let channels = match b.bits(4)? {
        // A program config element says; most such streams are stereo.
        0 => 2,
        7 => 8,
        n => n as u16,
    };
    Some((rate, channels))
}

/// A decoder transform for `codec`, the output it gives and whether that is
/// float.
#[cfg(windows)]
fn open(codec: AudioCodec, config: &[u8]) -> Result<(IMFTransform, Format, bool)> {
    // SAFETY: Object creation and type setup on a new transform.
    unsafe {
        let input = MFCreateMediaType()?;
        input.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)?;
        let clsid = match codec {
            AudioCodec::Aac => {
                let (rate, count) = specific_config(config)
                    .ok_or(Error::Unsupported("AAC needs its AudioSpecificConfig".into()))?;
                input.SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_AAC)?;
                input.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, rate)?;
                input.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, count as u32)?;
                input.SetUINT32(&MF_MT_AAC_PAYLOAD_TYPE, 0)?;
                input.SetUINT32(&MF_MT_AAC_AUDIO_PROFILE_LEVEL_INDICATION, 0xfe)?;
                // HEAACWAVEINFO after the WAVEFORMATEX: raw payload,
                // unknown profile, then the config.
                let mut info = vec![0u8; 12];
                info[2] = 0xfe;
                info.extend_from_slice(config);
                input.SetBlob(&MF_MT_USER_DATA, &info)?;
                AAC_DECODER
            }
            other => return Err(Error::Unsupported(format!("no {other:?} decoder"))),
        };
        let transform: IMFTransform =
            CoCreateInstance(&clsid, None, CLSCTX_INPROC_SERVER).context("Loading the audio decoder")?;
        transform.SetInputType(0, &input, 0).context("Setting the audio decoder's input")?;
        let (format, float) = choose_output(&transform)?;
        Ok((transform, format, float))
    }
}

/// Audio decoding to f32 PCM. PCM, FLAC, ALAC, Vorbis, AAC (LC, HE-AAC,
/// HE-AAC v2), MPEG audio (MP3, MP2), AC-3, E-AC-3 and DTS are decoded here, Opus with libopus
/// when built with the `opus` feature. Parametric stereo is decoded in its
/// baseline form.
///
/// Feed it packets with [`decode`](Self::decode), take what's ready with
/// [`receive`](Self::receive). Give an output format to have the audio
/// resampled and mixed to it, such as `(16_000, 1)` for speech recognition.
///
/// ```no_run
/// # fn run(mut demuxer: telecine::Demuxer<std::fs::File>) -> telecine::Result<()> {
/// let track = demuxer.tracks().iter().find(|t| matches!(t.kind, telecine::TrackKind::Audio { .. })).unwrap().clone();
/// let mut decoder = telecine::AudioDecoder::for_track(&track, Some((48_000, 2)))?;
/// while let Some(packet) = demuxer.read()? {
///     if packet.track == track.id {
///         decoder.decode(&packet.data, packet.pts)?;
///         while let Some(frame) = decoder.receive() {
///             // frame.samples: interleaved f32 at 48 kHz stereo
///         }
///     }
/// }
/// # Ok(()) }
/// ```
pub struct AudioDecoder {
    backend: Backend,
    format: Format,
    target: Option<(u32, u16)>,
    /// To the target rate, after the channels are mixed.
    resampler: Option<Resampler>,
    ready: VecDeque<AudioFrame>,
    /// Time the next output starts at when a decoder gives none.
    next: Option<i64>,
    /// Where the output last carried on from, the samples since and their
    /// rate: the next time counts from there, so rounding doesn't add up.
    run: (i64, i64, i64),
    /// Time of the first input since the start or a reset: the MP3 decoder
    /// times its first output by a later input.
    first_input: Option<i64>,
    /// Where the sound starts and ends: priming and padding are left out.
    audible: (Option<i64>, Option<i64>),
}

/// What decodes the packets.
enum Backend {
    #[cfg(windows)]
    Mf {
        stage: Stage,
        /// Float output rather than 16-bit.
        float: bool,
    },
    #[cfg(feature = "opus")]
    Opus(opus::Decoder),
    Native(Native),
}

// SAFETY: Media Foundation transforms are free-threaded; the decoder is only
// used through `&mut self`.
#[cfg(windows)]
unsafe impl Send for AudioDecoder {}

impl AudioDecoder {
    /// A decoder for `codec`. AAC takes its `AudioSpecificConfig` as
    /// `config`, and its rate and channels from it; Opus its `OpusHead`;
    /// MPEG audio needs `sample_rate` and `channels`. `output` asks for
    /// another rate and channel count; `None` keeps the stream's.
    pub fn new(codec: AudioCodec, config: &[u8], sample_rate: u32, channels: u16, output: Option<(u32, u16)>) -> Result<Self> {
        let (backend, format) = match Native::new(codec, config)? {
            Some(native) => {
                let (rate, channels) = match &native {
                    Native::Flac(decoder) if sample_rate == 0 || channels == 0 => decoder.format(),
                    Native::Aac(decoder) => decoder.format(),
                    _ => (sample_rate, channels),
                };
                if rate == 0 || channels == 0 {
                    return Err(Error::Unsupported(format!("{codec:?} needs its rate and channels")));
                }
                (Backend::Native(native), Format::new(rate, channels))
            }
            None => Self::backend(codec, config)?,
        };
        let mut decoder = Self {
            backend,
            format,
            target: output,
            resampler: None,
            ready: VecDeque::new(),
            next: None,
            run: (0, 0, 0),
            first_input: None,
            audible: (None, None),
        };
        decoder.resampler = decoder.make_resampler();
        Ok(decoder)
    }

    /// The decoder for what isn't decoded here.
    fn backend(codec: AudioCodec, config: &[u8]) -> Result<(Backend, Format)> {
        #[cfg(feature = "opus")]
        if codec == AudioCodec::Opus {
            let opus = opus::Decoder::new(config)?;
            let format = Format::new(opus::RATE, opus.channels);
            return Ok((Backend::Opus(opus), format));
        }
        #[cfg(windows)]
        {
            crate::mf::startup()?;
            crate::mf::com_any();
            let (transform, format, float) = open(codec, config)?;
            Ok((Backend::Mf { stage: Stage::new(transform)?, float }, format))
        }
        #[cfg(not(windows))]
        {
            let _ = config;
            Err(Error::Unsupported(format!("no {codec:?} decoder on this system")))
        }
    }

    /// A decoder for a [`Demuxer`](crate::Demuxer) track. It leaves out the
    /// priming and padding the track's
    /// [`audio_start`](Track::audio_start) and [`audio_end`](Track::audio_end)
    /// mark.
    pub fn for_track(track: &Track, output: Option<(u32, u16)>) -> Result<Self> {
        match track.kind {
            TrackKind::Audio { codec, sample_rate, channels } => {
                let mut decoder = Self::new(codec, &track.config, sample_rate, channels, output)?;
                // An edit list already leaves Opus's priming out.
                #[cfg(feature = "opus")]
                if let Backend::Opus(opus) = &mut decoder.backend
                    && track.audio_start.is_some()
                {
                    opus.skip = 0;
                }
                decoder.audible = (track.audio_start, track.audio_end);
                Ok(decoder)
            }
            TrackKind::Video { .. } | TrackKind::Subtitle { .. } => Err(Error::Unsupported("not an audio track".into())),
        }
    }

    /// Leaves out what decodes after `end`: a [`Track::audio_end`] the
    /// demuxer learned only while reading, such as Matroska's discard padding
    /// on the last block.
    pub fn set_audio_end(&mut self, end: Option<i64>) {
        self.audible.1 = end;
    }

    /// Rate and channels of what [`receive`](Self::receive) gives.
    pub fn output_format(&self) -> (u32, u16) {
        self.target.unwrap_or((self.format.rate, self.format.channels))
    }

    /// Decodes one packet: a raw AAC frame, MPEG audio frames or an Opus
    /// packet. `time` is its presentation time in 100 ns units.
    pub fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        // Vorbis gives nothing for its first packet, and the next one's sound
        // starts at that one's time.
        if self.next.is_none() && !matches!(self.backend, Backend::Native(Native::Vorbis(_))) {
            self.first_input.get_or_insert(time);
        }
        let samples = match &mut self.backend {
            #[cfg(feature = "opus")]
            Backend::Opus(opus) => opus.decode(data)?,
            Backend::Native(native) => {
                let samples = native.decode(data, self.format.channels)?;
                // Implicit HE-AAC, and AC-3 whose container told less, show
                // their rate and channels with their first frame.
                let format = match native {
                    Native::Aac(aac) => Some(aac.format()),
                    Native::Ac3(ac3) => ac3.format(),
                    Native::Dts(dts) => dts.format(),
                    _ => None,
                };
                if let Some((rate, channels)) = format
                    && (rate, channels) != (self.format.rate, self.format.channels)
                {
                    self.format = Format::new(rate, channels);
                    self.resampler = self.make_resampler();
                }
                samples
            }
            #[cfg(windows)]
            Backend::Mf { .. } => return self.decode_mf(data, time),
        };
        self.pcm(samples, Some(time))
    }

    /// The next decoded audio, if any is ready.
    pub fn receive(&mut self) -> Option<AudioFrame> {
        self.ready.pop_front()
    }

    /// Ends the stream: whatever the decoder still holds becomes ready.
    pub fn flush(&mut self) -> Result<()> {
        #[cfg(windows)]
        if let Some(stage) = self.stage() {
            stage.drain();
            self.pump()?;
        }
        self.finish_resampler()
    }

    /// Forgets what's held, for a seek or a jump in the stream's clock.
    pub fn reset(&mut self) {
        match &mut self.backend {
            #[cfg(windows)]
            Backend::Mf { stage, .. } => stage.flush(),
            #[cfg(feature = "opus")]
            Backend::Opus(opus) => opus.reset(),
            Backend::Native(Native::Aac(aac)) => aac.decoder.reset(),
            Backend::Native(Native::Vorbis(vorbis)) => vorbis.reset(),
            Backend::Native(Native::Ac3(ac3)) => ac3.reset(),
            Backend::Native(Native::Dts(dts)) => dts.reset(),
            Backend::Native(Native::Mpeg(mpeg)) => {
                mpeg.decoder.reset();
                mpeg.skip = None;
            }
            Backend::Native(_) => {}
        }
        if let Some(resampler) = &mut self.resampler {
            resampler.reset();
        }
        self.ready.clear();
        self.next = None;
        self.first_input = None;
    }

    /// The resampler to the target rate, if it differs.
    fn make_resampler(&self) -> Option<Resampler> {
        let (rate, channels) = self.target?;
        (rate != self.format.rate).then(|| Resampler::new(self.format.rate, rate, channels))
    }

    /// The rest of the resampler's output, which then starts over.
    fn finish_resampler(&mut self) -> Result<()> {
        let (Some(resampler), Some((rate, channels))) = (&mut self.resampler, self.target) else {
            return Ok(());
        };
        let mut out = Vec::new();
        resampler.finish(&mut out);
        self.emit(out, None, rate, channels)
    }

    /// Decoded samples in the decoder's format, mixed and resampled to the
    /// target's. `time` is the first sample's.
    fn pcm(&mut self, mut samples: Vec<f32>, time: Option<i64>) -> Result<()> {
        let mut channels = self.format.channels;
        if let Some((_, to)) = self.target
            && to != channels
        {
            samples = mix(&samples, self.format.mask, channels, to);
            channels = to;
        }
        let (Some(resampler), Some((rate, _))) = (&mut self.resampler, self.target) else {
            return self.emit(samples, time, self.format.rate, channels);
        };
        // The output starts where the resampler stood, before this input.
        let shift = resampler.lead() * HNS_PER_SEC as f64 / resampler.from() as f64;
        let mut out = Vec::with_capacity(samples.len() * rate as usize / self.format.rate.max(1) as usize + channels as usize);
        resampler.process(&samples, &mut out);
        self.emit(out, time.map(|t| t + shift.round() as i64), rate, channels)
    }

    fn emit(&mut self, samples: Vec<f32>, given: Option<i64>, rate: u32, channels: u16) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        // Output carries on from the last unless the stream's time jumps: some
        // decoders time their output by the input it came from, not by what
        // they held back.
        let time = match (given, self.next) {
            (Some(given), Some(next)) if (given - next).abs() < HNS_PER_SEC / 20 => next,
            (Some(given), Some(_)) => given,
            (given, None) => self.first_input.take().or(given).unwrap_or(0),
            (None, Some(next)) => next,
        };
        let mut frame = AudioFrame { samples, time, sample_rate: rate, channels };
        let rate = rate.max(1) as i64;
        if self.next != Some(time) || self.run.2 != rate {
            self.run = (time, 0, rate);
        }
        self.run.1 += frame.len() as i64;
        self.next = Some(self.run.0 + self.run.1 * HNS_PER_SEC / rate);
        // Samples from `time` to `to`, rounded.
        let length = frame.len() as i64;
        let count = |to: i64| (((to - time) * rate + HNS_PER_SEC / 2).div_euclid(HNS_PER_SEC)).clamp(0, length) as usize;
        if let Some(end) = self.audible.1 {
            frame.samples.truncate(count(end) * channels as usize);
        }
        if let Some(start) = self.audible.0 {
            let cut = count(start);
            frame.samples.drain(..cut * channels as usize);
            // Timed from the run's start, which rounds less.
            if cut > 0 {
                frame.time = self.run.0 + (self.run.1 - length + cut as i64) * HNS_PER_SEC / rate;
            }
        }
        if !frame.is_empty() {
            self.ready.push_back(frame);
        }
        Ok(())
    }
}

/// Media Foundation's side.
#[cfg(windows)]
impl AudioDecoder {
    fn stage(&self) -> Option<Stage> {
        match &self.backend {
            Backend::Mf { stage, .. } => Some(stage.clone()),
            _ => None,
        }
    }

    fn decode_mf(&mut self, data: &[u8], time: i64) -> Result<()> {
        // SAFETY: The buffer is filled within its length before it is handed over.
        let sample = unsafe {
            let buffer = MFCreateMemoryBuffer(data.len() as u32)?;
            let mut at = std::ptr::null_mut();
            buffer.Lock(&mut at, None, None)?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), at, data.len());
            buffer.Unlock()?;
            buffer.SetCurrentLength(data.len() as u32)?;
            let sample = MFCreateSample()?;
            sample.AddBuffer(&buffer)?;
            sample.SetSampleTime(time)?;
            sample
        };
        let stage = self.stage().expect("a Media Foundation decoder");
        if !stage.input(&sample)? {
            self.pump()?;
            if !stage.input(&sample)? {
                return Err(Error::Unsupported("the audio decoder takes no more input".into()));
            }
        }
        self.pump()
    }

    /// Takes the decoder's output on through the resampler.
    fn pump(&mut self) -> Result<()> {
        let Some(stage) = self.stage() else { return Ok(()) };
        loop {
            match stage.output() {
                Ok(Some(sample)) => {
                    let float = matches!(self.backend, Backend::Mf { float: true, .. });
                    let bytes = copy_out(&sample)?;
                    let samples: Vec<f32> = if float {
                        bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
                    } else {
                        bytes.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b) as f32 / 32768.0).collect()
                    };
                    // SAFETY: A query on a live sample.
                    let given = unsafe { sample.GetSampleTime() }.ok();
                    self.pcm(samples, given)?;
                }
                Ok(None) => return Ok(()),
                Err(err) if err.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                    // HE-AAC can turn out to double the rate or channels.
                    let (format, float) = choose_output(&stage.transform)?;
                    if let Backend::Mf { float: was, .. } = &mut self.backend {
                        *was = float;
                    }
                    self.finish_resampler()?;
                    self.format = format;
                    self.resampler = self.make_resampler();
                }
                Err(err) => return Err(Error::Windows { context: "Decoding audio", source: err }),
            }
        }
    }
}

/// The codecs decoded here.
enum Native {
    /// Interleaved integers of `bits` (8 unsigned, the rest signed little
    /// endian), or 32- or 64-bit floats.
    Pcm { bits: u32, float: bool },
    Flac(FlacDecoder),
    Aac(Box<AacDecoder>),
    Mpeg(Box<MpegDecoder>),
    Alac(Box<AlacDecoder>),
    Vorbis(Box<crate::vorbis::VorbisDecoder>),
    Ac3(Box<crate::ac3::Ac3Decoder>),
    Dts(Box<crate::dts::DtsDecoder>),
}

/// AAC and the length of its last frame, for a broken one.
struct AacDecoder {
    decoder: crate::aac::AacDecoder,
    /// Samples, all channels.
    last: usize,
}

impl AacDecoder {
    fn format(&self) -> (u32, u16) {
        self.decoder.format()
    }

    fn decode(&mut self, data: &[u8]) -> std::result::Result<Vec<f32>, crate::aac::DecodeError> {
        self.decoder.decode(data)
    }
}

/// MPEG audio and how much of the filters' delay is still to leave out.
#[derive(Default)]
struct MpegDecoder {
    decoder: crate::mpeg_audio::MpegAudioDecoder,
    /// Samples per channel; `None` until the first frame shows the layer.
    skip: Option<usize>,
}

/// Layer III's decoder delay in samples: its output starts this late.
const LAYER3_DELAY: usize = 529;

struct AlacDecoder {
    decoder: crate::alac::AlacDecoder,
    config: crate::alac::AlacConfig,
}

struct FlacDecoder {
    decoder: crate::flac::Decoder,
    info: crate::flac::StreamInfo,
}

impl FlacDecoder {
    fn format(&self) -> (u32, u16) {
        (self.info.rate, self.info.channels)
    }
}

impl Native {
    fn new(codec: AudioCodec, config: &[u8]) -> Result<Option<Self>> {
        Ok(Some(match codec {
            AudioCodec::Pcm => {
                let (bits, float) = crate::demuxer::pcm_format(config)
                    .ok_or_else(|| Error::Unsupported("PCM needs its sample format".into()))?;
                Self::Pcm { bits, float }
            }
            AudioCodec::Flac => {
                let info = crate::flac::StreamInfo::parse(config).unwrap_or_default();
                Self::Flac(FlacDecoder { decoder: crate::flac::Decoder::new(info), info })
            }
            AudioCodec::Aac => match crate::aac::AacDecoder::new(config) {
                Ok(decoder) => {
                    let (_, channels) = decoder.format();
                    Self::Aac(Box::new(AacDecoder { decoder, last: 1024 * channels as usize }))
                }
                // What isn't decoded here goes to the system's decoder.
                #[cfg(windows)]
                Err(crate::aac::DecodeError::Unsupported(_)) => return Ok(None),
                Err(err) => return Err(Error::Unsupported(err.to_string())),
            },
            AudioCodec::Mp3 => Self::Mpeg(Box::default()),
            AudioCodec::Alac => {
                let config = crate::alac::AlacConfig::parse(config).ok_or_else(|| Error::Unsupported("ALAC needs its config".into()))?;
                Self::Alac(Box::new(AlacDecoder { decoder: crate::alac::AlacDecoder::new(config), config }))
            }
            AudioCodec::Vorbis => {
                let setup = crate::vorbis::Setup::parse(config).ok_or_else(|| Error::Unsupported("Vorbis needs its three headers".into()))?;
                Self::Vorbis(Box::new(crate::vorbis::VorbisDecoder::new(setup)))
            }
            AudioCodec::Ac3 | AudioCodec::Eac3 => Self::Ac3(Box::new(crate::ac3::Ac3Decoder::new())),
            AudioCodec::Dts => Self::Dts(Box::new(crate::dts::DtsDecoder::new())),
            _ => return Ok(None),
        }))
    }

    fn decode(&mut self, data: &[u8], channels: u16) -> Result<Vec<f32>> {
        match self {
            Self::Pcm { bits, float } => Ok(pcm_samples(data, *bits, *float)),
            Self::Flac(flac) => {
                let mut out = Vec::new();
                let (got, _) = flac.decoder.decode(data, &mut out).ok_or_else(|| Error::Unsupported("a broken FLAC frame".into()))?;
                if got != channels {
                    return Err(Error::Unsupported("FLAC frames changed their channel count".into()));
                }
                Ok(out)
            }
            // A broken frame comes out silent, keeping the time.
            // A broken frame comes out as silence as long as the last one.
            Self::Aac(aac) => Ok(match aac.decode(data) {
                Ok(samples) => {
                    aac.last = samples.len();
                    samples
                }
                Err(_) => vec![0.; aac.last],
            }),
            Self::Alac(alac) => {
                // A broken frame comes out as a frame of silence.
                let channels = alac.config.channels as usize;
                Ok(alac.decoder.decode(data).unwrap_or_else(|_| vec![0.; alac.config.frame_length as usize * channels]))
            }
            // A broken packet is left out; the next starts over.
            Self::Vorbis(vorbis) => Ok(vorbis.decode(data).unwrap_or_else(|_| {
                vorbis.reset();
                Vec::new()
            })),
            // A packet with no sync frame is left out; broken frames come out
            // as silence.
            Self::Ac3(ac3) => Ok(ac3.decode(data).unwrap_or_default()),
            Self::Dts(dts) => match dts.decode(data) {
                Err(crate::dts::Fault::Unpublished(tool)) => Err(Error::Unsupported(format!(
                    "the DTS stream uses {tool}, whose tables aren't in the public specification"
                ))),
                got => Ok(got.unwrap_or_default()),
            },
            Self::Mpeg(mpeg) => {
                // A packet that isn't MPEG audio is left out.
                let mut samples = mpeg.decoder.decode(data).unwrap_or_default();
                let Some((_, got)) = mpeg.decoder.format() else { return Ok(samples) };
                let skip = mpeg.skip.get_or_insert_with(|| if data.get(1).is_some_and(|b| (b >> 1) & 3 == 1) { LAYER3_DELAY } else { 0 });
                let cut = (*skip * got as usize).min(samples.len());
                samples.drain(..cut);
                *skip -= cut / got as usize;
                // A stream that turns mono or stereo midway keeps the track's count.
                Ok(match (got, channels) {
                    (a, b) if a == b => samples,
                    (1, 2) => samples.iter().flat_map(|&s| [s, s]).collect(),
                    (2, 1) => samples.as_chunks::<2>().0.iter().map(|[l, r]| (l + r) / 2.).collect(),
                    _ => return Err(Error::Unsupported("MPEG audio of an unexpected channel count".into())),
                })
            }
        }
    }
}

/// Interleaved PCM bytes as floats.
fn pcm_samples(data: &[u8], bits: u32, float: bool) -> Vec<f32> {
    match (bits, float) {
        (32, true) => data.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect(),
        (64, true) => data.as_chunks::<8>().0.iter().map(|b| f64::from_le_bytes(*b) as f32).collect(),
        (8, _) => data.iter().map(|&b| (b as f32 - 128.0) / 128.0).collect(),
        (16, _) => data.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b) as f32 / 32768.0).collect(),
        (24, _) => data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0)
            .collect(),
        _ => data.as_chunks::<4>().0.iter().map(|b| i32::from_le_bytes(*b) as f32 / 2_147_483_648.0).collect(),
    }
}

/// Opus with libopus: every stream, mono to 8 channels, at 48 kHz.
#[cfg(feature = "opus")]
mod opus {
    use std::ffi::{c_int, c_void};

    use crate::error::{Error, Result};

    pub const RATE: u32 = 48_000;
    /// The longest Opus packet: 120 ms.
    const MAX_FRAME: usize = 5760;
    const OPUS_RESET_STATE: c_int = 4028;

    unsafe extern "C" {
        fn opus_multistream_decoder_create(
            rate: i32,
            channels: c_int,
            streams: c_int,
            coupled: c_int,
            mapping: *const u8,
            error: *mut c_int,
        ) -> *mut c_void;
        fn opus_multistream_decode_float(
            decoder: *mut c_void,
            data: *const u8,
            len: i32,
            pcm: *mut f32,
            frame: c_int,
            fec: c_int,
        ) -> c_int;
        fn opus_multistream_decoder_ctl(decoder: *mut c_void, request: c_int, ...) -> c_int;
        fn opus_multistream_decoder_destroy(decoder: *mut c_void);
    }

    pub struct Decoder {
        handle: *mut c_void,
        pub channels: u16,
        /// Priming samples still to leave out.
        pub skip: usize,
        /// Where each decoded channel goes, in Windows' speaker order.
        order: Vec<usize>,
        gain: f32,
        pcm: Vec<f32>,
    }

    // SAFETY: The decoder is used from one thread at a time.
    unsafe impl Send for Decoder {}

    impl Decoder {
        /// From an `OpusHead`.
        pub fn new(head: &[u8]) -> Result<Self> {
            let bad = || Error::Unsupported("Opus needs its OpusHead".into());
            if head.len() < 19 || &head[..8] != b"OpusHead" {
                return Err(bad());
            }
            let channels = head[9];
            let pre_skip = u16::from_le_bytes([head[10], head[11]]) as usize;
            let gain = i16::from_le_bytes([head[16], head[17]]) as f32 / 256.;
            let (streams, coupled, mapping) = match head[18] {
                0 if (1..=2).contains(&channels) => (1, channels - 1, (0..channels).collect::<Vec<u8>>()),
                0 => return Err(bad()),
                _ => {
                    let table = head.get(21..21 + channels as usize).ok_or_else(bad)?;
                    (head[19], head[20], table.to_vec())
                }
            };
            if channels == 0 || channels > 8 {
                return Err(Error::Unsupported(format!("Opus with {channels} channels")));
            }
            let mut error = 0;
            // SAFETY: The mapping table holds `channels` entries.
            let handle = unsafe {
                opus_multistream_decoder_create(RATE as i32, channels as c_int, streams as c_int, coupled as c_int, mapping.as_ptr(), &mut error)
            };
            if handle.is_null() || error != 0 {
                return Err(Error::Unsupported(format!("libopus refused the stream ({error})")));
            }
            // Vorbis channel order, as Opus keeps it, to Windows' order.
            let order = match (head[18], channels) {
                (1, 3) => vec![0, 2, 1],
                (1, 5) => vec![0, 2, 1, 3, 4],
                (1, 6) => vec![0, 2, 1, 5, 3, 4],
                (1, 7) => vec![0, 2, 1, 6, 3, 4, 5],
                (1, 8) => vec![0, 2, 1, 7, 5, 6, 3, 4],
                _ => (0..channels as usize).collect(),
            };
            Ok(Self {
                handle,
                channels: channels as u16,
                skip: pre_skip,
                order,
                gain: 10f32.powf(gain / 20.),
                pcm: vec![0.; MAX_FRAME * channels as usize],
            })
        }

        /// One packet's samples, interleaved, the priming left out.
        pub fn decode(&mut self, data: &[u8]) -> Result<Vec<f32>> {
            // SAFETY: `pcm` holds the longest frame for every channel.
            let count = unsafe {
                opus_multistream_decode_float(self.handle, data.as_ptr(), data.len() as i32, self.pcm.as_mut_ptr(), MAX_FRAME as c_int, 0)
            };
            if count < 0 {
                return Err(Error::Unsupported(format!("a damaged Opus packet ({count})")));
            }
            let channels = self.channels as usize;
            let skip = self.skip.min(count as usize);
            self.skip -= skip;
            let mut out = vec![0f32; (count as usize - skip) * channels];
            for (frame, decoded) in out.chunks_mut(channels).zip(self.pcm[skip * channels..count as usize * channels].chunks(channels)) {
                for (to, &from) in self.order.iter().enumerate() {
                    frame[to] = decoded[from] * self.gain;
                }
            }
            Ok(out)
        }

        /// Forgets the stream so far, for a seek. The priming isn't left
        /// out again: a seek lands mid-stream.
        pub fn reset(&mut self) {
            // SAFETY: A request without arguments on a live decoder.
            unsafe { opus_multistream_decoder_ctl(self.handle, OPUS_RESET_STATE) };
        }
    }

    impl Drop for Decoder {
        fn drop(&mut self) {
            // SAFETY: Created by the matching call and destroyed once.
            unsafe { opus_multistream_decoder_destroy(self.handle) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Demuxer;

    #[test]
    fn mixes_down_with_dialogue_kept() {
        // 5.1: FL FR FC LFE BL BR, a tone in the centre only.
        let frame = [0.0, 0.0, 0.5, 0.9, 0.0, 0.0];
        let mono = mix(&frame, 0x3f, 6, 1);
        assert!((mono[0] - 0.5 * std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        let stereo = mix(&frame, 0x3f, 6, 2);
        assert_eq!(stereo[0], stereo[1]);
        assert_eq!(mix(&[0.25], 0x4, 1, 2), [0.25, 0.25]);
        assert_eq!(mix(&[0.2, 0.4], 0x3, 2, 1), [0.3_f32]);
        assert_eq!(mix(&[1.0, 1.0, 1.0, 0.0, 1.0, 1.0], 0x3f, 6, 2), [1.0, 1.0]);
    }

    /// Decodes the first audio track of every file in TC_AUDIO_DIR, a
    /// 1 kHz tone 5 seconds long, as it is and converted, and checks its
    /// length, pitch, level and times.
    #[test]
    #[ignore = "needs TC_AUDIO_DIR"]
    fn decodes_tones() {
        let dir = std::path::PathBuf::from(std::env::var("TC_AUDIO_DIR").unwrap());
        let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
        names.sort();
        for path in names {
            for output in [None, Some((16_000, 1)), Some((48_000, 2))] {
                let file = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
                let mut demuxer = Demuxer::new(file).unwrap();
                let track = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Audio { .. })).unwrap().clone();
                let mut decoder = AudioDecoder::for_track(&track, output).unwrap();
                let mut frames = Vec::new();
                while let Some(p) = demuxer.read().unwrap() {
                    if p.track == track.id {
                        decoder.decode(&p.data, p.pts).unwrap();
                        while let Some(f) = decoder.receive() {
                            frames.push(f);
                        }
                    }
                }
                decoder.flush().unwrap();
                while let Some(f) = decoder.receive() {
                    frames.push(f);
                }
                let (rate, channels) = decoder.output_format();
                // The loudest channel: a mono tone mixed to 5.1 sits in the centre.
                let energy = |ch: usize| frames.iter().flat_map(|f| f.samples.iter().skip(ch).step_by(f.channels as usize)).map(|x| x * x).sum::<f32>();
                let loudest = (0..channels as usize).max_by(|&a, &b| energy(a).total_cmp(&energy(b))).unwrap();
                let first: Vec<f32> =
                    frames.iter().flat_map(|f| f.samples.chunks(f.channels as usize).map(|c| c[loudest]).collect::<Vec<_>>()).collect();
                let seconds = first.len() as f64 / rate as f64;
                let body = &first[rate as usize / 5..first.len() - rate as usize / 5];
                let crossings = body.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
                let pitch = crossings as f64 / (body.len() as f64 / rate as f64);
                let rms = (body.iter().map(|x| (x * x) as f64).sum::<f64>() / body.len() as f64).sqrt();
                // Each frame starts where the one before ended, within a millisecond.
                let worst = frames
                    .windows(2)
                    .map(|w| (w[1].time - (w[0].time + w[0].len() as i64 * HNS_PER_SEC / rate as i64)).abs())
                    .max()
                    .unwrap_or(0);
                eprintln!(
                    "{} {output:?}: {rate} Hz x{channels}, {seconds:.3} s, {pitch:.1} Hz, rms {rms:.3}, worst gap {:.2} ms",
                    path.file_name().unwrap().to_string_lossy(),
                    worst as f64 / 10_000.0
                );
                if let Some((r, c)) = output {
                    assert_eq!((rate, channels), (r, c));
                }
                assert!((4.9..5.2).contains(&seconds));
                assert!((pitch - 1000.0).abs() < 10.0);
                assert!((0.03..0.5).contains(&rms));
                assert!(worst <= 10_000);
            }
        }
    }
}
