//! One audio track of a file, saved as WAV, FLAC, AAC or MP3.

use std::fs::File;
use std::io::{BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::Path;

use crate::clock::HNS_PER_SEC;
use crate::codec::AudioCodec;
use crate::decode_audio::AudioDecoder;
use crate::demuxer::{pcm_format, Demuxer, TrackKind};
#[cfg(windows)]
use crate::encode::sound::SoundEncoder;
use crate::error::{Error, Result};
use crate::flac::StreamInfo;
use crate::mux::Packet;
#[cfg(not(windows))]
use crate::sound_encode::SoundEncoder;
use crate::ts::{adts, adts_header};

/// What [`save_audio`] wrote.
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioStats {
    /// Samples per channel.
    pub samples: u64,
    /// Samples per second.
    pub sample_rate: u32,
    /// Channels.
    pub channels: u16,
    /// Whether the track was copied as it was rather than decoded.
    pub copied: bool,
}

/// Bitrate of the AAC and MP3 that [`save_audio`] encodes.
const LOSSY_KBPS: u32 = 192;

/// Where track `id` ends, as far as the demuxer knows by now.
fn end_of<R: std::io::Read>(demuxer: &Demuxer<R>, id: u32) -> Option<i64> {
    demuxer.tracks().iter().find(|t| t.id == id).and_then(|t| t.audio_end)
}

/// Saves audio track `track` (0 for the first) of `source` as WAV, FLAC, AAC
/// (ADTS) or MP3, by `target`'s extension. A track already in that format is
/// copied; other tracks are decoded, to 16-bit WAV (24-bit from 24-bit FLAC),
/// or encoded again: as FLAC, 16-bit from 16-bit or smaller samples and
/// 24-bit from anything else (lossy codecs, float and deeper PCM), or as AAC
/// or MP3 at 192 kbit/s, 44.1 or 48 kHz and at most two channels.
///
/// The source's cover picture ([`Demuxer::cover`]) goes into MP3, in an
/// ID3v2.3 tag, and into FLAC, as its PICTURE block.
pub fn save_audio(source: impl AsRef<Path>, track: usize, target: impl AsRef<Path>) -> Result<AudioStats> {
    save(source.as_ref(), track, target.as_ref(), None)
}

/// [`save_audio`] with `cover` (JPEG or PNG) as the cover picture of MP3
/// and FLAC output in place of the source's; none with `None`.
pub fn save_audio_with_cover(
    source: impl AsRef<Path>,
    track: usize,
    target: impl AsRef<Path>,
    cover: Option<&[u8]>,
) -> Result<AudioStats> {
    save(source.as_ref(), track, target.as_ref(), Some(cover))
}

/// `cover`: the one given, or without one the source's.
fn save(source: &Path, track: usize, target: &Path, cover: Option<Option<&[u8]>>) -> Result<AudioStats> {
    let (format, flac) = match target.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
        Some("wav") => (AudioCodec::Pcm, false),
        Some("flac") => (AudioCodec::Flac, true),
        Some("aac") => (AudioCodec::Aac, false),
        Some("mp3") => (AudioCodec::Mp3, false),
        _ => return Err(Error::Unsupported(format!("no audio format for {}; use .wav, .flac, .aac or .mp3", target.display()))),
    };
    let mut demuxer = Demuxer::open(BufReader::new(File::open(source).map_err(Error::Io)?))?;
    let cover: Option<Vec<u8>> = match cover {
        Some(given) => given.map(<[u8]>::to_vec),
        None => demuxer.cover().map(<[u8]>::to_vec),
    };
    let cover = cover.as_deref();
    let audio: Vec<_> = demuxer.tracks().iter().filter(|t| matches!(t.kind, TrackKind::Audio { .. })).cloned().collect();
    let info = audio.get(track).ok_or_else(|| Error::Unsupported(format!("no audio track {}: the file has {}", track + 1, audio.len())))?.clone();
    let TrackKind::Audio { codec, sample_rate, channels } = info.kind else { unreachable!() };
    let result = (|| {
        let mut out = BufWriter::new(File::create(target).map_err(Error::Io)?);
        if let Some(cover) = cover.filter(|_| format == AudioCodec::Mp3) {
            out.write_all(&crate::cover::id3_tag(cover)).map_err(Error::Io)?;
        }
        let mut stats = AudioStats { sample_rate, channels, ..Default::default() };
        match (codec, flac) {
            (AudioCodec::Flac, true) => {
                let header = FlacHeader::write(&mut out, &info.config, cover)?;
                let block = header.info.min_block;
                while let Some(packet) = demuxer.read()? {
                    if packet.track == info.id {
                        if let Some(h) = crate::flac::header(&packet.data) {
                            stats.samples = stats.samples.max(h.first_sample(block) + h.block as u64);
                        }
                        out.write_all(&packet.data).map_err(Error::Io)?;
                    }
                }
                header.finish(&mut out, stats.samples)?;
                stats.copied = true;
            }
            (AudioCodec::Aac, _) | (AudioCodec::Mp3, _) if codec == format => {
                let header = match codec {
                    AudioCodec::Aac => Some(adts_header(&info.config).ok_or(Error::Unsupported("an AAC track without its config".into()))?),
                    _ => None,
                };
                let (mut frames, mut mp3, mut first) = (0u64, None, 0);
                while let Some(packet) = demuxer.read()? {
                    if packet.track == info.id {
                        if let Some(header) = &header {
                            out.write_all(&adts(header, packet.data.len())).map_err(Error::Io)?;
                        } else if frames == 0 {
                            (mp3, first) = (Mp3Header::write(&mut out, &packet.data)?, packet.pts);
                        }
                        if let Some(mp3) = &mut mp3 {
                            mp3.add(&packet.data);
                        }
                        out.write_all(&packet.data).map_err(Error::Io)?;
                        frames += 1;
                    }
                }
                if let Some(mp3) = mp3 {
                    // Where the track says the sound starts and ends, in
                    // samples from the first frame.
                    let at = |time: i64| (((time - first) as i128 * sample_rate as i128 + HNS_PER_SEC as i128 / 2) / HNS_PER_SEC as i128).max(0) as u64;
                    let total = mp3.total();
                    let gaps = info.audio_start.map(|start| (at(start), end_of(&demuxer, info.id).map_or(0, |end| total.saturating_sub(at(end)))));
                    mp3.finish(&mut out, gaps)?;
                }
                // MPEG-2 layer III frames below 32 kHz hold half as many.
                let per_frame = match codec {
                    // Twice as many at the output rate with SBR.
                    AudioCodec::Aac if crate::aac::sbr_config(&info.config) => 2048,
                    AudioCodec::Aac => 1024,
                    _ if sample_rate < 32_000 => 576,
                    _ => 1152,
                };
                stats.samples = frames * per_frame;
                stats.copied = true;
            }
            (AudioCodec::Pcm, false) if format == AudioCodec::Pcm => {
                let (bits, float) = pcm_format(&info.config).ok_or(Error::Unsupported("PCM of an unknown format".into()))?;
                let wav = WavHeader::write(&mut out, sample_rate, channels, bits, float)?;
                let mut bytes = 0u64;
                while let Some(packet) = demuxer.read()? {
                    if packet.track == info.id {
                        out.write_all(&packet.data).map_err(Error::Io)?;
                        bytes += packet.data.len() as u64;
                    }
                }
                wav.finish(&mut out, bytes)?;
                stats.samples = bytes / (channels as u64 * bits as u64 / 8).max(1);
                stats.copied = true;
            }
            _ if matches!(format, AudioCodec::Aac | AudioCodec::Mp3) => {
                let rate = if matches!(sample_rate, 44_100 | 48_000) { sample_rate } else { 48_000 };
                let count = channels.clamp(1, 2);
                let mut decoder = AudioDecoder::for_track(&info, Some((rate, count)))?;
                let mut encoder = SoundEncoder::new(format, rate, count as u32, LOSSY_KBPS)?;
                let header = match format {
                    AudioCodec::Aac => Some(adts_header(&encoder.config()).ok_or(Error::Unsupported("AAC without its config".into()))?),
                    _ => None,
                };
                (stats.sample_rate, stats.channels) = (rate, count);
                let (mut packets, mut fed) = (Vec::new(), 0u64);
                let mut mp3: Option<Option<Mp3Header>> = None;
                let mut write = |packets: &mut Vec<Packet>, out: &mut BufWriter<File>| -> Result<()> {
                    for packet in packets.drain(..) {
                        if let Some(header) = &header {
                            out.write_all(&adts(header, packet.data.len())).map_err(Error::Io)?;
                        } else {
                            if mp3.is_none() {
                                mp3 = Some(Mp3Header::write(out, &packet.data)?);
                            }
                            if let Some(Some(mp3)) = &mut mp3 {
                                mp3.add(&packet.data);
                            }
                        }
                        out.write_all(&packet.data).map_err(Error::Io)?;
                    }
                    Ok(())
                };
                let mut feed = |decoder: &mut AudioDecoder, encoder: &mut SoundEncoder, out: &mut BufWriter<File>| -> Result<()> {
                    while let Some(frame) = decoder.receive() {
                        let pts = (fed as i128 * HNS_PER_SEC as i128 / rate as i128) as i64;
                        encoder.encode(&frame.samples, pts, &mut packets)?;
                        fed += frame.len() as u64;
                        write(&mut packets, out)?;
                    }
                    Ok(())
                };
                while let Some(packet) = demuxer.read()? {
                    if packet.track == info.id {
                        decoder.set_audio_end(end_of(&demuxer, info.id));
                        decoder.decode(&packet.data, packet.pts)?;
                        feed(&mut decoder, &mut encoder, &mut out)?;
                    }
                }
                decoder.flush()?;
                feed(&mut decoder, &mut encoder, &mut out)?;
                encoder.drain(&mut packets)?;
                write(&mut packets, &mut out)?;
                stats.samples = fed;
                if let Some(Some(mp3)) = mp3 {
                    // The tag's delay leaves out the decoder's own 529 samples.
                    let delay = (encoder.delay as u64).saturating_sub(529);
                    let padding = mp3.total().saturating_sub(delay + fed);
                    mp3.finish(&mut out, Some((delay, padding)))?;
                }
            }
            _ => {
                let mut decoder = AudioDecoder::for_track(&info, None)?;
                let (rate, count) = decoder.output_format();
                (stats.sample_rate, stats.channels) = (rate, count);
                let deep = codec == AudioCodec::Flac && StreamInfo::parse(&info.config).is_some_and(|i| i.bits > 16) && !flac;
                let bits = if deep { 24 } else { 16 };
                let mut sink = if flac {
                    let depth = source_bits(codec, &info.config);
                    let encoder = SoundEncoder::with_bits(AudioCodec::Flac, rate, count as u32, 0, depth)?;
                    let header = FlacHeader::write(&mut out, &encoder.config(), cover)?;
                    Sink::Flac { encoder: Box::new(encoder), header, packets: Vec::new(), fed: 0 }
                } else {
                    Sink::Wav { header: WavHeader::write(&mut out, rate, count, bits, false)?, bytes: 0, buffer: Vec::new() }
                };
                let mut written = 0u64;
                let mut feed = |decoder: &mut AudioDecoder, out: &mut BufWriter<File>| -> Result<()> {
                    while let Some(frame) = decoder.receive() {
                        written += frame.len() as u64;
                        sink.add(out, &frame.samples, bits, (rate, count))?;
                    }
                    Ok(())
                };
                while let Some(packet) = demuxer.read()? {
                    if packet.track == info.id {
                        decoder.set_audio_end(end_of(&demuxer, info.id));
                        decoder.decode(&packet.data, packet.pts)?;
                        feed(&mut decoder, &mut out)?;
                    }
                }
                decoder.flush()?;
                feed(&mut decoder, &mut out)?;
                sink.finish(&mut out, written)?;
                stats.samples = written;
            }
        }
        out.flush().map_err(Error::Io)?;
        Ok(stats)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(target);
    }
    result
}

/// The FLAC sample size that keeps what a track of `codec` holds: 16 bits for
/// 16-bit or smaller integer samples, 24 for the rest.
fn source_bits(codec: AudioCodec, config: &[u8]) -> u32 {
    let bits = match codec {
        AudioCodec::Flac => StreamInfo::parse(config).map(|i| i.bits),
        AudioCodec::Alac => crate::alac::AlacConfig::parse(config).map(|c| c.bit_depth as u32),
        AudioCodec::Pcm => pcm_format(config).and_then(|(bits, float)| (!float).then_some(bits)),
        _ => None,
    };
    if bits.is_some_and(|b| b <= 16) { 16 } else { 24 }
}

enum Sink {
    Wav { header: WavHeader, bytes: u64, buffer: Vec<u8> },
    /// The last frame is shorter, so no silence is added.
    Flac { encoder: Box<SoundEncoder>, header: FlacHeader, packets: Vec<Packet>, fed: u64 },
}

impl Sink {
    fn add(&mut self, out: &mut BufWriter<File>, samples: &[f32], bits: u32, (rate, channels): (u32, u16)) -> Result<()> {
        let to_int = |s: f32, scale: f32| (s * scale).round().clamp(-scale, scale - 1.0) as i32;
        match self {
            Self::Wav { bytes, buffer, .. } => {
                buffer.clear();
                for &s in samples {
                    if bits == 24 {
                        buffer.extend_from_slice(&to_int(s, 8_388_608.0).to_le_bytes()[..3]);
                    } else {
                        buffer.extend_from_slice(&(to_int(s, 32768.0) as i16).to_le_bytes());
                    }
                }
                out.write_all(buffer).map_err(Error::Io)?;
                *bytes += buffer.len() as u64;
            }
            Self::Flac { encoder, packets, fed, .. } => {
                encoder.encode(samples, (*fed as i128 * HNS_PER_SEC as i128 / rate as i128) as i64, packets)?;
                *fed += (samples.len() / channels.max(1) as usize) as u64;
                Self::write_frames(out, packets)?;
            }
        }
        Ok(())
    }

    fn finish(self, out: &mut BufWriter<File>, samples: u64) -> Result<()> {
        match self {
            Self::Wav { header, bytes, .. } => header.finish(out, bytes),
            Self::Flac { mut encoder, mut header, mut packets, .. } => {
                encoder.drain(&mut packets)?;
                Self::write_frames(out, &mut packets)?;
                // The encoder's STREAMINFO now has the frame sizes and MD5 too.
                header.body = encoder.config();
                header.finish(out, samples)
            }
        }
    }

    fn write_frames(out: &mut BufWriter<File>, packets: &mut Vec<Packet>) -> Result<()> {
        for packet in packets.drain(..) {
            out.write_all(&packet.data).map_err(Error::Io)?;
        }
        Ok(())
    }
}

/// Writes `data` at `at` of the file under `out`, then goes back to its end.
fn patch(out: &mut BufWriter<File>, at: u64, data: &[u8]) -> Result<()> {
    out.flush().map_err(Error::Io)?;
    let file = out.get_mut();
    file.seek(SeekFrom::Start(at)).map_err(Error::Io)?;
    file.write_all(data).map_err(Error::Io)?;
    file.seek(SeekFrom::End(0)).map_err(Error::Io)?;
    Ok(())
}

/// A WAV header whose sizes are filled in at the end.
struct WavHeader;

impl WavHeader {
    /// Bytes before the samples.
    const LENGTH: u64 = 80;

    fn write(out: &mut BufWriter<File>, rate: u32, channels: u16, bits: u32, float: bool) -> Result<Self> {
        let align = channels as u32 * bits / 8;
        let mut h = Vec::with_capacity(Self::LENGTH as usize);
        h.extend_from_slice(b"RIFF\0\0\0\0WAVE");
        // Room for RF64's size chunk, should the file pass 4 GB.
        h.extend_from_slice(b"JUNK");
        h.extend_from_slice(&28u32.to_le_bytes());
        h.extend_from_slice(&[0; 28]);
        h.extend_from_slice(b"fmt ");
        h.extend_from_slice(&16u32.to_le_bytes());
        h.extend_from_slice(&(if float { 3u16 } else { 1 }).to_le_bytes());
        h.extend_from_slice(&channels.to_le_bytes());
        h.extend_from_slice(&rate.to_le_bytes());
        h.extend_from_slice(&(rate * align).to_le_bytes());
        h.extend_from_slice(&(align as u16).to_le_bytes());
        h.extend_from_slice(&(bits as u16).to_le_bytes());
        h.extend_from_slice(b"data\0\0\0\0");
        out.write_all(&h).map_err(Error::Io)?;
        Ok(Self)
    }

    fn finish(self, out: &mut BufWriter<File>, bytes: u64) -> Result<()> {
        let total = Self::LENGTH + bytes;
        if total > u32::MAX as u64 {
            patch(out, 0, b"RF64\xff\xff\xff\xff")?;
            let mut ds64 = b"ds64".to_vec();
            ds64.extend_from_slice(&28u32.to_le_bytes());
            ds64.extend_from_slice(&(total - 8).to_le_bytes());
            ds64.extend_from_slice(&bytes.to_le_bytes());
            ds64.extend_from_slice(&[0; 12]);
            patch(out, 12, &ds64)?;
            patch(out, Self::LENGTH - 4, &u32::MAX.to_le_bytes())
        } else {
            patch(out, 4, &((total - 8) as u32).to_le_bytes())?;
            patch(out, Self::LENGTH - 4, &(bytes as u32).to_le_bytes())
        }
    }
}

/// An Info frame ahead of Layer III frames, as players read it: the frame
/// and byte counts, a seek table and, in a LAME tag, the encoder delay and
/// padding that gapless playback leaves out. Filled in at the end.
struct Mp3Header {
    frame: Vec<u8>,
    /// Where it is in the file, after a tag.
    start: u64,
    /// Where the Xing fields start in `frame`.
    at: usize,
    samples: u64,
    /// Bytes before each frame after this one, counted from this one.
    offsets: Vec<u64>,
    bytes: u64,
    /// CRC of the frames after this one.
    crc: u16,
    /// Bitrate index of the first frame, while all frames share it.
    bitrate: Option<u8>,
}

impl Mp3Header {
    /// Xing fields (tag, flags, frames, bytes, seek table, quality), then
    /// the LAME tag.
    const FIELDS: usize = 120 + 36;

    /// Writes a frame shaped like `first`, if that is Layer III.
    fn write(out: &mut BufWriter<File>, first: &[u8]) -> Result<Option<Self>> {
        if first.len() < 4 || first[0] != 0xff || (first[1] >> 1) & 3 != 1 {
            return Ok(None);
        }
        let (version, rate_index) = ((first[1] >> 3) & 3, ((first[2] >> 2) & 3) as usize);
        if version == 1 || rate_index == 3 {
            return Ok(None);
        }
        let (v1, mono) = (version == 3, first[3] >> 6 == 3);
        let side = match (v1, mono) {
            (true, false) => 32,
            (true, true) | (false, false) => 17,
            (false, true) => 9,
        };
        let rate = [44_100, 48_000, 32_000][rate_index] >> [2, 0, 1, 0][version as usize];
        const V1: [usize; 15] = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
        const V2: [usize; 15] = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];
        let length = |index: usize| (if v1 { 144 * V1[index] } else { 72 * V2[index] }) * 1000 / rate;
        let at = 4 + side;
        // The stream's own bitrate when the fields fit, so the frame reads
        // like the rest.
        let own = (first[2] >> 4) as usize;
        let index = if (1..15).contains(&own) && length(own) >= at + Self::FIELDS {
            own
        } else {
            (1..15).find(|&i| length(i) >= at + Self::FIELDS).ok_or(Error::Unsupported("MP3 frames too small for an Info frame".into()))?
        };
        let mut frame = vec![0; length(index)];
        frame[..4].copy_from_slice(&[0xff, first[1] | 1, (index as u8) << 4 | (rate_index as u8) << 2, first[3] & 0xcf]);
        let start = out.stream_position().map_err(Error::Io)?;
        out.write_all(&frame).map_err(Error::Io)?;
        let samples = if v1 { 1152 } else { 576 };
        let bitrate = Some(first[2] >> 4);
        Ok(Some(Self { frame, start, at, samples, offsets: Vec::new(), bytes: 0, crc: 0, bitrate }))
    }

    /// Counts the frames of a packet written after this one.
    fn add(&mut self, data: &[u8]) {
        let mut rest = data;
        while !rest.is_empty() {
            self.offsets.push(self.frame.len() as u64 + self.bytes + (data.len() - rest.len()) as u64);
            if rest.get(2).map(|b| b >> 4) != self.bitrate {
                self.bitrate = None;
            }
            let length = crate::demuxer::mpeg_length(rest).unwrap_or(rest.len()).clamp(1, rest.len());
            rest = &rest[length..];
        }
        self.bytes += data.len() as u64;
        self.crc = crc16_arc(self.crc, data);
    }

    /// Samples in the frames after this one.
    fn total(&self) -> u64 {
        self.offsets.len() as u64 * self.samples
    }

    /// Fills the frame in; `gaps` is the encoder delay and padding in
    /// samples, left out of the LAME tag when unknown or out of its range.
    fn finish(mut self, out: &mut BufWriter<File>, gaps: Option<(u64, u64)>) -> Result<()> {
        let all = self.frame.len() as u64 + self.bytes;
        let frames = self.offsets.len() as u64;
        let f = &mut self.frame[self.at..];
        f[..4].copy_from_slice(if self.bitrate.is_some() { b"Info" } else { b"Xing" });
        // Frames, bytes, seek table and quality are present.
        f[4..8].copy_from_slice(&15u32.to_be_bytes());
        f[8..12].copy_from_slice(&(frames.min(u32::MAX as u64) as u32).to_be_bytes());
        f[12..16].copy_from_slice(&(all.min(u32::MAX as u64) as u32).to_be_bytes());
        for (i, entry) in f[16..116].iter_mut().enumerate() {
            let offset = self.offsets.get((i as u64 * frames / 100) as usize).copied().unwrap_or(0);
            *entry = (offset * 256 / all.max(1)).min(255) as u8;
        }
        if let Some((delay, padding)) = gaps.filter(|&(d, p)| d < 4096 && p < 4096) {
            let tag = &mut f[120..];
            tag[..4].copy_from_slice(b"LAME");
            tag[21..24].copy_from_slice(&((delay << 12 | padding) as u32).to_be_bytes()[1..]);
            tag[28..32].copy_from_slice(&(all.min(u32::MAX as u64) as u32).to_be_bytes());
            tag[32..34].copy_from_slice(&self.crc.to_be_bytes());
            let end = self.at + 120 + 34;
            let crc = crc16_arc(0, &self.frame[..end]);
            self.frame[end..end + 2].copy_from_slice(&crc.to_be_bytes());
        }
        patch(out, self.start, &self.frame)
    }
}

/// CRC-16 with the reflected 0x8005 polynomial, as the LAME tag uses.
fn crc16_arc(crc: u16, data: &[u8]) -> u16 {
    data.iter().fold(crc, |mut crc, &b| {
        crc ^= b as u16;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { crc >> 1 ^ 0xa001 } else { crc >> 1 };
        }
        crc
    })
}

/// `fLaC` and a STREAMINFO block, whose sample count is filled in at the end.
struct FlacHeader {
    info: StreamInfo,
    body: Vec<u8>,
}

impl FlacHeader {
    /// With `cover` as a PICTURE block after the STREAMINFO.
    fn write(out: &mut BufWriter<File>, config: &[u8], cover: Option<&[u8]>) -> Result<Self> {
        let info = StreamInfo::parse(config).ok_or(Error::Unsupported("FLAC without its STREAMINFO".into()))?;
        let body = match config.strip_prefix(b"fLaC") {
            Some(blocks) => blocks[4..38].to_vec(),
            None => config[..34].to_vec(),
        };
        out.write_all(b"fLaC").map_err(Error::Io)?;
        // The last metadata block unless a picture follows.
        let last = if cover.is_some() { 0 } else { 0x8000_0000u32 };
        out.write_all(&(last | 34).to_be_bytes()).map_err(Error::Io)?;
        out.write_all(&body).map_err(Error::Io)?;
        if let Some(cover) = cover {
            let picture = crate::cover::flac_picture(cover);
            if picture.len() >= 1 << 24 {
                return Err(Error::Unsupported("a cover picture too large for FLAC".into()));
            }
            out.write_all(&(0x8600_0000u32 | picture.len() as u32).to_be_bytes()).map_err(Error::Io)?;
            out.write_all(&picture).map_err(Error::Io)?;
        }
        Ok(Self { info, body })
    }

    fn finish(mut self, out: &mut BufWriter<File>, samples: u64) -> Result<()> {
        let mut packed = u64::from_be_bytes(self.body[10..18].try_into().unwrap());
        packed = packed & !((1 << 36) - 1) | samples.min((1 << 36) - 1);
        self.body[10..18].copy_from_slice(&packed.to_be_bytes());
        patch(out, 8, &self.body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signals::{lag, snr, stereo};

    fn read_wav(path: &Path) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap();
        bytes[WavHeader::LENGTH as usize..].as_chunks::<2>().0.iter().map(|&s| i16::from_le_bytes(s) as f32 / 32768.0).collect()
    }

    /// FLAC from float keeps 24 bits; from 16-bit PCM it stays 16-bit and exact.
    #[test]
    fn flac_keeps_the_depth() {
        let dir = std::env::temp_dir().join(format!("telecine-depth-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pcm = stereo("tone", 48_000, 0.7);
        let short: Vec<f32> = pcm.iter().map(|&s| (s * 32768.0).round() / 32768.0).collect();
        for (name, float, bits, least) in [("float.wav", true, 24, 135.0), ("short.wav", false, 16, 150.0)] {
            let reference = if float { &pcm } else { &short };
            let source = dir.join(name);
            {
                let mut out = BufWriter::new(File::create(&source).unwrap());
                let header = WavHeader::write(&mut out, 48_000, 2, if float { 32 } else { 16 }, float).unwrap();
                let bytes: Vec<u8> = if float {
                    pcm.iter().flat_map(|s| s.to_le_bytes()).collect()
                } else {
                    short.iter().flat_map(|&s| ((s * 32768.0) as i16).to_le_bytes()).collect()
                };
                out.write_all(&bytes).unwrap();
                header.finish(&mut out, bytes.len() as u64).unwrap();
                out.flush().unwrap();
            }
            let flac = dir.join("out.flac");
            let stats = save_audio(&source, 0, &flac).unwrap();
            assert_eq!(stats.samples, pcm.len() as u64 / 2);
            let file = std::fs::read(&flac).unwrap();
            let info = StreamInfo::parse(&file).unwrap();
            assert_eq!((info.bits, info.samples), (bits, stats.samples), "{name}");
            // Decoded again, it holds as many bits as it says.
            let wav = dir.join("back.wav");
            save_audio(&flac, 0, &wav).unwrap();
            let back: Vec<f32> = if bits == 24 {
                let bytes = std::fs::read(&wav).unwrap();
                bytes[WavHeader::LENGTH as usize..]
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|b| i32::from_le_bytes([0, b[0], b[1], b[2]]) as f32 / 2_147_483_648.0)
                    .collect()
            } else {
                read_wav(&wav)
            };
            let quality = snr(reference, &back, 0, 2);
            assert!(quality > least, "{name}: {quality:.1} dB");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// MP3 saved here, and copied, decodes to as many samples as went in and
    /// on time: the Info frame's LAME tag carries the delay and padding.
    #[test]
    fn mp3_keeps_its_gaps() {
        let dir = std::env::temp_dir().join(format!("telecine-gaps-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rate = 44_100;
        let pcm = stereo("sweep", rate, 1.3);
        let source = dir.join("source.wav");
        {
            let mut out = BufWriter::new(File::create(&source).unwrap());
            let header = WavHeader::write(&mut out, rate, 2, 16, false).unwrap();
            let bytes: Vec<u8> = pcm.iter().flat_map(|&s| ((s * 32768.0).round() as i16).to_le_bytes()).collect();
            out.write_all(&bytes).unwrap();
            header.finish(&mut out, bytes.len() as u64).unwrap();
            out.flush().unwrap();
        }
        let (encoded, copied, back) = (dir.join("encoded.mp3"), dir.join("copied.mp3"), dir.join("back.wav"));
        save_audio(&source, 0, &encoded).unwrap();
        let stats = save_audio(&encoded, 0, &copied).unwrap();
        assert!(stats.copied);
        for mp3 in [&encoded, &copied] {
            let file = std::fs::read(mp3).unwrap();
            let tag = file.windows(4).position(|w| w == b"Info" || w == b"Xing").unwrap();
            assert!(tag < 40, "the Info frame comes first");
            save_audio(mp3, 0, &back).unwrap();
            let decoded = read_wav(&back);
            assert_eq!(decoded.len(), pcm.len(), "{}", mp3.display());
            assert_eq!(lag(&pcm, &decoded, 2, 2000), 0, "{}", mp3.display());
            assert_eq!(lag(&decoded, &pcm, 2, 2000), 0);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
