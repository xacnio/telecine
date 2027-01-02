//! Bare audio files: MPEG audio (MP3 and layers I and II), AAC in ADTS
//! frames, with an ID3v2 tag in front or not, AC-3 and E-AC-3 sync frames,
//! and DTS frames in 16 or 14-bit words of either byte order, bare, in a
//! DTS-HD file or as the samples of a WAV file.

use std::collections::VecDeque;
use std::io::Read;

use super::{to_hns, Input, Packet, Track, TrackKind};
use crate::codec::AudioCodec;
use crate::error::Result;

/// The track id a bare audio file's packets carry.
const TRACK: u32 = 1;

const ADTS_RATES: [u32; 13] = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

/// What a bare audio file holds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Mpeg,
    Aac,
    Ac3,
    Dts,
}

/// One frame's header, read.
pub(super) struct Frame {
    pub length: usize,
    /// Bytes of header before the payload a decoder takes.
    pub header: usize,
    pub samples: i64,
    pub rate: u32,
    pub channels: u16,
    /// The AAC `AudioSpecificConfig`; empty for the others.
    pub config: Vec<u8>,
    pub codec: AudioCodec,
}

pub(super) fn adts(h: &[u8]) -> Option<Frame> {
    if h.len() < 7 || h[0] != 0xff || h[1] & 0xf6 != 0xf0 {
        return None;
    }
    let length = ((h[3] as usize & 3) << 11) | (h[4] as usize) << 3 | (h[5] as usize) >> 5;
    let header = if h[1] & 1 == 1 { 7 } else { 9 };
    let profile = (h[2] >> 6) + 1;
    let rate_index = (h[2] >> 2) & 0xf;
    let channel_config = ((h[2] & 1) << 2) | (h[3] >> 6);
    let rate = *ADTS_RATES.get(rate_index as usize)?;
    if length <= header {
        return None;
    }
    Some(Frame {
        length,
        header,
        samples: 1024 * ((h[6] & 3) as i64 + 1),
        rate,
        channels: if channel_config == 7 { 8 } else { channel_config as u16 },
        config: vec![(profile << 3) | (rate_index >> 1), ((rate_index & 1) << 7) | (channel_config << 3)],
        codec: AudioCodec::Aac,
    })
}

pub(super) fn mpeg(h: &[u8]) -> Option<Frame> {
    if h.len() < 4 || h[0] != 0xff || h[1] & 0xe0 != 0xe0 {
        return None;
    }
    // Version: 3 MPEG-1, 2 MPEG-2, 0 MPEG-2.5. Layer: 3 is I, 1 is III.
    let (version, layer) = ((h[1] >> 3) & 3, (h[1] >> 1) & 3);
    let (bitrate_index, rate_index) = ((h[2] >> 4) as usize, ((h[2] >> 2) & 3) as usize);
    if version == 1 || layer == 0 || bitrate_index == 0 || bitrate_index == 15 || rate_index == 3 {
        return None;
    }
    let v1 = version == 3;
    const V1: [[u32; 15]; 3] = [
        [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448],
        [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
        [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
    ];
    const V2_LAYER1: [u32; 15] = [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256];
    const V2: [u32; 15] = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];
    let kbps = match (v1, layer) {
        (true, _) => V1[(3 - layer) as usize][bitrate_index],
        (false, 3) => V2_LAYER1[bitrate_index],
        _ => V2[bitrate_index],
    };
    let rate = [44_100, 48_000, 32_000][rate_index] >> [2, 0, 1, 0][version as usize];
    let padding = ((h[2] >> 1) & 1) as usize;
    let bits = kbps as usize * 1000;
    let (length, samples) = match layer {
        3 => ((12 * bits / rate as usize + padding) * 4, 384),
        2 => (144 * bits / rate as usize + padding, 1152),
        _ if v1 => (144 * bits / rate as usize + padding, 1152),
        _ => (72 * bits / rate as usize + padding, 576),
    };
    let channels = if h[3] >> 6 == 3 { 1 } else { 2 };
    Some(Frame { length, header: 0, samples, rate, channels, config: Vec::new(), codec: AudioCodec::Mp3 })
}

/// An AC-3 or E-AC-3 sync frame that starts a programme: an independent
/// frame of substream 0. Its length leaves out the frames that follow it.
fn ac3(h: &[u8]) -> Option<Frame> {
    let header = crate::ac3::Header::parse(h).filter(|h| h.kind != 1 && h.substream == 0)?;
    Some(Frame {
        length: header.size,
        header: 0,
        samples: 256 * header.blocks as i64,
        rate: header.rate,
        channels: 0,
        config: Vec::new(),
        codec: if header.eac3 { AudioCodec::Eac3 } else { AudioCodec::Ac3 },
    })
}

/// A DTS core frame: its length is what the stream stores, 14-bit words
/// counted as 16.
fn dts(h: &[u8]) -> Option<Frame> {
    let packing = crate::dts::Packing::of(h)?;
    let header = crate::dts::Header::parse(&packing.pack(h.get(..24)?))?;
    Some(Frame {
        length: packing.stored(header.size),
        header: 0,
        samples: 32 * header.blocks as i64,
        rate: header.rate,
        channels: 0,
        config: Vec::new(),
        codec: AudioCodec::Dts,
    })
}

/// Where the samples of a WAV file start when they are DTS frames rather
/// than PCM, as on DTS audio CDs.
pub(super) fn dts_in_wav(head: &[u8]) -> Option<u64> {
    let mut at = 12;
    let mut tag = 0;
    while at + 8 <= head.len() {
        let size = u32::from_le_bytes(head[at + 4..at + 8].try_into().unwrap()) as usize;
        match &head[at..at + 4] {
            b"fmt " => tag = u16::from_le_bytes(head.get(at + 8..at + 10)?.try_into().unwrap()),
            b"data" => {
                let data = at + 8;
                let sync = crate::dts::Packing::of(head.get(data..)?).is_some();
                // 0x2001: WAVE_FORMAT_DTS.
                return (tag == 0x2001 || (tag == 1 && sync)).then_some(data as u64);
            }
            _ => {}
        }
        at += 8 + size + size % 2;
    }
    None
}

/// Bytes of the MPEG audio frame `h` starts, if it starts one.
pub(crate) fn mpeg_length(h: &[u8]) -> Option<usize> {
    mpeg(h).map(|frame| frame.length)
}

/// The length of the MPEG audio frame `h` starts, and how long it plays
/// in 90 kHz ticks.
pub(super) fn mpeg_span(h: &[u8]) -> Option<(usize, i64)> {
    mpeg(h).map(|frame| (frame.length, frame.samples * 90_000 / frame.rate.max(1) as i64))
}

/// What a Xing, Info or VBRI frame gives, if this is one: such a frame holds
/// no sound.
struct VbrInfo {
    frames: Option<u32>,
    /// Encoder delay and padding in samples, from a LAME tag.
    gaps: Option<(u32, u32)>,
}

fn vbr_info(frame: &[u8]) -> Option<VbrInfo> {
    let (v1, mono) = ((frame[1] >> 3) & 3 == 3, frame[3] >> 6 == 3);
    let side = match (v1, mono) {
        (true, false) => 32,
        (true, true) | (false, false) => 17,
        (false, true) => 9,
    };
    let at = 4 + side;
    let tag = frame.get(at..at + 4)?;
    if tag == b"Xing" || tag == b"Info" {
        let flags = u32::from_be_bytes(frame.get(at + 4..at + 8)?.try_into().ok()?);
        let frames = (flags & 1 == 1).then(|| frame.get(at + 8..at + 12)).flatten();
        // Frames, bytes, table of contents, quality, then the LAME tag.
        let lame = at + 8 + [4, 4, 100, 4].iter().enumerate().filter(|(i, _)| flags >> i & 1 == 1).map(|(_, n)| n).sum::<usize>();
        let gaps = frame
            .get(lame..lame + 24)
            .filter(|tag| [&b"LAME"[..], b"Lavf", b"Lavc"].contains(&&tag[..4]))
            .map(|tag| ((tag[21] as u32) << 4 | (tag[22] as u32) >> 4, (tag[22] as u32 & 15) << 8 | tag[23] as u32));
        return Some(VbrInfo { frames: frames.map(|b| u32::from_be_bytes(b.try_into().unwrap())), gaps });
    }
    if frame.get(36..40)? == b"VBRI" {
        return Some(VbrInfo { frames: frame.get(50..54).map(|b| u32::from_be_bytes(b.try_into().unwrap())), gaps: None });
    }
    None
}

/// Bytes of an ID3v2 tag at the start of `head`, 0 without one.
pub(super) fn tag_length(head: &[u8]) -> u64 {
    if head.len() < 10 || &head[..3] != b"ID3" {
        return 0;
    }
    let size = head[6..10].iter().fold(0u64, |n, &b| n << 7 | (b & 0x7f) as u64);
    let footer = if head[5] & 0x10 != 0 { 10 } else { 0 };
    10 + size + footer
}

/// Whether `head` starts a bare audio file.
pub(super) fn detect(head: &[u8]) -> bool {
    // After a tag, the kind shows at the first frame.
    tag_length(head) > 0
        || adts(head).is_some()
        || mpeg(head).is_some()
        || ac3(head).is_some()
        || dts(head).is_some()
        || head.starts_with(b"DTSHDHDR")
}

pub(super) struct Elementary {
    pub changed: bool,
    /// Frames times sum from; for MP3 the Xing frame count.
    pub duration: Option<i64>,
    /// ID3v2 bytes still to pass.
    skip: u64,
    /// Bytes read and not yet used.
    buffer: Vec<u8>,
    /// What the file holds, once the first frame told.
    kind: Option<Kind>,
    samples: i64,
    first: bool,
    /// What the Xing frame said: frame count, encoder delay and padding.
    vbr: Option<VbrInfo>,
    /// The ID3v2 tag's cover picture.
    pub cover: Option<Vec<u8>>,
    /// The ID3v2 tag is still to read.
    tag: bool,
    /// The LAME tag's encoder delay in samples, which packet times leave out.
    delay: i64,
}

impl Elementary {
    pub fn new(head: &[u8]) -> Self {
        // A WAV file of DTS frames is read from its samples on.
        let skip = tag_length(head).max(dts_in_wav(head).unwrap_or(0));
        let tag = tag_length(head) > 0;
        let buffer = Vec::new();
        let (kind, vbr, cover) = (None, None, None);
        Self { changed: false, duration: None, skip, buffer, kind, samples: 0, first: true, vbr, cover, tag, delay: 0 }
    }

    /// Reads until `buffer` holds `n` bytes; false if the stream ends first.
    fn fill<R: Read>(&mut self, input: &mut Input<R>, n: usize) -> Result<bool> {
        while self.buffer.len() < n {
            let at = self.buffer.len();
            self.buffer.resize(n, 0);
            let got = input.fill(&mut self.buffer[at..])?;
            self.buffer.truncate(at + got);
            if got == 0 {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Reads one frame; false at the end.
    pub fn step<R: Read>(&mut self, input: &mut Input<R>, tracks: &mut Vec<Track>, queue: &mut VecDeque<Packet>) -> Result<bool> {
        if self.skip > 0 {
            let skip = std::mem::take(&mut self.skip);
            // A tag of a sensible size is read for its cover.
            if std::mem::take(&mut self.tag) && skip < 1 << 25 && input.position == 0 {
                if !self.fill(input, skip as usize)? {
                    return Ok(false);
                }
                self.cover = crate::cover::from_id3(&self.buffer);
                self.buffer.clear();
            } else if !input.go_to(input.position + skip)? {
                return Ok(false);
            }
        }
        loop {
            if !self.fill(input, 9)? {
                return Ok(false);
            }
            // DTS headers take longer.
            if matches!(self.kind, None | Some(Kind::Dts)) && crate::dts::Packing::of(&self.buffer).is_some() {
                self.fill(input, 24)?;
            }
            let header = match self.kind {
                Some(Kind::Aac) => adts(&self.buffer),
                Some(Kind::Mpeg) => mpeg(&self.buffer),
                Some(Kind::Ac3) => ac3(&self.buffer),
                Some(Kind::Dts) => dts(&self.buffer),
                None => {
                    let b = &self.buffer;
                    adts(b).or_else(|| mpeg(b)).or_else(|| ac3(b)).or_else(|| dts(b))
                }
            };
            let Some(mut frame) = header else {
                // Lost sync, or a tag or another programme between frames: on
                // to the next sync byte.
                let sync = |b: u8| match self.kind {
                    Some(Kind::Ac3) => b == 0x0b,
                    Some(Kind::Dts) => matches!(b, 0x7f | 0xfe | 0x1f | 0xff),
                    Some(_) => b == 0xff,
                    None => matches!(b, 0xff | 0x0b | 0x7f | 0xfe | 0x1f),
                };
                let next = self.buffer.iter().skip(1).position(|&b| sync(b)).map_or(self.buffer.len(), |i| i + 1);
                self.buffer.drain(..next);
                continue;
            };
            if !self.fill(input, frame.length)? {
                return Ok(false);
            }
            let kind = match frame.codec {
                AudioCodec::Aac => Kind::Aac,
                AudioCodec::Mp3 => Kind::Mpeg,
                AudioCodec::Dts => Kind::Dts,
                _ => Kind::Ac3,
            };
            if kind == Kind::Ac3 {
                // The dependent frames and other programmes up to the next
                // programme start go with it.
                loop {
                    if !self.fill(input, frame.length + 6)? {
                        break;
                    }
                    let Some(next) = crate::ac3::Header::parse(&self.buffer[frame.length..]) else { break };
                    if (next.kind != 1 && next.substream == 0) || !self.fill(input, frame.length + next.size)? {
                        break;
                    }
                    if next.eac3 {
                        frame.codec = AudioCodec::Eac3;
                    }
                    frame.length += next.size;
                }
                let (_, channels) = crate::ac3::stream_format(&self.buffer[..frame.length]).unwrap_or_default();
                frame.channels = channels;
            }
            let mut packing = None;
            if kind == Kind::Dts {
                // A DTS-HD extension substream goes with the core frame before it.
                if self.fill(input, frame.length + 16)?
                    && let Some(size) = crate::dts::hd_size(&self.buffer[frame.length..])
                    && self.fill(input, frame.length + size)?
                {
                    frame.length += size;
                }
                packing = crate::dts::Packing::of(&self.buffer);
            }
            let mut data: Vec<u8> = self.buffer.drain(..frame.length).collect();
            // Frames go out as 16-bit big endian words.
            if let Some(packing) = packing {
                data = packing.pack(&data).into_owned();
                frame.channels = crate::dts::stream_format(&data).map_or(0, |(_, channels)| channels);
            }
            if self.kind.is_none() {
                self.kind = Some(kind);
            }
            let first = std::mem::take(&mut self.first);
            if first && kind == Kind::Mpeg && let Some(info) = vbr_info(&data) {
                // Packets are timed so the sound starts at 0. The tag's delay
                // leaves out Layer III's 529 decoder samples, which the
                // decoder drops itself.
                let (delay, padding) = info.gaps.unwrap_or_default();
                self.delay = delay as i64;
                self.duration =
                    info.frames.map(|n| to_hns(n as i64 * frame.samples - delay as i64 - padding as i64, frame.rate));
                self.vbr = Some(info);
                continue;
            }
            let mut kind = TrackKind::Audio { codec: frame.codec, sample_rate: frame.rate, channels: frame.channels };
            let same = tracks.first().is_some_and(|t| match frame.codec {
                AudioCodec::Aac => crate::aac::core_config(&t.config).is_some_and(|c| c[..] == frame.config[..]),
                // The config is the first frame's header, learned later.
                AudioCodec::Mp3 => t.kind == kind,
                _ => t.kind == kind && t.config == frame.config,
            });
            if !same {
                let gaps = self.vbr.as_ref().and_then(|v| Some((v.frames, v.gaps?)));
                let mut config = frame.config.clone();
                // Frames stay timed at the core rate.
                if frame.codec == AudioCodec::Aac
                    && let Some((sbr, rate, channels)) = crate::aac::implicit_sbr(&frame.config, &data[frame.header..])
                {
                    kind = TrackKind::Audio { codec: frame.codec, sample_rate: rate, channels };
                    config = sbr;
                }
                *tracks = vec![Track {
                    id: TRACK,
                    kind,
                    config,
                    language: None,
                    audio_start: gaps.map(|_| 0),
                    audio_end: gaps.and_then(|(frames, (delay, padding))| {
                        Some(to_hns(frames? as i64 * frame.samples - delay as i64 - padding as i64, frame.rate))
                    }),
                }];
                self.changed = true;
            }
            let pts = to_hns(self.samples - self.delay, frame.rate);
            self.samples += frame.samples;
            queue.push_back(Packet {
                track: TRACK,
                data: data[frame.header..].to_vec(),
                pts,
                dts: pts,
                duration: to_hns(frame.samples, frame.rate),
                keyframe: true,
                discontinuity: false,
            });
            return Ok(true);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::clock::HNS_PER_SEC;
    use crate::test_signals::{decode_file, sine_shift};
    use crate::Demuxer;

    /// MP3 with a LAME tag plays from the end of the encoder's delay at 0,
    /// to where its padding starts, as other players have it: 0.3 s of a
    /// 440 Hz sine at 1/8 from LAME, MPEG-1 at 48 kHz and MPEG-2 at 24 kHz.
    #[test]
    fn lame_tag_starts_the_sound_at_0() {
        for (name, rate) in [("sine_lame.mp3", 48_000), ("sine_lame_24k.mp3", 24_000)] {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/demuxer/testdata").join(name);
            let mut demuxer = Demuxer::open(std::io::BufReader::new(std::fs::File::open(&path).unwrap())).unwrap();
            let track = demuxer.tracks()[0].clone();
            assert_eq!((track.audio_start, track.audio_end), (Some(0), Some(HNS_PER_SEC * 3 / 10)), "{name}");
            assert_eq!(demuxer.duration(), Some(HNS_PER_SEC * 3 / 10), "{name}");
            // LAME's delay is 576 samples.
            assert_eq!(demuxer.read().unwrap().unwrap().pts, -576 * HNS_PER_SEC / rate as i64, "{name}");
            let (decoded, first) = decode_file(&path);
            assert_eq!((first, decoded.len()), (0, rate as usize * 3 / 10), "{name}");
            assert_eq!(sine_shift(&decoded, rate, (440.0, 0.125, rate as i64 * 3 / 10), 150), 0, "{name}");
        }
    }
}
