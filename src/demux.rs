//! Reads back fragmented MP4 files this crate wrote: the init segment and,
//! per fragment, where it sits and what a new file needs to rebase it. Only the
//! `moof` boxes are read; sample data stays on disk.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use crate::clock::HNS_PER_SEC;
use crate::codec::AudioCodec;
use crate::subtitle::SubtitleCodec;
use crate::error::{Error, Result};
use crate::mux::VIDEO_TRACK;
use crate::output::Fragment;

/// One fragment found in a file.
pub(crate) struct Found {
    /// File offset of the `moof`.
    pub moof_at: u64,
    /// File offset of the `mdat` that follows the `moof`.
    pub mdat_at: u64,
    pub mdat_len: u64,
    /// The `moof` alone in `data`, with its offsets filled in.
    pub fragment: Fragment,
}

pub(crate) struct Scanned {
    pub init: Vec<u8>,
    pub fragments: Vec<Found>,
}

/// Size and type of the box at the reader's position, and its header length.
fn header(file: &mut File) -> std::io::Result<Option<(u64, [u8; 4], u64)>> {
    let mut head = [0u8; 8];
    match file.read_exact(&mut head) {
        Ok(()) => {}
        Err(err) if err.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(err) => return Err(err),
    }
    let kind: [u8; 4] = head[4..].try_into().unwrap();
    let size = u32::from_be_bytes(head[..4].try_into().unwrap()) as u64;
    Ok(Some(match size {
        1 => {
            let mut large = [0u8; 8];
            file.read_exact(&mut large)?;
            (u64::from_be_bytes(large), kind, 16)
        }
        // To the end of the file: only an `mdat` being written does this.
        0 => (u64::MAX, kind, 8),
        size => (size, kind, 8),
    }))
}

/// Scans `file`. A fragment cut off by a crash ends the scan without an error.
pub(crate) fn scan(file: &mut File) -> Result<Scanned> {
    let length = file.metadata()?.len();
    file.seek(SeekFrom::Start(0))?;
    let mut init = Vec::new();
    let mut timescales = HashMap::new();
    let mut fragments = Vec::new();
    let mut at = 0u64;
    while let Some((size, kind, head_len)) = header(file)? {
        if size < head_len || at.saturating_add(size) > length {
            break;
        }
        match &kind {
            b"ftyp" | b"moov" => {
                let mut data = vec![0u8; size as usize];
                data[..4].copy_from_slice(&(size as u32).to_be_bytes());
                data[4..8].copy_from_slice(&kind);
                file.read_exact(&mut data[8..])?;
                if &kind == b"moov" {
                    timescales = track_timescales(&data[8..]);
                }
                init.extend_from_slice(&data);
            }
            b"moof" => {
                let mut moof = vec![0u8; size as usize];
                moof[..4].copy_from_slice(&(size as u32).to_be_bytes());
                moof[4..8].copy_from_slice(&kind);
                file.read_exact(&mut moof[8..])?;
                let Some((mdat_size, mdat_kind, mdat_head)) = header(file)? else { break };
                let mdat_at = at + size;
                if &mdat_kind != b"mdat" || mdat_size < mdat_head || mdat_at.saturating_add(mdat_size) > length {
                    break;
                }
                let fragment = read_moof(moof, &timescales)
                    .ok_or(Error::Unsupported("a fragment this crate can't read".into()))?;
                fragments.push(Found { moof_at: at, mdat_at, mdat_len: mdat_size, fragment });
                at = mdat_at + mdat_size;
                file.seek(SeekFrom::Start(at))?;
                continue;
            }
            _ => {
                file.seek(SeekFrom::Current((size - head_len) as i64))?;
            }
        }
        at += size;
    }
    if init.is_empty() {
        return Err(Error::Unsupported("no MP4 header in the segment".into()));
    }
    Ok(Scanned { init, fragments })
}

/// Children of a box body: `(type, offset of the box in body, box bytes)`.
pub(crate) fn children(body: &[u8]) -> impl Iterator<Item = ([u8; 4], usize, &[u8])> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let size = u32::from_be_bytes(body.get(at..at + 4)?.try_into().ok()?) as usize;
        let kind: [u8; 4] = body.get(at + 4..at + 8)?.try_into().ok()?;
        let item = body.get(at..at + size.max(8))?;
        let start = at;
        at += size.max(8);
        Some((kind, start, item))
    })
}

pub(crate) fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

/// Track id to media timescale, from `moov`'s body.
fn track_timescales(moov: &[u8]) -> HashMap<u32, u32> {
    let mut out = HashMap::new();
    for (_, _, trak) in children(moov).filter(|(kind, ..)| kind == b"trak") {
        let body = &trak[8..];
        let id = children(body).find(|(kind, ..)| kind == b"tkhd").and_then(|(_, _, tkhd)| {
            let version = *tkhd.get(8)?;
            u32_at(tkhd, if version == 1 { 28 } else { 20 })
        });
        let scale = children(body)
            .find(|(kind, ..)| kind == b"mdia")
            .and_then(|(_, _, mdia)| children(&mdia[8..]).find(|(kind, ..)| kind == b"mdhd"))
            .and_then(|(_, _, mdhd)| {
                let version = *mdhd.get(8)?;
                u32_at(mdhd, if version == 1 { 28 } else { 20 })
            });
        if let (Some(id), Some(scale)) = (id, scale) {
            out.insert(id, scale);
        }
    }
    out
}

/// What a file needs from a `moof`: sequence and `tfdt` offsets, times and key.
fn read_moof(moof: Vec<u8>, timescales: &HashMap<u32, u32>) -> Option<Fragment> {
    let body_at = 8;
    let mut sequence_at = None;
    let mut times = Vec::new();
    let (mut start, mut end, mut key) = (i64::MAX, i64::MIN, false);
    for (kind, offset, item) in children(&moof[body_at..]) {
        let item_at = body_at + offset;
        if &kind == b"mfhd" {
            sequence_at = Some(item_at + 12);
            continue;
        }
        if &kind != b"traf" {
            continue;
        }
        let (mut track, mut time, mut duration, mut first_flags) = (None, None, 0u64, None);
        let mut default_duration = 0u64;
        for (kind, offset, child) in children(&item[8..]) {
            let child_at = item_at + 8 + offset;
            match &kind {
                b"tfhd" => {
                    track = u32_at(child, 12);
                    // Optional fields: base data offset (8 bytes), description index, duration.
                    let flags = u32_at(child, 8)?;
                    if flags & 0x08 != 0 {
                        let at = 16 + if flags & 0x01 != 0 { 8 } else { 0 } + if flags & 0x02 != 0 { 4 } else { 0 };
                        default_duration = u32_at(child, at)? as u64;
                    }
                }
                b"tfdt" => {
                    // Only the 64-bit form, which this crate writes, can be patched in place.
                    if child.get(8) != Some(&1) {
                        return None;
                    }
                    time = Some((child_at + 12, u64::from_be_bytes(child.get(12..20)?.try_into().ok()?)));
                }
                b"trun" => {
                    let flags = u32_at(child, 8)? & 0x00ff_ffff;
                    let count = u32_at(child, 12)? as usize;
                    let mut at = 16;
                    if flags & 0x1 != 0 {
                        at += 4;
                    }
                    if flags & 0x4 != 0 {
                        first_flags = u32_at(child, at);
                        at += 4;
                    }
                    let per = [0x100, 0x200, 0x400, 0x800].iter().filter(|&&f| flags & f != 0).count() * 4;
                    if flags & 0x100 == 0 {
                        duration += count as u64 * default_duration;
                    }
                    for i in 0..count {
                        let sample = at + i * per;
                        if flags & 0x100 != 0 {
                            duration += u32_at(child, sample)? as u64;
                        }
                        if i == 0 && flags & 0x400 != 0 && first_flags.is_none() {
                            let skip = [0x100, 0x200].iter().filter(|&&f| flags & f != 0).count() * 4;
                            first_flags = u32_at(child, sample + skip);
                        }
                    }
                }
                _ => {}
            }
        }
        let (track, (time_at, time)) = (track?, time?);
        let scale = *timescales.get(&track)?;
        let to_hns = |t: u64| (t as i128 * HNS_PER_SEC as i128 / scale as i128) as i64;
        times.push((time_at, scale, track));
        start = start.min(to_hns(time));
        if track == VIDEO_TRACK {
            end = to_hns(time + duration);
            // sample_is_non_sync_sample is bit 16.
            key = first_flags.is_some_and(|f| f & 0x0001_0000 == 0);
        }
    }
    let moof_len = moof.len();
    let (sequence_at, end) = (sequence_at?, end.max(start));
    Some(Fragment { data: moof, moof_len, sequence_at, times, start, end, key, padding: Vec::new() })
}

/// One sample of a track run.
#[derive(Clone, Copy)]
pub(crate) struct Sample {
    pub size: u32,
    pub duration: u32,
    /// Composition offset, in the track's timescale.
    pub offset: i32,
    pub key: bool,
}

/// One track's samples in a fragment, stored back to back.
pub(crate) struct Run {
    pub track: u32,
    /// Decode time of the first sample, in the track's timescale.
    pub time: u64,
    /// Where the samples start, from the start of the `moof`.
    pub data_offset: u64,
    pub samples: Vec<Sample>,
}

/// Every track run of a `moof` (the whole box), for files whose data offsets
/// count from the `moof`, as this crate's do.
pub(crate) fn runs(moof: &[u8]) -> Option<Vec<Run>> {
    let mut out = Vec::new();
    for (kind, _, traf) in children(moof.get(8..)?) {
        if &kind != b"traf" {
            continue;
        }
        let (mut track, mut time) = (None, 0u64);
        let (mut default_duration, mut default_size, mut default_flags) = (0, 0, 0);
        for (kind, _, child) in children(&traf[8..]) {
            match &kind {
                b"tfhd" => {
                    let flags = u32_at(child, 8)? & 0x00ff_ffff;
                    track = u32_at(child, 12);
                    let mut at = 16;
                    for (bit, len) in [(0x1, 8), (0x2, 4)] {
                        if flags & bit != 0 {
                            at += len;
                        }
                    }
                    if flags & 0x8 != 0 {
                        default_duration = u32_at(child, at)?;
                        at += 4;
                    }
                    if flags & 0x10 != 0 {
                        default_size = u32_at(child, at)?;
                        at += 4;
                    }
                    if flags & 0x20 != 0 {
                        default_flags = u32_at(child, at)?;
                    }
                }
                b"tfdt" => {
                    time = if child.get(8) == Some(&1) {
                        u64::from_be_bytes(child.get(12..20)?.try_into().ok()?)
                    } else {
                        u32_at(child, 12)? as u64
                    };
                }
                b"trun" => {
                    let version = *child.get(8)?;
                    let flags = u32_at(child, 8)? & 0x00ff_ffff;
                    let count = u32_at(child, 12)? as usize;
                    let mut at = 16;
                    let mut data_offset = 0;
                    if flags & 0x1 != 0 {
                        data_offset = u32_at(child, at)? as i32 as i64;
                        at += 4;
                    }
                    let mut first_flags = None;
                    if flags & 0x4 != 0 {
                        first_flags = u32_at(child, at);
                        at += 4;
                    }
                    let mut samples = Vec::with_capacity(count);
                    for i in 0..count {
                        let mut field = |bit: u32, default: u32| -> Option<u32> {
                            if flags & bit == 0 {
                                return Some(default);
                            }
                            let value = u32_at(child, at)?;
                            at += 4;
                            Some(value)
                        };
                        let duration = field(0x100, default_duration)?;
                        let size = field(0x200, default_size)?;
                        let sample_flags = field(0x400, default_flags)?;
                        let offset = field(0x800, 0)?;
                        let sample_flags = if i == 0 { first_flags.unwrap_or(sample_flags) } else { sample_flags };
                        let offset = if version == 0 { offset.min(i32::MAX as u32) as i32 } else { offset as i32 };
                        samples.push(Sample { size, duration, offset, key: sample_flags & 0x0001_0000 == 0 });
                    }
                    let next = time + samples.iter().map(|s| s.duration as u64).sum::<u64>();
                    out.push(Run { track: track?, time, data_offset: data_offset.max(0) as u64, samples });
                    time = next;
                }
                _ => {}
            }
        }
    }
    Some(out)
}

/// What a track of an init segment is.
pub(crate) enum Media {
    /// `fourcc` of the sample entry: `avc1`, `hvc1` or `av01`, or `avc3`
    /// and `hev1` from other muxers.
    Video { fourcc: [u8; 4], width: u16, height: u16 },
    Audio { codec: AudioCodec, sample_rate: u32, channels: u16 },
    /// `default`, `forced` and `language` from this crate's own `tsub`
    /// entry, which Matroska output reads.
    Subtitle { codec: SubtitleCodec, default: bool, forced: bool, language: Option<String> },
}

/// One track of an init segment.
pub(crate) struct TrackInfo {
    pub id: u32,
    pub timescale: u32,
    pub media: Media,
    /// `avcC`/`hvcC`/`av1C` contents, or the AAC `AudioSpecificConfig`.
    pub config: Vec<u8>,
    pub name: Option<String>,
    /// Media time presentation starts at (the B-frame delay), in the timescale.
    pub delay: u64,
    /// How long the one edit presents, in the movie's timescale.
    pub edit: Option<u64>,
    /// How long empty edits before it present nothing, in the movie's
    /// timescale: the track starts that late.
    pub lead: u64,
    /// How PCM samples are stored, where packets need them changed.
    pub pcm: PcmStorage,
}

/// PCM samples stored other than as packets carry them: little endian,
/// 8-bit ones unsigned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PcmStorage {
    #[default]
    AsPackets,
    /// Big endian samples of this many bytes.
    BigEndian(usize),
    /// Signed 8-bit samples.
    Signed8,
}

impl PcmStorage {
    /// Turns stored samples into what packets carry.
    pub fn convert(self, data: &mut [u8]) {
        match self {
            Self::AsPackets => {}
            Self::BigEndian(bytes) => data.chunks_exact_mut(bytes.max(1)).for_each(<[u8]>::reverse),
            Self::Signed8 => data.iter_mut().for_each(|b| *b ^= 0x80),
        }
    }

    /// Storage of `bits` wide samples, in big endian or not; 8-bit ones signed or not.
    fn of(bits: u32, big: bool, signed: bool) -> Self {
        match bits {
            8 if signed => Self::Signed8,
            8 => Self::AsPackets,
            _ if big => Self::BigEndian(bits as usize / 8),
            _ => Self::AsPackets,
        }
    }
}

/// The first child box of `body` named `name`, whole.
pub(crate) fn find<'a>(body: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    children(body).find(|(kind, ..)| kind == name).map(|(_, _, b)| b)
}

/// An MPEG audio frame header of free bitrate, for the layer, rate and
/// channels of a track.
fn mpeg_audio_header(layer: u8, sample_rate: u32, channels: u16) -> Vec<u8> {
    // Versions 3 (MPEG-1), 2 (MPEG-2) and 0 (MPEG-2.5) and their rates.
    const RATES: [(u8, [u32; 3]); 3] =
        [(3, [44_100, 48_000, 32_000]), (2, [22_050, 24_000, 16_000]), (0, [11_025, 12_000, 8_000])];
    let (version, rate) = RATES
        .iter()
        .find_map(|(v, rates)| rates.iter().position(|&r| r == sample_rate).map(|i| (*v, i as u8)))
        .unwrap_or((3, 0));
    let mode = if channels == 1 { 0xc0 } else { 0 };
    vec![0xff, 0xe0 | version << 3 | (4 - layer) << 1 | 1, rate << 2, mode]
}

/// The tracks of an init segment (`ftyp` + `moov`) this crate wrote.
pub(crate) fn tracks(init: &[u8]) -> Option<Vec<TrackInfo>> {
    let moov = find(init, b"moov")?;
    children(&moov[8..]).filter(|(kind, ..)| kind == b"trak").map(|(_, _, trak)| track(&trak[8..])).collect()
}

/// One track from a `trak` body.
pub(crate) fn track(body: &[u8]) -> Option<TrackInfo> {
    let tkhd = find(body, b"tkhd")?;
    let id = u32_at(tkhd, if tkhd.get(8) == Some(&1) { 28 } else { 20 })?;
    let mdia = find(body, b"mdia")?;
    let mdhd = find(&mdia[8..], b"mdhd")?;
    let timescale = u32_at(mdhd, if mdhd.get(8) == Some(&1) { 28 } else { 20 })?;
    let stbl = find(&find(&find(&mdia[8..], b"minf")?[8..], b"stbl")?[8..], b"stsd")?;
    // stsd: header, version and flags, entry count, then the entry.
    let entry = children(stbl.get(16..)?).next()?.2;
    let fourcc: [u8; 4] = entry.get(4..8)?.try_into().ok()?;
    let sound = [
        b"mp4a", b".mp3", b"Opus", b"fLaC", b"alac", b"ac-3", b"ec-3", b"dtsc", b"dtsh", b"dtsl", b"dtse", b"ipcm",
        b"fpcm", b"lpcm", b"sowt", b"twos", b"NONE", b"raw ", b"in24", b"in32", b"fl32", b"fl64",
    ];
    let mut pcm = PcmStorage::AsPackets;
    let (media, config) = if sound.contains(&&fourcc) {
        let mut channels = u16::from_be_bytes(entry.get(24..26)?.try_into().ok()?);
        let mut sample_rate = u32_at(entry, 32)? >> 16;
        // QuickTime sound descriptions grow with their version.
        let boxes = match u16::from_be_bytes(entry.get(16..18)?.try_into().ok()?) {
            1 => entry.get(52..)?,
            2 => {
                sample_rate = f64::from_bits(u64::from_be_bytes(entry.get(40..48)?.try_into().ok()?)).round() as u32;
                channels = u32_at(entry, 48)? as u16;
                entry.get(72..)?
            }
            _ => entry.get(36..)?,
        };
        // QuickTime puts the `esds` inside a `wave`.
        let esds = find(boxes, b"esds").or_else(|| find(find(boxes, b"wave")?.get(8..)?, b"esds"));
        let (codec, config) = match &fourcc {
            b"Opus" => (AudioCodec::Opus, opus_head(find(boxes, b"dOps")?.get(8..)?)?),
            // The STREAMINFO block after its 4 byte header.
            b"fLaC" => (AudioCodec::Flac, find(boxes, b"dfLa")?.get(16..50)?.to_vec()),
            b".mp3" => (AudioCodec::Mp3, Vec::new()),
            // Little endian samples of the size `pcmC` gives.
            // Samples of the size `pcmC` gives, little endian where its flag says.
            b"ipcm" | b"fpcm" => {
                let pcmc = find(boxes, b"pcmC")?;
                let (bits, float) = (*pcmc.get(13)? as u32, &fourcc == b"fpcm");
                pcm = PcmStorage::of(bits, pcmc.get(12)? & 1 == 0, true);
                (AudioCodec::Pcm, crate::demuxer::pcm_config(bits, float))
            }
            // QuickTime's: the flags of a version 2 description, or the
            // format and the entry's sample size, big endian unless an
            // `enda` says otherwise.
            b"lpcm" => {
                let (bits, flags) = (u32_at(entry, 56)?, u32_at(entry, 60)?);
                pcm = PcmStorage::of(bits, flags & 2 != 0, flags & 4 != 0);
                (AudioCodec::Pcm, crate::demuxer::pcm_config(bits, flags & 1 != 0))
            }
            b"sowt" | b"twos" | b"NONE" | b"raw " | b"in24" | b"in32" | b"fl32" | b"fl64" => {
                let bits = match &fourcc {
                    b"in24" => 24,
                    b"in32" | b"fl32" => 32,
                    b"fl64" => 64,
                    b"raw " => 8,
                    _ => u16::from_be_bytes(entry.get(26..28)?.try_into().ok()?) as u32,
                };
                let enda = find(boxes, b"wave").and_then(|w| find(w.get(8..)?, b"enda")).or_else(|| find(boxes, b"enda"));
                let little = &fourcc == b"sowt" || enda.and_then(|e| e.get(9)).is_some_and(|&b| b != 0);
                pcm = PcmStorage::of(bits, !little, &fourcc != b"raw ");
                (AudioCodec::Pcm, crate::demuxer::pcm_config(bits, matches!(&fourcc, b"fl32" | b"fl64")))
            }
            b"alac" => {
                // The cookie after the box's header and flags; QuickTime
                // puts the box inside a `wave`.
                let cookie = find(boxes, b"alac").or_else(|| find(find(boxes, b"wave")?.get(8..)?, b"alac"))?.get(12..36)?.to_vec();
                // Its rate holds past 65535 Hz, where the entry's can't.
                let config = crate::alac::AlacConfig::parse(&cookie)?;
                (sample_rate, channels) = (config.sample_rate, config.channels as u16);
                (AudioCodec::Alac, cookie)
            }
            b"ac-3" | b"ec-3" => {
                let eac3 = &fourcc == b"ec-3";
                // The entry's channel count is often just 2; the box tells.
                let body = find(boxes, if eac3 { b"dec3" } else { b"dac3" }).and_then(|b| b.get(8..)).unwrap_or_default();
                if let Some(format) = crate::ac3::specific_format(eac3, body) {
                    (sample_rate, channels) = format;
                }
                (if eac3 { AudioCodec::Eac3 } else { AudioCodec::Ac3 }, body.to_vec())
            }
            // The stream's rate and channels come with its first frame.
            b"dtsc" | b"dtsh" | b"dtsl" | b"dtse" => {
                (AudioCodec::Dts, find(boxes, b"ddts").and_then(|b| b.get(8..)).unwrap_or_default().to_vec())
            }
            _ => match audio_config(esds?.get(12..)?)? {
                (0x6b | 0x69, _) => (AudioCodec::Mp3, Vec::new()),
                // MPEG-4 audio object types 32 to 34: MPEG-1/2 layers 1 to 3,
                // kept as a frame header that tells the layer.
                (0x40, config) if config.first().is_some_and(|&b| b >> 3 == 31)
                    && config.get(1).is_some_and(|&b| ((config[0] & 7) << 3 | b >> 5) <= 2) =>
                {
                    let layer = ((config[0] & 7) << 3 | config[1] >> 5) + 1;
                    (AudioCodec::Mp3, mpeg_audio_header(layer, sample_rate, channels))
                }
                // Vorbis headers, as this crate's writer passes them to Matroska.
                (0xdd, config) => (AudioCodec::Vorbis, config),
                // DTS and its DTS-HD forms by object type, with no `ddts` box.
                (0xa9..=0xac, _) => (AudioCodec::Dts, Vec::new()),
                (_, config) => (AudioCodec::Aac, config),
            },
        };
        (Media::Audio { codec, sample_rate, channels }, config)
    } else if matches!(&fourcc, b"tx3g" | b"wvtt") {
        let codec = if &fourcc == b"tx3g" { SubtitleCodec::MovText } else { SubtitleCodec::WebVtt };
        (Media::Subtitle { codec, default: false, forced: false, language: None }, Vec::new())
    } else if &fourcc == b"tsub" {
        // The format, the flags, then the language and the configuration.
        let (code, flags) = (*entry.get(16)?, *entry.get(17)?);
        let boxes = entry.get(18..)?;
        let language = find(boxes, b"tlng").map(|b| String::from_utf8_lossy(&b[8..]).into_owned());
        let config = find(boxes, b"tcpr").map_or_else(Vec::new, |b| b[8..].to_vec());
        let codec = crate::side::codec_of(code);
        (Media::Subtitle { codec, default: flags & 1 != 0, forced: flags & 2 != 0, language }, config)
    } else {
        let width = u16::from_be_bytes(entry.get(32..34)?.try_into().ok()?);
        let height = u16::from_be_bytes(entry.get(34..36)?.try_into().ok()?);
        let mut fourcc = fourcc;
        let config = if matches!(&fourcc, b"mp4v" | b"m1v " | b"m2v1") {
            // MPEG-1 and MPEG-2 video: the `esds` object types 0x60 to 0x65
            // and 0x6a, its decoder information the sequence header. It
            // shows as `mp2v` from here on, and JPEG pictures, 0x6c, as `jpeg`.
            let esds = children(entry.get(86..)?).find(|(kind, ..)| kind == b"esds");
            let (object, config) = match esds {
                Some((_, _, b)) => audio_config(b.get(12..)?)?,
                None => (0x61, Vec::new()),
            };
            if object == 0x6c {
                fourcc = *b"jpeg";
                Vec::new()
            } else {
                if !matches!(object, 0x60..=0x65 | 0x6a) {
                    return None;
                }
                fourcc = *b"mp2v";
                config
            }
        } else if crate::prores::is_prores(&fourcc) {
            // ProRes has no decoder record: the code tells the profile.
            fourcc.to_vec()
        } else if crate::mjpeg::is_mov_code(&fourcc) {
            // Motion JPEG neither: the field order, if `fiel` says two fields.
            let fiel = children(entry.get(86..)?).find(|(kind, ..)| kind == b"fiel");
            let fields = fiel.and_then(|(_, _, b)| b.get(8..10)).filter(|f| f[0] == 2);
            fields.map_or(Vec::new(), |f| crate::mjpeg::field_order(f[1] as u64))
        } else {
            children(entry.get(86..)?)
                .find(|(kind, ..)| matches!(kind, b"avcC" | b"hvcC" | b"av1C" | b"vpcC"))
                .map(|(_, _, b)| b[8..].to_vec())?
        };
        (Media::Video { fourcc, width, height }, config)
    };
    let name = find(body, b"udta")
        .and_then(|udta| find(&udta[8..], b"name"))
        .map(|n| String::from_utf8_lossy(&n[8..]).into_owned());
    // Empty edits (media time -1) first, then the edit that presents.
    let entries = find(body, b"edts").and_then(|edts| find(&edts[8..], b"elst")).map_or_else(Vec::new, |elst| {
        let long = elst.get(8) == Some(&1);
        let size = if long { 20 } else { 12 };
        let count = u32_at(elst, 12).unwrap_or(0) as usize;
        (0..count.min(elst.len() / size))
            .map_while(|i| {
                let entry = elst.get(16 + i * size..16 + (i + 1) * size)?;
                Some(match long {
                    false => (u32_at(entry, 0)? as u64, u32_at(entry, 4)? as i32 as i64),
                    true => {
                        let duration = u64::from_be_bytes(entry[..8].try_into().ok()?);
                        (duration, u64::from_be_bytes(entry[8..16].try_into().ok()?) as i64)
                    }
                })
            })
            .collect()
    });
    let empty = entries.iter().take_while(|(_, time)| *time < 0).count();
    let lead = entries[..empty].iter().map(|(duration, _)| duration).sum();
    let delay = entries.get(empty).map_or(0, |(_, time)| *time).max(0) as u64;
    let last = entries.get(empty).filter(|_| entries.len() == empty + 1);
    let edit = last.map(|(duration, _)| *duration).filter(|&d| d > 0);
    Some(TrackInfo { id, timescale, media, config, name, delay, edit, lead, pcm })
}

/// An `OpusHead` from a `dOps` body.
pub(crate) fn opus_head(dops: &[u8]) -> Option<Vec<u8>> {
    let mut head = b"OpusHead".to_vec();
    head.push(1);
    head.push(*dops.get(1)?);
    head.extend_from_slice(&u16::from_be_bytes(dops.get(2..4)?.try_into().ok()?).to_le_bytes());
    head.extend_from_slice(&u32_at(dops, 4)?.to_le_bytes());
    head.extend_from_slice(&u16::from_be_bytes(dops.get(8..10)?.try_into().ok()?).to_le_bytes());
    // The mapping family, and for the others the stream counts and mapping.
    let family = *dops.get(10)?;
    head.push(family);
    if family != 0 {
        head.extend_from_slice(dops.get(11..13 + *dops.get(1)? as usize)?);
    }
    Some(head)
}

/// The object type and `DecoderSpecificInfo` (empty when there is none)
/// inside an `esds` body's descriptors.
pub(crate) fn audio_config(mut data: &[u8]) -> Option<(u8, Vec<u8>)> {
    let mut object = 0;
    // Tags: 3 ES, 4 DecoderConfig, 5 DecoderSpecificInfo.
    loop {
        let Some(&tag) = data.first() else {
            return Some((object, Vec::new()));
        };
        let mut len = 0usize;
        let mut at = 1;
        loop {
            let byte = *data.get(at)?;
            len = len << 7 | (byte & 0x7f) as usize;
            at += 1;
            if byte & 0x80 == 0 {
                break;
            }
        }
        let body = data.get(at..at + len)?;
        match tag {
            // ES_ID and flags; this crate writes none of the optional fields.
            3 => data = body.get(3..)?,
            // Object type, stream type, buffer size and bitrates.
            4 => {
                object = *body.first()?;
                data = body.get(13..)?;
            }
            5 => return Some((object, body.to_vec())),
            _ => data = data.get(at + len..)?,
        }
    }
}
