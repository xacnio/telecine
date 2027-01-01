//! MPEG transport stream output. Each fragment the writer builds becomes PES
//! packets in decode order, after a PAT and PMT, so any cut of the file plays.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::clock::HNS_PER_SEC;
use crate::codec::AudioCodec;
use crate::demux::{self, Media, TrackInfo};
use crate::error::{Error, Result};
use crate::output::Fragment;

const PACKET: usize = 188;
const PMT_PID: u16 = 0x1000;
const FIRST_PID: u16 = 0x100;
/// Where times start, 90 kHz: room for B-frames and audio priming before 0.
const START: i64 = 126_000;
/// How far the clock runs ahead of decoding, 90 kHz.
const PCR_LEAD: i64 = 9_000;

/// How one track is carried.
struct Stream {
    pid: u16,
    stream_type: u8,
    stream_id: u8,
    /// Its descriptors in the program map.
    descriptors: Vec<u8>,
    kind: Kind,
    timescale: u32,
    delay: i64,
    counter: u8,
}

enum Kind {
    /// Length-prefixed NAL units; the parameter sets and the access unit
    /// delimiter go in front of each picture.
    Video { hevc: bool, sets: Vec<Vec<u8>>, length: usize },
    /// MPEG-1 or MPEG-2 video: the sequence header goes in front of
    /// keyframes that lack it.
    Mpeg { headers: Vec<u8> },
    /// Each frame gets an ADTS header from the AudioSpecificConfig.
    Aac { header: [u8; 7] },
    /// Frames as they are: MPEG audio, AC-3, E-AC-3.
    Plain,
    Dts,
    Opus,
}

impl Stream {
    fn new(pid: u16, stream_type: u8, stream_id: u8, descriptors: Vec<u8>, kind: Kind, track: &TrackInfo) -> Self {
        let (timescale, delay) = (track.timescale, track.delay as i64);
        Self { pid, stream_type, stream_id, descriptors, kind, timescale, delay, counter: 0 }
    }
}

/// An MPEG-TS file being written.
pub(crate) struct TsSink {
    out: BufWriter<File>,
    offset: u64,
    streams: Vec<(u32, Stream)>,
    pcr_pid: u16,
    pat: Vec<u8>,
    pmt: Vec<u8>,
    tables_counter: (u8, u8),
    /// Subtracted from every time, 100 ns.
    base: Option<i64>,
    buffer: Vec<u8>,
}

impl TsSink {
    pub fn create(path: &Path, init: &[u8]) -> Result<Self> {
        let tracks = demux::tracks(init).ok_or(Error::Unsupported("an MP4 header this crate can't read".into()))?;
        let mut streams = Vec::new();
        for (i, track) in tracks.iter().enumerate() {
            streams.push((track.id, stream(track, FIRST_PID + i as u16)?));
        }
        let pcr_pid = streams
            .iter()
            .find(|(_, s)| matches!(s.kind, Kind::Video { .. }))
            .or(streams.first())
            .map_or(FIRST_PID, |(_, s)| s.pid);
        let pat = section(0, 1, &[0, 1, 0xE0 | (PMT_PID >> 8) as u8, PMT_PID as u8]);
        let pmt = pmt(&streams, pcr_pid);
        Ok(Self {
            out: BufWriter::with_capacity(4 << 20, File::create(path)?),
            offset: 0,
            streams,
            pcr_pid,
            pat,
            pmt,
            tables_counter: (0, 0),
            base: None,
            buffer: Vec::new(),
        })
    }

    pub fn bytes(&self) -> u64 {
        self.offset
    }

    /// Writes a fragment: the tables, then every sample as a PES packet in
    /// decode order. `data` is the `moof` and its `mdat`.
    pub fn fragment(&mut self, fragment: &Fragment, data: &[u8]) -> Result<()> {
        if self.base.is_none() && !fragment.key {
            return Ok(());
        }
        let base = *self.base.get_or_insert(fragment.start);
        let runs = demux::runs(&data[..fragment.moof_len]).ok_or(Error::Unsupported("a fragment this crate can't read".into()))?;
        // (dts, pts, stream, key, bytes), 90 kHz.
        let mut samples = Vec::new();
        for run in &runs {
            let Some(index) = self.streams.iter().position(|(id, _)| *id == run.track) else { continue };
            let s = &self.streams[index].1;
            let scale = s.timescale.max(1) as i128;
            let to_90k = |t: i128| ((t * HNS_PER_SEC as i128 / scale) as i64 - base) * 9 / 1000 + START;
            let mut at = run.data_offset as usize;
            let mut time = run.time as i128;
            for sample in &run.samples {
                let dts = to_90k(time - s.delay as i128);
                let pts = to_90k(time + sample.offset as i128 - s.delay as i128);
                let bytes = data
                    .get(at..at + sample.size as usize)
                    .ok_or(Error::Unsupported("a fragment shorter than its samples".into()))?;
                samples.push((dts.min(pts), pts, index, sample.key, bytes));
                at += sample.size as usize;
                time += sample.duration as i128;
            }
        }
        if samples.is_empty() {
            return Ok(());
        }
        samples.sort_by_key(|s| s.0);
        // DTS is registered as DTS1, DTS2 or DTS3 by its frames of 512, 1024
        // or 2048 samples.
        for &(_, _, index, _, bytes) in &samples {
            let s = &mut self.streams[index].1;
            if matches!(s.kind, Kind::Dts) && s.descriptors.is_empty() {
                let packing = crate::dts::Packing::of(bytes);
                let header = packing.and_then(|p| crate::dts::Header::parse(&p.pack(&bytes[..bytes.len().min(32) & !1])));
                let name = match header.map_or(16, |h| h.blocks) {
                    32 => b"DTS2",
                    64 => b"DTS3",
                    _ => b"DTS1",
                };
                s.descriptors = [&[0x05, 4][..], name].concat();
                self.pmt = pmt(&self.streams, self.pcr_pid);
            }
        }

        let mut out = std::mem::take(&mut self.buffer);
        out.clear();
        let (pat, pmt) = (self.pat.clone(), self.pmt.clone());
        let counter = &mut self.tables_counter;
        packets(&mut out, 0, &mut counter.0, &pat, None, false);
        packets(&mut out, PMT_PID, &mut counter.1, &pmt, None, false);
        let mut pes = Vec::new();
        for (dts, pts, index, key, bytes) in samples {
            let s = &mut self.streams[index].1;
            pes.clear();
            let payload = payload(&s.kind, key, bytes);
            pes_header(&mut pes, s.stream_id, pts, (dts != pts).then_some(dts), payload.len(), matches!(s.kind, Kind::Video { .. }));
            pes.extend_from_slice(&payload);
            let pcr = (s.pid == self.pcr_pid).then_some((dts - PCR_LEAD).max(0));
            packets(&mut out, s.pid, &mut s.counter, &pes, pcr, key);
        }
        self.out.write_all(&out)?;
        // Each fragment reaches the disk whole.
        self.out.flush()?;
        self.offset += out.len() as u64;
        self.buffer = out;
        Ok(())
    }

    pub fn finish(mut self) -> Result<u64> {
        self.out.flush()?;
        Ok(self.offset)
    }
}

/// The program map of `streams`.
fn pmt(streams: &[(u32, Stream)], pcr_pid: u16) -> Vec<u8> {
    let mut pmt = vec![0xE0 | (pcr_pid >> 8) as u8, pcr_pid as u8, 0xF0, 0];
    for (_, s) in streams {
        let descriptors = &s.descriptors;
        pmt.extend_from_slice(&[s.stream_type, 0xE0 | (s.pid >> 8) as u8, s.pid as u8]);
        pmt.extend_from_slice(&[0xF0 | (descriptors.len() >> 8) as u8, descriptors.len() as u8]);
        pmt.extend_from_slice(descriptors);
    }
    section(2, 1, &pmt)
}

/// How `track` is carried, on `pid`.
fn stream(track: &TrackInfo, pid: u16) -> Result<Stream> {
    let mut descriptors = Vec::new();
    let (stream_type, stream_id, kind) = match &track.media {
        Media::Video { fourcc, .. } => {
            let hevc = match fourcc {
                b"mp2v" => {
                    let mpeg1 = crate::mpeg2::is_mpeg1(&track.config);
                    let kind = Kind::Mpeg { headers: track.config.clone() };
                    return Ok(Stream::new(pid, if mpeg1 { 0x01 } else { 0x02 }, 0xE0, Vec::new(), kind, track));
                }
                b"avc1" | b"avc3" => false,
                b"hvc1" | b"hev1" => true,
                _ => return Err(Error::Unsupported("MPEG-TS output carries H.264, HEVC and MPEG-2 video".into())),
            };
            let (sets, length) = parameter_sets(&track.config, hevc)
                .ok_or(Error::Unsupported("a video track without readable parameter sets".into()))?;
            (if hevc { 0x24 } else { 0x1B }, 0xE0, Kind::Video { hevc, sets, length })
        }
        Media::Audio { codec, sample_rate, channels } => match codec {
            AudioCodec::Aac => {
                let header = adts_header(&track.config).ok_or(Error::Unsupported("an AAC track without its config".into()))?;
                (0x0F, 0xC0, Kind::Aac { header })
            }
            // MPEG-2 audio below 32 kHz.
            AudioCodec::Mp3 => (if *sample_rate < 32_000 { 0x04 } else { 0x03 }, 0xC0, Kind::Plain),
            AudioCodec::Opus if *channels <= 2 => {
                // Registration "Opus", and the channel count of mapping family 0.
                descriptors = vec![0x05, 4, b'O', b'p', b'u', b's', 0x7F, 2, 0x80, *channels as u8];
                (0x06, 0xBD, Kind::Opus)
            }
            // As DVB carries them: private data with an AC-3 or enhanced AC-3
            // descriptor that sets no flags.
            AudioCodec::Ac3 => {
                descriptors = vec![0x6A, 1, 0];
                (0x06, 0xBD, Kind::Plain)
            }
            AudioCodec::Eac3 => {
                descriptors = vec![0x7A, 1, 0];
                (0x06, 0xBD, Kind::Plain)
            }
            // Registered by its frame length, once the first frame tells it.
            AudioCodec::Dts => (0x06, 0xBD, Kind::Dts),
            AudioCodec::Opus => return Err(Error::Unsupported("Opus with more than two channels in MPEG-TS".into())),
            other => return Err(Error::Unsupported(format!("{other:?} in MPEG-TS output"))),
        },
        Media::Subtitle { .. } => return Err(Error::Unsupported("subtitles in MPEG-TS output".into())),
    };
    Ok(Stream::new(pid, stream_type, stream_id, descriptors, kind, track))
}

/// The parameter sets of an `avcC` or `hvcC`, and the NAL length size.
pub(crate) fn parameter_sets(config: &[u8], hevc: bool) -> Option<(Vec<Vec<u8>>, usize)> {
    let mut sets = Vec::new();
    let mut take = |data: &[u8], at: &mut usize| -> Option<()> {
        let size = u16::from_be_bytes(data.get(*at..*at + 2)?.try_into().ok()?) as usize;
        sets.push(data.get(*at + 2..*at + 2 + size)?.to_vec());
        *at += 2 + size;
        Some(())
    };
    if hevc {
        let length = (*config.get(21)? & 3) as usize + 1;
        let mut at = 23;
        for _ in 0..*config.get(22)? {
            let count = u16::from_be_bytes(config.get(at + 1..at + 3)?.try_into().ok()?);
            at += 3;
            for _ in 0..count {
                take(config, &mut at)?;
            }
        }
        Some((sets, length))
    } else {
        let length = (*config.get(4)? & 3) as usize + 1;
        let mut at = 6;
        for _ in 0..*config.get(5)? & 0x1F {
            take(config, &mut at)?;
        }
        let pps = *config.get(at)?;
        at += 1;
        for _ in 0..pps {
            take(config, &mut at)?;
        }
        Some((sets, length))
    }
}

/// The ADTS header for frames of an AudioSpecificConfig, length left blank.
pub(crate) fn adts_header(config: &[u8]) -> Option<[u8; 7]> {
    let object = config.first()? >> 3;
    let frequency = ((config.first()? & 7) << 1) | (config.get(1)? >> 7);
    let channels = (config.get(1)? >> 3) & 0xF;
    if object == 0 || frequency > 12 {
        return None;
    }
    // ADTS has profiles for the first four object types; HE-AAC (5, and 29
    // with parametric stereo) goes as its LC core, whose rate and channels
    // follow the object type, and decoders find the SBR data in the frames.
    let profile = if matches!(object, 5 | 29) { 1 } else { (object.min(4) - 1) & 3 };
    Some([0xFF, 0xF1, profile << 6 | frequency << 2 | channels >> 2, (channels & 3) << 6, 0, 0x1F, 0xFC])
}

/// `header` with the frame length of `size` payload bytes filled in.
pub(crate) fn adts(header: &[u8; 7], size: usize) -> [u8; 7] {
    let length = (size + 7) as u32;
    let mut h = *header;
    h[3] = (h[3] & 0xFC) | (length >> 11) as u8 & 3;
    h[4] = (length >> 3) as u8;
    h[5] = (h[5] & 0x1F) | ((length & 7) as u8) << 5;
    h
}

/// A sample as the elementary stream carries it.
fn payload(kind: &Kind, key: bool, sample: &[u8]) -> Vec<u8> {
    match kind {
        Kind::Video { hevc, sets, length } => {
            let mut out = Vec::with_capacity(sample.len() + 64);
            out.extend_from_slice(if *hevc { &[0, 0, 0, 1, 0x46, 0x01, 0x50] } else { &[0, 0, 0, 1, 0x09, 0xF0][..] });
            if key {
                for set in sets {
                    out.extend_from_slice(&[0, 0, 0, 1]);
                    out.extend_from_slice(set);
                }
            }
            let mut rest = sample;
            while rest.len() > *length {
                let size = rest[..*length].iter().fold(0usize, |v, &b| v << 8 | b as usize);
                let Some(nal) = rest.get(*length..*length + size) else { break };
                out.extend_from_slice(&[0, 0, 1]);
                out.extend_from_slice(nal);
                rest = &rest[*length + size..];
            }
            out
        }
        Kind::Aac { header } => {
            let mut out = adts(header, sample.len()).to_vec();
            out.extend_from_slice(sample);
            out
        }
        Kind::Mpeg { headers } => {
            let mut out = Vec::with_capacity(headers.len() + sample.len());
            if key && !sample.starts_with(&[0, 0, 1, 0xB3]) {
                out.extend_from_slice(headers);
            }
            out.extend_from_slice(sample);
            out
        }
        Kind::Plain | Kind::Dts => sample.to_vec(),
        Kind::Opus => {
            // The control header, then the size as runs of 255.
            let mut out = vec![0x7F, 0xE0];
            out.extend(std::iter::repeat_n(0xFF, sample.len() / 255));
            out.push((sample.len() % 255) as u8);
            out.extend_from_slice(sample);
            out
        }
    }
}

/// A PES header for `size` payload bytes. Video may leave the length open.
fn pes_header(out: &mut Vec<u8>, stream_id: u8, pts: i64, dts: Option<i64>, size: usize, video: bool) {
    let header = if dts.is_some() { 10 } else { 5 };
    let length = 3 + header + size;
    let length = if length > 0xFFFF && video { 0 } else { length.min(0xFFFF) };
    out.extend_from_slice(&[0, 0, 1, stream_id, (length >> 8) as u8, length as u8]);
    out.push(0x80 | if video { 0x04 } else { 0 });
    out.push(if dts.is_some() { 0xC0 } else { 0x80 });
    out.push(header as u8);
    timestamp(out, if dts.is_some() { 3 } else { 2 }, pts);
    if let Some(dts) = dts {
        timestamp(out, 1, dts);
    }
}

fn timestamp(out: &mut Vec<u8>, prefix: u8, t: i64) {
    let t = t as u64 & ((1 << 33) - 1);
    out.push(prefix << 4 | ((t >> 29) as u8 & 0x0E) | 1);
    out.extend_from_slice(&((((t >> 15) & 0x7FFF) << 1 | 1) as u16).to_be_bytes());
    out.extend_from_slice(&(((t & 0x7FFF) << 1 | 1) as u16).to_be_bytes());
}

/// A PSI section with its pointer field and CRC.
fn section(table: u8, id: u16, body: &[u8]) -> Vec<u8> {
    let length = 5 + body.len() + 4;
    let mut s = vec![0, table, 0xB0 | (length >> 8) as u8, length as u8, (id >> 8) as u8, id as u8, 0xC1, 0, 0];
    s.extend_from_slice(body);
    let crc = crc32(&s[1..]);
    s.extend_from_slice(&crc.to_be_bytes());
    s
}

/// The MPEG-2 CRC-32.
pub(crate) fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= (byte as u32) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 { crc << 1 ^ 0x04C1_1DB7 } else { crc << 1 };
        }
    }
    crc
}

/// Splits `data` into transport packets on `pid`. The first starts the unit,
/// carries `pcr` and marks a random access point when `key`; the last is
/// padded with adaptation field stuffing.
fn packets(out: &mut Vec<u8>, pid: u16, counter: &mut u8, data: &[u8], pcr: Option<i64>, key: bool) {
    let mut rest = data;
    let mut first = true;
    while !rest.is_empty() || first {
        // The adaptation field's body, after its length byte.
        let mut adaptation = None;
        if first && (pcr.is_some() || key) {
            let mut field = vec![if key { 0x40 } else { 0 } | if pcr.is_some() { 0x10 } else { 0 }];
            if let Some(pcr) = pcr {
                let base = pcr as u64 & ((1 << 33) - 1);
                field.extend_from_slice(&[
                    (base >> 25) as u8,
                    (base >> 17) as u8,
                    (base >> 9) as u8,
                    (base >> 1) as u8,
                    ((base & 1) << 7) as u8 | 0x7E,
                    0,
                ]);
            }
            adaptation = Some(field);
        }
        let room = PACKET - 4 - adaptation.as_ref().map_or(0, |a: &Vec<u8>| 1 + a.len());
        let take = rest.len().min(room);
        let stuffing = room - take;
        if stuffing > 0 {
            match &mut adaptation {
                Some(field) => field.extend(std::iter::repeat_n(0xFF, stuffing)),
                // A lone length byte of 0 is one byte of stuffing; more takes
                // the flags byte and 0xFF after it.
                None if stuffing == 1 => adaptation = Some(Vec::new()),
                None => {
                    let mut field = vec![0];
                    field.extend(std::iter::repeat_n(0xFF, stuffing - 2));
                    adaptation = Some(field);
                }
            }
        }
        let control = if adaptation.is_some() { 0x30 } else { 0x10 };
        out.extend_from_slice(&[0x47, (first as u8) << 6 | (pid >> 8) as u8 & 0x1F, pid as u8, control | *counter]);
        if let Some(field) = adaptation {
            out.push(field.len() as u8);
            out.extend_from_slice(&field);
        }
        out.extend_from_slice(&rest[..take]);
        rest = &rest[take..];
        *counter = (*counter + 1) & 0xF;
        first = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_of_a_pat() {
        // The PAT ffmpeg writes for one program on PID 0x1000.
        let pat = section(0, 1, &[0, 1, 0xF0, 0]);
        assert_eq!(pat.len(), 17);
        assert_eq!(crc32(&pat[1..]), 0);
    }

    #[test]
    fn packets_are_whole() {
        for size in [0, 1, 150, 182, 183, 184, 185, 400, 1000] {
            let data: Vec<u8> = (0..size).map(|i| i as u8).collect();
            for (pcr, key) in [(None, false), (Some(90_000), true), (None, true)] {
                let mut out = Vec::new();
                let mut counter = 0;
                packets(&mut out, 0x100, &mut counter, &data, pcr, key);
                assert_eq!(out.len() % PACKET, 0, "{size} {pcr:?} {key}");
                // The payloads put back together are the data.
                let mut back = Vec::new();
                for p in out.chunks(PACKET) {
                    assert_eq!(p[0], 0x47);
                    let mut at = 4;
                    if p[3] & 0x20 != 0 {
                        at += 1 + p[4] as usize;
                    }
                    back.extend_from_slice(&p[at..]);
                }
                assert_eq!(back, data, "{size} {pcr:?} {key}");
            }
        }
    }

    #[test]
    fn adts_headers() {
        // AAC LC, 48 kHz, stereo.
        let header = adts_header(&[0x11, 0x90]).unwrap();
        let h = adts(&header, 300);
        assert_eq!(h[..2], [0xFF, 0xF1]);
        assert_eq!(h[2] >> 6, 1);
        assert_eq!((h[2] >> 2) & 0xF, 3);
        assert_eq!(((h[2] & 1) << 2) | (h[3] >> 6), 2);
        let length = ((h[3] as usize & 3) << 11) | (h[4] as usize) << 3 | (h[5] as usize >> 5);
        assert_eq!(length, 307);
    }
}
