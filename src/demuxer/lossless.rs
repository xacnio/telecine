//! WAV (RIFF, RF64 and BW64) and native FLAC files.

use std::collections::VecDeque;
use std::io::Read;

use super::{to_hns, Input, Packet, Track, TrackKind};
use crate::clock::HNS_PER_SEC;
use crate::codec::AudioCodec;
use crate::error::{Error, Result};
use crate::flac::{self, StreamInfo};

/// The track id these files' packets carry.
const TRACK: u32 = 1;

/// PCM frames a WAV packet holds.
const WAV_PACKET: u64 = 4096;

/// A PCM track's config: bits per sample, then 1 for floats.
pub(crate) fn pcm_config(bits: u32, float: bool) -> Vec<u8> {
    vec![bits as u8, float as u8]
}

/// Bits per sample and whether they are floats, from a PCM track's config.
pub(crate) fn pcm_format(config: &[u8]) -> Option<(u32, bool)> {
    let (bits, float) = (*config.first()? as u32, *config.get(1)? == 1);
    let known = if float { matches!(bits, 32 | 64) } else { matches!(bits, 8 | 16 | 24 | 32) };
    known.then_some((bits, float))
}

pub(super) fn is_wav(head: &[u8]) -> bool {
    head.len() >= 12 && matches!(&head[..4], b"RIFF" | b"RF64" | b"BW64") && &head[8..12] == b"WAVE"
}

pub(super) fn is_flac(head: &[u8]) -> bool {
    head.starts_with(b"fLaC")
}

/// Fills `buf`; false if the stream ends first.
fn read_exact<R: Read>(input: &mut Input<R>, buf: &mut [u8]) -> Result<bool> {
    Ok(input.fill(buf)? == buf.len())
}

fn bad(what: &str) -> Error {
    Error::Unsupported(format!("a broken {what} file"))
}

pub(super) struct Wav {
    pub changed: bool,
    pub duration: Option<i64>,
    started: bool,
    rate: u32,
    block_align: u64,
    /// Where the samples start, and end if the file says.
    data: u64,
    end: Option<u64>,
    /// Frames handed out.
    frames: u64,
}

impl Wav {
    pub fn new() -> Self {
        Self { changed: false, duration: None, started: false, rate: 0, block_align: 0, data: 0, end: None, frames: 0 }
    }

    /// Walks the chunks up to the samples and makes the track.
    fn start<R: Read>(&mut self, input: &mut Input<R>, tracks: &mut Vec<Track>) -> Result<()> {
        let mut head = [0u8; 12];
        if !read_exact(input, &mut head)? {
            return Err(bad("WAV"));
        }
        let mut format: Option<(u16, u16, u32, u16, u16)> = None;
        let mut long_size: Option<u64> = None;
        loop {
            let mut chunk = [0u8; 8];
            if !read_exact(input, &mut chunk)? {
                return Err(bad("WAV"));
            }
            let size = u32::from_le_bytes(chunk[4..8].try_into().unwrap()) as u64;
            match &chunk[..4] {
                b"fmt " | b"ds64" => {
                    let mut body = vec![0u8; size.min(1 << 16) as usize];
                    if !read_exact(input, &mut body)? || body.len() < 16 {
                        return Err(bad("WAV"));
                    }
                    if &chunk[..4] == b"ds64" {
                        // RIFF size, then the data size.
                        long_size = body.get(8..16).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
                    } else {
                        let u16_at = |i: usize| u16::from_le_bytes([body[i], body[i + 1]]);
                        let mut tag = u16_at(0);
                        // WAVE_FORMAT_EXTENSIBLE: the real tag starts the sub-format GUID.
                        if tag == 0xfffe && body.len() >= 26 {
                            tag = u16_at(24);
                        }
                        format = Some((tag, u16_at(2), u32::from_le_bytes(body[4..8].try_into().unwrap()), u16_at(12), u16_at(14)));
                    }
                    if size > body.len() as u64 || size % 2 == 1 {
                        input.go_to(input.position + size - body.len() as u64 + size % 2)?;
                    }
                }
                b"data" => {
                    let size = match size {
                        0xffff_ffff => long_size,
                        // Written while recording: up to the end.
                        0 => None,
                        size => Some(size),
                    };
                    self.data = input.position;
                    self.end = size.map(|s| self.data + s);
                    break;
                }
                _ => {
                    if !input.go_to(input.position + size + size % 2)? {
                        return Err(bad("WAV"));
                    }
                }
            }
        }
        let (tag, channels, rate, block_align, bits) = format.ok_or_else(|| bad("WAV"))?;
        let float = match tag {
            1 => false,
            3 => true,
            other => return Err(Error::Unsupported(format!("WAV with format {other:#x}: only PCM and float are read"))),
        };
        let config = pcm_config(bits as u32, float);
        if pcm_format(&config).is_none() || channels == 0 || rate == 0 || block_align != channels * bits / 8 {
            return Err(Error::Unsupported(format!("WAV of {bits}-bit {}", if float { "floats" } else { "integers" })));
        }
        self.rate = rate;
        self.block_align = block_align as u64;
        self.duration = self.end.map(|end| to_hns(((end - self.data) / self.block_align) as i64, rate));
        *tracks = vec![Track {
            id: TRACK,
            kind: TrackKind::Audio { codec: AudioCodec::Pcm, sample_rate: rate, channels },
            config,
            language: None,
            audio_start: None,
            audio_end: None,
        }];
        self.changed = true;
        self.started = true;
        Ok(())
    }

    /// Reads one packet; false at the end.
    pub fn step<R: Read>(&mut self, input: &mut Input<R>, tracks: &mut Vec<Track>, queue: &mut VecDeque<Packet>) -> Result<bool> {
        if !self.started {
            self.start(input, tracks)?;
        }
        let at = self.data + self.frames * self.block_align;
        let left = self.end.map_or(u64::MAX, |end| end.saturating_sub(at));
        let want = (WAV_PACKET * self.block_align).min(left - left % self.block_align) as usize;
        if want == 0 {
            return Ok(false);
        }
        let mut data = vec![0u8; want];
        let got = input.fill(&mut data)?;
        data.truncate(got - got % self.block_align as usize);
        if data.is_empty() {
            return Ok(false);
        }
        let frames = data.len() as u64 / self.block_align;
        queue.push_back(Packet {
            track: TRACK,
            data,
            pts: to_hns(self.frames as i64, self.rate),
            dts: to_hns(self.frames as i64, self.rate),
            duration: to_hns(frames as i64, self.rate),
            keyframe: true,
            discontinuity: false,
        });
        self.frames += frames;
        Ok(true)
    }

    /// Goes to the frame at `time` and returns its time.
    pub fn seek<R: Read>(&mut self, input: &mut Input<R>, time: i64) -> Result<Option<i64>> {
        if !self.started || input.seek.is_none() {
            return Ok(None);
        }
        let mut frame = (time.max(0) as i128 * self.rate as i128 / HNS_PER_SEC as i128) as u64;
        if let Some(end) = self.end {
            frame = frame.min((end - self.data) / self.block_align);
        }
        input.go_to(self.data + frame * self.block_align)?;
        self.frames = frame;
        Ok(Some(to_hns(frame as i64, self.rate)))
    }
}

pub(super) struct Flac {
    pub changed: bool,
    pub duration: Option<i64>,
    started: bool,
    info: StreamInfo,
    /// Bytes read, from the start of a frame on.
    buffer: Vec<u8>,
    /// Where in the file `buffer` starts.
    buffer_at: u64,
    /// Where the first frame starts.
    frames_at: u64,
    ended: bool,
    /// The PICTURE block's picture, the front cover if there are several.
    pub cover: Option<Vec<u8>>,
}

impl Flac {
    pub fn new() -> Self {
        Self {
            changed: false,
            duration: None,
            started: false,
            info: StreamInfo::default(),
            buffer: Vec::new(),
            buffer_at: 0,
            frames_at: 0,
            ended: false,
            cover: None,
        }
    }

    /// Reads the metadata blocks and makes the track.
    fn start<R: Read>(&mut self, input: &mut Input<R>, tracks: &mut Vec<Track>) -> Result<()> {
        let mut magic = [0u8; 4];
        if !read_exact(input, &mut magic)? {
            return Err(bad("FLAC"));
        }
        let mut config = Vec::new();
        loop {
            let mut head = [0u8; 4];
            if !read_exact(input, &mut head)? {
                return Err(bad("FLAC"));
            }
            let size = u32::from_be_bytes([0, head[1], head[2], head[3]]) as u64;
            if head[0] & 0x7f == 0 {
                config = vec![0u8; size as usize];
                if size < 34 || !read_exact(input, &mut config)? {
                    return Err(bad("FLAC"));
                }
            } else if head[0] & 0x7f == 6 && size < 1 << 24 {
                let mut body = vec![0u8; size as usize];
                if !read_exact(input, &mut body)? {
                    return Err(bad("FLAC"));
                }
                if let Some((kind, picture)) = crate::cover::from_flac_picture(&body)
                    && (kind == 3 || self.cover.is_none())
                {
                    self.cover = Some(picture);
                }
            } else if !input.go_to(input.position + size)? {
                return Err(bad("FLAC"));
            }
            if head[0] & 0x80 != 0 {
                break;
            }
        }
        self.info = StreamInfo::parse(&config).ok_or_else(|| bad("FLAC"))?;
        if self.info.rate == 0 {
            return Err(bad("FLAC"));
        }
        if self.info.samples > 0 {
            self.duration = Some(to_hns(self.info.samples as i64, self.info.rate));
        }
        *tracks = vec![Track {
            id: TRACK,
            kind: TrackKind::Audio { codec: AudioCodec::Flac, sample_rate: self.info.rate, channels: self.info.channels },
            config,
            language: None,
            audio_start: None,
            audio_end: None,
        }];
        self.frames_at = input.position;
        self.buffer_at = input.position;
        self.changed = true;
        self.started = true;
        Ok(())
    }

    /// Reads up to `n` more bytes; false at the end.
    fn more<R: Read>(&mut self, input: &mut Input<R>, n: usize) -> Result<bool> {
        let at = self.buffer.len();
        self.buffer.resize(at + n, 0);
        let got = input.fill(&mut self.buffer[at..])?;
        self.buffer.truncate(at + got);
        Ok(got > 0)
    }

    /// Whether a frame header at `i` of the buffer fits the stream.
    fn header_at(&self, i: usize) -> Option<flac::Header> {
        let h = flac::header(self.buffer.get(i..)?)?;
        let fits = (h.rate == 0 || h.rate == self.info.rate) && h.channels == self.info.channels;
        fits.then_some(h)
    }

    /// Drops bytes up to the next frame header; false at the end.
    fn sync<R: Read>(&mut self, input: &mut Input<R>) -> Result<bool> {
        loop {
            if let Some(i) = (0..self.buffer.len().saturating_sub(16)).find(|&i| self.header_at(i).is_some()) {
                self.buffer.drain(..i);
                self.buffer_at += i as u64;
                return Ok(true);
            }
            let keep = self.buffer.len().saturating_sub(16);
            self.buffer.drain(..keep);
            self.buffer_at += keep as u64;
            if !self.more(input, 64 << 10)? {
                return Ok(false);
            }
        }
    }

    /// Reads one frame; false at the end.
    pub fn step<R: Read>(&mut self, input: &mut Input<R>, tracks: &mut Vec<Track>, queue: &mut VecDeque<Packet>) -> Result<bool> {
        if !self.started {
            self.start(input, tracks)?;
        }
        if self.ended || !self.sync(input)? {
            return Ok(false);
        }
        let header = self.header_at(0).unwrap();
        // The frame ends where the next header starts and its CRC checks out.
        let mut from = header.length + 2;
        let length = loop {
            let found = (from..self.buffer.len().saturating_sub(16))
                .find(|&i| self.header_at(i).is_some() && flac::crc16(&self.buffer[..i]) == 0);
            if let Some(i) = found {
                break i;
            }
            from = self.buffer.len().saturating_sub(16).max(from);
            if !self.more(input, 64 << 10)? {
                // The last frame: what is left.
                self.ended = true;
                break self.buffer.len();
            }
        };
        let data: Vec<u8> = self.buffer.drain(..length).collect();
        self.buffer_at += length as u64;
        let first = header.first_sample(self.info.min_block);
        queue.push_back(Packet {
            track: TRACK,
            data,
            pts: to_hns(first as i64, self.info.rate),
            dts: to_hns(first as i64, self.info.rate),
            duration: to_hns(header.block as i64, self.info.rate),
            keyframe: true,
            discontinuity: false,
        });
        Ok(true)
    }

    /// The first frame at or after byte `at`: its start and first sample.
    fn frame_after<R: Read>(&mut self, input: &mut Input<R>, at: u64) -> Result<Option<(u64, u64)>> {
        self.restart(input, at)?;
        if !self.sync(input)? {
            return Ok(None);
        }
        let header = self.header_at(0).unwrap();
        Ok(Some((self.buffer_at, header.first_sample(self.info.min_block))))
    }

    fn restart<R: Read>(&mut self, input: &mut Input<R>, at: u64) -> Result<()> {
        input.go_to(at)?;
        self.buffer.clear();
        self.buffer_at = at;
        self.ended = false;
        Ok(())
    }

    /// Goes to the last frame starting at or before `time`, by halving the
    /// file, and returns its time.
    pub fn seek<R: Read>(&mut self, input: &mut Input<R>, time: i64) -> Result<Option<i64>> {
        let (Some(length), true) = (input.length, self.started && input.seek.is_some()) else { return Ok(None) };
        let target = (time.max(0) as i128 * self.info.rate as i128 / HNS_PER_SEC as i128) as u64;
        let mut best = (self.frames_at, 0u64);
        let (mut low, mut high) = (self.frames_at, length);
        while high - low > 64 << 10 {
            let middle = low + (high - low) / 2;
            match self.frame_after(input, middle)? {
                Some((at, sample)) if sample <= target => {
                    best = best.max((at, sample));
                    low = middle;
                }
                _ => high = middle,
            }
        }
        // On from there, frame by frame, to the last one at or before it.
        self.restart(input, best.0)?;
        let mut queue = VecDeque::new();
        let mut tracks = Vec::new();
        loop {
            if !self.sync(input)? {
                break;
            }
            let frame_at = self.buffer_at;
            let sample = self.header_at(0).unwrap().first_sample(self.info.min_block);
            if sample > target {
                break;
            }
            best = (frame_at, sample);
            if !self.step(input, &mut tracks, &mut queue)? {
                break;
            }
            queue.clear();
        }
        self.restart(input, best.0)?;
        Ok(Some(to_hns(best.1 as i64, self.info.rate)))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use crate::demuxer::Demuxer;

    /// 8 kHz mono 16-bit samples; sample `i` holds `i % 30_000`.
    fn samples(count: usize) -> Vec<i16> {
        (0..count).map(|i| (i % 30_000) as i16).collect()
    }

    fn wav(count: usize) -> Vec<u8> {
        let mut out = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        out.extend_from_slice(&16u32.to_le_bytes());
        for v in [1u16, 1] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&8000u32.to_le_bytes());
        out.extend_from_slice(&16000u32.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        // A chunk to step over.
        out.extend_from_slice(b"LIST\x03\0\0\0abc\0");
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(count as u32 * 2).to_le_bytes());
        for s in samples(count) {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn flac(count: usize, block: usize) -> Vec<u8> {
        let mut out = b"fLaC".to_vec();
        out.extend_from_slice(&(0x8000_0000u32 | 34).to_be_bytes());
        out.extend_from_slice(&(block as u16).to_be_bytes());
        out.extend_from_slice(&(block as u16).to_be_bytes());
        out.extend_from_slice(&[0; 6]);
        let packed: u64 = 8000 << 44 | 15 << 36 | count as u64;
        out.extend_from_slice(&packed.to_be_bytes());
        out.extend_from_slice(&[0; 16]);
        for (n, chunk) in samples(count).chunks(block).enumerate() {
            out.extend_from_slice(&crate::flac::verbatim_frame(n as u64, chunk, 1, 8000));
        }
        out
    }

    /// The first sample value of the first packet after seeking to `seconds`.
    fn first_after(demuxer: &mut Demuxer<Cursor<Vec<u8>>>, seconds: f64, flac: bool) -> (i64, i16) {
        let at = demuxer.seek((seconds * 1e7) as i64).unwrap();
        let packet = demuxer.read().unwrap().unwrap();
        assert_eq!(packet.pts, at);
        let value = if flac {
            let mut out = Vec::new();
            crate::flac::Decoder::new(crate::flac::StreamInfo { rate: 8000, bits: 16, ..Default::default() })
                .decode(&packet.data, &mut out)
                .unwrap();
            (out[0] * 32768.0) as i16
        } else {
            i16::from_le_bytes([packet.data[0], packet.data[1]])
        };
        (packet.pts, value)
    }

    #[test]
    fn reads_and_seeks_wav() {
        let mut demuxer = Demuxer::open(Cursor::new(wav(80_000))).unwrap();
        assert_eq!(demuxer.duration(), Some(100_000_000));
        let mut total = 0;
        while let Some(p) = demuxer.read().unwrap() {
            total += p.data.len() / 2;
        }
        assert_eq!(total, 80_000);
        for seconds in [0.0, 2.5, 7.25, 9.99] {
            let (pts, value) = first_after(&mut demuxer, seconds, false);
            let sample = (seconds * 8000.0) as i64;
            assert_eq!(pts, sample * 10_000_000 / 8000);
            assert_eq!(value, (sample % 30_000) as i16);
        }
    }

    #[test]
    fn reads_and_seeks_flac() {
        // Large enough that seeking halves the file before reading on.
        let (count, block) = (400_000, 1000);
        let mut demuxer = Demuxer::open(Cursor::new(flac(count, block))).unwrap();
        assert_eq!(demuxer.duration(), Some(500_000_000));
        let mut frames = 0;
        while demuxer.read().unwrap().is_some() {
            frames += 1;
        }
        assert_eq!(frames, count / block);
        for seconds in [0.0, 1.0, 12.3456, 33.3, 49.99] {
            let (pts, value) = first_after(&mut demuxer, seconds, true);
            // The last frame starting at or before the time.
            let sample = (seconds * 8000.0) as i64 / block as i64 * block as i64;
            assert_eq!(pts, sample * 10_000_000 / 8000, "{seconds}");
            assert_eq!(value, (sample % 30_000) as i16);
        }
    }
}
