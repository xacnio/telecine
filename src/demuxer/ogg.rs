//! Ogg files of Opus, Vorbis or FLAC (RFC 3533, RFC 7845, the Vorbis I
//! specification's Ogg mapping, and FLAC's).

use std::collections::VecDeque;
use std::io::Read;

use super::{to_hns, Input, Packet, Track, TrackKind, SCAN};
use crate::clock::HNS_PER_SEC;
use crate::codec::AudioCodec;
use crate::error::{Error, Result};

pub(super) fn is_ogg(head: &[u8]) -> bool {
    head.starts_with(b"OggS")
}

const CONTINUED: u8 = 1;
const FIRST: u8 = 2;
const LAST: u8 = 4;

/// The longest packet kept whole.
const MAX_PACKET: usize = 16 << 20;

struct Page {
    flags: u8,
    /// -1 when no packet ends on it.
    granule: i64,
    serial: u32,
    lacing: Vec<u8>,
    body: Vec<u8>,
}

/// Ogg's CRC-32: polynomial 0x04c11db7, not reflected.
fn crc(parts: &[&[u8]]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        std::array::from_fn(|i| (0..8).fold((i as u32) << 24, |r, _| if r & 0x8000_0000 != 0 { (r << 1) ^ 0x04c1_1db7 } else { r << 1 }))
    });
    parts.iter().flat_map(|p| p.iter()).fold(0u32, |c, &b| (c << 8) ^ table[((c >> 24) as u8 ^ b) as usize])
}

/// The next whole page and where it starts; `None` at the end.
fn page<R: Read>(input: &mut Input<R>, limit: u64) -> Result<Option<(u64, Page)>> {
    loop {
        let at = input.position;
        let mut head = [0u8; 27];
        if input.fill(&mut head)? < head.len() {
            return Ok(None);
        }
        let mut read = head.to_vec();
        if &head[..4] == b"OggS" && head[4] == 0 {
            let Some(lacing) = input.take(head[26] as usize)? else { return Ok(None) };
            let Some(body) = input.take(lacing.iter().map(|&l| l as usize).sum())? else { return Ok(None) };
            let mut blank = head;
            blank[22..26].fill(0);
            if crc(&[&blank, &lacing, &body]) == u32::from_le_bytes(head[22..26].try_into().unwrap()) {
                let page = Page {
                    flags: head[5],
                    granule: i64::from_le_bytes(head[6..14].try_into().unwrap()),
                    serial: u32::from_le_bytes(head[14..18].try_into().unwrap()),
                    lacing,
                    body,
                };
                return Ok(Some((at, page)));
            }
            read.extend(lacing);
            read.extend(body);
        }
        // Damaged or lost: on from just after where it seemed to start.
        input.unread(&read[1..]);
        if !input.find(b"OggS", limit)? {
            return Ok(None);
        }
    }
}

enum Codec {
    Opus { pre_skip: i64 },
    Vorbis(Option<Box<crate::vorbis::Setup>>),
    Flac,
}

struct Stream {
    serial: u32,
    codec: Codec,
    /// Index in the tracks.
    track: usize,
    rate: u32,
    headers: Vec<Vec<u8>>,
    /// Header packets still to come.
    headers_left: usize,
    /// A packet that goes on in the next page.
    partial: Vec<u8>,
    /// Packets with their length in samples, waiting for a page's time.
    waiting: Vec<(Vec<u8>, i64)>,
    /// Where the last page's packets ended, in samples, while no packet
    /// was lost since.
    next: Option<i64>,
    /// Packets were read: after a seek or past the first page.
    started: bool,
    /// Vorbis: the last block size.
    last_block: Option<usize>,
}

impl Stream {
    /// Samples an audio packet adds; `None` for one that isn't audio.
    fn samples(&mut self, packet: &[u8]) -> Option<i64> {
        match &self.codec {
            Codec::Opus { .. } => super::webm::opus_length(packet).map(|l| l * 48_000 / HNS_PER_SEC),
            Codec::Vorbis(setup) => {
                let block = setup.as_ref()?.block_of(packet)?;
                let samples = self.last_block.map_or(0, |last| (last / 4 + block / 4) as i64);
                self.last_block = Some(block);
                Some(samples)
            }
            Codec::Flac => crate::flac::header(packet).map(|h| h.block as i64),
        }
    }

    /// Samples before the sound starts that the decoder leaves out.
    fn pre_skip(&self) -> i64 {
        match self.codec {
            Codec::Opus { pre_skip } => pre_skip,
            _ => 0,
        }
    }

    /// How far before a seek target reading starts, in samples.
    fn preroll(&self) -> i64 {
        match &self.codec {
            // 80 ms, as RFC 7845 asks.
            Codec::Opus { .. } => 3840,
            // The first block after a seek gives no sound.
            Codec::Vorbis(_) => 8192,
            Codec::Flac => 0,
        }
    }

    fn forget(&mut self) {
        self.partial.clear();
        self.waiting.clear();
        self.last_block = None;
    }
}

pub(super) struct Ogg {
    pub changed: bool,
    pub duration: Option<i64>,
    /// Every stream's headers are in.
    pub ready: bool,
    streams: Vec<Stream>,
    /// Serials of the streams that aren't read.
    others: Vec<u32>,
    /// Where the first page after the headers starts.
    data_at: u64,
}

impl Ogg {
    pub fn new() -> Self {
        Self { changed: false, duration: None, ready: false, streams: Vec::new(), others: Vec::new(), data_at: 0 }
    }

    /// Reads one page; false at the end.
    pub fn step<R: Read>(&mut self, input: &mut Input<R>, tracks: &mut Vec<Track>, queue: &mut VecDeque<Packet>) -> Result<bool> {
        let Some((_, page)) = page(input, SCAN)? else { return Ok(false) };
        if page.flags & FIRST != 0 {
            if !self.ready && !self.others.contains(&page.serial) && self.streams.iter().all(|s| s.serial != page.serial) {
                self.open(page, tracks);
            }
            return Ok(true);
        }
        if !self.ready && self.streams.is_empty() {
            return Err(Error::Unsupported("an Ogg file with no Opus, Vorbis or FLAC".into()));
        }
        let Some(s) = self.streams.iter().position(|s| s.serial == page.serial) else { return Ok(true) };
        for packet in self.packets(s, &page) {
            let stream = &mut self.streams[s];
            if stream.headers_left > 0 {
                stream.headers.push(packet);
                stream.headers_left -= 1;
                if stream.headers_left == 0 {
                    self.headers_done(s, tracks);
                }
            } else if let Some(samples) = stream.samples(&packet) {
                stream.waiting.push((packet, samples));
            }
        }
        if !self.ready && self.streams.iter().all(|s| s.headers_left == 0) {
            self.ready = true;
            self.data_at = input.position;
        }
        let stream = &mut self.streams[s];
        if page.granule == -1 || stream.waiting.is_empty() {
            return Ok(true);
        }
        let total: i64 = stream.waiting.iter().map(|w| w.1).sum();
        // From the page's end back, but forward on the last page, whose end
        // leaves out padding.
        let mut at = match stream.next {
            Some(next) if page.flags & LAST != 0 => next,
            None if page.flags & LAST != 0 && !stream.started => 0,
            _ => page.granule - total,
        };
        let id = tracks[stream.track].id;
        // Sound before zero is left out.
        if !stream.started && at < 0 && tracks[stream.track].audio_start.is_none() {
            tracks[stream.track].audio_start = Some(0);
            self.changed = true;
        }
        // Opus's priming comes before zero, as an MP4 edit list puts it.
        let shift = stream.pre_skip();
        for (data, samples) in stream.waiting.drain(..) {
            queue.push_back(Packet {
                track: id,
                data,
                pts: to_hns(at - shift, stream.rate),
                dts: to_hns(at - shift, stream.rate),
                duration: to_hns(samples, stream.rate),
                keyframe: true,
                discontinuity: false,
            });
            at += samples;
        }
        stream.next = Some(page.granule);
        stream.started = true;
        Ok(true)
    }

    /// The packets a page ends; one begun on it waits for the next.
    fn packets(&mut self, s: usize, page: &Page) -> Vec<Vec<u8>> {
        let stream = &mut self.streams[s];
        let mut out = Vec::new();
        // A continued packet whose start was lost is left out, and with it
        // where the packets stand.
        let mut skip = page.flags & CONTINUED != 0 && stream.partial.is_empty();
        if skip {
            stream.next = None;
        }
        if page.flags & CONTINUED == 0 {
            stream.partial.clear();
        }
        let mut at = 0;
        for &lace in &page.lacing {
            let part = &page.body[at..at + lace as usize];
            at += lace as usize;
            if !skip && stream.partial.len() + part.len() <= MAX_PACKET {
                stream.partial.extend_from_slice(part);
            }
            if lace < 255 {
                let packet = std::mem::take(&mut stream.partial);
                if !skip && !packet.is_empty() {
                    out.push(packet);
                }
                skip = false;
            }
        }
        out
    }

    /// A stream's first page: its codec from its first packet.
    fn open(&mut self, page: Page, tracks: &mut Vec<Track>) {
        let whole = page.lacing.iter().take_while(|&&l| l == 255).count();
        let size = whole * 255 + page.lacing.get(whole).map_or(0, |&l| l as usize);
        let p = page.body.get(..size).unwrap_or(&[]);
        let le32 = |i: usize| p.get(i..i + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
        let found = if p.len() >= 19 && p.starts_with(b"OpusHead") {
            let pre_skip = u16::from_le_bytes([p[10], p[11]]) as i64;
            Some((Codec::Opus { pre_skip }, AudioCodec::Opus, 48_000, p[9] as u16, 1))
        } else if p.len() >= 30 && p[0] == 1 && &p[1..7] == b"vorbis" {
            Some((Codec::Vorbis(None), AudioCodec::Vorbis, le32(12), p[11] as u16, 2))
        } else if p.len() >= 51 && p[0] == 0x7f && &p[1..5] == b"FLAC" && &p[9..13] == b"fLaC" {
            crate::flac::StreamInfo::parse(&p[17..51]).map(|info| {
                let count = u16::from_be_bytes([p[7], p[8]]) as usize;
                (Codec::Flac, AudioCodec::Flac, info.rate, info.channels, count)
            })
        } else {
            None
        };
        let Some((codec, kind, rate, channels, headers_left)) = found.filter(|f| f.2 > 0) else {
            self.others.push(page.serial);
            return;
        };
        let config = match codec {
            Codec::Flac => p[17..51].to_vec(),
            _ => p.to_vec(),
        };
        let id = tracks.len() as u32 + 1;
        // The decoder leaves out what comes before zero, not the priming.
        let audio_start = matches!(codec, Codec::Opus { pre_skip } if pre_skip > 0).then_some(0);
        tracks.push(Track {
            id,
            kind: TrackKind::Audio { codec: kind, sample_rate: rate, channels },
            config,
            language: None,
            audio_start,
            audio_end: None,
        });
        self.changed = true;
        self.streams.push(Stream {
            serial: page.serial,
            codec,
            track: tracks.len() - 1,
            rate,
            headers: vec![p.to_vec()],
            headers_left,
            partial: Vec::new(),
            waiting: Vec::new(),
            next: None,
            started: false,
            last_block: None,
        });
        if headers_left == 0 {
            let s = self.streams.len() - 1;
            self.headers_done(s, tracks);
        }
    }

    /// The track's config once its headers are in.
    fn headers_done(&mut self, s: usize, tracks: &mut [Track]) {
        let stream = &mut self.streams[s];
        if let Codec::Vorbis(setup) = &mut stream.codec
            && let [ident, comment, last] = &stream.headers[..]
        {
            let config = crate::vorbis::join_config([ident, comment, last]);
            *setup = crate::vorbis::Setup::parse(&config).map(Box::new);
            tracks[stream.track].config = config;
            self.changed = true;
        }
    }

    /// The last time of each stream, from the last pages of a file: the
    /// length, and where Opus and Vorbis end before their padding.
    pub fn measure<R: Read>(&mut self, input: &mut Input<R>, tracks: &mut [Track]) -> Result<()> {
        let (Some(length), true) = (input.length, input.seek.is_some()) else { return Ok(()) };
        let back = input.position;
        input.go_to(length.saturating_sub(256 << 10))?;
        let mut last: Vec<Option<i64>> = vec![None; self.streams.len()];
        while let Some((_, page)) = page(input, length)? {
            if let Some(s) = self.streams.iter().position(|s| s.serial == page.serial)
                && page.granule >= 0
            {
                last[s] = Some(page.granule);
            }
        }
        input.go_to(back)?;
        for (stream, granule) in self.streams.iter().zip(last) {
            let Some(granule) = granule else { continue };
            let end = to_hns(granule - stream.pre_skip(), stream.rate);
            self.duration = self.duration.max(Some(end));
            if !matches!(stream.codec, Codec::Flac) {
                tracks[stream.track].audio_end = Some(end);
            }
        }
        Ok(())
    }

    /// The first page of the first stream at or after byte `at` that ends
    /// a packet: its end and granule.
    fn page_after<R: Read>(&self, input: &mut Input<R>, at: u64) -> Result<Option<(u64, i64)>> {
        input.go_to(at)?;
        if !input.find(b"OggS", SCAN)? {
            return Ok(None);
        }
        let serial = self.streams[0].serial;
        while let Some((_, page)) = page(input, SCAN)? {
            if page.serial == serial && page.granule >= 0 {
                return Ok(Some((input.position, page.granule)));
            }
        }
        Ok(None)
    }

    /// Goes to the last page of the first stream that ends before `time`,
    /// less what its decoder needs to settle, from the end of the page
    /// before, and returns where reading starts.
    pub fn seek<R: Read>(&mut self, input: &mut Input<R>, time: i64) -> Result<Option<i64>> {
        let (Some(length), true, Some(first)) = (input.length, self.ready && input.seek.is_some(), self.streams.first()) else {
            return Ok(None);
        };
        let (rate, shift) = (first.rate, first.pre_skip());
        let target = (time.max(0) as i128 * rate as i128 / HNS_PER_SEC as i128) as i64 + shift - first.preroll();
        let mut best = (self.data_at, 0i64);
        let (mut low, mut high) = (self.data_at, length);
        while high - low > 64 << 10 {
            let middle = low + (high - low) / 2;
            match self.page_after(input, middle)? {
                Some((end, granule)) if granule <= target => {
                    best = best.max((end, granule));
                    low = middle;
                }
                _ => high = middle,
            }
        }
        // On from there, page by page. Reading starts a page early: the
        // first page read times its packets by its own granule.
        input.go_to(best.0)?;
        let serial = first.serial;
        let mut before = best;
        while let Some((_, page)) = page(input, SCAN)? {
            if page.serial != serial || page.granule < 0 {
                continue;
            }
            if page.granule > target {
                break;
            }
            before = best;
            best = (input.position, page.granule);
        }
        input.go_to(before.0)?;
        for stream in &mut self.streams {
            stream.forget();
            stream.next = None;
            stream.started = true;
        }
        Ok(Some(to_hns(before.1 - shift, rate)))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use crate::Demuxer;

    const SINE: &[u8] = include_bytes!("testdata/sine.ogg");

    fn packets(data: Vec<u8>) -> Vec<i64> {
        let mut demuxer = Demuxer::open(Cursor::new(data)).unwrap();
        std::iter::from_fn(|| demuxer.read().unwrap().map(|p| p.pts)).collect()
    }

    #[test]
    fn reads_times_and_seeks() {
        let mut demuxer = Demuxer::open(Cursor::new(SINE.to_vec())).unwrap();
        assert_eq!(demuxer.duration(), Some(5_000_000));
        assert_eq!(demuxer.tracks()[0].audio_end, Some(5_000_000));
        let times = packets(SINE.to_vec());
        assert_eq!(times.first(), Some(&0));
        assert!(times.is_sorted() && times.len() > 10);
        let at = demuxer.seek(3_000_000).unwrap();
        assert!((0..=3_000_000).contains(&at), "{at}");
        let next = demuxer.read().unwrap().unwrap();
        assert!(times.contains(&next.pts));
    }

    #[test]
    fn leaves_out_a_damaged_page() {
        let mut data = SINE.to_vec();
        let last = data.windows(4).rposition(|w| w == b"OggS").unwrap();
        let before = data[..last].windows(4).rposition(|w| w == b"OggS").unwrap();
        data[before + 40] ^= 0xff;
        let (whole, damaged) = (packets(SINE.to_vec()), packets(data));
        assert!(damaged.len() < whole.len() && damaged.len() >= whole.len() - 5);
    }
}
