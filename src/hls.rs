//! HLS input: a master or media playlist read as one stream of its segments'
//! bytes, MPEG-TS or fragmented MP4, for [`Demuxer::new`](crate::Demuxer::new).
//!
//! Live streams start at the live edge and video on demand at its start.
//! Amazon IVS low-latency HLS (Kick, Twitch) lists the segment still being
//! made as a prefetch line (`#EXT-X-PREFETCH`, `#EXT-X-TWITCH-PREFETCH`);
//! such a segment answers at once and arrives as it is encoded, so reading
//! it keeps the delay to about a segment. Segments are followed by sequence
//! number, so one that moves from prefetch to finished isn't read twice.
//! Twitch's stitched adverts are left out.

use std::collections::VecDeque;
use std::io::{self, Read};
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use crate::error::{Error, Result};
use crate::http::{join, Body, Client};

/// An init segment: where, and which bytes of it.
type Map = Option<(String, Option<(u64, u64)>)>;

/// Numbers fall this far behind when the streamer starts over.
const RESTART_GAP: i64 = 30;
/// Segments refused in a row before reading stops.
const MAX_REFUSALS: u32 = 8;

/// One picture size a master playlist offers.
#[derive(Clone, Debug, PartialEq)]
pub struct Variant {
    /// Its media playlist.
    pub url: String,
    /// Bits per second at most, as advertised.
    pub bandwidth: u64,
    /// Picture width, 0 when the playlist doesn't say.
    pub width: u32,
    /// Picture height, 0 when the playlist doesn't say.
    pub height: u32,
    /// Frames per second, 0 when the playlist doesn't say.
    pub frame_rate: f32,
    /// The codecs string, such as `avc1.64002a,mp4a.40.2`.
    pub codecs: Option<String>,
    /// IVS's untranscoded source rendition.
    pub source: bool,
}

/// How to read a playlist. Start reading with [`open`](Self::open).
#[derive(Clone, Debug)]
pub struct HlsBuilder {
    url: String,
    max_height: Option<u32>,
    prefetch: bool,
    user_agent: String,
}

impl HlsBuilder {
    /// The best picture of the playlist at `url`, prefetch segments read.
    pub fn new(url: impl Into<String>) -> Self {
        Self { url: url.into(), max_height: None, prefetch: true, user_agent: format!("telecine/{}", env!("CARGO_PKG_VERSION")) }
    }

    /// The best variant at most this tall; the smallest if none is.
    pub fn max_height(mut self, height: u32) -> Self {
        self.max_height = Some(height);
        self
    }

    /// Whether to read the segments IVS lists while they are being made.
    /// Off, a live stream runs a segment or two further behind.
    pub fn prefetch(mut self, on: bool) -> Self {
        self.prefetch = on;
        self
    }

    /// The `User-Agent` sent with every request.
    pub fn user_agent(mut self, agent: impl Into<String>) -> Self {
        self.user_agent = agent.into();
        self
    }

    /// Reads the playlist, and the master's chosen variant, and returns the
    /// reader before the first segment.
    pub fn open(self) -> Result<Hls> {
        let client = Client::new(&self.user_agent);
        let text = text(&client, &self.url)?;
        let variants = variants(&self.url, &text);
        let (media, chosen, first) = if variants.is_empty() {
            (self.url.clone(), None, parse_media(&self.url, &text, self.prefetch)?)
        } else {
            let chosen = choose(&variants, self.max_height);
            let url = variants[chosen].url.clone();
            let playlist = parse_media(&url, &self::text(&client, &url)?, self.prefetch)?;
            (url, Some(chosen), playlist)
        };
        Ok(Hls {
            client,
            media,
            prefetch: self.prefetch,
            variants,
            chosen,
            live: !first.ended,
            first: Some(first),
            ready: VecDeque::new(),
            next: -1,
            pending: None,
            refusals: 0,
            body: None,
            init: None,
            out: Vec::new(),
            out_at: 0,
            ended: false,
        })
    }
}

/// A playlist read as one byte stream of its segments. Errors of the network
/// come out of [`read`](Read::read) as I/O errors.
///
/// ```no_run
/// # fn run() -> telecine::Result<()> {
/// let hls = telecine::Hls::builder("https://example.com/live/master.m3u8").max_height(720).open()?;
/// let mut demuxer = telecine::Demuxer::new(hls)?;
/// while let Some(packet) = demuxer.read()? {
///     // ...
/// }
/// # Ok(()) }
/// ```
pub struct Hls {
    client: Client,
    media: String,
    prefetch: bool,
    variants: Vec<Variant>,
    chosen: Option<usize>,
    live: bool,
    /// The media playlist read by `open`, used for the first segments.
    first: Option<Playlist>,
    ready: VecDeque<Segment>,
    /// The sequence number to read next, -1 before the first.
    next: i64,
    /// The media playlist asked for again while a segment is read.
    pending: Option<Receiver<Result<Playlist>>>,
    refusals: u32,
    body: Option<Body>,
    /// The init segment last handed out, and bytes waiting to be.
    init: Map,
    out: Vec<u8>,
    out_at: usize,
    ended: bool,
}

impl Hls {
    /// [`HlsBuilder::new`].
    pub fn builder(url: impl Into<String>) -> HlsBuilder {
        HlsBuilder::new(url)
    }

    /// The best picture of the playlist at `url`.
    pub fn open(url: impl Into<String>) -> Result<Self> {
        HlsBuilder::new(url).open()
    }

    /// What the master playlist offers, empty when `url` was a media playlist.
    pub fn variants(&self) -> &[Variant] {
        &self.variants
    }

    /// The variant being read.
    pub fn variant(&self) -> Option<&Variant> {
        self.chosen.map(|i| &self.variants[i])
    }

    /// Whether the stream is live: its playlist has no end yet.
    pub fn is_live(&self) -> bool {
        self.live
    }

    fn playlist(&mut self) -> Result<Playlist> {
        if let Some(first) = self.first.take() {
            return Ok(first);
        }
        match self.pending.take() {
            Some(pending) => pending.recv().unwrap_or(Err(Error::Stopped("the playlist reader"))),
            None => parse_media(&self.media, &text(&self.client, &self.media)?, self.prefetch),
        }
    }

    /// Asks for the media playlist again on a thread of its own, so the next
    /// segment is known the moment this one ends.
    fn ask_ahead(&mut self) {
        let (client, media, prefetch) = (self.client.clone(), self.media.clone(), self.prefetch);
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(text(&client, &media).and_then(|text| parse_media(&media, &text, prefetch)));
        });
        self.pending = Some(rx);
    }

    /// Queues the segments not read yet; how many.
    fn take(&mut self, playlist: &Playlist) -> usize {
        let Some(newest) = playlist.segments.last() else { return 0 };
        if self.next < 0 {
            self.next = if playlist.ended { playlist.segments[0].sequence } else { live_edge(playlist) };
        } else if newest.sequence < self.next - RESTART_GAP {
            // The streamer started over and the numbers with it.
            self.next = live_edge(playlist);
        }
        let from = self.next;
        let mut taken = 0;
        for segment in playlist.segments.iter().filter(|s| s.sequence >= from) {
            self.ready.push_back(segment.clone());
            self.next = segment.sequence + 1;
            taken += 1;
        }
        if playlist.ended {
            self.live = false;
        }
        taken
    }

    /// Starts on `segment`, the init segment first where it changes; false
    /// if the server refused it.
    fn begin(&mut self, segment: &Segment) -> Result<bool> {
        let response = self.client.get(&segment.url, segment.range)?;
        if !(200..300).contains(&response.status) {
            self.refusals += 1;
            if self.refusals > MAX_REFUSALS {
                response.ok(&segment.url)?;
            }
            return Ok(false);
        }
        self.refusals = 0;
        if segment.map != self.init {
            if let Some((url, range)) = &segment.map {
                self.out = self.client.bytes(url, *range)?;
                self.out_at = 0;
            }
            self.init = segment.map.clone();
        }
        self.body = Some(response.body);
        Ok(true)
    }

    fn read_inner(&mut self, buf: &mut [u8]) -> Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if self.out_at < self.out.len() {
                let n = buf.len().min(self.out.len() - self.out_at);
                buf[..n].copy_from_slice(&self.out[self.out_at..self.out_at + n]);
                self.out_at += n;
                return Ok(n);
            }
            if let Some(body) = &mut self.body {
                let n = body.read(buf)?;
                if n > 0 {
                    return Ok(n);
                }
                self.body = None;
            }
            if self.ended {
                return Ok(0);
            }
            let Some(segment) = self.ready.pop_front() else {
                if !self.live && self.next >= 0 {
                    self.ended = true;
                    continue;
                }
                let playlist = self.playlist()?;
                if self.take(&playlist) == 0 {
                    if playlist.ended {
                        self.ended = true;
                    } else {
                        std::thread::sleep(poll_delay(&playlist));
                    }
                }
                continue;
            };
            if segment.advert {
                continue;
            }
            if self.ready.is_empty() && self.pending.is_none() && self.live {
                self.ask_ahead();
            }
            if !self.begin(&segment)? {
                // Gone before it was asked for, or not there yet: the
                // playlist is read again from that number.
                self.ready.clear();
                self.next = segment.sequence;
                std::thread::sleep(Duration::from_millis(250));
            }
        }
    }
}

impl Read for Hls {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.read_inner(buf).map_err(|err| match err {
            Error::Io(err) => err,
            other => io::Error::other(other.to_string()),
        })
    }
}

fn text(client: &Client, url: &str) -> Result<String> {
    Ok(String::from_utf8_lossy(&client.bytes(url, None)?).into_owned())
}

#[derive(Clone, Debug, PartialEq)]
struct Segment {
    sequence: i64,
    url: String,
    /// Bytes of the resource: first and count.
    range: Option<(u64, u64)>,
    /// Seconds.
    duration: f64,
    advert: bool,
    prefetch: bool,
    map: Map,
}

#[derive(Debug, Default)]
struct Playlist {
    segments: Vec<Segment>,
    ended: bool,
}

/// Where a live stream is read from: the first segment still being made,
/// or else the newest finished one.
fn live_edge(playlist: &Playlist) -> i64 {
    let segments = &playlist.segments;
    segments.iter().find(|s| s.prefetch).or(segments.last()).map_or(0, |s| s.sequence)
}

fn poll_delay(playlist: &Playlist) -> Duration {
    // The next prefetch line appears as soon as a segment is finished.
    if playlist.segments.last().is_some_and(|s| s.prefetch) {
        return Duration::from_millis(250);
    }
    let seconds = playlist.segments.last().map(|s| s.duration).filter(|d| *d > 0.).unwrap_or(2.);
    Duration::from_millis((seconds * 500.).clamp(250., 2500.) as u64)
}

/// The variants of a master playlist; empty for a media playlist.
fn variants(master: &str, text: &str) -> Vec<Variant> {
    let lines: Vec<&str> = lines(text).collect();
    let mut found = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let Some(info) = tag(line, "#EXT-X-STREAM-INF:") else { continue };
        let Some(uri) = lines[i + 1..].iter().find(|l| !l.starts_with('#')) else { continue };
        let attributes = attributes(info);
        let get = |name: &str| attributes.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str());
        let (width, height) = get("RESOLUTION")
            .and_then(|r| r.split_once(['x', 'X']))
            .map_or((0, 0), |(w, h)| (w.trim().parse().unwrap_or(0), h.trim().parse().unwrap_or(0)));
        // IVS names the rendition, such as "720p60", and its source "chunked".
        let name = get("VIDEO").or(get("NAME")).unwrap_or_default();
        let frame_rate = get("FRAME-RATE")
            .and_then(|r| r.trim().parse().ok())
            .or_else(|| name.split_once(['p', 'P']).and_then(|(_, r)| r.parse().ok()))
            .unwrap_or(0.);
        found.push(Variant {
            url: join(master, uri),
            bandwidth: get("BANDWIDTH").and_then(|b| b.trim().parse().ok()).unwrap_or(0),
            width,
            height,
            frame_rate,
            codecs: get("CODECS").map(str::to_string),
            source: name.eq_ignore_ascii_case("chunked"),
        });
    }
    found
}

/// The best variant at most `max_height` tall, else the smallest.
fn choose(variants: &[Variant], max_height: Option<u32>) -> usize {
    let score = |v: &Variant| (v.source, v.height, v.bandwidth);
    let fits = |v: &Variant| max_height.is_none_or(|max| v.height <= max);
    let best = (0..variants.len()).filter(|&i| fits(&variants[i])).max_by_key(|&i| score(&variants[i]));
    best.unwrap_or_else(|| (0..variants.len()).min_by_key(|&i| (variants[i].height, variants[i].bandwidth)).unwrap_or(0))
}

fn parse_media(url: &str, text: &str, prefetch: bool) -> Result<Playlist> {
    let lines: Vec<&str> = lines(text).collect();
    if !lines.iter().any(|l| tag(l, "#EXTINF:").is_some() || tag(l, "#EXT-X-PREFETCH:").is_some() || tag(l, "#EXT-X-TWITCH-PREFETCH:").is_some()) {
        return Err(Error::Unsupported(format!("{url} has no segments")));
    }
    // Twitch marks its adverts with date ranges.
    let mut adverts: Vec<(i64, i64)> = Vec::new();
    let mut sequence = 0i64;
    for line in &lines {
        if let Some(first) = tag(line, "#EXT-X-MEDIA-SEQUENCE:") {
            sequence = first.trim().parse().unwrap_or(0);
        } else if let Some(range) = tag(line, "#EXT-X-DATERANGE:") {
            let attributes = attributes(range);
            let get = |name: &str| attributes.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str());
            let advert = get("CLASS").is_some_and(|c| c.eq_ignore_ascii_case("twitch-stitched-ad"))
                || get("ID").is_some_and(|id| id.to_ascii_lowercase().starts_with("stitched-ad-"));
            if let (true, Some(start)) = (advert, get("START-DATE").and_then(date)) {
                let end = get("END-DATE")
                    .and_then(date)
                    .or_else(|| get("DURATION").and_then(|d| d.trim().parse::<f64>().ok()).map(|d| start + (d * 1000.) as i64))
                    .unwrap_or(start);
                adverts.push((start, end));
            }
        }
    }

    let mut playlist = Playlist::default();
    let (mut duration, mut advert_title, mut range) = (0f64, false, None);
    let (mut date_ms, mut map): (Option<i64>, Map) = (None, None);
    let mut prefetched = Vec::new();
    // Where the next byte range starts when it doesn't say.
    let mut range_end = 0u64;
    for line in &lines {
        if let Some(value) = tag(line, "#EXT-X-MAP:") {
            let attributes = attributes(value);
            let get = |name: &str| attributes.iter().find(|(n, _)| n == name).map(|(_, v)| v.clone());
            map = get("URI").map(|uri| (join(url, &uri), get("BYTERANGE").and_then(|r| byte_range(&r, 0))));
        } else if let Some(value) = tag(line, "#EXT-X-KEY:") {
            let attributes = attributes(value);
            if attributes.iter().any(|(n, v)| n == "METHOD" && !v.eq_ignore_ascii_case("NONE")) {
                return Err(Error::Unsupported("encrypted HLS".into()));
            }
        } else if let Some(value) = tag(line, "#EXT-X-PROGRAM-DATE-TIME:") {
            date_ms = date(value);
        } else if let Some(value) = tag(line, "#EXT-X-BYTERANGE:") {
            range = byte_range(value, range_end);
        } else if let Some(value) = tag(line, "#EXTINF:") {
            let (length, title) = value.split_once(',').unwrap_or((value, ""));
            duration = length.trim().parse().unwrap_or(0.);
            advert_title = title.trim().get(..7).is_some_and(|t| t.eq_ignore_ascii_case("Amazon|"));
        } else if line.eq_ignore_ascii_case("#EXT-X-ENDLIST") {
            playlist.ended = true;
        } else if let Some(value) = tag(line, "#EXT-X-PREFETCH:").or_else(|| tag(line, "#EXT-X-TWITCH-PREFETCH:")) {
            prefetched.push(join(url, value.trim()));
        } else if !line.starts_with('#') {
            let in_advert = date_ms.is_some_and(|at| adverts.iter().any(|&(start, end)| at >= start && at < end));
            if let Some((first, count)) = range {
                range_end = first + count;
            }
            playlist.segments.push(Segment {
                sequence: sequence + playlist.segments.len() as i64,
                url: join(url, line),
                range: range.take(),
                duration,
                advert: advert_title || in_advert,
                prefetch: false,
                map: map.clone(),
            });
            // A segment without a date of its own follows the one before.
            date_ms = date_ms.map(|at| at + (duration * 1000.) as i64);
            (duration, advert_title) = (0., false);
        }
    }
    if prefetch {
        // A segment still being made is taken to be as long as the last
        // finished one; during an advert break it is part of the break.
        let last = playlist.segments.last().cloned();
        let length = last.as_ref().map(|s| s.duration).filter(|d| *d > 0.).unwrap_or(2.);
        let advert = last.is_some_and(|s| s.advert);
        for url in prefetched {
            playlist.segments.push(Segment {
                sequence: sequence + playlist.segments.len() as i64,
                url,
                range: None,
                duration: length,
                advert,
                prefetch: true,
                map: map.clone(),
            });
        }
    }
    Ok(playlist)
}

/// `count@first`, or `count` following `after`.
fn byte_range(value: &str, after: u64) -> Option<(u64, u64)> {
    let value = value.trim().trim_matches('"');
    let (count, first) = match value.split_once('@') {
        Some((count, first)) => (count.trim().parse().ok()?, first.trim().parse().ok()?),
        None => (value.parse().ok()?, after),
    };
    Some((first, count))
}

fn lines(text: &str) -> impl Iterator<Item = &str> {
    text.lines().map(str::trim).filter(|l| !l.is_empty())
}

/// What follows `name` (which ends in `:`) on `line`, any case.
fn tag<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    line.get(..name.len()).filter(|head| head.eq_ignore_ascii_case(name)).map(|_| &line[name.len()..])
}

/// `NAME=value,NAME="quoted, value"` as pairs, names in capitals.
fn attributes(list: &str) -> Vec<(String, String)> {
    let mut found = Vec::new();
    let mut rest = list.trim();
    while !rest.is_empty() {
        let Some(eq) = rest.find('=') else { break };
        let name = rest[..eq].trim().to_ascii_uppercase();
        rest = &rest[eq + 1..];
        let value;
        if let Some(quoted) = rest.strip_prefix('"') {
            let end = quoted.find('"').unwrap_or(quoted.len());
            value = &quoted[..end];
            rest = quoted.get(end + 1..).unwrap_or_default();
            rest = rest.split_once(',').map_or("", |(_, r)| r);
        } else {
            let end = rest.find(',').unwrap_or(rest.len());
            value = &rest[..end];
            rest = rest.get(end + 1..).unwrap_or_default();
        }
        found.push((name, value.trim().to_string()));
        rest = rest.trim_start();
    }
    found
}

/// An ISO 8601 date and time, such as `2026-09-16T12:00:02.500Z`, as
/// milliseconds since 1970.
fn date(text: &str) -> Option<i64> {
    let text = text.trim().trim_matches('"');
    let (day, time) = text.split_once(['T', 't', ' '])?;
    let mut d = day.splitn(3, '-').map(|p| p.parse::<i64>());
    let (year, month, mday) = (d.next()?.ok()?, d.next()?.ok()?, d.next()?.ok()?);
    // The zone: Z, or +hh:mm / -hh:mm / +hhmm.
    let (clock, offset) = match time.find(['Z', 'z', '+', '-']) {
        Some(i) => {
            let zone = &time[i..];
            let offset = if zone.eq_ignore_ascii_case("z") {
                0
            } else {
                let sign = if zone.starts_with('-') { -1 } else { 1 };
                let digits: String = zone[1..].chars().filter(char::is_ascii_digit).collect();
                let hours: i64 = digits.get(..2)?.parse().ok()?;
                let minutes: i64 = digits.get(2..4).map_or(Some(0), |m| m.parse().ok())?;
                sign * (hours * 60 + minutes) * 60_000
            };
            (&time[..i], offset)
        }
        None => (time, 0),
    };
    let mut c = clock.splitn(3, ':');
    let (hour, minute): (i64, i64) = (c.next()?.parse().ok()?, c.next()?.parse().ok()?);
    let seconds: f64 = c.next().map_or(Some(0.), |s| s.parse().ok())?;
    // Days from the civil calendar (Howard Hinnant's method).
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * ((month + 9) % 12) + 2) / 5 + mday - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(((days * 24 + hour) * 60 + minute) * 60_000 + (seconds * 1000.).round() as i64 - offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MASTER: &str = r#"#EXTM3U
#EXT-X-STREAM-INF:BANDWIDTH=8000000,RESOLUTION=1920x1080,CODECS="avc1.64002A,mp4a.40.2",VIDEO="chunked",FRAME-RATE=60.000
chunked/index.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=3000000,RESOLUTION=1280x720,CODECS="avc1.4D401F,mp4a.40.2",VIDEO="720p60"
720p60/index.m3u8
#EXT-X-STREAM-INF:BANDWIDTH=700000,RESOLUTION=640x360,VIDEO="360p30"
360p30/index.m3u8
"#;

    #[test]
    fn reads_master_playlists() {
        let found = variants("https://h.example/live/master.m3u8", MASTER);
        assert_eq!(found.len(), 3);
        assert_eq!(found[0].url, "https://h.example/live/chunked/index.m3u8");
        assert!(found[0].source && found[0].frame_rate == 60.);
        assert_eq!((found[1].height, found[1].frame_rate, found[1].codecs.as_deref()), (720, 60., Some("avc1.4D401F,mp4a.40.2")));
        assert_eq!(choose(&found, None), 0);
        assert_eq!(choose(&found, Some(720)), 1);
        assert_eq!(choose(&found, Some(200)), 2);
    }

    #[test]
    fn reads_media_playlists_with_prefetch_and_adverts() {
        let text = "#EXTM3U
#EXT-X-TARGETDURATION:2
#EXT-X-MEDIA-SEQUENCE:100
#EXT-X-DATERANGE:ID=\"stitched-ad-1\",CLASS=\"twitch-stitched-ad\",START-DATE=\"2026-09-16T12:00:02.000Z\",DURATION=2.0
#EXT-X-PROGRAM-DATE-TIME:2026-09-16T12:00:00.000Z
#EXTINF:2.000,live
a.ts
#EXT-X-PROGRAM-DATE-TIME:2026-09-16T12:00:02.000Z
#EXTINF:2.000,live
b.ts
#EXTINF:2.000,Amazon|123
c.ts
#EXTINF:2.000,live
d.ts
#EXT-X-PREFETCH:https://cdn.example/e.ts
#EXT-X-TWITCH-PREFETCH:f.ts
";
        let playlist = parse_media("https://h.example/p/index.m3u8", text, true).unwrap();
        let s = &playlist.segments;
        assert_eq!(s.len(), 6);
        assert_eq!(s.iter().map(|s| s.sequence).collect::<Vec<_>>(), [100, 101, 102, 103, 104, 105]);
        assert_eq!(s.iter().map(|s| s.advert).collect::<Vec<_>>(), [false, true, true, false, false, false]);
        assert_eq!(s[4].url, "https://cdn.example/e.ts");
        assert_eq!(s[5].url, "https://h.example/p/f.ts");
        assert!(s[4].prefetch && !s[3].prefetch && !playlist.ended);
        assert_eq!(live_edge(&playlist), 104);
        let without = parse_media("https://h.example/p/index.m3u8", text, false).unwrap();
        assert_eq!((without.segments.len(), live_edge(&without)), (4, 103));
    }

    #[test]
    fn reads_fragmented_mp4_and_byte_ranges() {
        let text = "#EXTM3U
#EXT-X-PLAYLIST-TYPE:VOD
#EXT-X-MAP:URI=\"init.mp4\",BYTERANGE=\"700@0\"
#EXTINF:4.0,
#EXT-X-BYTERANGE:1000@700
all.mp4
#EXTINF:4.0,
#EXT-X-BYTERANGE:1500
all.mp4
#EXT-X-ENDLIST
";
        let playlist = parse_media("http://h.example/v/play.m3u8", text, true).unwrap();
        assert!(playlist.ended);
        assert_eq!(playlist.segments[0].map, Some(("http://h.example/v/init.mp4".into(), Some((0, 700)))));
        assert_eq!(playlist.segments[0].range, Some((700, 1000)));
        assert_eq!(playlist.segments[1].range, Some((1700, 1500)));
        assert!(parse_media("http://h/x.m3u8", "#EXTM3U\n#EXT-X-KEY:METHOD=AES-128,URI=\"k\"\n#EXTINF:2,\na.ts\n", true).is_err());
    }

    #[test]
    fn reads_dates() {
        assert_eq!(date("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(date("2026-09-16T12:00:02.500Z"), Some(1_789_560_002_500));
        assert_eq!(date("2026-09-16T15:00:02.500+03:00"), date("2026-09-16T12:00:02.500Z"));
    }
}
