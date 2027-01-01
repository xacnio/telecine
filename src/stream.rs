//! A live stream: FLV tags built from the writer's samples and sent to an RTMP
//! server by a thread of its own. When the network falls behind, video is
//! dropped up to the next keyframe instead of letting the delay grow. A lost
//! connection is retried; the stream resumes at the next keyframe.
//!
//! The first audio track goes as plain FLV audio. More tracks, such as a
//! Twitch VOD track, go as Enhanced RTMP multitrack audio with track ids 1, 2...

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::VideoCodec;
use crate::error::{Error, Result};
use crate::codec::AudioCodec;
use crate::mux::AudioTrack;
use crate::rtmp::{AUDIO, Amf, Conn, DATA, VIDEO};

/// What the stream's headers need, known once the writer has its first keyframe.
pub(crate) struct StreamInfo {
    pub codec: VideoCodec,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub video_kbps: u32,
    /// `avcC`, `hvcC` or `av1C`.
    pub video_config: Vec<u8>,
    /// Every audio track of the recording.
    pub audio: Vec<AudioTrack>,
}

/// How a live stream is doing.
#[derive(Clone, Debug, Default)]
pub struct StreamStats {
    /// Bytes sent so far.
    pub bytes_sent: u64,
    /// Video frames left out because the connection fell behind.
    pub frames_dropped: u64,
    /// Still sending, or trying to reconnect.
    pub live: bool,
    /// Reconnecting after the connection was lost.
    pub reconnecting: bool,
    /// Times the connection was made again.
    pub reconnects: u32,
    /// The last connection error: why the stream ended, or why it is reconnecting.
    pub error: Option<String>,
}

enum Item {
    /// Metadata and decoder configs, sent again after a reconnect.
    Header { kind: u8, data: Vec<u8> },
    Tag { kind: u8, time: u32, key: bool, data: Vec<u8> },
    End,
}

#[derive(Default)]
struct Shared {
    bytes: AtomicU64,
    dropped: AtomicU64,
    ended: AtomicBool,
    reconnecting: AtomicBool,
    reconnects: AtomicU64,
    error: Mutex<Option<String>>,
}

/// Where to reconnect to.
struct Target {
    url: String,
    codec: VideoCodec,
    multitrack: bool,
    attempts: u32,
}

pub(crate) struct Stream {
    tx: SyncSender<Item>,
    thread: Option<JoinHandle<()>>,
    shared: Arc<Shared>,
    /// The recording's audio tracks the stream carries, in stream track order.
    tracks: Vec<usize>,
    /// Decode time of the first keyframe sent, 100 ns.
    base: Option<i64>,
    /// Waiting for a keyframe after dropping video.
    dropping: bool,
}

/// Audio and video may arrive this far apart before one goes out alone, ms.
const HOLD: u32 = 300;

impl Stream {
    /// Connects to `url`; a refusal fails here. A connection lost later is tried
    /// again up to `attempts` times.
    pub fn connect(url: &str, codec: VideoCodec, fps: u32, tracks: Vec<usize>, attempts: u32) -> Result<Self> {
        if matches!(codec, VideoCodec::ProRes | VideoCodec::Mjpeg) {
            return Err(Error::Unsupported(format!("RTMP doesn't carry {codec:?}")));
        }
        let multitrack = tracks.len() > 1;
        let conn = Conn::publish(url, codec, multitrack)?;
        let target = Target { url: url.to_string(), codec, multitrack, attempts };
        // About three seconds of video and audio.
        let (tx, rx) = mpsc::sync_channel(fps as usize * 3 + 150);
        let shared = Arc::new(Shared::default());
        let thread = std::thread::Builder::new()
            .name("telecine stream".into())
            .spawn({
                let shared = shared.clone();
                move || send(conn, &target, &rx, &shared)
            })
            .map_err(Error::Io)?;
        Ok(Self { tx, thread: Some(thread), shared, tracks, base: None, dropping: false })
    }

    fn push(&mut self, item: Item) -> bool {
        match self.tx.try_send(item) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) => false,
            // The thread ended; its error is in the stats.
            Err(TrySendError::Disconnected(_)) => true,
        }
    }

    fn start(&mut self, info: &StreamInfo, dts: i64) {
        self.base = Some(dts);
        self.tracks.retain(|&t| t < info.audio.len());
        let audio: Vec<&AudioTrack> = self.tracks.iter().map(|&t| &info.audio[t]).collect();
        self.push(Item::Header { kind: DATA, data: metadata(info, &audio) });
        let header = video_tag(info.codec, true, PacketKind::Header, &info.video_config);
        self.push(Item::Header { kind: VIDEO, data: header });
        for (id, track) in audio.iter().enumerate() {
            // MP3 has no config to send.
            if track.codec != AudioCodec::Mp3 {
                self.push(Item::Header { kind: AUDIO, data: audio_tag(track.codec, id, 0, &track.config) });
            }
        }
    }

    pub fn video(&mut self, info: &StreamInfo, dts: i64, pts: i64, key: bool, data: &[u8]) {
        if self.base.is_none() {
            if !key {
                return;
            }
            self.start(info, dts);
        }
        if self.dropping && !key {
            self.shared.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let base = self.base.unwrap_or(dts);
        let time = ms(dts - base).max(0);
        let offset = (ms(pts - base) - ms(dts - base)) as i32;
        let time = time as u32;
        let tag = video_tag(info.codec, key, PacketKind::Frame(offset), data);
        self.dropping = !self.push(Item::Tag { kind: VIDEO, time, key, data: tag });
        if self.dropping {
            self.shared.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// A packet of the recording's audio `track`.
    pub fn audio(&mut self, info: &StreamInfo, track: usize, pts: i64, data: &[u8]) {
        let Some(base) = self.base else { return };
        let Some(id) = self.tracks.iter().position(|&t| t == track) else { return };
        if pts < base {
            return;
        }
        let time = ms(pts - base) as u32;
        let codec = info.audio[track].codec;
        self.push(Item::Tag { kind: AUDIO, time, key: true, data: audio_tag(codec, id, 1, data) });
    }

    pub fn stats(&self) -> StreamStats {
        StreamStats {
            bytes_sent: self.shared.bytes.load(Ordering::Relaxed),
            frames_dropped: self.shared.dropped.load(Ordering::Relaxed),
            live: !self.shared.ended.load(Ordering::Relaxed),
            reconnecting: self.shared.reconnecting.load(Ordering::Relaxed),
            reconnects: self.shared.reconnects.load(Ordering::Relaxed) as u32,
            error: self.shared.error.lock().unwrap().clone(),
        }
    }

    /// Sends what is queued, ends the stream and returns its stats.
    pub fn finish(mut self) -> StreamStats {
        let _ = self.tx.send(Item::End);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        let mut stats = self.stats();
        stats.live = false;
        stats
    }
}

/// 100 ns to the nearest millisecond.
fn ms(hns: i64) -> i64 {
    (hns + 5_000).div_euclid(10_000)
}

/// AAC, 44 kHz, 16 bit, stereo: the only header FLV allows for AAC.
const AAC_HEADER: u8 = 0xaf;
/// MP3, 44 kHz, 16 bit, stereo; the frames carry their real rate.
const MP3_HEADER: u8 = 0x2f;

fn audio_fourcc(codec: AudioCodec) -> &'static [u8; 4] {
    match codec {
        AudioCodec::Aac | AudioCodec::HeAac | AudioCodec::HeAacV2 => b"mp4a",
        AudioCodec::Mp3 => b".mp3",
        AudioCodec::Opus => b"Opus",
        AudioCodec::Flac => b"fLaC",
        // Nothing streams these: the stream takes encoded or AAC tracks only.
        AudioCodec::Pcm => b"lpcm",
        AudioCodec::Alac => b"alac",
        AudioCodec::Vorbis => b"vorb",
        AudioCodec::Ac3 => b"ac-3",
        AudioCodec::Eac3 => b"ec-3",
        AudioCodec::Dts => b"dtsc",
    }
}

/// The body of an audio tag; `packet` is 0 for the config, 1 for a frame.
/// Track 0 is plain FLV for AAC and MP3, Enhanced RTMP for the rest; other
/// tracks are one-track Enhanced RTMP multitrack packets.
fn audio_tag(codec: AudioCodec, track: usize, packet: u8, data: &[u8]) -> Vec<u8> {
    let mut tag = Vec::with_capacity(data.len() + 7);
    match (track, codec) {
        (0, AudioCodec::Aac) => tag.extend_from_slice(&[AAC_HEADER, packet]),
        (0, AudioCodec::Mp3) => tag.push(MP3_HEADER),
        (0, _) => {
            tag.push(0x90 | packet);
            tag.extend_from_slice(audio_fourcc(codec));
        }
        _ => {
            // ExHeader with packet type Multitrack, then OneTrack and the inner type.
            tag.extend_from_slice(&[0x90 | 5, packet]);
            tag.extend_from_slice(audio_fourcc(codec));
            tag.push(track as u8);
        }
    }
    tag.extend_from_slice(data);
    tag
}

enum PacketKind {
    Header,
    /// A frame with its composition offset, ms.
    Frame(i32),
}

/// The body of a video tag: legacy FLV for H.264, Enhanced RTMP for HEVC and AV1.
fn video_tag(codec: VideoCodec, key: bool, kind: PacketKind, data: &[u8]) -> Vec<u8> {
    let frame_type: u8 = if key { 1 } else { 2 };
    let mut tag = Vec::with_capacity(data.len() + 8);
    let offset = |tag: &mut Vec<u8>, offset: i32| tag.extend_from_slice(&offset.to_be_bytes()[1..]);
    match codec {
        VideoCodec::H264 => {
            tag.push(frame_type << 4 | 7);
            match kind {
                PacketKind::Header => {
                    tag.push(0);
                    offset(&mut tag, 0);
                }
                PacketKind::Frame(cts) => {
                    tag.push(1);
                    offset(&mut tag, cts);
                }
            }
        }
        VideoCodec::Hevc
        | VideoCodec::Av1
        | VideoCodec::Vp9
        | VideoCodec::Vp8
        | VideoCodec::Mpeg2
        | VideoCodec::ProRes
        | VideoCodec::Mjpeg => {
            let fourcc = match codec {
                VideoCodec::Hevc => b"hvc1",
                VideoCodec::Vp9 => b"vp09",
                VideoCodec::Vp8 => b"vp08",
                VideoCodec::Mpeg2 => b"mp2v",
                VideoCodec::ProRes => b"apcn",
                VideoCodec::Mjpeg => b"jpeg",
                _ => b"av01",
            };
            let packet: u8 = match kind {
                PacketKind::Header => 0,
                PacketKind::Frame(_) => 1,
            };
            tag.push(0x80 | frame_type << 4 | packet);
            tag.extend_from_slice(fourcc);
            // Only HEVC frames carry a composition offset.
            if let (VideoCodec::Hevc, PacketKind::Frame(cts)) = (codec, kind) {
                offset(&mut tag, cts);
            }
        }
    }
    tag.extend_from_slice(data);
    tag
}

/// FLV's number for AAC and MP3, the fourcc for the rest.
fn audio_codec_id(codec: AudioCodec) -> f64 {
    match codec {
        AudioCodec::Aac => 10.,
        AudioCodec::Mp3 => 2.,
        _ => u32::from_be_bytes(*audio_fourcc(codec)) as f64,
    }
}

/// `@setDataFrame onMetaData`.
fn metadata(info: &StreamInfo, audio: &[&AudioTrack]) -> Vec<u8> {
    let codec_id = match info.codec {
        VideoCodec::H264 => 7.,
        VideoCodec::Hevc => u32::from_be_bytes(*b"hvc1") as f64,
        VideoCodec::Av1 => u32::from_be_bytes(*b"av01") as f64,
        VideoCodec::Vp9 => u32::from_be_bytes(*b"vp09") as f64,
        VideoCodec::Vp8 => u32::from_be_bytes(*b"vp08") as f64,
        VideoCodec::Mpeg2 => u32::from_be_bytes(*b"mp2v") as f64,
        VideoCodec::ProRes => u32::from_be_bytes(*b"apcn") as f64,
        VideoCodec::Mjpeg => u32::from_be_bytes(*b"jpeg") as f64,
    };
    let mut props = vec![
        ("duration".to_string(), Amf::Number(0.)),
        ("width".to_string(), Amf::Number(info.width as f64)),
        ("height".to_string(), Amf::Number(info.height as f64)),
        ("videodatarate".to_string(), Amf::Number(info.video_kbps as f64)),
        ("framerate".to_string(), Amf::Number(info.fps as f64)),
        ("videocodecid".to_string(), Amf::Number(codec_id)),
    ];
    if let Some(audio) = audio.first() {
        props.extend([
            ("audiodatarate".to_string(), Amf::Number(audio.bitrate as f64 / 1000.)),
            ("audiosamplerate".to_string(), Amf::Number(audio.sample_rate as f64)),
            ("audiosamplesize".to_string(), Amf::Number(16.)),
            ("stereo".to_string(), Amf::Bool(audio.channels == 2)),
            ("audiocodecid".to_string(), Amf::Number(audio_codec_id(audio.codec))),
        ]);
    }
    if audio.len() > 1 {
        let tracks = audio[1..]
            .iter()
            .enumerate()
            .map(|(i, track)| {
                let info = Amf::Object(vec![
                    ("audiodatarate".to_string(), Amf::Number(track.bitrate as f64 / 1000.)),
                    ("channels".to_string(), Amf::Number(track.channels as f64)),
                    ("samplerate".to_string(), Amf::Number(track.sample_rate as f64)),
                    ("audiocodecid".to_string(), Amf::Number(u32::from_be_bytes(*audio_fourcc(track.codec)) as f64)),
                ]);
                ((i + 1).to_string(), info)
            })
            .collect();
        props.push(("audioTrackIdInfoMap".to_string(), Amf::Object(tracks)));
    }
    props.push(("encoder".to_string(), Amf::str("telecine")));
    let mut out = Vec::new();
    Amf::str("@setDataFrame").write(&mut out);
    Amf::str("onMetaData").write(&mut out);
    Amf::Map(props).write(&mut out);
    out
}

/// The stream thread: sends, and reconnects when the connection is lost.
fn send(conn: Conn, target: &Target, rx: &Receiver<Item>, shared: &Shared) {
    let mut conn = Some(conn);
    let mut headers: Vec<(u8, Vec<u8>)> = Vec::new();
    let mut resumed = false;
    while let Some(live) = &mut conn {
        let result = pump(live, rx, shared, &mut headers, resumed);
        let Err(err) = result else { break };
        *shared.error.lock().unwrap() = Some(err.to_string());
        // Close the broken connection before dialing again.
        drop(conn.take());
        shared.reconnecting.store(true, Ordering::Relaxed);
        conn = reconnect(target, rx, shared);
        shared.reconnecting.store(false, Ordering::Relaxed);
        resumed = true;
    }
    shared.ended.store(true, Ordering::Relaxed);
    if let Some(conn) = conn {
        conn.close();
    }
}

/// Tries to connect again, dropping what arrives meanwhile. `None` once out of
/// attempts or when the stream ends.
fn reconnect(target: &Target, rx: &Receiver<Item>, shared: &Shared) -> Option<Conn> {
    for attempt in 0..target.attempts {
        let wait = Duration::from_secs((1u64 << attempt.min(4)).min(10));
        let until = Instant::now() + wait;
        while let Some(left) = until.checked_duration_since(Instant::now()) {
            match rx.recv_timeout(left) {
                Ok(Item::Tag { kind: VIDEO, .. }) => {
                    shared.dropped.fetch_add(1, Ordering::Relaxed);
                }
                Ok(Item::End) | Err(RecvTimeoutError::Disconnected) => return None,
                Ok(_) | Err(RecvTimeoutError::Timeout) => {}
            }
        }
        match Conn::publish(&target.url, target.codec, target.multitrack) {
            Ok(conn) => {
                shared.reconnects.fetch_add(1, Ordering::Relaxed);
                *shared.error.lock().unwrap() = None;
                return Some(conn);
            }
            Err(err) => *shared.error.lock().unwrap() = Some(err.to_string()),
        }
    }
    None
}

/// Sends until the stream ends (`Ok`) or the connection fails. After a
/// reconnect it sends the headers again and resumes at a keyframe, with times
/// counted from there.
fn pump(
    conn: &mut Conn,
    rx: &Receiver<Item>,
    shared: &Shared,
    headers: &mut Vec<(u8, Vec<u8>)>,
    resumed: bool,
) -> Result<()> {
    if resumed {
        for (kind, body) in headers.iter() {
            conn.media(*kind, 0, body)?;
        }
    }
    // Time the new connection starts at; `None` until its first keyframe.
    let mut offset = if resumed { None } else { Some(0) };
    let (mut video, mut audio) = (VecDeque::new(), VecDeque::new());
    let mut newest = 0u32;
    let mut has_audio = false;
    let mut polled = Instant::now();
    loop {
        let ending = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(Item::Header { kind, data }) => {
                conn.media(kind, 0, &data)?;
                headers.push((kind, data));
                false
            }
            Ok(Item::Tag { kind, time, key, data: body }) => {
                if offset.is_none() && kind == VIDEO && key {
                    offset = Some(time);
                }
                match offset {
                    Some(start) if time >= start => {
                        let time = time - start;
                        newest = newest.max(time);
                        if kind == VIDEO {
                            video.push_back((time, body));
                        } else {
                            has_audio = true;
                            // Tracks arrive apart; keep the queue in time order.
                            let at = audio.iter().rposition(|(t, _)| *t <= time).map_or(0, |i| i + 1);
                            audio.insert(at, (time, body));
                        }
                    }
                    _ if kind == VIDEO => {
                        shared.dropped.fetch_add(1, Ordering::Relaxed);
                    }
                    _ => {}
                }
                false
            }
            Ok(Item::End) | Err(RecvTimeoutError::Disconnected) => true,
            Err(RecvTimeoutError::Timeout) => false,
        };
        loop {
            let take_audio = match (video.front(), audio.front()) {
                (Some((v, _)), Some((a, _))) => a <= v,
                (Some((v, _)), None) => {
                    if ending || !has_audio || newest - v > HOLD {
                        false
                    } else {
                        break;
                    }
                }
                (None, Some((a, _))) => {
                    if ending || newest - a > HOLD {
                        true
                    } else {
                        break;
                    }
                }
                (None, None) => break,
            };
            let (kind, (time, body)) =
                if take_audio { (AUDIO, audio.pop_front().unwrap()) } else { (VIDEO, video.pop_front().unwrap()) };
            conn.media(kind, time, &body)?;
        }
        shared.bytes.fetch_add(std::mem::take(&mut conn.bytes_sent), Ordering::Relaxed);
        if ending {
            return Ok(());
        }
        if polled.elapsed() > Duration::from_millis(250) {
            conn.poll()?;
            polled = Instant::now();
        }
    }
}
