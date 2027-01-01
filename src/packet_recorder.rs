//! Recording packets that are already coded, such as a live stream read with
//! [`Demuxer`](crate::Demuxer): to a file, a replay buffer and an RTMP
//! stream, without decoding or encoding anything.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::clock::HNS_PER_SEC;
use crate::demuxer::{config_units, Packet, Track, TrackKind};
use crate::codec::AudioCodec;
use crate::error::{Error, Result};
use crate::mux::{self, AudioTrack, MuxConfig, MuxMsg, MuxStats};
use crate::output::{self, Container, Outputs};
use crate::stream::{Stream, StreamStats};
use crate::VideoCodec;

/// Sets up a [`PacketRecorder`].
pub struct PacketRecorderBuilder {
    video: Track,
    audio: Vec<Track>,
    path: Option<PathBuf>,
    container: Container,
    replay_secs: Option<u32>,
    replay_dir: Option<PathBuf>,
    stream: Option<String>,
    stream_tracks: Vec<usize>,
    stream_attempts: u32,
    fps: u32,
    trim: i64,
}

impl PacketRecorderBuilder {
    /// Writes a file from the first keyframe on.
    pub fn file(mut self, path: impl AsRef<Path>) -> Self {
        self.path = Some(path.as_ref().to_path_buf());
        self
    }

    /// The file's container; fragmented MP4 by default.
    pub fn container(mut self, container: Container) -> Self {
        self.container = container;
        self
    }

    /// Keeps the last `seconds` in memory for
    /// [`PacketRecorder::save_replay`].
    pub fn replay_buffer(mut self, seconds: u32) -> Self {
        self.replay_secs = Some(seconds);
        self
    }

    /// Keeps the replay buffer in segment files in `dir` instead of memory.
    pub fn replay_on_disk(mut self, dir: impl AsRef<Path>) -> Self {
        self.replay_dir = Some(dir.as_ref().to_path_buf());
        self
    }

    /// Streams to an `rtmp://` or `rtmps://` address too.
    pub fn stream(mut self, url: impl Into<String>) -> Self {
        self.stream = Some(url.into());
        self
    }

    /// Which audio tracks the stream carries, by their place among the audio
    /// tracks given; the first by default.
    pub fn stream_tracks(mut self, tracks: impl IntoIterator<Item = usize>) -> Self {
        self.stream_tracks = tracks.into_iter().collect();
        self
    }

    /// Frame rate for the file's time scale, the fragment length and the
    /// stream's metadata. 60 by default, which keeps exact times for every
    /// common rate but 23.976.
    pub fn fps(mut self, fps: u32) -> Self {
        self.fps = fps.max(1);
        self
    }

    /// Starts playback of an MP4 or MOV file `hns` (100 ns units) after the
    /// first keyframe, with an edit list, so a cut can start between
    /// keyframes. Pictures before that point are still in the file for the
    /// decoder; audio keeps one packet before it. For one file only: it
    /// fails with Matroska, which can't say this, and with a replay buffer.
    /// The stream starts at the keyframe.
    pub fn trim(mut self, hns: i64) -> Self {
        self.trim = hns.max(0);
        self
    }

    /// Starts the writer.
    pub fn start(self) -> Result<PacketRecorder> {
        if self.path.is_none() && self.replay_secs.is_none() && self.stream.is_none() {
            return Err(Error::Unsupported("nothing to write: give a file, a replay buffer or a stream".into()));
        }
        let TrackKind::Video { codec, width, height } = self.video.kind else {
            return Err(Error::Unsupported("the first track has to be video".into()));
        };
        if !matches!(codec, VideoCodec::H264 | VideoCodec::Hevc) {
            return Err(Error::Unsupported("only H.264 and HEVC packets are recorded".into()));
        }
        let mut audio = Vec::new();
        for (i, track) in self.audio.iter().enumerate() {
            match track.kind {
                TrackKind::Audio { codec: AudioCodec::Aac, sample_rate, channels } if sample_rate > 0 && !track.config.is_empty() => {
                    audio.push(AudioTrack {
                        name: track.language.clone().unwrap_or_else(|| format!("Track {}", i + 1)),
                        codec: AudioCodec::Aac,
                        // HE-AAC frames hold 2048 samples at the output rate.
                        frame: if crate::aac::sbr_config(&track.config) { 2048 } else { 1024 },
                        sample_rate,
                        channels: channels.max(1) as u32,
                        bitrate: 0,
                        config: track.config.clone(),
                        delay: 0,
                    });
                }
                _ => return Err(Error::Unsupported(format!("audio track {} isn't AAC with a known format", track.id))),
            }
        }
        let edits = matches!(self.container, Container::Mp4 | Container::Mp4Fragmented | Container::Mov | Container::MovFragmented);
        if self.trim > 0 && (!edits || self.replay_secs.is_some()) {
            return Err(Error::Unsupported("only an MP4 or MOV file can start between keyframes".into()));
        }
        if let Some(&track) = self.stream_tracks.iter().find(|&&t| t >= audio.len().max(1)) {
            return Err(Error::Unsupported(format!("no audio track {track} to stream")));
        }
        let mut outputs = Outputs::new(self.path.clone(), self.container, self.replay_secs, self.replay_dir.as_deref())?;
        if let Some(url) = &self.stream {
            outputs.start_stream(Stream::connect(url, codec, self.fps, self.stream_tracks.clone(), self.stream_attempts)?)?;
        }
        let outputs = Arc::new(Mutex::new(outputs));
        let stats = Arc::new(MuxStats { bytes: AtomicU64::new(0), video_samples: AtomicU64::new(0), audio_samples: AtomicU64::new(0) });
        let (tx, rx) = mpsc::sync_channel::<MuxMsg>(1024);
        // Audio from one packet before the trim, so its decoder warms up.
        let audio_from = audio.iter().map(|a| (self.trim - a.frame as i64 * HNS_PER_SEC / a.sample_rate as i64).max(0)).collect();
        let cfg = MuxConfig { codec, kbps: 0, width, height, fps: self.fps, audio, trim: self.trim };
        let writer = {
            let (outputs, stats) = (outputs.clone(), stats.clone());
            std::thread::Builder::new()
                .name("telecine packet writer".into())
                .spawn(move || mux::run(cfg, rx, &outputs, &stats))
                .map_err(Error::Io)?
        };
        let parameter_sets = config_units(codec, &self.video.config);
        Ok(PacketRecorder {
            tx: Some(tx),
            writer: Some(writer),
            outputs,
            stats,
            codec,
            fps: self.fps,
            video_id: self.video.id,
            audio_ids: self.audio.iter().map(|t| t.id).collect(),
            audio_from,
            length_prefixed: !self.video.config.is_empty(),
            parameter_sets,
            origin: None,
            offset: 0,
            last: i64::MIN,
            stream_tracks: self.stream_tracks,
            stream_attempts: self.stream_attempts,
            scratch: Vec::new(),
        })
    }
}

/// Records packets that are already coded: H.264 or HEVC video and AAC
/// audio, as a [`Demuxer`](crate::Demuxer) reads them. Writes a file
/// (fragmented MP4, MOV or Matroska), keeps a replay buffer and streams over
/// RTMP, the same outputs as [`Recorder`](crate::Recorder), with nothing
/// decoded or encoded.
///
/// Recording starts at the first video keyframe; times start at 0 there.
/// Jumps in the source's clock ([`Packet::discontinuity`]) are closed up, so
/// the file plays straight through.
///
/// ```no_run
/// # fn run(mut demuxer: telecine::Demuxer<std::fs::File>) -> telecine::Result<()> {
/// let tracks = demuxer.tracks().to_vec();
/// let video = tracks.iter().find(|t| matches!(t.kind, telecine::TrackKind::Video { .. })).unwrap();
/// let audio: Vec<_> = tracks.iter().filter(|t| matches!(t.kind, telecine::TrackKind::Audio { .. })).cloned().collect();
/// let mut recorder = telecine::PacketRecorder::builder(video, audio).replay_buffer(60).start()?;
/// while let Some(packet) = demuxer.read()? {
///     recorder.write(&packet)?;
/// }
/// recorder.save_replay("clip.mp4", Some(30))?;
/// recorder.finish()?;
/// # Ok(()) }
/// ```
pub struct PacketRecorder {
    tx: Option<SyncSender<MuxMsg>>,
    writer: Option<JoinHandle<Result<()>>>,
    outputs: Arc<Mutex<Outputs>>,
    stats: Arc<MuxStats>,
    codec: VideoCodec,
    fps: u32,
    video_id: u32,
    audio_ids: Vec<u32>,
    /// Per audio track, the first time kept on the file's timeline.
    audio_from: Vec<i64>,
    length_prefixed: bool,
    /// From the track's `avcC`/`hvcC`, put in front of keyframes.
    parameter_sets: Vec<Vec<u8>>,
    /// Source time recording starts at.
    origin: Option<i64>,
    /// Added to source times after a jump in the source's clock.
    offset: i64,
    /// The latest time written, on the file's timeline.
    last: i64,
    stream_tracks: Vec<usize>,
    stream_attempts: u32,
    scratch: Vec<u8>,
}

impl PacketRecorder {
    /// A recorder for `video` and the given audio tracks, from
    /// [`Demuxer::tracks`](crate::Demuxer::tracks).
    pub fn builder(video: &Track, audio: impl IntoIterator<Item = Track>) -> PacketRecorderBuilder {
        PacketRecorderBuilder {
            video: video.clone(),
            audio: audio.into_iter().collect(),
            path: None,
            container: Container::default(),
            replay_secs: None,
            replay_dir: None,
            stream: None,
            stream_tracks: vec![0],
            stream_attempts: 5,
            fps: 60,
            trim: 0,
        }
    }

    /// Writes one packet. Packets of other tracks are skipped.
    pub fn write(&mut self, packet: &Packet) -> Result<()> {
        let video = packet.track == self.video_id;
        let audio = self.audio_ids.iter().position(|&id| id == packet.track);
        if !video && audio.is_none() {
            return Ok(());
        }
        let Some(origin) = self.origin else {
            if !(video && packet.keyframe) {
                return Ok(());
            }
            self.origin = Some(packet.pts);
            return self.write(packet);
        };
        let place = |t: i64, offset: i64| t - origin + offset;
        // A jump in the source clock: carry on one frame after the latest time.
        if packet.discontinuity && self.last > i64::MIN && (place(packet.pts, self.offset) - self.last).abs() > HNS_PER_SEC {
            self.offset = self.last + HNS_PER_SEC / self.fps as i64 - (packet.pts - origin);
        }
        let (pts, dts) = (place(packet.pts, self.offset), place(packet.dts, self.offset));
        let message = if video {
            let mut data = std::mem::take(&mut self.scratch);
            data.clear();
            self.annex_b(packet, &mut data);
            MuxMsg::Video(mux::Packet { pts, dts, key: packet.keyframe, data })
        } else {
            let audio = audio.unwrap();
            if pts < self.audio_from[audio] {
                return Ok(());
            }
            MuxMsg::Audio(audio, mux::Packet { pts, dts: pts, key: true, data: packet.data.clone() })
        };
        self.last = self.last.max(pts);
        self.send(message)
    }

    /// The packet's video as Annex B, which the writer takes, with the
    /// track's parameter sets in front of keyframes.
    fn annex_b(&self, packet: &Packet, out: &mut Vec<u8>) {
        if !self.length_prefixed {
            out.extend_from_slice(&packet.data);
            return;
        }
        if packet.keyframe {
            for set in &self.parameter_sets {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(set);
            }
        }
        let mut rest = &packet.data[..];
        while rest.len() > 4 {
            let size = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
            let Some(nal) = rest.get(4..4 + size) else { break };
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(nal);
            rest = &rest[4 + size..];
        }
    }

    fn send(&mut self, message: MuxMsg) -> Result<()> {
        let sent = self.tx.as_ref().is_some_and(|tx| tx.send(message).is_ok());
        if sent {
            return Ok(());
        }
        // The writer stopped: its own error says why.
        match self.writer.take().map(JoinHandle::join) {
            Some(Ok(Err(err))) => Err(err),
            _ => Err(Error::Stopped("the packet writer")),
        }
    }

    /// Bytes written to the file so far.
    pub fn bytes_written(&self) -> u64 {
        self.stats.bytes.load(Ordering::Relaxed)
    }

    /// Memory, or disk space, the replay buffer holds.
    pub fn replay_bytes(&self) -> u64 {
        self.outputs.lock().unwrap().replay_bytes()
    }

    /// Writes the replay buffer, or its newest `seconds`, to `path` and
    /// returns the length saved. Recording goes on.
    pub fn save_replay(&self, path: impl AsRef<Path>, seconds: Option<u32>) -> Result<Duration> {
        let replay = self.outputs.lock().unwrap().replay()?;
        output::save_replay(path.as_ref(), replay, seconds)
    }

    /// Starts writing a file from the next keyframe on. Fails if a file is
    /// already open.
    pub fn start_file(&self, path: impl AsRef<Path>) -> Result<()> {
        self.outputs.lock().unwrap().start_file(path.as_ref())
    }

    /// Finishes the file and returns its size. The replay buffer and the
    /// stream go on.
    pub fn stop_file(&self) -> Result<u64> {
        let file = self.outputs.lock().unwrap().take_file();
        file.map(|f| f.finish()).unwrap_or_else(|| Err(Error::Unsupported("no file is being written".into())))
    }

    /// Starts streaming to an `rtmp://` or `rtmps://` address from the next
    /// keyframe on. Blocks while connecting.
    pub fn start_stream(&self, url: &str) -> Result<()> {
        let stream = Stream::connect(url, self.codec, self.fps, self.stream_tracks.clone(), self.stream_attempts)?;
        if let Some(old) = self.outputs.lock().unwrap().start_stream(stream)? {
            old.finish();
        }
        Ok(())
    }

    /// Ends the stream and returns its stats.
    pub fn stop_stream(&self) -> Result<StreamStats> {
        let stream = self.outputs.lock().unwrap().take_stream();
        stream.map(Stream::finish).ok_or_else(|| Error::Unsupported("no stream is running".into()))
    }

    /// Writes what's left and closes the file and the stream.
    pub fn finish(mut self) -> Result<()> {
        self.close()
    }

    fn close(&mut self) -> Result<()> {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(MuxMsg::VideoEnd);
            for track in 0..self.audio_ids.len() {
                let _ = tx.send(MuxMsg::AudioEnd(track));
            }
        }
        match self.writer.take().map(JoinHandle::join) {
            Some(Ok(result)) => result,
            Some(Err(_)) => Err(Error::Stopped("the packet writer")),
            None => Ok(()),
        }
    }
}

impl Drop for PacketRecorder {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Demuxer;

    fn open(path: &Path) -> Demuxer<std::io::BufReader<std::fs::File>> {
        Demuxer::new(std::io::BufReader::new(std::fs::File::open(path).unwrap())).unwrap()
    }

    /// Presentation time, keyframe and picture NAL units of each video packet.
    type Video = Vec<(i64, bool, Vec<Vec<u8>>)>;

    /// Video pictures as NAL units without start codes or lengths, and audio frames.
    fn contents(path: &Path) -> (Video, Vec<(i64, Vec<u8>)>) {
        let mut demuxer = open(path);
        let tracks = demuxer.tracks().to_vec();
        let video = tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).unwrap().clone();
        let audio = tracks.iter().find(|t| matches!(t.kind, TrackKind::Audio { .. })).unwrap().id;
        let (mut v, mut a) = (Vec::new(), Vec::new());
        while let Some(p) = demuxer.read().unwrap() {
            if p.track == video.id {
                let mut nals = Vec::new();
                if video.config.is_empty() {
                    nals.extend(crate::bitstream::nal_units(&p.data).map(<[u8]>::to_vec));
                } else {
                    let mut rest = &p.data[..];
                    while rest.len() > 4 {
                        let n = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
                        nals.push(rest[4..4 + n].to_vec());
                        rest = &rest[4 + n..];
                    }
                }
                // Pictures only: H.264 slices, HEVC VCL units.
                nals.retain(|n| match video.kind {
                    TrackKind::Video { codec: VideoCodec::Hevc, .. } => (n[0] >> 1) & 0x3f < 32,
                    _ => (1..=5).contains(&(n[0] & 0x1f)),
                });
                v.push((p.pts, p.keyframe, nals));
            } else if p.track == audio {
                a.push((p.pts, p.data));
            }
        }
        (v, a)
    }

    fn record(source: &Path, file: &Path, container: Container, replay: Option<&Path>, twice: bool) {
        let mut data = std::fs::read(source).unwrap();
        if twice {
            // The same stream again, its clock starting over at a marked
            // discontinuity on the first video packet with an adaptation field.
            let mut again = data.clone();
            let marked = (0..again.len() / 188)
                .find(|&i| {
                    let p = &again[i * 188..];
                    p[1] & 0x40 != 0 && p[3] & 0x20 != 0 && p[4] > 0 && p[5] & 0x40 != 0
                })
                .unwrap();
            again[marked * 188 + 5] |= 0x80;
            data.extend_from_slice(&again);
        }
        let mut demuxer = Demuxer::new(&data[..]).unwrap();
        let tracks = demuxer.tracks().to_vec();
        let video = tracks.iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).unwrap();
        let audio: Vec<Track> = tracks.iter().filter(|t| matches!(t.kind, TrackKind::Audio { .. })).cloned().collect();
        let mut builder = PacketRecorder::builder(video, audio).file(file).container(container);
        if replay.is_some() {
            builder = builder.replay_buffer(120);
        }
        let mut recorder = builder.start().unwrap();
        while let Some(p) = demuxer.read().unwrap() {
            recorder.write(&p).unwrap();
        }
        if let Some(replay) = replay {
            // Reading runs far ahead of the writer: let it catch up first.
            let mut held = 0;
            while recorder.replay_bytes() != held || held == 0 {
                held = recorder.replay_bytes();
                std::thread::sleep(Duration::from_millis(300));
            }
            recorder.save_replay(replay, None).unwrap();
        }
        recorder.finish().unwrap();
    }

    /// Records TC_PACKETS_SRC (MPEG-TS or fragmented MP4) into TC_PACKETS_OUT
    /// as MP4, MKV and a replay save, reads the MP4s back and compares them
    /// with the source; then records the source twice over with a clock jump.
    #[test]
    #[ignore = "needs TC_PACKETS_SRC and TC_PACKETS_OUT"]
    fn records_what_it_reads() {
        let source = PathBuf::from(std::env::var("TC_PACKETS_SRC").unwrap());
        let out = PathBuf::from(std::env::var("TC_PACKETS_OUT").unwrap());
        let (file, replay) = (out.join("file.mp4"), out.join("replay.mp4"));
        record(&source, &file, Container::Mp4Fragmented, Some(&replay), false);
        record(&source, &out.join("file.mkv"), Container::Mkv, None, false);
        let (src_video, src_audio) = contents(&source);
        for (path, whole) in [(&file, true), (&replay, false)] {
            let (video, audio) = contents(path);
            let start = src_video.iter().position(|v| v.1).unwrap();
            // A replay saved while writing lacks the fragment still being built.
            let count_right = if whole { video.len() == src_video.len() - start } else { video.len() * 2 > src_video.len() };
            let same_video = count_right && video.iter().zip(&src_video[start..]).all(|(a, b)| a.2 == b.2 && a.1 == b.1);
            let video_times = video
                .iter()
                .zip(&src_video[start..])
                .all(|(a, b)| ((a.0 - video[0].0) - (b.0 - src_video[start].0)).abs() <= 200);
            let first = src_audio.iter().position(|a| a.1 == audio[0].1).unwrap();
            let same_audio = (!whole || audio.len() == src_audio.len() - first)
                && audio.iter().zip(&src_audio[first..]).all(|(a, b)| a.1 == b.1);
            // Audio sits against the video as it did in the source.
            let lead = |a: i64, v: i64| a - v;
            let sync = (lead(audio[0].0, video[0].0) - lead(src_audio[first].0, src_video[start].0)).abs();
            eprintln!(
                "{}: {} video, {} audio; same video {same_video}, times {video_times}, audio {same_audio}, sync off by {:.2} ms",
                path.file_name().unwrap().to_string_lossy(),
                video.len(),
                audio.len(),
                sync as f64 / 10_000.0
            );
            assert!(same_video && video_times && same_audio && sync < 10_000);
        }
        if source.extension().is_some_and(|e| e == "ts") {
            let twice = out.join("twice.mp4");
            record(&source, &twice, Container::Mp4Fragmented, None, true);
            let (video, audio) = contents(&twice);
            let span = (video.last().unwrap().0 - video[0].0) as f64 / HNS_PER_SEC as f64;
            eprintln!("twice.mp4: {} video over {span:.2} s, {} audio", video.len(), audio.len());
            assert_eq!(video.len(), 2 * src_video.len());
            let mut times: Vec<i64> = video.iter().map(|v| v.0).collect();
            times.sort_unstable();
            assert!(times.windows(2).all(|w| w[1] > w[0]));
        }
    }
}
