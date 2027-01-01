//! The audio of an export on every system: each track read with the crate's
//! demuxer and decoder, cut, brought to a loudness and encoded, or copied,
//! on a thread of its own.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::thread::JoinHandle;

use super::sound::SoundOut;
use crate::clock::HNS_PER_SEC;
use crate::codec::AudioCodec;
use crate::error::{Error, Result};
use crate::loudness::{Limiter, LoudnessMeter};
use crate::mux::{AudioTrack, MuxMsg, Packet};
use crate::demuxer::open_demuxer;
use crate::{AudioDecoder, Demuxer, Track, TrackKind};

/// The sound of an export: 48 kHz stereo.
pub(super) const SAMPLE_RATE: u32 = 48_000;
pub(super) const CHANNELS: u32 = 2;

/// The audio tracks of an export, started.
pub(super) struct Tracks {
    /// How the file describes each.
    pub described: Vec<AudioTrack>,
    threads: Vec<JoinHandle<Result<()>>>,
    go: Vec<Sender<SyncSender<MuxMsg>>>,
}

/// What an export does with its audio.
pub(super) struct Settings {
    pub codec: AudioCodec,
    pub kbps: u32,
    pub loudness: Option<f64>,
}

impl Tracks {
    /// Opens every track of `tracks` from `source`, encoders first, as the
    /// file header describes them. `origin` is the time of the video's first
    /// frame on the packets' clock, `range` 100 ns from it.
    pub fn open(
        source: &Path,
        tracks: Vec<Track>,
        names: &[Option<String>],
        settings: &Settings,
        origin: i64,
        range: (i64, i64),
    ) -> Result<Self> {
        let mut out = Self { described: Vec::new(), threads: Vec::new(), go: Vec::new() };
        for (index, track) in tracks.into_iter().enumerate() {
            let name = names.get(index).cloned().flatten().unwrap_or_else(|| format!("Track {}", index + 1));
            let copy = settings.loudness.is_none() && copies_as(&track, settings.codec);
            let (go, go_rx) = mpsc::channel::<SyncSender<MuxMsg>>();
            out.go.push(go);
            let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<AudioTrack>>(1);
            let (source, codec, kbps, loudness) = (source.to_path_buf(), settings.codec, settings.kbps, settings.loudness);
            out.threads.push(std::thread::spawn(move || -> Result<()> {
                #[cfg(windows)]
                crate::mf::com_thread()?;
                let cut = Cut { path: source, track, origin, range };
                let job = if copy {
                    cut.copy_start().map(|(described, first, lead)| (described, Job::Copy(first, lead)))
                } else {
                    SoundOut::new(codec, SAMPLE_RATE, CHANNELS, kbps).map(|encoder| (encoder.track(&name), Job::Encode(encoder)))
                };
                let job = match job {
                    Ok((mut described, job)) => {
                        described.name = name;
                        let _ = ready_tx.send(Ok(described));
                        job
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return Ok(());
                    }
                };
                let Ok(mux) = go_rx.recv() else { return Ok(()) };
                let result = match job {
                    Job::Copy(first, lead) => cut.copy(first, lead, index, &mux),
                    Job::Encode(encoder) => cut.encode(encoder, loudness, index, &mux),
                };
                let _ = mux.send(MuxMsg::AudioEnd(index));
                result
            }));
            out.described.push(ready_rx.recv().map_err(|_| Error::Stopped("an audio track"))??);
        }
        Ok(out)
    }

    /// Starts each track writing to `mux`.
    pub fn start(&mut self, mux: &SyncSender<MuxMsg>) {
        for go in self.go.drain(..) {
            let _ = go.send(mux.clone());
        }
    }

    /// Waits for every track.
    pub fn join(self) -> Result<()> {
        self.threads.into_iter().try_for_each(|t| t.join().map_err(|_| Error::Stopped("an audio track"))?)
    }
}

/// The audio tracks of `path`, if the crate's demuxer reads it and decodes
/// every one.
pub(super) fn audio_tracks(path: &Path) -> Result<Vec<Track>> {
    let tracks: Vec<Track> =
        open_demuxer(path)?.tracks().iter().filter(|t| matches!(t.kind, TrackKind::Audio { .. })).cloned().collect();
    for track in &tracks {
        AudioDecoder::for_track(track, Some((SAMPLE_RATE, CHANNELS as u16)))?;
    }
    Ok(tracks)
}

/// The time of the first video frame shown of `path`, on its packets' clock.
#[cfg(windows)]
pub(super) fn video_origin(path: &Path) -> Result<i64> {
    let demuxer = open_demuxer(path)?;
    let video = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Video { .. }));
    let video = video.ok_or(Error::Unsupported("the file has no video".into()))?.id;
    crate::demuxer::first_shown(path, video)
}

/// Whether `track` is copied for `codec`: AAC-LC to AAC.
pub(super) fn copies_as(track: &Track, codec: AudioCodec) -> bool {
    let TrackKind::Audio { codec: source, sample_rate, channels } = track.kind else { return false };
    // AudioSpecificConfig: the object type in the top five bits, 2 for LC.
    let lc = track.config.first().is_some_and(|b| b >> 3 == 2);
    codec == AudioCodec::Aac && source == AudioCodec::Aac && lc && sample_rate > 0 && channels > 0
}

/// What an audio track's thread does once the writer runs.
enum Job {
    /// Copies the packets from the one at this time on the packets' clock,
    /// placed this far into the cut.
    Copy(i64, i64),
    Encode(SoundOut),
}

/// One audio track's part of the export.
pub(super) struct Cut {
    pub path: PathBuf,
    pub track: Track,
    /// The packets' time of the video's first frame.
    pub origin: i64,
    /// 100 ns from the first frame.
    pub range: (i64, i64),
}

impl Cut {
    /// The file opened at a second before the cut, or at its start.
    fn open(&self) -> Result<Demuxer<std::io::BufReader<std::fs::File>>> {
        let mut demuxer = open_demuxer(&self.path)?;
        if self.range.0 > 0 {
            // Decoders time their first output after a seek loosely: start a
            // second early, so that happens before the cut.
            match demuxer.seek((self.range.0 + self.origin - HNS_PER_SEC).max(self.origin)) {
                Ok(_) => {}
                // Read from the start instead.
                Err(Error::Unsupported(_)) => demuxer = open_demuxer(&self.path)?,
                Err(err) => return Err(err),
            }
        }
        Ok(demuxer)
    }

    /// Decodes the part of the track inside the cut as 48 kHz stereo, with
    /// silence for gaps, as one sample count from the cut's start.
    pub fn read(&self, mut each: impl FnMut(&[f32]) -> Result<()>) -> Result<()> {
        let channels = CHANNELS as usize;
        let mut demuxer = self.open()?;
        let mut decoder = AudioDecoder::for_track(&self.track, Some((SAMPLE_RATE, CHANNELS as u16)))?;
        let to_frames = |t: i64| (t as i128 * SAMPLE_RATE as i128 / HNS_PER_SEC as i128) as i64;
        let (first, last) = (to_frames(self.range.0), to_frames(self.range.1));
        let mut written = 0i64;
        let silence = vec![0f32; 4096 * channels];
        loop {
            let packet = demuxer.read()?;
            match &packet {
                Some(packet) if packet.track == self.track.id => {
                    decoder.set_audio_end(demuxer.tracks().iter().find(|t| t.id == self.track.id).and_then(|t| t.audio_end));
                    decoder.decode(&packet.data, packet.pts)?
                }
                Some(_) => continue,
                None => decoder.flush()?,
            }
            while let Some(decoded) = decoder.receive() {
                let at = to_frames(decoded.time - self.origin);
                if at >= last {
                    return Ok(());
                }
                // A gap in the source, or audio that starts after the cut: silence keeps the sync.
                let expected = first + written;
                if at > expected + 32 {
                    let mut gap = (at.min(last) - expected) as usize;
                    written += gap as i64;
                    while gap > 0 {
                        let piece = gap.min(4096);
                        each(&silence[..piece * channels])?;
                        gap -= piece;
                    }
                }
                let count = decoded.samples.len() as i64 / channels as i64;
                // The part inside the cut, on the output's own sample count so it has no gaps.
                let skip = (first + written - at).clamp(0, count);
                let take = (last - at).clamp(0, count);
                if take <= skip {
                    continue;
                }
                each(&decoded.samples[skip as usize * channels..take as usize * channels])?;
                written += take - skip;
            }
            if packet.is_none() {
                return Ok(());
            }
        }
    }

    /// Decodes, cuts and encodes the track, first measuring it if it is to
    /// be brought to a loudness.
    fn encode(&self, mut encoder: SoundOut, loudness: Option<f64>, index: usize, mux: &SyncSender<MuxMsg>) -> Result<()> {
        let mut limiter = None;
        if let Some(target) = loudness {
            let mut meter = LoudnessMeter::new(SAMPLE_RATE, CHANNELS);
            self.read(|samples| {
                meter.push(samples);
                Ok(())
            })?;
            if let Some(measured) = meter.integrated() {
                let gain = 10f64.powf(((target - measured).min(30.0)) / 20.0) as f32;
                limiter = Some(Limiter::new(SAMPLE_RATE, CHANNELS, gain, 10f32.powf(-1.0 / 20.0)));
            }
        }
        let mut packets = Vec::new();
        let mut limited = Vec::new();
        let send = |packets: &mut Vec<Packet>| -> Result<()> {
            for packet in packets.drain(..) {
                mux.send(MuxMsg::Audio(index, packet)).map_err(|_| Error::Stopped("the file writer"))?;
            }
            Ok(())
        };
        self.read(|samples| {
            match &mut limiter {
                Some(limiter) => {
                    limited.clear();
                    limiter.push(samples, &mut limited);
                    encoder.encode(&limited, &mut packets)?;
                }
                None => encoder.encode(samples, &mut packets)?,
            }
            send(&mut packets)
        })?;
        if let Some(limiter) = &mut limiter {
            limited.clear();
            limiter.finish(&mut limited);
            encoder.encode(&limited, &mut packets)?;
        }
        encoder.finish(&mut packets)?;
        send(&mut packets)
    }

    /// How a copied track is described, the time of its first packet (the
    /// one before the packet the cut starts in, so the decoder has the
    /// overlap it needs; an edit list hides what comes before the cut), and
    /// how far into the cut that packet plays, for audio that starts late.
    fn copy_start(&self) -> Result<(AudioTrack, i64, i64)> {
        let TrackKind::Audio { sample_rate, channels, .. } = self.track.kind else {
            return Err(Error::Unsupported("not an audio track".into()));
        };
        let frame = 1024;
        let frame_hns = frame as i64 * HNS_PER_SEC / sample_rate as i64;
        let mut demuxer = self.open()?;
        let first = loop {
            let Some(packet) = demuxer.read()? else {
                return Err(Error::Unsupported("the audio track has nothing in the range".into()));
            };
            if packet.track != self.track.id {
                continue;
            }
            let time = packet.pts - self.origin;
            if time >= self.range.1 {
                return Err(Error::Unsupported("the audio track has nothing in the range".into()));
            }
            if time + frame_hns > self.range.0 - frame_hns {
                break packet;
            }
        };
        let skipped = self.range.0 - (first.pts - self.origin);
        let described = AudioTrack {
            name: String::new(),
            codec: AudioCodec::Aac,
            frame,
            sample_rate,
            channels: channels as u32,
            bitrate: 0,
            config: self.track.config.clone(),
            delay: (skipped.max(0) as i128 * sample_rate as i128 / HNS_PER_SEC as i128) as u32,
        };
        Ok((described, first.pts, (-skipped).max(0)))
    }

    /// Copies the track's packets from the one at `base` to the end of the
    /// cut, timed from it, plus `lead`.
    fn copy(&self, base: i64, lead: i64, index: usize, mux: &SyncSender<MuxMsg>) -> Result<()> {
        let mut demuxer = self.open()?;
        // Back to where `copy_start` stopped.
        while let Some(packet) = demuxer.read()? {
            if packet.track == self.track.id && packet.pts >= base {
                if packet.pts - self.origin >= self.range.1 {
                    break;
                }
                let pts = packet.pts - base + lead;
                let packet = Packet { pts, dts: pts, key: true, data: packet.data };
                mux.send(MuxMsg::Audio(index, packet)).map_err(|_| Error::Stopped("the file writer"))?;
            }
        }
        Ok(())
    }
}
