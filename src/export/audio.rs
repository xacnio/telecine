//! The audio of an export on every system: each track read with the crate's
//! demuxer and decoder, cut, retimed, mixed, faded, brought to a loudness
//! and encoded, or copied, on a thread of its own.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::thread::JoinHandle;

use super::sound::SoundOut;
use super::stretch::Stretch;
use crate::clock::HNS_PER_SEC;
use crate::codec::AudioCodec;
use crate::error::{Error, Result};
use crate::loudness::{Limiter, LoudnessMeter};
use crate::mux::{AudioTrack, MuxMsg, Packet};
use crate::demuxer::open_demuxer;
use crate::{AudioDecoder, Demuxer, Track, TrackKind};

/// The sound of an export unless asked otherwise: 48 kHz stereo.
pub(super) const SAMPLE_RATE: u32 = 48_000;
pub(super) const CHANNELS: u16 = 2;

/// Why a reader stops when nothing more is wanted of it.
const ENOUGH: &str = "the audio (enough read)";

/// The audio tracks of an export, started.
pub(super) struct Tracks {
    /// How the file describes each.
    pub described: Vec<AudioTrack>,
    threads: Vec<JoinHandle<Result<()>>>,
    go: Vec<Sender<SyncSender<MuxMsg>>>,
}

/// What an export does with its audio.
#[derive(Clone, Debug)]
pub(super) struct Settings {
    pub codec: AudioCodec,
    pub kbps: u32,
    pub loudness: Option<f64>,
    /// The peak level to bring the sound to, dBFS.
    pub normalize: Option<f64>,
    /// Gain after the loudness or the peak level, as a factor.
    pub volume: f32,
    pub rate: Option<u32>,
    pub channels: Option<u16>,
    pub speed: f64,
    /// Seconds of fade at the start and at the end.
    pub fades: (f64, f64),
    /// Every track into one.
    pub mix: bool,
    /// The source's tracks backwards.
    pub reverse: bool,
    /// Times the source's tracks play through the range.
    pub loops: u32,
}

impl Settings {
    /// The rate and channels of the encoded tracks.
    pub fn format(&self) -> (u32, u16) {
        (self.rate.unwrap_or(SAMPLE_RATE), self.channels.unwrap_or(CHANNELS))
    }

    /// Whether anything changes the sound, so no track can be copied.
    fn changes_sound(&self) -> bool {
        self.measures()
            || self.volume != 1.0
            || self.speed != 1.0
            || self.fades != (0.0, 0.0)
            || self.reverse
            || self.loops > 1
    }

    /// Whether the sound is read once first, to measure it.
    pub fn measures(&self) -> bool {
        self.loudness.is_some() || self.normalize.is_some()
    }

    /// Whether `track` is copied: AAC-LC to AAC, with nothing changing its sound.
    pub fn copies(&self, track: &Track) -> bool {
        let TrackKind::Audio { sample_rate, channels, .. } = track.kind else { return false };
        !self.changes_sound()
            && copies_as(track, self.codec)
            && self.rate.is_none_or(|r| r == sample_rate)
            && self.channels.is_none_or(|c| c == channels)
    }
}

/// One stream of sound an output track is made of.
#[derive(Clone)]
pub(crate) struct Input {
    pub path: PathBuf,
    pub track: Track,
    /// The packets' time of the output's start before `range`: the video's
    /// first frame for the source.
    pub origin: i64,
    /// The part read, 100 ns from `origin`.
    pub range: (i64, i64),
    /// Played at the export's speed: the source's tracks, not an added file.
    pub retimed: bool,
}

/// An output track: its name and what it is made of, one input or several
/// mixed.
pub(super) struct Planned {
    pub name: String,
    pub inputs: Vec<Input>,
}

/// The source's audio tracks `tracks` asks for, all by default, as inputs.
pub(super) fn source_inputs(
    source: &Path,
    tracks: Option<&[usize]>,
    names: &[Option<String>],
    origin: i64,
    range: (i64, i64),
) -> Result<Vec<Planned>> {
    let all = audio_tracks(source)?;
    let picked: Vec<usize> = match tracks {
        Some(tracks) => tracks.to_vec(),
        None => (0..all.len()).collect(),
    };
    picked
        .into_iter()
        .map(|index| {
            let track = all.get(index).cloned().ok_or_else(|| {
                Error::Unsupported(format!("no audio track {}: the source has {}", index + 1, all.len()))
            })?;
            let name = names.get(index).cloned().flatten().unwrap_or_else(|| format!("Track {}", index + 1));
            let input = Input { path: source.to_path_buf(), track, origin, range, retimed: true };
            Ok(Planned { name, inputs: vec![input] })
        })
        .collect()
}

/// The first audio track of `path` as an input that starts `offset` (100 ns)
/// into an output `length` long, or that far into the file if negative.
pub(super) fn added_input(path: &Path, offset: i64, length: i64) -> Result<Planned> {
    let mut demuxer = open_demuxer(path)?;
    let track = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Audio { .. })).cloned();
    let track = track.ok_or_else(|| Error::Unsupported(format!("{} has no audio", path.display())))?;
    AudioDecoder::for_track(&track, Some((SAMPLE_RATE, CHANNELS)))?;
    // Times count from its first packet.
    let origin = loop {
        match demuxer.read()? {
            Some(packet) if packet.track == track.id => break packet.pts,
            Some(_) => {}
            None => break 0,
        }
    };
    let name = path.file_stem().map_or_else(|| "Added".to_string(), |s| s.to_string_lossy().into_owned());
    let input = Input { path: path.to_path_buf(), track, origin, range: (-offset, length - offset), retimed: false };
    Ok(Planned { name, inputs: vec![input] })
}

/// `planned` as one track when the settings mix.
pub(super) fn mixed(planned: Vec<Planned>, settings: &Settings) -> Vec<Planned> {
    if !settings.mix || planned.len() < 2 {
        return planned;
    }
    vec![Planned { name: "Mix".into(), inputs: planned.into_iter().flat_map(|p| p.inputs).collect() }]
}

impl Tracks {
    /// Opens every track of `planned`, encoders first, as the file header
    /// describes them. `length` is the output's, 100 ns.
    pub fn open(planned: Vec<Planned>, settings: &Settings, length: i64) -> Result<Self> {
        let mut out = Self { described: Vec::new(), threads: Vec::new(), go: Vec::new() };
        for (index, Planned { name, inputs }) in planned.into_iter().enumerate() {
            let copy = matches!(&inputs[..], [input] if input.retimed && settings.copies(&input.track));
            let (go, go_rx) = mpsc::channel::<SyncSender<MuxMsg>>();
            out.go.push(go);
            let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<AudioTrack>>(1);
            let settings = settings.clone();
            out.threads.push(std::thread::spawn(move || -> Result<()> {
                #[cfg(windows)]
                crate::mf::com_thread()?;
                let (rate, channels) = settings.format();
                let job = if copy {
                    inputs[0].copy_start().map(|(described, first, lead)| (described, Job::Copy(first, lead)))
                } else {
                    SoundOut::new(settings.codec, rate, channels as u32, settings.kbps)
                        .map(|encoder| (encoder.track(&name), Job::Encode(encoder)))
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
                    Job::Copy(first, lead) => inputs[0].copy(first, lead, index, &mux),
                    Job::Encode(encoder) => encode(&inputs, encoder, &settings, length, index, &mux),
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
pub(crate) fn audio_tracks(path: &Path) -> Result<Vec<Track>> {
    let tracks: Vec<Track> =
        open_demuxer(path)?.tracks().iter().filter(|t| matches!(t.kind, TrackKind::Audio { .. })).cloned().collect();
    for track in &tracks {
        AudioDecoder::for_track(track, Some((SAMPLE_RATE, CHANNELS)))?;
    }
    Ok(tracks)
}

/// The time of the first video frame shown of `path`, on its packets' clock.
pub(crate) fn video_origin(path: &Path) -> Result<i64> {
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

/// Frames of `length` (100 ns) at `rate`.
pub(super) fn frames(length: i64, rate: u32) -> usize {
    (length.max(0) as i128 * rate as i128 / HNS_PER_SEC as i128) as usize
}

/// Reads, retimes, mixes, fades and encodes a track made of `inputs`, first
/// measuring it if it is to be brought to a loudness or a peak level.
fn encode(
    inputs: &[Input],
    mut encoder: SoundOut,
    settings: &Settings,
    length: i64,
    index: usize,
    mux: &SyncSender<MuxMsg>,
) -> Result<()> {
    let (rate, channels) = settings.format();
    let total = frames(length, rate);
    let mut measured = None;
    if settings.measures() {
        let mut meter = LoudnessMeter::new(rate, channels as u32);
        sound(inputs, settings, total, |samples| {
            meter.push(samples);
            Ok(())
        })?;
        measured = Some(Measured::of(&meter));
    }
    let mut post = Post::new(settings, total, measured, inputs.len() > 1);
    let mut packets = Vec::new();
    let mut processed = Vec::new();
    let send = |packets: &mut Vec<Packet>| -> Result<()> {
        for packet in packets.drain(..) {
            mux.send(MuxMsg::Audio(index, packet)).map_err(|_| Error::Stopped("the file writer"))?;
        }
        Ok(())
    };
    sound(inputs, settings, total, |samples| {
        processed.clear();
        post.push(samples, &mut processed);
        encoder.encode(&processed, &mut packets)?;
        send(&mut packets)
    })?;
    processed.clear();
    post.finish(&mut processed);
    encoder.encode(&processed, &mut packets)?;
    encoder.finish(&mut packets)?;
    encoder.send_last(index, &mut packets, mux)
}

/// The sound of `inputs` on the output's clock, added up, at most `total`
/// frames.
fn sound(
    inputs: &[Input],
    settings: &Settings,
    total: usize,
    mut each: impl FnMut(&[f32]) -> Result<()>,
) -> Result<()> {
    let format = settings.format();
    let channels = format.1 as usize;
    let mut left = total;
    // Whether more is wanted after these.
    let mut give = |samples: &[f32]| -> Result<bool> {
        let count = (samples.len() / channels).min(left);
        if count > 0 {
            each(&samples[..count * channels])?;
        }
        left -= count;
        Ok(left > 0)
    };
    if let [input] = inputs {
        let mut timed = Timed::new(input.retimed, settings);
        let mut out = Vec::new();
        let read = input.played(settings, |samples| {
            out.clear();
            timed.push(samples, &mut out);
            if give(&out)? { Ok(()) } else { Err(Error::Stopped(ENOUGH)) }
        });
        return match read {
            Err(Error::Stopped(why)) if why == ENOUGH => Ok(()),
            Err(err) => Err(err),
            Ok(()) => {
                out.clear();
                timed.finish(&mut out);
                give(&out).map(|_| ())
            }
        };
    }
    // Several: each read on a thread of its own, added up here.
    std::thread::scope(|scope| {
        let mut feeds = Vec::new();
        let mut readers = Vec::new();
        for input in inputs {
            let (tx, rx) = mpsc::sync_channel::<Vec<f32>>(4);
            feeds.push(Feed { rx, held: Vec::new(), live: true });
            readers.push(scope.spawn(move || -> Result<()> {
                #[cfg(windows)]
                crate::mf::com_thread()?;
                let mut timed = Timed::new(input.retimed, settings);
                let send = |out: &mut Vec<f32>| match out.is_empty() {
                    true => Ok(()),
                    false => tx.send(std::mem::take(out)).map_err(|_| Error::Stopped(ENOUGH)),
                };
                let mut out = Vec::new();
                input.played(settings, |samples| {
                    timed.push(samples, &mut out);
                    send(&mut out)
                })?;
                timed.finish(&mut out);
                send(&mut out)
            }));
        }
        let mixed = mix(&mut feeds, &mut give);
        drop(feeds);
        let mut result = mixed;
        for reader in readers {
            match reader.join() {
                Ok(Ok(())) => {}
                Ok(Err(Error::Stopped(why))) if why == ENOUGH => {}
                Ok(Err(err)) => result = result.and(Err(err)),
                Err(_) => result = result.and(Err(Error::Stopped("an audio track"))),
            }
        }
        result
    })
}

/// One input of a mix: what it sent and hasn't been added yet.
struct Feed {
    rx: mpsc::Receiver<Vec<f32>>,
    held: Vec<f32>,
    live: bool,
}

/// Adds up the feeds as far as every live one has come, until all end or
/// `give` wants no more. Ended ones add silence.
fn mix(feeds: &mut [Feed], give: &mut impl FnMut(&[f32]) -> Result<bool>) -> Result<()> {
    let mut mixed = Vec::new();
    loop {
        for feed in feeds.iter_mut() {
            while feed.live && feed.held.is_empty() {
                match feed.rx.recv() {
                    Ok(chunk) => feed.held = chunk,
                    Err(_) => feed.live = false,
                }
            }
        }
        let count = match feeds.iter().filter(|f| f.live).map(|f| f.held.len()).min() {
            Some(count) => count,
            None => feeds.iter().map(|f| f.held.len()).max().unwrap_or(0),
        };
        if count == 0 {
            return Ok(());
        }
        mixed.clear();
        mixed.resize(count, 0.0);
        for feed in feeds.iter_mut() {
            let take = feed.held.len().min(count);
            for (m, s) in mixed.iter_mut().zip(feed.held.drain(..take)) {
                *m += s;
            }
        }
        if !give(&mixed)? {
            return Ok(());
        }
    }
}

/// An input's sound on the output's clock: played at the export's speed if
/// it is retimed.
pub(super) struct Timed {
    stretch: Option<Stretch>,
}

impl Timed {
    pub fn new(retimed: bool, settings: &Settings) -> Self {
        let (rate, channels) = settings.format();
        let stretch = (retimed && settings.speed != 1.0).then(|| Stretch::new(rate, channels, settings.speed));
        Self { stretch }
    }

    pub fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) {
        match &mut self.stretch {
            Some(stretch) => stretch.process(samples, out),
            None => out.extend_from_slice(samples),
        }
    }

    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if let Some(stretch) = &mut self.stretch {
            stretch.finish(out);
        }
    }
}

/// What a first reading of a track found.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Measured {
    /// Integrated loudness, LUFS; `None` for silence or under 400 ms.
    pub loudness: Option<f64>,
    /// The largest sample, full scale at 1.
    pub peak: f32,
}

impl Measured {
    pub fn of(meter: &LoudnessMeter) -> Self {
        Self { loudness: meter.integrated(), peak: meter.peak() }
    }
}

/// Most gain a loudness or a peak level adds, dB.
const MAX_GAIN_DB: f64 = 30.0;

/// What comes after the mix, in this order: the fades, the level (the
/// loudness's gain, or else the peak level's), the volume, and a limiter
/// wherever the sound could go past full scale.
pub(super) struct Post {
    channels: usize,
    /// Frames in all, and of each fade.
    total: usize,
    fade_in: usize,
    fade_out: usize,
    at: usize,
    gain: f32,
    limiter: Option<Limiter>,
    faded: Vec<f32>,
}

impl Post {
    /// For `total` frames. `measured` is what the first reading found, when
    /// the settings ask for one; `mixed` says several inputs are added up,
    /// which can go past full scale.
    pub fn new(settings: &Settings, total: usize, measured: Option<Measured>, mixed: bool) -> Self {
        let (rate, channels) = settings.format();
        let seconds = |s: f64| (s.max(0.0) * rate as f64).round() as usize;
        let volume = settings.volume.max(0.0);
        let amplitude = |db: f64| 10f64.powf(db / 20.0) as f32;
        let measured = measured.unwrap_or_default();
        let (gain, ceiling) = match (settings.loudness, measured.loudness, settings.normalize) {
            // The loudness's limiter keeps peaks under -1 dBFS, or the peak
            // level when one is given too; the volume scales that ceiling,
            // up to full scale.
            (Some(target), Some(loudness), peak) => {
                let gain = amplitude((target - loudness).min(MAX_GAIN_DB));
                (gain * volume, Some((amplitude(peak.unwrap_or(-1.0)) * volume).min(1.0)))
            }
            // The peak measured is the sum's, so only a volume above 1 can
            // take it past full scale.
            (_, _, Some(level)) if measured.peak > 0.0 => {
                let gain = (amplitude(level) / measured.peak).min(amplitude(MAX_GAIN_DB)) * volume;
                (gain, (measured.peak * gain > 1.0).then_some(1.0))
            }
            _ => (volume, (volume > 1.0 || mixed).then_some(1.0)),
        };
        Self {
            channels: channels as usize,
            total,
            fade_in: seconds(settings.fades.0),
            fade_out: seconds(settings.fades.1),
            at: 0,
            gain,
            limiter: ceiling.map(|ceiling| Limiter::new(rate, channels as u32, gain, ceiling)),
            faded: Vec::new(),
        }
    }

    /// Takes interleaved samples and appends what is ready to `out`.
    pub fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) {
        self.faded.clear();
        for frame in samples.chunks_exact(self.channels) {
            let level = fade(self.at, self.total, self.fade_in, self.fade_out);
            self.faded.extend(frame.iter().map(|s| s * level));
            self.at += 1;
        }
        match &mut self.limiter {
            Some(limiter) => limiter.push(&self.faded, out),
            None => out.extend(self.faded.iter().map(|s| s * self.gain)),
        }
    }

    /// Lets the last frames out.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if let Some(limiter) = &mut self.limiter {
            limiter.finish(out);
        }
    }
}

/// The level of frame `at` of `total` with linear fades of `fade_in` and
/// `fade_out` frames: 0 on the first and the last frame.
fn fade(at: usize, total: usize, fade_in: usize, fade_out: usize) -> f32 {
    let mut level = 1.0f32;
    if at < fade_in {
        level = at as f32 / fade_in as f32;
    }
    let before_end = total.saturating_sub(at + 1);
    if before_end < fade_out {
        level = level.min(before_end as f32 / fade_out as f32);
    }
    level
}

/// Sound read by `read` as the export plays it: backwards if it is
/// reversed, and `settings.loops` times, each read made `frames` long.
pub(super) fn played(
    settings: &Settings,
    frames: usize,
    mut read: impl FnMut(&mut dyn FnMut(&[f32]) -> Result<()>) -> Result<()>,
    mut each: impl FnMut(&[f32]) -> Result<()>,
) -> Result<()> {
    let channels = settings.format().1 as usize;
    let silence = vec![0f32; 4096 * channels];
    let pad = |mut count: usize, each: &mut dyn FnMut(&[f32]) -> Result<()>| -> Result<()> {
        while count > 0 {
            let piece = count.min(4096);
            each(&silence[..piece * channels])?;
            count -= piece;
        }
        Ok(())
    };
    if settings.reverse {
        let mut all = Vec::new();
        read(&mut |samples| {
            all.extend_from_slice(samples);
            Ok(())
        })?;
        all.truncate(frames * channels);
        let backwards: Vec<f32> = all.chunks(channels).rev().flatten().copied().collect();
        for _ in 0..settings.loops.max(1) {
            pad(frames - all.len() / channels, &mut each)?;
            for piece in backwards.chunks(4096 * channels) {
                each(piece)?;
            }
        }
        return Ok(());
    }
    for _ in 0..settings.loops.max(1) {
        let mut given = 0;
        read(&mut |samples| {
            let count = (samples.len() / channels).min(frames - given);
            given += count;
            if count > 0 { each(&samples[..count * channels]) } else { Ok(()) }
        })?;
        pad(frames - given, &mut each)?;
    }
    Ok(())
}

impl Input {
    /// The track as the export plays it at `settings`' format: the source's
    /// backwards or repeated when asked.
    fn played(&self, settings: &Settings, each: impl FnMut(&[f32]) -> Result<()>) -> Result<()> {
        let format = settings.format();
        if !self.retimed || (!settings.reverse && settings.loops <= 1) {
            return self.read(format, each);
        }
        let to_frames = |t: i64| (t as i128 * format.0 as i128 / HNS_PER_SEC as i128) as i64;
        let frames = (to_frames(self.range.1) - to_frames(self.range.0)).max(0) as usize;
        played(settings, frames, |f| self.read(format, f), each)
    }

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

    /// Decodes the part of the track inside the cut at `(rate, channels)`,
    /// with silence for gaps, as one sample count from the cut's start.
    pub fn read(&self, (rate, channels): (u32, u16), mut each: impl FnMut(&[f32]) -> Result<()>) -> Result<()> {
        let mut demuxer = self.open()?;
        let mut decoder = AudioDecoder::for_track(&self.track, Some((rate, channels)))?;
        let channels = channels as usize;
        let to_frames = |t: i64| (t as i128 * rate as i128 / HNS_PER_SEC as i128) as i64;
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
    /// cut, timed from it, plus `lead`. What the last reaches past the cut,
    /// or past where the sound ends, is padding the file hides.
    fn copy(&self, base: i64, lead: i64, index: usize, mux: &SyncSender<MuxMsg>) -> Result<()> {
        let TrackKind::Audio { sample_rate, .. } = self.track.kind else { return Ok(()) };
        let mut demuxer = self.open()?;
        // Back to where `copy_start` stopped.
        while let Some(packet) = demuxer.read()? {
            if packet.track == self.track.id && packet.pts >= base {
                let time = packet.pts - self.origin;
                if time >= self.range.1 {
                    break;
                }
                let end = demuxer.tracks().iter().find(|t| t.id == self.track.id).and_then(|t| t.audio_end);
                let stop = end.map_or(self.range.1, |end| self.range.1.min(end - self.origin));
                let padding = crate::packet_recorder::padding(time, 1024, sample_rate, Some(stop));
                let pts = packet.pts - base + lead;
                let packet = Packet { pts, dts: pts, key: true, data: packet.data };
                let message = match padding {
                    0 => MuxMsg::Audio(index, packet),
                    _ => MuxMsg::AudioSized(index, packet, 1024, padding),
                };
                mux.send(message).map_err(|_| Error::Stopped("the file writer"))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> Settings {
        Settings {
            codec: AudioCodec::Aac,
            kbps: 192,
            loudness: None,
            normalize: None,
            volume: 1.0,
            rate: None,
            channels: Some(1),
            speed: 1.0,
            fades: (0.0, 0.0),
            mix: false,
            reverse: false,
            loops: 1,
        }
    }

    fn run(post: &mut Post, input: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        for chunk in input.chunks(999) {
            post.push(chunk, &mut out);
        }
        post.finish(&mut out);
        out
    }

    #[test]
    fn fades_from_and_to_silence() {
        let settings = Settings { fades: (0.5, 1.0), ..settings() };
        let mut post = Post::new(&settings, 96_000, None, false);
        let out = run(&mut post, &vec![0.5; 96_000]);
        assert_eq!(out.len(), 96_000);
        assert_eq!(out[0], 0.0);
        assert_eq!(*out.last().unwrap(), 0.0);
        assert!((out[12_000] - 0.25).abs() < 1e-4, "{}", out[12_000]);
        assert_eq!(out[30_000], 0.5);
        assert!((out[96_000 - 24_001] - 0.25).abs() < 1e-4, "{}", out[96_000 - 24_001]);
    }

    #[test]
    fn volume_turns_down_and_keeps_peaks_under_full_scale_when_up() {
        let tone: Vec<f32> = (0..48_000).map(|n| 0.8 * (n as f32 * 0.05).sin()).collect();
        let half = Settings { volume: 0.5, ..settings() };
        let out = run(&mut Post::new(&half, 48_000, None, false), &tone);
        assert!(out.iter().zip(&tone).all(|(o, t)| (o - t * 0.5).abs() < 1e-6));
        let loud = Settings { volume: 4.0, ..settings() };
        let out = run(&mut Post::new(&loud, 48_000, None, false), &tone);
        assert_eq!(out.len(), tone.len());
        let peak = out.iter().fold(0f32, |m, s| m.max(s.abs()));
        assert!(peak <= 1.0 + 1e-6 && peak > 0.95, "{peak}");
    }

    #[test]
    fn volume_comes_after_the_loudness() {
        // -20 LUFS measured, -14 asked: 6 dB up, then 6 dB down again.
        let tone: Vec<f32> = (0..48_000).map(|n| 0.1 * (n as f32 * 0.05).sin()).collect();
        let settings = Settings { volume: 10f32.powf(-6.0 / 20.0), loudness: Some(-14.0), ..settings() };
        let measured = Measured { loudness: Some(-20.0), peak: 0.1 };
        let out = run(&mut Post::new(&settings, 48_000, Some(measured), false), &tone);
        assert!(out.iter().zip(&tone).skip(1000).all(|(o, t)| (o - t).abs() < 1e-4));
    }

    #[test]
    fn normalize_brings_the_peak_to_its_level_before_the_volume() {
        let tone: Vec<f32> = (0..48_000).map(|n| 0.1 * (n as f32 * 0.05).sin()).collect();
        let mut meter = LoudnessMeter::new(48_000, 1);
        meter.push(&tone);
        let measured = Some(Measured::of(&meter));
        let peak = |out: &[f32]| out.iter().fold(0f32, |m, s| m.max(s.abs()));
        let plain = Settings { normalize: Some(-1.0), ..settings() };
        let out = run(&mut Post::new(&plain, 48_000, measured, true), &tone);
        assert!((peak(&out) - 10f32.powf(-1.0 / 20.0)).abs() < 1e-5, "{}", peak(&out));
        assert!(out.iter().zip(&tone).all(|(o, t)| (o * meter.peak() - t * peak(&out)).abs() < 1e-6));
        // 6 dB down after it.
        let down = Settings { normalize: Some(-1.0), volume: 0.5, ..settings() };
        let out = run(&mut Post::new(&down, 48_000, measured, false), &tone);
        assert!((peak(&out) - 0.5 * 10f32.powf(-1.0 / 20.0)).abs() < 1e-5, "{}", peak(&out));
        // With a loudness, the peak level is the limiter's ceiling.
        let loud = Settings { normalize: Some(-6.0), loudness: Some(0.0), ..settings() };
        let out = run(&mut Post::new(&loud, 48_000, measured, false), &tone);
        assert!(peak(&out) <= 10f32.powf(-6.0 / 20.0) + 1e-4 && peak(&out) > 0.45, "{}", peak(&out));
    }

    #[test]
    fn plays_backwards_and_again() {
        let read = |each: &mut dyn FnMut(&[f32]) -> Result<()>| {
            each(&[1.0, 2.0, 3.0])?;
            each(&[4.0])
        };
        let run = |settings: &Settings, frames: usize| {
            let mut out = Vec::new();
            played(settings, frames, read, |s| {
                out.extend_from_slice(s);
                Ok(())
            })
            .unwrap();
            out
        };
        let twice = Settings { loops: 2, ..settings() };
        assert_eq!(run(&twice, 4), [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]);
        // Short reads are made up with silence, long ones cut.
        assert_eq!(run(&twice, 5), [1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0]);
        assert_eq!(run(&twice, 3), [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
        let back = Settings { reverse: true, ..settings() };
        assert_eq!(run(&back, 4), [4.0, 3.0, 2.0, 1.0]);
        let stereo = Settings { reverse: true, loops: 2, channels: Some(2), ..settings() };
        assert_eq!(run(&stereo, 2), [3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0]);
    }

    fn feed(chunks: Vec<Vec<f32>>) -> Feed {
        let (tx, rx) = mpsc::sync_channel(chunks.len() + 1);
        for chunk in chunks {
            tx.send(chunk).unwrap();
        }
        Feed { rx, held: Vec::new(), live: true }
    }

    #[test]
    fn mixes_feeds_of_any_chunking_and_length() {
        let mut feeds =
            vec![feed(vec![vec![1.0; 3], vec![1.0; 5]]), feed(vec![vec![0.5; 2], vec![0.5; 2], vec![0.5; 7]])];
        let mut out = Vec::new();
        mix(&mut feeds, &mut |s: &[f32]| {
            out.extend_from_slice(s);
            Ok(true)
        })
        .unwrap();
        assert_eq!(out, [vec![1.5; 8], vec![0.5; 3]].concat());
    }
}
