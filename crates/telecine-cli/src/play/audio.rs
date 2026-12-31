//! The sound: decoded to 48 kHz stereo and fed to the default output. Where
//! it is drives the clock the picture follows.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use telecine::AudioDecoder;

use super::{Packets, Shared, SoundOut};
use crate::{Result, HNS};

pub const RATE: i64 = 48_000;
/// A gap in the stream's times wider than this starts the timeline afresh.
const JUMP: i64 = HNS / 25;
/// Less than this queued while playing counts as running dry: 5 ms.
pub const DRY: u32 = (RATE / 200) as u32;

pub fn run<O: SoundOut>(mut demuxer: Packets, shared: &Shared) -> Result<()> {
    let mut output = O::open()?;
    let mut choice = shared.audio_choice.load(Ordering::SeqCst);
    let mut track = shared.audio_tracks[choice].clone();
    let mut decoder = AudioDecoder::for_track(&track, Some((RATE as u32, 2)))?;
    let mut speed = shared.clock.speed() as i64;
    let mut stretch = Stretch::new(speed);
    // Decoded stereo samples. The first is `consumed` frames after `anchor`.
    let mut queue: VecDeque<f32> = VecDeque::new();
    let (mut anchor, mut consumed) = (0i64, 0i64);
    // The time just after the last frame given to the device.
    let mut written: Option<i64> = None;
    let mut generation = 0;
    let mut skip_before: Option<i64> = None;
    let (mut flushed, mut ended) = (false, false);
    // Since when the sound waits for the first picture.
    let mut waiting = Instant::now();
    let mut dry = false;

    loop {
        if shared.quit.load(Ordering::SeqCst) {
            return output.stop();
        }
        if shared.generation.load(Ordering::SeqCst) != generation {
            generation = shared.generation.load(Ordering::SeqCst);
            let target = shared.target.load(Ordering::SeqCst);
            demuxer.seek(target)?;
            if shared.audio_choice.load(Ordering::SeqCst) != choice {
                choice = shared.audio_choice.load(Ordering::SeqCst);
                track = shared.audio_tracks[choice].clone();
                decoder = AudioDecoder::for_track(&track, Some((RATE as u32, 2)))?;
            } else {
                decoder.reset();
            }
            speed = shared.clock.speed() as i64;
            stretch = Stretch::new(speed);
            output.reset()?;
            queue.clear();
            (written, skip_before, flushed, ended) = (None, Some(target), false, false);
            waiting = Instant::now();
        }
        let padding = output.queued()?;
        let drained = ended && queue.is_empty() && padding == 0;
        if drained {
            // The clock runs on by itself to the end of the picture.
            shared.audio_done.store(true, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(20));
            continue;
        }
        let paused = shared.paused.load(Ordering::SeqCst);
        if paused {
            output.stop()?;
            std::thread::sleep(Duration::from_millis(10));
            continue;
        }
        let now_dry = output.running() && !ended && output.dry(padding);
        if now_dry && !dry {
            shared.underruns.fetch_add(1, Ordering::Relaxed);
        }
        dry = now_dry;
        let free = output.size().saturating_sub(padding);
        // Decode until there's enough to fill the device's buffer.
        while (queue.len() / 2) < free as usize && !ended {
            match demuxer.read(shared)? {
                Some(packet) if packet.track == track.id => {
                    if decoder.decode(&packet.data, packet.pts).is_err() {
                        // A damaged frame: the decoder starts again.
                        decoder.reset();
                    }
                }
                Some(_) => continue,
                None if !flushed => {
                    decoder.flush()?;
                    flushed = true;
                }
                None => {
                    stretch.finish(&mut queue);
                    ended = true;
                }
            }
            while let Some(frame) = decoder.receive() {
                let mut samples = &frame.samples[..];
                let mut time = frame.time;
                if let Some(target) = skip_before {
                    let skip = (((target - time) * RATE / HNS).max(0) as usize).min(frame.len());
                    samples = &samples[skip * 2..];
                    time += skip as i64 * HNS / RATE;
                    if samples.is_empty() {
                        continue;
                    }
                    skip_before = None;
                }
                // Times start afresh at the start, after a seek or a gap.
                let front = anchor + source(consumed, speed);
                if queue.is_empty() && stretch.is_empty() && (written.is_none() || (time - front).abs() > JUMP) {
                    (anchor, consumed) = (time, 0);
                }
                if speed == 1000 {
                    queue.extend(samples);
                } else {
                    stretch.push(samples);
                    stretch.pull(&mut queue);
                }
            }
        }
        let frames = free.min((queue.len() / 2) as u32);
        if frames > 0 {
            let gain = shared.volume.load(Ordering::Relaxed) as f32 / 100.0;
            output.write(queue.drain(..frames as usize * 2), frames, gain)?;
            consumed += frames as i64;
            written = Some(anchor + source(consumed, speed));
        }
        // The sound starts with the picture, or alone if that takes too long.
        let picture = !shared.has_video() || shared.video_ready.load(Ordering::SeqCst) == generation + 1;
        if written.is_some() && (picture || waiting.elapsed() > Duration::from_secs(2)) {
            output.start()?;
        }
        if let Some(end) = written {
            let held = (padding + frames) as i64;
            shared.clock.set(end - source(held, speed) - output.latency() * speed / 1000, output.running());
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// How much of the file `frames` played at `speed` thousandths cover.
fn source(frames: i64, speed: i64) -> i64 {
    frames * HNS * speed / (RATE * 1000)
}

/// Pieces of the sound overlapped at another pace than they were read, each
/// where it best continues the last, so the speed changes and the pitch
/// doesn't (WSOLA).
struct Stretch {
    speed: f64,
    /// Stereo input not yet used up; it starts at input frame `offset`.
    input: Vec<f32>,
    offset: usize,
    /// Where the next piece would start at an even pace.
    position: f64,
    /// Where the last piece started.
    previous: Option<usize>,
    /// The fading half of the last piece.
    tail: Vec<f32>,
    window: Vec<f32>,
}

impl Stretch {
    /// 40 ms pieces, each a hop of 20 ms on from the last.
    const PIECE: usize = 1920;
    const HOP: usize = Self::PIECE / 2;
    /// How far a piece may move to fit: 10 ms either way.
    const SLACK: usize = 480;

    fn new(speed: i64) -> Self {
        // Halves of a Hann window add up to one where they overlap.
        let window =
            (0..Self::PIECE).map(|i| (std::f32::consts::PI * i as f32 / Self::PIECE as f32).sin().powi(2)).collect();
        Self {
            speed: speed as f64 / 1000.0,
            input: Vec::new(),
            offset: 0,
            position: 0.0,
            previous: None,
            tail: vec![0.0; Self::HOP * 2],
            window,
        }
    }

    fn is_empty(&self) -> bool {
        self.input.is_empty()
    }

    fn push(&mut self, samples: &[f32]) {
        self.input.extend_from_slice(samples);
    }

    /// Mono at input frame `at`.
    fn mono(&self, at: usize) -> f32 {
        let i = (at - self.offset) * 2;
        self.input[i] + self.input[i + 1]
    }

    /// The start in `from..=to` that sounds most like what follows `natural`.
    fn best(&self, natural: usize, from: usize, to: usize) -> usize {
        let reference: Vec<f32> = (0..Self::HOP).step_by(4).map(|i| self.mono(natural + i)).collect();
        let score = |at: usize| {
            let (mut dot, mut energy) = (0.0f32, 1e-9f32);
            for (n, i) in (0..Self::HOP).step_by(4).enumerate() {
                let x = self.mono(at + i);
                dot += reference[n] * x;
                energy += x * x;
            }
            dot / energy.sqrt()
        };
        let pick = |range: &mut dyn Iterator<Item = usize>| range.max_by(|&a, &b| score(a).total_cmp(&score(b))).unwrap_or(from);
        let coarse = pick(&mut (from..=to).step_by(4));
        pick(&mut (coarse.saturating_sub(3).max(from)..=(coarse + 3).min(to)))
    }

    /// Moves what the input allows to `out`.
    fn pull(&mut self, out: &mut VecDeque<f32>) {
        loop {
            let nominal = self.position as usize;
            let natural = self.previous.map(|p| p + Self::HOP);
            let need = (nominal + Self::SLACK).max(natural.unwrap_or(0)) + Self::PIECE;
            if self.offset + self.input.len() / 2 < need {
                return;
            }
            let start = match natural {
                Some(natural) => self.best(natural, nominal.saturating_sub(Self::SLACK).max(self.offset), nominal + Self::SLACK),
                None => nominal,
            };
            let at = (start - self.offset) * 2;
            for i in 0..Self::HOP {
                let (rising, falling) = (self.window[i], self.window[i + Self::HOP]);
                for c in 0..2 {
                    out.push_back(self.tail[i * 2 + c] + self.input[at + i * 2 + c] * rising);
                    self.tail[i * 2 + c] = self.input[at + (i + Self::HOP) * 2 + c] * falling;
                }
            }
            self.previous = Some(start);
            self.position += Self::HOP as f64 * self.speed;
            // Nothing later reaches back before this.
            let keep = (self.position as usize).saturating_sub(Self::SLACK).min(start + Self::HOP);
            if keep > self.offset {
                self.input.drain(..(keep - self.offset) * 2);
                self.offset = keep;
            }
        }
    }

    /// The end of the sound: the last piece fades out.
    fn finish(&mut self, out: &mut VecDeque<f32>) {
        if self.previous.is_some() {
            out.extend(self.tail.drain(..));
            self.previous = None;
        }
        self.input.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tone played at another speed keeps its pitch and takes the time
    /// the speed asks for.
    #[test]
    fn stretches_without_changing_pitch() {
        for speed in [500, 1500, 2000] {
            let input: Vec<f32> = (0..RATE as usize * 2)
                .flat_map(|i| {
                    let x = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / RATE as f32).sin() * 0.5;
                    [x, x]
                })
                .collect();
            let mut stretch = Stretch::new(speed);
            let mut out = VecDeque::new();
            for chunk in input.chunks(2048) {
                stretch.push(chunk);
                stretch.pull(&mut out);
            }
            stretch.finish(&mut out);
            let left: Vec<f32> = out.iter().step_by(2).copied().collect();
            let expected = 2.0 * 1000.0 / speed as f64;
            let seconds = left.len() as f64 / RATE as f64;
            assert!((seconds - expected).abs() < 0.1, "{speed}: {seconds} s, not {expected}");
            let body = &left[RATE as usize / 10..left.len() - RATE as usize / 10];
            let crossings = body.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
            let pitch = crossings as f64 / (body.len() as f64 / RATE as f64);
            assert!((pitch - 440.0).abs() < 5.0, "{speed}: {pitch} Hz");
            let rms = (body.iter().map(|x| x * x).sum::<f32>() / body.len() as f32).sqrt();
            assert!((rms - 0.354).abs() < 0.03, "{speed}: rms {rms}");
        }
    }
}
