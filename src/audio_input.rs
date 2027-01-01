//! What a recording takes sound from, on every system.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

/// Where a track's audio comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AudioSource {
    /// Everything the default speakers play.
    System,
    /// Everything a playback device plays, by its [`AudioDevice::id`]. On
    /// macOS 14.2 or later.
    Playback(String),
    /// Everything except one process and its children, such as the
    /// recorder's own app. On macOS 13 or later.
    SystemExcept(u32),
    /// One process and its children, such as a game. Windows 10 2004 or
    /// later, macOS 13 or later.
    Process(u32),
    /// The default microphone, or one by its [`AudioDevice::id`].
    Microphone(Option<String>),
}

/// One audio source of the recording: a track of its own, part of the mix
/// track, or both.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioInput {
    /// What to capture.
    pub source: AudioSource,
    /// Track title players show.
    pub name: String,
    /// Weight in the mix track, 1.0 for the level as captured; `None` leaves it out.
    pub mix: Option<f32>,
    /// Gets a track of its own.
    pub own_track: bool,
    /// Moves the sound this many milliseconds earlier (later when negative),
    /// for audio paths that hand it over late, like some virtual devices.
    pub offset_ms: i32,
    /// Starts muted; see [`Recorder::set_muted`](crate::Recorder::set_muted).
    pub muted: bool,
    /// Volume, 1.0 for the level as captured; see [`Recorder::set_gain`](crate::Recorder::set_gain).
    pub gain: f32,
    /// Takes background noise out, for a microphone. Needs 48 kHz audio
    /// and delays the source by 20 ms, which the recording makes up for.
    pub noise_suppression: bool,
}

impl AudioInput {
    /// A track of its own, not in the mix.
    pub fn new(source: AudioSource, name: impl Into<String>) -> Self {
        Self {
            source,
            name: name.into(),
            mix: None,
            own_track: true,
            offset_ms: 0,
            muted: false,
            gain: 1.0,
            noise_suppression: false,
        }
    }

    /// Starts muted.
    pub fn muted(mut self, muted: bool) -> Self {
        self.muted = muted;
        self
    }

    /// Scales the volume by `gain`, 1.0 for the level as captured.
    pub fn gain(mut self, gain: f32) -> Self {
        self.gain = gain;
        self
    }

    /// Takes background noise out, such as fans and hiss on a microphone.
    pub fn noise_suppression(mut self, on: bool) -> Self {
        self.noise_suppression = on;
        self
    }

    /// Moves the sound `ms` milliseconds earlier, or later when negative.
    pub fn offset_ms(mut self, ms: i32) -> Self {
        self.offset_ms = ms;
        self
    }

    /// Also adds it to the mix track with `weight`.
    pub fn mixed(mut self, weight: f32) -> Self {
        self.mix = Some(weight);
        self
    }

    /// Only in the mix track, with `weight`.
    pub fn mix_only(mut self, weight: f32) -> Self {
        self.mix = Some(weight);
        self.own_track = false;
        self
    }
}

/// A sound device that [`AudioSource::Playback`] or
/// [`AudioSource::Microphone`] can name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioDevice {
    /// What the sources take.
    pub id: String,
    /// The name the system shows.
    pub name: String,
    /// A microphone or other input, rather than a playback device.
    pub input: bool,
    /// The system's default of its kind.
    pub default: bool,
}

/// A source's volume, changed while recording.
pub(crate) struct Level {
    muted: AtomicBool,
    gain: AtomicU32,
}

impl Level {
    pub fn new(muted: bool, gain: f32) -> Self {
        Self { muted: AtomicBool::new(muted), gain: AtomicU32::new(gain.max(0.0).to_bits()) }
    }

    pub fn set_muted(&self, muted: bool) {
        self.muted.store(muted, Ordering::Relaxed);
    }

    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::Relaxed)
    }

    pub fn set_gain(&self, gain: f32) {
        self.gain.store(gain.max(0.0).to_bits(), Ordering::Relaxed);
    }

    pub fn gain(&self) -> f32 {
        f32::from_bits(self.gain.load(Ordering::Relaxed))
    }

    /// The gain to use now: 0 while muted.
    pub fn current(&self) -> f32 {
        if self.is_muted() { 0.0 } else { self.gain() }
    }
}
