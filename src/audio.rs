//! Audio capture with WASAPI, one thread per source, and the mix track.
//!
//! Every source is sample-counted from the recording start, so sources line up
//! sample for sample and the mix only has to add them. Loopback delivers
//! nothing while nothing plays, so gaps are filled with silence: from each
//! packet's QPC time when Windows provides it, else from the wall clock.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, SyncSender};
use std::sync::Arc;
use std::time::Duration;

use windows::core::{implement, Interface, HRESULT};
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Media::Audio::{
    eCapture, eConsole, eRender, ActivateAudioInterfaceAsync, IActivateAudioInterfaceAsyncOperation,
    IActivateAudioInterfaceCompletionHandler, IActivateAudioInterfaceCompletionHandler_Impl, IAudioCaptureClient,
    IAudioClient, IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator, AUDCLNT_BUFFERFLAGS_SILENT,
    AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
    AUDCLNT_STREAMFLAGS_LOOPBACK, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY, AUDIOCLIENT_ACTIVATION_PARAMS,
    AUDIOCLIENT_ACTIVATION_PARAMS_0, AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK, AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS,
    PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE, PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
    VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, WAVEFORMATEX,
};
use windows::Win32::System::Com::StructuredStorage::PROPVARIANT;
use windows::Win32::System::Com::{CoCreateInstance, CLSCTX_ALL};
use windows::Win32::System::Threading::{
    AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW, CreateEventW, WaitForSingleObject,
};

use crate::audio_input::{AudioDevice, AudioSource, Level};
use crate::clock::{now_hns, Pauses, HNS_PER_SEC};
use crate::denoise::Denoiser;
use crate::encode::sound::SoundEncoder;
use crate::error::{Context, Error, Result};
use crate::mf::com_thread;
use crate::mux::{MuxMsg, Packet};

/// The sample rate unless a recorder asks for another.
pub(crate) const SAMPLE_RATE: u32 = 48_000;
pub(crate) const CHANNELS: u32 = 2;

/// Silence is only inserted for gaps longer than this, in frames (10 ms).
fn gap(rate: u32) -> i64 {
    rate as i64 / 100
}

/// Loopback can deliver a packet this late; silence is filled only behind it (40 ms).
fn latency(rate: u32) -> i64 {
    rate as i64 / 25
}
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;

/// The active playback devices and microphones.
pub fn audio_devices() -> Result<Vec<AudioDevice>> {
    use windows::Win32::Foundation::PROPERTYKEY;
    use windows::Win32::Media::Audio::{eAll, IMMEndpoint, DEVICE_STATE_ACTIVE};
    use windows::Win32::System::Com::{CoTaskMemFree, STGM_READ};

    com_thread()?;
    let id_of = |device: &IMMDevice| -> Result<String> {
        unsafe {
            let id = device.GetId().context("Listing audio devices")?;
            let text = id.to_string().unwrap_or_default();
            CoTaskMemFree(Some(id.0 as *const _));
            Ok(text)
        }
    };
    unsafe {
        let devices: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).context("Listing audio devices")?;
        let default = |flow| devices.GetDefaultAudioEndpoint(flow, eConsole).ok().and_then(|d| id_of(&d).ok());
        let defaults = [default(eRender), default(eCapture)];
        let list = devices.EnumAudioEndpoints(eAll, DEVICE_STATE_ACTIVE).context("Listing audio devices")?;
        let mut out = Vec::new();
        for i in 0..list.GetCount().context("Listing audio devices")? {
            let device = list.Item(i).context("Listing audio devices")?;
            let id = id_of(&device)?;
            let input = device.cast::<IMMEndpoint>().and_then(|e| e.GetDataFlow()).is_ok_and(|flow| flow == eCapture);
            // The device's friendly name.
            let key = PROPERTYKEY { fmtid: windows::core::GUID::from_u128(0xa45c254e_df1c_4efd_8020_67d146a850e0), pid: 14 };
            let name = device
                .OpenPropertyStore(STGM_READ)
                .and_then(|store| store.GetValue(&key))
                .map(|value| value.to_string())
                .unwrap_or_default();
            let default = defaults[input as usize].as_deref() == Some(id.as_str());
            out.push(AudioDevice { id, name, input, default });
        }
        Ok(out)
    }
}

pub(crate) struct AudioStats {
    pub packets: AtomicU64,
    pub silence_frames: AtomicU64,
}

impl Default for AudioStats {
    fn default() -> Self {
        Self { packets: AtomicU64::new(0), silence_frames: AtomicU64::new(0) }
    }
}

/// An opened, not yet started capture client.
pub(crate) struct Input {
    client: IAudioClient,
    capture: IAudioCaptureClient,
    event: Option<Event>,
    /// Packets carry QPC times worth trusting.
    timed: bool,
    rate: u32,
    /// Subtracted from capture times.
    offset: i64,
}

impl Input {
    /// Takes the sound as captured `hns` earlier than it arrives.
    pub fn offset(mut self, hns: i64) -> Self {
        self.offset = hns;
        self
    }

    /// Opens `source` at `rate` samples per second on the calling thread, which
    /// must be in the MTA.
    pub fn open(source: &AudioSource, rate: u32) -> Result<Self> {
        match source {
            AudioSource::System => Self::endpoint(eRender, None, true, rate),
            AudioSource::Playback(id) => Self::endpoint(eRender, Some(id), true, rate),
            AudioSource::Microphone(id) => Self::endpoint(eCapture, id.as_deref(), false, rate),
            AudioSource::Process(pid) => Self::process(*pid, false, rate),
            AudioSource::SystemExcept(pid) => Self::process(*pid, true, rate),
        }
    }

    fn endpoint(flow: windows::Win32::Media::Audio::EDataFlow, id: Option<&str>, loopback: bool, rate: u32) -> Result<Self> {
        let format = float_format(rate);
        unsafe {
            let devices: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).context("Listing audio devices")?;
            let device: IMMDevice = match id {
                Some(id) => devices.GetDevice(&windows::core::HSTRING::from(id)).context("Finding the audio device")?,
                None => devices.GetDefaultAudioEndpoint(flow, eConsole).context("Finding the audio device")?,
            };
            let client: IAudioClient = device.Activate(CLSCTX_ALL, None).context("Opening the audio device")?;
            let mut flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK
                | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
            if loopback {
                flags |= AUDCLNT_STREAMFLAGS_LOOPBACK;
            }
            // Windows converts whatever the device runs at to float stereo at our rate.
            client
                .Initialize(AUDCLNT_SHAREMODE_SHARED, flags, HNS_PER_SEC / 10, 0, &format, None)
                .context("Starting audio capture")?;
            let event = Event(CreateEventW(None, false, false, None).context("Creating the audio event")?);
            client.SetEventHandle(event.0).context("Starting audio capture")?;
            let capture = client.GetService().context("Starting audio capture")?;
            Ok(Self { client, capture, event: Some(event), timed: true, rate, offset: 0 })
        }
    }

    fn process(pid: u32, exclude: bool, rate: u32) -> Result<Self> {
        let params = AUDIOCLIENT_ACTIVATION_PARAMS {
            ActivationType: AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
            Anonymous: AUDIOCLIENT_ACTIVATION_PARAMS_0 {
                ProcessLoopbackParams: AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS {
                    TargetProcessId: pid,
                    ProcessLoopbackMode: if exclude {
                        PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE
                    } else {
                        PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE
                    },
                },
            },
        };
        // The parameters travel as a VT_BLOB PROPVARIANT, built by hand.
        #[repr(C)]
        struct Blob {
            vt: u16,
            reserved: [u16; 3],
            size: u32,
            data: *const u8,
        }
        let blob = Blob {
            vt: 65,
            reserved: [0; 3],
            size: std::mem::size_of::<AUDIOCLIENT_ACTIVATION_PARAMS>() as u32,
            data: &params as *const _ as *const u8,
        };
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let handler: IActivateAudioInterfaceCompletionHandler = Activated(done_tx).into();
        unsafe {
            let operation = ActivateAudioInterfaceAsync(
                VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
                &IAudioClient::IID,
                Some(&blob as *const Blob as *const PROPVARIANT),
                &handler,
            )
            .context("Capturing the app's audio")?;
            done_rx
                .recv_timeout(Duration::from_secs(3))
                .map_err(|_| Error::Unsupported("app audio capture didn't start".into()))?;
            let (mut status, mut activated) = (HRESULT(0), None);
            operation.GetActivateResult(&mut status, &mut activated).context("Capturing the app's audio")?;
            status.ok().context("Capturing the app's audio")?;
            let client: IAudioClient =
                activated.ok_or(Error::Unsupported("app audio capture returned nothing".into()))?.cast()?;
            // The virtual device has no mix format and only takes float.
            let format = float_format(rate);
            client
                .Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK, HNS_PER_SEC / 5, 0, &format, None)
                .context("Capturing the app's audio")?;
            let capture = client.GetService().context("Capturing the app's audio")?;
            Ok(Self { client, capture, event: None, timed: false, rate, offset: 0 })
        }
    }
}

/// Stereo 32-bit float at `rate`: what the audio engine mixes in, so
/// nothing is lost on the way.
fn float_format(rate: u32) -> WAVEFORMATEX {
    WAVEFORMATEX {
        wFormatTag: WAVE_FORMAT_IEEE_FLOAT,
        nChannels: CHANNELS as u16,
        nSamplesPerSec: rate,
        nAvgBytesPerSec: rate * CHANNELS * 4,
        nBlockAlign: (CHANNELS * 4) as u16,
        wBitsPerSample: 32,
        cbSize: 0,
    }
}

#[implement(IActivateAudioInterfaceCompletionHandler)]
struct Activated(std::sync::mpsc::Sender<()>);

impl IActivateAudioInterfaceCompletionHandler_Impl for Activated_Impl {
    fn ActivateCompleted(&self, _: windows::core::Ref<IActivateAudioInterfaceAsyncOperation>) -> windows::core::Result<()> {
        let _ = self.0.send(());
        Ok(())
    }
}

/// Where a source's audio goes: its own track, the mix, or both.
pub(crate) struct Outlet {
    pub track: Option<(usize, SoundEncoder)>,
    /// The source's slot in the mix.
    pub mix: Option<(usize, Sender<MixMsg>)>,
    pub level: Arc<Level>,
    pub denoiser: Option<Denoiser>,
}

/// Scales `pcm` from gain `from` to `to`, sliding across it so a change
/// doesn't click.
fn apply_gain(pcm: &mut [f32], from: f32, to: f32) {
    if from == 1.0 && to == 1.0 {
        return;
    }
    if from == 0.0 && to == 0.0 {
        pcm.fill(0.0);
        return;
    }
    let frames = (pcm.len() / CHANNELS as usize).max(1);
    for (i, frame) in pcm.chunks_mut(CHANNELS as usize).enumerate() {
        let gain = from + (to - from) * (i + 1) as f32 / frames as f32;
        for s in frame {
            *s *= gain;
        }
    }
}

/// Samples from one source for the mix; `None` once the source ended.
pub(crate) type MixMsg = (usize, Option<Vec<f32>>);

/// Captures until `stop`, then drains the encoder and ends the track and the mix input.
pub(crate) fn run(
    input: Input,
    start: i64,
    mut outlet: Outlet,
    stop: &AtomicBool,
    pauses: &Pauses,
    mux: SyncSender<MuxMsg>,
    stats: &AudioStats,
) -> Result<()> {
    let result = pump(&input, start, &mut outlet, stop, pauses, &mux, stats);
    unsafe {
        let _ = input.client.Stop();
    }
    if let Some((track, _)) = &outlet.track {
        let _ = mux.send(MuxMsg::AudioEnd(*track));
    }
    if let Some((slot, mix)) = &outlet.mix {
        let _ = mix.send((*slot, None));
    }
    result
}

/// Encodes `pcm` and sends the packets to `track`.
fn encode(
    encoder: &mut SoundEncoder,
    pcm: &[f32],
    pts: i64,
    track: usize,
    mux: &SyncSender<MuxMsg>,
    stats: &AudioStats,
) -> Result<()> {
    let mut packets = Vec::new();
    encoder.encode(pcm, pts, &mut packets)?;
    send(packets, track, mux, stats)
}

fn send(packets: Vec<Packet>, track: usize, mux: &SyncSender<MuxMsg>, stats: &AudioStats) -> Result<()> {
    for packet in packets {
        stats.packets.fetch_add(1, Ordering::Relaxed);
        if mux.send(MuxMsg::Audio(track, packet)).is_err() {
            return Err(Error::Stopped("the file writer"));
        }
    }
    Ok(())
}

fn pts_of(frames: i64, rate: u32) -> i64 {
    (frames as i128 * HNS_PER_SEC as i128 / rate as i128) as i64
}

fn pump(
    input: &Input,
    start: i64,
    outlet: &mut Outlet,
    stop: &AtomicBool,
    pauses: &Pauses,
    mux: &SyncSender<MuxMsg>,
    stats: &AudioStats,
) -> Result<()> {
    com_thread()?;
    let mut task = 0;
    let mmcss = unsafe { AvSetMmThreadCharacteristicsW(windows::core::w!("Pro Audio"), &mut task) };
    unsafe { input.client.Start() }.context("Starting audio capture")?;

    let (channels, rate) = (CHANNELS as usize, input.rate);
    let to_frames = |hns: i64| ((hns - start) as i128 * rate as i128 / HNS_PER_SEC as i128) as i64;
    let mut written: i64 = 0;
    let mut pcm: Vec<f32> = Vec::with_capacity(rate as usize * channels / 10);
    let mut gain = outlet.level.current();

    let mut flush = |pcm: &mut Vec<f32>, written: &mut i64| -> Result<()> {
        if pcm.is_empty() {
            return Ok(());
        }
        let pts = pts_of(*written, rate);
        *written += (pcm.len() / channels) as i64;
        if let Some(denoiser) = &mut outlet.denoiser {
            denoiser.process(pcm);
        }
        let to = outlet.level.current();
        apply_gain(pcm, gain, to);
        gain = to;
        if let Some((slot, mix)) = &outlet.mix {
            // A closed mix only ends the mix; the track goes on.
            let _ = mix.send((*slot, Some(pcm.clone())));
        }
        if let Some((track, encoder)) = &mut outlet.track {
            encode(encoder, pcm, pts, *track, mux, stats)?;
        }
        pcm.clear();
        Ok(())
    };
    let pad_to = |pcm: &mut Vec<f32>, written: i64, target: i64| {
        let end = written + (pcm.len() / channels) as i64;
        if target > end + gap(rate) {
            pcm.resize(pcm.len() + ((target - end) as usize) * channels, 0.0);
            stats.silence_frames.fetch_add((target - end) as u64, Ordering::Relaxed);
        }
    };

    while !stop.load(Ordering::Acquire) {
        let woke = match &input.event {
            Some(event) => (unsafe { WaitForSingleObject(event.0, 10) }) == WAIT_OBJECT_0,
            None => {
                std::thread::sleep(Duration::from_millis(10));
                false
            }
        };
        let mut got = false;
        loop {
            let size = unsafe { input.capture.GetNextPacketSize() }.context("Reading audio")?;
            if size == 0 {
                break;
            }
            got = true;
            let (mut data, mut frames, mut flags, mut qpc) = (std::ptr::null_mut(), 0u32, 0u32, 0u64);
            unsafe { input.capture.GetBuffer(&mut data, &mut frames, &mut flags, None, Some(&mut qpc)) }
                .context("Reading audio")?;
            let timed = input.timed && qpc != 0;
            // Sound from while the recording was paused is dropped.
            let Some(at) = pauses.unpaused(if timed { qpc as i64 } else { now_hns() } - input.offset) else {
                unsafe { input.capture.ReleaseBuffer(frames) }.context("Reading audio")?;
                continue;
            };
            let end = written + (pcm.len() / channels) as i64;
            let mut skip = 0usize;
            if timed {
                let at = to_frames(at);
                if at > end {
                    pad_to(&mut pcm, written, at);
                } else {
                    // Overlaps silence already written, or predates the start.
                    skip = ((end - at) as usize).min(frames as usize);
                }
            }
            let take = frames as usize - skip;
            if flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0 || data.is_null() {
                pcm.resize(pcm.len() + take * channels, 0.0);
            } else {
                let samples = unsafe { std::slice::from_raw_parts(data as *const f32, frames as usize * channels) };
                pcm.extend_from_slice(&samples[skip * channels..]);
            }
            unsafe { input.capture.ReleaseBuffer(frames) }.context("Reading audio")?;
        }
        // Nothing playing: keep the track running with silence.
        if !got
            && !woke
            && let Some(now) = pauses.unpaused(now_hns() - input.offset)
        {
            pad_to(&mut pcm, written, to_frames(now) - latency(rate));
        }
        flush(&mut pcm, &mut written)?;
    }

    // Pad to the stop time so the track ends with the video.
    let end = written + (pcm.len() / channels) as i64;
    let now = pauses.unpaused(now_hns()).map_or(end, to_frames);
    if now > end {
        pcm.resize(pcm.len() + ((now - end) as usize) * channels, 0.0);
    }
    flush(&mut pcm, &mut written)?;
    if let Some((track, encoder)) = &mut outlet.track {
        let mut packets = Vec::new();
        encoder.drain(&mut packets)?;
        let _ = send(packets, *track, mux, stats);
    }
    if let Ok(handle) = mmcss {
        unsafe {
            let _ = AvRevertMmThreadCharacteristics(handle);
        }
    }
    Ok(())
}


/// Adds the sources' PCM, all at `rate`, with their weights and encodes the sum
/// as `track`. Mixes only as far as every running source has delivered.
pub(crate) fn mix(
    (track, rate): (usize, u32),
    weights: &[f32],
    rx: Receiver<MixMsg>,
    mut encoder: SoundEncoder,
    mux: SyncSender<MuxMsg>,
    stats: &AudioStats,
) -> Result<()> {
    let result = mix_loop((track, rate), weights, rx, &mut encoder, &mux, stats);
    let _ = mux.send(MuxMsg::AudioEnd(track));
    result
}

fn mix_loop(
    (track, rate): (usize, u32),
    weights: &[f32],
    rx: Receiver<MixMsg>,
    encoder: &mut SoundEncoder,
    mux: &SyncSender<MuxMsg>,
    stats: &AudioStats,
) -> Result<()> {
    let mut queues: Vec<VecDeque<f32>> = vec![VecDeque::new(); weights.len()];
    let mut ended = vec![false; weights.len()];
    let mut written: i64 = 0;
    let mut out: Vec<f32> = Vec::new();
    let mut mix_out = |queues: &mut [VecDeque<f32>], samples: usize, written: &mut i64| -> Result<()> {
        out.clear();
        // Unclipped, as on the other systems: each encoder clips to what it takes.
        out.extend((0..samples).map(|_| {
            let each = queues.iter_mut().zip(weights);
            each.map(|(queue, &weight)| queue.pop_front().map_or(0.0, |s| s * weight)).sum::<f32>()
        }));
        let pts = pts_of(*written, rate);
        *written += (samples / CHANNELS as usize) as i64;
        encode(encoder, &out, pts, track, mux, stats)
    };
    loop {
        match rx.recv() {
            Ok((slot, Some(pcm))) => queues[slot].extend(pcm),
            Ok((slot, None)) => ended[slot] = true,
            Err(_) => break,
        }
        if ended.iter().all(|&e| e) {
            break;
        }
        // An ended source adds silence from here on.
        let ready = queues.iter().zip(&ended).filter(|(_, e)| !**e).map(|(q, _)| q.len()).min().unwrap_or(0);
        if ready >= gap(rate) as usize * CHANNELS as usize {
            mix_out(&mut queues, ready, &mut written)?;
        }
    }
    // Every source padded itself to the stop time; mix what is left.
    let rest = queues.iter().map(VecDeque::len).max().unwrap_or(0);
    if rest > 0 {
        mix_out(&mut queues, rest, &mut written)?;
    }
    let mut packets = Vec::new();
    encoder.drain(&mut packets)?;
    send(packets, track, mux, stats)
}

pub(crate) struct Event(HANDLE);

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: Created by CreateEventW and closed once.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::AudioCodec;
    use crate::decode_audio::AudioDecoder;
    use crate::demuxer::{Track, TrackKind};
    use crate::test_signals::{snr, stereo};

    /// Two sources mixed with their weights come out of a 24-bit FLAC track
    /// as the float sum, on time.
    #[test]
    fn mixes_in_float() {
        let (a, b) = (stereo("music", 48_000, 1.0), stereo("tone", 48_000, 1.0));
        let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * 0.7 + y * 0.5).collect();
        let encoder = SoundEncoder::new(AudioCodec::Flac, 48_000, CHANNELS, 0).unwrap();
        let track = Track {
            id: 0,
            kind: TrackKind::Audio { codec: AudioCodec::Flac, sample_rate: 48_000, channels: 2 },
            config: encoder.config(),
            language: None,
            audio_start: None,
            audio_end: None,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        // Uneven pieces, one source ahead of the other.
        for (x, y) in a.chunks(1920).zip(b.chunks(1920)) {
            tx.send((1, Some(y.to_vec()))).unwrap();
            tx.send((0, Some(x.to_vec()))).unwrap();
        }
        tx.send((0, None)).unwrap();
        tx.send((1, None)).unwrap();
        let (mux_tx, mux_rx) = std::sync::mpsc::sync_channel(1000);
        mix((0, 48_000), &[0.7, 0.5], rx, encoder, mux_tx, &AudioStats::default()).unwrap();
        let mut decoder = AudioDecoder::for_track(&track, None).unwrap();
        let mut decoded = Vec::new();
        for msg in mux_rx.try_iter() {
            if let MuxMsg::Audio(_, packet) = msg {
                decoder.decode(&packet.data, packet.pts).unwrap();
                while let Some(frame) = decoder.receive() {
                    decoded.extend_from_slice(&frame.samples);
                }
            }
        }
        assert_eq!(decoded.len(), want.len());
        let quality = snr(&want, &decoded, 0, 2);
        assert!(quality > 130.0, "{quality:.1} dB");
    }

    #[test]
    #[ignore = "needs sound devices"]
    fn lists_sound_devices() {
        let devices = audio_devices().unwrap();
        for device in &devices {
            eprintln!("{device:?}");
        }
        assert!(devices.iter().all(|d| !d.id.is_empty() && !d.name.is_empty()));
    }
}
