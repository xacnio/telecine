//! The default output through WASAPI.

use windows::Win32::Media::Audio::{
    eConsole, eRender, IAudioClient, IAudioRenderClient, IMMDeviceEnumerator, MMDeviceEnumerator,
    AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY, WAVEFORMATEX,
};
use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CLSCTX_ALL, COINIT_MULTITHREADED};

use super::super::audio::RATE;
use super::super::SoundOut;
use crate::{Result, HNS};

pub struct Output {
    client: IAudioClient,
    render: IAudioRenderClient,
    /// Frames the device buffer holds.
    size: u32,
    /// How long after leaving the buffer a sample is heard, in 100 ns.
    latency: i64,
    running: bool,
}

impl SoundOut for Output {
    fn open() -> Result<Self> {
        let format = WAVEFORMATEX {
            wFormatTag: 3, // IEEE float
            nChannels: 2,
            nSamplesPerSec: RATE as u32,
            nAvgBytesPerSec: RATE as u32 * 8,
            nBlockAlign: 8,
            wBitsPerSample: 32,
            cbSize: 0,
        };
        // SAFETY: COM calls with valid arguments on this thread's apartment.
        unsafe {
            CoInitializeEx(None, COINIT_MULTITHREADED).ok()?;
            let devices: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
            let device = devices.GetDefaultAudioEndpoint(eRender, eConsole)?;
            let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
            // Windows converts our 48 kHz stereo to whatever the device runs at.
            let flags = AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
            client.Initialize(AUDCLNT_SHAREMODE_SHARED, flags, HNS / 10, 0, &format, None)?;
            let size = client.GetBufferSize()?;
            let latency = client.GetStreamLatency().unwrap_or(0);
            let render = client.GetService()?;
            Ok(Self { client, render, size, latency, running: false })
        }
    }

    fn size(&self) -> u32 {
        self.size
    }

    fn queued(&self) -> Result<u32> {
        // SAFETY: A query on an initialized client.
        Ok(unsafe { self.client.GetCurrentPadding()? })
    }

    fn latency(&self) -> i64 {
        self.latency
    }

    fn running(&self) -> bool {
        self.running
    }

    fn start(&mut self) -> Result<()> {
        if !self.running {
            // SAFETY: Starting an initialized client.
            unsafe { self.client.Start()? };
            self.running = true;
        }
        Ok(())
    }

    fn stop(&mut self) -> Result<()> {
        if self.running {
            // SAFETY: Stopping a started client.
            unsafe { self.client.Stop()? };
            self.running = false;
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<()> {
        self.stop()?;
        // SAFETY: Resetting a stopped client.
        unsafe { self.client.Reset()? };
        Ok(())
    }

    fn write(&mut self, samples: impl Iterator<Item = f32>, frames: u32, gain: f32) -> Result<()> {
        // SAFETY: The buffer holds `frames` stereo f32 frames until released.
        unsafe {
            let data = self.render.GetBuffer(frames)? as *mut f32;
            let out = std::slice::from_raw_parts_mut(data, frames as usize * 2);
            for (o, s) in out.iter_mut().zip(samples) {
                *o = s * gain;
            }
            self.render.ReleaseBuffer(frames, 0)?;
        }
        Ok(())
    }
}
