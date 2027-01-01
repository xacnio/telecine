#[cfg(feature = "opus")]
pub(crate) mod opus;
pub(crate) mod sound;
#[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
pub(crate) mod soft;
#[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
pub(crate) mod software;
pub(crate) mod nvenc;
pub(crate) mod video;

use std::sync::mpsc::SyncSender;
use std::time::Duration;

use windows::Win32::Graphics::Direct3D11::ID3D11Texture2D;
use windows::Win32::Media::MediaFoundation::IMFSample;

use crate::error::Result;
use crate::gpu::Gpu;
use crate::mux::MuxMsg;
use video::{VideoConfig, VideoEncoder};

pub use crate::tuning::{Encoder, Tuning};

/// A GPU encoder that encoded a test frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardwareEncoder {
    /// The codec it encodes.
    pub codec: crate::VideoCodec,
    /// The driver's name for it, such as "NVIDIA HEVC Encoder MFT".
    pub name: String,
}

/// The codecs [`Encoder::Hardware`] can record on this machine. Each is tried
/// with one frame, which takes a few hundred milliseconds in all.
pub fn hardware_encoders() -> Vec<HardwareEncoder> {
    use crate::VideoCodec;
    let probe = || -> Result<Vec<HardwareEncoder>> {
        crate::mf::com_thread()?;
        crate::mf::startup()?;
        let gpu = Gpu::new()?;
        Ok([VideoCodec::H264, VideoCodec::Hevc, VideoCodec::Av1]
            .into_iter()
            .filter_map(|codec| video::probe(&gpu, codec).ok().map(|name| HardwareEncoder { codec, name }))
            .collect())
    };
    // On a thread of its own, so the work is in the MTA whatever the caller's thread is.
    std::thread::scope(|scope| scope.spawn(probe).join().ok().and_then(|r| r.ok()).unwrap_or_default())
}

/// A frame slot taken from the active encoder.
pub(crate) enum Ticket {
    Sample(IMFSample),
    Slot(usize),
}

pub(crate) enum ActiveEncoder {
    Nvenc(nvenc::NvencEncoder),
    Hardware(VideoEncoder),
    #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
    Software(software::SoftwareEncoder),
}

impl ActiveEncoder {
    pub fn new(gpu: &Gpu, kind: Encoder, cfg: &VideoConfig, mux: SyncSender<MuxMsg>) -> Result<Self> {
        if cfg.codec == crate::VideoCodec::Vp9 {
            return Err(crate::Error::Unsupported("nothing here encodes VP9".into()));
        }
        if cfg.codec == crate::VideoCodec::Vp8 {
            return Err(crate::Error::Unsupported("nothing here encodes VP8".into()));
        }
        match kind {
            Encoder::Hardware => match nvenc::NvencEncoder::new(gpu, cfg, mux.clone()) {
                Ok(encoder) => Ok(Self::Nvenc(encoder)),
                Err(_) => Ok(Self::Hardware(VideoEncoder::new(gpu, cfg, mux)?)),
            },
            #[cfg(feature = "x264")]
            Encoder::X264(preset) => Self::software(gpu, cfg, soft::Library::X264, crate::VideoCodec::H264, preset, mux),
            #[cfg(feature = "x265")]
            Encoder::X265(preset) => Self::software(gpu, cfg, soft::Library::X265, crate::VideoCodec::Hevc, preset, mux),
            #[cfg(feature = "svt-av1")]
            Encoder::SvtAv1(preset) => Self::software(gpu, cfg, soft::Library::Svt, crate::VideoCodec::Av1, preset, mux),
        }
    }

    #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
    fn software(
        gpu: &Gpu,
        cfg: &VideoConfig,
        library: soft::Library,
        codec: crate::VideoCodec,
        preset: soft::Preset,
        mux: SyncSender<MuxMsg>,
    ) -> Result<Self> {
        if cfg.codec != codec {
            return Err(crate::Error::Unsupported(format!("{} encodes {codec:?} only", library.name())));
        }
        Ok(Self::Software(software::SoftwareEncoder::new(gpu, cfg, library, preset, mux)?))
    }

    pub fn textures(&self) -> &[ID3D11Texture2D] {
        match self {
            Self::Nvenc(e) => &e.textures,
            Self::Hardware(e) => &e.textures,
            #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
            Self::Software(e) => &e.textures,
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Nvenc(e) => &e.name,
            Self::Hardware(e) => &e.name,
            #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
            Self::Software(e) => &e.name,
        }
    }

    pub fn wait_ready(&self, timeout: Duration) {
        match self {
            Self::Hardware(e) => {
                e.wait_ready(timeout);
            }
            Self::Nvenc(_) => {}
            #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
            Self::Software(_) => {}
        }
    }

    /// A free frame slot and its texture index, if the encoder can take a frame now.
    pub fn acquire(&self) -> Option<(Ticket, usize)> {
        match self {
            Self::Nvenc(e) => e.acquire().map(|slot| (Ticket::Slot(slot), slot)),
            Self::Hardware(e) => e.acquire().map(|(sample, slot)| (Ticket::Sample(sample), slot)),
            #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
            Self::Software(e) => e.acquire().map(|slot| (Ticket::Slot(slot), slot)),
        }
    }

    /// Waits up to `timeout` for a free slot; the hardware encoder wakes the caller as soon as it can take a frame.
    pub fn wait_acquire(&self, timeout: Duration) -> Option<(Ticket, usize)> {
        match self {
            Self::Nvenc(e) => e.wait_acquire(timeout).map(|slot| (Ticket::Slot(slot), slot)),
            Self::Hardware(e) => e.wait_acquire(timeout).map(|(sample, slot)| (Ticket::Sample(sample), slot)),
            #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
            Self::Software(e) => {
                let until = std::time::Instant::now() + timeout;
                loop {
                    if let Some(slot) = e.acquire() {
                        return Some((Ticket::Slot(slot), slot));
                    }
                    if std::time::Instant::now() >= until {
                        return None;
                    }
                    std::thread::sleep(Duration::from_micros(200));
                }
            }
        }
    }

    pub fn release(&self, ticket: Ticket) {
        match (self, ticket) {
            (Self::Nvenc(e), Ticket::Slot(slot)) => e.release(slot),
            (Self::Hardware(e), Ticket::Sample(sample)) => e.release(sample),
            #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
            (Self::Software(e), Ticket::Slot(slot)) => e.release(slot),
            #[allow(unreachable_patterns)]
            _ => {}
        }
    }

    /// Hands a filled slot to the encoder. `pts` is in 100 ns from the recording start.
    pub fn submit(&self, ticket: Ticket, pts: i64) -> Result<()> {
        match (self, ticket) {
            (Self::Nvenc(e), Ticket::Slot(slot)) => e.submit(slot, pts),
            (Self::Hardware(e), Ticket::Sample(sample)) => e.submit(sample, pts),
            #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
            (Self::Software(e), Ticket::Slot(slot)) => e.submit(slot, pts),
            #[allow(unreachable_patterns)]
            _ => Ok(()),
        }
    }

    /// Encodes what's left and waits for the last packet.
    pub fn finish(self) -> Result<()> {
        match self {
            Self::Nvenc(e) => e.finish(),
            Self::Hardware(e) => e.finish(),
            #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
            Self::Software(e) => e.finish(),
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "needs a GPU"]
    fn lists_hardware_encoders() {
        let began = std::time::Instant::now();
        let found = super::hardware_encoders();
        eprintln!("{found:?} in {:?}", began.elapsed());
        assert!(!found.is_empty());
    }
}
