//! A file's first video track decoded in display order, with seeking, for
//! exports, thumbnails and animations: the [`Demuxer`] and a
//! [`VideoDecoder`], whose pictures on Windows are GPU textures.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::{DecodedFrame, Decoder, Demuxer, TrackKind, VideoCodec, VideoDecoder};
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D11::ID3D11Device;

pub(crate) struct VideoReader {
    path: PathBuf,
    demuxer: Demuxer<BufReader<File>>,
    track: u32,
    decoder: VideoDecoder,
    /// Time of the first frame shown on the packets' clock; frame times
    /// count from it.
    origin: i64,
    ended: bool,
}

pub(crate) use crate::demuxer::{first_shown, open_demuxer};

impl VideoReader {
    /// Opens the first video track of `path` with `kind`'s decoder.
    #[cfg(not(windows))]
    pub fn open(path: &Path, kind: Decoder) -> Result<Self> {
        Self::with(path, |codec| VideoDecoder::with_decoder(codec, kind))
    }

    /// Opens the first video track of `path` with `kind`'s decoder on a
    /// device of the default GPU the process keeps.
    #[cfg(windows)]
    pub fn open(path: &Path, kind: Decoder) -> Result<Self> {
        Self::with(path, |codec| Self::decoder(kind, &crate::d3d11va::shared_device()?, codec))
    }

    /// Opens the first video track of `path` with `kind`'s decoder, its
    /// pictures textures on `device`: the GPU's decoder, then the CPU's, or
    /// the CPU's alone. Media Foundation and NVDEC are not read here.
    #[cfg(windows)]
    pub fn open_on(path: &Path, kind: Decoder, device: &ID3D11Device) -> Result<Self> {
        Self::with(path, |codec| Self::decoder(kind, device, codec))
    }

    #[cfg(windows)]
    fn decoder(kind: Decoder, device: &ID3D11Device, codec: VideoCodec) -> Result<VideoDecoder> {
        match kind {
            Decoder::Auto | Decoder::D3d11va => VideoDecoder::new(device, codec),
            Decoder::Cpu => VideoDecoder::cpu(device, codec),
            _ => Err(Error::Unsupported(format!("{kind:?} doesn't read through the demuxer"))),
        }
    }

    fn with(path: &Path, decoder: impl FnOnce(VideoCodec) -> Result<VideoDecoder>) -> Result<Self> {
        let demuxer = open_demuxer(path)?;
        let track = demuxer
            .tracks()
            .iter()
            .find(|t| matches!(t.kind, TrackKind::Video { .. }))
            .ok_or(Error::Unsupported("the file has no video".into()))?
            .clone();
        let TrackKind::Video { codec, .. } = track.kind else { unreachable!() };
        let origin = first_shown(path, track.id)?;
        let mut decoder = decoder(codec)?;
        if !track.config.is_empty() {
            decoder.configure(&track.config)?;
        }
        Ok(Self {
            path: path.to_path_buf(),
            demuxer,
            track: track.id,
            decoder,
            origin,
            ended: false,
        })
    }

    /// Whether the CPU decodes, rather than the GPU.
    #[cfg(windows)]
    pub fn is_cpu(&self) -> bool {
        self.decoder.is_cpu()
    }

    /// The time of the first frame shown, on the packets' clock.
    pub fn origin(&self) -> i64 {
        self.origin
    }

    /// How long the file plays, when its container says.
    pub fn duration(&self) -> Option<i64> {
        self.demuxer.duration()
    }

    /// Goes to the keyframe at or before `time` (100 ns from the first
    /// frame), or to the start where the file can't seek; frames before
    /// `time` come too, for the caller to pass over.
    pub fn seek(&mut self, time: i64) -> Result<()> {
        match self.demuxer.seek(time + self.origin) {
            Ok(_) => {}
            // Read from the start instead.
            Err(Error::Unsupported(_)) => self.demuxer = open_demuxer(&self.path)?,
            Err(err) => return Err(err),
        }
        self.decoder.reset();
        self.ended = false;
        Ok(())
    }

    /// The next frame in display order, timed from the first frame; `None`
    /// at the end. On Windows a GPU picture stays on its surface until the
    /// next one is read.
    pub fn read(&mut self) -> Result<Option<DecodedFrame>> {
        loop {
            if let Some(mut frame) = self.decoder.receive() {
                frame.time -= self.origin;
                return Ok(Some(frame));
            }
            if self.ended {
                return Ok(None);
            }
            match self.demuxer.read()? {
                Some(packet) if packet.track == self.track => self.decoder.decode(&packet.data, packet.pts)?,
                Some(_) => {}
                None => {
                    self.ended = true;
                    self.decoder.flush()?;
                }
            }
        }
    }
}

/// The frame's size as shown, wider or narrower for pixels that aren't square.
pub(crate) fn shown_size(frame: &DecodedFrame) -> (u32, u32) {
    let (num, den) = frame.sample_aspect;
    if num == 0 || den == 0 || num == den {
        return (frame.width, frame.height);
    }
    ((frame.width as u64 * num as u64 / den as u64).max(2) as u32, frame.height)
}
