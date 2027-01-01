//! Reading and decoding media files with the Media Foundation source reader.

use std::path::Path;

use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::CoTaskMemFree;
use windows::Win32::System::Com::StructuredStorage::{
    PROPVARIANT, PropVariantClear, PropVariantToStringAlloc, PropVariantToUInt64,
};
use windows::Win32::System::Variant::VT_I8;
use windows::core::{GUID, HSTRING};

use crate::error::{Context, Error, Result};
use crate::mf;

const ALL_STREAMS: u32 = MF_SOURCE_READER_ALL_STREAMS.0 as u32;
const MEDIA_SOURCE: u32 = MF_SOURCE_READER_MEDIASOURCE.0 as u32;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StreamKind {
    Video { width: u32, height: u32, fps: (u32, u32) },
    Audio { channels: u32, sample_rate: u32 },
    Other,
}

/// A stream as stored in the file.
#[derive(Clone, Debug)]
pub(crate) struct StreamDesc {
    pub index: u32,
    pub kind: StreamKind,
    pub subtype: GUID,
    /// Bits per second, 0 when the file doesn't say.
    pub bitrate: u32,
}

pub(crate) struct Reader {
    inner: IMFSourceReader,
}

/// A decoded sample: its time in 100 ns and the sample.
pub(crate) struct Decoded {
    pub time: i64,
    pub sample: IMFSample,
}

impl Reader {
    /// Opens `path` for software decoding with format conversion, so video can
    /// come out as BGRA at any size and audio as 16 bit PCM.
    pub fn open(path: &Path) -> Result<Self> {
        mf::startup()?;
        unsafe {
            let mut attributes = None;
            MFCreateAttributes(&mut attributes, 2)?;
            let attributes = attributes.ok_or(Error::Unsupported("no attributes".into()))?;
            attributes.SetUINT32(&MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING, 1)?;
            let inner = MFCreateSourceReaderFromURL(&HSTRING::from(path.as_os_str()), &attributes)
                .context("Opening the file")?;
            Ok(Self { inner })
        }
    }

    /// Opens `path` for decoding on `manager`'s GPU where the decoder can.
    pub fn open_gpu(path: &Path, manager: &IMFDXGIDeviceManager) -> Result<Self> {
        mf::startup()?;
        unsafe {
            let mut attributes = None;
            MFCreateAttributes(&mut attributes, 3)?;
            let attributes = attributes.ok_or(Error::Unsupported("no attributes".into()))?;
            attributes.SetUnknown(&MF_SOURCE_READER_D3D_MANAGER, manager)?;
            attributes.SetUINT32(&MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, 1)?;
            let inner = MFCreateSourceReaderFromURL(&HSTRING::from(path.as_os_str()), &attributes)
                .context("Opening the file")?;
            Ok(Self { inner })
        }
    }

    /// Decodes video `stream` to NV12 at its own size.
    pub fn video_as_nv12(&self, stream: u32) -> Result<()> {
        unsafe {
            let kind = MFCreateMediaType()?;
            kind.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
            kind.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_NV12)?;
            self.inner.SetCurrentMediaType(stream, None, &kind).context("Choosing the video decoder's output")
        }
    }

    /// Decodes audio `stream` to interleaved 32-bit float at `sample_rate` and `channels`.
    pub fn audio_as_float_at(&self, stream: u32, sample_rate: u32, channels: u32) -> Result<()> {
        unsafe {
            let kind = MFCreateMediaType()?;
            kind.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)?;
            kind.SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_Float)?;
            kind.SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, 32)?;
            kind.SetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND, sample_rate)?;
            kind.SetUINT32(&MF_MT_AUDIO_NUM_CHANNELS, channels)?;
            kind.SetUINT32(&MF_MT_AUDIO_BLOCK_ALIGNMENT, channels * 4)?;
            kind.SetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND, sample_rate * channels * 4)?;
            self.inner.SetCurrentMediaType(stream, None, &kind).context("Choosing the audio decoder's output")
        }
    }

    /// Length in 100 ns, if the file says.
    pub fn duration(&self) -> Option<i64> {
        unsafe {
            let mut value = self.inner.GetPresentationAttribute(MEDIA_SOURCE, &MF_PD_DURATION).ok()?;
            let duration = PropVariantToUInt64(&value).ok().map(|d| d as i64);
            let _ = PropVariantClear(&mut value);
            duration
        }
    }

    /// The streams as stored in the file.
    pub fn streams(&self) -> Vec<StreamDesc> {
        let mut out = Vec::new();
        for index in 0.. {
            let Ok(kind) = (unsafe { self.inner.GetNativeMediaType(index, 0) }) else { break };
            unsafe {
                let major = kind.GetGUID(&MF_MT_MAJOR_TYPE).unwrap_or_default();
                let subtype = kind.GetGUID(&MF_MT_SUBTYPE).unwrap_or_default();
                let kind_of = if major == MFMediaType_Video {
                    let (width, height) = split(kind.GetUINT64(&MF_MT_FRAME_SIZE).unwrap_or(0));
                    let fps = split(kind.GetUINT64(&MF_MT_FRAME_RATE).unwrap_or(0));
                    StreamKind::Video { width, height, fps }
                } else if major == MFMediaType_Audio {
                    StreamKind::Audio {
                        channels: kind.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS).unwrap_or(0),
                        sample_rate: kind.GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND).unwrap_or(0),
                    }
                } else {
                    StreamKind::Other
                };
                let bitrate = match kind_of {
                    StreamKind::Audio { .. } => kind.GetUINT32(&MF_MT_AUDIO_AVG_BYTES_PER_SECOND).unwrap_or(0) * 8,
                    _ => kind.GetUINT32(&MF_MT_AVG_BITRATE).unwrap_or(0),
                };
                out.push(StreamDesc { index, kind: kind_of, subtype, bitrate });
            }
        }
        out
    }

    /// Reads only `streams`.
    pub fn select(&self, streams: &[u32]) -> Result<()> {
        unsafe {
            self.inner.SetStreamSelection(ALL_STREAMS, false)?;
            for &stream in streams {
                self.inner.SetStreamSelection(stream, true).context("Selecting a stream")?;
            }
        }
        Ok(())
    }

    /// Decodes video `stream` to BGRA (bottom-up off) at `width` x `height`.
    pub fn video_as_bgra(&self, stream: u32, width: u32, height: u32) -> Result<()> {
        unsafe {
            let kind = MFCreateMediaType()?;
            kind.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
            kind.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB32)?;
            kind.SetUINT64(&MF_MT_FRAME_SIZE, (width as u64) << 32 | height as u64)?;
            kind.SetUINT32(&MF_MT_DEFAULT_STRIDE, width * 4)?;
            kind.SetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE, MFNominalRange_0_255.0 as u32)?;
            self.inner.SetCurrentMediaType(stream, None, &kind).context("Choosing the video decoder's output")
        }
    }

    /// Decodes audio `stream` to interleaved 32 bit float at its own rate and channels.
    pub fn audio_as_float(&self, stream: u32) -> Result<(u32, u32)> {
        unsafe {
            let kind = MFCreateMediaType()?;
            kind.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Audio)?;
            kind.SetGUID(&MF_MT_SUBTYPE, &MFAudioFormat_Float)?;
            kind.SetUINT32(&MF_MT_AUDIO_BITS_PER_SAMPLE, 32)?;
            self.inner.SetCurrentMediaType(stream, None, &kind).context("Choosing the audio decoder's output")?;
            let current = self.inner.GetCurrentMediaType(stream)?;
            Ok((
                current.GetUINT32(&MF_MT_AUDIO_NUM_CHANNELS).unwrap_or(2),
                current.GetUINT32(&MF_MT_AUDIO_SAMPLES_PER_SECOND).unwrap_or(48_000),
            ))
        }
    }

    /// Moves to the keyframe at or before `time` (100 ns).
    pub fn seek(&self, time: i64) -> Result<()> {
        let mut position = PROPVARIANT::default();
        unsafe {
            let inner = &mut position.Anonymous.Anonymous;
            inner.vt = VT_I8;
            inner.Anonymous.hVal = time;
            self.inner.SetCurrentPosition(&GUID::zeroed(), &position).context("Seeking")
        }
    }

    /// The next decoded sample of `stream`, `None` at its end.
    pub fn read(&self, stream: u32) -> Result<Option<Decoded>> {
        loop {
            let (mut flags, mut time, mut sample) = (0u32, 0i64, None);
            unsafe {
                self.inner
                    .ReadSample(stream, 0, None, Some(&mut flags), Some(&mut time), Some(&mut sample))
                    .context("Decoding")?;
            }
            if flags & MF_SOURCE_READERF_ENDOFSTREAM.0 as u32 != 0 {
                return Ok(None);
            }
            if flags & MF_SOURCE_READERF_ERROR.0 as u32 != 0 {
                return Err(Error::Unsupported("the decoder failed".into()));
            }
            if let Some(sample) = sample {
                return Ok(Some(Decoded { time, sample }));
            }
        }
    }

    /// The picture size without the encoder's padding, such as 1080 rows
    /// stored as 1088.
    pub fn display_size(&self, stream: u32) -> Option<(u32, u32)> {
        unsafe {
            let kind = self.inner.GetNativeMediaType(stream, 0).ok()?;
            let mut area = [0u8; 16];
            kind.GetBlob(&MF_MT_MINIMUM_DISPLAY_APERTURE, &mut area, None).ok()?;
            let width = u32::from_le_bytes(area[8..12].try_into().ok()?);
            let height = u32::from_le_bytes(area[12..16].try_into().ok()?);
            (width > 0 && height > 0).then_some((width, height))
        }
    }

    /// The width and height of the stream's pixels, when they aren't square.
    pub fn pixel_aspect(&self, stream: u32) -> Option<(u32, u32)> {
        unsafe {
            let kind = self.inner.GetNativeMediaType(stream, 0).ok()?;
            let (num, den) = split(kind.GetUINT64(&MF_MT_PIXEL_ASPECT_RATIO).ok()?);
            (num > 0 && den > 0 && num != den).then_some((num, den))
        }
    }

    /// The stream's title, when the file has one.
    pub fn stream_name(&self, stream: u32) -> Option<String> {
        unsafe {
            let mut value = self.inner.GetPresentationAttribute(stream, &MF_SD_STREAM_NAME).ok()?;
            let text = PropVariantToStringAlloc(&value).ok();
            let _ = PropVariantClear(&mut value);
            let text = text?;
            let name = text.to_string().ok();
            CoTaskMemFree(Some(text.0 as _));
            name.filter(|n| !n.is_empty())
        }
    }
}

fn split(value: u64) -> (u32, u32) {
    ((value >> 32) as u32, value as u32)
}

/// Runs `f` on a sample's bytes without copying them.
pub(crate) fn with_data<R>(sample: &IMFSample, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
    unsafe {
        let buffer = sample.ConvertToContiguousBuffer()?;
        let (mut data, mut len) = (std::ptr::null_mut(), 0u32);
        buffer.Lock(&mut data, None, Some(&mut len))?;
        let result = f(std::slice::from_raw_parts(data, len as usize));
        buffer.Unlock()?;
        Ok(result)
    }
}

/// Row pitch of a video sample in system memory.
pub(crate) fn pitch(sample: &IMFSample) -> Result<u32> {
    use windows::core::Interface;
    unsafe {
        let buffer: IMF2DBuffer = sample.GetBufferByIndex(0)?.cast()?;
        let (mut line, mut pitch) = (std::ptr::null_mut(), 0);
        buffer.Lock2D(&mut line, &mut pitch)?;
        buffer.Unlock2D()?;
        Ok(pitch.unsigned_abs())
    }
}

/// Copies a sample's bytes out.
pub(crate) fn bytes(sample: &IMFSample) -> Result<Vec<u8>> {
    unsafe {
        let buffer = sample.ConvertToContiguousBuffer()?;
        let (mut data, mut len) = (std::ptr::null_mut(), 0u32);
        buffer.Lock(&mut data, None, Some(&mut len))?;
        let out = std::slice::from_raw_parts(data, len as usize).to_vec();
        buffer.Unlock()?;
        Ok(out)
    }
}

/// Where a decoded frame is: a GPU texture slice, or bytes in system memory.
pub(crate) enum Frame {
    Gpu(windows::Win32::Graphics::Direct3D11::ID3D11Texture2D, u32),
    Memory(IMFSample),
}

pub(crate) fn frame_of(sample: IMFSample) -> Result<Frame> {
    use windows::core::Interface;
    unsafe {
        let buffer = sample.GetBufferByIndex(0)?;
        if let Ok(dxgi) = buffer.cast::<IMFDXGIBuffer>() {
            let mut texture: Option<windows::Win32::Graphics::Direct3D11::ID3D11Texture2D> = None;
            dxgi.GetResource(&windows::Win32::Graphics::Direct3D11::ID3D11Texture2D::IID, &mut texture as *mut _ as *mut _)?;
            let slice = dxgi.GetSubresourceIndex()?;
            if let Some(texture) = texture {
                return Ok(Frame::Gpu(texture, slice));
            }
        }
    }
    Ok(Frame::Memory(sample))
}
