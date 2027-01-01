//! Decoding on the GPU without Media Foundation's decoders, for video it has
//! none for, such as HEVC without its Store extension: NVDEC on NVIDIA GPUs,
//! D3D11 video decoding for HEVC on the others. Media Foundation still reads
//! the file; its samples come compressed.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::Path;

use windows::core::{Interface, GUID};
use windows::Win32::Media::MediaFoundation::{MFVideoFormat_AV1, MFVideoFormat_H264, MFVideoFormat_HEVC, MFVideoFormat_VP80};

use crate::d3d11va::D3d11va;
use crate::error::{Error, Result};
use crate::frame::{bgra_of_nv12, scale_nv12};
use crate::reader::{self, Reader, StreamKind};
use crate::VideoCodec;

#[repr(C)]
struct Session {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn tc_nvdec_open(device: *mut c_void, codec: c_int, width: u32, height: u32, out: *mut *mut Session, err: *mut c_char) -> c_int;
    fn tc_nvdec_send(session: *mut Session, data: *const u8, size: u32, time: i64, end: c_int, err: *mut c_char) -> c_int;
    fn tc_nvdec_ready(session: *mut Session) -> c_int;
    fn tc_nvdec_receive(session: *mut Session, data: *mut *const u8, width: *mut u32, height: *mut u32, time: *mut i64) -> c_int;
    fn tc_nvdec_close(session: *mut Session);
}

/// Which decoder reads the video.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Decoder {
    /// Media Foundation, or the GPU decoders for what it can't decode.
    #[default]
    Auto,
    /// Media Foundation only.
    MediaFoundation,
    /// NVIDIA GPUs only: H.264, HEVC and AV1, 8-bit 4:2:0. Frames pass
    /// through system memory on their way to the encoder.
    Nvdec,
    /// D3D11 video decoding on any GPU: H.264 (8-bit 4:2:0, progressive)
    /// and HEVC Main. Frames pass through system memory like NVDEC's. VP8
    /// decodes on the CPU here.
    D3d11va,
}

/// A decoded NV12 frame: the luma rows, then half as many chroma rows, each
/// `width` bytes.
pub(crate) struct Nv12<'a> {
    pub time: i64,
    pub width: u32,
    pub height: u32,
    pub data: &'a [u8],
}

fn message(err: &[c_char]) -> String {
    // SAFETY: The shim writes a terminated string into the buffer.
    unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned()
}

pub(crate) struct Nvdec {
    session: *mut Session,
}

impl Nvdec {
    fn new(device: Option<&windows::Win32::Graphics::Direct3D11::ID3D11Device>, codec: VideoCodec, size: (u32, u32)) -> Result<Self> {
        let codec = match codec {
            VideoCodec::H264 => 0,
            VideoCodec::Hevc => 1,
            VideoCodec::Av1 => 2,
            VideoCodec::Vp9 => return Err(Error::Unsupported("NVDEC isn't used for VP9 here".into())),
            VideoCodec::Vp8 => return Err(Error::Unsupported("NVDEC isn't used for VP8 here".into())),
        };
        let device = device.map_or(std::ptr::null_mut(), |d| d.as_raw());
        let (mut session, mut err) = (std::ptr::null_mut(), [0 as c_char; 256]);
        // SAFETY: `device` is a live D3D11 device or null; the shim fills `session` or `err`.
        if unsafe { tc_nvdec_open(device, codec, size.0, size.1, &mut session, err.as_mut_ptr()) } != 0 {
            return Err(Error::Unsupported(message(&err)));
        }
        Ok(Self { session })
    }

    fn send(&mut self, data: &[u8], time: i64, end: bool) -> Result<()> {
        let mut err = [0 as c_char; 256];
        // SAFETY: `data` outlives the call; the parser copies what it keeps.
        let failed = unsafe { tc_nvdec_send(self.session, data.as_ptr(), data.len() as u32, time, end as c_int, err.as_mut_ptr()) };
        if failed != 0 {
            return Err(Error::Unsupported(format!("NVDEC: {}", message(&err))));
        }
        Ok(())
    }

    fn ready(&self) -> bool {
        // SAFETY: Reads the session's queue length.
        unsafe { tc_nvdec_ready(self.session) > 0 }
    }

    fn receive(&mut self) -> Option<Nv12<'_>> {
        let (mut data, mut width, mut height, mut time) = (std::ptr::null(), 0, 0, 0);
        // SAFETY: The frame's bytes stay valid until the next send, which needs `&mut self`.
        unsafe {
            if tc_nvdec_receive(self.session, &mut data, &mut width, &mut height, &mut time) == 0 {
                return None;
            }
            let data = std::slice::from_raw_parts(data, width as usize * height as usize * 3 / 2);
            Some(Nv12 { time, width, height, data })
        }
    }
}

impl Drop for Nvdec {
    fn drop(&mut self) {
        // SAFETY: The session is ours and closed once.
        unsafe { tc_nvdec_close(self.session) };
    }
}

// SAFETY: The session is only used through `&mut self`; CUDA calls push its context.
unsafe impl Send for Nvdec {}

/// The decoder behind a [`NvdecReader`]: the GPU's, or for VP8 the CPU's.
pub(crate) enum Backend {
    Nvdec(Nvdec),
    D3d11va(Box<D3d11va>),
    Vp8(Box<Vp8>),
}

/// This crate's VP8 decoder, frames scaled like the GPU decoders'.
pub(crate) struct Vp8 {
    decoder: crate::vp8dec::Vp8Decoder,
    size: (u32, u32),
    shown: Vec<u8>,
}

impl Vp8 {
    fn send(&mut self, data: &[u8], time: i64, end: bool) -> Result<()> {
        if end { self.decoder.flush() } else { self.decoder.decode(data, time) }
    }

    fn receive(&mut self) -> Option<Nv12<'_>> {
        let f = self.decoder.receive()?;
        // NV12 rows come in pairs: odd sizes are rounded up.
        let size = match self.size {
            (0, 0) => (f.width, f.height),
            (w, h) => (w.next_multiple_of(2), h.next_multiple_of(2)),
        };
        let (w, h) = size;
        self.shown = if size == (f.width, f.height) { f.data } else { scale_nv12(&f.data, f.width, f.height, w, h) };
        Some(Nv12 { time: f.time, width: w, height: h, data: &self.shown })
    }
}

impl Backend {
    /// `Auto` tries NVDEC, then D3D11. VP8 goes to the CPU but for `Nvdec`.
    pub(crate) fn new(
        kind: Decoder,
        device: Option<&windows::Win32::Graphics::Direct3D11::ID3D11Device>,
        codec: VideoCodec,
        size: (u32, u32),
    ) -> Result<Self> {
        if codec == VideoCodec::Vp8 && matches!(kind, Decoder::Auto | Decoder::D3d11va) {
            let decoder = crate::vp8dec::Vp8Decoder::new()?;
            return Ok(Self::Vp8(Box::new(Vp8 { decoder, size, shown: Vec::new() })));
        }
        let d3d11va = || D3d11va::new(device, codec, size).map(|d| Self::D3d11va(Box::new(d)));
        match kind {
            Decoder::D3d11va => d3d11va(),
            Decoder::Nvdec | Decoder::MediaFoundation => Nvdec::new(device, codec, size).map(Self::Nvdec),
            Decoder::Auto => Nvdec::new(device, codec, size).map(Self::Nvdec).or_else(|first| {
                d3d11va().map_err(|second| Error::Unsupported(format!("{first}; {second}")))
            }),
        }
    }

    pub(crate) fn send(&mut self, data: &[u8], time: i64, end: bool) -> Result<()> {
        match self {
            Self::Nvdec(d) => d.send(data, time, end),
            Self::D3d11va(d) => d.send(data, time, end),
            Self::Vp8(d) => d.send(data, time, end),
        }
    }

    fn ready(&self) -> bool {
        match self {
            Self::Nvdec(d) => d.ready(),
            Self::D3d11va(d) => d.ready(),
            Self::Vp8(d) => d.decoder.has_ready(),
        }
    }

    pub(crate) fn receive(&mut self) -> Option<Nv12<'_>> {
        match self {
            Self::Nvdec(d) => d.receive(),
            Self::D3d11va(d) => d.receive().map(|(time, width, height, data)| Nv12 { time, width, height, data }),
            Self::Vp8(d) => d.receive(),
        }
    }
}

/// The video stream of a file, read by Media Foundation and decoded by NVDEC
/// or D3D11.
pub(crate) struct NvdecReader {
    reader: Reader,
    stream: u32,
    codec: VideoCodec,
    /// The picture's shown size.
    shown: (u32, u32),
    device: Option<windows::Win32::Graphics::Direct3D11::ID3D11Device>,
    size: (u32, u32),
    decoder: Option<Backend>,
    ended: bool,
    kind: Decoder,
    /// Where reading last started, and whether a frame came since.
    from: i64,
    produced: bool,
}

impl NvdecReader {
    /// Opens the first video stream of `path` on the GPU behind `device`, with
    /// `kind`'s GPU decoder. Frames come out `size`, or at their own where 0.
    pub fn open(
        path: &Path,
        device: Option<&windows::Win32::Graphics::Direct3D11::ID3D11Device>,
        size: (u32, u32),
        kind: Decoder,
    ) -> Result<Self> {
        // No output type is set, so samples come as stored.
        let reader = Reader::open(path)?;
        let stream = reader
            .streams()
            .into_iter()
            .find(|s| matches!(s.kind, StreamKind::Video { .. }))
            .ok_or(Error::Unsupported("the file has no video".into()))?;
        let codec = codec_of(&stream.subtype).ok_or(Error::Unsupported("no GPU decoder for the video's codec".into()))?;
        let shown = match stream.kind {
            StreamKind::Video { width, height, .. } => reader.display_size(stream.index).unwrap_or((width, height)),
            _ => unreachable!(),
        };
        reader.select(&[stream.index])?;
        let device = device.cloned();
        let decoder = Some(Backend::new(kind, device.as_ref(), codec, size)?);
        Ok(Self { reader, stream: stream.index, codec, shown, device, size, decoder, ended: false, kind, from: 0, produced: false })
    }

    /// The picture's shown size, before any scaling.
    pub fn shown_size(&self) -> (u32, u32) {
        self.shown
    }

    /// Goes to the keyframe at or before `time` (100 ns).
    pub fn seek(&mut self, time: i64) -> Result<()> {
        self.reader.seek(time)?;
        // Nothing from before the seek may reference the new frames: NVDEC
        // gets a new parser, D3D11 forgets its pictures.
        match &mut self.decoder {
            Some(Backend::D3d11va(d)) => d.reset(),
            Some(Backend::Vp8(d)) => d.decoder.reset(),
            _ => {
                self.decoder = None;
                self.decoder = Some(Backend::new(Decoder::Nvdec, self.device.as_ref(), self.codec, self.size)?);
            }
        }
        self.ended = false;
        self.from = time;
        Ok(())
    }

    /// The next frame in display order, `None` at the end.
    pub fn read(&mut self) -> Result<Option<Nv12<'_>>> {
        if let Err(first) = self.fill() {
            let nvdec = matches!(self.decoder, Some(Backend::Nvdec(_)));
            if !(self.kind == Decoder::Auto && nvdec && !self.produced) {
                return Err(first);
            }
            // NVDEC turns some streams down only once it sees them, such as
            // 10-bit video: D3D11 takes over from where reading started.
            self.decoder = None;
            let backend = Backend::new(Decoder::D3d11va, self.device.as_ref(), self.codec, self.size)
                .map_err(|second| Error::Unsupported(format!("{first}; {second}")))?;
            self.decoder = Some(backend);
            self.reader.seek(self.from)?;
            self.ended = false;
            self.fill()?;
        }
        let decoder = self.decoder.as_mut().ok_or(Error::Unsupported("no decoder".into()))?;
        self.produced |= decoder.ready();
        Ok(decoder.receive())
    }

    /// Feeds the decoder until a frame is ready or the stream ends.
    fn fill(&mut self) -> Result<()> {
        let decoder = self.decoder.as_mut().ok_or(Error::Unsupported("no decoder".into()))?;
        while !decoder.ready() {
            if self.ended {
                return Ok(());
            }
            match self.reader.read(self.stream)? {
                Some(sample) => reader::with_data(&sample.sample, |data| decoder.send(data, sample.time, false))??,
                None => {
                    self.ended = true;
                    decoder.send(&[], 0, true)?;
                }
            }
        }
        Ok(())
    }
}

/// A file's video decoded on the GPU into BGRA pictures, for showing it where
/// Media Foundation has no decoder: NVDEC on NVIDIA GPUs, D3D11 video
/// decoding for HEVC on the others.
pub struct NvdecFrames {
    reader: NvdecReader,
}

impl NvdecFrames {
    /// Opens the first video stream of `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        crate::mf::com_any();
        Ok(Self { reader: NvdecReader::open(path.as_ref(), None, (0, 0), Decoder::Auto)? })
    }

    /// The picture's size.
    pub fn size(&self) -> (u32, u32) {
        self.reader.shown_size()
    }

    /// Goes to the keyframe at or before `time`.
    pub fn seek(&mut self, time: std::time::Duration) -> Result<()> {
        self.reader.seek((time.as_nanos() / 100) as i64)
    }

    /// The next frame in display order and its time as the file gives it,
    /// `None` at the end.
    pub fn read(&mut self) -> Result<Option<(std::time::Duration, crate::Picture)>> {
        Ok(self.reader.read()?.map(|frame| {
            let time = std::time::Duration::from_nanos(frame.time.max(0) as u64 * 100);
            let pixels = bgra_of_nv12(frame.data, frame.width, frame.height);
            (time, crate::Picture { width: frame.width, height: frame.height, pixels })
        }))
    }
}

fn codec_of(subtype: &GUID) -> Option<VideoCodec> {
    match *subtype {
        s if s == MFVideoFormat_H264 => Some(VideoCodec::H264),
        s if s == MFVideoFormat_HEVC => Some(VideoCodec::Hevc),
        s if s == MFVideoFormat_AV1 => Some(VideoCodec::Av1),
        s if s == MFVideoFormat_VP80 => Some(VideoCodec::Vp8),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// NV12 frames of `path` from Media Foundation, without row padding.
    fn mf_frames(path: &Path, wanted: &[usize]) -> Vec<(i64, Vec<u8>)> {
        let reader = Reader::open(path).unwrap();
        let stream = reader.streams().into_iter().find(|s| matches!(s.kind, StreamKind::Video { .. })).unwrap();
        let (width, height) = match stream.kind {
            StreamKind::Video { width, height, .. } => reader.display_size(stream.index).unwrap_or((width, height)),
            _ => unreachable!(),
        };
        reader.select(&[stream.index]).unwrap();
        reader.video_as_nv12(stream.index).unwrap();
        let mut out = Vec::new();
        let mut index = 0;
        while let Some(decoded) = reader.read(stream.index).unwrap() {
            if wanted.contains(&index) {
                let data = reader::bytes(&decoded.sample).unwrap();
                let stride = unsafe {
                    use windows::Win32::Media::MediaFoundation::IMF2DBuffer;
                    let buffer: IMF2DBuffer = decoded.sample.GetBufferByIndex(0).unwrap().cast().unwrap();
                    let (mut line, mut pitch) = (std::ptr::null_mut(), 0);
                    buffer.Lock2D(&mut line, &mut pitch).unwrap();
                    buffer.Unlock2D().unwrap();
                    pitch as usize
                };
                let (w, h) = (width as usize, height as usize);
                // The contiguous copy may drop the padding Lock2D reports;
                // then rows are the narrowest that fill the buffer exactly.
                let stride = if data.len() < stride * h * 3 / 2 {
                    (w..=stride).find(|s| (data.len() * 2).is_multiple_of(3 * s) && (h..h + 16).contains(&(data.len() * 2 / (3 * s)))).unwrap()
                } else {
                    stride
                };
                let rows = data.len() / stride * 2 / 3;
                let mut frame = Vec::with_capacity(w * h * 3 / 2);
                for row in 0..h {
                    frame.extend_from_slice(&data[row * stride..row * stride + w]);
                }
                for row in 0..h / 2 {
                    let at = (rows + row) * stride;
                    frame.extend_from_slice(&data[at..at + w]);
                }
                out.push((decoded.time, frame));
            }
            index += 1;
        }
        out
    }

    /// The GPU decoder TC_DECODER names: `d3d11va`, or NVDEC.
    fn gpu_decoder() -> Decoder {
        match std::env::var("TC_DECODER").as_deref() {
            Ok("d3d11va") => Decoder::D3d11va,
            _ => Decoder::Nvdec,
        }
    }

    /// Decodes the files in TC_DEC_DIR on the GPU and compares frames with Media Foundation's.
    #[test]
    #[ignore = "needs a GPU decoder and TC_DEC_DIR"]
    fn matches_media_foundation() {
        crate::mf::com_any();
        let dir = std::path::PathBuf::from(std::env::var("TC_DEC_DIR").unwrap());
        let wanted = [0, 1, 2, 3, 100, 599];
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let started = std::time::Instant::now();
            let mut reader = NvdecReader::open(&path, None, (0, 0), gpu_decoder()).unwrap();
            let (mut count, mut last, mut kept) = (0usize, i64::MIN, Vec::new());
            let mut size = (0, 0);
            while let Some(frame) = reader.read().unwrap() {
                assert!(frame.time > last, "{}: time {} after {last}", path.display(), frame.time);
                last = frame.time;
                size = (frame.width, frame.height);
                if wanted.contains(&count) {
                    kept.push((frame.time, frame.data.to_vec()));
                }
                count += 1;
            }
            let took = started.elapsed().as_secs_f64();
            let reference = mf_frames(&path, &wanted);
            let same: Vec<String> = kept
                .iter()
                .zip(&reference)
                .map(|((t, a), (u, b))| {
                    let differ = a.iter().zip(b).filter(|(x, y)| x != y).count();
                    format!("{}/{} {differ}", t, u)
                })
                .collect();
            eprintln!(
                "{}: {count} frames {}x{} in {took:.2}s ({:.0} fps); time/mf-time differing bytes: {same:?}",
                path.file_name().unwrap().to_string_lossy(),
                size.0,
                size.1,
                count as f64 / took
            );
        }
    }

    /// Thumbnails and exports of the files in TC_DEC_DIR through both decoders.
    #[test]
    #[ignore = "needs a GPU decoder and TC_DEC_DIR"]
    fn thumbnails_and_exports_like_media_foundation() {
        crate::mf::com_any();
        let dir = std::path::PathBuf::from(std::env::var("TC_DEC_DIR").unwrap());
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                continue;
            }
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            for at in [0, 1500, 60_000] {
                let at = std::time::Duration::from_millis(at);
                let a = crate::media::thumbnail_with(&path, at, 320, Decoder::MediaFoundation).unwrap();
                let b = crate::media::thumbnail_with(&path, at, 320, gpu_decoder()).unwrap();
                let diff = if (a.width, a.height) == (b.width, b.height) {
                    a.pixels.iter().zip(&b.pixels).map(|(x, y)| x.abs_diff(*y) as f64).sum::<f64>() / a.pixels.len() as f64
                } else {
                    f64::NAN
                };
                eprintln!("{name} thumb {at:?}: {}x{} / {}x{} mean diff {diff:.2}", a.width, a.height, b.width, b.height);
            }
            let cut = std::time::Duration::from_millis(3_250)..std::time::Duration::from_millis(14_500);
            let mut sizes = Vec::new();
            for decoder in [Decoder::MediaFoundation, gpu_decoder()] {
                let target = out.join(format!("{name}.{decoder:?}.mp4"));
                let stats = crate::Export::new(&path, &target).range(cut.clone()).decoder(decoder).run(|_| true).unwrap();
                let bytes = std::fs::read(&target).unwrap();
                eprintln!("{name} export {decoder:?}: {} frames {:.1}x, {} bytes", stats.frames, stats.speed, bytes.len());
                sizes.push(bytes);
            }
            eprintln!("{name} exports identical: {}", sizes[0] == sizes[1]);
        }
    }

    /// 10-bit HEVC in TC_HEVC10_DIR, which NVDEC turns down, still reads
    /// through D3D11, after a seek too.
    #[test]
    #[ignore = "needs a GPU and TC_HEVC10_DIR"]
    fn reads_10_bit_through_d3d11() {
        let dir = std::path::PathBuf::from(std::env::var("TC_HEVC10_DIR").unwrap());
        let mut frames = NvdecFrames::open(dir.join("sdr10.mp4")).unwrap();
        let mut count = 0;
        while frames.read().unwrap().is_some() {
            count += 1;
        }
        frames.seek(std::time::Duration::from_secs(1)).unwrap();
        let (time, picture) = frames.read().unwrap().unwrap();
        eprintln!("{count} frames, then {time:?} after a seek, {}x{}", picture.width, picture.height);
        assert_eq!(count, 60);
        assert_eq!((picture.width, picture.height), (640, 360));
    }
}
