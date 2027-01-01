//! Decoding without Media Foundation's decoders, for video it has none for,
//! such as HEVC without its Store extension: NVDEC on NVIDIA GPUs, D3D11
//! video decoding on the others, and the CPU where the GPU can't. Media
//! Foundation still reads the file; its samples come compressed.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::Path;

use windows::core::{Interface, GUID};
use windows::Win32::Media::MediaFoundation::{
    MFVideoFormat_AV1, MFVideoFormat_H264, MFVideoFormat_HEVC, MFVideoFormat_MPEG2, MFVideoFormat_MPG1,
    MFVideoFormat_VP80, MFVideoFormat_VP90,
};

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
    fn tc_nvdec_receive(
        session: *mut Session,
        data: *mut *const u8,
        width: *mut u32,
        height: *mut u32,
        shown: *mut u32,
        colour: *mut c_int,
        time: *mut i64,
    ) -> c_int;
    fn tc_nvdec_close(session: *mut Session);
}

/// Which decoder reads the video, for exports and the media tools, and
/// which one a [`VideoDecoder`](crate::VideoDecoder) uses: there only
/// `Auto`, `D3d11va` (the GPU alone) and `Cpu`, see
/// [`VideoDecoder::with_decoder`](crate::VideoDecoder::with_decoder).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Decoder {
    /// The crate's demuxer and [`VideoDecoder`](crate::VideoDecoder), as
    /// [`D3d11va`](Self::D3d11va); Media Foundation for files the demuxer
    /// doesn't read, such as ASF, or video it has no decoder for,
    /// then NVDEC, D3D11 and the CPU for what Media Foundation reads but
    /// doesn't decode.
    #[default]
    Auto,
    /// Media Foundation only.
    MediaFoundation,
    /// NVIDIA GPUs only: H.264, HEVC and AV1, 8-bit 4:2:0, in files Media
    /// Foundation reads. Frames pass through system memory on their way to
    /// the encoder.
    Nvdec,
    /// The crate's demuxer, then D3D11 video decoding on any GPU: H.264
    /// (8-bit 4:2:0, progressive), HEVC (Main and Main 10), VP8, VP9
    /// (profile 0), AV1 (Main) and MPEG-1/MPEG-2 (4:2:0); then the CPU for
    /// what the GPU doesn't decode, ProRes always. Frames stay on the GPU.
    D3d11va,
    /// The CPU only, with the decoders of [`VideoDecoder::cpu`](crate::VideoDecoder::cpu):
    /// this crate's own for H.264, HEVC, VP8, VP9, AV1, MPEG-2 and ProRes.
    Cpu,
}

/// A decoded NV12 frame, `width` x `height` pixels: the luma rows, then
/// half as many chroma rows, each `width` bytes made even, in an even number
/// of rows. An odd side has one more column or row in the data.
pub(crate) struct Nv12<'a> {
    pub time: i64,
    pub width: u32,
    pub height: u32,
    /// Colour matrix as ITU-T H.273 numbers it, and whether the samples
    /// are full range.
    pub matrix: u8,
    pub full_range: bool,
    pub data: &'a [u8],
}

impl Nv12<'_> {
    /// Bytes from one row to the next.
    pub fn stride(&self) -> u32 {
        self.width.next_multiple_of(2)
    }

    /// Rows of luma in the data.
    pub fn rows(&self) -> u32 {
        self.height.next_multiple_of(2)
    }

    /// The picture as BGRA rows of `width` pixels.
    pub fn bgra(&self) -> Vec<u8> {
        bgra_of_nv12(self.data, (self.width, self.height), self.matrix, self.full_range)
    }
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
            VideoCodec::Mpeg2 => return Err(Error::Unsupported("NVDEC isn't used for MPEG-2 here".into())),
            VideoCodec::ProRes => return Err(Error::Unsupported("NVDEC has no ProRes".into())),
            VideoCodec::Mjpeg => return Err(Error::Unsupported("NVDEC isn't used for Motion JPEG here".into())),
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
        let (mut shown, mut colour) = ([0u32; 2], [0 as c_int; 2]);
        // SAFETY: The frame's bytes stay valid until the next send, which needs `&mut self`.
        unsafe {
            let (shown_ptr, colour_ptr) = (shown.as_mut_ptr(), colour.as_mut_ptr());
            if tc_nvdec_receive(self.session, &mut data, &mut width, &mut height, shown_ptr, colour_ptr, &mut time) == 0 {
                return None;
            }
            let data = std::slice::from_raw_parts(data, width as usize * height as usize * 3 / 2);
            // The data is the shown size made even.
            let [w, h] = shown;
            let fits = (w.next_multiple_of(2), h.next_multiple_of(2)) == (width, height);
            let (width, height) = if fits { (w, h) } else { (width, height) };
            // 0 is no matrix, which 4:2:0 can't have: the stream said nothing.
            let matrix = match colour[0] {
                0 => 2,
                m => m as u8,
            };
            Some(Nv12 { time, width, height, matrix, full_range: colour[1] != 0, data })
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

/// A CPU decoder, frames scaled like the GPU decoders'.
pub(crate) struct Cpu {
    decoder: Box<dyn crate::video_decode::Backend>,
    size: (u32, u32),
    /// A frame taken to see whether one is ready.
    held: Option<crate::video_decode::DecodedFrame>,
    shown: Vec<u8>,
    /// For MPEG-2, whose samples may split pictures: gathers whole ones.
    pictures: Option<Box<crate::mpeg2::Packetizer>>,
}

impl Cpu {
    fn new(codec: VideoCodec, size: (u32, u32)) -> Result<Self> {
        let pictures = (codec == VideoCodec::Mpeg2).then(|| Box::new(crate::mpeg2::Packetizer::new()));
        Ok(Self { decoder: crate::video_decode::cpu(codec)?, size, held: None, shown: Vec::new(), pictures })
    }

    fn send(&mut self, data: &[u8], time: i64, end: bool) -> Result<()> {
        let Some(pictures) = &mut self.pictures else {
            return if end { self.decoder.flush() } else { self.decoder.decode(data, time) };
        };
        if end {
            pictures.finish();
        } else {
            pictures.push(data, Some(time), None);
        }
        while let Some(p) = pictures.next() {
            self.decoder.decode(&p.data, p.pts)?;
        }
        if end { self.decoder.flush() } else { Ok(()) }
    }

    fn ready(&mut self) -> bool {
        if self.held.is_none() {
            self.held = self.decoder.receive();
        }
        self.held.is_some()
    }

    fn reset(&mut self) {
        self.decoder.reset();
        self.held = None;
        if let Some(pictures) = &mut self.pictures {
            pictures.reset();
        }
    }

    fn receive(&mut self) -> Option<Nv12<'_>> {
        let f = self.held.take().or_else(|| self.decoder.receive())?;
        // 8-bit, HDR tone mapped to BT.709.
        let nv12 = crate::video_decode::nv12(&f);
        let (w, h) = match self.size {
            (0, 0) => (f.width, f.height),
            size => size,
        };
        let even = (w.next_multiple_of(2), h.next_multiple_of(2));
        self.shown =
            if even == (f.width, f.height) { nv12.into_owned() } else { scale_nv12(&nv12, f.width, f.height, even.0, even.1) };
        let (matrix, full_range) = if f.is_hdr() { (1, false) } else { (f.matrix, f.full_range) };
        Some(Nv12 { time: f.time, width: w, height: h, matrix, full_range, data: &self.shown })
    }
}

/// The decoder behind a [`NvdecReader`].
pub(crate) enum Backend {
    Nvdec(Nvdec),
    D3d11va(Box<D3d11va>),
    Cpu(Box<Cpu>),
}

impl Backend {
    /// What `kind` tries in turn.
    fn order(kind: Decoder) -> &'static [Decoder] {
        match kind {
            Decoder::Auto => &[Decoder::Nvdec, Decoder::D3d11va, Decoder::Cpu],
            Decoder::Nvdec | Decoder::MediaFoundation => &[Decoder::Nvdec],
            Decoder::D3d11va => &[Decoder::D3d11va, Decoder::Cpu],
            Decoder::Cpu => &[Decoder::Cpu],
        }
    }

    /// `kind`'s decoder alone: NVDEC, D3D11 or the CPU.
    pub(crate) fn new(
        kind: Decoder,
        device: Option<&windows::Win32::Graphics::Direct3D11::ID3D11Device>,
        codec: VideoCodec,
        size: (u32, u32),
    ) -> Result<Self> {
        let order = Self::order(kind);
        Self::first(&order[..1], device, codec, size).map(|(backend, _)| backend)
    }

    /// The first of `order` that opens, and what follows it there.
    fn first(
        order: &'static [Decoder],
        device: Option<&windows::Win32::Graphics::Direct3D11::ID3D11Device>,
        codec: VideoCodec,
        size: (u32, u32),
    ) -> Result<(Self, &'static [Decoder])> {
        let mut reasons = Vec::new();
        for (i, kind) in order.iter().enumerate() {
            let opened = match kind {
                Decoder::Nvdec => Nvdec::new(device, codec, size).map(Self::Nvdec),
                Decoder::D3d11va => D3d11va::new(device, codec, size).map(|d| Self::D3d11va(Box::new(d))),
                _ => Cpu::new(codec, size).map(|d| Self::Cpu(Box::new(d))),
            };
            match opened {
                Ok(backend) => return Ok((backend, &order[i + 1..])),
                Err(err) => reasons.push(err.to_string()),
            }
        }
        Err(Error::Unsupported(reasons.join("; ")))
    }

    pub(crate) fn send(&mut self, data: &[u8], time: i64, end: bool) -> Result<()> {
        match self {
            Self::Nvdec(d) => d.send(data, time, end),
            Self::D3d11va(d) => d.send(data, time, end),
            Self::Cpu(d) => d.send(data, time, end),
        }
    }

    fn ready(&mut self) -> bool {
        match self {
            Self::Nvdec(d) => d.ready(),
            Self::D3d11va(d) => d.ready(),
            Self::Cpu(d) => d.ready(),
        }
    }

    pub(crate) fn receive(&mut self) -> Option<Nv12<'_>> {
        match self {
            Self::Nvdec(d) => d.receive(),
            Self::D3d11va(d) => d.receive(),
            Self::Cpu(d) => d.receive(),
        }
    }
}

/// The video stream of a file, read by Media Foundation and decoded by NVDEC,
/// D3D11 or the CPU.
pub(crate) struct NvdecReader {
    reader: Reader,
    stream: u32,
    codec: VideoCodec,
    /// The picture's shown size.
    shown: (u32, u32),
    device: Option<windows::Win32::Graphics::Direct3D11::ID3D11Device>,
    size: (u32, u32),
    decoder: Option<Backend>,
    /// What takes over, in turn, if the decoder turns the stream down
    /// before its first frame.
    next: &'static [Decoder],
    ended: bool,
    /// Where reading last started, and whether a frame came since.
    from: i64,
    produced: bool,
}

impl NvdecReader {
    /// Opens the first video stream of `path` with `kind`'s decoders, on the
    /// GPU behind `device`. Frames come out `size`, or at their own where 0.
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
        let codec = codec_of(&stream.subtype)
            .ok_or(Error::Unsupported("no decoder of the crate's for the video's codec".into()))?;
        let shown = match stream.kind {
            StreamKind::Video { width, height, .. } => reader.display_size(stream.index).unwrap_or((width, height)),
            _ => unreachable!(),
        };
        reader.select(&[stream.index])?;
        let device = device.cloned();
        let (decoder, next) = Backend::first(Backend::order(kind), device.as_ref(), codec, size)?;
        Ok(Self {
            reader,
            stream: stream.index,
            codec,
            shown,
            device,
            size,
            decoder: Some(decoder),
            next,
            ended: false,
            from: 0,
            produced: false,
        })
    }

    /// The picture's shown size, before any scaling.
    pub fn shown_size(&self) -> (u32, u32) {
        self.shown
    }

    /// Goes to the keyframe at or before `time` (100 ns).
    pub fn seek(&mut self, time: i64) -> Result<()> {
        self.reader.seek(time)?;
        // Nothing from before the seek may reference the new frames: NVDEC
        // gets a new parser, the others forget their pictures.
        match &mut self.decoder {
            Some(Backend::D3d11va(d)) => d.reset(),
            Some(Backend::Cpu(d)) => d.reset(),
            _ => {
                self.decoder = None;
                self.decoder = Some(Backend::Nvdec(Nvdec::new(self.device.as_ref(), self.codec, self.size)?));
            }
        }
        self.ended = false;
        self.from = time;
        Ok(())
    }

    /// The next frame in display order, `None` at the end.
    pub fn read(&mut self) -> Result<Option<Nv12<'_>>> {
        while let Err(first) = self.fill() {
            if self.produced || self.next.is_empty() {
                return Err(first);
            }
            // Decoders turn some streams down only once they see them, such
            // as NVDEC 10-bit video: the next takes over from where reading
            // started.
            self.decoder = None;
            let (backend, next) = Backend::first(self.next, self.device.as_ref(), self.codec, self.size)
                .map_err(|second| Error::Unsupported(format!("{first}; {second}")))?;
            self.decoder = Some(backend);
            self.next = next;
            self.reader.seek(self.from)?;
            self.ended = false;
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

/// A file's video decoded into BGRA pictures without Media Foundation's
/// decoders, for showing it where Media Foundation has none: NVDEC on NVIDIA
/// GPUs, D3D11 video decoding on the others, and the CPU where the GPU can't.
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
            (time, crate::Picture { width: frame.width, height: frame.height, pixels: frame.bgra() })
        }))
    }
}

pub(crate) fn codec_of(subtype: &GUID) -> Option<VideoCodec> {
    match *subtype {
        s if s == MFVideoFormat_H264 => Some(VideoCodec::H264),
        s if s == MFVideoFormat_HEVC => Some(VideoCodec::Hevc),
        s if s == MFVideoFormat_AV1 => Some(VideoCodec::Av1),
        s if s == MFVideoFormat_VP80 => Some(VideoCodec::Vp8),
        s if s == MFVideoFormat_VP90 => Some(VideoCodec::Vp9),
        s if s == MFVideoFormat_MPEG2 || s == MFVideoFormat_MPG1 => Some(VideoCodec::Mpeg2),
        s if crate::prores::PROFILES.iter().any(|(code, _)| s == fourcc_subtype(code) || s == mp4_subtype(code)) => {
            Some(VideoCodec::ProRes)
        }
        _ => None,
    }
}

/// The Media Foundation subtype of a four-character code.
pub(crate) fn fourcc_subtype(code: &[u8; 4]) -> GUID {
    GUID::from_values(u32::from_le_bytes(*code), 0, 0x10, [0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71])
}

/// The subtype the MPEG-4 source gives a sample entry it has no decoder
/// for: `MFMPEG4Format_Base` with the entry's code.
fn mp4_subtype(code: &[u8; 4]) -> GUID {
    GUID::from_values(u32::from_be_bytes(*code), 0x767a, 0x494d, [0xb4, 0x78, 0xf2, 0x9d, 0x25, 0xdc, 0x90, 0x37])
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The first frame of `units` through `backend`.
    pub(crate) fn first(backend: &mut Backend, units: &[Vec<u8>]) -> (u32, u32, u32, u32, u8, Vec<u8>, Vec<u8>) {
        for (i, unit) in units.iter().enumerate() {
            backend.send(unit, i as i64, false).unwrap();
            if backend.ready() {
                break;
            }
        }
        backend.send(&[], 0, true).unwrap();
        let f = backend.receive().unwrap();
        (f.width, f.height, f.stride(), f.rows(), f.matrix, f.data.to_vec(), f.bgra())
    }

    /// Frames asked for at an odd size come at that size, in the colours
    /// the stream gives: BT.601 for VP8.
    #[test]
    fn cpu_frames_keep_odd_sizes() {
        let units: Vec<Vec<u8>> =
            crate::webp::vp8::tests::ivf(crate::vp8dec::tests::CLIP).into_iter().map(<[u8]>::to_vec).collect();
        let (mut backend, _) = Backend::first(Backend::order(Decoder::Cpu), None, VideoCodec::Vp8, (61, 35)).unwrap();
        let (width, height, stride, rows, matrix, data, bgra) = first(&mut backend, &units);
        assert_eq!((width, height, stride, rows, matrix), (61, 35, 62, 36, 6));
        assert_eq!(data.len(), 62 * 36 * 3 / 2);
        let mut expected = Vec::new();
        crate::frame::nv12_to_bgra(&data, 62, (61, 35), 6, false, &mut expected);
        assert_eq!(bgra, expected);
    }

    /// MPEG-2 samples that split pictures give the frames whole ones do.
    #[test]
    fn cpu_gathers_mpeg2_pictures() {
        let whole = mpeg2_frames(Decoder::Cpu, crate::mpeg2dec::tests::CLIP, usize::MAX);
        assert_eq!(whole.len(), 16);
        assert!(whole.iter().all(|f| (f.0, f.1) == (64, 48)));
        assert!(mpeg2_frames(Decoder::Cpu, crate::mpeg2dec::tests::CLIP, 100) == whole);
    }

    /// The GPU's too, on the clip's 4:2:0 part.
    #[test]
    #[ignore = "needs a GPU"]
    fn gpu_gathers_mpeg2_pictures() {
        let clip = crate::mpeg2dec::tests::CLIP;
        let second = (4..clip.len() - 4).find(|&i| clip[i..i + 4] == [0, 0, 1, 0xb3]).unwrap();
        let whole = mpeg2_frames(Decoder::D3d11va, &clip[..second], usize::MAX);
        assert_eq!(whole.len(), 8);
        assert!(mpeg2_frames(Decoder::D3d11va, &clip[..second], 100) == whole);
    }

    fn mpeg2_frames(decoder: Decoder, clip: &[u8], piece: usize) -> Vec<(u32, u32, Vec<u8>)> {
        let (mut backend, _) = Backend::first(Backend::order(decoder), None, VideoCodec::Mpeg2, (0, 0)).unwrap();
        assert_eq!(matches!(backend, Backend::Cpu(_)), decoder == Decoder::Cpu);
        let mut out = Vec::new();
        for (i, data) in clip.chunks(piece).chain([&[][..]]).enumerate() {
            backend.send(data, i as i64 * 400_000, data.is_empty()).unwrap();
            while let Some(f) = backend.receive() {
                out.push((f.width, f.height, f.data.to_vec()));
            }
        }
        out
    }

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

    /// The decoder TC_DECODER names: `d3d11va`, `cpu`, or NVDEC.
    fn gpu_decoder() -> Decoder {
        match std::env::var("TC_DECODER").as_deref() {
            Ok("d3d11va") => Decoder::D3d11va,
            Ok("cpu") => Decoder::Cpu,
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
