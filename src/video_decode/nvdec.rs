//! NVDEC on NVIDIA GPUs, whose driver has no VA-API: its libcuda and
//! libnvcuvid, loaded at run time, with NVIDIA's bitstream parser putting
//! pictures in display order. Pictures are copied out of video memory.
//! Bound from NVIDIA's headers in `vendor/nvdec` (`dynlink_cuviddec.h`,
//! `dynlink_nvcuvid.h`, MIT; the notice is in each header) and the CUDA
//! driver API documentation.

use std::collections::VecDeque;
use std::ffi::{c_int, c_uint, c_ulong, c_void};
use std::sync::OnceLock;

use super::nal::{NalDecoder, Units};
use super::{Backend, DecodedFrame};
use crate::bitstream::{av1_key, av1_signal, Signal};
use crate::error::{Error, Result};
use crate::{vp9, VideoCodec};

/// The first of `names` the system has.
fn open(names: &[&str]) -> Option<libloading::Library> {
    // SAFETY: Loading the driver's libraries runs only their own initialisers.
    names.iter().find_map(|name| unsafe { libloading::Library::new(name) }.ok())
}

/// Takes functions from a library by name; `?` on any that is missing.
macro_rules! symbols {
    ($library:expr, $ty:ident { $($field:ident: $name:literal),* $(,)? }) => {
        $ty { $($field: *$library.get(concat!($name, "\0").as_bytes()).ok()?,)* }
    };
}

type Status = c_int;
type Context = *mut c_void;
type Handle = *mut c_void;

const CODEC_H264: c_int = 4;
const CODEC_HEVC: c_int = 8;
const CODEC_VP9: c_int = 10;
const CODEC_AV1: c_int = 11;
const CHROMA_420: c_int = 1;
const SURFACE_NV12: c_int = 0;
const SURFACE_P016: c_int = 1;
const DEINTERLACE_WEAVE: c_int = 0;
const DEINTERLACE_ADAPTIVE: c_int = 2;
const CREATE_PREFER_CUVID: c_ulong = 4;
const PACKET_END_OF_STREAM: c_ulong = 1;
const PACKET_TIMESTAMP: c_ulong = 2;
const PACKET_END_OF_PICTURE: c_ulong = 8;
const MEMORY_HOST: c_int = 1;
const MEMORY_DEVICE: c_int = 2;

/// `CUVIDEOFORMAT`.
#[repr(C)]
struct VideoFormat {
    codec: c_int,
    frame_rate: [c_uint; 2],
    progressive_sequence: u8,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    min_num_decode_surfaces: u8,
    coded_width: c_uint,
    coded_height: c_uint,
    /// Left, top, right, bottom.
    display_area: [c_int; 4],
    chroma_format: c_int,
    bitrate: c_uint,
    display_aspect_ratio: [c_int; 2],
    /// `video_format:3, video_full_range_flag:1`, then primaries, transfer
    /// and matrix.
    video_signal_description: [u8; 4],
    seqhdr_data_length: c_uint,
}

/// `CUVIDPARSERDISPINFO`.
#[repr(C)]
struct DisplayInfo {
    picture_index: c_int,
    progressive_frame: c_int,
    top_field_first: c_int,
    repeat_first_field: c_int,
    timestamp: i64,
}

/// `CUVIDSOURCEDATAPACKET`.
#[repr(C)]
struct Packet {
    flags: c_ulong,
    payload_size: c_ulong,
    payload: *const u8,
    timestamp: i64,
}

/// `CUVIDPARSERPARAMS`.
#[repr(C)]
struct ParserParams {
    codec: c_int,
    max_num_decode_surfaces: c_uint,
    clock_rate: c_uint,
    error_threshold: c_uint,
    max_display_delay: c_uint,
    /// `bAnnexb:1`, the rest reserved.
    annex_b: c_uint,
    reserved1: [c_uint; 4],
    user_data: *mut c_void,
    sequence: Option<unsafe extern "C" fn(*mut c_void, *mut VideoFormat) -> c_int>,
    decode: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int>,
    display: Option<unsafe extern "C" fn(*mut c_void, *mut DisplayInfo) -> c_int>,
    operating_point: *mut c_void,
    sei: *mut c_void,
    reserved2: [*mut c_void; 5],
    ext_video_info: *mut c_void,
}

/// `CUVIDDECODECAPS`.
#[repr(C)]
struct DecodeCaps {
    codec: c_int,
    chroma_format: c_int,
    bit_depth_minus8: c_uint,
    reserved1: [c_uint; 3],
    supported: u8,
    engines: u8,
    output_format_mask: u16,
    max_width: c_uint,
    max_height: c_uint,
    max_mb_count: c_uint,
    min_width: u16,
    min_height: u16,
    histogram: u8,
    counter_bit_depth: u8,
    max_histogram_bins: u16,
    reserved3: [c_uint; 10],
}

/// `CUVIDDECODECREATEINFO`.
#[repr(C)]
struct CreateInfo {
    width: c_ulong,
    height: c_ulong,
    num_decode_surfaces: c_ulong,
    codec: c_int,
    chroma_format: c_int,
    creation_flags: c_ulong,
    bit_depth_minus8: c_ulong,
    intra_decode_only: c_ulong,
    max_width: c_ulong,
    max_height: c_ulong,
    reserved1: c_ulong,
    /// Left, top, right, bottom.
    display_area: [i16; 4],
    output_format: c_int,
    deinterlace_mode: c_int,
    target_width: c_ulong,
    target_height: c_ulong,
    num_output_surfaces: c_ulong,
    lock: *mut c_void,
    target_rect: [i16; 4],
    enable_histogram: c_ulong,
    reserved2: [c_ulong; 4],
}

/// `CUVIDPROCPARAMS`.
#[repr(C)]
struct ProcParams {
    progressive_frame: c_int,
    second_field: c_int,
    top_field_first: c_int,
    unpaired_field: c_int,
    reserved_flags: c_uint,
    reserved_zero: c_uint,
    raw_input: u64,
    raw_input_pitch: c_uint,
    raw_input_format: c_uint,
    raw_output: u64,
    raw_output_pitch: c_uint,
    reserved1: c_uint,
    output_stream: *mut c_void,
    reserved: [c_uint; 46],
    histogram: *mut u64,
    reserved2: [*mut c_void; 1],
}

/// `CUDA_MEMCPY2D`.
#[repr(C)]
struct Copy2d {
    src_x_in_bytes: usize,
    src_y: usize,
    src_memory_type: c_int,
    src_host: *const c_void,
    src_device: u64,
    src_array: *mut c_void,
    src_pitch: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_memory_type: c_int,
    dst_host: *mut c_void,
    dst_device: u64,
    dst_array: *mut c_void,
    dst_pitch: usize,
    width_in_bytes: usize,
    height: usize,
}

// The sizes and offsets GCC gives the headers' structs on x86-64 Linux.
#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<VideoFormat>() == 64 && offset_of!(VideoFormat, chroma_format) == 40);
    assert!(offset_of!(VideoFormat, video_signal_description) == 56);
    assert!(size_of::<DisplayInfo>() == 24 && size_of::<Packet>() == 32 && offset_of!(Packet, timestamp) == 24);
    assert!(size_of::<ParserParams>() == 136 && offset_of!(ParserParams, user_data) == 40);
    assert!(offset_of!(ParserParams, display) == 64 && offset_of!(ParserParams, ext_video_info) == 128);
    assert!(size_of::<DecodeCaps>() == 88 && offset_of!(DecodeCaps, max_width) == 28 && offset_of!(DecodeCaps, min_width) == 40);
    assert!(size_of::<CreateInfo>() == 176 && offset_of!(CreateInfo, display_area) == 80);
    assert!(offset_of!(CreateInfo, target_width) == 96 && offset_of!(CreateInfo, lock) == 120);
    assert!(size_of::<ProcParams>() == 264 && offset_of!(ProcParams, output_stream) == 56 && offset_of!(ProcParams, histogram) == 248);
    assert!(size_of::<Copy2d>() == 128 && offset_of!(Copy2d, src_device) == 32 && offset_of!(Copy2d, dst_host) == 80);
};

/// Plain data, all zero being its empty state.
macro_rules! zeroed {
    ($($ty:ty),*) => {$(
        impl Default for $ty {
            fn default() -> Self {
                // SAFETY: Integers, null pointers and `None` functions.
                unsafe { std::mem::zeroed() }
            }
        }
    )*};
}
zeroed!(ParserParams, DecodeCaps, CreateInfo, ProcParams, Copy2d);

struct Cuda {
    init: unsafe extern "C" fn(c_uint) -> Status,
    device_get: unsafe extern "C" fn(*mut c_int, c_int) -> Status,
    retain: unsafe extern "C" fn(*mut Context, c_int) -> Status,
    release: unsafe extern "C" fn(c_int) -> Status,
    push: unsafe extern "C" fn(Context) -> Status,
    pop: unsafe extern "C" fn(*mut Context) -> Status,
    copy: unsafe extern "C" fn(*const Copy2d) -> Status,
}

struct Cuvid {
    caps: unsafe extern "C" fn(*mut DecodeCaps) -> Status,
    create_decoder: unsafe extern "C" fn(*mut Handle, *mut CreateInfo) -> Status,
    destroy_decoder: unsafe extern "C" fn(Handle) -> Status,
    decode: unsafe extern "C" fn(Handle, *mut c_void) -> Status,
    map: unsafe extern "C" fn(Handle, c_int, *mut u64, *mut c_uint, *mut ProcParams) -> Status,
    unmap: unsafe extern "C" fn(Handle, u64) -> Status,
    create_parser: unsafe extern "C" fn(*mut Handle, *mut ParserParams) -> Status,
    parse: unsafe extern "C" fn(Handle, *mut Packet) -> Status,
    destroy_parser: unsafe extern "C" fn(Handle) -> Status,
}

struct Api {
    cuda: Cuda,
    cuvid: Cuvid,
    _libraries: [libloading::Library; 2],
}

/// The driver's functions, loaded and CUDA started once.
fn api() -> Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(load).as_ref().map_err(|why| Error::Unsupported(why.clone()))
}

fn load() -> std::result::Result<Api, String> {
    let cuda_library = open(&["libcuda.so.1"]).ok_or("no NVIDIA driver (libcuda.so.1)")?;
    let cuvid_library = open(&["libnvcuvid.so.1"]).ok_or("no NVIDIA video decoder (libnvcuvid.so.1)")?;
    // SAFETY: The signatures match NVIDIA's headers.
    let cuda = unsafe {
        (|| {
            Some(symbols!(cuda_library, Cuda {
                init: "cuInit",
                device_get: "cuDeviceGet",
                retain: "cuDevicePrimaryCtxRetain",
                release: "cuDevicePrimaryCtxRelease_v2",
                push: "cuCtxPushCurrent_v2",
                pop: "cuCtxPopCurrent_v2",
                copy: "cuMemcpy2D_v2",
            }))
        })()
    }
    .ok_or("libcuda is too old")?;
    // SAFETY: As above.
    let cuvid = unsafe {
        (|| {
            Some(symbols!(cuvid_library, Cuvid {
                caps: "cuvidGetDecoderCaps",
                create_decoder: "cuvidCreateDecoder",
                destroy_decoder: "cuvidDestroyDecoder",
                decode: "cuvidDecodePicture",
                map: "cuvidMapVideoFrame64",
                unmap: "cuvidUnmapVideoFrame64",
                create_parser: "cuvidCreateVideoParser",
                parse: "cuvidParseVideoData",
                destroy_parser: "cuvidDestroyVideoParser",
            }))
        })()
    }
    .ok_or("libnvcuvid is too old")?;
    // SAFETY: Starts the driver API; no arguments but flags.
    let status = unsafe { (cuda.init)(0) };
    if status != 0 {
        return Err(format!("CUDA didn't start ({status})"));
    }
    Ok(Api { cuda, cuvid, _libraries: [cuda_library, cuvid_library] })
}

/// What a decoder was made for; another sequence like it keeps it.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    coded: (u32, u32),
    depth: u8,
    surfaces: u32,
    progressive: bool,
    /// Left and top of the visible picture, and its even size.
    crop: (i32, i32, u32, u32),
}

/// What the parser's callbacks share with the decoder.
struct State {
    api: &'static Api,
    decoder: Handle,
    shape: Option<Shape>,
    signal: Signal,
    ready: VecDeque<DecodedFrame>,
    error: Option<String>,
}

impl State {
    /// A new sequence: keeps the decoder when it fits, else makes another.
    /// The surfaces the parser is to use, which the decoder has.
    fn sequence(&mut self, f: &VideoFormat) -> std::result::Result<c_int, String> {
        let depth = f.bit_depth_luma_minus8 + 8;
        if f.chroma_format != CHROMA_420 || !matches!(depth, 8 | 10) || f.bit_depth_chroma_minus8 != f.bit_depth_luma_minus8 {
            return Err("only 8 and 10-bit 4:2:0 video decodes here".into());
        }
        let [left, top, right, bottom] = f.display_area;
        let (width, height) = (((right - left).max(2) as u32) & !1, ((bottom - top).max(2) as u32) & !1);
        let surfaces = (f.min_num_decode_surfaces as u32).max(1);
        let shape = Shape {
            coded: (f.coded_width, f.coded_height),
            depth,
            surfaces,
            progressive: f.progressive_sequence != 0,
            crop: (left, top, width, height),
        };
        let [video_format, primaries, transfer, matrix] = f.video_signal_description;
        self.signal = Signal { full_range: video_format & 0x08 != 0, primaries, transfer, matrix, ..Signal::default() };
        if !self.decoder.is_null() && self.shape == Some(shape) {
            return Ok(surfaces as c_int);
        }

        let mut caps = DecodeCaps { codec: f.codec, chroma_format: f.chroma_format, bit_depth_minus8: depth as c_uint - 8, ..Default::default() };
        // SAFETY: The caps are filled in; the parser's caller made the context current.
        let status = unsafe { (self.api.cuvid.caps)(&mut caps) };
        if status != 0 {
            return Err(format!("reading the decoder's limits failed ({status})"));
        }
        let format = if depth > 8 { SURFACE_P016 } else { SURFACE_NV12 };
        if caps.supported == 0 || caps.output_format_mask & (1 << format) == 0 {
            return Err(format!("this GPU can't decode {depth}-bit video of the codec"));
        }
        let (w, h) = shape.coded;
        if w > caps.max_width || h > caps.max_height || w < caps.min_width as u32 || h < caps.min_height as u32 || (w / 16) * (h / 16) > caps.max_mb_count {
            return Err(format!("this GPU doesn't decode {w}x{h} (at most {}x{})", caps.max_width, caps.max_height));
        }
        self.destroy();
        let mut info = CreateInfo {
            width: w as c_ulong,
            height: h as c_ulong,
            max_width: w as c_ulong,
            max_height: h as c_ulong,
            num_decode_surfaces: surfaces as c_ulong,
            codec: f.codec,
            chroma_format: f.chroma_format,
            creation_flags: CREATE_PREFER_CUVID,
            bit_depth_minus8: depth as c_ulong - 8,
            display_area: [left as i16, top as i16, (left + width as i32) as i16, (top + height as i32) as i16],
            output_format: format,
            deinterlace_mode: if shape.progressive { DEINTERLACE_WEAVE } else { DEINTERLACE_ADAPTIVE },
            target_width: width as c_ulong,
            target_height: height as c_ulong,
            num_output_surfaces: 2,
            ..Default::default()
        };
        // SAFETY: As above; the decoder is ours until destroyed.
        let status = unsafe { (self.api.cuvid.create_decoder)(&mut self.decoder, &mut info) };
        if status != 0 {
            self.decoder = std::ptr::null_mut();
            return Err(format!("making the decoder failed ({status})"));
        }
        self.shape = Some(shape);
        Ok(surfaces as c_int)
    }

    /// Copies a shown picture into memory.
    fn display(&mut self, info: &DisplayInfo) -> std::result::Result<(), String> {
        let Some(shape) = self.shape.filter(|_| !self.decoder.is_null()) else {
            return Err("a picture was shown before its sequence".into());
        };
        let mut params = ProcParams {
            progressive_frame: info.progressive_frame,
            top_field_first: info.top_field_first,
            unpaired_field: (info.repeat_first_field < 0) as c_int,
            ..Default::default()
        };
        let (mut frame, mut pitch) = (0, 0);
        // SAFETY: A picture the parser shows; unmapped below.
        let status = unsafe { (self.api.cuvid.map)(self.decoder, info.picture_index, &mut frame, &mut pitch, &mut params) };
        if status != 0 {
            return Err(format!("mapping a decoded picture failed ({status})"));
        }
        let (_, _, width, height) = shape.crop;
        let stride = width as usize * if shape.depth > 8 { 2 } else { 1 };
        let rows = height as usize;
        let mut data = vec![0u8; stride * rows * 3 / 2];
        // Chroma follows the luma rows of the output surface.
        let mut status = 0;
        for (offset, at, rows) in [(0, 0, rows), (pitch as u64 * rows as u64, stride * rows, rows / 2)] {
            let copy = Copy2d {
                src_memory_type: MEMORY_DEVICE,
                src_device: frame + offset,
                src_pitch: pitch as usize,
                dst_memory_type: MEMORY_HOST,
                dst_host: data[at..].as_mut_ptr().cast(),
                dst_pitch: stride,
                width_in_bytes: stride,
                height: rows,
                ..Default::default()
            };
            if status == 0 {
                // SAFETY: Both areas hold `rows` rows of `stride` bytes.
                status = unsafe { (self.api.cuda.copy)(&copy) };
            }
        }
        // SAFETY: Mapped above.
        unsafe { (self.api.cuvid.unmap)(self.decoder, frame) };
        if status != 0 {
            return Err(format!("copying a decoded picture failed ({status})"));
        }
        let mut picture = DecodedFrame::from_planes(data, stride, rows, width, height, shape.depth, info.timestamp);
        let s = self.signal;
        (picture.full_range, picture.primaries, picture.transfer, picture.matrix) = (s.full_range, s.primaries, s.transfer, s.matrix);
        self.ready.push_back(picture);
        Ok(())
    }

    fn destroy(&mut self) {
        if !self.decoder.is_null() {
            // SAFETY: Ours, with its context current.
            unsafe { (self.api.cuvid.destroy_decoder)(self.decoder) };
            self.decoder = std::ptr::null_mut();
            self.shape = None;
        }
    }

    fn fail(&mut self, why: String) -> c_int {
        self.error.get_or_insert(why);
        0
    }
}

unsafe extern "C" fn on_sequence(user: *mut c_void, format: *mut VideoFormat) -> c_int {
    // SAFETY: `user` is the decoder's state, `format` the parser's.
    let (state, format) = unsafe { (&mut *user.cast::<State>(), &*format) };
    state.sequence(format).unwrap_or_else(|why| state.fail(why))
}

unsafe extern "C" fn on_decode(user: *mut c_void, picture: *mut c_void) -> c_int {
    // SAFETY: As above.
    let state = unsafe { &mut *user.cast::<State>() };
    if state.decoder.is_null() {
        return state.fail("a picture came before its sequence".into());
    }
    // SAFETY: The parser's picture parameters, for the decoder it sized.
    match unsafe { (state.api.cuvid.decode)(state.decoder, picture) } {
        0 => 1,
        status => state.fail(format!("decoding a picture failed ({status})")),
    }
}

unsafe extern "C" fn on_display(user: *mut c_void, info: *mut DisplayInfo) -> c_int {
    // SAFETY: As above; no info marks the end of the stream.
    let (state, info) = unsafe { (&mut *user.cast::<State>(), info.as_ref()) };
    match info.map(|info| state.display(info)) {
        Some(Err(why)) => state.fail(why),
        _ => 1,
    }
}

/// One NVDEC decoder with its parser, on the first CUDA device.
pub(super) struct Nvdec {
    api: &'static Api,
    codec: c_int,
    device: c_int,
    context: Context,
    parser: Handle,
    /// Owned; the parser's callbacks reach it through the same pointer.
    state: *mut State,
    /// The Annex B unit being sent.
    unit: Vec<u8>,
}

// SAFETY: Used through `&mut self` only; each call makes the context current.
unsafe impl Send for Nvdec {}

/// Runs `f` with `context` current.
fn current<T>(api: &Api, context: Context, f: impl FnOnce() -> T) -> T {
    // SAFETY: The caller holds the context.
    unsafe { (api.cuda.push)(context) };
    let result = f();
    let mut popped = std::ptr::null_mut();
    // SAFETY: Pops what was pushed.
    unsafe { (api.cuda.pop)(&mut popped) };
    result
}

impl Nvdec {
    fn new(codec: VideoCodec) -> Result<Self> {
        let api = api()?;
        let (codec, name) = match codec {
            VideoCodec::H264 => (CODEC_H264, "H.264"),
            VideoCodec::Hevc => (CODEC_HEVC, "HEVC"),
            VideoCodec::Vp9 => (CODEC_VP9, "VP9"),
            VideoCodec::Av1 => (CODEC_AV1, "AV1"),
            VideoCodec::Vp8 => return Err(Error::Unsupported("NVDEC isn't used for VP8 here".into())),
            VideoCodec::Mpeg2 => return Err(Error::Unsupported("NVDEC isn't used for MPEG-2 here".into())),
            VideoCodec::ProRes => return Err(Error::Unsupported("NVDEC has no ProRes".into())),
            VideoCodec::Mjpeg => return Err(Error::Unsupported("NVDEC isn't used for Motion JPEG here".into())),
        };
        let (mut device, mut context) = (0, std::ptr::null_mut());
        // SAFETY: Out pointers to locals.
        let status = unsafe {
            match (api.cuda.device_get)(&mut device, 0) {
                0 => (api.cuda.retain)(&mut context, device),
                status => status,
            }
        };
        if status != 0 {
            return Err(Error::Unsupported(format!("no CUDA device ({status})")));
        }
        let state = State { api, decoder: std::ptr::null_mut(), shape: None, signal: Signal::default(), ready: VecDeque::new(), error: None };
        let state = Box::into_raw(Box::new(state));
        let mut nvdec = Self { api, codec, device, context, parser: std::ptr::null_mut(), state, unit: Vec::new() };
        let mut caps = DecodeCaps { codec, chroma_format: CHROMA_420, ..Default::default() };
        // SAFETY: The caps are filled in with the context current.
        let status = current(api, context, || unsafe { (api.cuvid.caps)(&mut caps) });
        if status != 0 || caps.supported == 0 {
            return Err(Error::Unsupported(format!("this GPU doesn't decode {name}")));
        }
        nvdec.start()?;
        Ok(nvdec)
    }

    fn state(&mut self) -> &mut State {
        // SAFETY: Ours; the parser only uses it during calls made here.
        unsafe { &mut *self.state }
    }

    /// A new parser, starting the stream again; the decoder stays.
    fn start(&mut self) -> Result<()> {
        self.stop();
        let mut params = ParserParams {
            codec: self.codec,
            max_num_decode_surfaces: 1,
            max_display_delay: 1,
            user_data: self.state.cast(),
            sequence: Some(on_sequence),
            decode: Some(on_decode),
            display: Some(on_display),
            ..Default::default()
        };
        let (api, mut parser) = (self.api, std::ptr::null_mut());
        // SAFETY: The state the callbacks get lives as long as the parser.
        let status = current(api, self.context, || unsafe { (api.cuvid.create_parser)(&mut parser, &mut params) });
        if status != 0 {
            return Err(Error::Unsupported(format!("making the parser failed ({status})")));
        }
        self.parser = parser;
        Ok(())
    }

    fn stop(&mut self) {
        if !self.parser.is_null() {
            let (api, parser) = (self.api, self.parser);
            // SAFETY: Ours, destroyed once.
            current(api, self.context, || unsafe { (api.cuvid.destroy_parser)(parser) });
            self.parser = std::ptr::null_mut();
        }
    }

    /// Parses one picture's data, or ends the stream with `None`.
    fn send(&mut self, data: Option<(&[u8], i64)>) -> Result<()> {
        let mut packet = match data {
            Some((data, time)) => Packet {
                flags: PACKET_TIMESTAMP | PACKET_END_OF_PICTURE,
                payload_size: data.len() as c_ulong,
                payload: data.as_ptr(),
                timestamp: time,
            },
            None => Packet { flags: PACKET_END_OF_STREAM, payload_size: 0, payload: std::ptr::null(), timestamp: 0 },
        };
        let (api, parser) = (self.api, self.parser);
        // SAFETY: The payload outlives the call; the parser copies what it keeps.
        let status = current(api, self.context, || unsafe { (api.cuvid.parse)(parser, &mut packet) });
        if let Some(why) = self.state().error.take() {
            return Err(Error::Unsupported(why));
        }
        if status != 0 {
            return Err(Error::Unsupported(format!("parsing the video failed ({status})")));
        }
        Ok(())
    }

    /// Shows every picture held; a new parser takes what comes next.
    fn end(&mut self) -> Result<()> {
        let result = self.send(None);
        self.start()?;
        result
    }

    fn restart(&mut self) {
        let state = self.state();
        state.ready.clear();
        state.error = None;
        // Failing here, the next decode tries again.
        let _ = self.start();
    }

    fn ready(&mut self) -> Option<DecodedFrame> {
        self.state().ready.pop_front()
    }
}

impl Drop for Nvdec {
    fn drop(&mut self) {
        self.stop();
        let (api, state) = (self.api, self.state);
        // SAFETY: The parser is gone; the state is ours alone, its decoder
        // destroyed with the context current before the context goes.
        unsafe {
            current(api, self.context, || (*state).destroy());
            drop(Box::from_raw(state));
            (api.cuda.release)(self.device);
        }
    }
}

impl NalDecoder for Nvdec {
    fn decode(&mut self, nals: &[&[u8]], time: i64) -> Result<()> {
        if self.parser.is_null() {
            self.start()?;
        }
        let mut unit = std::mem::take(&mut self.unit);
        unit.clear();
        for nal in nals {
            unit.extend_from_slice(&[0, 0, 0, 1]);
            unit.extend_from_slice(nal);
        }
        let result = self.send(Some((&unit, time)));
        self.unit = unit;
        result
    }

    fn flush(&mut self) -> Result<()> {
        self.end()
    }

    fn reset(&mut self) {
        self.restart();
    }

    fn receive(&mut self) -> Option<DecodedFrame> {
        self.ready()
    }
}

/// VP9 frames or AV1 temporal units as their containers hold them.
struct Frames {
    nvdec: Nvdec,
    av1: bool,
    /// The sequence header of `av1C`, to go before the first unit.
    record: Vec<u8>,
    prefix: Vec<u8>,
    /// Waiting for a keyframe, after the start or a reset.
    waiting: bool,
    /// Colours the stream gives, over the parser's.
    signal: Option<Signal>,
}

impl Frames {
    /// Notes the colours a VP9 keyframe or an AV1 sequence header gives.
    fn note(&mut self, data: &[u8]) {
        let signal = if self.av1 {
            av1_signal(data)
        } else {
            vp9::frames(data).into_iter().find_map(|frame| {
                let header = vp9::Parser::default().parse(frame)?;
                let matrix = crate::vp9::matrix(header.color_space);
                header.key.then_some(Signal { full_range: header.full_range, matrix, ..Signal::default() })
            })
        };
        if signal.is_some() {
            self.signal = signal;
        }
    }
}

impl Backend for Frames {
    fn configure(&mut self, record: &[u8]) -> Result<()> {
        if self.av1 {
            self.record = record.get(4..).unwrap_or_default().to_vec();
            self.prefix = self.record.clone();
            self.note(&self.record.clone());
        }
        Ok(())
    }

    fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        if self.waiting {
            let key = if self.av1 { av1_key(data) } else { vp9::keyframe_size(data).is_some() };
            if !key {
                return Ok(());
            }
            self.waiting = false;
        }
        if self.nvdec.parser.is_null() {
            self.nvdec.start()?;
        }
        self.note(data);
        if self.prefix.is_empty() {
            return self.nvdec.send(Some((data, time)));
        }
        let mut unit = std::mem::take(&mut self.prefix);
        unit.extend_from_slice(data);
        self.nvdec.send(Some((&unit, time)))
    }

    fn flush(&mut self) -> Result<()> {
        self.nvdec.end()
    }

    fn reset(&mut self) {
        self.nvdec.restart();
        self.waiting = true;
        self.prefix = self.record.clone();
    }

    fn receive(&mut self) -> Option<DecodedFrame> {
        let mut frame = self.nvdec.ready()?;
        if let Some(s) = self.signal {
            (frame.full_range, frame.primaries, frame.transfer, frame.matrix) = (s.full_range, s.primaries, s.transfer, s.matrix);
        }
        Some(frame)
    }
}

/// NVDEC's decoder for `codec`, on an NVIDIA GPU whose NVDEC decodes it.
pub(super) fn new(codec: VideoCodec) -> Result<Box<dyn Backend>> {
    let nvdec = Nvdec::new(codec)?;
    Ok(match codec {
        VideoCodec::H264 | VideoCodec::Hevc => Box::new(Units::new(codec, nvdec)),
        VideoCodec::Vp9
        | VideoCodec::Av1
        | VideoCodec::Vp8
        | VideoCodec::Mpeg2
        | VideoCodec::ProRes
        | VideoCodec::Mjpeg => Box::new(Frames {
            nvdec,
            av1: codec == VideoCodec::Av1,
            record: Vec::new(),
            prefix: Vec::new(),
            waiting: true,
            signal: None,
        }),
    })
}
