//! Video decoding with D3D11 (DXVA) on any GPU whose driver decodes H.264,
//! HEVC, VP9 or AV1. The codecs in `hwdec` parse headers, keep the reference
//! pictures and order the output; this side fills DXVA's buffers.

mod av1;
mod fields;
mod h264;
mod hevc;
mod mpeg2;
mod vp8;
mod vp9;

use std::borrow::Cow;
use std::collections::VecDeque;

use windows::core::{Interface, GUID};
use windows::Win32::Foundation::HMODULE;
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1};
use windows::Win32::Graphics::Direct3D11::{
    D3D11CreateDevice, ID3D11Device, ID3D11Multithread, ID3D11Texture2D, ID3D11VideoContext,
    ID3D11VideoDecoder, ID3D11VideoDecoderOutputView, ID3D11VideoDevice, D3D11_BIND_DECODER, D3D11_BOX,
    D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_CPU_ACCESS_READ, D3D11_CPU_ACCESS_WRITE,
    D3D11_CREATE_DEVICE_VIDEO_SUPPORT, D3D11_DECODER_PROFILE_AV1_VLD_PROFILE0,
    D3D11_DECODER_PROFILE_H264_VLD_NOFGT, D3D11_DECODER_PROFILE_HEVC_VLD_MAIN, D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10,
    D3D11_DECODER_PROFILE_MPEG2and1_VLD, D3D11_DECODER_PROFILE_VP8_VLD, D3D11_DECODER_PROFILE_VP9_VLD_PROFILE0,
    D3D11_MAPPED_SUBRESOURCE, D3D11_MAP_READ, D3D11_MAP_WRITE, D3D11_SDK_VERSION, D3D11_TEX2D_VDOV,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING, D3D11_VDOV_DIMENSION_TEXTURE2D,
    D3D11_VIDEO_DECODER_BUFFER_BITSTREAM, D3D11_VIDEO_DECODER_BUFFER_DESC,
    D3D11_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX, D3D11_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS,
    D3D11_VIDEO_DECODER_BUFFER_SLICE_CONTROL, D3D11_VIDEO_DECODER_BUFFER_TYPE, D3D11_VIDEO_DECODER_CONFIG,
    D3D11_VIDEO_DECODER_DESC, D3D11_VIDEO_DECODER_OUTPUT_VIEW_DESC, D3D11_VIDEO_DECODER_OUTPUT_VIEW_DESC_0,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_NV12, DXGI_FORMAT_P010, DXGI_SAMPLE_DESC};

use crate::error::{Context, Error, Result};
use crate::frame::{nv12_to_bgra, scale_nv12, scale_nv12_into, tone_map};
use crate::hwdec::{self, Accel, Shown};
use crate::nvdec::{Decoder, Nv12};
use crate::video_decode::{Backend as CpuBackend, DecodedFrame as CpuFrame};
use crate::VideoCodec;

/// `DXVA_NoEncrypt`.
const NO_ENCRYPTION: GUID = GUID::from_u128(0x1b81bed0_a0c7_11d3_b984_00c04f2e73c5);

/// `DXVA_Slice_H264_Short`, `DXVA_Slice_HEVC_Short` and `DXVA_Slice_VPx_Short`, which share a layout.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct SliceShort {
    location: u32,
    bytes: u32,
    bad_slice_chopping: u16,
}

const _: () = assert!(size_of::<SliceShort>() == 10);

fn as_bytes<T: Copy>(value: &T) -> &[u8] {
    // SAFETY: The DXVA structs are packed plain data.
    unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) }
}

/// What a DXVA decoder for one picture size needs.
#[derive(Clone, Copy, PartialEq)]
struct Layout {
    profile: GUID,
    /// `ConfigBitstreamRaw` of the short slice format.
    raw: u32,
    width: u32,
    height: u32,
    align: u32,
    count: usize,
    /// NV12, or P010 for 10-bit pictures.
    format: DXGI_FORMAT,
}

impl Layout {
    fn new(layout: &hwdec::Layout) -> Result<Self> {
        let ten_bit = layout.bit_depth == 10;
        let (profile, raw, align) = match layout.codec {
            VideoCodec::H264 => (D3D11_DECODER_PROFILE_H264_VLD_NOFGT, 2, 16),
            VideoCodec::Hevc if ten_bit => (D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10, 1, 128),
            VideoCodec::Hevc => (D3D11_DECODER_PROFILE_HEVC_VLD_MAIN, 1, 128),
            VideoCodec::Vp9 if !ten_bit => (D3D11_DECODER_PROFILE_VP9_VLD_PROFILE0, 1, 128),
            VideoCodec::Vp9 => return Err(Error::Unsupported("D3D11 decoding takes only VP9 profile 0 (8-bit 4:2:0)".into())),
            VideoCodec::Av1 => (D3D11_DECODER_PROFILE_AV1_VLD_PROFILE0, 1, 128),
            VideoCodec::Vp8 => (D3D11_DECODER_PROFILE_VP8_VLD, 1, 16),
            VideoCodec::Mpeg2 => (D3D11_DECODER_PROFILE_MPEG2and1_VLD, 1, 16),
            VideoCodec::ProRes => return Err(Error::Unsupported("D3D11 decoding has no ProRes".into())),
            VideoCodec::Mjpeg => return Err(Error::Unsupported("D3D11 decoding has no Motion JPEG here".into())),
        };
        let format = if ten_bit { DXGI_FORMAT_P010 } else { DXGI_FORMAT_NV12 };
        Ok(Self { profile, raw, width: layout.width, height: layout.height, align, count: layout.count, format })
    }
}

/// The decoder and its surfaces, made for one layout.
struct Surfaces {
    decoder: ID3D11VideoDecoder,
    texture: ID3D11Texture2D,
    views: Vec<ID3D11VideoDecoderOutputView>,
    layout: Layout,
}

/// The device side every codec shares.
struct Engine {
    device: ID3D11Device,
    video: ID3D11VideoDevice,
    video_context: ID3D11VideoContext,
    surfaces: Option<Surfaces>,
    /// Counts surface sets, so frames of an old set are told apart.
    generation: u64,
    feedback: u32,
}

impl Engine {
    fn new(device: &ID3D11Device, profile: &GUID, name: &str) -> Result<Self> {
        // SAFETY: Interface queries and a format check on a live device.
        unsafe {
            let context = device.GetImmediateContext()?;
            let video: ID3D11VideoDevice =
                device.cast().map_err(|_| Error::Unsupported("the GPU has no video decoding".into()))?;
            let video_context: ID3D11VideoContext = context.cast()?;
            if !video.CheckVideoDecoderFormat(profile, DXGI_FORMAT_NV12).is_ok_and(|b| b.as_bool()) {
                return Err(Error::Unsupported(format!("the GPU doesn't decode {name}")));
            }
            Ok(Self { device: device.clone(), video, video_context, surfaces: None, generation: 0, feedback: 0 })
        }
    }

    fn fits(&self, layout: &Layout) -> bool {
        self.surfaces.as_ref().is_some_and(|s| s.layout == *layout)
    }

    fn slots(&self) -> usize {
        self.surfaces.as_ref().map_or(0, |s| s.views.len())
    }

    fn next_feedback(&mut self) -> u32 {
        self.feedback = self.feedback.wrapping_add(1).max(1);
        self.feedback
    }

    /// Makes the decoder and surfaces for `layout` unless they fit already.
    fn prepare(&mut self, layout: Layout) -> Result<()> {
        if self.fits(&layout) {
            return Ok(());
        }
        self.surfaces = None;
        let desc = D3D11_VIDEO_DECODER_DESC {
            Guid: layout.profile,
            SampleWidth: layout.width,
            SampleHeight: layout.height,
            OutputFormat: layout.format,
        };
        // SAFETY: Object creation on a live device; descriptors outlive the calls.
        unsafe {
            if !self.video.CheckVideoDecoderFormat(&layout.profile, layout.format).is_ok_and(|b| b.as_bool()) {
                let depth = if layout.format == DXGI_FORMAT_P010 { "10-bit" } else { "this" };
                return Err(Error::Unsupported(format!("the GPU doesn't decode {depth} video")));
            }
            let mut config = None;
            for i in 0..self.video.GetVideoDecoderConfigCount(&desc)? {
                let mut c = D3D11_VIDEO_DECODER_CONFIG::default();
                self.video.GetVideoDecoderConfig(&desc, i, &mut c)?;
                if c.ConfigBitstreamRaw == layout.raw && c.guidConfigBitstreamEncryption == NO_ENCRYPTION {
                    config = Some(c);
                    break;
                }
            }
            let config = config
                .ok_or(Error::Unsupported(format!("the GPU can't decode {}x{} video", layout.width, layout.height)))?;
            let decoder = self.video.CreateVideoDecoder(&desc, &config).context("Creating the video decoder")?;
            let texture_desc = D3D11_TEXTURE2D_DESC {
                Width: layout.width.next_multiple_of(layout.align),
                Height: layout.height.next_multiple_of(layout.align),
                MipLevels: 1,
                ArraySize: layout.count as u32,
                Format: layout.format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_DECODER.0 as u32,
                ..Default::default()
            };
            let mut texture = None;
            self.device.CreateTexture2D(&texture_desc, None, Some(&mut texture)).context("Creating decoder surfaces")?;
            let texture = texture.ok_or(Error::Unsupported("no decoder surfaces".into()))?;
            let mut views = Vec::with_capacity(layout.count);
            for slice in 0..layout.count as u32 {
                let view_desc = D3D11_VIDEO_DECODER_OUTPUT_VIEW_DESC {
                    DecodeProfile: layout.profile,
                    ViewDimension: D3D11_VDOV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D11_VIDEO_DECODER_OUTPUT_VIEW_DESC_0 { Texture2D: D3D11_TEX2D_VDOV { ArraySlice: slice } },
                };
                let mut view = None;
                self.video.CreateVideoDecoderOutputView(&texture, &view_desc, Some(&mut view)).context("Creating a decoder view")?;
                views.push(view.ok_or(Error::Unsupported("no decoder view".into()))?);
            }
            self.surfaces = Some(Surfaces { decoder, texture, views, layout });
        }
        self.generation += 1;
        Ok(())
    }

    /// Decodes one picture into `slot` from `data`, which `slices` divide.
    fn submit(&self, slot: usize, params: &[u8], qmatrix: Option<&[u8]>, data: &[u8], slices: &mut [SliceShort]) -> Result<()> {
        // Bitstream buffers end on 128 bytes; the last slice takes the padding.
        let padding = data.len().next_multiple_of(128) - data.len();
        if let Some(last) = slices.last_mut() {
            last.bytes += padding as u32;
        }
        let slices: Vec<u8> = slices.iter().flat_map(|s| as_bytes(s).to_vec()).collect();
        self.submit_buffers(slot, params, qmatrix, &slices, data)
    }

    /// Decodes one picture into `slot` from `data`, with the slice control
    /// buffer `control` as the codec lays it out.
    fn submit_buffers(&self, slot: usize, params: &[u8], qmatrix: Option<&[u8]>, control: &[u8], data: &[u8]) -> Result<()> {
        let surfaces = self.surfaces.as_ref().ok_or(Error::Unsupported("no decoder".into()))?;
        let padding = data.len().next_multiple_of(128) - data.len();
        let decoder = &surfaces.decoder;
        let video = &self.video_context;
        // SAFETY: Each buffer is filled within the size the driver reports, then released.
        unsafe {
            let mut tries = 0;
            loop {
                match video.DecoderBeginFrame(decoder, &surfaces.views[slot], 0, None) {
                    Ok(()) => break,
                    // The surface is still in use.
                    Err(e) if e.code().0 == 0x8000000Au32 as i32 && tries < 100 => {
                        tries += 1;
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    Err(e) => return Err(Error::Windows { context: "Starting a frame", source: e }),
                }
            }
            let result = (|| -> Result<()> {
                // Copies `bytes` and then `zeros` zero bytes.
                let fill = |kind: D3D11_VIDEO_DECODER_BUFFER_TYPE, bytes: &[u8], zeros: usize| -> Result<D3D11_VIDEO_DECODER_BUFFER_DESC> {
                    let (mut size, mut data) = (0u32, std::ptr::null_mut());
                    video.GetDecoderBuffer(decoder, kind, &mut size, &mut data).context("Getting a decoder buffer")?;
                    let total = bytes.len() + zeros;
                    let fits = total <= size as usize;
                    if fits {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
                        std::ptr::write_bytes(data.cast::<u8>().add(bytes.len()), 0, zeros);
                    }
                    video.ReleaseDecoderBuffer(decoder, kind).context("Releasing a decoder buffer")?;
                    if !fits {
                        return Err(Error::Unsupported("picture too big for the decoder buffer".into()));
                    }
                    Ok(D3D11_VIDEO_DECODER_BUFFER_DESC { BufferType: kind, DataSize: total as u32, ..Default::default() })
                };
                let mut descs = Vec::with_capacity(4);
                descs.push(fill(D3D11_VIDEO_DECODER_BUFFER_PICTURE_PARAMETERS, params, 0)?);
                if let Some(qmatrix) = qmatrix {
                    descs.push(fill(D3D11_VIDEO_DECODER_BUFFER_INVERSE_QUANTIZATION_MATRIX, qmatrix, 0)?);
                }
                descs.push(fill(D3D11_VIDEO_DECODER_BUFFER_SLICE_CONTROL, control, 0)?);
                descs.push(fill(D3D11_VIDEO_DECODER_BUFFER_BITSTREAM, data, padding)?);
                video.SubmitDecoderBuffers(decoder, &descs).context("Submitting decoder buffers")
            })();
            let ended = video.DecoderEndFrame(decoder).context("Ending a frame");
            result?;
            ended?;
        }
        Ok(())
    }
}

/// A decoded picture waiting to be taken.
struct Ready {
    texture: ID3D11Texture2D,
    slot: usize,
    generation: u64,
    time: i64,
    shown: Shown,
}

/// Pictures in display order, and the one last handed out.
#[derive(Default)]
struct Output {
    ready: VecDeque<Ready>,
    held: Option<(u64, usize)>,
}

impl Output {
    /// Whether a surface still has a picture nobody has finished with.
    fn busy(&self, generation: u64, slot: usize) -> bool {
        self.held == Some((generation, slot)) || self.ready.iter().any(|r| r.generation == generation && r.slot == slot)
    }

    fn push(&mut self, engine: &Engine, slot: usize, time: i64, shown: Shown) {
        if let Some(surfaces) = &engine.surfaces {
            self.ready.push_back(Ready { texture: surfaces.texture.clone(), slot, generation: engine.generation, time, shown });
        }
    }
}

/// The device and its output, as the codecs see them.
struct Dxva {
    engine: Engine,
    output: Output,
    fields: fields::Deinterlacer,
}

impl Accel for Dxva {
    const LONG_SLICES: bool = false;

    fn fits(&self, layout: &hwdec::Layout) -> bool {
        Layout::new(layout).is_ok_and(|l| self.engine.fits(&l))
    }

    fn prepare(&mut self, layout: hwdec::Layout) -> Result<()> {
        self.engine.prepare(Layout::new(&layout)?)
    }

    fn free_slot(&self, held: &dyn Fn(usize) -> bool) -> Result<usize> {
        (0..self.engine.slots())
            .find(|&slot| !held(slot) && !self.output.busy(self.engine.generation, slot))
            .ok_or_else(hwdec::no_free_slot)
    }

    fn output(&mut self, slot: usize, time: i64, shown: Shown) {
        self.output.push(&self.engine, slot, time, shown);
    }

    fn h264(&mut self, picture: &hwdec::h264::Picture) -> Result<()> {
        h264::submit(&mut self.engine, picture)
    }

    fn hevc(&mut self, picture: &hwdec::hevc::Picture) -> Result<()> {
        hevc::submit(&mut self.engine, picture)
    }

    fn vp9(&mut self, picture: &hwdec::vp9::Picture) -> Result<()> {
        vp9::submit(&mut self.engine, picture)
    }

    fn av1(&mut self, picture: &hwdec::av1::Picture) -> Result<()> {
        av1::submit(&mut self.engine, picture)
    }

    fn mpeg2(&mut self, picture: &hwdec::mpeg2::Picture) -> Result<()> {
        mpeg2::submit(&mut self.engine, picture)
    }

    fn vp8(&mut self, picture: &hwdec::vp8::Picture) -> Result<()> {
        vp8::submit(&mut self.engine, picture)
    }
}

/// Video decoding on the GPU through D3D11, for H.264 (up to High, 8-bit
/// 4:2:0, progressive), HEVC (Main and Main 10), VP8, VP9 (profile 0), AV1
/// (Main, 8 and 10-bit 4:2:0) and MPEG-1/MPEG-2 (4:2:0, interlaced too) on
/// any GPU whose driver decodes them. What the GPU doesn't decode, or turns
/// down on its first pictures, goes to the CPU, as [`cpu`](Self::cpu) says:
/// this crate's own decoders for H.264, HEVC, VP8, VP9, AV1, MPEG-2, ProRes
/// and Motion JPEG. [`with_decoder`](Self::with_decoder) picks one of the two
/// instead, and [`decoder`](Self::decoder) says which one decodes.
///
/// Feed it access units, VP8 and VP9 frames as WebM holds them or AV1
/// temporal units, with [`decode`](Self::decode), then take the
/// pictures that are ready, in display order, with
/// [`receive`](Self::receive) until it returns `None`. GPU pictures stay on
/// the GPU: each is a slice of an NV12 texture array, P010 for 10-bit video,
/// on the device the decoder was made with. CPU pictures are in memory as
/// NV12 or P010 ([`luma`](DecodedFrame::luma), [`chroma`](DecodedFrame::chroma)),
/// and copied to such textures too unless [`set_textures`](Self::set_textures)
/// turns that off.
///
/// ```no_run
/// # fn run(device: &windows::Win32::Graphics::Direct3D11::ID3D11Device, units: Vec<(Vec<u8>, i64)>) -> telecine::Result<()> {
/// let mut decoder = telecine::VideoDecoder::new(device, telecine::VideoCodec::H264)?;
/// for (unit, time) in units {
///     decoder.decode(&unit, time)?;
///     while let Some(frame) = decoder.receive() {
///         // Draw `frame.texture`, array slice `frame.index`, before the next receive.
///     }
/// }
/// decoder.flush()?;
/// while let Some(frame) = decoder.receive() {}
/// # Ok(()) }
/// ```
pub struct VideoDecoder {
    inner: Inner,
    codec: VideoCodec,
    device: ID3D11Device,
    record: Vec<u8>,
    /// While the GPU decoder has shown nothing, what it was given, for the
    /// CPU decoder to start again from.
    trial: Option<Vec<Given>>,
    deinterlace: bool,
    /// Whether CPU pictures are copied to textures.
    textures: bool,
}

/// A unit and its time, or `None` for a flush.
type Given = Option<(Vec<u8>, i64)>;

/// Units at most kept while the GPU decoder is on trial.
const TRIAL_UNITS: usize = 32;

// One per decoder: the GPU side is kept inline.
#[allow(clippy::large_enum_variant)]
enum Inner {
    Gpu { accel: Dxva, codec: hwdec::Decoder },
    Cpu(Box<Cpu>),
}

/// A CPU decoder, its pictures copied to textures in turn. The decoders
/// are those of `video_decode::cpu`, which every system shares.
struct Cpu {
    decoder: Box<dyn CpuBackend>,
    upload: Option<Upload>,
    next: usize,
}

/// A staging texture pictures are written to, and the textures they are
/// copied to in turn: NV12, or P010 for more than 8 bits.
struct Upload {
    size: (u32, u32, DXGI_FORMAT),
    staging: ID3D11Texture2D,
    textures: Vec<ID3D11Texture2D>,
}

/// Textures pictures go to: one stays while the next ones are written.
const UPLOAD_TEXTURES: usize = 4;

impl Cpu {
    fn new(codec: VideoCodec) -> Result<Self> {
        Ok(Self { decoder: crate::video_decode::cpu(codec)?, upload: None, next: 0 })
    }

    /// Puts a picture's visible area in the next texture.
    fn upload(&mut self, device: &ID3D11Device, f: &CpuFrame) -> Result<ID3D11Texture2D> {
        let wide = f.bit_depth > 8;
        let format = if wide { DXGI_FORMAT_P010 } else { DXGI_FORMAT_NV12 };
        let (w, h) = (f.width, f.height);
        if self.upload.as_ref().is_none_or(|u| u.size != (w, h, format)) {
            self.upload = None;
            let desc = |usage, bind: i32, access: i32| D3D11_TEXTURE2D_DESC {
                Width: w,
                Height: h,
                MipLevels: 1,
                ArraySize: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: usage,
                BindFlags: bind as u32,
                CPUAccessFlags: access as u32,
                ..Default::default()
            };
            let create = |desc: &D3D11_TEXTURE2D_DESC| -> Result<ID3D11Texture2D> {
                let mut texture = None;
                // SAFETY: Texture creation on a live device.
                unsafe { device.CreateTexture2D(desc, None, Some(&mut texture)) }.context("Creating a picture texture")?;
                texture.ok_or(Error::Unsupported("D3D11 returned no texture".into()))
            };
            let staging = create(&desc(D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_WRITE.0))?;
            // The video processor takes NV12 that can be a render target;
            // where it can't, shaders still read it.
            let bound = D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0;
            let shown = |bind| create(&desc(D3D11_USAGE_DEFAULT, bind, 0));
            let (first, bind) = match shown(bound) {
                Ok(texture) => (texture, bound),
                Err(_) => (shown(D3D11_BIND_SHADER_RESOURCE.0)?, D3D11_BIND_SHADER_RESOURCE.0),
            };
            let mut textures = vec![first];
            for _ in 1..UPLOAD_TEXTURES {
                textures.push(shown(bind)?);
            }
            self.upload = Some(Upload { size: (w, h, format), staging, textures });
        }
        let Some(upload) = &self.upload else { unreachable!() };
        let texture = upload.textures[self.next].clone();
        self.next = (self.next + 1) % UPLOAD_TEXTURES;
        let bytes = if wide { 2 } else { 1 };
        let (h, stride, row_bytes) = (h as usize, f.stride(), w as usize * bytes);
        let (x, y) = (f.x as usize * bytes, f.y as usize);
        let (luma, chroma) = (f.luma(), f.chroma());
        // SAFETY: The mapped rows are written within the pitch and height D3D11 reports.
        unsafe {
            let context = device.GetImmediateContext()?;
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            context.Map(&upload.staging, 0, D3D11_MAP_WRITE, 0, Some(&mut mapped)).context("Writing a decoded frame")?;
            let pitch = mapped.RowPitch as usize;
            let all = std::slice::from_raw_parts_mut(mapped.pData.cast::<u8>(), pitch * h * 3 / 2);
            for row in 0..h {
                all[row * pitch..][..row_bytes].copy_from_slice(&luma[(y + row) * stride + x..][..row_bytes]);
            }
            // Chroma pairs start on even columns.
            let x = x & !(2 * bytes - 1);
            for row in 0..h / 2 {
                all[(h + row) * pitch..][..row_bytes].copy_from_slice(&chroma[(y / 2 + row) * stride + x..][..row_bytes]);
            }
            context.Unmap(&upload.staging, 0);
            context.CopyResource(&texture, &upload.staging);
        }
        Ok(texture)
    }
}

// SAFETY: The device is free-threaded and the immediate context is only used
// through `&mut self`, or behind the device's multithread lock when shared.
unsafe impl Send for VideoDecoder {}

/// A decoded picture: one slice of an NV12 or P010 texture array, and for
/// pictures the CPU decoded, its planes in memory too.
///
/// The surface stays the picture's until the next
/// [`VideoDecoder::receive`] that returns one; copy or draw it before then.
/// The planes in memory are the frame's own.
pub struct DecodedFrame {
    /// The decoder's texture array: NV12, or P010 when `bit_depth` is above
    /// 8. `None` for a CPU picture when [`VideoDecoder::set_textures`] is
    /// off.
    pub texture: Option<ID3D11Texture2D>,
    /// The array slice holding this picture.
    pub index: u32,
    /// Left edge of the visible picture in the texture and the planes.
    pub x: u32,
    /// Top edge of the visible picture in the texture and the planes.
    pub y: u32,
    /// Visible width, even.
    pub width: u32,
    /// Visible height, even.
    pub height: u32,
    /// The time given with the access unit the picture came in.
    pub time: i64,
    /// Pixel aspect ratio as width:height, `(1, 1)` for square pixels.
    pub sample_aspect: (u32, u32),
    /// Full-range (0-255) samples rather than limited range (16-235).
    pub full_range: bool,
    /// Colour matrix as ITU-T H.273 numbers it: 1 BT.709, 5 and 6 BT.601,
    /// 9 BT.2020, 2 when the stream doesn't say.
    pub matrix: u8,
    /// Colour primaries, H.273 numbers: 1 BT.709, 9 BT.2020, 2 unsaid.
    pub primaries: u8,
    /// Transfer characteristics, H.273 numbers: 1 BT.709, 16 PQ (HDR10),
    /// 18 HLG, 2 unsaid.
    pub transfer: u8,
    /// Bits per sample: 8, or 10 and more from the CPU, kept in the top
    /// bits of 16 as P010 does.
    pub bit_depth: u8,
    /// The picture is two fields from different times woven together, as
    /// coded: deinterlacing was turned off.
    pub interlaced: bool,
    /// Of an interlaced picture: the top field is the earlier one.
    pub top_field_first: bool,
    /// The CPU's picture.
    memory: Option<CpuFrame>,
}

impl DecodedFrame {
    /// Whether the picture is HDR: PQ or HLG.
    pub fn is_hdr(&self) -> bool {
        matches!(self.transfer, 16 | 18)
    }

    /// Of a picture the CPU decoded, bytes from one row to the next in
    /// both planes; `None` for the GPU's.
    pub fn stride(&self) -> Option<usize> {
        self.memory.as_ref().map(CpuFrame::stride)
    }

    /// Of a picture the CPU decoded, the luma plane in memory: rows of
    /// [`stride`](Self::stride) bytes, one byte a sample, or above 8 bits
    /// two, little-endian, the value in the top bits (P010). `None` for
    /// the GPU's.
    pub fn luma(&self) -> Option<&[u8]> {
        self.memory.as_ref().map(CpuFrame::luma)
    }

    /// Of a picture the CPU decoded, the chroma plane in memory: half as
    /// many rows as the luma, each U and V interleaved, a sample for every
    /// two pixels across. `None` for the GPU's.
    pub fn chroma(&self) -> Option<&[u8]> {
        self.memory.as_ref().map(CpuFrame::chroma)
    }
}

impl VideoDecoder {
    /// A decoder for `codec` on `device`, which needs
    /// `D3D11_CREATE_DEVICE_VIDEO_SUPPORT`: the GPU's, or the CPU's where the
    /// GPU has none, and for ProRes and Motion JPEG the CPU's. Share the device between
    /// threads only with its multithread protection on. Interlaced H.264,
    /// MPEG-2 and ProRes come out deinterlaced unless
    /// [`set_deinterlace`](Self::set_deinterlace) says otherwise. The same as
    /// [`with_decoder`](Self::with_decoder) with [`Decoder::Auto`].
    pub fn new(device: &ID3D11Device, codec: VideoCodec) -> Result<Self> {
        Self::with_decoder(device, codec, Decoder::Auto)
    }

    /// A decoder for `codec` on `device` of the kind `decoder` asks for:
    /// [`Auto`](Decoder::Auto) as [`new`](Self::new): D3D11, and the CPU for
    /// what it turns down when made or on its first pictures;
    /// [`D3d11va`](Decoder::D3d11va) the GPU alone, whose refusals are
    /// errors, at the start or from [`decode`](Self::decode); and
    /// [`Cpu`](Decoder::Cpu) the CPU alone, as [`cpu`](Self::cpu) but its
    /// pictures only in memory until [`set_textures`](Self::set_textures)
    /// asks for textures. [`MediaFoundation`](Decoder::MediaFoundation) and
    /// [`Nvdec`](Decoder::Nvdec) are for exports only: `Unsupported` here.
    pub fn with_decoder(device: &ID3D11Device, codec: VideoCodec, decoder: Decoder) -> Result<Self> {
        match decoder {
            Decoder::Auto => match Self::gpu(device, codec) {
                Ok(mut decoder) => {
                    decoder.trial = Some(Vec::new());
                    Ok(decoder)
                }
                Err(first) => Self::cpu(device, codec)
                    .map_err(|second| Error::Unsupported(format!("{}; {}", reason(&first), reason(&second)))),
            },
            Decoder::D3d11va => Self::gpu(device, codec),
            Decoder::Cpu => {
                let mut decoder = Self::cpu(device, codec)?;
                decoder.textures = false;
                Ok(decoder)
            }
            _ => Err(Error::Unsupported(format!("VideoDecoder decodes with D3D11 or the CPU, not {decoder:?}"))),
        }
    }

    /// A decoder for `codec` on the GPU only.
    pub(crate) fn gpu(device: &ID3D11Device, codec: VideoCodec) -> Result<Self> {
        let engine = match codec {
            VideoCodec::H264 => Engine::new(device, &D3D11_DECODER_PROFILE_H264_VLD_NOFGT, "H.264")?,
            VideoCodec::Hevc => Engine::new(device, &D3D11_DECODER_PROFILE_HEVC_VLD_MAIN, "HEVC")?,
            VideoCodec::Vp9 => Engine::new(device, &D3D11_DECODER_PROFILE_VP9_VLD_PROFILE0, "VP9")?,
            VideoCodec::Av1 => Engine::new(device, &D3D11_DECODER_PROFILE_AV1_VLD_PROFILE0, "AV1")?,
            VideoCodec::Vp8 => Engine::new(device, &D3D11_DECODER_PROFILE_VP8_VLD, "VP8")?,
            VideoCodec::Mpeg2 => Engine::new(device, &D3D11_DECODER_PROFILE_MPEG2and1_VLD, "MPEG-1 and MPEG-2")?,
            VideoCodec::ProRes => return Err(Error::Unsupported("D3D11 decoding has no ProRes".into())),
            VideoCodec::Mjpeg => return Err(Error::Unsupported("D3D11 decoding has no Motion JPEG here".into())),
        };
        let accel = Dxva { engine, output: Output::default(), fields: Default::default() };
        let inner = Inner::Gpu { accel, codec: hwdec::Decoder::new(codec)? };
        Ok(Self { inner, codec, device: device.clone(), record: Vec::new(), trial: None, deinterlace: true, textures: true })
    }

    /// A decoder for `codec` on the CPU: this crate's own for H.264 (High
    /// 4:4:4 Predictive down, interlaced too, shown as 4:2:0), VP8, VP9
    /// (profiles 0 to 3, 4:4:4 and 4:2:2 brought to 4:2:0), AV1 (profiles 0
    /// to 2, 8 to 12-bit, monochrome, 4:4:4 and 4:2:2 brought to 4:2:0, film
    /// grain applied), MPEG-1/MPEG-2 (4:2:0 and 4:2:2, shown as 4:2:0),
    /// ProRes (every profile, as 10-bit 4:2:0), Motion JPEG (4:2:0, 4:2:2
    /// and 4:4:4, two-field frames woven, shown as 4:2:0) and HEVC (Main, Main 10 and
    /// the range extensions' profiles: 4:0:0 to 4:4:4 and up to 16 bits,
    /// brought to 4:2:0). Its pictures are in memory and copied to NV12 or
    /// P010 textures on `device`.
    pub fn cpu(device: &ID3D11Device, codec: VideoCodec) -> Result<Self> {
        let cpu = Box::new(Cpu::new(codec)?);
        let device = device.clone();
        Ok(Self { inner: Inner::Cpu(cpu), codec, device, record: Vec::new(), trial: None, deinterlace: true, textures: true })
    }

    /// Whether the CPU decodes, rather than the GPU.
    pub fn is_cpu(&self) -> bool {
        matches!(self.inner, Inner::Cpu(_))
    }

    /// The decoder in use: [`Decoder::D3d11va`], or [`Decoder::Cpu`], also
    /// once [`Auto`](Decoder::Auto) has handed the stream to the CPU.
    pub fn decoder(&self) -> Decoder {
        if self.is_cpu() { Decoder::Cpu } else { Decoder::D3d11va }
    }

    /// Whether pictures the CPU decodes are copied to textures on the
    /// device as well as kept in memory: on, except with
    /// [`with_decoder`](Self::with_decoder) and [`Decoder::Cpu`]. Off, their
    /// [`texture`](DecodedFrame::texture) is `None`.
    pub fn set_textures(&mut self, on: bool) {
        self.textures = on;
    }

    /// Whether interlaced H.264, MPEG-2 and ProRes pictures come out
    /// deinterlaced, one picture a frame (the default), or as their two
    /// fields woven together, marked [`interlaced`](DecodedFrame::interlaced).
    /// The GPU's pictures are deinterlaced on the GPU, to the same samples
    /// as on the CPU.
    pub fn set_deinterlace(&mut self, on: bool) {
        self.deinterlace = on;
        if let Inner::Cpu(cpu) = &mut self.inner {
            cpu.decoder.set_deinterlace(on);
        }
    }

    /// Takes the decoder configuration record from the container (`avcC`
    /// or `hvcC`): its parameter sets, and from then on access units come
    /// with length prefixes instead of start codes. From an `av1C` the
    /// sequence header is taken, and for MPEG-2 the record is the sequence
    /// header the container keeps apart; for Motion JPEG it is the field
    /// order the demuxer's track gives. VP8, VP9 and ProRes need none; their
    /// records are ignored.
    pub fn configure(&mut self, record: &[u8]) -> Result<()> {
        self.record = record.to_vec();
        let result = match &mut self.inner {
            Inner::Gpu { accel, codec } => codec.configure(accel, record),
            Inner::Cpu(cpu) => cpu.decoder.configure(record),
        };
        self.on_trial(result)
    }

    /// Decodes one access unit: Annex B, or length-prefixed after
    /// [`configure`](Self::configure). `time` comes back with its picture.
    /// New parameter sets in the stream take effect at the next keyframe,
    /// sizes included.
    pub fn decode(&mut self, data: &[u8], time: i64) -> Result<()> {
        if let Some(trial) = &mut self.trial {
            trial.push(Some((data.to_vec(), time)));
            if trial.len() > TRIAL_UNITS {
                self.trial = None;
            }
        }
        let result = match &mut self.inner {
            Inner::Gpu { accel, codec } => codec.decode(accel, data, time),
            Inner::Cpu(cpu) => cpu.decoder.decode(data, time),
        };
        self.on_trial(result)
    }

    /// Ends the stream: every picture still held becomes ready.
    pub fn flush(&mut self) -> Result<()> {
        if let Some(trial) = &mut self.trial {
            trial.push(None);
        }
        let result = match &mut self.inner {
            Inner::Gpu { accel, codec } => codec.flush(accel),
            Inner::Cpu(cpu) => cpu.decoder.flush(),
        };
        self.on_trial(result)
    }

    /// Forgets every picture, for a seek or a switch to another stream.
    /// Parameter sets and the configuration stay; decoding starts again at
    /// the next keyframe.
    pub fn reset(&mut self) {
        match &mut self.inner {
            Inner::Gpu { accel, codec } => {
                accel.output = Output::default();
                accel.fields.reset();
                codec.reset();
            }
            Inner::Cpu(cpu) => cpu.decoder.reset(),
        }
        if let Some(trial) = &mut self.trial {
            trial.clear();
        }
    }

    /// The next picture in display order, if one is ready.
    pub fn receive(&mut self) -> Option<DecodedFrame> {
        let frame = match &mut self.inner {
            Inner::Gpu { accel, .. } => {
                let output = &mut accel.output;
                // The last picture handed out stays until another is.
                let ready = output.ready.pop_front()?;
                output.held = Some((ready.generation, ready.slot));
                let (x, y, width, height) = ready.shown.area;
                let frame = DecodedFrame {
                    texture: Some(ready.texture),
                    index: ready.slot as u32,
                    x,
                    y,
                    width,
                    height,
                    time: ready.time,
                    sample_aspect: ready.shown.signal.sample_aspect,
                    full_range: ready.shown.signal.full_range,
                    matrix: ready.shown.signal.matrix,
                    primaries: ready.shown.signal.primaries,
                    transfer: ready.shown.signal.transfer,
                    bit_depth: ready.shown.bit_depth,
                    interlaced: ready.shown.interlaced,
                    top_field_first: ready.shown.top_field_first,
                    memory: None,
                };
                if self.deinterlace { accel.fields.run(&self.device, frame, ready.shown.fields) } else { frame }
            }
            Inner::Cpu(cpu) => {
                // A picture that can't go to the GPU is left out.
                let (f, texture) = loop {
                    let f = cpu.decoder.receive()?;
                    if !self.textures {
                        break (f, None);
                    }
                    if let Ok(texture) = cpu.upload(&self.device, &f) {
                        break (f, Some(texture));
                    }
                };
                DecodedFrame {
                    texture,
                    index: 0,
                    x: 0,
                    y: 0,
                    width: f.width,
                    height: f.height,
                    time: f.time,
                    sample_aspect: f.sample_aspect,
                    full_range: f.full_range,
                    matrix: f.matrix,
                    primaries: f.primaries,
                    transfer: f.transfer,
                    bit_depth: f.bit_depth,
                    interlaced: f.interlaced,
                    top_field_first: f.top_field_first,
                    memory: Some(f),
                }
            }
        };
        self.trial = None;
        Some(frame)
    }

    /// Whether a picture is ready; for the GPU's decoding only.
    fn has_ready(&self) -> bool {
        matches!(&self.inner, Inner::Gpu { accel, .. } if !accel.output.ready.is_empty())
    }

    /// While on trial, a GPU that turns the stream down hands it to the CPU.
    fn on_trial(&mut self, result: Result<()>) -> Result<()> {
        let Err(first) = result else { return Ok(()) };
        let Some(units) = self.trial.take() else { return Err(first) };
        let mut cpu = match Cpu::new(self.codec) {
            Ok(cpu) => Box::new(cpu),
            Err(second) => return Err(Error::Unsupported(format!("{}; {}", reason(&first), reason(&second)))),
        };
        cpu.decoder.set_deinterlace(self.deinterlace);
        if !self.record.is_empty() {
            cpu.decoder.configure(&self.record)?;
        }
        self.inner = Inner::Cpu(cpu);
        let Inner::Cpu(cpu) = &mut self.inner else { unreachable!() };
        for unit in units {
            match unit {
                Some((data, time)) => cpu.decoder.decode(&data, time)?,
                None => cpu.decoder.flush()?,
            }
        }
        Ok(())
    }
}

/// Turns decoded pictures into BGRA bytes, scaled, for thumbnails and
/// previews: the GPU's are copied off the GPU, the CPU's read from memory.
///
/// Use it on the thread that decodes, or with the device's multithread
/// protection on: it copies on the device's immediate context.
#[derive(Default)]
pub struct FrameReader {
    staging: Option<(ID3D11Texture2D, (u32, u32, bool))>,
    bgra: Vec<u8>,
    scaled: Vec<u8>,
}

// SAFETY: As for `VideoDecoder`.
unsafe impl Send for FrameReader {}

impl FrameReader {
    /// A reader with nothing allocated yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// The frame's visible picture as BGRA rows of `width` x `height`
    /// pixels, its own size where either is 0, scaled by averaging. Alpha
    /// is 255. HDR comes out tone mapped to SDR.
    pub fn bgra(&mut self, frame: &DecodedFrame, width: u32, height: u32) -> Result<&[u8]> {
        let (w, h) = if width == 0 || height == 0 { (frame.width, frame.height) } else { (width, height) };
        let nv12 = match &frame.memory {
            Some(f) => crate::video_decode::nv12(f),
            None => Cow::Owned(self.nv12(frame)?),
        };
        // Scaled to even sizes, then cut to the odd ones.
        let (even_w, even_h) = (w.next_multiple_of(2), h.next_multiple_of(2));
        let scaled = if (even_w, even_h) == (frame.width, frame.height) {
            &*nv12
        } else {
            scale_nv12_into(&nv12, (frame.width, frame.height), (even_w, even_h), &mut self.scaled);
            &self.scaled
        };
        // Tone mapping leaves BT.709 behind it.
        let (matrix, full_range) = if frame.is_hdr() { (1, false) } else { (frame.matrix, frame.full_range) };
        nv12_to_bgra(scaled, even_w as usize, (w as usize, h as usize), matrix, full_range, &mut self.bgra);
        Ok(&self.bgra)
    }

    /// Copies a frame's visible area into tight 8-bit NV12 bytes; HDR is
    /// tone mapped to BT.709.
    pub(crate) fn nv12(&mut self, frame: &DecodedFrame) -> Result<Vec<u8>> {
        if let Some(f) = &frame.memory {
            return Ok(crate::video_decode::nv12(f).into_owned());
        }
        let texture = frame.texture.as_ref().ok_or(Error::Unsupported("the frame has no picture".into()))?;
        // SAFETY: Interface queries on a live texture.
        let (device, context) = unsafe {
            let device = texture.GetDevice()?;
            let context = device.GetImmediateContext()?;
            (device, context)
        };
        let (w, h) = (frame.width, frame.height);
        let deep = frame.bit_depth > 8;
        if self.staging.as_ref().is_none_or(|(_, shape)| *shape != (w, h, deep)) {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: w,
                Height: h,
                MipLevels: 1,
                ArraySize: 1,
                Format: if deep { DXGI_FORMAT_P010 } else { DXGI_FORMAT_NV12 },
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_STAGING,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                ..Default::default()
            };
            let mut staging = None;
            // SAFETY: Texture creation on a live device.
            unsafe { device.CreateTexture2D(&desc, None, Some(&mut staging)) }.context("Creating the readback texture")?;
            self.staging = staging.map(|t| (t, (w, h, deep)));
        }
        let (staging, _) = self.staging.as_ref().ok_or(Error::Unsupported("no readback texture".into()))?;
        let mut out = Vec::with_capacity(w as usize * h as usize * 3 / 2);
        let mut wide: Vec<u16> = Vec::new();
        // SAFETY: The mapped rows are read within the pitch and height D3D11 reports.
        unsafe {
            let area = D3D11_BOX { left: frame.x, top: frame.y, front: 0, right: frame.x + w, bottom: frame.y + h, back: 1 };
            context.CopySubresourceRegion(staging, 0, 0, 0, 0, texture, frame.index, Some(&area));
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            context.Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).context("Reading a decoded frame")?;
            let pitch = mapped.RowPitch as usize;
            let (w, h) = (w as usize, h as usize);
            let all = std::slice::from_raw_parts(mapped.pData.cast::<u8>().cast_const(), pitch * h * 3 / 2);
            for row in 0..h + h / 2 {
                if deep {
                    wide.extend(all[row * pitch..][..w * 2].as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)));
                } else {
                    out.extend_from_slice(&all[row * pitch..][..w]);
                }
            }
            context.Unmap(staging, 0);
        }
        if deep {
            out = if frame.is_hdr() {
                tone_map(&wide, frame.width as usize, frame.height as usize, frame.transfer == 18, frame.full_range)
            } else {
                // P010 keeps its 10 bits at the top of each 16.
                wide.iter().map(|v| (v >> 8) as u8).collect()
            };
        }
        Ok(out)
    }
}

/// A decoder whose frames come back as NV12 bytes, for thumbnails, exports
/// and the player's fallback.
pub(crate) struct D3d11va {
    decoder: VideoDecoder,
    reader: FrameReader,
    /// Output size, or the picture's own where 0.
    size: (u32, u32),
    shown: Vec<u8>,
    /// For MPEG-2, whose samples may split pictures: gathers whole ones.
    pictures: Option<Box<crate::mpeg2::Packetizer>>,
}

// SAFETY: As for `VideoDecoder`.
unsafe impl Send for D3d11va {}

impl D3d11va {
    /// A decoder on `device`, or on the default GPU when `None`. Frames come
    /// out `size`, or at their own where 0.
    pub fn new(device: Option<&ID3D11Device>, codec: VideoCodec, size: (u32, u32)) -> Result<Self> {
        let device = match device {
            Some(device) => device.clone(),
            None => video_device()?,
        };
        let decoder = VideoDecoder::gpu(&device, codec)?;
        let pictures = (codec == VideoCodec::Mpeg2).then(|| Box::new(crate::mpeg2::Packetizer::new()));
        Ok(Self { decoder, reader: FrameReader::new(), size, shown: Vec::new(), pictures })
    }

    /// Forgets every picture, for a seek.
    pub fn reset(&mut self) {
        self.decoder.reset();
        if let Some(pictures) = &mut self.pictures {
            pictures.reset();
        }
    }

    /// Decodes one access unit in Annex B form, or with `end` outputs what's left.
    pub fn send(&mut self, data: &[u8], time: i64, end: bool) -> Result<()> {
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

    pub fn ready(&self) -> bool {
        self.decoder.has_ready()
    }

    /// The next frame in display order, 8-bit, HDR tone mapped to BT.709.
    pub fn receive(&mut self) -> Option<Nv12<'_>> {
        let frame = self.decoder.receive()?;
        let data = self.reader.nv12(&frame).ok()?;
        let (w, h) = match self.size {
            (0, 0) => (frame.width, frame.height),
            size => size,
        };
        // Odd sides are scaled to even ones, then cut.
        let even = (w.next_multiple_of(2), h.next_multiple_of(2));
        self.shown =
            if even == (frame.width, frame.height) { data } else { scale_nv12(&data, frame.width, frame.height, even.0, even.1) };
        let (matrix, full_range) = if frame.is_hdr() { (1, false) } else { (frame.matrix, frame.full_range) };
        Some(Nv12 { time: frame.time, width: w, height: h, matrix, full_range, data: &self.shown })
    }
}

/// The reason inside an error, without its kind.
fn reason(err: &Error) -> String {
    match err {
        Error::Unsupported(why) => why.clone(),
        err => err.to_string(),
    }
}

/// A device on the default GPU with video support and its own locking.
pub(crate) fn video_device() -> Result<ID3D11Device> {
    let mut made = None;
    // SAFETY: Plain device creation; the out pointer is valid.
    unsafe {
        D3D11CreateDevice(
            None,
            D3D_DRIVER_TYPE_HARDWARE,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_VIDEO_SUPPORT,
            Some(&[D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0]),
            D3D11_SDK_VERSION,
            Some(&mut made),
            None,
            None,
        )
    }
    .context("Creating a D3D11 device for decoding")?;
    let device = made.ok_or(Error::Unsupported("D3D11 returned no device".into()))?;
    // SAFETY: Turns on the device's own locking.
    let _ = unsafe { device.cast::<ID3D11Multithread>()?.SetMultithreadProtected(true) };
    Ok(device)
}

/// A device every thread may use, as its own locking is on.
struct Shared(ID3D11Device);

// SAFETY: D3D11 devices are free-threaded; the immediate context has its lock on.
unsafe impl Send for Shared {}

/// A [`video_device`] kept for the process, for thumbnails and other short
/// reads one after another, and made again if the GPU was reset. It is
/// never released, so it doesn't go while the process ends.
pub(crate) fn shared_device() -> Result<ID3D11Device> {
    static DEVICE: std::sync::Mutex<Option<Shared>> = std::sync::Mutex::new(None);
    let mut device = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: A state query on a live device.
    if let Some(Shared(device)) = &*device
        && unsafe { device.GetDeviceRemovedReason() }.is_ok()
    {
        return Ok(device.clone());
    }
    Ok(device.insert(Shared(video_device()?)).0.clone())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::bitstream::nal_units;

    pub(crate) fn device() -> ID3D11Device {
        video_device().unwrap()
    }

    /// Splits Annex B data into access units at each access unit delimiter.
    fn access_units(data: &[u8]) -> Vec<Vec<u8>> {
        let mut units: Vec<Vec<u8>> = Vec::new();
        for nal in nal_units(data) {
            if nal[0] & 0x1f == 9 || units.is_empty() {
                units.push(Vec::new());
            }
            let unit = units.last_mut().unwrap();
            unit.extend_from_slice(&[0, 0, 0, 1]);
            unit.extend_from_slice(nal);
        }
        units
    }

    /// Decodes every WebM in TC_VP9_DIR through the demuxer and compares the
    /// frames with the NV12 next to it, from a reference decoder.
    #[test]
    #[ignore = "needs a GPU and TC_VP9_DIR"]
    fn vp9_matches_reference() {
        let dir = std::path::PathBuf::from(std::env::var("TC_VP9_DIR").unwrap());
        let device = video_device().unwrap();
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "webm") {
                continue;
            }
            let reference = std::fs::read(path.with_extension("nv12")).unwrap();
            let file = std::fs::File::open(&path).unwrap();
            let mut demuxer = crate::Demuxer::new(std::io::BufReader::new(file)).unwrap();
            let track = demuxer.tracks().iter().find(|t| matches!(t.kind, crate::TrackKind::Video { .. })).unwrap().clone();
            let crate::TrackKind::Video { codec, width, height } = track.kind else { unreachable!() };
            assert_eq!(codec, VideoCodec::Vp9);
            let frame_size = width as usize * height as usize * 3 / 2;
            let mut decoder = D3d11va::new(Some(&device), codec, (0, 0)).unwrap();
            let (mut frames, mut differing, mut worst) = (0usize, 0usize, 0u8);
            let mut times = Vec::new();
            let mut check = |time: i64, w: u32, h: u32, data: &[u8]| {
                assert_eq!((w, h), (width, height));
                let expected = &reference[frames * frame_size..][..frame_size];
                let diff = data.iter().zip(expected).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
                differing += (diff > 0) as usize;
                worst = worst.max(diff);
                times.push(time);
                frames += 1;
            };
            while let Some(packet) = demuxer.read().unwrap() {
                if packet.track != track.id {
                    continue;
                }
                decoder.send(&packet.data, packet.pts, false).unwrap();
                while let Some(f) = decoder.receive() {
                    check(f.time, f.width, f.height, f.data);
                }
            }
            decoder.send(&[], 0, true).unwrap();
            while let Some(f) = decoder.receive() {
                check(f.time, f.width, f.height, f.data);
            }
            eprintln!(
                "{}: {width}x{height}, {frames} of {} frames, {differing} differ (worst by {worst})",
                path.file_name().unwrap().to_string_lossy(),
                reference.len() / frame_size
            );
            assert_eq!(frames, reference.len() / frame_size);
            assert_eq!(differing, 0);
            assert!(times.windows(2).all(|w| w[1] > w[0]));
        }
    }

    /// Decodes every MKV in TC_AV1_DIR through the demuxer and compares the
    /// frames with `name.yuv` there, from a reference decoder: NV12, or
    /// P010 for 10-bit streams, whose top 8 bits come back. Frames may
    /// change size.
    #[test]
    #[ignore = "needs a GPU and TC_AV1_DIR"]
    fn av1_matches_reference() {
        let dir = std::path::PathBuf::from(std::env::var("TC_AV1_DIR").unwrap());
        let device = video_device().unwrap();
        let mut failed = Vec::new();
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "mkv") {
                continue;
            }
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let reference = std::fs::read(path.with_extension("yuv")).unwrap();
            let file = std::fs::File::open(&path).unwrap();
            let mut demuxer = crate::Demuxer::new(std::io::BufReader::new(file)).unwrap();
            let track = demuxer.tracks().iter().find(|t| matches!(t.kind, crate::TrackKind::Video { .. })).unwrap().clone();
            let mut decoder = VideoDecoder::new(&device, VideoCodec::Av1).unwrap();
            decoder.configure(&track.config).unwrap();
            let mut reader = FrameReader::new();
            let (mut frames, mut differing, mut worst, mut at) = (0usize, 0usize, 0u8, 0usize);
            let mut sizes = Vec::new();
            let mut check = |decoder: &mut VideoDecoder| {
                while let Some(frame) = decoder.receive() {
                    let (w, h) = (frame.width as usize, frame.height as usize);
                    let data = reader.nv12(&frame).unwrap();
                    let wide = frame.bit_depth > 8;
                    let size = w * h * 3 / 2 * if wide { 2 } else { 1 };
                    let Some(expected) = reference.get(at..at + size) else {
                        at = usize::MAX / 2;
                        frames += 1;
                        continue;
                    };
                    let expected: Vec<u8> =
                        if wide { expected.chunks(2).map(|b| (u16::from_le_bytes([b[0], b[1]]) >> 8) as u8).collect() } else { expected.to_vec() };
                    let diff = data.iter().zip(&expected).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
                    differing += (diff > 0) as usize;
                    worst = worst.max(diff);
                    if sizes.last() != Some(&(w, h)) {
                        sizes.push((w, h));
                    }
                    at += size;
                    frames += 1;
                }
            };
            let mut error = None;
            while let Some(packet) = demuxer.read().unwrap() {
                if packet.track != track.id {
                    continue;
                }
                if let Err(e) = decoder.decode(&packet.data, packet.pts) {
                    error = Some(e.to_string());
                    break;
                }
                check(&mut decoder);
            }
            decoder.flush().unwrap();
            check(&mut decoder);
            // GPUs have a smallest size they decode.
            if frames == 0 && error.as_deref().is_some_and(|e| e.contains("can't decode")) {
                eprintln!("{name}: skipped, {}", error.unwrap_or_default());
                continue;
            }
            eprintln!(
                "{name}: sizes {sizes:?}, {frames} frames, {} of {} reference bytes, {differing} differ (worst by {worst}){}",
                at.min(reference.len()),
                reference.len(),
                error.as_deref().map(|e| format!(", error: {e}")).unwrap_or_default()
            );
            if error.is_some() || differing > 0 || at != reference.len() {
                failed.push(name);
            }
        }
        assert!(failed.is_empty(), "{failed:?}");
    }

    /// Reads the first picture of TC_VP9_DIR's `a.webm` as BGRA and
    /// compares it with `a.bgra` there, from a reference converter that
    /// takes the nearest chroma sample too; then scaled down.
    #[test]
    #[ignore = "needs a GPU and TC_VP9_DIR"]
    fn reads_bgra() {
        let dir = std::path::PathBuf::from(std::env::var("TC_VP9_DIR").unwrap());
        let reference = std::fs::read(dir.join("a.bgra")).unwrap();
        let file = std::fs::File::open(dir.join("a.webm")).unwrap();
        let mut demuxer = crate::Demuxer::new(std::io::BufReader::new(file)).unwrap();
        let device = video_device().unwrap();
        let mut decoder = VideoDecoder::new(&device, VideoCodec::Vp9).unwrap();
        let mut reader = FrameReader::new();
        let frame = loop {
            let packet = demuxer.read().unwrap().unwrap();
            if packet.track == 1 {
                decoder.decode(&packet.data, packet.pts).unwrap();
            }
            if let Some(frame) = decoder.receive() {
                break frame;
            }
        };
        let full = reader.bgra(&frame, 0, 0).unwrap().to_vec();
        assert_eq!(full.len(), reference.len());
        let worst = full.iter().zip(&reference).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        let mean = full.iter().zip(&reference).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / full.len() as f64;
        eprintln!("full size: worst {worst}, mean {mean:.3}");
        assert!(worst <= 3);
        let small = reader.bgra(&frame, 161, 91).unwrap();
        assert_eq!(small.len(), 161 * 91 * 4);
        assert!(small.chunks(4).all(|p| p[3] == 255));
    }

    /// Decodes every MP4 in TC_HEVC10_DIR, 10-bit HEVC, and compares the
    /// 8-bit NV12 that comes back with `name.nv12` there, from a reference
    /// decoder, or for HDR with `name.ref.nv12`, another converter's SDR,
    /// which only roughly agrees.
    #[test]
    #[ignore = "needs a GPU and TC_HEVC10_DIR"]
    fn hevc10_matches_reference() {
        let dir = std::path::PathBuf::from(std::env::var("TC_HEVC10_DIR").unwrap());
        let device = video_device().unwrap();
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "mp4") {
                continue;
            }
            let (reference, exact) = match std::fs::read(path.with_extension("nv12")) {
                Ok(data) => (data, true),
                Err(_) => (std::fs::read(path.with_extension("ref.nv12")).unwrap(), false),
            };
            let open = || {
                let file = std::fs::File::open(&path).unwrap();
                let demuxer = crate::Demuxer::new(std::io::BufReader::new(file)).unwrap();
                let track = demuxer.tracks()[0].clone();
                (demuxer, track)
            };
            // What the frames say about themselves.
            let (mut demuxer, track) = open();
            let mut decoder = VideoDecoder::new(&device, VideoCodec::Hevc).unwrap();
            decoder.configure(&track.config).unwrap();
            let first = loop {
                let packet = demuxer.read().unwrap().unwrap();
                decoder.decode(&packet.data, packet.pts).unwrap();
                if let Some(frame) = decoder.receive() {
                    break frame;
                }
            };
            assert_eq!(first.bit_depth, 10);
            assert_eq!(first.is_hdr(), !exact);

            let (mut demuxer, track) = open();
            let crate::TrackKind::Video { width, height, .. } = track.kind else { unreachable!() };
            let frame_size = width as usize * height as usize * 3 / 2;
            let mut decoder = D3d11va::new(Some(&device), VideoCodec::Hevc, (0, 0)).unwrap();
            decoder.decoder.configure(&track.config).unwrap();
            let (mut frames, mut total, mut worst) = (0usize, 0f64, 0u8);
            let mut check = |data: &[u8]| {
                let expected = &reference[frames * frame_size..][..frame_size];
                worst = worst.max(data.iter().zip(expected).map(|(a, b)| a.abs_diff(*b)).max().unwrap());
                total += data.iter().zip(expected).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / frame_size as f64;
                frames += 1;
            };
            while let Some(packet) = demuxer.read().unwrap() {
                decoder.send(&packet.data, packet.pts, false).unwrap();
                while let Some(f) = decoder.receive() {
                    check(f.data);
                }
            }
            decoder.send(&[], 0, true).unwrap();
            while let Some(f) = decoder.receive() {
                check(f.data);
            }
            let mean = total / frames as f64;
            eprintln!("{}: {frames} frames, mean difference {mean:.2}, worst {worst}", path.file_name().unwrap().to_string_lossy());
            assert_eq!(frames, reference.len() / frame_size);
            assert!(if exact { mean < 0.6 && worst <= 2 } else { mean < 20.0 });
        }
    }

    /// A device on the CPU's software rasterizer, which decodes no video.
    pub(crate) fn warp_device() -> ID3D11Device {
        let mut made = None;
        // SAFETY: Plain device creation; the out pointer is valid.
        unsafe {
            D3D11CreateDevice(
                None,
                windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_WARP,
                HMODULE::default(),
                Default::default(),
                Some(&[D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0]),
                D3D11_SDK_VERSION,
                Some(&mut made),
                None,
                None,
            )
        }
        .unwrap();
        made.unwrap()
    }

    /// Every picture of `units` as NV12 bytes.
    fn pictures(decoder: &mut VideoDecoder, units: &[Vec<u8>]) -> Vec<Vec<u8>> {
        let mut reader = FrameReader::new();
        let mut out = Vec::new();
        for (i, unit) in units.iter().enumerate() {
            decoder.decode(unit, i as i64).unwrap();
            while let Some(frame) = decoder.receive() {
                out.push(reader.nv12(&frame).unwrap());
            }
        }
        decoder.flush().unwrap();
        while let Some(frame) = decoder.receive() {
            out.push(reader.nv12(&frame).unwrap());
        }
        out
    }

    #[test]
    fn decodes_h264_on_the_cpu_without_a_gpu_decoder() {
        let units = access_units(include_bytes!("../hwdec/testdata/a.264"));
        let device = warp_device();
        let mut decoder = VideoDecoder::new(&device, VideoCodec::H264).unwrap();
        assert!(decoder.is_cpu());
        let got = pictures(&mut decoder, &units);
        assert_eq!(got.len(), units.len());
        // The same pictures as the CPU decoder gives by itself.
        let mut cpu = crate::h264dec::H264Decoder::new().unwrap();
        let mut direct = Vec::new();
        for (i, unit) in units.iter().enumerate() {
            cpu.decode(unit, i as i64).unwrap();
            direct.extend(std::iter::from_fn(|| cpu.receive()));
        }
        cpu.flush().unwrap();
        direct.extend(std::iter::from_fn(|| cpu.receive()));
        for (got, f) in got.iter().zip(&direct) {
            let (w, h) = (f.width as usize, f.height as usize);
            let mut tight = Vec::new();
            for row in 0..h {
                tight.extend_from_slice(&f.data[row * f.stride..][..w]);
            }
            for row in 0..h / 2 {
                tight.extend_from_slice(&f.data[(f.rows + row) * f.stride..][..w]);
            }
            assert!(*got == tight);
        }
        // So does HEVC.
        assert!(VideoDecoder::new(&device, VideoCodec::Hevc).unwrap().is_cpu());
    }

    /// The test streams decode on the CPU to what a reference decoder gives.
    /// The order of pictures is left out.
    #[test]
    fn decodes_hevc_and_vp9_on_the_cpu() {
        // FNV-1a over each picture's visible rows, luma then chroma, then
        // over those sorted.
        let fnv = |data: &[u8]| {
            data.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &b| (hash ^ b as u64).wrapping_mul(0x100_0000_01b3))
        };
        let checksum = |frames: &[Vec<u8>]| {
            let mut each: Vec<u64> = frames.iter().map(|f| fnv(f)).collect();
            each.sort_unstable();
            fnv(&each.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<_>>())
        };
        let hevc = hevc_units;
        let ivf = |data| crate::webp::vp8::tests::ivf(data).into_iter().map(<[u8]>::to_vec).collect::<Vec<_>>();
        let cases = [
            ("c.265", VideoCodec::Hevc, hevc(include_bytes!("../hwdec/testdata/c.265")), 0x100b135848ddd183),
            ("d.265", VideoCodec::Hevc, hevc(include_bytes!("../hwdec/testdata/d.265")), 0x1a72883ad0c0df20),
            ("g.265", VideoCodec::Hevc, hevc(include_bytes!("../hwdec/testdata/g.265")), 0xd3ab12a5e184e3a5),
            ("h.265", VideoCodec::Hevc, hevc(include_bytes!("../hwdec/testdata/h.265")), 0xcc8c97e94480eaa3),
            ("i.ivf", VideoCodec::Vp9, ivf(include_bytes!("../hwdec/testdata/i.ivf")), 0x00af8bf72d162ef2),
            ("j.ivf", VideoCodec::Vp9, ivf(include_bytes!("../hwdec/testdata/j.ivf")), 0xd3d9fae68d4e7d95),
            ("k.ivf", VideoCodec::Vp9, ivf(include_bytes!("../hwdec/testdata/k.ivf")), 0x2219b300a7ec7b8d),
        ];
        let device = warp_device();
        for (name, codec, units, expected) in cases {
            let mut decoder = VideoDecoder::cpu(&device, codec).unwrap();
            let mut frames = Vec::new();
            for (time, unit) in units.iter().enumerate() {
                decoder.decode(unit, time as i64).unwrap();
                frames.extend(std::iter::from_fn(|| decoder.receive()).map(|f| raw(&f)));
            }
            decoder.flush().unwrap();
            frames.extend(std::iter::from_fn(|| decoder.receive()).map(|f| raw(&f)));
            assert_eq!((frames.len(), checksum(&frames)), (12, expected), "{name}");
        }
    }

    /// HEVC's access units, which start at a picture's first slice or the
    /// parameter sets ahead of it.
    fn hevc_units(data: &[u8]) -> Vec<Vec<u8>> {
        let mut units: Vec<Vec<u8>> = vec![Vec::new()];
        let mut has_slice = false;
        for nal in nal_units(data) {
            let (slice, first) = (nal[0] >> 1 & 0x3f < 32, nal.get(2).is_some_and(|b| b & 0x80 != 0));
            if has_slice && (!slice || first) {
                units.push(Vec::new());
                has_slice = false;
            }
            has_slice |= slice;
            units.last_mut().unwrap().extend([&[0, 0, 1], nal].concat());
        }
        units
    }

    /// A picture's visible area as it is on the GPU: tight NV12, or P010.
    fn raw(frame: &DecodedFrame) -> Vec<u8> {
        let bytes = if frame.bit_depth > 8 { 2 } else { 1 };
        let (w, h) = (frame.width, frame.height);
        // SAFETY: Readback through a staging texture, read within its pitch.
        unsafe {
            let texture = frame.texture.as_ref().unwrap();
            let device = texture.GetDevice().unwrap();
            let context = device.GetImmediateContext().unwrap();
            let desc = D3D11_TEXTURE2D_DESC {
                Width: w,
                Height: h,
                MipLevels: 1,
                ArraySize: 1,
                Format: if bytes == 2 { DXGI_FORMAT_P010 } else { DXGI_FORMAT_NV12 },
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_STAGING,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                ..Default::default()
            };
            let mut staging = None;
            device.CreateTexture2D(&desc, None, Some(&mut staging)).unwrap();
            let staging = staging.unwrap();
            let area = D3D11_BOX { left: frame.x, top: frame.y, front: 0, right: frame.x + w, bottom: frame.y + h, back: 1 };
            context.CopySubresourceRegion(&staging, 0, 0, 0, 0, texture, frame.index, Some(&area));
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).unwrap();
            let (pitch, w, h) = (mapped.RowPitch as usize, w as usize * bytes, h as usize);
            let all = std::slice::from_raw_parts(mapped.pData.cast::<u8>().cast_const(), pitch * h * 3 / 2);
            let out = (0..h + h / 2).flat_map(|row| all[row * pitch..][..w].to_vec()).collect();
            context.Unmap(&staging, 0);
            out
        }
    }

    /// Decodes `path` on `device` and compares every picture with
    /// `name.yuv` next to it, from a reference decoder: NV12, or P010 for
    /// more than 8 bits. Whether it matched, and whether the CPU decoded.
    fn matches_reference(device: &ID3D11Device, path: &std::path::Path) -> (bool, bool) {
        let reference = std::fs::read(path.with_extension("yuv")).unwrap();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let file = std::fs::File::open(path).unwrap();
        let mut demuxer = crate::Demuxer::new(std::io::BufReader::new(file)).unwrap();
        let track = demuxer.tracks().iter().find(|t| matches!(t.kind, crate::TrackKind::Video { .. })).unwrap().clone();
        let crate::TrackKind::Video { codec, .. } = track.kind else { unreachable!() };
        let mut decoder = VideoDecoder::new(device, codec).unwrap();
        let started = if decoder.is_cpu() { "the CPU" } else { "the GPU" };
        if !track.config.is_empty() {
            decoder.configure(&track.config).unwrap();
        }
        let (mut frames, mut differing, mut worst, mut at) = (0usize, 0usize, 0u16, 0usize);
        let mut last = None;
        let mut check = |decoder: &mut VideoDecoder| {
            while let Some(frame) = decoder.receive() {
                let data = raw(&frame);
                let expected = &reference[at.min(reference.len())..(at + data.len()).min(reference.len())];
                let diff = if frame.bit_depth > 8 {
                    let samples = |b: &[u8]| b.chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]]) >> 6).collect::<Vec<_>>();
                    samples(&data).iter().zip(samples(expected)).map(|(a, b)| a.abs_diff(b)).max().unwrap_or(0)
                } else {
                    data.iter().zip(expected).map(|(a, b)| a.abs_diff(*b) as u16).max().unwrap_or(0)
                };
                differing += (diff > 0 || expected.len() < data.len()) as usize;
                worst = worst.max(diff);
                assert!(last.is_none_or(|t| frame.time > t), "{name}: times out of order");
                last = Some(frame.time);
                if frames == 0 {
                    eprintln!(
                        "{name}: {}x{}, {} bits, matrix {}, transfer {}, full range {}",
                        frame.width, frame.height, frame.bit_depth, frame.matrix, frame.transfer, frame.full_range
                    );
                }
                at += data.len();
                frames += 1;
            }
        };
        while let Some(packet) = demuxer.read().unwrap() {
            if packet.track == track.id {
                decoder.decode(&packet.data, packet.pts).unwrap();
                check(&mut decoder);
            }
        }
        decoder.flush().unwrap();
        check(&mut decoder);
        let ended = if decoder.is_cpu() { "the CPU" } else { "the GPU" };
        eprintln!(
            "{name}: {started} then {ended}, {frames} frames, {at} of {} bytes, {differing} differ (worst by {worst})",
            reference.len()
        );
        (differing == 0 && at == reference.len(), decoder.is_cpu())
    }

    /// The streams in TC_WINCPU_DIR with a `.yuv` next to them.
    fn wincpu_streams() -> Vec<std::path::PathBuf> {
        let dir = std::path::PathBuf::from(std::env::var("TC_WINCPU_DIR").unwrap());
        let mut paths: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|e| e != "yuv") && path.with_extension("yuv").exists())
            .collect();
        paths.sort();
        paths
    }

    /// HEVC, VP9 and AV1 of TC_WINCPU_DIR decode on the CPU on a device that
    /// decodes no video, the same as a reference decoder.
    #[test]
    #[ignore = "needs TC_WINCPU_DIR and the system's decoders or the codec libraries"]
    fn cpu_matches_reference() {
        let device = warp_device();
        let failed: Vec<_> =
            wincpu_streams().into_iter().filter(|path| matches_reference(&device, path) != (true, true)).collect();
        assert!(failed.is_empty(), "{failed:?}");
    }

    /// The `_gop` streams of TC_WINCPU_DIR, a keyframe every 15 frames,
    /// decode on the CPU after a reset in the middle of their second group
    /// from the next keyframe on, as a reference decoder does.
    #[test]
    #[ignore = "needs TC_WINCPU_DIR and the system's decoders or the codec libraries"]
    fn cpu_resets() {
        let device = warp_device();
        for path in wincpu_streams().into_iter().filter(|p| p.file_stem().unwrap().to_string_lossy().ends_with("_gop")) {
            let reference = std::fs::read(path.with_extension("yuv")).unwrap();
            let file = std::fs::File::open(&path).unwrap();
            let mut demuxer = crate::Demuxer::new(std::io::BufReader::new(file)).unwrap();
            let track = demuxer.tracks().iter().find(|t| matches!(t.kind, crate::TrackKind::Video { .. })).unwrap().clone();
            let crate::TrackKind::Video { codec, .. } = track.kind else { unreachable!() };
            let packets: Vec<_> = std::iter::from_fn(|| demuxer.read().unwrap()).filter(|p| p.track == track.id).collect();
            let mut times: Vec<i64> = packets.iter().map(|p| p.pts).collect();
            times.sort_unstable();
            let mut decoder = VideoDecoder::cpu(&device, codec).unwrap();
            if !track.config.is_empty() {
                decoder.configure(&track.config).unwrap();
            }
            let mut got = Vec::new();
            for (i, packet) in packets.iter().enumerate() {
                if i == 20 {
                    decoder.reset();
                    got.clear();
                }
                decoder.decode(&packet.data, packet.pts).unwrap();
                got.extend(std::iter::from_fn(|| decoder.receive()).map(|f| (f.time, raw(&f))));
            }
            decoder.flush().unwrap();
            got.extend(std::iter::from_fn(|| decoder.receive()).map(|f| (f.time, raw(&f))));
            let key = packets[30].pts;
            let size = got[0].1.len();
            let same = got.iter().all(|(time, data)| {
                let index = times.binary_search(time).unwrap();
                *data == reference[index * size..][..size]
            });
            let from = got.first().map(|g| g.0);
            eprintln!("{}: {} frames after the reset, from {from:?}, same {same}", path.display(), got.len());
            assert!(same);
            assert_eq!(got.len(), packets.len() - 30);
            assert!(got.iter().all(|(time, _)| *time >= key));
        }
    }

    /// The same streams on a GPU that decodes them, which comes first; the
    /// CPU takes what it turns down, such as 10-bit VP9.
    #[test]
    #[ignore = "needs a GPU and TC_WINCPU_DIR"]
    fn gpu_comes_first() {
        let device = video_device().unwrap();
        for path in wincpu_streams() {
            let (same, cpu) = matches_reference(&device, &path);
            assert!(same, "{}", path.display());
            let name = path.file_name().unwrap().to_string_lossy();
            assert_eq!(cpu, name.starts_with("vp9_10"), "{name}");
        }
    }

    /// Frames asked for at an odd size through D3D11 come at that size, as
    /// the CPU's do, and read out as BGRA without running past their rows.
    #[test]
    #[ignore = "needs a GPU"]
    fn gpu_frames_keep_odd_sizes() {
        use crate::nvdec::{tests::first, Backend, Decoder};
        let units = access_units(include_bytes!("../hwdec/testdata/a.264"));
        let mut gpu = Backend::D3d11va(Box::new(D3d11va::new(None, VideoCodec::H264, (61, 35)).unwrap()));
        let mut cpu = Backend::new(Decoder::Cpu, None, VideoCodec::H264, (61, 35)).unwrap();
        let (a, b) = (first(&mut gpu, &units), first(&mut cpu, &units));
        assert_eq!((a.0, a.1, a.2, a.3, a.6.len()), (61, 35, 62, 36, 61 * 35 * 4));
        assert_eq!((a.0, a.1, a.4, &a.5), (b.0, b.1, b.4, &b.5));
        assert_eq!(a.6, b.6);
    }

    #[test]
    fn decodes_vp8_on_the_cpu() {
        let packets: Vec<Vec<u8>> =
            crate::webp::vp8::tests::ivf(crate::vp8dec::tests::CLIP).into_iter().map(<[u8]>::to_vec).collect();
        let device = warp_device();
        let mut decoder = VideoDecoder::new(&device, VideoCodec::Vp8).unwrap();
        assert!(decoder.is_cpu());
        assert!(VideoDecoder::gpu(&device, VideoCodec::Vp8).is_err());
        let got = pictures(&mut decoder, &packets);
        let mut cpu = crate::vp8dec::Vp8Decoder::new().unwrap();
        let mut direct = Vec::new();
        for (i, packet) in packets.iter().enumerate() {
            cpu.decode(packet, i as i64).unwrap();
            direct.extend(std::iter::from_fn(|| cpu.receive()));
        }
        assert_eq!(got.len(), packets.len() - 1);
        assert!(got.iter().zip(&direct).all(|(got, f)| *got == f.data));
    }

    #[test]
    fn decodes_mpeg2_on_the_cpu() {
        let packets = vec![crate::mpeg2dec::tests::CLIP.to_vec()];
        let device = warp_device();
        let mut decoder = VideoDecoder::new(&device, VideoCodec::Mpeg2).unwrap();
        assert!(decoder.is_cpu());
        assert!(VideoDecoder::gpu(&device, VideoCodec::Mpeg2).is_err());
        let got = pictures(&mut decoder, &packets);
        let mut cpu = crate::mpeg2dec::Mpeg2Decoder::new().unwrap();
        cpu.decode(&packets[0], 0).unwrap();
        cpu.flush().unwrap();
        let direct: Vec<_> = std::iter::from_fn(|| cpu.receive()).collect();
        assert_eq!(got.len(), 16);
        assert!(got.iter().zip(&direct).all(|(got, f)| *got == f.data));
    }

    /// The CPU's pictures match the GPU's, and the video processor the
    /// player draws with takes them.
    #[test]
    #[ignore = "needs a GPU"]
    fn cpu_pictures_match_the_gpu() {
        let units = access_units(include_bytes!("../hwdec/testdata/a.264"));
        let device = video_device().unwrap();
        let mut gpu = VideoDecoder::new(&device, VideoCodec::H264).unwrap();
        assert!(!gpu.is_cpu());
        let mut cpu = VideoDecoder::cpu(&device, VideoCodec::H264).unwrap();
        let (a, b) = (pictures(&mut gpu, &units), pictures(&mut cpu, &units));
        assert_eq!(a.len(), units.len());
        assert!(a == b);
        cpu.decode(&units[0], 0).unwrap();
        cpu.flush().unwrap();
        let frame = cpu.receive().unwrap();
        // SAFETY: Video processor objects on a live device.
        unsafe {
            use windows::Win32::Graphics::Direct3D11::*;
            let video: ID3D11VideoDevice = device.cast().unwrap();
            let content = D3D11_VIDEO_PROCESSOR_CONTENT_DESC {
                InputFrameFormat: D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE,
                InputWidth: frame.width,
                InputHeight: frame.height,
                OutputWidth: frame.width,
                OutputHeight: frame.height,
                Usage: D3D11_VIDEO_USAGE_PLAYBACK_NORMAL,
                ..Default::default()
            };
            let enumerator = video.CreateVideoProcessorEnumerator(&content).unwrap();
            let desc = D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC {
                FourCC: 0,
                ViewDimension: D3D11_VPIV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC_0 { Texture2D: D3D11_TEX2D_VPIV { MipSlice: 0, ArraySlice: frame.index } },
            };
            let mut view = None;
            video.CreateVideoProcessorInputView(frame.texture.as_ref().unwrap(), &enumerator, &desc, Some(&mut view)).unwrap();
            assert!(view.is_some());
        }
    }

    /// `each` of every picture of `units`, called as the picture comes.
    fn frames<T>(decoder: &mut VideoDecoder, units: &[Vec<u8>], mut each: impl FnMut(DecodedFrame) -> T) -> Vec<T> {
        let mut out = Vec::new();
        for (i, unit) in units.iter().enumerate() {
            decoder.decode(unit, i as i64).unwrap();
            out.extend(std::iter::from_fn(|| decoder.receive()).map(&mut each));
        }
        decoder.flush().unwrap();
        out.extend(std::iter::from_fn(|| decoder.receive()).map(&mut each));
        out
    }

    /// A picture's visible area from its planes in memory: tight NV12, or P010.
    fn planes(frame: &DecodedFrame) -> Vec<u8> {
        let bytes = if frame.bit_depth > 8 { 2 } else { 1 };
        let (w, h, stride) = (frame.width as usize * bytes, frame.height as usize, frame.stride().unwrap());
        let (luma, chroma) = (frame.luma().unwrap(), frame.chroma().unwrap());
        let luma = (0..h).flat_map(|row| &luma[row * stride..][..w]);
        luma.chain((0..h / 2).flat_map(|row| &chroma[row * stride..][..w])).copied().collect()
    }

    #[test]
    fn chooses_its_decoder() {
        // No video decoding here, so the CPU takes every stream.
        let device = warp_device();
        for codec in [VideoCodec::H264, VideoCodec::Hevc, VideoCodec::Vp8, VideoCodec::Av1] {
            assert_eq!(VideoDecoder::new(&device, codec).unwrap().decoder(), Decoder::Cpu);
            assert_eq!(VideoDecoder::with_decoder(&device, codec, Decoder::Cpu).unwrap().decoder(), Decoder::Cpu);
            assert!(VideoDecoder::with_decoder(&device, codec, Decoder::D3d11va).is_err());
        }
        for kind in [Decoder::MediaFoundation, Decoder::Nvdec] {
            let made = VideoDecoder::with_decoder(&device, VideoCodec::H264, kind);
            assert!(matches!(made, Err(Error::Unsupported(_))), "{kind:?}");
        }
    }

    /// The CPU's pictures come in memory, the same as on their textures,
    /// and without textures when only the CPU was asked for; BGRA read
    /// from memory is what reading the texture gives.
    #[test]
    fn cpu_pictures_in_memory() {
        let device = warp_device();
        let cases = [
            (VideoCodec::H264, access_units(include_bytes!("../hwdec/testdata/a.264")), 8, false),
            (VideoCodec::Hevc, hevc_units(include_bytes!("../hwdec/testdata/d.265")), 10, true),
            (VideoCodec::Hevc, hevc_units(include_bytes!("../hwdec/testdata/h.265")), 10, false),
        ];
        let mut reader = FrameReader::new();
        for (codec, units, bit_depth, hdr) in cases {
            let mut decoder = VideoDecoder::with_decoder(&device, codec, Decoder::Cpu).unwrap();
            let in_memory = frames(&mut decoder, &units, |f| f);
            assert!(!in_memory.is_empty());
            let mut next = in_memory.iter();
            // A texture is read before the next picture takes it.
            let textured = frames(&mut VideoDecoder::cpu(&device, codec).unwrap(), &units, |mut b| {
                let a = next.next().unwrap();
                assert!(a.texture.is_none() && b.texture.is_some());
                assert_eq!((a.bit_depth, a.is_hdr(), a.time), (bit_depth, hdr, b.time));
                let on_gpu = raw(&b);
                assert!(planes(a) == on_gpu && planes(&b) == on_gpu);
                let from_memory = reader.bgra(a, 0, 0).unwrap().to_vec();
                assert_eq!(from_memory.len(), a.width as usize * a.height as usize * 4);
                // Read as the GPU's pictures are.
                b.memory = None;
                assert!(b.luma().is_none());
                assert!(from_memory == reader.bgra(&b, 0, 0).unwrap());
                let small = reader.bgra(a, 61, 35).unwrap().to_vec();
                assert!(small == reader.bgra(&b, 61, 35).unwrap());
            });
            assert_eq!(textured.len(), in_memory.len());
        }
    }

    /// On a GPU that decodes them, D3D11 decodes alone when asked to and
    /// turns 10-bit VP9 down; `Auto` hands that to the CPU and says so.
    #[test]
    #[ignore = "needs a GPU"]
    fn gpu_or_cpu_as_asked() {
        let device = video_device().unwrap();
        let units = access_units(include_bytes!("../hwdec/testdata/a.264"));
        let mut decoder = VideoDecoder::with_decoder(&device, VideoCodec::H264, Decoder::D3d11va).unwrap();
        let got = frames(&mut decoder, &units, |f| f);
        assert_eq!((decoder.decoder(), got.len()), (Decoder::D3d11va, units.len()));
        assert!(got.iter().all(|f| f.texture.is_some() && f.luma().is_none()));

        let units: Vec<Vec<u8>> =
            crate::webp::vp8::tests::ivf(include_bytes!("../hwdec/testdata/j.ivf")).into_iter().map(<[u8]>::to_vec).collect();
        let mut decoder = VideoDecoder::new(&device, VideoCodec::Vp9).unwrap();
        assert_eq!(decoder.decoder(), Decoder::D3d11va);
        let got = frames(&mut decoder, &units, |f| f);
        assert_eq!((decoder.decoder(), got.len()), (Decoder::Cpu, 12));
        assert!(got.iter().all(|f| f.bit_depth == 10 && f.texture.is_some() && f.luma().is_some()));

        let mut decoder = VideoDecoder::with_decoder(&device, VideoCodec::Vp9, Decoder::D3d11va).unwrap();
        assert!(matches!(decoder.decode(&units[0], 0), Err(Error::Unsupported(_))));
        assert_eq!(decoder.decoder(), Decoder::D3d11va);
    }

    /// MPEG-2 on a GPU that decodes it: alone when asked to, its 4:2:2
    /// sequence an error then and handed to the CPU by `Auto`. VP8 goes to
    /// the GPU under `Auto` only where it decodes it alone.
    #[test]
    #[ignore = "needs a GPU that decodes MPEG-2"]
    fn mpeg2_and_vp8_as_asked() {
        let device = video_device().unwrap();
        let clip = crate::mpeg2dec::tests::CLIP;
        let second = (4..clip.len() - 4).find(|&i| clip[i..i + 4] == [0, 0, 1, crate::mpeg2::SEQUENCE]).unwrap();
        let (first, second) = (vec![clip[..second].to_vec()], vec![clip[second..].to_vec()]);
        let mut decoder = VideoDecoder::with_decoder(&device, VideoCodec::Mpeg2, Decoder::D3d11va).unwrap();
        let got = frames(&mut decoder, &first, |f| (f.texture.is_some(), f.interlaced));
        assert_eq!((decoder.decoder(), got), (Decoder::D3d11va, vec![(true, false); 8]));
        let mut decoder = VideoDecoder::with_decoder(&device, VideoCodec::Mpeg2, Decoder::D3d11va).unwrap();
        assert!(matches!(decoder.decode(&second[0], 0), Err(Error::Unsupported(_))));
        let mut decoder = VideoDecoder::new(&device, VideoCodec::Mpeg2).unwrap();
        assert_eq!(decoder.decoder(), Decoder::D3d11va);
        let got = frames(&mut decoder, &second, |f| f.luma().is_some());
        assert_eq!((decoder.decoder(), got), (Decoder::Cpu, vec![true; 8]));

        let alone = VideoDecoder::with_decoder(&device, VideoCodec::Vp8, Decoder::D3d11va);
        let auto = VideoDecoder::new(&device, VideoCodec::Vp8).unwrap();
        assert_eq!(auto.decoder() == Decoder::D3d11va, alone.is_ok());
    }

    fn drain(decoder: &mut VideoDecoder, out: &mut Vec<(i64, u32, u32)>) {
        while let Some(frame) = decoder.receive() {
            out.push((frame.time, frame.width, frame.height));
        }
    }

    /// Decodes TC_H264_ANNEXB, H.264 with delimiters whose size changes at
    /// an IDR, as Annex B, as length-prefixed units after an `avcC`, and
    /// with a reset in the middle.
    #[test]
    #[ignore = "needs a GPU and TC_H264_ANNEXB"]
    fn follows_size_changes_and_resets() {
        let data = std::fs::read(std::env::var("TC_H264_ANNEXB").unwrap()).unwrap();
        let units = access_units(&data);
        let device = video_device().unwrap();

        let mut decoder = VideoDecoder::new(&device, VideoCodec::H264).unwrap();
        let mut frames = Vec::new();
        for (i, unit) in units.iter().enumerate() {
            decoder.decode(unit, i as i64).unwrap();
            drain(&mut decoder, &mut frames);
        }
        decoder.flush().unwrap();
        drain(&mut decoder, &mut frames);
        let mut sizes: Vec<(u32, u32)> = frames.iter().map(|f| (f.1, f.2)).collect();
        sizes.dedup();
        eprintln!("annex b: {} units, {} frames, sizes {sizes:?}", units.len(), frames.len());
        // Times are decoding order here, so only each unit's coming back is checked.
        let mut times: Vec<i64> = frames.iter().map(|f| f.0).collect();
        times.sort_unstable();
        assert_eq!(times, (0..units.len() as i64).collect::<Vec<_>>());
        assert_eq!(sizes.len(), 2);

        // The same with length prefixes and the parameter sets in an avcC.
        let (mut sps, mut pps) = (None, None);
        for nal in nal_units(&data) {
            match nal[0] & 0x1f {
                7 if sps.is_none() => sps = Some(nal.to_vec()),
                8 if pps.is_none() => pps = Some(nal.to_vec()),
                _ => {}
            }
        }
        let (sps, pps) = (sps.unwrap(), pps.unwrap());
        let mut record = vec![1, sps[1], sps[2], sps[3], 0xff, 0xe1];
        record.extend_from_slice(&(sps.len() as u16).to_be_bytes());
        record.extend_from_slice(&sps);
        record.push(1);
        record.extend_from_slice(&(pps.len() as u16).to_be_bytes());
        record.extend_from_slice(&pps);
        let mut decoder = VideoDecoder::new(&device, VideoCodec::H264).unwrap();
        decoder.configure(&record).unwrap();
        let mut prefixed = Vec::new();
        for (i, unit) in units.iter().enumerate() {
            let mut out = Vec::new();
            for nal in nal_units(unit) {
                out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                out.extend_from_slice(nal);
            }
            decoder.decode(&out, i as i64).unwrap();
            drain(&mut decoder, &mut prefixed);
        }
        decoder.flush().unwrap();
        drain(&mut decoder, &mut prefixed);
        assert_eq!(prefixed, frames);

        // A reset drops what's held and waits for the next keyframe.
        let mut decoder = VideoDecoder::new(&device, VideoCodec::H264).unwrap();
        let mut seeked = Vec::new();
        for (i, unit) in units.iter().enumerate() {
            if i == units.len() / 3 {
                decoder.reset();
            }
            decoder.decode(unit, i as i64).unwrap();
            drain(&mut decoder, &mut seeked);
        }
        decoder.flush().unwrap();
        drain(&mut decoder, &mut seeked);
        let resumed = seeked.iter().filter(|f| f.0 >= units.len() as i64 / 3).map(|f| f.0).min();
        eprintln!("with a reset at {}: {} frames, resumed at {resumed:?}", units.len() / 3, seeked.len());
        assert!(seeked.iter().all(|f| f.0 < units.len() as i64 / 3 || f.0 >= resumed.unwrap()));
    }
}
