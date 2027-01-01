//! BGRA (captured) or NV12 and P010 (decoded) to NV12 with scaling, on the
//! GPU's video processor, HDR tone mapped on shaders first. The output is
//! BT.709 limited range, which the encoder tags the stream as.

use std::mem::ManuallyDrop;

use windows::core::{s, Interface, PCSTR};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::Fxc::{D3DCompile, D3DCOMPILE_OPTIMIZATION_LEVEL3};
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D11_SRV_DIMENSION_TEXTURE2D, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP};
use windows::Win32::Graphics::Direct3D11::{
    ID3D11Buffer, ID3D11Device, ID3D11DeviceContext, ID3D11PixelShader, ID3D11RasterizerState, ID3D11RenderTargetView,
    ID3D11ShaderResourceView, ID3D11VertexShader, D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_RENDER_TARGET,
    D3D11_BIND_SHADER_RESOURCE, D3D11_BOX, D3D11_BUFFER_DESC, D3D11_CULL_NONE, D3D11_FILL_SOLID, D3D11_RASTERIZER_DESC,
    D3D11_RENDER_TARGET_VIEW_DESC, D3D11_RENDER_TARGET_VIEW_DESC_0, D3D11_RTV_DIMENSION_TEXTURE2D,
    D3D11_SHADER_RESOURCE_VIEW_DESC, D3D11_SHADER_RESOURCE_VIEW_DESC_0, D3D11_TEX2D_RTV, D3D11_TEX2D_SRV,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_VIEWPORT,
    ID3D11Texture2D, ID3D11VideoContext, ID3D11VideoContext1, ID3D11VideoDevice, ID3D11VideoProcessor,
    ID3D11VideoProcessorEnumerator, ID3D11VideoProcessorEnumerator1, D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_INPUT,
    ID3D11VideoProcessorInputView, ID3D11VideoProcessorOutputView, D3D11_TEX2D_VPIV, D3D11_TEX2D_VPOV,
    D3D11_VIDEO_COLOR, D3D11_VIDEO_COLOR_0, D3D11_VIDEO_COLOR_YCbCrA, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE,
    D3D11_VIDEO_PROCESSOR_COLOR_SPACE, D3D11_VIDEO_PROCESSOR_CONTENT_DESC, D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_OUTPUT,
    D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC, D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC_0,
    D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC, D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC_0, D3D11_VIDEO_PROCESSOR_STREAM,
    D3D11_VIDEO_PROCESSOR_CAPS, D3D11_VIDEO_PROCESSOR_FEATURE_CAPS_MIRROR, D3D11_VIDEO_PROCESSOR_FEATURE_CAPS_ROTATION,
    D3D11_VIDEO_PROCESSOR_ROTATION,
    D3D11_VIDEO_USAGE_OPTIMAL_SPEED, D3D11_VPIV_DIMENSION_TEXTURE2D, D3D11_VPOV_DIMENSION_TEXTURE2D,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_COLOR_SPACE_TYPE, DXGI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P2020, DXGI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P601,
    DXGI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P709, DXGI_COLOR_SPACE_YCBCR_FULL_GHLG_TOPLEFT_P2020,
    DXGI_COLOR_SPACE_YCBCR_STUDIO_G2084_LEFT_P2020, DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P2020,
    DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P601, DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709,
    DXGI_COLOR_SPACE_YCBCR_STUDIO_GHLG_TOPLEFT_P2020, DXGI_FORMAT, DXGI_FORMAT_NV12, DXGI_FORMAT_P010,
    DXGI_FORMAT_R16G16_UNORM, DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_RATIONAL,
    DXGI_SAMPLE_DESC,
};

use crate::capture::Latest;
use crate::error::{Context, Error, Result};
use crate::gpu::Gpu;
use crate::overlay::blob;

pub(crate) struct Converter {
    video_device: ID3D11VideoDevice,
    video_context: ID3D11VideoContext,
    fps: u32,
    output_size: (u32, u32),
    targets: Vec<ID3D11Texture2D>,
    state: Option<State>,
    /// The part of the input to use, `(x, y, width, height)`; all of it by default.
    crop: Option<(u32, u32, u32, u32)>,
    /// Quarter turns clockwise.
    turns: u32,
    /// Mirrored left to right and top to bottom, before turning.
    flip: (bool, bool),
    /// Width and height of an input pixel.
    pixel_aspect: (u32, u32),
    /// Where the picture goes in the output, `(x, y, width, height)`; the
    /// largest part of its shape, centred, by default.
    place: Option<(u32, u32, u32, u32)>,
    /// Y, Cb and Cr of the output around the picture; black by default.
    background: Option<[u8; 3]>,
}

/// How a decoded picture's samples read: the texture's format and its
/// colour space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Samples {
    pub format: DXGI_FORMAT,
    pub space: DXGI_COLOR_SPACE_TYPE,
}

impl Samples {
    /// 8-bit BT.709 limited range, as Media Foundation's decoders give.
    pub const BT709: Self = Self { format: DXGI_FORMAT_NV12, space: DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709 };

    /// A picture of `bit_depth` with the matrix and transfer ITU-T H.273
    /// numbers. A stream that doesn't say is taken as BT.709.
    pub fn of(bit_depth: u8, matrix: u8, transfer: u8, full_range: bool) -> Self {
        let format = if bit_depth > 8 { DXGI_FORMAT_P010 } else { DXGI_FORMAT_NV12 };
        let space = match (transfer, matrix, full_range) {
            (16, ..) => DXGI_COLOR_SPACE_YCBCR_STUDIO_G2084_LEFT_P2020,
            (18, _, false) => DXGI_COLOR_SPACE_YCBCR_STUDIO_GHLG_TOPLEFT_P2020,
            (18, _, true) => DXGI_COLOR_SPACE_YCBCR_FULL_GHLG_TOPLEFT_P2020,
            (_, 9 | 10, false) => DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P2020,
            (_, 9 | 10, true) => DXGI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P2020,
            (_, 5 | 6, false) => DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P601,
            (_, 5 | 6, true) => DXGI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P601,
            (.., true) => DXGI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P709,
            _ => DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709,
        };
        Self { format, space }
    }

    /// The colour space in the older interface's bits, where it has one:
    /// YCbCr_Matrix (bit 2) 1 = BT.709; Nominal_Range (bits 4-5) 1 = 16-235, 2 = 0-255.
    fn bits(self) -> Option<u32> {
        let (matrix, full) = match self.space {
            DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709 => (0b100, false),
            DXGI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P709 => (0b100, true),
            DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P601 => (0, false),
            DXGI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P601 => (0, true),
            _ => return None,
        };
        (self.format == DXGI_FORMAT_NV12).then_some(matrix | if full { 0b10_0000 } else { 0b01_0000 })
    }
}

/// Everything tied to one input size and kind.
struct State {
    input_size: (u32, u32),
    /// Decoded NV12 rather than captured BGRA.
    yuv: bool,
    enumerator: ID3D11VideoProcessorEnumerator,
    processor: ID3D11VideoProcessor,
    outputs: Vec<ID3D11VideoProcessorOutputView>,
    input: Option<(u64, ID3D11VideoProcessorInputView)>,
    /// Views of decoder textures by (texture, array slice). Each view keeps
    /// its texture alive, so the address stays unique.
    frames: Vec<((usize, u32), ID3D11VideoProcessorInputView)>,
    /// The samples the processor is set for, and those it turned down.
    samples: Option<Samples>,
    refused: Vec<Samples>,
}

impl Converter {
    /// `targets` are the NV12 textures frames are converted into, by index.
    pub fn new(gpu: &Gpu, output_size: (u32, u32), fps: u32, targets: Vec<ID3D11Texture2D>) -> Result<Self> {
        Ok(Self {
            video_device: gpu.device.cast().context("The GPU has no video processor")?,
            video_context: gpu.context.cast().context("The GPU has no video processor")?,
            fps,
            output_size,
            targets,
            state: None,
            crop: None,
            turns: 0,
            flip: (false, false),
            pixel_aspect: (1, 1),
            place: None,
            background: None,
        })
    }

    /// Uses only `crop` of the input, `(x, y, width, height)`, and turns it
    /// `turns` quarter turns clockwise.
    pub fn set_view(&mut self, crop: Option<(u32, u32, u32, u32)>, turns: u32) {
        self.crop = crop;
        self.turns = turns % 4;
        self.state = None;
    }

    /// Mirrors the input left to right and top to bottom, before turning it.
    pub fn set_flip(&mut self, flip: (bool, bool)) {
        self.flip = flip;
        self.state = None;
    }

    /// Puts the picture at `place` of the output, `(x, y, width, height)`,
    /// with `background` (Y, Cb and Cr) around it.
    pub fn set_place(&mut self, place: (u32, u32, u32, u32), background: [u8; 3]) {
        self.place = Some(place);
        self.background = Some(background);
        self.state = None;
    }

    /// Takes input pixels as `(width, height)` wide and high, not square.
    pub fn set_pixel_aspect(&mut self, (num, den): (u32, u32)) {
        self.pixel_aspect = if num > 0 && den > 0 { (num, den) } else { (1, 1) };
    }

    /// Scales the latest frame into target `slot`, keeping its aspect ratio.
    pub fn convert(&mut self, latest: &Latest, slot: usize) -> Result<()> {
        let Some(texture) = &latest.texture else { return Ok(()) };
        if self.state.as_ref().is_none_or(|state| state.input_size != latest.size || state.yuv) {
            self.state = Some(self.build(latest.size, false)?);
        }
        let state = self.state.as_mut().unwrap();
        if state.input.as_ref().is_none_or(|(generation, _)| *generation != latest.generation) {
            let desc = D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC {
                FourCC: 0,
                ViewDimension: D3D11_VPIV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_VPIV { MipSlice: 0, ArraySlice: 0 },
                },
            };
            let mut view = None;
            unsafe { self.video_device.CreateVideoProcessorInputView(texture, &state.enumerator, &desc, Some(&mut view)) }
                .context("Creating the converter input")?;
            state.input = view.map(|view| (latest.generation, view));
        }
        let Some((_, input)) = state.input.clone() else { return Ok(()) };
        self.blit(&input, (0, 0), latest.size, slot)
    }

    /// Scales slice `slice` of a decoded BT.709 NV12 `texture`, whose
    /// picture is `size`, into target `slot`.
    pub fn convert_decoded(&mut self, texture: &ID3D11Texture2D, slice: u32, size: (u32, u32), slot: usize) -> Result<()> {
        self.convert_picture(texture, slice, (0, 0, size.0, size.1), Samples::BT709, slot)
    }

    /// Whether the video processor reads `samples` into the output, for
    /// pictures of `size`.
    pub fn takes(&mut self, samples: Samples, size: (u32, u32)) -> Result<bool> {
        self.prepare(size)?;
        Ok(self.set_samples(samples).is_ok())
    }

    /// Scales the `(x, y, width, height)` part of slice `slice` of a decoded
    /// `texture` holding `samples` into target `slot`. HDR is tone mapped to
    /// SDR by the video processor, where [`takes`](Self::takes) says it can.
    pub fn convert_picture(
        &mut self,
        texture: &ID3D11Texture2D,
        slice: u32,
        (x, y, width, height): (u32, u32, u32, u32),
        samples: Samples,
        slot: usize,
    ) -> Result<()> {
        self.prepare((width, height))?;
        self.set_samples(samples)?;
        let state = self.state.as_mut().unwrap();
        let key = (texture.as_raw() as usize, slice);
        let input = match state.frames.iter().find(|(k, _)| *k == key) {
            Some((_, view)) => view.clone(),
            None => {
                let desc = D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC {
                    FourCC: 0,
                    ViewDimension: D3D11_VPIV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC_0 {
                        Texture2D: D3D11_TEX2D_VPIV { MipSlice: 0, ArraySlice: slice },
                    },
                };
                let mut view = None;
                unsafe {
                    self.video_device.CreateVideoProcessorInputView(texture, &state.enumerator, &desc, Some(&mut view))
                }
                .context("Creating the converter input")?;
                let view = view.ok_or(Error::Unsupported("no converter input view".into()))?;
                // The decoder keeps a fixed pool; a long list means it was replaced.
                if state.frames.len() >= 64 {
                    state.frames.clear();
                }
                state.frames.push((key, view.clone()));
                view
            }
        };
        self.blit(&input, (x, y), (width, height), slot)
    }

    /// The processor for decoded pictures of `size`.
    fn prepare(&mut self, size: (u32, u32)) -> Result<()> {
        if self.state.as_ref().is_none_or(|state| state.input_size != size || !state.yuv) {
            self.state = Some(self.build(size, true)?);
        }
        Ok(())
    }

    /// Sets the processor for pictures holding `samples`, unless it can't read them.
    fn set_samples(&mut self, samples: Samples) -> Result<()> {
        let state = self.state.as_mut().ok_or(Error::Unsupported("no converter".into()))?;
        if state.samples == Some(samples) {
            return Ok(());
        }
        let refused = || Error::Unsupported("the GPU's video processor can't read the picture's colours".into());
        if state.refused.contains(&samples) {
            return Err(refused());
        }
        let output = Samples::BT709;
        // SAFETY: Format checks and state changes on live objects.
        let set = unsafe {
            let input = state.enumerator.CheckVideoProcessorFormat(samples.format).unwrap_or(0);
            if input & D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_INPUT.0 as u32 == 0 {
                false
            } else if let (Ok(enumerator), Ok(context)) = (
                state.enumerator.cast::<ID3D11VideoProcessorEnumerator1>(),
                self.video_context.cast::<ID3D11VideoContext1>(),
            ) {
                let converts = enumerator.CheckVideoProcessorFormatConversion(
                    samples.format,
                    samples.space,
                    output.format,
                    output.space,
                );
                if converts.is_ok_and(|b| b.as_bool()) {
                    context.VideoProcessorSetStreamColorSpace1(&state.processor, 0, samples.space);
                    context.VideoProcessorSetOutputColorSpace1(&state.processor, output.space);
                    true
                } else {
                    false
                }
            } else if let Some(bits) = samples.bits() {
                let space = D3D11_VIDEO_PROCESSOR_COLOR_SPACE { _bitfield: bits };
                self.video_context.VideoProcessorSetStreamColorSpace(&state.processor, 0, &space);
                true
            } else {
                false
            }
        };
        if !set {
            state.refused.push(samples);
            return Err(refused());
        }
        state.samples = Some(samples);
        Ok(())
    }

    /// Crops, turns and scales the `size` picture at `origin` of `input` into target `slot`.
    fn blit(
        &mut self,
        input: &ID3D11VideoProcessorInputView,
        (x, y): (u32, u32),
        size: (u32, u32),
        slot: usize,
    ) -> Result<()> {
        let state = self.state.as_ref().unwrap();
        let mut source = crop_rect(self.crop, size);
        let (x, y) = (x as i32, y as i32);
        (source.left, source.right) = (source.left + x, source.right + x);
        (source.top, source.bottom) = (source.top + y, source.bottom + y);
        let (mut in_w, mut in_h) = ((source.right - source.left) as u32, (source.bottom - source.top) as u32);
        let (num, den) = self.pixel_aspect;
        in_w = (in_w as u64 * num as u64 / den as u64).max(1) as u32;
        if self.turns % 2 == 1 {
            (in_w, in_h) = (in_h, in_w);
        }
        let (out_w, out_h) = self.output_size;
        let dest = match self.place {
            Some((x, y, w, h)) => RECT { left: x as i32, top: y as i32, right: (x + w) as i32, bottom: (y + h) as i32 },
            None => fit(in_w, in_h, out_w, out_h),
        };
        unsafe {
            let ctx = &self.video_context;
            ctx.VideoProcessorSetStreamSourceRect(&state.processor, 0, true, Some(&source));
            ctx.VideoProcessorSetStreamDestRect(&state.processor, 0, true, Some(&dest));
            let stream = D3D11_VIDEO_PROCESSOR_STREAM {
                Enable: true.into(),
                pInputSurface: ManuallyDrop::new(Some(input.clone())),
                ..Default::default()
            };
            let mut streams = [stream];
            let blt = ctx.VideoProcessorBlt(&state.processor, &state.outputs[slot], 0, &streams);
            ManuallyDrop::drop(&mut streams[0].pInputSurface);
            blt.context("Converting the frame")
        }
    }

    fn build(&self, input_size: (u32, u32), yuv: bool) -> Result<State> {
        let rate = DXGI_RATIONAL { Numerator: self.fps, Denominator: 1 };
        let content = D3D11_VIDEO_PROCESSOR_CONTENT_DESC {
            InputFrameFormat: D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE,
            InputFrameRate: rate,
            InputWidth: input_size.0,
            InputHeight: input_size.1,
            OutputFrameRate: rate,
            OutputWidth: self.output_size.0,
            OutputHeight: self.output_size.1,
            Usage: D3D11_VIDEO_USAGE_OPTIMAL_SPEED,
        };
        unsafe {
            let enumerator =
                self.video_device.CreateVideoProcessorEnumerator(&content).context("Creating the converter")?;
            let support = enumerator.CheckVideoProcessorFormat(DXGI_FORMAT_NV12).context("Checking NV12 output")?;
            if support & D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_OUTPUT.0 as u32 == 0 {
                return Err(Error::Unsupported("the GPU's video processor can't output NV12".into()));
            }
            let processor =
                self.video_device.CreateVideoProcessor(&enumerator, 0).context("Creating the converter")?;
            let ctx = &self.video_context;
            // Bitfields: RGB_Range (bit 1) 0 = full; YCbCr_Matrix (bit 2) 1 = BT.709;
            // Nominal_Range (bits 4-5) 1 = 16-235.
            let input_space = if yuv { 0b01_0100 } else { 0 };
            ctx.VideoProcessorSetStreamColorSpace(&processor, 0, &D3D11_VIDEO_PROCESSOR_COLOR_SPACE { _bitfield: input_space });
            ctx.VideoProcessorSetOutputColorSpace(&processor, &D3D11_VIDEO_PROCESSOR_COLOR_SPACE { _bitfield: 0b01_0100 });
            ctx.VideoProcessorSetStreamAutoProcessingMode(&processor, 0, false);
            ctx.VideoProcessorSetStreamFrameFormat(&processor, 0, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE);
            if self.turns != 0 {
                let mut caps = D3D11_VIDEO_PROCESSOR_CAPS::default();
                enumerator.GetVideoProcessorCaps(&mut caps).context("Reading the converter's abilities")?;
                if caps.FeatureCaps & D3D11_VIDEO_PROCESSOR_FEATURE_CAPS_ROTATION.0 as u32 == 0 {
                    return Err(Error::Unsupported("the GPU's video processor can't turn pictures".into()));
                }
                let rotation = D3D11_VIDEO_PROCESSOR_ROTATION(self.turns as i32);
                ctx.VideoProcessorSetStreamRotation(&processor, 0, true, rotation);
            }
            if self.flip != (false, false) {
                let mut caps = D3D11_VIDEO_PROCESSOR_CAPS::default();
                enumerator.GetVideoProcessorCaps(&mut caps).context("Reading the converter's abilities")?;
                let mirrors = caps.FeatureCaps & D3D11_VIDEO_PROCESSOR_FEATURE_CAPS_MIRROR.0 as u32 != 0;
                let context = self.video_context.cast::<ID3D11VideoContext1>().ok();
                let Some(context) = context.filter(|_| mirrors) else {
                    return Err(Error::Unsupported("the GPU's video processor can't mirror pictures".into()));
                };
                // It mirrors before it turns.
                context.VideoProcessorSetStreamMirror(&processor, 0, true, self.flip.0, self.flip.1);
            }
            // Bars around a resized window come out black.
            let (y, cb, cr) = match self.background {
                Some([y, cb, cr]) => (y as f32 / 255., cb as f32 / 255., cr as f32 / 255.),
                None => (16. / 255., 0.5, 0.5),
            };
            let black = D3D11_VIDEO_COLOR {
                Anonymous: D3D11_VIDEO_COLOR_0 { YCbCr: D3D11_VIDEO_COLOR_YCbCrA { Y: y, Cb: cb, Cr: cr, A: 1. } },
            };
            ctx.VideoProcessorSetOutputBackgroundColor(&processor, true, &black);

            let desc = D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC {
                ViewDimension: D3D11_VPOV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC_0 { Texture2D: D3D11_TEX2D_VPOV { MipSlice: 0 } },
            };
            let mut outputs = Vec::with_capacity(self.targets.len());
            for target in &self.targets {
                let mut view = None;
                self.video_device
                    .CreateVideoProcessorOutputView(target, &enumerator, &desc, Some(&mut view))
                    .context("Creating the converter output")?;
                outputs.push(view.ok_or(Error::Unsupported("no converter output view".into()))?);
            }
            Ok(State {
                input_size,
                yuv,
                enumerator,
                processor,
                outputs,
                input: None,
                frames: Vec::new(),
                samples: None,
                refused: Vec::new(),
            })
        }
    }
}

/// HDR to SDR on shaders, as `frame::tone_map` does it on the CPU: P010
/// BT.2020 PQ or HLG in, 8-bit BT.709 limited range NV12 out.
const TONE_MAP: &str = r"
Texture2D<float> luma_plane : register(t0);
Texture2D<float2> chroma_plane : register(t1);
cbuffer Signal : register(b0) { uint hlg; uint full_range; uint2 unused; };

float4 quad(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2(id & 1, id >> 1);
    return float4(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1);
}

// P010 keeps its 10 bits at the top of each 16.
float code(float v) { return round(v * 65535.0 / 64.0); }

// Light in units of SDR white (203 nits) for a code value in 0..1.
float light(float e) {
    e = round(saturate(e) * 1023.0) / 1023.0;
    if (hlg != 0) {
        float scene = e <= 0.5 ? e * e / 3.0 : exp((e - 0.5599107) / 0.17883277) / 12.0 + 0.02372241;
        return pow(scene, 1.2) * 1000.0 / 203.0;
    }
    float p = pow(e, 1.0 / 78.84375);
    return pow(max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578) * 10000.0 / 203.0;
}

float encode(float l) {
    l = floor(saturate(l) * 4095.0) / 4095.0;
    return l < 0.018 ? 4.5 * l : 1.099 * pow(l, 0.45) - 0.099;
}

float shoulder(float x) { return x <= 0.7 ? x : 0.7 + 0.3 * (1.0 - exp(-(x - 0.7) / 0.3)); }

// BT.709 R'G'B' of one sample.
float3 sdr(float y, float2 c) {
    float y_off = full_range != 0 ? 0.0 : 64.0;
    float y_range = full_range != 0 ? 1023.0 : 876.0;
    float c_range = full_range != 0 ? 1023.0 : 896.0;
    float l = (y - y_off) / y_range;
    float2 uv = (c - 512.0) / c_range;
    float3 lin = float3(
        light(l + 1.4746 * uv.y), light(l - 0.164553 * uv.x - 0.571353 * uv.y), light(l + 1.8814 * uv.x));
    float3 rgb = float3(
        dot(lin, float3(1.6605, -0.5876, -0.0728)),
        dot(lin, float3(-0.1246, 1.1329, -0.0083)),
        dot(lin, float3(-0.0182, -0.1006, 1.1187)));
    float peak = max(rgb.r, max(rgb.g, rgb.b));
    rgb *= peak > 0.0 ? shoulder(peak) / peak : 0.0;
    return float3(encode(rgb.r), encode(rgb.g), encode(rgb.b));
}

float2 chroma_at(int2 at) {
    float2 c = chroma_plane.Load(int3(at, 0));
    return float2(code(c.x), code(c.y));
}

float4 luma(float4 p : SV_Position) : SV_Target {
    int2 at = int2(p.xy);
    float3 rgb = sdr(code(luma_plane.Load(int3(at, 0))), chroma_at(at / 2));
    return (16.0 + 219.0 * dot(rgb, float3(0.2126, 0.7152, 0.0722))) / 255.0;
}

float4 chroma(float4 p : SV_Position) : SV_Target {
    int2 at = int2(p.xy);
    float2 c = chroma_at(at);
    float2 sum = 0.0;
    for (int i = 0; i < 4; i++) {
        float3 rgb = sdr(code(luma_plane.Load(int3(at * 2 + int2(i & 1, i >> 1), 0))), c);
        float y = dot(rgb, float3(0.2126, 0.7152, 0.0722));
        sum += float2((rgb.b - y) / 1.8556, (rgb.r - y) / 1.5748);
    }
    return float4(clamp(128.0 + 224.0 * sum / 4.0, 16.0, 240.0) / 255.0, 0, 0);
}
";

/// Tone maps HDR pictures to SDR on the GPU, into an NV12 texture the
/// video processor then reads.
pub(crate) struct ToneMap {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    vertex: ID3D11VertexShader,
    luma: ID3D11PixelShader,
    chroma: ID3D11PixelShader,
    raster: ID3D11RasterizerState,
    signal: ID3D11Buffer,
    /// The signal the constant buffer holds.
    set: Option<(bool, bool)>,
    /// For one picture size: the P010 copy with its plane views, and the
    /// NV12 result with its plane targets.
    planes: Option<Planes>,
}

struct Planes {
    size: (u32, u32),
    source: ID3D11Texture2D,
    reads: [Option<ID3D11ShaderResourceView>; 2],
    target: ID3D11Texture2D,
    writes: [ID3D11RenderTargetView; 2],
}

impl ToneMap {
    pub fn new(device: &ID3D11Device) -> Result<Self> {
        let compile = |entry: PCSTR, target: PCSTR| -> Result<Vec<u8>> {
            let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
            // SAFETY: The source and names outlive the call.
            let compiled = unsafe {
                D3DCompile(
                    TONE_MAP.as_ptr().cast(),
                    TONE_MAP.len(),
                    s!("tone map"),
                    None,
                    None,
                    entry,
                    target,
                    D3DCOMPILE_OPTIMIZATION_LEVEL3,
                    0,
                    &mut code,
                    Some(&mut errors),
                )
            };
            if let Err(err) = compiled {
                // SAFETY: The blob is the compiler's own.
                let message = errors.map(|e| unsafe { blob(&e) }).map(|b| String::from_utf8_lossy(&b).into_owned());
                let message = message.unwrap_or(err.message());
                return Err(Error::Unsupported(format!("compiling the tone map shader: {message}")));
            }
            // SAFETY: As above.
            Ok(code.map(|c| unsafe { blob(&c) }).unwrap_or_default())
        };
        let (vs, ps_luma, ps_chroma) =
            (
                compile(s!("quad"), s!("vs_4_0"))?,
                compile(s!("luma"), s!("ps_4_0"))?,
                compile(s!("chroma"), s!("ps_4_0"))?,
            );
        let missing = || Error::Unsupported("the GPU made no tone map object".into());
        // SAFETY: Object creation on a live device; descriptors outlive the calls.
        unsafe {
            let (mut vertex, mut luma, mut chroma) = (None, None, None);
            device.CreateVertexShader(&vs, None, Some(&mut vertex)).context("Creating the tone map shader")?;
            device.CreatePixelShader(&ps_luma, None, Some(&mut luma)).context("Creating the tone map shader")?;
            device.CreatePixelShader(&ps_chroma, None, Some(&mut chroma)).context("Creating the tone map shader")?;
            let raster_desc = D3D11_RASTERIZER_DESC {
                FillMode: D3D11_FILL_SOLID,
                CullMode: D3D11_CULL_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            };
            let mut raster = None;
            device.CreateRasterizerState(&raster_desc, Some(&mut raster)).context("Creating the tone map rasterizer")?;
            let buffer_desc = D3D11_BUFFER_DESC {
                ByteWidth: 16,
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                ..Default::default()
            };
            let mut signal = None;
            device.CreateBuffer(&buffer_desc, None, Some(&mut signal)).context("Creating the tone map constants")?;
            Ok(Self {
                device: device.clone(),
                context: device.GetImmediateContext().context("Creating the tone map")?,
                vertex: vertex.ok_or_else(missing)?,
                luma: luma.ok_or_else(missing)?,
                chroma: chroma.ok_or_else(missing)?,
                raster: raster.ok_or_else(missing)?,
                signal: signal.ok_or_else(missing)?,
                set: None,
                planes: None,
            })
        }
    }

    /// Tone maps the `(x, y, width, height)` part of slice `slice` of a P010
    /// `texture`, HLG or else PQ, into an NV12 texture of that size.
    pub fn run(
        &mut self,
        texture: &ID3D11Texture2D,
        slice: u32,
        area: (u32, u32, u32, u32),
        hlg: bool,
        full_range: bool,
    ) -> Result<ID3D11Texture2D> {
        let (x, y, width, height) = area;
        let size = (width & !1, height & !1);
        if self.planes.as_ref().is_none_or(|p| p.size != size) {
            self.planes = None;
            self.planes = Some(self.planes(size)?);
        }
        let planes = self.planes.as_ref().unwrap();
        let ctx = &self.context;
        // SAFETY: Copies and draws on live objects of one device.
        unsafe {
            if self.set != Some((hlg, full_range)) {
                let constants = [hlg as u32, full_range as u32, 0, 0];
                ctx.UpdateSubresource(&self.signal, 0, None, constants.as_ptr().cast(), 0, 0);
                self.set = Some((hlg, full_range));
            }
            let area = D3D11_BOX { left: x, top: y, front: 0, right: x + size.0, bottom: y + size.1, back: 1 };
            ctx.CopySubresourceRegion(&planes.source, 0, 0, 0, 0, texture, slice, Some(&area));
            ctx.IASetInputLayout(None);
            ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            ctx.VSSetShader(&self.vertex, None);
            ctx.PSSetShaderResources(0, Some(&planes.reads));
            ctx.PSSetConstantBuffers(0, Some(&[Some(self.signal.clone())]));
            ctx.OMSetBlendState(None, None, u32::MAX);
            ctx.RSSetState(&self.raster);
            for (view, shader, scale) in [(&planes.writes[0], &self.luma, 1), (&planes.writes[1], &self.chroma, 2)] {
                ctx.OMSetRenderTargets(Some(&[Some(view.clone())]), None);
                ctx.RSSetViewports(Some(&[D3D11_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: (size.0 / scale) as f32,
                    Height: (size.1 / scale) as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]));
                ctx.PSSetShader(shader, None);
                ctx.Draw(4, 0);
            }
            ctx.OMSetRenderTargets(None, None);
            ctx.PSSetShaderResources(0, Some(&[None, None]));
        }
        Ok(planes.target.clone())
    }

    fn planes(&self, size: (u32, u32)) -> Result<Planes> {
        let device = &self.device;
        let texture = |format, bind: i32| -> Result<ID3D11Texture2D> {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: size.0,
                Height: size.1,
                MipLevels: 1,
                ArraySize: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: bind as u32,
                ..Default::default()
            };
            let mut made = None;
            // SAFETY: Texture creation on a live device.
            unsafe { device.CreateTexture2D(&desc, None, Some(&mut made)) }.context("Creating a tone map texture")?;
            made.ok_or(Error::Unsupported("no tone map texture".into()))
        };
        let source = texture(DXGI_FORMAT_P010, D3D11_BIND_SHADER_RESOURCE.0)?;
        let target = texture(DXGI_FORMAT_NV12, D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0)?;
        let read = |format| -> Result<Option<ID3D11ShaderResourceView>> {
            let desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D11_SRV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1 },
                },
            };
            let mut view = None;
            // SAFETY: A view of a live texture.
            unsafe { device.CreateShaderResourceView(&source, Some(&desc), Some(&mut view)) }
                .context("Reading a P010 plane")?;
            Ok(view)
        };
        let write = |format| -> Result<ID3D11RenderTargetView> {
            let desc = D3D11_RENDER_TARGET_VIEW_DESC {
                Format: format,
                ViewDimension: D3D11_RTV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_RENDER_TARGET_VIEW_DESC_0 { Texture2D: D3D11_TEX2D_RTV { MipSlice: 0 } },
            };
            let mut view = None;
            // SAFETY: As above.
            unsafe { device.CreateRenderTargetView(&target, Some(&desc), Some(&mut view)) }
                .context("Writing an NV12 plane")?;
            view.ok_or(Error::Unsupported("no NV12 plane view".into()))
        };
        Ok(Planes {
            size,
            reads: [read(DXGI_FORMAT_R16_UNORM)?, read(DXGI_FORMAT_R16G16_UNORM)?],
            writes: [write(DXGI_FORMAT_R8_UNORM)?, write(DXGI_FORMAT_R8G8_UNORM)?],
            source,
            target,
        })
    }
}

/// `crop` inside a picture of `size`, on even pixels; all of it without one.
fn crop_rect(crop: Option<(u32, u32, u32, u32)>, (width, height): (u32, u32)) -> RECT {
    let Some((x, y, w, h)) = crop else {
        return RECT { left: 0, top: 0, right: width as i32, bottom: height as i32 };
    };
    let (x, y) = (x.min(width.saturating_sub(2)) & !1, y.min(height.saturating_sub(2)) & !1);
    let (w, h) = (w.clamp(2, width - x) & !1, h.clamp(2, height - y) & !1);
    RECT { left: x as i32, top: y as i32, right: (x + w) as i32, bottom: (y + h) as i32 }
}

/// The largest rectangle of the input's aspect ratio centered in the output, on even pixels.
fn fit(in_w: u32, in_h: u32, out_w: u32, out_h: u32) -> RECT {
    let (in_w, in_h, out_w, out_h) = (in_w as u64, in_h as u64, out_w as u64, out_h as u64);
    let (w, h) = if in_w * out_h > out_w * in_h { (out_w, in_h * out_w / in_w) } else { (in_w * out_h / in_h, out_h) };
    let (w, h) = (w.max(2) & !1, h.max(2) & !1);
    let (x, y) = (((out_w - w) / 2) & !1, ((out_h - h) / 2) & !1);
    RECT { left: x as i32, top: y as i32, right: (x + w) as i32, bottom: (y + h) as i32 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_CPU_ACCESS_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_MAP_READ, D3D11_SUBRESOURCE_DATA, D3D11_USAGE_STAGING,
    };

    /// The shaders give what `frame::tone_map` gives on the CPU, within
    /// rounding, for PQ and HLG in both ranges.
    #[test]
    fn tone_maps_like_the_cpu() {
        let device = crate::d3d11va::tests::warp_device();
        let mut tone_map = ToneMap::new(&device).unwrap();
        let (w, h) = (64usize, 32usize);
        // Every luma level across, chroma sweeping both ways, as P010.
        let mut p010 = Vec::with_capacity(w * h * 3 / 2);
        p010.extend((0..w * h).map(|i| (((i % w) * 1023 / (w - 1)) as u16) << 6));
        p010.extend((0..w * h / 2).map(|i| (((i * 37) % 1024) as u16) << 6));
        let bytes: Vec<u8> = p010.iter().flat_map(|v| v.to_le_bytes()).collect();
        let texture = |format, usage, bind: i32, access: i32, data: Option<&[u8]>| {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: w as u32,
                Height: h as u32,
                MipLevels: 1,
                ArraySize: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: usage,
                BindFlags: bind as u32,
                CPUAccessFlags: access as u32,
                ..Default::default()
            };
            let init = data.map(|d| D3D11_SUBRESOURCE_DATA {
                pSysMem: d.as_ptr().cast(),
                SysMemPitch: w as u32 * 2,
                SysMemSlicePitch: 0,
            });
            let mut made = None;
            unsafe { device.CreateTexture2D(&desc, init.as_ref().map(|i| i as *const _), Some(&mut made)) }.unwrap();
            made.unwrap()
        };
        let source = texture(DXGI_FORMAT_P010, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE.0, 0, Some(&bytes));
        let staging = texture(DXGI_FORMAT_NV12, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ.0, None);
        for (hlg, full_range) in [(false, false), (true, false), (false, true)] {
            let sdr = tone_map.run(&source, 0, (0, 0, w as u32, h as u32), hlg, full_range).unwrap();
            let mut gpu = Vec::with_capacity(w * h * 3 / 2);
            unsafe {
                let context = device.GetImmediateContext().unwrap();
                context.CopyResource(&staging, &sdr);
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).unwrap();
                let pitch = mapped.RowPitch as usize;
                let all = std::slice::from_raw_parts(mapped.pData.cast::<u8>(), pitch * h * 3 / 2);
                for row in 0..h * 3 / 2 {
                    gpu.extend_from_slice(&all[row * pitch..][..w]);
                }
                context.Unmap(&staging, 0);
            }
            let cpu = crate::frame::tone_map(&p010, w, h, hlg, full_range);
            let worst = gpu.iter().zip(&cpu).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
            let off = gpu.iter().zip(&cpu).filter(|(a, b)| a != b).count();
            assert!(worst <= 1 && off < cpu.len() / 100, "hlg {hlg} full {full_range}: {off} differ, by up to {worst}");
        }
    }

    #[test]
    fn fills_the_output_when_aspect_matches() {
        let r = fit(2560, 1440, 1920, 1080);
        assert_eq!((r.left, r.top, r.right, r.bottom), (0, 0, 1920, 1080));
    }

    #[test]
    fn letterboxes_a_narrower_input() {
        let r = fit(1000, 1000, 1920, 1080);
        assert_eq!((r.left, r.top, r.right, r.bottom), (420, 0, 1500, 1080));
    }
}
