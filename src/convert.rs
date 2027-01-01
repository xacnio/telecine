//! BGRA (captured) or NV12 (decoded) to NV12 with scaling, on the GPU's video
//! processor. The output is BT.709 limited range, which the encoder tags the
//! stream as.

use std::mem::ManuallyDrop;

use windows::core::Interface;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D11::{
    ID3D11Texture2D, ID3D11VideoContext, ID3D11VideoDevice, ID3D11VideoProcessor, ID3D11VideoProcessorEnumerator,
    ID3D11VideoProcessorInputView, ID3D11VideoProcessorOutputView, D3D11_TEX2D_VPIV, D3D11_TEX2D_VPOV,
    D3D11_VIDEO_COLOR, D3D11_VIDEO_COLOR_0, D3D11_VIDEO_COLOR_YCbCrA, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE,
    D3D11_VIDEO_PROCESSOR_COLOR_SPACE, D3D11_VIDEO_PROCESSOR_CONTENT_DESC, D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_OUTPUT,
    D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC, D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC_0,
    D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC, D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC_0, D3D11_VIDEO_PROCESSOR_STREAM,
    D3D11_VIDEO_PROCESSOR_CAPS, D3D11_VIDEO_PROCESSOR_FEATURE_CAPS_ROTATION, D3D11_VIDEO_PROCESSOR_ROTATION,
    D3D11_VIDEO_USAGE_OPTIMAL_SPEED, D3D11_VPIV_DIMENSION_TEXTURE2D, D3D11_VPOV_DIMENSION_TEXTURE2D,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_RATIONAL};

use crate::capture::Latest;
use crate::error::{Context, Error, Result};
use crate::gpu::Gpu;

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
    /// Width and height of an input pixel.
    pixel_aspect: (u32, u32),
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
            pixel_aspect: (1, 1),
        })
    }

    /// Uses only `crop` of the input, `(x, y, width, height)`, and turns it
    /// `turns` quarter turns clockwise.
    pub fn set_view(&mut self, crop: Option<(u32, u32, u32, u32)>, turns: u32) {
        self.crop = crop;
        self.turns = turns % 4;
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
        self.blit(&input, latest.size, slot)
    }

    /// Scales slice `slice` of a decoded NV12 `texture`, whose picture is
    /// `size`, into target `slot`.
    pub fn convert_decoded(&mut self, texture: &ID3D11Texture2D, slice: u32, size: (u32, u32), slot: usize) -> Result<()> {
        if self.state.as_ref().is_none_or(|state| state.input_size != size || !state.yuv) {
            self.state = Some(self.build(size, true)?);
        }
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
        self.blit(&input, size, slot)
    }

    fn blit(&mut self, input: &ID3D11VideoProcessorInputView, size: (u32, u32), slot: usize) -> Result<()> {
        let state = self.state.as_ref().unwrap();
        let source = crop_rect(self.crop, size);
        let (mut in_w, mut in_h) = ((source.right - source.left) as u32, (source.bottom - source.top) as u32);
        let (num, den) = self.pixel_aspect;
        in_w = (in_w as u64 * num as u64 / den as u64).max(1) as u32;
        if self.turns % 2 == 1 {
            (in_w, in_h) = (in_h, in_w);
        }
        let (out_w, out_h) = self.output_size;
        let dest = fit(in_w, in_h, out_w, out_h);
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
            // Bars around a resized window come out black.
            let black = D3D11_VIDEO_COLOR {
                Anonymous: D3D11_VIDEO_COLOR_0 { YCbCr: D3D11_VIDEO_COLOR_YCbCrA { Y: 16. / 255., Cb: 0.5, Cr: 0.5, A: 1. } },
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
            Ok(State { input_size, yuv, enumerator, processor, outputs, input: None, frames: Vec::new() })
        }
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
    use super::fit;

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
