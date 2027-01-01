//! The picture: decoded on the GPU, scaled and turned to RGB by its video
//! processor straight into the window's swap chain.

use std::mem::ManuallyDrop;

use telecine::{DecodedFrame, SubtitlePiece, VideoCodec, VideoDecoder};
use windows::core::{w, Interface};
use windows::Win32::Foundation::{HMODULE, HWND, RECT};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D1_ALPHA_MODE_IGNORE, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT, D2D_RECT_F, D2D_SIZE_U,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1CreateFactory, ID2D1Bitmap1, ID2D1DeviceContext, ID2D1Factory1, ID2D1SolidColorBrush, D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
    D2D1_BITMAP_OPTIONS_NONE, D2D1_BITMAP_OPTIONS_TARGET, D2D1_BITMAP_PROPERTIES1, D2D1_DEVICE_CONTEXT_OPTIONS_NONE,
    D2D1_DRAW_TEXT_OPTIONS_NONE, D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_INTERPOLATION_MODE_LINEAR,
};
use windows::Win32::Graphics::DirectWrite::{
    DWriteCreateFactory, IDWriteFactory, IDWriteTextFormat, DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL,
    DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_MEASURING_MODE_NATURAL, DWRITE_PARAGRAPH_ALIGNMENT_FAR,
    DWRITE_TEXT_ALIGNMENT_CENTER,
};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709, DXGI_COLOR_SPACE_TYPE, DXGI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P2020,
    DXGI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P601, DXGI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P709,
    DXGI_COLOR_SPACE_YCBCR_FULL_GHLG_TOPLEFT_P2020, DXGI_COLOR_SPACE_YCBCR_STUDIO_G2084_LEFT_P2020,
    DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P2020, DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P601,
    DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709, DXGI_COLOR_SPACE_YCBCR_STUDIO_GHLG_TOPLEFT_P2020, DXGI_ALPHA_MODE_IGNORE, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_RATIONAL, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    IDXGIDevice, IDXGIFactory2, IDXGISurface, IDXGISwapChain1, DXGI_MWA_NO_ALT_ENTER, DXGI_PRESENT, DXGI_SCALING_STRETCH,
    DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG, DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT,
};

use super::super::video::{fit, shown_width};
use super::super::{premultiplied, Painter, Subtitle};
use crate::Result;

/// A device on the default GPU that decodes video, safe to share.
fn device() -> Result<ID3D11Device> {
    let mut device = None;
    // SAFETY: Plain device creation; the out pointer is valid.
    unsafe {
        D3D11CreateDevice(
            None,
            D3D_DRIVER_TYPE_HARDWARE,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&[D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0]),
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            None,
        )?;
    }
    let device: ID3D11Device = device.ok_or("D3D11 gave no device")?;
    // SAFETY: Turns on the device's own locking, as the decoder asks.
    let _ = unsafe { device.cast::<ID3D11Multithread>()?.SetMultithreadProtected(true) };
    Ok(device)
}

/// Everything tied to one picture size and window size.
struct State {
    input: (u32, u32),
    output: (u32, u32),
    enumerator: ID3D11VideoProcessorEnumerator,
    processor: ID3D11VideoProcessor,
    target: ID3D11VideoProcessorOutputView,
    /// Views of decoder textures by (texture, array slice).
    views: Vec<((usize, u32), ID3D11VideoProcessorInputView)>,
    /// The back buffer for Direct2D, and the subtitles' font by its size.
    bitmap: Option<ID2D1Bitmap1>,
    font: Option<(u32, IDWriteTextFormat)>,
}

pub struct Presenter {
    device: ID3D11Device,
    video_device: ID3D11VideoDevice,
    video_context: ID3D11VideoContext,
    swap: IDXGISwapChain1,
    size: (u32, u32),
    state: Option<State>,
    /// Subtitles drawn over the picture; none if Direct2D can't.
    overlay: Option<Overlay>,
}

/// Direct2D and DirectWrite on the picture's device, for subtitles.
struct Overlay {
    context: ID2D1DeviceContext,
    write: IDWriteFactory,
    white: ID2D1SolidColorBrush,
    black: ID2D1SolidColorBrush,
}

impl Overlay {
    fn new(device: &ID3D11Device) -> Result<Self> {
        // SAFETY: Factory and device creation with valid arguments.
        unsafe {
            let factory: ID2D1Factory1 = D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)?;
            let context = factory.CreateDevice(&device.cast::<IDXGIDevice>()?)?.CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE)?;
            let write: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)?;
            let white = context.CreateSolidColorBrush(&D2D1_COLOR_F { r: 1., g: 1., b: 1., a: 1. }, None)?;
            let black = context.CreateSolidColorBrush(&D2D1_COLOR_F { r: 0., g: 0., b: 0., a: 1. }, None)?;
            Ok(Self { context, write, white, black })
        }
    }

    /// A BGRA surface to draw on.
    fn target(&self, surface: &IDXGISurface) -> Result<ID2D1Bitmap1> {
        let properties = D2D1_BITMAP_PROPERTIES1 {
            pixelFormat: D2D1_PIXEL_FORMAT { format: DXGI_FORMAT_B8G8R8A8_UNORM, alphaMode: D2D1_ALPHA_MODE_IGNORE },
            dpiX: 96.,
            dpiY: 96.,
            bitmapOptions: D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
            colorContext: ManuallyDrop::new(None),
        };
        // SAFETY: A bitmap over a live surface with valid properties.
        Ok(unsafe { self.context.CreateBitmapFromDxgiSurface(surface, Some(&properties))? })
    }

    /// Draws `text` white with a black edge at the bottom of `picture`.
    fn draw(&self, target: &ID2D1Bitmap1, font: &mut Option<(u32, IDWriteTextFormat)>, text: &str, picture: RECT) -> Result<()> {
        let height = (picture.bottom - picture.top) as f32;
        let width = (picture.right - picture.left) as f32;
        let size = (height * 0.055).clamp(14.0, 96.0).round() as u32;
        // SAFETY: Direct2D calls on live objects; the target is let go before
        // the swap chain can be resized.
        unsafe {
            if font.as_ref().is_none_or(|f| f.0 != size) {
                let format = self.write.CreateTextFormat(
                    w!("Segoe UI"),
                    None,
                    DWRITE_FONT_WEIGHT_SEMI_BOLD,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    size as f32,
                    w!(""),
                )?;
                format.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER)?;
                format.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_FAR)?;
                *font = Some((size, format));
            }
            let format = &font.as_ref().unwrap().1;
            let text: Vec<u16> = text.encode_utf16().collect();
            let area = D2D_RECT_F {
                left: picture.left as f32 + width * 0.05,
                top: picture.top as f32,
                right: picture.right as f32 - width * 0.05,
                bottom: picture.bottom as f32 - height * 0.05,
            };
            let edge = (size as f32 / 16.0).clamp(1.0, 4.0);
            self.context.SetTarget(target);
            self.context.BeginDraw();
            for (x, y) in [(-1., -1.), (0., -1.), (1., -1.), (-1., 0.), (1., 0.), (-1., 1.), (0., 1.), (1., 1.)] {
                let moved = D2D_RECT_F { left: area.left + x * edge, top: area.top + y * edge, right: area.right + x * edge, bottom: area.bottom + y * edge };
                self.context.DrawText(&text, format, &moved, &self.black, D2D1_DRAW_TEXT_OPTIONS_NONE, DWRITE_MEASURING_MODE_NATURAL);
            }
            self.context.DrawText(&text, format, &area, &self.white, D2D1_DRAW_TEXT_OPTIONS_NONE, DWRITE_MEASURING_MODE_NATURAL);
            let drawn = self.context.EndDraw(None, None);
            self.context.SetTarget(None);
            drawn?;
        }
        Ok(())
    }
}

impl Overlay {
    /// Draws a picture subtitle made for a video of `size` over `picture`.
    fn draw_picture(&self, target: &ID2D1Bitmap1, piece: &SubtitlePiece, size: (u32, u32), picture: RECT) -> Result<()> {
        let area = (picture.left as f64, picture.top as f64, (picture.right - picture.left) as f64, (picture.bottom - picture.top) as f64);
        let (x, y, w, h) = Subtitle::place(piece, size, area);
        let pixels = premultiplied(&piece.picture.pixels);
        let properties = D2D1_BITMAP_PROPERTIES1 {
            pixelFormat: D2D1_PIXEL_FORMAT { format: DXGI_FORMAT_B8G8R8A8_UNORM, alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED },
            dpiX: 96.,
            dpiY: 96.,
            bitmapOptions: D2D1_BITMAP_OPTIONS_NONE,
            colorContext: ManuallyDrop::new(None),
        };
        let place = D2D_RECT_F { left: x as f32, top: y as f32, right: (x + w) as f32, bottom: (y + h) as f32 };
        // SAFETY: A bitmap from pixels that outlive the call, drawn on a live
        // target that is let go after.
        unsafe {
            let bitmap = self.context.CreateBitmap(
                D2D_SIZE_U { width: piece.picture.width, height: piece.picture.height },
                Some(pixels.as_ptr().cast()),
                piece.picture.width * 4,
                &properties,
            )?;
            self.context.SetTarget(target);
            self.context.BeginDraw();
            self.context.DrawBitmap(&bitmap, Some(&place), 1.0, D2D1_INTERPOLATION_MODE_LINEAR, None, None);
            let drawn = self.context.EndDraw(None, None);
            self.context.SetTarget(None);
            drawn?;
        }
        Ok(())
    }
}

impl Painter for Presenter {
    /// The window's handle.
    type Target = isize;

    fn new(target: isize, size: (u32, u32)) -> Result<Self> {
        Self::on(&device()?, HWND(target as _), size)
    }

    fn decoder(&self, codec: VideoCodec) -> Result<VideoDecoder> {
        Ok(VideoDecoder::new(&self.device, codec)?)
    }

    fn resize(&mut self, size: (u32, u32)) -> Result<()> {
        Presenter::resize(self, size)
    }

    fn draw(&mut self, frame: &DecodedFrame, subtitle: Option<Subtitle<'_>>) -> Result<()> {
        Presenter::draw(self, frame, subtitle)
    }
}

impl Presenter {
    fn on(device: &ID3D11Device, hwnd: HWND, size: (u32, u32)) -> Result<Self> {
        // SAFETY: Interface queries and swap chain creation on live objects.
        unsafe {
            let video_device: ID3D11VideoDevice = device.cast()?;
            let video_context: ID3D11VideoContext = device.GetImmediateContext()?.cast()?;
            let factory: IDXGIFactory2 = device.cast::<IDXGIDevice>()?.GetAdapter()?.GetParent()?;
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: size.0.max(1),
                Height: size.1.max(1),
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 2,
                Scaling: DXGI_SCALING_STRETCH,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                AlphaMode: DXGI_ALPHA_MODE_IGNORE,
                ..Default::default()
            };
            let swap = factory.CreateSwapChainForHwnd(device, hwnd, &desc, None, None)?;
            let _ = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
            let overlay = Overlay::new(device).ok();
            let device = device.clone();
            Ok(Self { device, video_device, video_context, swap, size: (size.0.max(1), size.1.max(1)), state: None, overlay })
        }
    }

    fn resize(&mut self, size: (u32, u32)) -> Result<()> {
        if size == self.size || size.0 == 0 || size.1 == 0 {
            return Ok(());
        }
        // The output view holds the back buffer, which has to go first.
        self.state = None;
        // SAFETY: No views of the buffers are left.
        unsafe { self.swap.ResizeBuffers(0, size.0, size.1, DXGI_FORMAT_UNKNOWN, DXGI_SWAP_CHAIN_FLAG(0))? };
        self.size = size;
        Ok(())
    }

    fn draw(&mut self, frame: &DecodedFrame, subtitle: Option<Subtitle<'_>>) -> Result<()> {
        let input = (frame.x + frame.width, frame.y + frame.height);
        if self.state.as_ref().is_none_or(|s| s.input != input || s.output != self.size) {
            self.state = None;
            // SAFETY: The swap chain's first buffer is the one drawn to next.
            let buffer: ID3D11Texture2D = unsafe { self.swap.GetBuffer(0)? };
            self.state = Some(build(&self.video_device, &self.video_context, input, self.size, &buffer)?);
        }
        let state = self.state.as_mut().unwrap();
        let (x, y, w, h) = fit(shown_width(frame.width, frame.sample_aspect), frame.height, self.size.0, self.size.1);
        let dest = RECT { left: x as i32, top: y as i32, right: (x + w) as i32, bottom: (y + h) as i32 };
        blt(&self.video_device, &self.video_context, state, frame, dest)?;
        // SAFETY: Calls on the live swap chain and overlay.
        unsafe {
            if let (Some(subtitle), Some(overlay)) = (subtitle, &self.overlay) {
                if state.bitmap.is_none() {
                    state.bitmap = overlay.target(&self.swap.GetBuffer(0)?).ok();
                }
                // A picture without its subtitle beats none.
                if let Some(target) = &state.bitmap {
                    let _ = match subtitle {
                        Subtitle::Text(text) => overlay.draw(target, &mut state.font, text, dest),
                        Subtitle::Picture { piece, size } => overlay.draw_picture(target, piece, size, dest),
                    };
                }
            }
            self.swap.Present(1, DXGI_PRESENT(0)).ok()?;
        }
        Ok(())
    }
}

/// A video processor from `input` sized pictures to `buffer`, `output` big.
fn build(
    video_device: &ID3D11VideoDevice,
    video_context: &ID3D11VideoContext,
    input: (u32, u32),
    output: (u32, u32),
    buffer: &ID3D11Texture2D,
) -> Result<State> {
    let rate = DXGI_RATIONAL { Numerator: 60, Denominator: 1 };
    let content = D3D11_VIDEO_PROCESSOR_CONTENT_DESC {
        InputFrameFormat: D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE,
        InputFrameRate: rate,
        InputWidth: input.0,
        InputHeight: input.1,
        OutputFrameRate: rate,
        OutputWidth: output.0,
        OutputHeight: output.1,
        Usage: D3D11_VIDEO_USAGE_PLAYBACK_NORMAL,
    };
    // SAFETY: Video processor setup on live objects with valid descriptions.
    unsafe {
        let enumerator = video_device.CreateVideoProcessorEnumerator(&content)?;
        let support = enumerator.CheckVideoProcessorFormat(DXGI_FORMAT_B8G8R8A8_UNORM)?;
        if support & D3D11_VIDEO_PROCESSOR_FORMAT_SUPPORT_OUTPUT.0 as u32 == 0 {
            return Err("the GPU's video processor can't draw BGRA".into());
        }
        let processor = video_device.CreateVideoProcessor(&enumerator, 0)?;
        // Full-range RGB out, for the screen.
        match video_context.cast::<ID3D11VideoContext1>() {
            Ok(ctx) => ctx.VideoProcessorSetOutputColorSpace1(&processor, DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709),
            Err(_) => video_context.VideoProcessorSetOutputColorSpace(&processor, &D3D11_VIDEO_PROCESSOR_COLOR_SPACE { _bitfield: 0 }),
        }
        let ctx = video_context;
        ctx.VideoProcessorSetStreamAutoProcessingMode(&processor, 0, false);
        ctx.VideoProcessorSetStreamFrameFormat(&processor, 0, D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE);
        let black = D3D11_VIDEO_COLOR { Anonymous: D3D11_VIDEO_COLOR_0 { RGBA: D3D11_VIDEO_COLOR_RGBA { R: 0., G: 0., B: 0., A: 1. } } };
        ctx.VideoProcessorSetOutputBackgroundColor(&processor, false, &black);
        let desc = D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC {
            ViewDimension: D3D11_VPOV_DIMENSION_TEXTURE2D,
            Anonymous: D3D11_VIDEO_PROCESSOR_OUTPUT_VIEW_DESC_0 { Texture2D: D3D11_TEX2D_VPOV { MipSlice: 0 } },
        };
        let mut target = None;
        video_device.CreateVideoProcessorOutputView(buffer, &enumerator, &desc, Some(&mut target))?;
        let target = target.ok_or("no output view")?;
        Ok(State { input, output, enumerator, processor, target, views: Vec::new(), bitmap: None, font: None })
    }
}

/// How the processor should read the picture's colours.
fn colour_space(frame: &DecodedFrame) -> DXGI_COLOR_SPACE_TYPE {
    let full = frame.full_range;
    // What the stream says, or by size when it says nothing: HD is BT.709.
    let bt709 = match frame.matrix {
        5 | 6 => false,
        2 => frame.height >= 720,
        _ => true,
    };
    match frame.transfer {
        16 => DXGI_COLOR_SPACE_YCBCR_STUDIO_G2084_LEFT_P2020,
        18 if full => DXGI_COLOR_SPACE_YCBCR_FULL_GHLG_TOPLEFT_P2020,
        18 => DXGI_COLOR_SPACE_YCBCR_STUDIO_GHLG_TOPLEFT_P2020,
        _ if frame.matrix == 9 || frame.primaries == 9 => {
            if full { DXGI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P2020 } else { DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P2020 }
        }
        _ if bt709 => if full { DXGI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P709 } else { DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709 },
        _ => if full { DXGI_COLOR_SPACE_YCBCR_FULL_G22_LEFT_P601 } else { DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P601 },
    }
}

/// Draws `frame` into `dest` of the state's target.
fn blt(
    video_device: &ID3D11VideoDevice,
    video_context: &ID3D11VideoContext,
    state: &mut State,
    frame: &DecodedFrame,
    dest: RECT,
) -> Result<()> {
    let texture = frame.texture.as_ref().ok_or("the frame has no texture")?;
    let key = (texture.as_raw() as usize, frame.index);
    let view = match state.views.iter().find(|(k, _)| *k == key) {
        Some((_, view)) => view.clone(),
        None => {
            let desc = D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC {
                FourCC: 0,
                ViewDimension: D3D11_VPIV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_VIDEO_PROCESSOR_INPUT_VIEW_DESC_0 { Texture2D: D3D11_TEX2D_VPIV { MipSlice: 0, ArraySlice: frame.index } },
            };
            let mut view = None;
            // SAFETY: A view of a live decoder texture slice.
            unsafe { video_device.CreateVideoProcessorInputView(texture, &state.enumerator, &desc, Some(&mut view))? };
            let view = view.ok_or("no input view")?;
            // The decoder keeps a fixed pool; a long list means it was replaced.
            if state.views.len() >= 64 {
                state.views.clear();
            }
            state.views.push((key, view.clone()));
            view
        }
    };
    let source = RECT {
        left: frame.x as i32,
        top: frame.y as i32,
        right: (frame.x + frame.width) as i32,
        bottom: (frame.y + frame.height) as i32,
    };
    // SAFETY: Video processor calls on live objects; the stream's view
    // reference is released after the call.
    unsafe {
        let ctx = video_context;
        match ctx.cast::<ID3D11VideoContext1>() {
            Ok(ctx) => ctx.VideoProcessorSetStreamColorSpace1(&state.processor, 0, colour_space(frame)),
            Err(_) => {
                let bt709 = !matches!(frame.matrix, 5 | 6) && (frame.matrix != 2 || frame.height >= 720);
                let space = (bt709 as u32) << 2 | if frame.full_range { 2 << 4 } else { 1 << 4 };
                ctx.VideoProcessorSetStreamColorSpace(&state.processor, 0, &D3D11_VIDEO_PROCESSOR_COLOR_SPACE { _bitfield: space });
            }
        }
        ctx.VideoProcessorSetStreamSourceRect(&state.processor, 0, true, Some(&source));
        ctx.VideoProcessorSetStreamDestRect(&state.processor, 0, true, Some(&dest));
        let mut streams = [D3D11_VIDEO_PROCESSOR_STREAM { Enable: true.into(), pInputSurface: ManuallyDrop::new(Some(view)), ..Default::default() }];
        let result = ctx.VideoProcessorBlt(&state.processor, &state.target, 0, &streams);
        ManuallyDrop::drop(&mut streams[0].pInputSurface);
        result?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Subtitles come out white on black edges at the bottom, and leave the
    /// rest of the picture alone.
    #[test]
    fn draws_subtitles() {
        let Ok(device) = device() else {
            eprintln!("no GPU: skipped");
            return;
        };
        let overlay = Overlay::new(&device).unwrap();
        let (width, height) = (640u32, 360u32);
        let grey = vec![128u8; (width * height * 4) as usize];
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
            ..Default::default()
        };
        let initial = D3D11_SUBRESOURCE_DATA { pSysMem: grey.as_ptr().cast(), SysMemPitch: width * 4, SysMemSlicePitch: 0 };
        // SAFETY: Texture creation, a copy and a map on live objects.
        let pixels = unsafe {
            let mut texture = None;
            device.CreateTexture2D(&desc, Some(&initial), Some(&mut texture)).unwrap();
            let texture = texture.unwrap();
            let target = overlay.target(&texture.cast::<IDXGISurface>().unwrap()).unwrap();
            let mut font = None;
            let picture = RECT { left: 0, top: 0, right: width as i32, bottom: height as i32 };
            overlay.draw(&target, &mut font, "Çok güzel & şık\nsecond line", picture).unwrap();
            let staging_desc = D3D11_TEXTURE2D_DESC {
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                ..desc
            };
            let mut staging = None;
            device.CreateTexture2D(&staging_desc, None, Some(&mut staging)).unwrap();
            let staging = staging.unwrap();
            let context = device.GetImmediateContext().unwrap();
            context.CopyResource(&staging, &texture);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).unwrap();
            let rows = std::slice::from_raw_parts(mapped.pData as *const u8, (mapped.RowPitch * height) as usize);
            let pixels: Vec<[u8; 3]> = (0..height as usize)
                .flat_map(|y| (0..width as usize).map(move |x| (y, x)))
                .map(|(y, x)| {
                    let at = y * mapped.RowPitch as usize + x * 4;
                    [rows[at], rows[at + 1], rows[at + 2]]
                })
                .collect();
            context.Unmap(&staging, 0);
            pixels
        };
        let row = |y: usize| &pixels[y * width as usize..(y + 1) * width as usize];
        let count = |from: usize, to: usize, test: &dyn Fn(&[u8; 3]) -> bool| (from..to).map(|y| row(y).iter().filter(|p| test(p)).count()).sum::<usize>();
        let white = count(height as usize * 2 / 3, height as usize, &|p| p.iter().all(|&c| c > 240));
        let black = count(height as usize * 2 / 3, height as usize, &|p| p.iter().all(|&c| c < 15));
        let changed_above = count(0, height as usize / 2, &|p| *p != [128, 128, 128]);
        assert!(white > 300 && black > 300, "white {white}, black {black}");
        assert_eq!(changed_above, 0);
    }

    /// Draws the first picture of each MP4 in TC_HEVC10_DIR through the
    /// GPU's video processor off screen and compares it with the library's
    /// own conversion; HDR only roughly, as the driver tone maps its own way.
    #[test]
    #[ignore = "needs a GPU and TC_HEVC10_DIR"]
    fn processor_agrees_with_readback() {
        let dir = std::path::PathBuf::from(std::env::var("TC_HEVC10_DIR").unwrap());
        let device = device().unwrap();
        // SAFETY: Interface queries on a live device.
        let (video_device, video_context): (ID3D11VideoDevice, ID3D11VideoContext) =
            unsafe { (device.cast().unwrap(), device.GetImmediateContext().unwrap().cast().unwrap()) };
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "mp4") {
                continue;
            }
            let file = std::fs::File::open(&path).unwrap();
            let mut demuxer = telecine::Demuxer::new(std::io::BufReader::new(file)).unwrap();
            let track = demuxer.tracks()[0].clone();
            let mut decoder = VideoDecoder::new(&device, telecine::VideoCodec::Hevc).unwrap();
            decoder.configure(&track.config).unwrap();
            let frame = loop {
                let packet = demuxer.read().unwrap().unwrap();
                decoder.decode(&packet.data, packet.pts).unwrap();
                if let Some(frame) = decoder.receive() {
                    break frame;
                }
            };
            let (w, h) = (frame.width, frame.height);
            let expected = telecine::FrameReader::new().bgra(&frame, 0, 0).unwrap().to_vec();
            let desc = D3D11_TEXTURE2D_DESC {
                Width: w,
                Height: h,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
                ..Default::default()
            };
            // SAFETY: Texture creation, a copy and a map on live objects.
            let drawn = unsafe {
                let mut texture = None;
                device.CreateTexture2D(&desc, None, Some(&mut texture)).unwrap();
                let texture = texture.unwrap();
                let mut state = build(&video_device, &video_context, (frame.x + w, frame.y + h), (w, h), &texture).unwrap();
                blt(&video_device, &video_context, &mut state, &frame, RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 }).unwrap();
                let staging_desc = D3D11_TEXTURE2D_DESC { Usage: D3D11_USAGE_STAGING, BindFlags: 0, CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32, ..desc };
                let mut staging = None;
                device.CreateTexture2D(&staging_desc, None, Some(&mut staging)).unwrap();
                let staging = staging.unwrap();
                let context = device.GetImmediateContext().unwrap();
                context.CopyResource(&staging, &texture);
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).unwrap();
                let rows = std::slice::from_raw_parts(mapped.pData as *const u8, (mapped.RowPitch * h) as usize);
                let drawn: Vec<u8> = (0..h as usize).flat_map(|y| rows[y * mapped.RowPitch as usize..][..w as usize * 4].to_vec()).collect();
                context.Unmap(&staging, 0);
                drawn
            };
            let mean = |channel: usize| {
                drawn.iter().zip(&expected).skip(channel).step_by(4).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / (w * h) as f64
            };
            let brightness = |data: &[u8]| data.chunks(4).map(|p| p[..3].iter().map(|&c| c as f64).sum::<f64>()).sum::<f64>() / (w * h * 3) as f64;
            eprintln!(
                "{}: transfer {}, mean difference B {:.1} G {:.1} R {:.1}, brightness {:.1} drawn, {:.1} read back",
                path.file_name().unwrap().to_string_lossy(),
                frame.transfer,
                mean(0),
                mean(1),
                mean(2),
                brightness(&drawn),
                brightness(&expected)
            );
            // Drivers tone map with curves of their own.
            let bound = if frame.is_hdr() { 40.0 } else { 5.0 };
            assert!((0..3).all(|c| mean(c) < bound));
        }
    }
}
