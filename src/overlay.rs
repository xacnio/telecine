//! Draws a picture over NV12 frames on the GPU: its luma and chroma are
//! blended into the two planes by its alpha, in BT.709 limited range like
//! the frames.

use windows::core::{s, PCSTR};
use windows::Win32::Graphics::Direct3D::Fxc::{D3DCompile, D3DCOMPILE_OPTIMIZATION_LEVEL3};
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D11_SRV_DIMENSION_TEXTURE2D, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP};
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC,
};

use crate::error::{Context, Error, Result};
use crate::gpu::Gpu;
use crate::image::Picture;

const SHADERS: &str = r"
Texture2D picture : register(t0);
SamplerState linear_sampler : register(s0);
struct Vertex { float4 position : SV_Position; float2 uv : TEXCOORD; };

Vertex quad(uint id : SV_VertexID) {
    Vertex v;
    v.uv = float2(id & 1, id >> 1);
    v.position = float4(v.uv.x * 2 - 1, 1 - v.uv.y * 2, 0, 1);
    return v;
}

// The picture's colours are premultiplied by its alpha, so the offsets are too.
float4 luma(Vertex v) : SV_Target {
    float4 c = picture.Sample(linear_sampler, v.uv);
    float y = c.a * 16.0 / 255 + dot(c.rgb, float3(0.2126, 0.7152, 0.0722)) * 219.0 / 255;
    return float4(y, 0, 0, c.a);
}

float4 chroma(Vertex v) : SV_Target {
    float4 c = picture.Sample(linear_sampler, v.uv);
    float cb = c.a * 128.0 / 255 + dot(c.rgb, float3(-0.1146, -0.3854, 0.5)) * 224.0 / 255;
    float cr = c.a * 128.0 / 255 + dot(c.rgb, float3(0.5, -0.4542, -0.0458)) * 224.0 / 255;
    return float4(cb, cr, 0, c.a);
}
";

pub(crate) struct Overlay {
    context: ID3D11DeviceContext,
    vertex: ID3D11VertexShader,
    luma: ID3D11PixelShader,
    chroma: ID3D11PixelShader,
    picture: ID3D11ShaderResourceView,
    sampler: ID3D11SamplerState,
    blend: ID3D11BlendState,
    raster: ID3D11RasterizerState,
    /// Where the picture goes in the frame: x, y, width, height, all even.
    place: (u32, u32, u32, u32),
    /// Luma and chroma plane views of each target.
    targets: Vec<(ID3D11RenderTargetView, ID3D11RenderTargetView)>,
}

impl Overlay {
    /// Draws `picture` at `place` (x, y, width, height in pixels) of each
    /// NV12 texture in `targets`, at `opacity`.
    pub fn new(gpu: &Gpu, picture: &Picture, opacity: f32, place: (u32, u32, u32, u32), targets: &[ID3D11Texture2D]) -> Result<Self> {
        let device = &gpu.device;
        let (vs, ps_luma, ps_chroma) = (
            compile(SHADERS, s!("quad"), s!("vs_4_0"))?,
            compile(SHADERS, s!("luma"), s!("ps_4_0"))?,
            compile(SHADERS, s!("chroma"), s!("ps_4_0"))?,
        );

        // Premultiplied by alpha and opacity, so edges filter without fringes.
        let opacity = opacity.clamp(0.0, 1.0);
        let mut pixels = picture.pixels.clone();
        for px in pixels.as_chunks_mut::<4>().0 {
            let a = px[3] as f32 / 255.0 * opacity;
            for c in &mut px[..3] {
                *c = (*c as f32 * a).round() as u8;
            }
            px[3] = (a * 255.0).round() as u8;
        }

        unsafe {
            let (mut vertex, mut luma, mut chroma) = (None, None, None);
            device.CreateVertexShader(&vs, None, Some(&mut vertex)).context("Creating the overlay shader")?;
            device.CreatePixelShader(&ps_luma, None, Some(&mut luma)).context("Creating the overlay shader")?;
            device.CreatePixelShader(&ps_chroma, None, Some(&mut chroma)).context("Creating the overlay shader")?;

            let desc = D3D11_TEXTURE2D_DESC {
                Width: picture.width,
                Height: picture.height,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: 0,
            };
            let data = D3D11_SUBRESOURCE_DATA { pSysMem: pixels.as_ptr().cast(), SysMemPitch: picture.width * 4, SysMemSlicePitch: 0 };
            let mut texture = None;
            device.CreateTexture2D(&desc, Some(&data), Some(&mut texture)).context("Uploading the overlay picture")?;
            let texture = texture.ok_or(Error::Unsupported("no overlay texture".into()))?;
            let view_desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                ViewDimension: D3D11_SRV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D11_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1 } },
            };
            let mut view = None;
            device.CreateShaderResourceView(&texture, Some(&view_desc), Some(&mut view)).context("Uploading the overlay picture")?;

            let sampler_desc = D3D11_SAMPLER_DESC {
                Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
                AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
                MaxLOD: f32::MAX,
                ..Default::default()
            };
            let mut sampler = None;
            device.CreateSamplerState(&sampler_desc, Some(&mut sampler)).context("Creating the overlay sampler")?;

            let mut blend_desc = D3D11_BLEND_DESC::default();
            blend_desc.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
                BlendEnable: true.into(),
                SrcBlend: D3D11_BLEND_ONE,
                DestBlend: D3D11_BLEND_INV_SRC_ALPHA,
                BlendOp: D3D11_BLEND_OP_ADD,
                SrcBlendAlpha: D3D11_BLEND_ONE,
                DestBlendAlpha: D3D11_BLEND_INV_SRC_ALPHA,
                BlendOpAlpha: D3D11_BLEND_OP_ADD,
                RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
            };
            let mut blend = None;
            device.CreateBlendState(&blend_desc, Some(&mut blend)).context("Creating the overlay blend")?;
            let raster_desc = D3D11_RASTERIZER_DESC {
                FillMode: D3D11_FILL_SOLID,
                CullMode: D3D11_CULL_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            };
            let mut raster = None;
            device.CreateRasterizerState(&raster_desc, Some(&mut raster)).context("Creating the overlay rasterizer")?;

            let views = targets.iter().map(|target| plane_views(device, target)).collect::<Result<Vec<_>>>()?;
            let missing = || Error::Unsupported("the GPU made no overlay object".into());
            Ok(Self {
                context: gpu.context.clone(),
                vertex: vertex.ok_or_else(missing)?,
                luma: luma.ok_or_else(missing)?,
                chroma: chroma.ok_or_else(missing)?,
                picture: view.ok_or_else(missing)?,
                sampler: sampler.ok_or_else(missing)?,
                blend: blend.ok_or_else(missing)?,
                raster: raster.ok_or_else(missing)?,
                place,
                targets: views,
            })
        }
    }

    /// Draws the picture on target `slot`.
    pub fn draw(&self, slot: usize) -> Result<()> {
        let (luma_view, chroma_view) = self.targets.get(slot).ok_or(Error::Unsupported("no such frame".into()))?;
        let (x, y, w, h) = self.place;
        let ctx = &self.context;
        unsafe {
            ctx.IASetInputLayout(None);
            ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            ctx.VSSetShader(&self.vertex, None);
            ctx.PSSetShaderResources(0, Some(&[Some(self.picture.clone())]));
            ctx.PSSetSamplers(0, Some(&[Some(self.sampler.clone())]));
            ctx.OMSetBlendState(&self.blend, None, u32::MAX);
            ctx.RSSetState(&self.raster);
            for (view, shader, scale) in [(luma_view, &self.luma, 1.0), (chroma_view, &self.chroma, 0.5)] {
                ctx.OMSetRenderTargets(Some(&[Some(view.clone())]), None);
                ctx.RSSetViewports(Some(&[D3D11_VIEWPORT {
                    TopLeftX: x as f32 * scale,
                    TopLeftY: y as f32 * scale,
                    Width: w as f32 * scale,
                    Height: h as f32 * scale,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]));
                ctx.PSSetShader(shader, None);
                ctx.Draw(4, 0);
            }
            ctx.OMSetRenderTargets(None, None);
            ctx.PSSetShaderResources(0, Some(&[None]));
        }
        Ok(())
    }
}

const FADE: &str = r"
float4 quad(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2(id & 1, id >> 1);
    return float4(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1);
}

float4 luma() : SV_Target { return float4(16.0 / 255, 0, 0, 1); }
float4 chroma() : SV_Target { return float4(128.0 / 255, 128.0 / 255, 0, 1); }
";

/// Darkens NV12 frames toward black, BT.709 limited range like them: the
/// blend factor weighs the frame against black.
pub(crate) struct Fade {
    context: ID3D11DeviceContext,
    vertex: ID3D11VertexShader,
    luma: ID3D11PixelShader,
    chroma: ID3D11PixelShader,
    blend: ID3D11BlendState,
    raster: ID3D11RasterizerState,
    size: (u32, u32),
    /// Luma and chroma plane views of each target.
    targets: Vec<(ID3D11RenderTargetView, ID3D11RenderTargetView)>,
}

impl Fade {
    /// For each NV12 texture in `targets`, all of one size.
    pub fn new(gpu: &Gpu, targets: &[ID3D11Texture2D]) -> Result<Self> {
        let device = &gpu.device;
        let (vs, ps_luma, ps_chroma) = (
            compile(FADE, s!("quad"), s!("vs_4_0"))?,
            compile(FADE, s!("luma"), s!("ps_4_0"))?,
            compile(FADE, s!("chroma"), s!("ps_4_0"))?,
        );
        let mut size = (0, 0);
        if let Some(first) = targets.first() {
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            unsafe { first.GetDesc(&mut desc) };
            size = (desc.Width, desc.Height);
        }
        unsafe {
            let (mut vertex, mut luma, mut chroma) = (None, None, None);
            device.CreateVertexShader(&vs, None, Some(&mut vertex)).context("Creating the fade shader")?;
            device.CreatePixelShader(&ps_luma, None, Some(&mut luma)).context("Creating the fade shader")?;
            device.CreatePixelShader(&ps_chroma, None, Some(&mut chroma)).context("Creating the fade shader")?;
            let mut blend_desc = D3D11_BLEND_DESC::default();
            blend_desc.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
                BlendEnable: true.into(),
                SrcBlend: D3D11_BLEND_INV_BLEND_FACTOR,
                DestBlend: D3D11_BLEND_BLEND_FACTOR,
                BlendOp: D3D11_BLEND_OP_ADD,
                SrcBlendAlpha: D3D11_BLEND_INV_BLEND_FACTOR,
                DestBlendAlpha: D3D11_BLEND_BLEND_FACTOR,
                BlendOpAlpha: D3D11_BLEND_OP_ADD,
                RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
            };
            let mut blend = None;
            device.CreateBlendState(&blend_desc, Some(&mut blend)).context("Creating the fade blend")?;
            let raster_desc = D3D11_RASTERIZER_DESC {
                FillMode: D3D11_FILL_SOLID,
                CullMode: D3D11_CULL_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            };
            let mut raster = None;
            device.CreateRasterizerState(&raster_desc, Some(&mut raster)).context("Creating the fade rasterizer")?;
            let views = targets.iter().map(|target| plane_views(device, target)).collect::<Result<Vec<_>>>()?;
            let missing = || Error::Unsupported("the GPU made no fade object".into());
            Ok(Self {
                context: gpu.context.clone(),
                vertex: vertex.ok_or_else(missing)?,
                luma: luma.ok_or_else(missing)?,
                chroma: chroma.ok_or_else(missing)?,
                blend: blend.ok_or_else(missing)?,
                raster: raster.ok_or_else(missing)?,
                size,
                targets: views,
            })
        }
    }

    /// Darkens target `slot` to `level`: 0 is black, 1 leaves it.
    pub fn draw(&self, slot: usize, level: f32) -> Result<()> {
        let (luma_view, chroma_view) = self.targets.get(slot).ok_or(Error::Unsupported("no such frame".into()))?;
        let level = level.clamp(0.0, 1.0);
        let ctx = &self.context;
        unsafe {
            ctx.IASetInputLayout(None);
            ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            ctx.VSSetShader(&self.vertex, None);
            ctx.OMSetBlendState(&self.blend, Some(&[level; 4]), u32::MAX);
            ctx.RSSetState(&self.raster);
            for (view, shader, scale) in [(luma_view, &self.luma, 1.0), (chroma_view, &self.chroma, 0.5)] {
                ctx.OMSetRenderTargets(Some(&[Some(view.clone())]), None);
                ctx.RSSetViewports(Some(&[D3D11_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: self.size.0 as f32 * scale,
                    Height: self.size.1 as f32 * scale,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]));
                ctx.PSSetShader(shader, None);
                ctx.Draw(4, 0);
            }
            ctx.OMSetRenderTargets(None, None);
        }
        Ok(())
    }
}

const ADJUST: &str = r"
Texture2D<float> luma_plane : register(t0);
Texture2D<float2> chroma_plane : register(t1);
cbuffer Adjust : register(b0) { float brightness; float contrast; float saturation; float inv_gamma; };

float4 quad(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2(id & 1, id >> 1);
    return float4(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1);
}

float4 luma(float4 p : SV_Position) : SV_Target {
    float v = (luma_plane.Load(int3(int2(p.xy), 0)) * 255.0 - 16.0) / 219.0;
    v = saturate((v - 0.5) * contrast + 0.5 + brightness);
    return (16.0 + 219.0 * pow(v, inv_gamma)) / 255.0;
}

float4 chroma(float4 p : SV_Position) : SV_Target {
    float2 c = chroma_plane.Load(int3(int2(p.xy), 0)) * 255.0;
    return float4(clamp(128.0 + (c - 128.0) * contrast * saturation, 16.0, 240.0) / 255.0, 0, 0);
}
";

/// Changes the brightness, contrast, saturation and gamma of part of NV12
/// frames, BT.709 limited range like them, as the export's CPU tables do:
/// each frame is copied aside and drawn back changed.
pub(crate) struct Adjust {
    context: ID3D11DeviceContext,
    vertex: ID3D11VertexShader,
    luma: ID3D11PixelShader,
    chroma: ID3D11PixelShader,
    raster: ID3D11RasterizerState,
    constants: ID3D11Buffer,
    copy: ID3D11Texture2D,
    reads: [Option<ID3D11ShaderResourceView>; 2],
    /// The part changed: x, y, width, height, all even.
    place: (u32, u32, u32, u32),
    /// Luma and chroma plane views of each target.
    targets: Vec<(ID3D11RenderTargetView, ID3D11RenderTargetView)>,
}

impl Adjust {
    /// For the `place` part of each NV12 texture in `targets`, all of one
    /// size: `(brightness, contrast, saturation, gamma)`.
    pub fn new(
        device: &ID3D11Device,
        targets: &[ID3D11Texture2D],
        (brightness, contrast, saturation, gamma): (f32, f32, f32, f32),
        place: (u32, u32, u32, u32),
    ) -> Result<Self> {
        let (vs, ps_luma, ps_chroma) = (
            compile(ADJUST, s!("quad"), s!("vs_4_0"))?,
            compile(ADJUST, s!("luma"), s!("ps_4_0"))?,
            compile(ADJUST, s!("chroma"), s!("ps_4_0"))?,
        );
        let first = targets.first().ok_or(Error::Unsupported("no frames to change".into()))?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { first.GetDesc(&mut desc) };
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE.0 as u32;
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.CPUAccessFlags = 0;
        desc.MiscFlags = 0;
        unsafe {
            let (mut vertex, mut luma, mut chroma) = (None, None, None);
            device.CreateVertexShader(&vs, None, Some(&mut vertex)).context("Creating the colour shader")?;
            device.CreatePixelShader(&ps_luma, None, Some(&mut luma)).context("Creating the colour shader")?;
            device.CreatePixelShader(&ps_chroma, None, Some(&mut chroma)).context("Creating the colour shader")?;
            let raster_desc = D3D11_RASTERIZER_DESC {
                FillMode: D3D11_FILL_SOLID,
                CullMode: D3D11_CULL_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            };
            let mut raster = None;
            device.CreateRasterizerState(&raster_desc, Some(&mut raster)).context("Creating the colour rasterizer")?;
            let values = [brightness, contrast, saturation, 1.0 / gamma];
            let buffer_desc = D3D11_BUFFER_DESC {
                ByteWidth: 16,
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                ..Default::default()
            };
            let data = D3D11_SUBRESOURCE_DATA { pSysMem: values.as_ptr().cast(), SysMemPitch: 0, SysMemSlicePitch: 0 };
            let mut constants = None;
            device
                .CreateBuffer(&buffer_desc, Some(&data), Some(&mut constants))
                .context("Creating the colour constants")?;
            let mut copy = None;
            device.CreateTexture2D(&desc, None, Some(&mut copy)).context("Creating the colour copy")?;
            let copy: ID3D11Texture2D = copy.ok_or(Error::Unsupported("no colour copy".into()))?;
            let read = |format| -> Result<Option<ID3D11ShaderResourceView>> {
                let desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D11_SRV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D11_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1 },
                    },
                };
                let mut view = None;
                device.CreateShaderResourceView(&copy, Some(&desc), Some(&mut view)).context("Reading an NV12 plane")?;
                Ok(view)
            };
            let reads = [read(DXGI_FORMAT_R8_UNORM)?, read(DXGI_FORMAT_R8G8_UNORM)?];
            let views = targets.iter().map(|target| plane_views(device, target)).collect::<Result<Vec<_>>>()?;
            let missing = || Error::Unsupported("the GPU made no colour object".into());
            Ok(Self {
                context: device.GetImmediateContext().context("Creating the colour shader")?,
                vertex: vertex.ok_or_else(missing)?,
                luma: luma.ok_or_else(missing)?,
                chroma: chroma.ok_or_else(missing)?,
                raster: raster.ok_or_else(missing)?,
                constants: constants.ok_or_else(missing)?,
                copy,
                reads,
                place,
                targets: views,
            })
        }
    }

    /// Changes target `slot` of `textures`, the targets it was made for.
    pub fn draw(&self, textures: &[ID3D11Texture2D], slot: usize) -> Result<()> {
        let (luma_view, chroma_view) = self.targets.get(slot).ok_or(Error::Unsupported("no such frame".into()))?;
        let texture = textures.get(slot).ok_or(Error::Unsupported("no such frame".into()))?;
        let (x, y, w, h) = self.place;
        let ctx = &self.context;
        unsafe {
            ctx.CopyResource(&self.copy, texture);
            ctx.IASetInputLayout(None);
            ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            ctx.VSSetShader(&self.vertex, None);
            ctx.PSSetShaderResources(0, Some(&self.reads));
            ctx.PSSetConstantBuffers(0, Some(&[Some(self.constants.clone())]));
            ctx.OMSetBlendState(None, None, u32::MAX);
            ctx.RSSetState(&self.raster);
            for (view, shader, scale) in [(luma_view, &self.luma, 1), (chroma_view, &self.chroma, 2)] {
                ctx.OMSetRenderTargets(Some(&[Some(view.clone())]), None);
                ctx.RSSetViewports(Some(&[D3D11_VIEWPORT {
                    TopLeftX: (x / scale) as f32,
                    TopLeftY: (y / scale) as f32,
                    Width: (w / scale) as f32,
                    Height: (h / scale) as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]));
                ctx.PSSetShader(shader, None);
                ctx.Draw(4, 0);
            }
            ctx.OMSetRenderTargets(None, None);
            ctx.PSSetShaderResources(0, Some(&[None, None]));
        }
        Ok(())
    }
}

/// Compiles `entry` of HLSL `source` for `target`.
fn compile(source: &str, entry: PCSTR, target: PCSTR) -> Result<Vec<u8>> {
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("overlay"),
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
        let message = errors.map(|e| unsafe { blob(&e) }).map(|b| String::from_utf8_lossy(&b).into_owned());
        return Err(Error::Unsupported(format!("compiling the overlay shader: {}", message.unwrap_or(err.message()))));
    }
    Ok(code.map(|c| unsafe { blob(&c) }).unwrap_or_default())
}

/// Render target views of the luma and chroma planes of an NV12 `target`.
fn plane_views(
    device: &ID3D11Device,
    target: &ID3D11Texture2D,
) -> Result<(ID3D11RenderTargetView, ID3D11RenderTargetView)> {
    let plane = |format| -> Result<ID3D11RenderTargetView> {
        let desc = D3D11_RENDER_TARGET_VIEW_DESC {
            Format: format,
            ViewDimension: D3D11_RTV_DIMENSION_TEXTURE2D,
            Anonymous: D3D11_RENDER_TARGET_VIEW_DESC_0 { Texture2D: D3D11_TEX2D_RTV { MipSlice: 0 } },
        };
        let mut view = None;
        unsafe { device.CreateRenderTargetView(target, Some(&desc), Some(&mut view)) }
            .context("Drawing on the frames")?;
        view.ok_or(Error::Unsupported("no frame plane view".into()))
    };
    Ok((plane(DXGI_FORMAT_R8_UNORM)?, plane(DXGI_FORMAT_R8G8_UNORM)?))
}

/// A compiler blob's bytes.
pub(crate) unsafe fn blob(blob: &ID3DBlob) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()).to_vec() }
}
