//! Interlaced pictures the GPU decoded, deinterlaced as the CPU decoders do
//! it: on the GPU with shaders that compute the same samples, or where those
//! can't run, read back, woven fields made one progressive frame, and put on
//! the GPU again.

use windows::core::{s, PCSTR};
use windows::Win32::Graphics::Direct3D::Fxc::{D3DCompile, D3DCOMPILE_OPTIMIZATION_LEVEL3};
use windows::Win32::Graphics::Direct3D::{ID3DBlob, D3D11_SRV_DIMENSION_TEXTURE2D, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP};
use windows::Win32::Graphics::Direct3D11::{
    ID3D11Buffer, ID3D11Device, ID3D11DeviceContext, ID3D11PixelShader, ID3D11RasterizerState, ID3D11RenderTargetView,
    ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11VertexShader, D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_RENDER_TARGET,
    D3D11_BIND_SHADER_RESOURCE, D3D11_BOX, D3D11_BUFFER_DESC, D3D11_CPU_ACCESS_WRITE, D3D11_CULL_NONE, D3D11_FILL_SOLID,
    D3D11_MAPPED_SUBRESOURCE, D3D11_MAP_WRITE, D3D11_RASTERIZER_DESC, D3D11_RENDER_TARGET_VIEW_DESC,
    D3D11_RENDER_TARGET_VIEW_DESC_0, D3D11_RTV_DIMENSION_TEXTURE2D, D3D11_SHADER_RESOURCE_VIEW_DESC,
    D3D11_SHADER_RESOURCE_VIEW_DESC_0, D3D11_TEX2D_RTV, D3D11_TEX2D_SRV, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
    D3D11_USAGE_STAGING, D3D11_VIEWPORT,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_FORMAT_R8G8_UINT, DXGI_FORMAT_R8_UINT, DXGI_SAMPLE_DESC};

use super::{DecodedFrame, FrameReader};
use crate::bitstream::Signal;
use crate::deinterlace::{lone_field, progressive};
use crate::error::{Context, Error, Result};
use crate::h264dec::Frame;
use crate::overlay::blob;

/// Textures frames go to in turn: one stays while the next ones are written.
const TEXTURES: usize = 4;

#[derive(Default)]
pub(super) struct Deinterlacer {
    /// The shaders, once made; `None` after they failed, so the CPU does it.
    shaders: Option<Option<Shaders>>,
    reader: FrameReader,
    /// The last interlaced frame as it was decoded, woven, to tell moving
    /// areas from still ones in the next.
    prev: Option<Frame>,
    upload: Option<Upload>,
    next: usize,
}

struct Upload {
    size: (u32, u32),
    staging: ID3D11Texture2D,
    textures: Vec<ID3D11Texture2D>,
}

impl Deinterlacer {
    /// Forgets the frame before, as after a seek.
    pub fn reset(&mut self) {
        self.prev = None;
        if let Some(Some(shaders)) = &mut self.shaders {
            shaders.last = None;
        }
    }

    /// One progressive frame from `frame`: an interlaced picture is
    /// deinterlaced, with the other field rebuilt where only `fields` (1
    /// top, 2 bottom) came; any other passes as it is. So does one that
    /// can't be read back or put on the GPU again, marked interlaced.
    pub fn run(&mut self, device: &ID3D11Device, frame: DecodedFrame, fields: u8) -> DecodedFrame {
        if !frame.interlaced || frame.bit_depth > 8 {
            self.reset();
            return frame;
        }
        let shaders = self.shaders.get_or_insert_with(|| Shaders::new(device).ok());
        if let Some(gpu) = shaders {
            match gpu.run(device, &frame, fields) {
                Ok(texture) => return DecodedFrame { texture: Some(texture), index: 0, x: 0, y: 0, interlaced: false, ..frame },
                // The CPU takes over from here.
                Err(_) => *shaders = None,
            }
        }
        match self.weave(device, &frame, fields) {
            Ok(texture) => DecodedFrame { texture: Some(texture), index: 0, x: 0, y: 0, interlaced: false, ..frame },
            Err(_) => {
                self.prev = None;
                frame
            }
        }
    }

    /// The deinterlaced frame, in the next texture.
    fn weave(&mut self, device: &ID3D11Device, frame: &DecodedFrame, fields: u8) -> Result<ID3D11Texture2D> {
        let data = self.reader.nv12(frame)?;
        let signal = Signal {
            sample_aspect: frame.sample_aspect,
            full_range: frame.full_range,
            matrix: frame.matrix,
            primaries: frame.primaries,
            transfer: frame.transfer,
        };
        let woven = Frame {
            data,
            stride: frame.width as usize,
            rows: frame.height as usize,
            width: frame.width,
            height: frame.height,
            time: frame.time,
            signal,
            bit_depth: 8,
            interlaced: true,
            top_field_first: frame.top_field_first,
        };
        let out = if fields != 3 {
            self.prev = None;
            lone_field(woven, fields & 2 != 0)
        } else {
            let prev = self.prev.take().filter(|p| (p.width, p.height) == (woven.width, woven.height));
            let out = progressive(&woven, prev.as_ref());
            self.prev = Some(woven);
            out
        };
        self.upload(device, &out)
    }

    /// Puts a tight NV12 frame in the next texture.
    fn upload(&mut self, device: &ID3D11Device, f: &Frame) -> Result<ID3D11Texture2D> {
        let (w, h) = (f.width, f.height);
        if self.upload.as_ref().is_none_or(|u| u.size != (w, h)) {
            self.upload = None;
            let desc = |usage, bind: i32, access: i32| D3D11_TEXTURE2D_DESC {
                Width: w,
                Height: h,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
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
            // As the CPU decoders' pictures: render targets where the GPU takes them.
            let bound = D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0;
            let shown = |bind| create(&desc(D3D11_USAGE_DEFAULT, bind, 0));
            let (first, bind) = match shown(bound) {
                Ok(texture) => (texture, bound),
                Err(_) => (shown(D3D11_BIND_SHADER_RESOURCE.0)?, D3D11_BIND_SHADER_RESOURCE.0),
            };
            let mut textures = vec![first];
            for _ in 1..TEXTURES {
                textures.push(shown(bind)?);
            }
            self.upload = Some(Upload { size: (w, h), staging, textures });
        }
        let Some(upload) = &self.upload else { unreachable!() };
        let texture = upload.textures[self.next].clone();
        self.next = (self.next + 1) % TEXTURES;
        let (w, h) = (w as usize, h as usize);
        // SAFETY: The mapped rows are written within the pitch and height D3D11 reports.
        unsafe {
            let context = device.GetImmediateContext()?;
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            context
                .Map(&upload.staging, 0, D3D11_MAP_WRITE, 0, Some(&mut mapped))
                .context("Writing a deinterlaced frame")?;
            let pitch = mapped.RowPitch as usize;
            let all = std::slice::from_raw_parts_mut(mapped.pData.cast::<u8>(), pitch * h * 3 / 2);
            for (row, line) in f.data.chunks_exact(w).take(h + h / 2).enumerate() {
                all[row * pitch..][..w].copy_from_slice(line);
            }
            context.Unmap(&upload.staging, 0);
            context.CopyResource(&texture, &upload.staging);
        }
        Ok(texture)
    }
}

/// The deinterlacer of `crate::deinterlace` as pixel shaders, one sample each,
/// in integers. The NV12 planes are read and written as `R8_UINT` and
/// `R8G8_UINT`, chroma's two samples as a pair, which the CPU runs as
/// interleaved bytes.
const SHADERS: &str = r"
#ifdef CHROMA
#define T int2
#define U uint2
#else
#define T int
#define U uint
#endif
Texture2D<U> cur : register(t0);
Texture2D<U> prev : register(t1);
// The plane's size, the parity of the lines rebuilt, and the mode: 0 against
// the previous frame, 1 without one, 2 for a lone field (no blending).
cbuffer Shape : register(b0) { int width; int height; int rebuilt; int mode; };

static const int STILL = 3;
static const int CLEAN = 8;
static const int RAMP = 16;
static const int BIAS = 20;

float4 quad(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2(id & 1, id >> 1);
    return float4(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1);
}

T cur_at(int x, int y) { return (T)cur.Load(int3(clamp(x, 0, width - 1), y, 0)); }
T prev_at(int x, int y) { return (T)prev.Load(int3(clamp(x, 0, width - 1), y, 0)); }
T mean(T x, T y) { return (x + y + 1) >> 1; }
T subs(T x, T y) { return max(x - y, 0); }
T cost(T x0, T x1, T x2, T y0, T y1, T y2) { return mean(mean(abs(x0 - y0), abs(x2 - y2)), abs(x1 - y1)); }

T ela(int x, int ya, int yb) {
    T a[7], b[7];
    [unroll] for (int k = 0; k < 7; k++) {
        a[k] = cur_at(x + k - 3, ya);
        b[k] = cur_at(x + k - 3, yb);
    }
    T vertical = cost(a[2], a[3], a[4], b[2], b[3], b[4]);
    T right = cost(a[3], a[4], a[5], b[1], b[2], b[3]);
    T left = cost(a[1], a[2], a[3], b[3], b[4], b[5]);
    T right2 = cost(a[4], a[5], a[6], b[0], b[1], b[2]);
    T left2 = cost(a[0], a[1], a[2], b[4], b[5], b[6]);
    T near = min(right, left);
    T mirror = max(right, left);
    T far = right < left ? right2 : left2;
    T near_value = right < left ? mean(a[4], b[2]) : mean(a[2], b[4]);
    T far_value = right < left ? mean(a[5], b[1]) : mean(a[1], b[5]);
    T slant = subs(near, far) >= BIAS ? far_value : near_value;
    T value = min(subs(vertical, near), subs(mirror, near)) >= BIAS ? slant : mean(a[3], b[3]);
    T low = min(min(min(a[2], a[3]), min(a[4], b[2])), min(b[3], b[4]));
    T high = max(max(max(a[2], a[3]), max(a[4], b[2])), max(b[3], b[4]));
    return min(max(value, low), high);
}

T moved(int x, int y, int ya, int yb) {
    T a = cur_at(x, ya), w = cur_at(x, y), b = cur_at(x, yb);
    if (mode == 0) {
        return max(max(abs(a - prev_at(x, ya)), abs(w - prev_at(x, y))), abs(b - prev_at(x, yb)));
    }
    return max(min(subs(w, a), subs(w, b)), min(subs(a, w), subs(b, w)));
}

U main(float4 p : SV_Position) : SV_Target {
    int x = int(p.x), y = int(p.y);
    T w = cur_at(x, y);
    if ((y & 1) != rebuilt || height < 2) {
        return (U)w;
    }
    int above = y > 0 ? y - 1 : y + 1;
    int below = y + 1 < height ? y + 1 : above;
    T between = ela(x, above, below);
    if (mode == 2) {
        return (U)between;
    }
    T spread = max(max(moved(x - 1, y, above, below), moved(x, y, above, below)), moved(x + 1, y, above, below));
    T k = min(subs(spread, mode == 0 ? STILL : CLEAN), RAMP);
    return (U)((w * (RAMP - k) + between * k + RAMP / 2) >> 4);
}
";

/// Frames deinterlaced on the GPU.
struct Shaders {
    context: ID3D11DeviceContext,
    vertex: ID3D11VertexShader,
    /// Luma, chroma.
    pixel: [ID3D11PixelShader; 2],
    raster: ID3D11RasterizerState,
    /// Each plane's shape.
    shape: [ID3D11Buffer; 2],
    planes: Option<Planes>,
    /// Which of the two copies holds the frame before, where it counts.
    last: Option<usize>,
    next: usize,
}

/// The textures of one picture size.
struct Planes {
    size: (u32, u32),
    /// Copies of the last two frames as decoded, and their plane views.
    woven: [ID3D11Texture2D; 2],
    reads: [[Option<ID3D11ShaderResourceView>; 2]; 2],
    /// Textures the frames go to in turn, and their plane views.
    out: Vec<(ID3D11Texture2D, [ID3D11RenderTargetView; 2])>,
}

impl Shaders {
    fn new(device: &ID3D11Device) -> Result<Self> {
        let compile = |source: &str, entry: PCSTR, target: PCSTR| -> Result<Vec<u8>> {
            let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
            // SAFETY: The source and names outlive the call.
            let compiled = unsafe {
                D3DCompile(
                    source.as_ptr().cast(),
                    source.len(),
                    s!("deinterlace"),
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
                return Err(Error::Unsupported(format!("compiling the deinterlace shader: {message}")));
            }
            // SAFETY: As above.
            Ok(code.map(|c| unsafe { blob(&c) }).unwrap_or_default())
        };
        let chroma = format!("#define CHROMA\n{SHADERS}");
        let (vs, ps_luma, ps_chroma) = (
            compile(SHADERS, s!("quad"), s!("vs_4_0"))?,
            compile(SHADERS, s!("main"), s!("ps_4_0"))?,
            compile(&chroma, s!("main"), s!("ps_4_0"))?,
        );
        let missing = || Error::Unsupported("the GPU made no deinterlace object".into());
        // SAFETY: Object creation on a live device; descriptors outlive the calls.
        unsafe {
            let (mut vertex, mut luma, mut chroma) = (None, None, None);
            device.CreateVertexShader(&vs, None, Some(&mut vertex)).context("Creating the deinterlace shader")?;
            device.CreatePixelShader(&ps_luma, None, Some(&mut luma)).context("Creating the deinterlace shader")?;
            device.CreatePixelShader(&ps_chroma, None, Some(&mut chroma)).context("Creating the deinterlace shader")?;
            let raster_desc = D3D11_RASTERIZER_DESC {
                FillMode: D3D11_FILL_SOLID,
                CullMode: D3D11_CULL_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            };
            let mut raster = None;
            device.CreateRasterizerState(&raster_desc, Some(&mut raster)).context("Creating the deinterlace rasterizer")?;
            let buffer = || -> Result<ID3D11Buffer> {
                let desc = D3D11_BUFFER_DESC {
                    ByteWidth: 16,
                    Usage: D3D11_USAGE_DEFAULT,
                    BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                    ..Default::default()
                };
                let mut made = None;
                device.CreateBuffer(&desc, None, Some(&mut made)).context("Creating the deinterlace constants")?;
                made.ok_or_else(missing)
            };
            Ok(Self {
                context: device.GetImmediateContext().context("Creating the deinterlacer")?,
                vertex: vertex.ok_or_else(missing)?,
                pixel: [luma.ok_or_else(missing)?, chroma.ok_or_else(missing)?],
                raster: raster.ok_or_else(missing)?,
                shape: [buffer()?, buffer()?],
                planes: None,
                last: None,
                next: 0,
            })
        }
    }

    /// One progressive frame from `frame`, as [`Deinterlacer::run`] makes it.
    fn run(&mut self, device: &ID3D11Device, frame: &DecodedFrame, fields: u8) -> Result<ID3D11Texture2D> {
        let texture = frame.texture.as_ref().ok_or(Error::Unsupported("the frame has no picture".into()))?;
        let size = (frame.width, frame.height);
        if self.planes.as_ref().is_none_or(|p| p.size != size) {
            self.planes = None;
            self.last = None;
            self.planes = Some(Planes::new(device, size)?);
        }
        let Some(planes) = &self.planes else { unreachable!() };
        let (cur, last) = (self.last.map_or(0, |i| 1 - i), self.last);
        // Mode and rebuilt lines as the shader takes them.
        let (mode, rebuilt) = match (fields, last) {
            (3, Some(_)) => (0, frame.top_field_first as i32),
            (3, None) => (1, frame.top_field_first as i32),
            _ => (2, (fields & 2 == 0) as i32),
        };
        let out = &planes.out[self.next];
        let ctx = &self.context;
        // SAFETY: Copies and draws on live objects of one device.
        unsafe {
            let (x, y) = (frame.x, frame.y);
            let area = D3D11_BOX { left: x, top: y, front: 0, right: x + size.0, bottom: y + size.1, back: 1 };
            ctx.CopySubresourceRegion(&planes.woven[cur], 0, 0, 0, 0, texture, frame.index, Some(&area));
            ctx.IASetInputLayout(None);
            ctx.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            ctx.VSSetShader(&self.vertex, None);
            ctx.OMSetBlendState(None, None, u32::MAX);
            ctx.RSSetState(&self.raster);
            for plane in 0..2 {
                let (w, h) = (size.0 >> plane, size.1 >> plane);
                let shape = [w as i32, h as i32, rebuilt, mode];
                ctx.UpdateSubresource(&self.shape[plane], 0, None, shape.as_ptr().cast(), 0, 0);
                // Without a frame before, the shader doesn't read the second.
                let reads = [planes.reads[cur][plane].clone(), planes.reads[last.unwrap_or(cur)][plane].clone()];
                ctx.PSSetShaderResources(0, Some(&reads));
                ctx.PSSetConstantBuffers(0, Some(&[Some(self.shape[plane].clone())]));
                ctx.OMSetRenderTargets(Some(&[Some(out.1[plane].clone())]), None);
                ctx.RSSetViewports(Some(&[D3D11_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: w as f32,
                    Height: h as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]));
                ctx.PSSetShader(&self.pixel[plane], None);
                ctx.Draw(4, 0);
            }
            ctx.OMSetRenderTargets(None, None);
            ctx.PSSetShaderResources(0, Some(&[None, None]));
        }
        // A lone field is not compared with the frame after it, as on the CPU.
        self.last = (fields == 3).then_some(cur);
        self.next = (self.next + 1) % TEXTURES;
        Ok(out.0.clone())
    }
}

impl Planes {
    fn new(device: &ID3D11Device, size: (u32, u32)) -> Result<Self> {
        let texture = |bind: i32| -> Result<ID3D11Texture2D> {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: size.0,
                Height: size.1,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: bind as u32,
                ..Default::default()
            };
            let mut made = None;
            // SAFETY: Texture creation on a live device.
            unsafe { device.CreateTexture2D(&desc, None, Some(&mut made)) }.context("Creating a deinterlace texture")?;
            made.ok_or(Error::Unsupported("no deinterlace texture".into()))
        };
        let read = |texture: &ID3D11Texture2D, format| -> Result<Option<ID3D11ShaderResourceView>> {
            let desc = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D11_SRV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D11_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1 } },
            };
            let mut view = None;
            // SAFETY: A view of a live texture.
            unsafe { device.CreateShaderResourceView(texture, Some(&desc), Some(&mut view)) }.context("Reading an NV12 plane")?;
            Ok(view)
        };
        let write = |texture: &ID3D11Texture2D, format| -> Result<ID3D11RenderTargetView> {
            let desc = D3D11_RENDER_TARGET_VIEW_DESC {
                Format: format,
                ViewDimension: D3D11_RTV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_RENDER_TARGET_VIEW_DESC_0 { Texture2D: D3D11_TEX2D_RTV { MipSlice: 0 } },
            };
            let mut view = None;
            // SAFETY: As above.
            unsafe { device.CreateRenderTargetView(texture, Some(&desc), Some(&mut view)) }.context("Writing an NV12 plane")?;
            view.ok_or(Error::Unsupported("no NV12 plane view".into()))
        };
        let woven = [texture(D3D11_BIND_SHADER_RESOURCE.0)?, texture(D3D11_BIND_SHADER_RESOURCE.0)?];
        let reads = [
            [read(&woven[0], DXGI_FORMAT_R8_UINT)?, read(&woven[0], DXGI_FORMAT_R8G8_UINT)?],
            [read(&woven[1], DXGI_FORMAT_R8_UINT)?, read(&woven[1], DXGI_FORMAT_R8G8_UINT)?],
        ];
        let mut out = Vec::with_capacity(TEXTURES);
        for _ in 0..TEXTURES {
            let texture = texture(D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0)?;
            let views = [write(&texture, DXGI_FORMAT_R8_UINT)?, write(&texture, DXGI_FORMAT_R8G8_UINT)?];
            out.push((texture, views));
        }
        Ok(Self { size, woven, reads, out })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D11::D3D11_SUBRESOURCE_DATA;

    /// An NV12 texture of `w` x `h` holding `data`.
    fn texture(device: &ID3D11Device, data: &[u8], w: u32, h: u32) -> ID3D11Texture2D {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: w,
            Height: h,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_NV12,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            ..Default::default()
        };
        let init = D3D11_SUBRESOURCE_DATA { pSysMem: data.as_ptr().cast(), SysMemPitch: w, SysMemSlicePitch: 0 };
        let mut made = None;
        // SAFETY: `data` holds both planes at pitch `w`.
        unsafe { device.CreateTexture2D(&desc, Some(&init), Some(&mut made)) }.unwrap();
        made.unwrap()
    }

    /// Woven NV12 frame `n` of a `w` x `h` picture: still texture, a moving
    /// part that combs, and noise.
    fn woven(w: usize, h: usize, n: usize) -> Vec<u8> {
        let mut state = 0x2545_f491_4f6c_dd1d_u64 ^ n as u64;
        let mut noise = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        };
        let rows = h * 3 / 2;
        let mut out = Vec::with_capacity(w * rows);
        for y in 0..rows {
            for x in 0..w {
                let shift = if y % 2 == 0 { 3 * n } else { 3 * n + 2 };
                out.push(match (x / 16 + y / 8) % 3 {
                    0 => ((x * 13 + y * 7 + (x * y) % 17) % 200 + 20) as u8,
                    1 => (((x + shift) * 29 % 97) * 2 + 30) as u8,
                    _ => noise(),
                });
            }
        }
        out
    }

    /// The same frames on the shaders as on the CPU, with fields missing,
    /// the size changing and the picture not at the texture's corner.
    fn matches_the_cpu(device: &ID3D11Device) {
        let (mut gpu, mut cpu) = (Deinterlacer::default(), Deinterlacer { shaders: Some(None), ..Default::default() });
        let mut reader = FrameReader::new();
        let steps = [(64, 48, 3), (64, 48, 3), (64, 48, 3), (64, 48, 1), (64, 48, 3), (64, 48, 2), (64, 48, 3), (100, 36, 3), (100, 36, 3)];
        for (n, &(w, h, fields)) in steps.iter().enumerate() {
            for tff in [true, false] {
                let (x, y) = (4, 2);
                let mut data = vec![0u8; (w + x) * (h + y) * 3 / 2];
                let picture = woven(w, h, 2 * n + usize::from(tff));
                for row in 0..h {
                    data[(row + y) * (w + x) + x..][..w].copy_from_slice(&picture[row * w..][..w]);
                }
                for row in 0..h / 2 {
                    let at = (h + y) * (w + x) + (row + y / 2) * (w + x) + x;
                    data[at..][..w].copy_from_slice(&picture[(h + row) * w..][..w]);
                }
                let frame = DecodedFrame {
                    texture: Some(texture(device, &data, (w + x) as u32, (h + y) as u32)),
                    index: 0,
                    x: x as u32,
                    y: y as u32,
                    width: w as u32,
                    height: h as u32,
                    time: n as i64,
                    sample_aspect: (1, 1),
                    full_range: false,
                    matrix: 1,
                    primaries: 1,
                    transfer: 1,
                    bit_depth: 8,
                    interlaced: true,
                    top_field_first: tff,
                    memory: None,
                };
                let copy = || DecodedFrame { texture: frame.texture.clone(), memory: None, ..frame };
                let (a, b) = (gpu.run(device, copy(), fields), cpu.run(device, copy(), fields));
                assert!(!a.interlaced && !b.interlaced && matches!(gpu.shaders, Some(Some(_))));
                let (a, b) = (reader.nv12(&a).unwrap(), reader.nv12(&b).unwrap());
                assert!(a == b, "frame {n} {w}x{h} fields {fields} tff {tff}");
                // Not only the woven lines.
                assert!(a != picture, "frame {n} unchanged");
            }
        }
    }

    #[test]
    fn shaders_match_the_cpu() {
        matches_the_cpu(&super::super::tests::warp_device());
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn shaders_match_the_cpu_on_the_gpu() {
        matches_the_cpu(&super::super::tests::device());
    }
}

