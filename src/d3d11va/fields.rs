//! Interlaced pictures the GPU decoded, deinterlaced as the CPU decoders do
//! it: read back, woven fields made one progressive frame, and put on the
//! GPU again.

use windows::Win32::Graphics::Direct3D11::{
    ID3D11Device, ID3D11Texture2D, D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_CPU_ACCESS_WRITE,
    D3D11_MAPPED_SUBRESOURCE, D3D11_MAP_WRITE, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_SAMPLE_DESC};

use super::{DecodedFrame, FrameReader};
use crate::bitstream::Signal;
use crate::deinterlace::{lone_field, progressive};
use crate::error::{Context, Error, Result};
use crate::h264dec::Frame;

/// Textures frames go to in turn: one stays while the next ones are written.
const TEXTURES: usize = 4;

#[derive(Default)]
pub(super) struct Deinterlacer {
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
    }

    /// One progressive frame from `frame`: an interlaced picture is
    /// deinterlaced, with the other field rebuilt where only `fields` (1
    /// top, 2 bottom) came; any other passes as it is. So does one that
    /// can't be read back or put on the GPU again, marked interlaced.
    pub fn run(&mut self, device: &ID3D11Device, frame: DecodedFrame, fields: u8) -> DecodedFrame {
        if !frame.interlaced || frame.bit_depth > 8 {
            self.prev = None;
            return frame;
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
