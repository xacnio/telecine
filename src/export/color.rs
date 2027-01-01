//! Brightness, contrast, saturation and gamma of an export's pictures, on
//! BT.709 limited range samples: the same sums on the CPU and in the
//! Windows shader.

/// How the colours change; the default changes nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Color {
    /// Added to the luma, -1 to 1 of its range.
    pub brightness: f32,
    /// Luma stretched around mid grey and chroma scaled, 0 (flat grey) up.
    pub contrast: f32,
    /// Chroma scaled, 0 (grey) up.
    pub saturation: f32,
    /// Luma to the power 1 / gamma: above 1 lifts the shadows.
    pub gamma: f32,
}

impl Default for Color {
    fn default() -> Self {
        Self { brightness: 0.0, contrast: 1.0, saturation: 1.0, gamma: 1.0 }
    }
}

impl Color {
    pub fn changes(&self) -> bool {
        *self != Self::default()
    }

    /// The luma sample `y` (8-bit limited range) after the change.
    pub fn luma(&self, y: f32) -> f32 {
        let v = (y - 16.0) / 219.0;
        let v = ((v - 0.5) * self.contrast + 0.5 + self.brightness).clamp(0.0, 1.0);
        16.0 + 219.0 * v.powf(1.0 / self.gamma)
    }

    /// The chroma sample `c` after the change.
    pub fn chroma(&self, c: f32) -> f32 {
        (128.0 + (c - 128.0) * self.contrast * self.saturation).clamp(16.0, 240.0)
    }

    /// Tables for 8-bit luma and chroma samples.
    #[cfg_attr(windows, allow(dead_code))]
    pub fn tables(&self) -> ([u8; 256], [u8; 256]) {
        (
            std::array::from_fn(|v| self.luma(v as f32).round() as u8),
            std::array::from_fn(|v| self.chroma(v as f32).round() as u8),
        )
    }
}

/// Applies `tables` to a tight NV12 picture of `luma` samples.
#[cfg_attr(windows, allow(dead_code))]
pub(super) fn apply(nv12: &mut [u8], luma: usize, (luma_table, chroma_table): &([u8; 256], [u8; 256])) {
    let (y, uv) = nv12.split_at_mut(luma.min(nv12.len()));
    y.iter_mut().for_each(|v| *v = luma_table[*v as usize]);
    uv.iter_mut().for_each(|v| *v = chroma_table[*v as usize]);
}

/// An sRGB colour as BT.709 limited range Y, Cb and Cr.
pub(super) fn yuv([r, g, b]: [u8; 3]) -> [u8; 3] {
    let (r, g, b) = (r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0);
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let cb = (b - y) / 1.8556;
    let cr = (r - y) / 1.5748;
    [(16.0 + 219.0 * y).round() as u8, (128.0 + 224.0 * cb).round() as u8, (128.0 + 224.0 * cr).round() as u8]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaves_samples_alone_by_default() {
        let (luma, chroma) = Color::default().tables();
        assert!((16..=235).all(|v| luma[v] as usize == v));
        assert!((16..=240).all(|v| chroma[v] as usize == v));
    }

    #[test]
    fn changes_as_asked() {
        let bright = Color { brightness: 0.25, ..Color::default() };
        assert_eq!(bright.luma(16.0).round(), 71.0);
        assert_eq!(bright.luma(235.0), 235.0);
        let flat = Color { contrast: 0.0, ..Color::default() };
        assert_eq!((flat.luma(16.0), flat.luma(235.0), flat.chroma(200.0)), (125.5, 125.5, 128.0));
        let grey = Color { saturation: 0.0, ..Color::default() };
        assert_eq!((grey.chroma(40.0), grey.luma(100.0)), (128.0, 100.0));
        // Gamma 2 takes a quarter of the range to a half.
        let gamma = Color { gamma: 2.0, ..Color::default() };
        assert!((gamma.luma(16.0 + 219.0 * 0.25) - (16.0 + 219.0 * 0.5)).abs() < 1e-3);
        assert_eq!(yuv([0, 0, 0]), [16, 128, 128]);
        assert_eq!(yuv([255, 255, 255]), [235, 128, 128]);
        assert_eq!(yuv([255, 0, 0]), [63, 102, 240]);
    }
}

/// The Windows shader against the tables, on the software GPU.
#[cfg(all(test, windows))]
mod gpu_tests {
    use windows::Win32::Graphics::Direct3D11::{
        D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_CPU_ACCESS_READ, D3D11_MAPPED_SUBRESOURCE,
        D3D11_MAP_READ, D3D11_SUBRESOURCE_DATA, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING,
    };
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_SAMPLE_DESC};

    use super::*;
    use crate::overlay::Adjust;

    #[test]
    fn the_shader_changes_colours_as_the_tables_do() {
        let device = crate::d3d11va::tests::warp_device();
        let context = unsafe { device.GetImmediateContext() }.unwrap();
        let (w, h) = (64usize, 32usize);
        // Every sample value in both planes.
        let nv12: Vec<u8> = (0..w * h * 3 / 2).map(|i| ((i * 7) % 256) as u8).collect();
        let texture = |usage, bind: i32, access: i32, data: Option<&[u8]>| {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: w as u32,
                Height: h as u32,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_NV12,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Usage: usage,
                BindFlags: bind as u32,
                CPUAccessFlags: access as u32,
                ..Default::default()
            };
            let init = data.map(|d| D3D11_SUBRESOURCE_DATA {
                pSysMem: d.as_ptr().cast(),
                SysMemPitch: w as u32,
                SysMemSlicePitch: 0,
            });
            let mut made = None;
            unsafe { device.CreateTexture2D(&desc, init.as_ref().map(|i| i as *const _), Some(&mut made)) }.unwrap();
            made.unwrap()
        };
        let bind = D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0;
        let staging = texture(D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ.0, None);
        let colors = [
            Color { brightness: 0.2, ..Color::default() },
            Color { contrast: 1.7, saturation: 0.4, ..Color::default() },
            Color { brightness: -0.1, contrast: 0.8, saturation: 2.5, gamma: 0.6 },
            Color { gamma: 2.2, ..Color::default() },
        ];
        for color in colors {
            let target = texture(D3D11_USAGE_DEFAULT, bind, 0, Some(&nv12));
            let values = (color.brightness, color.contrast, color.saturation, color.gamma);
            // The left half only.
            let place = (0, 0, w as u32 / 2, h as u32);
            let adjust = Adjust::new(&device, std::slice::from_ref(&target), values, place).unwrap();
            adjust.draw(std::slice::from_ref(&target), 0).unwrap();
            let mut gpu = Vec::with_capacity(w * h * 3 / 2);
            unsafe {
                context.CopyResource(&staging, &target);
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).unwrap();
                let pitch = mapped.RowPitch as usize;
                let all = std::slice::from_raw_parts(mapped.pData.cast::<u8>(), pitch * h * 3 / 2);
                for row in 0..h * 3 / 2 {
                    gpu.extend_from_slice(&all[row * pitch..][..w]);
                }
                context.Unmap(&staging, 0);
            }
            let mut cpu = nv12.clone();
            apply(&mut cpu, w * h, &color.tables());
            for (i, (&g, (&c, &source))) in gpu.iter().zip(cpu.iter().zip(&nv12)).enumerate() {
                let inside = i % w < w / 2;
                let want = if inside { c } else { source };
                assert!(g.abs_diff(want) <= 1, "{color:?}: sample {i} is {g}, the tables say {want}");
            }
        }
    }
}
