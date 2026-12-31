//! Pictures as AV1 or HEVC frames, for AVIF and HEIC files: encoded on the
//! GPU, and decoded on it where Windows has no extension for them.

use std::sync::mpsc;
use std::time::Duration;

use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_SAMPLE_DESC};

use crate::bitstream::{self, ParameterSets, Signal};
use crate::codec::{RateControl, VideoCodec};
use crate::encode::video::VideoConfig;
use crate::encode::{ActiveEncoder, Encoder};
use crate::error::{Context, Error, Result};
use crate::gpu::Gpu;
use crate::heif::{nv12, quantizer, Coded, Item, Transform, MAX_SIDE, MIN_SIDE};
use crate::image::Picture;
use crate::mux::MuxMsg;
use crate::nvdec::{Backend, Decoder};


/// `picture` as a HEIF file of `codec`, at `quality` from 1 to 100. Its
/// transparency, if any, goes in an alpha picture.
pub(crate) fn heif(picture: &Picture, codec: VideoCodec, quality: u8) -> Result<Vec<u8>> {
    let (w, h) = (picture.width, picture.height);
    if w > MAX_SIDE || h > MAX_SIDE {
        return Err(Error::Unsupported(format!("AVIF and HEIC pictures are at most {MAX_SIDE} pixels a side here")));
    }
    let coded = (w.next_multiple_of(2).max(MIN_SIDE), h.next_multiple_of(2).max(MIN_SIDE));
    let color = nv12(picture, coded, false);
    let alpha = picture.pixels.iter().skip(3).step_by(4).any(|&a| a < 255).then(|| nv12(picture, coded, true));
    let qp = quantizer(codec, quality);
    // On a thread of its own, so the work is in the MTA whatever the caller's thread is.
    let (color, alpha) = std::thread::scope(|scope| {
        scope
            .spawn(|| -> Result<(Item, Option<Item>)> {
                crate::mf::com_thread()?;
                crate::mf::startup()?;
                let gpu = Gpu::new()?;
                let color = encode(&gpu, codec, coded, &color, qp)?;
                // Alpha a little finer than colour: edges show its errors.
                let alpha = alpha.map(|planes| encode(&gpu, codec, coded, &planes, qp.saturating_sub(qp / 6))).transpose()?;
                Ok((color, alpha))
            })
            .join()
            .map_err(|_| Error::Stopped("the picture encoder"))?
    })?;
    Ok(crate::heif::write(codec, &color, alpha.as_ref(), (w, h)))
}

/// One frame through the GPU's encoder, or the CPU's for AV1 when built in.
fn encode(gpu: &Gpu, codec: VideoCodec, coded: (u32, u32), planes: &[u8], qp: u8) -> Result<Item> {
    let cfg = VideoConfig {
        codec,
        width: coded.0,
        height: coded.1,
        fps: 30,
        rate: RateControl::ConstantQp(qp),
        keyframe_secs: 1,
        tuning: crate::Tuning { preset: 7, ..Default::default() },
    };
    let (tx, rx) = mpsc::sync_channel(16);
    let encoder = match ActiveEncoder::new(gpu, Encoder::Hardware, &cfg, tx.clone()) {
        Ok(encoder) => encoder,
        #[cfg(feature = "svt-av1")]
        Err(_) if codec == VideoCodec::Av1 => {
            ActiveEncoder::new(gpu, Encoder::SvtAv1(crate::encode::soft::Preset::Medium), &cfg, tx.clone())?
        }
        Err(err) => return Err(err),
    };
    drop(tx);
    let (ticket, slot) = encoder.wait_acquire(Duration::from_secs(10)).ok_or(Error::Stopped("the video encoder"))?;
    upload(gpu, &encoder.textures()[slot], coded, planes)?;
    encoder.submit(ticket, 0)?;
    encoder.finish()?;
    let packet = rx
        .try_iter()
        .find_map(|msg| match msg {
            MuxMsg::Video(packet) => Some(packet),
            _ => None,
        })
        .ok_or(Error::Unsupported("the encoder made no picture".into()))?;
    let mut sets = ParameterSets { av1_size: Some(coded), ..Default::default() };
    let mut data = Vec::new();
    bitstream::to_sample(codec, &packet.data, &mut sets, &mut data);
    let config = match codec {
        VideoCodec::Av1 => bitstream::av1c(&sets),
        _ => bitstream::hvcc(&sets),
    }
    .ok_or(Error::Unsupported("the encoder gave no parameter sets".into()))?;
    Ok(Item { config, data, coded })
}

/// Copies NV12 planes into an encoder texture through a staging one.
fn upload(gpu: &Gpu, target: &ID3D11Texture2D, (w, h): (u32, u32), planes: &[u8]) -> Result<()> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: w,
        Height: h,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_NV12,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Usage: D3D11_USAGE_STAGING,
        BindFlags: 0,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: 0,
    };
    let (w, h) = (w as usize, h as usize);
    // SAFETY: The mapping holds `h * 3 / 2` rows of `RowPitch` bytes, each written within `w`.
    unsafe {
        let mut staging = None;
        gpu.device.CreateTexture2D(&desc, None, Some(&mut staging)).context("Creating an upload texture")?;
        let staging = staging.ok_or(Error::Unsupported("no upload texture".into()))?;
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        gpu.context.Map(&staging, 0, D3D11_MAP_WRITE, 0, Some(&mut mapped)).context("Filling the upload texture")?;
        let pitch = mapped.RowPitch as usize;
        let base = mapped.pData as *mut u8;
        for row in 0..h * 3 / 2 {
            std::ptr::copy_nonoverlapping(planes[row * w..].as_ptr(), base.add(row * pitch), w);
        }
        gpu.context.Unmap(&staging, 0);
        gpu.context.CopyResource(target, &staging);
    }
    Ok(())
}

/// A decoded picture as 8-bit planes: luma rows of `stride` bytes, then
/// half as many rows of interleaved chroma.
struct Planes {
    width: u32,
    height: u32,
    stride: usize,
    luma: Vec<u8>,
    chroma: Vec<u8>,
    /// Colours the coded stream gives.
    signal: Signal,
}

/// A HEIF file's picture, AVIF or HEIC, decoded on the GPU: HEVC through
/// D3D11 video decoding or NVDEC, AV1 through NVDEC. 8-bit 4:2:0 only.
pub(crate) fn open_heif(file: &[u8]) -> Result<Picture> {
    let primary = crate::heif::read(file).ok_or(Error::Unsupported("not a HEIF picture this reader takes".into()))?;
    let color = decode(primary.codec, &primary.color)?;
    // An nclx box comes before what the stream says.
    let mut signal = color.signal;
    if let Some(nclx) = primary.nclx {
        signal.full_range = nclx.full_range;
        for (to, from) in [(&mut signal.matrix, nclx.matrix), (&mut signal.primaries, nclx.primaries), (&mut signal.transfer, nclx.transfer)] {
            if from != 2 {
                *to = from;
            }
        }
    }
    if matches!(signal.transfer, 16 | 18) {
        return Err(Error::Unsupported("HDR pictures aren't decoded here".into()));
    }
    let mut picture = to_bgra(&color, signal.matrix, signal.full_range);
    match &primary.icc {
        Some(icc) => picture.convert_profile(icc)?,
        None => to_srgb(&mut picture, signal),
    }
    // A picture whose alpha can't be decoded still shows, opaque.
    if let Some(alpha) = primary.alpha.as_ref().and_then(|coded| decode(primary.codec, coded).ok()) {
        let (w, h) = (picture.width as usize, picture.height as usize);
        let (aw, ah) = (alpha.width as usize, alpha.height as usize);
        for y in 0..h {
            for x in 0..w {
                let v = alpha.luma[(y * ah / h) * alpha.stride + x * aw / w] as f32;
                let a = if alpha.signal.full_range { v } else { ((v - 16.) * 255. / 219.).round().clamp(0., 255.) };
                picture.pixels[(y * w + x) * 4 + 3] = a as u8;
            }
        }
    }
    for step in primary.transforms {
        picture = match step {
            Transform::Crop { x, y, width, height } => picture.cropped(x, y, width, height),
            Transform::Rotate(turns) => picture.rotated((4 - turns as u32) % 4),
            Transform::Mirror(false) => picture.mirrored(),
            Transform::Mirror(true) => picture.rotated(2).mirrored(),
        };
    }
    Ok(picture)
}

/// Every tile through the first GPU decoder that takes them all.
fn decode(codec: VideoCodec, coded: &Coded) -> Result<Planes> {
    let kinds: &[Decoder] = match codec {
        VideoCodec::Av1 => &[Decoder::Nvdec],
        _ => &[Decoder::D3d11va, Decoder::Nvdec],
    };
    let mut failures = Vec::new();
    for &kind in kinds {
        match decode_with(kind, codec, coded) {
            Ok(planes) => return Ok(planes),
            Err(err) => failures.push(err.to_string()),
        }
    }
    Err(Error::Unsupported(failures.join("; ")))
}

fn decode_with(kind: Decoder, codec: VideoCodec, coded: &Coded) -> Result<Planes> {
    let bad = || Error::Unsupported("bad decoder configuration in the picture".into());
    // HEVC goes in as Annex B with its parameter sets; AV1 with its
    // sequence header when the tile has none.
    let (prefix, length_size, signal) = match codec {
        VideoCodec::Av1 => {
            let header = coded.config.get(4..).ok_or_else(bad)?;
            let signal = bitstream::av1_signal(header).or_else(|| coded.tiles.first().and_then(|t| bitstream::av1_signal(t)));
            (header.to_vec(), 0, signal)
        }
        _ => {
            let (length_size, units) = hvcc_units(&coded.config).ok_or_else(bad)?;
            let signal = units.iter().find(|u| crate::hevc::nal_type(u) == 33).and_then(|u| crate::hevc::sps(u)).map(|(_, sps)| sps.signal);
            let mut prefix = Vec::new();
            for unit in units {
                prefix.extend_from_slice(&[0, 0, 0, 1]);
                prefix.extend_from_slice(unit);
            }
            (prefix, length_size, signal)
        }
    };
    let mut decoder = Backend::new(kind, None, codec, (0, 0))?;
    let mut tiles: Vec<Option<(u32, u32, Vec<u8>)>> = vec![None; coded.tiles.len()];
    let drain = |decoder: &mut Backend, tiles: &mut Vec<Option<(u32, u32, Vec<u8>)>>| {
        while let Some(frame) = decoder.receive() {
            if let Some(slot) = usize::try_from(frame.time).ok().and_then(|n| tiles.get_mut(n)) {
                *slot = Some((frame.width, frame.height, frame.data.to_vec()));
            }
        }
    };
    let mut sample = Vec::new();
    for (n, data) in coded.tiles.iter().enumerate() {
        sample.clear();
        if codec == VideoCodec::Av1 {
            if bitstream::av1_signal(data).is_none() {
                sample.extend_from_slice(&prefix);
            }
            sample.extend_from_slice(data);
        } else {
            sample.extend_from_slice(&prefix);
            let mut rest = &data[..];
            while rest.len() > length_size {
                let size = rest[..length_size].iter().fold(0usize, |n, &b| (n << 8) | b as usize);
                let Some(nal) = rest.get(length_size..length_size + size) else { break };
                sample.extend_from_slice(&[0, 0, 0, 1]);
                sample.extend_from_slice(nal);
                rest = &rest[length_size + size..];
            }
        }
        decoder.send(&sample, n as i64, false)?;
        drain(&mut decoder, &mut tiles);
    }
    decoder.send(&[], 0, true)?;
    drain(&mut decoder, &mut tiles);

    let missing = || Error::Unsupported("the GPU decoder gave no picture for a tile".into());
    let &(tw, th, _) = tiles.first().and_then(|t| t.as_ref()).ok_or_else(missing)?;
    if tw % 2 != 0 || th % 2 != 0 {
        return Err(Error::Unsupported("odd-sized tiles".into()));
    }
    let (columns, rows) = coded.grid;
    let (stride, canvas_h) = ((columns * tw) as usize, (rows * th) as usize);
    let mut luma = vec![0u8; stride * canvas_h];
    let mut chroma = vec![128u8; stride * canvas_h / 2];
    let (tw, th) = (tw as usize, th as usize);
    for (n, tile) in tiles.iter().enumerate() {
        let (w, h, data) = tile.as_ref().ok_or_else(missing)?;
        if (*w as usize, *h as usize) != (tw, th) {
            return Err(Error::Unsupported("tiles of different sizes".into()));
        }
        let (x0, y0) = ((n % columns as usize) * tw, (n / columns as usize) * th);
        for row in 0..th {
            luma[(y0 + row) * stride + x0..][..tw].copy_from_slice(&data[row * tw..][..tw]);
        }
        for row in 0..th / 2 {
            chroma[(y0 / 2 + row) * stride + x0..][..tw].copy_from_slice(&data[(th + row) * tw..][..tw]);
        }
    }
    // Decoders give even sizes: the item's own size cuts the extra off.
    let (width, height) = match coded.size {
        (0, _) | (_, 0) => (stride as u32, canvas_h as u32),
        (w, h) => (w.min(stride as u32), h.min(canvas_h as u32)),
    };
    let mut signal = signal.unwrap_or_default();
    // Unspecified means BT.601, as for JPEG.
    if signal.matrix == 2 {
        signal.matrix = 6;
    }
    Ok(Planes { width, height, stride, luma, chroma, signal })
}

/// The NAL length size and parameter sets of an `hvcC` record.
fn hvcc_units(record: &[u8]) -> Option<(usize, Vec<&[u8]>)> {
    let length_size = (*record.get(21)? & 3) as usize + 1;
    let mut units = Vec::new();
    let mut at = 23;
    for _ in 0..*record.get(22)? {
        let count = u16::from_be_bytes(record.get(at + 1..at + 3)?.try_into().ok()?) as usize;
        at += 3;
        for _ in 0..count {
            let size = u16::from_be_bytes(record.get(at..at + 2)?.try_into().ok()?) as usize;
            units.push(record.get(at + 2..at + 2 + size)?);
            at += 2 + size;
        }
    }
    (length_size != 3).then_some((length_size, units))
}

/// The planes as BGRA, chroma upsampled bilinearly from its centre-sited
/// samples.
fn to_bgra(planes: &Planes, matrix: u8, full_range: bool) -> Picture {
    let (kr, kb) = match matrix {
        1 => (0.2126, 0.0722),
        4 => (0.30, 0.11),
        7 => (0.212, 0.087),
        9 | 10 => (0.2627, 0.0593),
        _ => (0.299, 0.114),
    };
    let kg = 1. - kr - kb;
    let (y_scale, y_offset, c_scale) = if full_range { (1., 0., 1.) } else { (255. / 219., 16., 255. / 224.) };
    let (r_v, g_u, g_v, b_u) =
        (2. * (1. - kr) * c_scale, 2. * kb * (1. - kb) / kg * c_scale, 2. * kr * (1. - kr) / kg * c_scale, 2. * (1. - kb) * c_scale);
    let (w, h, stride) = (planes.width as usize, planes.height as usize, planes.stride);
    let (chroma_w, chroma_h) = (stride / 2, planes.chroma.len() / stride);
    // The two chroma samples around a pixel and the nearer one's weight in quarters.
    let near = |i: usize, last: usize| if i.is_multiple_of(2) { (i / 2, (i / 2).saturating_sub(1)) } else { (i / 2, (i / 2 + 1).min(last)) };
    let mut pixels = vec![0u8; w * h * 4];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
    let band = h.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (n, rows) in pixels.chunks_mut(band * w * 4).enumerate() {
            scope.spawn(move || {
                for (dy, out) in rows.chunks_mut(w * 4).enumerate() {
                    let y = n * band + dy;
                    let (cy, oy) = near(y, chroma_h - 1);
                    for x in 0..w {
                        let (cx, ox) = near(x, chroma_w - 1);
                        let at = |row: usize, column: usize, c: usize| planes.chroma[row * stride + column * 2 + c] as f32;
                        let sample =
                            |c| (9. * at(cy, cx, c) + 3. * at(cy, ox, c) + 3. * at(oy, cx, c) + at(oy, ox, c)) / 16. - 128.;
                        let (u, v) = (sample(0), sample(1));
                        let l = (planes.luma[y * stride + x] as f32 - y_offset) * y_scale;
                        let pixel = |value: f32| value.round().clamp(0., 255.) as u8;
                        out[x * 4..][..4].copy_from_slice(&[pixel(l + b_u * u), pixel(l - g_u * u - g_v * v), pixel(l + r_v * v), 255]);
                    }
                }
            });
        }
    });
    Picture { width: planes.width, height: planes.height, pixels }
}

/// Display P3 and BT.2020 colours onto sRGB's primaries.
fn to_srgb(picture: &mut Picture, signal: Signal) {
    let m = match signal.primaries {
        12 => [[1.2249, -0.2247, 0.], [-0.0420, 1.0419, 0.], [-0.0197, -0.0786, 1.0979]],
        9 => [[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]],
        _ => return,
    };
    let srgb = |e: f32| if e <= 0.04045 { e / 12.92 } else { ((e + 0.055) / 1.055).powf(2.4) };
    let bt709 = |e: f32| if e < 0.081 { e / 4.5 } else { ((e + 0.099) / 1.099).powf(1. / 0.45) };
    let linear: Vec<f32> = (0..256).map(|i| if signal.transfer == 13 { srgb(i as f32 / 255.) } else { bt709(i as f32 / 255.) }).collect();
    let encode: Vec<u8> = (0..4096)
        .map(|i| {
            let l = i as f32 / 4095.;
            let e = if l <= 0.003_130_8 { l * 12.92 } else { 1.055 * l.powf(1. / 2.4) - 0.055 };
            (e * 255.).round() as u8
        })
        .collect();
    for p in picture.pixels.as_chunks_mut::<4>().0 {
        let rgb = [linear[p[2] as usize], linear[p[1] as usize], linear[p[0] as usize]];
        let out = m.map(|row| encode[((row[0] * rgb[0] + row[1] * rgb[1] + row[2] * rgb[2]).clamp(0., 1.) * 4095.).round() as usize]);
        (p[2], p[1], p[0]) = (out[0], out[1], out[2]);
    }
}

