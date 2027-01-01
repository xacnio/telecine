//! Pictures as AV1 or HEVC frames, for AVIF and HEIC files: encoded on the
//! GPU (HEVC on the CPU where it has no encoder), and decoded on it, or on
//! the CPU, where Windows has no extension for them.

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
use crate::heif::{nv12, quantizer, Coded, Item, Planes, Tile, MAX_SIDE, MIN_SIDE};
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
    // Alpha a little finer than colour: edges show its errors.
    let alpha_qp = qp.saturating_sub(qp / 6);
    let gpu = std::thread::scope(|scope| {
        scope
            .spawn(|| -> Result<(Item, Option<Item>)> {
                crate::mf::com_thread()?;
                crate::mf::startup()?;
                let gpu = Gpu::new()?;
                let color = encode(&gpu, codec, coded, &color, qp)?;
                let alpha = alpha.as_deref().map(|planes| encode(&gpu, codec, coded, planes, alpha_qp)).transpose()?;
                Ok((color, alpha))
            })
            .join()
            .map_err(|_| Error::Stopped("the picture encoder"))?
    });
    let (color, alpha) = match gpu {
        Ok(items) => items,
        // HEVC on the CPU where the GPU has no encoder for it.
        Err(_) if codec == VideoCodec::Hevc => (
            crate::hevcenc::heif_item(&color, coded, qp)?,
            alpha.map(|planes| crate::hevcenc::heif_item(&planes, coded, alpha_qp)).transpose()?,
        ),
        Err(err) => return Err(err),
    };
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

/// A HEIF file's picture, AVIF or HEIC, decoded on the GPU through D3D11
/// video decoding or NVDEC. 8-bit 4:2:0 only.
pub(crate) fn open_heif(file: &[u8]) -> Result<Picture> {
    let primary = crate::heif::read(file).ok_or(Error::Unsupported("not a HEIF picture this reader takes".into()))?;
    crate::heif::picture(&primary, &mut |coded| decode(primary.codec, coded))
}

/// Every tile through the first decoder that takes them all: the GPU's,
/// then the CPU's.
fn decode(codec: VideoCodec, coded: &Coded) -> Result<Planes> {
    let mut failures = Vec::new();
    for kind in [Decoder::D3d11va, Decoder::Nvdec, Decoder::Cpu] {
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
            let (length_size, units) = crate::heif::hvcc_units(&coded.config).ok_or_else(bad)?;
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
                *slot = Some((frame.stride(), frame.rows(), frame.data.to_vec()));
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

    let tiles = tiles
        .into_iter()
        .map(|tile| {
            tile.map(|(width, height, data)| {
                let (luma, chroma) = data.split_at(width as usize * height as usize);
                let wide = |plane: &[u8]| plane.iter().map(|&v| (v as u16) << 8).collect();
                Tile { width, height, luma: wide(luma), chroma: wide(chroma) }
            })
        })
        .collect();
    let signal = signal.unwrap_or_default();
    let mut planes = coded.stitch(tiles, signal)?;
    // HDR comes back from D3D11 tone mapped already.
    if matches!(signal.transfer, 16 | 18) {
        planes.tone_mapped = true;
        planes.signal = Signal { primaries: 1, transfer: 1, matrix: 1, full_range: false, ..signal };
    }
    Ok(planes)
}
