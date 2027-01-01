//! Software encoding (x264, x265, SVT-AV1, VP9): frames are converted on the GPU as usual, copied to
//! staging textures and read back on the encoder thread.
//!
//! The pacer only queues the copy. The encoder thread maps without waiting, so a
//! GPU busy with a game never makes the pacer block on the device lock.

use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use windows::Win32::Graphics::Direct3D11::{
    ID3D11DeviceContext, ID3D11Texture2D, D3D11_CPU_ACCESS_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_MAP_FLAG_DO_NOT_WAIT,
    D3D11_MAP_READ, D3D11_TEXTURE2D_DESC, D3D11_USAGE_STAGING,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_WAS_STILL_DRAWING;

use crate::encode::video::{nv12_texture, VideoConfig};
use crate::encode::soft::{Library, Preset, SoftCodec};
use crate::error::{Context, Error, Result};
use crate::gpu::Gpu;
use crate::mf::Mta;
use crate::mux::MuxMsg;

/// Frames in flight between the pacer and the encoder.
const POOL: usize = 6;

pub(crate) struct SoftwareEncoder {
    pub textures: Vec<ID3D11Texture2D>,
    staging: Vec<ID3D11Texture2D>,
    context: ID3D11DeviceContext,
    free: Arc<Mutex<Vec<usize>>>,
    queue: Option<Sender<(usize, i64)>>,
    thread: Option<JoinHandle<Result<()>>>,
    pub name: String,
}

impl SoftwareEncoder {
    pub fn new(
        gpu: &Gpu,
        cfg: &VideoConfig,
        library: Library,
        preset: Preset,
        mux: SyncSender<MuxMsg>,
    ) -> Result<Self> {
        let keyint = cfg.fps * cfg.keyframe_secs.max(1);
        let codec = SoftCodec::new(library, cfg.width, cfg.height, cfg.fps, keyint, preset, (cfg.rate, cfg.tuning.cbr_buffer_ms))?;
        let textures = (0..POOL).map(|_| nv12_texture(gpu, cfg.width, cfg.height)).collect::<Result<Vec<_>>>()?;
        let staging = (0..POOL).map(|_| staging_texture(gpu, cfg.width, cfg.height)).collect::<Result<Vec<_>>>()?;
        // Drivers back staging memory on first use; pay that now, not on the first frame.
        for (texture, staging) in textures.iter().zip(&staging) {
            unsafe {
                gpu.context.CopyResource(staging, texture);
                let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
                gpu.context.Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).context("Reading a frame back")?;
                gpu.context.Unmap(staging, 0);
            }
        }
        let free = Arc::new(Mutex::new((0..POOL).collect::<Vec<_>>()));
        let (queue, frames) = mpsc::channel();
        let thread = {
            let job = Mta((gpu.context.clone(), staging.clone()));
            let (free, height) = (free.clone(), cfg.height as usize);
            std::thread::Builder::new()
                .name(format!("telecine {}", library.name()))
                .spawn(move || {
                    let (context, staging) = job.into_inner();
                    let result = encode_loop(codec, &context, &staging, height, &frames, &free, &mux);
                    let _ = mux.send(MuxMsg::VideoEnd);
                    result
                })
                .map_err(Error::Io)?
        };
        Ok(Self {
            textures,
            staging,
            context: gpu.context.clone(),
            free,
            queue: Some(queue),
            thread: Some(thread),
            name: if matches!(library, Library::Vp8 | Library::Vp9) {
                let speed = if preset == Preset::Veryfast { "realtime" } else { "good" };
                format!("{} ({speed})", library.name())
            } else {
                format!("{} ({preset:?})", library.name()).to_lowercase()
            },
        })
    }

    /// A free texture slot, or `None` while the encoder is behind.
    pub fn acquire(&self) -> Option<usize> {
        self.free.lock().unwrap().pop()
    }

    pub fn release(&self, slot: usize) {
        self.free.lock().unwrap().push(slot);
    }

    /// Queues the slot's frame for reading back and encoding.
    pub fn submit(&self, slot: usize, pts: i64) -> Result<()> {
        unsafe {
            self.context.CopyResource(&self.staging[slot], &self.textures[slot]);
            self.context.Flush();
        }
        let queue = self.queue.as_ref().ok_or(Error::Stopped("the encoder"))?;
        queue.send((slot, pts)).map_err(|_| Error::Stopped("the encoder"))
    }

    /// Encodes what's queued, drains x264 and waits for the thread.
    pub fn finish(mut self) -> Result<()> {
        self.queue = None;
        match self.thread.take() {
            Some(thread) => thread.join().map_err(|_| Error::Stopped("the encoder"))?,
            None => Ok(()),
        }
    }
}

impl Drop for SoftwareEncoder {
    fn drop(&mut self) {
        self.queue = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn staging_texture(gpu: &Gpu, width: u32, height: u32) -> Result<ID3D11Texture2D> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_NV12,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Usage: D3D11_USAGE_STAGING,
        BindFlags: 0,
        CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
        MiscFlags: 0,
    };
    let mut texture = None;
    unsafe { gpu.device.CreateTexture2D(&desc, None, Some(&mut texture)) }.context("Creating readback textures")?;
    texture.ok_or(Error::Unsupported("no readback texture".into()))
}

fn encode_loop(
    mut codec: SoftCodec,
    context: &ID3D11DeviceContext,
    staging: &[ID3D11Texture2D],
    height: usize,
    frames: &Receiver<(usize, i64)>,
    free: &Mutex<Vec<usize>>,
    mux: &SyncSender<MuxMsg>,
) -> Result<()> {
    let send = |packet| mux.send(MuxMsg::Video(packet)).map_err(|_| Error::Stopped("the file writer"));
    let mut packets = Vec::new();
    for (slot, pts) in frames {
        let texture = &staging[slot];
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        loop {
            let result =
                unsafe { context.Map(texture, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT.0 as u32, Some(&mut mapped)) };
            match result {
                Ok(()) => break,
                Err(err) if err.code() == DXGI_ERROR_WAS_STILL_DRAWING => {
                    std::thread::sleep(Duration::from_micros(250))
                }
                Err(err) => return Err(Error::Windows { context: "Reading a frame back", source: err }),
            }
        }
        let pitch = mapped.RowPitch as usize;
        let y = mapped.pData as *const u8;
        // The chroma plane follows the luma rows.
        let uv = unsafe { y.add(pitch * height) };
        let encoded = unsafe { codec.encode(y, pitch, uv, pitch, pts, &mut packets) };
        unsafe { context.Unmap(texture, 0) };
        free.lock().unwrap().push(slot);
        encoded?;
        for packet in packets.drain(..) {
            send(packet)?;
        }
    }
    while let Some(packet) = codec.drain()? {
        send(packet)?;
    }
    Ok(())
}
