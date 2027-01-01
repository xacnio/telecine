//! NVIDIA GPUs through the NVENC API itself: preset P4 tuned for quality, B-frames as the preset sets them. Media
//! Foundation's NVIDIA encoder can't do B-frames, which costs quality per bit.
//!
//! Frames are NV12 textures from a fixed pool, registered with NVENC once. A
//! texture comes back to the pool when NVENC is done with it, which with
//! B-frames is a few frames later.

use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D11::{ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D};

use crate::encode::video::{nv12_texture, VideoConfig};
use crate::error::{Error, Result};
use crate::gpu::Gpu;
use crate::mf::Mta;
use crate::mux::{MuxMsg, Packet};
use crate::{clock, RateControl, VideoCodec};

/// Textures beyond what NVENC holds, for the pacer to fill.
const SPARE: usize = 3;

#[repr(C)]
struct Config {
    codec: c_int,
    width: u32,
    height: u32,
    fps: u32,
    keyint: u32,
    mode: c_int,
    kbps: u32,
    max_kbps: u32,
    quality: u32,
    preset: u32,
    lookahead: u32,
    spatial_aq: u32,
    temporal_aq: u32,
    cbr_buffer_ms: u32,
}

#[repr(C)]
struct Session {
    _private: [u8; 0],
}

type PacketFn = unsafe extern "C" fn(*mut c_void, *const u8, u32, i64, c_int);
type FreeFn = unsafe extern "C" fn(*mut c_void, c_int);

unsafe extern "C" {
    fn tc_nvenc_open(
        device: *mut c_void,
        config: *const Config,
        reorder: *mut u32,
        held: *mut u32,
        out: *mut *mut Session,
        err: *mut c_char,
    ) -> c_int;
    fn tc_nvenc_register(session: *mut Session, textures: *const *mut c_void, count: c_int, err: *mut c_char) -> c_int;
    fn tc_nvenc_encode(
        session: *mut Session,
        slot: c_int,
        pts: i64,
        packet: PacketFn,
        free: FreeFn,
        user: *mut c_void,
        err: *mut c_char,
    ) -> c_int;
    fn tc_nvenc_close(session: *mut Session);
}

/// Free texture slots; the bell rings when one comes back.
#[derive(Default)]
struct Pool {
    free: Mutex<Vec<usize>>,
    bell: Condvar,
    /// Why the encode thread ended early, for the caller's next submit.
    failed: Mutex<Option<String>>,
}

struct Encoder(*mut Session);

// SAFETY: An NVENC session may be used from any thread, one at a time; only the
// encode thread uses it after the handover.
unsafe impl Send for Encoder {}

impl Drop for Encoder {
    fn drop(&mut self) {
        unsafe { tc_nvenc_close(self.0) }
    }
}

pub(crate) struct NvencEncoder {
    pub textures: Vec<ID3D11Texture2D>,
    context: ID3D11DeviceContext,
    pool: Arc<Pool>,
    queue: Option<Sender<(usize, i64)>>,
    thread: Option<JoinHandle<Result<()>>>,
    pub name: String,
}

impl NvencEncoder {
    pub fn new(gpu: &Gpu, cfg: &VideoConfig, mux: SyncSender<MuxMsg>) -> Result<Self> {
        let (codec, name) = match cfg.codec {
            VideoCodec::H264 => (0, "NVENC H.264"),
            VideoCodec::Hevc => (1, "NVENC HEVC"),
            VideoCodec::Av1 => (2, "NVENC AV1"),
            VideoCodec::Vp9 => return Err(Error::Unsupported("nothing here encodes VP9".into())),
            VideoCodec::Vp8 => return Err(Error::Unsupported("nothing here encodes VP8".into())),
            VideoCodec::Mpeg2 => return Err(Error::Unsupported("nothing here encodes MPEG-2".into())),
            VideoCodec::ProRes => return Err(Error::Unsupported("nothing here encodes ProRes".into())),
            VideoCodec::Mjpeg => return Err(Error::Unsupported("nothing here encodes Motion JPEG".into())),
        };
        let (mode, kbps, max_kbps, quality) = match cfg.rate {
            RateControl::Cbr { kbps } => (0, kbps, kbps, 0),
            RateControl::Vbr { kbps, max_kbps } => (1, kbps, max_kbps, 0),
            RateControl::TargetQuality { cq, kbps, max_kbps } => (2, kbps, max_kbps, cq as u32),
            // 100 best, 1 worst, onto the quantizer scale.
            RateControl::Quality(q) => {
                let max = if cfg.codec == VideoCodec::Av1 { 255 } else { 51 };
                (2, 0, 0, (max * (100 - q.min(100) as u32) / 100).max(1))
            }
            RateControl::ConstantQp(qp) => (3, 0, 0, qp as u32),
            RateControl::Lossless => (4, 0, 0, 0),
        };
        let config = Config {
            codec,
            width: cfg.width,
            height: cfg.height,
            fps: cfg.fps,
            keyint: cfg.fps * cfg.keyframe_secs.max(1),
            mode,
            kbps,
            max_kbps,
            quality,
            preset: cfg.tuning.preset.clamp(1, 7) as u32,
            lookahead: cfg.tuning.lookahead as u32,
            spatial_aq: cfg.tuning.spatial_aq.min(15) as u32,
            temporal_aq: cfg.tuning.temporal_aq as u32,
            cbr_buffer_ms: cfg.tuning.cbr_buffer_ms,
        };
        let (mut session, mut reorder, mut held) = (std::ptr::null_mut(), 0u32, 0u32);
        let mut err = [0 as c_char; 256];
        let message = |err: &[c_char]| unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned();
        let device: &ID3D11Device = &gpu.device;
        let status =
            unsafe { tc_nvenc_open(device.as_raw(), &config, &mut reorder, &mut held, &mut session, err.as_mut_ptr()) };
        if status != 0 || session.is_null() {
            return Err(Error::Unsupported(message(&err)));
        }
        let encoder = Encoder(session);
        let pool_size = held as usize + SPARE;
        let textures = (0..pool_size).map(|_| nv12_texture(gpu, cfg.width, cfg.height)).collect::<Result<Vec<_>>>()?;
        let raw: Vec<*mut c_void> = textures.iter().map(|t| t.as_raw()).collect();
        if unsafe { tc_nvenc_register(encoder.0, raw.as_ptr(), raw.len() as c_int, err.as_mut_ptr()) } != 0 {
            return Err(Error::Unsupported(message(&err)));
        }

        let pool = Arc::new(Pool { free: Mutex::new((0..pool_size).collect()), ..Default::default() });
        let (queue, frames) = mpsc::channel();
        let frame_hns = clock::HNS_PER_SEC / cfg.fps.max(1) as i64;
        let state = State {
            pending: VecDeque::new(),
            delay: reorder as i64 * frame_hns,
            packets: Vec::new(),
            freed: Vec::new(),
        };
        let thread = {
            let (pool, device) = (pool.clone(), Mta(gpu.device.clone()));
            std::thread::Builder::new()
                .name("telecine nvenc".into())
                .spawn(move || {
                    // Keeps the device alive as long as the session.
                    let _device = device;
                    let result = encode_loop(encoder, state, &frames, &pool, &mux);
                    if let Err(err) = &result {
                        let why = match err {
                            Error::Encoder(why) => why.clone(),
                            other => other.to_string(),
                        };
                        *pool.failed.lock().unwrap() = Some(why);
                    }
                    let _ = mux.send(MuxMsg::VideoEnd);
                    result
                })
                .map_err(Error::Io)?
        };
        Ok(Self { textures, context: gpu.context.clone(), pool, queue: Some(queue), thread: Some(thread), name: name.into() })
    }

    pub fn acquire(&self) -> Option<usize> {
        self.pool.free.lock().unwrap().pop()
    }

    /// Like `acquire`, but sleeps until a texture comes back or the timeout passes.
    pub fn wait_acquire(&self, timeout: Duration) -> Option<usize> {
        let until = Instant::now() + timeout;
        let mut free = self.pool.free.lock().unwrap();
        loop {
            if let Some(slot) = free.pop() {
                return Some(slot);
            }
            let left = until.checked_duration_since(Instant::now())?;
            free = self.pool.bell.wait_timeout(free, left).unwrap().0;
        }
    }

    pub fn release(&self, slot: usize) {
        self.pool.free.lock().unwrap().push(slot);
        self.pool.bell.notify_all();
    }

    /// Queues the slot's frame. `pts` is in 100 ns from the recording start.
    pub fn submit(&self, slot: usize, pts: i64) -> Result<()> {
        // The conversion into the texture must reach the GPU before NVENC reads it.
        unsafe { self.context.Flush() };
        let queue = self.queue.as_ref().ok_or(Error::Stopped("the encoder"))?;
        queue.send((slot, pts)).map_err(|_| match self.pool.failed.lock().unwrap().clone() {
            Some(why) => Error::Encoder(why),
            None => Error::Stopped("the encoder"),
        })
    }

    /// Encodes what's queued, flushes NVENC and waits for the thread.
    pub fn finish(mut self) -> Result<()> {
        self.queue = None;
        match self.thread.take() {
            Some(thread) => thread.join().map_err(|_| Error::Stopped("the encoder"))?,
            None => Ok(()),
        }
    }
}

impl Drop for NvencEncoder {
    fn drop(&mut self) {
        self.queue = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// What the callbacks fill while NVENC hands out packets.
struct State {
    /// Input times not yet matched with a packet, in input order.
    pending: VecDeque<i64>,
    /// How far decode times run behind: one frame per B-frame.
    delay: i64,
    packets: Vec<Packet>,
    freed: Vec<usize>,
}

unsafe extern "C" fn on_packet(user: *mut c_void, data: *const u8, size: u32, pts: i64, key: c_int) {
    // SAFETY: `user` is the encode thread's State, `data` NVENC's locked packet.
    let (state, data) = unsafe { (&mut *(user as *mut State), std::slice::from_raw_parts(data, size as usize)) };
    // Packets come in decode order; the n-th one decodes at the n-th input time,
    // moved back by the B-frame delay so it never comes after its own picture.
    let dts = state.pending.pop_front().unwrap_or(pts) - state.delay;
    state.packets.push(Packet { pts, dts: dts.min(pts), key: key != 0, data: data.to_vec() });
}

unsafe extern "C" fn on_free(user: *mut c_void, slot: c_int) {
    // SAFETY: `user` is the encode thread's State.
    let state = unsafe { &mut *(user as *mut State) };
    state.freed.push(slot as usize);
}

fn encode_loop(
    encoder: Encoder,
    mut state: State,
    frames: &Receiver<(usize, i64)>,
    pool: &Pool,
    mux: &SyncSender<MuxMsg>,
) -> Result<()> {
    let step = |slot: c_int, pts: i64, state: &mut State| -> Result<()> {
        if slot >= 0 {
            state.pending.push_back(pts);
        }
        let mut err = [0 as c_char; 256];
        let status = unsafe {
            tc_nvenc_encode(encoder.0, slot, pts, on_packet, on_free, state as *mut State as *mut c_void, err.as_mut_ptr())
        };
        if !state.freed.is_empty() {
            pool.free.lock().unwrap().extend(state.freed.drain(..));
            pool.bell.notify_all();
        }
        for packet in state.packets.drain(..) {
            mux.send(MuxMsg::Video(packet)).map_err(|_| Error::Stopped("the file writer"))?;
        }
        if status != 0 {
            let message = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned();
            return Err(Error::Encoder(message));
        }
        Ok(())
    };
    for (slot, pts) in frames {
        step(slot as c_int, pts, &mut state)?;
    }
    step(-1, 0, &mut state)
}
