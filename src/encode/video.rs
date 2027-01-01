//! Hardware H.264/HEVC/AV1 through Media Foundation's asynchronous encoder MFTs.
//!
//! Frames are NV12 textures from a fixed pool. Each pool sample is a tracked
//! sample: when the encoder lets go of it, it comes back to the free list, so
//! a texture is never overwritten while the encoder still reads it.

use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use windows::core::{implement, Interface, GUID};
use windows::Win32::Graphics::Direct3D11::{
    ID3D11Texture2D, D3D11_BIND_FLAG, D3D11_BIND_RENDER_TARGET, D3D11_BIND_VIDEO_ENCODER, D3D11_TEXTURE2D_DESC,
    D3D11_USAGE_DEFAULT,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_SAMPLE_DESC};
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::CoTaskMemFree;
use windows::Win32::System::Variant::{VARIANT, VARENUM, VT_UI4, VT_UI8};

use crate::error::{Context, Error, Result};
use crate::gpu::Gpu;
use crate::mf::{com_thread, Mta};
use crate::mux::{MuxMsg, Packet};
use crate::{clock, RateControl, VideoCodec};

/// Pool sample attribute holding its texture index.
const SLOT: GUID = GUID::from_u128(0x6a1e_4c2b_8f3d_4e5a_9b7c_1d2e_3f40_5162);
const POOL: usize = 8;

/// Free pool samples; the bell rings when a sample comes back or the encoder asks for input.
#[derive(Default)]
struct Pool {
    free: Mutex<Vec<Mta<IMFSample>>>,
    bell: Condvar,
}

type Free = Arc<Pool>;

pub(crate) struct VideoConfig {
    pub codec: VideoCodec,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub rate: RateControl,
    /// Frames from one keyframe to the next.
    pub keyint: u32,
    pub tuning: crate::Tuning,
}

pub(crate) struct VideoEncoder {
    transform: IMFTransform,
    credits: Arc<AtomicI64>,
    free: Free,
    release: IMFAsyncCallback,
    output: Option<(JoinHandle<Result<()>>, mpsc::Receiver<()>)>,
    frame_hns: i64,
    pub textures: Vec<ID3D11Texture2D>,
    pub name: String,
}

impl VideoEncoder {
    pub fn new(gpu: &Gpu, cfg: &VideoConfig, mux: SyncSender<MuxMsg>) -> Result<Self> {
        let (transform, name) = find_encoder(gpu, cfg.codec)?;
        unsafe {
            let attributes = transform.GetAttributes().context("Reading encoder attributes")?;
            attributes.SetUINT32(&MF_TRANSFORM_ASYNC_UNLOCK, 1).context("Unlocking the encoder")?;
            transform
                .ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, gpu.manager.as_raw() as usize)
                .context("Giving the encoder the GPU")?;

            // Some encoders only take GOP and rate control before the output type.
            let early = configure(&transform, cfg);
            let output = video_type(cfg, output_subtype(cfg.codec))?;
            let kbps = cfg.rate.nominal_kbps();
            if kbps > 0 {
                output.SetUINT32(&MF_MT_AVG_BITRATE, kbps * 1000)?;
            }
            let profile = match cfg.codec {
                VideoCodec::H264 => eAVEncH264VProfile_High.0 as u32,
                VideoCodec::Hevc => eAVEncH265VProfile_Main_420_8.0 as u32,
                VideoCodec::Av1 => eAVEncAV1VProfile_Main_420_8.0 as u32,
                VideoCodec::Vp9 | VideoCodec::Vp8 | VideoCodec::Mpeg2 | VideoCodec::ProRes | VideoCodec::Mjpeg => 0,
            };
            output.SetUINT32(&MF_MT_MPEG2_PROFILE, profile)?;
            transform.SetOutputType(0, &output, 0).context("Setting the encoder output")?;
            let late = configure(&transform, cfg);
            if !early && !late {
                return Err(Error::Unsupported(format!("{name} doesn't support {:?}", cfg.rate)));
            }
            let input = video_type(cfg, MFVideoFormat_NV12)?;
            transform.SetInputType(0, &input, 0).context("Setting the encoder input")?;

            transform.ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0).context("Starting the encoder")?;
            transform.ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0).context("Starting the encoder")?;
        }

        let textures = (0..POOL).map(|_| nv12_texture(gpu, cfg.width, cfg.height)).collect::<Result<Vec<_>>>()?;
        let free = Free::default();
        for (index, texture) in textures.iter().enumerate() {
            free.free.lock().unwrap().push(Mta(pool_sample(texture, index as u32)?));
        }
        let release: IMFAsyncCallback = Released { free: free.clone() }.into();

        let credits = Arc::new(AtomicI64::new(0));
        let filler = Filler::new(cfg);
        let events: IMFMediaEventGenerator = transform.cast().context("The encoder has no events")?;
        let (done_tx, done_rx) = mpsc::channel();
        let thread = {
            let job = Mta((transform.clone(), events, credits.clone(), free.clone()));
            std::thread::Builder::new()
                .name("telecine video output".into())
                .spawn(move || {
                    let (transform, events, credits, free) = job.into_inner();
                    let result = output_loop(&transform, &events, &credits, &free, filler, &mux);
                    let _ = mux.send(MuxMsg::VideoEnd);
                    let _ = done_tx.send(());
                    result
                })
                .map_err(Error::Io)?
        };

        Ok(Self {
            transform,
            credits,
            free,
            release,
            output: Some((thread, done_rx)),
            frame_hns: clock::HNS_PER_SEC / cfg.fps as i64,
            textures,
            name,
        })
    }

    /// Waits until the encoder asks for its first frame.
    pub fn wait_ready(&self, timeout: Duration) -> bool {
        let until = std::time::Instant::now() + timeout;
        while self.credits.load(Ordering::Acquire) <= 0 {
            if std::time::Instant::now() >= until {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    /// A free pool sample and its texture index, if the encoder can take a frame now.
    pub fn acquire(&self) -> Option<(IMFSample, usize)> {
        if self.credits.load(Ordering::Acquire) <= 0 {
            return None;
        }
        let sample = self.free.free.lock().unwrap().pop()?.into_inner();
        let slot = unsafe { sample.GetUINT32(&SLOT) }.unwrap_or(0) as usize;
        Some((sample, slot))
    }

    /// Like `acquire`, but sleeps until the encoder can take a frame or the timeout passes.
    pub fn wait_acquire(&self, timeout: Duration) -> Option<(IMFSample, usize)> {
        let until = Instant::now() + timeout;
        let mut free = self.free.free.lock().unwrap();
        loop {
            if self.credits.load(Ordering::Acquire) > 0
                && let Some(sample) = free.pop()
            {
                let sample = sample.into_inner();
                let slot = unsafe { sample.GetUINT32(&SLOT) }.unwrap_or(0) as usize;
                return Some((sample, slot));
            }
            let left = until.checked_duration_since(Instant::now())?;
            free = self.free.bell.wait_timeout(free, left).unwrap().0;
        }
    }

    /// Returns an unused sample to the pool.
    pub fn release(&self, sample: IMFSample) {
        self.free.free.lock().unwrap().push(Mta(sample));
    }

    /// Hands a filled sample to the encoder. `pts` is in 100 ns from the recording start.
    pub fn submit(&self, sample: IMFSample, pts: i64) -> Result<()> {
        unsafe {
            sample.cast::<IMFTrackedSample>()?.SetAllocator(&self.release, None)?;
            sample.SetSampleTime(pts)?;
            sample.SetSampleDuration(self.frame_hns)?;
            self.credits.fetch_sub(1, Ordering::AcqRel);
            self.transform.ProcessInput(0, &sample, 0).context("Encoding a frame")
        }
    }

    /// Encodes what's left and waits for the last packet.
    pub fn finish(mut self) -> Result<()> {
        unsafe {
            let _ = self.transform.ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, 0);
            self.transform.ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0).context("Draining the encoder")?;
        }
        let (thread, done) = self.output.take().unwrap();
        if done.recv_timeout(Duration::from_secs(10)).is_err() {
            return Err(Error::Stopped("the video encoder"));
        }
        thread.join().map_err(|_| Error::Stopped("the video encoder"))?
    }
}

impl Drop for VideoEncoder {
    fn drop(&mut self) {
        unsafe {
            let _ = self.transform.ProcessMessage(MFT_MESSAGE_NOTIFY_END_STREAMING, 0);
            if let Ok(shutdown) = self.transform.cast::<IMFShutdown>() {
                let _ = shutdown.Shutdown();
            }
        }
    }
}

/// Encodes one frame with the GPU's `codec` encoder; its name if a packet came out.
pub(crate) fn probe(gpu: &Gpu, codec: VideoCodec) -> Result<String> {
    // Hardware encoders refuse tiny frames.
    let cfg = VideoConfig {
        codec,
        width: 640,
        height: 360,
        fps: 30,
        rate: RateControl::Cbr { kbps: 1000 },
        keyint: 30,
        tuning: Default::default(),
    };
    let (tx, rx) = mpsc::sync_channel(16);
    let encoder = VideoEncoder::new(gpu, &cfg, tx)?;
    let name = encoder.name.clone();
    let (sample, _) = encoder.wait_acquire(Duration::from_secs(2)).ok_or(Error::Stopped("the video encoder"))?;
    encoder.submit(sample, 0)?;
    encoder.finish()?;
    if rx.try_iter().any(|msg| matches!(msg, MuxMsg::Video(_))) {
        Ok(name)
    } else {
        Err(Error::Unsupported(format!("{name} made no output")))
    }
}

#[implement(IMFAsyncCallback)]
struct Released {
    free: Free,
}

impl IMFAsyncCallback_Impl for Released_Impl {
    fn GetParameters(&self, _flags: *mut u32, _queue: *mut u32) -> windows::core::Result<()> {
        Err(windows::Win32::Foundation::E_NOTIMPL.into())
    }

    fn Invoke(&self, result: windows::core::Ref<IMFAsyncResult>) -> windows::core::Result<()> {
        let result = result.ok()?;
        let sample: IMFSample = unsafe { result.GetObject()? }.cast()?;
        self.free.free.lock().unwrap().push(Mta(sample));
        self.free.bell.notify_all();
        Ok(())
    }
}

fn output_subtype(codec: VideoCodec) -> GUID {
    match codec {
        VideoCodec::H264 => MFVideoFormat_H264,
        VideoCodec::Hevc => MFVideoFormat_HEVC,
        VideoCodec::Av1 => MFVideoFormat_AV1,
        VideoCodec::Vp9 => MFVideoFormat_VP90,
        VideoCodec::Vp8 => MFVideoFormat_VP80,
        VideoCodec::Mpeg2 => MFVideoFormat_MPEG2,
        VideoCodec::ProRes => crate::nvdec::fourcc_subtype(b"apcn"),
        VideoCodec::Mjpeg => MFVideoFormat_MJPG,
    }
}

/// The first hardware encoder on the device's GPU.
fn find_encoder(gpu: &Gpu, codec: VideoCodec) -> Result<(IMFTransform, String)> {
    let input = MFT_REGISTER_TYPE_INFO { guidMajorType: MFMediaType_Video, guidSubtype: MFVideoFormat_NV12 };
    let output = MFT_REGISTER_TYPE_INFO { guidMajorType: MFMediaType_Video, guidSubtype: output_subtype(codec) };
    unsafe {
        let mut attributes = None;
        MFCreateAttributes(&mut attributes, 1)?;
        let attributes = attributes.ok_or(Error::Unsupported("no MF attributes".into()))?;
        let luid = std::slice::from_raw_parts(
            (&gpu.luid as *const _) as *const u8,
            std::mem::size_of_val(&gpu.luid),
        );
        attributes.SetBlob(&MFT_ENUM_ADAPTER_LUID, luid)?;

        let (mut list, mut count) = (std::ptr::null_mut(), 0u32);
        MFTEnum2(
            MFT_CATEGORY_VIDEO_ENCODER,
            MFT_ENUM_FLAG_HARDWARE | MFT_ENUM_FLAG_SORTANDFILTER,
            Some(&input),
            Some(&output),
            &attributes,
            &mut list,
            &mut count,
        )
        .context("Looking for a hardware encoder")?;
        let activates: Vec<Option<IMFActivate>> =
            (0..count as usize).map(|i| std::ptr::read(list.add(i))).collect();
        if !list.is_null() {
            CoTaskMemFree(Some(list as _));
        }
        for activate in activates.into_iter().flatten() {
            let name = friendly_name(&activate).unwrap_or_else(|| "hardware encoder".into());
            if let Ok(transform) = activate.ActivateObject::<IMFTransform>() {
                return Ok((transform, name));
            }
        }
        Err(Error::Unsupported(format!("no hardware {codec:?} encoder on {}", gpu.adapter)))
    }
}

fn friendly_name(activate: &IMFActivate) -> Option<String> {
    let (mut text, mut len) = (windows::core::PWSTR::null(), 0);
    unsafe {
        activate.GetAllocatedString(&MFT_FRIENDLY_NAME_Attribute, &mut text, &mut len).ok()?;
        let name = text.to_string().ok();
        CoTaskMemFree(Some(text.0 as _));
        name
    }
}

fn video_type(cfg: &VideoConfig, subtype: GUID) -> Result<IMFMediaType> {
    unsafe {
        let t = MFCreateMediaType()?;
        t.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
        t.SetGUID(&MF_MT_SUBTYPE, &subtype)?;
        t.SetUINT64(&MF_MT_FRAME_SIZE, ((cfg.width as u64) << 32) | cfg.height as u64)?;
        t.SetUINT64(&MF_MT_FRAME_RATE, ((cfg.fps as u64) << 32) | 1)?;
        t.SetUINT64(&MF_MT_PIXEL_ASPECT_RATIO, (1 << 32) | 1)?;
        t.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)?;
        t.SetUINT32(&MF_MT_VIDEO_PRIMARIES, MFVideoPrimaries_BT709.0 as u32)?;
        t.SetUINT32(&MF_MT_TRANSFER_FUNCTION, MFVideoTransFunc_709.0 as u32)?;
        t.SetUINT32(&MF_MT_YUV_MATRIX, MFVideoTransferMatrix_BT709.0 as u32)?;
        t.SetUINT32(&MF_MT_VIDEO_NOMINAL_RANGE, MFNominalRange_16_235.0 as u32)?;
        Ok(t)
    }
}

/// Rate control and GOP. False when the encoder refused the rate control.
fn configure(transform: &IMFTransform, cfg: &VideoConfig) -> bool {
    let Ok(api) = transform.cast::<ICodecAPI>() else { return false };
    let set = |key: &GUID, kind: VARENUM, value: u64| unsafe {
        let mut variant = VARIANT::default();
        let inner = &mut *variant.Anonymous.Anonymous;
        inner.vt = kind;
        if kind == VT_UI8 {
            inner.Anonymous.ullVal = value;
        } else {
            inner.Anonymous.ulVal = value as u32;
        }
        api.SetValue(key, &variant).is_ok()
    };
    let set32 = |key: &GUID, value: u32| set(key, VT_UI4, value as u64);
    let mode = |m: eAVEncCommonRateControlMode| set32(&CODECAPI_AVEncCommonRateControlMode, m.0 as u32);
    let quality = |q: u8| mode(eAVEncCommonRateControlMode_Quality) && set32(&CODECAPI_AVEncCommonQuality, q as u32);
    // The same QP in the I, P and B fields.
    let constant_qp = |qp: u8| {
        let qp = qp as u64;
        let all = set(&CODECAPI_AVEncVideoEncodeQP, VT_UI8, qp);
        // Per frame type: I, P and B in 16-bit fields.
        let typed = set(&CODECAPI_AVEncVideoEncodeFrameTypeQP, VT_UI8, qp | qp << 16 | qp << 32);
        mode(eAVEncCommonRateControlMode_Quality) && (all || typed)
    };
    // AV1 quantizers run 0-63 here and 0-255 in the crate's scale and NVENC.
    let av1_qp = |qp: u8| ((qp as u32 * 63 + 127) / 255) as u8;
    let rate = match cfg.rate {
        RateControl::Cbr { kbps } => {
            // A one second buffer by default, as with x264, keeps a stream's rate steady.
            // Not every encoder takes it. Encoders run about 5% over their mean, so aim
            // that much lower; the filler makes up the rest.
            let ok = mode(eAVEncCommonRateControlMode_CBR) && set32(&CODECAPI_AVEncCommonMeanBitRate, kbps * 950);
            let _ = set32(&CODECAPI_AVEncCommonBufferSize, kbps.saturating_mul(buffer_ms(cfg)));
            ok
        }
        RateControl::Vbr { kbps, max_kbps } => {
            mode(eAVEncCommonRateControlMode_PeakConstrainedVBR)
                && set32(&CODECAPI_AVEncCommonMeanBitRate, kbps * 1000)
                && set32(&CODECAPI_AVEncCommonMaxBitRate, max_kbps * 1000)
        }
        RateControl::Quality(q) => quality(q),
        // Matched to NVENC's by measured size and quality. The AV1 quality mode tops
        // out early, so AV1 holds a quantizer instead.
        RateControl::TargetQuality { cq, .. } if cfg.codec == VideoCodec::Av1 => constant_qp(av1_qp(cq)),
        RateControl::TargetQuality { cq, .. } => quality((100 - (cq as i32 - 20) * 10 / 3).clamp(1, 100) as u8),
        RateControl::ConstantQp(qp) if cfg.codec == VideoCodec::Av1 => constant_qp(av1_qp(qp)),
        RateControl::ConstantQp(qp) => constant_qp(qp.min(51)),
        // No lossless mode here; the finest quantizer comes closest. AV1 refuses 0.
        RateControl::Lossless => constant_qp((cfg.codec == VideoCodec::Av1) as u8),
    };
    set32(&CODECAPI_AVEncMPVGOPSize, cfg.keyint.max(1));
    // No B-frames: output order is decode order and latency stays at one frame.
    set32(&CODECAPI_AVEncMPVDefaultBPictureCount, 0);
    rate
}

pub(crate) fn nv12_texture(gpu: &Gpu, width: u32, height: u32) -> Result<ID3D11Texture2D> {
    let make = |bind: D3D11_BIND_FLAG| {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_NV12,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: bind.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut texture = None;
        unsafe { gpu.device.CreateTexture2D(&desc, None, Some(&mut texture)) }.map(|_| texture)
    };
    // Some drivers refuse the encoder bind flag; the encoder still reads plain render targets.
    let texture = make(D3D11_BIND_RENDER_TARGET | D3D11_BIND_VIDEO_ENCODER)
        .or_else(|_| make(D3D11_BIND_RENDER_TARGET))
        .context("Creating encoder textures")?;
    texture.ok_or(Error::Unsupported("no NV12 texture".into()))
}

fn pool_sample(texture: &ID3D11Texture2D, index: u32) -> Result<IMFSample> {
    unsafe {
        let sample: IMFSample = MFCreateTrackedSample().context("Creating a frame sample")?.cast()?;
        let buffer = MFCreateDXGISurfaceBuffer(&ID3D11Texture2D::IID, texture, 0, false)
            .context("Wrapping a texture for the encoder")?;
        if let Ok(buffer2d) = buffer.cast::<IMF2DBuffer>() {
            buffer.SetCurrentLength(buffer2d.GetContiguousLength()?)?;
        }
        sample.AddBuffer(&buffer)?;
        sample.SetUINT32(&SLOT, index)?;
        Ok(sample)
    }
}

fn output_loop(
    transform: &IMFTransform,
    events: &IMFMediaEventGenerator,
    credits: &AtomicI64,
    free: &Pool,
    mut filler: Option<Filler>,
    mux: &SyncSender<MuxMsg>,
) -> Result<()> {
    com_thread()?;
    loop {
        let event = unsafe { events.GetEvent(MEDIA_EVENT_GENERATOR_GET_EVENT_FLAGS(0)) }
            .context("Waiting for the encoder")?;
        let kind = unsafe { event.GetType() }?;
        let kind = MF_EVENT_TYPE(kind as i32);
        if kind == METransformNeedInput {
            credits.fetch_add(1, Ordering::AcqRel);
            // Taking the lock keeps a waiter from missing this.
            drop(free.free.lock().unwrap());
            free.bell.notify_all();
        } else if kind == METransformHaveOutput {
            if let Some(mut packet) = take_output(transform)? {
                if let Some(filler) = &mut filler {
                    filler.pad(&mut packet.data);
                }
                if mux.send(MuxMsg::Video(packet)).is_err() {
                    return Err(Error::Stopped("the file writer"));
                }
            }
        } else if kind == METransformDrainComplete {
            return Ok(());
        }
    }
}

/// The CBR buffer in milliseconds, one second unless the tuning says otherwise.
fn buffer_ms(cfg: &VideoConfig) -> u32 {
    match cfg.tuning.cbr_buffer_ms {
        0 => 1000,
        ms => ms,
    }
}

/// Fills a constant bitrate stream up to its rate with filler NAL units, as
/// hardware encoders leave easy scenes far below it.
struct Filler {
    header: &'static [u8],
    per_frame: i64,
    /// Bytes the encoder may save up for harder frames: its buffer.
    buffer: i64,
    /// Bytes the stream is behind its rate; negative while a big frame is paid back.
    owed: i64,
}

impl Filler {
    fn new(cfg: &VideoConfig) -> Option<Self> {
        let RateControl::Cbr { kbps } = cfg.rate else { return None };
        let header: &[u8] = match cfg.codec {
            VideoCodec::H264 => &[0, 0, 0, 1, 12],
            VideoCodec::Hevc => &[0, 0, 0, 1, 38 << 1, 1],
            // Muxers drop AV1 padding.
            VideoCodec::Av1
            | VideoCodec::Vp9
            | VideoCodec::Vp8
            | VideoCodec::Mpeg2
            | VideoCodec::ProRes
            | VideoCodec::Mjpeg => return None,
        };
        let buffer = kbps as i64 * buffer_ms(cfg) as i64 / 8;
        Some(Self { header, per_frame: kbps as i64 * 125 / cfg.fps.max(1) as i64, buffer, owed: 0 })
    }

    /// Appends filler to an Annex B frame when the stream is more than the
    /// encoder's buffer behind; filling less would let it overshoot later.
    fn pad(&mut self, frame: &mut Vec<u8>) {
        self.owed += self.per_frame - frame.len() as i64;
        let overhead = self.header.len() as i64 + 1;
        let excess = self.owed - self.buffer;
        if excess > overhead {
            frame.extend_from_slice(self.header);
            frame.resize(frame.len() + (excess - overhead) as usize, 0xff);
            frame.push(0x80);
            self.owed = self.buffer;
        }
    }
}

fn take_output(transform: &IMFTransform) -> Result<Option<Packet>> {
    unsafe {
        let info = transform.GetOutputStreamInfo(0)?;
        let provides = info.dwFlags
            & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0 as u32 | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0 as u32)
            != 0;
        let own = if provides {
            None
        } else {
            let sample = MFCreateSample()?;
            sample.AddBuffer(&MFCreateMemoryBuffer(info.cbSize.max(1 << 20))?)?;
            Some(sample)
        };
        let mut buffers = [MFT_OUTPUT_DATA_BUFFER {
            dwStreamID: 0,
            pSample: ManuallyDrop::new(own),
            dwStatus: 0,
            pEvents: ManuallyDrop::new(None),
        }];
        let mut status = 0;
        let result = transform.ProcessOutput(0, &mut buffers, &mut status);
        let sample = ManuallyDrop::take(&mut buffers[0].pSample);
        ManuallyDrop::drop(&mut buffers[0].pEvents);
        match result {
            Ok(()) => {}
            Err(err) if err.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                let output = transform.GetOutputAvailableType(0, 0).context("Renegotiating the encoder output")?;
                transform.SetOutputType(0, &output, 0).context("Renegotiating the encoder output")?;
                return Ok(None);
            }
            Err(err) if err.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(None),
            Err(err) => return Err(Error::Windows { context: "Reading encoded video", source: err }),
        }
        let Some(sample) = sample else { return Ok(None) };
        let pts = sample.GetSampleTime().unwrap_or(0);
        let dts = sample.GetUINT64(&MFSampleExtension_DecodeTimestamp).map(|v| v as i64).unwrap_or(pts);
        let key = sample.GetUINT32(&MFSampleExtension_CleanPoint).unwrap_or(0) != 0;
        Ok(Some(Packet { pts, dts, key, data: copy_out(&sample)? }))
    }
}

pub(crate) fn copy_out(sample: &IMFSample) -> Result<Vec<u8>> {
    unsafe {
        let buffer = sample.ConvertToContiguousBuffer()?;
        let (mut data, mut len) = (std::ptr::null_mut(), 0u32);
        buffer.Lock(&mut data, None, Some(&mut len)).context("Reading an encoded sample")?;
        let out = std::slice::from_raw_parts(data, len as usize).to_vec();
        buffer.Unlock()?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filler_keeps_a_cbr_stream_at_its_rate() {
        let cfg = VideoConfig {
            codec: VideoCodec::H264,
            width: 640,
            height: 360,
            fps: 30,
            rate: RateControl::Cbr { kbps: 12_000 },
            keyint: 30,
            tuning: Default::default(),
        };
        let mut filler = Filler::new(&cfg).unwrap();
        let mut total = 0;
        for i in 0..300 {
            // A big keyframe each second, tiny frames between.
            let mut frame = vec![0, 0, 0, 1, 0x65];
            frame.resize(if i % 30 == 0 { 200_000 } else { 300 }, 0x11);
            filler.pad(&mut frame);
            let nals: Vec<_> = crate::bitstream::nal_units(&frame).collect();
            assert!(nals.iter().skip(1).all(|nal| nal[0] == 12 && *nal.last().unwrap() == 0x80));
            total += frame.len();
        }
        // Short of the rate by at most the encoder's buffer, saved for harder frames.
        let target = 12_000 * 125 * 10;
        assert!(total <= target && total >= target - 12_000 * 125, "{total}");
    }
}
