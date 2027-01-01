//! The macOS recording thread: ScreenCaptureKit frames, paced into
//! VideoToolbox. The capture service scales frames to the output size, so
//! pixels stay on the GPU.

use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, SyncSender};
use std::sync::Arc;
use std::time::Duration;

use super::capture::{Capture, Options, Shared, Target};
use super::ffi::{self, Cf};
use super::video::{VideoEncoder, VideoSettings};
use crate::clock::{now_hns, HNS_PER_SEC};
use crate::error::{Error, Result};
use crate::frame::{to_nv12, Nv12};
use crate::image::Picture;
use crate::mux::MuxMsg;
use crate::session::{self, Info, RecorderBuilder, Running};

pub(crate) fn run(cfg: RecorderBuilder, running: Running, ready: SyncSender<Result<Info>>) -> Result<()> {
    let setup = (|| {
        let target = Target::find(cfg.source)?;
        let source_size = cfg.area.map_or(target.size, |a| (a.2, a.3));
        let (width, height) = cfg.size.unwrap_or_else(|| session::fit(source_size, cfg.max_height));

        let shared = Arc::new(Shared::new());
        let audio = session::Audio::open(&cfg, &running.levels, |source| {
            super::audio::open_audio(source, cfg.audio_rate, cfg.exclude_own_audio)
        })?;

        // About two seconds of packets; the writer only stalls on a stalled disk.
        let (mux_tx, mux_rx) = mpsc::sync_channel::<MuxMsg>(cfg.fps as usize * 2 + 256);
        let settings =
            VideoSettings { codec: cfg.codec, width, height, fps: cfg.fps, rate: cfg.rate, keyframe_secs: cfg.keyframe_secs, nv12: false };
        let encoder = VideoEncoder::new(&settings, mux_tx.clone())?;
        let options = Options {
            size: (width, height),
            fps: cfg.fps,
            cursor: cfg.cursor,
            area: cfg.area,
            system_audio: false,
            microphone: false,
            exclude_own_audio: false,
            audio_rate: cfg.audio_rate,
        };
        let capture = Capture::start(&target, &options, shared)?;
        // Start the clock on a live capture.
        let until = std::time::Instant::now() + Duration::from_secs(2);
        while capture.shared.arrived.load(Ordering::Acquire) == 0 && std::time::Instant::now() < until {
            std::thread::sleep(Duration::from_millis(2));
        }
        let info = Info { encoder: encoder.name().to_string(), width, height };
        let started = match session::begin(&cfg, (width, height), audio, (&mux_tx, mux_rx), &running) {
            Ok(started) => started,
            Err(err) => {
                capture.stop();
                return Err(err);
            }
        };
        Ok((capture, options, encoder, started, info))
    })();

    let (mut capture, options, encoder, started, info) = match setup {
        Ok(parts) => parts,
        Err(err) => {
            let _ = ready.send(Err(err));
            return Ok(());
        }
    };
    let size = (info.width, info.height);
    let _ = ready.send(Ok(info));

    let paced = pace(&cfg, (&mut capture, &options), &encoder, size, started.start, &running);
    running.stop.store(true, Ordering::Release);
    capture.stop();
    let counters = &running.counters;
    counters.captured.store(capture.shared.arrived.load(Ordering::Relaxed), Ordering::Relaxed);
    counters.dropped.fetch_add(encoder.dropped(), Ordering::Relaxed);
    let finished = encoder.finish();
    let rest = started.finish(&running);
    paced?;
    finished?;
    rest
}

/// Opens the capture again, the area where it is now.
fn restart(cfg: &RecorderBuilder, capture: &mut Capture, options: &Options) -> Result<()> {
    let target = Target::find(cfg.source)?;
    let options = Options { area: capture.area(), ..options.clone() };
    let fresh = Capture::start(&target, &options, capture.shared.clone())?;
    capture.stop();
    *capture = fresh;
    Ok(())
}

/// A captured NV12 frame as a picture.
fn picture_of(image: &Cf) -> Option<Picture> {
    // SAFETY: The buffer is locked for reading while its planes are read,
    // each within the rows and bytes per row it reports.
    unsafe {
        let buffer = image.0;
        let full = match ffi::CVPixelBufferGetPixelFormatType(buffer) {
            ffi::kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange => false,
            ffi::kCVPixelFormatType_420YpCbCr8BiPlanarFullRange => true,
            _ => return None,
        };
        if ffi::CVPixelBufferGetPlaneCount(buffer) != 2 || ffi::CVPixelBufferLockBaseAddress(buffer, READ_ONLY) != 0 {
            return None;
        }
        let (width, height) = (ffi::CVPixelBufferGetWidth(buffer), ffi::CVPixelBufferGetHeight(buffer));
        let (stride, rows) = (width.next_multiple_of(2), height.next_multiple_of(2));
        let mut nv12 = vec![0u8; stride * rows * 3 / 2];
        let (luma, chroma) = nv12.split_at_mut(stride * rows);
        for (plane, out, count) in [(0, luma, height), (1, chroma, rows / 2)] {
            let base = ffi::CVPixelBufferGetBaseAddressOfPlane(buffer, plane).cast::<u8>();
            let pitch = ffi::CVPixelBufferGetBytesPerRowOfPlane(buffer, plane);
            if base.is_null() {
                continue;
            }
            for row in 0..count.min(ffi::CVPixelBufferGetHeightOfPlane(buffer, plane)) {
                std::ptr::copy_nonoverlapping(base.add(row * pitch), out[row * stride..].as_mut_ptr(), stride.min(pitch));
            }
        }
        ffi::CVPixelBufferUnlockBaseAddress(buffer, READ_ONLY);
        let mut pixels = Vec::new();
        crate::frame::nv12_to_bgra(&nv12, stride, (width, height), 1, full, &mut pixels);
        Some(Picture { width: width as u32, height: height as u32, pixels })
    }
}

/// `kCVPixelBufferLock_ReadOnly`.
const READ_ONLY: u64 = 1;

/// Hands the newest frame to the encoder `fps` times a second until stopped,
/// doing what the recorder asks on the way.
fn pace(
    cfg: &RecorderBuilder,
    (capture, options): (&mut Capture, &Options),
    encoder: &VideoEncoder,
    (width, height): (u32, u32),
    start: i64,
    running: &Running,
) -> Result<()> {
    let (stop, pauses, counters, live) = (&running.stop, &running.pauses, &running.counters, &running.live);
    let period = HNS_PER_SEC / cfg.fps as i64;
    let mut tick = 0i64;
    let mut shown = 0u64;
    let mut was_paused = false;
    let mut cover: Option<Vec<u8>> = None;
    let mut cover_version = 0;
    // The frame kept while frozen.
    let mut held: Option<(Cf, u64)> = None;
    while !stop.load(Ordering::Acquire) {
        if let Some(message) = capture.shared.failed.lock().unwrap().clone() {
            return Err(Error::Os { context: "Capturing", message });
        }
        let due = start + tick * period;
        let now = now_hns();
        if due > now {
            std::thread::sleep(Duration::from_nanos(((due - now) * 100) as u64));
        }
        // Behind by more than a frame: skip to the present.
        let late = (now_hns() - due) / period;
        if late > 0 {
            counters.dropped.fetch_add(late as u64, Ordering::Relaxed);
            tick += late;
        }
        let due = start + tick * period;
        tick += 1;

        if let Some((x, y)) = live.moved.lock().unwrap().take() {
            let _ = capture.move_to(x, y);
        }
        if let Some(tx) = live.restart.lock().unwrap().take() {
            let _ = tx.send(restart(cfg, capture, options));
        }
        if let Some(changed) = live.cover_since(&mut cover_version) {
            cover = changed.map(|p| {
                let mut frame = Nv12::new(width, height);
                to_nv12(&p.pixels, (p.width as usize, p.height as usize), &mut frame);
                frame.data
            });
        }
        let latest = capture.shared.latest.lock().unwrap().clone();
        live.answer_snapshots(|| latest.as_ref().and_then(|(image, _)| picture_of(image)));
        let Some(at) = pauses.unpaused(due) else {
            was_paused = true;
            continue;
        };
        if let Some(cover) = &cover {
            encoder.encode_nv12(cover, width as usize, (width, height), at - start)?;
            counters.encoded.fetch_add(1, Ordering::Relaxed);
            continue;
        }
        let Some(latest) = latest else { continue };
        let (image, generation) = if live.frozen.load(Ordering::Relaxed) {
            held.get_or_insert(latest).clone()
        } else {
            held = None;
            latest
        };
        if generation == shown {
            counters.repeated.fetch_add(1, Ordering::Relaxed);
        }
        shown = generation;
        // A keyframe after a pause, so the cut is clean.
        encoder.encode(&image, at - start, std::mem::take(&mut was_paused))?;
        counters.encoded.fetch_add(1, Ordering::Relaxed);
    }
    Ok(())
}
