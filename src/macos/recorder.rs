//! The macOS recording thread: ScreenCaptureKit frames, paced into
//! VideoToolbox. The capture service scales frames to the output size, so
//! pixels stay on the GPU.

use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, SyncSender};
use std::sync::Arc;
use std::time::Duration;

use super::capture::{Capture, Options, Shared, Target};
use super::video::{VideoEncoder, VideoSettings};
use crate::clock::{now_hns, HNS_PER_SEC};
use crate::error::{Error, Result};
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
        Ok((capture, encoder, started, info))
    })();

    let (capture, encoder, started, info) = match setup {
        Ok(parts) => parts,
        Err(err) => {
            let _ = ready.send(Err(err));
            return Ok(());
        }
    };
    let _ = ready.send(Ok(info));

    let paced = pace(cfg.fps, &capture.shared, &encoder, started.start, &running);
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

/// Hands the newest frame to the encoder `fps` times a second until stopped.
fn pace(fps: u32, shared: &Shared, encoder: &VideoEncoder, start: i64, running: &Running) -> Result<()> {
    let (stop, pauses, counters) = (&running.stop, &running.pauses, &running.counters);
    let period = HNS_PER_SEC / fps as i64;
    let mut tick = 0i64;
    let mut shown = 0u64;
    let mut was_paused = false;
    while !stop.load(Ordering::Acquire) {
        if let Some(message) = shared.failed.lock().unwrap().clone() {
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
        let Some(at) = pauses.unpaused(due) else {
            was_paused = true;
            continue;
        };
        let Some((image, generation)) = shared.latest.lock().unwrap().clone() else { continue };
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
