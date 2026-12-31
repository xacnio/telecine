//! The Linux recording thread: X11 grabs or portal frames, paced, converted
//! to NV12 and encoded on a thread of their own, on the GPU through VA-API or
//! on the CPU by x264, x265 or SVT-AV1.

use crate::error::{Error, Result};
use crate::session::{Info, RecorderBuilder, Running};

pub(crate) use encoding::run;

mod encoding {
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
    use std::time::Duration;

    use super::super::capture::Screen;
    use super::super::convert::{draw_pointer, to_nv12, Nv12};
    use super::super::sound::Input;
    use super::super::encoder::{EncoderSettings, VideoEncoder};
    use super::*;
    use crate::clock::{now_hns, HNS_PER_SEC};
    use crate::mux::{MuxMsg, Packet};
    use crate::session::{self, AudioSource};
    use crate::sound_encode::SoundEncoder;

    /// VA-API for H.264 when asked and a GPU takes it, else the CPU.
    /// Returns the encoder and its name.
    fn open_encoder(cfg: &RecorderBuilder, width: u32, height: u32) -> Result<(VideoEncoder, String)> {
        VideoEncoder::open(&EncoderSettings {
            codec: cfg.codec,
            width,
            height,
            fps: cfg.fps,
            keyint: cfg.fps * cfg.keyframe_secs,
            rate: (cfg.rate, 0),
            gpu: cfg.gpu_encoding,
            #[cfg(any(feature = "x264", feature = "x265", feature = "svt-av1"))]
            preset: cfg.preset,
        })
    }

    pub(crate) fn run(cfg: RecorderBuilder, running: Running, ready: SyncSender<Result<Info>>) -> Result<()> {
        let setup = (|| {
            let screen = Screen::open(cfg.source, cfg.area, cfg.cursor, cfg.portal_token.as_deref())?;
            let (width, height) = cfg.size.unwrap_or_else(|| session::fit(screen.size(), cfg.max_height));
            let (codec, encoder_name) = open_encoder(&cfg, width, height)?;

            let sources = audio(&cfg, &running)?;
            let (mux_tx, mux_rx) = mpsc::sync_channel::<MuxMsg>(cfg.fps as usize * 2 + 256);
            let info = Info { encoder: encoder_name, width, height, portal_token: screen.token() };
            let started = session::begin(&cfg, (width, height), sources, (&mux_tx, mux_rx), &running)?;
            // A few frames of slack; beyond that the pacer drops.
            let (frames_tx, frames_rx) = mpsc::sync_channel::<(Nv12, i64)>(3);
            let (spare_tx, spare_rx) = mpsc::channel::<Nv12>();
            let encoder = std::thread::Builder::new()
                .name("telecine encoder".into())
                .spawn(move || encode(codec, frames_rx, spare_tx, mux_tx))
                .map_err(Error::Io)?;
            Ok((screen, (width, height), started, encoder, frames_tx, spare_rx, info))
        })();
        let (mut screen, size, started, encoder, frames_tx, spare_rx, info) = match setup {
            Ok(parts) => parts,
            Err(err) => {
                running.stop.store(true, Ordering::Release);
                let _ = ready.send(Err(err));
                return Ok(());
            }
        };
        let _ = ready.send(Ok(info));

        let paced = pace(&cfg, &mut screen, size, started.start, &running, frames_tx, spare_rx);
        running.stop.store(true, Ordering::Release);
        let encoded = encoder.join().map_err(|_| Error::Stopped("the encoder"))?;
        let rest = started.finish(&running);
        paced?;
        encoded?;
        rest
    }

    /// One track per sound input, system sound first.
    fn audio(cfg: &RecorderBuilder, running: &Running) -> Result<Vec<AudioSource<SoundEncoder>>> {
        let mut sources = Vec::new();
        for (on, name, device) in [(cfg.system_audio, "System", Some(c"@DEFAULT_MONITOR@")), (cfg.microphone, "Microphone", None)] {
            if on {
                let input = Input::open(device, cfg.audio_rate)?;
                let encoder = SoundEncoder::new(cfg.audio_codec, cfg.audio_rate, 2, cfg.audio_bitrate_kbps)?;
                let (tx, rx) = mpsc::channel();
                input.spawn(tx, running.stop.clone())?;
                sources.push(AudioSource { track: encoder.track(name), encoder, rx });
            }
        }
        Ok(sources)
    }

    /// Grabs, converts and queues a frame `fps` times a second until stopped.
    fn pace(
        cfg: &RecorderBuilder,
        screen: &mut Screen,
        (width, height): (u32, u32),
        start: i64,
        running: &Running,
        frames: SyncSender<(Nv12, i64)>,
        spare: Receiver<Nv12>,
    ) -> Result<()> {
        let (stop, pauses, counters) = (&running.stop, &running.pauses, &running.counters);
        let period = HNS_PER_SEC / cfg.fps as i64;
        let grabbed = screen.size();
        let grabbed = (grabbed.0 as usize, grabbed.1 as usize);
        let mut picture = Vec::new();
        let mut tick = 0i64;
        let mut last = i64::MIN;
        while !stop.load(Ordering::Acquire) {
            let due = start + tick * period;
            let now = now_hns();
            if due > now {
                std::thread::sleep(Duration::from_nanos(((due - now) * 100) as u64));
            }
            let late = (now_hns() - due) / period;
            if late > 0 {
                counters.dropped.fetch_add(late as u64, Ordering::Relaxed);
                tick += late;
            }
            let due = start + tick * period;
            tick += 1;
            let Some(at) = pauses.unpaused(due) else { continue };
            let pts = at - start;
            if pts <= last {
                continue;
            }

            let (pixels, origin) = screen.grab()?;
            counters.captured.fetch_add(1, Ordering::Relaxed);
            picture.clear();
            picture.extend_from_slice(pixels);
            if let Some(pointer) = screen.pointer() {
                draw_pointer(&mut picture, grabbed, origin, &pointer);
            }
            let mut frame = spare.try_recv().unwrap_or_else(|_| Nv12::new(width, height));
            to_nv12(&picture, grabbed, &mut frame);
            match frames.try_send((frame, pts)) {
                Ok(()) => {
                    counters.encoded.fetch_add(1, Ordering::Relaxed);
                    last = pts;
                }
                Err(TrySendError::Full(_)) => {
                    counters.dropped.fetch_add(1, Ordering::Relaxed);
                }
                Err(TrySendError::Disconnected(_)) => return Err(Error::Stopped("the encoder")),
            }
        }
        Ok(())
    }

    /// Encodes queued frames, hands the buffers back, and drains at the end.
    fn encode(
        mut codec: VideoEncoder,
        frames: Receiver<(Nv12, i64)>,
        spare: mpsc::Sender<Nv12>,
        mux: SyncSender<MuxMsg>,
    ) -> Result<()> {
        let send = |packets: &mut Vec<Packet>| -> Result<()> {
            for packet in packets.drain(..) {
                mux.send(MuxMsg::Video(packet)).map_err(|_| Error::Stopped("the file writer"))?;
            }
            Ok(())
        };
        let mut packets = Vec::new();
        for (frame, pts) in frames {
            let (y, uv) = frame.planes();
            // SAFETY: Both planes belong to `frame`, alive for the call.
            unsafe { codec.encode(y.as_ptr(), frame.width, uv.as_ptr(), frame.width, pts, &mut packets) }?;
            send(&mut packets)?;
            let _ = spare.send(frame);
        }
        while let Some(packet) = codec.drain()? {
            packets.push(packet);
        }
        send(&mut packets)?;
        let _ = mux.send(MuxMsg::VideoEnd);
        Ok(())
    }
}

#[cfg(all(test, feature = "x264"))]
mod tests {
    use std::time::Duration;

    use crate::{Container, Demuxer, Recorder, TrackKind};

    /// Records the X screen, as CI runs it under Xvfb.
    #[test]
    #[ignore = "needs an X display"]
    fn records_the_x_screen() {
        let path = std::env::temp_dir().join(format!("telecine-x11-{}.mp4", std::process::id()));
        let recorder = Recorder::builder(&path)
            .container(Container::Mp4)
            .fps(30)
            .bitrate_kbps(2000)
            .system_audio(false)
            .microphone(false)
            .start()
            .unwrap();
        std::thread::sleep(Duration::from_secs(2));
        let stats = recorder.stop().unwrap();
        eprintln!("{stats:?}");
        let mut demuxer = Demuxer::open(std::fs::File::open(&path).unwrap()).unwrap();
        assert!(matches!(demuxer.tracks()[0].kind, TrackKind::Video { .. }));
        let mut frames = 0;
        while demuxer.read().unwrap().is_some() {
            frames += 1;
        }
        std::fs::remove_file(&path).unwrap();
        assert!((50..=70).contains(&frames), "{frames} frames");
    }
}
