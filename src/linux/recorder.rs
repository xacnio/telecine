//! The Linux recording thread: X11 grabs or portal frames, paced, converted
//! to NV12 and encoded on a thread of their own, on the GPU through VA-API or
//! on the CPU by x264, x265, SVT-AV1 or the crate's VP8 and VP9 encoders.

use crate::error::{Error, Result};
use crate::session::{GpuPriority, Info, RecorderBuilder, Running};

pub(crate) use encoding::run;

/// Raises the calling thread as far as `wanted` and the system allow, and
/// returns what took effect.
pub(crate) fn raise_thread(wanted: GpuPriority) -> GpuPriority {
    let realtime = || {
        let param = libc::sched_param { sched_priority: 10 };
        // SAFETY: Changes only this thread's scheduling.
        unsafe { libc::pthread_setschedparam(libc::pthread_self(), libc::SCHED_RR, &param) == 0 }
    };
    // SAFETY: As above; on Linux a thread id names one thread here.
    let nice = || unsafe { libc::setpriority(libc::PRIO_PROCESS, libc::gettid() as libc::id_t, -10) == 0 };
    match wanted {
        GpuPriority::Normal => GpuPriority::Normal,
        GpuPriority::Realtime if realtime() => GpuPriority::Realtime,
        _ if nice() => GpuPriority::High,
        _ => GpuPriority::Normal,
    }
}

mod encoding {
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
    use std::time::Duration;

    use super::super::capture::{Screen, WindowOptions};
    use super::super::convert::{draw_pointer, to_nv12, Nv12};
    use super::super::sound::open_audio;
    use super::super::encoder::{EncoderSettings, VideoEncoder};
    use super::*;
    use crate::clock::{now_hns, HNS_PER_SEC};
    use crate::image::Picture;
    use crate::mux::{MuxMsg, Packet};
    use crate::session;

    /// VA-API when asked and a GPU encodes the codec, else the CPU.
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
            #[cfg(not(any(feature = "x264", feature = "x265", feature = "svt-av1")))]
            preset: Default::default(),
        })
    }

    pub(crate) fn run(cfg: RecorderBuilder, running: Running, ready: SyncSender<Result<Info>>) -> Result<()> {
        let setup = (|| {
            let window =
                WindowOptions { client_area: cfg.client_area, secondary: cfg.secondary_windows.unwrap_or(false) };
            let screen = Screen::open(cfg.source, cfg.area, cfg.cursor, cfg.portal_token.as_deref(), window)?;
            let (width, height) = cfg.size.unwrap_or_else(|| session::fit(screen.size(), cfg.max_height));
            let (codec, encoder_name) = open_encoder(&cfg, width, height)?;

            let audio = session::Audio::open(&cfg, &running.levels, |source| open_audio(source, cfg.audio_rate, &running.stop))?;
            let (mux_tx, mux_rx) = mpsc::sync_channel::<MuxMsg>(cfg.fps as usize * 2 + 256);
            let info = Info {
                encoder: encoder_name,
                width,
                height,
                gpu_priority: GpuPriority::Normal,
                portal_token: screen.token(),
            };
            let started = session::begin(&cfg, (width, height), audio, (&mux_tx, mux_rx), &running)?;
            // A few frames of slack; beyond that the pacer drops.
            let (frames_tx, frames_rx) = mpsc::sync_channel::<(Nv12, i64)>(3);
            let wanted = cfg.gpu_priority;
            let (spare_tx, spare_rx) = mpsc::channel::<Nv12>();
            let encoder = std::thread::Builder::new()
                .name("telecine encoder".into())
                .spawn(move || {
                    // Not a CPU encoder, whose threads would follow and crowd out a game.
                    if matches!(codec, VideoEncoder::Va(_)) {
                        raise_thread(wanted.min(GpuPriority::High));
                    }
                    encode(codec, frames_rx, spare_tx, mux_tx)
                })
                .map_err(Error::Io)?;
            Ok((screen, (width, height), started, encoder, frames_tx, spare_rx, info))
        })();
        let (mut screen, size, started, encoder, frames_tx, spare_rx, mut info) = match setup {
            Ok(parts) => parts,
            Err(err) => {
                running.stop.store(true, Ordering::Release);
                let _ = ready.send(Err(err));
                return Ok(());
            }
        };
        // After the other threads started, which would inherit it.
        info.gpu_priority = raise_thread(cfg.gpu_priority);
        let _ = ready.send(Ok(info));

        let paced = pace(&cfg, &mut screen, size, started.start, &running, frames_tx, spare_rx);
        running.stop.store(true, Ordering::Release);
        let encoded = encoder.join().map_err(|_| Error::Stopped("the encoder"))?;
        let rest = started.finish(&running);
        paced?;
        encoded?;
        rest
    }

    /// A BGRX grab as a picture.
    fn picture_of(pixels: &[u8], (width, height): (usize, usize)) -> Option<Picture> {
        let pixels: Vec<u8> = pixels.as_chunks::<4>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect();
        (pixels.len() == width * height * 4).then_some(Picture { width: width as u32, height: height as u32, pixels })
    }

    /// Grabs, converts and queues a frame `fps` times a second until stopped,
    /// doing what the recorder asks on the way.
    fn pace(
        cfg: &RecorderBuilder,
        screen: &mut Screen,
        (width, height): (u32, u32),
        start: i64,
        running: &Running,
        frames: SyncSender<(Nv12, i64)>,
        spare: Receiver<Nv12>,
    ) -> Result<()> {
        let (stop, pauses, counters, live) = (&running.stop, &running.pauses, &running.counters, &running.live);
        let period = HNS_PER_SEC / cfg.fps as i64;
        // The last grab, with the pointer, and its size.
        let mut picture = Vec::new();
        let mut grabbed = (0, 0);
        let mut cover: Option<Nv12> = None;
        let mut cover_version = 0;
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

            if let Some((x, y)) = live.moved.lock().unwrap().take() {
                screen.move_to(x, y);
            }
            if let Some(tx) = live.restart.lock().unwrap().take() {
                let _ = tx.send(screen.restart());
            }
            if let Some(changed) = live.cover_since(&mut cover_version) {
                cover = changed.map(|p| {
                    let mut frame = Nv12::new(width, height);
                    to_nv12(&p.pixels, (p.width as usize, p.height as usize), &mut frame);
                    frame
                });
            }
            let at = pauses.unpaused(due);
            // A cover or a frozen frame needs no capture, but a snapshot does.
            let held = cover.is_some() || (live.frozen.load(Ordering::Relaxed) && !picture.is_empty());
            let fresh = at.is_some() && !held;
            if fresh || live.wants_snapshot() {
                let size = screen.size();
                let size = (size.0 as usize, size.1 as usize);
                let pointer = screen.pointer();
                let (pixels, origin) = screen.grab()?;
                counters.captured.fetch_add(1, Ordering::Relaxed);
                if fresh {
                    picture.clear();
                    picture.extend_from_slice(pixels);
                    grabbed = size;
                    if let Some(pointer) = pointer {
                        draw_pointer(&mut picture, grabbed, origin, &pointer);
                    }
                    live.answer_snapshots(|| picture_of(&picture, grabbed));
                } else {
                    live.answer_snapshots(|| picture_of(pixels, size));
                }
            }
            let Some(at) = at else { continue };
            let pts = at - start;
            if pts <= last || (cover.is_none() && picture.is_empty()) {
                continue;
            }

            let mut frame = spare.try_recv().unwrap_or_else(|_| Nv12::new(width, height));
            match &cover {
                Some(cover) => frame.data.copy_from_slice(&cover.data),
                None => to_nv12(&picture, grabbed, &mut frame),
            }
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

#[cfg(test)]
mod priority {
    use super::*;

    /// What took effect is what the thread runs with.
    #[test]
    fn raises_the_thread_as_far_as_allowed() {
        std::thread::spawn(|| {
            let got = raise_thread(GpuPriority::High);
            // SAFETY: Plain queries on this thread.
            let nice = unsafe { libc::getpriority(libc::PRIO_PROCESS, libc::gettid() as libc::id_t) };
            eprintln!("{got:?} at nice {nice}");
            assert_eq!(got == GpuPriority::High, nice == -10);
            let got = raise_thread(GpuPriority::Realtime);
            let policy = unsafe { libc::sched_getscheduler(0) };
            assert_eq!(got == GpuPriority::Realtime, policy == libc::SCHED_RR, "{got:?}");
            assert_eq!(raise_thread(GpuPriority::Normal), GpuPriority::Normal);
        })
        .join()
        .unwrap();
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

    /// Records the X screen with each codec on the GPU's encoder: the file
    /// keeps the codec and size, about the frames asked for, a key frame
    /// first and the times in order.
    #[test]
    #[ignore = "needs an X display and a VA-API GPU"]
    fn records_with_the_gpu() {
        for codec in [crate::VideoCodec::H264, crate::VideoCodec::Av1, crate::VideoCodec::Hevc] {
            let path = std::env::temp_dir().join(format!("telecine-gpu-{}.mp4", std::process::id()));
            let builder = Recorder::builder(&path).container(Container::Mp4).codec(codec).fps(30).bitrate_kbps(2000);
            let recorder = builder.system_audio(false).microphone(false).start().unwrap();
            let info = recorder.info().clone();
            std::thread::sleep(Duration::from_secs(2));
            recorder.stop().unwrap();
            let mut demuxer = Demuxer::open(std::fs::File::open(&path).unwrap()).unwrap();
            let kind = demuxer.tracks()[0].kind.clone();
            let mut packets = Vec::new();
            while let Some(packet) = demuxer.read().unwrap() {
                packets.push((packet.pts, packet.keyframe));
            }
            std::fs::remove_file(&path).unwrap();
            eprintln!("{codec:?}: {}, {} frames", info.encoder, packets.len());
            assert!(info.encoder.starts_with("VA-API"), "{}", info.encoder);
            assert_eq!(kind, TrackKind::Video { codec, width: info.width, height: info.height });
            assert!((50..=70).contains(&packets.len()), "{codec:?}: {} frames", packets.len());
            assert!(packets[0].1 && packets.windows(2).all(|p| p[0].0 < p[1].0), "{codec:?}");
        }
    }

    /// A window recorded with and without its frame, at the priority asked.
    #[test]
    #[ignore = "needs an X display"]
    fn records_a_window() {
        use x11rb::connection::Connection;
        use x11rb::protocol::xproto::{ConnectionExt, CreateWindowAux, WindowClass};

        let conn = crate::linux::capture::tests::connect();
        let root = conn.setup().roots[0].root;
        let id = conn.generate_id().unwrap();
        let aux = CreateWindowAux::new().background_pixel(0x00ff00);
        conn.create_window(0, id, root, 40, 40, 320, 240, 0, WindowClass::INPUT_OUTPUT, 0, &aux).unwrap();
        conn.map_window(id).unwrap();
        conn.flush().unwrap();
        std::thread::sleep(Duration::from_millis(700));

        let path = std::env::temp_dir().join(format!("telecine-window-{}.mkv", std::process::id()));
        for (client_area, priority) in [(true, crate::GpuPriority::High), (false, crate::GpuPriority::Normal)] {
            let recorder = Recorder::builder(&path)
                .container(Container::Mkv)
                .source(crate::Source::Window(id))
                .client_area(client_area)
                .gpu_priority(priority)
                .cursor(false)
                .fps(30)
                .system_audio(false)
                .start()
                .unwrap();
            std::thread::sleep(Duration::from_secs(1));
            let info = recorder.info().clone();
            let shot = recorder.snapshot(1000).unwrap();
            let stats = recorder.stop().unwrap();
            eprintln!("{info:?} {stats:?}");
            if client_area {
                assert_eq!((info.width, info.height), (320, 240));
                assert_eq!(colour(&shot), 1);
            } else {
                assert!(info.width >= 320 && info.height >= 240);
                assert_eq!(info.gpu_priority, crate::GpuPriority::Normal);
            }
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// The colour the middle of `picture` is closest to: 0 blue, 1 green, 2 red.
    fn colour(picture: &crate::Picture) -> usize {
        let at = ((picture.height / 2 * picture.width + picture.width / 2) * 4) as usize;
        let pixel = &picture.pixels[at..at + 3];
        (0..3).max_by_key(|&c| pixel[c]).unwrap()
    }

    /// Moves the area, covers, freezes and restarts while recording an X
    /// screen painted green on the left and blue on the right.
    #[test]
    #[ignore = "needs an X display"]
    fn follows_the_live_controls() {
        use x11rb::connection::Connection;
        use x11rb::protocol::xproto::{ConnectionExt, CreateGCAux, Rectangle};

        let (conn, screen) = x11rb::connect(None).unwrap();
        let root = conn.setup().roots[screen].root;
        let gc = conn.generate_id().unwrap();
        conn.create_gc(gc, root, &CreateGCAux::new()).unwrap();
        for (x, colour) in [(0, 0x00ff00), (320, 0x0000ff)] {
            conn.change_gc(gc, &x11rb::protocol::xproto::ChangeGCAux::new().foreground(colour)).unwrap();
            conn.poly_fill_rectangle(root, gc, &[Rectangle { x, y: 0, width: 320, height: 480 }]).unwrap();
        }
        conn.flush().unwrap();

        let path = std::env::temp_dir().join(format!("telecine-live-{}.mkv", std::process::id()));
        let recorder = Recorder::builder(&path)
            .container(Container::Mkv)
            .area(0, 0, 160, 120)
            .cursor(false)
            .fps(30)
            .bitrate_kbps(2000)
            .system_audio(false)
            .start()
            .unwrap();
        let step = || std::thread::sleep(Duration::from_secs(1));
        step();
        assert_eq!(colour(&recorder.snapshot(1000).unwrap()), 1);
        recorder.move_area(1000, 1000);
        step();
        let shot = recorder.snapshot(1000).unwrap();
        assert_eq!((shot.width, shot.height, colour(&shot)), (160, 120, 0));
        let red = crate::Picture { width: 4, height: 4, pixels: [0, 0, 255, 255].repeat(16) };
        recorder.set_cover(Some(red));
        step();
        assert_eq!(colour(&recorder.snapshot(1000).unwrap()), 2);
        recorder.set_cover(None);
        recorder.set_frozen(true);
        recorder.move_area(0, 0);
        step();
        // Frozen on blue, while the capture sees green.
        assert_eq!(colour(&recorder.snapshot(1000).unwrap()), 1);
        recorder.set_frozen(false);
        recorder.restart_capture().unwrap();
        step();
        assert_eq!(colour(&recorder.snapshot(1000).unwrap()), 1);
        recorder.stop().unwrap();

        let picture = std::env::temp_dir().join(format!("telecine-live-{}.png", std::process::id()));
        let seen: Vec<usize> = (0..5)
            .map(|second| {
                crate::media::thumbnail(&path, Duration::from_millis(second * 1000 + 500), 160, &picture).unwrap();
                colour(&crate::Picture::open(&picture).unwrap())
            })
            .collect();
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(&picture).unwrap();
        assert_eq!(seen, [1, 0, 2, 0, 1]);
    }
}
