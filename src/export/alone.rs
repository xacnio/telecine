//! Exporting the sound alone, into a container that usually holds video.

use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{audio, container_for, Export, ExportStats};
use crate::clock::HNS_PER_SEC;
use crate::codec::{AudioCodec, VideoCodec};
use crate::error::{Error, Result};
use crate::media::MediaInfo;
use crate::mux::{self, MuxConfig, MuxMsg, MuxStats};
use crate::output::{Container, Outputs};

impl Export {
    /// The audio of the `(start, end)` cut, no video.
    pub(super) fn export_sound(
        self,
        info: &MediaInfo,
        (start, end): (i64, i64),
        mut progress: impl FnMut(f64) -> bool,
    ) -> Result<ExportStats> {
        let began = Instant::now();
        let container = match self.container {
            Some(container) => container,
            None => container_for(&self.target)?,
        };
        if container == Container::Ts {
            return Err(Error::Unsupported("audio alone goes into MP4, MOV, Matroska or WebM".into()));
        }
        let length = self.output_length((start, end));
        // Times count from the video's first frame when there is video, as
        // they would with it.
        let origin = audio::video_origin(&self.source).unwrap_or(0);
        let names = info.audio.iter().map(|a| a.name.clone()).collect::<Vec<_>>();
        let planned = self.planned_audio(&names, origin, (start, end), length)?;
        if planned.is_empty() {
            return Err(Error::Unsupported("the source has no audio".into()));
        }
        let settings = self.audio_settings();
        // Any video codec the container carries, for its check of the audio.
        let video = if container == Container::WebM { VideoCodec::Vp9 } else { VideoCodec::H264 };
        container.check(video, Some(self.audio_codec))?;
        if planned.iter().any(|p| matches!(&p.inputs[..], [i] if i.retimed && settings.copies(&i.track))) {
            container.check(video, Some(AudioCodec::Aac))?;
        }
        let mut tracks = audio::Tracks::open(planned, &settings, length)?;

        let outputs = Outputs::new(Some(self.target.clone()), container, None, None)?;
        let outputs = outputs.with_metadata(self.file_metadata()).with_side(&self.side(start, end));
        let outputs = Arc::new(Mutex::new(outputs));
        let stats = Arc::new(MuxStats::default());
        let (mux_tx, mux_rx) = mpsc::sync_channel::<MuxMsg>(256);
        let writer = {
            let (outputs, stats) = (outputs.clone(), stats.clone());
            let audio = tracks.described.clone();
            let (width, height, fps, video_config) = (0, 0, 30, Vec::new());
            let cfg = MuxConfig { codec: video, kbps: 0, width, height, fps, video_config, audio, trim: 0 };
            std::thread::Builder::new()
                .name("telecine export writer".into())
                .spawn(move || mux::run_audio(cfg, mux_rx, &outputs, &stats))
                .map_err(Error::Io)?
        };
        // The tracks' packets pass through here, for the progress.
        let (relay_tx, relay_rx) = mpsc::sync_channel::<MuxMsg>(256);
        tracks.start(&relay_tx);
        drop(relay_tx);
        let mut cancelled = false;
        let mut reached = 0i64;
        loop {
            match relay_rx.recv_timeout(Duration::from_millis(200)) {
                Ok(msg) => {
                    if let MuxMsg::Audio(_, packet) | MuxMsg::AudioSized(_, packet, ..) = &msg {
                        reached = reached.max(packet.pts);
                    }
                    if mux_tx.send(msg).is_err() {
                        break;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
            if !progress((reached as f64 / length.max(1) as f64).clamp(0.0, 1.0)) {
                cancelled = true;
                break;
            }
        }
        // Tracks still running stop when they next send.
        drop(relay_rx);
        drop(mux_tx);
        let audio_result = tracks.join();
        let written = writer.join().map_err(|_| Error::Stopped("the file writer"))?;
        if cancelled {
            return Err(Error::Stopped("the export (cancelled)"));
        }
        audio_result?;
        written?;
        progress(1.0);
        Ok(ExportStats {
            frames: 0,
            duration: Duration::from_nanos(length as u64 * 100),
            bytes: stats.bytes.load(Ordering::Relaxed),
            width: 0,
            height: 0,
            speed: length as f64 / HNS_PER_SEC as f64 / began.elapsed().as_secs_f64().max(1e-6),
        })
    }
}
