//! The video of an encoded join on macOS and Linux: each file decoded as an
//! export decodes it, scaled on the CPU into its place in the one size and
//! black bars drawn around pictures of another shape.

use std::sync::mpsc::SyncSender;

use super::{Pipeline, VideoOut};
use crate::error::Result;
use crate::export::join::{fit, Piece};
use crate::export::Export;
use crate::mux::MuxMsg;
use crate::video_reader::VideoReader;

/// Encodes the pictures of `pieces` one after another, each piece's times
/// from its offset, into `size` at `fps`. Returns whether `progress` cancelled.
pub(in crate::export) fn video(
    export: &Export,
    pieces: &[Piece],
    size: (u32, u32),
    fps: u32,
    mux: SyncSender<MuxMsg>,
    progress: &mut dyn FnMut(f64) -> bool,
) -> Result<bool> {
    let mut encoder = VideoOut::open(export, size, (fps, export.keyint(fps as f64)), mux)?;
    let total = pieces.last().map_or(1, |p| p.offset + p.length).max(1);
    let (width, height) = (size.0 as usize, size.1 as usize);
    // Black, in limited range.
    let mut canvas = vec![16u8; width * height];
    canvas.resize(width * height * 3 / 2, 128);
    let mut last = -1;
    let mut cancelled = false;
    let result = (|| -> Result<()> {
        for piece in pieces {
            let mut video = VideoReader::open(&piece.path, export.decoder)?;
            let (luma, chroma) = canvas.split_at_mut(width * height);
            luma.fill(16);
            chroma.fill(128);
            let mut place: Option<((u32, u32, u32, u32), Pipeline)> = None;
            while let Some(frame) = video.read()? {
                if frame.time >= piece.length {
                    break;
                }
                let pts = (piece.offset + frame.time.max(0)).max(last + 1);
                last = pts;
                let (area, pipeline) = place.get_or_insert_with(|| {
                    // Pixels that aren't square count as their shape shows.
                    let (num, den) = frame.sample_aspect;
                    let mut shown = frame.width as u64;
                    if num > 0 && den > 0 {
                        shown = (shown * num as u64 + den as u64 / 2) / den as u64;
                    }
                    let area = fit((shown as u32, frame.height), size);
                    (area, Pipeline::new(None, ((false, false), 0), (area.2, area.3), None))
                });
                let picture = pipeline.frame(&frame)?;
                if (area.2, area.3) == size {
                    encoder.encode(picture, pts)?;
                } else {
                    let (x, y, w, h) = (area.0 as usize, area.1 as usize, area.2 as usize, area.3 as usize);
                    let (luma, chroma) = canvas.split_at_mut(width * height);
                    for row in 0..h {
                        luma[(y + row) * width + x..][..w].copy_from_slice(&picture[row * w..][..w]);
                    }
                    let from = &picture[w * h..];
                    for row in 0..h / 2 {
                        chroma[(y / 2 + row) * width + x..][..w].copy_from_slice(&from[row * w..][..w]);
                    }
                    encoder.encode(&canvas, pts)?;
                }
                if !progress((pts as f64 / total as f64).clamp(0.0, 1.0)) {
                    cancelled = true;
                    return Ok(());
                }
            }
        }
        Ok(())
    })();
    let finished = encoder.finish();
    result?;
    finished?;
    Ok(cancelled)
}

#[cfg(all(test, target_os = "linux", feature = "x264"))]
mod tests {
    use crate::join::tests::{remux, scratch};
    use crate::output::Container;
    use crate::video_reader::{open_demuxer, VideoReader};
    use crate::{Encoder, Join, JoinMethod, PacketRecorder, Preset, TrackKind};

    #[test]
    fn encodes_files_that_differ_into_one() {
        let dir = scratch("join-encode");
        let (first, second, silent) = (dir.join("a.mp4"), dir.join("b.mkv"), dir.join("c.mp4"));
        remux("h264_aac.flv", &first, Container::Mp4, "first");
        // HEVC with two audio tracks, and H.264 without sound.
        remux("hevc_flac_opus.flv", &second, Container::Mkv, "second");
        let mut demuxer = open_demuxer(&first).unwrap();
        let video = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).unwrap().clone();
        let builder = PacketRecorder::builder(&video, []).file(&silent).container(Container::Mp4).fps(25);
        let mut recorder = builder.start().unwrap();
        while let Some(packet) = demuxer.read().unwrap() {
            recorder.write(&packet).unwrap();
        }
        recorder.finish().unwrap();

        let target = dir.join("all.mkv");
        let stats = Join::new([&first, &second, &silent], &target)
            .encoder(Encoder::X264(Preset::Ultrafast))
            .size(96, 96)
            .run(|_| true)
            .unwrap();
        assert!(!stats.copied);
        assert_eq!((stats.width, stats.height), (96, 96));
        let mut reader = VideoReader::open(&target, crate::Decoder::Cpu).unwrap();
        let mut frames = 0;
        while let Some(frame) = reader.read().unwrap() {
            assert_eq!((frame.width, frame.height), (96, 96));
            frames += 1;
        }
        assert_eq!(frames, 150);
        let demuxer = open_demuxer(&target).unwrap();
        let audio = demuxer.tracks().iter().filter(|t| matches!(t.kind, TrackKind::Audio { .. })).count();
        assert_eq!(audio, 2);
        assert_eq!(demuxer.metadata()[0], ("title".to_string(), "first".to_string()));
        // Matching files are copied, or encoded when asked.
        let copied = Join::new([&first, &silent], dir.join("copy.mp4")).method(JoinMethod::Copy).run(|_| true);
        assert!(copied.is_err(), "the sound differs");
        let both = [&first, &first];
        assert!(Join::new(both, dir.join("copy.mp4")).run(|_| true).unwrap().copied);
        let x264 = Encoder::X264(Preset::Ultrafast);
        let encoded = Join::new(both, dir.join("enc.mp4")).method(JoinMethod::Encode).encoder(x264);
        assert!(!encoded.run(|_| true).unwrap().copied);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
