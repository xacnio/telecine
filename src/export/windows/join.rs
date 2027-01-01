//! The video of an encoded join on Windows: each file decoded as an export
//! decodes it and scaled by the video processor into the one size, black
//! bars around pictures of another shape.

use std::sync::mpsc::SyncSender;

use super::{acquire, convert_frame, Uploaded, Video};
use crate::convert::{Converter, ToneMap};
use crate::encode::video::VideoConfig;
use crate::encode::ActiveEncoder;
use crate::error::Result;
use crate::export::join::Piece;
use crate::export::Export;
use crate::gpu::Gpu;
use crate::mux::MuxMsg;
use crate::FrameReader;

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
    let gpu = Gpu::new()?;
    let (width, height) = size;
    let (codec, rate, tuning) = (export.codec, export.rate, export.tuning);
    let keyint = export.keyint(fps as f64);
    let config = VideoConfig { codec, width, height, fps, rate, keyint, tuning };
    let encoder = ActiveEncoder::new(&gpu, export.encoder, &config, mux)?;
    let mut converter = Converter::new(&gpu, size, fps, encoder.textures().to_vec())?;
    let total = pieces.last().map_or(1, |p| p.offset + p.length).max(1);
    let mut readback = FrameReader::new();
    let mut tone_map: Option<ToneMap> = None;
    let mut uploaded: Uploaded = None;
    let mut last = -1;
    let mut cancelled = false;
    let result = (|| -> Result<()> {
        for piece in pieces {
            let mut video = Video::open(&piece.path, &gpu, export.decoder)?;
            let aspect = video.pixel_aspect(&piece.path)?;
            converter.set_pixel_aspect(aspect.unwrap_or((1, 1)));
            while let Some(decoded) = video.read()? {
                let time = decoded.time();
                if time >= piece.length {
                    break;
                }
                let pts = (piece.offset + time.max(0)).max(last + 1);
                last = pts;
                let (ticket, slot) = acquire(&encoder)?;
                let scratch = (&mut readback, &mut tone_map, &mut uploaded);
                convert_frame(&gpu, &mut converter, decoded, piece.size, slot, scratch)?;
                encoder.submit(ticket, pts)?;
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
