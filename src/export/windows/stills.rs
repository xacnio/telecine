//! The video of a slideshow on Windows: pictures already in NV12 uploaded
//! to the GPU and copied by the video processor into the encoder's frames.

use std::sync::mpsc::SyncSender;

use super::{acquire, upload, Uploaded};
use crate::convert::{Converter, Samples};
use crate::encode::video::VideoConfig;
use crate::encode::ActiveEncoder;
use crate::error::Result;
use crate::export::Export;
use crate::gpu::Gpu;
use crate::mux::MuxMsg;

/// Encodes tight NV12 pictures of one size.
pub(in crate::export) struct StillOut {
    gpu: Gpu,
    encoder: ActiveEncoder,
    converter: Converter,
    size: (u32, u32),
    uploaded: Uploaded,
}

impl StillOut {
    pub fn open(export: &Export, size: (u32, u32), (fps, keyint): (u32, u32), mux: SyncSender<MuxMsg>) -> Result<Self> {
        let gpu = Gpu::new()?;
        let (width, height) = size;
        let (codec, rate, tuning) = (export.codec, export.rate, export.tuning);
        let config = VideoConfig { codec, width, height, fps, rate, keyint, tuning };
        let encoder = ActiveEncoder::new(&gpu, export.encoder, &config, mux)?;
        let converter = Converter::new(&gpu, size, fps, encoder.textures().to_vec())?;
        Ok(Self { gpu, encoder, converter, size, uploaded: None })
    }

    pub fn encode(&mut self, nv12: &[u8], pts: i64) -> Result<()> {
        let (width, height) = self.size;
        let (ticket, slot) = acquire(&self.encoder)?;
        let texture = upload(&self.gpu, nv12, width, height, &mut self.uploaded)?;
        self.converter.convert_picture(&texture, 0, (0, 0, width, height), Samples::BT709, slot)?;
        self.encoder.submit(ticket, pts)
    }

    pub fn finish(self) -> Result<()> {
        self.encoder.finish()
    }
}
