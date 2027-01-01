//! The video of a slideshow on macOS and Linux: pictures already in NV12
//! into the export's encoder.

use std::sync::mpsc::SyncSender;

use super::VideoOut;
use crate::error::Result;
use crate::export::Export;
use crate::mux::MuxMsg;

/// Encodes tight NV12 pictures of one size.
pub(in crate::export) struct StillOut(VideoOut);

impl StillOut {
    pub fn open(export: &Export, size: (u32, u32), rate: (u32, u32), mux: SyncSender<MuxMsg>) -> Result<Self> {
        Ok(Self(VideoOut::open(export, size, rate, mux)?))
    }

    pub fn encode(&mut self, nv12: &[u8], pts: i64) -> Result<()> {
        self.0.encode(nv12, pts)
    }

    pub fn finish(self) -> Result<()> {
        self.0.finish()
    }
}
