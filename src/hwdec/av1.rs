//! AV1 for hardware decoders: the OBUs of each temporal unit, the eight
//! reference slots and which frames are shown. The GPU keeps the
//! probability contexts, segment maps and motion fields of its references.

use super::{Accel, Layout, Shown};
use crate::av1::{self, FrameHeader, Parser, Saved, Sequence, TileData};
use crate::error::{Error, Result};
use crate::VideoCodec;

/// A frame ready for the GPU.
#[derive(Clone)]
pub(crate) struct Picture {
    pub sequence: Sequence,
    pub header: FrameHeader,
    pub slot: usize,
    /// The reference slots before this frame refreshes them.
    pub refs: [Option<Saved>; 8],
    /// The tiles' data, back to back.
    pub data: Vec<u8>,
    /// Where each tile is in `data`.
    pub tiles: Vec<TileData>,
}

/// A frame whose tiles are still coming.
struct Pending {
    header: FrameHeader,
    data: Vec<u8>,
    tiles: Vec<TileData>,
}

#[derive(Default)]
pub(crate) struct State {
    parser: Parser,
    pending: Option<Pending>,
    /// Frames are skipped until a keyframe after a start or reset.
    started: bool,
    /// The frame this temporal unit shows: the last, from the highest
    /// layer.
    showing: Option<(usize, Shown)>,
    spare: Vec<u8>,
    found: Vec<TileData>,
}

fn shown(sequence: &Sequence, width: u32, height: u32) -> Shown {
    Shown {
        area: (0, 0, width.next_multiple_of(2), height.next_multiple_of(2)),
        signal: sequence.signal,
        bit_depth: sequence.bit_depth,
        ..Shown::default()
    }
}

impl State {
    pub fn reset(&mut self) {
        self.parser.reset();
        self.pending = None;
        self.started = false;
    }

    /// Takes the sequence header from an `av1C` record.
    pub fn configure(&mut self, record: &[u8]) -> Result<()> {
        for obu in av1::obus(record.get(4..).unwrap_or_default()) {
            if obu.kind == av1::OBU_SEQUENCE_HEADER {
                self.sequence(obu.payload);
            }
        }
        Ok(())
    }

    fn sequence(&mut self, payload: &[u8]) {
        if let Some(sequence) = Sequence::parse(payload) {
            self.parser.sequence = Some(sequence);
        }
    }

    /// Decodes a temporal unit.
    pub fn decode<A: Accel>(&mut self, accel: &mut A, data: &[u8], time: i64) -> Result<()> {
        self.showing = None;
        let result = self.obus(accel, data);
        if let Some((slot, shown)) = self.showing.take() {
            accel.output(slot, time, shown);
        }
        result
    }

    fn obus<A: Accel>(&mut self, accel: &mut A, data: &[u8]) -> Result<()> {
        for obu in av1::obus(data) {
            // Only operating point 0's layers.
            if obu.extended && !matches!(obu.kind, av1::OBU_SEQUENCE_HEADER | av1::OBU_TEMPORAL_DELIMITER) {
                let idc = self.parser.sequence.map_or(0, |s| s.points[0].0);
                if idc != 0 && (idc >> obu.temporal_id & 1 == 0 || idc >> (obu.spatial_id + 8) & 1 == 0) {
                    continue;
                }
            }
            match obu.kind {
                av1::OBU_SEQUENCE_HEADER => self.sequence(obu.payload),
                av1::OBU_TEMPORAL_DELIMITER => self.pending = None,
                av1::OBU_FRAME_HEADER | av1::OBU_REDUNDANT_FRAME_HEADER | av1::OBU_FRAME => {
                    if self.pending.is_some() {
                        // A copy of the header in force.
                        if obu.kind != av1::OBU_FRAME {
                            continue;
                        }
                        self.pending = None;
                    }
                    let Some(header) = self.parser.frame_header(obu.payload, obu.temporal_id, obu.spatial_id) else {
                        self.skip_until_key();
                        continue;
                    };
                    if header.show_existing.is_some() {
                        self.show_existing(&header);
                        continue;
                    }
                    let mut pending = Pending { data: std::mem::take(&mut self.spare), tiles: std::mem::take(&mut self.found), header };
                    pending.data.clear();
                    pending.tiles.clear();
                    self.pending = Some(pending);
                    if obu.kind == av1::OBU_FRAME {
                        let bytes = self.pending.as_ref().map_or(0, |p| p.header.bytes);
                        self.tile_group(accel, obu.payload.get(bytes..).unwrap_or_default())?;
                    }
                }
                av1::OBU_TILE_GROUP => self.tile_group(accel, obu.payload)?,
                _ => {}
            }
        }
        Ok(())
    }

    fn skip_until_key(&mut self) {
        self.pending = None;
        self.started = false;
    }

    fn show_existing(&mut self, header: &FrameHeader) {
        let (Some(index), Some(sequence)) = (header.show_existing, self.parser.sequence) else { return };
        let Some(saved) = self.parser.refs[index as usize] else { return };
        if !self.started {
            return;
        }
        self.showing = Some((saved.slot, shown(&sequence, saved.upscaled_width, saved.height)));
        self.parser.refresh(header, saved.slot);
    }

    fn tile_group<A: Accel>(&mut self, accel: &mut A, payload: &[u8]) -> Result<()> {
        let Some(pending) = &mut self.pending else { return Ok(()) };
        let first = pending.tiles.len();
        let Some(last) = av1::tile_group(&pending.header, payload, &mut pending.tiles) else {
            self.skip_until_key();
            return Ok(());
        };
        // Offsets move from the OBU to the tiles copied back to back.
        for tile in &mut pending.tiles[first..] {
            let at = pending.data.len();
            pending.data.extend_from_slice(&payload[tile.offset..tile.offset + tile.size]);
            tile.offset = at;
        }
        if !last {
            return Ok(());
        }
        let Some(pending) = self.pending.take() else { return Ok(()) };
        self.frame(accel, pending)
    }

    fn frame<A: Accel>(&mut self, accel: &mut A, pending: Pending) -> Result<()> {
        let Pending { header: h, data, tiles } = pending;
        let Some(sequence) = self.parser.sequence else { return Ok(()) };
        let key = h.frame_type == av1::KEY_FRAME;
        let recycle = |state: &mut Self, data: Vec<u8>, tiles: Vec<TileData>| {
            state.spare = data;
            state.found = tiles;
        };
        if !key && !self.started {
            recycle(self, data, tiles);
            return Ok(());
        }
        if sequence.bit_depth > 10 || sequence.subsampling != (true, true) {
            return Err(Error::Unsupported("GPU decoding takes only AV1 main profile (8 and 10-bit 4:2:0)".into()));
        }
        let layout = Layout {
            codec: VideoCodec::Av1,
            bit_depth: sequence.bit_depth,
            width: sequence.max_width,
            height: sequence.max_height,
            count: 16,
        };
        if !accel.fits(&layout) {
            if !key {
                recycle(self, data, tiles);
                return Err(Error::Unsupported("AV1 frames that change format between keyframes".into()));
            }
            self.parser.reset();
        }
        accel.prepare(layout)?;
        let refs = self.parser.refs;
        let showing = self.showing.map(|(slot, _)| slot);
        let slot = accel.free_slot(&|slot| showing == Some(slot) || refs.iter().flatten().any(|r| r.slot == slot))?;
        let picture = Picture { sequence, header: h, slot, refs, data, tiles };
        let result = accel.av1(&picture);
        let Picture { header: h, data, tiles, .. } = picture;
        recycle(self, data, tiles);
        result?;
        self.started = true;
        self.parser.refresh(&h, slot);
        if h.show {
            self.showing = Some((slot, shown(&sequence, h.upscaled_width, h.height)));
        }
        Ok(())
    }
}
