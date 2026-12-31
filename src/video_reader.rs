//! A file's first video track decoded in display order, with seeking: what
//! Windows' NVDEC reader does for exports and thumbnails, over the
//! [`Demuxer`] and a [`VideoDecoder`].

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::video_decode::{DecodedFrame, Decoder, VideoDecoder};
use crate::{Demuxer, TrackKind, VideoCodec};

/// Video packets looked at for the time of the first frame shown.
const FIRST_PACKETS: usize = 32;

pub(crate) struct VideoReader {
    path: PathBuf,
    demuxer: Demuxer<BufReader<File>>,
    track: u32,
    codec: VideoCodec,
    /// The visible size the track states.
    size: (u32, u32),
    decoder: VideoDecoder,
    /// Time of the first frame shown on the packets' clock; frame times
    /// count from it.
    origin: i64,
    ended: bool,
}

/// The file opened for reading, MP4 and MOV by their index.
pub(crate) fn open_demuxer(path: &Path) -> Result<Demuxer<BufReader<File>>> {
    let file = File::open(path).map_err(Error::Io)?;
    Demuxer::open(BufReader::with_capacity(1 << 20, file))
}

/// The time the first frame shows at on the packets' clock: the earliest of
/// the first video packets, which come in decoding order.
pub(crate) fn first_shown(path: &Path, track: u32) -> Result<i64> {
    let mut demuxer = open_demuxer(path)?;
    let mut first: Option<i64> = None;
    let mut seen = 0;
    while seen < FIRST_PACKETS {
        let Some(packet) = demuxer.read()? else { break };
        if packet.track == track {
            first = Some(first.map_or(packet.pts, |f| f.min(packet.pts)));
            seen += 1;
        }
    }
    Ok(first.unwrap_or(0))
}

impl VideoReader {
    /// Opens the first video track of `path` with `kind`'s decoder.
    pub fn open(path: &Path, kind: Decoder) -> Result<Self> {
        let demuxer = open_demuxer(path)?;
        let track = demuxer
            .tracks()
            .iter()
            .find(|t| matches!(t.kind, TrackKind::Video { .. }))
            .ok_or(Error::Unsupported("the file has no video".into()))?
            .clone();
        let TrackKind::Video { codec, width, height } = track.kind else { unreachable!() };
        let origin = first_shown(path, track.id)?;
        let mut decoder = VideoDecoder::with_decoder(codec, kind)?;
        if !track.config.is_empty() {
            decoder.configure(&track.config)?;
        }
        Ok(Self {
            path: path.to_path_buf(),
            demuxer,
            track: track.id,
            codec,
            size: (width, height),
            decoder,
            origin,
            ended: false,
        })
    }

    /// The visible size the track states, 0 where it doesn't.
    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    /// The video's codec.
    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    /// The time of the first frame shown, on the packets' clock.
    pub fn origin(&self) -> i64 {
        self.origin
    }

    /// How long the file plays, when its container says.
    pub fn duration(&self) -> Option<i64> {
        self.demuxer.duration()
    }

    /// Goes to the keyframe at or before `time` (100 ns from the first
    /// frame), or to the start where the file can't seek; frames before
    /// `time` come too, for the caller to pass over.
    pub fn seek(&mut self, time: i64) -> Result<()> {
        match self.demuxer.seek(time + self.origin) {
            Ok(_) => {}
            // Read from the start instead.
            Err(Error::Unsupported(_)) => self.demuxer = open_demuxer(&self.path)?,
            Err(err) => return Err(err),
        }
        self.decoder.reset();
        self.ended = false;
        Ok(())
    }

    /// The next frame in display order, timed from the first frame; `None`
    /// at the end.
    pub fn read(&mut self) -> Result<Option<DecodedFrame>> {
        loop {
            if let Some(mut frame) = self.decoder.receive() {
                frame.time -= self.origin;
                return Ok(Some(frame));
            }
            if self.ended {
                return Ok(None);
            }
            match self.demuxer.read()? {
                Some(packet) if packet.track == self.track => self.decoder.decode(&packet.data, packet.pts)?,
                Some(_) => {}
                None => {
                    self.ended = true;
                    self.decoder.flush()?;
                }
            }
        }
    }
}

/// The frame's size as shown, wider or narrower for pixels that aren't square.
pub(crate) fn shown_size(frame: &DecodedFrame) -> (u32, u32) {
    let (num, den) = frame.sample_aspect;
    if num == 0 || den == 0 || num == den {
        return (frame.width, frame.height);
    }
    ((frame.width as u64 * num as u64 / den as u64).max(2) as u32, frame.height)
}
