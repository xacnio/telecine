//! Picture subtitles: Blu-ray PGS, DVD VobSub and DVB subtitles turned into
//! BGRA pictures placed on the video.

mod dvb;
mod pgs;
mod vobsub;

use crate::error::{Error, Result};
use crate::image::Picture;
use crate::subtitle::SubtitleCodec;

/// A picture subtitle and when it shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubtitleImage {
    /// When it appears, in 100 ns units on the packets' clock.
    pub start: i64,
    /// When it goes, where the stream says; otherwise it stays until the
    /// next image.
    pub end: Option<i64>,
    /// Width of the video the pieces are placed on.
    pub width: u32,
    /// Height of the video the pieces are placed on.
    pub height: u32,
    /// What shows; none for an image that clears the screen.
    pub pieces: Vec<SubtitlePiece>,
}

/// One picture of a subtitle at its place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubtitlePiece {
    /// Left edge on the video.
    pub x: u32,
    /// Top edge on the video.
    pub y: u32,
    /// BGRA, alpha not premultiplied.
    pub picture: Picture,
}

impl SubtitleImage {
    /// The pieces drawn into one picture over the area they cover, later
    /// ones over earlier ones; `None` when there are none.
    pub fn flatten(&self) -> Option<SubtitlePiece> {
        let left = self.pieces.iter().map(|p| p.x).min()?;
        let top = self.pieces.iter().map(|p| p.y).min()?;
        let right = self.pieces.iter().map(|p| p.x + p.picture.width).max()?;
        let bottom = self.pieces.iter().map(|p| p.y + p.picture.height).max()?;
        let (width, height) = (right - left, bottom - top);
        let mut pixels = vec![0u8; width as usize * height as usize * 4];
        for piece in &self.pieces {
            let row = piece.picture.width as usize * 4;
            for (y, line) in piece.picture.pixels.chunks_exact(row).enumerate() {
                let at = ((piece.y - top) as usize + y) * width as usize * 4 + (piece.x - left) as usize * 4;
                for (out, src) in pixels[at..at + row].as_chunks_mut::<4>().0.iter_mut().zip(line.as_chunks::<4>().0) {
                    *out = over(*out, *src);
                }
            }
        }
        Some(SubtitlePiece { x: left, y: top, picture: Picture { width, height, pixels } })
    }
}

/// `top` over `under`, both with straight alpha.
fn over(under: [u8; 4], top: [u8; 4]) -> [u8; 4] {
    let (a, b) = (top[3] as u32, under[3] as u32);
    if a == 255 || b == 0 {
        return top;
    }
    if a == 0 {
        return under;
    }
    // Alpha in 0..=255 * 255.
    let alpha = a * 255 + b * (255 - a);
    let channel = |t: u8, u: u8| ((t as u32 * a * 255 + u as u32 * b * (255 - a) + alpha / 2) / alpha) as u8;
    [channel(top[0], under[0]), channel(top[1], under[1]), channel(top[2], under[2]), alpha.div_ceil(255) as u8]
}

/// Turns the packets of a picture subtitle track into [`SubtitleImage`]s.
///
/// ```no_run
/// # fn run(mut demuxer: telecine::Demuxer<std::fs::File>) -> telecine::Result<()> {
/// use telecine::{SubtitleDecoder, TrackKind};
/// let track = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Subtitle { codec } if codec.is_picture())).unwrap().clone();
/// let TrackKind::Subtitle { codec } = track.kind else { unreachable!() };
/// let mut decoder = SubtitleDecoder::new(codec, &track.config)?;
/// while let Some(packet) = demuxer.read()? {
///     if packet.track == track.id
///         && let Some(image) = decoder.decode(&packet.data, packet.pts)?
///     {
///         println!("{} pieces from {}", image.pieces.len(), image.start);
///     }
/// }
/// # Ok(()) }
/// ```
pub struct SubtitleDecoder {
    inner: Inner,
}

enum Inner {
    Pgs(pgs::Pgs),
    VobSub(vobsub::VobSub),
    Dvb(dvb::Dvb),
}

impl SubtitleDecoder {
    /// A decoder for a track of `codec` with its [`Track::config`](crate::Track::config).
    /// Text formats are refused: [`subtitle_text`](crate::subtitle_text)
    /// reads those.
    pub fn new(codec: SubtitleCodec, config: &[u8]) -> Result<Self> {
        let inner = match codec {
            SubtitleCodec::Pgs => Inner::Pgs(pgs::Pgs::default()),
            SubtitleCodec::VobSub => Inner::VobSub(vobsub::VobSub::new(config)),
            SubtitleCodec::Dvb => Inner::Dvb(dvb::Dvb::new(config)),
            _ => return Err(Error::Unsupported(format!("{codec:?} subtitles are text"))),
        };
        Ok(Self { inner })
    }

    /// Reads one packet that plays from `pts`. Returns the image it
    /// completes: PGS can spread one over several packets.
    pub fn decode(&mut self, data: &[u8], pts: i64) -> Result<Option<SubtitleImage>> {
        match &mut self.inner {
            Inner::Pgs(d) => d.decode(data, pts),
            Inner::VobSub(d) => d.decode(data, pts),
            Inner::Dvb(d) => d.decode(data, pts),
        }
    }

    /// Forgets what earlier packets left, as after a seek.
    pub fn reset(&mut self) {
        match &mut self.inner {
            Inner::Pgs(d) => *d = pgs::Pgs::default(),
            Inner::VobSub(d) => d.reset(),
            Inner::Dvb(d) => d.reset(),
        }
    }
}

/// Limited range YCbCr with alpha to BGRA, BT.709 or BT.601.
fn bgra(y: u8, cb: u8, cr: u8, alpha: u8, bt709: bool) -> [u8; 4] {
    let (kr, kb) = if bt709 { (0.2126, 0.0722) } else { (0.299, 0.114) };
    let y = (y as f32 - 16.0) * 255.0 / 219.0;
    let (cb, cr) = ((cb as f32 - 128.0) * 255.0 / 224.0, (cr as f32 - 128.0) * 255.0 / 224.0);
    let r = y + 2.0 * (1.0 - kr) * cr;
    let b = y + 2.0 * (1.0 - kb) * cb;
    let g = (y - kr * r - kb * b) / (1.0 - kr - kb);
    let byte = |v: f32| v.round().clamp(0.0, 255.0) as u8;
    [byte(b), byte(g), byte(r), alpha]
}

fn invalid(what: &str) -> Error {
    Error::Unsupported(format!("broken subtitle: {what}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_come_out_right() {
        assert_eq!(bgra(235, 128, 128, 255, true), [255, 255, 255, 255]);
        assert_eq!(bgra(16, 128, 128, 7, false), [0, 0, 0, 7]);
        // BT.709 red.
        let red = bgra(63, 102, 240, 255, true);
        assert!(red[2] >= 254 && red[1] <= 1 && red[0] <= 1, "{red:?}");
    }

    #[test]
    fn flattening_stacks_the_pieces() {
        let piece = |x, y, colour: [u8; 4]| SubtitlePiece { x, y, picture: Picture { width: 2, height: 1, pixels: colour.repeat(2) } };
        let image = SubtitleImage {
            start: 0,
            end: None,
            width: 10,
            height: 10,
            pieces: vec![piece(3, 4, [0, 0, 255, 255]), piece(4, 5, [255, 0, 0, 128])],
        };
        let flat = image.flatten().unwrap();
        assert_eq!((flat.x, flat.y, flat.picture.width, flat.picture.height), (3, 4, 3, 2));
        let px = |x: usize, y: usize| &flat.picture.pixels[(y * 3 + x) * 4..][..4];
        assert_eq!(px(0, 0), [0, 0, 255, 255]);
        assert_eq!(px(2, 0), [0, 0, 0, 0]);
        assert_eq!(px(1, 1), [255, 0, 0, 128]);
        assert!(SubtitleImage { pieces: Vec::new(), ..image }.flatten().is_none());
    }

    /// 188-byte packets of `payload` on `pid`, the last padded.
    fn ts_packets(pid: u16, payload: &[u8], counter: &mut u8, out: &mut Vec<u8>) {
        for (i, chunk) in payload.chunks(184).enumerate() {
            out.extend([0x47, ((i == 0) as u8) << 6 | (pid >> 8) as u8, pid as u8]);
            if chunk.len() == 184 {
                out.push(0x10 | *counter);
            } else {
                out.extend([0x30 | *counter, (183 - chunk.len()) as u8]);
                if chunk.len() < 183 {
                    out.push(0);
                    out.extend(std::iter::repeat_n(0xff, 182 - chunk.len()));
                }
            }
            out.extend_from_slice(chunk);
            *counter = (*counter + 1) & 15;
        }
    }

    fn section(mut body: Vec<u8>) -> Vec<u8> {
        let length = body.len() - 3 + 4;
        body[1] = 0xb0 | (length >> 8) as u8;
        body[2] = length as u8;
        let crc = crate::ts::crc32(&body);
        body.extend(crc.to_be_bytes());
        body.insert(0, 0);
        body
    }

    fn pes(pts: u64, payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0, 0, 1, 0xbd];
        out.extend(((8 + payload.len()) as u16).to_be_bytes());
        out.extend([0x80, 0x80, 5]);
        out.extend([
            0x21 | ((pts >> 29) & 0x0e) as u8,
            (pts >> 22) as u8,
            ((pts >> 14) & 0xfe) as u8 | 1,
            (pts >> 7) as u8,
            ((pts << 1) & 0xfe) as u8 | 1,
        ]);
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn reads_picture_subtitles_from_mpeg_ts() {
        let mut ts = Vec::new();
        let mut counters = [0u8; 4];
        ts_packets(0, &section(vec![0x00, 0, 0, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0x00]), &mut counters[0], &mut ts);
        let mut pmt = vec![0x02, 0, 0, 0, 1, 0xc1, 0, 0, 0xe1, 0x00, 0xf0, 0x00];
        pmt.extend([0x90, 0xe2, 0x00, 0xf0, 0x00]);
        pmt.extend([0x06, 0xe2, 0x01, 0xf0, 10, 0x59, 8, b'f', b'r', b'a', 0x10, 0, 3, 0, 4]);
        ts_packets(0x100, &section(pmt), &mut counters[1], &mut ts);
        let mut indices = vec![0u8; 300 * 2];
        indices[10..290].fill(1);
        let set = pgs::tests::display_set(&indices, 300, 20, 30);
        ts_packets(0x200, &pes(90_000, &set), &mut counters[2], &mut ts);
        // A page of no regions on page 3, then the end of the display set.
        let dvb = [0x20, 0x00, 0x0f, 0x10, 0, 3, 0, 2, 7, 0x08, 0x0f, 0x80, 0, 3, 0, 0, 0xff];
        ts_packets(0x201, &pes(180_000, &dvb), &mut counters[3], &mut ts);

        let mut demuxer = crate::Demuxer::new(&ts[..]).unwrap();
        let mut images = Vec::new();
        let mut decoders: Vec<(u32, SubtitleDecoder)> = Vec::new();
        while let Some(packet) = demuxer.read().unwrap() {
            if decoders.is_empty() {
                for track in demuxer.tracks() {
                    let crate::TrackKind::Subtitle { codec } = track.kind else { continue };
                    decoders.push((track.id, SubtitleDecoder::new(codec, &track.config).unwrap()));
                }
            }
            let (_, decoder) = decoders.iter_mut().find(|(id, _)| *id == packet.track).unwrap();
            images.extend(decoder.decode(&packet.data, packet.pts).unwrap().map(|i| (packet.track, i)));
        }
        let tracks = demuxer.tracks();
        assert_eq!(tracks[0].kind, crate::TrackKind::Subtitle { codec: SubtitleCodec::Pgs });
        assert_eq!(tracks[1].kind, crate::TrackKind::Subtitle { codec: SubtitleCodec::Dvb });
        assert_eq!((tracks[1].language.as_deref(), &tracks[1].config[..]), (Some("fra"), &[0, 3, 0, 4][..]));
        assert_eq!(images.len(), 2);
        let (track, image) = &images[0];
        assert_eq!((*track, image.pieces[0].x, image.pieces[0].picture.width), (0x200, 20, 300));
        let (track, image) = &images[1];
        assert_eq!((*track, image.start, image.end, image.pieces.len()), (0x201, 20_000_000, Some(90_000_000), 0));
    }
}
