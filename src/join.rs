//! Joins fragmented MP4 files cut from one recording, such as the segment
//! files of a replay buffer, into one file without encoding again.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Duration;

use crate::clock::rescale;
use crate::demux::{self, Media};
use crate::error::{Error, Result};
use crate::output::{Container, FileSink};

/// What has to match between the files: each track's id and format.
fn shape(init: &[u8]) -> Option<Vec<(u32, String)>> {
    let tracks = demux::tracks(init)?;
    Some(
        tracks
            .iter()
            .map(|t| {
                let format = match &t.media {
                    Media::Video { fourcc, .. } => String::from_utf8_lossy(fourcc).into_owned(),
                    Media::Audio { codec, .. } => format!("{codec:?}"),
                    Media::Subtitle { codec } => format!("{codec:?}"),
                };
                (t.id, format)
            })
            .collect(),
    )
}

/// Writes `sources`, fragmented MP4 files with the same tracks, one after
/// another to `target` as `container`, without encoding again. Each file goes
/// on where the one before it ended, so files whose times all start at zero,
/// such as segments cut with reset times, join up. The first file's track
/// settings are kept. Files cut short before their first fragment are skipped.
/// Returns the length written.
pub fn join(sources: &[impl AsRef<Path>], target: impl AsRef<Path>, container: Container) -> Result<Duration> {
    let target = target.as_ref();
    let mut sink: Option<(FileSink, Vec<(u32, String)>)> = None;
    let mut start = None;
    let mut next = 0i64;
    for source in sources {
        let mut file = File::open(source.as_ref())?;
        let Ok(scanned) = demux::scan(&mut file) else { continue };
        let Some(first) = scanned.fragments.iter().map(|f| f.fragment.start).min() else { continue };
        let tracks = shape(&scanned.init).ok_or_else(|| Error::Unsupported("tracks this crate can't read".into()))?;
        match &sink {
            None => sink = Some((FileSink::create(target, &scanned.init, container)?, tracks)),
            Some((_, kept)) if *kept != tracks => {
                return Err(Error::Unsupported(format!("{} has other tracks than the files before it", source.as_ref().display())));
            }
            Some(_) => {}
        }
        let (out, _) = sink.as_mut().unwrap();
        let shift = next - first;
        start.get_or_insert(first + shift);
        for found in scanned.fragments {
            let mut fragment = found.fragment;
            for &(at, timescale, _) in &fragment.times {
                let time = u64::from_be_bytes(fragment.data[at..at + 8].try_into().unwrap()) as i64;
                let time = (time + rescale(shift, timescale)).max(0) as u64;
                fragment.data[at..at + 8].copy_from_slice(&time.to_be_bytes());
            }
            fragment.start += shift;
            fragment.end += shift;
            next = next.max(fragment.end);
            file.seek(SeekFrom::Start(found.mdat_at))?;
            out.fragment_from(&fragment, &mut (&mut file).take(found.mdat_len))?;
        }
    }
    let Some((out, _)) = sink else {
        return Err(Error::Unsupported("nothing to join".into()));
    };
    out.finish()?;
    Ok(Duration::from_nanos((next - start.unwrap_or(next)).max(0) as u64 * 100))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Joins the `*.mp4` segments in `TC_JOIN_DIR` (name order) into `joined.mp4` and
    /// `joined.mkv` there.
    #[test]
    #[ignore = "needs TC_JOIN_DIR with segment files"]
    fn joins_segments() {
        let dir = std::path::PathBuf::from(std::env::var("TC_JOIN_DIR").unwrap());
        let mut segments: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("seg"))
            .collect();
        segments.sort();
        for (name, container) in [("joined.mp4", Container::Mp4), ("joined.mkv", Container::Mkv)] {
            let length = join(&segments, dir.join(name), container).unwrap();
            eprintln!("{name}: {} segments, {:.3}s", segments.len(), length.as_secs_f64());
        }
    }
}
