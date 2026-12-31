//! The replay buffer on disk, for buffers of minutes. It is a run of segment
//! files, each a playable fragmented MP4 (the init segment and about ten
//! seconds of fragments) written a fragment at a time. A crash loses at most the
//! fragment being written, so the buffer can still be saved by the next process.

use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::clock::HNS_PER_SEC;
use crate::demux;
use crate::error::{Error, Result};
use crate::output::{clip, Container, FileSink, Fragment};

/// A new segment starts on the first keyframe after this much.
const SEGMENT: i64 = 10 * HNS_PER_SEC;

/// `tc_<run>_<index>.mp4`, where the run is the start time in Unix milliseconds.
fn name(run: u64, index: u32) -> String {
    format!("tc_{run:013}_{index:05}.mp4")
}

fn parse(name: &str) -> Option<(u64, u32)> {
    let (run, index) = name.strip_prefix("tc_")?.strip_suffix(".mp4")?.split_once('_')?;
    Some((run.parse().ok()?, index.parse().ok()?))
}

struct Segment {
    path: PathBuf,
    start: i64,
    end: i64,
    bytes: u64,
}

pub(crate) struct DiskRing {
    dir: PathBuf,
    run: u64,
    next: u32,
    window: i64,
    open: Option<(File, Segment)>,
    done: VecDeque<Segment>,
}

impl DiskRing {
    pub fn new(dir: &Path, seconds: u32) -> Result<Self> {
        fs::create_dir_all(dir)?;
        let run = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
        Ok(Self {
            dir: dir.to_path_buf(),
            run,
            next: 0,
            window: seconds as i64 * HNS_PER_SEC,
            open: None,
            done: VecDeque::new(),
        })
    }

    pub fn push(&mut self, init: &[u8], fragment: &Fragment) -> Result<()> {
        let rotate = match &self.open {
            None => fragment.key,
            Some((_, segment)) => fragment.key && fragment.start - segment.start >= SEGMENT,
        };
        if rotate {
            let path = self.dir.join(name(self.run, self.next));
            self.next += 1;
            let mut file = File::create(&path)?;
            file.write_all(init)?;
            let segment = Segment { path, start: fragment.start, end: fragment.start, bytes: init.len() as u64 };
            if let Some((_, old)) = self.open.replace((file, segment)) {
                self.done.push_back(old);
            }
        }
        let Some((file, segment)) = &mut self.open else { return Ok(()) };
        // One write per fragment, unbuffered: it is on disk if the process dies.
        file.write_all(&fragment.data)?;
        segment.end = fragment.end;
        segment.bytes += fragment.data.len() as u64;
        self.trim();
        Ok(())
    }

    /// Deletes the oldest segment while the rest still cover the window.
    fn trim(&mut self) {
        let Some((_, open)) = &self.open else { return };
        while !self.done.is_empty() {
            let next = self.done.get(1).map_or(open.start, |s| s.start);
            if open.end - next < self.window {
                break;
            }
            let old = self.done.pop_front().unwrap();
            // A save reading it keeps its handle; the file goes when that closes.
            let _ = fs::remove_file(&old.path);
        }
    }

    pub fn bytes(&self) -> u64 {
        self.done.iter().chain(self.open.as_ref().map(|(_, s)| s)).map(|s| s.bytes).sum()
    }

    /// Handles to every segment, oldest first. Opened under the lock so none is
    /// deleted in between; read without it.
    pub fn files(&self) -> Vec<File> {
        self.done
            .iter()
            .chain(self.open.as_ref().map(|(_, s)| s))
            .filter_map(|s| File::open(&s.path).ok())
            .collect()
    }
}

/// Writes the newest `seconds` (all when `None`) of the segments to `path`.
pub(crate) fn save(path: &Path, mut files: Vec<File>, seconds: Option<u32>, container: Container) -> Result<Duration> {
    let mut init = None;
    let mut found = Vec::new();
    for (i, file) in files.iter_mut().enumerate() {
        // A segment cut short before its first fragment is skipped.
        let Ok(scanned) = demux::scan(file) else { continue };
        init.get_or_insert(scanned.init);
        found.extend(scanned.fragments.into_iter().map(|f| (i, f)));
    }
    let Some(init) = init.filter(|_| found.iter().any(|(_, f)| f.fragment.key)) else {
        return Err(Error::Unsupported("nothing buffered yet".into()));
    };
    let (first, length) = clip(&found, |(_, f)| &f.fragment, seconds);
    let mut sink = FileSink::create(path, &init, container)?;
    for (i, f) in &found[first..] {
        let file = &mut files[*i];
        file.seek(SeekFrom::Start(f.mdat_at))?;
        sink.fragment_from(&f.fragment, &mut file.take(f.mdat_len))?;
    }
    sink.finish()?;
    Ok(length)
}

/// The segment files of the newest recording run in `dir`, oldest first.
fn newest_run(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut segments: Vec<(u64, u32, PathBuf)> = fs::read_dir(dir)?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let (run, index) = parse(entry.file_name().to_str()?)?;
            Some((run, index, entry.path()))
        })
        .collect();
    let newest = segments.iter().map(|s| s.0).max();
    segments.retain(|s| Some(s.0) == newest);
    segments.sort_by_key(|s| s.1);
    Ok(segments.into_iter().map(|s| s.2).collect())
}

/// Saves a replay buffer kept with [`RecorderBuilder::replay_on_disk`] after its
/// recording ended, also by a crash: the newest `seconds` (all when `None`) of
/// the latest run in `dir` go to `path` as `container`. Returns the length saved.
///
/// [`RecorderBuilder::replay_on_disk`]: crate::RecorderBuilder::replay_on_disk
pub fn save_replay_segments(
    dir: impl AsRef<Path>,
    path: impl AsRef<Path>,
    seconds: Option<u32>,
    container: Container,
) -> Result<Duration> {
    let files = newest_run(dir.as_ref())?.iter().filter_map(|p| File::open(p).ok()).collect();
    save(path.as_ref(), files, seconds, container)
}

/// Deletes the replay segments in `dir`. Not while a recorder writes there.
pub fn clear_replay_segments(dir: impl AsRef<Path>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_name().to_str().and_then(parse).is_some() {
            fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        assert_eq!(parse(&name(1_767_000_000_123, 42)), Some((1_767_000_000_123, 42)));
        assert_eq!(parse("tc_12_x.mp4"), None);
        assert_eq!(parse("clip.mp4"), None);
    }
}
