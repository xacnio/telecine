//! Finishing files whose recording was cut off by a crash or power loss.
//!
//! Every container is written so that what reached the disk stays playable;
//! only the parts written at the end are missing. Repair drops a fragment cut
//! off midway and writes those parts, in place where it can.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::clock::rescale;
use crate::demux::{self, children};
use crate::error::{Error, Result};
use crate::mux::{mfra, VIDEO_TRACK};
use crate::output::{remux_temp, Container};
use crate::{mkv, remux};

/// What [`repair`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Repair {
    /// The file was finished; nothing changed.
    Intact,
    /// The file was finished now. A frame or two at the cut may be lost.
    Repaired,
}

/// Finishes a recording this crate was writing as `container` when the
/// process ended. Not while a recorder still writes it.
///
/// A regular MP4 or MOV is rewritten with its index in front; the fragmented
/// ones and Matroska get their index and duration in place.
pub fn repair(path: impl AsRef<Path>, container: Container) -> Result<Repair> {
    let path = path.as_ref();
    // A rewrite the crash cut short; the file itself is still whole.
    let _ = fs::remove_file(remux_temp(path));
    let repaired = match container {
        Container::Mkv | Container::WebM => mkv::repair(path)?,
        // Each packet stands alone: nothing to finish.
        Container::Ts => false,
        Container::Mp4 | Container::Mov => progressive(path, container)?,
        Container::Mp4Fragmented | Container::MovFragmented => close_fragmented(path)?,
    };
    Ok(if repaired { Repair::Repaired } else { Repair::Intact })
}

fn progressive(path: &Path, container: Container) -> Result<bool> {
    let mut src = File::open(path)?;
    let scanned = demux::scan(&mut src)?;
    let fragmented = children(&scanned.init)
        .filter(|(kind, ..)| kind == b"moov")
        .any(|(_, _, moov)| children(&moov[8..]).any(|(kind, ..)| &kind == b"mvex"));
    if !fragmented {
        return Ok(false);
    }
    if !scanned.fragments.iter().any(|f| f.fragment.key) {
        return Err(Error::Unsupported("nothing was recorded".into()));
    }
    let temp = remux_temp(path);
    if let Err(err) = remux::progressive(&mut src, &temp, container, &[]) {
        let _ = fs::remove_file(&temp);
        return Err(err);
    }
    drop(src);
    fs::rename(&temp, path)?;
    Ok(true)
}

fn close_fragmented(path: &Path) -> Result<bool> {
    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
    let length = file.metadata()?.len();
    let scanned = demux::scan(&mut file)?;
    let Some(last) = scanned.fragments.last() else {
        return Err(Error::Unsupported("nothing was recorded".into()));
    };
    let end = last.mdat_at + last.mdat_len;
    // A finished file ends with its fragment index.
    let mut header = [0u8; 8];
    file.seek(SeekFrom::Start(end))?;
    if file.read_exact(&mut header).is_ok()
        && &header[4..] == b"mfra"
        && end + u32::from_be_bytes(header[..4].try_into().unwrap()) as u64 == length
    {
        return Ok(false);
    }

    let mut index = Vec::new();
    for found in scanned.fragments.iter().filter(|f| f.fragment.key) {
        let fragment = &found.fragment;
        if let Some(&(at, ..)) = fragment.times.iter().find(|t| t.2 == VIDEO_TRACK) {
            let time = u64::from_be_bytes(fragment.data[at..at + 8].try_into().unwrap());
            index.push((time, found.moof_at));
        }
    }
    file.set_len(end)?;
    file.seek(SeekFrom::Start(end))?;
    file.write_all(&mfra(VIDEO_TRACK, &index))?;
    // The length the recorder never got to write.
    if let Some((at, timescale)) = crate::output::mehd_field(&scanned.init) {
        // The init was read from the file's start; make sure the box is there.
        let mut kind = [0u8; 4];
        file.seek(SeekFrom::Start(at as u64 - 8))?;
        if file.read_exact(&mut kind).is_ok() && &kind == b"mehd" {
            let first = scanned.fragments.iter().map(|f| f.fragment.start).min().unwrap_or(0);
            let last = scanned.fragments.iter().map(|f| f.fragment.end).max().unwrap_or(first);
            file.seek(SeekFrom::Start(at as u64))?;
            file.write_all(&(rescale(last - first, timescale).max(0) as u64).to_be_bytes())?;
        }
    }
    file.sync_all()?;
    Ok(true)
}

// Builds its inputs with Export and checks them with media::probe.
#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::output::FileSink;
    use std::path::PathBuf;

    /// Writes `src`'s fragments as `container` like a recorder that was killed:
    /// no finish, and the last fragment cut off halfway.
    fn crashed(src: &Path, path: &Path, container: Container) {
        let mut file = File::open(src).unwrap();
        let scanned = demux::scan(&mut file).unwrap();
        let mut sink = FileSink::create(path, &scanned.init, container).unwrap();
        let (last, whole) = scanned.fragments.split_last().unwrap();
        for found in whole {
            file.seek(SeekFrom::Start(found.mdat_at)).unwrap();
            sink.fragment_from(&found.fragment, &mut (&mut file).take(found.mdat_len)).unwrap();
        }
        let kept = sink.bytes();
        file.seek(SeekFrom::Start(last.mdat_at)).unwrap();
        sink.fragment_from(&last.fragment, &mut (&mut file).take(last.mdat_len)).unwrap();
        let full = sink.bytes();
        drop(sink);
        OpenOptions::new().write(true).open(path).unwrap().set_len((kept + full) / 2).unwrap();
    }

    #[test]
    #[ignore = "needs TC_REPAIR_SRC (a media file) and TC_REPAIR_DIR"]
    fn repairs_cut_off_files() {
        let src = std::env::var("TC_REPAIR_SRC").unwrap();
        let dir = PathBuf::from(std::env::var("TC_REPAIR_DIR").unwrap());
        let fragmented = dir.join("source_frag.mp4");
        crate::Export::new(&src, &fragmented).container(Container::Mp4Fragmented).run(|_| true).unwrap();
        let whole = crate::media::probe(&fragmented).unwrap().duration;
        for (name, container) in [
            ("crash_frag.mp4", Container::Mp4Fragmented),
            ("crash_frag.mov", Container::MovFragmented),
            ("crash.mp4", Container::Mp4),
            ("crash.mov", Container::Mov),
            ("crash.mkv", Container::Mkv),
        ] {
            let path = dir.join(name);
            crashed(&fragmented, &path, container);
            let first = repair(&path, container);
            let second = repair(&path, container);
            let info = crate::media::probe(&path);
            eprintln!("{name}: {first:?} then {second:?}, {:?} of {whole:?}", info.map(|i| i.duration));
        }
    }
}
