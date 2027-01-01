//! HLS output: a video-on-demand playlist and its segments, MPEG-TS or
//! fragmented MP4, cut at keyframes once a segment is long enough. The
//! segments share one timeline, so they play one after another; the
//! playlist is written after each segment and finished at the end.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::clock::{rescale, HNS_PER_SEC};
use crate::error::{Error, Result};
use crate::output::{Container, Fragment};
use crate::ts::TsSink;

/// Segment length when none is given.
pub(crate) const DEFAULT_SEGMENT: i64 = 6 * HNS_PER_SEC;

/// Whether `path` names a playlist: `.m3u8`.
pub(crate) fn is_playlist(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("m3u8"))
}

enum Segments {
    Ts(Option<TsSink>),
    /// Fragmented MP4: the segment being written, the sequence number and
    /// the time every `tfdt` counts from.
    Mp4 { out: Option<BufWriter<File>>, sequence: u32, base: Option<i64> },
}

/// A playlist being written.
pub(crate) struct HlsSink {
    playlist: PathBuf,
    stem: String,
    init: Vec<u8>,
    segments: Segments,
    fmp4: bool,
    /// A segment is being written.
    open: bool,
    /// Segment length to reach before cutting, 100 ns.
    target: i64,
    /// Start of the first fragment, 100 ns.
    base: Option<i64>,
    /// Start of the segment being written, from `base`.
    start: i64,
    /// End of what was written, from `base`.
    end: i64,
    /// Finished segments: file name and seconds.
    done: Vec<(String, f64)>,
    bytes: u64,
}

impl HlsSink {
    /// Starts the playlist `path`, with MPEG-TS segments for
    /// [`Container::Ts`] and fragmented MP4 ones for the others.
    pub fn create(path: &Path, init: &[u8], container: Container, target: Option<i64>) -> Result<Self> {
        if matches!(container, Container::Mkv | Container::WebM | Container::Mov | Container::MovFragmented) {
            return Err(Error::Unsupported("HLS segments are MPEG-TS or fragmented MP4".into()));
        }
        let stem = path.file_stem().map_or_else(|| "stream".into(), |s| s.to_string_lossy().into_owned());
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let segments = if container == Container::Ts {
            Segments::Ts(None)
        } else {
            let name = format!("{stem}_init.mp4");
            std::fs::write(path.with_file_name(&name), init)?;
            Segments::Mp4 { out: None, sequence: 0, base: None }
        };
        let sink = Self {
            playlist: path.to_path_buf(),
            stem,
            init: init.to_vec(),
            fmp4: container != Container::Ts,
            open: false,
            segments,
            target: target.unwrap_or(DEFAULT_SEGMENT).max(HNS_PER_SEC / 10),
            base: None,
            start: 0,
            end: 0,
            done: Vec::new(),
            bytes: init.len() as u64,
        };
        sink.write_playlist(false)?;
        Ok(sink)
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    fn fmp4(&self) -> bool {
        self.fmp4
    }

    fn segment_name(&self, index: usize) -> String {
        format!("{}{index}.{}", self.stem, if self.fmp4() { "m4s" } else { "ts" })
    }

    /// Writes a fragment, starting a new segment at a keyframe once the
    /// current one is long enough.
    pub fn fragment(&mut self, fragment: &Fragment, data: &[u8]) -> Result<()> {
        if self.base.is_none() && !fragment.key {
            return Ok(());
        }
        let base = *self.base.get_or_insert(fragment.start);
        let time = fragment.start - base;
        // A millisecond short still counts, for rounded frame times.
        if self.open && fragment.key && time - self.start >= self.target - HNS_PER_SEC / 1000 {
            self.close(time)?;
        }
        if !self.open {
            let path = self.playlist.with_file_name(self.segment_name(self.done.len()));
            match &mut self.segments {
                Segments::Ts(sink) => match sink {
                    Some(sink) => sink.next_file(&path)?,
                    None => *sink = Some(TsSink::create(&path, &self.init)?),
                },
                Segments::Mp4 { out, .. } => *out = Some(BufWriter::with_capacity(1 << 20, File::create(&path)?)),
            }
            self.start = time;
            self.open = true;
        }
        let written = match &mut self.segments {
            Segments::Ts(Some(sink)) => {
                let before = sink.bytes();
                sink.fragment(fragment, data)?;
                sink.bytes() - before
            }
            Segments::Ts(None) => 0,
            Segments::Mp4 { out, sequence, base } => {
                let Some(out) = out else { return Ok(()) };
                *sequence += 1;
                let base = *base.get_or_insert(fragment.start);
                let mut moof = data[..fragment.moof_len].to_vec();
                moof[fragment.sequence_at..fragment.sequence_at + 4].copy_from_slice(&sequence.to_be_bytes());
                for &(at, timescale, _) in &fragment.times {
                    let time = u64::from_be_bytes(moof[at..at + 8].try_into().unwrap());
                    let time = time.saturating_sub(rescale(base, timescale).max(0) as u64);
                    moof[at..at + 8].copy_from_slice(&time.to_be_bytes());
                }
                out.write_all(&moof)?;
                out.write_all(&data[fragment.moof_len..])?;
                out.flush()?;
                (moof.len() + data.len() - fragment.moof_len) as u64
            }
        };
        self.bytes += written;
        self.end = self.end.max(fragment.end - base);
        Ok(())
    }

    /// Ends the segment being written at `at` (from the base).
    fn close(&mut self, at: i64) -> Result<()> {
        if !std::mem::take(&mut self.open) {
            return Ok(());
        }
        let seconds = (at - self.start).max(0) as f64 / HNS_PER_SEC as f64;
        match &mut self.segments {
            Segments::Ts(Some(sink)) => sink.flush()?,
            Segments::Ts(None) => return Ok(()),
            Segments::Mp4 { out, .. } => match out.take() {
                Some(mut out) => {
                    out.flush()?;
                    out.get_ref().sync_all()?;
                }
                None => return Ok(()),
            },
        }
        let name = self.segment_name(self.done.len());
        self.done.push((name, seconds));
        self.write_playlist(false)
    }

    fn write_playlist(&self, ended: bool) -> Result<()> {
        let longest = self.done.iter().map(|(_, s)| *s).fold(0f64, f64::max);
        let target = (longest.ceil() as u64).max(((self.target as f64) / HNS_PER_SEC as f64).ceil() as u64).max(1);
        let mut text = String::from("#EXTM3U\n");
        text += &format!("#EXT-X-VERSION:{}\n", if self.fmp4() { 7 } else { 3 });
        text += &format!("#EXT-X-TARGETDURATION:{target}\n");
        text += "#EXT-X-MEDIA-SEQUENCE:0\n";
        text += if ended { "#EXT-X-PLAYLIST-TYPE:VOD\n" } else { "#EXT-X-PLAYLIST-TYPE:EVENT\n" };
        text += "#EXT-X-INDEPENDENT-SEGMENTS\n";
        if self.fmp4() {
            text += &format!("#EXT-X-MAP:URI=\"{}_init.mp4\"\n", self.stem);
        }
        for (name, seconds) in &self.done {
            text += &format!("#EXTINF:{seconds:.6},\n{name}\n");
        }
        if ended {
            text += "#EXT-X-ENDLIST\n";
        }
        // Whole or not at all, for a player reading it meanwhile.
        let temp = self.playlist.with_extension("m3u8.tmp");
        std::fs::write(&temp, text)?;
        std::fs::rename(&temp, &self.playlist)?;
        Ok(())
    }

    /// Ends the last segment and the playlist; the bytes written.
    pub fn finish(mut self) -> Result<u64> {
        let end = self.end;
        self.close(end)?;
        if let Segments::Ts(Some(sink)) = std::mem::replace(&mut self.segments, Segments::Ts(None)) {
            sink.finish()?;
        }
        if self.done.is_empty() {
            return Err(Error::Unsupported("nothing was written".into()));
        }
        self.write_playlist(true)?;
        Ok(self.bytes)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "hls")]
    use std::io::{BufRead, BufReader, Write};
    use std::path::Path;
    use std::time::Duration;

    use crate::clock::HNS_PER_SEC;
    use crate::demuxer::open_demuxer;
    use crate::join::tests::{contents, scratch};
    use crate::join::{parts, Parts};
    use crate::{Container, PacketRecorder};

    /// Copies the test file `name` into the playlist `target`.
    fn write(name: &str, target: &Path, container: Container, segment: Duration) {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/demuxer/testdata").join(name);
        let mut demuxer = open_demuxer(&source).unwrap();
        let Parts { video, audio } = parts(&demuxer).unwrap();
        let builder = PacketRecorder::builder(&video, audio).file(target).container(container).fps(25);
        let mut recorder = builder.hls_segment(segment).metadata("title", "Segments").start().unwrap();
        while let Some(packet) = demuxer.read().unwrap() {
            recorder.write(&packet).unwrap();
        }
        recorder.finish().unwrap();
    }

    /// The segments a playlist lists and their seconds.
    fn segments(playlist: &str) -> Vec<(String, f64)> {
        let mut out = Vec::new();
        let mut length = None;
        for line in playlist.lines() {
            if let Some(value) = line.strip_prefix("#EXTINF:") {
                length = value.split(',').next().and_then(|v| v.parse().ok());
            } else if !line.starts_with('#') && !line.is_empty() {
                out.push((line.to_string(), length.take().unwrap()));
            }
        }
        out
    }

    /// Serves the files of `dir` over HTTP; the address of the server.
    #[cfg(feature = "hls")]
    fn serve(dir: &Path) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let dir = dir.to_path_buf();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let dir = dir.clone();
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    let name = line.split_whitespace().nth(1).unwrap_or("/").trim_start_matches('/').to_string();
                    loop {
                        let mut header = String::new();
                        if reader.read_line(&mut header).unwrap_or(0) == 0 || header.trim().is_empty() {
                            break;
                        }
                    }
                    let (status, body) = match std::fs::read(dir.join(&name)) {
                        Ok(body) => ("200 OK", body),
                        Err(_) => ("404 Not Found", Vec::new()),
                    };
                    let head =
                        format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                    let _ = stream.write_all(head.as_bytes()).and_then(|_| stream.write_all(&body));
                });
            }
        });
        format!("http://{address}")
    }

    #[test]
    fn writes_playlists_of_segments() {
        let dir = scratch("hls-out");
        let flv = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/demuxer/testdata/h264_aac.flv");
        let (pictures, keys, _, sound, _) = contents(&flv);
        for (sub, container) in [("ts", Container::Ts), ("fmp4", Container::Mp4Fragmented)] {
            let playlist = dir.join(sub).join("stream.m3u8");
            write("h264_aac.flv", &playlist, container, Duration::from_millis(500));
            let text = std::fs::read_to_string(&playlist).unwrap();
            assert!(text.contains("#EXT-X-PLAYLIST-TYPE:VOD") && text.ends_with("#EXT-X-ENDLIST\n"), "{sub}");
            let found = segments(&text);
            // A segment at every keyframe half a second on.
            assert!(found.len() >= 2 && found.len() <= keys, "{sub}: {} segments, {keys} keyframes", found.len());
            let total: f64 = found.iter().map(|(_, s)| s).sum();
            assert!((total - 2.0).abs() < 0.1, "{sub}: {total} s");
            // Each segment starts with a keyframe and the timeline goes on.
            let mut last = i64::MIN;
            let (mut seen_pictures, mut seen_sound) = (0, 0);
            for (name, _) in &found {
                let path = playlist.with_file_name(name);
                let mut data = std::fs::read(&path).unwrap();
                if container != Container::Ts {
                    data = [std::fs::read(playlist.with_file_name("stream_init.mp4")).unwrap(), data].concat();
                }
                let mut demuxer = crate::Demuxer::new(std::io::Cursor::new(data)).unwrap();
                let tracks = demuxer.tracks();
                let video = tracks.iter().find(|t| matches!(t.kind, crate::TrackKind::Video { .. })).unwrap().id;
                let mut first = true;
                while let Some(packet) = demuxer.read().unwrap() {
                    if packet.track == video {
                        assert!(!first || packet.keyframe, "{sub}: {name} starts without a keyframe");
                        if first {
                            assert!(packet.pts > last, "{sub}: {name} goes back in time");
                            last = packet.pts;
                        }
                        first = false;
                        seen_pictures += 1;
                    } else {
                        seen_sound += 1;
                    }
                }
            }
            assert_eq!(seen_pictures, pictures, "{sub}");
            assert!(seen_sound + 2 >= sound, "{sub}: {seen_sound} of {sound} audio packets");
            if container == Container::Ts {
                let first = playlist.with_file_name(&found[0].0);
                assert_eq!(open_demuxer(&first).unwrap().metadata()[0], ("title".into(), "Segments".into()));
            }
            // The crate's own HLS reader plays it through.
            #[cfg(feature = "hls")]
            {
                let url = format!("{}/stream.m3u8", serve(playlist.parent().unwrap()));
                let hls = crate::Hls::open(url).unwrap();
                assert!(!hls.is_live(), "{sub}");
                let mut demuxer = crate::Demuxer::new(hls).unwrap();
                let tracks = demuxer.tracks();
                let video = tracks.iter().find(|t| matches!(t.kind, crate::TrackKind::Video { .. })).unwrap().id;
                let (mut count, mut times) = (0, Vec::new());
                while let Some(packet) = demuxer.read().unwrap() {
                    if packet.track == video {
                        count += 1;
                        times.push(packet.pts);
                    }
                }
                assert_eq!(count, pictures, "{sub}: pictures read over HLS");
                let span = times.iter().max().unwrap() - times.iter().min().unwrap();
                assert!((span - (pictures as i64 - 1) * HNS_PER_SEC / 25).abs() < HNS_PER_SEC / 20, "{sub}: {span}");
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
