//! Rewrites this crate's fragmented MP4 as a regular MP4 or MOV with the index
//! (`moov`) in front, which every player and editor reads and which seeks
//! fastest. Recording stays fragmented, so a crash still leaves a playable
//! file; this runs once the file is complete.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::demux::{self, children, u32_at};
use crate::error::{Error, Result};
use crate::mux::Boxes;
use crate::output::Container;

/// One track's samples, in decode order.
#[derive(Default)]
struct Table {
    first_time: Option<u64>,
    durations: Vec<u32>,
    sizes: Vec<u32>,
    offsets: Vec<i32>,
    keys: Vec<u32>,
    chunk_samples: Vec<u32>,
    chunk_offsets: Vec<u64>,
    /// Samples at the end the edit list leaves out: encoder padding.
    padding: u64,
}

impl Table {
    fn duration(&self) -> u64 {
        self.durations.iter().map(|&d| d as u64).sum()
    }

    /// Where the last picture ends in composition time. With B-frames that is
    /// past the decode duration by the reorder delay.
    fn end(&self) -> u64 {
        let mut t = 0i64;
        let mut end = 0i64;
        for (i, &d) in self.durations.iter().enumerate() {
            let offset = self.offsets.get(i).copied().unwrap_or(0) as i64;
            end = end.max(t + offset + d as i64);
            t += d as i64;
        }
        end.max(0) as u64
    }
}

/// A run of one track's samples, copied as a whole.
struct Chunk {
    track: u32,
    src: u64,
    len: u64,
}

/// The `ftyp` QuickTime players expect.
pub(crate) fn qt_ftyp() -> Vec<u8> {
    let mut b = Boxes::default();
    let ftyp = b.open(b"ftyp");
    b.raw(b"qt  ");
    b.u32(0x200);
    b.raw(b"qt  ");
    b.close(ftyp);
    b.data
}

/// `init` with its PCM sample entries (`ipcm`, `fpcm`) as QuickTime has
/// them: `lpcm` in a version 2 sound description, a frame a packet.
pub(crate) fn qt_pcm(init: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(init.len());
    for (kind, _, item) in children(init) {
        match &kind {
            b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" => {
                let body = qt_pcm(&item[8..]);
                out.extend_from_slice(&(body.len() as u32 + 8).to_be_bytes());
                out.extend_from_slice(&kind);
                out.extend_from_slice(&body);
            }
            b"stsd" if item.len() >= 16 => {
                let mut body = item[8..16].to_vec();
                for (kind, _, entry) in children(&item[16..]) {
                    match (&kind, lpcm(entry)) {
                        (b"ipcm" | b"fpcm", Some(lpcm)) => body.extend_from_slice(&lpcm),
                        _ => body.extend_from_slice(entry),
                    }
                }
                out.extend_from_slice(&(body.len() as u32 + 8).to_be_bytes());
                out.extend_from_slice(b"stsd");
                out.extend_from_slice(&body);
            }
            _ => out.extend_from_slice(item),
        }
    }
    out
}

/// An `lpcm` sound description for an `ipcm` or `fpcm` entry.
fn lpcm(entry: &[u8]) -> Option<Vec<u8>> {
    let channels = u16::from_be_bytes(entry.get(24..26)?.try_into().ok()?) as u32;
    let rate = u32_at(entry, 32)? >> 16;
    let pcmc = demux::find(entry.get(36..)?, b"pcmC")?;
    let (little, bits) = (pcmc.get(12)? & 1 != 0, *pcmc.get(13)? as u32);
    let float = entry.get(4..8)? == b"fpcm";
    // Float, big endian, signed integer, packed.
    let flags = float as u32 | (!little as u32) << 1 | ((!float && bits > 8) as u32) << 2 | 8;
    let mut b = Boxes::default();
    let lpcm = b.open(b"lpcm");
    b.zeros(6);
    b.u16(1);
    b.u16(2);
    b.zeros(6);
    b.u16(3);
    b.u16(16);
    b.u16(0xfffe);
    b.u16(0);
    b.u32(0x0001_0000);
    b.u32(72);
    b.u64((rate as f64).to_bits());
    b.u32(channels);
    b.u32(0x7f00_0000);
    b.u32(bits);
    b.u32(flags);
    b.u32(bits / 8 * channels);
    b.u32(1);
    b.close(lpcm);
    Some(b.data)
}

/// Bytes of a frame of an `lpcm` track in `stsd`, whose samples the
/// tables list one frame each.
fn lpcm_frame(stsd: &[u8]) -> Option<u32> {
    let entry = children(stsd.get(16..)?).next()?.2;
    (entry.get(4..8)? == b"lpcm" && u32_at(entry, 68)? == 1).then(|| u32_at(entry, 64)).flatten().filter(|&b| b > 0)
}

/// Writes `src`, a fragmented MP4 from this crate, to `dst` as a regular file,
/// its edit lists leaving out `padding`, `(track, samples)` at the end of
/// tracks. Returns its size.
pub(crate) fn progressive(src: &mut File, dst: &Path, container: Container, padding: &[(u32, u64)]) -> Result<u64> {
    let scanned = demux::scan(src)?;
    let mut ftyp = None;
    let mut moov = None;
    for (kind, _, item) in children(&scanned.init) {
        match &kind {
            b"ftyp" => ftyp = Some(item.to_vec()),
            b"moov" => moov = Some(item),
            _ => {}
        }
    }
    let moov = moov.ok_or(Error::Unsupported("no moov in the file".into()))?;
    let ftyp = match container {
        Container::Mov | Container::MovFragmented => qt_ftyp(),
        _ => ftyp.unwrap_or_default(),
    };

    let mut tables: HashMap<u32, Table> = HashMap::new();
    let mut chunks = Vec::new();
    for found in &scanned.fragments {
        let runs = demux::runs(&found.fragment.data).ok_or(Error::Unsupported("a fragment this crate can't read".into()))?;
        for run in runs {
            if run.samples.is_empty() {
                continue;
            }
            let table = tables.entry(run.track).or_default();
            table.first_time.get_or_insert(run.time);
            let len: u64 = run.samples.iter().map(|s| s.size as u64).sum();
            for sample in &run.samples {
                table.durations.push(sample.duration);
                table.sizes.push(sample.size);
                table.offsets.push(sample.offset);
                if sample.key {
                    table.keys.push(table.sizes.len() as u32);
                }
            }
            table.chunk_samples.push(run.samples.len() as u32);
            chunks.push(Chunk { track: run.track, src: found.moof_at + run.data_offset, len });
        }
    }
    for &(track, samples) in padding {
        if let Some(table) = tables.get_mut(&track) {
            table.padding = samples.min(table.duration());
        }
    }
    let data_len: u64 = chunks.iter().map(|c| c.len).sum();
    let mdat_header = if data_len + 8 > u32::MAX as u64 { 16 } else { 8 };

    // Sizes don't depend on offset values, so lay out once, then fill them in.
    let mut co64 = false;
    let place = |tables: &mut HashMap<u32, Table>, start: u64| {
        for table in tables.values_mut() {
            table.chunk_offsets.clear();
        }
        let mut at = start;
        for chunk in &chunks {
            tables.get_mut(&chunk.track).unwrap().chunk_offsets.push(at);
            at += chunk.len;
        }
    };
    place(&mut tables, 0);
    let mut size = rebuild(&moov[8..], &tables, co64)?.len() as u64;
    if ftyp.len() as u64 + size + mdat_header + data_len > u32::MAX as u64 {
        co64 = true;
        size = rebuild(&moov[8..], &tables, co64)?.len() as u64;
    }
    let data_start = ftyp.len() as u64 + size + mdat_header;
    place(&mut tables, data_start);
    let moov = rebuild(&moov[8..], &tables, co64)?;

    let mut out = BufWriter::with_capacity(4 << 20, File::create(dst)?);
    out.write_all(&ftyp)?;
    out.write_all(&moov)?;
    if mdat_header == 16 {
        out.write_all(&1u32.to_be_bytes())?;
        out.write_all(b"mdat")?;
        out.write_all(&(data_len + 16).to_be_bytes())?;
    } else {
        out.write_all(&((data_len + 8) as u32).to_be_bytes())?;
        out.write_all(b"mdat")?;
    }
    for chunk in &chunks {
        src.seek(SeekFrom::Start(chunk.src))?;
        let copied = std::io::copy(&mut Read::take(&mut *src, chunk.len), &mut out)?;
        if copied != chunk.len {
            return Err(Error::Unsupported("the file ended inside a fragment".into()));
        }
    }
    out.flush()?;
    out.get_ref().sync_all()?;
    Ok(data_start + data_len)
}

fn bad() -> Error {
    Error::Unsupported("an MP4 header this crate can't rewrite".into())
}

/// The `moov` with filled sample tables, durations and edits, and no `mvex`.
fn rebuild(body: &[u8], tables: &HashMap<u32, Table>, co64: bool) -> Result<Vec<u8>> {
    let mvhd = children(body).find(|(kind, ..)| kind == b"mvhd").ok_or_else(bad)?.2;
    let long = mvhd.get(8) == Some(&1);
    let mut movie_scale = u32_at(mvhd, if long { 28 } else { 20 }).ok_or_else(bad)?.max(1);
    let empty = Table::default();
    // Edits that end a track's sound count in its samples, not milliseconds.
    for (kind, _, trak) in children(body) {
        if &kind == b"trak"
            && let Some(scale) = padded_scale(&trak[8..], tables)
        {
            movie_scale = scale;
            break;
        }
    }

    let mut traks = Vec::new();
    let mut movie_duration = 0u64;
    for (kind, _, trak) in children(body) {
        if &kind != b"trak" {
            continue;
        }
        let (bytes, duration) = rebuild_trak(&trak[8..], tables, &empty, movie_scale, co64)?;
        movie_duration = movie_duration.max(duration);
        traks.push(bytes);
    }

    let mut b = Boxes::default();
    let moov = b.open(b"moov");
    let mut traks = traks.into_iter();
    for (kind, _, item) in children(body) {
        match &kind {
            b"mvhd" => {
                let mut mvhd = patch_duration(item, if long { 32 } else { 24 }, long, movie_duration);
                let at = if long { 28 } else { 20 };
                mvhd[at..at + 4].copy_from_slice(&movie_scale.to_be_bytes());
                b.raw(&mvhd)
            }
            b"trak" => b.raw(&traks.next().unwrap()),
            b"mvex" => {}
            _ => b.raw(item),
        }
    }
    b.close(moov);
    Ok(b.data)
}

/// Sets a version-0 (32-bit) or version-1 (64-bit) duration field at `at`.
fn patch_duration(item: &[u8], at: usize, long: bool, duration: u64) -> Vec<u8> {
    let mut item = item.to_vec();
    if long {
        item[at..at + 8].copy_from_slice(&duration.to_be_bytes());
    } else {
        item[at..at + 4].copy_from_slice(&(duration.min(u32::MAX as u64) as u32).to_be_bytes());
    }
    item
}

fn rescale(value: u64, from: u32, to: u32) -> u64 {
    (value as u128 * to as u128 / from.max(1) as u128) as u64
}

/// The media timescale of a track whose padding an edit hides.
fn padded_scale(trak: &[u8], tables: &HashMap<u32, Table>) -> Option<u32> {
    let tkhd = children(trak).find(|(kind, ..)| kind == b"tkhd")?.2;
    let id = u32_at(tkhd, if tkhd.get(8) == Some(&1) { 28 } else { 20 })?;
    tables.get(&id).filter(|t| t.padding > 0)?;
    let mdia = children(trak).find(|(kind, ..)| kind == b"mdia")?.2;
    let mdhd = children(&mdia[8..]).find(|(kind, ..)| kind == b"mdhd")?.2;
    u32_at(mdhd, if mdhd.get(8) == Some(&1) { 28 } else { 20 }).filter(|&s| s > 0)
}

/// A track with its tables, and its duration in the movie timescale.
fn rebuild_trak(
    body: &[u8],
    tables: &HashMap<u32, Table>,
    empty: &Table,
    movie_scale: u32,
    co64: bool,
) -> Result<(Vec<u8>, u64)> {
    let tkhd = children(body).find(|(kind, ..)| kind == b"tkhd").ok_or_else(bad)?.2;
    let long_tkhd = tkhd.get(8) == Some(&1);
    let id = u32_at(tkhd, if long_tkhd { 28 } else { 20 }).ok_or_else(bad)?;
    let table = tables.get(&id).unwrap_or(empty);
    let mdhd = children(body)
        .find(|(kind, ..)| kind == b"mdia")
        .and_then(|(_, _, mdia)| children(&mdia[8..]).find(|(kind, ..)| kind == b"mdhd"))
        .ok_or_else(bad)?
        .2;
    let long_mdhd = mdhd.get(8) == Some(&1);
    let scale = u32_at(mdhd, if long_mdhd { 28 } else { 20 }).ok_or_else(bad)?.max(1);
    let media_duration = table.duration();

    // The fragments' edit (the B-frame and encoder delay, a cut's start)
    // counts from time 0; the tables here start at the first fragment's time.
    // A track that starts after the edit's time gets an empty edit first.
    let media_time = children(body)
        .find(|(kind, ..)| kind == b"edts")
        .and_then(|(_, _, edts)| children(&edts[8..]).find(|(kind, ..)| kind == b"elst"))
        .and_then(|(_, _, elst)| match elst.get(8)? {
            0 => Some(u32_at(elst, 20)? as i32 as i64),
            _ => Some(u64::from_be_bytes(elst.get(24..32)?.try_into().ok()?) as i64),
        });
    let first = table.first_time.unwrap_or(0);
    let skip = media_time.unwrap_or(0).max(0) as u64;
    let lead = rescale(first.saturating_sub(skip), scale, movie_scale);
    let start = skip.saturating_sub(first);
    let shown = table.end().saturating_sub(start).saturating_sub(table.padding);
    let duration = lead + rescale(shown, scale, movie_scale);

    let mut b = Boxes::default();
    let trak = b.open(b"trak");
    for (kind, _, item) in children(body) {
        match &kind {
            b"tkhd" => {
                b.raw(&patch_duration(item, if long_tkhd { 36 } else { 28 }, long_tkhd, duration));
                if media_time.is_some() || lead > 0 || table.padding > 0 {
                    edts(&mut b, lead, rescale(shown, scale, movie_scale), start as i64);
                }
            }
            b"edts" => {}
            b"mdia" => b.raw(&rebuild_mdia(&item[8..], table, media_duration, co64)?),
            _ => b.raw(item),
        }
    }
    b.close(trak);
    Ok((b.data, duration))
}

fn edts(b: &mut Boxes, lead: u64, shown: u64, media_time: i64) {
    let edts = b.open(b"edts");
    let long = lead > u32::MAX as u64 || shown > u32::MAX as u64;
    let elst = b.full(b"elst", long as u8, 0);
    b.u32(1 + (lead > 0) as u32);
    let entry = |b: &mut Boxes, duration: u64, time: i64| {
        if long {
            b.u64(duration);
            b.u64(time as u64);
        } else {
            b.u32(duration as u32);
            b.i32(time as i32);
        }
        b.u32(0x0001_0000);
    };
    if lead > 0 {
        entry(b, lead, -1);
    }
    entry(b, shown, media_time);
    b.close(elst);
    b.close(edts);
}

fn rebuild_mdia(body: &[u8], table: &Table, duration: u64, co64: bool) -> Result<Vec<u8>> {
    let mut b = Boxes::default();
    let mdia = b.open(b"mdia");
    for (kind, _, item) in children(body) {
        match &kind {
            b"mdhd" => {
                let long = item.get(8) == Some(&1);
                let scale = u32_at(item, if long { 28 } else { 20 }).ok_or_else(bad)?;
                let language = item.get(if long { 40..42 } else { 28..30 }).ok_or_else(bad)?;
                let wide = duration > u32::MAX as u64;
                let mdhd = b.full(b"mdhd", wide as u8, 0);
                if wide {
                    b.zeros(16);
                    b.u32(scale);
                    b.u64(duration);
                } else {
                    b.zeros(8);
                    b.u32(scale);
                    b.u32(duration as u32);
                }
                b.raw(language);
                b.u16(0);
                b.close(mdhd);
            }
            b"minf" => {
                let minf = b.open(b"minf");
                for (kind, _, item) in children(&item[8..]) {
                    if &kind == b"stbl" {
                        stbl(&mut b, &item[8..], table, co64);
                    } else {
                        b.raw(item);
                    }
                }
                b.close(minf);
            }
            _ => b.raw(item),
        }
    }
    b.close(mdia);
    Ok(b.data)
}

/// Run-length pairs of `values`.
fn runs<T: PartialEq + Copy>(values: &[T]) -> Vec<(u32, T)> {
    let mut out: Vec<(u32, T)> = Vec::new();
    for &value in values {
        match out.last_mut() {
            Some((count, last)) if *last == value => *count += 1,
            _ => out.push((1, value)),
        }
    }
    out
}

fn stbl(b: &mut Boxes, body: &[u8], table: &Table, co64: bool) {
    let stbl = b.open(b"stbl");
    let stsd = children(body).find(|(kind, ..)| kind == b"stsd").map(|(_, _, stsd)| stsd);
    if let Some(stsd) = stsd {
        b.raw(stsd);
    }
    if let Some(frame) = stsd.and_then(lpcm_frame) {
        pcm_tables(b, table, frame, co64);
        b.close(stbl);
        return;
    }

    let stts = b.full(b"stts", 0, 0);
    let durations = runs(&table.durations);
    b.u32(durations.len() as u32);
    for (count, duration) in durations {
        b.u32(count);
        b.u32(duration);
    }
    b.close(stts);

    if table.offsets.iter().any(|&o| o != 0) {
        let negative = table.offsets.iter().any(|&o| o < 0);
        let ctts = b.full(b"ctts", negative as u8, 0);
        let offsets = runs(&table.offsets);
        b.u32(offsets.len() as u32);
        for (count, offset) in offsets {
            b.u32(count);
            b.i32(offset);
        }
        b.close(ctts);
    }

    if table.keys.len() < table.sizes.len() {
        let stss = b.full(b"stss", 0, 0);
        b.u32(table.keys.len() as u32);
        for &key in &table.keys {
            b.u32(key);
        }
        b.close(stss);
    }

    let stsc = b.full(b"stsc", 0, 0);
    let mut entries: Vec<(u32, u32)> = Vec::new();
    for (i, &count) in table.chunk_samples.iter().enumerate() {
        if entries.last().is_none_or(|&(_, last)| last != count) {
            entries.push((i as u32 + 1, count));
        }
    }
    b.u32(entries.len() as u32);
    for (first, count) in entries {
        b.u32(first);
        b.u32(count);
        b.u32(1);
    }
    b.close(stsc);

    let stsz = b.full(b"stsz", 0, 0);
    match table.sizes.first() {
        Some(&size) if table.sizes.iter().all(|&s| s == size) => {
            b.u32(size);
            b.u32(table.sizes.len() as u32);
        }
        _ => {
            b.u32(0);
            b.u32(table.sizes.len() as u32);
            for &size in &table.sizes {
                b.u32(size);
            }
        }
    }
    b.close(stsz);

    chunk_offsets(b, table, co64);
    b.close(stbl);
}

fn chunk_offsets(b: &mut Boxes, table: &Table, co64: bool) {
    let offsets = b.full(if co64 { b"co64" } else { b"stco" }, 0, 0);
    b.u32(table.chunk_offsets.len() as u32);
    for &offset in &table.chunk_offsets {
        if co64 {
            b.u64(offset);
        } else {
            b.u32(offset as u32);
        }
    }
    b.close(offsets);
}

/// The tables of a QuickTime PCM track: a sample each frame of `frame`
/// bytes, the packets' frames in their chunks.
fn pcm_tables(b: &mut Boxes, table: &Table, frame: u32, co64: bool) {
    let mut sizes = table.sizes.iter();
    let chunks: Vec<u32> =
        table.chunk_samples.iter().map(|&n| sizes.by_ref().take(n as usize).map(|&s| s / frame).sum()).collect();
    let total: u32 = chunks.iter().sum();
    let stts = b.full(b"stts", 0, 0);
    b.u32(1);
    b.u32(total);
    b.u32(1);
    b.close(stts);
    let stsc = b.full(b"stsc", 0, 0);
    let mut entries: Vec<(u32, u32)> = Vec::new();
    for (i, &count) in chunks.iter().enumerate() {
        if entries.last().is_none_or(|&(_, last)| last != count) {
            entries.push((i as u32 + 1, count));
        }
    }
    b.u32(entries.len() as u32);
    for (first, count) in entries {
        b.u32(first);
        b.u32(count);
        b.u32(1);
    }
    b.close(stsc);
    let stsz = b.full(b"stsz", 0, 0);
    b.u32(frame);
    b.u32(total);
    b.close(stsz);
    chunk_offsets(b, table, co64);
}
