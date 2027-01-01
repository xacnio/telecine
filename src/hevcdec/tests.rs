use super::*;
use crate::bitstream::nal_units;

/// Annex B split into access units: one starts at the first slice of a
/// picture or at a parameter set, delimiter or prefix SEI after a slice.
pub(super) fn access_units(data: &[u8]) -> Vec<Vec<u8>> {
    let mut units = Vec::new();
    let mut unit = Vec::new();
    let mut slices = false;
    for nal in nal_units(data) {
        let kind = crate::hevc::nal_type(nal);
        let vcl = crate::hevc::is_vcl(kind);
        let first = vcl && nal.get(2).is_some_and(|b| b & 0x80 != 0);
        let opens = matches!(kind, 32..=35 | 39 | 41..=44 | 48..=55);
        if slices && (first || opens) {
            units.push(std::mem::take(&mut unit));
            slices = false;
        }
        slices |= vcl;
        unit.extend_from_slice(&[0, 0, 0, 1]);
        unit.extend_from_slice(nal);
    }
    if !unit.is_empty() {
        units.push(unit);
    }
    units
}

/// Decodes on `threads`, each picture's wavefront rows on `rows` of them
/// when given, checking the pictures' hashes into `verify`.
fn decode_with(data: &[u8], threads: usize, rows: Option<usize>, verify: Option<Arc<hash::Results>>) -> Result<Vec<Frame>> {
    decode_planar(data, threads, rows, verify, None)
}

/// [`decode_with`], the pictures also written to `planar` as reference
/// decoders write them.
fn decode_planar(
    data: &[u8],
    threads: usize,
    rows: Option<usize>,
    verify: Option<Arc<hash::Results>>,
    planar: Option<&mut Vec<u8>>,
) -> Result<Vec<Frame>> {
    let mut d = HevcDecoder::with_threads(threads)?;
    d.cpu.verify = verify;
    d.cpu.rows = rows;
    d.planar = planar.as_ref().map(|_| Vec::new());
    let mut frames = Vec::new();
    for (i, unit) in access_units(data).iter().enumerate() {
        d.decode(unit, i as i64)?;
        while let Some(f) = d.receive() {
            frames.push(f);
        }
    }
    d.flush()?;
    while let Some(f) = d.receive() {
        frames.push(f);
    }
    if let Some(out) = planar {
        *out = d.planar.take().unwrap_or_default();
    }
    Ok(frames)
}

/// FNV-1a over the output.
fn checksum(frames: &[Frame]) -> u64 {
    frames.iter().flat_map(|f| &f.data).fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// Streams of 10 pictures whose SEI messages carry the hash of each:
/// `a.265` 8-bit with B pictures, weighted prediction, transform skip and
/// wavefronts; `b.265` 10-bit with three slices, scaling lists and AMP.
const A: &[u8] = include_bytes!("testdata/a.265");
const B: &[u8] = include_bytes!("testdata/b.265");

#[test]
fn matches_the_picture_hashes() {
    for (data, sum) in [(A, 0x8a8e_4fb3_7181_4f7a), (B, 0x2f92_f7e6_a752_612e)] {
        for (threads, rows) in [(1, None), (4, None), (1, Some(3)), (3, Some(2))] {
            let results = Arc::new(hash::Results::default());
            let frames = decode_with(data, threads, rows, Some(results.clone())).unwrap();
            assert_eq!(frames.len(), 10);
            assert_eq!(results.matched.load(Ordering::Relaxed), 10);
            assert_eq!(results.failed.load(Ordering::Relaxed), 0);
            assert_eq!(checksum(&frames), sum, "{threads} threads, rows {rows:?}");
        }
    }
}

/// Three monochrome streams of 8 pictures put together as the colour
/// planes of one (`separate_colour_plane_flag`), the hashes of the three
/// in one SEI message.
#[test]
fn decodes_separate_colour_planes() {
    let data = include_bytes!("testdata/separate.265");
    for (threads, rows) in [(1, None), (4, None), (3, Some(2))] {
        let results = Arc::new(hash::Results::default());
        let frames = decode_with(data, threads, rows, Some(results.clone())).unwrap();
        assert_eq!(frames.len(), 8);
        assert_eq!(results.matched.load(Ordering::Relaxed), 8);
        assert_eq!(results.failed.load(Ordering::Relaxed), 0);
        assert_eq!(checksum(&frames), 0xdf4e_b1ab_93dd_daba, "{threads} threads");
    }
}

/// The hardware decoders' test streams; the sums are of output checked
/// sample for sample against another decoder.
#[test]
fn decodes_the_streams_of_the_hardware_tests() {
    let streams: [(&[u8], u64); 4] = [
        (include_bytes!("../hwdec/testdata/c.265"), 0x5a85_6a29_c88c_8a65),
        (include_bytes!("../hwdec/testdata/d.265"), 0x12db_2a8b_c208_a07a),
        (include_bytes!("../hwdec/testdata/g.265"), 0x4f04_e550_9a6a_697e),
        (include_bytes!("../hwdec/testdata/h.265"), 0x2e8a_1b99_d177_af14),
    ];
    for (i, (data, sum)) in streams.into_iter().enumerate() {
        let frames = decode_with(data, threads(), None, None).unwrap();
        assert_eq!(frames.len(), 12);
        assert_eq!(checksum(&frames), sum, "stream {i}");
    }
}

/// Panics on decoding threads so far; they are caught, so this counts them.
static PANICS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[test]
fn survives_damaged_streams() {
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if std::thread::current().name().is_some_and(|n| n.starts_with("hevc decode")) {
                PANICS.fetch_add(1, Ordering::Relaxed);
            }
            previous(info);
        }));
    });
    let mut seed = 1u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed >> 8
    };
    for round in 0..200 {
        let mut data = if round % 2 == 0 { A.to_vec() } else { B.to_vec() };
        let len = data.len() as u32;
        for _ in 0..1 + round % 8 {
            let at = (next() % len) as usize;
            data[at] = next() as u8;
        }
        if round % 5 == 0 {
            data.truncate((next() % len) as usize);
        }
        let _ = decode_with(&data, 2, Some(2), None);
    }
    assert_eq!(PANICS.load(Ordering::Relaxed), 0);
}

/// Appends the visible part of a picture to `out` the way reference
/// decoders write it: each plane at full resolution, 8-bit samples, or
/// 16-bit little-endian when either plane has more bits; monochrome as
/// luma alone.
pub(super) fn planar(pic: &Picture, shown: Shown, (depth_y, depth_c): (u32, u32), out: &mut Vec<u8>) {
    let (x, y, w, h) = shown.area;
    let (x, y, w, h) = (x as usize, y as usize, (w as usize).min(pic.width), (h as usize).min(pic.height));
    let wide = depth_y > 8 || depth_c > 8;
    let mut write = |data: &[u16], stride: usize, (x, y, w, h): (usize, usize, usize, usize)| {
        for row in data.chunks_exact(stride).skip(y).take(h) {
            for &v in &row[x..x + w] {
                if wide {
                    out.extend_from_slice(&v.to_le_bytes());
                } else {
                    out.push(v as u8);
                }
            }
        }
    };
    write(pic.luma_rows(), pic.width, (x, y, w, h));
    let (c, cw, _, [cb, cr]) = pic.shown_chroma();
    if c.planes {
        let area = (x >> c.sx, y >> c.sy, w >> c.sx, h >> c.sy);
        write(cb, cw, area);
        write(cr, cw, area);
    }
}

/// Every `.bit` or `.bin` under `TC_HEVC_CONFORMANCE` (a folder of the
/// conformance packages, one folder each), checked against the picture
/// hashes of its SEI messages and the MD5 of the whole output, where its
/// package has one. `TC_HEVC_ONLY` picks streams by name, `TC_HEVC_ROWS`
/// sets the threads for wavefront rows.
#[test]
#[ignore]
fn conformance() {
    let dir = std::path::PathBuf::from(std::env::var("TC_HEVC_CONFORMANCE").expect("TC_HEVC_CONFORMANCE"));
    let only = std::env::var("TC_HEVC_ONLY").ok();
    let rows = std::env::var("TC_HEVC_ROWS").ok().and_then(|r| r.parse().ok());
    let mut streams = Vec::new();
    let mut stack = vec![dir];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|e| e == "bit" || e == "bin") {
                streams.push(p);
            }
        }
    }
    streams.retain(|p| only.as_ref().is_none_or(|o| p.to_string_lossy().contains(o.as_str())));
    streams.sort();
    let (mut passed, mut failed, mut refused) = (Vec::new(), Vec::new(), Vec::new());
    for path in streams {
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let data = std::fs::read(&path).unwrap();
        let results = Arc::new(hash::Results::default());
        let started = std::time::Instant::now();
        let mut raw = Vec::new();
        let frames = match decode_planar(&data, threads(), rows, Some(results.clone()), Some(&mut raw)) {
            Ok(f) => f,
            Err(Error::Unsupported(why)) => {
                println!("{name}: refused, {why}");
                refused.push(name);
                continue;
            }
            Err(e) => {
                println!("{name}: {e}");
                failed.push(name);
                continue;
            }
        };
        let took = started.elapsed();
        let matched = results.matched.load(Ordering::Relaxed);
        let bad = results.failed.load(Ordering::Relaxed);
        let unchecked = results.unchecked.load(Ordering::Relaxed);
        // The MD5 of the output file, where the package gives one.
        let (file_md5, rgb) = output_md5(path.parent().unwrap()).unzip();
        if rgb == Some(true) && !frames.is_empty() {
            // Written as R, G, B from the coded G, B, R planes of 4:4:4.
            let plane = raw.len() / frames.len() / 3;
            raw = raw.chunks_exact(3 * plane).flat_map(|f| [&f[2 * plane..], &f[..plane], &f[plane..2 * plane]].concat()).collect();
        }
        let ours = hash::md5(&raw).iter().map(|b| format!("{b:02x}")).collect::<String>();
        let file_ok = file_md5.as_ref().map(|m| *m == ours);
        let ok = bad == 0 && (matched > 0 || file_ok == Some(true)) && file_ok != Some(false);
        println!(
            "{name}: {} frames, hashes {matched} ok {bad} bad {unchecked} none, file md5 {}, {:.0?}",
            frames.len(),
            match file_ok {
                Some(true) => "ok",
                Some(false) => "DIFFERS",
                None => "-",
            },
            took
        );
        if ok { passed.push(name) } else { failed.push(name) }
    }
    println!("passed {}, failed {}, refused {}", passed.len(), failed.len(), refused.len());
    println!("failed: {failed:?}");
    println!("refused: {refused:?}");
    assert!(failed.is_empty());
}

/// The MD5 of the decoded pictures a conformance package in `folder`
/// lists: the one named after a picture file, else the one in a file
/// named for them; and whether that file is RGB.
fn output_md5(folder: &std::path::Path) -> Option<(String, bool)> {
    let lower = |p: &std::path::PathBuf| p.file_name().unwrap().to_string_lossy().to_lowercase();
    let listing = |p: &std::path::PathBuf| {
        p.extension().is_some_and(|e| e == "md5") || (lower(p).contains("md5") && lower(p).ends_with(".txt"))
    };
    let md5s: Vec<_> = std::fs::read_dir(folder).unwrap().flatten().map(|e| e.path()).filter(listing).collect();
    let hex = |w: &str| w.len() == 32 && w.chars().all(|c| c.is_ascii_hexdigit());
    for p in &md5s {
        let text = String::from_utf8_lossy(&std::fs::read(p).ok()?).into_owned();
        let words: Vec<&str> = text.split_whitespace().collect();
        for pair in words.windows(2) {
            let name = pair[1].trim_start_matches('*').to_lowercase();
            if hex(pair[0]) && [".yuv", ".gbr", ".rgb"].iter().any(|e| name.ends_with(e)) {
                return Some((pair[0].to_lowercase(), name.ends_with(".rgb")));
            }
        }
    }
    let listed = md5s.iter().find(|p| lower(p).contains("yuv"));
    let listed = listed.or_else(|| md5s.iter().find(|p| !lower(p).contains("_bit")))?;
    let text = std::fs::read(listed).ok()?;
    String::from_utf8_lossy(&text).split_whitespace().find(|w| hex(w)).map(|w| (w.to_lowercase(), false))
}

/// Decodes the HEVC in the file `TC_HEVC_SPEED` (MPEG-TS, MP4 or MKV) as
/// a player would and prints the rate; `TC_HEVC_THREADS` sets the threads,
/// `TC_HEVC_ROWS` those for wavefront rows.
#[test]
#[ignore]
fn decodes_fast_enough() {
    use crate::{Demuxer, TrackKind};
    let path = std::env::var("TC_HEVC_SPEED").expect("TC_HEVC_SPEED");
    let mut units = Vec::new();
    let mut config = Vec::new();
    if path.ends_with(".265") || path.ends_with(".hevc") || path.ends_with(".bit") {
        let data = std::fs::read(&path).unwrap();
        units = access_units(&data).into_iter().enumerate().map(|(i, u)| (u, i as i64)).collect();
    } else {
        let mut demuxer = Demuxer::new(std::io::BufReader::new(std::fs::File::open(path).unwrap())).unwrap();
        let track = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).unwrap().clone();
        config = track.config.clone();
        while let Some(packet) = demuxer.read().unwrap() {
            if packet.track == track.id {
                units.push((packet.data.to_vec(), packet.pts));
            }
        }
    }
    let threads = std::env::var("TC_HEVC_THREADS").ok().and_then(|t| t.parse().ok()).unwrap_or_else(threads);
    for round in 0..3 {
        let mut d = HevcDecoder::with_threads(threads).unwrap();
        d.cpu.rows = std::env::var("TC_HEVC_ROWS").ok().and_then(|r| r.parse().ok());
        if !config.is_empty() {
            d.configure(&config).unwrap();
        }
        let started = std::time::Instant::now();
        let mut frames = 0;
        for (data, time) in &units {
            d.decode(data, *time).unwrap();
            while d.receive().is_some() {
                frames += 1;
            }
        }
        d.flush().unwrap();
        while d.receive().is_some() {
            frames += 1;
        }
        let took = started.elapsed();
        println!("round {round}: {frames} frames in {took:.2?}, {:.1} fps", frames as f64 / took.as_secs_f64());
    }
}
