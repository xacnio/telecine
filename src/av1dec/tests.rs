use super::*;
use crate::flac::encode::Md5;
use std::path::Path;

/// MD5 of a picture's visible samples, plane after plane, as the test
/// vectors list them: bytes for 8 bits, little-endian words for more.
/// Monochrome pictures count as 4:2:0 with grey chroma.
fn md5(pic: &Pic) -> String {
    fn hash<P: Pixel>(pic: &Picture<P>, md5: &mut Md5) {
        let bytes = |v: &mut dyn Iterator<Item = i32>| -> Vec<u8> {
            if pic.bit_depth > 8 { v.flat_map(|s| (s as u16).to_le_bytes()).collect() } else { v.map(|s| s as u8).collect() }
        };
        for i in 0..3 {
            if pic.mono && i > 0 {
                let (w, h) = (pic.width.div_ceil(2), pic.height.div_ceil(2));
                let grey = 1 << (pic.bit_depth - 1);
                for _ in 0..h {
                    md5.update(&bytes(&mut std::iter::repeat_n(grey, w)));
                }
                continue;
            }
            let (w, h) = pic.size(i);
            let p = &pic.planes[i];
            for y in 0..h {
                md5.update(&bytes(&mut p.data[y * p.stride..][..w].iter().map(|s| s.get())));
            }
        }
    }
    let mut md5 = Md5::new();
    match pic {
        Pic::B8(p) => hash(p, &mut md5),
        Pic::B16(p) => hash(p, &mut md5),
    }
    md5.finish().iter().map(|b| format!("{b:02x}")).collect()
}

/// The temporal units of an IVF, WebM or Matroska file.
fn packets(path: &Path) -> Vec<Vec<u8>> {
    let data = std::fs::read(path).unwrap();
    if data.starts_with(b"DKIF") {
        return crate::webp::vp8::tests::ivf(&data).into_iter().map(<[u8]>::to_vec).collect();
    }
    let mut demuxer = crate::demuxer::Demuxer::open(std::fs::File::open(path).unwrap()).unwrap();
    let track = demuxer.tracks().iter().find(|t| matches!(t.kind, crate::TrackKind::Video { .. })).unwrap().id;
    let mut packets = Vec::new();
    while let Ok(Some(packet)) = demuxer.read() {
        if packet.track == track {
            packets.push(packet.data.to_vec());
        }
    }
    packets
}

/// MD5s of the pictures a stream shows.
fn decode(packets: &[Vec<u8>], threads: usize) -> Vec<String> {
    let mut decoder = Av1Decoder::new();
    decoder.threads = threads;
    let mut out = Vec::new();
    for (i, packet) in packets.iter().enumerate() {
        let _ = decoder.decode(packet, i as i64);
        out.extend(decoder.shown.drain(..).map(|s| md5(&s)));
        while decoder.receive().is_some() {}
    }
    out
}

/// Short streams of other encoders and the MD5 of each picture another
/// decoder shows: 8-bit 4:2:0 at an odd size, monochrome, 10-bit 4:4:4
/// screen content, 12-bit 4:2:0, superres, film grain, intra block copy and
/// palettes, and 10-bit frames of changing sizes on scaled references.
const STREAMS: [(&[u8], &str); 8] = [
    (include_bytes!("testdata/odd.ivf"), include_str!("testdata/odd.md5")),
    (include_bytes!("testdata/gray.ivf"), include_str!("testdata/gray.md5")),
    (include_bytes!("testdata/screen444.ivf"), include_str!("testdata/screen444.md5")),
    (include_bytes!("testdata/12bit.ivf"), include_str!("testdata/12bit.md5")),
    (include_bytes!("testdata/superres.ivf"), include_str!("testdata/superres.md5")),
    (include_bytes!("testdata/grain.ivf"), include_str!("testdata/grain.md5")),
    (include_bytes!("testdata/intrabc.ivf"), include_str!("testdata/intrabc.md5")),
    (include_bytes!("testdata/resize.ivf"), include_str!("testdata/resize.md5")),
];

fn ivf(data: &[u8]) -> Vec<Vec<u8>> {
    crate::webp::vp8::tests::ivf(data).into_iter().map(<[u8]>::to_vec).collect()
}

#[test]
fn decodes_streams_exactly() {
    for (data, md5s) in STREAMS {
        let packets = ivf(data);
        for threads in [1, 4] {
            assert_eq!(decode(&packets, threads), md5s.lines().collect::<Vec<_>>());
        }
    }
}

/// The samples of a shown picture at `(x, y)` of `plane`.
fn sample(pic: &Pic, plane: usize, x: usize, y: usize) -> i32 {
    match pic {
        Pic::B8(p) => p.planes[plane].data[y * p.planes[plane].stride + x].get(),
        Pic::B16(p) => p.planes[plane].data[y * p.planes[plane].stride + x].get(),
    }
}

#[test]
fn gives_nv12_and_p010() {
    // 97x61: shown as 96x60, the planes padded to even sizes.
    let mut decoder = Av1Decoder::new();
    for (i, packet) in ivf(STREAMS[0].0).iter().enumerate() {
        decoder.decode(packet, i as i64).unwrap();
        let pic = decoder.shown.pop().unwrap();
        let f = decoder.receive().unwrap();
        assert_eq!((f.width, f.height, f.stride(), f.bit_depth, f.time), (96, 60, 98, 8, i as i64));
        assert_eq!((f.luma().len(), f.chroma().len()), (98 * 62, 98 * 31));
        for y in 0..61 {
            for x in 0..97 {
                assert_eq!(i32::from(f.luma()[y * 98 + x]), sample(&pic, 0, x, y));
            }
        }
        for y in 0..31 {
            for x in 0..49 {
                let uv = &f.chroma()[y * 98 + x * 2..];
                assert_eq!([uv[0], uv[1]].map(i32::from), [sample(&pic, 1, x, y), sample(&pic, 2, x, y)]);
            }
        }
    }
    // Monochrome: grey chroma.
    decoder.reset();
    decoder.decode(&ivf(STREAMS[1].0)[0], 0).unwrap();
    let f = decoder.receive().unwrap();
    assert!(f.chroma().iter().all(|&c| c == 128));
    // 12 bits: P010, the samples at the top.
    decoder.reset();
    decoder.decode(&ivf(STREAMS[3].0)[0], 0).unwrap();
    let pic = decoder.shown.pop().unwrap();
    let f = decoder.receive().unwrap();
    assert_eq!((f.width, f.height, f.stride(), f.bit_depth), (416, 240, 832, 12));
    for (i, s) in f.luma().as_chunks::<2>().0.iter().enumerate() {
        assert_eq!(i32::from(u16::from_le_bytes(*s) >> 4), sample(&pic, 0, i % 416, i / 416));
    }
    // After a reset pictures wait for a keyframe.
    decoder.reset();
    decoder.decode(&ivf(STREAMS[3].0)[1], 0).unwrap();
    assert!(decoder.receive().is_none());
}

/// Decodes every test vector in `AV1_VECTORS` and compares each shown
/// picture with the MD5 in the `.md5` file next to it.
#[test]
#[ignore]
fn test_vectors() {
    let dir = std::env::var("AV1_VECTORS").expect("AV1_VECTORS");
    let only = std::env::var("AV1_ONLY").unwrap_or_default();
    let threads = std::env::var("AV1_THREADS").map_or(usize::MAX, |t| t.parse().unwrap());
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| (n.ends_with(".webm") || n.ends_with(".ivf") || n.ends_with(".mkv")) && n.contains(&only))
        .collect();
    names.sort();
    let mut groups = std::collections::BTreeMap::<String, (usize, usize)>::new();
    let mut failed = Vec::new();
    for name in names {
        let path = Path::new(&dir).join(&name);
        let Ok(list) = std::fs::read_to_string(format!("{}.md5", path.display())) else { continue };
        let expected: Vec<&str> = list.lines().filter_map(|l| l.split_whitespace().next()).collect();
        let got = std::panic::catch_unwind(|| decode(&packets(&path), threads));
        let ok = match &got {
            Ok(got) => {
                let bad = (0..expected.len().max(got.len()))
                    .find(|&i| got.get(i).map(String::as_str) != expected.get(i).copied());
                if let Some(i) = bad {
                    failed.push(format!("{name}: frame {i} of {}/{}", got.len(), expected.len()));
                }
                bad.is_none()
            }
            Err(_) => {
                failed.push(format!("{name}: panic"));
                false
            }
        };
        let group = name.split('-').take(4).collect::<Vec<_>>().join("-");
        let entry = groups.entry(group).or_default();
        entry.0 += ok as usize;
        entry.1 += 1;
    }
    for (group, (ok, all)) in &groups {
        println!("{group}: {ok}/{all}");
    }
    for f in &failed {
        println!("FAIL {f}");
    }
    assert!(failed.is_empty(), "{} streams differ", failed.len());
}

/// The packets with some cut short, some bits flipped and some bytes changed.
fn damage(clean: &[Vec<u8>], seed: &mut u64) -> Vec<Vec<u8>> {
    let mut next = || {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    };
    let mut damaged = clean.to_vec();
    for p in damaged.iter_mut() {
        if p.is_empty() {
            continue;
        }
        match next() % 4 {
            0 => p.truncate(next() as usize % p.len()),
            1 => {
                for _ in 0..1 + next() % 4 {
                    let i = next() as usize % p.len();
                    p[i] ^= 1 << (next() % 8);
                }
            }
            2 => {
                let i = next() as usize % p.len();
                p[i] = next() as u8;
            }
            _ => {}
        }
    }
    damaged
}

#[test]
fn damaged_streams_dont_panic() {
    let mut seed = 1;
    for (data, _) in STREAMS {
        let clean = ivf(data);
        for round in 0..3 {
            decode(&damage(&clean, &mut seed), 1 + round);
        }
    }
}

/// Decodes the streams in `AV1_VECTORS` with random bytes changed, which
/// must not panic.
#[test]
#[ignore]
fn damaged_streams() {
    let dir = std::env::var("AV1_VECTORS").expect("AV1_VECTORS");
    let only = std::env::var("AV1_ONLY").unwrap_or_default();
    let rounds: u64 = std::env::var("AV1_ROUNDS").map_or(3, |r| r.parse().unwrap());
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| (n.ends_with(".webm") || n.ends_with(".ivf") || n.ends_with(".mkv")) && n.contains(&only))
        .collect();
    names.sort();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut failed = Vec::new();
    for name in &names {
        let mut clean = packets(&Path::new(&dir).join(name));
        clean.truncate(30);
        for round in 0..rounds {
            let damaged = damage(&clean, &mut seed);
            if std::panic::catch_unwind(|| decode(&damaged, 1 + round as usize)).is_err() {
                failed.push(format!("{name} round {round}"));
            }
        }
    }
    assert!(failed.is_empty(), "panics: {failed:?}");
}

/// Decoding speed of the stream in `AV1_BENCH` on one thread and on all.
#[test]
#[ignore]
fn bench() {
    let packets = packets(Path::new(&std::env::var("AV1_BENCH").expect("AV1_BENCH")));
    for threads in [1, usize::MAX] {
        let mut decoder = Av1Decoder::new();
        decoder.threads = threads;
        let start = std::time::Instant::now();
        let mut frames = 0;
        for (i, packet) in packets.iter().enumerate() {
            decoder.decode(packet, i as i64).unwrap();
            decoder.shown.clear();
            while decoder.receive().is_some() {
                frames += 1;
            }
        }
        let s = start.elapsed().as_secs_f64();
        println!("threads {threads}: {frames} frames, {:.1} fps", frames as f64 / s);
    }
}

