use super::*;
use crate::flac::encode::Md5;
use std::path::Path;

/// MD5 of a picture's visible samples, plane after plane, as the test
/// vectors list them: bytes for 8 bits, little-endian words for more.
fn md5(slot: &Slot) -> String {
    fn hash<P: Pixel>(pic: &Picture<P>, md5: &mut Md5) {
        for i in 0..3 {
            let (w, h) = pic.size(i);
            let p = &pic.planes[i];
            for y in 0..h {
                let row = &p.data[p.origin + y * p.stride..][..w];
                let bytes: Vec<u8> = if pic.bit_depth > 8 {
                    row.iter().flat_map(|s| (s.get() as u16).to_le_bytes()).collect()
                } else {
                    row.iter().map(|s| s.get() as u8).collect()
                };
                md5.update(&bytes);
            }
        }
    }
    let mut md5 = Md5::new();
    match slot {
        Slot::B8(p) => hash(p, &mut md5),
        Slot::B16(p) => hash(p, &mut md5),
    }
    md5.finish().iter().map(|b| format!("{b:02x}")).collect()
}

/// The frames of an IVF or WebM file.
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
    let mut decoder = Vp9Decoder::new();
    decoder.threads = threads;
    let mut out = Vec::new();
    for (i, packet) in packets.iter().enumerate() {
        let _ = decoder.decode(packet, i as i64);
        out.extend(decoder.shown.drain(..).map(|s| md5(&s)));
        while decoder.receive().is_some() {}
    }
    out
}

/// Short streams of another encoder and the MD5 of each picture another
/// decoder shows: 8-bit 4:2:0 at an odd size with hidden frames, lossless
/// 10-bit 4:4:4, and 12-bit 4:2:2.
const STREAMS: [(&[u8], &str); 3] = [
    (include_bytes!("testdata/clip.ivf"), include_str!("testdata/clip.md5")),
    (include_bytes!("testdata/lossless444.ivf"), include_str!("testdata/lossless444.md5")),
    (include_bytes!("testdata/12bit422.ivf"), include_str!("testdata/12bit422.md5")),
];

#[test]
fn decodes_streams_exactly() {
    for (data, md5s) in STREAMS {
        let packets: Vec<Vec<u8>> = crate::webp::vp8::tests::ivf(data).into_iter().map(<[u8]>::to_vec).collect();
        for threads in [1, 4] {
            assert_eq!(decode(&packets, threads), md5s.lines().collect::<Vec<_>>());
        }
    }
}

#[test]
fn gives_nv12_and_p010() {
    let packets = crate::webp::vp8::tests::ivf(STREAMS[0].0);
    let mut decoder = Vp9Decoder::new();
    let mut frames = Vec::new();
    for (i, p) in packets.iter().enumerate() {
        decoder.decode(p, i as i64).unwrap();
        frames.extend(std::iter::from_fn(|| decoder.receive()));
    }
    // Hidden frames come in superframes with shown ones: one picture each.
    assert_eq!(frames.len(), packets.len());
    for (i, f) in frames.iter().enumerate() {
        assert_eq!((f.width, f.height, f.stride(), f.bit_depth, f.time), (98, 62, 98, 8, i as i64));
        assert_eq!((f.luma().len(), f.chroma().len()), (98 * 62, 98 * 31));
    }
    // After a reset pictures wait for a keyframe.
    decoder.reset();
    decoder.decode(packets[1], 0).unwrap();
    assert!(decoder.receive().is_none());

    let packets = crate::webp::vp8::tests::ivf(STREAMS[2].0);
    decoder.decode(packets[0], 0).unwrap();
    let f = decoder.receive().unwrap();
    // 72x40 at 12 bits, chroma halved vertically, samples at the top.
    assert_eq!((f.width, f.height, f.stride(), f.bit_depth), (72, 40, 144, 12));
    assert_eq!((f.luma().len(), f.chroma().len()), (144 * 40, 144 * 20));
    assert!(f.luma().as_chunks::<2>().0.iter().all(|s| s[0] & 0x0f == 0));
}

/// Decodes every test vector in `VP9_VECTORS` and compares each shown
/// picture with the MD5 in the `.md5` file next to it.
#[test]
#[ignore]
fn test_vectors() {
    let dir = std::env::var("VP9_VECTORS").expect("VP9_VECTORS");
    let only = std::env::var("VP9_ONLY").unwrap_or_default();
    let threads = std::env::var("VP9_THREADS").map_or(usize::MAX, |t| t.parse().unwrap());
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| (n.ends_with(".webm") || n.ends_with(".ivf")) && n.contains(&only))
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
        let group = name.split('-').take(3).collect::<Vec<_>>().join("-");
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

/// Decodes the test vectors in `VP9_VECTORS` with random bytes changed,
/// and every stream in `VP9_INVALID`, which must not panic.
#[test]
#[ignore]
fn damaged_streams() {
    let dir = std::env::var("VP9_VECTORS").expect("VP9_VECTORS");
    let rounds: u64 = std::env::var("VP9_ROUNDS").map_or(3, |r| r.parse().unwrap());
    let mut names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| (n.ends_with(".webm") || n.ends_with(".ivf")) && Path::new(&dir).join(format!("{n}.md5")).exists())
        .collect();
    names.sort();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed >> 33
    };
    for name in &names {
        let mut clean = packets(&Path::new(&dir).join(name));
        clean.truncate(60);
        for round in 0..rounds {
            let mut damaged = clean.clone();
            for p in damaged.iter_mut().take(40) {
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
            let run = std::panic::catch_unwind(|| decode(&damaged, 1 + round as usize));
            assert!(run.is_ok(), "{name} round {round} panics");
        }
    }
    if let Ok(dir) = std::env::var("VP9_INVALID") {
        for e in std::fs::read_dir(&dir).unwrap() {
            let path = e.unwrap().path();
            if path.extension().is_some_and(|x| x == "webm" || x == "ivf") {
                let packets = packets(&path);
                assert!(std::panic::catch_unwind(|| decode(&packets, usize::MAX)).is_ok(), "{}", path.display());
            }
        }
    }
}
