use super::*;

/// The video packets of a MOV or Matroska file, with its track.
fn packets(data: &[u8]) -> (crate::Track, Vec<Vec<u8>>) {
    let mut demuxer = crate::demuxer::Demuxer::open(std::io::Cursor::new(data.to_vec())).unwrap();
    let track = demuxer.tracks().iter().find(|t| matches!(t.kind, crate::TrackKind::Video { .. })).unwrap().clone();
    let mut packets = Vec::new();
    while let Some(packet) = demuxer.read().unwrap() {
        if packet.track == track.id {
            packets.push(packet.data.to_vec());
        }
    }
    (track, packets)
}

/// The visible samples of the decoded planes, Y then Cb then Cr.
fn visible(p: &Planes, h: &Header) -> Vec<u16> {
    let (w, rows) = (h.width as usize, h.height as usize);
    let cw = if h.full_chroma { w } else { w.div_ceil(2) };
    let mut out = Vec::new();
    for (i, plane) in p.planes.iter().enumerate() {
        let (stride, width) = if i == 0 { (p.strides[0], w) } else { (p.strides[1], cw) };
        for row in plane.chunks_exact(stride).take(rows) {
            out.extend_from_slice(&row[..width]);
        }
    }
    out
}

/// 70x50 422 HQ, 2 frames: five macroblocks across, slices of 4 and 1.
const HQ: &[u8] = include_bytes!("testdata/hq.mov");
/// 70x50 422 Proxy, 2 frames, slices of one macroblock, LT matrices.
const PROXY: &[u8] = include_bytes!("testdata/proxy.mov");
/// 48x32 4444 with 16-bit alpha, 2 frames.
const P4444: &[u8] = include_bytes!("testdata/4444.mov");
/// 48x32 4444 XQ with 8-bit alpha, 2 frames: its colours are 4444.mov's.
const XQ: &[u8] = include_bytes!("testdata/xq.mov");
/// 64x50 422 standard, interlaced top field first, in Matroska, 3 frames.
const INTERLACED: &[u8] = include_bytes!("testdata/interlaced.mkv");
/// 48x34 4444, interlaced bottom field first, 2 frames.
const BFF: &[u8] = include_bytes!("testdata/bff.mov");

/// FNV-1a of samples.
fn checksum(samples: impl IntoIterator<Item = u16>) -> u64 {
    let bytes = samples.into_iter().flat_map(u16::to_le_bytes);
    bytes.fold(0xcbf29ce484222325, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// Every frame's visible planes, of `threads` decoding at once.
fn planes_of(packets: &[Vec<u8>], threads: usize) -> (Header, Vec<u16>) {
    let mut planes = Planes::default();
    let mut all = Vec::new();
    let mut first = None;
    for packet in packets {
        let h = decode(packet, &mut planes, threads).unwrap();
        all.extend(visible(&planes, &h));
        first.get_or_insert(h);
    }
    (first.unwrap(), all)
}

/// The planes at full resolution, before anything is brought to 4:2:0:
/// within 1 of another decoder's everywhere, as `matches_reference_decoder`
/// measured; the checksums hold them.
#[test]
fn decodes_every_profile() {
    let files = [
        (HQ, b"apch", (70, 50), false, 0, 0, 0x9ca831997ebf6a23),
        (PROXY, b"apco", (70, 50), false, 0, 0, 0xd1734019706b04b6),
        (P4444, b"ap4h", (48, 32), true, 0, 2, 0xfda7ad84ce8c8558),
        (XQ, b"ap4x", (48, 32), true, 0, 1, 0xfda7ad84ce8c8558),
        (INTERLACED, b"apcn", (64, 50), false, 1, 0, 0xc8464dca917bffe5),
        (BFF, b"ap4h", (48, 34), true, 2, 0, 0xddd31639fedfd4f9),
    ];
    for (data, fourcc, size, full_chroma, interlace, alpha, sum) in files {
        let (track, packets) = packets(data);
        let name = String::from_utf8_lossy(fourcc);
        assert_eq!(track.config, fourcc, "{name}");
        let video = crate::TrackKind::Video { codec: crate::VideoCodec::ProRes, width: size.0, height: size.1 };
        assert_eq!(track.kind, video, "{name}");
        let (h, all) = planes_of(&packets, 1);
        let got = (h.width, h.height, h.full_chroma, h.interlace, h.alpha);
        assert_eq!(got, (size.0, size.1, full_chroma, interlace, alpha), "{name}");
        assert_eq!(checksum(all.iter().copied()), sum, "{name} {interlace}");
        // Slices decoded at once come out the same.
        assert!(planes_of(&packets, 4).1 == all, "{name}");
    }
}

/// Matroska keeps frames without their size and `icpf`; either decodes.
#[test]
fn takes_frames_without_their_size() {
    let (_, packets) = packets(HQ);
    let stripped: Vec<Vec<u8>> = packets.iter().map(|p| p[8..].to_vec()).collect();
    assert!(planes_of(&packets, 2).1 == planes_of(&stripped, 2).1);
}

/// An interlaced frame of odd height: the top field has the extra line.
#[test]
fn takes_an_odd_height() {
    let (_, packets) = packets(INTERLACED);
    let (h, even) = planes_of(&packets[..1], 1);
    let mut odd = packets[0].clone();
    // vertical_size, 10 bytes into the header: Matroska's frames start with it.
    odd[10..12].copy_from_slice(&49u16.to_be_bytes());
    let (h49, odd) = planes_of(&[odd], 1);
    assert_eq!((h49.height, h49.picture_height(false), h49.picture_height(true)), (49, 25, 24));
    // The same pictures, the last line left out.
    let rows = |all: &[u16], height: usize| {
        let (w, cw) = (h.width as usize, h.width as usize / 2);
        let luma = &all[..w * height];
        let chroma = &all[w * height..];
        (luma[..w * 49].to_vec(), chroma.chunks(cw * height).map(|p| p[..cw * 49].to_vec()).collect::<Vec<_>>())
    };
    assert!(rows(&even, 50) == rows(&odd, 49));
}

/// Broken frames decode to something or fail, and never panic.
#[test]
fn survives_broken_frames() {
    let mut planes = Planes::default();
    for data in [HQ, P4444, INTERLACED] {
        let (_, packets) = packets(data);
        let frame = &packets[0];
        for cut in (0..frame.len()).step_by(7) {
            let _ = decode(&frame[..cut], &mut planes, 2);
        }
        let mut broken = frame.clone();
        for at in (8..frame.len()).step_by(3) {
            broken[at] ^= 0x5a;
            let _ = decode(&broken, &mut planes, 2);
            broken[at] = frame[at];
        }
    }
    assert!(decode(b"not a frame at all, not even close to one", &mut planes, 1).is_err());
}

/// P010 pictures of the decoder: 4:2:0, colours from the frame header.
#[test]
fn makes_p010_pictures() {
    let (_, mut packets) = packets(HQ);
    let mut decoder = ProResDecoder::new();
    // A PQ picture of 16:9 frame aspect: primaries, transfer and matrix
    // after the size, `icpf` and 14 bytes of header, the aspect before them.
    let header = &mut packets[1][8..];
    header[13] = 3 << 4;
    header[14..17].copy_from_slice(&[9, 16, 9]);
    let mut sums = Vec::new();
    for (i, packet) in packets.iter().enumerate() {
        decoder.decode(packet, i as i64 * 400_000).unwrap();
        let f = decoder.receive().unwrap();
        assert!(decoder.receive().is_none());
        assert_eq!((f.width, f.height, f.stride(), f.bit_depth, f.time), (70, 50, 140, 10, i as i64 * 400_000));
        assert_eq!((f.luma().len(), f.chroma().len()), (140 * 50, 140 * 25));
        assert!(!f.interlaced && !f.full_range);
        sums.push(checksum(f.luma().iter().chain(f.chroma()).map(|&b| b as u16)));
    }
    decoder.decode(&packets[0], 0).unwrap();
    let f = decoder.receive().unwrap();
    assert_eq!((f.matrix, f.primaries, f.transfer, f.sample_aspect), (1, 2, 2, (1, 1)));
    decoder.decode(&packets[1], 0).unwrap();
    let f = decoder.receive().unwrap();
    assert_eq!((f.matrix, f.primaries, f.transfer, f.sample_aspect), (9, 9, 16, (80, 63)));
    assert!(f.is_hdr());
    assert_eq!(sums, [0xbb38537315cdc233, 0x942abeb207c872bd]);
}

/// Interlaced frames come out deinterlaced, or woven and marked when asked.
#[test]
fn deinterlaces_unless_asked_not_to() {
    let cases = [
        (INTERLACED, true, [0xc2bd4f8b79742273, 0x1d365417b4c864ed]),
        (BFF, false, [0x10cd589f3cf127b6, 0x86d36f5000cc94c9]),
    ];
    for (data, top_field_first, sums) in cases {
        let (_, packets) = packets(data);
        let mut decoder = ProResDecoder::new();
        let mut got = Vec::new();
        for on in [true, false] {
            decoder.set_deinterlace(on);
            let mut all = Vec::new();
            for packet in &packets {
                decoder.decode(packet, 0).unwrap();
                let f = decoder.receive().unwrap();
                assert_eq!((f.interlaced, f.top_field_first), (!on, top_field_first));
                all.extend(f.luma().iter().chain(f.chroma()).map(|&b| b as u16));
            }
            got.push(checksum(all));
        }
        assert_eq!(got, sums);
    }
}

// PRORES_DIR=<dir> cargo test --release --lib prores::tests::matches -- --ignored --nocapture
/// Decodes every `.mov` and `.mkv` in PRORES_DIR that has `<name>.yuv` next
/// to it, planar frames of another decoder in the stream's own format
/// (10-bit 4:2:2, 12-bit 4:4:4, alpha after them), and compares the planes
/// before any chroma is brought to 4:2:0.
#[test]
#[ignore = "needs PRORES_DIR"]
fn matches_reference_decoder() {
    let dir = std::path::PathBuf::from(std::env::var("PRORES_DIR").expect("PRORES_DIR"));
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    names.sort();
    let (mut all, mut all_differing) = (0usize, 0usize);
    for path in names.iter().filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("mov" | "mkv"))) {
        let Ok(reference) = std::fs::read(path.with_extension("yuv")) else { continue };
        let reference: Vec<u16> = reference.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect();
        let (track, packets) = packets(&std::fs::read(path).unwrap());
        let mut planes = Planes::default();
        let (mut at, mut differing, mut worst, mut total) = (0, 0, 0, 0);
        let mut first = None;
        for packet in &packets {
            let h = decode(packet, &mut planes, 4).unwrap();
            let got = visible(&planes, &h);
            let frame = got.len() + if h.alpha != 0 { (h.width * h.height) as usize } else { 0 };
            let want = &reference[at..at + got.len()];
            at += frame;
            total += got.len();
            for (a, b) in got.iter().zip(want) {
                differing += usize::from(a != b);
                worst = worst.max(a.abs_diff(*b));
            }
            first.get_or_insert(h);
        }
        let h = first.unwrap();
        println!(
            "{}: {} {}x{} {}-bit {} interlace {} alpha {} colours {:?}: {} frames, \
             {differing} of {total} samples differ, by {worst} at most",
            path.file_name().unwrap().to_string_lossy(),
            String::from_utf8_lossy(&track.config),
            h.width,
            h.height,
            h.depth(),
            if h.full_chroma { "4:4:4" } else { "4:2:2" },
            h.interlace,
            h.alpha,
            (h.signal.primaries, h.signal.transfer, h.signal.matrix),
            packets.len()
        );
        assert_eq!(at, reference.len(), "{}", path.display());
        (all, all_differing) = (all + total, all_differing + differing);
    }
    println!("all: {all_differing} of {all} samples differ");
}

// PRORES_FILE=<file> cargo test --release --lib prores::tests::speed -- --ignored --nocapture
/// Frames a second decoding PRORES_FILE: the planes on one thread and on
/// all, and the P010 pictures.
#[test]
#[ignore = "needs PRORES_FILE"]
fn speed() {
    let (_, packets) = packets(&std::fs::read(std::env::var("PRORES_FILE").expect("PRORES_FILE")).unwrap());
    let mut planes = Planes::default();
    for threads in [1, crate::pool::width()] {
        let start = std::time::Instant::now();
        for packet in &packets {
            decode(packet, &mut planes, threads).unwrap();
        }
        println!("planes, {threads} threads: {:.0} fps", packets.len() as f64 / start.elapsed().as_secs_f64());
    }
    let mut decoder = ProResDecoder::new();
    let start = std::time::Instant::now();
    for (i, packet) in packets.iter().enumerate() {
        decoder.decode(packet, i as i64).unwrap();
        assert!(decoder.receive().is_some());
    }
    println!("P010 pictures: {:.0} fps", packets.len() as f64 / start.elapsed().as_secs_f64());
}

/// Frames copied into MOV and Matroska come back as they were, whichever
/// of the two they came from; MP4 turns ProRes down.
#[test]
fn copies_into_mov_and_matroska() {
    use crate::Container;
    let dir = std::env::temp_dir().join(format!("telecine-prores-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, data) in [("hq", HQ), ("interlaced", INTERLACED)] {
        let (track, source) = packets(data);
        let expected = planes_of(&source, 1).1;
        for (container, extension) in [(Container::Mov, "mov"), (Container::Mkv, "mkv")] {
            let path = dir.join(format!("{name}.{extension}"));
            let mut demuxer = crate::Demuxer::open(std::io::Cursor::new(data.to_vec())).unwrap();
            let builder = crate::PacketRecorder::builder(&track, []).file(&path).container(container);
            let mut recorder = builder.start().unwrap();
            while let Some(packet) = demuxer.read().unwrap() {
                recorder.write(&packet).unwrap();
            }
            recorder.finish().unwrap();
            let (copied, frames) = packets(&std::fs::read(&path).unwrap());
            assert_eq!((&copied.kind, &copied.config), (&track.kind, &track.config), "{name}.{extension}");
            assert_eq!(planes_of(&frames, 1).1, expected, "{name}.{extension}");
        }
        let path = dir.join(format!("{name}.mp4"));
        let builder = crate::PacketRecorder::builder(&track, []).file(&path).container(Container::Mp4);
        assert!(builder.start().is_err());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
