use super::*;

/// The video packets of a file, with its track.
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

/// 100x60 4:2:0 in AVI, 4 frames, with the annex K Huffman tables.
const AVI_420: &[u8] = include_bytes!("testdata/420.avi");
/// 96x64 4:2:2 in MOV (`jpeg`), 4 frames.
const MOV_422: &[u8] = include_bytes!("testdata/422.mov");
/// 96x64 4:4:4 in Matroska (`V_MJPEG`), 4 frames.
const MKV_444: &[u8] = include_bytes!("testdata/444.mkv");
/// 64x48 4:2:0 as QuickTime's format A (`mjpa`, an APP1 `mjpg` header), 4 frames.
const MJPA: &[u8] = include_bytes!("testdata/mjpa.mov");
/// 96x128 in AVI, two 96x64 fields a frame with `AVI1` markers, 4 frames:
/// the bottom field first, as the container doesn't say.
const FIELDS: &[u8] = include_bytes!("testdata/fields.avi");
/// The same packets in MOV as `mjpa` whose `fiel` says the top field comes
/// first: the fields woven the other way round.
const TOP_FIRST_MOV: &[u8] = include_bytes!("testdata/tff.mov");

/// FNV-1a of bytes.
fn checksum(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf29ce484222325, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

/// The visible NV12 samples of a picture: luma rows, then chroma rows.
fn visible(f: &DecodedFrame) -> Vec<u8> {
    let (w, h, stride) = (f.width as usize, f.height as usize, f.stride());
    let mut out: Vec<u8> = f.luma().chunks_exact(stride).take(h).flat_map(|r| r[..w].to_vec()).collect();
    out.extend(f.chroma().chunks_exact(stride).take(h / 2).flat_map(|r| r[..w].to_vec()));
    out
}

/// Every picture of `packets`, decoded with deinterlacing `on` or off.
fn pictures_of(packets: &[Vec<u8>], config: &[u8], on: bool) -> Vec<DecodedFrame> {
    let mut decoder = MjpegDecoder::new();
    decoder.configure(config);
    decoder.set_deinterlace(on);
    let mut out = Vec::new();
    for (i, packet) in packets.iter().enumerate() {
        decoder.decode(packet, i as i64).unwrap();
        out.extend(std::iter::from_fn(|| decoder.receive()));
    }
    out
}

/// Every container's track, and its pictures: within a step or two of
/// another decoder's, as `matches_reference_decoder` measured; the
/// checksums hold them.
#[test]
fn decodes_every_container() {
    let files = [
        (AVI_420, (100, 60), &[][..], 0x31ab1a089665dcd3),
        (MOV_422, (96, 64), &[], 0xaec3013726d84631),
        (MKV_444, (96, 64), &[], 0x40d35016a678132f),
        (MJPA, (64, 48), &[], 0x59b4d821ad40e6bb),
        (FIELDS, (96, 128), &[], 0x9b66a9640b8580b2),
        (TOP_FIRST_MOV, (96, 128), TOP_FIRST, 0x6a2a90a5b34d7676),
    ];
    let mut sums = Vec::new();
    for (i, (data, size, config, _)) in files.iter().enumerate() {
        let (track, packets) = packets(data);
        let video = crate::TrackKind::Video { codec: crate::VideoCodec::Mjpeg, width: size.0, height: size.1 };
        assert_eq!((&track.kind, track.config.as_slice()), (&video, *config), "file {i}");
        let frames = pictures_of(&packets, &track.config, false);
        assert_eq!(frames.len(), 4, "file {i}");
        for (n, f) in frames.iter().enumerate() {
            assert_eq!((f.width, f.height, f.bit_depth, f.time), (size.0, size.1, 8, n as i64), "file {i}");
            assert!(f.full_range && f.matrix == 6, "file {i}");
            assert_eq!(f.interlaced, size.1 == 128, "file {i}");
        }
        sums.push(checksum(frames.iter().flat_map(visible)));
    }
    assert_eq!(sums, files.map(|f| f.3));
}

/// Fields are woven in the order the container gives, the bottom one first
/// when it gives none, and deinterlaced unless asked not to.
#[test]
fn weaves_fields_in_order() {
    let (track, packets) = packets(FIELDS);
    let (top_track, top_packets) = self::packets(TOP_FIRST_MOV);
    assert_eq!(packets, top_packets);
    let woven = pictures_of(&packets, &track.config, false);
    let swapped = pictures_of(&top_packets, &top_track.config, false);
    let rows = |f: &DecodedFrame| {
        let plane = [f.luma(), f.chroma()].concat();
        plane.chunks_exact(f.stride()).map(<[u8]>::to_vec).collect::<Vec<_>>()
    };
    for (a, b) in woven.iter().zip(&swapped) {
        assert!(a.interlaced && !a.top_field_first && b.interlaced && b.top_field_first);
        // Luma rows, then chroma rows, each pair the other way round.
        let (a, b) = (rows(a), rows(b));
        assert!((0..a.len()).all(|y| a[y] == b[y ^ 1]));
    }
    let shown = pictures_of(&packets, &track.config, true);
    assert!(shown.iter().all(|f| !f.interlaced && f.height == 128));
    assert!(visible(&shown[1]) != visible(&woven[1]));
}

/// The stream's frames without their Huffman tables decode the same with
/// the annex K ones, which they were coded with.
#[test]
fn takes_frames_without_huffman_tables() {
    let (_, packets) = packets(AVI_420);
    let stripped: Vec<Vec<u8>> = packets.iter().map(|p| without_segment(p, 0xc4)).collect();
    assert!(stripped.iter().zip(&packets).all(|(s, p)| s.len() < p.len()));
    let (a, b) = (pictures_of(&packets, &[], true), pictures_of(&stripped, &[], true));
    assert!(a.iter().zip(&b).all(|(a, b)| visible(a) == visible(b)));
}

/// A JPEG picture with every segment of the kind `marker` left out.
fn without_segment(jpeg: &[u8], marker: u8) -> Vec<u8> {
    let mut out = jpeg[..2].to_vec();
    let mut at = 2;
    while jpeg[at] == 0xff && jpeg[at + 1] != 0xda {
        let len = u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]) as usize;
        if jpeg[at + 1] != marker {
            out.extend_from_slice(&jpeg[at..at + 2 + len]);
        }
        at += 2 + len;
    }
    out.extend_from_slice(&jpeg[at..]);
    out
}

/// A JPEG picture as a field of format B: the header, then the segments
/// without their markers, then the data without its stuffed zeros.
fn format_b(jpeg: &[u8], last: bool, next: &mut usize) -> Vec<u8> {
    let mut offsets = [0u32; 4];
    let mut body = Vec::new();
    let mut at = 2;
    const HEADER: usize = 48;
    loop {
        let marker = jpeg[at + 1];
        let len = u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]) as usize;
        let slot = match marker {
            0xdb => Some(0),
            0xc4 => Some(1),
            0xc0 => Some(2),
            0xda => Some(3),
            _ => None,
        };
        if let Some(slot) = slot {
            // Tables of one kind in one segment, as format B has room for one offset.
            assert_eq!(offsets[slot], 0, "two segments of one kind");
            offsets[slot] = (HEADER + body.len()) as u32;
            body.extend_from_slice(&jpeg[at + 2..at + 2 + len]);
        }
        at += 2 + len;
        if marker == 0xda {
            break;
        }
    }
    let start = (HEADER + body.len()) as u32;
    let mut i = at;
    while !(jpeg[i] == 0xff && jpeg[i + 1] == 0xd9) {
        body.push(jpeg[i]);
        i += if jpeg[i] == 0xff && jpeg[i + 1] == 0 { 2 } else { 1 };
    }
    let size = (HEADER + body.len()) as u32;
    let mut out = vec![0; 4];
    out.extend_from_slice(b"mjpg");
    let own = size.next_multiple_of(16);
    for v in [size, own, if last { 0 } else { own }, offsets[0], offsets[1], offsets[2], offsets[3], start] {
        out.extend_from_slice(&v.to_be_bytes());
    }
    out.resize(HEADER, 0);
    out.extend_from_slice(&body);
    out.resize(own as usize, 0);
    *next = own as usize;
    out
}

/// One JPEG segment of each kind, as format B needs: the tables merged.
fn merged(jpeg: &[u8]) -> Vec<u8> {
    let mut tables = [Vec::new(), Vec::new()];
    let mut out = jpeg[..2].to_vec();
    let mut rest = Vec::new();
    let mut at = 2;
    while jpeg[at + 1] != 0xda {
        let len = u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]) as usize;
        match jpeg[at + 1] {
            0xdb => tables[0].extend_from_slice(&jpeg[at + 4..at + 2 + len]),
            0xc4 => tables[1].extend_from_slice(&jpeg[at + 4..at + 2 + len]),
            _ => rest.extend_from_slice(&jpeg[at..at + 2 + len]),
        }
        at += 2 + len;
    }
    for (marker, body) in [(0xdb, &tables[0]), (0xc4, &tables[1])] {
        out.extend_from_slice(&[0xff, marker]);
        out.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
        out.extend_from_slice(body);
    }
    out.extend_from_slice(&rest);
    out.extend_from_slice(&jpeg[at..]);
    out
}

/// The pictures of a frame: each picture from its start of image marker.
fn split(frame: &[u8]) -> Vec<&[u8]> {
    let starts: Vec<usize> = (0..frame.len() - 2).filter(|&i| frame[i..i + 3] == [0xff, 0xd8, 0xff]).collect();
    let first = crate::jpeg::components(&frame[starts[0]..]).unwrap().end + starts[0];
    let second = starts.iter().find(|&&s| s >= first);
    match second {
        Some(&s) => vec![&frame[starts[0]..first], &frame[s..]],
        None => vec![&frame[starts[0]..first]],
    }
}

/// Format B frames, one field and two, decode as their JPEG pictures, and
/// come out of [`plain`] as JPEG.
#[test]
fn takes_format_b() {
    for data in [MOV_422, FIELDS] {
        let (track, packets) = packets(data);
        let b: Vec<Vec<u8>> = packets
            .iter()
            .map(|p| {
                let fields = split(p);
                let mut out = Vec::new();
                let mut next = 0;
                for (i, field) in fields.iter().enumerate() {
                    out.extend(format_b(&merged(field), i + 1 == fields.len(), &mut next));
                }
                out
            })
            .collect();
        assert!(b.iter().all(|p| is_format_b(p)));
        let (a, b_frames) = (pictures_of(&packets, &track.config, false), pictures_of(&b, &track.config, false));
        assert_eq!(a.len(), b_frames.len());
        assert!(a.iter().zip(&b_frames).all(|(a, b)| visible(a) == visible(b)));
        let plain: Vec<Vec<u8>> = b.iter().map(|p| plain(p).into_owned()).collect();
        assert!(plain.iter().all(|p| crate::jpeg::is_jpeg(p)));
        let c = pictures_of(&plain, &track.config, false);
        assert!(a.iter().zip(&c).all(|(a, c)| visible(a) == visible(c)));
    }
}

/// Odd sizes come out even, the last row and column repeated, and grey
/// keeps neutral chroma.
#[test]
fn takes_odd_sizes() {
    let (w, h) = (37, 23);
    let bgra: Vec<u8> = (0..w * h).flat_map(|i| [(i * 7) as u8, (i * 3) as u8, (i * 5) as u8, 255]).collect();
    let jpeg = crate::jpeg::encode(w as u32, h as u32, &bgra, 95).unwrap();
    let frames = pictures_of(std::slice::from_ref(&jpeg), &[], true);
    assert_eq!((frames[0].width, frames[0].height, frames[0].stride()), (36, 22, 38));
    assert_eq!(frames[0].luma().len(), 38 * 24);
    let decoded = crate::jpeg::decode(&jpeg).unwrap();
    assert_eq!((decoded.width, decoded.height), (37, 23));
    let grey = crate::jpeg::encode(16, 16, &[128; 16 * 16 * 4], 90).unwrap();
    let frames = pictures_of(&[grey], &[], true);
    assert!(frames[0].chroma().iter().all(|&c| c == 128));
}

/// Cut and damaged frames fail or decode, never panic, and the decoder
/// goes on.
#[test]
fn survives_broken_frames() {
    let (_, packets) = packets(FIELDS);
    let mut decoder = MjpegDecoder::new();
    let frame = &packets[0];
    for cut in (0..frame.len()).step_by(97) {
        let _ = decoder.decode(&frame[..cut], 0);
        let mut damaged = frame.clone();
        damaged[cut] ^= 0x5a;
        let _ = decoder.decode(&damaged, 0);
    }
    let _ = decoder.decode(b"\0\0\0\0mjpg\0\0\0\xff\0\0\0\0\0\0\0\0", 0);
    decoder.reset();
    decoder.decode(frame, 7).unwrap();
    assert_eq!(decoder.receive().map(|f| f.time), Some(7));
}

/// Frames copied into MOV and Matroska come back as they were, with the
/// field order; MP4 turns Motion JPEG down.
#[test]
fn copies_into_mov_and_matroska() {
    use crate::Container;
    let dir = std::env::temp_dir().join(format!("telecine-mjpeg-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, data) in [("fields", FIELDS), ("tff", TOP_FIRST_MOV), ("422", MOV_422)] {
        let (track, source) = packets(data);
        let expected: Vec<Vec<u8>> = pictures_of(&source, &track.config, false).iter().map(visible).collect();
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
            let got: Vec<Vec<u8>> = pictures_of(&frames, &copied.config, false).iter().map(visible).collect();
            assert_eq!(got, expected, "{name}.{extension}");
        }
        let path = dir.join(format!("{name}.mp4"));
        let builder = crate::PacketRecorder::builder(&track, []).file(&path).container(Container::Mp4);
        assert!(builder.start().is_err());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

// MJPEG_DIR=<dir> cargo test --release --lib mjpeg::tests::matches -- --ignored --nocapture
/// Decodes every file in MJPEG_DIR that has `<name>.yuv` next to it: planar
/// frames of another decoder in the stream's own sampling, fields woven.
/// Its chroma is averaged down to 4:2:0 as here, then each frame compared.
#[test]
#[ignore = "needs MJPEG_DIR"]
fn matches_reference_decoder() {
    let dir = std::path::PathBuf::from(std::env::var("MJPEG_DIR").expect("MJPEG_DIR"));
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    names.sort();
    for path in names.iter().filter(|p| p.extension().is_some_and(|e| e != "yuv")) {
        let Ok(reference) = std::fs::read(path.with_extension("yuv")) else { continue };
        let (track, packets) = packets(&std::fs::read(path).unwrap());
        let frames = pictures_of(&packets, &track.config, false);
        let per = reference.len() / frames.len();
        let (mut worst_psnr, mut worst) = (f64::MAX, 0u8);
        for (f, want) in frames.iter().zip(reference.chunks_exact(per)) {
            let (w, h) = (f.width as usize, f.height as usize);
            let (cw, ch) = match (per - w * h) / 2 {
                n if n == w * h => (w, h),
                n if n == w / 2 * h => (w / 2, h),
                _ => (w / 2, h / 2),
            };
            let (y, rest) = want.split_at(w * h);
            let (cb, cr) = rest.split_at(cw * ch);
            let mut expected = y.to_vec();
            for r in 0..h / 2 {
                for x in 0..w / 2 {
                    for plane in [cb, cr] {
                        let at = |yy: usize, xx: usize| {
                            plane[(yy * ch / h).min(ch - 1) * cw + (xx * cw / w).min(cw - 1)] as u32
                        };
                        let pair = |yy: usize| at(yy, 2 * x) + at(yy, 2 * x + 1);
                        let sum = pair(2 * r) + pair(2 * r + 1);
                        expected.push(((sum + 2) >> 2) as u8);
                    }
                }
            }
            let got = visible(f);
            let squares = got.iter().zip(&expected).map(|(&a, &b)| (a as f64 - b as f64).powi(2));
            let mse = squares.sum::<f64>() / got.len() as f64;
            worst_psnr = worst_psnr.min(10.0 * (255.0 * 255.0 / mse.max(1e-9)).log10());
            worst = worst.max(got.iter().zip(&expected).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0));
        }
        println!(
            "{}: {}x{}, {} frames: PSNR {worst_psnr:.1} dB at worst, {worst} at most apart",
            path.file_name().unwrap().to_string_lossy(),
            frames[0].width,
            frames[0].height,
            frames.len()
        );
    }
}

// MJPEG_FILE=<file> cargo test --release --lib mjpeg::tests::speed -- --ignored --nocapture
/// Frames a second decoding MJPEG_FILE into NV12 pictures.
#[test]
#[ignore = "needs MJPEG_FILE"]
fn speed() {
    let (track, packets) = packets(&std::fs::read(std::env::var("MJPEG_FILE").expect("MJPEG_FILE")).unwrap());
    let start = std::time::Instant::now();
    let frames = pictures_of(&packets, &track.config, true);
    println!("{} frames: {:.0} fps", frames.len(), frames.len() as f64 / start.elapsed().as_secs_f64());
}


/// Probing names the codec, and thumbnails decode it, as the export does.
#[test]
fn probes_and_makes_thumbnails() {
    let dir = std::env::temp_dir().join(format!("telecine-mjpeg-probe-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, data, size) in [("fields.avi", FIELDS, (96, 128)), ("422.mov", MOV_422, (96, 64))] {
        let path = dir.join(name);
        std::fs::write(&path, data).unwrap();
        let video = crate::media::probe(&path).unwrap().video.unwrap();
        assert_eq!((video.codec.as_str(), video.width, video.height), ("mjpeg", size.0, size.1), "{name}");
        let out = dir.join(format!("{name}.png"));
        crate::media::thumbnail(&path, std::time::Duration::from_millis(150), 48, &out).unwrap();
        assert!(std::fs::metadata(&out).unwrap().len() > 100, "{name}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
