use super::*;

/// Decodes a whole elementary stream; frames as planar YUV of the visible
/// size in the stream's own chroma format, with their times.
pub(crate) fn decode_all(stream: &[u8]) -> (Vec<Vec<u8>>, Vec<i64>) {
    let mut decoder = Decoder::new();
    decoder.decode(stream, Some(0));
    decoder.flush();
    let mut frames = Vec::new();
    let mut times = Vec::new();
    while let Some(f) = decoder.receive() {
        times.push(f.time);
        frames.push(planar(&f));
    }
    (frames, times)
}

fn planar(f: &Decoded) -> Vec<u8> {
    let (w, h) = (f.width as usize, f.height as usize);
    let (cw, ch) = if f.chroma_format == 1 { (w.div_ceil(2), h.div_ceil(2)) } else { (w.div_ceil(2), h) };
    let mut out = Vec::with_capacity(w * h + 2 * cw * ch);
    for (i, (pw, ph)) in [(w, h), (cw, ch), (cw, ch)].into_iter().enumerate() {
        let stride = if i == 0 { f.buf.width } else { f.buf.chroma_width };
        for row in f.buf.plane(i).chunks(stride).take(ph) {
            out.extend_from_slice(&row[..pw]);
        }
    }
    out
}

/// Compares two frames: PSNR and the largest difference.
fn compare(a: &[u8], b: &[u8]) -> (f64, u8) {
    let (mut sum, mut max) = (0f64, 0u8);
    for (&x, &y) in a.iter().zip(b) {
        let d = x.abs_diff(y);
        sum += (d as f64) * (d as f64);
        max = max.max(d);
    }
    let mse = sum / a.len().max(1) as f64;
    (if mse == 0. { f64::INFINITY } else { 10. * (255. * 255. / mse).log10() }, max)
}

/// Decodes every `.m2v` and `.m1v` in MPEG2_DIR and compares the frames
/// with the planar YUV of another decoder in `<name>.yuv` next to each.
#[test]
#[ignore = "needs MPEG2_DIR"]
fn matches_reference_decoder() {
    let dir = std::path::PathBuf::from(std::env::var("MPEG2_DIR").expect("MPEG2_DIR"));
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    names.sort();
    let mut worst = f64::INFINITY;
    for path in names.iter().filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("m2v" | "m1v"))) {
        let Ok(reference) = std::fs::read(path.with_extension("yuv")) else { continue };
        let stream = std::fs::read(path).unwrap();
        let start = std::time::Instant::now();
        let (frames, _) = decode_all(&stream);
        let took = start.elapsed().as_secs_f64();
        // Frames may change size; the reference is walked by each frame's own size.
        let (mut low, mut max, mut total, mut at) = (f64::INFINITY, 0, 0f64, 0);
        for f in &frames {
            let Some(r) = reference.get(at..at + f.len()) else { break };
            at += f.len();
            let (psnr, m) = compare(f, r);
            low = low.min(psnr);
            max = max.max(m);
            total += psnr.min(99.);
        }
        println!(
            "{}: {} frames, PSNR min {:.2} mean {:.2} dB, max diff {}, {:.0} fps",
            path.file_name().unwrap().to_string_lossy(),
            frames.len(),
            low,
            total / frames.len().max(1) as f64,
            max,
            frames.len() as f64 / took
        );
        worst = worst.min(low);
        assert_eq!(at, reference.len(), "{}", path.display());
    }
    println!("worst PSNR {worst:.2} dB");
}
