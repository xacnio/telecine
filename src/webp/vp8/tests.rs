use crate::webp::vp8::bool_coder::{BoolDecoder, BoolEncoder};
use crate::webp::vp8::decoder::decode_webp;
use crate::webp::vp8::encoder::Tuning;
use crate::webp::vp8::tokens::*;
use crate::webp::vp8::transform::*;
use crate::webp::vp8::yuv::Planes;
use crate::webp::vp8::{EncodeError, encode_with, lossy};

/// Small deterministic generator for test data.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
}

#[test]
fn bool_coder_round_trip() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for case in 0..50 {
        let n = 1 + rng.below(20000) as usize;
        let bits: Vec<(bool, u8)> = (0..n)
            .map(|_| {
                let p = match case % 5 {
                    0 => 1 + rng.below(255) as u8,
                    1 => 255,
                    2 => 1,
                    3 => 128,
                    _ => [1, 2, 254, 255][rng.below(4) as usize],
                };
                // Bits that mostly follow the probability, with some surprises.
                let zero = rng.below(256) < p as u32;
                (if rng.below(10) == 0 { !zero } else { zero }, p)
            })
            .collect();
        let mut enc = BoolEncoder::with_capacity(0);
        for &(b, p) in &bits {
            enc.put(b, p);
        }
        enc.put_literal(0x5a5, 11);
        let data = enc.finish();
        let mut dec = BoolDecoder::new(&data);
        for (i, &(b, p)) in bits.iter().enumerate() {
            assert_eq!(dec.read(p), b, "case {case} bit {i}");
        }
        assert_eq!(dec.literal(11), 0x5a5);
        assert!(dec.consumed() <= data.len(), "decoder needed bytes past the end");
    }
}

#[test]
fn bool_coder_long_carry_chain() {
    // Long runs of likely-one bits at probability 1 push carries far back.
    let mut enc = BoolEncoder::with_capacity(0);
    let mut bits = Vec::new();
    for i in 0..5000 {
        let b = i % 97 != 0;
        let p = if i % 3 == 0 { 1 } else { 2 };
        bits.push((b, p));
        enc.put(b, p);
    }
    let data = enc.finish();
    let mut dec = BoolDecoder::new(&data);
    for &(b, p) in &bits {
        assert_eq!(dec.read(p), b);
    }
}

#[test]
fn dct_inverts() {
    let mut rng = Rng(42);
    let mut exact = 0;
    let total = 100_000;
    for i in 0..total {
        let range = [512, 64, 16, 4][i % 4];
        let mut x = [0i32; 16];
        for v in x.iter_mut() {
            *v = rng.below(range) as i32 - (range / 2) as i32;
            if range == 512 {
                *v = (*v).clamp(-255, 255);
            }
        }
        let back = idct(&fdct(&x));
        let err = x.iter().zip(&back).map(|(a, b)| (a - b).abs()).max().unwrap();
        assert!(err <= 1, "{x:?} -> {back:?}");
        exact += (err == 0) as usize;
    }
    // Integer rounding in the inverse leaves some blocks one off somewhere; most come back exactly.
    assert!(exact * 100 >= total * 75, "exact {exact} of {total}");
}

#[test]
fn dct_of_flat_block_is_dc_only() {
    for v in -255..=255 {
        let c = fdct(&[v; 16]);
        // The rounding compensation may leave a stray 1, which any quantizer drops.
        assert!(c[1..].iter().all(|&k| k.abs() <= 1), "{v}: {c:?}");
        assert_eq!(idct(&c), [v; 16]);
    }
}

#[test]
fn wht_inverts() {
    let mut rng = Rng(7);
    for _ in 0..100_000 {
        let mut d = [0i32; 16];
        for v in d.iter_mut() {
            *v = rng.below(4081) as i32 - 2040;
        }
        let back = iwht(&fwht(&d));
        let sum: i32 = d.iter().sum();
        if sum % 2 == 0 {
            assert_eq!(back, d);
        } else {
            let err = d.iter().zip(&back).map(|(a, b)| (a - b).abs()).max().unwrap();
            assert!(err <= 1);
        }
    }
}

/// Decodes one block's tokens the way a decoder does.
fn read_levels(d: &mut BoolDecoder, probs: &CoeffProbs, t: usize, ctx: usize, first: usize) -> [i16; 16] {
    let mut out = [0i16; 16];
    let mut c = ctx;
    let mut i = first;
    let mut after_zero = false;
    while i < 16 {
        let p = &probs[t][BANDS[i]][c];
        if !after_zero && !d.read(p[0]) {
            break;
        }
        if !d.read(p[1]) {
            after_zero = true;
            c = 0;
            i += 1;
            continue;
        }
        let v = if !d.read(p[2]) {
            1
        } else if !d.read(p[3]) {
            if !d.read(p[4]) { 2 } else { 3 + d.read(p[5]) as u32 }
        } else {
            let cat = if !d.read(p[6]) {
                d.read(p[7]) as usize
            } else if !d.read(p[8]) {
                2 + d.read(p[9]) as usize
            } else {
                4 + d.read(p[10]) as usize
            };
            let mut e = 0;
            for &pr in CAT_PROBS[cat] {
                e = (e << 1) | d.read(pr) as u32;
            }
            CAT_BASE[cat] + e
        };
        out[i] = if d.read(128) { -(v as i16) } else { v as i16 };
        c = if v == 1 { 1 } else { 2 };
        after_zero = false;
        i += 1;
    }
    out
}

struct ExactCost<'a> {
    probs: &'a CoeffProbs,
    costs: &'a [u16; 257],
    total: u32,
}

impl TokenSink for ExactCost<'_> {
    fn tree(&mut self, t: usize, b: usize, c: usize, node: usize, bit: bool) {
        self.total += cost(self.costs, self.probs[t][b][c][node], bit);
    }
    fn fixed(&mut self, bit: bool, prob: u8) {
        self.total += cost(self.costs, prob, bit);
    }
}

#[test]
fn token_tree_round_trip_and_costs() {
    let mut rng = Rng(99);
    let mut probs = crate::webp::vp8::tables::DEFAULT_COEFF_PROBS;
    for p in probs.iter_mut().flatten().flatten().flatten() {
        if rng.below(3) == 0 {
            *p = 1 + rng.below(255) as u8;
        }
    }
    let costs = bit_costs();
    let tc = TokenCosts::new(&probs, &costs);
    let mut blocks = Vec::new();
    let mut enc = BoolEncoder::with_capacity(0);
    for k in 0..20000 {
        let t = rng.below(4) as usize;
        let first = if t == TYPE_Y_AFTER_Y2 { 1 } else { 0 };
        let ctx = rng.below(3) as usize;
        let mut levels = [0i16; 16];
        let n = rng.below(17) as usize;
        for (i, l) in levels.iter_mut().enumerate().take(n).skip(first) {
            let mag = match rng.below(10) {
                0..=3 => 0,
                4..=6 => 1 + rng.below(4),
                7 => 5 + rng.below(62),
                8 => 67 + rng.below(2048),
                _ => [1, 2, 3, 4, 5, 6, 7, 10, 11, 18, 19, 34, 35, 66, 67, 2114][(i + k) % 16],
            } as i16;
            *l = if rng.below(2) == 0 { mag } else { -mag };
        }
        let count = levels.iter().rposition(|&l| l != 0).map_or(0, |p| p + 1);
        put_block(&mut TokenWriter { enc: &mut enc, probs: &probs }, t, ctx, &levels[..count], first);
        let mut exact = ExactCost { probs: &probs, costs: &costs, total: 0 };
        put_block(&mut exact, t, ctx, &levels[..count], first);
        assert_eq!(tc.block(t, ctx, &levels[..count], first), exact.total, "{levels:?}");
        blocks.push((t, ctx, first, levels));
    }
    let data = enc.finish();
    let mut dec = BoolDecoder::new(&data);
    for (t, ctx, first, levels) in blocks {
        assert_eq!(read_levels(&mut dec, &probs, t, ctx, first), levels);
    }
}

/// A picture with flat areas, gradients, edges, texture and noise.
fn test_picture(w: usize, h: usize, seed: u64, alpha: bool) -> Vec<u8> {
    let mut rng = Rng(seed);
    let mut px = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * 4;
            let region = (x * 4 / w.max(1)) + 4 * (y * 2 / h.max(1));
            let (r, g, b) = match region {
                0 => (200, 30, 40),
                1 => ((x * 255 / w) as u32, (y * 255 / h) as u32, 128),
                2 => if (x / 3 + y / 5) % 2 == 0 { (250, 250, 250) } else { (5, 5, 5) },
                3 => (rng.below(256), rng.below(256), rng.below(256)),
                4 => (((x * 7 + y * 3) % 256) as u32, ((x * x + y) % 256) as u32, ((y * 11) % 256) as u32),
                5 => (128 + rng.below(21) - 10, 90, 60),
                6 => if x + y < (w + h) / 2 { (0, 0, 255) } else { (255, 255, 0) },
                _ => ((x ^ y) as u32 & 255, (x * 2) as u32 & 255, 255 - (y as u32 & 255)),
            };
            px[o] = b as u8;
            px[o + 1] = g as u8;
            px[o + 2] = r as u8;
            px[o + 3] = if alpha { ((x * 255) / w.max(1)) as u8 } else { 255 };
        }
    }
    px
}

fn crop_eq(a: &Planes, b: &Planes, w: usize, h: usize) -> bool {
    let ys = a.y_stride();
    let cs = a.uv_stride();
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    (0..h).all(|y| a.y[y * ys..y * ys + w] == b.y[y * ys..y * ys + w])
        && (0..ch).all(|y| a.u[y * cs..y * cs + cw] == b.u[y * cs..y * cs + cw])
        && (0..ch).all(|y| a.v[y * cs..y * cs + cw] == b.v[y * cs..y * cs + cw])
}

#[test]
fn decodes_to_encoder_reconstruction() {
    let sizes = [(1, 1), (2, 2), (15, 9), (16, 16), (17, 33), (64, 48), (100, 75), (257, 130)];
    let mut seed = 1;
    for &(w, h) in &sizes {
        for q in [1u8, 20, 50, 75, 90, 100] {
            for bpred in [true, false] {
                seed += 1;
                let px = test_picture(w, h, seed, false);
                let tuning = Tuning { bpred, ..Tuning::default() };
                let (file, enc) = encode_with(w as u32, h as u32, &px, crate::webp::vp8::Quality::Value(q), tuning).unwrap();
                let pic = decode_webp(&file).unwrap_or_else(|e| panic!("{w}x{h} q{q}: {e}"));
                assert_eq!((pic.width, pic.height), (w, h));
                assert!(pic.alpha.is_none());
                assert_eq!(pic.filter_level, enc.filter_level);
                assert!(pic.planes.y == enc.recon.y && pic.planes.u == enc.recon.u && pic.planes.v == enc.recon.v,
                    "{w}x{h} q{q} bpred {bpred}: decoded picture differs from the encoder's");
                assert!(crop_eq(&pic.planes, &enc.recon, w, h));
            }
        }
    }
}

#[test]
fn falls_back_when_modes_do_not_fit() {
    let (w, h) = (320, 240);
    let px = test_picture(w, h, 21, false);
    let first_size = |frame: &[u8]| (u32::from_le_bytes([frame[0], frame[1], frame[2], 0]) >> 5) as usize;
    let run = |t: Tuning| encode_with(w as u32, h as u32, &px, crate::webp::vp8::Quality::Value(80), t);
    let size_of = |t: Tuning| first_size(&run(t).unwrap().1.frame);
    let full = size_of(Tuning::default());
    let no_sub = size_of(Tuning { bpred: false, ..Tuning::default() });
    let dc = size_of(Tuning { dc_only: true, ..Tuning::default() });
    assert!(full > no_sub && no_sub > dc, "{full} {no_sub} {dc}");
    for (limit, expect) in [(full - 1, Some(no_sub)), (no_sub - 1, Some(dc)), (dc - 1, None)] {
        match run(Tuning { first_partition_limit: limit, ..Tuning::default() }) {
            Ok((file, enc)) => {
                assert_eq!(Some(first_size(&enc.frame)), expect);
                let pic = decode_webp(&file).unwrap();
                assert!(pic.planes.y == enc.recon.y && pic.planes.u == enc.recon.u && pic.planes.v == enc.recon.v);
            }
            Err(e) => assert_eq!((e, expect), (EncodeError::TooLarge, None)),
        }
    }
}

#[test]
fn quality_orders_size_and_error() {
    let (w, h) = (160, 96);
    let px = test_picture(w, h, 5, false);
    let planes = crate::webp::vp8::yuv::from_bgra(w, h, &px);
    let mut last: Option<(usize, u64)> = None;
    for q in [10u8, 30, 50, 70, 90, 100] {
        let (file, enc) = encode_with(w as u32, h as u32, &px, crate::webp::vp8::Quality::Value(q), Tuning::default()).unwrap();
        let err: u64 = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| y * planes.y_stride() + x)
            .map(|i| (planes.y[i] as i64 - enc.recon.y[i] as i64).pow(2) as u64)
            .sum();
        if let Some((size, e)) = last {
            assert!(file.len() > size, "q{q}: {} <= {size}", file.len());
            assert!(err < e, "q{q}: {err} >= {e}");
        }
        last = Some((file.len(), err));
    }
}

#[test]
fn alpha_is_kept_exactly() {
    for &(w, h) in &[(1, 1), (15, 9), (64, 40)] {
        let mut px = test_picture(w, h, 11, true);
        if w * h == 1 {
            px[3] = 77;
        }
        let file = lossy(w as u32, h as u32, &px, 60).unwrap();
        assert_eq!(&file[12..16], b"VP8X");
        let pic = decode_webp(&file).unwrap();
        let alpha: Vec<u8> = px.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
        assert_eq!(pic.alpha.as_deref(), Some(&alpha[..]));
    }
    let opaque = test_picture(8, 8, 3, false);
    let file = lossy(8, 8, &opaque, 60).unwrap();
    assert_eq!(&file[12..16], b"VP8 ");
}

#[test]
fn alpha_compression_round_trip() {
    let mut rng = Rng(77);
    for &(w, h) in &[(1, 1), (2, 1), (1, 7), (5, 3), (31, 17), (64, 64), (300, 20)] {
        for kind in 0..6 {
            let a: Vec<u8> = (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    match kind {
                        0 => 37,
                        1 => (x * 255 / w.max(1)) as u8,
                        2 => if (x / 4 + y / 3) % 2 == 0 { 0 } else { 255 },
                        3 => rng.below(256) as u8,
                        4 => if rng.below(20) == 0 { rng.below(256) as u8 } else { (y * 3) as u8 },
                        _ => ((x * x + y * 7) % 256) as u8,
                    }
                })
                .collect();
            let payload = crate::webp::vp8::alpha::encode(&a, w, h);
            assert!(payload.len() <= a.len() + 1);
            let back = crate::webp::vp8::decoder::decode_alpha(&payload, w, h).unwrap_or_else(|e| panic!("{w}x{h} kind {kind}: {e}"));
            assert_eq!(back, a, "{w}x{h} kind {kind}");
        }
    }
}

#[test]
fn rejects_bad_input() {
    assert_eq!(lossy(0, 5, &[], 50), Err(EncodeError::InvalidDimensions { width: 0, height: 5 }));
    assert_eq!(lossy(16384, 1, &[0; 16384 * 4], 50), Err(EncodeError::InvalidDimensions { width: 16384, height: 1 }));
    assert_eq!(lossy(2, 2, &[0; 15], 50), Err(EncodeError::BufferSize { expected: 16, actual: 15 }));
    // Out-of-range quality is clamped.
    assert!(lossy(2, 2, &[0; 16], 0).is_ok());
    assert!(lossy(2, 2, &[0; 16], 255).is_ok());
}

/// Encodes raw BGRA files for outside comparison. Each line of the file named by `VP8_JOBS`:
/// `input.bgra width height quality output.webp [decoded.yuv]`. `VP8_TUNE` may override
/// tuning as `name=value` pairs separated by commas.
#[test]
#[ignore]
fn tool() {
    let Ok(jobs) = std::env::var("VP8_JOBS") else { return };
    let mut tuning = Tuning::default();
    if let Ok(t) = std::env::var("VP8_TUNE") {
        for kv in t.split(',').filter(|s| !s.is_empty()) {
            let (k, v) = kv.split_once('=').expect("name=value");
            match k {
                "lambda_y" => tuning.lambda_y = v.parse().unwrap(),
                "lambda_uv" => tuning.lambda_uv = v.parse().unwrap(),
                "round_dc" => tuning.round_dc = v.parse().unwrap(),
                "round_ac" => tuning.round_ac = v.parse().unwrap(),
                "bpred" => tuning.bpred = v == "1",
                "two_pass" => tuning.two_pass = v == "1",
                "rdoq" => tuning.rdoq = v == "1",
                "rdoq_uv" => tuning.rdoq_uv = v == "1",
                "keep_dc" => tuning.rdoq_keep_dc = v == "1",
                "sub_modes" => tuning.sub_modes = v.parse().unwrap(),
                "dc_only" => tuning.dc_only = v == "1",
                _ => panic!("unknown setting {k}"),
            }
        }
    }
    for line in std::fs::read_to_string(jobs).unwrap().lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 5 {
            continue;
        }
        let (w, h): (u32, u32) = (f[1].parse().unwrap(), f[2].parse().unwrap());
        // A quality, or a quantizer index written as `i<index>`.
        let quality = match f[3].strip_prefix('i') {
            Some(qi) => crate::webp::vp8::Quality::Index(qi.parse().unwrap()),
            None => crate::webp::vp8::Quality::Value(f[3].parse().unwrap()),
        };
        let px = std::fs::read(f[0]).unwrap();
        let t0 = std::time::Instant::now();
        let (file, enc) = encode_with(w, h, &px, quality, tuning).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        std::fs::write(f[4], &file).unwrap();
        let pic = decode_webp(&file).unwrap();
        let same = pic.planes.y == enc.recon.y && pic.planes.u == enc.recon.u && pic.planes.v == enc.recon.v;
        let (bytes, level, qi) = (file.len(), pic.filter_level, pic.qi);
        println!("JOB {} bytes={bytes} ms={ms:.1} level={level} qi={qi} self_decode_match={same}", f[4]);
        if let Some(out) = f.get(5) {
            let (w, h) = (w as usize, h as usize);
            let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
            let p = &pic.planes;
            let mut yuv = Vec::with_capacity(w * h * 3 / 2 + 4);
            for y in 0..h {
                yuv.extend_from_slice(&p.y[y * p.y_stride()..y * p.y_stride() + w]);
            }
            for plane in [&p.u, &p.v] {
                for y in 0..ch {
                    yuv.extend_from_slice(&plane[y * p.uv_stride()..y * p.uv_stride() + cw]);
                }
            }
            std::fs::write(out, yuv).unwrap();
        }
    }
}

#[test]
#[ignore]
fn dct_bias_probe() {
    let mut rng = Rng(42);
    let mut sum = [0i64; 16];
    let n = 200_000;
    for _ in 0..n {
        let mut x = [0i32; 16];
        for v in x.iter_mut() {
            *v = rng.below(511) as i32 - 255;
        }
        let back = idct(&fdct(&x));
        for i in 0..16 {
            sum[i] += (x[i] - back[i]) as i64;
        }
    }
    println!("{:?}", sum.map(|s| (s as f64 / n as f64 * 1000.0).round() / 1000.0));
}

#[test]
fn quality_mapping_is_monotonic() {
    let qi: Vec<usize> = (1..=100).map(crate::webp::vp8::encoder::quality_to_qi).collect();
    assert_eq!(qi[0], 127);
    assert_eq!(qi[99], 0);
    assert!(qi.windows(2).all(|w| w[1] <= w[0]), "{qi:?}");
    assert_eq!(crate::webp::vp8::encoder::quality_to_qi(50), 44);
    assert_eq!(crate::webp::vp8::encoder::quality_to_qi(75), 30);
}

/// The frames of an IVF file.
pub(crate) fn ivf(data: &[u8]) -> Vec<&[u8]> {
    let mut frames = Vec::new();
    let mut pos = u16::from_le_bytes([data[6], data[7]]) as usize;
    while pos + 12 <= data.len() {
        let size = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        frames.push(&data[pos + 12..(pos + 12 + size).min(data.len())]);
        pos += 12 + size;
    }
    frames
}

/// The visible part of a picture as I420.
pub(crate) fn i420(p: &crate::webp::vp8::Picture, w: usize, h: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 3 / 2);
    for y in 0..h {
        out.extend_from_slice(&p.y[p.y0 + y * p.stride..][..w]);
    }
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    for plane in [&p.u, &p.v] {
        for y in 0..ch {
            out.extend_from_slice(&plane[p.uv0 + y * p.uv_stride..][..cw]);
        }
    }
    out
}

fn md5_hex(data: &[u8]) -> String {
    let mut md5 = crate::flac::encode::Md5::new();
    md5.update(data);
    md5.finish().iter().map(|b| format!("{b:02x}")).collect()
}

/// A decoder on `threads` threads, or as many as it picks.
fn decoder(threads: Option<usize>) -> crate::webp::vp8::Decoder {
    let mut dec = crate::webp::vp8::Decoder::new();
    if let Some(n) = threads {
        dec.set_threads(n);
    }
    dec
}

/// Thread counts to decode with: the decoder's choice, one, and several.
const THREADS: [Option<usize>; 5] = [None, Some(1), Some(2), Some(3), Some(8)];

/// A clip from another encoder, 71x45 with a hidden frame, decodes to the
/// pictures another decoder gives, on any number of threads.
#[test]
fn decodes_a_clip() {
    for threads in THREADS {
        let mut dec = decoder(threads);
        let (mut all, mut shown) = (Vec::new(), 0);
        for frame in ivf(include_bytes!("testdata/clip.ivf")) {
            let f = dec.decode(frame).unwrap();
            if f.show {
                all.extend(i420(dec.picture(f.picture), f.width, f.height));
                shown += 1;
            }
        }
        assert_eq!(shown, 24);
        assert_eq!(md5_hex(&all), "0d61a4a14bd026689d4cb9298fe34fa3", "{threads:?} threads");
    }
}

/// A frame whose tokens end early fails on any number of threads, and the
/// decoder then decodes the next key frame as a new one would.
#[test]
fn stops_at_short_tokens() {
    let frames = ivf(include_bytes!("testdata/clip.ivf"));
    let key = frames[0];
    let (header, ..) = crate::webp::vp8::read_header(&mut Default::default(), key).unwrap();
    let &(at, size) = header.partitions.last().unwrap();
    let short = &key[..at + size / 4];
    let mut fresh = decoder(Some(1));
    let f = fresh.decode(key).unwrap();
    let want = i420(fresh.picture(f.picture), f.width, f.height);
    for threads in THREADS {
        let mut dec = decoder(threads);
        assert!(dec.decode(short).is_err(), "{threads:?} threads");
        let f = dec.decode(key).unwrap();
        assert!(i420(dec.picture(f.picture), f.width, f.height) == want, "{threads:?} threads");
    }
}

/// Decodes the test vectors in `VP8_VECTORS` (`vp80-00-comprehensive-*.ivf`
/// and their `.md5` files) and compares every shown frame.
#[test]
#[ignore]
fn conformance_vectors() {
    let dir = std::path::PathBuf::from(std::env::var("VP8_VECTORS").expect("VP8_VECTORS"));
    let mut failed = Vec::new();
    for (i, threads) in (1..=18).flat_map(|i| THREADS.map(|t| (i, t))) {
        let name = format!("vp80-00-comprehensive-{i:03}.ivf");
        let Ok(data) = std::fs::read(dir.join(&name)) else { continue };
        let sums = std::fs::read_to_string(dir.join(format!("{name}.md5"))).unwrap();
        let expected: Vec<&str> = sums.lines().filter_map(|l| l.split_whitespace().next()).collect();
        let mut dec = decoder(threads);
        let mut got = Vec::new();
        for (n, frame) in ivf(&data).into_iter().enumerate() {
            match dec.decode(frame) {
                Ok(f) if f.show => got.push(md5_hex(&i420(dec.picture(f.picture), f.width, f.height))),
                Ok(_) => {}
                Err(e) => eprintln!("{name} frame {n}: {e}"),
            }
        }
        let bad = got.iter().zip(&expected).position(|(a, b)| a != b);
        eprintln!("{name} {threads:?}: {} frames, {} expected, first mismatch {bad:?}", got.len(), expected.len());
        if bad.is_some() || got.len() != expected.len() {
            failed.push(format!("{name} {threads:?}"));
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// Decodes `VP8_FILE` (IVF) on one thread and on several, compares it with
/// `VP8_FILE.yuv`, raw I420 from another decoder, then times decoding.
#[test]
#[ignore]
fn matches_reference_decoder() {
    let path = std::env::var("VP8_FILE").expect("VP8_FILE");
    let data = std::fs::read(&path).unwrap();
    let reference = std::fs::read(format!("{path}.yuv")).ok();
    let frames = ivf(&data);
    let mut shown = 0;
    for threads in [Some(1), None] {
        let mut dec = decoder(threads);
        let mut at = 0;
        shown = 0;
        for (n, frame) in frames.iter().enumerate() {
            let f = dec.decode(frame).unwrap_or_else(|e| panic!("frame {n}: {e}"));
            if !f.show {
                continue;
            }
            let pic = i420(dec.picture(f.picture), f.width, f.height);
            if let Some(r) = &reference {
                assert!(r[at..at + pic.len()] == pic[..], "frame {n} (shown {shown}) differs on {threads:?} threads");
            }
            at += pic.len();
            shown += 1;
        }
    }
    for threads in [Some(1), None] {
        let mut best = f64::MAX;
        for _ in 0..3 {
            let start = std::time::Instant::now();
            let mut dec = decoder(threads);
            for frame in &frames {
                dec.decode(frame).unwrap();
            }
            best = best.min(start.elapsed().as_secs_f64());
        }
        let fps = frames.len() as f64 / best;
        eprintln!("{shown} frames match; {fps:.1} frames a second on {threads:?} threads");
    }
}
