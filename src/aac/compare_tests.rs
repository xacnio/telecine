//! Comparison against reference decodes made by an external decoder, plus tool usage counters.
//!
//! These tests are ignored by default. `AACDEC_TEST_DIR` names a directory holding streams as
//! `name.aac` (ADTS) or `name.frames` (see `read_frames`), each with its reference `name.f32`
//! (interleaved little-endian f32). `scripts/make_refs.sh` creates such a directory.

use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::aac::AacDecoder;
use crate::aac::ics::{ChannelStream, NOISE_HCB};
use crate::aac::stereo::MsMask;

/// How often each coding tool appeared while decoding.
#[derive(Debug, Default, Clone)]
pub(crate) struct Stats {
    pub windows: [u64; 4],
    pub kbd: u64,
    pub grouped: u64,
    pub codebooks: [u64; 16],
    pub escapes: u64,
    pub pulse: u64,
    pub tns_long: u64,
    pub tns_short: u64,
    pub common_window: u64,
    pub ms_bands: u64,
    pub correlated_noise: u64,
}

impl Stats {
    pub fn record_channel(&mut self, cs: &ChannelStream) {
        let info = &cs.info;
        self.windows[info.window_sequence as usize] += 1;
        self.kbd += info.window_shape as u64;
        if info.is_short() && info.num_groups < 8 {
            self.grouped += 1;
        }
        for g in 0..info.num_groups {
            for sfb in 0..info.max_sfb {
                self.codebooks[cs.band_type[g][sfb] as usize] += 1;
            }
        }
        self.escapes += cs.quant.iter().filter(|q| q.unsigned_abs() >= 16).count() as u64;
        self.pulse += cs.pulse_present as u64;
        if cs.tns.present {
            let active = |w: usize| cs.tns.filters[w][..cs.tns.n_filt[w]].iter().filter(|f| f.order > 0).count();
            let n: usize = (0..8).map(active).sum();
            if info.is_short() {
                self.tns_short += n as u64;
            } else {
                self.tns_long += n as u64;
            }
        }
    }

    pub fn record_pair(&mut self, l: &ChannelStream, r: &ChannelStream, ms: &MsMask, common: bool) {
        self.record_channel(l);
        self.record_channel(r);
        if !common {
            return;
        }
        self.common_window += 1;
        for g in 0..l.info.num_groups {
            for sfb in 0..l.info.max_sfb {
                let (a, b) = (l.band_type[g][sfb], r.band_type[g][sfb]);
                if ms[g][sfb] && a < NOISE_HCB && b < NOISE_HCB {
                    self.ms_bands += 1;
                }
                if ms[g][sfb] && a == NOISE_HCB && b == NOISE_HCB {
                    self.correlated_noise += 1;
                }
            }
        }
    }

    fn summary(&self) -> String {
        let cb = &self.codebooks;
        let used: Vec<String> = (1..12).filter(|&i| cb[i] > 0).map(|i| i.to_string()).collect();
        let mut s = format!(
            "win L/S/8/E {}/{}/{}/{} kbd {} grouped {} cb [{}] esc {} pulse {} tns {}/{} ms {} is {}/{} pns {} (corr {})",
            self.windows[0],
            self.windows[1],
            self.windows[2],
            self.windows[3],
            self.kbd,
            self.grouped,
            used.join(","),
            self.escapes,
            self.pulse,
            self.tns_long,
            self.tns_short,
            self.ms_bands,
            cb[15],
            cb[14],
            cb[13],
            self.correlated_noise
        );
        s.retain(|c| c != '\n');
        s
    }
}

/// Splits an ADTS stream into raw frames and builds the AudioSpecificConfig from the first header.
pub(crate) fn read_adts(data: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut frames = Vec::new();
    let mut asc = Vec::new();
    let mut pos = 0;
    while pos + 7 <= data.len() {
        let h = &data[pos..pos + 7];
        assert!(h[0] == 0xff && h[1] & 0xf0 == 0xf0, "lost ADTS sync at {pos}");
        let protection_absent = h[1] & 1 == 1;
        let profile = (h[2] >> 6) as u16;
        let rate = ((h[2] >> 2) & 0xf) as u16;
        let chans = (((h[2] & 1) << 2) | (h[3] >> 6)) as u16;
        let len = (((h[3] & 3) as usize) << 11) | ((h[4] as usize) << 3) | (h[5] >> 5) as usize;
        assert_eq!(h[6] & 3, 0, "multiple raw blocks per ADTS frame");
        if asc.is_empty() {
            let v = ((profile + 1) << 11) | (rate << 7) | (chans << 3);
            asc = v.to_be_bytes().to_vec();
        }
        let head = if protection_absent { 7 } else { 9 };
        frames.push(data[pos + head..pos + len].to_vec());
        pos += len;
    }
    (asc, frames)
}

/// Reads the simple frame container written by `scripts/mp4_frames.py`:
/// `u32le asc_len, asc, (u32le len, frame)*`.
pub(crate) fn read_frames(data: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut pos = 0;
    let mut next = || {
        let n = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        let v = data[pos + 4..pos + 4 + n].to_vec();
        pos += 4 + n;
        (v, pos >= data.len())
    };
    let (asc, mut done) = next();
    let mut frames = Vec::new();
    while !done {
        let (f, d) = next();
        frames.push(f);
        done = d;
    }
    (asc, frames)
}

fn load_stream(path: &Path) -> (Vec<u8>, Vec<Vec<u8>>) {
    let data = std::fs::read(path).unwrap();
    if path.extension().is_some_and(|e| e == "aac") { read_adts(&data) } else { read_frames(&data) }
}

fn test_files() -> Option<Vec<PathBuf>> {
    let dir = std::env::var_os("AACDEC_TEST_DIR")?;
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "aac" || e == "frames") && p.with_extension("f32").exists())
        .collect();
    files.sort();
    Some(files)
}

struct Decoded {
    samples: Vec<f32>,
    channels: usize,
    errors: usize,
    stats: Stats,
}

fn decode_file(path: &Path) -> Result<Decoded, crate::aac::DecodeError> {
    let (asc, frames) = load_stream(path);
    let mut dec = AacDecoder::new(&asc)?;
    let channels = dec.format().1 as usize;
    let mut samples = Vec::with_capacity(frames.len() * 1024 * channels);
    let mut errors = 0;
    for f in &frames {
        match dec.decode(f) {
            Ok(s) => samples.extend_from_slice(&s),
            Err(e) => {
                if errors == 0 {
                    eprintln!("{}: {e}", path.display());
                }
                errors += 1;
                samples.extend(std::iter::repeat_n(0.0, 1024 * channels));
            }
        }
    }
    Ok(Decoded { samples, channels, errors, stats: dec.stats.clone() })
}

#[test]
#[ignore]
fn compare_with_reference() {
    let Some(files) = test_files() else {
        eprintln!("AACDEC_TEST_DIR not set");
        return;
    };
    let mut failures = Vec::new();
    println!("{:<34} {:>3} {:>9} {:>9} {:>10} {:>7} {:>8}", "file", "ch", "len ok", "max diff", "SNR dB", "ch dB", "blk dB");
    for path in &files {
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        let d = match decode_file(path) {
            Ok(d) => d,
            Err(e) => {
                println!("{name:<34} refused: {e}");
                if !matches!(e, crate::aac::DecodeError::Unsupported(_)) {
                    failures.push(name);
                }
                continue;
            }
        };
        let reference: Vec<f32> = std::fs::read(path.with_extension("f32"))
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let len_ok = d.samples.len() == reference.len();
        let n = d.samples.len().min(reference.len());
        let (mut max_diff, mut sig, mut err, mut e_dec) = (0f64, 0f64, 0f64, 0f64);
        for (&a, &b) in d.samples[..n].iter().zip(&reference[..n]) {
            let diff = (a as f64 - b as f64).abs();
            max_diff = max_diff.max(diff);
            sig += (b as f64).powi(2);
            err += diff * diff;
            e_dec += (a as f64).powi(2);
        }
        let snr = 10.0 * (sig / err.max(1e-30)).log10();
        let nrg_db = 10.0 * (e_dec / sig.max(1e-30)).log10();
        // Energy per channel and 1024-sample block, for streams with noise substitution.
        let block = 1024 * d.channels;
        let mut worst_block = 0f64;
        let mut worst_channel = 0f64;
        for c in 0..d.channels {
            let (mut ta, mut tb) = (0f64, 0f64);
            for (a, b) in d.samples[..n].chunks(block).zip(reference[..n].chunks(block)) {
                let ea: f64 = a.iter().skip(c).step_by(d.channels).map(|&v| (v as f64).powi(2)).sum();
                let eb: f64 = b.iter().skip(c).step_by(d.channels).map(|&v| (v as f64).powi(2)).sum();
                (ta, tb) = (ta + ea, tb + eb);
                if eb > 1e-6 * 1024.0 {
                    worst_block = worst_block.max((10.0 * (ea / eb).log10()).abs());
                }
            }
            worst_channel = worst_channel.max((10.0 * (ta / tb.max(1e-30)).log10()).abs());
        }
        let pns = d.stats.codebooks[NOISE_HCB as usize] > 0;
        println!(
            "{:<34} {:>3} {:>9} {:>9.2e} {:>10.1} {:>7.3} {:>8.2}{}",
            name,
            d.channels,
            if len_ok { "yes" } else { "NO" },
            max_diff,
            snr,
            worst_channel,
            worst_block,
            if d.errors > 0 { format!("  {} frame errors", d.errors) } else { String::new() }
        );
        println!("    {}", d.stats.summary());
        let ok = len_ok && d.errors == 0 && nrg_db.abs() < 0.1 && if pns { worst_channel < 0.2 } else { max_diff < 1e-4 };
        if !ok {
            failures.push(name);
        }
    }
    assert!(failures.is_empty(), "failed: {failures:?}");
}

#[test]
#[ignore]
fn reference_files_survive_bit_errors() {
    let Some(files) = test_files() else { return };
    let mut seed = 0x9e37_79b9u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let passes: usize = std::env::var("AACDEC_FUZZ_PASSES").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let mut decoded = 0usize;
    for path in files.iter().cycle().take(files.len() * passes) {
        let (asc, frames) = load_stream(path);
        let Ok(mut dec) = AacDecoder::new(&asc) else { continue };
        for f in &frames {
            let mut f = f.clone();
            for _ in 0..1 + next() % 4 {
                if !f.is_empty() {
                    let i = next() as usize % f.len();
                    f[i] ^= 1 << (next() % 8);
                }
            }
            if next() % 8 == 0 {
                f.truncate(next() as usize % (f.len() + 1));
            }
            // Now and then random bytes after an intact first element header.
            if next() % 64 == 0 {
                for b in f.iter_mut().skip(1) {
                    *b = next() as u8;
                }
            }
            if let Ok(out) = dec.decode(&f) {
                decoded += 1;
                let ch = dec.format().1 as usize;
                assert!(out.len() % ch == 0 && matches!(out.len() / ch, 1024 | 2048), "{} samples", out.len());
            }
        }
    }
    eprintln!("damaged frames that still decoded: {decoded}");
}

/// Run with `--release`: decodes `AACDEC_SPEED_FILE` (`AACDEC_SPEED_REPEAT` times, default 1)
/// and prints the time taken.
#[test]
#[ignore]
fn speed() {
    let Some(path) = std::env::var_os("AACDEC_SPEED_FILE") else {
        eprintln!("AACDEC_SPEED_FILE not set");
        return;
    };
    let repeat: usize = std::env::var("AACDEC_SPEED_REPEAT").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let (asc, frames) = load_stream(Path::new(&path));
    let mut dec = AacDecoder::new(&asc).unwrap();
    let start = Instant::now();
    let mut total = 0usize;
    for _ in 0..repeat {
        dec.reset();
        for f in &frames {
            total += dec.decode(f).unwrap().len();
        }
    }
    let (rate, channels) = dec.format();
    let frames = frames.len() * repeat;
    let secs = start.elapsed().as_secs_f64();
    let audio = total as f64 / channels as f64 / rate as f64;
    println!("decoded {audio:.1} s of audio ({frames} frames) in {secs:.3} s, {:.0}x real time", audio / secs);
}


/// HE-AAC streams: `AACDEC_HE_DIR` holds `.frames` files with `.f32` references. The reference
/// channel count is derived from its length. Prints length, delay, SNR overall and per channel.
/// Streams whose reference decode is known to be off: on al_sbr_ps_04 (IPD/OPD) the external
/// decoder is 96 dB from the conformance output, which this decoder matches. No SNR bar.
const LOOSE_REF: [&str; 1] = ["al_sbr_ps_04_new"];

#[test]
#[ignore]
fn compare_he_with_reference() {
    let Some(dir) = std::env::var_os("AACDEC_HE_DIR") else {
        eprintln!("AACDEC_HE_DIR not set");
        return;
    };
    let only = std::env::var("AACDEC_ONLY").ok();
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "frames") && p.with_extension("f32").exists())
        .filter(|p| only.as_ref().is_none_or(|o| p.to_string_lossy().contains(o.as_str())))
        .collect();
    files.sort();
    let mut failures = Vec::new();
    let head = ["file", "rate", "ch/ref", "len", "delay", "SNR dB", "max diff"];
    let [a, b, c, d, e, f, g] = head;
    println!("{a:<26} {b:>7} {c:>6} {d:>4} {e:>6} {f:>8} {g:>8}  per channel SNR dB");
    for path in &files {
        let name = path.file_stem().unwrap().to_string_lossy().to_string();
        let (asc, frames) = load_stream(path);
        let mut dec = match AacDecoder::new(&asc) {
            Ok(d) => d,
            Err(e) => {
                println!("{name:<26} refused: {e}");
                if !matches!(e, crate::aac::DecodeError::Unsupported(_)) {
                    failures.push(name);
                }
                continue;
            }
        };
        let fmt0 = dec.format();
        let mut out = Vec::new();
        let mut errors = 0;
        let mut first_err = None;
        for f in &frames {
            match dec.decode(f) {
                Ok(s) => out.extend_from_slice(&s),
                Err(e) => {
                    errors += 1;
                    first_err.get_or_insert(e);
                    let (_, ch) = dec.format();
                    let len = out.len().checked_div(ch as usize).unwrap_or(2048).max(1);
                    let per_frame = if out.is_empty() { 2048 } else { len / (frames.len().max(1)) };
                    out.extend(std::iter::repeat_n(0.0, per_frame.max(1024) * ch as usize));
                }
            }
        }
        let (rate, ch) = dec.format();
        let ch = ch as usize;
        let reference: Vec<f32> = std::fs::read(path.with_extension("f32"))
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let ours_per_ch = out.len() / ch;
        let ref_ch = ((reference.len() as f64 / ours_per_ch as f64).round() as usize).max(1);
        let len_ok = reference.len() == ours_per_ch * ref_ch;
        // Our channel c against reference channel c (mono against both reference channels).
        let n = ours_per_ch.min(reference.len() / ref_ch).max(200);
        let get = |c: usize, i: usize| out[i * ch + c.min(ch - 1)] as f64;
        let refv = |c: usize, i: usize| reference[i * ref_ch + c] as f64;
        // Delay: the shift of channel 0 against the reference with the smallest error.
        let delay = {
            let (start, len) = (n / 3, 16384.min(n / 3));
            let mut best = (f64::MAX, 0i64);
            for lag in -64i64..=64 {
                let mut err = 0.0;
                for i in start..start + len {
                    let j = (i as i64 + lag) as usize;
                    err += (get(0, i) - refv(0, j)).powi(2);
                }
                if err < best.0 {
                    best = (err, lag);
                }
            }
            best.1
        };
        let mut per = Vec::new();
        let (mut sig_all, mut err_all, mut max_diff) = (0f64, 0f64, 0f64);
        for c in 0..ref_ch {
            let (mut sig, mut err) = (0f64, 0f64);
            for i in 0..n {
                let d = get(c, i) - refv(c, i);
                sig += refv(c, i).powi(2);
                err += d * d;
                max_diff = max_diff.max(d.abs());
            }
            sig_all += sig;
            err_all += err;
            per.push(10.0 * (sig / err.max(1e-30)).log10());
        }
        let snr = 10.0 * (sig_all / err_all.max(1e-30)).log10();
        println!(
            "{:<26} {:>7} {:>3}/{:<2} {:>4} {:>6} {:>8.1} {:>8.1e}  {}{}{}",
            name,
            rate,
            ch,
            ref_ch,
            if len_ok { "ok" } else { "NO" },
            delay,
            snr,
            max_diff,
            per.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(" "),
            if fmt0 != dec.format() { format!("  (format {fmt0:?} at start)") } else { String::new() },
            first_err.map(|e| format!("  {errors} frame errors, first: {e}")).unwrap_or_default(),
        );
        // Streams that use a feature this decoder refuses only need to refuse it cleanly.
        if matches!(first_err, Some(crate::aac::DecodeError::Unsupported(_))) {
            continue;
        }
        // Streams with a doubtful reference, compared per second.
        let loose = LOOSE_REF.contains(&name.as_str());
        if loose {
            let sec = rate as usize;
            // SNR per second, and the L/R level difference in dB (ours / reference).
            let mut line = String::from("    per second, SNR dB [L/R dB ours/ref]:");
            for s0 in (0..n).step_by(sec) {
                let (mut sig, mut err) = (0f64, 0f64);
                let (mut lr, mut lr_ref) = ([1e-30f64; 2], [1e-30f64; 2]);
                for i in s0..(s0 + sec).min(n) {
                    for c in 0..ref_ch {
                        sig += refv(c, i).powi(2);
                        err += (get(c, i) - refv(c, i)).powi(2);
                        lr[c.min(1)] += get(c, i).powi(2);
                        lr_ref[c.min(1)] += refv(c, i).powi(2);
                    }
                }
                let db = |e: [f64; 2]| 10.0 * (e[0] / e[1]).log10();
                line += &format!(" {:.0} [{:.1}/{:.1}]", 10.0 * (sig / err.max(1e-30)).log10(), db(lr), db(lr_ref));
            }
            println!("{line}");
        }
        if !len_ok || errors > 0 || ch != ref_ch || (snr < 100.0 && !loose) {
            failures.push(name);
        }
    }
    assert!(failures.is_empty(), "failed: {failures:?}");
}

