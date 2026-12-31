//! Layers I and II: subband samples coded with fixed bit allocations.

use super::Header;
use super::bits::BitReader;
use super::synth::Synth;
use super::tables::{ALLOC_A, ALLOC_B, ALLOC_C, ALLOC_D, ALLOC_LSF, QUANT_CLASSES, Tables, tables};

/// Requantizes a code of a quantizer with `levels` steps to -1..1.
#[inline]
fn dequantize(code: u32, levels: u32) -> f32 {
    (2.0 * code as f32 - (levels - 1) as f32) / levels as f32
}

fn reader_after_header<'a>(header: &Header, frame: &'a [u8]) -> BitReader<'a> {
    let mut br = BitReader::new(frame);
    br.skip(32);
    if header.crc {
        br.skip(16);
    }
    br
}

/// First subband shared by both channels in joint stereo.
fn joint_bound(header: &Header, limit: usize) -> usize {
    if header.mode == 1 { (4 * (header.mode_ext as usize + 1)).min(limit) } else { limit }
}

fn synthesize(t: &Tables, synth: &mut [Synth; 2], samples: &[[f32; 32]; 2], nch: usize, slot: usize, pcm: &mut [f32]) {
    for ch in 0..nch {
        let start = slot * 32 * nch + ch;
        if let Some(out) = pcm.get_mut(start..) {
            synth[ch].process(t, &samples[ch], out, nch);
        }
    }
}

pub(crate) fn decode_layer1(header: &Header, frame: &[u8], synth: &mut [Synth; 2], pcm: &mut [f32]) {
    let t = tables();
    let nch = header.channels();
    let bound = joint_bound(header, 32);
    let mut br = reader_after_header(header, frame);

    let mut alloc = [[0u8; 32]; 2];
    for sb in 0..32 {
        if sb < bound {
            for a in alloc.iter_mut().take(nch) {
                a[sb] = br.read(4) as u8;
            }
        } else {
            let a = br.read(4) as u8;
            alloc[0][sb] = a;
            alloc[1][sb] = a;
        }
    }
    // Allocation 15 is forbidden: treat the frame as damaged.
    if alloc.iter().take(nch).any(|a| a.contains(&15)) {
        silence(t, synth, nch, 12, pcm);
        return;
    }
    let mut scale = [[0f32; 32]; 2];
    for sb in 0..32 {
        for ch in 0..nch {
            if alloc[ch][sb] != 0 {
                scale[ch][sb] = t.l12_scale[br.read(6) as usize];
            }
        }
    }
    let mut samples = [[0f32; 32]; 2];
    for slot in 0..12 {
        for sb in 0..32 {
            if sb < bound {
                for ch in 0..nch {
                    let a = alloc[ch][sb] as u32;
                    samples[ch][sb] = if a == 0 {
                        0.0
                    } else {
                        dequantize(br.read(a + 1), (1 << (a + 1)) - 1) * scale[ch][sb]
                    };
                }
            } else {
                let a = alloc[0][sb] as u32;
                let v = if a == 0 { 0.0 } else { dequantize(br.read(a + 1), (1 << (a + 1)) - 1) };
                for ch in 0..nch {
                    samples[ch][sb] = v * scale[ch][sb];
                }
            }
        }
        synthesize(t, synth, &samples, nch, slot, pcm);
    }
}

/// Picks the Layer II allocation table from the bit rate per channel.
fn layer2_table(header: &Header) -> &'static [&'static [u8]] {
    if header.lsf {
        return &ALLOC_LSF;
    }
    let per_channel = header.bitrate / header.channels() as u32;
    let rate = header.sample_rate;
    if (56..=80).contains(&per_channel) || (rate == 48000 && per_channel >= 56) {
        &ALLOC_A
    } else if per_channel >= 96 {
        &ALLOC_B
    } else if rate != 32000 {
        &ALLOC_C
    } else {
        &ALLOC_D
    }
}

pub(crate) fn decode_layer2(header: &Header, frame: &[u8], synth: &mut [Synth; 2], pcm: &mut [f32]) {
    let t = tables();
    let nch = header.channels();
    let table = layer2_table(header);
    let sblimit = table.len();
    let bound = joint_bound(header, sblimit);
    let mut br = reader_after_header(header, frame);

    // Quantization class per channel and subband.
    let mut class: [[Option<u8>; 32]; 2] = [[None; 32]; 2];
    for (sb, list) in table.iter().enumerate() {
        let nbal = match list.len() {
            15 => 4,
            7 => 3,
            _ => 2,
        };
        let lookup = |code: u32| if code == 0 { None } else { list.get(code as usize - 1).copied() };
        if sb < bound {
            for c in class.iter_mut().take(nch) {
                c[sb] = lookup(br.read(nbal));
            }
        } else {
            let c = lookup(br.read(nbal));
            class[0][sb] = c;
            class[1][sb] = c;
        }
    }

    let mut scfsi = [[0u8; 32]; 2];
    for sb in 0..sblimit {
        for ch in 0..nch {
            if class[ch][sb].is_some() {
                scfsi[ch][sb] = br.read(2) as u8;
            }
        }
    }
    // Scale factor for each of the three parts of the frame.
    let mut scale = [[[0f32; 3]; 32]; 2];
    for sb in 0..sblimit {
        for ch in 0..nch {
            if class[ch][sb].is_none() {
                continue;
            }
            let mut read = || t.l12_scale[br.read(6) as usize];
            scale[ch][sb] = match scfsi[ch][sb] {
                0 => [read(), read(), read()],
                1 => {
                    let a = read();
                    let b = read();
                    [a, a, b]
                }
                2 => {
                    let a = read();
                    [a, a, a]
                }
                _ => {
                    let a = read();
                    let b = read();
                    [a, b, b]
                }
            };
        }
    }

    let mut samples = [[[0f32; 32]; 3]; 2];
    for granule in 0..12 {
        let part = granule / 4;
        for sb in 0..sblimit {
            let channels = if sb < bound { nch } else { 1 };
            for (ch, class) in class.iter().enumerate().take(channels) {
                let mut codes = [0f32; 3];
                if let Some(c) = class[sb] {
                    let (levels, bits, grouped) = QUANT_CLASSES[c as usize];
                    if grouped {
                        let mut v = br.read(bits as u32);
                        for code in codes.iter_mut() {
                            *code = dequantize(v % levels, levels);
                            v /= levels;
                        }
                    } else {
                        for code in codes.iter_mut() {
                            *code = dequantize(br.read(bits as u32), levels);
                        }
                    }
                }
                let targets = if sb < bound { ch..ch + 1 } else { 0..nch };
                for target in targets {
                    for j in 0..3 {
                        samples[target][j][sb] = codes[j] * scale[target][sb][part];
                    }
                }
            }
        }
        for j in 0..3 {
            let s = [samples[0][j], samples[1][j]];
            synthesize(t, synth, &s, nch, granule * 3 + j, pcm);
        }
    }
}

/// Runs the filterbank on zero input, so the output fades out the previous frame.
fn silence(t: &Tables, synth: &mut [Synth; 2], nch: usize, slots: usize, pcm: &mut [f32]) {
    let zero = [[0f32; 32]; 2];
    for slot in 0..slots {
        synthesize(t, synth, &zero, nch, slot, pcm);
    }
}
