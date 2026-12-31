//! Layer III: Huffman-coded MDCT lines, bit reservoir, joint stereo and the
//! hybrid (MDCT + polyphase) filterbank.

use super::Header;
use super::bits::BitReader;
use super::huffman::TABLE_SELECT;
use super::synth::Synth;
use super::tables::{NR_OF_SFB, POW43_LEN, PRETAB, SFB_LONG, SFB_SHORT, SLEN, Tables, tables};

/// Bytes of past main data kept for main_data_begin; the largest back
/// reference is 511 bytes.
const RESERVOIR_KEEP: usize = 2048;

/// Side information for one granule of one channel.
#[derive(Clone, Copy, Default)]
struct Granule {
    part2_3_length: usize,
    big_values: usize,
    global_gain: i32,
    scalefac_compress: u32,
    block_type: u8,
    mixed: bool,
    table_select: [u8; 3],
    subblock_gain: [u8; 3],
    /// Where the second and third Huffman regions start, in lines.
    region1_start: usize,
    region2_start: usize,
    preflag: bool,
    scalefac_scale: bool,
    count1_table_b: bool,
}

struct SideInfo {
    main_data_begin: usize,
    scfsi: [[bool; 4]; 2],
    granules: [[Granule; 2]; 2],
}

/// Scale factors of one granule and channel. The `*_max` arrays hold the
/// largest codable value per band, which marks an illegal intensity
/// position in MPEG-2.
#[derive(Clone, Copy)]
struct ScaleFactors {
    long: [u8; 22],
    short: [[u8; 3]; 13],
    long_max: [u8; 22],
    short_max: [u8; 13],
}

impl Default for ScaleFactors {
    fn default() -> Self {
        Self { long: [0; 22], short: [[0; 3]; 13], long_max: [7; 22], short_max: [7; 13] }
    }
}

const LONG: u8 = 3;

/// A run of lines that share one scale factor: a long band, or one window
/// of a short band.
#[derive(Clone, Copy, Default)]
struct Band {
    start: usize,
    end: usize,
    sfb: usize,
    /// Window 0..3 for short bands, `LONG` for long ones.
    win: u8,
}

/// Bands in the order their lines are coded.
fn band_layout(g: &Granule, sr_index: usize, out: &mut [Band; 40]) -> usize {
    let sl = &SFB_LONG[sr_index];
    let ss = &SFB_SHORT[sr_index];
    let mut n = 0;
    if g.block_type != 2 {
        for sfb in 0..22 {
            out[n] = Band { start: sl[sfb] as usize, end: sl[sfb + 1] as usize, sfb, win: LONG };
            n += 1;
        }
        return n;
    }
    let mut first_short = 0;
    if g.mixed {
        // The two lowest subbands (36 lines) use long bands.
        for sfb in 0..22 {
            if sl[sfb + 1] > 36 {
                break;
            }
            out[n] = Band { start: sl[sfb] as usize, end: sl[sfb + 1] as usize, sfb, win: LONG };
            n += 1;
        }
        first_short = 3;
    }
    for sfb in first_short..13 {
        let width = (ss[sfb + 1] - ss[sfb]) as usize;
        let base = 3 * ss[sfb] as usize;
        for win in 0..3 {
            out[n] = Band { start: base + win * width, end: base + (win + 1) * width, sfb, win: win as u8 };
            n += 1;
        }
    }
    n
}

pub(crate) struct Layer3 {
    reservoir: Vec<u8>,
    /// Second half of the last IMDCT output, per channel and subband.
    overlap: [[f32; 576]; 2],
    /// Scale factors of the previous granule, reused through scfsi.
    scalefactors: [ScaleFactors; 2],
}

impl Layer3 {
    pub(crate) fn new() -> Self {
        Self { reservoir: Vec::new(), overlap: [[0.0; 576]; 2], scalefactors: [ScaleFactors::default(); 2] }
    }

    pub(crate) fn reset(&mut self) {
        self.reservoir.clear();
        self.overlap = [[0.0; 576]; 2];
        self.scalefactors = [ScaleFactors::default(); 2];
    }

    pub(crate) fn decode_frame(&mut self, header: &Header, frame: &[u8], synth: &mut [Synth; 2], pcm: &mut [f32]) {
        let t = tables();
        let nch = header.channels();
        let ngr = if header.lsf { 1 } else { 2 };

        let mut br = BitReader::new(frame);
        br.skip(32);
        if header.crc {
            br.skip(16);
        }
        let side = read_side_info(header, &mut br);
        let main = frame.get(br.pos() / 8..).unwrap_or(&[]);

        // Locate this frame's main data in the reservoir. When it starts
        // before the data we have, the frame decodes to silence.
        let begin = side.as_ref().map_or(0, |s| s.main_data_begin);
        let start = self.reservoir.len().checked_sub(begin);
        let mut reservoir = std::mem::take(&mut self.reservoir);
        reservoir.extend_from_slice(main);
        let side = match (side, start) {
            (Some(s), Some(_)) => Some(s),
            _ => None,
        };
        let data = &reservoir[start.unwrap_or(0)..];
        let mut br = BitReader::new(data);

        let mut xr = [[0f32; 576]; 2];
        for gr in 0..ngr {
            let mut granules = [Granule::default(); 2];
            let mut intensity_scale = false;
            if let Some(side) = &side {
                granules = side.granules[gr];
                for ch in 0..nch {
                    let g = &mut granules[ch];
                    let part2_start = br.pos();
                    let sf = &mut self.scalefactors[ch];
                    if header.lsf {
                        let right_is = ch == 1 && header.mode == 1 && header.mode_ext & 1 != 0;
                        intensity_scale |= read_scalefactors_lsf(&mut br, g, right_is, sf);
                    } else {
                        read_scalefactors(&mut br, g, &side.scfsi[ch], gr, sf);
                    }
                    let end = part2_start + g.part2_3_length;
                    let mut is = [0i32; 576];
                    let nonzero = read_huffman(t, &mut br, g, end, &mut is);
                    dequantize(t, g, sf, header.sr_index, &is, nonzero, &mut xr[ch]);
                    br.set_pos(end);
                }
                if nch == 2 && header.mode == 1 {
                    let [left, right] = &mut xr;
                    stereo(header, &granules[1], &self.scalefactors[1], intensity_scale, left, right);
                }
            } else {
                xr = [[0.0; 576]; 2];
            }
            for ch in 0..nch {
                let g = &granules[ch];
                if g.block_type == 2 {
                    reorder(g, header.sr_index, &mut xr[ch]);
                }
                alias_reduce(t, g, &mut xr[ch]);
                hybrid(t, g, &mut xr[ch], &mut self.overlap[ch]);
                for slot in 0..18 {
                    let input: [f32; 32] = std::array::from_fn(|sb| xr[ch][sb * 18 + slot]);
                    let offset = (gr * 576 + slot * 32) * nch + ch;
                    if let Some(out) = pcm.get_mut(offset..) {
                        synth[ch].process(t, &input, out, nch);
                    }
                }
            }
        }

        if reservoir.len() > 2 * RESERVOIR_KEEP {
            reservoir.drain(..reservoir.len() - RESERVOIR_KEEP);
        }
        self.reservoir = reservoir;
    }
}

fn read_side_info(header: &Header, br: &mut BitReader) -> Option<SideInfo> {
    let nch = header.channels();
    let lsf = header.lsf;
    let mut side = SideInfo {
        main_data_begin: br.read(if lsf { 8 } else { 9 }) as usize,
        scfsi: [[false; 4]; 2],
        granules: [[Granule::default(); 2]; 2],
    };
    br.skip(match (lsf, nch) {
        (true, 1) => 1,
        (true, _) => 2,
        (false, 1) => 5,
        (false, _) => 3,
    });
    if !lsf {
        for scfsi in side.scfsi.iter_mut().take(nch) {
            for s in scfsi.iter_mut() {
                *s = br.bit();
            }
        }
    }
    let sl = &SFB_LONG[header.sr_index];
    let ss = &SFB_SHORT[header.sr_index];
    let mut valid = true;
    for granules in side.granules.iter_mut().take(if lsf { 1 } else { 2 }) {
        for g in granules.iter_mut().take(nch) {
            g.part2_3_length = br.read(12) as usize;
            g.big_values = br.read(9) as usize;
            g.global_gain = br.read(8) as i32;
            g.scalefac_compress = br.read(if lsf { 9 } else { 4 });
            if br.bit() {
                g.block_type = br.read(2) as u8;
                g.mixed = br.bit();
                g.table_select = [br.read(5) as u8, br.read(5) as u8, 0];
                for sg in g.subblock_gain.iter_mut() {
                    *sg = br.read(3) as u8;
                }
                // Implicit region0_count of 7 (8 for pure short blocks).
                g.region1_start =
                    if g.block_type == 2 && !g.mixed { 3 * ss[3] as usize } else { sl[8] as usize };
                g.region2_start = 576;
                if g.block_type == 0 {
                    valid = false;
                }
            } else {
                g.table_select = [br.read(5) as u8, br.read(5) as u8, br.read(5) as u8];
                let r0 = br.read(4) as usize;
                let r1 = br.read(3) as usize;
                g.region1_start = sl[(r0 + 1).min(22)] as usize;
                g.region2_start = sl[(r0 + r1 + 2).min(22)] as usize;
            }
            g.preflag = !lsf && br.bit();
            g.scalefac_scale = br.bit();
            g.count1_table_b = br.bit();
            if g.big_values > 288 {
                valid = false;
            }
        }
    }
    valid.then_some(side)
}

/// MPEG-1 scale factors.
fn read_scalefactors(br: &mut BitReader, g: &Granule, scfsi: &[bool; 4], gr: usize, sf: &mut ScaleFactors) {
    let c = g.scalefac_compress as usize & 15;
    let slen1 = SLEN[0][c] as u32;
    let slen2 = SLEN[1][c] as u32;
    sf.long_max = [7; 22];
    sf.short_max = [7; 13];
    if g.block_type == 2 {
        let first_short = if g.mixed {
            for v in &mut sf.long[..8] {
                *v = br.read(slen1) as u8;
            }
            3
        } else {
            0
        };
        for (sfb, windows) in sf.short.iter_mut().enumerate().take(12).skip(first_short) {
            let len = if sfb < 6 { slen1 } else { slen2 };
            for v in windows.iter_mut() {
                *v = br.read(len) as u8;
            }
        }
        sf.short[12] = [0; 3];
    } else {
        const GROUPS: [(usize, usize); 4] = [(0, 6), (6, 11), (11, 16), (16, 21)];
        for (i, &(a, b)) in GROUPS.iter().enumerate() {
            if gr == 1 && scfsi[i] {
                continue;
            }
            let len = if i < 2 { slen1 } else { slen2 };
            for v in &mut sf.long[a..b] {
                *v = br.read(len) as u8;
            }
        }
        sf.long[21] = 0;
    }
}

/// MPEG-2 scale factors. Returns the intensity scale bit for the right
/// channel of an intensity stereo frame.
fn read_scalefactors_lsf(br: &mut BitReader, g: &mut Granule, right_is: bool, sf: &mut ScaleFactors) -> bool {
    let c = g.scalefac_compress;
    let mut intensity_scale = false;
    let (slen, table) = if !right_is {
        if c < 400 {
            ([(c >> 4) / 5, (c >> 4) % 5, (c & 15) >> 2, c & 3], 0)
        } else if c < 500 {
            let c = c - 400;
            ([(c >> 2) / 5, (c >> 2) % 5, c & 3, 0], 1)
        } else {
            let c = c - 500;
            g.preflag = true;
            ([c / 3, c % 3, 0, 0], 2)
        }
    } else {
        intensity_scale = c & 1 != 0;
        let c = c >> 1;
        if c < 180 {
            ([c / 36, (c % 36) / 6, c % 6, 0], 3)
        } else if c < 244 {
            let c = c - 180;
            ([(c & 63) >> 4, (c & 15) >> 2, c & 3, 0], 4)
        } else {
            let c = c - 244;
            ([c / 3, c % 3, 0, 0], 5)
        }
    };
    let kind = match (g.block_type, g.mixed) {
        (2, false) => 1,
        (2, true) => 2,
        _ => 0,
    };
    *sf = ScaleFactors::default();
    let mut slot = 0;
    for (group, &count) in NR_OF_SFB[table][kind].iter().enumerate() {
        let len = slen[group].min(15);
        let max = ((1u32 << len) - 1).min(255) as u8;
        for _ in 0..count {
            let v = br.read(len) as u8;
            match kind {
                0 => {
                    sf.long[slot] = v;
                    sf.long_max[slot] = max;
                }
                1 => {
                    sf.short[slot / 3][slot % 3] = v;
                    sf.short_max[slot / 3] = max;
                }
                _ if slot < 6 => {
                    sf.long[slot] = v;
                    sf.long_max[slot] = max;
                }
                _ => {
                    let s = slot - 6;
                    sf.short[3 + s / 3][s % 3] = v;
                    sf.short_max[3 + s / 3] = max;
                }
            }
            slot += 1;
        }
    }
    // Bands without a coded scale factor take the limit of the band below.
    sf.long_max[21] = sf.long_max[20];
    sf.short_max[12] = sf.short_max[11];
    intensity_scale
}

/// Decodes the Huffman part of one granule and channel. Returns the number
/// of lines that may be nonzero.
fn read_huffman(t: &Tables, br: &mut BitReader, g: &Granule, end: usize, is: &mut [i32; 576]) -> usize {
    let big_end = g.big_values * 2;
    let regions = [g.region1_start.min(big_end), g.region2_start.min(big_end), big_end];
    let mut i = 0;
    for (r, &limit) in regions.iter().enumerate() {
        if i >= limit {
            continue;
        }
        let Some((table, linbits)) = TABLE_SELECT[g.table_select[r] as usize & 31] else {
            // Table 0 codes zeros; tables 4 and 14 do not exist.
            if g.table_select[r] != 0 {
                return 0;
            }
            i = limit;
            continue;
        };
        let lut = &t.huffman.pairs[table as usize];
        let linbits = linbits as u32;
        while i < limit {
            let Some(v) = lut.decode(br) else {
                is[..i].fill(0);
                return 0;
            };
            let mut x = (v >> 4) as i32;
            let mut y = (v & 15) as i32;
            if x == 15 && linbits > 0 {
                x += br.read(linbits) as i32;
            }
            if x != 0 && br.bit() {
                x = -x;
            }
            if y == 15 && linbits > 0 {
                y += br.read(linbits) as i32;
            }
            if y != 0 && br.bit() {
                y = -y;
            }
            is[i] = x;
            is[i + 1] = y;
            i += 2;
        }
    }
    // Count1 region: quadruples of -1, 0, 1 until the part ends.
    while i + 4 <= 576 && br.pos() < end {
        let v = if g.count1_table_b {
            !br.read(4) & 15
        } else {
            match t.huffman.quad_a.decode(br) {
                Some(v) => v as u32,
                None => break,
            }
        };
        let mut q = [0i32; 4];
        for (k, q) in q.iter_mut().enumerate() {
            if v & (8 >> k) != 0 {
                *q = if br.bit() { -1 } else { 1 };
            }
        }
        // A quadruple that runs past the end of the part is not used.
        if br.pos() > end {
            break;
        }
        is[i..i + 4].copy_from_slice(&q);
        i += 4;
    }
    i
}

fn dequantize(
    t: &Tables,
    g: &Granule,
    sf: &ScaleFactors,
    sr_index: usize,
    is: &[i32; 576],
    nonzero: usize,
    xr: &mut [f32; 576],
) {
    xr.fill(0.0);
    let mut bands = [Band::default(); 40];
    let n = band_layout(g, sr_index, &mut bands);
    // Exponents in steps of 2^(1/4).
    let sf_shift = if g.scalefac_scale { 4 } else { 2 };
    let base = g.global_gain - 210;
    for b in &bands[..n] {
        if b.start >= nonzero {
            break;
        }
        let exp = if b.win == LONG {
            let pre = if g.preflag { PRETAB[b.sfb] as i32 } else { 0 };
            base - sf_shift * (sf.long[b.sfb] as i32 + pre)
        } else {
            base - 8 * g.subblock_gain[b.win as usize] as i32 - sf_shift * sf.short[b.sfb][b.win as usize] as i32
        };
        let scale = 2f64.powf(exp as f64 * 0.25) as f32;
        for i in b.start..b.end.min(nonzero) {
            let v = is[i];
            if v != 0 {
                let m = t.pow43[(v.unsigned_abs() as usize).min(POW43_LEN - 1)] * scale;
                xr[i] = if v < 0 { -m } else { m };
            }
        }
    }
}

/// Mid/side and intensity stereo on the requantized lines.
fn stereo(header: &Header, g: &Granule, sf: &ScaleFactors, intensity_scale: bool, l: &mut [f32; 576], r: &mut [f32; 576]) {
    let ms = header.mode_ext & 2 != 0;
    let intensity = header.mode_ext & 1 != 0;
    let mid_side = |l: &mut [f32], r: &mut [f32]| {
        const H: f32 = std::f32::consts::FRAC_1_SQRT_2;
        for (a, b) in l.iter_mut().zip(r.iter_mut()) {
            let (m, s) = (*a, *b);
            *a = (m + s) * H;
            *b = (m - s) * H;
        }
    };
    if !intensity {
        if ms {
            mid_side(l, r);
        }
        return;
    }

    let mut bands = [Band::default(); 40];
    let n = band_layout(g, header.sr_index, &mut bands);
    let bands = &bands[..n];

    // Intensity coding covers the bands above the last nonzero band of the
    // right channel, per window for short blocks.
    let mut last_long: Option<usize> = None;
    let mut last_short: [Option<usize>; 3] = [None; 3];
    for b in bands {
        if r[b.start..b.end].iter().any(|&v| v != 0.0) {
            if b.win == LONG {
                last_long = Some(b.sfb);
            } else {
                last_short[b.win as usize] = Some(b.sfb);
            }
        }
    }
    let any_short = last_short.iter().any(Option::is_some);

    for b in bands {
        let in_is = if b.win == LONG {
            !any_short && last_long.is_none_or(|m| b.sfb > m)
        } else {
            last_short[b.win as usize].is_none_or(|m| b.sfb > m)
        };
        let factors = if in_is { intensity_factors(header.lsf, intensity_scale, sf, b) } else { None };
        let (lb, rb) = (&mut l[b.start..b.end], &mut r[b.start..b.end]);
        if let Some((kl, kr)) = factors {
            for (a, c) in lb.iter_mut().zip(rb.iter_mut()) {
                let m = *a;
                *a = m * kl;
                *c = m * kr;
            }
        } else if ms {
            mid_side(lb, rb);
        }
    }
}

/// Left and right gains for an intensity coded band, or `None` when its
/// position is illegal.
fn intensity_factors(lsf: bool, intensity_scale: bool, sf: &ScaleFactors, b: &Band) -> Option<(f32, f32)> {
    // The top band has no scale factor and uses the one below it.
    let (pos, max) = if b.win == LONG {
        let k = b.sfb.min(20);
        (sf.long[k], sf.long_max[k])
    } else {
        let k = b.sfb.min(11);
        (sf.short[k][b.win as usize], sf.short_max[k])
    };
    if lsf {
        if pos >= max {
            return None;
        }
        let base: f64 = if intensity_scale { std::f64::consts::FRAC_1_SQRT_2 } else { 0.5f64.powf(0.25) };
        Some(if pos == 0 {
            (1.0, 1.0)
        } else if pos & 1 == 1 {
            (base.powi((pos as i32 + 1) / 2) as f32, 1.0)
        } else {
            (1.0, base.powi(pos as i32 / 2) as f32)
        })
    } else {
        if pos >= 7 {
            return None;
        }
        let ratio = (pos as f64 * std::f64::consts::PI / 12.0).tan();
        if pos == 6 {
            Some((1.0, 0.0))
        } else {
            Some(((ratio / (1.0 + ratio)) as f32, (1.0 / (1.0 + ratio)) as f32))
        }
    }
}

/// Puts short block lines in subband order: subband, window, frequency.
fn reorder(g: &Granule, sr_index: usize, xr: &mut [f32; 576]) {
    let mut bands = [Band::default(); 40];
    let n = band_layout(g, sr_index, &mut bands);
    let ss = &SFB_SHORT[sr_index];
    let mut out = *xr;
    for b in &bands[..n] {
        if b.win == LONG {
            continue;
        }
        let f0 = ss[b.sfb] as usize;
        for (j, &v) in xr[b.start..b.end].iter().enumerate() {
            let f = f0 + j;
            let dst = (f / 6) * 18 + b.win as usize * 6 + f % 6;
            if let Some(o) = out.get_mut(dst) {
                *o = v;
            }
        }
    }
    *xr = out;
}

fn alias_reduce(t: &Tables, g: &Granule, xr: &mut [f32; 576]) {
    let boundaries = match (g.block_type, g.mixed) {
        (2, false) => 0,
        (2, true) => 1,
        _ => 31,
    };
    for sb in 0..boundaries {
        let base = 18 * (sb + 1);
        for i in 0..8 {
            let lo = xr[base - 1 - i];
            let hi = xr[base + i];
            xr[base - 1 - i] = lo * t.alias_cs[i] - hi * t.alias_ca[i];
            xr[base + i] = hi * t.alias_cs[i] + lo * t.alias_ca[i];
        }
    }
}

/// IMDCT and overlap-add per subband, then frequency inversion. The time
/// samples replace the lines in `xr`, 18 per subband.
fn hybrid(t: &Tables, g: &Granule, xr: &mut [f32; 576], overlap: &mut [f32; 576]) {
    for sb in 0..32 {
        let mut input = [0f32; 18];
        input.copy_from_slice(&xr[sb * 18..sb * 18 + 18]);
        let mut z = [0f32; 36];
        if input.iter().any(|&v| v != 0.0) {
            if g.block_type == 2 && !(g.mixed && sb < 2) {
                imdct_short(t, &input, &mut z);
            } else {
                let win = if g.block_type == 2 { 0 } else { g.block_type as usize };
                imdct_long(t, &input, &t.long_windows[win], &mut z);
            }
        }
        let ov = &mut overlap[sb * 18..sb * 18 + 18];
        let out = &mut xr[sb * 18..sb * 18 + 18];
        for i in 0..18 {
            let v = z[i] + ov[i];
            ov[i] = z[18 + i];
            out[i] = if sb & 1 == 1 && i & 1 == 1 { -v } else { v };
        }
    }
}

/// 36-point IMDCT, x[i] = sum_k X[k] cos(pi / 72 (2i + 19)(2k + 1)), windowed.
/// Computed from an 18-point DCT-IV u: x[i] = u[i + 9] for i < 9,
/// -u[26 - i] for i < 27 and -u[i - 27] above.
fn imdct_long(t: &Tables, input: &[f32; 18], win: &[f32; 36], out: &mut [f32; 36]) {
    let mut u = [0f32; 18];
    for (m, u) in u.iter_mut().enumerate() {
        let c = &t.cos18[m];
        let mut s = 0.0;
        for k in 0..18 {
            s += input[k] * c[k];
        }
        *u = s;
    }
    for i in 0..9 {
        out[i] = u[i + 9] * win[i];
    }
    for i in 9..27 {
        out[i] = -u[26 - i] * win[i];
    }
    for i in 27..36 {
        out[i] = -u[i - 27] * win[i];
    }
}

/// Three 12-point IMDCTs of 6 lines each, windowed and overlapped at
/// offsets 6, 12 and 18 of the 36-sample output.
fn imdct_short(t: &Tables, input: &[f32; 18], out: &mut [f32; 36]) {
    *out = [0.0; 36];
    for w in 0..3 {
        let x = &input[w * 6..w * 6 + 6];
        let mut u = [0f32; 6];
        for (m, u) in u.iter_mut().enumerate() {
            let c = &t.cos6[m];
            *u = (0..6).map(|k| x[k] * c[k]).sum();
        }
        let o = &mut out[6 + 6 * w..18 + 6 * w];
        for i in 0..12 {
            let v = match i {
                0..3 => u[i + 3],
                3..9 => -u[8 - i],
                _ => -u[i - 9],
            };
            o[i] += v * t.short_window[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn direct_imdct(x: &[f64], n: usize) -> Vec<f64> {
        // n outputs from n / 2 inputs.
        (0..n)
            .map(|i| {
                (0..n / 2)
                    .map(|k| x[k] * (PI / (2 * n) as f64 * (2 * i + 1 + n / 2) as f64 * (2 * k + 1) as f64).cos())
                    .sum()
            })
            .collect()
    }

    #[test]
    fn long_imdct_matches_direct_formula() {
        let t = tables();
        let input: [f32; 18] = std::array::from_fn(|k| ((k * 7 + 3) % 11) as f32 / 11.0 - 0.4);
        let ones = [1f32; 36];
        let mut out = [0f32; 36];
        imdct_long(t, &input, &ones, &mut out);
        let x: Vec<f64> = input.iter().map(|&v| v as f64).collect();
        let r = direct_imdct(&x, 36);
        for i in 0..36 {
            assert!((r[i] - out[i] as f64).abs() < 1e-5, "i={i}: {} vs {}", r[i], out[i]);
        }
    }

    #[test]
    fn short_imdct_matches_direct_formula() {
        let t = tables();
        let input: [f32; 18] = std::array::from_fn(|k| ((k * 5 + 1) % 13) as f32 / 13.0 - 0.5);
        let mut out = [0f32; 36];
        imdct_short(t, &input, &mut out);
        let mut expect = [0f64; 36];
        for w in 0..3 {
            let x: Vec<f64> = input[w * 6..w * 6 + 6].iter().map(|&v| v as f64).collect();
            let r = direct_imdct(&x, 12);
            for i in 0..12 {
                expect[6 + 6 * w + i] += r[i] * (PI / 12.0 * (i as f64 + 0.5)).sin();
            }
        }
        for i in 0..36 {
            assert!((expect[i] - out[i] as f64).abs() < 1e-5, "i={i}");
        }
    }

    #[test]
    fn short_band_layout_covers_all_lines() {
        for sr in 0..9 {
            for (bt, mixed) in [(0u8, false), (2, false), (2, true)] {
                let g = Granule { block_type: bt, mixed, ..Default::default() };
                let mut bands = [Band::default(); 40];
                let n = band_layout(&g, sr, &mut bands);
                let mut seen = [false; 576];
                for b in &bands[..n] {
                    for s in &mut seen[b.start..b.end] {
                        assert!(!*s);
                        *s = true;
                    }
                }
                if sr != 8 || !mixed {
                    assert!(seen.iter().all(|&s| s), "sr {sr} type {bt} mixed {mixed}");
                }
            }
        }
    }
}
