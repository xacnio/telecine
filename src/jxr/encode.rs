//! The encoder: 8-bit BGRA into a JPEG XR file, with alpha in its own
//! plane when the picture has any. One tile, spatial order, overlap 1,
//! 4:4:4 or 4:2:0 chroma, one quantizer for the whole picture.

use super::bits::Writer;
use super::decode::{
    ac_pred_mode, cbp_state, dc_pred_mode, num_ones, read_headers, update_model, update_pred, CbpModel, Context, Plane,
    Scan, BD_8, BLK_OFFSET, BLK_OFFSET_UV, CF_RGB, CONTEXTX, CTDC, DCT_INDEX, MAXTOTAL, RUN_BIN, RUN_FIXED, YUV_420,
    YUV_444, Y_ONLY,
};
use super::forward::forward;
use super::output::{at, IDX_CC_420};
use super::vlc::Adaptive;
use super::Res;

/// Quantizer indices per channel for Y, U, V: DC and lowpass, highpass.
/// From the reference software's tables, for 4:2:0 and 8-bit 4:4:4.
const QPS_420: [[u8; 6]; 11] = [
    [66, 65, 70, 72, 72, 77],
    [59, 58, 63, 64, 63, 68],
    [52, 51, 57, 56, 56, 61],
    [48, 48, 54, 51, 50, 55],
    [43, 44, 48, 46, 46, 49],
    [37, 37, 42, 38, 38, 43],
    [26, 28, 31, 27, 28, 31],
    [16, 17, 22, 16, 17, 21],
    [10, 11, 13, 10, 10, 13],
    [5, 5, 6, 5, 5, 6],
    [2, 2, 3, 2, 2, 2],
];
const QPS_444: [[u8; 6]; 12] = [
    [67, 93, 98, 71, 98, 104],
    [59, 83, 88, 61, 89, 95],
    [50, 76, 81, 53, 85, 90],
    [46, 71, 77, 47, 79, 85],
    [41, 67, 71, 42, 75, 78],
    [34, 59, 65, 35, 66, 72],
    [30, 54, 60, 29, 60, 66],
    [24, 48, 53, 22, 53, 58],
    [18, 39, 45, 17, 43, 48],
    [13, 34, 38, 11, 35, 38],
    [8, 20, 24, 7, 22, 25],
    [2, 5, 6, 2, 5, 6],
];

/// How a plane is coded.
#[derive(Clone, Copy)]
struct Setup {
    cf: u8,
    lossless: bool,
    dc: [u8; 3],
    hp: [u8; 3],
}

impl Setup {
    /// Lossless at quality 100; below it 4:4:4 from quality 50, 4:2:0 under.
    fn of(quality: u8) -> Setup {
        if quality >= 100 {
            return Setup { cf: YUV_444, lossless: true, dc: [0; 3], hp: [0; 3] };
        }
        let mut f = quality as f32 / 100.0;
        let subsampled = f < 0.5;
        if !subsampled && f > 0.8 {
            f = 0.8 + (f - 0.8) * 1.5;
        }
        let qi = (10.0 * f) as usize;
        let qf = 10.0 * f - qi as f32;
        let (a, b) = if subsampled { (QPS_420[qi], QPS_420[qi + 1]) } else { (QPS_444[qi], QPS_444[qi + 1]) };
        let q = |i: usize| {
            let v = (0.5 + a[i] as f32 * (1.0 - qf) + b[i] as f32 * qf) as u8;
            if v < 2 { 0 } else { v }
        };
        let cf = if subsampled { YUV_420 } else { YUV_444 };
        Setup { cf, lossless: false, dc: [q(0), q(1), q(2)], hp: [q(3), q(4), q(5)] }
    }

    /// Alpha is kept lossless.
    const ALPHA: Setup = Setup { cf: Y_ONLY, lossless: true, dc: [0; 3], hp: [0; 3] };
}

/// Samples of one plane, padded to whole macroblocks.
struct Samples {
    width: usize,
    data: Vec<i32>,
}

/// The colour planes after the colour transform, or the alpha plane.
fn planes(width: usize, height: usize, bgra: &[u8], setup: Setup) -> Vec<Samples> {
    let (pw, ph) = (width.div_ceil(16) * 16, height.div_ceil(16) * 16);
    let shift = if setup.lossless { 0 } else { 3 };
    let bias = 128 << shift;
    let pixel = |x: usize, y: usize| {
        let i = (y.min(height - 1) * width + x.min(width - 1)) * 4;
        &bgra[i..i + 4]
    };
    if setup.cf == Y_ONLY {
        let mut a = Vec::with_capacity(pw * ph);
        for y in 0..ph {
            for x in 0..pw {
                a.push(((pixel(x, y)[3] as i32) << shift) - bias);
            }
        }
        return vec![Samples { width: pw, data: a }];
    }
    let mut out: Vec<Samples> = (0..3).map(|_| Samples { width: pw, data: Vec::with_capacity(pw * ph) }).collect();
    for y in 0..ph {
        for x in 0..pw {
            let px = pixel(x, y);
            let (mut r, mut g, mut b) = ((px[2] as i32) << shift, (px[1] as i32) << shift, (px[0] as i32) << shift);
            b -= r;
            r += ((b + 1) >> 1) - g;
            g += r >> 1;
            out[0].data.push(g - bias);
            out[1].data.push(-r);
            out[2].data.push(b);
        }
    }
    if setup.cf == YUV_420 {
        for s in &mut out[1..] {
            *s = downsample(s, ph);
        }
    }
    out
}

/// Halves chroma both ways with the [1 4 6 4 1] filter, on even samples.
fn downsample(s: &Samples, height: usize) -> Samples {
    let w = s.width;
    let pick = |i: isize, n: usize| -> usize {
        let last = n as isize - 1;
        (if i < 0 { -i } else if i > last { 2 * last - i } else { i }) as usize
    };
    let filter = |d: [i32; 5]| (((d[1] + d[2] + d[3]) << 2) + (d[2] << 1) + d[0] + d[4] + 8) >> 4;
    let mut across = vec![0; w / 2 * height];
    for y in 0..height {
        let row = &s.data[y * w..(y + 1) * w];
        for k in 0..w / 2 {
            let c = 2 * k as isize;
            across[y * (w / 2) + k] = filter([-2, -1, 0, 1, 2].map(|o| row[pick(c + o, w)]));
        }
    }
    let hw = w / 2;
    let mut data = vec![0; hw * (height / 2)];
    for k in 0..height / 2 {
        let c = 2 * k as isize;
        for x in 0..hw {
            data[k * hw + x] = filter([-2, -1, 0, 1, 2].map(|o| across[pick(c + o, height) * hw + x]));
        }
    }
    Samples { width: hw, data }
}

fn quantizer(w: &mut Writer, channels: usize, index: &[u8; 3]) {
    if channels > 1 {
        w.put(2, 2);
        for &i in index {
            w.put(i as u32, 8);
        }
    } else {
        w.put(index[0] as u32, 8);
    }
}

/// One codestream: the colour planes, or the alpha plane as grey.
fn codestream(width: u32, height: u32, samples: &[Samples], setup: Setup) -> Res<Vec<u8>> {
    let (mbw, mbh) = (width.div_ceil(16), height.div_ceil(16));
    let cf = setup.cf;
    let channels = if cf == Y_ONLY { 1 } else { 3 };
    let mut w = Writer::default();
    for &b in b"WMPHOTO\0" {
        w.put(b as u32, 8);
    }
    // Version 1, soft tiles; no tiling, spatial order, no rotation, no
    // index table, overlap 1.
    w.put(1, 4);
    w.put(1, 4);
    w.put(0, 6);
    w.put(1, 2);
    let short = mbw <= 255 && mbh <= 255;
    // Short header, long words, no window, no trimmed flexbits, no tile
    // stretching, reserved, alpha not interleaved.
    w.put(short as u32, 1);
    w.put(1, 1);
    w.put(0, 6);
    w.put(if cf == Y_ONLY { Y_ONLY } else { CF_RGB } as u32, 4);
    w.put(BD_8 as u32, 4);
    let bits = if short { 16 } else { 32 };
    w.put(width - 1, bits);
    w.put(height - 1, bits);
    w.align();
    w.put(cf as u32, 3);
    w.put(!setup.lossless as u32, 1);
    w.put(0, 4);
    if cf != Y_ONLY {
        w.put(0, 8);
    }
    // Uniform DC quantizers, lowpass with them, own highpass ones.
    w.put(1, 1);
    quantizer(&mut w, channels, &setup.dc);
    w.put(1, 1);
    w.put(0, 1);
    w.put(1, 1);
    quantizer(&mut w, channels, &setup.hp);
    w.align();
    let (header, plane, _, _) = read_headers(&w.data)?;
    let mut p = Plane::new(&header, &plane, false)?;
    // No index table: four more header bytes, profile and level.
    w.put(4, 16);
    w.put(111, 8);
    w.put(255, 8);
    w.put(1, 16);
    let mut ctx = p.ctx.swap_remove(0);
    let (mbw, mbh) = (mbw as usize, mbh as usize);
    for row in 0..=mbh {
        p.row = row;
        load(&mut p, samples, row);
        for col in 0..=mbw {
            p.col = col;
            forward(&mut p);
            if col > 0 && row > 0 {
                macroblock(&mut p, &mut ctx, &mut w, col - 1, row - 1);
            }
        }
        std::mem::swap(&mut p.pred, &mut p.pred_prev);
        p.a0 ^= 1;
    }
    Ok(w.finish())
}

/// Puts macroblock row `row` into the current half of the plane's rows.
fn load(p: &mut Plane, samples: &[Samples], row: usize) {
    for (ch, s) in samples.iter().enumerate() {
        let (_, cur) = p.halves(ch);
        let len = p.stride(ch) * p.mb_w;
        let buf = &mut p.buf[ch][cur..cur + len];
        if row == p.mb_h {
            buf.fill(0);
            continue;
        }
        let small = ch > 0 && p.cf == YUV_420;
        let n = if small { 8 } else { 16 };
        for y in 0..n {
            let line = &s.data[(row * n + y) * s.width..][..s.width];
            for (x, &v) in line.iter().enumerate() {
                let i = if small { ((x >> 3) << 6) + IDX_CC_420[y][x & 7] as usize } else { at(x, y) };
                buf[i] = v;
            }
        }
    }
}

fn quant(v: i32, qp: i32, offset: i32) -> i32 {
    let m = (v.abs() + offset) / qp;
    if v < 0 { -m } else { m }
}

/// Start of macroblock `x` of channel `ch` in the earlier row.
fn base(p: &Plane, ch: usize, x: usize) -> usize {
    p.halves(ch).0 + x * p.stride(ch)
}

fn macroblock(p: &mut Plane, ctx: &mut Context, w: &mut Writer, x: usize, y: usize) {
    p.col = x;
    p.tile_pos(x, y);
    if x == 0 && y == 0 {
        for b in [0, 0, 1, 0] {
            w.put(b, 8);
        }
    }
    quantize(p, x);
    predict(p, x);
    encode_dc(p, ctx, w);
    encode_lp(p, ctx, w);
    if p.reset_totals {
        reset_totals(&mut ctx.scan_h);
        reset_totals(&mut ctx.scan_v);
    }
    encode_cbp(p, ctx, w, x);
    encode_coeffs(p, ctx, w, x);
    if p.reset_ctx {
        ctx.adapt_highpass();
    }
}

fn reset_totals(scan: &mut [Scan; 16]) {
    scan[0].total = MAXTOTAL;
    for (k, s) in scan.iter_mut().enumerate().skip(1) {
        s.total = 32 - 2 * (k as u32 - 1);
    }
}

/// Quantizes the macroblock in place and gathers its DC and lowpass.
fn quantize(p: &mut Plane, x: usize) {
    p.mb.qi_lp = 0;
    p.mb.qi_hp = 0;
    for ch in 0..p.channels {
        let b0 = base(p, ch, x);
        let small = ch > 0 && p.cf == YUV_420;
        let t = &p.tiles[0];
        let (dc, lp, hp) = (t.dc[ch].qp, t.lp[0][ch].qp, t.hp[0][ch].qp);
        let buf = &mut p.buf[ch];
        let offsets: &[usize] = if small { &BLK_OFFSET_UV } else { &BLK_OFFSET };
        for (j, &o) in offsets.iter().enumerate() {
            let d = &mut buf[b0 + o..b0 + o + 16];
            d[0] = if j == 0 { quant(d[0], dc, dc >> 1) } else { quant(d[0], lp, (lp * 3 + 1) >> 3) };
            for v in &mut d[1..] {
                *v = quant(*v, hp, (hp * 3 + 1) >> 3);
            }
        }
        let bd = &mut p.mb.block_dc[ch];
        *bd = [0; 16];
        if small {
            for (i, &o) in BLK_OFFSET_UV.iter().enumerate() {
                bd[i] = buf[b0 + o];
            }
        } else {
            for (i, &o) in DCT_INDEX[1].iter().enumerate() {
                bd[i] = buf[b0 + o];
            }
        }
    }
}

/// Takes the DC, lowpass and highpass predictions off the macroblock.
fn predict(p: &mut Plane, x: usize) {
    let cf = p.cf;
    let planes = if cf == YUV_420 { 1 } else { p.channels };
    let (dc_mode, ad_mode) = dc_pred_mode(p);
    let ac_mode = ac_pred_mode(&p.mb, cf);
    p.mb.orientation = 2 - ac_mode;
    update_pred(p);
    for ch in 0..p.channels {
        let full = ch < planes;
        let left = if x > 0 { p.pred[ch][x - 1] } else { Default::default() };
        let top = p.pred_prev[ch][x];
        let org = &mut p.mb.block_dc[ch];
        let round = !full as i32;
        match dc_mode {
            1 => org[0] -= top.dc,
            0 => org[0] -= left.dc,
            2 => org[0] -= (left.dc + top.dc + round) >> 1,
            _ => {}
        }
        if full {
            if ad_mode == 1 {
                org[4] -= top.ad[3];
                org[8] -= top.ad[4];
                org[12] -= top.ad[5];
            } else if ad_mode == 0 {
                org[1] -= left.ad[0];
                org[2] -= left.ad[1];
                org[3] -= left.ad[2];
            }
        } else if ad_mode == 1 {
            org[2] -= top.ad[1];
        } else if ad_mode == 0 {
            org[1] -= left.ad[0];
        }
        let b0 = base(p, ch, x);
        let buf = &mut p.buf[ch][b0..];
        let mut sub = |o: usize, r: usize, idx: [usize; 3]| {
            for k in idx {
                buf[o + k] -= buf[r + k];
            }
        };
        match (ac_mode, full) {
            (1, true) => {
                for k in [0, 64, 128, 192] {
                    for j in [48, 32, 16] {
                        sub(k + j, k + j - 16, [10, 2, 9]);
                    }
                }
            }
            (0, true) => {
                for k in [0, 16, 32, 48] {
                    for j in [192, 128, 64] {
                        sub(k + j, k + j - 64, [5, 1, 6]);
                    }
                }
            }
            (1, false) => {
                for j in [16, 48] {
                    sub(j, j - 16, [10, 2, 9]);
                }
            }
            (0, false) => {
                for j in [32, 48] {
                    sub(j, j - 32, [5, 1, 6]);
                }
            }
            _ => {}
        }
    }
}

fn put_abs_level(a: &mut Adaptive, w: &mut Writer, level: u32) {
    const INDEX: [usize; 16] = [0, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5];
    const FIXED: [u32; 6] = [0, 0, 1, 2, 2, 2];
    let v = level - 1;
    if v >= 16 {
        let fixed = 4 + (32 - (v >> 5).leading_zeros());
        a.count(6);
        a.encode(w, 6);
        if fixed > 18 {
            w.put(15, 4);
            if fixed > 21 {
                w.put(3, 2);
                w.put(fixed - 22, 3);
            } else {
                w.put(fixed - 19, 2);
            }
        } else {
            w.put(fixed - 4, 4);
        }
        w.put(v, fixed);
    } else {
        let index = INDEX[v as usize];
        a.count(index);
        a.encode(w, index);
        w.put(v, FIXED[index]);
    }
}

fn put_sign(w: &mut Writer, v: i32) {
    w.put((v < 0) as u32, 1);
}

fn encode_dc(p: &Plane, ctx: &mut Context, w: &mut Writer) {
    let cf = p.cf;
    let mut lm = [0i32; 2];
    let bits = ctx.model_dc.bits;
    let d = &p.mb.block_dc;
    if cf == Y_ONLY {
        let (dc, b) = (d[0][0], bits[0]);
        let q = dc.unsigned_abs() >> b;
        w.put((q != 0) as u32, 1);
        if q != 0 {
            put_abs_level(&mut ctx.ah[3], w, q);
            lm[0] += 1;
        }
        w.put(dc.unsigned_abs(), b as u32);
        if dc != 0 {
            put_sign(w, dc);
        }
    } else {
        let q = [d[0][0].unsigned_abs() >> bits[0], d[1][0].unsigned_abs() >> bits[1], d[2][0].unsigned_abs() >> bits[1]];
        let index = (q[0] != 0) as usize * 4 + (q[1] != 0) as usize * 2 + (q[2] != 0) as usize;
        ctx.ah[2].encode(w, index);
        for ch in 0..3 {
            let chroma = (ch > 0) as usize;
            if q[ch] != 0 {
                put_abs_level(&mut ctx.ah[3 + chroma], w, q[ch]);
                lm[chroma] += 1;
            }
            w.put(d[ch][0].unsigned_abs(), bits[chroma] as u32);
            if d[ch][0] != 0 {
                put_sign(w, d[ch][0]);
            }
        }
    }
    update_model(cf, p.channels, &mut lm, &mut ctx.model_dc);
}

/// Run-level pairs of the coefficients past the first in scan order, which
/// it adapts; `res` gets what the model bits leave for the flexbits.
fn adaptive_scan(coef: &[i32], res: &mut [i32; 16], scan: &mut [Scan; 16], bits: i32, rl: &mut [i32; 32]) -> usize {
    let mask = (1i32 << bits) - 1;
    let (mut n, mut run) = (0, 0);
    for k in 1..16 {
        let s = scan[k].scan;
        let v = coef[s];
        let a = v.abs();
        if a >> bits != 0 {
            res[s] = (a & mask) * 2;
            scan[k].total += 1;
            if k > 1 && scan[k].total > scan[k - 1].total {
                scan.swap(k, k - 1);
            }
            rl[n * 2] = run;
            rl[n * 2 + 1] = if v < 0 { -(a >> bits) } else { a >> bits };
            n += 1;
            run = 0;
        } else {
            run += 1;
            res[s] = if v > 0 { v * 4 + 1 } else if v < 0 { -v * 4 + 3 } else { 0 };
        }
    }
    n
}

fn encode_run(run: i32, max_run: i32, a: &Adaptive, w: &mut Writer) {
    const LEN: [i32; 4] = [3, 3, 2, 1];
    const INDEX: [usize; 34] =
        [0, 1, 2, 2, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 0, 1, 2, 2, 3, 3, 4, 4, 4, 4, 0, 0, 0, 0, 0, 1, 2, 3, 4, 4];
    if max_run < 5 {
        if max_run > 1 {
            w.put((max_run != run) as u32, (LEN[(max_run - run) as usize] - (4 - max_run)) as u32);
        }
        return;
    }
    let bin = RUN_BIN[max_run as usize];
    let index = INDEX[(run + bin * 14 - 1) as usize];
    a.encode(w, index);
    w.put((run + 1) as u32, RUN_FIXED[index + bin as usize * 5]);
}

fn encode_index(chroma: bool, loc: i32, cont: usize, index: usize, negative: bool, ah: &mut [Adaptive], w: &mut Writer) {
    const CODE: [u32; 4] = [0, 6, 2, 7];
    const LEN: [u32; 4] = [1, 3, 2, 3];
    if loc < 15 {
        let a = &mut ah[cont + 1 + chroma as usize * 3];
        a.count_both(index);
        a.encode(w, index);
    } else if loc == 15 {
        w.put(CODE[index], LEN[index]);
    } else {
        w.put(index as u32, 1);
    }
    w.put(negative as u32, 1);
}

/// A block of run-level pairs, as the decoder's `decode_block` reads it.
fn encode_block(chroma: bool, rl: &[i32; 32], n: usize, ah: &mut [Adaptive], offset: usize, w: &mut Writer, mut loc: i32) {
    let next = |k: usize| if k + 1 == n { 0 } else if rl[k * 2 + 2] > 0 { 2 } else { 1 };
    let lev = rl[1];
    let sr = (rl[0] == 0) as usize;
    let sl = (lev.unsigned_abs() > 1) as usize;
    let mut srn = next(0);
    let index = srn * 4 + sl * 2 + sr;
    let first = &mut ah[offset + chroma as usize * 3];
    first.count_both(index);
    first.encode(w, index);
    put_sign(w, lev);
    let mut cont = sr & srn;
    if sl == 1 {
        put_abs_level(&mut ah[6 + offset + cont], w, lev.unsigned_abs() - 1);
    }
    if sr == 0 {
        encode_run(rl[0], 15 - loc, &ah[0], w);
    }
    loc += rl[0] + 1;
    for k in 1..n {
        if srn == 2 {
            encode_run(rl[k * 2], 15 - loc, &ah[0], w);
        }
        loc += rl[k * 2] + 1;
        srn = next(k);
        let lev = rl[k * 2 + 1];
        let sl = (lev.unsigned_abs() > 1) as usize;
        encode_index(chroma, loc, cont, srn * 2 + sl, lev < 0, &mut ah[offset..], w);
        cont &= srn;
        if sl == 1 {
            put_abs_level(&mut ah[6 + offset + cont], w, lev.unsigned_abs() - 1);
        }
    }
}

fn encode_lp(p: &Plane, ctx: &mut Context, w: &mut Writer) {
    let cf = p.cf;
    let channels = p.channels;
    let d = &p.mb.block_dc;
    if p.reset_totals {
        reset_totals(&mut ctx.scan_lp);
    }
    let mut rl = [[0i32; 32]; 3];
    let mut res = [[0i32; 16]; 3];
    let mut n = [0usize; 3];
    let bits = ctx.model_lp.bits;
    let full = if cf == YUV_420 { 1 } else { channels };
    for ch in 0..full {
        n[ch] = adaptive_scan(&d[ch], &mut res[ch], &mut ctx.scan_lp, bits[(ch > 0) as usize], &mut rl[ch]);
    }
    // 4:2:0 chroma: U and V interleaved, in a fixed order.
    let mut high = [[0u32; 4]; 2];
    if cf == YUV_420 {
        let (mut run, mut c) = (0, 0);
        for k in 0..6 {
            let i = 1 + (k >> 1);
            let v = d[(k & 1) + 1][i];
            let q = v.unsigned_abs() >> bits[1];
            high[k & 1][i] = q;
            if q != 0 {
                rl[1][c * 2] = run;
                rl[1][c * 2 + 1] = if v < 0 { -(q as i32) } else { q as i32 };
                c += 1;
                run = 0;
            } else {
                run += 1;
            }
        }
        n[1] = c;
    }
    let full = if cf == YUV_420 { 2 } else { full };
    if cf == YUV_420 || cf == YUV_444 {
        let max = full * 4 - 5;
        let mut cbp = (n[0] > 0) as usize + (n[1] > 0) as usize * 2;
        if full == 3 {
            cbp += (n[2] > 0) as usize * 4;
        }
        let (mut cm, mut cz) = (ctx.cbp_max, ctx.cbp_zero);
        let bits = full as u32;
        if cz <= 0 || cm < 0 {
            let val = if cm < cz { max - cbp } else { cbp };
            match val {
                0 => w.put(0, 1),
                1 => w.put(((full + 1) & 6) as u32, bits),
                _ => w.put((val + max + 1) as u32, bits + 1),
            }
        } else {
            w.put(cbp as u32, bits);
        }
        cm += 1 - 4 * (cbp == max) as i32;
        cz += 1 - 4 * (cbp == 0) as i32;
        ctx.cbp_max = cm.clamp(-8, 7);
        ctx.cbp_zero = cz.clamp(-8, 7);
    } else {
        for &k in &n[..channels] {
            w.put((k > 0) as u32, 1);
        }
    }
    let mut lm = [0i32; 2];
    for ch in 0..full {
        let chroma = (ch > 0) as usize;
        let b = bits[chroma];
        if n[ch] > 0 {
            lm[chroma] += n[ch] as i32;
            let loc = 1 + 9 * (cf == YUV_420 && ch == 1) as i32;
            encode_block(ch > 0, &rl[ch], n[ch], &mut ctx.ah, CTDC, w, loc);
        }
        if b == 0 {
            continue;
        }
        if cf == YUV_420 && ch > 0 {
            for k in 1..4 {
                for c in 0..2 {
                    let v = d[c + 1][k];
                    w.put(v.unsigned_abs(), b as u32);
                    if high[c][k] == 0 && v != 0 {
                        put_sign(w, v);
                    }
                }
            }
        } else {
            for &r in &res[ch][1..] {
                w.put((r >> 1) as u32, (b + (r & 1)) as u32);
            }
        }
    }
    update_model(cf, channels, &mut lm, &mut ctx.model_lp);
    if p.reset_ctx {
        ctx.adapt_lowpass();
    }
}

/// The coded block pattern prediction of the decoder, run backwards.
fn pred_cbp(p: &Plane, cbp: i32, x: usize, c: usize, m: &mut CbpModel) -> i32 {
    let small = c > 0 && p.cf == YUV_420;
    let (top_bit, left_bit) = if small { (2, 1) } else { (10, 5) };
    let mut pred = if p.ctx_left {
        if p.ctx_top { 1 } else { (p.pred_prev[c][x].cbp >> top_bit) & 1 }
    } else {
        (p.pred[c][x - 1].cbp >> left_bit) & 1
    };
    let s = (c > 0 || small) as usize;
    let all = if small {
        pred |= (cbp & 1) << 1;
        pred |= (cbp & 3) << 2;
        0xf
    } else {
        pred |= (cbp & 0x3300) << 2;
        pred |= (cbp & 0xcc) << 6;
        pred |= (cbp & 0x33) << 2;
        pred |= (cbp & 0x11) << 1;
        pred |= (cbp & 0x2) << 3;
        0xffff
    };
    let diff = match m.state[s] {
        0 => pred ^ cbp,
        1 => cbp,
        _ => cbp ^ all,
    };
    cbp_state(m, s, num_ones(cbp) * if small { 4 } else { 1 });
    diff
}

fn encode_cbp(p: &mut Plane, ctx: &mut Context, w: &mut Writer, x: usize) {
    const ONES: [usize; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];
    const TAB_LEN: [u32; 16] = [0, 2, 2, 2, 2, 2, 3, 2, 2, 3, 3, 2, 3, 2, 2, 0];
    const TAB_CODE: [u32; 16] = [0, 0, 1, 0, 2, 1, 4, 3, 3, 5, 6, 2, 7, 1, 0, 0];
    const TAB0: [usize; 16] = [0, 1, 1, 2, 1, 3, 3, 4, 1, 3, 3, 4, 2, 4, 4, 5];
    const FL0: [u32; 16] = [0, 2, 2, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 0];
    const CODE0: [u32; 16] = [0, 0, 1, 0, 2, 0, 1, 0, 3, 2, 3, 1, 1, 2, 3, 0];
    let cf = p.cf;
    let mut diff = [0i32; 3];
    let mut model = ctx.cbp_model;
    for ch in 0..p.channels {
        let small = ch > 0 && cf == YUV_420;
        let b0 = base(p, ch, x);
        let th = (1i32 << ctx.model_ac.bits[(ch > 0) as usize]) - 1;
        let offsets: &[usize] = if small { &BLK_OFFSET_UV } else { &BLK_OFFSET };
        let buf = &p.buf[ch];
        let mut cbp = 0;
        for (j, &o) in offsets.iter().enumerate() {
            if buf[b0 + o + 1..b0 + o + 16].iter().any(|v| v.abs() > th) {
                cbp |= 1 << j;
            }
        }
        p.mb.cbp[ch] = cbp;
        p.pred[ch][x].cbp = cbp;
        diff[ch] = pred_cbp(p, cbp, x, ch, &mut model);
    }
    ctx.cbp_model = model;
    let [mut dy, mut du, mut dv] = diff;
    if cf == YUV_420 {
        dy = (dy & 0xf) + ((du & 1) << 4) + ((dv & 1) << 5)
            + ((dy & 0x00f0) << 2) + ((du & 2) << 9) + ((dv & 2) << 10)
            + ((dy & 0x0f00) << 4) + ((du & 4) << 14) + ((dv & 4) << 15)
            + ((dy & 0xf000) << 6) + ((du & 8) << 19) + ((dv & 8) << 20);
    }
    let (group, mask) = if cf == YUV_420 { (6, 0x3f) } else { (4, 0xf) };
    let mut all = dy;
    if cf == YUV_444 {
        all |= du | dv;
    }
    let mut pattern = 0;
    for _ in 0..4 {
        pattern |= ((all & mask) != 0) as usize * 0x10;
        all >>= group;
        pattern >>= 1;
    }
    let count = ONES[pattern];
    ctx.cbpcy1.count(count);
    ctx.cbpcy1.encode(w, count);
    w.put(TAB_CODE[pattern], TAB_LEN[pattern]);
    for _ in 0..4 {
        let mut code = dy & mask;
        dy >>= group;
        let (cu, cv) = (du & 0xf, dv & 0xf);
        if cf == YUV_444 {
            code |= ((cu != 0) as i32) << 4 | ((cv != 0) as i32) << 5;
            du >>= 4;
            dv >>= 4;
        }
        if code == 0 {
            continue;
        }
        let chroma = (code >> 4) as u32;
        let code = (code & 0xf) as usize;
        let val = if chroma == 0 {
            TAB0[code] - 1
        } else if TAB0[code] > 2 {
            8
        } else {
            TAB0[code] + 5
        };
        ctx.cbpcy.count(val);
        ctx.cbpcy.encode(w, val);
        match chroma {
            0 => {}
            1 => w.put(1, 1),
            _ => w.put(3 - chroma, 2),
        }
        if val == 8 {
            if TAB0[code] == 3 {
                w.put(1, 1);
            } else {
                w.put(5 - TAB0[code] as u32, 2);
            }
        }
        w.put(CODE0[code], FL0[code]);
        if cf == YUV_444 {
            for pat in [cu as usize, cv as usize] {
                if pat != 0 {
                    ctx.ah[1].encode(w, ONES[pat] - 1);
                    w.put(TAB_CODE[pat], TAB_LEN[pat]);
                }
            }
        }
    }
}

fn encode_coeffs(p: &mut Plane, ctx: &mut Context, w: &mut Writer, x: usize) {
    let cf = p.cf;
    let planes = if cf == YUV_420 { 1 } else { p.channels };
    let mut bits = ctx.model_ac.bits[0];
    let mut lm = [0i32; 2];
    let mut chroma = false;
    let vertical = p.mb.orientation == 1;
    for i in 0..planes {
        let mut pattern = p.mb.cbp[i];
        let mut blocks = 4;
        if cf == YUV_420 {
            blocks = 6;
            pattern += (p.mb.cbp[1] << 16) + (p.mb.cbp[2] << 20);
        }
        let mut index = 0;
        for block in 0..blocks {
            for uv_off in BLK_OFFSET_UV {
                let (ch, off) = if block < 4 { (i, BLK_OFFSET[index]) } else { (block - 3, uv_off) };
                let at = base(p, ch, x) + off;
                let coef: [i32; 16] = p.buf[ch][at..at + 16].try_into().unwrap_or([0; 16]);
                if pattern & 1 == 0 {
                    for &k in &DCT_INDEX[0][1..] {
                        let v = coef[k];
                        let a = v.unsigned_abs();
                        if a != 0 {
                            w.put(a << 1 | (v < 0) as u32, bits as u32 + 1);
                        } else {
                            w.put(0, bits as u32);
                        }
                    }
                } else {
                    let mut res = [0i32; 16];
                    let mut rl = [0i32; 32];
                    let scan = if vertical { &mut ctx.scan_v } else { &mut ctx.scan_h };
                    let n = adaptive_scan(&coef, &mut res, scan, bits, &mut rl);
                    lm[chroma as usize] += n as i32;
                    encode_block(chroma, &rl, n, &mut ctx.ah, CTDC + CONTEXTX, w, 1);
                    if bits > 0 {
                        for &k in &DCT_INDEX[0][1..] {
                            w.put((res[k] >> 1) as u32, (bits + (res[k] & 1)) as u32);
                        }
                    }
                }
                pattern >>= 1;
                index += 1;
            }
            if block == 3 {
                bits = ctx.model_ac.bits[1];
                chroma = true;
            }
        }
    }
    update_model(cf, p.channels, &mut lm, &mut ctx.model_ac);
}

/// Pixel format identifiers of the container.
const BGR24: u8 = 0x0c;
const BGRA32: u8 = 0x0f;

fn guid(last: u8) -> [u8; 16] {
    [0x24, 0xc3, 0xdd, 0x6f, 0x03, 0x4e, 0xfe, 0x4b, 0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, last]
}

/// Encodes 8-bit BGRA at a quality from 1 to 100 (lossless) into a file.
pub(crate) fn encode(width: u32, height: u32, bgra: &[u8], quality: u8) -> Res<Vec<u8>> {
    let (w, h) = (width as usize, height as usize);
    let setup = Setup::of(quality);
    let image = codestream(width, height, &planes(w, h, bgra, setup), setup)?;
    let alpha = if bgra.as_chunks::<4>().0.iter().any(|p| p[3] != 255) {
        let setup = Setup::ALPHA;
        Some(codestream(width, height, &planes(w, h, bgra, setup), setup)?)
    } else {
        None
    };
    let mut tags: Vec<(u16, u16, u32, u32)> = vec![(0xbc01, 1, 16, 0), (0xbc80, 4, 1, width), (0xbc81, 4, 1, height)];
    tags.extend([(0xbcc0, 4, 1, 0), (0xbcc1, 4, 1, image.len() as u32)]);
    if let Some(a) = &alpha {
        tags.extend([(0xbcc2, 4, 1, 0), (0xbcc3, 4, 1, a.len() as u32)]);
    }
    let guid_at = 8 + 2 + tags.len() * 12 + 4;
    let image_at = guid_at + 16;
    let alpha_at = image_at + image.len();
    for t in &mut tags {
        match t.0 {
            0xbc01 => t.3 = guid_at as u32,
            0xbcc0 => t.3 = image_at as u32,
            0xbcc2 => t.3 = alpha_at as u32,
            _ => {}
        }
    }
    let mut out = Vec::with_capacity(alpha_at + alpha.as_ref().map_or(0, Vec::len));
    out.extend_from_slice(b"II\xbc\x01");
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(tags.len() as u16).to_le_bytes());
    for (tag, kind, count, value) in tags {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&guid(if alpha.is_some() { BGRA32 } else { BGR24 }));
    out.extend_from_slice(&image);
    if let Some(a) = alpha {
        out.extend_from_slice(&a);
    }
    Ok(out)
}
