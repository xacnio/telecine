//! Writing baseline JPEG files (T.81 annex F.1.2, JFIF): YCbCr, the colour
//! halved both ways below quality 90 and kept whole from 90, the tables of
//! T.81 annex K scaled by quality, and Huffman codes made for each picture
//! from its own symbols (annex K.2).

use super::{in_parallel, threads_for, ZIGZAG};
use super::dct::fdct;
use super::huffman::{Code, Writer};
use crate::error::{Error, Result};

/// T.81 table K.1, in natural order.
const LUMA: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87,
    80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92,
    95, 98, 112, 100, 103, 99,
];

/// T.81 table K.2, in natural order.
const CHROMA: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99,
];

/// One component to write: its samples and how it is sampled.
pub(super) struct Part {
    pub id: u8,
    pub h: usize,
    pub v: usize,
    /// 0 for the luma tables, 1 for the chroma ones.
    pub table: usize,
    pub width: usize,
    pub height: usize,
    pub samples: Vec<u8>,
}

/// What a file holds: the picture's size and its components.
pub(super) struct Layout {
    pub width: usize,
    pub height: usize,
    pub parts: Vec<Part>,
    pub quality: u8,
    /// MCUs between restart markers, 0 for none.
    pub restart: usize,
    /// The Adobe marker's colour transform, written instead of JFIF's marker.
    pub adobe: Option<u8>,
}

/// A JPEG file of `width` x `height` BGRA pixels at `quality` from 1 to 100;
/// alpha is left out.
pub(crate) fn encode(width: u32, height: u32, bgra: &[u8], quality: u8) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || width > 65535 || height > 65535 {
        return Err(Error::Unsupported("JPEG pictures are 1 to 65535 pixels a side".into()));
    }
    let (w, h) = (width as usize, height as usize);
    if bgra.len() != w * h * 4 {
        return Err(Error::Unsupported(format!("{} bytes of pixels for a {w}x{h} picture", bgra.len())));
    }
    let mut planes = [vec![0u8; w * h], vec![0u8; w * h], vec![0u8; w * h]];
    let [ys, cbs, crs] = &mut planes;
    let rows = h.div_ceil(threads_for(bgra.len())) * w;
    std::thread::scope(|scope| {
        for (((px, y), cb), cr) in bgra.chunks(rows * 4).zip(ys.chunks_mut(rows)).zip(cbs.chunks_mut(rows)).zip(crs.chunks_mut(rows)) {
            scope.spawn(move || {
                for (((px, y), cb), cr) in px.as_chunks::<4>().0.iter().zip(y).zip(cb).zip(cr) {
                    let (r, g, b) = (px[2] as i32, px[1] as i32, px[0] as i32);
                    // JFIF's equations in 16-bit fixed point.
                    *y = ((19595 * r + 38470 * g + 7471 * b + 32768) >> 16) as u8;
                    *cb = ((-11059 * r - 21709 * g + 32768 * b + (128 << 16) + 32767) >> 16) as u8;
                    *cr = ((32768 * r - 27439 * g - 5329 * b + (128 << 16) + 32767) >> 16) as u8;
                }
            });
        }
    });
    let [ys, cbs, crs] = planes;
    let whole = quality >= 90;
    let chroma = |id: u8, samples: Vec<u8>| {
        if whole {
            Part { id, h: 1, v: 1, table: 1, width: w, height: h, samples }
        } else {
            Part { id, h: 1, v: 1, table: 1, width: w.div_ceil(2), height: h.div_ceil(2), samples: halved(&samples, w, h) }
        }
    };
    let s = if whole { 1 } else { 2 };
    let parts = vec![
        Part { id: 1, h: s, v: s, table: 0, width: w, height: h, samples: ys },
        chroma(2, cbs),
        chroma(3, crs),
    ];
    Ok(write(&Layout { width: w, height: h, parts, quality: quality.clamp(1, 100), restart: 0, adobe: None }))
}

/// Each 2 x 2 square of `samples` as its mean, the edges repeated.
fn halved(samples: &[u8], w: usize, h: usize) -> Vec<u8> {
    let (hw, hh) = (w.div_ceil(2), h.div_ceil(2));
    let mut out = Vec::with_capacity(hw * hh);
    for y in 0..hh {
        let a = &samples[2 * y * w..][..w];
        let b = &samples[(2 * y + 1).min(h - 1) * w..][..w];
        for x in 0..hw {
            let (x0, x1) = (2 * x, (2 * x + 1).min(w - 1));
            out.push(((a[x0] as u32 + a[x1] as u32 + b[x0] as u32 + b[x1] as u32 + 2) >> 2) as u8);
        }
    }
    out
}

/// A quantization table scaled for `quality` as the IJG's software does.
fn scaled(base: &[u8; 64], quality: u8) -> [u16; 64] {
    let q = quality.clamp(1, 100) as u32;
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    base.map(|b| ((b as u32 * scale + 50) / 100).clamp(1, 255) as u16)
}

/// The size category of a value and its bits as T.81 F.1.2.1 writes them.
#[inline]
fn category(v: i32) -> (u32, u32) {
    let n = 32 - v.unsigned_abs().leading_zeros();
    let bits = (if v < 0 { v - 1 } else { v }) as u32 & ((1 << n) - 1);
    (n, bits)
}

/// The symbols of a block in zigzag order: each one's table (false for
/// DC), symbol, extra bits and their count.
#[inline]
fn symbols(block: &[i16; 64], pred: &mut i16, mut emit: impl FnMut(bool, u8, u32, u32)) {
    let (n, bits) = category(block[0] as i32 - *pred as i32);
    *pred = block[0];
    emit(false, n as u8, bits, n);
    // The places of the coefficients that aren't zero, as bits.
    let mut mask = 0u64;
    for (k, &c) in block.iter().enumerate() {
        mask |= ((c != 0) as u64) << k;
    }
    mask &= !1;
    let mut last = 0;
    while mask != 0 {
        let k = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let mut run = (k - last - 1) as u32;
        while run >= 16 {
            emit(true, 0xf0, 0, 0);
            run -= 16;
        }
        let (n, bits) = category(block[k] as i32);
        emit(true, (run << 4 | n) as u8, bits, n);
        last = k;
    }
    if last < 63 {
        emit(true, 0, 0, 0);
    }
}

/// The file of a layout.
pub(super) fn write(layout: &Layout) -> Vec<u8> {
    let parts = &layout.parts;
    let hmax = parts.iter().map(|p| p.h).max().unwrap_or(1);
    let vmax = parts.iter().map(|p| p.v).max().unwrap_or(1);
    let (mcux, mcuy) = (layout.width.div_ceil(8 * hmax), layout.height.div_ceil(8 * vmax));
    let quant = [scaled(&LUMA, layout.quality), scaled(&CHROMA, layout.quality)];
    let single = parts.len() == 1;

    // Each part's blocks, quantized, in zigzag order.
    let grids: Vec<(usize, usize)> = parts
        .iter()
        .map(|p| if single { (p.width.div_ceil(8), p.height.div_ceil(8)) } else { (mcux * p.h, mcuy * p.v) })
        .collect();
    let blocks: Vec<Vec<[i16; 64]>> = parts.iter().zip(&grids).map(|(p, &grid)| transformed(p, grid, &quant[p.table])).collect();

    // The blocks in the order they are written, an MCU at a time.
    let per_mcu = if single { 1 } else { parts.iter().map(|p| p.h * p.v).sum() };
    let mut order: Vec<(usize, usize)> = Vec::with_capacity(blocks.iter().map(Vec::len).sum());
    if single {
        order.extend((0..blocks[0].len()).map(|i| (0, i)));
    } else {
        for my in 0..mcuy {
            for mx in 0..mcux {
                for (k, p) in parts.iter().enumerate() {
                    for y in my * p.v..my * p.v + p.v {
                        for x in mx * p.h..mx * p.h + p.h {
                            order.push((k, y * grids[k].0 + x));
                        }
                    }
                }
            }
        }
    }
    let interval = if layout.restart > 0 { layout.restart * per_mcu } else { usize::MAX };

    // Work is split into runs of whole MCUs, each on a thread of its own,
    // starting from each component's DC as the run before left it.
    let per = (order.len() / per_mcu).div_ceil(threads_for(order.len() * 128)) * per_mcu;
    let preds_at = |from: usize| {
        let mut preds = vec![0i16; parts.len()];
        if !from.is_multiple_of(interval) {
            for &(k, b) in &order[from - per_mcu..from] {
                preds[k] = blocks[k][b][0];
            }
        }
        preds
    };

    // Symbol counts: DC luma, DC chroma, AC luma, AC chroma.
    let mut counts = [[0u32; 256]; 4];
    let runs = on_threads(order.len(), per, |from, to| {
        let mut counts = [[0u32; 256]; 4];
        let mut preds = preds_at(from);
        for (i, &(k, b)) in order[from..to].iter().enumerate() {
            if i > 0 && (from + i).is_multiple_of(interval) {
                preds.fill(0);
            }
            let t = parts[k].table;
            symbols(&blocks[k][b], &mut preds[k], |ac, symbol, _, _| counts[t + 2 * ac as usize][symbol as usize] += 1);
        }
        counts
    });
    for run in runs {
        for (total, part) in counts.iter_mut().zip(&run) {
            for (t, p) in total.iter_mut().zip(part) {
                *t += p;
            }
        }
    }
    let used = [true, parts.iter().any(|p| p.table == 1)];
    let codes: Vec<Option<Code>> =
        counts.iter().enumerate().map(|(i, c)| used[i % 2].then(|| Code::fitted(c))).collect();

    let mut out = Vec::with_capacity(layout.width * layout.height / 2 + 1024);
    out.extend_from_slice(&[0xff, 0xd8]);
    match layout.adobe {
        Some(transform) => segment(&mut out, 0xee, &[b'A', b'd', b'o', b'b', b'e', 0, 100, 0, 0, 0, 0, transform]),
        None => segment(&mut out, 0xe0, &[b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0]),
    }
    let mut dqt = Vec::new();
    for (t, table) in quant.iter().enumerate().filter(|&(t, _)| used[t]) {
        dqt.push(t as u8);
        dqt.extend(ZIGZAG.iter().map(|&n| table[n] as u8));
    }
    segment(&mut out, 0xdb, &dqt);
    let mut sof = vec![8];
    sof.extend_from_slice(&(layout.height as u16).to_be_bytes());
    sof.extend_from_slice(&(layout.width as u16).to_be_bytes());
    sof.push(parts.len() as u8);
    for p in parts {
        sof.extend_from_slice(&[p.id, (p.h << 4 | p.v) as u8, p.table as u8]);
    }
    segment(&mut out, 0xc0, &sof);
    let mut dht = Vec::new();
    for (i, code) in codes.iter().enumerate() {
        if let Some(code) = code {
            dht.push((((i / 2) << 4) | (i % 2)) as u8);
            dht.extend_from_slice(&code.counts);
            dht.extend_from_slice(&code.values);
        }
    }
    segment(&mut out, 0xc4, &dht);
    if layout.restart > 0 {
        segment(&mut out, 0xdd, &(layout.restart as u16).to_be_bytes());
    }
    let mut sos = vec![parts.len() as u8];
    for p in parts {
        sos.extend_from_slice(&[p.id, (p.table << 4 | p.table) as u8]);
    }
    sos.extend_from_slice(&[0, 63, 0]);
    segment(&mut out, 0xda, &sos);

    let mut w = Writer::new(out);
    let code = |k: usize| (codes[parts[k].table].as_ref().unwrap(), codes[parts[k].table + 2].as_ref().unwrap());
    if layout.restart > 0 {
        let mut preds = vec![0i16; parts.len()];
        let mut marker = 0;
        for (i, &(k, b)) in order.iter().enumerate() {
            if i > 0 && i.is_multiple_of(interval) {
                w.align();
                w.out.extend_from_slice(&[0xff, 0xd0 + marker]);
                marker = (marker + 1) % 8;
                preds.fill(0);
            }
            let (dc, ac) = code(k);
            symbols(&blocks[k][b], &mut preds[k], |is_ac, symbol, bits, n| w.code(if is_ac { ac } else { dc }, symbol, bits, n));
        }
    } else {
        // Runs written raw, then put in the stream.
        let runs = on_threads(order.len(), per, |from, to| {
            let mut run = Writer::raw((to - from) * 16);
            let mut preds = preds_at(from);
            for &(k, b) in &order[from..to] {
                let (dc, ac) = code(k);
                symbols(&blocks[k][b], &mut preds[k], |is_ac, symbol, bits, n| run.code(if is_ac { ac } else { dc }, symbol, bits, n));
            }
            run.finish_raw()
        });
        for run in &runs {
            w.append(run);
        }
    }
    w.align();
    let mut out = w.out;
    out.extend_from_slice(&[0xff, 0xd9]);
    out
}

/// `f` over runs of `per` of `0..total`, each on a thread of its own when
/// there are more than one, the results in order.
fn on_threads<R: Send>(total: usize, per: usize, f: impl Fn(usize, usize) -> R + Sync) -> Vec<R> {
    if per >= total {
        return vec![f(0, total)];
    }
    std::thread::scope(|scope| {
        let f = &f;
        let handles: Vec<_> = (0..total).step_by(per).map(|from| scope.spawn(move || f(from, (from + per).min(total)))).collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).collect()
    })
}

fn segment(out: &mut Vec<u8>, marker: u8, body: &[u8]) {
    out.extend_from_slice(&[0xff, marker]);
    out.extend_from_slice(&(body.len() as u16 + 2).to_be_bytes());
    out.extend_from_slice(body);
}

/// The blocks of a part over a grid of `grid` blocks, edges repeated,
/// transformed and quantized by `q`, in zigzag order.
fn transformed(part: &Part, grid: (usize, usize), q: &[u16; 64]) -> Vec<[i16; 64]> {
    let (pw, ph) = (part.width, part.height);
    // Dividing by 8q as a multiplication: exact for the sizes that come up.
    let recip: [u64; 64] = q.map(|q| (1u64 << 32).div_ceil(q as u64 * 8));
    let mut blocks = vec![[0i16; 64]; grid.0 * grid.1];
    in_parallel(&mut blocks, grid.0, |first, run| {
        let mut data = [0i32; 64];
        for (r, line) in run.chunks_exact_mut(grid.0).enumerate() {
            let by = first + r;
            let rows: [&[u8]; 8] = std::array::from_fn(|r| &part.samples[(by * 8 + r).min(ph - 1) * pw..][..pw]);
            for (bx, block) in line.iter_mut().enumerate() {
                if bx * 8 + 8 <= pw {
                    for (r, row) in rows.iter().enumerate() {
                        for (d, &s) in data[r * 8..r * 8 + 8].iter_mut().zip(&row[bx * 8..bx * 8 + 8]) {
                            *d = s as i32 - 128;
                        }
                    }
                } else {
                    for (r, row) in rows.iter().enumerate() {
                        for c in 0..8 {
                            data[r * 8 + c] = row[(bx * 8 + c).min(pw - 1)] as i32 - 128;
                        }
                    }
                }
                fdct(&mut data);
                for (k, &n) in ZIGZAG.iter().enumerate() {
                    let v = data[n];
                    let half = q[n] as u64 * 4;
                    let level = (((v.unsigned_abs() as u64 + half) * recip[n]) >> 32).min(if k == 0 { 1024 } else { 1023 }) as i16;
                    block[k] = if v < 0 { -level } else { level };
                }
            }
        }
    });
    blocks
}
