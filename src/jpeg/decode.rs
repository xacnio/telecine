//! Reading JPEG files (T.81 annex B, F.2 and G.2): the markers, then each
//! scan's blocks, then the components upsampled and turned into BGRA.
//!
//! Data cut off inside a scan leaves the rest of the picture grey, as other
//! decoders show it; other broken data fails.

use super::dct::idct;
use super::huffman::{Bits, Table};
use super::sample::{times, Plane, Ycc};
use super::{broken, in_parallel, ZIGZAG};
use crate::error::{Error, Result};
use crate::image::{Decoded, MAX_PIXELS};

struct Component {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    /// Blocks a row and rows of blocks, to whole MCUs.
    bw: usize,
    bh: usize,
    /// Size in samples, without the padding.
    width: usize,
    height: usize,
    /// The coefficients, 64 a block, transformed once all scans are read.
    coefs: Vec<i16>,
    /// The quantization table as it was at the component's first scan.
    q: Option<[u16; 64]>,
    pred: i32,
}

struct Frame {
    width: usize,
    height: usize,
    progressive: bool,
    comps: Vec<Component>,
    hmax: usize,
    vmax: usize,
    mcux: usize,
    mcuy: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Sequential,
    DcFirst,
    DcRefine,
    AcFirst,
    AcRefine,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    quant: [Option<[u16; 64]>; 4],
    dc: [Option<Table>; 4],
    ac: [Option<Table>; 4],
    interval: usize,
    frame: Option<Frame>,
    adobe: Option<u8>,
    jfif: bool,
    icc: Vec<(u8, u8, &'a [u8])>,
    orientation: Option<u16>,
    scans: usize,
}

/// A picture's components as decoded, each at its own sampling.
pub(crate) struct Components {
    pub width: usize,
    pub height: usize,
    pub hmax: usize,
    pub vmax: usize,
    pub planes: Vec<Samples>,
    pub colours: Colours,
    /// Where the data after the picture's end of image marker starts.
    pub end: usize,
    icc: Option<Vec<u8>>,
    orientation: u16,
}

/// One component's samples: `width` x `height` of them, `stride` apart,
/// at sampling factors `h` and `v`.
pub(crate) struct Samples {
    pub data: Vec<u8>,
    pub stride: usize,
    pub width: usize,
    pub height: usize,
    pub h: usize,
    pub v: usize,
}

/// The picture in a JPEG file.
pub(crate) fn decode(data: &[u8]) -> Result<Decoded> {
    components(data)?.into_bgra()
}

/// The components of the picture in a JPEG file. Tables a picture leaves
/// out are those of T.81 annex K.3, as Motion JPEG streams expect.
pub(crate) fn components(data: &[u8]) -> Result<Components> {
    if !super::is_jpeg(data) {
        return Err(broken("no start of image"));
    }
    let [dc0, dc1, ac0, ac1] = super::huffman::standard_tables()?;
    let mut r = Reader {
        data,
        pos: 2,
        quant: [None; 4],
        dc: [Some(dc0), Some(dc1), None, None],
        ac: [Some(ac0), Some(ac1), None, None],
        interval: 0,
        frame: None,
        adobe: None,
        jfif: false,
        icc: Vec::new(),
        orientation: None,
        scans: 0,
    };
    let mut end = data.len();
    while let Some(marker) = r.next_marker() {
        match marker {
            0xd9 => {
                end = r.pos;
                break;
            }
            0xd8 | 0xd0..=0xd7 | 0x01 => {}
            0xc0..=0xc2 => r.frame_header(marker == 0xc2)?,
            0xc4 => r.huffman_tables()?,
            0xcc => return Err(Error::Unsupported("arithmetic-coded JPEG pictures".into())),
            0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf => {
                let kind = if marker & 3 == 3 { "lossless" } else if marker >= 0xc9 { "arithmetic-coded" } else { "hierarchical" };
                return Err(Error::Unsupported(format!("{kind} JPEG pictures")));
            }
            0xdb => r.quantization_tables()?,
            0xdd => {
                let body = r.segment()?;
                let b = body.get(..2).ok_or_else(|| broken("a short restart interval"))?;
                r.interval = u16::from_be_bytes([b[0], b[1]]) as usize;
            }
            0xda => {
                r.scan()?;
                r.scans += 1;
            }
            0xe0..=0xef => r.application(marker)?,
            _ => {
                r.segment()?;
            }
        }
    }
    r.finish(end)
}

impl<'a> Reader<'a> {
    /// The next marker's code, past whatever comes before it.
    fn next_marker(&mut self) -> Option<u8> {
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xff {
                let m = self.data[self.pos + 1];
                if m != 0 && m != 0xff {
                    self.pos += 2;
                    return Some(m);
                }
            }
            self.pos += 1;
        }
        None
    }

    /// The body of the segment at `pos`, after its length.
    fn segment(&mut self) -> Result<&'a [u8]> {
        let len = match self.data.get(self.pos..self.pos + 2) {
            Some(b) => u16::from_be_bytes([b[0], b[1]]) as usize,
            None => return Err(broken("a segment is cut off")),
        };
        let body = self.data.get(self.pos + 2..self.pos + len.max(2)).filter(|_| len >= 2);
        let body = body.ok_or_else(|| broken("a segment is cut off"))?;
        self.pos += len;
        Ok(body)
    }

    fn application(&mut self, marker: u8) -> Result<()> {
        let body = self.segment()?;
        match marker {
            0xe0 if body.starts_with(b"JFIF\0") => self.jfif = true,
            0xe1 if body.starts_with(b"Exif\0\0") && self.orientation.is_none() => {
                self.orientation = Some(crate::tiff::exif_orientation(&body[6..]));
            }
            0xe2 if body.starts_with(b"ICC_PROFILE\0") && body.len() >= 14 => {
                self.icc.push((body[12], body[13], &body[14..]));
            }
            0xee if body.starts_with(b"Adobe") && body.len() >= 12 => self.adobe = Some(body[11]),
            _ => {}
        }
        Ok(())
    }

    fn quantization_tables(&mut self) -> Result<()> {
        let mut body = self.segment()?;
        while let Some((&pq_tq, rest)) = body.split_first() {
            let (wide, t) = (pq_tq >> 4, (pq_tq & 15) as usize);
            let size = if wide == 1 { 128 } else { 64 };
            if wide > 1 || t > 3 || rest.len() < size {
                return Err(broken("a bad quantization table"));
            }
            let mut table = [0u16; 64];
            for (k, &natural) in ZIGZAG.iter().enumerate() {
                table[natural] = if wide == 1 { u16::from_be_bytes([rest[2 * k], rest[2 * k + 1]]) } else { rest[k] as u16 };
            }
            self.quant[t] = Some(table);
            body = &rest[size..];
        }
        Ok(())
    }

    fn huffman_tables(&mut self) -> Result<()> {
        let mut body = self.segment()?;
        while let Some((&tc_th, rest)) = body.split_first() {
            let (class, t) = (tc_th >> 4, (tc_th & 15) as usize);
            if class > 1 || t > 3 || rest.len() < 16 {
                return Err(broken("a bad Huffman table"));
            }
            let counts: [u8; 16] = rest[..16].try_into().unwrap_or_default();
            let total: usize = counts.iter().map(|&c| c as usize).sum();
            let values = rest.get(16..16 + total).ok_or_else(|| broken("a Huffman table is cut off"))?;
            let table = Table::new(&counts, values)?;
            if class == 0 {
                if values.iter().any(|&v| v > 11) {
                    return Err(broken("a bad DC Huffman table"));
                }
                self.dc[t] = Some(table);
            } else {
                self.ac[t] = Some(table);
            }
            body = &rest[16 + total..];
        }
        Ok(())
    }

    fn frame_header(&mut self, progressive: bool) -> Result<()> {
        if self.frame.is_some() {
            return Err(broken("two frames"));
        }
        let b = self.segment()?;
        if b.len() < 6 {
            return Err(broken("a short frame header"));
        }
        if b[0] != 8 {
            return Err(Error::Unsupported(format!("{}-bit JPEG pictures", b[0])));
        }
        let height = u16::from_be_bytes([b[1], b[2]]) as usize;
        let width = u16::from_be_bytes([b[3], b[4]]) as usize;
        let n = b[5] as usize;
        if height == 0 {
            return Err(Error::Unsupported("JPEG pictures whose height comes after their data".into()));
        }
        if width == 0 {
            return Err(broken("no width"));
        }
        if !matches!(n, 1 | 3 | 4) {
            return Err(Error::Unsupported(format!("JPEG pictures of {n} components")));
        }
        if (width * height) as u64 > MAX_PIXELS {
            return Err(Error::Unsupported(format!("a {width}x{height} JPEG picture, larger than this decoder takes")));
        }
        let specs = b.get(6..6 + 3 * n).ok_or_else(|| broken("a short frame header"))?;
        let mut comps = Vec::with_capacity(n);
        for spec in specs.as_chunks::<3>().0 {
            let (h, v, tq) = ((spec[1] >> 4) as usize, (spec[1] & 15) as usize, spec[2] as usize);
            if !(1..=4).contains(&h) || !(1..=4).contains(&v) || tq > 3 {
                return Err(broken("bad sampling factors"));
            }
            if comps.iter().any(|c: &Component| c.id == spec[0]) {
                return Err(broken("two components of one id"));
            }
            comps.push(Component {
                id: spec[0],
                h,
                v,
                tq,
                bw: 0,
                bh: 0,
                width: 0,
                height: 0,
                coefs: Vec::new(),
                q: None,
                pred: 0,
            });
        }
        let hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
        let vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
        let mcux = width.div_ceil(8 * hmax);
        let mcuy = height.div_ceil(8 * vmax);
        let mut coded = 0;
        for c in &mut comps {
            c.bw = mcux * c.h;
            c.bh = mcuy * c.v;
            c.width = (width * c.h).div_ceil(hmax);
            c.height = (height * c.v).div_ceil(vmax);
            coded += c.width.div_ceil(8) * c.height.div_ceil(8);
        }
        // Each block takes at least a bit.
        if coded > self.data.len().saturating_mul(8) {
            return Err(broken(format!("too little data for {width}x{height} pixels")));
        }
        for c in &mut comps {
            c.coefs = vec![0; c.bw * c.bh * 64];
        }
        self.frame = Some(Frame { width, height, progressive, comps, hmax, vmax, mcux, mcuy });
        Ok(())
    }

    fn scan(&mut self) -> Result<()> {
        let body = self.segment()?;
        let frame = self.frame.as_mut().ok_or_else(|| broken("a scan before the frame header"))?;
        let n = *body.first().unwrap_or(&0) as usize;
        if !(1..=4).contains(&n) || body.len() < 1 + 2 * n + 3 {
            return Err(broken("a bad scan header"));
        }
        // Each component of the scan: its index and its tables.
        let mut sel: Vec<(usize, usize, usize)> = Vec::with_capacity(n);
        for k in 0..n {
            let (id, t) = (body[1 + 2 * k], body[2 + 2 * k]);
            let index = frame.comps.iter().position(|c| c.id == id).ok_or_else(|| broken("a scan of a missing component"))?;
            if sel.iter().any(|s| s.0 == index) || t >> 4 > 3 || t & 15 > 3 {
                return Err(broken("a bad scan header"));
            }
            sel.push((index, (t >> 4) as usize, (t & 15) as usize));
        }
        let (ss, se) = (body[1 + 2 * n] as usize, body[2 + 2 * n] as usize);
        let (ah, al) = ((body[3 + 2 * n] >> 4) as u32, (body[3 + 2 * n] & 15) as u32);
        let mode = if !frame.progressive {
            Mode::Sequential
        } else {
            if se > 63 || ss > se || (ss == 0 && se != 0) || (ss > 0 && n != 1) || ah > 13 || al > 13 {
                return Err(broken("a bad progressive scan"));
            }
            match (ss, ah) {
                (0, 0) => Mode::DcFirst,
                (0, _) => Mode::DcRefine,
                (_, 0) => Mode::AcFirst,
                _ => Mode::AcRefine,
            }
        };
        let (ss, se) = if mode == Mode::Sequential { (0, 63) } else { (ss, se) };
        let mut dc = Vec::with_capacity(n);
        let mut ac = Vec::with_capacity(n);
        for &(index, td, ta) in &sel {
            let c = &mut frame.comps[index];
            let needs_dc = matches!(mode, Mode::Sequential | Mode::DcFirst);
            let needs_ac = matches!(mode, Mode::Sequential | Mode::AcFirst | Mode::AcRefine);
            let missing = || broken("a scan without its Huffman table");
            dc.push(if needs_dc { Some(self.dc[td].as_ref().ok_or_else(missing)?) } else { None });
            ac.push(if needs_ac { Some(self.ac[ta].as_ref().ok_or_else(missing)?) } else { None });
            if c.q.is_none() {
                c.q = Some(self.quant[c.tq].ok_or_else(|| broken("a scan without its quantization table"))?);
            }
            c.pred = 0;
        }

        let (mcux, mcuy) = (frame.mcux, frame.mcuy);
        let (units_x, units_y) = match sel[..] {
            [(index, ..)] => {
                let c = &frame.comps[index];
                (c.width.div_ceil(8), c.height.div_ceil(8))
            }
            _ => (mcux, mcuy),
        };
        let total = units_x * units_y;
        let mut bits = Bits::new(self.data, self.pos);
        let mut eobrun = 0u32;
        let interval = self.interval;
        let mut u = 0;
        while u < total {
            if interval > 0 && u > 0 && u % interval == 0 {
                bits.restart();
                eobrun = 0;
                for &(index, ..) in &sel {
                    frame.comps[index].pred = 0;
                }
            }
            let (ux, uy) = (u % units_x, u / units_x);
            let mut ok = Ok(());
            'unit: for (k, &(index, ..)) in sel.iter().enumerate() {
                let c = &mut frame.comps[index];
                let (h, v) = if sel.len() == 1 { (1, 1) } else { (c.h, c.v) };
                for by in uy * v..uy * v + v {
                    for bx in ux * h..ux * h + h {
                        let at = by * c.bw + bx;
                        ok = match mode {
                            Mode::Sequential => {
                                let block = &mut c.coefs.as_chunks_mut::<64>().0[at];
                                sequential(&mut bits, dc[k].unwrap(), ac[k].unwrap(), &mut c.pred, block)
                            }
                            Mode::DcFirst => {
                                dc_first(&mut bits, dc[k].unwrap(), &mut c.pred, &mut c.coefs[at * 64], al)
                            }
                            Mode::DcRefine => {
                                if bits.get(1) == 1 {
                                    c.coefs[at * 64] |= 1 << al;
                                }
                                Ok(())
                            }
                            Mode::AcFirst => {
                                ac_first(&mut bits, ac[k].unwrap(), &mut c.coefs[at * 64..][..64], ss, se, al, &mut eobrun)
                            }
                            Mode::AcRefine => {
                                ac_refine(&mut bits, ac[k].unwrap(), &mut c.coefs[at * 64..][..64], ss, se, al, &mut eobrun)
                            }
                        };
                        if ok.is_err() {
                            break 'unit;
                        }
                    }
                }
            }
            if bits.overrun() {
                // Cut off: on to the next interval, or the end.
                if interval == 0 {
                    break;
                }
                u = (u / interval + 1) * interval;
                continue;
            }
            if ok.is_err() {
                return Err(broken("bad entropy-coded data"));
            }
            u += 1;
        }
        self.pos = bits.pos;
        Ok(())
    }

    fn finish(mut self, end: usize) -> Result<Components> {
        let frame = self.frame.take().ok_or_else(|| broken("no frame header"))?;
        if self.scans == 0 {
            return Err(broken("no picture data"));
        }
        let Frame { width, height, mut comps, hmax, vmax, .. } = frame;
        // Each component's samples, `bw * 8` a row; ones never scanned are grey.
        let planes: Vec<Samples> = comps
            .iter()
            .map(|c| {
                let q = c.q.unwrap_or([1; 64]);
                let stride = c.bw * 8;
                let mut plane = vec![0u8; stride * c.bh * 8];
                let blocks = c.coefs.as_chunks::<64>().0;
                in_parallel(&mut plane, stride * 8, |first, rows| {
                    for (r, band) in rows.chunks_exact_mut(stride * 8).enumerate() {
                        let by = first + r;
                        for (bx, coefs) in blocks[by * c.bw..(by + 1) * c.bw].iter().enumerate() {
                            idct(coefs, &q, &mut band[bx * 8..], stride);
                        }
                    }
                });
                Samples { data: plane, stride, width: c.width, height: c.height, h: c.h, v: c.v }
            })
            .collect();
        for c in &mut comps {
            c.coefs = Vec::new();
        }
        let ids: Vec<u8> = comps.iter().map(|c| c.id).collect();
        let colours = match comps.len() {
            1 => Colours::Grey,
            3 if self.jfif => Colours::Ycc,
            3 => match self.adobe {
                Some(0) => Colours::Rgb,
                Some(_) => Colours::Ycc,
                None if ids == b"RGB" => Colours::Rgb,
                None => Colours::Ycc,
            },
            _ => match self.adobe {
                Some(0) => Colours::Cmyk { inverted: true },
                Some(_) => Colours::Ycck,
                None => Colours::Cmyk { inverted: false },
            },
        };
        let icc = match colours {
            Colours::Cmyk { .. } | Colours::Ycck => None,
            _ => icc_profile(&mut self.icc),
        };
        let orientation = self.orientation.filter(|o| (1..=8).contains(o)).unwrap_or(1);
        Ok(Components { width, height, hmax, vmax, planes, colours, end, icc, orientation })
    }
}

impl Components {
    /// The picture upsampled and turned into BGRA.
    fn into_bgra(self) -> Result<Decoded> {
        let Self { width, height, hmax, vmax, colours, .. } = self;
        let planes: Vec<Plane> = self
            .planes
            .iter()
            .map(|s| Plane { data: &s.data, stride: s.stride, width: s.width, height: s.height, h: s.h, v: s.v })
            .collect();
        let ycc = Ycc::new();
        let mut pixels = vec![0u8; width * height * 4];
        in_parallel(&mut pixels, width * 4, |first, run| {
            let mut rows: Vec<Vec<u8>> = planes.iter().map(|p| vec![0; p.row_len(hmax, width)]).collect();
            for (i, out) in run.chunks_exact_mut(width * 4).enumerate() {
                for (p, row) in planes.iter().zip(&mut rows) {
                    p.row(hmax, vmax, first + i, row, width);
                }
                convert(colours, &ycc, &rows, out.as_chunks_mut::<4>().0);
            }
        });
        Ok(Decoded { width: width as u32, height: height as u32, pixels, icc: self.icc, orientation: self.orientation })
    }
}

/// What the components hold.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Colours {
    Grey,
    Ycc,
    Rgb,
    Cmyk { inverted: bool },
    Ycck,
}

/// One row of components as BGRA.
fn convert(colours: Colours, ycc: &Ycc, rows: &[Vec<u8>], out: &mut [[u8; 4]]) {
    match colours {
        Colours::Grey => {
            for (o, &g) in out.iter_mut().zip(&rows[0]) {
                *o = [g, g, g, 255];
            }
        }
        Colours::Ycc => {
            for (o, ((&l, &cb), &cr)) in out.iter_mut().zip(rows[0].iter().zip(&rows[1]).zip(&rows[2])) {
                let [r, g, b] = ycc.rgb(l, cb, cr);
                *o = [b, g, r, 255];
            }
        }
        Colours::Rgb => {
            for (o, ((&r, &g), &b)) in out.iter_mut().zip(rows[0].iter().zip(&rows[1]).zip(&rows[2])) {
                *o = [b, g, r, 255];
            }
        }
        Colours::Cmyk { inverted } => {
            for (x, o) in out.iter_mut().enumerate() {
                let [c, m, y, k] = [rows[0][x], rows[1][x], rows[2][x], rows[3][x]];
                let [c, m, y, k] = if inverted { [c, m, y, k] } else { [!c, !m, !y, !k] };
                *o = [times(y, k), times(m, k), times(c, k), 255];
            }
        }
        Colours::Ycck => {
            for (x, o) in out.iter_mut().enumerate() {
                // The YCC part codes the inks themselves; K is inverted.
                let [r, g, b] = ycc.rgb(rows[0][x], rows[1][x], rows[2][x]);
                let k = rows[3][x];
                *o = [times(!b, k), times(!g, k), times(!r, k), 255];
            }
        }
    }
}

/// The profile from its APP2 chunks, when all of them are there.
fn icc_profile(chunks: &mut [(u8, u8, &[u8])]) -> Option<Vec<u8>> {
    chunks.sort_by_key(|c| c.0);
    let count = chunks.first()?.1 as usize;
    let whole = count == chunks.len() && chunks.iter().enumerate().all(|(i, c)| c.0 as usize == i + 1 && c.1 as usize == count);
    whole.then(|| chunks.iter().flat_map(|c| c.2.iter().copied()).collect())
}

type Step = std::result::Result<(), ()>;

/// A block of a sequential scan (T.81 F.2.2), in natural order.
#[inline]
fn sequential(bits: &mut Bits, dc: &Table, ac: &Table, pred: &mut i32, block: &mut [i16; 64]) -> Step {
    let t = dc.decode(bits).ok_or(())? as u32;
    *pred = pred.wrapping_add(bits.extended(t));
    block[0] = *pred as i16;
    let mut k = 1;
    while k < 64 {
        if let Some((run, value)) = ac.fast_ac(bits) {
            k += run;
            block[*ZIGZAG.get(k).ok_or(())?] = value as i16;
            k += 1;
            continue;
        }
        let rs = ac.decode(bits).ok_or(())?;
        let (run, size) = ((rs >> 4) as usize, (rs & 15) as u32);
        if size == 0 {
            if run != 15 {
                break;
            }
            k += 16;
            continue;
        }
        k += run;
        let value = bits.extended(size);
        block[*ZIGZAG.get(k).ok_or(())?] = value as i16;
        k += 1;
    }
    Ok(())
}

/// The first DC scan of a progressive frame (G.1.2.1).
fn dc_first(bits: &mut Bits, dc: &Table, pred: &mut i32, coef: &mut i16, al: u32) -> Step {
    let t = dc.decode(bits).ok_or(())? as u32;
    *pred = pred.wrapping_add(bits.extended(t));
    *coef = (*pred << al) as i16;
    Ok(())
}

/// The first scan of a band of AC coefficients (G.1.2.2).
fn ac_first(bits: &mut Bits, ac: &Table, coefs: &mut [i16], ss: usize, se: usize, al: u32, eobrun: &mut u32) -> Step {
    if *eobrun > 0 {
        *eobrun -= 1;
        return Ok(());
    }
    let mut k = ss;
    while k <= se {
        if let Some((run, value)) = ac.fast_ac(bits) {
            k += run;
            if k > se {
                return Err(());
            }
            coefs[ZIGZAG[k]] = (value << al) as i16;
            k += 1;
            continue;
        }
        let rs = ac.decode(bits).ok_or(())?;
        let (run, size) = ((rs >> 4) as u32, (rs & 15) as u32);
        if size == 0 {
            if run < 15 {
                *eobrun = (1 << run) - 1 + bits.get(run);
                break;
            }
            k += 16;
            continue;
        }
        k += run as usize;
        if k > se {
            return Err(());
        }
        coefs[ZIGZAG[k]] = (bits.extended(size) << al) as i16;
        k += 1;
    }
    Ok(())
}

/// A later scan of a band, one more bit of each coefficient (G.1.2.3).
fn ac_refine(bits: &mut Bits, ac: &Table, coefs: &mut [i16], ss: usize, se: usize, al: u32, eobrun: &mut u32) -> Step {
    let (p1, m1) = (1i32 << al, -1i32 << al);
    let refine = |bits: &mut Bits, c: &mut i16| {
        if bits.get(1) == 1 && (*c as i32 & p1) == 0 {
            *c = (*c as i32 + if *c >= 0 { p1 } else { m1 }) as i16;
        }
    };
    let mut k = ss;
    if *eobrun == 0 {
        while k <= se {
            let rs = ac.decode(bits).ok_or(())?;
            let (mut run, size) = ((rs >> 4) as u32, (rs & 15) as u32);
            let mut value = 0;
            if size != 0 {
                if size != 1 {
                    return Err(());
                }
                value = if bits.get(1) == 1 { p1 } else { m1 };
            } else if run != 15 {
                *eobrun = (1 << run) + bits.get(run);
                break;
            }
            // Past `run` coefficients still zero, refining the others on the way.
            while k <= se {
                let c = &mut coefs[ZIGZAG[k]];
                if *c != 0 {
                    refine(bits, c);
                } else {
                    if run == 0 {
                        break;
                    }
                    run -= 1;
                }
                k += 1;
            }
            if value != 0 {
                if k > se {
                    return Err(());
                }
                coefs[ZIGZAG[k]] = value as i16;
            }
            k += 1;
        }
    }
    if *eobrun > 0 {
        while k <= se {
            let c = &mut coefs[ZIGZAG[k]];
            if *c != 0 {
                refine(bits, c);
            }
            k += 1;
        }
        *eobrun -= 1;
    }
    Ok(())
}
