//! Decoded pictures on the CPU: NV12 scaling, HDR tone mapping and BGRA
//! conversion, shared by every system's frame readers; filtered scaling,
//! turning and overlays for exports.

/// Threads for a picture's rows: a few for big pictures, one for small.
fn threads_for(bytes: usize) -> usize {
    if bytes < 1 << 18 {
        return 1;
    }
    crate::pool::width()
}

/// Fills `out`, rows of `row` samples, a band of whole rows per thread:
/// `each(first row, band)`.
fn in_bands<T: Send>(out: &mut [T], row: usize, each: impl Fn(usize, &mut [T]) + Sync) {
    if row == 0 || out.is_empty() {
        return;
    }
    let rows = out.len() / row;
    let threads = threads_for(size_of_val(out));
    if threads == 1 {
        each(0, out);
        return;
    }
    let band = rows.div_ceil(threads).max(1);
    let each = &each;
    let tasks = out
        .chunks_mut(band * row)
        .enumerate()
        .map(|(index, chunk)| Box::new(move || each(index * band, chunk)) as Box<dyn FnOnce() + Send + '_>)
        .collect();
    crate::pool::run_all(tasks);
}

/// BT.2020 HDR, PQ or HLG, as tight P010 samples, to SDR BT.709 limited
/// range 8-bit NV12: each pixel to light with SDR white at 203 nits,
/// BT.709 primaries, a soft shoulder for highlights, then back.
pub(crate) fn tone_map(p010: &[u16], width: usize, height: usize, hlg: bool, full_range: bool) -> Vec<u8> {
    // Light in units of SDR white (203 nits) for each 10-bit code value.
    let light: Vec<f32> = (0..1024)
        .map(|code| {
            let e = (code as f32 / 1023.).clamp(0., 1.);
            if hlg {
                // HLG's inverse OETF, then its 1.2 system gamma at a 1000 nit peak.
                let scene = if e <= 0.5 { e * e / 3. } else { ((e - 0.559_910_7) / 0.178_832_77).exp() / 12. + 0.023_722_41 };
                scene.powf(1.2) * 1000. / 203.
            } else {
                let p = e.powf(1. / 78.843_75);
                let nits = ((p - 0.835_937_5).max(0.) / (18.851_563 - 18.687_5 * p)).powf(1. / 0.159_301_76) * 10000.;
                nits / 203.
            }
        })
        .collect();
    // Back to BT.709 code values with its own curve, as SDR video is made.
    let gamma: Vec<f32> = (0..4096)
        .map(|i| {
            let l = i as f32 / 4095.;
            if l < 0.018 { 4.5 * l } else { 1.099 * l.powf(0.45) - 0.099 }
        })
        .collect();
    let encode = |linear: f32| gamma[(linear.clamp(0., 1.) * 4095.) as usize];
    // A shoulder that keeps SDR white near its place and rolls highlights off.
    let shoulder = |x: f32| if x <= 0.7 { x } else { 0.7 + 0.3 * (1. - (-(x - 0.7) / 0.3).exp()) };
    let (y_off, y_range, c_range) = if full_range { (0., 1023., 1023.) } else { (64., 876., 896.) };
    let (luma, chroma) = p010.split_at(width * height);
    let mut out = vec![0u8; width * height * 3 / 2];
    let (out_luma, out_chroma) = out.split_at_mut(width * height);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
    let band = (height / 2).div_ceil(threads).max(1) * 2;
    std::thread::scope(|scope| {
        for ((rows, uv_rows), y0) in out_luma.chunks_mut(band * width).zip(out_chroma.chunks_mut(band / 2 * width)).zip((0..height).step_by(band)) {
            let (light, encode, shoulder) = (&light, &encode, &shoulder);
            scope.spawn(move || {
                for by in 0..rows.len() / width / 2 {
                    for bx in 0..width / 2 {
                        let c = (y0 / 2 + by) * width + bx * 2;
                        let u = ((chroma[c] >> 6) as f32 - 512.) / c_range;
                        let v = ((chroma[c + 1] >> 6) as f32 - 512.) / c_range;
                        let (mut u_sum, mut v_sum) = (0f32, 0f32);
                        for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                            let (y, x) = (y0 + by * 2 + dy, bx * 2 + dx);
                            let l = ((luma[y * width + x] >> 6) as f32 - y_off) / y_range;
                            // BT.2020 non-constant luminance, still coded.
                            let rgb = [l + 1.4746 * v, l - 0.164_553 * u - 0.571_353 * v, l + 1.8814 * u];
                            let lin = rgb.map(|e| light[(e * 1023.).round().clamp(0., 1023.) as usize]);
                            // BT.2020 to BT.709 primaries.
                            let r = 1.6605 * lin[0] - 0.5876 * lin[1] - 0.0728 * lin[2];
                            let g = -0.1246 * lin[0] + 1.1329 * lin[1] - 0.0083 * lin[2];
                            let b = -0.0182 * lin[0] - 0.1006 * lin[1] + 1.1187 * lin[2];
                            let peak = r.max(g).max(b);
                            let scale = if peak > 0. { shoulder(peak) / peak } else { 0. };
                            let [r, g, b] = [r, g, b].map(|c| encode(c * scale));
                            let y709 = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                            rows[(by * 2 + dy) * width + x] = (16. + 219. * y709).round() as u8;
                            u_sum += (b - y709) / 1.8556;
                            v_sum += (r - y709) / 1.5748;
                        }
                        uv_rows[by * width + bx * 2] = (128. + 224. * u_sum / 4.).round().clamp(16., 240.) as u8;
                        uv_rows[by * width + bx * 2 + 1] = (128. + 224. * v_sum / 4.).round().clamp(16., 240.) as u8;
                    }
                }
            });
        }
    });
    out
}

/// Tight NV12 of `stride` x even height to BGRA, the top-left `size` of it,
/// in bands of rows on a few threads, in 16-bit fixed point.
pub(crate) fn nv12_to_bgra(nv12: &[u8], stride: usize, size: (usize, usize), matrix: u8, full_range: bool, out: &mut Vec<u8>) {
    let (kr, kb): (f64, f64) = match matrix {
        1 => (0.2126, 0.0722),
        9 | 10 => (0.2627, 0.0593),
        _ => (0.299, 0.114),
    };
    let kg = 1. - kr - kb;
    let (y_scale, y_offset, c_scale) = if full_range { (1., 0, 1.) } else { (255. / 219., 16, 255. / 224.) };
    let fixed = |v: f64| (v * 65536.).round() as i32;
    let ys = fixed(y_scale);
    let (r_v, g_u, g_v, b_u) = (
        fixed(2. * (1. - kr) * c_scale),
        fixed(2. * kb * (1. - kb) / kg * c_scale),
        fixed(2. * kr * (1. - kr) / kg * c_scale),
        fixed(2. * (1. - kb) * c_scale),
    );
    let (luma, chroma) = nv12.split_at(stride * size.1.next_multiple_of(2));
    // Every byte is written: only new room is zeroed.
    out.truncate(size.0 * size.1 * 4);
    out.resize(size.0 * size.1 * 4, 0);
    in_bands(out, size.0 * 4, |first, rows| {
        for (r, row) in rows.chunks_exact_mut(size.0 * 4).enumerate() {
            let y = first + r;
            let y_row = &luma[y * stride..][..size.0];
            let c_row = &chroma[y / 2 * stride..][..size.0.next_multiple_of(2)];
            // Each pair of pixels shares its chroma sample; half is added
            // for rounding.
            let pair = |uv: &[u8; 2]| {
                let (u, v) = (uv[0] as i32 - 128, uv[1] as i32 - 128);
                (b_u * u + 32768, 32768 - g_u * u - g_v * v, r_v * v + 32768)
            };
            let pixel = |l: u8, (b, g, r): (i32, i32, i32)| {
                let l = (l as i32 - y_offset) * ys;
                [byte(l + b), byte(l + g), byte(l + r), 255]
            };
            let (pairs, last) = row.as_chunks_mut::<8>();
            let (lumas, odd) = y_row.as_chunks::<2>();
            let uvs = c_row.as_chunks::<2>().0;
            for ((out, l), uv) in pairs.iter_mut().zip(lumas).zip(uvs) {
                let c = pair(uv);
                let (a, b) = (pixel(l[0], c), pixel(l[1], c));
                *out = [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]];
            }
            if let (Some(&l), Some(uv)) = (odd.first(), uvs.get(lumas.len())) {
                last[..4].copy_from_slice(&pixel(l, pair(uv)));
            }
        }
    });
}

/// A 16-bit fixed point value as a byte, clamped.
#[inline]
fn byte(value: i32) -> u8 {
    (value >> 16).clamp(0, 255) as u8
}

/// Divides sums of up to `n` bytes by `n` with a multiply, exactly: the
/// error of the rounded-up reciprocal stays under one while
/// 255 * n * n < 2^32; larger counts divide.
#[derive(Clone, Copy)]
struct Divide {
    n: u32,
    reciprocal: u64,
}

impl Divide {
    fn new(n: u32) -> Self {
        Self { n, reciprocal: (1u64 << 32).div_ceil(n.max(1) as u64) }
    }

    #[inline]
    fn of(self, sum: u32) -> u32 {
        if self.n < 4096 { ((sum as u64 * self.reciprocal) >> 32) as u32 } else { sum / self.n }
    }
}

/// Scales tight NV12 by averaging the source area under each output pixel,
/// in bands of rows on a few threads.
pub(crate) fn scale_nv12(data: &[u8], width: u32, height: u32, to_width: u32, to_height: u32) -> Vec<u8> {
    let mut out = Vec::new();
    scale_nv12_into(data, (width, height), (to_width, to_height), &mut out);
    out
}

/// [`scale_nv12`] into a kept buffer.
pub(crate) fn scale_nv12_into(data: &[u8], (width, height): (u32, u32), (to_width, to_height): (u32, u32), out: &mut Vec<u8>) {
    let (sw, sh, dw, dh) = (width as usize, height as usize, to_width as usize, to_height as usize);
    let (cw, ch, dcw, dch) = (sw / 2, sh / 2, dw / 2, dh / 2);
    out.clear();
    out.resize(dw * dh + dcw * 2 * dch, 0);
    // The source span under each output column and row.
    let span = |i: usize, from: usize, to: usize| (i * from / to, ((i + 1) * from / to).max(i * from / to + 1).min(from));
    let spans = |from: usize, to: usize| (0..to).map(|i| span(i, from, to)).collect::<Vec<_>>();
    let (columns, chroma_columns) = (spans(sw, dw), spans(cw, dcw));
    let (luma, chroma) = data.split_at(sw * sh);
    let (out_luma, out_chroma) = out.split_at_mut(dw * dh);
    in_bands(out_luma, dw, |first, rows| {
        let mut sums = vec![0u32; sw];
        let mut divides = Vec::with_capacity(dw);
        let mut tall = 0;
        for (r, row) in rows.chunks_exact_mut(dw).enumerate() {
            let (y0, y1) = span(first + r, sh, dh);
            sums.fill(0);
            for line in luma[y0 * sw..y1 * sw].chunks_exact(sw) {
                sums.iter_mut().zip(line).for_each(|(sum, &v)| *sum += v as u32);
            }
            if tall != y1 - y0 {
                tall = y1 - y0;
                divides.clear();
                divides.extend(columns.iter().map(|&(x0, x1)| Divide::new((tall * (x1 - x0)) as u32)));
            }
            for ((value, &(x0, x1)), divide) in row.iter_mut().zip(&columns).zip(&divides) {
                let sum: u32 = sums[x0..x1].iter().sum();
                *value = divide.of(sum) as u8;
            }
        }
    });
    in_bands(out_chroma, dcw * 2, |first, rows| {
        let mut sums = vec![[0u32; 2]; cw];
        let mut divides = Vec::with_capacity(dcw);
        let mut tall = 0;
        for (r, row) in rows.chunks_exact_mut(dcw * 2).enumerate() {
            let (y0, y1) = span(first + r, ch, dch);
            sums.fill([0; 2]);
            for line in (y0..y1).map(|line| &chroma[line * sw..][..cw * 2]) {
                for (sum, uv) in sums.iter_mut().zip(line.as_chunks::<2>().0) {
                    sum[0] += uv[0] as u32;
                    sum[1] += uv[1] as u32;
                }
            }
            if tall != y1 - y0 {
                tall = y1 - y0;
                divides.clear();
                divides.extend(chroma_columns.iter().map(|&(x0, x1)| Divide::new((tall * (x1 - x0)) as u32)));
            }
            for ((pair, &(x0, x1)), divide) in row.as_chunks_mut::<2>().0.iter_mut().zip(&chroma_columns).zip(&divides) {
                let (u, v) = sums[x0..x1].iter().fold((0u32, 0u32), |(u, v), s| (u + s[0], v + s[1]));
                *pair = [divide.of(u) as u8, divide.of(v) as u8];
            }
        }
    });
}

/// NV12 to BGRA, `width` x `height` pixels: the data has rows of `width`
/// made even, and an even number of them. `matrix` as H.273 numbers it.
pub(crate) fn bgra_of_nv12(data: &[u8], (width, height): (u32, u32), matrix: u8, full_range: bool) -> Vec<u8> {
    let mut out = Vec::new();
    nv12_to_bgra(data, width.next_multiple_of(2) as usize, (width as usize, height as usize), matrix, full_range, &mut out);
    out
}

/// Weights of a scaler's filter are in units of 1 / 2^14.
#[cfg_attr(windows, allow(dead_code))]
const WEIGHT_BITS: u32 = 14;

/// One axis of a [`Scaler`]: for each output sample the first source
/// sample, how many it takes and where its weights start.
#[cfg_attr(windows, allow(dead_code))]
struct Axis {
    taps: Vec<(usize, usize, usize)>,
    weights: Vec<i32>,
}

#[cfg_attr(windows, allow(dead_code))]
impl Axis {
    /// A triangle filter from `from` samples to `to`: bilinear when growing,
    /// widened over every source sample under an output one when shrinking.
    fn new(from: usize, to: usize) -> Self {
        let scale = from as f64 / to as f64;
        let radius = scale.max(1.0);
        let mut taps = Vec::with_capacity(to);
        let mut weights = Vec::new();
        for i in 0..to {
            let center = (i as f64 + 0.5) * scale - 0.5;
            let lo = (center - radius).ceil() as i64;
            let hi = (center + radius).floor() as i64;
            // Samples past the edges count as the edge.
            let first = lo.clamp(0, from as i64 - 1) as usize;
            let last = hi.clamp(0, from as i64 - 1) as usize;
            let mut raw = vec![0f64; last - first + 1];
            for j in lo..=hi {
                let weight = (1.0 - (j as f64 - center).abs() / radius).max(0.0);
                raw[(j.clamp(0, from as i64 - 1) as usize) - first] += weight;
            }
            let total: f64 = raw.iter().sum::<f64>().max(1e-9);
            let mut fixed: Vec<i32> = raw.iter().map(|w| (w / total * (1 << WEIGHT_BITS) as f64).round() as i32).collect();
            // The rounding left over goes to the heaviest weight, so flat areas stay flat.
            let missing = (1 << WEIGHT_BITS) - fixed.iter().sum::<i32>();
            if let Some(most) = (0..fixed.len()).max_by_key(|&k| fixed[k]) {
                fixed[most] += missing;
            }
            taps.push((first, fixed.len(), weights.len()));
            weights.extend(fixed);
        }
        Self { taps, weights }
    }
}

/// Scales a plane of 1, 2 (NV12's chroma) or 4 (BGRA) interleaved
/// channels with a triangle filter, a band of rows per thread: bilinear when
/// growing, averaging what each output sample covers when shrinking.
#[cfg_attr(windows, allow(dead_code))]
pub(crate) struct Scaler {
    from: (usize, usize),
    to: (usize, usize),
    channels: usize,
    across: Axis,
    down: Axis,
    /// Rows filtered across, at 6 more bits than the samples.
    across_rows: Vec<u16>,
}

#[cfg_attr(windows, allow(dead_code))]
impl Scaler {
    /// From `from` to `to` samples (width, height) of `channels` each.
    pub fn new(from: (u32, u32), to: (u32, u32), channels: usize) -> Self {
        let (from, to) = ((from.0 as usize, from.1 as usize), (to.0 as usize, to.1 as usize));
        Self { from, to, channels, across: Axis::new(from.0, to.0), down: Axis::new(from.1, to.1), across_rows: Vec::new() }
    }

    /// Scales the `from`-sized area of `src` whose top left is byte `at`,
    /// rows `stride` bytes apart, into `dst`, tight rows of `to` samples.
    pub fn run(&mut self, src: &[u8], at: usize, stride: usize, dst: &mut [u8]) {
        let (channels, (sw, sh), (dw, dh)) = (self.channels, self.from, self.to);
        let out_row = dw * channels;
        if (sw, sh) == (dw, dh) {
            for (y, row) in dst.chunks_exact_mut(out_row).take(dh).enumerate() {
                row.copy_from_slice(&src[at + y * stride..][..out_row]);
            }
            return;
        }
        let across = &self.across;
        self.across_rows.resize(sh * out_row, 0);
        in_bands(&mut self.across_rows, out_row, |first, rows| {
            for (r, row) in rows.chunks_exact_mut(out_row).enumerate() {
                let line = &src[at + (first + r) * stride..][..sw * channels];
                for (x, &(start, count, w)) in across.taps.iter().enumerate() {
                    let weights = &across.weights[w..w + count];
                    for c in 0..channels {
                        let mut sum = 0i32;
                        for (k, &weight) in weights.iter().enumerate() {
                            sum += weight * line[(start + k) * channels + c] as i32;
                        }
                        row[x * channels + c] = ((sum + (1 << 7)) >> 8).clamp(0, u16::MAX as i32) as u16;
                    }
                }
            }
        });
        let (down, across_rows) = (&self.down, &self.across_rows);
        in_bands(&mut dst[..dh * out_row], out_row, |first, rows| {
            let mut sums = vec![0i32; out_row];
            for (r, row) in rows.chunks_exact_mut(out_row).enumerate() {
                let (start, count, w) = down.taps[first + r];
                sums.fill(0);
                for (k, &weight) in down.weights[w..w + count].iter().enumerate() {
                    let line = &across_rows[(start + k) * out_row..][..out_row];
                    sums.iter_mut().zip(line).for_each(|(sum, &v)| *sum += weight * v as i32);
                }
                // Six bits from across, fourteen from down.
                for (value, &sum) in row.iter_mut().zip(&sums) {
                    *value = ((sum + (1 << 19)) >> 20).clamp(0, 255) as u8;
                }
            }
        });
    }
}

/// Turns a tight plane of `width` x `height` samples of `channels` bytes
/// each by quarter `turns` clockwise into `dst`, in bands of rows.
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn turn_plane(src: &[u8], (width, height): (usize, usize), channels: usize, turns: u32, dst: &mut [u8]) {
    let (out_w, out_h) = if turns % 2 == 1 { (height, width) } else { (width, height) };
    let row = out_w * channels;
    in_bands(&mut dst[..out_h * row], row, |first, rows| {
        for (r, line) in rows.chunks_exact_mut(row).enumerate() {
            let y = first + r;
            for x in 0..out_w {
                // The source sample that lands at (x, y).
                let (sx, sy) = match turns % 4 {
                    1 => (y, height - 1 - x),
                    2 => (width - 1 - x, height - 1 - y),
                    3 => (width - 1 - y, x),
                    _ => (x, y),
                };
                let from = (sy * width + sx) * channels;
                line[x * channels..][..channels].copy_from_slice(&src[from..from + channels]);
            }
        }
    });
}

/// Mirrors a tight plane of `width` x `height` samples of `channels` bytes
/// each in place: left and right with `horizontal`, top and bottom with
/// `vertical`.
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn flip_plane(
    plane: &mut [u8],
    (width, height): (usize, usize),
    channels: usize,
    (horizontal, vertical): (bool, bool),
) {
    let row = width * channels;
    let plane = &mut plane[..row * height];
    if vertical {
        for y in 0..height / 2 {
            let (top, bottom) = plane.split_at_mut((height - 1 - y) * row);
            top[y * row..(y + 1) * row].swap_with_slice(&mut bottom[..row]);
        }
    }
    if horizontal {
        for line in plane.chunks_exact_mut(row) {
            for x in 0..width / 2 {
                let (left, right) = line.split_at_mut((width - 1 - x) * channels);
                left[x * channels..(x + 1) * channels].swap_with_slice(&mut right[..channels]);
            }
        }
    }
}

/// Darkens limited range NV12 toward black in place: `level` 0 is black, 1
/// leaves it as it is.
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn darken(nv12: &mut [u8], luma: usize, level: f32) {
    let scale = (level.clamp(0.0, 1.0) * 256.0).round() as i32;
    let (y, uv) = nv12.split_at_mut(luma.min(nv12.len()));
    y.iter_mut().for_each(|v| *v = (16 + (((*v as i32 - 16) * scale + 128) >> 8)).clamp(0, 255) as u8);
    uv.iter_mut().for_each(|v| *v = (128 + (((*v as i32 - 128) * scale + 128) >> 8)).clamp(0, 255) as u8);
}

/// Full-range NV12 into limited range, in place.
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn limit_range(nv12: &mut [u8], luma: usize) {
    let luma_map: [u8; 256] = std::array::from_fn(|v| (16.0 + v as f32 * 219.0 / 255.0).round() as u8);
    let chroma_map: [u8; 256] = std::array::from_fn(|v| (128.0 + (v as f32 - 128.0) * 224.0 / 255.0).round() as u8);
    let (y, uv) = nv12.split_at_mut(luma.min(nv12.len()));
    y.iter_mut().for_each(|v| *v = luma_map[*v as usize]);
    uv.iter_mut().for_each(|v| *v = chroma_map[*v as usize]);
}

/// A BGRA picture drawn over NV12 frames, BT.709 limited range like them:
/// its luma and chroma, premultiplied by its alpha, blended into the planes.
#[cfg_attr(windows, allow(dead_code))]
pub(crate) struct Overlay {
    /// x, y, width and height in the frame, all even.
    place: (usize, usize, usize, usize),
    /// Each pixel's premultiplied luma and how much of the frame shows through.
    luma: Vec<[f32; 2]>,
    /// Each 2x2 block's premultiplied Cb and Cr and how much shows through.
    chroma: Vec<[f32; 3]>,
}

#[cfg_attr(windows, allow(dead_code))]
impl Overlay {
    /// `picture` (BGRA) scaled to `place`'s size, at `opacity`.
    pub fn new(picture: &crate::image::Picture, opacity: f32, place: (u32, u32, u32, u32)) -> Self {
        let (x, y, w, h) = (place.0 as usize, place.1 as usize, place.2 as usize, place.3 as usize);
        // Premultiplied by alpha and opacity, so edges filter without fringes.
        let opacity = opacity.clamp(0.0, 1.0);
        let mut premultiplied = picture.pixels.clone();
        for px in premultiplied.as_chunks_mut::<4>().0 {
            let a = px[3] as f32 / 255.0 * opacity;
            *px = [(px[0] as f32 * a).round() as u8, (px[1] as f32 * a).round() as u8, (px[2] as f32 * a).round() as u8, (a * 255.0).round() as u8];
        }
        let mut sized = vec![0u8; w * h * 4];
        Scaler::new((picture.width, picture.height), (w as u32, h as u32), 4).run(&premultiplied, 0, picture.width as usize * 4, &mut sized);
        let rgba = |px: &[u8]| -> [f32; 4] { [px[2] as f32, px[1] as f32, px[0] as f32, px[3] as f32 / 255.0] };
        let luma = sized
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| {
                let [r, g, b, a] = rgba(px);
                [a * 16.0 + (0.2126 * r + 0.7152 * g + 0.0722 * b) * 219.0 / 255.0, 1.0 - a]
            })
            .collect();
        let mut chroma = Vec::with_capacity(w * h / 4);
        for by in 0..h / 2 {
            for bx in 0..w / 2 {
                let mut sum = [0f32; 4];
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let at = ((by * 2 + dy) * w + bx * 2 + dx) * 4;
                    let px = rgba(&sized[at..at + 4]);
                    sum.iter_mut().zip(px).for_each(|(s, v)| *s += v / 4.0);
                }
                let [r, g, b, a] = sum;
                let cb = a * 128.0 + (-0.1146 * r - 0.3854 * g + 0.5 * b) * 224.0 / 255.0;
                let cr = a * 128.0 + (0.5 * r - 0.4542 * g - 0.0458 * b) * 224.0 / 255.0;
                chroma.push([cb, cr, 1.0 - a]);
            }
        }
        Self { place: (x, y, w, h), luma, chroma }
    }

    /// Draws it on tight NV12 `width` pixels wide with `luma` bytes of luma.
    pub fn draw(&self, nv12: &mut [u8], width: usize, luma: usize) {
        let (x, y, w, h) = self.place;
        let blend = |dst: &mut u8, value: f32, through: f32| *dst = (value + through * *dst as f32).round().clamp(0.0, 255.0) as u8;
        let (planes_y, planes_uv) = nv12.split_at_mut(luma);
        for (row, pixels) in self.luma.chunks_exact(w).enumerate() {
            let line = &mut planes_y[(y + row) * width + x..][..w];
            for (dst, &[value, through]) in line.iter_mut().zip(pixels) {
                blend(dst, value, through);
            }
        }
        for (row, blocks) in self.chroma.chunks_exact(w / 2).enumerate().take(h / 2) {
            let line = &mut planes_uv[(y / 2 + row) * width + x..][..w];
            for (pair, &[cb, cr, through]) in line.as_chunks_mut::<2>().0.iter_mut().zip(blocks) {
                blend(&mut pair[0], cb, through);
                blend(&mut pair[1], cr, through);
            }
        }
    }
}

/// An NV12 picture: the luma plane, then interleaved chroma at half size.
#[cfg_attr(windows, allow(dead_code))]
pub(crate) struct Nv12 {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

#[cfg_attr(windows, allow(dead_code))]
impl Nv12 {
    pub fn new(width: u32, height: u32) -> Self {
        let (width, height) = (width as usize, height as usize);
        Self { width, height, data: vec![0; width * height * 3 / 2] }
    }

    pub fn planes(&self) -> (&[u8], &[u8]) {
        self.data.split_at(self.width * self.height)
    }
}

/// BT.709, limited range, in 8-bit fixed point.
#[cfg_attr(windows, allow(dead_code))]
#[inline]
fn luma(b: i32, g: i32, r: i32) -> u8 {
    (((47 * r + 157 * g + 16 * b + 128) >> 8) + 16) as u8
}

#[cfg_attr(windows, allow(dead_code))]
#[inline]
fn chroma(b: i32, g: i32, r: i32) -> (u8, u8) {
    let u = ((-26 * r - 86 * g + 112 * b + 128) >> 8) + 128;
    let v = ((112 * r - 102 * g - 10 * b + 128) >> 8) + 128;
    (u.clamp(0, 255) as u8, v.clamp(0, 255) as u8)
}

/// Converts a `source` picture of `size` into `out`, scaling to its size by
/// taking the nearest pixel. Chroma averages each 2×2 block.
#[cfg_attr(windows, allow(dead_code))]
pub(crate) fn to_nv12(source: &[u8], (width, height): (usize, usize), out: &mut Nv12) {
    let (out_width, out_height) = (out.width, out.height);
    let columns: Vec<usize> = (0..out_width).map(|x| (x * width / out_width).min(width - 1) * 4).collect();
    let (luma_plane, chroma_plane) = out.data.split_at_mut(out_width * out_height);
    for pair in 0..out_height / 2 {
        let rows = [2 * pair, 2 * pair + 1].map(|y| {
            let line = (y * height / out_height).min(height - 1) * width * 4;
            &source[line..line + width * 4]
        });
        for (k, row) in rows.iter().enumerate() {
            let line = &mut luma_plane[(2 * pair + k) * out_width..][..out_width];
            for (value, &at) in line.iter_mut().zip(&columns) {
                *value = luma(row[at] as i32, row[at + 1] as i32, row[at + 2] as i32);
            }
        }
        let line = &mut chroma_plane[pair * out_width..][..out_width];
        for (block, uv) in line.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let (a, b) = (columns[2 * block], columns[2 * block + 1]);
            let sum = |channel: usize| {
                rows[0][a + channel] as i32 + rows[0][b + channel] as i32 + rows[1][a + channel] as i32 + rows[1][b + channel] as i32
            };
            let (u, v) = chroma((sum(0) + 2) >> 2, (sum(1) + 2) >> 2, (sum(2) + 2) >> 2);
            uv[0] = u;
            uv[1] = v;
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    /// PQ colours at or below SDR white come back as the BT.709 colours
    /// they were made from.
    #[test]
    fn tone_maps_pq() {
        let to_2020 = [[0.6274, 0.3293, 0.0433], [0.0691, 0.9195, 0.0114], [0.0164, 0.0880, 0.8956]];
        let pq = |linear: f64| {
            let y = (linear * 203. / 10000.).max(0.).powf(0.159_301_757_812_5);
            ((0.835_937_5 + 18.851_562_5 * y) / (1. + 18.6875 * y)).powf(78.843_75)
        };
        let oetf = |l: f64| if l < 0.018 { 4.5 * l } else { 1.099 * l.powf(0.45) - 0.099 };
        let colours = [[0.5, 0.5, 0.5], [0.6, 0.1, 0.1], [0.1, 0.6, 0.1], [0.1, 0.1, 0.6], [0.0, 0.0, 0.0], [0.05, 0.3, 0.02]];
        for colour in colours {
            let wide: Vec<f64> = to_2020.iter().map(|row| row.iter().zip(&colour).map(|(m, c)| m * c).sum::<f64>()).collect();
            let [r, g, b] = [pq(wide[0]), pq(wide[1]), pq(wide[2])];
            let y = 0.2627 * r + 0.678 * g + 0.0593 * b;
            let (u, v) = ((b - y) / 1.8814, (r - y) / 1.4746);
            let code = |x: f64| ((x * 1023.).round() as u16) << 6;
            let (yc, uc, vc) = (code((64. + 876. * y) / 1023.), code((512. + 896. * u) / 1023.), code((512. + 896. * v) / 1023.));
            let p010 = [yc, yc, yc, yc, uc, vc];
            let out = tone_map(&p010, 2, 2, false, false);
            let [r, g, b] = colour.map(oetf);
            let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let expected = [16. + 219. * y, 128. + 224. * (b - y) / 1.8556, 128. + 224. * (r - y) / 1.5748];
            let got = [out[0] as f64, out[4] as f64, out[5] as f64];
            for (got, expected) in got.iter().zip(expected) {
                assert!((got - expected).abs() <= 3., "{colour:?}: {got:?} for {expected:.1}");
            }
        }
    }

    /// The scaler gives what the single pass it replaces gives, and the
    /// converter all but the same, sizes that don't split evenly included.
    #[test]
    fn match_one_pass() {
        fn scale_once(data: &[u8], width: u32, height: u32, to_width: u32, to_height: u32) -> Vec<u8> {
            let (sw, sh, dw, dh) = (width as usize, height as usize, to_width as usize, to_height as usize);
            let mut out = Vec::with_capacity(dw * dh * 3 / 2);
            let span = |i: usize, from: usize, to: usize| (i * from / to, ((i + 1) * from / to).max(i * from / to + 1).min(from));
            let (luma, chroma) = data.split_at(sw * sh);
            for y in 0..dh {
                let (y0, y1) = span(y, sh, dh);
                for x in 0..dw {
                    let (x0, x1) = span(x, sw, dw);
                    let mut sum = 0u32;
                    for row in y0..y1 {
                        sum += luma[row * sw + x0..row * sw + x1].iter().map(|&v| v as u32).sum::<u32>();
                    }
                    out.push((sum / ((y1 - y0) * (x1 - x0)) as u32) as u8);
                }
            }
            let (cw, ch, dcw, dch) = (sw / 2, sh / 2, dw / 2, dh / 2);
            for y in 0..dch {
                let (y0, y1) = span(y, ch, dch);
                for x in 0..dcw {
                    let (x0, x1) = span(x, cw, dcw);
                    let (mut u, mut v) = (0u32, 0u32);
                    for row in y0..y1 {
                        for col in x0..x1 {
                            u += chroma[row * sw + col * 2] as u32;
                            v += chroma[row * sw + col * 2 + 1] as u32;
                        }
                    }
                    let n = ((y1 - y0) * (x1 - x0)) as u32;
                    out.push((u / n) as u8);
                    out.push((v / n) as u8);
                }
            }
            out
        }
        fn convert_once(nv12: &[u8], stride: usize, size: (usize, usize), matrix: u8, full_range: bool) -> Vec<u8> {
            let (kr, kb) = match matrix {
                1 => (0.2126, 0.0722),
                9 | 10 => (0.2627, 0.0593),
                _ => (0.299, 0.114),
            };
            let kg = 1. - kr - kb;
            let (y_scale, y_offset, c_scale) = if full_range { (1., 0., 1.) } else { (255. / 219., 16., 255. / 224.) };
            let (r_v, g_u, g_v, b_u) = (2. * (1. - kr), 2. * kb * (1. - kb) / kg, 2. * kr * (1. - kr) / kg, 2. * (1. - kb));
            let (luma, chroma) = nv12.split_at(stride * size.1.next_multiple_of(2));
            let mut out = Vec::new();
            for y in 0..size.1 {
                for x in 0..size.0 {
                    let l = (luma[y * stride + x] as f32 - y_offset) * y_scale;
                    let c = (y / 2) * stride + (x & !1);
                    let u = (chroma[c] as f32 - 128.) * c_scale;
                    let v = (chroma[c + 1] as f32 - 128.) * c_scale;
                    let pixel = |value: f32| value.round().clamp(0., 255.) as u8;
                    out.extend_from_slice(&[pixel(l + b_u * u), pixel(l - g_u * u - g_v * v), pixel(l + r_v * v), 255]);
                }
            }
            out
        }
        let (w, h) = (1282usize, 722usize);
        let data: Vec<u8> = (0..w * h * 3 / 2).map(|i| (i * 7 + i / w * 13 + i * i / 977) as u8).collect();
        for (dw, dh) in [(642, 362), (1920, 1080), (16, 10), (1282, 722), (2, 2)] {
            let scaled = scale_nv12(&data, w as u32, h as u32, dw as u32, dh as u32);
            assert_eq!(scaled, scale_once(&data, w as u32, h as u32, dw as u32, dh as u32), "{dw}x{dh}");
            for (matrix, full_range) in [(1, false), (6, false), (9, true)] {
                for size in [(dw, dh), (dw - 1, dh - 1)] {
                    let mut bgra = Vec::new();
                    nv12_to_bgra(&scaled, dw, size, matrix, full_range, &mut bgra);
                    // Fixed point rounds a value within 2^-16 of a half the other way.
                    let expected = convert_once(&scaled, dw, size, matrix, full_range);
                    assert_eq!(bgra.len(), expected.len());
                    let differ = bgra.iter().zip(&expected).filter(|(a, b)| a.abs_diff(**b) > 0).count();
                    assert!(bgra.iter().zip(&expected).all(|(a, b)| a.abs_diff(*b) <= 1), "{size:?}");
                    assert!(differ * 1000 <= expected.len().max(1000), "{size:?}: {differ} bytes differ");
                }
            }
        }
    }

    /// The filtered scaler keeps flat areas flat and ramps straight, and
    /// grows smoothly.
    #[test]
    fn scales_with_a_filter() {
        let flat = vec![77u8; 64 * 48];
        let mut out = vec![0u8; 40 * 30];
        Scaler::new((64, 48), (40, 30), 1).run(&flat, 0, 64, &mut out);
        assert!(out.iter().all(|&v| v == 77));
        let ramp: Vec<u8> = (0..16 * 4).map(|i| (i % 16 * 16) as u8).collect();
        let mut half = vec![0u8; 8 * 2];
        Scaler::new((16, 4), (8, 2), 1).run(&ramp, 0, 16, &mut half);
        // Away from the edges a ramp stays the ramp.
        let expected: Vec<u8> = (1..7).map(|x| (x * 32 + 8) as u8).collect();
        assert!(half[1..7].iter().zip(&expected).all(|(a, b)| a.abs_diff(*b) <= 1), "{half:?}");
        let mut grown = vec![0u8; 32 * 8];
        Scaler::new((16, 4), (32, 8), 1).run(&ramp, 0, 16, &mut grown);
        assert!(grown[..32].windows(2).all(|w| w[1] >= w[0]), "{:?}", &grown[..32]);
        // A window into a wider picture.
        let mut window = vec![0u8; 4 * 2];
        Scaler::new((4, 2), (4, 2), 1).run(&ramp, 16 + 3, 16, &mut window);
        assert_eq!(window, [48, 64, 80, 96, 48, 64, 80, 96]);
    }

    /// Four quarter turns bring a plane back; each moves corners as it should.
    #[test]
    fn turns_planes() {
        let (w, h) = (6usize, 4usize);
        let src: Vec<u8> = (0..w * h * 2).map(|i| i as u8).collect();
        let mut turned = src.clone();
        let mut size = (w, h);
        for _ in 0..4 {
            let mut next = vec![0u8; src.len()];
            turn_plane(&turned, size, 2, 1, &mut next);
            turned = next;
            size = (size.1, size.0);
        }
        assert_eq!(turned, src);
        let mut once = vec![0u8; src.len()];
        turn_plane(&src, (w, h), 2, 1, &mut once);
        // Clockwise: the bottom left comes to the top left.
        assert_eq!(&once[..2], &src[(h - 1) * w * 2..][..2]);
        turn_plane(&src, (w, h), 2, 3, &mut once);
        // Counterclockwise: the top right comes to the top left.
        assert_eq!(&once[..2], &src[(w - 1) * 2..][..2]);
        turn_plane(&src, (w, h), 2, 2, &mut once);
        assert_eq!(&once[..2], &src[src.len() - 2..]);
    }

    /// An opaque white overlay turns its area white; at half opacity it is
    /// half way; outside it nothing changes.
    #[test]
    fn draws_overlays() {
        let picture = crate::image::Picture { width: 4, height: 4, pixels: vec![255; 4 * 4 * 4] };
        let (w, h) = (8usize, 6usize);
        let fresh = || {
            let mut frame = vec![16u8; w * h];
            frame.extend(vec![128u8; w * h / 2]);
            frame
        };
        let mut frame = fresh();
        Overlay::new(&picture, 1.0, (2, 2, 4, 2)).draw(&mut frame, w, w * h);
        assert_eq!(frame[2 * w + 2], 235);
        assert_eq!(frame[3 * w + 5], 235);
        assert_eq!(frame[2 * w + 1], 16);
        assert_eq!(frame[w * h + w + 2], 128);
        let mut frame = fresh();
        Overlay::new(&picture, 0.5, (0, 0, 4, 4)).draw(&mut frame, w, w * h);
        assert!(frame[0].abs_diff(126) <= 1, "{}", frame[0]);
        let mut range = vec![0u8, 255, 0, 255];
        limit_range(&mut range, 2);
        assert_eq!(range, [16, 235, 16, 240]);
    }

    #[test]
    fn flips_and_darkens_planes() {
        // 3 x 2 samples of 2 bytes.
        let mut plane: Vec<u8> = (0..12).collect();
        flip_plane(&mut plane, (3, 2), 2, (true, false));
        assert_eq!(plane, [4, 5, 2, 3, 0, 1, 10, 11, 8, 9, 6, 7]);
        flip_plane(&mut plane, (3, 2), 2, (true, true));
        assert_eq!(plane, [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5]);
        let mut nv12 = vec![235, 16, 126, 240, 16];
        darken(&mut nv12, 3, 0.5);
        assert_eq!(nv12, [126, 16, 71, 184, 72]);
        darken(&mut nv12, 3, 0.0);
        assert_eq!(nv12, [16, 16, 16, 128, 128]);
    }

    #[test]
    fn grey_and_white_land_on_the_limited_range() {
        let source = [255u8, 255, 255, 0].repeat(16);
        let mut out = Nv12::new(4, 4);
        to_nv12(&source, (4, 4), &mut out);
        let (y, uv) = out.planes();
        assert!(y.iter().all(|&v| v == 235), "{y:?}");
        assert!(uv.iter().all(|&v| v == 128), "{uv:?}");
        let source = [0u8, 0, 0, 0].repeat(64);
        let mut out = Nv12::new(4, 2);
        to_nv12(&source, (8, 8), &mut out);
        assert!(out.planes().0.iter().all(|&v| v == 16));
    }
}
