//! BGRA to Y'CbCr 4:2:0 (BT.601, limited range), padded to whole macroblocks.

/// Three planes covering `mbw` x `mbh` macroblocks.
#[derive(Clone)]
pub struct Planes {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub mbw: usize,
    pub mbh: usize,
}

impl Planes {
    pub fn new(mbw: usize, mbh: usize) -> Self {
        Self { y: vec![0; mbw * mbh * 256], u: vec![0; mbw * mbh * 64], v: vec![0; mbw * mbh * 64], mbw, mbh }
    }

    pub fn y_stride(&self) -> usize {
        self.mbw * 16
    }

    pub fn uv_stride(&self) -> usize {
        self.mbw * 8
    }
}

// Weights in 1/65536, scaled for 219 luma and 224 chroma steps.
const YR: i32 = 16829;
const YG: i32 = 33039;
const YB: i32 = 6416;
const UR: i32 = -9714;
const UG: i32 = -19070;
const UB: i32 = 28784;
const VR: i32 = 28784;
const VG: i32 = -24103;
const VB: i32 = -4681;

/// Converts `width` x `height` BGRA pixels, repeating edge pixels into the padding.
pub fn from_bgra(width: usize, height: usize, bgra: &[u8]) -> Planes {
    let mbw = width.div_ceil(16);
    let mbh = height.div_ceil(16);
    let mut p = Planes::new(mbw, mbh);
    let ys = p.y_stride();
    for y in 0..height {
        let src = &bgra[y * width * 4..(y + 1) * width * 4];
        let row = &mut p.y[y * ys..(y + 1) * ys];
        for (x, px) in src.as_chunks::<4>().0.iter().enumerate() {
            let (b, g, r) = (px[0] as i32, px[1] as i32, px[2] as i32);
            row[x] = ((YR * r + YG * g + YB * b + (16 << 16) + (1 << 15)) >> 16) as u8;
        }
        let last = row[width - 1];
        row[width..].fill(last);
    }
    for y in height..mbh * 16 {
        p.y.copy_within((height - 1) * ys..height * ys, y * ys);
    }

    let cw = width.div_ceil(2);
    let ch = height.div_ceil(2);
    let cs = p.uv_stride();
    for cy in 0..ch {
        let y0 = 2 * cy;
        let y1 = (y0 + 1).min(height - 1);
        for cx in 0..cw {
            let x0 = 2 * cx;
            let x1 = (x0 + 1).min(width - 1);
            let (mut sb, mut sg, mut sr) = (0i32, 0i32, 0i32);
            for (x, y) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
                let o = (y * width + x) * 4;
                sb += bgra[o] as i32;
                sg += bgra[o + 1] as i32;
                sr += bgra[o + 2] as i32;
            }
            // Sums of four pixels: two more bits of scale.
            let u = (UR * sr + UG * sg + UB * sb + (128 << 18) + (1 << 17)) >> 18;
            let v = (VR * sr + VG * sg + VB * sb + (128 << 18) + (1 << 17)) >> 18;
            p.u[cy * cs + cx] = u.clamp(0, 255) as u8;
            p.v[cy * cs + cx] = v.clamp(0, 255) as u8;
        }
        for plane in [&mut p.u, &mut p.v] {
            let last = plane[cy * cs + cw - 1];
            plane[cy * cs + cw..(cy + 1) * cs].fill(last);
        }
    }
    for y in ch..mbh * 8 {
        p.u.copy_within((ch - 1) * cs..ch * cs, y * cs);
        p.v.copy_within((ch - 1) * cs..ch * cs, y * cs);
    }
    p
}

/// Replaces the color of fully transparent pixels, which no one sees, with values that cost
/// few bits: macroblocks with no visible pixel turn flat, continuing their neighbours, and
/// hidden pixels elsewhere take the mean of the visible ones around them.
pub fn flatten_transparent(p: &mut Planes, width: usize, height: usize, bgra: &[u8]) {
    let hidden = |x: usize, y: usize| bgra[(y.min(height - 1) * width + x.min(width - 1)) * 4 + 3] == 0;
    let ys = p.y_stride();
    let cs = p.uv_stride();
    for my in 0..p.mbh {
        for mx in 0..p.mbw {
            let (x0, y0) = (mx * 16, my * 16);
            let (xe, ye) = ((x0 + 16).min(width), (y0 + 16).min(height));
            let mut n_hidden = 0;
            for y in y0..ye {
                for x in x0..xe {
                    n_hidden += hidden(x, y) as usize;
                }
            }
            if n_hidden == 0 {
                continue;
            }
            let all = n_hidden == (xe - x0) * (ye - y0);
            for (plane, n, stride) in [(0, 16, ys), (1, 8, cs), (2, 8, cs)] {
                let buf = match plane {
                    0 => &mut p.y,
                    1 => &mut p.u,
                    _ => &mut p.v,
                };
                let scale = 16 / n;
                let (bx, by) = (mx * n, my * n);
                // A sample is hidden when every pixel it covers is.
                let sample_hidden = |sx: usize, sy: usize| {
                    (0..scale).all(|dy| (0..scale).all(|dx| hidden(x0 + sx * scale + dx, y0 + sy * scale + dy)))
                };
                let fill = if all {
                    let mut sum = 0u32;
                    let mut cnt = 0u32;
                    if my > 0 {
                        for i in 0..n {
                            sum += buf[(by - 1) * stride + bx + i] as u32;
                        }
                        cnt += n as u32;
                    }
                    if mx > 0 {
                        for i in 0..n {
                            sum += buf[(by + i) * stride + bx - 1] as u32;
                        }
                        cnt += n as u32;
                    }
                    if cnt == 0 {
                        for i in 0..n {
                            for j in 0..n {
                                sum += buf[(by + i) * stride + bx + j] as u32;
                            }
                        }
                        cnt = (n * n) as u32;
                    }
                    ((sum + cnt / 2) / cnt) as u8
                } else {
                    let (mut sum, mut cnt) = (0u32, 0u32);
                    for sy in 0..n {
                        for sx in 0..n {
                            if !sample_hidden(sx, sy) {
                                sum += buf[(by + sy) * stride + bx + sx] as u32;
                                cnt += 1;
                            }
                        }
                    }
                    if cnt == 0 {
                        continue;
                    }
                    ((sum + cnt / 2) / cnt) as u8
                };
                for sy in 0..n {
                    for sx in 0..n {
                        if all || sample_hidden(sx, sy) {
                            buf[(by + sy) * stride + bx + sx] = fill;
                        }
                    }
                }
            }
        }
    }
}

/// The visible `width` x `height` of decoded planes as BGRA, chroma
/// upsampled bilinearly (each output pixel weighs its nearest chroma sample
/// 9, the next across and down 3 each, the diagonal 1), alpha opaque unless
/// given.
pub fn to_bgra(p: &Planes, width: usize, height: usize, alpha: Option<&[u8]>) -> Vec<u8> {
    let (ys, cs) = (p.y_stride(), p.uv_stride());
    let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
    // The chroma sample nearest a pixel, and the next one away from it.
    let near_far = |i: usize, n: usize| {
        let near = i / 2;
        let far = if i % 2 == 1 { (near + 1).min(n - 1) } else { near.saturating_sub(1) };
        (near, far)
    };
    let mut out = vec![0u8; width * height * 4];
    for y in 0..height {
        let (cy, fy) = near_far(y, ch);
        for x in 0..width {
            let (cx, fx) = near_far(x, cw);
            let sample = |plane: &[u8]| {
                let at = |xx: usize, yy: usize| plane[yy * cs + xx] as i32;
                9 * at(cx, cy) + 3 * at(fx, cy) + 3 * at(cx, fy) + at(fx, fy)
            };
            // BT.601 limited range, in 1/256 with the chroma still in 1/16.
            let c = 298 * (p.y[y * ys + x] as i32 - 16);
            let (d, e) = (sample(&p.u) - 16 * 128, sample(&p.v) - 16 * 128);
            let r = (c * 16 + 409 * e + 2048) >> 12;
            let g = (c * 16 - 100 * d - 208 * e + 2048) >> 12;
            let b = (c * 16 + 516 * d + 2048) >> 12;
            let o = (y * width + x) * 4;
            out[o] = b.clamp(0, 255) as u8;
            out[o + 1] = g.clamp(0, 255) as u8;
            out[o + 2] = r.clamp(0, 255) as u8;
            out[o + 3] = alpha.map_or(255, |a| a[y * width + x]);
        }
    }
    out
}
