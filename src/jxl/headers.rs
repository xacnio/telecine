//! The image header (size and metadata) and the frame header with its table
//! of contents.
//!
//! Field layouts and the default upsampling weights follow libjxl, Copyright
//! (c) the JPEG XL Project Authors, BSD-3-Clause.

use super::bits::{unpack_signed, Bits, U};
use super::entropy::{read_permutation, Code, Reader};
use super::{bad, Res};

/// Largest image taken, in pixels.
pub(crate) const MAX_PIXELS: u64 = 1 << 27;
/// Longest side taken.
pub(crate) const MAX_SIDE: u32 = 1 << 18;

fn size_u32(br: &mut Bits) -> u32 {
    br.u32([U::Bits(9, 1), U::Bits(13, 1), U::Bits(18, 1), U::Bits(30, 1)])
}

fn ratio_width(ratio: u32, height: u32) -> u32 {
    let h = height as u64;
    (match ratio {
        1 => h,
        2 => h * 12 / 10,
        3 => h * 4 / 3,
        4 => h * 3 / 2,
        5 => h * 16 / 9,
        6 => h * 5 / 4,
        _ => h * 2,
    }) as u32
}

/// Width and height of the image.
pub(crate) fn read_size(br: &mut Bits) -> (u32, u32) {
    let div8 = br.bit();
    let height = if div8 { 8 * (br.read(5) + 1) } else { size_u32(br) };
    let ratio = br.read(3);
    let width = if ratio != 0 {
        ratio_width(ratio, height)
    } else if div8 {
        8 * (br.read(5) + 1)
    } else {
        size_u32(br)
    };
    (width, height)
}

fn read_preview_size(br: &mut Bits) -> (u32, u32) {
    let div8 = br.bit();
    let d8 = [U::Val(16), U::Val(32), U::Bits(5, 1), U::Bits(9, 33)];
    let full = [U::Bits(6, 1), U::Bits(8, 65), U::Bits(10, 321), U::Bits(12, 1345)];
    let height = if div8 { 8 * br.u32(d8) } else { br.u32(full) };
    let ratio = br.read(3);
    let width = if ratio != 0 {
        ratio_width(ratio, height)
    } else if div8 {
        8 * br.u32(d8)
    } else {
        br.u32(full)
    };
    (width, height)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BitDepth {
    pub(crate) bits: u32,
    /// Exponent bits of float samples, 0 for integers.
    pub(crate) exp_bits: u32,
}

impl BitDepth {
    fn read(br: &mut Bits) -> Res<Self> {
        if br.bit() {
            let bits = br.u32([U::Val(32), U::Val(16), U::Val(24), U::Bits(6, 1)]);
            let exp_bits = br.read(4) + 1;
            let mantissa = bits.wrapping_sub(exp_bits + 1);
            if !(2..=8).contains(&exp_bits) || !(2..=23).contains(&mantissa) {
                return Err(bad("a float sample format out of range"));
            }
            Ok(BitDepth { bits, exp_bits })
        } else {
            let bits = br.u32([U::Val(8), U::Val(10), U::Val(12), U::Bits(6, 1)]);
            if bits > 31 {
                return Err(bad("more than 31 bits a sample"));
            }
            Ok(BitDepth { bits, exp_bits: 0 })
        }
    }

    /// A stored sample as a float, 0 to 1 for integers.
    #[inline]
    pub(crate) fn to_float(self, v: i32) -> f32 {
        if self.exp_bits == 0 {
            return v as f32 / ((1u64 << self.bits) - 1) as f32;
        }
        let bits = self.bits;
        let exp_bits = self.exp_bits;
        let mant_bits = bits - exp_bits - 1;
        let v = v as u32;
        let sign = (v >> (bits - 1)) & 1;
        let exp = ((v >> mant_bits) & ((1 << exp_bits) - 1)) as i32;
        let mant = v & ((1 << mant_bits) - 1);
        let bias = (1 << (exp_bits - 1)) - 1;
        let value = if exp == 0 {
            mant as f32 * 2f32.powi(1 - bias - mant_bits as i32)
        } else if exp == (1 << exp_bits) - 1 {
            if mant == 0 { f32::INFINITY } else { f32::NAN }
        } else {
            (1.0 + mant as f32 / (1u32 << mant_bits) as f32) * 2f32.powi(exp - bias)
        };
        if sign != 0 { -value } else { value }
    }
}

/// Kinds of extra channels.
pub(crate) const EC_ALPHA: u32 = 0;
pub(crate) const EC_SPOT: u32 = 2;
pub(crate) const EC_BLACK: u32 = 4;

#[derive(Clone, Debug)]
pub(crate) struct ExtraChannel {
    pub(crate) kind: u32,
    pub(crate) depth: BitDepth,
    pub(crate) dim_shift: u32,
    pub(crate) alpha_associated: bool,
    pub(crate) spot: [f32; 4],
}

impl ExtraChannel {
    fn read(br: &mut Bits) -> Res<Self> {
        let mut ec = ExtraChannel {
            kind: EC_ALPHA,
            depth: BitDepth { bits: 8, exp_bits: 0 },
            dim_shift: 0,
            alpha_associated: false,
            spot: [0.0; 4],
        };
        if br.bit() {
            return Ok(ec);
        }
        ec.kind = br.enumeration();
        if !matches!(ec.kind, 0..=6 | 15 | 16) {
            return Err(bad("an unknown extra channel kind"));
        }
        ec.depth = BitDepth::read(br)?;
        ec.dim_shift = br.u32([U::Val(0), U::Val(3), U::Val(4), U::Bits(3, 1)]);
        let name_len = br.u32([U::Val(0), U::Bits(4, 0), U::Bits(5, 16), U::Bits(10, 48)]);
        br.skip_long(name_len as u64 * 8);
        match ec.kind {
            EC_ALPHA => ec.alpha_associated = br.bit(),
            EC_SPOT => {
                for v in ec.spot.iter_mut() {
                    *v = br.f16()?;
                }
            }
            5 => {
                br.u32([U::Val(1), U::Bits(2, 0), U::Bits(4, 3), U::Bits(8, 19)]);
            }
            _ => {}
        }
        Ok(ec)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Transfer {
    /// Encoded value is linear to this power.
    Gamma(f32),
    Bt709,
    Unknown,
    Linear,
    Srgb,
    Pq,
    Dci,
    Hlg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Space {
    Rgb,
    Grey,
    Xyb,
    Unknown,
}

#[derive(Clone, Debug)]
pub(crate) struct Colour {
    pub(crate) want_icc: bool,
    pub(crate) space: Space,
    /// White point, CIE xy.
    pub(crate) white: [f32; 2],
    /// Red, green and blue primaries, CIE xy.
    pub(crate) primaries: [[f32; 2]; 3],
    pub(crate) transfer: Transfer,
}

pub(crate) const D65: [f32; 2] = [0.3127, 0.329];
#[allow(clippy::excessive_precision)]
pub(crate) const SRGB_PRIMARIES: [[f32; 2]; 3] = [[0.639998686, 0.330010138], [0.300003784, 0.600003357], [0.150002046, 0.059997204]];

impl Default for Colour {
    fn default() -> Self {
        Colour { want_icc: false, space: Space::Rgb, white: D65, primaries: SRGB_PRIMARIES, transfer: Transfer::Srgb }
    }
}

fn custom_xy(br: &mut Bits) -> [f32; 2] {
    let d = [U::Bits(19, 0), U::Bits(19, 524288), U::Bits(20, 1048576), U::Bits(21, 2097152)];
    let x = unpack_signed(br.u32(d)) as f32 / 1e6;
    let y = unpack_signed(br.u32(d)) as f32 / 1e6;
    [x, y]
}

impl Colour {
    fn read(br: &mut Bits) -> Res<Self> {
        let mut c = Colour::default();
        if br.bit() {
            return Ok(c);
        }
        c.want_icc = br.bit();
        c.space = match br.enumeration() {
            0 => Space::Rgb,
            1 => Space::Grey,
            2 => Space::Xyb,
            3 => Space::Unknown,
            _ => return Err(bad("an unknown colour space")),
        };
        if c.want_icc {
            return Ok(c);
        }
        if c.space != Space::Xyb {
            c.white = match br.enumeration() {
                1 => D65,
                2 => custom_xy(br),
                10 => [1.0 / 3.0, 1.0 / 3.0],
                11 => [0.314, 0.351],
                _ => return Err(bad("an unknown white point")),
            };
        }
        if c.space != Space::Xyb && c.space != Space::Grey {
            c.primaries = match br.enumeration() {
                1 => SRGB_PRIMARIES,
                2 => [custom_xy(br), custom_xy(br), custom_xy(br)],
                9 => [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
                11 => [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]],
                _ => return Err(bad("unknown primaries")),
            };
        }
        c.transfer = if br.bit() {
            let g = br.read(24);
            if g == 0 || g > 10_000_000 {
                return Err(bad("a gamma out of range"));
            }
            Transfer::Gamma(g as f32 / 1e7)
        } else {
            match br.enumeration() {
                1 => Transfer::Bt709,
                2 => Transfer::Unknown,
                8 => Transfer::Linear,
                13 => Transfer::Srgb,
                16 => Transfer::Pq,
                17 => Transfer::Dci,
                18 => Transfer::Hlg,
                _ => return Err(bad("an unknown transfer function")),
            }
        };
        if br.enumeration() > 3 {
            return Err(bad("an unknown rendering intent"));
        }
        Ok(c)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Animation {
    pub(crate) tps_num: u32,
    pub(crate) tps_den: u32,
    pub(crate) loops: u32,
    pub(crate) timecodes: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Opsin {
    pub(crate) inverse: [[f32; 3]; 3],
    pub(crate) bias: [f32; 3],
    pub(crate) quant_bias: [f32; 3],
    pub(crate) quant_bias_numerator: f32,
}

#[allow(clippy::excessive_precision)]
impl Default for Opsin {
    fn default() -> Self {
        Opsin {
            inverse: [
                [11.031566901960783, -9.866943921568629, -0.16462299647058826],
                [-3.254147380392157, 4.418770392156863, -0.16462299647058826],
                [-3.6588512862745097, 2.7129230470588235, 1.9459282392156863],
            ],
            bias: [-0.0037930732552754493; 3],
            quant_bias: [1.0 - 0.05465007330715401, 1.0 - 0.07005449891748593, 1.0 - 0.049935103337343655],
            quant_bias_numerator: 0.145,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ImageHeader {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) orientation: u32,
    pub(crate) preview: Option<(u32, u32)>,
    pub(crate) animation: Option<Animation>,
    pub(crate) depth: BitDepth,
    pub(crate) ec: Vec<ExtraChannel>,
    pub(crate) xyb: bool,
    pub(crate) colour: Colour,
    pub(crate) intensity_target: f32,
    pub(crate) opsin: Opsin,
    pub(crate) up2: [f32; 15],
    pub(crate) up4: [f32; 55],
    pub(crate) up8: [f32; 210],
}

impl ImageHeader {
    /// Reads the signature, the size and the metadata.
    pub(crate) fn read(br: &mut Bits) -> Res<Self> {
        if br.read(16) != 0x0aff {
            return Err(bad("no JPEG XL signature"));
        }
        let (width, height) = read_size(br);
        let mut h = ImageHeader {
            width,
            height,
            orientation: 1,
            preview: None,
            animation: None,
            depth: BitDepth { bits: 8, exp_bits: 0 },
            ec: Vec::new(),
            xyb: true,
            colour: Colour::default(),
            intensity_target: 255.0,
            opsin: Opsin::default(),
            up2: UP2,
            up4: UP4,
            up8: UP8,
        };
        let all_default = br.bit();
        if !all_default {
            let extra_fields = br.bit();
            if extra_fields {
                h.orientation = br.read(3) + 1;
                if br.bit() {
                    read_size(br);
                }
                if br.bit() {
                    h.preview = Some(read_preview_size(br));
                }
                if br.bit() {
                    let tps_num = br.u32([U::Val(100), U::Val(1000), U::Bits(10, 1), U::Bits(30, 1)]);
                    let tps_den = br.u32([U::Val(1), U::Val(1001), U::Bits(8, 1), U::Bits(10, 1)]);
                    let loops = br.u32([U::Val(0), U::Bits(3, 0), U::Bits(16, 0), U::Bits(32, 0)]);
                    let timecodes = br.bit();
                    h.animation = Some(Animation { tps_num, tps_den, loops, timecodes });
                }
            }
            h.depth = BitDepth::read(br)?;
            let _modular_16bit = br.bit();
            let num_extra = br.u32([U::Val(0), U::Val(1), U::Bits(4, 2), U::Bits(12, 1)]);
            if num_extra > 256 {
                return Err(bad("too many extra channels"));
            }
            for _ in 0..num_extra {
                h.ec.push(ExtraChannel::read(br)?);
                br.check()?;
            }
            h.xyb = br.bit();
            h.colour = Colour::read(br)?;
            if extra_fields && !br.bit() {
                h.intensity_target = br.f16()?;
                let _min_nits = br.f16()?;
                let _relative = br.bit();
                let _linear_below = br.f16()?;
                if h.intensity_target <= 0.0 {
                    return Err(bad("a non-positive intensity target"));
                }
            }
            br.extensions()?;
        }
        let default_m = br.bit();
        if !default_m {
            if h.xyb && !br.bit() {
                for row in h.opsin.inverse.iter_mut() {
                    for v in row.iter_mut() {
                        *v = br.f16()?;
                    }
                }
                for v in h.opsin.bias.iter_mut() {
                    *v = br.f16()?;
                }
                for v in h.opsin.quant_bias.iter_mut() {
                    *v = br.f16()?;
                }
                h.opsin.quant_bias_numerator = br.f16()?;
            }
            let cw_mask = br.read(3);
            if cw_mask & 1 != 0 {
                for v in h.up2.iter_mut() {
                    *v = br.f16()?;
                }
            }
            if cw_mask & 2 != 0 {
                for v in h.up4.iter_mut() {
                    *v = br.f16()?;
                }
            }
            if cw_mask & 4 != 0 {
                for v in h.up8.iter_mut() {
                    *v = br.f16()?;
                }
            }
        }
        br.check()?;
        if width == 0 || height == 0 || width > MAX_SIDE || height > MAX_SIDE {
            return Err(bad("a size out of range"));
        }
        if width as u64 * height as u64 > MAX_PIXELS {
            return Err(crate::error::Error::Unsupported("a JPEG XL image too large to decode".into()));
        }
        Ok(h)
    }

    pub(crate) fn grey(&self) -> bool {
        self.colour.space == Space::Grey
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameType {
    Regular,
    Lf,
    Reference,
    SkipProgressive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Blend {
    Replace,
    Add,
    Above,
    MulAdd,
    Mul,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct BlendInfo {
    pub(crate) mode: Blend,
    pub(crate) alpha: u32,
    pub(crate) clamp: bool,
    pub(crate) source: u32,
}

impl BlendInfo {
    fn read(br: &mut Bits, num_ec: usize, partial: bool) -> Res<Self> {
        let mode = match br.u32([U::Val(0), U::Val(1), U::Val(2), U::Bits(2, 3)]) {
            0 => Blend::Replace,
            1 => Blend::Add,
            2 => Blend::Above,
            3 => Blend::MulAdd,
            4 => Blend::Mul,
            _ => return Err(bad("an unknown blend mode")),
        };
        let uses_alpha = num_ec > 0 && matches!(mode, Blend::Above | Blend::MulAdd);
        let alpha = if uses_alpha { br.u32([U::Val(0), U::Val(1), U::Val(2), U::Bits(3, 3)]) } else { 0 };
        if uses_alpha && alpha as usize >= num_ec {
            return Err(bad("a blend alpha channel out of range"));
        }
        let clamp = if uses_alpha || mode == Blend::Mul { br.bit() } else { false };
        let source = if mode != Blend::Replace || partial { br.read(2) } else { 0 };
        Ok(BlendInfo { mode, alpha, clamp, source })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Passes {
    pub(crate) num: u32,
    pub(crate) shift: Vec<u32>,
    pub(crate) downsample: Vec<u32>,
    pub(crate) last_pass: Vec<u32>,
}

impl Passes {
    /// Which channel shifts pass `pass` of a modular image holds.
    pub(crate) fn shift_bracket(&self, pass: u32) -> (i32, i32) {
        let (mut min, mut max) = (3, 2);
        let mut i = 0;
        loop {
            for (j, &lp) in self.last_pass.iter().enumerate() {
                if i == lp {
                    min = match self.downsample[j] {
                        8 => 3,
                        4 => 2,
                        2 => 1,
                        _ => 0,
                    };
                }
            }
            if i == self.num - 1 {
                min = 0;
            }
            if i == pass {
                return (min, max);
            }
            max = min - 1;
            i += 1;
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Gabor {
    pub(crate) weights: [[f32; 2]; 3],
}

#[derive(Clone, Debug)]
pub(crate) struct Epf {
    pub(crate) iters: u32,
    pub(crate) sharp_lut: [f32; 8],
    pub(crate) channel_scale: [f32; 3],
    pub(crate) quant_mul: f32,
    pub(crate) pass0_sigma_scale: f32,
    pub(crate) pass2_sigma_scale: f32,
    pub(crate) border_sad_mul: f32,
    pub(crate) sigma_for_modular: f32,
}

pub(crate) const FLAG_NOISE: u64 = 1;
pub(crate) const FLAG_PATCHES: u64 = 2;
pub(crate) const FLAG_SPLINES: u64 = 0x10;
pub(crate) const FLAG_USE_LF_FRAME: u64 = 0x20;
pub(crate) const FLAG_SKIP_ADAPTIVE_LF_SMOOTHING: u64 = 0x80;

#[derive(Clone, Debug)]
pub(crate) struct FrameHeader {
    pub(crate) frame_type: FrameType,
    pub(crate) modular: bool,
    pub(crate) flags: u64,
    pub(crate) ycbcr: bool,
    pub(crate) jpeg_upsampling: [u32; 3],
    pub(crate) upsampling: u32,
    pub(crate) ec_upsampling: Vec<u32>,
    pub(crate) group_size_shift: u32,
    pub(crate) x_qm_scale: u32,
    pub(crate) b_qm_scale: u32,
    pub(crate) passes: Passes,
    pub(crate) lf_level: u32,
    pub(crate) x0: i32,
    pub(crate) y0: i32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) blend: BlendInfo,
    pub(crate) ec_blend: Vec<BlendInfo>,
    pub(crate) duration: u32,
    pub(crate) is_last: bool,
    pub(crate) save_as_reference: u32,
    pub(crate) save_before_ct: bool,
    pub(crate) gabor: Option<Gabor>,
    pub(crate) epf: Option<Epf>,
    /// Colour channels coded: 1 for grey modular images, else 3.
    pub(crate) colour_channels: usize,
}

impl FrameHeader {
    pub(crate) fn read(br: &mut Bits, img: &ImageHeader, size: (u32, u32)) -> Res<Self> {
        let num_ec = img.ec.len();
        let all_default = br.bit();
        let mut f = FrameHeader {
            frame_type: FrameType::Regular,
            modular: false,
            flags: 0,
            ycbcr: false,
            jpeg_upsampling: [0; 3],
            upsampling: 1,
            ec_upsampling: img.ec.iter().map(|e| 1 << e.dim_shift).collect(),
            group_size_shift: 1,
            x_qm_scale: if img.xyb { 3 } else { 2 },
            b_qm_scale: 2,
            passes: Passes { num: 1, shift: vec![0], downsample: Vec::new(), last_pass: Vec::new() },
            lf_level: 0,
            x0: 0,
            y0: 0,
            width: size.0,
            height: size.1,
            blend: BlendInfo { mode: Blend::Replace, alpha: 0, clamp: false, source: 0 },
            ec_blend: vec![BlendInfo { mode: Blend::Replace, alpha: 0, clamp: false, source: 0 }; num_ec],
            duration: 0,
            is_last: true,
            save_as_reference: 0,
            save_before_ct: false,
            gabor: Some(Gabor { weights: [[0.115169525, 0.061248592]; 3] }),
            epf: Some(Epf::default()),
            colour_channels: 3,
        };
        if !all_default {
            f.frame_type = match br.read(2) {
                0 => FrameType::Regular,
                1 => FrameType::Lf,
                2 => FrameType::Reference,
                _ => FrameType::SkipProgressive,
            };
            f.modular = br.bit();
            f.flags = br.u64();
            if !img.xyb {
                f.ycbcr = br.bit();
            }
            let use_lf_frame = f.flags & FLAG_USE_LF_FRAME != 0;
            if f.ycbcr && !use_lf_frame {
                for v in f.jpeg_upsampling.iter_mut() {
                    *v = br.read(2);
                }
            }
            if !use_lf_frame {
                f.upsampling = br.u32([U::Val(1), U::Val(2), U::Val(4), U::Val(8)]);
                for (i, e) in img.ec.iter().enumerate() {
                    let up = br.u32([U::Val(1), U::Val(2), U::Val(4), U::Val(8)]) << e.dim_shift;
                    if up < f.upsampling || up > 8 {
                        return Err(bad("extra channel upsampling out of range"));
                    }
                    f.ec_upsampling[i] = up;
                }
            }
            if f.modular {
                f.group_size_shift = br.read(2);
            }
            if !f.modular && img.xyb {
                f.x_qm_scale = br.read(3);
                f.b_qm_scale = br.read(3);
            } else {
                f.x_qm_scale = 2;
                f.b_qm_scale = 2;
            }
            if f.frame_type != FrameType::Reference {
                f.passes = Passes::read(br)?;
            }
            if f.frame_type == FrameType::Lf {
                f.lf_level = br.u32([U::Val(1), U::Val(2), U::Val(3), U::Val(4)]);
            }
            let mut partial = false;
            let normal = matches!(f.frame_type, FrameType::Regular | FrameType::SkipProgressive);
            if f.frame_type != FrameType::Lf && br.bit() {
                let d = [U::Bits(8, 0), U::Bits(11, 256), U::Bits(14, 2304), U::Bits(30, 18688)];
                if normal {
                    f.x0 = unpack_signed(br.u32(d));
                    f.y0 = unpack_signed(br.u32(d));
                }
                f.width = br.u32(d);
                f.height = br.u32(d);
                if f.width == 0 || f.height == 0 || f.width > MAX_SIDE || f.height > MAX_SIDE {
                    return Err(bad("a frame size out of range"));
                }
                if normal {
                    partial = f.x0 > 0
                        || f.y0 > 0
                        || (f.width as i64 + f.x0 as i64) < size.0 as i64
                        || (f.height as i64 + f.y0 as i64) < size.1 as i64;
                }
            }
            if normal {
                f.blend = BlendInfo::read(br, num_ec, partial)?;
                for b in f.ec_blend.iter_mut() {
                    *b = BlendInfo::read(br, num_ec, partial)?;
                }
                if let Some(anim) = img.animation {
                    f.duration = br.u32([U::Val(0), U::Val(1), U::Bits(8, 0), U::Bits(32, 0)]);
                    if anim.timecodes {
                        br.read(32);
                    }
                }
                f.is_last = br.bit();
            } else {
                f.is_last = false;
            }
            if f.frame_type != FrameType::Lf && !f.is_last {
                f.save_as_reference = br.read(2);
            }
            let can_reference = !f.is_last
                && f.frame_type != FrameType::Lf
                && (f.duration == 0 || f.save_as_reference != 0);
            if f.frame_type != FrameType::Lf {
                if (can_reference && f.blend.mode == Blend::Replace && !partial && normal)
                    || f.frame_type == FrameType::Reference
                {
                    f.save_before_ct = br.bit();
                }
            } else {
                f.save_before_ct = true;
            }
            let name_len = br.u32([U::Val(0), U::Bits(4, 0), U::Bits(5, 16), U::Bits(10, 48)]);
            br.skip_long(name_len as u64 * 8);
            // Restoration filters.
            if !br.bit() {
                if br.bit() {
                    let mut weights = [[0.115169525, 0.061248592]; 3];
                    if br.bit() {
                        for w in weights.iter_mut() {
                            w[0] = br.f16()?;
                            w[1] = br.f16()?;
                            if (1.0 + 4.0 * (w[0] + w[1])).abs() < f32::EPSILON {
                                return Err(bad("Gabor weights that sum to zero"));
                            }
                        }
                    }
                    f.gabor = Some(Gabor { weights });
                } else {
                    f.gabor = None;
                }
                f.epf = Epf::read(br, f.modular)?;
                br.extensions()?;
            }
            br.extensions()?;
        }
        f.colour_channels = if f.modular && !f.ycbcr && !img.xyb && img.grey() { 1 } else { 3 };
        br.check()?;
        Ok(f)
    }

    /// Width before upsampling and LF level division.
    pub(crate) fn sample_width(&self) -> u32 {
        let w = self.width.div_ceil(self.upsampling);
        if self.lf_level > 0 { w.div_ceil(1 << (3 * self.lf_level)) } else { w }
    }

    pub(crate) fn sample_height(&self) -> u32 {
        let h = self.height.div_ceil(self.upsampling);
        if self.lf_level > 0 { h.div_ceil(1 << (3 * self.lf_level)) } else { h }
    }

    pub(crate) fn group_dim(&self) -> u32 {
        128 << self.group_size_shift
    }

    pub(crate) fn groups_x(&self) -> u32 {
        self.sample_width().div_ceil(self.group_dim())
    }

    pub(crate) fn groups_y(&self) -> u32 {
        self.sample_height().div_ceil(self.group_dim())
    }

    pub(crate) fn lf_groups_x(&self) -> u32 {
        self.sample_width().div_ceil(self.group_dim() * 8)
    }

    pub(crate) fn lf_groups_y(&self) -> u32 {
        self.sample_height().div_ceil(self.group_dim() * 8)
    }

    pub(crate) fn num_groups(&self) -> u32 {
        self.groups_x() * self.groups_y()
    }

    pub(crate) fn num_lf_groups(&self) -> u32 {
        self.lf_groups_x() * self.lf_groups_y()
    }

    pub(crate) fn has(&self, flag: u64) -> bool {
        self.flags & flag != 0
    }

    /// Shifts of the three colour channels for chroma subsampling.
    pub(crate) fn chroma_shifts(&self) -> [(u32, u32); 3] {
        let ju = self.jpeg_upsampling;
        let hs = ju.iter().any(|&v| v == 1 || v == 2) as u32;
        let vs = ju.iter().any(|&v| v == 1 || v == 3) as u32;
        ju.map(|v| match v {
            0 => (hs, vs),
            1 => (0, 0),
            2 => (0, vs),
            _ => (hs, 0),
        })
    }

    pub(crate) fn is_normal(&self) -> bool {
        matches!(self.frame_type, FrameType::Regular | FrameType::SkipProgressive)
    }

    /// Whether a later frame may use this one.
    pub(crate) fn can_reference(&self) -> bool {
        !self.is_last && self.frame_type != FrameType::Lf && (self.duration == 0 || self.save_as_reference != 0)
    }
}

impl Passes {
    fn read(br: &mut Bits) -> Res<Self> {
        let num = br.u32([U::Val(1), U::Val(2), U::Val(3), U::Bits(3, 4)]);
        let mut p = Passes { num, shift: vec![0; num as usize], downsample: Vec::new(), last_pass: Vec::new() };
        if num != 1 {
            let num_ds = br.u32([U::Val(0), U::Val(1), U::Val(2), U::Bits(1, 3)]);
            if num_ds >= num {
                return Err(bad("more downsampling steps than passes"));
            }
            for s in p.shift.iter_mut().take(num as usize - 1) {
                *s = br.read(2);
            }
            for i in 0..num_ds as usize {
                p.downsample.push(br.u32([U::Val(1), U::Val(2), U::Val(4), U::Val(8)]));
                if i > 0 && p.downsample[i] >= p.downsample[i - 1] {
                    return Err(bad("downsampling steps that do not decrease"));
                }
            }
            for i in 0..num_ds as usize {
                p.last_pass.push(br.u32([U::Val(0), U::Val(1), U::Val(2), U::Bits(3, 0)]));
                if (i > 0 && p.last_pass[i] <= p.last_pass[i - 1]) || p.last_pass[i] >= num {
                    return Err(bad("pass numbers out of order"));
                }
            }
        }
        Ok(p)
    }
}

impl Default for Epf {
    fn default() -> Self {
        Epf {
            iters: 2,
            sharp_lut: [0.0, 1.0 / 7.0, 2.0 / 7.0, 3.0 / 7.0, 4.0 / 7.0, 5.0 / 7.0, 6.0 / 7.0, 1.0],
            channel_scale: [40.0, 5.0, 3.5],
            quant_mul: 0.46,
            pass0_sigma_scale: 0.9,
            pass2_sigma_scale: 6.5,
            border_sad_mul: 2.0 / 3.0,
            sigma_for_modular: 1.0,
        }
    }
}

impl Epf {
    fn read(br: &mut Bits, modular: bool) -> Res<Option<Self>> {
        let iters = br.read(2);
        if iters == 0 {
            return Ok(None);
        }
        let mut e = Epf { iters, ..Epf::default() };
        if !modular && br.bit() {
            for v in e.sharp_lut.iter_mut() {
                *v = br.f16()?;
            }
        }
        if br.bit() {
            for v in e.channel_scale.iter_mut() {
                *v = br.f16()?;
            }
            br.read(32);
        }
        if br.bit() {
            if !modular {
                e.quant_mul = br.f16()?;
            }
            e.pass0_sigma_scale = br.f16()?;
            e.pass2_sigma_scale = br.f16()?;
            e.border_sad_mul = br.f16()?;
        }
        if modular {
            e.sigma_for_modular = br.f16()?;
            if e.sigma_for_modular < 1e-8 {
                return Err(bad("a modular EPF sigma too small"));
            }
        }
        Ok(Some(e))
    }
}

/// Where each section of a frame starts and how long it is, in the order
/// LF global, LF groups, HF global, then pass groups pass by pass.
pub(crate) struct Toc {
    /// Byte range of each section, relative to the end of the TOC.
    pub(crate) sections: Vec<(usize, usize)>,
    pub(crate) total: usize,
}

impl Toc {
    pub(crate) fn read(br: &mut Bits, f: &FrameHeader) -> Res<Self> {
        let num_groups = f.num_groups() as u64;
        let num_passes = f.passes.num as u64;
        let count = if num_groups == 1 && num_passes == 1 {
            1
        } else {
            1 + f.num_lf_groups() as u64 + 1 + num_groups * num_passes
        };
        if count > 1 << 22 {
            return Err(bad("too many sections"));
        }
        let count = count as u32;
        let permutation = if br.bit() {
            let code = Code::read(br, 8)?;
            let mut r = Reader::new(&code, br);
            let p = read_permutation(br, &mut r, count, 0)?;
            r.finish()?;
            Some(p)
        } else {
            None
        };
        br.align();
        let mut sizes = Vec::with_capacity(count as usize);
        for _ in 0..count {
            sizes.push(br.u32([U::Bits(10, 0), U::Bits(14, 1024), U::Bits(22, 17408), U::Bits(30, 4211712)]) as usize);
            if br.overrun() {
                return Err(bad("the data ends early"));
            }
        }
        br.align();
        br.check()?;
        let mut offsets = Vec::with_capacity(sizes.len());
        let mut at = 0usize;
        for &s in &sizes {
            offsets.push(at);
            at = at.checked_add(s).ok_or_else(|| bad("sections too long"))?;
        }
        // Sizes are in stream order; section i is stored at place p[i].
        let sections = match permutation {
            Some(p) => p.iter().map(|&i| (offsets[i as usize], sizes[i as usize])).collect(),
            None => offsets.into_iter().zip(sizes).collect(),
        };
        Ok(Toc { sections, total: at })
    }
}

#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
const UP2: [f32; 15] = [
    -0.01716200, -0.03452303, -0.04022174, -0.02921014, -0.00624645,
    0.14111091, 0.28896755, 0.00278718, -0.01610267, 0.56661550,
    0.03777607, -0.01986694, -0.03144731, -0.01185068, -0.00213539,
];
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
const UP4: [f32; 55] = [
    -0.02419067, -0.03491987, -0.03693351, -0.03094285, -0.00529785,
    -0.01663432, -0.03556863, -0.03888905, -0.03516850, -0.00989469,
    0.23651958, 0.33392945, -0.01073543, -0.01313181, -0.03556694,
    0.13048175, 0.40103025, 0.03951150, -0.02077584, 0.46914198,
    -0.00209270, -0.01484589, -0.04064806, 0.18942530, 0.56279892,
    0.06674400, -0.02335494, -0.03551682, -0.00754830, -0.02267919,
    -0.02363578, 0.00315804, -0.03399098, -0.01359519, -0.00091653,
    -0.00335467, -0.01163294, -0.01610294, -0.00974088, -0.00191622,
    -0.01095446, -0.03198464, -0.04455121, -0.02799790, -0.00645912,
    0.06390599, 0.22963888, 0.00630981, -0.01897349, 0.67537268,
    0.08483369, -0.02534994, -0.02205197, -0.01667999, -0.00384443,
];
#[rustfmt::skip]
#[allow(clippy::excessive_precision)]
const UP8: [f32; 210] = [
    -0.02928613, -0.03706353, -0.03783812, -0.03324558, -0.00447632,
    -0.02519406, -0.03752601, -0.03901508, -0.03663285, -0.00646649,
    -0.02066407, -0.03838633, -0.04002101, -0.03900035, -0.00901973,
    -0.01626393, -0.03954148, -0.04046620, -0.03979621, -0.01224485,
    0.29895328, 0.35757708, -0.02447552, -0.01081748, -0.04314594,
    0.23903219, 0.41119301, -0.00573046, -0.01450239, -0.04246845,
    0.17567618, 0.45220643, 0.02287757, -0.01936783, -0.03583255,
    0.11572472, 0.47416733, 0.06284440, -0.02685066, 0.42720050,
    -0.02248939, -0.01155273, -0.04562755, 0.28689496, 0.49093869,
    -0.00007891, -0.01545926, -0.04562659, 0.21238920, 0.53980934,
    0.03369474, -0.02070211, -0.03866988, 0.14229550, 0.56593398,
    0.08045181, -0.02888298, -0.03680918, -0.00542229, -0.02920477,
    -0.02788574, -0.02118180, -0.03942402, -0.00775547, -0.02433614,
    -0.03193943, -0.02030828, -0.04044014, -0.01074016, -0.01930822,
    -0.03620399, -0.01974125, -0.03919545, -0.01456093, -0.00045072,
    -0.00360110, -0.01020207, -0.01231907, -0.00638988, -0.00071592,
    -0.00279122, -0.00957115, -0.01288327, -0.00730937, -0.00107783,
    -0.00210156, -0.00890705, -0.01317668, -0.00813895, -0.00153491,
    -0.02128481, -0.04173044, -0.04831487, -0.03293190, -0.00525260,
    -0.01720322, -0.04052736, -0.05045706, -0.03607317, -0.00738030,
    -0.01341764, -0.03965629, -0.05151616, -0.03814886, -0.01005819,
    0.18968273, 0.33063684, -0.01300105, -0.01372950, -0.04017465,
    0.13727832, 0.36402234, 0.01027890, -0.01832107, -0.03365072,
    0.08734506, 0.38194295, 0.04338228, -0.02525993, 0.56408126,
    0.00458352, -0.01648227, -0.04887868, 0.24585519, 0.62026135,
    0.04314807, -0.02213737, -0.04158014, 0.16637289, 0.65027023,
    0.09621636, -0.03101388, -0.04082742, -0.00904519, -0.02790922,
    -0.02117818, 0.00798662, -0.03995711, -0.01243427, -0.02231705,
    -0.02946266, 0.00992055, -0.03600283, -0.01684920, -0.00111684,
    -0.00411204, -0.01297130, -0.01723725, -0.01022545, -0.00165306,
    -0.00313110, -0.01218016, -0.01763266, -0.01125620, -0.00231663,
    -0.01374149, -0.03797620, -0.05142937, -0.03117307, -0.00581914,
    -0.01064003, -0.03608089, -0.05272168, -0.03375670, -0.00795586,
    0.09628104, 0.27129991, -0.00353779, -0.01734151, -0.03153981,
    0.05686230, 0.28500998, 0.02230594, -0.02374955, 0.68214326,
    0.05018048, -0.02320852, -0.04383616, 0.18459474, 0.71517975,
    0.10805613, -0.03263677, -0.03637639, -0.01394373, -0.02511203,
    -0.01728636, 0.05407331, -0.02867568, -0.01893131, -0.00240854,
    -0.00446511, -0.01636187, -0.02377053, -0.01522848, -0.00333334,
    -0.00819975, -0.02964169, -0.04499287, -0.02745350, -0.00612408,
    0.02727416, 0.19446600, 0.00159832, -0.02232473, 0.74982506,
    0.11452620, -0.03348048, -0.01605681, -0.02070339, -0.00458223,
];
