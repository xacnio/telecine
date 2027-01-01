use super::*;

/// Files written by Windows' encoder, with a hash of the samples Windows
/// decodes from them.
const FILES: [(&str, &[u8], u64); 5] = [
    ("bgr-420-tiles", include_bytes!("testdata/bgr-420-tiles.jxr"), 0xfc34_c3c2_652d_40ab),
    ("hdr-half", include_bytes!("testdata/hdr-half.jxr"), 0xa886_053b_7346_c42d),
    ("bgra-interleaved", include_bytes!("testdata/bgra-interleaved.jxr"), 0xa2f0_2f5c_ba46_923f),
    ("565-lossless", include_bytes!("testdata/565-lossless.jxr"), 0x73ce_713c_6a65_ffa3),
    ("gray-discard", include_bytes!("testdata/gray-discard.jxr"), 0xbf1a_18d5_73d3_85d5),
];

#[test]
fn decodes_like_windows() {
    for (name, data, hash) in FILES {
        let (raw, _) = decode_raw(data).unwrap();
        assert_eq!(fnv(&raw.data), hash, "{name}");
    }
}

#[test]
fn tone_maps_hdr() {
    let data = FILES[1].1;
    let (raw, _) = decode_raw(data).unwrap();
    let peak = (0..raw.width * raw.height * 4).filter(|i| i % 4 != 3).map(|i| light(&raw, i)).fold(0f32, f32::max);
    assert!(peak > 4.0, "{peak}");
    // The brightest light rolls off just short of white instead of clipping.
    let picture = decode(data).unwrap();
    let top = picture.pixels.chunks(4).flat_map(|p| &p[..3]).max().copied().unwrap();
    assert!((250..255).contains(&top), "{top}");
    assert_eq!(fnv(&picture.pixels), 0x39d6_c93e_0f46_141c);
}

#[test]
fn encodes_lossless() {
    for (w, h) in [(1, 1), (17, 33), (40, 24)] {
        for alpha in [false, true] {
            let pixels = picture(w, h, alpha);
            let decoded = decode(&encode(w, h, &pixels, 100).unwrap()).unwrap();
            assert_eq!((decoded.width, decoded.height), (w, h));
            assert!(decoded.pixels == pixels, "{w}x{h} alpha {alpha}");
        }
    }
}

#[test]
fn encodes_lossy() {
    let (w, h) = (75, 53);
    let pixels = picture(w, h, false);
    let mut last = usize::MAX;
    for (quality, least) in [(90, 43.), (75, 36.), (50, 31.), (49, 25.), (10, 23.)] {
        let data = encode(w, h, &pixels, quality).unwrap();
        let decoded = decode(&data).unwrap();
        let psnr = psnr(&pixels, &decoded.pixels);
        assert!(psnr > least && data.len() < last, "quality {quality}: {} bytes, PSNR {psnr:.1} dB", data.len());
        last = data.len();
    }
}

/// Files written by Windows' encoder, compared with Windows' decoder.
#[cfg(windows)]
mod wic {
    use super::*;
    use windows::Win32::Foundation::GENERIC_WRITE;
    use windows::Win32::Graphics::Imaging::*;
    use windows::Win32::System::Com::StructuredStorage::{IPropertyBag2, PROPBAG2};
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
    use windows::Win32::Foundation::VARIANT_TRUE;
    use windows::Win32::System::Variant::{VARENUM, VARIANT, VT_BOOL, VT_R4, VT_UI1, VT_UI2};
    use windows::core::{GUID, HSTRING, PWSTR};

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Kind {
        U8,
        U16,
        Half,
        F32,
        Fixed16,
        Fixed32,
        Rgbe,
        P555,
        P565,
        P101010,
        Bilevel,
    }

    /// Roles of the channels in memory: r, g, b, a, y (grey), x (unused),
    /// e (RGBE exponent).
    struct Fmt {
        name: &'static str,
        guid: GUID,
        kind: Kind,
        layout: &'static str,
    }

    const fn f(name: &'static str, guid: GUID, kind: Kind, layout: &'static str) -> Fmt {
        Fmt { name, guid, kind, layout }
    }

    const FORMATS: &[Fmt] = &[
        f("24bppBGR", GUID_WICPixelFormat24bppBGR, Kind::U8, "bgr"),
        f("24bppRGB", GUID_WICPixelFormat24bppRGB, Kind::U8, "rgb"),
        f("32bppBGR", GUID_WICPixelFormat32bppBGR, Kind::U8, "bgrx"),
        f("32bppBGRA", GUID_WICPixelFormat32bppBGRA, Kind::U8, "bgra"),
        f("32bppPBGRA", GUID_WICPixelFormat32bppPBGRA, Kind::U8, "bgra"),
        f("8bppGray", GUID_WICPixelFormat8bppGray, Kind::U8, "y"),
        f("16bppGray", GUID_WICPixelFormat16bppGray, Kind::U16, "y"),
        f("48bppRGB", GUID_WICPixelFormat48bppRGB, Kind::U16, "rgb"),
        f("64bppRGBA", GUID_WICPixelFormat64bppRGBA, Kind::U16, "rgba"),
        f("64bppPRGBA", GUID_WICPixelFormat64bppPRGBA, Kind::U16, "rgba"),
        f("16bppGrayHalf", GUID_WICPixelFormat16bppGrayHalf, Kind::Half, "y"),
        f("48bppRGBHalf", GUID_WICPixelFormat48bppRGBHalf, Kind::Half, "rgb"),
        f("64bppRGBHalf", GUID_WICPixelFormat64bppRGBHalf, Kind::Half, "rgbx"),
        f("64bppRGBAHalf", GUID_WICPixelFormat64bppRGBAHalf, Kind::Half, "rgba"),
        f("32bppGrayFloat", GUID_WICPixelFormat32bppGrayFloat, Kind::F32, "y"),
        f("128bppRGBFloat", GUID_WICPixelFormat128bppRGBFloat, Kind::F32, "rgbx"),
        f("128bppRGBAFloat", GUID_WICPixelFormat128bppRGBAFloat, Kind::F32, "rgba"),
        f("128bppPRGBAFloat", GUID_WICPixelFormat128bppPRGBAFloat, Kind::F32, "rgba"),
        f("16bppGrayFixedPoint", GUID_WICPixelFormat16bppGrayFixedPoint, Kind::Fixed16, "y"),
        f("48bppRGBFixedPoint", GUID_WICPixelFormat48bppRGBFixedPoint, Kind::Fixed16, "rgb"),
        f("64bppRGBFixedPoint", GUID_WICPixelFormat64bppRGBFixedPoint, Kind::Fixed16, "rgbx"),
        f("64bppRGBAFixedPoint", GUID_WICPixelFormat64bppRGBAFixedPoint, Kind::Fixed16, "rgba"),
        f("32bppGrayFixedPoint", GUID_WICPixelFormat32bppGrayFixedPoint, Kind::Fixed32, "y"),
        f("96bppRGBFixedPoint", GUID_WICPixelFormat96bppRGBFixedPoint, Kind::Fixed32, "rgb"),
        f("128bppRGBFixedPoint", GUID_WICPixelFormat128bppRGBFixedPoint, Kind::Fixed32, "rgbx"),
        f("128bppRGBAFixedPoint", GUID_WICPixelFormat128bppRGBAFixedPoint, Kind::Fixed32, "rgba"),
        f("32bppRGBE", GUID_WICPixelFormat32bppRGBE, Kind::Rgbe, "rgbe"),
        f("16bppBGR555", GUID_WICPixelFormat16bppBGR555, Kind::P555, "p"),
        f("16bppBGR565", GUID_WICPixelFormat16bppBGR565, Kind::P565, "p"),
        f("32bppBGR101010", GUID_WICPixelFormat32bppBGR101010, Kind::P101010, "p"),
        f("BlackWhite", GUID_WICPixelFormatBlackWhite, Kind::Bilevel, "p"),
    ];

    fn bytes(kind: Kind) -> usize {
        match kind {
            Kind::U8 | Kind::Rgbe => 1,
            Kind::U16 | Kind::Half | Kind::Fixed16 | Kind::P555 | Kind::P565 => 2,
            _ => 4,
        }
    }

    fn to_half(v: f32) -> u16 {
        let b = v.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
        let man = b & 0x7f_ffff;
        if exp <= 0 {
            return sign;
        }
        if exp >= 31 {
            return sign | 0x7bff;
        }
        sign | (exp as u16) << 10 | (man >> 13) as u16
    }

    /// Smooth ramps, edges and some noise: light from -0.2 to about 5 for
    /// linear formats, 0 to 1 otherwise; alpha within 0 to 1.
    fn value(x: u32, y: u32, c: usize, seed: &mut u32, hdr: bool) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        let ramp = ((x * (3 + c as u32) + y * 5) % 97) as f32 / 96.;
        let edge = if (x / 7 + y / 5 + c as u32).is_multiple_of(3) { 0.8 } else { 0.1 };
        let noise = (*seed % 1000) as f32 / 1000.;
        let v = 0.5 * ramp + 0.35 * edge + 0.15 * noise;
        if hdr && c < 3 { v * 5.2 - 0.2 } else { v }
    }

    fn source(fmt: &Fmt, w: u32, h: u32) -> (Vec<u8>, u32) {
        source_in(fmt, w, h, true)
    }

    /// Pixels in the format's memory layout; linear formats get light
    /// beyond SDR white when `hdr`.
    fn source_in(fmt: &Fmt, w: u32, h: u32, hdr: bool) -> (Vec<u8>, u32) {
        let mut seed = 0x1234_5678u32;
        let mut out = Vec::new();
        let linear = hdr && matches!(fmt.kind, Kind::Half | Kind::F32 | Kind::Fixed16 | Kind::Fixed32 | Kind::Rgbe);
        for y in 0..h {
            let row_start = out.len();
            let mut bits = 0u8;
            for x in 0..w {
                match fmt.kind {
                    Kind::P555 | Kind::P565 | Kind::P101010 => {
                        let v: [u32; 3] = std::array::from_fn(|c| (value(x, y, c, &mut seed, false) * 1023.) as u32);
                        match fmt.kind {
                            Kind::P555 => {
                                let packed = (v[2] >> 5) | (v[1] >> 5) << 5 | (v[0] >> 5) << 10;
                                out.extend_from_slice(&packed.to_le_bytes()[..2]);
                            }
                            Kind::P565 => {
                                let packed = (v[2] >> 5) | (v[1] >> 4) << 5 | (v[0] >> 5) << 11;
                                out.extend_from_slice(&packed.to_le_bytes()[..2]);
                            }
                            _ => out.extend_from_slice(&(v[2] | v[1] << 10 | v[0] << 20).to_le_bytes()),
                        }
                    }
                    Kind::Bilevel => {
                        let on = value(x, y, 0, &mut seed, false) > 0.5;
                        bits |= (on as u8) << (7 - (x & 7));
                        if x & 7 == 7 || x + 1 == w {
                            out.push(bits);
                            bits = 0;
                        }
                    }
                    Kind::Rgbe => {
                        let v: [f32; 3] = std::array::from_fn(|c| value(x, y, c, &mut seed, true).max(0.));
                        let m = v[0].max(v[1]).max(v[2]);
                        if m < 1e-6 {
                            out.extend_from_slice(&[0, 0, 0, 0]);
                        } else {
                            let e = m.log2().floor() as i32 + 1;
                            let s = 256. / 2f32.powi(e);
                            out.extend_from_slice(&[(v[0] * s) as u8, (v[1] * s) as u8, (v[2] * s) as u8, (e + 128) as u8]);
                        }
                    }
                    _ => {
                        for (c, role) in fmt.layout.chars().enumerate() {
                            let ch = match role {
                                'r' | 'y' => 0,
                                'g' => 1,
                                'b' => 2,
                                _ => 3,
                            };
                            let mut v = if role == 'x' { 1. } else { value(x, y, ch, &mut seed, linear) };
                            if (fmt.name.contains("PRGBA") || fmt.name.contains("PBGRA")) && role != 'a' {
                                v *= value(x, y, 3, &mut 7, false);
                            }
                            let _ = c;
                            match fmt.kind {
                                Kind::U8 => out.push((v.clamp(0., 1.) * 255.) as u8),
                                Kind::U16 => out.extend_from_slice(&((v.clamp(0., 1.) * 65535.) as u16).to_le_bytes()),
                                Kind::Half => out.extend_from_slice(&to_half(v).to_le_bytes()),
                                Kind::F32 => out.extend_from_slice(&v.to_le_bytes()),
                                Kind::Fixed16 => out.extend_from_slice(&((v * 8192.) as i16).to_le_bytes()),
                                Kind::Fixed32 => out.extend_from_slice(&((v * 16_777_216.) as i32).to_le_bytes()),
                                _ => unreachable!(),
                            }
                        }
                    }
                }
            }
            while (out.len() - row_start) % 4 != 0 {
                out.push(0);
            }
        }
        let stride = (out.len() / h as usize) as u32;
        (out, stride)
    }

    #[derive(Clone, Copy)]
    enum Opt {
        Bool(bool),
        U8(u8),
        U16(u16),
        F32(f32),
    }

    unsafe fn set(options: &IPropertyBag2, name: &str, v: Opt) {
        let mut name: Vec<u16> = name.encode_utf16().chain([0]).collect();
        let bag = PROPBAG2 { pstrName: PWSTR(name.as_mut_ptr()), ..Default::default() };
        let mut value = VARIANT::default();
        unsafe {
            let inner = &mut *value.Anonymous.Anonymous;
            let vt: VARENUM = match v {
                Opt::Bool(b) => {
                    inner.Anonymous.boolVal = if b { VARIANT_TRUE } else { Default::default() };
                    VT_BOOL
                }
                Opt::U8(b) => {
                    inner.Anonymous.bVal = b;
                    VT_UI1
                }
                Opt::U16(b) => {
                    inner.Anonymous.uiVal = b;
                    VT_UI2
                }
                Opt::F32(b) => {
                    inner.Anonymous.fltVal = b;
                    VT_R4
                }
            };
            inner.vt = vt;
            let name = String::from_utf16_lossy(&name);
            options.Write(1, &bag, &value).unwrap_or_else(|e| panic!("option {name:?}: {e}"));
        }
    }

    fn factory() -> IWICImagingFactory {
        crate::mf::com_any();
        unsafe { CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).unwrap() }
    }

    fn temp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("telecine-jxr-{}-{name}", std::process::id()))
    }

    /// Encodes `pixels` of `format` with Windows' encoder.
    fn wic_encode(
        format: &GUID,
        w: u32,
        h: u32,
        pixels: &[u8],
        stride: u32,
        options: &[(&str, Opt)],
    ) -> windows::core::Result<Vec<u8>> {
        let path = temp("enc.jxr");
        let result = unsafe {
            let factory = factory();
            let bitmap = factory.CreateBitmapFromMemory(w, h, format, stride, pixels)?;
            let encoder = factory.CreateEncoder(&GUID_ContainerFormatWmp, std::ptr::null())?;
            let stream = factory.CreateStream()?;
            stream.InitializeFromFilename(&HSTRING::from(path.as_os_str()), GENERIC_WRITE.0)?;
            encoder.Initialize(&stream, WICBitmapEncoderNoCache)?;
            let (mut frame, mut bag) = (None, None);
            encoder.CreateNewFrame(&mut frame, &mut bag)?;
            let frame = frame.unwrap();
            if let Some(bag) = &bag {
                for (name, v) in options {
                    set(bag, name, *v);
                }
            }
            frame.Initialize(bag.as_ref())?;
            frame.SetSize(w, h)?;
            let mut f = *format;
            frame.SetPixelFormat(&mut f)?;
            if f != *format {
                return Err(windows::core::Error::new(windows::core::HRESULT(-1), format!("format changed to {f:?}")));
            }
            frame.WriteSource(&bitmap, std::ptr::null())?;
            frame.Commit()?;
            encoder.Commit()?;
            drop(stream);
            Ok(())
        };
        let data = std::fs::read(&path);
        let _ = std::fs::remove_file(&path);
        result.map(|_| data.unwrap())
    }

    /// Windows' decoding: its pixel format, stride and bytes, or in
    /// `convert` when given.
    fn wic_decode(data: &[u8], convert: Option<&GUID>) -> windows::core::Result<(GUID, u32, u32, Vec<u8>)> {
        let path = temp(&format!("dec-{}.jxr", data.len()));
        std::fs::write(&path, data).unwrap();
        let result = unsafe {
            (|| {
                let factory = factory();
                let name = HSTRING::from(path.as_os_str());
                let read = windows::Win32::Foundation::GENERIC_READ;
                let decoder = factory.CreateDecoderFromFilename(&name, None, read, WICDecodeMetadataCacheOnDemand)?;
                let frame = decoder.GetFrame(0)?;
                let source: IWICBitmapSource = match convert {
                    Some(format) => {
                        let c = factory.CreateFormatConverter()?;
                        c.Initialize(&frame, format, WICBitmapDitherTypeNone, None, 0.0, WICBitmapPaletteTypeCustom)?;
                        c.into()
                    }
                    None => frame.into(),
                };
                let format = source.GetPixelFormat()?;
                let (mut w, mut h) = (0, 0);
                source.GetSize(&mut w, &mut h)?;
                let info = factory.CreateComponentInfo(&format)?;
                let bits = windows::core::Interface::cast::<IWICPixelFormatInfo>(&info)?.GetBitsPerPixel()?;
                let stride = (w * bits).div_ceil(32) * 4;
                let mut pixels = vec![0u8; (stride * h) as usize];
                source.CopyPixels(std::ptr::null(), stride, &mut pixels)?;
                Ok((format, w, h, pixels))
            })()
        };
        let _ = std::fs::remove_file(&path);
        result
    }

    /// Windows' native pixels in the order of [`Raw`].
    fn as_raw(fmt: &Fmt, w: u32, h: u32, pixels: &[u8], raw: &Raw) -> Vec<u8> {
        let stride = pixels.len() / h as usize;
        let n = Raw::bytes(raw.depth);
        let mut out = vec![0u8; raw.data.len()];
        let ch = raw.channels();
        let mut put = |x: usize, y: usize, c: usize, v: &[u8]| {
            let i = ((y * w as usize + x) * ch + c) * n;
            out[i..i + n].copy_from_slice(&v[..n]);
        };
        for y in 0..h as usize {
            let row = &pixels[y * stride..];
            for x in 0..w as usize {
                match fmt.kind {
                    Kind::P555 | Kind::P565 | Kind::P101010 => {
                        let (v, shifts, masks) = match fmt.kind {
                            Kind::P555 => (u16::from_le_bytes([row[x * 2], row[x * 2 + 1]]) as u32, [0, 5, 10], [31; 3]),
                            Kind::P565 => (u16::from_le_bytes([row[x * 2], row[x * 2 + 1]]) as u32, [0, 5, 11], [31, 63, 31]),
                            _ => (u32::from_le_bytes(row[x * 4..x * 4 + 4].try_into().unwrap()), [0, 10, 20], [1023; 3]),
                        };
                        for c in 0..3 {
                            put(x, y, c, &((v >> shifts[c]) & masks[c]).to_le_bytes());
                        }
                    }
                    Kind::Bilevel => put(x, y, 0, &[(row[x / 8] >> (7 - (x & 7))) & 1]),
                    Kind::Rgbe => {
                        for c in 0..4 {
                            put(x, y, c, &[row[x * 4 + c]]);
                        }
                    }
                    _ => {
                        let size = bytes(fmt.kind);
                        let px = &row[x * size * fmt.layout.len()..];
                        for (i, role) in fmt.layout.chars().enumerate() {
                            let c = match role {
                                'r' | 'y' => 0,
                                'g' => 1,
                                'b' => 2,
                                'a' => raw.colors,
                                _ => continue,
                            };
                            put(x, y, c, &px[i * size..i * size + size]);
                            if role == 'y' && raw.colors == 3 {
                                put(x, y, 1, &px[i * size..i * size + size]);
                                put(x, y, 2, &px[i * size..i * size + size]);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn options(set: usize) -> (String, Vec<(&'static str, Opt)>) {
        use Opt::*;
        let list: Vec<(&str, Opt)> = match set {
            0 => vec![("Lossless", Bool(true))],
            1 => vec![("ImageQuality", F32(0.6))],
            2 => vec![("UseCodecOptions", Bool(true)), ("Quality", U8(40)), ("Overlap", U8(2)), ("Subsampling", U8(1))],
            3 => vec![
                ("UseCodecOptions", Bool(true)),
                ("Quality", U8(25)),
                ("Overlap", U8(0)),
                ("Subsampling", U8(2)),
                ("FrequencyOrder", Bool(true)),
            ],
            4 => vec![
                ("UseCodecOptions", Bool(true)),
                ("Quality", U8(10)),
                ("Overlap", U8(1)),
                ("Subsampling", U8(3)),
                ("HorizontalTileSlices", U16(2)),
                ("VerticalTileSlices", U16(1)),
                ("InterleavedAlpha", Bool(true)),
                ("AlphaQuality", U8(30)),
            ],
            5 => vec![
                ("UseCodecOptions", Bool(true)),
                ("Quality", U8(1)),
                ("Overlap", U8(2)),
                ("Subsampling", U8(0)),
                ("HorizontalTileSlices", U16(1)),
                ("VerticalTileSlices", U16(3)),
                ("FrequencyOrder", Bool(true)),
            ],
            6 => vec![
                ("UseCodecOptions", Bool(true)),
                ("Quality", U8(60)),
                ("ImageDataDiscard", U8(1)),
                ("FrequencyOrder", Bool(true)),
            ],
            7 => vec![
                ("UseCodecOptions", Bool(true)),
                ("Quality", U8(60)),
                ("ImageDataDiscard", U8(2)),
                ("FrequencyOrder", Bool(true)),
            ],
            8 => vec![
                ("UseCodecOptions", Bool(true)),
                ("Quality", U8(90)),
                ("Subsampling", U8(1)),
                ("InterleavedAlpha", Bool(true)),
                ("AlphaQuality", U8(1)),
            ],
            9 => vec![
                ("UseCodecOptions", Bool(true)),
                ("Quality", U8(200)),
                ("Overlap", U8(1)),
                ("Subsampling", U8(1)),
                ("FrequencyOrder", Bool(true)),
            ],
            12 => vec![
                ("UseCodecOptions", Bool(true)),
                ("Quality", U8(1)),
                ("Overlap", U8(0)),
                ("Subsampling", U8(1)),
                ("FrequencyOrder", Bool(true)),
                ("ImageDataDiscard", U8(3)),
            ],
            13 => vec![
                ("UseCodecOptions", Bool(true)),
                ("Quality", U8(1)),
                ("Overlap", U8(0)),
                ("Subsampling", U8(1)),
                ("FrequencyOrder", Bool(true)),
                ("ImageDataDiscard", U8(2)),
            ],
            14 => vec![
                ("UseCodecOptions", Bool(true)),
                ("Quality", U8(1)),
                ("Overlap", U8(0)),
                ("Subsampling", U8(1)),
                ("FrequencyOrder", Bool(true)),
                ("ImageDataDiscard", U8(1)),
            ],
            10 => vec![("UseCodecOptions", Bool(true)), ("Quality", U8(1)), ("Overlap", U8(0)), ("Subsampling", U8(1))],
            15 => vec![
                ("UseCodecOptions", Bool(true)),
                ("Quality", U8(20)),
                ("Overlap", U8(2)),
                ("Subsampling", U8(2)),
            ],
            16 => vec![
                ("UseCodecOptions", Bool(true)),
                ("Quality", U8(30)),
                ("Overlap", U8(2)),
                ("Subsampling", U8(1)),
                ("HorizontalTileSlices", U16(3)),
                ("VerticalTileSlices", U16(4)),
            ],
            17 => vec![
                ("UseCodecOptions", Bool(true)),
                ("Quality", U8(30)),
                ("Overlap", U8(2)),
                ("Subsampling", U8(1)),
                ("HorizontalTileSlices", U16(2)),
                ("VerticalTileSlices", U16(16)),
            ],
            18 => vec![
                ("UseCodecOptions", Bool(true)),
                ("Quality", U8(30)),
                ("Overlap", U8(2)),
                ("Subsampling", U8(2)),
                ("HorizontalTileSlices", U16(2)),
                ("VerticalTileSlices", U16(16)),
            ],
            _ => vec![("UseCodecOptions", Bool(true)), ("Quality", U8(1)), ("Overlap", U8(1)), ("Subsampling", U8(2))],
        };
        let name = list.iter().map(|(n, v)| format!("{n}={v:?}")).collect::<Vec<_>>().join(" ");
        (name, list)
    }

    impl std::fmt::Debug for Opt {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            match self {
                Opt::Bool(b) => write!(f, "{b}"),
                Opt::U8(b) => write!(f, "{b}"),
                Opt::U16(b) => write!(f, "{b}"),
                Opt::F32(b) => write!(f, "{b}"),
            }
        }
    }

    #[test]
    #[ignore = "rewrites the files in testdata"]
    fn writes_testdata() {
        let list = [("24bppBGR", 16, (40, 40), "bgr-420-tiles.jxr"), ("64bppRGBAHalf", 5, (48, 32), "hdr-half.jxr"),
            ("32bppBGRA", 4, (33, 20), "bgra-interleaved.jxr"), ("16bppBGR565", 0, (24, 17), "565-lossless.jxr"),
            ("8bppGray", 6, (37, 29), "gray-discard.jxr")];
        for (name, set, (w, h), file) in list {
            let fmt = FORMATS.iter().find(|f| f.name == name).unwrap();
            let (pixels, stride) = source(fmt, w, h);
            let data = wic_encode(&fmt.guid, w, h, &pixels, stride, &options(set).1).unwrap();
            let (_, _, _, wic) = wic_decode(&data, None).unwrap();
            let (raw, _) = decode_raw(&data).unwrap();
            let expected = as_raw(fmt, w, h, &wic, &raw);
            assert_eq!(raw.data, expected);
            std::fs::write(format!("src/jxr/testdata/{file}"), &data).unwrap();
            eprintln!("{file}: {} bytes, hash {:#018x}", data.len(), fnv(&expected));
        }
    }

    #[test]
    #[ignore = "writes and reads many files through WIC"]
    fn decodes_like_wic() {
        let only = std::env::var("JXR_FORMAT").ok();
        let (mut files, mut failures, mut skipped) = (0, Vec::new(), 0);
        for fmt in FORMATS {
            if only.as_deref().is_some_and(|o| o != fmt.name) {
                continue;
            }
            for (w, h) in [(75, 53), (16, 16), (1, 1), (300, 130), (16, 53), (75, 16), (32, 32), (17, 17)] {
                for set in 0..19 {
                    let (name, opts) = options(set);
                    let (pixels, stride) = source(fmt, w, h);
                    let data = match wic_encode(&fmt.guid, w, h, &pixels, stride, &opts) {
                        Ok(d) => d,
                        Err(e) => {
                            skipped += 1;
                            if set == 0 && w == 75 {
                                eprintln!("{}: Windows won't write it: {e}", fmt.name);
                            }
                            continue;
                        }
                    };
                    files += 1;
                    let label = format!("{} {w}x{h} {name}", fmt.name);
                    let (_, ww, wh, wic) = match wic_decode(&data, None) {
                        Ok(d) => d,
                        Err(e) => {
                            failures.push(format!("{label}: Windows can't read it back: {e}"));
                            continue;
                        }
                    };
                    let ours = match decode_raw(&data) {
                        Ok((raw, _)) => raw,
                        Err(e) => {
                            failures.push(format!("{label}: {e}"));
                            continue;
                        }
                    };
                    assert_eq!((ww, wh), (w, h));
                    let expected = as_raw(fmt, w, h, &wic, &ours);
                    let n = Raw::bytes(ours.depth);
                    let diff = ours.data.chunks(n).zip(expected.chunks(n)).filter(|(a, b)| a != b).count();
                    if diff > 0 {
                        let first = ours.data.chunks(n).zip(expected.chunks(n)).position(|(a, b)| a != b).unwrap();
                        failures.push(format!(
                            "{label}: {diff} of {} samples differ, first at sample {first} ({} channels): {:?} vs {:?}",
                            ours.data.len() / n,
                            ours.channels(),
                            &ours.data[first * n..first * n + n],
                            &expected[first * n..first * n + n]
                        ));
                    }
                }
            }
        }
        eprintln!("{files} files, {skipped} option sets Windows refused");
        for f in &failures {
            eprintln!("{f}");
        }
        assert!(failures.is_empty(), "{} of {files} files differ", failures.len());
    }

    #[test]
    #[ignore = "writes and reads many files through WIC"]
    fn converts_like_wic() {
        for (fmt, hdr) in FORMATS.iter().flat_map(|f| [(f, false), (f, true)]) {
            let (w, h) = (75, 53);
            let (pixels, stride) = source_in(fmt, w, h, hdr);
            let Ok(data) = wic_encode(&fmt.guid, w, h, &pixels, stride, &options(0).1) else { continue };
            let ours = decode(&data).unwrap().pixels;
            let (_, _, _, wic) = wic_decode(&data, Some(&GUID_WICPixelFormat32bppBGRA)).unwrap();
            let diffs: Vec<i32> = ours.iter().zip(&wic).map(|(&a, &b)| (a as i32 - b as i32).abs()).collect();
            let max = diffs.iter().max().copied().unwrap_or(0);
            let off = diffs.iter().filter(|&&d| d > 1).count();
            let (name, n) = (fmt.name, diffs.len());
            eprintln!("{name} (hdr {hdr}): max difference {max}, {off} of {n} samples off by more than 1");
        }
    }

    #[test]
    #[ignore = "writes and reads many files through WIC"]
    fn encodes_for_wic() {
        let mut failures = Vec::new();
        for (w, h) in [(75, 53), (16, 16), (1, 1), (300, 130), (17, 33), (40, 300)] {
            for alpha in [false, true] {
                let pixels = picture(w, h, alpha);
                for quality in [100, 99, 90, 75, 50, 49, 30, 10, 1] {
                    let label = format!("{w}x{h} alpha {alpha} quality {quality}");
                    let data = encode(w, h, &pixels, quality).unwrap();
                    let ours = decode(&data).unwrap().pixels;
                    let wic = match wic_decode(&data, Some(&GUID_WICPixelFormat32bppBGRA)) {
                        Ok((_, ww, wh, px)) if (ww, wh) == (w, h) => px,
                        other => {
                            failures.push(format!("{label}: Windows reads {:?}", other.map(|o| (o.1, o.2))));
                            continue;
                        }
                    };
                    let diff = ours.iter().zip(&wic).filter(|(a, b)| a != b).count();
                    let psnr = psnr(&pixels, &ours);
                    eprintln!("{label}: {} bytes, PSNR {psnr:.1} dB, {diff} samples differ from Windows", data.len());
                    if diff > 0 || (quality == 100 && ours != pixels) {
                        failures.push(format!("{label}: {diff} samples differ from Windows"));
                    }
                }
            }
        }
        for f in &failures {
            eprintln!("{f}");
        }
        assert!(failures.is_empty());
    }

}

/// A test picture: smooth gradients, hard edges and some noise.
fn picture(w: u32, h: u32, alpha: bool) -> Vec<u8> {
    let mut seed = 0x1234_5678u32;
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (seed >> 28) as i32 - 8;
            let edge = if (x / 7 + y / 5) % 3 == 0 { 90 } else { 0 };
            let b = (x * 255 / w.max(1)) as i32 + noise;
            let g = (y * 255 / h.max(1)) as i32 - edge + noise;
            let r = ((x + y) * 3 % 256) as i32 + edge / 2;
            let a = if alpha { (255 - (x * 3 + y) % 256) as i32 } else { 255 };
            out.extend([b, g, r, a].map(|v| v.clamp(0, 255) as u8));
        }
    }
    out
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let se: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum();
    if se == 0.0 {
        return f64::INFINITY;
    }
    10.0 * (255.0f64.powi(2) * a.len() as f64 / se).log10()
}

/// FNV-1a, to pin decoded samples in a few bytes.
fn fnv(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}
