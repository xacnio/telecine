//! HEIF files of one picture: AVIF with AV1, HEIC with HEVC, and an alpha
//! plane as an auxiliary picture of the same codec. Reading also takes
//! grids of tiles, as cameras write them.

use crate::bitstream::Signal;
use crate::codec::VideoCodec;
use crate::error::{Error, Result};
use crate::image::Picture;
use crate::mux::Boxes;

/// One coded picture as a HEIF item.
pub(crate) struct Item {
    /// `av1C` or `hvcC` contents.
    pub config: Vec<u8>,
    /// The coded frame: AV1 OBUs, or HEVC NAL units with 4-byte lengths.
    pub data: Vec<u8>,
    /// The coded size, which may be padded past the picture's.
    pub coded: (u32, u32),
}

/// A HEIF file of `color` and its `alpha`, both `codec`, showing `size` of
/// their top left corner.
pub(crate) fn write(codec: VideoCodec, color: &Item, alpha: Option<&Item>, size: (u32, u32)) -> Vec<u8> {
    let av1 = codec == VideoCodec::Av1;
    let (item_type, config_box) = if av1 { (b"av01", b"av1C") } else { (b"hvc1", b"hvcC") };
    let aux_type: &[u8] = if av1 { b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0" } else { b"urn:mpeg:hevc:2015:auxid:1\0" };
    let items: Vec<&Item> = std::iter::once(color).chain(alpha).collect();

    let mut b = Boxes::default();
    let ftyp = b.open(b"ftyp");
    if av1 {
        b.raw(b"avif");
        b.u32(0);
        b.raw(b"avifmif1miafMA1A");
    } else {
        b.raw(b"heic");
        b.u32(0);
        b.raw(b"mif1heicmiaf");
    }
    b.close(ftyp);

    let meta = b.full(b"meta", 0, 0);
    let hdlr = b.full(b"hdlr", 0, 0);
    b.u32(0);
    b.raw(b"pict");
    b.zeros(12);
    b.u8(0);
    b.close(hdlr);
    let pitm = b.full(b"pitm", 0, 0);
    b.u16(1);
    b.close(pitm);

    // Item locations; the offsets are filled in once the data's place is known.
    let iloc = b.full(b"iloc", 0, 0);
    b.u8(0x44);
    b.u8(0);
    b.u16(items.len() as u16);
    let mut offsets = Vec::new();
    for (n, item) in items.iter().enumerate() {
        b.u16(n as u16 + 1);
        b.u16(0);
        b.u16(1);
        offsets.push(b.data.len());
        b.u32(0);
        b.u32(item.data.len() as u32);
    }
    b.close(iloc);

    let iinf = b.full(b"iinf", 0, 0);
    b.u16(items.len() as u16);
    for n in 0..items.len() {
        let infe = b.full(b"infe", 2, 0);
        b.u16(n as u16 + 1);
        b.u16(0);
        b.raw(item_type);
        b.u8(0);
        b.close(infe);
    }
    b.close(iinf);

    if alpha.is_some() {
        let iref = b.full(b"iref", 0, 0);
        let auxl = b.open(b"auxl");
        b.u16(2);
        b.u16(1);
        b.u16(1);
        b.close(auxl);
        b.close(iref);
    }

    // Properties, numbered from 1 in the order they are written.
    let iprp = b.open(b"iprp");
    let ipco = b.open(b"ipco");
    let mut next = 0u8;
    let mut property = |b: &mut Boxes, write: &dyn Fn(&mut Boxes)| {
        write(b);
        next += 1;
        next
    };
    let mut associations: Vec<Vec<(u8, bool)>> = Vec::new();
    let cropped = color.coded != size;
    for (n, item) in items.iter().enumerate() {
        let is_alpha = n == 1;
        let mut own = Vec::new();
        own.push((
            property(&mut b, &|b| {
                let at = b.open(config_box);
                b.raw(&item.config);
                b.close(at);
            }),
            true,
        ));
        own.push((
            property(&mut b, &|b| {
                let at = b.full(b"ispe", 0, 0);
                b.u32(item.coded.0);
                b.u32(item.coded.1);
                b.close(at);
            }),
            false,
        ));
        own.push((
            property(&mut b, &|b| {
                let at = b.full(b"pixi", 0, 0);
                let channels = if is_alpha { 1 } else { 3 };
                b.u8(channels);
                for _ in 0..channels {
                    b.u8(8);
                }
                b.close(at);
            }),
            false,
        ));
        if is_alpha {
            own.push((
                property(&mut b, &|b| {
                    let at = b.full(b"auxC", 0, 0);
                    b.raw(aux_type);
                    b.close(at);
                }),
                true,
            ));
        } else {
            // sRGB pictures in BT.709 limited range.
            own.push((
                property(&mut b, &|b| {
                    let at = b.open(b"colr");
                    b.raw(b"nclx");
                    b.u16(1);
                    b.u16(13);
                    b.u16(1);
                    b.u8(0);
                    b.close(at);
                }),
                false,
            ));
        }
        if cropped {
            // The clean aperture keeps the top left `size`: its centre moves by
            // half the padding.
            let (cw, ch) = item.coded;
            own.push((
                property(&mut b, &|b| {
                    let at = b.open(b"clap");
                    b.u32(size.0);
                    b.u32(1);
                    b.u32(size.1);
                    b.u32(1);
                    b.i32(size.0 as i32 - cw as i32);
                    b.u32(2);
                    b.i32(size.1 as i32 - ch as i32);
                    b.u32(2);
                    b.close(at);
                }),
                true,
            ));
        }
        associations.push(own);
    }
    b.close(ipco);
    let ipma = b.full(b"ipma", 0, 0);
    b.u32(items.len() as u32);
    for (n, own) in associations.iter().enumerate() {
        b.u16(n as u16 + 1);
        b.u8(own.len() as u8);
        for &(index, essential) in own {
            b.u8((essential as u8) << 7 | index);
        }
    }
    b.close(ipma);
    b.close(iprp);
    b.close(meta);

    let mdat = b.open(b"mdat");
    for (item, at) in items.iter().zip(offsets) {
        let offset = b.data.len() as u32;
        b.data[at..at + 4].copy_from_slice(&offset.to_be_bytes());
        b.raw(&item.data);
    }
    b.close(mdat);
    b.data
}

/// A coded picture of a HEIF file: one item, or a grid of tiles.
pub(crate) struct Coded {
    /// `av1C` or `hvcC` contents, of the first tile for a grid.
    pub config: Vec<u8>,
    /// Each tile's coded data, rows first.
    pub tiles: Vec<Vec<u8>>,
    /// Tiles across and down; one for a single item.
    pub grid: (u32, u32),
    /// The size the tiles make, cut to this for a grid.
    pub size: (u32, u32),
}

/// One step from the coded picture to the shown one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Transform {
    /// Keeps the part `width` x `height` from `x`, `y`.
    Crop { x: u32, y: u32, width: u32, height: u32 },
    /// Quarter turns anticlockwise.
    Rotate(u8),
    /// Mirrored top to bottom, or left to right when false.
    Mirror(bool),
}

/// A HEIF file's primary picture and what goes with it.
pub(crate) struct Primary {
    pub codec: VideoCodec,
    pub color: Coded,
    pub alpha: Option<Coded>,
    /// Colours from an `nclx` box.
    pub nclx: Option<Signal>,
    /// An ICC profile from a `prof` or `rICC` box.
    pub icc: Option<Vec<u8>>,
    /// Applied in this order.
    pub transforms: Vec<Transform>,
}

/// Most tiles a grid may have here.
const MAX_TILES: usize = 4096;

/// Big-endian fields read from the front of a box.
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = (self.0.get(..n)?, self.0.get(n..)?);
        self.0 = rest;
        Some(head)
    }

    /// An unsigned field of `n` bytes, 0 to 8.
    fn uint(&mut self, n: usize) -> Option<u64> {
        Some(self.bytes(n)?.iter().fold(0u64, |v, &b| (v << 8) | b as u64))
    }

    fn u8(&mut self) -> Option<u8> {
        Some(self.bytes(1)?[0])
    }

    fn u16(&mut self) -> Option<u16> {
        self.uint(2).map(|v| v as u16)
    }

    fn u32(&mut self) -> Option<u32> {
        self.uint(4).map(|v| v as u32)
    }

    fn kind(&mut self) -> Option<[u8; 4]> {
        self.bytes(4)?.try_into().ok()
    }
}

/// The boxes in `data`: type and contents.
fn boxes(mut data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let mut f = Fields(data);
        let size = f.u32()? as u64;
        let kind = f.kind()?;
        let (header, size) = match size {
            0 => (8, data.len() as u64),
            1 => (16, f.uint(8)?),
            _ => (8, size),
        };
        if size < header || size > data.len() as u64 {
            return None;
        }
        let body = &data[header as usize..size as usize];
        data = &data[size as usize..];
        Some((kind, body))
    })
}

/// Version and the rest of a full box.
fn full(body: &[u8]) -> Option<(u8, Fields<'_>)> {
    Some((*body.first()?, Fields(body.get(4..)?)))
}

/// Where an item's bytes are: in the file or in `idat`, at each extent.
struct Location {
    in_idat: bool,
    extents: Vec<(u64, u64)>,
}

#[derive(Default)]
struct Meta<'a> {
    primary: u32,
    types: Vec<(u32, [u8; 4])>,
    locations: Vec<(u32, Location)>,
    idat: &'a [u8],
    /// Reference type, from, to.
    references: Vec<([u8; 4], u32, Vec<u32>)>,
    properties: Vec<([u8; 4], &'a [u8])>,
    /// Each item's property indices, from 1, in order.
    associations: Vec<(u32, Vec<u16>)>,
}

impl<'a> Meta<'a> {
    fn parse(body: &'a [u8]) -> Option<Self> {
        let (_, f) = full(body)?;
        let mut meta = Meta::default();
        for (kind, body) in boxes(f.0) {
            match &kind {
                b"pitm" => {
                    let (version, mut f) = full(body)?;
                    meta.primary = f.uint(if version == 0 { 2 } else { 4 })? as u32;
                }
                b"iinf" => {
                    let (version, mut f) = full(body)?;
                    f.uint(if version == 0 { 2 } else { 4 })?;
                    for (kind, body) in boxes(f.0) {
                        let (version, mut f) = full(body)?;
                        if kind != *b"infe" || version < 2 {
                            continue;
                        }
                        let id = f.uint(if version == 2 { 2 } else { 4 })? as u32;
                        f.u16()?;
                        meta.types.push((id, f.kind()?));
                    }
                }
                b"iloc" => meta.locations = locations(body)?,
                b"idat" => meta.idat = body,
                b"iref" => {
                    let (version, f) = full(body)?;
                    let width = if version == 0 { 2 } else { 4 };
                    for (kind, body) in boxes(f.0) {
                        let mut f = Fields(body);
                        let from = f.uint(width)? as u32;
                        let count = f.u16()?;
                        let to = (0..count).map(|_| f.uint(width).map(|v| v as u32)).collect::<Option<_>>()?;
                        meta.references.push((kind, from, to));
                    }
                }
                b"iprp" => {
                    for (kind, body) in boxes(body) {
                        if kind == *b"ipco" {
                            meta.properties = boxes(body).collect();
                        } else if kind == *b"ipma" {
                            let (version, mut f) = full(body)?;
                            let wide = body.get(3)? & 1 != 0;
                            for _ in 0..f.u32()? {
                                let id = f.uint(if version < 1 { 2 } else { 4 })? as u32;
                                let count = f.u8()?;
                                let indices = (0..count)
                                    .map(|_| if wide { f.u16().map(|v| v & 0x7fff) } else { f.u8().map(|v| (v & 0x7f) as u16) })
                                    .collect::<Option<_>>()?;
                                meta.associations.push((id, indices));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Some(meta)
    }

    fn item_type(&self, id: u32) -> Option<[u8; 4]> {
        self.types.iter().find(|(i, _)| *i == id).map(|(_, t)| *t)
    }

    /// The item's properties in the order it lists them.
    fn properties(&self, id: u32) -> impl Iterator<Item = ([u8; 4], &'a [u8])> + '_ {
        let indices = self.associations.iter().find(|(i, _)| *i == id).map_or(&[][..], |(_, list)| list);
        indices.iter().filter_map(|&n| self.properties.get((n as usize).checked_sub(1)?).copied())
    }

    fn property(&self, id: u32, kind: &[u8; 4]) -> Option<&'a [u8]> {
        self.properties(id).find(|(k, _)| k == kind).map(|(_, body)| body)
    }

    /// Items `from` refers to with `kind`, in order.
    fn references(&self, kind: &[u8; 4], from: u32) -> Vec<u32> {
        self.references.iter().filter(|(k, f, _)| k == kind && *f == from).flat_map(|(_, _, to)| to.iter().copied()).collect()
    }

    fn data(&self, file: &[u8], id: u32) -> Option<Vec<u8>> {
        let (_, location) = self.locations.iter().find(|(i, _)| *i == id)?;
        let source = if location.in_idat { self.idat } else { file };
        let mut out = Vec::new();
        for &(offset, length) in &location.extents {
            let start = usize::try_from(offset).ok()?;
            let end = if length == 0 { source.len() } else { start.checked_add(usize::try_from(length).ok()?)? };
            out.extend_from_slice(source.get(start..end)?);
        }
        Some(out)
    }

    fn size(&self, id: u32) -> Option<(u32, u32)> {
        let (_, mut f) = full(self.property(id, b"ispe")?)?;
        Some((f.u32()?, f.u32()?))
    }

    /// The coded picture of an item: one AV1 or HEVC item, or a grid of them.
    fn coded(&self, file: &[u8], id: u32) -> Option<(VideoCodec, Coded)> {
        let kind = self.item_type(id)?;
        if kind == *b"grid" {
            let data = self.data(file, id)?;
            let mut f = Fields(&data);
            f.u8()?;
            let width = if f.u8()? & 1 != 0 { 4 } else { 2 };
            let (rows, columns) = (f.u8()? as u32 + 1, f.u8()? as u32 + 1);
            let size = (f.uint(width)? as u32, f.uint(width)? as u32);
            let tiles = self.references(b"dimg", id);
            if tiles.len() != (rows * columns) as usize || tiles.len() > MAX_TILES {
                return None;
            }
            let (codec, first) = self.coded(file, tiles[0])?;
            if first.grid != (1, 1) {
                return None;
            }
            let mut data = Vec::with_capacity(tiles.len());
            for &tile in &tiles {
                if self.item_type(tile)? != kind_of(codec) {
                    return None;
                }
                data.push(self.data(file, tile)?);
            }
            return Some((codec, Coded { config: first.config, tiles: data, grid: (columns, rows), size }));
        }
        let codec = match &kind {
            b"hvc1" => VideoCodec::Hevc,
            b"av01" => VideoCodec::Av1,
            _ => return None,
        };
        let config = self.property(id, if codec == VideoCodec::Av1 { b"av1C" } else { b"hvcC" })?.to_vec();
        let size = self.size(id).unwrap_or((0, 0));
        Some((codec, Coded { config, tiles: vec![self.data(file, id)?], grid: (1, 1), size }))
    }
}

fn kind_of(codec: VideoCodec) -> [u8; 4] {
    if codec == VideoCodec::Av1 { *b"av01" } else { *b"hvc1" }
}

/// The items of an `iloc` box, extents made absolute.
fn locations(body: &[u8]) -> Option<Vec<(u32, Location)>> {
    let (version, mut f) = full(body)?;
    let sizes = f.u8()?;
    let (offset_size, length_size) = ((sizes >> 4) as usize, (sizes & 15) as usize);
    let sizes = f.u8()?;
    let base_size = (sizes >> 4) as usize;
    let index_size = if version >= 1 { (sizes & 15) as usize } else { 0 };
    let count = f.uint(if version < 2 { 2 } else { 4 })?;
    let mut out = Vec::new();
    for _ in 0..count {
        let id = f.uint(if version < 2 { 2 } else { 4 })? as u32;
        let method = if version >= 1 { f.u16()? & 15 } else { 0 };
        f.u16()?;
        let base = f.uint(base_size)?;
        let extents = (0..f.u16()?)
            .map(|_| {
                f.uint(index_size)?;
                Some((base.checked_add(f.uint(offset_size)?)?, f.uint(length_size)?))
            })
            .collect::<Option<_>>()?;
        // Method 2 points into other items; nothing here uses it.
        if method <= 1 {
            out.push((id, Location { in_idat: method == 1, extents }));
        }
    }
    Some(out)
}

/// Reads the primary picture of a HEIF file, AVIF or HEIC.
pub(crate) fn read(file: &[u8]) -> Option<Primary> {
    let (_, meta) = boxes(file).find(|(kind, _)| kind == b"meta")?;
    let meta = Meta::parse(meta)?;
    // Identity items only turn or cut the picture they take.
    let mut chain = vec![meta.primary];
    while let Some(&last) = chain.last().filter(|&&id| meta.item_type(id) == Some(*b"iden")) {
        if chain.len() > 8 {
            return None;
        }
        chain.push(*meta.references(b"dimg", last).first()?);
    }
    let base = *chain.last()?;
    let (codec, color) = meta.coded(file, base)?;

    let alpha = meta.references.iter().filter(|(kind, _, to)| kind == b"auxl" && to.iter().any(|t| chain.contains(t))).find_map(|&(_, from, _)| {
        let (_, f) = full(meta.property(from, b"auxC")?)?;
        let name = f.0.split(|&b| b == 0).next()?;
        let alpha = name == b"urn:mpeg:hevc:2015:auxid:1" || name == b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha";
        let (alpha_codec, coded) = alpha.then(|| meta.coded(file, from))??;
        (alpha_codec == codec).then_some(coded)
    });

    // Colours sit on the picture's items, or on a grid's first tile.
    let first_tile = (meta.item_type(base) == Some(*b"grid")).then(|| meta.references(b"dimg", base).first().copied()).flatten();
    let colours: Vec<&[u8]> = chain
        .iter()
        .chain(&first_tile)
        .flat_map(|&id| meta.properties(id))
        .filter(|(kind, _)| kind == b"colr")
        .map(|(_, body)| body)
        .collect();
    let nclx = colours.iter().find(|b| b.starts_with(b"nclx")).and_then(|body| {
        let mut f = Fields(&body[4..]);
        let (primaries, transfer, matrix) = (f.u16()?, f.u16()?, f.u16()?);
        Some(Signal { sample_aspect: (1, 1), full_range: f.u8()? & 0x80 != 0, primaries: primaries as u8, transfer: transfer as u8, matrix: matrix as u8 })
    });
    let icc = colours.iter().find(|b| b.starts_with(b"prof") || b.starts_with(b"rICC")).map(|b| b[4..].to_vec());

    let mut size = color.size;
    let mut transforms = Vec::new();
    for (kind, body) in chain.iter().rev().flat_map(|&id| meta.properties(id)) {
        let mut f = Fields(body);
        let step = match &kind {
            b"clap" => {
                let mut ratio = || -> Option<f64> {
                    let (n, d) = (f.u32()? as i32 as f64, f.u32()? as f64);
                    (d != 0.).then_some(n / d)
                };
                let (Some(w), Some(h), Some(dx), Some(dy)) = (ratio(), ratio(), ratio(), ratio()) else { continue };
                let x = (dx + (size.0 as f64 - w) / 2.).round().max(0.) as u32;
                let y = (dy + (size.1 as f64 - h) / 2.).round().max(0.) as u32;
                let (width, height) = (w.round().max(1.) as u32, h.round().max(1.) as u32);
                size = (width.min(size.0.saturating_sub(x)).max(1), height.min(size.1.saturating_sub(y)).max(1));
                Transform::Crop { x, y, width: size.0, height: size.1 }
            }
            b"irot" => {
                let turns = f.u8().unwrap_or(0) & 3;
                if turns % 2 == 1 {
                    size = (size.1, size.0);
                }
                Transform::Rotate(turns)
            }
            // Axis 0 flips top to bottom, as other readers take it.
            b"imir" => Transform::Mirror(f.u8().unwrap_or(0) & 1 == 0),
            _ => continue,
        };
        transforms.push(step);
    }
    Some(Primary { codec, color, alpha, nclx, icc, transforms })
}

/// One decoded tile as tight 4:2:0 planes of an even size: luma, then
/// interleaved chroma, each sample scaled to 16 bits.
pub(crate) struct Tile {
    pub width: u32,
    pub height: u32,
    pub luma: Vec<u16>,
    pub chroma: Vec<u16>,
}

/// A decoded coded picture: luma rows of `stride` samples, then half as
/// many rows of interleaved chroma, each sample scaled to 16 bits.
pub(crate) struct Planes {
    /// What the picture shows of the planes, from their top left.
    pub width: u32,
    pub height: u32,
    pub stride: usize,
    pub luma: Vec<u16>,
    pub chroma: Vec<u16>,
    /// Colours the coded stream gives.
    pub signal: Signal,
    /// HDR the decoder has already tone mapped to SDR BT.709.
    pub tone_mapped: bool,
}

impl Coded {
    /// The decoded tiles, rows first, put together and cut to the picture's
    /// size.
    pub(crate) fn stitch(&self, tiles: Vec<Option<Tile>>, signal: Signal) -> Result<Planes> {
        let missing = || Error::Unsupported("the decoder gave no picture for a tile".into());
        let (tw, th) = tiles.first().and_then(|t| t.as_ref()).map(|t| (t.width as usize, t.height as usize)).ok_or_else(missing)?;
        if tw % 2 != 0 || th % 2 != 0 || tw == 0 || th == 0 {
            return Err(Error::Unsupported("odd-sized tiles".into()));
        }
        let (columns, rows) = (self.grid.0 as usize, self.grid.1 as usize);
        let (stride, canvas_h) = (columns * tw, rows * th);
        if (stride * canvas_h) as u64 > crate::image::MAX_PIXELS {
            return Err(Error::Unsupported(format!("a {stride}x{canvas_h} picture")));
        }
        let mut luma = vec![0u16; stride * canvas_h];
        let mut chroma = vec![0x8000u16; stride * canvas_h / 2];
        for (n, tile) in tiles.iter().enumerate() {
            let tile = tile.as_ref().ok_or_else(missing)?;
            if (tile.width as usize, tile.height as usize) != (tw, th) {
                return Err(Error::Unsupported("tiles of different sizes".into()));
            }
            let (x0, y0) = ((n % columns) * tw, (n / columns) * th);
            for row in 0..th {
                luma[(y0 + row) * stride + x0..][..tw].copy_from_slice(&tile.luma[row * tw..][..tw]);
            }
            for row in 0..th / 2 {
                chroma[(y0 / 2 + row) * stride + x0..][..tw].copy_from_slice(&tile.chroma[row * tw..][..tw]);
            }
        }
        // Decoders give even sizes: the item's own size cuts the extra off.
        let (width, height) = match self.size {
            (0, _) | (_, 0) => (stride as u32, canvas_h as u32),
            (w, h) => (w.min(stride as u32), h.min(canvas_h as u32)),
        };
        Ok(Planes { width, height, stride, luma, chroma, signal, tone_mapped: false })
    }
}

/// The primary picture in sRGB, with its transparency, turned and cut as
/// the file says, from its coded pictures as `decode` gives them.
pub(crate) fn picture(primary: &Primary, decode: &mut dyn FnMut(&Coded) -> Result<Planes>) -> Result<Picture> {
    let mut color = decode(&primary.color)?;
    // An nclx box comes before what the stream says.
    let mut signal = color.signal;
    if let Some(nclx) = primary.nclx.filter(|_| !color.tone_mapped) {
        signal.full_range = nclx.full_range;
        for (to, from) in [(&mut signal.matrix, nclx.matrix), (&mut signal.primaries, nclx.primaries), (&mut signal.transfer, nclx.transfer)] {
            if from != 2 {
                *to = from;
            }
        }
    }
    // Unspecified means BT.601, as for JPEG.
    if signal.matrix == 2 {
        signal.matrix = 6;
    }
    let hdr = matches!(signal.transfer, 16 | 18) && !color.tone_mapped;
    if hdr {
        // Tone mapped to SDR BT.709, as HDR video is for showing.
        let rows = color.luma.len() / color.stride;
        let p010: Vec<u16> = color.luma.iter().chain(&color.chroma).copied().collect();
        let sdr = crate::frame::tone_map(&p010, color.stride, rows, signal.transfer == 18, signal.full_range);
        let (luma, chroma) = sdr.split_at(color.stride * rows);
        color.luma = luma.iter().map(|&v| (v as u16) << 8).collect();
        color.chroma = chroma.iter().map(|&v| (v as u16) << 8).collect();
        signal = Signal { primaries: 1, transfer: 1, matrix: 1, full_range: false, ..signal };
    }
    let mut picture = to_bgra(&color, signal.matrix, signal.full_range);
    match &primary.icc {
        Some(icc) if !hdr && !color.tone_mapped => picture.convert_profile(icc)?,
        _ => to_srgb(&mut picture, signal),
    }
    // A picture whose alpha can't be decoded still shows, opaque.
    if let Some(alpha) = primary.alpha.as_ref().and_then(|coded| decode(coded).ok()) {
        let (w, h) = (picture.width as usize, picture.height as usize);
        let (aw, ah) = (alpha.width as usize, alpha.height as usize);
        for y in 0..h {
            for x in 0..w {
                let v = alpha.luma[(y * ah / h) * alpha.stride + x * aw / w] as f32 / 256.;
                let a = if alpha.signal.full_range { v } else { (v - 16.) * 255. / 219. };
                picture.pixels[(y * w + x) * 4 + 3] = a.round().clamp(0., 255.) as u8;
            }
        }
    }
    for &step in &primary.transforms {
        picture = match step {
            Transform::Crop { x, y, width, height } => picture.cropped(x, y, width, height),
            Transform::Rotate(turns) => picture.rotated((4 - turns as u32) % 4),
            Transform::Mirror(false) => picture.mirrored(),
            Transform::Mirror(true) => picture.rotated(2).mirrored(),
        };
    }
    Ok(picture)
}

/// The NAL length size and parameter sets of an `hvcC` record.
pub(crate) fn hvcc_units(record: &[u8]) -> Option<(usize, Vec<&[u8]>)> {
    let length_size = (*record.get(21)? & 3) as usize + 1;
    let mut units = Vec::new();
    let mut at = 23;
    for _ in 0..*record.get(22)? {
        let count = u16::from_be_bytes(record.get(at + 1..at + 3)?.try_into().ok()?) as usize;
        at += 3;
        for _ in 0..count {
            let size = u16::from_be_bytes(record.get(at..at + 2)?.try_into().ok()?) as usize;
            units.push(record.get(at + 2..at + 2 + size)?);
            at += 2 + size;
        }
    }
    (length_size != 3).then_some((length_size, units))
}

/// The planes as BGRA, chroma upsampled bilinearly from its centre-sited
/// samples.
fn to_bgra(planes: &Planes, matrix: u8, full_range: bool) -> Picture {
    let (kr, kb) = match matrix {
        1 => (0.2126, 0.0722),
        4 => (0.30, 0.11),
        7 => (0.212, 0.087),
        9 | 10 => (0.2627, 0.0593),
        _ => (0.299, 0.114),
    };
    let kg = 1. - kr - kb;
    let (y_scale, y_offset, c_scale) = if full_range { (1., 0., 1.) } else { (255. / 219., 16., 255. / 224.) };
    let (r_v, g_u, g_v, b_u) =
        (2. * (1. - kr) * c_scale, 2. * kb * (1. - kb) / kg * c_scale, 2. * kr * (1. - kr) / kg * c_scale, 2. * (1. - kb) * c_scale);
    let (w, h, stride) = (planes.width as usize, planes.height as usize, planes.stride);
    let (chroma_w, chroma_h) = (stride / 2, planes.chroma.len() / stride);
    // The two chroma samples around a pixel and the nearer one's weight in quarters.
    let near = |i: usize, last: usize| if i.is_multiple_of(2) { (i / 2, (i / 2).saturating_sub(1)) } else { (i / 2, (i / 2 + 1).min(last)) };
    let mut pixels = vec![0u8; w * h * 4];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
    let band = h.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (n, rows) in pixels.chunks_mut(band * w * 4).enumerate() {
            scope.spawn(move || {
                for (dy, out) in rows.chunks_mut(w * 4).enumerate() {
                    let y = n * band + dy;
                    let (cy, oy) = near(y, chroma_h - 1);
                    for x in 0..w {
                        let (cx, ox) = near(x, chroma_w - 1);
                        let at = |row: usize, column: usize, c: usize| planes.chroma[row * stride + column * 2 + c] as f32 / 256.;
                        let sample =
                            |c| (9. * at(cy, cx, c) + 3. * at(cy, ox, c) + 3. * at(oy, cx, c) + at(oy, ox, c)) / 16. - 128.;
                        let (u, v) = (sample(0), sample(1));
                        let l = (planes.luma[y * stride + x] as f32 / 256. - y_offset) * y_scale;
                        let pixel = |value: f32| value.round().clamp(0., 255.) as u8;
                        out[x * 4..][..4].copy_from_slice(&[pixel(l + b_u * u), pixel(l - g_u * u - g_v * v), pixel(l + r_v * v), 255]);
                    }
                }
            });
        }
    });
    Picture { width: planes.width, height: planes.height, pixels }
}

/// Display P3 and BT.2020 colours onto sRGB's primaries.
fn to_srgb(picture: &mut Picture, signal: Signal) {
    let m = match signal.primaries {
        12 => [[1.2249, -0.2247, 0.], [-0.0420, 1.0419, 0.], [-0.0197, -0.0786, 1.0979]],
        9 => [[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]],
        _ => return,
    };
    let srgb = |e: f32| if e <= 0.04045 { e / 12.92 } else { ((e + 0.055) / 1.055).powf(2.4) };
    let bt709 = |e: f32| if e < 0.081 { e / 4.5 } else { ((e + 0.099) / 1.099).powf(1. / 0.45) };
    let linear: Vec<f32> = (0..256).map(|i| if signal.transfer == 13 { srgb(i as f32 / 255.) } else { bt709(i as f32 / 255.) }).collect();
    let encode: Vec<u8> = (0..4096)
        .map(|i| {
            let l = i as f32 / 4095.;
            let e = if l <= 0.003_130_8 { l * 12.92 } else { 1.055 * l.powf(1. / 2.4) - 0.055 };
            (e * 255.).round() as u8
        })
        .collect();
    for p in picture.pixels.as_chunks_mut::<4>().0 {
        let rgb = [linear[p[2] as usize], linear[p[1] as usize], linear[p[0] as usize]];
        let out = m.map(|row| encode[((row[0] * rgb[0] + row[1] * rgb[1] + row[2] * rgb[2]).clamp(0., 1.) * 4095.).round() as usize]);
        (p[2], p[1], p[0]) = (out[0], out[1], out[2]);
    }
}

/// Smallest side encoders take; smaller pictures are padded.
pub(crate) const MIN_SIDE: u32 = 256;
/// Largest side the GPU encoders take.
pub(crate) const MAX_SIDE: u32 = 8192;

/// Quality 1 to 100 onto the codec's quantizer, about as JPEG's scale looks.
pub(crate) fn quantizer(codec: VideoCodec, quality: u8) -> u8 {
    let lost = 100 - quality.clamp(1, 100) as u32;
    match codec {
        VideoCodec::Av1 => (20 + lost * 22 / 10).min(250) as u8,
        _ => (10 + lost * 4 / 10).min(51) as u8,
    }
}

/// The picture, or its alpha as luma, as NV12 in BT.709 limited range,
/// padded to `coded` by repeating the edges.
pub(crate) fn nv12(picture: &Picture, coded: (u32, u32), alpha: bool) -> Vec<u8> {
    let (w, h) = (picture.width as usize, picture.height as usize);
    let (cw, ch) = (coded.0 as usize, coded.1 as usize);
    let at = |x: usize, y: usize| {
        let i = (y.min(h - 1) * w + x.min(w - 1)) * 4;
        let p = &picture.pixels[i..i + 4];
        (p[2] as f32, p[1] as f32, p[0] as f32, p[3] as f32)
    };
    let mut out = vec![128u8; cw * ch * 3 / 2];
    for y in 0..ch {
        for x in 0..cw {
            let (r, g, b, a) = at(x, y);
            let luma = if alpha { a } else { 0.2126 * r + 0.7152 * g + 0.0722 * b };
            out[y * cw + x] = (16.0 + luma * 219.0 / 255.0).round() as u8;
        }
    }
    if !alpha {
        let uv = &mut out[cw * ch..];
        for y in 0..ch / 2 {
            for x in 0..cw / 2 {
                let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let p = at(2 * x + dx, 2 * y + dy);
                    (r, g, b) = (r + p.0 / 4.0, g + p.1 / 4.0, b + p.2 / 4.0);
                }
                let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let cb = (b - luma) / 1.8556;
                let cr = (r - luma) / 1.5748;
                uv[y * cw + 2 * x] = (128.0 + cb * 224.0 / 255.0).round().clamp(0.0, 255.0) as u8;
                uv[y * cw + 2 * x + 1] = (128.0 + cr * 224.0 / 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_in_limited_range() {
        let white = Picture { width: 2, height: 2, pixels: vec![255; 16] };
        let planes = nv12(&white, (2, 2), false);
        assert_eq!(planes, [235, 235, 235, 235, 128, 128]);
        let red = Picture { width: 2, height: 2, pixels: [0, 0, 255, 255].repeat(4) };
        let planes = nv12(&red, (2, 2), false);
        // BT.709 red: Y 63, Cb 102, Cr 240.
        assert_eq!((planes[0], planes[4], planes[5]), (63, 102, 240));
        let clear = Picture { width: 1, height: 1, pixels: vec![9, 9, 9, 0] };
        assert_eq!(nv12(&clear, (2, 2), true), [16, 16, 16, 16, 128, 128]);
    }

    fn find(data: &[u8], kind: &[u8; 4]) -> Option<usize> {
        data.windows(4).position(|w| w == kind)
    }

    #[test]
    fn items_point_at_their_data() {
        let color = Item { config: vec![0x81, 0, 0, 0], data: b"COLORDATA".to_vec(), coded: (64, 64) };
        let alpha = Item { config: vec![0x81, 0, 0, 0], data: b"ALPHA".to_vec(), coded: (64, 64) };
        let file = write(VideoCodec::Av1, &color, Some(&alpha), (63, 61));
        let iloc = find(&file, b"iloc").unwrap();
        // Item 1's extent: offset then length, after version, sizes and the item header.
        let at = iloc + 4 + 4 + 2 + 2 + 6;
        let offset = u32::from_be_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        let length = u32::from_be_bytes(file[at + 4..at + 8].try_into().unwrap()) as usize;
        assert_eq!(&file[offset..offset + length], b"COLORDATA");
        let at = at + 8 + 6;
        let offset = u32::from_be_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        assert_eq!(&file[offset..offset + 5], b"ALPHA");
        assert!(find(&file, b"clap").is_some() && find(&file, b"auxl").is_some());
        assert_eq!(&file[4..8], b"ftyp");
    }

    #[test]
    fn reads_what_it_writes() {
        let color = Item { config: vec![0x81, 0, 0, 0], data: b"COLORDATA".to_vec(), coded: (64, 64) };
        let alpha = Item { config: vec![0x81, 0, 0, 0], data: b"ALPHA".to_vec(), coded: (64, 64) };
        let file = write(VideoCodec::Av1, &color, Some(&alpha), (63, 61));
        let primary = read(&file).unwrap();
        assert_eq!(primary.codec, VideoCodec::Av1);
        assert_eq!((primary.color.tiles, primary.color.grid, primary.color.size), (vec![b"COLORDATA".to_vec()], (1, 1), (64, 64)));
        assert_eq!(primary.color.config, [0x81, 0, 0, 0]);
        assert_eq!(primary.alpha.unwrap().tiles, [b"ALPHA".to_vec()]);
        assert_eq!(primary.transforms, [Transform::Crop { x: 0, y: 0, width: 63, height: 61 }]);
        let nclx = primary.nclx.unwrap();
        assert_eq!((nclx.primaries, nclx.transfer, nclx.matrix, nclx.full_range), (1, 13, 1, false));
    }
}
