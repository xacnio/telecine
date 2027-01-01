//! FLAC frames: their headers, for finding and timing them, and decoding to
//! samples. The encoder is in [`encode`].

pub(crate) mod encode;

/// What a frame header says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Header {
    /// Samples per channel in the frame.
    pub block: u32,
    /// 0 when the stream's STREAMINFO gives it.
    pub rate: u32,
    pub channels: u16,
    /// 0 when the stream's STREAMINFO gives it.
    pub bits: u32,
    /// The frame's number, for fixed-size blocks, or its first sample's.
    pub number: u64,
    pub variable: bool,
    /// How the channels are coded: 0 to 7 independent, 8 left and side,
    /// 9 side and right, 10 mid and side.
    assignment: u8,
    /// Bytes of the header.
    pub length: usize,
}

impl Header {
    /// The first sample's number, with the fixed block size from STREAMINFO.
    pub fn first_sample(&self, fixed_block: u32) -> u64 {
        if self.variable { self.number } else { self.number * fixed_block as u64 }
    }
}

/// The STREAMINFO fields that frames may leave out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StreamInfo {
    pub min_block: u32,
    pub max_block: u32,
    pub rate: u32,
    pub channels: u16,
    pub bits: u32,
    pub samples: u64,
}

impl StreamInfo {
    /// From the 34-byte STREAMINFO body, or from `fLaC` and its metadata blocks.
    pub fn parse(config: &[u8]) -> Option<Self> {
        let body = match config.strip_prefix(b"fLaC") {
            // The first block is STREAMINFO.
            Some(blocks) => blocks.get(4..38)?,
            None => config.get(..34)?,
        };
        let packed = u64::from_be_bytes(body[10..18].try_into().ok()?);
        Some(Self {
            min_block: u16::from_be_bytes([body[0], body[1]]) as u32,
            max_block: u16::from_be_bytes([body[2], body[3]]) as u32,
            rate: (packed >> 44) as u32,
            channels: ((packed >> 41) & 7) as u16 + 1,
            bits: ((packed >> 36) & 31) as u32 + 1,
            samples: packed & ((1 << 36) - 1),
        })
    }
}

pub(crate) fn crc8(data: &[u8]) -> u8 {
    data.iter().fold(0u8, |mut crc, &b| {
        crc ^= b;
        for _ in 0..8 {
            crc = if crc & 0x80 != 0 { crc << 1 ^ 0x07 } else { crc << 1 };
        }
        crc
    })
}

pub(crate) fn crc16(data: &[u8]) -> u16 {
    data.iter().fold(0u16, |mut crc, &b| {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 { crc << 1 ^ 0x8005 } else { crc << 1 };
        }
        crc
    })
}

/// The header at the start of `data`, if it is one and its CRC is right.
pub(crate) fn header(data: &[u8]) -> Option<Header> {
    if data.len() < 6 || data[0] != 0xff || data[1] & 0xfe != 0xf8 {
        return None;
    }
    let variable = data[1] & 1 == 1;
    let (block_code, rate_code) = (data[2] >> 4, data[2] & 15);
    let (assignment, bits_code) = (data[3] >> 4, (data[3] >> 1) & 7);
    if block_code == 0 || rate_code == 15 || assignment > 10 || bits_code == 3 || data[3] & 1 != 0 {
        return None;
    }
    // The frame or sample number, coded like UTF-8 up to 36 bits.
    let lead = data[4];
    let extra = match lead.leading_ones() {
        0 => 0,
        n @ 2..=7 => n as usize - 1,
        _ => return None,
    };
    if extra > 5 + variable as usize {
        return None;
    }
    let mut number = (lead & (0x7f >> (extra + (extra > 0) as usize))) as u64;
    let mut at = 5;
    for _ in 0..extra {
        let b = *data.get(at)?;
        if b & 0xc0 != 0x80 {
            return None;
        }
        number = number << 6 | (b & 0x3f) as u64;
        at += 1;
    }
    let block = match block_code {
        1 => 192,
        2..=5 => 576 << (block_code - 2),
        6 => {
            at += 1;
            *data.get(at - 1)? as u32 + 1
        }
        7 => {
            at += 2;
            u16::from_be_bytes([*data.get(at - 2)?, *data.get(at - 1)?]) as u32 + 1
        }
        _ => 256 << (block_code - 8),
    };
    let rate = match rate_code {
        0 => 0,
        1 => 88_200,
        2 => 176_400,
        3 => 192_000,
        4 => 8_000,
        5 => 16_000,
        6 => 22_050,
        7 => 24_000,
        8 => 32_000,
        9 => 44_100,
        10 => 48_000,
        11 => 96_000,
        12 => {
            at += 1;
            *data.get(at - 1)? as u32 * 1000
        }
        13 | 14 => {
            at += 2;
            let v = u16::from_be_bytes([*data.get(at - 2)?, *data.get(at - 1)?]) as u32;
            if rate_code == 13 { v } else { v * 10 }
        }
        _ => return None,
    };
    let bits = [0, 8, 12, 0, 16, 20, 24, 32][bits_code as usize];
    if crc8(data.get(..at)?) != *data.get(at)? {
        return None;
    }
    let channels = if assignment < 8 { assignment as u16 + 1 } else { 2 };
    Some(Header { block, rate, channels, bits, number, variable, assignment, length: at + 1 })
}

/// A frame header up to and with its CRC-8: frame `number` of a fixed-block
/// stream, `block` samples per channel, `assignment` as in [`Header`].
pub(crate) fn frame_header(number: u64, block: usize, rate: u32, assignment: u8, bits: u32) -> Vec<u8> {
    let block = block.clamp(1, 65536);
    let (block_code, block_bytes): (u8, Vec<u8>) = match block {
        192 => (1, Vec::new()),
        576 | 1152 | 2304 | 4608 => (2 + (block / 576).trailing_zeros() as u8, Vec::new()),
        _ if block.is_power_of_two() && block >= 256 => (8 + (block / 256).trailing_zeros() as u8, Vec::new()),
        1..=256 => (6, vec![(block - 1) as u8]),
        _ => (7, ((block - 1) as u16).to_be_bytes().to_vec()),
    };
    // The rate is spelled out: some readers take a frame that leaves it to
    // STREAMINFO for a change of format.
    const RATES: [(u32, u8); 11] = [
        (88_200, 1),
        (176_400, 2),
        (192_000, 3),
        (8_000, 4),
        (16_000, 5),
        (22_050, 6),
        (24_000, 7),
        (32_000, 8),
        (44_100, 9),
        (48_000, 10),
        (96_000, 11),
    ];
    let (rate_code, rate_bytes): (u8, Vec<u8>) = match RATES.iter().find(|(r, _)| *r == rate) {
        Some(&(_, code)) => (code, Vec::new()),
        None if rate.is_multiple_of(1000) && rate / 1000 <= 255 => (12, vec![(rate / 1000) as u8]),
        None if rate <= 0xffff => (13, (rate as u16).to_be_bytes().to_vec()),
        None if rate.is_multiple_of(10) && rate / 10 <= 0xffff => (14, ((rate / 10) as u16).to_be_bytes().to_vec()),
        None => (0, Vec::new()),
    };
    let bits_code = match bits {
        8 => 1,
        12 => 2,
        16 => 4,
        20 => 5,
        24 => 6,
        32 => 7,
        _ => 0,
    };
    let mut out = vec![0xff, 0xf8, block_code << 4 | rate_code, assignment << 4 | bits_code << 1];
    // The number, coded like UTF-8.
    match number {
        0..=0x7f => out.push(number as u8),
        _ => {
            let mut tail = Vec::new();
            let mut n = number;
            while n >= 1 << (6 - tail.len().min(5)) || tail.is_empty() {
                tail.push(0x80 | (n & 0x3f) as u8);
                n >>= 6;
            }
            let lead = (0xff00u16 >> (tail.len() + 1)) as u8;
            out.push(lead | n as u8);
            out.extend(tail.iter().rev());
        }
    }
    out.extend_from_slice(&block_bytes);
    out.extend_from_slice(&rate_bytes);
    out.push(crc8(&out));
    out
}

/// A frame of 16-bit samples stored as they are: frame `number` of a
/// fixed-block stream.
#[cfg(test)]
pub(crate) fn verbatim_frame(number: u64, samples: &[i16], channels: u16, rate: u32) -> Vec<u8> {
    let channels = channels.clamp(1, 8);
    let block = samples.len() / channels as usize;
    let mut out = frame_header(number, block.max(1), rate, (channels - 1) as u8, 16);
    for c in 0..channels as usize {
        // Zero padding bit, VERBATIM, no wasted bits.
        out.push(0b0000_0010);
        for frame in samples.chunks_exact(channels as usize) {
            out.extend_from_slice(&frame[c].to_be_bytes());
        }
    }
    let crc = crc16(&out);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

/// Reads bits from the most significant end.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    cache: u64,
    count: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0, cache: 0, count: 0 }
    }

    fn refill(&mut self) {
        while self.count <= 56 {
            let byte = match self.data.get(self.at) {
                Some(&b) => b,
                None => return,
            };
            self.cache |= (byte as u64) << (56 - self.count);
            self.count += 8;
            self.at += 1;
        }
    }

    /// `n` bits, at most 56.
    fn read(&mut self, n: u32) -> Option<u64> {
        if n == 0 {
            return Some(0);
        }
        if self.count < n {
            self.refill();
            if self.count < n {
                return None;
            }
        }
        let value = self.cache >> (64 - n);
        self.cache = if n == 64 { 0 } else { self.cache << n };
        self.count -= n;
        Some(value)
    }

    fn signed(&mut self, n: u32) -> Option<i64> {
        if n == 0 {
            return Some(0);
        }
        let v = self.read(n)?;
        Some(((v << (64 - n)) as i64) >> (64 - n))
    }

    /// Zero bits before the next one, which is used up.
    fn unary(&mut self) -> Option<u32> {
        let mut zeros = 0;
        loop {
            if self.count == 0 {
                self.refill();
                if self.count == 0 {
                    return None;
                }
            }
            let lead = self.cache.leading_zeros().min(self.count);
            if lead < self.count {
                zeros += lead;
                self.cache <<= lead + 1;
                self.count -= lead + 1;
                return Some(zeros);
            }
            zeros += lead;
            self.cache = 0;
            self.count = 0;
        }
    }
}

/// Decodes frames to interleaved samples in -1.0..1.0.
pub(crate) struct Decoder {
    info: StreamInfo,
    channels: Vec<Vec<i64>>,
}

impl Decoder {
    pub fn new(info: StreamInfo) -> Self {
        Self { info, channels: Vec::new() }
    }

    /// The frame's channel count and rate, and its samples appended to `out`.
    pub fn decode(&mut self, frame: &[u8], out: &mut Vec<f32>) -> Option<(u16, u32)> {
        let header = header(frame)?;
        let bits = if header.bits == 0 { self.info.bits } else { header.bits };
        let rate = if header.rate == 0 { self.info.rate } else { header.rate };
        if !(4..=32).contains(&bits) || header.block == 0 {
            return None;
        }
        let block = header.block as usize;
        let mut reader = Bits::new(&frame[header.length..]);
        self.channels.resize_with(header.channels as usize, Vec::new);
        for (i, channel) in self.channels.iter_mut().enumerate() {
            // The side channel carries one bit more.
            let side = matches!((header.assignment, i), (8, 1) | (9, 0) | (10, 1));
            channel.clear();
            subframe(&mut reader, block, bits + side as u32, channel)?;
        }
        // Wrapping, so a broken frame gives noise rather than a panic.
        match header.assignment {
            8 => {
                for i in 0..block {
                    self.channels[1][i] = self.channels[0][i].wrapping_sub(self.channels[1][i]);
                }
            }
            9 => {
                for i in 0..block {
                    self.channels[0][i] = self.channels[0][i].wrapping_add(self.channels[1][i]);
                }
            }
            10 => {
                for i in 0..block {
                    let (mid, side) = (self.channels[0][i], self.channels[1][i]);
                    let mid = mid.wrapping_shl(1) | (side & 1);
                    self.channels[0][i] = mid.wrapping_add(side) >> 1;
                    self.channels[1][i] = mid.wrapping_sub(side) >> 1;
                }
            }
            _ => {}
        }
        let scale = 1.0 / (1u64 << (bits - 1)) as f32;
        out.reserve(block * self.channels.len());
        for i in 0..block {
            for channel in &self.channels {
                out.push(channel[i] as f32 * scale);
            }
        }
        Some((header.channels, rate))
    }
}

fn subframe(reader: &mut Bits, block: usize, bits: u32, out: &mut Vec<i64>) -> Option<()> {
    if reader.read(1)? != 0 {
        return None;
    }
    let kind = reader.read(6)? as u32;
    let wasted = if reader.read(1)? == 1 { reader.unary()? + 1 } else { 0 };
    let bits = bits.checked_sub(wasted).filter(|&b| b > 0)?;
    match kind {
        0 => {
            let v = reader.signed(bits)?;
            out.resize(block, v);
        }
        1 => {
            for _ in 0..block {
                out.push(reader.signed(bits)?);
            }
        }
        8..=12 => {
            let order = (kind - 8) as usize;
            warm_up(reader, order, block, bits, out)?;
            residual(reader, block, order, out)?;
            const FIXED: [&[i64]; 5] = [&[], &[1], &[2, -1], &[3, -3, 1], &[4, -6, 4, -1]];
            predict(out, order, FIXED[order], 0);
        }
        32..=63 => {
            let order = (kind - 31) as usize;
            warm_up(reader, order, block, bits, out)?;
            let precision = reader.read(4)? as u32 + 1;
            if precision == 16 {
                return None;
            }
            let shift = reader.signed(5)?;
            if shift < 0 {
                return None;
            }
            let mut coefficients = Vec::with_capacity(order);
            for _ in 0..order {
                coefficients.push(reader.signed(precision)?);
            }
            residual(reader, block, order, out)?;
            predict(out, order, &coefficients, shift as u32);
        }
        _ => return None,
    }
    if wasted > 0 {
        for v in out.iter_mut() {
            *v = v.wrapping_shl(wasted);
        }
    }
    Some(())
}

fn warm_up(reader: &mut Bits, order: usize, block: usize, bits: u32, out: &mut Vec<i64>) -> Option<()> {
    if order > block {
        return None;
    }
    for _ in 0..order {
        out.push(reader.signed(bits)?);
    }
    Some(())
}

/// Adds the residual after the warm-up samples, still to be predicted.
fn residual(reader: &mut Bits, block: usize, order: usize, out: &mut Vec<i64>) -> Option<()> {
    let wide = match reader.read(2)? {
        0 => false,
        1 => true,
        _ => return None,
    };
    let partition_order = reader.read(4)? as u32;
    let partitions = 1usize << partition_order;
    if !block.is_multiple_of(partitions) || (block >> partition_order) < order {
        return None;
    }
    let (param_bits, escape) = if wide { (5, 31) } else { (4, 15) };
    for p in 0..partitions {
        let count = (block >> partition_order) - if p == 0 { order } else { 0 };
        let param = reader.read(param_bits)? as u32;
        if param == escape {
            let raw = reader.read(5)? as u32;
            for _ in 0..count {
                out.push(reader.signed(raw)?);
            }
        } else {
            for _ in 0..count {
                let high = reader.unary()? as u64;
                let low = reader.read(param)?;
                let v = high.wrapping_shl(param) | low;
                out.push((v >> 1) as i64 ^ (v & 1).wrapping_neg() as i64);
            }
        }
    }
    Some(())
}

/// Turns residuals after `order` warm-up samples into samples.
fn predict(samples: &mut [i64], order: usize, coefficients: &[i64], shift: u32) {
    for i in order..samples.len() {
        let mut sum = 0i64;
        for (j, &c) in coefficients.iter().enumerate() {
            sum = sum.wrapping_add(c.wrapping_mul(samples[i - 1 - j]));
        }
        samples[i] = samples[i].wrapping_add(sum >> shift);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_header() {
        // Fixed blocks of 4096 at 44.1 kHz, stereo, 16 bit, frame 0.
        let mut h = vec![0xff, 0xf8, 0xc9, 0x18, 0x00];
        h.push(crc8(&h));
        let got = header(&h).unwrap();
        assert_eq!((got.block, got.rate, got.channels, got.bits, got.number, got.length), (4096, 44_100, 2, 16, 0, 6));
        h[5] ^= 1;
        assert!(header(&h).is_none());
    }

    #[test]
    fn writes_frames_it_reads() {
        let samples: Vec<i16> = (0..300).map(|i| (i * 97 % 4000 - 2000) as i16).collect();
        for (number, rate) in [(0u64, 44_100), (5, 11_025), (127, 50_000), (128, 22_050), (3000, 96_000), (70_000, 352_800), (2_000_000, 1)] {
            let frame = verbatim_frame(number, &samples, 2, rate);
            let h = header(&frame).unwrap();
            assert_eq!((h.number, h.block, h.channels, h.bits), (number, 150, 2, 16));
            assert!(h.rate == rate || h.rate == 0);
            assert_eq!(crc16(&frame), 0);
            let mut decoder = Decoder::new(StreamInfo { rate: 44_100, ..Default::default() });
            let mut out = Vec::new();
            decoder.decode(&frame, &mut out).unwrap();
            let back: Vec<i16> = out.iter().map(|s| (s * 32768.0) as i16).collect();
            assert_eq!(back, samples);
        }
    }

    #[test]
    fn survives_noise() {
        let mut state = 7u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let samples = vec![0i16; 4096];
        let mut decoder = Decoder::new(StreamInfo { rate: 44_100, bits: 16, ..Default::default() });
        for round in 0..3000 {
            let channels = 1 + (round % 2) as u16;
            let mut frame = verbatim_frame(round, &samples[..2048 * channels as usize], channels, 44_100);
            let h = header(&frame).unwrap().length;
            for b in &mut frame[h..] {
                *b = next() as u8;
            }
            // Some rounds keep plausible subframe types up front.
            if round % 3 == 0 {
                frame[h] = [0x10, 0x12, 0x40, 0x7e][(round / 3 % 4) as usize];
            }
            let mut out = Vec::new();
            let _ = decoder.decode(&frame, &mut out);
        }
    }

    #[test]
    fn decodes_verbatim() {
        // A mono 16-bit frame of 4 samples: verbatim subframe.
        let mut frame = vec![0xff, 0xf8, 0x6a, 0x08, 0x00, 3];
        let length = frame.len();
        frame.push(crc8(&frame[..length]));
        // Block code 6 used 1 byte for size - 1 = 3: header is 7 bytes and the CRC.
        let mut bits: Vec<u8> = Vec::new();
        let mut acc = 0u64;
        let mut n = 0;
        let mut put = |v: u64, w: u32, bits: &mut Vec<u8>| {
            acc = acc << w | (v & ((1 << w) - 1));
            n += w;
            while n >= 8 {
                bits.push((acc >> (n - 8)) as u8);
                n -= 8;
            }
        };
        put(0, 1, &mut bits);
        put(1, 6, &mut bits);
        put(0, 1, &mut bits);
        for s in [100i64, -200, 32767, -32768] {
            put(s as u64, 16, &mut bits);
        }
        frame.extend_from_slice(&bits);
        let crc = crc16(&frame);
        frame.extend_from_slice(&crc.to_be_bytes());
        let mut decoder = Decoder::new(StreamInfo::default());
        let mut out = Vec::new();
        assert_eq!(decoder.decode(&frame, &mut out), Some((1, 48_000)));
        let ints: Vec<i32> = out.iter().map(|s| (s * 32768.0) as i32).collect();
        assert_eq!(ints, vec![100, -200, 32767, -32768]);
    }
}
