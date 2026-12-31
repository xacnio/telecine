//! TIFF's LZW (TIFF 6.0 section 13), the older variant with codes low bit
//! first, and PackBits (section 9).

const CLEAR: u32 = 256;
const END: u32 = 257;
const FIRST: usize = 258;
/// Codes 0 to 4095 fit in 12 bits.
const CODES: usize = 4096;

/// Code width for a table whose next free code is `next`.
fn width(next: usize) -> u32 {
    match next {
        0..512 => 9,
        512..1024 => 10,
        1024..2048 => 11,
        _ => 12,
    }
}

/// LZW data, at most `limit` bytes of it. A stream that ends without its
/// end code gives what it has.
pub(super) fn decode(data: &[u8], limit: usize) -> Result<Vec<u8>, &'static str> {
    // Streams written before TIFF 6.0 put the first bit lowest and widen
    // codes one code later; they start with a clear code that shows it.
    let old = data.len() >= 2 && data[0] == 0 && data[1] & 1 == 1;
    let early = usize::from(!old);
    let byte = |i: usize| data.get(i).copied().unwrap_or(0) as u32;
    let total = data.len() * 8;
    let mut out = Vec::with_capacity(limit);
    // Where each code's string was last written in `out`, and its length.
    let mut spans = vec![(0usize, 0usize); CODES];
    let mut next = FIRST;
    let mut prev: Option<(usize, usize)> = None;
    let mut pos = 0;
    while out.len() < limit {
        let w = width(next + early);
        if pos + w as usize > total {
            break;
        }
        let at = pos >> 3;
        let code = if old {
            let v = byte(at) | byte(at + 1) << 8 | byte(at + 2) << 16;
            (v >> (pos & 7)) & ((1 << w) - 1)
        } else {
            let v = byte(at) << 16 | byte(at + 1) << 8 | byte(at + 2);
            (v >> (24 - (pos & 7) as u32 - w)) & ((1 << w) - 1)
        };
        pos += w as usize;
        if code == CLEAR {
            next = FIRST;
            prev = None;
            continue;
        }
        if code == END {
            break;
        }
        let start = out.len();
        let code = code as usize;
        let len = if code < 256 {
            out.push(code as u8);
            1
        } else if code < next {
            let (s, l) = spans[code];
            out.extend_from_within(s..s + l);
            l
        } else if code == next {
            let (s, l) = prev.ok_or("an LZW code not yet defined")?;
            out.extend_from_within(s..s + l);
            out.push(out[s]);
            l + 1
        } else {
            return Err("an LZW code not yet defined");
        };
        if let Some((s, l)) = prev
            && next < CODES
        {
            spans[next] = (s, l + 1);
            next += 1;
        }
        prev = Some((start, len));
    }
    out.truncate(limit);
    Ok(out)
}

/// `data` as LZW codes, first bit highest, as TIFF 6.0 writes them.
pub(super) fn encode(data: &[u8]) -> Vec<u8> {
    encode_with(data, false)
}

/// Bits of the hash table that finds a string's code.
const HASH_BITS: u32 = 14;

fn encode_with(data: &[u8], old: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 2 + 16);
    let (mut acc, mut used) = (0u64, 0u32);
    let mut put = |code: u32, w: u32, out: &mut Vec<u8>| {
        if old {
            acc |= (code as u64) << used;
            used += w;
            while used >= 8 {
                out.push(acc as u8);
                acc >>= 8;
                used -= 8;
            }
        } else {
            acc = acc << w | code as u64;
            used += w;
            while used >= 8 {
                out.push((acc >> (used - 8)) as u8);
                used -= 8;
            }
            acc &= (1 << used) - 1;
        }
    };
    let late = usize::from(old);
    // A string is its prefix's code and one byte more; the table keys them
    // with a generation, so a clear needs no wiping.
    let mut keys = vec![0u32; 1 << HASH_BITS];
    let mut values = vec![0u16; 1 << HASH_BITS];
    let mut generation = 1u32;
    let slot = |key: u32| (key.wrapping_mul(0x9e37_79b1) >> (32 - HASH_BITS)) as usize;
    let mut next = FIRST;
    put(CLEAR, 9, &mut out);
    let mut current: Option<u32> = None;
    for &b in data {
        let Some(prefix) = current else {
            current = Some(b as u32);
            continue;
        };
        let key = prefix << 8 | b as u32;
        let tagged = generation << 20 | key;
        let mut i = slot(key);
        loop {
            if keys[i] == tagged {
                current = Some(values[i] as u32);
                break;
            }
            if keys[i] >> 20 != generation {
                put(prefix, width(next - late), &mut out);
                keys[i] = tagged;
                values[i] = next as u16;
                next += 1;
                current = Some(b as u32);
                if next == CODES - 2 {
                    put(CLEAR, width(next - late), &mut out);
                    next = FIRST;
                    generation += 1;
                    if generation == 1 << 12 {
                        keys.fill(0);
                        generation = 1;
                    }
                }
                break;
            }
            i = (i + 1) & ((1 << HASH_BITS) - 1);
        }
    }
    if let Some(code) = current {
        put(code, width(next - late), &mut out);
        next += 1;
    }
    put(END, width(next - late), &mut out);
    put(0, 7, &mut out);
    out
}

/// PackBits data, at most `limit` bytes of it.
pub(super) fn unpack_bits(data: &[u8], limit: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(limit);
    let mut i = 0;
    while i < data.len() && out.len() < limit {
        let n = data[i] as i8;
        i += 1;
        if n >= 0 {
            let run = &data[i..data.len().min(i + n as usize + 1)];
            out.extend_from_slice(run);
            i += run.len();
        } else if n != -128 {
            let Some(&b) = data.get(i) else { break };
            i += 1;
            out.resize(out.len() + (1 - n as isize) as usize, b);
        }
    }
    out.truncate(limit);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as u8
            })
            .collect()
    }

    #[test]
    fn lzw_round_trips() {
        let smooth: Vec<u8> = (0..300_000u32).map(|i| ((i / 7) % 251) as u8 ^ ((i / 3000) as u8 & 3)).collect();
        for data in [vec![], vec![9], vec![0; 100_000], noise(50_000, 3), noise(40, 5).repeat(2000), smooth] {
            for old in [false, true] {
                let packed = encode_with(&data, old);
                assert_eq!(decode(&packed, data.len()).unwrap(), data, "{} bytes, old {old}", data.len());
            }
        }
        // The new style starts with the clear code, first bit highest.
        assert_eq!(encode(b"ab")[0], 0x80);
    }

    #[test]
    fn lzw_stops_at_the_limit_and_on_bad_codes() {
        let data = noise(20, 1).repeat(500);
        let packed = encode(&data);
        assert_eq!(decode(&packed, 1000).unwrap(), data[..1000]);
        for cut in 0..packed.len() {
            let got = decode(&packed[..cut], data.len()).unwrap_or_default();
            assert!(data.starts_with(&got));
        }
        // A code past the table's end.
        assert!(decode(&[0x80, 0x7f, 0xf0], 100).is_err());
        let flips = noise(4000, 9);
        for k in 0..2000 {
            let mut bad = packed.clone();
            let at = flips[2 * k] as usize * 7 % bad.len();
            bad[at] ^= 1 << (flips[2 * k + 1] % 8);
            let _ = decode(&bad, data.len());
        }
    }

    #[test]
    fn packbits() {
        // The example in TIFF 6.0 section 9.
        let packed = [0xfe, 0xaa, 0x02, 0x80, 0x00, 0x2a, 0xfd, 0xaa, 0x03, 0x80, 0x00, 0x2a, 0x22, 0xf7, 0xaa];
        let want = [
            0xaa, 0xaa, 0xaa, 0x80, 0x00, 0x2a, 0xaa, 0xaa, 0xaa, 0xaa, 0x80, 0x00, 0x2a, 0x22, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa,
            0xaa, 0xaa, 0xaa,
        ];
        assert_eq!(unpack_bits(&packed, 100), want);
        assert_eq!(unpack_bits(&packed, 5), want[..5]);
        assert_eq!(unpack_bits(&[0x05, 1, 2], 100), [1, 2]);
        assert_eq!(unpack_bits(&[0x80, 0xff], 100), Vec::<u8>::new());
    }
}
