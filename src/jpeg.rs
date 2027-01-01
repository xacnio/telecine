//! JPEG files (ITU-T T.81 with JFIF), read and written in Rust alone.
//! Reading takes sequential and progressive Huffman-coded frames of 8-bit
//! samples: grey, YCbCr, RGB, and Adobe's CMYK and YCCK, any sampling
//! factors, with restart markers, the Exif orientation and an ICC profile.
//! Writing is baseline YCbCr with Huffman tables made for each picture.
//! Markers and scans are in [`decode`], the writer in [`encode`].

mod dct;
mod decode;
mod encode;
mod huffman;
mod sample;
#[cfg(test)]
mod tests;

pub(crate) use decode::{components, decode, Colours, Components, Samples};
pub(crate) use encode::encode;

use crate::error::Error;

/// The natural index of each coefficient in zigzag order.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47,
    55, 62, 63,
];

/// Whether `data` starts like a JPEG file.
pub(crate) fn is_jpeg(data: &[u8]) -> bool {
    data.starts_with(&[0xff, 0xd8, 0xff])
}

fn broken(why: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("a broken JPEG file: {why}"))
}

/// Calls `f` on runs of whole `unit`s of `data`, with the index of each
/// run's first unit, on as many threads as there are cores when `data` is
/// large enough to be worth it.
fn in_parallel<T: Send>(data: &mut [T], unit: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let units = data.len() / unit.max(1);
    let threads = threads_for(std::mem::size_of_val(data)).min(units).max(1);
    if threads == 1 {
        f(0, data);
        return;
    }
    let per = units.div_ceil(threads);
    std::thread::scope(|scope| {
        for (i, run) in data.chunks_mut(per * unit).enumerate() {
            let f = &f;
            scope.spawn(move || f(i * per, run));
        }
    });
}

/// Threads worth starting for work on `bytes` bytes: one for each 64 KiB,
/// at most one for each core.
fn threads_for(bytes: usize) -> usize {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    cores.min(bytes >> 16).max(1)
}
