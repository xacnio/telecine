//! Any bytes as a stream that can't seek, fed in small reads.

#![no_main]

use std::io::Read;

use libfuzzer_sys::fuzz_target;
use telecine::Demuxer;

/// Hands out at most a few bytes a read, as a network would.
struct Trickle<'a>(&'a [u8]);

impl Read for Trickle<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = buf.len().min(self.0.len()).min(1 + self.0.first().copied().unwrap_or(0) as usize % 977);
        buf[..n].copy_from_slice(&self.0[..n]);
        self.0 = &self.0[n..];
        Ok(n)
    }
}

fuzz_target!(|data: &[u8]| {
    let Ok(mut demuxer) = Demuxer::new(Trickle(data)) else { return };
    let mut count = 0;
    while let Ok(Some(_)) = demuxer.read() {
        count += 1;
        if count > 100_000 {
            break;
        }
    }
    let _ = demuxer.tracks_version();
});
