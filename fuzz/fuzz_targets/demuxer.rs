//! Any bytes as a seekable file: open, read every packet, seek and read on.

#![no_main]

use std::io::Cursor;

use libfuzzer_sys::fuzz_target;
use telecine::Demuxer;

fuzz_target!(|data: &[u8]| {
    let Ok(mut demuxer) = Demuxer::open(Cursor::new(data)) else { return };
    let _ = demuxer.duration();
    let mut count = 0;
    while let Ok(Some(packet)) = demuxer.read() {
        count += 1;
        if count == 64
            && let Some(end) = demuxer.duration()
        {
            let to = packet.pts.wrapping_mul(7).rem_euclid(end.max(1));
            if demuxer.seek(to).is_err() {
                continue;
            }
        }
        if count > 100_000 {
            break;
        }
    }
    let _ = demuxer.tracks().len();
});
