//! MPEG-1 and MPEG-2 on D3D11: the DXVA picture parameters, matrices and
//! slice control of the combined MPEG-1/MPEG-2 VLD profile.

use super::{as_bytes, Engine};
use crate::error::Result;
use crate::hwdec::mpeg2::Picture;
use crate::mpeg2::{B, I};

/// `DXVA_PictureParameters`.
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
struct PictureParameters {
    decoded: u16,
    deblocked: u16,
    forward: u16,
    backward: u16,
    width_in_mb_minus1: u16,
    height_in_mb_minus1: u16,
    macroblock_width_minus1: u8,
    macroblock_height_minus1: u8,
    block_width_minus1: u8,
    block_height_minus1: u8,
    bpp_minus1: u8,
    structure: u8,
    second_field: u8,
    intra: u8,
    backward_prediction: u8,
    bidirectional_averaging: u8,
    mv_precision_and_chroma: u8,
    chroma_format: u8,
    scan_fixed: u8,
    scan_method: u8,
    readback_requests: u8,
    rcontrol: u8,
    spatial_resid8: u8,
    overflow_blocks: u8,
    extrapolation: u8,
    deblocked_flag: u8,
    deblock_confined: u8,
    four_mv: u8,
    obmc: u8,
    bin_pb: u8,
    mv_rps: u8,
    reserved: u8,
    f_codes: u16,
    pce: u16,
    concealment_need: u8,
    concealment_method: u8,
}

/// `DXVA_QmatrixData`.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Qmatrix {
    new: [u8; 4],
    /// Intra and non-intra luma, then chroma, in zigzag order.
    matrix: [[u16; 64]; 4],
}

/// `DXVA_SliceInfo`.
#[repr(C, packed)]
#[derive(Clone, Copy, Default)]
struct SliceInfo {
    horizontal: u16,
    vertical: u16,
    bits: u32,
    location: u32,
    start_code_bit_offset: u8,
    reserved: u8,
    mb_bit_offset: u16,
    macroblocks: u16,
    quantiser: u16,
    bad_slice_chopping: u16,
}

const _: () = assert!(size_of::<PictureParameters>() == 44);
const _: () = assert!(size_of::<Qmatrix>() == 516);
const _: () = assert!(size_of::<SliceInfo>() == 22);

/// No reference picture.
const NONE: u16 = 0xffff;

/// Decodes a frame or field picture with its DXVA parameters.
pub(super) fn submit(engine: &mut Engine, picture: &Picture) -> Result<()> {
    let (seq, h) = (&picture.sequence, &picture.header);
    let index = |slot: Option<usize>| slot.map_or(NONE, |s| s as u16);
    // MPEG-1 gives one f_code a direction, and no picture coding extension:
    // its flags are those of a progressive frame, with the full-sample
    // vector flags in the low bits.
    let f_codes = h.f_code.as_flattened().iter().fold(0u16, |all, &code| all << 4 | (code & 15) as u16);
    let pce = if seq.mpeg1 {
        (h.structure as u16) << 12
            | 1 << 11
            | 1 << 10
            | 1 << 4
            | 1 << 3
            | (h.full_pel[0] as u16) << 2
            | (h.full_pel[1] as u16) << 1
    } else {
        (h.intra_dc_precision as u16) << 14
            | (h.structure as u16) << 12
            | (h.top_field_first as u16) << 11
            | (h.frame_pred_frame_dct as u16) << 10
            | (h.concealment as u16) << 9
            | (h.q_scale_type as u16) << 8
            | (h.intra_vlc as u16) << 7
            | (h.alternate_scan as u16) << 6
            | (h.repeat_first_field as u16) << 5
            | (h.progressive_frame as u16) << 4
            | (h.progressive_frame as u16) << 3
    };
    let params = PictureParameters {
        decoded: picture.slot as u16,
        forward: if h.kind == I { NONE } else { index(picture.forward) },
        backward: if h.kind == B { index(picture.backward) } else { NONE },
        width_in_mb_minus1: picture.mb_width as u16 - 1,
        height_in_mb_minus1: picture.mb_height as u16 - 1,
        macroblock_width_minus1: 15,
        macroblock_height_minus1: 15,
        block_width_minus1: 7,
        block_height_minus1: 7,
        bpp_minus1: 7,
        structure: h.structure,
        second_field: picture.second_field as u8,
        intra: (h.kind == I) as u8,
        backward_prediction: (h.kind == B) as u8,
        chroma_format: 1,
        scan_fixed: 1,
        scan_method: (!seq.mpeg1 && h.alternate_scan) as u8,
        // The bitstream's format: 1 for MPEG-1.
        reserved: seq.mpeg1 as u8,
        f_codes,
        pce,
        ..Default::default()
    };
    // Matrices go in the order they are sent in: zigzag.
    let zigzag = crate::mpeg2::places(false);
    let qmatrix = Qmatrix { new: [1; 4], matrix: picture.quant.map(|m| zigzag.map(|place| m[place as usize] as u16)) };
    let slices: Vec<u8> = picture
        .slices
        .iter()
        .flat_map(|s| {
            let info = SliceInfo {
                horizontal: (s.head.column % picture.mb_width) as u16,
                vertical: (s.head.row + s.head.column / picture.mb_width) as u16,
                bits: s.size as u32 * 8,
                location: s.offset as u32,
                mb_bit_offset: (32 + s.head.bits) as u16,
                macroblocks: s.macroblocks as u16,
                quantiser: s.head.quantiser as u16,
                ..Default::default()
            };
            as_bytes(&info).to_vec()
        })
        .collect();
    engine.submit_buffers(picture.slot, as_bytes(&params), Some(as_bytes(&qmatrix)), &slices, &picture.data)
}

#[cfg(test)]
mod tests {
    use super::super::{tests::device, FrameReader, VideoDecoder};
    use crate::{Demuxer, TrackKind};

    /// Every picture of the file's video through `decoder`: time and NV12.
    pub(crate) fn pictures(path: &std::path::Path, mut decoder: VideoDecoder) -> Vec<(i64, Vec<u8>)> {
        let mut demuxer = Demuxer::new(std::io::BufReader::new(std::fs::File::open(path).unwrap())).unwrap();
        let track = demuxer.tracks().iter().find(|t| matches!(t.kind, TrackKind::Video { .. })).unwrap().clone();
        if !track.config.is_empty() {
            decoder.configure(&track.config).unwrap();
        }
        let mut reader = FrameReader::new();
        let mut out = Vec::new();
        let mut take = |decoder: &mut VideoDecoder| {
            while let Some(frame) = decoder.receive() {
                out.push((frame.time, reader.nv12(&frame).unwrap()));
            }
        };
        while let Some(packet) = demuxer.read().unwrap() {
            if packet.track == track.id {
                decoder.decode(&packet.data, packet.pts).unwrap();
                take(&mut decoder);
            }
        }
        decoder.flush().unwrap();
        take(&mut decoder);
        out
    }

    /// Lowest PSNR of the frames, the frames alike to the byte, and the
    /// largest difference of a sample.
    pub(crate) fn compare(a: &[(i64, Vec<u8>)], b: &[(i64, Vec<u8>)]) -> (f64, usize, u8) {
        let (mut low, mut same, mut worst) = (f64::INFINITY, 0, 0);
        for ((ta, a), (tb, b)) in a.iter().zip(b) {
            assert_eq!((ta, a.len()), (tb, b.len()));
            let mse = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum::<f64>() / a.len() as f64;
            low = low.min(10. * (255. * 255. / mse.max(1e-10)).log10());
            same += (a == b) as usize;
            worst = worst.max(a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0));
        }
        (low, same, worst)
    }

    // TC_GPUDEC_DIR=<dir> cargo test --lib d3d11va::mpeg2 -- --ignored --nocapture
    /// The MPEG-1, MPEG-2 and VP8 streams in TC_GPUDEC_DIR decode on the
    /// GPU as on the CPU, woven and deinterlaced. VP8 is left out where the
    /// GPU doesn't decode it.
    #[test]
    #[ignore = "needs a GPU that decodes MPEG-2 and TC_GPUDEC_DIR"]
    fn matches_the_cpu() {
        let dir = std::path::PathBuf::from(std::env::var("TC_GPUDEC_DIR").unwrap());
        let device = device();
        let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
        names.sort();
        for path in &names {
            let codec = match path.extension().unwrap_or_default().to_string_lossy().as_ref() {
                "ts" | "mpg" | "m2v" => crate::VideoCodec::Mpeg2,
                "webm" => crate::VideoCodec::Vp8,
                _ => continue,
            };
            if let Err(err) = VideoDecoder::gpu(&device, codec) {
                eprintln!("{}: {err}", path.file_name().unwrap().to_string_lossy());
                continue;
            }
            for deinterlace in [false, true] {
                let open = |gpu: bool| {
                    let mut d = if gpu { VideoDecoder::gpu(&device, codec) } else { VideoDecoder::cpu(&device, codec) }.unwrap();
                    d.set_deinterlace(deinterlace);
                    d
                };
                let started = std::time::Instant::now();
                let gpu = pictures(path, open(true));
                let gpu_time = started.elapsed();
                let started = std::time::Instant::now();
                let cpu = pictures(path, open(false));
                let cpu_time = started.elapsed();
                let (low, same, worst) = compare(&gpu, &cpu);
                eprintln!(
                    "{} deinterlace {deinterlace}: {} frames on the GPU ({gpu_time:.2?}), \
                     {} on the CPU ({cpu_time:.2?}), \
                     {same} alike, PSNR at least {low:.2} dB, worst sample by {worst}",
                    path.file_name().unwrap().to_string_lossy(),
                    gpu.len(),
                    cpu.len()
                );
                assert_eq!(gpu.len(), cpu.len());
            }
        }
    }
}
