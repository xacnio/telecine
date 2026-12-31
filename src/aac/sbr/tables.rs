//! SBR and PS values the table generator does not produce, each with its source. Most come from
//! 3GPP TDoc SP-040428 (TS 26.401 V1.0.0), whose attachment holds the decoder text of the PS tool
//! (clauses 8.4 to 8.6, annexes 8.A and 8.B); its clause and table numbers are cited. The start
//! offsets come from the 3GPP TS 26.410 reference code and libxaac. The rest is in `tables_gen.rs`.
//!
//! Start offsets above 48 kHz: libxaac, Copyright (C) 2018 The Android Open Source Project,
//! Licensed under the Apache License, Version 2.0.
#![allow(clippy::excessive_precision)]

pub(crate) use super::tables_gen::*;

/// Start band offsets by SBR rate: 16, 22.05, 24, 32, 44.1 to 64, above 64 kHz. Rows 16 to 48 kHz
/// are those of 3GPP TS 26.410 (getStartFreq in the encoder's freq_sca.c; the decoder's
/// sbr_start_freq tables give the same k0). That code stops at 48 kHz; the use of the 44.1 kHz
/// row for 64 kHz and the last row (88.2 and 96 kHz) are those of libxaac (ixheaacd_freq_sca.c,
/// ixheaacd_calc_start_band).
pub(crate) const START_OFFSETS: [[i8; 16]; 6] = [
    [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7],
    [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13],
    [-5, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16],
    [-6, -4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16],
    [-4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20],
    [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20, 24],
];

/// IID values in dB, default quantization (SP-040428, Table 8.3).
pub(crate) const IID_COARSE: [f32; 15] = [-25., -18., -14., -10., -7., -4., -2., 0., 2., 4., 7., 10., 14., 18., 25.];

/// 2-band hybrid filter prototype for QMF bands 1 and 2, first seven of 13 symmetric taps
/// (SP-040428, Table 8.11).
pub(crate) const PROTO_2_20: [f32; 7] = [0.0, 0.01899487526049, 0.0, -0.07293139167538, 0.0, 0.30596630545168, 0.5];

/// PS codebook: IID, frequency differential, default quantization. Values -14..=14, indexed by value + 14.
/// SP-040428, Table 8.B.4.
#[rustfmt::skip]
pub(crate) const PS_IID_DF: [(u32, u8); 29] = [
    (0x1fffb, 17), (0x1fffc, 17), (0x1fffd, 17), (0x1fffa, 17), (0x0fffc, 16), (0x07ffc, 15),
    (0x01ffd, 13), (0x003fe, 10), (0x001fe,  9), (0x0007e,  7), (0x0003c,  6), (0x0001d,  5),
    (0x0000d,  4), (0x00005,  3), (0x00000,  1), (0x00004,  3), (0x0000c,  4), (0x0001c,  5),
    (0x0003d,  6), (0x0003e,  6), (0x000fe,  8), (0x007fe, 11), (0x01ffc, 13), (0x03ffc, 14),
    (0x03ffd, 14), (0x07ffd, 15), (0x1fffe, 17), (0x3fffe, 18), (0x3ffff, 18),
];
/// PS codebook: IID, time differential, default quantization. Values -14..=14, indexed by value + 14.
/// SP-040428, Table 8.B.4.
#[rustfmt::skip]
pub(crate) const PS_IID_DT: [(u32, u8); 29] = [
    (0x7fff9, 19), (0x7fffa, 19), (0x7fffb, 19), (0xffff8, 20), (0xffff9, 20), (0xffffa, 20),
    (0x1fffd, 17), (0x07ffe, 15), (0x00ffe, 12), (0x003fe, 10), (0x000fe,  8), (0x0003e,  6),
    (0x0000e,  4), (0x00002,  2), (0x00000,  1), (0x00006,  3), (0x0001e,  5), (0x0007e,  7),
    (0x001fe,  9), (0x007fe, 11), (0x01ffe, 13), (0x03ffe, 14), (0x1fffc, 17), (0x7fff8, 19),
    (0xffffb, 20), (0xffffc, 20), (0xffffd, 20), (0xffffe, 20), (0xfffff, 20),
];
/// PS codebook: IID, frequency differential, fine quantization. Values -30..=30, indexed by value + 30.
/// SP-040428, Table 8.B.3.
#[rustfmt::skip]
pub(crate) const PS_IID_FINE_DF: [(u32, u8); 61] = [
    (0x1feb4, 18), (0x1feb5, 18), (0x1fd76, 18), (0x1fd77, 18), (0x1fd74, 18), (0x1fd75, 18),
    (0x1fe8a, 18), (0x1fe8b, 18), (0x1fe88, 18), (0x0fe80, 17), (0x1feb6, 18), (0x0fe82, 17),
    (0x0feb8, 17), (0x07f42, 16), (0x07fae, 16), (0x03faf, 15), (0x01fd1, 14), (0x01fe9, 14),
    (0x00fe9, 13), (0x007ea, 12), (0x007fb, 12), (0x003fb, 11), (0x001fb, 10), (0x001ff, 10),
    (0x0007c,  8), (0x0003c,  7), (0x0001c,  6), (0x0000c,  5), (0x00000,  4), (0x00001,  3),
    (0x00001,  1), (0x00002,  3), (0x00001,  4), (0x0000d,  5), (0x0001d,  6), (0x0003d,  7),
    (0x0007d,  8), (0x000fc,  9), (0x001fc, 10), (0x003fc, 11), (0x003f4, 11), (0x007eb, 12),
    (0x00fea, 13), (0x01fea, 14), (0x01fd6, 14), (0x03fd0, 15), (0x07faf, 16), (0x07f43, 16),
    (0x0feb9, 17), (0x0fe83, 17), (0x1feb7, 18), (0x0fe81, 17), (0x1fe89, 18), (0x1fe8e, 18),
    (0x1fe8f, 18), (0x1fe8c, 18), (0x1fe8d, 18), (0x1feb2, 18), (0x1feb3, 18), (0x1feb0, 18),
    (0x1feb1, 18),
];
/// PS codebook: IID, time differential, fine quantization. Values -30..=30, indexed by value + 30.
/// SP-040428, Table 8.B.3.
#[rustfmt::skip]
pub(crate) const PS_IID_FINE_DT: [(u32, u8); 61] = [
    (0x04ed4, 16), (0x04ed5, 16), (0x04ece, 16), (0x04ecf, 16), (0x04ecc, 16), (0x04ed6, 16),
    (0x04ed8, 16), (0x04f46, 16), (0x04f60, 16), (0x02718, 15), (0x02719, 15), (0x02764, 15),
    (0x02765, 15), (0x0276d, 15), (0x027b1, 15), (0x013b7, 14), (0x013d6, 14), (0x009c7, 13),
    (0x009e9, 13), (0x009ed, 13), (0x004ee, 12), (0x004f7, 12), (0x00278, 11), (0x00139, 10),
    (0x0009a,  9), (0x0009f,  9), (0x00020,  7), (0x00011,  6), (0x0000a,  5), (0x00003,  3),
    (0x00001,  1), (0x00000,  2), (0x0000b,  5), (0x00012,  6), (0x00021,  7), (0x0004c,  8),
    (0x0009b,  9), (0x0013a, 10), (0x00279, 11), (0x00270, 11), (0x004ef, 12), (0x004e2, 12),
    (0x009ea, 13), (0x009d8, 13), (0x013d7, 14), (0x013d0, 14), (0x027b2, 15), (0x027a2, 15),
    (0x0271a, 15), (0x0271b, 15), (0x04f66, 16), (0x04f67, 16), (0x04f61, 16), (0x04f47, 16),
    (0x04ed9, 16), (0x04ed7, 16), (0x04ecd, 16), (0x04ed2, 16), (0x04ed3, 16), (0x04ed0, 16),
    (0x04ed1, 16),
];
/// PS codebook: ICC, frequency differential. Values -7..=7, indexed by value + 7.
/// SP-040428, Table 8.B.5.
#[rustfmt::skip]
pub(crate) const PS_ICC_DF: [(u32, u8); 15] = [
    (0x03fff, 14), (0x03ffe, 14), (0x00ffe, 12), (0x003fe, 10), (0x0007e,  7), (0x0001e,  5),
    (0x00006,  3), (0x00000,  1), (0x00002,  2), (0x0000e,  4), (0x0003e,  6), (0x000fe,  8),
    (0x001fe,  9), (0x007fe, 11), (0x01ffe, 13),
];
/// PS codebook: ICC, time differential. Values -7..=7, indexed by value + 7.
/// SP-040428, Table 8.B.5.
#[rustfmt::skip]
pub(crate) const PS_ICC_DT: [(u32, u8); 15] = [
    (0x03ffe, 14), (0x01ffe, 13), (0x007fe, 11), (0x001fe,  9), (0x0007e,  7), (0x0001e,  5),
    (0x00006,  3), (0x00000,  1), (0x00002,  2), (0x0000e,  4), (0x0003e,  6), (0x000fe,  8),
    (0x003fe, 10), (0x00ffe, 12), (0x03fff, 14),
];

/// PS codebooks for IPD and OPD, frequency and time differential. Values 0..=7, modulo 8.
/// SP-040428, Tables 8.B.6 and 8.B.7.
pub(crate) const PS_IPD_DF: [(u32, u8); 8] = [(0x1, 1), (0x0, 3), (0x6, 4), (0x4, 4), (0x2, 4), (0x3, 4), (0x5, 4), (0x7, 4)];
pub(crate) const PS_IPD_DT: [(u32, u8); 8] = [(0x1, 1), (0x2, 3), (0x2, 4), (0x3, 5), (0x2, 5), (0x0, 4), (0x3, 4), (0x3, 3)];
pub(crate) const PS_OPD_DF: [(u32, u8); 8] = [(0x1, 1), (0x1, 3), (0x6, 4), (0x4, 4), (0xf, 5), (0xe, 5), (0x5, 4), (0x0, 3)];
pub(crate) const PS_OPD_DT: [(u32, u8); 8] = [(0x1, 1), (0x2, 3), (0x1, 4), (0x7, 5), (0x6, 5), (0x0, 4), (0x2, 4), (0x3, 3)];

/// Hybrid filter prototypes of the 34-band configuration, first seven of 13 symmetric taps: QMF
/// band 0 (12 bands), band 1 (8 bands) and bands 2 to 4 (4 bands). SP-040428, Table 8.12.
pub(crate) const PROTO_12_34: [f32; 7] = [
    0.04081179924692, 0.03812810994926, 0.05144908135699, 0.06399831151592, 0.07428313801106, 0.08100347892914,
    0.08333333333333,
];
pub(crate) const PROTO_8_34: [f32; 7] = [
    0.01565675600122, 0.03752716391991, 0.05417891378782, 0.08417044116767, 0.10307344158036, 0.12222452249753,
    0.125,
];
pub(crate) const PROTO_4_34: [f32; 7] =
    [-0.05908211155639, -0.04871498374946, 0.0, 0.07778723915851, 0.16486303567403, 0.23279856662996, 0.25];

/// Centre frequency of the 32 hybrid subbands of the 34-band configuration, in QMF bands, for the
/// fractional delays of the decorrelator. SP-040428, Table 8.15.
#[rustfmt::skip]
pub(crate) const F_CENTER_34: [f32; 32] = [
    1. / 12., 3. / 12., 5. / 12., 7. / 12., 9. / 12., 11. / 12., 13. / 12., 15. / 12., 17. / 12., -5. / 12., -3. / 12., -1. / 12.,
    17. / 8., 19. / 8., 5. / 8., 7. / 8., 9. / 8., 11. / 8., 13. / 8., 15. / 8.,
    9. / 4., 11. / 4., 13. / 4., 7. / 4., 17. / 4., 11. / 4., 13. / 4., 15. / 4., 17. / 4., 19. / 4., 21. / 4., 15. / 4.,
];

/// Parameter band of the 32 hybrid subbands, 34-band configuration (SP-040428, Table 8.23).
/// Subbands 9 to 11 lie at negative frequencies and take conjugate phases.
#[rustfmt::skip]
pub(crate) const HYBRID_TO_PAR_34: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 6, 7, 2, 1, 0, 10, 10, 4, 5, 6, 7, 8, 9, 10, 11, 12, 9, 14, 11, 12, 13, 14, 15, 16, 13,
];

/// Parameter band of QMF bands 5..=63, 34-band configuration (SP-040428, Table 8.23).
#[rustfmt::skip]
pub(crate) const QMF_TO_PAR_34: [u8; 59] = [
    16, 17, 18, 19, 20, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 27, 28,
    28, 28, 29, 29, 29, 30, 30, 30, 31, 31, 31, 31, 32, 32, 32, 32, 33, 33, 33, 33,
    33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33,
];

