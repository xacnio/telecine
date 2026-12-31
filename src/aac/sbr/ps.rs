//! Parametric stereo: bitstream and the QMF domain upmix of a mono signal to stereo, after the PS
//! decoder text in 3GPP TDoc SP-040428 (TS 26.401 V1.0.0, attachment: clauses 8.4 to 8.6 and
//! annexes 8.A and 8.B). Clause and table numbers below are that text's. Both stereo band
//! configurations (20 and 34 bands), mixing procedures A and B, and IPD/OPD are supported. Where
//! the text gives constants for output rates below 32 kHz, the set for 32 kHz and up is used at
//! every rate, as in the 3GPP TS 26.410 code.

use std::sync::OnceLock;

use std::f32::consts::{FRAC_PI_4, PI, SQRT_2};

use super::Cplx;
use super::syntax::SignedVlc;
use super::tables as t;
use crate::aac::DecodeError;
use crate::aac::bits::BitReader;
use crate::aac::huffman::Vlc;

/// Up to four parameter sets per frame, plus one added when the last border ends early.
pub(crate) const MAX_PS_ENV: usize = 5;
const NUM_QMF_SLOTS: usize = 32;
/// IPD and OPD parameters per set at most (Table 8.2).
const MAX_IPD: usize = 17;

/// Parameter layout of one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PsConfig {
    /// Parameters per set: IID and ICC 10, 20 or 34, IPD and OPD 5, 11 or 17.
    pub iid_bands: usize,
    pub icc_bands: usize,
    pub ipd_bands: usize,
    pub iid_fine: bool,
    /// Mixing procedure B (icc_mode 3 to 5) instead of A.
    pub mix_b: bool,
    /// IPD and OPD parameters were sent.
    pub phase: bool,
}

impl Default for PsConfig {
    fn default() -> Self {
        Self { iid_bands: 10, icc_bands: 10, ipd_bands: 5, iid_fine: false, mix_b: false, phase: false }
    }
}

impl PsConfig {
    /// 34 stereo bands if IID or ICC has 34 parameters, else 20 (Table 8.18).
    fn is34(&self) -> bool {
        self.iid_bands == 34 || self.icc_bands == 34
    }
}

/// Persistent header fields and the last decoded parameters, for time differential coding.
#[derive(Debug, Clone)]
pub(crate) struct PsHeaderState {
    seen_header: bool,
    enable_iid: bool,
    iid_mode: u8,
    enable_icc: bool,
    icc_mode: u8,
    enable_ext: bool,
    /// A reserved IID or ICC mode was signalled: parameters cannot be read until the next header.
    reserved: bool,
    /// Layout of the last parameters, for frames that hold them.
    last: PsConfig,
    prev_iid: [i8; 34],
    prev_icc: [i8; 34],
    prev_ipd: [i8; MAX_IPD],
    prev_opd: [i8; MAX_IPD],
}

/// One frame of PS parameters, fully decoded to quantization indices.
#[derive(Debug, Clone)]
pub(crate) struct PsData {
    pub num_env: usize,
    /// Last QMF slot of each parameter set.
    pub border: [usize; MAX_PS_ENV],
    pub cfg: PsConfig,
    pub iid: [[i8; 34]; MAX_PS_ENV],
    pub icc: [[i8; 34]; MAX_PS_ENV],
    /// IPD and OPD indices 0..=7, in steps of pi/4 (Table 8.9).
    pub ipd: [[i8; MAX_IPD]; MAX_PS_ENV],
    pub opd: [[i8; MAX_IPD]; MAX_PS_ENV],
}

impl Default for PsHeaderState {
    fn default() -> Self {
        Self {
            seen_header: false,
            enable_iid: false,
            iid_mode: 0,
            enable_icc: false,
            icc_mode: 0,
            enable_ext: false,
            reserved: false,
            last: PsConfig::default(),
            prev_iid: [0; 34],
            prev_icc: [0; 34],
            prev_ipd: [0; MAX_IPD],
            prev_opd: [0; MAX_IPD],
        }
    }
}

fn par_bands(mode: u8) -> usize {
    [10, 20, 34][mode as usize % 3]
}

impl PsData {
    pub fn parse(br: &mut BitReader, st: &mut PsHeaderState) -> Result<Self, DecodeError> {
        if br.read_bit()? {
            st.seen_header = true;
            st.enable_iid = br.read_bit()?;
            if st.enable_iid {
                st.iid_mode = br.read(3)? as u8;
            }
            st.enable_icc = br.read_bit()?;
            if st.enable_icc {
                st.icc_mode = br.read(3)? as u8;
            }
            st.enable_ext = br.read_bit()?;
            st.reserved = (st.enable_iid && st.iid_mode > 5) || (st.enable_icc && st.icc_mode > 5);
        }
        let frame_class = br.read_bit()?;
        let idx = br.read(2)? as usize;
        let num_env = if frame_class { [1, 2, 3, 4][idx] } else { [0, 1, 2, 4][idx] };
        let mut border = [0usize; MAX_PS_ENV];
        if frame_class {
            for b in &mut border[..num_env] {
                *b = br.read(5)? as usize;
            }
        }
        // IID or ICC that is off sends no parameters (all zero) and does not count for the
        // number of stereo bands of Table 8.18; the conformance references decode so.
        let cfg = PsConfig {
            iid_bands: if st.enable_iid { par_bands(st.iid_mode) } else { 10 },
            icc_bands: if st.enable_icc { par_bands(st.icc_mode) } else { 10 },
            ipd_bands: [5, 11, 17][st.iid_mode as usize % 3],
            iid_fine: st.iid_mode >= 3,
            mix_b: st.icc_mode >= 3,
            phase: false,
        };
        let mut d = PsData {
            num_env,
            border,
            cfg,
            iid: [[0; 34]; MAX_PS_ENV],
            icc: [[0; 34]; MAX_PS_ENV],
            ipd: [[0; MAX_IPD]; MAX_PS_ENV],
            opd: [[0; MAX_IPD]; MAX_PS_ENV],
        };
        if st.reserved {
            // The number of parameters is unknown: hold the last ones. The caller skips the rest.
            d.num_env = 0;
            d.finish(st, false);
            return Ok(d);
        }
        let b = books();
        if st.enable_iid {
            let (df, dt, lim) = if cfg.iid_fine { (&b.iid_fine_df, &b.iid_fine_dt, 15) } else { (&b.iid_df, &b.iid_dt, 7) };
            for e in 0..num_env {
                let prev = if e == 0 { st.prev_iid } else { d.iid[e - 1] };
                read_par(br, df, dt, &mut d.iid[e][..cfg.iid_bands], &prev, -lim..=lim)?;
            }
        }
        if st.enable_icc {
            for e in 0..num_env {
                let prev = if e == 0 { st.prev_icc } else { d.icc[e - 1] };
                read_par(br, &b.icc_df, &b.icc_dt, &mut d.icc[e][..cfg.icc_bands], &prev, 0..=7)?;
            }
        }
        if st.enable_ext {
            let mut count = br.read(4)? as usize;
            if count == 15 {
                count += br.read(8)? as usize;
            }
            let mut left = 8 * count;
            // Extension 0 carries IPD and OPD; the other ids are reserved and skipped.
            if left > 7 {
                let id = br.read(2)?;
                left -= 2;
                if id == 0 {
                    let start = br.position();
                    let mut sub = br.sub_reader(left);
                    d.parse_ipd_opd(&mut sub, st)?;
                    let used = sub.position() - start;
                    br.skip(used)?;
                    left -= used;
                }
            }
            br.skip(left)?;
        }
        d.finish(st, frame_class);
        Ok(d)
    }

    /// `ps_extension` with id 0: `enable_ipdopd`, the IPD and OPD sets, `reserved_ps`.
    fn parse_ipd_opd(&mut self, br: &mut BitReader, st: &PsHeaderState) -> Result<(), DecodeError> {
        if br.read_bit()? {
            self.cfg.phase = true;
            let n = self.cfg.ipd_bands;
            let b = books();
            for e in 0..self.num_env {
                let prev = if e == 0 { st.prev_ipd } else { self.ipd[e - 1] };
                read_phase(br, &b.ipd_df, &b.ipd_dt, &mut self.ipd[e][..n], &prev)?;
                let prev = if e == 0 { st.prev_opd } else { self.opd[e - 1] };
                read_phase(br, &b.opd_df, &b.opd_dt, &mut self.opd[e][..n], &prev)?;
            }
        }
        br.read_bit()?;
        Ok(())
    }

    /// Sets the borders, fills in held parameters and remembers the last set.
    fn finish(&mut self, st: &mut PsHeaderState, var_borders: bool) {
        if self.num_env == 0 {
            // No new parameters: the last ones are held for the whole frame. A header in this
            // frame still takes effect: its quantization and mixing procedure apply to the held
            // indices, a parameter it turns off is zero, and held sets move to its band count.
            self.num_env = 1;
            self.border[0] = NUM_QMF_SLOTS - 1;
            let (last, new) = (st.last, self.cfg);
            if st.reserved {
                // The header is unusable: hold everything as it was.
                self.cfg = last;
                self.iid[0] = st.prev_iid;
                self.icc[0] = st.prev_icc;
                self.ipd[0] = st.prev_ipd;
                self.opd[0] = st.prev_opd;
            } else {
                if st.enable_iid {
                    (self.iid[0], self.cfg.iid_bands) = regrid(&st.prev_iid[..last.iid_bands], new.iid_bands);
                }
                if st.enable_icc {
                    (self.icc[0], self.cfg.icc_bands) = regrid(&st.prev_icc[..last.icc_bands], new.icc_bands);
                }
                if new.phase && last.phase {
                    let n = last.ipd_bands;
                    let (ipd, k) = regrid(&st.prev_ipd[..n], new.ipd_bands);
                    let (opd, _) = regrid(&st.prev_opd[..n], new.ipd_bands);
                    self.ipd[0].copy_from_slice(&ipd[..MAX_IPD]);
                    self.opd[0].copy_from_slice(&opd[..MAX_IPD]);
                    self.cfg.ipd_bands = k;
                } else {
                    self.cfg.phase = false;
                }
            }
        } else if !var_borders {
            for e in 0..self.num_env {
                self.border[e] = NUM_QMF_SLOTS * (e + 1) / self.num_env - 1;
            }
        }
        // Borders must rise and stay inside the frame.
        let n = self.num_env;
        for e in 0..n {
            let lo = if e == 0 { 0 } else { self.border[e - 1] + 1 };
            let hi = NUM_QMF_SLOTS - n + e;
            self.border[e] = self.border[e].clamp(lo, hi);
        }
        if self.border[n - 1] < NUM_QMF_SLOTS - 1 {
            self.iid[n] = self.iid[n - 1];
            self.icc[n] = self.icc[n - 1];
            self.ipd[n] = self.ipd[n - 1];
            self.opd[n] = self.opd[n - 1];
            self.border[n] = NUM_QMF_SLOTS - 1;
            self.num_env += 1;
        }
        let last = self.num_env - 1;
        st.last = self.cfg;
        st.prev_iid = self.iid[last];
        st.prev_icc = self.icc[last];
        st.prev_ipd = self.ipd[last];
        st.prev_opd = self.opd[last];
    }
}

/// Reads one parameter set coded in frequency (`df`) or time (`dt`) direction.
fn read_par(
    br: &mut BitReader,
    df: &SignedVlc,
    dt: &SignedVlc,
    out: &mut [i8],
    prev: &[i8],
    range: std::ops::RangeInclusive<i32>,
) -> Result<(), DecodeError> {
    let time = br.read_bit()?;
    let mut acc = 0i32;
    for (b, o) in out.iter_mut().enumerate() {
        let v = if time {
            prev[b] as i32 + dt.decode(br)?
        } else {
            acc += df.decode(br)?;
            acc
        };
        if !time {
            acc = v;
        }
        if !range.contains(&v) {
            return Err(DecodeError::Invalid("PS parameter out of range"));
        }
        *o = v as i8;
    }
    Ok(())
}

/// Reads one IPD or OPD set; the differences are taken modulo 8.
fn read_phase(br: &mut BitReader, df: &Vlc, dt: &Vlc, out: &mut [i8], prev: &[i8]) -> Result<(), DecodeError> {
    let time = br.read_bit()?;
    let mut last = 0i32;
    for (b, o) in out.iter_mut().enumerate() {
        let (base, book) = if time { (prev[b] as i32, dt) } else { (last, df) };
        last = (base + book.decode(br)? as i32) & 7;
        *o = last as i8;
    }
    Ok(())
}

struct PsBooks {
    iid_df: SignedVlc,
    iid_dt: SignedVlc,
    iid_fine_df: SignedVlc,
    iid_fine_dt: SignedVlc,
    icc_df: SignedVlc,
    icc_dt: SignedVlc,
    ipd_df: Vlc,
    ipd_dt: Vlc,
    opd_df: Vlc,
    opd_dt: Vlc,
}

fn books() -> &'static PsBooks {
    static B: OnceLock<PsBooks> = OnceLock::new();
    B.get_or_init(|| PsBooks {
        iid_df: SignedVlc::new(&t::PS_IID_DF),
        iid_dt: SignedVlc::new(&t::PS_IID_DT),
        iid_fine_df: SignedVlc::new(&t::PS_IID_FINE_DF),
        iid_fine_dt: SignedVlc::new(&t::PS_IID_FINE_DT),
        icc_df: SignedVlc::new(&t::PS_ICC_DF),
        icc_dt: SignedVlc::new(&t::PS_ICC_DT),
        ipd_df: Vlc::new(&t::PS_IPD_DF),
        ipd_dt: Vlc::new(&t::PS_IPD_DT),
        opd_df: Vlc::new(&t::PS_OPD_DF),
        opd_dt: Vlc::new(&t::PS_OPD_DT),
    })
}

/// Parameters on the grid of 34 stereo bands if `is34`, else 20. A set of `raw.len()` parameters
/// belongs to the 10, 20 or 34 band grid (IPD and OPD sets of 5, 11 or 17 cover its lower part, the rest
/// is zero); 10 goes to 20 by repetition, 20 and 34 into each other by Tables 8.19 and 8.20.
fn to_grid(raw: &[i8], is34: bool) -> [i8; 34] {
    let grid = match raw.len() {
        0..=10 => 10,
        17 | 34 => 34,
        _ => 20,
    };
    let mut a = [0i8; 34];
    a[..raw.len()].copy_from_slice(raw);
    if grid == 10 {
        for b in (0..20).rev() {
            a[b] = a[b / 2];
        }
    }
    match (grid == 34, is34) {
        (false, true) => map_20_to_34(&a),
        (true, false) => map_34_to_20(&a),
        _ => a,
    }
}

/// Moves a held set of `raw.len()` parameters to the count `to` (IID and ICC 10, 20 or 34; IPD
/// and OPD 5, 11 or 17) by Tables 8.19 and 8.20. A count of 10 stays on 20, which gives the same
/// stereo bands.
fn regrid(raw: &[i8], to: usize) -> ([i8; 34], usize) {
    let mut out = [0i8; 34];
    if raw.len() == to {
        out[..to].copy_from_slice(raw);
        return (out, to);
    }
    let to34 = matches!(to, 17 | 34);
    let phase = matches!(to, 5 | 11 | 17);
    let n = match (to34, phase) {
        (true, true) => 17,
        (true, false) => 34,
        (false, true) => 11,
        (false, false) => 20,
    };
    out[..n].copy_from_slice(&to_grid(raw, to34)[..n]);
    (out, n)
}

/// Table 8.19, on indices.
fn map_20_to_34(a: &[i8; 34]) -> [i8; 34] {
    let i = |k: usize| a[k] as i32;
    let avg = |x: i32, y: i32| ((x + y) / 2) as i8;
    #[rustfmt::skip]
    let out = [
        a[0], avg(i(0), i(1)), a[1], a[2], avg(i(2), i(3)), a[3], a[4], a[4], a[5], a[5], a[6], a[7], a[8], a[8],
        a[9], a[9], a[10], a[11], a[12], a[13], a[14], a[14], a[15], a[15], a[16], a[16], a[17], a[17], a[18],
        a[18], a[18], a[18], a[19], a[19],
    ];
    out
}

/// Table 8.20, on indices with C integer division.
fn map_34_to_20(a: &[i8; 34]) -> [i8; 34] {
    let i = |k: usize| a[k] as i32;
    let pair = |k: usize| ((i(k) + i(k + 1)) / 2) as i8;
    #[rustfmt::skip]
    let head = [
        ((2 * i(0) + i(1)) / 3) as i8, ((i(1) + 2 * i(2)) / 3) as i8, ((2 * i(3) + i(4)) / 3) as i8,
        ((i(4) + 2 * i(5)) / 3) as i8, pair(6), pair(8), a[10], a[11], pair(12), pair(14), a[16], a[17], a[18],
        a[19], pair(20), pair(22), pair(24), pair(26), ((i(28) + i(29) + i(30) + i(31)) / 4) as i8, pair(32),
    ];
    let mut out = [0i8; 34];
    out[..20].copy_from_slice(&head);
    out
}

/// QMF bands 0..=22 go through the all-pass decorrelator, 23..=34 get the long delay and the rest
/// a one slot delay: NR_ALLPASS_BANDS 30 or 50 and SHORT_DELAY_BAND 42 or 62 in 8.6.1.5.1.
const ALLPASS_QMF: usize = 23;
const SHORT_DELAY_QMF: usize = 35;
/// D(k) of the long delay (8.6.1.5.2).
const LONG_DELAY: usize = 14;
const LINKS: usize = 3;
/// Fractional delay ahead of the all-pass links, q in 8.6.1.5.2.
const Q_PHI: f32 = 0.39;
/// First QMF band whose decorrelation decays faster in the 34-band configuration (DECAY_CUTOFF 32
/// in 8.6.1.5.1).
const DECAY_CUTOFF_34: usize = 5;
/// History of the hybrid filter input: 6 past slots, 32 current, 6 ahead.
const HIST: usize = 44;
/// QMF bands split by the hybrid filters at most, and subbands at most.
const MAX_SPLIT: usize = 5;
const MAX_BANDS: usize = 91;
const MAX_PAR: usize = 34;

#[inline]
fn cmul(a: Cplx, b: Cplx) -> Cplx {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline]
fn add(a: Cplx, b: Cplx) -> Cplx {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
fn sub(a: Cplx, b: Cplx) -> Cplx {
    [a[0] - b[0], a[1] - b[1]]
}

/// Hybrid filter input of one QMF band around one slot: `hist[n + 12 - m]` plus and minus
/// `hist[n + m]` for m below 6, and the centre `hist[n + 6]`.
#[derive(Default)]
struct Folded {
    sum: [Cplx; 6],
    diff: [Cplx; 6],
    centre: Cplx,
}

#[inline]
fn conj(a: Cplx) -> Cplx {
    [a[0], -a[1]]
}

/// Complex 13-tap filters of a `bands`-band split of one QMF band (type A of 8.6.1.3).
fn type_a(proto: &[f32; 7], bands: usize) -> Vec<[Cplx; 13]> {
    (0..bands)
        .map(|q| {
            std::array::from_fn(|m| {
                let a = 2.0 * PI / bands as f32 * (q as f32 + 0.5) * (m as f32 - 6.0);
                let g = proto[m.min(12 - m)];
                [g * a.cos(), g * a.sin()]
            })
        })
        .collect()
}

/// Hybrid filter bank. 20 bands: complex filters for QMF band 0, real two-band filters for bands
/// 1 and 2. 34 bands: complex 12-, 8- and 4-band splits of QMF bands 0, 1 and 2 to 4.
struct HybridFilters {
    complex8: Vec<[Cplx; 13]>,
    real2: [[f32; 13]; 2],
    split34: [Vec<[Cplx; 13]>; 3],
}

impl HybridFilters {
    fn new() -> Self {
        let real2 = std::array::from_fn(|q| {
            std::array::from_fn(|m| t::PROTO_2_20[m.min(12 - m)] * (PI * q as f32 * (m as f32 - 6.0)).cos())
        });
        Self {
            complex8: type_a(&t::PROTO_8_20, 8),
            real2,
            split34: [type_a(&t::PROTO_12_34, 12), type_a(&t::PROTO_8_34, 8), type_a(&t::PROTO_4_34, 4)],
        }
    }
}

/// Decorrelator constants of one subband.
struct DecorrBand {
    frac: Cplx,
    link_frac: [Cplx; LINKS],
    link_gain: [f32; LINKS],
}

/// How each hybrid subband of the 20-band configuration is made: QMF band, number of sub-bands
/// of its split and the sub-band it stands for. QMF band 0 uses an 8-band complex split whose
/// sub-bands 2 and 5, and 3 and 4, are summed; QMF bands 1 and 2 use a 4-band split summed into
/// two real filters (Purnhagen, DAFx-04, 3.2). A summed pair is named by its positive-frequency
/// member.
const HYBRID_SPLITS: [(usize, usize, usize); 10] =
    [(0, 8, 6), (0, 8, 7), (0, 8, 0), (0, 8, 1), (0, 8, 2), (0, 8, 3), (1, 4, 0), (1, 4, 1), (2, 4, 0), (2, 4, 1)];

/// One stereo band configuration (8.6.1.3, 8.6.1.5.1, Tables 8.22 and 8.23).
struct Layout {
    /// QMF bands split by the hybrid filters and the hybrid subbands they give.
    split: usize,
    hybrid: usize,
    /// First hybrid subband of each split QMF band, then `hybrid`.
    qmf_start: &'static [usize],
    bands: usize,
    par_bands: usize,
    allpass: usize,
    short_delay: usize,
    /// Parameter band of each subband and whether it lies at negative frequencies, where phases
    /// are conjugated.
    par: Vec<(usize, bool)>,
    decorr: Vec<DecorrBand>,
}

impl Layout {
    fn new(is34: bool) -> Self {
        let (split, hybrid, par_bands, cutoff): (usize, usize, usize, usize) =
            if is34 { (5, 32, 34, DECAY_CUTOFF_34) } else { (3, 10, 20, t::DECAY_CUTOFF) };
        let bands = hybrid + 64 - split;
        // Centre frequency in QMF band units, QMF band p spanning p..p + 1. In the 20-band
        // configuration sub-band m of an M-band split is modulated by (2m + 1) / M QMF bands,
        // wrapped into -1..1, which gives Table 8.14.
        let f_center = |k: usize| {
            if k >= hybrid {
                (k - hybrid + split) as f32 + 0.5
            } else if is34 {
                t::F_CENTER_34[k]
            } else {
                let (p, n, m) = HYBRID_SPLITS[k];
                let f = (2 * m + 1) as f32 / n as f32;
                p as f32 + if f >= 1.0 { f - 2.0 } else { f }
            }
        };
        // Table 8.22: parameter bands 0..=3 cover QMF band 0 in quarters, 4 and 5 QMF band 1,
        // 6 and 7 QMF band 2. Table 8.23 for 34 bands.
        let par = (0..bands)
            .map(|k| {
                let b = match (is34, k < hybrid) {
                    (true, true) => t::HYBRID_TO_PAR_34[k] as usize,
                    (true, false) => t::QMF_TO_PAR_34[k - hybrid] as usize,
                    (false, false) => t::QMF_TO_PAR_20[k - hybrid] as usize,
                    (false, true) => match HYBRID_SPLITS[k] {
                        (0, _, _) => (f_center(k).abs() * 4.0) as usize,
                        (p, _, m) => 4 + 2 * (p - 1) + m,
                    },
                };
                (b, f_center(k) < 0.0)
            })
            .collect();
        let allpass = hybrid + ALLPASS_QMF - split;
        let decorr = (0..allpass)
            .map(|k| {
                let fc = f_center(k);
                let phase = |q: f32| {
                    let a = -PI * q * fc;
                    [a.cos(), a.sin()]
                };
                let qmf = if k < hybrid { 0 } else { k - hybrid + split };
                let slope =
                    if qmf < cutoff { 1.0 } else { (1.0 - t::DECAY_SLOPE * (qmf - cutoff) as f32).max(0.0) };
                DecorrBand {
                    frac: phase(Q_PHI),
                    link_frac: t::LINK_Q.map(phase),
                    link_gain: t::LINK_GAIN.map(|g| g * slope),
                }
            })
            .collect();
        Self {
            split,
            hybrid,
            qmf_start: if is34 { &[0, 12, 20, 24, 28, 32] } else { &[0, 6, 8, 10] },
            bands,
            par_bands,
            allpass,
            short_delay: hybrid + SHORT_DELAY_QMF - split,
            par,
            decorr,
        }
    }
}

/// Parameters of the last position as sent, and the IPD and OPD of the two positions before it on
/// the stereo band grid, for the phase smoothing.
#[derive(Clone)]
struct Params {
    cfg: PsConfig,
    iid: [i8; 34],
    icc: [i8; 34],
    ipd: [i8; MAX_IPD],
    opd: [i8; MAX_IPD],
    ipd_hist: [[i8; 34]; 2],
    opd_hist: [[i8; 34]; 2],
}

impl Default for Params {
    fn default() -> Self {
        Self {
            cfg: PsConfig::default(),
            iid: [0; 34],
            icc: [0; 34],
            ipd: [0; MAX_IPD],
            opd: [0; MAX_IPD],
            ipd_hist: [[0; 34]; 2],
            opd_hist: [[0; 34]; 2],
        }
    }
}

impl Params {
    /// IPD and OPD on the grid; zero when they were not sent.
    fn phases(&self, is34: bool) -> ([i8; 34], [i8; 34]) {
        let n = self.cfg.ipd_bands;
        if self.cfg.phase { (to_grid(&self.ipd[..n], is34), to_grid(&self.opd[..n], is34)) } else { ([0; 34], [0; 34]) }
    }

    /// Parameters of set `e` of `p`, following these ones.
    fn next(&self, p: &PsData, e: usize, is34: bool) -> Self {
        let (ipd, opd) = self.phases(is34);
        Self {
            cfg: p.cfg,
            iid: p.iid[e],
            icc: p.icc[e],
            ipd: p.ipd[e],
            opd: p.opd[e],
            ipd_hist: [self.ipd_hist[1], ipd],
            opd_hist: [self.opd_hist[1], opd],
        }
    }

    /// Maps the phase history to the other stereo band configuration (8.6.1.6.1).
    fn remap(&mut self, to34: bool) {
        let map = if to34 { map_20_to_34 } else { map_34_to_20 };
        for v in self.ipd_hist.iter_mut().chain(self.opd_hist.iter_mut()) {
            *v = map(v);
        }
    }

    /// Mixing matrix (H11, H12, H21, H22) per parameter band (8.6.1.6.2 and 8.6.1.6.3).
    fn matrices(&self, is34: bool) -> [[Cplx; 4]; MAX_PAR] {
        let c = &self.cfg;
        let iid = to_grid(&self.iid[..c.iid_bands], is34);
        let icc = to_grid(&self.icc[..c.icc_bands], is34);
        let (ipd, opd) = self.phases(is34);
        let mut out = [[[0f32; 2]; 4]; MAX_PAR];
        for (b, h) in out.iter_mut().enumerate().take(if is34 { 34 } else { 20 }) {
            let [h11, h12, h21, h22] = mixing(iid[b], icc[b], c.iid_fine, c.mix_b);
            let (t1, t2) = if c.phase {
                // Phases smoothed over the last three positions with weights 1/4, 1/2 and 1.
                let smooth = |hist: &[[i8; 34]; 2], cur: &[i8; 34]| {
                    let (mut re, mut im) = (0f32, 0f32);
                    for (w, v) in [(0.25f32, hist[0][b]), (0.5, hist[1][b]), (1.0, cur[b])] {
                        let [c, s] = phase_unit(v);
                        re += w * c;
                        im += w * s;
                    }
                    im.atan2(re)
                };
                let o = smooth(&self.opd_hist, &opd);
                (o, o - smooth(&self.ipd_hist, &ipd))
            } else {
                (0.0, 0.0)
            };
            let e1 = [t1.cos(), t1.sin()];
            let e2 = [t2.cos(), t2.sin()];
            let scale = |g: f32, e: Cplx| [g * e[0], g * e[1]];
            *h = [scale(h11, e1), scale(h12, e2), scale(h21, e1), scale(h22, e2)];
        }
        out
    }
}

/// PS processing state: hybrid filter history, decorrelator delays and the last mixing matrix.
pub(crate) struct Ps {
    filters: HybridFilters,
    /// The 20- and 34-band configurations.
    layouts: [Layout; 2],
    is34: bool,
    /// Hybrid filter input of QMF bands 0..=4, see `HIST`.
    hist: [[Cplx; HIST]; MAX_SPLIT],
    /// Last `LONG_DELAY` decorrelator inputs per subband, oldest first.
    delay: Vec<[Cplx; LONG_DELAY]>,
    /// All-pass link states per subband, the last `t::LINK_DELAY[m]` values in a ring whose
    /// oldest entry is at `link_pos[m]`; all subbands advance together.
    links: Vec<[[Cplx; 5]; LINKS]>,
    link_pos: [usize; LINKS],
    peak_decay: [f32; MAX_PAR],
    peak_diff: [f32; MAX_PAR],
    smooth_nrg: [f32; MAX_PAR],
    /// Parameters and mixing matrix per parameter band at the end of the last frame.
    last: Option<Params>,
    h_prev: [[Cplx; 4]; MAX_PAR],
    s: Vec<[Cplx; MAX_BANDS]>,
    d: Vec<[Cplx; MAX_BANDS]>,
}

impl Ps {
    pub fn new() -> Self {
        let layouts = [Layout::new(false), Layout::new(true)];
        let allpass = layouts[1].allpass;
        Self {
            filters: HybridFilters::new(),
            layouts,
            is34: false,
            hist: [[[0.0; 2]; HIST]; MAX_SPLIT],
            delay: vec![[[0.0; 2]; LONG_DELAY]; MAX_BANDS],
            links: vec![[[[0.0; 2]; 5]; LINKS]; allpass],
            link_pos: [0; LINKS],
            peak_decay: [0.0; MAX_PAR],
            peak_diff: [0.0; MAX_PAR],
            smooth_nrg: [0.0; MAX_PAR],
            // The first parameter set fades in from silence.
            last: None,
            h_prev: [[[0.0; 2]; 4]; MAX_PAR],
            s: vec![[[0.0; 2]; MAX_BANDS]; NUM_QMF_SLOTS],
            d: vec![[[0.0; 2]; MAX_BANDS]; NUM_QMF_SLOTS],
        }
    }

    /// Upmixes the mono QMF signal `x` (32 slots) in place to the left channel and writes the
    /// right channel. `lookahead` holds the next six slots of the low QMF bands.
    pub fn process(
        &mut self,
        data: Option<&PsData>,
        x: &mut [[Cplx; 64]],
        lookahead: &[[Cplx; 32]],
        right: &mut [[Cplx; 64]],
    ) {
        if let Some(p) = data
            && p.cfg.is34() != self.is34
        {
            self.switch(p.cfg.is34());
        }
        self.analyze(x, lookahead);
        self.decorrelate();
        self.mix(data, x, right);
    }

    /// Changes the stereo band configuration (8.6.1.6.1). The last parameters are mapped to the
    /// new bands. The decorrelator starts from zero: delay lines, all-pass links and transient
    /// detector. The draft text maps the delay states by Table 8.21 instead, but the conformance
    /// references of ISO/IEC 14496-26 (al_sbr_ps_06) are only matched with a reset.
    fn switch(&mut self, to34: bool) {
        self.delay.fill([[0.0; 2]; LONG_DELAY]);
        self.links.fill([[[0.0; 2]; 5]; LINKS]);
        self.peak_decay = [0.0; MAX_PAR];
        self.peak_diff = [0.0; MAX_PAR];
        self.smooth_nrg = [0.0; MAX_PAR];
        if let Some(last) = &mut self.last {
            last.remap(to34);
            self.h_prev = last.matrices(to34);
        }
        self.is34 = to34;
    }

    /// Splits the low QMF bands into hybrid subbands; the other bands are copied.
    fn analyze(&mut self, x: &[[Cplx; 64]], lookahead: &[[Cplx; 32]]) {
        for (b, h) in self.hist.iter_mut().enumerate() {
            h.copy_within(NUM_QMF_SLOTS.., 0);
            for (n, row) in x.iter().enumerate().skip(6) {
                h[n + 6] = row[b];
            }
            for (n, row) in lookahead.iter().take(6).enumerate() {
                h[NUM_QMF_SLOTS + 6 + n] = row[b];
            }
        }
        let f = &self.filters;
        let l = &self.layouts[self.is34 as usize];
        let split = l.split;
        for (n, out) in self.s.iter_mut().enumerate() {
            // Filter output at slot n uses inputs n - 6 ..= n + 6, i.e. hist[n ..= n + 12]. The
            // prototypes are symmetric, so taps m and 12 - m are conjugate and share one product
            // with the sum and the difference of their inputs.
            let folded: [Folded; MAX_SPLIT] = std::array::from_fn(|p| {
                let h = &self.hist[p];
                if p >= split {
                    return Folded::default();
                }
                Folded {
                    sum: std::array::from_fn(|m| add(h[n + 12 - m], h[n + m])),
                    diff: std::array::from_fn(|m| sub(h[n + 12 - m], h[n + m])),
                    centre: h[n + 6],
                }
            });
            let conv = |x: &Folded, taps: &[Cplx; 13]| {
                let mut acc = cmul(taps[6], x.centre);
                for m in 0..6 {
                    let [c, s] = taps[m];
                    acc[0] += c * x.sum[m][0] - s * x.diff[m][1];
                    acc[1] += c * x.sum[m][1] + s * x.diff[m][0];
                }
                acc
            };
            let conv_real = |x: &Folded, taps: &[f32; 13]| {
                let mut acc = [taps[6] * x.centre[0], taps[6] * x.centre[1]];
                for m in 0..6 {
                    acc[0] += taps[m] * x.sum[m][0];
                    acc[1] += taps[m] * x.sum[m][1];
                }
                acc
            };
            if self.is34 {
                let mut k = 0;
                for (p, x) in folded.iter().enumerate() {
                    for taps in &f.split34[p.min(2)] {
                        out[k] = conv(x, taps);
                        k += 1;
                    }
                }
            } else {
                let q: [Cplx; 8] = std::array::from_fn(|i| conv(&folded[0], &f.complex8[i]));
                out[0] = q[6];
                out[1] = q[7];
                out[2] = q[0];
                out[3] = q[1];
                out[4] = add(q[2], q[5]);
                out[5] = add(q[3], q[4]);
                // Band 1 is odd, so its subband signal runs backwards in frequency.
                out[6] = conv_real(&folded[1], &f.real2[1]);
                out[7] = conv_real(&folded[1], &f.real2[0]);
                out[8] = conv_real(&folded[2], &f.real2[0]);
                out[9] = conv_real(&folded[2], &f.real2[1]);
            }
            out[l.hybrid..l.bands].copy_from_slice(&x[n][l.split..]);
        }
    }

    /// Decorrelated signal per subband, with transient attenuation.
    fn decorrelate(&mut self) {
        let l = &self.layouts[self.is34 as usize];
        // Transient attenuation gains per slot and parameter band.
        let mut gain = [[1f32; MAX_PAR]; NUM_QMF_SLOTS];
        for (n, g) in gain.iter_mut().enumerate() {
            let mut power = [0f32; MAX_PAR];
            for (v, &(b, _)) in self.s[n].iter().zip(&l.par) {
                power[b] += v[0] * v[0] + v[1] * v[1];
            }
            for b in 0..l.par_bands {
                self.peak_decay[b] = (self.peak_decay[b] * t::PEAK_DECAY).max(power[b]);
                self.peak_diff[b] += t::SMOOTH * (self.peak_decay[b] - power[b] - self.peak_diff[b]);
                self.smooth_nrg[b] += t::SMOOTH * (power[b] - self.smooth_nrg[b]);
                let peak = t::TRANSIENT_IMPACT * self.peak_diff[b];
                g[b] = if peak > self.smooth_nrg[b] { self.smooth_nrg[b] / peak } else { 1.0 };
            }
        }

        for k in 0..l.bands {
            let mut input = [[0f32; 2]; LONG_DELAY + NUM_QMF_SLOTS];
            input[..LONG_DELAY].copy_from_slice(&self.delay[k]);
            for n in 0..NUM_QMF_SLOTS {
                input[LONG_DELAY + n] = self.s[n][k];
            }
            self.delay[k].copy_from_slice(&input[NUM_QMF_SLOTS..]);
            let b = l.par[k].0;
            if k < l.allpass {
                let c = &l.decorr[k];
                let links = &mut self.links[k];
                let mut pos = self.link_pos;
                for n in 0..NUM_QMF_SLOTS {
                    let mut v = cmul(c.frac, input[LONG_DELAY + n - 2]);
                    for m in 0..LINKS {
                        // The state `LINK_DELAY[m]` slots back, replaced by the new one.
                        let cell = &mut links[m][pos[m]];
                        let old = cmul(c.link_frac[m], *cell);
                        let a = c.link_gain[m];
                        let w = [v[0] + a * old[0], v[1] + a * old[1]];
                        v = [old[0] - a * w[0], old[1] - a * w[1]];
                        *cell = w;
                        pos[m] = if pos[m] + 1 == t::LINK_DELAY[m] { 0 } else { pos[m] + 1 };
                    }
                    let g = gain[n][b];
                    self.d[n][k] = [v[0] * g, v[1] * g];
                }
            } else {
                let delay = if k < l.short_delay { LONG_DELAY } else { 1 };
                for n in 0..NUM_QMF_SLOTS {
                    let v = input[LONG_DELAY + n - delay];
                    let g = gain[n][b];
                    self.d[n][k] = [v[0] * g, v[1] * g];
                }
            }
        }
        for (p, &dl) in self.link_pos.iter_mut().zip(&t::LINK_DELAY) {
            *p = (*p + NUM_QMF_SLOTS) % dl;
        }
    }

    /// Mixes the mono and decorrelated signals to left and right and merges the hybrid subbands.
    fn mix(&mut self, data: Option<&PsData>, x: &mut [[Cplx; 64]], right: &mut [[Cplx; 64]]) {
        let l = &self.layouts[self.is34 as usize];
        let nb = l.par_bands;
        // Matrix per parameter band for each parameter set, with its last slot.
        let mut sets = [(0usize, [[[0f32; 2]; 4]; MAX_PAR]); MAX_PS_ENV];
        let mut n_sets = 0;
        if let Some(p) = data {
            for e in 0..p.num_env {
                let cur = self.last.get_or_insert_with(Params::default).next(p, e, self.is34);
                sets[n_sets] = (p.border[e], cur.matrices(self.is34));
                n_sets += 1;
                self.last = Some(cur);
            }
        }
        let sets = &sets[..n_sets];
        // Without IPD and OPD every matrix is real, which halves the mixing work.
        let real = sets
            .iter()
            .map(|(_, h)| h)
            .chain([&self.h_prev])
            .all(|h| h[..nb].iter().all(|m| m.iter().all(|c| c[1] == 0.0)));

        let (mut set, mut start) = (0usize, 0usize);
        let mut h = [[[0f32; 2]; 4]; MAX_PAR];
        for n in 0..NUM_QMF_SLOTS {
            // Matrices of slot n: interpolated up to each set's last slot, then held.
            if set == sets.len() && n == start {
                h = self.h_prev;
            }
            if let Some((end, target)) = sets.get(set) {
                let t = (n + 1 - start) as f32 / (end + 1 - start) as f32;
                let prev = &self.h_prev;
                for b in 0..nb {
                    for i in 0..4 {
                        for c in 0..2 - real as usize {
                            h[b][i][c] = prev[b][i][c] + t * (target[b][i][c] - prev[b][i][c]);
                        }
                    }
                }
                if n == *end {
                    self.h_prev = *target;
                    (set, start) = (set + 1, end + 1);
                }
            }
            let mut lv = [[0f32; 2]; MAX_BANDS];
            let mut rv = [[0f32; 2]; MAX_BANDS];
            let (s, d) = (&self.s[n], &self.d[n]);
            if real {
                for k in 0..l.bands {
                    let [h11, h12, h21, h22] = h[l.par[k].0].map(|c| c[0]);
                    let (s, d) = (s[k], d[k]);
                    lv[k] = [h11 * s[0] + h21 * d[0], h11 * s[1] + h21 * d[1]];
                    rv[k] = [h12 * s[0] + h22 * d[0], h12 * s[1] + h22 * d[1]];
                }
            } else {
                for k in 0..l.bands {
                    let (b, neg) = l.par[k];
                    let [mut h11, mut h12, mut h21, mut h22] = h[b];
                    if neg {
                        [h11, h12, h21, h22] = [conj(h11), conj(h12), conj(h21), conj(h22)];
                    }
                    let (s, d) = (s[k], d[k]);
                    let (a, b2) = (cmul(h11, s), cmul(h21, d));
                    lv[k] = [a[0] + b2[0], a[1] + b2[1]];
                    let (a, b2) = (cmul(h12, s), cmul(h22, d));
                    rv[k] = [a[0] + b2[0], a[1] + b2[1]];
                }
            }
            let merge = |v: &[Cplx; MAX_BANDS], out: &mut [Cplx; 64]| {
                for (p, o) in out.iter_mut().enumerate().take(l.split) {
                    *o = v[l.qmf_start[p]..l.qmf_start[p + 1]]
                        .iter()
                        .fold([0f32; 2], |acc, c| [acc[0] + c[0], acc[1] + c[1]]);
                }
                out[l.split..].copy_from_slice(&v[l.hybrid..l.bands]);
            };
            merge(&lv, &mut x[n]);
            merge(&rv, &mut right[n]);
        }
    }
}

/// cos and sin of an IPD or OPD index times pi/4.
fn phase_unit(v: i8) -> Cplx {
    static T: OnceLock<[Cplx; 8]> = OnceLock::new();
    let t = T.get_or_init(|| {
        std::array::from_fn(|v| {
            let a = v as f32 * FRAC_PI_4;
            [a.cos(), a.sin()]
        })
    });
    t[(v & 7) as usize]
}

/// Mixing matrix (h11, h12, h21, h22) of an IID and an ICC index, from tables built once per
/// quantization and mixing procedure.
fn mixing(iid: i8, icc: i8, fine: bool, mix_b: bool) -> [f32; 4] {
    static T: OnceLock<[Vec<[f32; 4]>; 4]> = OnceLock::new();
    let t = T.get_or_init(|| {
        std::array::from_fn(|i| {
            let (fine, mix_b) = (i & 1 == 1, i & 2 == 2);
            let lim: i8 = if fine { 15 } else { 7 };
            (-lim..=lim)
                .flat_map(|iid| (0..8).map(move |icc| (iid, icc)))
                .map(|(iid, icc)| if mix_b { matrix_rb(iid, icc, fine) } else { matrix_ra(iid, icc, fine) })
                .collect()
        })
    });
    let lim: i8 = if fine { 15 } else { 7 };
    t[fine as usize | (mix_b as usize) << 1][(iid.clamp(-lim, lim) + lim) as usize * 8 + icc.clamp(0, 7) as usize]
}

/// IID in dB of an index. Held parameters can come from a frame with the other quantization, so
/// clamp to the table.
fn iid_db(iid: i8, fine: bool) -> f32 {
    if fine { t::IID_FINE[(iid.clamp(-15, 15) + 15) as usize] } else { t::IID_COARSE[(iid.clamp(-7, 7) + 7) as usize] }
}

/// Mixing matrix (h11, h12, h21, h22) of procedure A from an IID and an ICC index (8.6.1.6.2.1).
fn matrix_ra(iid: i8, icc: i8, fine: bool) -> [f32; 4] {
    let rho = t::ICC_RHO[icc.clamp(0, 7) as usize];
    let c = 10f32.powf(iid_db(iid, fine) / 20.0);
    let norm = SQRT_2 / (1.0 + c * c).sqrt();
    let (c1, c2) = (norm, c * norm);
    let alpha = 0.5 * rho.acos();
    let beta = alpha * (c1 - c2) / SQRT_2;
    [c2 * (beta + alpha).cos(), c1 * (beta - alpha).cos(), c2 * (beta + alpha).sin(), c1 * (beta - alpha).sin()]
}

/// Mixing matrix of procedure B (8.6.1.6.2.2): a rotation by alpha, taken modulo pi/2, and a
/// spread by gamma. atan2 gives alpha in 0..pi/2 directly, pi/4 when c is 1.
fn matrix_rb(iid: i8, icc: i8, fine: bool) -> [f32; 4] {
    let rho = t::ICC_RHO[icc.clamp(0, 7) as usize].max(0.05);
    let c = 10f32.powf(iid_db(iid, fine) / 20.0);
    let alpha = 0.5 * (2.0 * c * rho).atan2(c * c - 1.0);
    let mu = 1.0 + (4.0 * rho * rho - 4.0) / (c + 1.0 / c).powi(2);
    let gamma = ((1.0 - mu.sqrt()) / (1.0 + mu.sqrt())).sqrt().atan();
    let (sa, ca) = alpha.sin_cos();
    let (sg, cg) = gamma.sin_cos();
    [SQRT_2 * ca * cg, SQRT_2 * sa * cg, -SQRT_2 * sa * sg, SQRT_2 * ca * sg]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_sets_keep_their_stereo_bands_across_grids() {
        // 11 IPD parameters on the 20 grid and 17 on the 34 grid cover the same bands.
        let a = to_grid(&[3; 17], false);
        assert_eq!(a[..11], [3; 11]);
        assert!(a[11..].iter().all(|&v| v == 0));
        let a = to_grid(&[3; 11], true);
        assert_eq!(a[..17], [3; 17]);
        assert!(a[17..].iter().all(|&v| v == 0));
    }

    #[test]
    fn held_sets_move_to_the_new_count() {
        let raw: Vec<i8> = (0..20).map(|v| v % 8).collect();
        let (a, n) = regrid(&raw, 20);
        assert_eq!((&a[..20], n), (&raw[..], 20));
        let (a, n) = regrid(&raw, 34);
        assert_eq!((a, n), (map_20_to_34(&to_grid(&raw, false)), 34));
        let (a, n) = regrid(&raw[..10], 34);
        assert_eq!((a, n), (to_grid(&raw[..10], true), 34));
        let (_, n) = regrid(&[1; 17], 5);
        assert_eq!(n, 11);
    }
}
