//! SBR bitstream syntax: header, time grid, envelopes, noise floors, sinusoids and extensions.

use std::sync::OnceLock;

use super::freq::FreqTables;
use super::ps::PsData;
use super::tables as t;
use crate::aac::DecodeError;
use crate::aac::bits::BitReader;
use crate::aac::huffman::Vlc;

pub(crate) const MAX_ENV: usize = 5;
/// SBR time slots per frame; each covers two QMF slots.
pub(crate) const NUM_SLOTS: usize = 16;

const FIXFIX: u32 = 0;
const FIXVAR: u32 = 1;
const VARFIX: u32 = 2;

const EXTENSION_ID_PS: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Header {
    pub amp_res: bool,
    pub start_freq: u8,
    pub stop_freq: u8,
    pub xover_band: u8,
    pub freq_scale: u8,
    pub alter_scale: bool,
    pub noise_bands: u8,
    pub limiter_bands: u8,
    pub limiter_gains: u8,
    pub interpol_freq: bool,
    pub smoothing_mode: bool,
}

impl Header {
    pub fn parse(br: &mut BitReader) -> Result<Self, DecodeError> {
        let mut h = Self {
            amp_res: br.read_bit()?,
            start_freq: br.read(4)? as u8,
            stop_freq: br.read(4)? as u8,
            xover_band: br.read(3)? as u8,
            freq_scale: 2,
            alter_scale: true,
            noise_bands: 2,
            limiter_bands: 2,
            limiter_gains: 2,
            interpol_freq: true,
            smoothing_mode: true,
        };
        br.read(2)?; // reserved
        let extra_1 = br.read_bit()?;
        let extra_2 = br.read_bit()?;
        if extra_1 {
            h.freq_scale = br.read(2)? as u8;
            h.alter_scale = br.read_bit()?;
            h.noise_bands = br.read(2)? as u8;
        }
        if extra_2 {
            h.limiter_bands = br.read(2)? as u8;
            h.limiter_gains = br.read(2)? as u8;
            h.interpol_freq = br.read_bit()?;
            h.smoothing_mode = br.read_bit()?;
        }
        Ok(h)
    }

    /// True when both headers give the same frequency band layout, so no reset is needed.
    pub fn same_bands(&self, o: &Self) -> bool {
        (self.start_freq, self.stop_freq, self.xover_band, self.freq_scale, self.alter_scale, self.noise_bands)
            == (o.start_freq, o.stop_freq, o.xover_band, o.freq_scale, o.alter_scale, o.noise_bands)
    }
}

/// Parsed SBR data of one channel for one frame. Envelope and noise values are as transmitted
/// (start value and differences); delta decoding happens when the frame is applied.
#[derive(Debug, Clone)]
pub(crate) struct ChannelFrame {
    pub num_env: usize,
    pub num_noise: usize,
    pub freq_res: [bool; MAX_ENV],
    /// Envelope borders in SBR time slots.
    pub t_e: [usize; MAX_ENV + 1],
    pub t_q: [usize; 3],
    /// Envelope that starts at a transient, -1 for none; may equal `num_env`.
    pub l_a: i32,
    pub amp_res: bool,
    pub df_env: [bool; MAX_ENV],
    pub df_noise: [bool; 2],
    pub invf: [u8; 5],
    pub env: [[i32; 64]; MAX_ENV],
    pub noise: [[i32; 5]; 2],
    pub add_harmonic: [bool; 64],
}

impl ChannelFrame {
    fn new() -> Self {
        Self {
            num_env: 0,
            num_noise: 0,
            freq_res: [false; MAX_ENV],
            t_e: [0; MAX_ENV + 1],
            t_q: [0; 3],
            l_a: -1,
            amp_res: false,
            df_env: [false; MAX_ENV],
            df_noise: [false; 2],
            invf: [0; 5],
            env: [[0; 64]; MAX_ENV],
            noise: [[0; 5]; 2],
            add_harmonic: [false; 64],
        }
    }

    fn parse_grid(&mut self, br: &mut BitReader, amp_res: &mut bool) -> Result<(), DecodeError> {
        let invalid = DecodeError::Invalid("SBR time grid");
        let class = br.read(2)?;
        let (mut var0, mut var1, mut n0, mut n1) = (0usize, 0usize, 0usize, 0usize);
        let mut rel0 = [0usize; 4];
        let mut rel1 = [0usize; 4];
        let num_env;
        let mut pointer = 0usize;
        if class == FIXFIX {
            num_env = 1usize << br.read(2)?;
            if num_env > 4 {
                return Err(invalid);
            }
            if num_env == 1 {
                *amp_res = false;
            }
            let r = br.read_bit()?;
            self.freq_res = [r; MAX_ENV];
        } else {
            if class != FIXVAR {
                var0 = br.read(2)? as usize;
            }
            if class != VARFIX {
                var1 = br.read(2)? as usize;
            }
            if class != FIXVAR {
                n0 = br.read(2)? as usize;
            }
            if class != VARFIX {
                n1 = br.read(2)? as usize;
            }
            num_env = n0 + n1 + 1;
            if num_env > MAX_ENV {
                return Err(invalid);
            }
            for r in &mut rel0[..n0] {
                *r = 2 * br.read(2)? as usize + 2;
            }
            for r in &mut rel1[..n1] {
                *r = 2 * br.read(2)? as usize + 2;
            }
            let ptr_bits = usize::BITS - num_env.leading_zeros();
            pointer = br.read(ptr_bits)? as usize;
            if pointer > num_env + 1 {
                return Err(invalid);
            }
            for l in 0..num_env {
                let r = br.read_bit()?;
                // The fixed-start, variable-end class sends the resolutions backwards.
                let idx = if class == FIXVAR { num_env - 1 - l } else { l };
                self.freq_res[idx] = r;
            }
        }
        self.num_env = num_env;
        let le = num_env as i32;

        // Envelope borders.
        let mut te = [0i32; MAX_ENV + 1];
        if class == FIXFIX {
            for (l, b) in te.iter_mut().enumerate().take(num_env + 1) {
                *b = (NUM_SLOTS * l / num_env) as i32;
            }
        } else {
            te[0] = var0 as i32;
            te[num_env] = (var1 + NUM_SLOTS) as i32;
            for l in 1..=n0 {
                te[l] = te[l - 1] + rel0[l - 1] as i32;
            }
            for l in (n0 + 1..num_env).rev() {
                te[l] = te[l + 1] - rel1[num_env - 1 - l] as i32;
            }
        }
        if te[..=num_env].windows(2).any(|w| w[1] <= w[0]) || te[0] < 0 {
            return Err(invalid);
        }
        for (d, s) in self.t_e.iter_mut().zip(te) {
            *d = s.max(0) as usize;
        }

        let p = pointer as i32;
        let (l_a, middle) = match class {
            FIXFIX => (-1, le / 2),
            VARFIX => (if p > 1 { p - 1 } else { -1 }, if p == 0 { 1 } else if p == 1 { le - 1 } else { p - 1 }),
            _ => (if p > 0 { le + 1 - p } else { -1 }, if p > 1 { le + 1 - p } else { le - 1 }),
        };
        self.l_a = l_a;
        if num_env == 1 {
            self.num_noise = 1;
            self.t_q = [self.t_e[0], self.t_e[1], 0];
        } else {
            if middle < 1 || middle >= le {
                return Err(invalid);
            }
            self.num_noise = 2;
            self.t_q = [self.t_e[0], self.t_e[middle as usize], self.t_e[num_env]];
        }
        Ok(())
    }

    fn parse_dtdf(&mut self, br: &mut BitReader) -> Result<(), DecodeError> {
        for d in &mut self.df_env[..self.num_env] {
            *d = br.read_bit()?;
        }
        for d in &mut self.df_noise[..self.num_noise] {
            *d = br.read_bit()?;
        }
        Ok(())
    }

    fn parse_invf(&mut self, br: &mut BitReader, n_q: usize) -> Result<(), DecodeError> {
        for v in &mut self.invf[..n_q] {
            *v = br.read(2)? as u8;
        }
        Ok(())
    }

    fn parse_envelope(&mut self, br: &mut BitReader, ft: &FreqTables, balance: bool) -> Result<(), DecodeError> {
        let books = books();
        let (tb, fb, start_bits) = match (balance, self.amp_res) {
            (false, false) => (&books.t_env_1_5, &books.f_env_1_5, 7),
            (false, true) => (&books.t_env_3_0, &books.f_env_3_0, 6),
            (true, false) => (&books.t_env_bal_1_5, &books.f_env_bal_1_5, 6),
            (true, true) => (&books.t_env_bal_3_0, &books.f_env_bal_3_0, 5),
        };
        for l in 0..self.num_env {
            let bands = if self.freq_res[l] { ft.high.len() - 1 } else { ft.low.len() - 1 };
            let row = &mut self.env[l][..bands];
            if self.df_env[l] {
                for v in row.iter_mut() {
                    *v = tb.decode(br)?;
                }
            } else {
                row[0] = br.read(start_bits)? as i32;
                for v in row[1..].iter_mut() {
                    *v = fb.decode(br)?;
                }
            }
        }
        Ok(())
    }

    fn parse_noise(&mut self, br: &mut BitReader, ft: &FreqTables, balance: bool) -> Result<(), DecodeError> {
        let books = books();
        let (tb, fb) = if balance { (&books.t_noise_bal, &books.f_env_bal_3_0) } else { (&books.t_noise, &books.f_env_3_0) };
        let n_q = ft.noise.len() - 1;
        for q in 0..self.num_noise {
            let row = &mut self.noise[q][..n_q];
            if self.df_noise[q] {
                for v in row.iter_mut() {
                    *v = tb.decode(br)?;
                }
            } else {
                row[0] = br.read(5)? as i32;
                for v in row[1..].iter_mut() {
                    *v = fb.decode(br)?;
                }
            }
        }
        Ok(())
    }

    fn parse_sinusoids(&mut self, br: &mut BitReader, ft: &FreqTables) -> Result<(), DecodeError> {
        self.add_harmonic = [false; 64];
        if br.read_bit()? {
            for v in &mut self.add_harmonic[..ft.high.len() - 1] {
                *v = br.read_bit()?;
            }
        }
        Ok(())
    }
}

/// Everything one SBR extension payload carries for one element.
#[derive(Debug, Clone)]
pub(crate) struct FrameData {
    pub coupling: bool,
    pub ch: [ChannelFrame; 2],
    pub ps: Option<PsData>,
}

/// Parses `sbr_single_channel_element` or `sbr_channel_pair_element`.
pub(crate) fn parse_data(
    br: &mut BitReader,
    pair: bool,
    header: &Header,
    ft: &FreqTables,
    ps_state: Option<&mut super::ps::PsHeaderState>,
) -> Result<FrameData, DecodeError> {
    let n_q = ft.noise.len() - 1;
    let mut d = FrameData { coupling: false, ch: [ChannelFrame::new(), ChannelFrame::new()], ps: None };
    let mut amp_res = header.amp_res;
    if br.read_bit()? {
        br.read(if pair { 8 } else { 4 })?; // reserved
    }
    if !pair {
        let c = &mut d.ch[0];
        c.parse_grid(br, &mut amp_res)?;
        c.amp_res = amp_res;
        c.parse_dtdf(br)?;
        c.parse_invf(br, n_q)?;
        c.parse_envelope(br, ft, false)?;
        c.parse_noise(br, ft, false)?;
        c.parse_sinusoids(br, ft)?;
    } else {
        d.coupling = br.read_bit()?;
        let [c0, c1] = &mut d.ch;
        if d.coupling {
            c0.parse_grid(br, &mut amp_res)?;
            c0.amp_res = amp_res;
            let (df_env, df_noise, invf) = (c1.df_env, c1.df_noise, c1.invf);
            *c1 = c0.clone();
            (c1.df_env, c1.df_noise, c1.invf) = (df_env, df_noise, invf);
            c0.parse_dtdf(br)?;
            c1.parse_dtdf(br)?;
            c0.parse_invf(br, n_q)?;
            c1.invf = c0.invf;
            c0.parse_envelope(br, ft, false)?;
            c0.parse_noise(br, ft, false)?;
            c1.parse_envelope(br, ft, true)?;
            c1.parse_noise(br, ft, true)?;
        } else {
            c0.parse_grid(br, &mut amp_res)?;
            c0.amp_res = amp_res;
            // Each channel's grid decides its own resolution.
            amp_res = header.amp_res;
            c1.parse_grid(br, &mut amp_res)?;
            c1.amp_res = amp_res;
            c0.parse_dtdf(br)?;
            c1.parse_dtdf(br)?;
            c0.parse_invf(br, n_q)?;
            c1.parse_invf(br, n_q)?;
            c0.parse_envelope(br, ft, false)?;
            c1.parse_envelope(br, ft, false)?;
            c0.parse_noise(br, ft, false)?;
            c1.parse_noise(br, ft, false)?;
        }
        c0.parse_sinusoids(br, ft)?;
        c1.parse_sinusoids(br, ft)?;
    }

    // Extended data: parametric stereo for a single channel element, anything else skipped.
    let mut ps_state = ps_state;
    if br.read_bit()? {
        let mut count = br.read(4)? as usize;
        if count == 15 {
            count += br.read(8)? as usize;
        }
        let mut left = 8 * count;
        while left > 7 {
            let id = br.read(2)?;
            left -= 2;
            match (&mut ps_state, id) {
                (Some(state), EXTENSION_ID_PS) if !pair && d.ps.is_none() => {
                    let start = br.position();
                    let mut sub = br.sub_reader(left);
                    d.ps = Some(PsData::parse(&mut sub, state)?);
                    let used = sub.position() - start;
                    br.skip(used)?;
                    left -= used;
                }
                _ => {
                    br.skip(left)?;
                    left = 0;
                }
            }
        }
        br.skip(left)?;
    }
    Ok(d)
}

pub(crate) struct SbrBooks {
    pub t_env_1_5: SignedVlc,
    pub f_env_1_5: SignedVlc,
    pub t_env_bal_1_5: SignedVlc,
    pub f_env_bal_1_5: SignedVlc,
    pub t_env_3_0: SignedVlc,
    pub f_env_3_0: SignedVlc,
    pub t_env_bal_3_0: SignedVlc,
    pub f_env_bal_3_0: SignedVlc,
    pub t_noise: SignedVlc,
    pub t_noise_bal: SignedVlc,
}

/// A codebook of values symmetric around zero: symbol `i` stands for `i - offset`.
pub(crate) struct SignedVlc {
    vlc: Vlc,
    offset: i32,
}

impl SignedVlc {
    pub fn new(codes: &[(u32, u8)]) -> Self {
        Self { vlc: Vlc::new(codes), offset: (codes.len() / 2) as i32 }
    }

    #[inline]
    pub fn decode(&self, br: &mut BitReader) -> Result<i32, DecodeError> {
        Ok(self.vlc.decode(br)? as i32 - self.offset)
    }
}

fn books() -> &'static SbrBooks {
    static B: OnceLock<SbrBooks> = OnceLock::new();
    B.get_or_init(|| SbrBooks {
        t_env_1_5: SignedVlc::new(&t::T_ENV_1_5),
        f_env_1_5: SignedVlc::new(&t::F_ENV_1_5),
        t_env_bal_1_5: SignedVlc::new(&t::T_ENV_BAL_1_5),
        f_env_bal_1_5: SignedVlc::new(&t::F_ENV_BAL_1_5),
        t_env_3_0: SignedVlc::new(&t::T_ENV_3_0),
        f_env_3_0: SignedVlc::new(&t::F_ENV_3_0),
        t_env_bal_3_0: SignedVlc::new(&t::T_ENV_BAL_3_0),
        f_env_bal_3_0: SignedVlc::new(&t::F_ENV_BAL_3_0),
        t_noise: SignedVlc::new(&t::T_NOISE_3_0),
        t_noise_bal: SignedVlc::new(&t::T_NOISE_BAL_3_0),
    })
}
