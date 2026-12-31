//! Modular images: integer channels coded with a meta-adaptive context tree
//! and predictors, under reversible transforms (colour transforms, palettes
//! and the squeeze wavelet).
//!
//! The predictors, the weighted predictor, the tree layout and the
//! transforms follow libjxl, Copyright (c) the JPEG XL Project Authors,
//! BSD-3-Clause.

use super::bits::{unpack_signed, Bits, U};
use super::entropy::{Code, Reader};
use super::{bad, Res};

/// Most samples a modular image may hold across its channels.
const MAX_SAMPLES: u64 = 1 << 30;
const MAX_CHANNELS: usize = 1 << 16;
/// Properties that are not taken from earlier channels.
pub(crate) const NUM_NONREF_PROPS: usize = 16;

#[derive(Clone, Debug, Default)]
pub(crate) struct Channel {
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) hshift: i32,
    pub(crate) vshift: i32,
    pub(crate) data: Vec<i32>,
}

impl Channel {
    pub(crate) fn new(w: usize, h: usize, hshift: i32, vshift: i32) -> Self {
        Channel { w, h, hshift, vshift, data: Vec::new() }
    }

    /// Makes sure the samples exist, zeroed.
    pub(crate) fn alloc(&mut self) {
        if self.data.len() != self.w * self.h {
            self.data = vec![0; self.w * self.h];
        }
    }

    #[inline]
    pub(crate) fn row(&self, y: usize) -> &[i32] {
        &self.data[y * self.w..(y + 1) * self.w]
    }

    #[inline]
    pub(crate) fn row_mut(&mut self, y: usize) -> &mut [i32] {
        &mut self.data[y * self.w..(y + 1) * self.w]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WpHeader {
    pub(crate) p1: i64,
    pub(crate) p2: i64,
    pub(crate) p3: [i64; 5],
    pub(crate) w: [u32; 4],
}

impl Default for WpHeader {
    fn default() -> Self {
        WpHeader { p1: 16, p2: 10, p3: [7, 7, 7, 0, 0], w: [13, 12, 12, 12] }
    }
}

impl WpHeader {
    fn read(br: &mut Bits) -> Self {
        if br.bit() {
            return WpHeader::default();
        }
        let p1 = br.read(5) as i64;
        let p2 = br.read(5) as i64;
        let mut p3 = [0i64; 5];
        for v in p3.iter_mut() {
            *v = br.read(5) as i64;
        }
        let mut w = [0u32; 4];
        for v in w.iter_mut() {
            *v = br.read(4);
        }
        WpHeader { p1, p2, p3, w }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SqueezeStep {
    pub(crate) horizontal: bool,
    pub(crate) in_place: bool,
    pub(crate) begin: usize,
    pub(crate) num: usize,
}

#[derive(Clone, Debug)]
pub(crate) enum Transform {
    Rct { begin: usize, kind: u32 },
    Palette { begin: usize, num: usize, colours: usize, deltas: usize, predictor: u8 },
    Squeeze(Vec<SqueezeStep>),
}

const BEGIN_C: [U; 4] = [U::Bits(3, 0), U::Bits(6, 8), U::Bits(10, 72), U::Bits(13, 1096)];

impl Transform {
    fn read(br: &mut Bits) -> Res<Self> {
        match br.read(2) {
            0 => {
                let begin = br.u32(BEGIN_C) as usize;
                let kind = br.u32([U::Val(6), U::Bits(2, 0), U::Bits(4, 2), U::Bits(6, 10)]);
                if kind >= 42 {
                    return Err(bad("an unknown colour transform"));
                }
                Ok(Transform::Rct { begin, kind })
            }
            1 => {
                let begin = br.u32(BEGIN_C) as usize;
                let num = br.u32([U::Val(1), U::Val(3), U::Val(4), U::Bits(13, 1)]) as usize;
                let colours = br.u32([U::Bits(8, 0), U::Bits(10, 256), U::Bits(12, 1280), U::Bits(16, 5376)]) as usize;
                let deltas = br.u32([U::Val(0), U::Bits(8, 1), U::Bits(10, 257), U::Bits(16, 1281)]) as usize;
                let predictor = br.read(4) as u8;
                if predictor >= 14 {
                    return Err(bad("an unknown palette predictor"));
                }
                Ok(Transform::Palette { begin, num, colours, deltas, predictor })
            }
            2 => {
                let n = br.u32([U::Val(0), U::Bits(4, 1), U::Bits(6, 9), U::Bits(8, 41)]);
                let mut steps = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    let horizontal = br.bit();
                    let in_place = br.bit();
                    let begin = br.u32(BEGIN_C) as usize;
                    let num = br.u32([U::Val(1), U::Val(2), U::Val(3), U::Bits(4, 4)]) as usize;
                    steps.push(SqueezeStep { horizontal, in_place, begin, num });
                }
                Ok(Transform::Squeeze(steps))
            }
            _ => Err(bad("an unknown modular transform")),
        }
    }
}

/// The channels of one modular stream and what was done to them.
#[derive(Clone, Debug, Default)]
pub(crate) struct Image {
    pub(crate) channels: Vec<Channel>,
    pub(crate) nb_meta: usize,
    pub(crate) transforms: Vec<Transform>,
    pub(crate) wp: WpHeader,
    pub(crate) bit_depth: u32,
}

fn check_equal(img: &Image, c1: usize, c2: usize) -> Res<()> {
    if c2 >= img.channels.len() || c2 < c1 || (c1 < img.nb_meta && c2 >= img.nb_meta) {
        return Err(bad("a transform over channels that do not exist"));
    }
    let a = &img.channels[c1];
    for b in &img.channels[c1 + 1..=c2] {
        if a.w != b.w || a.h != b.h || a.hshift != b.hshift || a.vshift != b.vshift {
            return Err(bad("a transform over channels of different sizes"));
        }
    }
    Ok(())
}

fn default_squeeze(img: &Image) -> Res<Vec<SqueezeStep>> {
    let nb = img.channels.len() - img.nb_meta;
    let first = img.channels.get(img.nb_meta).ok_or_else(|| bad("a squeeze without channels"))?;
    let (mut w, mut h) = (first.w, first.h);
    let mut out = Vec::new();
    if nb > 2 && img.channels[img.nb_meta + 1].w == w && img.channels[img.nb_meta + 1].h == h {
        let s = SqueezeStep { horizontal: true, in_place: false, begin: img.nb_meta + 1, num: 2 };
        out.push(s);
        out.push(SqueezeStep { horizontal: false, ..s });
    }
    let mut s = SqueezeStep { horizontal: false, in_place: true, begin: img.nb_meta, num: nb };
    if w <= h && h > 8 {
        out.push(s);
        h = h.div_ceil(2);
    }
    while w > 8 || h > 8 {
        if w > 8 {
            s.horizontal = true;
            out.push(s);
            w = w.div_ceil(2);
        }
        if h > 8 {
            s.horizontal = false;
            out.push(s);
            h = h.div_ceil(2);
        }
    }
    Ok(out)
}

impl Image {
    /// Channels of `w` x `h` with no shift.
    pub(crate) fn new(sizes: &[(usize, usize, i32, i32)], bit_depth: u32) -> Self {
        Image {
            channels: sizes.iter().map(|&(w, h, hs, vs)| Channel::new(w, h, hs, vs)).collect(),
            nb_meta: 0,
            transforms: Vec::new(),
            wp: WpHeader::default(),
            bit_depth,
        }
    }

    fn meta_apply(&mut self, t: &mut Transform) -> Res<()> {
        match t {
            Transform::Rct { begin, .. } => check_equal(self, *begin, *begin + 2),
            Transform::Palette { begin, num, colours, deltas, .. } => {
                let (begin, num) = (*begin, *num);
                let end = begin + num - 1;
                check_equal(self, begin, end)?;
                if begin < self.nb_meta {
                    if end >= self.nb_meta {
                        return Err(bad("a palette over meta and plain channels"));
                    }
                    self.nb_meta = self.nb_meta + 2 - num;
                } else {
                    self.nb_meta += 1;
                }
                let w = *colours + *deltas;
                if (w * num) as u64 > 1 << 24 {
                    return Err(bad("a palette too large"));
                }
                self.channels.drain(begin + 1..=end);
                self.channels.insert(0, Channel::new(w, num, -1, -1));
                Ok(())
            }
            Transform::Squeeze(steps) => {
                if steps.is_empty() {
                    *steps = default_squeeze(self)?;
                }
                for s in steps.iter() {
                    let (begin, end) = (s.begin, s.begin + s.num - 1);
                    if end >= self.channels.len() {
                        return Err(bad("a squeeze over channels that do not exist"));
                    }
                    if begin < self.nb_meta {
                        if end >= self.nb_meta || !s.in_place {
                            return Err(bad("a squeeze of meta channels"));
                        }
                        self.nb_meta += s.num;
                    }
                    let offset = if s.in_place { end + 1 } else { self.channels.len() };
                    for c in begin..=end {
                        let ch = &mut self.channels[c];
                        if ch.hshift > 30 || ch.vshift > 30 {
                            return Err(bad("too many squeezes"));
                        }
                        if ch.w == 0 || ch.h == 0 {
                            return Err(bad("a squeeze of an empty channel"));
                        }
                        let (mut w, mut h) = (ch.w, ch.h);
                        if s.horizontal {
                            ch.w = w.div_ceil(2);
                            if ch.hshift >= 0 {
                                ch.hshift += 1;
                            }
                            w -= ch.w;
                        } else {
                            ch.h = h.div_ceil(2);
                            if ch.vshift >= 0 {
                                ch.vshift += 1;
                            }
                            h -= ch.h;
                        }
                        let r = Channel::new(w, h, ch.hshift, ch.vshift);
                        self.channels.insert(offset + (c - begin), r);
                    }
                    if self.channels.len() > MAX_CHANNELS {
                        return Err(bad("too many channels"));
                    }
                }
                Ok(())
            }
        }
    }

    /// Reverses the transforms, last first.
    pub(crate) fn undo_transforms(&mut self) -> Res<()> {
        while let Some(t) = self.transforms.pop() {
            match t {
                Transform::Rct { begin, kind } => inv_rct(self, begin, kind)?,
                Transform::Palette { begin, colours, deltas, predictor, .. } => {
                    inv_palette(self, begin, colours, deltas, predictor)?
                }
                Transform::Squeeze(steps) => inv_squeeze(self, &steps)?,
            }
        }
        Ok(())
    }
}

/// One node of a context tree; leaves have `prop` -1.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Node {
    pub(crate) prop: i32,
    pub(crate) split: i32,
    /// Children for inner nodes (`left` taken when the property is above
    /// the split), the context for leaves.
    pub(crate) left: u32,
    pub(crate) right: u32,
    pub(crate) predictor: u8,
    pub(crate) offset: i32,
    pub(crate) mul: u32,
}

/// A context tree with its entropy code.
pub(crate) struct Tree {
    pub(crate) nodes: Vec<Node>,
    pub(crate) code: Code,
}

impl Tree {
    pub(crate) fn read(br: &mut Bits, limit: usize) -> Res<Self> {
        let limit = limit.min(1 << 22);
        let tcode = Code::read(br, 6)?;
        let mut r = Reader::new(&tcode, br);
        let mut nodes: Vec<Node> = Vec::new();
        let mut to_decode = 1usize;
        let mut leaves = 0u32;
        while to_decode > 0 {
            if nodes.len() > limit {
                return Err(bad("a context tree too large"));
            }
            if nodes.len() & 255 == 0 {
                br.check()?;
            }
            to_decode -= 1;
            let prop = r.read(br, 1);
            if prop > 256 {
                return Err(bad("a tree property out of range"));
            }
            if prop == 0 {
                let predictor = r.read(br, 2);
                if predictor >= 14 {
                    return Err(bad("an unknown predictor"));
                }
                let offset = unpack_signed(r.read(br, 3));
                let mul_log = r.read(br, 4);
                if mul_log >= 31 {
                    return Err(bad("a multiplier out of range"));
                }
                let mul_bits = r.read(br, 5);
                if mul_bits >= (1 << (31 - mul_log)) - 1 {
                    return Err(bad("a multiplier out of range"));
                }
                nodes.push(Node {
                    prop: -1,
                    split: 0,
                    left: leaves,
                    right: 0,
                    predictor: predictor as u8,
                    offset,
                    mul: (mul_bits + 1) << mul_log,
                });
                leaves += 1;
            } else {
                let split = unpack_signed(r.read(br, 0));
                let at = nodes.len() + to_decode;
                nodes.push(Node {
                    prop: prop as i32 - 1,
                    split,
                    left: at as u32 + 1,
                    right: at as u32 + 2,
                    predictor: 0,
                    offset: 0,
                    mul: 1,
                });
                to_decode += 2;
            }
        }
        br.check()?;
        r.finish()?;
        let code = Code::read(br, leaves as usize)?;
        Ok(Tree { nodes, code })
    }
}

/// The tree with the channel and stream properties decided.
struct Pruned {
    nodes: Vec<Node>,
    /// Highest property used, plus one.
    num_props: usize,
    use_wp: bool,
}

fn prune(tree: &[Node], channel: i32, stream: i32) -> Pruned {
    let resolve = |mut i: usize| {
        loop {
            let n = tree[i];
            if n.prop < 0 || n.prop >= 2 {
                return i;
            }
            let v = if n.prop == 0 { channel } else { stream };
            i = if v > n.split { n.left as usize } else { n.right as usize };
        }
    };
    let mut out: Vec<Node> = Vec::new();
    let mut num_props = 0;
    let mut use_wp = false;
    // Breadth first, children placed after their parent.
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(resolve(0));
    while let Some(i) = queue.pop_front() {
        let mut n = tree[i];
        if n.prop < 0 {
            use_wp |= n.predictor == 6;
        } else {
            num_props = num_props.max(n.prop as usize + 1);
            use_wp |= n.prop == 15;
            let base = out.len() + queue.len() + 1;
            queue.push_back(resolve(n.left as usize));
            queue.push_back(resolve(n.right as usize));
            n.left = base as u32;
            n.right = base as u32 + 1;
        }
        out.push(n);
    }
    Pruned { nodes: out, num_props, use_wp }
}

/// The weighted predictor's state over two rows.
pub(crate) struct Wp {
    h: WpHeader,
    w: usize,
    pred_errors: [Vec<u32>; 4],
    error: Vec<i32>,
    prediction: [i64; 4],
    pred: i64,
}

const DIV_LOOKUP: [u32; 64] = {
    let mut t = [0u32; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = (1 << 24) / (i as u32 + 1);
        i += 1;
    }
    t
};

#[inline(always)]
fn error_weight(x: u32, maxweight: u32) -> u32 {
    let floor_log = 63 - (x as u64 + 1).leading_zeros() as i32;
    let shift = (floor_log - 5).max(0);
    4 + (maxweight.wrapping_mul(DIV_LOOKUP[(x >> shift) as usize]) >> shift)
}

impl Wp {
    pub(crate) fn new(h: WpHeader, w: usize) -> Self {
        let n = (w + 2) * 2;
        Wp {
            h,
            w,
            pred_errors: [vec![0; n], vec![0; n], vec![0; n], vec![0; n]],
            error: vec![0; n],
            prediction: [0; 4],
            pred: 0,
        }
    }

    /// The prediction and the largest neighbouring error (property 15).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict(&mut self, x: usize, y: usize, n: i64, w: i64, ne: i64, nw: i64, nn: i64) -> (i64, i32) {
        let xs = self.w;
        let cur_row = if y & 1 != 0 { 0 } else { xs + 2 };
        let prev_row = if y & 1 != 0 { xs + 2 } else { 0 };
        let pos_n = prev_row + x;
        let pos_ne = if x + 1 < xs { pos_n + 1 } else { pos_n };
        let pos_nw = if x > 0 { pos_n - 1 } else { pos_n };
        let mut weights = [0u32; 4];
        for (i, wt) in weights.iter_mut().enumerate() {
            let pe = &self.pred_errors[i];
            let s = pe[pos_n].wrapping_add(pe[pos_ne]).wrapping_add(pe[pos_nw]);
            *wt = error_weight(s, self.h.w[i]);
        }
        let (n, w, ne, nw, nn) = (n << 3, w << 3, ne << 3, nw << 3, nn << 3);
        let te_w = if x == 0 { 0 } else { self.error[cur_row + x - 1] as i64 };
        let te_n = self.error[pos_n] as i64;
        let te_nw = self.error[pos_nw] as i64;
        let sum_wn = te_n + te_w;
        let te_ne = self.error[pos_ne] as i64;
        let mut p = te_w;
        if te_n.abs() > p.abs() {
            p = te_n;
        }
        if te_nw.abs() > p.abs() {
            p = te_nw;
        }
        if te_ne.abs() > p.abs() {
            p = te_ne;
        }
        let h = &self.h;
        self.prediction[0] = w.wrapping_add(ne).wrapping_sub(n);
        self.prediction[1] = n.wrapping_sub((sum_wn + te_ne).wrapping_mul(h.p1) >> 5);
        self.prediction[2] = w.wrapping_sub((sum_wn + te_nw).wrapping_mul(h.p2) >> 5);
        self.prediction[3] = n.wrapping_sub(
            (te_nw * h.p3[0] + te_n * h.p3[1] + te_ne * h.p3[2])
                .wrapping_add((nn - n).wrapping_mul(h.p3[3]))
                .wrapping_add((nw - w).wrapping_mul(h.p3[4]))
                >> 5,
        );
        // Weighted average.
        let mut weight_sum: u32 = weights.iter().fold(0u32, |a, &b| a.wrapping_add(b));
        let log_weight = 31 - weight_sum.leading_zeros();
        weight_sum = 0;
        for wt in weights.iter_mut() {
            *wt >>= log_weight - 4;
            weight_sum += *wt;
        }
        let mut sum = (weight_sum as i64 >> 1) - 1;
        for i in 0..4 {
            sum = sum.wrapping_add(self.prediction[i].wrapping_mul(weights[i] as i64));
        }
        let mut pred = sum.wrapping_mul(DIV_LOOKUP[weight_sum as usize - 1] as i64) >> 24;
        if ((te_n ^ te_w) | (te_n ^ te_nw)) <= 0 {
            let mx = w.max(ne.max(n));
            let mn = w.min(ne.min(n));
            pred = pred.clamp(mn, mx);
        }
        self.pred = pred;
        ((pred + 3) >> 3, p as i32)
    }

    #[inline(always)]
    pub(crate) fn update(&mut self, val: i32, x: usize, y: usize) {
        let xs = self.w;
        let cur_row = if y & 1 != 0 { 0 } else { xs + 2 };
        let prev_row = if y & 1 != 0 { xs + 2 } else { 0 };
        let val = (val as i64) << 3;
        self.error[cur_row + x] = self.pred.wrapping_sub(val) as i32;
        for i in 0..4 {
            let err = ((self.prediction[i].wrapping_sub(val)).unsigned_abs().wrapping_add(3) >> 3) as u32;
            self.pred_errors[i][cur_row + x] = err;
            let e = &mut self.pred_errors[i][prev_row + x + 1];
            *e = e.wrapping_add(err);
        }
    }
}

#[inline(always)]
pub(crate) fn clamped_gradient(n: i64, w: i64, l: i64) -> i64 {
    let m = n.min(w);
    let mx = n.max(w);
    let grad = (n as i32).wrapping_add(w as i32).wrapping_sub(l as i32) as i64;
    if l < m {
        mx
    } else if l > mx {
        m
    } else {
        grad
    }
}

/// Neighbours of a sample with the edge rules applied:
/// left, top, topleft, topright, leftleft, toptop, toprightright.
#[derive(Clone, Copy)]
pub(crate) struct Nb {
    pub(crate) w: i64,
    pub(crate) n: i64,
    pub(crate) nw: i64,
    pub(crate) ne: i64,
    pub(crate) ww: i64,
    pub(crate) nn: i64,
    pub(crate) nee: i64,
}

#[inline(always)]
pub(crate) fn neighbours(row: &[i32], prev: Option<&[i32]>, prev2: Option<&[i32]>, x: usize) -> Nb {
    let wd = row.len();
    let left = if x > 0 {
        row[x - 1] as i64
    } else if let Some(p) = prev {
        p[x] as i64
    } else {
        0
    };
    let (top, topleft, topright, toprightright) = match prev {
        Some(p) => {
            let top = p[x] as i64;
            let tl = if x > 0 { p[x - 1] as i64 } else { left };
            let tr = if x + 1 < wd { p[x + 1] as i64 } else { top };
            let trr = if x + 2 < wd { p[x + 2] as i64 } else { tr };
            (top, tl, tr, trr)
        }
        None => (left, left, left, left),
    };
    let leftleft = if x > 1 { row[x - 2] as i64 } else { left };
    let toptop = match prev2 {
        Some(p) => p[x] as i64,
        None => top,
    };
    Nb { w: left, n: top, nw: topleft, ne: topright, ww: leftleft, nn: toptop, nee: toprightright }
}

#[inline(always)]
pub(crate) fn predict(p: u8, nb: &Nb, wp: i64) -> i64 {
    match p {
        0 => 0,
        1 => nb.w,
        2 => nb.n,
        3 => (nb.w + nb.n) / 2,
        4 => {
            let p = nb.w + nb.n - nb.nw;
            if (p - nb.w).abs() < (p - nb.n).abs() { nb.w } else { nb.n }
        }
        5 => clamped_gradient(nb.n, nb.w, nb.nw),
        6 => wp,
        7 => nb.ne,
        8 => nb.nw,
        9 => nb.ww,
        10 => (nb.w + nb.nw) / 2,
        11 => (nb.n + nb.nw) / 2,
        12 => (nb.n + nb.ne) / 2,
        _ => (6 * nb.n - 2 * nb.nn + 7 * nb.w + nb.ww + nb.nee + 3 * nb.ne + 8) / 16,
    }
}

#[inline(always)]
fn make_pixel(token: u32, mul: u32, guess: i64) -> i32 {
    (unpack_signed(token) as i64).wrapping_mul(mul as i64).wrapping_add(guess) as i32
}

/// Fills `refs` with the four reference properties per earlier channel of
/// the same size, for row `y`.
fn reference_row(prev: &[Channel], cur: &Channel, y: usize, nref: usize, refs: &mut [i32]) {
    refs.fill(0);
    let mut k = 0;
    for ch in prev.iter().rev() {
        if k >= nref {
            break;
        }
        if ch.w != cur.w || ch.h != cur.h || ch.hshift != cur.hshift || ch.vshift != cur.vshift {
            continue;
        }
        let row = ch.row(y);
        let above = if y > 0 { Some(ch.row(y - 1)) } else { None };
        for x in 0..cur.w {
            let v = row[x] as i64;
            let left = if x > 0 { row[x - 1] as i64 } else { 0 };
            let (top, tl) = match above {
                Some(a) => (a[x] as i64, if x > 0 { a[x - 1] as i64 } else { left }),
                None => (left, left),
            };
            let pred = clamped_gradient(left, top, tl);
            let o = x * nref * 4 + k * 4;
            refs[o] = v.unsigned_abs() as i32;
            refs[o + 1] = v as i32;
            refs[o + 2] = (v - pred).unsigned_abs() as i32;
            refs[o + 3] = (v - pred) as i32;
        }
        k += 1;
    }
}

fn decode_channel(
    br: &mut Bits,
    r: &mut Reader,
    tree: &[Node],
    wp_header: &WpHeader,
    channels: &mut [Channel],
    chan: usize,
    stream: u32,
) -> Res<()> {
    let (prev, rest) = channels.split_at_mut(chan);
    let ch = &mut rest[0];
    ch.alloc();
    let (w, h) = (ch.w, ch.h);
    if w == 0 || h == 0 {
        return Ok(());
    }
    let pruned = prune(tree, chan as i32, stream as i32);
    let nodes = &pruned.nodes;
    let code = r.code();
    if nodes.len() == 1 {
        let leaf = nodes[0];
        let ctx = leaf.left as usize;
        if leaf.predictor == 0
            && let Some(v) = code.single_value(ctx)
        {
            let v = make_pixel(v, leaf.mul, leaf.offset as i64);
            ch.data.fill(v);
            return Ok(());
        }
        let mut wp = if leaf.predictor == 6 { Some(Wp::new(*wp_header, w)) } else { None };
        for y in 0..h {
            let (done, cur) = ch.data.split_at_mut(y * w);
            let row = &mut cur[..w];
            let prev = if y > 0 { Some(&done[(y - 1) * w..y * w]) } else { None };
            let prev2 = if y > 1 { Some(&done[(y - 2) * w..(y - 1) * w]) } else { None };
            match leaf.predictor {
                0 => {
                    for v in row.iter_mut() {
                        *v = make_pixel(r.read(br, ctx), leaf.mul, leaf.offset as i64);
                    }
                }
                5 if leaf.mul == 1 && leaf.offset == 0 => {
                    for x in 0..w {
                        let left = if x > 0 {
                            row[x - 1] as i64
                        } else if let Some(p) = prev {
                            p[x] as i64
                        } else {
                            0
                        };
                        let (top, tl) = match prev {
                            Some(p) => (p[x] as i64, if x > 0 { p[x - 1] as i64 } else { left }),
                            None => (left, left),
                        };
                        let g = clamped_gradient(top, left, tl);
                        row[x] = make_pixel(r.read(br, ctx), 1, g);
                    }
                }
                p => {
                    for x in 0..w {
                        let nb = neighbours(row, prev, prev2, x);
                        let wpv = match wp.as_mut() {
                            Some(s) => s.predict(x, y, nb.n, nb.w, nb.ne, nb.nw, nb.nn).0,
                            None => 0,
                        };
                        let g = leaf.offset as i64 + predict(p, &nb, wpv);
                        row[x] = make_pixel(r.read(br, ctx), leaf.mul, g);
                        if let Some(s) = wp.as_mut() {
                            s.update(row[x], x, y);
                        }
                    }
                }
            }
            br.check()?;
        }
        return Ok(());
    }

    let num_props = pruned.num_props.max(NUM_NONREF_PROPS);
    let nref = (num_props - NUM_NONREF_PROPS).div_ceil(4);
    let mut props = vec![0i32; NUM_NONREF_PROPS + nref * 4];
    props[0] = chan as i32;
    props[1] = stream as i32;
    let mut refs = vec![0i32; w * nref * 4];
    let mut wp = if pruned.use_wp { Some(Wp::new(*wp_header, w)) } else { None };
    for y in 0..h {
        if nref > 0 {
            reference_row(prev, ch, y, nref, &mut refs);
        }
        let (done, cur) = ch.data.split_at_mut(y * w);
        let row = &mut cur[..w];
        let prev_row = if y > 0 { Some(&done[(y - 1) * w..y * w]) } else { None };
        let prev2 = if y > 1 { Some(&done[(y - 2) * w..(y - 1) * w]) } else { None };
        props[2] = y as i32;
        props[9] = 0;
        for x in 0..w {
            let nb = neighbours(row, prev_row, prev2, x);
            props[3] = x as i32;
            props[4] = nb.n.unsigned_abs() as i32;
            props[5] = nb.w.unsigned_abs() as i32;
            props[6] = nb.n as i32;
            props[7] = nb.w as i32;
            props[8] = (nb.w - props[9] as i64) as i32;
            props[9] = (nb.w + nb.n - nb.nw) as i32;
            props[10] = (nb.w - nb.nw) as i32;
            props[11] = (nb.nw - nb.n) as i32;
            props[12] = (nb.n - nb.ne) as i32;
            props[13] = (nb.n - nb.nn) as i32;
            props[14] = (nb.w - nb.ww) as i32;
            let mut wpv = 0;
            if let Some(s) = wp.as_mut() {
                let (p, e) = s.predict(x, y, nb.n, nb.w, nb.ne, nb.nw, nb.nn);
                wpv = p;
                props[15] = e;
            }
            if nref > 0 {
                props[NUM_NONREF_PROPS..].copy_from_slice(&refs[x * nref * 4..(x + 1) * nref * 4]);
            }
            let mut i = 0usize;
            let leaf = loop {
                let n = &nodes[i];
                if n.prop < 0 {
                    break n;
                }
                i = if props[n.prop as usize] > n.split { n.left as usize } else { n.right as usize };
            };
            let g = leaf.offset as i64 + predict(leaf.predictor, &nb, wpv);
            row[x] = make_pixel(r.read(br, leaf.left as usize), leaf.mul, g);
            if let Some(s) = wp.as_mut() {
                s.update(row[x], x, y);
            }
        }
        br.check()?;
    }
    Ok(())
}

/// Reads a modular stream into `img`, whose channels are set up by the
/// caller. Channels wider or taller than `max_chan_size` (other than meta
/// channels) and all after them are left for the groups. Transforms are
/// applied to the channel list but not undone.
pub(crate) fn read_stream(
    br: &mut Bits,
    img: &mut Image,
    stream: u32,
    global: Option<&Tree>,
    max_chan_size: usize,
) -> Res<()> {
    if img.channels.is_empty() {
        return Ok(());
    }
    let use_global = br.bit();
    img.wp = WpHeader::read(br);
    let nb_transforms = br.u32([U::Val(0), U::Val(1), U::Bits(4, 2), U::Bits(8, 18)]);
    br.check()?;
    for _ in 0..nb_transforms {
        let mut t = Transform::read(br)?;
        br.check()?;
        img.meta_apply(&mut t)?;
        img.transforms.push(t);
    }
    let mut total = 0u64;
    for c in &img.channels {
        total += c.w as u64 * c.h as u64;
    }
    if total > MAX_SAMPLES {
        return Err(bad("a modular image too large"));
    }
    let limit = |i: usize, c: &Channel| i >= img.nb_meta && (c.w > max_chan_size || c.h > max_chan_size);
    let mut count = 0;
    let mut dist_mult = 0;
    let mut pixels = 0u64;
    for (i, c) in img.channels.iter().enumerate() {
        if limit(i, c) {
            break;
        }
        if c.w == 0 || c.h == 0 {
            continue;
        }
        dist_mult = dist_mult.max(c.w);
        pixels += c.w as u64 * c.h as u64;
        count += 1;
    }
    if count == 0 {
        return Ok(());
    }
    let local;
    let tree = if use_global {
        global.ok_or_else(|| bad("a global tree that is missing"))?
    } else {
        let lim = (1024 + pixels).min(1 << 20) as usize;
        local = Tree::read(br, lim)?;
        &local
    };
    let mut r = Reader::new(&tree.code, br);
    r.set_dist_multiplier(dist_mult as u32);
    let n = img.channels.len();
    for i in 0..n {
        let c = &img.channels[i];
        if limit(i, c) {
            break;
        }
        if c.w == 0 || c.h == 0 {
            continue;
        }
        decode_channel(br, &mut r, &tree.nodes, &img.wp, &mut img.channels, i, stream)?;
        br.check()?;
    }
    r.finish()?;
    Ok(())
}

/// Reads a whole stream and undoes its transforms.
pub(crate) fn read_full(br: &mut Bits, img: &mut Image, stream: u32, global: Option<&Tree>) -> Res<()> {
    read_stream(br, img, stream, global, usize::MAX)?;
    for c in img.channels.iter_mut() {
        c.alloc();
    }
    img.undo_transforms()
}

fn inv_rct(img: &mut Image, begin: usize, kind: u32) -> Res<()> {
    check_equal(img, begin, begin + 2)?;
    if kind == 0 {
        return Ok(());
    }
    let perm = (kind / 7) as usize;
    let custom = kind % 7;
    let o = [begin + perm % 3, begin + (perm + 1 + perm / 3) % 3, begin + (perm + 2 - perm / 3) % 3];
    for c in &mut img.channels[begin..begin + 3] {
        c.alloc();
    }
    let mut a = std::mem::take(&mut img.channels[begin].data);
    let mut b = std::mem::take(&mut img.channels[begin + 1].data);
    let mut c = std::mem::take(&mut img.channels[begin + 2].data);
    if custom == 6 {
        for i in 0..a.len() {
            let (y, co, cg) = (a[i], b[i], c[i]);
            let tmp = y.wrapping_sub(cg >> 1);
            let g = cg.wrapping_add(tmp);
            let bb = tmp.wrapping_sub(co >> 1);
            let r = bb.wrapping_add(co);
            a[i] = r;
            b[i] = g;
            c[i] = bb;
        }
    } else {
        let second = custom >> 1;
        let third = custom & 1;
        for i in 0..a.len() {
            let first = a[i];
            let mut s = b[i];
            let mut t = c[i];
            if third != 0 {
                t = t.wrapping_add(first);
            }
            if second == 1 {
                s = s.wrapping_add(first);
            } else if second == 2 {
                s = s.wrapping_add(first.wrapping_add(t) >> 1);
            }
            b[i] = s;
            c[i] = t;
        }
    }
    img.channels[o[0]].data = a;
    img.channels[o[1]].data = b;
    img.channels[o[2]].data = c;
    Ok(())
}

#[rustfmt::skip]
const DELTA_PALETTE: [[i32; 3]; 72] = [
    [0, 0, 0], [4, 4, 4], [11, 0, 0], [0, 0, -13], [0, -12, 0], [-10, -10, -10],
    [-18, -18, -18], [-27, -27, -27], [-18, -18, 0], [0, 0, -32], [-32, 0, 0], [-37, -37, -37],
    [0, -32, -32], [24, 24, 45], [50, 50, 50], [-45, -24, -24], [-24, -45, -45], [0, -24, -24],
    [-34, -34, 0], [-24, 0, -24], [-45, -45, -24], [64, 64, 64], [-32, 0, -32], [0, -32, 0],
    [-32, 0, 32], [-24, -45, -24], [45, 24, 45], [24, -24, -45], [-45, -24, 24], [80, 80, 80],
    [64, 0, 0], [0, 0, -64], [0, -64, -64], [-24, -24, 45], [96, 96, 96], [64, 64, 0],
    [45, -24, -24], [34, -34, 0], [112, 112, 112], [24, -45, -45], [45, 45, -24], [0, -32, 32],
    [24, -24, 45], [0, 96, 96], [45, -24, 24], [24, -45, -24], [-24, -45, 24], [0, -64, 0],
    [96, 0, 0], [128, 128, 128], [64, 0, 64], [144, 144, 144], [96, 96, 0], [-36, -36, 36],
    [45, -24, -45], [45, -45, -24], [0, 0, -96], [0, 128, 128], [0, 96, 0], [45, 24, -45],
    [-128, 0, 0], [24, -45, 24], [-45, 24, -45], [64, 0, -64], [64, -64, -64], [96, 0, 96],
    [45, -45, 24], [24, 45, -45], [64, 64, -64], [128, 128, 0], [0, 0, -128], [-24, 45, -45],
];

fn palette_value(palette: &Channel, index: i32, c: usize, bit_depth: u32) -> i32 {
    let size = palette.w as i64;
    let index = index as i64;
    if index < 0 {
        if c >= 3 {
            return 0;
        }
        let i = (-(index + 1)) % (1 + 2 * (DELTA_PALETTE.len() as i64 - 1));
        let mut v = DELTA_PALETTE[((i + 1) >> 1) as usize][c];
        if i & 1 == 0 {
            v = -v;
        }
        if bit_depth > 8 {
            v = v.wrapping_mul(1 << (bit_depth - 8));
        }
        v
    } else if index >= size && index < size + 64 {
        if c >= 3 {
            return 0;
        }
        let i = (index - size) >> (2 * c);
        let scale = ((i % 4) as u64 * ((1u64 << bit_depth) - 1)) >> 2;
        scale as i32 + (1 << bit_depth.saturating_sub(3))
    } else if index >= size + 64 {
        if c >= 3 {
            return 0;
        }
        let mut i = index - size - 64;
        if c == 1 {
            i /= 5;
        } else if c == 2 {
            i /= 25;
        }
        (((i % 5) as u64 * ((1u64 << bit_depth) - 1)) >> 2) as i32
    } else {
        palette.data[c * palette.w + index as usize]
    }
}

fn inv_palette(img: &mut Image, begin: usize, _colours: usize, deltas: usize, predictor: u8) -> Res<()> {
    if img.nb_meta < 1 || img.channels.is_empty() {
        return Err(bad("a palette without its colours"));
    }
    let nb = img.channels[0].h;
    let c0 = begin + 1;
    if c0 >= img.channels.len() || nb < 1 {
        return Err(bad("a palette over channels that do not exist"));
    }
    for c in img.channels.iter_mut() {
        c.alloc();
    }
    let (w, h, hs, vs) = {
        let c = &img.channels[c0];
        (c.w, c.h, c.hshift, c.vshift)
    };
    for _ in 1..nb {
        let mut c = Channel::new(w, h, hs, vs);
        c.alloc();
        img.channels.insert(c0 + 1, c);
    }
    let bit_depth = img.bit_depth.min(24);
    let palette = std::mem::take(&mut img.channels[0]);
    if w > 0 {
        let indices = std::mem::take(&mut img.channels[c0].data);
        if deltas == 0 && predictor == 0 {
            for (c, ch) in img.channels[c0..c0 + nb].iter_mut().enumerate() {
                ch.data = vec![0; w * h];
                for (o, &i) in ch.data.iter_mut().zip(&indices) {
                    let i = if nb == 1 { i.max(0).min(palette.w as i32 - 1) } else { i };
                    *o = palette_value(&palette, i, c, bit_depth);
                }
            }
        } else {
            for (c, ch) in img.channels[c0..c0 + nb].iter_mut().enumerate() {
                ch.data = vec![0; w * h];
                let mut wp = if predictor == 6 { Some(Wp::new(img.wp, w)) } else { None };
                for y in 0..h {
                    let (done, cur) = ch.data.split_at_mut(y * w);
                    let row = &mut cur[..w];
                    let prev = if y > 0 { Some(&done[(y - 1) * w..y * w]) } else { None };
                    let prev2 = if y > 1 { Some(&done[(y - 2) * w..(y - 1) * w]) } else { None };
                    for x in 0..w {
                        let index = indices[y * w + x];
                        let entry = palette_value(&palette, index, c, bit_depth) as i64;
                        let val = if let Some(s) = wp.as_mut() {
                            let nb = neighbours(row, prev, prev2, x);
                            let (p, _) = s.predict(x, y, nb.n, nb.w, nb.ne, nb.nw, nb.nn);
                            if (index as i64) < deltas as i64 { p + entry } else { entry }
                        } else if (index as i64) < deltas as i64 {
                            let nb = neighbours(row, prev, prev2, x);
                            predict(predictor, &nb, 0) + entry
                        } else {
                            entry
                        };
                        row[x] = val as i32;
                        if let Some(s) = wp.as_mut() {
                            s.update(row[x], x, y);
                        }
                    }
                }
            }
        }
    }
    if c0 >= img.nb_meta {
        img.nb_meta -= 1;
    } else {
        if img.nb_meta + nb < 2 {
            return Err(bad("a broken palette of meta channels"));
        }
        img.nb_meta = img.nb_meta + nb - 2;
    }
    img.channels.remove(0);
    Ok(())
}

#[inline(always)]
fn smooth_tendency(b: i64, a: i64, n: i64) -> i64 {
    let mut diff = 0;
    if b >= a && a >= n {
        diff = (4 * b - 3 * n - a + 6) / 12;
        if diff - (diff & 1) > 2 * (b - a) {
            diff = 2 * (b - a) + 1;
        }
        if diff + (diff & 1) > 2 * (a - n) {
            diff = 2 * (a - n);
        }
    } else if b <= a && a <= n {
        diff = (4 * b - 3 * n - a - 6) / 12;
        if diff + (diff & 1) < 2 * (b - a) {
            diff = 2 * (b - a) - 1;
        }
        if diff - (diff & 1) < 2 * (a - n) {
            diff = 2 * (a - n);
        }
    }
    diff
}

fn inv_hsqueeze(img: &mut Image, c: usize, rc: usize) -> Res<()> {
    let (cw, ch_h, hs, vs) = {
        let c = &img.channels[c];
        (c.w, c.h, c.hshift, c.vshift)
    };
    let (rw, rh) = (img.channels[rc].w, img.channels[rc].h);
    if cw != (cw + rw).div_ceil(2) || ch_h != rh || hs == 0 {
        return Err(bad("a broken squeeze"));
    }
    let new_hs = if hs > 0 { hs - 1 } else { hs };
    if rw == 0 {
        img.channels[c].hshift = new_hs;
        return Ok(());
    }
    let ow = cw + rw;
    let mut out = Channel::new(ow, ch_h, new_hs, vs);
    out.alloc();
    {
        let avg = &img.channels[c];
        let res = &img.channels[rc];
        for y in 0..ch_h {
            let pa = avg.row(y);
            let pr = res.row(y);
            let po = out.row_mut(y);
            for x in 0..rw {
                let a = pa[x] as i64;
                let next = if x + 1 < cw { pa[x + 1] as i64 } else { a };
                let left = if x > 0 { po[2 * x - 1] as i64 } else { a };
                let diff = pr[x] as i64 + smooth_tendency(left, a, next);
                let first = a + diff / 2;
                po[2 * x] = first as i32;
                po[2 * x + 1] = (first - diff) as i32;
            }
            if ow & 1 != 0 {
                po[ow - 1] = pa[cw - 1];
            }
        }
    }
    img.channels[c] = out;
    Ok(())
}

fn inv_vsqueeze(img: &mut Image, c: usize, rc: usize) -> Res<()> {
    let (cw, chh, hs, vs) = {
        let c = &img.channels[c];
        (c.w, c.h, c.hshift, c.vshift)
    };
    let (rw, rh) = (img.channels[rc].w, img.channels[rc].h);
    if chh != (chh + rh).div_ceil(2) || cw != rw || vs == 0 {
        return Err(bad("a broken squeeze"));
    }
    let new_vs = if vs > 0 { vs - 1 } else { vs };
    if rh == 0 {
        img.channels[c].vshift = new_vs;
        return Ok(());
    }
    let oh = chh + rh;
    let mut out = Channel::new(cw, oh, hs, new_vs);
    out.alloc();
    {
        let avg = &img.channels[c];
        let res = &img.channels[rc];
        for y in 0..rh {
            let pa = avg.row(y);
            let pn = avg.row(if y + 1 < chh { y + 1 } else { y });
            let pr = res.row(y);
            for x in 0..cw {
                let a = pa[x] as i64;
                let next = pn[x] as i64;
                let top = if y > 0 { out.data[(2 * y - 1) * cw + x] as i64 } else { a };
                let diff = pr[x] as i64 + smooth_tendency(top, a, next);
                let first = a + diff / 2;
                out.data[2 * y * cw + x] = first as i32;
                out.data[(2 * y + 1) * cw + x] = (first - diff) as i32;
            }
        }
        if oh & 1 != 0 {
            let y = chh - 1;
            out.data[2 * y * cw..(2 * y + 1) * cw].copy_from_slice(avg.row(y));
        }
    }
    img.channels[c] = out;
    Ok(())
}

fn inv_squeeze(img: &mut Image, steps: &[SqueezeStep]) -> Res<()> {
    for c in img.channels.iter_mut() {
        c.alloc();
    }
    for s in steps.iter().rev() {
        let (begin, end) = (s.begin, s.begin + s.num - 1);
        if end >= img.channels.len() {
            return Err(bad("a squeeze over channels that do not exist"));
        }
        let offset = if s.in_place { end + 1 } else { img.channels.len() + begin - end - 1 };
        if begin < img.nb_meta {
            if img.nb_meta <= s.num {
                return Err(bad("a broken squeeze of meta channels"));
            }
            img.nb_meta -= s.num;
        }
        for c in begin..=end {
            let rc = offset + c - begin;
            if rc >= img.channels.len() {
                return Err(bad("a squeeze residual that does not exist"));
            }
            if img.channels[c].w < img.channels[rc].w || img.channels[c].h < img.channels[rc].h {
                return Err(bad("a broken squeeze"));
            }
            if s.horizontal {
                inv_hsqueeze(img, c, rc)?;
            } else {
                inv_vsqueeze(img, c, rc)?;
            }
        }
        img.channels.drain(offset..offset + s.num);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squeeze_tendency_matches_bounds() {
        // A flat neighbourhood has no tendency.
        assert_eq!(smooth_tendency(5, 5, 5), 0);
        assert_eq!(smooth_tendency(10, 5, 0), 3);
    }

    #[test]
    fn palette_cubes() {
        let p = Channel { w: 0, h: 3, hshift: -1, vshift: -1, data: vec![] };
        assert_eq!(palette_value(&p, 0, 0, 8), 32);
        assert_eq!(palette_value(&p, 64, 0, 8), 0);
        assert_eq!(palette_value(&p, 64 + 4, 0, 8), 255);
        assert_eq!(palette_value(&p, -1, 0, 8), 0);
        assert_eq!(palette_value(&p, -2, 0, 8), 4);
        assert_eq!(palette_value(&p, -3, 0, 8), -4);
    }
}
