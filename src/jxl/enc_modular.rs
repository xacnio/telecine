//! Modular encoding: colour transforms and palettes chosen for the image,
//! a context tree learned from the samples, and the coded streams.
//!
//! The tree learning follows the approach of libjxl, Copyright (c) the
//! JPEG XL Project Authors, BSD-3-Clause.

use std::collections::HashMap;

use super::bits::{pack_signed, Writer, U};
use super::enc_entropy::{EncCode, Token};
use super::modular::{neighbours, predict, Channel, Node, Transform, Wp, WpHeader};
use super::plane::par_map;

/// Predictors a leaf may pick: gradient, weighted, left, top.
const PREDS: [u8; 4] = [5, 6, 1, 2];
const NP: usize = PREDS.len();
const NUM_PROPS: usize = 16;
/// Most samples kept for learning a tree.
const MAX_SAMPLES: usize = 1 << 20;
const MAX_BUCKETS: usize = 32;

/// Residual token as the tree learning counts it, and its raw bits.
#[inline]
fn token_of(v: i64) -> u8 {
    let u = pack_signed(v.clamp(i32::MIN as i64 / 2, i32::MAX as i64 / 2) as i32);
    if u < 16 {
        return u as u8;
    }
    let n = 31 - u.leading_zeros();
    let m = u - (1 << n);
    (16 + ((n - 4) << 2) + (m >> (n - 2))) as u8
}

fn raw_bits(tok: usize) -> f64 {
    if tok < 16 { 0.0 } else { (2 + ((tok - 16) >> 2)) as f64 }
}

const NUM_TOKENS: usize = 16 + 28 * 4;

/// A stream's channels after its transforms, ready to code.
pub(crate) struct Stream {
    pub(crate) channels: Vec<Channel>,
    pub(crate) nb_meta: usize,
    pub(crate) transforms: Vec<Transform>,
}

/// Visits every sample of `ch` in coding order with its properties and the
/// candidate predictions.
fn walk(ch: &Channel, rect: (usize, usize, usize, usize), chan: usize, stream: u32, wp_on: bool, mut f: impl FnMut(&[i32; NUM_PROPS], &[i64; NP], i32)) {
    let (x0, y0, w, h) = rect;
    if w == 0 || h == 0 {
        return;
    }
    let mut rows: [Vec<i32>; 3] = [vec![0; w], vec![0; w], vec![0; w]];
    let mut wp = if wp_on { Some(Wp::new(WpHeader::default(), w)) } else { None };
    let mut props = [0i32; NUM_PROPS];
    props[0] = chan as i32;
    props[1] = stream as i32;
    for y in 0..h {
        rows.rotate_right(1);
        rows[0].copy_from_slice(&ch.data[(y0 + y) * ch.w + x0..][..w]);
        let (cur, rest) = rows.split_at(1);
        let row = &cur[0];
        let prev = (y > 0).then(|| rest[0].as_slice());
        let prev2 = (y > 1).then(|| rest[1].as_slice());
        props[2] = y as i32;
        props[9] = 0;
        for x in 0..w {
            let nb = neighbours(row, prev, prev2, x);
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
            let preds = PREDS.map(|p| predict(p, &nb, wpv));
            let v = row[x];
            f(&props, &preds, v);
            if let Some(s) = wp.as_mut() {
                s.update(v, x, y);
            }
        }
    }
}

/// One piece of a frame to code: a channel and the rectangle of it.
#[derive(Clone, Copy)]
struct Part {
    chan: usize,
    /// The channel's index inside its stream.
    index: usize,
    rect: (usize, usize, usize, usize),
}

/// Samples for learning: properties as bucket numbers and tokens per
/// predictor.
#[derive(Default)]
struct Samples {
    props: Vec<i32>,
    tokens: Vec<u8>,
}

fn histogram_cost(h: &[u32]) -> f64 {
    let n: u32 = h.iter().sum();
    if n == 0 {
        return 0.0;
    }
    let nf = n as f64;
    let mut bits = 0.0;
    for (t, &c) in h.iter().enumerate() {
        if c > 0 {
            let cf = c as f64;
            bits += cf * ((nf / cf).log2() + raw_bits(t));
        }
    }
    bits
}

struct Learner<'a> {
    buckets: Vec<u8>,
    thresholds: Vec<Vec<i32>>,
    tokens: &'a [u8],
    props: Vec<usize>,
}

impl Learner<'_> {
    fn best_pred(&self, idx: &[u32]) -> (usize, f64) {
        let mut best = (0, f64::MAX);
        for p in 0..NP {
            let mut h = [0u32; NUM_TOKENS];
            for &i in idx {
                h[self.tokens[i as usize * NP + p] as usize] += 1;
            }
            let c = histogram_cost(&h);
            if c < best.1 {
                best = (p, c);
            }
        }
        best
    }

    /// The best split of `idx` under predictor `pred`: (gain, property,
    /// bucket).
    fn best_split(&self, idx: &[u32], pred: usize, base: f64) -> Option<(f64, usize, usize)> {
        let mut best: Option<(f64, usize, usize)> = None;
        let np = self.props.len();
        for (k, &prop) in self.props.iter().enumerate() {
            let nb = self.thresholds[prop].len() + 1;
            if nb < 2 {
                continue;
            }
            let mut h = vec![[0u32; NUM_TOKENS]; nb];
            for &i in idx {
                let b = self.buckets[i as usize * np + k] as usize;
                h[b][self.tokens[i as usize * NP + pred] as usize] += 1;
            }
            // Right holds buckets up to b, left the rest.
            let mut right = [0u32; NUM_TOKENS];
            let mut total = [0u32; NUM_TOKENS];
            for hb in &h {
                for t in 0..NUM_TOKENS {
                    total[t] += hb[t];
                }
            }
            for (b, hb) in h.iter().enumerate().take(nb - 1) {
                for t in 0..NUM_TOKENS {
                    right[t] += hb[t];
                }
                let nr: u32 = right.iter().sum();
                if nr == 0 || nr as usize == idx.len() {
                    continue;
                }
                let mut left = [0u32; NUM_TOKENS];
                for t in 0..NUM_TOKENS {
                    left[t] = total[t] - right[t];
                }
                let gain = base - histogram_cost(&left) - histogram_cost(&right);
                if best.is_none_or(|bb| gain > bb.0) {
                    best = Some((gain, prop, b));
                }
            }
        }
        best
    }
}

/// Learns a tree from samples; leaves get contexts in breadth-first order.
fn learn_tree(s: &Samples, max_leaves: usize) -> Vec<Node> {
    let n = s.tokens.len() / NP;
    let leaf = |pred: usize| Node { prop: -1, split: 0, left: 0, right: 0, predictor: PREDS[pred], offset: 0, mul: 1 };
    if n == 0 {
        return vec![Node { left: 0, ..leaf(0) }];
    }
    // Thresholds from the spread of each property.
    let props: Vec<usize> = (0..NUM_PROPS).collect();
    let thresholds: Vec<Vec<i32>> = props
        .iter()
        .map(|&p| {
            let step = (n / 65536).max(1);
            let mut v: Vec<i32> = (0..n).step_by(step).map(|i| s.props[i * NUM_PROPS + p]).collect();
            v.sort_unstable();
            v.dedup();
            if v.len() <= MAX_BUCKETS {
                v.pop();
                return v;
            }
            let mut t: Vec<i32> = (1..MAX_BUCKETS).map(|k| v[k * v.len() / MAX_BUCKETS]).collect();
            t.dedup();
            t
        })
        .collect();
    let mut buckets = vec![0u8; n * props.len()];
    for i in 0..n {
        for (k, &p) in props.iter().enumerate() {
            let v = s.props[i * NUM_PROPS + p];
            buckets[i * props.len() + k] = thresholds[p].partition_point(|&t| t < v) as u8;
        }
    }
    let l = Learner { buckets, thresholds, tokens: &s.tokens, props };
    let mut nodes: Vec<Node> = Vec::new();
    let mut queue: std::collections::VecDeque<(usize, Vec<u32>)> = std::collections::VecDeque::new();
    nodes.push(leaf(0));
    queue.push_back((0, (0..n as u32).collect()));
    let mut leaves = 1;
    // Splits must pay for their own coding and for a context.
    const SPLIT_COST: f64 = 72.0;
    while let Some((at, idx)) = queue.pop_front() {
        let (pred, base) = l.best_pred(&idx);
        nodes[at] = leaf(pred);
        if leaves >= max_leaves || idx.len() < 128 {
            continue;
        }
        let Some((gain, prop, b)) = l.best_split(&idx, pred, base) else { continue };
        if gain < SPLIT_COST {
            continue;
        }
        let k = l.props.iter().position(|&p| p == prop).unwrap();
        let np = l.props.len();
        let (left, right): (Vec<u32>, Vec<u32>) = idx.iter().partition(|&&i| l.buckets[i as usize * np + k] as usize > b);
        let split = l.thresholds[prop][b];
        nodes[at] = Node { prop: prop as i32, split, left: 0, right: 0, predictor: 0, offset: 0, mul: 1 };
        let lpos = nodes.len();
        nodes.push(leaf(0));
        nodes.push(leaf(0));
        nodes[at].left = lpos as u32;
        nodes[at].right = lpos as u32 + 1;
        queue.push_back((lpos, left));
        queue.push_back((lpos + 1, right));
        leaves += 1;
    }
    // Order breadth first as the decoder reads it, numbering the leaves.
    let mut out: Vec<Node> = Vec::with_capacity(nodes.len());
    let mut q = std::collections::VecDeque::from([0usize]);
    let mut ctx = 0;
    while let Some(i) = q.pop_front() {
        let mut nd = nodes[i];
        if nd.prop < 0 {
            nd.left = ctx;
            ctx += 1;
        } else {
            let base = out.len() + q.len() + 1;
            q.push_back(nd.left as usize);
            q.push_back(nd.right as usize);
            nd.left = base as u32;
            nd.right = base as u32 + 1;
        }
        out.push(nd);
    }
    out
}

fn tree_uses_wp(tree: &[Node]) -> bool {
    tree.iter().any(|n| (n.prop < 0 && n.predictor == 6) || n.prop == 15)
}

#[inline]
fn leaf_of<'t>(tree: &'t [Node], props: &[i32; NUM_PROPS]) -> &'t Node {
    let mut i = 0;
    loop {
        let n = &tree[i];
        if n.prop < 0 {
            return n;
        }
        i = if props[n.prop as usize] > n.split { n.left as usize } else { n.right as usize };
    }
}

fn pred_index(p: u8) -> usize {
    PREDS.iter().position(|&q| q == p).unwrap()
}

/// Tokens of the parts under `tree`.
fn tokens_of(channels: &[Channel], parts: &[Part], stream: u32, tree: &[Node]) -> Vec<Token> {
    let wp_on = tree_uses_wp(tree);
    let mut out = Vec::new();
    for p in parts {
        walk(&channels[p.chan], p.rect, p.index, stream, wp_on, |props, preds, v| {
            let leaf = leaf_of(tree, props);
            let r = v as i64 - preds[pred_index(leaf.predictor)];
            out.push(Token::new(leaf.left as usize, pack_signed(r as i32)));
        });
    }
    out
}

/// Samples of the parts, at most about `limit`.
fn samples_of(channels: &[Channel], parts: &[Part], stream: u32, limit: usize) -> Samples {
    let total: usize = parts.iter().map(|p| p.rect.2 * p.rect.3).sum();
    let step = total.div_ceil(limit.max(1)).max(1);
    let mut s = Samples::default();
    let mut k = 0usize;
    for p in parts {
        walk(&channels[p.chan], p.rect, p.index, stream, true, |props, preds, v| {
            if k.is_multiple_of(step) {
                s.props.extend_from_slice(props);
                for &pr in preds {
                    s.tokens.push(token_of(v as i64 - pr));
                }
            }
            k += 1;
        });
    }
    s
}

fn write_tree(w: &mut Writer, tree: &[Node]) {
    let mut tokens = Vec::new();
    for n in tree {
        if n.prop < 0 {
            tokens.push(Token::new(1, 0));
            tokens.push(Token::new(2, n.predictor as u32));
            tokens.push(Token::new(3, pack_signed(n.offset)));
            tokens.push(Token::new(4, 0));
            tokens.push(Token::new(5, 0));
        } else {
            tokens.push(Token::new(1, n.prop as u32 + 1));
            tokens.push(Token::new(0, pack_signed(n.split)));
        }
    }
    let code = EncCode::build(6, &tokens, 6);
    code.write(w);
    code.write_tokens(w, &tokens);
}

const BEGIN_C: [U; 4] = [U::Bits(3, 0), U::Bits(6, 8), U::Bits(10, 72), U::Bits(13, 1096)];

fn write_header(w: &mut Writer, use_global: bool, transforms: &[Transform]) {
    w.bit(use_global);
    w.bit(true);
    w.u32(transforms.len() as u32, [U::Val(0), U::Val(1), U::Bits(4, 2), U::Bits(8, 18)]);
    for t in transforms {
        match t {
            Transform::Rct { begin, kind } => {
                w.put(0, 2);
                w.u32(*begin as u32, BEGIN_C);
                w.u32(*kind, [U::Val(6), U::Bits(2, 0), U::Bits(4, 2), U::Bits(6, 10)]);
            }
            Transform::Palette { begin, num, colours, deltas, predictor } => {
                w.put(1, 2);
                w.u32(*begin as u32, BEGIN_C);
                w.u32(*num as u32, [U::Val(1), U::Val(3), U::Val(4), U::Bits(13, 1)]);
                w.u32(*colours as u32, [U::Bits(8, 0), U::Bits(10, 256), U::Bits(12, 1280), U::Bits(16, 5376)]);
                w.u32(*deltas as u32, [U::Val(0), U::Bits(8, 1), U::Bits(10, 257), U::Bits(16, 1281)]);
                w.put(*predictor as u64, 4);
            }
            Transform::Squeeze(_) => unreachable!("the encoder does not squeeze"),
        }
    }
}

fn whole(c: &Channel) -> (usize, usize, usize, usize) {
    (0, 0, c.w, c.h)
}

/// Writes a stream with its own tree, as the VarDCT LF and block data use.
pub(crate) fn write_local(w: &mut Writer, s: &Stream, stream: u32, max_leaves: usize) {
    write_header(w, false, &s.transforms);
    let parts: Vec<Part> =
        (0..s.channels.len()).filter(|&c| s.channels[c].w > 0 && s.channels[c].h > 0).map(|c| Part { chan: c, index: c, rect: whole(&s.channels[c]) }).collect();
    if parts.is_empty() {
        return;
    }
    let samples = samples_of(&s.channels, &parts, stream, MAX_SAMPLES);
    let tree = learn_tree(&samples, max_leaves);
    let tokens = tokens_of(&s.channels, &parts, stream, &tree);
    let leaves = tree.iter().filter(|n| n.prop < 0).count();
    write_tree(w, &tree);
    let code = EncCode::build(leaves, &tokens, 64);
    code.write(w);
    code.write_tokens(w, &tokens);
}

/// How a frame splits into groups.
#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub(crate) group_dim: usize,
    pub(crate) groups_x: usize,
    pub(crate) groups_y: usize,
    /// Stream id of the first pass group.
    pub(crate) group_stream: u32,
}

/// A frame's modular data: the tree for the LF global section, the global
/// stream and each group's stream.
pub(crate) struct FrameStreams {
    pub(crate) tree: Writer,
    pub(crate) global: Writer,
    pub(crate) groups: Vec<Writer>,
}

/// Codes the channels of a frame with one tree across its groups.
pub(crate) fn write_frame(s: &Stream, l: &Layout) -> FrameStreams {
    let gd = l.group_dim;
    let begin = (0..s.channels.len())
        .find(|&i| i >= s.nb_meta && (s.channels[i].w > gd || s.channels[i].h > gd))
        .unwrap_or(s.channels.len());
    let global_parts: Vec<Part> = (0..begin)
        .filter(|&c| s.channels[c].w > 0 && s.channels[c].h > 0)
        .map(|c| Part { chan: c, index: c, rect: whole(&s.channels[c]) })
        .collect();
    let ng = l.groups_x * l.groups_y;
    let group_parts: Vec<Vec<Part>> = (0..ng)
        .map(|g| {
            let (gx, gy) = (g % l.groups_x, g / l.groups_x);
            let mut parts: Vec<Part> = Vec::new();
            for (c, ch) in s.channels.iter().enumerate().skip(begin) {
                let (x0, y0) = (gx * gd, gy * gd);
                if x0 < ch.w && y0 < ch.h {
                    let rect = (x0, y0, gd.min(ch.w - x0), gd.min(ch.h - y0));
                    parts.push(Part { chan: c, index: parts.len(), rect });
                }
            }
            parts
        })
        .collect();
    let total: usize = s.channels.iter().map(|c| c.w * c.h).sum();
    let per_part = |n: usize| (n as u128 * MAX_SAMPLES as u128 / total.max(1) as u128) as usize + 1;
    // Learn from all streams together.
    let mut jobs: Vec<(Vec<Part>, u32)> = vec![(global_parts.clone(), 0)];
    for (g, p) in group_parts.iter().enumerate() {
        jobs.push((p.clone(), l.group_stream + g as u32));
    }
    let sets = par_map(jobs.len(), |i| {
        let (parts, stream) = &jobs[i];
        let n: usize = parts.iter().map(|p| p.rect.2 * p.rect.3).sum();
        samples_of(&s.channels, parts, *stream, per_part(n))
    });
    let mut all = Samples::default();
    for set in sets {
        all.props.extend_from_slice(&set.props);
        all.tokens.extend_from_slice(&set.tokens);
    }
    let tree = learn_tree(&all, 1024);
    let token_sets = par_map(jobs.len(), |i| tokens_of(&s.channels, &jobs[i].0, jobs[i].1, &tree));
    let leaves = tree.iter().filter(|n| n.prop < 0).count();
    let mut flat: Vec<Token> = Vec::new();
    for t in &token_sets {
        flat.extend_from_slice(t);
    }
    let code = EncCode::build(leaves, &flat, 64);
    let mut tw = Writer::new();
    write_tree(&mut tw, &tree);
    code.write(&mut tw);
    let mut gw = Writer::new();
    write_header(&mut gw, true, &s.transforms);
    if !global_parts.is_empty() {
        code.write_tokens(&mut gw, &token_sets[0]);
    }
    let groups = (0..ng)
        .map(|g| {
            let mut w = Writer::new();
            if !group_parts[g].is_empty() {
                write_header(&mut w, true, &[]);
                code.write_tokens(&mut w, &token_sets[g + 1]);
            }
            w
        })
        .collect();
    FrameStreams { tree: tw, global: gw, groups }
}

/// Forward colour transform `kind` on three channels starting at `begin`.
fn forward_rct(ch: &mut [Channel], begin: usize, kind: u32) {
    if kind == 0 {
        return;
    }
    let perm = (kind / 7) as usize;
    let custom = kind % 7;
    let o = [begin + perm % 3, begin + (perm + 1 + perm / 3) % 3, begin + (perm + 2 - perm / 3) % 3];
    let n = ch[begin].data.len();
    let mut a = vec![0; n];
    let mut b = vec![0; n];
    let mut c = vec![0; n];
    for i in 0..n {
        let (r, g, bl) = (ch[o[0]].data[i], ch[o[1]].data[i], ch[o[2]].data[i]);
        if custom == 6 {
            let co = r - bl;
            let tmp = bl + (co >> 1);
            let cg = g - tmp;
            a[i] = tmp + (cg >> 1);
            b[i] = co;
            c[i] = cg;
        } else {
            let (first, mut s, mut t) = (r, g, bl);
            match custom >> 1 {
                1 => s -= first,
                2 => s -= (first + t) >> 1,
                _ => {}
            }
            if custom & 1 != 0 {
                t -= first;
            }
            a[i] = first;
            b[i] = s;
            c[i] = t;
        }
    }
    ch[begin].data = a;
    ch[begin + 1].data = b;
    ch[begin + 2].data = c;
}

/// A quick cost of coding three channels with the gradient predictor.
fn rct_cost(ch: &[Channel], begin: usize, kind: u32, rows: &[usize]) -> f64 {
    let w = ch[begin].w;
    let mut sub: Vec<Channel> = ch[begin..begin + 3]
        .iter()
        .map(|c| {
            let mut d = Vec::with_capacity(rows.len() * 2 * w);
            for &y in rows {
                d.extend_from_slice(&c.data[y * w..(y + 2) * w]);
            }
            Channel { w, h: rows.len() * 2, hshift: 0, vshift: 0, data: d }
        })
        .collect();
    forward_rct(&mut sub, 0, kind);
    let mut bits = 0.0;
    for c in &sub {
        for y in 1..c.h {
            if y % 2 == 0 {
                continue;
            }
            let row = &c.data[y * w..(y + 1) * w];
            let prev = &c.data[(y - 1) * w..y * w];
            for x in 1..w {
                let p = super::modular::clamped_gradient(prev[x] as i64, row[x - 1] as i64, prev[x - 1] as i64);
                bits += ((row[x] as i64 - p).unsigned_abs() as f64 + 1.0).log2();
            }
        }
    }
    bits
}

/// Picks a colour transform for channels `begin..begin + 3`.
fn choose_rct(ch: &[Channel], begin: usize) -> u32 {
    let h = ch[begin].h;
    if h < 2 || ch[begin].w < 2 {
        return 0;
    }
    let step = (h / 64).max(2);
    let rows: Vec<usize> = (0..h - 1).step_by(step).collect();
    let mut best = (0u32, rct_cost(ch, begin, 0, &rows));
    for kind in 1..42 {
        if kind % 7 == 0 {
            continue;
        }
        let c = rct_cost(ch, begin, kind, &rows);
        if c < best.1 * 0.995 {
            best = (kind, c);
        }
    }
    best.0
}

/// Applies a palette over `ch[begin..begin + num]` when the colours are
/// few, returning the transform.
fn try_palette(ch: &mut Vec<Channel>, begin: usize, num: usize) -> Option<Transform> {
    let n = ch[begin].data.len();
    if n < 64 {
        return None;
    }
    let max = 1024.min(n / 8);
    let mut seen: HashMap<Vec<i32>, i32> = HashMap::new();
    #[allow(clippy::needless_range_loop)]
    for i in 0..n {
        let key: Vec<i32> = (0..num).map(|c| ch[begin + c].data[i]).collect();
        if !seen.contains_key(&key) {
            if seen.len() >= max {
                return None;
            }
            seen.insert(key, 0);
        }
    }
    // Order by brightness so nearby indices look alike.
    let mut colours: Vec<Vec<i32>> = seen.keys().cloned().collect();
    colours.sort_by_key(|c| {
        let luma = if c.len() >= 3 { 299 * c[0] as i64 + 587 * c[1] as i64 + 114 * c[2] as i64 } else { c[0] as i64 * 1000 };
        (c.get(3).copied().unwrap_or(0) as i64, luma, c.clone())
    });
    for (i, c) in colours.iter().enumerate() {
        seen.insert(c.clone(), i as i32);
    }
    let (w, h) = (ch[begin].w, ch[begin].h);
    let mut index = Channel::new(w, h, ch[begin].hshift, ch[begin].vshift);
    index.data = (0..n)
        .map(|i| {
            let key: Vec<i32> = (0..num).map(|c| ch[begin + c].data[i]).collect();
            seen[&key]
        })
        .collect();
    let mut pal = Channel::new(colours.len(), num, -1, -1);
    pal.data = vec![0; colours.len() * num];
    for (i, c) in colours.iter().enumerate() {
        for k in 0..num {
            pal.data[k * colours.len() + i] = c[k];
        }
    }
    ch.drain(begin..begin + num);
    ch.insert(begin, index);
    ch.insert(0, pal);
    Some(Transform::Palette { begin, num, colours: colours.len(), deltas: 0, predictor: 0 })
}

/// Chooses transforms for lossless colour channels (and any extra channels
/// after them) and applies them.
pub(crate) fn prepare(mut channels: Vec<Channel>, colour: usize) -> Stream {
    let mut transforms = Vec::new();
    let mut nb_meta = 0;
    let all = channels.len();
    if let Some(t) = try_palette(&mut channels, 0, all) {
        transforms.push(t);
        nb_meta = 1;
    } else if colour == 3 {
        let kind = choose_rct(&channels, 0);
        if kind != 0 {
            forward_rct(&mut channels, 0, kind);
            transforms.push(Transform::Rct { begin: 0, kind });
        }
    }
    Stream { channels, nb_meta, transforms }
}

#[cfg(test)]
mod tests {
    use super::super::bits::Bits;
    use super::super::modular::{read_full, Image, Tree};
    use super::*;

    fn pattern(w: usize, h: usize, seed: i32) -> Vec<Channel> {
        (0..3)
            .map(|c| {
                let mut ch = Channel::new(w, h, 0, 0);
                ch.data = (0..w * h)
                    .map(|i| {
                        let (x, y) = ((i % w) as i32, (i / w) as i32);
                        ((x * (c + 1) + y * 3 + seed) % 200 + ((x / 7 + y / 5) % 2) * 40 + c * 3) & 255
                    })
                    .collect();
                ch
            })
            .collect()
    }

    #[test]
    fn local_stream_round_trips() {
        for (w, h) in [(1, 1), (17, 5), (64, 40)] {
            let chans = pattern(w, h, 3);
            let s = prepare(chans.clone(), 3);
            let mut wr = Writer::new();
            write_local(&mut wr, &s, 0, 64);
            let bytes = wr.finish();
            let mut br = Bits::new(&bytes);
            let mut img = Image::new(&[(w, h, 0, 0); 3], 8);
            read_full(&mut br, &mut img, 0, None::<&Tree>).unwrap();
            for c in 0..3 {
                assert_eq!(img.channels[c].data, chans[c].data, "{w}x{h} channel {c}");
            }
        }
    }
}
