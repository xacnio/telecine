//! The adaptive variable length codes: for each alphabet size a few fixed
//! code tables, switched by a running discriminant of the symbols seen.

use super::bits::{Reader, Writer};

// Decoding tables: the entry at the next 5 bits is `symbol << 3 | length`,
// or below zero a node of a tree walked one bit at a time.
const H4: [i16; 40] = [
    19, 19, 19, 19, 27, 27, 27, 27, 10, 10, 10, 10, 10, 10, 10, 10, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0,
    0, 0, 0, 0, 0,
];
const H5: [[i16; 42]; 2] = [
    [
        28, 28, 36, 36, 19, 19, 19, 19, 10, 10, 10, 10, 10, 10, 10, 10, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        11, 11, 11, 11, 19, 19, 19, 19, 27, 27, 27, 27, 35, 35, 35, 35, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
];
const H6: [[i16; 44]; 4] = [
    [
        13, 29, 44, 44, 19, 19, 19, 19, 34, 34, 34, 34, 34, 34, 34, 34, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        12, 12, 28, 28, 43, 43, 43, 43, 2, 2, 2, 2, 2, 2, 2, 2, 18, 18, 18, 18, 18, 18, 18, 18, 34, 34, 34, 34, 34, 34, 34,
        34, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        4, 4, 12, 12, 43, 43, 43, 43, 18, 18, 18, 18, 18, 18, 18, 18, 26, 26, 26, 26, 26, 26, 26, 26, 34, 34, 34, 34, 34,
        34, 34, 34, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        5, 13, 36, 36, 43, 43, 43, 43, 18, 18, 18, 18, 18, 18, 18, 18, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25,
        25, 25, 25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
];
const H7: [[i16; 46]; 2] = [
    [
        45, 53, 36, 36, 27, 27, 27, 27, 2, 2, 2, 2, 2, 2, 2, 2, 10, 10, 10, 10, 10, 10, 10, 10, 18, 18, 18, 18, 18, 18, 18,
        18, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        -32736, 37, 28, 28, 19, 19, 19, 19, 10, 10, 10, 10, 10, 10, 10, 10, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        5, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
];
const H8: [i16; 48] = [
    53, 21, 28, 28, 11, 11, 11, 11, 43, 43, 43, 43, 59, 59, 59, 59, 2, 2, 2, 2, 2, 2, 2, 2, 34, 34, 34, 34, 34, 34, 34, 34,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];
const H9: [[i16; 50]; 2] = [
    [
        13, 29, 37, 61, 20, 20, 68, 68, 3, 3, 3, 3, 51, 51, 51, 51, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41, 41,
        41, 41, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        -32736, 53, 28, 28, 11, 11, 11, 11, 19, 19, 19, 19, 43, 43, 43, 43, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        -32734, 4, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
];
const H12: [[i16; 56]; 5] = [
    [
        -32736, 5, 76, 76, 37, 53, 69, 85, 43, 43, 43, 43, 91, 91, 91, 91, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57, 57,
        57, 57, 57, 57, -32734, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        -32736, 85, 13, 53, 4, 4, 36, 36, 43, 43, 43, 43, 67, 67, 67, 67, 75, 75, 75, 75, 91, 91, 91, 91, 58, 58, 58, 58,
        58, 58, 58, 58, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        -32736, 37, 92, 92, 11, 11, 11, 11, 43, 43, 43, 43, 59, 59, 59, 59, 67, 67, 67, 67, 75, 75, 75, 75, 2, 2, 2, 2, 2,
        2, 2, 2, -32734, -32732, 2, 3, 6, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        -32736, 29, 37, 69, 3, 3, 3, 3, 43, 43, 43, 43, 59, 59, 59, 59, 75, 75, 75, 75, 91, 91, 91, 91, 10, 10, 10, 10, 10,
        10, 10, 10, -32734, 10, 2, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        -32736, 93, 28, 28, 60, 60, 76, 76, 3, 3, 3, 3, 43, 43, 43, 43, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
        -32734, -32732, -32730, 2, 4, 8, 6, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
];

// Encoding tables: for each table a run of (code, length) pairs by symbol.
const C4: [[u8; 2]; 4] = [[1, 1], [1, 2], [0, 3], [1, 3]];
const C5: [[[u8; 2]; 5]; 2] = [[[1, 1], [1, 2], [1, 3], [0, 4], [1, 4]], [[1, 1], [0, 3], [1, 3], [2, 3], [3, 3]]];
const C6: [[[u8; 2]; 6]; 4] = [
    [[1, 1], [0, 5], [1, 3], [1, 5], [1, 2], [1, 4]],
    [[1, 2], [0, 4], [2, 2], [1, 4], [3, 2], [1, 3]],
    [[0, 4], [1, 4], [1, 2], [2, 2], [3, 2], [1, 3]],
    [[0, 5], [1, 5], [1, 2], [1, 1], [1, 4], [1, 3]],
];
const C7: [[[u8; 2]; 7]; 2] = [
    [[1, 2], [2, 2], [3, 2], [1, 3], [1, 4], [0, 5], [1, 5]],
    [[1, 1], [1, 2], [1, 3], [1, 4], [1, 5], [0, 6], [1, 6]],
];
const C8: [[u8; 2]; 8] = [[2, 2], [1, 3], [1, 5], [1, 4], [3, 2], [2, 3], [0, 5], [3, 3]];
const C9: [[[u8; 2]; 9]; 2] = [
    [[2, 3], [0, 5], [2, 4], [1, 5], [2, 5], [1, 1], [3, 3], [3, 5], [3, 4]],
    [[1, 1], [1, 3], [2, 3], [1, 4], [1, 6], [3, 3], [1, 5], [0, 7], [1, 7]],
];
const C12: [[[u8; 2]; 12]; 5] = [
    [[1, 5], [1, 6], [0, 7], [1, 7], [4, 5], [2, 3], [5, 5], [1, 1], [6, 5], [1, 4], [7, 5], [3, 3]],
    [[2, 4], [2, 5], [0, 6], [1, 6], [3, 4], [2, 3], [3, 5], [3, 2], [3, 3], [4, 3], [1, 5], [5, 3]],
    [[3, 2], [1, 3], [0, 7], [1, 7], [1, 5], [2, 3], [2, 7], [3, 3], [4, 3], [5, 3], [3, 7], [1, 4]],
    [[1, 3], [3, 2], [0, 7], [1, 5], [2, 5], [2, 3], [1, 7], [3, 3], [3, 5], [4, 3], [1, 6], [5, 3]],
    [[2, 3], [1, 1], [1, 7], [1, 4], [2, 7], [3, 3], [0, 8], [2, 4], [3, 7], [3, 4], [1, 8], [1, 5]],
];

const D5: [i32; 5] = [0, -1, 0, 1, 1];
const D6: [i32; 18] = [-1, 1, 1, 1, 0, 1, -2, 0, 0, 2, 0, 0, -1, -1, 0, 1, -2, 0];
const D7: [i32; 7] = [1, 0, -1, -1, -1, -1, -1];
const D9: [i32; 9] = [2, 2, 1, 1, -1, -2, -2, -2, -3];
const D12: [i32; 48] = [
    1, 1, 1, 1, 1, 0, 0, -1, 2, 1, 0, 0, 2, 2, -1, -1, -1, 0, -2, -1, 0, 0, -2, -1, -1, 1, 0, 2, 0, 0, 0, 0, -2, 0, 1, 1, 0,
    1, 0, 1, -2, 0, -1, -1, -2, -1, -2, -2,
];

const THRESHOLD: i32 = 8;
const MEMORY: i32 = 8;
const MAX_TABLES: [i32; 13] = [0, 0, 0, 0, 1, 2, 4, 2, 2, 2, 0, 0, 5];
const SECOND_DISC: [i32; 13] = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1];

/// One adaptive code of `symbols` symbols.
#[derive(Clone)]
pub(super) struct Adaptive {
    symbols: usize,
    index: i32,
    pub disc: i32,
    pub disc1: i32,
    upper: i32,
    lower: i32,
    pub initialized: bool,
    delta: &'static [i32],
    delta1: &'static [i32],
    dec: &'static [i16],
    codes: &'static [[u8; 2]],
}

impl Adaptive {
    pub fn new(symbols: usize) -> Self {
        let mut a = Adaptive {
            symbols,
            index: 0,
            disc: 0,
            disc1: 0,
            upper: 0,
            lower: 0,
            initialized: false,
            delta: &[],
            delta1: &[],
            dec: &H4,
            codes: &C4,
        };
        a.adapt();
        a
    }

    /// Picks the table the discriminant asks for, as at the end of each
    /// run of 16 macroblocks.
    pub fn adapt(&mut self) {
        let n = self.symbols;
        if !self.initialized {
            self.initialized = true;
            self.disc = 0;
            self.disc1 = 0;
            self.index = SECOND_DISC[n];
        }
        let low = self.disc;
        let high = if SECOND_DISC[n] != 0 { self.disc1 } else { self.disc };
        let mut change = false;
        if low < self.lower {
            self.index -= 1;
            change = true;
        } else if high > self.upper {
            self.index += 1;
            change = true;
        }
        if change {
            self.disc = 0;
            self.disc1 = 0;
        }
        self.disc = self.disc.clamp(-THRESHOLD * MEMORY, THRESHOLD * MEMORY);
        self.disc1 = self.disc1.clamp(-THRESHOLD * MEMORY, THRESHOLD * MEMORY);
        let t = self.index.clamp(0, (MAX_TABLES[n] - 1).max(0));
        self.index = t;
        self.lower = if t == 0 { i32::MIN } else { -THRESHOLD };
        self.upper = if t == MAX_TABLES[n] - 1 { 1 << 30 } else { THRESHOLD };
        let t = t as usize;
        match n {
            4 => {
                self.codes = &C4;
                self.dec = &H4;
                self.delta = &[];
            }
            5 => {
                self.codes = &C5[t];
                self.delta = &D5;
                self.dec = &H5[t];
            }
            6 => {
                self.codes = &C6[t];
                let last = (t as i32 + 1 == MAX_TABLES[n]) as usize;
                self.delta1 = &D6[n * (t - last)..][..n];
                self.delta = &D6[(t + (t == 0) as usize - 1) * n..][..n];
                self.dec = &H6[t];
            }
            7 => {
                self.codes = &C7[t];
                self.delta = &D7;
                self.dec = &H7[t];
            }
            8 => {
                self.codes = &C8;
                self.delta = &[];
                self.dec = &H8;
            }
            9 => {
                self.codes = &C9[t];
                self.delta = &D9;
                self.dec = &H9[t];
            }
            _ => {
                self.codes = &C12[t];
                let last = (t as i32 + 1 == MAX_TABLES[n]) as usize;
                self.delta1 = &D12[n * (t - last)..][..n];
                self.delta = &D12[(t + (t == 0) as usize - 1) * n..][..n];
                self.dec = &H12[t];
            }
        }
    }

    /// Counts a symbol into the discriminants.
    #[inline]
    pub fn count(&mut self, symbol: usize) {
        if let Some(d) = self.delta.get(symbol) {
            self.disc += d;
        }
    }

    #[inline]
    pub fn count_both(&mut self, symbol: usize) {
        self.count(symbol);
        if let Some(d) = self.delta1.get(symbol) {
            self.disc1 += d;
        }
    }

    /// A symbol, through the tree when the first 5 bits don't settle it.
    #[inline]
    pub fn decode(&self, r: &mut Reader) -> usize {
        let entry = self.dec[r.peek(5) as usize] as i32;
        r.skip(if entry < 0 { 5 } else { (entry & 7) as u32 });
        let mut symbol = entry >> 3;
        if symbol < 0 {
            symbol = entry;
            loop {
                let i = (symbol + 32768) as usize + r.bit() as usize;
                symbol = *self.dec.get(i).unwrap_or(&0) as i32;
                if symbol >= 0 {
                    break;
                }
            }
        }
        symbol as usize
    }

    #[inline]
    pub fn encode(&self, w: &mut Writer, symbol: usize) {
        let [code, len] = self.codes[symbol];
        w.put(code as u32, len as u32);
    }
}
