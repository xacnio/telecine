//! When each frame of an export goes out: retimed by the speed and, with a
//! frame rate, dropped or repeated onto that rate's ticks by its time.

use crate::clock::HNS_PER_SEC;

pub(super) struct Timeline {
    start: i64,
    speed: f64,
    /// Output frames per second as a fraction, when frames go onto its ticks.
    rate: Option<(u32, u32)>,
    /// Output length, 100 ns.
    length: i64,
    /// The next tick without a frame.
    next: i64,
    /// The last time given without a rate.
    last: i64,
    started: bool,
}

/// Where a frame goes.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Placed {
    /// Times, 100 ns, the frame before this one is shown again first.
    pub repeats: Vec<i64>,
    /// Times this one is shown at: none when it is dropped.
    pub times: Vec<i64>,
}

impl Timeline {
    /// For frames timed from the source's first, cut at `start` (100 ns),
    /// played `speed` times as fast, into an output `length` long.
    pub fn new(start: i64, speed: f64, rate: Option<(u32, u32)>, length: i64) -> Self {
        let rate = rate.filter(|&(num, den)| num > 0 && den > 0);
        Self { start, speed, rate, length, next: 0, last: -1, started: false }
    }

    /// The output time of source time `time`.
    fn output(&self, time: i64) -> i64 {
        ((time - self.start) as f64 / self.speed).round() as i64
    }

    /// The time of tick `k`, and the nearest tick to `time`.
    fn tick_time(&self, (num, den): (u32, u32), k: i64) -> i64 {
        let per = den as i128 * HNS_PER_SEC as i128;
        ((k as i128 * per + num as i128 / 2) / num as i128) as i64
    }

    fn nearest(&self, (num, den): (u32, u32), time: i64) -> i64 {
        let per = den as i128 * HNS_PER_SEC as i128;
        ((time as i128 * num as i128 + per / 2) / per) as i64
    }

    /// The first tick at or after the output's end.
    fn end_tick(&self, (num, den): (u32, u32)) -> i64 {
        let per = den as i128 * HNS_PER_SEC as i128;
        ((self.length as i128 * num as i128 + per - 1) / per) as i64
    }

    /// Places the frame at source time `time`.
    pub fn place(&mut self, time: i64) -> Placed {
        let at = self.output(time).max(0);
        let Some(rate) = self.rate else {
            let time = at.max(self.last + 1);
            self.last = time;
            return Placed { repeats: Vec::new(), times: vec![time] };
        };
        let tick = self.nearest(rate, at);
        if tick < self.next {
            // A frame has that tick already.
            return Placed::default();
        }
        let end = self.end_tick(rate);
        let until = tick.min(end);
        let gap: Vec<i64> = (self.next..until).map(|k| self.tick_time(rate, k)).collect();
        // The first frame fills the ticks before it itself.
        let mut placed = match self.started {
            true => Placed { repeats: gap, times: Vec::new() },
            false => Placed { repeats: Vec::new(), times: gap },
        };
        if tick < end {
            placed.times.push(self.tick_time(rate, tick));
        }
        self.next = (tick + 1).min(end);
        self.started |= !placed.times.is_empty();
        placed
    }

    /// The times the last frame is shown again at, up to where it ends at
    /// source time `until`, within the output.
    pub fn tail(&mut self, until: i64) -> Vec<i64> {
        let Some(rate) = self.rate.filter(|_| self.started) else { return Vec::new() };
        let end = self.output(until).min(self.length);
        let mut times = Vec::new();
        while self.tick_time(rate, self.next) < end {
            times.push(self.tick_time(rate, self.next));
            self.next += 1;
        }
        times
    }

    /// How bright a frame shown at output `time` for `frame` (100 ns) is,
    /// 0 to 1, with fades of `fades` (100 ns) from and to black.
    pub fn fade(&self, time: i64, frame: i64, (fade_in, fade_out): (i64, i64)) -> f32 {
        let mut level = 1.0f64;
        if fade_in > 0 {
            level = level.min(time as f64 / fade_in as f64);
        }
        if fade_out > 0 {
            level = level.min((self.length - time - frame) as f64 / fade_out as f64);
        }
        level.clamp(0.0, 1.0) as f32
    }
}

/// `fps` as a fraction: NTSC's rates as n * 1000 / 1001, others rounded to
/// thousandths.
pub(super) fn fraction(fps: f64) -> (u32, u32) {
    let ntsc = (fps * 1.001).round();
    if ntsc > 0.0 && (ntsc * 1000.0 / 1001.0 - fps).abs() < 0.002 && (fps.round() - fps).abs() > 0.002 {
        return (ntsc as u32 * 1000, 1001);
    }
    if (fps.round() - fps).abs() < 0.002 {
        return ((fps.round() as u32).max(1), 1);
    }
    (((fps * 1000.0).round() as u32).max(1), 1000)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECOND: i64 = HNS_PER_SEC;

    /// How many frames of a `source_fps` source `length` long come out, and
    /// the times.
    fn run(source_fps: (u32, u32), speed: f64, rate: Option<(u32, u32)>, length: i64) -> Vec<i64> {
        let out_length = (length as f64 / speed).round() as i64;
        let mut timeline = Timeline::new(0, speed, rate, out_length);
        let frame = |k: i64| k * source_fps.1 as i64 * SECOND / source_fps.0 as i64;
        let mut times = Vec::new();
        let mut k = 0;
        while frame(k) < length {
            let placed = timeline.place(frame(k));
            times.extend(placed.repeats);
            times.extend(placed.times);
            k += 1;
        }
        times.extend(timeline.tail(frame(k)));
        times
    }

    #[test]
    fn drops_and_repeats_onto_the_ticks() {
        // Each second of 60 makes 30, of 30 makes 60, of 25 makes 30000/1001.
        assert_eq!(run((60, 1), 1.0, Some((30, 1)), 5 * SECOND).len(), 150);
        let up = run((30, 1), 1.0, Some((60, 1)), 5 * SECOND);
        assert_eq!(up.len(), 300);
        assert!(up.windows(2).all(|w| w[1] - w[0] == SECOND / 60 || w[1] - w[0] == SECOND / 60 + 1));
        assert_eq!(run((25, 1), 1.0, Some((30_000, 1001)), 10 * SECOND).len(), 300);
        assert_eq!(run((30_000, 1001), 1.0, Some((24, 1)), 10 * SECOND).len(), 240);
    }

    #[test]
    fn speed_retimes_the_frames() {
        // Twice as fast at the source's rate: half the frames, at its ticks.
        let fast = run((30, 1), 2.0, Some((30, 1)), 4 * SECOND);
        assert_eq!(fast.len(), 60);
        assert_eq!(fast[1], SECOND / 30);
        // Half as fast without a rate: every frame, twice as far apart.
        let slow = run((30, 1), 0.5, None, SECOND);
        assert_eq!(slow.len(), 30);
        assert_eq!(slow[3], SECOND / 5);
        assert_eq!(run((30, 1), 0.5, Some((30, 1)), SECOND).len(), 60);
    }

    #[test]
    fn fades_from_and_to_black() {
        let timeline = Timeline::new(0, 1.0, Some((30, 1)), 10 * SECOND);
        let frame = SECOND / 30;
        let fades = (SECOND, 2 * SECOND);
        assert_eq!(timeline.fade(0, frame, fades), 0.0);
        assert_eq!(timeline.fade(SECOND / 2, frame, fades), 0.5);
        assert_eq!(timeline.fade(5 * SECOND, frame, fades), 1.0);
        assert_eq!(timeline.fade(10 * SECOND - frame, frame, fades), 0.0);
        assert!((timeline.fade(9 * SECOND - frame, frame, fades) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn rates_as_fractions() {
        assert_eq!(fraction(29.97002997), (30_000, 1001));
        assert_eq!(fraction(59.94), (60_000, 1001));
        assert_eq!(fraction(23.976), (24_000, 1001));
        assert_eq!(fraction(30.0), (30, 1));
        assert_eq!(fraction(12.5), (12_500, 1000));
    }
}
