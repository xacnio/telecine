//! One clock for video and audio: QPC in 100 ns units, the same clock WASAPI
//! stamps its packets with.

#[cfg(windows)]
use std::sync::OnceLock;

#[cfg(windows)]
use windows::Win32::Foundation::{CloseHandle, HANDLE};
#[cfg(windows)]
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
#[cfg(windows)]
use windows::Win32::System::Threading::{
    CreateWaitableTimerExW, SetWaitableTimer, WaitForSingleObject, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, INFINITE,
    TIMER_ALL_ACCESS,
};

#[cfg(windows)]
use crate::error::{Context, Result};

pub(crate) const HNS_PER_SEC: i64 = 10_000_000;

#[cfg(windows)]
fn frequency() -> i64 {
    static FREQUENCY: OnceLock<i64> = OnceLock::new();
    *FREQUENCY.get_or_init(|| {
        let mut freq = 0;
        // SAFETY: Plain out parameter; this can't fail on Windows XP and later.
        let _ = unsafe { QueryPerformanceFrequency(&mut freq) };
        freq.max(1)
    })
}

/// Now, in 100 ns units.
#[cfg(windows)]
pub(crate) fn now_hns() -> i64 {
    let mut ticks = 0;
    // SAFETY: Plain out parameter.
    let _ = unsafe { QueryPerformanceCounter(&mut ticks) };
    (ticks as i128 * HNS_PER_SEC as i128 / frequency() as i128) as i64
}

/// Now, in 100 ns units from the first call.
#[cfg(not(windows))]
pub(crate) fn now_hns() -> i64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    (START.get_or_init(std::time::Instant::now).elapsed().as_nanos() / 100) as i64
}

/// `value` 100 ns units in `timescale` units per second, rounded.
pub(crate) fn rescale(value: i64, timescale: u32) -> i64 {
    let scaled = value as i128 * timescale as i128;
    let half = HNS_PER_SEC as i128 / 2;
    (if scaled >= 0 { (scaled + half) / HNS_PER_SEC as i128 } else { (scaled - half) / HNS_PER_SEC as i128 }) as i64
}

/// A waitable timer with sub-millisecond resolution, for pacing frames.
#[cfg(windows)]
pub(crate) struct Timer(HANDLE);

#[cfg(windows)]
impl Timer {
    pub fn new() -> Result<Self> {
        // SAFETY: No name or security attributes; the handle is closed on drop.
        let handle = unsafe {
            CreateWaitableTimerExW(None, None, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS.0)
        }
        .context("Creating the frame timer")?;
        Ok(Self(handle))
    }

    /// Sleeps until `deadline` (from [`now_hns`]).
    pub fn wait_until(&self, deadline: i64) {
        let remaining = deadline - now_hns();
        if remaining <= 0 {
            return;
        }
        // Negative due times are relative.
        let due = -remaining;
        // SAFETY: The handle is a live waitable timer owned by this struct.
        unsafe {
            if SetWaitableTimer(self.0, &due, 0, None, None, false).is_ok() {
                WaitForSingleObject(self.0, INFINITE);
            }
        }
    }
}

#[cfg(windows)]
impl Drop for Timer {
    fn drop(&mut self) {
        // SAFETY: The handle came from CreateWaitableTimerExW and is closed once.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

/// Pauses of a recording. Time spent paused is cut out of the timeline, so the
/// file has no gap and video and audio stay in step.
#[derive(Default)]
pub(crate) struct Pauses {
    state: std::sync::Mutex<PauseState>,
}

#[derive(Default)]
struct PauseState {
    /// Finished pauses, as `(from, to)` clock times.
    done: Vec<(i64, i64)>,
    /// The running pause began here.
    open: Option<i64>,
    total: i64,
}

impl Pauses {
    pub fn set(&self, paused: bool) {
        let now = now_hns();
        let mut state = self.state.lock().unwrap();
        match (paused, state.open) {
            (true, None) => state.open = Some(now),
            (false, Some(from)) => {
                state.open = None;
                state.done.push((from, now));
                state.total += now - from;
            }
            _ => {}
        }
    }

    pub fn is_paused(&self) -> bool {
        self.state.lock().unwrap().open.is_some()
    }

    /// Length of the finished pauses.
    pub fn total(&self) -> i64 {
        self.state.lock().unwrap().total
    }

    /// Clock time `at` with the pauses before it taken out; `None` while paused.
    pub fn unpaused(&self, at: i64) -> Option<i64> {
        let state = self.state.lock().unwrap();
        if state.open.is_some_and(|from| at >= from) {
            return None;
        }
        let mut shift = 0;
        for &(from, to) in &state.done {
            if at >= to {
                shift += to - from;
            } else if at >= from {
                return None;
            }
        }
        Some(at - shift)
    }
}
