//! Worker threads kept for splitting a picture into bands, so each picture
//! doesn't start threads of its own.

use std::cell::Cell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

type Job = Box<dyn FnOnce() + Send + 'static>;

/// One queue per worker, so a picture's bands wake them all at once.
struct Pool {
    workers: Vec<Mutex<Sender<Job>>>,
    next: std::sync::atomic::AtomicUsize,
}

thread_local! {
    /// Set while this thread runs a task: tasks of its own then run here,
    /// one after another, so a task never waits on workers busy with others.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let wanted = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8).saturating_sub(1);
        let workers = (0..wanted).filter_map(spawn_worker).map(Mutex::new).collect();
        Pool { workers, next: Default::default() }
    })
}

fn spawn_worker(index: usize) -> Option<Sender<Job>> {
    let (tx, rx): (Sender<Job>, Receiver<Job>) = mpsc::channel();
    std::thread::Builder::new()
        .name(format!("telecine bands {index}"))
        .spawn(move || {
            INSIDE.with(|inside| inside.set(true));
            for job in rx {
                job();
            }
        })
        .ok()
        .map(|_| tx)
}

impl Pool {
    /// Queues `job` on the next worker; runs it here if none takes it.
    fn send(&self, job: Job) {
        let index = self.next.fetch_add(1, Ordering::Relaxed) % self.workers.len();
        let sent = self.workers[index].lock().unwrap_or_else(|e| e.into_inner()).send(job);
        if let Err(mpsc::SendError(job)) = sent {
            job();
        }
    }
}

/// How many tasks run at once: the workers and the calling thread.
pub(crate) fn width() -> usize {
    if INSIDE.with(Cell::get) { 1 } else { pool().workers.len() + 1 }
}

/// Counts tasks still running and wakes the caller when none are.
struct Latch {
    left: Mutex<usize>,
    done: Condvar,
    panicked: AtomicBool,
}

/// Waits for the latch when dropped, also while unwinding, so no task
/// outlives what it borrows.
struct Wait<'a>(&'a Latch);

impl Drop for Wait<'_> {
    fn drop(&mut self) {
        let mut left = self.0.left.lock().unwrap_or_else(|e| e.into_inner());
        while *left > 0 {
            left = self.0.done.wait(left).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Runs every task, the last on this thread, and returns once all are done.
/// A task that panics panics here after the others finish.
pub(crate) fn run_all<'a>(mut tasks: Vec<Box<dyn FnOnce() + Send + 'a>>) {
    let Some(last) = tasks.pop() else { return };
    if tasks.is_empty() || INSIDE.with(Cell::get) || pool().workers.is_empty() {
        for task in tasks {
            task();
        }
        return last();
    }
    let latch = Arc::new(Latch { left: Mutex::new(tasks.len()), done: Condvar::new(), panicked: AtomicBool::new(false) });
    let wait = Wait(&latch);
    for task in tasks {
        let latch = latch.clone();
        let job: Box<dyn FnOnce() + Send + 'a> = Box::new(move || {
            if catch_unwind(AssertUnwindSafe(task)).is_err() {
                latch.panicked.store(true, Ordering::Relaxed);
            }
            let mut left = latch.left.lock().unwrap_or_else(|e| e.into_inner());
            *left -= 1;
            if *left == 0 {
                latch.done.notify_all();
            }
        });
        // SAFETY: `wait` blocks until every job has run, before anything
        // the jobs borrow for 'a can end, even when this thread unwinds.
        let job: Job = unsafe { std::mem::transmute::<Box<dyn FnOnce() + Send + 'a>, Job>(job) };
        pool().send(job);
    }
    INSIDE.with(|inside| inside.set(true));
    let result = catch_unwind(AssertUnwindSafe(last));
    INSIDE.with(|inside| inside.set(false));
    drop(wait);
    if let Err(panic) = result {
        std::panic::resume_unwind(panic);
    }
    if latch.panicked.load(Ordering::Relaxed) {
        panic!("a picture band panicked");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_every_task_on_borrowed_data() {
        let mut out = vec![0u32; 1000];
        let tasks: Vec<Box<dyn FnOnce() + Send + '_>> = out
            .chunks_mut(100)
            .enumerate()
            .map(|(i, chunk)| Box::new(move || chunk.iter_mut().for_each(|v| *v = i as u32 + 1)) as Box<dyn FnOnce() + Send>)
            .collect();
        run_all(tasks);
        assert!(out.chunks(100).enumerate().all(|(i, c)| c.iter().all(|&v| v == i as u32 + 1)));
    }

    #[test]
    fn nested_calls_finish() {
        let mut out = vec![0u32; 64];
        let tasks: Vec<Box<dyn FnOnce() + Send + '_>> = out
            .chunks_mut(8)
            .map(|chunk| {
                Box::new(move || {
                    let inner: Vec<Box<dyn FnOnce() + Send + '_>> =
                        chunk.chunks_mut(2).map(|c| Box::new(move || c.fill(7)) as Box<dyn FnOnce() + Send>).collect();
                    run_all(inner);
                }) as Box<dyn FnOnce() + Send>
            })
            .collect();
        run_all(tasks);
        assert!(out.iter().all(|&v| v == 7));
    }

    #[test]
    fn a_panic_comes_back_after_the_others() {
        let mut out = [0u8; 4];
        let result = catch_unwind(AssertUnwindSafe(|| {
            let mut tasks: Vec<Box<dyn FnOnce() + Send + '_>> = Vec::new();
            for (i, v) in out.iter_mut().enumerate() {
                tasks.push(Box::new(move || {
                    if i == 0 {
                        panic!("band 0");
                    }
                    *v = 1;
                }));
            }
            run_all(tasks);
        }));
        assert!(result.is_err());
        assert_eq!(out[1..], [1, 1, 1]);
    }
}
