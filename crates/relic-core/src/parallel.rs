//! Index-parallel map for CPU work done at load or bake time, on scoped threads.
//!
//! Jobs must depend only on their index: which thread runs one is a matter of timing.

use std::sync::atomic::{AtomicUsize, Ordering};

/// The cores CPU work may use: all of them where the target has threads, else one.
pub(crate) fn available_threads() -> usize {
    #[cfg(not(target_arch = "wasm32"))]
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    #[cfg(target_arch = "wasm32")]
    let threads = 1;
    threads
}

/// Runs `job` for every index below `count` and returns the results in index order, on at most
/// `threads` threads including the caller's.
///
/// Threads claim `block` consecutive indices at a time, so slow cores and expensive stretches
/// do not hold up the rest. Work of a single block, and all work on `wasm32`, stays on the
/// calling thread. So does whatever the system refuses to start a thread for.
pub(crate) fn parallel_map_on<T: Send>(
    threads: usize,
    count: usize,
    block: usize,
    job: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    let block = block.max(1);
    let threads = threads.min(count.div_ceil(block));
    if threads <= 1 || cfg!(target_arch = "wasm32") {
        return (0..count).map(job).collect();
    }
    let next = AtomicUsize::new(0);
    let work = || {
        let mut done: Vec<(usize, Vec<T>)> = Vec::new();
        loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            let start = index.saturating_mul(block);
            if start >= count {
                return done;
            }
            let end = (start + block).min(count);
            done.push((index, (start..end).map(&job).collect()));
        }
    };
    let mut blocks = std::thread::scope(|scope| {
        // The caller claims blocks until none is left, so it needs no particular helper.
        let helpers: Vec<_> = (1..threads)
            .map_while(|_| std::thread::Builder::new().spawn_scoped(scope, work).ok())
            .collect();
        let mut blocks = work();
        for helper in helpers {
            match helper.join() {
                Ok(part) => blocks.extend(part),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        blocks
    });
    blocks.sort_unstable_by_key(|&(index, _)| index);
    let mut results = Vec::with_capacity(count);
    for (_, part) in blocks {
        results.extend(part);
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_come_back_in_index_order_for_any_threads_and_block() {
        let job = |index: usize| index * index + 1;
        for count in [0, 1, 63, 64, 65, 1000] {
            let serial: Vec<usize> = (0..count).map(job).collect();
            for threads in [0, 1, 2, 3, 7, 64, 5000] {
                for block in [0, 1, 7, 64, usize::MAX] {
                    assert_eq!(
                        parallel_map_on(threads, count, block, job),
                        serial,
                        "{count} jobs in blocks of {block} on {threads} threads"
                    );
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "job failed")]
    fn a_panicking_job_reaches_the_caller() {
        parallel_map_on(4, 100, 1, |index| {
            assert!(index != 37, "job failed");
        });
    }
}
