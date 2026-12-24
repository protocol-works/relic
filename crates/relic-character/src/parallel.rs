//! Deterministic fan-out of independent work over a few threads.

/// More threads than this gain nothing on the grids of one character.
const MAX_WORKERS: usize = 8;

/// Calls `work` for every chunk of `chunk_len` items of `data` with the index of the chunk.
///
/// The result does not depend on the number of threads, since each chunk is written by one call
/// only. Where threads are not available, as on `wasm32`, the calls run one after another.
pub(crate) fn for_each_chunk<T: Send>(
    data: &mut [T],
    chunk_len: usize,
    work: impl Fn(usize, &mut [T]) + Sync,
) {
    let chunk_len = chunk_len.max(1);
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(MAX_WORKERS)
        .min(data.len().div_ceil(chunk_len));
    if cfg!(target_arch = "wasm32") || workers < 2 {
        for (i, chunk) in data.chunks_mut(chunk_len).enumerate() {
            work(i, chunk);
        }
        return;
    }
    // Neighboring chunks cost about the same, so dealing them out in turn balances the load.
    let mut hands: Vec<Vec<(usize, &mut [T])>> = (0..workers).map(|_| Vec::new()).collect();
    for (i, chunk) in data.chunks_mut(chunk_len).enumerate() {
        hands[i % workers].push((i, chunk));
    }
    let work = &work;
    std::thread::scope(|scope| {
        for hand in hands {
            scope.spawn(move || {
                for (i, chunk) in hand {
                    work(i, chunk);
                }
            });
        }
    });
}

/// Runs two independent jobs side by side where threads are available, and returns both results.
pub(crate) fn join<A: Send, B>(a: impl FnOnce() -> A + Send, b: impl FnOnce() -> B) -> (A, B) {
    if cfg!(target_arch = "wasm32") {
        return (a(), b());
    }
    std::thread::scope(|scope| {
        let a = scope.spawn(a);
        let b = b();
        match a.join() {
            Ok(a) => (a, b),
            Err(panic) => std::panic::resume_unwind(panic),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_jobs_return_their_own_result() {
        assert_eq!(join(|| 6 * 7, || "b"), (42, "b"));
    }

    #[test]
    fn every_chunk_is_visited_once_with_its_index() {
        let mut data = vec![0_usize; 1003];
        for_each_chunk(&mut data, 10, |i, chunk| {
            for slot in chunk {
                *slot += i + 1;
            }
        });
        assert!(data.iter().enumerate().all(|(k, v)| *v == k / 10 + 1));
    }
}
