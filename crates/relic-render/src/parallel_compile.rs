//! Bounded native thread-pool helper for parallel GPU shader and pipeline pre-compilation.
//!
//! On native targets (`Metal`, `Vulkan`, `DX12`), [`wgpu::Device`] is `Send + Sync + Clone`, so
//! independent shader modules and render/compute pipelines can compile concurrently across
//! [`std::thread::scope`] worker threads (capped to `min(available_parallelism, 6)`). On
//! `wasm32`, compilation runs sequentially on the calling thread with zero extra overhead.

/// Maximum number of threads used for parallel native pipeline pre-compilation.
#[cfg(not(target_arch = "wasm32"))]
const MAX_COMPILE_THREADS: usize = 6;

/// Returns the bounded worker count for `task_count` independent compilation items on native
/// targets (`1` when `task_count <= 1` or parallelism cannot be queried).
#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub(crate) fn compile_worker_count(task_count: usize) -> usize {
    if task_count <= 1 {
        return task_count;
    }
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(MAX_COMPILE_THREADS)
        .min(task_count)
}

/// Runs `f` over every item in `tasks`, compiling in parallel across up to
/// `min(available_parallelism, 6)` native threads (using a dynamic work queue so heavy shaders
/// do not stall faster workers) and sequentially on `wasm32`.
///
/// Output order is unspecified on native targets; callers should tag each result with its target
/// slot or key.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn run_parallel<T, R, F>(tasks: Vec<T>, f: F) -> Vec<R>
where
    T: Send,
    R: Send,
    F: Fn(T) -> R + Sync,
{
    let total = tasks.len();
    let worker_count = compile_worker_count(total);
    if worker_count <= 1 {
        return tasks.into_iter().map(f).collect();
    }

    let queue = std::sync::Mutex::new(tasks.into_iter());
    let results = std::sync::Mutex::new(Vec::with_capacity(total));
    let work = || {
        let mut local = Vec::new();
        loop {
            let next = {
                let mut guard = queue
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                guard.next()
            };
            let Some(item) = next else {
                break;
            };
            local.push(f(item));
        }
        if !local.is_empty() {
            let mut out = results
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            out.extend(local);
        }
    };

    std::thread::scope(|scope| {
        for _ in 1..worker_count {
            scope.spawn(work);
        }
        work();
    });

    results
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Sequential `wasm32` fallback with no `Send`/`Sync` bounds and zero threading overhead.
#[cfg(target_arch = "wasm32")]
pub(crate) fn run_parallel<T, R, F>(tasks: Vec<T>, f: F) -> Vec<R>
where
    F: Fn(T) -> R,
{
    tasks.into_iter().map(f).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_parallel_processes_empty_single_and_many_items() {
        let empty: Vec<usize> = run_parallel(Vec::<usize>::new(), |x| x * 2);
        assert!(empty.is_empty());

        let single = run_parallel(vec![7_usize], |x| x * 3);
        assert_eq!(single, vec![21]);

        let mut many = run_parallel((0_usize..24).collect(), |x| x * x);
        many.sort_unstable();
        let expected: Vec<usize> = (0_usize..24).map(|x| x * x).collect();
        assert_eq!(many, expected);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn compile_worker_count_is_bounded() {
        assert_eq!(compile_worker_count(0), 0);
        assert_eq!(compile_worker_count(1), 1);
        assert!(compile_worker_count(100) <= MAX_COMPILE_THREADS);
        assert!(compile_worker_count(100) >= 1);
    }
}
