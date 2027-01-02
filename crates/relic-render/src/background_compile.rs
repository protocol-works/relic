//! Compile threads for pipelines that [`crate::Renderer::warm_scene`] starts ahead of their first
//! frame ([`BackgroundCompiler`]).
//!
//! A driver can take seconds over one large shader, so no number of pipelines per frame is small
//! enough for a frame loop. A job here fills a [`std::sync::OnceLock`] that the frame loop reads
//! too: whoever needs the pipeline before the job is done waits for it, or compiles it if the job
//! has not begun.

use crate::mesh::MeshPipelineKey;

/// What a job compiles. Pipelines of meshes, skinned ones too, are told apart by the address of
/// their cache, which the job keeps alive, and their slot in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum JobKey {
    Mesh { cache: usize, slot: usize },
    Shader { module: u64, key: MeshPipelineKey },
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::BackgroundCompiler;
#[cfg(target_arch = "wasm32")]
pub(crate) use none::BackgroundCompiler;

/// There are no threads to compile on, and a pipeline may not move to one.
#[cfg(target_arch = "wasm32")]
mod none {
    use super::JobKey;

    #[derive(Debug)]
    pub(crate) enum BackgroundCompiler {}

    impl BackgroundCompiler {
        pub(crate) fn new() -> Option<Self> {
            None
        }

        pub(crate) fn is_pending(&self, _: JobKey) -> bool {
            match *self {}
        }

        pub(crate) fn submit(&self, _: JobKey, _: impl FnOnce() + 'static) {
            match *self {}
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{Receiver, Sender, channel};
    use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
    use std::thread::JoinHandle;

    use super::JobKey;

    /// Compile threads: one big shader must not hold up all the small ones behind it.
    const THREADS: usize = 2;

    type Job = (JobKey, Box<dyn FnOnce() + Send>);

    /// A queue of pipelines and the threads that compile them.
    #[derive(Debug)]
    pub(crate) struct BackgroundCompiler {
        jobs: Option<Sender<Job>>,
        pending: Arc<Mutex<HashSet<JobKey>>>,
        stop: Arc<AtomicBool>,
        threads: Vec<JoinHandle<()>>,
    }

    fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(PoisonError::into_inner)
    }

    impl BackgroundCompiler {
        /// Starts the threads, or `None` where the system gives none.
        pub(crate) fn new() -> Option<Self> {
            let (jobs, queue) = channel::<Job>();
            let queue = Arc::new(Mutex::new(queue));
            let pending = Arc::new(Mutex::new(HashSet::new()));
            let stop = Arc::new(AtomicBool::new(false));
            let threads: Vec<_> = (0..THREADS)
                .filter_map(|_| {
                    let (queue, pending, stop) = (queue.clone(), pending.clone(), stop.clone());
                    std::thread::Builder::new()
                        .name("relic-compile".to_owned())
                        .spawn(move || work(&queue, &pending, &stop))
                        .ok()
                })
                .collect();
            (!threads.is_empty()).then_some(Self {
                jobs: Some(jobs),
                pending,
                stop,
                threads,
            })
        }

        /// Whether `key` waits for its turn or is being compiled.
        pub(crate) fn is_pending(&self, key: JobKey) -> bool {
            lock(&self.pending).contains(&key)
        }

        /// Hands `compile` to the threads, unless `key` is with them already.
        pub(crate) fn submit(&self, key: JobKey, compile: impl FnOnce() + Send + 'static) {
            if !lock(&self.pending).insert(key) {
                return;
            }
            let job: Job = (key, Box::new(compile));
            let refused = match &self.jobs {
                Some(jobs) => jobs.send(job).err().map(|refused| refused.0),
                None => Some(job),
            };
            if let Some((key, compile)) = refused {
                compile();
                lock(&self.pending).remove(&key);
            }
        }
    }

    impl Drop for BackgroundCompiler {
        /// Waits for what is being compiled, so that no thread is in the driver when its device goes, and
        /// leaves the rest.
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            self.jobs = None;
            for thread in self.threads.drain(..) {
                drop(thread.join());
            }
        }
    }

    /// Removes its key even if the job panics: the frame loop then compiles the pipeline itself.
    struct Finished<'a>(&'a Mutex<HashSet<JobKey>>, JobKey);

    impl Drop for Finished<'_> {
        fn drop(&mut self) {
            lock(self.0).remove(&self.1);
        }
    }

    fn work(queue: &Mutex<Receiver<Job>>, pending: &Mutex<HashSet<JobKey>>, stop: &AtomicBool) {
        loop {
            let next = lock(queue).recv();
            let Ok((key, compile)) = next else { return };
            let _finished = Finished(pending, key);
            if stop.load(Ordering::Relaxed) {
                return;
            }
            compile();
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc::channel;

    use super::*;

    const fn job(slot: usize) -> JobKey {
        JobKey::Mesh { cache: 1, slot }
    }

    #[test]
    fn a_job_runs_once_and_is_pending_until_it_is_done() {
        let compiler = BackgroundCompiler::new().expect("threads");
        let (go, wait) = channel::<()>();
        let (done, finished) = channel::<()>();
        let runs = Arc::new(AtomicUsize::new(0));
        let counted = runs.clone();
        compiler.submit(job(3), move || {
            wait.recv().expect("told to go on");
            counted.fetch_add(1, Ordering::Relaxed);
            done.send(()).expect("somebody waits");
        });
        assert!(compiler.is_pending(job(3)) && !compiler.is_pending(job(4)));
        let again = runs.clone();
        compiler.submit(job(3), move || {
            again.fetch_add(1, Ordering::Relaxed);
        });
        go.send(()).expect("the job waits");
        finished.recv().expect("the job ran");
        while compiler.is_pending(job(3)) {
            std::thread::yield_now();
        }
        drop(compiler);
        assert_eq!(runs.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn dropping_it_waits_for_what_has_begun() {
        let compiler = BackgroundCompiler::new().expect("threads");
        let (begun, begins) = channel::<()>();
        let done = Arc::new(AtomicBool::new(false));
        let told = done.clone();
        compiler.submit(job(0), move || {
            begun.send(()).expect("somebody waits");
            for _ in 0..1000 {
                std::thread::yield_now();
            }
            told.store(true, Ordering::Relaxed);
        });
        begins.recv().expect("the job begins");
        drop(compiler);
        assert!(done.load(Ordering::Relaxed));
    }
}
