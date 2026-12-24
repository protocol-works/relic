//! Guards against GPU tests that pass because they never ran.
//!
//! Every GPU test returns early when no adapter exists, so a machine without one stays green. A
//! machine that is meant to have one sets `RELIC_REQUIRE_GPU=1`, and this test then fails if
//! the contexts the others ask for cannot be created.

use relic_render::{GpuContext, GpuContextOptions};

/// Whether this run promised a GPU.
fn required() -> bool {
    std::env::var_os("RELIC_REQUIRE_GPU").is_some_and(|v| !v.is_empty() && v != "0")
}

#[test]
fn a_run_that_requires_a_gpu_has_one() {
    let options = GpuContextOptions::new();
    let mut contexts = vec![("a headless", options)];
    if cfg!(feature = "compute") {
        contexts.push(("a headless compute", options.with_compute(true)));
    }
    for (what, options) in contexts {
        match GpuContext::headless_with(options) {
            Ok(gpu) => {
                let info = gpu.adapter.get_info();
                eprintln!(
                    "{what} context: {} ({:?}, {:?}), features {:?}",
                    info.name,
                    info.backend,
                    info.device_type,
                    gpu.adapter.features()
                );
            }
            Err(e) => assert!(
                !required(),
                "RELIC_REQUIRE_GPU is set, but {what} context cannot be created, so the GPU tests \
                 would all skip: {e}"
            ),
        }
    }
}
