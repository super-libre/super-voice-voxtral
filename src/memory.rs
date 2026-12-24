// SPDX-License-Identifier: GPL-3.0-only
//! What the device has room for: the memory this process's pools hold on it,
//! and what it has left beyond them, which the warm-up and long requests are
//! sized against (see [`crate::inference`]).

use burn::prelude::Device;

/// Bytes the device has left beyond what this process's pools hold.
///
/// The driver's own figure where it gives one, which counts what other
/// programs and the display hold: CUDA's, and Vulkan's where the driver
/// reports a memory budget (every driver but Mesa's RADV, where wgpu turns
/// it off). Elsewhere (Metal, ROCm, RADV) the device's capacity less what the
/// pools hold, which knows nothing of other programs. `None` where neither is
/// known.
#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal"
))]
// Which other devices the build has depends on Burn's features.
#[allow(clippy::match_wildcard_for_single_variants)]
pub fn free(device: &Device) -> Option<u64> {
    match device.as_dispatch() {
        burn::backend::DispatchDevice::Cube(cube) => {
            let client = cube.client();
            client.memory_available().or_else(|| {
                let capacity = client.properties().memory.max_memory()?;
                Some(capacity.saturating_sub(held(device)))
            })
        }
        // Every other device the build has: one, several or none.
        #[allow(unreachable_patterns)]
        _ => None,
    }
}

/// [`free`] without a GPU backend: unknown.
#[cfg(not(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal"
)))]
pub fn free(_device: &Device) -> Option<u64> {
    None
}

/// Bytes this process's pools hold on the device: in use, and pages kept for
/// reuse until the next cleanup.
#[cfg(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal"
))]
#[allow(clippy::match_wildcard_for_single_variants)]
pub fn held(device: &Device) -> u64 {
    match device.as_dispatch() {
        burn::backend::DispatchDevice::Cube(cube) => {
            cube.client()
                .memory_report(burn::cubecl::MemoryScope::Device)
                .usage()
                .reserved_bytes
        }
        #[allow(unreachable_patterns)]
        _ => 0,
    }
}

/// [`held`] without a GPU backend: nothing it can read.
#[cfg(not(any(
    feature = "cuda",
    feature = "rocm",
    feature = "vulkan",
    feature = "metal"
)))]
pub fn held(_device: &Device) -> u64 {
    0
}

/// `bytes` in GiB, for the log.
#[allow(clippy::cast_precision_loss)]
pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 30)
}
