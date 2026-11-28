//! GPU backends for the Chebyshev kernels of caroli: kernel-polynomial moments and time
//! propagation with a sparse Hamiltonian ([`caroli_model::SparseMatrix`]) rescaled so that its
//! spectrum lies in (−1, 1).
//!
//! The work is a chain of fused steps `T_{n+1} = 2 H̃ T_n − T_{n−1}`. Each step reduces
//! `⟨r|T_{n+1}⟩` (KPM) or accumulates `c_{n+1} T_{n+1}` (propagation) as it goes, so a whole
//! expansion runs on the GPU and only the moments or the final state come back. Several vectors
//! go through each step together (stochastic traces, several wave packets).
//!
//! - **Metal** (macOS). Apple GPUs have no f64:
//!   - [`Precision::Single`] runs in f32, about 1e-6 relative;
//!   - [`Precision::DoubleSingle`] stores and computes every number as an unevaluated sum of two
//!     f32, about 1e-14 relative, for twice the memory traffic of f32.
//! - **CUDA** (feature `cuda`): f64.

// docs.rs (`--cfg docsrs`, nightly) marks the items that exist only on macOS or with `cuda`.
#![cfg_attr(docsrs, feature(doc_cfg))]

use caroli_model::c64;

// The calls into Metal (Objective-C, through objc2) and into CUDA's driver are unsafe by nature:
// these three modules are the crate's only unsafe code, every block with its `SAFETY` reason.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub mod metal;

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod metal_walk;

#[cfg(target_os = "macos")]
pub use metal::{MetalDevice, MetalOperator};

#[cfg(target_os = "macos")]
pub use metal_walk::{MAX_DEGREE, MetalWalk, WalkTables};

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
pub mod cuda;

#[cfg(feature = "cuda")]
pub use cuda::{CudaDevice, CudaOperator};

/// Floating-point format of a Metal computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// f32.
    Single,
    /// Double-single: `hi + lo` with two f32 (48-bit significand).
    DoubleSingle,
}

/// Error of a GPU computation.
#[derive(thiserror::Error, Debug)]
pub enum GpuError {
    /// No GPU to run on, and why: no Metal device, no CUDA driver or NVRTC library, or no such
    /// CUDA device.
    #[error("no GPU: {0}")]
    Unavailable(String),
    /// The GPU could not do the work, and why: kernels that fail to compile or load, an allocation
    /// or a launch that fails, sizes beyond the kernels' 32-bit indices, inputs they do not take.
    #[error("GPU: {0}")]
    Backend(String),
}

/// `μ_n = kernel_n · mean_r ⟨r| T_n |r⟩` from the block sums `s1[n] = Σ_r ⟨T_n|T_n⟩` and
/// `s2[n] = Σ_r ⟨T_n|T_{n+1}⟩` (`μ_2n = 2 s1[n] − μ_0`, `μ_{2n+1} = 2 s2[n] − μ_1`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn doubled_moments(s1: &[c64], s2: &[c64], vectors: usize, kernel: &[f64]) -> Vec<c64> {
    let (mu0, mu1) = (s1[0], s2[0]);
    (0..kernel.len())
        .map(|k| {
            let raw = match k {
                0 => mu0,
                1 => mu1,
                _ if k % 2 == 0 => 2.0 * s1[k / 2] - mu0,
                _ => 2.0 * s2[k / 2] - mu1,
            };
            raw * (kernel[k] / vectors as f64)
        })
        .collect()
}

/// Where a computation runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    /// f64 on the CPU.
    Cpu,
    /// On the GPU (Metal) in this precision, checked against the CPU.
    Gpu(Precision),
}

/// Where a checked computation runs, and the error it may take before the CPU takes over.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    /// Where it runs: the CPU in f64, or the GPU in a precision.
    pub device: Device,
    /// Largest relative error accepted, as measured against the CPU on a sample of the work.
    pub tolerance: f64,
}

impl Options {
    /// f64 on the CPU.
    pub fn cpu() -> Self {
        Self { device: Device::Cpu, tolerance: 0.0 }
    }

    /// Fast exploration: the GPU in f32, relative errors up to 10⁻³ accepted.
    pub fn exploration() -> Self {
        Self { device: Device::Gpu(Precision::Single), tolerance: 1e-3 }
    }

    /// The GPU in double-single, relative errors up to 10⁻⁹ accepted.
    pub fn accurate() -> Self {
        Self { device: Device::Gpu(Precision::DoubleSingle), tolerance: 1e-9 }
    }
}

/// What a checked computation did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// "CPU", or the GPU and its precision.
    pub ran_on: String,
    /// Relative deviation from the CPU measured on the checked sample (scaled to the whole
    /// computation where it grows with it).
    pub deviation: Option<f64>,
    /// Why the CPU took over.
    pub fallback: Option<String>,
}
