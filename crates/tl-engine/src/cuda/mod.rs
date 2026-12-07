//! The CUDA backend: the same forward pass as the CPU reference, in GPU memory.
//!
//! - [`driver`]: the NVIDIA driver and runtime compiler, loaded at run time.
//! - `kernels.cu`: one CUDA kernel per mechanism, compiled when the engine starts.
//! - [`model`]: the model's weights in device memory and the forward pass that launches the kernels.

pub mod driver;
pub mod model;

pub use model::{CudaModel, CudaState};
