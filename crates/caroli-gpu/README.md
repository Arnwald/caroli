# caroli-gpu

GPU backends: the Chebyshev kernels (KPM moments, time propagation) on Metal and CUDA, and the quantum-walk sweeps on Metal, in reduced precision checked by the CPU when chosen.

Part of [caroli](https://crates.io/crates/caroli), a Rust toolbox for electronic transport in materials. Most programs depend on `caroli`, which re-exports this crate as `caroli::gpu`.

- API: [docs.rs/caroli-gpu](https://docs.rs/caroli-gpu)
- Mathematics and physics: [Reduced Precision and the GPU](https://demaudio.com/doc/caroli/precision/)
- Source: [github.com/Arnwald/caroli](https://github.com/Arnwald/caroli)

License: MIT.
