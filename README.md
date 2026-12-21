<!-- SPDX-FileCopyrightText: 2026 Morteza Taleblou -->
<!-- SPDX-FileCopyrightText: 2026 Mitra Daneshmand -->
<!-- SPDX-License-Identifier: MIT -->

<div align="center">

<img src="assets/momiru.svg" alt="Momiru logo: Rust Orange gear with an M and circuit traces" width="184" height="184" />

# Momiru

### A performance-driven, Rust-native foundation for a complete AI framework

**Building toward a modern, open-source alternative to PyTorch — with explicit execution contracts, dependable tensor computation, and a path to deep learning at scale.**

[![Language: Rust](https://img.shields.io/badge/Language-Rust-D34516?style=flat-square)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)
![Version: 0.1.0 source baseline](https://img.shields.io/badge/Baseline-0.1.0-lightgrey?style=flat-square)
![Stage: active development](https://img.shields.io/badge/Stage-Active%20Development-orange?style=flat-square)

[Vision](#vision-and-goals) · [Current status](#current-implementation-status) · [Architecture](#architecture) · [Roadmap](#development-roadmap) · [Getting started](#getting-started) · [Contributors](#authors-ownership-and-governance) · [License](#license)

</div>

> **Project status:** Momiru contains a real **Rust tensor-library source baseline** with two independent public tensor modules, tests, examples, CPU-oriented benchmarks, and execution-plan infrastructure. It is **not yet a complete deep-learning framework or a drop-in PyTorch replacement**. Supported execution must be verified through actual builds, tests, and benchmarks; reserved directories are not implemented features.

## What is Momiru?

**Momiru** is an MIT-licensed, Rust-native project for high-performance tensor computation and, ultimately, an integrated AI/ML ecosystem. The long-term ambition is a dependable framework for tensor operations, automatic differentiation, neural networks, training, evaluation, computer vision, data processing, and deployment — capable of replacing PyTorch in workloads that Momiru explicitly supports and validates.

Momiru is a separate Rust implementation from **[Momijo](https://github.com/taleblou/momijo)**, its Mojo-native sibling. Both share co-founders and technical ambitions; neither implies binary compatibility, identical public APIs, or shared internals.

## Vision and goals

We aim to build an AI framework with the **expressiveness researchers expect** and the **control and predictable performance systems programmers need**.

1. **Correct tensors first:** type, shape, stride, layout, indexing, broadcasting, memory ownership and numerical behavior must be well-defined.
2. **High performance:** optimize CPU operations and introduce GPU/device backends only with validated, workload-specific evidence.
3. **Safe, explicit execution:** use documented Rust ownership contracts, checked buffer/view lifetimes, and bounded `unsafe` code only where justified.
4. **Automatic differentiation:** implement a sound gradient engine with verifiable backward rules.
5. **Complete learning workflows:** models, layers, losses, optimizers, schedulers, data loaders, checkpoints, and inference.
6. **Scalable ecosystem:** add vision, dataframes, visualization, profiling, mixed precision, and eventually distributed/accelerated workloads.
7. **Open engineering:** publish tests, known limitations, benchmark methodology and release evidence.

**Replacing PyTorch is the strategic destination, not a present feature-parity claim.** Any compatibility promises or performance comparisons must be backed by an explicit feature matrix and reproducible tests. Existing PyTorch Python programs are not assumed to run unchanged.

## Current implementation status

The status below describes the checked-in source tree reviewed on **21 December 2026**. **Source present** means implemented files exist; it does not claim that artifacts were released or GPU execution is available.

| Area | Status in this source snapshot | Scope / evidence |
| --- | --- | --- |
| `momiru::tensor` | **Source present** | Generic-element tensors, runtime-defined N-D shapes, signed-stride host layouts/views, indexing and zero-copy reshape. No numerical execution module is implemented in this edition. |
| `momiru::tensor_light` | **Source present** | Independent fixed-rank `f32` tensor edition, with compile-time rank **0–8**, owned storage, signed views, auxiliary results and constrained execution. |
| Execution-plan infrastructure | **Source present (Light only)** | UASDEA-style validated/frozen plans, deterministic runtime, a restricted built-in CPU `f32` provider and feature-gated offline AOT prototype components. |
| CPU-oriented optimization work | **Source present** | Portable and AVX2 CPU kernel paths, alignment/tuning validation and 23 offline benchmark targets; measured gains are not asserted. |
| Tests | **Sources present** | Unit, regression and integration suites for both editions, including layout, view, RNG, allocation, runtime and execution-validation coverage. |
| Examples and benchmarks | **Sources present** | Runnable `tensor_basic` and `tensor_light_basic` examples plus 23 declarative benchmark targets. |
| Repository infrastructure | **Present** | Cargo manifest/lock, pinned Rust toolchain, build script, GitHub workflows and maintainer documentation. |
| Rust build and test pass | **Validated locally (Linux x86_64)** | Library and all-target checks (default and all features), tests, doc tests, formatting, Clippy, rustdoc, package build and benchmark compilation were exercised with Rust 1.99.1 during the audit. The GitHub Actions matrix remains the cross-platform reference. |
| GPU backend and signed artifact loader | **Not verified / not shipped as a complete runtime** | Do not infer them from prototype or target abstractions. |
| `momiru::dataframe` | **Reserved only** | Future domain directory, not a registered Rust module. |
| `momiru::learn` | **Reserved only** | Future autograd/training domain, not a registered Rust module. |
| `momiru::vision` | **Reserved only** | Future domain directory, not a registered Rust module. |
| `momiru::visual` | **Reserved only** | Future domain directory, not a registered Rust module. |

**Programming-language source policy:** Momiru contains only Rust (`.rs`) code. Markdown, TOML, YAML, the Cargo lockfile and GitHub metadata are documentation and configuration rather than additional programming-language implementations. There are exactly **two tensor editions**; `dataframe`, `learn`, `vision`, and `visual` are planned **peer domains**, not `*_light` variants. In particular, `src/momiru/lib.rs` currently exposes **only** `tensor` and `tensor_light`, with **no root `momiru::Tensor` alias**.

## Architecture

### Single crate; two explicitly selected tensor APIs

```text
momiru/
├── src/
│   └── momiru/
│       ├── lib.rs           # Exposes tensor and tensor_light
│       ├── tensor/          # Generic-element, runtime-ND tensor edition
│       ├── tensor_light/    # Independent fixed-rank f32 tensor edition
│       ├── dataframe/       # Reserved: future data processing
│       ├── learn/           # Reserved: future autograd / neural networks
│       ├── vision/          # Reserved: future computer vision
│       └── visual/          # Reserved: future visualization
├── tests/                   # Unit/regression includes and integration tests
├── examples/                # Runnable tensor and tensor_light examples
├── benches/                 # 23 declarative offline CPU benchmark targets
├── docs/a02/                # Host layout behavior guides
├── .github/                 # CI, release and security workflows
├── build.rs                 # Conservative build/admission provenance checks
├── Cargo.toml               # Single crate, explicit features and bench targets
├── rust-toolchain.toml      # Pinned Rust toolchain
└── LICENSE                  # MIT, both copyright holders
```

| Aspect | `momiru::tensor` | `momiru::tensor_light` |
| --- | --- | --- |
| Intended use | General host tensors with runtime-determined dimensions | Specialized FP32 tensors with compile-time rank |
| Public tensor type | `Tensor<T>` | `Tensor<const R: usize>` (`f32` alias) |
| Shape/rank | Dynamic N-D | `R` from 0 through 8 |
| Numerical execution | None in this edition; host layout, views and indexing only | Restricted built-in `f32` CPU provider for validated frozen plans |
| Storage/views | Generic element and signed-stride host view interfaces | Separate fixed-rank nonnegative and signed view interfaces |
| Execution-plan code | Not implemented | `execution` module with validated frozen plans, runtime, CPU backend and feature-gated `aot` |
| Cross-edition conversion | Not implicit | Not implicit |

**UASDEA-based execution** is an architectural contract in the present source: numerical execution is associated with explicitly validated plans and supported capabilities, rather than an unconditional global eager-compute facade. The current AOT and artifact identities are **prototypes**, not claims of a cryptographically signed production release system.

```mermaid
flowchart TD
    Client[Client application] --> GT[momiru::tensor: generic N-D]
    Client --> LT[momiru::tensor_light: fixed-rank f32]
    Client -. Future application domain adapters .-> Apps[Reserved: learn / vision / dataframe / visual]
    Apps -. Explicit public APIs when implemented .-> GT
    Apps -. Explicit public APIs when implemented .-> LT
    GT --> GA[Host storage / layout / views]
    LT --> LA[Own storage / views / execution]
    LA --> CPU[Validated CPU execution and feature-gated AOT]
    CPU -. Future verified accelerators .-> Other[GPU / extended backends]
```

The diagram is a **high-level architectural view**, not a promise that reserved domains or GPU execution already work. Read the [General layout guide](docs/a02/momiru-general-layouts.md) and [Light layout guide](docs/a02/momiru-light-layouts.md) for the implemented host layout contracts.

## Development roadmap

These milestones are **planned engineering phases**, not fixed release dates. A feature counts as complete only with tested and documented supported configurations.

| Phase | Focus | Expected deliverables | Acceptance gate | Position |
| --- | --- | --- | --- | --- |
| **R0 — Foundation** | Consolidated Rust source and architecture | One Cargo crate, independent tensor APIs, dual-author MIT attribution, tests, examples, docs, CI workflows. | Source structure and contracts review. | **Source established** |
| **R1 — Verified tensor engines** | Establish a dependable baseline | Compile/test both tensor editions on pinned toolchain, validate edge cases and CPU execution plans. | `cargo test`, conformance and cross-platform CI with public logs. | **Local validation complete; cross-platform CI pending** |
| **R2 — CPU performance and execution** | Efficient numerical computing | Optimize hot paths, SIMD/parallel CPU execution, offline AOT validation, memory reuse. | Correctness parity, measured latency/throughput, no unsafe regressions. | Existing source work; validation pending |
| **R3 — Autograd** | Reverse-mode differentiation | Graph/tape design, backward kernels, gradient accumulation and controls. | Reference/finite-difference gradient checks. | Planned |
| **R4 — `learn` training framework** | Train useful models end to end | Modules/layers, losses, optimizers, schedulers, datasets, batch loading, checkpointing. | Reproducible training, inference and resume examples. | Reserved today |
| **R5 — Devices and AI domains** | Broader acceleration and workloads | Verified GPU backend(s), device transfer; `vision`, `dataframe`, `visual` modules with explicit adapters. | Device parity, independent module tests and supported-platform matrix. | Planned |
| **R6 — Advanced deep learning** | Competitive model capabilities | Mixed precision, attention/Transformers, efficient inference, distributed execution where appropriate. | Model-level parity, convergence tests, end-to-end benchmarks. | Long-term goal |
| **R7 — Stable PyTorch-alternative workflows** | Trustworthy public distribution | Versioned APIs, tutorials, feature comparison, crates/release workflow, upgrade/migration guidance. | Reviewable compatibility matrix, security and performance evidence, stable release criteria. | Long-term goal |

### What happens next?

Local validation has exercised **R1** for the two existing tensor editions using Rust 1.99.1, including the optional AOT feature and benchmark compilation. Remaining R1 evidence is cross-platform CI execution and independently reproduced benchmark records; identify remaining gaps before starting the autograd core and initial model-training pipeline.

### Intended model-training workflow (future)

```mermaid
flowchart LR
    Data[Data and batching] --> Model[Neural network forward]
    Model --> Loss[Loss computation]
    Loss --> Grad[Autograd backward]
    Grad --> Step[Optimizer step]
    Step --> Model
    Model --> Eval[Metrics and inference]
    Eval --> Save[Checkpoint / deployment]
```

This describes the intended **full framework**; the `learn` module and these training interfaces are **not yet implemented** in the provided snapshot.

## Getting started

### Requirements

- **Rust 1.99.1**, pinned in [`rust-toolchain.toml`](rust-toolchain.toml), with Cargo, Clippy and rustfmt.
- The provided package is Rust **edition 2021**, version **0.1.0** as a source baseline; this version number is **not proof of a published release**.
- No third-party Rust crate dependencies are currently declared in `Cargo.toml`.
- A supported target for the relevant CPU functionality; architecture-specific optimizations remain guarded by their own contracts.

Clone or unpack the project, then run from its root:

```bash
cargo check --locked
cargo check --locked --all-targets
cargo test --locked
cargo test --locked --features aot
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
```

Run examples from each **existing** tensor edition:

```bash
cargo run --example tensor_basic
cargo run --example tensor_light_basic
```

For example, the general edition supports generic-element host storage:

```rust
use momiru::tensor::Tensor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut values = Tensor::from_vec([2, 3], vec![0_i64, 1, 2, 3, 4, 5])?;
    values[[1, 2]] = 42;
    assert_eq!(values[[1, 2]], 42);
    Ok(())
}
```

The fixed-rank edition instead uses `momiru::tensor_light::Tensor::<R>` with an `f32` payload, as shown in [`examples/tensor_light_basic.rs`](examples/tensor_light_basic.rs). The API types are deliberately distinct, and no root-level `momiru::Tensor` is provided.

**Verification note:** The commands above describe the repository's validation surface. Generate local API documentation with `cargo doc --no-deps --all-features --open`.

See the [General layout guide](docs/a02/momiru-general-layouts.md), the [Light layout guide](docs/a02/momiru-light-layouts.md), and [CONTRIBUTING.md](CONTRIBUTING.md).

## Testing, benchmarking and release standards

Correctness and credible performance evidence are central to Momiru's direction:

- **Type and shape safety:** scalar/empty/high-rank inputs, overflow, indices, aliases, views, layouts and lifetimes.
- **Numerical behavior:** stable reductions, IEEE edge cases, precision guarantees and typed operation dispatch.
- **Execution contracts:** bound/frozen plans, CPU capability checks, output initialization, replay behavior, and conservative unsupported-target handling.
- **Memory safety:** review `unsafe` invariants and test aliasing, initialization and bounds assumptions.
- **Autograd (future):** analytical and finite-difference tests for each differentiable operation.
- **Performance:** publish hardware, compiler/profile, workload shapes, warmups, threads, timing methodology, baseline and variability.
- **Releases:** pass relevant test/CI gates, document actual hardware coverage, and avoid presenting AOT prototypes as signed production artifacts.

For an existing offline benchmark target, use `cargo bench --bench tensor_cpu_matmul` only after confirming your toolchain/build. A benchmark **file** does not establish a cross-platform benchmark **result**; record the toolchain, target, CPU and measured output when reporting performance.

## Documentation and contribution

| Resource | Purpose |
| --- | --- |
| [General layout guide](docs/a02/momiru-general-layouts.md) | Runtime-rank host layout, views and stepped slicing contracts. |
| [Light layout guide](docs/a02/momiru-light-layouts.md) | Fixed-rank signed layouts, flattening, broadcasting and overlap rules. |
| [Examples](examples/) | Runnable `tensor_basic` and `tensor_light_basic` programs. |
| [Benchmark targets](benches/) | Offline CPU benchmark sources declared in `Cargo.toml`. |
| [Contributing](CONTRIBUTING.md) | Code quality and PR workflow. |
| [Security](SECURITY.md) | Responsible vulnerability reports. |
| [Code of Conduct](CODE_OF_CONDUCT.md) | Community standards. |
| [Changelog](CHANGELOG.md) | Source and packaging history. |
| [Support](SUPPORT.md) | Project help and communication. |
| Rustdoc | Generate locally with `cargo doc --no-deps --all-features --open`. |

Contributions should maintain explicit module boundaries, avoid unreviewed unsafe behavior, include tests for observable functionality, and provide reproducible benchmarks for optimization claims.

## Authors, ownership and governance

Momiru is jointly created and stewarded by **two founders, authors, and project co-owners**:

| Contributor | Roles |
| --- | --- |
| **Morteza Taleblou** | Co-founder · Co-owner · Author · Maintainer · Copyright holder |
| **Mitra Daneshmand** | Co-founder · Co-owner · Author · Maintainer · Copyright holder |

Both names are included in `Cargo.toml`, the source SPDX headers, and the MIT license. **Project co-ownership and authorship do not automatically configure GitHub organization or repository administrator privileges:** those permissions and `CODEOWNERS` reviews must be maintained separately.

**Repository:** [github.com/taleblou/momiru](https://github.com/taleblou/momiru)  
**Related Mojo project:** [github.com/taleblou/momijo](https://github.com/taleblou/momijo)  
**Project website:** [taleblou.ir](https://taleblou.ir/)

## License

Momiru is released under the **[MIT License](LICENSE)**.

```text
Copyright (c) 2026 Morteza Taleblou
Copyright (c) 2026 Mitra Daneshmand
```

The MIT license permits use, modification and redistribution under its license-notice and copyright-preservation conditions. Read the full [LICENSE](LICENSE) for the exact legal terms and disclaimer.

---

**Momiru:** an independent Rust tensor foundation today, with the ambition to grow into a complete, efficient and reliable PyTorch alternative.
