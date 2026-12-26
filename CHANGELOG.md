<!-- SPDX-License-Identifier: MIT -->
# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and uses semantic versioning as a project convention.

## [Unreleased]

### Restored
- Restored the four A02 layout/view integration suites, all 23 offline benchmark targets, the General and Light A02 layout guides, and runnable `tensor_basic` / `tensor_light_basic` examples.
- Restored `PredicateMask::is_empty`, signed view reborrows for Light views, empty non-affine flatten overflow checks and stride-GCD collision detection.
- Added direct public-API regression tests for Light storage, indexing, views, bounded construction, auxiliary results, reduction metadata and canonical numeric helpers.
- Added deterministic property-style regressions comparing signed stride-collision classification, Python-compatible slicing and integer-range construction against independent exhaustive references.

### Fixed
- Cleared compiler warnings, rustdoc HTML-tag warnings and Clippy warnings across the library, tests, benchmarks and build script while preserving the pinned toolchain and zero third-party dependencies.
- Aligned README, CONTRIBUTING, SECURITY, SUPPORT and CHANGELOG references with the files and modules that actually exist.

### Documentation
- Reviewed source-only GitHub distribution to preserve Rust as the sole programming-language implementation (`.rs`). Non-Rust files are licensing, documentation, Cargo/GitHub configuration and required Git folder markers; no Rust algorithms were changed in this packaging audit.

### GitHub Actions hardening
- Replaced mutable `dtolnay/rust-toolchain@master` with direct installation of the repository-pinned Rust `1.99.1` compiler using `rustup`.
- Pinned GitHub Checkout (`v4.4.0`) and upload-artifact (`v4.6.2`) to verified upstream commit SHAs, and disabled persisted checkout credentials in each workflow.
- Replaced the legacy `rustsec/audit-check` workflow action with a pinned `cargo-audit 0.22.2` installation followed by `cargo audit --file Cargo.lock`, retaining scheduled and pull-request security scans. This is a CI configuration change, not a library dependency change. CI execution still requires GitHub-hosted runners and a network connection.

### Changed
- Consolidated the two formerly separate Rust source editions under the single `momiru` crate as `momiru::tensor` and `momiru::tensor_light`.
- Namespaced Cargo test targets, examples and offline benchmarks to avoid collisions.
- Relocated internal unit-test include paths, updated import paths and rebuilt project scaffolding.

### Added
- Root Cargo manifest, locked toolchain, conservative build metadata, CI workflows and developer/security documentation.
- CI source-policy, formatting, Clippy, all-feature target validation and rustdoc build steps.

### Validation and metadata
- Clarified that the nearest-rank benchmark helper is compiled under each consuming benchmark target, not under an imaginary shared `benches::support` Rust namespace; standardized the new crate/build-script metadata header alignment.
- Reconciled test header `Module` identifiers with the actual Cargo test-harness and library-unit module paths; executable test code is unchanged.
- Removed unnecessary `--allow-dirty` from release packaging, retaining Cargo's clean-source check.
- Validated locally on Linux x86_64 with Rust 1.99.1: library/all-target checks, default/all-feature/release tests, doc tests, rustfmt, Clippy with warnings denied, all benchmark target compilation, rustdoc and `cargo package --locked` passed. Cross-platform CI results and GPU execution remain unverified.

### Migration
- Former imports of `momiru::{Tensor, ...}` from the generic edition are now `momiru::tensor::{Tensor, ...}`.
- Former imports of `momiru::{Tensor, ...}` from the fixed-rank edition are now `momiru::tensor_light::{Tensor, ...}`.

## [0.1.0] - 2026-10-24

- Initial consolidated repository layout. This entry describes packaging; it does not assert that hardware conformance, compilation or benchmarking ran successfully.
