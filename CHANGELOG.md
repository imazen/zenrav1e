# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/zenrav1e/latest?style=flat-square)](https://github.com/imazen/zenrav1e/releases)


## [Unreleased]

### Changed

- Film-grain support now lives inside zenrav1e. Use the existing
  `zenrav1e::config::GrainTableSegment` and prelude re-exports in place of
  types imported directly from `av1-grain`. The table helpers report
  `At<std::io::Error>` for writing and `At<GrainTableParseError>` for parsing.

## [0.2.1] - 2026-12-14

### Changed
- **`cooptloop_trace` visibility:** marked `pub mod cooptloop_trace` `#[doc(hidden)]` in `src/lib.rs` and marked producer instrumentation (`Record`, `begin_block`, `end_block`, `commit_block`, `record`) `#[doc(hidden)]` and `#[deprecated(since = "0.2.1")]` (to become crate-private in `0.3.0`) in `src/cooptloop_trace.rs`, keeping `len`, `dropped`, `clear`, and `dump_tsv` clean `pub`.
- **Documentation:** replaced the outdated `"All changes are additive"` claim in `README.md` / `README.crates.md` with accurate `0.2.x` migration notes (`FrameParameters::frame_hints` / `EncoderConfig` / `*SpeedSettings` struct additions, pure-Rust default features, `At<RateControlError>`), and updated Quick Start snippets to `0.2.1`.

## [0.2.0] - 2026-12-14

### Changed (BREAKING)
- **`#![forbid(unsafe_code)]` in the pure-Rust core (#53).** Default library builds (whenever `asm`, `capi`, `binaries`, `decode_test`, and `decode_test_dav1d` are disabled) now forbid `unsafe` code across the entire crate:
  - Replaced raw-pointer tiling borrows in `src/tiling/` (`PlaneRegionMut`, `TileBlocksMut`, `TileMotionStatsMut`, `TileRestorationStateMut`, `TileStateMut`, `tiler.rs`) with safe slice/scatter-on-drop and reborrow helpers, generation-tagged `FrameMEStats` snapshots, and non-blocking `try_write` backoff on drop.
  - Replaced raw pointers in `CDFContextLog` with bounded `CDFOffset<CDF_LEN>` LIFO snapshots and partial rollback.
  - Replaced `MaybeUninit` / `uninit_array` scratch buffers (`TxScratch`, `Aligned::zeroed()`, `cdef`, `lrf`, `mc`, `predict`, `transform`) and `Opaque::downcast` pointer casts with safe Rust.
  - Gated `NEXT_ME_GEN` in `src/me.rs` with `#[cfg(target_has_atomic = "64")]` and a safe `Mutex<u64>` fallback for 32-bit / WASM targets.
- **Pure-Rust, toolchain-free default features.** `default` is now `["threading"]` (was `["asm", "threading", "signal_support", "scenechange"]`). `asm` (NASM / GAS SIMD), `scenechange` (`av-scenechange`), and `signal_support` (`signal-hook`) are opt-in and remain enabled under `binaries` for the CLI. Library consumers wanting assembly SIMD enable `features = ["asm"]`.
- **New public config fields and types** (breaking for exhaustive struct construction; `EncoderConfig` and `FrameParameters` support `..Default::default()`, while speed-preset structs `PredictionSpeedSettings`, `PartitionSpeedSettings`, and `TransformSpeedSettings` only derive `Default` under `#[cfg(test)]` and should be constructed via `SpeedSettings::from_preset(n)` or `SpeedSettings::default()` and mutated):
  - `EncoderConfig`: `variance_boost_strength: Option<f64>`, `variance_boost_deep: Option<(f64, u8)>`, `quant_rounding_bias: Option<u8>`, `ssim_rdmult_strength: Option<f64>`, `coeff_rd_stack: Option<CoeffRdStack>`, plus new `CoeffRdStack` struct and corresponding `InvalidConfig` variants.
  - `FrameParameters`: `frame_hints: Option<Arc<FrameHints>>`, plus new `#[non_exhaustive]` `FrameHints` struct (`sb_q_scale: Option<Box<[f32]>>`).
  - `PredictionSpeedSettings`: `palette: PaletteMode`, `intrabc: bool`, `intrabc_hash: bool`, `filter_intra: Option<bool>`, `num_modes_rdo_override: Option<u8>`.
  - `PartitionSpeedSettings`: `split_trial_depth: u8`, `mixed_3way_partitions: bool`, `topdown_prune: Option<TopdownPartitionPrune>`.
  - `TransformSpeedSettings`: `rdo_tx_size_override: Option<bool>`, `rdo_tx_type_override: Option<bool>`, `rdo_tx_size_depth: Option<u8>`.
  - Under `features = ["serialize"]`, all new fields carry `serde(default)` (with `split_trial_depth = 1` and `intrabc_hash = true`), so serialized `v0.1.4` TOML configs remain backwards-compatible.
- **`whereat` error traces on `RateControlError`; bare `InvalidConfig` and `EncoderStatus`.** `RateControlConfig::from_summary_slice` and `RateControlSummary::from_slice` now return `Result<_, whereat::At<RateControlError>>`, and `At` is re-exported at the crate root. `Config::validate`, `Config::new_context`, `Config::tiling_info`, `ConfigResult<T>`, and channel constructors return bare `InvalidConfig`; `EncoderStatus` stays bare on the encode hot path.
- **Configuration bounds & validation (#8, #12, #20, #22, #44).** `Config::validate` now accepts 1–65535 px dimensions for all sequences (not only still pictures), raises default `max_pixel_count` from 64 MP to 120 MP, rejects effective frame rates above `MAX_FRAME_RATE` (65536 fps) with `InvalidFrameRateDen`, enforces `seg_boost` in `0.5..=4.0` (`InvalidSegBoost`), and validates finite ranges on float/bit-depth knobs.

### Added
- **Cooperative cancellation & cumulative progress via `how-far` (#52, #48).** Behind `features = ["stop"]`, `Context::set_pulse(SharedPulse)` and `Context::share_pulse(&dyn Pulse)` report completed superblocks and frame-packaging progress and honor cooperative cancellation cumulatively across frames and queued lookahead frames. `zenrav1e` re-exports `PlanError`, `Pulse`, and `SharedPulse` alongside `enough::{Stop, StopReason, Unstoppable}`; `Context::set_stop` wraps tokens in `how_far::StopOnly`. Cancellation checks now also propagate through `encode_partition_bottomup` and `encode_partition_topdown` recursion nodes (#48).
- **`Tune::Ssimulacra2` and still-image RD improvements:**
  - `Tune::Ssimulacra2`: initial 2-component landing (aom-parity chroma delta-q + SSIMULACRA2 QM curves) measured ~−4.28% median ssim2 BD-rate vs tune-off on a 22-image corpus, followed by stacked incremental additions: size-conditional QM-weighted RD distortion, per-superblock `delta_q` Variance Boost (−2.34% median ssim2 BD-rate), and a `{7, 5, 3}` loop-filter sharpness schedule (−0.43% median ssim2 BD-rate).
  - Multi-level Viterbi trellis RDOQ (`enable_trellis`): −0.94% mean BD-rate(Y) on a 38-image photo corpus, plus a `cdf_rate` log2 lookup table (5.8× speedup, byte-identical).
  - Default-off RDO/quantization knobs (byte-identical when `None`): `CoeffRdStack`, `ssim_rdmult_strength`, `variance_boost_strength`, `variance_boost_deep`, `quant_rounding_bias`, `FrameHints`, `num_modes_rdo_override`, `TopdownPartitionPrune`, and decoupled `rdo_tx_size_override` / `rdo_tx_type_override` / `rdo_tx_size_depth`.
- **Screen-content coding tools:**
  - AV1 `PaletteMode::{Off, Auto, Always}` (default `Off`): luma + joint chroma (UV) palette search, AA-aware screen-content detection in `Auto`, and `--palette` CLI flag.
  - Intra block copy (`intrabc`, default `false`; `intrabc_hash`, default `true`, inert unless `intrabc` is enabled): DV prediction, validity checks, diamond SAD search, and `av1_hash_table`-style CRC-32C exact-match lookup (`src/intrabc_hash.rs`), plus `--intrabc` / `--intrabc-hash` CLI flags.
- **Extended AV1 partitions & deeper SPLIT trials (#26, #27):** top-down RDO search for `PARTITION_HORZ_4`/`VERT_4`, `PARTITION_HORZ_A`/`HORZ_B`/`VERT_A`/`VERT_B` (`mixed_3way_partitions`), and configurable recursive SPLIT child estimation (`split_trial_depth`).
- **Tooling, API surface & verification gates:** versioned public-API surface snapshots in `docs/public-api/` (`apidoc/` + `zenutils-apidoc`), `cooptloop_trace` analysis feature and `examples/cooptloop_trace_dump.rs` (preserving records after unwind, #49), executable identity/reconstruction/sliver gates (`examples/{gate_identity,recon_probe,ivf_raw,sliver64_rd}.rs` and `just` recipes).

### Changed
- **MSRV, dependencies & lockfile:** Rust 2024 edition with `rust-version = "1.89"`; added `whereat` 0.1.5 and `how-far` 0.1.0 (under `stop`), moved `safe_unaligned_simd` 0.2.5 behind `asm`, added `how-far-along` 0.1.0, `zenbench` 0.1.12, and git-pinned `rav1d-safe` (`66f58fa6`, `Strictness::Strict` default) in `[dev-dependencies]`, refreshed third-party `Cargo.lock` entries (`c3f7227d`), and updated yanked `Cargo.lock` entries (`pin-project-lite` 0.2.19, `serde`/`serde_core`/`serde_derive` 1.0.230).
- **Documentation (#50):** refreshed `README.md` with `#![forbid(unsafe_code)]`, `how-far` pulse docs, `Tune::Ssimulacra2`, screen-content features, Viridian adaptive spec plate, green CI/crates/docs/MSRV badges, ecosystem footer, and regenerated `README.crates.md` via `gen-readme-crates.sh`.
- **CI & repository QA (#50, #51, #54):** added `test-fast` Cargo profile and `cargo-nextest` CI execution, PR concurrency keyed by `github.ref`, monthly grouped Dependabot updates, Scorecard workflow, and zero-noise `codecov.yml`.

### Fixed
- **Lossless encoding (#9, #24, #44):** routed `quantizer = 0` to `new_lossless` (preventing `base_q_idx = 1` floor), fixed frame-header / CFL / 4×4 WHT chroma / LRF lossless coding (#9), suppressed tx-size syntax on coded-lossless inter frames (#24), preserved exact lossless WHT coefficients under trellis, and required exact match on all visible owned samples before accepting lossless inter skip (#44).
- **Small video frames (#44):** accepted 1–15 px sequence dimensions with strict decode/reconstruction coverage down to 1×1 across 8/10/12-bit and all chroma layouts.
- **Reconstruction & loop-filter conformance (#32, #33):** prepared top-left/left intra edges accurately for filter-intra (`#33`), predicted skipped intra blocks into `rec` (`write_tx_blocks`), applied signaled `Sgrproj` LRF units when `enable_cdef = false` (`#32`), honored frame-header `sharpness` in deblocking filter & level optimization, and fixed `sse_h_edge` axis lookup.
- **Extended partition & sliver conformance (#26, #28, #34, #35):** keyed `TX_64X16`/`TX_16X64` eob CDF on coded tx size and lifted intra/inter sliver caps, derived 4:2:0 chroma TU grids from `BlockSize::subsampled_size` (`#35`), fixed `BLOCK_4X16`/`BLOCK_16X4` dual-MV chroma prediction, `has_tr` spatial MV availability, and `BlockSize::ge_8x8_ordinal()` (`#26`), and retained partial weighted-SSE / chroma error at frame edges (`sub8_inter_roundtrip`).
- **QM conformance (#29):** coded `qm_v` according to sequence `separate_uv_delta_q` and fixed rectangular transform QM matrix orientation.
- **Context & segmentation:** fixed `CDFContextLog` cross-field overspill/ordering (`9959b2a7`), re-signaled segment data in `segmentation_optimize` when primary ref lacks usable `ALT_Q` (`#31`), and dropped overly aggressive `rdo_tx_type_decision` first-iteration early-exit.
- **8-bit-in-`u16` CDEF assertion (#10):** routed 8-bit `Context<u16>` x86 SIMD transform/predict/`put_8tap` paths to clamped Rust kernels.
- **CLI, docs, lints, fuzz & CI:** made the CLI key-value serializer (`src/bin/kv.rs`, used for speed-preset display) return `Error::Unsupported` instead of `unimplemented!()` (#2), made CLI `--load-config` (`src/bin/common.rs`) and `--save-config` (`src/bin/common.rs` shared by `rav1e` and `rav1e-ch`, serializing before creating the output file) return `CliError` instead of panicking on TOML parse/serialization errors, fixed broken rustdoc intra-doc links (`encoder.rs`, `rate.rs`, `cooptloop_trace.rs`), cleared Clippy 1.98 / Rust 1.100 lints, bounded fuzz harness dimensions/frames/rationals (#13–#17), fixed `fuzz.yml` push branch & removed silent corpus skip, and moved `gate_recon.sh` scratch directory to `$HOME/tmp`.

### Notes
- **Bottom-up partition × QM (#6):** investigated and measured negative across speeds/qualities; bottom-up stays off by default.
- **Deferred 0.x dependency bumps:** `av-scenechange` 0.23+, `av1-grain` 0.4+, `v_frame` 0.5+, `itertools` 0.15, `num-derive` 0.5, `pastey` 0.2, and `rand` 0.10 remain held for owner decision (behavior/MSRV impact).

## [0.1.4] - 2026-04-27

### Fixed
- QM level mapping: extend `qm_level_for_qindex` to libavif's still-image range `[4, 15]` instead of the old all-intra-video range `[4, 10]`. With the old upper bound, level 15 (= identity / no QM applied) was unreachable, so even at near-lossless qindex the encoder applied substantial QM shaping. On ac_quant 1–4 with QM weights around 80 the integer rounding `(quant * weight + 16) >> 5` multiplied the effective quantizer step 2-3× on high-frequency coefficients, collapsing zensim from ~76 at qindex 18 to ~49 at qindex 0 in zenavif's encode sweep, and degrading the entire q≥60 range by 11–22 zensim points. Fix: linear interpolation across `[4, 15]` so qindex 0 maps to level 15 (no QM applied) and shaping ramps in smoothly. After the fix the q→zensim curve is monotonic across all 5 CID22 test images, and QM-on tracks QM-off within ±0.4 zensim from q=70 onward. Fixes imazen/zenrav1e#7.
- AV1 spec 6.8.11 conformance: `set_quantizers` now clears `using_qmatrix` when the frame is coded-lossless (`base_q_idx == 0` and all delta_q == 0) and also when the selected `qm_level` is 15 for every plane (signaling QM with all-identity levels was rejected by rav1d / libaom in degenerate cases). Without this, decoding zenavif quality=100 with QM=on failed primary-frame decode.

## [0.1.3] - 2026-04-17

### Fixed
- Filter intra: forward `use_filter_intra` / `filter_intra_mode` through `rdo_tx_type_decision` so tx_type cost is estimated against the correctly remapped CDF instead of DC_PRED's (3958feb3). See imazen/zenrav1e#5 for the remaining speed 1 quality regression.
- Filter intra: map `FILTER_PAETH_PRED` to `DC_PRED` in `fimode_to_intradir` (matches AV1 spec and dav1d), and add the skip early-return to `write_tx_blocks` that the inter path already had — both fixed CDF/arithmetic-coder desync on 8-bit content (63495d14).
- Filter intra: index the transform type CDF via `fimode_to_intradir[filter_intra_mode]` instead of `y_mode` per AV1 spec 5.11.40, producing bitstreams that libaom accepts (47f1c5d7). Fixes imazen/zenrav1e#4, imazen/zenavif#7.
- Scenechange feature: restore `CpuFeatureLevel::default()` so the default-features build compiles against av-scenechange's multi-variant enum (d29b614c).
- CLI: enable `--quantizer 0` lossless encoding (the library already supported it) and fix binary imports after the package rename from `rav1e` to `zenrav1e` (8ceebf15).

### Added
- Fuzz: 197-entry AV1 encoder fuzz dictionary covering speed presets, quantizer values, bit depths, chroma sampling, color description enums, dimensions, tile config, key-frame intervals, rational time bases, HDR metadata, and boundary values, organised per fuzz target (16a7c346).
- CI: nightly fuzz workflow — 60 s on push, 5 min nightly (09f0d3a2).

### Changed
- Replaced 15 `unimplemented!()` sites in the Y4M decoder, `quantize`, `lrf`, `transform/inverse`, and `me` with `panic!()` / match-on-supported-values so unsupported-but-theoretically-reachable cases produce clear messages instead of generic "not yet implemented" (fe1e3a17).
- Replaced 11 truly unreachable `unimplemented!()` sites in `header`, `frame_header`, `block_unit`, and `rdo` with `unreachable!()` + explanatory comments documenting why the path is impossible in normal encoder usage (c47ccd82).
- Added tooling paths (`.superwork/`, `.claude/`, `.zenbench/`, `copter-report/`, profraw/profdata, fuzz logs, Cargo.toml backups) to `.gitignore` (8355bb9d).
- Bumped indirect `git2` dependency from 0.20.2 to 0.20.4 via dependabot (a498a826).
- Earlier this release cycle: Edition 2024 / MSRV 1.89, `safe_unaligned_simd` minimum 0.2.5, archmage / magetypes 0.9, comprehensive CI (6-platform matrix with ASM on x64, i686, clippy, fmt, MSRV check, Codecov).

## 0.1.0

Initial release. Imazen fork of rav1e, optimized for still and animated AVIF.

### Features over upstream rav1e
- Quantization matrices (~10% BD-rate improvement)
- Filter intra prediction
- Trellis quantization
- Variance adaptive quantization (VAQ)
- `Tune::StillImage` mode
- Lossless encoding mode
- Cooperative cancellation via `enough` crate
- Modernized: Rust 2024 edition, safe_unaligned_simd
