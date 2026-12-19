# <img src="https://raw.githubusercontent.com/imazen/zenrav1e/master/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> zenrav1e

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/zenrav1e/ci.yml?branch=master&style=flat-square&label=CI)](https://github.com/imazen/zenrav1e/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/zenrav1e?style=flat-square)](https://crates.io/crates/zenrav1e)
[![docs.rs](https://img.shields.io/docsrs/zenrav1e/latest?style=flat-square)](https://docs.rs/zenrav1e/latest/zenrav1e/)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-52525b?style=flat-square)](https://github.com/imazen/zenrav1e/blob/master/Cargo.toml)
[![crates.io downloads](https://img.shields.io/crates/d/zenrav1e?style=flat-square)](https://crates.io/crates/zenrav1e)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/zenrav1e-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/zenrav1e-light.svg">
    <img alt="Imazen Support zenrav1e spec plate" src="https://www.imazen.io/badges/zenrav1e.svg">
  </picture>
</a>

zenrav1e is an AV1 encoder tuned for still and animated AVIF images — an Imazen
fork of [rav1e](https://github.com/xiph/rav1e) that adds frequency-dependent
quantization matrices (~10% BD-rate), recursive filter-intra prediction,
`Tune::Ssimulacra2`, screen-content palette & intraBC modes, opt-in trellis
RDOQ, and a mathematically-lossless mode, all additive on top of the
battle-tested upstream encoder. The library default is **100% safe, pure Rust**
(`#![forbid(unsafe_code)]`, toolchain-free — no NASM/C needed); optional
x86_64 and aarch64 SIMD assembly is one feature flag away. Rust 2024 edition
(MSRV 1.89), dual-licensed AGPL-3.0 / commercial.

## Quick start

zenrav1e is a library that emits a raw AV1 bitstream. If you just want to write
AVIF image files, reach for [ravif](https://lib.rs/crates/ravif) or
[zenavif](https://github.com/imazen/zenavif) — they wrap zenrav1e with a
higher-level API that does the RGB→YCbCr conversion and AVIF/HEIF muxing for
you. Use the raw API below only when you need direct control over the encoder.

```toml
[dependencies]
# Safe, pure-Rust default (#![forbid(unsafe_code)], no NASM/C toolchain).
# Default feature is `threading`.
zenrav1e = "0.2.1"

# With SIMD assembly kernels (NASM 2.15+ on x86_64, C assembler on aarch64):
# zenrav1e = { version = "0.2.1", features = ["asm"] }
```

> **Input is planar YCbCr, not RGB.** rav1e (like AV1 itself) encodes
> Y′CbCr planes — there is no RGB entry point. If you fill the planes with
> interleaved RGB bytes the encode *succeeds* but the colors come out wrong,
> because the encoder reads plane 0 as luma and planes 1/2 as chroma. Convert
> to YCbCr (e.g. BT.601/709) and lay the samples out one plane at a time. The
> defaults below are 8-bit (`Context<u8>`) 4:2:0 (`ChromaSampling::Cs420`), so
> the U and V planes are half-resolution in each dimension. For 10/12-bit use
> `Context<u16>` and pass a `source_bytewidth` of `2` to `copy_from_raw_u8`.

```rust
use zenrav1e::prelude::*;

// `y`, `u`, `v`: tightly packed planar YCbCr 4:2:0, 8-bit (U/V half-size).
fn encode_still(
    y: &[u8], u: &[u8], v: &[u8],
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut enc = EncoderConfig::default();
    enc.width = 640;
    enc.height = 480;
    enc.still_picture = true;                      // single-frame AVIF still
    enc.chroma_sampling = ChromaSampling::Cs420;   // YCbCr 4:2:0 (the default)
    enc.bit_depth = 8;                             // 8-bit (the default)
    enc.quantizer = 80;                            // see the quantizer note below
    enc.speed_settings = SpeedSettings::from_preset(6);
    enc.enable_qm = true;                          // quantization matrices (~10% BD-rate)

    let width = enc.width;
    let cfg = Config::new().with_encoder_config(enc);
    let mut ctx: Context<u8> = cfg.new_context()?;

    // Allocate a frame sized to the config and copy each YCbCr plane in.
    // `copy_from_raw_u8(src, src_stride_in_bytes, src_bytewidth)`:
    //   - src_bytewidth = 1 for `Context<u8>`, 2 for `Context<u16>` (10/12-bit)
    //   - src_stride is the row stride of *your* buffer; the call handles the
    //     frame's internal (padded) stride. Here each plane is tightly packed,
    //     so the stride is just that plane's width.
    let mut frame = ctx.new_frame();
    let planes = [y, u, v];
    for (plane, src) in frame.planes.iter_mut().zip(planes) {
        // Chroma planes are subsampled by `xdec`/`ydec` for 4:2:0, so derive
        // each plane's row width from its own decimation factor.
        let plane_width = (width + (1 << plane.cfg.xdec) - 1) >> plane.cfg.xdec;
        plane.copy_from_raw_u8(src, plane_width, 1);
    }

    ctx.send_frame(frame)?;
    ctx.flush(); // signal end-of-stream so the still gets emitted

    // Drain packets. For a still picture this yields exactly one packet.
    let mut bitstream = Vec::new();
    loop {
        match ctx.receive_packet() {
            Ok(packet) => bitstream.extend_from_slice(&packet.data),
            Err(EncoderStatus::Encoded) => {}          // frame consumed, no packet yet
            Err(EncoderStatus::LimitReached) => break, // all frames emitted
            Err(EncoderStatus::NeedMoreData) => break, // nothing left after flush
            Err(e) => return Err(e.into()),
        }
    }

    // `bitstream` is a raw AV1 bitstream (OBUs / temporal units) — NOT a `.avif`
    // file. To get a playable image, mux it into an AVIF/HEIF container with
    // `zenavif`, `ravif`, or `zenavif-serialize`. (Those crates also do the
    // RGB→YCbCr conversion, so prefer them unless you need this level of control.)
    Ok(bitstream)
}
```

### Quantizer scale

`EncoderConfig::quantizer` is the AV1 base **q-index**, a `usize` in `0..=255`
(default `100`). **Lower means higher quality and larger output; higher means
smaller and lower quality** — the opposite direction from a "quality %" dial.
`quantizer = 0` is the special mathematically-lossless mode (see the lossless
feature below); `255` is the most aggressive. For perceptual quality targeting,
the `ravif`/`zenavif` layers map a friendlier quality scale onto this q-index.

### Cooperative cancellation & progress

The `stop` feature (`features = ["stop"]`) lets a watchdog or request-deadline
thread abort an in-progress encode and optionally observe cumulative encode
progress.

- **Cancellation only (`enough::Stop`):** Pass any [`enough::Stop`][enough] token
  to `Context::set_stop`; it is checked inside the partition walk and at every
  superblock. The simplest constructible token is `almost_enough::Stopper`
  (`cargo add almost-enough`) — `#[derive(Clone)]`, and all clones share one
  cancellation flag:

```rust
use std::sync::Arc;
use zenrav1e::prelude::*;

// Continuing from the example above, with the `stop` feature enabled:
let mut ctx: Context<u8> = cfg.new_context().unwrap();

// Hand the encoder a clone; keep `stopper` to trigger cancellation elsewhere.
let stopper = almost_enough::Stopper::new();
ctx.set_stop(Arc::new(stopper.clone()));

// From a deadline/watchdog thread (or on client disconnect):
stopper.cancel();
// `receive_packet()` then returns `Err(EncoderStatus::Cancelled)`.

// To clear cancellation again, restore the no-op token:
ctx.set_stop(Arc::new(zenrav1e::Unstoppable));
```

- **Cancellation + progress (`how-far`):** Pass an owned [`how_far::SharedPulse`][how-far]
  to `Context::set_pulse`, or share a borrowed `&dyn how_far::Pulse` with
  `Context::share_pulse` (returns `Result<(), PlanError>`, returning
  `Err(PlanError::NotShareable)` for borrowed/scoped pulses that cannot be
  upgraded to `SharedPulse` — use `set_pulse` with an owned `SharedPulse`
  instead). Completed superblocks and frame-packaging steps advance the pulse
  cumulatively across frames, and `set_pulse` / `share_pulse` replace any
  control installed by `set_stop` (and vice versa). Call
  `ctx.set_pulse(zenrav1e::SharedPulse::default())` to clear.

`zenrav1e` re-exports `Stop`, `StopReason`, and `Unstoppable` from
[`enough`][enough] and `PlanError`, `Pulse`, and `SharedPulse` from
[`how-far`][how-far] so you can name them without direct dependencies; concrete
implementations live in `almost-enough` and `how-far-along`.

## Fork of rav1e & 0.2 migration notes

Upstream video encoding capabilities (intra, inter, switch frames, two-pass
rate control) are preserved, with the following breaking changes in `0.2.x`
relative to upstream `rav1e` and `0.1.x`:

- **Struct additions (`FrameParameters`, `EncoderConfig`, `*SpeedSettings`):**
  `FrameParameters::frame_hints` and new fields on `EncoderConfig` break
  exhaustive struct literals — construct `FrameParameters` / `EncoderConfig`
  with `..Default::default()` (or pass `frame_hints: None`), and construct
  `*SpeedSettings` via `SpeedSettings::from_preset(n)` /
  `SpeedSettings::default()`.
- **Pure-Rust default features:** `default` is now `["threading"]`; `asm`,
  `scenechange`, and `signal_support` moved to opt-in features (and `binaries`).
- **Rate-control error tracing:** `RateControlConfig::from_summary_slice`
  returns `Result<_, whereat::At<RateControlError>>` (inspect `.error()` or
  propagate with `?`).

### Still-image encoding features

- **Quantization matrices** (`enable_qm`) — frequency-dependent quantization
  weights; ~10% BD-rate improvement on photographic stills. Off by default,
  recommended on.
- **Filter-intra prediction** — 5 recursive filter modes, auto-enabled at
  speed ≤ 6.
- **`Tune::Ssimulacra2` & `Tune::StillImage`** — still-image tuning presets.
  `Tune::Ssimulacra2` combines SSIMULACRA2 QM curves, chroma delta-q, QM-weighted
  RD distortion, per-superblock Variance Boost `delta_q`, and a loop-filter
  sharpness schedule.
- **Screen-content tools** — luma + joint chroma (UV) AV1 palette search
  (`SpeedSettings.prediction.palette`: `PaletteMode::{Off, Auto, Always}`) and
  intra block copy (`intrabc` + hash-based exact-match search `intrabc_hash`).
- **Lossless mode** — mathematically lossless encoding via `quantizer = 0`.
- **Trellis RDOQ** (`enable_trellis`, opt-in) — multi-level Viterbi coefficient
  optimization; −0.94% mean BD-rate(Y) on a 38-image photo corpus
  (regression-free across photo classes) at ~+72% encode time. Off by default
  because it mainly helps photographic content.
- **External per-superblock hints** (`FrameParameters::frame_hints`, `FrameHints::sb_q_scale`) —
  inject per-SB AC quantizer scales for two-pass perceptual guidance.
- **Variance-adaptive quantization** (`enable_vaq`, `vaq_strength`) and
  **segment boost** (`seg_boost`) — experimental knobs, off by default (see the
  benchmarks for why they didn't make the default config).
- **Cooperative cancellation & progress** — `enough::Stop` (`set_stop`) and
  `how_far::Pulse` (`set_pulse`, `share_pulse`) behind the `stop` feature.

### Modernization

- Rust 2024 edition (MSRV 1.89).
- **`#![forbid(unsafe_code)]` in the pure-Rust default build.** All core
  encoder, tiling, context, prediction, transform, quantization, RDO, CDEF, and
  LRF paths are 100% safe Rust unless `asm`, `capi`, `binaries`, `decode_test`,
  or `decode_test_dav1d` is enabled.
- **Pure-Rust, toolchain-free default.** The default feature set is `threading`
  only (`maybe-rayon`); `asm` (x86_64 NASM + aarch64 GAS SIMD), `scenechange`,
  and `signal_support` moved to the `binaries` feature, so library consumers need
  no C/NASM toolchain by default.
- **WASM-ready** — optional `wasm` feature (`wasm-bindgen`), safe pure-Rust
  core, and `Mutex<u64>` fallback when 64-bit atomics are unavailable.
- `safe_unaligned_simd` for safe SIMD load/store in entropy coding (under `asm`).

## Building

```bash
# Safe pure Rust (no asm) — the default; primary development target
cargo check
cargo test

# With x86_64 / aarch64 asm SIMD kernels (NASM 2.15+ on x86_64, C compiler on aarch64)
cargo check --features asm
```

Requires Rust 1.89+. On x86_64, the `asm` feature needs [NASM](https://nasm.us/)
2.15+; on aarch64, it uses the system C assembler (excluding MSVC ARM64).

<!-- crates.io:skip-start -->
## Benchmarks

BD-rate is measured against upstream rav1e with SSIMULACRA2 (negative = better
compression at equal quality). Headline measured results:

| Configuration | BD-rate vs upstream | Encode time | Corpus |
|---|--:|--:|---|
| `enable_qm` (default-recommended) | **−10.1%** mean | ~1× | 63 images, speed 6 |
| `enable_qm` + forced `rdo_tx_decision` | −10.3% mean | ~3× | 63 images, speed 6 |
| `enable_trellis` (opt-in) | −0.94% mean (Y) | ~+72% | 38 photos, speed 4 |

Quantization matrices are the big, cheap win and the recommended default-on
feature. Trellis RDOQ is opt-in because it mainly helps photographic content (it
can mildly regress born-digital figures and line-art). Several other knobs
(VAQ, `Tune::StillImage`, variance boost, segment boost, bottom-up partition
search) were measured and **left off** because they shift the operating point
or regress without improving compression efficiency.

Full methodology, per-image data, and the negative results are in
[`benchmarks/`](https://github.com/imazen/zenrav1e/tree/master/benchmarks)
(see [`benchmarks/README.md`](https://github.com/imazen/zenrav1e/blob/master/benchmarks/README.md)).
Kernel-level microbenchmarks live in [`benches/`](https://github.com/imazen/zenrav1e/tree/master/benches)
(`cargo bench --features bench`).
<!-- crates.io:skip-end -->

## License & Support
Dual-licensed: [AGPL-3.0](https://github.com/imazen/zenrav1e/blob/master/LICENSE-AGPL3)
or [commercial](https://github.com/imazen/zenrav1e/blob/master/LICENSE-COMMERCIAL).

I've maintained and developed open-source image server software — and the 40+
library ecosystem it depends on — full-time since 2011. Fifteen years of
continual maintenance, backwards compatibility, support, and the (very rare)
security patch. That kind of stability requires sustainable funding, and
dual-licensing is how we make it work without venture capital or rug-pulls.
Support sustainable and secure software; swap patch tuesday for patch leap-year.

[Our open-source products](https://www.imazen.io/open-source)

**Your options:**

- **Startup license** — $1 if your company has under $1M revenue and fewer
  than 5 employees. [Get a key →](https://www.imazen.io/pricing)
- **Commercial subscription** — Governed by the Imazen Site-wide Subscription
  License v1.1 or later. Apache 2.0-like terms, no source-sharing requirement.
  Sliding scale by company size.
  [Pricing & 60-day free trial →](https://www.imazen.io/pricing)
- **AGPL v3** — Free and open. Share your source if you distribute.

See [LICENSE-COMMERCIAL](https://github.com/imazen/zenrav1e/blob/master/LICENSE-COMMERCIAL) for details.

Upstream code from [xiph/rav1e](https://github.com/xiph/rav1e) is licensed under
BSD-2-Clause, with the Alliance for Open Media Patent License 1.0 (see
[PATENTS](https://github.com/imazen/zenrav1e/blob/master/PATENTS)). Our additions
and improvements are dual-licensed (AGPL-3.0 or commercial) as above.

The private film-grain module incorporates av1-grain 0.2.5. Its original
BSD-2-Clause notice is included in [src/film_grain/LICENSE](https://github.com/imazen/zenrav1e/blob/master/src/film_grain/LICENSE).

### Upstream contribution

We are willing to release our improvements under the original BSD-2-Clause
license if upstream takes over maintenance of those improvements. We'd rather
contribute back than maintain a parallel codebase. Open an issue or reach out.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | **zenrav1e** · [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
