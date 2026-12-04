# rav1e (Imazen Fork) - Claude Code Instructions

## Project Overview

Fork of xiph/rav1e, extending it for still and animated AVIF encoding.
Hard fork — free to make breaking changes for still image quality.

## License

BSD-2-Clause + AOM Patent License (inherited from upstream)

## Build

```bash
# Pure Rust (no asm) — primary development target
cargo check --no-default-features --features threading
cargo test --no-default-features --features threading

# With asm (requires nasm)
cargo check --features threading
```

**Executable gates** (zenavif `docs/ENGINEERING_BASELINE.md` section A): run
`just gate-identity` (A1 off-state byte-exactness, pinned fingerprints in
`tests/gate_identity_pins.tsv`; CI runs the `--ci` subset) and
`just gate-recon` (A5 encoder-recon vs conforming decoders) before AND after
any change touching coding paths. `just gate-sliver64` is the A5 subset CI
runs on every push ("Gate A5"): the 64-dim sliver and 4:1/1:4 inter
partition roundtrips against rav1d-safe in-process AND aomdec, recon
byte-exact. `SLIVER64_DUMP_IVF=<dir>` on that test writes all 28 streams
for an external dav1d/aomdec sweep. `just gate-sliver64-corpus <manifest>`
is the corpus half (local-only: external decoders + a raw-RGB still
corpus) — `examples/sliver64_rd.rs` encodes the corpus in the only
configuration that reaches BLOCK_64X16/16X64 and
`scripts/sliver64_corpus_decode.sh` requires aomdec AND dav1d to decode
every stream byte-identically to the encoder recon. Re-pin with `just gate-identity-pin` only
for intentional byte movement, committing the TSV diff in the same commit.
zenavif's halves (`gate-determinism`/`gate-conformance`/`gate-ladder`) live
in ../zenavif's justfile.

## Key Files for Still Image Work

- `src/quantize/mod.rs` — quantization/dequantization core
- `src/quantize/tables.rs` — Q-index lookup tables
- `src/header.rs` — bitstream writing (QM at :754, delta_q at :760)
- `src/encoder.rs` — FrameInvariants (:603), Tune enum (:108), SB loop (:3482)
- `src/rdo.rs` — rate-distortion optimization, intra mode search (:1394)
- `src/predict.rs` — prediction modes, FilterIntraMode enum (:512)
- `src/api/config/encoder.rs` — EncoderConfig
- `src/api/config/speedsettings.rs` — SpeedSettings
- `src/context/block_unit.rs` — write_use_filter_intra (:760), code_deltas (:230)
- `src/deblock.rs` — deblocking filter
- `src/cdef.rs` — CDEF
- `src/lrf.rs` — loop restoration

## Implementation Progress

### Completed
- [x] Phase 0: Fork from xiph/rav1e, Edition 2024, MSRV 1.85
- [x] Phase 1A: Quantization Matrices (~10% BD-rate) — `enable_qm: bool`
- [x] Phase 1B: Variance Adaptive Quantization (~5-8% BD-rate) — `enable_vaq: bool`, `vaq_strength: f64`
- [x] Phase 1C: Still-Image Tuning (~3-5% BD-rate) — `Tune::StillImage`
- [x] Phase 2: Filter Intra Prediction (~3-5% BD-rate) — 5 recursive filter modes, auto-enabled at speed ≤ 6
- [x] Phase 3: Lossless Mode — `quantizer: 0` for mathematically lossless output

### Not Yet Started
- [ ] Phase 4: SSIMULACRA2 Target-Quality Convergence (ravif layer)
- [ ] Phase 5: Integration (ravif/zenavif/zencodecs)

## Known Bugs

- **rav1d-safe 0.5.7 (registry) index-panics in `safe_simd/looprestoration_arm.rs`
  on conformant streams (aarch64 only).** Surfaced 2026-08-26 by
  `gate_identity`'s decode gate: every `s2/q140` cell on Apple Silicon, all
  images/tunes/arms; `aomdec` and `dav1d` decode the same bytes. Fixed on
  rav1d-safe main (0.6.0-unreleased) — the dev-dep is git-pinned to
  `66f58fa6a64c689998721cc5cdb16a4698e26eec` (2026-08-29; was `91bf0e30`).
  Return to a registry dep at the rav1d-safe 0.6.0 publish. Local repro:
  `GATE_IDENTITY_DUMP=~/tmp/gate-dump cargo run --release --example
  gate_identity -- --ci` with the dev-dep back on `"0.5.7"`.

## Decoder oracle: rav1d-safe is Strict by default

Since the `66f58fa6` pin, `rav1d_safe::Decoder::new()` uses
`Strictness::Strict` (rav1d-safe `2e0f7e8`): the AV1 §6.10.8 `segment_id`
bound and dav1d's `strict_std_compliance` checks are `Error::InvalidData`
instead of concealment. All ten `Decoder::new()` sites here (six round-trip
tests + `examples/gate_identity.rs`) inherit it; none passes `with_settings`.

**A round trip that fails under Strict is an encoder bug this suite was
hiding, not a decoder regression.** rav1d-safe#422 was found exactly that
way, through zenrav1e#35. Reduce it to the smallest failing configuration
and fix the encoder. Do **not** set `Strictness::Lenient`, and do not pin
back — either move silences the oracle.

Reaching the enum from a consumer is awkward at this rev: `Strictness` is not
re-exported from rav1d-safe's crate root (its `lib.rs` `pub use
src::managed::{…}` omits it, and the committed
`docs/public-api/rav1d-safe.txt` shows only `src::managed::Strictness`),
while `Settings` is `#[non_exhaustive]`. So a deliberate Lenient decode has
to be written as `let mut s = rav1d_safe::Settings::default(); s.strictness =
rav1d_safe::src::managed::Strictness::Lenient;` — tracked as
imazen/rav1d-safe#525.

Frame threading is unreachable here, which is why rav1d-safe `59eb17b`
(`flush()` drains before it resets) changed no frame counts: the dev-dep
resolves `default` (`bitdepth_8` + `bitdepth_16`) with no `unchecked`, and
`get_num_threads` has `#[cfg(not(feature = "unchecked"))] let n_fc = 1`. If
that feature is ever enabled, the `if fr.is_none() { fr = dec.flush() }`
recovery in these tests starts taking its branch and the frame-count
assertions in `tests/segmentation_resignal_roundtrip.rs` and
`tests/sliver_64_tx_roundtrip.rs` become live checks on the drain.

There are **ten** decoder `flush()` sites in three shapes, not the nine the
literal string `dec.flush()` finds — eight recovery, one
`raw_frames.extend(dec.flush()…)` in `segmentation_resignal_roundtrip.rs`, and
one `for frame in dec.flush()…` wrapped across
`sliver_64_tx_roundtrip.rs:252`. The two non-recovery sites are the ones a
change to drain semantics can actually move, so count them separately.
Evidence for both claims and the rest of the `66f58fa6` bump:
`benchmarks/strict_decoder_corpus_2026-08-29.md`.

## Known Bugs (Fixed)

### Lossless skip and small sequence frames (2026-09-27)

Quantizer zero did not guarantee exact source pixels for inter skip trials:
weighted distortion could accept a one-code error (reproduced on 17×17 4:4:4,
preset 6, reordered frame 2). Lossless skip now compares visible prediction to
source exactly, including shared chroma and partial edges, before RD admission.
Do not replace this check with weighted-distortion equality or zero lambda.
Sequence dimensions now accept 1..65535, matching the still dimension domain;
backend padding is not exposed as larger signaled dimensions. The regression
`tests/small_video_roundtrip.rs` covers 1,044 configurations / 5,220 presentations
at presets 2/6/10, lossless/lossy, low-latency/reordering, all AV1 depths/layouts.
It passes with and without `scenechange`. Baseline identity pins are unchanged.
See `benchmarks/small_video_2026-09-27.md` for exact gate scope and provenance.

### Sub-8 inter partitions and partial chroma distortion (2026-09-07)

Forced 4x4 mono/444 inter partitions hit contradictory must-split/can-split
guards. Only 422 still needs the shared-chroma restriction. Separately,
420's outside-visible luma owner could lose visible shared chroma from
RDO, and scalar weighted SSE dropped partial 4x4 chunks. Together those
errors let lossless inter coding retain previous-frame edge samples.
`tests/sub8_inter_roundtrip.rs` checks source == encoder reconstruction ==
rav1d-safe over 144 configurations / 288 frames; libaom independently
matches all sources. Each old implementation fails a regression when
restored alone. See `benchmarks/sub8_inter_2026-09-07.md` for gates and
the intentional odd-dimension fingerprint changes.

### Lossless WHT coefficients modified by trellis (2026-09-07)

`quantize::trellis::optimize` must return WHT_WHT coefficients unchanged:
coefficient RDO can alter samples even when the quantizer is zero. The
source-exact regression `tests/lossless_trellis_roundtrip.rs` fails before
the guard and passes 72 configurations / 108 frames after it, spanning
stills and sequences, 8/10/12-bit and mono/420/444. VAQ was not the cause:
its segmentation is already disabled at quantizer zero. See
`benchmarks/lossless_trellis_2026-09-07.md` for validation and scope.


### Inter 4:1 sliver joint-chroma prediction divergence (fixed: see master)
`BLOCK_4X16` / `BLOCK_16X4` inter blocks reconstructed their chroma from a
single motion vector, so the encoder's recon diverged from rav1d-safe,
aomdec AND dav1d (which agree with each other) by up to ~60 levels over
half of the joint chroma block -- 4:2:0 only, chroma planes only, and the
drift then entered the reference frames. Root cause: in 4:2:0 a block one
4-sample unit wide (or tall) shares one chroma block with its left (or
upper) neighbour, and AV1 predicts each half from the corresponding
block's MV (dav1d `is_sub8x8 = bw4 == ss_hor || bh4 == ss_ver`,
`recon_tmpl.c`). `motion_compensate` (`src/encoder.rs`) selected that path
with `bsize < BlockSize::BLOCK_8X8`, and `BlockSize`'s `PartialOrd` is
*partial*: `BLOCK_4X16` / `BLOCK_16X4` compare as neither (4 < 8 on one
axis, 16 > 8 on the other), so both fell through to the single-MV path
that only 4:4:4 may use. Fix: `chroma_shared_with_neighbour` (a dimension
test, not the ordinal `ge_8x8_ordinal`) plus the two missing sub-block
predictions. Found by widening `tests/sliver_64_tx_roundtrip.rs` to four
frames: 27 of 60 4:2:0 cases failed pre-fix (0 of 60 in 4:4:4, 0 of 36
stock-preset configurations, which never reach the sizes); 0 of 120 after.
Isolated by dumping the encoder's pre-LR planes and reproducing its SGR
output bit-exactly with a libaom-derived reference, which showed the
divergence was already in the pre-filter reconstruction, then mapping the
differing chroma columns onto the 4-wide luma pairs. Gates:
`encoder::test::chroma_sharing_matches_dav1d_sub8x8` (all 19 sizes vs the
transcribed dav1d rule) and
`inter_sliver_chroma_pairs_match_decoder` in `tests/sliver_64_tx_roundtrip.rs`
(4 frames, rav1d-safe + aomdec: 3 band layouts x q40/q60 at 256x256, one
4:4:4 case pinning that the pair path stays off there, and 320x240 q100 +
200x136 q200 for the partial superblocks at the frame edge, where the
pre-fix encoder broke BOTH chroma planes). Both gates mutation-verified
against the pre-fix test, the non-square sizes individually. Not reachable from the stock
presets (speed >= 2 caps `non_square_partition_max_threshold` at
BLOCK_8X8), reachable from zenavif/ravif widened thresholds on animated
encodes -- the same reachability as the `has_tr` bug below.

### Inter 4:1 sliver top-right MV candidate desync (fixed: see master)
Inter frames with HORZ_4/VERT_4 partitions (32x8 / 8x32 / 64x16 / 16x64 /
16x4 / 4x16) could emit streams rav1d-safe, dav1d AND aomdec reject
(rav1d-safe InvalidData, dav1d "Invalid argument", aomdec "Corrupted
segment_ids" -- the segment_id read is just where the garbage surfaced).
Root cause: `has_tr` (`src/partition.rs`, the spatial top-right MV
candidate's availability in `setup_mvref_list`) encoded the VERT/HORZ
rectangle rules as `(x & w) == 0` / `(y & h) != 0`, which agree with
libaom's `is_last_vertical_rect = !((mi_col + w) & (h - 1))` /
`is_first_horizontal_rect = !(mi_row & (w - 1))` only for the 2:1 shapes.
For HORZ_4 the 3rd 4:1 sliver kept a top-right candidate no decoder adds
(and for VERT_4 the 2nd 1:4 sliver of a bottom-right-quadrant parent lost
one it has), shifting the mv stack and the NEWMV/REFMV/GLOBALMV contexts,
so the tile desynced at that sliver's inter mode symbol. Located by
aligning the encoder's per-symbol range trace against an instrumented
dav1d (`DEBUG_BLOCK_INFO`): frame 2 of the `Bands::Both` case diverged
exactly at the inter mode of the 32x8 at mi (16, 60), the 3rd HORZ_4
sliver of the 32x32 parent at (16, 48). Not reachable from the stock
presets (speed >= 2 caps `non_square_partition_max_threshold` at
BLOCK_8X8; presets <= 1 are bottom-up), reachable from zenavif/ravif
widened thresholds on animated encodes. Gates:
`partition::tests::has_tr_matches_libaom_for_every_aligned_position` (all
19 sizes x every aligned mi position over 2x2 superblocks vs a transcribed
libaom rule) and `tests/sliver_64_tx_roundtrip.rs` (`Bands::Both` inter,
both tx-split arms; rav1d-safe in-process and aomdec via
`SLIVER64_AOMDEC` -- `just gate-sliver64`, CI "Gate A5"). Both
mutation-verified against the pre-fix tests. Re-verified independently
2026-08-28: restoring both pre-fix rules fails
`has_tr_matches_libaom_for_every_aligned_position` at BLOCK_4X16 mi (5, 4)
and fails the named case (`Cs420, q 100, tx_select false, frames 3,
inter_tx_split true, Bands::Both`) at packet 2 with rav1d-safe
`InvalidData`; with the fix that case passes and all 28 IVFs dumped by
`SLIVER64_DUMP_IVF` decode under aomdec and dav1d 1.5.4.

### TX_64X16/TX_16X64 eob CDF desync (issue #28, fixed: see master)
Coding a BLOCK_64X16/16X64 sliver (HORZ_4/VERT_4 at a 64x64 parent) with
its max rect transform desynced every conforming decoder. `encode_eob`
picked the eob_pt CDF family from the nominal area (`tx_size.area_log2()`:
1024 → the 11-symbol 1024 CDF) while decoders key it on the coded
coefficient count (512 → the 10-symbol 512 CDF; dav1d `min(lw,3)+min(lh,3)`,
libaom `txsize_log2_minus4`). TX_64X64/64X32/32X64 were unaffected only
because their nominal area ≥ 2048 hits the same 1024 arm. Fix:
`ContextWriter::eob_multi_size` keys on `av1_get_coded_tx_size`. The
3fa735dc intra cap, the palette-trial caps, and the 64x64-parent 4-way
partition gate (#34) are removed. Gates: `eob_multi_size_matches_spec_for_
every_tx_size` (all 19 sizes vs the spec table) and
`tests/sliver_64_tx_roundtrip.rs` (encoder recon == rav1d-safe output,
intra LARGEST/SELECT × 4:2:0/4:4:4, inter ± tx split; the intra sliver
streams also verified with aomdec + dav1d). Mutation-verified. Corpus
half of the same gate: `just gate-sliver64-corpus` — 141/141 streams
(47 images × q80/130/205, 73 of them sliver-live) decode under aomdec
3.14.1, dav1d 1.5.4 and rav1d-safe (the `IVF_RAW` leg) byte-identically
to the recon. **RD payoff
measured** (`benchmarks/sliver64_rd_2026-08-28.md`, 47 cells × 9
quantizers vs a build of `e4883037^`): −0.076 % BD-rate(Y) and 1.4 % faster
in a serial A/B — the real transforms are RD-neutral, so this was a correctness fix,
not a compression win. Do not re-litigate it as an RD feature; the 206
rows placing no sliver in either arm are byte-identical, which is the
evidence that the change is confined to that path.

### CDEF dir-search debug_assert on 8-bit-in-u16 (issue #10, fixed: see master)
`encode_decode_hbd` fuzz target crashed at `src/cdef.rs:95:9`
(`assertion failed: p >> coeff_shift <= 255`) in `cdef_find_dir`. Root cause:
**8-bit content stored in `u16`** (`Context<u16>` with `bit_depth == 8`) was
routed to the high-bitdepth (HBD) x86 SIMD kernels. dav1d's HBD inverse
transform (10bpc *and* 12bpc), 16bpc intra predictor, and 16bpc subpel
(`put_8tap`) kernels are only bit-accurate at their native depths (>= 10) —
8-bit always uses the dedicated 8bpc (u8) kernels — so there is no asm path
valid for 8-bit-in-u16. Fed `bitdepth_max=255` they emit out-of-range
reconstructed samples (256 from the itx, 512 from the DC predictor), which the
CDEF direction search then reads. Three x86 dispatches lacked the `bd==8 ->
Rust` guard the rest of the codebase already had (aarch64 predict/itx/mc, x86
`prep_8tap`/`mc_avg`, x86 `quantize`): `transform/inverse.rs` (12bpc was the
catch-all), `predict.rs`, and `mc.rs` `put_8tap`. Fix routes bd==8 to the
correctly-clamped Rust kernels. Diagnosed by confirming both itx variants and
the DC predictor emit OOR for bd=8 and that forcing the Rust path eliminates
it; the dav1d roundtrip then matches. Regression guard:
`src/test_8bit_u16.rs` (encode-only, runs in the default + no-asm CI test
jobs). Crash seed: `fuzz/regression/cdef-range-8bit-in-u16-encode_decode_hbd.bin`.

### QM eob calculation (fixed: 358d4f51)
Deadzone-based eob prediction used global base quantizer, but QM gives each
coefficient position a different effective quantizer. This caused eob overshoot,
leading to segfaults in release builds from incorrect entropy coding.
Fix: recompute eob from actual quantized coefficients when QM is active.

### QM offset scaling (fixed: 734bd79e)
Integer division truncation in offset scaling: `weighted_q * (offset / base_q)`
truncated to 0 (since offset ≈ 42% of base_q), then `.max(1)` made offset = 100%
of weighted_q. This eliminated the quantization deadzone, distorting the
rate-distortion tradeoff. Fix: use u64 proportional scaling.
Before fix: QM caused +20% BD-Rate regression (worse).
After fix: QM provides -5.5% BD-Rate improvement (better).

## Benchmark Results (2026-02-12, 63-image corpus, speed 6)

Per-image BD-Rate vs upstream rav1e (SSIMULACRA2, negative = better):

| Configuration | Mean BD-Rate | Median | Range | Improved |
|---|---|---|---|---|
| **QM only** | -10.1% | -10.0% | [-15.2%, -5.7%] | 67/67 |
| **QM + RdoTx** | -10.3% | -9.6% | [-31.2%, -2.7%] | 63/63 |
| **QM + CDEF + RdoTx** | -10.7% | -9.8% | [-31.6%, -3.5%] | 63/63 |

RdoTx (rdo_tx_decision) adds -5.4% BD-Rate on top of QM alone (58/63 improved)
but at **2.5-3.4x encode time** cost (speed 6: 101→259ms at Q50, 271→927ms at Q95).
CDEF adds -0.3% on top of that (marginal) with additional ~15% encode time.

### Features Tested and Abandoned
- **VAQ (SSIM boost)**: +2.8% mean — consistently worse. Psychovisual tune
  already activates SSIM boost; VAQ with strength < 1.0 reduces masking.
- **StillImage tuning**: ~0% — no effect. ravif disables CDEF at high quality.
- **Variance Boost (SVT-AV1-PSY style)**: Inflates bitrate 8-65% because
  rav1e's RDO allocates more total bits when distortion tolerances vary widely.
- **Separated Segmentation Boost (seg_boost)**: Trades BPP for quality at
  constant ratio. At boost 2.0: -7.6% BPP but -1.40 SS2. Not improving
  compression efficiency — just shifting the operating point.
- **Per-SB delta-q**: Already implemented via segmentation (3-8 segments with
  QP offsets). Additional delta-q mechanism would have same RDO limitation.
- **SGR full complexity**: Zero effect at speed 6. Loop restoration parameters
  don't change with 16 vs 8 SGR parameter sets on small/medium images.
- **LRU on skip (loop restoration on skip blocks)**: Zero effect at speed 6.
- **Complex segmentation**: Shifts operating point (BPP and quality both drop
  ~3%), not an efficiency gain. +35% encode time. Same issue as seg_boost.
- **Bottom-up partition search**: Zero effect at speed 6. Top-down search
  already finds good partitions for still images.
- **Trellis quantization (EOB shrinkage + level round-down)**: CDF-based rate
  model using actual AV1 entropy coder CDFs. Quality-adaptive dampening
  (80/ac_quant) prevents low-Q regression; early exit at ac_quant >= 200.
  Result: ~0.3% BPP savings at Q90-Q95 with no quality loss, but +34%
  encode time. Not worth it — rav1e's adaptive rounding biases are already
  well-tuned, leaving little room for trellis to improve.

Recommended config:
- **Speed priority**: `enable_qm: true` only (-10.1% BD-Rate, ~1x encode time)
- **Quality priority**: `enable_qm: true` + force `rdo_tx_decision: true`
  (-10.3% BD-Rate, ~3x encode time)
- Everything else default/off.


## Known bugs: trace example range signaling (fixed 2026-11-13)

`cooptloop_trace_dump` converts PPM with full-range BT.601 and synthesizes
full-range code values, but inherited limited-range signaling. The example now
sets PixelRange::Full. `just trace-range-check <fresh-dir>` checks a real 16x16
black/white PPM encode through ffprobe and a full independent ffmpeg decode.
The failing-first control reports `tv`; the repaired output reports `pc`.
The decision trace is byte-identical for this witness. This fixes the example's
color interpretation, not native encoder RD policy. Old PPM-generated IVF
outputs retain their original range flag and need correct interpretation before
reuse in perceptual scoring; existing records are preserved.


The reconstruction gate now honors CARGO_TARGET_DIR and requires a fresh WORK
path. It preserves every cell's IVF, encoder reconstruction, independent raw
decodes and logs. It no longer overwrites prior cells or deletes WORK on exit.
The unchanged 54-cell grid passes with both strict rav1d-safe and aomdec after
this harness repair. Existing numerical and identity expectations are unchanged.

Validation 2026-11-13: before and after the equivalent intraBC predicate rewrite, identity CI matched all 18 pinned cells and passed 80 arms; reconstruction passed all 54 cells with rav1d-safe and aomdec. Rust 1.100 all-target workspace clippy passed. Artifacts retained outside the repository.
