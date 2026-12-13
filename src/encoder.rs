// Copyright (c) 2018-2023, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use std::collections::VecDeque;
use std::io::Write;
use std::mem::MaybeUninit;
use std::sync::Arc;
#[cfg(feature = "stop")]
use std::sync::Mutex;
use std::{fmt, io, mem};

use arg_enum_proc_macro::ArgEnum;
use arrayvec::*;
use bitstream_io::{BigEndian, BitWrite, BitWriter};
use rayon::iter::*;

use crate::activity::*;
use crate::api::*;
use crate::cdef::*;
use crate::context::*;
use crate::deblock::*;
use crate::ec::*;
use crate::frame::*;
use crate::header::*;
use crate::lrf::*;
use crate::mc::{FilterMode, MotionVector};
use crate::me::*;
use crate::palette::{PaletteData, PaletteUvData};
use crate::partition::PartitionType::*;
use crate::partition::RefType::*;
use crate::partition::*;
use crate::predict::{
  AngleDelta, FilterIntraMode, IntraEdgeFilterParameters, IntraParam,
  PredictionMode, luma_ac, rust::pred_filter_intra,
};
use crate::quantize::*;
use crate::rate::{
  FRAME_SUBTYPE_I, FRAME_SUBTYPE_P, QSCALE, QuantizerParameters,
};
use crate::rdo::*;
use crate::segmentation::*;
use crate::serialize::{Deserialize, Serialize};
use crate::stats::EncoderStats;
use crate::tiling::*;
use crate::transform::*;
use crate::util::*;
use crate::wasm_bindgen::*;

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CDEFSearchMethod {
  PickFromQ,
  FastSearch,
  FullSearch,
}

#[inline(always)]
fn poly2(q: f32, a: f32, b: f32, c: f32, max: i32) -> i32 {
  clamp((q * q).mul_add(a, q.mul_add(b, c)).round() as i32, 0, max)
}

pub static TEMPORAL_DELIMITER: [u8; 2] = [0x12, 0x00];

const MAX_NUM_TEMPORAL_LAYERS: usize = 8;
const MAX_NUM_SPATIAL_LAYERS: usize = 4;
const MAX_NUM_OPERATING_POINTS: usize =
  MAX_NUM_TEMPORAL_LAYERS * MAX_NUM_SPATIAL_LAYERS;

/// Size of blocks for the importance computation, in pixels.
pub const IMPORTANCE_BLOCK_SIZE: usize =
  1 << (IMPORTANCE_BLOCK_TO_BLOCK_SHIFT + BLOCK_TO_PLANE_SHIFT);

#[derive(Debug, Clone)]
pub struct ReferenceFrame<T: Pixel> {
  pub order_hint: u32,
  pub width: u32,
  pub height: u32,
  pub render_width: u32,
  pub render_height: u32,
  pub frame: Arc<Frame<T>>,
  pub input_hres: Arc<Plane<T>>,
  pub input_qres: Arc<Plane<T>>,
  pub cdfs: Box<CDFContext>,
  pub frame_me_stats: RefMEStats,
  pub output_frameno: u64,
  pub segmentation: SegmentationState,
}

#[derive(Debug, Clone, Default)]
pub struct ReferenceFramesSet<T: Pixel> {
  pub frames: [Option<Arc<ReferenceFrame<T>>>; REF_FRAMES],
  pub deblock: [DeblockState; REF_FRAMES],
}

impl<T: Pixel> ReferenceFramesSet<T> {
  pub fn new() -> Self {
    Self { frames: Default::default(), deblock: Default::default() }
  }
}

#[wasm_bindgen]
#[derive(
  ArgEnum, Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default,
)]
#[repr(C)]
pub enum Tune {
  Psnr,
  #[default]
  Psychovisual,
  /// Optimized for still image quality.
  /// Uses perceptual distortion metric with activity masking (like Psychovisual),
  /// plus reduced CDEF/deblock strength to preserve detail in stills.
  StillImage,
  /// Optimized for SSIMULACRA2 scores on still images, modeled on libaom's
  /// `--tune=ssimulacra2` (aomenc 3.14.1, rev 632172a4). Uses the perceptual
  /// distortion metric with activity masking (like Psychovisual), plus the
  /// mechanisms that measured as wins on top of it: aom-style chroma
  /// delta-q by subsampling, the SSIMULACRA2-tuned quantization-matrix
  /// level curves (QM is always on for this tune), the Variance Boost
  /// per-superblock delta-q (flat superblocks get a finer quantizer through
  /// real delta_q syntax; replaces segmentation's variance allocation for
  /// keyframes under this tune), the QM-weighted RD distortion ratio
  /// (luma RDO error scaled by the per-block QM-weighted/unweighted
  /// tx-error ratio), and the {7,5,3}@{80,160} loop-filter sharpness
  /// schedule (frame-header deblock sharpness, backed off by base_q_idx).
  ///
  /// Every ported libaom mechanism was A/B-measured with ssim2 AND
  /// butteraugli (metric-gaming guard); aom's all-intra rdmult weight and
  /// sharpness-7 trellis measured as regressions on top of zenrav1e's
  /// Daala-lineage rate control / activity masking and are deliberately not
  /// part of this tune. Variance Boost routed through the segmentation
  /// channel also regressed (double-boosting flats against the
  /// activity-masked segmentation); the shipped form codes real per-SB
  /// delta_q with segmentation disabled instead (measured 2026-07-02,
  /// zenavif docs/TUNE_SSIMULACRA2_PLAN.md).
  Ssimulacra2,
}

const FRAME_ID_LENGTH: u32 = 15;
const DELTA_FRAME_ID_LENGTH: u32 = 14;

/// Size-conditional strength for the `Tune::Ssimulacra2` QM-dist ratio:
/// full strength at >= 1024 long edge, log2-linear ramp down to 0.5 at
/// <= 256 long edge — `m = clamp((log2(maxdim) - 8) / 2, 0.5, 1.0)`.
///
/// The 2026-07-03 size-decay isolation A/B (zenavif wedge #3 program;
/// zenavif `benchmarks/hyperparam_size_decay_ab_2026-07-03.tsv`) measured
/// the ratio's leave-one-out contribution decaying from −3.48% median ssim2
/// BD-rate at the 1024 rendition class to −0.96% at 256 (decaying on 8/12
/// photo-like origins, its high-quality band flipping positive at <= 512,
/// butteraugli-adverse at 256) — the only Tune::Ssimulacra2 mechanism the
/// pre-registered rule convicted for the small-rendition advantage decay
/// (the QM level curves, chroma delta-q, variance boost, and LF sharpness
/// all keep or grow their wins at small sizes). Strength trials measured an
/// inverted-U response: HALF strength beats full at both small sizes (train
/// medians +0.87% @512 / +1.03% @256 ssim2 BD vs full, 9-11/12 origins
/// better, butteraugli agreeing at +1.2..+3.3%), while removing the ratio
/// outright loses (−0.96% @256). Long edge — not pixel area — is the basis
/// so non-square 1024-class renditions (e.g. 1024x576) keep m = 1.0:
/// byte-identity with the pre-ramp encoder at the scale every tune constant
/// was fit at.
fn ss2_qmdist_ratio_strength(maxdim: usize) -> f64 {
  (((maxdim.max(1) as f64).log2() - 8.0) / 2.0).clamp(0.5, 1.0)
}

/// Select QM level from quantizer index for still images.
/// Lower qindex (higher quality) → higher QM level (flatter matrix; level
/// 15 = identity / no QM applied).
/// Higher qindex (lower quality) → lower QM level (steeper weighting).
///
/// Range matches libavif/libaom for still images: `[4, 15]`. Crucially,
/// the upper bound is 15 (not 10 as the old all-intra-video heuristic),
/// so at near-lossless qindex the encoder bypasses QM entirely. With the
/// previous `[4, 10]` range, at qindex 0 the unweighted ac_quant is ~1-4
/// while QM weights for high-frequency coefficients are ~70-100, so
/// `(quant * weight + 16) >> 5` rounds the effective quantizer step up
/// 2-3×, severely distorting near-lossless output (zensim collapsed from
/// ~76 at qindex 18 to ~49 at qindex 0 in zenavif's encode sweep).
fn qm_level_for_qindex(qindex: u8) -> u8 {
  const QM_MIN: u8 = 4;
  const QM_MAX: u8 = 15;
  // Linear interpolation: qindex 0 → QM_MAX, qindex 255 → QM_MIN.
  // Round to nearest to keep level transitions roughly evenly spaced.
  let span = (QM_MAX - QM_MIN) as u32;
  let level = QM_MAX as u32 - (span * qindex as u32 + 127) / 255;
  level.min(QM_MAX as u32) as u8
}

/// Luma QM level curve for `Tune::Ssimulacra2`, a port of libaom's
/// `aom_get_qmlevel_luma_ssimulacra2` (quant_common.h at rev 632172a4) with
/// its default `[qm_min, qm_max] = [2, 10]` clamp baked in. Piecewise
/// decreasing in qindex; empirically derived upstream by convex-hulling
/// SSIMULACRA2 scores over QP/QM tuples on Daala subset1.
///
/// qindex 0 maps to 15 (identity) as a near-lossless guard: at qindex 0 the
/// unweighted quantizer step is 1-4 and *any* non-flat QM inflates the
/// effective step size multiplicatively (see `qm_level_for_qindex` above) —
/// in practice qindex 0 takes the dedicated lossless path where QM signaling
/// is forbidden anyway (AV1 spec 6.8.11).
fn qm_level_for_qindex_luma_ssimulacra2(qindex: u8) -> u8 {
  match qindex {
    0 => 15,
    1..=40 => 10,
    41..=60 => 9,
    61..=90 => 8,
    91..=120 => 7,
    121..=130 => 6,
    131..=140 => 5,
    141..=160 => 4,
    161..=200 => 3,
    _ => 2,
  }
}

/// Chroma QM level curve for 4:4:4 subsampling under `Tune::Ssimulacra2`,
/// a port of libaom's `aom_get_qmlevel_444_chroma` (quant_common.h at rev
/// 632172a4) with the `[2, 10]` clamp baked in. The input is the *chroma*
/// qindex (base + chroma AC delta-q), matching libaom's call site
/// (av1_quantize.c `av1_set_quantizer`). qindex 0 → identity, as above.
fn qm_level_for_qindex_444_chroma_ssimulacra2(qindex: u8) -> u8 {
  match qindex {
    0 => 15,
    1..=12 => 10,
    13..=24 => 9,
    25..=32 => 8,
    33..=36 => 7,
    37..=44 => 6,
    45..=48 => 5,
    49..=56 => 4,
    57..=88 => 3,
    _ => 2,
  }
}

/// All-intra QM level curve, a port of libaom's `aom_get_qmlevel_allintra`
/// (quant_common.h at rev 632172a4) with the `[2, 10]` clamp baked in. Used
/// for chroma planes of non-4:4:4 subsampling under `Tune::Ssimulacra2`,
/// again fed the chroma qindex. qindex 0 → identity, as above.
fn qm_level_for_qindex_allintra(qindex: u8) -> u8 {
  match qindex {
    0 => 15,
    1..=40 => 10,
    41..=100 => 9,
    101..=160 => 8,
    161..=200 => 7,
    201..=220 => 6,
    221..=240 => 5,
    _ => 4,
  }
}

#[cfg(test)]
mod qmdist_strength_tests {
  use super::ss2_qmdist_ratio_strength;

  #[test]
  fn full_strength_at_1024_long_edge_and_above() {
    // Byte-identity anchor: every rendition class the tune was fit at
    // (long edge >= 1024) must stay at exactly 1.0 — including non-square
    // 1024-class frames (the long-edge basis exists for this).
    assert_eq!(ss2_qmdist_ratio_strength(1024), 1.0);
    assert_eq!(ss2_qmdist_ratio_strength(1920), 1.0);
    assert_eq!(ss2_qmdist_ratio_strength(4096), 1.0);
  }

  #[test]
  fn half_strength_at_512_and_floor_below_256() {
    // log2(512) = 9 exactly -> (9 - 8) / 2 = 0.5 exactly.
    assert_eq!(ss2_qmdist_ratio_strength(512), 0.5);
    // 256 and below clamp to the fitted floor 0.5.
    assert_eq!(ss2_qmdist_ratio_strength(256), 0.5);
    assert_eq!(ss2_qmdist_ratio_strength(64), 0.5);
    assert_eq!(ss2_qmdist_ratio_strength(1), 0.5);
    assert_eq!(ss2_qmdist_ratio_strength(0), 0.5);
  }

  #[test]
  fn monotone_between_512_and_1024() {
    let mut prev = ss2_qmdist_ratio_strength(512);
    for d in (512..=1024).step_by(32) {
      let m = ss2_qmdist_ratio_strength(d);
      assert!(m >= prev, "strength must be non-decreasing in long edge");
      assert!((0.5..=1.0).contains(&m));
      prev = m;
    }
    // A 724-long-edge frame (between the knees) sits strictly inside.
    let mid = ss2_qmdist_ratio_strength(724);
    assert!(mid > 0.5 && mid < 1.0, "mid ramp value: {mid}");
  }
}

#[cfg(test)]
mod qm_level_tests {
  use super::qm_level_for_qindex;

  #[test]
  fn lossless_returns_identity() {
    // qindex 0 must map to level 15 (identity) so QM is bypassed at
    // near-lossless quality. Anything else reintroduces the cliff.
    assert_eq!(qm_level_for_qindex(0), 15);
  }

  #[test]
  fn highest_qindex_returns_min() {
    assert_eq!(qm_level_for_qindex(255), 4);
  }

  #[test]
  fn monotone_non_increasing_in_qindex() {
    let mut prev = qm_level_for_qindex(0);
    for qi in 1u8..=255 {
      let cur = qm_level_for_qindex(qi);
      assert!(
        cur <= prev,
        "qm_level must be non-increasing in qindex: qi={qi} cur={cur} prev={prev}"
      );
      prev = cur;
    }
  }
}

#[cfg(test)]
mod ss2_tune_tests {
  use super::*;

  // Breakpoint tables transcribed from libaom quant_common.h at rev 632172a4
  // (aom_get_qmlevel_luma_ssimulacra2 / _444_chroma / _allintra with the
  // default [2,10] clamp). qindex 0 is the fork's identity guard.
  #[test]
  fn luma_ss2_curve_matches_libaom_breakpoints() {
    let expect = [
      (0u8, 15u8),
      (1, 10),
      (40, 10),
      (41, 9),
      (60, 9),
      (61, 8),
      (90, 8),
      (91, 7),
      (120, 7),
      (121, 6),
      (130, 6),
      (131, 5),
      (140, 5),
      (141, 4),
      (160, 4),
      (161, 3),
      (200, 3),
      (201, 2),
      (255, 2),
    ];
    for (qi, level) in expect {
      assert_eq!(qm_level_for_qindex_luma_ssimulacra2(qi), level, "qi={qi}");
    }
  }

  #[test]
  fn chroma_444_ss2_curve_matches_libaom_breakpoints() {
    let expect = [
      (0u8, 15u8),
      (1, 10),
      (12, 10),
      (13, 9),
      (24, 9),
      (25, 8),
      (32, 8),
      (33, 7),
      (36, 7),
      (37, 6),
      (44, 6),
      (45, 5),
      (48, 5),
      (49, 4),
      (56, 4),
      (57, 3),
      (88, 3),
      (89, 2),
      (255, 2),
    ];
    for (qi, level) in expect {
      assert_eq!(
        qm_level_for_qindex_444_chroma_ssimulacra2(qi),
        level,
        "qi={qi}"
      );
    }
  }

  #[test]
  fn allintra_curve_matches_libaom_breakpoints() {
    let expect = [
      (0u8, 15u8),
      (1, 10),
      (40, 10),
      (41, 9),
      (100, 9),
      (101, 8),
      (160, 8),
      (161, 7),
      (200, 7),
      (201, 6),
      (220, 6),
      (221, 5),
      (240, 5),
      (241, 4),
      (255, 4),
    ];
    for (qi, level) in expect {
      assert_eq!(qm_level_for_qindex_allintra(qi), level, "qi={qi}");
    }
  }

  #[test]
  fn ss2_curves_monotone_non_increasing_past_lossless_guard() {
    for f in [
      qm_level_for_qindex_luma_ssimulacra2 as fn(u8) -> u8,
      qm_level_for_qindex_444_chroma_ssimulacra2,
      qm_level_for_qindex_allintra,
    ] {
      let mut prev = f(1);
      for qi in 2u8..=255 {
        let cur = f(qi);
        assert!(cur <= prev, "qi={qi} cur={cur} prev={prev}");
        prev = cur;
      }
    }
  }
}

#[derive(Copy, Clone, Debug)]
pub struct Sequence {
  /// OBU Sequence header of AV1
  pub profile: u8,
  pub num_bits_width: u32,
  pub num_bits_height: u32,
  pub bit_depth: usize,
  pub chroma_sampling: ChromaSampling,
  pub chroma_sample_position: ChromaSamplePosition,
  pub pixel_range: PixelRange,
  pub color_description: Option<ColorDescription>,
  pub mastering_display: Option<MasteringDisplay>,
  pub content_light: Option<ContentLight>,
  pub max_frame_width: u32,
  pub max_frame_height: u32,
  pub frame_id_numbers_present_flag: bool,
  pub frame_id_length: u32,
  pub delta_frame_id_length: u32,
  pub use_128x128_superblock: bool,
  pub order_hint_bits_minus_1: u32,
  /// 0 - force off
  /// 1 - force on
  /// 2 - adaptive
  pub force_screen_content_tools: u32,
  /// 0 - Not to force. MV can be in 1/4 or 1/8
  /// 1 - force to integer
  /// 2 - adaptive
  pub force_integer_mv: u32,
  /// Video is a single frame still picture
  pub still_picture: bool,
  /// Use reduced header for still picture
  pub reduced_still_picture_hdr: bool,
  /// enables/disables `filter_intra`
  pub enable_filter_intra: bool,
  /// enables/disables corner/edge filtering and upsampling
  pub enable_intra_edge_filter: bool,
  /// enables/disables `interintra_compound`
  pub enable_interintra_compound: bool,
  /// enables/disables masked compound
  pub enable_masked_compound: bool,
  /// 0 - disable dual interpolation filter
  /// 1 - enable vert/horiz filter selection
  pub enable_dual_filter: bool,
  /// 0 - disable order hint, and related tools
  /// `jnt_comp`, `ref_frame_mvs`, `frame_sign_bias`
  /// if 0, `enable_jnt_comp` and
  /// `enable_ref_frame_mvs` must be set zs 0.
  pub enable_order_hint: bool,
  /// 0 - disable joint compound modes
  /// 1 - enable it
  pub enable_jnt_comp: bool,
  /// 0 - disable ref frame mvs
  /// 1 - enable it
  pub enable_ref_frame_mvs: bool,
  /// 0 - disable warped motion for sequence
  /// 1 - enable it for the sequence
  pub enable_warped_motion: bool,
  /// 0 - Disable superres for the sequence, and disable
  ///     transmitting per-frame superres enabled flag.
  /// 1 - Enable superres for the sequence, and also
  ///     enable per-frame flag to denote if superres is
  ///     enabled for that frame.
  pub enable_superres: bool,
  /// To turn on/off CDEF
  pub enable_cdef: bool,
  /// To turn on/off loop restoration
  pub enable_restoration: bool,
  /// To turn on/off larger-than-superblock loop restoration units
  pub enable_large_lru: bool,
  /// allow encoder to delay loop filter RDO/coding until after frame reconstruciton is complete
  pub enable_delayed_loopfilter_rdo: bool,
  pub operating_points_cnt_minus_1: usize,
  pub operating_point_idc: [u16; MAX_NUM_OPERATING_POINTS],
  pub display_model_info_present_flag: bool,
  pub decoder_model_info_present_flag: bool,
  pub level_idx: [u8; MAX_NUM_OPERATING_POINTS],
  /// `seq_tier` in the spec. One bit: 0 or 1.
  pub tier: [usize; MAX_NUM_OPERATING_POINTS],
  pub film_grain_params_present: bool,
  pub timing_info_present: bool,
  pub tiling: TilingInfo,
  pub time_base: Rational,
}

impl Sequence {
  /// # Panics
  ///
  /// Panics if the resulting tile sizes would be too large.
  pub fn new(config: &EncoderConfig) -> Sequence {
    let width_bits = 32 - (config.width as u32).leading_zeros();
    let height_bits = 32 - (config.height as u32).leading_zeros();
    assert!(width_bits <= 16);
    assert!(height_bits <= 16);

    let profile = if config.bit_depth == 12
      || config.chroma_sampling == ChromaSampling::Cs422
    {
      2
    } else {
      u8::from(config.chroma_sampling == ChromaSampling::Cs444)
    };

    let operating_point_idc: [u16; MAX_NUM_OPERATING_POINTS] =
      [0; MAX_NUM_OPERATING_POINTS];
    let level_idx: [u8; MAX_NUM_OPERATING_POINTS] =
      if let Some(level_idx) = config.level_idx {
        [level_idx; MAX_NUM_OPERATING_POINTS]
      } else {
        [31; MAX_NUM_OPERATING_POINTS]
      };
    let tier: [usize; MAX_NUM_OPERATING_POINTS] =
      [0; MAX_NUM_OPERATING_POINTS];

    // Restoration filters are not useful for very small frame sizes,
    // so disable them in that case.
    let enable_restoration_filters = config.width >= 32 && config.height >= 32;
    let use_128x128_superblock = false;

    let frame_rate = config.frame_rate();
    let sb_size_log2 = Self::sb_size_log2(use_128x128_superblock);

    let mut tiling = TilingInfo::from_target_tiles(
      sb_size_log2,
      config.width,
      config.height,
      frame_rate,
      TilingInfo::tile_log2(1, config.tile_cols).unwrap(),
      TilingInfo::tile_log2(1, config.tile_rows).unwrap(),
      config.chroma_sampling == ChromaSampling::Cs422,
    );

    if config.tiles > 0 {
      let mut tile_rows_log2 = 0;
      let mut tile_cols_log2 = 0;
      while (tile_rows_log2 < tiling.max_tile_rows_log2)
        || (tile_cols_log2 < tiling.max_tile_cols_log2)
      {
        tiling = TilingInfo::from_target_tiles(
          sb_size_log2,
          config.width,
          config.height,
          frame_rate,
          tile_cols_log2,
          tile_rows_log2,
          config.chroma_sampling == ChromaSampling::Cs422,
        );

        if tiling.rows * tiling.cols >= config.tiles {
          break;
        };

        if ((tiling.tile_height_sb >= tiling.tile_width_sb)
          && (tiling.tile_rows_log2 < tiling.max_tile_rows_log2))
          || (tile_cols_log2 >= tiling.max_tile_cols_log2)
        {
          tile_rows_log2 += 1;
        } else {
          tile_cols_log2 += 1;
        }
      }
    }

    Sequence {
      tiling,
      profile,
      num_bits_width: width_bits,
      num_bits_height: height_bits,
      bit_depth: config.bit_depth,
      chroma_sampling: config.chroma_sampling,
      chroma_sample_position: config.chroma_sample_position,
      pixel_range: config.pixel_range,
      color_description: config.color_description,
      mastering_display: config.mastering_display,
      content_light: config.content_light,
      max_frame_width: config.width as u32,
      max_frame_height: config.height as u32,
      frame_id_numbers_present_flag: false,
      frame_id_length: FRAME_ID_LENGTH,
      delta_frame_id_length: DELTA_FRAME_ID_LENGTH,
      use_128x128_superblock,
      order_hint_bits_minus_1: 5,
      force_screen_content_tools: if config.still_picture { 2 } else { 0 },
      force_integer_mv: 2,
      still_picture: config.still_picture,
      reduced_still_picture_hdr: config.still_picture,
      enable_filter_intra: config
        .speed_settings
        .prediction
        .filter_intra
        .unwrap_or(
          config.speed_settings.prediction.prediction_modes
            >= PredictionModesSetting::ComplexKeyframes,
        ),
      enable_intra_edge_filter: true,
      enable_interintra_compound: false,
      enable_masked_compound: false,
      enable_dual_filter: false,
      enable_order_hint: !config.still_picture,
      enable_jnt_comp: false,
      enable_ref_frame_mvs: false,
      enable_warped_motion: false,
      enable_superres: false,
      enable_cdef: config.speed_settings.cdef && enable_restoration_filters,
      enable_restoration: config.speed_settings.lrf
        && enable_restoration_filters,
      enable_large_lru: true,
      enable_delayed_loopfilter_rdo: true,
      operating_points_cnt_minus_1: 0,
      operating_point_idc,
      display_model_info_present_flag: false,
      decoder_model_info_present_flag: false,
      level_idx,
      tier,
      film_grain_params_present: config
        .film_grain_params
        .as_ref()
        .map(|entries| !entries.is_empty())
        .unwrap_or(false),
      timing_info_present: config.enable_timing_info,
      time_base: config.time_base,
    }
  }

  pub const fn get_relative_dist(&self, a: u32, b: u32) -> i32 {
    let diff = a as i32 - b as i32;
    let m = 1 << self.order_hint_bits_minus_1;
    (diff & (m - 1)) - (diff & m)
  }

  pub fn get_skip_mode_allowed<T: Pixel>(
    &self, fi: &FrameInvariants<T>, inter_cfg: &InterConfig,
    reference_select: bool,
  ) -> bool {
    if fi.intra_only || !reference_select || !self.enable_order_hint {
      return false;
    }

    let mut forward_idx: isize = -1;
    let mut backward_idx: isize = -1;
    let mut forward_hint = 0;
    let mut backward_hint = 0;

    for i in inter_cfg.allowed_ref_frames().iter().map(|rf| rf.to_index()) {
      if let Some(ref rec) = fi.rec_buffer.frames[fi.ref_frames[i] as usize] {
        let ref_hint = rec.order_hint;

        if self.get_relative_dist(ref_hint, fi.order_hint) < 0 {
          if forward_idx < 0
            || self.get_relative_dist(ref_hint, forward_hint) > 0
          {
            forward_idx = i as isize;
            forward_hint = ref_hint;
          }
        } else if self.get_relative_dist(ref_hint, fi.order_hint) > 0
          && (backward_idx < 0
            || self.get_relative_dist(ref_hint, backward_hint) > 0)
        {
          backward_idx = i as isize;
          backward_hint = ref_hint;
        }
      }
    }

    if forward_idx < 0 {
      false
    } else if backward_idx >= 0 {
      // set skip_mode_frame
      true
    } else {
      let mut second_forward_idx: isize = -1;
      let mut second_forward_hint = 0;

      for i in inter_cfg.allowed_ref_frames().iter().map(|rf| rf.to_index()) {
        if let Some(ref rec) = fi.rec_buffer.frames[fi.ref_frames[i] as usize]
        {
          let ref_hint = rec.order_hint;

          if self.get_relative_dist(ref_hint, forward_hint) < 0
            && (second_forward_idx < 0
              || self.get_relative_dist(ref_hint, second_forward_hint) > 0)
          {
            second_forward_idx = i as isize;
            second_forward_hint = ref_hint;
          }
        }
      }

      // TODO: Set skip_mode_frame, when second_forward_idx is not less than 0.
      second_forward_idx >= 0
    }
  }

  #[inline(always)]
  const fn sb_size_log2(use_128x128_superblock: bool) -> usize {
    6 + (use_128x128_superblock as usize)
  }
}

#[derive(Debug, Clone)]
pub struct FrameState<T: Pixel> {
  pub sb_size_log2: usize,
  pub input: Arc<Frame<T>>,
  pub input_hres: Arc<Plane<T>>, // half-resolution version of input luma
  pub input_qres: Arc<Plane<T>>, // quarter-resolution version of input luma
  pub rec: Arc<Frame<T>>,
  pub cdfs: Box<CDFContext>,
  pub context_update_tile_id: usize, // tile id used for the CDFontext
  pub max_tile_size_bytes: u32,
  pub deblock: DeblockState,
  pub segmentation: SegmentationState,
  pub restoration: RestorationState,
  // Because we only reference these within a tile context,
  // these are stored per-tile for easier access.
  pub frame_me_stats: RefMEStats,
  pub enc_stats: EncoderStats,
}

impl<T: Pixel> FrameState<T> {
  pub fn new(fi: &FrameInvariants<T>) -> Self {
    // TODO(negge): Use fi.cfg.chroma_sampling when we store VideoDetails in FrameInvariants
    FrameState::new_with_frame(
      fi,
      Arc::new(Frame::new(fi.width, fi.height, fi.sequence.chroma_sampling)),
    )
  }

  /// Similar to [`FrameState::new_with_frame`], but takes an `me_stats`
  /// and `rec` to enable reusing the same underlying allocations to create
  /// a `FrameState`
  ///
  /// This function primarily exists for [`estimate_inter_costs`], and so
  /// it does not create hres or qres versions of `frame` as downscaling is
  /// somewhat expensive and are not needed for [`estimate_inter_costs`].
  pub fn new_with_frame_and_me_stats_and_rec(
    fi: &FrameInvariants<T>, frame: Arc<Frame<T>>, me_stats: RefMEStats,
    rec: Arc<Frame<T>>,
  ) -> Self {
    let rs = RestorationState::new(fi, &frame);

    let hres = Plane::new(0, 0, 0, 0, 0, 0);
    let qres = Plane::new(0, 0, 0, 0, 0, 0);

    Self {
      sb_size_log2: fi.sb_size_log2(),
      input: frame,
      input_hres: Arc::new(hres),
      input_qres: Arc::new(qres),
      rec,
      cdfs: Box::new(CDFContext::new(0)),
      context_update_tile_id: 0,
      max_tile_size_bytes: 0,
      deblock: Default::default(),
      segmentation: Default::default(),
      restoration: rs,
      frame_me_stats: me_stats,
      enc_stats: Default::default(),
    }
  }

  pub fn new_with_frame(
    fi: &FrameInvariants<T>, frame: Arc<Frame<T>>,
  ) -> Self {
    let rs = RestorationState::new(fi, &frame);
    let luma_width = frame.planes[0].cfg.width;
    let luma_height = frame.planes[0].cfg.height;

    let hres = frame.planes[0].downsampled(fi.width, fi.height);
    let qres = hres.downsampled(fi.width, fi.height);

    Self {
      sb_size_log2: fi.sb_size_log2(),
      input: frame,
      input_hres: Arc::new(hres),
      input_qres: Arc::new(qres),
      rec: Arc::new(Frame::new(
        luma_width,
        luma_height,
        fi.sequence.chroma_sampling,
      )),
      cdfs: Box::new(CDFContext::new(0)),
      context_update_tile_id: 0,
      max_tile_size_bytes: 0,
      deblock: Default::default(),
      segmentation: Default::default(),
      restoration: rs,
      frame_me_stats: FrameMEStats::new_arc_array(fi.w_in_b, fi.h_in_b),
      enc_stats: Default::default(),
    }
  }

  /// # Panics
  ///
  /// Panics if the `frame_me_stats` lock is poisoned (some other thread
  /// panicked while holding it).
  pub fn apply_tile_state_mut<F, R>(&mut self, f: F) -> R
  where
    F: FnOnce(&mut TileStateMut<'_, T>) -> R,
  {
    let PlaneConfig { width, height, .. } = self.rec.planes[0].cfg;
    let sbo_0 = PlaneSuperBlockOffset(SuperBlockOffset { x: 0, y: 0 });
    let frame_me_stats = self.frame_me_stats.clone();
    let frame_me_stats = &mut *frame_me_stats.write().expect("poisoned lock");
    let ts = &mut TileStateMut::new(
      self,
      sbo_0,
      self.sb_size_log2,
      width,
      height,
      frame_me_stats,
    );

    f(ts)
  }
}

#[derive(Copy, Clone, Debug)]
pub struct DeblockState {
  pub levels: [u8; MAX_PLANES + 1], // Y vertical edges, Y horizontal, U, V
  pub sharpness: u8,
  pub deltas_enabled: bool,
  pub delta_updates_enabled: bool,
  pub ref_deltas: [i8; REF_FRAMES],
  pub mode_deltas: [i8; 2],
  pub block_deltas_enabled: bool,
  pub block_delta_shift: u8,
  pub block_delta_multi: bool,
}

impl Default for DeblockState {
  fn default() -> Self {
    DeblockState {
      levels: [8, 8, 4, 4],
      sharpness: 0,
      deltas_enabled: false, // requires delta_q_enabled
      delta_updates_enabled: false,
      ref_deltas: [1, 0, 0, 0, 0, -1, -1, -1],
      mode_deltas: [0, 0],
      block_deltas_enabled: false,
      block_delta_shift: 0,
      block_delta_multi: false,
    }
  }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct SegmentationState {
  pub enabled: bool,
  pub update_data: bool,
  pub update_map: bool,
  pub preskip: bool,
  pub last_active_segid: u8,
  pub features: [[bool; SegLvl::SEG_LVL_MAX as usize]; 8],
  pub data: [[i16; SegLvl::SEG_LVL_MAX as usize]; 8],
  pub threshold: [DistortionScale; 7],
  pub min_segment: u8,
  pub max_segment: u8,
}

impl SegmentationState {
  #[profiling::function]
  pub fn update_threshold(&mut self, base_q_idx: u8, bd: usize) {
    let base_ac_q = ac_q(base_q_idx, 0, bd).get() as u64;
    let real_ac_q = ArrayVec::<_, MAX_SEGMENTS>::from_iter(
      self.data[..=self.max_segment as usize].iter().map(|data| {
        ac_q(base_q_idx, data[SegLvl::SEG_LVL_ALT_Q as usize] as i8, bd).get()
          as u64
      }),
    );
    self.threshold.fill(DistortionScale(0));
    for ((q1, q2), threshold) in
      real_ac_q.iter().skip(1).zip(&real_ac_q).zip(&mut self.threshold)
    {
      *threshold = DistortionScale::new(base_ac_q.pow(2), q1 * q2);
    }
  }

  /// # Panics
  ///
  /// Panics if writing the buffer or the on-disk file fails. This helper is
  /// only compiled in for debugging (`dump_lookahead_data` feature).
  #[cfg(feature = "dump_lookahead_data")]
  pub fn dump_threshold(
    &self, data_location: std::path::PathBuf, input_frameno: u64,
  ) {
    use byteorder::{NativeEndian, WriteBytesExt};
    let file_name = format!("{:010}-thresholds", input_frameno);
    let max_segment = self.max_segment;
    // dynamic allocation: debugging only
    let mut buf = vec![];
    buf.write_u64::<NativeEndian>(max_segment as u64).unwrap();
    for &v in &self.threshold[..max_segment as usize] {
      buf.write_u32::<NativeEndian>(v.0).unwrap();
    }
    ::std::fs::write(data_location.join(file_name).with_extension("bin"), buf)
      .unwrap();
  }
}

/// Cumulative stream-progress planning shared by every frame using one
/// installed pulse.
///
/// Encoder output length is not known up front, and positive-bitrate rate
/// control can insert trial encodes before real output frames. Each actual
/// frame encode reserves its units here before work starts, then reports into
/// the caller-owned leaf. This avoids splitting the caller's phase once per
/// frame: `how-far` permits only one split of a phase.
#[cfg(feature = "stop")]
#[derive(Debug, Default)]
pub(crate) struct EncodeProgress {
  planned_units: Mutex<u64>,
}

#[cfg(feature = "stop")]
impl EncodeProgress {
  fn add_units(&self, pulse: &dyn how_far::Pulse, units: u64) {
    if !how_far::Report::may_report(pulse) {
      return;
    }
    let total = {
      let mut planned =
        self.planned_units.lock().unwrap_or_else(|error| error.into_inner());
      *planned = planned.saturating_add(units);
      *planned
    };
    if let Err(error) = pulse.set_total(how_far::Total::Estimated(total)) {
      pulse.record_issue(error);
    }
  }
}

/// Owned cancellation/progress pulse attached to one frame.
#[cfg(feature = "stop")]
#[derive(Clone)]
pub(crate) struct StopToken {
  pulse: how_far::SharedPulse,
  progress: Arc<EncodeProgress>,
}

#[cfg(feature = "stop")]
impl std::fmt::Debug for StopToken {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.write_str("StopToken")
  }
}

#[cfg(feature = "stop")]
impl StopToken {
  pub(crate) fn new(
    pulse: how_far::SharedPulse, progress: Arc<EncodeProgress>,
  ) -> Self {
    Self { pulse, progress }
  }

  #[inline(always)]
  pub(crate) fn check(&self) -> Result<(), enough::StopReason> {
    self.pulse.as_pulse().check()
  }

  #[inline(always)]
  pub(crate) fn pulse(&self) -> &dyn how_far::Pulse {
    self.pulse.as_pulse()
  }

  pub(crate) fn add_frame_units(&self, units: u64) {
    self.progress.add_units(self.pulse(), units);
  }
}

// Frame Invariants are invariant inside a frame
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct FrameInvariants<T: Pixel> {
  pub sequence: Arc<Sequence>,
  pub config: Arc<EncoderConfig>,
  pub width: usize,
  pub height: usize,
  pub render_width: u32,
  pub render_height: u32,
  pub frame_size_override_flag: bool,
  pub render_and_frame_size_different: bool,
  pub sb_width: usize,
  pub sb_height: usize,
  pub w_in_b: usize,
  pub h_in_b: usize,
  pub input_frameno: u64,
  pub order_hint: u32,
  pub show_frame: bool,
  pub showable_frame: bool,
  pub error_resilient: bool,
  pub intra_only: bool,
  pub allow_high_precision_mv: bool,
  pub frame_type: FrameType,
  pub frame_to_show_map_idx: u32,
  pub use_reduced_tx_set: bool,
  pub reference_mode: ReferenceMode,
  pub use_prev_frame_mvs: bool,
  pub partition_range: PartitionRange,
  pub globalmv_transformation_type: [GlobalMVMode; INTER_REFS_PER_FRAME],
  pub num_tg: usize,
  pub large_scale_tile: bool,
  pub disable_cdf_update: bool,
  pub allow_screen_content_tools: u32,
  pub force_integer_mv: u32,
  pub primary_ref_frame: u32,
  pub refresh_frame_flags: u32, // a bitmask that specifies which
  // reference frame slots will be updated with the current frame
  // after it is decoded.
  pub allow_intrabc: bool,
  pub use_ref_frame_mvs: bool,
  pub is_filter_switchable: bool,
  pub is_motion_mode_switchable: bool,
  pub disable_frame_end_update_cdf: bool,
  pub allow_warped_motion: bool,
  pub cdef_search_method: CDEFSearchMethod,
  pub cdef_damping: u8,
  pub cdef_bits: u8,
  pub cdef_y_strengths: [u8; 8],
  pub cdef_uv_strengths: [u8; 8],
  pub delta_q_present: bool,
  /// `delta_q_res` from the frame header (AV1 spec 5.9.17), as a log2.
  /// Per-superblock qindex deltas are coded in units of
  /// `1 << delta_q_res_log2`. Only meaningful when `delta_q_present`.
  pub delta_q_res_log2: u8,
  pub ref_frames: [u8; INTER_REFS_PER_FRAME],
  pub ref_frame_sign_bias: [bool; INTER_REFS_PER_FRAME],
  pub rec_buffer: ReferenceFramesSet<T>,
  pub base_q_idx: u8,
  pub dc_delta_q: [i8; 3],
  pub ac_delta_q: [i8; 3],
  /// Whether quantization matrices are enabled for this frame.
  pub using_qmatrix: bool,
  /// QM level per plane [Y, U, V] (0-15, where 15 = flat/identity).
  pub qm_level: [u8; 3],
  pub lambda: f64,
  pub me_lambda: f64,
  pub dist_scale: [DistortionScale; 3],
  pub me_range_scale: u8,
  pub use_tx_domain_distortion: bool,
  pub use_tx_domain_rate: bool,
  /// Weight the trellis's coefficient distortion by the forward QM weight
  /// (the `get_coeff_dist` half of libaom's `AOM_DIST_METRIC_QM_PSNR`),
  /// making the user-opt-in trellis's error metric consistent with what QM
  /// dequantization does to each frequency. Set for `Tune::Ssimulacra2`.
  pub qm_weighted_trellis: bool,
  /// Ratio composition of the QM error discount with the Psychovisual pixel
  /// metric (`Tune::Ssimulacra2`): `write_tx_block` accumulates the block's
  /// QM-weighted and unweighted transform-domain error (luma), and
  /// `compute_distortion` scales the activity-masked luma pixel distortion
  /// by their ratio. The frequency-dependent forgiveness QM dequant implies,
  /// WITHOUT replacing the pixel metric (replacing it — libaom's literal
  /// QM_PSNR routing — measured +4.5% median worse on zenrav1e because the
  /// pixel metric's activity masking is worth more than the tx-domain
  /// discount). No-op when QM is off for the frame (identity ratio).
  pub qm_dist_ratio: bool,
  /// Size-conditional strength for the QM-dist ratio, in `0.0..=1.0`:
  /// `compute_distortion` blends the QM-weighted transform error toward the
  /// unweighted one by this factor (`w_eff = u + (w - u) * m`); `1.0` is the
  /// exact full-strength ratio. See [`ss2_qmdist_ratio_strength`].
  pub qm_dist_ratio_m: f64,
  pub idx_in_group_output: u64,
  pub pyramid_level: u64,
  pub enable_early_exit: bool,
  pub tx_mode_select: bool,
  pub enable_inter_txfm_split: bool,
  pub default_filter: FilterMode,
  pub enable_segmentation: bool,
  pub t35_metadata: Box<[T35]>,
  /// External per-superblock hints for this frame (see
  /// [`crate::frame::FrameHints`]). `None` for no hints; consumed by
  /// `set_quantizers` on intra frames.
  pub frame_hints: Option<Arc<crate::frame::FrameHints>>,
  /// Target CPU feature level.
  pub cpu_feature_level: crate::cpu_features::CpuFeatureLevel,

  // These will be set if this is a coded (non-SEF) frame.
  // We do not need them for SEFs.
  pub coded_frame_data: Option<CodedFrameData<T>>,

  /// Cooperative cancellation token, checked every superblock during encoding.
  #[cfg(feature = "stop")]
  pub(crate) stop: StopToken,
}

/// These frame invariants are only used on coded frames, i.e. non-SEFs.
/// They are stored separately to avoid useless allocations
/// when we do not need them.
///
/// Currently this consists only of lookahaed data.
/// This may change in the future.
#[derive(Debug, Clone)]
pub struct CodedFrameData<T: Pixel> {
  /// The lookahead version of `rec_buffer`, used for storing and propagating
  /// the original reference frames (rather than reconstructed ones). The
  /// lookahead uses both `rec_buffer` and `lookahead_rec_buffer`, where
  /// `rec_buffer` contains the current frame's reference frames and
  /// `lookahead_rec_buffer` contains the next frame's reference frames.
  pub lookahead_rec_buffer: ReferenceFramesSet<T>,
  /// Frame width in importance blocks.
  pub w_in_imp_b: usize,
  /// Frame height in importance blocks.
  pub h_in_imp_b: usize,
  /// Intra prediction cost estimations for each importance block.
  pub lookahead_intra_costs: Box<[u32]>,
  /// Future importance values for each importance block. That is, a value
  /// indicating how much future frames depend on the block (for example, via
  /// inter-prediction).
  pub block_importances: Box<[f32]>,
  /// Pre-computed `distortion_scale`.
  pub distortion_scales: Box<[DistortionScale]>,
  /// Pre-computed `activity_scale`.
  pub activity_scales: Box<[DistortionScale]>,
  pub activity_mask: ActivityMask,
  /// Combined metric of activity and distortion
  pub spatiotemporal_scores: Box<[DistortionScale]>,
  /// Boosted scores for segmentation (wider dynamic range).
  /// When seg_boost > 1.0, these have amplified range for wider QP deltas.
  pub segmentation_scores: Box<[DistortionScale]>,
  /// Per-superblock target qindex for per-SB delta-q coding, in frame
  /// superblock raster order (`sb_qindex_cols()` per row). Empty when the
  /// frame codes no delta-q. Values are targets; the coded qindex is
  /// re-derived per SB against the running predictor at `delta_q_res`
  /// granularity (see `select_sb_delta_q`).
  pub sb_qindex: Box<[u8]>,
  /// Per-superblock RDO distortion multiplier accompanying `sb_qindex`:
  /// `(ac_q(base) / ac_q(sb))²` so that boosted (lower-qindex) superblocks
  /// weight distortion more, mirroring libaom's per-SB rdmult follow.
  /// Same indexing as `sb_qindex`; empty when the frame codes no delta-q.
  pub sb_dist_scales: Box<[DistortionScale]>,
  /// Per-16×16 ssim-rdmult λ scaling factors
  /// ([`crate::EncoderConfig::ssim_rdmult_strength`]): libaom's
  /// `av1_set_mb_ssim_rdmult_scaling` exp-curve over the mean per-pixel
  /// 8×8 source variance, frame-geomean normalized (≈ [0.207, 4.832]) and
  /// raised to the configured strength. Raster order with
  /// `ssim_rdmult_cols()` per row; empty when the mechanism is off
  /// (byte-identical behavior).
  pub ssim_rdmult_factors: Box<[f64]>,
}

/// Sorts `vars` in place and samples octile 5 with 1:2:1 smoothing across
/// the neighboring octiles, following libaom's
/// `av1_get_variance_boost_block_variance` (aq_variance.c at rev 632172a4).
/// The index arithmetic generalizes aom's full-superblock constants
/// (31/39/47 of 64) to partial edge superblocks. Returns at least 1
/// (aom treats variance-0 superblocks as variance 1).
fn octile5_smoothed_variance(vars: &mut [u32]) -> u64 {
  debug_assert!(!vars.is_empty());
  vars.sort_unstable();
  let n = vars.len();
  let oct = (n / 8).max(1);
  let middle = (5 * n / 8).max(1) - 1;
  let lower = middle.saturating_sub(oct).max(oct - 1);
  let upper = (middle + oct).min(n - 1);
  ((vars[lower] as u64 + 2 * vars[middle] as u64 + vars[upper] as u64 + 2) / 4)
    .max(1)
}

/// First qindex whose AC quantizer is at or above `target`, mirroring
/// libaom's `av1_convert_q_to_qindex` (a linear scan over the monotone
/// quantizer table; both sides of libaom's comparison carry the same /4
/// scaling, so comparing raw `ac_q` values is exact).
fn first_ac_qi_at_or_above(target: f64, bit_depth: usize) -> u8 {
  use crate::quantize::ac_q;
  for qi in 0..=255u8 {
    if ac_q(qi, 0, bit_depth).get() as f64 >= target {
      return qi;
    }
  }
  255
}

/// Variance Boost strength in libaom units (libaom's own default
/// `deltaq_strength=100` maps to 3.0).
///
/// FIT (2026-07-02, zenavif rd_gap harness): {off, 1, 2, 3, 4.5, 6} plus a
/// keep-segmentation arm, on the train26 corpus (24 train-split origins ×
/// 12 q, cavif s2 + this tune), direct BD-rate vs boost-off with a
/// butteraugli 3-norm/max veto. Strength 1.0 won: ssim2 median −2.34% /
/// mean −2.24% (better on 19/24, the only arm with BOTH butteraugli norms
/// also negative: 3n −1.13%, max −0.76%); 2.0 and 3.0 were close on ssim2
/// but worse on butteraugli; 4.5/6.0 and the keep-segmentation arm were
/// butteraugli-vetoed outright (max +4.5..+5.5%). libaom's 3.0 does not
/// transfer unchanged because zenrav1e's Psychovisual distortion pipeline
/// already carries variance-based activity masking — a gentler allocation
/// boost on top is optimal. Full record: zenavif
/// benchmarks/rd_gap_deltaq_2026-07-02.tsv.
const DELTAQ_VARIANCE_BOOST_STRENGTH: f64 = 1.0;

/// `delta_q_res` (as log2) by base qindex, following libaom's
/// `aom_get_variance_boost_delta_q_res` (encodeframe.c at rev 632172a4):
/// finer resolution at low base qindex where per-SB deltas are small,
/// coarser at high base qindex to cut signaling overhead.
fn variance_boost_delta_q_res_log2(base_q_idx: u8) -> u8 {
  match base_q_idx {
    160..=255 => 3, // res 8
    120..=159 => 2, // res 4
    80..=119 => 1,  // res 2
    _ => 0,         // res 1
  }
}

/// Effective boost strength for one superblock under the optional
/// deep-flat ramp ([`crate::EncoderConfig::variance_boost_deep`]): linear
/// in `log2(var)` from `deep_strength` at `var = 1` up to the base
/// `strength` at `var >= 2^ceil_log2`; above the ceiling the base strength
/// applies unchanged. `None` = flat base strength (byte-identical to
/// builds without the knob).
fn variance_boost_effective_strength(
  var: u64, strength: f64, deep: Option<(f64, u8)>,
) -> f64 {
  match deep {
    Some((s_deep, ceil_log2)) => {
      let ceil = f64::from(ceil_log2.max(1));
      let lv = (var.max(1) as f64).log2();
      if lv >= ceil {
        strength
      } else {
        s_deep + (strength - s_deep) * (lv / ceil)
      }
    }
    None => strength,
  }
}

/// Boosted per-superblock qindex for a smoothed 8×8 variance, following
/// libaom's `av1_get_sbq_variance_boost` (allintra_vis.c at rev 632172a4).
/// `strength` is in libaom's internal units (its default
/// `deltaq_strength=100` maps to 3.0, clamped to [0, 6]). `base_q` must be
/// `ac_q(base_q_idx, 0, bit_depth)` (precomputed by the caller).
fn variance_boost_sb_qindex(
  var: u64, strength: f64, base_q_idx: u8, base_q: f64, bit_depth: usize,
) -> u8 {
  // Still-picture boost curve: fast-growing for low-variance (flat or
  // fine-gradient) superblocks, no boost above the crossover at
  // variance 1024.
  let strength = strength.clamp(0.0, 6.0);
  let qstep_ratio =
    (0.15 * strength * (10.0 - (var as f64).log2()) + 1.0).clamp(1.0, 8.0);
  let target_q = base_q / qstep_ratio;
  let target_qindex = first_ac_qi_at_or_above(target_q, bit_depth);

  // aom scales the raw qindex delta down by (base+544)/1279 (empirically
  // chosen upstream: boosts shrink as base qindex drops) and caps the
  // boost at 80 qindex steps, always staying lossy (qindex ≥ 1).
  let boost = ((base_q_idx as f64 + 544.0)
    * (base_q_idx as i32 - target_qindex as i32) as f64
    / 1279.0)
    .round() as i32;
  let boost = boost.clamp(0, 80);
  (base_q_idx as i32 - boost).max(1) as u8
}

impl<T: Pixel> CodedFrameData<T> {
  pub fn new(fi: &FrameInvariants<T>) -> CodedFrameData<T> {
    // Width and height are padded to 8×8 block size.
    let w_in_imp_b = fi.w_in_b / 2;
    let h_in_imp_b = fi.h_in_b / 2;

    CodedFrameData {
      lookahead_rec_buffer: ReferenceFramesSet::new(),
      w_in_imp_b,
      h_in_imp_b,
      // This is never used before it is assigned
      lookahead_intra_costs: Box::new([]),
      // dynamic allocation: once per frame
      block_importances: vec![0.; w_in_imp_b * h_in_imp_b].into_boxed_slice(),
      distortion_scales: vec![
        DistortionScale::default();
        w_in_imp_b * h_in_imp_b
      ]
      .into_boxed_slice(),
      activity_scales: vec![
        DistortionScale::default();
        w_in_imp_b * h_in_imp_b
      ]
      .into_boxed_slice(),
      activity_mask: Default::default(),
      spatiotemporal_scores: Default::default(),
      segmentation_scores: Default::default(),
      sb_qindex: Default::default(),
      sb_dist_scales: Default::default(),
      ssim_rdmult_factors: Default::default(),
    }
  }

  /// Number of 64×64 superblock columns covered by the importance-block
  /// grid (the indexing pitch of `sb_qindex` / `sb_dist_scales`).
  #[inline]
  pub fn sb_qindex_cols(&self) -> usize {
    self.w_in_imp_b.div_ceil(8)
  }

  /// "Variance Boost" per-superblock target qindex for real per-SB delta-q
  /// coding: a port of libaom's `av1_get_sbq_variance_boost`
  /// (allintra_vis.c at rev 632172a4, SVT-AV1-PSY lineage). Flat and
  /// fine-gradient superblocks (low 8×8 source variance at the smoothed
  /// 5th octile) get a lower quantizer; busy superblocks stay at the frame
  /// base. Also fills `sb_dist_scales` with `(ac_q(base)/ac_q(sb))²` so
  /// RDO distortion weighting follows the boosted quantizer per SB
  /// (libaom's per-SB rdmult follow, `av1_quantize.c` qindex_rd).
  ///
  /// Requires `activity_mask` to be filled (`use_activity`); clears the
  /// maps (disabling delta-q) otherwise or when `base_q_idx == 0`.
  ///
  /// `deep` is the optional deep-flat strength ramp
  /// ([`crate::EncoderConfig::variance_boost_deep`]); `None` is
  /// byte-identical to the flat-strength behavior.
  pub fn compute_variance_boost_sb_qindex(
    &mut self, strength: f64, deep: Option<(f64, u8)>, base_q_idx: u8,
    bit_depth: usize,
  ) {
    use crate::quantize::ac_q;

    let w = self.w_in_imp_b;
    let h = self.h_in_imp_b;
    let vars = self.activity_mask.variances();
    if w == 0 || h == 0 || vars.len() != w * h || base_q_idx == 0 {
      self.sb_qindex = Box::default();
      self.sb_dist_scales = Box::default();
      return;
    }

    let sb_cols = w.div_ceil(8);
    let sb_rows = h.div_ceil(8);
    // dynamic allocation: once per frame
    let mut qindex_map = vec![0u8; sb_cols * sb_rows].into_boxed_slice();
    let mut dist_scales =
      vec![DistortionScale::default(); sb_cols * sb_rows].into_boxed_slice();
    let base_q = ac_q(base_q_idx, 0, bit_depth).get() as f64;
    // aom's high-bit-depth variance helpers normalize to the 8-bit range
    // before the per-pixel division; match that.
    let norm_shift = 2 * (bit_depth - 8) as u32;

    let mut sb_vars = [0u32; 64];
    for sby in 0..sb_rows {
      for sbx in 0..sb_cols {
        let x0 = sbx * 8;
        let x1 = (x0 + 8).min(w);
        let y0 = sby * 8;
        let y1 = (y0 + 8).min(h);
        let mut n = 0usize;
        for y in y0..y1 {
          for x in x0..x1 {
            // Per-pixel 8×8 variance, truncated — aom's `vf(...) / 64`.
            sb_vars[n] = (vars[y * w + x] >> norm_shift) / 64;
            n += 1;
          }
        }
        let var = octile5_smoothed_variance(&mut sb_vars[..n]);
        let sb_qindex = variance_boost_sb_qindex(
          var,
          variance_boost_effective_strength(var, strength, deep),
          base_q_idx,
          base_q,
          bit_depth,
        );
        let sb_q = ac_q(sb_qindex, 0, bit_depth).get() as f64;
        qindex_map[sby * sb_cols + sbx] = sb_qindex;
        dist_scales[sby * sb_cols + sbx] =
          DistortionScale::from((base_q / sb_q) * (base_q / sb_q));
      }
    }
    self.sb_qindex = qindex_map;
    self.sb_dist_scales = dist_scales;
  }

  /// Number of 16×16 cell columns in `ssim_rdmult_factors` (two importance
  /// blocks per cell edge, ceil at the frame boundary).
  #[inline]
  pub fn ssim_rdmult_cols(&self) -> usize {
    self.w_in_imp_b.div_ceil(2)
  }

  /// Number of 16×16 cell rows in `ssim_rdmult_factors`.
  #[inline]
  pub fn ssim_rdmult_rows(&self) -> usize {
    self.h_in_imp_b.div_ceil(2)
  }

  /// Per-16×16 ssim-rdmult λ scaling factors: a port of libaom's
  /// `av1_set_mb_ssim_rdmult_scaling` (encoder_utils.c at rev 632172a4,
  /// shared by aom `--tune={ssim,iq,ssimulacra2}`). Per 16×16 cell, the
  /// mean per-pixel 8×8 source variance (up to four sub-blocks,
  /// boundary-clipped) feeds an exponential curve fit upstream on the
  /// midres dataset:
  ///
  /// ```text
  /// factor = 67.035434 · (1 − exp(−0.0021489 · var)) + 17.492222
  /// ```
  ///
  /// (range [17.49, 84.53]); the factors are then normalized by the frame
  /// geometric mean (range ≈ [0.207, 4.832], geomean exactly 1) and raised
  /// to `strength` (exponentiation commutes with the normalization, so any
  /// strength keeps geomean 1 — a pure spatial reallocation of rate, never
  /// a global λ shift). Consumed by `rdo::ssim_rdmult_scale`, which scales
  /// each coding block's RD rate term by the geometric mean of the factors
  /// the block covers (libaom's `av1_set_ssim_rdmult`).
  ///
  /// High-bit-depth variances normalize to the 8-bit range first
  /// (`>> 2·(bd−8)`), matching aom's `aom_highbd_{10,12}_variance8x8`
  /// helpers behind `av1_get_perpixel_variance`; the per-pixel division
  /// rounds (`ROUND_POWER_OF_TWO(var, 6)`) like aom's, unlike the
  /// truncating Variance Boost stat (whose aom counterpart truncates).
  ///
  /// Requires `activity_mask` to be filled (`use_activity`); clears the
  /// factor map (disabling the mechanism) otherwise or when
  /// `strength <= 0`.
  pub fn compute_ssim_rdmult_factors(
    &mut self, strength: f64, bit_depth: usize,
  ) {
    let w = self.w_in_imp_b;
    let h = self.h_in_imp_b;
    let vars = self.activity_mask.variances();
    if w == 0 || h == 0 || vars.len() != w * h || strength <= 0.0 {
      self.ssim_rdmult_factors = Box::default();
      return;
    }

    let cols = w.div_ceil(2);
    let rows = h.div_ceil(2);
    let norm_shift = 2 * (bit_depth - 8) as u32;
    // dynamic allocation: once per frame
    let mut factors = vec![0.0f64; cols * rows].into_boxed_slice();
    let mut log_sum = 0.0f64;
    for cy in 0..rows {
      for cx in 0..cols {
        let x1 = (cx * 2 + 2).min(w);
        let y1 = (cy * 2 + 2).min(h);
        let mut sum = 0u64;
        let mut n = 0u64;
        for y in cy * 2..y1 {
          for x in cx * 2..x1 {
            // Per-pixel 8×8 variance, rounded — aom's
            // ROUND_POWER_OF_TWO(vf(...), 6).
            sum += (((vars[y * w + x] >> norm_shift) + 32) >> 6) as u64;
            n += 1;
          }
        }
        let var = sum as f64 / n as f64;
        let factor =
          67.035_434 * (1.0 - (-0.002_148_9 * var).exp()) + 17.492_222;
        factors[cy * cols + cx] = factor;
        log_sum += factor.ln();
      }
    }
    let geomean = (log_sum / (cols * rows) as f64).exp();
    let unit_strength = strength == 1.0;
    for f in &mut factors {
      *f /= geomean;
      if !unit_strength {
        *f = f.powf(strength);
      }
    }
    self.ssim_rdmult_factors = factors;
  }

  /// Per-block λ scale from `ssim_rdmult_factors`: the geometric mean of
  /// the factors covering the block at `frame_bo`, following libaom's
  /// `av1_set_ssim_rdmult` (encodeframe_utils.c:35-70 at rev 632172a4,
  /// where `rdmult *= geomean(covered factors)`). Returns exactly 1.0 when
  /// the factor map is empty (mechanism off), keeping every consumer
  /// bit-exact through `rdo::compute_rd_cost_scaled`.
  pub fn ssim_rdmult_scale_at(
    &self, frame_bo: PlaneBlockOffset, bsize: BlockSize,
  ) -> f64 {
    let factors = &self.ssim_rdmult_factors;
    if factors.is_empty() {
      return 1.0;
    }
    let cols = self.ssim_rdmult_cols();
    let rows = self.ssim_rdmult_rows();
    // 16×16 cells are 4 MI units on a side. Legal partition positions are
    // size-aligned, so start-cell + ceil-of-extent is exact coverage.
    let cx0 = (frame_bo.0.x >> 2).min(cols);
    let cy0 = (frame_bo.0.y >> 2).min(rows);
    let cx1 = (frame_bo.0.x + bsize.width_mi()).div_ceil(4).min(cols);
    let cy1 = (frame_bo.0.y + bsize.height_mi()).div_ceil(4).min(rows);
    if cx0 >= cx1 || cy0 >= cy1 {
      return 1.0;
    }
    let n = (cx1 - cx0) * (cy1 - cy0);
    if n == 1 {
      return factors[cy0 * cols + cx0];
    }
    let mut product = 1.0f64;
    for cy in cy0..cy1 {
      for &f in &factors[cy * cols + cx0..cy * cols + cx1] {
        product *= f;
      }
    }
    product.powf(1.0 / n as f64)
  }

  /// Applies external per-superblock AC quantizer scale hints
  /// ([`crate::frame::FrameHints::sb_q_scale`]) through the per-SB delta-q
  /// machinery. Composes with any tune-driven map already in `sb_qindex`
  /// (e.g. Variance Boost): each superblock's current AC quantizer — the
  /// boosted one when a map exists, else the frame base — is scaled by the
  /// hint (clamped to `[0.25, 4.0]`), re-quantized to the first qindex at
  /// or above the target (floored at 1, matching the boost path's
  /// always-lossy rule), and `sb_dist_scales` is refilled with
  /// `(ac_q(base)/ac_q(sb))²` so RDO distortion weighting follows.
  ///
  /// Returns `true` when a delta-q map is active after application.
  /// All-neutral hints leave the maps untouched (no delta-q is coded
  /// unless a tune already coded one); a map whose length does not match
  /// the frame's superblock grid is ignored (returns whether a tune map
  /// remains active).
  pub fn apply_sb_q_scale_hints(
    &mut self, sb_q_scale: &[f32], base_q_idx: u8, bit_depth: usize,
  ) -> bool {
    use crate::quantize::ac_q;

    let w = self.w_in_imp_b;
    let h = self.h_in_imp_b;
    let sb_cols = w.div_ceil(8);
    let sb_rows = h.div_ceil(8);
    let had_tune_map = !self.sb_qindex.is_empty();
    if w == 0
      || h == 0
      || base_q_idx == 0
      || sb_q_scale.len() != sb_cols * sb_rows
    {
      return had_tune_map;
    }
    // All-neutral hints must not activate delta-q coding on their own.
    if !had_tune_map && sb_q_scale.iter().all(|&s| s == 1.0) {
      return false;
    }

    let base_q = ac_q(base_q_idx, 0, bit_depth).get() as f64;
    let mut qindex_map = if had_tune_map {
      std::mem::take(&mut self.sb_qindex)
    } else {
      // dynamic allocation: once per frame
      vec![base_q_idx; sb_cols * sb_rows].into_boxed_slice()
    };
    let mut dist_scales =
      vec![DistortionScale::default(); sb_cols * sb_rows].into_boxed_slice();

    for (i, qi) in qindex_map.iter_mut().enumerate() {
      let scale = f64::from(sb_q_scale[i].clamp(0.25, 4.0));
      if scale != 1.0 {
        let target_q = ac_q(*qi, 0, bit_depth).get() as f64 * scale;
        *qi = first_ac_qi_at_or_above(target_q, bit_depth).max(1);
      }
      let sb_q = ac_q(*qi, 0, bit_depth).get() as f64;
      dist_scales[i] =
        DistortionScale::from((base_q / sb_q) * (base_q / sb_q));
    }
    self.sb_qindex = qindex_map;
    self.sb_dist_scales = dist_scales;
    true
  }

  // Assumes that we have already computed activity scales and distortion scales
  // Returns -0.5 log2(mean(scale))
  #[profiling::function]
  pub fn compute_spatiotemporal_scores(&mut self) -> i64 {
    let mut scores = self
      .distortion_scales
      .iter()
      .zip(self.activity_scales.iter())
      .map(|(&d, &a)| d * a)
      .collect::<Box<_>>();

    let inv_mean = DistortionScale::inv_mean(&scores);

    for score in scores.iter_mut() {
      *score *= inv_mean;
    }

    for scale in self.distortion_scales.iter_mut() {
      *scale *= inv_mean;
    }

    self.spatiotemporal_scores = scores;

    inv_mean.blog64() >> 1
  }

  /// Apply VAQ strength scaling to spatiotemporal scores.
  /// Raises each normalized score to the given power, amplifying
  /// the variance in quantizer allocation.
  /// strength=1.0 is identity, >1.0 increases redistribution.
  pub fn apply_vaq_strength(&mut self, strength: f64) {
    use crate::util::bexp64;
    if (strength - 1.0).abs() < f64::EPSILON
      || self.spatiotemporal_scores.is_empty()
    {
      return;
    }
    let strength = strength.clamp(0.0, 4.0);
    for score in self.spatiotemporal_scores.iter_mut() {
      // Get log2 of the score in Q11 fixed point, relative to 1.0
      let log_q11 = score.blog16() as f64;
      // Scale the log by strength (raises score to the power of strength)
      let scaled_log_q11 = log_q11 * strength;
      // Convert back: raw = bexp(log_q11 + SHIFT_q11) via Q57
      let log_q11_shifted =
        scaled_log_q11 as i64 + ((DistortionScale::SHIFT as i64) << 11);
      let log_q57 = log_q11_shifted << (57 - 11);
      let raw = bexp64(log_q57);
      *score =
        DistortionScale(raw.clamp(1, (1 << DistortionScale::BITS) - 1) as u32);
    }
  }

  /// Compute segmentation scores with boosted dynamic range.
  /// Copies spatiotemporal_scores and raises each to the given power,
  /// creating wider separation for segmentation QP offsets without
  /// affecting RDO distortion weighting.
  pub fn compute_segmentation_scores(&mut self, boost: f64) {
    use crate::util::bexp64;
    if (boost - 1.0).abs() < f64::EPSILON
      || self.spatiotemporal_scores.is_empty()
    {
      // No boost: segmentation uses same scores as RDO
      self.segmentation_scores.clone_from(&self.spatiotemporal_scores);
      return;
    }
    let boost = boost.clamp(0.5, 4.0);
    self.segmentation_scores = self
      .spatiotemporal_scores
      .iter()
      .map(|score| {
        let log_q11 = score.blog16() as f64;
        let scaled_log_q11 = log_q11 * boost;
        let log_q11_shifted =
          scaled_log_q11 as i64 + ((DistortionScale::SHIFT as i64) << 11);
        let log_q57 = log_q11_shifted << (57 - 11);
        let raw = bexp64(log_q57);
        DistortionScale(raw.clamp(1, (1 << DistortionScale::BITS) - 1) as u32)
      })
      .collect();
  }

  // Assumes that we have already computed distortion_scales
  // Returns -0.5 log2(mean(scale))
  #[profiling::function]
  pub fn compute_temporal_scores(&mut self) -> i64 {
    let inv_mean = DistortionScale::inv_mean(&self.distortion_scales);
    for scale in self.distortion_scales.iter_mut() {
      *scale *= inv_mean;
    }
    self.spatiotemporal_scores.clone_from(&self.distortion_scales);
    inv_mean.blog64() >> 1
  }

  /// # Panics
  ///
  /// Panics if writing the buffer or the on-disk file fails. This helper is
  /// only compiled in for debugging (`dump_lookahead_data` feature).
  #[cfg(feature = "dump_lookahead_data")]
  pub fn dump_scales(
    &self, data_location: std::path::PathBuf, scales: Scales,
    input_frameno: u64,
  ) {
    use byteorder::{NativeEndian, WriteBytesExt};
    let file_name = format!(
      "{:010}-{}",
      input_frameno,
      match scales {
        Scales::ActivityScales => "activity_scales",
        Scales::DistortionScales => "distortion_scales",
        Scales::SpatiotemporalScales => "spatiotemporal_scales",
      }
    );
    // dynamic allocation: debugging only
    let mut buf = vec![];
    buf.write_u64::<NativeEndian>(self.w_in_imp_b as u64).unwrap();
    buf.write_u64::<NativeEndian>(self.h_in_imp_b as u64).unwrap();
    for &v in match scales {
      Scales::ActivityScales => &self.activity_scales[..],
      Scales::DistortionScales => &self.distortion_scales[..],
      Scales::SpatiotemporalScales => &self.spatiotemporal_scores[..],
    } {
      buf.write_u32::<NativeEndian>(v.0).unwrap();
    }
    ::std::fs::write(data_location.join(file_name).with_extension("bin"), buf)
      .unwrap();
  }
}

#[cfg(feature = "dump_lookahead_data")]
pub enum Scales {
  ActivityScales,
  DistortionScales,
  SpatiotemporalScales,
}

pub(crate) const fn pos_to_lvl(pos: u64, pyramid_depth: u64) -> u64 {
  // Derive level within pyramid for a frame with a given coding order position
  // For example, with a pyramid of depth 2, the 2 least significant bits of the
  // position determine the level:
  // 00 -> 0
  // 01 -> 2
  // 10 -> 1
  // 11 -> 2
  pyramid_depth - (pos | (1 << pyramid_depth)).trailing_zeros() as u64
}

impl<T: Pixel> FrameInvariants<T> {
  /// Check the cooperative cancellation token.
  /// When the `stop` feature is disabled, this is a no-op.
  /// When `Unstoppable` is used, this optimizes to nothing.
  #[inline(always)]
  pub(crate) fn check_stop(&self) -> Result<(), EncoderStatus> {
    #[cfg(feature = "stop")]
    {
      self.stop.check()?;
    }
    Ok(())
  }

  /// The armed coefficient-RD stack, if any (`EncoderConfig::coeff_rd_stack`).
  /// Disarmed on explicit-lossless configs (quantizer 0): the stack is a
  /// lossy-valuation posture; lossless semantics (WHT + qindex 0) must not
  /// see altered rounding or a coefficient descent.
  #[inline]
  pub(crate) fn coeff_rd_stack(&self) -> Option<crate::api::CoeffRdStack> {
    if self.config.quantizer == 0 {
      return None;
    }
    self.config.coeff_rd_stack
  }

  /// Effective flat quantizer rounding bias for `QuantizationContext::update`:
  /// the armed coefficient-RD stack's rounding overrides the standalone
  /// `quant_rounding_bias` knob (its sentinel 0 = keep the fitted Valin
  /// offsets — the un-gate-the-trellis-only decomposition arm); with the
  /// stack off this is exactly the standalone knob (byte-identical).
  #[inline]
  pub(crate) fn coeff_rounding_bias(&self) -> Option<u8> {
    match self.coeff_rd_stack() {
      Some(s) if s.rounding_bias == 0 => None,
      Some(s) => Some(s.rounding_bias),
      None => self.config.quant_rounding_bias,
    }
  }

  #[allow(clippy::erasing_op, clippy::identity_op)]
  /// # Panics
  ///
  /// - If the size of `T` does not match the sequence's bit depth
  pub fn new(config: Arc<EncoderConfig>, sequence: Arc<Sequence>) -> Self {
    assert!(
      sequence.bit_depth <= mem::size_of::<T>() * 8,
      "bit depth cannot fit into u8"
    );

    let (width, height) = (config.width, config.height);
    let frame_size_override_flag = width as u32 != sequence.max_frame_width
      || height as u32 != sequence.max_frame_height;

    let (render_width, render_height) = config.render_size();
    let render_and_frame_size_different =
      render_width != width || render_height != height;

    let use_reduced_tx_set = config.speed_settings.transform.reduced_tx_set;
    let use_tx_domain_distortion = config.tune == Tune::Psnr
      && config.speed_settings.transform.tx_domain_distortion;
    let use_tx_domain_rate = config.speed_settings.transform.tx_domain_rate;
    // QM-weighted RD distortion for Tune::Ssimulacra2 (the intent of
    // libaom's dist_metric=AOM_DIST_METRIC_QM_PSNR, adapted to this
    // encoder's Psychovisual pixel metric — measured 2026-07-03, zenavif
    // docs/RD_GAP_VS_LIBAOM.md "QM-weighted RD distortion"):
    // - `qm_dist_ratio`: scale the luma pixel distortion by the per-trial
    //   QM-weighted/unweighted tx-error ratio (train26 −1.40% median ssim2,
    //   better 16/23, butteraugli agreeing, ~1.01x encode time). The
    //   literal aom routing — forcing tx-domain distortion and weighting it
    //   — measured +4.5% median WORSE because it forfeits cdef_dist's
    //   activity masking; the weighting itself was −2.57% inside the
    //   tx-domain frame, hence this composition.
    // - `qm_weighted_trellis`: when the user-opt-in trellis runs under the
    //   tune, its coefficient distortion uses the same forward-QM weighting
    //   (get_coeff_dist analog; measured ≈0 ssim2 vs unweighted with softer
    //   butteraugli max, and it is the dequant-consistent metric). Running
    //   the trellis unconditionally under the tune measured +0.3..0.6%
    //   median and 1.66x encode time — NOT part of the tune.
    let qm_dist_ratio = config.tune == Tune::Ssimulacra2;
    let qm_dist_ratio_m = if qm_dist_ratio {
      ss2_qmdist_ratio_strength(config.width.max(config.height))
    } else {
      1.0
    };

    let w_in_b = 2 * config.width.align_power_of_two_and_shift(3); // MiCols, ((width+7)/8)<<3 >> MI_SIZE_LOG2
    let h_in_b = 2 * config.height.align_power_of_two_and_shift(3); // MiRows, ((height+7)/8)<<3 >> MI_SIZE_LOG2

    Self {
      width,
      height,
      render_width: render_width as u32,
      render_height: render_height as u32,
      frame_size_override_flag,
      render_and_frame_size_different,
      sb_width: width.align_power_of_two_and_shift(6),
      sb_height: height.align_power_of_two_and_shift(6),
      w_in_b,
      h_in_b,
      input_frameno: 0,
      order_hint: 0,
      show_frame: true,
      showable_frame: !sequence.reduced_still_picture_hdr,
      error_resilient: false,
      intra_only: true,
      allow_high_precision_mv: false,
      frame_type: FrameType::KEY,
      frame_to_show_map_idx: 0,
      use_reduced_tx_set,
      reference_mode: ReferenceMode::SINGLE,
      use_prev_frame_mvs: false,
      partition_range: config.speed_settings.partition.partition_range,
      globalmv_transformation_type: [GlobalMVMode::IDENTITY;
        INTER_REFS_PER_FRAME],
      num_tg: 1,
      large_scale_tile: false,
      disable_cdf_update: false,
      allow_screen_content_tools: sequence.force_screen_content_tools,
      force_integer_mv: 1,
      primary_ref_frame: PRIMARY_REF_NONE,
      refresh_frame_flags: ALL_REF_FRAMES_MASK,
      allow_intrabc: false,
      use_ref_frame_mvs: false,
      is_filter_switchable: false,
      is_motion_mode_switchable: false, // 0: only the SIMPLE motion mode will be used.
      disable_frame_end_update_cdf: sequence.reduced_still_picture_hdr,
      allow_warped_motion: false,
      cdef_search_method: CDEFSearchMethod::PickFromQ,
      cdef_damping: 3,
      cdef_bits: 0,
      cdef_y_strengths: [
        0 * 4 + 0,
        1 * 4 + 0,
        2 * 4 + 1,
        3 * 4 + 1,
        5 * 4 + 2,
        7 * 4 + 3,
        10 * 4 + 3,
        13 * 4 + 3,
      ],
      cdef_uv_strengths: [
        0 * 4 + 0,
        1 * 4 + 0,
        2 * 4 + 1,
        3 * 4 + 1,
        5 * 4 + 2,
        7 * 4 + 3,
        10 * 4 + 3,
        13 * 4 + 3,
      ],
      delta_q_present: false,
      delta_q_res_log2: 0,
      ref_frames: [0; INTER_REFS_PER_FRAME],
      ref_frame_sign_bias: [false; INTER_REFS_PER_FRAME],
      rec_buffer: ReferenceFramesSet::new(),
      base_q_idx: config.quantizer as u8,
      dc_delta_q: [0; 3],
      ac_delta_q: [0; 3],
      // Tune::Ssimulacra2 implies QM (with its own level curves), mirroring
      // libaom's handle_tuning() which forces enable_qm=1 for this tune.
      using_qmatrix: config.enable_qm || config.tune == Tune::Ssimulacra2,
      qm_level: [15; 3], // flat by default, set in set_quantizers()
      lambda: 0.0,
      dist_scale: Default::default(),
      me_lambda: 0.0,
      me_range_scale: 1,
      use_tx_domain_distortion,
      use_tx_domain_rate,
      qm_weighted_trellis: qm_dist_ratio,
      qm_dist_ratio,
      qm_dist_ratio_m,
      idx_in_group_output: 0,
      pyramid_level: 0,
      enable_early_exit: true,
      tx_mode_select: false,
      default_filter: FilterMode::REGULAR,
      cpu_feature_level: Default::default(),
      enable_segmentation: config.quantizer > 0
        && (config.enable_vaq
          || config.tune == Tune::StillImage
          || config.speed_settings.segmentation
            != SegmentationLevel::Disabled),
      enable_inter_txfm_split: config
        .speed_settings
        .transform
        .enable_inter_tx_split,
      t35_metadata: Box::new([]),
      frame_hints: None,
      sequence,
      config,
      coded_frame_data: None,
      #[cfg(feature = "stop")]
      stop: StopToken::new(
        how_far::SharedPulse::default(),
        Arc::new(EncodeProgress::default()),
      ),
    }
  }

  pub fn new_key_frame(
    config: Arc<EncoderConfig>, sequence: Arc<Sequence>,
    gop_input_frameno_start: u64, t35_metadata: Box<[T35]>,
    frame_hints: Option<Arc<crate::frame::FrameHints>>,
  ) -> Self {
    // In lossless mode (quantizer=0), only 4x4 WHT_WHT is used, no TX selection.
    // `tx_size_rdo()` is `rdo_tx_size_override` falling back to
    // `rdo_tx_decision` (None = byte-identical legacy coupling).
    let tx_mode_select =
      config.speed_settings.transform.tx_size_rdo() && config.quantizer > 0;
    let mut fi = Self::new(config, sequence);
    fi.input_frameno = gop_input_frameno_start;
    fi.tx_mode_select = tx_mode_select;
    fi.coded_frame_data = Some(CodedFrameData::new(&fi));
    fi.t35_metadata = t35_metadata;
    fi.frame_hints = frame_hints;
    fi
  }

  /// Returns the created `FrameInvariants`, or `None` if this should be
  /// a placeholder frame.
  pub(crate) fn new_inter_frame(
    previous_coded_fi: &Self, inter_cfg: &InterConfig,
    gop_input_frameno_start: u64, output_frameno_in_gop: u64,
    next_keyframe_input_frameno: u64, error_resilient: bool,
    t35_metadata: Box<[T35]>,
  ) -> Option<Self> {
    let input_frameno = inter_cfg
      .get_input_frameno(output_frameno_in_gop, gop_input_frameno_start);
    if input_frameno >= next_keyframe_input_frameno {
      // This is an invalid frame. We set it as a placeholder in the FI list.
      return None;
    }

    // We have this special thin clone method to avoid cloning the
    // quite large lookahead data for SEFs, when it is not needed.
    let mut fi = previous_coded_fi.clone_without_coded_data();
    fi.intra_only = false;
    // External per-SB hints are keyframe-scoped; never inherit them.
    fi.frame_hints = None;
    fi.force_integer_mv = 0; // note: should be 1 if fi.intra_only is true
    fi.idx_in_group_output =
      inter_cfg.get_idx_in_group_output(output_frameno_in_gop);
    fi.tx_mode_select = fi.enable_inter_txfm_split;

    let show_existing_frame =
      inter_cfg.get_show_existing_frame(fi.idx_in_group_output);
    if !show_existing_frame {
      fi.coded_frame_data.clone_from(&previous_coded_fi.coded_frame_data);
    }

    fi.order_hint =
      inter_cfg.get_order_hint(output_frameno_in_gop, fi.idx_in_group_output);

    fi.pyramid_level = inter_cfg.get_level(fi.idx_in_group_output);

    fi.frame_type = if (inter_cfg.switch_frame_interval > 0)
      && output_frameno_in_gop.is_multiple_of(inter_cfg.switch_frame_interval)
      && (fi.pyramid_level == 0)
    {
      FrameType::SWITCH
    } else {
      FrameType::INTER
    };
    fi.error_resilient =
      if fi.frame_type == FrameType::SWITCH { true } else { error_resilient };

    fi.frame_size_override_flag = if fi.frame_type == FrameType::SWITCH {
      true
    } else if fi.sequence.reduced_still_picture_hdr {
      false
    } else if fi.frame_type == FrameType::INTER
      && !fi.error_resilient
      && fi.render_and_frame_size_different
    {
      // force frame_size_with_refs() code path if render size != frame size
      true
    } else {
      fi.width as u32 != fi.sequence.max_frame_width
        || fi.height as u32 != fi.sequence.max_frame_height
    };

    // this is the slot that the current frame is going to be saved into
    let slot_idx = inter_cfg.get_slot_idx(fi.pyramid_level, fi.order_hint);
    fi.show_frame = inter_cfg.get_show_frame(fi.idx_in_group_output);
    fi.t35_metadata = if fi.show_frame { t35_metadata } else { Box::new([]) };
    fi.frame_to_show_map_idx = slot_idx;
    fi.refresh_frame_flags = if fi.frame_type == FrameType::SWITCH {
      ALL_REF_FRAMES_MASK
    } else if fi.is_show_existing_frame() {
      0
    } else {
      1 << slot_idx
    };

    let second_ref_frame =
      if fi.idx_in_group_output == 0 { LAST2_FRAME } else { ALTREF_FRAME };
    let ref_in_previous_group = LAST3_FRAME;

    // reuse probability estimates from previous frames only in top level frames
    fi.primary_ref_frame = if fi.error_resilient || (fi.pyramid_level > 2) {
      PRIMARY_REF_NONE
    } else {
      (ref_in_previous_group.to_index()) as u32
    };

    if fi.pyramid_level == 0 {
      // level 0 has no forward references
      // default to last P frame
      fi.ref_frames = [
        // calculations done relative to the slot_idx for this frame.
        // the last four frames can be found by subtracting from the current slot_idx
        // add 4 to prevent underflow
        // TODO: maybe use order_hint here like in get_slot_idx?
        // this is the previous P frame
        (slot_idx + 4 - 1) as u8 % 4
          ; INTER_REFS_PER_FRAME];
      if inter_cfg.multiref {
        // use the second-previous p frame as a second reference frame
        fi.ref_frames[second_ref_frame.to_index()] =
          (slot_idx + 4 - 2) as u8 % 4;
      }
    } else {
      debug_assert!(inter_cfg.multiref);

      // fill in defaults
      // default to backwards reference in lower level
      fi.ref_frames = [{
        let oh = fi.order_hint
          - (inter_cfg.group_input_len as u32 >> fi.pyramid_level);
        let lvl1 = pos_to_lvl(oh as u64, inter_cfg.pyramid_depth);
        if lvl1 == 0 {
          ((oh >> inter_cfg.pyramid_depth) % 4) as u8
        } else {
          3 + lvl1 as u8
        }
      }; INTER_REFS_PER_FRAME];
      // use forward reference in lower level as a second reference frame
      fi.ref_frames[second_ref_frame.to_index()] = {
        let oh = fi.order_hint
          + (inter_cfg.group_input_len as u32 >> fi.pyramid_level);
        let lvl2 = pos_to_lvl(oh as u64, inter_cfg.pyramid_depth);
        if lvl2 == 0 {
          ((oh >> inter_cfg.pyramid_depth) % 4) as u8
        } else {
          3 + lvl2 as u8
        }
      };
      // use a reference to the previous frame in the same level
      // (horizontally) as a third reference
      fi.ref_frames[ref_in_previous_group.to_index()] = slot_idx as u8;
    }

    fi.set_ref_frame_sign_bias();

    fi.reference_mode = if inter_cfg.multiref && fi.idx_in_group_output != 0 {
      ReferenceMode::SELECT
    } else {
      ReferenceMode::SINGLE
    };
    fi.input_frameno = input_frameno;
    fi.me_range_scale = (inter_cfg.group_input_len >> fi.pyramid_level) as u8;

    if fi.show_frame || fi.showable_frame {
      let cur_frame_time = fi.frame_timestamp();
      // Increment the film grain seed for the next frame
      if let Some(params) =
        Arc::make_mut(&mut fi.config).get_film_grain_mut_at(cur_frame_time)
      {
        params.random_seed = params.random_seed.wrapping_add(3248);
        if params.random_seed == 0 {
          params.random_seed = DEFAULT_GRAIN_SEED;
        }
      }
    }

    Some(fi)
  }

  pub fn is_show_existing_frame(&self) -> bool {
    self.coded_frame_data.is_none()
  }

  pub fn clone_without_coded_data(&self) -> Self {
    Self {
      coded_frame_data: None,
      // Keyframe-scoped; `new_inter_frame` clears it anyway.
      frame_hints: None,

      sequence: self.sequence.clone(),
      config: self.config.clone(),
      width: self.width,
      height: self.height,
      render_width: self.render_width,
      render_height: self.render_height,
      frame_size_override_flag: self.frame_size_override_flag,
      render_and_frame_size_different: self.render_and_frame_size_different,
      sb_width: self.sb_width,
      sb_height: self.sb_height,
      w_in_b: self.w_in_b,
      h_in_b: self.h_in_b,
      input_frameno: self.input_frameno,
      order_hint: self.order_hint,
      show_frame: self.show_frame,
      showable_frame: self.showable_frame,
      error_resilient: self.error_resilient,
      intra_only: self.intra_only,
      allow_high_precision_mv: self.allow_high_precision_mv,
      frame_type: self.frame_type,
      frame_to_show_map_idx: self.frame_to_show_map_idx,
      use_reduced_tx_set: self.use_reduced_tx_set,
      reference_mode: self.reference_mode,
      use_prev_frame_mvs: self.use_prev_frame_mvs,
      partition_range: self.partition_range,
      globalmv_transformation_type: self.globalmv_transformation_type,
      num_tg: self.num_tg,
      large_scale_tile: self.large_scale_tile,
      disable_cdf_update: self.disable_cdf_update,
      allow_screen_content_tools: self.allow_screen_content_tools,
      force_integer_mv: self.force_integer_mv,
      primary_ref_frame: self.primary_ref_frame,
      refresh_frame_flags: self.refresh_frame_flags,
      allow_intrabc: self.allow_intrabc,
      use_ref_frame_mvs: self.use_ref_frame_mvs,
      is_filter_switchable: self.is_filter_switchable,
      is_motion_mode_switchable: self.is_motion_mode_switchable,
      disable_frame_end_update_cdf: self.disable_frame_end_update_cdf,
      allow_warped_motion: self.allow_warped_motion,
      cdef_search_method: self.cdef_search_method,
      cdef_damping: self.cdef_damping,
      cdef_bits: self.cdef_bits,
      cdef_y_strengths: self.cdef_y_strengths,
      cdef_uv_strengths: self.cdef_uv_strengths,
      delta_q_present: self.delta_q_present,
      delta_q_res_log2: self.delta_q_res_log2,
      ref_frames: self.ref_frames,
      ref_frame_sign_bias: self.ref_frame_sign_bias,
      rec_buffer: self.rec_buffer.clone(),
      base_q_idx: self.base_q_idx,
      dc_delta_q: self.dc_delta_q,
      ac_delta_q: self.ac_delta_q,
      using_qmatrix: self.using_qmatrix,
      qm_level: self.qm_level,
      lambda: self.lambda,
      me_lambda: self.me_lambda,
      dist_scale: self.dist_scale,
      me_range_scale: self.me_range_scale,
      use_tx_domain_distortion: self.use_tx_domain_distortion,
      use_tx_domain_rate: self.use_tx_domain_rate,
      qm_weighted_trellis: self.qm_weighted_trellis,
      qm_dist_ratio: self.qm_dist_ratio,
      qm_dist_ratio_m: self.qm_dist_ratio_m,
      idx_in_group_output: self.idx_in_group_output,
      pyramid_level: self.pyramid_level,
      enable_early_exit: self.enable_early_exit,
      tx_mode_select: self.tx_mode_select,
      enable_inter_txfm_split: self.enable_inter_txfm_split,
      default_filter: self.default_filter,
      enable_segmentation: self.enable_segmentation,
      t35_metadata: self.t35_metadata.clone(),
      cpu_feature_level: self.cpu_feature_level,
      #[cfg(feature = "stop")]
      stop: self.stop.clone(),
    }
  }

  pub fn set_ref_frame_sign_bias(&mut self) {
    for i in 0..INTER_REFS_PER_FRAME {
      self.ref_frame_sign_bias[i] = if !self.sequence.enable_order_hint {
        false
      } else if let Some(ref rec) =
        self.rec_buffer.frames[self.ref_frames[i] as usize]
      {
        let hint = rec.order_hint;
        self.sequence.get_relative_dist(hint, self.order_hint) > 0
      } else {
        false
      };
    }
  }

  pub fn get_frame_subtype(&self) -> usize {
    if self.frame_type == FrameType::KEY {
      FRAME_SUBTYPE_I
    } else {
      FRAME_SUBTYPE_P + (self.pyramid_level as usize)
    }
  }

  fn pick_strength_from_q(&mut self, qps: &QuantizerParameters) {
    self.cdef_damping = 3 + (self.base_q_idx >> 6);
    let q = bexp64(qps.log_target_q + q57(QSCALE)) as f32;
    /* These coefficients were trained on libaom. */
    let (y_f1, y_f2, uv_f1, uv_f2) = if !self.intra_only {
      (
        poly2(q, -0.0000023593946_f32, 0.0068615186_f32, 0.02709886_f32, 15),
        poly2(q, -0.00000057629734_f32, 0.0013993345_f32, 0.03831067_f32, 3),
        poly2(q, -0.0000007095069_f32, 0.0034628846_f32, 0.00887099_f32, 15),
        poly2(q, 0.00000023874085_f32, 0.00028223585_f32, 0.05576307_f32, 3),
      )
    } else {
      (
        poly2(q, 0.0000033731974_f32, 0.008070594_f32, 0.0187634_f32, 15),
        poly2(q, 0.0000029167343_f32, 0.0027798624_f32, 0.0079405_f32, 3),
        poly2(q, -0.0000130790995_f32, 0.012892405_f32, -0.00748388_f32, 15),
        poly2(q, 0.0000032651783_f32, 0.00035520183_f32, 0.00228092_f32, 3),
      )
    };
    let y_strength = (y_f1 * CDEF_SEC_STRENGTHS as i32 + y_f2) as u8;
    let uv_strength = (uv_f1 * CDEF_SEC_STRENGTHS as i32 + uv_f2) as u8;

    // For still images, reduce CDEF strength to preserve detail.
    // At high quality (low q), CDEF blurring is perceptually harmful.
    // Scale factor: 0.5 at q=0, ramping to 1.0 at q=200+.
    if self.config.tune == Tune::StillImage {
      let scale = 0.5 + 0.5 * (self.base_q_idx as f32 / 200.0).min(1.0);
      self.cdef_y_strengths[0] = (y_strength as f32 * scale) as u8;
      self.cdef_uv_strengths[0] = (uv_strength as f32 * scale) as u8;
    } else {
      self.cdef_y_strengths[0] = y_strength;
      self.cdef_uv_strengths[0] = uv_strength;
    }
  }

  /// Returns true when the frame is coded in lossless mode (base_q_idx == 0
  /// with no delta-q offsets). In lossless mode, only WHT_WHT 4x4 transforms
  /// are used and all loop filters are disabled.
  pub fn is_lossless(&self) -> bool {
    self.base_q_idx == 0
      && self.dc_delta_q.iter().all(|&d| d == 0)
      && self.ac_delta_q.iter().all(|&d| d == 0)
  }

  /// Frame-header loop-filter `sharpness` schedule (AV1 5.9.11). Nonzero
  /// sharpness clamps the deblock filter's "inside" threshold (spec
  /// 7.14.4) so strong edges are filtered less — preserving perceived
  /// sharpness at the cost of more visible blocking as quality drops,
  /// which is why the schedule backs off with rising base_q_idx.
  pub fn lf_sharpness(&self) -> u8 {
    match self.config.tune {
      // For still images and the ssimulacra2 tune, increase deblocking
      // sharpness to preserve edges, backing off as quality drops. For
      // Tune::Ssimulacra2 this schedule won the 4-arm zenrav1e#30 item-1
      // A/B (vs sharpness 0, aom's constant 7, and tune-IQ's {7,1,0}
      // qindex clamp): ssim2 BD -0.43% median (19/24) on train26 and
      // -0.67% (16/19 photos) on the legacy corpus, with both butteraugli
      // norms far inside the metric-gaming veto. aom ships constant 7 for
      // its SS2/IQ/allintra modes (picklpf.c:220-231); on zenrav1e the
      // backed-off schedule matched const-7 on ssim2 with less butteraugli
      // cost. Record: zenavif benchmarks/rd_gap_lfsharp_2026-07-03.tsv.
      Tune::StillImage | Tune::Ssimulacra2 => {
        if self.base_q_idx < 80 {
          7 // High quality: maximum edge preservation
        } else if self.base_q_idx < 160 {
          5
        } else {
          3
        }
      }
      _ => 0,
    }
  }

  pub fn set_quantizers(&mut self, qps: &QuantizerParameters) {
    self.base_q_idx = qps.ac_qi[0];
    let base_q_idx = self.base_q_idx as i32;
    for pi in 0..3 {
      self.dc_delta_q[pi] = (qps.dc_qi[pi] as i32 - base_q_idx) as i8;
      self.ac_delta_q[pi] = (qps.ac_qi[pi] as i32 - base_q_idx) as i8;
    }
    self.lambda =
      qps.lambda * ((1 << (2 * (self.sequence.bit_depth - 8))) as f64);
    // NOTE (measured 2026-07-02, dropped): aom's `av1_compute_rd_mult`
    // all-intra weight for TUNE_SSIMULACRA2/TUNE_IQ (rd.c at rev 632172a4;
    // λ × up to 200/128 at qindex ≤ 159, ramping to 1 at 255) was ported
    // here and A/B-measured on the zenavif rd_gap harness: BD-rate
    // +4.41% median ssim2 (worse on 22/22 images), +3.36% butteraugli
    // 3-norm. aom's rdmult is calibrated against its own distortion
    // pipeline; zenrav1e's λ is Daala-derived and already balanced against
    // the activity-masked cdef_dist metric, so the extra rate penalty only
    // starves quality. Not part of Tune::Ssimulacra2.
    self.me_lambda = self.lambda.sqrt();
    self.dist_scale = qps.dist_scale.map(DistortionScale::from);

    // Tune::Ssimulacra2: per-superblock delta-q "Variance Boost" (libaom's
    // DELTA_Q_VARIANCE_BOOST, the tune's companion allocation mechanism) —
    // flat / fine-gradient superblocks get a finer quantizer through real
    // per-SB delta_q syntax. Segmentation's k-means ALT_Q channel is
    // replaced while the boost is active: it allocates by the same variance
    // signal, and stacking the two double-boosts flats (+1.92% ssim2
    // BD-rate through the segmentation channel, and the keep-segmentation
    // arm of the strength fit was butteraugli-vetoed at max +5.4%;
    // 2026-07-02).
    self.delta_q_present = false;
    self.delta_q_res_log2 = 0;
    if self.config.tune == Tune::Ssimulacra2
      && self.base_q_idx > 0
      && (self.frame_type == FrameType::KEY || self.intra_only)
    {
      let base_q_idx = self.base_q_idx;
      let bit_depth = self.sequence.bit_depth;
      // Per-image/A-B override of the fitted strength constant + the
      // optional deep-flat ramp (both default None = byte-identical).
      // Some(0.0) without a ramp disables the boost outright — identical
      // to the historical strength-0 sweep arm (no delta-q coded,
      // segmentation stays on).
      let strength = self
        .config
        .variance_boost_strength
        .unwrap_or(DELTAQ_VARIANCE_BOOST_STRENGTH);
      let deep = self.config.variance_boost_deep;
      if let Some(cfd) = self.coded_frame_data.as_mut()
        && (strength > 0.0 || deep.is_some())
      {
        cfd.compute_variance_boost_sb_qindex(
          strength, deep, base_q_idx, bit_depth,
        );
        if !cfd.sb_qindex.is_empty() {
          self.delta_q_present = true;
          self.delta_q_res_log2 = variance_boost_delta_q_res_log2(base_q_idx);
          self.enable_segmentation = false;
        }
      }
    }

    // External FrameHints: per-superblock AC quantizer scaling through the
    // same per-SB delta-q machinery (the closed-loop channel — e.g. a
    // butteraugli-diffmap-guided second pass computes the map from a first
    // encode; the encoder itself stays metric-free). Composes on top of the
    // Variance Boost map when the tune filled one. Segmentation is disabled
    // when the hints activate delta-q, mirroring the boost path (the k-means
    // ALT_Q channel would double-allocate against the external map, the same
    // stacking regression measured for the boost — and the seg+delta-q
    // composed qindex path is deliberately not exercised until validated).
    if self.base_q_idx > 0
      && (self.frame_type == FrameType::KEY || self.intra_only)
      && let Some(hints) = self.frame_hints.clone()
      && let Some(scale_map) = hints.sb_q_scale.as_deref()
    {
      let base_q_idx = self.base_q_idx;
      let bit_depth = self.sequence.bit_depth;
      if let Some(cfd) = self.coded_frame_data.as_mut()
        && cfd.apply_sb_q_scale_hints(scale_map, base_q_idx, bit_depth)
      {
        self.delta_q_present = true;
        self.delta_q_res_log2 = variance_boost_delta_q_res_log2(base_q_idx);
        self.enable_segmentation = false;
      }
    }

    // Tune::Ssimulacra2 + `ssim_rdmult_strength`: per-16×16 ssim-rdmult λ
    // scaling factors (libaom's `av1_set_mb_ssim_rdmult_scaling`, the (a2)
    // mechanism of the tune study — default-off A/B knob). Purely
    // encoder-internal (per-block RD rate weighting; no syntax change).
    if self.config.tune == Tune::Ssimulacra2
      && let Some(strength) = self.config.ssim_rdmult_strength
      && strength > 0.0
    {
      let bit_depth = self.sequence.bit_depth;
      if let Some(cfd) = self.coded_frame_data.as_mut() {
        cfd.compute_ssim_rdmult_factors(strength, bit_depth);
      }
    } else if let Some(cfd) = self.coded_frame_data.as_mut()
      && !cfd.ssim_rdmult_factors.is_empty()
    {
      cfd.ssim_rdmult_factors = Box::default();
    }

    // Select QM levels based on quantizer index (all-intra heuristic from libaom).
    // AV1 spec 6.8.11: if CodedLossless == 1, using_qmatrix MUST be 0. Signaling
    // QM with a coded-lossless frame produces a non-conformant bitstream.
    if self.using_qmatrix {
      if self.is_lossless() {
        // Lossless cannot signal QM per spec.
        self.using_qmatrix = false;
        self.qm_level = [15; 3];
      } else if self.config.tune == Tune::Ssimulacra2 {
        // libaom TUNE_SSIMULACRA2 QM curves (av1_quantize.c
        // `av1_set_quantizer` at rev 632172a4): luma follows the
        // ssimulacra2-specific curve on the base qindex; chroma follows the
        // 4:4:4 curve (Cs444) or the all-intra curve (other subsampling),
        // evaluated at the *chroma* qindex (base + chroma AC delta-q).
        let luma_level = qm_level_for_qindex_luma_ssimulacra2(self.base_q_idx);
        let chroma_qi = |pi: usize| {
          (self.base_q_idx as i32 + self.ac_delta_q[pi] as i32).clamp(0, 255)
            as u8
        };
        let chroma_level = |qi: u8| {
          if self.sequence.chroma_sampling == ChromaSampling::Cs444 {
            qm_level_for_qindex_444_chroma_ssimulacra2(qi)
          } else {
            qm_level_for_qindex_allintra(qi)
          }
        };
        self.qm_level =
          [luma_level, chroma_level(chroma_qi(1)), chroma_level(chroma_qi(2))];
      } else {
        let qi = self.base_q_idx;
        let luma_level = qm_level_for_qindex(qi);
        // Chroma uses one level flatter (higher) than luma
        let chroma_level = (luma_level + 1).min(15);
        self.qm_level = [luma_level, chroma_level, chroma_level];
        // If every plane ended up at level 15 (identity), the frame would
        // signal `using_qmatrix=1` while applying no QM. Some decoders refuse
        // this configuration even though AV1 5.9.12 permits the levels in
        // the abstract; the spec also makes the flag pure overhead in this
        // case. Drop it so the bitstream matches a plain QM-off frame.
        if self.qm_level.iter().all(|&l| l >= 15) {
          self.using_qmatrix = false;
        }
      }
    }

    match self.cdef_search_method {
      CDEFSearchMethod::PickFromQ => {
        self.pick_strength_from_q(qps);
      }
      // TODO: implement FastSearch and FullSearch
      _ => unreachable!(),
    }
  }

  #[inline(always)]
  pub fn sb_size_log2(&self) -> usize {
    self.sequence.tiling.sb_size_log2
  }

  pub fn film_grain_params(&self) -> Option<&GrainTableSegment> {
    if !(self.show_frame || self.showable_frame) {
      return None;
    }
    let cur_frame_time = self.frame_timestamp();
    self.config.get_film_grain_at(cur_frame_time)
  }

  pub fn frame_timestamp(&self) -> u64 {
    // I don't know why this is the base unit for a timestamp but it is. 1/10000000 of a second.
    const TIMESTAMP_BASE_UNIT: u64 = 10_000_000;

    self.input_frameno * TIMESTAMP_BASE_UNIT * self.sequence.time_base.num
      / self.sequence.time_base.den
  }
}

impl<T: Pixel> fmt::Display for FrameInvariants<T> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "Input Frame {} - {}", self.input_frameno, self.frame_type)
  }
}

/// # Errors
///
/// - If the frame packet cannot be written to
pub fn write_temporal_delimiter(packet: &mut dyn io::Write) -> io::Result<()> {
  packet.write_all(&TEMPORAL_DELIMITER)?;
  Ok(())
}

fn write_key_frame_obus<T: Pixel>(
  packet: &mut dyn io::Write, fi: &FrameInvariants<T>, obu_extension: u32,
) -> io::Result<()> {
  let mut buf1 = Vec::new();
  let mut buf2 = Vec::new();
  {
    let mut bw2 = BitWriter::endian(&mut buf2, BigEndian);
    bw2.write_sequence_header_obu(fi)?;
    bw2.write_bit(true)?; // trailing bit
    bw2.byte_align()?;
  }

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_obu_header(ObuType::OBU_SEQUENCE_HEADER, obu_extension)?;
  }
  packet.write_all(&buf1).unwrap();
  buf1.clear();

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_uleb128(buf2.len() as u64)?;
  }

  packet.write_all(&buf1).unwrap();
  buf1.clear();

  packet.write_all(&buf2).unwrap();
  buf2.clear();

  if fi.sequence.content_light.is_some() {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_sequence_metadata_obu(
      ObuMetaType::OBU_META_HDR_CLL,
      &fi.sequence,
    )?;
    packet.write_all(&buf1).unwrap();
    buf1.clear();
  }

  if fi.sequence.mastering_display.is_some() {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_sequence_metadata_obu(
      ObuMetaType::OBU_META_HDR_MDCV,
      &fi.sequence,
    )?;
    packet.write_all(&buf1).unwrap();
    buf1.clear();
  }

  Ok(())
}

/// Write into `dst` the difference between the blocks at `src1` and `src2`
fn diff<T: Pixel>(
  dst: &mut [MaybeUninit<i16>], src1: &PlaneRegion<'_, T>,
  src2: &PlaneRegion<'_, T>,
) {
  debug_assert!(dst.len().is_multiple_of(src1.rect().width));
  debug_assert_eq!(src1.rows_iter().count(), src1.rect().height);

  let width = src1.rect().width;
  let height = src1.rect().height;

  if width == 0
    || width != src2.rect().width
    || height == 0
    || src1.rows_iter().len() != src2.rows_iter().len()
  {
    debug_assert!(false);
    return;
  }

  for ((l, s1), s2) in
    dst.chunks_exact_mut(width).zip(src1.rows_iter()).zip(src2.rows_iter())
  {
    for ((r, v1), v2) in l.iter_mut().zip(s1).zip(s2) {
      r.write(i16::cast_from(*v1) - i16::cast_from(*v2));
    }
  }
}

fn get_qidx<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, cw: &ContextWriter,
  tile_bo: TileBlockOffset,
) -> u8 {
  // With per-SB delta-q, the superblock's reconstructed qindex replaces the
  // frame base as the starting point; the decoder composes exactly the same
  // way (`CurrentQIndex`, then the segment ALT_Q delta on top — AV1 spec
  // 7.12.2 / dav1d `init_quant_tables`).
  let mut qidx = if fi.delta_q_present { ts.sb_qindex } else { fi.base_q_idx };
  let sidx = cw.bc.blocks[tile_bo].segmentation_idx as usize;
  if ts.segmentation.features[sidx][SegLvl::SEG_LVL_ALT_Q as usize] {
    let delta = ts.segmentation.data[sidx][SegLvl::SEG_LVL_ALT_Q as usize];
    qidx = clamp((qidx as i16) + delta, 0, 255) as u8;
  }
  qidx
}

/// Chooses the coded per-SB delta-q for one superblock: quantizes
/// `target_qidx − predictor` to `delta_q_res` granularity (libaom's
/// deadzone rounding, `av1_adjust_q_from_delta_q_res`) and returns
/// `(delta_units, reconstructed_qindex)`, where `reconstructed_qindex` is
/// exactly what a decoder computes from the coded `delta_units` — always
/// in `[1, 255]` without relying on the decoder's clamp.
fn select_sb_delta_q(
  target_qidx: u8, predictor: u8, res_log2: u8,
) -> (i32, u8) {
  let step = 1i32 << res_log2;
  let raw = target_qidx.max(1) as i32 - predictor as i32;
  let sign = if raw < 0 { -1 } else { 1 };
  // Deadzone-rounded magnitude, in whole steps (matches libaom).
  let mut units = ((raw.abs() + step / 4) & !(step - 1)) / step;
  let mut qidx = predictor as i32 + sign * units * step;
  // The rounding can overshoot past the valid range by at most one step;
  // shrink rather than letting the decoder clamp (which would desync the
  // encoder's predictor bookkeeping from the decoder's).
  while !(1..=255).contains(&qidx) && units > 0 {
    units -= 1;
    qidx = predictor as i32 + sign * units * step;
  }
  debug_assert!((1..=255).contains(&qidx));
  (sign * units, qidx as u8)
}

/// Fills a rectangular region of a recon plane from a palette color index
/// map (rav1d: `pal_pred`): each destination pixel becomes the palette color
/// selected by the co-located map entry. `(x0, y0)` locate the region inside
/// the map, whose row stride is `map_stride`. Used for the luma plane with
/// the luma palette, and for each chroma plane with its channel of the joint
/// UV palette (the two chroma planes share one map).
fn fill_palette_prediction<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, colors: &[u16], map: &[u8],
  map_stride: usize, x0: usize, y0: usize, w: usize, h: usize,
) {
  debug_assert!(x0 + w <= map_stride);
  debug_assert!(map.len() >= (y0 + h) * map_stride);
  for (y, dst_row) in dst.rows_iter_mut().take(h).enumerate() {
    let map_row = &map[(y0 + y) * map_stride + x0..][..w];
    for (dst_px, &idx) in dst_row.iter_mut().zip(map_row.iter()) {
      *dst_px = T::cast_from(colors[idx as usize]);
    }
  }
}

/// For a transform block,
/// predict, transform, quantize, write coefficients to a bitstream,
/// dequantize, inverse-transform.
///
/// # Panics
///
/// - If the block size is invalid for subsampling
/// - If a tx type other than DCT is used for 64x64 blocks
pub fn encode_tx_block<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>,
  ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter,
  w: &mut W,
  p: usize,
  // Offset in the luma plane of the partition enclosing this block.
  tile_partition_bo: TileBlockOffset,
  // tx block position within a partition, unit: tx block number
  bx: usize,
  by: usize,
  // Offset in the luma plane where this tx block is colocated. Note that for
  // a chroma block, this offset might be outside of the current partition.
  // For example in 4:2:0, four 4x4 luma partitions share one 4x4 chroma block,
  // this block is part of the last 4x4 partition, but its `tx_bo` offset
  // matches the offset of the first 4x4 partition.
  tx_bo: TileBlockOffset,
  mode: PredictionMode,
  tx_size: TxSize,
  tx_type: TxType,
  bsize: BlockSize,
  po: PlaneOffset,
  skip: bool,
  qidx: u8,
  ac: &[i16],
  pred_intra_param: IntraParam,
  rdo_type: RDOType,
  need_recon_pixel: bool,
  use_filter_intra: bool,
  filter_intra_mode: FilterIntraMode,
  // Luma palette for the enclosing partition: plane 0 predicts by palette
  // lookup (no intra edges) and the residual path is unchanged.
  palette: Option<&PaletteData>,
  // Chroma (UV) palette for the enclosing partition: planes 1 and 2
  // predict from their channel of the joint palette via the shared map.
  palette_uv: Option<&PaletteUvData>,
  // The `PartitionType` that produced this block from its immediate parent
  // (mirrors libaom's `mbmi->partition`; zenrav1e#27) -- selects the
  // VERT_A/VERT_B traversal-order tables in has_top_right/has_bottom_left.
  // Threaded as an explicit parameter (NOT read from `cw.bc.blocks`, which
  // is deliberately rollback-unprotected side state: RDO trial paths that
  // call write_tx_blocks/write_tx_tree directly would read a stale value
  // left by a previous, rolled-back trial at different geometry -- e.g. an
  // impossible (VERT_B, BLOCK_16X8) pair indexing an empty vert table).
  partition: PartitionType,
) -> (bool, ScaledDistortion) {
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[p].cfg;
  let tile_rect = ts.tile_rect().decimated(xdec, ydec);
  let area = Area::BlockRect {
    bo: tx_bo.0,
    width: tx_size.width(),
    height: tx_size.height(),
  };

  if tx_bo.0.x >= ts.mi_width || tx_bo.0.y >= ts.mi_height {
    return (false, ScaledDistortion::zero());
  }

  debug_assert!(tx_bo.0.x < ts.mi_width);
  debug_assert!(tx_bo.0.y < ts.mi_height);

  debug_assert!(
    tx_size.sqr() <= TxSize::TX_32X32 || tx_type == TxType::DCT_DCT
  );

  let plane_bsize = bsize.subsampled_size(xdec, ydec).unwrap();

  debug_assert!(
    p != 0
      || !mode.is_intra()
      || tx_size.block_size() == plane_bsize
      || need_recon_pixel,
    "mode.is_intra()={:#?}, plane={:#?}, tx_size.block_size()={:#?}, plane_bsize={:#?}, need_recon_pixel={:#?}",
    mode.is_intra(),
    p,
    tx_size.block_size(),
    plane_bsize,
    need_recon_pixel
  );

  let ief_params = if mode.is_directional()
    && fi.sequence.enable_intra_edge_filter
  {
    let (plane_xdec, plane_ydec) = if p == 0 { (0, 0) } else { (xdec, ydec) };
    let above_block_info =
      ts.above_block_info(tile_partition_bo, plane_xdec, plane_ydec);
    let left_block_info =
      ts.left_block_info(tile_partition_bo, plane_xdec, plane_ydec);
    Some(IntraEdgeFilterParameters::new(p, above_block_info, left_block_info))
  } else {
    None
  };

  let frame_bo = ts.to_frame_block_offset(tx_bo);
  let partition_frame_bo = ts.to_frame_block_offset(tile_partition_bo);
  let rec = &mut ts.rec.planes[p];

  if mode.is_intra()
    && p == 0
    && let Some(pal) = palette
  {
    // Palette prediction replaces intra prediction for luma: fill this tx
    // block's region from the color index map (rav1d: `pal_pred`). No
    // intra edges are involved, and the residual path below is unchanged.
    let x0 = (tx_bo.0.x - tile_partition_bo.0.x) << MI_SIZE_LOG2;
    let y0 = (tx_bo.0.y - tile_partition_bo.0.y) << MI_SIZE_LOG2;
    fill_palette_prediction(
      &mut rec.subregion_mut(area),
      &pal.colors,
      &pal.map,
      bsize.width(),
      x0,
      y0,
      tx_size.width(),
      tx_size.height(),
    );
  } else if mode.is_intra()
    && p > 0
    && let Some(pal_uv) = palette_uv
  {
    // Chroma palette prediction: both chroma planes share one index map
    // over the chroma block; plane 1 takes the U colors, plane 2 the V
    // colors (rav1d: `pal_pred` per plane with `pal[1]` / `pal[2]`). The
    // tx block's position inside the chroma block comes from the plane
    // offsets, which already carry the 4:2:0 merged-block rounding.
    let plane_bsize = bsize
      .subsampled_size(xdec, ydec)
      .expect("chroma palette requires a subsampable block size");
    let partition_po = tile_partition_bo.plane_offset(&ts.input.planes[p].cfg);
    debug_assert!(po.x >= partition_po.x && po.y >= partition_po.y);
    let x0 = (po.x - partition_po.x) as usize;
    let y0 = (po.y - partition_po.y) as usize;
    let colors = if p == 1 { &pal_uv.colors_u } else { &pal_uv.colors_v };
    fill_palette_prediction(
      &mut rec.subregion_mut(area),
      colors,
      &pal_uv.map,
      plane_bsize.width(),
      x0,
      y0,
      tx_size.width(),
      tx_size.height(),
    );
  } else if mode.is_intra() {
    let bit_depth = fi.sequence.bit_depth;
    let mut edge_buf = Aligned::uninit_array();
    let edge_buf = get_intra_edges(
      &mut edge_buf,
      &rec.as_const(),
      tile_partition_bo,
      bx,
      by,
      bsize,
      po,
      tx_size,
      bit_depth,
      Some(mode),
      fi.sequence.enable_intra_edge_filter,
      pred_intra_param,
      partition,
      use_filter_intra && p == 0,
    );

    if use_filter_intra && p == 0 {
      pred_filter_intra(
        &mut rec.subregion_mut(area),
        &edge_buf,
        tx_size,
        filter_intra_mode,
        bit_depth,
      );
    } else {
      mode.predict_intra(
        tile_rect,
        &mut rec.subregion_mut(area),
        tx_size,
        bit_depth,
        ac,
        pred_intra_param,
        ief_params,
        &edge_buf,
        fi.cpu_feature_level,
      );
    }
  }

  if skip {
    return (false, ScaledDistortion::zero());
  }

  let coded_tx_area = av1_get_coded_tx_size(tx_size).area();
  let mut residual = Aligned::<[MaybeUninit<i16>; 64 * 64]>::uninit_array();
  let mut coeffs = Aligned::<[MaybeUninit<T::Coeff>; 64 * 64]>::uninit_array();
  let mut qcoeffs =
    Aligned::<[MaybeUninit<T::Coeff>; 32 * 32]>::uninit_array();
  let mut rcoeffs =
    Aligned::<[MaybeUninit<T::Coeff>; 32 * 32]>::uninit_array();
  let residual = &mut residual.data[..tx_size.area()];
  let coeffs = &mut coeffs.data[..tx_size.area()];
  let qcoeffs = init_slice_repeat_mut(
    &mut qcoeffs.data[..coded_tx_area],
    T::Coeff::cast_from(0),
  );
  let rcoeffs = &mut rcoeffs.data[..coded_tx_area];

  let (visible_tx_w, visible_tx_h) = clip_visible_bsize(
    (fi.width + xdec) >> xdec,
    (fi.height + ydec) >> ydec,
    tx_size.block_size(),
    (frame_bo.0.x << MI_SIZE_LOG2) >> xdec,
    (frame_bo.0.y << MI_SIZE_LOG2) >> ydec,
  );

  if visible_tx_w != 0 && visible_tx_h != 0 {
    diff(
      residual,
      &ts.input_tile.planes[p].subregion(area),
      &rec.subregion(area),
    );
  } else {
    residual.fill(MaybeUninit::new(0));
  }
  // SAFETY: `diff()` inits `tx_size.area()` elements when it matches size of `subregion(area)`
  let residual = unsafe { slice_assume_init_mut(residual) };

  forward_transform(
    residual,
    coeffs,
    tx_size.width(),
    tx_size,
    tx_type,
    fi.sequence.bit_depth,
    fi.cpu_feature_level,
  );
  // SAFETY: forward_transform initialized coeffs
  let coeffs = unsafe { slice_assume_init_mut(coeffs) };

  // Look up QM table if enabled and applicable.
  // QM is not applied for identity transforms (IDTX, V_DCT, H_DCT).
  let qm = if fi.using_qmatrix && (tx_type as usize) < TxType::IDTX as usize {
    let plane_type = if p == 0 { 0 } else { 1 };
    crate::quantize::qm_tables::qm_table(fi.qm_level[p], plane_type, tx_size)
  } else {
    None
  };
  let eob = ts.qc.quantize_with_qm(coeffs, qcoeffs, tx_size, tx_type, qm);
  // NOTE (measured 2026-07-02): forcing the trellis on for Tune::Ssimulacra2
  // (libaom's tune runs it with rdmult/32 via sharpness=7) was A/B-measured
  // at lambda x0.25 and x1.0 on the zenavif rd_gap harness: +0.01% and
  // +0.21% median ssim2 BD-rate respectively, with butteraugli agreeing.
  // Re-measured 2026-07-03 with QM-weighted trellis distortion: still
  // +0.3..0.6% median at 1.66x encode time. Not part of the tune;
  // `enable_trellis` stays a plain user opt-in. When it IS enabled under
  // the tune, `fi.qm_weighted_trellis` weights its coefficient distortion
  // consistently with QM dequant (≈0 ssim2 vs unweighted, softer
  // butteraugli max).
  //
  // NOTE (COEFF_RD_STACK, 2026-07-05): those two measurements were HALF-
  // stacks — the trellis ran over dead-zone-quantized input (and was
  // hard-disabled below ~Q80 by its ac_quant gate). `coeff_rd_stack` arms
  // the composed aom posture instead: flat 0.5-rounding INTO an always-on
  // scaled-lambda trellis (zenavif docs/COEFF_RD_STACK.md).
  let coeff_stack = fi.coeff_rd_stack();
  let eob = if (fi.config.enable_trellis || coeff_stack.is_some()) && eob > 1 {
    let plane_type = if p == 0 { 0 } else { 1 };
    crate::quantize::trellis::optimize(
      qcoeffs,
      coeffs,
      &ts.qc,
      tx_size,
      tx_type,
      // The trellis λ follows the enclosing coding block's effective λ
      // (per-16×16 ssim-rdmult scale when armed — libaom's trellis uses
      // the same x->rdmult the block RDO does; exact ×1.0 when off).
      fi.lambda * ssim_rdmult_scale(fi, partition_frame_bo, bsize),
      qm,
      fi.qm_weighted_trellis,
      eob,
      &*cw.fc,
      plane_type,
      coeff_stack.map(|s| crate::quantize::trellis::StackPosture {
        lambda_scale: s.trellis_lambda_scale,
        preserve_guards: s.preserve_guards,
        tu_zero_out: s.tu_zero_out,
      }),
    )
  } else {
    eob
  };

  let has_coeff = if need_recon_pixel || rdo_type.needs_coeff_rate() {
    debug_assert!((((fi.w_in_b - frame_bo.0.x) << MI_SIZE_LOG2) >> xdec) >= 4);
    debug_assert!((((fi.h_in_b - frame_bo.0.y) << MI_SIZE_LOG2) >> ydec) >= 4);
    let frame_clipped_txw: usize =
      (((fi.w_in_b - frame_bo.0.x) << MI_SIZE_LOG2) >> xdec)
        .min(tx_size.width());
    let frame_clipped_txh: usize =
      (((fi.h_in_b - frame_bo.0.y) << MI_SIZE_LOG2) >> ydec)
        .min(tx_size.height());

    cw.write_coeffs_lv_map(
      w,
      p,
      tx_bo,
      qcoeffs,
      eob,
      mode,
      tx_size,
      tx_type,
      plane_bsize,
      xdec,
      ydec,
      fi.use_reduced_tx_set,
      frame_clipped_txw,
      frame_clipped_txh,
      use_filter_intra,
      filter_intra_mode,
    )
  } else {
    true
  };

  // Reconstruct
  crate::quantize::rust::dequantize_with_qm(
    qidx,
    qcoeffs,
    eob,
    rcoeffs,
    tx_size,
    fi.sequence.bit_depth,
    fi.dc_delta_q[p],
    fi.ac_delta_q[p],
    fi.cpu_feature_level,
    qm,
  );
  // SAFETY: dequantize initialized rcoeffs
  let rcoeffs = unsafe { slice_assume_init_mut(rcoeffs) };

  // QM ratio composition (`fi.qm_dist_ratio`): accumulate this TX's
  // QM-weighted and unweighted transform-domain error into the trial's
  // luma accumulators (reset at `encode_block_post_cdef` entry; consumed
  // by `compute_distortion`). Runs on the pixel-domain distortion path, so
  // it must not depend on `rdo_type.needs_tx_dist()`. Identity-transform
  // TXs (`qm == None` — QM never applies to them) contribute equally to
  // both sides, i.e. a neutral blend weight. The visible-area gate matches
  // the tx-dist path: fully-invisible TXs carry no distortion.
  if fi.qm_dist_ratio && p == 0 && visible_tx_w != 0 && visible_tx_h != 0 {
    use crate::quantize::qm_tables::{AOM_QM_BITS, QM_FWD_WEIGHT};
    const ROUND: i64 = 1 << (2 * AOM_QM_BITS - 1);
    let mut wsum = 0u64;
    let mut usum = 0u64;
    match qm {
      Some(qm_tbl) => {
        let tail_wt = QM_FWD_WEIGHT[qm_tbl[qm_tbl.len() - 1] as usize] as i64;
        for ((&a, &b), &iwt) in
          coeffs.iter().zip(rcoeffs.iter()).zip(qm_tbl.iter())
        {
          let c = (i32::cast_from(a) - i32::cast_from(b)) as i64;
          usum += (c * c) as u64;
          let cw = c * QM_FWD_WEIGHT[iwt as usize] as i64;
          wsum += ((cw * cw + ROUND) >> (2 * AOM_QM_BITS)) as u64;
        }
        for &a in &coeffs[rcoeffs.len()..] {
          let c = i32::cast_from(a) as i64;
          usum += (c * c) as u64;
          let cw = c * tail_wt;
          wsum += ((cw * cw + ROUND) >> (2 * AOM_QM_BITS)) as u64;
        }
      }
      None => {
        for (&a, &b) in coeffs.iter().zip(rcoeffs.iter()) {
          let c = (i32::cast_from(a) - i32::cast_from(b)) as i64;
          usum += (c * c) as u64;
        }
        for &a in &coeffs[rcoeffs.len()..] {
          let c = i32::cast_from(a) as i64;
          usum += (c * c) as u64;
        }
        wsum = usum;
      }
    }
    ts.qm_ratio_w += wsum;
    ts.qm_ratio_u += usum;
  }

  if eob == 0 {
    // All zero coefficients is a no-op
  } else if !fi.use_tx_domain_distortion || need_recon_pixel {
    inverse_transform_add(
      rcoeffs,
      &mut rec.subregion_mut(area),
      eob,
      tx_size,
      tx_type,
      fi.sequence.bit_depth,
      fi.cpu_feature_level,
    );
  }

  let tx_dist =
    if rdo_type.needs_tx_dist() && visible_tx_w != 0 && visible_tx_h != 0 {
      // Store tx-domain distortion of this block
      // rcoeffs above 32 rows/cols aren't held in the array, because they are
      // always 0. The first 32x32 is stored first in coeffs so we can iterate
      // over coeffs and rcoeffs for the first 32 rows/cols. For the
      // coefficients above 32 rows/cols, we iterate over the rest of coeffs
      // with the assumption that rcoeff coefficients are zero.
      //
      // NOTE (measured 2026-07-03): a QM-weighted variant of this sum —
      // libaom's av1_block_error_qm under AOM_DIST_METRIC_QM_PSNR, with
      // tx-domain distortion force-enabled the way aom does for that metric —
      // was A/B-measured for Tune::Ssimulacra2 on the zenavif rd_gap harness:
      // the domain switch alone costs +6.07% median ssim2 BD-rate (cdef_dist's
      // activity masking is worth more than tx-domain SSE), the weighting
      // recovers −2.57% of it, net +4.47% — REJECTED. The shipped form of the
      // mechanism is the `fi.qm_dist_ratio` composition above, which keeps
      // the pixel metric. See zenavif docs/RD_GAP_VS_LIBAOM.md.
      let mut raw_tx_dist = coeffs
        .iter()
        .zip(rcoeffs.iter())
        .map(|(&a, &b)| {
          let c = i32::cast_from(a) - i32::cast_from(b);
          (c * c) as u64
        })
        .sum::<u64>()
        + coeffs[rcoeffs.len()..]
          .iter()
          .map(|&a| {
            let c = i32::cast_from(a);
            (c * c) as u64
          })
          .sum::<u64>();

      let tx_dist_scale_bits = 2 * (3 - get_log_tx_scale(tx_size));
      let tx_dist_scale_rounding_offset = 1 << (tx_dist_scale_bits - 1);

      raw_tx_dist =
        (raw_tx_dist + tx_dist_scale_rounding_offset) >> tx_dist_scale_bits;

      if rdo_type == RDOType::TxDistEstRate {
        // look up rate and distortion in table
        let estimated_rate =
          estimate_rate(fi.base_q_idx, tx_size, raw_tx_dist);
        w.add_bits_frac(estimated_rate as u32);
      }

      let bias = distortion_scale(fi, ts.to_frame_block_offset(tx_bo), bsize);
      RawDistortion::new(raw_tx_dist) * bias * fi.dist_scale[p]
    } else {
      ScaledDistortion::zero()
    };

  (has_coeff, tx_dist)
}

/// Does `bsize` share its chroma block with a neighbouring block, so that
/// the joint chroma block has to be inter-predicted from both blocks'
/// motion vectors?
///
/// dav1d: `is_sub8x8 = bw4 == ss_hor || bh4 == ss_ver` (`recon_tmpl.c`) --
/// one 4-sample unit wide with x subsampling, or one tall with y
/// subsampling. In 4:2:0 that is `BLOCK_4X4`, `BLOCK_4X8`, `BLOCK_8X4` and
/// the 4:1 / 1:4 slivers `BLOCK_4X16` / `BLOCK_16X4`.
///
/// This is a *dimension* test, so it is deliberately not
/// `!BlockSize::ge_8x8_ordinal()` (which is the ordinal libaom comparison
/// for syntax gating, and excludes only the three classic sub-8x8 sizes).
///
/// The `motion_compensate` sub-block predictions are written for 4:2:0
/// (they split the joint chroma block into 2-sample halves), which is also
/// the only sampling rav1e codes inter frames for, so this returns false
/// for 4:4:4 (no joint chroma exists there) and for 4:2:2.
#[inline]
fn chroma_shared_with_neighbour(
  bsize: BlockSize, xdec: usize, ydec: usize,
) -> bool {
  xdec == 1 && ydec == 1 && (bsize.width_mi() == 1 || bsize.height_mi() == 1)
}

/// # Panics
///
/// - If the block size is invalid for subsampling
#[profiling::function]
pub fn motion_compensate<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, luma_mode: PredictionMode, ref_frames: [RefType; 2],
  mvs: [MotionVector; 2], bsize: BlockSize, tile_bo: TileBlockOffset,
  luma_only: bool,
) {
  debug_assert!(!luma_mode.is_intra());

  let PlaneConfig { xdec: u_xdec, ydec: u_ydec, .. } = ts.input.planes[1].cfg;

  // Inter mode prediction can take place once for a whole partition,
  // instead of each tx-block.
  let num_planes = 1
    + if !luma_only
      && has_chroma(
        tile_bo,
        bsize,
        u_xdec,
        u_ydec,
        fi.sequence.chroma_sampling,
      ) {
      2
    } else {
      0
    };

  let luma_tile_rect = ts.tile_rect();
  let compound_buffer = &mut ts.inter_compound_buffers;
  for p in 0..num_planes {
    let plane_bsize = if p == 0 {
      bsize
    } else {
      bsize.subsampled_size(u_xdec, u_ydec).unwrap()
    };

    let rec = &mut ts.rec.planes[p];
    let po = tile_bo.plane_offset(rec.plane_cfg);
    let &PlaneConfig { xdec, ydec, .. } = rec.plane_cfg;
    let tile_rect = luma_tile_rect.decimated(xdec, ydec);

    let area = Area::BlockStartingAt { bo: tile_bo.0 };
    // A block that is a single 4-sample unit wide (with x subsampling) or
    // tall (with y subsampling) shares one chroma block with its neighbour,
    // so that joint chroma block must be predicted from BOTH blocks' motion
    // vectors -- dav1d's `is_sub8x8 = bw4 == ss_hor || bh4 == ss_ver`
    // (recon_tmpl.c), libaom's equivalent in build_inter_predictors.
    //
    // This used to test `bsize < BlockSize::BLOCK_8X8`, and `BlockSize`'s
    // `PartialOrd` is *partial*: BLOCK_4X16 and BLOCK_16X4 compare as
    // neither (4 < 8 on one axis, 16 > 8 on the other), so the 4:1 / 1:4
    // slivers fell through to the single-MV path below and predicted the
    // whole joint chroma block from their own MV. Every conforming decoder
    // predicts the other half from the neighbour, so the encoder's
    // reconstruction diverged (chroma only, 4:2:0 only) and its reference
    // frames drifted.
    //
    // The sub-block predictions below are 4:2:0-only (the halves are
    // 2 samples wide/tall), which is also the only sampling rav1e supports
    // for inter frames; 4:4:4 needs no joint chroma at all, and 4:2:2 has
    // no such path (it used to reach the `assert!` below for BLOCK_4X8).
    if p > 0 && chroma_shared_with_neighbour(bsize, u_xdec, u_ydec) {
      let four_wide = bsize.width_mi() == 1;
      let four_tall = bsize.height_mi() == 1;
      let mut some_use_intra = false;
      if four_wide {
        some_use_intra |=
          cw.bc.blocks[tile_bo.with_offset(-1, 0)].mode.is_intra();
      };
      if !some_use_intra && four_tall {
        some_use_intra |=
          cw.bc.blocks[tile_bo.with_offset(0, -1)].mode.is_intra();
      };
      if !some_use_intra && four_wide && four_tall {
        some_use_intra |=
          cw.bc.blocks[tile_bo.with_offset(-1, -1)].mode.is_intra();
      };

      if some_use_intra {
        luma_mode.predict_inter(
          fi,
          tile_rect,
          p,
          po,
          &mut rec.subregion_mut(area),
          plane_bsize.width(),
          plane_bsize.height(),
          ref_frames,
          mvs,
          compound_buffer,
        );
      } else {
        assert!(u_xdec == 1 && u_ydec == 1);
        // TODO: these are absolutely only valid for 4:2:0
        if bsize == BlockSize::BLOCK_4X4 {
          let mv0 = cw.bc.blocks[tile_bo.with_offset(-1, -1)].mv;
          let rf0 = cw.bc.blocks[tile_bo.with_offset(-1, -1)].ref_frames;
          let mv1 = cw.bc.blocks[tile_bo.with_offset(0, -1)].mv;
          let rf1 = cw.bc.blocks[tile_bo.with_offset(0, -1)].ref_frames;
          let po1 = PlaneOffset { x: po.x + 2, y: po.y };
          let area1 = Area::StartingAt { x: po1.x, y: po1.y };
          let mv2 = cw.bc.blocks[tile_bo.with_offset(-1, 0)].mv;
          let rf2 = cw.bc.blocks[tile_bo.with_offset(-1, 0)].ref_frames;
          let po2 = PlaneOffset { x: po.x, y: po.y + 2 };
          let area2 = Area::StartingAt { x: po2.x, y: po2.y };
          let po3 = PlaneOffset { x: po.x + 2, y: po.y + 2 };
          let area3 = Area::StartingAt { x: po3.x, y: po3.y };
          luma_mode.predict_inter(
            fi,
            tile_rect,
            p,
            po,
            &mut rec.subregion_mut(area),
            2,
            2,
            rf0,
            mv0,
            compound_buffer,
          );
          luma_mode.predict_inter(
            fi,
            tile_rect,
            p,
            po1,
            &mut rec.subregion_mut(area1),
            2,
            2,
            rf1,
            mv1,
            compound_buffer,
          );
          luma_mode.predict_inter(
            fi,
            tile_rect,
            p,
            po2,
            &mut rec.subregion_mut(area2),
            2,
            2,
            rf2,
            mv2,
            compound_buffer,
          );
          luma_mode.predict_inter(
            fi,
            tile_rect,
            p,
            po3,
            &mut rec.subregion_mut(area3),
            2,
            2,
            ref_frames,
            mvs,
            compound_buffer,
          );
        }
        if bsize == BlockSize::BLOCK_8X4 {
          let mv1 = cw.bc.blocks[tile_bo.with_offset(0, -1)].mv;
          let rf1 = cw.bc.blocks[tile_bo.with_offset(0, -1)].ref_frames;
          luma_mode.predict_inter(
            fi,
            tile_rect,
            p,
            po,
            &mut rec.subregion_mut(area),
            4,
            2,
            rf1,
            mv1,
            compound_buffer,
          );
          let po3 = PlaneOffset { x: po.x, y: po.y + 2 };
          let area3 = Area::StartingAt { x: po3.x, y: po3.y };
          luma_mode.predict_inter(
            fi,
            tile_rect,
            p,
            po3,
            &mut rec.subregion_mut(area3),
            4,
            2,
            ref_frames,
            mvs,
            compound_buffer,
          );
        }
        if bsize == BlockSize::BLOCK_4X8 {
          let mv2 = cw.bc.blocks[tile_bo.with_offset(-1, 0)].mv;
          let rf2 = cw.bc.blocks[tile_bo.with_offset(-1, 0)].ref_frames;
          luma_mode.predict_inter(
            fi,
            tile_rect,
            p,
            po,
            &mut rec.subregion_mut(area),
            2,
            4,
            rf2,
            mv2,
            compound_buffer,
          );
          let po3 = PlaneOffset { x: po.x + 2, y: po.y };
          let area3 = Area::StartingAt { x: po3.x, y: po3.y };
          luma_mode.predict_inter(
            fi,
            tile_rect,
            p,
            po3,
            &mut rec.subregion_mut(area3),
            2,
            4,
            ref_frames,
            mvs,
            compound_buffer,
          );
        }
        // The 1:4 sliver: like BLOCK_4X8 with twice the height. Its 4x8
        // joint chroma block's left half belongs to the 4x16 block to the
        // left (dav1d takes `r[0][bx - 1]` for the `bw4 == 1` case).
        if bsize == BlockSize::BLOCK_4X16 {
          let mv2 = cw.bc.blocks[tile_bo.with_offset(-1, 0)].mv;
          let rf2 = cw.bc.blocks[tile_bo.with_offset(-1, 0)].ref_frames;
          luma_mode.predict_inter(
            fi,
            tile_rect,
            p,
            po,
            &mut rec.subregion_mut(area),
            2,
            8,
            rf2,
            mv2,
            compound_buffer,
          );
          let po3 = PlaneOffset { x: po.x + 2, y: po.y };
          let area3 = Area::StartingAt { x: po3.x, y: po3.y };
          luma_mode.predict_inter(
            fi,
            tile_rect,
            p,
            po3,
            &mut rec.subregion_mut(area3),
            2,
            8,
            ref_frames,
            mvs,
            compound_buffer,
          );
        }
        // The 4:1 sliver: like BLOCK_8X4 with twice the width. Its 8x4
        // joint chroma block's top half belongs to the 16x4 block above
        // (dav1d takes `r[-1][bx]` for the `bh4 == ss_ver` case).
        if bsize == BlockSize::BLOCK_16X4 {
          let mv1 = cw.bc.blocks[tile_bo.with_offset(0, -1)].mv;
          let rf1 = cw.bc.blocks[tile_bo.with_offset(0, -1)].ref_frames;
          luma_mode.predict_inter(
            fi,
            tile_rect,
            p,
            po,
            &mut rec.subregion_mut(area),
            8,
            2,
            rf1,
            mv1,
            compound_buffer,
          );
          let po3 = PlaneOffset { x: po.x, y: po.y + 2 };
          let area3 = Area::StartingAt { x: po3.x, y: po3.y };
          luma_mode.predict_inter(
            fi,
            tile_rect,
            p,
            po3,
            &mut rec.subregion_mut(area3),
            8,
            2,
            ref_frames,
            mvs,
            compound_buffer,
          );
        }
      }
    } else {
      luma_mode.predict_inter(
        fi,
        tile_rect,
        p,
        po,
        &mut rec.subregion_mut(area),
        plane_bsize.width(),
        plane_bsize.height(),
        ref_frames,
        mvs,
        compound_buffer,
      );
    }
  }
}

pub fn save_block_motion<T: Pixel>(
  ts: &mut TileStateMut<'_, T>, bsize: BlockSize, tile_bo: TileBlockOffset,
  ref_frame: usize, mv: MotionVector,
) {
  let tile_me_stats = &mut ts.me_stats[ref_frame];
  let tile_bo_x_end = (tile_bo.0.x + bsize.width_mi()).min(ts.mi_width);
  let tile_bo_y_end = (tile_bo.0.y + bsize.height_mi()).min(ts.mi_height);
  for mi_y in tile_bo.0.y..tile_bo_y_end {
    for mi_x in tile_bo.0.x..tile_bo_x_end {
      tile_me_stats[mi_y][mi_x].mv = mv;
    }
  }
}

#[profiling::function]
pub fn encode_block_pre_cdef<T: Pixel, W: Writer>(
  seq: &Sequence, ts: &TileStateMut<'_, T>, cw: &mut ContextWriter, w: &mut W,
  bsize: BlockSize, tile_bo: TileBlockOffset, skip: bool,
) -> bool {
  cw.bc.blocks.set_skip(tile_bo, bsize, skip);
  if ts.segmentation.enabled
    && ts.segmentation.update_map
    && ts.segmentation.preskip
  {
    cw.write_segmentation(
      w,
      tile_bo,
      bsize,
      false,
      ts.segmentation.last_active_segid,
    );
  }
  cw.write_skip(w, tile_bo, skip);
  if ts.segmentation.enabled
    && ts.segmentation.update_map
    && !ts.segmentation.preskip
  {
    cw.write_segmentation(
      w,
      tile_bo,
      bsize,
      skip,
      ts.segmentation.last_active_segid,
    );
  }
  if !skip && seq.enable_cdef {
    cw.bc.cdef_coded = true;
  }
  cw.bc.cdef_coded
}

/// # Panics
///
/// - If chroma and luma do not match for inter modes
/// - If an invalid motion vector is found
#[profiling::function]
pub fn encode_block_post_cdef<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>,
  ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter,
  w: &mut W,
  luma_mode: PredictionMode,
  chroma_mode: PredictionMode,
  angle_delta: AngleDelta,
  ref_frames: [RefType; 2],
  mvs: [MotionVector; 2],
  bsize: BlockSize,
  tile_bo: TileBlockOffset,
  skip: bool,
  cfl: CFLParams,
  tx_size: TxSize,
  tx_type: TxType,
  mode_context: usize,
  mv_stack: &[CandidateMV],
  rdo_type: RDOType,
  need_recon_pixel: bool,
  enc_stats: Option<&mut EncoderStats>,
  use_filter_intra: bool,
  filter_intra_mode: FilterIntraMode,
  // Luma palette when palette mode was chosen for this (intra) block.
  palette: Option<&PaletteData>,
  // Chroma (UV) palette when chosen for this (intra) block; requires
  // chroma DC_PRED and a chroma-bearing block.
  palette_uv: Option<&PaletteUvData>,
  // The `PartitionType` that produced `tile_bo`/`bsize` from its immediate
  // parent (mirrors libaom's `mbmi->partition`; zenrav1e#27), threaded down
  // to `encode_tx_block` for has_top_right/has_bottom_left. Only ever
  // changes behavior for VERT_A/VERT_B, so RDO-trial call sites that get
  // rolled back regardless may pass `PARTITION_NONE`.
  partition: PartitionType,
) -> (bool, ScaledDistortion) {
  // QM ratio composition: fresh accumulators for this trial encode (see
  // `TileStateMut::qm_ratio_w`). Skip trials code no coefficients, leave
  // the accumulators empty, and are scored by the undiscounted pixel
  // metric — matching how skip is priced in the tx-domain path (plain SSE).
  if fi.qm_dist_ratio {
    ts.qm_ratio_w = 0;
    ts.qm_ratio_u = 0;
  }
  let planes =
    if fi.sequence.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
  let is_inter = !luma_mode.is_intra();
  if is_inter {
    assert!(luma_mode == chroma_mode);
  };
  let sb_size = if fi.sequence.use_128x128_superblock {
    BlockSize::BLOCK_128X128
  } else {
    BlockSize::BLOCK_64X64
  };
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  if skip {
    cw.bc.reset_skip_context(
      tile_bo,
      bsize,
      xdec,
      ydec,
      fi.sequence.chroma_sampling,
    );
  }
  cw.bc.blocks.set_block_size(tile_bo, bsize);
  cw.bc.blocks.set_mode(tile_bo, bsize, luma_mode);
  cw.bc.blocks.set_tx_size(tile_bo, bsize, tx_size);
  cw.bc.blocks.set_ref_frames(tile_bo, bsize, ref_frames);
  cw.bc.blocks.set_motion_vectors(tile_bo, bsize, mvs);
  // Palette state must be written for every block (cleared when unused):
  // it feeds the palette-flag contexts and neighbor color caches of later
  // blocks, mirroring rav1d's pal_sz/pal_sz_uv/al_pal above+left state
  // (both tracked over the luma block region; aomedia bug 2183).
  {
    let mut colors = [0u16; crate::palette::PALETTE_MAX_SIZE];
    let pal_sz = palette.map_or(0, |pal| {
      colors[..pal.size()].copy_from_slice(&pal.colors);
      pal.size() as u8
    });
    let mut colors_uv = [0u16; crate::palette::PALETTE_MAX_SIZE];
    let pal_sz_uv = palette_uv.map_or(0, |pal| {
      colors_uv[..pal.size()].copy_from_slice(&pal.colors_u);
      pal.size() as u8
    });
    cw.bc.blocks.set_palette_info(
      tile_bo, bsize, pal_sz, &colors, pal_sz_uv, &colors_uv,
    );
  }

  // Per-SB delta symbols, coded once at the first block of each superblock
  // (AV1 spec 5.11.28: after cdef, before mode info). The spec omits them
  // when that block spans the whole superblock AND is skipped; the decoder
  // then keeps its previous qindex predictor for this SB. NOTE: the size
  // check must be `!=`, not `<` — `BlockSize`'s `PartialOrd` is
  // width/height-based, under which e.g. `BLOCK_64X16 < BLOCK_64X64` and
  // `BLOCK_64X64 == BLOCK_64X64` agree here, but `!=` matches the spec text
  // (`MiSize != sbSize`) with no ordering subtleties.
  if cw.bc.code_deltas && (bsize != sb_size || !skip) {
    if fi.delta_q_present {
      let step = 1i32 << fi.delta_q_res_log2;
      let delta_units = (ts.sb_qindex as i32 - ts.last_qidx as i32) / step;
      debug_assert_eq!(
        ts.last_qidx as i32 + delta_units * step,
        ts.sb_qindex as i32
      );
      cw.write_delta_q_index(w, delta_units);
    }
    if ts.deblock.block_deltas_enabled {
      cw.write_block_deblock_deltas(
        w,
        tile_bo,
        ts.deblock.block_delta_multi,
        planes,
      );
    }
  }
  cw.bc.code_deltas = false;

  if fi.frame_type.has_inter() {
    cw.write_is_inter(w, tile_bo, is_inter);
    if is_inter {
      cw.fill_neighbours_ref_counts(tile_bo);
      cw.write_ref_frames(w, fi, tile_bo);

      if luma_mode.is_compound() {
        cw.write_compound_mode(w, luma_mode, mode_context);
      } else {
        cw.write_inter_mode(w, luma_mode, mode_context);
      }

      let ref_mv_idx = 0;
      let num_mv_found = mv_stack.len();

      if luma_mode == PredictionMode::NEWMV
        || luma_mode == PredictionMode::NEW_NEWMV
      {
        if luma_mode == PredictionMode::NEW_NEWMV {
          assert!(num_mv_found >= 2);
        }
        for idx in 0..2 {
          if num_mv_found > idx + 1 {
            let drl_mode = ref_mv_idx > idx;
            let ctx: usize = (mv_stack[idx].weight < REF_CAT_LEVEL) as usize
              + (mv_stack[idx + 1].weight < REF_CAT_LEVEL) as usize;
            cw.write_drl_mode(w, drl_mode, ctx);
            if !drl_mode {
              break;
            }
          }
        }
      }

      let ref_mvs = if num_mv_found > 0 {
        [mv_stack[ref_mv_idx].this_mv, mv_stack[ref_mv_idx].comp_mv]
      } else {
        [MotionVector::default(); 2]
      };

      let mv_precision = if fi.force_integer_mv != 0 {
        MvSubpelPrecision::MV_SUBPEL_NONE
      } else if fi.allow_high_precision_mv {
        MvSubpelPrecision::MV_SUBPEL_HIGH_PRECISION
      } else {
        MvSubpelPrecision::MV_SUBPEL_LOW_PRECISION
      };

      if luma_mode == PredictionMode::NEWMV
        || luma_mode == PredictionMode::NEW_NEWMV
        || luma_mode == PredictionMode::NEW_NEARESTMV
      {
        cw.write_mv(w, mvs[0], ref_mvs[0], mv_precision);
      }
      if luma_mode == PredictionMode::NEW_NEWMV
        || luma_mode == PredictionMode::NEAREST_NEWMV
      {
        cw.write_mv(w, mvs[1], ref_mvs[1], mv_precision);
      }

      if luma_mode.has_nearmv() {
        let ref_mv_idx = luma_mode.ref_mv_idx();
        if luma_mode != PredictionMode::NEAR0MV {
          assert!(num_mv_found > ref_mv_idx);
        }

        for idx in 1..3 {
          if num_mv_found > idx + 1 {
            let drl_mode = ref_mv_idx > idx;
            let ctx: usize = (mv_stack[idx].weight < REF_CAT_LEVEL) as usize
              + (mv_stack[idx + 1].weight < REF_CAT_LEVEL) as usize;

            cw.write_drl_mode(w, drl_mode, ctx);
            if !drl_mode {
              break;
            }
          }
        }
        if mv_stack.len() > 1 {
          assert!(mv_stack[ref_mv_idx].this_mv.row == mvs[0].row);
          assert!(mv_stack[ref_mv_idx].this_mv.col == mvs[0].col);
        } else {
          assert!(0 == mvs[0].row);
          assert!(0 == mvs[0].col);
        }
      } else if luma_mode == PredictionMode::NEARESTMV {
        if mv_stack.is_empty() {
          assert_eq!(mvs[0].row, 0);
          assert_eq!(mvs[0].col, 0);
        } else {
          assert_eq!(mvs[0].row, mv_stack[0].this_mv.row);
          assert_eq!(mvs[0].col, mv_stack[0].this_mv.col);
        }
      }
    } else {
      cw.write_intra_mode(w, bsize, luma_mode);
    }
  } else {
    // Intra (key) frame. With `allow_intrabc`, every block codes the
    // intraBC flag first (rav1d `decode_b`: `!decode_bool_adapt(intrabc)`
    // yields `intra`); intraBC blocks then code ONLY their displacement
    // vector -- no intra mode info at all.
    let is_intrabc = is_inter;
    debug_assert!(!is_intrabc || fi.allow_intrabc);
    debug_assert!(!is_intrabc || luma_mode == PredictionMode::GLOBALMV);
    if fi.allow_intrabc {
      cw.write_use_intrabc(w, is_intrabc);
    }
    if is_intrabc {
      // The DV is coded as an MV residual against the rav1d/spec DV
      // prediction (first nonzero of the two top ref-MV stack entries,
      // else the position-keyed default), always fullpel: `mv_prec = -1`
      // reads neither the fp nor hp symbols.
      let pred_dv = crate::intrabc::dv_prediction(
        mv_stack,
        tile_bo,
        fi.sequence.use_128x128_superblock,
      );
      cw.write_mv(w, mvs[0], pred_dv, MvSubpelPrecision::MV_SUBPEL_NONE);
    } else {
      cw.write_intra_mode_kf(w, tile_bo, luma_mode);
    }
  }

  if !is_inter {
    // NOTE: `bsize >= BlockSize::BLOCK_8X8` is deliberately NOT used here: it silently
    // diverges from libaom's ordinal `av1_use_angle_delta` for BLOCK_4X16/BLOCK_16X4
    // (see `BlockSize::ge_8x8_ordinal`'s doc comment for the full explanation).
    if luma_mode.is_directional() && bsize.ge_8x8_ordinal() {
      cw.write_angle_delta(w, angle_delta.y, luma_mode);
    }
    if has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling) {
      // CFL availability must match the decoder's derivation (lossless
      // segments restrict CFL to 4x4 chroma blocks) or the uv_mode CDF
      // alphabets differ and the bitstream desyncs.
      let cfl_allowed =
        bsize.cfl_allowed_lossless_aware(fi.is_lossless(), xdec, ydec);
      cw.write_intra_uv_mode(w, chroma_mode, luma_mode, cfl_allowed);
      if chroma_mode.is_cfl() {
        assert!(cfl_allowed);
        cw.write_cfl_alphas(w, cfl);
      }
      if chroma_mode.is_directional() && bsize.ge_8x8_ordinal() {
        cw.write_angle_delta(w, angle_delta.uv, chroma_mode);
      }
    }

    // Same ordinal-vs-dimension caveat as above (matches libaom's `av1_allow_palette`).
    if fi.allow_screen_content_tools > 0
      && bsize.ge_8x8_ordinal()
      && bsize.width() <= 64
      && bsize.height() <= 64
    {
      cw.write_use_palette_mode(
        w,
        palette,
        palette_uv,
        bsize,
        tile_bo,
        luma_mode,
        chroma_mode,
        xdec,
        ydec,
        fi.sequence.chroma_sampling,
        fi.sequence.bit_depth,
      );
    } else {
      debug_assert!(palette_uv.is_none());
    }

    // The decoder reads the filter-intra flag only for non-palette DC
    // blocks (rav1d gates it on `pal_sz[0] == 0`), so it must not be
    // written when a palette is in use.
    debug_assert!(palette.is_none() || !use_filter_intra);
    if fi.sequence.enable_filter_intra
      && palette.is_none()
      && luma_mode == PredictionMode::DC_PRED
      && bsize.width() <= 32
      && bsize.height() <= 32
    {
      cw.write_use_filter_intra(w, use_filter_intra, bsize);
      if use_filter_intra {
        cw.write_filter_intra_mode(w, filter_intra_mode);
      }
    }

    // The color index maps are coded after the (suppressed) filter-intra
    // flag and before the tx size — luma first, then chroma — exactly
    // where rav1d reads them.
    if let Some(pal) = palette {
      debug_assert!(luma_mode == PredictionMode::DC_PRED);
      let frame_bo = ts.to_frame_block_offset(tile_bo);
      // Visible dimensions, clipped to the frame edge (the map itself
      // always spans the full block; only visible samples are coded).
      let cols = bsize.width().min((fi.w_in_b - frame_bo.0.x) << MI_SIZE_LOG2);
      let rows =
        bsize.height().min((fi.h_in_b - frame_bo.0.y) << MI_SIZE_LOG2);
      debug_assert_eq!(pal.map.len(), bsize.width() * bsize.height());
      cw.write_palette_y_color_index_map(
        w,
        &pal.map,
        bsize.width(),
        rows,
        cols,
        pal.size(),
      );
    }
    if let Some(pal_uv) = palette_uv {
      debug_assert!(chroma_mode == PredictionMode::DC_PRED);
      let plane_bsize = bsize
        .subsampled_size(xdec, ydec)
        .expect("chroma palette requires a subsampable block size");
      let frame_bo = ts.to_frame_block_offset(tile_bo);
      // Visible chroma dimensions from the visible luma dimensions in b4
      // units, matching rav1d's `cw4 = (w4 + ss_hor) >> ss_hor` (the
      // frame-edge case; palette search is restricted to fully-visible
      // blocks so these normally equal the full chroma block).
      let cols = bsize.width().min((fi.w_in_b - frame_bo.0.x) << MI_SIZE_LOG2);
      let rows =
        bsize.height().min((fi.h_in_b - frame_bo.0.y) << MI_SIZE_LOG2);
      let cols_c = (((cols >> MI_SIZE_LOG2) + xdec) >> xdec) << MI_SIZE_LOG2;
      let rows_c = (((rows >> MI_SIZE_LOG2) + ydec) >> ydec) << MI_SIZE_LOG2;
      debug_assert_eq!(
        pal_uv.map.len(),
        plane_bsize.width() * plane_bsize.height()
      );
      debug_assert!(
        cols_c <= plane_bsize.width() && rows_c <= plane_bsize.height()
      );
      cw.write_palette_uv_color_index_map(
        w,
        &pal_uv.map,
        plane_bsize.width(),
        rows_c,
        cols_c,
        pal_uv.size(),
      );
    }
  }

  // write tx_size here
  //
  // The bitstream `tx_mode` is `TX_MODE_SELECT` only when `fi.tx_mode_select`
  // AND the frame is not coded-lossless: AV1 spec 5.9.21 infers `ONLY_4X4` for
  // lossless frames and writes no `tx_mode` bit (see `header.rs` where the bit
  // is gated on `!fi.is_lossless()`). So the tx-size syntax below — which is
  // only valid under `TX_MODE_SELECT` — must be suppressed for lossless too.
  //
  // `is_lossless()` is keyed on the rate-control-assigned `base_q_idx` (set in
  // `set_quantizers` before encoding), so it is the authoritative predicate
  // here. `fi.tx_mode_select` alone is not: an inter frame sets it from
  // `enable_inter_txfm_split` with no quantizer check, and even a key frame's
  // `config.quantizer > 0` proxy disagrees when bitrate-mode rate control
  // drives `base_q_idx` to 0. In either case an intra block (e.g. BLOCK_32X32)
  // would otherwise reach `write_tx_size_intra` with the lossless-forced
  // `TX_4X4`, whose depth (3) exceeds `MAX_TX_DEPTH` (2) — the panic in #24.
  if fi.tx_mode_select && !fi.is_lossless() {
    if bsize > BlockSize::BLOCK_4X4 && (!is_inter || !skip) {
      if !is_inter {
        cw.write_tx_size_intra(w, tile_bo, bsize, tx_size);
        cw.bc.update_tx_size_context(tile_bo, bsize, tx_size, false);
      } else {
        // write var_tx_size
        // if here, bsize > BLOCK_4X4 && is_inter && !skip && !Lossless
        debug_assert!(fi.tx_mode_select);
        debug_assert!(bsize > BlockSize::BLOCK_4X4);
        debug_assert!(is_inter);
        debug_assert!(!skip);
        let max_tx_size = max_txsize_rect_lookup[bsize as usize];
        debug_assert!(max_tx_size.block_size() <= BlockSize::BLOCK_64X64);

        //TODO: "&& tx_size.block_size() < bsize" will be replaced with tx-split info for a partition
        //  once it is available.
        let txfm_split =
          fi.enable_inter_txfm_split && tx_size.block_size() < bsize;

        // TODO: Revise write_tx_size_inter() for txfm_split = true
        cw.write_tx_size_inter(
          w,
          tile_bo,
          bsize,
          max_tx_size,
          txfm_split,
          0,
          0,
          0,
        );
      }
    } else {
      debug_assert!(bsize == BlockSize::BLOCK_4X4 || (is_inter && skip));
      cw.bc.update_tx_size_context(tile_bo, bsize, tx_size, is_inter && skip);
    }
  }

  if let Some(enc_stats) = enc_stats {
    let pixels = tx_size.area();
    enc_stats.block_size_counts[bsize as usize] += pixels;
    enc_stats.tx_type_counts[tx_type as usize] += pixels;
    enc_stats.luma_pred_mode_counts[luma_mode as usize] += pixels;
    enc_stats.chroma_pred_mode_counts[chroma_mode as usize] += pixels;
    if skip {
      enc_stats.skip_block_count += pixels;
    }
  }

  if fi.sequence.enable_intra_edge_filter {
    for y in 0..bsize.height_mi() {
      if tile_bo.0.y + y >= ts.mi_height {
        continue;
      }
      for x in 0..bsize.width_mi() {
        if tile_bo.0.x + x >= ts.mi_width {
          continue;
        }
        let bi = &mut ts.coded_block_info[tile_bo.0.y + y][tile_bo.0.x + x];
        bi.luma_mode = luma_mode;
        bi.chroma_mode = chroma_mode;
        bi.reference_types = ref_frames;
      }
    }
  }

  if is_inter {
    if !fi.frame_type.has_inter() {
      // intraBC: fullpel copy from the same tile's reconstruction; the
      // inter residual path below is unchanged.
      crate::intrabc::intrabc_compensate(
        ts,
        tile_bo,
        bsize,
        mvs[0],
        has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling),
      );
    } else {
      motion_compensate(
        fi, ts, cw, luma_mode, ref_frames, mvs, bsize, tile_bo, false,
      );
    }
    write_tx_tree(
      fi,
      ts,
      cw,
      w,
      luma_mode,
      angle_delta.y,
      tile_bo,
      bsize,
      tx_size,
      tx_type,
      skip,
      false,
      rdo_type,
      need_recon_pixel,
      false, // filter intra not used for inter blocks
      FilterIntraMode::FILTER_DC_PRED,
      partition,
    )
  } else {
    write_tx_blocks(
      fi,
      ts,
      cw,
      w,
      luma_mode,
      chroma_mode,
      angle_delta,
      tile_bo,
      bsize,
      tx_size,
      tx_type,
      skip,
      cfl,
      false,
      rdo_type,
      need_recon_pixel,
      use_filter_intra,
      filter_intra_mode,
      palette,
      palette_uv,
      partition,
    )
  }
}

/// # Panics
///
/// - If attempting to encode a lossless block (not yet supported)
pub fn write_tx_blocks<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>,
  ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter,
  w: &mut W,
  luma_mode: PredictionMode,
  chroma_mode: PredictionMode,
  angle_delta: AngleDelta,
  tile_bo: TileBlockOffset,
  bsize: BlockSize,
  tx_size: TxSize,
  tx_type: TxType,
  skip: bool,
  cfl: CFLParams,
  luma_only: bool,
  rdo_type: RDOType,
  need_recon_pixel: bool,
  use_filter_intra: bool,
  filter_intra_mode: FilterIntraMode,
  palette: Option<&PaletteData>,
  palette_uv: Option<&PaletteUvData>,
  // See `encode_tx_block`'s doc comment (zenrav1e#27). RDO-trial call
  // sites that are rolled back regardless may pass `PARTITION_NONE`.
  partition: PartitionType,
) -> (bool, ScaledDistortion) {
  // NOTE on skip == true: an intra block whose residual quantized to zero
  // everywhere is coded with skip=1, but its PREDICTION is still the
  // decoder's reconstruction (palette blocks likewise still run pal_pred).
  // The loops below must therefore run even when skip: `encode_tx_block`
  // predicts into the recon and returns before writing any coefficient
  // symbols (its own `if skip` guard), so no bits are emitted. An earlier
  // top-of-function `return` here (2d0ae25c, fixing a txb_skip desync by
  // skipping the whole body) left the recon holding the last RDO trial's
  // pixels for every forced-skip intra block; every later intra prediction
  // chained off those stale rows — a valid bitstream whose image drifts
  // (measured: luma RMSE 67 with a −72 mean shift below the first
  // forced-skip block on a smooth gray 1 MP photo at s2 q100).
  let bw = bsize.width_mi() / tx_size.width_mi();
  let bh = bsize.height_mi() / tx_size.height_mi();
  let qidx = get_qidx(fi, ts, cw, tile_bo);

  // qidx == 0 is lossless mode: uses WHT_WHT transform, no quantization

  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let mut ac = Aligned::<[MaybeUninit<i16>; 32 * 32]>::uninit_array();
  let mut partition_has_coeff: bool = false;
  let mut tx_dist = ScaledDistortion::zero();
  let do_chroma =
    has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling);

  ts.qc.update(
    qidx,
    tx_size,
    luma_mode.is_intra(),
    fi.sequence.bit_depth,
    fi.dc_delta_q[0],
    0,
    fi.coeff_rounding_bias(),
  );

  for by in 0..bh {
    for bx in 0..bw {
      let tx_bo = TileBlockOffset(BlockOffset {
        x: tile_bo.0.x + bx * tx_size.width_mi(),
        y: tile_bo.0.y + by * tx_size.height_mi(),
      });
      if tx_bo.0.x >= ts.mi_width || tx_bo.0.y >= ts.mi_height {
        continue;
      }
      let po = tx_bo.plane_offset(&ts.input.planes[0].cfg);
      let (has_coeff, dist) = encode_tx_block(
        fi,
        ts,
        cw,
        w,
        0,
        tile_bo,
        bx,
        by,
        tx_bo,
        luma_mode,
        tx_size,
        tx_type,
        bsize,
        po,
        skip,
        qidx,
        &[],
        IntraParam::AngleDelta(angle_delta.y),
        rdo_type,
        need_recon_pixel,
        use_filter_intra,
        filter_intra_mode,
        palette,
        None, // the UV palette never applies to plane 0
        partition,
      );
      partition_has_coeff |= has_coeff;
      tx_dist += dist;
    }
  }

  if !do_chroma
    || luma_only
    || fi.sequence.chroma_sampling == ChromaSampling::Cs400
  {
    return (partition_has_coeff, tx_dist);
  };
  debug_assert!(has_chroma(
    tile_bo,
    bsize,
    xdec,
    ydec,
    fi.sequence.chroma_sampling
  ));

  let uv_tx_size = if fi.is_lossless() {
    // Lossless forces 4x4 transforms on every plane (AV1 spec); the
    // decoder parses chroma as a grid of 4x4 WHTs.
    TxSize::TX_4X4
  } else {
    bsize.largest_chroma_tx_size(xdec, ydec)
  };

  // Chroma TU grid: how many `uv_tx_size` TUs tile this block's CODED
  // chroma. `subsampled_size` is the paired chroma block size (AV1
  // `Subsampled_Size`, spec 5.11.38): for a sub-8px dimension under
  // subsampling, the 4:2:0 pairing rule keeps the coded chroma block's
  // span in that axis (e.g. BLOCK_16X4 -> BLOCK_8X4, height NOT halved),
  // so a plain division by the TU dimensions is the decoder's TU count.
  //
  // The previous per-axis mi-shift (`width_mi >> xdec`) with a 1x1
  // fallback was only correct while every reachable sliver was at most
  // 8px in its long dimension: for BLOCK_16X4 in 4:2:0 it truncated the
  // 2x1-mi coded chroma to 1x1, and the subsequent division by TX_8X4's
  // 2-mi width truncated the TU loop bound to ZERO (1/2 == 0) -- no
  // chroma TUs were written (nor predicted into the recon) for a block
  // conforming decoders parse a TX_8X4 TU for, desyncing every 4:2:0
  // encode that picked a HORZ_4/VERT_4 partition on a 16x16 parent
  // (zenrav1e#35 / zenavif#29).
  let plane_bsize = bsize
    .subsampled_size(xdec, ydec)
    .expect("chroma TU grid requires a subsampable block size");
  let bw_uv = plane_bsize.width_mi() / uv_tx_size.width_mi();
  let bh_uv = plane_bsize.height_mi() / uv_tx_size.height_mi();

  let ac_data = if chroma_mode.is_cfl() {
    luma_ac(&mut ac.data, ts, tile_bo, bsize, tx_size, fi)
  } else {
    [].as_slice()
  };

  let uv_tx_type = if fi.is_lossless() {
    // Lossless chroma uses WHT 4x4 exactly like luma — the decoder
    // derives this and never reads a chroma tx type.
    TxType::WHT_WHT
  } else if uv_tx_size.width() >= 32 || uv_tx_size.height() >= 32 {
    TxType::DCT_DCT
  } else {
    uv_intra_mode_to_tx_type_context(chroma_mode)
  };

  for p in 1..3 {
    ts.qc.update(
      qidx,
      uv_tx_size,
      true,
      fi.sequence.bit_depth,
      fi.dc_delta_q[p],
      fi.ac_delta_q[p],
      fi.coeff_rounding_bias(),
    );
    let alpha = cfl.alpha(p - 1);
    for by in 0..bh_uv {
      for bx in 0..bw_uv {
        let tx_bo = TileBlockOffset(BlockOffset {
          x: tile_bo.0.x + ((bx * uv_tx_size.width_mi()) << xdec)
            - ((bw * tx_size.width_mi() == 1) as usize) * xdec,
          y: tile_bo.0.y + ((by * uv_tx_size.height_mi()) << ydec)
            - ((bh * tx_size.height_mi() == 1) as usize) * ydec,
        });

        let mut po = tile_bo.plane_offset(&ts.input.planes[p].cfg);
        po.x += (bx * uv_tx_size.width()) as isize;
        po.y += (by * uv_tx_size.height()) as isize;
        let (has_coeff, dist) = encode_tx_block(
          fi,
          ts,
          cw,
          w,
          p,
          tile_bo,
          bx,
          by,
          tx_bo,
          chroma_mode,
          uv_tx_size,
          uv_tx_type,
          bsize,
          po,
          skip,
          qidx,
          ac_data,
          if chroma_mode.is_cfl() {
            IntraParam::Alpha(alpha)
          } else {
            IntraParam::AngleDelta(angle_delta.uv)
          },
          rdo_type,
          need_recon_pixel,
          false, // filter intra is luma-only
          FilterIntraMode::FILTER_DC_PRED,
          None, // the luma palette never applies to chroma planes
          palette_uv,
          partition,
        );
        partition_has_coeff |= has_coeff;
        tx_dist += dist;
      }
    }
  }

  (partition_has_coeff, tx_dist)
}

pub fn write_tx_tree<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>,
  ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter,
  w: &mut W,
  luma_mode: PredictionMode,
  angle_delta_y: i8,
  tile_bo: TileBlockOffset,
  bsize: BlockSize,
  tx_size: TxSize,
  tx_type: TxType,
  skip: bool,
  luma_only: bool,
  rdo_type: RDOType,
  need_recon_pixel: bool,
  use_filter_intra: bool,
  filter_intra_mode: FilterIntraMode,
  // See `encode_tx_block`'s doc comment (zenrav1e#27).
  partition: PartitionType,
) -> (bool, ScaledDistortion) {
  if skip {
    return (false, ScaledDistortion::zero());
  }
  let bw = bsize.width_mi() / tx_size.width_mi();
  let bh = bsize.height_mi() / tx_size.height_mi();
  let qidx = get_qidx(fi, ts, cw, tile_bo);

  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let ac = &[0i16; 0];
  let mut partition_has_coeff: bool = false;
  let mut tx_dist = ScaledDistortion::zero();

  ts.qc.update(
    qidx,
    tx_size,
    luma_mode.is_intra(),
    fi.sequence.bit_depth,
    fi.dc_delta_q[0],
    0,
    fi.coeff_rounding_bias(),
  );

  // TODO: If tx-parition more than only 1-level, this code does not work.
  // It should recursively traverse the tx block that are split recursivelty by calling write_tx_tree(),
  // as defined in https://aomediacodec.github.io/av1-spec/#transform-tree-syntax
  for by in 0..bh {
    for bx in 0..bw {
      let tx_bo = TileBlockOffset(BlockOffset {
        x: tile_bo.0.x + bx * tx_size.width_mi(),
        y: tile_bo.0.y + by * tx_size.height_mi(),
      });
      if tx_bo.0.x >= ts.mi_width || tx_bo.0.y >= ts.mi_height {
        continue;
      }

      let po = tx_bo.plane_offset(&ts.input.planes[0].cfg);
      let (has_coeff, dist) = encode_tx_block(
        fi,
        ts,
        cw,
        w,
        0,
        tile_bo,
        0,
        0,
        tx_bo,
        luma_mode,
        tx_size,
        tx_type,
        bsize,
        po,
        skip,
        qidx,
        ac,
        IntraParam::AngleDelta(angle_delta_y),
        rdo_type,
        need_recon_pixel,
        use_filter_intra,
        filter_intra_mode,
        None, // write_tx_tree is the inter path; palette is intra-only
        None, // (and likewise the UV palette)
        partition,
      );
      partition_has_coeff |= has_coeff;
      tx_dist += dist;
    }
  }

  if !has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling)
    || luma_only
    || fi.sequence.chroma_sampling == ChromaSampling::Cs400
  {
    return (partition_has_coeff, tx_dist);
  };
  debug_assert!(has_chroma(
    tile_bo,
    bsize,
    xdec,
    ydec,
    fi.sequence.chroma_sampling
  ));

  let max_tx_size = max_txsize_rect_lookup[bsize as usize];
  debug_assert!(max_tx_size.block_size() <= BlockSize::BLOCK_64X64);
  let uv_tx_size = if fi.is_lossless() {
    // Lossless forces 4x4 transforms on every plane (AV1 spec); the
    // decoder parses chroma as a grid of 4x4 WHTs.
    TxSize::TX_4X4
  } else {
    bsize.largest_chroma_tx_size(xdec, ydec)
  };

  // Chroma TU grid from the paired chroma block size -- see the
  // identical derivation in `write_tx_blocks` (the old per-axis
  // mi-shift + 1x1 fallback truncated BLOCK_16X4/4X16's 4:2:0 TU loop
  // to zero iterations; zenrav1e#35 / zenavif#29).
  let plane_bsize = bsize
    .subsampled_size(xdec, ydec)
    .expect("chroma TU grid requires a subsampable block size");
  let bw_uv = plane_bsize.width_mi() / uv_tx_size.width_mi();
  let bh_uv = plane_bsize.height_mi() / uv_tx_size.height_mi();

  let uv_tx_type = if fi.is_lossless() {
    // Lossless chroma is WHT 4x4 (decoder-derived, never signaled).
    TxType::WHT_WHT
  } else if partition_has_coeff {
    tx_type.uv_inter(uv_tx_size)
  } else {
    TxType::DCT_DCT
  };

  for p in 1..3 {
    ts.qc.update(
      qidx,
      uv_tx_size,
      false,
      fi.sequence.bit_depth,
      fi.dc_delta_q[p],
      fi.ac_delta_q[p],
      fi.coeff_rounding_bias(),
    );

    for by in 0..bh_uv {
      for bx in 0..bw_uv {
        let tx_bo = TileBlockOffset(BlockOffset {
          x: tile_bo.0.x + ((bx * uv_tx_size.width_mi()) << xdec)
            - (max_tx_size.width_mi() == 1) as usize * xdec,
          y: tile_bo.0.y + ((by * uv_tx_size.height_mi()) << ydec)
            - (max_tx_size.height_mi() == 1) as usize * ydec,
        });

        let mut po = tile_bo.plane_offset(&ts.input.planes[p].cfg);
        po.x += (bx * uv_tx_size.width()) as isize;
        po.y += (by * uv_tx_size.height()) as isize;
        let (has_coeff, dist) = encode_tx_block(
          fi,
          ts,
          cw,
          w,
          p,
          tile_bo,
          bx,
          by,
          tx_bo,
          luma_mode,
          uv_tx_size,
          uv_tx_type,
          bsize,
          po,
          skip,
          qidx,
          ac,
          IntraParam::AngleDelta(angle_delta_y),
          rdo_type,
          need_recon_pixel,
          false, // filter intra is luma-only
          FilterIntraMode::FILTER_DC_PRED,
          None, // palette is luma-only (and this is the inter path)
          None, // UV palette is intra-only too
          partition,
        );
        partition_has_coeff |= has_coeff;
        tx_dist += dist;
      }
    }
  }

  (partition_has_coeff, tx_dist)
}

#[profiling::function]
pub fn encode_block_with_modes<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>,
  ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter,
  w_pre_cdef: &mut W,
  w_post_cdef: &mut W,
  bsize: BlockSize,
  tile_bo: TileBlockOffset,
  mode_decision: &PartitionParameters,
  rdo_type: RDOType,
  enc_stats: Option<&mut EncoderStats>,
  // See `encode_block_post_cdef`'s doc comment (zenrav1e#27).
  partition: PartitionType,
) {
  let (mode_luma, mode_chroma) =
    (mode_decision.pred_mode_luma, mode_decision.pred_mode_chroma);
  let palette = mode_decision.palette.as_deref();
  let palette_uv = mode_decision.palette_uv.as_deref();
  let cfl = mode_decision.pred_cfl_params;
  let ref_frames = mode_decision.ref_frames;
  let mvs = mode_decision.mvs;
  let mut skip = mode_decision.skip;
  let mut cdef_coded = cw.bc.cdef_coded;

  // Set correct segmentation ID before encoding and before
  // rdo_tx_size_type().
  cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, mode_decision.sidx);

  let mut mv_stack = ArrayVec::<CandidateMV, 9>::new();
  let is_compound = ref_frames[1] != NONE_FRAME;
  let mode_context =
    cw.find_mvrefs(tile_bo, ref_frames, &mut mv_stack, bsize, fi, is_compound);

  let (tx_size, tx_type) = if !mode_decision.skip && !mode_decision.has_coeff {
    skip = true;
    rdo_tx_size_type(
      fi, ts, cw, bsize, tile_bo, mode_luma, ref_frames, mvs, skip,
    )
  } else {
    (mode_decision.tx_size, mode_decision.tx_type)
  };

  // COOPT_LOOP trace: mark the block as committed to the final bitstream.
  // `enc_stats` is Some only on the final (non-trial) encode pass — the RDO
  // trial call sites pass None — so this fires exactly once per surviving
  // block (compiled out without the feature).
  #[cfg(feature = "cooptloop_trace")]
  if enc_stats.is_some() {
    crate::cooptloop_trace::commit_block(
      tile_bo.0.x as u16,
      tile_bo.0.y as u16,
      bsize as u8,
      mode_luma as u8,
      tx_size as u8,
      skip,
      mode_decision.rd_cost,
    );
  }

  cdef_coded = encode_block_pre_cdef(
    &fi.sequence,
    ts,
    cw,
    if cdef_coded { w_post_cdef } else { w_pre_cdef },
    bsize,
    tile_bo,
    skip,
  );
  encode_block_post_cdef(
    fi,
    ts,
    cw,
    if cdef_coded { w_post_cdef } else { w_pre_cdef },
    mode_luma,
    mode_chroma,
    mode_decision.angle_delta,
    ref_frames,
    mvs,
    bsize,
    tile_bo,
    skip,
    cfl,
    tx_size,
    tx_type,
    mode_context,
    &mv_stack,
    rdo_type,
    true,
    enc_stats,
    mode_decision.use_filter_intra,
    mode_decision.filter_intra_mode,
    palette,
    palette_uv,
    partition,
  );
}

#[profiling::function]
fn encode_partition_bottomup<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w_pre_cdef: &mut W, w_post_cdef: &mut W,
  bsize: BlockSize, tile_bo: TileBlockOffset, ref_rd_cost: f64,
  inter_cfg: &InterConfig, enc_stats: &mut EncoderStats,
) -> Result<PartitionGroupParameters, EncoderStatus> {
  let rdo_type = RDOType::PixelDistRealRate;
  let mut rd_cost = f64::MAX;
  let mut best_rd = f64::MAX;
  let mut rdo_output = PartitionGroupParameters {
    rd_cost,
    part_type: PartitionType::PARTITION_INVALID,
    part_modes: ArrayVec::new(),
  };

  if tile_bo.0.x >= ts.mi_width || tile_bo.0.y >= ts.mi_height {
    return Ok(rdo_output);
  }

  // Poll the cancellation token once per partition node — a single 64x64
  // superblock at slow speed tiers takes hundreds of ms, far past any
  // acceptable check cadence. Propagate rather than early-return: the
  // partial (INVALID) result must never reach the bitstream.
  fi.check_stop()?;

  let is_square = bsize.is_sqr();
  let hbs = bsize.width_mi() / 2;
  let has_cols = tile_bo.0.x + hbs < ts.mi_width;
  let has_rows = tile_bo.0.y + hbs < ts.mi_height;
  let is_straddle_x = tile_bo.0.x + bsize.width_mi() > ts.mi_width;
  let is_straddle_y = tile_bo.0.y + bsize.height_mi() > ts.mi_height;

  // TODO: Update for 128x128 superblocks
  assert!(fi.partition_range.max <= BlockSize::BLOCK_64X64);

  let must_split =
    is_square && (bsize > fi.partition_range.max || !has_cols || !has_rows);

  let can_split = // 422 still lacks the sub-8x8 shared-chroma prediction path.
    if fi.frame_type.has_inter() &&
      fi.sequence.chroma_sampling == ChromaSampling::Cs422 &&
      bsize <= BlockSize::BLOCK_8X8 {
      false
    } else {
      (bsize > fi.partition_range.min && is_square) || must_split
    };

  assert!(bsize >= BlockSize::BLOCK_8X8 || !can_split);

  let mut best_partition = PartitionType::PARTITION_INVALID;

  let cw_checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);
  let w_pre_checkpoint = w_pre_cdef.checkpoint();
  let w_post_checkpoint = w_post_cdef.checkpoint();

  // Code the whole block
  if !must_split {
    let cost = if bsize >= BlockSize::BLOCK_8X8 && is_square {
      let w: &mut W = if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
      let tell = w.tell_frac();
      cw.write_partition(w, tile_bo, PartitionType::PARTITION_NONE, bsize);
      compute_rd_cost_scaled(
        fi,
        w.tell_frac() - tell,
        ScaledDistortion::zero(),
        ssim_rdmult_scale(fi, ts.to_frame_block_offset(tile_bo), bsize),
      )
    } else {
      0.0
    };

    let mode_decision =
      rdo_mode_decision(fi, ts, cw, bsize, tile_bo, inter_cfg);

    // (intraBC blocks -- keyframe "inter" with the INTRA_FRAME ref -- are
    // excluded: `me_stats`/`to_index` have no INTRA_FRAME slot.)
    if !mode_decision.pred_mode_luma.is_intra() && fi.frame_type.has_inter() {
      // Fill the saved motion structure
      save_block_motion(
        ts,
        mode_decision.bsize,
        mode_decision.bo,
        mode_decision.ref_frames[0].to_index(),
        mode_decision.mvs[0],
      );
    }

    rd_cost = mode_decision.rd_cost + cost;

    best_partition = PartitionType::PARTITION_NONE;
    best_rd = rd_cost;
    rdo_output.part_modes.push(mode_decision.clone());

    if !can_split {
      // `encode_partition_bottomup` never offers HORZ_A/HORZ_B/VERT_A/VERT_B
      // as candidates (zenrav1e#27 scope), so a block reached through this
      // path can never actually be one of the mixed-granularity types --
      // `PARTITION_NONE` here is a safe placeholder, not an approximation
      // (see `encode_block_post_cdef`'s doc comment).
      encode_block_with_modes(
        fi,
        ts,
        cw,
        w_pre_cdef,
        w_post_cdef,
        bsize,
        tile_bo,
        &mode_decision,
        rdo_type,
        Some(enc_stats),
        PartitionType::PARTITION_NONE,
      );
    }
  } // if !must_split

  let mut early_exit = false;

  // Test all partition types other than PARTITION_NONE by comparing their RD costs
  if can_split {
    debug_assert!(is_square);

    let mut partition_types = ArrayVec::<PartitionType, 3>::new();
    if bsize
      <= fi.config.speed_settings.partition.non_square_partition_max_threshold
      || is_straddle_x
      || is_straddle_y
    {
      if has_cols {
        partition_types.push(PartitionType::PARTITION_HORZ);
      }
      if !(fi.sequence.chroma_sampling == ChromaSampling::Cs422) && has_rows {
        partition_types.push(PartitionType::PARTITION_VERT);
      }
    }
    partition_types.push(PartitionType::PARTITION_SPLIT);

    for partition in partition_types {
      // (!has_rows || !has_cols) --> must_split
      debug_assert!((has_rows && has_cols) || must_split);
      // (!has_rows && has_cols) --> partition != PartitionType::PARTITION_VERT
      debug_assert!(
        has_rows || !has_cols || (partition != PartitionType::PARTITION_VERT)
      );
      // (has_rows && !has_cols) --> partition != PartitionType::PARTITION_HORZ
      debug_assert!(
        !has_rows || has_cols || (partition != PartitionType::PARTITION_HORZ)
      );
      // (!has_rows && !has_cols) --> partition == PartitionType::PARTITION_SPLIT
      debug_assert!(
        has_rows || has_cols || (partition == PartitionType::PARTITION_SPLIT)
      );

      cw.rollback(&cw_checkpoint);
      w_pre_cdef.rollback(&w_pre_checkpoint);
      w_post_cdef.rollback(&w_post_checkpoint);

      let subsize = bsize.subsize(partition).unwrap();
      let hbsw = subsize.width_mi(); // Half the block size width in blocks
      let hbsh = subsize.height_mi(); // Half the block size height in blocks
      let mut child_modes = ArrayVec::<PartitionParameters, 4>::new();
      rd_cost = 0.0;

      if bsize >= BlockSize::BLOCK_8X8 {
        let w: &mut W =
          if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
        let tell = w.tell_frac();
        cw.write_partition(w, tile_bo, partition, bsize);
        rd_cost = compute_rd_cost_scaled(
          fi,
          w.tell_frac() - tell,
          ScaledDistortion::zero(),
          ssim_rdmult_scale(fi, ts.to_frame_block_offset(tile_bo), bsize),
        );
      }

      let four_partitions = [
        tile_bo,
        TileBlockOffset(BlockOffset { x: tile_bo.0.x + hbsw, y: tile_bo.0.y }),
        TileBlockOffset(BlockOffset { x: tile_bo.0.x, y: tile_bo.0.y + hbsh }),
        TileBlockOffset(BlockOffset {
          x: tile_bo.0.x + hbsw,
          y: tile_bo.0.y + hbsh,
        }),
      ];
      let partitions = get_sub_partitions(&four_partitions, partition);

      early_exit = false;
      // If either of horz or vert partition types is being tested,
      // two partitioned rectangles, defined in 'partitions', of the current block
      // is passed to encode_partition_bottomup()
      for offset in partitions {
        if offset.0.x >= ts.mi_width || offset.0.y >= ts.mi_height {
          continue;
        }
        let child_rdo_output = encode_partition_bottomup(
          fi,
          ts,
          cw,
          w_pre_cdef,
          w_post_cdef,
          subsize,
          offset,
          best_rd,
          inter_cfg,
          enc_stats,
        )?;
        let cost = child_rdo_output.rd_cost;
        assert!(cost >= 0.0);

        if cost != f64::MAX {
          rd_cost += cost;
          if !must_split
            && fi.enable_early_exit
            && (rd_cost >= best_rd || rd_cost >= ref_rd_cost)
          {
            assert!(cost != f64::MAX);
            early_exit = true;
            break;
          } else if partition != PartitionType::PARTITION_SPLIT {
            child_modes.push(child_rdo_output.part_modes[0].clone());
          }
        }
      }

      if !early_exit && rd_cost < best_rd {
        best_rd = rd_cost;
        best_partition = partition;
        if partition != PartitionType::PARTITION_SPLIT {
          assert!(!child_modes.is_empty());
          rdo_output.part_modes = child_modes;
        }
      }
    }

    debug_assert!(
      early_exit || best_partition != PartitionType::PARTITION_INVALID
    );

    // If the best partition is not PARTITION_SPLIT, recode it
    if best_partition != PartitionType::PARTITION_SPLIT {
      assert!(!rdo_output.part_modes.is_empty());
      cw.rollback(&cw_checkpoint);
      w_pre_cdef.rollback(&w_pre_checkpoint);
      w_post_cdef.rollback(&w_post_checkpoint);

      assert!(best_partition != PartitionType::PARTITION_NONE || !must_split);
      let subsize = bsize.subsize(best_partition).unwrap();

      if bsize >= BlockSize::BLOCK_8X8 {
        let w: &mut W =
          if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
        cw.write_partition(w, tile_bo, best_partition, bsize);
      }
      for mode in rdo_output.part_modes.clone() {
        assert!(subsize == mode.bsize);

        if !mode.pred_mode_luma.is_intra() && fi.frame_type.has_inter() {
          save_block_motion(
            ts,
            mode.bsize,
            mode.bo,
            mode.ref_frames[0].to_index(),
            mode.mvs[0],
          );
        }

        // FIXME: redundant block re-encode
        // `best_partition` is the split (NONE/HORZ/VERT, never SPLIT --
        // gated above) that produced `mode` from `bsize`/`tile_bo`, exactly
        // mirroring libaom's `mbmi->partition` for this leaf.
        encode_block_with_modes(
          fi,
          ts,
          cw,
          w_pre_cdef,
          w_post_cdef,
          mode.bsize,
          mode.bo,
          &mode,
          rdo_type,
          Some(enc_stats),
          best_partition,
        );
      }
    }
  } // if can_split {

  assert!(best_partition != PartitionType::PARTITION_INVALID);

  if is_square
    && bsize >= BlockSize::BLOCK_8X8
    && (bsize == BlockSize::BLOCK_8X8
      || best_partition != PartitionType::PARTITION_SPLIT)
  {
    cw.bc.update_partition_context(
      tile_bo,
      bsize.subsize(best_partition).unwrap(),
      bsize,
    );
  }

  rdo_output.rd_cost = best_rd;
  rdo_output.part_type = best_partition;

  if best_partition != PartitionType::PARTITION_NONE {
    rdo_output.part_modes.clear();
  }
  Ok(rdo_output)
}

fn encode_partition_topdown<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>,
  ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter,
  w_pre_cdef: &mut W,
  w_post_cdef: &mut W,
  bsize: BlockSize,
  tile_bo: TileBlockOffset,
  block_output: &Option<PartitionGroupParameters>,
  inter_cfg: &InterConfig,
  enc_stats: &mut EncoderStats,
  // The `PartitionType` that produced `bsize`/`tile_bo` from its immediate
  // parent one recursion level up (`PARTITION_NONE` at the top of a
  // superblock, where there is no enclosing split). See
  // `encode_block_post_cdef`'s doc comment (zenrav1e#27).
  parent_partition: PartitionType,
) -> Result<(), EncoderStatus> {
  if tile_bo.0.x >= ts.mi_width || tile_bo.0.y >= ts.mi_height {
    return Ok(());
  }
  fi.check_stop()?;
  let is_square = bsize.is_sqr();
  let rdo_type = RDOType::PixelDistRealRate;
  let hbs = bsize.width_mi() / 2;
  let has_cols = tile_bo.0.x + hbs < ts.mi_width;
  let has_rows = tile_bo.0.y + hbs < ts.mi_height;

  // Every child of PARTITION_HORZ_A/HORZ_B/VERT_A/VERT_B is an unconditional
  // leaf per spec: `decode_partition`'s HORZ_A/HORZ_B/VERT_A/VERT_B arms call
  // `decode_block` (not `decode_partition`) for all 3 sub-blocks, so NONE of
  // them ever get a fresh `read_partition` symbol, no matter their size.
  // The "whole" child (subsize -- HORZ's or VERT's own half) is already
  // non-square, so it's excluded from a further decision by the `is_square`
  // gates below, same as HORZ's/VERT's own children always have been. But
  // the "split again" quarters (bsize2) ARE square -- unlike every other
  // partition type reachable through this recursion (SPLIT's square
  // children correctly DO get a fresh decision; HORZ_4/VERT_4's children
  // are always non-square) -- so without this check they would incorrectly
  // fall into the `can_split` branch below and write an extra, illegal
  // partition symbol (verified: this was a real, reproducing bitstream
  // desync -- `aomdec` "Corrupted segment_ids" -- fixed here, zenrav1e#27).
  let is_forced_leaf_child = is_square
    && matches!(
      parent_partition,
      PartitionType::PARTITION_HORZ_A
        | PartitionType::PARTITION_HORZ_B
        | PartitionType::PARTITION_VERT_A
        | PartitionType::PARTITION_VERT_B
    );

  // TODO: Update for 128x128 superblocks
  debug_assert!(fi.partition_range.max <= BlockSize::BLOCK_64X64);

  let must_split = !is_forced_leaf_child
    && is_square
    && (bsize > fi.partition_range.max || !has_cols || !has_rows);

  let can_split = // 422 still lacks the sub-8x8 shared-chroma prediction path.
    if is_forced_leaf_child
      || (fi.frame_type.has_inter()
        && fi.sequence.chroma_sampling == ChromaSampling::Cs422
        && bsize <= BlockSize::BLOCK_8X8)
    {
      false
    } else {
      (bsize > fi.partition_range.min && is_square) || must_split
    };

  let mut rdo_output =
    block_output.clone().unwrap_or_else(|| PartitionGroupParameters {
      part_type: PartitionType::PARTITION_INVALID,
      rd_cost: f64::MAX,
      part_modes: ArrayVec::new(),
    });

  let partition = if must_split {
    PartitionType::PARTITION_SPLIT
  } else if can_split {
    debug_assert!(bsize.is_sqr());

    // Blocks of sizes within the supported range are subjected to a partitioning decision.
    // PARTITION_HORZ/VERT are only offered at or below non_square_partition_max_threshold,
    // mirroring encode_partition_bottomup's gating of the same setting (this call site
    // previously hardcoded SPLIT/NONE only, so the setting was dead for top-down encoding,
    // which is the only path cavif/zenavif ever use -- see docs/RD_GAP_VS_LIBAOM.md).
    // has_cols/has_rows are always true here (must_split's negation guarantees it), kept
    // for defensive parity with encode_partition_bottomup's equivalent check.
    let mut candidates = ArrayVec::<PartitionType, 10>::new();
    candidates.push(PartitionType::PARTITION_SPLIT);
    if bsize
      <= fi.config.speed_settings.partition.non_square_partition_max_threshold
    {
      if has_cols {
        candidates.push(PartitionType::PARTITION_HORZ);
      }
      if has_rows && fi.sequence.chroma_sampling != ChromaSampling::Cs422 {
        candidates.push(PartitionType::PARTITION_VERT);
      }

      // PARTITION_HORZ_4/VERT_4 (uniform 4-way splits, zenrav1e#26): spec-legal only
      // for exactly these three square sizes (`BlockSize::subsize` has no other
      // HORZ_4/VERT_4 arms -- any other bsize would panic in the `.unwrap()` inside
      // `rdo_partition_simple`) and only reachable via the full (has_rows && has_cols)
      // partition-symbol branch (`write_partition`'s reduced-choice edge branches only
      // ever assert SPLIT/HORZ or SPLIT/VERT). has_cols/has_rows above only check the
      // *half*-point, which is not enough here: unlike HORZ/VERT (whose child can
      // legally straddle the frame edge, matching AV1's own conditional-last-child
      // spec text), Phase 1 keeps every one of the four quarter-slivers simple by
      // requiring the *whole* parent block -- not just its half-point -- to be within
      // frame bounds, so there is never a partial 4th sub-block to special-case.
      let fully_contained = tile_bo.0.x + bsize.width_mi() <= ts.mi_width
        && tile_bo.0.y + bsize.height_mi() <= ts.mi_height;
      // At BLOCK_64X64 parents the quarter-slivers are BLOCK_64X16/16X64,
      // whose max rect transforms are TX_64X16/TX_16X64. Those were gated
      // off here (3fa735dc / zenrav1e#34) while their coding path desynced
      // conforming decoders; the cause was the eob_pt CDF selection in
      // `BlockContext::eob_multi_size` (zenrav1e#28), and with it fixed the
      // slivers code under TX_MODE_LARGEST and TX_MODE_SELECT alike, intra
      // and inter, like every other max rect transform. Gated by
      // `tests/sliver_64_tx_roundtrip.rs` against rav1d-safe.
      if fully_contained
        && matches!(
          bsize,
          BlockSize::BLOCK_16X16
            | BlockSize::BLOCK_32X32
            | BlockSize::BLOCK_64X64
        )
      {
        candidates.push(PartitionType::PARTITION_HORZ_4);
        if fi.sequence.chroma_sampling != ChromaSampling::Cs422 {
          candidates.push(PartitionType::PARTITION_VERT_4);
        }

        // PARTITION_HORZ_A/HORZ_B/VERT_A/VERT_B (mixed-granularity 3-way
        // splits, zenrav1e#27): unlike HORZ_4/VERT_4, `BlockSize::subsize`
        // has arms for these at every square size (including 8x8), but AV1
        // restricts the *entropy-coded* extended-partition set to bsize
        // strictly between 8x8 and 128x128 (`partition_cdf_length` returns
        // the plain 4-symbol alphabet at BLOCK_8X8 -- matches
        // `partition_w8_cdf`'s `[u16; 4]` sizing -- so writing one of these
        // types there would write a CDF symbol index past the alphabet).
        // rav1e's own recursion never reaches 128x128 either way (SB is
        // 64x64 max here), so the reachable set is exactly the same
        // {16X16,32X32,64X64} as HORZ_4/VERT_4 -- reuse `fully_contained`
        // for the same reason (none of libaom's `decode_partition` HORZ_A/
        // HORZ_B/VERT_A/VERT_B arms have a conditional last-child, so every
        // sub-block must be fully in-bounds, matching HORZ_4/VERT_4's
        // rationale above, not just HORZ/VERT's half-point check).
        //
        // Gated behind an explicit speed setting (default OFF at every
        // preset): the wider search costs ~1.5x encode time on stills,
        // which exceeds the matched-speed budget of the default operating
        // point -- consumers opt in for deep/max-quality modes.
        if fi.config.speed_settings.partition.mixed_3way_partitions {
          candidates.push(PartitionType::PARTITION_HORZ_A);
          candidates.push(PartitionType::PARTITION_HORZ_B);
          if fi.sequence.chroma_sampling != ChromaSampling::Cs422 {
            candidates.push(PartitionType::PARTITION_VERT_A);
            candidates.push(PartitionType::PARTITION_VERT_B);
          }
        }
      }
    }
    candidates.push(PartitionType::PARTITION_NONE);

    rdo_output = rdo_partition_decision(
      fi,
      ts,
      cw,
      w_pre_cdef,
      w_post_cdef,
      bsize,
      tile_bo,
      &rdo_output,
      &candidates,
      rdo_type,
      inter_cfg,
    );
    rdo_output.part_type
  } else {
    // Blocks of sizes below the supported range are encoded directly
    PartitionType::PARTITION_NONE
  };

  debug_assert!(partition != PartitionType::PARTITION_INVALID);

  let subsize = bsize.subsize(partition).unwrap();

  // No partition symbol for a forced-leaf child (see `is_forced_leaf_child`
  // above): its parent already wrote HORZ_A/HORZ_B/VERT_A/VERT_B, and this
  // position never gets its own `read_partition` per spec.
  if bsize >= BlockSize::BLOCK_8X8 && is_square && !is_forced_leaf_child {
    let w: &mut W = if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
    cw.write_partition(w, tile_bo, partition, bsize);
  }

  match partition {
    PartitionType::PARTITION_NONE => {
      let rdo_decision;
      let part_decision =
        if let Some(part_mode) = rdo_output.part_modes.first() {
          // The optimal prediction mode is known from a previous iteration
          part_mode
        } else {
          // Make a prediction mode decision for blocks encoded with no rdo_partition_decision call (e.g. edges)
          rdo_decision =
            rdo_mode_decision(fi, ts, cw, bsize, tile_bo, inter_cfg);
          &rdo_decision
        };

      let mut mode_luma = part_decision.pred_mode_luma;
      let mut mode_chroma = part_decision.pred_mode_chroma;

      let cfl = part_decision.pred_cfl_params;
      let skip = part_decision.skip;
      let ref_frames = part_decision.ref_frames;
      let mvs = part_decision.mvs;
      let mut cdef_coded = cw.bc.cdef_coded;

      // Set correct segmentation ID before encoding and before
      // rdo_tx_size_type().
      cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, part_decision.sidx);

      // NOTE: Cannot avoid calling rdo_tx_size_type() here again,
      // because, with top-down partition RDO, the neighboring contexts
      // of current partition can change, i.e. neighboring partitions can split down more.
      let (tx_size, tx_type) = rdo_tx_size_type(
        fi, ts, cw, bsize, tile_bo, mode_luma, ref_frames, mvs, skip,
      );

      let mut mv_stack = ArrayVec::<CandidateMV, 9>::new();
      let is_compound = ref_frames[1] != NONE_FRAME;
      let mode_context = cw.find_mvrefs(
        tile_bo,
        ref_frames,
        &mut mv_stack,
        bsize,
        fi,
        is_compound,
      );

      // TODO: proper remap when is_compound is true
      // (intraBC blocks — keyframe "inter" with the INTRA_FRAME ref — are
      // excluded: their mode is always GLOBALMV, no NEWMV remap exists,
      // and `me_stats`/`to_index` have no INTRA_FRAME slot.)
      if !mode_luma.is_intra() && fi.frame_type.has_inter() {
        if is_compound && mode_luma != PredictionMode::GLOBAL_GLOBALMV {
          let match0 = mv_stack[0].this_mv.row == mvs[0].row
            && mv_stack[0].this_mv.col == mvs[0].col;
          let match1 = mv_stack[0].comp_mv.row == mvs[1].row
            && mv_stack[0].comp_mv.col == mvs[1].col;

          let match2 = mv_stack[1].this_mv.row == mvs[0].row
            && mv_stack[1].this_mv.col == mvs[0].col;
          let match3 = mv_stack[1].comp_mv.row == mvs[1].row
            && mv_stack[1].comp_mv.col == mvs[1].col;

          let match4 = mv_stack.len() > 2 && mv_stack[2].this_mv == mvs[0];
          let match5 = mv_stack.len() > 2 && mv_stack[2].comp_mv == mvs[1];

          let match6 = mv_stack.len() > 3 && mv_stack[3].this_mv == mvs[0];
          let match7 = mv_stack.len() > 3 && mv_stack[3].comp_mv == mvs[1];

          mode_luma = if match0 && match1 {
            PredictionMode::NEAREST_NEARESTMV
          } else if match2 && match3 {
            PredictionMode::NEAR_NEAR0MV
          } else if match4 && match5 {
            PredictionMode::NEAR_NEAR1MV
          } else if match6 && match7 {
            PredictionMode::NEAR_NEAR2MV
          } else if match0 {
            PredictionMode::NEAREST_NEWMV
          } else if match1 {
            PredictionMode::NEW_NEARESTMV
          } else {
            PredictionMode::NEW_NEWMV
          };

          if mode_luma != PredictionMode::NEAREST_NEARESTMV
            && mvs[0].row == 0
            && mvs[0].col == 0
            && mvs[1].row == 0
            && mvs[1].col == 0
          {
            mode_luma = PredictionMode::GLOBAL_GLOBALMV;
          }
          mode_chroma = mode_luma;
        } else if !is_compound && mode_luma != PredictionMode::GLOBALMV {
          mode_luma = PredictionMode::NEWMV;
          for (c, m) in mv_stack.iter().take(4).zip(
            [
              PredictionMode::NEARESTMV,
              PredictionMode::NEAR0MV,
              PredictionMode::NEAR1MV,
              PredictionMode::NEAR2MV,
            ]
            .iter(),
          ) {
            if c.this_mv.row == mvs[0].row && c.this_mv.col == mvs[0].col {
              mode_luma = *m;
            }
          }
          if mode_luma == PredictionMode::NEWMV
            && mvs[0].row == 0
            && mvs[0].col == 0
          {
            mode_luma = if mv_stack.is_empty() {
              PredictionMode::NEARESTMV
            } else if mv_stack.len() == 1 {
              PredictionMode::NEAR0MV
            } else {
              PredictionMode::GLOBALMV
            };
          }
          mode_chroma = mode_luma;
        }

        save_block_motion(
          ts,
          part_decision.bsize,
          part_decision.bo,
          part_decision.ref_frames[0].to_index(),
          part_decision.mvs[0],
        );
      }

      // COOPT_LOOP trace: the topdown final encode of the chosen leaf — the
      // survivor-marking counterpart of the `encode_block_with_modes`
      // (bottomup/replay) site. Compiled out without the feature.
      #[cfg(feature = "cooptloop_trace")]
      crate::cooptloop_trace::commit_block(
        tile_bo.0.x as u16,
        tile_bo.0.y as u16,
        bsize as u8,
        mode_luma as u8,
        part_decision.tx_size as u8,
        skip,
        part_decision.rd_cost,
      );

      // FIXME: every final block that has gone through the RDO decision process is encoded twice
      cdef_coded = encode_block_pre_cdef(
        &fi.sequence,
        ts,
        cw,
        if cdef_coded { w_post_cdef } else { w_pre_cdef },
        bsize,
        tile_bo,
        skip,
      );
      encode_block_post_cdef(
        fi,
        ts,
        cw,
        if cdef_coded { w_post_cdef } else { w_pre_cdef },
        mode_luma,
        mode_chroma,
        part_decision.angle_delta,
        ref_frames,
        mvs,
        bsize,
        tile_bo,
        skip,
        cfl,
        tx_size,
        tx_type,
        mode_context,
        &mv_stack,
        RDOType::PixelDistRealRate,
        true,
        Some(enc_stats),
        part_decision.use_filter_intra,
        part_decision.filter_intra_mode,
        part_decision.palette.as_deref(),
        part_decision.palette_uv.as_deref(),
        parent_partition,
      );
    }
    PARTITION_SPLIT | PARTITION_HORZ | PARTITION_VERT | PARTITION_HORZ_4
    | PARTITION_VERT_4 | PARTITION_HORZ_A | PARTITION_HORZ_B
    | PARTITION_VERT_A | PARTITION_VERT_B => {
      if !rdo_output.part_modes.is_empty() {
        debug_assert!(can_split && !must_split);

        // The optimal prediction modes for each split block is known from an rdo_partition_decision() call
        // (this also covers HORZ_4/VERT_4/HORZ_A/HORZ_B/VERT_A/VERT_B: the candidate gate
        // above only ever offers them when fully contained, so they are only ever chosen
        // through this RDO path, never through the `must_split` branch below).
        //
        // `mode.bsize` (not the outer `subsize`) is the correct size for each recursion:
        // for the uniform splits (SPLIT/HORZ/VERT/HORZ_4/VERT_4) every child shares
        // `subsize`, so this was previously equivalent -- but HORZ_A/HORZ_B/VERT_A/VERT_B
        // mix two different child sizes (a quarter-size `bsize.subsize(SPLIT)` for the
        // "split again" side, `subsize` for the other), and `mode.bsize` (set by whichever
        // size `rdo_mode_decision` was actually called with, in `rdo_partition_simple`) is
        // the only value that's correct for every child of every partition type.
        for mode in rdo_output.part_modes {
          // Each block is subjected to a new splitting decision. `partition` (this level's
          // own decision) becomes the child's `parent_partition` -- e.g. every one of
          // HORZ_A's 3 children is tagged HORZ_A, matching libaom's `mbmi->partition`
          // (zenrav1e#27).
          encode_partition_topdown(
            fi,
            ts,
            cw,
            w_pre_cdef,
            w_post_cdef,
            mode.bsize,
            mode.bo,
            &Some(PartitionGroupParameters {
              rd_cost: mode.rd_cost,
              part_type: PartitionType::PARTITION_NONE,
              part_modes: [mode][..].try_into().unwrap(),
            }),
            inter_cfg,
            enc_stats,
            partition,
          )?;
        }
      } else {
        debug_assert!(must_split);
        let hbsw = subsize.width_mi(); // Half the block size width in blocks
        let hbsh = subsize.height_mi(); // Half the block size height in blocks
        let four_partitions = [
          tile_bo,
          TileBlockOffset(BlockOffset {
            x: tile_bo.0.x + hbsw,
            y: tile_bo.0.y,
          }),
          TileBlockOffset(BlockOffset {
            x: tile_bo.0.x,
            y: tile_bo.0.y + hbsh,
          }),
          TileBlockOffset(BlockOffset {
            x: tile_bo.0.x + hbsw,
            y: tile_bo.0.y + hbsh,
          }),
        ];
        let partitions = get_sub_partitions(&four_partitions, partition);

        partitions.iter().try_for_each(|&offset| {
          encode_partition_topdown(
            fi,
            ts,
            cw,
            w_pre_cdef,
            w_post_cdef,
            subsize,
            offset,
            &None,
            inter_cfg,
            enc_stats,
            // Always PARTITION_SPLIT here (see `debug_assert!(must_split)`
            // above; `must_split` only ever selects SPLIT).
            partition,
          )
        })?;
      }
    }
    _ => unreachable!(),
  }

  // Same rationale as the write_partition gate above: a forced-leaf child
  // never had its own partition decision, so it must not get its own
  // context update either -- the enclosing HORZ_A/HORZ_B/VERT_A/VERT_B
  // already updated the context for this whole region one level up.
  if is_square
    && bsize >= BlockSize::BLOCK_8X8
    && !is_forced_leaf_child
    && (bsize == BlockSize::BLOCK_8X8
      || partition != PartitionType::PARTITION_SPLIT)
  {
    // HORZ_A/HORZ_B/VERT_A/VERT_B cover the same `bsize`-sized region as
    // every other partition type, but split it into two DIFFERENT-size
    // context regions (mirrors libaom's `update_ext_partition_context`,
    // `av1/common/av1_common_int.h`): the "split again" side gets tagged
    // with the finer quarter size (`bsize2`), the "whole" side with
    // `subsize` itself. Every other type (including HORZ_4/VERT_4) keeps
    // the single-call form -- their children all share one size, so one
    // context update over the whole `bsize` region already matches
    // libaom's non-mixed cases. Both calls below cover a `subsize`-sized
    // region (the top/bottom or left/right half), matching libaom exactly.
    match partition {
      PartitionType::PARTITION_HORZ_A => {
        let bsize2 = bsize.subsize(PartitionType::PARTITION_SPLIT).unwrap();
        cw.bc.update_partition_context(tile_bo, bsize2, subsize); // top
        cw.bc.update_partition_context(
          tile_bo.with_offset(0, hbs as isize),
          subsize,
          subsize,
        ); // bottom
      }
      PartitionType::PARTITION_HORZ_B => {
        let bsize2 = bsize.subsize(PartitionType::PARTITION_SPLIT).unwrap();
        cw.bc.update_partition_context(tile_bo, subsize, subsize); // top
        cw.bc.update_partition_context(
          tile_bo.with_offset(0, hbs as isize),
          bsize2,
          subsize,
        ); // bottom
      }
      PartitionType::PARTITION_VERT_A => {
        let bsize2 = bsize.subsize(PartitionType::PARTITION_SPLIT).unwrap();
        cw.bc.update_partition_context(tile_bo, bsize2, subsize); // left
        cw.bc.update_partition_context(
          tile_bo.with_offset(hbs as isize, 0),
          subsize,
          subsize,
        ); // right
      }
      PartitionType::PARTITION_VERT_B => {
        let bsize2 = bsize.subsize(PartitionType::PARTITION_SPLIT).unwrap();
        cw.bc.update_partition_context(tile_bo, subsize, subsize); // left
        cw.bc.update_partition_context(
          tile_bo.with_offset(hbs as isize, 0),
          bsize2,
          subsize,
        ); // right
      }
      _ => {
        cw.bc.update_partition_context(tile_bo, subsize, bsize);
      }
    }
  }

  Ok(())
}

fn get_initial_cdfcontext<T: Pixel>(
  fi: &FrameInvariants<T>,
) -> Box<CDFContext> {
  let cdf = if fi.primary_ref_frame == PRIMARY_REF_NONE {
    None
  } else {
    let ref_frame_idx = fi.ref_frames[fi.primary_ref_frame as usize] as usize;
    let ref_frame = fi.rec_buffer.frames[ref_frame_idx].as_ref();
    ref_frame.map(|rec| rec.cdfs.clone())
  };

  // return the retrieved instance if any, a new one otherwise
  cdf.unwrap_or_else(|| Box::new(CDFContext::new(fi.base_q_idx)))
}

#[profiling::function]
fn encode_tile_group<T: Pixel>(
  fi: &FrameInvariants<T>, fs: &mut FrameState<T>, inter_cfg: &InterConfig,
  #[cfg(feature = "stop")] frame_pulse: &dyn how_far::Pulse,
) -> Result<Vec<u8>, EncoderStatus> {
  let planes =
    if fi.sequence.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
  let mut blocks = FrameBlocks::new(fi.w_in_b, fi.h_in_b);
  let ti = &fi.sequence.tiling;

  // Frame-header loop-filter sharpness (AV1 5.9.11). Decided once per
  // frame BEFORE any tile encodes so every consumer prices the same
  // thresholds the decoder will apply: the delayed-loopfilter RDO inside
  // the tiles, the frame-level deblock level search, the final filter
  // pass, and the header write. Lossless frames code no loop-filter
  // params (write_deblock_filter_b returns early), so keep the default 0.
  fs.deblock.sharpness = if fi.is_lossless() { 0 } else { fi.lf_sharpness() };

  let initial_cdf = get_initial_cdfcontext(fi);
  // dynamic allocation: once per frame
  let mut cdfs = vec![*initial_cdf; ti.tile_count()];

  let (raw_tiles, stats): (Vec<_>, Vec<_>) = ti
    .tile_iter_mut(fs, &mut blocks)
    .zip(cdfs.iter_mut())
    .collect::<Vec<_>>()
    .into_par_iter()
    .map(|(mut ctx, cdf)| {
      #[cfg(feature = "stop")]
      {
        encode_tile(fi, &mut ctx.ts, cdf, &mut ctx.tb, inter_cfg, frame_pulse)
      }
      #[cfg(not(feature = "stop"))]
      {
        encode_tile(fi, &mut ctx.ts, cdf, &mut ctx.tb, inter_cfg)
      }
    })
    .collect::<Result<Vec<_>, _>>()?
    .into_iter()
    .unzip();

  for tile_stats in stats {
    fs.enc_stats += &tile_stats;
  }

  // In lossless mode, all loop filters are disabled (deblocking, CDEF, LRF).
  // Likewise when `allow_intrabc`: the AV1 spec hard-disables every in-loop
  // filter for the frame (the header codes no filter params at all), so the
  // encoder must not apply them to its reconstruction either.
  if !fi.is_lossless() && !fi.allow_intrabc {
    /* Frame deblocking operates over a single large tile wrapping the
     * frame rather than the frame itself so that deblocking is
     * available inside RDO when needed */
    let levels = fs.apply_tile_state_mut(|ts| {
      let rec = &mut ts.rec;
      deblock_filter_optimize(
        fi,
        &rec.as_const(),
        &ts.input.as_tile(),
        &blocks.as_tile_blocks(),
        fi.width,
        fi.height,
        ts.deblock.sharpness,
      )
    });
    fs.deblock.levels = levels;

    if fs.deblock.levels[0] != 0 || fs.deblock.levels[1] != 0 {
      fs.apply_tile_state_mut(|ts| {
        let rec = &mut ts.rec;
        deblock_filter_frame(
          ts.deblock,
          rec,
          &blocks.as_tile_blocks(),
          fi.width,
          fi.height,
          fi.sequence.bit_depth,
          planes,
        );
      });
    }

    if fi.sequence.enable_restoration {
      // Until the loop filters are better pipelined, we'll need to keep
      // around a copy of both the deblocked and cdeffed frame.
      let deblocked_frame = (*fs.rec).clone();

      if fi.sequence.enable_cdef {
        fs.apply_tile_state_mut(|ts| {
          let rec = &mut ts.rec;
          cdef_filter_tile(
            fi,
            &deblocked_frame,
            &blocks.as_tile_blocks(),
            rec,
          );
        });
      }
      fs.restoration.lrf_filter_frame(
        Arc::get_mut(&mut fs.rec).unwrap(),
        &deblocked_frame,
        fi,
      );
    } else if fi.sequence.enable_cdef {
      let deblocked_frame = (*fs.rec).clone();
      fs.apply_tile_state_mut(|ts| {
        let rec = &mut ts.rec;
        cdef_filter_tile(fi, &deblocked_frame, &blocks.as_tile_blocks(), rec);
      });
    }
  }

  let (idx_max, max_len) = raw_tiles
    .iter()
    .map(Vec::len)
    .enumerate()
    .max_by_key(|&(_, len)| len)
    .unwrap();

  if !fi.disable_frame_end_update_cdf {
    // use the biggest tile (in bytes) for CDF update
    fs.context_update_tile_id = idx_max;
    *fs.cdfs = cdfs[idx_max];
    fs.cdfs.reset_counts();
  }

  let max_tile_size_bytes = ILog::ilog(max_len).div_ceil(8) as u32;
  debug_assert!(max_tile_size_bytes > 0 && max_tile_size_bytes <= 4);
  fs.max_tile_size_bytes = max_tile_size_bytes;

  Ok(build_raw_tile_group(ti, &raw_tiles, max_tile_size_bytes))
}

fn build_raw_tile_group(
  ti: &TilingInfo, raw_tiles: &[Vec<u8>], max_tile_size_bytes: u32,
) -> Vec<u8> {
  // <https://aomediacodec.github.io/av1-spec/#general-tile-group-obu-syntax>
  let mut raw = Vec::new();
  let mut bw = BitWriter::endian(&mut raw, BigEndian);
  if ti.cols * ti.rows > 1 {
    // tile_start_and_end_present_flag
    bw.write_bit(false).unwrap();
  }
  bw.byte_align().unwrap();
  for (i, raw_tile) in raw_tiles.iter().enumerate() {
    let last = raw_tiles.len() - 1;
    if i != last {
      let tile_size_minus_1 = raw_tile.len() - 1;
      bw.write_le(max_tile_size_bytes, tile_size_minus_1 as u64).unwrap();
    }
    bw.write_bytes(raw_tile).unwrap();
  }
  raw
}

pub struct SBSQueueEntry {
  pub sbo: TileSuperBlockOffset,
  pub lru_index: [i32; MAX_PLANES],
  pub cdef_coded: bool,
  pub w_pre_cdef: WriterBase<WriterRecorder>,
  pub w_post_cdef: WriterBase<WriterRecorder>,
}

#[profiling::function]
fn check_lf_queue<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut WriterBase<WriterEncoder>,
  sbs_q: &mut VecDeque<SBSQueueEntry>, last_lru_ready: &mut [i32; 3],
  last_lru_rdoed: &mut [i32; 3], last_lru_coded: &mut [i32; 3],
  deblock_p: bool,
) {
  let mut check_queue = true;
  let planes = if fi.sequence.chroma_sampling == ChromaSampling::Cs400 {
    1
  } else {
    MAX_PLANES
  };

  // Walk queue from the head, see if anything is ready for RDO and flush
  while check_queue {
    if let Some(qe) = sbs_q.front_mut() {
      for pli in 0..planes {
        if qe.lru_index[pli] > last_lru_ready[pli] {
          check_queue = false;
          break;
        }
      }
      if check_queue {
        // yes, this entry is ready
        if qe.cdef_coded || fi.sequence.enable_restoration {
          // only RDO once for a given LRU.

          // One quirk worth noting: LRUs in different planes
          // may be different sizes; eg, one chroma LRU may
          // cover four luma LRUs. However, we won't get here
          // until all are ready for RDO because the smaller
          // ones all fit inside the biggest, and the biggest
          // doesn't trigger until everything is done.

          // RDO happens on all LRUs within the confines of the
          // biggest, all together.  If any of this SB's planes'
          // LRUs are RDOed, in actuality they all are.

          // SBs tagged with a lru index of -1 are ignored in
          // LRU coding/rdoing decisions (but still need to rdo
          // for cdef).
          let mut already_rdoed = false;
          for pli in 0..planes {
            if qe.lru_index[pli] != -1
              && qe.lru_index[pli] <= last_lru_rdoed[pli]
            {
              already_rdoed = true;
              break;
            }
          }
          if !already_rdoed && !fi.allow_intrabc {
            rdo_loop_decision(qe.sbo, fi, ts, cw, w, deblock_p);
            for pli in 0..planes {
              if qe.lru_index[pli] != -1
                && last_lru_rdoed[pli] < qe.lru_index[pli]
              {
                last_lru_rdoed[pli] = qe.lru_index[pli];
              }
            }
          }
        }
        // write LRF information
        if !fi.allow_intrabc
          && fi.sequence.enable_restoration
          && !fi.is_lossless()
        {
          for pli in 0..planes {
            if qe.lru_index[pli] != -1
              && last_lru_coded[pli] < qe.lru_index[pli]
            {
              last_lru_coded[pli] = qe.lru_index[pli];
              cw.write_lrf(w, &mut ts.restoration, qe.sbo, pli);
            }
          }
        }
        // Now that loop restoration is coded, we can replay the initial block bits
        qe.w_pre_cdef.replay(w);
        // Now code CDEF into the middle of the block
        if qe.cdef_coded {
          let cdef_index = cw.bc.blocks.get_cdef(qe.sbo);
          cw.write_cdef(w, cdef_index, fi.cdef_bits);
          // Code queued symbols that come after the CDEF index
          qe.w_post_cdef.replay(w);
        }
        sbs_q.pop_front();
      }
    } else {
      check_queue = false;
    }
  }
}

#[profiling::function]
fn encode_tile<'a, T: Pixel>(
  fi: &FrameInvariants<T>, ts: &'a mut TileStateMut<'_, T>,
  fc: &'a mut CDFContext, blocks: &'a mut TileBlocksMut<'a>,
  inter_cfg: &InterConfig,
  #[cfg(feature = "stop")] frame_pulse: &dyn how_far::Pulse,
) -> Result<(Vec<u8>, EncoderStats), EncoderStatus> {
  let mut enc_stats = EncoderStats::default();
  let mut w = WriterEncoder::new();
  let planes =
    if fi.sequence.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };

  let bc = BlockContext::new(blocks);
  let mut cw = ContextWriter::new(fc, bc);
  let mut sbs_q: VecDeque<SBSQueueEntry> = VecDeque::new();
  let mut last_lru_ready = [-1; 3];
  let mut last_lru_rdoed = [-1; 3];
  let mut last_lru_coded = [-1; 3];

  // Delta-q predictor resets to the frame base qindex at each tile start
  // (AV1 spec 7.11.2: `CurrentQIndex = base_q_idx` in `init_symbol`).
  ts.last_qidx = fi.base_q_idx;
  ts.sb_qindex = fi.base_q_idx;

  // On intraBC frames, build the tile's source-hash candidate table up
  // front (chunk B of the intraBC program): exact-match lookups during the
  // block search replace an exhaustive whole-tile pixel search. Encoder-
  // side only — candidates feed the ordinary validity + SAD + RD trial
  // machinery.
  if fi.allow_intrabc && fi.config.speed_settings.prediction.intrabc_hash {
    ts.intrabc_hash = Some(Box::new(
      crate::intrabc_hash::IntrabcHashTable::build(&ts.input_tile.planes[0]),
    ));
  }

  // main loop
  for sby in 0..ts.sb_height {
    cw.bc.reset_left_contexts(planes);

    for sbx in 0..ts.sb_width {
      fi.check_stop()?;
      cw.fc_log.clear();

      let tile_sbo = TileSuperBlockOffset(SuperBlockOffset { x: sbx, y: sby });
      let mut sbs_qe = SBSQueueEntry {
        sbo: tile_sbo,
        lru_index: [-1; MAX_PLANES],
        cdef_coded: false,
        w_pre_cdef: WriterRecorder::new(),
        w_post_cdef: WriterRecorder::new(),
      };

      let tile_bo = tile_sbo.block_offset(0, 0);
      cw.bc.cdef_coded = false;
      cw.bc.code_deltas = fi.delta_q_present;

      if fi.delta_q_present {
        // Fix this superblock's coded qindex before any partition search:
        // the delta is coded against the running per-tile predictor, which
        // only advances between superblocks, so trials and the final encode
        // all see one consistent (delta, qindex) pair.
        let target = fi
          .coded_frame_data
          .as_ref()
          .filter(|cfd| !cfd.sb_qindex.is_empty())
          .map(|cfd| {
            let frame_sbo = ts.to_frame_super_block_offset(tile_sbo).0;
            cfd.sb_qindex[frame_sbo.y * cfd.sb_qindex_cols() + frame_sbo.x]
          })
          .unwrap_or(fi.base_q_idx);
        let (_, sb_qindex) =
          select_sb_delta_q(target, ts.last_qidx, fi.delta_q_res_log2);
        ts.sb_qindex = sb_qindex;
      }

      let is_straddle_sbx =
        tile_bo.0.x + BlockSize::BLOCK_64X64.width_mi() > ts.mi_width;
      let is_straddle_sby =
        tile_bo.0.y + BlockSize::BLOCK_64X64.height_mi() > ts.mi_height;

      // Encode SuperBlock
      if fi.config.speed_settings.partition.encode_bottomup
        || is_straddle_sbx
        || is_straddle_sby
      {
        encode_partition_bottomup(
          fi,
          ts,
          &mut cw,
          &mut sbs_qe.w_pre_cdef,
          &mut sbs_qe.w_post_cdef,
          BlockSize::BLOCK_64X64,
          tile_bo,
          f64::MAX,
          inter_cfg,
          &mut enc_stats,
        )?;
      } else {
        encode_partition_topdown(
          fi,
          ts,
          &mut cw,
          &mut sbs_qe.w_pre_cdef,
          &mut sbs_qe.w_post_cdef,
          BlockSize::BLOCK_64X64,
          tile_bo,
          &None,
          inter_cfg,
          &mut enc_stats,
          // Top of the superblock: no enclosing split.
          PartitionType::PARTITION_NONE,
        )?;
      }

      if fi.delta_q_present {
        // Advance the delta-q predictor exactly like a decoder: only if the
        // superblock actually coded a `delta_q_index` symbol. The one case
        // it didn't: the final encode chose a single SB-sized skip block
        // (spec: `MiSize == sbSize && skip` omits the element), in which
        // case the decoder keeps its previous qindex. The corner block's
        // final size/skip state is authoritative here — the final encode
        // was the last writer.
        let corner = &cw.bc.blocks[tile_bo];
        let delta_q_coded =
          corner.bsize != BlockSize::BLOCK_64X64 || !corner.skip;
        if delta_q_coded {
          ts.last_qidx = ts.sb_qindex;
        }
      }

      {
        let mut check_queue = false;
        // queue our superblock for when the LRU is complete
        sbs_qe.cdef_coded = cw.bc.cdef_coded;
        for pli in 0..planes {
          if let Some((lru_x, lru_y)) =
            ts.restoration.planes[pli].restoration_unit_index(tile_sbo, false)
          {
            let lru_index = ts.restoration.planes[pli]
              .restoration_unit_countable(lru_x, lru_y)
              as i32;
            sbs_qe.lru_index[pli] = lru_index;
            if ts.restoration.planes[pli]
              .restoration_unit_last_sb_for_rdo(fi, ts.sbo, tile_sbo)
            {
              last_lru_ready[pli] = lru_index;
              check_queue = true;
            }
          } else {
            // we're likely in an area stretched into a new tile
            // tag this SB to be ignored in LRU decisions
            sbs_qe.lru_index[pli] = -1;
            check_queue = true;
          }
        }
        sbs_q.push_back(sbs_qe);

        if check_queue && !fi.sequence.enable_delayed_loopfilter_rdo {
          check_lf_queue(
            fi,
            ts,
            &mut cw,
            &mut w,
            &mut sbs_q,
            &mut last_lru_ready,
            &mut last_lru_rdoed,
            &mut last_lru_coded,
            true,
          );
        }
      }

      #[cfg(feature = "stop")]
      {
        if how_far::Report::may_report(frame_pulse) {
          how_far::Report::advance(frame_pulse, 1);
        }
      }
    }
  }

  if fi.sequence.enable_delayed_loopfilter_rdo && fi.is_lossless() {
    // Lossless skips deblock RDO entirely, but with delayed-loopfilter
    // RDO the queue still owns the superblock writes — drain it or the
    // tile ends with unwritten SBs.
    check_lf_queue(
      fi,
      ts,
      &mut cw,
      &mut w,
      &mut sbs_q,
      &mut last_lru_ready,
      &mut last_lru_rdoed,
      &mut last_lru_coded,
      false,
    );
  } else if fi.sequence.enable_delayed_loopfilter_rdo {
    // Solve deblocking for just this tile
    let deblock_levels = deblock_filter_optimize(
      fi,
      &ts.rec.as_const(),
      &ts.input_tile,
      &cw.bc.blocks.as_const(),
      fi.width,
      fi.height,
      ts.deblock.sharpness,
    );

    if deblock_levels[0] != 0 || deblock_levels[1] != 0 {
      // copy reconstruction to a temp frame to restore it later
      let rec_copy = if planes == 3 {
        vec![
          ts.rec.planes[0].scratch_copy(),
          ts.rec.planes[1].scratch_copy(),
          ts.rec.planes[2].scratch_copy(),
        ]
      } else {
        vec![ts.rec.planes[0].scratch_copy()]
      };

      // copy ts.deblock because we need to set some of our own values here
      let mut deblock_copy = *ts.deblock;
      deblock_copy.levels = deblock_levels;

      // temporarily deblock the reference
      deblock_filter_frame(
        &deblock_copy,
        &mut ts.rec,
        &cw.bc.blocks.as_const(),
        fi.width,
        fi.height,
        fi.sequence.bit_depth,
        planes,
      );

      // rdo lf and write
      check_lf_queue(
        fi,
        ts,
        &mut cw,
        &mut w,
        &mut sbs_q,
        &mut last_lru_ready,
        &mut last_lru_rdoed,
        &mut last_lru_coded,
        false,
      );

      // copy original reference back in
      for pli in 0..planes {
        let dst = &mut ts.rec.planes[pli];
        let src = &rec_copy[pli];
        for (dst_row, src_row) in dst.rows_iter_mut().zip(src.rows_iter()) {
          for (out, input) in dst_row.iter_mut().zip(src_row) {
            *out = *input;
          }
        }
      }
    } else {
      // rdo lf and write
      check_lf_queue(
        fi,
        ts,
        &mut cw,
        &mut w,
        &mut sbs_q,
        &mut last_lru_ready,
        &mut last_lru_rdoed,
        &mut last_lru_coded,
        false,
      );
    }
  }

  assert!(
    sbs_q.is_empty(),
    "Superblock queue not empty in tile at offset {}:{}",
    ts.sbo.0.x,
    ts.sbo.0.y
  );
  Ok((w.done(), enc_stats))
}

#[allow(unused)]
fn write_tile_group_header(tile_start_and_end_present_flag: bool) -> Vec<u8> {
  let mut buf = Vec::new();
  {
    let mut bw = BitWriter::endian(&mut buf, BigEndian);
    bw.write_bit(tile_start_and_end_present_flag).unwrap();
    bw.byte_align().unwrap();
  }
  buf
}

/// Write a packet containing only the placeholder that tells the decoder
/// to present the already decoded frame present at `frame_to_show_map_idx`
///
/// See `av1-spec` Section 6.8.2 and 7.18.
///
/// # Panics
///
/// - If the frame packets cannot be written
#[profiling::function]
pub fn encode_show_existing_frame<T: Pixel>(
  fi: &FrameInvariants<T>, fs: &mut FrameState<T>, inter_cfg: &InterConfig,
) -> Vec<u8> {
  debug_assert!(fi.is_show_existing_frame());
  let obu_extension = 0;

  let mut packet = Vec::new();

  if fi.frame_type == FrameType::KEY {
    write_key_frame_obus(&mut packet, fi, obu_extension).unwrap();
  }

  for t35 in fi.t35_metadata.iter() {
    let mut t35_buf = Vec::new();
    let mut t35_bw = BitWriter::endian(&mut t35_buf, BigEndian);
    t35_bw.write_t35_metadata_obu(t35).unwrap();
    packet.write_all(&t35_buf).unwrap();
    t35_buf.clear();
  }

  let mut buf1 = Vec::new();
  let mut buf2 = Vec::new();
  {
    let mut bw2 = BitWriter::endian(&mut buf2, BigEndian);
    bw2.write_frame_header_obu(fi, fs, inter_cfg).unwrap();
  }

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_obu_header(ObuType::OBU_FRAME_HEADER, obu_extension).unwrap();
  }
  packet.write_all(&buf1).unwrap();
  buf1.clear();

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_uleb128(buf2.len() as u64).unwrap();
  }
  packet.write_all(&buf1).unwrap();
  buf1.clear();

  packet.write_all(&buf2).unwrap();
  buf2.clear();

  let map_idx = fi.frame_to_show_map_idx as usize;
  if let Some(ref rec) = fi.rec_buffer.frames[map_idx] {
    let fs_rec = Arc::get_mut(&mut fs.rec).unwrap();
    let planes =
      if fi.sequence.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
    for p in 0..planes {
      fs_rec.planes[p].data.copy_from_slice(&rec.frame.planes[p].data);
    }
  }
  packet
}

fn get_initial_segmentation<T: Pixel>(
  fi: &FrameInvariants<T>,
) -> SegmentationState {
  let segmentation = if fi.primary_ref_frame == PRIMARY_REF_NONE {
    None
  } else {
    let ref_frame_idx = fi.ref_frames[fi.primary_ref_frame as usize] as usize;
    let ref_frame = fi.rec_buffer.frames[ref_frame_idx].as_ref();
    ref_frame.map(|rec| rec.segmentation)
  };

  // return the retrieved instance if any, a new one otherwise
  segmentation.unwrap_or_default()
}

/// # Panics
///
/// - If the frame packets cannot be written
pub fn encode_frame<T: Pixel>(
  fi: &FrameInvariants<T>, fs: &mut FrameState<T>, inter_cfg: &InterConfig,
) -> Result<Vec<u8>, EncoderStatus> {
  #[cfg(feature = "stop")]
  {
    let superblocks = (fi.sb_width as u64).saturating_mul(fi.sb_height as u64);
    // Superblock units dominate the count; one terminal unit accounts for the
    // frame-level filter/packaging tail. Reserve these units on the single
    // caller-owned leaf before this encode pass. Trial and output encodes both
    // reserve independently, so later frames and positive-bitrate rate control
    // cannot exhaust a one-frame child plan.
    let total = superblocks.saturating_add(1);
    fi.stop.add_frame_units(total);
    encode_frame_impl(fi, fs, inter_cfg, fi.stop.pulse())
  }

  #[cfg(not(feature = "stop"))]
  {
    encode_frame_impl(fi, fs, inter_cfg)
  }
}

#[profiling::function]
fn encode_frame_impl<T: Pixel>(
  fi: &FrameInvariants<T>, fs: &mut FrameState<T>, inter_cfg: &InterConfig,
  #[cfg(feature = "stop")] frame_pulse: &dyn how_far::Pulse,
) -> Result<Vec<u8>, EncoderStatus> {
  debug_assert!(!fi.is_show_existing_frame());
  let obu_extension = 0;

  let mut packet = Vec::new();

  if fi.enable_segmentation {
    fs.segmentation = get_initial_segmentation(fi);
    segmentation_optimize(fi, fs);
  }
  #[cfg(feature = "stop")]
  let tile_group = encode_tile_group(fi, fs, inter_cfg, frame_pulse)?;
  #[cfg(not(feature = "stop"))]
  let tile_group = encode_tile_group(fi, fs, inter_cfg)?;

  if fi.frame_type == FrameType::KEY {
    write_key_frame_obus(&mut packet, fi, obu_extension).unwrap();
  }

  for t35 in fi.t35_metadata.iter() {
    let mut t35_buf = Vec::new();
    let mut t35_bw = BitWriter::endian(&mut t35_buf, BigEndian);
    t35_bw.write_t35_metadata_obu(t35).unwrap();
    packet.write_all(&t35_buf).unwrap();
    t35_buf.clear();
  }

  let mut buf1 = Vec::new();
  let mut buf2 = Vec::new();
  {
    let mut bw2 = BitWriter::endian(&mut buf2, BigEndian);
    bw2.write_frame_header_obu(fi, fs, inter_cfg).unwrap();
  }

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_obu_header(ObuType::OBU_FRAME, obu_extension).unwrap();
  }
  packet.write_all(&buf1).unwrap();
  buf1.clear();

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_uleb128((buf2.len() + tile_group.len()) as u64).unwrap();
  }
  packet.write_all(&buf1).unwrap();
  buf1.clear();

  packet.write_all(&buf2).unwrap();
  buf2.clear();

  packet.write_all(&tile_group).unwrap();
  #[cfg(feature = "stop")]
  {
    if how_far::Report::may_report(frame_pulse) {
      how_far::Report::advance(frame_pulse, 1);
    }
  }
  Ok(packet)
}

pub fn update_rec_buffer<T: Pixel>(
  output_frameno: u64, fi: &mut FrameInvariants<T>, fs: &FrameState<T>,
) {
  let rfs = Arc::new(ReferenceFrame {
    order_hint: fi.order_hint,
    width: fi.width as u32,
    height: fi.height as u32,
    render_width: fi.render_width,
    render_height: fi.render_height,
    frame: fs.rec.clone(),
    input_hres: fs.input_hres.clone(),
    input_qres: fs.input_qres.clone(),
    cdfs: fs.cdfs.clone(),
    frame_me_stats: fs.frame_me_stats.clone(),
    output_frameno,
    segmentation: fs.segmentation,
  });
  for i in 0..REF_FRAMES {
    if (fi.refresh_frame_flags & (1 << i)) != 0 {
      fi.rec_buffer.frames[i] = Some(Arc::clone(&rfs));
      fi.rec_buffer.deblock[i] = fs.deblock;
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;

  /// `chroma_shared_with_neighbour` must agree with dav1d's
  /// `is_sub8x8 = bw4 == ss_hor || bh4 == ss_ver` for every block size in
  /// 4:2:0 -- including the 4:1 / 1:4 slivers BLOCK_4X16 / BLOCK_16X4,
  /// which the former `bsize < BLOCK_8X8` test missed (BlockSize's
  /// ordering is partial, so both compare as neither), leaving their
  /// joint chroma block predicted from a single MV and diverging from
  /// every decoder. 4:4:4 shares no chroma block at all.
  #[test]
  fn chroma_sharing_matches_dav1d_sub8x8() {
    use BlockSize::*;
    let sizes = [
      BLOCK_4X4,
      BLOCK_4X8,
      BLOCK_8X4,
      BLOCK_8X8,
      BLOCK_8X16,
      BLOCK_16X8,
      BLOCK_16X16,
      BLOCK_16X32,
      BLOCK_32X16,
      BLOCK_32X32,
      BLOCK_32X64,
      BLOCK_64X32,
      BLOCK_64X64,
      BLOCK_4X16,
      BLOCK_16X4,
      BLOCK_8X32,
      BLOCK_32X8,
      BLOCK_16X64,
      BLOCK_64X16,
    ];
    let mut shared_420 = Vec::new();
    for bsize in sizes {
      // dav1d, 4:2:0 (ss_hor = ss_ver = 1).
      let (bw4, bh4) = (bsize.width_mi(), bsize.height_mi());
      let dav1d_sub8x8 = bw4 == 1 || bh4 == 1;
      assert_eq!(
        chroma_shared_with_neighbour(bsize, 1, 1),
        dav1d_sub8x8,
        "{bsize:?} in 4:2:0"
      );
      // 4:4:4 subsamples nothing, so no block shares its chroma.
      assert!(!chroma_shared_with_neighbour(bsize, 0, 0), "{bsize:?} 4:4:4");
      if dav1d_sub8x8 {
        shared_420.push(bsize);
      }
    }
    assert_eq!(
      shared_420,
      vec![BLOCK_4X4, BLOCK_4X8, BLOCK_8X4, BLOCK_4X16, BLOCK_16X4],
      "every size taking the joint-chroma path needs a handler in \
       motion_compensate"
    );
  }

  #[test]
  fn check_partition_types_order() {
    assert_eq!(
      RAV1E_PARTITION_TYPES[RAV1E_PARTITION_TYPES.len() - 1],
      PartitionType::PARTITION_SPLIT
    );
  }

  #[test]
  fn variance_boost_deep_ramp_endpoints_and_identity() {
    // None = flat base strength at every variance (the byte-identity leg).
    for var in [1u64, 4, 16, 64, 1024, 1 << 20] {
      assert_eq!(variance_boost_effective_strength(var, 1.0, None), 1.0);
    }
    // Deep ramp (4.5 @ var=1, ceiling log2=4 => var 16): endpoints exact,
    // interior linear in log2(var), above-ceiling = base.
    let deep = Some((4.5, 4u8));
    assert_eq!(variance_boost_effective_strength(1, 1.0, deep), 4.5);
    assert_eq!(variance_boost_effective_strength(16, 1.0, deep), 1.0);
    assert_eq!(variance_boost_effective_strength(1024, 1.0, deep), 1.0);
    let mid = variance_boost_effective_strength(4, 1.0, deep); // log2(4)=2
    assert!((mid - (4.5 + (1.0 - 4.5) * 0.5)).abs() < 1e-12, "mid={mid}");
    // var=0 is treated as var=1 (octile helper never emits 0, but the
    // ramp must not produce -inf through log2(0)).
    assert_eq!(variance_boost_effective_strength(0, 1.0, deep), 4.5);
    // Inverted ramp (deep below base) stays finite at the endpoints.
    let inv = Some((0.0, 4u8));
    assert_eq!(variance_boost_effective_strength(1, 1.0, inv), 0.0);
    assert_eq!(variance_boost_effective_strength(16, 1.0, inv), 1.0);
  }

  /// Decoder mirror of the per-SB `delta_q_index` reconstruction
  /// (dav1d/rav1d `decode_b`): `clip(prev + units << res_log2, 1, 255)`.
  fn decoder_qindex(prev: u8, units: i32, res_log2: u8) -> u8 {
    (prev as i32 + (units << res_log2)).clamp(1, 255) as u8
  }

  #[test]
  fn select_sb_delta_q_roundtrips_against_decoder() {
    // Every (target, predictor, resolution) must reconstruct on the decoder
    // side to exactly the qindex the encoder plans to quantize with, and
    // the delta must be representable without relying on the decoder clamp.
    for res_log2 in 0..=3u8 {
      for prev in [1u8, 2, 5, 80, 128, 200, 254, 255] {
        for target in [1u8, 2, 3, 40, 79, 80, 81, 128, 160, 254, 255] {
          let (units, qidx) = select_sb_delta_q(target, prev, res_log2);
          assert_eq!(
            decoder_qindex(prev, units, res_log2),
            qidx,
            "target={target} prev={prev} res_log2={res_log2}"
          );
          assert!((1..=255).contains(&(qidx as i32)));
          // The reconstruction must land within one step of the target
          // (deadzone rounding), except when the range clamp binds.
          let step = 1i32 << res_log2;
          assert!(
            (qidx as i32 - target as i32).abs() <= step,
            "target={target} prev={prev} res_log2={res_log2} qidx={qidx}"
          );
        }
      }
    }
  }

  #[test]
  fn select_sb_delta_q_zero_delta_when_target_equals_predictor() {
    for res_log2 in 0..=3u8 {
      for q in [1u8, 33, 128, 255] {
        let (units, qidx) = select_sb_delta_q(q, q, res_log2);
        assert_eq!(units, 0);
        assert_eq!(qidx, q);
      }
    }
  }

  #[test]
  fn select_sb_delta_q_matches_aom_deadzone_rounding() {
    // libaom `av1_adjust_q_from_delta_q_res`: abs delta is rounded with a
    // res/4 deadzone: (abs + res/4) & ~(res-1). Spot-check a few values.
    // res 8: raw 5 -> (5+2)&~7 = 0; raw 6 -> (6+2)&~7 = 8.
    assert_eq!(select_sb_delta_q(105, 100, 3), (0, 100));
    assert_eq!(select_sb_delta_q(106, 100, 3), (1, 108));
    assert_eq!(select_sb_delta_q(94, 100, 3), (-1, 92));
    assert_eq!(select_sb_delta_q(95, 100, 3), (0, 100));
    // res 1: exact.
    assert_eq!(select_sb_delta_q(93, 100, 0), (-7, 93));
  }

  #[test]
  fn octile5_full_superblock_matches_aom_indices() {
    // 64 ascending values sort to identity; libaom samples sorted indices
    // 31/39/47 with 1:2:1 smoothing and +2 rounding.
    let mut v: [u32; 64] = core::array::from_fn(|i| (i as u32) * 10);
    let got = octile5_smoothed_variance(&mut v);
    assert_eq!(got, (310u64 + 2 * 390 + 470 + 2) / 4);
  }

  #[test]
  fn octile5_handles_partial_superblocks() {
    assert_eq!(octile5_smoothed_variance(&mut [7]), 7);
    // All-zero variance clamps to 1 (aom's flat-patch rule).
    assert_eq!(octile5_smoothed_variance(&mut [0; 64]), 1);
    let mut v = [5u32; 3];
    assert_eq!(octile5_smoothed_variance(&mut v), 5);
  }

  #[test]
  fn variance_boost_flat_blocks_boosted_busy_blocks_not() {
    let bd = 8;
    let base_q_idx = 128u8;
    let base_q = crate::quantize::ac_q(base_q_idx, 0, bd).get() as f64;

    // At or above the variance-1024 crossover: no boost, at any strength.
    for strength in [1.0, 3.0, 6.0] {
      for var in [1024u64, 4096, 1 << 20] {
        assert_eq!(
          variance_boost_sb_qindex(var, strength, base_q_idx, base_q, bd),
          base_q_idx,
          "var={var} strength={strength}"
        );
      }
    }

    // Strength 0: no boost anywhere.
    assert_eq!(
      variance_boost_sb_qindex(1, 0.0, base_q_idx, base_q, bd),
      base_q_idx
    );

    // Flat superblocks are boosted, monotonically in flatness and strength.
    let flat = variance_boost_sb_qindex(1, 3.0, base_q_idx, base_q, bd);
    let mid = variance_boost_sb_qindex(100, 3.0, base_q_idx, base_q, bd);
    assert!(flat < mid, "flat={flat} mid={mid}");
    assert!(mid < base_q_idx, "mid={mid}");
    let flat_strong = variance_boost_sb_qindex(1, 6.0, base_q_idx, base_q, bd);
    assert!(flat_strong <= flat, "flat_strong={flat_strong} flat={flat}");

    // Always stays lossy.
    for base in [1u8, 2, 10, 60] {
      let q = crate::quantize::ac_q(base, 0, bd).get() as f64;
      assert!(variance_boost_sb_qindex(1, 6.0, base, q, bd) >= 1);
    }
  }

  #[test]
  fn first_ac_qi_at_or_above_matches_table_semantics() {
    use crate::quantize::ac_q;
    let bd = 8;
    for target_qi in [0u8, 1, 40, 128, 255] {
      let target = ac_q(target_qi, 0, bd).get() as f64;
      let got = first_ac_qi_at_or_above(target, bd);
      // The scan must return an index whose quantizer is >= the target and
      // whose predecessor (if any) is strictly below it (i.e. "first").
      assert!(ac_q(got, 0, bd).get() as f64 >= target);
      if got > 0 {
        assert!((ac_q(got - 1, 0, bd).get() as f64) < target);
      }
    }
  }

  /// Minimal `CodedFrameData` for exercising the per-SB hint map math
  /// without a full `FrameInvariants` (grid: `w_imp × h_imp` 8×8 blocks).
  fn hints_test_cfd(w_imp: usize, h_imp: usize) -> CodedFrameData<u8> {
    CodedFrameData {
      lookahead_rec_buffer: ReferenceFramesSet::new(),
      w_in_imp_b: w_imp,
      h_in_imp_b: h_imp,
      lookahead_intra_costs: Box::new([]),
      block_importances: vec![0.; w_imp * h_imp].into_boxed_slice(),
      distortion_scales: vec![DistortionScale::default(); w_imp * h_imp]
        .into_boxed_slice(),
      activity_scales: vec![DistortionScale::default(); w_imp * h_imp]
        .into_boxed_slice(),
      activity_mask: Default::default(),
      spatiotemporal_scores: Default::default(),
      segmentation_scores: Default::default(),
      sb_qindex: Default::default(),
      sb_dist_scales: Default::default(),
      ssim_rdmult_factors: Default::default(),
    }
  }

  #[test]
  fn sb_q_scale_hints_neutral_is_inert() {
    // 2×1 superblocks (16×8 importance blocks).
    let mut cfd = hints_test_cfd(16, 8);
    let applied = cfd.apply_sb_q_scale_hints(&[1.0, 1.0], 100, 8);
    assert!(!applied);
    assert!(cfd.sb_qindex.is_empty());
    assert!(cfd.sb_dist_scales.is_empty());
  }

  /// 32×32 test frame -> 4×4 importance blocks -> 2×2 16×16 ssim cells.
  fn ssim_test_cfd(data: &[u8]) -> CodedFrameData<u8> {
    use crate::activity::ActivityMask;
    assert_eq!(data.len(), 32 * 32);
    let plane: Plane<u8> = Plane::from_slice(data, 32);
    let mut cfd = hints_test_cfd(4, 4);
    cfd.activity_mask = ActivityMask::from_plane(&plane);
    cfd
  }

  #[test]
  fn ssim_rdmult_factors_uniform_frame_is_unit() {
    // Flat frame: every 16×16 cell has the same (zero) variance, so the
    // geomean normalization maps every factor to exactly 1 (within float
    // noise of exp(ln(x))).
    let mut cfd = ssim_test_cfd(&[128u8; 32 * 32]);
    cfd.compute_ssim_rdmult_factors(1.0, 8);
    assert_eq!(cfd.ssim_rdmult_factors.len(), 4);
    for &f in cfd.ssim_rdmult_factors.iter() {
      assert!((f - 1.0).abs() < 1e-12, "factor {f}");
    }
    // Strength 0 (or a non-armed config) clears the map.
    cfd.compute_ssim_rdmult_factors(0.0, 8);
    assert!(cfd.ssim_rdmult_factors.is_empty());
  }

  #[test]
  fn ssim_rdmult_factors_mask_high_variance_and_stay_geomean_one() {
    // Left 16 columns flat, right 16 columns a 0/255 checkerboard: the two
    // right-hand cells carry near-max per-pixel variance (~16256), the two
    // left cells zero.
    let mut data = [128u8; 32 * 32];
    for y in 0..32 {
      for x in 16..32 {
        data[y * 32 + x] = if (x + y) % 2 == 0 { 0 } else { 255 };
      }
    }
    let mut cfd = ssim_test_cfd(&data);
    cfd.compute_ssim_rdmult_factors(1.0, 8);
    let f = cfd.ssim_rdmult_factors.clone();
    assert_eq!(f.len(), 4);
    // Raster order: [left-top, right-top, left-bottom, right-bottom].
    assert!(f[0] < 1.0 && f[2] < 1.0, "flat cells {f:?}");
    assert!(f[1] > 1.0 && f[3] > 1.0, "busy cells {f:?}");
    // aom's normalized range is ~[0.2069, 4.8323]; this frame is the
    // extreme two-level case (factor ratio 84.53/17.49).
    let product: f64 = f.iter().product();
    assert!((product - 1.0).abs() < 1e-9, "geomean broke: {product}");
    for &v in f.iter() {
      assert!((0.2..=4.84).contains(&v), "out of aom range: {v}");
    }
    // Exponent strength: factor^0.5, still geomean-1.
    cfd.compute_ssim_rdmult_factors(0.5, 8);
    for (half, full) in cfd.ssim_rdmult_factors.iter().zip(f.iter()) {
      assert!((half - full.sqrt()).abs() < 1e-12);
    }
    // High bit depth: a 10-bit flat/checker frame built by <<2 has 16×
    // the raw variance; the 8-bit normalization must reproduce the same
    // factor map to within per-pixel rounding.
    let mut cfd10 = {
      let data10: Vec<u16> = data.iter().map(|&v| u16::from(v) << 2).collect();
      let plane: Plane<u16> = Plane::from_slice(&data10, 32);
      let mut cfd = CodedFrameData::<u16> {
        lookahead_rec_buffer: ReferenceFramesSet::new(),
        w_in_imp_b: 4,
        h_in_imp_b: 4,
        lookahead_intra_costs: Box::new([]),
        block_importances: vec![0.; 16].into_boxed_slice(),
        distortion_scales: vec![DistortionScale::default(); 16]
          .into_boxed_slice(),
        activity_scales: vec![DistortionScale::default(); 16]
          .into_boxed_slice(),
        activity_mask: Default::default(),
        spatiotemporal_scores: Default::default(),
        segmentation_scores: Default::default(),
        sb_qindex: Default::default(),
        sb_dist_scales: Default::default(),
        ssim_rdmult_factors: Default::default(),
      };
      cfd.activity_mask = crate::activity::ActivityMask::from_plane(&plane);
      cfd
    };
    cfd10.compute_ssim_rdmult_factors(1.0, 10);
    for (f10, f8) in cfd10.ssim_rdmult_factors.iter().zip(f.iter()) {
      assert!((f10 - f8).abs() < 1e-3, "hbd mismatch: {f10} vs {f8}");
    }
  }

  #[test]
  fn ssim_rdmult_scale_at_is_covered_geomean() {
    use crate::partition::BlockSize;
    let mut cfd = hints_test_cfd(4, 4); // 2×2 cells
    // Empty map: exact 1.0 for any block.
    assert_eq!(
      cfd.ssim_rdmult_scale_at(
        PlaneBlockOffset(BlockOffset { x: 0, y: 0 }),
        BlockSize::BLOCK_16X16
      ),
      1.0
    );
    cfd.ssim_rdmult_factors = vec![0.5, 2.0, 1.25, 1.6].into_boxed_slice();
    // Single-cell blocks return the cell factor exactly.
    let at = |x, y, bs| {
      cfd.ssim_rdmult_scale_at(PlaneBlockOffset(BlockOffset { x, y }), bs)
    };
    assert_eq!(at(0, 0, BlockSize::BLOCK_16X16), 0.5);
    assert_eq!(at(4, 0, BlockSize::BLOCK_16X16), 2.0);
    assert_eq!(at(0, 4, BlockSize::BLOCK_8X8), 1.25); // sub-cell block
    assert_eq!(at(6, 6, BlockSize::BLOCK_4X4), 1.6); // unaligned interior
    // A 32×32 block covers all four cells: geomean.
    let all = at(0, 0, BlockSize::BLOCK_32X32);
    let expect = (0.5f64 * 2.0 * 1.25 * 1.6).powf(0.25);
    assert!((all - expect).abs() < 1e-12, "{all} vs {expect}");
    // A 32×16 block covers the top row of cells.
    let top = at(0, 0, BlockSize::BLOCK_32X16);
    assert!((top - (0.5f64 * 2.0).sqrt()).abs() < 1e-12);
  }

  #[test]
  fn sb_q_scale_hints_grid_mismatch_ignored() {
    let mut cfd = hints_test_cfd(16, 8);
    // 3 entries for a 2-SB frame: ignored.
    let applied = cfd.apply_sb_q_scale_hints(&[0.5, 0.5, 0.5], 100, 8);
    assert!(!applied);
    assert!(cfd.sb_qindex.is_empty());
  }

  #[test]
  fn sb_q_scale_hints_fill_from_base_both_directions() {
    use crate::quantize::ac_q;
    let base: u8 = 100;
    let bd = 8;
    let mut cfd = hints_test_cfd(16, 8);
    let applied = cfd.apply_sb_q_scale_hints(&[0.5, 2.0], base, bd);
    assert!(applied);
    assert_eq!(cfd.sb_qindex.len(), 2);
    // Finer quantizer on the boosted SB, coarser on the deboosted one.
    assert!(cfd.sb_qindex[0] < base, "qi0={}", cfd.sb_qindex[0]);
    assert!(cfd.sb_qindex[1] > base, "qi1={}", cfd.sb_qindex[1]);
    assert!(cfd.sb_qindex[0] >= 1);
    // Distortion follow: boosted SB weights distortion more (> 1.0),
    // deboosted less (< 1.0).
    let neutral = DistortionScale::from(1.0).0;
    assert!(cfd.sb_dist_scales[0].0 > neutral);
    assert!(cfd.sb_dist_scales[1].0 < neutral);
    // The achieved quantizers bracket the request within scan rounding:
    // ac_q(qi0) is the first at-or-above 0.5×, so it is ≥ 0.5× (already
    // asserted via qi ordering) and its predecessor is below the target.
    let q0 = ac_q(cfd.sb_qindex[0], 0, bd).get() as f64;
    let target0 = ac_q(base, 0, bd).get() as f64 * 0.5;
    assert!(q0 >= target0);
    assert!((ac_q(cfd.sb_qindex[0] - 1, 0, bd).get() as f64) < target0);
  }

  #[test]
  fn sb_q_scale_hints_compose_with_tune_map() {
    let base: u8 = 100;
    let bd = 8;
    let mut cfd = hints_test_cfd(16, 8);
    // Simulate a tune-driven (variance boost) map: SB0 boosted to 80.
    cfd.sb_qindex = vec![80u8, base].into_boxed_slice();
    cfd.sb_dist_scales =
      vec![DistortionScale::from(1.5), DistortionScale::from(1.0)]
        .into_boxed_slice();
    let applied = cfd.apply_sb_q_scale_hints(&[0.5, 1.0], base, bd);
    assert!(applied);
    // SB0 scaled from its BOOSTED quantizer (80), not from base.
    assert!(cfd.sb_qindex[0] < 80, "qi0={}", cfd.sb_qindex[0]);
    // Neutral SB keeps the tune value untouched.
    assert_eq!(cfd.sb_qindex[1], base);
    // Extreme scales stay in-range and lossy.
    let mut cfd2 = hints_test_cfd(16, 8);
    let applied2 = cfd2.apply_sb_q_scale_hints(&[0.0001, 1000.0], 2, bd);
    assert!(applied2);
    // u8 makes a <=255 bound tautological (clippy absurd_extreme_comparisons).
    // The real contracts: the lossless floor holds, and the extreme upscale
    // stays ordered above the extreme downscale (clamped, never wrapped) --
    // the delta-q cap bounds it far below the u8 ceiling.
    assert!(cfd2.sb_qindex[0] >= 1);
    assert!(cfd2.sb_qindex[1] > cfd2.sb_qindex[0]);
  }
}
