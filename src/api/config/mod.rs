// Copyright (c) 2020-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use thiserror::Error;

use rayon::{ThreadPool, ThreadPoolBuilder};
use std::sync::Arc;

use crate::api::{ChromaSampling, Context, ContextInner, PixelRange};
use crate::util::Pixel;

mod encoder;
pub use encoder::*;

pub use crate::film_grain::{
  DEFAULT_GRAIN_SEED, GrainTableSegment, NUM_UV_COEFFS, NUM_UV_POINTS,
  NUM_Y_COEFFS, NUM_Y_POINTS, NoiseGenArgs, ScalingPoints, TransferFunction,
  generate_photon_noise_params, write_grain_table,
};
#[cfg(feature = "binaries")]
pub use crate::film_grain::{GrainTableParseError, parse_grain_table};

use crate::levels::*;

mod rate;
pub use rate::Error as RateControlError;
pub use rate::{RateControlConfig, RateControlSummary};

mod speedsettings;
pub use speedsettings::*;

pub use crate::tiling::TilingInfo;

/// Result of the cold configuration-validation API ([`Config::validate`],
/// [`Config::new_context`], the channel constructors, [`Config::tiling_info`]).
///
/// The error is a bare [`InvalidConfig`]: each variant names the exact setting
/// it rejected (e.g. `InvalidWidth(0)`), so it is self-describing and a stack
/// trace would only point back into `validate()` — which the variant already
/// implies. Errors whose origin is genuinely non-obvious carry a [`whereat`]
/// `At<>` instead: see [`RateControlError`] (a summary-parsing error). The hot
/// per-frame [`EncoderStatus`](crate::EncoderStatus) is likewise bare.
pub type ConfigResult<T> = Result<T, InvalidConfig>;

/// Enumeration of possible invalid configuration errors.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Error)]
#[non_exhaustive]
pub enum InvalidConfig {
  /// The width is invalid.
  #[error("invalid width {0} (expected >= 1, <= 65535)")]
  InvalidWidth(usize),
  /// The height is invalid.
  #[error("invalid height {0} (expected >= 1, <= 65535)")]
  InvalidHeight(usize),
  /// Aspect ratio numerator is invalid.
  #[error("invalid aspect ratio numerator {0} (expected > 0)")]
  InvalidAspectRatioNum(usize),
  /// Aspect ratio denominator is invalid.
  #[error("invalid aspect ratio denominator {0} (expected > 0)")]
  InvalidAspectRatioDen(usize),
  /// The render width (width adjusted based on the aspect ratio) is invalid.
  #[error("invalid render width {0} (expected >= 1, <= 65535")]
  InvalidRenderWidth(usize),
  /// The render height (height adjusted based on the aspect ratio) is invalid.
  #[error("invalid render height {0} (expected >= 1, <= 65535")]
  InvalidRenderHeight(usize),
  /// RDO lookahead frame count is invalid.
  #[error(
    "invalid rdo lookahead frames {actual} (expected <= {max} and >= {min})"
  )]
  InvalidRdoLookaheadFrames {
    /// The actual value.
    actual: usize,
    /// The maximal supported value.
    max: usize,
    /// The minimal supported value.
    min: usize,
  },
  /// Maximal keyframe interval is invalid.
  #[error("invalid max keyframe interval {actual} (expected <= {max})")]
  InvalidMaxKeyFrameInterval {
    /// The actual value.
    actual: u64,
    /// The maximal supported value.
    max: u64,
  },
  /// Tile columns is invalid.
  #[error("invalid tile cols {0} (expected power of 2)")]
  InvalidTileCols(usize),
  /// Tile rows is invalid.
  #[error("invalid tile rows {0} (expected power of 2)")]
  InvalidTileRows(usize),
  /// Framerate numerator is invalid.
  #[error("invalid framerate numerator {actual} (expected > 0, <= {max})")]
  InvalidFrameRateNum {
    /// The actual value.
    actual: u64,
    /// The maximal supported value.
    max: u64,
  },
  /// Framerate denominator is invalid.
  #[error("invalid framerate denominator {actual} (expected > 0, <= {max})")]
  InvalidFrameRateDen {
    /// The actual value.
    actual: u64,
    /// The maximal supported value.
    max: u64,
  },
  /// Reservoir frame delay is invalid.
  #[error("invalid reservoir frame delay {0} (expected >= 12, <= 131072)")]
  InvalidReservoirFrameDelay(i32),
  /// Reservoir frame delay is invalid.
  #[error(
    "invalid switch frame interval {0} (must only be used with low latency mode)"
  )]
  InvalidSwitchFrameInterval(u64),

  /// An option unsupported in still picture mode was enabled along with it.
  #[error("invalid option {0} specified with still picture mode")]
  InvalidOptionWithStillPicture(&'static str),

  /// The rate control needs a target bitrate in order to produce results
  #[error("The rate control requires a target bitrate")]
  TargetBitrateNeeded,

  /// The configuration
  #[error("Mismatch in the rate control configuration")]
  RateControlConfigurationMismatch,

  /// The color configuration mismatches AV1 constraints.
  #[error("Mismatch in the color configuration")]
  ColorConfigurationMismatch,

  /// The specified level is undefined in the current version of AV1.
  #[error("Specified level is undefined")]
  LevelUndefined,

  /// The configuration exceeded the specified level constraints.
  #[error("Constraints exceeded for specified level")]
  LevelConstraintsExceeded,

  /// The pixel count (width * height) exceeds the configured maximum.
  #[error("pixel count {actual} exceeds maximum {max}")]
  PixelCountExceeded {
    /// The actual pixel count.
    actual: u64,
    /// The configured maximum pixel count.
    max: u64,
  },

  /// The bit depth is not one of the supported AV1 values.
  #[error("invalid bit depth {0} (expected 8, 10, or 12)")]
  InvalidBitDepth(usize),

  /// `vaq_strength` is not finite or outside the supported range.
  ///
  /// The payload is the rejected value's `f64::to_bits()` representation so
  /// `InvalidConfig` can stay `Eq` (NaN bit patterns compare structurally).
  #[error(
    "invalid vaq_strength bits=0x{0:016x} (expected finite, >= 0.0, <= 4.0)"
  )]
  InvalidVaqStrength(u64),

  /// `seg_boost` is not finite or outside the supported range.
  ///
  /// The payload is the rejected value's `f64::to_bits()` representation so
  /// `InvalidConfig` can stay `Eq` (NaN bit patterns compare structurally).
  #[error(
    "invalid seg_boost bits=0x{0:016x} (expected finite, >= 0.5, <= 4.0)"
  )]
  InvalidSegBoost(u64),

  /// `variance_boost_strength` is not finite or outside the supported range.
  ///
  /// The payload is the rejected value's `f64::to_bits()` representation so
  /// `InvalidConfig` can stay `Eq` (NaN bit patterns compare structurally).
  #[error(
    "invalid variance_boost_strength bits=0x{0:016x} (expected finite, >= 0.0, <= 6.0)"
  )]
  InvalidVarianceBoostStrength(u64),

  /// `variance_boost_deep` is invalid: the deep strength must be finite in
  /// `0.0..=6.0` and the `ceil_log2` in `1..=10`.
  ///
  /// The payload is `(strength.to_bits(), ceil_log2)`.
  #[error(
    "invalid variance_boost_deep (bits=0x{0:016x}, ceil_log2={1}) (expected finite strength 0.0..=6.0, ceil_log2 1..=10)"
  )]
  InvalidVarianceBoostDeep(u64, u8),

  /// `quant_rounding_bias` is outside the supported range `1..=128`
  /// (units of 1/256 of a quantizer step; 128 = 0.5-rounding).
  #[error("invalid quant_rounding_bias {0} (expected 1..=128)")]
  InvalidQuantRoundingBias(u8),

  /// `ssim_rdmult_strength` is not finite or outside the supported range.
  ///
  /// The payload is the rejected value's `f64::to_bits()` representation so
  /// `InvalidConfig` can stay `Eq` (NaN bit patterns compare structurally).
  #[error(
    "invalid ssim_rdmult_strength bits=0x{0:016x} (expected finite, >= 0.0, <= 4.0)"
  )]
  InvalidSsimRdmultStrength(u64),

  /// `coeff_rd_stack` is invalid: `rounding_bias` must be in `0..=128`
  /// (0 = keep the fitted Valin offsets) and `trellis_lambda_scale` finite
  /// in `(0.0, 8.0]`.
  ///
  /// The payload is `(rounding_bias, trellis_lambda_scale.to_bits())`.
  #[error(
    "invalid coeff_rd_stack (rounding_bias={0}, lambda_scale bits=0x{1:016x}) (expected rounding 0..=128, scale finite in (0.0, 8.0])"
  )]
  InvalidCoeffRdStack(u8, u64),
}

/// Contains the encoder configuration.
#[derive(Clone, Debug, Default)]
pub struct Config {
  /// Settings which impact the produced bitstream.
  pub(crate) enc: EncoderConfig,
  /// Rate control configuration
  pub(crate) rate_control: RateControlConfig,
  /// The number of threads in the threadpool.
  pub(crate) threads: usize,
  /// Shared thread pool
  pub(crate) pool: Option<Arc<ThreadPool>>,
  #[cfg(feature = "unstable")]
  /// Number of parallel encoding slots
  pub(crate) slots: usize,
}

impl Config {
  /// Create a default configuration
  ///
  /// same as `Default::default()`
  pub fn new() -> Self {
    Config::default()
  }

  /// Set the encoder configuration
  ///
  /// `EncoderConfig` contains the settings impacting the
  /// codec features used in the produced bitstream.
  pub fn with_encoder_config(mut self, enc: EncoderConfig) -> Self {
    self.enc = enc;
    self
  }

  /// Set the number of workers in the threadpool
  ///
  /// The threadpool is shared across all the different parallel
  /// components in the encoder.
  ///
  /// If it is left unset, the encoder will use the default global
  /// threadpool provided by Rayon instead.
  pub const fn with_threads(mut self, threads: usize) -> Self {
    self.threads = threads;
    self
  }

  /// Set the rate control configuration
  ///
  /// The default configuration is single pass
  pub const fn with_rate_control(
    mut self, rate_control: RateControlConfig,
  ) -> Self {
    self.rate_control = rate_control;
    self
  }

  #[cfg(feature = "unstable")]
  /// Use the provided threadpool
  ///
  /// It takes priority over `with_threads()`
  pub fn with_thread_pool(mut self, pool: Arc<ThreadPool>) -> Self {
    self.pool = Some(pool);
    self
  }

  #[cfg(feature = "unstable")]
  /// Set the maximum number of GOPs to encode in parallel
  pub const fn with_parallel_gops(mut self, slots: usize) -> Self {
    self.slots = slots;
    self
  }
}

fn check_tile_log2(n: usize) -> bool {
  let tile_log2 = TilingInfo::tile_log2(1, n);
  if tile_log2.is_none() {
    return false;
  }
  let tile_log2 = tile_log2.unwrap();

  ((1 << tile_log2) - n) == 0 || n == 0
}

impl Config {
  pub(crate) fn new_inner<T: Pixel>(&self) -> ConfigResult<ContextInner<T>> {
    assert!(
      8 * std::mem::size_of::<T>() >= self.enc.bit_depth,
      "The Pixel u{} does not match the Config bit_depth {}",
      8 * std::mem::size_of::<T>(),
      self.enc.bit_depth
    );

    self.validate()?;

    let mut config = self.enc.clone();
    config.set_key_frame_interval(
      config.min_key_frame_interval,
      config.max_key_frame_interval,
    );

    // FIXME: inter unsupported with 4:2:2 and 4:4:4 chroma sampling
    let chroma_sampling = config.chroma_sampling;

    // FIXME: tx partition for intra not supported for chroma 422
    if chroma_sampling == ChromaSampling::Cs422 {
      config.speed_settings.transform.rdo_tx_decision = false;
      // The decoupled halves must not resurrect the unsupported path either:
      // clear both so everything follows the forced-off coupled flag.
      config.speed_settings.transform.rdo_tx_size_override = None;
      config.speed_settings.transform.rdo_tx_type_override = None;
    }

    let mut inner = ContextInner::new(&config);

    if let Some(ref s) = self.rate_control.summary {
      inner.rc_state.init_second_pass();
      inner.rc_state.setup_second_pass(s);
    }

    // First-pass parameters depend on whether second-pass is in effect.
    // So `init_first_pass` must follow `init_second_pass`.
    if self.rate_control.emit_pass_data {
      let maybe_pass1_log_base_q = (self.rate_control.summary.is_none())
        .then(|| inner.rc_state.select_pass1_log_base_q(&inner, 0));
      inner.rc_state.init_first_pass(maybe_pass1_log_base_q);
    }

    Ok(inner)
  }

  /// Create a new threadpool with this configuration if set,
  /// or return `None` if global threadpool should be used instead.
  pub(crate) fn new_thread_pool(&self) -> Option<Arc<ThreadPool>> {
    if let Some(ref p) = self.pool {
      Some(p.clone())
    } else if self.threads != 0 {
      let pool =
        ThreadPoolBuilder::new().num_threads(self.threads).build().unwrap();
      Some(Arc::new(pool))
    } else {
      None
    }
  }

  /// Creates a [`Context`] with this configuration.
  ///
  /// # Errors
  ///
  /// Returns [`InvalidConfig`] if the config is invalid; the variant names the
  /// exact setting that was rejected.
  ///
  /// # Examples
  ///
  /// ```
  /// use zenrav1e::prelude::*;
  ///
  /// # fn main() -> Result<(), InvalidConfig> {
  /// let cfg = Config::default();
  /// let ctx: Context<u8> = cfg.new_context()?;
  /// # Ok(())
  /// # }
  /// ```
  ///
  /// [`Context`]: struct.Context.html
  pub fn new_context<T: Pixel>(&self) -> ConfigResult<Context<T>> {
    let inner = self.new_inner()?;
    let config = (*inner.config).clone();
    let pool = self.new_thread_pool();

    Ok(Context { is_flushing: false, inner, pool, config })
  }

  /// Validates the configuration.
  ///
  /// # Errors
  ///
  /// Returns [`InvalidConfig`] if any setting is out of range; the variant
  /// names the exact check that failed.
  pub fn validate(&self) -> ConfigResult<()> {
    use InvalidConfig::*;

    let config = &self.enc;

    // AV1 only supports 8/10/12 bit profiles. Many internal call sites compute
    // `bit_depth - 8`; rejecting other values here prevents usize underflow in
    // release builds and panics in debug builds. The C API enforces the same
    // constraint in `rav1e_config_set_pixel_format`; this mirrors it for the
    // pure-Rust API.
    if !matches!(config.bit_depth, 8 | 10 | 12) {
      return Err(InvalidBitDepth(config.bit_depth));
    }

    if config.width < 1 || config.width > u16::MAX as usize {
      return Err(InvalidWidth(config.width));
    }
    if config.height < 1 || config.height > u16::MAX as usize {
      return Err(InvalidHeight(config.height));
    }

    if config.sample_aspect_ratio.num == 0 {
      return Err(InvalidAspectRatioNum(
        config.sample_aspect_ratio.num as usize,
      ));
    }
    if config.sample_aspect_ratio.den == 0 {
      return Err(InvalidAspectRatioDen(
        config.sample_aspect_ratio.den as usize,
      ));
    }

    let (render_width, render_height) = config.render_size();
    if render_width == 0 || render_width > u16::MAX as usize {
      return Err(InvalidRenderWidth(render_width));
    }
    if render_height == 0 || render_height > u16::MAX as usize {
      return Err(InvalidRenderHeight(render_height));
    }

    // Use u64 arithmetic for pixel count to avoid overflow on 32-bit platforms
    let pixel_count = (config.width as u64) * (config.height as u64);
    if config.max_pixel_count > 0 && pixel_count > config.max_pixel_count {
      return Err(PixelCountExceeded {
        actual: pixel_count,
        max: config.max_pixel_count,
      });
    }

    if config.speed_settings.rdo_lookahead_frames > MAX_RDO_LOOKAHEAD_FRAMES
      || config.speed_settings.rdo_lookahead_frames < 1
    {
      return Err(InvalidRdoLookaheadFrames {
        actual: config.speed_settings.rdo_lookahead_frames,
        max: MAX_RDO_LOOKAHEAD_FRAMES,
        min: 1,
      });
    }
    if config.max_key_frame_interval > MAX_MAX_KEY_FRAME_INTERVAL {
      return Err(InvalidMaxKeyFrameInterval {
        actual: config.max_key_frame_interval,
        max: MAX_MAX_KEY_FRAME_INTERVAL,
      });
    }

    if !check_tile_log2(config.tile_cols) {
      return Err(InvalidTileCols(config.tile_cols));
    }
    if !check_tile_log2(config.tile_rows) {
      return Err(InvalidTileRows(config.tile_rows));
    }

    if config.time_base.num == 0 || config.time_base.num > u32::MAX as u64 {
      return Err(InvalidFrameRateNum {
        actual: config.time_base.num,
        max: u32::MAX as u64,
      });
    }
    if config.time_base.den == 0 || config.time_base.den > u32::MAX as u64 {
      return Err(InvalidFrameRateDen {
        actual: config.time_base.den,
        max: u32::MAX as u64,
      });
    }
    // Reject a pathological frame rate before it can reach av-scenechange.
    // The effective rate is `den / num` (see `EncoderConfig::frame_rate`); an
    // extreme value drives the scene-change detector's tiling math into a
    // `clamp(min, max)` with `min > max`, which panics at encode time. Compare
    // as `den > MAX_FRAME_RATE * num` (saturating, so a near-`u32::MAX` `num`
    // can't overflow) to avoid a division and stay exact. See `MAX_FRAME_RATE`
    // for the bound's derivation.
    let max_den = MAX_FRAME_RATE.saturating_mul(config.time_base.num);
    if config.time_base.den > max_den {
      return Err(InvalidFrameRateDen {
        actual: config.time_base.den,
        max: max_den,
      });
    }

    if let Some(delay) = config.reservoir_frame_delay
      && !(12..=131_072).contains(&delay)
    {
      return Err(InvalidReservoirFrameDelay(delay));
    }

    if config.switch_frame_interval > 0 && !config.low_latency {
      return Err(InvalidSwitchFrameInterval(config.switch_frame_interval));
    }

    if config.enable_timing_info && config.still_picture {
      return Err(InvalidOptionWithStillPicture("enable_timing_info"));
    }

    // <https://aomediacodec.github.io/av1-spec/#color-config-syntax>
    if let Some(color_description) = config.color_description
      && config.chroma_sampling != ChromaSampling::Cs400
      && color_description.is_srgb_triple()
    {
      if config.pixel_range != PixelRange::Full {
        return Err(ColorConfigurationMismatch);
      }
      if config.chroma_sampling != ChromaSampling::Cs444 {
        return Err(ColorConfigurationMismatch);
      }
    }

    if let Some(level_idx) = config.level_idx {
      if level_idx > 31 {
        return Err(LevelUndefined);
      }
      if level_idx < 31 {
        if !AV1_LEVEL_DEFINED[level_idx as usize] {
          return Err(LevelUndefined);
        }
        if pixel_count > AV1_LEVEL_MAX_PIC_SIZE[level_idx as usize] as u64 {
          return Err(LevelConstraintsExceeded);
        }
        if config.width > AV1_LEVEL_MAX_H_SIZE[level_idx as usize] {
          return Err(LevelConstraintsExceeded);
        }
        if config.height > AV1_LEVEL_MAX_V_SIZE[level_idx as usize] {
          return Err(LevelConstraintsExceeded);
        }
        if (pixel_count * config.time_base.num).div_ceil(config.time_base.den)
          > AV1_LEVEL_MAX_DISPLAY_RATE[level_idx as usize] as u64
        {
          return Err(LevelConstraintsExceeded);
        }
      }
    }

    // Reject NaN / Inf / out-of-range tuning knobs. Without this, NaN
    // propagates into VAQ / segmentation arithmetic and produces undefined
    // segmentation mappings or zero/negative QP offsets that confuse RDO.
    // Range bounds are conservative: 0.0 disables VAQ, > 4.0 produces
    // pathological bit redistribution; seg_boost < 0.5 inverts the boost.
    if !config.vaq_strength.is_finite()
      || !(0.0..=4.0).contains(&config.vaq_strength)
    {
      return Err(InvalidVaqStrength(config.vaq_strength.to_bits()));
    }
    if !config.seg_boost.is_finite()
      || !(0.5..=4.0).contains(&config.seg_boost)
    {
      return Err(InvalidSegBoost(config.seg_boost.to_bits()));
    }
    if let Some(s) = config.variance_boost_strength
      && (!s.is_finite() || !(0.0..=6.0).contains(&s))
    {
      return Err(InvalidVarianceBoostStrength(s.to_bits()));
    }
    if let Some((s, c)) = config.variance_boost_deep
      && (!s.is_finite()
        || !(0.0..=6.0).contains(&s)
        || !(1..=10).contains(&c))
    {
      return Err(InvalidVarianceBoostDeep(s.to_bits(), c));
    }
    if let Some(k) = config.quant_rounding_bias
      && !(1..=128).contains(&k)
    {
      return Err(InvalidQuantRoundingBias(k));
    }
    if let Some(s) = config.ssim_rdmult_strength
      && (!s.is_finite() || !(0.0..=4.0).contains(&s))
    {
      return Err(InvalidSsimRdmultStrength(s.to_bits()));
    }
    if let Some(cs) = config.coeff_rd_stack
      && (cs.rounding_bias > 128
        || !cs.trellis_lambda_scale.is_finite()
        || cs.trellis_lambda_scale <= 0.0
        || cs.trellis_lambda_scale > 8.0)
    {
      return Err(InvalidCoeffRdStack(
        cs.rounding_bias,
        cs.trellis_lambda_scale.to_bits(),
      ));
    }

    // TODO: add more validation
    let rc = &self.rate_control;

    if (rc.emit_pass_data || rc.summary.is_some()) && config.bitrate == 0 {
      return Err(TargetBitrateNeeded);
    }

    Ok(())
  }

  /// Provide the tiling information for the current Config
  ///
  /// Useful for reporting and debugging.
  ///
  /// # Errors
  ///
  /// Returns [`InvalidConfig`] if the tiling config is invalid.
  pub fn tiling_info(&self) -> ConfigResult<TilingInfo> {
    self.validate()?;

    let seq = crate::encoder::Sequence::new(&self.enc);

    Ok(seq.tiling)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn base_config() -> Config {
    let enc = EncoderConfig {
      width: 64,
      height: 64,
      bit_depth: 8,
      ..EncoderConfig::default()
    };
    Config::new().with_encoder_config(enc)
  }

  #[test]
  fn rejects_invalid_bit_depth() {
    for bd in [0usize, 4, 6, 7, 9, 11, 13, 16, 32] {
      let mut cfg = base_config();
      cfg.enc.bit_depth = bd;
      match cfg.validate() {
        Err(InvalidConfig::InvalidBitDepth(got)) => assert_eq!(got, bd),
        other => panic!("bit_depth {bd} should be rejected, got {other:?}"),
      }
    }
  }

  #[test]
  fn accepts_supported_bit_depths() {
    for bd in [8usize, 10, 12] {
      let mut cfg = base_config();
      cfg.enc.bit_depth = bd;
      assert!(
        cfg.validate().is_ok(),
        "bit_depth {bd} should be accepted: {:?}",
        cfg.validate()
      );
    }
  }

  #[test]
  fn rejects_non_finite_vaq_strength() {
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
      let mut cfg = base_config();
      cfg.enc.vaq_strength = v;
      assert!(
        matches!(
          cfg.validate().as_ref(),
          Err(InvalidConfig::InvalidVaqStrength(_))
        ),
        "vaq_strength={v} should be rejected"
      );
    }
  }

  #[test]
  fn rejects_out_of_range_vaq_strength() {
    for v in [-0.1f64, -1.0, 4.01, 100.0] {
      let mut cfg = base_config();
      cfg.enc.vaq_strength = v;
      assert!(
        matches!(
          cfg.validate().as_ref(),
          Err(InvalidConfig::InvalidVaqStrength(_))
        ),
        "vaq_strength={v} should be rejected"
      );
    }
  }

  #[test]
  fn rejects_non_finite_seg_boost() {
    for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
      let mut cfg = base_config();
      cfg.enc.seg_boost = v;
      assert!(
        matches!(
          cfg.validate().as_ref(),
          Err(InvalidConfig::InvalidSegBoost(_))
        ),
        "seg_boost={v} should be rejected"
      );
    }
  }

  #[test]
  fn rejects_out_of_range_seg_boost() {
    for v in [-0.1f64, 0.0, 0.49, 4.01, 100.0] {
      let mut cfg = base_config();
      cfg.enc.seg_boost = v;
      assert!(
        matches!(
          cfg.validate().as_ref(),
          Err(InvalidConfig::InvalidSegBoost(_))
        ),
        "seg_boost={v} should be rejected"
      );
    }
  }

  #[test]
  fn accepts_default_float_knobs() {
    let cfg = base_config();
    assert!(cfg.validate().is_ok());
  }

  // Regression for #20: a pathological frame rate (`time_base.den / num`) used
  // to pass `validate()` all the way up to `u32::MAX` fps, then panicked at
  // encode time inside `av-scenechange`'s `TilingInfo::from_target_tiles`
  // (`clamp(min, max)` with `min > max`). `validate()` must now reject it as
  // `InvalidFrameRateDen` instead. `base_config()` is a 64x64 frame, for which
  // the dependency's panic begins at fps ~= MAX_TILE_RATE / 4096 (~143616);
  // `u32::MAX` is the exact ceiling the old check admitted.
  #[test]
  fn rejects_pathological_frame_rate() {
    // `u32::MAX` fps is the maximum the pre-fix `validate()` admitted and the
    // value the issue cites as reaching the av-scenechange panic.
    for (num, den) in [
      (1u64, u32::MAX as u64), // ~4.29e9 fps — old upper bound
      (1, 1_000_000),          // 1 Mfps — well past the panic onset
      (1, 144_000),            // just above the 64x64 panic threshold
      (2, MAX_FRAME_RATE * 2 + 1), // den/num just over the fps ceiling
    ] {
      let mut cfg = base_config();
      cfg.enc.time_base = crate::api::Rational { num, den };
      let got = cfg.validate();
      assert!(
        matches!(got.as_ref(), Err(InvalidConfig::InvalidFrameRateDen { .. })),
        "fps {den}/{num} must be rejected as InvalidFrameRateDen, got {got:?}"
      );
    }
  }

  #[test]
  fn accepts_realistic_frame_rates() {
    // Common, legitimate frame rates (expressed as `1/fps` time bases) and the
    // exact ceiling must still validate — the fix is purely additive rejection
    // of pathological rates, not a regression for real content.
    for (num, den) in [
      (1u64, 24),          // film
      (1001, 30000),       // 29.97 fps NTSC (large num/den, low fps)
      (1, 30),             // default
      (1, 60),             // 60 fps
      (1, 240),            // 240 fps high-speed
      (1, MAX_FRAME_RATE), // exactly the ceiling — still allowed
    ] {
      let mut cfg = base_config();
      cfg.enc.time_base = crate::api::Rational { num, den };
      let got = cfg.validate();
      assert!(got.is_ok(), "fps {den}/{num} should validate: {got:?}");
    }
  }

  #[cfg(feature = "serialize")]
  #[test]
  fn deserializes_v0_1_4_encoder_config_toml_with_defaults() {
    let v0_1_4_toml = r#"
width = 640
height = 480
bit_depth = 8
chroma_sampling = "Cs420"
chroma_sample_position = "Unknown"
pixel_range = "Limited"
enable_timing_info = false
still_picture = false
error_resilient = false
switch_frame_interval = 0
min_key_frame_interval = 12
max_key_frame_interval = 240
low_latency = false
quantizer = 100
min_quantizer = 0
bitrate = 0
tune = "Psychovisual"
tile_cols = 0
tile_rows = 0
tiles = 0
enable_qm = false
enable_vaq = false
vaq_strength = 1.0
seg_boost = 1.0
enable_trellis = false
max_pixel_count = 120000000
sample_aspect_ratio = [1, 1]
time_base = [1, 30]

[speed_settings]
multiref = true
fast_deblock = false
rdo_lookahead_frames = 20
scene_detection_mode = "Standard"
cdef = true
lrf = true
lru_on_skip = false
sgr_complexity = "Reduced"
segmentation = "Simple"

[speed_settings.partition]
encode_bottomup = false
non_square_partition_max_threshold = "BLOCK_8X8"

[speed_settings.partition.partition_range]
min = "BLOCK_8X8"
max = "BLOCK_64X64"

[speed_settings.transform]
reduced_tx_set = true
tx_domain_distortion = true
tx_domain_rate = false
rdo_tx_decision = false
enable_inter_tx_split = false

[speed_settings.prediction]
prediction_modes = "ComplexKeyframes"
fine_directional_intra = true

[speed_settings.motion]
use_satd_subpel = true
include_near_mvs = false
me_allow_full_search = false
"#;

    let enc: EncoderConfig = toml::from_str(v0_1_4_toml)
      .expect("v0.1.4 EncoderConfig TOML should deserialize");
    assert_eq!(enc.speed_settings.partition.split_trial_depth, 1);
    assert!(enc.speed_settings.prediction.intrabc_hash);
    assert_eq!(enc.speed_settings.prediction.palette, PaletteMode::Off);
    assert!(!enc.speed_settings.prediction.intrabc);
    assert_eq!(enc.speed_settings.prediction.filter_intra, None);
    assert_eq!(enc.speed_settings.prediction.num_modes_rdo_override, None);
    assert!(!enc.speed_settings.partition.mixed_3way_partitions);
    assert_eq!(enc.speed_settings.partition.topdown_prune, None);
    assert_eq!(enc.speed_settings.transform.rdo_tx_size_override, None);
    assert_eq!(enc.speed_settings.transform.rdo_tx_type_override, None);
    assert_eq!(enc.speed_settings.transform.rdo_tx_size_depth, None);
    assert_eq!(enc.variance_boost_strength, None);
    assert_eq!(enc.variance_boost_deep, None);
    assert_eq!(enc.quant_rounding_bias, None);
    assert_eq!(enc.ssim_rdmult_strength, None);
    assert_eq!(enc.coeff_rd_stack, None);

    // Partial CoeffRdStack / TopdownPartitionPrune tables deserialize with defaults.
    let partial_toml = format!(
      "{v0_1_4_toml}\n[coeff_rd_stack]\ntu_zero_out = true\n\n[speed_settings.partition.topdown_prune]\nhomogeneity_gate = 3.0\n"
    );
    let partial: EncoderConfig = toml::from_str(&partial_toml)
      .expect("partial 0.2.0 tables should deserialize");
    assert_eq!(
      partial.coeff_rd_stack,
      Some(CoeffRdStack { tu_zero_out: true, ..CoeffRdStack::default() })
    );
    assert_eq!(
      partial.speed_settings.partition.topdown_prune,
      Some(TopdownPartitionPrune {
        homogeneity_gate: Some(3.0),
        ..TopdownPartitionPrune::default()
      })
    );
  }
}
