// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use super::*;
use crate::predict::{FilterIntraMode, PaletteColor, PaletteSize};
use std::marker::PhantomData;

pub const CDF_LEN_MAX: usize = 16;

#[derive(Clone)]
pub struct CDFContextCheckpoint {
  small: usize,
  large: usize,
}

#[derive(Clone, Copy)]
pub struct CDFContext {
  data: [u16; CDF_TOTAL_WORDS],
}

pub struct NmvComponentView<'a> {
  data: &'a [u16; NMV_COMP_WORDS],
}

impl<'a> NmvComponentView<'a> {
  #[inline(always)]
  pub fn sign_cdf(&self) -> &[u16; 2] {
    self.data[NMV_SIGN_OFF..NMV_SIGN_OFF + 2].first_chunk::<2>().unwrap()
  }
  #[inline(always)]
  pub fn class0_hp_cdf(&self) -> &[u16; 2] {
    self.data[NMV_CLASS0_HP_OFF..NMV_CLASS0_HP_OFF + 2]
      .first_chunk::<2>()
      .unwrap()
  }
  #[inline(always)]
  pub fn hp_cdf(&self) -> &[u16; 2] {
    self.data[NMV_HP_OFF..NMV_HP_OFF + 2].first_chunk::<2>().unwrap()
  }
  #[inline(always)]
  pub fn class0_cdf(&self) -> &[u16; CLASS0_SIZE] {
    self.data[NMV_CLASS0_OFF..NMV_CLASS0_OFF + CLASS0_SIZE]
      .first_chunk::<CLASS0_SIZE>()
      .unwrap()
  }
  #[inline(always)]
  pub fn bits_cdf(&self) -> &[[u16; 2]] {
    self.data[NMV_BITS_OFF..NMV_BITS_OFF + 2 * MV_OFFSET_BITS]
      .as_chunks::<2>()
      .0
  }
  #[inline(always)]
  pub fn class0_fp_cdf(&self) -> &[[u16; MV_FP_SIZE]] {
    self.data[NMV_CLASS0_FP_OFF..NMV_CLASS0_FP_OFF + MV_FP_SIZE * CLASS0_SIZE]
      .as_chunks::<MV_FP_SIZE>()
      .0
  }
  #[inline(always)]
  pub fn fp_cdf(&self) -> &[u16; MV_FP_SIZE] {
    self.data[NMV_FP_OFF..NMV_FP_OFF + MV_FP_SIZE]
      .first_chunk::<MV_FP_SIZE>()
      .unwrap()
  }
  #[inline(always)]
  pub fn classes_cdf(&self) -> &[u16; MV_CLASSES] {
    self.data[NMV_CLASSES_OFF..NMV_CLASSES_OFF + MV_CLASSES]
      .first_chunk::<MV_CLASSES>()
      .unwrap()
  }
}

const NMV_SIGN_OFF: usize = 0;
const NMV_CLASS0_HP_OFF: usize = NMV_SIGN_OFF + 2;
const NMV_HP_OFF: usize = NMV_CLASS0_HP_OFF + 2;
const NMV_CLASS0_OFF: usize = NMV_HP_OFF + 2;
const NMV_BITS_OFF: usize = NMV_CLASS0_OFF + CLASS0_SIZE;
const NMV_CLASS0_FP_OFF: usize = NMV_BITS_OFF + 2 * MV_OFFSET_BITS;
const NMV_FP_OFF: usize = NMV_CLASS0_FP_OFF + MV_FP_SIZE * CLASS0_SIZE;
const NMV_CLASSES_OFF: usize = NMV_FP_OFF + MV_FP_SIZE;
const NMV_COMP_WORDS: usize = NMV_CLASSES_OFF + MV_CLASSES;
const NMV_TOTAL_WORDS: usize = MV_JOINTS + 2 * NMV_COMP_WORDS;

macro_rules! cdf_layout {
  (
    $(
      $name:ident : $dim:tt [ $($d:expr),+ ] = $init:expr;
    )*
  ) => {
    mod cdf_offsets {
      use super::*;
      cdf_layout!(@offsets 0usize; $($name : [ $($d),+ ];)*);
      pub const NMV_CONTEXT_START: usize = cdf_layout!(@sum 0usize; $($name : [ $($d),+ ];)*);
      pub const TOTAL_WORDS: usize = NMV_CONTEXT_START + NMV_TOTAL_WORDS;
    }

    const CDF_TOTAL_WORDS: usize = cdf_offsets::TOTAL_WORDS;

    impl CDFContext {
      $(
        cdf_layout!(@getter $name, $dim, $($d),+);
      )*

      #[inline(always)]
      pub fn nmv_joints_cdf(&self) -> &[u16; MV_JOINTS] {
        self.data[cdf_offsets::NMV_CONTEXT_START
          ..cdf_offsets::NMV_CONTEXT_START + MV_JOINTS]
          .first_chunk::<MV_JOINTS>()
          .unwrap()
      }

      #[inline(always)]
      pub fn nmv_comp(&self, axis: usize) -> NmvComponentView<'_> {
        let start = cdf_offsets::NMV_CONTEXT_START + MV_JOINTS + axis * NMV_COMP_WORDS;
        NmvComponentView {
          data: self.data[start..start + NMV_COMP_WORDS]
            .first_chunk::<NMV_COMP_WORDS>()
            .unwrap(),
        }
      }

      pub fn new(quantizer: u8) -> CDFContext {
        let qctx = match quantizer {
          0..=20 => 0,
          21..=60 => 1,
          61..=120 => 2,
          _ => 3,
        };
        let _ = qctx;
        let mut data = [0u16; CDF_TOTAL_WORDS];
        $(
          cdf_layout!(@init data, $name, $dim, $init(qctx));
        )*
        {
          let base = cdf_offsets::NMV_CONTEXT_START;
          data[base..base + MV_JOINTS]
            .copy_from_slice(&default_nmv_context.joints_cdf);
          for axis in 0..2 {
            let cb = base + MV_JOINTS + axis * NMV_COMP_WORDS;
            let c = &default_nmv_context.comps[axis];
            data[cb + NMV_SIGN_OFF..cb + NMV_SIGN_OFF + 2]
              .copy_from_slice(&c.sign_cdf);
            data[cb + NMV_CLASS0_HP_OFF..cb + NMV_CLASS0_HP_OFF + 2]
              .copy_from_slice(&c.class0_hp_cdf);
            data[cb + NMV_HP_OFF..cb + NMV_HP_OFF + 2]
              .copy_from_slice(&c.hp_cdf);
            data[cb + NMV_CLASS0_OFF..cb + NMV_CLASS0_OFF + CLASS0_SIZE]
              .copy_from_slice(&c.class0_cdf);
            data[cb + NMV_BITS_OFF..cb + NMV_BITS_OFF + 2 * MV_OFFSET_BITS]
              .copy_from_slice(c.bits_cdf.as_flattened());
            data[cb + NMV_CLASS0_FP_OFF
              ..cb + NMV_CLASS0_FP_OFF + MV_FP_SIZE * CLASS0_SIZE]
              .copy_from_slice(c.class0_fp_cdf.as_flattened());
            data[cb + NMV_FP_OFF..cb + NMV_FP_OFF + MV_FP_SIZE]
              .copy_from_slice(&c.fp_cdf);
            data[cb + NMV_CLASSES_OFF..cb + NMV_CLASSES_OFF + MV_CLASSES]
              .copy_from_slice(&c.classes_cdf);
          }
        }
        CDFContext { data }
      }

      pub fn reset_counts(&mut self) {
        $(
          cdf_layout!(@reset self.data, $name, $($d),+);
        )*
        // The color-index CDFs use a per-palette-size partial alphabet: for
        // palette size index `i` (palette size `i + 2`) the adaptation count
        // lives at `[i + 1]`, not at the row's last slot. Mirrors rav1d's
        // frame-end `update_cdf_2d!(5, k + 1, color_map[l][k])`.
        for (start, len) in [
          (
            cdf_offsets::palette_y_color_index_cdf::START,
            cdf_offsets::palette_y_color_index_cdf::LEN,
          ),
          (
            cdf_offsets::palette_uv_color_index_cdf::START,
            cdf_offsets::palette_uv_color_index_cdf::LEN,
          ),
        ] {
          let rows = PaletteColor::PALETTE_COLORS as usize;
          let ctxs = PALETTE_COLOR_INDEX_CONTEXTS;
          for (i, per_size) in
            self.data[start..start + len].chunks_exact_mut(ctxs * rows).enumerate()
          {
            for cdf in per_size.chunks_exact_mut(rows) {
              cdf[i + 1] = 0;
            }
          }
        }
        {
          let base = cdf_offsets::NMV_CONTEXT_START;
          self.data[base + MV_JOINTS - 1] = 0;
          for axis in 0..2 {
            let cb = base + MV_JOINTS + axis * NMV_COMP_WORDS;
            self.data[cb + NMV_SIGN_OFF + 1] = 0;
            self.data[cb + NMV_CLASS0_HP_OFF + 1] = 0;
            self.data[cb + NMV_HP_OFF + 1] = 0;
            self.data[cb + NMV_CLASS0_OFF + CLASS0_SIZE - 1] = 0;
            for chunk in self.data
              [cb + NMV_BITS_OFF..cb + NMV_BITS_OFF + 2 * MV_OFFSET_BITS]
              .chunks_exact_mut(2)
            {
              chunk[1] = 0;
            }
            for chunk in self.data[cb + NMV_CLASS0_FP_OFF
              ..cb + NMV_CLASS0_FP_OFF + MV_FP_SIZE * CLASS0_SIZE]
              .chunks_exact_mut(MV_FP_SIZE)
            {
              chunk[MV_FP_SIZE - 1] = 0;
            }
            self.data[cb + NMV_FP_OFF + MV_FP_SIZE - 1] = 0;
            self.data[cb + NMV_CLASSES_OFF + MV_CLASSES - 1] = 0;
          }
        }
      }

      /// # Panics
      ///
      /// - Never panics; all ranges are statically derived from layout offsets.
      pub fn build_map(&self) -> Vec<(&'static str, usize, usize)> {
        let base = self.data.as_ptr() as usize;
        vec![
          $(
            (
              stringify!($name),
              base + cdf_offsets::$name::START * 2,
              base + (cdf_offsets::$name::START + cdf_offsets::$name::LEN) * 2,
            ),
          )*
          (
            "nmv_context",
            base + cdf_offsets::NMV_CONTEXT_START * 2,
            base + (cdf_offsets::NMV_CONTEXT_START + NMV_TOTAL_WORDS) * 2,
          ),
        ]
      }
    }
  };

  (@offsets $cur:expr;) => {};
  (@offsets $cur:expr; $name:ident : [ $($d:expr),+ ]; $($rest:tt)*) => {
    pub mod $name {
      #[allow(unused_imports)]
      use super::*;
      pub const START: usize = $cur;
      pub const LEN: usize = 1usize $(* ($d))+;
    }
    cdf_layout!(@offsets $cur + $name::LEN; $($rest)*);
  };

  (@sum $cur:expr;) => { $cur };
  (@sum $cur:expr; $name:ident : [ $($d:expr),+ ]; $($rest:tt)*) => {
    cdf_layout!(@sum $cur + (1usize $(* ($d))+); $($rest)*)
  };

  (@getter $name:ident, d1, $d0:expr) => {
    #[inline(always)]
    pub fn $name(&self) -> &[u16; $d0] {
      self.data[cdf_offsets::$name::START
        ..cdf_offsets::$name::START + cdf_offsets::$name::LEN]
        .first_chunk::<{$d0}>()
        .unwrap()
    }
  };
  (@getter $name:ident, d2, $d1:expr, $d0:expr) => {
    #[inline(always)]
    pub fn $name(&self) -> &[[u16; $d0]] {
      self.data[cdf_offsets::$name::START
        ..cdf_offsets::$name::START + cdf_offsets::$name::LEN]
        .as_chunks::<{$d0}>()
        .0
    }
  };
  (@getter $name:ident, d3, $d2:expr, $d1:expr, $d0:expr) => {
    #[inline(always)]
    pub fn $name(&self) -> &[[[u16; $d0]; $d1]] {
      self.data[cdf_offsets::$name::START
        ..cdf_offsets::$name::START + cdf_offsets::$name::LEN]
        .as_chunks::<{$d0}>()
        .0
        .as_chunks::<{$d1}>()
        .0
    }
  };
  (@getter $name:ident, d4, $d3:expr, $d2:expr, $d1:expr, $d0:expr) => {
    #[inline(always)]
    pub fn $name(&self) -> &[[[[u16; $d0]; $d1]; $d2]] {
      self.data[cdf_offsets::$name::START
        ..cdf_offsets::$name::START + cdf_offsets::$name::LEN]
        .as_chunks::<{$d0}>()
        .0
        .as_chunks::<{$d1}>()
        .0
        .as_chunks::<{$d2}>()
        .0
    }
  };

  (@init $data:ident, $name:ident, d1, $val:expr) => {
    $data[cdf_offsets::$name::START
      ..cdf_offsets::$name::START + cdf_offsets::$name::LEN]
      .copy_from_slice(&($val));
  };
  (@init $data:ident, $name:ident, d2, $val:expr) => {
    $data[cdf_offsets::$name::START
      ..cdf_offsets::$name::START + cdf_offsets::$name::LEN]
      .copy_from_slice(($val).as_flattened());
  };
  (@init $data:ident, $name:ident, d3, $val:expr) => {
    $data[cdf_offsets::$name::START
      ..cdf_offsets::$name::START + cdf_offsets::$name::LEN]
      .copy_from_slice(($val).as_flattened().as_flattened());
  };
  (@init $data:ident, $name:ident, d4, $val:expr) => {
    $data[cdf_offsets::$name::START
      ..cdf_offsets::$name::START + cdf_offsets::$name::LEN]
      .copy_from_slice(($val).as_flattened().as_flattened().as_flattened());
  };

  (@reset $data:expr, $name:ident, $d0:expr) => {
    $data[cdf_offsets::$name::START + ($d0) - 1] = 0;
  };
  (@reset $data:expr, $name:ident, $d1:expr, $d0:expr) => {
    for row in $data[cdf_offsets::$name::START
      ..cdf_offsets::$name::START + cdf_offsets::$name::LEN]
      .chunks_exact_mut($d0)
    {
      row[($d0) - 1] = 0;
    }
  };
  (@reset $data:expr, $name:ident, $d2:expr, $d1:expr, $d0:expr) => {
    for row in $data[cdf_offsets::$name::START
      ..cdf_offsets::$name::START + cdf_offsets::$name::LEN]
      .chunks_exact_mut($d0)
    {
      row[($d0) - 1] = 0;
    }
  };
  (@reset $data:expr, $name:ident, $d3:expr, $d2:expr, $d1:expr, $d0:expr) => {
    for row in $data[cdf_offsets::$name::START
      ..cdf_offsets::$name::START + cdf_offsets::$name::LEN]
      .chunks_exact_mut($d0)
    {
      row[($d0) - 1] = 0;
    }
  };
}

cdf_layout! {
  comp_bwd_ref_cdf: d3[REF_CONTEXTS, BWD_REFS - 1, 2] = |_| default_comp_bwdref_cdf;
  comp_mode_cdf: d2[COMP_INTER_CONTEXTS, 2] = |_| default_comp_mode_cdf;
  comp_ref_cdf: d3[REF_CONTEXTS, FWD_REFS - 1, 2] = |_| default_comp_ref_cdf;
  comp_ref_type_cdf: d2[COMP_REF_TYPE_CONTEXTS, 2] = |_| default_comp_ref_type_cdf;
  dc_sign_cdf: d3[PLANE_TYPES, DC_SIGN_CONTEXTS, 2] = |qctx| av1_default_dc_sign_cdfs[qctx];
  drl_cdfs: d2[DRL_MODE_CONTEXTS, 2] = |_| default_drl_cdf;
  eob_extra_cdf: d4[TxSize::TX_SIZES, PLANE_TYPES, EOB_COEF_CONTEXTS, 2] = |qctx| av1_default_eob_extra_cdfs[qctx];
  filter_intra_cdfs: d2[BlockSize::BLOCK_SIZES_ALL, 2] = |_| default_filter_intra_cdfs;
  filter_intra_mode_cdf: d1[FilterIntraMode::FILTER_INTRA_MODES as usize] = |_| default_filter_intra_mode_cdf;
  intra_inter_cdfs: d2[INTRA_INTER_CONTEXTS, 2] = |_| default_intra_inter_cdf;
  intrabc_cdf: d1[2] = |_| default_intrabc_cdf;
  lrf_sgrproj_cdf: d1[2] = |_| default_sgrproj_restore_cdf;
  lrf_wiener_cdf: d1[2] = |_| default_wiener_restore_cdf;
  newmv_cdf: d2[NEWMV_MODE_CONTEXTS, 2] = |_| default_newmv_cdf;
  palette_uv_mode_cdfs: d2[PALETTE_UV_MODE_CONTEXTS, 2] = |_| default_palette_uv_mode_cdfs;
  palette_y_mode_cdfs: d3[PALETTE_BSIZE_CTXS, PALETTE_Y_MODE_CONTEXTS, 2] = |_| default_palette_y_mode_cdfs;
  refmv_cdf: d2[REFMV_MODE_CONTEXTS, 2] = |_| default_refmv_cdf;
  single_ref_cdfs: d3[REF_CONTEXTS, SINGLE_REFS - 1, 2] = |_| default_single_ref_cdf;
  skip_cdfs: d2[SKIP_CONTEXTS, 2] = |_| default_skip_cdfs;
  txb_skip_cdf: d3[TxSize::TX_SIZES, TXB_SKIP_CONTEXTS, 2] = |qctx| av1_default_txb_skip_cdfs[qctx];
  txfm_partition_cdf: d2[TXFM_PARTITION_CONTEXTS, 2] = |_| default_txfm_partition_cdf;
  zeromv_cdf: d2[GLOBALMV_MODE_CONTEXTS, 2] = |_| default_zeromv_cdf;
  tx_size_8x8_cdf: d2[TX_SIZE_CONTEXTS, MAX_TX_DEPTH] = |_| default_tx_size_8x8_cdf;
  inter_tx_3_cdf: d2[TX_SIZE_SQR_CONTEXTS, 2] = |_| default_inter_tx_3_cdf;

  coeff_base_eob_cdf: d4[TxSize::TX_SIZES, PLANE_TYPES, SIG_COEF_CONTEXTS_EOB, 3] = |qctx| av1_default_coeff_base_eob_multi_cdfs[qctx];
  lrf_switchable_cdf: d1[3] = |_| default_switchable_restore_cdf;
  tx_size_cdf: d3[BIG_TX_CATS, TX_SIZE_CONTEXTS, MAX_TX_DEPTH + 1] = |_qctx| default_tx_size_cdf;

  coeff_base_cdf: d4[TxSize::TX_SIZES, PLANE_TYPES, SIG_COEF_CONTEXTS, 4] = |qctx| av1_default_coeff_base_multi_cdfs[qctx];
  coeff_br_cdf: d4[TxSize::TX_SIZES, PLANE_TYPES, LEVEL_CONTEXTS, BR_CDF_SIZE] = |qctx| av1_default_coeff_lps_multi_cdfs[qctx];
  deblock_delta_cdf: d1[DELTA_LF_PROBS + 1] = |_| default_delta_lf_cdf;
  deblock_delta_multi_cdf: d2[FRAME_LF_COUNT, DELTA_LF_PROBS + 1] = |_| default_delta_lf_multi_cdf;
  delta_q_cdf: d1[DELTA_Q_PROBS + 1] = |_| default_delta_q_cdf;
  partition_w8_cdf: d2[PARTITION_TYPES, 4] = |_| default_partition_w8_cdf;

  eob_flag_cdf16: d3[PLANE_TYPES, 2, 5] = |qctx| av1_default_eob_multi16_cdfs[qctx];
  intra_tx_2_cdf: d3[TX_SIZE_SQR_CONTEXTS, INTRA_MODES, 5] = |_| default_intra_tx_2_cdf;

  eob_flag_cdf32: d3[PLANE_TYPES, 2, 6] = |qctx| av1_default_eob_multi32_cdfs[qctx];

  angle_delta_cdf: d2[DIRECTIONAL_MODES, 2 * MAX_ANGLE_DELTA + 1] = |_| default_angle_delta_cdf;
  eob_flag_cdf64: d3[PLANE_TYPES, 2, 7] = |qctx| av1_default_eob_multi64_cdfs[qctx];
  intra_tx_1_cdf: d3[TX_SIZE_SQR_CONTEXTS, INTRA_MODES, 7] = |_| default_intra_tx_1_cdf;
  palette_y_size_cdf: d2[PALETTE_BSIZE_CTXS, PaletteSize::PALETTE_SIZES as usize] = |_| default_palette_y_size_cdf;
  palette_uv_size_cdf: d2[PALETTE_BSIZE_CTXS, PaletteSize::PALETTE_SIZES as usize] = |_| default_palette_uv_size_cdf;

  palette_y_color_index_cdf: d3[PaletteSize::PALETTE_SIZES as usize, PALETTE_COLOR_INDEX_CONTEXTS, PaletteColor::PALETTE_COLORS as usize] = |_| default_palette_y_color_index_cdf;
  palette_uv_color_index_cdf: d3[PaletteSize::PALETTE_SIZES as usize, PALETTE_COLOR_INDEX_CONTEXTS, PaletteColor::PALETTE_COLORS as usize] = |_| default_palette_uv_color_index_cdf;

  cfl_sign_cdf: d1[CFL_JOINT_SIGNS] = |_| default_cfl_sign_cdf;
  compound_mode_cdf: d2[INTER_MODE_CONTEXTS, INTER_COMPOUND_MODES] = |_| default_compound_mode_cdf;
  eob_flag_cdf128: d3[PLANE_TYPES, 2, 8] = |qctx| av1_default_eob_multi128_cdfs[qctx];
  spatial_segmentation_cdfs: d2[3, 8] = |_| default_spatial_pred_seg_tree_cdf;
  partition_w128_cdf: d2[PARTITION_TYPES, 8] = |_| default_partition_w128_cdf;

  eob_flag_cdf256: d3[PLANE_TYPES, 2, 9] = |qctx| av1_default_eob_multi256_cdfs[qctx];

  eob_flag_cdf512: d3[PLANE_TYPES, 2, 10] = |qctx| av1_default_eob_multi512_cdfs[qctx];
  partition_cdf: d2[3 * PARTITION_TYPES, EXT_PARTITION_TYPES] = |_| default_partition_cdf;

  eob_flag_cdf1024: d3[PLANE_TYPES, 2, 11] = |qctx| av1_default_eob_multi1024_cdfs[qctx];

  inter_tx_2_cdf: d2[TX_SIZE_SQR_CONTEXTS, 12] = |_| default_inter_tx_2_cdf;

  kf_y_cdf: d3[KF_MODE_CONTEXTS, KF_MODE_CONTEXTS, INTRA_MODES] = |_| default_kf_y_mode_cdf;
  y_mode_cdf: d2[BLOCK_SIZE_GROUPS, INTRA_MODES] = |_| default_if_y_mode_cdf;
  uv_mode_cdf: d2[INTRA_MODES, INTRA_MODES] = |_| default_uv_mode_cdf;

  uv_mode_cfl_cdf: d2[INTRA_MODES, UV_INTRA_MODES] = |_| default_uv_mode_cfl_cdf;

  cfl_alpha_cdf: d2[CFL_ALPHA_CONTEXTS, CFL_ALPHABET_SIZE] = |_| default_cfl_alpha_cdf;
  inter_tx_1_cdf: d2[TX_SIZE_SQR_CONTEXTS, TX_TYPES] = |_| default_inter_tx_1_cdf;
}

pub struct CDFOffset<const CDF_LEN: usize> {
  offset: usize,
  phantom: PhantomData<[u16; CDF_LEN]>,
}

impl CDFContext {
  #[inline(always)]
  pub fn offset<const CDF_LEN: usize>(
    &self, cdf: &[u16; CDF_LEN],
  ) -> CDFOffset<CDF_LEN> {
    let base = self.data.as_ptr() as usize;
    let ptr = cdf.as_ptr() as usize;
    debug_assert!(ptr >= base && (ptr - base).is_multiple_of(2));
    let offset = (ptr - base) / 2;
    debug_assert!(offset + CDF_LEN <= self.data.len());
    CDFOffset { offset, phantom: PhantomData }
  }
}

impl fmt::Debug for CDFContext {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "CDFContext contains too many numbers to print :-(")
  }
}

macro_rules! symbol_with_update {
  ($self:ident, $w:ident, $s:expr, $cdf:expr) => {
    let cdf = $self.fc.offset($cdf);
    #[cfg(feature = "desync_finder")]
    let _cdf_ptr = ($cdf).as_ptr() as usize;
    $w.symbol_with_update($s, cdf, &mut $self.fc_log, &mut $self.fc);
    #[cfg(feature = "desync_finder")]
    {
      if let Some(map) = $self.fc_map.as_ref() {
        map.lookup(_cdf_ptr);
      }
    }
  };
  ($self:ident, $cdf:expr) => {
    #[cfg(feature = "desync_finder")]
    {
      let cdf: &[_] = $cdf;
      if let Some(map) = $self.fc_map.as_ref() {
        map.lookup(cdf.as_ptr() as usize);
      }
    }
  };
}

#[derive(Clone)]
pub struct ContextWriterCheckpoint {
  pub fc: CDFContextCheckpoint,
  pub bc: BlockContextCheckpoint,
}

/// One undo-log partition. Each entry is `[u16; ENTRY_LEN]` holding an
/// EXACT-length CDF snapshot: `len` payload words at `[0..len]`, the
/// `CDFContext` byte offset at `[ENTRY_LEN - 2]`, and `len` itself at
/// `[ENTRY_LEN - 1]`.
///
/// Exact lengths are load-bearing, not an optimization: the log previously
/// captured and restored a fixed `ENTRY_LEN - 1` words regardless of the
/// CDF's real length, so a push near the end of one CDF table spilled its
/// snapshot into the FIRST WORDS OF THE NEXT FIELD — and because the small
/// and large partitions roll back sequentially (all of `small`, then all of
/// `large`) rather than in one global LIFO order, a large-partition entry's
/// overspilled restore could land after the small partition had already
/// correctly restored those bytes, resurrecting mid-trial CDF state. With
/// `palette_y_color_index_cdf` (8-wide rows, large log) directly followed
/// by `palette_uv_color_index_cdf` (whose n=2..4 rows adapt through the
/// small log), a luma n=8 color-index update at the last row `[6][4]`
/// clobbered the UV n=2 row `[0][0]` on rollback — a real bitstream desync
/// once the UV palette began adapting those bytes (silent while they held
/// constant defaults, which is why luma-only palette streams never hit it).
struct CDFContextLogPartition<const ENTRY_LEN: usize> {
  pub data: Vec<[u16; ENTRY_LEN]>,
}

impl<const ENTRY_LEN: usize> CDFContextLogPartition<ENTRY_LEN> {
  fn new(capacity: usize) -> Self {
    Self { data: Vec::with_capacity(capacity) }
  }
  #[inline(always)]
  fn push<'a, const CDF_LEN: usize>(
    &mut self, fc: &'a mut CDFContext, cdf: CDFOffset<CDF_LEN>,
  ) -> &'a mut [u16; CDF_LEN] {
    // (The hard compile-time bound lives in `CDFContextLog::push`, which
    // knows the partition dispatch; this debug_assert covers direct
    // callers. Both partition monomorphizations exist for every CDF_LEN,
    // so an unconditional const assert here would fire for the
    // unreachable small-partition instantiations.)
    debug_assert!(CDF_LEN + 2 <= ENTRY_LEN);
    debug_assert!(cdf.offset <= <u16>::MAX.into());
    let offset = cdf.offset;
    let mut entry = [0u16; ENTRY_LEN];
    // Exact-length snapshot: never read (or later restore) words beyond
    // this CDF — see the partition doc comment.
    entry[..CDF_LEN].copy_from_slice(&fc.data[offset..offset + CDF_LEN]);
    entry[ENTRY_LEN - 2] = offset as u16;
    entry[ENTRY_LEN - 1] = CDF_LEN as u16;
    self.data.push(entry);
    (&mut fc.data[offset..offset + CDF_LEN]).try_into().unwrap()
  }
  #[inline(always)]
  fn rollback(&mut self, fc: &mut CDFContext, checkpoint: usize) {
    for entry in self.data[checkpoint..].iter().rev() {
      let offset = entry[ENTRY_LEN - 2] as usize;
      let cdf_len = entry[ENTRY_LEN - 1] as usize;
      debug_assert!(cdf_len + 2 <= ENTRY_LEN);
      if ENTRY_LEN <= CDF_LEN_SMALL + 2 {
        match cdf_len {
          4 => {
            let dst: &mut [u16; 4] =
              (&mut fc.data[offset..offset + 4]).try_into().unwrap();
            *dst = [entry[0], entry[1], entry[2], entry[3]];
          }
          3 => {
            let dst: &mut [u16; 3] =
              (&mut fc.data[offset..offset + 3]).try_into().unwrap();
            *dst = [entry[0], entry[1], entry[2]];
          }
          2 => {
            let dst: &mut [u16; 2] =
              (&mut fc.data[offset..offset + 2]).try_into().unwrap();
            *dst = [entry[0], entry[1]];
          }
          _ => {
            fc.data[offset..offset + cdf_len]
              .copy_from_slice(&entry[..cdf_len]);
          }
        }
      } else {
        fc.data[offset..offset + cdf_len].copy_from_slice(&entry[..cdf_len]);
      }
    }
    self.data.truncate(checkpoint);
  }
}

const CDF_LEN_SMALL: usize = 4;

pub struct CDFContextLog {
  small: CDFContextLogPartition<{ CDF_LEN_SMALL + 2 }>,
  large: CDFContextLogPartition<{ CDF_LEN_MAX + 2 }>,
}

impl Default for CDFContextLog {
  fn default() -> Self {
    Self {
      small: CDFContextLogPartition::new(1 << 16),
      large: CDFContextLogPartition::new(1 << 9),
    }
  }
}

impl CDFContextLog {
  fn checkpoint(&self) -> CDFContextCheckpoint {
    CDFContextCheckpoint {
      small: self.small.data.len(),
      large: self.large.data.len(),
    }
  }
  #[inline(always)]
  pub fn push<'a, const CDF_LEN: usize>(
    &mut self, fc: &'a mut CDFContext, cdf: CDFOffset<CDF_LEN>,
  ) -> &'a mut [u16; CDF_LEN] {
    // Hard compile-time bounds (corruption-class guards, zero runtime
    // cost): every CDF length must fit its partition's entry (payload +
    // offset + length words), and every CDF offset in the context must
    // fit the u16 offset slot -- silent truncation of either would
    // corrupt CDF state on rollback.
    const {
      assert!(
        CDF_LEN + 2
          <= if CDF_LEN <= CDF_LEN_SMALL {
            CDF_LEN_SMALL + 2
          } else {
            CDF_LEN_MAX + 2
          }
      );
      assert!(CDF_TOTAL_WORDS <= <u16>::MAX as usize);
    }
    if CDF_LEN <= CDF_LEN_SMALL {
      self.small.push(fc, cdf)
    } else {
      self.large.push(fc, cdf)
    }
  }
  #[inline(always)]
  pub fn rollback(
    &mut self, fc: &mut CDFContext, checkpoint: &CDFContextCheckpoint,
  ) {
    self.small.rollback(fc, checkpoint.small);
    self.large.rollback(fc, checkpoint.large);
  }
  pub fn clear(&mut self) {
    self.small.data.clear();
    self.large.data.clear();
  }
}

pub struct ContextWriter<'a> {
  pub bc: BlockContext<'a>,
  pub fc: &'a mut CDFContext,
  pub fc_log: CDFContextLog,
  #[cfg(feature = "desync_finder")]
  pub fc_map: Option<FieldMap>, // For debugging purposes
}

impl<'a> ContextWriter<'a> {
  pub fn new(fc: &'a mut CDFContext, bc: BlockContext<'a>) -> Self {
    let fc_log = CDFContextLog::default();
    #[allow(unused_mut)]
    let mut cw = ContextWriter {
      bc,
      fc,
      fc_log,
      #[cfg(feature = "desync_finder")]
      fc_map: Default::default(),
    };
    #[cfg(feature = "desync_finder")]
    {
      if std::env::var_os("RAV1E_DEBUG").is_some() {
        cw.fc_map = Some(FieldMap { map: cw.fc.build_map() });
      }
    }

    cw
  }

  pub const fn cdf_element_prob(cdf: &[u16], element: usize) -> u16 {
    (if element > 0 { cdf[element - 1] } else { 32768 })
      - (if element + 1 < cdf.len() { cdf[element] } else { 0 })
  }

  pub fn checkpoint(
    &self, tile_bo: &TileBlockOffset, chroma_sampling: ChromaSampling,
  ) -> ContextWriterCheckpoint {
    ContextWriterCheckpoint {
      fc: self.fc_log.checkpoint(),
      bc: self.bc.checkpoint(tile_bo, chroma_sampling),
    }
  }

  pub fn rollback(&mut self, checkpoint: &ContextWriterCheckpoint) {
    self.fc_log.rollback(self.fc, &checkpoint.fc);
    self.bc.rollback(&checkpoint.bc);
    #[cfg(feature = "desync_finder")]
    {
      if self.fc_map.is_some() {
        self.fc_map = Some(FieldMap { map: self.fc.build_map() });
      }
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;

  /// The undo log must capture and restore EXACTLY the updated CDF's words.
  /// The old fixed-width log spilled a large-partition snapshot from the
  /// last `palette_y_color_index_cdf` row into the first words of
  /// `palette_uv_color_index_cdf`; because the small partition rolls back
  /// before the large one, the spilled restore resurrected stale UV
  /// color-index state — a real, content-dependent bitstream desync once
  /// the UV palette adapts those bytes (silent for luma-only palettes,
  /// whose adjacent bytes never changed).
  #[test]
  fn cdf_log_rollback_is_exact_length_across_field_boundaries() {
    let mut fc = Box::new(CDFContext::new(50));
    let mut log = CDFContextLog::default();
    let checkpoint = log.checkpoint();

    let uv_default = fc.palette_uv_color_index_cdf()[0][0];
    let y_default = fc.palette_y_color_index_cdf()[6][4];

    // 1. Adapt the UV n=2 row (small partition) FIRST...
    {
      let uv_row: &[u16; 2] =
        fc.palette_uv_color_index_cdf()[0][0].first_chunk::<2>().unwrap();
      let off = fc.offset(uv_row);
      let cdf = log.push(&mut fc, off);
      cdf[0] = cdf[0].wrapping_add(1000);
      cdf[1] += 1;
    }
    let uv_dirty = fc.palette_uv_color_index_cdf()[0][0];

    // 2. ...then update the LAST luma color-index row (8 wide -> large
    // partition), whose old fixed-width snapshot would capture the dirty
    // UV words above.
    {
      let y_row: &[u16; 8] = &fc.palette_y_color_index_cdf()[6][4];
      let off = fc.offset(y_row);
      let cdf = log.push(&mut fc, off);
      cdf[0] = cdf[0].wrapping_add(777);
      cdf[7] += 1;
    }

    // 3. Roll back: both rows must return exactly to their defaults. The
    // old log left the UV row at its step-1 ("dirty") state: the small
    // partition restored it, then the large partition's 16-word restore
    // re-clobbered it with the dirty snapshot.
    log.rollback(&mut fc, &checkpoint);
    std::assert_eq!(
      fc.palette_y_color_index_cdf()[6][4],
      y_default,
      "luma color-index row must restore exactly"
    );
    std::assert_eq!(
      fc.palette_uv_color_index_cdf()[0][0],
      uv_default,
      "UV color-index row must restore exactly (no cross-field overspill)"
    );
    std::assert_ne!(
      uv_dirty,
      uv_default,
      "sanity: the UV row was actually modified mid-log"
    );
  }
}
