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
  coeff_base: usize,
  coeff_br: usize,
  coeff_eob: usize,
  small: usize,
  large: usize,
  interleaved: usize,
  seq: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct CDFContext {
  pub comp_bwd_ref_cdf: [[[u16; 2]; BWD_REFS - 1]; REF_CONTEXTS],
  pub comp_mode_cdf: [[u16; 2]; COMP_INTER_CONTEXTS],
  pub comp_ref_cdf: [[[u16; 2]; FWD_REFS - 1]; REF_CONTEXTS],
  pub comp_ref_type_cdf: [[u16; 2]; COMP_REF_TYPE_CONTEXTS],
  pub dc_sign_cdf: [[[u16; 2]; DC_SIGN_CONTEXTS]; PLANE_TYPES],
  pub drl_cdfs: [[u16; 2]; DRL_MODE_CONTEXTS],
  pub eob_extra_cdf:
    [[[[u16; 2]; EOB_COEF_CONTEXTS]; PLANE_TYPES]; TxSize::TX_SIZES],
  pub filter_intra_cdfs: [[u16; 2]; BlockSize::BLOCK_SIZES_ALL],
  pub filter_intra_mode_cdf:
    [u16; FilterIntraMode::FILTER_INTRA_MODES as usize],
  pub intra_inter_cdfs: [[u16; 2]; INTRA_INTER_CONTEXTS],
  pub intrabc_cdf: [u16; 2],
  pub lrf_sgrproj_cdf: [u16; 2],
  pub lrf_wiener_cdf: [u16; 2],
  pub newmv_cdf: [[u16; 2]; NEWMV_MODE_CONTEXTS],
  pub palette_uv_mode_cdfs: [[u16; 2]; PALETTE_UV_MODE_CONTEXTS],
  pub palette_y_mode_cdfs:
    [[[u16; 2]; PALETTE_Y_MODE_CONTEXTS]; PALETTE_BSIZE_CTXS],
  pub refmv_cdf: [[u16; 2]; REFMV_MODE_CONTEXTS],
  pub single_ref_cdfs: [[[u16; 2]; SINGLE_REFS - 1]; REF_CONTEXTS],
  pub skip_cdfs: [[u16; 2]; SKIP_CONTEXTS],
  pub txb_skip_cdf: [[[u16; 2]; TXB_SKIP_CONTEXTS]; TxSize::TX_SIZES],
  pub txfm_partition_cdf: [[u16; 2]; TXFM_PARTITION_CONTEXTS],
  pub zeromv_cdf: [[u16; 2]; GLOBALMV_MODE_CONTEXTS],
  pub tx_size_8x8_cdf: [[u16; MAX_TX_DEPTH]; TX_SIZE_CONTEXTS],
  pub inter_tx_3_cdf: [[u16; 2]; TX_SIZE_SQR_CONTEXTS],

  pub coeff_base_eob_cdf:
    [[[[u16; 3]; SIG_COEF_CONTEXTS_EOB]; PLANE_TYPES]; TxSize::TX_SIZES],
  pub lrf_switchable_cdf: [u16; 3],
  pub tx_size_cdf: [[[u16; MAX_TX_DEPTH + 1]; TX_SIZE_CONTEXTS]; BIG_TX_CATS],

  pub coeff_base_cdf:
    [[[[u16; 4]; SIG_COEF_CONTEXTS]; PLANE_TYPES]; TxSize::TX_SIZES],
  pub coeff_br_cdf:
    [[[[u16; BR_CDF_SIZE]; LEVEL_CONTEXTS]; PLANE_TYPES]; TxSize::TX_SIZES],
  pub deblock_delta_cdf: [u16; DELTA_LF_PROBS + 1],
  pub deblock_delta_multi_cdf: [[u16; DELTA_LF_PROBS + 1]; FRAME_LF_COUNT],
  pub delta_q_cdf: [u16; DELTA_Q_PROBS + 1],
  pub partition_w8_cdf: [[u16; 4]; PARTITION_TYPES],

  pub eob_flag_cdf16: [[[u16; 5]; 2]; PLANE_TYPES],
  pub intra_tx_2_cdf: [[[u16; 5]; INTRA_MODES]; TX_SIZE_SQR_CONTEXTS],

  pub eob_flag_cdf32: [[[u16; 6]; 2]; PLANE_TYPES],

  pub angle_delta_cdf: [[u16; 2 * MAX_ANGLE_DELTA + 1]; DIRECTIONAL_MODES],
  pub eob_flag_cdf64: [[[u16; 7]; 2]; PLANE_TYPES],
  pub intra_tx_1_cdf: [[[u16; 7]; INTRA_MODES]; TX_SIZE_SQR_CONTEXTS],
  pub palette_y_size_cdf:
    [[u16; PaletteSize::PALETTE_SIZES as usize]; PALETTE_BSIZE_CTXS],
  pub palette_uv_size_cdf:
    [[u16; PaletteSize::PALETTE_SIZES as usize]; PALETTE_BSIZE_CTXS],

  // Color-index CDFs: the used alphabet is the palette size (2..=8), i.e.
  // only the first `size` entries of each row (count slot at `size - 1`);
  // the writers take fixed-size sub-array views per palette size.
  pub palette_y_color_index_cdf: [[[u16; PaletteColor::PALETTE_COLORS as usize];
    PALETTE_COLOR_INDEX_CONTEXTS];
    PaletteSize::PALETTE_SIZES as usize],
  pub palette_uv_color_index_cdf:
    [[[u16; PaletteColor::PALETTE_COLORS as usize];
      PALETTE_COLOR_INDEX_CONTEXTS]; PaletteSize::PALETTE_SIZES as usize],

  pub cfl_sign_cdf: [u16; CFL_JOINT_SIGNS],
  pub compound_mode_cdf: [[u16; INTER_COMPOUND_MODES]; INTER_MODE_CONTEXTS],
  pub eob_flag_cdf128: [[[u16; 8]; 2]; PLANE_TYPES],
  pub spatial_segmentation_cdfs: [[u16; 8]; 3],
  pub partition_w128_cdf: [[u16; 8]; PARTITION_TYPES],

  pub eob_flag_cdf256: [[[u16; 9]; 2]; PLANE_TYPES],

  pub eob_flag_cdf512: [[[u16; 10]; 2]; PLANE_TYPES],
  pub partition_cdf: [[u16; EXT_PARTITION_TYPES]; 3 * PARTITION_TYPES],

  pub eob_flag_cdf1024: [[[u16; 11]; 2]; PLANE_TYPES],

  pub inter_tx_2_cdf: [[u16; 12]; TX_SIZE_SQR_CONTEXTS],

  pub kf_y_cdf: [[[u16; INTRA_MODES]; KF_MODE_CONTEXTS]; KF_MODE_CONTEXTS],
  pub y_mode_cdf: [[u16; INTRA_MODES]; BLOCK_SIZE_GROUPS],
  pub uv_mode_cdf: [[u16; INTRA_MODES]; INTRA_MODES],

  pub uv_mode_cfl_cdf: [[u16; UV_INTRA_MODES]; INTRA_MODES],

  pub cfl_alpha_cdf: [[u16; CFL_ALPHABET_SIZE]; CFL_ALPHA_CONTEXTS],
  pub inter_tx_1_cdf: [[u16; TX_TYPES]; TX_SIZE_SQR_CONTEXTS],

  pub nmv_context: NMVContext,
}

pub struct CDFOffset<const CDF_LEN: usize> {
  offset: usize,
  phantom: PhantomData<[u16; CDF_LEN]>,
}

impl CDFContext {
  pub fn new(quantizer: u8) -> CDFContext {
    let qctx = match quantizer {
      0..=20 => 0,
      21..=60 => 1,
      61..=120 => 2,
      _ => 3,
    };
    CDFContext {
      partition_w8_cdf: default_partition_w8_cdf,
      partition_w128_cdf: default_partition_w128_cdf,
      partition_cdf: default_partition_cdf,
      kf_y_cdf: default_kf_y_mode_cdf,
      y_mode_cdf: default_if_y_mode_cdf,
      uv_mode_cdf: default_uv_mode_cdf,
      uv_mode_cfl_cdf: default_uv_mode_cfl_cdf,
      cfl_sign_cdf: default_cfl_sign_cdf,
      cfl_alpha_cdf: default_cfl_alpha_cdf,
      newmv_cdf: default_newmv_cdf,
      zeromv_cdf: default_zeromv_cdf,
      refmv_cdf: default_refmv_cdf,
      intra_tx_2_cdf: default_intra_tx_2_cdf,
      intra_tx_1_cdf: default_intra_tx_1_cdf,
      inter_tx_3_cdf: default_inter_tx_3_cdf,
      inter_tx_2_cdf: default_inter_tx_2_cdf,
      inter_tx_1_cdf: default_inter_tx_1_cdf,
      tx_size_8x8_cdf: default_tx_size_8x8_cdf,
      tx_size_cdf: default_tx_size_cdf,
      txfm_partition_cdf: default_txfm_partition_cdf,
      skip_cdfs: default_skip_cdfs,
      intra_inter_cdfs: default_intra_inter_cdf,
      intrabc_cdf: default_intrabc_cdf,
      angle_delta_cdf: default_angle_delta_cdf,
      filter_intra_cdfs: default_filter_intra_cdfs,
      filter_intra_mode_cdf: default_filter_intra_mode_cdf,
      palette_y_mode_cdfs: default_palette_y_mode_cdfs,
      palette_uv_mode_cdfs: default_palette_uv_mode_cdfs,
      palette_y_size_cdf: default_palette_y_size_cdf,
      palette_uv_size_cdf: default_palette_uv_size_cdf,
      palette_y_color_index_cdf: default_palette_y_color_index_cdf,
      palette_uv_color_index_cdf: default_palette_uv_color_index_cdf,
      comp_mode_cdf: default_comp_mode_cdf,
      comp_ref_type_cdf: default_comp_ref_type_cdf,
      comp_ref_cdf: default_comp_ref_cdf,
      comp_bwd_ref_cdf: default_comp_bwdref_cdf,
      single_ref_cdfs: default_single_ref_cdf,
      drl_cdfs: default_drl_cdf,
      compound_mode_cdf: default_compound_mode_cdf,
      nmv_context: default_nmv_context,
      deblock_delta_multi_cdf: default_delta_lf_multi_cdf,
      deblock_delta_cdf: default_delta_lf_cdf,
      delta_q_cdf: default_delta_q_cdf,
      spatial_segmentation_cdfs: default_spatial_pred_seg_tree_cdf,
      lrf_switchable_cdf: default_switchable_restore_cdf,
      lrf_sgrproj_cdf: default_sgrproj_restore_cdf,
      lrf_wiener_cdf: default_wiener_restore_cdf,

      // lv_map
      txb_skip_cdf: av1_default_txb_skip_cdfs[qctx],
      dc_sign_cdf: av1_default_dc_sign_cdfs[qctx],
      eob_extra_cdf: av1_default_eob_extra_cdfs[qctx],

      eob_flag_cdf16: av1_default_eob_multi16_cdfs[qctx],
      eob_flag_cdf32: av1_default_eob_multi32_cdfs[qctx],
      eob_flag_cdf64: av1_default_eob_multi64_cdfs[qctx],
      eob_flag_cdf128: av1_default_eob_multi128_cdfs[qctx],
      eob_flag_cdf256: av1_default_eob_multi256_cdfs[qctx],
      eob_flag_cdf512: av1_default_eob_multi512_cdfs[qctx],
      eob_flag_cdf1024: av1_default_eob_multi1024_cdfs[qctx],

      coeff_base_eob_cdf: av1_default_coeff_base_eob_multi_cdfs[qctx],
      coeff_base_cdf: av1_default_coeff_base_multi_cdfs[qctx],
      coeff_br_cdf: av1_default_coeff_lps_multi_cdfs[qctx],
    }
  }

  pub fn reset_counts(&mut self) {
    macro_rules! reset_1d {
      ($field:expr) => {
        let r = $field.last_mut().unwrap();
        *r = 0;
      };
    }
    macro_rules! reset_2d {
      ($field:expr) => {
        for x in $field.iter_mut() {
          reset_1d!(x);
        }
      };
    }
    macro_rules! reset_3d {
      ($field:expr) => {
        for x in $field.iter_mut() {
          reset_2d!(x);
        }
      };
    }
    macro_rules! reset_4d {
      ($field:expr) => {
        for x in $field.iter_mut() {
          reset_3d!(x);
        }
      };
    }

    reset_2d!(self.partition_w8_cdf);
    reset_2d!(self.partition_w128_cdf);
    reset_2d!(self.partition_cdf);

    reset_3d!(self.kf_y_cdf);
    reset_2d!(self.y_mode_cdf);

    reset_2d!(self.uv_mode_cdf);
    reset_2d!(self.uv_mode_cfl_cdf);
    reset_1d!(self.cfl_sign_cdf);
    reset_2d!(self.cfl_alpha_cdf);
    reset_2d!(self.newmv_cdf);
    reset_2d!(self.zeromv_cdf);
    reset_2d!(self.refmv_cdf);

    reset_3d!(self.intra_tx_2_cdf);
    reset_3d!(self.intra_tx_1_cdf);

    reset_2d!(self.inter_tx_3_cdf);
    reset_2d!(self.inter_tx_2_cdf);
    reset_2d!(self.inter_tx_1_cdf);

    reset_2d!(self.tx_size_8x8_cdf);
    reset_3d!(self.tx_size_cdf);

    reset_2d!(self.txfm_partition_cdf);

    reset_2d!(self.skip_cdfs);
    reset_2d!(self.intra_inter_cdfs);
    reset_1d!(self.intrabc_cdf);
    reset_2d!(self.angle_delta_cdf);
    reset_2d!(self.filter_intra_cdfs);
    reset_1d!(self.filter_intra_mode_cdf);
    reset_3d!(self.palette_y_mode_cdfs);
    reset_2d!(self.palette_uv_mode_cdfs);
    reset_2d!(self.palette_y_size_cdf);
    reset_2d!(self.palette_uv_size_cdf);
    // The color-index CDFs use a per-palette-size partial alphabet: for
    // palette size index `i` (palette size `i + 2`) the adaptation count
    // lives at `[i + 1]`, not at the row's last slot. Mirrors rav1d's
    // frame-end `update_cdf_2d!(5, k + 1, color_map[l][k])`.
    for (i, per_size) in self.palette_y_color_index_cdf.iter_mut().enumerate()
    {
      for cdf in per_size.iter_mut() {
        cdf[i + 1] = 0;
      }
    }
    for (i, per_size) in self.palette_uv_color_index_cdf.iter_mut().enumerate()
    {
      for cdf in per_size.iter_mut() {
        cdf[i + 1] = 0;
      }
    }
    reset_2d!(self.comp_mode_cdf);
    reset_2d!(self.comp_ref_type_cdf);
    reset_3d!(self.comp_ref_cdf);
    reset_3d!(self.comp_bwd_ref_cdf);
    reset_3d!(self.single_ref_cdfs);
    reset_2d!(self.drl_cdfs);
    reset_2d!(self.compound_mode_cdf);
    reset_2d!(self.deblock_delta_multi_cdf);
    reset_1d!(self.deblock_delta_cdf);
    reset_1d!(self.delta_q_cdf);
    reset_2d!(self.spatial_segmentation_cdfs);
    reset_1d!(self.lrf_switchable_cdf);
    reset_1d!(self.lrf_sgrproj_cdf);
    reset_1d!(self.lrf_wiener_cdf);

    reset_1d!(self.nmv_context.joints_cdf);
    for i in 0..2 {
      reset_1d!(self.nmv_context.comps[i].classes_cdf);
      reset_2d!(self.nmv_context.comps[i].class0_fp_cdf);
      reset_1d!(self.nmv_context.comps[i].fp_cdf);
      reset_1d!(self.nmv_context.comps[i].sign_cdf);
      reset_1d!(self.nmv_context.comps[i].class0_hp_cdf);
      reset_1d!(self.nmv_context.comps[i].hp_cdf);
      reset_1d!(self.nmv_context.comps[i].class0_cdf);
      reset_2d!(self.nmv_context.comps[i].bits_cdf);
    }

    // lv_map
    reset_3d!(self.txb_skip_cdf);
    reset_3d!(self.dc_sign_cdf);
    reset_4d!(self.eob_extra_cdf);

    reset_3d!(self.eob_flag_cdf16);
    reset_3d!(self.eob_flag_cdf32);
    reset_3d!(self.eob_flag_cdf64);
    reset_3d!(self.eob_flag_cdf128);
    reset_3d!(self.eob_flag_cdf256);
    reset_3d!(self.eob_flag_cdf512);
    reset_3d!(self.eob_flag_cdf1024);

    reset_4d!(self.coeff_base_eob_cdf);
    reset_4d!(self.coeff_base_cdf);
    reset_4d!(self.coeff_br_cdf);
  }

  /// # Panics
  ///
  /// - If any of the CDF arrays are uninitialized.
  ///   This should never happen and indicates a development error.
  pub fn build_map(&self) -> Vec<(&'static str, usize, usize)> {
    use std::mem::size_of_val;

    let partition_w8_cdf_start =
      self.partition_w8_cdf.first().unwrap().as_ptr() as usize;
    let partition_w8_cdf_end =
      partition_w8_cdf_start + size_of_val(&self.partition_w8_cdf);
    let partition_w128_cdf_start =
      self.partition_w128_cdf.first().unwrap().as_ptr() as usize;
    let partition_w128_cdf_end =
      partition_w128_cdf_start + size_of_val(&self.partition_w128_cdf);
    let partition_cdf_start =
      self.partition_cdf.first().unwrap().as_ptr() as usize;
    let partition_cdf_end =
      partition_cdf_start + size_of_val(&self.partition_cdf);
    let kf_y_cdf_start = self.kf_y_cdf.first().unwrap().as_ptr() as usize;
    let kf_y_cdf_end = kf_y_cdf_start + size_of_val(&self.kf_y_cdf);
    let y_mode_cdf_start = self.y_mode_cdf.first().unwrap().as_ptr() as usize;
    let y_mode_cdf_end = y_mode_cdf_start + size_of_val(&self.y_mode_cdf);
    let uv_mode_cdf_start =
      self.uv_mode_cdf.first().unwrap().as_ptr() as usize;
    let uv_mode_cdf_end = uv_mode_cdf_start + size_of_val(&self.uv_mode_cdf);
    let uv_mode_cfl_cdf_start =
      self.uv_mode_cfl_cdf.first().unwrap().as_ptr() as usize;
    let uv_mode_cfl_cdf_end =
      uv_mode_cfl_cdf_start + size_of_val(&self.uv_mode_cfl_cdf);
    let cfl_sign_cdf_start = self.cfl_sign_cdf.as_ptr() as usize;
    let cfl_sign_cdf_end =
      cfl_sign_cdf_start + size_of_val(&self.cfl_sign_cdf);
    let cfl_alpha_cdf_start =
      self.cfl_alpha_cdf.first().unwrap().as_ptr() as usize;
    let cfl_alpha_cdf_end =
      cfl_alpha_cdf_start + size_of_val(&self.cfl_alpha_cdf);
    let newmv_cdf_start = self.newmv_cdf.first().unwrap().as_ptr() as usize;
    let newmv_cdf_end = newmv_cdf_start + size_of_val(&self.newmv_cdf);
    let zeromv_cdf_start = self.zeromv_cdf.first().unwrap().as_ptr() as usize;
    let zeromv_cdf_end = zeromv_cdf_start + size_of_val(&self.zeromv_cdf);
    let refmv_cdf_start = self.refmv_cdf.first().unwrap().as_ptr() as usize;
    let refmv_cdf_end = refmv_cdf_start + size_of_val(&self.refmv_cdf);
    let intra_tx_2_cdf_start =
      self.intra_tx_2_cdf.first().unwrap().as_ptr() as usize;
    let intra_tx_2_cdf_end =
      intra_tx_2_cdf_start + size_of_val(&self.intra_tx_2_cdf);
    let intra_tx_1_cdf_start =
      self.intra_tx_1_cdf.first().unwrap().as_ptr() as usize;
    let intra_tx_1_cdf_end =
      intra_tx_1_cdf_start + size_of_val(&self.intra_tx_1_cdf);
    let inter_tx_3_cdf_start =
      self.inter_tx_3_cdf.first().unwrap().as_ptr() as usize;
    let inter_tx_3_cdf_end =
      inter_tx_3_cdf_start + size_of_val(&self.inter_tx_3_cdf);
    let inter_tx_2_cdf_start =
      self.inter_tx_2_cdf.first().unwrap().as_ptr() as usize;
    let inter_tx_2_cdf_end =
      inter_tx_2_cdf_start + size_of_val(&self.inter_tx_2_cdf);
    let inter_tx_1_cdf_start =
      self.inter_tx_1_cdf.first().unwrap().as_ptr() as usize;
    let inter_tx_1_cdf_end =
      inter_tx_1_cdf_start + size_of_val(&self.inter_tx_1_cdf);
    let tx_size_8x8_cdf_start =
      self.tx_size_8x8_cdf.first().unwrap().as_ptr() as usize;
    let tx_size_8x8_cdf_end =
      tx_size_8x8_cdf_start + size_of_val(&self.tx_size_8x8_cdf);
    let tx_size_cdf_start =
      self.tx_size_cdf.first().unwrap().as_ptr() as usize;
    let tx_size_cdf_end = tx_size_cdf_start + size_of_val(&self.tx_size_cdf);
    let txfm_partition_cdf_start =
      self.txfm_partition_cdf.first().unwrap().as_ptr() as usize;
    let txfm_partition_cdf_end =
      txfm_partition_cdf_start + size_of_val(&self.txfm_partition_cdf);
    let skip_cdfs_start = self.skip_cdfs.first().unwrap().as_ptr() as usize;
    let skip_cdfs_end = skip_cdfs_start + size_of_val(&self.skip_cdfs);
    let intrabc_cdf_start = self.intrabc_cdf.as_ptr() as usize;
    let intrabc_cdf_end = intrabc_cdf_start + size_of_val(&self.intrabc_cdf);
    let intra_inter_cdfs_start =
      self.intra_inter_cdfs.first().unwrap().as_ptr() as usize;
    let intra_inter_cdfs_end =
      intra_inter_cdfs_start + size_of_val(&self.intra_inter_cdfs);
    let angle_delta_cdf_start =
      self.angle_delta_cdf.first().unwrap().as_ptr() as usize;
    let angle_delta_cdf_end =
      angle_delta_cdf_start + size_of_val(&self.angle_delta_cdf);
    let filter_intra_cdfs_start =
      self.filter_intra_cdfs.first().unwrap().as_ptr() as usize;
    let filter_intra_cdfs_end =
      filter_intra_cdfs_start + size_of_val(&self.filter_intra_cdfs);
    let palette_y_mode_cdfs_start =
      self.palette_y_mode_cdfs.first().unwrap().as_ptr() as usize;
    let palette_y_mode_cdfs_end =
      palette_y_mode_cdfs_start + size_of_val(&self.palette_y_mode_cdfs);
    let palette_uv_mode_cdfs_start =
      self.palette_uv_mode_cdfs.first().unwrap().as_ptr() as usize;
    let palette_uv_mode_cdfs_end =
      palette_uv_mode_cdfs_start + size_of_val(&self.palette_uv_mode_cdfs);
    let palette_y_size_cdf_start =
      self.palette_y_size_cdf.first().unwrap().as_ptr() as usize;
    let palette_y_size_cdf_end =
      palette_y_size_cdf_start + size_of_val(&self.palette_y_size_cdf);
    let palette_uv_size_cdf_start =
      self.palette_uv_size_cdf.first().unwrap().as_ptr() as usize;
    let palette_uv_size_cdf_end =
      palette_uv_size_cdf_start + size_of_val(&self.palette_uv_size_cdf);
    let palette_y_color_index_cdf_start =
      self.palette_y_color_index_cdf.first().unwrap().as_ptr() as usize;
    let palette_y_color_index_cdf_end = palette_y_color_index_cdf_start
      + size_of_val(&self.palette_y_color_index_cdf);
    let palette_uv_color_index_cdf_start =
      self.palette_uv_color_index_cdf.first().unwrap().as_ptr() as usize;
    let palette_uv_color_index_cdf_end = palette_uv_color_index_cdf_start
      + size_of_val(&self.palette_uv_color_index_cdf);
    let comp_mode_cdf_start =
      self.comp_mode_cdf.first().unwrap().as_ptr() as usize;
    let comp_mode_cdf_end =
      comp_mode_cdf_start + size_of_val(&self.comp_mode_cdf);
    let comp_ref_type_cdf_start =
      self.comp_ref_type_cdf.first().unwrap().as_ptr() as usize;
    let comp_ref_type_cdf_end =
      comp_ref_type_cdf_start + size_of_val(&self.comp_ref_type_cdf);
    let comp_ref_cdf_start =
      self.comp_ref_cdf.first().unwrap().as_ptr() as usize;
    let comp_ref_cdf_end =
      comp_ref_cdf_start + size_of_val(&self.comp_ref_cdf);
    let comp_bwd_ref_cdf_start =
      self.comp_bwd_ref_cdf.first().unwrap().as_ptr() as usize;
    let comp_bwd_ref_cdf_end =
      comp_bwd_ref_cdf_start + size_of_val(&self.comp_bwd_ref_cdf);
    let single_ref_cdfs_start =
      self.single_ref_cdfs.first().unwrap().as_ptr() as usize;
    let single_ref_cdfs_end =
      single_ref_cdfs_start + size_of_val(&self.single_ref_cdfs);
    let drl_cdfs_start = self.drl_cdfs.first().unwrap().as_ptr() as usize;
    let drl_cdfs_end = drl_cdfs_start + size_of_val(&self.drl_cdfs);
    let compound_mode_cdf_start =
      self.compound_mode_cdf.first().unwrap().as_ptr() as usize;
    let compound_mode_cdf_end =
      compound_mode_cdf_start + size_of_val(&self.compound_mode_cdf);
    let nmv_context_start = &self.nmv_context as *const NMVContext as usize;
    let nmv_context_end = nmv_context_start + size_of_val(&self.nmv_context);
    let deblock_delta_multi_cdf_start =
      self.deblock_delta_multi_cdf.first().unwrap().as_ptr() as usize;
    let deblock_delta_multi_cdf_end = deblock_delta_multi_cdf_start
      + size_of_val(&self.deblock_delta_multi_cdf);
    let deblock_delta_cdf_start = self.deblock_delta_cdf.as_ptr() as usize;
    let deblock_delta_cdf_end =
      deblock_delta_cdf_start + size_of_val(&self.deblock_delta_cdf);
    let delta_q_cdf_start = self.delta_q_cdf.as_ptr() as usize;
    let delta_q_cdf_end = delta_q_cdf_start + size_of_val(&self.delta_q_cdf);
    let spatial_segmentation_cdfs_start =
      self.spatial_segmentation_cdfs.first().unwrap().as_ptr() as usize;
    let spatial_segmentation_cdfs_end = spatial_segmentation_cdfs_start
      + size_of_val(&self.spatial_segmentation_cdfs);
    let lrf_switchable_cdf_start = self.lrf_switchable_cdf.as_ptr() as usize;
    let lrf_switchable_cdf_end =
      lrf_switchable_cdf_start + size_of_val(&self.lrf_switchable_cdf);
    let lrf_sgrproj_cdf_start = self.lrf_sgrproj_cdf.as_ptr() as usize;
    let lrf_sgrproj_cdf_end =
      lrf_sgrproj_cdf_start + size_of_val(&self.lrf_sgrproj_cdf);
    let lrf_wiener_cdf_start = self.lrf_wiener_cdf.as_ptr() as usize;
    let lrf_wiener_cdf_end =
      lrf_wiener_cdf_start + size_of_val(&self.lrf_wiener_cdf);

    let txb_skip_cdf_start =
      self.txb_skip_cdf.first().unwrap().as_ptr() as usize;
    let txb_skip_cdf_end =
      txb_skip_cdf_start + size_of_val(&self.txb_skip_cdf);
    let dc_sign_cdf_start =
      self.dc_sign_cdf.first().unwrap().as_ptr() as usize;
    let dc_sign_cdf_end = dc_sign_cdf_start + size_of_val(&self.dc_sign_cdf);
    let eob_extra_cdf_start =
      self.eob_extra_cdf.first().unwrap().as_ptr() as usize;
    let eob_extra_cdf_end =
      eob_extra_cdf_start + size_of_val(&self.eob_extra_cdf);
    let eob_flag_cdf16_start =
      self.eob_flag_cdf16.first().unwrap().as_ptr() as usize;
    let eob_flag_cdf16_end =
      eob_flag_cdf16_start + size_of_val(&self.eob_flag_cdf16);
    let eob_flag_cdf32_start =
      self.eob_flag_cdf32.first().unwrap().as_ptr() as usize;
    let eob_flag_cdf32_end =
      eob_flag_cdf32_start + size_of_val(&self.eob_flag_cdf32);
    let eob_flag_cdf64_start =
      self.eob_flag_cdf64.first().unwrap().as_ptr() as usize;
    let eob_flag_cdf64_end =
      eob_flag_cdf64_start + size_of_val(&self.eob_flag_cdf64);
    let eob_flag_cdf128_start =
      self.eob_flag_cdf128.first().unwrap().as_ptr() as usize;
    let eob_flag_cdf128_end =
      eob_flag_cdf128_start + size_of_val(&self.eob_flag_cdf128);
    let eob_flag_cdf256_start =
      self.eob_flag_cdf256.first().unwrap().as_ptr() as usize;
    let eob_flag_cdf256_end =
      eob_flag_cdf256_start + size_of_val(&self.eob_flag_cdf256);
    let eob_flag_cdf512_start =
      self.eob_flag_cdf512.first().unwrap().as_ptr() as usize;
    let eob_flag_cdf512_end =
      eob_flag_cdf512_start + size_of_val(&self.eob_flag_cdf512);
    let eob_flag_cdf1024_start =
      self.eob_flag_cdf1024.first().unwrap().as_ptr() as usize;
    let eob_flag_cdf1024_end =
      eob_flag_cdf1024_start + size_of_val(&self.eob_flag_cdf1024);
    let coeff_base_eob_cdf_start =
      self.coeff_base_eob_cdf.first().unwrap().as_ptr() as usize;
    let coeff_base_eob_cdf_end =
      coeff_base_eob_cdf_start + size_of_val(&self.coeff_base_eob_cdf);
    let coeff_base_cdf_start =
      self.coeff_base_cdf.first().unwrap().as_ptr() as usize;
    let coeff_base_cdf_end =
      coeff_base_cdf_start + size_of_val(&self.coeff_base_cdf);
    let coeff_br_cdf_start =
      self.coeff_br_cdf.first().unwrap().as_ptr() as usize;
    let coeff_br_cdf_end =
      coeff_br_cdf_start + size_of_val(&self.coeff_br_cdf);

    vec![
      ("partition_w8_cdf", partition_w8_cdf_start, partition_w8_cdf_end),
      ("partition_w128_cdf", partition_w128_cdf_start, partition_w128_cdf_end),
      ("partition_cdf", partition_cdf_start, partition_cdf_end),
      ("kf_y_cdf", kf_y_cdf_start, kf_y_cdf_end),
      ("y_mode_cdf", y_mode_cdf_start, y_mode_cdf_end),
      ("uv_mode_cdf", uv_mode_cdf_start, uv_mode_cdf_end),
      ("uv_mode_cfl_cdf", uv_mode_cfl_cdf_start, uv_mode_cfl_cdf_end),
      ("cfl_sign_cdf", cfl_sign_cdf_start, cfl_sign_cdf_end),
      ("cfl_alpha_cdf", cfl_alpha_cdf_start, cfl_alpha_cdf_end),
      ("newmv_cdf", newmv_cdf_start, newmv_cdf_end),
      ("zeromv_cdf", zeromv_cdf_start, zeromv_cdf_end),
      ("refmv_cdf", refmv_cdf_start, refmv_cdf_end),
      ("intra_tx_2_cdf", intra_tx_2_cdf_start, intra_tx_2_cdf_end),
      ("intra_tx_1_cdf", intra_tx_1_cdf_start, intra_tx_1_cdf_end),
      ("inter_tx_3_cdf", inter_tx_3_cdf_start, inter_tx_3_cdf_end),
      ("inter_tx_2_cdf", inter_tx_2_cdf_start, inter_tx_2_cdf_end),
      ("inter_tx_1_cdf", inter_tx_1_cdf_start, inter_tx_1_cdf_end),
      ("tx_size_8x8_cdf", tx_size_8x8_cdf_start, tx_size_8x8_cdf_end),
      ("tx_size_cdf", tx_size_cdf_start, tx_size_cdf_end),
      ("txfm_partition_cdf", txfm_partition_cdf_start, txfm_partition_cdf_end),
      ("skip_cdfs", skip_cdfs_start, skip_cdfs_end),
      ("intra_inter_cdfs", intra_inter_cdfs_start, intra_inter_cdfs_end),
      ("intrabc_cdf", intrabc_cdf_start, intrabc_cdf_end),
      ("angle_delta_cdf", angle_delta_cdf_start, angle_delta_cdf_end),
      ("filter_intra_cdfs", filter_intra_cdfs_start, filter_intra_cdfs_end),
      (
        "palette_y_mode_cdfs",
        palette_y_mode_cdfs_start,
        palette_y_mode_cdfs_end,
      ),
      (
        "palette_uv_mode_cdfs",
        palette_uv_mode_cdfs_start,
        palette_uv_mode_cdfs_end,
      ),
      ("palette_y_size_cdf", palette_y_size_cdf_start, palette_y_size_cdf_end),
      (
        "palette_uv_size_cdf",
        palette_uv_size_cdf_start,
        palette_uv_size_cdf_end,
      ),
      (
        "palette_y_color_index_cdf",
        palette_y_color_index_cdf_start,
        palette_y_color_index_cdf_end,
      ),
      (
        "palette_uv_color_index_cdf",
        palette_uv_color_index_cdf_start,
        palette_uv_color_index_cdf_end,
      ),
      ("comp_mode_cdf", comp_mode_cdf_start, comp_mode_cdf_end),
      ("comp_ref_type_cdf", comp_ref_type_cdf_start, comp_ref_type_cdf_end),
      ("comp_ref_cdf", comp_ref_cdf_start, comp_ref_cdf_end),
      ("comp_bwd_ref_cdf", comp_bwd_ref_cdf_start, comp_bwd_ref_cdf_end),
      ("single_ref_cdfs", single_ref_cdfs_start, single_ref_cdfs_end),
      ("drl_cdfs", drl_cdfs_start, drl_cdfs_end),
      ("compound_mode_cdf", compound_mode_cdf_start, compound_mode_cdf_end),
      ("nmv_context", nmv_context_start, nmv_context_end),
      (
        "deblock_delta_multi_cdf",
        deblock_delta_multi_cdf_start,
        deblock_delta_multi_cdf_end,
      ),
      ("deblock_delta_cdf", deblock_delta_cdf_start, deblock_delta_cdf_end),
      ("delta_q_cdf", delta_q_cdf_start, delta_q_cdf_end),
      (
        "spatial_segmentation_cdfs",
        spatial_segmentation_cdfs_start,
        spatial_segmentation_cdfs_end,
      ),
      ("lrf_switchable_cdf", lrf_switchable_cdf_start, lrf_switchable_cdf_end),
      ("lrf_sgrproj_cdf", lrf_sgrproj_cdf_start, lrf_sgrproj_cdf_end),
      ("lrf_wiener_cdf", lrf_wiener_cdf_start, lrf_wiener_cdf_end),
      ("txb_skip_cdf", txb_skip_cdf_start, txb_skip_cdf_end),
      ("dc_sign_cdf", dc_sign_cdf_start, dc_sign_cdf_end),
      ("eob_extra_cdf", eob_extra_cdf_start, eob_extra_cdf_end),
      ("eob_flag_cdf16", eob_flag_cdf16_start, eob_flag_cdf16_end),
      ("eob_flag_cdf32", eob_flag_cdf32_start, eob_flag_cdf32_end),
      ("eob_flag_cdf64", eob_flag_cdf64_start, eob_flag_cdf64_end),
      ("eob_flag_cdf128", eob_flag_cdf128_start, eob_flag_cdf128_end),
      ("eob_flag_cdf256", eob_flag_cdf256_start, eob_flag_cdf256_end),
      ("eob_flag_cdf512", eob_flag_cdf512_start, eob_flag_cdf512_end),
      ("eob_flag_cdf1024", eob_flag_cdf1024_start, eob_flag_cdf1024_end),
      ("coeff_base_eob_cdf", coeff_base_eob_cdf_start, coeff_base_eob_cdf_end),
      ("coeff_base_cdf", coeff_base_cdf_start, coeff_base_cdf_end),
      ("coeff_br_cdf", coeff_br_cdf_start, coeff_br_cdf_end),
    ]
  }

  pub fn offset<const CDF_LEN: usize>(
    &self, cdf: *const [u16; CDF_LEN],
  ) -> CDFOffset<CDF_LEN> {
    CDFOffset {
      offset: cdf as usize - self as *const _ as usize,
      phantom: PhantomData,
    }
  }

  #[inline(always)]
  pub(crate) fn coeff_base_mut_idx(
    &mut self, txs_ctx: usize, plane_type: usize, coeff_ctx: usize,
  ) -> (&mut [u16; 4], usize) {
    let idx =
      (txs_ctx * PLANE_TYPES + plane_type) * SIG_COEF_CONTEXTS + coeff_ctx;
    (&mut self.coeff_base_cdf[txs_ctx][plane_type][coeff_ctx], idx)
  }

  #[inline(always)]
  pub(crate) fn coeff_base_eob_mut_idx(
    &mut self, txs_ctx: usize, plane_type: usize, coeff_ctx: usize,
  ) -> (&mut [u16; 3], usize) {
    let idx =
      (txs_ctx * PLANE_TYPES + plane_type) * SIG_COEF_CONTEXTS_EOB + coeff_ctx;
    (&mut self.coeff_base_eob_cdf[txs_ctx][plane_type][coeff_ctx], idx)
  }

  #[inline(always)]
  pub(crate) fn coeff_br_mut_idx(
    &mut self, txs_ctx: usize, plane_type: usize, br_ctx: usize,
  ) -> (&mut [u16; BR_CDF_SIZE], usize) {
    let idx = (txs_ctx * PLANE_TYPES + plane_type) * LEVEL_CONTEXTS + br_ctx;
    (&mut self.coeff_br_cdf[txs_ctx][plane_type][br_ctx], idx)
  }

  #[inline(always)]
  fn resolve_fast_mut<const CDF_LEN: usize>(
    &mut self, byte_offset: usize,
  ) -> &mut [u16; CDF_LEN] {
    debug_assert!(byte_offset.is_multiple_of(2));
    macro_rules! flat_chunks {
      ($e:expr, 1) => {
        std::slice::from_mut(&mut $e)
      };
      ($e:expr, 2) => {
        &mut $e
      };
      ($e:expr, 3) => {
        $e.as_flattened_mut()
      };
      ($e:expr, 4) => {
        $e.as_flattened_mut().as_flattened_mut()
      };
    }
    macro_rules! check {
      ($field:ident, $dim:tt, $len:literal) => {{
        const OFF: usize = std::mem::offset_of!(CDFContext, $field);
        const SIZE: usize = {
          const fn sz<T>(_f: fn(&CDFContext) -> &T) -> usize {
            std::mem::size_of::<T>()
          }
          sz(|c| &c.$field)
        };
        const ELEM_BYTES: usize = 2 * $len;
        let rel = byte_offset.wrapping_sub(OFF);
        if rel < SIZE && rel.is_multiple_of(ELEM_BYTES) {
          // `rel < SIZE` and `rel % ELEM_BYTES == 0` prove
          // `rel / ELEM_BYTES < SIZE / ELEM_BYTES == flat.len()`,
          // and `CDF_LEN == $len` statically elides the array conversion.
          let idx = rel / ELEM_BYTES;
          return flat_chunks!(self.$field, $dim)[idx]
            .as_mut_slice()
            .try_into()
            .unwrap();
        }
      }};
    }

    if CDF_LEN == 4 {
      check!(coeff_base_cdf, 4, 4);
      check!(coeff_br_cdf, 4, 4);
      check!(partition_w8_cdf, 2, 4);
    } else if CDF_LEN == 3 {
      check!(coeff_base_eob_cdf, 4, 3);
      check!(tx_size_cdf, 3, 3);
      check!(lrf_switchable_cdf, 1, 3);
    } else if CDF_LEN == 2 {
      check!(txb_skip_cdf, 3, 2);
      check!(dc_sign_cdf, 3, 2);
      check!(eob_extra_cdf, 4, 2);
      check!(skip_cdfs, 2, 2);
      check!(txfm_partition_cdf, 2, 2);
      check!(filter_intra_cdfs, 2, 2);
      check!(tx_size_8x8_cdf, 2, 2);
      check!(intra_inter_cdfs, 2, 2);
      check!(inter_tx_3_cdf, 2, 2);
    } else if CDF_LEN == 5 {
      check!(eob_flag_cdf16, 3, 5);
      check!(intra_tx_2_cdf, 3, 5);
    } else if CDF_LEN == 6 {
      check!(eob_flag_cdf32, 3, 6);
    } else if CDF_LEN == 7 {
      check!(eob_flag_cdf64, 3, 7);
      check!(intra_tx_1_cdf, 3, 7);
      check!(angle_delta_cdf, 2, 7);
    } else if CDF_LEN == 8 {
      check!(eob_flag_cdf128, 3, 8);
      check!(partition_w128_cdf, 2, 8);
      check!(cfl_sign_cdf, 1, 8);
      check!(compound_mode_cdf, 2, 8);
    } else if CDF_LEN == 9 {
      check!(eob_flag_cdf256, 3, 9);
    } else if CDF_LEN == 10 {
      check!(eob_flag_cdf512, 3, 10);
      check!(partition_cdf, 2, 10);
    } else if CDF_LEN == 11 {
      check!(eob_flag_cdf1024, 3, 11);
    } else if CDF_LEN == 12 {
      check!(inter_tx_2_cdf, 2, 12);
    } else if CDF_LEN == 13 {
      check!(kf_y_cdf, 3, 13);
      check!(y_mode_cdf, 2, 13);
      check!(uv_mode_cdf, 2, 13);
    } else if CDF_LEN == 14 {
      check!(uv_mode_cfl_cdf, 2, 14);
    } else if CDF_LEN == 16 {
      check!(cfl_alpha_cdf, 2, 16);
      check!(inter_tx_1_cdf, 2, 16);
    }
    self.resolve_slice_mut_fallback(byte_offset, CDF_LEN).try_into().unwrap()
  }

  #[inline(never)]
  fn rollback_small_other(
    &mut self, offset: usize, cdf_len: usize, entry: [u16; 4],
  ) {
    macro_rules! restore_arr {
      ($field:ident, 2, $len:literal) => {{
        const OFF: usize = std::mem::offset_of!(CDFContext, $field);
        const SIZE: usize = {
          const fn sz<T>(_f: fn(&CDFContext) -> &T) -> usize {
            std::mem::size_of::<T>()
          }
          sz(|c| &c.$field)
        };
        let rel = offset.wrapping_sub(OFF);
        if rel < SIZE && rel.is_multiple_of(2 * $len) {
          let src: &[u16; $len] = entry[..$len].try_into().unwrap();
          self.$field[rel / (2 * $len)] = *src;
          return;
        }
      }};
      ($field:ident, 3, $len:literal) => {{
        const OFF: usize = std::mem::offset_of!(CDFContext, $field);
        const SIZE: usize = {
          const fn sz<T>(_f: fn(&CDFContext) -> &T) -> usize {
            std::mem::size_of::<T>()
          }
          sz(|c| &c.$field)
        };
        let rel = offset.wrapping_sub(OFF);
        if rel < SIZE && rel.is_multiple_of(2 * $len) {
          let src: &[u16; $len] = entry[..$len].try_into().unwrap();
          self.$field.as_flattened_mut()[rel / (2 * $len)] = *src;
          return;
        }
      }};
      ($field:ident, 4, $len:literal) => {{
        const OFF: usize = std::mem::offset_of!(CDFContext, $field);
        const SIZE: usize = {
          const fn sz<T>(_f: fn(&CDFContext) -> &T) -> usize {
            std::mem::size_of::<T>()
          }
          sz(|c| &c.$field)
        };
        let rel = offset.wrapping_sub(OFF);
        if rel < SIZE && rel.is_multiple_of(2 * $len) {
          let src: &[u16; $len] = entry[..$len].try_into().unwrap();
          self.$field.as_flattened_mut().as_flattened_mut()
            [rel / (2 * $len)] = *src;
          return;
        }
      }};
    }
    match cdf_len {
      2 => {
        restore_arr!(txb_skip_cdf, 3, 2);
        restore_arr!(dc_sign_cdf, 3, 2);
        restore_arr!(eob_extra_cdf, 4, 2);
        restore_arr!(skip_cdfs, 2, 2);
        restore_arr!(txfm_partition_cdf, 2, 2);
        restore_arr!(filter_intra_cdfs, 2, 2);
        restore_arr!(tx_size_8x8_cdf, 2, 2);
      }
      3 => {
        restore_arr!(tx_size_cdf, 3, 3);
      }
      4 => {
        restore_arr!(partition_w8_cdf, 2, 4);
      }
      _ => {}
    }
    let dst = self.resolve_slice_mut_fallback(offset, cdf_len);
    dst.copy_from_slice(&entry[..cdf_len]);
  }

  #[inline(never)]
  fn rollback_large_entry(
    &mut self, offset: usize, cdf_len: usize, entry: &[u16],
  ) {
    macro_rules! flat_chunks {
      ($e:expr, 1) => {
        std::slice::from_mut(&mut $e)
      };
      ($e:expr, 2) => {
        &mut $e
      };
      ($e:expr, 3) => {
        $e.as_flattened_mut()
      };
    }
    macro_rules! restore_arr {
      ($field:ident, $dim:tt, $len:literal) => {{
        const OFF: usize = std::mem::offset_of!(CDFContext, $field);
        const SIZE: usize = {
          const fn sz<T>(_f: fn(&CDFContext) -> &T) -> usize {
            std::mem::size_of::<T>()
          }
          sz(|c| &c.$field)
        };
        let rel = offset.wrapping_sub(OFF);
        if rel < SIZE && rel.is_multiple_of(2 * $len) {
          let src: &[u16; $len] = entry[..$len].try_into().unwrap();
          flat_chunks!(self.$field, $dim)[rel / (2 * $len)] = *src;
          return;
        }
      }};
    }
    match cdf_len {
      5 => {
        restore_arr!(eob_flag_cdf16, 3, 5);
        restore_arr!(intra_tx_2_cdf, 3, 5);
      }
      6 => restore_arr!(eob_flag_cdf32, 3, 6),
      7 => {
        restore_arr!(eob_flag_cdf64, 3, 7);
        restore_arr!(intra_tx_1_cdf, 3, 7);
        restore_arr!(angle_delta_cdf, 2, 7);
      }
      8 => {
        restore_arr!(eob_flag_cdf128, 3, 8);
        restore_arr!(partition_w128_cdf, 2, 8);
        restore_arr!(cfl_sign_cdf, 1, 8);
      }
      9 => restore_arr!(eob_flag_cdf256, 3, 9),
      10 => {
        restore_arr!(eob_flag_cdf512, 3, 10);
        restore_arr!(partition_cdf, 2, 10);
      }
      11 => restore_arr!(eob_flag_cdf1024, 3, 11),
      12 => restore_arr!(inter_tx_2_cdf, 2, 12),
      13 => {
        restore_arr!(kf_y_cdf, 3, 13);
        restore_arr!(y_mode_cdf, 2, 13);
        restore_arr!(uv_mode_cdf, 2, 13);
      }
      14 => restore_arr!(uv_mode_cfl_cdf, 2, 14),
      16 => {
        restore_arr!(cfl_alpha_cdf, 2, 16);
        restore_arr!(inter_tx_1_cdf, 2, 16);
      }
      _ => {}
    }
    let dst = self.resolve_slice_mut_fallback(offset, cdf_len);
    dst.copy_from_slice(entry);
  }

  #[inline(never)]
  fn resolve_slice_mut_fallback(
    &mut self, byte_offset: usize, len: usize,
  ) -> &mut [u16] {
    debug_assert!(byte_offset.is_multiple_of(2));
    macro_rules! leaf {
      ($field:ident, 1) => {{
        let w = (byte_offset - std::mem::offset_of!(Self, $field)) >> 1;
        &mut self.$field[w..w + len]
      }};
      ($field:ident, 2) => {{
        let w = (byte_offset - std::mem::offset_of!(Self, $field)) >> 1;
        &mut self.$field.as_flattened_mut()[w..w + len]
      }};
      ($field:ident, 3) => {{
        let w = (byte_offset - std::mem::offset_of!(Self, $field)) >> 1;
        &mut self.$field.as_flattened_mut().as_flattened_mut()[w..w + len]
      }};
      ($field:ident, 4) => {{
        let w = (byte_offset - std::mem::offset_of!(Self, $field)) >> 1;
        &mut self
          .$field
          .as_flattened_mut()
          .as_flattened_mut()
          .as_flattened_mut()[w..w + len]
      }};
    }
    macro_rules! node {
      ($split:ident, $lt:expr, $ge:expr) => {
        if byte_offset < std::mem::offset_of!(Self, $split) {
          $lt
        } else {
          $ge
        }
      };
    }
    // Balanced binary search over #[repr(C)] CDFContext fields in declaration order.
    node!(
      deblock_delta_cdf,
      node!(
        palette_uv_mode_cdfs,
        node!(
          filter_intra_cdfs,
          node!(
            comp_ref_type_cdf,
            node!(
              comp_mode_cdf,
              leaf!(comp_bwd_ref_cdf, 3),
              node!(
                comp_ref_cdf,
                leaf!(comp_mode_cdf, 2),
                leaf!(comp_ref_cdf, 3)
              )
            ),
            node!(
              dc_sign_cdf,
              leaf!(comp_ref_type_cdf, 2),
              node!(
                drl_cdfs,
                leaf!(dc_sign_cdf, 3),
                node!(
                  eob_extra_cdf,
                  leaf!(drl_cdfs, 2),
                  leaf!(eob_extra_cdf, 4)
                )
              )
            )
          ),
          node!(
            lrf_sgrproj_cdf,
            node!(
              intra_inter_cdfs,
              node!(
                filter_intra_mode_cdf,
                leaf!(filter_intra_cdfs, 2),
                leaf!(filter_intra_mode_cdf, 1)
              ),
              node!(
                intrabc_cdf,
                leaf!(intra_inter_cdfs, 2),
                leaf!(intrabc_cdf, 1)
              )
            ),
            node!(
              newmv_cdf,
              node!(
                lrf_wiener_cdf,
                leaf!(lrf_sgrproj_cdf, 1),
                leaf!(lrf_wiener_cdf, 1)
              ),
              leaf!(newmv_cdf, 2)
            )
          )
        ),
        node!(
          zeromv_cdf,
          node!(
            skip_cdfs,
            node!(
              refmv_cdf,
              node!(
                palette_y_mode_cdfs,
                leaf!(palette_uv_mode_cdfs, 2),
                leaf!(palette_y_mode_cdfs, 3)
              ),
              node!(
                single_ref_cdfs,
                leaf!(refmv_cdf, 2),
                leaf!(single_ref_cdfs, 3)
              )
            ),
            node!(
              txfm_partition_cdf,
              node!(txb_skip_cdf, leaf!(skip_cdfs, 2), leaf!(txb_skip_cdf, 3)),
              leaf!(txfm_partition_cdf, 2)
            )
          ),
          node!(
            coeff_base_eob_cdf,
            node!(
              inter_tx_3_cdf,
              node!(
                tx_size_8x8_cdf,
                leaf!(zeromv_cdf, 2),
                leaf!(tx_size_8x8_cdf, 2)
              ),
              leaf!(inter_tx_3_cdf, 2)
            ),
            node!(
              coeff_base_cdf,
              node!(
                tx_size_cdf,
                node!(
                  lrf_switchable_cdf,
                  leaf!(coeff_base_eob_cdf, 4),
                  leaf!(lrf_switchable_cdf, 1)
                ),
                leaf!(tx_size_cdf, 3)
              ),
              node!(
                coeff_br_cdf,
                leaf!(coeff_base_cdf, 4),
                leaf!(coeff_br_cdf, 4)
              )
            )
          )
        )
      ),
      node!(
        compound_mode_cdf,
        node!(
          angle_delta_cdf,
          node!(
            partition_w8_cdf,
            node!(
              delta_q_cdf,
              node!(
                deblock_delta_multi_cdf,
                leaf!(deblock_delta_cdf, 1),
                leaf!(deblock_delta_multi_cdf, 2)
              ),
              leaf!(delta_q_cdf, 1)
            ),
            node!(
              intra_tx_2_cdf,
              node!(
                eob_flag_cdf16,
                leaf!(partition_w8_cdf, 2),
                leaf!(eob_flag_cdf16, 3)
              ),
              node!(
                eob_flag_cdf32,
                leaf!(intra_tx_2_cdf, 3),
                leaf!(eob_flag_cdf32, 3)
              )
            )
          ),
          node!(
            palette_uv_size_cdf,
            node!(
              intra_tx_1_cdf,
              node!(
                eob_flag_cdf64,
                leaf!(angle_delta_cdf, 2),
                leaf!(eob_flag_cdf64, 3)
              ),
              node!(
                palette_y_size_cdf,
                leaf!(intra_tx_1_cdf, 3),
                leaf!(palette_y_size_cdf, 2)
              )
            ),
            node!(
              cfl_sign_cdf,
              node!(
                palette_y_color_index_cdf,
                leaf!(palette_uv_size_cdf, 2),
                node!(
                  palette_uv_color_index_cdf,
                  leaf!(palette_y_color_index_cdf, 3),
                  leaf!(palette_uv_color_index_cdf, 3)
                )
              ),
              leaf!(cfl_sign_cdf, 1)
            )
          )
        ),
        node!(
          inter_tx_2_cdf,
          node!(
            eob_flag_cdf256,
            node!(
              spatial_segmentation_cdfs,
              node!(
                eob_flag_cdf128,
                leaf!(compound_mode_cdf, 2),
                leaf!(eob_flag_cdf128, 3)
              ),
              node!(
                partition_w128_cdf,
                leaf!(spatial_segmentation_cdfs, 2),
                leaf!(partition_w128_cdf, 2)
              )
            ),
            node!(
              partition_cdf,
              node!(
                eob_flag_cdf512,
                leaf!(eob_flag_cdf256, 3),
                leaf!(eob_flag_cdf512, 3)
              ),
              node!(
                eob_flag_cdf1024,
                leaf!(partition_cdf, 2),
                leaf!(eob_flag_cdf1024, 3)
              )
            )
          ),
          node!(
            uv_mode_cfl_cdf,
            node!(
              y_mode_cdf,
              node!(kf_y_cdf, leaf!(inter_tx_2_cdf, 2), leaf!(kf_y_cdf, 3)),
              node!(uv_mode_cdf, leaf!(y_mode_cdf, 2), leaf!(uv_mode_cdf, 2))
            ),
            node!(
              nmv_context,
              node!(
                cfl_alpha_cdf,
                leaf!(uv_mode_cfl_cdf, 2),
                node!(
                  inter_tx_1_cdf,
                  leaf!(cfl_alpha_cdf, 2),
                  leaf!(inter_tx_1_cdf, 2)
                )
              ),
              resolve_nmv_slice_mut(
                &mut self.nmv_context,
                byte_offset - std::mem::offset_of!(Self, nmv_context),
                len
              )
            )
          )
        )
      )
    )
  }
}

#[inline(always)]
fn resolve_nmv_slice_mut(
  nmv: &mut NMVContext, rel_offset: usize, len: usize,
) -> &mut [u16] {
  debug_assert!(rel_offset.is_multiple_of(2));
  let comps_off = std::mem::offset_of!(NMVContext, comps);
  if rel_offset < comps_off {
    let w = (rel_offset - std::mem::offset_of!(NMVContext, joints_cdf)) >> 1;
    return &mut nmv.joints_cdf[w..w + len];
  }
  let comp_stride = std::mem::size_of::<NMVComponent>();
  let comp_rel = rel_offset - comps_off;
  let (comp, off) = if comp_rel < comp_stride {
    (&mut nmv.comps[0], comp_rel)
  } else {
    (&mut nmv.comps[1], comp_rel - comp_stride)
  };
  if off < std::mem::offset_of!(NMVComponent, bits_cdf) {
    if off < std::mem::offset_of!(NMVComponent, hp_cdf) {
      if off < std::mem::offset_of!(NMVComponent, class0_hp_cdf) {
        let w = (off - std::mem::offset_of!(NMVComponent, sign_cdf)) >> 1;
        &mut comp.sign_cdf[w..w + len]
      } else {
        let w = (off - std::mem::offset_of!(NMVComponent, class0_hp_cdf)) >> 1;
        &mut comp.class0_hp_cdf[w..w + len]
      }
    } else if off < std::mem::offset_of!(NMVComponent, class0_cdf) {
      let w = (off - std::mem::offset_of!(NMVComponent, hp_cdf)) >> 1;
      &mut comp.hp_cdf[w..w + len]
    } else {
      let w = (off - std::mem::offset_of!(NMVComponent, class0_cdf)) >> 1;
      &mut comp.class0_cdf[w..w + len]
    }
  } else if off < std::mem::offset_of!(NMVComponent, fp_cdf) {
    if off < std::mem::offset_of!(NMVComponent, class0_fp_cdf) {
      let w = (off - std::mem::offset_of!(NMVComponent, bits_cdf)) >> 1;
      &mut comp.bits_cdf.as_flattened_mut()[w..w + len]
    } else {
      let w = (off - std::mem::offset_of!(NMVComponent, class0_fp_cdf)) >> 1;
      &mut comp.class0_fp_cdf.as_flattened_mut()[w..w + len]
    }
  } else if off < std::mem::offset_of!(NMVComponent, classes_cdf) {
    let w = (off - std::mem::offset_of!(NMVComponent, fp_cdf)) >> 1;
    &mut comp.fp_cdf[w..w + len]
  } else {
    let w = (off - std::mem::offset_of!(NMVComponent, classes_cdf)) >> 1;
    &mut comp.classes_cdf[w..w + len]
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

#[allow(unused_macros)]
macro_rules! symbol_with_update_direct {
  ($self:ident, $w:ident, $s:expr, $cdf_and_off:expr) => {{
    let (cdf, off) = $cdf_and_off;
    #[cfg(feature = "desync_finder")]
    let _cdf_ptr = cdf.as_ptr() as usize;
    let sym = $s;
    $self.fc_log.push_slice(cdf, off);
    $w.symbol(sym, cdf);
    crate::ec::update_cdf(cdf, sym);
    #[cfg(feature = "desync_finder")]
    {
      if let Some(map) = $self.fc_map.as_ref() {
        map.lookup(_cdf_ptr);
      }
    }
  }};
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
  pub seq: Vec<u32>,
}

impl<const ENTRY_LEN: usize> CDFContextLogPartition<ENTRY_LEN> {
  fn new(capacity: usize) -> Self {
    Self {
      data: Vec::with_capacity(capacity),
      seq: Vec::with_capacity(capacity),
    }
  }
  #[inline(always)]
  fn push_slice<const CDF_LEN: usize>(
    &mut self, slice: &[u16; CDF_LEN], byte_offset: usize, seq: u32,
  ) {
    debug_assert!(CDF_LEN + 2 <= ENTRY_LEN);
    debug_assert!(byte_offset <= <u16>::MAX.into());
    let mut entry = [0u16; ENTRY_LEN];
    entry[..CDF_LEN].copy_from_slice(slice);
    entry[ENTRY_LEN - 2] = byte_offset as u16;
    entry[ENTRY_LEN - 1] = CDF_LEN as u16;
    self.data.push(entry);
    self.seq.push(seq);
  }
  #[inline(always)]
  fn push<'a, const CDF_LEN: usize>(
    &mut self, fc: &'a mut CDFContext, cdf: CDFOffset<CDF_LEN>, seq: u32,
  ) -> &'a mut [u16; CDF_LEN] {
    debug_assert!(CDF_LEN + 2 <= ENTRY_LEN);
    debug_assert!(cdf.offset <= <u16>::MAX.into());
    let slice = fc.resolve_fast_mut::<CDF_LEN>(cdf.offset);
    self.push_slice(slice, cdf.offset, seq);
    slice
  }
  #[inline(always)]
  fn truncate(&mut self, len: usize) {
    self.data.truncate(len);
    self.seq.truncate(len);
  }
  fn clear(&mut self) {
    self.data.clear();
    self.seq.clear();
  }
}

const CDF_LEN_SMALL: usize = 4;

enum InterleavedEntry {
  CoeffBase { idx: u16, vals: [u16; 4] },
  CoeffBr { idx: u16, vals: [u16; BR_CDF_SIZE] },
  CoeffEob { idx: u16, vals: [u16; 3] },
  Generic { offset: u16, len: u16, vals: [u16; CDF_LEN_MAX] },
}

pub struct CDFContextLog {
  seq: u32,
  coeff_base: Vec<(u16, [u16; 4])>,
  coeff_br: Vec<(u16, [u16; BR_CDF_SIZE])>,
  coeff_eob: Vec<(u16, [u16; 3])>,
  small: CDFContextLogPartition<{ CDF_LEN_SMALL + 2 }>,
  large: CDFContextLogPartition<{ CDF_LEN_MAX + 2 }>,
  interleaved: Vec<InterleavedEntry>,
}

impl Default for CDFContextLog {
  fn default() -> Self {
    Self {
      seq: 0,
      coeff_base: Vec::with_capacity(1 << 16),
      coeff_br: Vec::with_capacity(1 << 13),
      coeff_eob: Vec::with_capacity(1 << 12),
      small: CDFContextLogPartition::new(1 << 13),
      large: CDFContextLogPartition::new(1 << 9),
      interleaved: Vec::new(),
    }
  }
}

impl CDFContextLog {
  fn checkpoint(&self) -> CDFContextCheckpoint {
    CDFContextCheckpoint {
      coeff_base: self.coeff_base.len(),
      coeff_br: self.coeff_br.len(),
      coeff_eob: self.coeff_eob.len(),
      small: self.small.data.len(),
      large: self.large.data.len(),
      interleaved: self.interleaved.len(),
      seq: self.seq,
    }
  }
  #[inline(always)]
  fn next_seq(&mut self) -> u32 {
    self.seq += 1;
    self.seq
  }
  #[cold]
  #[inline(never)]
  fn push_interleaved_coeff_base(&mut self, idx: usize, cdf: &[u16; 4]) {
    self
      .interleaved
      .push(InterleavedEntry::CoeffBase { idx: idx as u16, vals: *cdf });
  }
  #[cold]
  #[inline(never)]
  fn push_interleaved_coeff_br(
    &mut self, idx: usize, cdf: &[u16; BR_CDF_SIZE],
  ) {
    self
      .interleaved
      .push(InterleavedEntry::CoeffBr { idx: idx as u16, vals: *cdf });
  }
  #[cold]
  #[inline(never)]
  fn push_interleaved_coeff_eob(&mut self, idx: usize, cdf: &[u16; 3]) {
    self
      .interleaved
      .push(InterleavedEntry::CoeffEob { idx: idx as u16, vals: *cdf });
  }
  #[cold]
  #[inline(never)]
  fn push_interleaved_generic<'a, const CDF_LEN: usize>(
    &mut self, fc: &'a mut CDFContext, cdf: CDFOffset<CDF_LEN>,
  ) -> &'a mut [u16; CDF_LEN] {
    debug_assert!(CDF_LEN <= CDF_LEN_MAX);
    debug_assert!(cdf.offset <= <u16>::MAX.into());
    let slice = fc.resolve_fast_mut::<CDF_LEN>(cdf.offset);
    let mut vals = [0u16; CDF_LEN_MAX];
    vals[..CDF_LEN].copy_from_slice(slice);
    self.interleaved.push(InterleavedEntry::Generic {
      offset: cdf.offset as u16,
      len: CDF_LEN as u16,
      vals,
    });
    slice
  }
  #[cold]
  #[inline(never)]
  fn push_coeff_from_generic<'a, const CDF_LEN: usize>(
    &mut self, fc: &'a mut CDFContext, cdf: CDFOffset<CDF_LEN>,
  ) -> &'a mut [u16; CDF_LEN] {
    const fn sz<T>(_f: fn(&CDFContext) -> &T) -> usize {
      std::mem::size_of::<T>()
    }
    const COEFF_EOB_OFF: usize =
      std::mem::offset_of!(CDFContext, coeff_base_eob_cdf);
    const COEFF_EOB_SIZE: usize = sz(|c| &c.coeff_base_eob_cdf);
    const COEFF_BASE_OFF: usize =
      std::mem::offset_of!(CDFContext, coeff_base_cdf);
    const COEFF_BASE_SIZE: usize = sz(|c| &c.coeff_base_cdf);
    const COEFF_BR_OFF: usize = std::mem::offset_of!(CDFContext, coeff_br_cdf);
    const COEFF_BR_SIZE: usize = sz(|c| &c.coeff_br_cdf);

    if CDF_LEN == 4 {
      let rel_base = cdf.offset.wrapping_sub(COEFF_BASE_OFF);
      if rel_base < COEFF_BASE_SIZE && (rel_base & 7) == 0 {
        let slice = fc.resolve_fast_mut::<CDF_LEN>(cdf.offset);
        self.coeff_base.push((
          (rel_base >> 3) as u16,
          [slice[0], slice[1], slice[2], slice[3]],
        ));
        return slice;
      }
      let rel_br = cdf.offset.wrapping_sub(COEFF_BR_OFF);
      if rel_br < COEFF_BR_SIZE && (rel_br & 7) == 0 {
        let slice = fc.resolve_fast_mut::<CDF_LEN>(cdf.offset);
        self.coeff_br.push((
          (rel_br >> 3) as u16,
          [slice[0], slice[1], slice[2], slice[3]],
        ));
        return slice;
      }
    } else if CDF_LEN == 3 {
      let rel_eob = cdf.offset.wrapping_sub(COEFF_EOB_OFF);
      if rel_eob < COEFF_EOB_SIZE && rel_eob.is_multiple_of(6) {
        let slice = fc.resolve_fast_mut::<CDF_LEN>(cdf.offset);
        self
          .coeff_eob
          .push(((rel_eob / 6) as u16, [slice[0], slice[1], slice[2]]));
        return slice;
      }
    }
    self.push_interleaved_generic(fc, cdf)
  }
  #[inline(always)]
  pub(crate) fn push_coeff_base(&mut self, idx: usize, cdf: &[u16; 4]) {
    if self.interleaved.is_empty() {
      self.coeff_base.push((idx as u16, *cdf));
    } else {
      self.push_interleaved_coeff_base(idx, cdf);
    }
  }
  #[inline(always)]
  pub(crate) fn push_coeff_br(
    &mut self, idx: usize, cdf: &[u16; BR_CDF_SIZE],
  ) {
    if self.interleaved.is_empty() {
      self.coeff_br.push((idx as u16, *cdf));
    } else {
      self.push_interleaved_coeff_br(idx, cdf);
    }
  }
  #[inline(always)]
  pub(crate) fn push_coeff_eob(&mut self, idx: usize, cdf: &[u16; 3]) {
    if self.interleaved.is_empty() {
      self.coeff_eob.push((idx as u16, *cdf));
    } else {
      self.push_interleaved_coeff_eob(idx, cdf);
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
      assert!(size_of::<CDFContext>() <= <u16>::MAX as usize);
    }
    if !self.interleaved.is_empty() {
      return self.push_interleaved_generic(fc, cdf);
    }
    const fn sz<T>(_f: fn(&CDFContext) -> &T) -> usize {
      std::mem::size_of::<T>()
    }
    const COEFF_EOB_OFF: usize =
      std::mem::offset_of!(CDFContext, coeff_base_eob_cdf);
    const COEFF_EOB_SIZE: usize = sz(|c| &c.coeff_base_eob_cdf);
    const COEFF_BASE_OFF: usize =
      std::mem::offset_of!(CDFContext, coeff_base_cdf);
    const COEFF_BASE_SIZE: usize = sz(|c| &c.coeff_base_cdf);
    const COEFF_BR_OFF: usize = std::mem::offset_of!(CDFContext, coeff_br_cdf);
    const COEFF_BR_SIZE: usize = sz(|c| &c.coeff_br_cdf);

    let start = cdf.offset;
    let end = start + 2 * CDF_LEN;
    if (end > COEFF_EOB_OFF && start < COEFF_EOB_OFF + COEFF_EOB_SIZE)
      || (end > COEFF_BASE_OFF && start < COEFF_BASE_OFF + COEFF_BASE_SIZE)
      || (end > COEFF_BR_OFF && start < COEFF_BR_OFF + COEFF_BR_SIZE)
    {
      return self.push_coeff_from_generic(fc, cdf);
    }
    let seq = self.next_seq();
    if CDF_LEN <= CDF_LEN_SMALL {
      self.small.push(fc, cdf, seq)
    } else {
      self.large.push(fc, cdf, seq)
    }
  }
  #[inline(always)]
  fn rollback_small_one(
    fc: &mut CDFContext, entry: &[u16; CDF_LEN_SMALL + 2],
  ) {
    let offset = entry[CDF_LEN_SMALL] as usize;
    let cdf_len = entry[CDF_LEN_SMALL + 1] as usize;
    debug_assert!(cdf_len <= CDF_LEN_SMALL);
    fc.rollback_small_other(
      offset,
      cdf_len,
      [entry[0], entry[1], entry[2], entry[3]],
    );
  }
  #[inline(always)]
  fn rollback_large_one(fc: &mut CDFContext, entry: &[u16; CDF_LEN_MAX + 2]) {
    let offset = entry[CDF_LEN_MAX] as usize;
    let cdf_len = entry[CDF_LEN_MAX + 1] as usize;
    debug_assert!(cdf_len <= CDF_LEN_MAX);
    fc.rollback_large_entry(offset, cdf_len, &entry[..cdf_len]);
  }
  #[cold]
  #[inline(never)]
  fn rollback_interleaved_tail(
    &mut self, fc: &mut CDFContext, checkpoint: usize,
  ) {
    for item in self.interleaved[checkpoint..].iter().rev() {
      match item {
        InterleavedEntry::CoeffBase { idx, vals } => {
          fc.coeff_base_cdf.as_flattened_mut().as_flattened_mut()
            [*idx as usize] = *vals;
        }
        InterleavedEntry::CoeffBr { idx, vals } => {
          fc.coeff_br_cdf.as_flattened_mut().as_flattened_mut()
            [*idx as usize] = *vals;
        }
        InterleavedEntry::CoeffEob { idx, vals } => {
          fc.coeff_base_eob_cdf.as_flattened_mut().as_flattened_mut()
            [*idx as usize] = *vals;
        }
        InterleavedEntry::Generic { offset, len, vals } => {
          let offset = *offset as usize;
          let len = *len as usize;
          if len <= CDF_LEN_SMALL {
            fc.rollback_small_other(
              offset,
              len,
              [vals[0], vals[1], vals[2], vals[3]],
            );
          } else {
            fc.rollback_large_entry(offset, len, &vals[..len]);
          }
        }
      }
    }
    self.interleaved.truncate(checkpoint);
  }
  #[inline(always)]
  pub fn rollback(
    &mut self, fc: &mut CDFContext, checkpoint: &CDFContextCheckpoint,
  ) {
    if self.interleaved.len() > checkpoint.interleaved {
      self.rollback_interleaved_tail(fc, checkpoint.interleaved);
    }

    if self.coeff_base.len() > checkpoint.coeff_base {
      let base_flat = fc.coeff_base_cdf.as_flattened_mut().as_flattened_mut();
      for &(idx, vals) in self.coeff_base[checkpoint.coeff_base..].iter().rev()
      {
        base_flat[idx as usize] = vals;
      }
      self.coeff_base.truncate(checkpoint.coeff_base);
    }
    if self.coeff_br.len() > checkpoint.coeff_br {
      let br_flat = fc.coeff_br_cdf.as_flattened_mut().as_flattened_mut();
      for &(idx, vals) in self.coeff_br[checkpoint.coeff_br..].iter().rev() {
        br_flat[idx as usize] = vals;
      }
      self.coeff_br.truncate(checkpoint.coeff_br);
    }
    if self.coeff_eob.len() > checkpoint.coeff_eob {
      let eob_flat =
        fc.coeff_base_eob_cdf.as_flattened_mut().as_flattened_mut();
      for &(idx, vals) in self.coeff_eob[checkpoint.coeff_eob..].iter().rev() {
        eob_flat[idx as usize] = vals;
      }
      self.coeff_eob.truncate(checkpoint.coeff_eob);
    }

    let mut i_small = self.small.data.len();
    let mut i_large = self.large.data.len();
    while i_small > checkpoint.small && i_large > checkpoint.large {
      if self.small.seq[i_small - 1] >= self.large.seq[i_large - 1] {
        i_small -= 1;
        Self::rollback_small_one(fc, &self.small.data[i_small]);
      } else {
        i_large -= 1;
        Self::rollback_large_one(fc, &self.large.data[i_large]);
      }
    }
    for entry in self.small.data[checkpoint.small..i_small].iter().rev() {
      Self::rollback_small_one(fc, entry);
    }
    for entry in self.large.data[checkpoint.large..i_large].iter().rev() {
      Self::rollback_large_one(fc, entry);
    }
    self.small.truncate(checkpoint.small);
    self.large.truncate(checkpoint.large);
    self.seq = checkpoint.seq;
  }
  pub fn clear(&mut self) {
    self.seq = 0;
    self.coeff_base.clear();
    self.coeff_br.clear();
    self.coeff_eob.clear();
    self.small.clear();
    self.large.clear();
    self.interleaved.clear();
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

    let uv_default = fc.palette_uv_color_index_cdf[0][0];
    let y_default = fc.palette_y_color_index_cdf[6][4];

    // 1. Adapt the UV n=2 row (small partition) FIRST...
    {
      let uv_row: *const [u16; 2] =
        fc.palette_uv_color_index_cdf[0][0].first_chunk::<2>().unwrap();
      let off = fc.offset(uv_row);
      let cdf = log.push(&mut fc, off);
      cdf[0] = cdf[0].wrapping_add(1000);
      cdf[1] += 1;
    }
    let uv_dirty = fc.palette_uv_color_index_cdf[0][0];

    // 2. ...then update the LAST luma color-index row (8 wide -> large
    // partition), whose old fixed-width snapshot would capture the dirty
    // UV words above.
    {
      let y_row: *const [u16; 8] = &fc.palette_y_color_index_cdf[6][4];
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
      fc.palette_y_color_index_cdf[6][4],
      y_default,
      "luma color-index row must restore exactly"
    );
    std::assert_eq!(
      fc.palette_uv_color_index_cdf[0][0],
      uv_default,
      "UV color-index row must restore exactly (no cross-field overspill)"
    );
    std::assert_ne!(
      uv_dirty,
      uv_default,
      "sanity: the UV row was actually modified mid-log"
    );
  }

  #[test]
  fn cdf_resolve_covers_all_fields() {
    let mut fc = Box::new(CDFContext::new(50));
    let mut log = CDFContextLog::default();
    let cp = log.checkpoint();

    macro_rules! check_cdf {
      ($arr:expr) => {{
        let off = fc.offset(&$arr);
        let orig = $arr;
        {
          let pushed = log.push(&mut fc, off);
          pushed[0] = pushed[0].wrapping_add(123);
        }
        std::assert_ne!($arr, orig);
        log.rollback(&mut fc, &cp);
        std::assert_eq!($arr, orig);
      }};
    }

    check_cdf!(fc.comp_bwd_ref_cdf[0][0]);
    check_cdf!(fc.comp_mode_cdf[0]);
    check_cdf!(fc.comp_ref_cdf[0][0]);
    check_cdf!(fc.comp_ref_type_cdf[0]);
    check_cdf!(fc.dc_sign_cdf[0][0]);
    check_cdf!(fc.drl_cdfs[0]);
    check_cdf!(fc.eob_extra_cdf[0][0][0]);
    check_cdf!(fc.filter_intra_cdfs[0]);
    check_cdf!(fc.filter_intra_mode_cdf);
    check_cdf!(fc.intra_inter_cdfs[0]);
    check_cdf!(fc.intrabc_cdf);
    check_cdf!(fc.lrf_sgrproj_cdf);
    check_cdf!(fc.lrf_wiener_cdf);
    check_cdf!(fc.newmv_cdf[0]);
    check_cdf!(fc.palette_uv_mode_cdfs[0]);
    check_cdf!(fc.palette_y_mode_cdfs[0][0]);
    check_cdf!(fc.refmv_cdf[0]);
    check_cdf!(fc.single_ref_cdfs[0][0]);
    check_cdf!(fc.skip_cdfs[0]);
    check_cdf!(fc.txb_skip_cdf[0][0]);
    check_cdf!(fc.txfm_partition_cdf[0]);
    check_cdf!(fc.zeromv_cdf[0]);
    check_cdf!(fc.tx_size_8x8_cdf[0]);
    check_cdf!(fc.inter_tx_3_cdf[0]);
    check_cdf!(fc.coeff_base_eob_cdf[0][0][0]);
    check_cdf!(fc.lrf_switchable_cdf);
    check_cdf!(fc.tx_size_cdf[0][0]);
    check_cdf!(fc.coeff_base_cdf[0][0][0]);
    check_cdf!(fc.coeff_br_cdf[0][0][0]);
    check_cdf!(fc.deblock_delta_cdf);
    check_cdf!(fc.deblock_delta_multi_cdf[0]);
    check_cdf!(fc.delta_q_cdf);
    check_cdf!(fc.partition_w8_cdf[0]);
    check_cdf!(fc.eob_flag_cdf16[0][0]);
    check_cdf!(fc.intra_tx_2_cdf[0][0]);
    check_cdf!(fc.eob_flag_cdf32[0][0]);
    check_cdf!(fc.angle_delta_cdf[0]);
    check_cdf!(fc.eob_flag_cdf64[0][0]);
    check_cdf!(fc.intra_tx_1_cdf[0][0]);
    check_cdf!(fc.palette_y_size_cdf[0]);
    check_cdf!(fc.palette_uv_size_cdf[0]);
    check_cdf!(fc.palette_y_color_index_cdf[6][4]);
    check_cdf!(fc.palette_uv_color_index_cdf[6][4]);
    check_cdf!(fc.cfl_sign_cdf);
    check_cdf!(fc.compound_mode_cdf[0]);
    check_cdf!(fc.eob_flag_cdf128[0][0]);
    check_cdf!(fc.spatial_segmentation_cdfs[0]);
    check_cdf!(fc.partition_w128_cdf[0]);
    check_cdf!(fc.eob_flag_cdf256[0][0]);
    check_cdf!(fc.eob_flag_cdf512[0][0]);
    check_cdf!(fc.partition_cdf[0]);
    check_cdf!(fc.eob_flag_cdf1024[0][0]);
    check_cdf!(fc.inter_tx_2_cdf[0]);
    check_cdf!(fc.kf_y_cdf[0][0]);
    check_cdf!(fc.y_mode_cdf[0]);
    check_cdf!(fc.uv_mode_cdf[0]);
    check_cdf!(fc.uv_mode_cfl_cdf[0]);
    check_cdf!(fc.cfl_alpha_cdf[0]);
    check_cdf!(fc.inter_tx_1_cdf[0]);
    check_cdf!(fc.nmv_context.joints_cdf);
    for i in 0..2 {
      check_cdf!(fc.nmv_context.comps[i].sign_cdf);
      check_cdf!(fc.nmv_context.comps[i].class0_hp_cdf);
      check_cdf!(fc.nmv_context.comps[i].hp_cdf);
      check_cdf!(fc.nmv_context.comps[i].class0_cdf);
      check_cdf!(fc.nmv_context.comps[i].bits_cdf[0]);
      check_cdf!(fc.nmv_context.comps[i].class0_fp_cdf[0]);
      check_cdf!(fc.nmv_context.comps[i].fp_cdf);
      check_cdf!(fc.nmv_context.comps[i].classes_cdf);
    }
  }

  #[test]
  fn cdf_log_rollback_partial_coeff_base_preserves_trailing_words() {
    let mut fc = Box::new(CDFContext::new(50));
    let mut log = CDFContextLog::default();
    let cp = log.checkpoint();

    fc.coeff_base_cdf[0][0][0] = [111, 222, 333, 444];
    {
      let partial: *const [u16; 2] =
        fc.coeff_base_cdf[0][0][0].first_chunk::<2>().unwrap();
      let off = fc.offset(partial);
      let cdf = log.push(&mut fc, off);
      cdf[0] = 999;
      cdf[1] = 888;
    }
    // Modify the trailing two words outside the 2-word snapshot after pushing.
    fc.coeff_base_cdf[0][0][0][2] = 555;
    fc.coeff_base_cdf[0][0][0][3] = 666;

    log.rollback(&mut fc, &cp);
    std::assert_eq!(
      fc.coeff_base_cdf[0][0][0],
      [111, 222, 555, 666],
      "2-word rollback must restore only the saved prefix and preserve trailing words"
    );
  }

  #[test]
  fn cdf_log_rollback_unaligned_coeff_base_slice() {
    let mut fc = Box::new(CDFContext::new(50));
    let mut log = CDFContextLog::default();
    let cp = log.checkpoint();

    fc.coeff_base_cdf[0][0][0] = [10, 11, 12, 13];
    fc.coeff_base_cdf[0][0][1] = [14, 15, 16, 17];
    {
      let unaligned: &[u16; 4] =
        fc.coeff_base_cdf[0][0].as_flattened()[1..5].try_into().unwrap();
      let off = fc.offset(unaligned);
      let cdf = log.push(&mut fc, off);
      *cdf = [90, 91, 92, 93];
    }
    std::assert_eq!(fc.coeff_base_cdf[0][0][0], [10, 90, 91, 92]);
    std::assert_eq!(fc.coeff_base_cdf[0][0][1], [93, 15, 16, 17]);

    log.rollback(&mut fc, &cp);
    std::assert_eq!(fc.coeff_base_cdf[0][0][0], [10, 11, 12, 13]);
    std::assert_eq!(fc.coeff_base_cdf[0][0][1], [14, 15, 16, 17]);
  }

  #[test]
  fn cdf_log_rollback_interleaved_coeff_and_generic_lifo() {
    let mut fc = Box::new(CDFContext::new(50));
    let mut log = CDFContextLog::default();
    let cp = log.checkpoint();

    fc.coeff_base_cdf[0][0][0] = [10, 20, 30, 40];
    // 1. Specialized push_coeff_base saves [10, 20, 30, 40], mutates to [11, 21, 31, 41].
    {
      let (cdf, idx) = fc.coeff_base_mut_idx(0, 0, 0);
      log.push_coeff_base(idx, cdf);
      *cdf = [11, 21, 31, 41];
    }
    // 2. Generic push() on same row saves [11, 21, 31, 41], mutates to [99, 98, 97, 96].
    {
      let off = fc.offset(&fc.coeff_base_cdf[0][0][0]);
      let cdf = log.push(&mut fc, off);
      *cdf = [99, 98, 97, 96];
    }

    // Rollback must replay step 2 ([11,21,31,41]) BEFORE step 1 ([10,20,30,40]).
    log.rollback(&mut fc, &cp);
    std::assert_eq!(fc.coeff_base_cdf[0][0][0], [10, 20, 30, 40]);

    // Case B: push_coeff_base -> 2-word partial push -> push_coeff_base -> rollback.
    let cp2 = log.checkpoint();
    fc.coeff_base_cdf[0][0][0] = [10, 20, 30, 40];
    {
      let (cdf, idx) = fc.coeff_base_mut_idx(0, 0, 0);
      log.push_coeff_base(idx, cdf);
      *cdf = [11, 21, 31, 41];
    }
    {
      let partial: *const [u16; 2] =
        fc.coeff_base_cdf[0][0][0].first_chunk::<2>().unwrap();
      let off = fc.offset(partial);
      let cdf = log.push(&mut fc, off);
      *cdf = [77, 88];
    }
    {
      let (cdf, idx) = fc.coeff_base_mut_idx(0, 0, 0);
      log.push_coeff_base(idx, cdf);
      *cdf = [99, 98, 97, 96];
    }
    log.rollback(&mut fc, &cp2);
    std::assert_eq!(fc.coeff_base_cdf[0][0][0], [10, 20, 30, 40]);

    // Case C: interleaved small + large on overlapping non-coeff words -> rollback.
    let cp3 = log.checkpoint();
    let orig_part = fc.partition_cdf[0];
    {
      let sub: *const [u16; 2] =
        fc.partition_cdf[0].first_chunk::<2>().unwrap();
      let off = fc.offset(sub);
      let cdf = log.push(&mut fc, off);
      *cdf = [1, 2];
    }
    {
      let off = fc.offset(&fc.partition_cdf[0]);
      let cdf = log.push(&mut fc, off);
      cdf[0] = 3;
      cdf[1] = 4;
      cdf[9] = 5;
    }
    {
      let sub: *const [u16; 2] =
        fc.partition_cdf[0].first_chunk::<2>().unwrap();
      let off = fc.offset(sub);
      let cdf = log.push(&mut fc, off);
      *cdf = [6, 7];
    }
    log.rollback(&mut fc, &cp3);
    std::assert_eq!(fc.partition_cdf[0], orig_part);
  }

  #[test]
  fn cdf_log_rollback_rewinds_seq_across_repeated_cycles() {
    let mut fc = Box::new(CDFContext::new(50));
    let mut log = CDFContextLog::default();
    let orig_part = fc.partition_cdf[0];
    let orig_skip = fc.skip_cdfs[0];

    let outer_cp = log.checkpoint();
    std::assert_eq!(outer_cp.seq, 0);
    {
      let off = fc.offset(&fc.skip_cdfs[0]);
      let cdf = log.push(&mut fc, off);
      *cdf = [10, 20];
    }
    let loop_cp = log.checkpoint();
    std::assert_eq!(log.seq, 1);

    for i in 0..5000u16 {
      {
        let off = fc.offset(&fc.partition_cdf[0]);
        let cdf = log.push(&mut fc, off);
        cdf[0] = i;
      }
      {
        let off = fc.offset(&fc.skip_cdfs[0]);
        let cdf = log.push(&mut fc, off);
        cdf[0] = i;
      }
      log.rollback(&mut fc, &loop_cp);
      std::assert_eq!(
        log.seq,
        loop_cp.seq,
        "rollback must rewind seq to avoid u32 wrap across cycles"
      );
    }

    log.rollback(&mut fc, &outer_cp);
    std::assert_eq!(log.seq, 0);
    std::assert_eq!(fc.partition_cdf[0], orig_part);
    std::assert_eq!(fc.skip_cdfs[0], orig_skip);
  }
}
