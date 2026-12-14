// Copyright (c) 2019-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use super::*;

use crate::context::*;
use crate::encoder::*;
use crate::frame::{Frame, Plane, PlaneConfig};
use crate::lrf::{RestorationPlaneConfig, RestorationUnit};
use crate::me::{FrameMEStats, MEStats, RefMEStats};
use crate::partition::REF_FRAMES;
use crate::util::*;

use rayon::iter::*;
use std::iter::FusedIterator;
use std::mem::size_of;
use std::sync::{Arc, Mutex, PoisonError};
use v_frame::plane::PlaneData;

pub const MAX_TILE_WIDTH: usize = 4096;
pub const MAX_TILE_AREA: usize = 4096 * 2304;
pub const MAX_TILE_COLS: usize = 64;
pub const MAX_TILE_ROWS: usize = 64;
pub const MAX_TILE_RATE: f64 = 4096f64 * 2176f64 * 60f64 * 1.1;

/// Controls which frame buffers are split/copied into per-tile contexts.
#[derive(Clone, Copy)]
pub(crate) struct TileAccess {
  pub rec: bool,
  pub blocks: bool,
  pub restoration: bool,
  pub me_stats: [bool; REF_FRAMES],
}

impl TileAccess {
  pub const ALL: Self = Self {
    rec: true,
    blocks: true,
    restoration: true,
    me_stats: [true; REF_FRAMES],
  };
}

/// Tiling information
///
/// This stores everything necessary to split a frame into tiles, and write
/// headers fields into the bitstream.
///
/// The methods `tile_iter_mut()`, `par_map_tiles_mut()`, and `for_each_tile_mut()`
/// provide tiled views of `FrameState` and `FrameBlocks`.
#[derive(Debug, Clone, Copy)]
pub struct TilingInfo {
  pub frame_width: usize,
  pub frame_height: usize,
  pub tile_width_sb: usize,
  pub tile_height_sb: usize,
  pub cols: usize, // number of columns of tiles within the whole frame
  pub rows: usize, // number of rows of tiles within the whole frame
  pub tile_cols_log2: usize,
  pub tile_rows_log2: usize,
  pub min_tile_cols_log2: usize,
  pub max_tile_cols_log2: usize,
  pub min_tile_rows_log2: usize,
  pub max_tile_rows_log2: usize,
  pub sb_size_log2: usize,
  pub min_tiles_log2: usize,
}

impl TilingInfo {
  /// # Panics
  ///
  /// Panics if the resulting tile sizes would be too large.
  pub fn from_target_tiles(
    sb_size_log2: usize, frame_width: usize, frame_height: usize,
    frame_rate: f64, tile_cols_log2: usize, tile_rows_log2: usize,
    is_422_p: bool,
  ) -> Self {
    // <https://aomediacodec.github.io/av1-spec/#tile-info-syntax>

    // Frame::new() aligns to the next multiple of 8
    let frame_width = frame_width.align_power_of_two(3);
    let frame_height = frame_height.align_power_of_two(3);
    let frame_width_sb =
      frame_width.align_power_of_two_and_shift(sb_size_log2);
    let frame_height_sb =
      frame_height.align_power_of_two_and_shift(sb_size_log2);
    let sb_cols = frame_width.align_power_of_two_and_shift(sb_size_log2);
    let sb_rows = frame_height.align_power_of_two_and_shift(sb_size_log2);

    // these are bitstream-defined values and must not be changed
    let max_tile_width_sb = MAX_TILE_WIDTH >> sb_size_log2;
    let max_tile_area_sb = MAX_TILE_AREA >> (2 * sb_size_log2);
    let min_tile_cols_log2 =
      Self::tile_log2(max_tile_width_sb, sb_cols).unwrap();
    let max_tile_cols_log2 =
      Self::tile_log2(1, sb_cols.min(MAX_TILE_COLS)).unwrap();
    let max_tile_rows_log2 =
      Self::tile_log2(1, sb_rows.min(MAX_TILE_ROWS)).unwrap();
    let min_tiles_log2 = min_tile_cols_log2
      .max(Self::tile_log2(max_tile_area_sb, sb_cols * sb_rows).unwrap());

    // Implements restriction in Annex A of the spec.
    // Unlike the other restrictions, this one does not change
    // the header coding of the tile rows/cols.
    let min_tiles_ratelimit_log2 = min_tiles_log2.max(
      ((frame_width * frame_height) as f64 * frame_rate / MAX_TILE_RATE)
        .ceil()
        .log2()
        .ceil() as usize,
    );

    let tile_cols_log2 =
      tile_cols_log2.clamp(min_tile_cols_log2, max_tile_cols_log2);
    let tile_width_sb_pre =
      sb_cols.align_power_of_two_and_shift(tile_cols_log2);

    // If this is 4:2:2, our UV horizontal is subsampled but not our
    // vertical.  Loop Restoration Units must be square, so they
    // will always have an even number of horizontal superblocks. For
    // tiles and LRUs to align, tile_width_sb must be even in 4:2:2
    // video.

    // This is only relevant when doing loop restoration RDO inline
    // with block/superblock encoding, that is, where tiles are
    // relevant.  If (when) we introduce optionally delaying loop-filter
    // encode to after the partitioning loop, we won't need to make
    // any 4:2:2 adjustment.

    let tile_width_sb = if is_422_p {
      (tile_width_sb_pre + 1) >> 1 << 1
    } else {
      tile_width_sb_pre
    };

    let cols = frame_width_sb.div_ceil(tile_width_sb);

    // Adjust tile_cols_log2 in case of rounding tile_width_sb to even.
    let tile_cols_log2 = Self::tile_log2(1, cols).unwrap();
    assert!(tile_cols_log2 >= min_tile_cols_log2);

    let min_tile_rows_log2 = min_tiles_log2.saturating_sub(tile_cols_log2);
    // The rate-limit-derived minimum can exceed `max_tile_rows_log2` for
    // pathological inputs (e.g. tiny frame + huge frame rate) — in that case
    // the spec's Annex A rate restriction is physically unsatisfiable given
    // the available sb_rows, so cap at the max to avoid a `clamp` panic on
    // `min > max`. For valid inputs this is a no-op.
    let min_tile_rows_ratelimit_log2 = min_tiles_ratelimit_log2
      .saturating_sub(tile_cols_log2)
      .min(max_tile_rows_log2);
    let tile_rows_log2 = tile_rows_log2
      .max(min_tile_rows_log2)
      .clamp(min_tile_rows_ratelimit_log2, max_tile_rows_log2);
    let tile_height_sb = sb_rows.align_power_of_two_and_shift(tile_rows_log2);

    let rows = frame_height_sb.div_ceil(tile_height_sb);

    Self {
      frame_width,
      frame_height,
      tile_width_sb,
      tile_height_sb,
      cols,
      rows,
      tile_cols_log2,
      tile_rows_log2,
      min_tile_cols_log2,
      max_tile_cols_log2,
      min_tile_rows_log2,
      max_tile_rows_log2,
      sb_size_log2,
      min_tiles_log2,
    }
  }

  /// Return the smallest value for `k` such that `blkSize << k` is greater than
  /// or equal to `target`.
  ///
  /// <https://aomediacodec.github.io/av1-spec/#tile-size-calculation-function>
  pub fn tile_log2(blk_size: usize, target: usize) -> Option<usize> {
    let mut k = 0;
    while (blk_size.checked_shl(k)?) < target {
      k += 1;
    }
    Some(k as usize)
  }

  #[inline(always)]
  pub const fn tile_count(&self) -> usize {
    self.cols * self.rows
  }

  /// Split frame-level structures into disjoint tiles and process them in
  /// parallel, collecting per-tile results.
  ///
  /// Uses zero-copy `split_at_mut` row bands when `self.cols == 1`, and
  /// per-tile scratch buffers with scatter-back when `self.cols > 1`.
  pub fn par_map_tiles_mut<T, I, R, F>(
    &self, fs: &mut FrameState<T>, fb: &mut FrameBlocks,
    items: impl ExactSizeIterator<Item = I>, f: F,
  ) -> Vec<R>
  where
    T: Pixel,
    I: Send,
    R: Send,
    F: Fn(TileContextMut<'_, T>, I) -> R + Sync,
  {
    self.par_map_tiles_with_access_mut(fs, fb, TileAccess::ALL, items, f)
  }

  /// Split only the requested `TileAccess` buffers into disjoint tiles and
  /// process them in parallel, collecting per-tile results.
  pub(crate) fn par_map_tiles_with_access_mut<T, I, R, F>(
    &self, fs: &mut FrameState<T>, fb: &mut FrameBlocks, access: TileAccess,
    items: impl ExactSizeIterator<Item = I>, f: F,
  ) -> Vec<R>
  where
    T: Pixel,
    I: Send,
    R: Send,
    F: Fn(TileContextMut<'_, T>, I) -> R + Sync,
  {
    assert_eq!(items.len(), self.tile_count());
    let mut frame_me_stats =
      fs.frame_me_stats.write().unwrap_or_else(PoisonError::into_inner);

    if self.cols == 1 {
      let input = &*fs.input;
      let input_hres = &*fs.input_hres;
      let input_qres = &*fs.input_qres;
      let deblock = &fs.deblock;
      let segmentation = &fs.segmentation;
      let sb_size_log2 = self.sb_size_log2;

      let rec_cfgs: [&PlaneConfig; MAX_PLANES];
      let mut rec_rems: [&mut [T]; MAX_PLANES];
      if access.rec {
        let rec = Arc::make_mut(&mut fs.rec);
        let [rec_p0, rec_p1, rec_p2] = &mut rec.planes;
        let (cfg0, rem0) = plane_data_from_origin_mut(rec_p0);
        let (cfg1, rem1) = plane_data_from_origin_mut(rec_p1);
        let (cfg2, rem2) = plane_data_from_origin_mut(rec_p2);
        rec_cfgs = [cfg0, cfg1, cfg2];
        rec_rems = [rem0, rem1, rem2];
      } else {
        rec_cfgs = [
          &fs.rec.planes[0].cfg,
          &fs.rec.planes[1].cfg,
          &fs.rec.planes[2].cfg,
        ];
        rec_rems = [&mut [], &mut [], &mut []];
      }

      let fb_cols = fb.cols;
      let fb_rows = fb.rows;
      let mut fb_rem =
        if access.blocks { fb.blocks_slice_mut() } else { &mut [] };

      let me_cols_frame: [usize; REF_FRAMES] =
        std::array::from_fn(|rf| frame_me_stats[rf].cols);
      let me_rows_frame: [usize; REF_FRAMES] =
        std::array::from_fn(|rf| frame_me_stats[rf].rows);
      let [m0, m1, m2, m3, m4, m5, m6, m7] = &mut *frame_me_stats;
      let mut me_rems: [&mut [MEStats]; REF_FRAMES] = [
        if access.me_stats[0] { m0.stats_slice_mut() } else { &mut [] },
        if access.me_stats[1] { m1.stats_slice_mut() } else { &mut [] },
        if access.me_stats[2] { m2.stats_slice_mut() } else { &mut [] },
        if access.me_stats[3] { m3.stats_slice_mut() } else { &mut [] },
        if access.me_stats[4] { m4.stats_slice_mut() } else { &mut [] },
        if access.me_stats[5] { m5.stats_slice_mut() } else { &mut [] },
        if access.me_stats[6] { m6.stats_slice_mut() } else { &mut [] },
        if access.me_stats[7] { m7.stats_slice_mut() } else { &mut [] },
      ];

      let [rst_p0, rst_p1, rst_p2] = &mut fs.restoration.planes;
      let rst_cfgs = [&rst_p0.cfg, &rst_p1.cfg, &rst_p2.cfg];
      let rst_frame_dims = [
        (rst_p0.units.cols, rst_p0.units.rows),
        (rst_p1.units.cols, rst_p1.units.rows),
        (rst_p2.units.cols, rst_p2.units.rows),
      ];
      let mut rst_rems: [&mut [RestorationUnit]; MAX_PLANES] =
        if access.restoration {
          [
            rst_p0.units.units_slice_mut(),
            rst_p1.units.units_slice_mut(),
            rst_p2.units.units_slice_mut(),
          ]
        } else {
          [&mut [], &mut [], &mut []]
        };

      let tile_width = self.tile_width_sb << sb_size_log2;
      let tile_height = self.tile_height_sb << sb_size_log2;
      let tile_height_mi =
        self.tile_height_sb << (sb_size_log2 - MI_SIZE_LOG2);

      let mut contexts: Vec<(TileContextMut<'_, T>, I)> =
        Vec::with_capacity(self.rows);
      for (tile_row, item) in items.enumerate() {
        let sbo = PlaneSuperBlockOffset(SuperBlockOffset {
          x: 0,
          y: tile_row * self.tile_height_sb,
        });
        let y = sbo.0.y << sb_size_log2;
        let width = tile_width.min(self.frame_width);
        let height = tile_height.min(self.frame_height - y);
        let sb_width = width.align_power_of_two_and_shift(sb_size_log2);
        let sb_height = height.align_power_of_two_and_shift(sb_size_log2);
        let sb_rounded_width = width.align_power_of_two(sb_size_log2);
        let sb_rounded_height = height.align_power_of_two(sb_size_log2);
        let luma_rect = TileRect {
          x: 0,
          y,
          width: sb_rounded_width,
          height: sb_rounded_height,
        };
        let is_last_row = tile_row + 1 == self.rows;

        let mut split_rec = |p: usize| -> PlaneRegionMut<'_, T> {
          let cfg = rec_cfgs[p];
          if !access.rec || cfg.width == 0 || cfg.height == 0 {
            return PlaneRegionMut::empty(cfg);
          }
          let plane_rect: Rect =
            luma_rect.decimated(cfg.xdec, cfg.ydec).into();
          let band = if is_last_row {
            std::mem::take(&mut rec_rems[p])
          } else {
            let (head, tail) = std::mem::take(&mut rec_rems[p])
              .split_at_mut(plane_rect.height * cfg.stride);
            rec_rems[p] = tail;
            head
          };
          PlaneRegionMut::from_tile_scratch(band, cfg, plane_rect)
        };
        let rec_tile =
          TileMut { planes: [split_rec(0), split_rec(1), split_rec(2)] };

        let mut split_rst = |p: usize| -> TileRestorationPlaneMut<'_> {
          if !access.restoration {
            return TileRestorationPlaneMut::from_plane_units(
              rst_cfgs[p],
              TileRestorationUnitsMut::from_slice(&mut [], 0, 0, 0, 0, 0),
            );
          }
          let (rs_cols, rs_rows) = rst_frame_dims[p];
          let (ux, uy, ucols, urows) = get_units_region_dims(
            rst_cfgs[p],
            rs_cols,
            rs_rows,
            sbo,
            sb_width,
            sb_height,
          );
          let units = if ucols == 0 || urows == 0 {
            TileRestorationUnitsMut::from_slice(&mut [], ux, uy, 0, 0, rs_cols)
          } else {
            let band = if is_last_row {
              std::mem::take(&mut rst_rems[p])
            } else {
              let (head, tail) =
                std::mem::take(&mut rst_rems[p]).split_at_mut(urows * rs_cols);
              rst_rems[p] = tail;
              head
            };
            TileRestorationUnitsMut::from_slice(
              band, ux, uy, ucols, urows, rs_cols,
            )
          };
          TileRestorationPlaneMut::from_plane_units(rst_cfgs[p], units)
        };
        let restoration = TileRestorationStateMut {
          planes: [split_rst(0), split_rst(1), split_rst(2)],
        };

        let me_cols = width >> MI_SIZE_LOG2;
        let me_rows = height >> MI_SIZE_LOG2;
        let me_y = sbo.0.y << (sb_size_log2 - MI_SIZE_LOG2);
        let me_stats = (0..REF_FRAMES)
          .map(|rf| {
            if !access.me_stats[rf] {
              return TileMEStatsMut::from_slice(&mut [], 0, 0, 0, 0, 0);
            }
            let stride = me_cols_frame[rf];
            let rows_avail = me_rows_frame[rf].saturating_sub(me_y);
            let rows = me_rows.min(rows_avail);
            let band = if is_last_row {
              std::mem::take(&mut me_rems[rf])
            } else {
              let (head, tail) =
                std::mem::take(&mut me_rems[rf]).split_at_mut(rows * stride);
              me_rems[rf] = tail;
              head
            };
            TileMEStatsMut::from_slice(
              band,
              0,
              me_y,
              me_cols.min(stride),
              rows,
              stride,
            )
          })
          .collect();

        let ts = TileStateMut::from_parts(
          input,
          input_hres,
          input_qres,
          deblock,
          segmentation,
          sbo,
          sb_size_log2,
          width,
          height,
          rec_tile,
          restoration,
          me_stats,
        );

        let tb = if access.blocks {
          let tb_y = tile_row * tile_height_mi;
          let tb_rows = tile_height_mi.min(fb_rows - tb_y);
          let tb_slice = if is_last_row {
            std::mem::take(&mut fb_rem)
          } else {
            let (head, tail) =
              std::mem::take(&mut fb_rem).split_at_mut(tb_rows * fb_cols);
            fb_rem = tail;
            head
          };
          TileBlocksMut::from_slice(
            tb_slice, 0, tb_y, fb_cols, tb_rows, fb_cols, fb_cols, fb_rows,
          )
        } else {
          TileBlocksMut::from_slice(&mut [], 0, 0, 0, 0, 0, 0, 0)
        };

        contexts.push((TileContextMut { ts, tb }, item));
      }

      return contexts
        .into_par_iter()
        .map(|(ctx, item)| f(ctx, item))
        .collect();
    }

    // Multi-column tiles (`self.cols > 1`): build disjoint per-tile scratch
    // buffers for requested `TileAccess` fields, execute in parallel, and
    // scatter results back into frame state.
    let tile_width = self.tile_width_sb << self.sb_size_log2;
    let tile_height = self.tile_height_sb << self.sb_size_log2;
    let tile_width_mi =
      self.tile_width_sb << (self.sb_size_log2 - MI_SIZE_LOG2);
    let tile_height_mi =
      self.tile_height_sb << (self.sb_size_log2 - MI_SIZE_LOG2);

    let mut scratches: Vec<(TileScratch<T>, I)> =
      Vec::with_capacity(self.tile_count());
    for (tile_idx, item) in items.enumerate() {
      let tile_col = tile_idx % self.cols;
      let tile_row = tile_idx / self.cols;
      let sbo = PlaneSuperBlockOffset(SuperBlockOffset {
        x: tile_col * self.tile_width_sb,
        y: tile_row * self.tile_height_sb,
      });
      let x = sbo.0.x << self.sb_size_log2;
      let y = sbo.0.y << self.sb_size_log2;
      let width = tile_width.min(self.frame_width - x);
      let height = tile_height.min(self.frame_height - y);
      let sb_width = width.align_power_of_two_and_shift(self.sb_size_log2);
      let sb_height = height.align_power_of_two_and_shift(self.sb_size_log2);
      let sb_rounded_width = width.align_power_of_two(self.sb_size_log2);
      let sb_rounded_height = height.align_power_of_two(self.sb_size_log2);
      let luma_rect =
        TileRect { x, y, width: sb_rounded_width, height: sb_rounded_height };

      let rec_cfgs: [PlaneConfig; MAX_PLANES] = std::array::from_fn(|p| {
        let fcfg = &fs.rec.planes[p].cfg;
        let prect = luma_rect.decimated(fcfg.xdec, fcfg.ydec);
        let non_empty = access.rec
          && fcfg.width != 0
          && fcfg.height != 0
          && prect.width != 0
          && prect.height != 0;
        // Align each row stride to 64 bytes (matching `PlaneConfig::new`)
        // so AVX2/AVX-512 aligned stores never fault on 8/10-bit tiles.
        let scratch_stride = if non_empty {
          prect.width.align_power_of_two(7 - size_of::<T>())
        } else {
          0
        };
        PlaneConfig {
          stride: scratch_stride,
          alloc_height: if non_empty { prect.height } else { 0 },
          width: fcfg.width,
          height: fcfg.height,
          xdec: fcfg.xdec,
          ydec: fcfg.ydec,
          xpad: 0,
          ypad: 0,
          xorigin: 0,
          yorigin: 0,
        }
      });
      let rec_rects: [Rect; MAX_PLANES] = std::array::from_fn(|p| {
        let fcfg = &fs.rec.planes[p].cfg;
        luma_rect.decimated(fcfg.xdec, fcfg.ydec).into()
      });
      let rec_planes: [PlaneData<T>; MAX_PLANES] = std::array::from_fn(|p| {
        let fp = &fs.rec.planes[p];
        let r = rec_rects[p];
        let scratch_stride = rec_cfgs[p].stride;
        if scratch_stride == 0 {
          PlaneData::new(0)
        } else {
          let mut buf = PlaneData::new(scratch_stride * r.height);
          let rx = (fp.cfg.xorigin as isize + r.x) as usize;
          let ry = (fp.cfg.yorigin as isize + r.y) as usize;
          for row in 0..r.height {
            let src_start = (ry + row) * fp.cfg.stride + rx;
            let dst_start = row * scratch_stride;
            buf[dst_start..dst_start + r.width]
              .copy_from_slice(&fp.data[src_start..src_start + r.width]);
          }
          buf
        }
      });

      let (tb_x, tb_y, tb_cols, tb_rows, tb_blocks) = if access.blocks {
        let tb_x = tile_col * tile_width_mi;
        let tb_y = tile_row * tile_height_mi;
        let tb_cols = tile_width_mi.min(fb.cols - tb_x);
        let tb_rows = tile_height_mi.min(fb.rows - tb_y);
        let mut buf = Vec::with_capacity(tb_cols * tb_rows);
        for r in 0..tb_rows {
          buf.extend_from_slice(&fb[tb_y + r][tb_x..tb_x + tb_cols]);
        }
        (tb_x, tb_y, tb_cols, tb_rows, buf)
      } else {
        (0, 0, 0, 0, Vec::new())
      };

      let me_x = sbo.0.x << (self.sb_size_log2 - MI_SIZE_LOG2);
      let me_y = sbo.0.y << (self.sb_size_log2 - MI_SIZE_LOG2);
      let me_cols = width >> MI_SIZE_LOG2;
      let me_rows = height >> MI_SIZE_LOG2;
      let me_stats: [Vec<MEStats>; REF_FRAMES] = std::array::from_fn(|rf| {
        if !access.me_stats[rf] {
          return Vec::new();
        }
        let fmvs = &frame_me_stats[rf];
        let mut buf = Vec::with_capacity(me_cols * me_rows);
        for r in 0..me_rows {
          buf.extend_from_slice(&fmvs[me_y + r][me_x..me_x + me_cols]);
        }
        buf
      });

      let rst_rects: [(usize, usize, usize, usize); MAX_PLANES] =
        std::array::from_fn(|p| {
          if !access.restoration {
            return (0, 0, 0, 0);
          }
          let rp = &fs.restoration.planes[p];
          get_units_region_dims(
            &rp.cfg,
            rp.units.cols,
            rp.units.rows,
            sbo,
            sb_width,
            sb_height,
          )
        });
      let rst_units: [Vec<RestorationUnit>; MAX_PLANES] =
        std::array::from_fn(|p| {
          if !access.restoration {
            return Vec::new();
          }
          let (ux, uy, ucols, urows) = rst_rects[p];
          let units = &fs.restoration.planes[p].units;
          let mut buf = Vec::with_capacity(ucols * urows);
          for r in 0..urows {
            buf.extend_from_slice(&units[uy + r][ux..ux + ucols]);
          }
          buf
        });

      scratches.push((
        TileScratch {
          sbo,
          width,
          height,
          rec_cfgs,
          rec_rects,
          rec_planes,
          tb_x,
          tb_y,
          tb_cols,
          tb_rows,
          tb_blocks,
          me_x,
          me_y,
          me_cols,
          me_rows,
          me_stats,
          rst_rects,
          rst_units,
        },
        item,
      ));
    }

    let input = &*fs.input;
    let input_hres = &*fs.input_hres;
    let input_qres = &*fs.input_qres;
    let deblock = &fs.deblock;
    let segmentation = &fs.segmentation;
    let rst_cfgs = [
      &fs.restoration.planes[0].cfg,
      &fs.restoration.planes[1].cfg,
      &fs.restoration.planes[2].cfg,
    ];
    let sb_size_log2 = self.sb_size_log2;
    let fb_cols = fb.cols;
    let fb_rows = fb.rows;

    let done: Vec<(R, TileScratch<T>)> = scratches
      .into_par_iter()
      .map(|(mut scratch, item)| {
        let res = {
          let [rp0, rp1, rp2] = &mut scratch.rec_planes;
          let rec_tile = if access.rec {
            TileMut {
              planes: [
                PlaneRegionMut::from_tile_scratch(
                  rp0,
                  &scratch.rec_cfgs[0],
                  scratch.rec_rects[0],
                ),
                PlaneRegionMut::from_tile_scratch(
                  rp1,
                  &scratch.rec_cfgs[1],
                  scratch.rec_rects[1],
                ),
                PlaneRegionMut::from_tile_scratch(
                  rp2,
                  &scratch.rec_cfgs[2],
                  scratch.rec_rects[2],
                ),
              ],
            }
          } else {
            TileMut {
              planes: [
                PlaneRegionMut::empty(&scratch.rec_cfgs[0]),
                PlaneRegionMut::empty(&scratch.rec_cfgs[1]),
                PlaneRegionMut::empty(&scratch.rec_cfgs[2]),
              ],
            }
          };

          let [ru0, ru1, ru2] = &mut scratch.rst_units;
          let (ux0, uy0, uc0, ur0) = scratch.rst_rects[0];
          let (ux1, uy1, uc1, ur1) = scratch.rst_rects[1];
          let (ux2, uy2, uc2, ur2) = scratch.rst_rects[2];
          let restoration = TileRestorationStateMut {
            planes: [
              TileRestorationPlaneMut::from_plane_units(
                rst_cfgs[0],
                TileRestorationUnitsMut::from_slice(
                  ru0, ux0, uy0, uc0, ur0, uc0,
                ),
              ),
              TileRestorationPlaneMut::from_plane_units(
                rst_cfgs[1],
                TileRestorationUnitsMut::from_slice(
                  ru1, ux1, uy1, uc1, ur1, uc1,
                ),
              ),
              TileRestorationPlaneMut::from_plane_units(
                rst_cfgs[2],
                TileRestorationUnitsMut::from_slice(
                  ru2, ux2, uy2, uc2, ur2, uc2,
                ),
              ),
            ],
          };

          let me_stats = scratch
            .me_stats
            .iter_mut()
            .enumerate()
            .map(|(rf, buf)| {
              if !access.me_stats[rf] {
                TileMEStatsMut::from_slice(&mut [], 0, 0, 0, 0, 0)
              } else {
                TileMEStatsMut::from_slice(
                  buf,
                  scratch.me_x,
                  scratch.me_y,
                  scratch.me_cols,
                  scratch.me_rows,
                  scratch.me_cols,
                )
              }
            })
            .collect();

          let ts = TileStateMut::from_parts(
            input,
            input_hres,
            input_qres,
            deblock,
            segmentation,
            scratch.sbo,
            sb_size_log2,
            scratch.width,
            scratch.height,
            rec_tile,
            restoration,
            me_stats,
          );
          let tb = if access.blocks {
            TileBlocksMut::from_slice(
              &mut scratch.tb_blocks,
              scratch.tb_x,
              scratch.tb_y,
              scratch.tb_cols,
              scratch.tb_rows,
              scratch.tb_cols,
              fb_cols,
              fb_rows,
            )
          } else {
            TileBlocksMut::from_slice(&mut [], 0, 0, 0, 0, 0, 0, 0)
          };
          f(TileContextMut { ts, tb }, item)
        };
        (res, scratch)
      })
      .collect();

    let mut rec_mut =
      if access.rec { Some(Arc::make_mut(&mut fs.rec)) } else { None };
    let mut results = Vec::with_capacity(done.len());
    for (res, scratch) in done {
      if let Some(rec) = rec_mut.as_deref_mut() {
        for p in 0..MAX_PLANES {
          let fp = &mut rec.planes[p];
          let r = scratch.rec_rects[p];
          let scratch_stride = scratch.rec_cfgs[p].stride;
          if scratch_stride != 0 {
            let rx = (fp.cfg.xorigin as isize + r.x) as usize;
            let ry = (fp.cfg.yorigin as isize + r.y) as usize;
            for row in 0..r.height {
              let dst_start = (ry + row) * fp.cfg.stride + rx;
              let src_start = row * scratch_stride;
              fp.data[dst_start..dst_start + r.width].copy_from_slice(
                &scratch.rec_planes[p][src_start..src_start + r.width],
              );
            }
          }
        }
      }

      if access.blocks {
        for r in 0..scratch.tb_rows {
          let src_start = r * scratch.tb_cols;
          fb[scratch.tb_y + r][scratch.tb_x..scratch.tb_x + scratch.tb_cols]
            .copy_from_slice(
              &scratch.tb_blocks[src_start..src_start + scratch.tb_cols],
            );
        }
      }

      for rf in 0..REF_FRAMES {
        if !access.me_stats[rf] {
          continue;
        }
        let fmvs = &mut frame_me_stats[rf];
        for r in 0..scratch.me_rows {
          let src_start = r * scratch.me_cols;
          fmvs[scratch.me_y + r][scratch.me_x..scratch.me_x + scratch.me_cols]
            .copy_from_slice(
              &scratch.me_stats[rf][src_start..src_start + scratch.me_cols],
            );
        }
      }

      if access.restoration {
        for p in 0..MAX_PLANES {
          let (ux, uy, ucols, urows) = scratch.rst_rects[p];
          let units = &mut fs.restoration.planes[p].units;
          for r in 0..urows {
            let src_start = r * ucols;
            units[uy + r][ux..ux + ucols].copy_from_slice(
              &scratch.rst_units[p][src_start..src_start + ucols],
            );
          }
        }
      }

      results.push(res);
    }
    results
  }

  /// Split frame-level structures into disjoint tiles and run `f` on each in parallel.
  pub fn for_each_tile_mut<T, F>(
    &self, fs: &mut FrameState<T>, fb: &mut FrameBlocks, f: F,
  ) where
    T: Pixel,
    F: Fn(TileContextMut<'_, T>) + Sync,
  {
    self.par_map_tiles_mut(
      fs,
      fb,
      std::iter::repeat_n((), self.tile_count()),
      |ctx, ()| f(ctx),
    );
  }

  /// Run a motion-estimation pass over tiles without copying untouched
  /// reconstruction, block, restoration, or inactive motion-stat buffers.
  pub(crate) fn for_each_motion_tile_mut<T, F>(
    &self, fs: &mut FrameState<T>, active_refs: [bool; REF_FRAMES], f: F,
  ) where
    T: Pixel,
    F: Fn(&mut TileStateMut<'_, T>) + Sync,
  {
    let mut empty_fb = FrameBlocks::new(0, 0);
    let access = TileAccess {
      rec: false,
      blocks: false,
      restoration: false,
      me_stats: active_refs,
    };
    self.par_map_tiles_with_access_mut(
      fs,
      &mut empty_fb,
      access,
      std::iter::repeat_n((), self.tile_count()),
      |mut ctx, ()| f(&mut ctx.ts),
    );
  }

  /// Split frame-level structures into disjoint mutable tiles sequentially.
  ///
  /// Uses zero-copy `split_at_mut` row bands when `self.cols == 1` and
  /// `fs.frame_me_stats` has a unique `Arc` owner, and per-tile scratch buffers
  /// with scatter-on-drop otherwise (so multi-column tilings and shared
  /// `frame_me_stats` both work safely without panicking).
  pub fn tile_iter_mut<'a, T: Pixel>(
    &self, fs: &'a mut FrameState<T>, fb: &'a mut FrameBlocks,
  ) -> TileContextIterMut<'a, T> {
    if self.cols == 1 && Arc::get_mut(&mut fs.frame_me_stats).is_some() {
      let rec = Arc::make_mut(&mut fs.rec);
      let [rec_p0, rec_p1, rec_p2] = &mut rec.planes;
      let (cfg0, rem0) = plane_data_from_origin_mut(rec_p0);
      let (cfg1, rem1) = plane_data_from_origin_mut(rec_p1);
      let (cfg2, rem2) = plane_data_from_origin_mut(rec_p2);

      let frame_me_stats = Arc::get_mut(&mut fs.frame_me_stats)
        .expect("checked unique above")
        .get_mut()
        .unwrap_or_else(PoisonError::into_inner);
      let me_cols_frame = std::array::from_fn(|rf| frame_me_stats[rf].cols);
      let me_rows_frame = std::array::from_fn(|rf| frame_me_stats[rf].rows);
      let [m0, m1, m2, m3, m4, m5, m6, m7] = frame_me_stats;

      let [rst_p0, rst_p1, rst_p2] = &mut fs.restoration.planes;
      let rst_cfgs = [&rst_p0.cfg, &rst_p1.cfg, &rst_p2.cfg];
      let rst_frame_dims = [
        (rst_p0.units.cols, rst_p0.units.rows),
        (rst_p1.units.cols, rst_p1.units.rows),
        (rst_p2.units.cols, rst_p2.units.rows),
      ];

      return TileContextIterMut {
        inner: TileIterInner::SingleCol(Box::new(TileIterSingleCol {
          ti: *self,
          input: &*fs.input,
          input_hres: &*fs.input_hres,
          input_qres: &*fs.input_qres,
          deblock: &fs.deblock,
          segmentation: &fs.segmentation,
          rec_cfgs: [cfg0, cfg1, cfg2],
          rec_rems: [rem0, rem1, rem2],
          fb_cols: fb.cols,
          fb_rows: fb.rows,
          fb_rem: fb.blocks_slice_mut(),
          me_cols_frame,
          me_rows_frame,
          me_rems: [
            m0.stats_slice_mut(),
            m1.stats_slice_mut(),
            m2.stats_slice_mut(),
            m3.stats_slice_mut(),
            m4.stats_slice_mut(),
            m5.stats_slice_mut(),
            m6.stats_slice_mut(),
            m7.stats_slice_mut(),
          ],
          rst_cfgs,
          rst_frame_dims,
          rst_rems: [
            rst_p0.units.units_slice_mut(),
            rst_p1.units.units_slice_mut(),
            rst_p2.units.units_slice_mut(),
          ],
          next_row: 0,
        })),
      };
    }

    // General lazy path: works for arbitrary `cols > 1` tilings and/or shared
    // `Arc<RwLock<...>>` ownership of `fs.frame_me_stats`. Metadata and scratch
    // capacity are prepared up front, while reading frame state and arming
    // scatter-on-drop guards happen lazily inside `Iterator::next` only for
    // tiles actually yielded.
    let tile_count = self.tile_count();
    let tile_width = self.tile_width_sb << self.sb_size_log2;
    let tile_height = self.tile_height_sb << self.sb_size_log2;
    let tile_width_mi =
      self.tile_width_sb << (self.sb_size_log2 - MI_SIZE_LOG2);
    let tile_height_mi =
      self.tile_height_sb << (self.sb_size_log2 - MI_SIZE_LOG2);

    let input = &*fs.input;
    let input_hres = &*fs.input_hres;
    let input_qres = &*fs.input_qres;
    let deblock = &fs.deblock;
    let segmentation = &fs.segmentation;
    let me_target = &fs.frame_me_stats;

    let rec = Arc::make_mut(&mut fs.rec);
    let [rp0, rp1, rp2] = &mut rec.planes;
    let src_rec_cfgs = [rp0.cfg.clone(), rp1.cfg.clone(), rp2.cfg.clone()];
    let rec_targets = [
      Arc::new(Mutex::new(rp0)),
      Arc::new(Mutex::new(rp1)),
      Arc::new(Mutex::new(rp2)),
    ];

    let fb_cols = fb.cols;
    let fb_rows = fb.rows;
    let (fb_slice, scratch) = fb.split_parts_mut();
    let fb_target = Arc::new(Mutex::new(fb_slice));

    let [rst_p0, rst_p1, rst_p2] = &mut fs.restoration.planes;
    let rst_cfgs = [&rst_p0.cfg, &rst_p1.cfg, &rst_p2.cfg];
    let rst_frame_dims = [
      (rst_p0.units.cols, rst_p0.units.rows),
      (rst_p1.units.cols, rst_p1.units.rows),
      (rst_p2.units.cols, rst_p2.units.rows),
    ];
    let rst_targets = [
      Arc::new(Mutex::new(rst_p0.units.units_slice_mut())),
      Arc::new(Mutex::new(rst_p1.units.units_slice_mut())),
      Arc::new(Mutex::new(rst_p2.units.units_slice_mut())),
    ];

    let me_frame_dims: [(usize, usize); REF_FRAMES] = {
      let me_read = me_target.read().unwrap_or_else(PoisonError::into_inner);
      std::array::from_fn(|rf| (me_read[rf].cols, me_read[rf].rows))
    };

    let mut metas = Vec::with_capacity(tile_count);
    scratch.rec_cfgs.clear();
    scratch.rec_cfgs.reserve(tile_count * MAX_PLANES);
    let rec_vec = scratch
      .rec
      .insert(Box::new(Vec::<PlaneData<T>>::with_capacity(
        tile_count * MAX_PLANES,
      )))
      .downcast_mut::<Vec<PlaneData<T>>>()
      .unwrap();
    let mut blocks_total = 0usize;
    let mut me_total = 0usize;
    let mut rst_total = 0usize;

    for tile_idx in 0..tile_count {
      let tile_col = tile_idx % self.cols;
      let tile_row = tile_idx / self.cols;
      let sbo = PlaneSuperBlockOffset(SuperBlockOffset {
        x: tile_col * self.tile_width_sb,
        y: tile_row * self.tile_height_sb,
      });
      let x = sbo.0.x << self.sb_size_log2;
      let y = sbo.0.y << self.sb_size_log2;
      let width = tile_width.min(self.frame_width - x);
      let height = tile_height.min(self.frame_height - y);
      let sb_width = width.align_power_of_two_and_shift(self.sb_size_log2);
      let sb_height = height.align_power_of_two_and_shift(self.sb_size_log2);
      let sb_rounded_width = width.align_power_of_two(self.sb_size_log2);
      let sb_rounded_height = height.align_power_of_two(self.sb_size_log2);
      let luma_rect =
        TileRect { x, y, width: sb_rounded_width, height: sb_rounded_height };

      let mut rec_rects = [Rect::default(); MAX_PLANES];
      let mut rec_len = [0usize; MAX_PLANES];
      for p in 0..MAX_PLANES {
        let fcfg = &src_rec_cfgs[p];
        let prect = luma_rect.decimated(fcfg.xdec, fcfg.ydec);
        let non_empty = fcfg.width != 0
          && fcfg.height != 0
          && prect.width != 0
          && prect.height != 0;
        let scratch_stride = if non_empty {
          prect.width.align_power_of_two(7 - size_of::<T>())
        } else {
          0
        };
        let cfg = PlaneConfig {
          stride: scratch_stride,
          alloc_height: if non_empty { prect.height } else { 0 },
          width: fcfg.width,
          height: fcfg.height,
          xdec: fcfg.xdec,
          ydec: fcfg.ydec,
          xpad: 0,
          ypad: 0,
          xorigin: 0,
          yorigin: 0,
        };
        scratch.rec_cfgs.push(cfg);
        let r: Rect = prect.into();
        rec_rects[p] = r;
        if scratch_stride == 0 {
          rec_vec.push(PlaneData::new(0));
        } else {
          let total = scratch_stride * r.height;
          rec_len[p] = total;
          rec_vec.push(PlaneData::new(total));
        }
      }

      let tb_x = tile_col * tile_width_mi;
      let tb_y = tile_row * tile_height_mi;
      let tb_cols = tile_width_mi.min(fb_cols - tb_x);
      let tb_rows = tile_height_mi.min(fb_rows - tb_y);
      blocks_total += tb_cols * tb_rows;

      let me_x = sbo.0.x << (self.sb_size_log2 - MI_SIZE_LOG2);
      let me_y = sbo.0.y << (self.sb_size_log2 - MI_SIZE_LOG2);
      let me_tile_cols = width >> MI_SIZE_LOG2;
      let me_tile_rows = height >> MI_SIZE_LOG2;
      let mut me_cols = [0usize; REF_FRAMES];
      let mut me_rows = [0usize; REF_FRAMES];
      for rf in 0..REF_FRAMES {
        let (fcols, frows) = me_frame_dims[rf];
        let cols_avail = fcols.saturating_sub(me_x);
        let rows_avail = frows.saturating_sub(me_y);
        let mc = me_tile_cols.min(cols_avail);
        let mr = me_tile_rows.min(rows_avail);
        me_cols[rf] = mc;
        me_rows[rf] = mr;
        me_total += mc * mr;
      }

      let mut rst_rects = [(0, 0, 0, 0); MAX_PLANES];
      for p in 0..MAX_PLANES {
        let (rs_cols, rs_rows) = rst_frame_dims[p];
        let rect = get_units_region_dims(
          rst_cfgs[p],
          rs_cols,
          rs_rows,
          sbo,
          sb_width,
          sb_height,
        );
        rst_rects[p] = rect;
        rst_total += rect.2 * rect.3;
      }

      metas.push(LazyTileMeta {
        sbo,
        width,
        height,
        rec_rects,
        rec_len,
        tb_x,
        tb_y,
        tb_cols,
        tb_rows,
        me_x,
        me_y,
        me_cols,
        me_rows,
        rst_rects,
      });
    }

    scratch.blocks.clear();
    scratch.blocks.resize(blocks_total, Block::default());
    scratch.me_stats.clear();
    scratch.me_stats.resize(me_total, MEStats::default());
    scratch.restoration.clear();
    scratch.restoration.resize(rst_total, RestorationUnit::default());

    TileContextIterMut {
      inner: TileIterInner::Multi(Box::new(TileIterMulti {
        sb_size_log2: self.sb_size_log2,
        input,
        input_hres,
        input_qres,
        deblock,
        segmentation,
        rec_targets,
        rec_cfgs_rem: &scratch.rec_cfgs,
        rec_vec_rem: rec_vec.as_mut_slice(),
        fb_cols,
        fb_rows,
        fb_target,
        blocks_rem: &mut scratch.blocks,
        me_target,
        me_rem: &mut scratch.me_stats,
        rst_cfgs,
        rst_frame_dims,
        rst_targets,
        rst_rem: &mut scratch.restoration,
        metas,
        next_tile: 0,
      })),
    }
  }
}

fn plane_data_from_origin_mut<T: Pixel>(
  plane: &mut Plane<T>,
) -> (&PlaneConfig, &mut [T]) {
  if plane.cfg.width == 0 || plane.cfg.height == 0 {
    return (&plane.cfg, &mut []);
  }
  let origin = plane.cfg.yorigin * plane.cfg.stride + plane.cfg.xorigin;
  (&plane.cfg, &mut plane.data[origin..])
}

fn get_units_region_dims(
  cfg: &RestorationPlaneConfig, rs_cols: usize, rs_rows: usize,
  sbo: PlaneSuperBlockOffset, sb_width: usize, sb_height: usize,
) -> (usize, usize, usize, usize) {
  let sb_h_shift = cfg.sb_h_shift;
  let sb_v_shift = cfg.sb_v_shift;
  debug_assert!(sbo.0.x.is_multiple_of(1 << sb_h_shift));
  debug_assert!(sbo.0.y.is_multiple_of(1 << sb_v_shift));

  let units_x = sbo.0.x >> sb_h_shift;
  let units_y = sbo.0.y >> sb_v_shift;
  let units_cols = (sb_width + (1 << sb_h_shift) - 1) >> sb_h_shift;
  let units_rows = (sb_height + (1 << sb_v_shift) - 1) >> sb_v_shift;

  debug_assert!(units_x < rs_cols + 1);
  debug_assert!(units_y < rs_rows + 1);
  debug_assert!(units_x + units_cols <= rs_cols + 1);
  debug_assert!(units_y + units_rows <= rs_rows + 1);

  let units_x = units_x.min(rs_cols);
  let units_y = units_y.min(rs_rows);
  let units_cols = units_cols.min(rs_cols - units_x);
  let units_rows = units_rows.min(rs_rows - units_y);
  (units_x, units_y, units_cols, units_rows)
}

struct TileScratch<T: Pixel> {
  sbo: PlaneSuperBlockOffset,
  width: usize,
  height: usize,
  rec_cfgs: [PlaneConfig; MAX_PLANES],
  rec_rects: [Rect; MAX_PLANES],
  rec_planes: [PlaneData<T>; MAX_PLANES],
  tb_x: usize,
  tb_y: usize,
  tb_cols: usize,
  tb_rows: usize,
  tb_blocks: Vec<Block>,
  me_x: usize,
  me_y: usize,
  me_cols: usize,
  me_rows: usize,
  me_stats: [Vec<MEStats>; REF_FRAMES],
  rst_rects: [(usize, usize, usize, usize); MAX_PLANES],
  rst_units: [Vec<RestorationUnit>; MAX_PLANES],
}

/// Container for all tiled views
pub struct TileContextMut<'a, T: Pixel> {
  pub ts: TileStateMut<'a, T>,
  pub tb: TileBlocksMut<'a>,
}

/// Sequential iterator over disjoint mutable tiled views.
pub struct TileContextIterMut<'a, T: Pixel> {
  inner: TileIterInner<'a, T>,
}

enum TileIterInner<'a, T: Pixel> {
  SingleCol(Box<TileIterSingleCol<'a, T>>),
  Multi(Box<TileIterMulti<'a, T>>),
}

struct LazyTileMeta {
  sbo: PlaneSuperBlockOffset,
  width: usize,
  height: usize,
  rec_rects: [Rect; MAX_PLANES],
  rec_len: [usize; MAX_PLANES],
  tb_x: usize,
  tb_y: usize,
  tb_cols: usize,
  tb_rows: usize,
  me_x: usize,
  me_y: usize,
  me_cols: [usize; REF_FRAMES],
  me_rows: [usize; REF_FRAMES],
  rst_rects: [(usize, usize, usize, usize); MAX_PLANES],
}

struct TileIterMulti<'a, T: Pixel> {
  sb_size_log2: usize,
  input: &'a Frame<T>,
  input_hres: &'a Plane<T>,
  input_qres: &'a Plane<T>,
  deblock: &'a DeblockState,
  segmentation: &'a SegmentationState,
  rec_targets: [Arc<Mutex<&'a mut Plane<T>>>; MAX_PLANES],
  rec_cfgs_rem: &'a [PlaneConfig],
  rec_vec_rem: &'a mut [PlaneData<T>],
  fb_cols: usize,
  fb_rows: usize,
  fb_target: Arc<Mutex<&'a mut [Block]>>,
  blocks_rem: &'a mut [Block],
  me_target: &'a RefMEStats,
  me_rem: &'a mut [MEStats],
  rst_cfgs: [&'a RestorationPlaneConfig; MAX_PLANES],
  rst_frame_dims: [(usize, usize); MAX_PLANES],
  rst_targets: [Arc<Mutex<&'a mut [RestorationUnit]>>; MAX_PLANES],
  rst_rem: &'a mut [RestorationUnit],
  metas: Vec<LazyTileMeta>,
  next_tile: usize,
}

impl<'a, T: Pixel> Iterator for TileIterMulti<'a, T> {
  type Item = TileContextMut<'a, T>;

  fn next(&mut self) -> Option<Self::Item> {
    if self.next_tile >= self.metas.len() {
      return None;
    }
    let meta = &self.metas[self.next_tile];
    self.next_tile += 1;

    let (cfg_head, cfg_tail) = self.rec_cfgs_rem.split_at(MAX_PLANES);
    self.rec_cfgs_rem = cfg_tail;
    let (pd_head, pd_tail) =
      std::mem::take(&mut self.rec_vec_rem).split_at_mut(MAX_PLANES);
    self.rec_vec_rem = pd_tail;
    let [pd0, pd1, pd2] = pd_head else { unreachable!() };
    let rec_pds = [pd0, pd1, pd2];

    let mut rec_planes_vec = Vec::with_capacity(MAX_PLANES);
    for (p, pd) in rec_pds.into_iter().enumerate() {
      let cfg = &cfg_head[p];
      let rect = meta.rec_rects[p];
      let len = meta.rec_len[p];
      if len == 0 {
        rec_planes_vec.push(PlaneRegionMut::empty(cfg));
      } else {
        let buf = &mut pd[..len];
        {
          let fp =
            self.rec_targets[p].lock().unwrap_or_else(PoisonError::into_inner);
          let rx = (fp.cfg.xorigin as isize + rect.x) as usize;
          let ry = (fp.cfg.yorigin as isize + rect.y) as usize;
          for row in 0..rect.height {
            let src_start = (ry + row) * fp.cfg.stride + rx;
            let dst_start = row * cfg.stride;
            buf[dst_start..dst_start + rect.width]
              .copy_from_slice(&fp.data[src_start..src_start + rect.width]);
          }
        }
        rec_planes_vec.push(PlaneRegionMut::from_tile_scratch_with_scatter(
          buf,
          cfg,
          rect,
          Arc::clone(&self.rec_targets[p]),
        ));
      }
    }
    let [p0, p1, p2] = rec_planes_vec.try_into().expect("MAX_PLANES elements");
    let rec_tile = TileMut { planes: [p0, p1, p2] };

    let tb_len = meta.tb_cols * meta.tb_rows;
    let (tb_head, tb_tail) =
      std::mem::take(&mut self.blocks_rem).split_at_mut(tb_len);
    self.blocks_rem = tb_tail;
    if meta.tb_cols > 0 && meta.tb_rows > 0 {
      let fb_guard =
        self.fb_target.lock().unwrap_or_else(PoisonError::into_inner);
      for r in 0..meta.tb_rows {
        let src_start = (meta.tb_y + r) * self.fb_cols + meta.tb_x;
        let dst_start = r * meta.tb_cols;
        tb_head[dst_start..dst_start + meta.tb_cols]
          .copy_from_slice(&fb_guard[src_start..src_start + meta.tb_cols]);
      }
    }
    let tb = TileBlocksMut::from_slice_with_scatter(
      tb_head,
      meta.tb_x,
      meta.tb_y,
      meta.tb_cols,
      meta.tb_rows,
      meta.tb_cols,
      self.fb_cols,
      self.fb_rows,
      Some(Box::new(TileBlocksScatter {
        target: Arc::clone(&self.fb_target),
        x: meta.tb_x,
        y: meta.tb_y,
        cols: meta.tb_cols,
        rows: meta.tb_rows,
        dst_stride: self.fb_cols,
      })),
    );

    let mut me_stats = Vec::with_capacity(REF_FRAMES);
    {
      let me_read =
        self.me_target.read().unwrap_or_else(PoisonError::into_inner);
      for rf in 0..REF_FRAMES {
        let mc = meta.me_cols[rf];
        let mr = meta.me_rows[rf];
        let (me_head, me_tail) =
          std::mem::take(&mut self.me_rem).split_at_mut(mc * mr);
        self.me_rem = me_tail;
        let fmvs = &me_read[rf];
        let snap_gen = fmvs.generation();
        let snap_cols = fmvs.cols;
        let snap_rows = fmvs.rows;
        if mc > 0 && mr > 0 {
          let copy_cols = mc.min(snap_cols.saturating_sub(meta.me_x));
          let copy_rows = mr.min(snap_rows.saturating_sub(meta.me_y));
          if copy_cols > 0 && copy_rows > 0 {
            let frame_slice = fmvs.stats_slice();
            for r in 0..copy_rows {
              let src_start = (meta.me_y + r) * snap_cols + meta.me_x;
              let dst_start = r * mc;
              me_head[dst_start..dst_start + copy_cols].copy_from_slice(
                &frame_slice[src_start..src_start + copy_cols],
              );
            }
          }
        }
        let initial = me_head.to_vec();
        me_stats.push(TileMEStatsMut::from_slice_with_scatter(
          me_head,
          meta.me_x,
          meta.me_y,
          mc,
          mr,
          mc,
          Some(Box::new(TileMEStatsScatter {
            target: self.me_target,
            rf,
            x: meta.me_x,
            y: meta.me_y,
            cols: mc,
            rows: mr,
            snap_gen,
            snap_cols,
            snap_rows,
            initial,
          })),
        ));
      }
    }

    let mut rst_planes_vec = Vec::with_capacity(MAX_PLANES);
    for p in 0..MAX_PLANES {
      let (ux, uy, ucols, urows) = meta.rst_rects[p];
      let (rs_cols, _) = self.rst_frame_dims[p];
      let (ru_head, ru_tail) =
        std::mem::take(&mut self.rst_rem).split_at_mut(ucols * urows);
      self.rst_rem = ru_tail;
      if ucols > 0 && urows > 0 {
        let rst_guard =
          self.rst_targets[p].lock().unwrap_or_else(PoisonError::into_inner);
        for r in 0..urows {
          let src_start = (uy + r) * rs_cols + ux;
          let dst_start = r * ucols;
          ru_head[dst_start..dst_start + ucols]
            .copy_from_slice(&rst_guard[src_start..src_start + ucols]);
        }
      }
      let units = TileRestorationUnitsMut::from_slice_with_scatter(
        ru_head,
        ux,
        uy,
        ucols,
        urows,
        ucols,
        Some(Box::new(TileRestorationScatter {
          target: Arc::clone(&self.rst_targets[p]),
          x: ux,
          y: uy,
          cols: ucols,
          rows: urows,
          dst_stride: rs_cols,
        })),
      );
      rst_planes_vec.push(TileRestorationPlaneMut::from_plane_units(
        self.rst_cfgs[p],
        units,
      ));
    }
    let [rp0, rp1, rp2] =
      rst_planes_vec.try_into().expect("MAX_PLANES elements");
    let restoration = TileRestorationStateMut { planes: [rp0, rp1, rp2] };

    let ts = TileStateMut::from_parts(
      self.input,
      self.input_hres,
      self.input_qres,
      self.deblock,
      self.segmentation,
      meta.sbo,
      self.sb_size_log2,
      meta.width,
      meta.height,
      rec_tile,
      restoration,
      me_stats,
    );
    Some(TileContextMut { ts, tb })
  }

  fn size_hint(&self) -> (usize, Option<usize>) {
    let remaining = self.metas.len().saturating_sub(self.next_tile);
    (remaining, Some(remaining))
  }
}

struct TileIterSingleCol<'a, T: Pixel> {
  ti: TilingInfo,
  input: &'a Frame<T>,
  input_hres: &'a Plane<T>,
  input_qres: &'a Plane<T>,
  deblock: &'a DeblockState,
  segmentation: &'a SegmentationState,
  rec_cfgs: [&'a PlaneConfig; MAX_PLANES],
  rec_rems: [&'a mut [T]; MAX_PLANES],
  fb_cols: usize,
  fb_rows: usize,
  fb_rem: &'a mut [Block],
  me_cols_frame: [usize; REF_FRAMES],
  me_rows_frame: [usize; REF_FRAMES],
  me_rems: [&'a mut [MEStats]; REF_FRAMES],
  rst_cfgs: [&'a RestorationPlaneConfig; MAX_PLANES],
  rst_frame_dims: [(usize, usize); MAX_PLANES],
  rst_rems: [&'a mut [RestorationUnit]; MAX_PLANES],
  next_row: usize,
}

impl<'a, T: Pixel> Iterator for TileIterSingleCol<'a, T> {
  type Item = TileContextMut<'a, T>;

  fn next(&mut self) -> Option<Self::Item> {
    if self.next_row >= self.ti.rows {
      return None;
    }
    let tile_row = self.next_row;
    self.next_row += 1;
    let is_last_row = self.next_row == self.ti.rows;

    let sb_size_log2 = self.ti.sb_size_log2;
    let tile_width = self.ti.tile_width_sb << sb_size_log2;
    let tile_height = self.ti.tile_height_sb << sb_size_log2;
    let tile_height_mi =
      self.ti.tile_height_sb << (sb_size_log2 - MI_SIZE_LOG2);
    let sbo = PlaneSuperBlockOffset(SuperBlockOffset {
      x: 0,
      y: tile_row * self.ti.tile_height_sb,
    });
    let y = sbo.0.y << sb_size_log2;
    let width = tile_width.min(self.ti.frame_width);
    let height = tile_height.min(self.ti.frame_height - y);
    let sb_width = width.align_power_of_two_and_shift(sb_size_log2);
    let sb_height = height.align_power_of_two_and_shift(sb_size_log2);
    let sb_rounded_width = width.align_power_of_two(sb_size_log2);
    let sb_rounded_height = height.align_power_of_two(sb_size_log2);
    let luma_rect =
      TileRect { x: 0, y, width: sb_rounded_width, height: sb_rounded_height };

    let mut split_rec = |p: usize| -> PlaneRegionMut<'a, T> {
      let cfg = self.rec_cfgs[p];
      if cfg.width == 0 || cfg.height == 0 {
        return PlaneRegionMut::empty(cfg);
      }
      let plane_rect: Rect = luma_rect.decimated(cfg.xdec, cfg.ydec).into();
      let band = if is_last_row {
        std::mem::take(&mut self.rec_rems[p])
      } else {
        let (head, tail) = std::mem::take(&mut self.rec_rems[p])
          .split_at_mut(plane_rect.height * cfg.stride);
        self.rec_rems[p] = tail;
        head
      };
      PlaneRegionMut::from_tile_scratch(band, cfg, plane_rect)
    };
    let rec_tile =
      TileMut { planes: [split_rec(0), split_rec(1), split_rec(2)] };

    let mut split_rst = |p: usize| -> TileRestorationPlaneMut<'a> {
      let (rs_cols, rs_rows) = self.rst_frame_dims[p];
      let (ux, uy, ucols, urows) = get_units_region_dims(
        self.rst_cfgs[p],
        rs_cols,
        rs_rows,
        sbo,
        sb_width,
        sb_height,
      );
      let units = if ucols == 0 || urows == 0 {
        TileRestorationUnitsMut::from_slice(&mut [], ux, uy, 0, 0, rs_cols)
      } else {
        let band = if is_last_row {
          std::mem::take(&mut self.rst_rems[p])
        } else {
          let (head, tail) = std::mem::take(&mut self.rst_rems[p])
            .split_at_mut(urows * rs_cols);
          self.rst_rems[p] = tail;
          head
        };
        TileRestorationUnitsMut::from_slice(
          band, ux, uy, ucols, urows, rs_cols,
        )
      };
      TileRestorationPlaneMut::from_plane_units(self.rst_cfgs[p], units)
    };
    let restoration = TileRestorationStateMut {
      planes: [split_rst(0), split_rst(1), split_rst(2)],
    };

    let me_cols = width >> MI_SIZE_LOG2;
    let me_rows = height >> MI_SIZE_LOG2;
    let me_y = sbo.0.y << (sb_size_log2 - MI_SIZE_LOG2);
    let me_stats = (0..REF_FRAMES)
      .map(|rf| {
        let stride = self.me_cols_frame[rf];
        let rows_avail = self.me_rows_frame[rf].saturating_sub(me_y);
        let rows = me_rows.min(rows_avail);
        let band = if is_last_row {
          std::mem::take(&mut self.me_rems[rf])
        } else {
          let (head, tail) =
            std::mem::take(&mut self.me_rems[rf]).split_at_mut(rows * stride);
          self.me_rems[rf] = tail;
          head
        };
        TileMEStatsMut::from_slice(
          band,
          0,
          me_y,
          me_cols.min(stride),
          rows,
          stride,
        )
      })
      .collect();

    let ts = TileStateMut::from_parts(
      self.input,
      self.input_hres,
      self.input_qres,
      self.deblock,
      self.segmentation,
      sbo,
      sb_size_log2,
      width,
      height,
      rec_tile,
      restoration,
      me_stats,
    );

    let tb_y = tile_row * tile_height_mi;
    let tb_rows = tile_height_mi.min(self.fb_rows - tb_y);
    let tb_slice = if is_last_row {
      std::mem::take(&mut self.fb_rem)
    } else {
      let (head, tail) =
        std::mem::take(&mut self.fb_rem).split_at_mut(tb_rows * self.fb_cols);
      self.fb_rem = tail;
      head
    };
    let tb = TileBlocksMut::from_slice(
      tb_slice,
      0,
      tb_y,
      self.fb_cols,
      tb_rows,
      self.fb_cols,
      self.fb_cols,
      self.fb_rows,
    );

    Some(TileContextMut { ts, tb })
  }

  fn size_hint(&self) -> (usize, Option<usize>) {
    let remaining = self.ti.rows.saturating_sub(self.next_row);
    (remaining, Some(remaining))
  }
}

impl<'a, T: Pixel> Iterator for TileContextIterMut<'a, T> {
  type Item = TileContextMut<'a, T>;

  #[inline]
  fn next(&mut self) -> Option<Self::Item> {
    match &mut self.inner {
      TileIterInner::SingleCol(it) => it.next(),
      TileIterInner::Multi(it) => it.next(),
    }
  }

  #[inline]
  fn size_hint(&self) -> (usize, Option<usize>) {
    match &self.inner {
      TileIterInner::SingleCol(it) => it.size_hint(),
      TileIterInner::Multi(it) => it.size_hint(),
    }
  }
}

impl<T: Pixel> ExactSizeIterator for TileContextIterMut<'_, T> {}
impl<T: Pixel> FusedIterator for TileContextIterMut<'_, T> {}

#[cfg(test)]
pub mod test {
  use super::*;
  use crate::api::*;
  use crate::lrf::*;
  use crate::mc::MotionVector;
  use crate::predict::PredictionMode;
  use std::sync::Arc;

  #[test]
  fn from_target_tiles_pathological_rate_does_not_panic() {
    // Tiny frame (sb_rows=1, so max_tile_rows_log2=0) combined with an
    // extreme frame rate makes the spec's rate-limit-derived minimum
    // exceed the physical max. Before the fix, `clamp(min, max)` panicked
    // with `min > max`. After the fix, the rate-limit min is capped at the
    // max and the constructor returns a valid TilingInfo.
    let ti = TilingInfo::from_target_tiles(6, 8, 8, 1e30, 0, 0, false);
    assert!(ti.cols >= 1);
    assert!(ti.rows >= 1);
    assert!(ti.tile_cols_log2 <= ti.max_tile_cols_log2);
    assert!(ti.tile_rows_log2 <= ti.max_tile_rows_log2);
  }

  #[test]
  fn test_tiling_info_from_tile_count() {
    let sb_size_log2 = 6;
    let (width, height) = (160, 144);
    let frame_rate = 25f64;

    let ti = TilingInfo::from_target_tiles(
      sb_size_log2,
      width,
      height,
      frame_rate,
      0,
      0,
      false,
    );
    assert_eq!(1, ti.cols);
    assert_eq!(1, ti.rows);
    assert_eq!(3, ti.tile_width_sb);
    assert_eq!(3, ti.tile_height_sb);

    let ti = TilingInfo::from_target_tiles(
      sb_size_log2,
      width,
      height,
      frame_rate,
      1,
      1,
      false,
    );
    assert_eq!(2, ti.cols);
    assert_eq!(2, ti.rows);
    assert_eq!(2, ti.tile_width_sb);
    assert_eq!(2, ti.tile_height_sb);

    let ti = TilingInfo::from_target_tiles(
      sb_size_log2,
      width,
      height,
      frame_rate,
      2,
      2,
      false,
    );
    assert_eq!(3, ti.cols);
    assert_eq!(3, ti.rows);
    assert_eq!(1, ti.tile_width_sb);
    assert_eq!(1, ti.tile_height_sb);

    // cannot split more than superblocks
    let ti = TilingInfo::from_target_tiles(
      sb_size_log2,
      width,
      height,
      frame_rate,
      10,
      8,
      false,
    );
    assert_eq!(3, ti.cols);
    assert_eq!(3, ti.rows);
    assert_eq!(1, ti.tile_width_sb);
    assert_eq!(1, ti.tile_height_sb);

    let ti = TilingInfo::from_target_tiles(
      sb_size_log2,
      1024,
      1024,
      frame_rate,
      0,
      0,
      false,
    );
    assert_eq!(1, ti.cols);
    assert_eq!(1, ti.rows);
    assert_eq!(16, ti.tile_width_sb);
    assert_eq!(16, ti.tile_height_sb);
  }

  fn setup(
    width: usize, height: usize,
  ) -> (FrameInvariants<u16>, FrameState<u16>, FrameBlocks, f64) {
    // FrameInvariants aligns to the next multiple of 8, so using other values could make tests confusing
    assert!(width.trailing_zeros() >= 3);
    assert!(height.trailing_zeros() >= 3);
    // We test only for 420 for now
    let chroma_sampling = ChromaSampling::Cs420;
    let config = Arc::new(EncoderConfig {
      width,
      height,
      bit_depth: 8,
      chroma_sampling,
      ..Default::default()
    });
    let mut sequence = Sequence::new(&config);
    // These tests are all assuming SB-sized LRUs, so set that.
    sequence.enable_large_lru = false;
    let frame_rate = config.frame_rate();
    let fi = FrameInvariants::new(config, Arc::new(sequence));
    let fs = FrameState::new(&fi);
    let fb = FrameBlocks::new(fi.w_in_b, fi.h_in_b);

    (fi, fs, fb, frame_rate)
  }

  #[test]
  fn test_tile_iter_len() {
    // frame size 160x144, 40x36 in 4x4-blocks
    let (fi, mut fs, mut fb, frame_rate) = setup(160, 144);

    {
      // 2x2 tiles
      let ti = TilingInfo::from_target_tiles(
        fi.sb_size_log2(),
        fi.width,
        fi.height,
        frame_rate,
        1,
        1,
        false,
      );
      assert_eq!(4, ti.tile_count());
      let visited = ti.par_map_tiles_mut(
        &mut fs,
        &mut fb,
        0..ti.tile_count(),
        |_ctx, idx| idx,
      );
      assert_eq!(visited, vec![0, 1, 2, 3]);
    }

    {
      // 4x4 tiles requested, will actually get 3x3 tiles
      let ti = TilingInfo::from_target_tiles(
        fi.sb_size_log2(),
        fi.width,
        fi.height,
        frame_rate,
        2,
        2,
        false,
      );
      assert_eq!(9, ti.tile_count());
      let visited = ti.par_map_tiles_mut(
        &mut fs,
        &mut fb,
        0..ti.tile_count(),
        |_ctx, idx| idx,
      );
      assert_eq!(visited, (0..9).collect::<Vec<_>>());
    }
  }

  #[inline]
  fn rect<T: Pixel>(
    region: &PlaneRegionMut<'_, T>,
  ) -> (isize, isize, usize, usize) {
    let &Rect { x, y, width, height } = region.rect();
    (x, y, width, height)
  }

  #[test]
  fn test_tile_area() {
    let (fi, mut fs, mut fb, frame_rate) = setup(160, 144);

    // 4x4 tiles requested, will actually get 3x3 tiles
    let ti = TilingInfo::from_target_tiles(
      fi.sb_size_log2(),
      fi.width,
      fi.height,
      frame_rate,
      2,
      2,
      false,
    );
    let rects =
      ti.par_map_tiles_mut(&mut fs, &mut fb, 0..ti.tile_count(), |ctx, _| {
        let tile = &ctx.ts.rec;
        [rect(&tile.planes[0]), rect(&tile.planes[1]), rect(&tile.planes[2])]
      });

    // the frame must be split into 9 tiles:
    //
    //       luma (Y)             chroma (U)            chroma (V)
    //   64x64 64x64 32x64     32x32 32x32 16x32     32x32 32x32 16x32
    //   64x64 64x64 32x64     32x32 32x32 16x32     32x32 32x32 16x32
    //   64x16 64x16 32x16     32x 8 32x 8 16x 8     32x 8 32x 8 16x 8

    assert_eq!(9, rects.len());

    assert_eq!((0, 0, 64, 64), rects[0][0]); // the top-left tile
    assert_eq!((0, 0, 32, 32), rects[0][1]);
    assert_eq!((0, 0, 32, 32), rects[0][2]);

    assert_eq!((64, 0, 64, 64), rects[1][0]); // the top-middle tile
    assert_eq!((32, 0, 32, 32), rects[1][1]);
    assert_eq!((32, 0, 32, 32), rects[1][2]);

    assert_eq!((128, 0, 64, 64), rects[2][0]); // the top-right tile
    assert_eq!((64, 0, 32, 32), rects[2][1]);
    assert_eq!((64, 0, 32, 32), rects[2][2]);

    assert_eq!((0, 64, 64, 64), rects[3][0]); // the middle-left tile
    assert_eq!((0, 32, 32, 32), rects[3][1]);
    assert_eq!((0, 32, 32, 32), rects[3][2]);

    assert_eq!((64, 64, 64, 64), rects[4][0]); // the center tile
    assert_eq!((32, 32, 32, 32), rects[4][1]);
    assert_eq!((32, 32, 32, 32), rects[4][2]);

    assert_eq!((128, 64, 64, 64), rects[5][0]); // the middle-right tile
    assert_eq!((64, 32, 32, 32), rects[5][1]);
    assert_eq!((64, 32, 32, 32), rects[5][2]);

    assert_eq!((0, 128, 64, 64), rects[6][0]); // the bottom-left tile
    assert_eq!((0, 64, 32, 32), rects[6][1]);
    assert_eq!((0, 64, 32, 32), rects[6][2]);

    assert_eq!((64, 128, 64, 64), rects[7][0]); // the bottom-middle tile
    assert_eq!((32, 64, 32, 32), rects[7][1]);
    assert_eq!((32, 64, 32, 32), rects[7][2]);

    assert_eq!((128, 128, 64, 64), rects[8][0]); // the bottom-right tile
    assert_eq!((64, 64, 32, 32), rects[8][1]);
    assert_eq!((64, 64, 32, 32), rects[8][2]);
  }

  #[inline]
  const fn b_area(region: &TileBlocksMut<'_>) -> (usize, usize, usize, usize) {
    (region.x(), region.y(), region.cols(), region.rows())
  }

  #[test]
  fn test_tile_blocks_area() {
    let (fi, mut fs, mut fb, frame_rate) = setup(160, 144);

    // 4x4 tiles requested, will actually get 3x3 tiles
    let ti = TilingInfo::from_target_tiles(
      fi.sb_size_log2(),
      fi.width,
      fi.height,
      frame_rate,
      2,
      2,
      false,
    );
    let areas =
      ti.par_map_tiles_mut(&mut fs, &mut fb, 0..ti.tile_count(), |ctx, _| {
        b_area(&ctx.tb)
      });

    // the FrameBlocks must be split into 9 TileBlocks:
    //
    //   16x16 16x16  8x16
    //   16x16 16x16  8x16
    //   16x 4 16x4   8x 4

    assert_eq!(9, areas.len());

    assert_eq!((0, 0, 16, 16), areas[0]);
    assert_eq!((16, 0, 16, 16), areas[1]);
    assert_eq!((32, 0, 8, 16), areas[2]);

    assert_eq!((0, 16, 16, 16), areas[3]);
    assert_eq!((16, 16, 16, 16), areas[4]);
    assert_eq!((32, 16, 8, 16), areas[5]);

    assert_eq!((0, 32, 16, 4), areas[6]);
    assert_eq!((16, 32, 16, 4), areas[7]);
    assert_eq!((32, 32, 8, 4), areas[8]);
  }

  #[test]
  fn test_tile_write() {
    let (fi, mut fs, mut fb, frame_rate) = setup(160, 144);

    {
      // 4x4 tiles requested, will actually get 3x3 tiles
      let ti = TilingInfo::from_target_tiles(
        fi.sb_size_log2(),
        fi.width,
        fi.height,
        frame_rate,
        2,
        2,
        false,
      );
      ti.par_map_tiles_mut(
        &mut fs,
        &mut fb,
        0..ti.tile_count(),
        |mut ctx, idx| match idx {
          0 => {
            // row 12 of Y-plane of the top-left tile
            let tile_plane = &mut ctx.ts.rec.planes[0];
            let row = &mut tile_plane[12];
            assert_eq!(64, row.len());
            row[35..41].copy_from_slice(&[4, 42, 12, 18, 15, 31]);
          }
          5 => {
            // row 8 of U-plane of the middle-right tile
            let tile_plane = &mut ctx.ts.rec.planes[1];
            let row = &mut tile_plane[8];
            assert_eq!(32, row.len());
            row[..4].copy_from_slice(&[14, 121, 1, 3]);
          }
          7 => {
            // row 1 of V-plane of the bottom-middle tile
            let tile_plane = &mut ctx.ts.rec.planes[2];
            let row = &mut tile_plane[1];
            assert_eq!(32, row.len());
            row[11..16].copy_from_slice(&[6, 5, 2, 11, 8]);
          }
          _ => {}
        },
      );
    }

    // check that writes on tiles correctly affected the underlying frame

    let plane = &fs.rec.planes[0];
    let y = plane.cfg.yorigin + 12;
    let x = plane.cfg.xorigin + 35;
    let idx = y * plane.cfg.stride + x;
    assert_eq!(&[4, 42, 12, 18, 15, 31], &plane.data[idx..idx + 6]);

    let plane = &fs.rec.planes[1];
    let offset = (64, 32); // middle-right tile, chroma plane
    let y = plane.cfg.yorigin + offset.1 + 8;
    let x = plane.cfg.xorigin + offset.0;
    let idx = y * plane.cfg.stride + x;
    assert_eq!(&[14, 121, 1, 3], &plane.data[idx..idx + 4]);

    let plane = &fs.rec.planes[2];
    let offset = (32, 64); // bottom-middle tile, chroma plane
    let y = plane.cfg.yorigin + offset.1 + 1;
    let x = plane.cfg.xorigin + offset.0 + 11;
    let idx = y * plane.cfg.stride + x;
    assert_eq!(&[6, 5, 2, 11, 8], &plane.data[idx..idx + 5]);
  }

  #[test]
  fn test_tile_restoration_edges() {
    let (fi, mut fs, mut fb, frame_rate) = setup(64, 80);

    let ti = TilingInfo::from_target_tiles(
      fi.sb_size_log2(),
      fi.width,
      fi.height,
      frame_rate,
      2,
      2,
      false,
    );
    let unit_dims =
      ti.par_map_tiles_mut(&mut fs, &mut fb, 0..ti.tile_count(), |ctx, _| {
        let units = &ctx.ts.restoration.planes[0].units;
        (units.x(), units.y(), units.cols(), units.rows())
      });

    assert_eq!(unit_dims.len(), 2);
    assert_eq!(unit_dims[0], (0, 0, 1, 1));
    // no units, the tile is too small (less than 1/2 super-block)
    assert_eq!(unit_dims[1].0, 0);
    assert_eq!(unit_dims[1].1, 1);
    assert_eq!(unit_dims[1].2 * unit_dims[1].3, 0);
  }

  #[test]
  fn test_tile_restoration_write() {
    let (fi, mut fs, mut fb, frame_rate) = setup(256, 256);

    {
      // 2x2 tiles, each one containing 2×2 restoration units (1 super-block per restoration unit)
      let ti = TilingInfo::from_target_tiles(
        fi.sb_size_log2(),
        fi.width,
        fi.height,
        frame_rate,
        1,
        1,
        false,
      );
      ti.par_map_tiles_mut(
        &mut fs,
        &mut fb,
        0..ti.tile_count(),
        |mut ctx, idx| match idx {
          0 => {
            // unit (1, 0) of Y-plane of the top-left tile
            let units = &mut ctx.ts.restoration.planes[0].units;
            units[0][1].filter =
              RestorationFilter::Wiener { coeffs: [[1, 2, 3], [4, 5, 6]] };
          }
          3 => {
            // unit (0, 1) of U-plane of the bottom-right tile
            let units = &mut ctx.ts.restoration.planes[1].units;
            units[1][0].filter =
              RestorationFilter::Sgrproj { set: 42, xqd: [10, 20] };
          }
          2 => {
            // unit (1, 1) of V-plane of the bottom-left tile
            let units = &mut ctx.ts.restoration.planes[2].units;
            units[1][1].filter =
              RestorationFilter::Sgrproj { set: 5, xqd: [1, 2] };
          }
          _ => {}
        },
      );
    }

    // check that writes on tiles correctly affected the underlying restoration units

    let units = &mut fs.restoration.planes[0].units;
    assert_eq!(
      units[0][1].filter,
      RestorationFilter::Wiener { coeffs: [[1, 2, 3], [4, 5, 6]] }
    );

    let units = &mut fs.restoration.planes[1].units;
    assert_eq!(
      units[3][2].filter,
      RestorationFilter::Sgrproj { set: 42, xqd: [10, 20] }
    );

    let units = &mut fs.restoration.planes[2].units;
    assert_eq!(
      units[3][1].filter,
      RestorationFilter::Sgrproj { set: 5, xqd: [1, 2] }
    );
  }

  #[test]
  fn test_tile_motion_vectors_write() {
    let (fi, mut fs, mut fb, frame_rate) = setup(160, 144);

    {
      // 4x4 tiles requested, will actually get 3x3 tiles
      let ti = TilingInfo::from_target_tiles(
        fi.sb_size_log2(),
        fi.width,
        fi.height,
        frame_rate,
        2,
        2,
        false,
      );
      ti.par_map_tiles_mut(
        &mut fs,
        &mut fb,
        0..ti.tile_count(),
        |mut ctx, idx| match idx {
          0 => {
            // block (8, 5) of the top-left tile (of the first ref frame)
            let me_stats = &mut ctx.ts.me_stats[0];
            me_stats[5][8].mv = MotionVector { col: 42, row: 38 };
            println!("{:?}", me_stats[5][8].mv);
          }
          5 => {
            // block (4, 2) of the middle-right tile (of ref frame 2)
            let me_stats = &mut ctx.ts.me_stats[2];
            me_stats[2][3].mv = MotionVector { col: 2, row: 14 };
          }
          _ => {}
        },
      );
    }

    // check that writes on tiled views affected the underlying motion vectors

    let me_stats = &fs.frame_me_stats.read().unwrap()[0];
    assert_eq!(MotionVector { col: 42, row: 38 }, me_stats[5][8].mv);

    let me_stats = &fs.frame_me_stats.read().unwrap()[2];
    let mix = (128 >> MI_SIZE_LOG2) + 3;
    let miy = (64 >> MI_SIZE_LOG2) + 2;
    assert_eq!(MotionVector { col: 2, row: 14 }, me_stats[miy][mix].mv);
  }

  #[test]
  fn test_tile_blocks_write() {
    let (fi, mut fs, mut fb, frame_rate) = setup(160, 144);

    {
      // 4x4 tiles requested, will actually get 3x3 tiles
      let ti = TilingInfo::from_target_tiles(
        fi.sb_size_log2(),
        fi.width,
        fi.height,
        frame_rate,
        2,
        2,
        false,
      );
      ti.par_map_tiles_mut(
        &mut fs,
        &mut fb,
        0..ti.tile_count(),
        |mut ctx, idx| match idx {
          0 => {
            // top-left tile
            let tb = &mut ctx.tb;
            // block (4, 3)
            tb[3][4].n4_w = 42;
            // block (8, 5)
            tb[5][8].segmentation_idx = 14;
          }
          5 => {
            // middle-right tile
            let tb = &mut ctx.tb;
            // block (0, 1)
            tb[1][0].n4_h = 11;
            // block (7, 5)
            tb[5][7].cdef_index = 3;
          }
          7 => {
            // bottom-middle tile
            let tb = &mut ctx.tb;
            // block (3, 2)
            tb[2][3].mode = PredictionMode::PAETH_PRED;
            // block (1, 1)
            tb[1][1].n4_w = 8;
          }
          _ => {}
        },
      );
    }

    // check that writes on tiles correctly affected the underlying blocks

    assert_eq!(42, fb[3][4].n4_w);
    assert_eq!(14, fb[5][8].segmentation_idx);

    assert_eq!(11, fb[17][32].n4_h);
    assert_eq!(3, fb[21][39].cdef_index);

    assert_eq!(PredictionMode::PAETH_PRED, fb[34][19].mode);
    assert_eq!(8, fb[33][17].n4_w);
  }

  #[test]
  fn tile_log2_overflow() {
    assert_eq!(TilingInfo::tile_log2(1, usize::MAX), None);
  }

  #[test]
  fn tile_iter_mut_single_col() {
    let (fi, mut fs, mut fb, frame_rate) = setup(160, 144);
    let ti = TilingInfo::from_target_tiles(
      fi.sb_size_log2(),
      fi.width,
      fi.height,
      frame_rate,
      0,
      1,
      false,
    );
    assert_eq!(ti.cols, 1);
    assert_eq!(ti.rows, 2);
    let iter = ti.tile_iter_mut(&mut fs, &mut fb);
    assert_eq!(iter.len(), 2);
    let contexts: Vec<_> = iter.collect();
    assert_eq!(contexts.len(), 2);
  }

  #[test]
  fn tile_iter_mut_multi_col_and_shared_me_stats() {
    let (fi, mut fs, mut fb, frame_rate) = setup(160, 144);

    // 4x4 tiles requested -> 3x3 tiles (`cols > 1`), with an extra Arc clone
    // keeping `fs.frame_me_stats` shared across multiple owners.
    let shared_me_ref = Arc::clone(&fs.frame_me_stats);
    let ti = TilingInfo::from_target_tiles(
      fi.sb_size_log2(),
      fi.width,
      fi.height,
      frame_rate,
      2,
      2,
      false,
    );
    assert_eq!(ti.cols, 3);
    assert_eq!(ti.rows, 3);

    {
      let iter = ti.tile_iter_mut(&mut fs, &mut fb);
      assert_eq!(iter.len(), 9);
      let mut ctxs: Vec<_> = iter.collect();

      // Mutate `tb` across non-adjacent tiles.
      ctxs[0].tb[3][4].n4_w = 42;
      ctxs[0].tb[5][8].segmentation_idx = 14;
      ctxs[5].tb[1][0].n4_h = 11;
      ctxs[5].tb[5][7].cdef_index = 3;
      ctxs[7].tb[2][3].mode = PredictionMode::PAETH_PRED;
      ctxs[7].tb[1][1].n4_w = 8;

      // Mutate `me_stats` and `rec` on tile 0 and tile 4.
      ctxs[0].ts.me_stats[0][5][8].mv = MotionVector { col: 42, row: 38 };
      ctxs[4].ts.me_stats[2][2][3].mv = MotionVector { col: 2, row: 14 };
      ctxs[4].ts.rec.planes[0][1][2] = 777;
    }

    assert_eq!(42, fb[3][4].n4_w);
    assert_eq!(14, fb[5][8].segmentation_idx);
    assert_eq!(11, fb[17][32].n4_h);
    assert_eq!(3, fb[21][39].cdef_index);
    assert_eq!(PredictionMode::PAETH_PRED, fb[34][19].mode);
    assert_eq!(8, fb[33][17].n4_w);

    // Check shared `Arc` owner sees the scattered ME stats updates.
    let me_guard = shared_me_ref.read().unwrap();
    assert_eq!(MotionVector { col: 42, row: 38 }, me_guard[0][5][8].mv);
    let mix = (64 >> MI_SIZE_LOG2) + 3;
    let miy = (64 >> MI_SIZE_LOG2) + 2;
    assert_eq!(MotionVector { col: 2, row: 14 }, me_guard[2][miy][mix].mv);

    let rec_y = &fs.rec.planes[0];
    let rx = rec_y.cfg.xorigin + 64 + 2;
    let ry = rec_y.cfg.yorigin + 64 + 1;
    assert_eq!(777, rec_y.data[ry * rec_y.cfg.stride + rx]);
  }

  #[test]
  fn tile_iter_mut_single_col_shared_me_stats() {
    let (fi, mut fs, mut fb, frame_rate) = setup(160, 144);
    let shared_me_ref = Arc::clone(&fs.frame_me_stats);
    let ti = TilingInfo::from_target_tiles(
      fi.sb_size_log2(),
      fi.width,
      fi.height,
      frame_rate,
      0,
      1,
      false,
    );
    assert_eq!(ti.cols, 1);
    assert_eq!(ti.rows, 2);
    {
      let mut ctxs: Vec<_> = ti.tile_iter_mut(&mut fs, &mut fb).collect();
      ctxs[1].ts.me_stats[0][1][2].mv = MotionVector { col: -5, row: 9 };
    }
    let me_guard = shared_me_ref.read().unwrap();
    let miy = (128 >> MI_SIZE_LOG2) + 1;
    assert_eq!(MotionVector { col: -5, row: 9 }, me_guard[0][miy][2].mv);
  }

  #[test]
  fn tile_iter_mut_swap_rec_across_different_width_tiles() {
    let (fi, mut fs, mut fb, frame_rate) = setup(192, 144);
    let ti = TilingInfo::from_target_tiles(
      fi.sb_size_log2(),
      fi.width,
      fi.height,
      frame_rate,
      1,
      0,
      false,
    );
    assert_eq!(ti.cols, 2);
    {
      let mut iter = ti.tile_iter_mut(&mut fs, &mut fb);
      // Tile 0 (col 0) has width 128; tile 1 (col 1) has width 64 (192 - 128).
      let mut tc0 = iter.next().unwrap();
      let mut tc1 = iter.next().unwrap();
      assert_eq!(tc0.ts.rec.planes[0].rect().width, 128);
      assert_eq!(tc1.ts.rec.planes[0].rect().width, 64);
      tc0.ts.rec.planes[0][2][3] = 321;
      tc1.ts.rec.planes[0][1][4] = 654;
      std::mem::swap(&mut tc0.ts.rec, &mut tc1.ts.rec);
    }
    let rec_y = &fs.rec.planes[0];
    let rx0 = rec_y.cfg.xorigin + 3;
    let ry0 = rec_y.cfg.yorigin + 2;
    assert_eq!(rec_y.data[ry0 * rec_y.cfg.stride + rx0], 321);
    let rx1 = rec_y.cfg.xorigin + 128 + 4;
    let ry1 = rec_y.cfg.yorigin + 1;
    assert_eq!(rec_y.data[ry1 * rec_y.cfg.stride + rx1], 654);
  }

  #[test]
  fn tile_iter_mut_lazy_drop_and_diff_scatter_preserve_concurrent_me_writes() {
    let (fi, mut fs, mut fb, frame_rate) = setup(160, 144);
    let shared_me_ref = Arc::clone(&fs.frame_me_stats);
    let ti = TilingInfo::from_target_tiles(
      fi.sb_size_log2(),
      fi.width,
      fi.height,
      frame_rate,
      1,
      1,
      false,
    );
    assert_eq!(ti.cols, 2);

    // (a) Creating `tile_iter_mut` and dropping without calling `.next()`
    // must not clobber concurrent writes through the other `Arc`.
    {
      let iter = ti.tile_iter_mut(&mut fs, &mut fb);
      {
        let mut g = shared_me_ref.write().unwrap();
        g[0][0][0].mv = MotionVector { col: 19, row: -7 };
      }
      drop(iter);
    }
    assert_eq!(
      shared_me_ref.read().unwrap()[0][0][0].mv,
      MotionVector { col: 19, row: -7 }
    );

    // (b) Yielding a tile and leaving its ME stats untouched (or modifying only
    // a single cell) must preserve concurrent writes to untouched cells.
    {
      let mut iter = ti.tile_iter_mut(&mut fs, &mut fb);
      let mut tc0 = iter.next().unwrap();
      {
        let mut g = shared_me_ref.write().unwrap();
        g[0][1][1].mv = MotionVector { col: 33, row: -12 };
        g[0][2][2].mv = MotionVector { col: 44, row: 55 };
      }
      // Mutate only (2, 2); leave (1, 1) untouched.
      tc0.ts.me_stats[0][2][2].mv = MotionVector { col: -9, row: 8 };
      drop(tc0);
    }
    let guard = shared_me_ref.read().unwrap();
    assert_eq!(guard[0][1][1].mv, MotionVector { col: 33, row: -12 });
    assert_eq!(guard[0][2][2].mv, MotionVector { col: -9, row: 8 });
  }

  #[test]
  fn tile_iter_mut_swap_rec_across_separate_iterators() {
    let (fi_a, mut fs_a, mut fb_a, rate_a) = setup(192, 144);
    let (fi_b, mut fs_b, mut fb_b, rate_b) = setup(192, 144);
    let ti_a = TilingInfo::from_target_tiles(
      fi_a.sb_size_log2(),
      fi_a.width,
      fi_a.height,
      rate_a,
      1,
      0,
      false,
    );
    let ti_b = TilingInfo::from_target_tiles(
      fi_b.sb_size_log2(),
      fi_b.width,
      fi_b.height,
      rate_b,
      1,
      0,
      false,
    );

    let mut iter_a = ti_a.tile_iter_mut(&mut fs_a, &mut fb_a);
    let mut tc_a = iter_a.next().unwrap();
    {
      let mut iter_b = ti_b.tile_iter_mut(&mut fs_b, &mut fb_b);
      let mut tc_b = iter_b.next().unwrap();
      // Swap rec views across two distinct FrameState iterators.
      std::mem::swap(&mut tc_a.ts.rec, &mut tc_b.ts.rec);
      // `tc_b` now holds `fs_a`'s tile; mutate and drop `tc_b` FIRST.
      tc_b.ts.rec.planes[0][0][0] = 171u16;
    }
    // Now `tc_b` and `iter_b` are gone; mutate `tc_a` (holding `fs_b`'s tile)
    // and drop `tc_a` LAST. Both edits must scatter to their own frames.
    tc_a.ts.rec.planes[0][0][0] = 213u16;
    drop(tc_a);
    drop(iter_a);

    let rec_a = &fs_a.rec.planes[0];
    let rec_b = &fs_b.rec.planes[0];
    assert_eq!(
      rec_a.data[rec_a.cfg.yorigin * rec_a.cfg.stride + rec_a.cfg.xorigin],
      171u16
    );
    assert_eq!(
      rec_b.data[rec_b.cfg.yorigin * rec_b.cfg.stride + rec_b.cfg.xorigin],
      213u16
    );
  }

  #[test]
  fn tile_iter_mut_shared_me_shrink_and_partial_field_update() {
    let (fi, mut fs, mut fb, rate) = setup(192, 144);
    let ti = TilingInfo::from_target_tiles(
      fi.sb_size_log2(),
      fi.width,
      fi.height,
      rate,
      1,
      0,
      false,
    );
    let shared_me = Arc::clone(&fs.frame_me_stats);

    // 1. Concurrent SAD update in the same cell must survive MV-only tile edit.
    {
      let mut iter = ti.tile_iter_mut(&mut fs, &mut fb);
      let mut tc0 = iter.next().unwrap();
      {
        let mut g = shared_me.write().unwrap();
        g[0][2][2].normalized_sad = 77_777;
      }
      tc0.ts.me_stats[0][2][2].mv = MotionVector { col: 15, row: -6 };
      drop(tc0);
    }
    {
      let g = shared_me.read().unwrap();
      assert_eq!(g[0][2][2].mv, MotionVector { col: 15, row: -6 });
      assert_eq!(g[0][2][2].normalized_sad, 77_777);
    }

    // 2. Shrinking/replacing FrameMEStats between creation, next(), and drop
    //    must not panic AND must not overwrite overlapping cells of a replaced
    //    grid.
    let mut iter = ti.tile_iter_mut(&mut fs, &mut fb);
    {
      let mut g = shared_me.write().unwrap();
      g[0] = crate::me::FrameMEStats::new(2, 2);
    }
    let mut tc0 = iter.next().unwrap();
    tc0.ts.me_stats[0][0][0].mv = MotionVector { col: 11, row: 22 };
    tc0.ts.me_stats[0][10][10].mv = MotionVector { col: 9, row: 9 };
    {
      let mut g = shared_me.write().unwrap();
      let mut replacement = crate::me::FrameMEStats::new(1, 1);
      replacement[0][0].mv = MotionVector { col: 77, row: 88 };
      g[0] = replacement;
    }
    drop(tc0);
    {
      let g = shared_me.read().unwrap();
      assert_eq!(g[0][0][0].mv, MotionVector { col: 77, row: 88 });
    }
    let tc1 = iter.next().unwrap();
    drop(tc1);
    drop(iter);

    // 3. Same-size twice-replaced grid (potential ABA allocator reuse) must
    //    have a new generation and never be overwritten by stale tile edits.
    {
      let (orig_cols, orig_rows) = {
        let g = shared_me.read().unwrap();
        (g[0].cols, g[0].rows)
      };
      let mut iter = ti.tile_iter_mut(&mut fs, &mut fb);
      let mut tc0 = iter.next().unwrap();
      tc0.ts.me_stats[0][0][0].mv = MotionVector { col: -13, row: -14 };
      {
        let mut g = shared_me.write().unwrap();
        g[0] = crate::me::FrameMEStats::new(orig_cols, orig_rows);
      }
      {
        let mut g = shared_me.write().unwrap();
        let mut second = crate::me::FrameMEStats::new(orig_cols, orig_rows);
        second[0][0].mv = MotionVector { col: 51, row: 52 };
        g[0] = second;
      }
      drop(tc0);
      let g = shared_me.read().unwrap();
      assert_eq!(g[0][0][0].mv, MotionVector { col: 51, row: 52 });
    }
  }

  #[test]
  fn tile_iter_mut_poisoned_me_rwlock_recovers_edits() {
    let (fi, mut fs, mut fb, rate) = setup(192, 144);
    let ti = TilingInfo::from_target_tiles(
      fi.sb_size_log2(),
      fi.width,
      fi.height,
      rate,
      1,
      0,
      false,
    );
    let shared_me = Arc::clone(&fs.frame_me_stats);

    // Poison `shared_me` via a panicked write guard on a helper thread.
    let to_poison = Arc::clone(&shared_me);
    let _ = std::thread::spawn(move || {
      let _g = to_poison.write().unwrap();
      panic!("intentional test poison");
    })
    .join();
    assert!(shared_me.is_poisoned());

    {
      let mut iter = ti.tile_iter_mut(&mut fs, &mut fb);
      let mut tc0 = iter.next().unwrap();
      tc0.ts.me_stats[0][1][2].mv = MotionVector { col: 61, row: -62 };
      drop(tc0);
    }

    let g =
      shared_me.read().unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(g[0][1][2].mv, MotionVector { col: 61, row: -62 });
  }

  #[test]
  fn tile_iter_mut_replace_rec_plane_flushes_scatter() {
    let (fi, mut fs, mut fb, rate) = setup(192, 144);
    let ti = TilingInfo::from_target_tiles(
      fi.sb_size_log2(),
      fi.width,
      fi.height,
      rate,
      1,
      0,
      false,
    );
    let dummy_cfg = fs.rec.planes[0].cfg.clone();
    {
      let mut iter = ti.tile_iter_mut(&mut fs, &mut fb);
      let mut tc0 = iter.next().unwrap();
      tc0.ts.rec.planes[0][2][3] = 321u16;
      let removed = std::mem::replace(
        &mut tc0.ts.rec.planes[0],
        PlaneRegionMut::empty(&dummy_cfg),
      );
      // Drop the removed plane BEFORE `tc0` drops; its edit must flush.
      drop(removed);
      drop(tc0);
    }
    let rec_y = &fs.rec.planes[0];
    let rx = rec_y.cfg.xorigin + 3;
    let ry = rec_y.cfg.yorigin + 2;
    assert_eq!(rec_y.data[ry * rec_y.cfg.stride + rx], 321u16);
  }

  #[test]
  fn tile_iter_mut_read_guard_drop_does_not_deadlock() {
    let (fi, mut fs, mut fb, rate) = setup(192, 144);
    let ti = TilingInfo::from_target_tiles(
      fi.sb_size_log2(),
      fi.width,
      fi.height,
      rate,
      1,
      0,
      false,
    );
    let shared_me = Arc::clone(&fs.frame_me_stats);
    let mut iter = ti.tile_iter_mut(&mut fs, &mut fb);
    let mut tc0 = iter.next().unwrap();
    tc0.ts.me_stats[0][1][1].mv = MotionVector { col: 4, row: 5 };
    // Hold a same-thread read guard across `drop(tc0)`; must not deadlock.
    let _read_guard = shared_me.read().unwrap();
    drop(tc0);
  }

  #[test]
  fn encode_10bit_multitile_rec_aligned() {
    use crate::api::{Config, EncoderConfig, EncoderStatus};
    for (w, h) in [(256, 256), (160, 144)] {
      let enc = EncoderConfig {
        width: w,
        height: h,
        bit_depth: 10,
        chroma_sampling: crate::api::ChromaSampling::Cs420,
        still_picture: true,
        low_latency: true,
        quantizer: 100,
        tiles: 4,
        speed_settings: crate::api::SpeedSettings::from_preset(6),
        ..Default::default()
      };
      let cfg = Config::new().with_encoder_config(enc);
      let mut ctx: Context<u16> = cfg.new_context().unwrap();
      let mut f = ctx.new_frame();
      for p in &mut f.planes {
        for (i, s) in p.data.iter_mut().enumerate() {
          *s = ((i * 17) & 1023) as u16;
        }
      }
      ctx.send_frame(f).unwrap();
      ctx.flush();
      let mut pkts = 0;
      loop {
        match ctx.receive_packet() {
          Ok(pkt) => {
            assert!(!pkt.data.is_empty());
            pkts += 1;
          }
          Err(EncoderStatus::Encoded) => {}
          Err(EncoderStatus::LimitReached) => break,
          Err(e) => panic!("unexpected encode status: {e}"),
        }
      }
      assert_eq!(pkts, 1);
    }
  }

  #[test]
  fn from_target_tiles_422() {
    let sb_size_log2 = 6;
    let is_422_p = true;
    let frame_rate = 60.;
    let sb_size = 1 << sb_size_log2;

    for frame_height in (sb_size..4352).step_by(sb_size) {
      for tile_rows_log2 in
        0..=TilingInfo::tile_log2(1, frame_height >> sb_size_log2).unwrap()
      {
        for frame_width in (sb_size..7680).step_by(sb_size) {
          for tile_cols_log2 in
            0..=TilingInfo::tile_log2(1, frame_width >> sb_size_log2).unwrap()
          {
            let ti = TilingInfo::from_target_tiles(
              sb_size_log2,
              frame_width,
              frame_height,
              frame_rate,
              tile_cols_log2,
              tile_rows_log2,
              is_422_p,
            );
            assert_eq!(
              ti.tile_cols_log2,
              TilingInfo::tile_log2(1, ti.cols).unwrap()
            );
            assert_eq!(
              ti.tile_rows_log2,
              TilingInfo::tile_log2(1, ti.rows).unwrap()
            );
          }
        }
      }
    }
  }
}
