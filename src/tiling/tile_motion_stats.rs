// Copyright (c) 2019-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::me::*;

use std::ops::{Index, IndexMut};
use std::sync::TryLockError;

/// Tiled view of `FrameMEStats`
#[derive(Debug)]
pub struct TileMEStats<'a> {
  data: &'a [MEStats],
  // expressed in mi blocks
  // private to guarantee borrowing rules
  x: usize,
  y: usize,
  cols: usize,
  rows: usize,
  /// number of cols in the underlying `FrameMEStats`
  stride: usize,
}

#[derive(Debug)]
pub(crate) struct TileMEStatsScatter<'a> {
  pub(crate) target: &'a RefMEStats,
  pub(crate) rf: usize,
  pub(crate) x: usize,
  pub(crate) y: usize,
  pub(crate) cols: usize,
  pub(crate) rows: usize,
  pub(crate) snap_gen: u64,
  pub(crate) snap_cols: usize,
  pub(crate) snap_rows: usize,
  pub(crate) initial: Vec<MEStats>,
}

/// Mutable tiled view of `FrameMEStats`
#[derive(Debug)]
pub struct TileMEStatsMut<'a> {
  data: &'a mut [MEStats],
  // expressed in mi blocks
  // private to guarantee borrowing rules
  x: usize,
  y: usize,
  cols: usize,
  rows: usize,
  /// number of cols in the underlying `FrameMEStats`
  stride: usize,
  scatter: Option<Box<TileMEStatsScatter<'a>>>,
}

impl<'a> TileMEStats<'a> {
  #[inline(always)]
  const fn from_parts(
    data: &'a [MEStats], x: usize, y: usize, cols: usize, rows: usize,
    stride: usize,
  ) -> Self {
    Self { data, x, y, cols, rows, stride }
  }
}

impl<'a> TileMEStatsMut<'a> {
  #[inline(always)]
  const fn from_parts(
    data: &'a mut [MEStats], x: usize, y: usize, cols: usize, rows: usize,
    stride: usize,
  ) -> Self {
    Self { data, x, y, cols, rows, stride, scatter: None }
  }

  #[inline(always)]
  pub(crate) fn from_slice_with_scatter(
    data: &'a mut [MEStats], x: usize, y: usize, cols: usize, rows: usize,
    stride: usize, scatter: Option<Box<TileMEStatsScatter<'a>>>,
  ) -> Self {
    let mut tm = Self::from_slice(data, x, y, cols, rows, stride);
    if cols > 0 && rows > 0 {
      tm.scatter = scatter;
    }
    tm
  }
}

fn try_write_with_backoff(
  target: &RefMEStats,
) -> Option<WriteGuardMEStats<'_>> {
  let mut sleep_us = 0u32;
  for step in 0..164u32 {
    match target.try_write() {
      Ok(g) => return Some(g),
      Err(TryLockError::Poisoned(p)) => return Some(p.into_inner()),
      Err(TryLockError::WouldBlock) => {
        if step < 64 {
          std::thread::yield_now();
        } else {
          sleep_us += 100;
          std::thread::sleep(std::time::Duration::from_micros(100));
          if sleep_us >= 10_000 {
            break;
          }
        }
      }
    }
  }
  None
}

impl Drop for TileMEStatsMut<'_> {
  fn drop(&mut self) {
    if let Some(scatter) = self.scatter.take() {
      let mut any_changed = false;
      'scan: for row in 0..scatter.rows {
        let src_start = row * self.stride;
        let init_start = row * scatter.cols;
        for col in 0..scatter.cols {
          let cur = self.data[src_start + col];
          let init = scatter.initial[init_start + col];
          if cur.mv.row != init.mv.row
            || cur.mv.col != init.mv.col
            || cur.normalized_sad != init.normalized_sad
          {
            any_changed = true;
            break 'scan;
          }
        }
      }
      if !any_changed {
        return;
      }
      let Some(mut guard) = try_write_with_backoff(scatter.target) else {
        return;
      };
      let fmvs = &mut guard[scatter.rf];
      if fmvs.generation() != scatter.snap_gen
        || fmvs.cols != scatter.snap_cols
        || fmvs.rows != scatter.snap_rows
      {
        return;
      }
      let dst_stride = fmvs.cols;
      let write_cols = scatter.cols.min(dst_stride.saturating_sub(scatter.x));
      let write_rows = scatter.rows.min(fmvs.rows.saturating_sub(scatter.y));
      if write_cols > 0 && write_rows > 0 {
        let dst = fmvs.stats_slice_mut();
        for row in 0..write_rows {
          let src_start = row * self.stride;
          let init_start = row * scatter.cols;
          let dst_start = (scatter.y + row) * dst_stride + scatter.x;
          for col in 0..write_cols {
            let cur = self.data[src_start + col];
            let init = scatter.initial[init_start + col];
            if cur.mv != init.mv {
              dst[dst_start + col].mv = cur.mv;
            }
            if cur.normalized_sad != init.normalized_sad {
              dst[dst_start + col].normalized_sad = cur.normalized_sad;
            }
          }
        }
      }
    }
  }
}

// common impl for TileMotionVectors and TileMotionVectorsMut
macro_rules! tile_me_stats_common {
  // $name: TileMEStats or TileMEStatsMut
  // $slice_fn: stats_slice or stats_slice_mut
  // $opt_mut: nothing or mut
  ($name:ident, $slice_fn:ident $(,$opt_mut:tt)?) => {
    impl<'a> $name<'a> {

      /// # Panics
      ///
      /// - If the requested dimensions are larger than the frame MV size
      #[inline(always)]
      pub fn new(
        frame_mvs: &'a $($opt_mut)? FrameMEStats,
        x: usize,
        y: usize,
        cols: usize,
        rows: usize,
      ) -> Self {
        assert!(x + cols <= frame_mvs.cols);
        assert!(y + rows <= frame_mvs.rows);
        let stride = frame_mvs.cols;
        let data = if cols == 0 || rows == 0 {
          & $($opt_mut)? []
        } else {
          let start = y * stride + x;
          let span = (rows - 1) * stride + cols;
          & $($opt_mut)? frame_mvs.$slice_fn()[start..start + span]
        };
        Self::from_parts(
          data,
          x,
          y,
          cols,
          rows,
          stride,
        )
      }

      #[inline(always)]
      pub(crate) fn from_slice(
        data: &'a $($opt_mut)? [MEStats],
        x: usize,
        y: usize,
        cols: usize,
        rows: usize,
        stride: usize,
      ) -> Self {
        let data = if cols == 0 || rows == 0 {
          & $($opt_mut)? []
        } else {
          let span = (rows - 1) * stride + cols;
          & $($opt_mut)? data[..span]
        };
        Self::from_parts(
          data,
          x,
          y,
          cols,
          rows,
          stride,
        )
      }

      #[inline(always)]
      pub const fn x(&self) -> usize {
        self.x
      }

      #[inline(always)]
      pub const fn y(&self) -> usize {
        self.y
      }

      #[inline(always)]
      pub const fn cols(&self) -> usize {
        self.cols
      }

      #[inline(always)]
      pub const fn rows(&self) -> usize {
        self.rows
      }
    }

    impl Index<usize> for $name<'_> {
      type Output = [MEStats];

      #[inline(always)]
      fn index(&self, index: usize) -> &Self::Output {
        assert!(index < self.rows);
        let start = index * self.stride;
        &self.data[start..start + self.cols]
      }
    }
  }
}

tile_me_stats_common!(TileMEStats, stats_slice);
tile_me_stats_common!(TileMEStatsMut, stats_slice_mut, mut);

impl TileMEStatsMut<'_> {
  #[inline(always)]
  pub const fn as_const(&self) -> TileMEStats<'_> {
    TileMEStats {
      data: self.data,
      x: self.x,
      y: self.y,
      cols: self.cols,
      rows: self.rows,
      stride: self.stride,
    }
  }
}

impl IndexMut<usize> for TileMEStatsMut<'_> {
  #[inline(always)]
  fn index_mut(&mut self, index: usize) -> &mut Self::Output {
    assert!(index < self.rows);
    let start = index * self.stride;
    &mut self.data[start..start + self.cols]
  }
}
