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
        Self {
          data,
          x,
          y,
          cols,
          rows,
          stride,
        }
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
        Self {
          data,
          x,
          y,
          cols,
          rows,
          stride,
        }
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
