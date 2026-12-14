// Copyright (c) 2019-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::context::*;
use crate::mc::MotionVector;
use crate::partition::*;
use crate::predict::PredictionMode;
use crate::transform::*;

use std::cmp;
use std::fmt;
use std::ops::{Index, IndexMut};
use std::sync::{Arc, Mutex, PoisonError};

/// Tiled view of `FrameBlocks`
pub struct TileBlocks<'a> {
  data: &'a [Block],
  x: usize,
  y: usize,
  cols: usize,
  rows: usize,
  stride: usize,
  frame_cols: usize,
  frame_rows: usize,
}

pub(crate) struct TileBlocksScatter<'a> {
  pub(crate) target: Arc<Mutex<&'a mut [Block]>>,
  pub(crate) x: usize,
  pub(crate) y: usize,
  pub(crate) cols: usize,
  pub(crate) rows: usize,
  pub(crate) dst_stride: usize,
}

/// Mutable tiled view of `FrameBlocks`
pub struct TileBlocksMut<'a> {
  data: &'a mut [Block],
  // private to guarantee borrowing rules
  x: usize,
  y: usize,
  cols: usize,
  rows: usize,
  stride: usize,
  frame_cols: usize,
  frame_rows: usize,
  scatter: Option<Box<TileBlocksScatter<'a>>>,
}

impl<'a> TileBlocks<'a> {
  #[inline(always)]
  #[allow(clippy::too_many_arguments)]
  const fn from_parts(
    data: &'a [Block], x: usize, y: usize, cols: usize, rows: usize,
    stride: usize, frame_cols: usize, frame_rows: usize,
  ) -> Self {
    Self { data, x, y, cols, rows, stride, frame_cols, frame_rows }
  }
}

impl<'a> TileBlocksMut<'a> {
  #[inline(always)]
  #[allow(clippy::too_many_arguments)]
  const fn from_parts(
    data: &'a mut [Block], x: usize, y: usize, cols: usize, rows: usize,
    stride: usize, frame_cols: usize, frame_rows: usize,
  ) -> Self {
    Self {
      data,
      x,
      y,
      cols,
      rows,
      stride,
      frame_cols,
      frame_rows,
      scatter: None,
    }
  }

  #[inline(always)]
  #[allow(clippy::too_many_arguments)]
  pub(crate) fn from_slice_with_scatter(
    data: &'a mut [Block], x: usize, y: usize, cols: usize, rows: usize,
    stride: usize, frame_cols: usize, frame_rows: usize,
    scatter: Option<Box<TileBlocksScatter<'a>>>,
  ) -> Self {
    let mut tb =
      Self::from_slice(data, x, y, cols, rows, stride, frame_cols, frame_rows);
    if cols > 0 && rows > 0 {
      tb.scatter = scatter;
    }
    tb
  }
}

impl Drop for TileBlocksMut<'_> {
  fn drop(&mut self) {
    if let Some(scatter) = self.scatter.take() {
      let mut dst =
        scatter.target.lock().unwrap_or_else(PoisonError::into_inner);
      for row in 0..scatter.rows {
        let src_start = row * self.stride;
        let dst_start = (scatter.y + row) * scatter.dst_stride + scatter.x;
        dst[dst_start..dst_start + scatter.cols]
          .copy_from_slice(&self.data[src_start..src_start + scatter.cols]);
      }
    }
  }
}

// common impl for TileBlocks and TileBlocksMut
macro_rules! tile_blocks_common {
  // $name: TileBlocks or TileBlocksMut
  // $slice_fn: blocks_slice or blocks_slice_mut
  // $opt_mut: nothing or mut
  ($name:ident, $slice_fn:ident $(,$opt_mut:tt)?) => {
    impl<'a> $name<'a> {

      #[inline(always)]
      pub fn new(
        frame_blocks: &'a $($opt_mut)? FrameBlocks,
        x: usize,
        y: usize,
        cols: usize,
        rows: usize,
      ) -> Self {
        let frame_cols = frame_blocks.cols;
        let frame_rows = frame_blocks.rows;
        let data = if cols == 0 || rows == 0 {
          & $($opt_mut)? []
        } else {
          let start = y * frame_cols + x;
          let span = (rows - 1) * frame_cols + cols;
          & $($opt_mut)? frame_blocks.$slice_fn()[start..start + span]
        };
        Self::from_parts(
          data,
          x,
          y,
          cols,
          rows,
          frame_cols,
          frame_cols,
          frame_rows,
        )
      }

      #[inline(always)]
      #[allow(clippy::too_many_arguments)]
      pub(crate) fn from_slice(
        data: &'a $($opt_mut)? [Block],
        x: usize,
        y: usize,
        cols: usize,
        rows: usize,
        stride: usize,
        frame_cols: usize,
        frame_rows: usize,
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
          frame_cols,
          frame_rows,
        )
      }

      pub fn subregion(
        &mut self,
        x: usize,
        y: usize,
        cols: usize,
        rows: usize,
      ) -> TileBlocks<'_> {
        let cols = cmp::min(cols, self.cols - x);
        let rows = cmp::min(rows, self.rows - y);
        let data = if cols == 0 || rows == 0 {
          &[]
        } else {
          let start = y * self.stride + x;
          let span = (rows - 1) * self.stride + cols;
          &self.data[start..start + span]
        };
        TileBlocks {
          data,
          x: self.x + x,
          y: self.y + y,
          cols,
          rows,
          stride: self.stride,
          frame_cols: self.frame_cols,
          frame_rows: self.frame_rows,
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

      #[inline(always)]
      pub const fn frame_cols(&self) -> usize {
        self.frame_cols
      }

      #[inline(always)]
      pub const fn frame_rows(&self) -> usize {
        self.frame_rows
      }

      #[inline(always)]
      pub fn above_of(&self, bo: TileBlockOffset) -> &Block {
        &self[bo.0.y - 1][bo.0.x]
      }

      #[inline(always)]
      pub fn left_of(&self, bo: TileBlockOffset) -> &Block {
        &self[bo.0.y][bo.0.x - 1]
      }

      #[inline(always)]
      pub fn above_left_of(&self, bo: TileBlockOffset) -> &Block {
        &self[bo.0.y - 1][bo.0.x - 1]
      }

      pub fn get_cdef(&self, sbo: TileSuperBlockOffset) -> u8 {
        let bo = sbo.block_offset(0, 0).0;
        self[bo.y][bo.x].cdef_index
      }
    }

    impl Index<usize> for $name<'_> {
      type Output = [Block];
      #[inline(always)]
      fn index(&self, index: usize) -> &Self::Output {
        assert!(index < self.rows);
        let start = index * self.stride;
        &self.data[start..start + self.cols]
      }
    }

    // for convenience, also index by TileBlockOffset
    impl Index<TileBlockOffset> for $name<'_> {
      type Output = Block;
      #[inline(always)]
      fn index(&self, bo: TileBlockOffset) -> &Self::Output {
        &self[bo.0.y][bo.0.x]
      }
    }

    impl fmt::Debug for $name<'_> {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(stringify!($name))
          .field("x", &self.x)
          .field("y", &self.y)
          .field("cols", &self.cols)
          .field("rows", &self.rows)
          .field("stride", &self.stride)
          .field("frame_cols", &self.frame_cols)
          .field("frame_rows", &self.frame_rows)
          .finish()
      }
    }
  }
}

tile_blocks_common!(TileBlocks, blocks_slice);
tile_blocks_common!(TileBlocksMut, blocks_slice_mut, mut);

impl TileBlocksMut<'_> {
  #[inline(always)]
  pub fn reborrow(&mut self) -> TileBlocksMut<'_> {
    TileBlocksMut::from_parts(
      self.data,
      self.x,
      self.y,
      self.cols,
      self.rows,
      self.stride,
      self.frame_cols,
      self.frame_rows,
    )
  }

  #[inline(always)]
  pub const fn as_const(&self) -> TileBlocks<'_> {
    TileBlocks {
      data: self.data,
      x: self.x,
      y: self.y,
      cols: self.cols,
      rows: self.rows,
      stride: self.stride,
      frame_cols: self.frame_cols,
      frame_rows: self.frame_rows,
    }
  }

  pub fn subregion_mut(
    &mut self, x: usize, y: usize, cols: usize, rows: usize,
  ) -> TileBlocksMut<'_> {
    let cols = cmp::min(cols, self.cols - x);
    let rows = cmp::min(rows, self.rows - y);
    let data = if cols == 0 || rows == 0 {
      &mut []
    } else {
      let start = y * self.stride + x;
      let span = (rows - 1) * self.stride + cols;
      &mut self.data[start..start + span]
    };
    TileBlocksMut::from_parts(
      data,
      self.x + x,
      self.y + y,
      cols,
      rows,
      self.stride,
      self.frame_cols,
      self.frame_rows,
    )
  }

  #[inline(always)]
  pub fn for_each<F>(&mut self, bo: TileBlockOffset, bsize: BlockSize, f: F)
  where
    F: Fn(&mut Block),
  {
    let mut bw = bsize.width_mi();
    let bh = bsize.height_mi();

    if bo.0.x + bw >= self.cols {
      bw = self.cols - bo.0.x;
    }
    for y in 0..bh {
      if bo.0.y + y >= self.rows {
        continue;
      }
      for block in self[bo.0.y + y][bo.0.x..bo.0.x + bw].iter_mut() {
        f(block);
      }
    }
  }

  #[inline(always)]
  pub fn set_mode(
    &mut self, bo: TileBlockOffset, bsize: BlockSize, mode: PredictionMode,
  ) {
    self.for_each(bo, bsize, |block| block.mode = mode);
  }

  #[inline(always)]
  pub fn set_block_size(&mut self, bo: TileBlockOffset, bsize: BlockSize) {
    let n4_w = bsize.width_mi() as u8;
    let n4_h = bsize.height_mi() as u8;
    self.for_each(bo, bsize, |block| {
      block.bsize = bsize;
      block.n4_w = n4_w;
      block.n4_h = n4_h;
    });
  }

  #[inline(always)]
  pub fn set_tx_size(
    &mut self, bo: TileBlockOffset, bsize: BlockSize, tx_size: TxSize,
  ) {
    self.for_each(bo, bsize, |block| block.txsize = tx_size);
  }

  #[inline(always)]
  pub fn set_skip(
    &mut self, bo: TileBlockOffset, bsize: BlockSize, skip: bool,
  ) {
    self.for_each(bo, bsize, |block| block.skip = skip);
  }

  /// Records the block's luma and chroma palettes (or clears them:
  /// `pal_sz == 0` / `pal_sz_uv == 0`) for the palette-flag contexts and
  /// neighbor color caches of later blocks. Must be kept in sync for every
  /// coded block, exactly like rav1d maintains its `pal_sz`/`pal_sz_uv`/
  /// `al_pal` above+left state. Both palettes are tracked over the LUMA
  /// block region — the UV neighbor state deliberately uses luma
  /// coordinates (rav1d `copy_pal_block_uv`, aomedia bug 2183). Only U
  /// colors are recorded for chroma: no read path ever caches V.
  #[inline(always)]
  pub fn set_palette_info(
    &mut self, bo: TileBlockOffset, bsize: BlockSize, pal_sz: u8,
    palette: &[u16; crate::palette::PALETTE_MAX_SIZE], pal_sz_uv: u8,
    palette_uv: &[u16; crate::palette::PALETTE_MAX_SIZE],
  ) {
    self.for_each(bo, bsize, |block| {
      block.pal_sz = pal_sz;
      block.palette = *palette;
      block.pal_sz_uv = pal_sz_uv;
      block.palette_uv = *palette_uv;
    });
  }

  #[inline(always)]
  pub fn set_segmentation_idx(
    &mut self, bo: TileBlockOffset, bsize: BlockSize, idx: u8,
  ) {
    self.for_each(bo, bsize, |block| block.segmentation_idx = idx);
  }

  #[inline(always)]
  pub fn set_ref_frames(
    &mut self, bo: TileBlockOffset, bsize: BlockSize, r: [RefType; 2],
  ) {
    self.for_each(bo, bsize, |block| block.ref_frames = r);
  }

  #[inline(always)]
  pub fn set_motion_vectors(
    &mut self, bo: TileBlockOffset, bsize: BlockSize, mvs: [MotionVector; 2],
  ) {
    self.for_each(bo, bsize, |block| block.mv = mvs);
  }

  #[inline(always)]
  pub fn set_cdef(&mut self, sbo: TileSuperBlockOffset, cdef_index: u8) {
    let bo = sbo.block_offset(0, 0).0;
    // Checkme: Is 16 still the right block unit for 128x128 superblocks?
    let bw = cmp::min(bo.x + MIB_SIZE, self.cols);
    let bh = cmp::min(bo.y + MIB_SIZE, self.rows);
    for y in bo.y..bh {
      for x in bo.x..bw {
        self[y][x].cdef_index = cdef_index;
      }
    }
  }
}

impl IndexMut<usize> for TileBlocksMut<'_> {
  #[inline(always)]
  fn index_mut(&mut self, index: usize) -> &mut Self::Output {
    assert!(index < self.rows);
    let start = index * self.stride;
    &mut self.data[start..start + self.cols]
  }
}

impl IndexMut<TileBlockOffset> for TileBlocksMut<'_> {
  #[inline(always)]
  fn index_mut(&mut self, bo: TileBlockOffset) -> &mut Self::Output {
    &mut self[bo.0.y][bo.0.x]
  }
}
