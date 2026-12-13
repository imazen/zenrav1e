// Copyright (c) 2019-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::context::*;
use crate::frame::*;
use crate::util::*;

use std::iter::FusedIterator;
use std::ops::{Index, IndexMut};
use std::sync::{Arc, Mutex, PoisonError};

/// Rectangle of a plane region, in pixels
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Rect {
  // coordinates relative to the plane origin (xorigin, yorigin)
  pub x: isize,
  pub y: isize,
  pub width: usize,
  pub height: usize,
}

impl Rect {
  #[inline(always)]
  pub const fn decimated(&self, xdec: usize, ydec: usize) -> Self {
    Self {
      x: self.x >> xdec,
      y: self.y >> ydec,
      width: self.width >> xdec,
      height: self.height >> ydec,
    }
  }
  pub const fn to_area(&self) -> Area {
    Area::Rect { x: self.x, y: self.y, width: self.width, height: self.height }
  }
}

// Structure to describe a rectangle area in several ways
//
// To retrieve a subregion from a region, we need to provide the subregion
// bounds, relative to its parent region. The subregion must always be included
// in its parent region.
//
// For that purpose, we could just use a rectangle (x, y, width, height), but
// this would be too cumbersome to use in practice. For example, we often need
// to pass a subregion from an offset, using the same bottom-right corner as
// its parent, or to pass a subregion expressed in block offset instead of
// pixel offset.
//
// Area provides a flexible way to describe a subregion.
#[derive(Debug, Clone, Copy)]
pub enum Area {
  /// A well-defined rectangle
  Rect { x: isize, y: isize, width: usize, height: usize },
  /// A rectangle starting at offset (x, y) and ending at the bottom-right
  /// corner of the parent
  StartingAt { x: isize, y: isize },
  /// A well-defined rectangle with offset expressed in blocks
  BlockRect { bo: BlockOffset, width: usize, height: usize },
  /// a rectangle starting at given block offset until the bottom-right corner
  /// of the parent
  BlockStartingAt { bo: BlockOffset },
}

impl Area {
  #[inline(always)]
  /// Convert to a rectangle of pixels.
  /// For a `BlockRect` and `BlockStartingAt`, for subsampled chroma planes,
  /// the returned rect will be aligned to a 4x4 chroma block.
  /// This is necessary for `compute_distortion` and `rdo_cfl_alpha` as
  /// the subsampled chroma block covers multiple luma blocks.
  pub const fn to_rect(
    &self, xdec: usize, ydec: usize, parent_width: usize, parent_height: usize,
  ) -> Rect {
    match *self {
      Area::Rect { x, y, width, height } => Rect { x, y, width, height },
      Area::StartingAt { x, y } => Rect {
        x,
        y,
        width: (parent_width as isize - x) as usize,
        height: (parent_height as isize - y) as usize,
      },
      Area::BlockRect { bo, width, height } => Rect {
        x: (bo.x >> xdec << BLOCK_TO_PLANE_SHIFT) as isize,
        y: (bo.y >> ydec << BLOCK_TO_PLANE_SHIFT) as isize,
        width,
        height,
      },
      Area::BlockStartingAt { bo } => {
        let x = (bo.x >> xdec << BLOCK_TO_PLANE_SHIFT) as isize;
        let y = (bo.y >> ydec << BLOCK_TO_PLANE_SHIFT) as isize;
        Rect {
          x,
          y,
          width: (parent_width as isize - x) as usize,
          height: (parent_height as isize - y) as usize,
        }
      }
    }
  }
}

/// Bounded region of a plane
///
/// This allows to give access to a rectangular area of a plane without
/// giving access to the whole plane.
#[derive(Debug)]
pub struct PlaneRegion<'a, T: Pixel> {
  data: &'a [T],
  pub plane_cfg: &'a PlaneConfig,
  // private to guarantee borrowing rules
  rect: Rect,
}

pub(crate) struct RecScatterTarget<'a, T: Pixel> {
  pub(crate) target: Arc<Mutex<&'a mut Plane<T>>>,
  pub(crate) rect: Rect,
}

impl<T: Pixel> std::fmt::Debug for RecScatterTarget<'_, T> {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("RecScatterTarget").field("rect", &self.rect).finish()
  }
}

/// Mutable bounded region of a plane
///
/// This allows to give mutable access to a rectangular area of the plane
/// without giving access to the whole plane.
#[derive(Debug)]
pub struct PlaneRegionMut<'a, T: Pixel> {
  data: &'a mut [T],
  pub plane_cfg: &'a PlaneConfig,
  rect: Rect,
  scatter: Option<Box<RecScatterTarget<'a, T>>>,
}

impl<T: Pixel> Drop for PlaneRegionMut<'_, T> {
  #[inline(always)]
  fn drop(&mut self) {
    if self.scatter.is_some() {
      self.flush_scatter();
    }
  }
}

impl<'a, T: Pixel> PlaneRegion<'a, T> {
  #[inline(always)]
  const fn from_parts(
    data: &'a [T], plane_cfg: &'a PlaneConfig, rect: Rect,
  ) -> Self {
    Self { data, plane_cfg, rect }
  }
}

impl<'a, T: Pixel> PlaneRegionMut<'a, T> {
  #[inline(always)]
  const fn from_parts(
    data: &'a mut [T], plane_cfg: &'a PlaneConfig, rect: Rect,
  ) -> Self {
    Self { data, plane_cfg, rect, scatter: None }
  }

  pub(crate) fn from_tile_scratch_with_scatter(
    data: &'a mut [T], cfg: &'a PlaneConfig, rect: Rect,
    target: Arc<Mutex<&'a mut Plane<T>>>,
  ) -> Self {
    if data.is_empty()
      || cfg.stride == 0
      || cfg.width == 0
      || cfg.height == 0
      || rect.width == 0
      || rect.height == 0
    {
      return Self::empty(cfg);
    }
    let span = (rect.height - 1) * cfg.stride + rect.width;
    Self {
      data: &mut data[..span],
      plane_cfg: cfg,
      rect,
      scatter: Some(Box::new(RecScatterTarget { target, rect })),
    }
  }
}

// common impl for PlaneRegion and PlaneRegionMut
macro_rules! plane_region_common {
  // $name: PlaneRegion or PlaneRegionMut
  // $as_ptr: as_ptr or as_mut_ptr
  // $opt_mut: nothing or mut
  ($name:ident, $as_ptr:ident $(,$opt_mut:tt)?) => {
    impl<'a, T: Pixel> $name<'a, T> {
      #[inline(always)]
      pub fn is_null(&self) -> bool {
        self.data.is_empty()
      }

      #[cold]
      pub fn empty(plane_cfg : &'a PlaneConfig) -> Self {
        Self::from_parts(
          & $($opt_mut)? [],
          plane_cfg,
          Rect::default(),
        )
      }

      /// # Panics
      ///
      /// - If the configured dimensions are invalid
      #[inline(always)]
      pub fn from_slice(data: &'a $($opt_mut)? [T], cfg: &'a PlaneConfig, rect: Rect) -> Self {
        if cfg.width == 0 || cfg.height == 0 || rect.width == 0 || rect.height == 0 {
          return Self::empty(cfg);
        }
        assert!(rect.x >= -(cfg.xorigin as isize));
        assert!(rect.y >= -(cfg.yorigin as isize));
        assert!(cfg.xorigin as isize + rect.x + rect.width as isize <= cfg.stride as isize);
        assert!(cfg.yorigin as isize + rect.y + rect.height as isize <= cfg.alloc_height as isize);

        let origin = ((cfg.yorigin as isize + rect.y) * cfg.stride as isize
          + cfg.xorigin as isize
          + rect.x) as usize;
        let span = (rect.height - 1) * cfg.stride + rect.width;
        Self::from_parts(
          & $($opt_mut)? data[origin..origin + span],
          cfg,
          rect,
        )
      }

      /// Constructs a region backed by a slice whose origin already points to `(rect.x, rect.y)`.
      #[inline(always)]
      pub(crate) fn from_tile_scratch(
        data: &'a $($opt_mut)? [T], cfg: &'a PlaneConfig, rect: Rect,
      ) -> Self {
        if data.is_empty()
          || cfg.stride == 0
          || cfg.width == 0
          || cfg.height == 0
          || rect.width == 0
          || rect.height == 0
        {
          return Self::empty(cfg);
        }
        let span = (rect.height - 1) * cfg.stride + rect.width;
        Self::from_parts(
          & $($opt_mut)? data[..span],
          cfg,
          rect,
        )
      }

      #[inline(always)]
      pub fn new(plane: &'a $($opt_mut)? Plane<T>, rect: Rect) -> Self {
        Self::from_slice(& $($opt_mut)? plane.data, &plane.cfg, rect)
      }

      #[inline(always)]
      pub fn new_from_plane(plane: &'a $($opt_mut)? Plane<T>) -> Self {
        if plane.cfg.width == 0 || plane.cfg.height == 0 {
          return Self::empty(&plane.cfg);
        }
        let rect = Area::StartingAt { x: 0, y: 0 }.to_rect(
          plane.cfg.xdec,
          plane.cfg.ydec,
          plane.cfg.stride - plane.cfg.xorigin,
          plane.cfg.alloc_height - plane.cfg.yorigin,
        );

        Self::from_slice(& $($opt_mut)? plane.data, &plane.cfg, rect)
      }

      #[inline(always)]
      pub fn data_ptr(&self) -> *const T {
        self.data.as_ptr()
      }

      #[inline(always)]
      pub fn rect(&self) -> &Rect {
        &self.rect
      }

      #[inline(always)]
      pub fn rows_iter(&self) -> RowsIter<'_, T> {
        RowsIter {
          chunks: self.data.chunks(self.plane_cfg.stride.max(1)),
          width: self.rect.width,
        }
      }

      pub fn vert_windows(&self, h: usize) -> VertWindows<'_, T> {
        let remaining = if h == 0 || self.data.is_empty() {
          0
        } else {
          (self.rect.height as isize - h as isize + 1).max(0) as usize
        };
        VertWindows {
          data: self.data,
          plane_cfg: self.plane_cfg,
          remaining,
          output_rect: Rect {
            x: self.rect.x,
            y: self.rect.y,
            width: self.rect.width,
            height: h
          }
        }
      }

      pub fn horz_windows(&self, w: usize) -> HorzWindows<'_, T> {
        let remaining = if w == 0 || self.data.is_empty() {
          0
        } else {
          (self.rect.width as isize - w as isize + 1).max(0) as usize
        };
        HorzWindows {
          data: self.data,
          plane_cfg: self.plane_cfg,
          remaining,
          output_rect: Rect {
            x: self.rect.x,
            y: self.rect.y,
            width: w,
            height: self.rect.height
          }
        }
      }

      /// Return a view to a subregion of the plane
      ///
      /// The subregion must be included in (i.e. must not exceed) this region.
      ///
      /// It is described by an `Area`, relative to this region.
      ///
      /// # Panics
      ///
      /// - If the requested dimensions are larger than the plane region size
      ///
      /// # Example
      ///
      /// ``` ignore
      /// # use zenrav1e::tiling::*;
      /// # fn f(region: &PlaneRegion<'_, u16>) {
      /// // a subregion from (10, 8) to the end of the region
      /// let subregion = region.subregion(Area::StartingAt { x: 10, y: 8 });
      /// # }
      /// ```
      ///
      /// ``` ignore
      /// # use zenrav1e::context::*;
      /// # use zenrav1e::tiling::*;
      /// # fn f(region: &PlaneRegion<'_, u16>) {
      /// // a subregion from the top-left of block (2, 3) having size (64, 64)
      /// let bo = BlockOffset { x: 2, y: 3 };
      /// let subregion = region.subregion(Area::BlockRect { bo, width: 64, height: 64 });
      /// # }
      /// ```
      #[inline(always)]
      pub fn subregion(&self, area: Area) -> PlaneRegion<'_, T> {
        if self.data.is_empty() {
          return PlaneRegion::empty(self.plane_cfg);
        }
        let rect = area.to_rect(
          self.plane_cfg.xdec,
          self.plane_cfg.ydec,
          self.rect.width,
          self.rect.height,
        );
        assert!(rect.x >= 0);
        assert!(rect.y >= 0);
        let rx = rect.x as usize;
        let ry = rect.y as usize;
        assert!(
          rx.saturating_add(rect.width) <= self.rect.width
            && ry.saturating_add(rect.height) <= self.rect.height
        );
        let data = if rect.width == 0 || rect.height == 0 {
          &[]
        } else {
          let start = ry * self.plane_cfg.stride + rx;
          let span = (rect.height - 1) * self.plane_cfg.stride + rect.width;
          &self.data[start..start + span]
        };
        let absolute_rect = Rect {
          x: self.rect.x + rect.x,
          y: self.rect.y + rect.y,
          width: rect.width,
          height: rect.height,
        };
        PlaneRegion {
          data,
          plane_cfg: self.plane_cfg,
          rect: absolute_rect,
        }
      }

      #[inline(always)]
      pub fn to_frame_plane_offset(&self, tile_po: PlaneOffset) -> PlaneOffset {
        PlaneOffset {
          x: self.rect.x + tile_po.x,
          y: self.rect.y + tile_po.y,
        }
      }

      #[inline(always)]
      pub fn to_frame_block_offset(&self, tile_bo: TileBlockOffset) -> PlaneBlockOffset {
        debug_assert!(self.rect.x >= 0);
        debug_assert!(self.rect.y >= 0);
        let PlaneConfig { xdec, ydec, .. } = self.plane_cfg;
        debug_assert!(self.rect.x as usize % (MI_SIZE >> xdec) == 0);
        debug_assert!(self.rect.y as usize % (MI_SIZE >> ydec) == 0);
        let bx = self.rect.x as usize >> MI_SIZE_LOG2 - xdec;
        let by = self.rect.y as usize >> MI_SIZE_LOG2 - ydec;
        PlaneBlockOffset(BlockOffset {
          x: bx + tile_bo.0.x,
          y: by + tile_bo.0.y,
        })
      }

      #[inline(always)]
      pub fn to_frame_super_block_offset(
        &self,
        tile_sbo: TileSuperBlockOffset,
        sb_size_log2: usize
      ) -> PlaneSuperBlockOffset {
        debug_assert!(sb_size_log2 == 6 || sb_size_log2 == 7);
        debug_assert!(self.rect.x >= 0);
        debug_assert!(self.rect.y >= 0);
        let PlaneConfig { xdec, ydec, .. } = self.plane_cfg;
        debug_assert!(self.rect.x as usize % (1 << sb_size_log2 - xdec) == 0);
        debug_assert!(self.rect.y as usize % (1 << sb_size_log2 - ydec) == 0);
        let sbx = self.rect.x as usize >> sb_size_log2 - xdec;
        let sby = self.rect.y as usize >> sb_size_log2 - ydec;
        PlaneSuperBlockOffset(SuperBlockOffset {
          x: sbx + tile_sbo.0.x,
          y: sby + tile_sbo.0.y,
        })
      }

      /// Returns the frame block offset of the subregion.
      #[inline(always)]
      pub fn frame_block_offset(&self) -> PlaneBlockOffset {
        self.to_frame_block_offset(TileBlockOffset(BlockOffset { x: 0, y: 0 }))
      }

      pub(crate) fn scratch_copy(&self) -> Plane<T> {
        let &Rect { width, height, .. } = self.rect();
        let &PlaneConfig { xdec, ydec, .. } = self.plane_cfg;
        let mut ret: Plane<T> = Plane::new(width, height, xdec, ydec, 0, 0);
        {
          let mut dst: PlaneRegionMut<T> = ret.as_region_mut();
          for (dst_row, src_row) in dst.rows_iter_mut().zip(self.rows_iter()) {
            for (out, input) in dst_row.iter_mut().zip(src_row) {
              *out = *input;
            }
          }
        }
        ret
      }
    }

    impl<T: Pixel> Index<usize> for $name<'_, T> {
      type Output = [T];

      #[inline(always)]
      fn index(&self, index: usize) -> &Self::Output {
        assert!(index < self.rect.height);
        let start = index * self.plane_cfg.stride;
        &self.data[start..start + self.rect.width]
      }
    }
  }
}

plane_region_common!(PlaneRegion, as_ptr);
plane_region_common!(PlaneRegionMut, as_mut_ptr, mut);

impl<T: Pixel> PlaneRegionMut<'_, T> {
  #[cold]
  #[inline(never)]
  fn flush_scatter(&mut self) {
    let Some(scatter) = self.scatter.take() else {
      return;
    };
    if self.rect.width != scatter.rect.width
      || self.rect.height != scatter.rect.height
      || self.data.is_empty()
    {
      return;
    }
    let mut plane =
      scatter.target.lock().unwrap_or_else(PoisonError::into_inner);
    let dst_stride = plane.cfg.stride;
    let dx = (plane.cfg.xorigin as isize + scatter.rect.x) as usize;
    let dy = (plane.cfg.yorigin as isize + scatter.rect.y) as usize;
    for (row, src_row) in
      self.rows_iter().take(scatter.rect.height).enumerate()
    {
      let dst_start = (dy + row) * dst_stride + dx;
      plane.data[dst_start..dst_start + scatter.rect.width]
        .copy_from_slice(&src_row[..scatter.rect.width]);
    }
  }

  #[inline(always)]
  pub fn data_ptr_mut(&mut self) -> *mut T {
    self.data.as_mut_ptr()
  }

  #[inline(always)]
  pub fn rows_iter_mut(&mut self) -> RowsIterMut<'_, T> {
    RowsIterMut {
      chunks: self.data.chunks_mut(self.plane_cfg.stride.max(1)),
      width: self.rect.width,
    }
  }

  /// Return a mutable view to a subregion of the plane
  ///
  /// The subregion must be included in (i.e. must not exceed) this region.
  ///
  /// It is described by an `Area`, relative to this region.
  ///
  /// # Panics
  ///
  /// - If the targeted `area` is outside of the bounds of this plane region.
  ///
  /// # Example
  ///
  /// ``` ignore
  /// # use zenrav1e::tiling::*;
  /// # fn f(region: &mut PlaneRegionMut<'_, u16>) {
  /// // a mutable subregion from (10, 8) having size (32, 32)
  /// let subregion = region.subregion_mut(Area::Rect { x: 10, y: 8, width: 32, height: 32 });
  /// # }
  /// ```
  ///
  /// ``` ignore
  /// # use zenrav1e::context::*;
  /// # use zenrav1e::tiling::*;
  /// # fn f(region: &mut PlaneRegionMut<'_, u16>) {
  /// // a mutable subregion from the top-left of block (2, 3) to the end of the region
  /// let bo = BlockOffset { x: 2, y: 3 };
  /// let subregion = region.subregion_mut(Area::BlockStartingAt { bo });
  /// # }
  /// ```
  #[inline(always)]
  pub fn subregion_mut(&mut self, area: Area) -> PlaneRegionMut<'_, T> {
    if self.data.is_empty() {
      return PlaneRegionMut::empty(self.plane_cfg);
    }
    let rect = area.to_rect(
      self.plane_cfg.xdec,
      self.plane_cfg.ydec,
      self.rect.width,
      self.rect.height,
    );
    assert!(rect.x >= 0);
    assert!(rect.y >= 0);
    let rx = rect.x as usize;
    let ry = rect.y as usize;
    assert!(
      rx.saturating_add(rect.width) <= self.rect.width
        && ry.saturating_add(rect.height) <= self.rect.height
    );
    let data = if rect.width == 0 || rect.height == 0 {
      &mut []
    } else {
      let start = ry * self.plane_cfg.stride + rx;
      let span = (rect.height - 1) * self.plane_cfg.stride + rect.width;
      &mut self.data[start..start + span]
    };
    let absolute_rect = Rect {
      x: self.rect.x + rect.x,
      y: self.rect.y + rect.y,
      width: rect.width,
      height: rect.height,
    };
    PlaneRegionMut::from_parts(data, self.plane_cfg, absolute_rect)
  }

  /// Return an equivalent `PlaneRegionMut` with origin homed to 0,0.
  #[inline(always)]
  pub fn home(&mut self) -> PlaneRegionMut<'_, T> {
    let home_rect =
      Rect { x: 0, y: 0, width: self.rect.width, height: self.rect.height };
    PlaneRegionMut::from_parts(self.data, self.plane_cfg, home_rect)
  }

  #[inline(always)]
  pub fn as_const(&self) -> PlaneRegion<'_, T> {
    PlaneRegion { data: self.data, plane_cfg: self.plane_cfg, rect: self.rect }
  }
}

impl<T: Pixel> PlaneRegion<'_, T> {
  /// Return an equivalent `PlaneRegion` with origin homed to 0,0.
  #[inline(always)]
  pub fn home(&self) -> Self {
    let home_rect =
      Rect { x: 0, y: 0, width: self.rect.width, height: self.rect.height };
    Self { data: self.data, plane_cfg: self.plane_cfg, rect: home_rect }
  }
}

impl<T: Pixel> IndexMut<usize> for PlaneRegionMut<'_, T> {
  #[inline(always)]
  fn index_mut(&mut self, index: usize) -> &mut Self::Output {
    assert!(index < self.rect.height);
    let start = index * self.plane_cfg.stride;
    &mut self.data[start..start + self.rect.width]
  }
}

/// Iterator over plane region rows
pub struct RowsIter<'a, T: Pixel> {
  chunks: std::slice::Chunks<'a, T>,
  width: usize,
}

/// Mutable iterator over plane region rows
pub struct RowsIterMut<'a, T: Pixel> {
  chunks: std::slice::ChunksMut<'a, T>,
  width: usize,
}

impl<'a, T: Pixel> Iterator for RowsIter<'a, T> {
  type Item = &'a [T];

  #[inline(always)]
  fn next(&mut self) -> Option<Self::Item> {
    self.chunks.next().map(|row| &row[..self.width])
  }

  #[inline(always)]
  fn size_hint(&self) -> (usize, Option<usize>) {
    self.chunks.size_hint()
  }

  #[inline(always)]
  fn count(self) -> usize {
    self.chunks.len()
  }

  #[inline(always)]
  fn nth(&mut self, n: usize) -> Option<Self::Item> {
    self.chunks.nth(n).map(|row| &row[..self.width])
  }
}

impl<'a, T: Pixel> Iterator for RowsIterMut<'a, T> {
  type Item = &'a mut [T];

  #[inline(always)]
  fn next(&mut self) -> Option<Self::Item> {
    self.chunks.next().map(|row| &mut row[..self.width])
  }

  #[inline(always)]
  fn size_hint(&self) -> (usize, Option<usize>) {
    self.chunks.size_hint()
  }

  #[inline(always)]
  fn count(self) -> usize {
    self.chunks.len()
  }

  #[inline(always)]
  fn nth(&mut self, n: usize) -> Option<Self::Item> {
    self.chunks.nth(n).map(|row| &mut row[..self.width])
  }
}

impl<T: Pixel> ExactSizeIterator for RowsIter<'_, T> {
  #[inline(always)]
  fn len(&self) -> usize {
    self.chunks.len()
  }
}
impl<T: Pixel> FusedIterator for RowsIter<'_, T> {}
impl<T: Pixel> ExactSizeIterator for RowsIterMut<'_, T> {
  #[inline(always)]
  fn len(&self) -> usize {
    self.chunks.len()
  }
}
impl<T: Pixel> FusedIterator for RowsIterMut<'_, T> {}

pub struct VertWindows<'a, T: Pixel> {
  data: &'a [T],
  plane_cfg: &'a PlaneConfig,
  remaining: usize,
  output_rect: Rect,
}

pub struct HorzWindows<'a, T: Pixel> {
  data: &'a [T],
  plane_cfg: &'a PlaneConfig,
  remaining: usize,
  output_rect: Rect,
}

impl<'a, T: Pixel> Iterator for VertWindows<'a, T> {
  type Item = PlaneRegion<'a, T>;

  #[inline(always)]
  fn next(&mut self) -> Option<Self::Item> {
    self.nth(0)
  }

  #[inline(always)]
  fn size_hint(&self) -> (usize, Option<usize>) {
    (self.remaining, Some(self.remaining))
  }

  #[inline(always)]
  fn nth(&mut self, n: usize) -> Option<Self::Item> {
    if self.remaining > n {
      self.data = &self.data[self.plane_cfg.stride * n..];
      self.output_rect.y += n as isize;
      let h = self.output_rect.height;
      let w = self.output_rect.width;
      let data = if h == 0 || w == 0 {
        &[]
      } else {
        let span = (h - 1) * self.plane_cfg.stride + w;
        &self.data[..span]
      };
      let output = PlaneRegion {
        data,
        plane_cfg: self.plane_cfg,
        rect: self.output_rect,
      };
      self.remaining -= n + 1;
      if self.remaining > 0 {
        self.data = &self.data[self.plane_cfg.stride..];
      } else {
        self.data = &[];
      }
      self.output_rect.y += 1;
      Some(output)
    } else {
      None
    }
  }
}

impl<'a, T: Pixel> Iterator for HorzWindows<'a, T> {
  type Item = PlaneRegion<'a, T>;

  #[inline(always)]
  fn next(&mut self) -> Option<Self::Item> {
    self.nth(0)
  }

  #[inline(always)]
  fn size_hint(&self) -> (usize, Option<usize>) {
    (self.remaining, Some(self.remaining))
  }

  #[inline(always)]
  fn nth(&mut self, n: usize) -> Option<Self::Item> {
    if self.remaining > n {
      self.data = &self.data[n..];
      self.output_rect.x += n as isize;
      let h = self.output_rect.height;
      let w = self.output_rect.width;
      let data = if h == 0 || w == 0 {
        &[]
      } else {
        let span = (h - 1) * self.plane_cfg.stride + w;
        &self.data[..span]
      };
      let output = PlaneRegion {
        data,
        plane_cfg: self.plane_cfg,
        rect: self.output_rect,
      };
      self.remaining -= n + 1;
      if self.remaining > 0 {
        self.data = &self.data[1..];
      } else {
        self.data = &[];
      }
      self.output_rect.x += 1;
      Some(output)
    } else {
      None
    }
  }
}

impl<T: Pixel> ExactSizeIterator for VertWindows<'_, T> {}
impl<T: Pixel> FusedIterator for VertWindows<'_, T> {}
impl<T: Pixel> ExactSizeIterator for HorzWindows<'_, T> {}
impl<T: Pixel> FusedIterator for HorzWindows<'_, T> {}

#[test]
fn area_test() {
  assert_eq!(
    (Area::BlockStartingAt { bo: BlockOffset { x: 0, y: 0 } })
      .to_rect(0, 0, 100, 100),
    Rect { x: 0, y: 0, width: 100, height: 100 }
  );
  assert_eq!(
    (Area::BlockStartingAt { bo: BlockOffset { x: 1, y: 1 } })
      .to_rect(0, 0, 100, 100),
    Rect { x: 4, y: 4, width: 96, height: 96 }
  );
  assert_eq!(
    (Area::BlockStartingAt { bo: BlockOffset { x: 1, y: 1 } })
      .to_rect(1, 1, 50, 50),
    Rect { x: 0, y: 0, width: 50, height: 50 }
  );
  assert_eq!(
    (Area::BlockStartingAt { bo: BlockOffset { x: 2, y: 2 } })
      .to_rect(1, 1, 50, 50),
    Rect { x: 4, y: 4, width: 46, height: 46 }
  );
  assert_eq!(
    (Area::BlockRect { bo: BlockOffset { x: 0, y: 0 }, width: 1, height: 1 })
      .to_rect(0, 0, 100, 100),
    Rect { x: 0, y: 0, width: 1, height: 1 }
  );
  assert_eq!(
    (Area::BlockRect { bo: BlockOffset { x: 1, y: 1 }, width: 1, height: 1 })
      .to_rect(0, 0, 100, 100),
    Rect { x: 4, y: 4, width: 1, height: 1 }
  );
  assert_eq!(
    (Area::BlockRect { bo: BlockOffset { x: 1, y: 1 }, width: 1, height: 1 })
      .to_rect(1, 1, 50, 50),
    Rect { x: 0, y: 0, width: 1, height: 1 }
  );
  assert_eq!(
    (Area::BlockRect { bo: BlockOffset { x: 2, y: 2 }, width: 1, height: 1 })
      .to_rect(1, 1, 50, 50),
    Rect { x: 4, y: 4, width: 1, height: 1 }
  );
}

#[test]
fn frame_block_offset() {
  {
    let p = Plane::<u8>::new(100, 100, 0, 0, 0, 0);
    let pr =
      PlaneRegion::new(&p, Rect { x: 0, y: 0, width: 100, height: 100 });
    let bo = BlockOffset { x: 0, y: 0 };
    assert_eq!(
      pr.to_frame_block_offset(TileBlockOffset(bo)),
      PlaneBlockOffset(bo)
    );
    assert_eq!(
      pr.to_frame_block_offset(TileBlockOffset(bo)),
      pr.subregion(Area::BlockStartingAt { bo }).frame_block_offset()
    );
  }
  {
    let p = Plane::<u8>::new(100, 100, 0, 0, 0, 0);
    let pr =
      PlaneRegion::new(&p, Rect { x: 0, y: 0, width: 100, height: 100 });
    let bo = BlockOffset { x: 1, y: 1 };
    assert_eq!(
      pr.to_frame_block_offset(TileBlockOffset(bo)),
      PlaneBlockOffset(bo)
    );
    assert_eq!(
      pr.to_frame_block_offset(TileBlockOffset(bo)),
      pr.subregion(Area::BlockStartingAt { bo }).frame_block_offset()
    );
  }
  {
    let p = Plane::<u8>::new(100, 100, 1, 1, 0, 0);
    let pr =
      PlaneRegion::new(&p, Rect { x: 0, y: 0, width: 100, height: 100 });
    let bo = BlockOffset { x: 1, y: 1 };
    assert_eq!(
      pr.to_frame_block_offset(TileBlockOffset(bo)),
      PlaneBlockOffset(bo)
    );
  }
  {
    let p = Plane::<u8>::new(100, 100, 1, 1, 0, 0);
    let pr =
      PlaneRegion::new(&p, Rect { x: 0, y: 0, width: 100, height: 100 });
    let bo = BlockOffset { x: 2, y: 2 };
    assert_eq!(
      pr.to_frame_block_offset(TileBlockOffset(bo)),
      PlaneBlockOffset(bo)
    );
    assert_eq!(
      pr.to_frame_block_offset(TileBlockOffset(bo)),
      pr.subregion(Area::BlockStartingAt { bo }).frame_block_offset()
    );
  }
}

#[test]
fn windows_zero_yields_empty() {
  let p = Plane::<u8>::new(16, 4, 0, 0, 0, 0);
  let pr = PlaneRegion::new(&p, Rect { x: 0, y: 0, width: 8, height: 3 });
  assert_eq!(pr.vert_windows(0).len(), 0);
  assert_eq!(pr.vert_windows(0).count(), 0);
  assert_eq!(pr.horz_windows(0).len(), 0);
  assert_eq!(pr.horz_windows(0).count(), 0);
  let empty = PlaneRegion::<u8>::empty(&p.cfg);
  assert_eq!(empty.vert_windows(1).count(), 0);
  assert_eq!(empty.horz_windows(1).count(), 0);
}

#[test]
#[should_panic]
fn subregion_rejects_exceeding_parent_width() {
  let p = Plane::<u8>::new(16, 4, 0, 0, 0, 0);
  let pr = PlaneRegion::new(&p, Rect { x: 0, y: 0, width: 8, height: 2 });
  let _ = pr.subregion(Area::Rect { x: 0, y: 0, width: 9, height: 1 });
}

#[test]
#[should_panic]
fn subregion_mut_rejects_exceeding_parent_width() {
  let mut p = Plane::<u8>::new(16, 4, 0, 0, 0, 0);
  let mut pr =
    PlaneRegionMut::new(&mut p, Rect { x: 0, y: 0, width: 8, height: 2 });
  let _ = pr.subregion_mut(Area::Rect { x: 0, y: 0, width: 9, height: 1 });
}

#[test]
fn plane_region_home_borrows_const() {
  let p = Plane::<u8>::new(16, 16, 0, 0, 0, 0);
  let pr = PlaneRegion::new(&p, Rect { x: 4, y: 4, width: 8, height: 8 });
  let h1 = pr.home();
  let h2 = pr.home();
  assert_eq!(*h1.rect(), Rect { x: 0, y: 0, width: 8, height: 8 });
  assert_eq!(*h2.rect(), Rect { x: 0, y: 0, width: 8, height: 8 });
}

#[test]
fn plane_region_mut_home_mutates_and_reuses_self() {
  let mut p = Plane::<u8>::new(16, 16, 0, 0, 0, 0);
  let mut pr =
    PlaneRegionMut::new(&mut p, Rect { x: 4, y: 4, width: 8, height: 8 });
  {
    let mut h = pr.home();
    assert_eq!(*h.rect(), Rect { x: 0, y: 0, width: 8, height: 8 });
    h[0][0] = 77;
  }
  assert_eq!(pr[0][0], 77);
  pr[0][1] = 88;
  assert_eq!(pr.home()[0][1], 88);
}
