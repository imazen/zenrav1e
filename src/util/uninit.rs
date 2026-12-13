// Copyright (c) 2019-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use std::mem::MaybeUninit;

/// A write-only slot that accepts an initialized value (`T` or `MaybeUninit<T>`).
pub trait OutputSlot<T>: Sized {
  fn write_val(&mut self, val: T);

  /// # Safety
  ///
  /// The caller must initialize every element written through the returned slice
  /// and never read uninitialized values from it; if `Self` is `T`, writing
  /// uninitialized values into any element is undefined behavior.
  #[cfg(feature = "asm")]
  unsafe fn as_uninit_slice_mut(slice: &mut [Self]) -> &mut [MaybeUninit<T>];
}

impl<T: v_frame::pixel::Coefficient> OutputSlot<T> for T {
  #[inline(always)]
  fn write_val(&mut self, val: T) {
    *self = val;
  }

  #[cfg(feature = "asm")]
  #[inline(always)]
  unsafe fn as_uninit_slice_mut(slice: &mut [Self]) -> &mut [MaybeUninit<T>] {
    // SAFETY: `MaybeUninit<T>` is `#[repr(transparent)]` over `T`.
    unsafe { &mut *(slice as *mut [T] as *mut [MaybeUninit<T>]) }
  }
}

impl<T> OutputSlot<T> for MaybeUninit<T> {
  #[inline(always)]
  fn write_val(&mut self, val: T) {
    self.write(val);
  }

  #[cfg(feature = "asm")]
  #[inline(always)]
  unsafe fn as_uninit_slice_mut(slice: &mut [Self]) -> &mut [MaybeUninit<T>] {
    slice
  }
}

/// Assume all the elements are initialized.
///
/// # Safety
///
/// Every element of `slice` must be initialized. Reading uninitialized memory
/// through the returned `&mut [T]` is undefined behavior.
#[cfg(feature = "asm")]
#[inline(always)]
pub unsafe fn slice_assume_init_mut<T: Copy>(
  slice: &'_ mut [MaybeUninit<T>],
) -> &'_ mut [T] {
  unsafe { &mut *(slice as *mut [MaybeUninit<T>] as *mut [T]) }
}
