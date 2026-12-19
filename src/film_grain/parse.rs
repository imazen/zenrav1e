// Copyright (c) 2022-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use std::str::FromStr;

use arrayvec::ArrayVec;
use nom::{
  Err as NomErr, IResult, Parser,
  branch::alt,
  bytes::complete::tag,
  character::complete::{
    char, digit1, line_ending, multispace0, multispace1, space0, space1,
  },
  combinator::{eof, opt, recognize},
  error::{Error, ErrorKind},
  multi::{many1, separated_list0, separated_list1},
  sequence::{delimited, preceded},
};
use whereat::{At, at};

use super::GrainTableSegment;

/// An invalid field or record in a `filmgrn1` table.
#[derive(Debug, thiserror::Error)]
#[error("invalid film grain table at byte {offset}")]
#[non_exhaustive]
pub struct GrainTableParseError {
  offset: usize,
}

/// Parses the `filmgrn1` text format used by aomenc, rav1e and SVT-AV1.
///
/// Each `E` record supplies the timestamp range and seed. Records with
/// grain enabled also carry a `p` row, three scaling-point rows and three
/// autoregressive coefficient rows. Records with grain disabled are omitted.
///
/// # Errors
///
/// Returns an error for an invalid header, a table with no valid records,
/// or out-of-range parameters in a record.
pub fn parse_grain_table(
  input: &str,
) -> Result<Vec<GrainTableSegment>, At<GrainTableParseError>> {
  let mut parser = preceded(
    delimited(multispace0, tag("filmgrn1"), line_ending),
    many1(grain_table_segment),
  );
  let (_, segments) = parser.parse(input).map_err(|error| {
    let offset = match error {
      NomErr::Error(error) | NomErr::Failure(error) => {
        error.input.as_ptr().addr() - input.as_ptr().addr()
      }
      NomErr::Incomplete(_) => input.len(),
    };
    at!(GrainTableParseError { offset })
  })?;
  Ok(segments.into_iter().flatten().collect())
}

fn line<'a, Output>(
  parser: impl Parser<&'a str, Output = Output, Error = Error<&'a str>>,
) -> impl Parser<&'a str, Output = Output, Error = Error<&'a str>> {
  delimited(multispace0, parser, alt((line_ending, eof)))
}

fn unsigned_fields<'a>(
  input: &'a str, name: &'static str,
) -> IResult<&'a str, Vec<&'a str>> {
  line(preceded(tag(name), preceded(space1, separated_list1(space1, digit1))))
    .parse(input)
}

fn fields<'a, const N: usize>(
  input: &'a str, name: &'static str,
) -> IResult<&'a str, [&'a str; N]> {
  let (rest, values) = unsigned_fields(input, name)?;
  let values =
    values.try_into().map_err(|_| invalid(input, ErrorKind::Count))?;
  Ok((rest, values))
}

fn number<T: FromStr>(input: &str) -> Result<T, NomErr<Error<&str>>> {
  input.parse().map_err(|_| invalid(input, ErrorKind::Digit))
}

fn invalid(input: &str, kind: ErrorKind) -> NomErr<Error<&str>> {
  NomErr::Failure(Error::new(input, kind))
}

fn grain_table_segment(
  input: &str,
) -> IResult<&str, Option<GrainTableSegment>> {
  let (input, [start, end, apply, seed, _dynamic]) = fields(input, "E")?;
  let start_time = number(start)?;
  let end_time = number(end)?;
  let random_seed = number(seed)?;
  if end_time < start_time {
    return Err(invalid(end, ErrorKind::Verify));
  }
  if number::<u8>(apply)? == 0 {
    return Ok((input, None));
  }

  let (
    input,
    [
      lag,
      shift,
      grain,
      scaling,
      luma,
      overlap,
      cb,
      cb_luma,
      cb_off,
      cr,
      cr_luma,
      cr_off,
    ],
  ) = fields(input, "p")?;
  let ar_coeff_lag: u8 = number(lag)?;
  let ar_coeff_shift = number(shift)?;
  let scaling_shift = number(scaling)?;
  if ar_coeff_lag > 3
    || !(6..=9).contains(&ar_coeff_shift)
    || !(8..=11).contains(&scaling_shift)
  {
    return Err(invalid(lag, ErrorKind::Verify));
  }

  let (input, scaling_points_y) = scaling_points(input, "sY")?;
  let (input, scaling_points_cb) = scaling_points(input, "sCb")?;
  let (input, scaling_points_cr) = scaling_points(input, "sCr")?;
  let lag = usize::from(ar_coeff_lag);
  let count = 2 * lag * (lag + 1);
  let (input, ar_coeffs_y) = coefficients(input, "cY", count)?;
  let (input, ar_coeffs_cb) = coefficients(input, "cCb", count + 1)?;
  let (input, ar_coeffs_cr) = coefficients(input, "cCr", count + 1)?;

  Ok((
    input,
    Some(GrainTableSegment {
      start_time,
      end_time,
      scaling_points_y,
      scaling_points_cb,
      scaling_points_cr,
      scaling_shift,
      ar_coeff_lag,
      ar_coeffs_y,
      ar_coeffs_cb,
      ar_coeffs_cr,
      ar_coeff_shift,
      cb_mult: number(cb)?,
      cb_luma_mult: number(cb_luma)?,
      cb_offset: number(cb_off)?,
      cr_mult: number(cr)?,
      cr_luma_mult: number(cr_luma)?,
      cr_offset: number(cr_off)?,
      overlap_flag: number::<u8>(overlap)? > 0,
      chroma_scaling_from_luma: number::<u8>(luma)? > 0,
      grain_scale_shift: number(grain)?,
      random_seed,
    }),
  ))
}

fn scaling_points<'a, const N: usize>(
  input: &'a str, name: &'static str,
) -> IResult<&'a str, ArrayVec<[u8; 2], N>> {
  let (rest, values) = unsigned_fields(input, name)?;
  let count = usize::from(number::<u8>(values[0])?);
  if count > N || values.len() != 2 * count + 1 {
    return Err(invalid(input, ErrorKind::Count));
  }
  let mut points = ArrayVec::new();
  for &[x, y] in values[1..].as_chunks::<2>().0 {
    points.push([number(x)?, number(y)?]);
  }
  Ok((rest, points))
}

fn integer(input: &str) -> IResult<&str, &str> {
  recognize(preceded(opt(char('-')), digit1)).parse(input)
}

fn coefficients<'a, const N: usize>(
  input: &'a str, name: &'static str, count: usize,
) -> IResult<&'a str, ArrayVec<i8, N>> {
  // The luma coefficient row may be empty. Chroma always carries one
  // additional coefficient for the contribution from luma.
  let (rest, values) = if name == "cY" {
    line(preceded(
      tag(name),
      preceded(space0, separated_list0(multispace1, integer)),
    ))
    .parse(input)?
  } else {
    line(preceded(
      tag(name),
      preceded(space1, separated_list1(multispace1, integer)),
    ))
    .parse(input)?
  };
  if values.len() != count || count > N {
    return Err(invalid(input, ErrorKind::Count));
  }
  let values =
    values.into_iter().map(number).collect::<Result<ArrayVec<i8, N>, _>>()?;
  Ok((rest, values))
}

#[cfg(test)]
#[path = "parse_tests.rs"]
mod tests;
