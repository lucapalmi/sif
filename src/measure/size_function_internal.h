/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#ifndef SIF__MEASURE_SIZE_FUNCTION_INTERNAL_H
#define SIF__MEASURE_SIZE_FUNCTION_INTERNAL_H

/**
 * @file size_function_internal.h
 * @brief What the size functions of boxes and of surveys do alike with their
 * bins.
 */

#include "sif/structures/size_function.h"

#include <math.h>
#include <stdint.h>

/** @brief SIF_OK if the edges can be binned on; logs why not. */
SIF_NODISCARD int sif__vsf_check_edges(
  const sif_real* edges, uint32_t n_bins, sif_vsf_units_t units);

/** @brief The bin of r, or -1 if it is outside the edges. The last bin is
 * closed, so that a void at the end of the range is not lost. */
static inline int64_t sif__vsf_bin_of(
  const sif_real* edges, uint32_t n_bins, sif_real r) {
  if (!(r >= edges[0] && r <= edges[n_bins]))
    return -1;
  uint32_t lo = 0, hi = n_bins; /* edges[lo] <= r, and r < edges[hi] or last */
  while (hi - lo > 1) {
    const uint32_t mid = lo + (hi - lo) / 2;
    if (r >= edges[mid])
      lo = mid;
    else
      hi = mid;
  }
  return lo;
}

/** @brief Width of the bin from edge[0] to edge[1], in ln R or in R. */
static inline double sif__vsf_bin_width(
  const sif_real* edge, sif_vsf_units_t units) {
  const double lo = (double)edge[0], hi = (double)edge[1];
  return units == SIF_VSF_UNITS_LN_R ? log(hi / lo) : hi - lo;
}

/** @brief Its centre, halfway in ln R or in R. */
static inline sif_real sif__vsf_bin_centre(
  const sif_real* edge, sif_vsf_units_t units) {
  const double lo = (double)edge[0], hi = (double)edge[1];
  return (
    sif_real)(units == SIF_VSF_UNITS_LN_R ? sqrt(lo * hi) : 0.5 * (lo + hi));
}

/** @brief Warns if the n_bins bins from @p first hold no void. */
void sif__vsf_warn_if_empty(const sif_size_function_t* vsf,
  const sif_real* edges, uint32_t first, uint32_t n_bins);

#endif /* SIF__MEASURE_SIZE_FUNCTION_INTERNAL_H */
