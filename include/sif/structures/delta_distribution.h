/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file delta_distribution.h
 * @brief PDF of the smoothed density contrast, per smoothing radius.
 */

#ifndef SIF_STRUCTURES_DELTA_DISTRIBUTION_H
#define SIF_STRUCTURES_DELTA_DISTRIBUTION_H

#include <stdint.h>

#include "sif/core/macros.h"

/**
 * @brief PDF of the smoothed density contrast, one row per radius. Released
 * with sif_delta_distribution_free.
 */
typedef struct {
  uint32_t n_radii;
  uint32_t n_bins;

  /** Samples per row, including those outside the histogram range. */
  uint64_t n_samples;

  /** Smoothing radii. */
  sif_real* radii;
  /** n_bins + 1 bin edges, shared by every row. */
  sif_real* delta_edges;
  /** n_radii * n_bins values, row-major. */
  sif_real* distributions;
} sif_delta_distribution_t;

/**
 * @brief Releases a distribution set. Accepts NULL.
 */
void sif_delta_distribution_free(sif_delta_distribution_t* dist);

#endif /* SIF_STRUCTURES_DELTA_DISTRIBUTION_H */
