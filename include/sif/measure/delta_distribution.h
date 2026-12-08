/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file delta_distribution.h
 * @brief One-point PDF of the smoothed density contrast.
 */

#ifndef SIF_MEASURE_DELTA_DISTRIBUTION_H
#define SIF_MEASURE_DELTA_DISTRIBUTION_H

#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/structures/delta_distribution.h"
#include "sif/structures/grid.h"

/**
 * @brief PDF of the smoothed density contrast of a grid.
 *
 * Requires sif_system_init().
 *
 * @param grid Density contrast grid; not modified
 * @param radii Smoothing radii, from 2 cell lengths to half the box
 * @param n_radii Number of radii
 * @param n_bins Histogram bins per radius
 * @param delta_bounds Histogram range, {min, max}
 * @param seed Seed of the phase shuffle; unused without one
 * @param opt SIF_DELTA_SHUFFLE_*, SIF_DELTA_FILTER_*,
 * SIF_DELTA_KEEP_CIC_WINDOW
 *
 * @return Distribution, released with sif_delta_distribution_free, or NULL on
 * invalid input or failure.
 */
SIF_NODISCARD sif_delta_distribution_t* sif_delta_distribution_grid(
  const sif_grid_t* grid, const sif_real* radii, uint32_t n_radii,
  uint32_t n_bins, const sif_real delta_bounds[2], uint64_t seed,
  sif_option opt);

#endif /* SIF_MEASURE_DELTA_DISTRIBUTION_H */
