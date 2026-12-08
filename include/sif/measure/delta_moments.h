/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file delta_moments.h
 * @brief Spectral moments of a gridded density field.
 */

#ifndef SIF_MEASURE_DELTA_MOMENTS_H
#define SIF_MEASURE_DELTA_MOMENTS_H

#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/structures/delta_moments.h"
#include "sif/structures/grid.h"

/**
 * @brief Spectral moments of a density contrast grid.
 *
 * Requires sif_system_init().
 *
 * @param grid Density contrast grid; not modified
 * @param radii Smoothing radii, from 2 cell lengths to half the box
 * @param n_radii Number of radii
 * @param order Highest moment order, at most #SIF_MAX_MOMENT_ORDER
 * @param n_tracers Tracer count, for the shot-noise subtraction; 0 for none
 * @param seed Seed of the phase shuffle; unused without one
 * @param opt SIF_DELTA_SHUFFLE_*, SIF_DELTA_FILTER_*,
 * SIF_DELTA_KEEP_CIC_WINDOW
 *
 * @return Moment set, released with sif_delta_moments_free, or NULL on
 * invalid input or failure.
 */
SIF_NODISCARD sif_delta_moments_t* sif_delta_moments_grid(
  const sif_grid_t* grid, const sif_real* radii, uint32_t n_radii,
  uint8_t order, uint64_t n_tracers, uint64_t seed, sif_option opt);

#endif /* SIF_MEASURE_DELTA_MOMENTS_H */
