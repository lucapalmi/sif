/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file delta_moments.h
 * @brief Spectral moments of the density contrast, per smoothing radius.
 */

#ifndef SIF_STRUCTURES_DELTA_MOMENTS_H
#define SIF_STRUCTURES_DELTA_MOMENTS_H

#include <stdint.h>

#include "sif/core/macros.h"

/** @brief Highest spectral moment order. */
#define SIF_MAX_MOMENT_ORDER 4

/**
 * @brief Spectral moments sigma_0 to sigma_order, per radius. Released with
 * sif_delta_moments_free.
 */
typedef struct {
  uint32_t n_radii;
  /** Highest order. */
  uint8_t order;
  /** order + 1. */
  uint8_t n_moments;

  /** Smoothing radii. */
  sif_real* radii;

  /** n_moments * n_radii values, order-major; read with
   * sif_delta_moments_sigma. */
  sif_real* sigma;

  /** Fraction of each moment from the top half of the k range; as #sigma. */
  sif_real* high_k_fraction;

  /** Start of each order in #sigma, n_moments + 1 entries. */
  uint32_t* offsets;
} sif_delta_moments_t;

/**
 * @brief Releases a moment set. Accepts NULL.
 */
void sif_delta_moments_free(sif_delta_moments_t* moments);

/**
 * @brief sigma_order at every radius.
 *
 * @param moments Moment set
 * @param order Order
 *
 * @return Borrowed pointer to n_radii values, or NULL if not computed.
 */
const sif_real* sif_delta_moments_sigma(
  const sif_delta_moments_t* moments, uint8_t order);

#endif /* SIF_STRUCTURES_DELTA_MOMENTS_H */
