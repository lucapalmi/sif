/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file spherical_finder.h
 * @brief Spherical void finder with radii from a fixed ladder.
 */

#ifndef SIF_FINDER_SPHERICAL_FINDER_H
#define SIF_FINDER_SPHERICAL_FINDER_H

#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/grid.h"

/**
 * @brief Spherical void finder on a periodic box.
 *
 * Requires sif_system_init().
 *
 * @param grid Density contrast grid; smoothed in place and restored
 * (grid->values may move)
 * @param radii Radius ladder, positive
 * @param n_radii Number of radii
 * @param threshold Density contrast threshold, in (-1, 0)
 * @param overlap_fraction Allowed overlap, as a fraction of the smaller
 * radius, in [0, 1]
 * @param opt SIF_FINDER_CONSUME_GRID, SIF_FINDER_KEEP_CIC_WINDOW
 *
 * @return Catalogue, released with sif_catalogue_free, or NULL on invalid
 * input or failure.
 */
SIF_NODISCARD sif_catalogue_t* sif_finder_spherical(sif_grid_t* grid,
  const sif_real* radii, uint32_t n_radii, sif_real threshold,
  sif_real overlap_fraction, sif_option opt);

#endif /* SIF_FINDER_SPHERICAL_FINDER_H */
