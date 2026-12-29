/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file power_spectrum.h
 * @brief Power spectrum of a gridded density field.
 */

#ifndef SIF_MEASURE_POWER_SPECTRUM_H
#define SIF_MEASURE_POWER_SPECTRUM_H

#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/structures/grid.h"
#include "sif/structures/power_spectrum.h"

/** Option of sif_power_spectrum_grid: do not deconvolve the grid's assignment
 * window. */
#define SIF_POWER_SPECTRUM_KEEP_WINDOW (1u << 8)

/**
 * @brief Power spectrum of a density grid over a periodic box.
 *
 * Each bin has the mean P of its modes at their mean k. The shot noise is not
 * subtracted, and is what the grid's particles leave in each bin, or NULL if
 * the grid does not know it. Bins with aliased power are warned about.
 *
 * @param grid Density or density contrast grid; not modified
 * @param k_edges Bin edges, n_bins + 1, increasing, 0 or more, up to the
 * Nyquist wavenumber pi / cell_length; NULL for bins one fundamental mode
 * wide, 2 pi / box_length, centred on its multiples below Nyquist
 * @param n_bins Number of bins, at least 2, each with a mode in it; ignored
 * when k_edges is NULL
 * @param z Redshift of the grid, kept with the result
 * @param units Units of the box: SIF_PK_UNITS_H for Mpc/h,
 * SIF_PK_UNITS_PHYSICAL for Mpc
 * @param opt #SIF_POWER_SPECTRUM_KEEP_WINDOW or 0
 *
 * @return Power spectrum of kind "measured", released with
 * sif_power_spectrum_free, or NULL on invalid input or failure.
 */
SIF_NODISCARD sif_power_spectrum_t* sif_power_spectrum_grid(
  const sif_grid_t* grid, const sif_real* k_edges, uint32_t n_bins, sif_real z,
  sif_pk_units_t units, sif_option opt);

#endif /* SIF_MEASURE_POWER_SPECTRUM_H */
