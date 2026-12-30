/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#ifndef SIF__MEASURE_DELTA_COMMON_H
#define SIF__MEASURE_DELTA_COMMON_H

/**
 * @file delta_common.h
 * @brief What the density-field estimators check and prepare: radii, options
 * and the spectrum. Private to the library.
 */

#include "math/fft.h"
#include "sif/core/macros.h"
#include "sif/structures/grid.h"

/** @brief Log tag of the density-field estimators. */
#define SIF__DELTA_TAG "measure.delta"

/** @brief Below this many cells per radius the k-space window is aliased badly
 *  enough that the result is grid artefacts rather than field. */
#define SIF__DELTA_MIN_CELLS_PER_RADIUS 2.0

/**
 * @brief Validates radii against the grid resolution and the box size.
 *
 * A radius below a couple of cells is not a smaller measurement, it is a
 * different (wrong) one, so this fails rather than returning a plausible
 * looking answer.
 *
 * @return SIF_OK or SIF_ERR_INVALID
 */
int sif__delta_validate_radii(
  const sif_grid_t* grid, const sif_real* radii, uint32_t n_radii);

/**
 * @brief Resolves the smoothing window selected in the options bitmask.
 */
sif_filter_type_t sif__delta_filter(sif_option opt);

/**
 * @brief Validates the options bitmask.
 *
 * @return SIF_OK or SIF_ERR_INVALID
 */
int sif__delta_validate_options(sif_option opt);

/**
 * @brief Builds the spectrum the estimators work from.
 *
 * Allocates a workspace, runs the forward transform, deconvolves the CIC
 * assignment window unless asked not to, and applies the phase shuffle. The
 * shuffle is a pure function of (seed, n_cells), so the same seed always yields
 * the same surrogate.
 *
 * The backward stage is *not* initialised.
 *
 * @return The workspace, owned by the caller, or NULL on failure.
 */
SIF_NODISCARD sif_fft_workspace_t* sif__delta_prepare_spectrum(
  const sif_grid_t* grid, uint64_t seed, sif_option opt);

#endif /* SIF__MEASURE_DELTA_COMMON_H */
