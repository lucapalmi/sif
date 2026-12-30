/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file bbks.h
 * @brief BBKS peak statistics of a Gaussian random field, from its power
 * spectrum.
 */

#ifndef SIF_MODEL_BBKS_H
#define SIF_MODEL_BBKS_H

#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/structures/size_function.h"

/**
 * @brief Differential number density of maxima, per unit volume and unit nu,
 * of the field smoothed with a Gaussian.
 *
 * @param k Wavenumbers, positive, strictly increasing
 * @param pk Linear power spectrum at k
 * @param n_points Length of k and pk, at least 2
 * @param radius Gaussian smoothing radius, positive
 * @param nu Peak heights, in units of sigma(radius)
 * @param n_nu Length of nu
 * @param opt SIF_BBKS_G_FITTED (default) or SIF_BBKS_G_EXACT
 *
 * @return n_nu values, released with sif_free_aligned, or NULL on invalid
 * input.
 */
SIF_NODISCARD sif_real* sif_bbks_number_density_differential(const sif_real* k,
  const sif_real* pk, uint32_t n_points, sif_real radius, const sif_real* nu,
  uint32_t n_nu, sif_option opt);

/**
 * @brief Number density of maxima above a threshold, per radius, of the field
 * smoothed with a Gaussian.
 *
 * @param k Wavenumbers, positive, strictly increasing
 * @param pk Linear power spectrum at k
 * @param n_points Length of k and pk, at least 2
 * @param radii Gaussian smoothing radii, positive
 * @param n_radii Number of radii
 * @param delta Density-contrast threshold; only its magnitude is used
 * @param opt SIF_BBKS_G_FITTED (default) or SIF_BBKS_G_EXACT
 *
 * @return n_radii values, released with sif_free_aligned, or NULL on invalid
 * input.
 */
SIF_NODISCARD sif_real* sif_bbks_number_density_cumulative(const sif_real* k,
  const sif_real* pk, uint32_t n_points, const sif_real* radii,
  uint32_t n_radii, sif_real delta, sif_option opt);

/**
 * @brief BBKS size function, of the field smoothed with a Gaussian.
 *
 * @param k Wavenumbers, positive, strictly increasing
 * @param pk Linear power spectrum at k
 * @param n_points Length of k and pk, at least 2
 * @param radii Gaussian smoothing radii, positive, strictly increasing
 * @param n_radii Number of radii, at least 2
 * @param delta Density-contrast threshold; only its magnitude is used
 * @param opt SIF_VSF_BIN_LN (default) or SIF_VSF_BIN_LINEAR, combined with
 * SIF_BBKS_G_FITTED (default) or SIF_BBKS_G_EXACT
 *
 * @return Size function with n_bins = n_radii, released with
 * sif_size_function_free, or NULL on invalid input.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_bbks(const sif_real* k,
  const sif_real* pk, uint32_t n_points, const sif_real* radii,
  uint32_t n_radii, sif_real delta, sif_option opt);

#endif /* SIF_MODEL_BBKS_H */
