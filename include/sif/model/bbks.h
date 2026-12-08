/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file bbks.h
 * @brief BBKS peak statistics of a Gaussian random field.
 */

#ifndef SIF_MODEL_BBKS_H
#define SIF_MODEL_BBKS_H

#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/structures/delta_moments.h"
#include "sif/structures/size_function.h"

/**
 * @brief Spectral parameter gamma = sigma_1^2 / (sigma_0 sigma_2), per radius.
 *
 * @param moments Spectral moments, order >= 2
 *
 * @return n_radii values, released with sif_free_aligned, or NULL on invalid
 * input. Radii where sigma_0 or sigma_2 vanish hold zero.
 */
SIF_NODISCARD sif_real* sif_bbks_gamma(const sif_delta_moments_t* moments);

/**
 * @brief Coherence scale R_star = sqrt(3) sigma_1 / sigma_2, per radius.
 *
 * @param moments Spectral moments, order >= 2
 *
 * @return n_radii values, released with sif_free_aligned, or NULL on invalid
 * input. Radii where sigma_2 vanishes hold zero.
 */
SIF_NODISCARD sif_real* sif_bbks_r_star(const sif_delta_moments_t* moments);

/**
 * @brief The BBKS G function.
 *
 * @param gamma Spectral parameter, in (0, 1)
 * @param w Peak-height variable, gamma * nu
 * @param opt SIF_BBKS_G_FITTED or SIF_BBKS_G_EXACT
 * @param[out] out G(gamma, w); untouched on error
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input.
 */
SIF_NODISCARD int sif_bbks_g(
  sif_real gamma, sif_real w, sif_option opt, sif_real* out);

/**
 * @brief Differential number density of maxima, per unit volume and unit nu.
 *
 * @param nu Peak heights, in units of sigma_0
 * @param gamma Spectral parameter per entry, in (0, 1)
 * @param r_star Coherence scale per entry, positive
 * @param size Length of the three arrays
 * @param opt SIF_BBKS_G_FITTED or SIF_BBKS_G_EXACT
 *
 * @return size values, released with sif_free_aligned, or NULL on invalid
 * input.
 */
SIF_NODISCARD sif_real* sif_bbks_number_density_differential(const sif_real* nu,
  const sif_real* gamma, const sif_real* r_star, uint32_t size, sif_option opt);

/**
 * @brief Number density of maxima above a threshold, per radius.
 *
 * @param delta Density-contrast threshold; only its magnitude is used
 * @param moments Spectral moments, order >= 2
 * @param opt SIF_BBKS_G_FITTED or SIF_BBKS_G_EXACT
 *
 * @return n_radii values, released with sif_free_aligned, or NULL on invalid
 * input.
 */
SIF_NODISCARD sif_real* sif_bbks_number_density_cumulative(
  sif_real delta, const sif_delta_moments_t* moments, sif_option opt);

/**
 * @brief BBKS size function, evaluated at the moment radii.
 *
 * @param delta Density-contrast threshold; only its magnitude is used
 * @param moments Spectral moments, order >= 2, at least 2 strictly increasing
 * radii
 * @param opt SIF_VSF_BIN_LN (default) or SIF_VSF_BIN_LINEAR, combined with
 * SIF_BBKS_G_FITTED or SIF_BBKS_G_EXACT
 *
 * @return Size function with n_bins = n_radii, released with
 * sif_size_function_free, or NULL on invalid input.
 */
SIF_NODISCARD sif_size_function_t* sif_size_function_bbks(
  sif_real delta, const sif_delta_moments_t* moments, sif_option opt);

#endif /* SIF_MODEL_BBKS_H */
