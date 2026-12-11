/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file delta_moments.h
 * @brief Spectral moments and covariance of the smoothed field from a
 * tabulated power spectrum.
 */

#ifndef SIF_MODEL_DELTA_MOMENTS_H
#define SIF_MODEL_DELTA_MOMENTS_H

#include <stddef.h>
#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/structures/delta_moments.h"

/* Largest number of radii a covariance is built over. */
#define SIF_COV_MAX_RADII 4096

/**
 * @brief Index of S(i, j), j <= i, in a packed lower triangle.
 */
#define SIF_COV_INDEX(i, j) ((size_t)(i) * ((size_t)(i) + 1) / 2 + (size_t)(j))

/**
 * @brief Number of entries in a packed lower triangle of n rows.
 */
#define SIF_COV_SIZE(n) ((size_t)(n) * ((size_t)(n) + 1) / 2)

/**
 * @brief Spectral moments from a tabulated power spectrum.
 *
 * @param k Wavenumbers, positive, strictly increasing
 * @param pk Power spectrum at k
 * @param n_points Length of k and pk, at least 2
 * @param radii Smoothing radii, positive
 * @param n_radii Number of radii
 * @param order Highest moment order, at most SIF_MAX_MOMENT_ORDER
 * @param opt SIF_DELTA_FILTER_*
 *
 * @return Moment set, or NULL on invalid input or failure.
 */
SIF_NODISCARD sif_delta_moments_t* sif_delta_moments_pk(const sif_real* k,
  const sif_real* pk, uint32_t n_points, const sif_real* radii,
  uint32_t n_radii, uint8_t order, sif_option opt);

/**
 * @brief R.m.s. density contrast sigma(R) of a tabulated power spectrum.
 *
 * @param k Wavenumbers, positive, strictly increasing
 * @param pk Power spectrum at k
 * @param n_points Length of k and pk, at least 2
 * @param radii Smoothing radii, positive
 * @param n_radii Number of radii
 * @param[out] sigma_out n_radii values
 * @param opt SIF_DELTA_FILTER_TOP_HAT (default) or SIF_DELTA_FILTER_GAUSSIAN
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input; sigma_out is then not
 * written.
 */
SIF_NODISCARD int sif_sigma_pk(const sif_real* k, const sif_real* pk,
  uint32_t n_points, const sif_real* radii, uint32_t n_radii,
  sif_real* sigma_out, sif_option opt);

/**
 * @brief Smoothing radius of a peak height: sigma(R) = abs(delta_linear) / nu.
 *
 * @param k Wavenumbers, positive, strictly increasing
 * @param pk Linear power spectrum at k
 * @param n_points Length of k and pk, at least 2
 * @param delta_linear Linear density contrast, non-zero; only its magnitude is
 * used
 * @param nu Peak heights, positive
 * @param n_nu Length of nu
 * @param radii Radii bracketing the search, positive, strictly increasing, in
 * the inverse units of k; NULL for 200 log-spaced radii from 0.1 to 200
 * @param n_radii Length of radii, at least 2; ignored when radii is NULL
 * @param[out] r_out n_nu radii
 * @param opt SIF_DELTA_FILTER_TOP_HAT (default) or SIF_DELTA_FILTER_GAUSSIAN
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_RANGE if a peak
 * height has no radius in the range, SIF_ERR_ALLOC; r_out is then not written.
 */
SIF_NODISCARD int sif_radius_from_peak_height(const sif_real* k,
  const sif_real* pk, uint32_t n_points, sif_real delta_linear,
  const sif_real* nu, uint32_t n_nu, const sif_real* radii, uint32_t n_radii,
  sif_real* r_out, sif_option opt);

/**
 * @brief Logarithmic slope dln(sigma)/dln(R) of the r.m.s. density contrast.
 *
 * @param k Wavenumbers, positive, strictly increasing
 * @param pk Power spectrum at k
 * @param n_points Length of k and pk, at least 2
 * @param radii Smoothing radii, positive
 * @param n_radii Number of radii
 * @param opt SIF_DELTA_FILTER_*
 *
 * @return n_radii values, released with sif_free_aligned, or NULL on invalid
 * input.
 */
SIF_NODISCARD sif_real* sif_delta_sigma_slope_pk(const sif_real* k,
  const sif_real* pk, uint32_t n_points, const sif_real* radii,
  uint32_t n_radii, sif_option opt);

/**
 * @brief Covariance of the smoothed density field between every pair of radii.
 *
 * @param k Wavenumbers, positive, strictly increasing
 * @param pk Power spectrum at k, non-negative
 * @param n_points Length of k and pk, at least 2
 * @param radii Smoothing radii, positive, at most SIF_COV_MAX_RADII
 * @param n_radii Number of radii
 * @param[out] sigma Optional, n_radii values: sqrt of the diagonal; NULL to
 * skip
 * @param[out] high_k_fraction Optional, n_radii values: fraction of each
 * diagonal element from above k[n_points-1] / 2; NULL to skip
 * @param[out] deriv_variance Optional, n_radii values: <(d delta / dS)^2>,
 * S = sigma^2; NULL to skip
 * @param opt SIF_DELTA_FILTER_TOP_HAT (default) or SIF_DELTA_FILTER_GAUSSIAN
 *
 * @return Packed lower triangle of SIF_COV_SIZE(n_radii) values, S(i, j) at
 * SIF_COV_INDEX(i, j), released with sif_free_aligned, or NULL on invalid
 * input.
 */
SIF_NODISCARD double* sif_delta_covariance_pk(const sif_real* k,
  const sif_real* pk, uint32_t n_points, const sif_real* radii,
  uint32_t n_radii, sif_real* sigma, sif_real* high_k_fraction,
  double* deriv_variance, sif_option opt);

#endif /* SIF_MODEL_DELTA_MOMENTS_H */
