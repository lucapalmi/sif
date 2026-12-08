/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file excursion_set.h
 * @brief Excursion-set multiplicity functions: analytic, Monte Carlo and
 * emulated.
 */

#ifndef SIF_MODEL_EXCURSION_SET_H
#define SIF_MODEL_EXCURSION_SET_H

#include <stddef.h>
#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/model/delta_moments.h"
#include "sif/model/variance_kernel.h"

/**
 * @brief Sheth & van de Weygaert multiplicity function f_ln(sigma).
 *
 * @param sigma R.m.s. density contrast, positive
 * @param n Length of sigma
 * @param delta_v Void barrier, negative
 * @param delta_c Collapse barrier, positive
 *
 * @return n values, released with sif_free_aligned, or NULL on invalid input.
 */
SIF_NODISCARD sif_real* sif_svdw_multiplicity_function(
  const sif_real* sigma, uint32_t n, sif_real delta_v, sif_real delta_c);

/**
 * @brief Sheth-Mo-Tormen moving barrier, B = alpha [1 + (beta / sigma)^gamma].
 *
 * @param sigma R.m.s. density contrast, positive
 * @param n Length of sigma
 * @param alpha Amplitude, positive
 * @param beta Scale, in units of sigma, positive
 * @param gamma Slope
 *
 * @return n values, released with sif_free_aligned, or NULL on invalid input.
 */
SIF_NODISCARD sif_real* sif_ep_barrier_smt(const sif_real* sigma, uint32_t n,
  sif_real alpha, sif_real beta, sif_real gamma);

/**
 * @brief First-crossing counts of correlated random walks, per radius.
 *
 * @param radii Smoothing radii, positive, strictly increasing, 2 to
 * SIF_COV_MAX_RADII
 * @param n_radii Number of radii
 * @param cov Covariance between radii, packed lower triangle
 * (sif_delta_covariance_pk)
 * @param barrier Void barrier, n_radii values, positive (crossed upwards)
 * @param collapse Collapse barrier, n_radii values, positive; NULL for a
 * single barrier
 * @param n_paths Number of walks, positive
 * @param seed Random seed
 * @param[out] collapse_counts Optional, n_radii values: walks that reached
 * collapse first; NULL to skip
 * @param opt Reserved; SIF_DEFAULT
 *
 * @return n_radii counts, released with sif_free_aligned, or NULL on invalid
 * input or a failed factorisation.
 */
SIF_NODISCARD uint64_t* sif_ep_first_crossing_counts(const sif_real* radii,
  uint32_t n_radii, const double* cov, const sif_real* barrier,
  const sif_real* collapse, uint64_t n_paths, uint64_t seed,
  uint64_t* collapse_counts, sif_option opt);

/** Rows of sif_ep_first_crossing_joint_counts' output. */
typedef enum {
  /** Single barrier. */
  SIF_EP_JOINT_SINGLE = 0,
  /** Single barrier, every second radius. */
  SIF_EP_JOINT_SINGLE_2H,
  /** Void-in-cloud. */
  SIF_EP_JOINT_VIC,
  /** Void-in-cloud, every second radius. */
  SIF_EP_JOINT_VIC_2H,
  /** Walks that reached collapse first. */
  SIF_EP_JOINT_CLOUD,
  /** Walks that reached collapse first, every second radius. */
  SIF_EP_JOINT_CLOUD_2H,
  SIF_EP_JOINT_ROWS
} sif_ep_joint_row;

/**
 * @brief All first-crossing counts of one walk ensemble (sif_ep_joint_row).
 *
 * @param radii Smoothing radii, positive, strictly increasing, 2 to
 * SIF_COV_MAX_RADII
 * @param n_radii Number of radii
 * @param cov Covariance between radii, packed lower triangle
 * (sif_delta_covariance_pk)
 * @param barrier Void barrier, n_radii values, positive (crossed upwards)
 * @param collapse Collapse barrier, n_radii values, positive; NULL for a
 * single barrier
 * @param n_paths Number of walks, positive
 * @param seed Random seed
 * @param[out] out SIF_EP_JOINT_ROWS rows of n_radii counts, row-major
 * @param opt Reserved; SIF_DEFAULT
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_RANGE on a failed
 * factorisation, SIF_ERR_ALLOC on a failed allocation.
 */
SIF_NODISCARD int sif_ep_first_crossing_joint_counts(const sif_real* radii,
  uint32_t n_radii, const double* cov, const sif_real* barrier,
  const sif_real* collapse, uint64_t n_paths, uint64_t seed, uint64_t* out,
  sif_option opt);

/**
 * @brief Monte Carlo excursion-set multiplicity function, per bin between
 * consecutive radii.
 *
 * @param radii Smoothing radii, positive, strictly increasing, 2 to
 * SIF_COV_MAX_RADII
 * @param n_radii Number of radii
 * @param cov Covariance between radii, packed lower triangle
 * (sif_delta_covariance_pk)
 * @param barrier Void barrier, n_radii values, positive (crossed upwards)
 * @param collapse Collapse barrier, n_radii values, positive; NULL for a
 * single barrier
 * @param n_paths Number of walks, positive
 * @param seed Random seed
 * @param[out] counts Optional, n_radii values: the first-crossing counts;
 * NULL to skip
 * @param opt Reserved; SIF_DEFAULT
 *
 * @return n_radii - 1 values, released with sif_free_aligned, or NULL on
 * invalid input or a failed factorisation.
 */
SIF_NODISCARD sif_real* sif_ep_multiplicity_function(const sif_real* radii,
  uint32_t n_radii, const double* cov, const sif_real* barrier,
  const sif_real* collapse, uint64_t n_paths, uint64_t seed, uint64_t* counts,
  sif_option opt);

/**
 * @brief Domain report of sif_ep_multiplicity_function_emu.
 */
typedef struct {
  /* Non-zero if the call was inside the trained domain. */
  int in_domain;

  /* Bins with an input outside the trained range. */
  uint32_t n_bins_outside;

  /* B / sigma at the largest radius, and the fraction of walks already above
   * the barrier there. */
  sif_real nu_origin;
  sif_real first_step_mass;

  /* Expected relative error. */
  sif_real expected_error;
} sif_emu_domain_t;

/**
 * @brief Emulated excursion-peak multiplicity function.
 *
 * @param walk Walk from sif_walk_pk; not modified
 * @param barrier Void barrier, walk->n_radii values, positive (crossed
 * upwards)
 * @param collapse Collapse barrier, walk->n_radii values, positive; NULL for a
 * single barrier
 * @param radii Output radii, strictly increasing, within the walk's lattice
 * @param n_radii Number of radii: at least 1, or 2 with
 * SIF_EP_EMU_BIN_CENTRES
 * @param[out] domain Optional domain report; NULL to skip
 * @param opt SIF_EP_EMU_AT_RADII (default): density at radii;
 * SIF_EP_EMU_BIN_CENTRES: averages over the bins between consecutive radii
 *
 * @return n_radii values (n_radii - 1 with SIF_EP_EMU_BIN_CENTRES), released
 * with sif_free_aligned, or NULL on invalid input.
 */
SIF_NODISCARD sif_real* sif_ep_multiplicity_function_emu(const sif_walk_t* walk,
  const sif_real* barrier, const sif_real* collapse, const sif_real* radii,
  uint32_t n_radii, sif_emu_domain_t* domain, sif_option opt);

#endif /* SIF_MODEL_EXCURSION_SET_H */
