/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file variance_kernel.h
 * @brief Variance of the smoothed field and of its slope, as a linear map from
 * a power spectrum.
 */

#ifndef SIF_MODEL_VARIANCE_KERNEL_H
#define SIF_MODEL_VARIANCE_KERNEL_H

#include <stdint.h>

#include "sif/core/macros.h"

/**
 * @brief Linear map from P(k) at fixed nodes to the variance on a radius
 * lattice. Released with sif_variance_kernel_free.
 */
typedef struct {
  /* Nodes P(k) is given at, ascending. */
  uint32_t n_k;
  sif_real* k;

  /* Radius lattice, r_min e^{j dln_r}, ascending. */
  uint32_t n_radii;
  sif_real* radii;
  double dln_r;

  /* SIF_DELTA_FILTER_TOP_HAT or SIF_DELTA_FILTER_GAUSSIAN. */
  sif_option window;

  /* Internal. */
  double* _weights;
} sif_variance_kernel_t;

/**
 * @brief Variance of the smoothed field and of its slope on a kernel's
 * lattice, for one power spectrum. Released with sif_walk_free.
 */
typedef struct {
  /* Radius lattice, ascending. */
  uint32_t n_radii;
  sif_real* radii;

  /* sigma(R) and <(d delta / dS)^2>, S = sigma^2, per lattice radius. */
  sif_real* sigma;
  double* deriv_variance;

  /* Power spectrum at the kernel's nodes, and the window. */
  uint32_t n_k;
  sif_real* k;
  sif_real* pk;
  sif_option window;
} sif_walk_t;

/**
 * @brief Builds a variance kernel.
 *
 * @param k Wavenumber nodes, positive, strictly increasing, at least 4
 * @param n_k Number of nodes
 * @param r_min Smallest lattice radius, positive
 * @param r_max Largest lattice radius; 4 to SIF_COV_MAX_RADII radii in all
 * @param dln_r Lattice spacing in ln R, positive
 * @param opt SIF_DELTA_FILTER_TOP_HAT (default) or SIF_DELTA_FILTER_GAUSSIAN
 *
 * @return Kernel, released with sif_variance_kernel_free, or NULL on invalid
 * input or failed allocation.
 */
SIF_NODISCARD sif_variance_kernel_t* sif_variance_kernel_alloc(
  const sif_real* k, uint32_t n_k, sif_real r_min, sif_real r_max,
  sif_real dln_r, sif_option opt);

/**
 * @brief Releases a kernel. Accepts NULL.
 */
void sif_variance_kernel_free(sif_variance_kernel_t* kernel);

/**
 * @brief Applies a kernel to a power spectrum.
 *
 * @param kernel Variance kernel; not modified
 * @param pk Power spectrum at kernel->k, kernel->n_k values, non-negative
 *
 * @return Walk, released with sif_walk_free, or NULL on invalid input, failed
 * allocation or zero variance at some radius.
 */
SIF_NODISCARD sif_walk_t* sif_walk_pk(
  const sif_variance_kernel_t* kernel, const sif_real* pk);

/**
 * @brief Releases a walk. Accepts NULL.
 */
void sif_walk_free(sif_walk_t* walk);

#endif /* SIF_MODEL_VARIANCE_KERNEL_H */
