/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file size_function.h
 * @brief Void size function: number density of voids per radius bin, measured
 * or modelled.
 */

#ifndef SIF_STRUCTURES_SIZE_FUNCTION_H
#define SIF_STRUCTURES_SIZE_FUNCTION_H

#include <stdint.h>

#include "sif/core/macros.h"

/**
 * @brief Domain report of the excursion-peak emulator.
 */
typedef struct {
  /** Non-zero if the call was inside the trained domain. */
  int in_domain;

  /** Bins with an input outside the trained range. */
  uint32_t n_bins_outside;

  /** B / sigma at the largest radius, and the fraction of walks already above
   * the barrier there. */
  sif_real nu_origin;
  sif_real first_step_mass;

  /** Expected relative error. */
  sif_real expected_error;
} sif_emu_domain_t;

/**
 * @brief Void size function. Released with sif_size_function_free.
 */
typedef struct {
  uint32_t n_bins;
  /** Options, including SIF_VSF_BIN_LN or SIF_VSF_BIN_LINEAR. */
  sif_option options;

  /** Lower edge of the first bin. */
  sif_real r_min;
  /** Upper edge of the last bin. */
  sif_real r_max;

  /** Bin edges, n_bins + 1. */
  sif_real* r_edges;
  /** Bin centres. */
  sif_real* r_centres;

  /** Void count per bin; zero for a model. */
  uint64_t* counts;
  /** Number density per bin, per unit ln R or R. */
  sif_real* vsf;
  /** Poisson error of #vsf; zero for a model. */
  sif_real* err;

  /** Non-zero for a model whose multiplicity came from the emulator. */
  int has_domain;
  /** The emulator's domain report, when #has_domain. */
  sif_emu_domain_t domain;
} sif_size_function_t;

/** @brief Closed radius interval. */
typedef struct {
  sif_real min;
  sif_real max;
} sif_interval_t;

/**
 * @brief Releases a size function. Accepts NULL.
 */
void sif_size_function_free(sif_size_function_t* vsf);

/**
 * @brief Number density in a bin.
 *
 * @param vsf Size function
 * @param bin_idx Bin index, below n_bins (not checked)
 */
static inline sif_real sif_size_function_get(
  const sif_size_function_t* vsf, uint32_t bin_idx) {
  SIF_ASSERT(bin_idx < vsf->n_bins);
  return vsf->vsf[bin_idx];
}

#endif /* SIF_STRUCTURES_SIZE_FUNCTION_H */
