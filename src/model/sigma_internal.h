/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#ifndef SIF__MODEL_SIGMA_INTERNAL_H
#define SIF__MODEL_SIGMA_INTERNAL_H

/**
 * @file sigma_internal.h
 * @brief Integrals of a tabulated P(k), shared by sigma(R) and the BBKS
 * models. Private to the library.
 */

#include "sif/core/macros.h"

#include <stdbool.h>
#include <stdint.h>

/** @brief Most integrals sif__pk_integrals() computes: sigma_0 to sigma_2. */
#define SIF__PK_MAX_INTEGRALS 3

/** @brief Fraction of an integral from the top half of the table's k range
 * past which the table is reported as too short. */
#define SIF__PK_HIGH_K_WARN_LEVEL 0.1

/**
 * @brief Checks that a P(k) table can be integrated: at least 2 points, k
 * positive and strictly increasing.
 *
 * @return SIF_OK, or SIF_ERR_INVALID, logged.
 */
SIF_NODISCARD int sif__pk_validate(
  const sif_real* k, const sif_real* pk, uint32_t n_points);

/**
 * @brief Integrals of k^(2j+2) P(k) W^2(kR) dk for j < n_integrals.
 *
 * A trapezoid in log k. sigma_j^2 is integral j over 2 pi^2.
 *
 * @param k Wavenumbers, as sif__pk_validate() accepts them
 * @param pk Power spectrum at k
 * @param n_points Length of k and pk
 * @param gaussian Gaussian window if true, top-hat otherwise
 * @param R Smoothing radius
 * @param n_integrals Number of integrals, at most SIF__PK_MAX_INTEGRALS
 * @param[out] total n_integrals values
 * @param[out] high n_integrals values: the part from above half the last k
 */
void sif__pk_integrals(const sif_real* k, const sif_real* pk, uint32_t n_points,
  bool gaussian, double R, uint8_t n_integrals, double* total, double* high);

#endif /* SIF__MODEL_SIGMA_INTERNAL_H */
