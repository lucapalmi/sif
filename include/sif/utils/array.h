/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file array.h
 * @brief Constructors and reductions for sif_real arrays; results are freed
 * with sif_free_aligned().
 */

#ifndef SIF_UTILS_ARRAY_H
#define SIF_UTILS_ARRAY_H

#include "sif/core/macros.h"
#include <stdint.h>

/* --- construction --- */

/**
 * @brief Array of @p size zeros. Equivalent to `np.zeros`.
 * @return Owned array, or NULL on failure or if @p size is 0.
 */
SIF_NODISCARD sif_real* sif_array_zeros(uint64_t size);

/**
 * @brief Array of @p size ones. Equivalent to `np.ones`.
 * @return Owned array, or NULL on failure or if @p size is 0.
 */
SIF_NODISCARD sif_real* sif_array_ones(uint64_t size);

/**
 * @brief Array of @p size copies of @p fill_value. Equivalent to `np.full`.
 * @return Owned array, or NULL on failure or if @p size is 0.
 */
SIF_NODISCARD sif_real* sif_array_full(uint64_t size, sif_real fill_value);

/* --- ranges --- */

/**
 * @brief Evenly spaced values over [@p start, @p stop]. Equivalent to
 * `np.linspace`.
 * @return Owned array of @p num elements, or NULL on failure.
 */
SIF_NODISCARD sif_real* sif_array_linspace(
  sif_real start, sif_real stop, uint64_t num);

/**
 * @brief Evenly spaced values over [@p start, @p stop). Equivalent to
 * `np.arange`.
 *
 * @param start First value.
 * @param stop Exclusive bound.
 * @param step Spacing, non-zero.
 * @param out_size Receives the number of elements.
 * @return Owned array, or NULL for an empty range, a zero step or on failure.
 */
SIF_NODISCARD sif_real* sif_array_arange(
  sif_real start, sif_real stop, sif_real step, uint64_t* out_size);

/**
 * @brief Values from `base^start` to `base^stop`, evenly spaced in the
 * exponent. Equivalent to `np.logspace`.
 * @return Owned array of @p num elements, or NULL on failure.
 */
SIF_NODISCARD sif_real* sif_array_logspace(
  sif_real start, sif_real stop, uint64_t num, sif_real base);

/* --- reductions --- */

/**
 * @brief Sum of the elements, accumulated in double.
 * @return The sum; 0 for an empty or NULL array.
 */
SIF_NODISCARD sif_real sif_array_sum(const sif_real* arr, uint64_t size);

/**
 * @brief Smallest element.
 * @return The minimum; 0 for an empty or NULL array.
 */
SIF_NODISCARD sif_real sif_array_min(const sif_real* arr, uint64_t size);

/**
 * @brief Largest element.
 * @return The maximum; 0 for an empty or NULL array.
 */
SIF_NODISCARD sif_real sif_array_max(const sif_real* arr, uint64_t size);

#endif /* SIF_UTILS_ARRAY_H */
