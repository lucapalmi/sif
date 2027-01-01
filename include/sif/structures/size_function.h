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

#include <stdbool.h>
#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/core/meta.h"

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

  /** sif_emulator_version() of the library that made the call; 0 if read from
   * a file that does not say. */
  uint32_t emulator_version;
} sif_emu_domain_t;

/** @brief What the values of a size function are per unit of. */
typedef enum {
  SIF_VSF_UNITS_LN_R = 0, /**< ln R: dn/dlnR. */
  SIF_VSF_UNITS_R = 1,    /**< R: dn/dR. */
} sif_vsf_units_t;

/** @brief Where a size function comes from. */
typedef enum {
  SIF_VSF_SOURCE_UNKNOWN = 0, /**< Read from a file that does not say. */
  SIF_VSF_SOURCE_BOX = 1,     /**< Measured in simulation boxes. */
  SIF_VSF_SOURCE_SURVEY = 2,  /**< Measured in a survey. */
  SIF_VSF_SOURCE_MODEL = 3,   /**< A model. */
} sif_vsf_source_t;

/** @brief How boxes, or survey footprints, measured as one volume are
 * related. */
typedef enum {
  SIF_VSF_JOIN_NONE = 0,            /**< A single one. */
  SIF_VSF_JOIN_INDEPENDENT = 1,     /**< Independent realisations. */
  SIF_VSF_JOIN_INVERTED_PHASES = 2, /**< A pair with inverted phases. */
} sif_vsf_join_t;

/** @brief How a covariance was estimated. */
typedef enum {
  SIF_VSF_METHOD_NONE = 0,      /**< No covariance. */
  SIF_VSF_METHOD_JACKKNIFE = 1, /**< Delete-one jackknife over regions. */
} sif_vsf_method_t;

/**
 * @brief Void size function. Released with sif_size_function_free.
 */
typedef struct {
  uint32_t n_bins;
  sif_vsf_units_t units;
  sif_vsf_source_t source;

  sif_vsf_join_t join;
  /** Boxes or survey footprints measured, 1 if not joined; 0 for a model or if
   * unknown. */
  uint32_t n_boxes;
  /** Total volume of the boxes; 0 if not from boxes or unknown. */
  double volume;

  /** Bin edges, n_bins + 1. */
  sif_real* r_edges;
  /** Bin centres. */
  sif_real* r_centres;
  /** Number density per bin, per unit of #units. */
  sif_real* values;
  /** Void count per bin; NULL for a model. */
  uint64_t* counts;
  /** Poisson error of #values; NULL for a model. */
  sif_real* poisson_error;
  /** Survey volume a void of each bin could be centred in, averaged over the
   * bin; NULL if not from a survey. */
  sif_real* effective_volume;

  /** SIF_VSF_METHOD_NONE without a covariance; the fields up to #covariance
   * are then 0 or NULL. */
  sif_vsf_method_t method;
  /** Regions along each side of a box; 0 for a survey. */
  uint32_t regions_per_side;
  /** Regions the covariance was estimated from. */
  uint32_t n_regions;
  /** Void count per region and bin, n_regions x n_bins. */
  uint64_t* region_counts;
  /** Covariance of #values, n_bins x n_bins. */
  double* covariance;

  /** The emulator's domain report; NULL without the emulator. */
  sif_emu_domain_t* domain;

  /** Internal storage of the metadata. */
  sif_meta_t _meta;
} sif_size_function_t;

/**
 * @brief Size functions measured on the same boxes, with the covariance of all
 * their bins. Released with sif_size_function_set_free.
 */
typedef struct {
  uint32_t n_vsfs;
  /** The size functions, each with the covariance of its own bins; owned by
   * the set. */
  sif_size_function_t** size_functions;
  /** First row of each size function in #covariance, n_vsfs + 1; the last is
   * the number of rows. */
  uint32_t* offsets;
  /** Covariance of all bins, offsets[n_vsfs] x offsets[n_vsfs]. */
  double* covariance;
} sif_size_function_set_t;

/**
 * @brief Releases a size function. Accepts NULL.
 */
void sif_size_function_free(sif_size_function_t* vsf);

/**
 * @brief Releases a set and its size functions. Accepts NULL.
 */
void sif_size_function_set_free(sif_size_function_set_t* set);

/**
 * @brief Error of each bin from the covariance: the square root of its
 * diagonal.
 *
 * @param vsf Size function with a covariance
 * @param[out] error n_bins values
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input.
 */
SIF_NODISCARD int sif_size_function_covariance_error(
  const sif_size_function_t* vsf, sif_real* error);

/**
 * @brief Inverse of the covariance between the chosen bins.
 *
 * @param vsf Size function with a covariance
 * @param bins Indices of the bins, each at most once; NULL for all of them
 * @param n_bins Number of bins chosen; vsf->n_bins if bins is NULL
 * @param hartlap Whether to multiply the inverse by the correction of Hartlap
 * et al. (2007), (n_regions - n_bins - 2) / (n_regions - 1)
 * @param[out] inverse n_bins x n_bins, in the order of bins
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input or too few regions,
 * SIF_ERR_RANGE if the covariance cannot be inverted, SIF_ERR_ALLOC on a
 * failed allocation.
 */
SIF_NODISCARD int sif_size_function_inverse_covariance(
  const sif_size_function_t* vsf, const uint32_t* bins, uint32_t n_bins,
  bool hartlap, double* inverse);

/**
 * @brief Covariance between the bins of two size functions of a set.
 *
 * @param set Set
 * @param row Index of the size function along the rows
 * @param column Index of the size function along the columns
 * @param[out] covariance One row per bin of row, one column per bin of column
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input.
 */
SIF_NODISCARD int sif_size_function_set_cross_covariance(
  const sif_size_function_set_t* set, uint32_t row, uint32_t column,
  double* covariance);

/**
 * @brief sif_size_function_inverse_covariance() for the bins of a set.
 *
 * @param set Set
 * @param bins Rows of the set's covariance, each at most once; NULL for all of
 * them
 * @param n_bins Number of bins chosen; the number of rows if bins is NULL
 * @param hartlap Whether to multiply the inverse by the correction of Hartlap
 * et al. (2007), (n_regions - n_bins - 2) / (n_regions - 1)
 * @param[out] inverse n_bins x n_bins, in the order of bins
 *
 * @return As sif_size_function_inverse_covariance().
 */
SIF_NODISCARD int sif_size_function_set_inverse_covariance(
  const sif_size_function_set_t* set, const uint32_t* bins, uint32_t n_bins,
  bool hartlap, double* inverse);

/**
 * @brief Number density in a bin.
 *
 * @param vsf Size function
 * @param bin_idx Bin index, below n_bins (not checked)
 */
static inline sif_real sif_size_function_get(
  const sif_size_function_t* vsf, uint32_t bin_idx) {
  SIF_ASSERT(bin_idx < vsf->n_bins);
  return vsf->values[bin_idx];
}

/**
 * @defgroup size_function_meta Metadata
 * @brief Named values of a size function, kept by every writer and reader.
 * Keys are identifiers of at most 64 characters, case-insensitive.
 * @{
 */

/**
 * @brief Sets an integer value.
 *
 * @param vsf Size function
 * @param key Key
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
int sif_size_function_meta_int_set(
  sif_size_function_t* vsf, const char* key, int64_t value);

/**
 * @brief Sets a real value, finite.
 *
 * @param vsf Size function
 * @param key Key
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
int sif_size_function_meta_real_set(
  sif_size_function_t* vsf, const char* key, double value);

/**
 * @brief Sets a string value, without newlines or double quotes.
 *
 * @param vsf Size function
 * @param key Key
 * @param value Value
 *
 * @return SIF_OK, SIF_ERR_INVALID on invalid input, SIF_ERR_ALLOC on a failed
 * allocation.
 */
int sif_size_function_meta_string_set(
  sif_size_function_t* vsf, const char* key, const char* value);

/**
 * @brief Removes a key.
 *
 * @param vsf Size function
 * @param key Key
 *
 * @return SIF_OK, or SIF_ERR_INVALID on invalid input.
 */
int sif_size_function_meta_remove(sif_size_function_t* vsf, const char* key);

/**
 * @brief Type of a key's value, or #SIF_META_MISSING.
 *
 * @param vsf Size function
 * @param key Key
 */
sif_meta_kind_t sif_size_function_meta_kind(
  const sif_size_function_t* vsf, const char* key);

/**
 * @brief Integer value; 0 if missing or of another type.
 *
 * @param vsf Size function
 * @param key Key
 */
int64_t sif_size_function_meta_int_get(
  const sif_size_function_t* vsf, const char* key);

/**
 * @brief Integer or real value; 0 if missing or a string.
 *
 * @param vsf Size function
 * @param key Key
 */
double sif_size_function_meta_real_get(
  const sif_size_function_t* vsf, const char* key);

/**
 * @brief String value, owned by the size function; NULL if missing or of
 * another type.
 *
 * @param vsf Size function
 * @param key Key
 */
const char* sif_size_function_meta_string_get(
  const sif_size_function_t* vsf, const char* key);

/**
 * @brief Number of keys.
 *
 * @param vsf Size function
 */
uint32_t sif_size_function_meta_count(const sif_size_function_t* vsf);

/**
 * @brief Name of a key, in insertion order, owned by the size function; NULL
 * past the end.
 *
 * @param vsf Size function
 * @param index Key index
 */
const char* sif_size_function_meta_name(
  const sif_size_function_t* vsf, uint32_t index);

/** @} */

#endif /* SIF_STRUCTURES_SIZE_FUNCTION_H */
