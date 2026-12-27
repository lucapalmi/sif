/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#ifndef SIF__STRUCTURES_RESULTS_INTERNAL_H
#define SIF__STRUCTURES_RESULTS_INTERNAL_H

/**
 * @file results_internal.h
 * @brief Allocators for the result containers in structures/.
 *
 * Not a public header. The containers are only meaningful once an estimator
 * has filled them in, so the public API exposes the struct and its free and
 * nothing else. But several of them have more than one producer -- a moment
 * set can come from a grid or from a model spectrum -- sitting in different
 * modules, and duplicating the allocator in each is how the two drift apart
 * when a field is added. They live here instead, next to the free that has to
 * match them.
 */

#include "sif/structures/delta_distribution.h"
#include "sif/structures/delta_moments.h"
#include "sif/structures/size_function.h"
#include "utils/meta.h"

#include <stdbool.h>

SIF_NODISCARD sif_delta_moments_t* sif__delta_moments_alloc(
  uint32_t n_radii, uint8_t order);

SIF_NODISCARD sif_delta_distribution_t* sif__delta_distribution_alloc(
  uint32_t n_radii, uint32_t n_bins);

/**
 * @brief Allocates a size function: edges, centres and values, and the counts
 * and Poisson errors if @p measured. All zero, like every other field.
 */
SIF_NODISCARD sif_size_function_t* sif__size_function_alloc(
  uint32_t n_bins, bool measured);

/**
 * @brief Adds the region counts and the covariance, zeroed. The method is the
 * caller's to set.
 */
SIF_NODISCARD int sif__size_function_reserve_covariance(
  sif_size_function_t* vsf, uint32_t n_regions);

/** @brief Adds the effective volumes, zeroed. */
SIF_NODISCARD int sif__size_function_reserve_effective_volume(
  sif_size_function_t* vsf);

/** @brief Records the emulator's domain report, copied. */
SIF_NODISCARD int sif__size_function_domain_set(
  sif_size_function_t* vsf, const sif_emu_domain_t* domain);

/**
 * @brief A set from its size functions laid end to end.
 *
 * One object holding every bin of the set, as the estimator fills it and the
 * file formats store it: n_bins is the total, covariance the full matrix,
 * region_counts one row per region over all the bins, and r_edges the edges
 * of each size function in turn, so n_bins + n_vsfs of them. A metadata key of
 * one size function is numbered from 1, as vsf1_threshold; any other goes to
 * all of them. Not changed.
 *
 * @param joined Size functions end to end, with counts, errors and covariance
 * @param n_bins Bins of each, adding up to joined->n_bins
 * @param n_vsfs Number of size functions
 *
 * @return Set, released with sif_size_function_set_free, or NULL, logged.
 */
SIF_NODISCARD sif_size_function_set_t* sif__size_function_set_split(
  const sif_size_function_t* joined, const uint32_t* n_bins, uint32_t n_vsfs);

/**
 * @brief The reverse of sif__size_function_set_split(). Logs under @p tag and
 * returns NULL if the size functions do not belong together.
 *
 * @param[out] n_bins Bins of each size function, released with free
 */
SIF_NODISCARD sif_size_function_t* sif__size_function_set_joined(
  const char* tag, const sif_size_function_set_t* set, uint32_t** n_bins);

/** @brief The metadata store's owner, for the readers that fill it. */
const sif__meta_owner_t* sif__size_function_meta_owner(void);

/**
 * @brief Finishes a size function read from a file of v0.7 or earlier: units
 * from its options, and the arrays of zeros it had for what was not measured
 * dropped.
 */
void sif__size_function_from_v07(sif_size_function_t* vsf, sif_option options);

/** @brief An empty joined object: r_edges has room for every size function. */
SIF_NODISCARD sif_size_function_t* sif__size_function_joined_alloc(
  uint32_t n_total, uint32_t n_vsfs, uint32_t n_regions);

/* The names of the enums, in files and in Python. NULL for no value; the
 * reverse returns -1 for a name it does not know. */
const char* sif__vsf_units_name(sif_vsf_units_t units);
const char* sif__vsf_source_name(sif_vsf_source_t source);
const char* sif__vsf_join_name(sif_vsf_join_t join);
const char* sif__vsf_method_name(sif_vsf_method_t method);
int sif__vsf_units_parse(const char* name);
int sif__vsf_source_parse(const char* name);
int sif__vsf_join_parse(const char* name);
int sif__vsf_method_parse(const char* name);

/**
 * @brief Reconstructs bin edges from the radii a model was evaluated at.
 *
 * A measured size function is a histogram and its edges are the grid it was
 * binned on. A model is evaluated pointwise, so there is no such grid: the
 * radii are centres and the edges are geometric midpoints, present so the
 * container is complete and plottable rather than because the model
 * integrated over them.
 *
 * @param centres n entries, strictly positive
 * @param n Number of centres, at least 2
 * @param edges Output, n + 1 entries
 */
void sif__edges_from_centres(
  const sif_real* centres, uint32_t n, sif_real* edges);

#endif /* SIF__STRUCTURES_RESULTS_INTERNAL_H */
