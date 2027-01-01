/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#ifndef SIF_TESTS_VSF_CASES_H
#define SIF_TESTS_VSF_CASES_H

/* Size functions and sets for the file format tests, and their comparison,
 * bit for bit. */

#include "sif/structures/size_function.h"
#include "structures/results_internal.h"

#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

/* Both absent, or both there and the same. */
static inline bool same_array(const void* a, const void* b, size_t bytes) {
  return (!a && !b) || (a && b && memcmp(a, b, bytes) == 0);
}

/* The same keys with the same values, in any order: HDF5 sorts them. */
static inline bool same_meta(
  const sif_size_function_t* a, const sif_size_function_t* b) {
  const uint32_t n = sif_size_function_meta_count(a);
  if (n != sif_size_function_meta_count(b))
    return false;
  for (uint32_t m = 0; m < n; m++) {
    const char* key = sif_size_function_meta_name(a, m);
    const char* text = sif_size_function_meta_string_get(a, key);
    const char* other = sif_size_function_meta_string_get(b, key);
    if (sif_size_function_meta_kind(a, key) !=
          sif_size_function_meta_kind(b, key) ||
        sif_size_function_meta_int_get(a, key) !=
          sif_size_function_meta_int_get(b, key) ||
        sif_size_function_meta_real_get(a, key) !=
          sif_size_function_meta_real_get(b, key) ||
        !text != !other || (text && strcmp(text, other) != 0))
      return false;
  }
  return true;
}

static inline bool same_vsf(
  const sif_size_function_t* a, const sif_size_function_t* b) {
  if (!a || !b || a->n_bins != b->n_bins || a->n_regions != b->n_regions)
    return false;
  const size_t n = a->n_bins;
  return a->units == b->units && a->source == b->source && a->join == b->join &&
         a->n_boxes == b->n_boxes && a->volume == b->volume &&
         a->method == b->method && a->regions_per_side == b->regions_per_side &&
         same_array(a->r_edges, b->r_edges, (n + 1) * sizeof(sif_real)) &&
         same_array(a->r_centres, b->r_centres, n * sizeof(sif_real)) &&
         same_array(a->values, b->values, n * sizeof(sif_real)) &&
         same_array(a->counts, b->counts, n * sizeof(uint64_t)) &&
         same_array(a->poisson_error, b->poisson_error, n * sizeof(sif_real)) &&
         same_array(
           a->effective_volume, b->effective_volume, n * sizeof(sif_real)) &&
         same_array(a->region_counts, b->region_counts,
           a->n_regions * n * sizeof(uint64_t)) &&
         same_array(a->covariance, b->covariance, n * n * sizeof(double)) &&
         same_meta(a, b) && !a->domain == !b->domain &&
         (!a->domain ||
           (a->domain->in_domain == b->domain->in_domain &&
             a->domain->n_bins_outside == b->domain->n_bins_outside &&
             a->domain->nu_origin == b->domain->nu_origin &&
             a->domain->first_step_mass == b->domain->first_step_mass &&
             a->domain->expected_error == b->domain->expected_error &&
             a->domain->emulator_version == b->domain->emulator_version));
}

static inline bool same_set(
  const sif_size_function_set_t* a, const sif_size_function_set_t* b) {
  if (!a || !b || a->n_vsfs != b->n_vsfs ||
      memcmp(a->offsets, b->offsets, (a->n_vsfs + 1) * sizeof(uint32_t)) != 0)
    return false;
  const size_t n = a->offsets[a->n_vsfs];
  for (uint32_t v = 0; v < a->n_vsfs; v++)
    if (!same_vsf(a->size_functions[v], b->size_functions[v]))
      return false;
  return memcmp(a->covariance, b->covariance, n * n * sizeof(double)) == 0;
}

/* Three size functions of 4, 1 and 3 bins, 27 regions; each with the metadata
 * they share, the first and the last with some of their own. */
static inline sif_size_function_set_t* case_set(void) {
  enum { TOTAL = 8, REGIONS = 27 };
  const uint32_t bins[3] = {4, 1, 3};
  sif_size_function_t* j = sif__size_function_joined_alloc(TOTAL, 3, REGIONS);
  j->units = SIF_VSF_UNITS_LN_R;
  j->source = SIF_VSF_SOURCE_BOX;
  j->join = SIF_VSF_JOIN_INVERTED_PHASES;
  j->n_boxes = 2;
  j->volume = 2.0 * 1234.5678901 * 1234.5678901 * 1234.5678901;
  j->method = SIF_VSF_METHOD_JACKKNIFE;
  j->regions_per_side = 3;
  for (int e = 0; e < TOTAL + 3; e++)
    j->r_edges[e] = (sif_real)(5.1 + 1.3 * e);
  for (int i = 0; i < TOTAL; i++) {
    j->r_centres[i] = (sif_real)(5.7 + 1.3 * i);
    j->values[i] = (sif_real)(1.23456789e-5 / (i + 1));
    j->poisson_error[i] = (sif_real)(2.3456789e-7 / (i + 1));
    j->counts[i] = (uint64_t)1 << (30 + i); /* past 32 bits by the end */
    for (int r = 0; r < REGIONS; r++)
      j->region_counts[r * TOTAL + i] = ((uint64_t)1 << 33) + 100 * r + i;
    for (int k = 0; k < TOTAL; k++)
      j->covariance[i * TOTAL + k] = 1e-13 / (3.0 + i + k + 2.0 * abs(i - k));
  }
  if (sif__size_function_reserve_effective_volume(j) == SIF_OK)
    for (int i = 0; i < TOTAL; i++)
      j->effective_volume[i] = (sif_real)(3.21e9 / (i + 1));
  bool ok = sif_size_function_meta_real_set(j, "min_footprint", 0.9) == SIF_OK;
  sif_size_function_set_t* set = sif__size_function_set_split(j, bins, 3);
  sif_size_function_free(j);
  if (!set)
    return NULL;
  sif_size_function_t* const* f = set->size_functions;
  ok = ok &&
       sif_size_function_meta_real_set(f[0], "Threshold", -0.7) == SIF_OK &&
       sif_size_function_meta_int_set(f[0], "n_tracers", (int64_t)1 << 40) ==
         SIF_OK &&
       sif_size_function_meta_real_set(f[2], "threshold", -0.5) == SIF_OK &&
       sif_size_function_meta_string_set(f[2], "vsf1_note", "a long note, to "
         "need more than the one card of a FITS header: 0123456789") == SIF_OK;
  if (ok)
    return set;
  sif_size_function_set_free(set);
  return NULL;
}

/* A model of n bins, with the emulator's report. */
static inline sif_size_function_t* case_model(uint32_t n) {
  sif_size_function_t* m = sif__size_function_alloc(n, false);
  m->source = SIF_VSF_SOURCE_MODEL;
  m->units = SIF_VSF_UNITS_LN_R;
  for (uint32_t i = 0; i < n; i++) {
    m->r_centres[i] = (sif_real)(3.3 * (i + 1));
    m->values[i] = (sif_real)(1e-6 / (i + 3));
  }
  sif__edges_from_centres(m->r_centres, n, m->r_edges);
  const sif_emu_domain_t domain = {
    1, 3, (sif_real)4.567891, (sif_real)1.234e-5, (sif_real)0.00061, 7};
  if (sif__size_function_domain_set(m, &domain) != SIF_OK ||
      sif_size_function_meta_string_set(m, "model", "Vdn") != SIF_OK) {
    sif_size_function_free(m);
    return NULL;
  }
  return m;
}

/* The two size functions v0.7 wrote (tests/data/size_function): a measurement
 * of ten voids in a box of side 100, and an SvdW model per unit R. */
static inline bool is_v07_measured(const sif_size_function_t* f) {
  return f && f->n_bins == 4 && f->units == SIF_VSF_UNITS_LN_R &&
         f->source == SIF_VSF_SOURCE_UNKNOWN && f->n_boxes == 0 &&
         f->volume == 0.0 && f->counts && f->counts[0] == 4 &&
         f->counts[3] == 2 && f->r_edges[0] == (sif_real)5.0 &&
         fabs((double)f->values[0] / 1.1149169e-05 - 1.0) < 1e-6 &&
         f->poisson_error &&
         fabs((double)f->poisson_error[0] / 5.5745845e-06 - 1.0) < 1e-6 &&
         !f->covariance && !f->domain;
}

static inline bool is_v07_model(const sif_size_function_t* f) {
  return f && f->n_bins == 3 && f->units == SIF_VSF_UNITS_R &&
         f->source == SIF_VSF_SOURCE_MODEL && !f->counts && !f->poisson_error &&
         !f->covariance && f->r_centres[1] == (sif_real)10.0;
}

#endif /* SIF_TESTS_VSF_CASES_H */
