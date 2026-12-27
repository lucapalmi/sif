/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/structures/size_function.h"

#include "results_internal.h"
#include "sif/utils/logger.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAG "structures.size_function"

/* --- one size function --- */

/*
 * One container for two quite different things: a histogram of a catalogue,
 * and a model evaluated pointwise.
 *
 * They share it because everything downstream -- files, plotting, the Python
 * view -- wants one shape. What a model does not have, counts and their
 * Poisson error, is absent rather than zero: a zero error would read as a
 * perfect measurement.
 */
sif_size_function_t* sif__size_function_alloc(uint32_t n_bins, bool measured) {

  sif_size_function_t* vsf = calloc(1, sizeof(sif_size_function_t));
  if (!vsf) {
    SIF_LOG_ERROR(TAG, "failed to allocate the VSF struct");
    return NULL;
  }

  vsf->n_bins = n_bins;

  /* Plain calloc, not the aligned allocator the bulk arrays use: these are a
   * handful of values per bin, read once at the end of a run and never in a
   * vectorised loop, so a cache-line-aligned arena would buy nothing and cost
   * a second free convention in the public API. */
  vsf->r_edges = calloc((size_t)n_bins + 1, sizeof(sif_real));
  vsf->r_centres = calloc(n_bins, sizeof(sif_real));
  vsf->values = calloc(n_bins, sizeof(sif_real));
  if (measured) {
    vsf->counts = calloc(n_bins, sizeof(uint64_t));
    vsf->poisson_error = calloc(n_bins, sizeof(sif_real));
  }

  if (!vsf->r_edges || !vsf->r_centres || !vsf->values ||
      (measured && (!vsf->counts || !vsf->poisson_error))) {
    SIF_LOG_ERROR(TAG, "failed to allocate the VSF arrays");
    sif_size_function_free(vsf);
    return NULL;
  }

  return vsf;
}

int sif__size_function_reserve_covariance(
  sif_size_function_t* vsf, uint32_t n_regions) {
  const size_t b = vsf->n_bins;
  uint64_t* counts = calloc((size_t)n_regions * b, sizeof(uint64_t));
  double* covariance = calloc(b * b, sizeof(double));
  if (!counts || !covariance) {
    SIF_LOG_ERROR(
      TAG, "failed to allocate a covariance of %u bins", vsf->n_bins);
    free(counts);
    free(covariance);
    return SIF_ERR_ALLOC;
  }
  free(vsf->region_counts);
  free(vsf->covariance);
  vsf->region_counts = counts;
  vsf->covariance = covariance;
  vsf->n_regions = n_regions;
  return SIF_OK;
}

int sif__size_function_reserve_effective_volume(sif_size_function_t* vsf) {
  if (!vsf->effective_volume)
    vsf->effective_volume = calloc(vsf->n_bins, sizeof(sif_real));
  if (!vsf->effective_volume) {
    SIF_LOG_ERROR(TAG, "failed to allocate the effective volumes");
    return SIF_ERR_ALLOC;
  }
  return SIF_OK;
}

int sif__size_function_domain_set(
  sif_size_function_t* vsf, const sif_emu_domain_t* domain) {
  if (!vsf->domain)
    vsf->domain = malloc(sizeof(*vsf->domain));
  if (!vsf->domain) {
    SIF_LOG_ERROR(TAG, "failed to allocate the domain report");
    return SIF_ERR_ALLOC;
  }
  *vsf->domain = *domain;
  return SIF_OK;
}

void sif_size_function_free(sif_size_function_t* vsf) {
  if (!vsf)
    return;

  free(vsf->r_edges);
  free(vsf->r_centres);
  free(vsf->values);
  free(vsf->counts);
  free(vsf->poisson_error);
  free(vsf->effective_volume);
  free(vsf->region_counts);
  free(vsf->covariance);
  free(vsf->domain);
  sif__meta_clear(&vsf->_meta);
  free(vsf);
}

int sif_size_function_covariance_error(
  const sif_size_function_t* vsf, sif_real* error) {
  if (!vsf || !error || !vsf->covariance) {
    SIF_LOG_ERROR(TAG, "%s",
      !vsf || !error ? "covariance error: NULL argument"
                     : "covariance error: the size function has no covariance");
    return SIF_ERR_INVALID;
  }
  const size_t b = vsf->n_bins;
  for (size_t i = 0; i < b; i++)
    error[i] = (sif_real)sqrt(vsf->covariance[i * b + i]);
  return SIF_OK;
}

/* --- metadata --- */

/* What the files say of a size function themselves: HDF5's attributes, then
 * the FITS keywords spelled otherwise. */
static const char* const RESERVED[] = {"n_bins", "n_vsfs", "units", "source",
  "join", "n_boxes", "volume", "method", "regions_per_side", "n_regions",
  "emulator_in_domain", "emulator_n_bins_outside", "emulator_nu_origin",
  "emulator_first_step_mass", "emulator_expected_error", "r_min", "r_max",
  "options", "binning", "reg_side", "n_region", "emu_in", "emu_nout", "emu_nu",
  "emu_mass", "emu_err", NULL};

static bool meta_reserved(const char* key) {
  for (const char* const* r = RESERVED; *r; r++)
    if (strcmp(key, *r) == 0)
      return true;
  return sif__meta_file_reserved(key);
}

static const sif__meta_owner_t OWNER = {TAG, "size function value",
  meta_reserved,
  "by the size function file formats: units, source, join, volume, method and "
  "the like, sif_format, and the FITS structural keywords"};

const sif__meta_owner_t* sif__size_function_meta_owner(void) {
  return &OWNER;
}

static int meta_check(const sif_size_function_t* vsf) {
  if (!vsf) {
    SIF_LOG_ERROR(TAG, "size function: NULL");
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

int sif_size_function_meta_int_set(
  sif_size_function_t* vsf, const char* key, int64_t value) {
  if (meta_check(vsf) != SIF_OK)
    return SIF_ERR_INVALID;
  return sif__meta_int_set(&vsf->_meta, &OWNER, key, value);
}

int sif_size_function_meta_real_set(
  sif_size_function_t* vsf, const char* key, double value) {
  if (meta_check(vsf) != SIF_OK)
    return SIF_ERR_INVALID;
  return sif__meta_real_set(&vsf->_meta, &OWNER, key, value);
}

int sif_size_function_meta_string_set(
  sif_size_function_t* vsf, const char* key, const char* value) {
  if (meta_check(vsf) != SIF_OK)
    return SIF_ERR_INVALID;
  return sif__meta_string_set(&vsf->_meta, &OWNER, key, value);
}

int sif_size_function_meta_remove(sif_size_function_t* vsf, const char* key) {
  if (!vsf || !key) {
    SIF_LOG_ERROR(TAG, "%s: NULL", !vsf ? "size function" : "key");
    return SIF_ERR_INVALID;
  }
  sif__meta_remove(&vsf->_meta, key);
  return SIF_OK;
}

sif_meta_kind_t sif_size_function_meta_kind(
  const sif_size_function_t* vsf, const char* key) {
  return vsf ? sif__meta_kind(&vsf->_meta, key) : SIF_META_MISSING;
}

int64_t sif_size_function_meta_int_get(
  const sif_size_function_t* vsf, const char* key) {
  return vsf ? sif__meta_int_get(&vsf->_meta, key) : 0;
}

double sif_size_function_meta_real_get(
  const sif_size_function_t* vsf, const char* key) {
  return vsf ? sif__meta_real_get(&vsf->_meta, key) : 0.0;
}

const char* sif_size_function_meta_string_get(
  const sif_size_function_t* vsf, const char* key) {
  return vsf ? sif__meta_string_get(&vsf->_meta, key) : NULL;
}

uint32_t sif_size_function_meta_count(const sif_size_function_t* vsf) {
  return vsf ? sif__meta_count(&vsf->_meta) : 0;
}

const char* sif_size_function_meta_name(
  const sif_size_function_t* vsf, uint32_t index) {
  return vsf ? sif__meta_name(&vsf->_meta, index) : NULL;
}

/* The size function a joined object's key belongs to, from 1, with *own set to
 * its name there; 0 if it belongs to all of them. */
static uint32_t meta_index(const char* key, const char** own) {
  *own = key;
  if (strncmp(key, "vsf", 3) != 0 || key[3] < '1' || key[3] > '9')
    return 0;
  char* end;
  const unsigned long index = strtoul(key + 3, &end, 10);
  if (*end != '_' || !end[1] || index > UINT32_MAX)
    return 0;
  *own = end + 1;
  return (uint32_t)index;
}

/* The metadata of size function @p v of a joined object. */
static int meta_split(
  sif_size_function_t* vsf, const sif_size_function_t* joined, uint32_t v) {
  for (uint32_t m = 0; m < sif__meta_count(&joined->_meta); m++) {
    const sif__meta_entry_t* e = sif__meta_entry(&joined->_meta, m);
    const char* own;
    const uint32_t index = meta_index(e->key, &own);
    /* One added by hand to a file may be a name the setters refuse. */
    if ((index != 0 && index != v + 1) || !sif__meta_key_ok(&OWNER, own))
      continue;
    const int status = sif__meta_put(&vsf->_meta, &OWNER, own, e);
    if (status != SIF_OK)
      return status;
  }
  return SIF_OK;
}

static int meta_join(
  sif_size_function_t* joined, const sif_size_function_t* vsf, uint32_t v) {
  for (uint32_t m = 0; m < sif__meta_count(&vsf->_meta); m++) {
    const sif__meta_entry_t* e = sif__meta_entry(&vsf->_meta, m);
    char key[SIF__META_KEY_MAX + 32];
    snprintf(key, sizeof key, "vsf%u_%s", v + 1, e->key);
    const int status = sif__meta_put(&joined->_meta, &OWNER, key, e);
    if (status != SIF_OK)
      return status;
  }
  return SIF_OK;
}

/* --- sets --- */

void sif_size_function_set_free(sif_size_function_set_t* set) {
  if (!set)
    return;
  if (set->size_functions)
    for (uint32_t i = 0; i < set->n_vsfs; i++)
      sif_size_function_free(set->size_functions[i]);
  free(set->size_functions);
  free(set->offsets);
  free(set->covariance);
  free(set);
}

int sif_size_function_set_cross_covariance(const sif_size_function_set_t* set,
  uint32_t row, uint32_t column, double* covariance) {
  if (!set || !covariance) {
    SIF_LOG_ERROR(TAG, "cross covariance: NULL argument");
    return SIF_ERR_INVALID;
  }
  if (row >= set->n_vsfs || column >= set->n_vsfs) {
    SIF_LOG_ERROR(TAG,
      "cross covariance: size functions %u and %u (the set has %u)", row,
      column, set->n_vsfs);
    return SIF_ERR_INVALID;
  }

  const size_t n = set->offsets[set->n_vsfs];
  const size_t c0 = set->offsets[column], nc = set->offsets[column + 1] - c0;
  for (size_t r = set->offsets[row]; r < set->offsets[row + 1]; r++) {
    memcpy(covariance, set->covariance + r * n + c0, nc * sizeof(double));
    covariance += nc;
  }
  return SIF_OK;
}

sif_size_function_t* sif__size_function_joined_alloc(
  uint32_t n_total, uint32_t n_vsfs, uint32_t n_regions) {
  sif_size_function_t* joined = sif__size_function_alloc(n_total, true);
  if (!joined)
    return NULL;
  sif_real* edges =
    realloc(joined->r_edges, ((size_t)n_total + n_vsfs) * sizeof(sif_real));
  if (!edges) {
    SIF_LOG_ERROR(TAG, "failed to allocate the VSF arrays");
    sif_size_function_free(joined);
    return NULL;
  }
  joined->r_edges = edges;
  if (sif__size_function_reserve_covariance(joined, n_regions) != SIF_OK) {
    sif_size_function_free(joined);
    return NULL;
  }
  return joined;
}

/* What the size functions of a set have in common. */
static void copy_origin(
  sif_size_function_t* to, const sif_size_function_t* from) {
  to->units = from->units;
  to->source = from->source;
  to->join = from->join;
  to->n_boxes = from->n_boxes;
  to->volume = from->volume;
  to->method = from->method;
  to->regions_per_side = from->regions_per_side;
}

static bool same_origin(
  const sif_size_function_t* a, const sif_size_function_t* b) {
  return a->units == b->units && a->source == b->source && a->join == b->join &&
         a->n_boxes == b->n_boxes && a->volume == b->volume &&
         a->method == b->method && a->regions_per_side == b->regions_per_side &&
         a->n_regions == b->n_regions &&
         !a->effective_volume == !b->effective_volume;
}

sif_size_function_set_t* sif__size_function_set_split(
  const sif_size_function_t* joined, const uint32_t* n_bins, uint32_t n_vsfs) {

  const size_t total = joined->n_bins;
  sif_size_function_set_t* set = calloc(1, sizeof(*set));
  if (!set)
    goto fail;
  set->n_vsfs = n_vsfs;
  set->size_functions = calloc(n_vsfs, sizeof(*set->size_functions));
  set->offsets = calloc((size_t)n_vsfs + 1, sizeof(*set->offsets));
  set->covariance = malloc(total * total * sizeof(double));
  if (!set->size_functions || !set->offsets || !set->covariance)
    goto fail;
  memcpy(set->covariance, joined->covariance, total * total * sizeof(double));

  for (uint32_t v = 0; v < n_vsfs; v++) {
    const size_t o = set->offsets[v], b = n_bins[v];
    SIF_ASSERT(o + b <= total);
    sif_size_function_t* vsf = sif__size_function_alloc(n_bins[v], true);
    set->size_functions[v] = vsf;
    if (!vsf ||
        sif__size_function_reserve_covariance(vsf, joined->n_regions) !=
          SIF_OK ||
        (joined->effective_volume &&
          sif__size_function_reserve_effective_volume(vsf) != SIF_OK) ||
        meta_split(vsf, joined, v) != SIF_OK)
      goto fail;

    copy_origin(vsf, joined);
    memcpy(vsf->r_edges, joined->r_edges + o + v, (b + 1) * sizeof(sif_real));
    memcpy(vsf->r_centres, joined->r_centres + o, b * sizeof(sif_real));
    memcpy(vsf->values, joined->values + o, b * sizeof(sif_real));
    memcpy(vsf->counts, joined->counts + o, b * sizeof(uint64_t));
    memcpy(vsf->poisson_error, joined->poisson_error + o, b * sizeof(sif_real));
    if (vsf->effective_volume)
      memcpy(vsf->effective_volume, joined->effective_volume + o,
        b * sizeof(sif_real));
    for (size_t r = 0; r < joined->n_regions; r++)
      memcpy(vsf->region_counts + r * b, joined->region_counts + r * total + o,
        b * sizeof(uint64_t));
    for (size_t i = 0; i < b; i++)
      memcpy(vsf->covariance + i * b, joined->covariance + (o + i) * total + o,
        b * sizeof(double));
    set->offsets[v + 1] = (uint32_t)(o + b);
  }
  return set;

fail:
  SIF_LOG_ERROR(TAG, "failed to allocate a set of %u size functions", n_vsfs);
  sif_size_function_set_free(set);
  return NULL;
}

sif_size_function_t* sif__size_function_set_joined(
  const char* tag, const sif_size_function_set_t* set, uint32_t** n_bins) {

  *n_bins = NULL;
  if (set->n_vsfs == 0 || !set->size_functions || !set->offsets ||
      !set->covariance) {
    SIF_LOG_ERROR(tag, "size function set: empty");
    return NULL;
  }
  for (uint32_t v = 0; v < set->n_vsfs; v++) {
    const sif_size_function_t* vsf = set->size_functions[v];
    if (!vsf || !vsf->counts || !vsf->poisson_error || !vsf->region_counts ||
        !vsf->covariance ||
        vsf->n_bins != set->offsets[v + 1] - set->offsets[v] ||
        !same_origin(vsf, set->size_functions[0])) {
      SIF_LOG_ERROR(
        tag, "size function set: %u was not measured with the others", v);
      return NULL;
    }
  }

  const sif_size_function_t* first = set->size_functions[0];
  const size_t total = set->offsets[set->n_vsfs];
  sif_size_function_t* joined = sif__size_function_joined_alloc(
    (uint32_t)total, set->n_vsfs, first->n_regions);
  if (joined && first->effective_volume &&
      sif__size_function_reserve_effective_volume(joined) != SIF_OK) {
    sif_size_function_free(joined);
    return NULL;
  }
  uint32_t* bins = joined ? malloc(set->n_vsfs * sizeof(uint32_t)) : NULL;
  if (!bins) {
    if (joined)
      SIF_LOG_ERROR(tag, "size function set: out of memory");
    sif_size_function_free(joined);
    return NULL;
  }
  copy_origin(joined, first);
  memcpy(joined->covariance, set->covariance, total * total * sizeof(double));

  for (uint32_t v = 0; v < set->n_vsfs; v++) {
    const sif_size_function_t* vsf = set->size_functions[v];
    const size_t o = set->offsets[v], b = vsf->n_bins;
    bins[v] = vsf->n_bins;
    memcpy(joined->r_edges + o + v, vsf->r_edges, (b + 1) * sizeof(sif_real));
    memcpy(joined->r_centres + o, vsf->r_centres, b * sizeof(sif_real));
    memcpy(joined->values + o, vsf->values, b * sizeof(sif_real));
    memcpy(joined->counts + o, vsf->counts, b * sizeof(uint64_t));
    memcpy(joined->poisson_error + o, vsf->poisson_error, b * sizeof(sif_real));
    if (joined->effective_volume)
      memcpy(joined->effective_volume + o, vsf->effective_volume,
        b * sizeof(sif_real));
    for (size_t r = 0; r < joined->n_regions; r++)
      memcpy(joined->region_counts + r * total + o, vsf->region_counts + r * b,
        b * sizeof(uint64_t));
    if (meta_join(joined, vsf, v) != SIF_OK) {
      sif_size_function_free(joined);
      free(bins);
      return NULL;
    }
  }
  *n_bins = bins;
  return joined;
}

/* --- older files --- */

void sif__size_function_from_v07(sif_size_function_t* vsf, sif_option options) {
  bool counted = false, has_error = false;
  for (uint32_t b = 0; b < vsf->n_bins; b++) {
    counted = counted || vsf->counts[b] > 0;
    has_error = has_error || vsf->poisson_error[b] > 0.0f;
  }
  if (!counted) {
    free(vsf->counts);
    vsf->counts = NULL;
  }
  if (!has_error) {
    free(vsf->poisson_error);
    vsf->poisson_error = NULL;
  }
  vsf->source =
    counted || has_error ? SIF_VSF_SOURCE_UNKNOWN : SIF_VSF_SOURCE_MODEL;
  vsf->units = (options & SIF__VSF_BIN_MASK) == SIF_VSF_BIN_LINEAR
                 ? SIF_VSF_UNITS_R
                 : SIF_VSF_UNITS_LN_R;
}

/* --- names --- */

static const char* const UNITS[] = {"ln_r", "r"};
static const char* const SOURCES[] = {NULL, "box", "survey", "model"};
static const char* const JOINS[] = {NULL, "independent", "inverted_phases"};
static const char* const METHODS[] = {NULL, "jackknife"};

#define COUNT_OF(a) (sizeof(a) / sizeof((a)[0]))

static const char* name_of(const char* const* names, size_t n, int value) {
  return value >= 0 && (size_t)value < n ? names[value] : NULL;
}

static int value_of(const char* const* names, size_t n, const char* name) {
  for (size_t i = 0; i < n; i++)
    if (names[i] && strcmp(names[i], name) == 0)
      return (int)i;
  return -1;
}

const char* sif__vsf_units_name(sif_vsf_units_t units) {
  return name_of(UNITS, COUNT_OF(UNITS), (int)units);
}
const char* sif__vsf_source_name(sif_vsf_source_t source) {
  return name_of(SOURCES, COUNT_OF(SOURCES), (int)source);
}
const char* sif__vsf_join_name(sif_vsf_join_t join) {
  return name_of(JOINS, COUNT_OF(JOINS), (int)join);
}
const char* sif__vsf_method_name(sif_vsf_method_t method) {
  return name_of(METHODS, COUNT_OF(METHODS), (int)method);
}
int sif__vsf_units_parse(const char* name) {
  return value_of(UNITS, COUNT_OF(UNITS), name);
}
int sif__vsf_source_parse(const char* name) {
  return value_of(SOURCES, COUNT_OF(SOURCES), name);
}
int sif__vsf_join_parse(const char* name) {
  return value_of(JOINS, COUNT_OF(JOINS), name);
}
int sif__vsf_method_parse(const char* name) {
  return value_of(METHODS, COUNT_OF(METHODS), name);
}

/* --- model bins --- */

void sif__edges_from_centres(
  const sif_real* centres, uint32_t n, sif_real* edges) {

  if (n == 0)
    return;

  /* A single centre has no neighbour to take a midpoint against, and the
   * extrapolation below would read the edge it is about to write. There is no
   * spacing to infer, so the bin is given an arbitrary but harmless decade
   * around the point -- enough for the container to be complete and plottable,
   * which is all these edges are for. */
  if (n == 1) {
    edges[0] = (sif_real)((double)centres[0] / 1.1);
    edges[1] = (sif_real)((double)centres[0] * 1.1);
    return;
  }

  for (uint32_t i = 1; i < n; i++)
    edges[i] = (sif_real)sqrt((double)centres[i - 1] * (double)centres[i]);

  /* Extrapolate the outer two, which reproduces the exact midpoints when the
   * radii are geometrically spaced. */
  edges[0] = (sif_real)((double)centres[0] * centres[0] / (double)edges[1]);
  edges[n] =
    (sif_real)((double)centres[n - 1] * centres[n - 1] / (double)edges[n - 1]);
}
