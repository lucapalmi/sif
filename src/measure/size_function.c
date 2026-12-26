/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/measure/size_function.h"

#include "measure/size_function_internal.h"
#include "structures/results_internal.h"

#include "sif/utils/align.h"
#include "sif/utils/logger.h"
#include "utils/logger_internal.h"

#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define TAG "measure.size_function"

/* -------------------------------------------------------------------------- */
/* Public API                                                                 */
/* -------------------------------------------------------------------------- */

/* How far from a whole number of bins, relatively, still counts as one: above
 * the rounding of a bin size or a range that went through a float. */
#define WHOLE_BINS_TOL 1e-6

sif_real* sif_size_function_bins(double start, double stop, uint32_t n_bins,
  double bin_size, sif_option scale, uint32_t* n_bins_out) {

  const bool use_ln = (scale & SIF__VSF_BIN_MASK) == SIF_VSF_BIN_LN;

  if (!n_bins_out) {
    SIF_LOG_ERROR(TAG, "n_bins_out: NULL");
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  *n_bins_out = 0;

  if (!(start >= 0.0) || (use_ln && start == 0.0)) {
    SIF_LOG_ERROR(TAG, "start: %g (expected %s)", start,
      use_ln ? "a positive radius for ln bins" : "0 or more");
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  if (!(stop > start) || !isfinite(stop)) {
    SIF_LOG_ERROR(TAG, "stop: %g (expected above start, %g)", stop, start);
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  if (!(bin_size >= 0.0) || !isfinite(bin_size)) {
    SIF_LOG_ERROR(TAG, "bin_size: %g (expected a positive size)", bin_size);
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  if ((n_bins > 0) == (bin_size > 0.0)) {
    SIF_LOG_ERROR(TAG,
      "n_bins, bin_size: %u, %g (expected one positive, the other not given)",
      n_bins, bin_size);
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }

  const double lo = use_ln ? log(start) : start;
  const double range = use_ln ? log(stop / start) : stop - start;
  double width = range / (double)n_bins;
  bool ends_at_stop = true;
  if (n_bins == 0) {
    const double wanted = range / bin_size;
    const double whole = round(wanted);
    /* (50 - 5) / 0.1 is not quite 450: without the tolerance a range the bins
     * divide exactly could gain an empty bin past stop. */
    ends_at_stop =
      whole >= 1.0 && fabs(wanted - whole) <= WHOLE_BINS_TOL * wanted;
    const double n = ends_at_stop ? whole : ceil(wanted);
    if (!(n < (double)UINT32_MAX)) {
      SIF_LOG_ERROR(TAG, "bin_size: %g (gives %g bins)", bin_size, n);
      sif__error_status_set(SIF_ERR_INVALID);
      return NULL;
    }
    n_bins = (uint32_t)n;
    width = bin_size;
  }

  sif_real* edges = sif_malloc_aligned(((size_t)n_bins + 1) * sizeof(sif_real));
  if (!edges) {
    SIF_LOG_ERROR(TAG, "failed to allocate %u bins", n_bins);
    sif__error_status_set(SIF_ERR_ALLOC);
    return NULL;
  }

  /* The ends are set, not computed, so that a void exactly at start or at stop
   * is inside. */
  edges[0] = (sif_real)start;
  for (uint32_t i = 1; i <= n_bins; i++) {
    const double x = lo + (double)i * width;
    edges[i] = (sif_real)(i == n_bins && ends_at_stop ? stop
                          : use_ln                    ? exp(x)
                                                      : x);
    if (!(edges[i] > edges[i - 1]) || !isfinite((double)edges[i])) {
      SIF_LOG_ERROR(TAG, "bin %u: from %g to %g (expected distinct edges)",
        i - 1, (double)edges[i - 1], (double)edges[i]);
      sif__error_status_set(SIF_ERR_INVALID);
      sif_free_aligned(edges);
      return NULL;
    }
  }

  *n_bins_out = n_bins;
  return edges;
}

/* --- boxes --- */

/* Logs, and returns SIF_ERR_INVALID for the caller to pass on. */
#define REFUSE(...)                                                            \
  do {                                                                         \
    SIF_LOG_ERROR(TAG, __VA_ARGS__);                                           \
    return SIF_ERR_INVALID;                                                    \
  } while (0)

static int check_boxes(const sif_catalogue_t* const* cats, uint32_t n_vsfs,
  uint32_t n_boxes, sif_real box_length, sif_vsf_units_t units,
  sif_vsf_join_t join) {

  if (!cats || n_vsfs == 0 || n_boxes == 0)
    REFUSE("cats: none (expected at least one catalogue)");
  for (uint64_t c = 0; c < (uint64_t)n_vsfs * n_boxes; c++)
    if (!cats[c])
      REFUSE("cats[%" PRIu64 "]: NULL", c);
  if (!(box_length > 0.0f) || !isfinite((double)box_length))
    REFUSE("box_length: %g (expected a positive length)", (double)box_length);
  if (units != SIF_VSF_UNITS_LN_R && units != SIF_VSF_UNITS_R)
    REFUSE("units: %d (expected a sif_vsf_units_t)", (int)units);

  switch (join) {
  case SIF_VSF_JOIN_NONE:
    if (n_boxes != 1)
      REFUSE(
        "join: none, for %u boxes (expected how they are related)", n_boxes);
    return SIF_OK;
  case SIF_VSF_JOIN_INDEPENDENT:
    if (n_boxes < 2)
      REFUSE("join: independent, for one box (expected two or more)");
    return SIF_OK;
  case SIF_VSF_JOIN_INVERTED_PHASES:
    if (n_boxes != 2)
      REFUSE("join: inverted phases, for %u boxes (expected two)", n_boxes);
    return SIF_OK;
  }
  REFUSE("join: %d (expected a sif_vsf_join_t)", (int)join);
}

int sif__vsf_check_edges(
  const sif_real* edges, uint32_t n_bins, sif_vsf_units_t units) {
  if (!edges || n_bins == 0)
    REFUSE("r_edges: no bins (expected at least two edges)");
  if (!(edges[0] >= 0.0f) || (units == SIF_VSF_UNITS_LN_R && edges[0] == 0.0f))
    REFUSE("r_edges[0]: %g (expected %s)", (double)edges[0],
      units == SIF_VSF_UNITS_LN_R ? "a positive radius for units of ln R"
                                  : "0 or more");
  for (uint32_t e = 1; e <= n_bins; e++)
    if (!(edges[e] > edges[e - 1]) || !isfinite((double)edges[e]))
      REFUSE("r_edges[%u]: %g after %g (expected increasing edges)", e,
        (double)edges[e], (double)edges[e - 1]);
  return SIF_OK;
}

/* A catalogue can be cut into regions if it has positions in the box. Where
 * the box starts does not matter, as it is periodic. */
static int check_positions(const sif_catalogue_t* cat, sif_real box_length) {
  if (cat->units != SIF_COORDINATES_CARTESIAN)
    REFUSE("catalogue: in sky coordinates (expected Cartesian ones)");
  const sif_real* columns[3] = {cat->cx, cat->cy, cat->cz};
  for (int d = 0; d < 3; d++) {
    double lo = INFINITY, hi = -INFINITY;
    for (uint64_t i = 0; i < cat->n_voids; i++) {
      const double x = (double)columns[d][i];
      if (!isfinite(x))
        REFUSE("catalogue: void %" PRIu64 " has no finite centre", i);
      lo = x < lo ? x : lo;
      hi = x > hi ? x : hi;
    }
    /* The slack is for centres that rounding left just outside. */
    if (hi - lo > 1.001 * (double)box_length)
      REFUSE("box_length: %g, but %c of the centres runs from %g to %g",
        (double)box_length, "xyz"[d], lo, hi);
  }
  return SIF_OK;
}

/* Which of n equal slices of a periodic side x falls in. */
static uint64_t slice_of(sif_real x, double box_length, uint32_t n) {
  const double t = (double)x / box_length;
  const uint64_t s = (uint64_t)((t - floor(t)) * (double)n);
  return s < n ? s : n - 1;
}

static uint64_t region_of(const sif_catalogue_t* cat, uint64_t i,
  double box_length, uint32_t per_side) {
  return (slice_of(cat->cx[i], box_length, per_side) * per_side +
           slice_of(cat->cy[i], box_length, per_side)) *
           per_side +
         slice_of(cat->cz[i], box_length, per_side);
}

/* Centres, values and Poisson errors of n_bins bins from their counts. */
static void from_counts(sif_size_function_t* vsf, const sif_real* edges,
  uint32_t first, uint32_t n_bins) {
  for (uint32_t b = 0; b < n_bins; b++) {
    const double norm = vsf->volume * sif__vsf_bin_width(edges + b, vsf->units);
    const double count = (double)vsf->counts[first + b];
    vsf->r_centres[first + b] = sif__vsf_bin_centre(edges + b, vsf->units);
    vsf->values[first + b] = (sif_real)(count / norm);
    vsf->poisson_error[first + b] = (sif_real)(sqrt(count) / norm);
  }
}

void sif__vsf_warn_if_empty(const sif_size_function_t* vsf,
  const sif_real* edges, uint32_t first, uint32_t n_bins) {
  for (uint32_t b = 0; b < n_bins; b++)
    if (vsf->counts[first + b] > 0)
      return;
  SIF_LOG_WARNING(TAG,
    "r_edges: no void between %g and %g, the size function is 0. Check the "
    "units of the edges.",
    (double)edges[0], (double)edges[n_bins]);
}

/*
 * Delete-one jackknife, from the counts per region.
 *
 * Without region k the density in a bin is (C - c_k) / ((1 - 1/N) V w), so the
 * jackknife's (N-1)/N sum over k of the deviations from their mean is
 *
 *   N / (N-1)  sum_k (c_ki - C_i/N) (c_kj - C_j/N) / (V^2 w_i w_j)
 *
 * and nothing has to be measured N times.
 */
static int jackknife(sif_size_function_t* vsf, const double* widths) {
  const size_t n = vsf->n_bins, n_regions = vsf->n_regions;
  double* deviation = malloc(n * sizeof(double));
  if (!deviation) {
    SIF_LOG_ERROR(TAG, "failed to allocate the jackknife");
    return SIF_ERR_ALLOC;
  }

  for (size_t k = 0; k < n_regions; k++) {
    for (size_t i = 0; i < n; i++)
      deviation[i] = (double)vsf->region_counts[k * n + i] -
                     (double)vsf->counts[i] / (double)n_regions;
    for (size_t i = 0; i < n; i++)
      for (size_t j = i; j < n; j++)
        vsf->covariance[i * n + j] += deviation[i] * deviation[j];
  }
  free(deviation);

  const double scale = (double)n_regions / (double)(n_regions - 1);
  for (size_t i = 0; i < n; i++)
    for (size_t j = i; j < n; j++) {
      const double norm = (vsf->volume * widths[i]) * (vsf->volume * widths[j]);
      vsf->covariance[i * n + j] *= scale / norm;
      vsf->covariance[j * n + i] = vsf->covariance[i * n + j];
    }
  return SIF_OK;
}

static void set_boxes(sif_size_function_t* vsf, uint32_t n_boxes,
  sif_real box_length, sif_vsf_units_t units, sif_vsf_join_t join) {
  const double side = (double)box_length;
  vsf->units = units;
  vsf->source = SIF_VSF_SOURCE_BOX;
  vsf->join = join;
  vsf->n_boxes = n_boxes;
  vsf->volume = (double)n_boxes * side * side * side;
}

sif_size_function_t* sif_size_function_poisson(
  const sif_catalogue_t* const* cats, uint32_t n_boxes, sif_real box_length,
  const sif_real* r_edges, uint32_t n_bins, sif_vsf_units_t units,
  sif_vsf_join_t join) {

  if (check_boxes(cats, 1, n_boxes, box_length, units, join) != SIF_OK ||
      sif__vsf_check_edges(r_edges, n_bins, units) != SIF_OK) {
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }

  sif_size_function_t* vsf = sif__size_function_alloc(n_bins, true);
  if (!vsf) {
    sif__error_status_set(SIF_ERR_ALLOC);
    return NULL;
  }
  set_boxes(vsf, n_boxes, box_length, units, join);
  memcpy(vsf->r_edges, r_edges, ((size_t)n_bins + 1) * sizeof(sif_real));

  for (uint32_t c = 0; c < n_boxes; c++)
    for (uint64_t i = 0; i < cats[c]->n_voids; i++) {
      const int64_t b = sif__vsf_bin_of(r_edges, n_bins, cats[c]->radii[i]);
      if (b >= 0)
        vsf->counts[b]++;
    }

  from_counts(vsf, r_edges, 0, n_bins);
  sif__vsf_warn_if_empty(vsf, r_edges, 0, n_bins);
  return vsf;
}

/* The size functions end to end, with the covariance of all their bins: see
 * sif__size_function_set_split(). NULL with the error's status set. */
static sif_size_function_t* joined_covariance(
  const sif_catalogue_t* const* cats, uint32_t n_vsfs, uint32_t n_boxes,
  sif_real box_length, const sif_real* const* r_edges, const uint32_t* n_bins,
  uint32_t per_side, sif_vsf_units_t units, sif_vsf_join_t join) {

  sif_size_function_t* all = NULL;
  double* widths = NULL;
  int status = check_boxes(cats, n_vsfs, n_boxes, box_length, units, join);
  if (status == SIF_OK && (!r_edges || !n_bins)) {
    SIF_LOG_ERROR(TAG, "%s: NULL", !r_edges ? "r_edges" : "n_bins");
    status = SIF_ERR_INVALID;
  }

  uint64_t n_total = 0;
  for (uint32_t v = 0; status == SIF_OK && v < n_vsfs; v++) {
    status = sif__vsf_check_edges(r_edges[v], n_bins[v], units);
    n_total += n_bins[v];
  }
  for (uint64_t c = 0; status == SIF_OK && c < (uint64_t)n_vsfs * n_boxes; c++)
    status = check_positions(cats[c], box_length);

  /* Independent boxes each add their own regions. In a pair with inverted
   * phases what is a void in one box is an overdensity in the other, so the
   * two halves of a region are correlated and are left out together. */
  const uint64_t per_box = (uint64_t)per_side * per_side * per_side;
  const uint64_t region_step = join == SIF_VSF_JOIN_INDEPENDENT ? per_box : 0;
  const uint64_t n_regions = per_box + region_step * (n_boxes - 1);
  if (status == SIF_OK &&
      (n_regions < 2 || per_side > 1000 || n_regions > UINT32_MAX)) {
    SIF_LOG_ERROR(TAG,
      "regions_per_side: %u (expected 1 to 1000, and at least 2 regions)",
      per_side);
    status = SIF_ERR_INVALID;
  }
  if (status == SIF_OK && n_total + n_vsfs > UINT32_MAX) {
    SIF_LOG_ERROR(TAG, "n_bins: %" PRIu64 " in all (too many)", n_total);
    status = SIF_ERR_INVALID;
  }
  if (status != SIF_OK)
    goto fail;

  all = sif__size_function_joined_alloc(
    (uint32_t)n_total, n_vsfs, (uint32_t)n_regions);
  widths = malloc((size_t)n_total * sizeof(double));
  if (!all || !widths) {
    if (all)
      SIF_LOG_ERROR(TAG, "failed to allocate the bin widths");
    status = SIF_ERR_ALLOC;
    goto fail;
  }
  set_boxes(all, n_boxes, box_length, units, join);
  all->method = SIF_VSF_METHOD_JACKKNIFE;
  all->regions_per_side = per_side;

  uint32_t first = 0;
  for (uint32_t v = 0; v < n_vsfs; v++) {
    const sif_real* edges = r_edges[v];
    memcpy(all->r_edges + first + v, edges,
      ((size_t)n_bins[v] + 1) * sizeof(sif_real));
    for (uint32_t b = 0; b < n_bins[v]; b++)
      widths[first + b] = sif__vsf_bin_width(edges + b, units);

    for (uint32_t c = 0; c < n_boxes; c++) {
      const sif_catalogue_t* cat = cats[(uint64_t)v * n_boxes + c];
      for (uint64_t i = 0; i < cat->n_voids; i++) {
        const int64_t b = sif__vsf_bin_of(edges, n_bins[v], cat->radii[i]);
        if (b < 0)
          continue;
        const uint64_t region =
          c * region_step + region_of(cat, i, (double)box_length, per_side);
        all->counts[first + b]++;
        all->region_counts[region * n_total + first + (uint64_t)b]++;
      }
    }
    from_counts(all, edges, first, n_bins[v]);
    sif__vsf_warn_if_empty(all, edges, first, n_bins[v]);
    first += n_bins[v];
  }

  status = jackknife(all, widths);
  if (status != SIF_OK)
    goto fail;
  free(widths);

  if (n_regions <= n_total)
    SIF_LOG_WARNING(TAG,
      "regions_per_side: %" PRIu64 " regions for %" PRIu64
      " bins, the covariance cannot be inverted. Use more regions or fewer "
      "bins.",
      n_regions, n_total);
  return all;

fail:
  sif__error_status_set(status);
  free(widths);
  sif_size_function_free(all);
  return NULL;
}

sif_size_function_t* sif_size_function_covariance(
  const sif_catalogue_t* const* cats, uint32_t n_boxes, sif_real box_length,
  const sif_real* r_edges, uint32_t n_bins, uint32_t regions_per_side,
  sif_vsf_units_t units, sif_vsf_join_t join) {
  /* One size function laid end to end is that size function. */
  return joined_covariance(cats, 1, n_boxes, box_length, &r_edges, &n_bins,
    regions_per_side, units, join);
}

sif_size_function_set_t* sif_size_function_set_covariance(
  const sif_catalogue_t* const* cats, uint32_t n_vsfs, uint32_t n_boxes,
  sif_real box_length, const sif_real* const* r_edges, const uint32_t* n_bins,
  uint32_t regions_per_side, sif_vsf_units_t units, sif_vsf_join_t join) {
  sif_size_function_t* all = joined_covariance(cats, n_vsfs, n_boxes,
    box_length, r_edges, n_bins, regions_per_side, units, join);
  if (!all)
    return NULL;
  sif_size_function_set_t* set =
    sif__size_function_set_split(all, n_bins, n_vsfs);
  if (!set)
    sif__error_status_set(SIF_ERR_ALLOC);
  sif_size_function_free(all);
  return set;
}
