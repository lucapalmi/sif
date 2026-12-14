/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/measure/size_function.h"

#include "structures/results_internal.h"

#include "sif/measure/survey_volume.h"
#include "sif/utils/logger.h"
#include "sif/utils/sort.h"
#include "utils/logger_internal.h"
#include "core/threads_internal.h"

#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define TAG "measure.size_function"

SIF_DEFINE_QUICKSORT(sif_sort_real_array, sif_real, a < b)

/*
 * Bins every void whose radius lies in [true_r_min, true_r_max] and normalises
 * to a number density.
 *
 * Both branches clamp the top edge into the last bin, so a void sitting
 * exactly at true_r_max is counted rather than silently dropped.
 */
static int fill_histogram(sif_size_function_t* vsf, const sif_catalogue_t* cat,
  sif_real box_length, sif_real true_r_min, sif_real true_r_max,
  bool use_ln_bins) {

  const uint32_t n_bins = vsf->n_bins;
  uint64_t* out_counts = vsf->counts;

  const sif_real lo = use_ln_bins ? SIF_REAL_LOG(vsf->r_min) : vsf->r_min;
  const sif_real hi = use_ln_bins ? SIF_REAL_LOG(vsf->r_max) : vsf->r_max;
  const sif_real width = (hi - lo) / (sif_real)n_bins;

  /* The caller has already refused r_max <= r_min, but in log bins two
   * radii a float apart can still share a logarithm. */
  if (!(width > 0.0f)) {
    SIF_LOG_ERROR(TAG,
      "degenerate radius range [%g, %g], cannot bin", (double)vsf->r_min,
      (double)vsf->r_max);
    return SIF_ERR_INVALID;
  }

  const sif_real inv_width = 1.0f / width;

/* The array-section reduction gives each thread a private copy of the bins, so
 * the data-dependent index below is a private write rather than a scatter into
 * shared memory. It is an OpenMP 4.5 feature, which CMakeLists requires
 * explicitly; the alternative is the hand-rolled per-thread scratch that
 * sif__fft_spectral_moments uses, and here the loop is over voids rather than
 * over cells, so the reduction's clarity is worth more than the control. */
#pragma omp parallel for SIF_OMP_TEAM                                          \
  schedule(static) reduction(+ : out_counts[ : n_bins])
  for (uint64_t i = 0; i < cat->n_voids; i++) {
    const sif_real r = cat->radii[i];
    if (r < true_r_min || r > true_r_max)
      continue;

    const sif_real v = use_ln_bins ? SIF_REAL_LOG(r) : r;
    int64_t b = (int64_t)((v - lo) * inv_width);

    if (b < 0)
      b = 0;
    else if (b >= (int64_t)n_bins)
      b = (int64_t)n_bins - 1;

    out_counts[b]++;
  }

  /* Density = counts / (volume * bin width). With log binning the bin width is
   * in ln r, so vsf is dn/dlnr rather than dn/dr. */
  const double vol = (double)box_length * box_length * box_length;
  const double norm = vol * (double)width;

  for (uint32_t b = 0; b < n_bins; b++)
    vsf->vsf[b] = (sif_real)((double)out_counts[b] / norm);
  return SIF_OK;
}

/* Edges and centres of n_bins bins over [r_min, r_max], uniform in ln R or
 * in R. */
static void set_bins(sif_size_function_t* vsf, sif_real true_r_min,
  sif_real true_r_max, bool use_ln_bins) {
  const uint32_t n_bins = vsf->n_bins;
  if (use_ln_bins) {
    const sif_real log_rmin = SIF_REAL_LOG(true_r_min);
    const sif_real log_rmax = SIF_REAL_LOG(true_r_max);
    const sif_real dlogr = (log_rmax - log_rmin) / (sif_real)n_bins;

    for (uint32_t i = 0; i <= n_bins; i++)
      vsf->r_edges[i] = SIF_REAL_EXP(log_rmin + i * dlogr);
    for (uint32_t i = 0; i < n_bins; i++)
      vsf->r_centres[i] = SIF_REAL_EXP(log_rmin + (i + 0.5f) * dlogr);
  } else {
    const sif_real dr = (true_r_max - true_r_min) / (sif_real)n_bins;

    for (uint32_t i = 0; i <= n_bins; i++)
      vsf->r_edges[i] = true_r_min + i * dr;
    for (uint32_t i = 0; i < n_bins; i++)
      vsf->r_centres[i] = true_r_min + (i + 0.5f) * dr;
  }
}

/* -------------------------------------------------------------------------- */
/* Public API                                                                 */
/* -------------------------------------------------------------------------- */

sif_size_function_t* sif_size_function_catalogue(const sif_catalogue_t* cat,
  sif_real box_length, uint32_t n_bins, sif_option options, sif_real r_min_in,
  sif_real r_max_in) {

  const bool use_ln_bins = (options & SIF__VSF_BIN_MASK) == SIF_VSF_BIN_LN;

  if (!cat || cat->n_voids == 0 || n_bins == 0) {
    SIF_LOG_ERROR(TAG, "invalid catalogue or bin count");
    return NULL;
  }

  if (!(box_length > 0.0f)) {
    SIF_LOG_ERROR(TAG, "box_length must be positive");
    return NULL;
  }

  /* 1. Physical boundaries: honour explicit bounds, otherwise scan. */
  sif_real true_r_min = (r_min_in > 0.0f) ? r_min_in : cat->radii[0];
  sif_real true_r_max = (r_max_in > 0.0f) ? r_max_in : cat->radii[0];

  if (r_min_in <= 0.0f || r_max_in <= 0.0f) {
    for (uint64_t i = 0; i < cat->n_voids; i++) {
      if (r_min_in <= 0.0f && cat->radii[i] < true_r_min)
        true_r_min = cat->radii[i];
      if (r_max_in <= 0.0f && cat->radii[i] > true_r_max)
        true_r_max = cat->radii[i];
    }
  }

  if (!(true_r_max > true_r_min)) {
    SIF_LOG_ERROR(TAG,
      "degenerate radius range [%g, %g]: need at least two distinct radii",
      (double)true_r_min, (double)true_r_max);
    return NULL;
  }

  if (use_ln_bins && !(true_r_min > 0.0f)) {
    SIF_LOG_ERROR(TAG,
      "log binning needs a strictly positive minimum radius (got %g)",
      (double)true_r_min);
    return NULL;
  }

  /* 2. Allocate the VSF struct */
  sif_size_function_t* vsf = sif__size_function_alloc(n_bins);
  if (!vsf)
    return NULL;

  vsf->options = options;
  vsf->r_min = true_r_min;
  vsf->r_max = true_r_max;

  /* 3. Bin edges and centres */
  set_bins(vsf, true_r_min, true_r_max, use_ln_bins);

  /* 4. Bin and normalise */
  if (fill_histogram(
        vsf, cat, box_length, true_r_min, true_r_max, use_ln_bins) != SIF_OK) {
    sif_size_function_free(vsf);
    return NULL;
  }

  /* 5. Poisson error: the relative error on a bin is 1/sqrt(N). */
  for (uint32_t b = 0; b < n_bins; b++) {
    vsf->err[b] = (vsf->counts[b] > 0)
                    ? vsf->vsf[b] / SIF_REAL_SQRT((sif_real)vsf->counts[b])
                    : 0.0f;
  }

  SIF_LOG_INFO(TAG, "size function: %u %s bins over [%g, %g]", n_bins,
    use_ln_bins ? "log" : "linear", (double)true_r_min, (double)true_r_max);

  return vsf;
}

/* Effective volumes per bin: at the edges and SURVEY_SUBSTEPS - 1 points
 * between, enough for the smooth fall of V_eff with R. */
#define SURVEY_SUBSTEPS 4

/* V_eff at r from its values at the sample radii, straight lines in ln V
 * against the bins' variable (ln R or R); in V where either end is 0. */
static double survey_volume_at(const sif_real* radii, const sif_real* volumes,
  uint32_t n, sif_real r, bool use_ln_bins) {
  const double x = use_ln_bins ? log((double)r) : (double)r;
  const double x0 = use_ln_bins ? log((double)radii[0]) : (double)radii[0];
  const double x1 =
    use_ln_bins ? log((double)radii[n - 1]) : (double)radii[n - 1];
  double t = (x - x0) / (x1 - x0) * (double)(n - 1);
  if (t < 0.0)
    t = 0.0;
  if (t > (double)(n - 1))
    t = (double)(n - 1);
  uint32_t c = (uint32_t)t;
  if (c > n - 2)
    c = n - 2;
  const double u = t - (double)c;
  const double a = (double)volumes[c], b = (double)volumes[c + 1];
  if (a > 0.0 && b > 0.0)
    return exp((1.0 - u) * log(a) + u * log(b));
  return (1.0 - u) * a + u * b;
}

sif_size_function_t* sif_size_function_survey(const sif_catalogue_t* cat,
  const sif_chain_mesh_t* random_mesh, const sif_grid_t* grid,
  uint32_t n_bins, sif_real min_footprint, uint32_t subcell,
  sif_option options, sif_real r_min_in, sif_real r_max_in) {

  const bool use_ln_bins = (options & SIF__VSF_BIN_MASK) == SIF_VSF_BIN_LN;

  if (!cat || cat->n_voids == 0 || n_bins == 0) {
    SIF_LOG_ERROR(TAG, "%s", !cat || cat->n_voids == 0
                               ? "catalogue: no voids"
                               : "n_bins: 0 (expected at least 1)");
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  if (!cat->footprint) {
    SIF_LOG_ERROR(TAG,
      "catalogue: no footprints (expected one from the survey finder)");
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  if (!(min_footprint >= 0.0f && min_footprint <= 1.0f)) {
    SIF_LOG_ERROR(TAG, "min_footprint: %g (expected 0 to 1)",
      (double)min_footprint);
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }

  /* The range: as given, otherwise the kept voids'. */
  sif_real true_r_min = r_min_in, true_r_max = r_max_in;
  uint64_t n_kept = 0;
  for (uint64_t i = 0; i < cat->n_voids; i++) {
    if (!(cat->footprint[i] >= min_footprint))
      continue;
    const sif_real r = cat->radii[i];
    if (r_min_in <= 0.0f && (n_kept == 0 || r < true_r_min))
      true_r_min = r;
    if (r_max_in <= 0.0f && (n_kept == 0 || r > true_r_max))
      true_r_max = r;
    n_kept++;
  }
  if (n_kept == 0) {
    SIF_LOG_ERROR(TAG, "catalogue: no void with footprint >= %g",
      (double)min_footprint);
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  if (!(true_r_max > true_r_min) || (use_ln_bins && !(true_r_min > 0.0f))) {
    SIF_LOG_ERROR(TAG,
      "radius range [%g, %g]: degenerate (expected two distinct, positive "
      "radii)",
      (double)true_r_min, (double)true_r_max);
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }

  sif_size_function_t* vsf = sif__size_function_alloc(n_bins);
  if (!vsf) {
    sif__error_status_set(SIF_ERR_ALLOC);
    return NULL;
  }
  vsf->options = options;
  vsf->r_min = true_r_min;
  vsf->r_max = true_r_max;
  set_bins(vsf, true_r_min, true_r_max, use_ln_bins);

  /* V_eff on a ladder through the bins, uniform in the bins' variable. */
  const uint32_t n_samples = SURVEY_SUBSTEPS * n_bins + 1;
  sif_real* radii = malloc((size_t)n_samples * sizeof(sif_real));
  sif_real* volumes = malloc((size_t)n_samples * sizeof(sif_real));
  double* sum_w = calloc(n_bins, sizeof(double));
  double* sum_w2 = calloc(n_bins, sizeof(double));
  if (!radii || !volumes || !sum_w || !sum_w2) {
    SIF_LOG_ERROR(TAG, "failed to allocate the effective volumes");
    sif__error_status_set(SIF_ERR_ALLOC);
    goto fail;
  }
  {
    const double x0 = use_ln_bins ? log((double)true_r_min) : true_r_min;
    const double x1 = use_ln_bins ? log((double)true_r_max) : true_r_max;
    for (uint32_t j = 0; j < n_samples; j++) {
      const double x = x0 + (x1 - x0) * (double)j / (double)(n_samples - 1);
      radii[j] = (sif_real)(use_ln_bins ? exp(x) : x);
    }
  }
  {
    const int status = sif_survey_effective_volume(
      random_mesh, grid, radii, n_samples, min_footprint, subcell, volumes);
    if (status != SIF_OK) {
      sif__error_status_set(status);
      goto fail;
    }
  }

  const double lo = use_ln_bins ? log((double)true_r_min) : true_r_min;
  const double hi = use_ln_bins ? log((double)true_r_max) : true_r_max;
  const double width = (hi - lo) / (double)n_bins;
  uint64_t no_volume = 0;

  for (uint64_t i = 0; i < cat->n_voids; i++) {
    const sif_real r = cat->radii[i];
    if (!(cat->footprint[i] >= min_footprint) || r < true_r_min ||
        r > true_r_max)
      continue;

    const double v = survey_volume_at(radii, volumes, n_samples, r, use_ln_bins);
    if (!(v > 0.0)) {
      no_volume++;
      continue;
    }

    const double x = use_ln_bins ? log((double)r) : (double)r;
    int64_t b = (int64_t)((x - lo) / width);
    if (b < 0)
      b = 0;
    else if (b >= (int64_t)n_bins)
      b = (int64_t)n_bins - 1;

    vsf->counts[b]++;
    sum_w[b] += 1.0 / v;
    sum_w2[b] += 1.0 / (v * v);
  }

  if (no_volume)
    SIF_LOG_WARNING(TAG,
      "%" PRIu64 " voids with footprint >= %g where the effective volume is "
      "0 at the grid's resolution: left out",
      no_volume, (double)min_footprint);

  /* With log bins the width is in ln R, so vsf is dn/dlnR. */
  for (uint32_t b = 0; b < n_bins; b++) {
    vsf->vsf[b] = (sif_real)(sum_w[b] / width);
    vsf->err[b] = (sif_real)(sqrt(sum_w2[b]) / width);
  }

  SIF_LOG_INFO(TAG,
    "survey size function: %" PRIu64 " voids with footprint >= %g, %u %s "
    "bins over [%g, %g]",
    n_kept, (double)min_footprint, n_bins, use_ln_bins ? "log" : "linear",
    (double)true_r_min, (double)true_r_max);

  free(radii);
  free(volumes);
  free(sum_w);
  free(sum_w2);
  return vsf;

fail:
  free(radii);
  free(volumes);
  free(sum_w);
  free(sum_w2);
  sif_size_function_free(vsf);
  return NULL;
}

/*
 * Reads one size function at an arbitrary radius.
 *
 * Outside the bin centres the nearest one is held flat rather than
 * extrapolated: a size function falls steeply with radius, and a log-log line
 * continued past the last populated bin produces a confident number where the
 * catalogue has no voids at all.
 */
static void interpolate_vsf(const sif_size_function_t* vsf, sif_real r_target,
  sif_real* out_val, sif_real* out_err) {
  if (r_target <= vsf->r_centres[0]) {
    *out_val = vsf->vsf[0];
    *out_err = vsf->err[0];
    return;
  }
  if (r_target >= vsf->r_centres[vsf->n_bins - 1]) {
    *out_val = vsf->vsf[vsf->n_bins - 1];
    *out_err = vsf->err[vsf->n_bins - 1];
    return;
  }

  /* Find bounding bins */
  uint32_t idx = 0;
  for (uint32_t i = 0; i < vsf->n_bins - 1; i++) {
    if (r_target >= vsf->r_centres[i] && r_target <= vsf->r_centres[i + 1]) {
      idx = i;
      break;
    }
  }

  sif_real r0 = vsf->r_centres[idx], r1 = vsf->r_centres[idx + 1];
  sif_real v0 = vsf->vsf[idx], v1 = vsf->vsf[idx + 1];
  sif_real e0 = vsf->err[idx], e1 = vsf->err[idx + 1];

  /* Use Log-Log interpolation for heavily skewed VSF data, fallback to linear
   * if zeros exist */
  if (v0 > 0.0f && v1 > 0.0f) {
    sif_real t = (SIF_REAL_LOG(r_target) - SIF_REAL_LOG(r0)) /
                 (SIF_REAL_LOG(r1) - SIF_REAL_LOG(r0));
    *out_val = SIF_REAL_EXP(
      SIF_REAL_LOG(v0) + t * (SIF_REAL_LOG(v1) - SIF_REAL_LOG(v0)));
    *out_err = e0 + t * (e1 - e0); /* Linear interp for errors is sufficient */
  } else {
    sif_real t = (r_target - r0) / (r1 - r0);
    *out_val = v0 + t * (v1 - v0);
    *out_err = e0 + t * (e1 - e0);
  }
}

sif_size_function_t* sif_size_function_combine(const sif_size_function_t** vsfs,
  uint32_t n_vsfs, uint32_t master_bins, const sif_interval_t* domains,
  sif_option options) {

  if (!vsfs || n_vsfs == 0 || master_bins == 0) {
    SIF_LOG_ERROR(TAG, "invalid arguments to combine");
    return NULL;
  }

  for (uint32_t i = 0; i < n_vsfs; i++) {
    if (!vsfs[i] || vsfs[i]->n_bins == 0) {
      SIF_LOG_ERROR(TAG, "size function %u is missing or empty", i);
      return NULL;
    }
  }

  const uint32_t merge_strategy = (options & SIF__VSF_MERGE_MASK);
  const bool use_ln_bins = (options & SIF__VSF_BIN_MASK) == SIF_VSF_BIN_LN;

  /* The mask admits four values and only three are defined. An unrecognised
   * one used to match none of the branches below, leaving every master bin at
   * whatever the allocator returned -- a result-shaped object full of nothing.
   */
  if (merge_strategy != SIF_VSF_MERGE_MEAN &&
      merge_strategy != SIF_VSF_MERGE_MEDIAN &&
      merge_strategy != SIF_VSF_MERGE_STITCH) {
    SIF_LOG_ERROR(
      TAG, "unrecognised merge strategy in the options bitmask");
    return NULL;
  }

  /* 1. Determine absolute bounds across all domains */
  sif_real abs_min = SIF_REAL_MAX_VAL;
  sif_real abs_max = -SIF_REAL_MAX_VAL;

  for (uint32_t i = 0; i < n_vsfs; i++) {
    sif_real current_min = domains ? domains[i].min : vsfs[i]->r_min;
    sif_real current_max = domains ? domains[i].max : vsfs[i]->r_max;
    if (current_min < abs_min)
      abs_min = current_min;
    if (current_max > abs_max)
      abs_max = current_max;
  }

  if (abs_min >= abs_max)
    return NULL;

  /* 2. Allocate the Master VSF. counts stay zero: raw void counts are not
   * meaningful once several catalogues have been interpolated onto a shared
   * grid. */
  sif_size_function_t* master = sif__size_function_alloc(master_bins);
  if (!master)
    return NULL;

  master->options = options;
  master->r_min = abs_min;
  master->r_max = abs_max;

  /* 3. Build the Master Grid */
  if (use_ln_bins) {
    sif_real log_rmin = SIF_REAL_LOG(abs_min);
    sif_real log_rmax = SIF_REAL_LOG(abs_max);
    sif_real dlogr = (log_rmax - log_rmin) / (sif_real)master_bins;
    for (uint32_t i = 0; i <= master_bins; i++)
      master->r_edges[i] = SIF_REAL_EXP(log_rmin + i * dlogr);
    for (uint32_t i = 0; i < master_bins; i++)
      master->r_centres[i] = SIF_REAL_EXP(log_rmin + (i + 0.5f) * dlogr);
  } else {
    sif_real dr = (abs_max - abs_min) / (sif_real)master_bins;
    for (uint32_t i = 0; i <= master_bins; i++)
      master->r_edges[i] = abs_min + i * dr;
    for (uint32_t i = 0; i < master_bins; i++)
      master->r_centres[i] = abs_min + (i + 0.5f) * dr;
  }

  /* 4. Interpolate and Merge */
  sif_real* temp_vals = malloc((size_t)n_vsfs * sizeof(sif_real));
  sif_real* temp_errs = malloc((size_t)n_vsfs * sizeof(sif_real));

  if (!temp_vals || !temp_errs) {
    free(temp_vals);
    free(temp_errs);
    sif_size_function_free(master);
    return NULL;
  }

  for (uint32_t b = 0; b < master_bins; b++) {
    sif_real r_target = master->r_centres[b];
    uint32_t valid_count = 0;

    /* Gather data from all catalogues that are valid at this radius */
    for (uint32_t i = 0; i < n_vsfs; i++) {
      sif_real current_min = domains ? domains[i].min : vsfs[i]->r_min;
      sif_real current_max = domains ? domains[i].max : vsfs[i]->r_max;

      if (r_target >= current_min && r_target <= current_max) {
        interpolate_vsf(
          vsfs[i], r_target, &temp_vals[valid_count], &temp_errs[valid_count]);
        valid_count++;

        /* If Stitch mode, the first valid catalogue takes priority and we break
         */
        if (merge_strategy == SIF_VSF_MERGE_STITCH)
          break;
      }
    }

    if (valid_count == 0) {
      master->vsf[b] = 0.0f;
      master->err[b] = 0.0f;
      continue;
    }

    /* Apply requested statistical operation */
    if (merge_strategy == SIF_VSF_MERGE_STITCH || valid_count == 1) {
      master->vsf[b] = temp_vals[0];
      master->err[b] = temp_errs[0];
    } else if (merge_strategy == SIF_VSF_MERGE_MEAN) {
      double sum_v = 0.0, sum_e2 = 0.0;
      for (uint32_t k = 0; k < valid_count; k++) {
        sum_v += temp_vals[k];
        sum_e2 += temp_errs[k] * temp_errs[k];
      }
      master->vsf[b] = (sif_real)(sum_v / valid_count);
      master->err[b] = (sif_real)(SIF_REAL_SQRT(sum_e2) / valid_count);
    } else if (merge_strategy == SIF_VSF_MERGE_MEDIAN) {
      sif_sort_real_array(temp_vals, valid_count);

      /* An even count has no single middle element, and taking the upper one
       * biases the merge high -- consistently, in the same direction, for
       * every bin. Averaging the two is the definition every other tool uses.
       */
      if (valid_count % 2 == 0) {
        const double a = (double)temp_vals[valid_count / 2 - 1];
        const double b_val = (double)temp_vals[valid_count / 2];
        master->vsf[b] = (sif_real)(0.5 * (a + b_val));
      } else {
        master->vsf[b] = temp_vals[valid_count / 2];
      }

      /* The errors are not re-sorted alongside the values, which does not
       * matter because only their mean is taken: a stable proxy for the
       * spread of a median without bootstrapping it. */
      double sum_e = 0.0;
      for (uint32_t k = 0; k < valid_count; k++)
        sum_e += temp_errs[k];
      master->err[b] = (sif_real)(sum_e / valid_count);
    }
  }

  free(temp_vals);
  free(temp_errs);

  SIF_LOG_INFO(
    TAG, "size function: %u combined into %u bins", n_vsfs, master_bins);
  return master;
}
