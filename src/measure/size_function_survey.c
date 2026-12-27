/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * The size function of a survey: voids with enough of their sphere observed,
 * each counted as 1 / V_eff(R), the volume it could have been centred in and
 * still be kept.
 *
 * V_eff comes from void centres tried over the footprint (survey_internal.h),
 * at a table of radii, and from the kind of centre the
 * catalogue has: the finder leaves an unrefined void exactly on a grid node,
 * and near the footprint's edge the share of nodes that are kept is not that of
 * all points.
 *
 * The covariance is a jackknife over patches of sky, each as deep as the
 * survey: cutting it in depth too would put how voids evolve along the line of
 * sight into the covariance. Patches cannot all have the same V_eff(R), so
 * leaving one out takes its own away from the total, and every void left is
 * weighted again.
 */

#include "sif/measure/size_function.h"

#include "core/threads_internal.h"
#include "finder/exodus_internal.h"
#include "measure/size_function_internal.h"
#include "measure/survey_internal.h"
#include "sif/utils/logger.h"
#include "structures/results_internal.h"
#include "utils/logger_internal.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAG "measure.size_function"

/*
 * V_eff is measured at radii this far apart in ln R, from SCALED_CELLS up. The
 * finder measures the footprint of a smaller void on a lattice of fixed
 * spacing, half a cell, so V_eff changes only at the radii that take in more of
 * its points, and one value from each to the next is all there is to know:
 * coordinates are odd numbers of half spacings, so those are
 * (R / spacing)^2 = 3/4 + 2 k.
 */
#define RUNG_STEP    0.05
#define SCALED_CELLS 4.0
#define FIXED_STEPS  32u /* k below SCALED_CELLS */

/* Midpoints a bin's effective volume is averaged over. */
#define BIN_SAMPLES 16

/* Directions the patches are drawn from, at most: they only have to say where
 * the footprint is. */
#define PATCH_POINTS 200000u

/* The fewest centres a patch's V_eff is measured with. */
#define CENTRES_PER_PATCH 100u

/* A void's footprint measured again may differ by a plane of its lattice, when
 * rounding moves it across a cell's face: under 0.1 of the sphere. Voids that
 * differ by more were found on another footprint; more than 1 in 100, and it is
 * not the finder's. No more than FOOTPRINTS_CHECKED are measured. */
#define FOOTPRINT_TOLERANCE 0.1
#define FOOTPRINTS_CHECKED  20000u

/* Logs, and returns SIF_ERR_INVALID for the caller to pass on. */
#define REFUSE(...)                                                            \
  do {                                                                         \
    SIF_LOG_ERROR(TAG, __VA_ARGS__);                                           \
    return SIF_ERR_INVALID;                                                    \
  } while (0)

/* --- patches of sky --- */

/* A plane through the observer: directions with axis . d < at on one side. */
typedef struct {
  double axis[3];
  double at;
} split_t;

typedef struct {
  double key;
  uint32_t i;
} keyed_t;

static int by_key(const void* a, const void* b) {
  const keyed_t *p = a, *q = b;
  if (p->key != q->key)
    return p->key < q->key ? -1 : 1;
  return p->i < q->i ? -1 : p->i > q->i;
}

static double dot(const double a[3], const double b[3]) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/*
 * Cuts the points into n_patches of equal numbers, by halving each part across
 * the direction it is longest in. The n_patches - 1 cuts are written in
 * pre-order: a part's own, those of its first side, those of its second.
 */
static void split_sky(const double (*dirs)[3], keyed_t* points, uint64_t n,
  uint32_t n_patches, split_t* splits) {
  if (n_patches < 2)
    return;

  double mean[3] = {0}, spread[3][3] = {{0}}, val[3], vec[3][3];
  for (uint64_t p = 0; p < n; p++)
    for (int a = 0; a < 3; a++)
      mean[a] += dirs[points[p].i][a] / (double)n;
  for (uint64_t p = 0; p < n; p++)
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++)
        spread[a][b] += (dirs[points[p].i][a] - mean[a]) *
                        (dirs[points[p].i][b] - mean[b]) / (double)n;
  sif__sym3_eigen(spread, val, vec);
  int longest = 0;
  for (int a = 1; a < 3; a++)
    if (val[a] > val[longest])
      longest = a;
  memcpy(splits->axis, vec[longest], sizeof splits->axis);

  for (uint64_t p = 0; p < n; p++)
    points[p].key = dot(splits->axis, dirs[points[p].i]);
  qsort(points, n, sizeof *points, by_key);

  const uint32_t first = n_patches / 2;
  const uint64_t cut = n * first / n_patches;
  splits->at = 0.5 * (points[cut - 1].key + points[cut].key);
  split_sky(dirs, points, cut, first, splits + 1);
  split_sky(dirs, points + cut, n - cut, n_patches - first, splits + first);
}

static uint32_t patch_of(
  const split_t* splits, uint32_t n_patches, const double dir[3]) {
  uint32_t patch = 0;
  while (n_patches > 1) {
    const uint32_t first = n_patches / 2;
    if (dot(splits->axis, dir) < splits->at) {
      splits += 1;
      n_patches = first;
    } else {
      splits += first;
      patch += first;
      n_patches -= first;
    }
  }
  return patch;
}

/* --- one footprint --- */

typedef struct {
  const sif_survey_footprint_t* in;
  sif__survey_mask_t mask;
  double observer[3]; /* in the box */

  uint32_t first_patch;
  uint32_t n_patches; /* 1, and no splits, without a covariance */
  split_t* splits;

  /* The radii V_eff is measured at: the steps from first_step of the fixed
   * lattice, n_steps of them, then RUNG_STEP apart from ln_scaled. */
  uint32_t first_step;
  uint32_t n_steps;
  uint32_t n_rungs;
  double ln_scaled;

  /* V_eff there, a row of every patch and then their sum for each radius, for
   * centres anywhere [0] and on nodes [1]; NULL until asked for. */
  double* volumes[2];
} footprint_t;

static uint32_t footprint_patch(
  const footprint_t* f, double x, double y, double z) {
  double d[3] = {x - f->observer[0], y - f->observer[1], z - f->observer[2]};
  const double r = sqrt(dot(d, d));
  for (int k = 0; r > 0.0 && k < 3; k++)
    d[k] /= r;
  return patch_of(f->splits, f->n_patches, d);
}

static int footprint_split(footprint_t* f, uint32_t n_centres) {
  if (f->n_patches < 2)
    return SIF_OK;

  sif__survey_centres_t c = {0};
  int status = sif__survey_centres_draw(
    &c, &f->mask, false, n_centres < PATCH_POINTS ? n_centres : PATCH_POINTS);
  if (status != SIF_OK)
    return status;

  double (*dirs)[3] = malloc((size_t)c.n * sizeof *dirs);
  keyed_t* points = malloc((size_t)c.n * sizeof *points);
  f->splits = malloc((size_t)(f->n_patches - 1) * sizeof *f->splits);
  if (!dirs || !points || !f->splits) {
    SIF_LOG_ERROR(TAG, "failed to allocate %u patches of sky", f->n_patches);
    status = SIF_ERR_ALLOC;
  } else {
    for (uint32_t i = 0; i < c.n; i++) {
      for (int k = 0; k < 3; k++)
        dirs[i][k] = (double)c.xyz[3 * (size_t)i + k] - f->observer[k];
      const double r = sqrt(dot(dirs[i], dirs[i]));
      for (int k = 0; r > 0.0 && k < 3; k++)
        dirs[i][k] /= r;
      points[i].i = i;
    }
    split_sky((const double (*)[3])dirs, points, c.n, f->n_patches, f->splits);
  }
  free(dirs);
  free(points);
  free(c.xyz);
  return status;
}

/* The step of the fixed lattice a radius is on. No void is smaller than a cell,
 * and the lattice has no point in a sphere much smaller. */
static uint32_t step_of(const footprint_t* f, double r) {
  const double x = 2.0 * fmax(r / (double)f->mask.cell, 1.0);
  const double k = floor(0.5 * (x * x - 0.75));
  return k < FIXED_STEPS - 1 ? (uint32_t)k : FIXED_STEPS - 1;
}

static void footprint_rungs(footprint_t* f, double r_min, double r_max) {
  const double scaled = SCALED_CELLS * (double)f->mask.cell;
  f->first_step = step_of(f, r_min);
  f->n_steps = r_min < scaled ? step_of(f, r_max) - f->first_step + 1 : 0;
  f->ln_scaled = log(fmax(scaled, r_min));
  f->n_rungs = f->n_steps;
  if (r_max >= scaled)
    f->n_rungs += 2 + (uint32_t)((log(r_max) - f->ln_scaled) / RUNG_STEP);
}

static double rung_radius(const footprint_t* f, uint32_t i) {
  if (i < f->n_steps) /* half way through the step, in R^2 */
    return 0.5 * (double)f->mask.cell *
           sqrt(1.75 + 2.0 * (double)(f->first_step + i));
  return exp(f->ln_scaled + RUNG_STEP * (double)(i - f->n_steps));
}

/* Where a radius falls: rung i, and how far to the next. */
typedef struct {
  uint32_t i;
  double u;
} rung_t;

static rung_t rung_of(const footprint_t* f, double r) {
  if (f->n_steps > 0 &&
      (r < SCALED_CELLS * (double)f->mask.cell || f->n_rungs == f->n_steps)) {
    const uint32_t step = step_of(f, r);
    const uint32_t i = step > f->first_step ? step - f->first_step : 0;
    return (rung_t){i < f->n_steps ? i : f->n_steps - 1, 0.0};
  }
  const uint32_t last = f->n_rungs - f->n_steps - 2;
  const double t =
    fmin(fmax((log(r) - f->ln_scaled) / RUNG_STEP, 0.0), last + 1.0);
  const uint32_t i = t < last ? (uint32_t)t : last;
  return (rung_t){f->n_steps + i, t - (double)i};
}

/* Straight lines in V, so that the patches' add up to the whole's. */
static double volume_at(
  const footprint_t* f, bool on_nodes, uint32_t patch, rung_t at) {
  const size_t row = (size_t)f->n_patches + 1;
  const double* v = f->volumes[on_nodes] + at.i * row + patch;
  return at.u > 0.0 ? (1.0 - at.u) * v[0] + at.u * v[row] : v[0];
}

static int footprint_volumes(
  footprint_t* f, bool on_nodes, sif_real min_footprint, uint32_t n_centres) {
  if (f->volumes[on_nodes])
    return SIF_OK;

  sif__survey_centres_t c = {0};
  int status = sif__survey_centres_draw(&c, &f->mask, on_nodes, n_centres);
  if (status != SIF_OK)
    return status;
  const size_t row = (size_t)f->n_patches + 1;
  double* volumes = calloc(f->n_rungs * row, sizeof(double));
  uint32_t* patch = malloc((size_t)c.n * sizeof *patch);
  uint8_t* kept = malloc(c.n);
  if (!volumes || !patch || !kept) {
    SIF_LOG_ERROR(TAG, "failed to allocate the effective volumes");
    free(volumes);
    status = SIF_ERR_ALLOC;
    goto done;
  }

#pragma omp parallel for SIF_OMP_TEAM schedule(static)
  for (uint32_t i = 0; i < c.n; i++) {
    const sif_real* x = c.xyz + 3 * (size_t)i;
    patch[i] = footprint_patch(f, (double)x[0], (double)x[1], (double)x[2]);
  }
  for (uint32_t r = 0; r < f->n_rungs; r++) {
    double* v = volumes + r * row;
    sif__survey_centres_try(
      &f->mask, &c, (sif_real)rung_radius(f, r), min_footprint, kept);
    for (uint32_t i = 0; i < c.n; i++)
      v[patch[i]] += kept[i];
    for (uint32_t k = 0; k < f->n_patches; k++) {
      v[k] *= c.volume;
      v[f->n_patches] += v[k];
    }
  }
  f->volumes[on_nodes] = volumes;

done:
  free(patch);
  free(kept);
  free(c.xyz);
  return status;
}

/*
 * Whether the catalogue was found on this footprint, by measuring its voids'
 * again: a mesh of the data, another grid or the wrong offset would all give a
 * size function, and a wrong one. *on_nodes says whether most of its voids are
 * on the grid's nodes.
 */
static int footprint_check(
  const footprint_t* f, const sif_catalogue_t* cat, bool* on_nodes) {

  *on_nodes = false;
  if (cat->n_voids == 0)
    return SIF_OK;
  if (cat->units != SIF_COORDINATES_CARTESIAN)
    REFUSE("catalogue: in sky coordinates (expected Cartesian ones)");
  if (!cat->footprint)
    REFUSE("catalogue: no footprints (expected one from the survey finder)");

  const uint64_t step = 1 + (cat->n_voids - 1) / FOOTPRINTS_CHECKED;
  const uint64_t n = (cat->n_voids + step - 1) / step;
  const double cell = (double)f->mask.cell;
  /* The second term is what positions lose to a float across the box. */
  const double close = 0.02 + 4e-7 * (double)f->mask.n_cells;
  uint64_t tested = 0, differ = 0, nodes = 0, lost = 0;

#pragma omp parallel for SIF_OMP_TEAM schedule(static)                         \
  reduction(+ : tested, differ, nodes, lost)
  for (uint64_t s = 0; s < n; s++) {
    const uint64_t i = s * step;
    if (cat->footprint[i] < 0.0f)
      continue;
    const sif_real c[3] = {cat->cx[i] + f->in->offset[0],
      cat->cy[i] + f->in->offset[1], cat->cz[i] + f->in->offset[2]};
    if (!isfinite((double)c[0] + (double)c[1] + (double)c[2]) ||
        !isfinite((double)cat->radii[i])) {
      lost++;
      continue;
    }
    tested++;
    const double again =
      (double)sif__exodus_survey_sphere_footprint(f->mask.occupied,
        f->mask.n_cells, f->mask.cell, f->mask.box, c, cat->radii[i]);
    differ += fabs(again - (double)cat->footprint[i]) > FOOTPRINT_TOLERANCE;
    bool node = true;
    for (int k = 0; k < 3; k++) {
      const double x = (double)c[k] / cell;
      node = node && fabs(x - round(x)) < close;
    }
    nodes += node;
  }

  if (lost > 0)
    REFUSE(
      "catalogue: %" PRIu64 " voids without a finite centre and radius", lost);
  if (tested == 0)
    REFUSE("catalogue: footprints not measured (expected the survey finder's)");
  if (differ > tested / 100)
    REFUSE("catalogue: the footprints of %" PRIu64 " voids in %" PRIu64
           " are not those of this random_mesh, grid and offset (expected the "
           "survey finder's own)",
      differ, tested);
  *on_nodes = 2 * nodes > tested;
  return SIF_OK;
}

/* --- the measurement --- */

/* A void that counts. */
typedef struct {
  uint32_t bin;
  uint32_t patch;
  double volume; /* V_eff at its radius */
} counted_t;

/* V_eff at radius r, of every footprint, and where it falls in each. */
static double total_volume(const footprint_t* footprints, const bool* on_nodes,
  uint32_t n_surveys, double r, rung_t* at) {
  double v = 0.0;
  for (uint32_t s = 0; s < n_surveys; s++) {
    const footprint_t* f = &footprints[s];
    at[s] = rung_of(f, r);
    v += volume_at(f, on_nodes[s], f->n_patches, at[s]);
  }
  return v;
}

/* One size function: its bins from @p first of @p all, and, with a covariance,
 * the values without each patch into @p without, n_regions x all->n_bins. */
static int measure_one(sif_size_function_t* all, uint32_t first,
  const sif_catalogue_t* const* cats, const footprint_t* footprints,
  const bool* on_nodes, uint32_t n_surveys, const sif_real* edges,
  uint32_t n_bins, sif_real min_footprint, uint32_t n_regions,
  double* without) {

  uint64_t n_voids = 0;
  for (uint32_t s = 0; s < n_surveys; s++)
    n_voids += cats[s]->n_voids;
  /* One entry more, for the bins' own volumes. */
  counted_t* counted = malloc((n_voids + 1) * sizeof *counted);
  rung_t* rungs = malloc((n_voids + 1) * n_surveys * sizeof *rungs);
  double* sums = calloc(2 * (size_t)n_bins, sizeof(double));
  if (!counted || !rungs || !sums) {
    SIF_LOG_ERROR(TAG, "failed to allocate %" PRIu64 " voids", n_voids);
    free(counted);
    free(rungs);
    free(sums);
    return SIF_ERR_ALLOC;
  }

  uint64_t n_counted = 0, no_volume = 0;
  for (uint32_t s = 0; s < n_surveys; s++) {
    const footprint_t* f = &footprints[s];
    const sif_catalogue_t* cat = cats[s];
    for (uint64_t i = 0; i < cat->n_voids; i++) {
      if (!(cat->footprint[i] >= min_footprint))
        continue;
      const int64_t b = sif__vsf_bin_of(edges, n_bins, cat->radii[i]);
      if (b < 0)
        continue;
      const double v = total_volume(footprints, on_nodes, n_surveys,
        (double)cat->radii[i], rungs + n_counted * n_surveys);
      if (!(v > 0.0)) {
        no_volume++;
        continue;
      }
      uint32_t patch = 0;
      if (n_regions > 0) {
        patch =
          f->first_patch + footprint_patch(f,
                             (double)cat->cx[i] + (double)f->in->offset[0],
                             (double)cat->cy[i] + (double)f->in->offset[1],
                             (double)cat->cz[i] + (double)f->in->offset[2]);
        all->region_counts[(size_t)patch * all->n_bins + first + (size_t)b]++;
      }
      all->counts[first + b]++;
      sums[2 * b] += 1.0 / v;
      sums[2 * b + 1] += 1.0 / (v * v);
      counted[n_counted++] = (counted_t){(uint32_t)b, patch, v};
    }
  }
  if (no_volume)
    SIF_LOG_WARNING(TAG,
      "%" PRIu64 " voids with footprint >= %g where the effective volume is 0: "
      "left out",
      no_volume, (double)min_footprint);

  for (uint32_t b = 0; b < n_bins; b++) {
    const double width = sif__vsf_bin_width(edges + b, all->units);
    all->r_centres[first + b] = sif__vsf_bin_centre(edges + b, all->units);
    all->values[first + b] = (sif_real)(sums[2 * b] / width);
    all->poisson_error[first + b] = (sif_real)(sqrt(sums[2 * b + 1]) / width);

    double mean = 0.0;
    for (int q = 0; q < BIN_SAMPLES; q++) {
      const double t = (q + 0.5) / BIN_SAMPLES * width;
      const double r = all->units == SIF_VSF_UNITS_LN_R
                         ? (double)edges[b] * exp(t)
                         : (double)edges[b] + t;
      mean += total_volume(footprints, on_nodes, n_surveys, r,
                rungs + n_voids * n_surveys) /
              BIN_SAMPLES;
    }
    all->effective_volume[first + b] = (sif_real)mean;
  }

  for (uint32_t s = 0; n_regions > 0 && s < n_surveys; s++) {
    const footprint_t* f = &footprints[s];
#pragma omp parallel for SIF_OMP_TEAM schedule(static)
    for (uint32_t k = 0; k < f->n_patches; k++) {
      const uint32_t region = f->first_patch + k;
      double* row = without + (size_t)region * all->n_bins + first;
      for (uint64_t i = 0; i < n_counted; i++) {
        if (counted[i].patch == region)
          continue;
        const double v = counted[i].volume -
                         volume_at(f, on_nodes[s], k, rungs[i * n_surveys + s]);
        /* Not the rounding of a difference that is 0. */
        if (v > 1e-9 * counted[i].volume)
          row[counted[i].bin] += 1.0 / v;
      }
      for (uint32_t b = 0; b < n_bins; b++)
        row[b] /= sif__vsf_bin_width(edges + b, all->units);
    }
  }

  free(counted);
  free(rungs);
  free(sums);
  return SIF_OK;
}

/* (N - 1) / N times the scatter of the values without each patch. */
static void jackknife(sif_size_function_t* all, double* without) {
  const size_t n = all->n_bins, n_patches = all->n_regions;
  for (size_t i = 0; i < n; i++) {
    double mean = 0.0;
    for (size_t k = 0; k < n_patches; k++)
      mean += without[k * n + i] / (double)n_patches;
    for (size_t k = 0; k < n_patches; k++)
      without[k * n + i] -= mean;
  }
  const double scale = (double)(n_patches - 1) / (double)n_patches;
  for (size_t i = 0; i < n; i++)
    for (size_t j = i; j < n; j++) {
      double sum = 0.0;
      for (size_t k = 0; k < n_patches; k++)
        sum += without[k * n + i] * without[k * n + j];
      all->covariance[i * n + j] = all->covariance[j * n + i] = scale * sum;
    }
}

static int check_input(const sif_catalogue_t* const* cats, uint32_t n_vsfs,
  const sif_survey_footprint_t* surveys, uint32_t n_surveys,
  const sif_real* const* r_edges, const uint32_t* n_bins,
  sif_real min_footprint, bool covariance, uint32_t n_regions,
  const sif_real* observer, uint32_t n_centres, sif_vsf_units_t units,
  sif_vsf_join_t join) {

  if (!cats || n_vsfs == 0)
    REFUSE("cats: none (expected at least one catalogue)");
  if (!surveys || n_surveys == 0)
    REFUSE("surveys: none (expected at least one footprint)");
  if (!r_edges || !n_bins)
    REFUSE("%s: NULL", !r_edges ? "r_edges" : "n_bins");
  for (uint64_t c = 0; c < (uint64_t)n_vsfs * n_surveys; c++)
    if (!cats[c])
      REFUSE("cats[%" PRIu64 "]: NULL", c);
  if (units != SIF_VSF_UNITS_LN_R && units != SIF_VSF_UNITS_R)
    REFUSE("units: %d (expected a sif_vsf_units_t)", (int)units);
  if (join != SIF_VSF_JOIN_NONE && join != SIF_VSF_JOIN_INDEPENDENT)
    REFUSE("join: %s (expected none or independent, for a survey)",
      join == SIF_VSF_JOIN_INVERTED_PHASES ? "inverted phases" : "unknown");
  if ((join == SIF_VSF_JOIN_NONE) != (n_surveys == 1))
    REFUSE("join: %s, for %u footprint%s",
      join == SIF_VSF_JOIN_NONE ? "none" : "independent", n_surveys,
      n_surveys == 1 ? "" : "s");
  if (!(min_footprint >= 0.0f && min_footprint <= 1.0f))
    REFUSE("min_footprint: %g (expected 0 to 1)", (double)min_footprint);
  for (uint32_t s = 0; s < n_surveys; s++)
    for (int k = 0; k < 3; k++)
      if (!isfinite((double)surveys[s].offset[k]))
        REFUSE(
          "offset[%d]: %g (expected finite)", k, (double)surveys[s].offset[k]);
  if (n_centres == 0)
    REFUSE("n_centres: 0 (expected at least 1)");

  if (covariance) {
    if (n_regions < 2 || n_regions < n_surveys)
      REFUSE("n_regions: %u (expected at least 2, and one for each footprint)",
        n_regions);
    if (n_centres / CENTRES_PER_PATCH < n_regions)
      REFUSE("n_centres: %u for %u regions (expected at least %u each)",
        n_centres, n_regions, CENTRES_PER_PATCH);
    for (int k = 0; observer && k < 3; k++)
      if (!isfinite((double)observer[k]))
        REFUSE("observer[%d]: %g (expected finite)", k, (double)observer[k]);
  }

  uint64_t n_total = 0;
  for (uint32_t v = 0; v < n_vsfs; v++) {
    const int status = sif__vsf_check_edges(r_edges[v], n_bins[v], units);
    if (status != SIF_OK)
      return status;
    n_total += n_bins[v];
  }
  if (n_total + n_vsfs > UINT32_MAX)
    REFUSE("n_bins: %" PRIu64 " in all (too many)", n_total);
  return SIF_OK;
}

/* One patch each, and every other to the footprint whose patches are the
 * largest. */
static void share_patches(
  footprint_t* footprints, uint32_t n_surveys, uint32_t n_regions) {
  for (uint32_t s = 0; s < n_surveys; s++)
    footprints[s].n_patches = 1;
  for (uint32_t given = n_surveys; given < n_regions; given++) {
    uint32_t largest = 0;
    double most = 0.0;
    for (uint32_t s = 0; s < n_surveys; s++) {
      const sif__survey_mask_t* m = &footprints[s].mask;
      const double each = (double)m->n_occupied * pow((double)m->cell, 3.0) /
                          footprints[s].n_patches;
      if (each > most) {
        most = each;
        largest = s;
      }
    }
    footprints[largest].n_patches++;
  }
  for (uint32_t s = 1; s < n_surveys; s++)
    footprints[s].first_patch =
      footprints[s - 1].first_patch + footprints[s - 1].n_patches;
}

/* A real as it was typed: 0.9, not the 0.89999998 a float holds. */
static double as_given(sif_real v) {
  char text[32];
  snprintf(text, sizeof text, "%.*g", sizeof(sif_real) == 8 ? 17 : 7,
    (double)v);
  return strtod(text, NULL);
}

/* The size functions end to end, as sif__size_function_set_split() takes them;
 * without a covariance if n_regions is 0. NULL with the error's status set. */
static sif_size_function_t* measure(const sif_catalogue_t* const* cats,
  uint32_t n_vsfs, const sif_survey_footprint_t* surveys, uint32_t n_surveys,
  const sif_real* const* r_edges, const uint32_t* n_bins,
  sif_real min_footprint, uint32_t n_regions, const sif_real* observer,
  uint32_t n_centres, sif_vsf_units_t units, sif_vsf_join_t join) {

  sif_size_function_t* all = NULL;
  double* without = NULL;
  footprint_t* footprints = calloc(n_surveys, sizeof *footprints);
  bool* on_nodes = calloc((size_t)n_vsfs * n_surveys, sizeof *on_nodes);
  int status = SIF_ERR_ALLOC;
  if (!footprints || !on_nodes) {
    SIF_LOG_ERROR(TAG, "failed to allocate %u footprints", n_surveys);
    goto done;
  }

  /* 1. The footprints, and that they are the catalogues' own. */
  for (uint32_t s = 0; s < n_surveys; s++) {
    footprint_t* f = &footprints[s];
    f->in = &surveys[s];
    for (int k = 0; k < 3; k++)
      f->observer[k] =
        (double)surveys[s].offset[k] + (observer ? (double)observer[k] : 0.0);
    status =
      sif__survey_mask_open(&f->mask, surveys[s].random_mesh, surveys[s].grid);
    for (uint32_t v = 0; status == SIF_OK && v < n_vsfs; v++) {
      const size_t c = (size_t)v * n_surveys + s;
      status = footprint_check(f, cats[c], &on_nodes[c]);
    }
    if (status != SIF_OK)
      goto done;
  }
  share_patches(footprints, n_surveys, n_regions);
  for (uint32_t s = 0; s < n_surveys; s++) {
    status = footprint_split(&footprints[s], n_centres);
    if (status != SIF_OK)
      goto done;
  }

  /* 2. The radii V_eff is measured at, through every size function's bins. */
  uint32_t n_total = 0;
  double r_min = INFINITY, r_max = 0.0;
  for (uint32_t v = 0; v < n_vsfs; v++) {
    n_total += n_bins[v];
    r_min = fmin(r_min, (double)r_edges[v][0]);
    r_max = fmax(r_max, (double)r_edges[v][n_bins[v]]);
  }
  for (uint32_t s = 0; s < n_surveys; s++)
    footprint_rungs(&footprints[s], r_min, r_max);

  status = SIF_ERR_ALLOC;
  without = calloc(n_regions ? (size_t)n_regions * n_total : 1, sizeof(double));
  if (!without) {
    SIF_LOG_ERROR(TAG, "failed to allocate %u regions", n_regions);
    goto done;
  }

  all = n_regions ? sif__size_function_joined_alloc(n_total, n_vsfs, n_regions)
                  : sif__size_function_alloc(n_total, true);
  if (!all || sif__size_function_reserve_effective_volume(all) != SIF_OK)
    goto done;
  all->units = units;
  all->source = SIF_VSF_SOURCE_SURVEY;
  all->join = join;
  all->n_boxes = n_surveys;
  if (n_regions)
    all->method = SIF_VSF_METHOD_JACKKNIFE;
  status = sif_size_function_meta_real_set(
    all, "min_footprint", as_given(min_footprint));
  if (status != SIF_OK)
    goto done;

  /* 3. Each size function. */
  uint32_t first = 0;
  for (uint32_t v = 0; v < n_vsfs; v++) {
    const size_t c = (size_t)v * n_surveys;
    for (uint32_t s = 0; s < n_surveys; s++) {
      status = footprint_volumes(
        &footprints[s], on_nodes[c + s], min_footprint, n_centres);
      if (status != SIF_OK)
        goto done;
    }
    memcpy(all->r_edges + first + v, r_edges[v],
      ((size_t)n_bins[v] + 1) * sizeof(sif_real));
    status = measure_one(all, first, cats + c, footprints, on_nodes + c,
      n_surveys, r_edges[v], n_bins[v], min_footprint, n_regions, without);
    if (status != SIF_OK)
      goto done;
    sif__vsf_warn_if_empty(all, r_edges[v], first, n_bins[v]);
    first += n_bins[v];
  }

  if (n_regions) {
    jackknife(all, without);
    if (n_regions <= n_total)
      SIF_LOG_WARNING(TAG,
        "n_regions: %u regions for %u bins, the covariance cannot be inverted. "
        "Use more regions or fewer bins.",
        n_regions, n_total);
  }

done:
  for (uint32_t s = 0; footprints && s < n_surveys; s++) {
    sif__survey_mask_close(&footprints[s].mask);
    free(footprints[s].splits);
    free(footprints[s].volumes[0]);
    free(footprints[s].volumes[1]);
  }
  free(footprints);
  free(on_nodes);
  free(without);
  if (status == SIF_OK)
    return all;
  sif__error_status_set(status);
  sif_size_function_free(all);
  return NULL;
}

sif_size_function_t* sif_size_function_survey_poisson(
  const sif_catalogue_t* const* cats, const sif_survey_footprint_t* surveys,
  uint32_t n_surveys, const sif_real* r_edges, uint32_t n_bins,
  sif_real min_footprint, uint32_t n_centres, sif_vsf_units_t units,
  sif_vsf_join_t join) {
  if (check_input(cats, 1, surveys, n_surveys, &r_edges, &n_bins, min_footprint,
        false, 0, NULL, n_centres, units, join) != SIF_OK) {
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  return measure(cats, 1, surveys, n_surveys, &r_edges, &n_bins, min_footprint,
    0, NULL, n_centres, units, join);
}

sif_size_function_t* sif_size_function_survey_covariance(
  const sif_catalogue_t* const* cats, const sif_survey_footprint_t* surveys,
  uint32_t n_surveys, const sif_real* r_edges, uint32_t n_bins,
  sif_real min_footprint, uint32_t n_regions, const sif_real observer[3],
  uint32_t n_centres, sif_vsf_units_t units, sif_vsf_join_t join) {
  if (check_input(cats, 1, surveys, n_surveys, &r_edges, &n_bins, min_footprint,
        true, n_regions, observer, n_centres, units, join) != SIF_OK) {
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  /* One size function laid end to end is that size function. */
  return measure(cats, 1, surveys, n_surveys, &r_edges, &n_bins, min_footprint,
    n_regions, observer, n_centres, units, join);
}

sif_size_function_set_t* sif_size_function_set_survey_covariance(
  const sif_catalogue_t* const* cats, uint32_t n_vsfs,
  const sif_survey_footprint_t* surveys, uint32_t n_surveys,
  const sif_real* const* r_edges, const uint32_t* n_bins,
  sif_real min_footprint, uint32_t n_regions, const sif_real observer[3],
  uint32_t n_centres, sif_vsf_units_t units, sif_vsf_join_t join) {
  if (check_input(cats, n_vsfs, surveys, n_surveys, r_edges, n_bins,
        min_footprint, true, n_regions, observer, n_centres, units,
        join) != SIF_OK) {
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  sif_size_function_t* all = measure(cats, n_vsfs, surveys, n_surveys, r_edges,
    n_bins, min_footprint, n_regions, observer, n_centres, units, join);
  if (!all)
    return NULL;
  sif_size_function_set_t* set =
    sif__size_function_set_split(all, n_bins, n_vsfs);
  if (!set)
    sif__error_status_set(SIF_ERR_ALLOC);
  sif_size_function_free(all);
  return set;
}

#undef TAG
