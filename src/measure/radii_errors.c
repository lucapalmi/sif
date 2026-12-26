/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * How far the shot noise of the tracers could have moved a void's radius.
 *
 * The radius is where the tracers inside, N(r), are as many as the threshold
 * asks for, mu(r) = (1 + threshold) n V(r). Were r the radius of the smooth
 * density field, N(r) would scatter around mu(r) by sqrt(mu), so the radii the
 * tracers allow are those with |N(r) - mu(r)| <= sqrt(mu(r)). The range runs
 * from the outermost radius where N(r) is that far below mu, or the centre if
 * there is none, to the outermost where it is no more than that above: the
 * finder's own rule for a radius, with the threshold moved by the noise. The
 * error is half of it. To first order it is the noise of the enclosed density
 * over the slope of its profile,
 *
 *   dR / R = 1 / sqrt(N) / |dln(1 + Delta) / dlnR|
 *
 * with the slope taken over the range that matters, whatever its size, rather
 * than in a shell whose width would have to be chosen.
 *
 * In a survey mu(r) is what the randoms inside r stand for,
 * (1 + threshold) alpha R(r), with alpha the data's weight over theirs. They
 * are a finite sample as well, so their own noise adds to that of the data.
 *
 * As in the finder, distances are sorted only where an edge can be: the inner
 * one is a few times 1 / sqrt(N) away, and the outer one is looked for on a
 * histogram first.
 */

#include "sif/measure/radii_errors.h"

#include "core/threads_internal.h"
#include "measure/radii_errors_internal.h"
#include "sif/utils/logger.h"
#include "utils/logger_internal.h"

#include <inttypes.h>
#include <math.h>
#include <stdlib.h>

#define TAG "measure.radii_errors"

/* The range is looked for out to this many radii, and ends there for a void
 * whose surroundings are still consistent with the threshold. */
#define REACH 2.0

/* Bins of the histogram out to there: about TRACERS_PER_BIN each, for
 * surroundings at the mean density. */
#define TRACERS_PER_BIN 16.0
#define MIN_BINS        32u
#define MAX_BINS        2048u

/* The finder's radius is the distance of a tracer that is not inside, in
 * sif_real: taken this much smaller, so that rounding does not count it. */
#define EDGE 1e-5

typedef struct {
  double d; /* distance from the centre */
  double w;
} tracer_t;

/* The tracers of a shell, sorted, and what is inside it; or, with n_bins, their
 * weight in bins uniform in d^2. Once shell_accumulate()d, each w is the weight
 * closer than that tracer. */
typedef struct {
  tracer_t* t;
  uint64_t n;
  uint64_t capacity;
  double inside;    /* sum of the weights below the shell */
  double inside_sq; /* and of their squares; the count, without weights */
  double total;     /* once accumulated, inside and the shell */
  uint32_t n_bins;
  double bins[MAX_BINS];
} shell_t;

static int by_distance(const void* a, const void* b) {
  const double p = ((const tracer_t*)a)->d, q = ((const tracer_t*)b)->d;
  return (p > q) - (p < q);
}

static int shell_push(shell_t* s, double d, double w) {
  if (s->n == s->capacity) {
    const uint64_t capacity = s->capacity ? 2 * s->capacity : 1024;
    tracer_t* t = realloc(s->t, capacity * sizeof *t);
    if (!t)
      return SIF_ERR_ALLOC;
    s->t = t;
    s->capacity = capacity;
  }
  s->t[s->n++] = (tracer_t){d, w};
  return SIF_OK;
}

/* Squared distances from c to the nearest and farthest point of [a, a + l]. */
static void axis_range(
  double c, double a, double l, double* near, double* far) {
  const double lo = c - a, hi = a + l - c;
  const double out = fmax(fmax(-lo, -hi), 0.0), in = fmax(fabs(lo), fabs(hi));
  *near = out * out;
  *far = in * in;
}

/* The shell [lo, hi) around c. In a periodic box, with hi below half of it,
 * cells are visited at their periodic images, so a tracer's distance needs no
 * wrapping; a survey's box ends at its faces. */
static int shell_gather(shell_t* s, const sif_chain_mesh_t* mesh, bool periodic,
  const double c[3], double lo, double hi) {

  s->n = 0;
  for (uint32_t b = 0; b < s->n_bins; b++)
    s->bins[b] = 0.0;
  const double per_d2 =
    s->n_bins > 0 ? (double)s->n_bins / (hi * hi - lo * lo) : 0.0;
  s->inside = s->inside_sq = 0.0;
  const int64_t n = mesh->n_cells;
  const double l = (double)mesh->cell_length, box = (double)mesh->box_length;
  /* Tracers sit in their cell to rounding: cells are taken a little larger. */
  const double pad = 1e-4 * l, size = l + 2.0 * pad;
  int64_t first[3], last[3];
  for (int k = 0; k < 3; k++) {
    first[k] = (int64_t)floor((c[k] - hi) / l);
    last[k] = (int64_t)floor((c[k] + hi) / l);
    if (!periodic) {
      first[k] = first[k] > 0 ? first[k] : 0;
      last[k] = last[k] < n ? last[k] : n - 1;
    }
  }

  for (int64_t i = first[0]; i <= last[0]; i++) {
    double near_x, far_x;
    axis_range(c[0], (double)i * l - pad, size, &near_x, &far_x);
    const int64_t wi = ((i % n) + n) % n;
    const double sx = (double)((i - wi) / n) * box - c[0];
    for (int64_t j = first[1]; j <= last[1]; j++) {
      double near_y, far_y;
      axis_range(c[1], (double)j * l - pad, size, &near_y, &far_y);
      if (near_x + near_y >= hi * hi)
        continue;
      const int64_t wj = ((j % n) + n) % n;
      const double sy = (double)((j - wj) / n) * box - c[1];
      for (int64_t k = first[2]; k <= last[2]; k++) {
        double near_z, far_z;
        axis_range(c[2], (double)k * l - pad, size, &near_z, &far_z);
        if (near_x + near_y + near_z >= hi * hi)
          continue;
        const int64_t wk = ((k % n) + n) % n;
        const double sz = (double)((k - wk) / n) * box - c[2];
        const uint64_t cell = (uint64_t)((wi * n + wj) * n + wk);
        const uint64_t p0 = mesh->cell_offsets[cell];
        const uint64_t p1 = mesh->cell_offsets[cell + 1];

        const bool whole = far_x + far_y + far_z < lo * lo;
        if (whole && !mesh->weights) {
          s->inside += (double)(p1 - p0);
          continue;
        }
        for (uint64_t p = p0; p < p1; p++) {
          const double w = mesh->weights ? (double)mesh->weights[p] : 1.0;
          const double x = (double)mesh->x[p] + sx;
          const double y = (double)mesh->y[p] + sy;
          const double z = (double)mesh->z[p] + sz;
          const double d2 = whole ? 0.0 : x * x + y * y + z * z;
          if (d2 < lo * lo) {
            s->inside += w;
            s->inside_sq += w * w;
          } else if (d2 < hi * hi) {
            if (s->n_bins > 0) {
              const uint32_t b = (uint32_t)((d2 - lo * lo) * per_d2);
              s->bins[b < s->n_bins ? b : s->n_bins - 1] += w;
            } else if (shell_push(s, sqrt(d2), w) != SIF_OK) {
              return SIF_ERR_ALLOC;
            }
          }
        }
      }
    }
  }
  if (!mesh->weights)
    s->inside_sq = s->inside;
  qsort(s->t, s->n, sizeof *s->t, by_distance);
  return SIF_OK;
}

static void shell_accumulate(shell_t* s) {
  double below = s->inside;
  for (uint64_t i = 0; i < s->n; i++) {
    const double w = s->t[i].w;
    s->t[i].w = below;
    below += w;
  }
  s->total = below;
}

/* The weight closer than d, in an accumulated shell that reaches it. */
static double shell_below(const shell_t* s, double d) {
  uint64_t lo = 0, hi = s->n;
  while (lo < hi) {
    const uint64_t mid = lo + (hi - lo) / 2;
    if (s->t[mid].d < d)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo < s->n ? s->t[lo].w : s->total;
}

/* A void being measured. */
typedef struct {
  const sif_chain_mesh_t* data;
  const sif_chain_mesh_t* randoms; /* NULL in a periodic box */
  double c[3];
  double r;
  double k; /* mu(r) = k r^3, or k times the randoms inside r */
  double q; /* variance of N - mu, per unit of mu */
} void_t;

/* What is gathered around it, one per thread. */
typedef struct {
  shell_t data;
  shell_t randoms;
} work_t;

/* mu(r), for r in the shell last gathered. */
static double expected(const void_t* v, const work_t* w, double r) {
  return v->k * (v->randoms ? shell_below(&w->randoms, r) : r * r * r);
}

/* mu, moved by @p sign standard deviations. */
static double allowed(const void_t* v, double mu, double sign) {
  return mu + sign * sqrt(v->q * mu);
}

/* The variance of a sum of weights, per unit of weight, from the tracers of a
 * shell and inside it; and the sum. */
static double shell_noise(const shell_t* s, double* sum) {
  double n = s->inside, n_sq = s->inside_sq;
  for (uint64_t i = 0; i < s->n; i++) {
    n += s->t[i].w;
    n_sq += s->t[i].w * s->t[i].w;
  }
  *sum = n;
  return n > 0.0 ? n_sq / n : 0.0;
}

/* The inner edge of the range, 0 if it reaches the centre; -1 for a void that
 * does not enclose the threshold. Sets v->q. */
static int inner_edge(work_t* w, void_t* v, double* inner) {
  const bool periodic = !v->randoms;
  const double mean_w = v->data->total_weight / (double)v->data->n_particles;
  shell_t* s = &w->data;
  s->n_bins = w->randoms.n_bins = 0;

  /* About how many tracers are inside, for the first width to try. */
  double count = v->k * v->r * v->r * v->r / mean_w;
  if (v->randoms) {
    if (shell_gather(s, v->data, periodic, v->c, v->r, v->r) != SIF_OK)
      return SIF_ERR_ALLOC;
    count = s->inside / mean_w;
  }

  for (double width = count > 1.0 ? 1.0 / sqrt(count) : 1.0;; width *= 2.0) {
    const double lo = width < 1.0 ? v->r * (1.0 - width) : 0.0;
    if (shell_gather(s, v->data, periodic, v->c, lo, v->r) != SIF_OK)
      return SIF_ERR_ALLOC;

    double n;
    v->q = shell_noise(s, &n);
    if (!(n > 0.0))
      v->q = mean_w;
    if (v->randoms) {
      double n_randoms;
      if (shell_gather(&w->randoms, v->randoms, periodic, v->c, lo, v->r) !=
          SIF_OK)
        return SIF_ERR_ALLOC;
      v->q += v->k * shell_noise(&w->randoms, &n_randoms);
      shell_accumulate(&w->randoms);
    }

    const double mu = expected(v, w, v->r);
    if (!(mu > 0.0) || fabs(n - mu) > sqrt(v->q * mu) + 2.0 * v->q) {
      *inner = -1.0;
      return SIF_OK;
    }

    /* Inwards N(r) falls at each tracer. */
    for (uint64_t i = s->n; i-- > 0;) {
      n -= s->t[i].w;
      if (n < allowed(v, expected(v, w, s->t[i].d), -1.0)) {
        *inner = s->t[i].d;
        return SIF_OK;
      }
    }
    if (lo <= 0.0) {
      *inner = 0.0;
      return SIF_OK;
    }
  }
}

/* Both shells [lo, hi), the randoms' accumulated unless binned. */
static int gather(work_t* w, const void_t* v, double lo, double hi) {
  if (shell_gather(&w->data, v->data, !v->randoms, v->c, lo, hi) != SIF_OK)
    return SIF_ERR_ALLOC;
  if (!v->randoms)
    return SIF_OK;
  if (shell_gather(&w->randoms, v->randoms, false, v->c, lo, hi) != SIF_OK)
    return SIF_ERR_ALLOC;
  if (w->randoms.n_bins == 0)
    shell_accumulate(&w->randoms);
  return SIF_OK;
}

/* The outer edge, at least the void's own radius. */
static int outer_edge(
  work_t* w, const void_t* v, double threshold, double* outer) {
  const double box = (double)v->data->box_length;
  const double far =
    v->randoms ? REACH * v->r : fmin(REACH * v->r, 0.499 * box);
  *outer = v->r;
  if (!(far > v->r))
    return SIF_OK;

  /* Tracers at the mean density around the void: what is inside it, undone of
   * the threshold. */
  const double mean_w = v->data->total_weight / (double)v->data->n_particles;
  const double mu =
    v->randoms ? v->k * w->randoms.total : v->k * v->r * v->r * v->r;
  const double around = mu / mean_w / (1.0 + threshold) *
                        (far * far * far / (v->r * v->r * v->r) - 1.0);
  const double want = around / TRACERS_PER_BIN;
  const uint32_t n_bins = want > MAX_BINS   ? MAX_BINS
                          : want > MIN_BINS ? (uint32_t)want
                                            : MIN_BINS;
  shell_t* s = &w->data;
  s->n_bins = w->randoms.n_bins = n_bins;
  const int status = gather(w, v, v->r, far);
  s->n_bins = w->randoms.n_bins = 0;
  if (status != SIF_OK)
    return status;

  double below = s->inside, below_randoms = w->randoms.inside;
  for (uint32_t b = 0; b < n_bins; b++) {
    below += s->bins[b];
    below_randoms += w->randoms.bins[b];
  }
  const double mu_far = v->k * (v->randoms ? below_randoms : far * far * far);
  if (below <= allowed(v, mu_far, 1.0)) {
    *outer = far;
    return SIF_OK;
  }

  const double r2 = v->r * v->r, step = (far * far - r2) / n_bins;
  for (uint32_t b = n_bins; b-- > 0;) {
    below -= s->bins[b];
    /* The best a tracer of this bin can do is to sit at its outer edge with
     * none of the others inside. */
    const double hi = sqrt(r2 + step * (b + 1.0));
    const double mu_hi = v->k * (v->randoms ? below_randoms : hi * hi * hi);
    below_randoms -= w->randoms.bins[b];
    if (!(s->bins[b] > 0.0) || below > allowed(v, mu_hi, 1.0))
      continue;
    /* The bins outlive this: they are not touched without n_bins. */
    if (gather(w, v, sqrt(r2 + step * b), hi) != SIF_OK)
      return SIF_ERR_ALLOC;
    double n = s->inside;
    for (uint64_t i = 0; i < s->n; i++) {
      if (n <= allowed(v, expected(v, w, s->t[i].d), 1.0))
        *outer = s->t[i].d;
      n += s->t[i].w;
    }
    if (*outer > v->r)
      return SIF_OK;
  }
  return SIF_OK;
}

int sif__radii_errors_fill(sif_catalogue_t* catalogue,
  const sif_chain_mesh_t* mesh, const sif_chain_mesh_t* random_mesh,
  const sif_real offset[3], sif_real threshold, uint64_t* n_other) {

  *n_other = 0;
  if (sif_catalogue_reserve_radii_errors(catalogue) != SIF_OK)
    return SIF_ERR_ALLOC;

  const double box = (double)mesh->box_length;
  const double per_volume =
    (4.0 / 3.0) * (double)SIF_PI * mesh->total_weight / (box * box * box);
  const double k =
    (1.0 + (double)threshold) *
    (random_mesh ? mesh->total_weight / random_mesh->total_weight : per_volume);
  const double o[3] = {offset ? (double)offset[0] : 0.0,
    offset ? (double)offset[1] : 0.0, offset ? (double)offset[2] : 0.0};
  uint64_t others = 0;
  int failed = 0;

#pragma omp parallel SIF_OMP_TEAM reduction(+ : others) reduction(| : failed)
  {
    work_t* work = calloc(1, sizeof *work);
    failed = !work;
#pragma omp for schedule(dynamic, 16)
    for (uint64_t i = 0; i < catalogue->n_voids; i++) {
      if (failed)
        continue;
      void_t v = {.data = mesh,
        .randoms = random_mesh,
        .c = {(double)catalogue->cx[i] + o[0], (double)catalogue->cy[i] + o[1],
          (double)catalogue->cz[i] + o[2]},
        .r = (double)catalogue->radii[i] * (1.0 - EDGE),
        .k = k};
      double inner, outer;
      if (inner_edge(work, &v, &inner) != SIF_OK ||
          (inner >= 0.0 &&
            outer_edge(work, &v, (double)threshold, &outer) != SIF_OK)) {
        failed = 1;
      } else if (inner < 0.0) {
        catalogue->radii_errors[i] = SIF_CATALOGUE_RADII_ERROR_UNKNOWN;
        others++;
      } else {
        catalogue->radii_errors[i] = (sif_real)(0.5 * (outer - inner));
      }
    }
    if (work) {
      free(work->data.t);
      free(work->randoms.t);
    }
    free(work);
  }
  *n_other = others;
  if (failed) {
    SIF_LOG_ERROR(TAG, "failed to allocate the tracers around a void");
    return SIF_ERR_ALLOC;
  }
  return SIF_OK;
}

/* The voids and their threshold, as either function takes them. */
static int check_voids(const sif_catalogue_t* catalogue, sif_real threshold) {
  if (catalogue->units != SIF_COORDINATES_CARTESIAN) {
    SIF_LOG_ERROR(
      TAG, "catalogue: in sky coordinates (expected Cartesian ones)");
    return SIF_ERR_INVALID;
  }
  if (!(threshold > -1.0f && threshold < 0.0f)) {
    SIF_LOG_ERROR(
      TAG, "threshold: %g (expected in (-1, 0))", (double)threshold);
    return SIF_ERR_INVALID;
  }
  for (uint64_t i = 0; i < catalogue->n_voids; i++) {
    const double c = (double)catalogue->cx[i] + (double)catalogue->cy[i] +
                     (double)catalogue->cz[i];
    if (!isfinite(c) || !(catalogue->radii[i] > 0.0f) ||
        !isfinite((double)catalogue->radii[i])) {
      SIF_LOG_ERROR(TAG,
        "catalogue: void %" PRIu64 " without a finite centre and radius", i);
      return SIF_ERR_INVALID;
    }
  }
  return SIF_OK;
}

/* Fills the errors, refusing what most voids cannot have been found in. */
static int fill_own(sif_catalogue_t* catalogue, const sif_chain_mesh_t* mesh,
  const sif_chain_mesh_t* random_mesh, const sif_real offset[3],
  sif_real threshold) {

  uint64_t n_other;
  const int status = sif__radii_errors_fill(
    catalogue, mesh, random_mesh, offset, threshold, &n_other);
  if (status != SIF_OK)
    return status;
  if (2 * n_other > catalogue->n_voids) {
    SIF_LOG_ERROR(TAG,
      "catalogue: %" PRIu64 " of %" PRIu64 " voids do not enclose a density "
      "contrast of %g in %s (expected the finder's own %s and threshold)",
      n_other, catalogue->n_voids, (double)threshold,
      random_mesh ? "these meshes" : "this mesh",
      random_mesh ? "meshes, offset" : "mesh");
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

int sif_radii_errors(sif_catalogue_t* catalogue, const sif_chain_mesh_t* mesh,
  sif_real threshold) {

  if (!catalogue || !mesh || mesh->n_particles == 0) {
    SIF_LOG_ERROR(TAG, "%s",
      !catalogue ? "catalogue: NULL"
      : !mesh    ? "mesh: NULL"
                 : "mesh: no tracers");
    return SIF_ERR_INVALID;
  }
  if (check_voids(catalogue, threshold) != SIF_OK)
    return SIF_ERR_INVALID;
  return fill_own(catalogue, mesh, NULL, NULL, threshold);
}

int sif_radii_errors_survey(sif_catalogue_t* catalogue,
  const sif_chain_mesh_t* data_mesh, const sif_chain_mesh_t* random_mesh,
  const sif_real offset[3], sif_real threshold) {

  const char* problem =
    !catalogue                           ? "catalogue: NULL"
    : !data_mesh                         ? "data mesh: NULL"
    : !random_mesh                       ? "random mesh: NULL"
    : !(data_mesh->total_weight > 0.0)   ? "data mesh: total weight is zero"
    : !(random_mesh->total_weight > 0.0) ? "random mesh: total weight is zero"
                                         : NULL;
  if (problem) {
    SIF_LOG_ERROR(TAG, "%s", problem);
    return SIF_ERR_INVALID;
  }
  if (data_mesh->box_length != random_mesh->box_length) {
    SIF_LOG_ERROR(TAG,
      "meshes: boxes of %g (data) and %g (randoms) (must match)",
      (double)data_mesh->box_length, (double)random_mesh->box_length);
    return SIF_ERR_INVALID;
  }
  for (int k = 0; offset && k < 3; k++) {
    if (!isfinite((double)offset[k])) {
      SIF_LOG_ERROR(
        TAG, "offset[%d]: %g (expected finite)", k, (double)offset[k]);
      return SIF_ERR_INVALID;
    }
  }
  if (check_voids(catalogue, threshold) != SIF_OK)
    return SIF_ERR_INVALID;
  return fill_own(catalogue, data_mesh, random_mesh, offset, threshold);
}

#undef TAG
