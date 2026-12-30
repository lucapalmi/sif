/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/* Covers the VSF of boxes: no voids dropped at either edge, correct
 * normalisation in both units, the jackknife against leaving each region out,
 * the bin edges, and the sets with
 * their covariance. */
#include "sif/measure/size_function.h"
#include "sif/structures/catalogue.h"
#include "sif/utils/align.h"
#include "sif/utils/logger.h"
#include "structures/results_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vsf_cases.h"

static int failures = 0;

#define CHECK(cond, msg, ...)                                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      printf("  FAIL: " msg "\n", ##__VA_ARGS__);                              \
      failures++;                                                              \
    }                                                                          \
  } while (0)

#define BOX 100.0f

static sif_catalogue_t* make_catalogue(uint64_t n, sif_real r_lo, sif_real r_hi) {
  sif_catalogue_t* c = sif_catalogue_alloc(n);
  for (uint64_t i = 0; i < n; i++) {
    /* Spread radii evenly so both the first and last land exactly on a bound */
    sif_real r = r_lo + (r_hi - r_lo) * ((sif_real)i / (sif_real)(n - 1));
    sif_catalogue_append(c, 1.0f, 2.0f, 3.0f, r);
  }
  return c;
}

/* sif_size_function_poisson() on one box, over n_bins bins of [r_lo, r_hi]. */
static sif_size_function_t* one_box(const sif_catalogue_t* cat, double r_lo,
  double r_hi, uint32_t n_bins, sif_option scale, sif_vsf_units_t units) {
  sif_real* edges =
    sif_size_function_bins(r_lo, r_hi, n_bins, 0.0, scale, &n_bins);
  sif_size_function_t* vsf = sif_size_function_poisson(
    &cat, 1, BOX, edges, n_bins, units, SIF_VSF_JOIN_NONE);
  sif_free_aligned(edges);
  return vsf;
}

static void test_no_voids_dropped(
  const char* label, sif_option scale, sif_vsf_units_t units) {
  printf("%s: every void is binned\n", label);

  const uint64_t n = 1000;
  sif_catalogue_t* cat = make_catalogue(n, 5.0f, 25.0f);
  sif_size_function_t* vsf = one_box(cat, 5.0, 25.0, 8, scale, units);
  CHECK(vsf != NULL, "computation returned NULL");

  if (vsf) {
    uint64_t total = 0;
    int bad = 0, bad_err = 0, bad_centre = 0;
    const double vol = (double)BOX * BOX * BOX;
    for (uint32_t b = 0; b < vsf->n_bins; b++) {
      const double lo = (double)vsf->r_edges[b];
      const double hi = (double)vsf->r_edges[b + 1];
      const int is_ln = units == SIF_VSF_UNITS_LN_R;

      /* The count, by looking at every void again. */
      uint64_t count = 0;
      for (uint64_t i = 0; i < n; i++)
        count += (double)cat->radii[i] >= lo &&
                 ((double)cat->radii[i] < hi ||
                   (b == vsf->n_bins - 1 && (double)cat->radii[i] == hi));
      bad += vsf->counts[b] != count;
      total += vsf->counts[b];

      const double want =
        (double)count / (vol * (is_ln ? log(hi / lo) : hi - lo));
      bad += fabs((double)vsf->values[b] / want - 1.0) > 1e-6;
      bad_err +=
        fabs((double)vsf->poisson_error[b] * sqrt((double)count) / want - 1.0) >
        1e-6;
      bad_centre += fabs((double)vsf->r_centres[b] /
                           (is_ln ? sqrt(lo * hi) : 0.5 * (lo + hi)) -
                         1.0) > 1e-6;
    }
    /* The voids at either end of the range included. */
    CHECK(total == n, "binned %llu of %llu voids", (unsigned long long)total,
      (unsigned long long)n);
    CHECK(bad == 0, "%d wrong counts or values", bad);
    CHECK(bad_err == 0, "%d bins with wrong Poisson error", bad_err);
    CHECK(bad_centre == 0, "%d bins with a wrong centre", bad_centre);

    CHECK(vsf->units == units && vsf->source == SIF_VSF_SOURCE_BOX &&
            vsf->n_boxes == 1 && vsf->join == SIF_VSF_JOIN_NONE &&
            vsf->volume == vol,
      "units, source or volume not recorded");
    sif_real error[8];
    CHECK(!vsf->covariance && vsf->method == SIF_VSF_METHOD_NONE &&
            sif_size_function_covariance_error(vsf, error) == SIF_ERR_INVALID,
      "a covariance nobody computed");

    sif_size_function_free(vsf);
  }

  sif_catalogue_free(cat);
  printf("  ok\n");
}

/* Voids over a box, some centres outside it by whole or partial sides, some
 * radii outside the bins. */
static sif_catalogue_t* scattered(uint64_t n, uint32_t seed) {
  sif_catalogue_t* c = sif_catalogue_alloc(n);
  uint32_t state = seed;
  for (uint64_t i = 0; i < n; i++) {
    double u[4];
    for (int k = 0; k < 4; k++) {
      state = state * 1664525u + 1013904223u;
      u[k] = (state >> 8) / 16777216.0;
    }
    /* Denser at small x, so the regions differ; from -20 to 80 in y. */
    (void)sif_catalogue_append(c, (sif_real)(u[0] * u[0] * BOX),
      (sif_real)(u[1] * BOX - 20.0), (sif_real)(u[2] * BOX),
      (sif_real)(4.0 + 24.0 * u[3]));
  }
  return c;
}

/* Density in bin [lo, hi) of the boxes without region skip, by going through
 * every void; skip -1 for all of them. */
static double density_without(const sif_catalogue_t* const* cats,
  uint32_t n_boxes, double lo, double hi, int side, int64_t skip, int paired) {
  const int per_box = side * side * side;
  const int n_regions = paired ? per_box : per_box * (int)n_boxes;
  uint64_t count = 0;
  for (uint32_t c = 0; c < n_boxes; c++)
    for (uint64_t i = 0; i < cats[c]->n_voids; i++) {
      const double r = (double)cats[c]->radii[i];
      if (r < lo || r >= hi)
        continue;
      const double x[3] = {
        (double)cats[c]->cx[i], (double)cats[c]->cy[i], (double)cats[c]->cz[i]};
      int64_t region = paired ? 0 : c;
      for (int d = 0; d < 3; d++)
        region = region * side +
                 (int)(fmod(x[d] + (double)BOX, (double)BOX) * side / BOX);
      count += region != skip;
    }
  const double volume = (double)BOX * BOX * BOX * n_boxes *
                        (skip < 0 ? 1.0 : 1.0 - 1.0 / n_regions);
  return (double)count / (volume * log(hi / lo));
}

/* The covariance of two size functions with different bins, against a
 * jackknife that measures the density again without each region. */
static void test_jackknife(
  const char* label, uint32_t n_boxes, int side, sif_vsf_join_t join) {
  printf("jackknife, %s\n", label);
  enum { BINS_A = 4, BINS_B = 3, TOTAL = BINS_A + BINS_B };
  const sif_real a[BINS_A + 1] = {5, 8, 12, 17, 25};
  const sif_real b[BINS_B + 1] = {6, 9, 15, 24};
  const sif_real* edges[2] = {a, b};
  const uint32_t bins[2] = {BINS_A, BINS_B};
  const int paired = join != SIF_VSF_JOIN_INDEPENDENT;
  const int n_regions = side * side * side * (paired ? 1 : (int)n_boxes);

  /* The second size function's catalogues share most voids with the first's,
   * as those of two thresholds do. */
  sif_catalogue_t* cats[4] = {0};
  for (uint32_t c = 0; c < n_boxes; c++) {
    cats[c] = scattered(3000, 7 + c);
    cats[n_boxes + c] = scattered(2000, 7 + c);
  }
  const sif_catalogue_t* const* in = (const sif_catalogue_t* const*)cats;

  sif_size_function_set_t* set = sif_size_function_set_covariance(
    in, 2, n_boxes, BOX, edges, bins, (uint32_t)side, SIF_VSF_UNITS_LN_R, join);
  CHECK(set && set->n_vsfs == 2, "no set");
  if (set) {
    double (*without)[TOTAL] = calloc((size_t)n_regions, sizeof *without);
    double mean[TOTAL] = {0};
    int bad = 0;
    for (int i = 0; i < TOTAL; i++) {
      const int v = i >= BINS_A, o = v ? i - BINS_A : i;
      const double lo = (double)edges[v][o], hi = (double)edges[v][o + 1];
      const double all =
        density_without(in + v * n_boxes, n_boxes, lo, hi, side, -1, paired);
      bad += fabs((double)set->size_functions[v]->values[o] / all - 1.0) > 1e-6;
      for (int k = 0; k < n_regions; k++) {
        without[k][i] =
          density_without(in + v * n_boxes, n_boxes, lo, hi, side, k, paired);
        mean[i] += without[k][i] / n_regions;
      }
    }
    CHECK(bad == 0, "%d wrong values", bad);

    bad = 0;
    for (int i = 0; i < TOTAL; i++)
      for (int j = 0; j < TOTAL; j++) {
        double c = 0.0, ci = 0.0, cj = 0.0;
        for (int k = 0; k < n_regions; k++) {
          const double di = without[k][i] - mean[i];
          const double dj = without[k][j] - mean[j];
          c += di * dj, ci += di * di, cj += dj * dj;
        }
        const double f = (n_regions - 1.0) / n_regions;
        bad += fabs(set->covariance[i * TOTAL + j] - f * c) >
               1e-9 * f * sqrt(ci * cj);
      }
    CHECK(bad == 0, "%d elements differ from leaving regions out", bad);
    free(without);

    const sif_size_function_t* one = set->size_functions[1];
    CHECK(one->n_regions == (uint32_t)n_regions && one->n_boxes == n_boxes &&
            one->regions_per_side == (uint32_t)side && one->join == join &&
            one->method == SIF_VSF_METHOD_JACKKNIFE &&
            one->volume == n_boxes * (double)BOX * BOX * BOX,
      "the boxes or the regions are not recorded");

    /* Alone, each is what it is in the set, and what Poisson gives. */
    sif_size_function_t* alone = sif_size_function_covariance(in + n_boxes,
      n_boxes, BOX, b, BINS_B, (uint32_t)side, SIF_VSF_UNITS_LN_R, join);
    CHECK(same_vsf(alone, one), "a size function differs outside the set");
    sif_size_function_t* poisson = sif_size_function_poisson(
      in + n_boxes, n_boxes, BOX, b, BINS_B, SIF_VSF_UNITS_LN_R, join);
    CHECK(
      poisson && !poisson->covariance &&
        same_array(poisson->values, one->values, BINS_B * sizeof(sif_real)) &&
        same_array(poisson->counts, one->counts, BINS_B * sizeof(uint64_t)) &&
        same_array(poisson->poisson_error, one->poisson_error,
          BINS_B * sizeof(sif_real)) &&
        same_array(
          poisson->r_centres, one->r_centres, BINS_B * sizeof(sif_real)),
      "the two functions disagree");
    sif_size_function_free(alone);
    sif_size_function_free(poisson);
  }
  sif_size_function_set_free(set);
  for (int c = 0; c < 4; c++)
    sif_catalogue_free(cats[c]);
  printf("  ok\n");
}

static void test_guards(void) {
  printf("input guards\n");

  sif_catalogue_t* cat = make_catalogue(100, 5.0f, 25.0f);
  sif_catalogue_t* wide = sif_catalogue_alloc(2);
  (void)sif_catalogue_append(wide, 1, 1, 1, 6);
  (void)sif_catalogue_append(wide, 1, 1.5f * BOX, 1, 6);
  sif_catalogue_t* sky = make_catalogue(3, 5.0f, 25.0f);
  sky->units = SIF_COORDINATES_SKY;
  sif_catalogue_t* empty = sif_catalogue_alloc(1);
  const sif_real good[4] = {5, 10, 15, 25}, back[4] = {5, 15, 10, 25};
  const sif_real zero[4] = {0, 10, 15, 25}, nan[4] = {5, 10, NAN, 25};

  enum {
    NONE = SIF_VSF_JOIN_NONE,
    INDEP = SIF_VSF_JOIN_INDEPENDENT,
    INVERTED = SIF_VSF_JOIN_INVERTED_PHASES
  };
  const struct {
    const char* what;
    const sif_catalogue_t* cats[3];
    uint32_t n_boxes;
    sif_real box;
    const sif_real* edges;
    uint32_t n_bins, side;
    int units, join;
    int poisson; /* whether the Poisson function takes it */
  } bad[] = {
    {"no box", {cat}, 0, BOX, good, 3, 2, 0, NONE, 0},
    {"a NULL catalogue", {cat, NULL}, 2, BOX, good, 3, 2, 0, INDEP, 0},
    {"a negative box", {cat}, 1, -1.0f, good, 3, 2, 0, NONE, 0},
    {"an infinite box", {cat}, 1, INFINITY, good, 3, 2, 0, NONE, 0},
    {"NULL edges", {cat}, 1, BOX, NULL, 3, 2, 0, NONE, 0},
    {"no bins", {cat}, 1, BOX, good, 0, 2, 0, NONE, 0},
    {"edges out of order", {cat}, 1, BOX, back, 3, 2, 0, NONE, 0},
    {"a NaN edge", {cat}, 1, BOX, nan, 3, 2, 0, NONE, 0},
    {"ln R from 0", {cat}, 1, BOX, zero, 3, 2, 0, NONE, 0},
    {"unknown units", {cat}, 1, BOX, good, 3, 2, 7, NONE, 0},
    {"an unknown join", {cat, cat}, 2, BOX, good, 3, 2, 0, 7, 0},
    {"two boxes, not joined", {cat, cat}, 2, BOX, good, 3, 2, 0, NONE, 0},
    {"one box, joined", {cat}, 1, BOX, good, 3, 2, 0, INDEP, 0},
    {"three inverted", {cat, cat, cat}, 3, BOX, good, 3, 2, 0, INVERTED, 0},
    {"no regions", {cat}, 1, BOX, good, 3, 0, 0, NONE, 1},
    {"one region", {cat}, 1, BOX, good, 3, 1, 0, NONE, 1},
    {"one region of a pair", {cat, cat}, 2, BOX, good, 3, 1, 0, INVERTED, 1},
    {"too many regions", {cat}, 1, BOX, good, 3, 4000000000u, 0, NONE, 1},
    {"centres past the box", {wide}, 1, BOX, good, 3, 2, 0, NONE, 1},
    {"sky coordinates", {sky}, 1, BOX, good, 3, 2, 0, NONE, 1},
  };
  for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
    sif_size_function_t* p = sif_size_function_poisson(bad[i].cats,
      bad[i].n_boxes, bad[i].box, bad[i].edges, bad[i].n_bins,
      (sif_vsf_units_t)bad[i].units, (sif_vsf_join_t)bad[i].join);
    CHECK(!p == !bad[i].poisson, "%s: wrong answer from poisson", bad[i].what);
    sif_size_function_free(p);
    sif_error_clear();
    CHECK(!sif_size_function_covariance(bad[i].cats, bad[i].n_boxes, bad[i].box,
            bad[i].edges, bad[i].n_bins, bad[i].side,
            (sif_vsf_units_t)bad[i].units, (sif_vsf_join_t)bad[i].join) &&
            sif_error_status() == SIF_ERR_INVALID,
      "%s: accepted by covariance", bad[i].what);
  }
  CHECK(!sif_size_function_set_covariance(
          NULL, 1, 1, BOX, NULL, NULL, 2, SIF_VSF_UNITS_R, SIF_VSF_JOIN_NONE),
    "NULL everything was accepted");

  /* Per unit R the bins may start at 0; two boxes are two regions; and a
   * catalogue with nothing in it is a size function of 0. */
  const sif_catalogue_t* two[2] = {cat, empty};
  sif_size_function_t* vsf = sif_size_function_covariance(
    two, 2, BOX, zero, 3, 1, SIF_VSF_UNITS_R, SIF_VSF_JOIN_INDEPENDENT);
  CHECK(vsf && vsf->n_regions == 2, "a region per box should do");
  sif_size_function_free(vsf);
  vsf = sif_size_function_poisson(
    two + 1, 1, BOX, good, 3, SIF_VSF_UNITS_LN_R, SIF_VSF_JOIN_NONE);
  CHECK(vsf && vsf->values[0] == 0.0f && vsf->poisson_error[0] == 0.0f,
    "an empty catalogue is not a size function of 0");
  sif_size_function_free(vsf);

  sif_catalogue_free(cat);
  sif_catalogue_free(wide);
  sif_catalogue_free(sky);
  sif_catalogue_free(empty);
  sif_size_function_free(NULL); /* must be quiet and not crash */
  printf("  ok\n");
}

/* The bins cover [start, stop]: n of them, the last edge at stop or, when
 * @p past, less than a bin beyond it. */
static void check_bins(double start, double stop, uint32_t n_bins, double size,
  sif_option scale, uint32_t expected, int past) {
  uint32_t n = 0;
  sif_real* e = sif_size_function_bins(start, stop, n_bins, size, scale, &n);
  CHECK(e && n == expected, "[%g, %g] by %g: %u bins, expected %u", start, stop,
    size, n, expected);
  if (!e)
    return;
  CHECK(e[0] == (sif_real)start, "[%g, %g]: first edge %g", start, stop,
    (double)e[0]);
  CHECK(past ? e[n] > (sif_real)stop && e[n - 1] < (sif_real)stop
             : e[n] == (sif_real)stop,
    "[%g, %g] by %g: last edges %g, %g", start, stop, size, (double)e[n - 1],
    (double)e[n]);
  const int ln = scale == SIF_VSF_BIN_LN;
  const double range = ln ? log(stop / start) : stop - start;
  const double width = size > 0.0 ? size : range / n_bins;
  int bad = 0;
  for (uint32_t i = 0; i <= n; i++) {
    const double want = ln ? start * exp(i * width) : start + i * width;
    bad += fabs((double)e[i] / want - 1.0) > 1e-6;
  }
  CHECK(bad == 0, "[%g, %g] by %g: %d edges misplaced", start, stop, size, bad);
  sif_free_aligned(e);
}

static void test_bins(void) {
  printf("bin edges\n");
  const sif_option ln = SIF_VSF_BIN_LN, lin = SIF_VSF_BIN_LINEAR;

  check_bins(5.0, 50.0, 20, 0.0, ln, 20, 0);
  check_bins(5.0, 50.0, 7, 0.0, lin, 7, 0);
  check_bins(5.0, 50.0, 1, 0.0, ln, 1, 0);

  /* Past stop when the size does not divide the range, */
  check_bins(5.0, 50.0, 0, 0.1, ln, 24, 1);
  check_bins(5.0, 50.0, 0, 4.0, lin, 12, 1);
  check_bins(5.0, 50.0, 0, 100.0, lin, 1, 1);
  /* and at stop when it does, whatever the rounding. */
  check_bins(5.0, 50.0, 0, 0.1, lin, 450, 0);
  check_bins(5.0, 50.0, 0, (double)0.1f, lin, 450, 0);
  check_bins((double)0.3f, (double)1.2f, 0, 0.3, lin, 3, 0);
  for (uint32_t n = 1; n <= 300; n++) {
    check_bins(3.3, 47.1, 0, log(47.1 / 3.3) / n, ln, n, 0);
    check_bins(3.3, 47.1, 0, (47.1 - 3.3) / n, lin, n, 0);
  }

  uint32_t n = 9;
  sif_real* e = sif_size_function_bins(0.0, 10.0, 5, 0.0, lin, &n);
  CHECK(e && e[0] == 0.0f && e[5] == 10.0f, "linear bins may start at 0");
  sif_free_aligned(e);

  const struct {
    double start, stop;
    uint32_t n_bins;
    double size;
    sif_option scale;
  } bad[] = {
    {0.0, 10.0, 5, 0.0, ln},
    {-1.0, 10.0, 5, 0.0, lin},
    {NAN, 10.0, 5, 0.0, lin},
    {10.0, 10.0, 5, 0.0, ln},
    {10.0, 5.0, 0, 0.1, ln},
    {5.0, INFINITY, 5, 0.0, ln},
    {5.0, 10.0, 0, 0.0, ln},
    {5.0, 10.0, 5, 0.1, ln},
    {5.0, 10.0, 0, -0.1, ln},
    {5.0, 10.0, 5, -0.1, ln},
    {5.0, 10.0, 0, NAN, ln},
    {5.0, 10.0, 0, 1e-12, lin},              /* too many */
    {5.0, nextafter(5.0, 6.0), 3, 0.0, lin}, /* the same edge twice */
  };
  for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
    n = 9;
    e = sif_size_function_bins(
      bad[i].start, bad[i].stop, bad[i].n_bins, bad[i].size, bad[i].scale, &n);
    CHECK(!e && n == 0, "bad input %zu was accepted", i);
    sif_free_aligned(e);
  }
  CHECK(!sif_size_function_bins(5.0, 10.0, 5, 0.0, ln, NULL),
    "a NULL n_bins_out was accepted");
  printf("  ok\n");
}

/* Two size functions of 2 and 3 bins, 4 regions, from the joined layout the
 * estimators fill. */
#define N_TOTAL 5
static sif_size_function_set_t* make_set(void) {
  const uint32_t bins[2] = {2, 3};
  sif_size_function_t* j = sif__size_function_joined_alloc(N_TOTAL, 2, 4);
  j->source = SIF_VSF_SOURCE_BOX;
  j->method = SIF_VSF_METHOD_JACKKNIFE;
  for (uint32_t e = 0; e < N_TOTAL + 2; e++)
    j->r_edges[e] = (sif_real)(10 + e);
  for (uint32_t i = 0; i < N_TOTAL; i++) {
    j->values[i] = (sif_real)(i + 1);
    j->counts[i] = 100 + i;
    for (uint32_t r = 0; r < 4; r++)
      j->region_counts[r * N_TOTAL + i] = 10 * r + i;
    for (uint32_t k = 0; k < N_TOTAL; k++)
      j->covariance[i * N_TOTAL + k] = (double)((i + 1) * (k + 1));
  }
  sif_size_function_set_t* set = sif__size_function_set_split(j, bins, 2);
  sif_size_function_free(j);
  return set;
}

static void test_set(void) {
  printf("sets and their covariance\n");

  sif_size_function_set_t* set = make_set();
  CHECK(set && set->n_vsfs == 2 && set->offsets[1] == 2 && set->offsets[2] == 5,
    "wrong shape");
  if (!set)
    return;

  /* Each keeps its own edges, counts and block of the matrix. */
  const sif_size_function_t* b = set->size_functions[1];
  CHECK(b->n_bins == 3 && b->r_edges[0] == 13.0f && b->r_edges[3] == 16.0f &&
          b->values[0] == 3.0f && b->counts[2] == 104,
    "the second size function has the wrong bins");
  CHECK(b->n_regions == 4 && b->region_counts[3 * 3 + 1] == 33,
    "the second size function has the wrong region counts");
  CHECK(b->covariance[0 * 3 + 2] == 15.0 && b->covariance[2 * 3 + 2] == 25.0,
    "the second size function has the wrong covariance");

  sif_real error[3];
  CHECK(sif_size_function_covariance_error(b, error) == SIF_OK &&
          fabs((double)error[0] - 3.0) < 1e-6 &&
          fabs((double)error[2] - 5.0) < 1e-6,
    "covariance error is not the root of the diagonal");

  double cross[6];
  CHECK(sif_size_function_set_cross_covariance(set, 0, 1, cross) == SIF_OK &&
          cross[0] == 3.0 && cross[2] == 5.0 && cross[3] == 6.0 &&
          cross[5] == 10.0,
    "cross covariance is not rows of the first, columns of the second");
  CHECK(
    sif_size_function_set_cross_covariance(set, 0, 2, cross) == SIF_ERR_INVALID,
    "a size function the set does not have should be refused");

  /* Laid end to end again it is what it was; mixed origins are refused. */
  uint32_t* bins = NULL;
  sif_size_function_t* j = sif__size_function_set_joined("test", set, &bins);
  CHECK(j && bins && bins[0] == 2 && bins[1] == 3 && j->r_edges[6] == 16.0f &&
          j->region_counts[3 * N_TOTAL + 4] == 34 &&
          memcmp(j->covariance, set->covariance,
            N_TOTAL * N_TOTAL * sizeof(double)) == 0,
    "a set did not survive being joined");
  sif_size_function_free(j);
  free(bins);
  set->size_functions[1]->units = SIF_VSF_UNITS_R;
  CHECK(!sif__size_function_set_joined("test", set, &bins),
    "size functions in different units are not a set");

  sif_size_function_set_free(set);
  sif_size_function_set_free(NULL);
  printf("  ok\n");
}

/* The inverse of a matrix with a known one: variances d_i^2 over many decades,
 * and a correlation rho^|i - j|, whose inverse is tridiagonal. */
static void test_inverse_covariance(void) {
  printf("inverse covariance\n");
  const double rho = 0.6, d[N_TOTAL] = {1e-3, 1e-5, 1.0, 1e-8, 1e2};
  const double det = 1.0 - rho * rho;

  sif_size_function_set_t* set = make_set();
  if (!set)
    return;
  for (uint32_t i = 0; i < N_TOTAL; i++)
    for (uint32_t j = 0; j < N_TOTAL; j++)
      set->covariance[i * N_TOTAL + j] =
        d[i] * d[j] * pow(rho, fabs((double)i - (double)j));
  set->size_functions[0]->n_regions = 20;

  double inverse[N_TOTAL * N_TOTAL];
  for (int hartlap = 0; hartlap < 2; hartlap++) {
    const double factor = hartlap ? (20.0 - 5.0 - 2.0) / 19.0 : 1.0;
    CHECK(sif_size_function_set_inverse_covariance(
            set, NULL, N_TOTAL, hartlap, inverse) == SIF_OK,
      "the matrix was refused");
    double worst = 0.0;
    for (int i = 0; i < N_TOTAL; i++) {
      for (int j = 0; j < N_TOTAL; j++) {
        const double end = i == 0 || i == N_TOTAL - 1 ? 1.0 : 1.0 + rho * rho;
        const double c = i == j ? end : abs(i - j) == 1 ? -rho : 0.0;
        const double got = inverse[i * N_TOTAL + j] * d[i] * d[j];
        worst = fmax(worst, fabs(got - factor * c / det));
      }
    }
    CHECK(worst < 1e-12, "hartlap %d: off by %g", hartlap, worst);
  }

  /* Cut to two bins before the inversion, in the order asked for. */
  const uint32_t two[] = {3, 1};
  const double r = rho * rho;
  CHECK(sif_size_function_set_inverse_covariance(set, two, 2, true, inverse) ==
          SIF_OK,
    "two bins were refused");
  const double f = (20.0 - 2.0 - 2.0) / 19.0 / (1.0 - r * r);
  CHECK(fabs(inverse[0] * d[3] * d[3] / f - 1.0) < 1e-12 &&
          fabs(inverse[3] * d[1] * d[1] / f - 1.0) < 1e-12 &&
          fabs(inverse[1] * d[1] * d[3] / f + r) < 1e-12 &&
          inverse[1] == inverse[2],
    "wrong inverse of two bins");

  /* Too few regions: 5 bins need 8 with the correction, 6 without. */
  const struct {
    uint32_t n_regions;
    bool hartlap;
    int status;
  } regions[] = {{8, true, SIF_OK}, {7, true, SIF_ERR_INVALID},
    {6, false, SIF_OK}, {5, false, SIF_ERR_INVALID}};
  for (size_t i = 0; i < sizeof regions / sizeof *regions; i++) {
    set->size_functions[0]->n_regions = regions[i].n_regions;
    CHECK(sif_size_function_set_inverse_covariance(set, NULL, N_TOTAL,
            regions[i].hartlap, inverse) == regions[i].status,
      "%u regions: wrong status", regions[i].n_regions);
  }

  const uint32_t repeated[] = {1, 1}, outside[] = {0, N_TOTAL};
  CHECK(sif_size_function_set_inverse_covariance(
          set, repeated, 2, false, inverse) == SIF_ERR_INVALID &&
          sif_size_function_set_inverse_covariance(
            set, outside, 2, false, inverse) == SIF_ERR_INVALID &&
          sif_size_function_set_inverse_covariance(
            set, repeated, 0, false, inverse) == SIF_ERR_INVALID &&
          sif_size_function_set_inverse_covariance(
            set, NULL, 2, false, inverse) == SIF_ERR_INVALID &&
          sif_size_function_set_inverse_covariance(
            set, NULL, N_TOTAL, false, NULL) == SIF_ERR_INVALID &&
          sif_size_function_set_inverse_covariance(
            NULL, NULL, N_TOTAL, false, inverse) == SIF_ERR_INVALID,
    "bad input was accepted");

  /* make_set()'s own matrix has rank one; then a bin that never varies. */
  sif_size_function_t* b = set->size_functions[1];
  b->n_regions = 20;
  CHECK(sif_size_function_inverse_covariance(b, NULL, 3, false, inverse) ==
          SIF_ERR_RANGE,
    "a singular matrix was inverted");
  const uint32_t last = 2;
  CHECK(sif_size_function_inverse_covariance(b, &last, 1, false, inverse) ==
            SIF_OK &&
          fabs(inverse[0] - 1.0 / 25.0) < 1e-15,
    "one bin is not the inverse of its variance");
  b->covariance[2 * 3 + 2] = 0.0;
  CHECK(sif_size_function_inverse_covariance(b, &last, 1, false, inverse) ==
          SIF_ERR_RANGE,
    "a bin without variance was inverted");
  free(b->covariance);
  b->covariance = NULL;
  CHECK(sif_size_function_inverse_covariance(b, NULL, 3, false, inverse) ==
          SIF_ERR_INVALID,
    "a size function without a covariance was accepted");

  sif_size_function_set_free(set);
  printf("  ok\n");
}

int main(void) {
  test_no_voids_dropped("linear bins", SIF_VSF_BIN_LINEAR, SIF_VSF_UNITS_R);
  test_no_voids_dropped("log bins", SIF_VSF_BIN_LN, SIF_VSF_UNITS_LN_R);
  test_no_voids_dropped(
    "linear bins, dn/dlnR", SIF_VSF_BIN_LINEAR, SIF_VSF_UNITS_LN_R);
  test_jackknife("one box", 1, 3, SIF_VSF_JOIN_NONE);
  test_jackknife("independent boxes", 2, 2, SIF_VSF_JOIN_INDEPENDENT);
  test_jackknife("inverted phases", 2, 3, SIF_VSF_JOIN_INVERTED_PHASES);
  test_guards();
  test_bins();
  test_set();
  test_inverse_covariance();

  printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures,
    failures == 1 ? "" : "s");
  return failures != 0;
}
