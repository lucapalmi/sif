/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * The power spectrum of a grid: one plane wave comes out in its own bin with
 * the power it was given, wherever it lies in the half spectrum FFTW keeps;
 * the modes of every bin are counted against a plain enumeration; and Poisson
 * points give the shot noise reported next to them, for every scheme, with
 * and without interlacing, weights and the window.
 */
#include "sif/core/system.h"
#include "sif/measure/power_spectrum.h"
#include "sif/structures/chain_mesh.h"
#include "sif/structures/field.h"
#include "sif/structures/grid.h"
#include "sif/structures/power_spectrum.h"
#include "sif/structures/tessellation.h"
#include "sif/utils/logger.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_util.h"

static int failures = 0;

#define CHECK(cond, msg, ...)                                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      printf("  FAIL: " msg "\n", ##__VA_ARGS__);                              \
      failures++;                                                              \
    }                                                                          \
  } while (0)

#define BOX         200.0f
#define VOLUME      (200.0 * 200.0 * 200.0)
#define FUNDAMENTAL (2.0 * SIF_PI / 200.0)

/* --- what was warned about --- */

static int n_warnings = 0;
static char last_warning[512];

static void count_warnings(void* ctx, const sif_log_record_t* record) {
  (void)ctx;
  if (record->level != SIF_LOG_LEVEL_WARNING)
    return;
  n_warnings++;
  snprintf(last_warning, sizeof last_warning, "%s", record->message);
}

static sif_power_spectrum_t* measure(
  const sif_grid_t* g, const sif_real* edges, uint32_t n_bins, sif_option opt) {
  n_warnings = 0;
  last_warning[0] = '\0';
  sif_error_clear();
  return sif_power_spectrum_grid(g, edges, n_bins, 0.5f, SIF_PK_UNITS_H, opt);
}

/* --- grids --- */

/* A contrast of amplitude A cos(2 pi m.x / N), without a window. */
static sif_grid_t* plane_wave(
  uint32_t n, const int m[3], double amplitude, double phase) {
  sif_grid_t* g = sif_grid_alloc(n, BOX);
  if (!g)
    return NULL;
  for (uint64_t ix = 0; ix < n; ix++)
    for (uint64_t iy = 0; iy < n; iy++)
      for (uint64_t iz = 0; iz < n; iz++)
        g->values[(ix * n + iy) * n + iz] =
          (sif_real)(amplitude * cos(2.0 * SIF_PI *
                                       ((double)m[0] * (double)ix +
                                         (double)m[1] * (double)iy +
                                         (double)m[2] * (double)iz) /
                                       (double)n +
                                     phase));
  g->content = SIF_GRID_DENSITY_CONTRAST;
  g->assignment = SIF_ASSIGNMENT_CIC;
  return g;
}

static double uniform(uint64_t* s) {
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (double)(*s >> 40) / 16777216.0;
}

static sif_field_t* poisson_field(uint64_t n, int weighted) {
  sif_field_t* f = sif_field_alloc(n);
  sif_real* v = malloc(4 * n * sizeof(sif_real));
  uint64_t s = 20261229;
  for (uint64_t i = 0; v && i < 3 * n; i++)
    v[i] = (sif_real)(uniform(&s) * 0.999999) * BOX;
  for (uint64_t i = 0; v && i < n; i++)
    v[3 * n + i] = (sif_real)(0.1 + 3.0 * uniform(&s) * uniform(&s));
  const int ok =
    f && v && sif_field_assign_positions(f, v, v + n, v + 2 * n) == SIF_OK &&
    (!weighted || sif_field_assign_weights(f, v + 3 * n) == SIF_OK);
  CHECK(ok, "cannot make a field");
  free(v);
  return f;
}

/* --- tests --- */

static void test_plane_waves(void) {
  printf("plane waves: each in its own bin, with its own power\n");

  /* In the half spectrum's inside and on its two self-redundant planes. */
  const struct {
    uint32_t n;
    int m[3];
  } waves[] = {{32, {3, 0, 0}}, {32, {0, 0, 5}}, {32, {2, -3, 4}},
    {32, {-6, 7, 0}}, {33, {0, 4, 0}}, {33, {5, -5, 6}}, {33, {0, 0, 15}}};

  for (size_t w = 0; w < sizeof waves / sizeof *waves; w++) {
    const uint32_t n = waves[w].n;
    const int* m = waves[w].m;
    const double amplitude = 0.3;
    sif_grid_t* g = plane_wave(n, m, amplitude, 0.7);
    sif_real* before = malloc(g->total_cells * sizeof(sif_real));
    memcpy(before, g->values, g->total_cells * sizeof(sif_real));

    sif_power_spectrum_t* ps =
      measure(g, NULL, 0, SIF_POWER_SPECTRUM_KEEP_WINDOW);
    CHECK(ps != NULL, "wave %zu: %s", w, sif_error_message());
    if (ps) {
      CHECK(ps->n_k == n / 2 - 1 && ps->n_z == 1 && ps->z[0] == 0.5f &&
              ps->units == SIF_PK_UNITS_H && ps->kind &&
              strcmp(ps->kind, "measured") == 0 && ps->backend &&
              strcmp(ps->backend, "sif") == 0 && ps->backend_version,
        "wave %zu: wrong metadata", w);
      CHECK(!ps->shot_noise && n_warnings == 0,
        "wave %zu: no shot noise is known, and nothing to warn about", w);
      CHECK(memcmp(before, g->values, g->total_cells * sizeof(sif_real)) == 0,
        "wave %zu: the grid should not change", w);

      const double mode =
        sqrt((double)(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]));
      const uint32_t bin = (uint32_t)floor(mode + 0.5) - 1;
      /* A cosine is two modes of A / 2 each. */
      const double want =
        2.0 * VOLUME * 0.25 * amplitude * amplitude / (double)ps->n_modes[bin];
      for (uint32_t b = 0; b < ps->n_k; b++) {
        const double got = (double)ps->pk[b];
        CHECK(b == bin ? fabs(got / want - 1.0) < 1e-4 : got < 1e-6 * want,
          "wave %zu, bin %u: P = %g (expected %g)", w, b, got,
          b == bin ? want : 0.0);
      }
    }
    sif_power_spectrum_free(ps);

    /* Divided out, the window raises the one mode by 1 / W^2. */
    ps = measure(g, NULL, 0, 0);
    sif_power_spectrum_t* kept =
      measure(g, NULL, 0, SIF_POWER_SPECTRUM_KEEP_WINDOW);
    if (ps && kept) {
      double window = 1.0;
      for (int a = 0; a < 3; a++) {
        const double x = SIF_PI * (double)m[a] / (double)n;
        if (m[a])
          window *= pow(sin(x) / x, 2.0);
      }
      const uint32_t bin =
        (uint32_t)floor(
          sqrt((double)(m[0] * m[0] + m[1] * m[1] + m[2] * m[2])) + 0.5) -
        1;
      const double ratio = (double)ps->pk[bin] / (double)kept->pk[bin];
      CHECK(fabs(ratio * window * window - 1.0) < 1e-4,
        "wave %zu: the window divided out is %g (expected %g)", w, 1.0 / ratio,
        window * window);
    }
    sif_power_spectrum_free(ps);
    sif_power_spectrum_free(kept);
    free(before);
    sif_grid_free(g);
  }
  printf("  ok\n");
}

/* Bins on, between and across the shells of integer modes, against counting
 * the modes one by one. */
static void test_bins(void) {
  printf("bins: the modes and the mean k of a plain enumeration\n");

  const double cuts[][5] = {{1, 2, 3, 4, 16}, {0.5, 1.5, 2.5, 7.25, 12},
    {0, 1.41, 1.42, 3, 9.99}, {5, 6, 7, 8, 15.5}};
  for (int parity = 0; parity < 2; parity++) {
    const int n = 32 + parity;
    const int m[3] = {1, 2, 3};
    sif_grid_t* g = plane_wave((uint32_t)n, m, 0.1, 0.0);
    for (size_t c = 0; c < sizeof cuts / sizeof *cuts; c++) {
      sif_real edges[5];
      for (int e = 0; e < 5; e++)
        edges[e] = (sif_real)(cuts[c][e] * FUNDAMENTAL);
      sif_power_spectrum_t* ps =
        measure(g, edges, 4, SIF_POWER_SPECTRUM_KEEP_WINDOW);
      CHECK(ps != NULL, "cuts %zu: %s", c, sif_error_message());
      if (!ps)
        continue;

      for (int b = 0; b < 4; b++) {
        uint64_t count = 0;
        double sum = 0.0;
        for (int x = -(n - 1) / 2; x <= n / 2; x++)
          for (int y = -(n - 1) / 2; y <= n / 2; y++)
            for (int z = -(n - 1) / 2; z <= n / 2; z++) {
              const double m2 = (double)(x * x + y * y + z * z);
              const double lo = cuts[c][b] * cuts[c][b];
              const double hi = cuts[c][b + 1] * cuts[c][b + 1];
              if (m2 == 0.0 || m2 < lo - 1e-9 ||
                  (b < 3 ? m2 >= hi - 1e-9 : m2 > hi + 1e-9))
                continue;
              count++;
              sum += sqrt(m2);
            }
        const double k = sum / (double)count * FUNDAMENTAL;
        CHECK(ps->n_modes[b] == count && fabs((double)ps->k[b] / k - 1) < 1e-6,
          "%d^3, cuts %zu, bin %d: %llu modes at %g (expected %llu at %g)", n,
          c, b, (unsigned long long)ps->n_modes[b], (double)ps->k[b],
          (unsigned long long)count, k);
      }
      sif_power_spectrum_free(ps);
    }
    sif_grid_free(g);
  }
  printf("  ok\n");
}

static void test_shot_noise(void) {
  printf("Poisson points: their power is the shot noise reported\n");

  const uint64_t n_points = SIF_TEST_SCALE(200000);
  const uint32_t n = 64;
  const sif_real edges[] = {(sif_real)(1.5 * FUNDAMENTAL),
    (sif_real)(12 * FUNDAMENTAL), (sif_real)(20 * FUNDAMENTAL),
    (sif_real)(27 * FUNDAMENTAL), (sif_real)(32 * FUNDAMENTAL)};

  for (int weighted = 0; weighted <= 1; weighted++) {
    sif_field_t* f = poisson_field(n_points, weighted);
    double sum = 0.0, square = 0.0;
    for (uint64_t i = 0; i < n_points; i++) {
      const double w = weighted ? (double)f->weights[i] : 1.0;
      sum += w;
      square += w * w;
    }
    const double flat = VOLUME * square / (sum * sum);

    for (int scheme = SIF_ASSIGNMENT_NGP; scheme <= SIF_ASSIGNMENT_PCS;
      scheme++)
      for (int inter = 0; inter <= 1; inter++)
        for (int keep = 0; keep <= 1; keep++) {
          sif_grid_t* g = sif_grid_alloc(n, BOX);
          CHECK(g && !(g->shot_noise > 0.0f), "a new grid knows no shot noise");
          CHECK(sif_grid_assign(g, f, (sif_assignment_t)scheme,
                  inter ? SIF_GRID_INTERLACE : 0) == SIF_OK &&
                  fabs((double)g->shot_noise / flat - 1.0) < 1e-6,
            "scheme %d: shot noise %g (expected %g)", scheme,
            (double)g->shot_noise, flat);

          /* A density and its contrast have the same spectrum. */
          const sif_option opt = keep ? SIF_POWER_SPECTRUM_KEEP_WINDOW : 0;
          sif_power_spectrum_t* density = measure(g, edges, 4, opt);
          CHECK(sif_grid_to_density_contrast(g) == SIF_OK, "no contrast");
          sif_power_spectrum_t* ps = measure(g, edges, 4, opt);
          CHECK(density && ps && ps->shot_noise, "scheme %d: %s", scheme,
            sif_error_message());

          for (int b = 0; density && ps && ps->shot_noise && b < 4; b++) {
            CHECK(fabs((double)density->pk[b] / (double)ps->pk[b] - 1.0) < 1e-4,
              "scheme %d, bin %d: %g from the density, %g from its contrast",
              scheme, b, (double)density->pk[b], (double)ps->pk[b]);
            /* Gaussian scatter, sqrt(2 / n_modes), at five sigma. */
            const double ratio = (double)ps->pk[b] / (double)ps->shot_noise[b];
            const double tol = 5.0 * sqrt(2.0 / (double)ps->n_modes[b]);
            CHECK(fabs(ratio - 1.0) < tol,
              "scheme %d%s%s%s, bin %d: P / shot noise = %g (expected 1 +- %g)",
              scheme, inter ? ", interlaced" : "", keep ? ", window kept" : "",
              weighted ? ", weighted" : "", b, ratio, tol);
          }
          sif_power_spectrum_free(density);
          sif_power_spectrum_free(ps);
          sif_grid_free(g);
        }
    sif_field_free(f);
  }

  /* Tessellation samples are not Poisson points. */
  sif_field_t* f = poisson_field(2000, 0);
  sif_chain_mesh_t* mesh = sif_chain_mesh_alloc(8, BOX, f, 0);
  sif_tessellation_t* t =
    mesh ? sif_tessellation_alloc(mesh, 4, 1, SIF_PBC_PERIODIC) : NULL;
  sif_grid_t* g = sif_grid_alloc(16, BOX);
  CHECK(t && g && sif_grid_assign_cic(g, f) == SIF_OK && g->shot_noise > 0.0f &&
          sif_grid_assign_cic_tessellation(g, t) == SIF_OK &&
          !(g->shot_noise > 0.0f),
    "a tessellation should leave the shot noise unknown");
  sif_power_spectrum_t* ps = measure(g, NULL, 0, 0);
  CHECK(ps && ps->n_modes && !ps->shot_noise, "no shot noise to report");
  sif_power_spectrum_free(ps);
  sif_grid_free(g);
  sif_tessellation_free(t);
  sif_chain_mesh_free(mesh);
  sif_field_free(f);
  printf("  ok\n");
}

static void test_warnings(void) {
  printf("aliasing: warned about where it is, once, and only there\n");

  const int m[3] = {1, 2, 3};
  sif_grid_t* g = plane_wave(64, m, 0.1, 0.0);
  sif_power_spectrum_free(measure(g, NULL, 0, 0));
  CHECK(n_warnings == 1 && strstr(last_warning, "aliased") &&
          strstr(last_warning, "interlacing"),
    "CIC up to Nyquist should warn once: %d, '%s'", n_warnings, last_warning);

  const sif_real low[] = {(sif_real)FUNDAMENTAL, (sif_real)(4 * FUNDAMENTAL),
    (sif_real)(12 * FUNDAMENTAL)};
  sif_power_spectrum_free(measure(g, low, 2, 0));
  CHECK(
    n_warnings == 0, "bins far below Nyquist should not: '%s'", last_warning);
  sif_power_spectrum_free(measure(g, NULL, 0, SIF_POWER_SPECTRUM_KEEP_WINDOW));
  CHECK(n_warnings == 0, "nor with the window kept: '%s'", last_warning);

  g->interlaced = 1;
  g->assignment = SIF_ASSIGNMENT_TSC;
  sif_power_spectrum_free(measure(g, NULL, 0, 0));
  CHECK(n_warnings == 0, "nor TSC interlaced: '%s'", last_warning);
  g->assignment = SIF_ASSIGNMENT_NGP;
  sif_power_spectrum_free(measure(g, NULL, 0, 0));
  CHECK(n_warnings == 1 && strstr(last_warning, "higher-order"),
    "an interlaced grid should be told of the scheme: '%s'", last_warning);

  g->interlaced = 0;
  g->assignment = SIF_ASSIGNMENT_UNKNOWN;
  sif_power_spectrum_free(measure(g, low, 2, 0));
  CHECK(n_warnings == 1 && strstr(last_warning, "taken as CIC"),
    "an unknown scheme should warn: '%s'", last_warning);
  sif_power_spectrum_free(measure(g, low, 2, SIF_POWER_SPECTRUM_KEEP_WINDOW));
  CHECK(
    n_warnings == 0, "and not matter with the window kept: '%s'", last_warning);
  sif_grid_free(g);
  printf("  ok\n");
}

static void test_refusals(void) {
  printf("refusals: each says what is wrong\n");

  const int m[3] = {1, 0, 0};
  sif_grid_t* g = plane_wave(16, m, 0.1, 0.0);
  const double nyquist = 8 * FUNDAMENTAL;
  const sif_real good[] = {
    (sif_real)FUNDAMENTAL, (sif_real)(3 * FUNDAMENTAL), (sif_real)nyquist};

#define REFUSED(call, needle)                                                  \
  do {                                                                         \
    sif_error_clear();                                                         \
    sif_power_spectrum_t* refused = (call);                                    \
    CHECK(!refused && error_has(needle), #call ": '%s' (expected '%s')",       \
      sif_error_message(), needle);                                            \
    sif_power_spectrum_free(refused);                                          \
  } while (0)
#define GRID_PK(g, e, n, z, units, opt)                                        \
  sif_power_spectrum_grid(g, e, n, z, units, opt)

  sif_power_spectrum_t* ps = measure(g, good, 2, 0);
  CHECK(
    ps != NULL, "an edge at Nyquist should be taken: %s", sif_error_message());
  sif_power_spectrum_free(ps);

  REFUSED(GRID_PK(NULL, good, 2, 0, SIF_PK_UNITS_H, 0), "grid: NULL");
  REFUSED(GRID_PK(g, good, 2, 0, SIF_PK_UNITS_UNKNOWN, 0), "units");
  REFUSED(GRID_PK(g, good, 2, -1, SIF_PK_UNITS_H, 0), "z: -1");
  REFUSED(GRID_PK(g, good, 2, (sif_real)NAN, SIF_PK_UNITS_H, 0), "z: ");
  REFUSED(GRID_PK(g, good, 2, 0, SIF_PK_UNITS_H, 1u << 20), "opt");
  REFUSED(GRID_PK(g, good, 1, 0, SIF_PK_UNITS_H, 0), "1 bins");

  const sif_real unsorted[] = {good[1], good[0], good[2]};
  const sif_real negative[] = {-1.0f, good[1], good[2]};
  const sif_real nan_edge[] = {good[0], (sif_real)NAN, good[2]};
  const sif_real past[] = {good[0], good[1], (sif_real)(1.01 * nyquist)};
  const sif_real empty[] = {good[0], (sif_real)(1.1 * FUNDAMENTAL),
    (sif_real)(1.2 * FUNDAMENTAL), good[2]};
  const sif_real none[] = {0.0f, (sif_real)(0.5 * FUNDAMENTAL), good[2]};
  REFUSED(GRID_PK(g, unsorted, 2, 0, SIF_PK_UNITS_H, 0), "k_edges[1]");
  REFUSED(GRID_PK(g, negative, 2, 0, SIF_PK_UNITS_H, 0), "k_edges[0]");
  REFUSED(GRID_PK(g, nan_edge, 2, 0, SIF_PK_UNITS_H, 0), "k_edges[1]");
  REFUSED(GRID_PK(g, past, 2, 0, SIF_PK_UNITS_H, 0), "Nyquist");
  REFUSED(GRID_PK(g, empty, 3, 0, SIF_PK_UNITS_H, 0), "bin 1: no modes");
  REFUSED(GRID_PK(g, none, 2, 0, SIF_PK_UNITS_H, 0), "bin 0: no modes");

  g->content = SIF_GRID_EMPTY;
  REFUSED(GRID_PK(g, good, 2, 0, SIF_PK_UNITS_H, 0), "nothing assigned");
  /* A density with no mean to divide by. */
  g->content = SIF_GRID_DENSITY;
  memset(g->values, 0, g->total_cells * sizeof(sif_real));
  REFUSED(GRID_PK(g, good, 2, 0, SIF_PK_UNITS_H, 0), "mean density");
  sif_grid_free(g);

  g = plane_wave(5, m, 0.1, 0.0);
  REFUSED(GRID_PK(g, NULL, 0, 0, SIF_PK_UNITS_H, 0), "at least 6^3");
  sif_grid_free(g);
  printf("  ok\n");
}

int main(void) {
  if (test_configure("warning", true) != 0)
    return 1;
  const sif_log_sink_t sink = {count_warnings, NULL, NULL};
  if (sif_log_sink_set(&sink) != SIF_OK)
    return 1;

  test_plane_waves();
  test_bins();
  test_shot_noise();
  test_warnings();
  test_refusals();

  sif_system_finalise();
  printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures,
    failures == 1 ? "" : "s");
  return failures != 0;
}
