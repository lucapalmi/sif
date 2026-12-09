/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * End-to-end check for both void finders.
 *
 * Builds a uniform field with four evacuated spheres carved out, runs the full
 * pipeline (CIC -> overdensity -> finder) and asserts that each finder
 * recovers exactly those four voids, at the right places and with sensible
 * radii. Exercises the options that take different code paths.
 */
#include "sif/core/settings.h"
#include "sif/core/system.h"
#include "sif/finder/exodus_finder.h"
#include "sif/finder/spherical_finder.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/chain_mesh.h"
#include "sif/structures/field.h"
#include "sif/structures/grid.h"

#include "finder/exodus_checkpoint.h"
#include "finder/exodus_internal.h"
#include "finder/utils.h"

#include <dirent.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "test_util.h"

static int failures = 0;

#define CHECK(cond, msg, ...)                                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      printf("  FAIL: " msg "\n", ##__VA_ARGS__);                              \
      failures++;                                                              \
    }                                                                          \
  } while (0)

/* Minima and displacement. */
#define MINIMA_OPTIONS (SIF_FINDER_SEEDS_MINIMA | SIF_FINDER_OVERLAP_DISPLACE)

#define BOX    200.0f
#define N_GRID 32
/* NOT scaled under sanitizers: the finder needs a physically meaningful
 * density field, and thinning the particles would make the voids undetectable.
 * The instrumented build drops option cases instead (see main). */
#define N_P 60000

#define CELL (BOX / (sif_real)N_GRID)

/* Mesh resolution for the exodus finder. The finder used to pick this
 * itself; now that the caller owns the mesh, sif_finder_suggest_mesh_cells
 * does, which also keeps this test honest about the recommended path. */
#define MESH_CELLS sif_finder_suggest_mesh_cells(N_P, BOX, radii[0], 0)

static uint64_t rng_state = 0x243F6A8885A308D3ULL;
static double next_uniform(void) {
  rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
  return (double)((rng_state >> 11) & 0x1FFFFFFFFFFFFFULL) /
         (double)0x20000000000000ULL;
}

typedef struct {
  double x, y, z, r;
} hole_t;

static const hole_t holes[] = {
  {50.0, 50.0, 50.0, 26.0},
  {150.0, 140.0, 60.0, 21.0},
  {70.0, 160.0, 150.0, 18.0},
  {160.0, 40.0, 170.0, 15.0},
};
static const int n_holes = (int)(sizeof(holes) / sizeof(holes[0]));

static const sif_real radii[] = {30.0f, 25.0f, 20.0f, 16.0f, 13.0f, 10.0f};
static const uint32_t n_radii = (uint32_t)(sizeof(radii) / sizeof(radii[0]));

static int inside_a_hole(double x, double y, double z) {
  for (int h = 0; h < n_holes; h++) {
    const double dx = x - holes[h].x, dy = y - holes[h].y, dz = z - holes[h].z;
    if (dx * dx + dy * dy + dz * dz < holes[h].r * holes[h].r)
      return 1;
  }
  return 0;
}

static void make_field(sif_real* x, sif_real* y, sif_real* z) {
  rng_state = 0x243F6A8885A308D3ULL;
  uint64_t n = 0;
  while (n < N_P) {
    const double px = next_uniform() * BOX;
    const double py = next_uniform() * BOX;
    const double pz = next_uniform() * BOX;
    /* Keep a 3% residual inside the holes so they are underdense, not empty. */
    if (inside_a_hole(px, py, pz) && next_uniform() > 0.03)
      continue;
    x[n] = (sif_real)px;
    y[n] = (sif_real)py;
    z[n] = (sif_real)pz;
    n++;
  }
}

/*
 * Each recovered void must sit on a distinct injected hole. A centre is where
 * the smoothed field puts it, which shot noise moves by more than a cell, so
 * allow a couple of cells of slack.
 */
static void check_catalogue(const char* label, const sif_catalogue_t* cat,
  sif_real r_lo_factor, sif_real r_hi_factor) {

  CHECK(cat != NULL, "%s: finder returned NULL", label);
  if (!cat)
    return;

  CHECK(cat->n_voids == (uint64_t)n_holes, "%s: found %llu voids, expected %d",
    label, (unsigned long long)cat->n_voids, n_holes);

  int matched[4] = {0};

  for (uint64_t i = 0; i < cat->n_voids; i++) {
    int best = -1;
    double best_d = 1e300;

    for (int h = 0; h < n_holes; h++) {
      const double dx = (double)cat->cx[i] - holes[h].x;
      const double dy = (double)cat->cy[i] - holes[h].y;
      const double dz = (double)cat->cz[i] - holes[h].z;
      const double d = sqrt(dx * dx + dy * dy + dz * dz);
      if (d < best_d) {
        best_d = d;
        best = h;
      }
    }

    CHECK(best_d <= 2.0 * (double)CELL,
      "%s: void %llu at (%.1f, %.1f, %.1f) is %.2f from the nearest hole "
      "(tolerance %.2f)",
      label, (unsigned long long)i, (double)cat->cx[i], (double)cat->cy[i],
      (double)cat->cz[i], best_d, 2.0 * (double)CELL);

    if (best >= 0) {
      CHECK(matched[best] == 0, "%s: two voids matched hole %d", label, best);
      matched[best] = 1;

      const double r = (double)cat->radii[i];
      CHECK(
        r >= r_lo_factor * holes[best].r && r <= r_hi_factor * holes[best].r,
        "%s: void on hole %d has r = %.2f, expected within [%.2f, %.2f]", label,
        best, r, r_lo_factor * holes[best].r, r_hi_factor * holes[best].r);
    }
  }

  for (int h = 0; h < n_holes; h++)
    CHECK(matched[h] == 1, "%s: hole %d was not recovered", label, h);
}

static void run_case(const char* label, sif_option opts, sif_real overlap) {
  printf("%s\n", label);

  sif_real* x = malloc(N_P * sizeof(sif_real));
  sif_real* y = malloc(N_P * sizeof(sif_real));
  sif_real* z = malloc(N_P * sizeof(sif_real));
  make_field(x, y, z);

  /* --- spherical finder --- */
  {
    sif_field_t* f = sif_field_alloc(N_P);
    CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
      "sif_field_assign_positions failed");
    sif_grid_t* g = sif_grid_alloc(N_GRID, BOX);
    CHECK(sif_grid_assign_cic(g, f) == SIF_OK, "CIC assignment failed");
    CHECK(sif_grid_to_density_contrast(g) == SIF_OK, "density contrast failed");

    /* Snapshot the input so the grid-restoration contract can be checked:
     * the finder smooths in place, so a correct run has to put the original
     * field back unless SIF_FINDER_CONSUME_GRID was asked for. */
    sif_real* before = malloc((size_t)g->total_cells * sizeof(sif_real));
    memcpy(before, g->values, (size_t)g->total_cells * sizeof(sif_real));

    sif_catalogue_t* cat =
      sif_finder_spherical(g, radii, n_radii, -0.7f, overlap, opts);
    /* Fixed radii: the finder can only report one of the requested sizes, so
     * it lands on the rung nearest the hole rather than on the hole itself.
     * That rung can exceed the hole: an empty hole of radius p smoothed at R
     * reads as -(p/R)^3, so it still clears a threshold t while
     * R <= p * |t|^(-1/3), which at -0.7 is 1.13 p. The upper factor allows
     * that plus a little for the grid. */
    check_catalogue("spherical", cat, 0.55f, 1.15f);
    sif_catalogue_free(cat);

    if (!(opts & SIF_FINDER_CONSUME_GRID)) {
      /* Round trip through the FFT, so exact equality is not on offer. */
      sif_real worst = 0.0f;
      for (uint64_t i = 0; i < g->total_cells; i++) {
        const sif_real d = SIF_REAL_ABS(g->values[i] - before[i]);
        if (d > worst)
          worst = d;
      }
      CHECK(worst < 1e-3f, "grid should be restored (worst drift %g)",
        (double)worst);
    }
    free(before);

    sif_grid_free(g);
    sif_field_free(f);
  }

  /* --- exodus finder --- */
  {
    sif_field_t* f = sif_field_alloc(N_P);
    CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
      "sif_field_assign_positions failed");
    sif_grid_t* g = sif_grid_alloc(N_GRID, BOX);
    CHECK(sif_grid_assign_cic(g, f) == SIF_OK, "CIC assignment failed");
    CHECK(sif_grid_to_density_contrast(g) == SIF_OK, "density contrast failed");

    /* The finder borrows the mesh, so the field it was built from is dead
     * weight from here on and is released before the run. The index map is
     * dead weight too -- no finder reads it -- so this doubles as coverage
     * that the rescaling really does not need it. */
    sif_chain_mesh_t* mesh =
      sif_chain_mesh_alloc(MESH_CELLS, BOX, f, SIF_MESH_DROP_INDICES);
    CHECK(mesh != NULL, "chain mesh construction failed");
    sif_field_free(f);

    sif_catalogue_t* cat = sif_finder_exodus_raw(
      g, mesh, radii, n_radii, -0.7f, overlap, opts, NULL);
    /* Rescaling grows the void until the enclosed density crosses the
     * threshold, which overshoots the geometric hole edge somewhat. */
    check_catalogue("exodus   ", cat, 0.9f, 1.5f);
    sif_catalogue_free(cat);

    sif_chain_mesh_free(mesh);
    sif_grid_free(g);
  }

  free(x);
  free(y);
  free(z);
  printf("  ok\n");
}

/* --- weights --- */

/*
 * One full exodus pipeline -- grid, mesh, finder -- on the given columns, with
 * the weights assigned when `w` is non-NULL. Both halves of the finder read
 * the weights (the grid through the CIC deposit, the rescaling through the
 * mesh), so this is what a caller with a weighted field actually runs.
 */
static sif_field_t* weighted_field(
  const sif_real* x, const sif_real* y, const sif_real* z, const sif_real* w) {
  sif_field_t* f = sif_field_alloc(N_P);
  CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
    "sif_field_assign_positions failed");
  if (w)
    CHECK(sif_field_assign_weights(f, w) == SIF_OK,
      "sif_field_assign_weights failed");
  return f;
}

/* The grid from one set of weights and the mesh from another, so that the
 * finder's own refusal can be tested with a grid that is fine. */
static sif_catalogue_t* exodus_on_split(const sif_real* x, const sif_real* y,
  const sif_real* z, const sif_real* grid_w, const sif_real* mesh_w) {

  sif_field_t* fg = weighted_field(x, y, z, grid_w);
  sif_grid_t* g = sif_grid_alloc(N_GRID, BOX);
  CHECK(sif_grid_assign_cic(g, fg) == SIF_OK, "CIC assignment failed");
  CHECK(sif_grid_to_density_contrast(g) == SIF_OK, "density contrast failed");
  sif_field_free(fg);

  sif_field_t* fm = weighted_field(x, y, z, mesh_w);
  sif_chain_mesh_t* mesh =
    sif_chain_mesh_alloc(MESH_CELLS, BOX, fm, SIF_MESH_DROP_INDICES);
  sif_field_free(fm);

  sif_catalogue_t* cat =
    mesh ? sif_finder_exodus_raw(g, mesh, radii, n_radii, -0.7f, 0.0f, 0, NULL)
         : NULL;

  sif_chain_mesh_free(mesh);
  sif_grid_free(g);
  return cat;
}

static sif_catalogue_t* exodus_on(
  const sif_real* x, const sif_real* y, const sif_real* z, const sif_real* w) {
  return exodus_on_split(x, y, z, w, w);
}

/* Bit for bit: same voids, same order, same centres and radii. */
static void check_same_catalogue(
  const char* label, const sif_catalogue_t* got, const sif_catalogue_t* ref) {

  CHECK(got && ref, "%s: a run returned NULL", label);
  if (!got || !ref)
    return;

  CHECK(got->n_voids == ref->n_voids, "%s: %llu voids, reference has %llu",
    label, (unsigned long long)got->n_voids, (unsigned long long)ref->n_voids);
  if (got->n_voids != ref->n_voids)
    return;

  for (uint64_t i = 0; i < got->n_voids; i++) {
    CHECK(got->cx[i] == ref->cx[i] && got->cy[i] == ref->cy[i] &&
            got->cz[i] == ref->cz[i] && got->radii[i] == ref->radii[i],
      "%s: void %llu is (%g, %g, %g; r=%.6f), reference (%g, %g, %g; "
      "r=%.6f)",
      label, (unsigned long long)i, (double)got->cx[i], (double)got->cy[i],
      (double)got->cz[i], (double)got->radii[i], (double)ref->cx[i],
      (double)ref->cy[i], (double)ref->cz[i], (double)ref->radii[i]);
  }
}

static void run_weighted_cases(void) {
  printf("weights\n");

  sif_real* x = malloc(N_P * sizeof(sif_real));
  sif_real* y = malloc(N_P * sizeof(sif_real));
  sif_real* z = malloc(N_P * sizeof(sif_real));
  sif_real* w = malloc(N_P * sizeof(sif_real));

#if !SIF_TEST_INSTRUMENTED
  /*
   * A uniform weight has to change nothing. The density is normalised to the
   * mean weight, so a constant factor cancels -- and with a power of two it
   * cancels exactly, in every sum and every comparison, so the catalogue has
   * to come back bit for bit. A weight of 1 checks the weighted path against
   * the unweighted one; a weight of 4 checks that nothing in either half of
   * the finder forgot to normalise.
   */
  make_field(x, y, z);
  sif_catalogue_t* ref = exodus_on(x, y, z, NULL);

  for (uint64_t i = 0; i < N_P; i++)
    w[i] = 1.0f;
  sif_catalogue_t* ones = exodus_on(x, y, z, w);
  check_same_catalogue("weights = 1", ones, ref);

  for (uint64_t i = 0; i < N_P; i++)
    w[i] = 4.0f;
  sif_catalogue_t* fours = exodus_on(x, y, z, w);
  check_same_catalogue("weights = 4", fours, ref);

  sif_catalogue_free(ref);
  sif_catalogue_free(ones);
  sif_catalogue_free(fours);
#endif

  /*
   * Voids that exist only in the weights. The tracers are spread uniformly,
   * holes included, and the ones inside a hole weigh nothing -- so counted,
   * the box is featureless, and weighted it holds the same four voids the
   * position-only field does. Only a finder that reads the weights on both
   * sides can recover them with the right radii: a weightless tracer is also
   * what exercises the bins the walk skips for carrying no weight.
   */
  rng_state = 0x243F6A8885A308D3ULL;
  for (uint64_t i = 0; i < N_P; i++) {
    const double px = next_uniform() * BOX;
    const double py = next_uniform() * BOX;
    const double pz = next_uniform() * BOX;
    x[i] = (sif_real)px;
    y[i] = (sif_real)py;
    z[i] = (sif_real)pz;
    w[i] = inside_a_hole(px, py, pz) ? 0.0f : 1.0f;
  }

  sif_catalogue_t* cat = exodus_on(x, y, z, w);
  check_catalogue("weight-only voids", cat, 0.9f, 1.5f);
  sif_catalogue_free(cat);

  /* The walk can only rule shells out while the enclosed weight grows with
   * the radius, so anything that breaks that is refused rather than run. */
  w[N_P / 2] = -1.0f;
  cat = exodus_on(x, y, z, w);
  CHECK(cat == NULL, "a negative weight should be refused");
  sif_catalogue_free(cat);

  /* A NaN is refused twice over. The grid cannot be normalised, since its
   * mean is NaN -- and the finder, handed a grid built from clean weights,
   * still refuses the mesh that carries it. */
  sif_real* clean = malloc(N_P * sizeof(sif_real));
  memcpy(clean, w, N_P * sizeof(sif_real));
  clean[N_P / 2] = 1.0f;
  w[N_P / 2] = 0.0f / 0.0f; /* NaN */

  sif_field_t* fnan = weighted_field(x, y, z, w);
  sif_grid_t* gnan = sif_grid_alloc(N_GRID, BOX);
  CHECK(sif_grid_assign_cic(gnan, fnan) == SIF_OK, "CIC assignment failed");
  CHECK(sif_grid_to_density_contrast(gnan) == SIF_ERR_RANGE,
    "a grid holding a NaN should not normalise");
  sif_grid_free(gnan);
  sif_field_free(fnan);

  cat = exodus_on_split(x, y, z, clean, w);
  CHECK(cat == NULL, "a NaN weight should be refused");
  sif_catalogue_free(cat);
  free(clean);

  free(x);
  free(y);
  free(z);
  free(w);
  printf("  ok\n");
}

/* --- the radius, recomputed --- */

static int cmp_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/*
 * The radius by definition, from every particle in the box: the outermost
 * particle distance d in (rung, r_search] at which the particles strictly
 * inside -- the one on the surface not counted -- are at most (1 + t) times
 * the mean count of a sphere of radius d. Nothing here shares code with the
 * finder's histogram walk, which is what the comparison is for. Returns -1
 * when no distance in the range qualifies.
 */
static double brute_force_radius(const sif_real* x, const sif_real* y,
  const sif_real* z, double cx, double cy, double cz, double rung,
  double r_search, double threshold, double* scratch) {

  const double half = 0.5 * (double)BOX;
  uint64_t n_core = 0, n_shell = 0;

  for (uint64_t p = 0; p < N_P; p++) {
    double dx = fabs((double)x[p] - cx);
    double dy = fabs((double)y[p] - cy);
    double dz = fabs((double)z[p] - cz);
    dx = dx > half ? (double)BOX - dx : dx;
    dy = dy > half ? (double)BOX - dy : dy;
    dz = dz > half ? (double)BOX - dz : dz;
    const double d = sqrt(dx * dx + dy * dy + dz * dz);
    if (d <= rung)
      n_core++;
    else if (d <= r_search)
      scratch[n_shell++] = d;
  }
  qsort(scratch, n_shell, sizeof(double), cmp_double);

  /* In double: SIF_PI is a sif_real, and M_PI is not C99. */
  const double pi = 3.14159265358979323846;
  const double k = (1.0 + threshold) * (double)N_P /
                   ((double)BOX * (double)BOX * (double)BOX) * 4.0 / 3.0 * pi;
  for (uint64_t i = n_shell; i-- > 0;) {
    const double d = scratch[i];
    if ((double)(n_core + i) <= k * d * d * d)
      return d;
  }
  return -1.0;
}

/*
 * One rung at a time, so that each void's search range is known exactly, and
 * every radius in the catalogue checked against brute_force_radius(). A
 * radius is a particle distance, so the two agree to float rounding or the
 * walk is wrong -- the bin skipping, the refinement window, the periodic
 * images. With one rung the reach cannot be extended past r_search.
 */
static void run_radius_oracle(void) {
  printf("radius against brute force\n");

  sif_real* x = malloc(N_P * sizeof(sif_real));
  sif_real* y = malloc(N_P * sizeof(sif_real));
  sif_real* z = malloc(N_P * sizeof(sif_real));
  double* scratch = malloc(N_P * sizeof(double));
  make_field(x, y, z);

  const struct {
    sif_real rung;
    sif_option opt;
  } cases[] = {
    {16.0f, 0},
    {20.0f, 0},
    {13.0f, 0},
    /* Centres off the nodes: the radius reported is still exactly the
     * tracers' at the centre reported. */
    {16.0f, MINIMA_OPTIONS},
    {16.0f, SIF_FINDER_REFINE_NEWTON},
    {16.0f, SIF_FINDER_SEEDS_MINIMA | SIF_FINDER_REFINE_HILL},
  };

  for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
    sif_field_t* f = sif_field_alloc(N_P);
    CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
      "sif_field_assign_positions failed");
    sif_grid_t* g = sif_grid_alloc(N_GRID, BOX);
    CHECK(sif_grid_assign_cic(g, f) == SIF_OK, "CIC assignment failed");
    CHECK(sif_grid_to_density_contrast(g) == SIF_OK, "density contrast failed");
    sif_chain_mesh_t* mesh =
      sif_chain_mesh_alloc(MESH_CELLS, BOX, f, SIF_MESH_DROP_INDICES);
    sif_field_free(f);

    const sif_real rung[] = {cases[c].rung};
    sif_catalogue_t* cat =
      sif_finder_exodus_raw(g, mesh, rung, 1, -0.7f, 0.0f, cases[c].opt, NULL);
    CHECK(cat && cat->n_voids > 0, "rung %.0f: no voids to check",
      (double)cases[c].rung);

    /* The same reach the finder computes for a first rung. */
    const double r0 = (double)cases[c].rung;
    const double r_search =
      r0 + fmax((SIF__FINDER_SEARCH_FACTOR - 1.0) * r0, 3.0 * CELL);

    for (uint64_t i = 0; cat && i < cat->n_voids; i++) {
      const double want = brute_force_radius(x, y, z, (double)cat->cx[i],
        (double)cat->cy[i], (double)cat->cz[i], r0, r_search, -0.7, scratch);
      const double got = (double)cat->radii[i];
      CHECK(want > 0.0 && fabs(got - want) <= 1e-5 * want,
        "rung %.0f, void %llu at (%g, %g, %g): r = %.6f, brute force %.6f", r0,
        (unsigned long long)i, (double)cat->cx[i], (double)cat->cy[i],
        (double)cat->cz[i], got, want);
    }

    sif_catalogue_free(cat);
    sif_chain_mesh_free(mesh);
    sif_grid_free(g);
  }

  free(scratch);
  free(x);
  free(y);
  free(z);
  printf("  ok\n");
}

/* --- what the catalogue must not depend on --- */

static sif_catalogue_t* exodus_with_mesh(const sif_real* x, const sif_real* y,
  const sif_real* z, uint32_t mesh_cells) {

  sif_field_t* f = sif_field_alloc(N_P);
  CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
    "sif_field_assign_positions failed");
  sif_grid_t* g = sif_grid_alloc(N_GRID, BOX);
  CHECK(sif_grid_assign_cic(g, f) == SIF_OK, "CIC assignment failed");
  CHECK(sif_grid_to_density_contrast(g) == SIF_OK, "density contrast failed");
  sif_chain_mesh_t* mesh =
    sif_chain_mesh_alloc(mesh_cells, BOX, f, SIF_MESH_DROP_INDICES);
  sif_field_free(f);

  sif_catalogue_t* cat =
    mesh ? sif_finder_exodus_raw(g, mesh, radii, n_radii, -0.7f, 0.0f, 0, NULL)
         : NULL;

  sif_chain_mesh_free(mesh);
  sif_grid_free(g);
  return cat;
}

/*
 * The mesh only indexes the particles and the speculative batches only group
 * the candidates, so neither may change a single bit of the catalogue. The
 * thread count is fixed at sif_system_init(), so the single-threaded run
 * brings the system down and up again around it, and restores the original
 * configuration afterwards.
 */
static void run_invariance(sif_config_t* cfg) {
  printf("mesh and thread invariance\n");

  sif_real* x = malloc(N_P * sizeof(sif_real));
  sif_real* y = malloc(N_P * sizeof(sif_real));
  sif_real* z = malloc(N_P * sizeof(sif_real));
  make_field(x, y, z);

  sif_catalogue_t* ref = exodus_with_mesh(x, y, z, MESH_CELLS);

  /* From the coarsest mesh the search sphere allows to several times the
   * suggestion: the walk's cost moves, the answer may not. */
  const uint32_t meshes[] = {4, 7, 2 * MESH_CELLS, 4 * MESH_CELLS};
  for (size_t i = 0; i < sizeof(meshes) / sizeof(meshes[0]); i++) {
    char label[32];
    snprintf(label, sizeof(label), "mesh %u", meshes[i]);
    sif_catalogue_t* cat = exodus_with_mesh(x, y, z, meshes[i]);
    check_same_catalogue(label, cat, ref);
    sif_catalogue_free(cat);
  }

  sif_omp_config_t one = {.n_threads = 1};
  sif_config_t serial = *cfg;
  serial.omp_config = &one;
  sif_system_finalise();
  CHECK(sif_system_init(&serial) == SIF_OK, "re-init with one thread failed");
  sif_catalogue_t* cat = exodus_with_mesh(x, y, z, MESH_CELLS);
  check_same_catalogue("1 thread", cat, ref);
  sif_catalogue_free(cat);
  sif_system_finalise();
  CHECK(sif_system_init(cfg) == SIF_OK, "re-init with defaults failed");

  sif_catalogue_free(ref);
  free(x);
  free(y);
  free(z);
  printf("  ok\n");
}

/* --- checkpoints and prior catalogues --- */

/* The test's own grid and mesh, built once: a run hands the grid back as it
 * came, so every run below can share them. */
typedef struct {
  sif_grid_t* grid;
  sif_chain_mesh_t* mesh;
  sif_field_t* field;
} setup_t;

/*
 * The grid as the tracers make it. A finder hands its grid back through an
 * inverse transform, which restores it to float precision but not to the
 * bit; centres placed between the nodes follow the field's last bits, so
 * runs compared bit for bit each start from a grid built afresh -- as a
 * resumed run in a new process does.
 */
static void regrid(const setup_t* s) {
  CHECK(sif_grid_assign_cic(s->grid, s->field) == SIF_OK &&
          sif_grid_to_density_contrast(s->grid) == SIF_OK,
    "rebuilding the grid failed");
}

static sif_catalogue_t* exodus_x(const setup_t* s, const sif_real* r,
  uint32_t n, sif_real threshold, sif_option opt, const char* checkpoint,
  const sif_catalogue_t* prior) {

  regrid(s);
  const sif_finder_exodus_extras_t extras = {
    .checkpoint = checkpoint, .prior = prior};
  return sif_finder_exodus_raw(
    s->grid, s->mesh, r, n, threshold, 0.0f, opt, &extras);
}

static int file_exists(const char* path) { return access(path, F_OK) == 0; }

/* Checkpoints a run named for itself, in the working directory. */
static int auto_checkpoints(char* first, size_t size) {
  int n = 0;
  DIR* dir = opendir(".");
  if (!dir)
    return -1;
  struct dirent* e;
  while ((e = readdir(dir)) != NULL) {
    const size_t len = strlen(e->d_name);
    if (strncmp(e->d_name, "exodus-", 7) == 0 && len > 5 &&
        strcmp(e->d_name + len - 5, ".ckpt") == 0) {
      if (n++ == 0 && first)
        snprintf(first, size, "%s", e->d_name);
    }
  }
  closedir(dir);
  return n;
}

/*
 * A run stopped after any rung and resumed from its checkpoint returns the
 * uninterrupted catalogue, bit for bit; a checkpoint of another run is
 * refused and left alone; a run handed the voids of the larger rungs and
 * the ladder below them returns the single run's catalogue too.
 */
static void run_checkpoints(void) {
  printf("checkpoints and prior catalogues\n");

  sif_real* x = malloc(N_P * sizeof(sif_real));
  sif_real* y = malloc(N_P * sizeof(sif_real));
  sif_real* z = malloc(N_P * sizeof(sif_real));
  make_field(x, y, z);

  sif_field_t* f = sif_field_alloc(N_P);
  CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
    "sif_field_assign_positions failed");
  setup_t s = {sif_grid_alloc(N_GRID, BOX), NULL, f};
  s.mesh = sif_chain_mesh_alloc(MESH_CELLS, BOX, f, SIF_MESH_DROP_INDICES);
  free(x);
  free(y);
  free(z);

  const sif_option none = SIF_FINDER_NO_CHECKPOINT;
  const char* path = "test_finders.ckpt";
  unlink(path);

  sif_catalogue_t* ref = exodus_x(&s, radii, n_radii, -0.7f, none, NULL, NULL);
  CHECK(ref && ref->n_voids > 0, "reference run found nothing");

  const int auto_before = auto_checkpoints(NULL, 0);

  /* A plain run checkpoints under a name of its own, and clears it up. */
  regrid(&s);
  sif_catalogue_t* cat =
    sif_finder_exodus_raw(s.grid, s.mesh, radii, n_radii, -0.7f, 0.0f, 0, NULL);
  check_same_catalogue("plain run", cat, ref);
  sif_catalogue_free(cat);
  CHECK(auto_checkpoints(NULL, 0) == auto_before,
    "a run that finished left its checkpoint behind");

  /* Stopped after the first rung, part-way, and after the last. */
  const uint32_t cuts[] = {1, 3, n_radii};
  for (size_t c = 0; c < sizeof(cuts) / sizeof(cuts[0]); c++) {
    const uint32_t k = cuts[c];
    char label[48];
    snprintf(label, sizeof(label), "resumed after rung %u", k);

    sif__exodus_halt_after_set(k);
    sif_error_clear();
    cat = exodus_x(&s, radii, n_radii, -0.7f, 0, path, NULL);
    sif__exodus_halt_after_set(0);
    CHECK(!cat, "%s: the halted run returned a catalogue", label);
    sif_catalogue_free(cat);
    CHECK(file_exists(path), "%s: no checkpoint kept", label);

    /* What it holds is what the first k rungs find on their own. */
    sif_finder_exodus_checkpoint_t h;
    sif_catalogue_t* saved = sif_finder_exodus_checkpoint_read(path, &h);
    sif_catalogue_t* head = exodus_x(&s, radii, k, -0.7f, none, NULL, NULL);
    CHECK(saved && h.next_rung == k && h.n_radii == n_radii,
      "%s: header says %u of %u rungs", label, h.next_rung, h.n_radii);
    check_same_catalogue(label, saved, head);
    sif_catalogue_free(saved);
    sif_catalogue_free(head);

    cat = exodus_x(&s, radii, n_radii, -0.7f, 0, path, NULL);
    check_same_catalogue(label, cat, ref);
    sif_catalogue_free(cat);
    CHECK(!file_exists(path), "%s: checkpoint left after finishing", label);
  }

  /* Another run's checkpoint: refused, named, and not touched. */
  sif__exodus_halt_after_set(2);
  cat = exodus_x(&s, radii, n_radii, -0.7f, 0, path, NULL);
  sif__exodus_halt_after_set(0);
  sif_catalogue_free(cat);

  sif_error_clear();
  cat = exodus_x(&s, radii, n_radii, -0.6f, 0, path, NULL);
  CHECK(!cat && error_has("not this run: threshold"),
    "another threshold was not refused (%s)", sif_error_message());
  sif_catalogue_free(cat);

  sif_error_clear();
  cat = exodus_x(&s, radii, n_radii - 1, -0.7f, 0, path, NULL);
  CHECK(!cat && error_has("not this run: ladder"),
    "another ladder was not refused (%s)", sif_error_message());
  sif_catalogue_free(cat);

  sif_error_clear();
  cat =
    exodus_x(&s, radii, n_radii, -0.7f, SIF_FINDER_SEEDS_MINIMA, path, NULL);
  CHECK(!cat && error_has("not this run: centres every cell, on its node"),
    "minima centres were not refused (%s)", sif_error_message());
  sif_catalogue_free(cat);

  sif_error_clear();
  cat =
    exodus_x(&s, radii, n_radii, -0.7f, SIF_FINDER_REFINE_NEWTON, path, NULL);
  CHECK(!cat && error_has("this run's: every cell, minima newton"),
    "refined cells were not refused (%s)", sif_error_message());
  sif_catalogue_free(cat);

  sif_error_clear();
  cat =
    exodus_x(&s, radii, n_radii, -0.7f, SIF_FINDER_ALIASING_WINDOW, path, NULL);
  CHECK(!cat && error_has("not this run: window deconvolved"),
    "the aliasing-aware window was not refused (%s)", sif_error_message());
  sif_catalogue_free(cat);

  /* The same tracers on a TSC grid: another field, so another run. */
  sif_error_clear();
  CHECK(sif_grid_assign(s.grid, s.field, SIF_ASSIGNMENT_TSC, 0) == SIF_OK &&
          sif_grid_to_density_contrast(s.grid) == SIF_OK,
    "TSC grid failed");
  {
    const sif_finder_exodus_extras_t extras = {.checkpoint = path};
    cat = sif_finder_exodus_raw(
      s.grid, s.mesh, radii, n_radii, -0.7f, 0.0f, 0, &extras);
  }
  CHECK(!cat && error_has("not this run: grid assigned with CIC (this run's: TSC)"),
    "a TSC grid was not refused (%s)", sif_error_message());
  sif_catalogue_free(cat);
  CHECK(file_exists(path), "a refused resume removed the checkpoint");

  /* One byte changed anywhere fails the checksum. */
  FILE* fp = fopen(path, "r+b");
  CHECK(fp != NULL, "cannot reopen the checkpoint");
  if (fp) {
    fseek(fp, -3, SEEK_END);
    const int byte = fgetc(fp);
    fseek(fp, -3, SEEK_END);
    fputc(byte ^ 0x10, fp);
    fclose(fp);
  }
  sif_error_clear();
  cat = exodus_x(&s, radii, n_radii, -0.7f, 0, path, NULL);
  CHECK(!cat && error_has("corrupt"), "a damaged checkpoint was resumed (%s)",
    sif_error_message());
  sif_catalogue_free(cat);
  unlink(path);

  /* A run stopped without a name for its checkpoint keeps the one it made. */
  sif__exodus_halt_after_set(2);
  cat = exodus_x(&s, radii, n_radii, -0.7f, 0, NULL, NULL);
  sif__exodus_halt_after_set(0);
  sif_catalogue_free(cat);
  char kept[256] = "";
  CHECK(auto_checkpoints(kept, sizeof(kept)) == auto_before + 1,
    "a halted run kept no checkpoint of its own");
  if (kept[0]) {
    cat = exodus_x(&s, radii, n_radii, -0.7f, 0, kept, NULL);
    check_same_catalogue("resumed from its own name", cat, ref);
    sif_catalogue_free(cat);
    unlink(kept);
  }

  sif_error_clear();
  cat = exodus_x(&s, radii, n_radii, -0.7f, none, path, NULL);
  CHECK(!cat && error_has("SIF_FINDER_NO_CHECKPOINT"),
    "a checkpoint path with checkpoints off was not refused");
  sif_catalogue_free(cat);

  /* The larger rungs' voids, extended with the rest of the ladder. The test
   * ladder steps by at most 1.3, under the default search factor. */
  const uint32_t split = 3;
  sif_catalogue_t* prior = exodus_x(&s, radii, split, -0.7f, none, NULL, NULL);
  cat = exodus_x(&s, radii + split, n_radii - split, -0.7f, none, NULL, prior);
  check_same_catalogue("extended", cat, ref);
  sif_catalogue_free(cat);

  /* Extended, stopped, and resumed: the prior has to be the same one. */
  sif__exodus_halt_after_set(1);
  cat = exodus_x(&s, radii + split, n_radii - split, -0.7f, 0, path, prior);
  sif__exodus_halt_after_set(0);
  sif_catalogue_free(cat);

  sif_error_clear();
  cat = exodus_x(&s, radii + split, n_radii - split, -0.7f, 0, path, NULL);
  CHECK(!cat && error_has("prior voids"),
    "a resume without its prior was not refused (%s)", sif_error_message());
  sif_catalogue_free(cat);

  cat = exodus_x(&s, radii + split, n_radii - split, -0.7f, 0, path, prior);
  check_same_catalogue("extended and resumed", cat, ref);
  sif_catalogue_free(cat);
  CHECK(!file_exists(path), "extended run left its checkpoint");
  sif_catalogue_free(prior);

  /* Any catalogue will do as a prior; it comes back first and as given, and
   * nothing found overlaps it. */
  prior = sif_catalogue_alloc(1);
  CHECK(sif_catalogue_append(prior, 100.0f, 100.0f, 100.0f, 35.0f) == SIF_OK,
    "append failed");
  cat = exodus_x(&s, radii, n_radii, -0.7f, none, NULL, prior);
  CHECK(
    cat && cat->n_voids >= 1 && cat->cx[0] == 100.0f && cat->radii[0] == 35.0f,
    "prior void not returned first");
  for (uint64_t i = 1; cat && i < cat->n_voids; i++) {
    const double dx = cat->cx[i] - 100.0, dy = cat->cy[i] - 100.0,
                 dz = cat->cz[i] - 100.0;
    CHECK(sqrt(dx * dx + dy * dy + dz * dz) >= 35.0 + cat->radii[i] - 1e-3,
      "void %llu overlaps the prior one", (unsigned long long)i);
  }
  sif_catalogue_free(cat);
  sif_catalogue_free(prior);

  /* Under displacement prior voids can leave the catalogue, until it holds
   * fewer voids than the prior did. Six small ones 29 from the first hole's
   * centre are clear of its candidate at the 25 rung and not of the void it
   * grows into, about 29, which takes them all out. A run stopped after that
   * resumes. */
  prior = sif_catalogue_alloc(6);
  for (int i = 0; i < 6; i++) {
    sif_real c[3] = {50.0f, 50.0f, 50.0f};
    c[i / 2] += (i % 2) ? 29.0f : -29.0f;
    CHECK(sif_catalogue_append(prior, c[0], c[1], c[2], 3.0f) == SIF_OK,
      "append failed");
  }
  sif_catalogue_t* whole =
    exodus_x(&s, radii, n_radii, -0.7f, none | MINIMA_OPTIONS, NULL, prior);
  CHECK(whole && whole->n_voids < prior->n_voids,
    "displaced priors: %llu voids from %llu priors",
    whole ? (unsigned long long)whole->n_voids : 0ULL,
    (unsigned long long)prior->n_voids);

  sif__exodus_halt_after_set(n_radii - 1);
  cat = exodus_x(&s, radii, n_radii, -0.7f, MINIMA_OPTIONS, path, prior);
  sif__exodus_halt_after_set(0);
  sif_catalogue_free(cat);

  sif_finder_exodus_checkpoint_t head;
  sif_error_clear();
  cat = sif_finder_exodus_checkpoint_read(path, &head);
  CHECK(cat && head.n_prior == 6 && head.n_voids < head.n_prior,
    "displaced priors: checkpoint not read (%s)", sif_error_message());
  sif_catalogue_free(cat);

  sif_error_clear();
  cat = exodus_x(&s, radii, n_radii, -0.7f, MINIMA_OPTIONS, path, prior);
  CHECK(cat != NULL, "displaced priors: not resumed (%s)", sif_error_message());
  if (cat)
    check_same_catalogue("displaced priors, resumed", cat, whole);
  sif_catalogue_free(cat);
  sif_catalogue_free(whole);
  unlink(path);
  sif_catalogue_free(prior);

  /* Priors the finder cannot place. */
  prior = sif_catalogue_alloc(1);
  CHECK(sif_catalogue_append(prior, 100.0f, 100.0f, 100.0f, 35.0f) == SIF_OK,
    "append failed");
  prior->radii[0] = 0.0f;
  sif_error_clear();
  cat = exodus_x(&s, radii, n_radii, -0.7f, none, NULL, prior);
  CHECK(!cat && error_has("prior: void 0: radius"),
    "a zero prior radius was not refused (%s)", sif_error_message());
  sif_catalogue_free(cat);

  prior->radii[0] = 10.0f;
  prior->cx[0] = BOX + 1.0f;
  sif_error_clear();
  cat = exodus_x(&s, radii, n_radii, -0.7f, none, NULL, prior);
  CHECK(!cat && error_has("outside the box"),
    "a prior outside the box was not refused (%s)", sif_error_message());
  sif_catalogue_free(cat);
  sif_catalogue_free(prior);

  sif_catalogue_free(ref);
  sif_chain_mesh_free(s.mesh);
  sif_grid_free(s.grid);
  sif_field_free(s.field);
  printf("  ok\n");
}

/* --- centres between the nodes --- */

/* Periodic displacement a - b on a box of side L, into [-L/2, L/2). */
static double wrap_delta(double a, double b, double L) {
  double d = fmod(a - b, L);
  if (d < -0.5 * L)
    d += L;
  if (d >= 0.5 * L)
    d -= L;
  return d;
}

/*
 * The scan on fields whose minimum is known: a well, anisotropic and turned
 * off the axes, centred between the nodes -- and across the box face, where
 * the stencil and the centre both wrap. A flat field has one minimum, by the
 * tie rule, and no curvature to place it by.
 */
static void run_minimum_scan(void) {
  printf("minimum scan\n");

  const uint32_t n = 32;
  const double L = 32.0; /* cells of one */
  sif_grid_t* g = sif_grid_alloc(n, (sif_real)L);
  sif_bitmask_t* mask = sif_bitmask_alloc(g->total_cells);
  sif_bitmask_t* below = sif_bitmask_alloc(g->total_cells);
  sif_candidate_buffer_t cands = {0};
  sif_offset_buffer_t offs = {0};
  sif_refine_stats_t st;
  sif_real* well = malloc(g->total_cells * sizeof(sif_real));

  /* Q = R diag(1/9, 1/16, 1/25) R^T, R a turn about z then about x. */
  const double a = 0.6, b = 0.9, ca = cos(a), sa = sin(a), cb = cos(b),
               sb = sin(b);
  const double R[3][3] = {
    {ca, -sa, 0.0}, {sa * cb, ca * cb, -sb}, {sa * sb, ca * sb, cb}};
  const double inv_s2[3] = {1.0 / 9.0, 1.0 / 16.0, 1.0 / 25.0};
  double Q[3][3];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      Q[i][j] = 0.0;
      for (int k = 0; k < 3; k++)
        Q[i][j] += R[i][k] * inv_s2[k] * R[j][k];
    }

  const double centres[][3] = {
    {10.3, 20.7, 5.5}, {0.2, 31.9, 15.0}, {16.49, 16.51, 16.0}};
  for (int c = 0; c < 3; c++) {
    for (uint32_t i = 0; i < n; i++)
      for (uint32_t j = 0; j < n; j++)
        for (uint32_t k = 0; k < n; k++) {
          const double d[3] = {wrap_delta(i, centres[c][0], L),
            wrap_delta(j, centres[c][1], L), wrap_delta(k, centres[c][2], L)};
          double q = 0.0;
          for (int u = 0; u < 3; u++)
            for (int v = 0; v < 3; v++)
              q += d[u] * Q[u][v] * d[v];
          g->values[((uint64_t)i * n + j) * n + k] =
            (sif_real)(-0.95 * exp(-0.5 * q));
        }

    /* The scan smooths the grid in place; the minima-only runs below start
     * from the well again. */
    memcpy(well, g->values, g->total_cells * sizeof(sif_real));

    CHECK(sif__finder_scan_refined("finder.exodus", g, mask, below, -0.5f, 0, 1,
            0, &cands, &offs, &st) == SIF_OK,
      "well %d: scan failed", c);
    CHECK(cands.count > 1 && st.n_minima == 1 && st.n_fallback == 0,
      "well %d: %llu candidates, %llu minima, %llu left on their node", c,
      (unsigned long long)cands.count, (unsigned long long)st.n_minima,
      (unsigned long long)st.n_fallback);

    /* The deepest candidate is the minimum, and the only one refined. */
    uint64_t n_refined = 0;
    for (uint64_t k = 0; k < cands.count; k++)
      n_refined += cands.items[k].refined != 0;
    CHECK(n_refined == 1 && cands.items[0].refined != 0,
      "well %d: %llu candidates refined, the deepest %s", c,
      (unsigned long long)n_refined,
      cands.items[0].refined ? "among them" : "not");
    if (cands.count == 0 || cands.items[0].refined == 0)
      continue;

    const sif_offset_t* m = &offs.items[cands.items[0].refined - 1];
    const uint64_t f = cands.items[0].flat_idx;
    const double got[3] = {(double)(f / ((uint64_t)n * n)) + m->dx,
      (double)((f / n) % n) + m->dy, (double)(f % n) + m->dz};
    double err = 0.0;
    for (int u = 0; u < 3; u++)
      err = fmax(err, fabs(wrap_delta(got[u], centres[c][u], L)));
    CHECK(err < 0.05,
      "well %d: centre (%.3f, %.3f, %.3f), expected (%.3f, %.3f, %.3f)", c,
      got[0], got[1], got[2], centres[c][0], centres[c][1], centres[c][2]);
    CHECK(fabs(m->dx) <= 0.5f && fabs(m->dy) <= 0.5f && fabs(m->dz) <= 0.5f,
      "well %d: offset (%g, %g, %g) is off its own node", c, (double)m->dx,
      (double)m->dy, (double)m->dz);

    /* Minima only: the minimum alone, refined to the same centre -- or, not
     * refined, on the node it was found at. */
    const sif_offset_t first = *m;
    memcpy(g->values, well, g->total_cells * sizeof(sif_real));
    CHECK(sif__finder_scan_refined("finder.exodus", g, mask, below, -0.5f, 0, 1,
            1, &cands, &offs, &st) == SIF_OK &&
            cands.count == 1 && cands.items[0].flat_idx == f &&
            cands.items[0].refined != 0 &&
            offs.items[cands.items[0].refined - 1].dx == first.dx,
      "well %d, minima only: %llu candidates", c,
      (unsigned long long)cands.count);
    memcpy(g->values, well, g->total_cells * sizeof(sif_real));
    CHECK(sif__finder_scan_refined("finder.exodus", g, mask, below, -0.5f, 0, 0,
            1, &cands, &offs, &st) == SIF_OK &&
            cands.count == 1 && cands.items[0].refined == 0 && offs.count == 0,
      "well %d, minima only on the nodes: %llu candidates, %llu offsets", c,
      (unsigned long long)cands.count, (unsigned long long)offs.count);
  }
  free(well);

  for (uint64_t i = 0; i < g->total_cells; i++)
    g->values[i] = -0.9f;
  CHECK(sif__finder_scan_refined("finder.exodus", g, mask, below, -0.5f, 0, 1,
          0, &cands, &offs, &st) == SIF_OK &&
          cands.count == g->total_cells && st.n_minima == 1 &&
          st.n_fallback == 1,
    "flat field: %llu candidates, %llu minima, %llu left on their node",
    (unsigned long long)cands.count, (unsigned long long)st.n_minima,
    (unsigned long long)st.n_fallback);
  for (uint64_t k = 0; k < cands.count; k++)
    CHECK(cands.items[k].refined == 0, "flat field: candidate %llu refined",
      (unsigned long long)k);

  sif__candidate_buffer_free(&cands);
  sif__offset_buffer_free(&offs);
  sif_bitmask_free(below);
  sif_bitmask_free(mask);
  sif_grid_free(g);
  printf("  ok\n");
}

/* The grid the shift test runs on: twice the usual resolution, so the
 * smallest rung spans three cells -- inside the two or more a radius is meant
 * to have, where the usual grid's 1.6 is not. */
#define SHIFT_GRID (2 * N_GRID)
#define SHIFT_CELL (BOX / (sif_real)SHIFT_GRID)

/* Whether void i sits off the grid. A centre left on its node is exactly
 * i * SHIFT_CELL, so any fraction of a cell in it was put there by the
 * refinement. */
static int off_the_nodes(const sif_catalogue_t* c, uint64_t i) {
  const double p[3] = {
    c->cx[i] / SHIFT_CELL, c->cy[i] / SHIFT_CELL, c->cz[i] / SHIFT_CELL};
  for (int a = 0; a < 3; a++)
    if (fabs(p[a] - nearbyint(p[a])) > 1e-4)
      return 1;
  return 0;
}

/* The median of how far each void of `a` -- each one off the nodes, if
 * `refined_only` -- moved by `shift`, is from the nearest void of `b`, over
 * those within 1.5 cells of one. */
static double shift_residual(const sif_catalogue_t* a, const sif_catalogue_t* b,
  const double shift[3], int refined_only, uint64_t* n_matched) {

  double* r = malloc(a->n_voids * sizeof(double));
  uint64_t m = 0;
  for (uint64_t i = 0; r && i < a->n_voids; i++) {
    if (refined_only && !off_the_nodes(a, i))
      continue;
    double best = 1e300;
    for (uint64_t j = 0; j < b->n_voids; j++) {
      const double dx = wrap_delta(b->cx[j], a->cx[i] + shift[0], BOX);
      const double dy = wrap_delta(b->cy[j], a->cy[i] + shift[1], BOX);
      const double dz = wrap_delta(b->cz[j], a->cz[i] + shift[2], BOX);
      best = fmin(best, sqrt(dx * dx + dy * dy + dz * dz));
    }
    if (best < 1.5 * SHIFT_CELL)
      r[m++] = best / SHIFT_CELL;
  }
  qsort(r, m, sizeof(double), cmp_double);
  const double med = m ? r[m / 2] : 1e300;
  free(r);
  *n_matched = m;
  return med;
}

/*
 * Moving every tracer by a fraction of a cell should move every centre by the
 * same. A centre on a node can only move by whole cells, so it misses the
 * shift by at least the distance to the nearest node of the shifted lattice;
 * minima refined by a Newton step are placed between the nodes and should
 * miss by less. On a Poisson field full of marginal voids.
 */
static void run_grid_shift(void) {
  printf("grid shift\n");

  /* A quarter of the usual tracers, so a Poisson field reaches the threshold
   * often enough to give a few dozen voids to compare. */
  const uint64_t np = N_P / 4;
  const double shift_cells[3] = {0.37, 0.61, 0.13};
  const double shift[3] = {shift_cells[0] * SHIFT_CELL,
    shift_cells[1] * SHIFT_CELL, shift_cells[2] * SHIFT_CELL};

  sif_real* x = malloc(2 * 3 * np * sizeof(sif_real));
  rng_state = 0x9E3779B97F4A7C15ULL;
  for (uint64_t i = 0; i < 3 * np; i++)
    x[i] = (sif_real)(next_uniform() * BOX);
  for (uint64_t i = 0; i < np; i++)
    for (int a = 0; a < 3; a++) {
      double v = (double)x[a * np + i] + shift[a];
      if (v >= BOX)
        v -= BOX;
      x[3 * np + a * np + i] = (sif_real)v;
    }

  /* What a centre on a node misses the shift by, at the least. */
  double floor2 = 0.0;
  for (int a = 0; a < 3; a++) {
    const double f = shift_cells[a] - round(shift_cells[a]);
    floor2 += f * f;
  }
  const double node_floor = sqrt(floor2);

  const struct {
    const char* name;
    sif_option opt;
  } modes[] = {{"cells", SIF_FINDER_SEEDS_CELLS},
    {"minima", MINIMA_OPTIONS},
    {"newton", MINIMA_OPTIONS | SIF_FINDER_REFINE_NEWTON}};
  enum { N_MODES = sizeof modes / sizeof modes[0] };
  sif_catalogue_t* cat[2][N_MODES] = {{NULL}};
  for (int moved = 0; moved < 2; moved++) {
    const sif_real* p = x + 3 * np * moved;
    sif_field_t* f = sif_field_alloc(np);
    CHECK(sif_field_assign_positions(f, p, p + np, p + 2 * np) == SIF_OK,
      "positions failed");
    sif_grid_t* g = sif_grid_alloc(SHIFT_GRID, BOX);
    sif_chain_mesh_t* mesh =
      sif_chain_mesh_alloc(MESH_CELLS, BOX, f, SIF_MESH_DROP_INDICES);
    for (int k = 0; k < N_MODES; k++) {
      CHECK(sif_grid_assign_cic(g, f) == SIF_OK &&
              sif_grid_to_density_contrast(g) == SIF_OK,
        "grid failed");
      cat[moved][k] = sif_finder_exodus_raw(g, mesh, radii, n_radii, -0.7f,
        0.0f, SIF_FINDER_NO_CHECKPOINT | modes[k].opt, NULL);
      CHECK(cat[moved][k] && cat[moved][k]->n_voids >= 20,
        "%s centres%s: %llu voids, too few to measure by", modes[k].name,
        moved ? ", moved" : "",
        (unsigned long long)(cat[moved][k] ? cat[moved][k]->n_voids : 0));
    }
    sif_chain_mesh_free(mesh);
    sif_grid_free(g);
    sif_field_free(f);
  }

  /* The median miss of every matched void, and of those off the nodes. */
  double miss[N_MODES], off[N_MODES];
  uint64_t n_all[N_MODES], n_off[N_MODES];
  for (int k = 0; k < N_MODES; k++) {
    miss[k] = off[k] = 1e300;
    n_all[k] = n_off[k] = 0;
    if (!cat[0][k] || !cat[1][k])
      continue;
    miss[k] = shift_residual(cat[0][k], cat[1][k], shift, 0, &n_all[k]);
    off[k] = shift_residual(cat[0][k], cat[1][k], shift, 1, &n_off[k]);
    printf("  %-7s %3llu voids, median miss %.3f cells (%llu matched, "
           "%llu off the nodes)\n",
      modes[k].name, (unsigned long long)cat[0][k]->n_voids, miss[k],
      (unsigned long long)n_all[k], (unsigned long long)n_off[k]);
  }
  printf("  on the nodes, at least %.3f cells\n", node_floor);

  /* On the nodes: none placed off them, none closer than the lattice
   * allows. */
  for (int k = 0; k < 2; k++)
    CHECK(n_all[k] >= 20 && n_off[k] == 0 && miss[k] >= node_floor - 1e-6,
      "%s: %llu of %llu matched off the nodes, median miss %.3f cells "
      "(at least %.3f on them)",
      modes[k].name, (unsigned long long)n_off[k],
      (unsigned long long)n_all[k], miss[k], node_floor);

  /* Newton: nearly every matched minimum placed between the nodes, and the
   * shift followed well inside what the nodes allow. */
  CHECK(n_all[2] >= 20 && n_off[2] >= 0.9 * (double)n_all[2] &&
          miss[2] < 0.8 * node_floor,
    "newton: %llu of %llu matched off the nodes, median miss %.3f cells "
    "(nodes: at least %.3f)",
    (unsigned long long)n_off[2], (unsigned long long)n_all[2], miss[2],
    node_floor);

  for (int a = 0; a < 2; a++)
    for (int b = 0; b < N_MODES; b++)
      sif_catalogue_free(cat[a][b]);
  free(x);
  printf("  ok\n");
}

/*
 * The exact overlap test reaches every void it can collide with -- including
 * when the candidate is larger than every void accepted so far, as a rescaled
 * radius often is. A void of 10 centred 55 inside a candidate of 60 collides
 * at any overlap fraction; the search used to stop at 10 + 60 * (1 - f).
 */
static void run_overlap_reach(void) {
  printf("overlap reach\n");

  const sif_real L = 1000.0f;
  sif_catalogue_t* cat = sif_catalogue_alloc(1);
  sif_cell_linked_list_t* cll =
    sif_cell_linked_list_alloc(32, L, 1, SIF_PBC_PERIODIC);
  CHECK(cat && cll && sif_catalogue_append(cat, 500, 500, 500, 10) == SIF_OK &&
          sif_cell_linked_list_insert(cll, 0, 500, 500, 500) == SIF_OK,
    "setup failed");

  const sif_real fractions[] = {0.0f, 0.5f, 1.0f};
  for (int k = 0; cat && cll && k < 3; k++) {
    const sif_real f = fractions[k];
    const sif_real collide = 60.0f + 10.0f - f * 10.0f;
    for (sif_real sep = 5.0f; sep < 80.0f; sep += 2.5f) {
      const int hit = sif__overlap_exact(
        cat, 500 + sep, 500, 500, 60, 10, L, cll, 0, f, 1.0f);
      CHECK(hit == (sep < collide),
        "f = %.1f: a void of 60 at %.1f from one of 10 %s (collides below "
        "%.1f)",
        (double)f, (double)sep, hit ? "collided" : "did not collide",
        (double)collide);

      /* Scaled radii: the same test, at half the separation. */
      const int half = sif__overlap_exact(
        cat, 500 + 0.5f * sep, 500, 500, 60, 10, L, cll, 0, f, 0.5f);
      CHECK(half == hit,
        "f = %.1f: scaled by 0.5, %.2f apart %s (collides below %.2f)",
        (double)f, 0.5 * (double)sep, half ? "collided" : "did not collide",
        0.5 * (double)collide);
    }
  }

  sif_cell_linked_list_free(cll);
  sif_catalogue_free(cat);
  printf("  ok\n");
}

/* --- refusals --- */

/*
 * Bad arguments are refused up front with the argument named, and a run that
 * fails partway returns NULL -- not the voids found so far -- with the grid
 * handed back as it came.
 */
static void run_refusals(void) {
  printf("refusals\n");

  sif_real* x = malloc(N_P * sizeof(sif_real));
  sif_real* y = malloc(N_P * sizeof(sif_real));
  sif_real* z = malloc(N_P * sizeof(sif_real));
  make_field(x, y, z);
  sif_field_t* f = sif_field_alloc(N_P);
  CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
    "sif_field_assign_positions failed");
  sif_grid_t* g = sif_grid_alloc(N_GRID, BOX);
  CHECK(sif_grid_assign_cic(g, f) == SIF_OK, "CIC assignment failed");
  CHECK(sif_grid_to_density_contrast(g) == SIF_OK, "density contrast failed");
  sif_chain_mesh_t* mesh = sif_chain_mesh_alloc(MESH_CELLS, BOX, f, 0);
  CHECK(mesh != NULL, "chain mesh construction failed");

  const sif_real bad_radii[] = {20.0f, -3.0f};
  const struct {
    const sif_real* radii;
    uint32_t n;
    sif_real threshold, overlap;
    const char* reason;
  } cases[] = {
    {radii, 0, -0.7f, 0.0f, "radii: none given"},
    {bad_radii, 2, -0.7f, 0.0f, "radii[1] = -3: not a positive radius"},
    {radii, n_radii, 0.5f, 0.0f, "threshold 0.5: not a density contrast"},
    {radii, n_radii, -1.0f, 0.0f, "threshold -1: not a density contrast"},
    {radii, n_radii, -0.7f, 1.5f, "overlap_fraction 1.5: not in [0, 1]"},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    sif_error_clear();
    sif_catalogue_t* cat = sif_finder_exodus_raw(g, mesh, cases[i].radii,
      cases[i].n, cases[i].threshold, cases[i].overlap, 0, NULL);
    CHECK(!cat && error_has(cases[i].reason) &&
            sif_error_status() == SIF_ERR_INVALID,
      "exodus case %zu: '%s', status %d", i, sif_error_message(),
      sif_error_status());
    sif_catalogue_free(cat);

    sif_error_clear();
    cat = sif_finder_spherical(
      g, cases[i].radii, cases[i].n, cases[i].threshold, cases[i].overlap, 0);
    CHECK(!cat && error_has(cases[i].reason) &&
            sif_error_status() == SIF_ERR_INVALID,
      "spherical case %zu: '%s', status %d", i, sif_error_message(),
      sif_error_status());
    sif_catalogue_free(cat);
  }

  /* Variants: no third one. */
  sif_error_clear();
  sif_catalogue_t* bad = sif_finder_exodus(
    g, mesh, radii, n_radii, -0.7f, SIF__EXODUS_N_VARIANTS, NULL);
  CHECK(!bad && error_has("variant: 2 (expected 0 to 1)") &&
          sif_error_status() == SIF_ERR_INVALID,
    "an unknown variant: '%s'", sif_error_message());
  sif_catalogue_free(bad);

  /* A search sphere wider than the mesh: the first rung smooths the grid, then
   * fails building its template. */
  sif_real* before = malloc((size_t)g->total_cells * sizeof(sif_real));
  memcpy(before, g->values, (size_t)g->total_cells * sizeof(sif_real));
  const sif_real too_wide[] = {150.0f};
  sif_error_clear();
  sif_catalogue_t* cat =
    sif_finder_exodus_raw(g, mesh, too_wide, 1, -0.7f, 0, 0, NULL);
  CHECK(!cat, "a failed run should return NULL, not a partial catalogue");
  CHECK(error_has("wider than the mesh") && sif_error_status() == SIF_ERR_RANGE,
    "failed run: '%s', status %d", sif_error_message(), sif_error_status());
  sif_catalogue_free(cat);

  sif_real worst = 0.0f;
  for (uint64_t i = 0; g->values && i < g->total_cells; i++)
    worst = SIF_REAL_MAX(worst, SIF_REAL_ABS(g->values[i] - before[i]));
  CHECK(g->values && worst < 1e-3f,
    "a failed run should restore the grid (worst drift %g)", (double)worst);
  free(before);

  sif_chain_mesh_free(mesh);
  sif_grid_free(g);
  sif_field_free(f);
  free(x);
  free(y);
  free(z);
  printf("  ok\n");
}

/* FFT-friendly sizes: the next even 2^a 3^b 5^c 7^d with at most one 11 or
 * 13, the size itself when it already is one. */
static void run_fft_cells(void) {
  printf("fft cells\n");

  const uint32_t cases[][2] = {{1, 2}, {2, 2}, {3, 4}, {33, 36}, {256, 256},
    {405, 416}, {415, 416}, {417, 420}, {421, 432}, {439, 440}, {449, 450},
    {1000, 1000}, {1001, 1008}, {2147, 2156}, {11 * 13 * 2, 288}};
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    const uint32_t got = sif_finder_fft_cells(cases[i][0]);
    CHECK(got == cases[i][1], "%u: %u cells, expected %u", cases[i][0], got,
      cases[i][1]);
  }

  sif_error_clear();
  CHECK(sif_finder_fft_cells(0) == 0 && error_has("n: 0"),
    "0: '%s', expected a refusal", sif_error_message());
  CHECK(sif_finder_fft_cells(UINT32_MAX) == 0, "UINT32_MAX: not refused");

  printf("  ok\n");
}

/*
 * Cell size to grid cells: rounded up, except where the size divides the box
 * and float rounding alone would push the count one over, then on to the
 * next FFT-friendly size.
 */
static void run_grid_cells(void) {
  printf("grid cells\n");

  const struct {
    uint64_t n;
    sif_real box, cell;
    sif_finder_units_t units;
    uint32_t want;
    sif_real volume;
  } cases[] = {
    {0, 200.0f, 6.25f, SIF_FINDER_UNITS_PHYSICAL, 32},
    /* 33.3, up to 34 = 2 x 17, and on to the FFT-friendly 36 */
    {0, 200.0f, 6.0f, SIF_FINDER_UNITS_PHYSICAL, 36},
    /* 1000 / 22 rounds down in float, and 1000 over it is 22.0000007 */
    {0, 1000.0f, 1000.0f / 22.0f, SIF_FINDER_UNITS_PHYSICAL, 22},
    {0, 200.0f, 500.0f, SIF_FINDER_UNITS_PHYSICAL, 2},
    {256ull * 256 * 256, 1000.0f, 1.0f, SIF_FINDER_UNITS_MPS, 256},
    {256ull * 256 * 256, 1000.0f, 0.5f, SIF_FINDER_UNITS_MPS, 512},
    {1000ull * 1000 * 1000, 2000.0f, 1.0f, SIF_FINDER_UNITS_MPS, 1000},
    {N_P, BOX, 1.0f, SIF_FINDER_UNITS_MPS, 40}, /* 60000^(1/3) = 39.1 */
    /* Tracers in an eighth of the box: half the separation, twice the
     * cells. */
    {256ull * 256 * 256, 1000.0f, 1.0f, SIF_FINDER_UNITS_MPS, 512, 1.25e8f},
    /* The volume is only read for mps. */
    {0, 200.0f, 6.25f, SIF_FINDER_UNITS_PHYSICAL, 32, -1.0f},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    const uint32_t got = sif_finder_grid_cells_from_size(
      cases[i].n, cases[i].box, cases[i].cell, cases[i].units, cases[i].volume);
    CHECK(got == cases[i].want, "case %zu: %u cells, expected %u", i, got,
      cases[i].want);
  }

  const struct {
    uint64_t n;
    sif_real box, cell;
    sif_finder_units_t units;
    const char* reason;
    sif_real volume;
  } bad[] = {
    {N_P, 0.0f, 1.0f, SIF_FINDER_UNITS_MPS, "box_length: 0"},
    {N_P, BOX, -1.0f, SIF_FINDER_UNITS_MPS, "cell_size: -1"},
    {N_P, BOX, (sif_real)NAN, SIF_FINDER_UNITS_MPS, "cell_size: nan"},
    {N_P, BOX, (sif_real)INFINITY, SIF_FINDER_UNITS_PHYSICAL, "cell_size: inf"},
    {0, BOX, 1.0f, SIF_FINDER_UNITS_MPS, "n_particles: 0"},
    {N_P, BOX, 1.0f, (sif_finder_units_t)7, "units: 7"},
    {N_P, BOX, 1e-8f, SIF_FINDER_UNITS_PHYSICAL, "cells per side"},
    {N_P, BOX, 1.0f, SIF_FINDER_UNITS_MPS, "volume: -1", -1.0f},
    {N_P, BOX, 1.0f, SIF_FINDER_UNITS_MPS, "volume: nan", (sif_real)NAN},
  };
  for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
    sif_error_clear();
    const uint32_t got = sif_finder_grid_cells_from_size(
      bad[i].n, bad[i].box, bad[i].cell, bad[i].units, bad[i].volume);
    CHECK(got == 0 && error_has(bad[i].reason), "refusal %zu: %u cells, '%s'",
      i, got, sif_error_message());
  }

  printf("  ok\n");
}

/*
 * The variants: each is sif_finder_exodus_raw() at its preset, bit for bit,
 * the presets are the agreed combinations, and the names go both ways.
 */
static void run_variants(void) {
  printf("variants\n");

  static const struct {
    sif_exodus_variant_t v;
    const char* name;
    sif_real overlap;
    sif_option opt;
  } want[] = {
    {SIF_EXODUS_EXCURSION_SET, "excursion-set", 0.0f, SIF_FINDER_SEEDS_CELLS},
    {SIF_EXODUS_LAGRANGIAN_EXCURSION_SET, "lagrangian-excursion-set", 0.0f,
      SIF_FINDER_SEEDS_CELLS | SIF_FINDER_LAGRANGIAN_OVERLAP},
  };
  const int n_want = (int)(sizeof(want) / sizeof(want[0]));

  for (int k = 0; k < n_want; k++) {
    sif_real overlap = -1.0f;
    sif_option opt = 99;
    sif_exodus_variant_t back = SIF__EXODUS_N_VARIANTS;
    CHECK(sif_finder_exodus_preset(want[k].v, &overlap, &opt) == SIF_OK &&
            overlap == want[k].overlap && opt == want[k].opt,
      "%s: preset overlap %g, options %u", want[k].name, (double)overlap,
      (unsigned)opt);
    const char* name = sif_finder_exodus_variant_name(want[k].v);
    CHECK(name && strcmp(name, want[k].name) == 0, "variant %d named %s",
      (int)want[k].v, name ? name : "(null)");
    CHECK(sif_finder_exodus_variant_from_name(want[k].name, &back) == SIF_OK &&
            back == want[k].v,
      "%s: read back as %d", want[k].name, (int)back);
  }
  sif_exodus_variant_t untouched = SIF_EXODUS_LAGRANGIAN_EXCURSION_SET;
  CHECK(sif_finder_exodus_variant_from_name("excursion-peak", &untouched) ==
            SIF_ERR_INVALID &&
          untouched == SIF_EXODUS_LAGRANGIAN_EXCURSION_SET,
    "an unknown name was taken");
  CHECK(sif_finder_exodus_variant_name(SIF__EXODUS_N_VARIANTS) == NULL,
    "a variant out of range has a name");

  sif_real* x = malloc(N_P * sizeof(sif_real));
  sif_real* y = malloc(N_P * sizeof(sif_real));
  sif_real* z = malloc(N_P * sizeof(sif_real));
  make_field(x, y, z);
  sif_field_t* f = sif_field_alloc(N_P);
  CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
    "sif_field_assign_positions failed");
  setup_t s = {sif_grid_alloc(N_GRID, BOX), NULL, f};
  s.mesh = sif_chain_mesh_alloc(MESH_CELLS, BOX, f, SIF_MESH_DROP_INDICES);
  free(x);
  free(y);
  free(z);

  const char* path = "test_finders_variant.ckpt";
  const sif_finder_exodus_extras_t extras = {.checkpoint = path};
  for (int k = 0; k < n_want; k++) {
    unlink(path);
    regrid(&s);
    sif_catalogue_t* raw = sif_finder_exodus_raw(s.grid, s.mesh, radii, n_radii,
      -0.7f, want[k].overlap, want[k].opt | SIF_FINDER_NO_CHECKPOINT, NULL);
    regrid(&s);
    sif_catalogue_t* cat = sif_finder_exodus(
      s.grid, s.mesh, radii, n_radii, -0.7f, want[k].v, &extras);
    CHECK(cat && cat->n_voids > 0, "%s: found nothing", want[k].name);
    check_same_catalogue(want[k].name, cat, raw);
    CHECK(!file_exists(path), "%s: left its checkpoint", want[k].name);
    sif_catalogue_free(raw);
    sif_catalogue_free(cat);
  }

  sif_catalogue_free(sif_finder_exodus_checkpoint_read(path, NULL));
  sif_chain_mesh_free(s.mesh);
  sif_grid_free(s.grid);
  sif_field_free(f);
}

/*
 * SIF_FINDER_REFINE_NEWTON places cells between the nodes and leaves the rules
 * of the cells alone: no two voids overlap, and where a void sits off its node
 * the cells' catalogue has none that do. Minima sit on their nodes unless it is
 * asked for.
 */
static int centre_on_node(const sif_catalogue_t* cat, uint64_t i, sif_real cell) {
  const sif_real c[3] = {cat->cx[i], cat->cy[i], cat->cz[i]};
  int on_node = 1;
  for (int a = 0; a < 3; a++)
    on_node &= SIF_REAL_FLOOR(c[a] / cell + 0.5f) * cell == c[a];
  return on_node;
}

static void run_refined_cells(void) {
  printf("refined cells\n");

  sif_real* x = malloc(N_P * sizeof(sif_real));
  sif_real* y = malloc(N_P * sizeof(sif_real));
  sif_real* z = malloc(N_P * sizeof(sif_real));
  make_field(x, y, z);
  sif_field_t* f = sif_field_alloc(N_P);
  CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
    "sif_field_assign_positions failed");
  setup_t s = {sif_grid_alloc(N_GRID, BOX), NULL, f};
  s.mesh = sif_chain_mesh_alloc(MESH_CELLS, BOX, f, SIF_MESH_DROP_INDICES);
  free(x);
  free(y);
  free(z);

  const sif_option none = SIF_FINDER_NO_CHECKPOINT;
  sif_catalogue_t* cat[2] = {
    exodus_x(&s, radii, n_radii, -0.7f, none, NULL, NULL),
    exodus_x(&s, radii, n_radii, -0.7f, none | SIF_FINDER_REFINE_NEWTON, NULL,
      NULL)};

  const sif_real cell = s.grid->cell_length;
  uint64_t off_node[2] = {0, 0};
  for (int k = 0; k < 2; k++) {
    CHECK(cat[k] && cat[k]->n_voids > 0, "run %d found nothing", k);
    for (uint64_t i = 0; cat[k] && i < cat[k]->n_voids; i++)
      off_node[k] += !centre_on_node(cat[k], i, cell);
  }
  CHECK(off_node[0] == 0, "%llu cells off their nodes",
    (unsigned long long)off_node[0]);
  CHECK(off_node[1] > 0, "no refined cell left its node");

  for (uint64_t i = 0; cat[1] && i < cat[1]->n_voids; i++)
    for (uint64_t j = 0; j < i; j++) {
      sif_real d2 = 0.0f;
      const sif_real d[3] = {cat[1]->cx[i] - cat[1]->cx[j],
        cat[1]->cy[i] - cat[1]->cy[j], cat[1]->cz[i] - cat[1]->cz[j]};
      for (int a = 0; a < 3; a++) {
        const sif_real da = SIF_REAL_ABS(d[a]);
        const sif_real w = da > 0.5f * BOX ? BOX - da : da;
        d2 += w * w;
      }
      const sif_real sum = cat[1]->radii[i] + cat[1]->radii[j];
      CHECK(d2 >= sum * sum, "voids %llu and %llu overlap",
        (unsigned long long)i, (unsigned long long)j);
    }

  sif_catalogue_t* minima =
    exodus_x(&s, radii, n_radii, -0.7f, none | SIF_FINDER_SEEDS_MINIMA, NULL,
      NULL);
  sif_catalogue_t* both = exodus_x(&s, radii, n_radii, -0.7f,
    none | SIF_FINDER_SEEDS_MINIMA | SIF_FINDER_REFINE_NEWTON, NULL, NULL);
  CHECK(minima && minima->n_voids > 0, "minima found nothing");
  CHECK(both && both->n_voids > 0, "refined minima found nothing");
  uint64_t minima_off = 0, both_off = 0;
  for (uint64_t i = 0; minima && i < minima->n_voids; i++)
    minima_off += !centre_on_node(minima, i, cell);
  for (uint64_t i = 0; both && i < both->n_voids; i++)
    both_off += !centre_on_node(both, i, cell);
  CHECK(minima_off == 0, "%llu unrefined minima off their nodes",
    (unsigned long long)minima_off);
  CHECK(both_off > 0, "no refined minimum left its node");

  /* The climb finds the larger radii it is there for, and no void overlaps
   * another for it. */
  sif_catalogue_t* climbed = exodus_x(&s, radii, n_radii, -0.7f,
    none | SIF_FINDER_SEEDS_MINIMA | SIF_FINDER_REFINE_HILL, NULL, NULL);
  CHECK(climbed && climbed->n_voids > 0, "the climb found nothing");
  double sum_both = 0.0, sum_climbed = 0.0;
  for (uint64_t i = 0; both && i < both->n_voids; i++)
    sum_both += both->radii[i];
  for (uint64_t i = 0; climbed && i < climbed->n_voids; i++)
    sum_climbed += climbed->radii[i];
  CHECK(both && climbed &&
          sum_climbed / climbed->n_voids > sum_both / both->n_voids,
    "the climb's voids are no larger on average");
  for (uint64_t i = 0; climbed && i < climbed->n_voids; i++)
    for (uint64_t j = 0; j < i; j++) {
      sif_real d2 = 0.0f;
      const sif_real d[3] = {climbed->cx[i] - climbed->cx[j],
        climbed->cy[i] - climbed->cy[j], climbed->cz[i] - climbed->cz[j]};
      for (int a = 0; a < 3; a++) {
        const sif_real da = SIF_REAL_ABS(d[a]);
        const sif_real w = da > 0.5f * BOX ? BOX - da : da;
        d2 += w * w;
      }
      const sif_real sum = climbed->radii[i] + climbed->radii[j];
      CHECK(d2 >= sum * sum, "climbed voids %llu and %llu overlap",
        (unsigned long long)i, (unsigned long long)j);
    }
  sif_catalogue_free(climbed);

  sif_catalogue_free(cat[0]);
  sif_catalogue_free(cat[1]);
  sif_catalogue_free(minima);
  sif_catalogue_free(both);
  sif_chain_mesh_free(s.mesh);
  sif_grid_free(s.grid);
  sif_field_free(f);
  printf("  ok\n");
}

/* Files left in @p path, other than . and .. */
static int dir_entries(const char* path) {
  int n = 0;
  DIR* dir = opendir(path);
  if (!dir)
    return -1;
  struct dirent* e;
  while ((e = readdir(dir)) != NULL)
    if (strcmp(e->d_name, ".") != 0 && strcmp(e->d_name, "..") != 0)
      n++;
  closedir(dir);
  return n;
}

/*
 * save_memory changes the memory and nothing else: the catalogue and the
 * grid handed back are those of a run without it, bit for bit, for both kinds
 * of candidate -- the minima smooth twice a rung. Its scratch file is gone
 * when the run is, and a scratch directory it cannot use fails the run before
 * it starts, with the grid as it was.
 */
static void run_save_memory(void) {
  printf("save_memory\n");

  sif_real* x = malloc(N_P * sizeof(sif_real));
  sif_real* y = malloc(N_P * sizeof(sif_real));
  sif_real* z = malloc(N_P * sizeof(sif_real));
  make_field(x, y, z);
  sif_field_t* f = sif_field_alloc(N_P);
  CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
    "sif_field_assign_positions failed");
  setup_t s = {sif_grid_alloc(N_GRID, BOX), NULL, f};
  s.mesh = sif_chain_mesh_alloc(MESH_CELLS, BOX, f, SIF_MESH_DROP_INDICES);
  free(x);
  free(y);
  free(z);

  const char* scratch = "test_finders_scratch";
  CHECK(sif_setting_override("scratch_directory", scratch) == SIF_OK,
    "pointing scratch_directory at the test failed");

  const uint64_t cells = s.grid->total_cells;
  sif_real* back = malloc(cells * sizeof(sif_real));
  const sif_finder_exodus_extras_t lean = {.save_memory = 1};

  static const struct {
    const char* label;
    sif_option opt;
    sif_real overlap;
  } cases[] = {
    {"cells", SIF_FINDER_SEEDS_CELLS, 0.0f},
    {"minima", MINIMA_OPTIONS, 1.0f},
    {"refined cells", SIF_FINDER_REFINE_NEWTON, 0.0f},
  };
  for (int k = 0; k < 3; k++) {
    const sif_option opt = cases[k].opt | SIF_FINDER_NO_CHECKPOINT;

    regrid(&s);
    sif_catalogue_t* ref = sif_finder_exodus_raw(
      s.grid, s.mesh, radii, n_radii, -0.7f, cases[k].overlap, opt, NULL);
    memcpy(back, s.grid->values, cells * sizeof(sif_real));

    regrid(&s);
    sif_catalogue_t* cat = sif_finder_exodus_raw(
      s.grid, s.mesh, radii, n_radii, -0.7f, cases[k].overlap, opt, &lean);
    CHECK(
      ref && ref->n_voids > 0, "%s: reference found nothing", cases[k].label);
    check_same_catalogue(cases[k].label, cat, ref);
    CHECK(memcmp(back, s.grid->values, cells * sizeof(sif_real)) == 0,
      "%s: the grid handed back differs from a run without save_memory",
      cases[k].label);
    CHECK(dir_entries(scratch) == 0, "%s: the scratch file outlived the run",
      cases[k].label);

    sif_catalogue_free(ref);
    sif_catalogue_free(cat);
  }

  /* A directory naming an unset variable: refused before the grid is
   * touched. */
  unsetenv("SIF_TEST_NO_SUCH_VAR");
  CHECK(sif_setting_override("scratch_directory", "$SIF_TEST_NO_SUCH_VAR/x") ==
          SIF_OK,
    "overriding scratch_directory failed");
  regrid(&s);
  memcpy(back, s.grid->values, cells * sizeof(sif_real));
  sif_error_clear();
  sif_catalogue_t* none = sif_finder_exodus_raw(s.grid, s.mesh, radii, n_radii,
    -0.7f, 0.0f, SIF_FINDER_NO_CHECKPOINT, &lean);
  CHECK(!none && sif_error_status() == SIF_ERR_INVALID,
    "an unusable scratch directory should fail the run with SIF_ERR_INVALID");
  CHECK(s.grid->values &&
          memcmp(back, s.grid->values, cells * sizeof(sif_real)) == 0,
    "a run refused for its scratch directory changed the grid");
  sif_catalogue_free(none);

  CHECK(sif_setting_override("scratch_directory", NULL) == SIF_OK,
    "clearing the scratch_directory override failed");
  rmdir(scratch);
  free(back);
  sif_chain_mesh_free(s.mesh);
  sif_grid_free(s.grid);
  sif_field_free(f);
  printf("  ok\n");
}

/* Separation of voids i and j in the periodic box. */
static double void_separation(
  const sif_catalogue_t* c, uint64_t i, uint64_t j) {

  const double d[3] = {fabs((double)c->cx[i] - (double)c->cx[j]),
    fabs((double)c->cy[i] - (double)c->cy[j]),
    fabs((double)c->cz[i] - (double)c->cz[j])};
  double d2 = 0.0;
  for (int a = 0; a < 3; a++) {
    const double w = d[a] > 0.5 * BOX ? BOX - d[a] : d[a];
    d2 += w * w;
  }
  return sqrt(d2);
}

/*
 * SIF_FINDER_LAGRANGIAN_OVERLAP: voids stay apart on the scaled radii, on
 * either seeds; the first void, which nothing refuses, is the one the Eulerian
 * run finds, radius included; a resumed run puts the mask back on the same
 * radii, and a checkpoint is not resumed across the two; the witness, which
 * only the unweighted mesh has, changes nothing. Two holes side by side are
 * two voids whose catalogued spheres overlap and scaled ones do not.
 */
static void run_lagrangian_overlap(void) {
  printf("lagrangian overlap\n");

  sif_real* x = malloc(N_P * sizeof(sif_real));
  sif_real* y = malloc(N_P * sizeof(sif_real));
  sif_real* z = malloc(N_P * sizeof(sif_real));
  make_field(x, y, z);
  sif_field_t* f = sif_field_alloc(N_P);
  CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
    "sif_field_assign_positions failed");
  setup_t s = {sif_grid_alloc(N_GRID, BOX), NULL, f};
  s.mesh = sif_chain_mesh_alloc(MESH_CELLS, BOX, f, SIF_MESH_DROP_INDICES);

  const sif_real threshold = -0.7f;
  const double scale = cbrt(1.0 + (double)threshold);
  const sif_option none = SIF_FINDER_NO_CHECKPOINT;
  const sif_option lagrangian = SIF_FINDER_LAGRANGIAN_OVERLAP;

  sif_catalogue_t* eul =
    exodus_x(&s, radii, n_radii, threshold, none, NULL, NULL);
  sif_catalogue_t* lag =
    exodus_x(&s, radii, n_radii, threshold, none | lagrangian, NULL, NULL);
  CHECK(eul && eul->n_voids > 0 && lag && lag->n_voids >= eul->n_voids,
    "%" PRIu64 " voids, Eulerian ones %" PRIu64, lag ? lag->n_voids : 0,
    eul ? eul->n_voids : 0);
  CHECK(lag && eul && lag->cx[0] == eul->cx[0] && lag->cy[0] == eul->cy[0] &&
          lag->cz[0] == eul->cz[0] && lag->radii[0] == eul->radii[0],
    "the first void differs from the Eulerian run's");

  for (uint64_t i = 0; lag && i < lag->n_voids; i++) {
    for (uint64_t j = i + 1; j < lag->n_voids; j++) {
      const double d = void_separation(lag, i, j);
      const double sum = (double)lag->radii[i] + (double)lag->radii[j];
      CHECK(d >= scale * sum * (1.0 - 1e-5),
        "voids of %g and %g %g apart: they overlap on the scaled radii",
        (double)lag->radii[i], (double)lag->radii[j], d);
    }
  }

  /* Minima at f = 1, where voids displace each other: no centre lies inside
   * the scaled sphere of a larger void. */
  regrid(&s);
  sif_catalogue_t* peak = sif_finder_exodus_raw(s.grid, s.mesh, radii, n_radii,
    threshold, 1.0f,
    none | lagrangian | MINIMA_OPTIONS,
    NULL);
  CHECK(peak && peak->n_voids > 0, "minima: found nothing");
  for (uint64_t i = 0; peak && i < peak->n_voids; i++) {
    for (uint64_t j = i + 1; j < peak->n_voids; j++) {
      const double larger = peak->radii[i] > peak->radii[j]
                              ? (double)peak->radii[i]
                              : (double)peak->radii[j];
      const double d = void_separation(peak, i, j);
      CHECK(d >= scale * larger * (1.0 - 1e-5),
        "minima %g apart, the larger of %g: inside its scaled sphere", d,
        larger);
    }
  }
  sif_catalogue_free(peak);

  /* Halted part-way and resumed: the voids of the first rungs mask on the
   * scaled radii again. */
  const char* path = "test_finders_lagrangian.ckpt";
  unlink(path);
  sif__exodus_halt_after_set(3);
  sif_catalogue_t* halted =
    exodus_x(&s, radii, n_radii, threshold, lagrangian, path, NULL);
  sif__exodus_halt_after_set(0);
  CHECK(!halted && file_exists(path), "the halted run left no checkpoint");
  sif_catalogue_free(halted);

  sif_error_clear();
  sif_catalogue_t* other =
    exodus_x(&s, radii, n_radii, threshold, 0, path, NULL);
  CHECK(!other && error_has("overlap on Lagrangian radii"),
    "a Eulerian run resumed a Lagrangian checkpoint: '%s'",
    sif_error_message());
  sif_catalogue_free(other);

  sif_catalogue_t* resumed =
    exodus_x(&s, radii, n_radii, threshold, lagrangian, path, NULL);
  check_same_catalogue("resumed", resumed, lag);
  sif_catalogue_free(resumed);
  unlink(path);

  /* Weights of 1: the same run without the witness. */
  sif_real* ones = malloc(N_P * sizeof(sif_real));
  for (uint32_t i = 0; i < N_P; i++)
    ones[i] = 1.0f;
  sif_field_t* fw = weighted_field(x, y, z, ones);
  setup_t w = {sif_grid_alloc(N_GRID, BOX), NULL, fw};
  w.mesh = sif_chain_mesh_alloc(MESH_CELLS, BOX, fw, SIF_MESH_DROP_INDICES);
  sif_catalogue_t* weighted =
    exodus_x(&w, radii, n_radii, threshold, none | lagrangian, NULL, NULL);
  check_same_catalogue("weights of 1", weighted, lag);
  sif_catalogue_free(weighted);
  sif_chain_mesh_free(w.mesh);
  sif_grid_free(w.grid);
  sif_field_free(fw);
  free(ones);

  sif_catalogue_free(lag);
  sif_catalogue_free(eul);
  sif_chain_mesh_free(s.mesh);
  sif_grid_free(s.grid);
  sif_field_free(f);

  /* The holes are 20 in radius and 42 apart: each crosses at about 22, so
   * the spheres meet, and scales to about 15, so the scaled ones do not. */
  const double sep = 42.0, hole = 20.0;
  uint64_t n = 0;
  while (n < N_P) {
    const double p[3] = {
      next_uniform() * BOX, next_uniform() * BOX, next_uniform() * BOX};
    const double dy = p[1] - 100.0, dz = p[2] - 100.0;
    const double a = p[0] - 100.0 + 0.5 * sep, b = p[0] - 100.0 - 0.5 * sep;
    if ((a * a + dy * dy + dz * dz < hole * hole ||
          b * b + dy * dy + dz * dz < hole * hole) &&
        next_uniform() > 0.03)
      continue;
    x[n] = (sif_real)p[0];
    y[n] = (sif_real)p[1];
    z[n] = (sif_real)p[2];
    n++;
  }
  sif_field_t* f2 = weighted_field(x, y, z, NULL);
  setup_t two = {sif_grid_alloc(N_GRID, BOX), NULL, f2};
  two.mesh = sif_chain_mesh_alloc(MESH_CELLS, BOX, f2, SIF_MESH_DROP_INDICES);
  lag =
    exodus_x(&two, radii, n_radii, threshold, none | lagrangian, NULL, NULL);
  CHECK(lag && lag->n_voids == 2, "two holes: %" PRIu64 " voids",
    lag ? lag->n_voids : 0);
  if (lag && lag->n_voids == 2) {
    const double d = void_separation(lag, 0, 1);
    const double sum = (double)lag->radii[0] + (double)lag->radii[1];
    CHECK(d < sum && d >= scale * sum,
      "two holes: %g apart with radii summing to %g", d, sum);
  }
  sif_catalogue_free(lag);
  sif_chain_mesh_free(two.mesh);
  sif_grid_free(two.grid);
  sif_field_free(f2);

  free(x);
  free(y);
  free(z);
  printf("  ok\n");
}

/* The candidate orders. */

static int by_depth_then_position(const void* pa, const void* pb) {
  const sif_candidate_t* a = pa;
  const sif_candidate_t* b = pb;
  if (a->delta != b->delta)
    return a->delta < b->delta ? -1 : 1;
  if (a->flat_idx != b->flat_idx)
    return a->flat_idx < b->flat_idx ? -1 : 1;
  return (a->refined > b->refined) - (a->refined < b->refined);
}

static int same_candidates(
  const sif_candidate_t* a, const sif_candidate_t* b, uint64_t n) {
  for (uint64_t i = 0; i < n; i++)
    if (a[i].delta != b[i].delta || a[i].flat_idx != b[i].flat_idx ||
        a[i].refined != b[i].refined)
      return 0;
  return 1;
}

/*
 * SIF_CANDIDATE_ORDER_FAST is the total order of depth, then flat index, then
 * refined slot, from any input and at any thread count; the legacy order is
 * the same candidates in some deepest-first order. The depths are coarse, so
 * that most have a twin, with both zeros among them, and the lists run from
 * none to well past the size at which the sorts open their tasks.
 *
 * SIF_FINDER_ORDER_FAST: finds the voids the legacy order finds on the
 * field, whichever seeds and centres; a checkpoint is not resumed across the
 * orders, and is across a halt; the chain order is refused.
 */
static void run_candidate_orders(void) {
  printf("candidate orders\n");

  /* The second half of the runs has half its depths in one narrow cluster,
   * which one bucket of the first level takes whole: the next level is where
   * the sort splits it into tasks. */
  const uint64_t sizes[] = {0, 1, 2, 50, 65, 4000, 300000, 2500000};
  const size_t n_sizes = sizeof sizes / sizeof sizes[0];
  for (size_t k = 0; k < 2 * n_sizes; k++) {
    const uint64_t n = sizes[k % n_sizes];
    const int clustered = k >= n_sizes;
    sif_candidate_t* base = malloc((n + 1) * sizeof(*base));
    for (uint64_t i = 0; i < n; i++) {
      double u = floor(next_uniform() * 4096.0) / 4096.0;
      if (clustered && i % 2 == 0)
        u = 0.2 / 0.7 + 1e-4 * next_uniform();
      base[i].delta = (sif_real)(-(0.3 + 0.7 * u));
      if (i % 97 == 0)
        base[i].delta = 0.0f;
      if (i % 101 == 0)
        base[i].delta = -0.0f;
      base[i].flat_idx = (uint64_t)i * 2654435761ULL;
      base[i].refined = (uint32_t)(i % 3);
    }

    sif_candidate_t* ref = malloc((n + 1) * sizeof(*ref));
    sif_candidate_t* got = malloc((n + 1) * sizeof(*got));
    memcpy(ref, base, n * sizeof(*ref));
    qsort(ref, n, sizeof(*ref), by_depth_then_position);

    memcpy(got, base, n * sizeof(*got));
    sif__finder_sort_candidates(got, n, SIF_CANDIDATE_ORDER_FAST);
    CHECK(same_candidates(got, ref, n),
      "fast order of %llu candidates is not depth, then position",
      (unsigned long long)n);

#ifdef _OPENMP
    const int threads = omp_get_max_threads();
    for (int t = 1; t <= 3; t += 2) {
      omp_set_num_threads(t);
      memcpy(got, base, n * sizeof(*got));
      sif__finder_sort_candidates(got, n, SIF_CANDIDATE_ORDER_FAST);
      CHECK(same_candidates(got, ref, n),
        "fast order of %llu candidates on %d threads differs",
        (unsigned long long)n, t);
    }
    omp_set_num_threads(threads);
#endif

    memcpy(got, base, n * sizeof(*got));
    sif__finder_sort_candidates(got, n, SIF_CANDIDATE_ORDER_LEGACY);
    int deepest_first = 1;
    for (uint64_t i = 1; i < n; i++)
      deepest_first &= got[i - 1].delta <= got[i].delta;
    CHECK(deepest_first, "legacy order of %llu candidates is not deepest first",
      (unsigned long long)n);
    qsort(got, n, sizeof(*got), by_depth_then_position);
    CHECK(same_candidates(got, ref, n),
      "legacy order of %llu candidates lost or changed some",
      (unsigned long long)n);

    /* A list of one depth is ordered by position alone. */
    for (uint64_t i = 0; i < n; i++)
      base[i].delta = -0.5f;
    memcpy(ref, base, n * sizeof(*ref));
    qsort(ref, n, sizeof(*ref), by_depth_then_position);
    sif__finder_sort_candidates(base, n, SIF_CANDIDATE_ORDER_FAST);
    CHECK(same_candidates(base, ref, n),
      "fast order of %llu candidates of one depth is not by position",
      (unsigned long long)n);

    free(base);
    free(ref);
    free(got);
  }

  sif_real* x = malloc(N_P * sizeof(sif_real));
  sif_real* y = malloc(N_P * sizeof(sif_real));
  sif_real* z = malloc(N_P * sizeof(sif_real));
  make_field(x, y, z);
  sif_field_t* f = sif_field_alloc(N_P);
  CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
    "sif_field_assign_positions failed");
  setup_t s = {sif_grid_alloc(N_GRID, BOX), NULL, f};
  s.mesh = sif_chain_mesh_alloc(MESH_CELLS, BOX, f, SIF_MESH_DROP_INDICES);

  const sif_real threshold = -0.7f;
  const sif_option none = SIF_FINDER_NO_CHECKPOINT;
  const sif_option fast = SIF_FINDER_ORDER_FAST;

  const sif_option settings[] = {
    0, SIF_FINDER_REFINE_NEWTON, MINIMA_OPTIONS | SIF_FINDER_REFINE_NEWTON};
  sif_catalogue_t* legacy_cells = NULL;
  for (size_t k = 0; k < sizeof settings / sizeof settings[0]; k++) {
    sif_catalogue_t* legacy =
      exodus_x(&s, radii, n_radii, threshold, none | settings[k], NULL, NULL);
    sif_catalogue_t* quick = exodus_x(
      &s, radii, n_radii, threshold, none | fast | settings[k], NULL, NULL);
    CHECK(legacy && legacy->n_voids > 0, "settings %zu: legacy found nothing",
      k);
    CHECK(quick && legacy && quick->n_voids == legacy->n_voids,
      "settings %zu: %" PRIu64 " voids in the fast order, legacy has %" PRIu64,
      k, quick ? quick->n_voids : 0, legacy ? legacy->n_voids : 0);
    if (k == 0)
      legacy_cells = legacy;
    else
      sif_catalogue_free(legacy);
    sif_catalogue_free(quick);
  }
  sif_catalogue_free(legacy_cells);

  sif_catalogue_t* quick =
    exodus_x(&s, radii, n_radii, threshold, none | fast, NULL, NULL);

  /* Halted part-way and resumed: the order is the run's own. */
  const char* path = "test_finders_order.ckpt";
  unlink(path);
  sif__exodus_halt_after_set(3);
  sif_catalogue_t* halted =
    exodus_x(&s, radii, n_radii, threshold, fast, path, NULL);
  sif__exodus_halt_after_set(0);
  CHECK(!halted && file_exists(path), "the halted run left no checkpoint");
  sif_catalogue_free(halted);

  sif_error_clear();
  sif_catalogue_t* other = exodus_x(&s, radii, n_radii, threshold, 0, path, NULL);
  CHECK(!other && error_has("candidates ordered"),
    "a legacy run resumed a fast checkpoint: '%s'", sif_error_message());
  sif_catalogue_free(other);

  sif_catalogue_t* resumed =
    exodus_x(&s, radii, n_radii, threshold, fast, path, NULL);
  check_same_catalogue("resumed", resumed, quick);
  sif_catalogue_free(resumed);
  unlink(path);
  sif_catalogue_free(quick);

  sif_chain_mesh_free(s.mesh);
  sif_grid_free(s.grid);
  sif_field_free(f);
  free(x);
  free(y);
  free(z);
  printf("  ok\n");
}

/*
 * SIF_FINDER_ORDER_RADIUS. On one rung nothing refuses a candidate before it
 * is measured, and a candidate measures the same whatever the order, so every
 * void the depth order keeps was in the radius order's pool too: it is either
 * kept there as well, or it collides with a void kept there that is at least
 * as large. And the largest candidate is always kept.
 */
static void run_radius_order(void) {
  printf("radius order\n");

  sif_real* x = malloc(N_P * sizeof(sif_real));
  sif_real* y = malloc(N_P * sizeof(sif_real));
  sif_real* z = malloc(N_P * sizeof(sif_real));
  make_field(x, y, z);
  sif_field_t* f = sif_field_alloc(N_P);
  CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
    "sif_field_assign_positions failed");
  setup_t s = {sif_grid_alloc(N_GRID, BOX), NULL, f};
  s.mesh = sif_chain_mesh_alloc(MESH_CELLS, BOX, f, SIF_MESH_DROP_INDICES);

  const sif_real threshold = -0.3f;
  const sif_option none = SIF_FINDER_NO_CHECKPOINT;
  const sif_option by_radius = SIF_FINDER_ORDER_RADIUS;
  const sif_real rung[] = {16.0f};

  const sif_option settings[] = {0, SIF_FINDER_SEEDS_MINIMA,
    SIF_FINDER_REFINE_NEWTON, SIF_FINDER_SEEDS_MINIMA | SIF_FINDER_REFINE_HILL};
  for (size_t k = 0; k < sizeof settings / sizeof settings[0]; k++) {
    sif_catalogue_t* depth =
      exodus_x(&s, rung, 1, threshold, none | settings[k], NULL, NULL);
    sif_catalogue_t* size = exodus_x(
      &s, rung, 1, threshold, none | by_radius | settings[k], NULL, NULL);
    CHECK(depth && size && depth->n_voids > 1 && size->n_voids > 1,
      "settings %zu: too few voids to compare", k);
    if (!depth || !size)
      goto next;

    sif_real largest_depth = 0.0f, largest_size = 0.0f;
    for (uint64_t i = 0; i < depth->n_voids; i++)
      largest_depth = SIF_REAL_MAX(largest_depth, depth->radii[i]);
    for (uint64_t j = 0; j < size->n_voids; j++)
      largest_size = SIF_REAL_MAX(largest_size, size->radii[j]);
    CHECK(largest_size >= largest_depth,
      "settings %zu: largest void %g by radius, %g by depth", k,
      (double)largest_size, (double)largest_depth);

    for (uint64_t i = 0; i < depth->n_voids; i++) {
      int kept = 0, blocked = 0;
      for (uint64_t j = 0; j < size->n_voids && !kept; j++) {
        double d2 = 0.0;
        const double dx[3] = {depth->cx[i] - size->cx[j],
          depth->cy[i] - size->cy[j], depth->cz[i] - size->cz[j]};
        for (int a = 0; a < 3; a++) {
          const double w = fabs(dx[a]) > 0.5 * BOX ? BOX - fabs(dx[a])
                                                   : fabs(dx[a]);
          d2 += w * w;
        }
        const double ri = depth->radii[i], rj = size->radii[j];
        kept = d2 == 0.0 && ri == rj;
        blocked |= rj >= ri && sqrt(d2) < ri + rj;
      }
      CHECK(kept || blocked,
        "settings %zu: void %llu (r = %g) neither kept by radius nor blocked "
        "by a larger one",
        k, (unsigned long long)i, (double)depth->radii[i]);
    }

  next:
    sif_catalogue_free(depth);
    sif_catalogue_free(size);
  }

  /* What it does not combine with. */
  const sif_option refused[] = {by_radius | SIF_FINDER_OVERLAP_DISPLACE,
    by_radius | SIF_FINDER_SEEDS_MINIMA | SIF_FINDER_OVERLAP_MAX_VOLUME,
    SIF__FINDER_ORDER_MASK};
  const char* const why[] = {"SIF_FINDER_OVERLAP_DISPLACE",
    "SIF_FINDER_OVERLAP_MAX_VOLUME", "order bits"};
  for (size_t k = 0; k < sizeof refused / sizeof refused[0]; k++) {
    sif_error_clear();
    sif_catalogue_t* cat =
      exodus_x(&s, radii, n_radii, threshold, none | refused[k], NULL, NULL);
    CHECK(!cat && error_has(why[k]) && sif_error_status() == SIF_ERR_INVALID,
      "refusal %zu was not made: '%s'", k, sif_error_message());
    sif_catalogue_free(cat);
  }

  /* Halted part-way and resumed: the order is the run's own. */
  sif_catalogue_t* whole =
    exodus_x(&s, radii, n_radii, threshold, none | by_radius, NULL, NULL);
  const char* path = "test_finders_radius.ckpt";
  unlink(path);
  sif__exodus_halt_after_set(3);
  sif_catalogue_t* halted =
    exodus_x(&s, radii, n_radii, threshold, by_radius, path, NULL);
  sif__exodus_halt_after_set(0);
  CHECK(!halted && file_exists(path), "the halted run left no checkpoint");
  sif_catalogue_free(halted);

  sif_error_clear();
  sif_catalogue_t* other =
    exodus_x(&s, radii, n_radii, threshold, 0, path, NULL);
  CHECK(!other && error_has("candidates ordered radius"),
    "a legacy run resumed a radius checkpoint: '%s'", sif_error_message());
  sif_catalogue_free(other);

  sif_catalogue_t* resumed =
    exodus_x(&s, radii, n_radii, threshold, by_radius, path, NULL);
  check_same_catalogue("resumed", resumed, whole);
  sif_catalogue_free(resumed);
  sif_catalogue_free(whole);
  unlink(path);

  sif_chain_mesh_free(s.mesh);
  sif_grid_free(s.grid);
  sif_field_free(f);
  free(x);
  free(y);
  free(z);
  printf("  ok\n");
}

/* --- SIF_FINDER_OVERLAP_MAX_VOLUME --- */

typedef struct {
  sif_real x[64], y[64], z[64], r[64];
  uint8_t keep[64];
  uint64_t n;
} spheres_t;

static void sphere_add(spheres_t* s, double x, double y, double z, double r) {
  s->x[s->n] = (sif_real)x;
  s->y[s->n] = (sif_real)y;
  s->z[s->n] = (sif_real)z;
  s->r[s->n] = (sif_real)r;
  s->n++;
}

static int spheres_collide(const spheres_t* s, uint64_t i, uint64_t j,
  double box) {
  double d2 = 0.0;
  const double d[3] = {fabs((double)s->x[i] - (double)s->x[j]),
    fabs((double)s->y[i] - (double)s->y[j]),
    fabs((double)s->z[i] - (double)s->z[j])};
  for (int a = 0; a < 3; a++) {
    const double w = d[a] > 0.5 * box ? box - d[a] : d[a];
    d2 += w * w;
  }
  const double t = (double)s->r[i] + (double)s->r[j];
  return d2 < t * t;
}

static int select_spheres(spheres_t* s, double box,
  sif__exodus_volume_stats_t* st) {
  return sif__exodus_volume_select(s->x, s->y, s->z, s->r, s->n,
    (sif_real)box, 1.0f, s->keep, st);
}

static double kept_volume(const spheres_t* s) {
  double v = 0.0;
  for (uint64_t i = 0; i < s->n; i++)
    if (s->keep[i])
      v += (double)s->r[i] * s->r[i] * s->r[i];
  return v;
}

static int kept_apart(const spheres_t* s, double box) {
  for (uint64_t i = 0; i < s->n; i++)
    for (uint64_t j = i + 1; j < s->n; j++)
      if (s->keep[i] && s->keep[j] && spheres_collide(s, i, j, box))
        return 0;
  return 1;
}

/*
 * The selection: of a chain, the ends when they outweigh the middle and the
 * middle when it outweighs them, whichever comes first in the depth order; of
 * two of the same volume, the first; collisions across the periodic face; the
 * best of every subset, against brute force, on random clusters; and past the
 * exact cap, a centre swapped for the ring it alone blocks.
 *
 * Then the finder: it refuses the rule on cells and at an overlap fraction
 * above 0, keeps the voids of every rung apart on minima, and does not resume
 * a checkpoint across rules.
 */
static void run_max_volume_rule(void) {
  printf("max-volume overlap rule\n");
  const double box = 100.0;
  sif__exodus_volume_stats_t st;

  /* A chain, the middle first in the depth order. */
  spheres_t c = {.n = 0};
  sphere_add(&c, 35, 50, 50, 10);
  sphere_add(&c, 20, 50, 50, 10);
  sphere_add(&c, 50, 50, 50, 10);
  CHECK(select_spheres(&c, box, &st) == SIF_OK && !c.keep[0] && c.keep[1] &&
          c.keep[2] && st.n_clusters == 1 && st.largest == 3,
    "chain of equals: kept %d %d %d", c.keep[0], c.keep[1], c.keep[2]);
  CHECK(st.volume_kept > st.volume_greedy,
    "chain of equals: %g kept, the depth order %g", st.volume_kept,
    st.volume_greedy);

  /* The middle outweighs the ends together. */
  spheres_t m = {.n = 0};
  sphere_add(&m, 20, 50, 50, 8);
  sphere_add(&m, 35, 50, 50, 14);
  sphere_add(&m, 50, 50, 50, 8);
  CHECK(select_spheres(&m, box, &st) == SIF_OK && !m.keep[0] && m.keep[1] &&
          !m.keep[2],
    "heavy middle: kept %d %d %d", m.keep[0], m.keep[1], m.keep[2]);

  /* Two of the same volume: the first. A sphere apart is kept. */
  spheres_t t = {.n = 0};
  sphere_add(&t, 60, 50, 50, 10);
  sphere_add(&t, 45, 50, 50, 10);
  sphere_add(&t, 10, 10, 10, 5);
  CHECK(select_spheres(&t, box, &st) == SIF_OK && t.keep[0] && !t.keep[1] &&
          t.keep[2] && st.n_clusters == 1,
    "tie: kept %d %d %d", t.keep[0], t.keep[1], t.keep[2]);

  /* Across the face. */
  spheres_t w = {.n = 0};
  sphere_add(&w, 99, 50, 50, 5);
  sphere_add(&w, 3, 50, 50, 5);
  CHECK(select_spheres(&w, box, &st) == SIF_OK && w.keep[0] && !w.keep[1],
    "across the face: kept %d %d", w.keep[0], w.keep[1]);

  /* Random clusters against every subset. */
  rng_state = 12345;
  for (int trial = 0; trial < 200; trial++) {
    spheres_t q = {.n = 0};
    const uint64_t n = 2 + (uint64_t)(next_uniform() * 11.0);
    for (uint64_t i = 0; i < n; i++)
      sphere_add(&q, 30.0 + 40.0 * next_uniform(), 30.0 + 40.0 * next_uniform(),
        30.0 + 40.0 * next_uniform(), 4.0 + 10.0 * next_uniform());
    double best = 0.0;
    for (uint32_t set = 0; set < (1u << n); set++) {
      int ok = 1;
      double v = 0.0;
      for (uint64_t i = 0; i < n && ok; i++) {
        if (!((set >> i) & 1u))
          continue;
        v += (double)q.r[i] * q.r[i] * q.r[i];
        for (uint64_t j = 0; j < i && ok; j++)
          if (((set >> j) & 1u) && spheres_collide(&q, i, j, box))
            ok = 0;
      }
      if (ok && v > best)
        best = v;
    }
    CHECK(select_spheres(&q, box, &st) == SIF_OK && kept_apart(&q, box) &&
            fabs(kept_volume(&q) - best) <= 1e-9 * best,
      "random cluster %d of %llu: kept %g, best %g", trial,
      (unsigned long long)n, kept_volume(&q), best);
  }

  /* Past the cap: a centre first in the depth order, and a ring of 24 that
   * each meet it and not each other, holding more than it together. */
  spheres_t star = {.n = 0};
  sphere_add(&star, 50, 50, 50, 10);
  const double ring = 13.5;
  for (int i = 0; i < 24; i++) {
    const double zz = 1.0 - (2.0 * i + 1.0) / 24.0;
    const double rho = sqrt(1.0 - zz * zz);
    const double phi = 2.399963229728653 * i;
    sphere_add(&star, 50 + ring * rho * cos(phi), 50 + ring * rho * sin(phi),
      50 + ring * zz, 4.0);
  }
  int ring_apart = 1;
  for (uint64_t i = 1; i < star.n; i++)
    for (uint64_t j = i + 1; j < star.n; j++)
      ring_apart &= !spheres_collide(&star, i, j, box);
  CHECK(ring_apart, "star: the ring spheres meet each other");
  CHECK(select_spheres(&star, box, &st) == SIF_OK && !star.keep[0] &&
          st.n_over_cap == 1 && st.n_swaps == 1 && st.largest == 25,
    "star: centre kept %d, %llu past the cap, %llu swaps", star.keep[0],
    (unsigned long long)st.n_over_cap, (unsigned long long)st.n_swaps);
  for (uint64_t i = 1; i < star.n; i++)
    CHECK(star.keep[i], "star: ring sphere %llu dropped",
      (unsigned long long)i);

  CHECK(sif__exodus_volume_select(NULL, NULL, NULL, NULL, 0, 100.0f, 1.0f,
          NULL, &st) == SIF_OK && st.n_clusters == 0,
    "no spheres");

  /* The finder. */
  sif_real* x = malloc(N_P * sizeof(sif_real));
  sif_real* y = malloc(N_P * sizeof(sif_real));
  sif_real* z = malloc(N_P * sizeof(sif_real));
  make_field(x, y, z);
  sif_field_t* f = sif_field_alloc(N_P);
  CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
    "sif_field_assign_positions failed");
  setup_t s = {sif_grid_alloc(N_GRID, BOX), NULL, f};
  s.mesh = sif_chain_mesh_alloc(MESH_CELLS, BOX, f, SIF_MESH_DROP_INDICES);

  const sif_real threshold = -0.7f;
  const sif_option none = SIF_FINDER_NO_CHECKPOINT;
  const sif_option max_volume = SIF_FINDER_OVERLAP_MAX_VOLUME;
  const sif_option minima = SIF_FINDER_SEEDS_MINIMA | SIF_FINDER_REFINE_NEWTON;

  sif_error_clear();
  sif_catalogue_t* cells =
    exodus_x(&s, radii, n_radii, threshold, none | max_volume, NULL, NULL);
  CHECK(!cells && error_has("SIF_FINDER_SEEDS_CELLS"),
    "max-volume on cells was not refused: '%s'", sif_error_message());
  sif_catalogue_free(cells);

  sif_error_clear();
  regrid(&s);
  sif_catalogue_t* overlapping = sif_finder_exodus_raw(s.grid, s.mesh, radii,
    n_radii, threshold, 0.5f, none | max_volume | minima, NULL);
  CHECK(!overlapping && error_has("overlap fraction 0.5"),
    "volume at an overlap of 0.5 was not refused: '%s'", sif_error_message());
  sif_catalogue_free(overlapping);

  /* Refine bits that name no mode. */
  sif_error_clear();
  regrid(&s);
  sif_catalogue_t* unknown = sif_finder_exodus_raw(s.grid, s.mesh, radii,
    n_radii, threshold, 0.0f, none | SIF__FINDER_REFINE_MASK, NULL);
  CHECK(!unknown && error_has("refine bits") &&
          sif_error_status() == SIF_ERR_INVALID,
    "unknown refine bits were not refused: '%s'", sif_error_message());
  sif_catalogue_free(unknown);

  const sif_option settings[] = {minima, SIF_FINDER_SEEDS_MINIMA,
    minima | SIF_FINDER_LAGRANGIAN_OVERLAP};
  sif_catalogue_t* first = NULL;
  for (size_t k = 0; k < sizeof settings / sizeof settings[0]; k++) {
    const double scale = (settings[k] & SIF_FINDER_LAGRANGIAN_OVERLAP)
                           ? cbrt(1.0 + (double)threshold)
                           : 1.0;
    sif_catalogue_t* cat = exodus_x(
      &s, radii, n_radii, threshold, none | max_volume | settings[k], NULL, NULL);
    CHECK(cat && cat->n_voids >= 3, "settings %zu: %" PRIu64 " voids", k,
      cat ? cat->n_voids : 0);
    for (uint64_t i = 0; cat && i < cat->n_voids; i++)
      for (uint64_t j = i + 1; j < cat->n_voids; j++) {
        const double sum = (double)cat->radii[i] + (double)cat->radii[j];
        CHECK(void_separation(cat, i, j) >= scale * sum * (1.0 - 1e-5),
          "settings %zu: voids %llu and %llu overlap", k,
          (unsigned long long)i, (unsigned long long)j);
      }
    if (k == 0)
      first = cat;
    else
      sif_catalogue_free(cat);
  }

  /* Halted part-way and resumed: the rule is the run's own. */
  const char* path = "test_finders_volume.ckpt";
  unlink(path);
  sif__exodus_halt_after_set(3);
  sif_catalogue_t* halted =
    exodus_x(&s, radii, n_radii, threshold, max_volume | minima, path, NULL);
  sif__exodus_halt_after_set(0);
  CHECK(!halted && file_exists(path), "the halted run left no checkpoint");
  sif_catalogue_free(halted);

  sif_error_clear();
  sif_catalogue_t* other =
    exodus_x(&s, radii, n_radii, threshold, minima, path, NULL);
  CHECK(!other && error_has("overlap rule max-volume (this run's: refuse)"),
    "a refusing run resumed a volume checkpoint: '%s'", sif_error_message());
  sif_catalogue_free(other);

  sif_catalogue_t* resumed =
    exodus_x(&s, radii, n_radii, threshold, max_volume | minima, path, NULL);
  check_same_catalogue("resumed", resumed, first);
  sif_catalogue_free(resumed);
  unlink(path);
  sif_catalogue_free(first);

  sif_chain_mesh_free(s.mesh);
  sif_grid_free(s.grid);
  sif_field_free(f);
  free(x);
  free(y);
  free(z);
  printf("  ok\n");
}

int main(void) {
  sif_fft_config_t fftcfg = {.skip_tuning = true};
  sif_config_t cfg = {.fft_config = &fftcfg,
    .omp_config = NULL,
    .log_level = SIF_LOG_LEVEL_WARNING};
  if (sif_system_init(&cfg) != SIF_OK) {
    printf("FAIL: sif_system_init\n");
    return 1;
  }

  run_case("defaults", 0, 0.0f);

#if !SIF_TEST_INSTRUMENTED
  /* Each case is a full pipeline run; under a sanitizer the default case alone
     is enough to cover the pipeline without a multi-minute test. */
  run_case("overlap 0.2", 0, 0.2f);
  run_case("consume_grid", SIF_FINDER_CONSUME_GRID, 0.0f);
  run_case("minima centres",
    MINIMA_OPTIONS, 0.0f);
  run_case("refined cells", SIF_FINDER_REFINE_NEWTON, 0.0f);
  run_case("lagrangian overlap", SIF_FINDER_LAGRANGIAN_OVERLAP, 0.0f);
#endif

  run_weighted_cases();
  run_radius_oracle();
#if !SIF_TEST_INSTRUMENTED
  run_invariance(&cfg);
#endif
  run_checkpoints();
  run_minimum_scan();
  run_overlap_reach();
#if !SIF_TEST_INSTRUMENTED
  run_grid_shift();
#endif
  run_refusals();
  run_fft_cells();
  run_grid_cells();
#if !SIF_TEST_INSTRUMENTED
  run_variants();
  run_refined_cells();
  run_lagrangian_overlap();
  run_candidate_orders();
  run_radius_order();
  run_max_volume_rule();
#endif
  run_save_memory();

  printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures,
    failures == 1 ? "" : "s");

  sif_system_finalise();
  return failures != 0;
}
