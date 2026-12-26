/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * End-to-end check for the survey finder.
 *
 * A synthetic survey: a spherical footprint inside a padded box, with a
 * rectangular stripe masked out of it, data and randoms drawn over it, and
 * voids carved into the data -- three well inside, one cut by the edge. Run
 * once with uniform selection and once with a density that falls by a factor
 * of 2.5 across the footprint, which the randoms carry and the finder has to
 * divide back out, and once with randoms only three times the data, sparse
 * enough to leave chance holes in the footprint. Then weights on both sides, which must change nothing when
 * they only rescale, and the refusals: a survey too close to the box, and a
 * grid that is already a contrast.
 */
#include "sif/core/settings.h"
#include "sif/core/system.h"
#include "sif/finder/exodus_finder.h"
#include "sif/measure/radii_errors.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/chain_mesh.h"
#include "sif/structures/field.h"
#include "sif/structures/grid.h"

#include "finder/exodus_checkpoint.h"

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

#define BOX    400.0
#define N_GRID 64
#define CELL   (BOX / N_GRID)

/* The footprint: a ball, less a stripe that runs through it along z. */
#define FOOT_X 200.0
#define FOOT_Y 200.0
#define FOOT_Z 200.0
#define FOOT_R 140.0

#define N_DATA    100000
#define N_RANDOMS (10 * N_DATA)

/* Few enough randoms that a grid cell inside the footprint draws none about
 * once in 600, which a void a few cells across all but always meets: the
 * footprint has to close those holes, or it reads below 1 well inside. */
#define N_SPARSE (3 * N_DATA)

static const sif_real radii[] = {30.0f, 24.0f, 19.0f, 15.0f};
static const uint32_t n_radii = sizeof(radii) / sizeof(radii[0]);

typedef struct {
  double x, y, z, r;
} hole_t;

/* Three voids well inside the footprint, clear of the stripe and of the edge
 * by more than twice their radius. */
static const hole_t inner[] = {
  {160.0, 160.0, 160.0, 26.0},
  {240.0, 160.0, 240.0, 22.0},
  {150.0, 240.0, 220.0, 20.0},
};
#define N_INNER 3

/* One cut by the footprint's edge: its centre is observed, its top is not. */
static const hole_t edge = {200.0, 200.0, 325.0, 25.0};

static uint64_t rng_state;
static double next_uniform(void) {
  rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
  return (double)((rng_state >> 11) & 0x1FFFFFFFFFFFFFULL) /
         (double)0x20000000000000ULL;
}

static int in_footprint(double x, double y, double z) {
  const double dx = x - FOOT_X, dy = y - FOOT_Y, dz = z - FOOT_Z;
  if (dx * dx + dy * dy + dz * dz > FOOT_R * FOOT_R)
    return 0;
  /* The masked stripe, as a bright star or a bad field would leave. */
  if (fabs(x - 200.0) < 12.0 && fabs(y - 260.0) < 12.0)
    return 0;
  return 1;
}

static int in_hole(const hole_t* h, double x, double y, double z) {
  const double dx = x - h->x, dy = y - h->y, dz = z - h->z;
  return dx * dx + dy * dy + dz * dz < h->r * h->r;
}

/* The radial selection, as a fraction kept: 1 at the bottom of the footprint
 * and 0.4 at the top. Flat when `selection` is off. */
static double kept_fraction(double z, int selection) {
  if (!selection)
    return 1.0;
  return 1.0 - 0.6 * (z - (FOOT_Z - FOOT_R)) / (2.0 * FOOT_R);
}

/*
 * n points over the footprint under the selection. Data (`carve` set) lose all
 * but 3% of what falls in a hole, so the holes are underdense but not empty.
 */
static void draw(sif_real* x, sif_real* y, sif_real* z, uint64_t n,
  int selection, int carve, sif_real offset) {

  uint64_t k = 0;
  while (k < n) {
    const double px = FOOT_X + (2.0 * next_uniform() - 1.0) * FOOT_R;
    const double py = FOOT_Y + (2.0 * next_uniform() - 1.0) * FOOT_R;
    const double pz = FOOT_Z + (2.0 * next_uniform() - 1.0) * FOOT_R;

    if (!in_footprint(px, py, pz))
      continue;
    if (next_uniform() > kept_fraction(pz, selection))
      continue;

    if (carve) {
      int carved = in_hole(&edge, px, py, pz);
      for (int h = 0; h < N_INNER && !carved; h++)
        carved = in_hole(&inner[h], px, py, pz);
      if (carved && next_uniform() > 0.03)
        continue;
    }

    x[k] = (sif_real)px + offset;
    y[k] = (sif_real)py + offset;
    z[k] = (sif_real)pz + offset;
    k++;
  }
}

typedef struct {
  sif_grid_t* grid;
  sif_chain_mesh_t* mesh;
} tracers_t;

/* `weight` > 0 gives every tracer that weight; 0 leaves the field unweighted.
 */
static tracers_t build_weighted(const sif_real* x, const sif_real* y,
  const sif_real* z, uint64_t n, sif_real weight) {

  sif_field_t* f = sif_field_alloc(n);
  CHECK(sif_field_assign_positions(f, x, y, z) == SIF_OK,
    "sif_field_assign_positions failed");
  if (weight > 0.0f) {
    sif_real* w = malloc(n * sizeof(sif_real));
    for (uint64_t i = 0; i < n; i++)
      w[i] = weight;
    CHECK(sif_field_assign_weights(f, w) == SIF_OK,
      "sif_field_assign_weights failed");
    free(w);
  }

  tracers_t t;
  t.grid = sif_grid_alloc(N_GRID, (sif_real)BOX);
  CHECK(sif_grid_assign_cic(t.grid, f) == SIF_OK, "CIC assignment failed");
  t.mesh = sif_chain_mesh_alloc(
    sif_finder_suggest_mesh_cells(n, (sif_real)BOX, radii[0], 0), (sif_real)BOX,
    f, SIF_MESH_DROP_INDICES);
  sif_field_free(f);
  return t;
}

static tracers_t build(
  const sif_real* x, const sif_real* y, const sif_real* z, uint64_t n) {
  return build_weighted(x, y, z, n, 0.0f);
}

static void release(tracers_t* t) {
  sif_grid_free(t->grid);
  sif_chain_mesh_free(t->mesh);
}

/* The void nearest a hole, or -1. */
static int64_t nearest(const sif_catalogue_t* cat, const hole_t* h, double* d) {
  int64_t best = -1;
  double best_d = 1e300;
  for (uint64_t i = 0; i < cat->n_voids; i++) {
    const double dx = (double)cat->cx[i] - h->x;
    const double dy = (double)cat->cy[i] - h->y;
    const double dz = (double)cat->cz[i] - h->z;
    const double di = sqrt(dx * dx + dy * dy + dz * dz);
    if (di < best_d) {
      best_d = di;
      best = (int64_t)i;
    }
  }
  *d = best_d;
  return best;
}

static void run_case(const char* label, int selection, uint64_t n_randoms) {
  printf("%s\n", label);

  sif_real* dx = malloc(N_DATA * sizeof(sif_real));
  sif_real* dy = malloc(N_DATA * sizeof(sif_real));
  sif_real* dz = malloc(N_DATA * sizeof(sif_real));
  sif_real* rx = malloc(n_randoms * sizeof(sif_real));
  sif_real* ry = malloc(n_randoms * sizeof(sif_real));
  sif_real* rz = malloc(n_randoms * sizeof(sif_real));

  rng_state = 0x243F6A8885A308D3ULL;
  draw(dx, dy, dz, N_DATA, selection, 1, 0.0f);
  draw(rx, ry, rz, n_randoms, selection, 0, 0.0f);

  tracers_t data = build(dx, dy, dz, N_DATA);
  tracers_t rand = build(rx, ry, rz, n_randoms);
  CHECK(data.mesh && rand.mesh, "%s: mesh construction failed", label);

  /* Snapshots, for the restoration contract. */
  const uint64_t cells = data.grid->total_cells;
  sif_real* data_before = malloc(cells * sizeof(sif_real));
  sif_real* rand_before = malloc(cells * sizeof(sif_real));
  memcpy(data_before, data.grid->values, cells * sizeof(sif_real));
  memcpy(rand_before, rand.grid->values, cells * sizeof(sif_real));

  /* Every setting the box takes, each against the same carved holes. */
  static const struct {
    const char* name;
    sif_option opt;
  } settings[] = {
    {"default", SIF_DEFAULT},
    {"minima", SIF_FINDER_SEEDS_MINIMA},
    {"newton", SIF_FINDER_REFINE_NEWTON},
    {"minima+newton", SIF_FINDER_SEEDS_MINIMA | SIF_FINDER_REFINE_NEWTON},
    {"hill", SIF_FINDER_REFINE_HILL},
    {"minima+hill", SIF_FINDER_SEEDS_MINIMA | SIF_FINDER_REFINE_HILL},
    {"displace", SIF_FINDER_OVERLAP_DISPLACE},
    {"minima+max-volume",
      SIF_FINDER_SEEDS_MINIMA | SIF_FINDER_OVERLAP_MAX_VOLUME},
    {"radius order", SIF_FINDER_ORDER_RADIUS},
  };
  const char* const case_label = label;
  for (size_t k = 0; k < sizeof(settings) / sizeof(settings[0]); k++) {
    char run_label[128];
    snprintf(run_label, sizeof(run_label), "%s, %s", case_label,
      settings[k].name);
    label = run_label;

    sif_catalogue_t* cat = sif_finder_exodus_survey_raw(data.grid, rand.grid,
      data.mesh, rand.mesh, NULL, radii, n_radii, -0.7f, 0.0f, settings[k].opt,
      NULL);

    CHECK(cat != NULL, "%s: the survey finder returned NULL", label);
    if (cat) {
      CHECK(cat->footprint && cat->footprint_shell,
        "%s: the catalogue carries no footprint columns", label);

      /* Every void found is one that was carved: the selection gradient must
       * not show up as voids of its own. */
      CHECK(cat->n_voids == N_INNER || cat->n_voids == N_INNER + 1,
        "%s: found %llu voids, expected the %d inner ones and perhaps the edge "
        "one",
        label, (unsigned long long)cat->n_voids, N_INNER);

      for (int h = 0; h < N_INNER; h++) {
        double d;
        const int64_t i = nearest(cat, &inner[h], &d);
        CHECK(i >= 0 && d <= 2.0 * CELL,
          "%s: inner hole %d not recovered (nearest void %.1f away)", label, h,
          d);
        if (i < 0 || d > 2.0 * CELL)
          continue;

        const double r = (double)cat->radii[i];
        CHECK(r >= 0.9 * inner[h].r && r <= 1.5 * inner[h].r,
          "%s: inner hole %d has r = %.2f, expected within [%.1f, %.1f]", label,
          h, r, 0.9 * inner[h].r, 1.5 * inner[h].r);

        if (cat->footprint) {
          CHECK(cat->footprint[i] == 1.0f && cat->footprint_shell[i] > 0.99f,
            "%s: inner hole %d is fully observed but reads %.3f / %.3f", label, h,
            (double)cat->footprint[i], (double)cat->footprint_shell[i]);
        }
      }

      /* The edge void, if it was kept, is centred on it and reports that part
       * of it was never observed. */
      for (uint64_t i = 0; i < cat->n_voids && cat->footprint; i++) {
        const sif_real f = cat->footprint[i], fs = cat->footprint_shell[i];
        CHECK(f >= 0.0f && f <= 1.0f && fs >= 0.0f && fs <= 1.0f,
          "%s: void %llu has footprint %.3f / %.3f, outside [0, 1]", label,
          (unsigned long long)i, (double)f, (double)fs);
      }

      /* A climb may shift the edge void by a fraction of a cell, but not run
       * it out of the footprint: unguarded it ended 15 Mpc/h out, at a
       * footprint of 0.50. */
      const int hill = (settings[k].opt & SIF__FINDER_REFINE_MASK) ==
                       SIF_FINDER_REFINE_HILL;
      const double edge_tol = (hill ? 2.25 : 2.0) * CELL;
      double d;
      const int64_t e = nearest(cat, &edge, &d);
      if (e >= 0 && d <= edge_tol && cat->footprint) {
        printf("  edge void: r = %.2f, footprint %.3f, shell %.3f\n",
          (double)cat->radii[e], (double)cat->footprint[e],
          (double)cat->footprint_shell[e]);
        CHECK(cat->footprint[e] < 0.99f && cat->footprint[e] > 0.55f,
          "%s: the edge void reads a footprint of %.3f", label,
          (double)cat->footprint[e]);
        CHECK(cat->footprint_shell[e] < cat->footprint[e],
          "%s: the edge void's shell (%.3f) should be less observed than its "
          "sphere (%.3f)",
          label, (double)cat->footprint_shell[e], (double)cat->footprint[e]);
      } else {
        CHECK(cat->n_voids == N_INNER,
          "%s: an extra void that is not the edge one", label);
      }
    }

    /* Both grids come back as they went in, up to the FFT round trip. */
    double worst_d = 0.0, worst_r = 0.0, scale_d = 0.0, scale_r = 0.0;
    for (uint64_t c = 0; c < cells; c++) {
      worst_d =
        fmax(worst_d, fabs((double)data.grid->values[c] - data_before[c]));
      worst_r =
        fmax(worst_r, fabs((double)rand.grid->values[c] - rand_before[c]));
      scale_d = fmax(scale_d, fabs((double)data_before[c]));
      scale_r = fmax(scale_r, fabs((double)rand_before[c]));
    }
    CHECK(worst_d <= 1e-3 * scale_d && worst_r <= 1e-3 * scale_r,
      "%s: grids not restored (worst drift %.3g of %.3g, %.3g of %.3g)", label,
      worst_d, scale_d, worst_r, scale_r);

    sif_catalogue_free(cat);
  }
  label = case_label;
  free(data_before);
  free(rand_before);
  release(&data);
  release(&rand);
  free(dx);
  free(dy);
  free(dz);
  free(rx);
  free(ry);
  free(rz);
  printf("  ok\n");
}

/*
 * Weights on both sides. Data weighing 2 and randoms weighing 0.5 scale alpha
 * by exactly 4 and every sum the finder compares by a power of two, so the
 * weighted run has to reproduce the unweighted one bit for bit -- footprint
 * included. That is what says the weights reach the grid stage, the
 * normalisation and both histograms, and that nothing was left counting.
 */
static void run_weights(void) {
  printf("weights\n");

  sif_real* dx = malloc(N_DATA * sizeof(sif_real));
  sif_real* dy = malloc(N_DATA * sizeof(sif_real));
  sif_real* dz = malloc(N_DATA * sizeof(sif_real));
  sif_real* rx = malloc(N_RANDOMS * sizeof(sif_real));
  sif_real* ry = malloc(N_RANDOMS * sizeof(sif_real));
  sif_real* rz = malloc(N_RANDOMS * sizeof(sif_real));

  rng_state = 0x243F6A8885A308D3ULL;
  draw(dx, dy, dz, N_DATA, 1, 1, 0.0f);
  draw(rx, ry, rz, N_RANDOMS, 1, 0, 0.0f);

  sif_catalogue_t* cat[2] = {NULL, NULL};
  for (int weighted = 0; weighted < 2; weighted++) {
    tracers_t data = build_weighted(dx, dy, dz, N_DATA, weighted ? 2.0f : 0.0f);
    tracers_t rand =
      build_weighted(rx, ry, rz, N_RANDOMS, weighted ? 0.5f : 0.0f);
    cat[weighted] =
      sif_finder_exodus_survey_raw(data.grid, rand.grid, data.mesh, rand.mesh,
        NULL, radii, n_radii, -0.7f, 0.0f, SIF_DEFAULT, NULL);
    release(&data);
    release(&rand);
  }

  CHECK(cat[0] && cat[1], "a run returned NULL");
  if (cat[0] && cat[1]) {
    CHECK(cat[0]->n_voids == cat[1]->n_voids,
      "weighted run found %llu voids, unweighted %llu",
      (unsigned long long)cat[1]->n_voids, (unsigned long long)cat[0]->n_voids);

    int differ = 0;
    for (uint64_t i = 0; i < cat[0]->n_voids && i < cat[1]->n_voids; i++) {
      differ += cat[0]->cx[i] != cat[1]->cx[i] ||
                cat[0]->cy[i] != cat[1]->cy[i] ||
                cat[0]->cz[i] != cat[1]->cz[i] ||
                cat[0]->radii[i] != cat[1]->radii[i] ||
                cat[0]->footprint[i] != cat[1]->footprint[i] ||
                cat[0]->footprint_shell[i] != cat[1]->footprint_shell[i];
    }
    CHECK(differ == 0,
      "%d voids differ between the weighted and unweighted "
      "runs",
      differ);
  }

  sif_catalogue_free(cat[0]);
  sif_catalogue_free(cat[1]);
  free(dx);
  free(dy);
  free(dz);
  free(rx);
  free(ry);
  free(rz);
  printf("  ok\n");
}

/*
 * The workflow a caller actually runs: a survey in its own frame, nowhere near
 * a box, placed by sif_finder_exodus_survey_box(), moved in with
 * sif_field_translate(), and its voids moved back with
 * sif_catalogue_translate(). They have to come out where the holes are in the
 * caller's frame.
 */
/* Bit for bit, footprints included where both carry them. */
static void same_voids(
  const char* label, const sif_catalogue_t* got, const sif_catalogue_t* ref) {

  CHECK(got && ref, "%s: a run returned NULL", label);
  if (!got || !ref)
    return;
  CHECK(got->n_voids == ref->n_voids, "%s: %llu voids, reference has %llu",
    label, (unsigned long long)got->n_voids, (unsigned long long)ref->n_voids);
  if (got->n_voids != ref->n_voids)
    return;

  const int footprints = got->footprint && ref->footprint;
  for (uint64_t i = 0; i < got->n_voids; i++) {
    CHECK(
      got->cx[i] == ref->cx[i] && got->cy[i] == ref->cy[i] &&
        got->cz[i] == ref->cz[i] && got->radii[i] == ref->radii[i] &&
        (!footprints || (got->footprint[i] == ref->footprint[i] &&
                          got->footprint_shell[i] == ref->footprint_shell[i])),
      "%s: void %llu is (%g, %g, %g; r=%.6f), reference (%g, %g, %g; "
      "r=%.6f)",
      label, (unsigned long long)i, (double)got->cx[i], (double)got->cy[i],
      (double)got->cz[i], (double)got->radii[i], (double)ref->cx[i],
      (double)ref->cy[i], (double)ref->cz[i], (double)ref->radii[i]);
  }
}

static void run_workflow(void) {
  printf("box helper and translation\n");

  /* A frame far from the origin and from any box, on every axis. */
  const double frame[3] = {-3000.5, 1250.25, 7000.0};

  sif_real* dx = malloc(N_DATA * sizeof(sif_real));
  sif_real* dy = malloc(N_DATA * sizeof(sif_real));
  sif_real* dz = malloc(N_DATA * sizeof(sif_real));
  sif_real* rx = malloc(N_RANDOMS * sizeof(sif_real));
  sif_real* ry = malloc(N_RANDOMS * sizeof(sif_real));
  sif_real* rz = malloc(N_RANDOMS * sizeof(sif_real));

  rng_state = 0x243F6A8885A308D3ULL;
  draw(dx, dy, dz, N_DATA, 0, 1, 0.0f);
  draw(rx, ry, rz, N_RANDOMS, 0, 0, 0.0f);
  for (uint64_t i = 0; i < N_DATA; i++) {
    dx[i] += (sif_real)frame[0];
    dy[i] += (sif_real)frame[1];
    dz[i] += (sif_real)frame[2];
  }
  for (uint64_t i = 0; i < N_RANDOMS; i++) {
    rx[i] += (sif_real)frame[0];
    ry[i] += (sif_real)frame[1];
    rz[i] += (sif_real)frame[2];
  }

  sif_field_t* fd = sif_field_alloc(N_DATA);
  CHECK(sif_field_assign_positions(fd, dx, dy, dz) == SIF_OK,
    "sif_field_assign_positions failed");
  sif_field_t* fr = sif_field_alloc(N_RANDOMS);
  CHECK(sif_field_assign_positions(fr, rx, ry, rz) == SIF_OK,
    "sif_field_assign_positions failed");

  sif_real offset[3], box = 0.0f;
  CHECK(sif_finder_exodus_survey_box(
          fd, fr, radii, n_radii, offset, &box) == SIF_OK,
    "the box helper failed");

  CHECK(sif_field_translate(fd, offset) == SIF_OK &&
          sif_field_translate(fr, offset) == SIF_OK,
    "translation failed");

  sif_grid_t* gd = sif_grid_alloc(N_GRID, box);
  sif_grid_t* gr = sif_grid_alloc(N_GRID, box);
  CHECK(sif_grid_assign_cic(gd, fd) == SIF_OK, "CIC assignment failed");
  CHECK(sif_grid_assign_cic(gr, fr) == SIF_OK, "CIC assignment failed");

  /* Sized for the density inside the footprint, which is what the box
   * average would badly understate: the same rule, on the count the box would
   * hold if it were filled at that density. */
  const double foot_vol = (4.0 / 3.0) * 3.14159265358979 * pow(FOOT_R, 3);
  const double box_vol = (double)box * (double)box * (double)box;
  const uint32_t cells_d =
    sif_finder_suggest_mesh_cells(N_DATA, box, radii[0], (sif_real)foot_vol);
  const uint32_t cells_r =
    sif_finder_suggest_mesh_cells(N_RANDOMS, box, radii[0], (sif_real)foot_vol);

  const uint32_t by_hand = sif_finder_suggest_mesh_cells(
    (uint64_t)(N_RANDOMS * box_vol / foot_vol), box, radii[0], 0);
  CHECK(cells_r > 0 && cells_r == by_hand,
    "survey mesh sizing: %u cells, against %u from the filled-box count",
    cells_r, by_hand);
  CHECK(cells_d > 0 && cells_d <= cells_r,
    "survey mesh sizing: the data (%u cells) are sparser than the randoms "
    "(%u cells)",
    cells_d, cells_r);

  const uint32_t box_average =
    sif_finder_suggest_mesh_cells(N_RANDOMS, box, radii[0], 0);
  printf("  mesh cells: data %u, randoms %u (box average %u)\n", cells_d,
    cells_r, box_average);
  CHECK(cells_r > box_average,
    "survey mesh sizing is no finer than the box average's");

  /* What it refuses: no tracers, a volume that is not one, and a search
   * sphere wider than the box. */
  CHECK(
    sif_finder_suggest_mesh_cells(0, box, radii[0], (sif_real)foot_vol) == 0,
    "mesh sizing accepted no tracers");
  CHECK(
    sif_finder_suggest_mesh_cells(N_DATA, box, radii[0], -1.0f) == 0 &&
      sif_finder_suggest_mesh_cells(N_DATA, box, radii[0], (sif_real)NAN) == 0,
    "mesh sizing accepted a negative or NaN volume");
  CHECK(sif_finder_suggest_mesh_cells(
          N_DATA, box, 2.0f * box, (sif_real)foot_vol) == 0,
    "mesh sizing accepted a search sphere wider than the box");

  sif_chain_mesh_t* md =
    sif_chain_mesh_alloc(cells_d, box, fd, SIF_MESH_DROP_INDICES);
  sif_chain_mesh_t* mr =
    sif_chain_mesh_alloc(cells_r, box, fr, SIF_MESH_DROP_INDICES);

  /* Every run below is compared bit for bit with another, so each starts
   * from grids built afresh: the ones a finder hands back are restored to
   * float precision, not to the bit, and centres between the nodes follow
   * the field's last bits. */
#define REGRID()                                                               \
  CHECK(sif_grid_assign_cic(gd, fd) == SIF_OK &&                               \
          sif_grid_assign_cic(gr, fr) == SIF_OK,                               \
    "rebuilding the grids failed")

  /* Given the offset, the finder hands the voids back in the caller's
   * frame. */
  sif_catalogue_t* cat = sif_finder_exodus_survey_raw(
    gd, gr, md, mr, offset, radii, n_radii, -0.7f, 0.0f, SIF_DEFAULT, NULL);
  CHECK(cat != NULL, "the finder refused the box the helper chose");

  if (cat) {
    const double cell = (double)box / N_GRID;
    for (int h = 0; h < N_INNER; h++) {
      const hole_t in_frame = {inner[h].x + frame[0], inner[h].y + frame[1],
        inner[h].z + frame[2], inner[h].r};
      double d;
      const int64_t i = nearest(cat, &in_frame, &d);
      CHECK(i >= 0 && d <= 2.0 * cell,
        "inner hole %d not found in the caller's frame (nearest %.1f away)", h,
        d);
      if (i >= 0 && d <= 2.0 * cell)
        CHECK(cat->radii[i] >= 0.9 * inner[h].r &&
                cat->radii[i] <= 1.5 * inner[h].r && cat->footprint[i] > 0.99f,
          "inner hole %d: r = %.2f, footprint %.3f", h, (double)cat->radii[i],
          (double)cat->footprint[i]);
    }
  }

  /* The errors of the radii, and the same from the catalogue handed back but
   * for the rounding of its centres. */
  sif_catalogue_t* again = sif_catalogue_alloc(8);
  for (uint64_t i = 0; cat && again && i < cat->n_voids; i++)
    CHECK(sif_catalogue_append(
            again, cat->cx[i], cat->cy[i], cat->cz[i], cat->radii[i]) == SIF_OK,
      "append failed");
  CHECK(
    again && sif_radii_errors_survey(again, md, mr, offset, -0.7f) == SIF_OK,
    "sif_radii_errors_survey() refused the finder's own catalogue");
  uint64_t n_apart = 0;
  for (uint64_t i = 0; cat && cat->radii_errors && again &&
                       again->radii_errors && i < cat->n_voids;
    i++)
    n_apart +=
      !(cat->radii_errors[i] > 0.0f) ||
      fabs((double)again->radii_errors[i] / cat->radii_errors[i] - 1) > 0.01;
  CHECK(cat && cat->radii_errors && 10 * n_apart <= cat->n_voids,
    "%" PRIu64 " errors of the radii differ from the finder's", n_apart);
  CHECK(
    sif_radii_errors_survey(again, md, NULL, offset, -0.7f) == SIF_ERR_INVALID,
    "NULL randoms accepted");
  sif_catalogue_free(again);

  /* A checkpoint keeps the voids in the box, with the offset, and the reader
   * takes them back out; a resumed run, and one extended from the larger
   * rungs' voids, give the uninterrupted catalogue in the caller's frame. */
  const char* path = "test_survey.ckpt";
  unlink(path);
  const sif_option none = SIF_FINDER_NO_CHECKPOINT;
  const uint32_t split = 2;
  REGRID();
  sif_catalogue_t* head = sif_finder_exodus_survey_raw(
    gd, gr, md, mr, offset, radii, split, -0.7f, 0.0f, none, NULL);

  sif__exodus_halt_after_set(split);
  const sif_finder_exodus_extras_t named = {.checkpoint = path};
  REGRID();
  sif_catalogue_t* halted = sif_finder_exodus_survey_raw(
    gd, gr, md, mr, offset, radii, n_radii, -0.7f, 0.0f, SIF_DEFAULT, &named);
  sif__exodus_halt_after_set(0);
  CHECK(!halted, "the halted survey run returned a catalogue");
  sif_catalogue_free(halted);

  sif_finder_exodus_checkpoint_t h;
  sif_catalogue_t* saved = sif_finder_exodus_checkpoint_read(path, &h);
  CHECK(saved && head && h.is_survey == 1 && h.next_rung == split &&
          (sif_real)h.offset[0] == offset[0],
    "survey checkpoint header: survey %u, %u rungs, offset %g", h.is_survey,
    h.next_rung, h.offset[0]);
  same_voids("survey checkpoint, read back", saved, head);
  sif_catalogue_free(saved);

  REGRID();
  sif_catalogue_t* resumed = sif_finder_exodus_survey_raw(
    gd, gr, md, mr, offset, radii, n_radii, -0.7f, 0.0f, SIF_DEFAULT, &named);
  same_voids("survey, resumed", resumed, cat);
  sif_catalogue_free(resumed);
  CHECK(access(path, F_OK) != 0, "survey run left its checkpoint");

  const sif_finder_exodus_extras_t extend = {.prior = head};
  REGRID();
  sif_catalogue_t* extended = sif_finder_exodus_survey_raw(gd, gr, md, mr,
    offset, radii + split, n_radii - split, -0.7f, 0.0f, none, &extend);
  same_voids("survey, extended", extended, cat);
  sif_catalogue_free(extended);
  sif_catalogue_free(head);

  /* The variant entry point: excursion-set is the run above, and
   * lagrangian-excursion-set lets more voids in. */
  REGRID();
  sif_catalogue_t* preset = sif_finder_exodus_survey(gd, gr, md, mr, offset,
    radii, n_radii, -0.7f, SIF_EXODUS_EXCURSION_SET, NULL);
  same_voids("survey, excursion-set", preset, cat);
  sif_catalogue_free(preset);
  REGRID();
  preset = sif_finder_exodus_survey(gd, gr, md, mr, offset, radii, n_radii,
    -0.7f, SIF_EXODUS_LAGRANGIAN_EXCURSION_SET, NULL);
  CHECK(preset && preset->n_voids >= cat->n_voids,
    "survey, lagrangian-excursion-set: %" PRIu64 " voids against %" PRIu64,
    preset ? preset->n_voids : 0, cat->n_voids);
  sif_catalogue_free(preset);

#undef REGRID
  sif_catalogue_free(cat);
  sif_chain_mesh_free(md);
  sif_chain_mesh_free(mr);
  sif_field_free(fd);
  sif_field_free(fr);
  sif_grid_free(gd);
  sif_grid_free(gr);
  free(dx);
  free(dy);
  free(dz);
  free(rx);
  free(ry);
  free(rz);
  printf("  ok\n");
}

/*
 * The box sif_finder_exodus_survey_box() sizes has to leave the padding the
 * finder asks for around the data too, not only around the randoms: a sparse
 * random catalogue samples the edge of the footprint less finely, and a galaxy
 * past the outermost random would otherwise land in the padding.
 */
static void run_survey_box(void) {
  printf("survey box\n");

  const uint64_t n = 20000;
  sif_real* x = malloc(n * sizeof(sif_real));
  sif_real* y = malloc(n * sizeof(sif_real));
  sif_real* z = malloc(n * sizeof(sif_real));
  sif_real* rx = malloc(4 * n * sizeof(sif_real));
  sif_real* ry = malloc(4 * n * sizeof(sif_real));
  sif_real* rz = malloc(4 * n * sizeof(sif_real));

  rng_state = 0x2545F4914F6CDD1DULL;
  draw(x, y, z, n, 0, 0, 0.0f);
  draw(rx, ry, rz, 4 * n, 0, 0, 0.0f);

  /* One galaxy 10 past the randoms on the low side of x. */
  sif_real r_lo = rx[0];
  for (uint64_t i = 1; i < 4 * n; i++)
    r_lo = SIF_REAL_MIN(r_lo, rx[i]);
  x[0] = r_lo - 10.0f;

  sif_field_t* fd = sif_field_alloc(n);
  CHECK(sif_field_assign_positions(fd, x, y, z) == SIF_OK,
    "sif_field_assign_positions failed");
  sif_field_t* fr = sif_field_alloc(4 * n);
  CHECK(sif_field_assign_positions(fr, rx, ry, rz) == SIF_OK,
    "sif_field_assign_positions failed");

  /* The padding survey_check_margin() asks for, with mesh cells no larger
   * than the search sphere, the default search factor, and grid cells as
   * large as the box allows for: the smallest radius. */
  sif_real r_min = radii[0], r_max = radii[0];
  for (uint32_t i = 1; i < n_radii; i++) {
    r_min = SIF_REAL_MIN(r_min, radii[i]);
    r_max = SIF_REAL_MAX(r_max, radii[i]);
  }
  const sif_real margin =
    r_max + SIF_REAL_MAX(0.5f * r_max, 3.0f * r_min) + r_min;

  sif_real offset[3], box = 0.0f;
  CHECK(sif_finder_exodus_survey_box(
          fd, fr, radii, n_radii, offset, &box) == SIF_OK,
    "the box helper failed on data and randoms");
  CHECK(x[0] + offset[0] >= margin,
    "the box should pad the outlier, which is past every random (%g, margin "
    "%g)",
    (double)(x[0] + offset[0]), (double)margin);

  /* The data are required, and a coordinate that is not a number is
   * refused, not skipped. */
  sif_error_clear();
  CHECK(sif_finder_exodus_survey_box(NULL, fr, radii, n_radii,
          offset, &box) == SIF_ERR_INVALID &&
          error_has("data: NULL"),
    "no data should be refused: '%s'", sif_error_message());
  const sif_real keep = fd->y[1];
  fd->y[1] = NAN;
  CHECK(sif_finder_exodus_survey_box(
          fd, fr, radii, n_radii, offset, &box) == SIF_ERR_INVALID,
    "a NaN in the data should be refused");
  fd->y[1] = keep;

  /* A grid coarser than the box allows for: the finder refuses it, and says
   * that is why. */
  CHECK(sif_field_translate(fd, offset) == SIF_OK &&
          sif_field_translate(fr, offset) == SIF_OK,
    "translation failed");
  const uint32_t coarse = (uint32_t)(box / (1.25f * r_min));
  sif_grid_t* gd = sif_grid_alloc(coarse, box);
  sif_grid_t* gr = sif_grid_alloc(coarse, box);
  CHECK(gd && gr && sif_grid_assign_cic(gd, fd) == SIF_OK &&
          sif_grid_assign_cic(gr, fr) == SIF_OK,
    "CIC assignment failed");
  sif_chain_mesh_t* md =
    sif_chain_mesh_alloc(sif_finder_suggest_mesh_cells(n, box, r_max, 0), box,
      fd, SIF_MESH_DROP_INDICES);
  sif_chain_mesh_t* mr =
    sif_chain_mesh_alloc(sif_finder_suggest_mesh_cells(4 * n, box, r_max, 0),
      box, fr, SIF_MESH_DROP_INDICES);
  sif_error_clear();
  sif_catalogue_t* cat = md && mr
                           ? sif_finder_exodus_survey_raw(gd, gr, md, mr,
                               offset, radii, n_radii, -0.7f, 0.0f, 0, NULL)
                           : NULL;
  CHECK(!cat && error_has("survey_box allows for grid cells up to the "
                          "smallest radius"),
    "a grid of %g cells should be refused as too coarse: '%s'",
    (double)(box / coarse), sif_error_message());
  sif_catalogue_free(cat);
  sif_chain_mesh_free(md);
  sif_chain_mesh_free(mr);
  sif_grid_free(gd);
  sif_grid_free(gr);

  sif_field_free(fd);
  sif_field_free(fr);
  free(x);
  free(y);
  free(z);
  free(rx);
  free(ry);
  free(rz);
  printf("  ok\n");
}

static void run_refusals(void) {
  printf("refusals\n");

  const uint64_t n = 20000;
  sif_real* x = malloc(n * sizeof(sif_real));
  sif_real* y = malloc(n * sizeof(sif_real));
  sif_real* z = malloc(n * sizeof(sif_real));
  sif_real* rx = malloc(4 * n * sizeof(sif_real));
  sif_real* ry = malloc(4 * n * sizeof(sif_real));
  sif_real* rz = malloc(4 * n * sizeof(sif_real));

  /* Shifted down by 50: the footprint then reaches to 10 from the faces, far
   * inside the padding the largest search sphere needs. */
  rng_state = 0x9E3779B97F4A7C15ULL;
  draw(x, y, z, n, 0, 0, -50.0f);
  draw(rx, ry, rz, 4 * n, 0, 0, -50.0f);

  tracers_t data = build(x, y, z, n);
  tracers_t rand = build(rx, ry, rz, 4 * n);

  sif_error_clear();
  CHECK(sif_finder_exodus_survey_raw(data.grid, rand.grid, data.mesh, rand.mesh,
          NULL, radii, n_radii, -0.7f, 0.0f, SIF_DEFAULT, NULL) == NULL,
    "a survey without padding should be refused");
  CHECK(error_has("randoms: span [") && error_has("of padding on every side") &&
          sif_error_status() == SIF_ERR_INVALID,
    "no padding: '%s'", sif_error_message());

  /* A grid already turned into a contrast against the box mean. */
  CHECK(sif_grid_to_density_contrast(data.grid) == SIF_OK,
    "density contrast failed");
  sif_error_clear();
  CHECK(sif_finder_exodus_survey_raw(data.grid, rand.grid, data.mesh, rand.mesh,
          NULL, radii, n_radii, -0.7f, 0.0f, SIF_DEFAULT, NULL) == NULL,
    "a density contrast should be refused as the data grid");
  CHECK(error_has("data grid: holds a density contrast"), "contrast: '%s'",
    sif_error_message());

  sif_error_clear();
  CHECK(sif_finder_exodus_survey_raw(data.grid, rand.grid, data.mesh, NULL,
          NULL, radii, n_radii, -0.7f, 0.0f, SIF_DEFAULT, NULL) == NULL,
    "a missing random mesh should be refused");
  CHECK(error_has("random mesh: NULL"), "no mesh: '%s'", sif_error_message());

  const sif_real bad_offset[3] = {0.0f, (sif_real)NAN, 0.0f};
  sif_error_clear();
  CHECK(sif_finder_exodus_survey_raw(data.grid, rand.grid, data.mesh, rand.mesh,
          bad_offset, radii, n_radii, -0.7f, 0.0f, SIF_DEFAULT, NULL) == NULL &&
          error_has("offset[1]: nan, expected finite"),
    "an offset that is not finite should be refused: '%s'",
    sif_error_message());

  release(&data);
  release(&rand);
  free(x);
  free(y);
  free(z);
  free(rx);
  free(ry);
  free(rz);
  printf("  ok\n");
}

/*
 * save_memory in a survey, where both grids go to disk: the catalogue, its
 * footprint and the two grids handed back are those of a run without it, bit
 * for bit.
 */
static void run_save_memory(void) {
  printf("save_memory\n");

  sif_real* dx = malloc(N_DATA * sizeof(sif_real));
  sif_real* dy = malloc(N_DATA * sizeof(sif_real));
  sif_real* dz = malloc(N_DATA * sizeof(sif_real));
  sif_real* rx = malloc(N_RANDOMS * sizeof(sif_real));
  sif_real* ry = malloc(N_RANDOMS * sizeof(sif_real));
  sif_real* rz = malloc(N_RANDOMS * sizeof(sif_real));
  rng_state = 0x243F6A8885A308D3ULL;
  draw(dx, dy, dz, N_DATA, 1, 1, 0.0f);
  draw(rx, ry, rz, N_RANDOMS, 1, 0, 0.0f);
  tracers_t data = build(dx, dy, dz, N_DATA);
  tracers_t rand = build(rx, ry, rz, N_RANDOMS);

  const char* scratch = "test_survey_scratch";
  CHECK(sif_setting_set("scratch_directory", scratch) == SIF_OK,
    "pointing scratch_directory at the test failed");

  /* Both runs start from the grids as built: one handed back has been
   * through a transform and back. */
  const size_t bytes = data.grid->total_cells * sizeof(sif_real);
  sif_real* data_in = malloc(bytes);
  sif_real* rand_in = malloc(bytes);
  sif_real* data_ref = malloc(bytes);
  sif_real* rand_ref = malloc(bytes);
  memcpy(data_in, data.grid->values, bytes);
  memcpy(rand_in, rand.grid->values, bytes);

  sif_catalogue_t* ref =
    sif_finder_exodus_survey_raw(data.grid, rand.grid, data.mesh, rand.mesh,
      NULL, radii, n_radii, -0.7f, 0.0f, SIF_FINDER_NO_CHECKPOINT, NULL);
  memcpy(data_ref, data.grid->values, bytes);
  memcpy(rand_ref, rand.grid->values, bytes);

  memcpy(data.grid->values, data_in, bytes);
  memcpy(rand.grid->values, rand_in, bytes);
  const sif_finder_exodus_extras_t lean = {.save_memory = 1};
  sif_catalogue_t* cat =
    sif_finder_exodus_survey_raw(data.grid, rand.grid, data.mesh, rand.mesh,
      NULL, radii, n_radii, -0.7f, 0.0f, SIF_FINDER_NO_CHECKPOINT, &lean);

  CHECK(ref && cat && ref->n_voids > 0, "a survey run found nothing");
  if (ref && cat) {
    int same = ref->n_voids == cat->n_voids;
    for (uint64_t i = 0; same && i < ref->n_voids; i++)
      same = ref->cx[i] == cat->cx[i] && ref->cy[i] == cat->cy[i] &&
             ref->cz[i] == cat->cz[i] && ref->radii[i] == cat->radii[i] &&
             ref->footprint[i] == cat->footprint[i] &&
             ref->footprint_shell[i] == cat->footprint_shell[i];
    CHECK(same, "the catalogue differs from a run without save_memory");
  }
  CHECK(memcmp(data_ref, data.grid->values, bytes) == 0,
    "the data grid handed back differs from a run without save_memory");
  CHECK(memcmp(rand_ref, rand.grid->values, bytes) == 0,
    "the random grid handed back differs from a run without save_memory");
  CHECK(rmdir(scratch) == 0, "the scratch directory was left non-empty");

  CHECK(sif_setting_set("scratch_directory", NULL) == SIF_OK,
    "clearing the scratch_directory override failed");
  sif_catalogue_free(ref);
  sif_catalogue_free(cat);
  free(data_in);
  free(rand_in);
  free(data_ref);
  free(rand_ref);
  release(&data);
  release(&rand);
  free(dx);
  free(dy);
  free(dz);
  free(rx);
  free(ry);
  free(rz);
  printf("  ok\n");
}

int main(void) {
  if (test_configure("warning", true) != 0) {
    return 1;
  }

  run_case("uniform selection", 0, N_RANDOMS);
#if !SIF_TEST_INSTRUMENTED
  run_case("radial selection", 1, N_RANDOMS);
  run_case("sparse randoms", 0, N_SPARSE);
  run_weights();
#endif
  run_workflow();
  run_survey_box();
  run_refusals();
  run_save_memory();

  printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures,
    failures == 1 ? "" : "s");

  sif_system_finalise();
  return failures != 0;
}
