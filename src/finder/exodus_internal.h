/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file exodus_internal.h
 * @brief What the three parts of the exodus finder share: the driver
 * (exodus_finder.c), the radius rescaling (exodus_rescale.c) and the survey
 * geometry (exodus_survey.c). Private to the library.
 */

#ifndef SIF__FINDER_EXODUS_INTERNAL_H
#define SIF__FINDER_EXODUS_INTERNAL_H

#include <stdint.h>

#include "sif/core/macros.h"
#include "sif/finder/exodus_finder.h"
#include "sif/structures/bitmask.h"
#include "sif/structures/catalogue.h"
#include "sif/structures/chain_mesh.h"
#include "sif/structures/grid.h"

/*
 * Floor on the rescaled radius, as a fraction of the rung that found the void.
 * Fixed, so that a catalogue depends only on the grid, the radius ladder and
 * the threshold.
 *
 * At 1 it coincides with the detection limit rather than sitting below it. A
 * void of geometric size p registers at rung R only once p >= |t|^(1/3) R, and
 * its crossing radius is p * |t|^(-1/3) -- so a cell is a candidate at R
 * exactly when its crossing radius is at least R. A rung can therefore never
 * legitimately return less than it, and any floor under R fences off a range
 * that only measurement error can reach: a top-hat evaluated on a grid whose
 * cells are not small against R reads a little too deep, and the tracers then
 * decline to support the radius the grid implied.
 *
 * Rejecting those costs nothing, because the same void meets the next rung
 * down with a crossing radius comfortably inside its own bracket, and gets a
 * centre smoothed at its own scale into the bargain. What it buys is that a
 * radius in the catalogue is never one the grid and the tracers disagreed
 * about.
 *
 * The enclosed-density condition is the only thing that decides a radius;
 * nothing here or below asks how the tracers inside are arranged.
 */
#define RMIN_FACTOR 1.00f

/*
 * Refinement window.
 *
 * The histogram keeps counts, not distances, so the exact radius has to be
 * recovered from particles once the walk reaches the bin that holds it. A bin
 * is a far thinner shell than a mesh cell -- at r = 40 it is about 1/256 of
 * one -- so recovering it means visiting every cell the shell passes through
 * and recomputing every distance in them, then keeping the handful that landed
 * in the bin. Measured, that is 68k distances computed to keep 141.
 *
 * Adjacent bins are adjacent shells, so consecutive recoveries repeat almost
 * exactly the same traversal. Resolving a window of W neighbouring bins in one
 * pass therefore costs what resolving one costs -- W bins together are still
 * thinner than a cell, so the same cells are visited either way -- and spares
 * the repeats. Measured, it takes the recoveries per scan from 4.0 to 1.0.
 *
 * W is not a constant: the bin count adapts to the expected occupancy, bins are
 * uniform in d^2 so their radial thickness varies with d, and the annulus
 * geometry changes with every smoothing radius. What W has to cover is how many
 * bins the walk spans before it finds its answer, which is measured directly --
 * every successful scan reports its span -- and W is then set to a multiple of
 * the mean.
 *
 * Widening past that buys nothing and starts costing: the collected buffer
 * grows with W and has to be sorted, and eventually the window does get thick
 * enough to pull in extra cells.
 */
#define RESOLVE_MARGIN  2u /* W = margin x mean span */
#define RESOLVE_MIN     1u
#define RESOLVE_MAX     64u
#define RESOLVE_INITIAL 8u

/* A distance collected by the refinement on a weighted mesh, with the weight
 * that has to leave the enclosed total when the walk passes it. */
typedef struct {
  sif_real d2;
  sif_real w;
} refine_pair_t;

/*
 * A weighted mesh swaps both buffers for their weighted twins: the histogram
 * holds weight per bin instead of tracers per bin, and the refinement keeps
 * each distance's weight beside it. Only the pair a run needs is allocated, so
 * an unweighted run holds exactly what it always has.
 */
typedef struct {
  uint32_t* bins;        /* unweighted: tracers per bin */
  double* wbins;         /* weighted: weight per bin */
  double* rbins;         /* survey: random weight per bin, beside wbins */
  sif_real* refine;      /* unweighted: squared distances */
  refine_pair_t* pairs;  /* weighted: squared distances and their weights */
  uint32_t refine_count; /* entries in whichever of the two is in use */
  uint32_t refine_capacity;

  /* How far down the bins the walk had to reach before the answer turned up,
   * summed over the scans that found one. This is what sizes the refinement
   * window; see RESOLVE_* below. Accumulated per thread and folded in during
   * the sequential commit, so no synchronisation is needed. */
  uint64_t span_sum;
  uint64_t span_count;

  /* SIF_FINDER_REFINE_HILL: the shell a centre climbs over, as positions
   * relative to the centre it was gathered around, and their distances from
   * it. Allocated on first use. */
  sif_real *ox, *oy, *oz, *od; /* the store, grouped by radial bin */
  sif_real *tx, *ty, *tz, *td; /* the store being built */
  uint32_t* obin;              /* bin starts, n_bins + 1 of them */
  uint32_t obin_capacity;
  uint32_t opt_count;    /* tracers in the store */
  uint32_t opt_building; /* tracers in the building buffers */
  uint32_t opt_capacity; /* of each of the eight buffers */
} radial_scratch_t;

/* --- Mesh traversal template --- */

typedef struct {
  int32_t* dx;
  int32_t* dy;
  int32_t* dz;
  uint8_t* type;
  /* Squared distance bounds of the cell relative to the query centre. Kept so
   * the refinement pass can drop every cell that cannot reach into the bin it
   * is resolving, which turns that pass from a sphere scan into a shell scan.
   */
  sif_real* min_d2;
  sif_real* max_d2;
  uint32_t count;
} mesh_template_t;

/* --- Radius rescaling --- */

/*
 * Everything a mesh traversal needs to turn a template entry into a particle
 * range. Both passes of the rescaling go through it, so they cannot disagree
 * about which particles a cell holds or which periodic image they are measured
 * against.
 */
typedef struct {
  const sif_chain_mesh_t* mesh;
  const mesh_template_t* tpl;
  sif_real cx, cy, cz;
  int32_t centre_ix, centre_iy, centre_iz;
  int32_t n_cells;
  sif_real box_length;
} mesh_query_t;

/*
 * Why a rescaling produced no radius.
 *
 * The failures are not variations on one theme, and a bare count of them says
 * nothing about what to change. A crossing below the rung is a void smaller
 * than this rung can express; a search sphere still underdense at its outer
 * edge holds one larger than the rung can reach. Those two ask for opposite
 * corrections to the radius ladder -- extend it down, extend it up -- so they
 * are counted apart.
 */
typedef enum {
  RESCALE_OK = 0,
  RESCALE_EMPTY,         /* not one tracer inside r_search */
  RESCALE_BEYOND_SEARCH, /* still underdense out at r_search */
  RESCALE_BELOW_RUNG,    /* the crossing lies below the rung itself */
  RESCALE_DEGENERATE,    /* r_search <= rmin, so there is no annulus */
  RESCALE_ALLOC,         /* the refinement buffer could not grow */
  RESCALE_NO_RANDOMS,    /* survey: no randoms inside r_search at all */
  RESCALE_N_REASONS
} rescale_reason_t;

/* Buckets of the r/R histogram; see RESCALE_BUCKET_EDGE. */
#define RESCALE_N_BUCKETS 6

/* What every rescaling at one rung did, successes and failures alike. */
typedef struct {
  uint64_t n_ok;
  uint64_t fail[RESCALE_N_REASONS];
  uint64_t bucket[RESCALE_N_BUCKETS];
  double ratio_sum;
  sif_real ratio_min;
  sif_real ratio_max;
} rescale_report_t;

/** @brief A thread's scratch, for a box run (`weighted` if the mesh is) or a
 * survey. SIF_OK or SIF_ERR_ALLOC; released with sif__exodus_scratch_free()
 * either way. */
SIF_NODISCARD int sif__exodus_scratch_init(
  radial_scratch_t* s, int weighted, int survey);
void sif__exodus_scratch_free(radial_scratch_t* s);

/** @brief The traversal of the [rmin, r_search] annulus about a centre
 * anywhere in its mesh cell. SIF_OK or SIF_ERR_ALLOC. */
SIF_NODISCARD int sif__exodus_template_build(mesh_template_t* tpl,
  uint32_t mesh_n_cells, sif_real cell_length, sif_real rmin,
  sif_real r_search);
void sif__exodus_template_free(mesh_template_t* tpl);

/* How far inside and outside the radius a climb's store reaches, as fractions
 * of it. A rung's climb template has to reach (1 + REACH) r_search. */
#define SIF__EXODUS_CLIMB_REACH    0.30f
#define SIF__EXODUS_CLIMB_HEADROOM 0.60f

/* Everything a climb needs that does not change over it. */
typedef struct exodus_climb {
  const sif_chain_mesh_t* mesh;
  const mesh_template_t* tpl;  /* the rescaling's, for full rescalings */
  const mesh_template_t* otpl; /* the climb's, for gathers; box only */
  sif_real r_search, threshold, vol_factor, rmin, K2;
  uint32_t window;
  /* A survey's: the randoms and their rescaling template, K = (1 +
   * threshold) alpha, and the observed nodes of the grid (n cells of length
   * l) a centre has to stay on. random_mesh is NULL in a box. */
  const sif_chain_mesh_t* random_mesh;
  const mesh_template_t* rtpl;
  sif_real K;
  const sif_bitmask_t* occupied;
  uint32_t grid_n;
  sif_real grid_l;
  /* The next level of the extended reach, for a void whose crossing lies past
   * this one's; NULL at the top. */
  const struct exodus_climb* ext;
} exodus_climb_t;

/**
 * @brief SIF_FINDER_REFINE_HILL: moves c to the point near it where the
 * crossing radius is largest, from the radius r0 measured there, and returns
 * the radius at that point. c stays where it is, with r0, if nothing beats r0
 * or the point lies further than OPT_CLIMB_CAP r0 away (exodus_rescale.c). -1
 * if the climb reaches a crossing past every reach it has.
 */
sif_real sif__exodus_hill(const exodus_climb_t* oc, sif_real c[3],
  sif_real r0, radial_scratch_t* s);

void sif__exodus_rescale_report_add(rescale_report_t* rep, sif_real ratio);
/** What each rescale_reason_t is called in the log. */
extern const char* const sif__exodus_rescale_reasons[RESCALE_N_REASONS];

/** How the successful rescalings' radii spread over the rung's, on one line;
 * empty for none. */
void sif__exodus_rescale_report_spread(
  const rescale_report_t* rep, char* out, size_t size);

/**
 * @brief The largest radius at which the enclosed number density is still at
 * or below (1 + threshold) times the mean, on an unweighted mesh; the weighted
 * form takes the mean weight density as `mass_factor`, and the survey form
 * measures the data against the randoms. -1 with `reason` set if there is
 * none.
 */
sif_real sif__exodus_find_radius(const sif_chain_mesh_t* mesh, sif_real cx,
  sif_real cy, sif_real cz, sif_real r_search, sif_real threshold,
  sif_real vol_factor, radial_scratch_t* scratch, sif_real rmin,
  const mesh_template_t* tpl, uint32_t window, uint8_t* reason);
sif_real sif__exodus_find_radius_weighted(const sif_chain_mesh_t* mesh,
  sif_real cx, sif_real cy, sif_real cz, sif_real r_search, sif_real threshold,
  sif_real vol_factor, sif_real mass_factor, radial_scratch_t* scratch,
  sif_real rmin, const mesh_template_t* tpl, uint32_t window, uint8_t* reason);
/**
 * @brief Whether sif__exodus_find_radius(), unweighted, would certainly return
 * a radius above sqrt(rho2), from counts alone; `closed` also asks that the
 * search sphere is not underdense out to r_search. `tpl` is the rescaling's,
 * and rho2 must be at least its core's rmin^2. 1 for proved, 0 for not
 * proved.
 */
int sif__exodus_witness(const sif_chain_mesh_t* mesh, sif_real cx, sif_real cy,
  sif_real cz, sif_real rho2, sif_real r_search, sif_real threshold,
  sif_real vol_factor, const mesh_template_t* tpl, int closed);
sif_real sif__exodus_find_radius_survey(const mesh_query_t* dq,
  const mesh_query_t* rq, sif_real r_search, sif_real K,
  radial_scratch_t* scratch, sif_real rmin, uint32_t window, uint8_t* reason);

/* The query a survey rescaling runs on one mesh. */
static inline mesh_query_t survey_query(const sif_chain_mesh_t* mesh,
  const mesh_template_t* tpl, sif_real cx, sif_real cy, sif_real cz) {

  const sif_real inv_l = 1.0f / mesh->cell_length;
  return (mesh_query_t){
    .mesh = mesh,
    .tpl = tpl,
    .cx = cx,
    .cy = cy,
    .cz = cz,
    .centre_ix = (int32_t)(cx * inv_l),
    .centre_iy = (int32_t)(cy * inv_l),
    .centre_iz = (int32_t)(cz * inv_l),
    .n_cells = (int32_t)mesh->n_cells,
    .box_length = mesh->box_length,
  };
}

/* --- Surveys --- */

/** @brief The observed grid cells, from the randoms, into `*occupied`
 * (allocated here, the caller's to free whatever is returned). SIF_OK or
 * SIF_ERR_ALLOC. */
SIF_NODISCARD int sif__exodus_survey_occupancy(sif_bitmask_t** occupied,
  const sif_chain_mesh_t* random_mesh, const sif_grid_t* grid);

/** @brief The scanned field, written over the smoothed data. */
void sif__exodus_survey_contrast(sif_real* data, const sif_real* randoms,
  const sif_bitmask_t* occupied, sif_real alpha, uint64_t n_cells_total);

/** @brief The (x, y) rows of an n^3 grid holding an occupied cell: n^2
 * flags, x-major, to free(); NULL on allocation failure. */
uint8_t* sif__exodus_survey_rows(const sif_bitmask_t* occupied, uint32_t n);

/** @brief The fraction of the sphere of radius r at c that falls on observed
 * nodes of a grid of n cells of length l, in a box of side box. */
sif_real sif__exodus_survey_sphere_footprint(const sif_bitmask_t* occupied,
  uint32_t n, sif_real l, sif_real box, const sif_real c[3], sif_real r);

/** @brief Every void's footprint, once the catalogue is final. SIF_OK or
 * SIF_ERR_ALLOC. */
SIF_NODISCARD int sif__exodus_survey_footprint(
  sif_catalogue_t* cat, const sif_bitmask_t* occupied, const sif_grid_t* grid);

/* --- Driver --- */

/** @brief A run, box or survey (a random grid and mesh given), once its
 * arguments are checked. */
sif_catalogue_t* sif__exodus_run(sif_grid_t* grid, const sif_chain_mesh_t* mesh,
  const sif_real* radii, uint32_t n_radii, sif_real threshold,
  sif_real overlap_fraction, sif_option options, sif_grid_t* random_grid,
  const sif_chain_mesh_t* random_mesh, const sif_real offset[3],
  const sif_finder_exodus_extras_t* extras);

/** @brief The argument checks a box and a survey run share, each logging
 * what it refuses: SIF_OK, SIF_ERR_INVALID or SIF_ERR_UNSUPPORTED. */
SIF_NODISCARD int sif__exodus_check_seeds(sif_option options, int survey,
  int weighted, sif_real overlap_fraction);
SIF_NODISCARD int sif__exodus_check_extras(
  const sif_finder_exodus_extras_t* extras, sif_option options,
  const sif_real offset[3], sif_real box_length);
SIF_NODISCARD int sif__exodus_check_weights(const sif_chain_mesh_t* mesh);

/** @brief The largest search radius a run over this ladder can reach. */
sif_real sif__exodus_max_search_radius(const sif_real* radii, uint32_t n_radii,
  sif_real cell_length);

/* --- SIF_FINDER_OVERLAP_MAX_VOLUME (exodus_volume.c) --- */

/* Clusters up to this many candidates are solved exactly. */
#define SIF__EXODUS_VOLUME_EXACT_MAX 24u

/** @brief What one selection saw, for the per-rung report. */
typedef struct {
  uint64_t n_clusters;  /**< Clusters of two or more colliding candidates. */
  uint64_t largest;     /**< Candidates in the largest of them. */
  uint64_t n_over_cap;  /**< Clusters past SIF__EXODUS_VOLUME_EXACT_MAX. */
  uint64_t n_swaps;     /**< Swaps made in those. */
  double volume_greedy; /**< Sum of R^3 the depth order alone keeps. */
  double volume_kept;   /**< Sum of R^3 kept. */
} sif__exodus_volume_stats_t;

/**
 * @brief Of @p n spheres that all fit beside the catalogue, the set with no
 * two colliding that holds the most volume, the sum of R^3.
 *
 * Two collide when their centres, periodic in a box of @p box, are closer
 * than @p scale times the sum of their radii: an overlap fraction of 0, on the
 * radii overlap is tested on. The spheres come in the order the candidates
 * were taken, deepest first, and of two sets of the same volume the one that
 * order prefers is kept, so that where nothing is gained the depth order's
 * choice stands. Clusters of colliding spheres are solved exactly up to
 * SIF__EXODUS_VOLUME_EXACT_MAX of them; a larger one keeps the depth order's
 * choice, then swaps a kept sphere for the set it alone blocks while that
 * gains volume.
 *
 * @param keep Receives 1 for each sphere kept and 0 for the rest.
 * @return SIF_OK, SIF_ERR_ALLOC, or SIF_ERR_INVALID for more spheres than
 * INT32_MAX.
 */
SIF_NODISCARD int sif__exodus_volume_select(const sif_real* cx,
  const sif_real* cy, const sif_real* cz, const sif_real* r, uint64_t n,
  sif_real box, sif_real scale, uint8_t* keep,
  sif__exodus_volume_stats_t* stats);

/**
 * @brief SIF_FINDER_ORDER_RADIUS: the indices 0..n-1 of the radii r, largest
 * first, equal radii in index order.
 *
 * @return SIF_OK, or SIF_ERR_ALLOC.
 */
SIF_NODISCARD int sif__exodus_radius_order(
  const sif_real* r, uint64_t n, uint64_t* order);

#endif /* SIF__FINDER_EXODUS_INTERNAL_H */
