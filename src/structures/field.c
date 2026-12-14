/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/structures/field.h"

#include "core/threads_internal.h"
#include "field_internal.h"
#include "model/cosmology_internal.h"
#include "sif/utils/align.h"
#include "sif/utils/logger.h"
#include "utils/logger_internal.h"

#include <inttypes.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define TAG "structures.field"

sif_field_t* sif_field_alloc(uint64_t n_particles) {
  sif_field_t* field = malloc(sizeof(sif_field_t));
  if (!field) {
    SIF_LOG_ERROR(
      TAG, "field: cannot allocate (%zu bytes)", sizeof(sif_field_t));
    return NULL;
  }

  field->n_particles = n_particles;
  field->state_flags = 0;
  field->units = SIF_COORDINATES_CARTESIAN;

  field->_position_block = NULL;
  field->_velocity_block = NULL;

  field->x = NULL;
  field->y = NULL;
  field->z = NULL;
  field->vx = NULL;
  field->vy = NULL;
  field->vz = NULL;

  field->weights = NULL;
  field->original_indices = NULL;

  for (int i = 0; i < 3; i++) {
    field->min_p[i] = 0.0f;
    field->max_p[i] = 0.0f;
    field->centre[i] = 0.0f;
  }
  field->half_span = 0.0f;

  return field;
}

/* Number of sif_real per cache line, used to pad each sub-array of a block. */
SIF_PURE_FUNCTION uint64_t sif_field_padded_n(uint64_t n_particles) {
  const uint64_t align_elements = SIF_CACHE_LINE / sizeof(sif_real);
  return (n_particles + align_elements - 1) & ~(align_elements - 1);
}

void sif_field_free(sif_field_t* field) {
  if (!field)
    return;

  sif_free_aligned(field->_position_block);
  sif_free_aligned(field->_velocity_block);
  sif_free_aligned(field->weights);
  sif_free_aligned(field->original_indices);

  free(field);
}

/*
 * Carves a 3 x padded_n block into three cache-line aligned views.
 */
static int field_reserve_block(uint64_t n_particles, sif_real** block,
  sif_real** a, sif_real** b, sif_real** c, const char* what) {

  const uint64_t padded_n = sif_field_padded_n(n_particles);

  const uint64_t bytes = 3 * padded_n * sizeof(sif_real);
  sif_real* fresh = sif_malloc_aligned(bytes);
  if (!fresh) {
    SIF_LOG_ERROR(TAG,
      "field: cannot allocate the %s arrays (%" PRIu64 " particles, %.2f GiB)",
      what, n_particles, SIF__GIB(bytes));
    return SIF_ERR_ALLOC;
  }

  *block = fresh;
  *a = fresh;
  *b = fresh + padded_n;
  *c = fresh + (2 * padded_n);

  return SIF_OK;
}

/* Weights are one array, not a block of three, so they get their own. */
static sif_real* field_alloc_weights(uint64_t n_particles) {
  const uint64_t bytes = n_particles * sizeof(sif_real);
  sif_real* w = sif_malloc_aligned(bytes);
  if (!w)
    SIF_LOG_ERROR(TAG,
      "field: cannot allocate the weights (%" PRIu64 " particles, %.2f GiB)",
      n_particles, SIF__GIB(bytes));
  return w;
}

int sif__field_check(const sif_field_t* field, sif__field_need_t need,
  const char* tag, const char* name) {

  if (!field) {
    SIF_LOG_ERROR(tag, "%s: NULL", name);
    return SIF_ERR_INVALID;
  }

  /* The consuming mesh build is named because it is how a field that held
   * particles a moment ago comes to hold none, and nothing else about the
   * empty field says so. */
  if (field->n_particles == 0) {
    SIF_LOG_ERROR(tag,
      "%s: 0 particles (none were given, or a consuming chain mesh build took "
      "them)",
      name);
    return SIF_ERR_INVALID;
  }

  if (need >= SIF__FIELD_NEED_POSITIONS &&
      (!field->x || !field->y || !field->z)) {
    SIF_LOG_ERROR(tag,
      "%s: no positions (%" PRIu64 " particles declared, none assigned or read)",
      name, field->n_particles);
    return SIF_ERR_INVALID;
  }

  if (need >= SIF__FIELD_NEED_CARTESIAN)
    return sif__field_require_cartesian(field, tag, name);

  return SIF_OK;
}

int sif_field_reserve_positions(sif_field_t* field) {
  const int status =
    sif__field_check(field, SIF__FIELD_NEED_PARTICLES, TAG, "field");
  if (status != SIF_OK)
    return status;

  if (field->_position_block)
    return SIF_OK;

  return field_reserve_block(field->n_particles, &field->_position_block,
    &field->x, &field->y, &field->z, "position");
}

int sif_field_reserve_velocities(sif_field_t* field) {
  const int status =
    sif__field_check(field, SIF__FIELD_NEED_PARTICLES, TAG, "field");
  if (status != SIF_OK)
    return status;

  if (field->_velocity_block)
    return SIF_OK;

  return field_reserve_block(field->n_particles, &field->_velocity_block,
    &field->vx, &field->vy, &field->vz, "velocity");
}

int sif_field_reserve_weights(sif_field_t* field) {
  const int status =
    sif__field_check(field, SIF__FIELD_NEED_PARTICLES, TAG, "field");
  if (status != SIF_OK)
    return status;

  if (field->weights)
    return SIF_OK;

  field->weights = field_alloc_weights(field->n_particles);
  return field->weights ? SIF_OK : SIF_ERR_ALLOC;
}

int sif_field_assign_positions(
  sif_field_t* field, const sif_real* x, const sif_real* y, const sif_real* z) {

  const int status =
    sif__field_check(field, SIF__FIELD_NEED_PARTICLES, TAG, "field");
  if (status != SIF_OK)
    return status;
  if (!x || !y || !z) {
    SIF_LOG_ERROR(TAG, "%s: NULL", !x ? "x" : !y ? "y" : "z");
    return SIF_ERR_INVALID;
  }

  sif_real *new_block = NULL, *new_x = NULL, *new_y = NULL, *new_z = NULL;
  if (field_reserve_block(field->n_particles, &new_block, &new_x, &new_y,
        &new_z, "position") != SIF_OK)
    return SIF_ERR_ALLOC;

  memcpy(new_x, x, field->n_particles * sizeof(sif_real));
  memcpy(new_y, y, field->n_particles * sizeof(sif_real));
  memcpy(new_z, z, field->n_particles * sizeof(sif_real));

  /* Only release the old block once the replacement is secured. */
  sif_free_aligned(field->_position_block);

  field->_position_block = new_block;
  field->x = new_x;
  field->y = new_y;
  field->z = new_z;

  /* The stored permutation described the previous positions, so it is now
   * meaningless; leaving it in place would let a later assign_weights gather
   * through a permutation that no longer belongs to this data. */
  sif_free_aligned(field->original_indices);
  field->original_indices = NULL;

  field->state_flags &= ~SIF_FIELD_STATE_BOUNDS_VALID;
  field->state_flags &= ~SIF_FIELD_STATE_MORTON_SORTED;

  return SIF_OK;
}

/*
 * True when incoming per-particle data, which the caller indexes in the
 * original particle order, has to be permuted into the field's current order.
 *
 * Keyed on the permutation alone, not on the Morton flag. The flag says the
 * order is still a valid Morton order; the permutation says the arrays were
 * reordered at all, and they stay reordered after anything that moves the
 * positions without moving them between slots -- a wrap, a translation --
 * clears the flag. Testing the flag as well used to hand a field that had been
 * sorted and then wrapped its weights in the caller's order, each on the
 * wrong particle. Only sif_field_assign_positions() drops the permutation,
 * because only it replaces the arrays it describes.
 */
static inline int field_needs_permutation(const sif_field_t* field) {
  return field->original_indices != NULL;
}

int sif_field_assign_velocities(sif_field_t* field, const sif_real* vx,
  const sif_real* vy, const sif_real* vz) {

  const int status =
    sif__field_check(field, SIF__FIELD_NEED_PARTICLES, TAG, "field");
  if (status != SIF_OK)
    return status;
  if (!vx || !vy || !vz) {
    SIF_LOG_ERROR(TAG, "%s: NULL", !vx ? "vx" : !vy ? "vy" : "vz");
    return SIF_ERR_INVALID;
  }

  /* Velocities never invalidate the Morton order or the bounds, but if the
   * positions have already been permuted the incoming arrays are in the wrong
   * order and must be gathered through the stored permutation. Copying them
   * straight in would silently pair every particle with someone else's
   * velocity. */
  const int permute = field_needs_permutation(field);

  sif_real *new_block = NULL, *new_vx = NULL, *new_vy = NULL, *new_vz = NULL;
  if (field_reserve_block(field->n_particles, &new_block, &new_vx, &new_vy,
        &new_vz, "velocity") != SIF_OK)
    return SIF_ERR_ALLOC;

  if (permute) {
    const uint64_t* perm = field->original_indices;
#pragma omp parallel for SIF_OMP_TEAM schedule(static)
    for (uint64_t i = 0; i < field->n_particles; i++) {
      const uint64_t src = perm[i];
      new_vx[i] = vx[src];
      new_vy[i] = vy[src];
      new_vz[i] = vz[src];
    }
  } else {
    memcpy(new_vx, vx, field->n_particles * sizeof(sif_real));
    memcpy(new_vy, vy, field->n_particles * sizeof(sif_real));
    memcpy(new_vz, vz, field->n_particles * sizeof(sif_real));
  }

  /* Only release the old block once the replacement is secured. */
  sif_free_aligned(field->_velocity_block);

  field->_velocity_block = new_block;
  field->vx = new_vx;
  field->vy = new_vy;
  field->vz = new_vz;

  return SIF_OK;
}

int sif_field_assign_weights(sif_field_t* field, const sif_real* weights) {
  const int status =
    sif__field_check(field, SIF__FIELD_NEED_PARTICLES, TAG, "field");
  if (status != SIF_OK)
    return status;
  if (!weights) {
    SIF_LOG_ERROR(TAG, "weights: NULL");
    return SIF_ERR_INVALID;
  }

  const int permute = field_needs_permutation(field);

  sif_real* new_weights = field_alloc_weights(field->n_particles);
  if (!new_weights)
    return SIF_ERR_ALLOC;

  if (permute) {
    const uint64_t* perm = field->original_indices;
#pragma omp parallel for SIF_OMP_TEAM schedule(static)
    for (uint64_t i = 0; i < field->n_particles; i++)
      new_weights[i] = weights[perm[i]];
  } else {
    memcpy(new_weights, weights, field->n_particles * sizeof(sif_real));
  }

  sif_free_aligned(field->weights);
  field->weights = new_weights;

  return SIF_OK;
}

/*
 * Folds one coordinate into [0, box_length).
 *
 * The final clamp is not redundant. For a small negative coordinate the
 * correction x + box_length is not representable in single precision -- near a
 * box of 2000 the neighbouring floats are ~1e-4 apart -- so it rounds back up
 * to exactly box_length and the value would leave this function still out of
 * range, which is the bug it was called to fix.
 */
static inline sif_real wrap_coordinate(sif_real v, sif_real box_length,
  uint64_t* boundary, uint64_t* wrapped, uint64_t* nonfinite) {

  if (v >= 0.0f && v < box_length)
    return v;

  /* Leaves NaN and infinities untouched, but counted: no fold makes them a
   * position, and the caller has to hear that some are still not one. */
  if (!isfinite(v)) {
    (*nonfinite)++;
    return v;
  }

  if (v == box_length) {
    (*boundary)++;
    return 0.0f;
  }

  (*wrapped)++;

  sif_real w = SIF_REAL_FMOD(v, box_length);
  if (w < 0.0f)
    w += box_length;
  if (w >= box_length)
    w = 0.0f;

  return w;
}

int sif_field_wrap_periodic(sif_field_t* field, sif_real box_length,
  uint64_t* n_boundary, uint64_t* n_wrapped, uint64_t* n_nonfinite) {

  const int status =
    sif__field_check(field, SIF__FIELD_NEED_CARTESIAN, TAG, "field");
  if (status != SIF_OK)
    return status;

  if (!(box_length > 0.0f)) {
    SIF_LOG_ERROR(
      TAG, "box_length: %g (expected > 0)", (double)box_length);
    return SIF_ERR_INVALID;
  }

  uint64_t boundary = 0;
  uint64_t wrapped = 0;
  uint64_t nonfinite = 0;
  uint64_t first_nonfinite = UINT64_MAX;

#pragma omp parallel for SIF_OMP_TEAM schedule(static)                         \
  reduction(+ : boundary, wrapped, nonfinite) reduction(min : first_nonfinite)
  for (uint64_t i = 0; i < field->n_particles; i++) {
    const uint64_t before = nonfinite;
    field->x[i] =
      wrap_coordinate(field->x[i], box_length, &boundary, &wrapped, &nonfinite);
    field->y[i] =
      wrap_coordinate(field->y[i], box_length, &boundary, &wrapped, &nonfinite);
    field->z[i] =
      wrap_coordinate(field->z[i], box_length, &boundary, &wrapped, &nonfinite);
    if (nonfinite != before && i < first_nonfinite)
      first_nonfinite = i;
  }

  /* Positions moved, so anything derived from them is stale. The Morton order
   * is dropped for the same reason: a wrapped particle jumps to the opposite
   * corner, which is exactly the case the curve orders by. */
  if (boundary > 0 || wrapped > 0) {
    field->state_flags &= ~SIF_FIELD_STATE_BOUNDS_VALID;
    field->state_flags &= ~SIF_FIELD_STATE_MORTON_SORTED;
  }

  if (wrapped > 0) {
    SIF_LOG_WARNING(TAG,
      "field: %" PRIu64 " coordinates outside [0, %g), folded back in (more "
      "than a few means box_length is wrong, and the folded field is "
      "meaningless)",
      wrapped, (double)box_length);
  }

  if (boundary > 0) {
    SIF_LOG_INFO(TAG,
      "field: %" PRIu64 " coordinates exactly on the box edge %g, folded to 0",
      boundary, (double)box_length);
  }

  if (nonfinite > 0) {
    const uint64_t f = first_nonfinite;
    SIF_LOG_WARNING(TAG,
      "field: %" PRIu64 " coordinates not finite, left as they are (first: "
      "particle %" PRIu64 " at (%g, %g, %g)); nothing that bins or bounds "
      "the field will accept it",
      nonfinite, f, (double)field->x[f], (double)field->y[f],
      (double)field->z[f]);
  }

  if (n_boundary)
    *n_boundary = boundary;
  if (n_wrapped)
    *n_wrapped = wrapped;
  if (n_nonfinite)
    *n_nonfinite = nonfinite;

  return SIF_OK;
}

int sif_field_refresh_bounds(sif_field_t* field) {
  const int status =
    sif__field_check(field, SIF__FIELD_NEED_CARTESIAN, TAG, "field");
  if (status != SIF_OK)
    return status;

  /* A separate pass rather than a test in the min/max loop below, which has to
   * stay a plain simd reduction. A NaN there would not fail: fmin skips it and
   * the bounds come out looking fine, leaving the particle to be quantised
   * into an arbitrary cell of the Morton curve. */
  uint64_t nonfinite = 0;
  uint64_t first = UINT64_MAX;
#pragma omp parallel for SIF_OMP_TEAM                                          \
  schedule(static) reduction(+ : nonfinite)                                    \
  reduction(min : first)
  for (uint64_t i = 0; i < field->n_particles; i++) {
    if (!isfinite(field->x[i]) || !isfinite(field->y[i]) ||
        !isfinite(field->z[i])) {
      nonfinite++;
      if (i < first)
        first = i;
    }
  }
  if (nonfinite > 0) {
    SIF_LOG_ERROR(TAG,
      "field: %" PRIu64 " of %" PRIu64 " positions not finite (first: "
      "particle %" PRIu64 " at (%g, %g, %g)); no bounds to compute",
      nonfinite, field->n_particles, first, (double)field->x[first],
      (double)field->y[first], (double)field->z[first]);
    return SIF_ERR_INVALID;
  }

  sif_real min_x = SIF_REAL_MAX_VAL, min_y = SIF_REAL_MAX_VAL,
           min_z = SIF_REAL_MAX_VAL;
  sif_real max_x = -SIF_REAL_MAX_VAL, max_y = -SIF_REAL_MAX_VAL,
           max_z = -SIF_REAL_MAX_VAL;

#pragma omp parallel for simd SIF_OMP_TEAM                                     \
  reduction(min : min_x, min_y, min_z)                                         \
  reduction(max : max_x, max_y, max_z)
  for (uint64_t i = 0; i < field->n_particles; i++) {
    min_x = SIF_REAL_MIN(min_x, field->x[i]);
    max_x = SIF_REAL_MAX(max_x, field->x[i]);

    min_y = SIF_REAL_MIN(min_y, field->y[i]);
    max_y = SIF_REAL_MAX(max_y, field->y[i]);

    min_z = SIF_REAL_MIN(min_z, field->z[i]);
    max_z = SIF_REAL_MAX(max_z, field->z[i]);
  }

  field->min_p[0] = min_x;
  field->min_p[1] = min_y;
  field->min_p[2] = min_z;
  field->max_p[0] = max_x;
  field->max_p[1] = max_y;
  field->max_p[2] = max_z;

  field->centre[0] = (max_x + min_x) * 0.5f;
  field->centre[1] = (max_y + min_y) * 0.5f;
  field->centre[2] = (max_z + min_z) * 0.5f;

  /* The bounding *cube*, sized by the widest axis, because the Morton
   * quantisation subdivides a cube -- see the note in sif_field_sort_morton().
   */
  sif_real dx = max_x - min_x;
  sif_real dy = max_y - min_y;
  sif_real dz = max_z - min_z;
  sif_real max_dim = dx > dy ? (dx > dz ? dx : dz) : (dy > dz ? dy : dz);

  /* Padded by 0.1%, so the particles at the extremes fall strictly inside the
   * cube rather than exactly on its face. A point at the face quantises to the
   * first index past the grid, which the clamp in sif_field_quantise() would
   * fold back onto its neighbour -- putting two distinguishable points in one
   * cell for no reason other than the bound being tight. */
  field->half_span = (max_dim * 0.5f) * 1.001f;
  field->state_flags |= SIF_FIELD_STATE_BOUNDS_VALID;

  return SIF_OK;
}

int sif_field_require_bounds(sif_field_t* field) {
  const int status =
    sif__field_check(field, SIF__FIELD_NEED_CARTESIAN, TAG, "field");
  if (status != SIF_OK)
    return status;

  if (field->state_flags & SIF_FIELD_STATE_BOUNDS_VALID)
    return SIF_OK;

  return sif_field_refresh_bounds(field);
}

/* --- Morton sorting --- */

/*
 * Inserts two zero bits after every bit of a 21-bit value, so three of these
 * interleave into one 64-bit word.
 *
 * The five shift-and-mask steps are the standard doubling trick: each one
 * spreads the bits twice as far apart as the last, in log time rather than by
 * looping over 21 bits. 21 is SIF_MORTON_BITS, and 3 * 21 = 63 is what fits.
 */
static inline uint64_t spread_bits_3(uint32_t v) {
  uint64_t x = v & 0x1FFFFF; /* 21 bits */
  x = (x | (x << 32)) & 0x1F00000000FFFFULL;
  x = (x | (x << 16)) & 0x1F0000FF0000FFULL;
  x = (x | (x << 8)) & 0x100F00F00F00F00FULL;
  x = (x | (x << 4)) & 0x10C30C30C30C30C3ULL;
  x = (x | (x << 2)) & 0x1249249249249249ULL;
  return x;
}

/*
 * The Morton (Z-order) code: the three quantised coordinates interleaved bit
 * by bit, x in the lowest of each triple.
 *
 * Sorting on this orders points by recursive octant, so every octant at every
 * level is one contiguous range of the sorted arrays.
 */
static inline uint64_t morton_3d(uint32_t x, uint32_t y, uint32_t z) {
  return spread_bits_3(x) | (spread_bits_3(y) << 1) | (spread_bits_3(z) << 2);
}

typedef struct {
  uint64_t original_index;
  uint64_t morton_code;
} particle_sort_t;

/*
 * Least-significant-digit radix sort on the 64-bit Morton code, one byte per
 * pass.
 *
 * Radix rather than a comparison sort because the key is a fixed-width integer
 * and n runs to hundreds of millions: eight linear passes beat n log n
 * comparisons, and each pass is two loops that parallelise without a
 * reduction.
 *
 * The array is cut into a fixed number of chunks and the histogram is indexed
 * by *chunk*, not by thread. That is the part worth stating: the counting pass
 * and the scatter pass have to partition the array identically, because the
 * scatter writes at offsets the counting pass computed for each piece. Deriving
 * the partition from omp_get_num_threads() ties it to the team size, and a
 * runtime with dynamic adjustment enabled is allowed to hand the two regions
 * teams of different sizes -- at which point the scatter writes at offsets that
 * describe a different partition and the array is silently shredded. Indexing
 * by chunk removes the question. grid_compute_cic() chunks for the same reason.
 */
static int radix_sort_morton_parallel(particle_sort_t* array, uint64_t n) {
  if (n == 0)
    return SIF_OK;

  particle_sort_t* temp = sif_malloc_aligned(n * sizeof(particle_sort_t));
  if (!temp) {
    SIF_LOG_ERROR(TAG,
      "field: cannot allocate the Morton sort buffer (%" PRIu64
      " particles, %.2f GiB)",
      n, SIF__GIB(n * sizeof(particle_sort_t)));
    return SIF_ERR_ALLOC;
  }

  particle_sort_t* src = array;
  particle_sort_t* dst = temp;

  /* One chunk per available thread: enough to keep them all busy, and few
   * enough that the serial prefix sum over 256 * n_chunks stays negligible. */
  int n_chunks = sif__threads_max();
  if (n_chunks < 1)
    n_chunks = 1;

  const uint64_t chunk = n / (uint64_t)n_chunks;

  uint64_t* global_counts = calloc((size_t)n_chunks * 256, sizeof(uint64_t));
  uint64_t* global_offsets = calloc((size_t)n_chunks * 256, sizeof(uint64_t));

  if (!global_counts || !global_offsets) {
    SIF_LOG_ERROR(TAG,
      "field: cannot allocate the Morton sort histograms (%d chunks, %zu "
      "bytes)",
      n_chunks, (size_t)n_chunks * 256 * sizeof(uint64_t) * 2);
    free(global_counts);
    free(global_offsets);
    sif_free_aligned(temp);
    return SIF_ERR_ALLOC;
  }

  for (int byte_idx = 0; byte_idx < 8; byte_idx++) {
    memset(global_counts, 0, (size_t)n_chunks * 256 * sizeof(uint64_t));

    /* count: how many of each byte value each chunk holds */
#pragma omp parallel for SIF_OMP_TEAM schedule(static)
    for (int c = 0; c < n_chunks; c++) {
      const uint64_t start = (uint64_t)c * chunk;
      const uint64_t end = (c == n_chunks - 1) ? n : start + chunk;

      for (uint64_t i = start; i < end; i++) {
        uint8_t byte_val = (src[i].morton_code >> (byte_idx * 8)) & 0xFF;
        global_counts[(size_t)c * 256 + byte_val]++;
      }
    }

    /* Prefix sum, byte value major and chunk minor. Ordering it this way is
     * what makes the sort stable: within one byte value the chunks keep their
     * order, and within a chunk the scatter below walks in index order. An LSD
     * radix sort is only correct if every pass is stable. */
    uint64_t current_offset = 0;
    for (int val = 0; val < 256; val++) {
      for (int c = 0; c < n_chunks; c++) {
        global_offsets[(size_t)c * 256 + val] = current_offset;
        current_offset += global_counts[(size_t)c * 256 + val];
      }
    }

    /* scatter: each chunk writes into runs no other chunk touches */
#pragma omp parallel for SIF_OMP_TEAM schedule(static)
    for (int c = 0; c < n_chunks; c++) {
      const uint64_t start = (uint64_t)c * chunk;
      const uint64_t end = (c == n_chunks - 1) ? n : start + chunk;

      /* A private copy, so the increment below is not a shared write. 2 KiB of
       * frame, which an OpenMP worker stack takes without complaint. */
      uint64_t local_offsets[256];
      for (int i = 0; i < 256; i++)
        local_offsets[i] = global_offsets[(size_t)c * 256 + i];

      for (uint64_t i = start; i < end; i++) {
        uint8_t byte_val = (src[i].morton_code >> (byte_idx * 8)) & 0xFF;
        uint64_t dest_idx = local_offsets[byte_val]++;
        dst[dest_idx] = src[i];
      }
    }

    particle_sort_t* swap = src;
    src = dst;
    dst = swap;
  }

  free(global_counts);
  free(global_offsets);
  sif_free_aligned(temp);

  /* Eight byte-passes is an even number of buffer swaps, so the sorted result
   * is back in the caller's array. */
  return SIF_OK;
}

int sif_field_sort_morton(sif_field_t* field) {
  int status =
    sif__field_check(field, SIF__FIELD_NEED_CARTESIAN, TAG, "field");
  if (status != SIF_OK)
    return status;
  if (field->state_flags & SIF_FIELD_STATE_MORTON_SORTED) {
    return SIF_OK; /* Already sorted! */
  }

  /* Quantisation needs bounds that describe the data as it is now. */
  field->state_flags &= ~SIF_FIELD_STATE_BOUNDS_VALID;
  status = sif_field_refresh_bounds(field);
  if (status != SIF_OK)
    return status;

  /* Quantise against the field's bounding CUBE, not each axis independently:
   * a per-axis normalisation would stretch the octants into boxes of the
   * field's aspect ratio, and the order would stop being the depth-first
   * order of a cube of side 2 * half_span around centre, which is what makes
   * each octant one contiguous range. */
  sif_real cube_side = 2.0f * field->half_span;
  if (!(cube_side > 0.0f))
    cube_side = 1.0f; /* every particle coincident: any order will do */

  const sif_real origin_x = field->centre[0] - field->half_span;
  const sif_real origin_y = field->centre[1] - field->half_span;
  const sif_real origin_z = field->centre[2] - field->half_span;
  const sif_real inv_side = 1.0f / cube_side;

  particle_sort_t* sort_array =
    sif_malloc_aligned(field->n_particles * sizeof(particle_sort_t));
  if (!sort_array) {
    SIF_LOG_ERROR(TAG,
      "field: cannot allocate the Morton sort keys (%" PRIu64
      " particles, %.2f GiB)",
      field->n_particles,
      SIF__GIB(field->n_particles * sizeof(particle_sort_t)));
    return SIF_ERR_ALLOC;
  }

#pragma omp parallel for SIF_OMP_TEAM schedule(static)
  for (uint64_t i = 0; i < field->n_particles; i++) {
    const uint32_t qx = sif_field_quantise(field->x[i], origin_x, inv_side);
    const uint32_t qy = sif_field_quantise(field->y[i], origin_y, inv_side);
    const uint32_t qz = sif_field_quantise(field->z[i], origin_z, inv_side);

    sort_array[i].original_index = i;
    sort_array[i].morton_code = morton_3d(qx, qy, qz);
  }

  if (radix_sort_morton_parallel(sort_array, field->n_particles) != SIF_OK) {
    sif_free_aligned(sort_array);
    return SIF_ERR_ALLOC;
  }

  const uint64_t padded_n = sif_field_padded_n(field->n_particles);

  /* Allocate new blocks */
  sif_real* new_pos_block = sif_malloc_aligned(3 * padded_n * sizeof(sif_real));

  sif_real* new_vel_block = NULL;
  if (field->vx) {
    new_vel_block = sif_malloc_aligned(3 * padded_n * sizeof(sif_real));
  }

  sif_real* new_weights = NULL;
  if (field->weights) {
    new_weights = sif_malloc_aligned(field->n_particles * sizeof(sif_real));
  }

  uint64_t* new_indices =
    sif_malloc_aligned(field->n_particles * sizeof(uint64_t));

  if (!new_pos_block || !new_indices || (field->weights && !new_weights) ||
      (field->vx && !new_vel_block)) {
    const uint64_t bytes =
      3 * padded_n * sizeof(sif_real) * (field->vx ? 2 : 1) +
      field->n_particles * (sizeof(uint64_t) +
                             (field->weights ? sizeof(sif_real) : 0));
    SIF_LOG_ERROR(TAG,
      "field: cannot allocate the Morton-ordered copy of the arrays (%" PRIu64
      " particles, %.2f GiB); the field is unchanged",
      field->n_particles, SIF__GIB(bytes));
    /* Nothing has been swapped in yet, so releasing the partial allocations
     * leaves the field exactly as it was. */
    sif_free_aligned(new_pos_block);
    sif_free_aligned(new_vel_block);
    sif_free_aligned(new_weights);
    sif_free_aligned(new_indices);
    sif_free_aligned(sort_array);
    return SIF_ERR_ALLOC;
  }

  sif_real* new_x = new_pos_block;
  sif_real* new_y = new_pos_block + padded_n;
  sif_real* new_z = new_pos_block + (2 * padded_n);

  sif_real* new_vx = new_vel_block ? new_vel_block : NULL;
  sif_real* new_vy = new_vel_block ? new_vel_block + padded_n : NULL;
  sif_real* new_vz = new_vel_block ? new_vel_block + (2 * padded_n) : NULL;

  /* Apply the sorted permutation to ALL arrays in one parallel pass. This is a
   * gather through an index array, so it does not vectorise: plain
   * parallel for. */
#pragma omp parallel for SIF_OMP_TEAM schedule(static)
  for (uint64_t i = 0; i < field->n_particles; i++) {
    uint64_t old_idx = sort_array[i].original_index;

    new_x[i] = field->x[old_idx];
    new_y[i] = field->y[old_idx];
    new_z[i] = field->z[old_idx];

    if (new_vx) {
      new_vx[i] = field->vx[old_idx];
      new_vy[i] = field->vy[old_idx];
      new_vz[i] = field->vz[old_idx];
    }

    if (new_weights)
      new_weights[i] = field->weights[old_idx];

    new_indices[i] =
      (field->original_indices) ? field->original_indices[old_idx] : old_idx;
  }

  sif_free_aligned(sort_array);

  sif_free_aligned(field->_position_block);
  sif_free_aligned(field->_velocity_block);
  sif_free_aligned(field->weights);
  sif_free_aligned(field->original_indices);

  field->_position_block = new_pos_block;
  field->x = new_x;
  field->y = new_y;
  field->z = new_z;

  field->_velocity_block = new_vel_block;
  field->vx = new_vx;
  field->vy = new_vy;
  field->vz = new_vz;

  field->weights = new_weights;
  field->original_indices = new_indices;

  field->state_flags |= SIF_FIELD_STATE_MORTON_SORTED;

  /* Reordering does not move the bounding box, so the cached bounds stay
   * valid. */

  return SIF_OK;
}

int sif_field_require_morton(sif_field_t* field) {
  const int status =
    sif__field_check(field, SIF__FIELD_NEED_CARTESIAN, TAG, "field");
  if (status != SIF_OK)
    return status;

  if (field->state_flags & SIF_FIELD_STATE_MORTON_SORTED)
    return SIF_OK;

  return sif_field_sort_morton(field);
}

int sif_field_translate(sif_field_t* field, const sif_real offset[3]) {
  const int status =
    sif__field_check(field, SIF__FIELD_NEED_CARTESIAN, TAG, "field");
  if (status != SIF_OK)
    return status;
  if (!offset) {
    SIF_LOG_ERROR(TAG, "offset: NULL");
    return SIF_ERR_INVALID;
  }

  const sif_real ox = offset[0], oy = offset[1], oz = offset[2];

#pragma omp parallel for SIF_OMP_TEAM schedule(static)
  for (uint64_t i = 0; i < field->n_particles; i++) {
    field->x[i] += ox;
    field->y[i] += oy;
    field->z[i] += oz;
  }

  /* The bounds moved with the positions. The Morton order is dropped too,
   * though the particles kept their relative places: each coordinate was
   * rounded on the way, and the order has to agree with the quantisation
   * exactly, not approximately. The permutation stays -- the
   * arrays are still in whatever order a sort left them. */
  field->state_flags &= ~SIF_FIELD_STATE_BOUNDS_VALID;
  field->state_flags &= ~SIF_FIELD_STATE_MORTON_SORTED;

  return SIF_OK;
}

/* --- coordinates --- */

int sif__field_require_cartesian(
  const sif_field_t* field, const char* tag, const char* name) {
  if (field && field->units != SIF_COORDINATES_CARTESIAN) {
    SIF_LOG_ERROR(tag,
      "%s: sky coordinates (ra, dec, z), not positions; convert them to "
      "comoving positions first",
      name);
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

int sif__field_check_in_box(const sif_real* x, const sif_real* y,
  const sif_real* z, uint64_t n, sif_real box_length, const char* tag,
  const char* name, uint64_t* n_edge) {

  const double box = (double)box_length;
  uint64_t n_bad = 0, edge = 0;
  uint64_t first = UINT64_MAX;

  /* sif__box_accepts() is false for NaN, which would otherwise cast to a
   * garbage cell index. */
#pragma omp parallel for SIF_OMP_TEAM                                          \
  schedule(static) reduction(+ : n_bad, edge)                                  \
  reduction(min : first)
  for (uint64_t i = 0; i < n; i++) {
    const sif_real px = x[i], py = y[i], pz = z[i];
    if (px >= 0.0f && px < box_length && py >= 0.0f && py < box_length &&
        pz >= 0.0f && pz < box_length)
      continue;
    if (sif__box_accepts(px, box) && sif__box_accepts(py, box) &&
        sif__box_accepts(pz, box)) {
      edge++;
      continue;
    }
    n_bad++;
    if (i < first)
      first = i;
  }

  if (n_bad > 0) {
    SIF_LOG_ERROR(tag,
      "%s: %" PRIu64 " of %" PRIu64 " particles outside the box [0, %g) (first: "
      "particle %" PRIu64 " at (%g, %g, %g)); fold a periodic box back into "
      "it, or translate a survey into one",
      name, n_bad, n, (double)box_length, first, (double)x[first],
      (double)y[first], (double)z[first]);
    return SIF_ERR_RANGE;
  }

  if (edge > 0)
    SIF_LOG_INFO(tag,
      "%s: %" PRIu64 " particles within rounding (%.2g) of the box faces, "
      "folded in periodically",
      name, edge, sif__box_edge_tolerance(box));

  if (n_edge)
    *n_edge = edge;
  return SIF_OK;
}

int sif_field_convert_sky_coordinates(
  sif_field_t* field, const sif_cosmology_t* cosmo) {

  /* NEED_POSITIONS, not CARTESIAN: sky coordinates are what this wants. */
  int status =
    sif__field_check(field, SIF__FIELD_NEED_POSITIONS, TAG, "field");
  if (status != SIF_OK)
    return status;
  if (!cosmo) {
    SIF_LOG_ERROR(TAG, "cosmology: NULL");
    return SIF_ERR_INVALID;
  }
  if (field->units != SIF_COORDINATES_SKY) {
    SIF_LOG_ERROR(TAG,
      "field: Cartesian positions, not sky coordinates (converting would read "
      "x as a right ascension); mark the field as holding sky coordinates if "
      "its columns are ra, dec, z");
    return SIF_ERR_INVALID;
  }

  /* Everything checked before anything is changed: a refused field comes
   * back as it went in. */
  const uint64_t n = field->n_particles;
  const sif_real* ra = field->x;
  const sif_real* dec = field->y;
  const sif_real* red = field->z;
  uint64_t bad_ra = 0, bad_dec = 0, bad_z = 0, bad = 0;
  uint64_t first = UINT64_MAX;
  double z_max = 0.0;

#pragma omp parallel for SIF_OMP_TEAM schedule(static)                         \
  reduction(+ : bad_ra, bad_dec, bad_z, bad) reduction(max : z_max)            \
  reduction(min : first)
  for (uint64_t i = 0; i < n; i++) {
    const int r = !isfinite(ra[i]);
    const int d = !(dec[i] >= -90.0f && dec[i] <= 90.0f);
    const int z = !(red[i] >= 0.0f) || !isfinite(red[i]);
    bad_ra += r;
    bad_dec += d;
    bad_z += z;
    bad += (r || d || z);
    if ((r || d || z) && i < first)
      first = i;
    if (!z && (double)red[i] > z_max)
      z_max = (double)red[i];
  }

  /* The likeliest cause is named last because it is a guess, but it is the
   * one behind nearly every refusal: columns in another order, or radians. */
  if (first != UINT64_MAX) {
    SIF_LOG_ERROR(TAG,
      "field: %" PRIu64 " of %" PRIu64 " sky coordinates unusable: %" PRIu64
      " ra not finite, %" PRIu64 " dec outside [-90, 90], %" PRIu64
      " z negative or not finite (first: particle %" PRIu64
      ", ra %g, dec %g, z %g); expected ra, dec in degrees and z in that "
      "order",
      bad, n, bad_ra, bad_dec, bad_z, first, (double)ra[first], (double)dec[first],
      (double)red[first]);
    return SIF_ERR_INVALID;
  }

  sif__distance_table_t table;
  status = sif__distance_table_build(cosmo, z_max, &table);
  if (status != SIF_OK)
    return status;

  const double deg = 3.14159265358979323846 / 180.0;

#pragma omp parallel for SIF_OMP_TEAM schedule(static)
  for (uint64_t i = 0; i < n; i++) {
    const double d = sif__distance_table_eval(&table, (double)red[i]);
    const double a = (double)ra[i] * deg, b = (double)dec[i] * deg;
    const double cos_b = cos(b);
    field->x[i] = (sif_real)(d * cos_b * cos(a));
    field->y[i] = (sif_real)(d * cos_b * sin(a));
    field->z[i] = (sif_real)(d * sin(b));
  }

  SIF_LOG_INFO(TAG,
    "field: %" PRIu64 " tracers converted from the sky, out to z = %g (D_C = %g "
    "Mpc/h)",
    n, z_max, sif__distance_table_eval(&table, z_max));

  sif__distance_table_free(&table);

  field->units = SIF_COORDINATES_CARTESIAN;
  field->state_flags &=
    ~(SIF_FIELD_STATE_BOUNDS_VALID | SIF_FIELD_STATE_MORTON_SORTED);
  return SIF_OK;
}
