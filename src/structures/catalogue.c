/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/structures/catalogue.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model/cosmology_internal.h"
#include "sif/utils/align.h"
#include "sif/utils/logger.h"
#include "structures/catalogue_internal.h"
#include "utils/logger_internal.h"
#include "utils/meta.h"
#include "core/threads_internal.h"

#define TAG "structures.catalogue"

/*
 * Number of sif_real views packed into the arena: cx, cy, cz, radii.
 *
 * One allocation rather than four, so growth is a single copy and the whole
 * catalogue is one free. Structure-of-arrays rather than an array of structs
 * because every consumer sweeps one field at a time -- the size function reads
 * only radii, the profiles read only the centres -- and a struct would drag
 * three unused values through cache on each.
 */
#define CATALOGUE_N_VIEWS 4

/* Each view starts on a cache-line boundary, so the per-view stride is the
 * capacity rounded up to a whole number of sif_real per cache line. Without
 * the rounding, two views would share the line at their boundary and the
 * threads writing them would contend over it. */
static inline uint64_t catalogue_stride(uint64_t capacity) {
  const uint64_t align_elements = SIF_CACHE_LINE / sizeof(sif_real);
  return (capacity + align_elements - 1) & ~(align_elements - 1);
}

/* Bytes of the main arena for `capacity` voids, for the messages that report
 * a failure to allocate one. */
static inline uint64_t catalogue_block_bytes(uint64_t capacity) {
  return CATALOGUE_N_VIEWS * catalogue_stride(capacity) * sizeof(sif_real);
}

/*
 * Allocates one arena for `capacity` voids and hands out the four views.
 * Returns NULL on failure without touching the outputs.
 */
static sif_real* catalogue_block_alloc(uint64_t capacity, sif_real** out_cx,
  sif_real** out_cy, sif_real** out_cz, sif_real** out_radii) {

  const uint64_t stride = catalogue_stride(capacity);

  sif_real* block =
    sif_malloc_aligned(CATALOGUE_N_VIEWS * stride * sizeof(sif_real));
  if (!block)
    return NULL;

  *out_cx = block;
  *out_cy = block + stride;
  *out_cz = block + (2 * stride);
  *out_radii = block + (3 * stride);

  return block;
}

/* The two optional footprint views, laid out the same way. */
#define CATALOGUE_N_FOOTPRINT_VIEWS 2

static sif_real* catalogue_footprint_alloc(
  uint64_t capacity, sif_real** out_footprint, sif_real** out_shell) {

  const uint64_t stride = catalogue_stride(capacity);

  sif_real* block =
    sif_malloc_aligned(CATALOGUE_N_FOOTPRINT_VIEWS * stride * sizeof(sif_real));
  if (!block)
    return NULL;

  *out_footprint = block;
  *out_shell = block + stride;

  return block;
}

/*
 * Moves the stored voids into a freshly allocated arena of `new_capacity` and
 * swaps it in. On failure the catalogue is left exactly as it was.
 *
 * Always a fresh arena and a copy, never a realloc: realloc may extend in
 * place, but the address it extends is only guaranteed to keep malloc's
 * alignment, and the whole point of the arena is that each view starts on a
 * cache line. Growing in place would also have to move three of the four views
 * anyway, since the stride changes with the capacity.
 *
 * The new arena is filled before the old one is released, so a failure leaves
 * the catalogue untouched and the caller still holding something valid -- which
 * is what lets sif_catalogue_trim() treat a failed trim as merely disappointing.
 */
static int catalogue_resize(sif_catalogue_t* catalogue, uint64_t new_capacity) {
  sif_real *new_cx, *new_cy, *new_cz, *new_radii;
  sif_real *new_fp = NULL, *new_fp_shell = NULL, *new_errors = NULL;

  sif_real* new_block =
    catalogue_block_alloc(new_capacity, &new_cx, &new_cy, &new_cz, &new_radii);

  /* The optional columns move with the main arena or nothing moves, so a
   * failure on any leaves the catalogue exactly as it was. */
  sif_real* new_fp_block = NULL;
  if (new_block && catalogue->_footprint_block) {
    new_fp_block =
      catalogue_footprint_alloc(new_capacity, &new_fp, &new_fp_shell);
    if (!new_fp_block) {
      sif_free_aligned(new_block);
      new_block = NULL;
    }
  }
  if (new_block && catalogue->radii_errors) {
    new_errors =
      sif_malloc_aligned(catalogue_stride(new_capacity) * sizeof(sif_real));
    if (!new_errors) {
      sif_free_aligned(new_fp_block);
      sif_free_aligned(new_block);
      new_block = NULL;
    }
  }

  if (!new_block) {
    SIF_LOG_ERROR(TAG,
      "catalogue: cannot resize from %" PRIu64 " to %" PRIu64
      " voids (%.2f GiB); the catalogue is unchanged",
      catalogue->capacity, new_capacity,
      SIF__GIB(catalogue_block_bytes(new_capacity)));
    return SIF_ERR_ALLOC;
  }

  /* Copying only what is in use, and only what fits: the trim path shrinks,
   * so new_capacity can be below n_voids and the excess is dropped rather
   * than run off the end of the new arena. */
  const uint64_t n =
    (catalogue->n_voids < new_capacity) ? catalogue->n_voids : new_capacity;

  if (n > 0) {
    memcpy(new_cx, catalogue->cx, n * sizeof(sif_real));
    memcpy(new_cy, catalogue->cy, n * sizeof(sif_real));
    memcpy(new_cz, catalogue->cz, n * sizeof(sif_real));
    memcpy(new_radii, catalogue->radii, n * sizeof(sif_real));
    if (new_fp_block) {
      memcpy(new_fp, catalogue->footprint, n * sizeof(sif_real));
      memcpy(new_fp_shell, catalogue->footprint_shell, n * sizeof(sif_real));
    }
    if (new_errors)
      memcpy(new_errors, catalogue->radii_errors, n * sizeof(sif_real));
  }

  sif_free_aligned(catalogue->_block);
  if (new_fp_block) {
    sif_free_aligned(catalogue->_footprint_block);
    catalogue->_footprint_block = new_fp_block;
    catalogue->footprint = new_fp;
    catalogue->footprint_shell = new_fp_shell;
  }
  if (new_errors) {
    sif_free_aligned(catalogue->radii_errors);
    catalogue->radii_errors = new_errors;
  }

  catalogue->_block = new_block;
  catalogue->cx = new_cx;
  catalogue->cy = new_cy;
  catalogue->cz = new_cz;
  catalogue->radii = new_radii;
  catalogue->capacity = new_capacity;
  catalogue->n_voids = n;

  return SIF_OK;
}

sif_catalogue_t* sif_catalogue_alloc(uint64_t initial_capacity) {
  /* Clamped rather than rejected, so that a catalogue which comes back
   * non-NULL is always appendable. A caller sizing from an estimate that came
   * out zero gets something usable instead of a NULL it has to special-case,
   * and the doubling in append covers the growth from there. */
  if (initial_capacity == 0)
    initial_capacity = 1;

  sif_catalogue_t* cat = malloc(sizeof(sif_catalogue_t));
  if (!cat) {
    SIF_LOG_ERROR(TAG, "catalogue: cannot allocate (%zu bytes)",
      sizeof(sif_catalogue_t));
    return NULL;
  }

  cat->n_voids = 0;
  cat->capacity = initial_capacity;
  cat->_meta = sif__meta_empty();
  cat->units = SIF_COORDINATES_CARTESIAN;
  cat->radii_errors = NULL;
  cat->_footprint_block = NULL;
  cat->footprint = NULL;
  cat->footprint_shell = NULL;

  cat->_block = catalogue_block_alloc(
    initial_capacity, &cat->cx, &cat->cy, &cat->cz, &cat->radii);

  if (!cat->_block) {
    SIF_LOG_ERROR(TAG,
      "catalogue: cannot allocate room for %" PRIu64 " voids (%.2f GiB)",
      initial_capacity, SIF__GIB(catalogue_block_bytes(initial_capacity)));
    free(cat);
    return NULL;
  }

  return cat;
}

void sif_catalogue_free(sif_catalogue_t* catalogue) {
  if (!catalogue)
    return;

  /* One arena, so one free -- the four views point into it and must not be
   * released individually. */
  sif_free_aligned(catalogue->_block);
  sif_free_aligned(catalogue->_footprint_block);
  sif_free_aligned(catalogue->radii_errors);
  sif__meta_clear(&catalogue->_meta);
  free(catalogue);
}

int sif_catalogue_append(
  sif_catalogue_t* catalogue, sif_real x, sif_real y, sif_real z, sif_real r) {

  if (!catalogue) {
    SIF_LOG_ERROR(TAG, "catalogue: NULL");
    return SIF_ERR_INVALID;
  }

  /* Doubling, so a finder appending one void at a time pays an amortised
   * constant per append rather than a copy of the whole catalogue. A finder
   * cannot know its void count in advance, which is what rules out sizing the
   * arena once up front. */
  if (catalogue->n_voids >= catalogue->capacity) {
    int status = catalogue_resize(catalogue, catalogue->capacity << 1);
    if (status != SIF_OK)
      return status;
  }

  const uint64_t n = catalogue->n_voids;
  catalogue->cx[n] = x;
  catalogue->cy[n] = y;
  catalogue->cz[n] = z;
  catalogue->radii[n] = r;
  if (catalogue->footprint) {
    catalogue->footprint[n] = SIF_CATALOGUE_FOOTPRINT_UNKNOWN;
    catalogue->footprint_shell[n] = SIF_CATALOGUE_FOOTPRINT_UNKNOWN;
  }
  if (catalogue->radii_errors)
    catalogue->radii_errors[n] = SIF_CATALOGUE_RADII_ERROR_UNKNOWN;
  catalogue->n_voids++;

  return SIF_OK;
}

int sif_catalogue_trim(sif_catalogue_t* catalogue) {
  if (!catalogue) {
    SIF_LOG_ERROR(TAG, "catalogue: NULL");
    return SIF_ERR_INVALID;
  }

  /* An empty catalogue is a legitimate result, not an error. Trim it to the
   * minimum usable allocation rather than warning about it. */
  const uint64_t target = (catalogue->n_voids > 0) ? catalogue->n_voids : 1;

  if (target == catalogue->capacity)
    return SIF_OK;

  /* Not fatal: the catalogue is still correct, just larger than necessary,
   * and the resize has said so. */
  return catalogue_resize(catalogue, target);
}

int sif_catalogue_reserve_footprint(sif_catalogue_t* catalogue) {
  if (!catalogue) {
    SIF_LOG_ERROR(TAG, "catalogue: NULL");
    return SIF_ERR_INVALID;
  }

  if (catalogue->_footprint_block)
    return SIF_OK;

  sif_real *fp, *fp_shell;
  sif_real* block = catalogue_footprint_alloc(catalogue->capacity, &fp, &fp_shell);
  if (!block) {
    SIF_LOG_ERROR(TAG,
      "catalogue: cannot allocate the footprint columns for %" PRIu64
      " voids (%.2f GiB)",
      catalogue->capacity,
      SIF__GIB(CATALOGUE_N_FOOTPRINT_VIEWS *
               catalogue_stride(catalogue->capacity) * sizeof(sif_real)));
    return SIF_ERR_ALLOC;
  }

  for (uint64_t i = 0; i < catalogue->n_voids; i++) {
    fp[i] = SIF_CATALOGUE_FOOTPRINT_UNKNOWN;
    fp_shell[i] = SIF_CATALOGUE_FOOTPRINT_UNKNOWN;
  }

  catalogue->_footprint_block = block;
  catalogue->footprint = fp;
  catalogue->footprint_shell = fp_shell;

  return SIF_OK;
}

int sif_catalogue_reserve_radii_errors(sif_catalogue_t* catalogue) {
  if (!catalogue) {
    SIF_LOG_ERROR(TAG, "catalogue: NULL");
    return SIF_ERR_INVALID;
  }
  if (catalogue->radii_errors)
    return SIF_OK;

  const uint64_t bytes =
    catalogue_stride(catalogue->capacity) * sizeof(sif_real);
  sif_real* errors = sif_malloc_aligned(bytes);
  if (!errors) {
    SIF_LOG_ERROR(TAG,
      "catalogue: cannot allocate the radii_errors of %" PRIu64
      " voids (%.2f GiB)",
      catalogue->capacity, SIF__GIB(bytes));
    return SIF_ERR_ALLOC;
  }
  for (uint64_t i = 0; i < catalogue->n_voids; i++)
    errors[i] = SIF_CATALOGUE_RADII_ERROR_UNKNOWN;
  catalogue->radii_errors = errors;
  return SIF_OK;
}

sif_catalogue_t* sif_catalogue_select(const sif_catalogue_t* catalogue,
  const uint64_t* indices, uint64_t n_indices) {
  if (!catalogue || (!indices && n_indices > 0)) {
    SIF_LOG_ERROR(
      TAG, "%s: NULL", !catalogue ? "catalogue" : "indices");
    return NULL;
  }
  for (uint64_t i = 0; i < n_indices; i++) {
    if (indices[i] >= catalogue->n_voids) {
      SIF_LOG_ERROR(TAG,
        "indices[%" PRIu64 "]: %" PRIu64 " (expected below %" PRIu64 ")", i,
        indices[i], catalogue->n_voids);
      return NULL;
    }
  }

  sif_catalogue_t* out = sif_catalogue_alloc(n_indices);
  if (!out)
    return NULL;
  out->units = catalogue->units;
  if ((catalogue->footprint &&
        sif_catalogue_reserve_footprint(out) != SIF_OK) ||
      (catalogue->radii_errors &&
        sif_catalogue_reserve_radii_errors(out) != SIF_OK) ||
      sif__catalogue_meta_copy(out, catalogue) != SIF_OK) {
    sif_catalogue_free(out);
    return NULL;
  }

  for (uint64_t i = 0; i < n_indices; i++) {
    const uint64_t j = indices[i];
    out->cx[i] = catalogue->cx[j];
    out->cy[i] = catalogue->cy[j];
    out->cz[i] = catalogue->cz[j];
    out->radii[i] = catalogue->radii[j];
    if (out->footprint) {
      out->footprint[i] = catalogue->footprint[j];
      out->footprint_shell[i] = catalogue->footprint_shell[j];
    }
    if (out->radii_errors)
      out->radii_errors[i] = catalogue->radii_errors[j];
  }
  out->n_voids = n_indices;
  return out;
}

int sif_catalogue_translate(sif_catalogue_t* catalogue, const sif_real offset[3]) {
  if (!catalogue || !offset) {
    SIF_LOG_ERROR(
      TAG, "%s: NULL", !catalogue ? "catalogue" : "offset");
    return SIF_ERR_INVALID;
  }
  if (catalogue->units != SIF_COORDINATES_CARTESIAN) {
    SIF_LOG_ERROR(TAG,
      "catalogue: sky coordinates (ra, dec, z), not positions; a translation "
      "would move angles");
    return SIF_ERR_INVALID;
  }

  for (uint64_t i = 0; i < catalogue->n_voids; i++) {
    catalogue->cx[i] += offset[0];
    catalogue->cy[i] += offset[1];
    catalogue->cz[i] += offset[2];
  }

  return SIF_OK;
}

int sif_catalogue_to_sky(sif_catalogue_t* catalogue, const sif_cosmology_t* cosmo) {
  if (!catalogue || !cosmo) {
    SIF_LOG_ERROR(
      TAG, "%s: NULL", !catalogue ? "catalogue" : "cosmology");
    return SIF_ERR_INVALID;
  }
  if (catalogue->units != SIF_COORDINATES_CARTESIAN) {
    SIF_LOG_ERROR(TAG, "catalogue: already in sky coordinates");
    return SIF_ERR_INVALID;
  }

  /* Everything checked, and the table built, before anything is changed. */
  const uint64_t n = catalogue->n_voids;
  double d_max = 0.0;
  uint64_t bad = 0;
  uint64_t first = UINT64_MAX;
  for (uint64_t i = 0; i < n; i++) {
    const double x = catalogue->cx[i], y = catalogue->cy[i], z = catalogue->cz[i];
    const double d = sqrt(x * x + y * y + z * z);
    if (!isfinite(d)) {
      if (!bad)
        first = i;
      bad++;
    } else if (d > d_max) {
      d_max = d;
    }
  }
  if (bad) {
    SIF_LOG_ERROR(TAG,
      "catalogue: %" PRIu64 " of %" PRIu64 " centres not finite (first: void "
      "%" PRIu64 " at (%g, %g, %g)); nothing converted",
      bad, n, first, (double)catalogue->cx[first],
      (double)catalogue->cy[first], (double)catalogue->cz[first]);
    return SIF_ERR_INVALID;
  }

  sif__distance_table_t table;
  const int status = sif__distance_table_build_to(cosmo, d_max, &table);
  if (status != SIF_OK)
    return status;

  const double deg = 180.0 / 3.14159265358979323846;

#pragma omp parallel for SIF_OMP_TEAM schedule(static)
  for (uint64_t i = 0; i < n; i++) {
    const double x = catalogue->cx[i], y = catalogue->cy[i], z = catalogue->cz[i];
    const double d = sqrt(x * x + y * y + z * z);
    double ra = atan2(y, x) * deg;
    if (ra < 0.0)
      ra += 360.0;
    /* A centre at the observer has no direction; it is put at (0, 0). */
    const double dec = d > 0.0 ? asin(z / d) * deg : 0.0;
    catalogue->cx[i] = (sif_real)ra;
    catalogue->cy[i] = (sif_real)dec;
    catalogue->cz[i] = (sif_real)sif__distance_table_invert(&table, d);
  }

  sif__distance_table_free(&table);
  catalogue->units = SIF_COORDINATES_SKY;

  SIF_LOG_INFO(TAG,
    "catalogue: %" PRIu64 " void centres converted to the sky, out to D_C = %g "
    "Mpc/h",
    n, d_max);
  return SIF_OK;
}

int sif_catalogue_to_cartesian(
  sif_catalogue_t* catalogue, const sif_cosmology_t* cosmo) {
  if (!catalogue || !cosmo) {
    SIF_LOG_ERROR(
      TAG, "%s: NULL", !catalogue ? "catalogue" : "cosmology");
    return SIF_ERR_INVALID;
  }
  if (catalogue->units != SIF_COORDINATES_SKY) {
    SIF_LOG_ERROR(TAG, "catalogue: already Cartesian");
    return SIF_ERR_INVALID;
  }

  /* Everything checked, and the table built, before anything is changed --
   * with the tests sif_field_convert_sky_coordinates() applies. */
  const uint64_t n = catalogue->n_voids;
  const sif_real* ra = catalogue->cx;
  const sif_real* dec = catalogue->cy;
  const sif_real* red = catalogue->cz;
  uint64_t bad_ra = 0, bad_dec = 0, bad_z = 0, bad = 0;
  uint64_t first = UINT64_MAX;
  double z_max = 0.0;
  for (uint64_t i = 0; i < n; i++) {
    const int r = !isfinite(ra[i]);
    const int d = !(dec[i] >= -90.0f && dec[i] <= 90.0f);
    const int z = !(red[i] >= 0.0f) || !isfinite(red[i]);
    bad_ra += r;
    bad_dec += d;
    bad_z += z;
    if (r || d || z) {
      if (!bad)
        first = i;
      bad++;
    } else if ((double)red[i] > z_max) {
      z_max = (double)red[i];
    }
  }
  if (bad) {
    SIF_LOG_ERROR(TAG,
      "catalogue: %" PRIu64 " of %" PRIu64 " sky centres unusable: %" PRIu64
      " ra not finite, %" PRIu64 " dec outside [-90, 90], %" PRIu64
      " z negative or not finite (first: void %" PRIu64
      ", ra %g, dec %g, z %g); nothing converted",
      bad, n, bad_ra, bad_dec, bad_z, first, (double)ra[first],
      (double)dec[first], (double)red[first]);
    return SIF_ERR_INVALID;
  }

  sif__distance_table_t table;
  const int status = sif__distance_table_build(cosmo, z_max, &table);
  if (status != SIF_OK)
    return status;

  const double deg = 3.14159265358979323846 / 180.0;

#pragma omp parallel for SIF_OMP_TEAM schedule(static)
  for (uint64_t i = 0; i < n; i++) {
    const double d = sif__distance_table_eval(&table, (double)red[i]);
    const double a = (double)ra[i] * deg, b = (double)dec[i] * deg;
    const double cos_b = cos(b);
    catalogue->cx[i] = (sif_real)(d * cos_b * cos(a));
    catalogue->cy[i] = (sif_real)(d * cos_b * sin(a));
    catalogue->cz[i] = (sif_real)(d * sin(b));
  }

  SIF_LOG_INFO(TAG,
    "catalogue: %" PRIu64 " void centres converted from the sky, out to z = "
    "%g (D_C = %g Mpc/h)",
    n, z_max, sif__distance_table_eval(&table, z_max));

  sif__distance_table_free(&table);
  catalogue->units = SIF_COORDINATES_CARTESIAN;
  return SIF_OK;
}

/* ------------------------------------------------------------------------ */
/* metadata                                                                  */
/* ------------------------------------------------------------------------ */

/* The FITS keywords a table header is made of, with or without a column
 * number after them: a key named like one would be read back as structure,
 * or break the header it was written into. */
static const char* const FITS_STRUCTURAL[] = {"simple", "bitpix", "naxis",
  "extend", "xtension", "pcount", "gcount", "tfields", "ttype", "tform",
  "tunit", "tnull", "tscal", "tzero", "tdisp", "tdim", "tbcol", "theap",
  "extname", "extver", "extlevel", "end", "comment", "history", "continue",
  "checksum", "datasum", "blank", "bscale", "bzero", "bunit", "hierarch", NULL};

bool sif__catalogue_meta_reserved(const char* key) {
  if (strcmp(key, "n") == 0 || strcmp(key, "n_voids") == 0 ||
      strcmp(key, "coordinates") == 0 || strcmp(key, "coords") == 0 ||
      strcmp(key, "sif_format") == 0 || strcmp(key, "sif_format_version") == 0 ||
      strcmp(key, "siffmt") == 0)
    return true;
  for (const char* const* s = FITS_STRUCTURAL; *s; s++) {
    const size_t len = strlen(*s);
    if (strncmp(key, *s, len) != 0)
      continue;
    const char* rest = key + len;
    while (isdigit((unsigned char)*rest))
      rest++;
    if (!*rest)
      return true;
  }
  return false;
}

static const sif__meta_owner_t OWNER = {TAG, "catalogue value",
  sif__catalogue_meta_reserved,
  "by the catalogue file formats: n, n_voids, coordinates, sif_format, and "
  "the FITS structural keywords"};

const sif__meta_owner_t* sif__catalogue_meta_owner(void) {
  return &OWNER;
}

bool sif__catalogue_meta_key_ok(const char* key) {
  return sif__meta_key_ok(&OWNER, key);
}

static int meta_check(const sif_catalogue_t* catalogue) {
  if (!catalogue) {
    SIF_LOG_ERROR(TAG, "catalogue: NULL");
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

int sif_catalogue_meta_int_set(
  sif_catalogue_t* catalogue, const char* key, int64_t value) {
  if (meta_check(catalogue) != SIF_OK)
    return SIF_ERR_INVALID;
  return sif__meta_int_set(&catalogue->_meta, &OWNER, key, value);
}

int sif_catalogue_meta_real_set(
  sif_catalogue_t* catalogue, const char* key, double value) {
  if (meta_check(catalogue) != SIF_OK)
    return SIF_ERR_INVALID;
  return sif__meta_real_set(&catalogue->_meta, &OWNER, key, value);
}

int sif_catalogue_meta_string_set(
  sif_catalogue_t* catalogue, const char* key, const char* value) {
  if (meta_check(catalogue) != SIF_OK)
    return SIF_ERR_INVALID;
  return sif__meta_string_set(&catalogue->_meta, &OWNER, key, value);
}

int sif_catalogue_meta_remove(sif_catalogue_t* catalogue, const char* key) {
  if (!catalogue || !key) {
    SIF_LOG_ERROR(TAG, "%s: NULL", !catalogue ? "catalogue" : "key");
    return SIF_ERR_INVALID;
  }
  sif__meta_remove(&catalogue->_meta, key);
  return SIF_OK;
}

sif_catalogue_meta_kind_t sif_catalogue_meta_kind(
  const sif_catalogue_t* catalogue, const char* key) {
  return catalogue ? sif__meta_kind(&catalogue->_meta, key) : SIF_META_MISSING;
}

int64_t sif_catalogue_meta_int_get(
  const sif_catalogue_t* catalogue, const char* key) {
  return catalogue ? sif__meta_int_get(&catalogue->_meta, key) : 0;
}

double sif_catalogue_meta_real_get(
  const sif_catalogue_t* catalogue, const char* key) {
  return catalogue ? sif__meta_real_get(&catalogue->_meta, key) : 0.0;
}

const char* sif_catalogue_meta_string_get(
  const sif_catalogue_t* catalogue, const char* key) {
  return catalogue ? sif__meta_string_get(&catalogue->_meta, key) : NULL;
}

uint32_t sif_catalogue_meta_count(const sif_catalogue_t* catalogue) {
  return catalogue ? sif__meta_count(&catalogue->_meta) : 0;
}

const char* sif_catalogue_meta_name(
  const sif_catalogue_t* catalogue, uint32_t index) {
  return catalogue ? sif__meta_name(&catalogue->_meta, index) : NULL;
}

int sif__catalogue_meta_copy(sif_catalogue_t* to, const sif_catalogue_t* from) {
  return sif__meta_copy(&to->_meta, &OWNER, &from->_meta);
}
