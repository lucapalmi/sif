/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * Exodus checkpoints.
 *
 * What a run carries from one rung to the next is the catalogue and nothing
 * else: the overlap mask, the void index and the largest radius so far are
 * all rebuilt from it by accept_void(), each rung re-smooths from the stored
 * transform rather than from the rung before, and the speculation windows
 * are re-learned per rung and change only the speed. So the voids and the
 * number of rungs they cover are a complete state, and a run resumed from
 * them commits the same voids in the same order as one never stopped.
 *
 * The header stores the run's parameters so that a resume can refuse a run
 * that is not the one saved. The grid and the meshes are only fingerprinted
 * by their sizes and total weights: anything finer would cost a pass over
 * them, and the point of the check is to catch the wrong configuration, not
 * a deliberately different field.
 */

#include "exodus_checkpoint.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "sif/utils/align.h"
#include "sif/utils/crc32.h"
#include "sif/utils/logger.h"
#include "sif/utils/random.h"

#include "io/file_check_internal.h"
#include "io/file_info_internal.h"
#include "io/internal.h"
#include "utils/logger_internal.h"

#define TAG "finder.exodus"

#define BYTE_ORDER_MARK 0x01020304u

/* The header is part of the file format, so its size is too. */
typedef char
  header_is_192_bytes[(sizeof(sif_finder_exodus_checkpoint_t) == 192) ? 1 : -1];

void sif__exodus_checkpoint_name(char* out, size_t size) {
  snprintf(out, size, "exodus-%016" PRIx64 ".ckpt", sif__unique_id());
}

uint32_t sif__exodus_checkpoint_crc(const sif_catalogue_t* cat) {
  const size_t bytes = (size_t)cat->n_voids * sizeof(sif_real);

  uint32_t crc = SIF_CRC32_INIT;
  crc = sif_crc32_update(crc, cat->cx, bytes);
  crc = sif_crc32_update(crc, cat->cy, bytes);
  crc = sif_crc32_update(crc, cat->cz, bytes);
  crc = sif_crc32_update(crc, cat->radii, bytes);
  return sif_crc32_final(crc);
}

/* The checksum the header carries: itself with that field zero, then the
 * payload in file order. */
static uint32_t file_crc(const sif_finder_exodus_checkpoint_t* header,
  const sif_real* radii, const sif_catalogue_t* cat) {

  sif_finder_exodus_checkpoint_t h = *header;
  h.crc32 = 0;

  const size_t bytes = (size_t)cat->n_voids * sizeof(sif_real);

  uint32_t crc = SIF_CRC32_INIT;
  crc = sif_crc32_update(crc, &h, sizeof(h));
  crc = sif_crc32_update(crc, radii, (size_t)h.n_radii * sizeof(sif_real));
  crc = sif_crc32_update(crc, cat->cx, bytes);
  crc = sif_crc32_update(crc, cat->cy, bytes);
  crc = sif_crc32_update(crc, cat->cz, bytes);
  crc = sif_crc32_update(crc, cat->radii, bytes);
  return sif_crc32_final(crc);
}

/* --- writing --- */

/* One failure, at the level the caller asked for. */
static int write_failed(
  const char* path, const char* what, int err, const char* consequence) {

  if (!consequence) {
    if (err)
      return sif__io_os_error(TAG, path, what, err);
    SIF_LOG_ERROR(TAG, "%s: %s", path, what);
    return SIF_ERR_IO;
  }

  SIF_LOG_WARNING(TAG, "%s: %s%s%s (%s)", path, what, err ? ": " : "",
    err ? sif__io_strerror(err) : "", consequence);
  return SIF_ERR_IO;
}

int sif__exodus_checkpoint_write(const char* path,
  sif_finder_exodus_checkpoint_t* header, const sif_real* radii,
  const sif_catalogue_t* cat, const char* consequence) {

  memcpy(header->magic, SIF_FINDER_CHECKPOINT_MAGIC, 4);
  header->version = SIF_FINDER_CHECKPOINT_VERSION;
  header->byte_order = BYTE_ORDER_MARK;
  header->is_double = (sizeof(sif_real) == 8) ? 1u : 0u;
  header->n_voids = cat->n_voids;
  header->reserved0 = 0;
  memset(header->reserved, 0, sizeof(header->reserved));
  header->crc32 = file_crc(header, radii, cat);

  char tmp[SIF__CHECKPOINT_PATH_MAX];
  const int n = snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", path, (long)getpid());
  if (n < 0 || (size_t)n >= sizeof(tmp))
    return write_failed(path, "path too long", 0, consequence);

  FILE* file = fopen(tmp, "wb");
  if (!file)
    return write_failed(tmp, "cannot create", errno, consequence);

  const size_t col = (size_t)cat->n_voids;
  int ok =
    fwrite(header, sizeof(*header), 1, file) == 1 &&
    fwrite(radii, sizeof(sif_real), header->n_radii, file) == header->n_radii &&
    fwrite(cat->cx, sizeof(sif_real), col, file) == col &&
    fwrite(cat->cy, sizeof(sif_real), col, file) == col &&
    fwrite(cat->cz, sizeof(sif_real), col, file) == col &&
    fwrite(cat->radii, sizeof(sif_real), col, file) == col;
  int err = ok ? 0 : errno;

  /* A rename only makes the file atomic if its bytes are on the disk first;
   * otherwise a node that dies right after can leave the new name pointing
   * at a file of zeros, with the old checkpoint already gone. */
  if (ok && (fflush(file) != 0 || fsync(fileno(file)) != 0)) {
    ok = 0;
    err = errno;
  }
  if (fclose(file) != 0 && ok) {
    ok = 0;
    err = errno;
  }

  if (!ok) {
    unlink(tmp);
    return write_failed(tmp, "cannot write", err, consequence);
  }

  if (rename(tmp, path) != 0) {
    err = errno;
    unlink(tmp);
    return write_failed(path, "cannot replace", err, consequence);
  }

  return SIF_OK;
}

/* --- reading --- */

/* What a header's seeds mean, for messages. */
static const char* centres_label(uint32_t options) {
  const uint32_t refine = options & SIF__FINDER_REFINE_MASK;
  const int minima = (options & SIF_FINDER_SEEDS_MINIMA) != 0;
  switch (refine) {
  case SIF_FINDER_REFINE_NEWTON:
    return minima ? "minima, newton" : "every cell, minima newton";
  case SIF_FINDER_REFINE_GAUSSIAN_GRID:
    return minima ? "minima, gaussian-grid"
                  : "every cell, minima gaussian-grid";
  case SIF_FINDER_REFINE_HILL:
    return minima ? "minima, hill" : "every cell, hill";
  default:
    return minima ? "minima, on their nodes" : "every cell, on its node";
  }
}

/* The candidate ordering a header records, as the ordering keyword names it. */
static const char* order_label(uint32_t options) {
  return (options & SIF__FINDER_ORDER_MASK) == SIF_FINDER_ORDER_FAST ? "fast"
                                                                    : "legacy";
}

/* The collision rule a header records, as the overlap_rule keyword names it. */
static const char* overlap_rule_label(uint32_t options) {
  switch (options & SIF__FINDER_OVERLAP_MASK) {
  case SIF_FINDER_OVERLAP_DISPLACE:
    return "displace";
  case SIF_FINDER_OVERLAP_MAX_VOLUME:
    return "max-volume";
  default:
    return "refuse";
  }
}

/* The assignment scheme a header records, for messages. */
static const char* scheme_label(uint32_t assignment) {
  static const char* names[] = {"unknown", "NGP", "CIC", "TSC", "PCS"};
  const uint32_t s = assignment & 0xffu;
  return s <= 4 ? names[s] : "unknown";
}

static int read_failed(const char* path, const char* fmt, ...)
  SIF_PRINTF_LIKE(2, 3);

static int read_failed(const char* path, const char* fmt, ...) {
  char what[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(what, sizeof(what), fmt, ap);
  va_end(ap);

  SIF_LOG_ERROR(TAG, "%s: %s", path, what);
  return SIF_ERR_IO;
}

int sif__exodus_checkpoint_load(const char* path,
  sif_finder_exodus_checkpoint_t* header, sif_real** radii,
  sif_catalogue_t** cat) {

  *radii = NULL;
  *cat = NULL;

  FILE* file = fopen(path, "rb");
  if (!file)
    return sif__io_os_error(TAG, path, NULL, errno);

  struct stat st;
  if (fstat(fileno(file), &st) != 0) {
    const int err = errno;
    fclose(file);
    return sif__io_os_error(TAG, path, NULL, err);
  }
  const uint64_t file_bytes = (uint64_t)st.st_size;

  int status = SIF_ERR_IO;
  sif_finder_exodus_checkpoint_t h;

  if (fread(&h, sizeof(h), 1, file) != 1) {
    read_failed(path,
      "%" PRIu64 " bytes, shorter than a checkpoint header "
      "(%zu)",
      file_bytes, sizeof(h));
    goto done;
  }
  if (memcmp(h.magic, SIF_FINDER_CHECKPOINT_MAGIC, 4) != 0) {
    read_failed(path, "not an exodus checkpoint (no %s at byte 0)",
      SIF_FINDER_CHECKPOINT_MAGIC);
    goto done;
  }
  if (h.byte_order != BYTE_ORDER_MARK) {
    read_failed(path, "written on a machine of the other byte order");
    goto done;
  }
  if (h.version == 0 || h.version > SIF_FINDER_CHECKPOINT_VERSION) {
    read_failed(path, "version %u (expected 1 to %u)", h.version,
      (unsigned)SIF_FINDER_CHECKPOINT_VERSION);
    goto done;
  }
  /* Minima and refinement were found on another field before version 4. */
  if (h.version < 4 &&
      (h.options & (SIF__FINDER_SEEDS_MASK | SIF__FINDER_REFINE_MASK |
                     (1u << 10)))) {
    read_failed(path, "version %u with minima or refined centres (expected "
                      "version 4 or later for those)",
      h.version);
    goto done;
  }
  const uint32_t is_double = (sizeof(sif_real) == 8) ? 1u : 0u;
  if (h.is_double != is_double) {
    read_failed(path, "%s values, this build is %s",
      h.is_double ? "FP64" : "FP32", is_double ? "FP64" : "FP32");
    goto done;
  }
  /* n_prior may exceed n_voids: displacement takes prior voids out too. */
  if (h.n_radii == 0 || h.next_rung > h.n_radii) {
    read_failed(path, "header: %u rungs, %u done (inconsistent)", h.n_radii,
      h.next_rung);
    goto done;
  }

  /* Sized against the file before anything is allocated from the header:
   * a damaged count would otherwise ask for any amount of memory. */
  const uint64_t expect =
    sizeof(h) + ((uint64_t)h.n_radii + 4u * h.n_voids) * sizeof(sif_real);
  if (h.n_voids > UINT64_MAX / 64u || file_bytes != expect) {
    read_failed(path,
      "%" PRIu64 " bytes, header says %" PRIu64 " (%u rungs, %" PRIu64
      " voids)",
      file_bytes, expect, h.n_radii, h.n_voids);
    goto done;
  }

  *radii = sif_malloc_aligned((size_t)h.n_radii * sizeof(sif_real));
  *cat = sif_catalogue_alloc(h.n_voids);
  if (!*radii || !*cat) {
    status = SIF_ERR_ALLOC;
    if (!*radii)
      SIF_LOG_ERROR(TAG, "%s: cannot allocate %u radii", path, h.n_radii);
    goto done;
  }

  const size_t col = (size_t)h.n_voids;
  sif_catalogue_t* c = *cat;
  if (fread(*radii, sizeof(sif_real), h.n_radii, file) != h.n_radii ||
      fread(c->cx, sizeof(sif_real), col, file) != col ||
      fread(c->cy, sizeof(sif_real), col, file) != col ||
      fread(c->cz, sizeof(sif_real), col, file) != col ||
      fread(c->radii, sizeof(sif_real), col, file) != col) {
    status = sif__io_os_error(TAG, path, "read", ferror(file) ? errno : EIO);
    goto done;
  }
  c->n_voids = h.n_voids;

  const uint32_t got = file_crc(&h, *radii, c);
  if (got != h.crc32) {
    read_failed(path, "corrupt: checksum %08x (expected %08x)", got, h.crc32);
    goto done;
  }

  /* Brought up to date only now, the checksum being over the header as it
   * was written. */
  sif__finder_checkpoint_upgrade(&h);

  *header = h;
  status = SIF_OK;

done:
  fclose(file);
  if (status != SIF_OK) {
    sif_free_aligned(*radii);
    sif_catalogue_free(*cat);
    *radii = NULL;
    *cat = NULL;
  }
  return status;
}

/* --- matching --- */

/* Both sides came from the same sif_real, widened, so equal means equal. A
 * total weight is the exception: it is a parallel reduction, and its last
 * bits move with the thread count, which a resumed job is free to change. */
#define WEIGHT_RTOL 1e-9

static int weight_matches(double a, double b) {
  return fabs(a - b) <= WEIGHT_RTOL * fmax(fabs(a), fabs(b));
}

int sif__exodus_checkpoint_match(const char* path,
  const sif_finder_exodus_checkpoint_t* want, const sif_real* want_radii,
  const sif_finder_exodus_checkpoint_t* got, const sif_real* got_radii) {

  const char* run_kind[2] = {"a periodic box", "a survey"};
  const char* weighting[2] = {"unweighted", "weighted"};

#define MISMATCH(...)                                                          \
  do {                                                                         \
    char what_[384];                                                           \
    snprintf(what_, sizeof(what_), __VA_ARGS__);                               \
    SIF_LOG_ERROR(TAG, "%s: not this run: %s", path, what_);                   \
    return SIF_ERR_INVALID;                                                    \
  } while (0)

  if (got->is_survey != want->is_survey)
    MISMATCH("saved from %s (this run is %s)", run_kind[got->is_survey & 1],
      run_kind[want->is_survey & 1]);
  if (got->is_weighted != want->is_weighted)
    MISMATCH("saved from %s tracers (this run's are %s)",
      weighting[got->is_weighted & 1], weighting[want->is_weighted & 1]);

  if (got->n_radii != want->n_radii)
    MISMATCH("ladder of %u radii (expected %u)", got->n_radii, want->n_radii);
  for (uint32_t i = 0; i < want->n_radii; i++) {
    if (got_radii[i] != want_radii[i])
      MISMATCH("radius %u of the ladder, largest first: %g (expected %g)", i,
        (double)got_radii[i], (double)want_radii[i]);
  }

  if (got->threshold != want->threshold)
    MISMATCH("threshold %g (expected %g)", got->threshold, want->threshold);
  if (got->overlap_fraction != want->overlap_fraction)
    MISMATCH("overlap fraction %g (expected %g)", got->overlap_fraction,
      want->overlap_fraction);

  const uint32_t search = SIF__FINDER_SEARCH_MASK;
  if ((got->options & search) != (want->options & search))
    MISMATCH("search factor %g (expected %g)",
      (double)sif__finder_search_factor(got->options),
      (double)sif__finder_search_factor(want->options));
  if ((got->options ^ want->options) & SIF_FINDER_KEEP_CIC_WINDOW)
    MISMATCH("CIC window %s (this run %s it)",
      (got->options & SIF_FINDER_KEEP_CIC_WINDOW) ? "kept" : "deconvolved",
      (want->options & SIF_FINDER_KEEP_CIC_WINDOW) ? "keeps" : "deconvolves");
  if ((got->options ^ want->options) &
      (SIF__FINDER_SEEDS_MASK | SIF__FINDER_REFINE_MASK))
    MISMATCH("centres %s (this run's: %s)", centres_label(got->options),
      centres_label(want->options));
  if (got->smoothing != want->smoothing)
    MISMATCH("smoothing %g (expected %g)", got->smoothing, want->smoothing);
  if ((got->options ^ want->options) & SIF_FINDER_EXTEND_REACH)
    MISMATCH("reach %s (this run's: %s)",
      (got->options & SIF_FINDER_EXTEND_REACH) ? "extended" : "fixed",
      (want->options & SIF_FINDER_EXTEND_REACH) ? "extended" : "fixed");
  if ((got->options ^ want->options) & SIF__FINDER_OVERLAP_MASK)
    MISMATCH("overlap rule %s (this run's: %s)", overlap_rule_label(got->options),
      overlap_rule_label(want->options));
  if ((got->options ^ want->options) & SIF_FINDER_LAGRANGIAN_OVERLAP)
    MISMATCH("overlap on %s radii (this run's: %s)",
      (got->options & SIF_FINDER_LAGRANGIAN_OVERLAP) ? "Lagrangian"
                                                     : "Eulerian",
      (want->options & SIF_FINDER_LAGRANGIAN_OVERLAP) ? "Lagrangian"
                                                      : "Eulerian");
  if ((got->options ^ want->options) & SIF__FINDER_ORDER_MASK)
    MISMATCH("candidates ordered %s (this run's: %s)",
      order_label(got->options), order_label(want->options));

  if (got->grid_n_cells != want->grid_n_cells ||
      got->box_length != want->box_length)
    MISMATCH("grid of %u cells over %g (expected %u over %g)",
      got->grid_n_cells, got->box_length, want->grid_n_cells, want->box_length);
  if ((got->options ^ want->options) & SIF_FINDER_ALIASING_WINDOW)
    MISMATCH("window deconvolved %s (this run's: %s)",
      (got->options & SIF_FINDER_ALIASING_WINDOW) ? "allowing for aliasing"
                                                  : "in full",
      (want->options & SIF_FINDER_ALIASING_WINDOW) ? "allowing for aliasing"
                                                   : "in full");
  if (got->assignment != want->assignment)
    MISMATCH("grid assigned with %s%s (this run's: %s%s)",
      scheme_label(got->assignment),
      (got->assignment >> 8) ? ", interlaced" : "",
      scheme_label(want->assignment),
      (want->assignment >> 8) ? ", interlaced" : "");

  if (got->n_particles != want->n_particles ||
      !weight_matches(got->total_weight, want->total_weight))
    MISMATCH("%" PRIu64 " tracers of total weight %.17g (expected %" PRIu64
             " of %.17g)",
      got->n_particles, got->total_weight, want->n_particles,
      want->total_weight);

  if (want->is_survey) {
    if (got->random_n_particles != want->random_n_particles ||
        !weight_matches(got->random_total_weight, want->random_total_weight))
      MISMATCH("%" PRIu64 " randoms of total weight %.17g (expected %" PRIu64
               " of %.17g)",
        got->random_n_particles, got->random_total_weight,
        want->random_n_particles, want->random_total_weight);
    for (int k = 0; k < 3; k++) {
      if (got->offset[k] != want->offset[k])
        MISMATCH(
          "offset[%d] %g (expected %g)", k, got->offset[k], want->offset[k]);
    }
  }

  if (got->n_prior != want->n_prior || got->prior_crc32 != want->prior_crc32) {
    if (want->n_prior == 0)
      MISMATCH("started from %" PRIu64 " prior voids (this run has none)",
        got->n_prior);
    if (got->n_prior == 0)
      MISMATCH("started from no prior voids (this run has %" PRIu64 ")",
        want->n_prior);
    MISMATCH("started from %" PRIu64 " prior voids, checksum %08x (this "
             "run's: %" PRIu64 ", %08x)",
      got->n_prior, got->prior_crc32, want->n_prior, want->prior_crc32);
  }

#undef MISMATCH

  return SIF_OK;
}

/* --- public reader --- */

sif_catalogue_t* sif_finder_exodus_checkpoint_read(
  const char* filepath, sif_finder_exodus_checkpoint_t* header) {

  if (!filepath) {
    SIF_LOG_ERROR(TAG, "filepath: NULL");
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }

  sif_finder_exodus_checkpoint_t h;
  sif_real* radii = NULL;
  sif_catalogue_t* cat = NULL;

  int status = sif__exodus_checkpoint_load(filepath, &h, &radii, &cat);
  sif_free_aligned(radii);
  if (status != SIF_OK) {
    sif__error_status_set(status);
    return NULL;
  }

  if (h.is_survey &&
      (h.offset[0] != 0.0 || h.offset[1] != 0.0 || h.offset[2] != 0.0)) {
    const sif_real back[3] = {
      (sif_real)-h.offset[0], (sif_real)-h.offset[1], (sif_real)-h.offset[2]};
    status = sif_catalogue_translate(cat, back);
    if (status != SIF_OK) {
      sif_catalogue_free(cat);
      sif__error_status_set(status);
      return NULL;
    }
  }

  if (header)
    *header = h;
  return cat;
}

/* --- the description --- */

/* A run parameter stored widened from a float, at the float's precision: so
 * that -0.7 does not read as -0.69999999. */
static double as_float(double v) {
  char text[32];
  snprintf(text, sizeof(text), "%.7g", v);
  return strtod(text, NULL);
}

int sif__file_info_checkpoint(sif_file_info_t* info) {
  const char* path = info->path;
  FILE* file = fopen(path, "rb");
  if (!file)
    return sif__io_os_error(TAG, path, NULL, errno);

  /* The header and the ladder, as written: no checksum, and not the voids,
   * which are what the run has to read; the check (below) reads it whole. */
  sif_finder_exodus_checkpoint_t h;
  int status = SIF_OK;
  double r_hi = 0.0, r_lo = 0.0, r_next = 0.0;
  if (fread(&h, sizeof(h), 1, file) != 1 ||
      memcmp(h.magic, SIF_FINDER_CHECKPOINT_MAGIC, 4) != 0) {
    status = read_failed(path, "not an exodus checkpoint (no %s header)",
      SIF_FINDER_CHECKPOINT_MAGIC);
  } else if (h.byte_order != BYTE_ORDER_MARK) {
    status = read_failed(path, "written on a machine of the other byte order");
  } else {
    sif__finder_checkpoint_upgrade(&h);
    const size_t size = h.is_double ? 8 : 4;
    for (uint32_t i = 0; i < h.n_radii; i++) {
      unsigned char v[8];
      if (fread(v, size, 1, file) != 1)
        break;
      double r;
      if (h.is_double) {
        memcpy(&r, v, 8);
      } else {
        float f;
        memcpy(&f, v, 4);
        r = f;
      }
      r = h.is_double ? r : as_float(r);
      if (i == 0)
        r_hi = r;
      r_lo = r;
      if (i == h.next_rung)
        r_next = r;
    }
  }
  fclose(file);
  if (status != SIF_OK)
    return status;

  sif__file_info_detail(info, "version %u, %s precision", h.version,
    h.is_double ? "double" : "single");

  const sif_file_info_owner_t f = SIF__FILE_INFO_FILE;
  sif__file_info_meta_string(info, f, 0, "run", h.is_survey ? "survey" : "box");
  sif__file_info_meta_int(info, f, 0, "weighted", h.is_weighted);
  sif__file_info_meta_int(info, f, 0, "n_radii", h.n_radii);
  sif__file_info_meta_real(info, f, 0, "radius_max", r_hi);
  sif__file_info_meta_real(info, f, 0, "radius_min", r_lo);
  sif__file_info_meta_int(info, f, 0, "rungs_done", h.next_rung);
  if (h.next_rung < h.n_radii)
    sif__file_info_meta_real(info, f, 0, "next_radius", r_next);
  sif__file_info_meta_real(info, f, 0, "threshold", as_float(h.threshold));
  sif__file_info_meta_real(
    info, f, 0, "overlap_fraction", as_float(h.overlap_fraction));
  sif__file_info_meta_real(
    info, f, 0, "search_factor", (double)sif__finder_search_factor(h.options));
  sif__file_info_meta_string(info, f, 0, "centres", centres_label(h.options));
  if (h.smoothing != 0.0)
    sif__file_info_meta_real(info, f, 0, "smoothing", h.smoothing);
  sif__file_info_meta_int(
    info, f, 0, "extend_reach", (h.options & SIF_FINDER_EXTEND_REACH) != 0);
  sif__file_info_meta_string(
    info, f, 0, "overlap_rule", overlap_rule_label(h.options));
  sif__file_info_meta_string(info, f, 0, "overlap_radius",
    (h.options & SIF_FINDER_LAGRANGIAN_OVERLAP) ? "lagrangian" : "eulerian");
  sif__file_info_meta_string(info, f, 0, "ordering", order_label(h.options));
  sif__file_info_meta_string(info, f, 0, "deconvolution",
    (h.options & SIF_FINDER_KEEP_CIC_WINDOW)   ? "none"
    : (h.options & SIF_FINDER_ALIASING_WINDOW) ? "aliasing"
                                               : "full");
  sif__file_info_meta_int(info, f, 0, "grid_n_cells", h.grid_n_cells);
  sif__file_info_meta_real(info, f, 0, "box_length", h.box_length);
  /* As grid.assignment names them, and the .xgrid description. */
  static const char* const schemes[] = {"unknown", "ngp", "cic", "tsc", "pcs"};
  const uint32_t scheme = h.assignment & 0xffu;
  sif__file_info_meta_string(
    info, f, 0, "assignment", scheme < 5 ? schemes[scheme] : "unknown");
  sif__file_info_meta_int(info, f, 0, "interlaced", (h.assignment >> 8) & 1u);
  sif__file_info_meta_int(info, f, 0, "n_particles", (int64_t)h.n_particles);
  sif__file_info_meta_real(info, f, 0, "total_weight", h.total_weight);
  if (h.is_survey) {
    char offset[96];
    snprintf(offset, sizeof(offset), "%.8g, %.8g, %.8g", h.offset[0],
      h.offset[1], h.offset[2]);
    sif__file_info_meta_int(
      info, f, 0, "random_n_particles", (int64_t)h.random_n_particles);
    sif__file_info_meta_real(
      info, f, 0, "random_total_weight", h.random_total_weight);
    sif__file_info_meta_string(info, f, 0, "offset", offset);
  }
  sif__file_info_meta_int(info, f, 0, "n_prior", (int64_t)h.n_prior);

  const char* type = h.is_double ? "float64" : "float32";
  const uint32_t t = sif__file_info_table(info, "voids", h.n_voids);
  static const char* const cols[] = {"cx", "cy", "cz", "r"};
  for (int k = 0; k < 4; k++)
    sif__file_info_column(info, t, cols[k], type, 1, NULL);
  const uint64_t n = h.n_radii;
  sif__file_info_array(info, "radii", type, 1, &n);
  return SIF_OK;
}

/* --- the check --- */

/*
 * Loaded as a resume would load it -- the size against the header, the
 * checksum -- then the ladder and the voids: radii positive and the ladder
 * strictly decreasing, every centre finite, a box's voids inside the box.
 */
int sif__file_check_checkpoint(sif_file_check_t* c) {
  const char* path = c->info->path;
  sif__file_check_content(c, "exodus checkpoint");

  sif_finder_exodus_checkpoint_t h;
  sif_real* radii = NULL;
  sif_catalogue_t* cat = NULL;
  const int status = sif__exodus_checkpoint_load(path, &h, &radii, &cat);
  if (status == SIF_ERR_ALLOC)
    return status;
  if (status != SIF_OK)
    return SIF_OK; /* the loader said why */

  sif_file_stats_t* ladder = sif__file_check_array(c, 0);
  for (uint32_t i = 0; ladder && i < h.n_radii; i++)
    sif__file_stats_add(ladder, (double)radii[i]);
  for (uint32_t i = 1; i < h.n_radii; i++) {
    if (!(radii[i] < radii[i - 1])) {
      sif__file_check_problem(c, SIF_FILE_PROBLEM_ERROR,
        "%s: radii: rung %u is %g after %g (expected the ladder to decrease)",
        path, i, (double)radii[i], (double)radii[i - 1]);
      break;
    }
  }
  if (ladder && ladder->n > ladder->n_nonfinite && ladder->min <= 0.0)
    sif__file_check_problem(c, SIF_FILE_PROBLEM_ERROR,
      "%s: radii: smallest %g (expected every radius > 0)", path, ladder->min);

  const sif_real* cols[4] = {cat->cx, cat->cy, cat->cz, cat->radii};
  uint64_t outside = 0;
  for (int k = 0; k < 4; k++) {
    sif_file_stats_t* st = sif__file_check_column(c, 0, (uint32_t)k);
    for (uint64_t i = 0; st && i < cat->n_voids; i++) {
      const double v = (double)cols[k][i];
      sif__file_stats_add(st, v);
      /* The voids are where the finder works: the box, or the survey's. */
      if (k < 3 && (v < 0.0 || v > h.box_length))
        outside++;
    }
  }
  sif_file_stats_t* r = sif__file_check_column(c, 0, 3);
  for (int k = 0; k < 4; k++) {
    const sif_file_stats_t* st = sif__file_check_column(c, 0, (uint32_t)k);
    if (st && st->n_nonfinite)
      sif__file_check_problem(c, SIF_FILE_PROBLEM_ERROR,
        "%s: %s: %" PRIu64 " not finite", path,
        c->info->tables[0].columns[k].name, st->n_nonfinite);
  }
  if (r && r->n > r->n_nonfinite && r->min <= 0.0)
    sif__file_check_problem(c, SIF_FILE_PROBLEM_ERROR,
      "%s: r: smallest %g (expected every radius > 0)", path, r->min);
  if (outside)
    sif__file_check_problem(c, SIF_FILE_PROBLEM_WARNING,
      "%s: %" PRIu64 " centre coordinates outside [0, %g] (expected inside "
      "the box the finder searched)",
      path, outside, h.box_length);

  sif_free_aligned(radii);
  sif_catalogue_free(cat);
  return SIF_OK;
}
