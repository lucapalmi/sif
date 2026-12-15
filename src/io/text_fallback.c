/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * The writers' way out when the file cannot be written; see the header. The
 * dumps are the raw arrays and nothing more -- a comment header saying what the
 * columns are, then numbers numpy.loadtxt reads directly -- since their only
 * job is to keep the data. The catalogue and the power spectrum go through
 * their ordinary ASCII writers, so sif can also read them back.
 */

#include "io/text_fallback.h"

#include "io/internal.h"
#include "sif/io/catalogue_io.h"
#include "sif/io/power_spectrum_io.h"
#include "sif/utils/logger.h"

#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>

/* <path>.<product>.txt, which never collides with the path itself: a text file
 * under the name the caller gave an HDF5 or a FITS file would break whatever
 * reads it next, and confusingly. */
int sif__text_fallback_path(const sif__fallback_t* from, char* buf, size_t len,
  const char* filepath, const char* product) {
  const int n = snprintf(buf, len, "%s.%s.txt", filepath, product);
  if (n > 0 && (size_t)n < len)
    return SIF_OK;
  SIF_LOG_ERROR(from->tag, "%s.%s.txt: path longer than %zu characters",
    filepath, product, len - 1);
  return SIF_ERR_INVALID;
}

void sif__text_fallback_warn(
  const sif__fallback_t* from, const char* filepath, const char* dump) {
  if (!from->option) {
    SIF_LOG_WARNING(
      from->tag, "%s: not written; data saved as text in %s", filepath, dump);
    return;
  }
  SIF_LOG_WARNING(from->tag,
    "%s: not written, %s support not built; data saved as text in %s "
    "(rebuild with -D%s=ON)",
    filepath, from->format, dump, from->option);
}

/* Closes the dump and says whether every byte reached it: fprintf() reports
 * nothing useful per call, so the stream's error flag and the flush in
 * fclose() are what tell a full disk from a written file. */
int sif__text_fallback_close(
  const sif__fallback_t* from, FILE* f, const char* dump) {
  const bool ok = ferror(f) == 0;
  if (fclose(f) != 0 || !ok)
    return sif__io_os_error(from->tag, dump, "write", errno);
  return SIF_OK;
}

/* One profile set: its shape and edges as comments, then one row of n_bins
 * values per void. */
static int dump_profiles(const sif__fallback_t* from, const char* dump,
  const char* what, uint64_t n_voids, uint32_t n_bins, sif_real ext,
  int differential, const sif_real* r_edges, const sif_real* rows) {

  FILE* f = fopen(dump, "w");
  if (!f)
    return sif__io_os_error(from->tag, dump, NULL, errno);

  fprintf(f, "# sif %s: n_voids %" PRIu64 ", n_bins %u, ext " SIF_PRI_REAL,
    what, n_voids, n_bins, ext);
  if (differential >= 0)
    fprintf(f, ", differential %d", differential);
  fprintf(f, "\n# r_edges (units of each void's radius):");
  for (uint32_t b = 0; b <= n_bins; b++)
    fprintf(f, " " SIF_PRI_REAL, r_edges[b]);
  fprintf(f, "\n# one row per void, one column per bin\n");

  for (uint64_t v = 0; v < n_voids; v++) {
    const sif_real* row = rows + v * n_bins;
    for (uint32_t b = 0; b < n_bins; b++)
      fprintf(f, b ? " " SIF_PRI_REAL : SIF_PRI_REAL, row[b]);
    fputc('\n', f);
  }

  return sif__text_fallback_close(from, f, dump);
}

/* --- writers --- */

int sif__text_fallback_catalogue(const sif__fallback_t* from,
  const char* filepath, const sif_catalogue_t* catalogue) {
  if (!filepath || !catalogue) {
    SIF_LOG_ERROR(from->tag, "sif_catalogue_write: NULL argument");
    return SIF_ERR_INVALID;
  }

  char dump[4096];
  if (sif__text_fallback_path(
        from, dump, sizeof(dump), filepath, "catalogue") != SIF_OK)
    return SIF_ERR_INVALID;

  const int status = sif_catalogue_write_ascii(dump, catalogue);
  if (status == SIF_OK)
    sif__text_fallback_warn(from, filepath, dump);
  return status;
}

int sif__text_fallback_profiles(const sif__fallback_t* from,
  const char* filepath, const sif_density_profiles_t* dens,
  const sif_velocity_profiles_t* vel) {

  if (!filepath || (!dens && !vel)) {
    SIF_LOG_ERROR(
      from->tag, "sif_profiles_write: needs a path and a profile set");
    return SIF_ERR_INVALID;
  }

  char dump[4096];

  if (dens) {
    if (sif__text_fallback_path(
          from, dump, sizeof(dump), filepath, "density_profiles") != SIF_OK ||
        dump_profiles(from, dump, "density profiles", dens->n_voids,
          dens->n_bins, dens->ext, dens->differential ? 1 : 0, dens->r_edges,
          dens->profiles) != SIF_OK)
      return SIF_ERR_IO;
    sif__text_fallback_warn(from, filepath, dump);
  }

  if (vel) {
    if (sif__text_fallback_path(
          from, dump, sizeof(dump), filepath, "velocity_profiles") != SIF_OK ||
        dump_profiles(from, dump, "velocity profiles", vel->n_voids,
          vel->n_bins, vel->ext, -1, vel->r_edges, vel->v_rad) != SIF_OK)
      return SIF_ERR_IO;
    sif__text_fallback_warn(from, filepath, dump);
  }

  return SIF_OK;
}

int sif__text_fallback_size_function(const sif__fallback_t* from,
  const char* filepath, const sif_size_function_t* vsf) {

  if (!filepath || !vsf) {
    SIF_LOG_ERROR(from->tag, "sif_size_function_write: NULL argument");
    return SIF_ERR_INVALID;
  }

  char dump[4096];
  if (sif__text_fallback_path(
        from, dump, sizeof(dump), filepath, "size_function") != SIF_OK)
    return SIF_ERR_INVALID;

  FILE* f = fopen(dump, "w");
  if (!f)
    return sif__io_os_error(from->tag, dump, NULL, errno);

  const bool linear = (vsf->options & SIF__VSF_BIN_MASK) == SIF_VSF_BIN_LINEAR;

  fprintf(f,
    "# sif size function: n_bins %u, binning %s (vsf per unit %s), options "
    "%u\n# r_lo r_hi r_centre counts vsf err\n",
    vsf->n_bins, linear ? "linear" : "ln", linear ? "R" : "ln R",
    (unsigned)vsf->options);

  for (uint32_t b = 0; b < vsf->n_bins; b++) {
    fprintf(f,
      SIF_PRI_REAL " " SIF_PRI_REAL " " SIF_PRI_REAL " %" PRIu64
                   " " SIF_PRI_REAL " " SIF_PRI_REAL "\n",
      vsf->r_edges[b], vsf->r_edges[b + 1], vsf->r_centres[b], vsf->counts[b],
      vsf->vsf[b], vsf->err[b]);
  }

  const int status = sif__text_fallback_close(from, f, dump);
  if (status == SIF_OK)
    sif__text_fallback_warn(from, filepath, dump);
  return status;
}

int sif__text_fallback_power_spectrum(const sif__fallback_t* from,
  const char* filepath, const sif_power_spectrum_t* ps) {

  if (!filepath || !ps) {
    SIF_LOG_ERROR(from->tag, "sif_power_spectrum_write: NULL argument");
    return SIF_ERR_INVALID;
  }

  char dump[4096];
  if (sif__text_fallback_path(
        from, dump, sizeof(dump), filepath, "power_spectrum") != SIF_OK)
    return SIF_ERR_INVALID;

  /* sif's own text format, so the dump reads back with
   * sif_power_spectrum_read_ascii(). */
  const int status = sif_power_spectrum_write_ascii(dump, ps);
  if (status == SIF_OK)
    sif__text_fallback_warn(from, filepath, dump);
  return status;
}
