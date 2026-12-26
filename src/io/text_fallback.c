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
#include "structures/results_internal.h"

#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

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

/* One row per bin, with the columns the size function has; a set's bins one
 * size function after the other, numbered from 1 in the first column. */
static int dump_size_function(const sif__fallback_t* from, const char* dump,
  const sif_size_function_t* vsf, const uint32_t* n_bins, uint32_t n_vsfs) {

  FILE* f = fopen(dump, "w");
  if (!f)
    return sif__io_os_error(from->tag, dump, NULL, errno);

  const size_t b = vsf->n_bins;
  const char* names[] = {sif__vsf_source_name(vsf->source),
    sif__vsf_join_name(vsf->join), sif__vsf_method_name(vsf->method)};
  fprintf(f,
    "# sif size function%s: n_bins %u, units %s, source %s, join %s, n_boxes "
    "%u, volume %.17g\n",
    n_bins ? " set" : "", vsf->n_bins, sif__vsf_units_name(vsf->units),
    names[0] ? names[0] : "unknown", names[1] ? names[1] : "none", vsf->n_boxes,
    vsf->volume);
  if (vsf->covariance)
    fprintf(f, "# method %s, regions_per_side %u, n_regions %u\n",
      names[2] ? names[2] : "none", vsf->regions_per_side, vsf->n_regions);
  if (vsf->domain)
    fprintf(f,
      "# emulator: in_domain %d, n_bins_outside %u, nu_origin " SIF_PRI_REAL
      ", first_step_mass " SIF_PRI_REAL ", expected_error " SIF_PRI_REAL "\n",
      vsf->domain->in_domain, vsf->domain->n_bins_outside,
      vsf->domain->nu_origin, vsf->domain->first_step_mass,
      vsf->domain->expected_error);

  fprintf(f, "#%s r_low r_high r_centre value%s%s%s",
    n_bins ? " size_function" : "", vsf->counts ? " count" : "",
    vsf->poisson_error ? " poisson_error" : "",
    vsf->effective_volume ? " effective_volume" : "");
  if (vsf->covariance)
    fprintf(
      f, " covariance[%u] region_counts[%u]", vsf->n_bins, vsf->n_regions);
  fputc('\n', f);

  size_t i = 0;
  for (uint32_t v = 0; v < n_vsfs; v++) {
    const size_t end = i + (n_bins ? n_bins[v] : b);
    for (; i < end; i++) {
      if (n_bins)
        fprintf(f, "%u ", v + 1);
      fprintf(f,
        SIF_PRI_REAL " " SIF_PRI_REAL " " SIF_PRI_REAL " " SIF_PRI_REAL,
        vsf->r_edges[i + v], vsf->r_edges[i + v + 1], vsf->r_centres[i],
        vsf->values[i]);
      if (vsf->counts)
        fprintf(f, " %" PRIu64, vsf->counts[i]);
      if (vsf->poisson_error)
        fprintf(f, " " SIF_PRI_REAL, vsf->poisson_error[i]);
      if (vsf->effective_volume)
        fprintf(f, " " SIF_PRI_REAL, vsf->effective_volume[i]);
      for (size_t j = 0; vsf->covariance && j < b; j++)
        fprintf(f, " %.17g", vsf->covariance[i * b + j]);
      for (size_t r = 0; vsf->covariance && r < vsf->n_regions; r++)
        fprintf(f, " %" PRIu64, vsf->region_counts[r * b + i]);
      fputc('\n', f);
    }
  }
  return sif__text_fallback_close(from, f, dump);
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

  const int status = dump_size_function(from, dump, vsf, NULL, 1);
  if (status == SIF_OK)
    sif__text_fallback_warn(from, filepath, dump);
  return status;
}

int sif__text_fallback_size_function_set(const sif__fallback_t* from,
  const char* filepath, const sif_size_function_set_t* set) {

  if (!filepath || !set) {
    SIF_LOG_ERROR(from->tag, "sif_size_function_set_write: NULL argument");
    return SIF_ERR_INVALID;
  }

  char dump[4096];
  if (sif__text_fallback_path(
        from, dump, sizeof(dump), filepath, "size_function_set") != SIF_OK)
    return SIF_ERR_INVALID;

  uint32_t* n_bins = NULL;
  sif_size_function_t* joined =
    sif__size_function_set_joined(from->tag, set, &n_bins);
  if (!joined)
    return SIF_ERR_INVALID;
  const int status =
    dump_size_function(from, dump, joined, n_bins, set->n_vsfs);
  sif_size_function_free(joined);
  free(n_bins);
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
