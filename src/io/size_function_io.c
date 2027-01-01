/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/io/size_function_io.h"

#include "io/internal.h"
#include "sif/utils/logger.h"
#include "structures/results_internal.h"
#include "utils/meta.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAG "io.size_function"

/* The first line, which says what the file holds. */
#define SIGNATURE     "# sif size function"
#define SIGNATURE_SET "# sif size function set"

/*
 * The text layout: the signature, a header of "#key=value" comments -- the
 * names HDF5 gives them, then the metadata -- the names of the columns, and a
 * row per bin. A row of the covariance goes with its bin, and so do the bin's
 * counts in each region, so that it is all one table, which numpy.loadtxt
 * reads as it is. Their names carry the number of columns they take,
 * "covariance[12]". A set has the bins of its size functions one after the
 * other, numbered from 1 in the first column, and the covariance of them all.
 */

/* --- writing --- */

static void put_name(FILE* f, const char* key, const char* name) {
  if (name)
    fprintf(f, "#%s=\"%s\"\n", key, name);
}

/* The bins of @p vsf, end to end if n_bins says it is a set. */
static int write_table(const char* path, const sif_size_function_t* vsf,
  const uint32_t* n_bins, uint32_t n_vsfs) {

  sif__replace_t out;
  FILE* f = sif__replace_fopen(&out, TAG, path, "w");
  if (!f)
    return SIF_ERR_IO;

  const size_t b = vsf->n_bins;
  fprintf(f, "%s\n", n_bins ? SIGNATURE_SET : SIGNATURE);
  if (n_bins)
    fprintf(f, "#n_vsfs=%u\n", n_vsfs);
  fprintf(f, "#n_bins=%u\n", vsf->n_bins);
  put_name(f, "units", sif__vsf_units_name(vsf->units));
  put_name(f, "source", sif__vsf_source_name(vsf->source));
  put_name(f, "join", sif__vsf_join_name(vsf->join));
  fprintf(f, "#n_boxes=%u\n#volume=", vsf->n_boxes);
  sif__io_put_real(f, vsf->volume);
  fputc('\n', f);
  if (vsf->covariance) {
    put_name(f, "method", sif__vsf_method_name(vsf->method));
    fprintf(f, "#regions_per_side=%u\n#n_regions=%u\n", vsf->regions_per_side,
      vsf->n_regions);
  }
  if (vsf->domain)
    fprintf(f,
      "#emulator_in_domain=%d\n#emulator_n_bins_outside=%u\n"
      "#emulator_nu_origin=" SIF_PRI_REAL
      "\n#emulator_first_step_mass=" SIF_PRI_REAL
      "\n#emulator_expected_error=" SIF_PRI_REAL "\n",
      vsf->domain->in_domain ? 1 : 0, vsf->domain->n_bins_outside,
      vsf->domain->nu_origin, vsf->domain->first_step_mass,
      vsf->domain->expected_error);
  if (vsf->domain && vsf->domain->emulator_version)
    fprintf(f, "#emulator_version=%u\n", vsf->domain->emulator_version);

  for (uint32_t m = 0; m < sif__meta_count(&vsf->_meta); m++) {
    const sif__meta_entry_t* e = sif__meta_entry(&vsf->_meta, m);
    fprintf(f, "#%s=", e->key);
    if (e->kind == SIF_META_INT)
      fprintf(f, "%" PRId64, e->i);
    else if (e->kind == SIF_META_REAL)
      sif__io_put_real(f, e->d);
    else
      fprintf(f, "\"%s\"", e->text);
    fputc('\n', f);
  }

  fprintf(f, "#%sr_low r_high r_centre value%s%s%s",
    n_bins ? "size_function " : "", vsf->counts ? " count" : "",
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
  return sif__replace_fclose(&out, TAG, f);
}

int sif_size_function_write_ascii(
  const char* filepath, const sif_size_function_t* vsf) {
  if (!filepath || !vsf) {
    SIF_LOG_ERROR(TAG, "sif_size_function_write_ascii: NULL argument");
    return SIF_ERR_INVALID;
  }
  const int status = write_table(filepath, vsf, NULL, 1);
  if (status == SIF_OK)
    SIF_LOG_INFO(TAG, "%s: size function saved (ASCII)", filepath);
  return status;
}

int sif_size_function_set_write_ascii(
  const char* filepath, const sif_size_function_set_t* set) {
  if (!filepath || !set) {
    SIF_LOG_ERROR(TAG, "sif_size_function_set_write_ascii: NULL argument");
    return SIF_ERR_INVALID;
  }
  uint32_t* n_bins = NULL;
  sif_size_function_t* joined =
    sif__size_function_set_joined(TAG, set, &n_bins);
  if (!joined)
    return SIF_ERR_INVALID;
  const int status = write_table(filepath, joined, n_bins, set->n_vsfs);
  sif_size_function_free(joined);
  free(n_bins);
  if (status == SIF_OK)
    SIF_LOG_INFO(TAG, "%s: set of %u size functions saved (ASCII)", filepath,
      set->n_vsfs);
  return status;
}

/* --- reading --- */

/* Separators between values. */
static const char SEPARATORS[] = " \t\r\n,";

/* The header as it is, sif's own keys included. */
static const sif__meta_owner_t HEADER = {TAG, "header value", NULL, NULL};

typedef enum {
  COL_INDEX = 0,
  COL_R_LOW,
  COL_R_HIGH,
  COL_R_CENTRE,
  COL_VALUE,
  COL_COUNT,
  COL_POISSON_ERROR,
  COL_EFFECTIVE_VOLUME,
  COL_COVARIANCE,
  COL_REGION_COUNTS,
  N_COLS
} column_t;

static const char* const COLUMNS[N_COLS] = {"size_function", "r_low", "r_high",
  "r_centre", "value", "count", "poisson_error", "effective_volume",
  "covariance", "region_counts"};

typedef struct {
  const char* path;
  FILE* f;
  char* line;
  size_t cap;
  uint64_t lineno;
} reader_t;

/* The next line that is not blank, without the blanks around it; NULL at the
 * end of the file. */
static char* next_line(reader_t* in) {
  ssize_t len;
  while ((len = getline(&in->line, &in->cap, in->f)) >= 0) {
    in->lineno++;
    char* p = in->line;
    char* end = p + len;
    while (end > p && isspace((unsigned char)end[-1]))
      *--end = '\0';
    p += strspn(p, " \t");
    if (*p)
      return p;
  }
  return NULL;
}

/* A count the header has to give, at least 1. */
static int need_count(
  const reader_t* in, const sif_meta_t* h, const char* key, uint32_t* out) {
  const int64_t v = sif__meta_int_get(h, key);
  if (sif__meta_kind(h, key) == SIF_META_MISSING) {
    SIF_LOG_ERROR(TAG, "%s: %s: missing", in->path, key);
    return SIF_ERR_IO;
  }
  if (sif__meta_kind(h, key) != SIF_META_INT || v < 1 || v > UINT32_MAX) {
    SIF_LOG_ERROR(
      TAG, "%s: %s: not a count (expected at least 1)", in->path, key);
    return SIF_ERR_IO;
  }
  *out = (uint32_t)v;
  return SIF_OK;
}

/* A count, 0 if it is not there. */
static uint32_t count_of(const sif_meta_t* h, const char* key) {
  const int64_t v = sif__meta_int_get(h, key);
  return v < 0 || v > UINT32_MAX ? 0 : (uint32_t)v;
}

/* A header value naming one of an enum's, @p absent if it is not there. */
static int enum_of(const reader_t* in, const sif_meta_t* h, const char* key,
  int (*parse)(const char*), int absent, int* out) {
  *out = absent;
  if (sif__meta_kind(h, key) == SIF_META_MISSING)
    return SIF_OK;
  const char* text = sif__meta_string_get(h, key);
  if (text && (*out = parse(text)) >= 0)
    return SIF_OK;
  SIF_LOG_ERROR(TAG, "%s: %s: unknown value '%s'", in->path, key,
    text ? text : "(a number)");
  return SIF_ERR_IO;
}

/* What the header says, sif's own keys and the metadata, into @p vsf. */
static int read_header(
  const reader_t* in, const sif_meta_t* h, sif_size_function_t* vsf) {

  int units = 0, source = 0, join = 0, method = 0;
  if (enum_of(in, h, "units", sif__vsf_units_parse, -1, &units) != SIF_OK ||
      enum_of(in, h, "source", sif__vsf_source_parse, SIF_VSF_SOURCE_UNKNOWN,
        &source) != SIF_OK ||
      enum_of(in, h, "join", sif__vsf_join_parse, SIF_VSF_JOIN_NONE, &join) !=
        SIF_OK ||
      enum_of(in, h, "method", sif__vsf_method_parse, SIF_VSF_METHOD_NONE,
        &method) != SIF_OK)
    return SIF_ERR_IO;
  if (units < 0) {
    SIF_LOG_ERROR(TAG, "%s: units: missing", in->path);
    return SIF_ERR_IO;
  }
  vsf->units = (sif_vsf_units_t)units;
  vsf->source = (sif_vsf_source_t)source;
  vsf->join = (sif_vsf_join_t)join;
  vsf->n_boxes = count_of(h, "n_boxes");
  vsf->volume = sif__meta_real_get(h, "volume");
  if (vsf->covariance) {
    vsf->method = (sif_vsf_method_t)method;
    vsf->regions_per_side = count_of(h, "regions_per_side");
  }

  if (sif__meta_kind(h, "emulator_in_domain") != SIF_META_MISSING) {
    const sif_emu_domain_t domain = {
      sif__meta_int_get(h, "emulator_in_domain") != 0,
      count_of(h, "emulator_n_bins_outside"),
      (sif_real)sif__meta_real_get(h, "emulator_nu_origin"),
      (sif_real)sif__meta_real_get(h, "emulator_first_step_mass"),
      (sif_real)sif__meta_real_get(h, "emulator_expected_error"),
      count_of(h, "emulator_version")};
    const int status = sif__size_function_domain_set(vsf, &domain);
    if (status != SIF_OK)
      return status;
  }

  const sif__meta_owner_t* owner = sif__size_function_meta_owner();
  for (uint32_t m = 0; m < sif__meta_count(h); m++) {
    const sif__meta_entry_t* e = sif__meta_entry(h, m);
    if (!sif__meta_key_ok(owner, e->key))
      continue;
    const int status = sif__meta_put(&vsf->_meta, owner, e->key, e);
    if (status != SIF_OK)
      return status;
  }
  return SIF_OK;
}

/* The table's columns: what each is and how many it takes. */
typedef struct {
  column_t is[N_COLS];
  uint32_t width[N_COLS];
  int n;
  bool has[N_COLS];
} layout_t;

/* The line that names the columns. */
static int read_names(const reader_t* in, const char* names, uint32_t n_bins,
  uint32_t n_regions, bool set, layout_t* l) {

  memset(l, 0, sizeof *l);
  for (const char* p = names ? names + strspn(names, SEPARATORS) : ""; *p;
    p += strspn(p, SEPARATORS)) {
    const size_t len = strcspn(p, SEPARATORS);
    const size_t name = strcspn(p, "[ \t\r\n,");
    int c = 0;
    while (c < N_COLS &&
           !(strlen(COLUMNS[c]) == name && strncmp(p, COLUMNS[c], name) == 0))
      c++;
    if (c == N_COLS || l->has[c] || (c == COL_INDEX && !set)) {
      SIF_LOG_ERROR(TAG, "%s: column '%.*s': %s", in->path, (int)len, p,
        c < N_COLS && l->has[c] ? "named twice" : "not one of a size function");
      return SIF_ERR_IO;
    }
    const uint32_t width = c == COL_COVARIANCE      ? n_bins
                           : c == COL_REGION_COUNTS ? n_regions
                                                    : 1;
    const unsigned long given = p[name] == '[' ? strtoul(p + name + 1, NULL, 10)
                                               : 1;
    if (given != width) {
      SIF_LOG_ERROR(TAG, "%s: column '%.*s': width %lu (expected %u)", in->path,
        (int)len, p, given, width);
      return SIF_ERR_IO;
    }
    l->has[c] = true;
    l->is[l->n] = (column_t)c;
    l->width[l->n++] = width;
    p += len;
  }

  const bool covariance = l->has[COL_COVARIANCE] || l->has[COL_REGION_COUNTS];
  const bool measured =
    l->has[COL_COUNT] || l->has[COL_POISSON_ERROR] || covariance;
  for (int c = 0; c < N_COLS; c++) {
    const bool need = c == COL_INDEX              ? set
                      : c <= COL_VALUE            ? true
                      : c <= COL_POISSON_ERROR    ? set || measured
                      : c == COL_EFFECTIVE_VOLUME ? false
                                                  : set || covariance;
    if (need && !l->has[c]) {
      SIF_LOG_ERROR(TAG, "%s: column '%s': missing", in->path, COLUMNS[c]);
      return SIF_ERR_IO;
    }
  }
  return SIF_OK;
}

/* One value of column @p c into bin @p i, of size function @p v. */
static bool read_value(sif_size_function_t* vsf, column_t c, size_t i,
  uint32_t v, uint32_t k, const char* text, char** end) {
  const size_t b = vsf->n_bins;
  if (c == COL_COUNT || c == COL_REGION_COUNTS) {
    errno = 0;
    const unsigned long long n = strtoull(text, end, 10);
    if (*text == '-' || errno == ERANGE)
      return false;
    if (c == COL_COUNT)
      vsf->counts[i] = (uint64_t)n;
    else
      vsf->region_counts[k * b + i] = (uint64_t)n;
    return true;
  }
  if (c == COL_COVARIANCE) {
    vsf->covariance[i * b + k] = strtod(text, end);
    return true;
  }
  const sif_real x = sizeof(sif_real) == 4 ? (sif_real)strtof(text, end)
                                           : (sif_real)strtod(text, end);
  switch (c) {
  case COL_R_LOW:
    vsf->r_edges[i + v] = x;
    break;
  case COL_R_HIGH:
    vsf->r_edges[i + v + 1] = x;
    break;
  case COL_R_CENTRE:
    vsf->r_centres[i] = x;
    break;
  case COL_VALUE:
    vsf->values[i] = x;
    break;
  case COL_POISSON_ERROR:
    vsf->poisson_error[i] = x;
    break;
  case COL_EFFECTIVE_VOLUME:
    vsf->effective_volume[i] = x;
    break;
  default:
    break;
  }
  return true;
}

/* The size function a row belongs to, from 0: the row before's or the next
 * one. -1, logged. */
static int64_t read_index(const reader_t* in, const layout_t* l,
  const char* text, uint32_t before, bool first, uint32_t n_vsfs) {
  const char* p = text;
  uint32_t skip = 0;
  for (int c = 0; l->is[c] != COL_INDEX; c++)
    skip += l->width[c];
  for (; skip > 0 && *p; skip--) {
    p += strcspn(p, SEPARATORS);
    p += strspn(p, SEPARATORS);
  }
  char* end;
  const unsigned long index = strtoul(p, &end, 10);
  const uint32_t lowest = first ? 1 : before + 1;
  const uint32_t highest = first ? 1 : before + 2;
  if (end == p || (*end && !strchr(SEPARATORS, *end)) || index < lowest ||
      index > highest || index > n_vsfs) {
    SIF_LOG_ERROR(TAG,
      "%s:%" PRIu64 ": size_function: '%.*s' (expected 1 to %u, in order)",
      in->path, in->lineno, (int)strcspn(p, SEPARATORS), p, n_vsfs);
    return -1;
  }
  return (int64_t)index - 1;
}

/* A row, all of it. */
static int read_row(const reader_t* in, const layout_t* l, const char* text,
  size_t i, uint32_t v, sif_size_function_t* vsf) {
  uint32_t column = 0, expected = 0;
  for (int c = 0; c < l->n; c++)
    expected += l->width[c];

  const char* p = text;
  for (int c = 0; c < l->n; c++)
    for (uint32_t k = 0; k < l->width[c]; k++) {
      if (!*p) {
        SIF_LOG_ERROR(TAG, "%s:%" PRIu64 ": %u columns (expected %u)", in->path,
          in->lineno, column, expected);
        return SIF_ERR_IO;
      }
      column++;
      const size_t len = strcspn(p, SEPARATORS);
      char* end = (char*)p + len;
      if ((l->is[c] != COL_INDEX &&
            !read_value(vsf, l->is[c], i, v, k, p, &end)) ||
          len == 0 || end != p + len) {
        SIF_LOG_ERROR(TAG,
          "%s:%" PRIu64 ": column %u (%s): '%.*s' (expected a %s)", in->path,
          in->lineno, column, COLUMNS[l->is[c]], (int)len, p,
          l->is[c] == COL_COUNT || l->is[c] == COL_REGION_COUNTS ? "count"
                                                                 : "number");
        return SIF_ERR_IO;
      }
      p += len;
      p += strspn(p, SEPARATORS);
    }
  if (*p) {
    SIF_LOG_ERROR(TAG, "%s:%" PRIu64 ": more than %u columns", in->path,
      in->lineno, expected);
    return SIF_ERR_IO;
  }
  return SIF_OK;
}

/* The rows, from @p text, the first of them; the bins of each size function
 * into n_bins if there is a column that numbers them. */
static int read_rows(reader_t* in, const layout_t* l, const char* text,
  sif_size_function_t* vsf, uint32_t* n_bins, uint32_t n_vsfs) {
  size_t i = 0;
  uint32_t v = 0;
  for (; text; text = next_line(in)) {
    if (*text == '#')
      continue;
    if (i == vsf->n_bins) {
      SIF_LOG_ERROR(TAG, "%s: more rows than n_bins (%u)", in->path,
        vsf->n_bins);
      return SIF_ERR_IO;
    }
    bool starts = i == 0;
    if (n_bins) {
      const int64_t index = read_index(in, l, text, v, i == 0, n_vsfs);
      if (index < 0)
        return SIF_ERR_IO;
      starts = starts || (uint32_t)index != v;
      v = (uint32_t)index;
      n_bins[v]++;
    }
    /* A bin starts where the one before ends: its lower edge is there. */
    const sif_real edge = starts ? 0 : vsf->r_edges[i + v];
    if (read_row(in, l, text, i, v, vsf) != SIF_OK)
      return SIF_ERR_IO;
    if (!starts && vsf->r_edges[i + v] != edge) {
      SIF_LOG_ERROR(TAG,
        "%s:%" PRIu64 ": r_low: " SIF_PRI_REAL " (expected " SIF_PRI_REAL
        ", the r_high before it)",
        in->path, in->lineno, vsf->r_edges[i + v], edge);
      return SIF_ERR_IO;
    }
    i++;
  }
  if (ferror(in->f))
    return sif__io_os_error(TAG, in->path, "read", errno);
  if (i < vsf->n_bins || v + 1 < n_vsfs) {
    SIF_LOG_ERROR(TAG, "%s: %zu rows, %u size function%s (expected %u and %u)",
      in->path, i, v + 1, v == 0 ? "" : "s", vsf->n_bins, n_vsfs);
    return SIF_ERR_IO;
  }
  return SIF_OK;
}

/* The table of a file, end to end if it is a set, whose bins go into *n_bins,
 * released with free. NULL, logged. */
static sif_size_function_t* read_table(
  const char* path, bool set, uint32_t** n_bins, uint32_t* n_vsfs) {

  if (sif__io_check_readable(TAG, path, NULL) != SIF_OK)
    return NULL;
  reader_t in = {path, fopen(path, "r"), NULL, 0, 0};
  if (!in.f) {
    (void)sif__io_os_error(TAG, path, NULL, errno);
    return NULL;
  }

  sif_meta_t h = sif__meta_empty();
  char* names = NULL;
  sif_size_function_t* vsf = NULL;
  bool ok = false;

  /* 1. What it holds. */
  const char* text = next_line(&in);
  const bool is_set = text && strcmp(text, SIGNATURE_SET) == 0;
  if (!is_set && !(text && strcmp(text, SIGNATURE) == 0)) {
    SIF_LOG_ERROR(TAG, "%s: not a size function saved by sif", path);
    goto done;
  }
  if (is_set != set) {
    SIF_LOG_ERROR(TAG, "%s: %s (expected %s)", path,
      is_set ? "a set of size functions" : "one size function",
      set ? "a set" : "only one");
    goto done;
  }

  /* 2. The header, up to the first row: the last comment that is not a value
   * names the columns. */
  char* line;
  while ((line = next_line(&in)) && *line == '#') {
    line++;
    line += strspn(line, " \t");
    if (sif__io_parse_meta(TAG, line, &h, &HEADER, path, in.lineno))
      continue;
    free(names);
    names = strdup(line);
    if (!names) {
      SIF_LOG_ERROR(TAG, "%s: out of memory", path);
      goto done;
    }
  }

  uint32_t total = 0, n_regions = 0;
  layout_t l;
  *n_vsfs = 1;
  if (need_count(&in, &h, "n_bins", &total) != SIF_OK ||
      (set && need_count(&in, &h, "n_vsfs", n_vsfs) != SIF_OK))
    goto done;
  if (sif__meta_kind(&h, "n_regions") != SIF_META_MISSING &&
      need_count(&in, &h, "n_regions", &n_regions) != SIF_OK)
    goto done;
  if (*n_vsfs > total) {
    SIF_LOG_ERROR(TAG, "%s: n_vsfs: %u (n_bins is %u)", path, *n_vsfs, total);
    goto done;
  }
  if (read_names(&in, names, total, n_regions, set, &l) != SIF_OK)
    goto done;

  /* 3. The bins. */
  vsf = l.has[COL_COVARIANCE]
          ? sif__size_function_joined_alloc(total, *n_vsfs, n_regions)
          : sif__size_function_alloc(total, l.has[COL_COUNT]);
  if (!vsf || (l.has[COL_EFFECTIVE_VOLUME] &&
                sif__size_function_reserve_effective_volume(vsf) != SIF_OK))
    goto done;
  if (set) {
    *n_bins = calloc(*n_vsfs, sizeof **n_bins);
    if (!*n_bins) {
      SIF_LOG_ERROR(TAG, "%s: out of memory", path);
      goto done;
    }
  }
  ok = read_header(&in, &h, vsf) == SIF_OK &&
       read_rows(&in, &l, line, vsf, set ? *n_bins : NULL, *n_vsfs) == SIF_OK;

done:
  fclose(in.f);
  free(in.line);
  free(names);
  sif__meta_clear(&h);
  if (ok)
    return vsf;
  sif_size_function_free(vsf);
  return NULL;
}

sif_size_function_t* sif_size_function_read_ascii(const char* filepath) {
  if (!filepath) {
    SIF_LOG_ERROR(TAG, "sif_size_function_read_ascii: NULL path");
    return NULL;
  }
  uint32_t n_vsfs;
  sif_size_function_t* vsf = read_table(filepath, false, NULL, &n_vsfs);
  if (vsf)
    SIF_LOG_INFO(TAG, "%s: size function loaded (ASCII, %u bins)", filepath,
      vsf->n_bins);
  return vsf;
}

sif_size_function_set_t* sif_size_function_set_read_ascii(
  const char* filepath) {
  if (!filepath) {
    SIF_LOG_ERROR(TAG, "sif_size_function_set_read_ascii: NULL path");
    return NULL;
  }
  uint32_t* n_bins = NULL;
  uint32_t n_vsfs = 0;
  sif_size_function_t* joined = read_table(filepath, true, &n_bins, &n_vsfs);
  sif_size_function_set_t* set =
    joined ? sif__size_function_set_split(joined, n_bins, n_vsfs) : NULL;
  sif_size_function_free(joined);
  free(n_bins);
  if (set)
    SIF_LOG_INFO(TAG, "%s: set of %u size functions loaded (ASCII)", filepath,
      n_vsfs);
  return set;
}
