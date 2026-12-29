/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/io/power_spectrum_io.h"

#include "internal.h"
#include "sif/utils/logger.h"
#include "structures/power_spectrum_internal.h"
#include "utils/logger_internal.h"
#include "utils/meta.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define TAG "io.power_spectrum"

/* The first line of every file sif writes: only a file that starts with it
 * has a header the reader trusts, so another code's "# units = Mpc/h" is a
 * comment, not a value. */
#define SIGNATURE "# sif power spectrum"

/*
 * The text layout: the signature, a header of "#key=value" comments -- the
 * counts, the units, what the spectrum is, "#param name=value" for each
 * parameter and "#z=..." for the redshifts -- then the names of the columns and
 * one row per k: k first, one P column per redshift and, when the spectrum has
 * them, n_modes and shot_noise. Everything is behind '#', so numpy.loadtxt
 * reads the rows as they are.
 */

/* The names of a measurement's columns. */
#define COL_MODES "n_modes"
#define COL_NOISE "shot_noise"

/* --- writing --- */

int sif_power_spectrum_write_ascii(
  const char* filepath, const sif_power_spectrum_t* ps) {
  if (!filepath || !ps) {
    SIF_LOG_ERROR(TAG, "sif_power_spectrum_write_ascii: NULL argument");
    return SIF_ERR_INVALID;
  }
  if (sif_power_spectrum_check(ps) != SIF_OK)
    return SIF_ERR_INVALID;

  sif__replace_t out;
  FILE* f = sif__replace_fopen(&out, TAG, filepath, "w");
  if (!f)
    return SIF_ERR_IO;

  fprintf(f, SIGNATURE "\n#n_k=%u\n#n_z=%u\n#units=\"%s\"\n", ps->n_k, ps->n_z,
    sif__pk_units_name(ps->units));
  const char* const names[] = {"kind", "species", "backend",
    "backend_version"};
  const char* const values[] = {ps->kind, ps->species, ps->backend,
    ps->backend_version};
  for (int i = 0; i < 4; i++)
    if (values[i])
      fprintf(f, "#%s=\"%s\"\n", names[i], values[i]);

  for (uint32_t m = 0; m < sif__meta_count(&ps->_params); m++) {
    const sif__meta_entry_t* e = sif__meta_entry(&ps->_params, m);
    fprintf(f, "#param %s=", e->key);
    if (e->kind == SIF_META_INT)
      fprintf(f, "%" PRId64, e->i);
    else if (e->kind == SIF_META_REAL)
      sif__io_put_real(f, e->d);
    else
      fprintf(f, "\"%s\"", e->text);
    fputc('\n', f);
  }

  fputs("#z=", f);
  for (uint32_t iz = 0; iz < ps->n_z; iz++)
    fprintf(f, iz ? " " SIF_PRI_REAL : SIF_PRI_REAL, ps->z[iz]);
  fputs("\n#k", f);
  for (uint32_t iz = 0; iz < ps->n_z; iz++)
    fputs(" pk", f);
  fputs(ps->n_modes ? " " COL_MODES : "", f);
  fputs(ps->shot_noise ? " " COL_NOISE : "", f);
  fputc('\n', f);

  for (uint32_t ik = 0; ik < ps->n_k; ik++) {
    fprintf(f, SIF_PRI_REAL, ps->k[ik]);
    for (uint32_t iz = 0; iz < ps->n_z; iz++)
      fprintf(f, " " SIF_PRI_REAL, ps->pk[(size_t)iz * ps->n_k + ik]);
    if (ps->n_modes)
      fprintf(f, " %" PRIu64, ps->n_modes[ik]);
    if (ps->shot_noise)
      fprintf(f, " " SIF_PRI_REAL, ps->shot_noise[ik]);
    fputc('\n', f);
  }

  if (sif__replace_fclose(&out, TAG, f) != SIF_OK)
    return SIF_ERR_IO;

  SIF_LOG_INFO(TAG, "%s: power spectrum saved (ASCII)", filepath);
  return SIF_OK;
}

/* --- reading --- */

/* Separators between values, in a row and in "#z=". */
static const char SEPARATORS[] = " \t\r\n,";

static bool parse_real(const char* s, char** end, sif_real* out) {
  if (sizeof(sif_real) == 4)
    *out = (sif_real)strtof(s, end);
  else
    *out = (sif_real)strtod(s, end);
  return *end != s;
}

/* A line without its trailing blanks; NULL at the end of the file. */
static char* next_line(FILE* f, char** line, size_t* cap, uint64_t* lineno) {
  const ssize_t len = getline(line, cap, f);
  if (len < 0)
    return NULL;
  (*lineno)++;
  char* p = *line;
  char* end = p + len;
  while (end > p && isspace((unsigned char)end[-1]))
    *--end = '\0';
  return p + strspn(p, " \t");
}

/* The column layout: where k is, and where each pk is; the modes and the shot
 * noise, -1 for none. */
typedef struct {
  int k;
  int* pk; /* n_pk */
  uint32_t n_pk;
  int n_modes;
  int shot_noise;
  int n_cols; /* columns a row needs */
} layout_t;

static int parse_format(const char* fmt, layout_t* l) {
  l->k = -1;
  l->n_pk = 0;
  l->n_cols = 0;
  /* At most one column per character. */
  l->pk = malloc((strlen(fmt) + 1) * sizeof(int));
  if (!l->pk) {
    SIF_LOG_ERROR(TAG, "power spectrum format: out of memory");
    return SIF_ERR_ALLOC;
  }
  int col = 0;
  for (const char* p = fmt; *p;) {
    p += strspn(p, SEPARATORS);
    if (!*p)
      break;
    const size_t len = strcspn(p, SEPARATORS);
    const long at = (long)(p - fmt) + 1;
    if (len == 1 && *p == '*') {
      /* skipped */
    } else if (len == 1 && tolower((unsigned char)*p) == 'k') {
      if (l->k >= 0) {
        SIF_LOG_ERROR(TAG,
          "power spectrum format '%s': position %ld: 'k' named twice", fmt,
          at);
        return SIF_ERR_INVALID;
      }
      l->k = col;
    } else if (len == 2 && strncasecmp(p, "pk", 2) == 0) {
      l->pk[l->n_pk++] = col;
    } else {
      SIF_LOG_ERROR(TAG,
        "power spectrum format '%s': position %ld: '%.*s' is not a column "
        "(k, pk, *)",
        fmt, at, (int)len, p);
      return SIF_ERR_INVALID;
    }
    col++;
    p += len;
  }
  if (l->k < 0 || l->n_pk == 0) {
    SIF_LOG_ERROR(TAG, "power spectrum format '%s': needs one k and a pk",
      fmt);
    return SIF_ERR_INVALID;
  }
  l->n_cols = l->k + 1;
  for (uint32_t i = 0; i < l->n_pk; i++)
    if (l->pk[i] + 1 > l->n_cols)
      l->n_cols = l->pk[i] + 1;
  return SIF_OK;
}

/* What sif's own header says. */
typedef struct {
  sif_pk_units_t units;
  char* origin[4]; /* kind, species, backend, backend_version */
  sif_real* z;
  uint32_t n_z;
  /* Columns of a measurement, -1 for none. */
  int n_modes;
  int shot_noise;
  sif_meta_t params;
} header_t;

static void header_free(header_t* h) {
  for (int i = 0; i < 4; i++)
    free(h->origin[i]);
  free(h->z);
  sif__meta_clear(&h->params);
}

/* A value: quoted, the string inside; otherwise as written. In place. */
static char* unquote(char* v, bool* quoted) {
  const size_t len = strlen(v);
  *quoted = len >= 2 && v[0] == '"' && v[len - 1] == '"';
  if (*quoted) {
    v[len - 1] = '\0';
    v++;
  }
  return v;
}

/* "#z=0 0.5 1". */
static int parse_z(char* v, header_t* h, const char* path, uint64_t lineno) {
  free(h->z);
  h->z = NULL;
  h->n_z = 0;
  size_t cap = 0;
  for (char* p = v + strspn(v, SEPARATORS); *p; p += strspn(p, SEPARATORS)) {
    if (h->n_z == cap) {
      cap = cap ? 2 * cap : 8;
      sif_real* grown = realloc(h->z, cap * sizeof(sif_real));
      if (!grown) {
        SIF_LOG_ERROR(TAG, "%s:%" PRIu64 ": z: out of memory", path, lineno);
        return SIF_ERR_ALLOC;
      }
      h->z = grown;
    }
    char* end;
    const size_t len = strcspn(p, SEPARATORS);
    if (!parse_real(p, &end, &h->z[h->n_z]) || (size_t)(end - p) != len) {
      SIF_LOG_ERROR(TAG, "%s:%" PRIu64 ": z: '%.*s' is not a number", path,
        lineno, (int)len, p);
      return SIF_ERR_INVALID;
    }
    h->n_z++;
    p += len;
  }
  return SIF_OK;
}

/* "#k pk n_modes shot_noise": where the columns after the pk are. */
static void parse_columns(const char* text, header_t* h) {
  int col = 0;
  for (const char* p = text + strspn(text, SEPARATORS); *p;
    p += strspn(p, SEPARATORS), col++) {
    const size_t len = strcspn(p, SEPARATORS);
    if (col == 0 && !(len == 1 && *p == 'k'))
      return; /* a comment */
    if (len == strlen(COL_MODES) && strncmp(p, COL_MODES, len) == 0)
      h->n_modes = col;
    else if (len == strlen(COL_NOISE) && strncmp(p, COL_NOISE, len) == 0)
      h->shot_noise = col;
    p += len;
  }
}

/* One header comment, without its '#'. */
static int parse_header_line(
  char* text, header_t* h, const char* path, uint64_t lineno) {
  if (strncmp(text, "param", 5) == 0 && isspace((unsigned char)text[5])) {
    (void)sif__io_parse_meta(TAG, text + 6 + strspn(text + 6, " \t"),
      &h->params, sif__power_spectrum_param_owner(), path, lineno);
    return SIF_OK;
  }
  char* eq = strchr(text, '=');
  if (!eq) {
    parse_columns(text, h);
    return SIF_OK;
  }
  *eq = '\0';
  char* key = text;
  char* end = eq;
  while (end > key && isspace((unsigned char)end[-1]))
    *--end = '\0';
  char* value = eq + 1;
  value += strspn(value, " \t");

  if (strcmp(key, "z") == 0)
    return parse_z(value, h, path, lineno);

  bool quoted;
  value = unquote(value, &quoted);
  if (strcmp(key, "units") == 0) {
    h->units = sif__pk_units_parse(value);
    if (h->units == SIF_PK_UNITS_UNKNOWN) {
      SIF_LOG_ERROR(TAG,
        "%s:%" PRIu64 ": units: \"%s\" (expected h or physical)", path, lineno,
        value);
      return SIF_ERR_INVALID;
    }
    return SIF_OK;
  }
  const char* const names[] = {"kind", "species", "backend",
    "backend_version"};
  for (int i = 0; i < 4; i++)
    if (strcmp(key, names[i]) == 0) {
      free(h->origin[i]);
      h->origin[i] = strdup(value);
      if (!h->origin[i]) {
        SIF_LOG_ERROR(TAG, "%s:%" PRIu64 ": %s: out of memory", path, lineno,
          key);
        return SIF_ERR_ALLOC;
      }
      return SIF_OK;
    }
  return SIF_OK; /* n_k, n_z and anything else: the rows say */
}

/* The values of a row; -1 for a value that is not a number, with its column
 * in *bad_col. Only the first `need` columns are read. */
static int parse_row(char* text, sif_real* v, int need, int* bad_col) {
  int n = 0;
  for (char* p = text + strspn(text, SEPARATORS); *p && n < need;
    p += strspn(p, SEPARATORS)) {
    const size_t len = strcspn(p, SEPARATORS);
    char* end;
    if (!parse_real(p, &end, &v[n]) || (size_t)(end - p) != len) {
      *bad_col = n;
      return -1;
    }
    n++;
    p += len;
  }
  return n;
}

/* The whole number in column @p col of a row that has it: read apart from the
 * reals, which are floats and lose a count past 2^24. */
static bool parse_count(const char* text, int col, uint64_t* out) {
  const char* p = text + strspn(text, SEPARATORS);
  for (int i = 0; i < col; i++) {
    p += strcspn(p, SEPARATORS);
    p += strspn(p, SEPARATORS);
  }
  if (!isdigit((unsigned char)*p))
    return false;
  char* end;
  errno = 0;
  *out = strtoull(p, &end, 10);
  return errno == 0 && (size_t)(end - p) == strcspn(p, SEPARATORS);
}

sif_power_spectrum_t* sif_power_spectrum_read_ascii(const char* filepath,
  const char* fmt, sif_pk_units_t units, const sif_real* z, uint32_t n_z) {

  if (!filepath) {
    SIF_LOG_ERROR(TAG, "sif_power_spectrum_read_ascii: NULL path");
    return NULL;
  }

  layout_t layout = {-1, NULL, 0, -1, -1, 0};
  if (fmt) {
    if (parse_format(fmt, &layout) != SIF_OK) {
      free(layout.pk);
      sif__error_status_set(SIF_ERR_INVALID);
      return NULL;
    }
    const char* problem = NULL;
    if (units != SIF_PK_UNITS_H && units != SIF_PK_UNITS_PHYSICAL)
      problem = "units required (h or physical): the file does not say";
    else if (!z || n_z != layout.n_pk)
      problem = "one z per pk column required";
    if (problem) {
      SIF_LOG_ERROR(TAG,
        "%s: format '%s' (%u pk columns), %u z: %s", filepath, fmt,
        layout.n_pk, z ? n_z : 0, problem);
      free(layout.pk);
      sif__error_status_set(SIF_ERR_INVALID);
      return NULL;
    }
  }

  if (sif__io_check_readable(TAG, filepath, NULL) != SIF_OK) {
    free(layout.pk);
    return NULL;
  }
  FILE* f = fopen(filepath, "r");
  if (!f) {
    (void)sif__io_os_error(TAG, filepath, NULL, errno);
    free(layout.pk);
    return NULL;
  }

  header_t h = {SIF_PK_UNITS_UNKNOWN, {NULL, NULL, NULL, NULL}, NULL, 0, -1, -1,
    sif__meta_empty()};
  sif_power_spectrum_t* ps = NULL;
  sif_real* v = NULL;
  char* line = NULL;
  size_t cap = 0;
  uint64_t lineno = 0;
  char* text;

  /* --- the header, and the number of rows --- */
  uint64_t n_rows = 0;
  bool in_header = true;
  bool signed_file = false;
  while ((text = next_line(f, &line, &cap, &lineno))) {
    if (!*text)
      continue;
    if (lineno == 1 && strcmp(text, SIGNATURE) == 0) {
      signed_file = true;
      continue;
    }
    if (*text == '#') {
      /* Another code's comments are just comments: only sif's own header,
       * read without a format, says anything. */
      if (!fmt && signed_file && in_header) {
        text++;
        text += strspn(text, " \t");
        if (parse_header_line(text, &h, filepath, lineno) != SIF_OK)
          goto fail;
      }
      continue;
    }
    in_header = false;
    n_rows++;
  }
  if (ferror(f)) {
    (void)sif__io_os_error(TAG, filepath, "read", errno);
    goto fail;
  }

  if (!fmt) {
    if (!signed_file || h.units == SIF_PK_UNITS_UNKNOWN || h.n_z == 0) {
      SIF_LOG_ERROR(TAG,
        "%s: no sif header%s. Give the column format, units and z.", filepath,
        !signed_file                      ? ""
        : h.units == SIF_PK_UNITS_UNKNOWN ? " (units missing)"
                                          : " (z missing)");
      sif__error_status_set(SIF_ERR_INVALID);
      goto fail;
    }
    if (units != SIF_PK_UNITS_UNKNOWN && units != h.units) {
      SIF_LOG_ERROR(TAG, "%s: units %s, %s requested", filepath,
        sif__pk_units_name(h.units), sif__pk_units_name(units));
      sif__error_status_set(SIF_ERR_INVALID);
      goto fail;
    }
    units = h.units;
    n_z = h.n_z;
    z = h.z;
    layout.pk = malloc(n_z * sizeof(int));
    if (!layout.pk) {
      SIF_LOG_ERROR(TAG, "%s: out of memory", filepath);
      goto fail;
    }
    layout.k = 0;
    layout.n_pk = n_z;
    for (uint32_t i = 0; i < n_z; i++)
      layout.pk[i] = (int)i + 1;
    layout.n_cols = (int)n_z + 1;
    layout.n_modes = h.n_modes;
    layout.shot_noise = h.shot_noise;
    if (layout.n_modes + 1 > layout.n_cols)
      layout.n_cols = layout.n_modes + 1;
    if (layout.shot_noise + 1 > layout.n_cols)
      layout.n_cols = layout.shot_noise + 1;
  }

  if (n_rows < 2 || n_rows > UINT32_MAX) {
    SIF_LOG_ERROR(TAG, "%s: %" PRIu64 " rows (expected at least 2)", filepath,
      n_rows);
    goto fail;
  }

  ps = sif_power_spectrum_alloc((uint32_t)n_rows, n_z, units);
  v = malloc((size_t)layout.n_cols * sizeof(sif_real));
  if (!ps || !v) {
    SIF_LOG_ERROR(TAG, "%s: out of memory", filepath);
    goto fail;
  }
  if ((layout.n_modes >= 0 &&
        sif__power_spectrum_reserve_n_modes(ps) != SIF_OK) ||
      (layout.shot_noise >= 0 &&
        sif__power_spectrum_reserve_shot_noise(ps) != SIF_OK))
    goto fail;
  memcpy(ps->z, z, n_z * sizeof(sif_real));
  if (!fmt) {
    if (sif_power_spectrum_set_origin(ps, h.origin[0], h.origin[1],
          h.origin[2], h.origin[3]) != SIF_OK ||
        sif__meta_copy(&ps->_params, sif__power_spectrum_param_owner(),
          &h.params) != SIF_OK)
      goto fail;
  }

  /* --- the rows --- */
  rewind(f);
  lineno = 0;
  uint32_t row = 0;
  while ((text = next_line(f, &line, &cap, &lineno))) {
    if (!*text || *text == '#')
      continue;
    int bad = -1;
    const int got = parse_row(text, v, layout.n_cols, &bad);
    if (got < 0) {
      SIF_LOG_ERROR(TAG, "%s:%" PRIu64 ": column %d: not a number", filepath,
        lineno, bad + 1);
      goto fail;
    }
    if (got < layout.n_cols) {
      SIF_LOG_ERROR(TAG, "%s:%" PRIu64 ": %d columns, expected at least %d",
        filepath, lineno, got, layout.n_cols);
      goto fail;
    }
    ps->k[row] = v[layout.k];
    for (uint32_t iz = 0; iz < n_z; iz++)
      ps->pk[(size_t)iz * ps->n_k + row] = v[layout.pk[iz]];
    if (ps->n_modes && !parse_count(text, layout.n_modes, &ps->n_modes[row])) {
      SIF_LOG_ERROR(TAG,
        "%s:%" PRIu64 ": column %d (" COL_MODES "): not a whole number",
        filepath, lineno, layout.n_modes + 1);
      goto fail;
    }
    if (ps->shot_noise)
      ps->shot_noise[row] = v[layout.shot_noise];
    row++;
  }

  if (sif_power_spectrum_check(ps) != SIF_OK) {
    SIF_LOG_ERROR(TAG, "%s: invalid values", filepath);
    goto fail;
  }

  SIF_LOG_INFO(TAG, "%s: power spectrum loaded (ASCII, %u k, %u z)", filepath,
    ps->n_k, ps->n_z);
  free(line);
  free(v);
  free(layout.pk);
  header_free(&h);
  fclose(f);
  return ps;

fail:
  sif_power_spectrum_free(ps);
  free(line);
  free(v);
  free(layout.pk);
  header_free(&h);
  fclose(f);
  return NULL;
}
