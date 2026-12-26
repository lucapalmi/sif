/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/*
 * FITS tables, through cfitsio. The only file that includes fitsio.h.
 *
 * Every part of the field has a source: a plain column, read with
 * fits_read_col(), or an expression, evaluated with fits_calc_rows(). A plain
 * name takes the first path because it is several times faster and because
 * it is what nearly every source is; an expression pays for cfitsio's
 * evaluator, which is what it is there for.
 *
 * Two passes. The first evaluates the filter over the whole table into a
 * bitmask, which gives the count the field is allocated at; the second reads
 * the table chunk by chunk and keeps the rows the mask and the subsample
 * pass. Without a filter the first pass is skipped, and the count is the
 * table's.
 */

#include "sif/io/fits_io.h"

#include "io/file_check_internal.h"
#include "io/file_info_internal.h"
#include "io/fits_internal.h"
#include "io/internal.h"
#include "io/text_fallback.h"
#include "measure/profiles_internal.h"
#include "sif/structures/bitmask.h"
#include "sif/utils/logger.h"
#include "sif/utils/random.h"
#include "structures/catalogue_internal.h"
#include "structures/results_internal.h"
#include "utils/logger_internal.h"

#include <fitsio.h>

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define TAG "io.fits"

/* Rows per read. As in the GADGET reader: large enough that the per-call
 * overhead vanishes, small enough that the buffers (at most 7 doubles a row,
 * about 15 MB) never matter next to the field. */
#define CHUNK ((long)1 << 18)

int sif__fits_describe(char* buf, size_t len) {
  float version = 0;
  fits_get_version(&version);
  /* The version comes back as a float, major + minor / 100: 4.07 is 4.7. */
  const int major = (int)version;
  const int minor = (int)lround(((double)version - major) * 100.0);
  snprintf(buf, len, "cfitsio %d.%d", major, minor);
  return 1;
}

/* ------------------------------------------------------------------------ */
/* errors                                                                    */
/* ------------------------------------------------------------------------ */

/* Logs what went wrong, followed by cfitsio's own account of it: the status
 * text and the messages it stacked up on the way, which for a parse error
 * point at the offending token. */
static void log_fits(int fstatus, const char* fmt, ...) {
  char what[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(what, sizeof(what), fmt, ap);
  va_end(ap);

  char text[FLEN_STATUS];
  fits_get_errstatus(fstatus, text);

  /* cfitsio stacks messages a line at a time, and splits some around the
   * file name: "Error reading data buffer from file:", then the name. The
   * name is already in the message, and the trailing colons go with it. */
  char detail[512] = "";
  char msg[FLEN_ERRMSG];
  size_t used = 0;
  while (fits_read_errmsg(msg) && used + 3 < sizeof(detail)) {
    char* m = msg + strspn(msg, " ");
    size_t len = strlen(m);
    while (len > 0 && (m[len - 1] == ' ' || m[len - 1] == ':'))
      m[--len] = '\0';
    if (len == 0 || strstr(what, m))
      continue;
    const int n = snprintf(
      detail + used, sizeof(detail) - used, "%s%s", used ? "; " : "", m);
    if (n < 0)
      break;
    used += (size_t)n;
  }

  if (detail[0])
    SIF_LOG_ERROR(TAG, "%s: %s (%s)", what, text, detail);
  else
    SIF_LOG_ERROR(TAG, "%s: %s", what, text);
}

/*
 * Whether @p path looks cut short. Every FITS file is a whole number of
 * 2880-byte blocks, so one that starts like FITS and is not is truncated --
 * which cfitsio reports only as an HDU it cannot find or an end of file. A
 * compressed file (gzip, which cfitsio reads transparently) is left to
 * cfitsio.
 */
static bool is_truncated(const char* path, uint64_t* bytes) {
  struct stat st;
  if (stat(path, &st) != 0 || !S_ISREG(st.st_mode))
    return false;
  *bytes = (uint64_t)st.st_size;
  if (*bytes % 2880 == 0)
    return false;
  char head[6] = {0};
  FILE* f = fopen(path, "rb");
  if (!f)
    return false;
  const size_t got = fread(head, 1, sizeof(head), f);
  fclose(f);
  return got == sizeof(head) && memcmp(head, "SIMPLE", 6) == 0;
}

static void log_truncated(const char* path, uint64_t bytes) {
  fits_clear_errmsg();
  SIF_LOG_ERROR(TAG,
    "%s: %" PRIu64 " bytes, not a multiple of 2880 (truncated)", path, bytes);
}

/* Whether @p path starts as a FITS file does, or as a gzip file, which
 * cfitsio reads transparently. */
static bool looks_like_fits(const char* path) {
  unsigned char head[6] = {0};
  FILE* f = fopen(path, "rb");
  if (!f)
    return true; /* let cfitsio say why */
  const size_t got = fread(head, 1, sizeof(head), f);
  fclose(f);
  if (got >= 2 && head[0] == 0x1f && head[1] == 0x8b)
    return true;
  return got == sizeof(head) && memcmp(head, "SIMPLE", 6) == 0;
}

/* Opens a file, with the reasons it cannot be put the plain way: the
 * system's for a missing or unreadable one, truncation for a short one,
 * cfitsio's for the rest. */
static int open_file(const char* path, int mode, fitsfile** out) {
  *out = NULL;
  uint64_t bytes = 0;
  if (sif__io_check_readable(TAG, path, &bytes) != SIF_OK)
    return SIF_ERR_IO;

  int fstatus = 0;
  fits_open_diskfile(out, path, mode, &fstatus);
  if (fstatus) {
    *out = NULL;
    if (!looks_like_fits(path)) {
      fits_clear_errmsg();
      SIF_LOG_ERROR(TAG, "%s: not a FITS file (no SIMPLE card)", path);
    } else if (is_truncated(path, &bytes)) {
      log_truncated(path, bytes);
    } else {
      log_fits(fstatus, "%s", path);
    }
    return SIF_ERR_IO;
  }
  return SIF_OK;
}

/* ------------------------------------------------------------------------ */
/* the table                                                                 */
/* ------------------------------------------------------------------------ */

static bool is_table(int hdutype) {
  return hdutype == BINARY_TBL || hdutype == ASCII_TBL;
}

/* Moves to the HDU @p hdu names -- an extension number or an EXTNAME -- of
 * whatever kind. */
static int move_to_hdu(
  fitsfile* f, const char* path, const char* hdu, int* hdutype) {
  int fstatus = 0;

  bool is_number = true;
  for (const char* c = hdu; *c; c++)
    is_number = is_number && isdigit((unsigned char)*c);

  if (is_number) {
    const long ext = strtol(hdu, NULL, 10);
    if (ext > INT_MAX - 1) {
      SIF_LOG_ERROR(TAG, "%s: no HDU %s", path, hdu);
      return SIF_ERR_INVALID;
    }
    /* cfitsio counts from 1 at the primary HDU; the extension number, as
     * astropy and fitsio count, from 0. */
    fits_movabs_hdu(f, (int)ext + 1, hdutype, &fstatus);
  } else {
    char name[FLEN_VALUE];
    snprintf(name, sizeof(name), "%s", hdu);
    fits_movnam_hdu(f, ANY_HDU, name, 0, &fstatus);
    if (fstatus == 0)
      fits_get_hdu_type(f, hdutype, &fstatus);
  }

  if (fstatus == END_OF_FILE || fstatus == BAD_HDU_NUM) {
    fits_clear_errmsg();
    uint64_t bytes = 0;
    if (is_truncated(path, &bytes)) {
      log_truncated(path, bytes);
      return SIF_ERR_IO;
    }
    int n_hdus = 0;
    fstatus = 0;
    fits_get_num_hdus(f, &n_hdus, &fstatus);
    fits_clear_errmsg();
    SIF_LOG_ERROR(
      TAG, "%s: no HDU %s (%d HDUs, 0 to %d)", path, hdu, n_hdus, n_hdus - 1);
    return SIF_ERR_INVALID;
  }
  if (fstatus) {
    log_fits(fstatus, "%s: HDU %s", path, hdu);
    return SIF_ERR_IO;
  }
  return SIF_OK;
}

/* Moves to the table asked for: the first one in the file, an extension
 * number, or an EXTNAME. */
static int move_to_table(fitsfile* f, const char* path, const char* hdu) {
  int fstatus = 0;
  int hdutype = 0;

  if (!hdu || !*hdu) {
    int n_hdus = 0;
    fits_get_num_hdus(f, &n_hdus, &fstatus);
    for (int i = 2; fstatus == 0 && i <= n_hdus; i++) {
      fits_movabs_hdu(f, i, &hdutype, &fstatus);
      if (fstatus == 0 && is_table(hdutype))
        return SIF_OK;
    }
    if (fstatus) {
      uint64_t bytes = 0;
      if (is_truncated(path, &bytes))
        log_truncated(path, bytes);
      else
        log_fits(fstatus, "%s: HDUs", path);
      return SIF_ERR_IO;
    }
    /* A file cut off inside its first extension reads as one without it. */
    uint64_t bytes = 0;
    if (is_truncated(path, &bytes)) {
      log_truncated(path, bytes);
      return SIF_ERR_IO;
    }
    SIF_LOG_ERROR(TAG, "%s: no table HDU (%d HDUs)", path, n_hdus);
    return SIF_ERR_INVALID;
  }

  const int status = move_to_hdu(f, path, hdu, &hdutype);
  if (status != SIF_OK)
    return status;
  if (!is_table(hdutype)) {
    SIF_LOG_ERROR(TAG, "%s: HDU %s: an image, not a table", path, hdu);
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

/* ------------------------------------------------------------------------ */
/* sources                                                                   */
/* ------------------------------------------------------------------------ */

enum { ROLE_X, ROLE_Y, ROLE_Z, ROLE_VX, ROLE_VY, ROLE_VZ, ROLE_W, N_ROLES };

/* What each part is called, for messages: as positions, and as sky
 * coordinates, which fill the same parts of the field. */
static const char* const ROLE_NAMES[N_ROLES] = {
  "x", "y", "z", "vx", "vy", "vz", "w"};
static const char* const ROLE_NAMES_SKY[N_ROLES] = {
  "ra", "dec", "z", "vx", "vy", "vz", "w"};

/* Where one part of the field comes from. */
typedef struct {
  /* As the caller wrote it, for messages. NULL for a part not read. */
  const char* spec;
  /* A copy cfitsio may hold as non-const, as its prototypes ask. */
  char* expr;
  /* The column, for a plain name; 0 for an expression. */
  int colnum;
  double* buf;
} source_t;

/* A spec that could be nothing but a column name. Anything else -- an
 * operator, a parenthesis, a leading digit -- is an expression, which
 * keeps "1" or "2*W" from being looked up as names, and keeps cfitsio's
 * wildcards (`*`, `?`, `#`) out of fits_get_colnum(), where "A*B" would
 * otherwise match a column called AXB. */
static bool is_plain_name(const char* s) {
  if (!(isalpha((unsigned char)*s) || *s == '_'))
    return false;
  for (; *s; s++)
    if (!(isalnum((unsigned char)*s) || *s == '_'))
      return false;
  return true;
}

static bool type_is_numeric(int type) {
  return type != TSTRING && type != TLOGICAL && type != TBIT &&
         type != TCOMPLEX && type != TDBLCOMPLEX;
}

/* The current table's column names, "A, B, C", for a message about one
 * that is not there; the first few, then a count. */
static const char* column_list(fitsfile* f) {
  static SIF_THREAD_LOCAL char buf[256];
  int n_cols = 0, fstatus = 0;
  fits_get_num_cols(f, &n_cols, &fstatus);
  size_t used = 0;
  buf[0] = '\0';
  int c = 1;
  for (; c <= n_cols && !fstatus; c++) {
    char key[FLEN_KEYWORD], name[FLEN_VALUE] = "";
    fits_make_keyn("TTYPE", c, key, &fstatus);
    fits_read_key(f, TSTRING, key, name, NULL, &fstatus);
    if (fstatus)
      break;
    if (used + strlen(name) + 16 > sizeof(buf))
      break;
    used += (size_t)snprintf(
      buf + used, sizeof(buf) - used, "%s%s", c > 1 ? ", " : "", name);
  }
  if (c <= n_cols && !fstatus)
    snprintf(buf + used, sizeof(buf) - used, ", ... (%d in all)", n_cols);
  fits_clear_errmsg();
  return buf;
}

static int source_open(fitsfile* f, const char* path, const char* what,
  const char* spec, source_t* s) {
  s->spec = spec;
  s->expr = malloc(strlen(spec) + 1);
  s->buf = malloc((size_t)CHUNK * sizeof(double));
  if (!s->expr || !s->buf) {
    SIF_LOG_ERROR(TAG, "%s: out of memory", path);
    return SIF_ERR_ALLOC;
  }
  strcpy(s->expr, spec);

  int fstatus = 0;

  if (is_plain_name(spec)) {
    fits_get_colnum(f, CASEINSEN, s->expr, &s->colnum, &fstatus);
    if (fstatus) {
      fits_clear_errmsg();
      SIF_LOG_ERROR(TAG, "%s: column %s (%s): missing; table has %s", path,
        spec, what, column_list(f));
      return SIF_ERR_INVALID;
    }

    int type = 0;
    LONGLONG repeat = 0, width = 0;
    fits_get_eqcoltypell(f, s->colnum, &type, &repeat, &width, &fstatus);
    if (fstatus) {
      log_fits(fstatus, "%s: column %s", path, spec);
      return SIF_ERR_IO;
    }
    if (type < 0 || !type_is_numeric(type)) {
      SIF_LOG_ERROR(TAG, "%s: column %s (%s): not numeric", path, spec, what);
      return SIF_ERR_INVALID;
    }
    if (repeat != 1) {
      SIF_LOG_ERROR(TAG,
        "%s: column %s (%s): %lld values per row, expected 1 (name one as "
        "%s[k])",
        path, spec, what, (long long)repeat, spec);
      return SIF_ERR_INVALID;
    }
    return SIF_OK;
  }

  /* An expression: parsed here, once, so a mistake is reported before
   * anything is read. A negative count is cfitsio's way of saying the
   * expression is a constant, which fits_calc_rows() repeats down the
   * rows. */
  int type = 0, naxis = 0;
  long n_elem = 0, naxes[1];
  fits_test_expr(f, s->expr, 1, &type, &n_elem, &naxis, naxes, &fstatus);
  if (fstatus) {
    log_fits(fstatus, "%s: expression '%s' (%s)", path, spec, what);
    return SIF_ERR_INVALID;
  }
  if (!type_is_numeric(type) || (n_elem != 1 && n_elem != -1)) {
    SIF_LOG_ERROR(TAG, "%s: expression '%s' (%s): not one number per row", path,
      spec, what);
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

static void source_close(source_t* s) {
  free(s->expr);
  free(s->buf);
}

/* Rows [first, first + n) of a source, 0-based, as doubles. An undefined
 * value comes back as NaN. */
static int source_read(
  fitsfile* f, const char* path, source_t* s, long first, long n) {
  double nulval = NAN;
  int anynul = 0, fstatus = 0;

  if (s->colnum > 0)
    fits_read_col(f, TDOUBLE, s->colnum, (LONGLONG)first + 1, 1, n, &nulval,
      s->buf, &anynul, &fstatus);
  else
    fits_calc_rows(
      f, TDOUBLE, s->expr, first + 1, n, &nulval, s->buf, &anynul, &fstatus);

  if (fstatus) {
    uint64_t bytes = 0;
    if (is_truncated(path, &bytes))
      log_truncated(path, bytes);
    else
      log_fits(
        fstatus, "%s: %s: rows %ld-%ld", path, s->spec, first + 1, first + n);
    return SIF_ERR_IO;
  }
  return SIF_OK;
}

/* ------------------------------------------------------------------------ */
/* one file                                                                  */
/* ------------------------------------------------------------------------ */

/* One file of the catalogue, open at its table, with a source for every part
 * of the field. Columns are looked up file by file: a column's number, or
 * whether it is there at all, may differ between files of one catalogue. */
typedef struct {
  const char* path;
  fitsfile* f;
  long n_rows;
  source_t src[N_ROLES];
} table_t;

static void table_close(table_t* t) {
  for (int r = 0; r < N_ROLES; r++)
    source_close(&t->src[r]);
  if (t->f) {
    int fstatus = 0;
    fits_close_file(t->f, &fstatus);
  }
  memset(t, 0, sizeof(*t));
}

/* Checks @p where parses on this file's table and gives a boolean a row. */
static int filter_check(const table_t* t, char* where) {
  int fstatus = 0, type = 0, naxis = 0;
  long n_elem = 0, naxes[1];
  fits_test_expr(t->f, where, 1, &type, &n_elem, &naxis, naxes, &fstatus);
  if (fstatus) {
    log_fits(fstatus, "%s: filter '%s'", t->path, where);
    return SIF_ERR_INVALID;
  }
  if (type != TLOGICAL || (n_elem != 1 && n_elem != -1)) {
    SIF_LOG_ERROR(
      TAG, "%s: filter '%s': not one boolean per row", t->path, where);
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

/* Opens a file at its table and sets up every source, and the filter if
 * there is one: everything that can be wrong with a file short of its data.
 * On failure the table is closed. */
static int table_open(table_t* t, const char* path, const char* hdu,
  const char* const specs[N_ROLES], const char* const names[N_ROLES],
  char* where) {
  memset(t, 0, sizeof(*t));
  t->path = path;

  int fstatus = 0;
  int status = open_file(path, READONLY, &t->f);
  if (status != SIF_OK)
    return status;

  status = move_to_table(t->f, path, hdu);
  if (status == SIF_OK) {
    fits_get_num_rows(t->f, &t->n_rows, &fstatus);
    if (fstatus) {
      log_fits(fstatus, "%s: row count", path);
      status = SIF_ERR_IO;
    }
  }
  for (int r = 0; status == SIF_OK && r < N_ROLES; r++)
    if (specs[r])
      status = source_open(t->f, path, names[r], specs[r], &t->src[r]);
  if (status == SIF_OK && where)
    status = filter_check(t, where);

  if (status != SIF_OK)
    table_close(t);
  return status;
}

/* Evaluates @p where over every row of the table, setting the bits of the
 * rows it keeps from @p offset on. */
static int filter_rows(const table_t* t, char* where, sif_bitmask_t* mask,
  uint64_t offset, char* row_status, uint64_t* n_pass) {
  for (long first = 0; first < t->n_rows; first += CHUNK) {
    const long n = (t->n_rows - first < CHUNK) ? t->n_rows - first : CHUNK;
    long n_good = 0;
    int fstatus = 0;
    fits_find_rows(t->f, where, first + 1, n, &n_good, row_status, &fstatus);
    if (fstatus) {
      log_fits(fstatus, "%s: filter '%s': rows %ld-%ld", t->path, where,
        first + 1, first + n);
      return SIF_ERR_IO;
    }
    for (long j = 0; j < n; j++)
      if (row_status[j])
        sif_bitmask_set(mask, offset + (uint64_t)(first + j));
    *n_pass += (uint64_t)n_good;
  }
  return SIF_OK;
}

/* ------------------------------------------------------------------------ */
/* the reader                                                                */
/* ------------------------------------------------------------------------ */

/* What is carried from file to file while the rows are streamed. */
typedef struct {
  sif_field_t* field;
  const sif_bitmask_t* mask;
  sif_prng_state_t prng;
  uint64_t n_pass, n_keep, seen, kept;

  /* Rows with an undefined value, and where the first one was. */
  uint64_t n_bad;
  const char* bad_path;
  const char* bad_spec;
  long bad_row;
  int bad_role;
} stream_t;

static int stream_table(stream_t* st, table_t* t, uint64_t offset) {
  const sif_bitmask_t* mask = st->mask;
  const bool subsample = st->n_keep < st->n_pass;
  source_t* src = t->src;
  sif_field_t* fl = st->field;

  for (long first = 0; first < t->n_rows; first += CHUNK) {
    const long n = (t->n_rows - first < CHUNK) ? t->n_rows - first : CHUNK;
    const uint64_t base = offset + (uint64_t)first;

    /* A chunk the filter empties is not read at all: a catalogue sorted by
     * redshift, cut to a slice of it, skips most of the file. */
    if (mask) {
      bool any = false;
      for (long j = 0; j < n && !any; j++)
        any = sif_bitmask_get(mask, base + (uint64_t)j);
      if (!any)
        continue;
    }

    for (int r = 0; r < N_ROLES; r++) {
      if (!src[r].spec)
        continue;
      const int status = source_read(t->f, t->path, &src[r], first, n);
      if (status != SIF_OK)
        return status;
    }

    for (long j = 0; j < n; j++) {
      if (mask && !sif_bitmask_get(mask, base + (uint64_t)j))
        continue;

      /* Checked on every row the filter keeps, before the subsample draws,
       * so whether a catalogue reads does not depend on the seed. */
      bool row_ok = true;
      for (int r = 0; r < N_ROLES; r++) {
        if (src[r].spec && !isfinite(src[r].buf[j])) {
          if (st->n_bad == 0) {
            st->bad_path = t->path;
            st->bad_spec = src[r].colnum > 0 ? src[r].spec : NULL;
            st->bad_row = first + j + 1;
            st->bad_role = r;
          }
          row_ok = false;
        }
      }
      if (!row_ok) {
        st->n_bad++;
        continue;
      }
      if (st->n_bad)
        continue;

      /* Algorithm S, as in the GADGET reader: keep this row with probability
       * (still wanted) / (still to see). Run over the rows of every file in
       * turn, so the subsample is one draw from the whole catalogue. */
      if (subsample) {
        const double u = sif_prng_next_double(&st->prng);
        const bool keep =
          (double)(st->n_pass - st->seen) * u < (double)(st->n_keep - st->kept);
        st->seen++;
        if (!keep)
          continue;
      }

      const uint64_t k = st->kept++;
      fl->x[k] = (sif_real)src[ROLE_X].buf[j];
      fl->y[k] = (sif_real)src[ROLE_Y].buf[j];
      fl->z[k] = (sif_real)src[ROLE_Z].buf[j];
      if (src[ROLE_VX].spec) {
        fl->vx[k] = (sif_real)src[ROLE_VX].buf[j];
        fl->vy[k] = (sif_real)src[ROLE_VY].buf[j];
        fl->vz[k] = (sif_real)src[ROLE_VZ].buf[j];
      }
      if (src[ROLE_W].spec)
        fl->weights[k] = (sif_real)src[ROLE_W].buf[j];
    }
  }
  return SIF_OK;
}

static int check_args(const char* const* paths, uint32_t n_paths,
  const sif_field_columns_t* columns, double fraction) {
  if (!paths || n_paths == 0 || !columns) {
    SIF_LOG_ERROR(TAG, "sif_field_read_fits: needs a path and the columns");
    return SIF_ERR_INVALID;
  }
  for (uint32_t i = 0; i < n_paths; i++) {
    if (!paths[i] || !*paths[i]) {
      SIF_LOG_ERROR(TAG, "path %u of %u: empty", i + 1, n_paths);
      return SIF_ERR_INVALID;
    }
  }
  /* Positions or sky coordinates, never some of each; z is either. */
  const bool xy = columns->x || columns->y;
  const bool radec = columns->ra || columns->dec;
  if (xy && radec) {
    SIF_LOG_ERROR(TAG, "columns: both x y and ra dec given");
    return SIF_ERR_INVALID;
  }
  if (radec ? !(columns->ra && columns->dec && columns->z)
            : !(columns->x && columns->y && columns->z)) {
    SIF_LOG_ERROR(
      TAG, "columns: %s required", radec ? "ra, dec, z" : "x, y, z");
    return SIF_ERR_INVALID;
  }
  const int n_vel = !!columns->vx + !!columns->vy + !!columns->vz;
  if (n_vel != 0 && n_vel != 3) {
    SIF_LOG_ERROR(TAG, "columns: vx, vy, vz go together (%d given)", n_vel);
    return SIF_ERR_INVALID;
  }
  if (!(fraction > 0 && fraction <= 1)) {
    SIF_LOG_ERROR(TAG, "fraction: %g, expected (0, 1]", fraction);
    return SIF_ERR_INVALID;
  }
  return SIF_OK;
}

/* The reader, with the kind of failure returned alongside: the public entry
 * point only says whether it worked. */
static int read_fits(const char* const* paths, uint32_t n_paths,
  const char* hdu, const sif_field_columns_t* columns, const char* where,
  double fraction, uint64_t seed, sif_field_t** out_field) {

  *out_field = NULL;
  int status = check_args(paths, n_paths, columns, fraction);
  if (status != SIF_OK)
    return status;

  /* Sky coordinates fill the same parts of the field as positions do. */
  const bool sky = columns->ra != NULL;
  const char* const* names = sky ? ROLE_NAMES_SKY : ROLE_NAMES;
  const char* specs[N_ROLES] = {sky ? columns->ra : columns->x,
    sky ? columns->dec : columns->y, columns->z, columns->vx, columns->vy,
    columns->vz, columns->w};
  for (int r = 0; r < N_ROLES; r++) {
    if (specs[r] && !*specs[r]) {
      SIF_LOG_ERROR(TAG, "columns: %s is empty (NULL reads none)", names[r]);
      return SIF_ERR_INVALID;
    }
  }

  /* A copy cfitsio may hold as non-const, as its prototypes ask. */
  char* expr = NULL;
  if (where && *where) {
    expr = malloc(strlen(where) + 1);
    if (!expr) {
      SIF_LOG_ERROR(TAG, "out of memory");
      return SIF_ERR_ALLOC;
    }
    strcpy(expr, where);
  }

  uint64_t* offsets = calloc((size_t)n_paths + 1, sizeof(uint64_t));
  if (!offsets) {
    SIF_LOG_ERROR(TAG, "out of memory");
    free(expr);
    return SIF_ERR_ALLOC;
  }

  /* --- pass 0: every file, checked before anything is read --- */

  table_t t;
  for (uint32_t i = 0; status == SIF_OK && i < n_paths; i++) {
    status = table_open(&t, paths[i], hdu, specs, names, expr);
    if (status == SIF_OK) {
      offsets[i + 1] = offsets[i] + (uint64_t)t.n_rows;
      table_close(&t);
    }
  }
  const uint64_t n_rows = offsets[n_paths];
  if (status == SIF_OK && n_rows == 0) {
    SIF_LOG_ERROR(TAG, "%s%s: no rows", paths[0],
      n_paths == 1 ? "" : " (and the other files)");
    status = SIF_ERR_INVALID;
  }

  /* --- pass 1: the filter, to size the field --- */

  sif_bitmask_t* mask = NULL;
  uint64_t n_pass = n_rows;
  if (status == SIF_OK && expr) {
    mask = sif_bitmask_alloc(n_rows);
    char* row_status = malloc((size_t)CHUNK);
    status = (mask && row_status) ? SIF_OK : SIF_ERR_ALLOC;
    if (status != SIF_OK)
      SIF_LOG_ERROR(TAG, "%" PRIu64 " rows: out of memory", n_rows);
    n_pass = 0;
    for (uint32_t i = 0; status == SIF_OK && i < n_paths; i++) {
      status = table_open(&t, paths[i], hdu, specs, names, expr);
      if (status == SIF_OK) {
        status = filter_rows(&t, expr, mask, offsets[i], row_status, &n_pass);
        table_close(&t);
      }
    }
    free(row_status);
    if (status == SIF_OK && n_pass == 0) {
      SIF_LOG_ERROR(
        TAG, "filter '%s': keeps none of %" PRIu64 " rows", where, n_rows);
      status = SIF_ERR_INVALID;
    }
  }

  uint64_t n_keep = 0;
  if (status == SIF_OK) {
    n_keep =
      fraction < 1 ? (uint64_t)llround(fraction * (double)n_pass) : n_pass;
    if (n_keep == 0) {
      SIF_LOG_ERROR(
        TAG, "fraction %g keeps none of %" PRIu64 " rows", fraction, n_pass);
      status = SIF_ERR_INVALID;
    }
  }

  /* --- pass 2: the rows --- */

  stream_t st;
  memset(&st, 0, sizeof(st));
  if (status == SIF_OK) {
    st.field = sif_field_alloc(n_keep);
    status = st.field ? sif_field_reserve_positions(st.field) : SIF_ERR_ALLOC;
    if (status == SIF_OK && specs[ROLE_VX])
      status = sif_field_reserve_velocities(st.field);
    if (status == SIF_OK && specs[ROLE_W])
      status = sif_field_reserve_weights(st.field);
    if (status != SIF_OK)
      SIF_LOG_ERROR(TAG, "%" PRIu64 " rows: out of memory", n_keep);
  }

  if (status == SIF_OK) {
    st.mask = mask;
    st.n_pass = n_pass;
    st.n_keep = n_keep;
    sif_prng_init(&st.prng, seed);
    for (uint32_t i = 0; status == SIF_OK && i < n_paths; i++) {
      status = table_open(&t, paths[i], hdu, specs, names, NULL);
      if (status == SIF_OK) {
        status = stream_table(&st, &t, offsets[i]);
        table_close(&t);
      }
    }
  }

  if (status == SIF_OK && st.n_bad) {
    char hint[160] = "";
    if (st.bad_spec)
      snprintf(hint, sizeof(hint), "; filter with '!ISNULL(%s)'", st.bad_spec);
    SIF_LOG_ERROR(TAG,
      "%s: %s (%s): row %ld: undefined (%" PRIu64 " such rows in all%s)",
      st.bad_path, specs[st.bad_role], names[st.bad_role], st.bad_row, st.n_bad,
      hint);
    status = SIF_ERR_INVALID;
  }
  if (status == SIF_OK && st.kept != n_keep) {
    SIF_LOG_ERROR(TAG, "%s: read %" PRIu64 " rows, expected %" PRIu64, paths[0],
      st.kept, n_keep);
    status = SIF_ERR_IO;
  }

  sif_bitmask_free(mask);
  free(offsets);
  free(expr);

  if (status != SIF_OK) {
    sif_field_free(st.field);
    return status;
  }

  if (sky)
    st.field->units = SIF_COORDINATES_SKY;

  char files[64];
  if (n_paths == 1)
    snprintf(files, sizeof(files), "%s", "");
  else
    snprintf(files, sizeof(files), " and %u more file%s", n_paths - 1,
      n_paths == 2 ? "" : "s");
  if (where && *where)
    SIF_LOG_INFO(TAG,
      "%s%s: %" PRIu64 " of %" PRIu64 " rows passing \"%s\" loaded (of %" PRIu64
      ")",
      paths[0], files, n_keep, n_pass, where, n_rows);
  else
    SIF_LOG_INFO(TAG, "%s%s: %" PRIu64 " of %" PRIu64 " rows loaded", paths[0],
      files, n_keep, n_rows);

  *out_field = st.field;
  return SIF_OK;
}

sif_field_t* sif_field_read_fits(const char* const* paths, uint32_t n_paths,
  const char* hdu, const sif_field_columns_t* columns, const char* where,
  double fraction, uint64_t seed) {
  sif_field_t* field = NULL;
  const int status =
    read_fits(paths, n_paths, hdu, columns, where, fraction, seed, &field);
  if (status != SIF_OK)
    sif__error_status_set(status);
  return field;
}

/* ------------------------------------------------------------------------ */
/* inspection                                                                */
/* ------------------------------------------------------------------------ */

/* A keyword's value as text, or "" if the header has none. */
static void key_string(fitsfile* f, const char* key, char* out) {
  int fstatus = 0;
  out[0] = '\0';
  fits_read_key(f, TSTRING, key, out, NULL, &fstatus);
  if (fstatus) {
    fits_clear_errmsg();
    out[0] = '\0';
  }
}

static int print_table(fitsfile* f, FILE* stream) {
  int fstatus = 0, n_cols = 0;
  LONGLONG n_rows = 0;
  fits_get_num_rowsll(f, &n_rows, &fstatus);
  fits_get_num_cols(f, &n_cols, &fstatus);
  if (fstatus)
    return fstatus;
  fprintf(stream, "%lld row%s, %d column%s\n", (long long)n_rows,
    n_rows == 1 ? "" : "s", n_cols, n_cols == 1 ? "" : "s");

  for (int c = 1; c <= n_cols; c++) {
    char key[FLEN_KEYWORD], name[FLEN_VALUE], form[FLEN_VALUE],
      unit[FLEN_VALUE];
    fits_make_keyn("TTYPE", c, key, &fstatus);
    key_string(f, key, name);
    fits_make_keyn("TFORM", c, key, &fstatus);
    key_string(f, key, form);
    fits_make_keyn("TUNIT", c, key, &fstatus);
    key_string(f, key, unit);

    int type = 0;
    LONGLONG repeat = 0, width = 0;
    fits_get_eqcoltypell(f, c, &type, &repeat, &width, &fstatus);
    if (fstatus)
      return fstatus;

    /* What the reader makes of it: a plain column, a vector whose elements
     * are named NAME[1] ... NAME[n], or something it cannot read. */
    char line[256];
    int len =
      snprintf(line, sizeof(line), "      %-20s %-8s %-12s", name, form, unit);
    if (type < 0 || !type_is_numeric(type))
      snprintf(line + len, sizeof(line) - (size_t)len, "not readable");
    else if (repeat > 1)
      snprintf(line + len, sizeof(line) - (size_t)len,
        "vector: %s[1] ... %s[%lld]", name, name, (long long)repeat);
    len = (int)strlen(line);
    while (len > 0 && line[len - 1] == ' ')
      line[--len] = '\0';
    fputs(line, stream);
    fputc('\n', stream);
  }
  return 0;
}

int sif_fits_print_summary(const char* path, FILE* stream) {
  if (!path || !stream) {
    SIF_LOG_ERROR(TAG, "sif_fits_print_summary: NULL argument");
    return SIF_ERR_INVALID;
  }

  fitsfile* f = NULL;
  int fstatus = 0;
  if (open_file(path, READONLY, &f) != SIF_OK)
    return SIF_ERR_IO;

  int n_hdus = 0;
  fits_get_num_hdus(f, &n_hdus, &fstatus);
  if (!fstatus)
    fprintf(stream, "%s: %d HDU%s\n", path, n_hdus, n_hdus == 1 ? "" : "s");

  for (int i = 1; fstatus == 0 && i <= n_hdus; i++) {
    int hdutype = 0;
    fits_movabs_hdu(f, i, &hdutype, &fstatus);
    if (fstatus)
      break;

    char name[FLEN_VALUE];
    key_string(f, "EXTNAME", name);
    fprintf(stream, "  [%d] %-16s ", i - 1, name[0] ? name : "");

    if (is_table(hdutype)) {
      fprintf(stream, "%s table, ", hdutype == BINARY_TBL ? "binary" : "ASCII");
      fstatus = print_table(f, stream);
    } else {
      int naxis = 0;
      long naxes[9] = {0};
      fits_get_img_dim(f, &naxis, &fstatus);
      if (naxis > 9)
        naxis = 9;
      fits_get_img_size(f, naxis, naxes, &fstatus);
      if (naxis == 0) {
        fputs("image, empty\n", stream);
      } else {
        fputs("image, ", stream);
        for (int a = 0; a < naxis; a++)
          fprintf(stream, "%s%ld", a ? " x " : "", naxes[a]);
        fputc('\n', stream);
      }
    }
  }

  int close_status = 0;
  fits_close_file(f, &close_status);
  fflush(stream);

  if (fstatus) {
    uint64_t bytes = 0;
    if (is_truncated(path, &bytes))
      log_truncated(path, bytes);
    else
      log_fits(fstatus, "%s: structure", path);
    return SIF_ERR_IO;
  }
  return SIF_OK;
}

int sif_fits_inspect(const char* path) {
  return sif_fits_print_summary(path, stdout);
}

/* --- the description --- */

/* The keywords that lay out an HDU, which its description already says in
 * its own terms: the shape, the columns, the name. The rest are the file's
 * metadata. */
static bool is_structural(const char* key) {
  static const char* const exact[] = {"SIMPLE", "BITPIX", "EXTEND", "XTENSION",
    "PCOUNT", "GCOUNT", "TFIELDS", "THEAP", "EXTNAME", "END", "COMMENT",
    "HISTORY", "CHECKSUM", "DATASUM", "BSCALE", "BZERO", ""};
  /* Column keywords, numbered: TTYPE1, TFORM2, ... */
  static const char* const numbered[] = {"NAXIS", "TTYPE", "TFORM", "TUNIT",
    "TDIM", "TNULL", "TSCAL", "TZERO", "TDISP", "TBCOL", "TLMIN", "TLMAX",
    "TDMIN", "TDMAX"};
  for (size_t i = 0; i < sizeof(exact) / sizeof(exact[0]); i++)
    if (strcmp(key, exact[i]) == 0)
      return true;
  for (size_t i = 0; i < sizeof(numbered) / sizeof(numbered[0]); i++) {
    const size_t n = strlen(numbered[i]);
    if (strncmp(key, numbered[i], n) != 0)
      continue;
    const char* d = key + n;
    while (isdigit((unsigned char)*d))
      d++;
    if (*d == '\0')
      return true;
  }
  return false;
}

/* The current HDU's own keywords, as metadata of @p owner. */
static int keywords_add(fitsfile* f, sif_file_info_t* info,
  sif_file_info_owner_t owner, uint32_t index) {
  int fstatus = 0, n_keys = 0;
  fits_get_hdrspace(f, &n_keys, NULL, &fstatus);
  for (int k = 1; fstatus == 0 && k <= n_keys; k++) {
    char key[FLEN_KEYWORD], value[FLEN_VALUE];
    fits_read_keyn(f, k, key, value, NULL, &fstatus);
    if (fstatus == 0 && !is_structural(key) && value[0])
      sif__file_info_meta_parse(info, owner, index, key, value);
  }
  return fstatus;
}

/* A column's type as sif_file_column_t names it, from cfitsio's code for
 * what it reads as -- which counts TZERO, so the unsigned columns FITS stores
 * offset come out unsigned. */
static const char* column_type(int type) {
  switch (type < 0 ? -type : type) {
  case TBIT:
    return "bit";
  case TBYTE:
    return "uint8";
  case TSBYTE:
    return "int8";
  case TLOGICAL:
    return "bool";
  case TSTRING:
    return "string";
  case TSHORT:
    return "int16";
  case TUSHORT:
    return "uint16";
  case TINT:
  case TLONG:
    return "int32";
  case TUINT:
  case TULONG:
    return "uint32";
  case TLONGLONG:
    return "int64";
#ifdef TULONGLONG /* not in older cfitsio, 3.43 for one */
  case TULONGLONG:
    return "uint64";
#endif
  case TFLOAT:
    return "float32";
  case TDOUBLE:
    return "float64";
  case TCOMPLEX:
    return "complex64";
  case TDBLCOMPLEX:
    return "complex128";
  default:
    return "other";
  }
}

static const char* image_type(int bitpix) {
  switch (bitpix) {
  case BYTE_IMG:
    return "uint8";
  case SHORT_IMG:
    return "int16";
  case LONG_IMG:
    return "int32";
  case LONGLONG_IMG:
    return "int64";
  case FLOAT_IMG:
    return "float32";
  case DOUBLE_IMG:
    return "float64";
  default:
    return "other";
  }
}

static int describe_table(
  fitsfile* f, sif_file_info_t* info, const char* name) {
  int fstatus = 0, n_cols = 0;
  LONGLONG n_rows = 0;
  fits_get_num_rowsll(f, &n_rows, &fstatus);
  fits_get_num_cols(f, &n_cols, &fstatus);
  if (fstatus)
    return fstatus;

  const uint32_t t = sif__file_info_table(info, name, (uint64_t)n_rows);
  for (int c = 1; c <= n_cols; c++) {
    char key[FLEN_KEYWORD], col[FLEN_VALUE], unit[FLEN_VALUE];
    fits_make_keyn("TTYPE", c, key, &fstatus);
    key_string(f, key, col);
    fits_make_keyn("TUNIT", c, key, &fstatus);
    key_string(f, key, unit);
    int type = 0;
    LONGLONG repeat = 0, width = 0;
    fits_get_eqcoltypell(f, c, &type, &repeat, &width, &fstatus);
    if (fstatus)
      return fstatus;
    /* A string's repeat is its length, not a count of values. */
    const bool text = type == TSTRING || type == -TSTRING;
    char number[16];
    snprintf(number, sizeof(number), "%d", c);
    sif__file_info_column(info, t, col[0] ? col : number, column_type(type),
      text || repeat < 1 ? 1 : (uint64_t)repeat, unit);
  }
  return keywords_add(f, info, SIF__FILE_INFO_TABLE, t);
}

static int describe_image(
  fitsfile* f, sif_file_info_t* info, const char* name, bool primary) {
  int fstatus = 0, naxis = 0, bitpix = 0;
  long naxes[SIF_FILE_ARRAY_MAX_RANK] = {0};
  fits_get_img_equivtype(f, &bitpix, &fstatus);
  fits_get_img_dim(f, &naxis, &fstatus);
  if (naxis > SIF_FILE_ARRAY_MAX_RANK)
    naxis = SIF_FILE_ARRAY_MAX_RANK;
  fits_get_img_size(f, naxis, naxes, &fstatus);
  if (fstatus)
    return fstatus;

  /* An empty primary HDU, the usual one in front of the tables, holds no
   * data: its keywords are the file's. */
  if (naxis == 0 && primary)
    return keywords_add(f, info, SIF__FILE_INFO_FILE, 0);

  /* FITS lists the fastest axis first; C and numpy the slowest. */
  uint64_t dims[SIF_FILE_ARRAY_MAX_RANK];
  for (int a = 0; a < naxis; a++)
    dims[a] = (uint64_t)naxes[naxis - 1 - a];
  const uint32_t i =
    sif__file_info_array(info, name, image_type(bitpix), (uint32_t)naxis, dims);
  return keywords_add(f, info, SIF__FILE_INFO_ARRAY, i);
}

int sif__file_info_fits(sif_file_info_t* info) {
  const char* path = info->path;
  fitsfile* f = NULL;
  if (open_file(path, READONLY, &f) != SIF_OK)
    return SIF_ERR_IO;

  int fstatus = 0, n_hdus = 0;
  fits_get_num_hdus(f, &n_hdus, &fstatus);
  if (fstatus == 0)
    sif__file_info_detail(info, "%d HDU%s", n_hdus, n_hdus == 1 ? "" : "s");

  int i = 1;
  for (; fstatus == 0 && i <= n_hdus; i++) {
    int hdutype = 0;
    fits_movabs_hdu(f, i, &hdutype, &fstatus);
    if (fstatus)
      break;
    char name[FLEN_VALUE];
    key_string(f, "EXTNAME", name);
    if (!name[0])
      snprintf(name, sizeof(name), "HDU %d", i - 1);
    fstatus = is_table(hdutype) ? describe_table(f, info, name)
                                : describe_image(f, info, name, i == 1);
  }

  int close_status = 0;
  fits_close_file(f, &close_status);

  /* Described as far as it could be read; whether the file is whole is
   * sif_file_check()'s question. */
  if (fstatus) {
    uint64_t bytes = 0;
    if (is_truncated(path, &bytes))
      SIF_LOG_WARNING(TAG,
        "%s: described up to HDU %d: the file is cut short at %" PRIu64
        " bytes",
        path, i - 1, bytes);
    else {
      char text[FLEN_STATUS];
      fits_get_errstatus(fstatus, text);
      SIF_LOG_WARNING(TAG, "%s: described up to HDU %d: %s", path, i - 1, text);
    }
    fits_clear_errmsg();
  }
  return SIF_OK;
}

/* --- the check --- */

/* Every value of one column of the current table, a block of rows at a
 * time: a number ranged, a vector over all its elements, an undefined value
 * not finite; a string or a logical read through and counted. SIF_ERR_IO,
 * logged, for a column that does not read; SIF_ERR_ALLOC. */
static int check_column(fitsfile* f, const char* path, const char* hdu, int col,
  const char* name, sif_file_stats_t* st, double** buf, size_t* buf_len) {
  int fstatus = 0, type = 0;
  LONGLONG n_rows = 0, repeat = 0, width = 0;
  long block = 0;
  fits_get_num_rowsll(f, &n_rows, &fstatus);
  fits_get_rowsize(f, &block, &fstatus);
  fits_get_eqcoltypell(f, col, &type, &repeat, &width, &fstatus);
  if (fstatus) {
    log_fits(fstatus, "%s: %s: column %s", path, hdu, name);
    return SIF_ERR_IO;
  }
  if (block < 1)
    block = 1;
  if (block > CHUNK)
    block = CHUNK;
  if (type < 0)
    type = -type; /* a variable-length array, read as its elements */
  if (type == TBIT || type == TCOMPLEX || type == TDBLCOMPLEX || repeat < 1)
    return SIF_OK;

  const bool text = type == TSTRING;
  const size_t per_row = text ? (size_t)repeat + 1 : (size_t)repeat;
  const size_t need = (size_t)block * per_row;
  if (need > *buf_len) {
    double* grown = realloc(*buf, need * sizeof(double));
    if (!grown) {
      SIF_LOG_ERROR(TAG, "out of memory: %zu-value read buffer", need);
      return SIF_ERR_ALLOC;
    }
    *buf = grown;
    *buf_len = need;
  }

  for (LONGLONG row = 1; row <= n_rows; row += block) {
    const LONGLONG rows = n_rows - row + 1 < block ? n_rows - row + 1 : block;
    int anynul = 0;
    if (text) {
      /* The strings land in the same buffer, one pointer per row into it. */
      char** ptrs = malloc((size_t)rows * sizeof(char*));
      if (!ptrs) {
        SIF_LOG_ERROR(TAG, "out of memory: string pointers");
        return SIF_ERR_ALLOC;
      }
      char* chars = (char*)*buf;
      for (LONGLONG i = 0; i < rows; i++)
        ptrs[i] = chars + i * (LONGLONG)per_row;
      fits_read_col_str(f, col, row, 1, rows, "", ptrs, &anynul, &fstatus);
      free(ptrs);
      if (!fstatus)
        st->n += (uint64_t)rows;
    } else if (type == TLOGICAL) {
      const LONGLONG n = rows * repeat;
      char nul = 0;
      fits_read_col(
        f, TLOGICAL, col, row, 1, n, &nul, (char*)*buf, &anynul, &fstatus);
      if (!fstatus)
        st->n += (uint64_t)n;
    } else {
      const LONGLONG n = rows * repeat;
      double nulval = NAN;
      fits_read_col(
        f, TDOUBLE, col, row, 1, n, &nulval, *buf, &anynul, &fstatus);
      for (LONGLONG i = 0; !fstatus && i < n; i++)
        sif__file_stats_add(st, (*buf)[i]);
    }
    if (fstatus) {
      log_fits(fstatus, "%s: %s: column %s, rows %lld-%lld", path, hdu, name,
        (long long)row, (long long)(row + rows - 1));
      return SIF_ERR_IO;
    }
  }
  return SIF_OK;
}

/* Every pixel of the current image, as doubles. */
static int check_image(fitsfile* f, const char* path, const char* hdu,
  sif_file_stats_t* st, double** buf, size_t* buf_len) {
  int fstatus = 0, naxis = 0;
  long naxes[SIF_FILE_ARRAY_MAX_RANK] = {0};
  fits_get_img_dim(f, &naxis, &fstatus);
  if (naxis > SIF_FILE_ARRAY_MAX_RANK)
    naxis = SIF_FILE_ARRAY_MAX_RANK;
  fits_get_img_size(f, naxis, naxes, &fstatus);
  if (fstatus) {
    log_fits(fstatus, "%s: %s", path, hdu);
    return SIF_OK;
  }
  LONGLONG total = naxis > 0 ? 1 : 0;
  for (int a = 0; a < naxis; a++)
    total *= naxes[a];

  const size_t block = (size_t)CHUNK;
  if (block > *buf_len) {
    double* grown = realloc(*buf, block * sizeof(double));
    if (!grown) {
      SIF_LOG_ERROR(TAG, "out of memory: %zu-value read buffer", block);
      return SIF_ERR_ALLOC;
    }
    *buf = grown;
    *buf_len = block;
  }
  for (LONGLONG first = 1; first <= total; first += (LONGLONG)block) {
    const LONGLONG n =
      total - first + 1 < (LONGLONG)block ? total - first + 1 : (LONGLONG)block;
    int anynul = 0;
    double nulval = NAN;
    fits_read_img(f, TDOUBLE, first, n, &nulval, *buf, &anynul, &fstatus);
    if (fstatus) {
      log_fits(fstatus, "%s: %s: pixels %lld-%lld", path, hdu, (long long)first,
        (long long)(first + n - 1));
      return SIF_OK;
    }
    for (LONGLONG i = 0; i < n; i++)
      sif__file_stats_add(st, (*buf)[i]);
  }
  return SIF_OK;
}

/*
 * Every HDU in turn, in the order the description gave its tables and
 * arrays: the checksums where the file keeps them, then every value. A file
 * cut short inside the last HDU's data passes cfitsio's walk of the headers,
 * so the length is checked first.
 */
int sif__file_check_fits(sif_file_check_t* c) {
  const char* path = c->info->path;
  uint64_t bytes = 0;
  if (is_truncated(path, &bytes))
    sif__file_check_problem(c, SIF_FILE_PROBLEM_ERROR,
      "%s: %" PRIu64 " bytes, not a multiple of 2880 (truncated)", path, bytes);

  fitsfile* f = NULL;
  if (open_file(path, READONLY, &f) != SIF_OK)
    return SIF_OK;

  int fstatus = 0, n_hdus = 0;
  fits_get_num_hdus(f, &n_hdus, &fstatus);
  double* buf = NULL;
  size_t buf_len = 0;
  uint32_t table = 0, array = 0;
  int status = SIF_OK;
  for (int i = 1; fstatus == 0 && i <= n_hdus && status == SIF_OK; i++) {
    int hdutype = 0;
    fits_movabs_hdu(f, i, &hdutype, &fstatus);
    if (fstatus) {
      log_fits(fstatus, "%s: HDU %d", path, i - 1);
      fstatus = 0;
      break;
    }
    char hdu[FLEN_VALUE + 16], name[FLEN_VALUE];
    key_string(f, "EXTNAME", name);
    snprintf(hdu, sizeof(hdu), "HDU %d%s%s%s", i - 1, name[0] ? " (" : "", name,
      name[0] ? ")" : "");

    /* 1 for a match, 0 for no keyword, -1 for a mismatch. */
    int data_ok = 0, hdu_ok = 0, vstatus = 0;
    fits_verify_chksum(f, &data_ok, &hdu_ok, &vstatus);
    if (vstatus) {
      log_fits(vstatus, "%s: %s: checksum", path, hdu);
    } else {
      if (data_ok < 0)
        sif__file_check_problem(c, SIF_FILE_PROBLEM_ERROR,
          "%s: %s: DATASUM does not match the data (corrupt)", path, hdu);
      if (hdu_ok < 0)
        sif__file_check_problem(c, SIF_FILE_PROBLEM_ERROR,
          "%s: %s: CHECKSUM does not match the HDU (corrupt)", path, hdu);
    }

    if (is_table(hdutype)) {
      /* The first column that does not read says why; the rest of the HDU
       * would only say it again. */
      const uint32_t t = table++;
      const sif_file_table_t* tb =
        t < c->info->n_tables ? &c->info->tables[t] : NULL;
      for (uint32_t col = 0; tb && col < tb->n_columns && status == SIF_OK;
        col++)
        status = check_column(f, path, hdu, (int)col + 1, tb->columns[col].name,
          sif__file_check_column(c, t, col), &buf, &buf_len);
      if (status == SIF_ERR_IO)
        status = SIF_OK;
    } else {
      int naxis = 0, istatus = 0;
      fits_get_img_dim(f, &naxis, &istatus);
      if (istatus || (naxis == 0 && i == 1))
        continue;
      sif_file_stats_t* st = sif__file_check_array(c, array++);
      if (st)
        status = check_image(f, path, hdu, st, &buf, &buf_len);
    }
  }
  free(buf);

  int close_status = 0;
  fits_close_file(f, &close_status);
  fits_clear_errmsg();
  return status;
}

/* ------------------------------------------------------------------------ */
/* products: the file                                                        */
/* ------------------------------------------------------------------------ */

/* The HDUs of a sif FITS file, one per product, as the HDF5 file has one
 * group per product. */
#define CAT_EXTNAME   "CATALOGUE"
#define DENS_EXTNAME  "DENSITY_PROFILES"
#define VEL_EXTNAME   "VELOCITY_PROFILES"
#define VSF_EXTNAME   "SIZE_FUNCTION"
#define VSF_SET_EXTNAME "SIZE_FUNCTION_SET"

/* sif's mark: in the primary header of the files it creates, and in the header
 * of every HDU it writes. The HDU's is what tells sif's CATALOGUE from somebody
 * else's in a file sif did not create. */
#define FORMAT_KEY  "SIFFMT"
#define FORMAT_NAME "sif"

/* sif_real as cfitsio names it, in memory and in a column. */
#define REAL_TYPE (sizeof(sif_real) == 8 ? TDOUBLE : TFLOAT)
#define REAL_CODE (sizeof(sif_real) == 8 ? 'D' : 'E')
#define REAL_FORM (sizeof(sif_real) == 8 ? "1D" : "1E")

/* For a product the file cannot take: see product_open(). */
static const sif__fallback_t FALLBACK = {TAG, "FITS", NULL};

/* Whether the file has an HDU of that name; moves to it. */
static bool has_hdu(fitsfile* f, const char* extname) {
  char name[FLEN_VALUE];
  snprintf(name, sizeof name, "%s", extname);
  int st = 0;
  fits_movnam_hdu(f, ANY_HDU, name, 0, &st);
  fits_clear_errmsg();
  return st == 0;
}

/* Whether the current header carries sif's mark. */
static bool is_marked(fitsfile* f) {
  char format[FLEN_VALUE];
  key_string(f, FORMAT_KEY, format);
  return strcmp(format, FORMAT_NAME) == 0;
}

/* The file a product goes into, open for writing: created, with an empty
 * primary HDU that says it is sif's, if it is missing; opened otherwise,
 * whoever wrote it. Refused, before anything is changed, if it holds one of
 * the HDUs about to be written (up to two, NULL for none) and sif did not
 * write it: that is somebody's data. That, or a file that is not FITS, sets
 * *refused, for the writer to save its product as text instead; a path that
 * cannot be written at all does not.
 *
 * What is opened is the file that will replace @p path: product_close() puts
 * it in place. */
static int product_open(const char* path, const char* extname_1,
  const char* extname_2, fitsfile** out, sif__replace_t* replace,
  bool* refused) {
  *out = NULL;
  *refused = false;
  fitsfile* f = NULL;
  int st = 0;
  struct stat sb;

  if (stat(path, &sb) != 0) {
    const char* target = sif__replace_begin(replace, path, true);
    if (target != path)
      (void)unlink(target); /* cfitsio creates only what is not there */
    fits_create_diskfile(&f, target, &st);
    fits_create_img(f, BYTE_IMG, 0, NULL, &st);
    fits_update_key(f, TSTRING, FORMAT_KEY, FORMAT_NAME, "written by sif", &st);
    fits_update_key(f, TSTRING, "SIFVER", SIF_VERSION_STRING,
      "the sif version that wrote the file", &st);
    if (st) {
      log_fits(st, "%s: create", path);
      if (f) {
        int close_st = 0;
        fits_close_file(f, &close_st);
      }
      return sif__replace_end(replace, TAG, SIF_ERR_IO);
    }
    *out = f;
    return SIF_OK;
  }

  if (S_ISDIR(sb.st_mode))
    return sif__io_os_error(TAG, path, NULL, EISDIR);
  if (access(path, R_OK | W_OK) != 0)
    return sif__io_os_error(TAG, path, NULL, errno);
  if (open_file(path, READWRITE, &f) != SIF_OK) {
    *refused = true;
    return SIF_ERR_IO;
  }
  const char* const extnames[2] = {extname_1, extname_2};
  const bool ours = is_marked(f);
  for (int i = 0; i < 2 && !ours; i++) {
    if (!extnames[i] || !has_hdu(f, extnames[i]) || is_marked(f))
      continue;
    SIF_LOG_ERROR(TAG, "%s: HDU %s: not written by sif (no %s = '%s')", path,
      extnames[i], FORMAT_KEY, FORMAT_NAME);
    *refused = true;
    fits_close_file(f, &st);
    return SIF_ERR_IO;
  }

  fits_close_file(f, &st);
  fits_open_diskfile(
    &f, sif__replace_begin(replace, path, true), READWRITE, &st);
  if (st) {
    log_fits(st, "%s", path);
    return sif__replace_end(replace, TAG, SIF_ERR_IO);
  }
  *out = f;
  return SIF_OK;
}

/* Deletes the HDU named @p extname if the file has one, so a product written
 * again replaces its old self and nothing else. */
static int hdu_remove(fitsfile* f, const char* extname) {
  char name[FLEN_VALUE];
  snprintf(name, sizeof name, "%s", extname);
  int st = 0;
  fits_movnam_hdu(f, ANY_HDU, name, 0, &st);
  if (st == BAD_HDU_NUM) {
    fits_clear_errmsg();
    return 0;
  }
  if (!st)
    fits_delete_hdu(f, NULL, &st);
  return st;
}

/* Marks the current HDU as sif's. */
static void hdu_mark(fitsfile* f, int* st) {
  fits_update_key(f, TSTRING, FORMAT_KEY, FORMAT_NAME, "written by sif", st);
}

/* Closes a file written into, and puts it in place if everything reached it:
 * @p st is cfitsio's status, @p status that of a failure already logged. */
static int product_close(
  fitsfile* f, int st, int status, const char* path, sif__replace_t* replace) {
  int close_st = 0;
  if (status == SIF_OK && st) {
    log_fits(st, "%s: write", path);
    status = SIF_ERR_IO;
  }
  fits_close_file(f, &close_st);
  if (status == SIF_OK && close_st) {
    log_fits(close_st, "%s: write", path);
    status = SIF_ERR_IO;
  }
  fits_clear_errmsg();
  return sif__replace_end(replace, TAG, status);
}

/* A real keyword that reads back as the same double, in the fewest digits that
 * do: fits_update_key() writes 15, which not every double survives. */
static void update_real(
  fitsfile* f, const char* key, double v, const char* comment, int* st) {
  int digits = 15;
  for (; digits < 17; digits++) {
    char text[40];
    snprintf(text, sizeof text, "%.*g", digits, v);
    if (strtod(text, NULL) == v)
      break;
  }
  fits_update_key_dbl(f, key, v, -digits, comment, st);
}

/* A string keyword, over several cards if it is long. SIF_ERR_INVALID, logged
 * and with the header as it was, for text a header cannot hold: cfitsio writes
 * what is not printable ASCII and cannot read it back, and where a long key
 * leaves the text no room it cuts it short without a word. */
static int update_text(
  fitsfile* f, const char* path, const char* key, const char* text, int* st) {
  for (const char* c = text; *c; c++) {
    if (*c >= 32 && *c <= 126)
      continue;
    SIF_LOG_ERROR(TAG,
      "%s: %s: byte 0x%02x at position %zu (a FITS header holds printable "
      "ASCII only)",
      path, key, (unsigned char)*c, (size_t)(c - text) + 1);
    return SIF_ERR_INVALID;
  }

  /* Tried on a header in memory first. */
  int status = SIF_OK;
  fitsfile* trial = NULL;
  char* back = NULL;
  fits_create_file(&trial, "mem://", st);
  fits_create_img(trial, BYTE_IMG, 0, NULL, st);
  fits_update_key_longstr(trial, key, (char*)text, NULL, st);
  fits_read_key_longstr(trial, key, &back, NULL, st);
  if (!*st) {
    /* FITS does not count trailing blanks. */
    size_t len = strlen(text), got = strlen(back);
    while (len > 0 && text[len - 1] == ' ')
      len--;
    while (got > 0 && back[got - 1] == ' ')
      got--;
    if (len != got || memcmp(text, back, len) != 0) {
      SIF_LOG_ERROR(TAG,
        "%s: %s: %zu characters, a key this long leaves room for %zu in a FITS "
        "header",
        path, key, len, got);
      status = SIF_ERR_INVALID;
    }
  }
  int end_st = 0;
  if (back)
    fits_free_memory(back, &end_st);
  if (trial)
    fits_close_file(trial, &end_st);

  if (status == SIF_OK)
    fits_update_key_longstr(f, key, (char*)text, NULL, st);
  return status;
}

/* Opens a file for reading at a product's HDU. SIF_ERR_INVALID for a file
 * without it, SIF_ERR_IO for one that cannot be read. */
static int product_read_open(
  const char* path, const char* extname, fitsfile** out) {
  *out = NULL;
  fitsfile* f = NULL;
  int st = 0;
  if (open_file(path, READONLY, &f) != SIF_OK)
    return SIF_ERR_IO;
  char name[FLEN_VALUE];
  snprintf(name, sizeof name, "%s", extname);
  fits_movnam_hdu(f, ANY_HDU, name, 0, &st);
  if (st) {
    fits_clear_errmsg();
    uint64_t bytes = 0;
    const bool cut = is_truncated(path, &bytes);
    if (cut)
      log_truncated(path, bytes);
    else
      SIF_LOG_ERROR(TAG, "%s: no %s HDU", path, extname);
    st = 0;
    fits_close_file(f, &st);
    return cut ? SIF_ERR_IO : SIF_ERR_INVALID;
  }
  *out = f;
  return SIF_OK;
}

/* Warns when a product's rows and the catalogue's disagree -- a product
 * written for another catalogue -- as the HDF5 file does; never refuses. */
static void warn_rows(
  fitsfile* f, const char* path, uint64_t n_rows, const char* extname) {
  char name[] = CAT_EXTNAME;
  int st = 0;
  fits_movnam_hdu(f, BINARY_TBL, name, 0, &st);
  LONGLONG n = 0;
  if (!st)
    fits_get_num_rowsll(f, &n, &st);
  if (st) {
    fits_clear_errmsg();
    return;
  }
  if ((uint64_t)n != n_rows)
    SIF_LOG_WARNING(TAG,
      "%s: %s has %" PRIu64 " rows, " CAT_EXTNAME
      " %lld (not the same voids)", path,
      extname, n_rows, (long long)n);
}

/* ------------------------------------------------------------------------ */
/* catalogues                                                                */
/* ------------------------------------------------------------------------ */

/* The catalogue's metadata, as keywords of the current header.
 * SIF_ERR_INVALID, logged, for an entry a header cannot hold. */
static int meta_write(
  fitsfile* f, const char* path, const sif_catalogue_t* catalogue) {
  int st = 0;
  for (uint32_t m = 0; m < sif_catalogue_meta_count(catalogue); m++) {
    char key[FLEN_KEYWORD + 64];
    snprintf(key, sizeof key, "%s", sif_catalogue_meta_name(catalogue, m));
    switch (sif_catalogue_meta_kind(catalogue, key)) {
    case SIF_CATALOGUE_META_INT: {
      LONGLONG v = (LONGLONG)sif_catalogue_meta_int_get(catalogue, key);
      fits_update_key(f, TLONGLONG, key, &v, NULL, &st);
      break;
    }
    case SIF_CATALOGUE_META_REAL:
      update_real(
        f, key, sif_catalogue_meta_real_get(catalogue, key), NULL, &st);
      break;
    case SIF_CATALOGUE_META_STRING: {
      const char* text = sif_catalogue_meta_string_get(catalogue, key);
      if (update_text(f, path, key, text, &st) != SIF_OK)
        return SIF_ERR_INVALID;
      break;
    }
    case SIF_CATALOGUE_META_MISSING:
      break;
    }
    if (st) {
      log_fits(st, "%s: metadata '%s'", path, key);
      return st == BAD_KEYCHAR ? SIF_ERR_INVALID : SIF_ERR_IO;
    }
  }
  return SIF_OK;
}

/* Every keyword of the current header that is not structure, as the
 * catalogue's metadata: what sif wrote, and whatever anyone added. */
static void meta_read(fitsfile* f, sif_catalogue_t* catalogue) {
  int n_keys = 0, st = 0;
  fits_get_hdrspace(f, &n_keys, NULL, &st);
  for (int k = 1; k <= n_keys && !st; k++) {
    char name[FLEN_KEYWORD], value[FLEN_VALUE], lower[FLEN_KEYWORD];
    fits_read_keyn(f, k, name, value, NULL, &st);
    if (st || !name[0])
      break;
    size_t c = 0;
    for (; name[c] && c < sizeof lower - 1; c++)
      lower[c] = (char)tolower((unsigned char)name[c]);
    lower[c] = '\0';
    if (!sif__catalogue_meta_key_ok(lower))
      continue;

    char kind = 0;
    int kst = 0;
    fits_get_keytype(value, &kind, &kst);
    if (kst) {
      fits_clear_errmsg();
      continue;
    }
    if (kind == 'C') {
      char* text = NULL;
      fits_read_key_longstr(f, name, &text, NULL, &kst);
      if (!kst && text && !strpbrk(text, "\n\r\""))
        (void)sif_catalogue_meta_string_set(catalogue, lower, text);
      if (text)
        fits_free_memory(text, &kst);
      fits_clear_errmsg();
    } else if (kind == 'L') {
      (void)sif_catalogue_meta_int_set(catalogue, lower, value[0] == 'T');
    } else if (kind == 'I') {
      int64_t i;
      bool digits;
      if (sif__io_parse_int(value, &i, &digits))
        (void)sif_catalogue_meta_int_set(catalogue, lower, i);
      else /* too large for one: every digit, as text */
        (void)sif_catalogue_meta_string_set(catalogue, lower, value);
    } else if (kind == 'F') {
      /* FITS may write the exponent with a D. */
      for (char* d = value; *d; d++)
        if (*d == 'D' || *d == 'd')
          *d = 'E';
      const double d = strtod(value, NULL);
      if (isfinite(d))
        (void)sif_catalogue_meta_real_set(catalogue, lower, d);
    }
  }
  fits_clear_errmsg();
}

int sif_catalogue_write_fits(const char* filepath, const sif_catalogue_t* catalogue) {
  if (!filepath || !catalogue) {
    SIF_LOG_ERROR(TAG, "sif_catalogue_write_fits: NULL argument");
    return SIF_ERR_INVALID;
  }

  const bool sky = catalogue->units == SIF_COORDINATES_SKY;
  /* The names the ASCII header gives the columns, as FITS spells them. */
  char* names[7] = {
    sky ? "RA" : "CX", sky ? "DEC" : "CY", sky ? "Z" : "CZ", "R"};
  char* units[7] = {
    sky ? "deg" : "", sky ? "deg" : "", "", sky ? "Mpc/h" : "", "", "", ""};
  const sif_real* cols[7] = {
    catalogue->cx, catalogue->cy, catalogue->cz, catalogue->radii};
  int n_cols = 4;
  if (catalogue->footprint) {
    names[n_cols] = "FOOTPRINT";
    cols[n_cols++] = catalogue->footprint;
    names[n_cols] = "FOOTPRINT_SHELL";
    cols[n_cols++] = catalogue->footprint_shell;
  }
  if (catalogue->radii_errors) {
    names[n_cols] = "R_ERROR";
    units[n_cols] = units[3];
    cols[n_cols++] = catalogue->radii_errors;
  }
  char* form[7];
  for (int c = 0; c < 7; c++)
    form[c] = (char*)REAL_FORM;

  fitsfile* f;
  sif__replace_t replace;
  bool refused;
  if (product_open(filepath, CAT_EXTNAME, NULL, &f, &replace, &refused) !=
      SIF_OK)
    return refused
             ? sif__text_fallback_catalogue(&FALLBACK, filepath, catalogue)
             : SIF_ERR_IO;

  int st = hdu_remove(f, CAT_EXTNAME);
  fits_create_tbl(f, BINARY_TBL, (LONGLONG)catalogue->n_voids, n_cols, names,
    form, units, CAT_EXTNAME, &st);
  hdu_mark(f, &st);
  fits_update_key(f, TSTRING, "COORDS", sky ? "sky" : "cartesian",
    "what the centres are", &st);
  const int status = st ? SIF_OK : meta_write(f, filepath, catalogue);
  for (int c = 0; c < n_cols && status == SIF_OK && catalogue->n_voids > 0; c++)
    fits_write_col(f, REAL_TYPE, c + 1, 1, 1, (LONGLONG)catalogue->n_voids,
      (void*)cols[c], &st);

  const int closed = product_close(f, st, status, filepath, &replace);
  if (closed != SIF_OK)
    return closed;
  SIF_LOG_INFO(TAG, "%s: %" PRIu64 " voids saved (FITS%s)", filepath,
    catalogue->n_voids, sky ? ", on the sky" : "");
  return SIF_OK;
}

/* A column's number, or 0 if the table has none of that name. */
static int column_of(fitsfile* f, const char* name) {
  char buf[FLEN_VALUE];
  snprintf(buf, sizeof buf, "%s", name);
  int col = 0, fstatus = 0;
  fits_get_colnum(f, CASEINSEN, buf, &col, &fstatus);
  if (fstatus) {
    fits_clear_errmsg();
    return 0;
  }
  return col;
}

sif_catalogue_t* sif_catalogue_read_fits(const char* filepath) {
  if (!filepath) {
    SIF_LOG_ERROR(TAG, "sif_catalogue_read_fits: NULL path");
    return NULL;
  }

  fitsfile* f = NULL;
  int fstatus = 0;
  if (open_file(filepath, READONLY, &f) != SIF_OK)
    return NULL;

  sif_catalogue_t* cat = NULL;
  int status = move_to_table(f, filepath, CAT_EXTNAME);
  LONGLONG n = 0;
  if (status == SIF_OK) {
    fits_get_num_rowsll(f, &n, &fstatus);
    if (fstatus) {
      log_fits(fstatus, "%s: " CAT_EXTNAME ": row count", filepath);
      status = SIF_ERR_IO;
    }
  }

  /* The centres' names say what they are: RA, DEC and Z on the sky, CX, CY
   * and CZ in a box -- or X, Y and Z, as other tools write them. R or
   * RADIUS for the radius. */
  int cols[7] = {0};
  bool sky = false;
  if (status == SIF_OK) {
    sky = column_of(f, "RA") > 0;
    if (sky) {
      cols[0] = column_of(f, "RA");
      cols[1] = column_of(f, "DEC");
      cols[2] = column_of(f, "Z");
    } else {
      cols[0] = column_of(f, "CX") ? column_of(f, "CX") : column_of(f, "X");
      cols[1] = column_of(f, "CY") ? column_of(f, "CY") : column_of(f, "Y");
      cols[2] = column_of(f, "CZ") ? column_of(f, "CZ") : column_of(f, "Z");
    }
    cols[3] = column_of(f, "R") ? column_of(f, "R") : column_of(f, "RADIUS");
    cols[4] = column_of(f, "FOOTPRINT");
    cols[5] = column_of(f, "FOOTPRINT_SHELL");
    cols[6] = column_of(f, "R_ERROR");
    if (!cols[0] || !cols[1] || !cols[2] || !cols[3]) {
      static const char* const CART[4] = {"CX", "CY", "CZ", "R"};
      static const char* const SKY[4] = {"RA", "DEC", "Z", "R"};
      char missing[64] = "";
      for (int c = 0; c < 4; c++)
        if (!cols[c])
          snprintf(missing + strlen(missing), sizeof(missing) - strlen(missing),
            "%s%s", missing[0] ? ", " : "", (sky ? SKY : CART)[c]);
      SIF_LOG_ERROR(TAG, "%s: " CAT_EXTNAME ": no %s column; table has %s",
        filepath, missing, column_list(f));
      status = SIF_ERR_INVALID;
    } else if (!cols[4] != !cols[5]) {
      SIF_LOG_ERROR(TAG, "%s: " CAT_EXTNAME ": %s without %s", filepath,
        cols[4] ? "FOOTPRINT" : "FOOTPRINT_SHELL",
        cols[4] ? "FOOTPRINT_SHELL" : "FOOTPRINT");
      status = SIF_ERR_INVALID;
    }
  }

  if (status == SIF_OK) {
    cat = sif_catalogue_alloc((uint64_t)n);
    if (!cat || (cols[4] && sif_catalogue_reserve_footprint(cat) != SIF_OK) ||
        (cols[6] && sif_catalogue_reserve_radii_errors(cat) != SIF_OK)) {
      SIF_LOG_ERROR(
        TAG, "%s: %lld voids: out of memory", filepath, (long long)n);
      status = SIF_ERR_ALLOC;
    }
  }

  if (status == SIF_OK && n > 0) {
    sif_real* const out[7] = {cat->cx, cat->cy, cat->cz, cat->radii,
      cat->footprint, cat->footprint_shell, cat->radii_errors};
    for (int c = 0; c < 7 && !fstatus; c++) {
      if (!cols[c])
        continue;
      int anynul = 0;
      fits_read_col(
        f, REAL_TYPE, cols[c], 1, 1, n, NULL, out[c], &anynul, &fstatus);
    }
    if (fstatus) {
      uint64_t bytes = 0;
      if (is_truncated(filepath, &bytes))
        log_truncated(filepath, bytes);
      else
        log_fits(fstatus, "%s: " CAT_EXTNAME, filepath);
      status = SIF_ERR_IO;
    }
  }

  if (status == SIF_OK)
    meta_read(f, cat);

  int close_status = 0;
  fits_close_file(f, &close_status);

  if (status != SIF_OK) {
    sif__error_status_set(status);
    sif_catalogue_free(cat);
    return NULL;
  }

  /* Filled in directly rather than through sif_catalogue_append(). */
  cat->n_voids = (uint64_t)n;
  if (sky)
    cat->units = SIF_COORDINATES_SKY;

  SIF_LOG_INFO(TAG, "%s: %" PRIu64 " voids loaded (FITS%s)", filepath,
    cat->n_voids, sky ? ", on the sky" : "");
  return cat;
}

/* ------------------------------------------------------------------------ */
/* profiles                                                                  */
/* ------------------------------------------------------------------------ */

/* The widest ladder of bin edges the EDGE0 ... keywords can name. */
#define MAX_PROFILE_BINS 9999u

/* One profile set as a table: a row per void, one vector column of n_bins,
 * the shape and the bin edges as keywords. */
static void profiles_table_write(fitsfile* f, const char* extname,
  const char* column, uint64_t n_voids, uint32_t n_bins, sif_real ext,
  const sif_real* r_edges, const sif_real* rows, int differential, int* st) {

  char form[16];
  snprintf(form, sizeof form, "%" PRIu32 "%c", n_bins, REAL_CODE);
  char* ttype[] = {(char*)column};
  char* tform[] = {form};
  *st = *st ? *st : hdu_remove(f, extname);
  fits_create_tbl(
    f, BINARY_TBL, (LONGLONG)n_voids, 1, ttype, tform, NULL, extname, st);
  hdu_mark(f, st);

  LONGLONG nb = n_bins;
  fits_update_key(f, TLONGLONG, "N_BINS", &nb, "bins per profile", st);
  update_real(f, "EXT", (double)ext, "outer edge, in void radii", st);
  if (differential >= 0) {
    int d = differential;
    fits_update_key(f, TLOGICAL, "DIFFERENTIAL", &d,
      "a bin holds its own shell (T) or all it encloses (F)", st);
  }
  for (uint32_t j = 0; j <= n_bins; j++) {
    char key[FLEN_KEYWORD];
    snprintf(key, sizeof key, "EDGE%" PRIu32, j);
    update_real(f, key, (double)r_edges[j], NULL, st);
  }
  if (n_voids > 0)
    fits_write_col(
      f, REAL_TYPE, 1, 1, 1, (LONGLONG)(n_voids * n_bins), (void*)rows, st);
}

int sif_profiles_write_fits(const char* filepath,
  const sif_density_profiles_t* dens, const sif_velocity_profiles_t* vel) {

  if (!filepath || (!dens && !vel)) {
    SIF_LOG_ERROR(
      TAG, "sif_profiles_write_fits: needs a path and a profile set");
    return SIF_ERR_INVALID;
  }
  if ((dens && dens->n_bins > MAX_PROFILE_BINS) ||
      (vel && vel->n_bins > MAX_PROFILE_BINS)) {
    SIF_LOG_ERROR(TAG, "%s: more than %u bins (FITS header limit)", filepath,
      MAX_PROFILE_BINS);
    return SIF_ERR_INVALID;
  }

  fitsfile* f;
  sif__replace_t replace;
  bool refused;
  if (product_open(filepath, dens ? DENS_EXTNAME : NULL,
        vel ? VEL_EXTNAME : NULL, &f, &replace, &refused) != SIF_OK)
    return refused
             ? sif__text_fallback_profiles(&FALLBACK, filepath, dens, vel)
             : SIF_ERR_IO;

  int st = 0;
  if (dens)
    profiles_table_write(f, DENS_EXTNAME, "DENSITY", dens->n_voids,
      dens->n_bins, dens->ext, dens->r_edges, dens->profiles,
      dens->differential ? 1 : 0, &st);
  if (vel)
    profiles_table_write(f, VEL_EXTNAME, "V_RAD", vel->n_voids, vel->n_bins,
      vel->ext, vel->r_edges, vel->v_rad, -1, &st);
  if (!st && dens)
    warn_rows(f, filepath, dens->n_voids, DENS_EXTNAME);
  if (!st && vel)
    warn_rows(f, filepath, vel->n_voids, VEL_EXTNAME);

  if (product_close(f, st, SIF_OK, filepath, &replace) != SIF_OK)
    return SIF_ERR_IO;
  SIF_LOG_INFO(TAG, "%s: profiles saved (FITS)", filepath);
  return SIF_OK;
}

int sif_profiles_read_header_fits(
  const char* filepath, int* out_has_density, int* out_has_velocity) {
  if (!filepath) {
    SIF_LOG_ERROR(TAG, "sif_profiles_read_header_fits: NULL path");
    return SIF_ERR_INVALID;
  }
  fitsfile* f = NULL;
  int st = 0;
  if (open_file(filepath, READONLY, &f) != SIF_OK)
    return SIF_ERR_IO;
  if (out_has_density)
    *out_has_density = has_hdu(f, DENS_EXTNAME);
  if (out_has_velocity)
    *out_has_velocity = has_hdu(f, VEL_EXTNAME);
  fits_close_file(f, &st);
  return SIF_OK;
}

/* A profile table's shape and edges, from its header; the rows are read by
 * the caller once the set is allocated. */
static int profiles_shape(fitsfile* f, const char* path, const char* extname,
  uint64_t* n_voids, uint32_t* n_bins, sif_real* ext, int* differential) {
  int st = 0;
  LONGLONG n = 0, nb = 0;
  double e = 0.0;
  fits_get_num_rowsll(f, &n, &st);
  fits_read_key(f, TLONGLONG, "N_BINS", &nb, NULL, &st);
  fits_read_key(f, TDOUBLE, "EXT", &e, NULL, &st);
  if (differential) {
    int d = 0;
    fits_read_key(f, TLOGICAL, "DIFFERENTIAL", &d, NULL, &st);
    *differential = d;
  }
  if (st) {
    log_fits(st, "%s: %s: N_BINS, EXT%s", path, extname,
      differential ? ", DIFFERENTIAL" : "");
    return SIF_ERR_IO;
  }
  if (nb <= 0 || nb > (LONGLONG)MAX_PROFILE_BINS) {
    SIF_LOG_ERROR(TAG, "%s: %s: N_BINS = %lld, expected 1 to %u", path, extname,
      (long long)nb, MAX_PROFILE_BINS);
    return SIF_ERR_IO;
  }
  *n_voids = (uint64_t)n;
  *n_bins = (uint32_t)nb;
  *ext = (sif_real)e;
  return SIF_OK;
}

static int profiles_rows_read(fitsfile* f, const char* path,
  const char* extname, uint64_t n_voids, uint32_t n_bins, sif_real* edges,
  sif_real* rows) {
  int st = 0;
  for (uint32_t j = 0; j <= n_bins && !st; j++) {
    char key[FLEN_KEYWORD];
    snprintf(key, sizeof key, "EDGE%" PRIu32, j);
    double v = 0.0;
    fits_read_key(f, TDOUBLE, key, &v, NULL, &st);
    if (st) {
      log_fits(st, "%s: %s: %s", path, extname, key);
      return SIF_ERR_IO;
    }
    edges[j] = (sif_real)v;
  }
  int anynul = 0;
  if (n_voids > 0)
    fits_read_col(f, REAL_TYPE, 1, 1, 1, (LONGLONG)(n_voids * n_bins), NULL,
      rows, &anynul, &st);
  if (st) {
    uint64_t bytes = 0;
    if (is_truncated(path, &bytes))
      log_truncated(path, bytes);
    else
      log_fits(st, "%s: %s: rows", path, extname);
    return SIF_ERR_IO;
  }
  return SIF_OK;
}

int sif_profiles_read_fits(const char* filepath,
  sif_density_profiles_t** out_dens, sif_velocity_profiles_t** out_vel) {

  if (out_dens)
    *out_dens = NULL;
  if (out_vel)
    *out_vel = NULL;
  if (!filepath || (!out_dens && !out_vel)) {
    SIF_LOG_ERROR(TAG, "sif_profiles_read_fits: needs a path and an output");
    return SIF_ERR_INVALID;
  }

  sif_density_profiles_t* dens = NULL;
  sif_velocity_profiles_t* vel = NULL;
  fitsfile* f = NULL;
  int status = SIF_OK;

  if (out_dens) {
    uint64_t n;
    uint32_t b;
    sif_real ext;
    int differential;
    status = product_read_open(filepath, DENS_EXTNAME, &f);
    if (status == SIF_OK) {
      status =
        profiles_shape(f, filepath, DENS_EXTNAME, &n, &b, &ext, &differential);
    }
    if (status == SIF_OK &&
        !(dens = sif__density_profiles_alloc(n, b, ext, differential != 0))) {
      SIF_LOG_ERROR(TAG, "%s: %s: out of memory", filepath, DENS_EXTNAME);
      status = SIF_ERR_ALLOC;
    }
    if (status == SIF_OK)
      status = profiles_rows_read(
        f, filepath, DENS_EXTNAME, n, b, dens->r_edges, dens->profiles);
    if (f) {
      int st = 0;
      fits_close_file(f, &st);
      f = NULL;
    }
  }

  if (status == SIF_OK && out_vel) {
    uint64_t n;
    uint32_t b;
    sif_real ext;
    status = product_read_open(filepath, VEL_EXTNAME, &f);
    if (status == SIF_OK)
      status = profiles_shape(f, filepath, VEL_EXTNAME, &n, &b, &ext, NULL);
    if (status == SIF_OK && !(vel = sif__velocity_profiles_alloc(n, b, ext))) {
      SIF_LOG_ERROR(TAG, "%s: %s: out of memory", filepath, VEL_EXTNAME);
      status = SIF_ERR_ALLOC;
    }
    if (status == SIF_OK)
      status = profiles_rows_read(
        f, filepath, VEL_EXTNAME, n, b, vel->r_edges, vel->v_rad);
    if (f) {
      int st = 0;
      fits_close_file(f, &st);
    }
  }

  if (status != SIF_OK) {
    sif_density_profiles_free(dens);
    sif_velocity_profiles_free(vel);
    return status;
  }
  if (out_dens)
    *out_dens = dens;
  if (out_vel)
    *out_vel = vel;
  return SIF_OK;
}

/* ------------------------------------------------------------------------ */
/* size function                                                             */
/* ------------------------------------------------------------------------ */

/*
 * SIZE_FUNCTION and SIZE_FUNCTION_SET are the same table, a row per bin: its
 * edges and centre, the value and, if measured, the count and the Poisson
 * error -- what a plot reads. The covariance is a vector column, each bin's row
 * of the matrix, and so are the counts per region. A set has the bins of its
 * size functions one after the other, and a column that numbers them from 1.
 */

static void update_name(
  fitsfile* f, const char* key, const char* name, const char* what, int* st) {
  if (name)
    fits_update_key(f, TSTRING, key, (char*)name, what, st);
}

static void update_int(
  fitsfile* f, const char* key, uint32_t v, const char* what, int* st) {
  LONGLONG value = v;
  fits_update_key(f, TLONGLONG, key, &value, what, st);
}

/* The table and its keywords; cfitsio's status, or MEMORY_ALLOCATION. */
static int vsf_table_write(fitsfile* f, const char* extname,
  const sif_size_function_t* vsf, const uint32_t* n_bins, uint32_t n_vsfs) {

  const uint32_t b = vsf->n_bins;
  const size_t n_regions = vsf->n_regions;
  char cov_form[24], reg_form[24];
  snprintf(cov_form, sizeof cov_form, "%uD", b);
  snprintf(reg_form, sizeof reg_form, "%zuK", n_regions);

  char* ttype[10];
  char* tform[10];
  int n_cols = 0;
#define COLUMN(name, form)                                                     \
  (ttype[n_cols] = (name), tform[n_cols] = (char*)(form), ++n_cols)
  const int c_low = COLUMN("R_LOW", REAL_FORM);
  const int c_high = COLUMN("R_HIGH", REAL_FORM);
  const int c_centre = COLUMN("R_CENTRE", REAL_FORM);
  const int c_value = COLUMN("VALUE", REAL_FORM);
  const int c_count = vsf->counts ? COLUMN("COUNT", "1K") : 0;
  const int c_error =
    vsf->poisson_error ? COLUMN("POISSON_ERROR", REAL_FORM) : 0;
  const int c_volume =
    vsf->effective_volume ? COLUMN("EFFECTIVE_VOLUME", REAL_FORM) : 0;
  const int c_cov = vsf->covariance ? COLUMN("COVARIANCE", cov_form) : 0;
  const int c_reg = vsf->covariance ? COLUMN("REGION_COUNTS", reg_form) : 0;
  const int c_index = n_bins ? COLUMN("SIZE_FUNCTION", "1J") : 0;
#undef COLUMN

  /* A row per bin, so the counts go in transposed. */
  LONGLONG* by_bin = NULL;
  if (c_reg) {
    by_bin = malloc(n_regions * b * sizeof(LONGLONG));
    if (!by_bin)
      return MEMORY_ALLOCATION;
    for (size_t r = 0; r < n_regions; r++)
      for (size_t i = 0; i < b; i++)
        by_bin[i * n_regions + r] = (LONGLONG)vsf->region_counts[r * b + i];
  }

  int st = hdu_remove(f, extname);
  fits_create_tbl(f, BINARY_TBL, b, n_cols, ttype, tform, NULL, extname, &st);
  hdu_mark(f, &st);

  if (n_bins)
    update_int(f, "N_VSFS", n_vsfs, "size functions", &st);
  update_int(f, "N_BINS", b, NULL, &st);
  update_name(f, "UNITS", sif__vsf_units_name(vsf->units),
    "VALUE per unit ln R, or per unit R", &st);
  update_name(f, "SOURCE", sif__vsf_source_name(vsf->source), NULL, &st);
  update_name(
    f, "JOIN", sif__vsf_join_name(vsf->join), "relation of the boxes", &st);
  update_int(f, "N_BOXES", vsf->n_boxes, NULL, &st);
  update_real(f, "VOLUME", vsf->volume, "total, 0 if not known", &st);
  if (vsf->covariance) {
    update_name(
      f, "METHOD", sif__vsf_method_name(vsf->method), "of the covariance", &st);
    update_int(f, "REG_SIDE", vsf->regions_per_side,
      "regions along each side of a box", &st);
    update_int(f, "N_REGION", vsf->n_regions, "regions", &st);
  }
  if (vsf->domain) {
    const sif_emu_domain_t* d = vsf->domain;
    update_int(
      f, "EMU_IN", d->in_domain ? 1 : 0, "in the emulator's domain", &st);
    update_int(f, "EMU_NOUT", d->n_bins_outside, "bins outside it", &st);
    update_real(f, "EMU_NU", (double)d->nu_origin, "nu at the origin", &st);
    update_real(
      f, "EMU_MASS", (double)d->first_step_mass, "first step mass", &st);
    update_real(f, "EMU_ERR", (double)d->expected_error, "expected error", &st);
  }

  /* The edges of each size function, one more than its bins. */
  LONGLONG row = 1;
  for (uint32_t v = 0; v < n_vsfs && b > 0; v++) {
    const LONGLONG nb = n_bins ? n_bins[v] : b;
    sif_real* edges = vsf->r_edges + (row - 1) + v;
    int index = (int)v + 1;
    if (nb > 0) {
      fits_write_col(f, REAL_TYPE, c_low, row, 1, nb, edges, &st);
      fits_write_col(f, REAL_TYPE, c_high, row, 1, nb, edges + 1, &st);
    }
    for (LONGLONG i = 0; c_index && i < nb; i++)
      fits_write_col(f, TINT, c_index, row + i, 1, 1, &index, &st);
    row += nb;
  }
  if (b > 0) {
    fits_write_col(f, REAL_TYPE, c_centre, 1, 1, b, vsf->r_centres, &st);
    fits_write_col(f, REAL_TYPE, c_value, 1, 1, b, vsf->values, &st);
    /* Signed, as the column is: older cfitsio has no TULONGLONG. */
    if (c_count)
      fits_write_col(f, TLONGLONG, c_count, 1, 1, b, vsf->counts, &st);
    if (c_error)
      fits_write_col(f, REAL_TYPE, c_error, 1, 1, b, vsf->poisson_error, &st);
    if (c_volume)
      fits_write_col(
        f, REAL_TYPE, c_volume, 1, 1, b, vsf->effective_volume, &st);
    if (c_cov)
      fits_write_col(
        f, TDOUBLE, c_cov, 1, 1, (LONGLONG)b * b, vsf->covariance, &st);
    if (c_reg)
      fits_write_col(
        f, TLONGLONG, c_reg, 1, 1, (LONGLONG)(n_regions * b), by_bin, &st);
  }
  free(by_bin);
  return st;
}

/* Writes the table to the file; *refused as product_open() sets it. */
static int vsf_write(const char* filepath, const char* extname,
  const sif_size_function_t* vsf, const uint32_t* n_bins, uint32_t n_vsfs,
  bool* refused) {
  fitsfile* f;
  sif__replace_t replace;
  if (product_open(filepath, extname, NULL, &f, &replace, refused) != SIF_OK)
    return SIF_ERR_IO;
  const int st = vsf_table_write(f, extname, vsf, n_bins, n_vsfs);
  return product_close(f, st, SIF_OK, filepath, &replace);
}

/* Reads a whole column of @p width values a row. An error, logged, if it is
 * missing or of another width; cfitsio's own failures are left in *st. */
static int vsf_column_read(fitsfile* f, const char* path, const char* extname,
  const char* name, int type, uint32_t width, uint32_t n_rows, void* out,
  int* st) {
  int col = 0, code = 0;
  LONGLONG repeat = 0;
  fits_get_colnum(f, CASEINSEN, (char*)name, &col, st);
  fits_get_coltypell(f, col, &code, &repeat, NULL, st);
  if (*st)
    return SIF_ERR_IO;
  if (repeat != (LONGLONG)width) {
    SIF_LOG_ERROR(TAG, "%s: %s: column %s: %lld values a row, expected %u",
      path, extname, name, (long long)repeat, width);
    return SIF_ERR_IO;
  }
  int anynul = 0;
  fits_read_col(
    f, type, col, 1, 1, (LONGLONG)width * n_rows, NULL, out, &anynul, st);
  return *st ? SIF_ERR_IO : SIF_OK;
}

static bool has_column(fitsfile* f, const char* name) {
  int col = 0, st = 0;
  fits_get_colnum(f, CASEINSEN, (char*)name, &col, &st);
  fits_clear_errmsg();
  return st == 0;
}

/* A count keyword, 0 if it is not there. */
static uint32_t key_count(fitsfile* f, const char* key) {
  LONGLONG v = 0;
  int st = 0;
  fits_read_key(f, TLONGLONG, key, &v, NULL, &st);
  fits_clear_errmsg();
  return st || v < 0 || v > UINT32_MAX ? 0 : (uint32_t)v;
}

/* A keyword naming one of an enum's values, @p absent if it is not there. */
static int key_enum(fitsfile* f, const char* path, const char* extname,
  const char* key, int (*parse)(const char*), int absent, int* out) {
  char text[FLEN_VALUE];
  key_string(f, key, text);
  *out = text[0] ? parse(text) : absent;
  if (*out >= 0)
    return SIF_OK;
  SIF_LOG_ERROR(
    TAG, "%s: %s: %s: unknown value '%s'", path, extname, key, text);
  return SIF_ERR_IO;
}

/* The edges of every size function: each has a lower edge a row, and the last
 * row's upper one. */
static void vsf_edges_read(fitsfile* f, const uint32_t* n_bins, uint32_t n_vsfs,
  sif_real* edges, int* st) {
  int low = 0, high = 0, anynul = 0;
  fits_get_colnum(f, CASEINSEN, "R_LOW", &low, st);
  fits_get_colnum(f, CASEINSEN, "R_HIGH", &high, st);
  LONGLONG row = 1;
  for (uint32_t v = 0; v < n_vsfs; v++) {
    const LONGLONG nb = n_bins[v];
    fits_read_col(f, REAL_TYPE, low, row, 1, nb, NULL, edges, &anynul, st);
    fits_read_col(
      f, REAL_TYPE, high, row + nb - 1, 1, 1, NULL, edges + nb, &anynul, st);
    row += nb;
    edges += nb + 1;
  }
}

/* The current table; NULL with *st set, or logged. */
static sif_size_function_t* vsf_table_read(fitsfile* f, const char* path,
  const char* extname, const uint32_t* n_bins, uint32_t n_vsfs,
  uint32_t n_total, int* st) {

  /* v0.7 and earlier: VSF, ERR and the options, zeros where not measured. */
  const bool v07 = has_column(f, "VSF");
  const bool has_covariance = has_column(f, "COVARIANCE");
  const uint32_t n_regions = key_count(f, "N_REGION");
  if (has_covariance && n_regions == 0) {
    SIF_LOG_ERROR(TAG, "%s: %s: N_REGION: missing or 0", path, extname);
    return NULL;
  }

  sif_size_function_t* vsf =
    has_covariance ? sif__size_function_joined_alloc(n_total, n_vsfs, n_regions)
                   : sif__size_function_alloc(n_total, has_column(f, "COUNT"));
  if (!vsf)
    return NULL;

#define READ(name, type, width, out)                                           \
  (vsf_column_read(                                                            \
     f, path, extname, (name), (type), (width), n_total, (out), st) == SIF_OK)

  vsf_edges_read(f, n_bins, n_vsfs, vsf->r_edges, st);
  bool ok = !*st && READ("R_CENTRE", REAL_TYPE, 1, vsf->r_centres) &&
            READ(v07 ? "VSF" : "VALUE", REAL_TYPE, 1, vsf->values);
  if (vsf->counts)
    ok = ok && READ("COUNT", TLONGLONG, 1, vsf->counts) &&
         READ(v07 ? "ERR" : "POISSON_ERROR", REAL_TYPE, 1, vsf->poisson_error);
  if (has_column(f, "EFFECTIVE_VOLUME"))
    ok = ok && sif__size_function_reserve_effective_volume(vsf) == SIF_OK &&
         READ("EFFECTIVE_VOLUME", REAL_TYPE, 1, vsf->effective_volume);

  if (v07) {
    LONGLONG options = 0;
    fits_read_key(f, TLONGLONG, "OPTIONS", &options, NULL, st);
    if (!ok || *st)
      goto fail;
    sif__size_function_from_v07(vsf, (sif_option)options);
    return vsf;
  }

  int units = 0, source = 0, join = 0, method = 0;
  ok = ok &&
       key_enum(f, path, extname, "UNITS", sif__vsf_units_parse, 0, &units) ==
         SIF_OK &&
       key_enum(f, path, extname, "SOURCE", sif__vsf_source_parse,
         SIF_VSF_SOURCE_UNKNOWN, &source) == SIF_OK &&
       key_enum(f, path, extname, "JOIN", sif__vsf_join_parse,
         SIF_VSF_JOIN_NONE, &join) == SIF_OK &&
       key_enum(f, path, extname, "METHOD", sif__vsf_method_parse,
         SIF_VSF_METHOD_NONE, &method) == SIF_OK;
  if (!ok)
    goto fail;
  vsf->units = (sif_vsf_units_t)units;
  vsf->source = (sif_vsf_source_t)source;
  vsf->join = (sif_vsf_join_t)join;
  vsf->method = (sif_vsf_method_t)method;
  vsf->n_boxes = key_count(f, "N_BOXES");
  fits_read_key(f, TDOUBLE, "VOLUME", &vsf->volume, NULL, st);

  if (has_covariance) {
    vsf->regions_per_side = key_count(f, "REG_SIDE");
    LONGLONG* by_bin = malloc((size_t)n_regions * n_total * sizeof(LONGLONG));
    if (!by_bin)
      *st = MEMORY_ALLOCATION;
    ok = by_bin && READ("COVARIANCE", TDOUBLE, n_total, vsf->covariance) &&
         READ("REGION_COUNTS", TLONGLONG, n_regions, by_bin);
    for (size_t r = 0; ok && r < n_regions; r++)
      for (size_t i = 0; i < n_total; i++)
        vsf->region_counts[r * n_total + i] =
          (uint64_t)by_bin[i * n_regions + r];
    free(by_bin);
  }
#undef READ

  int in_domain = 0, key_st = 0;
  fits_read_key(f, TINT, "EMU_IN", &in_domain, NULL, &key_st);
  fits_clear_errmsg();
  if (!key_st) {
    double nu = 0.0, mass = 0.0, error = 0.0;
    fits_read_key(f, TDOUBLE, "EMU_NU", &nu, NULL, st);
    fits_read_key(f, TDOUBLE, "EMU_MASS", &mass, NULL, st);
    fits_read_key(f, TDOUBLE, "EMU_ERR", &error, NULL, st);
    const sif_emu_domain_t domain = {in_domain, key_count(f, "EMU_NOUT"),
      (sif_real)nu, (sif_real)mass, (sif_real)error};
    ok = ok && sif__size_function_domain_set(vsf, &domain) == SIF_OK;
  }
  if (ok && !*st)
    return vsf;

fail:
  sif_size_function_free(vsf);
  return NULL;
}

/* The bins of each size function of a set, counted off the column that numbers
 * them; NULL, logged. */
static uint32_t* vsf_set_bins_read(
  fitsfile* f, const char* path, uint32_t n_vsfs, uint32_t n_total, int* st) {
  uint32_t* n_bins = n_vsfs ? calloc(n_vsfs, sizeof(uint32_t)) : NULL;
  int* index = malloc((size_t)n_total * sizeof(int));
  bool ok = n_bins && index &&
            vsf_column_read(f, path, VSF_SET_EXTNAME, "SIZE_FUNCTION", TINT, 1,
              n_total, index, st) == SIF_OK;
  for (uint32_t i = 0; ok && i < n_total; i++) {
    ok = index[i] >= 1 && (uint32_t)index[i] <= n_vsfs &&
         (i == 0 || index[i] >= index[i - 1]);
    if (ok)
      n_bins[index[i] - 1]++;
  }
  for (uint32_t v = 0; ok && v < n_vsfs; v++)
    ok = n_bins[v] > 0;
  if (!ok && !*st)
    SIF_LOG_ERROR(TAG,
      "%s: " VSF_SET_EXTNAME ": SIZE_FUNCTION does not number %u size "
      "functions in order",
      path, n_vsfs);
  free(index);
  if (ok)
    return n_bins;
  free(n_bins);
  return NULL;
}

/* Opens a file at a size function table and reads how many rows it has. */
static fitsfile* vsf_open(
  const char* path, const char* extname, uint32_t* n_rows) {
  fitsfile* f;
  const int open_status = product_read_open(path, extname, &f);
  if (open_status != SIF_OK) {
    sif__error_status_set(open_status);
    return NULL;
  }
  LONGLONG rows = 0;
  int st = 0;
  fits_get_num_rowsll(f, &rows, &st);
  const uint32_t declared = key_count(f, "N_BINS");
  if (!st && declared > 0 && rows == (LONGLONG)declared) {
    *n_rows = declared;
    return f;
  }
  if (st)
    log_fits(st, "%s: %s", path, extname);
  else
    SIF_LOG_ERROR(TAG,
      "%s: %s: N_BINS = %u, %lld rows (expected the same, > 0)", path, extname,
      declared, (long long)rows);
  st = 0;
  fits_close_file(f, &st);
  return NULL;
}

/* Closes it, and says why the read failed if cfitsio knows. */
static void vsf_close(
  fitsfile* f, const char* path, const char* extname, int st) {
  int close_st = 0;
  fits_close_file(f, &close_st);
  uint64_t bytes = 0;
  if (st && is_truncated(path, &bytes))
    log_truncated(path, bytes);
  else if (st)
    log_fits(st, "%s: %s", path, extname);
}

int sif_size_function_write_fits(
  const char* filepath, const sif_size_function_t* vsf) {
  if (!filepath || !vsf) {
    SIF_LOG_ERROR(TAG, "sif_size_function_write_fits: NULL argument");
    return SIF_ERR_INVALID;
  }
  bool refused = false;
  const int status = vsf_write(filepath, VSF_EXTNAME, vsf, NULL, 1, &refused);
  if (refused)
    return sif__text_fallback_size_function(&FALLBACK, filepath, vsf);
  if (status == SIF_OK)
    SIF_LOG_INFO(TAG, "%s: size function saved (FITS)", filepath);
  return status;
}

sif_size_function_t* sif_size_function_read_fits(const char* filepath) {
  if (!filepath) {
    SIF_LOG_ERROR(TAG, "sif_size_function_read_fits: NULL path");
    return NULL;
  }
  uint32_t n_bins = 0;
  fitsfile* f = vsf_open(filepath, VSF_EXTNAME, &n_bins);
  if (!f)
    return NULL;
  int st = 0;
  sif_size_function_t* vsf =
    vsf_table_read(f, filepath, VSF_EXTNAME, &n_bins, 1, n_bins, &st);
  vsf_close(f, filepath, VSF_EXTNAME, st);
  return vsf;
}

int sif_size_function_set_write_fits(
  const char* filepath, const sif_size_function_set_t* set) {
  if (!filepath || !set) {
    SIF_LOG_ERROR(TAG, "sif_size_function_set_write_fits: NULL argument");
    return SIF_ERR_INVALID;
  }
  uint32_t* n_bins = NULL;
  sif_size_function_t* joined =
    sif__size_function_set_joined(TAG, set, &n_bins);
  if (!joined)
    return SIF_ERR_INVALID;
  bool refused = false;
  const int status =
    vsf_write(filepath, VSF_SET_EXTNAME, joined, n_bins, set->n_vsfs, &refused);
  sif_size_function_free(joined);
  free(n_bins);
  if (refused)
    return sif__text_fallback_size_function_set(&FALLBACK, filepath, set);
  if (status == SIF_OK)
    SIF_LOG_INFO(
      TAG, "%s: set of %u size functions saved (FITS)", filepath, set->n_vsfs);
  return status;
}

sif_size_function_set_t* sif_size_function_set_read_fits(const char* filepath) {
  if (!filepath) {
    SIF_LOG_ERROR(TAG, "sif_size_function_set_read_fits: NULL path");
    return NULL;
  }
  uint32_t n_total = 0;
  fitsfile* f = vsf_open(filepath, VSF_SET_EXTNAME, &n_total);
  if (!f)
    return NULL;

  int st = 0;
  const uint32_t n_vsfs = key_count(f, "N_VSFS");
  sif_size_function_set_t* set = NULL;
  uint32_t* n_bins = vsf_set_bins_read(f, filepath, n_vsfs, n_total, &st);
  sif_size_function_t* joined = n_bins
                                  ? vsf_table_read(f, filepath, VSF_SET_EXTNAME,
                                      n_bins, n_vsfs, n_total, &st)
                                  : NULL;
  if (joined && !joined->covariance)
    SIF_LOG_ERROR(
      TAG, "%s: " VSF_SET_EXTNAME ": no COVARIANCE column", filepath);
  else if (joined)
    set = sif__size_function_set_split(joined, n_bins, n_vsfs);
  sif_size_function_free(joined);
  free(n_bins);
  vsf_close(f, filepath, VSF_SET_EXTNAME, st);
  return set;
}

/* ------------------------------------------------------------------------ */
/* keywords                                                                  */
/* ------------------------------------------------------------------------ */

/* Opens a file at the HDU a keyword lives in: the primary header for NULL or
 * "", otherwise an extension number or an EXTNAME. */
static int open_at(
  const char* path, const char* hdu, int mode, fitsfile** out) {
  *out = NULL;
  if (!path) {
    SIF_LOG_ERROR(TAG, "keyword: NULL path");
    return SIF_ERR_INVALID;
  }

  fitsfile* f = NULL;
  int fstatus = 0;
  if (open_file(path, mode, &f) != SIF_OK)
    return SIF_ERR_IO;
  if (hdu && *hdu) {
    int hdutype = 0;
    const int status = move_to_hdu(f, path, hdu, &hdutype);
    if (status != SIF_OK) {
      fstatus = 0;
      fits_close_file(f, &fstatus);
      return status;
    }
  }
  *out = f;
  return SIF_OK;
}

/* A keyword's value as written, and its kind, or MISSING. Names longer than
 * eight characters are the HIERARCH keywords cfitsio writes for them. */
static sif_fits_key_kind_t key_raw(
  fitsfile* f, const char* key, char value[FLEN_VALUE]) {
  char name[FLEN_KEYWORD + 16];
  snprintf(name, sizeof name, "%s", key);
  int fstatus = 0;
  fits_read_keyword(f, name, value, NULL, &fstatus);
  if (fstatus) {
    fits_clear_errmsg();
    return SIF_FITS_KEY_MISSING;
  }

  char dtype = 0;
  fits_get_keytype(value, &dtype, &fstatus);
  if (fstatus) {
    fits_clear_errmsg();
    return SIF_FITS_KEY_MISSING; /* a keyword with no value */
  }
  switch (dtype) {
  case 'C':
    return SIF_FITS_KEY_STRING;
  case 'L':
    return SIF_FITS_KEY_LOGICAL;
  case 'I':
    return SIF_FITS_KEY_INT;
  case 'F':
    return SIF_FITS_KEY_REAL;
  default:
    return SIF_FITS_KEY_MISSING; /* complex: nothing here reads it */
  }
}

sif_fits_key_kind_t sif_fits_key_kind(
  const char* path, const char* hdu, const char* key) {
  fitsfile* f;
  if (!key || open_at(path, hdu, READONLY, &f) != SIF_OK)
    return SIF_FITS_KEY_MISSING;
  char value[FLEN_VALUE];
  const sif_fits_key_kind_t kind = key_raw(f, key, value);
  int fstatus = 0;
  fits_close_file(f, &fstatus);
  return kind;
}

double sif_fits_get_key_real(
  const char* path, const char* hdu, const char* key) {
  fitsfile* f;
  if (!key || open_at(path, hdu, READONLY, &f) != SIF_OK)
    return 0.0;

  char value[FLEN_VALUE];
  double out = 0.0;
  const sif_fits_key_kind_t kind = key_raw(f, key, value);
  if (kind == SIF_FITS_KEY_LOGICAL) {
    out = value[0] == 'T' ? 1.0 : 0.0;
  } else if (kind == SIF_FITS_KEY_INT || kind == SIF_FITS_KEY_REAL) {
    char name[FLEN_KEYWORD + 16];
    snprintf(name, sizeof name, "%s", key);
    int fstatus = 0;
    fits_read_key(f, TDOUBLE, name, &out, NULL, &fstatus);
    if (fstatus) {
      fits_clear_errmsg();
      out = 0.0;
    }
  } else if (kind == SIF_FITS_KEY_STRING) {
    SIF_LOG_WARNING(TAG, "%s: keyword %s: text, not a number", path, key);
  }

  int fstatus = 0;
  fits_close_file(f, &fstatus);
  return out;
}

void sif_fits_get_key_string(
  const char* path, const char* hdu, const char* key, char* buf, size_t len) {
  if (!buf || len == 0)
    return;
  buf[0] = '\0';

  fitsfile* f;
  if (!key || open_at(path, hdu, READONLY, &f) != SIF_OK)
    return;

  char value[FLEN_VALUE];
  const sif_fits_key_kind_t kind = key_raw(f, key, value);
  if (kind == SIF_FITS_KEY_STRING) {
    /* The value without its quotes, and a long string whole: cfitsio follows
     * CONTINUE cards and allocates what it finds. */
    char name[FLEN_KEYWORD + 16];
    snprintf(name, sizeof name, "%s", key);
    char* text = NULL;
    int fstatus = 0;
    fits_read_key_longstr(f, name, &text, NULL, &fstatus);
    if (!fstatus && text)
      snprintf(buf, len, "%s", text);
    else
      fits_clear_errmsg();
    if (text)
      fits_free_memory(text, &fstatus);
  } else if (kind != SIF_FITS_KEY_MISSING) {
    /* A number or a logical, as written: "1.5", "T". */
    snprintf(buf, len, "%s", value);
  }

  int fstatus = 0;
  fits_close_file(f, &fstatus);
}

/* Writes one keyword, replacing any of the same name. */
static int set_key(
  const char* path, const char* hdu, const char* key, int type, void* value) {
  if (!key || !*key) {
    SIF_LOG_ERROR(TAG, "%s: keyword: no name", path ? path : "(null)");
    return SIF_ERR_INVALID;
  }
  fitsfile* f;
  int status = open_at(path, hdu, READWRITE, &f);
  if (status != SIF_OK)
    return status;

  char name[FLEN_KEYWORD + 16];
  snprintf(name, sizeof name, "%s", key);
  int fstatus = 0;
  if (type == TSTRING)
    status = update_text(f, path, name, value, &fstatus);
  else if (type == TDOUBLE)
    update_real(f, name, *(const double*)value, NULL, &fstatus);
  else
    fits_update_key(f, type, name, value, NULL, &fstatus);
  if (fstatus) {
    log_fits(fstatus, "%s: keyword %s", path, key);
    status = fstatus == BAD_KEYCHAR || fstatus == BAD_ORDER ? SIF_ERR_INVALID
                                                            : SIF_ERR_IO;
  }
  int close_status = 0;
  fits_close_file(f, &close_status);
  if (status == SIF_OK && close_status) {
    log_fits(close_status, "%s: write", path);
    status = SIF_ERR_IO;
  }
  return status;
}

int sif_fits_set_key_int(
  const char* path, const char* hdu, const char* key, int64_t value) {
  LONGLONG v = (LONGLONG)value;
  return set_key(path, hdu, key, TLONGLONG, &v);
}

int sif_fits_set_key_real(
  const char* path, const char* hdu, const char* key, double value) {
  if (!isfinite(value)) {
    SIF_LOG_ERROR(TAG, "%s: keyword %s: %g has no FITS representation",
      path ? path : "(null)", key ? key : "(null)", value);
    return SIF_ERR_INVALID;
  }
  return set_key(path, hdu, key, TDOUBLE, &value);
}

int sif_fits_set_key_string(
  const char* path, const char* hdu, const char* key, const char* value) {
  if (!value) {
    SIF_LOG_ERROR(TAG, "%s: keyword %s: NULL value", path ? path : "(null)",
      key ? key : "(null)");
    return SIF_ERR_INVALID;
  }
  return set_key(path, hdu, key, TSTRING, (void*)value);
}

#undef CAT_EXTNAME
#undef DENS_EXTNAME
#undef VEL_EXTNAME
#undef VSF_EXTNAME
#undef VSF_SET_EXTNAME
#undef FORMAT_KEY
#undef FORMAT_NAME
#undef MAX_PROFILE_BINS
#undef REAL_TYPE
#undef REAL_CODE
#undef REAL_FORM
#undef TAG
#undef CHUNK
