/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/io/catalogue_io.h"

#include "internal.h"
#include "sif/utils/logger.h"
#include "structures/catalogue_internal.h"
#include "utils/logger_internal.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define TAG "io.catalogue"

/*
 * Longest row the reader accepts. A row of every column at the widest
 * SIF_PRI_REAL is about 150 characters, so this is room to spare, not a limit
 * a written file can reach; a longer one is refused as malformed. A comment
 * may be of any length: a metadata string is.
 */
#define CATALOGUE_LINE_MAX 4096

/* Values a row may hold: the six sif writes, and room for columns another
 * tool added that the reader skips. Past the last column a layout places,
 * a row may run on with anything. */
#define CATALOGUE_MAX_COLS 64

int sif_catalogue_write_ascii(
  const char* filepath, const sif_catalogue_t* catalogue) {
  if (!catalogue || !filepath) {
    SIF_LOG_ERROR(TAG, "sif_catalogue_write_ascii: NULL argument");
    return SIF_ERR_INVALID;
  }

  sif__replace_t out;
  FILE* file = sif__replace_fopen(&out, TAG, filepath, "w");
  if (!file)
    return SIF_ERR_IO;

  /* The count goes first so the reader can allocate the catalogue once,
   * instead of growing it a void at a time or scanning the file twice; the
   * names say what each column is, sky or Cartesian, footprint or not. Both
   * behind '#', so numpy.loadtxt and friends read the rows as they are. */
  fprintf(file, "#n=%" PRIu64 "\n", catalogue->n_voids);

  /* The catalogue's metadata, one key a line, before the names: strings in
   * quotes, so that "10" comes back a string, numbers as they are. */
  for (uint32_t m = 0; m < sif_catalogue_meta_count(catalogue); m++) {
    const char* key = sif_catalogue_meta_name(catalogue, m);
    switch (sif_catalogue_meta_kind(catalogue, key)) {
    case SIF_CATALOGUE_META_INT:
      fprintf(file, "#%s=%lld\n", key,
        (long long)sif_catalogue_meta_int_get(catalogue, key));
      break;
    case SIF_CATALOGUE_META_REAL:
      fprintf(file, "#%s=", key);
      sif__io_put_real(file, sif_catalogue_meta_real_get(catalogue, key));
      fputc('\n', file);
      break;
    case SIF_CATALOGUE_META_STRING:
      fprintf(
        file, "#%s=\"%s\"\n", key, sif_catalogue_meta_string_get(catalogue, key));
      break;
    case SIF_CATALOGUE_META_MISSING:
      break;
    }
  }
  fputs(catalogue->units == SIF_COORDINATES_SKY ? "#ra dec z r" : "#cx cy cz r",
    file);
  if (catalogue->footprint)
    fputs(" footprint footprint_shell", file);
  if (catalogue->radii_errors)
    fputs(" r_error", file);
  fputc('\n', file);

  /* SIF_PRI_REAL round-trips: a catalogue written and read back gives the same
   * radii bit for bit, which is what lets a size function computed from the
   * file match one computed in memory. */
  for (uint64_t i = 0; i < catalogue->n_voids; i++) {
    fprintf(file,
      SIF_PRI_REAL " " SIF_PRI_REAL " " SIF_PRI_REAL " " SIF_PRI_REAL,
      catalogue->cx[i], catalogue->cy[i], catalogue->cz[i], catalogue->radii[i]);
    if (catalogue->footprint)
      fprintf(file, " " SIF_PRI_REAL " " SIF_PRI_REAL, catalogue->footprint[i],
        catalogue->footprint_shell[i]);
    if (catalogue->radii_errors)
      fprintf(file, " " SIF_PRI_REAL, catalogue->radii_errors[i]);
    fputc('\n', file);
  }

  if (sif__replace_fclose(&out, TAG, file) != SIF_OK)
    return SIF_ERR_IO;

  SIF_LOG_INFO(
    TAG, "%s: %" PRIu64 " voids saved (ASCII)", filepath, catalogue->n_voids);
  return SIF_OK;
}

/* ------------------------------------------------------------------------ */
/* reading                                                                   */
/* ------------------------------------------------------------------------ */

/* getline()'s buffer. */
typedef struct {
  char* s;
  size_t cap;
} line_t;

/* What a line of the file is. */
typedef enum { LINE_END, LINE_TOO_LONG, LINE_COMMENT, LINE_DATA } line_kind_t;

/*
 * The next line that holds anything, into `line`, and what it is. Blank lines
 * are skipped, as the whitespace-driven reader this replaced skipped them. A
 * comment comes back without its '#' and the blanks around it. `lineno`
 * counts every line read, blank ones included, so it is the line's number in
 * the file.
 */
static line_kind_t next_line(
  FILE* file, line_t* line, char** text, uint64_t* lineno) {
  ssize_t len;
  while ((len = getline(&line->s, &line->cap, file)) >= 0) {
    (*lineno)++;
    char* p = line->s + strspn(line->s, " \t\r\n");
    if (!*p)
      continue;
    if (*p != '#' && len >= CATALOGUE_LINE_MAX)
      return LINE_TOO_LONG;
    if (*p == '#') {
      p++;
      p += strspn(p, " \t");
      char* end = p + strlen(p);
      while (end > p && isspace((unsigned char)end[-1]))
        *--end = '\0';
      *text = p;
      return LINE_COMMENT;
    }
    *text = p;
    return LINE_DATA;
  }
  return LINE_END;
}

/* One value, parsed at the precision it is kept in: a float read through a
 * double and then rounded can land one ulp off the float that was written. */
static bool parse_real(const char* s, char** end, sif_real* out) {
  if (sizeof(sif_real) == 4)
    *out = (sif_real)strtof(s, end);
  else
    *out = (sif_real)strtod(s, end);
  return *end != s;
}

/*
 * The values of a data row, separated by blanks or commas, and how many; -1
 * for a row of more than CATALOGUE_MAX_COLS.
 *
 * With a `limit`, only the first `limit` columns are looked at. A column that
 * is not a number sets its bit in `bad` rather than failing: the caller knows
 * which columns it reads, and another tool's file can have a name or a flag
 * in one it skips.
 */
static int parse_row(const char* text, sif_real* v, int limit, uint64_t* bad) {
  static const char SEPARATORS[] = " \t\r\n,";
  int n = 0;
  const char* p = text;
  *bad = 0;
  for (;;) {
    p += strspn(p, SEPARATORS);
    if (!*p || (limit > 0 && n == limit))
      return n;
    if (n == CATALOGUE_MAX_COLS)
      return -1;
    const size_t len = strcspn(p, SEPARATORS);
    char* end;
    if (!parse_real(p, &end, &v[n]) || (size_t)(end - p) != len)
      *bad |= UINT64_C(1) << n;
    n++;
    p += len;
  }
}

/* Column @p col (from 0) of a data row, for a message: its start, and its
 * length through @p len. */
static const char* row_token(const char* text, int col, int* len) {
  static const char SEPARATORS[] = " \t\r\n,";
  const char* p = text + strspn(text, SEPARATORS);
  for (int c = 0; c < col && *p; c++) {
    p += strcspn(p, SEPARATORS);
    p += strspn(p, SEPARATORS);
  }
  const size_t n = strcspn(p, SEPARATORS);
  *len = n > 32 ? 32 : (int)n;
  return p;
}

/* Where each quantity sits in a row, or -1. */
typedef struct {
  int x, y, z, r, fp, fp_shell, r_error;
  bool sky;
} layout_t;

/* Whether a column name is one of `names`: sif's own first, then what other
 * tools, or sif's other formats, call the same quantity. */
static bool name_is(const char* name, const char* const* names) {
  for (; *names; names++)
    if (strcasecmp(name, *names) == 0)
      return true;
  return false;
}

/*
 * A comment that names the columns. It has to name the three centre
 * coordinates and a radius, one way or the other, to count: any other
 * comment is just a comment, and columns with names nobody reads are
 * skipped. Returns 1 for a layout, 0 for a comment that is not one, -1 for
 * one that mixes sky and Cartesian names.
 */
static int parse_names(char* text, layout_t* out) {
  static const char* const X[] = {"cx", "x", NULL};
  static const char* const Y[] = {"cy", "y", NULL};
  static const char* const Z[] = {"cz", "z", NULL};
  static const char* const RA[] = {"ra", NULL};
  static const char* const DEC[] = {"dec", NULL};
  static const char* const R[] = {"r", "radius", NULL};
  static const char* const FP[] = {"footprint", NULL};
  static const char* const FPS[] = {"footprint_shell", NULL};
  static const char* const R_ERROR[] = {"r_error", NULL};

  layout_t l = {-1, -1, -1, -1, -1, -1, -1, false};
  bool cartesian = false;
  int col = 0;
  char* save = NULL;
  for (char* tok = strtok_r(text, " \t,", &save); tok;
    tok = strtok_r(NULL, " \t,", &save), col++) {
    if (name_is(tok, X)) {
      l.x = col;
      cartesian = true;
    } else if (name_is(tok, Y)) {
      l.y = col;
      cartesian = true;
    } else if (name_is(tok, RA)) {
      l.x = col;
      l.sky = true;
    } else if (name_is(tok, DEC)) {
      l.y = col;
      l.sky = true;
    } else if (name_is(tok, Z)) {
      l.z = col;
    } else if (name_is(tok, R)) {
      l.r = col;
    } else if (name_is(tok, FP)) {
      l.fp = col;
    } else if (name_is(tok, FPS)) {
      l.fp_shell = col;
    } else if (name_is(tok, R_ERROR)) {
      l.r_error = col;
    }
  }

  if (l.x < 0 || l.y < 0 || l.z < 0 || l.r < 0)
    return 0;
  if (cartesian && l.sky)
    return -1;
  if ((l.fp < 0) != (l.fp_shell < 0))
    l.fp = l.fp_shell = -1; /* half a footprint is none */
  *out = l;
  return 1;
}

/*
 * A column format: the columns in order, as for the field readers -- `x y z`
 * (or `cx cy cz`) or `ra dec z` for the centre, `r` for the radius, `*` for
 * a column not read. Blanks and commas between names are optional. Every
 * mistake is refused, with where it is.
 */
static int parse_format(const char* fmt, layout_t* out) {
  layout_t l = {-1, -1, -1, -1, -1, -1, -1, false};
  bool cartesian = false;
  int col = 0;
  for (const char* p = fmt; *p;) {
    const char c = (char)tolower((unsigned char)*p);
    if (c == ' ' || c == '\t' || c == ',') {
      p++;
      continue;
    }
    const long at = (long)(p - fmt) + 1;
    int* slot = NULL;
    const char* name = NULL;
    int len = 1;
    if (c == 'c' && p[1] && strchr("xyz", tolower((unsigned char)p[1])))
      p++; /* cx cy cz: the same as x y z */
    const char d = (char)tolower((unsigned char)*p);
    if (d == '*') {
      p++;
      col++;
      continue;
    } else if (d == 'x' || d == 'y') {
      slot = d == 'x' ? &l.x : &l.y;
      name = d == 'x' ? "x" : "y";
      cartesian = true;
    } else if (d == 'z') {
      slot = &l.z;
      name = "z";
    } else if (d == 'r' && tolower((unsigned char)p[1]) == 'a') {
      slot = &l.x;
      name = "ra";
      len = 2;
      l.sky = true;
    } else if (d == 'r') {
      slot = &l.r;
      name = "r";
    } else if (d == 'd' && tolower((unsigned char)p[1]) == 'e' &&
               tolower((unsigned char)p[2]) == 'c') {
      slot = &l.y;
      name = "dec";
      len = 3;
      l.sky = true;
    } else {
      SIF_LOG_ERROR(TAG,
        "catalogue format '%s': position %ld: '%c' is not a column name (x y "
        "z | ra dec z, r, *)",
        fmt, at, *p);
      return SIF_ERR_INVALID;
    }
    if (*slot >= 0) {
      SIF_LOG_ERROR(TAG,
        "catalogue format '%s': position %ld: '%s' named twice", fmt, at, name);
      return SIF_ERR_INVALID;
    }
    *slot = col++;
    p += len;
  }

  if (cartesian && l.sky) {
    SIF_LOG_ERROR(TAG, "catalogue format '%s': mixes ra dec with x y", fmt);
    return SIF_ERR_INVALID;
  }
  if (l.x < 0 || l.y < 0 || l.z < 0 || l.r < 0) {
    SIF_LOG_ERROR(TAG,
      "catalogue format '%s': needs the centre (x y z | ra dec z) and r", fmt);
    return SIF_ERR_INVALID;
  }
  *out = l;
  return SIF_OK;
}

/* "n=123", with blanks allowed around the '='. */
static bool parse_count(const char* text, uint64_t* n) {
  if (tolower((unsigned char)text[0]) != 'n')
    return false;
  const char* p = text + 1;
  p += strspn(p, " \t");
  if (*p != '=')
    return false;
  p++;
  p += strspn(p, " \t");
  if (!isdigit((unsigned char)*p))
    return false;
  char* end;
  const unsigned long long v = strtoull(p, &end, 10);
  end += strspn(end, " \t");
  if (*end)
    return false;
  *n = (uint64_t)v;
  return true;
}

/*
 * A "key=value" comment, into the metadata of `into`: a quoted value is a
 * string, one that parses whole as an integer or a number is that, anything
 * else a string as written. Returns whether the comment was one; a key or a
 * value the catalogue does not allow is skipped with a warning, not fatal.
 */
static bool parse_meta(
  char* text, sif_catalogue_t* into, const char* path, uint64_t lineno) {
  char* eq = strchr(text, '=');
  if (!eq)
    return false;
  *eq = '\0';
  char* key = text;
  char* end = eq;
  while (end > key && isspace((unsigned char)end[-1]))
    *--end = '\0';
  char* value = eq + 1;
  value += strspn(value, " \t");

  if (!sif__catalogue_meta_key_ok(key)) {
    SIF_LOG_WARNING(TAG, "%s:%" PRIu64 ": '%s': not a metadata key, skipped",
      path, lineno, key);
    return true;
  }

  const size_t len = strlen(value);
  if (len >= 2 && value[0] == '"' && value[len - 1] == '"') {
    value[len - 1] = '\0';
    value++;
  } else {
    char* stop;
    int64_t i;
    bool digits;
    if (sif__io_parse_int(value, &i, &digits)) {
      (void)sif_catalogue_meta_int_set(into, key, i);
      return true;
    }
    const double d = strtod(value, &stop);
    if (!digits && stop != value && !*stop && isfinite(d)) {
      (void)sif_catalogue_meta_real_set(into, key, d);
      return true;
    }
  }
  if (strchr(value, '"')) {
    SIF_LOG_WARNING(TAG,
      "%s:%" PRIu64 ": '%s': value holds a double quote, skipped", path, lineno,
      key);
    return true;
  }
  (void)sif_catalogue_meta_string_set(into, key, value);
  return true;
}

/* Every exit after the file is open goes through here. */
static sif_catalogue_t* fail(
  FILE* file, line_t* line, sif_catalogue_t* catalogue) {
  free(line->s);
  sif_catalogue_free(catalogue);
  fclose(file);
  return NULL;
}

sif_catalogue_t* sif_catalogue_read_ascii(const char* filepath, const char* fmt) {
  if (!filepath) {
    SIF_LOG_ERROR(TAG, "sif_catalogue_read_ascii: NULL path");
    return NULL;
  }

  /* A format places the columns, and any names in the file are then just a
   * comment. It is checked before the file is opened. */
  layout_t layout = {0, 1, 2, 3, -1, -1, -1, false};
  if (fmt && parse_format(fmt, &layout) != SIF_OK) {
    sif__error_status_set(SIF_ERR_INVALID);
    return NULL;
  }
  const bool have_format = fmt != NULL;

  if (sif__io_check_readable(TAG, filepath, NULL) != SIF_OK)
    return NULL;
  FILE* file = fopen(filepath, "r");
  if (!file) {
    (void)sif__io_os_error(TAG, filepath, NULL, errno);
    return NULL;
  }

  line_t line = {NULL, 0};
  char* text = NULL;
  line_kind_t kind;
  uint64_t lineno = 0;

  /* --- the header: the comments before the first row --- */

  uint64_t n_voids = 0;
  bool have_count = false, have_names = have_format;
  long data_at = 0;       /* where the first row starts */
  uint64_t data_line = 0; /* and the lines before it */

  /* The metadata, held until the catalogue exists: its size is only known
   * once the header is read. */
  sif_catalogue_t* meta = sif_catalogue_alloc(1);
  if (!meta) {
    SIF_LOG_ERROR(TAG, "%s: out of memory", filepath);
    return fail(file, &line, NULL);
  }

  for (;;) {
    data_at = ftell(file);
    data_line = lineno;
    kind = next_line(file, &line, &text, &lineno);
    if (kind != LINE_COMMENT)
      break;
    if (!have_count && parse_count(text, &n_voids)) {
      have_count = true;
    } else if (strchr(text, '=')) {
      (void)parse_meta(text, meta, filepath, lineno);
    } else if (!have_names) { /* never with a format */
      const int named = parse_names(text, &layout);
      if (named < 0) {
        SIF_LOG_ERROR(TAG,
          "%s:%" PRIu64 ": column names mix ra dec with cx cy", filepath,
          lineno);
        sif_catalogue_free(meta);
        return fail(file, &line, NULL);
      }
      have_names = named == 1;
    }
  }

  /* A file from before the header: its first line is the count alone. */
  if (!have_count && !have_names && kind == LINE_DATA) {
    char* end;
    const unsigned long long legacy = strtoull(text, &end, 10);
    const char* rest = end + strspn(end, " \t\r\n");
    if (end != text && !*rest) {
      n_voids = (uint64_t)legacy;
      have_count = true;
      data_at = ftell(file);
      data_line = lineno;
      kind = next_line(file, &line, &text, &lineno);
    }
  }

  /* Without a count the rows are counted first, and then read. */
  if (!have_count) {
    for (line_kind_t k = kind; k != LINE_END;
      k = next_line(file, &line, &text, &lineno)) {
      if (k == LINE_TOO_LONG)
        break;
      n_voids += k == LINE_DATA;
    }
    if (fseek(file, data_at, SEEK_SET) != 0) {
      (void)sif__io_os_error(TAG, filepath, "seek", errno);
      sif_catalogue_free(meta);
      return fail(file, &line, NULL);
    }
    lineno = data_line;
    kind = next_line(file, &line, &text, &lineno);
  }

  sif_catalogue_t* catalogue = sif_catalogue_alloc(n_voids);
  const int copied = catalogue ? sif__catalogue_meta_copy(catalogue, meta) : SIF_OK;
  sif_catalogue_free(meta);
  if (!catalogue || copied != SIF_OK) {
    SIF_LOG_ERROR(
      TAG, "%s: %" PRIu64 " voids: out of memory", filepath, n_voids);
    return fail(file, &line, catalogue);
  }
  if (layout.sky)
    catalogue->units = SIF_COORDINATES_SKY;

  /*
   * Rows are required to be there: the count said how many, and a file that
   * stops short is truncated rather than merely small. Reading fewer would
   * hand back a catalogue whose tail is uninitialised memory.
   *
   * Without names, the first row decides the layout -- four columns, or six
   * with the footprint -- and every row after it has to agree. With them,
   * every row needs at least the columns they place.
   */
  int n_columns = 0;
  int needed = 0;
  const int placed[] = {layout.x, layout.y, layout.z, layout.r, layout.fp,
    layout.fp_shell, layout.r_error};
  const char* const placed_name[] = {layout.sky ? "ra" : "x",
    layout.sky ? "dec" : "y", "z", "r", "footprint", "footprint_shell",
    "r_error"};
  for (int c = 0; c < 7; c++)
    if (placed[c] + 1 > needed)
      needed = placed[c] + 1;

  sif_real v[CATALOGUE_MAX_COLS];
  uint64_t bad = 0;
  for (uint64_t i = 0; i < n_voids; i++) {
    while (kind == LINE_COMMENT)
      kind = next_line(file, &line, &text, &lineno);
    if (kind == LINE_TOO_LONG) {
      SIF_LOG_ERROR(TAG, "%s:%" PRIu64 ": line longer than %d characters",
        filepath, lineno, CATALOGUE_LINE_MAX - 2);
      return fail(file, &line, catalogue);
    }
    if (kind == LINE_END) {
      SIF_LOG_ERROR(TAG,
        "%s: %" PRIu64 " rows, header says %" PRIu64 " (truncated?)", filepath,
        i, n_voids);
      return fail(file, &line, catalogue);
    }

    const int got = parse_row(text, v, have_names ? needed : 0, &bad);
    if (got < 0) {
      SIF_LOG_ERROR(TAG, "%s:%" PRIu64 ": more than %d columns", filepath,
        lineno, CATALOGUE_MAX_COLS);
      return fail(file, &line, catalogue);
    }

    if (i == 0 && !have_names) {
      n_columns = got == 6 ? 6 : 4;
      if (got == 6) {
        layout.fp = 4;
        layout.fp_shell = 5;
      }
    }
    if (i == 0 && layout.fp >= 0 &&
        sif_catalogue_reserve_footprint(catalogue) != SIF_OK) {
      SIF_LOG_ERROR(TAG, "%s: footprint: out of memory", filepath);
      return fail(file, &line, catalogue);
    }

    if (i == 0 && layout.r_error >= 0 &&
        sif_catalogue_reserve_radii_errors(catalogue) != SIF_OK) {
      SIF_LOG_ERROR(TAG, "%s: r_error: out of memory", filepath);
      return fail(file, &line, catalogue);
    }

    if (have_names ? got < needed : got != n_columns) {
      SIF_LOG_ERROR(TAG, "%s:%" PRIu64 ": %d columns, expected %s%d", filepath,
        lineno, got, have_names ? "at least " : "",
        have_names ? needed : n_columns);
      return fail(file, &line, catalogue);
    }
    for (int c = 0; c < 7; c++)
      if (placed[c] >= 0 && (bad >> placed[c] & 1)) {
        int len;
        const char* tok = row_token(text, placed[c], &len);
        SIF_LOG_ERROR(TAG,
          "%s:%" PRIu64 ": column %d (%s): '%.*s' is not a number", filepath,
          lineno, placed[c] + 1, placed_name[c], len, tok);
        return fail(file, &line, catalogue);
      }

    catalogue->cx[i] = v[layout.x];
    catalogue->cy[i] = v[layout.y];
    catalogue->cz[i] = v[layout.z];
    catalogue->radii[i] = v[layout.r];
    if (layout.fp >= 0) {
      catalogue->footprint[i] = v[layout.fp];
      catalogue->footprint_shell[i] = v[layout.fp_shell];
    }
    if (layout.r_error >= 0)
      catalogue->radii_errors[i] = v[layout.r_error];
    kind = next_line(file, &line, &text, &lineno);
  }

  /* More rows than the count said is as wrong as fewer. */
  while (kind == LINE_COMMENT)
    kind = next_line(file, &line, &text, &lineno);
  if (kind != LINE_END) {
    SIF_LOG_ERROR(TAG, "%s:%" PRIu64 ": row beyond the header's n=%" PRIu64,
      filepath, lineno, n_voids);
    return fail(file, &line, catalogue);
  }
  if (ferror(file)) {
    (void)sif__io_os_error(TAG, filepath, "read", errno);
    return fail(file, &line, catalogue);
  }

  /* Filled in directly rather than through sif_catalogue_append(), so the size
   * has to be set by hand. */
  catalogue->n_voids = n_voids;

  free(line.s);
  fclose(file);
  SIF_LOG_INFO(TAG, "%s: %" PRIu64 " voids loaded (ASCII%s%s)", filepath,
    n_voids, catalogue->footprint ? ", with footprint" : "",
    layout.sky ? ", on the sky" : "");

  return catalogue;
}

#undef CATALOGUE_LINE_MAX
#undef CATALOGUE_MAX_COLS
