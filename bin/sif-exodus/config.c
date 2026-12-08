/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "config.h"

#include "sif/core/macros.h"
#include "sif/core/settings.h"
#include "sif/finder/exodus_finder.h"
#include "sif/io/field_io.h"
#include "sif/io/fits_io.h"
#include "sif/io/gadget_io.h"
#include "sif/utils/logger.h"

#include "lauxlib.h"
#include "lua.h"
#include "lualib.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* More radii than any ladder needs; a bound on what a helper will build. */
#define MAX_RADII 100000

/* --- what a configuration may say ------------------------------------ */

/* The top level: mode, which is a setting rather than a section, and the
 * sections. */
static const char* const SECTIONS[] = {"mode", "input", "grid", "mesh",
  "finder", "prior", "output", "run", "settings", NULL};

/* Some sections take other keys in a survey than in a box. */

/* An input -- a box's, or a survey's data or randoms -- is its path and
 * format, and the settings of that format, next to them: FORMAT_KEYS, in
 * the order of exodus_input_kind_t. */
static const char* const SOURCE_KEYS[] = {"path", "format", NULL};
static const char* const XFIELD_KEYS[] = {NULL};
static const char* const ASCII_KEYS[] = {
  "columns", "delimiter", "skip_header", NULL};
static const char* const BINARY_KEYS[] = {
  "columns", "precision", "layout", "endian", "header_bytes", NULL};
static const char* const GADGET_KEYS[] = {
  "snapformat", "ptype", "length", "masses", "fraction", "seed", NULL};
static const char* const FITS_KEYS[] = {
  "columns", "where", "hdu", "fraction", "seed", NULL};
static const char* const HDF5_KEYS[] = {
  "columns", "length_scale", "fraction", "seed", NULL};
static const char* const* const FORMAT_KEYS[] = {
  XFIELD_KEYS, ASCII_KEYS, BINARY_KEYS, GADGET_KEYS, FITS_KEYS, HDF5_KEYS};

/* Every key a box's input can hold, whatever its format: what tells a
 * setting written at the top level that it belongs there. */
static const char* const INPUT_KEYS[] = {"path", "format", "box_length",
  "columns", "delimiter", "skip_header", "precision", "layout", "endian",
  "header_bytes", "snapformat", "ptype", "length", "masses", "fraction", "seed",
  "where", "hdu", "length_scale", NULL};
/* A box's input holds one input, and its box. */
static const char* const BOX_INPUT_KEYS[] = {"box_length", NULL};
/* A survey's holds two, and what they share. */
static const char* const SURVEY_INPUT_KEYS[] = {"data", "random", "coordinates",
  "cosmology", "observer", "footprint_volume", NULL};
static const char* const COSMOLOGY_KEYS[] = {
  "omega_m", "omega_de", "omega_r", "w0", "wa", NULL};
/* The columns of a fits or hdf5 table: positions, or sky coordinates. */
static const char* const FITS_COLUMN_KEYS[] = {"x", "y", "z", "w", NULL};
static const char* const SKY_COLUMN_KEYS[] = {"ra", "dec", "z", "w", NULL};
/* Every name a columns table can hold; those not read in the run at hand
 * are refused with a message of their own, rather than as unknown. */
static const char* const COLUMN_NAMES[] = {
  "x", "y", "z", "w", "vx", "vy", "vz", "ra", "dec", NULL};
static const char* const GRID_KEYS[] = {
  "n_cells", "assignment", "interlace", NULL};
static const char* const MESH_KEYS[] = {"n_cells", NULL};
static const char* const SURVEY_MESH_KEYS[] = {
  "n_cells_data", "n_cells_random", NULL};
static const char* const FINDER_KEYS[] = {"radii", "radii_units", "threshold",
  "variant", "exodus_params", "overlap_fraction", "search_factor", NULL};
static const char* const EXODUS_PARAMS_KEYS[] = {"overlap_fraction",
  "overlap_radius", "ordering", "search_factor", "seeds", "refine_centres",
  "smoothing", "extend_reach", "overlap_rule", "deconvolution", NULL};
static const char* const OUTPUT_KEYS[] = {"path", "format", NULL};
static const char* const PRIOR_KEYS[] = {"path", "format", "columns", NULL};
static const char* const RUN_KEYS[] = {"threads", "log_level", "tune_fft",
  "checkpoint", "save_memory", "log_file", NULL};

/* Each section's keys, to tell a setting written at the top level where it
 * belongs. */
static const struct {
  const char* section;
  const char* const* keys;
} SECTION_KEYS[] = {{"input", INPUT_KEYS}, {"input", SURVEY_INPUT_KEYS},
  {"grid", GRID_KEYS}, {"mesh", MESH_KEYS}, {"mesh", SURVEY_MESH_KEYS},
  {"finder", FINDER_KEYS}, {"output", OUTPUT_KEYS}, {"run", RUN_KEYS}};

/* Enumerations, in the order of the C enums they stand for. */
static const char* const MODES[] = {"box", "survey", NULL};
/* Not an enum: sky is exodus_params_t::survey.sky. */
static const char* const COORDINATES[] = {"sky", "cartesian", NULL};
static const char* const INPUT_FORMATS[] = {
  "xfield", "ascii", "binary", "gadget", "fits", "hdf5", NULL};
static const char* const OUTPUT_FORMATS[] = {"hdf5", "ascii", "fits", NULL};
static const char* const LAYOUTS[] = {"rows", "blocks", NULL};
static const char* const PRECISIONS[] = {"float32", "float64", NULL};
static const char* const ENDIANS[] = {"native", "little", "big", NULL};
static const char* const LENGTHS[] = {"kpc", "mpc", "auto", NULL};
/* From SIF_ASSIGNMENT_NGP on. */
static const char* const ASSIGNMENTS[] = {"ngp", "cic", "tsc", "pcs", NULL};
static const char* const DECONVOLUTIONS[] = {"full", "aliasing", "none", NULL};
/* In the order of sif_exodus_variant_t. */
static const char* const VARIANTS[] = {
  "excursion-set", "lagrangian-excursion-set", NULL};
static const char* const SEEDS[] = {"cells", "minima", NULL};
/* In the order of exodus_refine_t. */
static const char* const REFINE_MODES[] = {
  "none", "newton", "gaussian-grid", "hill", NULL};
/* The exodus_refine_t a run's options ask for: the SIF_FINDER_REFINE_* values
 * are in the same order. */
static exodus_refine_t refine_of(uint32_t options) {
  return (exodus_refine_t)((options & SIF__FINDER_REFINE_MASK) /
                           SIF_FINDER_REFINE_NEWTON);
}
/* In the order of exodus_overlap_t. */
static const char* const OVERLAP_RADII[] = {"eulerian", "lagrangian", NULL};
/* In the order of exodus_ordering_t. */
static const char* const ORDERINGS[] = {"legacy", "fast", NULL};
/* In the order of exodus_rule_t. */
static const char* const OVERLAP_RULES[] = {
  "refuse", "displace", "max-volume", NULL};
/* The exodus_rule_t a run's options ask for. */
static exodus_rule_t overlap_rule_of(uint32_t options) {
  return (exodus_rule_t)((options & SIF__FINDER_OVERLAP_MASK) /
                              SIF_FINDER_OVERLAP_DISPLACE);
}
/* The exodus_ordering_t a run's options ask for. */
static exodus_ordering_t ordering_of(uint32_t options) {
  return (exodus_ordering_t)((options & SIF__FINDER_ORDER_MASK) /
                             SIF_FINDER_ORDER_FAST);
}
static const char* const LOG_LEVELS[] = {
  "trace", "debug", "info", "warning", "error", "none", NULL};

/* What the script may call, besides its own functions. */
static const char* const BASE_FUNCTIONS[] = {"assert", "error", "getmetatable",
  "ipairs", "next", "pairs", "pcall", "print", "rawequal", "rawget", "rawlen",
  "rawset", "select", "setmetatable", "tonumber", "tostring", "type", "xpcall",
  "_VERSION", NULL};
static const char* const OS_FUNCTIONS[] = {
  "clock", "date", "difftime", "getenv", "time", NULL};

static const char* const LUA_KEYWORDS[] = {"and", "break", "do", "else",
  "elseif", "end", "false", "for", "function", "global", "goto", "if", "in",
  "local", "nil", "not", "or", "repeat", "return", "then", "true", "until",
  "while", NULL};

/* --- small utilities ------------------------------------------------- */

static int list_index(const char* s, const char* const* list) {
  for (int i = 0; list[i]; i++)
    if (strcmp(s, list[i]) == 0)
      return i;
  return -1;
}

static bool ends_with(const char* s, const char* suffix) {
  const size_t n = strlen(s), m = strlen(suffix);
  return n >= m && strcmp(s + n - m, suffix) == 0;
}

/* Edit distance, for "did you mean": insertions, deletions, substitutions
 * and swaps of neighbours each cost one, so gird is one edit from grid.
 * Names are short; longer ones are simply never close. */
static size_t edit_distance(const char* a, const char* b) {
  const size_t la = strlen(a), lb = strlen(b);
  size_t d[32][32];
  if (la >= 32 || lb >= 32)
    return 32;

  for (size_t i = 0; i <= la; i++)
    d[i][0] = i;
  for (size_t j = 0; j <= lb; j++)
    d[0][j] = j;
  for (size_t i = 1; i <= la; i++) {
    for (size_t j = 1; j <= lb; j++) {
      size_t best = d[i - 1][j - 1] + (a[i - 1] != b[j - 1]);
      if (d[i - 1][j] + 1 < best)
        best = d[i - 1][j] + 1;
      if (d[i][j - 1] + 1 < best)
        best = d[i][j - 1] + 1;
      if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] &&
          d[i - 2][j - 2] + 1 < best)
        best = d[i - 2][j - 2] + 1;
      d[i][j] = best;
    }
  }
  return d[la][lb];
}

/* The candidate a name is most likely a misspelling of, or NULL. */
static const char* closest(const char* name, const char* const* candidates) {
  const char* best = NULL;
  size_t best_d = 3;
  for (int i = 0; candidates[i]; i++) {
    const size_t d = edit_distance(name, candidates[i]);
    const size_t allowed = strlen(candidates[i]) > 4 ? 2 : 1;
    if (d <= allowed && d < best_d) {
      best = candidates[i];
      best_d = d;
    }
  }
  return best;
}

static bool is_identifier(const char* s) {
  if (!(*s == '_' || (*s >= 'a' && *s <= 'z') || (*s >= 'A' && *s <= 'Z')))
    return false;
  for (s++; *s; s++)
    if (!(*s == '_' || (*s >= 'a' && *s <= 'z') || (*s >= 'A' && *s <= 'Z') ||
          (*s >= '0' && *s <= '9')))
      return false;
  return true;
}

/* The shortest %g that reads back as the same double; whole numbers plainly,
 * so that 10 is not 1e+01. */
static void format_double(char* buf, size_t n, double v) {
  if (v == floor(v) && fabs(v) < 1e15) {
    snprintf(buf, n, "%.0f", v);
    return;
  }
  for (int p = 1; p <= 17; p++) {
    snprintf(buf, n, "%.*g", p, v);
    if (strtod(buf, NULL) == v)
      return;
  }
}

/* The shortest %g that reads back as the same sif_real. */
static void format_real(char* buf, size_t n, sif_real v) {
  if (v == floor(v) && fabs(v) < 1e7) {
    snprintf(buf, n, "%.0f", (double)v);
    return;
  }
  for (int p = 1; p <= 17; p++) {
    snprintf(buf, n, "%.*g", p, (double)v);
    if ((sif_real)strtod(buf, NULL) == v)
      return;
  }
}

static void write_lua_string(FILE* out, const char* s) {
  fputc('"', out);
  for (const unsigned char* c = (const unsigned char*)s; *c; c++) {
    if (*c == '"' || *c == '\\')
      fprintf(out, "\\%c", *c);
    else if (*c == '\n')
      fputs("\\n", out);
    else if (*c == '\t')
      fputs("\\t", out);
    else if (*c < 0x20 || *c == 0x7f)
      fprintf(out, "\\%03u", *c);
    else
      fputc(*c, out);
  }
  fputc('"', out);
}

/* --- reading, and saying what is wrong ------------------------------- */

typedef struct {
  lua_State* L;
  const char* file;
  int n_errors;
} reader_t;

static void report(reader_t* r, const char* where, const char* fmt, ...) {
  va_list ap;
  fprintf(stderr, "%s: ", r->file);
  if (where && *where)
    fprintf(stderr, "%s: ", where);
  va_start(ap, fmt);
  vfprintf(stderr, fmt, ap);
  va_end(ap);
  fputc('\n', stderr);
  r->n_errors++;
}

/* "path.key", for messages; "key" alone at the top level, whose path is
 * empty. */
static const char* at(char* buf, size_t n, const char* path, const char* key) {
  snprintf(buf, n, "%s%s%s", path, *path ? "." : "", key);
  return buf;
}

static void list_names(char* buf, size_t n, const char* const* names) {
  buf[0] = '\0';
  for (int i = 0; names[i]; i++) {
    if (i > 0)
      strncat(buf, ", ", n - strlen(buf) - 1);
    strncat(buf, names[i], n - strlen(buf) - 1);
  }
}

/* Push t[key], raw, and return its type. */
static int field(lua_State* L, int t, const char* key) {
  lua_pushstring(L, key);
  return lua_rawget(L, t);
}

/* Every key of the table at t has to be one of `keys`. One of `other`, if
 * given, is a key of the other mode, `other_mode`, and said to be. */
static void check_keys_in(reader_t* r, int t, const char* path,
  const char* const* keys, const char* const* other, const char* other_mode) {

  lua_State* L = r->L;
  char w[160], names[256];

  lua_pushnil(L);
  while (lua_next(L, t)) {
    if (lua_type(L, -2) != LUA_TSTRING) {
      report(r, path,
        "holds name = value settings, not a list; found an entry with a %s "
        "key",
        luaL_typename(L, -2));
    } else {
      const char* key = lua_tostring(L, -2);
      if (list_index(key, keys) < 0 && other && list_index(key, other) >= 0) {
        list_names(names, sizeof names, keys);
        report(r, at(w, sizeof w, path, key),
          "a setting of mode = \"%s\"; here %s takes %s", other_mode, path,
          names);
      } else if (list_index(key, keys) < 0) {
        const char* guess = closest(key, keys);
        if (guess) {
          report(r, at(w, sizeof w, path, key),
            "unknown key (did you mean %s?)", guess);
        } else {
          list_names(names, sizeof names, keys);
          report(r, at(w, sizeof w, path, key), "unknown key; %s takes %s",
            *path ? path : "a configuration", names);
        }
      }
    }
    lua_pop(L, 1);
  }
}

static void check_keys(
  reader_t* r, int t, const char* path, const char* const* keys) {
  check_keys_in(r, t, path, keys, NULL, NULL);
}

static void type_error(
  reader_t* r, const char* path, const char* key, const char* want, int type) {
  char w[160];
  report(r, at(w, sizeof w, path, key), "must be %s, got a %s", want,
    lua_typename(r->L, type));
}

/* Each reader below leaves the stack as it found it and returns whether the
 * setting was given (and valid); *out is only written then. */

static bool get_number(
  reader_t* r, int t, const char* path, const char* key, double* out) {

  lua_State* L = r->L;
  char w[160];
  bool given = false;

  const int type = field(L, t, key);
  if (type == LUA_TNUMBER) {
    const double v = lua_tonumber(L, -1);
    if (isfinite(v)) {
      *out = v;
      given = true;
    } else {
      report(r, at(w, sizeof w, path, key), "must be finite, got %g", v);
    }
  } else if (type != LUA_TNIL) {
    type_error(r, path, key, "a number", type);
  }
  lua_pop(L, 1);
  return given;
}

static bool get_integer(reader_t* r, int t, const char* path, const char* key,
  int64_t lo, int64_t hi, int64_t* out) {

  lua_State* L = r->L;
  char w[160];
  bool given = false;

  const int type = field(L, t, key);
  if (type == LUA_TNUMBER) {
    int is_int = 0;
    const lua_Integer v = lua_tointegerx(L, -1, &is_int);
    if (!is_int)
      report(r, at(w, sizeof w, path, key), "must be a whole number, got %g",
        lua_tonumber(L, -1));
    else if (v < lo || v > hi)
      report(r, at(w, sizeof w, path, key),
        "must be between %lld and %lld, got %lld", (long long)lo, (long long)hi,
        (long long)v);
    else {
      *out = v;
      given = true;
    }
  } else if (type != LUA_TNIL) {
    type_error(r, path, key, "a whole number", type);
  }
  lua_pop(L, 1);
  return given;
}

/* A count that may also be "auto", which reads as 0. */
static bool get_count(reader_t* r, int t, const char* path, const char* key,
  int64_t lo, int64_t hi, uint32_t* out) {

  lua_State* L = r->L;
  char w[160];

  const int type = field(L, t, key);
  if (type == LUA_TSTRING) {
    const bool is_auto = strcmp(lua_tostring(L, -1), "auto") == 0;
    if (is_auto)
      *out = 0;
    else
      report(r, at(w, sizeof w, path, key),
        "must be a whole number or \"auto\", got \"%s\"", lua_tostring(L, -1));
    lua_pop(L, 1);
    return is_auto;
  }
  lua_pop(L, 1);

  int64_t v;
  if (!get_integer(r, t, path, key, lo, hi, &v))
    return false;
  *out = (uint32_t)v;
  return true;
}

static bool get_bool(
  reader_t* r, int t, const char* path, const char* key, bool* out) {

  lua_State* L = r->L;
  bool given = false;

  const int type = field(L, t, key);
  if (type == LUA_TBOOLEAN) {
    *out = lua_toboolean(L, -1);
    given = true;
  } else if (type != LUA_TNIL) {
    type_error(r, path, key, "true or false", type);
  }
  lua_pop(L, 1);
  return given;
}

/* The string stays valid while the table holding it does, which is until
 * the state is closed; callers copy it before that. */
static bool get_string(
  reader_t* r, int t, const char* path, const char* key, const char** out) {

  lua_State* L = r->L;
  bool given = false;

  const int type = field(L, t, key);
  if (type == LUA_TSTRING) {
    *out = lua_tostring(L, -1);
    given = true;
  } else if (type != LUA_TNIL) {
    type_error(r, path, key, "a string", type);
  }
  lua_pop(L, 1);
  return given;
}

static bool get_enum(reader_t* r, int t, const char* path, const char* key,
  const char* const* names, int* out) {

  char w[160], all[256];
  const char* s;

  if (!get_string(r, t, path, key, &s))
    return false;

  const int i = list_index(s, names);
  if (i >= 0) {
    *out = i;
    return true;
  }

  list_names(all, sizeof all, names);
  const char* guess = closest(s, names);
  if (guess)
    report(r, at(w, sizeof w, path, key),
      "must be one of %s; got \"%s\" (did you mean %s?)", all, s, guess);
  else
    report(
      r, at(w, sizeof w, path, key), "must be one of %s; got \"%s\"", all, s);
  return false;
}

/* --- the sections ------------------------------------------------------ */

/* A copy of s that the configuration owns, or NULL when out of memory --
 * which the caller reports. */
static char* keep(exodus_config_t* c, const char* s) {
  char** grown =
    realloc(c->_strings, (c->_n_strings + 1) * sizeof(*c->_strings));
  if (!grown)
    return NULL;
  c->_strings = grown;
  char* copy = strdup(s);
  if (copy)
    c->_strings[c->_n_strings++] = copy;
  return copy;
}

/* check_keys, for a section whose keys depend on the mode. */
static void check_mode_keys(reader_t* r, int t, const char* path,
  const exodus_config_t* c, const char* const* box_keys,
  const char* const* survey_keys) {
  const bool survey = c->params.mode == EXODUS_MODE_SURVEY;
  check_keys_in(r, t, path, survey ? survey_keys : box_keys,
    survey ? box_keys : survey_keys, survey ? "box" : "survey");
}

/* mode: required, and read before anything else, since it decides what the
 * rest may say. */
static bool read_mode(reader_t* r, int root, exodus_config_t* c) {
  int i;
  if (get_enum(r, root, "", "mode", MODES, &i)) {
    c->params.mode = (exodus_mode_t)i;
    return true;
  }
  if (field(r->L, root, "mode") == LUA_TNIL)
    report(r, "mode",
      "missing: mode = \"box\" for a simulation, or \"survey\" for data "
      "and randoms");
  lua_pop(r->L, 1);
  return false;
}

static void set_defaults(exodus_config_t* c) {
  exodus_params_t* p = &c->params;
  memset(p, 0, sizeof *p);

  p->input.kind = EXODUS_INPUT_XFIELD;
  p->input.columns = "x y z";
  p->input.delimiter = ' ';
  p->input.binary.layout = SIF_BINARY_ROWS;
  p->input.binary.precision = SIF_BINARY_FLOAT32;
  p->input.binary.endian = SIF_BINARY_NATIVE;
  p->input.gadget.format = SIF_GADGET_FORMAT_AUTO;
  p->input.gadget.ptype = SIF_GADGET_PTYPE_1;
  p->input.gadget.length = SIF_GADGET_LENGTH_AUTO;
  p->input.gadget.fraction = 1.0;
  p->input.fits.fraction = 1.0;
  p->input.hdf5.fraction = 1.0;
  p->input.hdf5.length_scale = 1.0;
  p->randoms = p->input;
  p->survey.sky = true;

  p->finder.variant = SIF_EXODUS_EXCURSION_SET;
  p->finder.search_factor = 1.5;
  p->grid.assignment = SIF_ASSIGNMENT_CIC;
  p->output.kind = EXODUS_OUTPUT_HDF5;

  c->run.n_threads = 0;
  c->run.log_level = SIF_LOG_LEVEL_INFO;
  c->run.tune_fft = true;
}

/* Whether the positions being read are sky coordinates: a survey's, with
 * input.coordinates = "sky". */
static bool on_sky(const exodus_config_t* c) {
  return c->params.mode == EXODUS_MODE_SURVEY && c->params.survey.sky;
}

/* One input being read, and what its messages call it: a box's tracers
 * ("input"), or a survey's data ("input.data") or randoms ("input.random"). */
typedef struct {
  exodus_input_t* in;
  const char* name;
  /* Which of the configuration's path lists it owns. */
  int slot;
} source_t;

/* An ascii or binary input's column format, checked here as well as by the
 * reader, since here the message can say where: velocities are never read,
 * and the positions have to be the coordinates the run says. In the column
 * language only ra and dec have an r or a d in them. */
static void read_columns(
  reader_t* r, int t, const source_t* s, exodus_config_t* c) {

  char w[160];
  const char* columns;
  at(w, sizeof w, s->name, "columns");
  const int type = field(r->L, t, "columns");
  lua_pop(r->L, 1);
  if (type == LUA_TTABLE) {
    report(r, w,
      "%s files take a column format, such as columns = \"%s\"; a table of "
      "names is for fits and hdf5",
      INPUT_FORMATS[s->in->kind], on_sky(c) ? "ra dec z" : "x y z");
    return;
  }
  if (!get_string(r, t, s->name, "columns", &columns))
    return;

  const bool sky_names = strpbrk(columns, "rRdD") != NULL;
  if (strchr(columns, 'v') || strchr(columns, 'V'))
    report(r, w,
      "\"%s\" reads velocities, which the finder never uses; skip them with *",
      columns);
  else if (sky_names && c->params.mode == EXODUS_MODE_BOX)
    report(r, w,
      "\"%s\" reads sky coordinates (ra dec z), which only a survey does: set "
      "mode = \"survey\", or read positions x y z",
      columns);
  else if (sky_names && !on_sky(c))
    report(r, w,
      "\"%s\" reads sky coordinates (ra dec z), but input.coordinates is "
      "\"cartesian\": read x y z",
      columns);
  else if (!sky_names && on_sky(c) && strpbrk(columns, "xXyY"))
    report(r, w,
      "\"%s\" reads positions (x y z), but input.coordinates is \"sky\": read "
      "ra dec z, or set coordinates = \"cartesian\"",
      columns);
  else
    s->in->columns = keep(c, columns);
}

/* fraction and seed: the subsample every reader that has one takes. */
static void read_subsample(
  reader_t* r, int t, const source_t* s, double* fraction, uint64_t* seed) {
  char w[160];
  double x;
  int64_t v;
  if (get_number(r, t, s->name, "fraction", &x)) {
    if (x > 0.0 && x <= 1.0)
      *fraction = x;
    else
      report(r, at(w, sizeof w, s->name, "fraction"),
        "must be in (0, 1], got %g", x);
  }
  if (get_integer(r, t, s->name, "seed", 0, INT64_MAX, &v))
    *seed = (uint64_t)v;
}

static void read_ascii(
  reader_t* r, int t, const source_t* s, exodus_config_t* c) {
  char w[160];
  const char* delim;
  int64_t v;

  read_columns(r, t, s, c);
  if (get_string(r, t, s->name, "delimiter", &delim)) {
    if (strlen(delim) != 1)
      report(r, at(w, sizeof w, s->name, "delimiter"),
        "must be one character, such as \" \", \",\" or \"\\t\"; got \"%s\"",
        delim);
    else
      s->in->delimiter = delim[0];
  }
  if (get_integer(r, t, s->name, "skip_header", 0, UINT32_MAX, &v))
    s->in->skip_header = (uint32_t)v;
}

static void read_binary(
  reader_t* r, int t, const source_t* s, exodus_config_t* c) {
  char w[160];
  int i;
  int64_t v;

  read_columns(r, t, s, c);
  if (get_enum(r, t, s->name, "precision", PRECISIONS, &i))
    s->in->binary.precision = SIF_BINARY_FLOAT32 + i;
  else if (field(r->L, t, "precision") == LUA_TNIL)
    report(r, at(w, sizeof w, s->name, "precision"),
      "missing: \"float32\" or \"float64\", which a binary file does not say");
  lua_settop(r->L, t);

  if (get_enum(r, t, s->name, "layout", LAYOUTS, &i))
    s->in->binary.layout = SIF_BINARY_ROWS + i;
  if (get_enum(r, t, s->name, "endian", ENDIANS, &i))
    s->in->binary.endian = SIF_BINARY_NATIVE + i;
  if (get_integer(r, t, s->name, "header_bytes", 0, INT64_MAX, &v))
    s->in->binary.header_bytes = (uint64_t)v;
}

static void read_gadget(reader_t* r, int t, const source_t* s) {
  lua_State* L = r->L;
  char w[160];
  int i;
  int64_t v;
  bool b;

  /* SnapFormat, as GADGET's own parameter file spells it: 1, 2 or 3 (HDF5),
   * or "auto" to read it from the file. */
  const int type = field(L, t, "snapformat");
  if (type == LUA_TSTRING && strcmp(lua_tostring(L, -1), "auto") == 0) {
    s->in->gadget.format = SIF_GADGET_FORMAT_AUTO;
  } else if (type == LUA_TSTRING && strcmp(lua_tostring(L, -1), "hdf5") == 0) {
    s->in->gadget.format = SIF_GADGET_FORMAT_HDF5;
  } else if (type == LUA_TNUMBER && lua_isinteger(L, -1) &&
             lua_tointeger(L, -1) >= 1 && lua_tointeger(L, -1) <= 3) {
    s->in->gadget.format =
      SIF_GADGET_FORMAT_1 + (int)(lua_tointeger(L, -1) - 1);
  } else if (type != LUA_TNIL) {
    report(r, at(w, sizeof w, s->name, "snapformat"),
      "must be 1, 2, 3 (HDF5) or \"auto\"");
  }
  lua_pop(L, 1);

  if (get_integer(r, t, s->name, "ptype", 0, 5, &v))
    s->in->gadget.ptype = SIF_GADGET_PTYPE_0 + (int)v;
  if (get_enum(r, t, s->name, "length", LENGTHS, &i))
    s->in->gadget.length = SIF_GADGET_LENGTH_KPC + i;
  if (get_bool(r, t, s->name, "masses", &b))
    s->in->gadget.masses = b;
  read_subsample(r, t, s, &s->in->gadget.fraction, &s->in->gadget.seed);
}

/* What a columns table names the positions by: x y z, or ra dec z on the
 * sky. */
static const char* columns_example(const exodus_config_t* c) {
  return on_sky(c) ? "columns = { ra = \"RA\", dec = \"DEC\", z = \"Z\" }"
                   : "columns = { x = \"X\", y = \"Y\", z = \"Z\" }";
}

/* A fits or hdf5 input's columns table: what fills the three positions and,
 * optionally, the weight -- a FITS column or expression, an HDF5 dataset.
 * The positions are x, y, z, or ra, dec, z for a survey on the sky. */
static void read_named_columns(
  reader_t* r, int t, const source_t* s, exodus_config_t* c) {
  char path[80], w[160];
  at(path, sizeof path, s->name, "columns");
  lua_State* L = r->L;
  sif_field_columns_t* cols = &s->in->named;
  const bool sky = on_sky(c);
  const char* const* keys = sky ? SKY_COLUMN_KEYS : FITS_COLUMN_KEYS;
  const char** slots[4];
  slots[0] = sky ? &cols->ra : &cols->x;
  slots[1] = sky ? &cols->dec : &cols->y;
  slots[2] = &cols->z;
  slots[3] = &cols->w;

  const int type = field(L, t, "columns");
  const int ct = lua_gettop(L);
  if (type == LUA_TNIL) {
    report(r, path, "missing: what to read, as %s", columns_example(c));
  } else if (type == LUA_TSTRING) {
    report(r, path,
      "%s files take a table of what fills each position, as %s; a column "
      "format string is for ascii and binary",
      INPUT_FORMATS[s->in->kind], columns_example(c));
  } else if (type != LUA_TTABLE) {
    type_error(r, s->name, "columns", "a table", type);
  } else {
    /* Names that mean something, but not here, get a message of their own
     * rather than "unknown key" -- and positions named for the other
     * coordinates are not also reported missing. */
    bool misnamed = false;
    lua_pushnil(L);
    while (lua_next(L, ct)) {
      const char* key =
        lua_type(L, -2) == LUA_TSTRING ? lua_tostring(L, -2) : NULL;
      const bool velocity =
        key && (strcmp(key, "vx") == 0 || strcmp(key, "vy") == 0 ||
                 strcmp(key, "vz") == 0);
      const bool radec =
        key && (strcmp(key, "ra") == 0 || strcmp(key, "dec") == 0);
      const bool xy = key && (strcmp(key, "x") == 0 || strcmp(key, "y") == 0);
      misnamed = misnamed || (radec && !sky) || (xy && sky);
      if (velocity)
        report(r, at(w, sizeof w, path, key),
          "velocities are not read: the finder never uses them");
      else if (radec && c->params.mode == EXODUS_MODE_BOX)
        report(r, at(w, sizeof w, path, key),
          "sky coordinates are read by a survey only: set mode = \"survey\", "
          "or name x, y and z");
      else if (radec && !sky)
        report(r, at(w, sizeof w, path, key),
          "input.coordinates is \"cartesian\": name x, y and z");
      else if (xy && sky)
        report(r, at(w, sizeof w, path, key),
          "input.coordinates is \"sky\": name ra, dec and z, or set "
          "coordinates = \"cartesian\"");
      lua_pop(L, 1);
    }
    lua_settop(L, ct);
    check_keys(r, ct, path, COLUMN_NAMES);

    for (int i = 0; keys[i]; i++) {
      const char* v;
      if (get_string(r, ct, path, keys[i], &v)) {
        if (!*v)
          report(r, at(w, sizeof w, path, keys[i]), "is empty");
        else if (!(*slots[i] = keep(c, v)))
          report(r, at(w, sizeof w, path, keys[i]), "out of memory");
      } else if (i < 3 && !misnamed && field(L, ct, keys[i]) == LUA_TNIL) {
        report(r, at(w, sizeof w, path, keys[i]),
          "missing: all three positions are required");
      }
      lua_settop(L, ct);
    }
  }
  lua_settop(L, ct - 1);
}

static void read_fits(
  reader_t* r, int t, const source_t* s, exodus_config_t* c) {
  lua_State* L = r->L;
  char w[160];
  const char* v;

  read_named_columns(r, t, s, c);
  if (get_string(r, t, s->name, "where", &v) && *v)
    s->in->fits.where = keep(c, v);

  /* The table: its EXTNAME, or its extension number, 1 for the first. */
  const int type = field(L, t, "hdu");
  if (type == LUA_TSTRING && *lua_tostring(L, -1)) {
    s->in->fits.hdu = keep(c, lua_tostring(L, -1));
  } else if (type == LUA_TNUMBER && lua_isinteger(L, -1) &&
             lua_tointeger(L, -1) >= 0) {
    char num[32];
    snprintf(num, sizeof num, "%lld", (long long)lua_tointeger(L, -1));
    s->in->fits.hdu = keep(c, num);
  } else if (type != LUA_TNIL) {
    report(r, at(w, sizeof w, s->name, "hdu"),
      "must be the table's EXTNAME or its extension number (1 for the "
      "first)");
  }
  lua_settop(L, t);
  read_subsample(r, t, s, &s->in->fits.fraction, &s->in->fits.seed);
}

/* An hdf5 input: datasets of any HDF5 file. */
static void read_hdf5_input(
  reader_t* r, int t, const source_t* s, exodus_config_t* c) {
  char w[160];
  double x;

  read_named_columns(r, t, s, c);
  if (get_number(r, t, s->name, "length_scale", &x)) {
    if (x > 0.0)
      s->in->hdf5.length_scale = x;
    else
      report(r, at(w, sizeof w, s->name, "length_scale"),
        "must be positive, got %g", x);
  }
  read_subsample(r, t, s, &s->in->hdf5.fraction, &s->in->hdf5.seed);
}

/* path as a list of files, which only FITS and HDF5 inputs read. Returns the
 * first, or NULL after reporting what is wrong. */
static const char* read_path_list(
  reader_t* r, int t, const source_t* s, exodus_config_t* c) {
  lua_State* L = r->L;
  field(L, t, "path");
  const int lt = lua_gettop(L);
  const char* first = NULL;
  char where[64], w[160];
  at(where, sizeof where, s->name, "path");

  const lua_Integer n = (lua_Integer)lua_rawlen(L, lt);
  const char** paths = NULL;
  if (n == 0 || n > UINT32_MAX) {
    report(r, where, "an empty list: name the files to read");
  } else if (!(paths = calloc((size_t)n, sizeof(char*)))) {
    report(r, where, "out of memory");
  } else {
    c->_paths[s->slot] = paths;
    bool ok = true;
    for (lua_Integer i = 1; i <= n; i++) {
      const int et = lua_rawgeti(L, lt, i);
      snprintf(w, sizeof w, "%s[%lld]", where, (long long)i);
      if (et != LUA_TSTRING || !*lua_tostring(L, -1)) {
        report(r, w, "must be a file name");
        ok = false;
      } else if (!(paths[i - 1] = keep(c, lua_tostring(L, -1)))) {
        report(r, w, "out of memory");
        ok = false;
      }
      lua_pop(L, 1);
    }
    if (ok) {
      s->in->paths = paths;
      s->in->n_paths = (uint32_t)n;
      first = paths[0];
    }
  }
  lua_settop(L, t);
  return first;
}

static bool is_fits_name(const char* path) {
  return ends_with(path, ".fits") || ends_with(path, ".fit") ||
         ends_with(path, ".fits.gz") || ends_with(path, ".fit.gz");
}

/*
 * The keys of an input's table: path and format, `extra` (the box's
 * box_length), and the settings of its format -- or, when the format could
 * not be told, of any format, since what is wrong then is the format. A
 * setting of another format is said to be one.
 */
static void check_source_keys(
  reader_t* r, int t, const source_t* s, int format, const char* const* extra) {

  lua_State* L = r->L;
  char w[160];
  lua_pushnil(L);
  while (lua_next(L, t)) {
    const char* key =
      lua_type(L, -2) == LUA_TSTRING ? lua_tostring(L, -2) : NULL;
    if (!key) {
      report(r, s->name,
        "holds name = value settings, not a list; found an entry with a %s "
        "key",
        luaL_typename(L, -2));
    } else if (list_index(key, SOURCE_KEYS) < 0 &&
               !(extra && list_index(key, extra) >= 0) &&
               !(format >= 0 && list_index(key, FORMAT_KEYS[format]) >= 0)) {
      int owner = -1;
      for (int k = 0; k < 6 && owner < 0; k++)
        if (list_index(key, FORMAT_KEYS[k]) >= 0)
          owner = k;
      if (owner >= 0 && format >= 0)
        report(r, at(w, sizeof w, s->name, key),
          "a setting of %s files, and this is %s", INPUT_FORMATS[owner],
          INPUT_FORMATS[format]);
      else if (owner < 0 && s->slot == 0 &&
               list_index(key, SURVEY_INPUT_KEYS) >= 0 &&
               strcmp(s->name, "input") == 0)
        report(
          r, at(w, sizeof w, s->name, key), "a setting of mode = \"survey\"");
      else if (owner < 0) {
        const char* guess = closest(key, INPUT_KEYS);
        if (guess)
          report(r, at(w, sizeof w, s->name, key),
            "unknown key (did you mean %s?)", guess);
        else
          report(r, at(w, sizeof w, s->name, key), "unknown key");
      }
    }
    lua_pop(L, 1);
  }
}

/*
 * One input, whose value is at index v: a file name, or a table of path,
 * format and the format's settings, and `extra` -- which the caller reads.
 * Returns the format, or -1 if it could not be told.
 */
static int read_source(reader_t* r, int v, const source_t* s,
  exodus_config_t* c, const char* const* extra) {

  lua_State* L = r->L;
  exodus_input_t* in = s->in;
  const char* path = NULL;
  int format = -1;
  int t = 0;
  char all[128], w[160];

  bool path_list = false;
  bool format_given = false;
  if (lua_type(L, v) == LUA_TSTRING) {
    path = lua_tostring(L, v);
  } else {
    t = v;
    const int path_type = field(L, t, "path");
    lua_settop(L, t);
    if (path_type == LUA_TTABLE) {
      path_list = true;
      path = read_path_list(r, t, s, c);
    } else if (!get_string(r, t, s->name, "path", &path) &&
               path_type == LUA_TNIL) {
      report(r, at(w, sizeof w, s->name, "path"), "missing: the file to read");
    }
    lua_settop(L, t);
    get_enum(r, t, s->name, "format", INPUT_FORMATS, &format);
    format_given = field(L, t, "format") != LUA_TNIL;
    lua_settop(L, t);
  }

  if (path && !path_list)
    in->path = keep(c, path);
  else if (path)
    in->path = path; /* kept already, as the list's first */

  /* Only sif's own files, and FITS files, say what they are by their
   * name: a .dat or a .bin could be anything. */
  if (format < 0 && path && !format_given) {
    if (ends_with(path, ".xfield")) {
      format = EXODUS_INPUT_XFIELD;
    } else if (is_fits_name(path)) {
      format = EXODUS_INPUT_FITS;
    } else {
      list_names(all, sizeof all, INPUT_FORMATS);
      report(r, at(w, sizeof w, s->name, "format"),
        "missing: the format of \"%s\" cannot be told from its name (%s)", path,
        all);
    }
  }
  if (format >= 0)
    in->kind = (exodus_input_kind_t)format;

  /* A file of positions cannot hold sky coordinates. */
  if (format >= 0 && on_sky(c) &&
      (in->kind == EXODUS_INPUT_XFIELD || in->kind == EXODUS_INPUT_GADGET))
    report(r, at(w, sizeof w, s->name, "format"),
      "%s files hold positions, and input.coordinates is \"sky\": set "
      "coordinates = \"cartesian\"",
      INPUT_FORMATS[in->kind]);

  const bool named = format >= 0 && (in->kind == EXODUS_INPUT_FITS ||
                                      in->kind == EXODUS_INPUT_HDF5);
  if (path_list && format >= 0 && !named)
    report(r, at(w, sizeof w, s->name, "path"),
      "a list of files, which only the fits and hdf5 formats read; %s reads "
      "one",
      INPUT_FORMATS[in->kind]);

  /* A single FITS or HDF5 file is a list of one. */
  if (named && !path_list && in->path) {
    c->_paths[s->slot] = malloc(sizeof(char*));
    if (c->_paths[s->slot]) {
      c->_paths[s->slot][0] = in->path;
      in->paths = c->_paths[s->slot];
      in->n_paths = 1;
    } else {
      report(r, at(w, sizeof w, s->name, "path"), "out of memory");
    }
  }

  /* On the sky, the text and binary columns default to ra dec z. */
  if (on_sky(c))
    in->columns = "ra dec z";

  if (t)
    check_source_keys(r, t, s, format, extra);
  if (format < 0)
    return format;

  if (!t) {
    /* A bare file name: fine for the formats that need nothing else. */
    if (in->kind == EXODUS_INPUT_BINARY)
      report(r, at(w, sizeof w, s->name, "precision"),
        "missing: a binary file needs at least its precision, as { path = "
        "..., format = \"binary\", precision = \"float32\" }");
    else if (named)
      report(r, at(w, sizeof w, s->name, "columns"),
        "missing: what to read, as { path = ..., %s }", columns_example(c));
    return format;
  }

  switch (in->kind) {
  case EXODUS_INPUT_ASCII:
    read_ascii(r, t, s, c);
    break;
  case EXODUS_INPUT_BINARY:
    read_binary(r, t, s, c);
    break;
  case EXODUS_INPUT_GADGET:
    read_gadget(r, t, s);
    break;
  case EXODUS_INPUT_FITS:
    read_fits(r, t, s, c);
    break;
  case EXODUS_INPUT_HDF5:
    read_hdf5_input(r, t, s, c);
    break;
  case EXODUS_INPUT_XFIELD:
    break;
  }
  lua_settop(L, t);
  return format;
}

/* input.cosmology: the background that takes the survey off the sky, and
 * its voids back. A flat model unless omega_de is given. */
static void read_cosmology(reader_t* r, int t, exodus_config_t* c) {
  const char* path = "input.cosmology";
  lua_State* L = r->L;
  sif_cosmology_t* k = &c->params.survey.cosmology;
  char w[160];
  double x;

  const int type = field(L, t, "cosmology");
  const int ct = lua_gettop(L);
  if (type == LUA_TNIL) {
    if (on_sky(c))
      report(r, path,
        "missing: the background that turns redshifts into distances, as "
        "cosmology = { omega_m = 0.31 }");
  } else if (type != LUA_TTABLE) {
    type_error(r, "input", "cosmology", "a table", type);
  } else if (!on_sky(c)) {
    report(r, path,
      "not used: input.coordinates is \"cartesian\", so nothing is taken "
      "off the sky or put back on it");
  } else {
    check_keys(r, ct, path, COSMOLOGY_KEYS);
    k->omega_m = 0.0;
    k->omega_r = 0.0;
    k->w0 = -1.0;
    k->wa = 0.0;
    bool flat = true;

    if (get_number(r, ct, path, "omega_m", &x)) {
      if (x > 0.0)
        k->omega_m = x;
      else
        report(
          r, at(w, sizeof w, path, "omega_m"), "must be positive, got %g", x);
    } else if (field(L, ct, "omega_m") == LUA_TNIL) {
      report(r, at(w, sizeof w, path, "omega_m"),
        "missing: the matter density today, e.g. 0.31");
    }
    lua_settop(L, ct);
    if (get_number(r, ct, path, "omega_r", &x)) {
      if (x >= 0.0)
        k->omega_r = x;
      else
        report(
          r, at(w, sizeof w, path, "omega_r"), "must be at least 0, got %g", x);
    }
    if (get_number(r, ct, path, "omega_de", &x)) {
      if (x >= 0.0) {
        k->omega_de = x;
        flat = false;
      } else {
        report(r, at(w, sizeof w, path, "omega_de"),
          "must be at least 0, got %g", x);
      }
    }
    if (get_number(r, ct, path, "w0", &x))
      k->w0 = x;
    if (get_number(r, ct, path, "wa", &x))
      k->wa = x;
    if (flat)
      k->omega_de = 1.0 - k->omega_m - k->omega_r;
    c->params.survey.has_cosmology = true;
  }
  lua_settop(L, ct - 1);
}

/* input.observer: three numbers, for a Cartesian survey whose observer is
 * not at the origin. On the sky the conversion puts it there. */
static void read_observer(reader_t* r, int t, exodus_config_t* c) {
  const char* path = "input.observer";
  lua_State* L = r->L;

  const int type = field(L, t, "observer");
  const int ot = lua_gettop(L);
  if (type == LUA_TNIL) {
    /* the origin */
  } else if (on_sky(c)) {
    report(r, path,
      "not used: sky coordinates put the observer at the origin; it is for "
      "coordinates = \"cartesian\"");
  } else if (type != LUA_TTABLE || lua_rawlen(L, ot) != 3) {
    report(r, path, "must be three numbers, as observer = { x, y, z }");
  } else {
    for (int k = 0; k < 3; k++) {
      const int et = lua_rawgeti(L, ot, k + 1);
      const double v = et == LUA_TNUMBER ? lua_tonumber(L, -1) : NAN;
      if (et != LUA_TNUMBER || !isfinite(v))
        report(r, path, "must be three finite numbers; entry %d is not", k + 1);
      else
        c->params.survey.observer[k] = v;
      lua_pop(L, 1);
    }
  }
  lua_settop(L, ot - 1);
}

/* A survey's input: the data and the randoms, each read like a box's input,
 * and what they share -- the coordinates and the cosmology. */
static void read_survey_input(reader_t* r, int t, exodus_config_t* c) {
  lua_State* L = r->L;
  exodus_params_t* p = &c->params;
  const source_t sets[2] = {
    {&p->input, "input.data", 0}, {&p->randoms, "input.random", 1}};
  const char* const what[2] = {"the data", "the random catalogue"};
  char w[160];
  int i;

  /* The keys of a box's input, written straight into a survey's, get told
   * where they go. */
  lua_pushnil(L);
  while (lua_next(L, t)) {
    const char* key =
      lua_type(L, -2) == LUA_TSTRING ? lua_tostring(L, -2) : NULL;
    if (!key) {
      report(r, "input",
        "holds name = value settings, not a list; found an entry with a %s "
        "key",
        luaL_typename(L, -2));
    } else if (list_index(key, SURVEY_INPUT_KEYS) >= 0) {
      /* read below */
    } else if (strcmp(key, "box_length") == 0) {
      report(r, "input.box_length",
        "a setting of mode = \"box\": a survey's box is chosen around its "
        "footprint");
    } else if (list_index(key, INPUT_KEYS) >= 0) {
      report(r, at(w, sizeof w, "input", key),
        "a survey reads two inputs, each with its own %s: input = { data = { "
        "%s = ... }, random = { %s = ... } }",
        key, key, key);
    } else {
      const char* guess = closest(key, SURVEY_INPUT_KEYS);
      if (guess)
        report(r, at(w, sizeof w, "input", key),
          "unknown key (did you mean %s?)", guess);
      else
        report(r, at(w, sizeof w, "input", key),
          "unknown key; a survey's input takes data, random, coordinates, "
          "cosmology, observer and footprint_volume");
    }
    lua_pop(L, 1);
  }

  /* The coordinates first: they decide what the columns may name. */
  if (get_enum(r, t, "input", "coordinates", COORDINATES, &i))
    p->survey.sky = i == 0;
  read_cosmology(r, t, c);
  read_observer(r, t, c);

  double volume;
  if (get_number(r, t, "input", "footprint_volume", &volume)) {
    if (volume > 0.0)
      p->survey.footprint_volume = volume;
    else
      report(r, "input.footprint_volume", "must be positive, got %g", volume);
  }

  for (int k = 0; k < 2; k++) {
    const int type = field(L, t, k == 0 ? "data" : "random");
    const int v = lua_gettop(L);
    if (type == LUA_TNIL)
      report(r, sets[k].name, "missing: %s, as { path = ..., format = ... }",
        what[k]);
    else if (type == LUA_TTABLE || type == LUA_TSTRING)
      read_source(r, v, &sets[k], c, NULL);
    else
      report(r, sets[k].name, "must be a file name or a table, got a %s",
        lua_typename(L, type));
    lua_settop(L, t);
  }
}

static void read_input(reader_t* r, int root, exodus_config_t* c) {
  lua_State* L = r->L;
  exodus_params_t* p = &c->params;
  const bool survey = p->mode == EXODUS_MODE_SURVEY;
  const int base = lua_gettop(L);
  const source_t box_input = {&p->input, "input", 0};
  int format = -1;

  const int type = field(L, root, "input");
  const int t = lua_gettop(L);
  if (type == LUA_TNIL) {
    report(r, "input",
      survey ? "missing: the data and the randoms, as input = { data = { path "
               "= ... }, random = { path = ... } }"
             : "missing: the tracers, as input = \"file.xfield\" or input = { "
               "path = ..., format = ... }");
  } else if (type == LUA_TSTRING && survey) {
    report(r, "input",
      "a survey reads data and randoms: input = { data = { path = ... }, "
      "random = { path = ... } }");
  } else if (type != LUA_TTABLE && type != LUA_TSTRING) {
    report(r, "input", "must be a file name or a table, got a %s",
      lua_typename(L, type));
  } else if (survey) {
    read_survey_input(r, t, c);
  } else {
    format = read_source(r, t, &box_input, c, BOX_INPUT_KEYS);
    double box;
    if (type == LUA_TTABLE && get_number(r, t, "input", "box_length", &box)) {
      if (box > 0.0)
        p->input.box_length = box;
      else
        report(r, "input.box_length", "must be positive, got %g", box);
    }
  }

  if (!survey && format >= 0 &&
      (p->input.kind == EXODUS_INPUT_ASCII ||
        p->input.kind == EXODUS_INPUT_BINARY ||
        p->input.kind == EXODUS_INPUT_FITS ||
        p->input.kind == EXODUS_INPUT_HDF5) &&
      !(p->input.box_length > 0.0))
    report(r, "input.box_length",
      "missing: %s files do not record their box, so the configuration "
      "has to",
      INPUT_FORMATS[p->input.kind]);

  lua_settop(L, base);
}

/* grid: its cells, and how the tracers are deposited onto it. */
static void read_grid(reader_t* r, int root, exodus_config_t* c) {
  lua_State* L = r->L;
  const int type = field(L, root, "grid");
  const int t = lua_gettop(L);
  if (type == LUA_TTABLE) {
    check_keys(r, t, "grid", GRID_KEYS);
    get_count(r, t, "grid", "n_cells", 8, 1 << 16, &c->params.grid.n_cells);
    int i;
    if (get_enum(r, t, "grid", "assignment", ASSIGNMENTS, &i))
      c->params.grid.assignment = (sif_assignment_t)(SIF_ASSIGNMENT_NGP + i);
    bool b;
    if (get_bool(r, t, "grid", "interlace", &b))
      c->params.grid.interlace = b;
  } else if (type != LUA_TNIL) {
    report(r, "grid", "must be a table, got a %s", lua_typename(L, type));
  }
  lua_settop(L, t - 1);
}

/* mesh: one in a box, and in a survey one for the data and one for the
 * randoms, each sized for its own density. */
static void read_mesh(reader_t* r, int root, exodus_config_t* c) {
  lua_State* L = r->L;
  const int type = field(L, root, "mesh");
  const int t = lua_gettop(L);
  if (type == LUA_TTABLE) {
    check_mode_keys(r, t, "mesh", c, MESH_KEYS, SURVEY_MESH_KEYS);
    if (c->params.mode == EXODUS_MODE_SURVEY) {
      get_count(
        r, t, "mesh", "n_cells_data", 1, 1 << 16, &c->params.mesh.n_cells);
      get_count(r, t, "mesh", "n_cells_random", 1, 1 << 16,
        &c->params.mesh.n_cells_random);
    } else {
      get_count(r, t, "mesh", "n_cells", 1, 1 << 16, &c->params.mesh.n_cells);
    }
  } else if (type != LUA_TNIL) {
    report(r, "mesh", "must be a table, got a %s", lua_typename(L, type));
  }
  lua_settop(L, t - 1);
}

/* finder.radii: a number, or a list of them. */
static void read_radii(reader_t* r, int t, exodus_config_t* c) {
  lua_State* L = r->L;
  const int type = field(L, t, "radii");
  const int v = lua_gettop(L);
  lua_Integer n = 0;

  if (type == LUA_TNIL) {
    report(r, "finder.radii",
      "missing: the radius ladder, e.g. radii = ladder(10, 40, 0.05)");
  } else if (type == LUA_TNUMBER) {
    n = 1;
  } else if (type == LUA_TTABLE) {
    n = (lua_Integer)lua_rawlen(L, v);
    if (n == 0)
      report(r, "finder.radii", "is empty");
    else if (n > MAX_RADII)
      report(r, "finder.radii", "has %lld radii, more than %d", (long long)n,
        MAX_RADII);
  } else {
    report(r, "finder.radii", "must be a number or a list of numbers, got a %s",
      lua_typename(L, type));
  }

  if (n > 0 && n <= MAX_RADII) {
    c->_radii = malloc((size_t)n * sizeof(sif_real));
    if (!c->_radii) {
      report(r, "finder.radii", "out of memory");
      n = 0;
    }
  }

  int bad = 0;
  for (lua_Integer i = 0; c->_radii && i < n; i++) {
    if (type == LUA_TTABLE)
      lua_rawgeti(L, v, i + 1);
    else
      lua_pushvalue(L, v);
    const double x = lua_tonumber(L, -1);
    if (lua_type(L, -1) != LUA_TNUMBER || !isfinite(x) || !(x > 0.0)) {
      if (bad++ == 0)
        report(r, "finder.radii",
          "entry %lld is %s; every radius must be a positive number",
          (long long)(i + 1), luaL_tolstring(L, -1, NULL));
    } else {
      c->_radii[i] = (sif_real)x;
    }
    lua_settop(L, v);
  }

  if (c->_radii && bad == 0) {
    c->params.finder.radii = c->_radii;
    c->params.finder.n_radii = (uint32_t)n;
  }
  lua_settop(L, v - 1);
}

static void read_finder(reader_t* r, int root, exodus_config_t* c) {
  lua_State* L = r->L;
  exodus_params_t* p = &c->params;
  double x;

  const int type = field(L, root, "finder");
  const int t = lua_gettop(L);
  if (type != LUA_TTABLE) {
    if (type == LUA_TNIL)
      report(r, "finder",
        "missing: at least the radii and the threshold, as finder = { radii "
        "= ladder(10, 40, 0.05), threshold = -0.7 }");
    else
      report(r, "finder", "must be a table, got a %s", lua_typename(L, type));
    lua_settop(L, t - 1);
    return;
  }

  check_keys(r, t, "finder", FINDER_KEYS);
  read_radii(r, t, c);

  /* Still a known key, so that a configuration written for an older
   * sif-exodus is told what changed rather than that the key is unknown. */
  if (field(r->L, t, "radii_units") != LUA_TNIL)
    report(r, "finder.radii_units",
      "removed: radii are in the positions' own units (Mpc/h for a survey); "
      "drop the key, and give a ladder of mean separations multiplied by the "
      "mean separation --check reports");
  lua_pop(r->L, 1);

  if (get_number(r, t, "finder", "threshold", &x)) {
    if (x > -1.0 && x < 0.0)
      p->finder.threshold = x;
    else
      report(r, "finder.threshold",
        "must be a density contrast between -1 and 0, got %g", x);
  } else if (field(L, t, "threshold") == LUA_TNIL) {
    report(r, "finder.threshold",
      "missing: the density contrast a void is grown to, e.g. -0.7");
  }
  lua_settop(L, t);

  /* Keys that moved into exodus_params, still known so that an older
   * configuration is told where they went. */
  static const char* const moved[] = {"overlap_fraction", "search_factor"};
  for (size_t k = 0; k < sizeof moved / sizeof moved[0]; k++) {
    char w[160];
    if (field(L, t, moved[k]) != LUA_TNIL)
      report(r, at(w, sizeof w, "finder", moved[k]),
        "moved: set finder.variant, or finder.exodus_params.%s", moved[k]);
    lua_pop(L, 1);
  }

  /* The variant, or the default one, sets everything; exodus_params then
   * overrides what it names. One of the two has to be there. */
  int variant = p->finder.variant;
  if (get_enum(r, t, "finder", "variant", VARIANTS, &variant))
    p->finder.variant = variant;
  const bool variant_given = field(L, t, "variant") != LUA_TNIL;
  lua_pop(L, 1);

  sif_real overlap;
  sif_option options;
  if (sif_finder_exodus_preset(
        (sif_exodus_variant_t)variant, &overlap, &options) == SIF_OK) {
    p->finder.overlap_fraction = (double)overlap;
    p->finder.seeds = (options & SIF_FINDER_SEEDS_MINIMA) ? EXODUS_SEEDS_MINIMA
                                                          : EXODUS_SEEDS_CELLS;
    p->finder.refine_centres = refine_of(options);
    p->finder.extend_reach = (options & SIF_FINDER_EXTEND_REACH) != 0;
    p->finder.overlap_rule = overlap_rule_of(options);
    p->finder.overlap_radius = (options & SIF_FINDER_LAGRANGIAN_OVERLAP)
                                 ? EXODUS_OVERLAP_LAGRANGIAN
                                 : EXODUS_OVERLAP_EULERIAN;
    p->finder.ordering = ordering_of(options);
  }

  const int ptype = field(L, t, "exodus_params");
  const int e = lua_gettop(L);
  if (ptype == LUA_TNIL && !variant_given) {
    report(r, "finder.variant",
      "missing: \"excursion-set\" or \"lagrangian-excursion-set\", or the "
      "settings themselves in finder.exodus_params");
  } else if (ptype != LUA_TNIL && ptype != LUA_TTABLE) {
    report(r, "finder.exodus_params", "must be a table, got a %s",
      lua_typename(L, ptype));
  } else if (ptype == LUA_TTABLE) {
    const char* path = "finder.exodus_params";
    check_keys(r, e, path, EXODUS_PARAMS_KEYS);
    const exodus_params_t before = *p;
    if (get_number(r, e, path, "overlap_fraction", &x)) {
      if (x >= 0.0 && x <= 1.0)
        p->finder.overlap_fraction = x;
      else
        report(r, "finder.exodus_params.overlap_fraction",
          "must be in [0, 1], got %g", x);
    }
    if (get_number(r, e, path, "search_factor", &x)) {
      if (x == 1.25 || x == 1.5 || x == 1.75 || x == 2.0)
        p->finder.search_factor = x;
      else
        report(r, "finder.exodus_params.search_factor",
          "must be 1.25, 1.5, 1.75 or 2, got %g", x);
    }
    int which;
    if (field(L, e, "overlap_type") != LUA_TNIL)
      report(r, "finder.exodus_params.overlap_type",
        "renamed: finder.exodus_params.overlap_radius");
    lua_pop(L, 1);
    if (get_enum(r, e, path, "overlap_radius", OVERLAP_RADII, &which))
      p->finder.overlap_radius = (exodus_overlap_t)which;
    if (get_enum(r, e, path, "ordering", ORDERINGS, &which))
      p->finder.ordering = (exodus_ordering_t)which;
    if (get_enum(r, e, path, "seeds", SEEDS, &which))
      p->finder.seeds = (exodus_seeds_t)which;
    if (get_enum(r, e, path, "refine_centres", REFINE_MODES, &which))
      p->finder.refine_centres = (exodus_refine_t)which;
    if (get_number(r, e, path, "smoothing", &x)) {
      if (x > 0.0 && x <= 1.0)
        p->finder.smoothing = x;
      else
        report(r, "finder.exodus_params.smoothing",
          "must be in (0, 1], got %g", x);
    }
    bool flag;
    if (get_bool(r, e, path, "extend_reach", &flag))
      p->finder.extend_reach = flag;
    if (field(L, e, "displace") != LUA_TNIL)
      report(r, "finder.exodus_params.displace",
        "renamed: finder.exodus_params.overlap_rule = \"displace\"");
    lua_pop(L, 1);
    if (get_enum(r, e, path, "overlap_rule", OVERLAP_RULES, &which))
      p->finder.overlap_rule = (exodus_rule_t)which;
    int kind;
    if (get_enum(r, e, path, "deconvolution", DECONVOLUTIONS, &kind))
      p->finder.deconvolution = (exodus_deconvolution_t)kind;
    p->finder.customised =
      before.finder.overlap_fraction != p->finder.overlap_fraction ||
      before.finder.overlap_radius != p->finder.overlap_radius ||
      before.finder.ordering != p->finder.ordering ||
      before.finder.search_factor != p->finder.search_factor ||
      before.finder.seeds != p->finder.seeds ||
      before.finder.refine_centres != p->finder.refine_centres ||
      before.finder.smoothing != p->finder.smoothing ||
      before.finder.extend_reach != p->finder.extend_reach ||
      before.finder.overlap_rule != p->finder.overlap_rule ||
      before.finder.deconvolution != p->finder.deconvolution;
  }
  lua_settop(L, e - 1);

  if (p->mode == EXODUS_MODE_SURVEY && p->finder.seeds != EXODUS_SEEDS_CELLS)
    report(r, "finder.exodus_params.seeds",
      "is for a periodic box, for now (expected \"cells\" in a survey)");
  else if (p->mode == EXODUS_MODE_SURVEY &&
           p->finder.refine_centres != EXODUS_REFINE_NONE)
    report(r, "finder.exodus_params.refine_centres",
      "is for a periodic box, for now (expected \"none\" in a survey)");
  else if (p->finder.refine_centres == EXODUS_REFINE_GAUSSIAN_GRID &&
           p->finder.smoothing == 0.0)
    report(r, "finder.exodus_params.smoothing",
      "missing: refine_centres = \"gaussian-grid\" needs it, in (0, 1]");
  else if (p->finder.refine_centres != EXODUS_REFINE_GAUSSIAN_GRID &&
           p->finder.smoothing != 0.0)
    report(r, "finder.exodus_params.smoothing",
      "is for refine_centres = \"gaussian-grid\" (got \"%s\")",
      REFINE_MODES[p->finder.refine_centres]);
  else if (p->mode == EXODUS_MODE_SURVEY && p->finder.extend_reach)
    report(r, "finder.exodus_params.extend_reach",
      "is for a periodic box, for now (expected false in a survey)");
  else if (p->mode == EXODUS_MODE_SURVEY &&
           p->finder.overlap_rule != EXODUS_RULE_REFUSE)
    report(r, "finder.exodus_params.overlap_rule",
      "is for a periodic box, for now (expected \"refuse\" in a survey)");
  else if (p->finder.overlap_rule == EXODUS_RULE_MAX_VOLUME &&
           p->finder.seeds != EXODUS_SEEDS_MINIMA)
    report(r, "finder.exodus_params.overlap_rule",
      "\"max-volume\" needs seeds = \"minima\" (got \"cells\")");
  else if (p->finder.overlap_rule == EXODUS_RULE_MAX_VOLUME &&
           p->finder.overlap_fraction != 0.0)
    report(r, "finder.exodus_params.overlap_rule",
      "\"max-volume\" needs overlap_fraction = 0 (got %g)",
      p->finder.overlap_fraction);
  lua_settop(L, t - 1);
}

/* The catalogue format a file name implies: .h5, .hdf5 or .he5 HDF5, .fits
 * or .fit FITS, anything else ASCII. */
static int catalogue_format_of(const char* path) {
  if (ends_with(path, ".h5") || ends_with(path, ".hdf5") ||
      ends_with(path, ".he5"))
    return EXODUS_OUTPUT_HDF5;
  if (ends_with(path, ".fits") || ends_with(path, ".fit"))
    return EXODUS_OUTPUT_FITS;
  return EXODUS_OUTPUT_ASCII;
}

/* A catalogue format this build cannot handle, said at `where`. */
static void check_catalogue_format(
  reader_t* r, const char* where, int format, const char* what) {
#if !defined(SIF_HAVE_HDF5)
  if (format == EXODUS_OUTPUT_HDF5)
    report(r, where,
      "this sif-exodus was built without HDF5: %s an ASCII catalogue, or "
      "rebuild with SIF_HDF5_SUPPORT=ON",
      what);
#endif
#if !defined(SIF_HAVE_FITS)
  if (format == EXODUS_OUTPUT_FITS)
    report(r, where,
      "this sif-exodus was built without FITS support: %s an HDF5 or an "
      "ASCII catalogue, or rebuild with SIF_FITS_SUPPORT=ON",
      what);
#endif
  (void)r, (void)where, (void)format, (void)what;
}

/* prior: a catalogue's file name, or { path, format, columns }. Optional. */
static void read_prior(reader_t* r, int root, exodus_config_t* c) {
  lua_State* L = r->L;
  exodus_params_t* p = &c->params;
  const char* path = NULL;
  const char* columns = NULL;
  int format = -1;

  const int type = field(L, root, "prior");
  const int t = lua_gettop(L);
  if (type == LUA_TSTRING) {
    path = lua_tostring(L, -1);
  } else if (type == LUA_TTABLE) {
    check_keys(r, t, "prior", PRIOR_KEYS);
    if (!get_string(r, t, "prior", "path", &path) &&
        field(L, t, "path") == LUA_TNIL)
      report(r, "prior.path", "missing: the catalogue to start from");
    lua_settop(L, t);
    get_enum(r, t, "prior", "format", OUTPUT_FORMATS, &format);
    get_string(r, t, "prior", "columns", &columns);
  } else if (type != LUA_TNIL) {
    report(r, "prior", "must be a file name or a table, got a %s",
      lua_typename(L, type));
  }

  if (path) {
    p->prior.path = keep(c, path);
    if (format < 0)
      format = catalogue_format_of(path);
    p->prior.kind = (exodus_output_kind_t)format;
    check_catalogue_format(
      r, type == LUA_TSTRING ? "prior" : "prior.path", format, "start from");
  }
  if (columns && p->prior.path) {
    if (p->prior.kind == EXODUS_OUTPUT_ASCII)
      p->prior.columns = keep(c, columns);
    else
      report(r, "prior.columns",
        "only for an ASCII catalogue; an %s one names its own columns",
        OUTPUT_FORMATS[p->prior.kind]);
  }

  lua_settop(L, t - 1);
}

static void read_output(reader_t* r, int root, exodus_config_t* c) {
  lua_State* L = r->L;
  exodus_params_t* p = &c->params;
  const char* path = NULL;
  int format = -1;

  const int type = field(L, root, "output");
  const int t = lua_gettop(L);
  if (type == LUA_TSTRING) {
    path = lua_tostring(L, -1);
  } else if (type == LUA_TTABLE) {
    check_keys(r, t, "output", OUTPUT_KEYS);
    if (!get_string(r, t, "output", "path", &path) &&
        field(L, t, "path") == LUA_TNIL)
      report(r, "output.path", "missing: the file to write");
    lua_settop(L, t);
    get_enum(r, t, "output", "format", OUTPUT_FORMATS, &format);
  } else if (type == LUA_TNIL) {
    report(r, "output",
      "missing: where the catalogue goes, as output = \"voids.h5\"");
  } else {
    report(r, "output", "must be a file name or a table, got a %s",
      lua_typename(L, type));
  }

  if (path) {
    p->output.path = keep(c, path);
    if (format < 0)
      format = catalogue_format_of(path);
  }
  if (format >= 0)
    p->output.kind = (exodus_output_kind_t)format;

#if !defined(SIF_HAVE_HDF5)
  /* The library would write text next to the path instead, which is not the
   * file asked for; better to say so now. */
  if (path && p->output.kind == EXODUS_OUTPUT_HDF5)
    report(r, type == LUA_TSTRING ? "output" : "output.format",
      "this sif-exodus was built without HDF5: write an ASCII catalogue "
      "(e.g. \"voids.txt\"), or rebuild with SIF_HDF5_SUPPORT=ON");
#endif
#if !defined(SIF_HAVE_FITS)
  if (path && p->output.kind == EXODUS_OUTPUT_FITS)
    report(r, type == LUA_TSTRING ? "output" : "output.format",
      "this sif-exodus was built without FITS support: write an HDF5 or an "
      "ASCII catalogue, or rebuild with SIF_FITS_SUPPORT=ON");
#endif

  lua_settop(L, t - 1);
}

/* Read after the output, whose path the checkpoint's default comes from. */
static void read_run(
  reader_t* r, int root, exodus_config_t* c, const config_overrides_t* o) {
  lua_State* L = r->L;
  int i;
  bool b;
  /* run.checkpoint: unset takes the default, false turns it off. */
  bool checkpoint_set = false;

  const int type = field(L, root, "run");
  const int t = lua_gettop(L);
  if (type == LUA_TTABLE) {
    check_keys(r, t, "run", RUN_KEYS);
    get_count(r, t, "run", "threads", 1, 1 << 20, &c->run.n_threads);
    if (get_enum(r, t, "run", "log_level", LOG_LEVELS, &i))
      c->run.log_level = (uint8_t)(SIF_LOG_LEVEL_TRACE + i);
    if (get_bool(r, t, "run", "tune_fft", &b))
      c->run.tune_fft = b;
    if (get_bool(r, t, "run", "save_memory", &b))
      c->params.save_memory = b;

    const int ck = field(L, t, "checkpoint");
    if (ck == LUA_TSTRING) {
      c->params.checkpoint = keep(c, lua_tostring(L, -1));
      checkpoint_set = true;
    } else if (ck == LUA_TBOOLEAN && !lua_toboolean(L, -1)) {
      checkpoint_set = true;
    } else if (ck != LUA_TNIL) {
      type_error(r, "run", "checkpoint", "a file name, or false for none", ck);
    }
    lua_pop(L, 1);

    /* run.log_file: unset or false is the terminal. */
    const int lf = field(L, t, "log_file");
    if (lf == LUA_TSTRING)
      c->run.log_file = keep(c, lua_tostring(L, -1));
    else if (!(lf == LUA_TNIL || (lf == LUA_TBOOLEAN && !lua_toboolean(L, -1))))
      type_error(r, "run", "log_file", "a file name, or false for none", lf);
    lua_pop(L, 1);
  } else if (type != LUA_TNIL) {
    report(r, "run", "must be a table, got a %s", lua_typename(L, type));
  }
  lua_settop(L, t - 1);

  if (o && o->log_file)
    c->run.log_file = keep(c, o->log_file);

  if (o && o->checkpoint) {
    c->params.checkpoint = keep(c, o->checkpoint);
    checkpoint_set = true;
  } else if (o && o->no_checkpoint) {
    c->params.checkpoint = NULL;
    checkpoint_set = true;
  }

  /* Beside the output, so that the same command resumes the same run. */
  if (!checkpoint_set && c->params.output.path) {
    const size_t n = strlen(c->params.output.path) + sizeof(".ckpt");
    char* path = malloc(n);
    if (path) {
      snprintf(path, n, "%s.ckpt", c->params.output.path);
      c->params.checkpoint = keep(c, path);
      free(path);
    }
  }
}

static int by_key(const void* a, const void* b) {
  return strcmp(((const sif_setting_t*)a)->key, ((const sif_setting_t*)b)->key);
}

/*
 * settings = { key = value }: the library's settings (settings.h), for this
 * run only -- over the environment and the settings file, and never saved.
 * Judged here by sif_setting_check(), so that a misspelt key is an error of
 * the configuration, with its path, rather than of the run.
 */
static void read_settings(reader_t* r, int root, exodus_config_t* c) {
  lua_State* L = r->L;
  const int type = field(L, root, "settings");
  const int t = lua_gettop(L);

  if (type == LUA_TTABLE) {
    lua_pushnil(L);
    while (lua_next(L, t)) {
      if (lua_type(L, -2) != LUA_TSTRING) {
        report(r, "settings", "keys are setting names, found a %s",
          luaL_typename(L, -2));
        lua_pop(L, 1);
        continue;
      }

      const char* key = lua_tostring(L, -2);
      char w[160], buf[64], why[512];
      at(w, sizeof w, "settings", key);

      const char* value = NULL;
      switch (lua_type(L, -1)) {
      case LUA_TSTRING:
        value = lua_tostring(L, -1);
        break;
      case LUA_TNUMBER:
        format_double(buf, sizeof buf, lua_tonumber(L, -1));
        value = buf;
        break;
      case LUA_TBOOLEAN:
        value = lua_toboolean(L, -1) ? "1" : "0";
        break;
      default:
        type_error(r, "settings", key, "a string, a number or a boolean",
          lua_type(L, -1));
      }

      if (value && sif_setting_check(key, value, why, sizeof why) != SIF_OK) {
        report(r, w, "%s", why);
      } else if (value) {
        sif_setting_t* grown =
          realloc(c->settings, (c->n_settings + 1) * sizeof(*c->settings));
        if (grown) {
          c->settings = grown;
          c->settings[c->n_settings].key = keep(c, key);
          c->settings[c->n_settings].value = keep(c, value);
          if (c->settings[c->n_settings].key &&
              c->settings[c->n_settings].value)
            c->n_settings++;
        }
      }
      lua_pop(L, 1);
    }
  } else if (type != LUA_TNIL) {
    report(r, "settings", "must be a table, got a %s", lua_typename(L, type));
  }
  lua_settop(L, t - 1);

  /* Lua's order is its own; the resolved configuration's is not. */
  if (c->n_settings > 1)
    qsort(c->settings, c->n_settings, sizeof(*c->settings), by_key);
}

/* A name the script left at the top level that is not a section. Its own
 * variables are its business -- `h = 0.6774` is fine -- but a setting
 * written outside its section, or a misspelt section, would otherwise be
 * silently ignored. */
static void check_top_level(
  reader_t* r, int root, int preset, const config_define_t* d, size_t n_d) {

  lua_State* L = r->L;

  lua_pushnil(L);
  while (lua_next(L, root)) {
    if (lua_type(L, -2) == LUA_TSTRING) {
      const char* k = lua_tostring(L, -2);
      bool skip = list_index(k, SECTIONS) >= 0;

      lua_pushvalue(L, -2);
      skip = skip || lua_rawget(L, preset) != LUA_TNIL;
      lua_pop(L, 1);
      for (size_t i = 0; !skip && i < n_d; i++)
        skip = strcmp(k, d[i].name) == 0;

      for (size_t s = 0;
        !skip && s < sizeof(SECTION_KEYS) / sizeof(SECTION_KEYS[0]); s++) {
        if (list_index(k, SECTION_KEYS[s].keys) >= 0) {
          report(r, k, "is a setting of %s: write %s = { %s = ... }",
            SECTION_KEYS[s].section, SECTION_KEYS[s].section, k);
          skip = true;
        }
      }

      const char* guess = skip ? NULL : closest(k, SECTIONS);
      if (guess)
        report(r, k, "is not a section (did you mean %s?)", guess);
    }
    lua_pop(L, 1);
  }
}

/* --- the sandbox ------------------------------------------------------- */

/* ladder(r_min, r_max, step): r_min, r_min (1 + step), ... up to r_max. */
static int lua_ladder(lua_State* L) {
  const double lo = luaL_checknumber(L, 1);
  const double hi = luaL_checknumber(L, 2);
  const double step = luaL_checknumber(L, 3);
  luaL_argcheck(L, isfinite(lo) && lo > 0.0, 1, "r_min must be positive");
  luaL_argcheck(L, isfinite(hi) && hi >= lo, 2, "r_max must be at least r_min");
  luaL_argcheck(L, isfinite(step) && step > 0.0, 3,
    "the step must be positive: 0.05 for 5% between rungs");

  const double ratio = 1.0 + step;
  const double count = floor(log(hi / lo) / log(ratio) + 1e-9) + 1.0;
  luaL_argcheck(L, count <= MAX_RADII, 3, "too many rungs");

  const int n = (int)count;
  lua_createtable(L, n, 0);
  for (int i = 0; i < n; i++) {
    lua_pushnumber(L, lo * pow(ratio, i));
    lua_rawseti(L, -2, i + 1);
  }
  return 1;
}

/* linspace(a, b, n): n values evenly spaced from a to b, both included. */
static int lua_linspace(lua_State* L) {
  const double a = luaL_checknumber(L, 1);
  const double b = luaL_checknumber(L, 2);
  const lua_Integer n = luaL_checkinteger(L, 3);
  luaL_argcheck(L, n >= 1 && n <= MAX_RADII, 3, "out of range");

  lua_createtable(L, (int)n, 0);
  for (lua_Integer i = 0; i < n; i++) {
    lua_pushnumber(L, n == 1 ? a : a + (b - a) * (double)i / (double)(n - 1));
    lua_rawseti(L, -2, i + 1);
  }
  return 1;
}

/* geomspace(a, b, n): n values evenly spaced in log from a to b, both
 * included -- numpy's geomspace, not its logspace. */
static int lua_geomspace(lua_State* L) {
  const double a = luaL_checknumber(L, 1);
  const double b = luaL_checknumber(L, 2);
  const lua_Integer n = luaL_checkinteger(L, 3);
  luaL_argcheck(L, a > 0.0, 1, "must be positive");
  luaL_argcheck(L, b > 0.0, 2, "must be positive");
  luaL_argcheck(L, n >= 1 && n <= MAX_RADII, 3, "out of range");

  lua_createtable(L, (int)n, 0);
  for (lua_Integer i = 0; i < n; i++) {
    const double f = n == 1 ? 0.0 : (double)i / (double)(n - 1);
    lua_pushnumber(L, a * pow(b / a, f));
    lua_rawseti(L, -2, i + 1);
  }
  return 1;
}

/* Push the environment the script runs in: the parts of the standard
 * library a computation needs, and the helpers above. */
static void push_sandbox(lua_State* L) {
  lua_newtable(L);
  const int env = lua_gettop(L);

  luaL_requiref(L, LUA_GNAME, luaopen_base, 0);
  for (int i = 0; BASE_FUNCTIONS[i]; i++) {
    lua_getfield(L, -1, BASE_FUNCTIONS[i]);
    lua_setfield(L, env, BASE_FUNCTIONS[i]);
  }
  lua_pop(L, 1);

  luaL_requiref(L, LUA_MATHLIBNAME, luaopen_math, 0);
  lua_setfield(L, env, LUA_MATHLIBNAME);
  luaL_requiref(L, LUA_STRLIBNAME, luaopen_string, 0);
  lua_setfield(L, env, LUA_STRLIBNAME);
  luaL_requiref(L, LUA_TABLIBNAME, luaopen_table, 0);
  lua_setfield(L, env, LUA_TABLIBNAME);
  luaL_requiref(L, LUA_UTF8LIBNAME, luaopen_utf8, 0);
  lua_setfield(L, env, LUA_UTF8LIBNAME);

  /* os, read-only: the environment and the clock. */
  luaL_requiref(L, LUA_OSLIBNAME, luaopen_os, 0);
  lua_newtable(L);
  for (int i = 0; OS_FUNCTIONS[i]; i++) {
    lua_getfield(L, -2, OS_FUNCTIONS[i]);
    lua_setfield(L, -2, OS_FUNCTIONS[i]);
  }
  lua_setfield(L, env, LUA_OSLIBNAME);
  lua_pop(L, 1);

  lua_pushcfunction(L, lua_ladder);
  lua_setfield(L, env, "ladder");
  lua_pushcfunction(L, lua_linspace);
  lua_setfield(L, env, "linspace");
  lua_pushcfunction(L, lua_geomspace);
  lua_setfield(L, env, "geomspace");

  lua_pushvalue(L, env);
  lua_setfield(L, env, LUA_GNAME);
}

/* --- the resolved configuration ---------------------------------------- */

/* The columns = { ... } line of a fits or hdf5 input, at indent `ind`. */
static void write_named_columns(
  FILE* out, const sif_field_columns_t* cols, const char* ind, bool sky) {
  fprintf(out, "%scolumns = { %s = ", ind, sky ? "ra" : "x");
  write_lua_string(out, sky ? cols->ra : cols->x);
  fprintf(out, ", %s = ", sky ? "dec" : "y");
  write_lua_string(out, sky ? cols->dec : cols->y);
  fputs(", z = ", out);
  write_lua_string(out, cols->z);
  if (cols->w) {
    fputs(", w = ", out);
    write_lua_string(out, cols->w);
  }
  fputs(" },\n", out);
}

/* One input's path and format, as the keys of a table at indent `ind`. */
static void write_source_head(
  FILE* out, const exodus_input_t* in, const char* ind) {
  fprintf(out, "%spath = ", ind);
  if ((in->kind == EXODUS_INPUT_FITS || in->kind == EXODUS_INPUT_HDF5) &&
      in->n_paths > 1) {
    fputs("{\n", out);
    for (uint32_t i = 0; i < in->n_paths; i++) {
      fprintf(out, "%s  ", ind);
      write_lua_string(out, in->paths[i]);
      fputs(",\n", out);
    }
    fprintf(out, "%s}", ind);
  } else {
    write_lua_string(out, in->path);
  }
  fprintf(out, ",\n%sformat = \"%s\",\n", ind, INPUT_FORMATS[in->kind]);
}

/* The settings of its format, beside them. */
static void write_source_settings(
  FILE* out, const exodus_input_t* in, const char* ind, bool sky) {
  char num[40];
  switch (in->kind) {
  case EXODUS_INPUT_ASCII: {
    const char delim[2] = {in->delimiter, '\0'};
    fprintf(out, "%scolumns = ", ind);
    write_lua_string(out, in->columns);
    fprintf(out, ",\n%sdelimiter = ", ind);
    write_lua_string(out, delim);
    fprintf(out, ",\n%sskip_header = %u,\n", ind, in->skip_header);
    break;
  }
  case EXODUS_INPUT_BINARY:
    fprintf(out, "%scolumns = ", ind);
    write_lua_string(out, in->columns);
    fprintf(out,
      ",\n%sprecision = \"%s\",\n%slayout = \"%s\",\n%sendian = \"%s\",\n"
      "%sheader_bytes = %llu,\n",
      ind, PRECISIONS[in->binary.precision - SIF_BINARY_FLOAT32], ind,
      LAYOUTS[in->binary.layout - SIF_BINARY_ROWS], ind,
      ENDIANS[in->binary.endian - SIF_BINARY_NATIVE], ind,
      (unsigned long long)in->binary.header_bytes);
    break;
  case EXODUS_INPUT_GADGET: {
    const sif_gadget_format_t f = in->gadget.format;
    fprintf(out, "%ssnapformat = ", ind);
    if (f == SIF_GADGET_FORMAT_AUTO)
      fputs("\"auto\"", out);
    else
      fprintf(out, "%d", (int)(f - SIF_GADGET_FORMAT_1) + 1);
    format_double(num, sizeof num, in->gadget.fraction);
    fprintf(out,
      ",\n%sptype = %d,\n%slength = \"%s\",\n%smasses = %s,\n%sfraction = "
      "%s,\n%sseed = %llu,\n",
      ind, (int)(in->gadget.ptype - SIF_GADGET_PTYPE_0), ind,
      LENGTHS[in->gadget.length - SIF_GADGET_LENGTH_KPC], ind,
      in->gadget.masses ? "true" : "false", ind, num, ind,
      (unsigned long long)in->gadget.seed);
    break;
  }
  case EXODUS_INPUT_FITS:
    write_named_columns(out, &in->named, ind, sky);
    if (in->fits.where) {
      fprintf(out, "%swhere = ", ind);
      write_lua_string(out, in->fits.where);
      fputs(",\n", out);
    }
    if (in->fits.hdu) {
      fprintf(out, "%shdu = ", ind);
      write_lua_string(out, in->fits.hdu);
      fputs(",\n", out);
    }
    format_double(num, sizeof num, in->fits.fraction);
    fprintf(out, "%sfraction = %s,\n%sseed = %llu,\n", ind, num, ind,
      (unsigned long long)in->fits.seed);
    break;
  case EXODUS_INPUT_HDF5: {
    char scale[40];
    write_named_columns(out, &in->named, ind, sky);
    format_double(scale, sizeof scale, in->hdf5.length_scale);
    format_double(num, sizeof num, in->hdf5.fraction);
    fprintf(out, "%slength_scale = %s,\n%sfraction = %s,\n%sseed = %llu,\n",
      ind, scale, ind, num, ind, (unsigned long long)in->hdf5.seed);
    break;
  }
  case EXODUS_INPUT_XFIELD:
    break;
  }
}

static void write_resolved(FILE* out, const exodus_config_t* c,
  const char* file, const config_define_t* d, size_t n_d) {

  const exodus_params_t* p = &c->params;
  const bool survey = p->mode == EXODUS_MODE_SURVEY;
  const bool sky = survey && p->survey.sky;
  char num[40];

  fprintf(out, "-- sif-exodus %s: %s as it resolved", SIF_VERSION_STRING, file);
  for (size_t i = 0; i < n_d; i++)
    fprintf(out, "%s -D %s=%s", i ? "" : ", with", d[i].name, d[i].value);
  fputs(".\n-- Every setting, defaults included; runs as a configuration of "
        "its own.\n\n",
    out);

  fprintf(out, "mode = \"%s\"\n\n", MODES[p->mode]);

  fputs("input = {\n", out);
  if (!survey) {
    write_source_head(out, &p->input, "  ");
    if (p->input.box_length > 0.0) {
      format_double(num, sizeof num, p->input.box_length);
      fprintf(out, "  box_length = %s,\n", num);
    } else {
      fputs("  -- box_length: from the file\n", out);
    }
    write_source_settings(out, &p->input, "  ", false);
  } else {
    fprintf(out, "  coordinates = \"%s\",\n", sky ? "sky" : "cartesian");
    if (sky) {
      const sif_cosmology_t* k = &p->survey.cosmology;
      const double v[] = {k->omega_m, k->omega_de, k->omega_r, k->w0, k->wa};
      fputs("  cosmology = {", out);
      for (int i = 0; COSMOLOGY_KEYS[i]; i++) {
        format_double(num, sizeof num, v[i]);
        fprintf(out, "%s %s = %s", i ? "," : "", COSMOLOGY_KEYS[i], num);
      }
      fputs(" },\n", out);
    }
    const double* o = p->survey.observer;
    if (o[0] != 0.0 || o[1] != 0.0 || o[2] != 0.0) {
      fputs("  observer = {", out);
      for (int k = 0; k < 3; k++) {
        format_double(num, sizeof num, o[k]);
        fprintf(out, "%s %s", k ? "," : "", num);
      }
      fputs(" },\n", out);
    }
    if (p->survey.footprint_volume > 0.0) {
      format_double(num, sizeof num, p->survey.footprint_volume);
      fprintf(out, "  footprint_volume = %s,\n", num);
    }
    const exodus_input_t* sets[2] = {&p->input, &p->randoms};
    for (int k = 0; k < 2; k++) {
      fprintf(out, "  %s = {\n", k == 0 ? "data" : "random");
      write_source_head(out, sets[k], "    ");
      write_source_settings(out, sets[k], "    ", sky);
      fputs("  },\n", out);
    }
  }
  fputs("}\n\n", out);

  if (p->grid.n_cells)
    fprintf(out, "grid = { n_cells = %u", p->grid.n_cells);
  else
    fputs("grid = { n_cells = \"auto\"", out);
  if (p->grid.assignment != SIF_ASSIGNMENT_CIC)
    fprintf(out, ", assignment = \"%s\"",
      ASSIGNMENTS[p->grid.assignment - SIF_ASSIGNMENT_NGP]);
  if (p->grid.interlace)
    fputs(", interlace = true", out);
  fputs(" }\n", out);
  if (survey) {
    char data_cells[16] = "\"auto\"", random_cells[16] = "\"auto\"";
    if (p->mesh.n_cells)
      snprintf(data_cells, sizeof data_cells, "%u", p->mesh.n_cells);
    if (p->mesh.n_cells_random)
      snprintf(random_cells, sizeof random_cells, "%u", p->mesh.n_cells_random);
    fprintf(out, "mesh = { n_cells_data = %s, n_cells_random = %s }\n\n",
      data_cells, random_cells);
  } else if (p->mesh.n_cells) {
    fprintf(out, "mesh = { n_cells = %u }\n\n", p->mesh.n_cells);
  } else {
    fputs("mesh = { n_cells = \"auto\" }\n\n", out);
  }

  fputs("finder = {\n  radii = {", out);
  for (uint32_t i = 0; i < p->finder.n_radii; i++) {
    format_real(num, sizeof num, p->finder.radii[i]);
    fprintf(out, "%s%s%s", i % 6 == 0 ? "\n    " : " ", num,
      i + 1 < p->finder.n_radii ? "," : ",\n  ");
  }
  fputs("},\n", out);
  format_double(num, sizeof num, p->finder.threshold);
  fprintf(out, "  threshold = %s,\n", num);
  /* The variant, and in exodus_params only what differs from it, as the
   * other sections leave out what is at its default. */
  fprintf(out, "  variant = \"%s\",\n", VARIANTS[p->finder.variant]);
  sif_real overlap = 0.0f;
  sif_option options = 0;
  (void)sif_finder_exodus_preset(
    (sif_exodus_variant_t)p->finder.variant, &overlap, &options);
  const exodus_seeds_t seeds = (options & SIF_FINDER_SEEDS_MINIMA)
                                 ? EXODUS_SEEDS_MINIMA
                                 : EXODUS_SEEDS_CELLS;
  const exodus_refine_t refine = refine_of(options);
  const exodus_overlap_t overlap_radius =
    (options & SIF_FINDER_LAGRANGIAN_OVERLAP) ? EXODUS_OVERLAP_LAGRANGIAN
                                              : EXODUS_OVERLAP_EULERIAN;
  if (p->finder.customised) {
    fputs("  exodus_params = {\n", out);
    if (p->finder.overlap_fraction != (double)overlap) {
      format_double(num, sizeof num, p->finder.overlap_fraction);
      fprintf(out, "    overlap_fraction = %s,\n", num);
    }
    if (p->finder.overlap_radius != overlap_radius)
      fprintf(out, "    overlap_radius = \"%s\",\n",
        OVERLAP_RADII[p->finder.overlap_radius]);
    if (p->finder.ordering != ordering_of(options))
      fprintf(out, "    ordering = \"%s\",\n", ORDERINGS[p->finder.ordering]);
    if (p->finder.search_factor != 1.5) {
      format_double(num, sizeof num, p->finder.search_factor);
      fprintf(out, "    search_factor = %s,\n", num);
    }
    if (p->finder.seeds != seeds)
      fprintf(out, "    seeds = \"%s\",\n", SEEDS[p->finder.seeds]);
    if (p->finder.refine_centres != refine)
      fprintf(out, "    refine_centres = \"%s\",\n",
        REFINE_MODES[p->finder.refine_centres]);
    if (p->finder.smoothing != 0.0) {
      format_double(num, sizeof num, p->finder.smoothing);
      fprintf(out, "    smoothing = %s,\n", num);
    }
    if (p->finder.extend_reach != ((options & SIF_FINDER_EXTEND_REACH) != 0))
      fprintf(out, "    extend_reach = %s,\n",
        p->finder.extend_reach ? "true" : "false");
    if (p->finder.overlap_rule != overlap_rule_of(options))
      fprintf(
        out, "    overlap_rule = \"%s\",\n", OVERLAP_RULES[p->finder.overlap_rule]);
    if (p->finder.deconvolution != EXODUS_DECONVOLVE_FULL)
      fprintf(out, "    deconvolution = \"%s\",\n",
        DECONVOLUTIONS[p->finder.deconvolution]);
    fputs("  },\n", out);
  }
  fputs("}\n\n", out);

  if (p->prior.path) {
    fputs("prior = { path = ", out);
    write_lua_string(out, p->prior.path);
    fprintf(out, ", format = \"%s\"", OUTPUT_FORMATS[p->prior.kind]);
    if (p->prior.columns) {
      fputs(", columns = ", out);
      write_lua_string(out, p->prior.columns);
    }
    fputs(" }\n\n", out);
  }

  fputs("output = { path = ", out);
  write_lua_string(out, p->output.path);
  fprintf(out, ", format = \"%s\" }\n\n", OUTPUT_FORMATS[p->output.kind]);

  fputs("run = {\n  threads = ", out);
  if (c->run.n_threads)
    fprintf(out, "%u", c->run.n_threads);
  else
    fputs("\"auto\"", out);
  fprintf(out, ",\n  log_level = \"%s\",\n  tune_fft = %s,\n",
    LOG_LEVELS[c->run.log_level - SIF_LOG_LEVEL_TRACE],
    c->run.tune_fft ? "true" : "false");
  fputs("  checkpoint = ", out);
  if (p->checkpoint)
    write_lua_string(out, p->checkpoint);
  else
    fputs("false", out);
  fprintf(out,
    ",\n  save_memory = %s,\n  log_file = ", p->save_memory ? "true" : "false");
  if (c->run.log_file)
    write_lua_string(out, c->run.log_file);
  else
    fputs("false", out);
  fputs(",\n}\n", out);

  /* As strings, which is how the library takes them whatever they were. */
  if (c->n_settings > 0) {
    fputs("\nsettings = {\n", out);
    for (size_t i = 0; i < c->n_settings; i++) {
      fprintf(out, "  %s = ", c->settings[i].key);
      write_lua_string(out, c->settings[i].value);
      fputs(",\n", out);
    }
    fputs("}\n", out);
  }
}

/* --- the entry points -------------------------------------------------- */

int config_load(const char* path, const config_define_t* defines,
  size_t n_defines, const config_overrides_t* overrides, exodus_config_t* c) {

  memset(c, 0, sizeof *c);
  set_defaults(c);

  reader_t r = {NULL, path, 0};

  /* -D names are globals in the script, so they have to be usable as such,
   * and must not shadow what the configuration is made of. */
  for (size_t i = 0; i < n_defines; i++) {
    const char* n = defines[i].name;
    if (!is_identifier(n) || list_index(n, LUA_KEYWORDS) >= 0)
      report(&r, "-D", "%s is not a name a script can use", n);
    else if (list_index(n, SECTIONS) >= 0)
      report(
        &r, "-D", "%s is part of the configuration; set it in the file", n);
  }
  if (r.n_errors)
    return -1;

  lua_State* L = luaL_newstate();
  if (!L) {
    fprintf(stderr, "%s: cannot create a Lua state\n", path);
    return -1;
  }
  r.L = L;

  push_sandbox(L);
  const int env = lua_gettop(L);

  /* What the sandbox holds before the script runs, so that what it adds can
   * be told apart. */
  lua_newtable(L);
  const int preset = lua_gettop(L);
  lua_pushnil(L);
  while (lua_next(L, env)) {
    lua_pop(L, 1);
    lua_pushvalue(L, -1);
    lua_pushboolean(L, 1);
    lua_rawset(L, preset);
  }

  for (size_t i = 0; i < n_defines; i++) {
    lua_pushstring(L, defines[i].value);
    lua_setfield(L, env, defines[i].name);
  }

  /* Text only: a precompiled chunk could do what the sandbox forbids. */
  if (luaL_loadfilex(L, path, "t") != LUA_OK) {
    fprintf(stderr, "%s\n", lua_tostring(L, -1));
    lua_close(L);
    return -1;
  }
  lua_pushvalue(L, env);
  lua_setupvalue(L, -2, 1);

  if (lua_pcall(L, 0, 1, 0) != LUA_OK) {
    fprintf(stderr, "%s\n", luaL_tolstring(L, -1, NULL));
    lua_close(L);
    return -1;
  }

  /* A script may also return its configuration as one table, in which case
   * nothing else is read and every key has to be a section. */
  int root = env;
  if (lua_type(L, -1) == LUA_TTABLE) {
    root = lua_gettop(L);
    check_keys(&r, root, "", SECTIONS);
  } else if (lua_type(L, -1) != LUA_TNIL) {
    report(&r, NULL, "the script returned a %s; return nothing, or a table",
      luaL_typename(L, -1));
  } else {
    check_top_level(&r, env, preset, defines, n_defines);
  }

  /* Without a mode, what the rest may say is not known: stop here. */
  if (!read_mode(&r, root, c)) {
    lua_close(L);
    if (r.n_errors > 1)
      fprintf(stderr, "%s: %d problems\n", path, r.n_errors);
    config_free(c);
    return -1;
  }
  read_input(&r, root, c);
  read_grid(&r, root, c);
  read_mesh(&r, root, c);
  read_finder(&r, root, c);
  read_prior(&r, root, c);
  read_output(&r, root, c);
  read_run(&r, root, c, overrides);
  read_settings(&r, root, c);

  lua_close(L);

  if (r.n_errors == 0 &&
      (!c->params.input.path || !c->params.output.path ||
        (c->params.mode == EXODUS_MODE_SURVEY && !c->params.randoms.path))) {
    fprintf(stderr, "%s: out of memory\n", path);
    r.n_errors++;
  }
  if (r.n_errors == 0) {
    char* buf = NULL;
    size_t size = 0;
    FILE* out = open_memstream(&buf, &size);
    if (out) {
      write_resolved(out, c, path, defines, n_defines);
      fclose(out);
    }
    c->resolved = buf;
    if (!c->resolved) {
      fprintf(stderr, "%s: out of memory\n", path);
      r.n_errors++;
    }
  }

  if (r.n_errors) {
    if (r.n_errors > 1)
      fprintf(stderr, "%s: %d problems\n", path, r.n_errors);
    config_free(c);
    return -1;
  }
  return 0;
}

/* --- the check before a run -------------------------------------------- */

/* Where the check's findings go: stderr, as the configuration's own errors,
 * for --check; the library's log when a run is about to start. */
typedef struct {
  const char* file;
  bool use_log;
  int n_errors;
} checker_t;

static void check_say(
  checker_t* ch, int level, const char* where, const char* fmt, ...) {

  char msg[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof msg, fmt, ap);
  va_end(ap);

  if (level == SIF_LOG_LEVEL_ERROR)
    ch->n_errors++;

  if (ch->use_log) {
    if (level == SIF_LOG_LEVEL_ERROR)
      SIF_LOG_ERROR(
        "sif-exodus", "%s%s%s", where ? where : "", where ? ": " : "", msg);
    else if (level == SIF_LOG_LEVEL_WARNING)
      SIF_LOG_WARNING(
        "sif-exodus", "%s%s%s", where ? where : "", where ? ": " : "", msg);
    else
      SIF_LOG_INFO("sif-exodus", "%s", msg);
    return;
  }

  fprintf(stderr, "%s: %s%s%s%s\n", ch->file,
    level == SIF_LOG_LEVEL_WARNING ? "warning: " : "", where ? where : "",
    where ? ": " : "", msg);
}

/* What the input says about itself before it is read. Zeroes for what it
 * does not say. */
typedef struct {
  uint64_t n_tracers;
  double box;
  bool weighted;
} input_facts_t;

/* A column format's bytes per particle in a binary file, or 0 for one this
 * cannot size -- the reader will say what is wrong with it. */
static uint64_t binary_record_bytes(const char* columns, uint64_t value_bytes) {
  uint64_t bytes = 0;
  for (const char* c = columns; *c;) {
    const char ch = (char)(*c | 0x20); /* lower case, for letters */
    if (*c == ' ' || *c == '\t' || *c == ',') {
      c++;
    } else if (ch == 'x' || ch == 'y' || ch == 'z' || ch == 'w') {
      bytes += value_bytes;
      c++;
    } else if (ch == 'v' && c[1]) {
      bytes += value_bytes;
      c += 2;
    } else if (*c == '*') {
      char* end;
      const unsigned long width = strtoul(c + 1, &end, 10);
      bytes += end == c + 1 ? value_bytes : width;
      c = end;
    } else {
      return 0;
    }
  }
  return bytes;
}

static void inspect_xfield(checker_t* ch, const exodus_input_t* src,
  const char* name, input_facts_t* in) {
  const char* path = src->path;
  char where[64];
  snprintf(where, sizeof where, "%s.path", name);
  sif_xfield_header_t h;
  FILE* f = fopen(path, "rb");
  if (!f) {
    check_say(ch, SIF_LOG_LEVEL_ERROR, where, "cannot open %s: %s", path,
      strerror(errno));
    return;
  }
  const bool whole = fread(&h, sizeof h, 1, f) == 1;
  fclose(f);

  if (!whole || memcmp(h.magic, SIF_XFIELD_MAGIC, 4) != 0) {
    check_say(
      ch, SIF_LOG_LEVEL_ERROR, where, "%s is not an .xfield file", path);
    return;
  }
  if ((h.is_double != 0) != (sizeof(sif_real) == 8)) {
    check_say(ch, SIF_LOG_LEVEL_ERROR, where,
      "%s was written in %s precision, and this sif-exodus works in %s", path,
      h.is_double ? "double" : "single",
      sizeof(sif_real) == 8 ? "double" : "single");
    return;
  }
  in->n_tracers = h.n_particles;
  in->box = h.box_length;
  in->weighted = h.has_weights != 0;
}

static void inspect_gadget(checker_t* ch, const exodus_input_t* src,
  const char* name, input_facts_t* in) {
  char where[64], ptype[64], length[64];
  snprintf(where, sizeof where, "%s.path", name);
  snprintf(ptype, sizeof ptype, "%s.gadget.ptype", name);
  snprintf(length, sizeof length, "%s.gadget.length", name);

  sif_gadget_header_t h;
  if (sif_gadget_read_header(src->path, src->gadget.format, &h) != SIF_OK) {
    check_say(ch, SIF_LOG_LEVEL_ERROR, where,
      "%s cannot be read as a GADGET snapshot (see above)", src->path);
    return;
  }

  const int type = (int)(src->gadget.ptype - SIF_GADGET_PTYPE_0);
  if (h.n_part_total[type] == 0) {
    check_say(ch, SIF_LOG_LEVEL_ERROR, ptype, "%s has no particles of type %d",
      src->path, type);
    return;
  }

  /* The box in Mpc/h, as the reader converts it. */
  double to_mpc = 0.0;
  if (src->gadget.length == SIF_GADGET_LENGTH_KPC)
    to_mpc = 1e-3;
  else if (src->gadget.length == SIF_GADGET_LENGTH_MPC)
    to_mpc = 1.0;
  else if (h.format != SIF_GADGET_FORMAT_HDF5)
    check_say(ch, SIF_LOG_LEVEL_ERROR, length,
      "a binary snapshot does not record its length unit: say \"kpc\" or "
      "\"mpc\"");
  else if (h.unit_length_in_cm > 0.0)
    to_mpc = h.unit_length_in_cm / 3.085677581e24;
  else
    check_say(ch, SIF_LOG_LEVEL_ERROR, length,
      "%s does not record its length unit: say \"kpc\" or \"mpc\"", src->path);

  in->n_tracers =
    (uint64_t)llround(src->gadget.fraction * (double)h.n_part_total[type]);
  in->box = h.box_size * to_mpc;
  in->weighted = src->gadget.masses && h.mass_table[type] == 0.0;
}

static void inspect_table(checker_t* ch, const exodus_input_t* src,
  const char* name, input_facts_t* in) {
  char where[64];
  snprintf(where, sizeof where, "%s.path", name);

  struct stat st;
  FILE* f = fopen(src->path, "rb");
  if (!f || fstat(fileno(f), &st) != 0) {
    check_say(ch, SIF_LOG_LEVEL_ERROR, where, "cannot open %s: %s", src->path,
      strerror(errno));
    if (f)
      fclose(f);
    return;
  }
  fclose(f);

  in->weighted = strchr(src->columns, 'w') || strchr(src->columns, 'W');
  if (src->kind == EXODUS_INPUT_ASCII)
    return; /* counted only by reading it */

  const uint64_t size = (uint64_t)st.st_size;
  const uint64_t header = src->binary.header_bytes;
  const uint64_t record = binary_record_bytes(
    src->columns, src->binary.precision == SIF_BINARY_FLOAT64 ? 8 : 4);
  if (record == 0)
    return;
  if (size < header || (size - header) % record != 0) {
    check_say(ch, SIF_LOG_LEVEL_ERROR, name,
      "%s holds %llu bytes after its %llu-byte header, which is not a whole "
      "number of %llu-byte particles: check columns, precision and "
      "header_bytes",
      src->path, (unsigned long long)(size < header ? 0 : size - header),
      (unsigned long long)header, (unsigned long long)record);
    return;
  }
  in->n_tracers = (size - header) / record;
}

/* Every file of a FITS catalogue, opened and its structure read: whether the
 * columns are there is found when it is read. */
static void inspect_fits(checker_t* ch, const exodus_input_t* src,
  const char* name, input_facts_t* in) {
  char where[64];
  snprintf(where, sizeof where, "%s.path", name);
  for (uint32_t i = 0; i < src->n_paths; i++) {
    const char* path = src->paths[i];
    FILE* sink = tmpfile();
    const int status = sink ? sif_fits_print_summary(path, sink) : SIF_OK;
    if (sink)
      fclose(sink);
    if (status == SIF_ERR_UNSUPPORTED) {
      check_say(ch, SIF_LOG_LEVEL_ERROR, name,
        "this sif-exodus was built without FITS support");
      return;
    }
    if (status != SIF_OK)
      check_say(ch, SIF_LOG_LEVEL_ERROR, where,
        "%s cannot be read as a FITS file (see above)", path);
  }
  in->weighted = src->named.w != NULL;
}

/* Every file of an HDF5 input, there and an HDF5 file: whether the datasets
 * are in them is found when they are read. */
static void inspect_hdf5(checker_t* ch, const exodus_input_t* src,
  const char* name, input_facts_t* in) {
  char where[64];
  snprintf(where, sizeof where, "%s.path", name);
  static const unsigned char sig[8] = {
    0x89, 'H', 'D', 'F', '\r', '\n', 0x1a, '\n'};
  for (uint32_t i = 0; i < src->n_paths; i++) {
    const char* path = src->paths[i];
    unsigned char head[8];
    FILE* f = fopen(path, "rb");
    if (!f) {
      check_say(ch, SIF_LOG_LEVEL_ERROR, where, "cannot open %s: %s", path,
        strerror(errno));
      continue;
    }
    const size_t n = fread(head, 1, 8, f);
    fclose(f);
    if (n != 8 || memcmp(head, sig, 8) != 0)
      check_say(ch, SIF_LOG_LEVEL_ERROR, where, "%s is not an HDF5 file", path);
  }
#if !defined(SIF_HAVE_HDF5)
  check_say(ch, SIF_LOG_LEVEL_ERROR, name,
    "this sif-exodus was built without HDF5 support");
#endif
  in->weighted = src->named.w != NULL;
}

/* What an input says about itself, whatever its format. */
static void inspect_input(checker_t* ch, const exodus_input_t* src,
  const char* name, input_facts_t* in) {
  if (src->kind == EXODUS_INPUT_XFIELD)
    inspect_xfield(ch, src, name, in);
  else if (src->kind == EXODUS_INPUT_GADGET)
    inspect_gadget(ch, src, name, in);
  else if (src->kind == EXODUS_INPUT_FITS)
    inspect_fits(ch, src, name, in);
  else if (src->kind == EXODUS_INPUT_HDF5)
    inspect_hdf5(ch, src, name, in);
  else
    inspect_table(ch, src, name, in);
}

/* "1.3 GiB", "250 MiB": a size to read, not to compute with. */
static const char* human_bytes(char* buf, size_t n, uint64_t bytes) {
  const double mib = (double)bytes / (1024.0 * 1024.0);
  if (mib < 1024.0)
    snprintf(buf, n, "%.0f MiB", ceil(mib));
  else
    snprintf(buf, n, "%.1f GiB", mib / 1024.0);
  return buf;
}

static uint64_t physical_memory(void) {
  const long pages = sysconf(_SC_PHYS_PAGES);
  const long page = sysconf(_SC_PAGESIZE);
  return pages > 0 && page > 0 ? (uint64_t)pages * (uint64_t)page : 0;
}

static void check_output(checker_t* ch, const exodus_params_t* p);
static void check_dir_writable(
  checker_t* ch, const char* key, const char* path);
static void check_resume(checker_t* ch, const exodus_params_t* p);

/* An ASCII input, every row of it, against its column format: every problem
 * the reader would stop at the first of. Logged by the library, and counted
 * here as one. */
static bool check_ascii_rows(checker_t* ch, const exodus_input_t* src) {
  if (src->kind != EXODUS_INPUT_ASCII || !src->columns)
    return true;
  if (sif_field_check_ascii(src->path, src->columns, src->delimiter,
        src->skip_header, NULL) == SIF_OK)
    return true;
  ch->n_errors++;
  return false;
}

/* A box's input, read as the run reads it, and its values checked. What it
 * finds out -- the count, the box a file records -- goes into *in. */
static void check_input_values(checker_t* ch, const exodus_input_t* src,
  const char* name, double box, input_facts_t* in) {
  if (!check_ascii_rows(ch, src))
    return;

  sif_field_t* field = NULL;
  double file_box = 0.0;
  if (pipeline_read_input(src, &field, &file_box) != SIF_OK) {
    ch->n_errors++;
    return;
  }
  if (!(box > 0.0))
    box = file_box;

  double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0}, w_lo = 0, w_hi = 0;
  uint64_t n_bad = 0, n_outside = 0, n_negative = 0, n_ok = 0;
  const sif_real* pos[3] = {field->x, field->y, field->z};
  for (uint64_t i = 0; i < field->n_particles; i++) {
    bool bad = false, out = false;
    for (int k = 0; k < 3; k++) {
      const double v = pos[k][i];
      bad |= !isfinite(v);
      out |= box > 0.0 && !(v >= 0.0 && v < box);
    }
    if (bad) {
      n_bad++;
      continue;
    }
    n_outside += out;
    for (int k = 0; k < 3; k++) {
      const double v = pos[k][i];
      lo[k] = n_ok ? fmin(lo[k], v) : v;
      hi[k] = n_ok ? fmax(hi[k], v) : v;
    }
    if (field->weights) {
      const double w = field->weights[i];
      n_negative += w < 0.0;
      w_lo = n_ok ? fmin(w_lo, w) : w;
      w_hi = n_ok ? fmax(w_hi, w) : w;
    }
    n_ok++;
  }

  check_say(ch, SIF_LOG_LEVEL_INFO, NULL,
    "%s: %llu tracers read; x [%g, %g], y [%g, %g], z [%g, %g]", name,
    (unsigned long long)field->n_particles, lo[0], hi[0], lo[1], hi[1], lo[2],
    hi[2]);
  if (field->weights)
    check_say(
      ch, SIF_LOG_LEVEL_INFO, NULL, "%s: weights [%g, %g]", name, w_lo, w_hi);
  if (n_bad)
    check_say(ch, SIF_LOG_LEVEL_ERROR, name,
      "%llu of %llu tracers with a position that is not finite",
      (unsigned long long)n_bad, (unsigned long long)field->n_particles);
  if (n_outside)
    check_say(ch, SIF_LOG_LEVEL_WARNING, name,
      "%llu of %llu tracers outside [0, %g); the run wraps them into the box",
      (unsigned long long)n_outside, (unsigned long long)field->n_particles,
      box);
  if (n_negative)
    check_say(ch, SIF_LOG_LEVEL_ERROR, name, "%llu negative weights",
      (unsigned long long)n_negative);

  in->n_tracers = field->n_particles;
  in->weighted = field->weights != NULL;
  if (!(in->box > 0.0))
    in->box = file_box;
  sif_field_free(field);
}

/*
 * A survey's shape. Its box, grid and meshes all follow from the footprint,
 * which only reading the randoms measures, so for --check (`summary`) both
 * inputs are read and the footprint measured, as the run would; before a run
 * the files are only opened, since the run is about to measure it anyway.
 */
static void check_survey(
  checker_t* ch, const exodus_params_t* p, bool summary, bool deep) {
  input_facts_t data = {0, 0.0, false}, randoms = {0, 0.0, false};
  inspect_input(ch, &p->input, "input.data", &data);
  inspect_input(ch, &p->randoms, "input.random", &randoms);
  if (!summary || ch->n_errors)
    return;

  /* The layout below reads both inputs, and stops at the first bad row. */
  if (deep) {
    const bool data_ok = check_ascii_rows(ch, &p->input);
    if (!check_ascii_rows(ch, &p->randoms) || !data_ok)
      return;
  }

  if (p->survey.sky) {
    const sif_cosmology_t* k = &p->survey.cosmology;
    check_say(ch, SIF_LOG_LEVEL_INFO, NULL,
      "coordinates: sky, to comoving Mpc/h with omega_m %g, omega_de %g, "
      "omega_r %g, w0 %g, wa %g; the voids are written back on the sky",
      k->omega_m, k->omega_de, k->omega_r, k->w0, k->wa);
  } else {
    check_say(ch, SIF_LOG_LEVEL_INFO, NULL,
      "coordinates: cartesian, observer at the origin");
  }

  survey_plan_t plan;
  if (pipeline_survey_plan(p, &plan) != SIF_OK) {
    check_say(ch, SIF_LOG_LEVEL_ERROR, "input",
      "the survey could not be laid out (see above)");
    return;
  }

  check_say(ch, SIF_LOG_LEVEL_INFO, NULL,
    "data: %llu %s tracers; randoms: %llu %s",
    (unsigned long long)plan.n_tracers,
    plan.weighted ? "weighted" : "unweighted",
    (unsigned long long)plan.n_randoms,
    plan.randoms_weighted ? "weighted" : "unweighted");
  if (plan.n_randoms < plan.n_tracers)
    check_say(ch, SIF_LOG_LEVEL_WARNING, "input.random",
      "fewer randoms than tracers: the footprint and the mean density are "
      "only as good as the randoms");
  check_say(ch, SIF_LOG_LEVEL_INFO, NULL,
    "footprint: %.4g (Mpc/h)^3%s, mean separation %g; searched in a box of %g",
    plan.footprint_volume,
    p->survey.footprint_volume > 0.0 ? " (as given)" : "", plan.mps, plan.box);

  check_say(ch, SIF_LOG_LEVEL_INFO, NULL, "radii: %u, from %g to %g",
    p->finder.n_radii, plan.r_min, plan.r_max);

  const double cell = plan.box / plan.grid_cells;
  check_say(ch, SIF_LOG_LEVEL_INFO, NULL, "grid: %u^3 cells of %g%s",
    plan.grid_cells, cell, p->grid.n_cells ? "" : " (auto)");
  check_say(ch, SIF_LOG_LEVEL_INFO, NULL,
    "meshes: %u^3 cells for the data%s, %u^3 for the randoms%s",
    plan.mesh_cells, p->mesh.n_cells ? "" : " (about, auto)",
    plan.random_mesh_cells, p->mesh.n_cells_random ? "" : " (about, auto)");

  if (plan.r_min < 2.0 * cell)
    check_say(ch, SIF_LOG_LEVEL_WARNING, "finder.radii",
      "the smallest radius, %g, spans under two cells of the grid (%g): "
      "start the ladder at %g or above, or give grid.n_cells = %u or more",
      plan.r_min, cell, 2.0 * cell,
      (unsigned)ceil(2.0 * plan.box / plan.r_min));

  char a[32], b[32];
  check_say(ch, SIF_LOG_LEVEL_INFO, NULL, "memory: about %s at the peak",
    human_bytes(a, sizeof a, plan.peak_bytes));
  const uint64_t ram = physical_memory();
  if (ram && plan.peak_bytes > ram)
    check_say(ch, SIF_LOG_LEVEL_WARNING, NULL,
      "the run needs about %s and this machine has %s",
      human_bytes(a, sizeof a, plan.peak_bytes), human_bytes(b, sizeof b, ram));
}

int config_check(
  const exodus_config_t* c, const char* file, bool summary, bool deep) {
  const exodus_params_t* p = &c->params;
  checker_t ch = {file, !summary, 0};
  input_facts_t in = {0, 0.0, false};

  /* Appended to, so only its directory matters. */
  if (c->run.log_file)
    check_dir_writable(&ch, "run.log_file", c->run.log_file);

  if (p->mode == EXODUS_MODE_SURVEY) {
    check_survey(&ch, p, summary, deep);
    check_resume(&ch, p);
    check_output(&ch, p);
    return ch.n_errors ? -1 : 0;
  }

  /* 1. The input, as far as its header goes, and with --deep every value. */
  inspect_input(&ch, &p->input, "input", &in);
  if (deep && ch.n_errors == 0)
    check_input_values(&ch, &p->input, "input", p->input.box_length, &in);

  const double box = p->input.box_length > 0.0 ? p->input.box_length : in.box;
  const uint64_t n = in.n_tracers;
  const double mps = n && box > 0.0 ? box / cbrt((double)n) : 0.0;

  if (summary && n)
    check_say(&ch, SIF_LOG_LEVEL_INFO, NULL,
      "input: %llu %s tracers, box %g, mean separation %g",
      (unsigned long long)n, in.weighted ? "weighted" : "unweighted", box, mps);
  else if (summary && box > 0.0)
    check_say(&ch, SIF_LOG_LEVEL_INFO, NULL,
      "input: box %g; the tracers are counted when read", box);

  /* 2. The radii. */
  double r_min = 0.0, r_max = 0.0;
  for (uint32_t i = 0; p->finder.radii && i < p->finder.n_radii; i++) {
    r_min = i ? fmin(r_min, p->finder.radii[i]) : p->finder.radii[i];
    r_max = i ? fmax(r_max, p->finder.radii[i]) : p->finder.radii[i];
  }
  if (summary && r_max > 0.0)
    check_say(&ch, SIF_LOG_LEVEL_INFO, NULL, "radii: %u, from %g to %g",
      p->finder.n_radii, r_min, r_max);

  /* 3. Grid and mesh, as the run will size them. */
  const uint32_t grid = p->grid.n_cells
                          ? p->grid.n_cells
                          : (n ? pipeline_default_grid_cells(n) : 0);
  uint32_t mesh = p->mesh.n_cells;
  if (box > 0.0 && r_max > 0.0) {
    /* Whatever the count, a search sphere wider than the box is fatal. */
    const uint32_t suggested = sif_finder_suggest_mesh_cells(
      n ? n : 1, (sif_real)box, (sif_real)r_max, 0);
    if (suggested == 0)
      check_say(&ch, SIF_LOG_LEVEL_ERROR, "finder.radii",
        "the largest radius, %g, needs a search sphere wider than the box "
        "(%g)",
        r_max, box);
    else if (!mesh && n)
      mesh = suggested;
  }
  if (summary && grid)
    check_say(&ch, SIF_LOG_LEVEL_INFO, NULL, "grid: %u^3 cells of %g%s", grid,
      box / grid, p->grid.n_cells ? "" : " (auto)");
  if (summary && mesh)
    check_say(&ch, SIF_LOG_LEVEL_INFO, NULL, "mesh: %u^3 cells%s", mesh,
      p->mesh.n_cells ? "" : " (auto)");

  /* The finder deconvolves the CIC window, which amplifies the smallest
   * scales; a top-hat under two cells no longer suppresses them. */
  if (grid && box > 0.0 && r_min > 0.0 && r_min < 2.0 * box / grid)
    check_say(&ch, SIF_LOG_LEVEL_WARNING, "finder.radii",
      "the smallest radius, %g, spans under two cells of the grid (%g): "
      "start the ladder at %g or above, or give grid.n_cells = %u or more",
      r_min, box / grid, 2.0 * box / grid, (unsigned)ceil(2.0 * box / r_min));

  /* 4. Memory. */
  if (n && grid && mesh) {
    const uint64_t peak = pipeline_peak_bytes(n, in.weighted, grid, mesh);
    char a[32], b[32];
    check_say(&ch, SIF_LOG_LEVEL_INFO, NULL, "memory: about %s at the peak",
      human_bytes(a, sizeof a, peak));

    const uint64_t ram = physical_memory();
    if (ram && peak > ram)
      check_say(&ch, SIF_LOG_LEVEL_WARNING, NULL,
        "the run needs about %s and this machine has %s",
        human_bytes(a, sizeof a, peak), human_bytes(b, sizeof b, ram));
  }

  check_resume(&ch, p);
  check_output(&ch, p);
  return ch.n_errors ? -1 : 0;
}

/*
 * What the run starts from: a prior catalogue that has to be there, and a
 * checkpoint that may be. A checkpoint found is not an error -- it is how a
 * resubmitted job resumes -- but it changes what the run does, so it is said,
 * with how far it got. Its header is read here as the format lays it out,
 * without the library; whether it describes this run is the finder's to
 * check, against what only the run knows.
 */
/* A checkpoint's deconvolution, as finder.deconvolution names it. */
static exodus_deconvolution_t saved_deconvolution(uint32_t options) {
  if (options & SIF_FINDER_KEEP_CIC_WINDOW)
    return EXODUS_DECONVOLVE_NONE;
  if (options & SIF_FINDER_ALIASING_WINDOW)
    return EXODUS_DECONVOLVE_ALIASING;
  return EXODUS_DECONVOLVE_FULL;
}

/* A checkpoint's assignment scheme, as grid.assignment names it. */
static const char* saved_assignment(uint32_t assignment) {
  const uint32_t s = assignment & 0xffu;
  return (s >= SIF_ASSIGNMENT_NGP && s <= SIF_ASSIGNMENT_PCS)
           ? ASSIGNMENTS[s - SIF_ASSIGNMENT_NGP]
           : "unknown";
}

static int descending(const void* a, const void* b) {
  const sif_real x = *(const sif_real*)a, y = *(const sif_real*)b;
  return (x < y) - (x > y);
}

static void check_resume(checker_t* ch, const exodus_params_t* p) {
  if (p->prior.path && access(p->prior.path, R_OK) != 0)
    check_say(ch, SIF_LOG_LEVEL_ERROR, "prior.path", "cannot open %s: %s",
      p->prior.path, strerror(errno));

  if (!p->checkpoint || access(p->checkpoint, F_OK) != 0)
    return;

  sif_finder_exodus_checkpoint_t h;
  sif_real* saved = NULL;
  FILE* f = fopen(p->checkpoint, "rb");
  bool read = f && fread(&h, sizeof h, 1, f) == 1 &&
              memcmp(h.magic, SIF_FINDER_CHECKPOINT_MAGIC, 4) == 0 &&
              h.version >= 1 && h.version <= SIF_FINDER_CHECKPOINT_VERSION &&
              h.n_radii > 0 && h.n_radii <= MAX_RADII;
  if (read) {
    saved = malloc(h.n_radii * sizeof(sif_real));
    read = saved && fread(saved, sizeof(sif_real), h.n_radii, f) == h.n_radii;
  }
  if (f)
    fclose(f);
  if (read)
    sif__finder_checkpoint_upgrade(&h);

  if (!read) {
    check_say(ch, SIF_LOG_LEVEL_ERROR, "run.checkpoint",
      "%s exists and is not an exodus checkpoint; move it, or name another "
      "checkpoint",
      p->checkpoint);
    free(saved);
    return;
  }

  /* What the configuration fixes on its own is compared now, so that a run
   * that would be refused is refused before its inputs are read; the rest
   * -- the grid, the tracers, a survey's box -- the finder compares once the
   * run has them. */
  char why[160] = "";
  const uint32_t n = p->finder.n_radii;
  sif_real* ladder = n ? malloc(n * sizeof(sif_real)) : NULL;
  if (ladder) {
    memcpy(ladder, p->finder.radii, n * sizeof(sif_real));
    qsort(ladder, n, sizeof(sif_real), descending);
  }
  const double factor = (double)sif__finder_search_factor(h.options);
  const exodus_seeds_t saved_seeds = (h.options & SIF_FINDER_SEEDS_MINIMA)
                                       ? EXODUS_SEEDS_MINIMA
                                       : EXODUS_SEEDS_CELLS;

  if ((h.is_survey != 0) != (p->mode == EXODUS_MODE_SURVEY))
    snprintf(
      why, sizeof why, "saved from a %s run", h.is_survey ? "survey" : "box");
  else if (h.n_radii != n)
    snprintf(
      why, sizeof why, "a ladder of %u radii (this one has %u)", h.n_radii, n);
  else if (h.threshold != (double)(sif_real)p->finder.threshold)
    snprintf(why, sizeof why, "threshold %.7g (this run's: %.7g)", h.threshold,
      p->finder.threshold);
  else if (h.overlap_fraction != (double)(sif_real)p->finder.overlap_fraction)
    snprintf(why, sizeof why, "overlap fraction %.7g (this run's: %.7g)",
      h.overlap_fraction, p->finder.overlap_fraction);
  else if (factor != p->finder.search_factor)
    snprintf(why, sizeof why, "search factor %g (this run's: %g)", factor,
      p->finder.search_factor);
  else if (saved_seeds != p->finder.seeds)
    snprintf(why, sizeof why, "seeds %s (this run's: %s)", SEEDS[saved_seeds],
      SEEDS[p->finder.seeds]);
  else if (refine_of(h.options) != p->finder.refine_centres)
    snprintf(why, sizeof why, "refine_centres %s (this run's: %s)",
      REFINE_MODES[refine_of(h.options)],
      REFINE_MODES[p->finder.refine_centres]);
  else if (h.smoothing != p->finder.smoothing)
    snprintf(why, sizeof why, "smoothing %g (this run's: %g)", h.smoothing,
      p->finder.smoothing);
  else if (((h.options & SIF_FINDER_EXTEND_REACH) != 0) !=
           p->finder.extend_reach)
    snprintf(why, sizeof why, "extend_reach %s (this run's: %s)",
      p->finder.extend_reach ? "false" : "true",
      p->finder.extend_reach ? "true" : "false");
  else if (overlap_rule_of(h.options) != p->finder.overlap_rule)
    snprintf(why, sizeof why, "overlap rule %s (this run's: %s)",
      OVERLAP_RULES[overlap_rule_of(h.options)], OVERLAP_RULES[p->finder.overlap_rule]);
  else if (((h.options & SIF_FINDER_LAGRANGIAN_OVERLAP) != 0) !=
           (p->finder.overlap_radius == EXODUS_OVERLAP_LAGRANGIAN))
    snprintf(why, sizeof why, "overlap_radius %s (this run's: %s)",
      OVERLAP_RADII[(h.options & SIF_FINDER_LAGRANGIAN_OVERLAP) != 0],
      OVERLAP_RADII[p->finder.overlap_radius]);
  else if (ordering_of(h.options) != p->finder.ordering)
    snprintf(why, sizeof why, "ordering %s (this run's: %s)",
      ORDERINGS[ordering_of(h.options)], ORDERINGS[p->finder.ordering]);
  else if (saved_deconvolution(h.options) != p->finder.deconvolution)
    snprintf(why, sizeof why, "window deconvolution %s (this run's: %s)",
      DECONVOLUTIONS[saved_deconvolution(h.options)],
      DECONVOLUTIONS[p->finder.deconvolution]);
  else if ((h.assignment & 0xffu) != (uint32_t)p->grid.assignment ||
           ((h.assignment >> 8) != 0) != p->grid.interlace)
    snprintf(why, sizeof why, "grid assigned with %s%s (this run's: %s%s)",
      saved_assignment(h.assignment), (h.assignment >> 8) ? ", interlaced" : "",
      ASSIGNMENTS[p->grid.assignment - SIF_ASSIGNMENT_NGP],
      p->grid.interlace ? ", interlaced" : "");
  for (uint32_t i = 0; !why[0] && ladder && i < n; i++) {
    if (saved[i] != ladder[i])
      snprintf(why, sizeof why,
        "radius %u of the ladder, largest first: %g (this run's: %g)", i,
        (double)saved[i], (double)ladder[i]);
  }
  free(ladder);
  free(saved);

  if (why[0])
    check_say(ch, SIF_LOG_LEVEL_ERROR, "run.checkpoint",
      "%s is not this run's: %s; delete it to start over, or name another "
      "checkpoint",
      p->checkpoint, why);
  else
    check_say(ch, SIF_LOG_LEVEL_WARNING, "run.checkpoint",
      "%s exists: the run resumes from it, with %u of %u rungs done and %llu "
      "voids; delete it to start over",
      p->checkpoint, h.next_rung, h.n_radii, (unsigned long long)h.n_voids);
}

/* The output: a directory that takes files, and nothing lost silently when
 * it already exists. */
/* That the directory @p path goes in takes files. */
static void check_dir_writable(
  checker_t* ch, const char* key, const char* path) {
  char* dir = strdup(path);
  if (!dir)
    return;
  char* slash = strrchr(dir, '/');
  if (!slash)
    strcpy(dir, ".");
  else if (slash == dir)
    slash[1] = '\0';
  else
    *slash = '\0';
  if (access(dir, W_OK) != 0)
    check_say(ch, SIF_LOG_LEVEL_ERROR, key, "cannot write into %s: %s", dir,
      strerror(errno));
  free(dir);
}

static void check_output(checker_t* ch, const exodus_params_t* p) {
  check_dir_writable(ch, "output.path", p->output.path);
  if (access(p->output.path, F_OK) == 0)
    check_say(ch, SIF_LOG_LEVEL_WARNING, "output.path",
      "%s exists, and will be replaced when the run completes", p->output.path);
}

void config_free(exodus_config_t* c) {
  if (!c)
    return;
  free(c->_radii);
  for (size_t i = 0; i < c->_n_strings; i++)
    free(c->_strings[i]);
  free(c->_strings);
  free((void*)c->_paths[0]);
  free((void*)c->_paths[1]);
  free(c->resolved);
  free(c->settings);
  memset(c, 0, sizeof *c);
}
