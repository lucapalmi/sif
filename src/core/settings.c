/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/core/settings.h"

#include "sif/utils/logger.h"

#include "core/settings_internal.h"
#include "core/threads_internal.h"
#include "utils/logger_internal.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define TAG "core.settings"

/* Fixed-size entries, so the table is one flat allocation and a lookup is a
 * linear scan over contiguous memory. There are a handful of settings, read a
 * handful of times per run; anything cleverer would be harder to reason about
 * for no measurable gain. */
#define KEY_CAP   64
#define VALUE_CAP 256
#define PATH_CAP  512
#if VALUE_CAP != SIF__SETTING_CAP
#  error "SIF__SETTING_CAP must be VALUE_CAP: callers size buffers from it"
#endif
#define LINE_CAP  512

#define INITIAL_CAPACITY 16

/* The largest number a numeric setting takes. Exact as a double and as a
 * uint64_t, so a value read as a count converts without overflow -- which
 * "1e30" or "inf" would not. */
#define NUMBER_MAX 1e15

/* --- the settings sif knows --- */

typedef enum {
  SETTING_PATH,   /* a directory, created on first use */
  SETTING_FLAG,   /* 1/0, true/false, yes/no, on/off */
  SETTING_NUMBER, /* a number no smaller than setting_def_t::min */
  SETTING_CHOICE, /* one of setting_def_t::choices, in any case */
} setting_kind_t;

/*
 * One setting: its name, what it holds, its default as it would be written in
 * the file, and the comment the file carries above it.
 *
 * The list is the single source of truth. Every key in it is in the table from
 * sif__settings_start() on, with its default, so the library reads a setting
 * without supplying one and no default lives at a call site; sif_setting_set()
 * refuses any key not in it, so a misspelt key is an error instead of a
 * setting nothing reads; and the file is written from it, so every setting is
 * listed there, documented, whether or not it was ever changed.
 */
typedef struct {
  const char* key;
  setting_kind_t kind;
  const char* fallback;
  double min;
  const char* doc;
  /* Set for each process, never saved: the file and sif_setting_save()
   * refuse it, the environment and sif_setting_set() do not. */
  bool session_only;
  /* SETTING_CHOICE: the values, NULL-terminated; a value reads as its index. */
  const char* const* choices;
} setting_def_t;

/* In the order of the SIF_LOG_LEVEL_* constants, so a name's index is its
 * level. */
static const char* const log_levels[] = {
  "trace", "debug", "info", "warning", "error", "none", NULL};

static const setting_def_t registry[] = {
  {"fft_wisdom_dir", SETTING_PATH, "$SIF_HOME/wisdoms", 0.0,
    "Where FFTW's tuned plans are kept between runs."},
  {"fft_tuning_max_gib", SETTING_NUMBER, SIF__FFT_TUNING_MAX_GIB_DEFAULT, 0.0,
    "Largest spectrum, in GiB, whose transforms are tuned; 0 never tunes."},
  {"cic_tile_particles", SETTING_NUMBER, SIF__CIC_TILE_PARTICLES_DEFAULT, 1.0,
    "Particles per tile of the CIC deposit's sort; bounds its scratch."},
  {"scratch_directory", SETTING_PATH, "$SIF_HOME/scratch", 0.0,
    "Where save_memory runs keep the grid they move out of memory: as large "
    "as the grid, read once per smoothing, so a fast filesystem with room."},
  {"pk_cache_directory", SETTING_PATH, "$SIF_HOME/pk_cache", 0.0,
    "Where pysif.wpow keeps the power spectra it computes."},
  {"pk_cache_enabled", SETTING_FLAG, "1", 0.0,
    "Cache pysif.wpow power spectra on disk."},
  {"cache_max_age_days", SETTING_NUMBER, "30", 1.0,
    "Days a cached power spectrum is kept unused; the default age of "
    "sif_clean()."},
  {"log_level", SETTING_CHOICE, "info", 0.0,
    "Least severe message logged: trace, debug, info, warning, error or none.",
    false, log_levels},
  /* "0" is no value a caller can give: it stands for unset, OpenMP's own
   * default, and is read only as the default (settings_apply()). */
  {"threads", SETTING_NUMBER, "0", 1.0,
    "Threads the library runs on; OpenMP's default when unset.", true, NULL},
};

#define N_REGISTRY (sizeof(registry) / sizeof(registry[0]))

/* Settings an earlier version had, and why they went: a file that still sets
 * one is told so, rather than that the key was never a setting. */
static const struct {
  const char* key;
  const char* why;
} retired[] = {
  {"cache_directory", "the grid cache was removed"},
  {"grid_cache_enabled", "the grid cache was removed"},
};

static const char* retired_why(const char* key) {
  for (size_t i = 0; i < sizeof(retired) / sizeof(retired[0]); i++)
    if (strcmp(retired[i].key, key) == 0)
      return retired[i].why;
  return NULL;
}

/* --- the table --- */

/*
 * Where a value comes from, lowest precedence first: a setting reads as its
 * highest layer that is set. The default is always set for a known key, so a
 * known key always reads as something.
 */
enum {
  LAYER_DEFAULT,
  LAYER_FILE,
  LAYER_ENV,
  LAYER_SESSION,
  N_LAYERS
};

/*
 * One value, stored twice.
 *
 * The raw text is what goes back to disk, so that "$HOME/.sif" stays portable
 * across machines and users; the expansion is what callers get, because
 * sif_setting_get() returns a borrowed pointer and has nowhere to expand into.
 * Keeping both is what lets the file round-trip without the reader ever seeing
 * an unexpanded path.
 */
typedef struct {
  bool set;
  uint32_t line; /* LAYER_FILE: the line it was read from, 0 if set since */
  char raw[VALUE_CAP];
  char value[VALUE_CAP];
  /* The first variable `raw` names that the environment does not set, or
   * empty. It expands to nothing, as in a shell, and the typed readers refuse
   * the value: "$TMPDIR/sif" on a node without TMPDIR is "/sif". */
  char unset_var[KEY_CAP];
  /* `raw` or its expansion did not fit, and `value` holds a prefix of it. The
   * typed readers refuse it like an unset variable: a truncated path names
   * another directory. */
  bool truncated;
} layer_t;

typedef struct {
  char key[KEY_CAP];
  const setting_def_t* def; /* NULL for a key this version does not know */
  bool warned;              /* a malformed value has been reported */
  /* A line sif commented out in the file -- a retired key, or one set for
   * each process only -- kept as found and written back commented out. Its
   * raw value is in the file layer; it is never read. */
  bool disabled;
  layer_t layers[N_LAYERS];
} entry_t;

/* The known keys come first, in registry order, then whatever unknown keys
 * the file held -- kept so that saving does not drop what a newer sif wrote.
 * The table grows only while the file is read, never after, so the pointers
 * sif_setting_get() hands out never move. */
static entry_t* settings = NULL;
static uint32_t settings_count = 0;
static uint32_t settings_capacity = 0;
static char settings_filepath[PATH_CAP] = {0};
static char settings_root[PATH_CAP] = {0};

/* Whether the file differs from what the table would write. Saving is skipped
 * otherwise, so a read-only run never rewrites the file -- which also keeps a
 * job array of hundreds of ranks from all racing to save the same unchanged
 * table. */
static bool settings_modified = false;

/* Guards loading and releasing the table, which happen on first use from
 * whichever thread gets there first. What a failed load returned is kept until
 * sif__settings_stop(), so a later use gets the same status rather than a
 * second attempt and a second report. */
static pthread_mutex_t settings_lock = PTHREAD_MUTEX_INITIALIZER;
static int settings_status = SIF_OK;

/* --- string helpers --- */

/* Trims in place at the tail and by returning a later pointer at the head, so
 * the caller keeps ownership of the original buffer. */
static char* trim_whitespace(char* str) {
  while (isspace((unsigned char)*str))
    str++;
  if (*str == 0)
    return str;

  char* end = str + strlen(str) - 1;
  while (end > str && isspace((unsigned char)*end))
    end--;
  end[1] = '\0';

  return str;
}

/* Copies into a fixed field, reporting truncation rather than letting a
 * half-written path through: a truncated directory still names something the
 * run would happily write into. */
static void copy_bounded(char* dst, size_t cap, const char* src) {
  size_t len = strlen(src);
  if (len >= cap) {
    SIF_LOG_WARNING(
      TAG, "%zu-character entry truncated to %zu", len, cap - 1);
    len = cap - 1;
  }
  memcpy(dst, src, len);
  dst[len] = '\0';
}

/*
 * Substitutes $VAR and ${VAR} from the environment, and $SIF_HOME with the
 * directory holding the settings file whether or not the environment sets it.
 *
 * Expansion happens once, when the value is loaded or set, so a setting
 * resolves against the environment of the process that reads it and not
 * against whatever it becomes later -- the alternative would have the same key
 * mean different things at different points in one run.
 *
 * An unset variable expands to nothing, as in a shell, and the first one is
 * named in @p unset_var for the readers to refuse. Output is truncated to fit,
 * and the return says so: the readers refuse that too.
 */
static bool expand_env_vars(
  const char* src, char* out, size_t cap, char* unset_var) {
  size_t len = 0;
  unset_var[0] = '\0';

  while (*src && len + 1 < cap) {
    if (*src != '$') {
      out[len++] = *src++;
      continue;
    }

    src++;
    const bool braced = (*src == '{');
    if (braced)
      src++;

    char name[KEY_CAP];
    size_t n = 0;
    while (*src && (isalnum((unsigned char)*src) || *src == '_') &&
           n + 1 < sizeof(name)) {
      name[n++] = *src++;
    }
    name[n] = '\0';

    if (braced && *src == '}')
      src++;

    /* A '$' with no name behind it is far more likely a literal than a
     * mistake, so it is passed through untouched. */
    if (n == 0) {
      out[len++] = '$';
      if (braced && len + 1 < cap)
        out[len++] = '{';
      continue;
    }

    /* $SIF_HOME is always the directory the settings were loaded from, which
     * is SIF_HOME itself when that is set and not empty -- and something
     * usable when it is empty, where getenv() would give "/scratch". */
    const char* value =
      strcmp(name, "SIF_HOME") == 0 ? settings_root : getenv(name);
    if (!value) {
      if (unset_var[0] == '\0')
        copy_bounded(unset_var, KEY_CAP, name);
      continue;
    }

    while (*value && len + 1 < cap)
      out[len++] = *value++;
    if (*value) {
      out[len] = '\0';
      return true;
    }
  }

  out[len] = '\0';
  return *src != '\0';
}

static void layer_store(layer_t* l, const char* raw, uint32_t line) {
  l->set = true;
  l->line = line;
  copy_bounded(l->raw, VALUE_CAP, raw);
  l->truncated = strlen(raw) >= VALUE_CAP;
  if (expand_env_vars(raw, l->value, VALUE_CAP, l->unset_var))
    l->truncated = true;
}

/* --- lookup --- */

static const setting_def_t* registry_find(const char* key) {
  for (size_t i = 0; i < N_REGISTRY; i++)
    if (strcmp(registry[i].key, key) == 0)
      return &registry[i];
  return NULL;
}

static entry_t* settings_find(const char* key) {
  for (uint32_t i = 0; i < settings_count; i++)
    if (strcmp(settings[i].key, key) == 0)
      return &settings[i];
  return NULL;
}

/* The layer a setting reads as, and which one that is. */
static const layer_t* entry_effective(const entry_t* e, int* which) {
  for (int l = N_LAYERS - 1; l >= 0; l--) {
    if (e->layers[l].set) {
      if (which)
        *which = l;
      return &e->layers[l];
    }
  }
  return NULL;
}

/* The environment variable that overrides @p key: SIF_ and the key in upper
 * case, SIF_FFT_TUNING_MAX_GIB for fft_tuning_max_gib. */
static void env_name(const char* key, char* out, size_t cap) {
  size_t n = (size_t)snprintf(out, cap, "SIF_%s", key);
  for (size_t i = 4; i < n && i < cap; i++)
    out[i] = (char)toupper((unsigned char)out[i]);
}

/*
 * Where the value a setting reads as came from, as the head of a log line:
 * the file and line, the variable, or what it is otherwise. Messages about a
 * value start here, so they point at the place to fix it.
 */
static void describe_origin(
  const entry_t* e, int which, char* out, size_t cap) {
  switch (which) {
  case LAYER_SESSION:
    snprintf(out, cap, "%s (set for this process)", e->key);
    break;
  case LAYER_ENV: {
    char var[KEY_CAP + 4];
    env_name(e->key, var, sizeof(var));
    snprintf(out, cap, "%s", var);
    break;
  }
  case LAYER_FILE:
    if (e->layers[LAYER_FILE].line)
      snprintf(out, cap, "%s:%u: %s", settings_filepath,
        e->layers[LAYER_FILE].line, e->key);
    else
      snprintf(out, cap, "%s (set for %s)", e->key, settings_filepath);
    break;
  default:
    snprintf(out, cap, "%s (default)", e->key);
  }
}

/* --- validation --- */

static bool parse_flag(const char* s, bool* out) {
  static const char* yes[] = {"1", "true", "yes", "on"};
  static const char* no[] = {"0", "false", "no", "off"};
  for (size_t i = 0; i < 4; i++) {
    if (strcasecmp(s, yes[i]) == 0) {
      *out = true;
      return true;
    }
    if (strcasecmp(s, no[i]) == 0) {
      *out = false;
      return true;
    }
  }
  return false;
}

static bool parse_number(const char* s, double min, double* out) {
  char* end = NULL;
  errno = 0;
  const double v = strtod(s, &end);
  /* The range test also turns away NaN, and with NUMBER_MAX infinity. */
  if (end == s || errno != 0 || !(v >= min && v <= NUMBER_MAX))
    return false;
  while (isspace((unsigned char)*end))
    end++;
  if (*end != '\0')
    return false;
  *out = v;
  return true;
}

/* The index of @p s among @p choices, any case; -1 if it is none of them. */
static int parse_choice(const char* const* choices, const char* s) {
  for (int i = 0; choices[i]; i++)
    if (strcasecmp(s, choices[i]) == 0)
      return i;
  return -1;
}

/* What a value of this kind has to be, for the messages that refuse one. */
static void describe_expected(
  const setting_def_t* def, char* out, size_t cap) {
  switch (def->kind) {
  case SETTING_CHOICE: {
    size_t len = (size_t)snprintf(out, cap, "one of ");
    for (int i = 0; def->choices[i] && len < cap; i++)
      len += (size_t)snprintf(out + len, cap - len, "%s%s", i ? ", " : "",
        def->choices[i]);
    break;
  }
  case SETTING_FLAG:
    snprintf(out, cap, "1/0, true/false, yes/no or on/off");
    break;
  case SETTING_NUMBER:
    snprintf(out, cap, "a number from %g to %g", def->min, NUMBER_MAX);
    break;
  default:
    snprintf(out, cap, "a directory");
  }
}

/* Whether @p value is one @p def can hold. Paths are checked when they are
 * read, since an unset variable may well be set in the process that does. */
static bool value_valid(const setting_def_t* def, const char* value) {
  double d;
  bool b;
  switch (def->kind) {
  case SETTING_CHOICE:
    return parse_choice(def->choices, value) >= 0;
  case SETTING_FLAG:
    return parse_flag(value, &b);
  case SETTING_NUMBER:
    return parse_number(value, def->min, &d);
  default:
    return value[0] != '\0';
  }
}

/* --- file --- */

/*
 * Writes the table out through a temporary file and a rename.
 *
 * A job array pointed at one $HOME has every rank finalising at once, into a
 * file the others may still be reading. Rename is atomic within a filesystem,
 * so each reader sees one complete table or the other, never a half-written
 * one; the pid in the temporary name keeps the ranks from colliding before
 * they get there.
 *
 * Only what the file itself said, or a persistent sif_setting_set(), is
 * written as a value; a setting at its default is written commented out, so a
 * later sif that changes the default is not held to the old one.
 */
static int settings_save(void) {
  if (!settings || settings_filepath[0] == '\0' || !settings_modified)
    return SIF_OK;

  /* Created here rather than at load, so that a process that only reads its
   * settings leaves nothing behind. */
  if (sif__ensure_dir(settings_root) != SIF_OK)
    return SIF_ERR_IO;

  char tmp_path[PATH_CAP + 32];
  int written = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld",
    settings_filepath, (long)getpid());
  if (written < 0 || (size_t)written >= sizeof(tmp_path)) {
    SIF_LOG_WARNING(TAG, "%s: not saved: path too long", settings_filepath);
    return SIF_ERR_INVALID;
  }

  FILE* f = fopen(tmp_path, "w");
  if (!f) {
    SIF_LOG_WARNING(
      TAG, "%s: cannot open for writing: %s", tmp_path, strerror(errno));
    return SIF_ERR_IO;
  }

  fprintf(f,
    "# sif settings, one `key = value` per line. A commented-out key is at its\n"
    "# default. Values may use $VAR and ${VAR}, expanded when sif starts, and\n"
    "# $SIF_HOME, the directory holding this file. Each setting can also be\n"
    "# given for one process by the environment variable SIF_<KEY>, e.g.\n"
    "# SIF_FFT_TUNING_MAX_GIB=0, which takes precedence over this file.\n");

  for (uint32_t i = 0; i < settings_count; i++) {
    const entry_t* e = &settings[i];
    if (!e->def || e->def->session_only)
      continue;
    fprintf(f, "\n# %s\n", e->def->doc);
    if (e->layers[LAYER_FILE].set)
      fprintf(f, "%s = %s\n", e->key, e->layers[LAYER_FILE].raw);
    else
      fprintf(f, "# %s = %s\n", e->key, e->def->fallback);
  }

  bool header = false;
  for (uint32_t i = 0; i < settings_count; i++) {
    const entry_t* e = &settings[i];
    if (e->def || e->disabled)
      continue;
    if (!header) {
      fprintf(f, "\n# Not settings of this version of sif, kept as found.\n");
      header = true;
    }
    fprintf(f, "%s = %s\n", e->key, e->layers[LAYER_FILE].raw);
  }

  header = false;
  for (uint32_t i = 0; i < settings_count; i++) {
    const entry_t* e = &settings[i];
    if (!e->disabled)
      continue;
    if (!header) {
      fprintf(f, "\n# Commented out by sif: no longer settings, or set for "
        "each process only.\n");
      header = true;
    }
    const char* why = retired_why(e->key);
    char var[KEY_CAP + 4];
    env_name(e->key, var, sizeof(var));
    if (why)
      fprintf(f, "# %s = %s  # no longer a setting: %s\n", e->key,
        e->layers[LAYER_FILE].raw, why);
    else
      fprintf(f, "# %s = %s  # for each process: %s or sif_setting_set()\n",
        e->key, e->layers[LAYER_FILE].raw, var);
  }

  /* Check the writes before the rename. A full disk or an exceeded quota
   * fails at fclose(), and renaming regardless would replace a good table
   * with a truncated one -- the exact failure the rename exists to prevent. */
  bool ok = (ferror(f) == 0);
  if (fclose(f) != 0)
    ok = false;

  if (ok && rename(tmp_path, settings_filepath) == 0) {
    SIF_LOG_DEBUG(TAG, "%s: saved", settings_filepath);
    settings_modified = false;
    return SIF_OK;
  }
  SIF_LOG_WARNING(TAG, "%s: not saved", settings_filepath);
  remove(tmp_path);
  return SIF_ERR_IO;
}

/* Lines settings_load() commented out, which the file is rewritten for as
 * soon as it has been read. */
static bool settings_disabled_new = false;

/* A line that cannot apply to any process, kept commented out: a retired key
 * or one set for each process only. */
static void settings_disable(const char* key, const char* raw, uint32_t line) {
  if (settings_count == settings_capacity) {
    const uint32_t grown_cap = settings_capacity * 2;
    entry_t* grown = realloc(settings, grown_cap * sizeof(entry_t));
    if (!grown) {
      SIF_LOG_WARNING(TAG, "%s:%u: %s: dropped: out of memory",
        settings_filepath, line, key);
      return;
    }
    settings = grown;
    settings_capacity = grown_cap;
  }
  entry_t* e = &settings[settings_count++];
  memset(e, 0, sizeof(*e));
  copy_bounded(e->key, KEY_CAP, key);
  e->disabled = true;
  layer_store(&e->layers[LAYER_FILE], raw, line);
}

static void describe_unknown(
  const char* key, const char* aside, char* reason, size_t cap);

/*
 * A line of the file, into the file layer of its key. Unknown keys get an
 * entry of their own, which is the only way the table grows. @p commented is
 * a line behind a '#', which matters only if sif commented it out itself.
 */
static void settings_load_line(
  const char* key, const char* raw, uint32_t line, bool commented) {
  const setting_def_t* def = registry_find(key);
  const char* retired = def ? NULL : retired_why(key);
  const bool session = def && def->session_only;

  if (retired || session) {
    if (!commented) {
      if (retired) {
        SIF_LOG_WARNING(TAG,
          "%s:%u: %s: no longer a setting (%s); commented out",
          settings_filepath, line, key, retired);
      } else {
        char var[KEY_CAP + 4];
        env_name(key, var, sizeof(var));
        SIF_LOG_WARNING(TAG, "%s:%u: %s: set for each process, not in the "
          "file; commented out. Use %s or sif_setting_set()",
          settings_filepath, line, key, var);
      }
      settings_disabled_new = true;
    }
    settings_disable(key, raw, line);
    return;
  }
  if (commented)
    return;

  entry_t* e = settings_find(key);
  if (!e) {
    char why[512];
    describe_unknown(key, " (kept, not used)", why, sizeof(why));
    SIF_LOG_WARNING(TAG, "%s:%u: %s: %s", settings_filepath, line, key, why);

    if (settings_count == settings_capacity) {
      const uint32_t grown_cap = settings_capacity * 2;
      entry_t* grown = realloc(settings, grown_cap * sizeof(entry_t));
      if (!grown) {
        /* Loading goes on without it, so not an ERROR. */
        SIF_LOG_WARNING(TAG, "%s:%u: %s: dropped: out of memory",
          settings_filepath, line, key);
        return;
      }
      settings = grown;
      settings_capacity = grown_cap;
    }
    e = &settings[settings_count++];
    memset(e, 0, sizeof(*e));
    copy_bounded(e->key, KEY_CAP, key);
  }

  layer_store(&e->layers[LAYER_FILE], raw, line);
}

/* Returns whether the file exists -- or exists and must not be written. */
static bool settings_load(void) {
  FILE* f = settings_filepath[0] ? fopen(settings_filepath, "r") : NULL;
  if (!f && settings_filepath[0] && errno != ENOENT) {
    /* There, but not ours to read: saving would replace it with the defaults
     * and lose whatever it holds. */
    SIF_LOG_WARNING(TAG,
      "%s: cannot read (%s); running on defaults, and nothing will be saved "
      "to it",
      settings_filepath, strerror(errno));
    settings_filepath[0] = '\0';
    return true;
  }
  if (!f)
    return false;

  char line[LINE_CAP];
  uint32_t lineno = 0;
  /* Lines skipped as malformed: counted, and reported once each with the
   * first, so that a file that is not a settings file at all does not
   * produce a warning per line. */
  uint32_t n_long = 0, first_long = 0, n_no_eq = 0, first_no_eq = 0;
  while (fgets(line, sizeof(line), f)) {
    lineno++;
    /* An over-long line comes back in pieces, and the tail of one would
     * parse as an entry of its own -- so discard it whole. Reaching EOF
     * without a newline is the ordinary last line, not an over-long one. */
    if (!strchr(line, '\n') && !feof(f)) {
      if (n_long++ == 0)
        first_long = lineno;
      int c;
      while ((c = fgetc(f)) != EOF && c != '\n') {
      }
      continue;
    }

    char* trimmed = trim_whitespace(line);
    bool commented = false;
    if (trimmed[0] == '#') {
      /* A comment, unless it is a line sif commented out itself:
       * "# key = value  # why". Those are read back, so that saving keeps
       * them; settings_load_line() drops every other. */
      trimmed = trim_whitespace(trimmed + 1);
      char* note = strstr(trimmed, "  #");
      if (note)
        *note = '\0';
      commented = true;
    }
    if (trimmed[0] == '\0' || trimmed[0] == '#' || trimmed[0] == ';')
      continue;

    char* eq = strchr(trimmed, '=');
    if (!eq) {
      if (!commented && n_no_eq++ == 0)
        first_no_eq = lineno;
      continue;
    }

    *eq = '\0';
    char* key = trim_whitespace(trimmed);
    char* val = trim_whitespace(eq + 1);
    if (key[0] != '\0')
      settings_load_line(key, val, lineno, commented);
  }
  fclose(f);
  if (n_long)
    SIF_LOG_WARNING(TAG,
      "%s:%u: longer than %d characters (ignored, with %u more such line%s)",
      settings_filepath, first_long, LINE_CAP - 1, n_long - 1,
      n_long == 2 ? "" : "s");
  if (n_no_eq)
    SIF_LOG_WARNING(TAG, "%s:%u: no '=' (ignored, with %u more such line%s)",
      settings_filepath, first_no_eq, n_no_eq - 1, n_no_eq == 2 ? "" : "s");
  SIF_LOG_DEBUG(TAG, "%s: loaded", settings_filepath);
  return true;
}

/* --- lifetime --- */

/*
 * The directory everything sif persists hangs off, into @p out: SIF_HOME, or
 * $HOME/.sif. HOME is absent on some batch nodes; /tmp keeps the run working,
 * at the price of a table that does not survive it. Made absolute, so that
 * what $SIF_HOME expands to does not move when the process changes directory:
 * a relative SIF_HOME is resolved once, here. Not created: saving does that.
 */
static int settings_root_resolve(char* out, size_t cap) {
  const char* sif_home = getenv("SIF_HOME");
  const char* home = getenv("HOME");
  int written;
  if (sif_home && sif_home[0]) {
    written = snprintf(out, cap, "%s", sif_home);
  } else if (home) {
    written = snprintf(out, cap, "%s/.sif", home);
  } else {
    written = snprintf(out, cap, "/tmp/.sif");
    SIF_LOG_WARNING(TAG, "HOME: not set; settings, cache and wisdom go "
      "to %s, which may not outlive the job", out);
  }
  if (written < 0 || (size_t)written >= cap) {
    SIF_LOG_ERROR(TAG, "%s: settings directory longer than %zu characters",
      out, cap - 1);
    return SIF_ERR_INVALID;
  }

  char resolved[PATH_MAX];
  if (realpath(out, resolved)) {
    if (strlen(resolved) < cap)
      snprintf(out, cap, "%s", resolved);
  } else if (out[0] != '/') {
    /* Not there yet, so realpath() cannot help: anchor it to where the
     * process is now. */
    char cwd[PATH_MAX];
    if (getcwd(cwd, sizeof(cwd))) {
      char joined[PATH_MAX];
      written = snprintf(joined, sizeof(joined), "%s/%s", cwd, out);
      if (written < 0 || (size_t)written >= cap) {
        SIF_LOG_ERROR(TAG, "%s/%s: settings directory longer than %zu "
          "characters", cwd, out, cap - 1);
        return SIF_ERR_INVALID;
      }
      snprintf(out, cap, "%s", joined);
    }
  }
  return SIF_OK;
}

static void settings_apply(entry_t* e);

/* The load itself, under settings_lock. */
static int settings_start_locked(void) {
  /* Everything below may log, and a first message would otherwise have the
   * logger load the settings, under the lock this thread holds. */
  sif__log_level_settle();

  char root_dir[PATH_CAP];
  const int status = settings_root_resolve(root_dir, sizeof(root_dir));
  if (status != SIF_OK)
    return status;
  copy_bounded(settings_root, sizeof(settings_root), root_dir);

  int written = snprintf(
    settings_filepath, sizeof(settings_filepath), "%s/config", root_dir);
  if (written < 0 || (size_t)written >= sizeof(settings_filepath)) {
    SIF_LOG_WARNING(TAG, "%s/config: path too long: settings will not "
      "persist", root_dir);
    settings_filepath[0] = '\0';
  }

  settings_count = 0;
  settings_capacity = INITIAL_CAPACITY > N_REGISTRY ? INITIAL_CAPACITY
                                                    : (uint32_t)N_REGISTRY;
  settings = calloc(settings_capacity, sizeof(entry_t));
  if (!settings) {
    SIF_LOG_ERROR(TAG, "failed to allocate the settings table");
    settings_capacity = 0;
    settings_filepath[0] = '\0';
    settings_root[0] = '\0';
    return SIF_ERR_ALLOC;
  }

  /* The defaults and the environment are fixed for the process, so both are
   * resolved now, against the environment the process started with. */
  for (size_t i = 0; i < N_REGISTRY; i++) {
    entry_t* e = &settings[settings_count++];
    copy_bounded(e->key, KEY_CAP, registry[i].key);
    e->def = &registry[i];
    layer_store(&e->layers[LAYER_DEFAULT], registry[i].fallback, 0);

    char var[KEY_CAP + 4];
    env_name(e->key, var, sizeof(var));
    const char* env = getenv(var);
    if (env) {
      layer_store(&e->layers[LAYER_ENV], env, 0);
      SIF_LOG_DEBUG(TAG, "%s: %s = %s", var, e->key, env);
    }
  }
  for (size_t i = 0; i < sizeof(retired) / sizeof(retired[0]); i++) {
    char var[KEY_CAP + 4];
    env_name(retired[i].key, var, sizeof(var));
    if (getenv(var))
      SIF_LOG_WARNING(TAG, "%s: no longer a setting (%s), ignored. Unset it",
        var, retired[i].why);
  }

  /* A first run writes the file, so that there is one listing every setting
   * for the user to edit. Loading an existing one is not a modification:
   * without this the first finalise would rewrite the file just read. */
  settings_disabled_new = false;
  settings_modified = !settings_load();

  /* Lines just commented out are written now, not at the next save: until
   * then every process would warn about them again. */
  if (settings_disabled_new) {
    settings_modified = true;
    (void)settings_save();
  }

  for (uint32_t i = 0; i < settings_count; i++)
    settings_apply(&settings[i]);
  return SIF_OK;
}

/*
 * The table, loaded if it is not, for a caller holding settings_lock. Every
 * access to the table goes through it under the lock: a check that the table
 * is there made before taking the lock says nothing once another thread's
 * sif_system_finalise() or reload has run in between.
 */
static int settings_ensure_locked(void) {
  if (!settings && settings_status == SIF_OK) {
    /* Loading logs, and the logger refuses a parallel region: the first use
     * of a setting has to come from serial code. */
    SIF_ASSERT(!sif__threads_in_parallel() && "settings first used in a "
      "parallel region");
    settings_status = settings_start_locked();
  }
  return settings_status;
}

int sif__settings_start(void) {
  pthread_mutex_lock(&settings_lock);
  const int status = settings_ensure_locked();
  pthread_mutex_unlock(&settings_lock);
  return status;
}

void sif__settings_stop(void) {
  pthread_mutex_lock(&settings_lock);
  (void)settings_save(); /* reported; the table goes regardless */

  free(settings);
  settings = NULL;
  settings_count = 0;
  settings_capacity = 0;
  settings_filepath[0] = '\0';
  settings_root[0] = '\0';
  settings_modified = false;
  settings_status = SIF_OK;
  pthread_mutex_unlock(&settings_lock);

  /* The log level this table set goes with it: the next message reads it
   * again. */
  sif__log_level_unsettle();
}

int sif_settings_reload(void) {
  /* What this process set survives: the reload is of the file and the
   * environment. Kept by key, in registry order, which the table starts
   * with. */
  layer_t session[N_REGISTRY];
  memset(session, 0, sizeof(session));

  pthread_mutex_lock(&settings_lock);
  SIF_ASSERT(!sif__threads_in_parallel() && "settings reloaded in a parallel "
    "region");
  for (size_t i = 0; settings && i < N_REGISTRY && i < settings_count; i++)
    session[i] = settings[i].layers[LAYER_SESSION];

  /* Not saved first: whatever sif_setting_save() stored is in the file
   * already, and a process that only read its settings writes nothing. */
  free(settings);
  settings = NULL;
  settings_count = 0;
  settings_capacity = 0;
  settings_modified = false;
  settings_status = settings_start_locked();

  if (settings_status == SIF_OK) {
    for (size_t i = 0; i < N_REGISTRY; i++) {
      if (!session[i].set)
        continue;
      settings[i].layers[LAYER_SESSION] = session[i];
      settings_apply(&settings[i]);
    }
    SIF_LOG_DEBUG(TAG, "%s: reloaded", settings_filepath[0]
                                          ? settings_filepath
                                          : "settings");
  }
  const int status = settings_status;
  pthread_mutex_unlock(&settings_lock);
  return status;
}

/* --- public accessors --- */

/*
 * Why @p value is no value for @p def, into @p reason; 0 if it is one. The
 * one place a write is judged, for sif_setting_check() and the writers.
 */
static int value_problem(
  const setting_def_t* def, const char* value, char* reason, size_t cap) {
  /* The file format is one `key = value` per line with no escaping. */
  if (strchr(value, '\n')) {
    snprintf(reason, cap,
      "value contains a newline, which the config file cannot hold");
    return 1;
  }
  if (strlen(value) >= VALUE_CAP) {
    snprintf(
      reason, cap, "%zu characters (at most %d)", strlen(value), VALUE_CAP - 1);
    return 1;
  }

  /* Expanded first: a number may well be given as "$SLURM_CPUS". A path with
   * an unset variable is let through, for the process that sets it. */
  char expanded[VALUE_CAP];
  char unset[KEY_CAP];
  expand_env_vars(value, expanded, sizeof(expanded), unset);
  const char* checked = def->kind == SETTING_PATH ? value : expanded;
  if (!value_valid(def, checked)) {
    char expected[64];
    describe_expected(def, expected, sizeof(expected));
    snprintf(reason, cap, "'%s' (expected %s)", value, expected);
    return 1;
  }
  return 0;
}

/*
 * How many single-character edits -- insertions, deletions, substitutions and
 * swaps of neighbours -- turn @p a into @p b, ignoring case and taking '-' for
 * '_'; the optimal string alignment distance. Keys are short, so the full
 * table is cheap.
 */
static size_t key_distance(const char* a, const char* b) {
  size_t na = strlen(a), nb = strlen(b);
  if (na >= KEY_CAP)
    na = KEY_CAP - 1;
  if (nb >= KEY_CAP)
    nb = KEY_CAP - 1;
  char ca[KEY_CAP], cb[KEY_CAP];
  for (size_t i = 0; i < na; i++)
    ca[i] = a[i] == '-' ? '_' : (char)tolower((unsigned char)a[i]);
  for (size_t j = 0; j < nb; j++)
    cb[j] = b[j] == '-' ? '_' : (char)tolower((unsigned char)b[j]);

  size_t dist[KEY_CAP + 1][KEY_CAP + 1];
  for (size_t i = 0; i <= na; i++)
    dist[i][0] = i;
  for (size_t j = 0; j <= nb; j++)
    dist[0][j] = j;
  for (size_t i = 1; i <= na; i++) {
    for (size_t j = 1; j <= nb; j++) {
      const size_t cost = ca[i - 1] == cb[j - 1] ? 0 : 1;
      size_t best = dist[i - 1][j] + 1;
      if (dist[i][j - 1] + 1 < best)
        best = dist[i][j - 1] + 1;
      if (dist[i - 1][j - 1] + cost < best)
        best = dist[i - 1][j - 1] + cost;
      if (i > 1 && j > 1 && ca[i - 1] == cb[j - 2] && ca[i - 2] == cb[j - 1] &&
          dist[i - 2][j - 2] + 1 < best)
        best = dist[i - 2][j - 2] + 1;
      dist[i][j] = best;
    }
  }
  return dist[na][nb];
}

/*
 * Why @p key, which the registry does not hold, is refused, into @p reason:
 * a retired key says why it went; otherwise the known keys closest to it, as
 * git suggests commands -- within a third of its length in edits, or starting
 * with it -- or, with none close, all of them. @p aside follows "not a
 * setting".
 */
static void describe_unknown(
  const char* key, const char* aside, char* reason, size_t cap) {
  const char* why = retired_why(key);
  if (why) {
    snprintf(reason, cap, "no longer a setting (%s)", why);
    return;
  }

  const size_t n = strlen(key);
  const size_t near = n / 3 > 1 ? n / 3 : 1;
  size_t best = (size_t)-1;
  for (size_t i = 0; i < N_REGISTRY; i++) {
    const size_t d = key_distance(key, registry[i].key);
    if (d < best)
      best = d;
  }
  bool close[N_REGISTRY];
  size_t n_close = 0;
  for (size_t i = 0; i < N_REGISTRY; i++) {
    const bool prefix = n >= 3 && strncasecmp(registry[i].key, key, n) == 0;
    close[i] = (best <= near && key_distance(key, registry[i].key) == best) ||
               prefix;
    n_close += close[i];
  }

  size_t len;
  if (n_close > 0) {
    len = (size_t)snprintf(
      reason, cap, "not a setting%s; did you mean ", aside);
    size_t k = 0;
    for (size_t i = 0; i < N_REGISTRY && len < cap; i++) {
      if (!close[i])
        continue;
      const char* sep = k == 0 ? "" : (k + 1 == n_close ? " or " : ", ");
      len += (size_t)snprintf(
        reason + len, cap - len, "%s%s", sep, registry[i].key);
      k++;
    }
    if (len < cap)
      snprintf(reason + len, cap - len, "?");
    return;
  }

  len = (size_t)snprintf(reason, cap, "not a setting%s; known: ", aside);
  for (size_t i = 0; i < N_REGISTRY && len < cap; i++)
    len += (size_t)snprintf(
      reason + len, cap - len, "%s%s", i ? ", " : "", registry[i].key);
}

int sif_setting_check(
  const char* key, const char* value, char* reason, size_t reason_size) {
  char local[512];
  char* why = reason && reason_size ? reason : local;
  const size_t cap = reason && reason_size ? reason_size : sizeof(local);

  if (!key || !value) {
    snprintf(why, cap, "%s: NULL", !key ? "key" : "value");
    return SIF_ERR_INVALID;
  }
  const setting_def_t* def = registry_find(key);
  if (!def) {
    describe_unknown(key, "", why, cap);
    return SIF_ERR_INVALID;
  }
  if (value_problem(def, value, why, cap))
    return SIF_ERR_INVALID;
  why[0] = '\0';
  return SIF_OK;
}

/*
 * What sif_setting_set() and sif_setting_save() share: the checks, which
 * refuse a write the table could not use, and the entry to write into.
 * @p value is NULL only when an override is being cleared. Under
 * settings_lock.
 */
static int setting_write_check(
  const char* fn, const char* key, const char* value, entry_t** out) {
  if (!key) {
    SIF_LOG_ERROR(TAG, "%s: key: NULL", fn);
    return SIF_ERR_INVALID;
  }

  const int status = settings_ensure_locked();
  if (status != SIF_OK)
    return status;

  entry_t* e = settings_find(key);
  char reason[512];
  if (!e || !e->def) {
    describe_unknown(key, "", reason, sizeof(reason));
    SIF_LOG_ERROR(TAG, "%s: %s", key, reason);
    return SIF_ERR_INVALID;
  }

  if (value && value_problem(e->def, value, reason, sizeof(reason))) {
    SIF_LOG_ERROR(TAG, "%s: not stored: %s", key, reason);
    return SIF_ERR_INVALID;
  }

  *out = e;
  return SIF_OK;
}

int sif_setting_set(const char* key, const char* value) {
  pthread_mutex_lock(&settings_lock);
  entry_t* e = NULL;
  const int status = setting_write_check("sif_setting_set", key, value, &e);
  if (status == SIF_OK) {
    if (value)
      layer_store(&e->layers[LAYER_SESSION], value, 0);
    else
      memset(&e->layers[LAYER_SESSION], 0, sizeof(layer_t));
    e->warned = false;
    settings_apply(e);
  }
  pthread_mutex_unlock(&settings_lock);
  return status;
}

static int setting_save_locked(const char* key, const char* value);

int sif_setting_save(const char* key, const char* value) {
  if (!value) {
    SIF_LOG_ERROR(TAG, "%s: value: NULL", key ? key : "(NULL key)");
    return SIF_ERR_INVALID;
  }
  pthread_mutex_lock(&settings_lock);
  const int status = setting_save_locked(key, value);
  pthread_mutex_unlock(&settings_lock);
  return status;
}

/* sif_setting_save() itself, under settings_lock. */
static int setting_save_locked(const char* key, const char* value) {
  entry_t* e = NULL;
  int status = setting_write_check("sif_setting_save", key, value, &e);
  if (status != SIF_OK)
    return status;
  if (e->def->session_only) {
    SIF_LOG_ERROR(TAG, "%s: not saved: set for each process only, with "
      "sif_setting_set()", key);
    return SIF_ERR_INVALID;
  }

  if (settings_filepath[0] == '\0')
    SIF_LOG_WARNING(TAG,
      "%s: set for this process only: there is no settings file to save it to",
      key);

  layer_t* file = &e->layers[LAYER_FILE];
  if (!file->set || strcmp(file->raw, value) != 0) {
    layer_store(file, value, 0);
    settings_modified = true;
  }
  e->warned = false;

  /* Saved, but not what this process reads: say so, or the save looks like
   * it did nothing. */
  int which;
  entry_effective(e, &which);
  if (which == LAYER_SESSION) {
    SIF_LOG_WARNING(TAG,
      "%s: saved, but the value set for this process takes precedence", key);
  } else if (which == LAYER_ENV) {
    char var[KEY_CAP + 4];
    env_name(key, var, sizeof(var));
    SIF_LOG_WARNING(
      TAG, "%s: saved, but %s takes precedence in this process", key,
      var);
  }
  settings_apply(e);

  /* Written now: nothing else is sure to write it, a process need not call
   * sif_system_finalise(). */
  return settings_save();
}

const char* sif_setting_get(const char* key, const char* fallback) {
  if (!key)
    return fallback;
  pthread_mutex_lock(&settings_lock);
  const char* result = fallback;
  if (settings_ensure_locked() == SIF_OK) {
    /* An unknown key the file held is kept for saving, not for reading. */
    const entry_t* e = settings_find(key);
    int which = LAYER_DEFAULT;
    const layer_t* l = (e && e->def) ? entry_effective(e, &which) : NULL;
    if (l)
      result = l->value;

    /* Unset threads is stored as "0", which no caller can give; it reads as
     * the count OpenMP runs on. One buffer per thread, so that two threads
     * asking at once each get their own. */
    if (l && which == LAYER_DEFAULT && strcmp(e->key, "threads") == 0) {
      static __thread char in_force[16];
      snprintf(in_force, sizeof(in_force), "%d", sif__threads_max());
      result = in_force;
    }
  }
  pthread_mutex_unlock(&settings_lock);
  return result;
}

int sif__setting_copy(const char* key, char* out, size_t cap) {
  if (cap == 0)
    return SIF_ERR_INVALID;
  out[0] = '\0';
  pthread_mutex_lock(&settings_lock);
  int status = settings_ensure_locked();
  if (status == SIF_OK) {
    const entry_t* e = settings_find(key);
    SIF_ASSERT(e && e->def);
    const layer_t* l = entry_effective(e, NULL);
    if (strlen(l->value) >= cap)
      status = SIF_ERR_INVALID;
    else
      memcpy(out, l->value, strlen(l->value) + 1);
  }
  pthread_mutex_unlock(&settings_lock);
  return status;
}

/* --- typed readers --- */

/*
 * The entry for a key the library reads. Asking for a key that is not in the
 * registry, or as the wrong kind, is a bug in sif rather than a bad value, so
 * it asserts. Under settings_lock.
 */
static entry_t* setting_typed(const char* key, setting_kind_t kind) {
  entry_t* e = settings_ensure_locked() == SIF_OK ? settings_find(key) : NULL;
  SIF_ASSERT(!settings || (e && e->def && e->def->kind == kind));
  return e;
}

/*
 * The value of @p e as its kind reads it, or the default with a warning when
 * the value cannot be read so. The warning is given once per value: these are
 * read on every transform and every deposit.
 */
static const char* setting_value_or_default(entry_t* e) {
  int which;
  const layer_t* l = entry_effective(e, &which);
  /* The default is ours, and may be a value no caller can give ("0" threads,
   * for unset). */
  if (which == LAYER_DEFAULT ||
      (l->unset_var[0] == '\0' && !l->truncated &&
        value_valid(e->def, l->value)))
    return l->value;

  if (!e->warned) {
    char origin[PATH_CAP];
    char expected[64];
    describe_origin(e, which, origin, sizeof(origin));
    describe_expected(e->def, expected, sizeof(expected));
    if (l->unset_var[0])
      SIF_LOG_WARNING(TAG, "%s: $%s is not set ('%s'); using %s",
        origin, l->unset_var, l->raw, e->layers[LAYER_DEFAULT].value);
    else if (l->truncated)
      SIF_LOG_WARNING(TAG,
        "%s: longer than %d characters once expanded; using %s", origin,
        VALUE_CAP - 1, e->layers[LAYER_DEFAULT].value);
    else
      SIF_LOG_WARNING(TAG, "%s: '%s' (expected %s); using %s", origin,
        l->raw, expected, e->layers[LAYER_DEFAULT].value);
    e->warned = true;
  }
  return e->layers[LAYER_DEFAULT].value;
}

/*
 * The settings that act when they change rather than when read: the log level
 * and the thread count, which the logger and OpenMP hold. Called on load and
 * on every write.
 */
static void settings_apply(entry_t* e) {
  if (!e->def)
    return;
  if (strcmp(e->key, "log_level") == 0) {
    const int level = parse_choice(log_levels, setting_value_or_default(e));
    sif__log_level_apply((uint8_t)(level < 0 ? SIF_LOG_LEVEL_INFO : level));
  } else if (strcmp(e->key, "threads") == 0) {
    double n = 0.0;
    parse_number(setting_value_or_default(e), 0.0, &n);
    if (n >= 1.0)
      sif__threads_start((uint32_t)n);
    else
      sif__threads_stop();
  }
}

double sif__setting_number(const char* key) {
  const setting_def_t* def = registry_find(key);
  SIF_ASSERT(def && def->kind == SETTING_NUMBER);

  pthread_mutex_lock(&settings_lock);
  entry_t* e = setting_typed(key, SETTING_NUMBER);
  const char* s = e ? setting_value_or_default(e) : def->fallback;

  double v = def->min;
  parse_number(s, def->min, &v);
  pthread_mutex_unlock(&settings_lock);
  return v;
}

bool sif__setting_flag(const char* key) {
  const setting_def_t* def = registry_find(key);
  SIF_ASSERT(def && def->kind == SETTING_FLAG);

  pthread_mutex_lock(&settings_lock);
  entry_t* e = setting_typed(key, SETTING_FLAG);
  const char* s = e ? setting_value_or_default(e) : def->fallback;

  bool v = false;
  parse_flag(s, &v);
  pthread_mutex_unlock(&settings_lock);
  return v;
}

int sif__ensure_dir(const char* path) {
  if (!path || path[0] == '\0')
    return SIF_ERR_INVALID;

  char tmp[PATH_CAP];
  int written = snprintf(tmp, sizeof(tmp), "%s", path);
  if (written < 0 || (size_t)written >= sizeof(tmp)) {
    SIF_LOG_ERROR(TAG, "%s: path too long (at most %d characters)",
      path, PATH_CAP - 1);
    return SIF_ERR_INVALID;
  }

  size_t len = strlen(tmp);
  while (len > 1 && tmp[len - 1] == '/')
    tmp[--len] = '\0';

  /* Walk the separators, creating each ancestor in turn: mkdir() creates one
   * level only. EEXIST is the ordinary case here, not a failure -- the whole
   * point is that we do not know how much of the chain is already there. */
  for (char* p = tmp + 1; *p; p++) {
    if (*p != '/')
      continue;

    *p = '\0';
    if (mkdir(tmp, 0777) != 0 && errno != EEXIST) {
      SIF_LOG_ERROR(TAG, "%s: cannot create: %s", tmp, strerror(errno));
      return SIF_ERR_IO;
    }
    *p = '/';
  }

  if (mkdir(tmp, 0777) != 0 && errno != EEXIST) {
    SIF_LOG_ERROR(TAG, "%s: cannot create: %s", tmp, strerror(errno));
    return SIF_ERR_IO;
  }

  struct stat st;
  if (stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) {
    SIF_LOG_ERROR(TAG, "%s: exists, but is not a directory", tmp);
    return SIF_ERR_IO;
  }

  return SIF_OK;
}

int sif__setting_directory(const char* key, char* path, size_t cap) {
  if (cap == 0)
    return SIF_ERR_INVALID;
  path[0] = '\0';

  /* The path is copied out under the lock and created after it: making a
   * directory on a network filesystem can take a while. */
  pthread_mutex_lock(&settings_lock);
  int status = settings_ensure_locked();
  entry_t* e = status == SIF_OK ? setting_typed(key, SETTING_PATH) : NULL;
  if (e) {
    /* No falling back to the default here: a directory is where data goes,
     * and writing it somewhere other than where the user said is worse than
     * not writing it. */
    int which;
    const layer_t* l = entry_effective(e, &which);
    char origin[PATH_CAP];
    describe_origin(e, which, origin, sizeof(origin));

    status = SIF_ERR_INVALID;
    if (l->unset_var[0])
      SIF_LOG_ERROR(TAG, "%s: $%s is not set ('%s')", origin, l->unset_var,
        l->raw);
    else if (l->truncated)
      SIF_LOG_ERROR(TAG, "%s: longer than %d characters once expanded",
        origin, VALUE_CAP - 1);
    else if (l->value[0] == '\0')
      SIF_LOG_ERROR(TAG, "%s: empty path", origin);
    else if (strlen(l->value) >= cap)
      SIF_LOG_ERROR(TAG, "%s: longer than %zu characters", origin, cap - 1);
    else {
      memcpy(path, l->value, strlen(l->value) + 1);
      status = SIF_OK;
    }
  }
  pthread_mutex_unlock(&settings_lock);
  if (status != SIF_OK)
    return status;

  status = sif__ensure_dir(path);
  if (status != SIF_OK)
    path[0] = '\0';
  return status;
}

#undef KEY_CAP
#undef VALUE_CAP
#undef PATH_CAP
#undef LINE_CAP
#undef INITIAL_CAPACITY
#undef NUMBER_MAX
#undef N_REGISTRY
