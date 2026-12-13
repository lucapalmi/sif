/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/* The configuration file: a Lua script, run in a sandbox, whose sections --
 * mode, then input, grid, mesh, finder, prior, output, run, settings --
 * become an exodus_params_t, and the library's settings for the run. mode,
 * "box" or "survey", is required, and decides what the sections may hold: a
 * survey's input names randoms and a cosmology where a box's names its box, and
 * its mesh sizes two meshes.
 *
 * The script can compute anything Lua can (math, string, table, utf8, and
 * os.getenv/date/time/clock), but it cannot read or write files, run
 * commands or load code: a configuration describes a run, it does not do
 * one. On top of Lua it gets ladder(), linspace() and geomspace() for the
 * radii, and a global per -D name=value on the command line.
 *
 * Reading is strict. An unknown key, a value of the wrong type or out of
 * range, a missing required setting: each is reported with its full path --
 * "exodus.lua: finder.treshold: unknown key (did you mean threshold?)" --
 * and all of them are reported before giving up, so one pass fixes the file.
 *
 * Loading needs nothing initialised and writes nothing through the library's
 * logger: the configuration is what says how the logger is set up, so its
 * own messages go to stderr directly.
 */

#ifndef SIF_EXODUS_CONFIG_H
#define SIF_EXODUS_CONFIG_H

#include "pipeline.h"

#include "sif/core/system.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* A -D name=value from the command line: a global string in the script. */
typedef struct {
  const char* name;
  const char* value;
} config_define_t;

/** @brief A library setting from the configuration's settings table. */
typedef struct {
  const char* key;
  const char* value;
} exodus_setting_t;

typedef struct {
  /* What the pipeline runs on. Its pointers point into the storage below. */
  exodus_params_t params;

  /* What main() sets as the library's settings. */
  struct {
    /* 0 leaves the OpenMP default. */
    uint32_t n_threads;
    /* One of the SIF_LOG_LEVEL_* constants. */
    uint8_t log_level;
    bool tune_fft;
    /* run.log_file: where the log goes, or NULL for the terminal. */
    const char* log_file;
  } run;

  /* settings = { key = value }: the library's settings for this run, set
   * with sif_setting_set(). Checked against the library's own keys when the
   * script is read, sorted by key. */
  exodus_setting_t* settings;
  size_t n_settings;

  /* The configuration as it resolved: every setting, defaults included, as
   * a Lua script that runs as a configuration of its own. */
  char* resolved;

  /* Owned storage behind the pointers in `params`. Not for callers. */
  sif_real* _radii;
  char** _strings;
  size_t _n_strings;
  /* The data's (or a box's) path list, and the randoms'. */
  const char** _paths[2];
} exodus_config_t;

/* What the command line sets over the script, for settings that have an
 * option of their own. Zeroed, it changes nothing. */
typedef struct {
  /* --checkpoint PATH: run.checkpoint = PATH. */
  const char* checkpoint;
  /* --no-checkpoint: run.checkpoint = false. */
  bool no_checkpoint;
  /* --log-file PATH: run.log_file = PATH. */
  const char* log_file;
} config_overrides_t;

/* Run the script at `path` and read it into `config`, with `overrides`
 * (NULL for none) applied on top. Every problem found is printed to stderr.
 * Returns 0, or -1 if the script failed or the configuration is invalid;
 * `config` is then left empty, and safe to pass to config_free(). */
int config_load(const char* path, const config_define_t* defines,
  size_t n_defines, const config_overrides_t* overrides,
  exodus_config_t* config);

/* Check what a run would trip over, before it reads anything: that the
 * input is there and says what the configuration expects of it (for an
 * .xfield or a GADGET snapshot its header is read, for a raw binary file its
 * size), that the largest radius fits the box, that the output's directory
 * takes files. From what the header tells it also works out the run's shape --
 * tracers, grid, mesh, radii in the box's units, peak memory -- and warns
 * about what will cost a run without stopping it: a smallest radius under two
 * grid cells, more memory than the machine has, an output about to be
 * replaced.
 *
 * With `summary` (for --check) everything goes to stderr under the name
 * `file`, the run's shape included; without it (before a run, with the
 * library up) errors and warnings go to the log. With `deep` the inputs are
 * read too, as the run reads them, and their values checked: an ASCII input
 * against its column format, every row; a box's input for positions that are
 * not finite or fall outside the box, and negative weights. Returns 0, or -1
 * if the run could not succeed. */
int config_check(
  const exodus_config_t* config, const char* file, bool summary, bool deep);

/* Release everything config_load() allocated. */
void config_free(exodus_config_t* config);

/* Commented configurations with every setting at its default, for
 * `sif-exodus --template box` and `--template survey`: template_box.lua and
 * template_survey.lua, compiled in by CMakeLists.txt, so that the
 * documentation can show the same files. */
extern const char config_template_box[];
extern const char config_template_survey[];

#endif /* SIF_EXODUS_CONFIG_H */
