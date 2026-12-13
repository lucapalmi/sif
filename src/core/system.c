/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/core/system.h"

#include "sif/core/settings.h"
#include "sif/utils/logger.h"
#include "sif/utils/timer.h"

#include "core/settings_internal.h"
#include "core/system_internal.h"
#include "core/threads_internal.h"
#include "io/fits_internal.h"
#include "io/hdf5_internal.h"
#include "math/fft.h"
#include "utils/logger_internal.h"

#include <stdbool.h>

#define TAG "core.system"

/* --- lifetime --- */

/* sif_system_init() starts each subsystem, and each keeps its own state; this
 * is only whether init has run, and the clock finalise reports. */
static bool initialised = false;
static sif_timer_t total_runtime_timer;

int sif_system_init(sif_config_t* config) {
  /* Idempotent rather than an error: the library is up, which is what the
   * caller asked for. The configuration of the first call stays in force. */
  if (initialised) {
    SIF_LOG_WARNING(TAG, "the system state is already initialised");
    return SIF_OK;
  }

  /* The logger first: everything below here logs. */
  sif_log_level_set(config ? config->log_level : SIF_LOG_LEVEL_INFO);

  sif_timer_start(&total_runtime_timer);

  sif__threads_start(
    (config && config->omp_config) ? config->omp_config->n_threads : 0);

  /* A failure below leaves nothing started: the caller gets a status and a
   * library that is simply not initialised. */
  int status = sif__settings_start();
  if (status != SIF_OK) {
    sif__threads_stop();
    return status;
  }

  /* The caller's settings go in before anything reads one: the wisdom
   * directory FFTW is started with, among others. */
  for (size_t i = 0; config && i < config->n_settings; i++) {
    const sif_setting_t* kv = &config->settings[i];
    status = sif_setting_override(kv->key, kv->value);
    if (status != SIF_OK) {
      sif__settings_stop();
      sif__threads_stop();
      return status;
    }
  }

  /* Without FFTW there are no finders, no smoothing and no delta statistics,
   * so a library that came up anyway would only fail later, somewhere less
   * obvious. */
  status = sif__fft_start(
    (config && config->fft_config) ? config->fft_config->skip_tuning : false);
  if (status != SIF_OK) {
    sif__settings_stop();
    sif__threads_stop();
    return status;
  }

  initialised = true;

  /* Said at start-up so that a build that came out without HDF5 or cfitsio
   * -- an AUTO configure on a machine where it was not loaded -- is visible
   * in the log of the first run, not discovered at the first call. */
  char hdf5[64];
  sif__hdf5_describe(hdf5, sizeof(hdf5));
  char fits[64];
  sif__fits_describe(fits, sizeof(fits));

  SIF_LOG_INFO(TAG, "initialised: %d threads, %s, %s", sif__threads_max(),
    hdf5, fits);

  SIF_LOG_FLUSH();
  return SIF_OK;
}

void sif_system_finalise(void) {
  if (!initialised) {
    SIF_LOG_WARNING(TAG, "the system state is not initialised");
    return;
  }

  sif_timer_stop(&total_runtime_timer);
  double total_time = sif_timer_elapsed_ms(&total_runtime_timer);
  SIF_LOG_INFO(TAG, "finalised after %.2f s", total_time / 1000);

  /* Flush before tearing anything down: the teardown below can abort the
   * process on a broken FFTW state, and a buffered log line would be lost. */
  SIF_LOG_FLUSH();

  /* In the reverse of the order init started them. */
  sif__fft_stop();
  sif__settings_stop(); /* saves the table if anything changed */
  sif__threads_stop();
  initialised = false;

  /* Back to the level in force before init. */
  sif_log_level_set(SIF_LOG_LEVEL_INFO);
}

/* --- deprecated names --- */

/* Kept for one release so existing callers keep building. The warning is
 * logged as well as declared: a caller that builds with deprecation warnings
 * off, or through the Python bindings, still hears about it. */
int sif_init(sif_config_t* config) {
  SIF_LOG_WARNING(TAG,
    "sif_init(): deprecated, removed in the next release: call "
    "sif_system_init()");
  return sif_system_init(config);
}

void sif_finalise(void) {
  SIF_LOG_WARNING(TAG,
    "sif_finalise(): deprecated, removed in the next release: call "
    "sif_system_finalise()");
  sif_system_finalise();
}

/* --- shared by the subsystems --- */

int sif__uninitialised(const char* what) {
  /* Logged and given its status here, the innermost place that knows, so
   * every caller only has to pass SIF_ERR_UNINITIALISED up -- and a function
   * that returns a pointer still reports it through sif_error_status(). */
  SIF_LOG_ERROR(TAG, "%s: not initialised: call sif_system_init() first "
    "(pysif.system_init() in Python)", what);
  sif__error_status_set(SIF_ERR_UNINITIALISED);
  return SIF_ERR_UNINITIALISED;
}
