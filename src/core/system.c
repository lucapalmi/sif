/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "sif/core/system.h"

#include "sif/core/settings.h"
#include "sif/utils/logger.h"

#include "core/settings_internal.h"
#include "core/threads_internal.h"
#include "math/fft.h"

#include <stdbool.h>
#include <stdio.h>

#define TAG "core.system"

/* --- deprecated: configuration through the settings --- */

/* Whether sif_system_init() has run since the last sif_system_finalise(). */
static bool initialised = false;

int sif_system_init(sif_config_t* config) {
  SIF_LOG_WARNING(TAG,
    "sif_system_init(): deprecated, removed in the next release: set "
    "log_level, threads and fft_tuning_max_gib with sif_setting_set()");

  /* Idempotent rather than an error: the library is up, which is what the
   * caller asked for. The configuration of the first call stays in force. */
  if (initialised) {
    SIF_LOG_WARNING(TAG, "the system state is already initialised");
    return SIF_OK;
  }

  int status = sif__settings_start();
  if (status != SIF_OK)
    return status;

  /* What the configuration held, as the settings that now hold it. */
  static const char* const levels[] = {
    "trace", "debug", "info", "warning", "error", "none"};
  if (config) {
    const uint8_t level = config->log_level > SIF_LOG_LEVEL_NONE
                            ? SIF_LOG_LEVEL_NONE
                            : config->log_level;
    status = sif_setting_set("log_level", levels[level]);
    if (status != SIF_OK)
      return status;
  }
  if (config && config->omp_config && config->omp_config->n_threads > 0) {
    char n[16];
    snprintf(n, sizeof(n), "%u", config->omp_config->n_threads);
    status = sif_setting_set("threads", n);
    if (status != SIF_OK)
      return status;
  }
  if (config && config->fft_config && config->fft_config->skip_tuning) {
    status = sif_setting_set("fft_tuning_max_gib", "0");
    if (status != SIF_OK)
      return status;
  }
  for (size_t i = 0; config && i < config->n_settings; i++) {
    const sif_setting_t* kv = &config->settings[i];
    status = sif_setting_set(kv->key, kv->value);
    if (status != SIF_OK)
      return status;
  }

  /* Started now rather than on first use, as init always did. */
  status = sif__fft_start();
  if (status != SIF_OK)
    return status;

  initialised = true;
  return SIF_OK;
}

/* --- lifetime --- */

void sif_system_finalise(void) {
  /* Flush before tearing anything down: the teardown below can abort the
   * process on a broken FFTW state, and a buffered log line would be lost. */
  SIF_LOG_FLUSH();

  /* Whatever is running, whether first use or sif_system_init() started it;
   * each is a no-op otherwise. FFTW first: its start read the settings. */
  sif__fft_stop();
  sif__settings_stop(); /* saves the table if anything changed */
  sif__threads_stop();
  initialised = false;
}
