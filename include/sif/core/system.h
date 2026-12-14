/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file system.h
 * @brief Releasing the library's process-global state -- FFTW and the
 * settings -- which starts on first use; and sif_system_init(), deprecated.
 */

#ifndef SIF_CORE_SYSTEM_H
#define SIF_CORE_SYSTEM_H

#include <stdbool.h>
#include <stddef.h> /* NULL, in the SIF_CONFIG_* presets */
#include <stdint.h>

#include "sif/core/macros.h"

/** @brief FFTW configuration. @deprecated Use `fft_tuning_max_gib`. */
typedef struct {
  /** Use FFTW's estimated plans instead of tuned ones. */
  bool skip_tuning;
} sif_fft_config_t;

/** @brief OpenMP configuration. @deprecated Use the `threads` setting. */
typedef struct {
  /** Thread ceiling. 0 leaves the OpenMP runtime's own default in place. */
  uint32_t n_threads;
} sif_omp_config_t;

/**
 * @brief A setting and its value, as sif_config_t::settings lists them.
 * @deprecated Use sif_setting_set().
 */
typedef struct {
  const char* key;
  const char* value;
} sif_setting_t;

/** @brief Configuration for sif_system_init(). @deprecated */
typedef struct {
  /** FFTW settings, or NULL for the defaults. */
  sif_fft_config_t* fft_config;
  /** OpenMP settings, or NULL for the defaults. */
  sif_omp_config_t* omp_config;
  /** Minimum log level, a SIF_LOG_LEVEL_* constant (0 is TRACE). */
  uint8_t log_level;

  /** Process settings, applied as sif_setting_set(); may be NULL. */
  const sif_setting_t* settings;
  /** Number of entries in settings. */
  size_t n_settings;
} sif_config_t;

/**
 * @brief Set `log_level`, `threads` and `fft_tuning_max_gib` (0 for
 * skip_tuning) from @p config, and start FFTW now rather than on first use.
 *
 * @deprecated Removed in the next release: use sif_setting_set().
 *
 * @param config Configuration, copied; NULL leaves the settings as they are.
 * @return SIF_OK, SIF_ERR_INVALID for a refused setting, or SIF_ERR_ALLOC.
 */
SIF_DEPRECATED("use sif_setting_set()")
SIF_NODISCARD int sif_system_init(sif_config_t* config);

/**
 * @brief Release sif's FFT state and the settings, saving changed settings,
 * and put back OpenMP's thread count. Each starts again on next use; FFTW
 * itself, which other code may share, stays up.
 */
void sif_system_finalise(void);

/**
 * @defgroup config_presets Configuration presets
 * @brief Ready-made configurations, to pass directly to sif_system_init().
 * @deprecated With sif_system_init().
 * @{
 */

/** @brief Trace-level logging. */
#define SIF_CONFIG_VERBOSE                                                     \
  (&(sif_config_t){                                                            \
    .fft_config = NULL, .omp_config = NULL, .log_level = SIF_LOG_LEVEL_TRACE})

/** @brief Warnings and errors only. */
#define SIF_CONFIG_QUIET                                                       \
  (&(sif_config_t){.fft_config = NULL,                                         \
    .omp_config = NULL,                                                        \
    .log_level = SIF_LOG_LEVEL_WARNING})

/** @brief Info-level logging (the default). */
#define SIF_CONFIG_STANDARD                                                    \
  (&(sif_config_t){                                                            \
    .fft_config = NULL, .omp_config = NULL, .log_level = SIF_LOG_LEVEL_INFO})

/** @} */

#endif /* SIF_CORE_SYSTEM_H */
