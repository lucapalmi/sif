/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file settings.h
 * @brief Runtime settings.
 *
 * A key's value comes from, in order: sif_setting_set(); the environment
 * variable `SIF_<KEY>`; the file `$SIF_HOME/config` (`$HOME/.sif/config` if
 * SIF_HOME is unset); the default. Values may reference environment variables.
 * The file is created with every setting listed when it is first found
 * missing, and rewritten by sif_setting_save().
 *
 * Keys and defaults:
 *
 * - `fft_wisdom_dir`: `$SIF_HOME/wisdoms`
 * - `fft_tuning_max_gib`: `16`
 * - `cic_tile_particles`: `67108864`
 * - `scratch_directory`: `$SIF_HOME/scratch`
 * - `pk_cache_directory`: `$SIF_HOME/pk_cache`
 * - `pk_cache_enabled`: `1`
 * - `cache_max_age_days`: `30`
 * - `log_level`: `info`; `trace`, `debug`, `info`, `warning`, `error` or
 *   `none`
 * - `threads`: OpenMP's default, which sif_setting_get() gives as a number;
 *   for each process only, never saved
 *
 * Every function may be called from any thread, outside parallel regions.
 */

#ifndef SIF_CORE_SETTINGS_H
#define SIF_CORE_SETTINGS_H

#include <stddef.h>

#include "sif/core/macros.h"

/** @brief Default of `fft_tuning_max_gib`: GiB of spectrum above which
 * FFT plans are not tuned. */
#define SIF__FFT_TUNING_MAX_GIB_DEFAULT "16"

/** @brief Default of `cic_tile_particles`: particles per CIC deposit tile. */
#define SIF__CIC_TILE_PARTICLES_DEFAULT "67108864"

/**
 * @brief Set a setting for this process.
 *
 * @param key Setting name.
 * @param value Value, at most 255 characters, may reference environment
 * variables; NULL to unset it.
 * @return SIF_OK, SIF_ERR_INVALID, or SIF_ERR_ALLOC if the settings cannot
 * be loaded.
 */
SIF_NODISCARD int sif_setting_set(const char* key, const char* value);

/**
 * @brief Save a setting to the settings file, which is written now.
 *
 * @param key Setting name; not one set for each process only.
 * @param value Value, as sif_setting_set(); not NULL.
 * @return As sif_setting_set(), or SIF_ERR_IO if the file cannot be written.
 */
SIF_NODISCARD int sif_setting_save(const char* key, const char* value);

/**
 * @brief Check whether a value is valid for a setting, without setting it.
 *
 * @param key Setting name.
 * @param value Value to check.
 * @param reason Receives the reason for a refusal; may be NULL.
 * @param reason_size Size of @p reason.
 * @return SIF_OK or SIF_ERR_INVALID.
 */
SIF_NODISCARD int sif_setting_check(
  const char* key, const char* value, char* reason, size_t reason_size);

/**
 * @brief Read the settings file and the environment again, keeping what
 * sif_setting_set() set for this process.
 *
 * @return SIF_OK, or SIF_ERR_ALLOC if the settings cannot be loaded.
 */
SIF_NODISCARD int sif_settings_reload(void);

/**
 * @brief Look up a setting.
 *
 * @param key Setting name.
 * @param fallback Returned for an unknown key, or if the settings cannot be
 * loaded; may be NULL.
 * @return The expanded value, owned by the library and valid until the key
 * is next set or the settings are reloaded or finalised, from any thread; or
 * @p fallback.
 */
const char* sif_setting_get(const char* key, const char* fallback);

#endif /* SIF_CORE_SETTINGS_H */
