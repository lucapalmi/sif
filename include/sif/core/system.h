/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file system.h
 * @brief Releasing the library's process-global state -- the FFT state and
 * the settings -- which starts on first use.
 */

#ifndef SIF_CORE_SYSTEM_H
#define SIF_CORE_SYSTEM_H

#include "sif/core/macros.h"

/**
 * @brief Release sif's FFT state and the settings, saving changed settings.
 * Each starts again on next use; FFTW itself, which other code may share,
 * stays up.
 */
void sif_system_finalise(void);

#endif /* SIF_CORE_SYSTEM_H */
