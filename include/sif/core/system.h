/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file system.h
 * @brief The library's version and build, and releasing its process-global
 * state -- the FFT state and the settings -- which starts on first use.
 */

#ifndef SIF_CORE_SYSTEM_H
#define SIF_CORE_SYSTEM_H

#include <stdbool.h>

#include "sif/core/macros.h"

/** @brief Version of the library: "major.minor.patch", or that of the next
 * release with ".dev0" between releases. */
const char* sif_version(void);

/** @brief Whether the library was built with HDF5. */
bool sif_has_hdf5(void);

/** @brief Whether the library was built with cfitsio, for FITS files. */
bool sif_has_fits(void);

/**
 * @brief Release sif's FFT state and the settings, saving changed settings.
 * Each starts again on next use; FFTW itself, which other code may share,
 * stays up.
 */
void sif_system_finalise(void);

#endif /* SIF_CORE_SYSTEM_H */
