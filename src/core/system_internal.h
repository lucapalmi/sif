/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file system_internal.h
 * @brief What sif_system_init() leaves to the subsystems it starts. Private to
 * the library.
 *
 * Each subsystem holds its own state: the thread count in threads.c, the
 * settings table in settings.c, the FFT manager in fft.c, the log level and
 * sink in logger.c. sif_system_init() starts them, sif_system_finalise()
 * stops them.
 */

#ifndef SIF__CORE_SYSTEM_INTERNAL_H
#define SIF__CORE_SYSTEM_INTERNAL_H

/**
 * @brief Report that @p what is used before sif_system_init(): logged, and
 * recorded for sif_error_status().
 *
 * @return SIF_ERR_UNINITIALISED.
 */
int sif__uninitialised(const char* what);

#endif /* SIF__CORE_SYSTEM_INTERNAL_H */
