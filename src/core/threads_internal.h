/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file threads_internal.h
 * @brief The thread count the library works with, and OpenMP queries that
 * also work in a build without OpenMP, where they report a single thread.
 * Private to the library.
 */

#ifndef SIF__CORE_THREADS_INTERNAL_H
#define SIF__CORE_THREADS_INTERNAL_H

#include <stdint.h>

/**
 * @brief Set the team the library's parallel regions ask for. The `threads`
 * setting calls it; OpenMP's own setting is left alone.
 *
 * @param n_threads Team size; 0 is sif__threads_stop().
 */
void sif__threads_start(uint32_t n_threads);

/** @brief Forget the team size: regions get the OpenMP runtime's default. */
void sif__threads_stop(void);

/** @brief Team size the library asks for: the set one, else the runtime's. */
int sif__threads_max(void);

/**
 * @brief The clause every `#pragma omp parallel` of the library carries, so
 * that the `threads` setting holds for whichever thread calls in. Pragmas are
 * macro-expanded, so it goes straight into one.
 */
#define SIF_OMP_TEAM num_threads(sif__threads_max())

/** @brief Threads in the current team. */
int sif__threads_team(void);

/** @brief The calling thread's number in its team. */
int sif__threads_id(void);

/** @brief Whether the caller is inside an active parallel region. */
int sif__threads_in_parallel(void);

#endif /* SIF__CORE_THREADS_INTERNAL_H */
