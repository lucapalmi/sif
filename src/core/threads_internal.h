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
 * @brief Set the thread ceiling and record the one in force. The `threads`
 * setting calls it.
 *
 * @param n_threads Requested ceiling; 0 keeps the OpenMP runtime's default.
 */
void sif__threads_start(uint32_t n_threads);

/**
 * @brief Put back OpenMP's ceiling from before the first
 * sif__threads_start(), and forget the recorded one.
 */
void sif__threads_stop(void);

/** @brief Thread ceiling: the recorded one, else the OpenMP runtime's. */
int sif__threads_max(void);

/** @brief Threads in the current team. */
int sif__threads_team(void);

/** @brief The calling thread's number in its team. */
int sif__threads_id(void);

/** @brief Whether the caller is inside an active parallel region. */
int sif__threads_in_parallel(void);

#endif /* SIF__CORE_THREADS_INTERNAL_H */
