/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

/**
 * @file timer.h
 * @brief Monotonic wall-clock timer.
 */

#ifndef SIF_UTILS_TIMER_H
#define SIF_UTILS_TIMER_H

#include <time.h>

#include "sif/core/macros.h"

/** @brief A start/stop pair of monotonic timestamps. */
typedef struct {
  struct timespec start_time;
  struct timespec stop_time;
} sif_timer_t;

/**
 * @brief Start or restart the timer.
 * @param timer Timer.
 * @return SIF_OK, SIF_ERR_INVALID, or SIF_ERR_UNSUPPORTED without a
 * monotonic clock.
 */
int sif_timer_start(sif_timer_t* timer);

/**
 * @brief Stop the timer.
 * @param timer Started timer.
 * @return As sif_timer_start().
 */
int sif_timer_stop(sif_timer_t* timer);

/**
 * @brief Elapsed time between the last start and stop.
 * @param timer Stopped timer.
 * @return Milliseconds, or -1.0 if @p timer is NULL.
 */
double sif_timer_elapsed_ms(const sif_timer_t* timer);

#endif /* SIF_UTILS_TIMER_H */
