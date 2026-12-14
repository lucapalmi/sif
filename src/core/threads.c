/* Copyright (C) 2026 Luca Palmieri
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This file is part of sif. See COPYING for the full license text.
 */

#include "core/threads_internal.h"

#include "sif/utils/logger.h"

#ifdef _OPENMP
#  include <omp.h>
#endif

#define TAG "core.threads"

/*
 * The `threads` setting: the team every parallel region of the library asks
 * for, through SIF_OMP_TEAM; 0 when unset. Kept here rather than set with
 * omp_set_num_threads(), which would change it for the calling thread only --
 * another Python thread calling in would get OpenMP's default -- and for any
 * other OpenMP code that thread runs. Written by the settings, read from any
 * thread, hence atomic.
 */
static uint32_t max_threads = 0;

void sif__threads_start(uint32_t n_threads) {
  if (n_threads == 0) {
    sif__threads_stop();
    return;
  }
#ifdef _OPENMP
  /* OMP_THREAD_LIMIT caps any team; what is asked beyond it never runs, and
   * the count every buffer is sized from should say so. */
  const int limit = omp_get_thread_limit();
  if (limit > 0 && n_threads > (uint32_t)limit) {
    SIF_LOG_WARNING(TAG,
      "threads: %u, but OMP_THREAD_LIMIT allows %d; running on %d", n_threads,
      limit, limit);
    n_threads = (uint32_t)limit;
  }

  /* omp_get_num_procs() counts the processors this process may run on -- the
   * affinity mask it started with, not the machine. Fewer of them than
   * threads means the threads share cores, and nothing else would say so:
   * the log shows the full thread count while the run crawls. The usual cause
   * is a parent that was pinned before it exec'd us -- a launcher that loaded
   * an OpenMP runtime with OMP_PROC_BIND set binds itself to one core, and
   * the mask is inherited -- or a cpu-bind or cgroup narrower than intended.
   * Running this way is not an error, so it is a warning. */
  const int n_procs = omp_get_num_procs();
  if (n_procs > 0 && n_threads > (uint32_t)n_procs) {
    SIF_LOG_WARNING(TAG,
      "%u threads but %d processor%s available to this process: the threads "
      "will share them. Check the CPU affinity this process inherited "
      "(taskset -p, or Cpus_allowed_list in /proc/self/status)",
      n_threads, n_procs, n_procs == 1 ? "" : "s");
  }
#else
  if (n_threads > 1) {
    SIF_LOG_WARNING(TAG,
      "threads: %u, but sif was built without OpenMP; running on 1",
      n_threads);
  }
  n_threads = 1;
#endif
  __atomic_store_n(&max_threads, n_threads, __ATOMIC_RELAXED);
}

void sif__threads_stop(void) {
  __atomic_store_n(&max_threads, 0u, __ATOMIC_RELAXED);
}

int sif__threads_max(void) {
  const uint32_t n = __atomic_load_n(&max_threads, __ATOMIC_RELAXED);
  if (n > 0)
    return (int)n;

  /* Unset: the runtime's own ceiling for the calling thread, which is what a
   * caller that never asked for anything else expects. */
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

int sif__threads_team(void) {
#ifdef _OPENMP
  return omp_get_num_threads();
#else
  return 1;
#endif
}

int sif__threads_id(void) {
#ifdef _OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}

int sif__threads_in_parallel(void) {
#ifdef _OPENMP
  return omp_in_parallel();
#else
  return 0;
#endif
}
